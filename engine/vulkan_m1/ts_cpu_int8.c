/*
 * Piece 1: CPU integer-activation twinplane expert kernels (ARM64 NEON SDOT + portable fallback).
 *
 * Strictly disables FP contraction so every float multiply-add matches Piece 0 bit-for-bit.
 */

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#else
#pragma STDC FP_CONTRACT OFF
#endif

#include "ts_cpu_int8.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define TS_HAVE_NEON 1
#if defined(__ARM_FEATURE_DOTPROD)
#define TS_HAVE_SDOT 1
#else
#define TS_HAVE_SDOT 0
#endif
#else
#define TS_HAVE_NEON 0
#define TS_HAVE_SDOT 0
#endif

static inline uint64_t ts_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* 256-entry 5-trit LUT (2 KB, L1D resident) for TS_CPU_LAYOUT_LUT243 & tail extraction. */
static int8_t g_lut5[256][8];
static uint8_t g_bv_to_243[256];
static uint8_t g_bv_to_81[256];
static pthread_once_t g_lut_once = PTHREAD_ONCE_INIT;

static void init_lut5(void) {
    static const uint8_t pow3[5] = { 1u, 3u, 9u, 27u, 81u };
    for (int b = 0; b < 256; ++b) {
        for (int n = 0; n < 5; ++n) {
            uint8_t s = (uint8_t)((uint8_t)b * pow3[n]);
            int32_t xi = (int32_t)(((uint32_t)s * 3u) >> 8u);
            g_lut5[b][n] = (int8_t)(xi - 1);
        }
        g_lut5[b][5] = 0;
        g_lut5[b][6] = 0;
        g_lut5[b][7] = 0;
        int i0 = g_lut5[b][0] + 1, i1 = g_lut5[b][1] + 1, i2 = g_lut5[b][2] + 1, i3 = g_lut5[b][3] + 1, i4 = g_lut5[b][4] + 1;
        g_bv_to_243[b] = (uint8_t)(i0 * 81 + i1 * 27 + i2 * 9 + i3 * 3 + i4);
        g_bv_to_81[b]  = (uint8_t)(i0 * 27 + i1 * 9 + i2 * 3 + i3);
    }
}

int ts_cpu_int8_layout_parse(const char *s, TsCpuInt8Layout *out) {
    if (!s || !out) return -1;
    if (strcmp(s, "0") == 0 || strcmp(s, "direct") == 0) { *out = TS_CPU_LAYOUT_DIRECT; return 0; }
    if (strcmp(s, "1") == 0 || strcmp(s, "2bit") == 0)   { *out = TS_CPU_LAYOUT_2BIT; return 0; }
    if (strcmp(s, "2") == 0 || strcmp(s, "lut243") == 0 || strcmp(s, "lut") == 0) { *out = TS_CPU_LAYOUT_LUT243; return 0; }
    if (strcmp(s, "4") == 0 || strcmp(s, "zero_skip") == 0 || strcmp(s, "zskip") == 0) { *out = TS_CPU_LAYOUT_ZERO_SKIP; return 0; }
    return -1;
}

const char *ts_cpu_int8_layout_name(TsCpuInt8Layout l) {
    switch (l) {
        case TS_CPU_LAYOUT_DIRECT: return "direct";
        case TS_CPU_LAYOUT_2BIT: return "2bit";
        case TS_CPU_LAYOUT_LUT243: return "lut243";
        case TS_CPU_LAYOUT_INT8_REF: return "int8_ref";
        case TS_CPU_LAYOUT_ZERO_SKIP: return "zero_skip";
        default: return "unknown";
    }
}

size_t ts_cpu_int8_layout_bytes(uint32_t d_model, uint32_t d_ff, uint32_t planes, TsCpuInt8Layout layout) {
    size_t blks = (size_t)(2u * d_ff) * (d_model / 128u) + (size_t)d_model * (d_ff / 128u);
    size_t per_plane = 28u;
    switch (layout) {
        case TS_CPU_LAYOUT_DIRECT:
        case TS_CPU_LAYOUT_LUT243:
        case TS_CPU_LAYOUT_ZERO_SKIP:
            per_plane = 28u;  /* 26 B base-3 trits + 2 B fp16 scale */
            break;
        case TS_CPU_LAYOUT_2BIT:
            per_plane = 34u;  /* 32 B 2-bit signed trits + 2 B fp16 scale */
            break;
        case TS_CPU_LAYOUT_INT8_REF:
            per_plane = 130u; /* 128 B int8 trits + 2 B fp16 scale */
            break;
    }
    return blks * planes * per_plane;
}

/*
 * Pack 2-bit signed trits per 128-weight plane:
 *   Bytes 0..15:  weights 0..63  packed as 4 stripes of 16: byte[i] = (t[i]&3) | ((t[16+i]&3)<<2) | ((t[32+i]&3)<<4) | ((t[48+i]&3)<<6)
 *   Bytes 16..31: weights 64..127 packed identically:       byte[16+i] = (t[64+i]&3) | ... | ((t[112+i]&3)<<6)
 *   Bytes 32..33: fp16 scale d (little-endian)
 * Sign extension of 2-bit signed {-1=0b11, 0=0b00, +1=0b01} uses arithmetic right shift by 6!
 */
size_t ts_cpu_int8_pack_2bit(
    const uint8_t *ptq_src,
    uint32_t rows,
    uint32_t K,
    uint32_t planes,
    uint8_t *dst_2bit
) {
    uint32_t nb = K / 128u;
    size_t total_planes = (size_t)rows * nb * planes;
    int8_t trits[128];
    for (size_t pi = 0; pi < total_planes; ++pi) {
        const uint8_t *src = ptq_src + pi * 28u;
        uint8_t *dst = dst_2bit + pi * 34u;
        (void)ts_ptq1_extract_trits(src, trits);
        for (uint32_t half = 0; half < 2u; ++half) {
            const int8_t *t = trits + half * 64u;
            uint8_t *out = dst + half * 16u;
            for (uint32_t i = 0; i < 16u; ++i) {
                uint8_t b0 = (uint8_t)(t[i] & 3);
                uint8_t b1 = (uint8_t)(t[16u + i] & 3);
                uint8_t b2 = (uint8_t)(t[32u + i] & 3);
                uint8_t b3 = (uint8_t)(t[48u + i] & 3);
                out[i] = (uint8_t)(b0 | (b1 << 2u) | (b2 << 4u) | (b3 << 6u));
            }
        }
        dst[32] = src[26];
        dst[33] = src[27];
    }
    return total_planes * 34u;
}

/* ======================== Exact 128-weight integer dot primitives ======================== */

#if TS_HAVE_NEON && TS_HAVE_SDOT
/*
 * Zero-copy NEON compare-mask + SDOT over one 28-byte ptq1_0 plane!
 * Uses exact identity for x = (b * 3^n) mod 256:
 *   trit = ((x * 3) >> 8) - 1  ==  -1 - (x >= 86 ? -1 : 0) - (x >= 171 ? -1 : 0)
 * and advances x -> (3 * x) mod 256 via x + (x + x).
 */
static inline void dot_plane128_direct_sdot_m1(
    const uint8_t *blk,
    const int8_t *q,
    int32_t *out_sum128,
    int32_t out_sum32[4],
    int per32
) {
    const uint8x16_t v86 = vdupq_n_u8(86u);
    const uint8x16_t v171 = vdupq_n_u8(171u);
    const int8x16_t v_neg1 = vdupq_n_s8(-1);

    /* Part 0: bytes 0..15 -> weights 0..79 (5 x 16 bytes) */
    uint8x16_t x0 = vld1q_u8(blk);
    int8x16_t t0, t1, t2, t3, t4;

    {
        int8x16_t c1 = vreinterpretq_s8_u8(vcgeq_u8(x0, v86));
        int8x16_t c2 = vreinterpretq_s8_u8(vcgeq_u8(x0, v171));
        t0 = vsubq_s8(v_neg1, vaddq_s8(c1, c2));
        x0 = vaddq_u8(x0, vaddq_u8(x0, x0));
    }
    {
        int8x16_t c1 = vreinterpretq_s8_u8(vcgeq_u8(x0, v86));
        int8x16_t c2 = vreinterpretq_s8_u8(vcgeq_u8(x0, v171));
        t1 = vsubq_s8(v_neg1, vaddq_s8(c1, c2));
        x0 = vaddq_u8(x0, vaddq_u8(x0, x0));
    }
    {
        int8x16_t c1 = vreinterpretq_s8_u8(vcgeq_u8(x0, v86));
        int8x16_t c2 = vreinterpretq_s8_u8(vcgeq_u8(x0, v171));
        t2 = vsubq_s8(v_neg1, vaddq_s8(c1, c2));
        x0 = vaddq_u8(x0, vaddq_u8(x0, x0));
    }
    {
        int8x16_t c1 = vreinterpretq_s8_u8(vcgeq_u8(x0, v86));
        int8x16_t c2 = vreinterpretq_s8_u8(vcgeq_u8(x0, v171));
        t3 = vsubq_s8(v_neg1, vaddq_s8(c1, c2));
        x0 = vaddq_u8(x0, vaddq_u8(x0, x0));
    }
    {
        int8x16_t c1 = vreinterpretq_s8_u8(vcgeq_u8(x0, v86));
        int8x16_t c2 = vreinterpretq_s8_u8(vcgeq_u8(x0, v171));
        t4 = vsubq_s8(v_neg1, vaddq_s8(c1, c2));
    }

    /* Part 1: bytes 16..23 -> weights 80..119 (5 x 8 bytes) */
    uint8x8_t x1 = vld1_u8(blk + 16);
    const uint8x8_t v86_8 = vdup_n_u8(86u);
    const uint8x8_t v171_8 = vdup_n_u8(171u);
    const int8x8_t v_neg1_8 = vdup_n_s8(-1);
    int8x8_t u0, u1, u2, u3, u4;
    {
        int8x8_t c1 = vreinterpret_s8_u8(vcge_u8(x1, v86_8));
        int8x8_t c2 = vreinterpret_s8_u8(vcge_u8(x1, v171_8));
        u0 = vsub_s8(v_neg1_8, vadd_s8(c1, c2));
        x1 = vadd_u8(x1, vadd_u8(x1, x1));
    }
    {
        int8x8_t c1 = vreinterpret_s8_u8(vcge_u8(x1, v86_8));
        int8x8_t c2 = vreinterpret_s8_u8(vcge_u8(x1, v171_8));
        u1 = vsub_s8(v_neg1_8, vadd_s8(c1, c2));
        x1 = vadd_u8(x1, vadd_u8(x1, x1));
    }
    {
        int8x8_t c1 = vreinterpret_s8_u8(vcge_u8(x1, v86_8));
        int8x8_t c2 = vreinterpret_s8_u8(vcge_u8(x1, v171_8));
        u2 = vsub_s8(v_neg1_8, vadd_s8(c1, c2));
        x1 = vadd_u8(x1, vadd_u8(x1, x1));
    }
    {
        int8x8_t c1 = vreinterpret_s8_u8(vcge_u8(x1, v86_8));
        int8x8_t c2 = vreinterpret_s8_u8(vcge_u8(x1, v171_8));
        u3 = vsub_s8(v_neg1_8, vadd_s8(c1, c2));
        x1 = vadd_u8(x1, vadd_u8(x1, x1));
    }
    {
        int8x8_t c1 = vreinterpret_s8_u8(vcge_u8(x1, v86_8));
        int8x8_t c2 = vreinterpret_s8_u8(vcge_u8(x1, v171_8));
        u4 = vsub_s8(v_neg1_8, vadd_s8(c1, c2));
    }

    /* Part 2: bytes 24..25 -> weights 120..127 (8 weights via tiny LUT) */
    const int8_t *l24 = g_lut5[blk[24]];
    const int8_t *l25 = g_lut5[blk[25]];
    int32_t tail8 = (int32_t)l24[0] * q[120] + (int32_t)l25[0] * q[121]
                  + (int32_t)l24[1] * q[122] + (int32_t)l25[1] * q[123]
                  + (int32_t)l24[2] * q[124] + (int32_t)l25[2] * q[125]
                  + (int32_t)l24[3] * q[126] + (int32_t)l25[3] * q[127];

    int8x16_t t5 = vcombine_s8(u0, u1); /* weights 80..95 */
    int8x16_t t6 = vcombine_s8(u2, u3); /* weights 96..111 */

    if (!per32) {
        int32x4_t acc = vdupq_n_s32(0);
        acc = vdotq_s32(acc, t0, vld1q_s8(q + 0));
        acc = vdotq_s32(acc, t1, vld1q_s8(q + 16));
        acc = vdotq_s32(acc, t2, vld1q_s8(q + 32));
        acc = vdotq_s32(acc, t3, vld1q_s8(q + 48));
        acc = vdotq_s32(acc, t4, vld1q_s8(q + 64));
        acc = vdotq_s32(acc, t5, vld1q_s8(q + 80));
        acc = vdotq_s32(acc, t6, vld1q_s8(q + 96));
        int32x2_t acc_u4 = vdot_s32(vdup_n_s32(0), u4, vld1_s8(q + 112));
        *out_sum128 = vaddvq_s32(acc) + vaddv_s32(acc_u4) + tail8;
    } else {
        int32x4_t a0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), t0, vld1q_s8(q + 0)), t1, vld1q_s8(q + 16));
        int32x4_t a1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), t2, vld1q_s8(q + 32)), t3, vld1q_s8(q + 48));
        int32x4_t a2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), t4, vld1q_s8(q + 64)), t5, vld1q_s8(q + 80));
        int32x4_t a3 = vdotq_s32(vdupq_n_s32(0), t6, vld1q_s8(q + 96));
        int32x2_t a3_u4 = vdot_s32(vdup_n_s32(0), u4, vld1_s8(q + 112));
        out_sum32[0] = vaddvq_s32(a0);
        out_sum32[1] = vaddvq_s32(a1);
        out_sum32[2] = vaddvq_s32(a2);
        out_sum32[3] = vaddvq_s32(a3) + vaddv_s32(a3_u4) + tail8;
    }
}

/* Fused M=2 variant: unpacks the 28-byte plane ONCE and dots against BOTH q0 and q1! */
static inline void dot_plane128_direct_sdot_m2(
    const uint8_t *blk,
    const int8_t *q0,
    const int8_t *q1,
    int32_t *out_s0,
    int32_t *out_s1,
    int32_t out_s32_0[4],
    int32_t out_s32_1[4],
    int per32
) {
    const uint8x16_t v86 = vdupq_n_u8(86u);
    const uint8x16_t v171 = vdupq_n_u8(171u);
    const int8x16_t v_neg1 = vdupq_n_s8(-1);

    uint8x16_t x0 = vld1q_u8(blk);
    int8x16_t t0, t1, t2, t3, t4;
    {
        t0 = vsubq_s8(v_neg1, vaddq_s8(vreinterpretq_s8_u8(vcgeq_u8(x0, v86)), vreinterpretq_s8_u8(vcgeq_u8(x0, v171))));
        x0 = vaddq_u8(x0, vaddq_u8(x0, x0));
        t1 = vsubq_s8(v_neg1, vaddq_s8(vreinterpretq_s8_u8(vcgeq_u8(x0, v86)), vreinterpretq_s8_u8(vcgeq_u8(x0, v171))));
        x0 = vaddq_u8(x0, vaddq_u8(x0, x0));
        t2 = vsubq_s8(v_neg1, vaddq_s8(vreinterpretq_s8_u8(vcgeq_u8(x0, v86)), vreinterpretq_s8_u8(vcgeq_u8(x0, v171))));
        x0 = vaddq_u8(x0, vaddq_u8(x0, x0));
        t3 = vsubq_s8(v_neg1, vaddq_s8(vreinterpretq_s8_u8(vcgeq_u8(x0, v86)), vreinterpretq_s8_u8(vcgeq_u8(x0, v171))));
        x0 = vaddq_u8(x0, vaddq_u8(x0, x0));
        t4 = vsubq_s8(v_neg1, vaddq_s8(vreinterpretq_s8_u8(vcgeq_u8(x0, v86)), vreinterpretq_s8_u8(vcgeq_u8(x0, v171))));
    }

    uint8x8_t x1 = vld1_u8(blk + 16);
    const uint8x8_t v86_8 = vdup_n_u8(86u);
    const uint8x8_t v171_8 = vdup_n_u8(171u);
    const int8x8_t v_neg1_8 = vdup_n_s8(-1);
    int8x8_t u0, u1, u2, u3, u4;
    {
        u0 = vsub_s8(v_neg1_8, vadd_s8(vreinterpret_s8_u8(vcge_u8(x1, v86_8)), vreinterpret_s8_u8(vcge_u8(x1, v171_8))));
        x1 = vadd_u8(x1, vadd_u8(x1, x1));
        u1 = vsub_s8(v_neg1_8, vadd_s8(vreinterpret_s8_u8(vcge_u8(x1, v86_8)), vreinterpret_s8_u8(vcge_u8(x1, v171_8))));
        x1 = vadd_u8(x1, vadd_u8(x1, x1));
        u2 = vsub_s8(v_neg1_8, vadd_s8(vreinterpret_s8_u8(vcge_u8(x1, v86_8)), vreinterpret_s8_u8(vcge_u8(x1, v171_8))));
        x1 = vadd_u8(x1, vadd_u8(x1, x1));
        u3 = vsub_s8(v_neg1_8, vadd_s8(vreinterpret_s8_u8(vcge_u8(x1, v86_8)), vreinterpret_s8_u8(vcge_u8(x1, v171_8))));
        x1 = vadd_u8(x1, vadd_u8(x1, x1));
        u4 = vsub_s8(v_neg1_8, vadd_s8(vreinterpret_s8_u8(vcge_u8(x1, v86_8)), vreinterpret_s8_u8(vcge_u8(x1, v171_8))));
    }

    const int8_t *l24 = g_lut5[blk[24]];
    const int8_t *l25 = g_lut5[blk[25]];
    int32_t tail8_0 = (int32_t)l24[0] * q0[120] + (int32_t)l25[0] * q0[121]
                    + (int32_t)l24[1] * q0[122] + (int32_t)l25[1] * q0[123]
                    + (int32_t)l24[2] * q0[124] + (int32_t)l25[2] * q0[125]
                    + (int32_t)l24[3] * q0[126] + (int32_t)l25[3] * q0[127];
    int32_t tail8_1 = (int32_t)l24[0] * q1[120] + (int32_t)l25[0] * q1[121]
                    + (int32_t)l24[1] * q1[122] + (int32_t)l25[1] * q1[123]
                    + (int32_t)l24[2] * q1[124] + (int32_t)l25[2] * q1[125]
                    + (int32_t)l24[3] * q1[126] + (int32_t)l25[3] * q1[127];

    int8x16_t t5 = vcombine_s8(u0, u1);
    int8x16_t t6 = vcombine_s8(u2, u3);

    if (!per32) {
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
        a0 = vdotq_s32(a0, t0, vld1q_s8(q0 + 0));   a1 = vdotq_s32(a1, t0, vld1q_s8(q1 + 0));
        a0 = vdotq_s32(a0, t1, vld1q_s8(q0 + 16));  a1 = vdotq_s32(a1, t1, vld1q_s8(q1 + 16));
        a0 = vdotq_s32(a0, t2, vld1q_s8(q0 + 32));  a1 = vdotq_s32(a1, t2, vld1q_s8(q1 + 32));
        a0 = vdotq_s32(a0, t3, vld1q_s8(q0 + 48));  a1 = vdotq_s32(a1, t3, vld1q_s8(q1 + 48));
        a0 = vdotq_s32(a0, t4, vld1q_s8(q0 + 64));  a1 = vdotq_s32(a1, t4, vld1q_s8(q1 + 64));
        a0 = vdotq_s32(a0, t5, vld1q_s8(q0 + 80));  a1 = vdotq_s32(a1, t5, vld1q_s8(q1 + 80));
        a0 = vdotq_s32(a0, t6, vld1q_s8(q0 + 96));  a1 = vdotq_s32(a1, t6, vld1q_s8(q1 + 96));
        int32x2_t u4_0 = vdot_s32(vdup_n_s32(0), u4, vld1_s8(q0 + 112));
        int32x2_t u4_1 = vdot_s32(vdup_n_s32(0), u4, vld1_s8(q1 + 112));
        *out_s0 = vaddvq_s32(a0) + vaddv_s32(u4_0) + tail8_0;
        *out_s1 = vaddvq_s32(a1) + vaddv_s32(u4_1) + tail8_1;
    } else {
        out_s32_0[0] = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), t0, vld1q_s8(q0 + 0)), t1, vld1q_s8(q0 + 16)));
        out_s32_0[1] = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), t2, vld1q_s8(q0 + 32)), t3, vld1q_s8(q0 + 48)));
        out_s32_0[2] = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), t4, vld1q_s8(q0 + 64)), t5, vld1q_s8(q0 + 80)));
        out_s32_0[3] = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), t6, vld1q_s8(q0 + 96)))
                     + vaddv_s32(vdot_s32(vdup_n_s32(0), u4, vld1_s8(q0 + 112))) + tail8_0;

        out_s32_1[0] = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), t0, vld1q_s8(q1 + 0)), t1, vld1q_s8(q1 + 16)));
        out_s32_1[1] = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), t2, vld1q_s8(q1 + 32)), t3, vld1q_s8(q1 + 48)));
        out_s32_1[2] = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), t4, vld1q_s8(q1 + 64)), t5, vld1q_s8(q1 + 80)));
        out_s32_1[3] = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), t6, vld1q_s8(q1 + 96)))
                     + vaddv_s32(vdot_s32(vdup_n_s32(0), u4, vld1_s8(q1 + 112))) + tail8_1;
    }
}

/* Pre-unpacked 2-bit signed plane + SDOT (34 bytes per 128-weight plane). */
static inline void dot_plane128_2bit_sdot_m1(
    const uint8_t *blk34,
    const int8_t *q,
    int32_t *out_sum128,
    int32_t out_sum32[4],
    int per32
) {
    int8x16_t p0 = vreinterpretq_s8_u8(vld1q_u8(blk34 + 0));
    int8x16_t p1 = vreinterpretq_s8_u8(vld1q_u8(blk34 + 16));

    int8x16_t t0 = vshrq_n_s8(vshlq_n_s8(p0, 6), 6);
    int8x16_t t1 = vshrq_n_s8(vshlq_n_s8(p0, 4), 6);
    int8x16_t t2 = vshrq_n_s8(vshlq_n_s8(p0, 2), 6);
    int8x16_t t3 = vshrq_n_s8(p0, 6);
    int8x16_t t4 = vshrq_n_s8(vshlq_n_s8(p1, 6), 6);
    int8x16_t t5 = vshrq_n_s8(vshlq_n_s8(p1, 4), 6);
    int8x16_t t6 = vshrq_n_s8(vshlq_n_s8(p1, 2), 6);
    int8x16_t t7 = vshrq_n_s8(p1, 6);

    if (!per32) {
        int32x4_t acc = vdupq_n_s32(0);
        acc = vdotq_s32(acc, t0, vld1q_s8(q + 0));
        acc = vdotq_s32(acc, t1, vld1q_s8(q + 16));
        acc = vdotq_s32(acc, t2, vld1q_s8(q + 32));
        acc = vdotq_s32(acc, t3, vld1q_s8(q + 48));
        acc = vdotq_s32(acc, t4, vld1q_s8(q + 64));
        acc = vdotq_s32(acc, t5, vld1q_s8(q + 80));
        acc = vdotq_s32(acc, t6, vld1q_s8(q + 96));
        acc = vdotq_s32(acc, t7, vld1q_s8(q + 112));
        *out_sum128 = vaddvq_s32(acc);
    } else {
        out_sum32[0] = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), t0, vld1q_s8(q + 0)), t1, vld1q_s8(q + 16)));
        out_sum32[1] = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), t2, vld1q_s8(q + 32)), t3, vld1q_s8(q + 48)));
        out_sum32[2] = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), t4, vld1q_s8(q + 64)), t5, vld1q_s8(q + 80)));
        out_sum32[3] = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), t6, vld1q_s8(q + 96)), t7, vld1q_s8(q + 112)));
    }
}

static inline void dot_plane128_2bit_sdot_m2(
    const uint8_t *blk34,
    const int8_t *q0,
    const int8_t *q1,
    int32_t *out_s0,
    int32_t *out_s1,
    int32_t out_s32_0[4],
    int32_t out_s32_1[4],
    int per32
) {
    int8x16_t p0 = vreinterpretq_s8_u8(vld1q_u8(blk34 + 0));
    int8x16_t p1 = vreinterpretq_s8_u8(vld1q_u8(blk34 + 16));
    int8x16_t t0 = vshrq_n_s8(vshlq_n_s8(p0, 6), 6);
    int8x16_t t1 = vshrq_n_s8(vshlq_n_s8(p0, 4), 6);
    int8x16_t t2 = vshrq_n_s8(vshlq_n_s8(p0, 2), 6);
    int8x16_t t3 = vshrq_n_s8(p0, 6);
    int8x16_t t4 = vshrq_n_s8(vshlq_n_s8(p1, 6), 6);
    int8x16_t t5 = vshrq_n_s8(vshlq_n_s8(p1, 4), 6);
    int8x16_t t6 = vshrq_n_s8(vshlq_n_s8(p1, 2), 6);
    int8x16_t t7 = vshrq_n_s8(p1, 6);

    if (!per32) {
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
        a0 = vdotq_s32(a0, t0, vld1q_s8(q0 + 0));   a1 = vdotq_s32(a1, t0, vld1q_s8(q1 + 0));
        a0 = vdotq_s32(a0, t1, vld1q_s8(q0 + 16));  a1 = vdotq_s32(a1, t1, vld1q_s8(q1 + 16));
        a0 = vdotq_s32(a0, t2, vld1q_s8(q0 + 32));  a1 = vdotq_s32(a1, t2, vld1q_s8(q1 + 32));
        a0 = vdotq_s32(a0, t3, vld1q_s8(q0 + 48));  a1 = vdotq_s32(a1, t3, vld1q_s8(q1 + 48));
        a0 = vdotq_s32(a0, t4, vld1q_s8(q0 + 64));  a1 = vdotq_s32(a1, t4, vld1q_s8(q1 + 64));
        a0 = vdotq_s32(a0, t5, vld1q_s8(q0 + 80));  a1 = vdotq_s32(a1, t5, vld1q_s8(q1 + 80));
        a0 = vdotq_s32(a0, t6, vld1q_s8(q0 + 96));  a1 = vdotq_s32(a1, t6, vld1q_s8(q1 + 96));
        a0 = vdotq_s32(a0, t7, vld1q_s8(q0 + 112)); a1 = vdotq_s32(a1, t7, vld1q_s8(q1 + 112));
        *out_s0 = vaddvq_s32(a0);
        *out_s1 = vaddvq_s32(a1);
    } else {
        out_s32_0[0] = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), t0, vld1q_s8(q0 + 0)), t1, vld1q_s8(q0 + 16)));
        out_s32_0[1] = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), t2, vld1q_s8(q0 + 32)), t3, vld1q_s8(q0 + 48)));
        out_s32_0[2] = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), t4, vld1q_s8(q0 + 64)), t5, vld1q_s8(q0 + 80)));
        out_s32_0[3] = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), t6, vld1q_s8(q0 + 96)), t7, vld1q_s8(q0 + 112)));
        out_s32_1[0] = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), t0, vld1q_s8(q1 + 0)), t1, vld1q_s8(q1 + 16)));
        out_s32_1[1] = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), t2, vld1q_s8(q1 + 32)), t3, vld1q_s8(q1 + 48)));
        out_s32_1[2] = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), t4, vld1q_s8(q1 + 64)), t5, vld1q_s8(q1 + 80)));
        out_s32_1[3] = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), t6, vld1q_s8(q1 + 96)), t7, vld1q_s8(q1 + 112)));
    }
}
#endif /* TS_HAVE_NEON && TS_HAVE_SDOT */

/* Portable / LUT243 exact 128-weight plane dot (also handles 2bit on non-SDOT hosts). */
static inline void dot_plane128_lut243_m1(
    const uint8_t *blk,
    const int8_t *q,
    int32_t *out_sum128,
    int32_t out_sum32[4],
    int per32
) {
    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (uint32_t m = 0; m < 16u; ++m) {
        const int8_t *t = g_lut5[blk[m]];
        s0 += (int32_t)t[0] * q[m] + (int32_t)t[1] * q[16u + m];
        s1 += (int32_t)t[2] * q[32u + m] + (int32_t)t[3] * q[48u + m];
        s2 += (int32_t)t[4] * q[64u + m];
    }
    for (uint32_t m = 0; m < 8u; ++m) {
        const int8_t *t = g_lut5[blk[16u + m]];
        s2 += (int32_t)t[0] * q[80u + m] + (int32_t)t[1] * q[88u + m];
        s3 += (int32_t)t[2] * q[96u + m] + (int32_t)t[3] * q[104u + m] + (int32_t)t[4] * q[112u + m];
    }
    for (uint32_t m = 0; m < 2u; ++m) {
        const int8_t *t = g_lut5[blk[24u + m]];
        s3 += (int32_t)t[0] * q[120u + m] + (int32_t)t[1] * q[122u + m]
            + (int32_t)t[2] * q[124u + m] + (int32_t)t[3] * q[126u + m];
    }
    if (!per32) {
        *out_sum128 = s0 + s1 + s2 + s3;
    } else {
        out_sum32[0] = s0; out_sum32[1] = s1; out_sum32[2] = s2; out_sum32[3] = s3;
    }
}

static inline void dot_plane128_lut243_m2(
    const uint8_t *blk,
    const int8_t *q0,
    const int8_t *q1,
    int32_t *out_s0,
    int32_t *out_s1,
    int32_t out_s32_0[4],
    int32_t out_s32_1[4],
    int per32
) {
    int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    int32_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    for (uint32_t m = 0; m < 16u; ++m) {
        const int8_t *t = g_lut5[blk[m]];
        a0 += (int32_t)t[0] * q0[m] + (int32_t)t[1] * q0[16u + m];
        b0 += (int32_t)t[0] * q1[m] + (int32_t)t[1] * q1[16u + m];
        a1 += (int32_t)t[2] * q0[32u + m] + (int32_t)t[3] * q0[48u + m];
        b1 += (int32_t)t[2] * q1[32u + m] + (int32_t)t[3] * q1[48u + m];
        a2 += (int32_t)t[4] * q0[64u + m];
        b2 += (int32_t)t[4] * q1[64u + m];
    }
    for (uint32_t m = 0; m < 8u; ++m) {
        const int8_t *t = g_lut5[blk[16u + m]];
        a2 += (int32_t)t[0] * q0[80u + m] + (int32_t)t[1] * q0[88u + m];
        b2 += (int32_t)t[0] * q1[80u + m] + (int32_t)t[1] * q1[88u + m];
        a3 += (int32_t)t[2] * q0[96u + m] + (int32_t)t[3] * q0[104u + m] + (int32_t)t[4] * q0[112u + m];
        b3 += (int32_t)t[2] * q1[96u + m] + (int32_t)t[3] * q1[104u + m] + (int32_t)t[4] * q1[112u + m];
    }
    for (uint32_t m = 0; m < 2u; ++m) {
        const int8_t *t = g_lut5[blk[24u + m]];
        a3 += (int32_t)t[0] * q0[120u + m] + (int32_t)t[1] * q0[122u + m]
            + (int32_t)t[2] * q0[124u + m] + (int32_t)t[3] * q0[126u + m];
        b3 += (int32_t)t[0] * q1[120u + m] + (int32_t)t[1] * q1[122u + m]
            + (int32_t)t[2] * q1[124u + m] + (int32_t)t[3] * q1[126u + m];
    }
    if (!per32) {
        *out_s0 = a0 + a1 + a2 + a3;
        *out_s1 = b0 + b1 + b2 + b3;
    } else {
        out_s32_0[0] = a0; out_s32_0[1] = a1; out_s32_0[2] = a2; out_s32_0[3] = a3;
        out_s32_1[0] = b0; out_s32_1[1] = b1; out_s32_1[2] = b2; out_s32_1[3] = b3;
    }
}

#if !(TS_HAVE_NEON && TS_HAVE_SDOT)
static inline void dot_plane128_2bit_scalar_m1(
    const uint8_t *blk34,
    const int8_t *q,
    int32_t *out_sum128,
    int32_t out_sum32[4],
    int per32
) {
    int32_t s[4] = { 0, 0, 0, 0 };
    for (uint32_t half = 0; half < 2u; ++half) {
        const uint8_t *p = blk34 + half * 16u;
        const int8_t *qh = q + half * 64u;
        for (uint32_t i = 0; i < 16u; ++i) {
            int8_t b = (int8_t)p[i];
            int8_t t0 = (int8_t)((int8_t)(b << 6) >> 6);
            int8_t t1 = (int8_t)((int8_t)(b << 4) >> 6);
            int8_t t2 = (int8_t)((int8_t)(b << 2) >> 6);
            int8_t t3 = (int8_t)(b >> 6);
            s[half * 2u + 0u] += (int32_t)t0 * qh[i] + (int32_t)t1 * qh[16u + i];
            s[half * 2u + 1u] += (int32_t)t2 * qh[32u + i] + (int32_t)t3 * qh[48u + i];
        }
    }
    if (!per32) *out_sum128 = s[0] + s[1] + s[2] + s[3];
    else { out_sum32[0] = s[0]; out_sum32[1] = s[1]; out_sum32[2] = s[2]; out_sum32[3] = s[3]; }
}
#endif

/*
 * Piece 4 (TF_VK_CPU_INT8_EXPERTS=2): Zero-skipping add/sub kernels (zero multiplies!).
 *
 * Strategy A (PER_TOKEN, PER_128, PER_EXPERT_CALL):
 *   Precompute L1/L2-resident activation-sum LUT per 128-K group:
 *     act_lut[b][m][byte] = sum_{d} trit(byte, d) * q[b*128 + pos(m, d)]  (pure add/sub, int16_t)
 *   Built once per layer/expert input (~52-208 KB, amortized across 1024-2048 rows).
 *   Every 128-weight plane dot product is then 26 table lookups + 26 int32 additions (zero multiplies,
 *   zero trit unpacking, zero zero-trit work, zero extra weight RAM!).
 *
 * Strategy B (PER_32):
 *   Sign-mask add/sub kernel skipping zero trits directly (add where t==+1, subtract where t==-1,
 *   zero multiplies; branchless NEON mask add/sub on arm64).
 */
#define TS_ACT_LUT_STRIDE (26u * 256u)

static inline void build_act_lut_5(int16_t q0, int16_t q1, int16_t q2, int16_t q3, int16_t q4, int16_t *dst) {
    int16_t s2a[9] = {
        (int16_t)(-q0 - q1), (int16_t)(-q0), (int16_t)(-q0 + q1),
        (int16_t)(-q1),      0,              (int16_t)(q1),
        (int16_t)(q0 - q1),  (int16_t)(q0),  (int16_t)(q0 + q1)
    };
    int16_t s2b[9] = {
        (int16_t)(-q2 - q3), (int16_t)(-q2), (int16_t)(-q2 + q3),
        (int16_t)(-q3),      0,              (int16_t)(q3),
        (int16_t)(q2 - q3),  (int16_t)(q2),  (int16_t)(q2 + q3)
    };
    int16_t s5[243];
    for (uint32_t a = 0; a < 9u; ++a) {
        int16_t va = s2a[a];
        for (uint32_t b = 0; b < 9u; ++b) {
            int16_t v4 = (int16_t)(va + s2b[b]);
            uint32_t base = (a * 9u + b) * 3u;
            s5[base + 0u] = (int16_t)(v4 - q4);
            s5[base + 1u] = v4;
            s5[base + 2u] = (int16_t)(v4 + q4);
        }
    }
    for (uint32_t bv = 0; bv < 256u; ++bv) {
        dst[bv] = s5[g_bv_to_243[bv]];
    }
}

static inline void build_act_lut_4(int16_t q0, int16_t q1, int16_t q2, int16_t q3, int16_t *dst) {
    int16_t s2a[9] = {
        (int16_t)(-q0 - q1), (int16_t)(-q0), (int16_t)(-q0 + q1),
        (int16_t)(-q1),      0,              (int16_t)(q1),
        (int16_t)(q0 - q1),  (int16_t)(q0),  (int16_t)(q0 + q1)
    };
    int16_t s2b[9] = {
        (int16_t)(-q2 - q3), (int16_t)(-q2), (int16_t)(-q2 + q3),
        (int16_t)(-q3),      0,              (int16_t)(q3),
        (int16_t)(q2 - q3),  (int16_t)(q2),  (int16_t)(q2 + q3)
    };
    int16_t s4[81];
    for (uint32_t a = 0; a < 9u; ++a) {
        int16_t va = s2a[a];
        for (uint32_t b = 0; b < 9u; ++b) {
            s4[a * 9u + b] = (int16_t)(va + s2b[b]);
        }
    }
    for (uint32_t bv = 0; bv < 256u; ++bv) {
        dst[bv] = s4[g_bv_to_81[bv]];
    }
}

static void build_act_lut_k(const int8_t *q, uint32_t K, int16_t *lut_out) {
    uint32_t nb = K / 128u;
    for (uint32_t b = 0; b < nb; ++b) {
        const int8_t *qb = q + (size_t)b * 128u;
        int16_t *lb = lut_out + (size_t)b * TS_ACT_LUT_STRIDE;
        for (uint32_t m = 0; m < 16u; ++m) {
            build_act_lut_5(qb[m], qb[16u + m], qb[32u + m], qb[48u + m], qb[64u + m],
                            lb + (size_t)m * 256u);
        }
        for (uint32_t m = 0; m < 8u; ++m) {
            build_act_lut_5(qb[80u + m], qb[88u + m], qb[96u + m], qb[104u + m], qb[112u + m],
                            lb + (size_t)(16u + m) * 256u);
        }
        for (uint32_t m = 0; m < 2u; ++m) {
            build_act_lut_4(qb[120u + m], qb[122u + m], qb[124u + m], qb[126u + m],
                            lb + (size_t)(24u + m) * 256u);
        }
    }
}

static inline int32_t dot_plane128_zskip_lut_m1(const uint8_t *blk, const int16_t *lb) {
    int32_t s = 0;
    s += lb[0u * 256u + blk[0]]   + lb[1u * 256u + blk[1]]   + lb[2u * 256u + blk[2]]   + lb[3u * 256u + blk[3]];
    s += lb[4u * 256u + blk[4]]   + lb[5u * 256u + blk[5]]   + lb[6u * 256u + blk[6]]   + lb[7u * 256u + blk[7]];
    s += lb[8u * 256u + blk[8]]   + lb[9u * 256u + blk[9]]   + lb[10u * 256u + blk[10]] + lb[11u * 256u + blk[11]];
    s += lb[12u * 256u + blk[12]] + lb[13u * 256u + blk[13]] + lb[14u * 256u + blk[14]] + lb[15u * 256u + blk[15]];
    s += lb[16u * 256u + blk[16]] + lb[17u * 256u + blk[17]] + lb[18u * 256u + blk[18]] + lb[19u * 256u + blk[19]];
    s += lb[20u * 256u + blk[20]] + lb[21u * 256u + blk[21]] + lb[22u * 256u + blk[22]] + lb[23u * 256u + blk[23]];
    s += lb[24u * 256u + blk[24]] + lb[25u * 256u + blk[25]];
    return s;
}

#if TS_HAVE_NEON
static inline int8x16_t neon_trit_from_u8(uint8x16_t x) {
    const uint8x16_t v86 = vdupq_n_u8(86u);
    const uint8x16_t v171 = vdupq_n_u8(171u);
    const int8x16_t v_neg1 = vdupq_n_s8(-1);
    int8x16_t c1 = vreinterpretq_s8_u8(vcgeq_u8(x, v86));
    int8x16_t c2 = vreinterpretq_s8_u8(vcgeq_u8(x, v171));
    return vsubq_s8(v_neg1, vaddq_s8(c1, c2));
}

static inline int16x8_t neon_zskip_addsub_16(int16x8_t acc, int8x16_t t, int8x16_t q) {
    int8x16_t z = vdupq_n_s8(0);
    int8x16_t pos = vandq_s8(q, vreinterpretq_s8_u8(vcgtq_s8(t, z)));
    int8x16_t neg = vandq_s8(q, vreinterpretq_s8_u8(vcltq_s8(t, z)));
    acc = vpadalq_s8(acc, pos);
    acc = vsubq_s16(acc, vpaddlq_s8(neg));
    return acc;
}
#endif

static inline void dot_plane128_zskip_signmask_per32(const uint8_t *blk, const int8_t *q, int32_t out_sum32[4]) {
#if TS_HAVE_NEON
    uint8x16_t x = vld1q_u8(blk);
    int8x16_t t0 = neon_trit_from_u8(x);
    int16x8_t a0 = neon_zskip_addsub_16(vdupq_n_s16(0), t0, vld1q_s8(q + 0));
    x = vaddq_u8(x, vaddq_u8(x, x));
    int8x16_t t1 = neon_trit_from_u8(x);
    a0 = neon_zskip_addsub_16(a0, t1, vld1q_s8(q + 16));

    x = vaddq_u8(x, vaddq_u8(x, x));
    int8x16_t t2 = neon_trit_from_u8(x);
    int16x8_t a1 = neon_zskip_addsub_16(vdupq_n_s16(0), t2, vld1q_s8(q + 32));
    x = vaddq_u8(x, vaddq_u8(x, x));
    int8x16_t t3 = neon_trit_from_u8(x);
    a1 = neon_zskip_addsub_16(a1, t3, vld1q_s8(q + 48));

    x = vaddq_u8(x, vaddq_u8(x, x));
    int8x16_t t4 = neon_trit_from_u8(x);
    int16x8_t a2 = neon_zskip_addsub_16(vdupq_n_s16(0), t4, vld1q_s8(q + 64));

    int8_t tail_t[48];
    for (uint32_t m = 0; m < 8u; ++m) {
        const int8_t *tt = g_lut5[blk[16u + m]];
        tail_t[0u + m] = tt[0];
        tail_t[8u + m] = tt[1];
        tail_t[16u + m] = tt[2];
        tail_t[24u + m] = tt[3];
        tail_t[32u + m] = tt[4];
    }
    for (uint32_t m = 0; m < 2u; ++m) {
        const int8_t *tt = g_lut5[blk[24u + m]];
        tail_t[40u + m] = tt[0];
        tail_t[42u + m] = tt[1];
        tail_t[44u + m] = tt[2];
        tail_t[46u + m] = tt[3];
    }
    a2 = neon_zskip_addsub_16(a2, vld1q_s8(tail_t + 0), vld1q_s8(q + 80));
    int16x8_t a3 = neon_zskip_addsub_16(vdupq_n_s16(0), vld1q_s8(tail_t + 16), vld1q_s8(q + 96));
    a3 = neon_zskip_addsub_16(a3, vld1q_s8(tail_t + 32), vld1q_s8(q + 112));

    out_sum32[0] = vaddlvq_s16(a0);
    out_sum32[1] = vaddlvq_s16(a1);
    out_sum32[2] = vaddlvq_s16(a2);
    out_sum32[3] = vaddlvq_s16(a3);
#else
    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (uint32_t m = 0; m < 16u; ++m) {
        const int8_t *t = g_lut5[blk[m]];
        if (t[0] != 0) s0 += (t[0] > 0) ? (int32_t)q[m] : -(int32_t)q[m];
        if (t[1] != 0) s0 += (t[1] > 0) ? (int32_t)q[16u + m] : -(int32_t)q[16u + m];
        if (t[2] != 0) s1 += (t[2] > 0) ? (int32_t)q[32u + m] : -(int32_t)q[32u + m];
        if (t[3] != 0) s1 += (t[3] > 0) ? (int32_t)q[48u + m] : -(int32_t)q[48u + m];
        if (t[4] != 0) s2 += (t[4] > 0) ? (int32_t)q[64u + m] : -(int32_t)q[64u + m];
    }
    for (uint32_t m = 0; m < 8u; ++m) {
        const int8_t *t = g_lut5[blk[16u + m]];
        if (t[0] != 0) s2 += (t[0] > 0) ? (int32_t)q[80u + m] : -(int32_t)q[80u + m];
        if (t[1] != 0) s2 += (t[1] > 0) ? (int32_t)q[88u + m] : -(int32_t)q[88u + m];
        if (t[2] != 0) s3 += (t[2] > 0) ? (int32_t)q[96u + m] : -(int32_t)q[96u + m];
        if (t[3] != 0) s3 += (t[3] > 0) ? (int32_t)q[104u + m] : -(int32_t)q[104u + m];
        if (t[4] != 0) s3 += (t[4] > 0) ? (int32_t)q[112u + m] : -(int32_t)q[112u + m];
    }
    for (uint32_t m = 0; m < 2u; ++m) {
        const int8_t *t = g_lut5[blk[24u + m]];
        if (t[0] != 0) s3 += (t[0] > 0) ? (int32_t)q[120u + m] : -(int32_t)q[120u + m];
        if (t[1] != 0) s3 += (t[1] > 0) ? (int32_t)q[122u + m] : -(int32_t)q[122u + m];
        if (t[2] != 0) s3 += (t[2] > 0) ? (int32_t)q[124u + m] : -(int32_t)q[124u + m];
        if (t[3] != 0) s3 += (t[3] > 0) ? (int32_t)q[126u + m] : -(int32_t)q[126u + m];
    }
    out_sum32[0] = s0; out_sum32[1] = s1; out_sum32[2] = s2; out_sum32[3] = s3;
#endif
}

static inline float dot_row_m1(
    const uint8_t *row,
    uint32_t K,
    uint32_t planes,
    const int8_t *q,
    const int16_t *act_lut,
    const float *sc,
    TsInt8Grain grain,
    TsCpuInt8Layout layout
) {
    uint32_t nb = K / 128u;
    uint32_t pbytes = (layout == TS_CPU_LAYOUT_2BIT) ? 34u : 28u;
    uint32_t d_off = (layout == TS_CPU_LAYOUT_2BIT) ? 32u : 26u;
    int per32 = (grain == TS_INT8_GRAIN_PER_32);
    float acc = 0.0f;

    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = row + (size_t)b * planes * pbytes;
        const int8_t *qb = q + (size_t)b * 128u;
        const int16_t *lb = act_lut ? (act_lut + (size_t)b * TS_ACT_LUT_STRIDE) : NULL;
        float sa = (grain == TS_INT8_GRAIN_PER_128) ? sc[b] : sc[0];
        for (uint32_t p = 0; p < planes; ++p) {
            const uint8_t *pl = blk + (size_t)p * pbytes;
            uint16_t db = (uint16_t)((uint16_t)pl[d_off] | ((uint16_t)pl[d_off + 1u] << 8u));
            float d = ts_fp16_to_f32(db);
            int32_t sum128 = 0;
            int32_t sum32[4] = { 0, 0, 0, 0 };
            if (layout == TS_CPU_LAYOUT_ZERO_SKIP) {
                if (!per32 && lb) {
                    sum128 = dot_plane128_zskip_lut_m1(pl, lb);
                } else {
                    dot_plane128_zskip_signmask_per32(pl, qb, sum32);
                    if (!per32) sum128 = sum32[0] + sum32[1] + sum32[2] + sum32[3];
                }
            } else if (layout == TS_CPU_LAYOUT_2BIT) {
#if TS_HAVE_NEON && TS_HAVE_SDOT
                dot_plane128_2bit_sdot_m1(pl, qb, &sum128, sum32, per32);
#else
                dot_plane128_2bit_scalar_m1(pl, qb, &sum128, sum32, per32);
#endif
            } else if (layout == TS_CPU_LAYOUT_DIRECT) {
#if TS_HAVE_NEON && TS_HAVE_SDOT
                dot_plane128_direct_sdot_m1(pl, qb, &sum128, sum32, per32);
#else
                dot_plane128_lut243_m1(pl, qb, &sum128, sum32, per32);
#endif
            } else {
                dot_plane128_lut243_m1(pl, qb, &sum128, sum32, per32);
            }
            if (!per32) {
                float term = (float)sum128 * (d * sa);
                acc = acc + term;
            } else {
                for (uint32_t sb = 0; sb < 4u; ++sb) {
                    float term = (float)sum32[sb] * (d * sc[b * 4u + sb]);
                    acc = acc + term;
                }
            }
        }
    }
    return acc;
}

static inline void dot_row_m2(
    const uint8_t *row,
    uint32_t K,
    uint32_t planes,
    const int8_t *q0,
    const int8_t *q1,
    const int16_t *act_lut0,
    const int16_t *act_lut1,
    const float *sc0,
    const float *sc1,
    TsInt8Grain grain,
    TsCpuInt8Layout layout,
    float *out0,
    float *out1
) {
    uint32_t nb = K / 128u;
    uint32_t pbytes = (layout == TS_CPU_LAYOUT_2BIT) ? 34u : 28u;
    uint32_t d_off = (layout == TS_CPU_LAYOUT_2BIT) ? 32u : 26u;
    int per32 = (grain == TS_INT8_GRAIN_PER_32);
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = row + (size_t)b * planes * pbytes;
        const int8_t *qb0 = q0 + (size_t)b * 128u;
        const int8_t *qb1 = q1 + (size_t)b * 128u;
        const int16_t *lb0 = act_lut0 ? (act_lut0 + (size_t)b * TS_ACT_LUT_STRIDE) : NULL;
        const int16_t *lb1 = act_lut1 ? (act_lut1 + (size_t)b * TS_ACT_LUT_STRIDE) : NULL;
        float sa0 = (grain == TS_INT8_GRAIN_PER_128) ? sc0[b] : sc0[0];
        float sa1 = (grain == TS_INT8_GRAIN_PER_128) ? sc1[b] : sc1[0];
        for (uint32_t p = 0; p < planes; ++p) {
            const uint8_t *pl = blk + (size_t)p * pbytes;
            uint16_t db = (uint16_t)((uint16_t)pl[d_off] | ((uint16_t)pl[d_off + 1u] << 8u));
            float d = ts_fp16_to_f32(db);
            int32_t s0 = 0, s1 = 0;
            int32_t s32_0[4] = { 0, 0, 0, 0 };
            int32_t s32_1[4] = { 0, 0, 0, 0 };
            if (layout == TS_CPU_LAYOUT_ZERO_SKIP) {
                if (!per32 && lb0 && lb1) {
                    s0 = dot_plane128_zskip_lut_m1(pl, lb0);
                    s1 = dot_plane128_zskip_lut_m1(pl, lb1);
                } else {
                    dot_plane128_zskip_signmask_per32(pl, qb0, s32_0);
                    dot_plane128_zskip_signmask_per32(pl, qb1, s32_1);
                    if (!per32) {
                        s0 = s32_0[0] + s32_0[1] + s32_0[2] + s32_0[3];
                        s1 = s32_1[0] + s32_1[1] + s32_1[2] + s32_1[3];
                    }
                }
            } else if (layout == TS_CPU_LAYOUT_2BIT) {
#if TS_HAVE_NEON && TS_HAVE_SDOT
                dot_plane128_2bit_sdot_m2(pl, qb0, qb1, &s0, &s1, s32_0, s32_1, per32);
#else
                dot_plane128_2bit_scalar_m1(pl, qb0, &s0, s32_0, per32);
                dot_plane128_2bit_scalar_m1(pl, qb1, &s1, s32_1, per32);
#endif
            } else if (layout == TS_CPU_LAYOUT_DIRECT) {
#if TS_HAVE_NEON && TS_HAVE_SDOT
                dot_plane128_direct_sdot_m2(pl, qb0, qb1, &s0, &s1, s32_0, s32_1, per32);
#else
                dot_plane128_lut243_m2(pl, qb0, qb1, &s0, &s1, s32_0, s32_1, per32);
#endif
            } else {
                dot_plane128_lut243_m2(pl, qb0, qb1, &s0, &s1, s32_0, s32_1, per32);
            }
            if (!per32) {
                acc0 = acc0 + ((float)s0 * (d * sa0));
                acc1 = acc1 + ((float)s1 * (d * sa1));
            } else {
                for (uint32_t sb = 0; sb < 4u; ++sb) {
                    acc0 = acc0 + ((float)s32_0[sb] * (d * sc0[b * 4u + sb]));
                    acc1 = acc1 + ((float)s32_1[sb] * (d * sc1[b * 4u + sb]));
                }
            }
        }
    }
    *out0 = acc0;
    *out1 = acc1;
}

/* ======================== Persistent worker pool for low-latency M=1..2 ======================== */

#define TS_CPU_MAX_THREADS 8u

typedef struct RowTask {
    int kind; /* 0 = gate_up, 1 = down */
    const uint8_t *w_base;
    const uint8_t *up_base; /* gate_up only */
    size_t row_bytes;
    uint32_t N;
    uint32_t K;
    uint32_t planes;
    uint32_t M;
    const int8_t *q0;
    const int8_t *q1;
    const int16_t *act_lut0;
    const int16_t *act_lut1;
    const float *sc0;
    const float *sc1;
    TsInt8Grain grain;
    TsCpuInt8Layout layout;
    float *out0;
    float *out1;
    uint16_t *out0_bf16;
    uint16_t *out1_bf16;
} RowTask;

struct TsCpuInt8Ctx {
    uint32_t n_threads;
    uint32_t d_model;
    uint32_t d_ff;
    pthread_t threads[TS_CPU_MAX_THREADS];
    pthread_mutex_t mu;
    pthread_cond_t cv_go;
    pthread_cond_t cv_done;
    uint64_t gen;
    uint32_t active_workers;
    uint32_t done_workers;
    int stop;
    RowTask task;
    /* Pre-allocated scratch for up to M=2 */
    float *xr;
    int8_t *xq;
    float *xsc;
    float *h;
    float *hr;
    int8_t *hq;
    float *hsc;
    int16_t *act_lut_in;
    int16_t *act_lut_mid;
    uint8_t *tmp_2bit;
    size_t tmp_2bit_cap;
};

static void run_row_slice(const RowTask *t, uint32_t r0, uint32_t r1) {
    if (t->kind == 0) {
        if (t->M == 2u) {
            for (uint32_t r = r0; r < r1; ++r) {
                float g0, g1, u0, u1;
                dot_row_m2(t->w_base + (size_t)r * t->row_bytes, t->K, t->planes,
                           t->q0, t->q1, t->act_lut0, t->act_lut1, t->sc0, t->sc1, t->grain, t->layout, &g0, &g1);
                dot_row_m2(t->up_base + (size_t)r * t->row_bytes, t->K, t->planes,
                           t->q0, t->q1, t->act_lut0, t->act_lut1, t->sc0, t->sc1, t->grain, t->layout, &u0, &u1);
                t->out0[r] = ts_silu_f32(g0) * u0;
                t->out1[r] = ts_silu_f32(g1) * u1;
            }
        } else {
            for (uint32_t r = r0; r < r1; ++r) {
                float g = dot_row_m1(t->w_base + (size_t)r * t->row_bytes, t->K, t->planes,
                                     t->q0, t->act_lut0, t->sc0, t->grain, t->layout);
                float u = dot_row_m1(t->up_base + (size_t)r * t->row_bytes, t->K, t->planes,
                                     t->q0, t->act_lut0, t->sc0, t->grain, t->layout);
                t->out0[r] = ts_silu_f32(g) * u;
            }
        }
    } else {
        if (t->M == 2u) {
            for (uint32_t c = r0; c < r1; ++c) {
                float y0, y1;
                dot_row_m2(t->w_base + (size_t)c * t->row_bytes, t->K, t->planes,
                           t->q0, t->q1, t->act_lut0, t->act_lut1, t->sc0, t->sc1, t->grain, t->layout, &y0, &y1);
                if (t->out0) t->out0[c] = y0;
                if (t->out1) t->out1[c] = y1;
                if (t->out0_bf16) t->out0_bf16[c] = ts_f32_to_bf16_rne(y0);
                if (t->out1_bf16) t->out1_bf16[c] = ts_f32_to_bf16_rne(y1);
            }
        } else {
            for (uint32_t c = r0; c < r1; ++c) {
                float y = dot_row_m1(t->w_base + (size_t)c * t->row_bytes, t->K, t->planes,
                                     t->q0, t->act_lut0, t->sc0, t->grain, t->layout);
                if (t->out0) t->out0[c] = y;
                if (t->out0_bf16) t->out0_bf16[c] = ts_f32_to_bf16_rne(y);
            }
        }
    }
}

typedef struct WorkerArg {
    TsCpuInt8Ctx *ctx;
    uint32_t tid;
} WorkerArg;

static void *worker_main(void *arg) {
    WorkerArg wa = *(WorkerArg *)arg;
    free(arg);
    TsCpuInt8Ctx *ctx = wa.ctx;
    uint32_t tid = wa.tid;
    uint64_t my_gen = 0;

    pthread_mutex_lock(&ctx->mu);
    for (;;) {
        while (!ctx->stop && ctx->gen == my_gen) {
            pthread_cond_wait(&ctx->cv_go, &ctx->mu);
        }
        if (ctx->stop) break;
        my_gen = ctx->gen;
        RowTask task = ctx->task;
        uint32_t nt = ctx->active_workers;
        pthread_mutex_unlock(&ctx->mu);

        if (tid < nt) {
            uint32_t r0 = (uint32_t)(((uint64_t)task.N * tid) / nt);
            uint32_t r1 = (uint32_t)(((uint64_t)task.N * (tid + 1u)) / nt);
            if (r1 > r0) run_row_slice(&task, r0, r1);
        }

        pthread_mutex_lock(&ctx->mu);
        ctx->done_workers++;
        if (ctx->done_workers >= ctx->n_threads - 1u) {
            pthread_cond_signal(&ctx->cv_done);
        }
    }
    pthread_mutex_unlock(&ctx->mu);
    return NULL;
}

static void dispatch_rows(TsCpuInt8Ctx *ctx, const RowTask *task) {
    if (!ctx || ctx->n_threads <= 1u || task->N < 32u) {
        run_row_slice(task, 0u, task->N);
        return;
    }
    uint32_t nt = ctx->n_threads;
    pthread_mutex_lock(&ctx->mu);
    ctx->task = *task;
    ctx->active_workers = nt;
    ctx->done_workers = 0;
    ctx->gen++;
    pthread_cond_broadcast(&ctx->cv_go);
    pthread_mutex_unlock(&ctx->mu);

    /* Main thread runs slice 0 */
    uint32_t r1 = (uint32_t)((uint64_t)task->N / nt);
    if (r1 > 0u) run_row_slice(task, 0u, r1);

    pthread_mutex_lock(&ctx->mu);
    while (ctx->done_workers < ctx->n_threads - 1u) {
        pthread_cond_wait(&ctx->cv_done, &ctx->mu);
    }
    pthread_mutex_unlock(&ctx->mu);
}

TsCpuInt8Ctx *ts_cpu_int8_create(uint32_t n_threads, uint32_t d_model, uint32_t d_ff) {
    pthread_once(&g_lut_once, init_lut5);
    if (n_threads < 1u) n_threads = 1u;
    if (n_threads > TS_CPU_MAX_THREADS) n_threads = TS_CPU_MAX_THREADS;
    TsCpuInt8Ctx *ctx = (TsCpuInt8Ctx *)calloc(1, sizeof(TsCpuInt8Ctx));
    if (!ctx) return NULL;
    ctx->n_threads = n_threads;
    ctx->d_model = d_model;
    ctx->d_ff = d_ff;
    pthread_mutex_init(&ctx->mu, NULL);
    pthread_cond_init(&ctx->cv_go, NULL);
    pthread_cond_init(&ctx->cv_done, NULL);

    ctx->xr = (float *)malloc(2u * d_model * sizeof(float));
    ctx->xq = (int8_t *)malloc(2u * d_model);
    ctx->xsc = (float *)malloc(2u * (d_model / 32u) * sizeof(float));
    ctx->h = (float *)malloc(2u * d_ff * sizeof(float));
    ctx->hr = (float *)malloc(2u * d_ff * sizeof(float));
    ctx->hq = (int8_t *)malloc(2u * d_ff);
    ctx->hsc = (float *)malloc(2u * (d_ff / 32u) * sizeof(float));
    ctx->act_lut_in = (int16_t *)malloc(2u * (size_t)(d_model / 128u) * TS_ACT_LUT_STRIDE * sizeof(int16_t));
    ctx->act_lut_mid = (int16_t *)malloc(2u * (size_t)(d_ff / 128u) * TS_ACT_LUT_STRIDE * sizeof(int16_t));
    if (!ctx->xr || !ctx->xq || !ctx->xsc || !ctx->h || !ctx->hr || !ctx->hq || !ctx->hsc ||
        !ctx->act_lut_in || !ctx->act_lut_mid) {
        ts_cpu_int8_destroy(ctx);
        return NULL;
    }

    for (uint32_t t = 1u; t < n_threads; ++t) {
        WorkerArg *wa = (WorkerArg *)malloc(sizeof(WorkerArg));
        if (!wa) { ctx->n_threads = t; break; }
        wa->ctx = ctx;
        wa->tid = t;
        if (pthread_create(&ctx->threads[t], NULL, worker_main, wa) != 0) {
            free(wa);
            ctx->n_threads = t;
            break;
        }
    }
    return ctx;
}

void ts_cpu_int8_destroy(TsCpuInt8Ctx *ctx) {
    if (!ctx) return;
    if (ctx->n_threads > 1u) {
        pthread_mutex_lock(&ctx->mu);
        ctx->stop = 1;
        pthread_cond_broadcast(&ctx->cv_go);
        pthread_mutex_unlock(&ctx->mu);
        for (uint32_t t = 1u; t < ctx->n_threads; ++t) {
            pthread_join(ctx->threads[t], NULL);
        }
    }
    pthread_cond_destroy(&ctx->cv_done);
    pthread_cond_destroy(&ctx->cv_go);
    pthread_mutex_destroy(&ctx->mu);
    free(ctx->xr); free(ctx->xq); free(ctx->xsc);
    free(ctx->h); free(ctx->hr); free(ctx->hq); free(ctx->hsc);
    free(ctx->act_lut_in); free(ctx->act_lut_mid);
    free(ctx->tmp_2bit);
    free(ctx);
}

static const float *scale_ptr_for(const float *sc, uint32_t m, uint32_t K, TsInt8Grain grain) {
    switch (grain) {
        case TS_INT8_GRAIN_PER_TOKEN: return sc + m;
        case TS_INT8_GRAIN_PER_128: return sc + (size_t)m * (K / 128u);
        case TS_INT8_GRAIN_PER_32: return sc + (size_t)m * (K / 32u);
        case TS_INT8_GRAIN_PER_EXPERT_CALL: return sc;
    }
    return sc;
}

static int ensure_tmp_2bit(TsCpuInt8Ctx *ctx, size_t need) {
    if (ctx->tmp_2bit_cap >= need) return 0;
    uint8_t *p = (uint8_t *)realloc(ctx->tmp_2bit, need);
    if (!p) return -1;
    ctx->tmp_2bit = p;
    ctx->tmp_2bit_cap = need;
    return 0;
}

int ts_cpu_int8_run_expert_f32(
    TsCpuInt8Ctx *ctx,
    const uint16_t *x_bf16,
    uint32_t M,
    uint32_t x_stride,
    const TsExpertRecord *record,
    TsInt8Grain grain,
    TsCpuInt8Layout layout,
    const uint8_t *rec_2bit_gu,
    const uint8_t *rec_2bit_dn,
    float *y_f32,
    uint32_t y_stride,
    TsCpuInt8Prof *prof
) {
    pthread_once(&g_lut_once, init_lut5);
    if (!ctx || !x_bf16 || !record || !y_f32 || M == 0u || M > 2u) return -1;
    uint32_t D = record->d_model;
    uint32_t MI = record->d_ff;
    if (D != ctx->d_model || MI != ctx->d_ff) return -1;

    uint64_t t0 = prof ? ts_now_ns() : 0;
    for (uint32_t m = 0; m < M; ++m) {
        ts_rot_bf16_to_f32(x_bf16 + (size_t)m * x_stride, D, record->rot_in_dim, record->signs_in, ctx->xr + (size_t)m * D);
    }
    ts_int8_quantize_batch(ctx->xr, M, D, grain, ctx->xq, ctx->xsc);
    const int use_act_lut = (layout == TS_CPU_LAYOUT_ZERO_SKIP && grain != TS_INT8_GRAIN_PER_32);
    const size_t lut_in_tok = (size_t)(D / 128u) * TS_ACT_LUT_STRIDE;
    const size_t lut_mid_tok = (size_t)(MI / 128u) * TS_ACT_LUT_STRIDE;
    if (use_act_lut) {
        for (uint32_t m = 0; m < M; ++m) {
            build_act_lut_k(ctx->xq + (size_t)m * D, D, ctx->act_lut_in + (size_t)m * lut_in_tok);
        }
    }
    uint64_t t1 = prof ? ts_now_ns() : 0;
    if (prof) prof->quant_ns += (t1 - t0);

    const uint8_t *gu_ptr = record->gate_up;
    const uint8_t *dn_ptr = record->down;
    size_t gu_pbytes = (layout == TS_CPU_LAYOUT_2BIT) ? 34u : 28u;
    size_t dn_pbytes = gu_pbytes;
    if (layout == TS_CPU_LAYOUT_2BIT) {
        if (rec_2bit_gu && rec_2bit_dn) {
            gu_ptr = rec_2bit_gu;
            dn_ptr = rec_2bit_dn;
        } else {
            size_t gu_sz = (size_t)(2u * MI) * (D / 128u) * record->gate_up_planes * 34u;
            size_t dn_sz = (size_t)D * (MI / 128u) * record->down_planes * 34u;
            if (ensure_tmp_2bit(ctx, gu_sz + dn_sz) != 0) return -2;
            ts_cpu_int8_pack_2bit(record->gate_up, 2u * MI, D, record->gate_up_planes, ctx->tmp_2bit);
            ts_cpu_int8_pack_2bit(record->down, D, MI, record->down_planes, ctx->tmp_2bit + gu_sz);
            gu_ptr = ctx->tmp_2bit;
            dn_ptr = ctx->tmp_2bit + gu_sz;
        }
    }

    size_t gu_row_b = (size_t)(D / 128u) * record->gate_up_planes * gu_pbytes;
    RowTask t_gu = {
        .kind = 0,
        .w_base = gu_ptr,
        .up_base = gu_ptr + (size_t)MI * gu_row_b,
        .row_bytes = gu_row_b,
        .N = MI,
        .K = D,
        .planes = record->gate_up_planes,
        .M = M,
        .q0 = ctx->xq,
        .q1 = (M == 2u) ? (ctx->xq + D) : NULL,
        .act_lut0 = use_act_lut ? ctx->act_lut_in : NULL,
        .act_lut1 = (use_act_lut && M == 2u) ? (ctx->act_lut_in + lut_in_tok) : NULL,
        .sc0 = scale_ptr_for(ctx->xsc, 0u, D, grain),
        .sc1 = (M == 2u) ? scale_ptr_for(ctx->xsc, 1u, D, grain) : NULL,
        .grain = grain,
        .layout = layout,
        .out0 = ctx->h,
        .out1 = (M == 2u) ? (ctx->h + MI) : NULL,
        .out0_bf16 = NULL,
        .out1_bf16 = NULL
    };
    uint64_t t2 = prof ? ts_now_ns() : 0;
    dispatch_rows(ctx, &t_gu);
    uint64_t t3 = prof ? ts_now_ns() : 0;
    if (prof) prof->sum_ns += (t3 - t2);

    for (uint32_t m = 0; m < M; ++m) {
        ts_rot_f32(ctx->h + (size_t)m * MI, MI, record->rot_mid_dim, record->signs_mid, ctx->hr + (size_t)m * MI);
    }
    ts_int8_quantize_batch(ctx->hr, M, MI, grain, ctx->hq, ctx->hsc);
    if (use_act_lut) {
        for (uint32_t m = 0; m < M; ++m) {
            build_act_lut_k(ctx->hq + (size_t)m * MI, MI, ctx->act_lut_mid + (size_t)m * lut_mid_tok);
        }
    }
    uint64_t t4 = prof ? ts_now_ns() : 0;
    if (prof) prof->quant_ns += (t4 - t3);

    size_t dn_row_b = (size_t)(MI / 128u) * record->down_planes * dn_pbytes;
    RowTask t_dn = {
        .kind = 1,
        .w_base = dn_ptr,
        .up_base = NULL,
        .row_bytes = dn_row_b,
        .N = D,
        .K = MI,
        .planes = record->down_planes,
        .M = M,
        .q0 = ctx->hq,
        .q1 = (M == 2u) ? (ctx->hq + MI) : NULL,
        .act_lut0 = use_act_lut ? ctx->act_lut_mid : NULL,
        .act_lut1 = (use_act_lut && M == 2u) ? (ctx->act_lut_mid + lut_mid_tok) : NULL,
        .sc0 = scale_ptr_for(ctx->hsc, 0u, MI, grain),
        .sc1 = (M == 2u) ? scale_ptr_for(ctx->hsc, 1u, MI, grain) : NULL,
        .grain = grain,
        .layout = layout,
        .out0 = y_f32,
        .out1 = (M == 2u) ? (y_f32 + y_stride) : NULL,
        .out0_bf16 = NULL,
        .out1_bf16 = NULL
    };
    dispatch_rows(ctx, &t_dn);
    uint64_t t5 = prof ? ts_now_ns() : 0;
    if (prof) {
        prof->sum_ns += (t5 - t4);
        prof->experts += 1u;
    }
    return 0;
}

int ts_cpu_int8_run_step_jobs(
    TsCpuInt8Ctx *ctx,
    const uint16_t *x_bf16,
    uint32_t vectors,
    uint32_t d_model,
    uint32_t d_ff,
    uint32_t topk,
    uint32_t rot_in_dim,
    uint32_t rot_mid_dim,
    const int8_t *signs_in,
    const int8_t *signs_mid,
    TsInt8Grain grain,
    TsCpuInt8Layout layout,
    const TsCpuExpertJob *jobs,
    uint32_t n_jobs,
    uint16_t *ys_bf16,
    TsCpuInt8Prof *prof
) {
    pthread_once(&g_lut_once, init_lut5);
    if (!ctx || !x_bf16 || !ys_bf16 || vectors == 0u || vectors > 2u) return -1;
    if (n_jobs == 0u) return 0;
    if (d_model != ctx->d_model || d_ff != ctx->d_ff) return -1;

    /* Rotate all active input vectors ONCE per layer! */
    uint64_t tq0 = prof ? ts_now_ns() : 0;
    for (uint32_t v = 0; v < vectors; ++v) {
        ts_rot_bf16_to_f32(x_bf16 + (size_t)v * d_model, d_model, rot_in_dim, signs_in, ctx->xr + (size_t)v * d_model);
    }
    /* For non-PER_EXPERT_CALL grains, quantize input vectors ONCE per layer (shared across all jobs)! */
    const int use_act_lut = (layout == TS_CPU_LAYOUT_ZERO_SKIP && grain != TS_INT8_GRAIN_PER_32);
    const size_t lut_in_tok = (size_t)(d_model / 128u) * TS_ACT_LUT_STRIDE;
    const size_t lut_mid_tok = (size_t)(d_ff / 128u) * TS_ACT_LUT_STRIDE;
    if (grain != TS_INT8_GRAIN_PER_EXPERT_CALL) {
        ts_int8_quantize_batch(ctx->xr, vectors, d_model, grain, ctx->xq, ctx->xsc);
        if (use_act_lut) {
            for (uint32_t v = 0; v < vectors; ++v) {
                build_act_lut_k(ctx->xq + (size_t)v * d_model, d_model, ctx->act_lut_in + (size_t)v * lut_in_tok);
            }
        }
    }
    if (prof) prof->quant_ns += (ts_now_ns() - tq0);

    for (uint32_t ji = 0; ji < n_jobs; ++ji) {
        const TsCpuExpertJob *job = &jobs[ji];
        int has0 = (job->slot_t0 != 0xffffffffu);
        int has1 = (vectors == 2u && job->slot_t1 != 0xffffffffu);
        if (!has0 && !has1) continue;
        uint32_t M = (uint32_t)(has0 + has1);
        uint32_t planes = job->planes;
        if (planes != 1u && planes != 2u) return -1;

        size_t raw_gu_row = (size_t)(d_model / 128u) * planes * 28u;
        size_t raw_gu_bytes = (size_t)(2u * d_ff) * raw_gu_row;
        const uint8_t *gu_ptr = job->record;
        const uint8_t *dn_ptr = job->record + raw_gu_bytes;
        size_t pbytes = 28u;

        if (layout == TS_CPU_LAYOUT_2BIT) {
            size_t gu_sz = (size_t)(2u * d_ff) * (d_model / 128u) * planes * 34u;
            size_t dn_sz = (size_t)d_model * (d_ff / 128u) * planes * 34u;
            if (ensure_tmp_2bit(ctx, gu_sz + dn_sz) != 0) return -2;
            ts_cpu_int8_pack_2bit(gu_ptr, 2u * d_ff, d_model, planes, ctx->tmp_2bit);
            ts_cpu_int8_pack_2bit(dn_ptr, d_model, d_ff, planes, ctx->tmp_2bit + gu_sz);
            gu_ptr = ctx->tmp_2bit;
            dn_ptr = ctx->tmp_2bit + gu_sz;
            pbytes = 34u;
        }

        const int8_t *q0 = NULL, *q1 = NULL;
        const int16_t *al0 = NULL, *al1 = NULL;
        const float *sc0 = NULL, *sc1 = NULL;
        if (grain == TS_INT8_GRAIN_PER_EXPERT_CALL) {
            uint64_t tq1 = prof ? ts_now_ns() : 0;
            if (has0 && has1) {
                ts_int8_quantize_batch(ctx->xr, 2u, d_model, grain, ctx->xq, ctx->xsc);
                q0 = ctx->xq; q1 = ctx->xq + d_model;
                sc0 = ctx->xsc; sc1 = ctx->xsc;
                if (use_act_lut) {
                    build_act_lut_k(q0, d_model, ctx->act_lut_in);
                    build_act_lut_k(q1, d_model, ctx->act_lut_in + lut_in_tok);
                    al0 = ctx->act_lut_in;
                    al1 = ctx->act_lut_in + lut_in_tok;
                }
            } else {
                uint32_t v = has0 ? 0u : 1u;
                ts_int8_quantize_batch(ctx->xr + (size_t)v * d_model, 1u, d_model, grain, ctx->xq, ctx->xsc);
                q0 = ctx->xq; sc0 = ctx->xsc;
                if (use_act_lut) {
                    build_act_lut_k(q0, d_model, ctx->act_lut_in);
                    al0 = ctx->act_lut_in;
                }
            }
            if (prof) prof->quant_ns += (ts_now_ns() - tq1);
        } else {
            if (has0 && has1) {
                q0 = ctx->xq;
                q1 = ctx->xq + d_model;
                sc0 = scale_ptr_for(ctx->xsc, 0u, d_model, grain);
                sc1 = scale_ptr_for(ctx->xsc, 1u, d_model, grain);
                if (use_act_lut) {
                    al0 = ctx->act_lut_in;
                    al1 = ctx->act_lut_in + lut_in_tok;
                }
            } else {
                uint32_t v = has0 ? 0u : 1u;
                q0 = ctx->xq + (size_t)v * d_model;
                sc0 = scale_ptr_for(ctx->xsc, v, d_model, grain);
                if (use_act_lut) {
                    al0 = ctx->act_lut_in + (size_t)v * lut_in_tok;
                }
            }
        }

        size_t gu_row_b = (size_t)(d_model / 128u) * planes * pbytes;
        RowTask t_gu = {
            .kind = 0,
            .w_base = gu_ptr,
            .up_base = gu_ptr + (size_t)d_ff * gu_row_b,
            .row_bytes = gu_row_b,
            .N = d_ff,
            .K = d_model,
            .planes = planes,
            .M = M,
            .q0 = q0,
            .q1 = q1,
            .act_lut0 = al0,
            .act_lut1 = al1,
            .sc0 = sc0,
            .sc1 = sc1,
            .grain = grain,
            .layout = layout,
            .out0 = ctx->h,
            .out1 = (M == 2u) ? (ctx->h + d_ff) : NULL,
            .out0_bf16 = NULL,
            .out1_bf16 = NULL
        };
        uint64_t ts0 = prof ? ts_now_ns() : 0;
        dispatch_rows(ctx, &t_gu);
        uint64_t ts1 = prof ? ts_now_ns() : 0;
        if (prof) prof->sum_ns += (ts1 - ts0);

        for (uint32_t m = 0; m < M; ++m) {
            ts_rot_f32(ctx->h + (size_t)m * d_ff, d_ff, rot_mid_dim, signs_mid, ctx->hr + (size_t)m * d_ff);
        }
        ts_int8_quantize_batch(ctx->hr, M, d_ff, grain, ctx->hq, ctx->hsc);
        if (use_act_lut) {
            for (uint32_t m = 0; m < M; ++m) {
                build_act_lut_k(ctx->hq + (size_t)m * d_ff, d_ff, ctx->act_lut_mid + (size_t)m * lut_mid_tok);
            }
        }
        uint64_t ts2 = prof ? ts_now_ns() : 0;
        if (prof) prof->quant_ns += (ts2 - ts1);

        uint16_t *dst0 = NULL, *dst1 = NULL;
        if (has0 && has1) {
            dst0 = ys_bf16 + (size_t)job->slot_t0 * d_model;
            dst1 = ys_bf16 + (size_t)(topk + job->slot_t1) * d_model;
        } else if (has0) {
            dst0 = ys_bf16 + (size_t)job->slot_t0 * d_model;
        } else {
            dst0 = ys_bf16 + (size_t)(topk + job->slot_t1) * d_model;
        }

        size_t dn_row_b = (size_t)(d_ff / 128u) * planes * pbytes;
        RowTask t_dn = {
            .kind = 1,
            .w_base = dn_ptr,
            .up_base = NULL,
            .row_bytes = dn_row_b,
            .N = d_model,
            .K = d_ff,
            .planes = planes,
            .M = M,
            .q0 = ctx->hq,
            .q1 = (M == 2u) ? (ctx->hq + d_ff) : NULL,
            .act_lut0 = use_act_lut ? ctx->act_lut_mid : NULL,
            .act_lut1 = (use_act_lut && M == 2u) ? (ctx->act_lut_mid + lut_mid_tok) : NULL,
            .sc0 = scale_ptr_for(ctx->hsc, 0u, d_ff, grain),
            .sc1 = (M == 2u) ? scale_ptr_for(ctx->hsc, 1u, d_ff, grain) : NULL,
            .grain = grain,
            .layout = layout,
            .out0 = NULL,
            .out1 = NULL,
            .out0_bf16 = dst0,
            .out1_bf16 = dst1
        };
        dispatch_rows(ctx, &t_dn);
        uint64_t ts3 = prof ? ts_now_ns() : 0;
        if (prof) {
            prof->sum_ns += (ts3 - ts2);
            prof->experts += 1u;
        }
    }
    return 0;
}
