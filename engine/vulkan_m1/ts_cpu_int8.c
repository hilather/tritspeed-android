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

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "ts_cpu_int8.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__linux__)
#include <linux/futex.h>
#include <sched.h>
#include <stdio.h>
#include <sys/syscall.h>
#include <unistd.h>
#define TS_HAVE_LINUX_FUTEX 1
#define TS_HAVE_LINUX_AFFINITY 1
#else
#include <stdio.h>
#define TS_HAVE_LINUX_FUTEX 0
#define TS_HAVE_LINUX_AFFINITY 0
#endif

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

#include "ts_cpu_int8_opt.h"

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
    if (strcmp(s, "5") == 0 || strcmp(s, "tbl16") == 0 || strcmp(s, "ptq3_sm") == 0) { *out = TS_CPU_LAYOUT_TBL16; return 0; }
    return -1;
}

const char *ts_cpu_int8_layout_name(TsCpuInt8Layout l) {
    switch (l) {
        case TS_CPU_LAYOUT_DIRECT: return "direct";
        case TS_CPU_LAYOUT_2BIT: return "2bit";
        case TS_CPU_LAYOUT_LUT243: return "lut243";
        case TS_CPU_LAYOUT_INT8_REF: return "int8_ref";
        case TS_CPU_LAYOUT_ZERO_SKIP: return "zero_skip";
        case TS_CPU_LAYOUT_TBL16: return "tbl16";
        default: return "unknown";
    }
}

int ts_cpu_int8_has_i8mm(void) {
    return detect_arm64_i8mm();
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
        case TS_CPU_LAYOUT_TBL16:
            return ts_cpu_int8_ptq3_sm_bytes(2u * d_ff, d_model, planes)
                 + ts_cpu_int8_ptq3_sm_bytes(d_model, d_ff, planes);
    }
    return blks * planes * per_plane;
}

size_t ts_cpu_int8_ptq3_sm_bytes(uint32_t rows, uint32_t K, uint32_t planes) {
    uint32_t n_tiles = (rows + 15u) / 16u;
    uint32_t nb = K / 128u;
    return (size_t)n_tiles * nb * planes * TS_PTQ3_SM_TILE16_BYTES;
}

size_t ts_cpu_int8_pack_ptq3_sm(
    const uint8_t *ptq_src,
    uint32_t rows,
    uint32_t K,
    uint32_t planes,
    uint8_t *dst_sm
) {
    uint32_t nb = K / 128u;
    uint32_t n_tiles = (rows + 15u) / 16u;
    size_t row_bytes = (size_t)nb * planes * 28u;
    size_t tile_stride = (size_t)nb * planes * TS_PTQ3_SM_TILE16_BYTES;
    int8_t trits[128];

    for (uint32_t rt = 0; rt < n_tiles; ++rt) {
        uint8_t *tile_base = dst_sm + (size_t)rt * tile_stride;
        memset(tile_base, 0, tile_stride);
        uint32_t r_base = rt * 16u;
        uint32_t r_valid = (rows - r_base < 16u) ? (rows - r_base) : 16u;
        for (uint32_t lr = 0; lr < r_valid; ++lr) {
            const uint8_t *src_row = ptq_src + (size_t)(r_base + lr) * row_bytes;
            for (uint32_t b = 0; b < nb; ++b) {
                for (uint32_t p = 0; p < planes; ++p) {
                    const uint8_t *pl_src = src_row + ((size_t)b * planes + p) * 28u;
                    uint8_t *pl_dst = tile_base + ((size_t)b * planes + p) * TS_PTQ3_SM_TILE16_BYTES;
                    (void)ts_ptq1_extract_trits(pl_src, trits);
                    for (uint32_t sb = 0; sb < 4u; ++sb) {
                        uint32_t kbase = sb * 32u;
                        uint32_t gbase = sb * TS_PTQ3_SM_GROUPS_PER_32;
                        for (uint32_t g = 0; g < 10u; ++g) {
                            uint32_t k = kbase + g * 3u;
                            pl_dst[(gbase + g) * 16u + lr] = encode_trit3_sm(trits[k], trits[k + 1u], trits[k + 2u]);
                        }
                        pl_dst[(gbase + 10u) * 16u + lr] = encode_trit3_sm(trits[kbase + 30u], trits[kbase + 31u], 0);
                    }
                    uint8_t *sc_dst = pl_dst + TS_PTQ3_SM_GROUPS_PER_128 * 16u;
                    sc_dst[lr * 2u + 0u] = pl_src[26];
                    sc_dst[lr * 2u + 1u] = pl_src[27];
                }
            }
        }
    }
    return (size_t)n_tiles * tile_stride;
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

/* ======================== Persistent worker pool (hybrid spin-then-futex + expert-per-core) ======================== */

#define TS_CPU_MAX_THREADS 8u
#define TS_CPU_SPIN_ITERS  4000u

static inline void cpu_spin_pause(void) {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    asm volatile("pause" ::: "memory");
#else
    atomic_signal_fence(memory_order_seq_cst);
#endif
}

typedef struct RowTask {
    int kind; /* 0 = gate_up, 1 = down */
    int opt_kernel;
    int use_i8mm;
    const uint8_t *w_base;
    const uint8_t *up_base; /* gate_up only */
    size_t row_bytes;       /* per-row stride, OR per-16-row-tile stride when layout == TS_CPU_LAYOUT_TBL16 */
    uint32_t N;
    uint32_t K;
    uint32_t planes;
    uint32_t M;
    const int8_t *q0;
    const int8_t *q1;
    const int16_t *act_lut0;
    const int16_t *act_lut1;
    const TsTbl16Act *tbl16_0;
    const TsTbl16Act *tbl16_1;
    const float *sc0;
    const float *sc1;
    TsInt8Grain grain;
    TsCpuInt8Layout layout;
    float *out0;
    float *out1;
    uint16_t *out0_bf16;
    uint16_t *out1_bf16;
} RowTask;

typedef struct SlotPackEntry {
    uint32_t state;           /* 0=empty, 1=packing, 2=ready (protected by ctx->pack_mu) */
    uint32_t refcnt;          /* active reader/packer pin count; never realloc/evict while > 0 */
    uint64_t slot_key;
    uint32_t planes;
    TsCpuInt8Layout layout;
    size_t gu_off;
    size_t up_off;
    size_t dn_off;
    uint8_t *data;
    size_t cap;
} SlotPackEntry;

typedef struct ExpertBatchTask {
    const TsCpuExpertJob *jobs;
    uint32_t n_jobs;
    uint32_t vectors;
    uint32_t d_model;
    uint32_t d_ff;
    uint32_t topk;
    uint32_t rot_mid_dim;
    const int8_t *signs_mid;
    TsInt8Grain grain;
    TsCpuInt8Layout layout;
    int use_i8mm;
    int do_prof;
    const float *xr;          /* [vectors x d_model] */
    const int8_t *xq;         /* [vectors x d_model] (when grain != PER_EXPERT_CALL) */
    const float *xsc;         /* shared input scales (when grain != PER_EXPERT_CALL) */
    const int16_t *act_lut_in;
    const TsTbl16Act *tbl16_in; /* [vectors] hoisted tbl16 input tables */
    uint16_t *ys_bf16;
} ExpertBatchTask;

typedef struct ThreadScratch {
    int8_t *xq_priv;          /* 2 * d_model (for PER_EXPERT_CALL) */
    float *xsc_priv;          /* 2 * (d_model/32) */
    float *h;                 /* 2 * d_ff */
    float *hr;                /* 2 * d_ff */
    int8_t *hq;               /* 2 * d_ff */
    float *hsc;               /* 2 * (d_ff/32) */
    int16_t *act_lut_in_priv; /* 2 * (d_model/128) * TS_ACT_LUT_STRIDE */
    int16_t *act_lut_mid;     /* 2 * (d_ff/128) * TS_ACT_LUT_STRIDE */
    TsTbl16Act tbl16_in_priv[2];
    TsTbl16Act tbl16_mid[2];
    uint8_t *tmp_pack;        /* reusable 2bit / ptq3_sm scratch */
    size_t tmp_pack_cap;
    /* Per-thread profiling accumulators for expert-per-core execution */
    uint64_t prof_quant_ns;
    uint64_t prof_unpack_ns;
    uint64_t prof_dot_ns;
    uint64_t prof_pack_hits;
    uint64_t prof_pack_misses;
} ThreadScratch;

struct TsCpuInt8Ctx {
    uint32_t n_threads;
    uint32_t d_model;
    uint32_t d_ff;
    int opt_enabled;
    int use_i8mm;
    int pin_enabled;
    int big_cores[TS_CPU_MAX_THREADS];
    uint32_t n_big_cores;
    pthread_t threads[TS_CPU_MAX_THREADS];

    /* Fixed-budget resident pre-packed weight cache (for 2bit & tbl16, eliminates per-layer re-packing!) */
    SlotPackEntry *pack_cache;
    uint32_t pack_cache_slots;
    pthread_mutex_t pack_mu;

    /* Lock-free hybrid spin-then-futex barrier (cache-line isolated) */
    _Atomic uint32_t seq __attribute__((aligned(64)));
    _Atomic uint32_t done_cnt __attribute__((aligned(64)));
    _Atomic uint32_t sleeping __attribute__((aligned(64)));
    _Atomic uint32_t next_job __attribute__((aligned(64)));

#if !TS_HAVE_LINUX_FUTEX
    pthread_mutex_t mu;
    pthread_cond_t cv_go;
#endif

    int stop;
    int dispatch_mode; /* 0 = row-parallel, 1 = expert-per-core */
    uint32_t active_workers;
    RowTask task;
    ExpertBatchTask batch_task;

    /* Shared pre-allocated scratch for up to M=2 */
    float *xr;
    int8_t *xq;
    float *xsc;
    float *h;
    float *hr;
    int8_t *hq;
    float *hsc;
    int16_t *act_lut_in;
    int16_t *act_lut_mid;
    TsTbl16Act tbl16_in[2];
    TsTbl16Act tbl16_mid[2];
    uint8_t *tmp_pack;
    size_t tmp_pack_cap;

    /* Per-thread private scratch for expert-per-core execution (L1D-hot) */
    ThreadScratch tscratch[TS_CPU_MAX_THREADS];
};

static int alloc_tbl16_act(TsTbl16Act *a, uint32_t K) {
    uint32_t nb = K / 128u;
    size_t bytes = (size_t)nb * TS_PTQ3_SM_GROUPS_PER_128 * 16u;
    a->lo = (int8_t *)malloc(bytes);
    a->hi = (int8_t *)malloc(bytes);
    a->max_nb = nb;
    return (a->lo && a->hi) ? 0 : -1;
}

static void free_tbl16_act(TsTbl16Act *a) {
    free(a->lo);
    free(a->hi);
    a->lo = NULL;
    a->hi = NULL;
    a->max_nb = 0;
}

static void detect_big_cores(int out_cores[TS_CPU_MAX_THREADS], uint32_t *out_n) {
    typedef struct { int cpu; long freq; } CpuFreq;
    CpuFreq list[32];
    int n = 0;
#if TS_HAVE_LINUX_AFFINITY
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 1) ncpu = 1;
    if (ncpu > 32) ncpu = 32;
    for (int i = 0; i < (int)ncpu; ++i) {
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", i);
        long freq = 0;
        FILE *f = fopen(path, "r");
        if (f) {
            if (fscanf(f, "%ld", &freq) != 1) freq = 0;
            fclose(f);
        }
        /* Tie-break higher CPU IDs first (ARM big.LITTLE / Oryon puts prime cores at highest IDs). */
        list[n].cpu = i;
        list[n].freq = freq;
        n++;
    }
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (list[j].freq > list[i].freq || (list[j].freq == list[i].freq && list[j].cpu > list[i].cpu)) {
                CpuFreq tmp = list[i];
                list[i] = list[j];
                list[j] = tmp;
            }
        }
    }
#endif
    uint32_t cnt = (uint32_t)(n > (int)TS_CPU_MAX_THREADS ? (int)TS_CPU_MAX_THREADS : n);
    for (uint32_t i = 0; i < cnt; ++i) out_cores[i] = list[i].cpu;
    *out_n = cnt;
}

static void pin_current_thread(int cpu_id) {
#if TS_HAVE_LINUX_AFFINITY
    if (cpu_id < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    (void)sched_setaffinity(0, sizeof(set), &set);
#else
    (void)cpu_id;
#endif
}

static int ensure_pack_buf(uint8_t **buf, size_t *cap, size_t need);

/*
 * Thread-safe resident slot-pack cache acquire/pack for TS_CPU_LAYOUT_2BIT and TS_CPU_LAYOUT_TBL16.
 * Uses 4-way probing + refcount pinning under ctx->pack_mu so no in-flight SlotPackEntry->data
 * is ever realloc'd or overwritten while any worker holds a reference to it.
 * If all probe ways are currently pinned (extreme same-layer collision), falls back to the
 * thread-private fallback_buf (setting *out_entry = NULL).
 * Caller MUST call release_packed_expert(ctx, *out_entry) after finishing with the returned pointer.
 */
static void release_packed_expert(TsCpuInt8Ctx *ctx, SlotPackEntry *e) {
    if (!ctx || !e) return;
    pthread_mutex_lock(&ctx->pack_mu);
    if (e->refcnt > 0u) e->refcnt -= 1u;
    pthread_mutex_unlock(&ctx->pack_mu);
}

static const uint8_t *get_or_pack_expert(
    TsCpuInt8Ctx *ctx,
    uint64_t slot_key,
    const uint8_t *raw_record,
    uint32_t planes,
    TsCpuInt8Layout layout,
    uint8_t **fallback_buf,
    size_t *fallback_cap,
    size_t *out_up_off,
    size_t *out_dn_off,
    int *out_was_hit,
    SlotPackEntry **out_entry
) {
    uint32_t D = ctx->d_model;
    uint32_t MI = ctx->d_ff;
    size_t raw_gu_row = (size_t)(D / 128u) * planes * 28u;
    size_t raw_gu_bytes = (size_t)(2u * MI) * raw_gu_row;
    const uint8_t *raw_up = raw_record + (size_t)MI * raw_gu_row;
    const uint8_t *raw_dn = raw_record + raw_gu_bytes;

    size_t total_sz = 0, up_off = 0, dn_off = 0;
    if (layout == TS_CPU_LAYOUT_2BIT) {
        size_t gu_stride = (size_t)(D / 128u) * planes * 34u;
        size_t dn_stride = (size_t)(MI / 128u) * planes * 34u;
        up_off = (size_t)MI * gu_stride;
        dn_off = (size_t)(2u * MI) * gu_stride;
        total_sz = dn_off + (size_t)D * dn_stride;
    } else if (layout == TS_CPU_LAYOUT_TBL16) {
        size_t g_sz = ts_cpu_int8_ptq3_sm_bytes(MI, D, planes);
        size_t d_sz = ts_cpu_int8_ptq3_sm_bytes(D, MI, planes);
        up_off = g_sz;
        dn_off = 2u * g_sz;
        total_sz = dn_off + d_sz;
    } else {
        return NULL;
    }
    *out_up_off = up_off;
    *out_dn_off = dn_off;
    if (out_was_hit) *out_was_hit = 0;
    if (out_entry) *out_entry = NULL;

    if (slot_key != 0u && ctx->pack_cache && ctx->pack_cache_slots > 0u) {
        uint32_t base_idx = (uint32_t)((slot_key * 2654435761ULL) % ctx->pack_cache_slots);
        uint32_t n_probe = (ctx->pack_cache_slots < 4u) ? ctx->pack_cache_slots : 4u;
        SlotPackEntry *victim = NULL;

        pthread_mutex_lock(&ctx->pack_mu);
        /* Pass 1: check all probe ways for an existing ready hit. */
        for (uint32_t p = 0; p < n_probe; ++p) {
            SlotPackEntry *e = &ctx->pack_cache[(base_idx + p) % ctx->pack_cache_slots];
            if (e->state == 2u && e->slot_key == slot_key && e->layout == layout &&
                e->planes == planes && e->data != NULL) {
                if (out_entry) {
                    e->refcnt += 1u;
                    *out_entry = e;
                }
                pthread_mutex_unlock(&ctx->pack_mu);
                if (out_was_hit) *out_was_hit = 1;
                return e->data;
            }
        }
        /* Pass 2: pick an unpinned victim (prefer empty state == 0, else any refcnt == 0). */
        for (uint32_t p = 0; p < n_probe; ++p) {
            SlotPackEntry *e = &ctx->pack_cache[(base_idx + p) % ctx->pack_cache_slots];
            if (e->state == 0u && e->refcnt == 0u) {
                victim = e;
                break;
            }
            if (!victim && e->state != 1u && e->refcnt == 0u) {
                victim = e;
            }
        }
        if (victim != NULL) {
            /* Claim exclusively before releasing pack_mu so packing runs lock-free without racing readers. */
            victim->state = 1u;
            victim->refcnt = 1u;
            victim->slot_key = slot_key;
            victim->planes = planes;
            victim->layout = layout;
            pthread_mutex_unlock(&ctx->pack_mu);

            if (ensure_pack_buf(&victim->data, &victim->cap, total_sz) != 0) {
                pthread_mutex_lock(&ctx->pack_mu);
                victim->state = 0u;
                victim->refcnt = 0u;
                victim->slot_key = 0u;
                pthread_mutex_unlock(&ctx->pack_mu);
                return NULL;
            }
            if (layout == TS_CPU_LAYOUT_2BIT) {
                ts_cpu_int8_pack_2bit(raw_record, 2u * MI, D, planes, victim->data);
                ts_cpu_int8_pack_2bit(raw_dn, D, MI, planes, victim->data + dn_off);
            } else {
                ts_cpu_int8_pack_ptq3_sm(raw_record, MI, D, planes, victim->data);
                ts_cpu_int8_pack_ptq3_sm(raw_up, MI, D, planes, victim->data + up_off);
                ts_cpu_int8_pack_ptq3_sm(raw_dn, D, MI, planes, victim->data + dn_off);
            }
            pthread_mutex_lock(&ctx->pack_mu);
            victim->gu_off = 0;
            victim->up_off = up_off;
            victim->dn_off = dn_off;
            victim->state = 2u;
            if (out_entry) {
                *out_entry = victim;
            } else {
                victim->refcnt -= 1u;
            }
            pthread_mutex_unlock(&ctx->pack_mu);
            return victim->data;
        }
        pthread_mutex_unlock(&ctx->pack_mu);
    }

    if (!fallback_buf || !fallback_cap) return NULL;
    if (ensure_pack_buf(fallback_buf, fallback_cap, total_sz) != 0) return NULL;
    if (layout == TS_CPU_LAYOUT_2BIT) {
        ts_cpu_int8_pack_2bit(raw_record, 2u * MI, D, planes, *fallback_buf);
        ts_cpu_int8_pack_2bit(raw_dn, D, MI, planes, *fallback_buf + dn_off);
    } else {
        ts_cpu_int8_pack_ptq3_sm(raw_record, MI, D, planes, *fallback_buf);
        ts_cpu_int8_pack_ptq3_sm(raw_up, MI, D, planes, *fallback_buf + up_off);
        ts_cpu_int8_pack_ptq3_sm(raw_dn, D, MI, planes, *fallback_buf + dn_off);
    }
    return *fallback_buf;
}

static int ensure_pack_buf(uint8_t **buf, size_t *cap, size_t need) {
    if (*cap >= need) return 0;
    uint8_t *p = (uint8_t *)realloc(*buf, need);
    if (!p) return -1;
    *buf = p;
    *cap = need;
    return 0;
}

static void run_row_slice_tbl16(const RowTask *t, uint32_t r0, uint32_t r1) {
    uint32_t tile0 = r0 / 16u;
    uint32_t tile1 = (r1 + 15u) / 16u;
    size_t tile_stride = t->row_bytes;

    for (uint32_t rt = tile0; rt < tile1; ++rt) {
        uint32_t base_r = rt * 16u;
        uint32_t valid = (t->N - base_r < 16u) ? (t->N - base_r) : 16u;
        uint32_t lo = (r0 > base_r) ? (r0 - base_r) : 0u;
        uint32_t hi = (r1 < base_r + valid) ? (r1 - base_r) : valid;
        if (lo >= hi) continue;

        if (t->kind == 0) {
            float g0[16], g1[16], u0[16], u1[16];
            dot_tile16_ptq3_sm(t->w_base + (size_t)rt * tile_stride, valid, t->K, t->planes, t->M,
                               t->q0, t->q1, t->tbl16_0, t->tbl16_1, t->sc0, t->sc1, t->grain, g0, g1);
            dot_tile16_ptq3_sm(t->up_base + (size_t)rt * tile_stride, valid, t->K, t->planes, t->M,
                               t->q0, t->q1, t->tbl16_0, t->tbl16_1, t->sc0, t->sc1, t->grain, u0, u1);
            for (uint32_t i = lo; i < hi; ++i) {
                t->out0[base_r + i] = ts_silu_f32(g0[i]) * u0[i];
                if (t->M == 2u) t->out1[base_r + i] = ts_silu_f32(g1[i]) * u1[i];
            }
        } else {
            float y0[16], y1[16];
            dot_tile16_ptq3_sm(t->w_base + (size_t)rt * tile_stride, valid, t->K, t->planes, t->M,
                               t->q0, t->q1, t->tbl16_0, t->tbl16_1, t->sc0, t->sc1, t->grain, y0, y1);
            for (uint32_t i = lo; i < hi; ++i) {
                if (t->out0) t->out0[base_r + i] = y0[i];
                if (t->out0_bf16) t->out0_bf16[base_r + i] = ts_f32_to_bf16_rne(y0[i]);
                if (t->M == 2u) {
                    if (t->out1) t->out1[base_r + i] = y1[i];
                    if (t->out1_bf16) t->out1_bf16[base_r + i] = ts_f32_to_bf16_rne(y1[i]);
                }
            }
        }
    }
}

static void run_row_slice(const RowTask *t, uint32_t r0, uint32_t r1) {
    if (t->layout == TS_CPU_LAYOUT_TBL16) {
        run_row_slice_tbl16(t, r0, r1);
        return;
    }

#if TS_HAVE_NEON && TS_HAVE_SDOT
    if (t->opt_kernel && (t->layout == TS_CPU_LAYOUT_DIRECT || t->layout == TS_CPU_LAYOUT_2BIT)) {
        int is_2bit = (t->layout == TS_CPU_LAYOUT_2BIT);
        if (t->kind == 0) {
            /* 4-row blocking: gate[r], gate[r+1], up[r], up[r+1] share q0/q1 in registers! */
            uint32_t r = r0;
            for (; r + 2u <= r1; r += 2u) {
                const uint8_t *rows4[4] = {
                    t->w_base + (size_t)(r + 0u) * t->row_bytes,
                    t->w_base + (size_t)(r + 1u) * t->row_bytes,
                    t->up_base + (size_t)(r + 0u) * t->row_bytes,
                    t->up_base + (size_t)(r + 1u) * t->row_bytes
                };
                if (t->M == 2u) {
                    float o0[4], o1[4];
#if TS_HAVE_I8MM_COMPILED
                    if (t->use_i8mm) {
                        dot_4rows_neon_i8mm_m2(rows4, t->K, t->planes, t->q0, t->q1, t->sc0, t->sc1, t->grain, is_2bit, o0, o1);
                    } else
#endif
                    {
                        dot_4rows_neon_sdot_m2(rows4, t->K, t->planes, t->q0, t->q1, t->sc0, t->sc1, t->grain, is_2bit, o0, o1);
                    }
                    t->out0[r + 0u] = ts_silu_f32(o0[0]) * o0[2];
                    t->out0[r + 1u] = ts_silu_f32(o0[1]) * o0[3];
                    t->out1[r + 0u] = ts_silu_f32(o1[0]) * o1[2];
                    t->out1[r + 1u] = ts_silu_f32(o1[1]) * o1[3];
                } else {
                    float o0[4];
                    dot_4rows_neon_sdot_m1(rows4, t->K, t->planes, t->q0, t->sc0, t->grain, is_2bit, o0);
                    t->out0[r + 0u] = ts_silu_f32(o0[0]) * o0[2];
                    t->out0[r + 1u] = ts_silu_f32(o0[1]) * o0[3];
                }
            }
            for (; r < r1; ++r) {
                if (t->M == 2u) {
                    float g0, g1, u0, u1;
                    dot_row_m2(t->w_base + (size_t)r * t->row_bytes, t->K, t->planes,
                               t->q0, t->q1, NULL, NULL, t->sc0, t->sc1, t->grain, t->layout, &g0, &g1);
                    dot_row_m2(t->up_base + (size_t)r * t->row_bytes, t->K, t->planes,
                               t->q0, t->q1, NULL, NULL, t->sc0, t->sc1, t->grain, t->layout, &u0, &u1);
                    t->out0[r] = ts_silu_f32(g0) * u0;
                    t->out1[r] = ts_silu_f32(g1) * u1;
                } else {
                    float g = dot_row_m1(t->w_base + (size_t)r * t->row_bytes, t->K, t->planes,
                                         t->q0, NULL, t->sc0, t->grain, t->layout);
                    float u = dot_row_m1(t->up_base + (size_t)r * t->row_bytes, t->K, t->planes,
                                         t->q0, NULL, t->sc0, t->grain, t->layout);
                    t->out0[r] = ts_silu_f32(g) * u;
                }
            }
            return;
        } else {
            /* 4-row blocking on down: c, c+1, c+2, c+3 share q0/q1 in registers! */
            uint32_t c = r0;
            for (; c + 4u <= r1; c += 4u) {
                const uint8_t *rows4[4] = {
                    t->w_base + (size_t)(c + 0u) * t->row_bytes,
                    t->w_base + (size_t)(c + 1u) * t->row_bytes,
                    t->w_base + (size_t)(c + 2u) * t->row_bytes,
                    t->w_base + (size_t)(c + 3u) * t->row_bytes
                };
                if (t->M == 2u) {
                    float o0[4], o1[4];
#if TS_HAVE_I8MM_COMPILED
                    if (t->use_i8mm) {
                        dot_4rows_neon_i8mm_m2(rows4, t->K, t->planes, t->q0, t->q1, t->sc0, t->sc1, t->grain, is_2bit, o0, o1);
                    } else
#endif
                    {
                        dot_4rows_neon_sdot_m2(rows4, t->K, t->planes, t->q0, t->q1, t->sc0, t->sc1, t->grain, is_2bit, o0, o1);
                    }
                    for (uint32_t j = 0; j < 4u; ++j) {
                        if (t->out0) t->out0[c + j] = o0[j];
                        if (t->out1) t->out1[c + j] = o1[j];
                        if (t->out0_bf16) t->out0_bf16[c + j] = ts_f32_to_bf16_rne(o0[j]);
                        if (t->out1_bf16) t->out1_bf16[c + j] = ts_f32_to_bf16_rne(o1[j]);
                    }
                } else {
                    float o0[4];
                    dot_4rows_neon_sdot_m1(rows4, t->K, t->planes, t->q0, t->sc0, t->grain, is_2bit, o0);
                    for (uint32_t j = 0; j < 4u; ++j) {
                        if (t->out0) t->out0[c + j] = o0[j];
                        if (t->out0_bf16) t->out0_bf16[c + j] = ts_f32_to_bf16_rne(o0[j]);
                    }
                }
            }
            for (; c < r1; ++c) {
                if (t->M == 2u) {
                    float y0, y1;
                    dot_row_m2(t->w_base + (size_t)c * t->row_bytes, t->K, t->planes,
                               t->q0, t->q1, NULL, NULL, t->sc0, t->sc1, t->grain, t->layout, &y0, &y1);
                    if (t->out0) t->out0[c] = y0;
                    if (t->out1) t->out1[c] = y1;
                    if (t->out0_bf16) t->out0_bf16[c] = ts_f32_to_bf16_rne(y0);
                    if (t->out1_bf16) t->out1_bf16[c] = ts_f32_to_bf16_rne(y1);
                } else {
                    float y = dot_row_m1(t->w_base + (size_t)c * t->row_bytes, t->K, t->planes,
                                         t->q0, NULL, t->sc0, t->grain, t->layout);
                    if (t->out0) t->out0[c] = y;
                    if (t->out0_bf16) t->out0_bf16[c] = ts_f32_to_bf16_rne(y);
                }
            }
            return;
        }
    }
#endif /* TS_HAVE_NEON && TS_HAVE_SDOT */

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

static const float *scale_ptr_for(const float *sc, uint32_t m, uint32_t K, TsInt8Grain grain) {
    switch (grain) {
        case TS_INT8_GRAIN_PER_TOKEN: return sc + m;
        case TS_INT8_GRAIN_PER_128: return sc + (size_t)m * (K / 128u);
        case TS_INT8_GRAIN_PER_32: return sc + (size_t)m * (K / 32u);
        case TS_INT8_GRAIN_PER_EXPERT_CALL: return sc;
    }
    return sc;
}

/* Execute one full expert (gate_up + SiLU + rot_mid + quant_mid + down) privately on a single core! */
static void run_single_expert_on_core(TsCpuInt8Ctx *ctx, const ExpertBatchTask *bt, ThreadScratch *ts, uint32_t ji) {
    const TsCpuExpertJob *job = &bt->jobs[ji];
    int has0 = (job->slot_t0 != 0xffffffffu);
    int has1 = (bt->vectors == 2u && job->slot_t1 != 0xffffffffu);
    if (!has0 && !has1) return;
    uint32_t M = (uint32_t)(has0 + has1);
    uint32_t planes = job->planes;
    if (planes != 1u && planes != 2u) return;

    uint32_t D = bt->d_model;
    uint32_t MI = bt->d_ff;
    size_t raw_gu_row = (size_t)(D / 128u) * planes * 28u;
    size_t raw_gu_bytes = (size_t)(2u * MI) * raw_gu_row;
    const uint8_t *gu_ptr = job->record;
    const uint8_t *up_ptr = job->record + (size_t)MI * raw_gu_row;
    const uint8_t *dn_ptr = job->record + raw_gu_bytes;
    size_t gu_stride = raw_gu_row;
    size_t dn_stride = (size_t)(MI / 128u) * planes * 28u;

    uint64_t tp0 = bt->do_prof ? ts_now_ns() : 0;
    SlotPackEntry *pack_entry = NULL;
    if (bt->layout == TS_CPU_LAYOUT_2BIT || bt->layout == TS_CPU_LAYOUT_TBL16) {
        size_t up_off = 0, dn_off = 0;
        int was_hit = 0;
        const uint8_t *pk = get_or_pack_expert(ctx, job->slot_key, job->record, planes, bt->layout,
                                               &ts->tmp_pack, &ts->tmp_pack_cap, &up_off, &dn_off, &was_hit, &pack_entry);
        if (!pk) return;
        gu_ptr = pk;
        up_ptr = pk + up_off;
        dn_ptr = pk + dn_off;
        if (bt->layout == TS_CPU_LAYOUT_2BIT) {
            gu_stride = (size_t)(D / 128u) * planes * 34u;
            dn_stride = (size_t)(MI / 128u) * planes * 34u;
        } else {
            gu_stride = (size_t)(D / 128u) * planes * TS_PTQ3_SM_TILE16_BYTES;
            dn_stride = (size_t)(MI / 128u) * planes * TS_PTQ3_SM_TILE16_BYTES;
        }
        if (bt->do_prof) {
            if (was_hit) ts->prof_pack_hits += 1u;
            else ts->prof_pack_misses += 1u;
        }
    }
    if (bt->do_prof) ts->prof_unpack_ns += (ts_now_ns() - tp0);

    const int use_act_lut = (bt->layout == TS_CPU_LAYOUT_ZERO_SKIP && bt->grain != TS_INT8_GRAIN_PER_32);
    const int use_tbl16 = (bt->layout == TS_CPU_LAYOUT_TBL16);
    const size_t lut_in_tok = (size_t)(D / 128u) * TS_ACT_LUT_STRIDE;
    const size_t lut_mid_tok = (size_t)(MI / 128u) * TS_ACT_LUT_STRIDE;

    const int8_t *q0 = NULL, *q1 = NULL;
    const int16_t *al0 = NULL, *al1 = NULL;
    const TsTbl16Act *tb0 = NULL, *tb1 = NULL;
    const float *sc0 = NULL, *sc1 = NULL;
    if (bt->grain == TS_INT8_GRAIN_PER_EXPERT_CALL) {
        uint64_t tq0 = bt->do_prof ? ts_now_ns() : 0;
        if (has0 && has1) {
            ts_int8_quantize_batch_opt(bt->xr, 2u, D, bt->grain, ts->xq_priv, ts->xsc_priv);
            q0 = ts->xq_priv; q1 = ts->xq_priv + D;
            sc0 = ts->xsc_priv; sc1 = ts->xsc_priv;
            if (use_act_lut) {
                build_act_lut_k(q0, D, ts->act_lut_in_priv);
                build_act_lut_k(q1, D, ts->act_lut_in_priv + lut_in_tok);
                al0 = ts->act_lut_in_priv;
                al1 = ts->act_lut_in_priv + lut_in_tok;
            }
            if (use_tbl16) {
                ts_build_tbl16_act(q0, D, &ts->tbl16_in_priv[0]);
                ts_build_tbl16_act(q1, D, &ts->tbl16_in_priv[1]);
                tb0 = &ts->tbl16_in_priv[0];
                tb1 = &ts->tbl16_in_priv[1];
            }
        } else {
            uint32_t v = has0 ? 0u : 1u;
            ts_int8_quantize_batch_opt(bt->xr + (size_t)v * D, 1u, D, bt->grain, ts->xq_priv, ts->xsc_priv);
            q0 = ts->xq_priv; sc0 = ts->xsc_priv;
            if (use_act_lut) {
                build_act_lut_k(q0, D, ts->act_lut_in_priv);
                al0 = ts->act_lut_in_priv;
            }
            if (use_tbl16) {
                ts_build_tbl16_act(q0, D, &ts->tbl16_in_priv[0]);
                tb0 = &ts->tbl16_in_priv[0];
            }
        }
        if (bt->do_prof) ts->prof_quant_ns += (ts_now_ns() - tq0);
    } else {
        if (has0 && has1) {
            q0 = bt->xq;
            q1 = bt->xq + D;
            sc0 = scale_ptr_for(bt->xsc, 0u, D, bt->grain);
            sc1 = scale_ptr_for(bt->xsc, 1u, D, bt->grain);
            if (use_act_lut) { al0 = bt->act_lut_in; al1 = bt->act_lut_in + lut_in_tok; }
            if (use_tbl16 && bt->tbl16_in) { tb0 = &bt->tbl16_in[0]; tb1 = &bt->tbl16_in[1]; }
        } else {
            uint32_t v = has0 ? 0u : 1u;
            q0 = bt->xq + (size_t)v * D;
            sc0 = scale_ptr_for(bt->xsc, v, D, bt->grain);
            if (use_act_lut) al0 = bt->act_lut_in + (size_t)v * lut_in_tok;
            if (use_tbl16 && bt->tbl16_in) tb0 = &bt->tbl16_in[v];
        }
    }

    RowTask t_gu = {
        .kind = 0,
        .opt_kernel = 1,
        .use_i8mm = bt->use_i8mm,
        .w_base = gu_ptr,
        .up_base = up_ptr,
        .row_bytes = gu_stride,
        .N = MI,
        .K = D,
        .planes = planes,
        .M = M,
        .q0 = q0,
        .q1 = q1,
        .act_lut0 = al0,
        .act_lut1 = al1,
        .tbl16_0 = tb0,
        .tbl16_1 = tb1,
        .sc0 = sc0,
        .sc1 = sc1,
        .grain = bt->grain,
        .layout = bt->layout,
        .out0 = ts->h,
        .out1 = (M == 2u) ? (ts->h + MI) : NULL,
        .out0_bf16 = NULL,
        .out1_bf16 = NULL
    };
    uint64_t td0 = bt->do_prof ? ts_now_ns() : 0;
    run_row_slice(&t_gu, 0u, MI);
    uint64_t td1 = bt->do_prof ? ts_now_ns() : 0;
    if (bt->do_prof) ts->prof_dot_ns += (td1 - td0);

    for (uint32_t m = 0; m < M; ++m) {
        ts_rot_f32_opt(ts->h + (size_t)m * MI, MI, bt->rot_mid_dim, bt->signs_mid, ts->hr + (size_t)m * MI);
    }
    ts_int8_quantize_batch_opt(ts->hr, M, MI, bt->grain, ts->hq, ts->hsc);
    uint64_t tq1 = bt->do_prof ? ts_now_ns() : 0;
    if (bt->do_prof) ts->prof_quant_ns += (tq1 - td1);
    if (use_act_lut) {
        for (uint32_t m = 0; m < M; ++m) {
            build_act_lut_k(ts->hq + (size_t)m * MI, MI, ts->act_lut_mid + (size_t)m * lut_mid_tok);
        }
    }
    if (use_tbl16) {
        for (uint32_t m = 0; m < M; ++m) {
            ts_build_tbl16_act(ts->hq + (size_t)m * MI, MI, &ts->tbl16_mid[m]);
        }
    }
    uint64_t tu1 = bt->do_prof ? ts_now_ns() : 0;
    if (bt->do_prof && (use_act_lut || use_tbl16)) ts->prof_unpack_ns += (tu1 - tq1);

    uint16_t *dst0 = NULL, *dst1 = NULL;
    if (has0 && has1) {
        dst0 = bt->ys_bf16 + (size_t)job->slot_t0 * D;
        dst1 = bt->ys_bf16 + (size_t)(bt->topk + job->slot_t1) * D;
    } else if (has0) {
        dst0 = bt->ys_bf16 + (size_t)job->slot_t0 * D;
    } else {
        dst0 = bt->ys_bf16 + (size_t)(bt->topk + job->slot_t1) * D;
    }

    RowTask t_dn = {
        .kind = 1,
        .opt_kernel = 1,
        .use_i8mm = bt->use_i8mm,
        .w_base = dn_ptr,
        .up_base = NULL,
        .row_bytes = dn_stride,
        .N = D,
        .K = MI,
        .planes = planes,
        .M = M,
        .q0 = ts->hq,
        .q1 = (M == 2u) ? (ts->hq + MI) : NULL,
        .act_lut0 = use_act_lut ? ts->act_lut_mid : NULL,
        .act_lut1 = (use_act_lut && M == 2u) ? (ts->act_lut_mid + lut_mid_tok) : NULL,
        .tbl16_0 = use_tbl16 ? &ts->tbl16_mid[0] : NULL,
        .tbl16_1 = (use_tbl16 && M == 2u) ? &ts->tbl16_mid[1] : NULL,
        .sc0 = scale_ptr_for(ts->hsc, 0u, MI, bt->grain),
        .sc1 = (M == 2u) ? scale_ptr_for(ts->hsc, 1u, MI, bt->grain) : NULL,
        .grain = bt->grain,
        .layout = bt->layout,
        .out0 = NULL,
        .out1 = NULL,
        .out0_bf16 = dst0,
        .out1_bf16 = dst1
    };
    uint64_t td2 = bt->do_prof ? ts_now_ns() : 0;
    run_row_slice(&t_dn, 0u, D);
    if (bt->do_prof) ts->prof_dot_ns += (ts_now_ns() - td2);
    release_packed_expert(ctx, pack_entry);
}

static void run_expert_batch_worker(TsCpuInt8Ctx *ctx, uint32_t tid) {
    const ExpertBatchTask *bt = &ctx->batch_task;
    ThreadScratch *ts = &ctx->tscratch[tid];
    ts->prof_quant_ns = 0;
    ts->prof_unpack_ns = 0;
    ts->prof_dot_ns = 0;
    ts->prof_pack_hits = 0;
    ts->prof_pack_misses = 0;
    for (;;) {
        uint32_t ji = atomic_fetch_add_explicit(&ctx->next_job, 1u, memory_order_relaxed);
        if (ji >= bt->n_jobs) break;
        run_single_expert_on_core(ctx, bt, ts, ji);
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
    uint32_t my_seq = 0;
    int pinned_done = 0;

    for (;;) {
        if (ctx->pin_enabled && !pinned_done && tid < ctx->n_big_cores) {
            pin_current_thread(ctx->big_cores[tid]);
            pinned_done = 1;
        }
        uint32_t cur = atomic_load_explicit(&ctx->seq, memory_order_acquire);
        if (cur == my_seq) {
            uint32_t spins = ctx->opt_enabled ? TS_CPU_SPIN_ITERS : 0u;
            while (spins--) {
                cur = atomic_load_explicit(&ctx->seq, memory_order_acquire);
                if (cur != my_seq) break;
                cpu_spin_pause();
            }
            if (cur == my_seq) {
#if TS_HAVE_LINUX_FUTEX
                atomic_fetch_add_explicit(&ctx->sleeping, 1u, memory_order_seq_cst);
                cur = atomic_load_explicit(&ctx->seq, memory_order_seq_cst);
                if (cur == my_seq) {
                    (void)syscall(SYS_futex, (uint32_t *)&ctx->seq, FUTEX_WAIT_PRIVATE, my_seq, NULL, NULL, 0);
                }
                atomic_fetch_sub_explicit(&ctx->sleeping, 1u, memory_order_seq_cst);
#else
                pthread_mutex_lock(&ctx->mu);
                atomic_fetch_add_explicit(&ctx->sleeping, 1u, memory_order_seq_cst);
                while ((cur = atomic_load_explicit(&ctx->seq, memory_order_seq_cst)) == my_seq) {
                    pthread_cond_wait(&ctx->cv_go, &ctx->mu);
                }
                atomic_fetch_sub_explicit(&ctx->sleeping, 1u, memory_order_seq_cst);
                pthread_mutex_unlock(&ctx->mu);
#endif
                continue;
            }
        }
        my_seq = cur;
        if (ctx->stop) break;

        if (ctx->dispatch_mode == 1) {
            run_expert_batch_worker(ctx, tid);
        } else {
            RowTask task = ctx->task;
            uint32_t nt = ctx->active_workers;
            if (tid < nt) {
                uint32_t r0 = (uint32_t)(((uint64_t)task.N * tid) / nt);
                uint32_t r1 = (uint32_t)(((uint64_t)task.N * (tid + 1u)) / nt);
                if (task.layout == TS_CPU_LAYOUT_TBL16) {
                    /* Align row slices to 16-row tiles for zero duplicate tile work */
                    uint32_t ntiles = (task.N + 15u) / 16u;
                    uint32_t t0 = (uint32_t)(((uint64_t)ntiles * tid) / nt);
                    uint32_t t1 = (uint32_t)(((uint64_t)ntiles * (tid + 1u)) / nt);
                    r0 = t0 * 16u;
                    r1 = t1 * 16u;
                    if (r1 > task.N) r1 = task.N;
                }
                if (r1 > r0) run_row_slice(&task, r0, r1);
            }
        }
        atomic_fetch_add_explicit(&ctx->done_cnt, 1u, memory_order_release);
    }
    return NULL;
}

static void pool_kick_and_wait(TsCpuInt8Ctx *ctx, int mode) {
    ctx->dispatch_mode = mode;
    ctx->active_workers = ctx->n_threads;
    atomic_store_explicit(&ctx->done_cnt, 0u, memory_order_relaxed);
    atomic_fetch_add_explicit(&ctx->seq, 1u, memory_order_seq_cst);
    if (atomic_load_explicit(&ctx->sleeping, memory_order_seq_cst) > 0u) {
#if TS_HAVE_LINUX_FUTEX
        (void)syscall(SYS_futex, (uint32_t *)&ctx->seq, FUTEX_WAKE_PRIVATE, (int)ctx->n_threads, NULL, NULL, 0);
#else
        pthread_mutex_lock(&ctx->mu);
        pthread_cond_broadcast(&ctx->cv_go);
        pthread_mutex_unlock(&ctx->mu);
#endif
    }

    if (mode == 1) {
        run_expert_batch_worker(ctx, 0u);
    } else {
        uint32_t nt = ctx->n_threads;
        uint32_t r1;
        if (ctx->task.layout == TS_CPU_LAYOUT_TBL16) {
            uint32_t ntiles = (ctx->task.N + 15u) / 16u;
            uint32_t t1 = (uint32_t)((uint64_t)ntiles / nt);
            r1 = t1 * 16u;
            if (r1 > ctx->task.N) r1 = ctx->task.N;
        } else {
            r1 = (uint32_t)((uint64_t)ctx->task.N / nt);
        }
        if (r1 > 0u) run_row_slice(&ctx->task, 0u, r1);
    }

    uint32_t expect = ctx->n_threads - 1u;
    while (atomic_load_explicit(&ctx->done_cnt, memory_order_acquire) < expect) {
        cpu_spin_pause();
    }
}

static void dispatch_rows(TsCpuInt8Ctx *ctx, const RowTask *task) {
    if (!ctx || ctx->n_threads <= 1u || task->N < 32u) {
        run_row_slice(task, 0u, task->N);
        return;
    }
    ctx->task = *task;
    pool_kick_and_wait(ctx, 0);
}

static int init_thread_scratch(ThreadScratch *ts, uint32_t d_model, uint32_t d_ff) {
    memset(ts, 0, sizeof(*ts));
    ts->xq_priv = (int8_t *)malloc(2u * d_model);
    ts->xsc_priv = (float *)malloc(2u * (d_model / 32u) * sizeof(float));
    ts->h = (float *)malloc(2u * d_ff * sizeof(float));
    ts->hr = (float *)malloc(2u * d_ff * sizeof(float));
    ts->hq = (int8_t *)malloc(2u * d_ff);
    ts->hsc = (float *)malloc(2u * (d_ff / 32u) * sizeof(float));
    ts->act_lut_in_priv = (int16_t *)malloc(2u * (size_t)(d_model / 128u) * TS_ACT_LUT_STRIDE * sizeof(int16_t));
    ts->act_lut_mid = (int16_t *)malloc(2u * (size_t)(d_ff / 128u) * TS_ACT_LUT_STRIDE * sizeof(int16_t));
    if (!ts->xq_priv || !ts->xsc_priv || !ts->h || !ts->hr || !ts->hq || !ts->hsc ||
        !ts->act_lut_in_priv || !ts->act_lut_mid ||
        alloc_tbl16_act(&ts->tbl16_in_priv[0], d_model) != 0 ||
        alloc_tbl16_act(&ts->tbl16_in_priv[1], d_model) != 0 ||
        alloc_tbl16_act(&ts->tbl16_mid[0], d_ff) != 0 ||
        alloc_tbl16_act(&ts->tbl16_mid[1], d_ff) != 0) {
        return -1;
    }
    return 0;
}

static void free_thread_scratch(ThreadScratch *ts) {
    free(ts->xq_priv); free(ts->xsc_priv);
    free(ts->h); free(ts->hr); free(ts->hq); free(ts->hsc);
    free(ts->act_lut_in_priv); free(ts->act_lut_mid);
    free_tbl16_act(&ts->tbl16_in_priv[0]);
    free_tbl16_act(&ts->tbl16_in_priv[1]);
    free_tbl16_act(&ts->tbl16_mid[0]);
    free_tbl16_act(&ts->tbl16_mid[1]);
    free(ts->tmp_pack);
    memset(ts, 0, sizeof(*ts));
}

void ts_cpu_int8_set_opt(TsCpuInt8Ctx *ctx, int opt_enabled) {
    if (!ctx) return;
    ctx->opt_enabled = opt_enabled ? 1 : 0;
    ctx->use_i8mm = ctx->opt_enabled ? detect_arm64_i8mm() : 0;
}

int ts_cpu_int8_get_opt(const TsCpuInt8Ctx *ctx) {
    return ctx ? ctx->opt_enabled : 0;
}

void ts_cpu_int8_set_pin(TsCpuInt8Ctx *ctx, int pin_enabled) {
    if (!ctx) return;
    ctx->pin_enabled = pin_enabled ? 1 : 0;
}

int ts_cpu_int8_get_pin(const TsCpuInt8Ctx *ctx) {
    return ctx ? ctx->pin_enabled : 0;
}

int ts_cpu_int8_prepack_slot(
    TsCpuInt8Ctx *ctx,
    uint64_t slot_key,
    const uint8_t *record,
    uint32_t planes,
    TsCpuInt8Layout layout
) {
    if (!ctx || slot_key == 0u || !record || (planes != 1u && planes != 2u)) return -1;
    if (layout != TS_CPU_LAYOUT_2BIT && layout != TS_CPU_LAYOUT_TBL16) return 0;
    size_t up_off = 0, dn_off = 0;
    int hit = 0;
    const uint8_t *p = get_or_pack_expert(ctx, slot_key, record, planes, layout, NULL, NULL, &up_off, &dn_off, &hit, NULL);
    return p ? 0 : -1;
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

    const char *eopt = getenv("TF_VK_CPU_INT8_OPT");
    ctx->opt_enabled = (eopt && eopt[0] != '\0' && eopt[0] != '0') ? 1 : 0;
    ctx->use_i8mm = ctx->opt_enabled ? detect_arm64_i8mm() : 0;

    detect_big_cores(ctx->big_cores, &ctx->n_big_cores);
    const char *epin = getenv("TF_VK_CPU_INT8_PIN");
    const char *ecv2 = getenv("TF_VK_CPU_INT8_COEXEC_V2");
    if (epin && epin[0] != '\0') {
        ctx->pin_enabled = (epin[0] != '0') ? 1 : 0;
    } else if (ecv2 && ecv2[0] != '\0' && ecv2[0] != '0') {
        ctx->pin_enabled = 1;
    } else {
        ctx->pin_enabled = 0;
    }

    /* Fixed-budget resident pre-packed slot cache (default 128 slots ~ 256 MB cap for tbl16/2bit). */
    uint32_t pack_slots = 128u;
    const char *epmb = getenv("TF_VK_CPU_INT8_PACK_CACHE_MB");
    if (epmb && epmb[0] != '\0') {
        int mb = atoi(epmb);
        if (mb <= 0) pack_slots = 0u;
        else {
            size_t slot_b = ts_cpu_int8_layout_bytes(d_model, d_ff, 2u, TS_CPU_LAYOUT_TBL16);
            pack_slots = (uint32_t)(((size_t)mb * 1024u * 1024u) / (slot_b ? slot_b : (2u * 1024u * 1024u)));
            if (pack_slots < 8u) pack_slots = 8u;
            if (pack_slots > 1024u) pack_slots = 1024u;
        }
    }
    pthread_mutex_init(&ctx->pack_mu, NULL);
    if (pack_slots > 0u) {
        ctx->pack_cache = (SlotPackEntry *)calloc(pack_slots, sizeof(SlotPackEntry));
        if (ctx->pack_cache) {
            ctx->pack_cache_slots = pack_slots;
            for (uint32_t i = 0; i < pack_slots; ++i) {
                ctx->pack_cache[i].state = 0u;
                ctx->pack_cache[i].refcnt = 0u;
            }
        }
    }

    atomic_init(&ctx->seq, 0u);
    atomic_init(&ctx->done_cnt, 0u);
    atomic_init(&ctx->sleeping, 0u);
    atomic_init(&ctx->next_job, 0u);
#if !TS_HAVE_LINUX_FUTEX
    pthread_mutex_init(&ctx->mu, NULL);
    pthread_cond_init(&ctx->cv_go, NULL);
#endif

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
        !ctx->act_lut_in || !ctx->act_lut_mid ||
        alloc_tbl16_act(&ctx->tbl16_in[0], d_model) != 0 ||
        alloc_tbl16_act(&ctx->tbl16_in[1], d_model) != 0 ||
        alloc_tbl16_act(&ctx->tbl16_mid[0], d_ff) != 0 ||
        alloc_tbl16_act(&ctx->tbl16_mid[1], d_ff) != 0) {
        ts_cpu_int8_destroy(ctx);
        return NULL;
    }

    for (uint32_t t = 0; t < n_threads; ++t) {
        if (init_thread_scratch(&ctx->tscratch[t], d_model, d_ff) != 0) {
            ts_cpu_int8_destroy(ctx);
            return NULL;
        }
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
        ctx->stop = 1;
        atomic_fetch_add_explicit(&ctx->seq, 1u, memory_order_seq_cst);
#if TS_HAVE_LINUX_FUTEX
        (void)syscall(SYS_futex, (uint32_t *)&ctx->seq, FUTEX_WAKE_PRIVATE, (int)ctx->n_threads, NULL, NULL, 0);
#else
        pthread_mutex_lock(&ctx->mu);
        pthread_cond_broadcast(&ctx->cv_go);
        pthread_mutex_unlock(&ctx->mu);
#endif
        for (uint32_t t = 1u; t < ctx->n_threads; ++t) {
            if (ctx->threads[t]) pthread_join(ctx->threads[t], NULL);
        }
    }
#if !TS_HAVE_LINUX_FUTEX
    pthread_cond_destroy(&ctx->cv_go);
    pthread_mutex_destroy(&ctx->mu);
#endif
    if (ctx->pack_cache) {
        for (uint32_t i = 0; i < ctx->pack_cache_slots; ++i) free(ctx->pack_cache[i].data);
        free(ctx->pack_cache);
    }
    pthread_mutex_destroy(&ctx->pack_mu);
    for (uint32_t t = 0; t < TS_CPU_MAX_THREADS; ++t) {
        free_thread_scratch(&ctx->tscratch[t]);
    }
    free(ctx->xr); free(ctx->xq); free(ctx->xsc);
    free(ctx->h); free(ctx->hr); free(ctx->hq); free(ctx->hsc);
    free(ctx->act_lut_in); free(ctx->act_lut_mid);
    free_tbl16_act(&ctx->tbl16_in[0]);
    free_tbl16_act(&ctx->tbl16_in[1]);
    free_tbl16_act(&ctx->tbl16_mid[0]);
    free_tbl16_act(&ctx->tbl16_mid[1]);
    free(ctx->tmp_pack);
    free(ctx);
}

int ts_cpu_int8_run_expert_f32(
    TsCpuInt8Ctx *ctx,
    const uint16_t *x_bf16,
    uint32_t M,
    uint32_t x_stride,
    const TsExpertRecord *record,
    TsInt8Grain grain,
    TsCpuInt8Layout layout,
    const uint8_t *rec_packed_gu,
    const uint8_t *rec_packed_dn,
    float *y_f32,
    uint32_t y_stride,
    TsCpuInt8Prof *prof
) {
    pthread_once(&g_lut_once, init_lut5);
    if (!ctx || !x_bf16 || !record || !y_f32 || M == 0u || M > 2u) return -1;
    uint32_t D = record->d_model;
    uint32_t MI = record->d_ff;
    if (D != ctx->d_model || MI != ctx->d_ff) return -1;

    int opt = ctx->opt_enabled;
    uint64_t t0 = prof ? ts_now_ns() : 0;
    for (uint32_t m = 0; m < M; ++m) {
        if (opt) ts_rot_bf16_to_f32_opt(x_bf16 + (size_t)m * x_stride, D, record->rot_in_dim, record->signs_in, ctx->xr + (size_t)m * D);
        else     ts_rot_bf16_to_f32(x_bf16 + (size_t)m * x_stride, D, record->rot_in_dim, record->signs_in, ctx->xr + (size_t)m * D);
    }
    if (opt) ts_int8_quantize_batch_opt(ctx->xr, M, D, grain, ctx->xq, ctx->xsc);
    else     ts_int8_quantize_batch(ctx->xr, M, D, grain, ctx->xq, ctx->xsc);

    const int use_act_lut = (layout == TS_CPU_LAYOUT_ZERO_SKIP && grain != TS_INT8_GRAIN_PER_32);
    const int use_tbl16 = (layout == TS_CPU_LAYOUT_TBL16);
    const size_t lut_in_tok = (size_t)(D / 128u) * TS_ACT_LUT_STRIDE;
    const size_t lut_mid_tok = (size_t)(MI / 128u) * TS_ACT_LUT_STRIDE;
    if (use_act_lut) {
        for (uint32_t m = 0; m < M; ++m) {
            build_act_lut_k(ctx->xq + (size_t)m * D, D, ctx->act_lut_in + (size_t)m * lut_in_tok);
        }
    }
    if (use_tbl16) {
        for (uint32_t m = 0; m < M; ++m) {
            ts_build_tbl16_act(ctx->xq + (size_t)m * D, D, &ctx->tbl16_in[m]);
        }
    }
    uint64_t t1 = prof ? ts_now_ns() : 0;
    if (prof) prof->quant_ns += (t1 - t0);

    size_t raw_gu_row = (size_t)(D / 128u) * record->gate_up_planes * 28u;
    const uint8_t *gu_ptr = record->gate_up;
    const uint8_t *up_ptr = record->gate_up + (size_t)MI * raw_gu_row;
    const uint8_t *dn_ptr = record->down;
    size_t gu_stride = raw_gu_row;
    size_t dn_stride = (size_t)(MI / 128u) * record->down_planes * 28u;

    uint64_t tp0 = prof ? ts_now_ns() : 0;
    if (layout == TS_CPU_LAYOUT_2BIT) {
        gu_stride = (size_t)(D / 128u) * record->gate_up_planes * 34u;
        dn_stride = (size_t)(MI / 128u) * record->down_planes * 34u;
        if (rec_packed_gu && rec_packed_dn) {
            gu_ptr = rec_packed_gu;
            up_ptr = rec_packed_gu + (size_t)MI * gu_stride;
            dn_ptr = rec_packed_dn;
        } else {
            size_t gu_sz = (size_t)(2u * MI) * gu_stride;
            size_t dn_sz = (size_t)D * dn_stride;
            if (ensure_pack_buf(&ctx->tmp_pack, &ctx->tmp_pack_cap, gu_sz + dn_sz) != 0) return -2;
            ts_cpu_int8_pack_2bit(record->gate_up, 2u * MI, D, record->gate_up_planes, ctx->tmp_pack);
            ts_cpu_int8_pack_2bit(record->down, D, MI, record->down_planes, ctx->tmp_pack + gu_sz);
            gu_ptr = ctx->tmp_pack;
            up_ptr = ctx->tmp_pack + (size_t)MI * gu_stride;
            dn_ptr = ctx->tmp_pack + gu_sz;
        }
    } else if (layout == TS_CPU_LAYOUT_TBL16) {
        size_t g_sz = ts_cpu_int8_ptq3_sm_bytes(MI, D, record->gate_up_planes);
        size_t d_sz = ts_cpu_int8_ptq3_sm_bytes(D, MI, record->down_planes);
        gu_stride = (size_t)(D / 128u) * record->gate_up_planes * TS_PTQ3_SM_TILE16_BYTES;
        dn_stride = (size_t)(MI / 128u) * record->down_planes * TS_PTQ3_SM_TILE16_BYTES;
        if (rec_packed_gu && rec_packed_dn) {
            gu_ptr = rec_packed_gu;
            up_ptr = rec_packed_gu + g_sz;
            dn_ptr = rec_packed_dn;
        } else {
            if (ensure_pack_buf(&ctx->tmp_pack, &ctx->tmp_pack_cap, 2u * g_sz + d_sz) != 0) return -2;
            ts_cpu_int8_pack_ptq3_sm(record->gate_up, MI, D, record->gate_up_planes, ctx->tmp_pack);
            ts_cpu_int8_pack_ptq3_sm(record->gate_up + (size_t)MI * raw_gu_row, MI, D, record->gate_up_planes, ctx->tmp_pack + g_sz);
            ts_cpu_int8_pack_ptq3_sm(record->down, D, MI, record->down_planes, ctx->tmp_pack + 2u * g_sz);
            gu_ptr = ctx->tmp_pack;
            up_ptr = ctx->tmp_pack + g_sz;
            dn_ptr = ctx->tmp_pack + 2u * g_sz;
        }
    }
    if (prof) prof->unpack_ns += (ts_now_ns() - tp0);

    RowTask t_gu = {
        .kind = 0,
        .opt_kernel = opt,
        .use_i8mm = ctx->use_i8mm,
        .w_base = gu_ptr,
        .up_base = up_ptr,
        .row_bytes = gu_stride,
        .N = MI,
        .K = D,
        .planes = record->gate_up_planes,
        .M = M,
        .q0 = ctx->xq,
        .q1 = (M == 2u) ? (ctx->xq + D) : NULL,
        .act_lut0 = use_act_lut ? ctx->act_lut_in : NULL,
        .act_lut1 = (use_act_lut && M == 2u) ? (ctx->act_lut_in + lut_in_tok) : NULL,
        .tbl16_0 = use_tbl16 ? &ctx->tbl16_in[0] : NULL,
        .tbl16_1 = (use_tbl16 && M == 2u) ? &ctx->tbl16_in[1] : NULL,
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
    if (prof) { prof->sum_ns += (t3 - t2); prof->dot_ns += (t3 - t2); }

    for (uint32_t m = 0; m < M; ++m) {
        if (opt) ts_rot_f32_opt(ctx->h + (size_t)m * MI, MI, record->rot_mid_dim, record->signs_mid, ctx->hr + (size_t)m * MI);
        else     ts_rot_f32(ctx->h + (size_t)m * MI, MI, record->rot_mid_dim, record->signs_mid, ctx->hr + (size_t)m * MI);
    }
    if (opt) ts_int8_quantize_batch_opt(ctx->hr, M, MI, grain, ctx->hq, ctx->hsc);
    else     ts_int8_quantize_batch(ctx->hr, M, MI, grain, ctx->hq, ctx->hsc);
    if (use_act_lut) {
        for (uint32_t m = 0; m < M; ++m) {
            build_act_lut_k(ctx->hq + (size_t)m * MI, MI, ctx->act_lut_mid + (size_t)m * lut_mid_tok);
        }
    }
    if (use_tbl16) {
        for (uint32_t m = 0; m < M; ++m) {
            ts_build_tbl16_act(ctx->hq + (size_t)m * MI, MI, &ctx->tbl16_mid[m]);
        }
    }
    uint64_t t4 = prof ? ts_now_ns() : 0;
    if (prof) prof->quant_ns += (t4 - t3);

    RowTask t_dn = {
        .kind = 1,
        .opt_kernel = opt,
        .use_i8mm = ctx->use_i8mm,
        .w_base = dn_ptr,
        .up_base = NULL,
        .row_bytes = dn_stride,
        .N = D,
        .K = MI,
        .planes = record->down_planes,
        .M = M,
        .q0 = ctx->hq,
        .q1 = (M == 2u) ? (ctx->hq + MI) : NULL,
        .act_lut0 = use_act_lut ? ctx->act_lut_mid : NULL,
        .act_lut1 = (use_act_lut && M == 2u) ? (ctx->act_lut_mid + lut_mid_tok) : NULL,
        .tbl16_0 = use_tbl16 ? &ctx->tbl16_mid[0] : NULL,
        .tbl16_1 = (use_tbl16 && M == 2u) ? &ctx->tbl16_mid[1] : NULL,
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
        prof->dot_ns += (t5 - t4);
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

    int opt = ctx->opt_enabled;
    if (ctx->pin_enabled && ctx->n_big_cores > 0u) {
        pin_current_thread(ctx->big_cores[0]);
    }
    /* Rotate all active input vectors ONCE per layer! */
    uint64_t tq0 = prof ? ts_now_ns() : 0;
    for (uint32_t v = 0; v < vectors; ++v) {
        if (opt) ts_rot_bf16_to_f32_opt(x_bf16 + (size_t)v * d_model, d_model, rot_in_dim, signs_in, ctx->xr + (size_t)v * d_model);
        else     ts_rot_bf16_to_f32(x_bf16 + (size_t)v * d_model, d_model, rot_in_dim, signs_in, ctx->xr + (size_t)v * d_model);
    }
    const int use_act_lut = (layout == TS_CPU_LAYOUT_ZERO_SKIP && grain != TS_INT8_GRAIN_PER_32);
    const int use_tbl16 = (layout == TS_CPU_LAYOUT_TBL16);
    const size_t lut_in_tok = (size_t)(d_model / 128u) * TS_ACT_LUT_STRIDE;
    const size_t lut_mid_tok = (size_t)(d_ff / 128u) * TS_ACT_LUT_STRIDE;
    if (grain != TS_INT8_GRAIN_PER_EXPERT_CALL) {
        if (opt) ts_int8_quantize_batch_opt(ctx->xr, vectors, d_model, grain, ctx->xq, ctx->xsc);
        else     ts_int8_quantize_batch(ctx->xr, vectors, d_model, grain, ctx->xq, ctx->xsc);
    }
    uint64_t tq1 = prof ? ts_now_ns() : 0;
    if (prof) prof->quant_ns += (tq1 - tq0);
    if (grain != TS_INT8_GRAIN_PER_EXPERT_CALL && (use_act_lut || use_tbl16)) {
        if (use_act_lut) {
            for (uint32_t v = 0; v < vectors; ++v) {
                build_act_lut_k(ctx->xq + (size_t)v * d_model, d_model, ctx->act_lut_in + (size_t)v * lut_in_tok);
            }
        }
        if (use_tbl16) {
            for (uint32_t v = 0; v < vectors; ++v) {
                ts_build_tbl16_act(ctx->xq + (size_t)v * d_model, d_model, &ctx->tbl16_in[v]);
            }
        }
        if (prof) prof->unpack_ns += (ts_now_ns() - tq1);
    }

    /*
     * Priority 1 (opt_enabled): One expert per big core!
     * When n_jobs >= 2 and n_threads >= 2, launch all cores ONCE per layer with atomic work-stealing
     * (1 wakeup/layer instead of 2*n_jobs wakeups, zero cross-core barriers between gate_up/rot/down).
     */
    if (opt && n_jobs >= 2u && ctx->n_threads >= 2u) {
        uint64_t ts0 = prof ? ts_now_ns() : 0;
        ctx->batch_task = (ExpertBatchTask){
            .jobs = jobs,
            .n_jobs = n_jobs,
            .vectors = vectors,
            .d_model = d_model,
            .d_ff = d_ff,
            .topk = topk,
            .rot_mid_dim = rot_mid_dim,
            .signs_mid = signs_mid,
            .grain = grain,
            .layout = layout,
            .use_i8mm = ctx->use_i8mm,
            .do_prof = (prof != NULL) ? 1 : 0,
            .xr = ctx->xr,
            .xq = ctx->xq,
            .xsc = ctx->xsc,
            .act_lut_in = use_act_lut ? ctx->act_lut_in : NULL,
            .tbl16_in = use_tbl16 ? ctx->tbl16_in : NULL,
            .ys_bf16 = ys_bf16
        };
        atomic_store_explicit(&ctx->next_job, 0u, memory_order_relaxed);
        pool_kick_and_wait(ctx, 1);
        if (prof) {
            uint64_t wall = ts_now_ns() - ts0;
            uint64_t t_q = 0, t_u = 0, t_d = 0, ph = 0, pm = 0;
            for (uint32_t t = 0; t < ctx->n_threads; ++t) {
                t_q += ctx->tscratch[t].prof_quant_ns;
                t_u += ctx->tscratch[t].prof_unpack_ns;
                t_d += ctx->tscratch[t].prof_dot_ns;
                ph += ctx->tscratch[t].prof_pack_hits;
                pm += ctx->tscratch[t].prof_pack_misses;
            }
            /* Scale thread-summed phases proportionally to wall-clock elapsed time for accurate per-step ms. */
            uint64_t t_tot = t_q + t_u + t_d;
            if (t_tot > 0u) {
                prof->quant_ns  += (wall * t_q) / t_tot;
                prof->unpack_ns += (wall * t_u) / t_tot;
                prof->dot_ns    += (wall * t_d) / t_tot;
            } else {
                prof->dot_ns += wall;
            }
            prof->sum_ns += wall;
            prof->pack_hits += ph;
            prof->pack_misses += pm;
            for (uint32_t ji = 0; ji < n_jobs; ++ji) {
                if (jobs[ji].slot_t0 != 0xffffffffu || (vectors == 2u && jobs[ji].slot_t1 != 0xffffffffu)) {
                    prof->experts += 1u;
                }
            }
        }
        return 0;
    }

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
        const uint8_t *up_ptr = job->record + (size_t)d_ff * raw_gu_row;
        const uint8_t *dn_ptr = job->record + raw_gu_bytes;
        size_t gu_stride = raw_gu_row;
        size_t dn_stride = (size_t)(d_ff / 128u) * planes * 28u;

        uint64_t tp0 = prof ? ts_now_ns() : 0;
        SlotPackEntry *pack_entry = NULL;
        if (layout == TS_CPU_LAYOUT_2BIT || layout == TS_CPU_LAYOUT_TBL16) {
            size_t up_off = 0, dn_off = 0;
            int was_hit = 0;
            const uint8_t *pk = get_or_pack_expert(ctx, job->slot_key, job->record, planes, layout,
                                                   &ctx->tmp_pack, &ctx->tmp_pack_cap, &up_off, &dn_off, &was_hit, &pack_entry);
            if (!pk) return -2;
            gu_ptr = pk;
            up_ptr = pk + up_off;
            dn_ptr = pk + dn_off;
            if (layout == TS_CPU_LAYOUT_2BIT) {
                gu_stride = (size_t)(d_model / 128u) * planes * 34u;
                dn_stride = (size_t)(d_ff / 128u) * planes * 34u;
            } else {
                gu_stride = (size_t)(d_model / 128u) * planes * TS_PTQ3_SM_TILE16_BYTES;
                dn_stride = (size_t)(d_ff / 128u) * planes * TS_PTQ3_SM_TILE16_BYTES;
            }
            if (prof) {
                if (was_hit) prof->pack_hits += 1u;
                else prof->pack_misses += 1u;
            }
        }
        if (prof) prof->unpack_ns += (ts_now_ns() - tp0);

        const int8_t *q0 = NULL, *q1 = NULL;
        const int16_t *al0 = NULL, *al1 = NULL;
        const TsTbl16Act *tb0 = NULL, *tb1 = NULL;
        const float *sc0 = NULL, *sc1 = NULL;
        if (grain == TS_INT8_GRAIN_PER_EXPERT_CALL) {
            uint64_t tq2 = prof ? ts_now_ns() : 0;
            if (has0 && has1) {
                if (opt) ts_int8_quantize_batch_opt(ctx->xr, 2u, d_model, grain, ctx->xq, ctx->xsc);
                else     ts_int8_quantize_batch(ctx->xr, 2u, d_model, grain, ctx->xq, ctx->xsc);
                q0 = ctx->xq; q1 = ctx->xq + d_model;
                sc0 = ctx->xsc; sc1 = ctx->xsc;
                if (use_act_lut) {
                    build_act_lut_k(q0, d_model, ctx->act_lut_in);
                    build_act_lut_k(q1, d_model, ctx->act_lut_in + lut_in_tok);
                    al0 = ctx->act_lut_in;
                    al1 = ctx->act_lut_in + lut_in_tok;
                }
                if (use_tbl16) {
                    ts_build_tbl16_act(q0, d_model, &ctx->tbl16_in[0]);
                    ts_build_tbl16_act(q1, d_model, &ctx->tbl16_in[1]);
                    tb0 = &ctx->tbl16_in[0];
                    tb1 = &ctx->tbl16_in[1];
                }
            } else {
                uint32_t v = has0 ? 0u : 1u;
                if (opt) ts_int8_quantize_batch_opt(ctx->xr + (size_t)v * d_model, 1u, d_model, grain, ctx->xq, ctx->xsc);
                else     ts_int8_quantize_batch(ctx->xr + (size_t)v * d_model, 1u, d_model, grain, ctx->xq, ctx->xsc);
                q0 = ctx->xq; sc0 = ctx->xsc;
                if (use_act_lut) {
                    build_act_lut_k(q0, d_model, ctx->act_lut_in);
                    al0 = ctx->act_lut_in;
                }
                if (use_tbl16) {
                    ts_build_tbl16_act(q0, d_model, &ctx->tbl16_in[0]);
                    tb0 = &ctx->tbl16_in[0];
                }
            }
            if (prof) prof->quant_ns += (ts_now_ns() - tq2);
        } else {
            if (has0 && has1) {
                q0 = ctx->xq;
                q1 = ctx->xq + d_model;
                sc0 = scale_ptr_for(ctx->xsc, 0u, d_model, grain);
                sc1 = scale_ptr_for(ctx->xsc, 1u, d_model, grain);
                if (use_act_lut) { al0 = ctx->act_lut_in; al1 = ctx->act_lut_in + lut_in_tok; }
                if (use_tbl16) { tb0 = &ctx->tbl16_in[0]; tb1 = &ctx->tbl16_in[1]; }
            } else {
                uint32_t v = has0 ? 0u : 1u;
                q0 = ctx->xq + (size_t)v * d_model;
                sc0 = scale_ptr_for(ctx->xsc, v, d_model, grain);
                if (use_act_lut) al0 = ctx->act_lut_in + (size_t)v * lut_in_tok;
                if (use_tbl16) tb0 = &ctx->tbl16_in[v];
            }
        }

        RowTask t_gu = {
            .kind = 0,
            .opt_kernel = opt,
            .use_i8mm = ctx->use_i8mm,
            .w_base = gu_ptr,
            .up_base = up_ptr,
            .row_bytes = gu_stride,
            .N = d_ff,
            .K = d_model,
            .planes = planes,
            .M = M,
            .q0 = q0,
            .q1 = q1,
            .act_lut0 = al0,
            .act_lut1 = al1,
            .tbl16_0 = tb0,
            .tbl16_1 = tb1,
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
        if (prof) { prof->sum_ns += (ts1 - ts0); prof->dot_ns += (ts1 - ts0); }

        for (uint32_t m = 0; m < M; ++m) {
            if (opt) ts_rot_f32_opt(ctx->h + (size_t)m * d_ff, d_ff, rot_mid_dim, signs_mid, ctx->hr + (size_t)m * d_ff);
            else     ts_rot_f32(ctx->h + (size_t)m * d_ff, d_ff, rot_mid_dim, signs_mid, ctx->hr + (size_t)m * d_ff);
        }
        if (opt) ts_int8_quantize_batch_opt(ctx->hr, M, d_ff, grain, ctx->hq, ctx->hsc);
        else     ts_int8_quantize_batch(ctx->hr, M, d_ff, grain, ctx->hq, ctx->hsc);
        uint64_t ts2 = prof ? ts_now_ns() : 0;
        if (prof) prof->quant_ns += (ts2 - ts1);
        if (use_act_lut) {
            for (uint32_t m = 0; m < M; ++m) {
                build_act_lut_k(ctx->hq + (size_t)m * d_ff, d_ff, ctx->act_lut_mid + (size_t)m * lut_mid_tok);
            }
        }
        if (use_tbl16) {
            for (uint32_t m = 0; m < M; ++m) {
                ts_build_tbl16_act(ctx->hq + (size_t)m * d_ff, d_ff, &ctx->tbl16_mid[m]);
            }
        }
        uint64_t tu2 = prof ? ts_now_ns() : 0;
        if (prof && (use_act_lut || use_tbl16)) prof->unpack_ns += (tu2 - ts2);

        uint16_t *dst0 = NULL, *dst1 = NULL;
        if (has0 && has1) {
            dst0 = ys_bf16 + (size_t)job->slot_t0 * d_model;
            dst1 = ys_bf16 + (size_t)(topk + job->slot_t1) * d_model;
        } else if (has0) {
            dst0 = ys_bf16 + (size_t)job->slot_t0 * d_model;
        } else {
            dst0 = ys_bf16 + (size_t)(topk + job->slot_t1) * d_model;
        }

        RowTask t_dn = {
            .kind = 1,
            .opt_kernel = opt,
            .use_i8mm = ctx->use_i8mm,
            .w_base = dn_ptr,
            .up_base = NULL,
            .row_bytes = dn_stride,
            .N = d_model,
            .K = d_ff,
            .planes = planes,
            .M = M,
            .q0 = ctx->hq,
            .q1 = (M == 2u) ? (ctx->hq + d_ff) : NULL,
            .act_lut0 = use_act_lut ? ctx->act_lut_mid : NULL,
            .act_lut1 = (use_act_lut && M == 2u) ? (ctx->act_lut_mid + lut_mid_tok) : NULL,
            .tbl16_0 = use_tbl16 ? &ctx->tbl16_mid[0] : NULL,
            .tbl16_1 = (use_tbl16 && M == 2u) ? &ctx->tbl16_mid[1] : NULL,
            .sc0 = scale_ptr_for(ctx->hsc, 0u, d_ff, grain),
            .sc1 = (M == 2u) ? scale_ptr_for(ctx->hsc, 1u, d_ff, grain) : NULL,
            .grain = grain,
            .layout = layout,
            .out0 = NULL,
            .out1 = NULL,
            .out0_bf16 = dst0,
            .out1_bf16 = dst1
        };
        uint64_t ts3_0 = prof ? ts_now_ns() : 0;
        dispatch_rows(ctx, &t_dn);
        uint64_t ts3 = prof ? ts_now_ns() : 0;
        if (prof) {
            prof->sum_ns += (ts3 - ts3_0);
            prof->dot_ns += (ts3 - ts3_0);
            prof->experts += 1u;
        }
        release_packed_expert(ctx, pack_entry);
    }
    return 0;
}
