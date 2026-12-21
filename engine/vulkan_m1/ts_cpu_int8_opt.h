/*
 * Priority 1 CPU INT8 kernel library (included by ts_cpu_int8.c):
 *   1. Runtime FEAT_I8MM detection (getauxval(AT_HWCAP2) & HWCAP2_I8MM, SDOT fallback)
 *   2. NEON H128 FWHT (ts_rot_bf16_to_f32_opt / ts_rot_f32_opt) - 0 ULP vs Piece 0
 *   3. NEON hardware RNE quantize (vcvtnq_s32_f32) - 0 ULP vs Piece 0
 *   4. Register-only NEON tail on bytes 24..25 (no scalar LUT stall)
 *   5. 4-row register-blocked NEON SDOT & FEAT_I8MM (vmmlaq_s32 / SMMLA) kernels + non-temporal prefetch
 *   6. Lossless 3-trit sign-magnitude (ptq3_sm: [sign:1 | mag:4], 14 mags <= 16, zero weight changes)
 *      + 16-row in-register NEON vqtbl1q_s8 LUT kernel - 0 ULP vs Piece 0 across all 4 grains
 *
 * Strictly FP_CONTRACT OFF (inherited from ts_cpu_int8.c).
 */

#ifndef TF_TS_CPU_INT8_OPT_H
#define TF_TS_CPU_INT8_OPT_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1UL << 13)
#endif
#endif

static int g_i8mm_cached = -1;

static int detect_arm64_i8mm(void) {
    if (g_i8mm_cached >= 0) return g_i8mm_cached;
    const char *env = getenv("TF_VK_CPU_INT8_I8MM");
    if (env && env[0] == '0') {
        g_i8mm_cached = 0;
        return 0;
    }
#if defined(__linux__) && defined(__aarch64__) && defined(__ARM_NEON)
    unsigned long h2 = getauxval(AT_HWCAP2);
    g_i8mm_cached = (h2 & HWCAP2_I8MM) ? 1 : 0;
#else
    g_i8mm_cached = 0;
#endif
    return g_i8mm_cached;
}

/* ======================== NEON H128 FWHT + NEON RNE Quantize (0 ULP vs Piece 0) ======================== */

#if TS_HAVE_NEON
static inline void fwht128_neon_inplace(float *buf, float inv_sqrt_128) {
    float32x4_t v[32];
    for (int i = 0; i < 32; ++i) v[i] = vld1q_f32(buf + i * 4);

    /* Stage h = 1: pairs (0,1), (2,3) in exact IEEE-754 order */
    for (int i = 0; i < 32; i += 2) {
        float32x4_t even = vuzp1q_f32(v[i], v[i + 1]);
        float32x4_t odd  = vuzp2q_f32(v[i], v[i + 1]);
        float32x4_t sum  = vaddq_f32(even, odd);
        float32x4_t dif  = vsubq_f32(even, odd);
        v[i]     = vzip1q_f32(sum, dif);
        v[i + 1] = vzip2q_f32(sum, dif);
    }
    /* Stage h = 2: pairs (0,2), (1,3) */
    for (int i = 0; i < 32; ++i) {
        float32x2_t lo = vget_low_f32(v[i]);
        float32x2_t hi = vget_high_f32(v[i]);
        v[i] = vcombine_f32(vadd_f32(lo, hi), vsub_f32(lo, hi));
    }
    /* Stages h = 4, 8, 16, 32, 64 (vector strides s = 1, 2, 4, 8, 16) */
    for (int s = 1; s < 32; s <<= 1) {
        for (int b = 0; b < 32; b += (s << 1)) {
            for (int j = 0; j < s; ++j) {
                float32x4_t a = v[b + j];
                float32x4_t c = v[b + j + s];
                v[b + j]     = vaddq_f32(a, c);
                v[b + j + s] = vsubq_f32(a, c);
            }
        }
    }
    float32x4_t vscale = vdupq_n_f32(inv_sqrt_128);
    for (int i = 0; i < 32; ++i) {
        vst1q_f32(buf + i * 4, vmulq_f32(v[i], vscale));
    }
}

static void ts_rot_bf16_to_f32_opt(
    const uint16_t *in_bf16,
    uint32_t len,
    uint32_t rot_dim,
    const int8_t *signs,
    float *out_f32
) {
    if (rot_dim != 128u || (len & 127u) != 0u) {
        ts_rot_bf16_to_f32(in_bf16, len, rot_dim, signs, out_f32);
        return;
    }
    const float inv_sqrt_n = 1.0f / sqrtf(128.0f);
    for (uint32_t base = 0; base < len; base += 128u) {
        float *dst = out_f32 + base;
        if (signs) {
            for (uint32_t i = 0; i < 128u; i += 4u) {
                uint32_t u0 = (uint32_t)in_bf16[base + i + 0u] << 16u;
                uint32_t u1 = (uint32_t)in_bf16[base + i + 1u] << 16u;
                uint32_t u2 = (uint32_t)in_bf16[base + i + 2u] << 16u;
                uint32_t u3 = (uint32_t)in_bf16[base + i + 3u] << 16u;
                uint32x4_t vu = { u0, u1, u2, u3 };
                float32x4_t vf = vreinterpretq_f32_u32(vu);
                /* Exact sign multiply: signs[i] in {-1, +1} -> float(signs[i]) * vf */
                int32_t s0 = signs[i + 0u], s1 = signs[i + 1u], s2 = signs[i + 2u], s3 = signs[i + 3u];
                int32x4_t vsi = { s0, s1, s2, s3 };
                vst1q_f32(dst + i, vmulq_f32(vf, vcvtq_f32_s32(vsi)));
            }
        } else {
            for (uint32_t i = 0; i < 128u; i += 4u) {
                uint32x4_t vu = {
                    (uint32_t)in_bf16[base + i + 0u] << 16u,
                    (uint32_t)in_bf16[base + i + 1u] << 16u,
                    (uint32_t)in_bf16[base + i + 2u] << 16u,
                    (uint32_t)in_bf16[base + i + 3u] << 16u
                };
                vst1q_f32(dst + i, vreinterpretq_f32_u32(vu));
            }
        }
        fwht128_neon_inplace(dst, inv_sqrt_n);
    }
}

static void ts_rot_f32_opt(
    const float *in_f32,
    uint32_t len,
    uint32_t rot_dim,
    const int8_t *signs,
    float *out_f32
) {
    if (rot_dim != 128u || (len & 127u) != 0u) {
        ts_rot_f32(in_f32, len, rot_dim, signs, out_f32);
        return;
    }
    const float inv_sqrt_n = 1.0f / sqrtf(128.0f);
    for (uint32_t base = 0; base < len; base += 128u) {
        float *dst = out_f32 + base;
        if (signs) {
            for (uint32_t i = 0; i < 128u; i += 4u) {
                int32x4_t vsi = { signs[i + 0u], signs[i + 1u], signs[i + 2u], signs[i + 3u] };
                vst1q_f32(dst + i, vmulq_f32(vld1q_f32(in_f32 + base + i), vcvtq_f32_s32(vsi)));
            }
        } else {
            memcpy(dst, in_f32 + base, 128u * sizeof(float));
        }
        fwht128_neon_inplace(dst, inv_sqrt_n);
    }
}

static inline float quantize_slice_neon(const float *x, uint32_t len, int8_t *q) {
    float32x4_t vmax0 = vdupq_n_f32(0.0f);
    float32x4_t vmax1 = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 8u <= len; i += 8u) {
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(x + i)));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(x + i + 4u)));
    }
    float amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
    for (; i < len; ++i) {
        float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }
    if (amax == 0.0f) {
        memset(q, 0, len);
        return 0.0f;
    }
    float scale = amax / 127.0f;
    float inv = 127.0f / amax;
    float32x4_t vinv = vdupq_n_f32(inv);
    int8x16_t vmin8 = vdupq_n_s8(-127);
    int8x16_t vmax8 = vdupq_n_s8(127);
    i = 0;
    for (; i + 16u <= len; i += 16u) {
        int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 0u), vinv));
        int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4u), vinv));
        int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 8u), vinv));
        int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 12u), vinv));
        int16x8_t h0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        int16x8_t h1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
        int8x16_t b  = vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1));
        b = vmaxq_s8(vminq_s8(b, vmax8), vmin8);
        vst1q_s8(q + i, b);
    }
    for (; i < len; ++i) {
        int32_t qv = vget_lane_s32(vcvtn_s32_f32(vdup_n_f32(x[i] * inv)), 0);
        if (qv > 127) qv = 127;
        if (qv < -127) qv = -127;
        q[i] = (int8_t)qv;
    }
    return scale;
}

static void ts_int8_quantize_batch_opt(
    const float *x,
    uint32_t M,
    uint32_t K,
    TsInt8Grain grain,
    int8_t *q_out,
    float *scales_out
) {
    if (grain == TS_INT8_GRAIN_PER_TOKEN) {
        for (uint32_t m = 0; m < M; ++m) {
            scales_out[m] = quantize_slice_neon(x + (size_t)m * K, K, q_out + (size_t)m * K);
        }
    } else if (grain == TS_INT8_GRAIN_PER_128) {
        uint32_t nb = K / 128u;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t b = 0; b < nb; ++b) {
                scales_out[(size_t)m * nb + b] =
                    quantize_slice_neon(x + (size_t)m * K + (size_t)b * 128u, 128u,
                                        q_out + (size_t)m * K + (size_t)b * 128u);
            }
        }
    } else if (grain == TS_INT8_GRAIN_PER_32) {
        uint32_t nb32 = K / 32u;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t b = 0; b < nb32; ++b) {
                scales_out[(size_t)m * nb32 + b] =
                    quantize_slice_neon(x + (size_t)m * K + (size_t)b * 32u, 32u,
                                        q_out + (size_t)m * K + (size_t)b * 32u);
            }
        }
    } else {
        scales_out[0] = quantize_slice_neon(x, M * K, q_out);
    }
}
#else
static inline void ts_rot_bf16_to_f32_opt(const uint16_t *in, uint32_t len, uint32_t rd, const int8_t *s, float *out) {
    ts_rot_bf16_to_f32(in, len, rd, s, out);
}
static inline void ts_rot_f32_opt(const float *in, uint32_t len, uint32_t rd, const int8_t *s, float *out) {
    ts_rot_f32(in, len, rd, s, out);
}
static inline void ts_int8_quantize_batch_opt(const float *x, uint32_t M, uint32_t K, TsInt8Grain g, int8_t *q, float *sc) {
    ts_int8_quantize_batch(x, M, K, g, q, sc);
}
#endif

/* ======================== Register-only NEON Unpack + 4-Row Blocking + FEAT_I8MM ======================== */

#if TS_HAVE_NEON && TS_HAVE_SDOT
/*
 * Register-only NEON unpack of one 28-byte ptq1_0 plane into 8 x int8x16_t vectors (weights 0..127).
 * Zero scalar LUT loads, zero stack stalls: bytes 24..25 decoded purely in NEON registers!
 */
static inline void neon_unpack_ptq128_regs(const uint8_t *blk, int8x16_t out[8]) {
    const uint8x16_t v86 = vdupq_n_u8(86u);
    const uint8x16_t v171 = vdupq_n_u8(171u);
    const int8x16_t v_neg1 = vdupq_n_s8(-1);

    uint8x16_t x0 = vld1q_u8(blk);
    out[0] = vsubq_s8(v_neg1, vaddq_s8(vreinterpretq_s8_u8(vcgeq_u8(x0, v86)), vreinterpretq_s8_u8(vcgeq_u8(x0, v171))));
    x0 = vaddq_u8(x0, vaddq_u8(x0, x0));
    out[1] = vsubq_s8(v_neg1, vaddq_s8(vreinterpretq_s8_u8(vcgeq_u8(x0, v86)), vreinterpretq_s8_u8(vcgeq_u8(x0, v171))));
    x0 = vaddq_u8(x0, vaddq_u8(x0, x0));
    out[2] = vsubq_s8(v_neg1, vaddq_s8(vreinterpretq_s8_u8(vcgeq_u8(x0, v86)), vreinterpretq_s8_u8(vcgeq_u8(x0, v171))));
    x0 = vaddq_u8(x0, vaddq_u8(x0, x0));
    out[3] = vsubq_s8(v_neg1, vaddq_s8(vreinterpretq_s8_u8(vcgeq_u8(x0, v86)), vreinterpretq_s8_u8(vcgeq_u8(x0, v171))));
    x0 = vaddq_u8(x0, vaddq_u8(x0, x0));
    out[4] = vsubq_s8(v_neg1, vaddq_s8(vreinterpretq_s8_u8(vcgeq_u8(x0, v86)), vreinterpretq_s8_u8(vcgeq_u8(x0, v171))));

    /* Bytes 16..23 (8 bytes -> 5 x 8 weights) + bytes 24..25 (2 bytes -> 4 x 2 weights) in ONE 16-byte register!
     * Load bytes 16..25 into x1 (lanes 0..7 = blk[16..23], lanes 8..9 = blk[24..25], lanes 10..15 = 0). */
    uint8x8_t lo8 = vld1_u8(blk + 16);
    uint8x8_t hi8 = vdup_n_u8(0u);
    hi8 = vset_lane_u8(blk[24], hi8, 0);
    hi8 = vset_lane_u8(blk[25], hi8, 1);
    uint8x16_t x1 = vcombine_u8(lo8, hi8);

    int8x16_t u0 = vsubq_s8(v_neg1, vaddq_s8(vreinterpretq_s8_u8(vcgeq_u8(x1, v86)), vreinterpretq_s8_u8(vcgeq_u8(x1, v171))));
    x1 = vaddq_u8(x1, vaddq_u8(x1, x1));
    int8x16_t u1 = vsubq_s8(v_neg1, vaddq_s8(vreinterpretq_s8_u8(vcgeq_u8(x1, v86)), vreinterpretq_s8_u8(vcgeq_u8(x1, v171))));
    x1 = vaddq_u8(x1, vaddq_u8(x1, x1));
    int8x16_t u2 = vsubq_s8(v_neg1, vaddq_s8(vreinterpretq_s8_u8(vcgeq_u8(x1, v86)), vreinterpretq_s8_u8(vcgeq_u8(x1, v171))));
    x1 = vaddq_u8(x1, vaddq_u8(x1, x1));
    int8x16_t u3 = vsubq_s8(v_neg1, vaddq_s8(vreinterpretq_s8_u8(vcgeq_u8(x1, v86)), vreinterpretq_s8_u8(vcgeq_u8(x1, v171))));
    x1 = vaddq_u8(x1, vaddq_u8(x1, x1));
    int8x16_t u4 = vsubq_s8(v_neg1, vaddq_s8(vreinterpretq_s8_u8(vcgeq_u8(x1, v86)), vreinterpretq_s8_u8(vcgeq_u8(x1, v171))));

    /* u0..u4 low 8 bytes = weights 80..87, 88..95, 96..103, 104..111, 112..119.
     * u0..u3 bytes 8..9  = tail weights (120,121), (122,123), (124,125), (126,127). */
    out[5] = vcombine_s8(vget_low_s8(u0), vget_low_s8(u1));
    out[6] = vcombine_s8(vget_low_s8(u2), vget_low_s8(u3));

    /* Assemble tail 8 bytes [u0[8..9], u1[8..9], u2[8..9], u3[8..9]] purely in NEON registers */
    uint16x4_t t16 = vdup_n_u16(0);
    t16 = vset_lane_u16(vgetq_lane_u16(vreinterpretq_u16_s8(u0), 4), t16, 0);
    t16 = vset_lane_u16(vgetq_lane_u16(vreinterpretq_u16_s8(u1), 4), t16, 1);
    t16 = vset_lane_u16(vgetq_lane_u16(vreinterpretq_u16_s8(u2), 4), t16, 2);
    t16 = vset_lane_u16(vgetq_lane_u16(vreinterpretq_u16_s8(u3), 4), t16, 3);
    out[7] = vcombine_s8(vget_low_s8(u4), vreinterpret_s8_u16(t16));
}

static inline void neon_unpack_2bit_regs(const uint8_t *blk34, int8x16_t out[8]) {
    int8x16_t p0 = vreinterpretq_s8_u8(vld1q_u8(blk34 + 0));
    int8x16_t p1 = vreinterpretq_s8_u8(vld1q_u8(blk34 + 16));
    out[0] = vshrq_n_s8(vshlq_n_s8(p0, 6), 6);
    out[1] = vshrq_n_s8(vshlq_n_s8(p0, 4), 6);
    out[2] = vshrq_n_s8(vshlq_n_s8(p0, 2), 6);
    out[3] = vshrq_n_s8(p0, 6);
    out[4] = vshrq_n_s8(vshlq_n_s8(p1, 6), 6);
    out[5] = vshrq_n_s8(vshlq_n_s8(p1, 4), 6);
    out[6] = vshrq_n_s8(vshlq_n_s8(p1, 2), 6);
    out[7] = vshrq_n_s8(p1, 6);
}

/* 4-row blocked SDOT for M=1: loads q[0..127] ONCE into 8 registers, reuses across all 4 rows! */
static void dot_4rows_neon_sdot_m1(
    const uint8_t *rows[4],
    uint32_t K,
    uint32_t planes,
    const int8_t *q,
    const float *sc,
    TsInt8Grain grain,
    int is_2bit,
    float out[4]
) {
    uint32_t nb = K / 128u;
    uint32_t pbytes = is_2bit ? 34u : 28u;
    uint32_t d_off = is_2bit ? 32u : 26u;
    int per32 = (grain == TS_INT8_GRAIN_PER_32);
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint32_t b = 0; b < nb; ++b) {
        const int8_t *qb = q + (size_t)b * 128u;
        int8x16_t qv[8];
        for (int i = 0; i < 8; ++i) qv[i] = vld1q_s8(qb + i * 16);
        float sa = (grain == TS_INT8_GRAIN_PER_128) ? sc[b] : sc[0];
        size_t blk_off = (size_t)b * planes * pbytes;

        /* Non-temporal streaming prefetch 2 blocks ahead (PRFM PLDL1STRM) */
        if (b + 2u < nb) {
            size_t pf_off = (size_t)(b + 2u) * planes * pbytes;
            __builtin_prefetch(rows[0] + pf_off, 0, 0);
            __builtin_prefetch(rows[1] + pf_off, 0, 0);
            __builtin_prefetch(rows[2] + pf_off, 0, 0);
            __builtin_prefetch(rows[3] + pf_off, 0, 0);
        }

        for (uint32_t p = 0; p < planes; ++p) {
            size_t poff = blk_off + (size_t)p * pbytes;
            for (int r = 0; r < 4; ++r) {
                const uint8_t *pl = rows[r] + poff;
                uint16_t db = (uint16_t)((uint16_t)pl[d_off] | ((uint16_t)pl[d_off + 1u] << 8u));
                float d = ts_fp16_to_f32(db);
                int8x16_t wv[8];
                if (is_2bit) neon_unpack_2bit_regs(pl, wv);
                else         neon_unpack_ptq128_regs(pl, wv);

                if (!per32) {
                    int32x4_t a0 = vdotq_s32(vdupq_n_s32(0), wv[0], qv[0]);
                    int32x4_t a1 = vdotq_s32(vdupq_n_s32(0), wv[1], qv[1]);
                    a0 = vdotq_s32(a0, wv[2], qv[2]);
                    a1 = vdotq_s32(a1, wv[3], qv[3]);
                    a0 = vdotq_s32(a0, wv[4], qv[4]);
                    a1 = vdotq_s32(a1, wv[5], qv[5]);
                    a0 = vdotq_s32(a0, wv[6], qv[6]);
                    a1 = vdotq_s32(a1, wv[7], qv[7]);
                    int32_t s = vaddvq_s32(vaddq_s32(a0, a1));
                    acc[r] = acc[r] + ((float)s * (d * sa));
                } else {
                    for (uint32_t sb = 0; sb < 4u; ++sb) {
                        int32x4_t as = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wv[sb * 2u], qv[sb * 2u]),
                                                 wv[sb * 2u + 1u], qv[sb * 2u + 1u]);
                        acc[r] = acc[r] + ((float)vaddvq_s32(as) * (d * sc[b * 4u + sb]));
                    }
                }
            }
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = acc[r];
}

/* 4-row blocked SDOT for M=2: loads q0[0..127] and q1[0..127] ONCE, reuses across all 4 rows! */
static void dot_4rows_neon_sdot_m2(
    const uint8_t *rows[4],
    uint32_t K,
    uint32_t planes,
    const int8_t *q0,
    const int8_t *q1,
    const float *sc0,
    const float *sc1,
    TsInt8Grain grain,
    int is_2bit,
    float out0[4],
    float out1[4]
) {
    uint32_t nb = K / 128u;
    uint32_t pbytes = is_2bit ? 34u : 28u;
    uint32_t d_off = is_2bit ? 32u : 26u;
    int per32 = (grain == TS_INT8_GRAIN_PER_32);
    float a0_f[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float a1_f[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint32_t b = 0; b < nb; ++b) {
        const int8_t *qb0 = q0 + (size_t)b * 128u;
        const int8_t *qb1 = q1 + (size_t)b * 128u;
        int8x16_t qv0[8], qv1[8];
        for (int i = 0; i < 8; ++i) {
            qv0[i] = vld1q_s8(qb0 + i * 16);
            qv1[i] = vld1q_s8(qb1 + i * 16);
        }
        float sa0 = (grain == TS_INT8_GRAIN_PER_128) ? sc0[b] : sc0[0];
        float sa1 = (grain == TS_INT8_GRAIN_PER_128) ? sc1[b] : sc1[0];
        size_t blk_off = (size_t)b * planes * pbytes;

        if (b + 2u < nb) {
            size_t pf_off = (size_t)(b + 2u) * planes * pbytes;
            __builtin_prefetch(rows[0] + pf_off, 0, 0);
            __builtin_prefetch(rows[1] + pf_off, 0, 0);
            __builtin_prefetch(rows[2] + pf_off, 0, 0);
            __builtin_prefetch(rows[3] + pf_off, 0, 0);
        }

        for (uint32_t p = 0; p < planes; ++p) {
            size_t poff = blk_off + (size_t)p * pbytes;
            for (int r = 0; r < 4; ++r) {
                const uint8_t *pl = rows[r] + poff;
                uint16_t db = (uint16_t)((uint16_t)pl[d_off] | ((uint16_t)pl[d_off + 1u] << 8u));
                float d = ts_fp16_to_f32(db);
                int8x16_t wv[8];
                if (is_2bit) neon_unpack_2bit_regs(pl, wv);
                else         neon_unpack_ptq128_regs(pl, wv);

                if (!per32) {
                    int32x4_t s0 = vdupq_n_s32(0), s1 = vdupq_n_s32(0);
                    for (int i = 0; i < 8; ++i) {
                        s0 = vdotq_s32(s0, wv[i], qv0[i]);
                        s1 = vdotq_s32(s1, wv[i], qv1[i]);
                    }
                    a0_f[r] = a0_f[r] + ((float)vaddvq_s32(s0) * (d * sa0));
                    a1_f[r] = a1_f[r] + ((float)vaddvq_s32(s1) * (d * sa1));
                } else {
                    for (uint32_t sb = 0; sb < 4u; ++sb) {
                        int32x4_t s0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wv[sb * 2u], qv0[sb * 2u]),
                                                 wv[sb * 2u + 1u], qv0[sb * 2u + 1u]);
                        int32x4_t s1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wv[sb * 2u], qv1[sb * 2u]),
                                                 wv[sb * 2u + 1u], qv1[sb * 2u + 1u]);
                        a0_f[r] = a0_f[r] + ((float)vaddvq_s32(s0) * (d * sc0[b * 4u + sb]));
                        a1_f[r] = a1_f[r] + ((float)vaddvq_s32(s1) * (d * sc1[b * 4u + sb]));
                    }
                }
            }
        }
    }
    for (int r = 0; r < 4; ++r) { out0[r] = a0_f[r]; out1[r] = a1_f[r]; }
}

/*
 * Runtime FEAT_I8MM (SMMLA / vmmlaq_s32) 4-row x 2-token kernel (compiled with target("+i8mm")).
 * Processes 2 weight rows x 2 tokens per SMMLA instruction (256 MACs/instruction vs 16 for SDOT).
 * Only called when detect_arm64_i8mm() == 1; automatic SDOT fallback otherwise.
 */
#if defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 10)
__attribute__((target("+i8mm"), noinline))
static void dot_4rows_neon_i8mm_m2(
    const uint8_t *rows[4],
    uint32_t K,
    uint32_t planes,
    const int8_t *q0,
    const int8_t *q1,
    const float *sc0,
    const float *sc1,
    TsInt8Grain grain,
    int is_2bit,
    float out0[4],
    float out1[4]
) {
    uint32_t nb = K / 128u;
    uint32_t pbytes = is_2bit ? 34u : 28u;
    uint32_t d_off = is_2bit ? 32u : 26u;
    int per32 = (grain == TS_INT8_GRAIN_PER_32);
    float a0_f[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float a1_f[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint32_t b = 0; b < nb; ++b) {
        const int8_t *qb0 = q0 + (size_t)b * 128u;
        const int8_t *qb1 = q1 + (size_t)b * 128u;
        /* Pre-pack 16 x 2x8 rhs vectors: qr[k] = [q0[k*8..k*8+7], q1[k*8..k*8+7]] */
        int8x16_t qr[16];
        for (int k = 0; k < 16; ++k) {
            qr[k] = vcombine_s8(vld1_s8(qb0 + k * 8), vld1_s8(qb1 + k * 8));
        }
        float sa0 = (grain == TS_INT8_GRAIN_PER_128) ? sc0[b] : sc0[0];
        float sa1 = (grain == TS_INT8_GRAIN_PER_128) ? sc1[b] : sc1[0];
        size_t blk_off = (size_t)b * planes * pbytes;

        if (b + 2u < nb) {
            size_t pf_off = (size_t)(b + 2u) * planes * pbytes;
            __builtin_prefetch(rows[0] + pf_off, 0, 0);
            __builtin_prefetch(rows[1] + pf_off, 0, 0);
            __builtin_prefetch(rows[2] + pf_off, 0, 0);
            __builtin_prefetch(rows[3] + pf_off, 0, 0);
        }

        for (uint32_t p = 0; p < planes; ++p) {
            size_t poff = blk_off + (size_t)p * pbytes;
            for (int pair = 0; pair < 2; ++pair) {
                const uint8_t *plA = rows[pair * 2 + 0] + poff;
                const uint8_t *plB = rows[pair * 2 + 1] + poff;
                float dA = ts_fp16_to_f32((uint16_t)((uint16_t)plA[d_off] | ((uint16_t)plA[d_off + 1u] << 8u)));
                float dB = ts_fp16_to_f32((uint16_t)((uint16_t)plB[d_off] | ((uint16_t)plB[d_off + 1u] << 8u)));
                int8x16_t wA[8], wB[8];
                if (is_2bit) { neon_unpack_2bit_regs(plA, wA); neon_unpack_2bit_regs(plB, wB); }
                else         { neon_unpack_ptq128_regs(plA, wA); neon_unpack_ptq128_regs(plB, wB); }

                if (!per32) {
                    /* acc = [dot(A,q0), dot(A,q1), dot(B,q0), dot(B,q1)] */
                    int32x4_t acc = vdupq_n_s32(0);
                    for (int i = 0; i < 8; ++i) {
                        int8x16_t lhs_lo = vcombine_s8(vget_low_s8(wA[i]), vget_low_s8(wB[i]));
                        int8x16_t lhs_hi = vcombine_s8(vget_high_s8(wA[i]), vget_high_s8(wB[i]));
                        acc = vmmlaq_s32(acc, lhs_lo, qr[i * 2 + 0]);
                        acc = vmmlaq_s32(acc, lhs_hi, qr[i * 2 + 1]);
                    }
                    a0_f[pair * 2 + 0] = a0_f[pair * 2 + 0] + ((float)vgetq_lane_s32(acc, 0) * (dA * sa0));
                    a1_f[pair * 2 + 0] = a1_f[pair * 2 + 0] + ((float)vgetq_lane_s32(acc, 1) * (dA * sa1));
                    a0_f[pair * 2 + 1] = a0_f[pair * 2 + 1] + ((float)vgetq_lane_s32(acc, 2) * (dB * sa0));
                    a1_f[pair * 2 + 1] = a1_f[pair * 2 + 1] + ((float)vgetq_lane_s32(acc, 3) * (dB * sa1));
                } else {
                    for (uint32_t sb = 0; sb < 4u; ++sb) {
                        int32x4_t acc = vdupq_n_s32(0);
                        for (uint32_t j = 0; j < 2u; ++j) {
                            uint32_t i = sb * 2u + j;
                            int8x16_t lhs_lo = vcombine_s8(vget_low_s8(wA[i]), vget_low_s8(wB[i]));
                            int8x16_t lhs_hi = vcombine_s8(vget_high_s8(wA[i]), vget_high_s8(wB[i]));
                            acc = vmmlaq_s32(acc, lhs_lo, qr[i * 2u + 0u]);
                            acc = vmmlaq_s32(acc, lhs_hi, qr[i * 2u + 1u]);
                        }
                        float s0 = sc0[b * 4u + sb], s1 = sc1[b * 4u + sb];
                        a0_f[pair * 2 + 0] = a0_f[pair * 2 + 0] + ((float)vgetq_lane_s32(acc, 0) * (dA * s0));
                        a1_f[pair * 2 + 0] = a1_f[pair * 2 + 0] + ((float)vgetq_lane_s32(acc, 1) * (dA * s1));
                        a0_f[pair * 2 + 1] = a0_f[pair * 2 + 1] + ((float)vgetq_lane_s32(acc, 2) * (dB * s0));
                        a1_f[pair * 2 + 1] = a1_f[pair * 2 + 1] + ((float)vgetq_lane_s32(acc, 3) * (dB * s1));
                    }
                }
            }
        }
    }
    for (int r = 0; r < 4; ++r) { out0[r] = a0_f[r]; out1[r] = a1_f[r]; }
}
#define TS_HAVE_I8MM_COMPILED 1
#else
#define TS_HAVE_I8MM_COMPILED 0
#endif
#endif /* TS_HAVE_NEON && TS_HAVE_SDOT */

/* ======================== Lossless 3-Trit Sign-Magnitude (ptq3_sm) + 16-Entry vqtbl1q_s8 ======================== */

/*
 * Lossless 3-trit sign-magnitude layout (ZERO weight changes):
 *   32 weights = 10 triples (30 weights) + 1 pair (2 weights padded with 0) = 11 codes.
 *   128 weights = 4 x 11 = 44 codes.
 *   Each code is 1 byte: [sign<<7 | mag], mag in [0..13] (14 magnitudes <= 16!).
 *   16 output rows are tiled together:
 *     Per (row_tile16, b128, plane): 44 * 16 = 704 B codes + 16 * 2 = 32 B fp16 scales = 736 B (46 B/plane).
 *   Compact 5-bit wire equivalent: ceil(44*5/8) = 28 B + 2 B scale = 30 B/plane (1.07x raw ptq2_0).
 */
#define TS_PTQ3_SM_GROUPS_PER_32  11u
#define TS_PTQ3_SM_GROUPS_PER_128 44u
#define TS_PTQ3_SM_TILE16_BYTES   (TS_PTQ3_SM_GROUPS_PER_128 * 16u + 32u) /* 736 B */

static inline uint8_t encode_trit3_sm(int8_t t0, int8_t t1, int8_t t2) {
    int32_t v = (int32_t)t0 * 9 + (int32_t)t1 * 3 + (int32_t)t2; /* [-13..+13] */
    if (v >= 0) return (uint8_t)v;
    return (uint8_t)(0x80u | (uint8_t)(-v));
}

static inline void build_tbl16_3(int16_t q0, int16_t q1, int16_t q2, int8_t t_lo[16], int8_t t_hi[16]) {
    int16_t v[16];
    v[0]  = 0;
    v[1]  = q2;
    v[2]  = (int16_t)(q1 - q2);
    v[3]  = q1;
    v[4]  = (int16_t)(q1 + q2);
    v[5]  = (int16_t)(q0 - q1 - q2);
    v[6]  = (int16_t)(q0 - q1);
    v[7]  = (int16_t)(q0 - q1 + q2);
    v[8]  = (int16_t)(q0 - q2);
    v[9]  = q0;
    v[10] = (int16_t)(q0 + q2);
    v[11] = (int16_t)(q0 + q1 - q2);
    v[12] = (int16_t)(q0 + q1);
    v[13] = (int16_t)(q0 + q1 + q2);
    v[14] = 0;
    v[15] = 0;
    for (int i = 0; i < 16; ++i) {
        t_lo[i] = (int8_t)((uint16_t)v[i] & 0xffu);
        t_hi[i] = (int8_t)(((uint16_t)v[i] >> 8u) & 0xffu);
    }
}

/*
 * Precomputed activation LUTs for an entire token vector [K] (built ONCE per expert/layer instead of
 * per 16-row tile: 64x fewer builds on gate+up, 128x fewer on down).
 * Size for K=2048 (16 blocks x 44 groups x 16 bytes x 2) = 22.5 KB (fits inside 64 KB L1D!).
 */
typedef struct TsTbl16Act {
    int8_t *lo; /* [nb * 44 * 16] */
    int8_t *hi; /* [nb * 44 * 16] */
    uint32_t max_nb;
} TsTbl16Act;

static inline void ts_build_tbl16_act(const int8_t *q, uint32_t K, TsTbl16Act *out) {
    uint32_t nb = K / 128u;
    for (uint32_t b = 0; b < nb; ++b) {
        const int8_t *qb = q + (size_t)b * 128u;
        size_t blk_g = (size_t)b * TS_PTQ3_SM_GROUPS_PER_128;
        for (uint32_t sb = 0; sb < 4u; ++sb) {
            uint32_t kbase = sb * 32u;
            size_t gbase = blk_g + (size_t)sb * TS_PTQ3_SM_GROUPS_PER_32;
            for (uint32_t g = 0; g < 10u; ++g) {
                uint32_t k = kbase + g * 3u;
                build_tbl16_3(qb[k], qb[k + 1u], qb[k + 2u],
                              out->lo + (gbase + g) * 16u, out->hi + (gbase + g) * 16u);
            }
            build_tbl16_3(qb[kbase + 30u], qb[kbase + 31u], 0,
                          out->lo + (gbase + 10u) * 16u, out->hi + (gbase + 10u) * 16u);
        }
    }
}

/*
 * Evaluate 16 rows simultaneously from a ptq3_sm 16-row tile for M=1 or M=2 (0 ULP bit-exact across all 4 grains).
 * Uses hoisted precomputed activation LUTs (tbl0/tbl1) with in-register 16-entry NEON vqtbl1q_s8 on ARM64.
 */
static void dot_tile16_ptq3_sm(
    const uint8_t *tile_base,   /* points to this 16-row tile [nb][planes][736 B] */
    uint32_t valid_rows,        /* 1..16 */
    uint32_t K,
    uint32_t planes,
    uint32_t M,                 /* 1 or 2 */
    const int8_t *q0,
    const int8_t *q1,
    const TsTbl16Act *tbl0,
    const TsTbl16Act *tbl1,
    const float *sc0,
    const float *sc1,
    TsInt8Grain grain,
    float out0[16],
    float out1[16]
) {
    uint32_t nb = K / 128u;
    int per32 = (grain == TS_INT8_GRAIN_PER_32);
    for (uint32_t r = 0; r < valid_rows; ++r) {
        out0[r] = 0.0f;
        if (M == 2u) out1[r] = 0.0f;
    }

#if TS_HAVE_NEON
    const uint8x16_t v0f = vdupq_n_u8(0x0fu);
#endif

    for (uint32_t b = 0; b < nb; ++b) {
        float sa0 = (grain == TS_INT8_GRAIN_PER_128) ? sc0[b] : sc0[0];
        float sa1 = (M == 2u) ? ((grain == TS_INT8_GRAIN_PER_128) ? sc1[b] : sc1[0]) : 0.0f;

        int8_t loc0_lo[TS_PTQ3_SM_GROUPS_PER_128][16];
        int8_t loc0_hi[TS_PTQ3_SM_GROUPS_PER_128][16];
        int8_t loc1_lo[TS_PTQ3_SM_GROUPS_PER_128][16];
        int8_t loc1_hi[TS_PTQ3_SM_GROUPS_PER_128][16];
        const int8_t *b0_lo;
        const int8_t *b0_hi;
        const int8_t *b1_lo = NULL;
        const int8_t *b1_hi = NULL;

        if (tbl0 && tbl0->lo) {
            size_t boff = (size_t)b * TS_PTQ3_SM_GROUPS_PER_128 * 16u;
            b0_lo = tbl0->lo + boff;
            b0_hi = tbl0->hi + boff;
            if (M == 2u && tbl1 && tbl1->lo) {
                b1_lo = tbl1->lo + boff;
                b1_hi = tbl1->hi + boff;
            }
        } else {
            const int8_t *qb0 = q0 + (size_t)b * 128u;
            const int8_t *qb1 = (M == 2u) ? (q1 + (size_t)b * 128u) : NULL;
            for (uint32_t sb = 0; sb < 4u; ++sb) {
                uint32_t kbase = sb * 32u;
                uint32_t gbase = sb * TS_PTQ3_SM_GROUPS_PER_32;
                for (uint32_t g = 0; g < 10u; ++g) {
                    uint32_t k = kbase + g * 3u;
                    build_tbl16_3(qb0[k], qb0[k + 1u], qb0[k + 2u], loc0_lo[gbase + g], loc0_hi[gbase + g]);
                    if (M == 2u) {
                        build_tbl16_3(qb1[k], qb1[k + 1u], qb1[k + 2u], loc1_lo[gbase + g], loc1_hi[gbase + g]);
                    }
                }
                build_tbl16_3(qb0[kbase + 30u], qb0[kbase + 31u], 0, loc0_lo[gbase + 10u], loc0_hi[gbase + 10u]);
                if (M == 2u) {
                    build_tbl16_3(qb1[kbase + 30u], qb1[kbase + 31u], 0, loc1_lo[gbase + 10u], loc1_hi[gbase + 10u]);
                }
            }
            b0_lo = &loc0_lo[0][0];
            b0_hi = &loc0_hi[0][0];
            b1_lo = &loc1_lo[0][0];
            b1_hi = &loc1_hi[0][0];
        }

        for (uint32_t p = 0; p < planes; ++p) {
            const uint8_t *pl = tile_base + ((size_t)b * planes + p) * TS_PTQ3_SM_TILE16_BYTES;
            const uint8_t *sc_bytes = pl + TS_PTQ3_SM_GROUPS_PER_128 * 16u;
            float d_row[16];
            for (uint32_t r = 0; r < valid_rows; ++r) {
                uint16_t db = (uint16_t)((uint16_t)sc_bytes[r * 2u] | ((uint16_t)sc_bytes[r * 2u + 1u] << 8u));
                d_row[r] = ts_fp16_to_f32(db);
            }

            if (!per32) {
                int16_t s0_16[16], s1_16[16];
#if TS_HAVE_NEON
                int16x8_t a0_lo = vdupq_n_s16(0), a0_hi = vdupq_n_s16(0);
                int16x8_t a1_lo = vdupq_n_s16(0), a1_hi = vdupq_n_s16(0);
                for (uint32_t g = 0; g < TS_PTQ3_SM_GROUPS_PER_128; ++g) {
                    uint8x16_t raw = vld1q_u8(pl + g * 16u);
                    uint8x16_t mag = vandq_u8(raw, v0f);
                    int8x16_t sgn8 = vshrq_n_s8(vreinterpretq_s8_u8(raw), 7);
                    int16x8_t sg_lo = vmovl_s8(vget_low_s8(sgn8));
                    int16x8_t sg_hi = vmovl_s8(vget_high_s8(sgn8));
                    {
                        uint8x16_t lo8 = vreinterpretq_u8_s8(vqtbl1q_s8(vld1q_s8(b0_lo + g * 16u), mag));
                        uint8x16_t hi8 = vreinterpretq_u8_s8(vqtbl1q_s8(vld1q_s8(b0_hi + g * 16u), mag));
                        int16x8_t v0 = vreinterpretq_s16_u8(vzip1q_u8(lo8, hi8));
                        int16x8_t v1 = vreinterpretq_s16_u8(vzip2q_u8(lo8, hi8));
                        v0 = vsubq_s16(veorq_s16(v0, sg_lo), sg_lo);
                        v1 = vsubq_s16(veorq_s16(v1, sg_hi), sg_hi);
                        a0_lo = vaddq_s16(a0_lo, v0);
                        a0_hi = vaddq_s16(a0_hi, v1);
                    }
                    if (M == 2u) {
                        uint8x16_t lo8 = vreinterpretq_u8_s8(vqtbl1q_s8(vld1q_s8(b1_lo + g * 16u), mag));
                        uint8x16_t hi8 = vreinterpretq_u8_s8(vqtbl1q_s8(vld1q_s8(b1_hi + g * 16u), mag));
                        int16x8_t v0 = vreinterpretq_s16_u8(vzip1q_u8(lo8, hi8));
                        int16x8_t v1 = vreinterpretq_s16_u8(vzip2q_u8(lo8, hi8));
                        v0 = vsubq_s16(veorq_s16(v0, sg_lo), sg_lo);
                        v1 = vsubq_s16(veorq_s16(v1, sg_hi), sg_hi);
                        a1_lo = vaddq_s16(a1_lo, v0);
                        a1_hi = vaddq_s16(a1_hi, v1);
                    }
                }
                vst1q_s16(s0_16 + 0, a0_lo);
                vst1q_s16(s0_16 + 8, a0_hi);
                if (M == 2u) {
                    vst1q_s16(s1_16 + 0, a1_lo);
                    vst1q_s16(s1_16 + 8, a1_hi);
                }
#else
                memset(s0_16, 0, sizeof(s0_16));
                memset(s1_16, 0, sizeof(s1_16));
                for (uint32_t g = 0; g < TS_PTQ3_SM_GROUPS_PER_128; ++g) {
                    const uint8_t *gp = pl + g * 16u;
                    const int8_t *g0l = b0_lo + g * 16u;
                    const int8_t *g0h = b0_hi + g * 16u;
                    const int8_t *g1l = (M == 2u) ? (b1_lo + g * 16u) : NULL;
                    const int8_t *g1h = (M == 2u) ? (b1_hi + g * 16u) : NULL;
                    for (uint32_t r = 0; r < valid_rows; ++r) {
                        uint8_t c = gp[r];
                        uint8_t m = c & 0x0fu;
                        int16_t v0 = (int16_t)((uint16_t)(uint8_t)g0l[m] | ((uint16_t)(uint8_t)g0h[m] << 8u));
                        if (c & 0x80u) v0 = (int16_t)(-v0);
                        s0_16[r] = (int16_t)(s0_16[r] + v0);
                        if (M == 2u) {
                            int16_t v1 = (int16_t)((uint16_t)(uint8_t)g1l[m] | ((uint16_t)(uint8_t)g1h[m] << 8u));
                            if (c & 0x80u) v1 = (int16_t)(-v1);
                            s1_16[r] = (int16_t)(s1_16[r] + v1);
                        }
                    }
                }
#endif
                for (uint32_t r = 0; r < valid_rows; ++r) {
                    out0[r] = out0[r] + ((float)(int32_t)s0_16[r] * (d_row[r] * sa0));
                    if (M == 2u) {
                        out1[r] = out1[r] + ((float)(int32_t)s1_16[r] * (d_row[r] * sa1));
                    }
                }
            } else {
                for (uint32_t sb = 0; sb < 4u; ++sb) {
                    uint32_t gbase = sb * TS_PTQ3_SM_GROUPS_PER_32;
                    int16_t s0_16[16], s1_16[16];
#if TS_HAVE_NEON
                    int16x8_t a0_lo = vdupq_n_s16(0), a0_hi = vdupq_n_s16(0);
                    int16x8_t a1_lo = vdupq_n_s16(0), a1_hi = vdupq_n_s16(0);
                    for (uint32_t g = gbase; g < gbase + TS_PTQ3_SM_GROUPS_PER_32; ++g) {
                        uint8x16_t raw = vld1q_u8(pl + g * 16u);
                        uint8x16_t mag = vandq_u8(raw, v0f);
                        int8x16_t sgn8 = vshrq_n_s8(vreinterpretq_s8_u8(raw), 7);
                        int16x8_t sg_lo = vmovl_s8(vget_low_s8(sgn8));
                        int16x8_t sg_hi = vmovl_s8(vget_high_s8(sgn8));
                        {
                            uint8x16_t lo8 = vreinterpretq_u8_s8(vqtbl1q_s8(vld1q_s8(b0_lo + g * 16u), mag));
                            uint8x16_t hi8 = vreinterpretq_u8_s8(vqtbl1q_s8(vld1q_s8(b0_hi + g * 16u), mag));
                            int16x8_t v0 = vreinterpretq_s16_u8(vzip1q_u8(lo8, hi8));
                            int16x8_t v1 = vreinterpretq_s16_u8(vzip2q_u8(lo8, hi8));
                            v0 = vsubq_s16(veorq_s16(v0, sg_lo), sg_lo);
                            v1 = vsubq_s16(veorq_s16(v1, sg_hi), sg_hi);
                            a0_lo = vaddq_s16(a0_lo, v0);
                            a0_hi = vaddq_s16(a0_hi, v1);
                        }
                        if (M == 2u) {
                            uint8x16_t lo8 = vreinterpretq_u8_s8(vqtbl1q_s8(vld1q_s8(b1_lo + g * 16u), mag));
                            uint8x16_t hi8 = vreinterpretq_u8_s8(vqtbl1q_s8(vld1q_s8(b1_hi + g * 16u), mag));
                            int16x8_t v0 = vreinterpretq_s16_u8(vzip1q_u8(lo8, hi8));
                            int16x8_t v1 = vreinterpretq_s16_u8(vzip2q_u8(lo8, hi8));
                            v0 = vsubq_s16(veorq_s16(v0, sg_lo), sg_lo);
                            v1 = vsubq_s16(veorq_s16(v1, sg_hi), sg_hi);
                            a1_lo = vaddq_s16(a1_lo, v0);
                            a1_hi = vaddq_s16(a1_hi, v1);
                        }
                    }
                    vst1q_s16(s0_16 + 0, a0_lo);
                    vst1q_s16(s0_16 + 8, a0_hi);
                    if (M == 2u) {
                        vst1q_s16(s1_16 + 0, a1_lo);
                        vst1q_s16(s1_16 + 8, a1_hi);
                    }
#else
                    memset(s0_16, 0, sizeof(s0_16));
                    memset(s1_16, 0, sizeof(s1_16));
                    for (uint32_t g = gbase; g < gbase + TS_PTQ3_SM_GROUPS_PER_32; ++g) {
                        const uint8_t *gp = pl + g * 16u;
                        const int8_t *g0l = b0_lo + g * 16u;
                        const int8_t *g0h = b0_hi + g * 16u;
                        const int8_t *g1l = (M == 2u) ? (b1_lo + g * 16u) : NULL;
                        const int8_t *g1h = (M == 2u) ? (b1_hi + g * 16u) : NULL;
                        for (uint32_t r = 0; r < valid_rows; ++r) {
                            uint8_t c = gp[r];
                            uint8_t m = c & 0x0fu;
                            int16_t v0 = (int16_t)((uint16_t)(uint8_t)g0l[m] | ((uint16_t)(uint8_t)g0h[m] << 8u));
                            if (c & 0x80u) v0 = (int16_t)(-v0);
                            s0_16[r] = (int16_t)(s0_16[r] + v0);
                            if (M == 2u) {
                                int16_t v1 = (int16_t)((uint16_t)(uint8_t)g1l[m] | ((uint16_t)(uint8_t)g1h[m] << 8u));
                                if (c & 0x80u) v1 = (int16_t)(-v1);
                                s1_16[r] = (int16_t)(s1_16[r] + v1);
                            }
                        }
                    }
#endif
                    float sb0 = sc0[b * 4u + sb];
                    float sb1 = (M == 2u) ? sc1[b * 4u + sb] : 0.0f;
                    for (uint32_t r = 0; r < valid_rows; ++r) {
                        out0[r] = out0[r] + ((float)(int32_t)s0_16[r] * (d_row[r] * sb0));
                        if (M == 2u) {
                            out1[r] = out1[r] + ((float)(int32_t)s1_16[r] * (d_row[r] * sb1));
                        }
                    }
                }
            }
        }
    }
}

#endif /* TF_TS_CPU_INT8_OPT_H */
