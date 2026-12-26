/*
 * Host-side C reference implementation for integer-activation twinplane routed experts.
 * Strictly disables FP contraction so float order matches across x86_64, arm64, and Hexagon.
 */

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#else
#pragma STDC FP_CONTRACT OFF
#endif

#include "ts_int8_ref.h"
#include "hmx/dsp_exact_math.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline uint32_t f32_to_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static inline float bits_to_f32(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

int ts_int8_grain_parse(const char *s, TsInt8Grain *out) {
    if (!s || !out) return -1;
    if (strcmp(s, "0") == 0 || strcmp(s, "per_token") == 0 || strcmp(s, "token") == 0) {
        *out = TS_INT8_GRAIN_PER_TOKEN;
        return 0;
    }
    if (strcmp(s, "1") == 0 || strcmp(s, "per_128") == 0 || strcmp(s, "128") == 0) {
        *out = TS_INT8_GRAIN_PER_128;
        return 0;
    }
    if (strcmp(s, "2") == 0 || strcmp(s, "per_32") == 0 || strcmp(s, "32") == 0) {
        *out = TS_INT8_GRAIN_PER_32;
        return 0;
    }
    if (strcmp(s, "3") == 0 || strcmp(s, "per_expert_call") == 0 || strcmp(s, "per_call") == 0 || strcmp(s, "call") == 0) {
        *out = TS_INT8_GRAIN_PER_EXPERT_CALL;
        return 0;
    }
    return -1;
}

const char *ts_int8_grain_name(TsInt8Grain g) {
    switch (g) {
        case TS_INT8_GRAIN_PER_TOKEN: return "per_token";
        case TS_INT8_GRAIN_PER_128: return "per_128";
        case TS_INT8_GRAIN_PER_32: return "per_32";
        case TS_INT8_GRAIN_PER_EXPERT_CALL: return "per_expert_call";
        default: return "unknown";
    }
}

float ts_bf16_to_f32(uint16_t bits) {
    return bits_to_f32((uint32_t)bits << 16u);
}

uint16_t ts_f32_to_bf16_rne(float x) {
    uint32_t bits = f32_to_bits(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return (uint16_t)((bits >> 16u) | 0x40u);
    }
    return (uint16_t)((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}

float ts_fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16u;
    uint32_t exp = (h >> 10u) & 0x1fu;
    uint32_t frac = h & 0x03ffu;
    uint32_t f;
    if (exp == 0u) {
        if (frac == 0u) {
            f = sign;
        } else {
            /* Subnormal fp16 -> normalized fp32 */
            uint32_t e = 127u - 14u;
            while ((frac & 0x0400u) == 0u) {
                frac <<= 1u;
                e -= 1u;
            }
            frac &= 0x03ffu;
            f = sign | (e << 23u) | (frac << 13u);
        }
    } else if (exp == 31u) {
        f = sign | 0x7f800000u | (frac << 13u);
    } else {
        f = sign | ((exp + (127u - 15u)) << 23u) | (frac << 13u);
    }
    return bits_to_f32(f);
}

/*
 * Pure bit-exact IEEE-754 round-to-nearest-even (ties to even) with symmetric clamp [-127, +127].
 * Completely independent of the CPU's dynamic floating-point rounding mode.
 */
int8_t ts_f32_to_i8_rne_clamp127(float x) {
    uint32_t u = f32_to_bits(x);
    uint32_t sign = u >> 31u;
    uint32_t abs_u = u & 0x7fffffffu;
    /* NaN -> 0 */
    if (abs_u > 0x7f800000u) return 0;
    /* |x| >= 127.0f (0x42fe0000): clamp to +/-127 */
    if (abs_u >= 0x42fe0000u) return sign ? (int8_t)-127 : (int8_t)127;
    /* |x| < 0.5f (0x3f000000): rounds to 0; |x| == 0.5f also ties to even -> 0 */
    if (abs_u <= 0x3f000000u) return 0;

    int32_t exp = (int32_t)((abs_u >> 23u) & 0xffu) - 127;
    uint32_t sig = (abs_u & 0x007fffffu) | 0x00800000u; /* 24-bit significand, 1.xxxx * 2^exp */

    uint32_t mag;
    if (exp < 0) {
        /* 0.5f < |x| < 1.0f: strictly above 0.5, rounds to 1 */
        mag = 1u;
    } else {
        /* 0 <= exp <= 6 (since |x| < 127.0f < 2^7) */
        uint32_t shift = (uint32_t)(23 - exp); /* 17..23 */
        uint32_t int_part = sig >> shift;
        uint32_t frac = sig & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1u);
        if (frac > half || (frac == half && (int_part & 1u) != 0u)) {
            int_part += 1u;
        }
        mag = int_part;
    }
    if (mag > 127u) mag = 127u;
    return sign ? (int8_t)(-(int32_t)mag) : (int8_t)mag;
}

float ts_silu_f32(float x) {
    /* Deterministic zero-libcall IEEE-754 exact SiLU (matches DSP hmx_prefill_dsp.c at 0 ULP). */
    return tf_dsp_silu_f32_exact(x);
}

float ts_ptq1_extract_trits(const uint8_t *blk, int8_t trits_out[128]) {
    static const uint8_t pow3[5] = { 1u, 3u, 9u, 27u, 81u };
    /* Part 0: 16 bytes x 5 digits -> weights 0..79 */
    for (uint32_t n = 0; n < 5u; ++n) {
        uint8_t p3 = pow3[n];
        for (uint32_t m = 0; m < 16u; ++m) {
            uint8_t shifted = (uint8_t)(blk[m] * p3);
            int32_t xi = (int32_t)(((uint32_t)shifted * 3u) >> 8u);
            trits_out[n * 16u + m] = (int8_t)(xi - 1);
        }
    }
    /* Part 1: 8 bytes x 5 digits -> weights 80..119 */
    for (uint32_t n = 0; n < 5u; ++n) {
        uint8_t p3 = pow3[n];
        for (uint32_t m = 0; m < 8u; ++m) {
            uint8_t shifted = (uint8_t)(blk[16u + m] * p3);
            int32_t xi = (int32_t)(((uint32_t)shifted * 3u) >> 8u);
            trits_out[80u + n * 8u + m] = (int8_t)(xi - 1);
        }
    }
    /* Part 2: 2 bytes x 4 digits -> weights 120..127 */
    for (uint32_t n = 0; n < 4u; ++n) {
        uint8_t p3 = pow3[n];
        for (uint32_t m = 0; m < 2u; ++m) {
            uint8_t shifted = (uint8_t)(blk[24u + m] * p3);
            int32_t xi = (int32_t)(((uint32_t)shifted * 3u) >> 8u);
            trits_out[120u + n * 2u + m] = (int8_t)(xi - 1);
        }
    }
    uint16_t d_bits = (uint16_t)((uint16_t)blk[26] | ((uint16_t)blk[27] << 8u));
    return ts_fp16_to_f32(d_bits);
}

void ts_ptq_decode_row_f32(const uint8_t *row_bytes, uint32_t k, uint32_t planes, float *out_f32) {
    uint32_t nb = k / 128u;
    uint32_t blk_bytes = 28u * planes;
    int8_t trits[128];
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *p0 = row_bytes + (size_t)b * blk_bytes;
        float d0 = ts_ptq1_extract_trits(p0, trits);
        float *dst = out_f32 + (size_t)b * 128u;
        for (uint32_t i = 0; i < 128u; ++i) {
            dst[i] = (float)trits[i] * d0;
        }
        if (planes == 2u) {
            float d1 = ts_ptq1_extract_trits(p0 + 28u, trits);
            for (uint32_t i = 0; i < 128u; ++i) {
                dst[i] = dst[i] + ((float)trits[i] * d1);
            }
        }
    }
}

static void fwht_inplace_f32(float *v, uint32_t n) {
    for (uint32_t h = 1u; h < n; h <<= 1u) {
        uint32_t step = h << 1u;
        for (uint32_t base = 0; base < n; base += step) {
            for (uint32_t i = 0; i < h; ++i) {
                float a = v[base + i];
                float b = v[base + i + h];
                v[base + i] = a + b;
                v[base + i + h] = a - b;
            }
        }
    }
}

void ts_rot_bf16_to_f32(
    const uint16_t *in_bf16,
    uint32_t len,
    uint32_t rot_dim,
    const int8_t *signs,
    float *out_f32
) {
    if (rot_dim == 0u) {
        for (uint32_t i = 0; i < len; ++i) out_f32[i] = ts_bf16_to_f32(in_bf16[i]);
        return;
    }
    float inv_sqrt_n = 1.0f / sqrtf((float)rot_dim);
    for (uint32_t blk = 0; blk < len; blk += rot_dim) {
        for (uint32_t i = 0; i < rot_dim; ++i) {
            float v = ts_bf16_to_f32(in_bf16[blk + i]);
            float s = signs ? (float)signs[i] : 1.0f;
            out_f32[blk + i] = v * s;
        }
        fwht_inplace_f32(out_f32 + blk, rot_dim);
        for (uint32_t i = 0; i < rot_dim; ++i) {
            out_f32[blk + i] = out_f32[blk + i] * inv_sqrt_n;
        }
    }
}

void ts_rot_f32(
    const float *in_f32,
    uint32_t len,
    uint32_t rot_dim,
    const int8_t *signs,
    float *out_f32
) {
    if (rot_dim == 0u) {
        if (out_f32 != in_f32) memcpy(out_f32, in_f32, (size_t)len * sizeof(float));
        return;
    }
    float inv_sqrt_n = 1.0f / sqrtf((float)rot_dim);
    for (uint32_t blk = 0; blk < len; blk += rot_dim) {
        for (uint32_t i = 0; i < rot_dim; ++i) {
            float s = signs ? (float)signs[i] : 1.0f;
            out_f32[blk + i] = in_f32[blk + i] * s;
        }
        fwht_inplace_f32(out_f32 + blk, rot_dim);
        for (uint32_t i = 0; i < rot_dim; ++i) {
            out_f32[blk + i] = out_f32[blk + i] * inv_sqrt_n;
        }
    }
}

uint32_t ts_int8_scale_count(uint32_t M, uint32_t K, TsInt8Grain grain) {
    switch (grain) {
        case TS_INT8_GRAIN_PER_TOKEN: return M;
        case TS_INT8_GRAIN_PER_128: return M * (K / 128u);
        case TS_INT8_GRAIN_PER_32: return M * (K / 32u);
        case TS_INT8_GRAIN_PER_EXPERT_CALL: return 1u;
        default: return 0u;
    }
}

static float quantize_slice(const float *src, uint32_t n, int8_t *dst) {
    float absmax = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        float a = fabsf(src[i]);
        if (a > absmax) absmax = a;
    }
    if (absmax == 0.0f || !isfinite(absmax)) {
        memset(dst, 0, n);
        return 0.0f;
    }
    float scale = absmax / 127.0f;
    float inv_scale = 127.0f / absmax;
    for (uint32_t i = 0; i < n; ++i) {
        dst[i] = ts_f32_to_i8_rne_clamp127(src[i] * inv_scale);
    }
    return scale;
}

void ts_int8_quantize_batch(
    const float *x_f32,
    uint32_t M,
    uint32_t K,
    TsInt8Grain grain,
    int8_t *q_out,
    float *scales_out
) {
    switch (grain) {
        case TS_INT8_GRAIN_PER_TOKEN:
            for (uint32_t m = 0; m < M; ++m) {
                scales_out[m] = quantize_slice(x_f32 + (size_t)m * K, K, q_out + (size_t)m * K);
            }
            break;
        case TS_INT8_GRAIN_PER_128: {
            uint32_t ng = K / 128u;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t g = 0; g < ng; ++g) {
                    size_t off = (size_t)m * K + (size_t)g * 128u;
                    scales_out[(size_t)m * ng + g] = quantize_slice(x_f32 + off, 128u, q_out + off);
                }
            }
            break;
        }
        case TS_INT8_GRAIN_PER_32: {
            uint32_t ng = K / 32u;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t g = 0; g < ng; ++g) {
                    size_t off = (size_t)m * K + (size_t)g * 32u;
                    scales_out[(size_t)m * ng + g] = quantize_slice(x_f32 + off, 32u, q_out + off);
                }
            }
            break;
        }
        case TS_INT8_GRAIN_PER_EXPERT_CALL:
            scales_out[0] = quantize_slice(x_f32, M * K, q_out);
            break;
    }
}

float ts_int8_dot_row_ptq(
    const uint8_t *row_bytes,
    uint32_t K,
    uint32_t planes,
    const int8_t *q_row,
    const float *tok_scales,
    TsInt8Grain grain,
    int64_t *sums_out
) {
    uint32_t nb = K / 128u;
    uint32_t blk_bytes = 28u * planes;
    int8_t trits[128];
    float acc = 0.0f;
    size_t sum_idx = 0;

    if (grain == TS_INT8_GRAIN_PER_32) {
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t *blk = row_bytes + (size_t)b * blk_bytes;
            const int8_t *qb = q_row + (size_t)b * 128u;
            for (uint32_t p = 0; p < planes; ++p) {
                float d = ts_ptq1_extract_trits(blk + (size_t)p * 28u, trits);
                for (uint32_t sb = 0; sb < 4u; ++sb) {
                    int32_t sum32 = 0;
                    uint32_t base = sb * 32u;
                    for (uint32_t j = 0; j < 32u; ++j) {
                        sum32 += (int32_t)trits[base + j] * (int32_t)qb[base + j];
                    }
                    if (sums_out) sums_out[sum_idx++] = (int64_t)sum32;
                    float sc = d * tok_scales[b * 4u + sb];
                    float term = (float)sum32 * sc;
                    acc = acc + term;
                }
            }
        }
        return acc;
    }

    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = row_bytes + (size_t)b * blk_bytes;
        const int8_t *qb = q_row + (size_t)b * 128u;
        float s_act = (grain == TS_INT8_GRAIN_PER_128) ? tok_scales[b] : tok_scales[0];
        for (uint32_t p = 0; p < planes; ++p) {
            float d = ts_ptq1_extract_trits(blk + (size_t)p * 28u, trits);
            int32_t sum128 = 0;
            for (uint32_t i = 0; i < 128u; ++i) {
                sum128 += (int32_t)trits[i] * (int32_t)qb[i];
            }
            if (sums_out) sums_out[sum_idx++] = (int64_t)sum128;
            float sc = d * s_act;
            float term = (float)sum128 * sc;
            acc = acc + term;
        }
    }
    return acc;
}

static int validate_record(const TsExpertRecord *r) {
    if (!r || !r->gate_up || !r->down) return -1;
    if (r->d_model == 0u || (r->d_model % 128u) != 0u) return -1;
    if (r->d_ff == 0u || (r->d_ff % 128u) != 0u) return -1;
    if (r->gate_up_planes != 1u && r->gate_up_planes != 2u) return -1;
    if (r->down_planes != 1u && r->down_planes != 2u) return -1;
    if (r->rot_in_dim != 0u) {
        if ((r->rot_in_dim & (r->rot_in_dim - 1u)) != 0u || (r->d_model % r->rot_in_dim) != 0u) return -1;
    }
    if (r->rot_mid_dim != 0u) {
        if ((r->rot_mid_dim & (r->rot_mid_dim - 1u)) != 0u || (r->d_ff % r->rot_mid_dim) != 0u) return -1;
    }
    return 0;
}

static const float *tok_scale_ptr(const float *scales, uint32_t m, uint32_t K, TsInt8Grain grain) {
    switch (grain) {
        case TS_INT8_GRAIN_PER_TOKEN: return scales + m;
        case TS_INT8_GRAIN_PER_128: return scales + (size_t)m * (K / 128u);
        case TS_INT8_GRAIN_PER_32: return scales + (size_t)m * (K / 32u);
        case TS_INT8_GRAIN_PER_EXPERT_CALL: return scales;
    }
    return scales;
}

int int8_expert_ref_batch(
    const uint16_t *x_bf16,
    uint32_t M,
    uint32_t x_stride,
    const TsExpertRecord *record,
    TsInt8Grain grain,
    float *y_f32,
    uint32_t y_stride,
    const TsInt8RefOpts *opts
) {
    if (!x_bf16 || !y_f32 || M == 0u) return -1;
    if (validate_record(record) != 0) return -1;
    uint32_t D = record->d_model;
    uint32_t MI = record->d_ff;
    if (x_stride < D || y_stride < D) return -1;
    if ((int)grain < 0 || (int)grain > (int)TS_INT8_GRAIN_PER_EXPERT_CALL) return -1;

    int bypass = (opts && opts->bypass_quant) ? 1 : 0;

    uint32_t n_sc_in = ts_int8_scale_count(M, D, grain);
    uint32_t n_sc_mid = ts_int8_scale_count(M, MI, grain);

    float *xr = (float *)malloc((size_t)M * D * sizeof(float));
    int8_t *xq = (int8_t *)malloc((size_t)M * D * sizeof(int8_t));
    float *xsc = (float *)malloc((size_t)n_sc_in * sizeof(float));
    float *h = (float *)malloc((size_t)M * MI * sizeof(float));
    float *hr = (float *)malloc((size_t)M * MI * sizeof(float));
    int8_t *hq = (int8_t *)malloc((size_t)M * MI * sizeof(int8_t));
    float *hsc = (float *)malloc((size_t)n_sc_mid * sizeof(float));

    if (!xr || !xq || !xsc || !h || !hr || !hq || !hsc) {
        free(xr); free(xq); free(xsc); free(h); free(hr); free(hq); free(hsc);
        return -2;
    }

    /* 1. Input rotation: x_bf16 -> xr_f32 */
    for (uint32_t m = 0; m < M; ++m) {
        ts_rot_bf16_to_f32(
            x_bf16 + (size_t)m * x_stride,
            D,
            record->rot_in_dim,
            record->signs_in,
            xr + (size_t)m * D
        );
    }

    /* 2. Quantize xr -> xq, xsc (or bypass with scale = 1.0f on integer-valued inputs) */
    if (bypass) {
        for (size_t i = 0; i < (size_t)M * D; ++i) {
            xq[i] = ts_f32_to_i8_rne_clamp127(xr[i]);
        }
        for (uint32_t i = 0; i < n_sc_in; ++i) xsc[i] = 1.0f;
    } else {
        ts_int8_quantize_batch(xr, M, D, grain, xq, xsc);
    }

    /* 3. Gate / Up + SiLU*mul */
    size_t gu_row_bytes = (size_t)(D / 128u) * 28u * record->gate_up_planes;
    const uint8_t *gate_base = record->gate_up;
    const uint8_t *up_base = record->gate_up + (size_t)MI * gu_row_bytes;
    size_t gu_sums_per_row = (size_t)(D / 128u) * record->gate_up_planes * (grain == TS_INT8_GRAIN_PER_32 ? 4u : 1u);

    for (uint32_t m = 0; m < M; ++m) {
        const int8_t *qm = xq + (size_t)m * D;
        const float *scm = tok_scale_ptr(xsc, m, D, grain);
        float *hm = h + (size_t)m * MI;
        for (uint32_t r = 0; r < MI; ++r) {
            int64_t *gs = (opts && opts->gate_sums_out)
                ? (opts->gate_sums_out + ((size_t)m * MI + r) * gu_sums_per_row) : NULL;
            int64_t *us = (opts && opts->up_sums_out)
                ? (opts->up_sums_out + ((size_t)m * MI + r) * gu_sums_per_row) : NULL;
            float g = ts_int8_dot_row_ptq(gate_base + (size_t)r * gu_row_bytes, D, record->gate_up_planes, qm, scm, grain, gs);
            float u = ts_int8_dot_row_ptq(up_base + (size_t)r * gu_row_bytes, D, record->gate_up_planes, qm, scm, grain, us);
            hm[r] = ts_silu_f32(g) * u;
        }
    }

    /* 4. Mid rotation: h -> hr */
    for (uint32_t m = 0; m < M; ++m) {
        ts_rot_f32(
            h + (size_t)m * MI,
            MI,
            record->rot_mid_dim,
            record->signs_mid,
            hr + (size_t)m * MI
        );
    }

    /* 5. Second quantization: hr -> hq, hsc */
    if (bypass) {
        for (size_t i = 0; i < (size_t)M * MI; ++i) {
            hq[i] = ts_f32_to_i8_rne_clamp127(hr[i]);
        }
        for (uint32_t i = 0; i < n_sc_mid; ++i) hsc[i] = 1.0f;
    } else {
        ts_int8_quantize_batch(hr, M, MI, grain, hq, hsc);
    }

    /* 6. Down projection -> y_f32 */
    size_t dn_row_bytes = (size_t)(MI / 128u) * 28u * record->down_planes;
    size_t dn_sums_per_row = (size_t)(MI / 128u) * record->down_planes * (grain == TS_INT8_GRAIN_PER_32 ? 4u : 1u);

    for (uint32_t m = 0; m < M; ++m) {
        const int8_t *qm = hq + (size_t)m * MI;
        const float *scm = tok_scale_ptr(hsc, m, MI, grain);
        float *ym = y_f32 + (size_t)m * y_stride;
        for (uint32_t c = 0; c < D; ++c) {
            int64_t *ds = (opts && opts->down_sums_out)
                ? (opts->down_sums_out + ((size_t)m * D + c) * dn_sums_per_row) : NULL;
            ym[c] = ts_int8_dot_row_ptq(record->down + (size_t)c * dn_row_bytes, MI, record->down_planes, qm, scm, grain, ds);
        }
    }

    free(xr); free(xq); free(xsc); free(h); free(hr); free(hq); free(hsc);
    return 0;
}

int int8_expert_ref(
    const uint16_t *x_bf16,
    const TsExpertRecord *record,
    TsInt8Grain grain,
    float *y_f32
) {
    if (!record) return -1;
    return int8_expert_ref_batch(x_bf16, 1u, record->d_model, record, grain, y_f32, record->d_model, NULL);
}

static float float_dot_row_ptq(const uint8_t *row_bytes, uint32_t K, uint32_t planes, const float *x_f32) {
    uint32_t nb = K / 128u;
    uint32_t blk_bytes = 28u * planes;
    int8_t trits[128];
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t *blk = row_bytes + (size_t)b * blk_bytes;
        const float *xb = x_f32 + (size_t)b * 128u;
        for (uint32_t p = 0; p < planes; ++p) {
            float d = ts_ptq1_extract_trits(blk + (size_t)p * 28u, trits);
            float s = 0.0f;
            for (uint32_t i = 0; i < 128u; ++i) {
                s = s + ((float)trits[i] * xb[i]);
            }
            acc = acc + (s * d);
        }
    }
    return acc;
}

int ts_float_expert_ref_batch(
    const uint16_t *x_bf16,
    uint32_t M,
    uint32_t x_stride,
    const TsExpertRecord *record,
    float *y_f32,
    uint32_t y_stride
) {
    if (!x_bf16 || !y_f32 || M == 0u) return -1;
    if (validate_record(record) != 0) return -1;
    uint32_t D = record->d_model;
    uint32_t MI = record->d_ff;
    if (x_stride < D || y_stride < D) return -1;

    float *xr = (float *)malloc((size_t)M * D * sizeof(float));
    float *h = (float *)malloc((size_t)M * MI * sizeof(float));
    float *hr = (float *)malloc((size_t)M * MI * sizeof(float));
    if (!xr || !h || !hr) {
        free(xr); free(h); free(hr);
        return -2;
    }

    for (uint32_t m = 0; m < M; ++m) {
        ts_rot_bf16_to_f32(x_bf16 + (size_t)m * x_stride, D, record->rot_in_dim, record->signs_in, xr + (size_t)m * D);
    }

    size_t gu_row_bytes = (size_t)(D / 128u) * 28u * record->gate_up_planes;
    const uint8_t *gate_base = record->gate_up;
    const uint8_t *up_base = record->gate_up + (size_t)MI * gu_row_bytes;
    for (uint32_t m = 0; m < M; ++m) {
        const float *xrm = xr + (size_t)m * D;
        float *hm = h + (size_t)m * MI;
        for (uint32_t r = 0; r < MI; ++r) {
            float g = float_dot_row_ptq(gate_base + (size_t)r * gu_row_bytes, D, record->gate_up_planes, xrm);
            float u = float_dot_row_ptq(up_base + (size_t)r * gu_row_bytes, D, record->gate_up_planes, xrm);
            hm[r] = ts_silu_f32(g) * u;
        }
    }

    for (uint32_t m = 0; m < M; ++m) {
        ts_rot_f32(h + (size_t)m * MI, MI, record->rot_mid_dim, record->signs_mid, hr + (size_t)m * MI);
    }

    size_t dn_row_bytes = (size_t)(MI / 128u) * 28u * record->down_planes;
    for (uint32_t m = 0; m < M; ++m) {
        const float *hrm = hr + (size_t)m * MI;
        float *ym = y_f32 + (size_t)m * y_stride;
        for (uint32_t c = 0; c < D; ++c) {
            ym[c] = float_dot_row_ptq(record->down + (size_t)c * dn_row_bytes, MI, record->down_planes, hrm);
        }
    }

    free(xr); free(h); free(hr);
    return 0;
}
