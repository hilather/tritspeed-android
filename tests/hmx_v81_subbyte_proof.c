/*
 * Off-phone host bit-exactness proofs for Hexagon v81 HMX sub-byte weight types on ternary trits:
 *   Proof 1: weight.n:2x (4-bit signed nibble two's-complement: -1=0xF, 0=0x0, +1=0x1)
 *   Proof 2a: weight.sc  (2-bit signed crumb two's-complement:  -1=0b11, 0=0b00, +1=0b01)
 *   Proof 2b: weight.c   (2-bit unsigned crumb shifted {0,1,2} = t+1, exact sum recovery)
 *
 * Verifies 0 ULP bit-exact equality (memcmp == 0) against Piece 0 int8_expert_ref_batch
 * across all 4 activation grains, M in {1, 16, 37}, and both ptq1_0 and ptq2_0.
 */

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#else
#pragma STDC FP_CONTRACT OFF
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../engine/vulkan_m1/ts_int8_ref.h"
#include "../engine/vulkan_m1/hmx/hmx_v81_subbyte_proof.h"

static uint64_t g_rng = 0xfeedfacecafebeefULL;
static uint32_t next_u32(void) {
    uint64_t x = g_rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    g_rng = x;
    return (uint32_t)((x * 2685821657736338717ULL) >> 32);
}

static uint8_t pack_trits5(const int8_t t[5]) {
    uint32_t q = 0;
    for (int i = 0; i < 5; ++i) q = q * 3u + (uint32_t)(t[i] + 1);
    return (uint8_t)((q * 256u + 242u) / 243u);
}

static uint8_t pack_trits4(const int8_t t[4]) {
    uint32_t q = 0;
    for (int i = 0; i < 4; ++i) q = q * 3u + (uint32_t)(t[i] + 1);
    q *= 3u;
    return (uint8_t)((q * 256u + 242u) / 243u);
}

static uint16_t f32_to_fp16_clean(float v) {
    uint32_t u; memcpy(&u, &v, 4);
    uint32_t sign = (u >> 16u) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23u) & 0xffu) - 127 + 15;
    uint32_t frac = (u >> 13u) & 0x03ffu;
    if ((u & 0x7fffffffu) == 0u) return (uint16_t)sign;
    return (uint16_t)(sign | ((uint32_t)exp << 10u) | frac);
}

static void fill_ptq(uint8_t *buf, uint32_t rows, uint32_t K, uint32_t planes) {
    static const float scales[8] = { 0.0625f, 0.125f, 0.25f, -0.125f, 0.1875f, 0.03125f, -0.0625f, 0.375f };
    uint32_t nb = K / 128u;
    int8_t trits[128];
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < nb; ++b) {
            for (uint32_t p = 0; p < planes; ++p) {
                for (uint32_t i = 0; i < 128u; ++i) trits[i] = (int8_t)((int32_t)(next_u32() % 3u) - 1);
                uint8_t *dst = buf + ((size_t)r * nb + b) * (28u * planes) + p * 28u;
                for (uint32_t m = 0; m < 16u; ++m) {
                    int8_t t[5] = { trits[m], trits[16+m], trits[32+m], trits[48+m], trits[64+m] };
                    dst[m] = pack_trits5(t);
                }
                for (uint32_t m = 0; m < 8u; ++m) {
                    int8_t t[5] = { trits[80+m], trits[88+m], trits[96+m], trits[104+m], trits[112+m] };
                    dst[16u + m] = pack_trits5(t);
                }
                for (uint32_t m = 0; m < 2u; ++m) {
                    int8_t t[4] = { trits[120+m], trits[122+m], trits[124+m], trits[126+m] };
                    dst[24u + m] = pack_trits4(t);
                }
                uint16_t d = f32_to_fp16_clean(scales[next_u32() & 7u]);
                dst[26] = (uint8_t)(d & 0xffu);
                dst[27] = (uint8_t)(d >> 8u);
            }
        }
    }
}

typedef enum SubByteMode {
    MODE_WEIGHT_N_2X = 0, /* 4-bit signed nibble [-8..7] */
    MODE_WEIGHT_SC   = 1, /* 2-bit signed crumb [-2..1] */
    MODE_WEIGHT_C    = 2  /* 2-bit unsigned crumb [0..3], w_u2 = t + 1 */
} SubByteMode;

static inline int8_t sign_ext_n4(uint8_t n4) {
    n4 &= 0x0fu;
    return (n4 & 0x08u) ? (int8_t)(n4 | 0xf0u) : (int8_t)n4;
}

static inline int8_t sign_ext_sc2(uint8_t c2) {
    c2 &= 0x03u;
    return (c2 & 0x02u) ? (int8_t)(c2 | 0xfcu) : (int8_t)c2;
}

/* Exact host model of HMX activation.ub x sub-byte weight + dual-bank hi/lo lossless 16-bit readout */
static int run_subbyte_gemm_model(
    const int8_t *q_i8,
    const float *a_sc,
    uint32_t M,
    uint32_t K,
    const uint8_t *w_ptq,
    uint32_t N,
    uint32_t planes,
    TsInt8Grain grain,
    SubByteMode mode,
    float *out_f32
) {
    uint32_t nb = K / 128u;
    size_t row_bytes = (size_t)nb * planes * 28u;
    memset(out_f32, 0, (size_t)M * N * sizeof(float));

    uint8_t *q_u8 = (uint8_t *)malloc((size_t)M * K);
    if (!q_u8) return -2;
    for (size_t i = 0; i < (size_t)M * K; ++i) q_u8[i] = (uint8_t)((uint8_t)q_i8[i] ^ 0x80u);

    int8_t trits[128];
    uint8_t packed_n4[64];  /* 128 x 4-bit = 64 B */
    uint8_t packed_2b[32];  /* 128 x 2-bit = 32 B */

    for (uint32_t n = 0; n < N; ++n) {
        const uint8_t *w_row = w_ptq + (size_t)n * row_bytes;
        for (uint32_t b = 0; b < nb; ++b) {
            for (uint32_t p = 0; p < planes; ++p) {
                const uint8_t *pl = w_row + ((size_t)b * planes + p) * 28u;
                float d = ts_ptq1_extract_trits(pl, trits);

                /* Pack trits into the exact sub-byte hardware representation */
                if (mode == MODE_WEIGHT_N_2X) {
                    for (uint32_t i = 0; i < 64u; ++i) {
                        uint8_t lo = (uint8_t)trits[2u * i + 0u] & 0x0fu;
                        uint8_t hi = (uint8_t)trits[2u * i + 1u] & 0x0fu;
                        packed_n4[i] = (uint8_t)(lo | (hi << 4u));
                    }
                } else if (mode == MODE_WEIGHT_SC) {
                    for (uint32_t i = 0; i < 32u; ++i) {
                        uint8_t c0 = (uint8_t)trits[4u * i + 0u] & 0x03u;
                        uint8_t c1 = (uint8_t)trits[4u * i + 1u] & 0x03u;
                        uint8_t c2 = (uint8_t)trits[4u * i + 2u] & 0x03u;
                        uint8_t c3 = (uint8_t)trits[4u * i + 3u] & 0x03u;
                        packed_2b[i] = (uint8_t)(c0 | (c1 << 2u) | (c2 << 4u) | (c3 << 6u));
                    }
                } else {
                    for (uint32_t i = 0; i < 32u; ++i) {
                        uint8_t c0 = (uint8_t)(trits[4u * i + 0u] + 1);
                        uint8_t c1 = (uint8_t)(trits[4u * i + 1u] + 1);
                        uint8_t c2 = (uint8_t)(trits[4u * i + 2u] + 1);
                        uint8_t c3 = (uint8_t)(trits[4u * i + 3u] + 1);
                        packed_2b[i] = (uint8_t)(c0 | (c1 << 2u) | (c2 << 4u) | (c3 << 6u));
                    }
                }

                uint32_t n_sub = (grain == TS_INT8_GRAIN_PER_32) ? 4u : 1u;
                uint32_t sub_len = (grain == TS_INT8_GRAIN_PER_32) ? 32u : 128u;
                for (uint32_t sb = 0; sb < n_sub; ++sb) {
                    uint32_t k0 = sb * sub_len;
                    int32_t tsum = 0;
                    for (uint32_t k = 0; k < sub_len; ++k) tsum += (int32_t)trits[k0 + k];

                    for (uint32_t m = 0; m < M; ++m) {
                        const uint8_t *qu = q_u8 + (size_t)m * K + (size_t)b * 128u + k0;
                        int32_t acc_hw = 0;
                        int32_t q_u8_sum = 0;
                        for (uint32_t k = 0; k < sub_len; ++k) {
                            uint32_t ki = k0 + k;
                            int32_t w_dec = 0;
                            if (mode == MODE_WEIGHT_N_2X) {
                                uint8_t nib = (ki & 1u) ? (packed_n4[ki >> 1u] >> 4u) : (packed_n4[ki >> 1u] & 0x0fu);
                                w_dec = sign_ext_n4(nib);
                            } else if (mode == MODE_WEIGHT_SC) {
                                uint8_t c2 = (packed_2b[ki >> 2u] >> ((ki & 3u) * 2u)) & 0x03u;
                                w_dec = sign_ext_sc2(c2);
                            } else {
                                uint8_t u2 = (packed_2b[ki >> 2u] >> ((ki & 3u) * 2u)) & 0x03u;
                                w_dec = (int32_t)u2; /* {0, 1, 2} = t + 1 */
                                q_u8_sum += (int32_t)qu[k];
                            }
                            acc_hw += (int32_t)qu[k] * w_dec;
                        }

                        int32_t exact_sum = 0;
                        if (mode == MODE_WEIGHT_C) {
                            /* Unsigned crumb recovery: sum(qu*(t+1)) - sum(qu) - 128*sum(t) == sum(qi*t) */
                            int32_t biased = acc_hw - q_u8_sum + (32768 - 128 * tsum);
                            if (biased < 0 || biased > 65535) { free(q_u8); return -3; }
                            uint8_t hi = (uint8_t)((uint32_t)biased >> 8u);
                            uint8_t lo = (uint8_t)((uint32_t)biased & 0xffu);
                            exact_sum = (int32_t)(int16_t)(((uint16_t)(hi ^ 0x80u) << 8u) | lo);
                        } else {
                            /* Signed weight.n:2x / weight.sc: dual-bank hi/lo exact 16-bit readout */
                            int32_t biased = acc_hw + (32768 - 128 * tsum);
                            if (biased < 0 || biased > 65535) { free(q_u8); return -3; }
                            uint8_t hi = (uint8_t)((uint32_t)biased >> 8u);
                            uint8_t lo = (uint8_t)((uint32_t)biased & 0xffu);
                            exact_sum = (int32_t)(int16_t)(((uint16_t)(hi ^ 0x80u) << 8u) | lo);
                        }

                        float sa = (grain == TS_INT8_GRAIN_PER_TOKEN) ? a_sc[m]
                                 : (grain == TS_INT8_GRAIN_PER_128) ? a_sc[(size_t)m * nb + b]
                                 : (grain == TS_INT8_GRAIN_PER_32) ? a_sc[((size_t)m * nb + b) * 4u + sb]
                                 : a_sc[0];
                        float term = (float)exact_sum * (d * sa);
                        out_f32[(size_t)m * N + n] = out_f32[(size_t)m * N + n] + term;
                    }
                }
            }
        }
    }
    free(q_u8);
    return 0;
}

static int run_expert_subbyte(
    const uint16_t *x_bf16, uint32_t M, const TsExpertRecord *rec,
    TsInt8Grain grain, SubByteMode mode, float *y_out
) {
    uint32_t D = rec->d_model, MI = rec->d_ff;
    float *xr = (float *)malloc((size_t)M * D * sizeof(float));
    int8_t *xq = (int8_t *)malloc((size_t)M * D);
    float *xsc = (float *)malloc((size_t)ts_int8_scale_count(M, D, grain) * sizeof(float));
    float *g = (float *)malloc((size_t)M * MI * sizeof(float));
    float *u = (float *)malloc((size_t)M * MI * sizeof(float));
    float *h = (float *)malloc((size_t)M * MI * sizeof(float));
    float *hr = (float *)malloc((size_t)M * MI * sizeof(float));
    int8_t *hq = (int8_t *)malloc((size_t)M * MI);
    float *hsc = (float *)malloc((size_t)ts_int8_scale_count(M, MI, grain) * sizeof(float));

    for (uint32_t m = 0; m < M; ++m)
        ts_rot_bf16_to_f32(x_bf16 + (size_t)m * D, D, rec->rot_in_dim, rec->signs_in, xr + (size_t)m * D);
    ts_int8_quantize_batch(xr, M, D, grain, xq, xsc);

    size_t gu_half = (size_t)MI * (D / 128u) * rec->gate_up_planes * 28u;
    int rc = run_subbyte_gemm_model(xq, xsc, M, D, rec->gate_up, MI, rec->gate_up_planes, grain, mode, g);
    if (rc == 0) rc = run_subbyte_gemm_model(xq, xsc, M, D, rec->gate_up + gu_half, MI, rec->gate_up_planes, grain, mode, u);
    if (rc == 0) {
        for (size_t i = 0; i < (size_t)M * MI; ++i) h[i] = ts_silu_f32(g[i]) * u[i];
        for (uint32_t m = 0; m < M; ++m)
            ts_rot_f32(h + (size_t)m * MI, MI, rec->rot_mid_dim, rec->signs_mid, hr + (size_t)m * MI);
        ts_int8_quantize_batch(hr, M, MI, grain, hq, hsc);
        rc = run_subbyte_gemm_model(hq, hsc, M, MI, rec->down, D, rec->down_planes, grain, mode, y_out);
    }

    free(xr); free(xq); free(xsc); free(g); free(u); free(h); free(hr); free(hq); free(hsc);
    return rc;
}

int main(void) {
    const uint32_t D = 256u, MI = 128u;
    int8_t signs_in[128], signs_mid[128];
    for (uint32_t i = 0; i < 128u; ++i) {
        signs_in[i] = (next_u32() & 1u) ? 1 : -1;
        signs_mid[i] = (next_u32() & 1u) ? 1 : -1;
    }
    const uint32_t Ms[3] = { 1u, 16u, 37u };
    uint16_t *x_bf16 = (uint16_t *)malloc(37u * D * sizeof(uint16_t));
    for (uint32_t i = 0; i < 37u * D; ++i) {
        x_bf16[i] = ts_f32_to_bf16_rne(((float)(int32_t)(next_u32() % 4001u) - 2000.0f) * 0.001f);
    }
    const TsInt8Grain grains[4] = {
        TS_INT8_GRAIN_PER_TOKEN, TS_INT8_GRAIN_PER_128,
        TS_INT8_GRAIN_PER_32, TS_INT8_GRAIN_PER_EXPERT_CALL
    };
    const char *mnames[3] = { "weight.n:2x (int4)", "weight.sc (signed 2-bit)", "weight.c (unsigned 2-bit)" };

    for (uint32_t planes = 1u; planes <= 2u; ++planes) {
        size_t gu_b = (size_t)(2u * MI) * (D / 128u) * 28u * planes;
        size_t dn_b = (size_t)D * (MI / 128u) * 28u * planes;
        uint8_t *rec_mem = (uint8_t *)malloc(gu_b + dn_b);
        fill_ptq(rec_mem, 2u * MI, D, planes);
        fill_ptq(rec_mem + gu_b, D, MI, planes);
        TsExpertRecord rec = {
            .gate_up = rec_mem, .down = rec_mem + gu_b,
            .d_model = D, .d_ff = MI,
            .gate_up_planes = planes, .down_planes = planes,
            .rot_in_dim = 128u, .rot_mid_dim = 128u,
            .signs_in = signs_in, .signs_mid = signs_mid
        };

        for (int mi = 0; mi < 3; ++mi) {
            uint32_t M = Ms[mi];
            float *y_ref = (float *)malloc((size_t)M * D * sizeof(float));
            float *y_sub = (float *)malloc((size_t)M * D * sizeof(float));
            for (int gi = 0; gi < 4; ++gi) {
                if (int8_expert_ref_batch(x_bf16, M, D, &rec, grains[gi], y_ref, D, NULL) != 0) return 1;
                for (int mode = 0; mode < 3; ++mode) {
                    if (run_expert_subbyte(x_bf16, M, &rec, grains[gi], (SubByteMode)mode, y_sub) != 0) return 1;
                    if (memcmp(y_ref, y_sub, (size_t)M * D * sizeof(float)) != 0) {
                        fprintf(stderr, "FAIL subbyte proof mode=%s planes=%u M=%u grain=%s\n",
                                mnames[mode], planes, M, ts_int8_grain_name(grains[gi]));
                        return 1;
                    }
                }
            }
            free(y_ref); free(y_sub);
        }
        free(rec_mem);
    }

    free(x_bf16);
    printf("PASS hmx_v81_subbyte_proof (0 ULP bit-exact vs Piece 0: weight.n:2x, weight.sc, weight.c across 4 grains x M=1,16,37 x 1p,2p)\n");
    return 0;
}
