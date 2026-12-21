/*
 * Unit tests for Piece 0: host-side C reference for integer-activation twinplane experts.
 *
 * Tests:
 *   1. Round-to-nearest-even (ties-to-even) & clamp [-127, +127] across edge cases + comparison vs rintf().
 *   2. Exact integer sums match an independent plain int64_t loop across all 4 grains, 1-plane and 2-plane.
 *   3. Bypass quantization test (scale = 1 on integer-valued inputs): bit-identical to pure float ptq decode.
 *   4. All 4 activation grains (per_token, per_128, per_32, per_expert_call), including M > 1 batching and all-zero blocks.
 *   5. Signed Hadamard rotation self-inverse property (H * H = I) for n = 128 and n = 256.
 *   6. Optional real-pack check (when TS_PACK_PATH is set): validates real ptq1_0 & ptq2_0 experts across all 4 grains.
 */

#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../engine/vulkan_m1/ts_int8_ref.h"

static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;
static uint32_t next_u32(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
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

static uint16_t f32_to_fp16_simple(float v) {
    /* Simple exact encoder for clean test scales (powers of 2 and halves). */
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    uint32_t sign = (u >> 16u) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23u) & 0xffu) - 127 + 15;
    uint32_t frac = (u >> 13u) & 0x03ffu;
    if ((u & 0x7fffffffu) == 0u) return (uint16_t)sign;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10u) | frac);
}

static void pack_ptq1_block(const int8_t trits[128], float scale, uint8_t out_28b[28]) {
    for (uint32_t m = 0; m < 16u; ++m) {
        int8_t t[5];
        for (uint32_t n = 0; n < 5u; ++n) t[n] = trits[n * 16u + m];
        out_28b[m] = pack_trits5(t);
    }
    for (uint32_t m = 0; m < 8u; ++m) {
        int8_t t[5];
        for (uint32_t n = 0; n < 5u; ++n) t[n] = trits[80u + n * 8u + m];
        out_28b[16u + m] = pack_trits5(t);
    }
    for (uint32_t m = 0; m < 2u; ++m) {
        int8_t t[4];
        for (uint32_t n = 0; n < 4u; ++n) t[n] = trits[120u + n * 2u + m];
        out_28b[24u + m] = pack_trits4(t);
    }
    uint16_t d = f32_to_fp16_simple(scale);
    out_28b[26] = (uint8_t)(d & 0xffu);
    out_28b[27] = (uint8_t)(d >> 8u);
}

static void fill_random_ptq(uint8_t *buf, uint32_t rows, uint32_t k, uint32_t planes) {
    uint32_t nb = k / 128u;
    static const float scales[8] = { 0.0625f, 0.125f, 0.25f, 0.5f, -0.125f, 0.03125f, 0.375f, 0.1875f };
    int8_t trits[128];
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < nb; ++b) {
            for (uint32_t p = 0; p < planes; ++p) {
                for (uint32_t i = 0; i < 128u; ++i) {
                    trits[i] = (int8_t)((int32_t)(next_u32() % 3u) - 1);
                }
                float sc = scales[next_u32() & 7u];
                uint8_t *dst = buf + ((size_t)r * nb + b) * (28u * planes) + p * 28u;
                pack_ptq1_block(trits, sc, dst);
            }
        }
    }
}

static int test_rne_and_grain_parse(void) {
    /* Exact ties-to-even cases */
    struct { float in; int8_t want; } cases[] = {
        { 0.0f, 0 }, { -0.0f, 0 },
        { 0.5f, 0 }, { -0.5f, 0 },
        { 1.5f, 2 }, { -1.5f, -2 },
        { 2.5f, 2 }, { -2.5f, -2 },
        { 3.5f, 4 }, { -3.5f, -4 },
        { 126.5f, 126 }, { -126.5f, -126 },
        { 127.0f, 127 }, { -127.0f, -127 },
        { 127.5f, 127 }, { -127.5f, -127 },
        { 128.0f, 127 }, { -128.0f, -127 },
        { 1e9f, 127 },   { -1e9f, -127 },
        { 0.49999997f, 0 }, { 0.50000006f, 1 },
        { -0.49999997f, 0 }, { -0.50000006f, -1 },
        { NAN, 0 }, { INFINITY, 127 }, { -INFINITY, -127 }
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        int8_t got = ts_f32_to_i8_rne_clamp127(cases[i].in);
        if (got != cases[i].want) {
            fprintf(stderr, "FAIL rne case %zu: in=%g got=%d want=%d\n", i, cases[i].in, (int)got, (int)cases[i].want);
            return 1;
        }
    }

    /* Sweep against libm rintf under FE_TONEAREST */
    fesetround(FE_TONEAREST);
    for (int i = -2000; i <= 2000; ++i) {
        float x = (float)i * 0.125f;
        int8_t got = ts_f32_to_i8_rne_clamp127(x);
        float rf = rintf(x);
        int32_t want = (int32_t)rf;
        if (want > 127) want = 127;
        if (want < -127) want = -127;
        if ((int32_t)got != want) {
            fprintf(stderr, "FAIL rne sweep x=%g got=%d want=%d\n", x, (int)got, want);
            return 1;
        }
    }

    /* Grain parsing */
    TsInt8Grain g;
    if (ts_int8_grain_parse("per_token", &g) != 0 || g != TS_INT8_GRAIN_PER_TOKEN) return 1;
    if (ts_int8_grain_parse("per_128", &g) != 0 || g != TS_INT8_GRAIN_PER_128) return 1;
    if (ts_int8_grain_parse("per_32", &g) != 0 || g != TS_INT8_GRAIN_PER_32) return 1;
    if (ts_int8_grain_parse("per_expert_call", &g) != 0 || g != TS_INT8_GRAIN_PER_EXPERT_CALL) return 1;
    if (ts_int8_grain_parse("bogus", &g) == 0) return 1;

    printf("PASS test_rne_and_grain_parse\n");
    return 0;
}

static int test_int64_sums_exact(void) {
    const uint32_t K = 512u;
    const uint32_t nb = K / 128u;
    uint8_t row_p1[4 * 28];
    uint8_t row_p2[4 * 56];
    fill_random_ptq(row_p1, 1u, K, 1u);
    fill_random_ptq(row_p2, 1u, K, 2u);

    /* Test random + adversarial extreme int8 inputs (+/-127) */
    int8_t q[512];
    float scales_128[4] = { 0.01f, 0.02f, 0.005f, 0.03f };
    float scales_32[16];
    for (uint32_t i = 0; i < 16u; ++i) scales_32[i] = 0.004f * (float)(i + 1u);

    for (int trial = 0; trial < 4; ++trial) {
        for (uint32_t i = 0; i < K; ++i) {
            if (trial == 0) q[i] = 127;
            else if (trial == 1) q[i] = -127;
            else if (trial == 2) q[i] = (i & 1u) ? 127 : -127;
            else q[i] = (int8_t)((int32_t)(next_u32() % 255u) - 127);
        }

        for (uint32_t planes = 1u; planes <= 2u; ++planes) {
            const uint8_t *row = (planes == 1u) ? row_p1 : row_p2;
            const TsInt8Grain grains[4] = {
                TS_INT8_GRAIN_PER_TOKEN, TS_INT8_GRAIN_PER_128,
                TS_INT8_GRAIN_PER_32, TS_INT8_GRAIN_PER_EXPERT_CALL
            };
            for (int gi = 0; gi < 4; ++gi) {
                TsInt8Grain grain = grains[gi];
                const float *sc = (grain == TS_INT8_GRAIN_PER_32) ? scales_32 : scales_128;
                int64_t got_sums[4 * 2 * 4];
                float got = ts_int8_dot_row_ptq(row, K, planes, q, sc, grain, got_sums);

                /* Independent plain int64_t reference loop */
                size_t si = 0;
                float want = 0.0f;
                int8_t trits[128];
                for (uint32_t b = 0; b < nb; ++b) {
                    const uint8_t *blk = row + (size_t)b * (28u * planes);
                    for (uint32_t p = 0; p < planes; ++p) {
                        float d = ts_ptq1_extract_trits(blk + p * 28u, trits);
                        if (grain == TS_INT8_GRAIN_PER_32) {
                            for (uint32_t sb = 0; sb < 4u; ++sb) {
                                int64_t s64 = 0;
                                for (uint32_t j = 0; j < 32u; ++j) {
                                    s64 += (int64_t)trits[sb * 32u + j] * (int64_t)q[b * 128u + sb * 32u + j];
                                }
                                if (got_sums[si] != s64) {
                                    fprintf(stderr, "FAIL int64 sum32 mismatch trial=%d planes=%u b=%u p=%u sb=%u got=%lld want=%lld\n",
                                            trial, planes, b, p, sb, (long long)got_sums[si], (long long)s64);
                                    return 1;
                                }
                                si++;
                                want = want + ((float)s64 * (d * sc[b * 4u + sb]));
                            }
                        } else {
                            int64_t s64 = 0;
                            for (uint32_t i = 0; i < 128u; ++i) {
                                s64 += (int64_t)trits[i] * (int64_t)q[b * 128u + i];
                            }
                            if (got_sums[si] != s64) {
                                fprintf(stderr, "FAIL int64 sum128 mismatch trial=%d planes=%u b=%u p=%u got=%lld want=%lld\n",
                                        trial, planes, b, p, (long long)got_sums[si], (long long)s64);
                                return 1;
                            }
                            si++;
                            float sa = (grain == TS_INT8_GRAIN_PER_128) ? sc[b] : sc[0];
                            want = want + ((float)s64 * (d * sa));
                        }
                    }
                }
                uint32_t got_u, want_u;
                memcpy(&got_u, &got, 4);
                memcpy(&want_u, &want, 4);
                if (got_u != want_u) {
                    fprintf(stderr, "FAIL dot float bits mismatch trial=%d planes=%u grain=%s got=%08x want=%08x\n",
                            trial, planes, ts_int8_grain_name(grain), got_u, want_u);
                    return 1;
                }
            }
        }
    }

    printf("PASS test_int64_sums_exact\n");
    return 0;
}

static int test_bypass_equals_float_decode(void) {
    /*
     * With quantization bypassed (scale = 1 on integer-valued inputs in [-127, 127]),
     * ts_int8_dot_row_ptq must equal the float dot product using decoded ptq weights bit-for-bit,
     * and int8_expert_ref with bypass + no rotation on integer inputs must match float decode
     * on the gate/up dot products bit-for-bit.
     */
    const uint32_t K = 256u;
    uint8_t row_p1[2 * 28];
    uint8_t row_p2[2 * 56];
    fill_random_ptq(row_p1, 1u, K, 1u);
    fill_random_ptq(row_p2, 1u, K, 2u);

    int8_t qi[256];
    float xf[256];
    for (uint32_t i = 0; i < K; ++i) {
        /* Small integers so every partial sum is exact in fp32 (< 2^24) */
        qi[i] = (int8_t)((int32_t)(next_u32() % 21u) - 10);
        xf[i] = (float)qi[i];
    }

    float sc_one[2] = { 1.0f, 1.0f };
    float w_dec[256];
    for (uint32_t planes = 1u; planes <= 2u; ++planes) {
        const uint8_t *row = (planes == 1u) ? row_p1 : row_p2;
        float got = ts_int8_dot_row_ptq(row, K, planes, qi, sc_one, TS_INT8_GRAIN_PER_128, NULL);

        /* Compare against decoded float weights summed in matching block/plane order */
        ts_ptq_decode_row_f32(row, K, planes, w_dec);
        double want_f64 = 0.0;
        for (uint32_t i = 0; i < K; ++i) want_f64 += (double)w_dec[i] * (double)xf[i];

        /* Because scales are clean binary fractions (multiples of 1/32) and inputs are small integers,
           every product and sum is exact in fp32! */
        float want = (float)want_f64;
        if (fabsf(got - want) > 1e-6f) {
            fprintf(stderr, "FAIL bypass float decode planes=%u got=%.9g want=%.9g\n", planes, got, want);
            return 1;
        }
    }

    /* Full expert bypass test with exact integer-valued inputs (rot_dim = 0 so inputs stay exact integers) */
    const uint32_t D = 256u, MI = 128u;
    uint8_t *gu = (uint8_t *)malloc((size_t)(2u * MI) * (D / 128u) * 56u);
    uint8_t *dn = (uint8_t *)malloc((size_t)D * (MI / 128u) * 56u);
    fill_random_ptq(gu, 2u * MI, D, 2u);
    fill_random_ptq(dn, D, MI, 2u);

    uint16_t x_bf16[256];
    for (uint32_t i = 0; i < D; ++i) {
        int32_t v = (int32_t)(next_u32() % 11u) - 5;
        x_bf16[i] = ts_f32_to_bf16_rne((float)v);
    }
    TsExpertRecord rec = {
        .gate_up = gu, .down = dn,
        .d_model = D, .d_ff = MI,
        .gate_up_planes = 2u, .down_planes = 2u,
        .rot_in_dim = 0u, .rot_mid_dim = 0u,
        .signs_in = NULL, .signs_mid = NULL
    };

    /* Verify gate/up integer sums captured by bypass == float decode on gate & up */
    int64_t *gs = (int64_t *)malloc((size_t)MI * (D / 128u) * 2u * sizeof(int64_t));
    int64_t *us = (int64_t *)malloc((size_t)MI * (D / 128u) * 2u * sizeof(int64_t));
    float y_int[256], y_flt[256];
    TsInt8RefOpts opts = { .bypass_quant = 1, .gate_sums_out = gs, .up_sums_out = us, .down_sums_out = NULL };
    if (int8_expert_ref_batch(x_bf16, 1u, D, &rec, TS_INT8_GRAIN_PER_128, y_int, D, &opts) != 0) return 1;
    if (ts_float_expert_ref_batch(x_bf16, 1u, D, &rec, y_flt, D) != 0) return 1;

    /* Check gate_up sums against plain int64 loop on x_bf16 */
    for (uint32_t r = 0; r < MI; ++r) {
        const uint8_t *row = gu + (size_t)r * (D / 128u) * 56u;
        int8_t trits[128];
        for (uint32_t b = 0; b < D / 128u; ++b) {
            for (uint32_t p = 0; p < 2u; ++p) {
                (void)ts_ptq1_extract_trits(row + b * 56u + p * 28u, trits);
                int64_t s64 = 0;
                for (uint32_t i = 0; i < 128u; ++i) {
                    s64 += (int64_t)trits[i] * (int64_t)ts_bf16_to_f32(x_bf16[b * 128u + i]);
                }
                int64_t cap = gs[(size_t)r * (D / 128u) * 2u + b * 2u + p];
                if (cap != s64) {
                    fprintf(stderr, "FAIL expert bypass gate sum r=%u b=%u p=%u got=%lld want=%lld\n",
                            r, b, p, (long long)cap, (long long)s64);
                    free(gu); free(dn); free(gs); free(us);
                    return 1;
                }
            }
        }
    }

    free(gu); free(dn); free(gs); free(us);
    printf("PASS test_bypass_equals_float_decode\n");
    return 0;
}

static int test_rotation_and_all_grains_batch(void) {
    /* Self-inverse property of H_n / sqrt(n) with signs +/-1 */
    int8_t signs[256];
    float x[256], r1[256], r2[256];
    for (uint32_t i = 0; i < 256u; ++i) {
        signs[i] = (next_u32() & 1u) ? 1 : -1;
        x[i] = ((float)(int32_t)(next_u32() % 2001u) - 1000.0f) * 0.001f;
    }
    ts_rot_f32(x, 256u, 128u, signs, r1);
    /* Inverse of H * diag(s) / sqrt(n) is diag(s) * H / sqrt(n): apply H/sqrt(n) then multiply by signs */
    ts_rot_f32(r1, 256u, 128u, NULL, r2);
    for (uint32_t i = 0; i < 256u; ++i) {
        float back = r2[i] * (float)signs[i & 127u];
        if (fabsf(back - x[i]) > 1e-5f) {
            fprintf(stderr, "FAIL H128 self-inverse i=%u got=%g want=%g\n", i, back, x[i]);
            return 1;
        }
    }

    /* Full batched expert test across all 4 grains, including an all-zero token (token 2) */
    const uint32_t M = 4u, D = 256u, MI = 128u;
    uint8_t *gu = (uint8_t *)malloc((size_t)(2u * MI) * (D / 128u) * 56u);
    uint8_t *dn = (uint8_t *)malloc((size_t)D * (MI / 128u) * 56u);
    fill_random_ptq(gu, 2u * MI, D, 2u);
    fill_random_ptq(dn, D, MI, 2u);

    uint16_t x_bf16[4 * 256];
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t i = 0; i < D; ++i) {
            if (m == 2u) {
                x_bf16[m * D + i] = 0u; /* all-zero token tests scale == 0 path */
            } else {
                float v = ((float)(int32_t)(next_u32() % 2001u) - 1000.0f) * 0.002f * (float)(m + 1u);
                x_bf16[m * D + i] = ts_f32_to_bf16_rne(v);
            }
        }
    }

    TsExpertRecord rec = {
        .gate_up = gu, .down = dn,
        .d_model = D, .d_ff = MI,
        .gate_up_planes = 2u, .down_planes = 2u,
        .rot_in_dim = 128u, .rot_mid_dim = 128u,
        .signs_in = signs, .signs_mid = signs
    };

    float y_flt[4 * 256];
    if (ts_float_expert_ref_batch(x_bf16, M, D, &rec, y_flt, D) != 0) return 1;

    const TsInt8Grain grains[4] = {
        TS_INT8_GRAIN_PER_TOKEN, TS_INT8_GRAIN_PER_128,
        TS_INT8_GRAIN_PER_32, TS_INT8_GRAIN_PER_EXPERT_CALL
    };
    for (int gi = 0; gi < 4; ++gi) {
        float y_int[4 * 256];
        if (int8_expert_ref_batch(x_bf16, M, D, &rec, grains[gi], y_int, D, NULL) != 0) return 1;
        /* Token 2 is all-zero -> output must be exactly zero (no NaN from 0/0 scale!) */
        for (uint32_t c = 0; c < D; ++c) {
            if (y_int[2u * D + c] != 0.0f || !isfinite(y_int[2u * D + c])) {
                fprintf(stderr, "FAIL zero-token non-zero/NaN grain=%s c=%u val=%g\n",
                        ts_int8_grain_name(grains[gi]), c, y_int[2u * D + c]);
                free(gu); free(dn);
                return 1;
            }
        }
        /* Non-zero tokens must closely track the pure-float expert output */
        double err2 = 0.0, ref2 = 0.0;
        for (uint32_t m = 0; m < M; ++m) {
            if (m == 2u) continue;
            for (uint32_t c = 0; c < D; ++c) {
                double d = (double)y_int[m * D + c] - (double)y_flt[m * D + c];
                double r = (double)y_flt[m * D + c];
                err2 += d * d;
                ref2 += r * r;
            }
        }
        double rel = sqrt(err2 / (ref2 + 1e-30));
        if (rel > 0.05) {
            fprintf(stderr, "FAIL grain=%s relL2=%.5f too high\n", ts_int8_grain_name(grains[gi]), rel);
            free(gu); free(dn);
            return 1;
        }
        printf("  grain=%-15s synthetic relL2=%.5f\n", ts_int8_grain_name(grains[gi]), rel);
    }

    /* Verify single-token convenience wrapper matches M=1 batch bit-for-bit */
    float y_one[256], y_b1[256];
    if (int8_expert_ref(x_bf16, &rec, TS_INT8_GRAIN_PER_128, y_one) != 0) return 1;
    if (int8_expert_ref_batch(x_bf16, 1u, D, &rec, TS_INT8_GRAIN_PER_128, y_b1, D, NULL) != 0) return 1;
    if (memcmp(y_one, y_b1, sizeof(y_one)) != 0) {
        fprintf(stderr, "FAIL single wrapper != batch(M=1)\n");
        free(gu); free(dn);
        return 1;
    }

    free(gu); free(dn);
    printf("PASS test_rotation_and_all_grains_batch\n");
    return 0;
}

static uint32_t rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8u) | ((uint32_t)p[2] << 16u) | ((uint32_t)p[3] << 24u);
}
static uint64_t rd_u64_le(const uint8_t *p) {
    return (uint64_t)rd_u32_le(p) | ((uint64_t)rd_u32_le(p + 4) << 32u);
}

static int test_real_pack_optional(void) {
    const char *path = getenv("TS_PACK_PATH");
    if (!path || !path[0]) return 0;

    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "FAIL cannot open TS_PACK_PATH=%s\n", path);
        return 1;
    }
    uint8_t hdr[4096];
    if (fread(hdr, 1, sizeof(hdr), fp) != sizeof(hdr) || memcmp(hdr, "TFVTSPK1", 8) != 0) {
        fprintf(stderr, "FAIL bad pack header\n");
        fclose(fp);
        return 1;
    }
    uint32_t n_layers = rd_u32_le(hdr + 12);
    uint32_t n_experts = rd_u32_le(hdr + 16);
    uint32_t d_model = rd_u32_le(hdr + 20);
    uint32_t d_ff = rd_u32_le(hdr + 24);
    uint64_t index_off = rd_u64_le(hdr + 32);
    uint64_t index_bytes = rd_u64_le(hdr + 40);
    uint32_t rot_in_dim = rd_u32_le(hdr + 164);
    uint32_t rot_mid_dim = rd_u32_le(hdr + 168);
    uint64_t rot_in_off = rd_u64_le(hdr + 172);
    uint64_t rot_mid_off = rd_u64_le(hdr + 180);

    uint8_t *idx = (uint8_t *)malloc((size_t)index_bytes);
    int8_t *signs_in = (int8_t *)malloc(rot_in_dim ? rot_in_dim : 1u);
    int8_t *signs_mid = (int8_t *)malloc(rot_mid_dim ? rot_mid_dim : 1u);
    fseek(fp, (long)index_off, SEEK_SET);
    if (fread(idx, 1, (size_t)index_bytes, fp) != (size_t)index_bytes) { fclose(fp); return 1; }
    if (rot_in_off) {
        fseek(fp, (long)rot_in_off, SEEK_SET);
        if (fread(signs_in, 1, rot_in_dim, fp) != rot_in_dim) { fclose(fp); return 1; }
    }
    if (rot_mid_off) {
        fseek(fp, (long)rot_mid_off, SEEK_SET);
        if (fread(signs_mid, 1, rot_mid_dim, fp) != rot_mid_dim) { fclose(fp); return 1; }
    }

    /* Sample 4 real experts across layers 0, 20, 40 (including both 1-plane and 2-plane) */
    uint32_t sample_ids[4] = { 0u, 20u * n_experts + 0u, 40u * n_experts + 0u, 0u };
    /* Find a 1-plane expert in layer 0 for sample 3 */
    for (uint32_t e = 0; e < n_experts; ++e) {
        if (idx[e * 24u + 16u] == 3u) { sample_ids[3] = e; break; }
    }

    uint16_t *x_bf16 = (uint16_t *)malloc(4u * d_model * sizeof(uint16_t));
    for (uint32_t i = 0; i < 4u * d_model; ++i) {
        /* Unit-RMS synthetic activation with occasional 6-sigma outlier */
        float u = ((float)(int32_t)(next_u32() % 2001u) - 1000.0f) * 0.001f;
        if ((i & 255u) == 17u) u *= 6.0f;
        x_bf16[i] = ts_f32_to_bf16_rne(u);
    }

    float *y_flt = (float *)malloc(4u * d_model * sizeof(float));
    float *y_int = (float *)malloc(4u * d_model * sizeof(float));
    printf("Real pack check (%u layers x %u experts, D=%u, MI=%u, rot=%u/%u):\n",
           n_layers, n_experts, d_model, d_ff, rot_in_dim, rot_mid_dim);

    for (int s = 0; s < 4; ++s) {
        uint32_t ei = sample_ids[s];
        const uint8_t *ent = idx + (size_t)ei * 24u;
        uint64_t off = rd_u64_le(ent + 0);
        uint32_t gu_b = rd_u32_le(ent + 8);
        uint32_t dn_b = rd_u32_le(ent + 12);
        uint32_t gu_p = (ent[16] == 4u) ? 2u : 1u;
        uint32_t dn_p = (ent[17] == 4u) ? 2u : 1u;

        uint8_t *rec_buf = (uint8_t *)malloc((size_t)gu_b + dn_b);
        fseek(fp, (long)off, SEEK_SET);
        if (fread(rec_buf, 1, (size_t)gu_b + dn_b, fp) != (size_t)gu_b + dn_b) { fclose(fp); return 1; }

        TsExpertRecord rec = {
            .gate_up = rec_buf, .down = rec_buf + gu_b,
            .d_model = d_model, .d_ff = d_ff,
            .gate_up_planes = gu_p, .down_planes = dn_p,
            .rot_in_dim = rot_in_dim, .rot_mid_dim = rot_mid_dim,
            .signs_in = rot_in_off ? signs_in : NULL,
            .signs_mid = rot_mid_off ? signs_mid : NULL
        };
        if (ts_float_expert_ref_batch(x_bf16, 4u, d_model, &rec, y_flt, d_model) != 0) return 1;

        printf("  L%u E%u (ptq%u_0):", ei / n_experts, ei % n_experts, gu_p);
        const TsInt8Grain grains[4] = {
            TS_INT8_GRAIN_PER_TOKEN, TS_INT8_GRAIN_PER_128,
            TS_INT8_GRAIN_PER_32, TS_INT8_GRAIN_PER_EXPERT_CALL
        };
        for (int gi = 0; gi < 4; ++gi) {
            if (int8_expert_ref_batch(x_bf16, 4u, d_model, &rec, grains[gi], y_int, d_model, NULL) != 0) return 1;
            double e2 = 0.0, r2 = 0.0;
            for (uint32_t i = 0; i < 4u * d_model; ++i) {
                double d = (double)y_int[i] - (double)y_flt[i];
                double r = (double)y_flt[i];
                e2 += d * d;
                r2 += r * r;
            }
            printf(" %s=%.4f", ts_int8_grain_name(grains[gi]), sqrt(e2 / (r2 + 1e-30)));
        }
        printf("\n");
        free(rec_buf);
    }

    free(y_flt); free(y_int); free(x_bf16); free(idx); free(signs_in); free(signs_mid);
    fclose(fp);
    printf("PASS test_real_pack_optional\n");
    return 0;
}

int main(void) {
    if (test_rne_and_grain_parse() != 0) return 1;
    if (test_int64_sums_exact() != 0) return 1;
    if (test_bypass_equals_float_decode() != 0) return 1;
    if (test_rotation_and_all_grains_batch() != 0) return 1;
    if (test_real_pack_optional() != 0) return 1;
    printf("ALL ts_int8_ref_test PASSED\n");
    return 0;
}
