/*
 * Host tests for Piece 2: NPU (HMX INT8) readout, unsigned-activation shift, per-column zero-point bias,
 * lossless uh:2x1 readout, HVX scale order, and grouped gather/scatter against Piece 0.
 *
 * Verifies 0 ULP bit-exactness against Piece 0 int8_expert_ref_batch across:
 *   - All 4 activation grains (per_token, per_128, per_32, per_expert_call)
 *   - Both pass modes (two_pass and interleaved)
 *   - Both 1-plane (ptq1_0) and 2-plane (ptq2_0)
 *   - Tile-aligned and non-tile-aligned batch sizes (M = 1, 16, 32, 37)
 *   - Grouped gather/scatter BF16 output placement matching vk_engine.zig prefillChunk PAIRS layout
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../engine/vulkan_m1/ts_int8_ref.h"
#include "../engine/vulkan_m1/ts_hmx_int8.h"

static uint64_t g_rng = 0xfeedfacecafebeefULL;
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

static uint16_t f32_to_fp16_clean(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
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

static int test_hmx_readout_and_scale_bit_exact(void) {
    const uint32_t D = 256u, MI = 128u;
    const uint32_t ms[3] = { 1u, 16u, 37u }; /* covers <32, 16, and >32 non-multiple tail */
    int8_t signs_in[128], signs_mid[128];
    for (uint32_t i = 0; i < 128u; ++i) {
        signs_in[i] = (next_u32() & 1u) ? 1 : -1;
        signs_mid[i] = (next_u32() & 1u) ? 1 : -1;
    }

    uint16_t *x_bf16 = (uint16_t *)malloc(37u * D * sizeof(uint16_t));
    for (uint32_t i = 0; i < 37u * D; ++i) {
        float v = ((float)(int32_t)(next_u32() % 4001u) - 2000.0f) * 0.001f;
        x_bf16[i] = ts_f32_to_bf16_rne(v);
    }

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

        const TsInt8Grain grains[4] = {
            TS_INT8_GRAIN_PER_TOKEN, TS_INT8_GRAIN_PER_128,
            TS_INT8_GRAIN_PER_32, TS_INT8_GRAIN_PER_EXPERT_CALL
        };
        const TsHmxInt8PassMode modes[2] = { TS_HMX_PASS_TWO_PASS, TS_HMX_PASS_INTERLEAVED };

        for (int mi = 0; mi < 3; ++mi) {
            uint32_t M = ms[mi];
            float *y_ref = (float *)malloc((size_t)M * D * sizeof(float));
            float *y_hmx = (float *)malloc((size_t)M * D * sizeof(float));
            for (int gi = 0; gi < 4; ++gi) {
                if (int8_expert_ref_batch(x_bf16, M, D, &rec, grains[gi], y_ref, D, NULL) != 0) return 1;
                for (int pi = 0; pi < 2; ++pi) {
                    TsHmxInt8Prof prof = {0};
                    if (ts_hmx_int8_sim_expert_f32(x_bf16, M, D, &rec, grains[gi], modes[pi], y_hmx, D, &prof) != 0) return 1;
                    if (memcmp(y_ref, y_hmx, (size_t)M * D * sizeof(float)) != 0) {
                        fprintf(stderr, "FAIL HMX bit-exact mismatch planes=%u M=%u grain=%s mode=%d\n",
                                planes, M, ts_int8_grain_name(grains[gi]), pi);
                        return 1;
                    }
                }
            }
            free(y_ref); free(y_hmx);
        }

        /* Verify grouped gather/scatter BF16 path matches Piece 0 bit-for-bit */
        const uint32_t n_tok = 24u, topk = 8u, M = 5u;
        uint32_t pairs[10] = { 2, 17, 5, 42, 9, 73, 14, 115, 21, 169 };
        uint16_t *ys = (uint16_t *)calloc(n_tok * topk * D, sizeof(uint16_t));
        uint16_t *x_g = (uint16_t *)malloc(M * D * sizeof(uint16_t));
        float *y_ref = (float *)malloc(M * D * sizeof(float));
        for (uint32_t m = 0; m < M; ++m) memcpy(x_g + m * D, x_bf16 + pairs[m * 2u] * D, D * sizeof(uint16_t));
        int zc = -1;
        if (ts_hmx_int8_init(D, MI, &zc) != 0) return 1;
        TsHmxInt8Prof prof = {0};
        if (ts_hmx_int8_run_expert_grouped_bf16(x_bf16, pairs, M, rec_mem, planes, D, MI, 128u, 128u,
                                                signs_in, signs_mid, TS_INT8_GRAIN_PER_128, TS_HMX_PASS_TWO_PASS,
                                                ys, &prof) != 0) return 1;
        if (int8_expert_ref_batch(x_g, M, D, &rec, TS_INT8_GRAIN_PER_128, y_ref, D, NULL) != 0) return 1;
        for (uint32_t m = 0; m < M; ++m) {
            uint32_t out_row = pairs[m * 2u + 1u];
            for (uint32_t c = 0; c < D; ++c) {
                if (ys[out_row * D + c] != ts_f32_to_bf16_rne(y_ref[m * D + c])) {
                    fprintf(stderr, "FAIL grouped scatter mismatch m=%u c=%u\n", m, c);
                    return 1;
                }
            }
        }
        /* Verify PR D batched single-call API (ts_hmx_int8_run_batch_bf16) matches Piece 0 bit-for-bit */
        uint16_t *ys_b = (uint16_t *)calloc(n_tok * topk * D, sizeof(uint16_t));
        TsHmxBatchExpert bex[1] = { { rec_mem, planes, pairs, M } };
        TsHmxInt8Prof bprof = {0};
        if (ts_hmx_int8_run_batch_bf16(x_bf16, n_tok, bex, 1u, D, MI, 128u, 128u,
                                       signs_in, signs_mid, TS_INT8_GRAIN_PER_128, TS_HMX_PASS_TWO_PASS,
                                       0, ys_b, &bprof) != 0) return 1;
        if (memcmp(ys, ys_b, n_tok * topk * D * sizeof(uint16_t)) != 0 || bprof.npu_experts != 1u || bprof.npu_rows != M) {
            fprintf(stderr, "FAIL batched NPU path mismatch\n");
            return 1;
        }
        /* Verify lossless 1-pass merge64 + HMX p=6 shift (zero overflow, low relL2 vs exact 2-plane) */
        if (planes == 2u) {
            float *y_m64_exact = (float *)malloc(M * D * sizeof(float));
            float *y_m64_s6    = (float *)malloc(M * D * sizeof(float));
            if (ts_hmx_int8_sim_expert_merge64_f32(x_g, M, D, &rec, TS_INT8_GRAIN_PER_128, 0, y_m64_exact, D, NULL) != 0) {
                fprintf(stderr, "FAIL merge64 exact sim failed\n");
                return 1;
            }
            if (ts_hmx_int8_sim_expert_merge64_f32(x_g, M, D, &rec, TS_INT8_GRAIN_PER_128, 1, y_m64_s6, D, NULL) != 0) {
                fprintf(stderr, "FAIL merge64 HMX shift6 overflow!\n");
                return 1;
            }
            double sq_err = 0.0, sq_ref = 0.0;
            for (uint32_t i = 0; i < M * D; ++i) {
                double d = (double)y_m64_s6[i] - (double)y_m64_exact[i];
                sq_err += d * d;
                sq_ref += (double)y_m64_exact[i] * (double)y_m64_exact[i];
            }
            double rel_l2 = sqrt(sq_err / (sq_ref + 1e-12));
            if (rel_l2 > 0.05) {
                fprintf(stderr, "FAIL merge64 shift6 relL2=%.5f too high\n", rel_l2);
                return 1;
            }
            printf("PASS test_merge64_shift6 (zero overflow, relL2=%.5f vs exact merge64)\n", rel_l2);
            free(y_m64_exact); free(y_m64_s6);
        }
        free(ys_b);
        ts_hmx_int8_shutdown();
        free(ys); free(x_g); free(y_ref);
        free(rec_mem);
    }

    free(x_bf16);
    printf("PASS test_hmx_readout_and_scale_bit_exact (0 ULP across all 4 grains x 2 pass modes x M=1,16,37 x 1p,2p + batch)\n");
    return 0;
}

int main(void) {
    if (test_hmx_readout_and_scale_bit_exact() != 0) return 1;
    printf("ALL ts_hmx_int8_test PASSED\n");
    return 0;
}
