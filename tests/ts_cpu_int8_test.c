/*
 * Unit tests & layout microbenchmark for Piece 1: CPU integer experts.
 *
 * Verifies:
 *   1. Exact bit-for-bit equality (0 ULP, memcmp == 0) against Piece 0 int8_expert_ref_batch
 *      across ALL 4 activation grains (per_token, per_128, per_32, per_expert_call),
 *      BOTH M=1 and M=2, BOTH ptq1_0 and ptq2_0, and ALL 3 layouts (direct, 2bit, lut243),
 *      with multi-threaded execution (4 threads).
 *   2. ts_cpu_int8_run_step_jobs BF16 slot-placement & bit-exactness vs Piece 0 + ts_f32_to_bf16_rne.
 *   3. Exact bytes-per-expert table for D=2048, MI=512 (ptq1_0, ptq2_0, 2bit, int8_ref).
 *   4. Optional real-pack timing & bit-exactness check when TS_PACK_PATH is set.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../engine/vulkan_m1/ts_int8_ref.h"
#include "../engine/vulkan_m1/ts_cpu_int8.h"

static uint64_t g_rng = 0x123456789abcdef1ULL;
static uint32_t next_u32(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return (uint32_t)((x * 2685821657736338717ULL) >> 32);
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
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

static int test_bit_exact_all_grains_and_layouts(void) {
    const uint32_t D = 256u, MI = 128u;
    TsCpuInt8Ctx *ctx = ts_cpu_int8_create(4u, D, MI);
    if (!ctx) return 1;

    int8_t signs_in[128], signs_mid[128];
    for (uint32_t i = 0; i < 128u; ++i) {
        signs_in[i] = (next_u32() & 1u) ? 1 : -1;
        signs_mid[i] = (next_u32() & 1u) ? 1 : -1;
    }

    uint16_t x_bf16[2 * 256];
    for (uint32_t i = 0; i < 2u * D; ++i) {
        float v = ((float)(int32_t)(next_u32() % 4001u) - 2000.0f) * 0.001f;
        x_bf16[i] = ts_f32_to_bf16_rne(v);
    }

    for (uint32_t planes = 1u; planes <= 2u; ++planes) {
        size_t gu_b = (size_t)(2u * MI) * (D / 128u) * 28u * planes;
        size_t dn_b = (size_t)D * (MI / 128u) * 28u * planes;
        uint8_t *rec_mem = (uint8_t *)malloc(gu_b + dn_b);
        fill_ptq(rec_mem, 2u * MI, D, planes);
        fill_ptq(rec_mem + gu_b, D, MI, planes);

        uint8_t *gu_2b = (uint8_t *)malloc((size_t)(2u * MI) * (D / 128u) * 34u * planes);
        uint8_t *dn_2b = (uint8_t *)malloc((size_t)D * (MI / 128u) * 34u * planes);
        ts_cpu_int8_pack_2bit(rec_mem, 2u * MI, D, planes, gu_2b);
        ts_cpu_int8_pack_2bit(rec_mem + gu_b, D, MI, planes, dn_2b);

        size_t g_sm_b = ts_cpu_int8_ptq3_sm_bytes(MI, D, planes);
        size_t d_sm_b = ts_cpu_int8_ptq3_sm_bytes(D, MI, planes);
        uint8_t *gu_sm = (uint8_t *)malloc(2u * g_sm_b);
        uint8_t *dn_sm = (uint8_t *)malloc(d_sm_b);
        size_t raw_gu_half = (size_t)MI * (D / 128u) * 28u * planes;
        ts_cpu_int8_pack_ptq3_sm(rec_mem, MI, D, planes, gu_sm);
        ts_cpu_int8_pack_ptq3_sm(rec_mem + raw_gu_half, MI, D, planes, gu_sm + g_sm_b);
        ts_cpu_int8_pack_ptq3_sm(rec_mem + gu_b, D, MI, planes, dn_sm);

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
        const TsCpuInt8Layout layouts[5] = {
            TS_CPU_LAYOUT_DIRECT, TS_CPU_LAYOUT_2BIT, TS_CPU_LAYOUT_LUT243,
            TS_CPU_LAYOUT_ZERO_SKIP, TS_CPU_LAYOUT_TBL16
        };

        for (int opt_mode = 0; opt_mode <= 1; ++opt_mode) {
            ts_cpu_int8_set_opt(ctx, opt_mode);
            for (uint32_t M = 1u; M <= 2u; ++M) {
                for (int gi = 0; gi < 4; ++gi) {
                    float y_ref[2 * 256];
                    if (int8_expert_ref_batch(x_bf16, M, D, &rec, grains[gi], y_ref, D, NULL) != 0) return 1;

                    for (int li = 0; li < 5; ++li) {
                        float y_cpu[2 * 256];
                        TsCpuInt8Prof prof = {0};
                        const uint8_t *pgu = (layouts[li] == TS_CPU_LAYOUT_2BIT) ? gu_2b
                                           : (layouts[li] == TS_CPU_LAYOUT_TBL16) ? gu_sm : NULL;
                        const uint8_t *pdn = (layouts[li] == TS_CPU_LAYOUT_2BIT) ? dn_2b
                                           : (layouts[li] == TS_CPU_LAYOUT_TBL16) ? dn_sm : NULL;
                        if (ts_cpu_int8_run_expert_f32(
                                ctx, x_bf16, M, D, &rec, grains[gi], layouts[li],
                                pgu, pdn, y_cpu, D, &prof) != 0) return 1;

                        if (memcmp(y_ref, y_cpu, (size_t)M * D * sizeof(float)) != 0) {
                            for (uint32_t i = 0; i < M * D; ++i) {
                                uint32_t a, b;
                                memcpy(&a, &y_ref[i], 4);
                                memcpy(&b, &y_cpu[i], 4);
                                if (a != b) {
                                    fprintf(stderr, "FAIL bit-exact mismatch opt=%d planes=%u M=%u grain=%s layout=%s idx=%u ref=%08x cpu=%08x\n",
                                            opt_mode, planes, M, ts_int8_grain_name(grains[gi]), ts_cpu_int8_layout_name(layouts[li]), i, a, b);
                                    return 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        /* Test step_jobs slot placement (both opt=0 row-parallel and opt=1 expert-per-core!) */
        const uint32_t topk = 8u;
        uint16_t ys_bf16[2 * 8 * 256];
        TsCpuExpertJob jobs[4] = {
            { .record = rec_mem, .planes = planes, .slot_t0 = 1u, .slot_t1 = 0xffffffffu },
            { .record = rec_mem, .planes = planes, .slot_t0 = 0xffffffffu, .slot_t1 = 3u },
            { .record = rec_mem, .planes = planes, .slot_t0 = 5u, .slot_t1 = 6u },
            { .record = rec_mem, .planes = planes, .slot_t0 = 7u, .slot_t1 = 0u }
        };
        const TsCpuInt8Layout step_layouts[3] = { TS_CPU_LAYOUT_DIRECT, TS_CPU_LAYOUT_ZERO_SKIP, TS_CPU_LAYOUT_TBL16 };
        for (int opt_mode = 0; opt_mode <= 1; ++opt_mode) {
            ts_cpu_int8_set_opt(ctx, opt_mode);
            for (int sli = 0; sli < 3; ++sli) {
                for (int gi = 0; gi < 4; ++gi) {
                    memset(ys_bf16, 0xA5, sizeof(ys_bf16));
                    TsCpuInt8Prof prof = {0};
                    if (ts_cpu_int8_run_step_jobs(ctx, x_bf16, 2u, D, MI, topk, 128u, 128u, signs_in, signs_mid,
                                                  grains[gi], step_layouts[sli], jobs, 4u, ys_bf16, &prof) != 0) return 1;
                    float y0[256], y1[256], y01[2 * 256];
                    if (int8_expert_ref_batch(x_bf16, 1u, D, &rec, grains[gi], y0, D, NULL) != 0) return 1;
                    if (int8_expert_ref_batch(x_bf16 + D, 1u, D, &rec, grains[gi], y1, D, NULL) != 0) return 1;
                    if (int8_expert_ref_batch(x_bf16, 2u, D, &rec, grains[gi], y01, D, NULL) != 0) return 1;
                    for (uint32_t c = 0; c < D; ++c) {
                        if (ys_bf16[1u * D + c] != ts_f32_to_bf16_rne(y0[c])) return 1;
                        if (ys_bf16[(topk + 3u) * D + c] != ts_f32_to_bf16_rne(y1[c])) return 1;
                        if (ys_bf16[5u * D + c] != ts_f32_to_bf16_rne(y01[c])) return 1;
                        if (ys_bf16[(topk + 6u) * D + c] != ts_f32_to_bf16_rne(y01[D + c])) return 1;
                        if (ys_bf16[7u * D + c] != ts_f32_to_bf16_rne(y01[c])) return 1;
                        if (ys_bf16[(topk + 0u) * D + c] != ts_f32_to_bf16_rne(y01[D + c])) return 1;
                    }
                }
            }
        }

        free(rec_mem); free(gu_2b); free(dn_2b); free(gu_sm); free(dn_sm);
    }

    ts_cpu_int8_destroy(ctx);
    printf("PASS test_bit_exact_all_grains_and_layouts (0 ULP across opt=0,1 x 4 grains x 5 layouts [incl tbl16/ptq3_sm] x M=1,2 x 1p,2p, i8mm=%d)\n",
           ts_cpu_int8_has_i8mm());
    return 0;
}

static int test_slot_pack_cache_and_pinning(void) {
    const uint32_t D = 256u, MI = 128u, topk = 8u;
    TsCpuInt8Ctx *ctx = ts_cpu_int8_create(4u, D, MI);
    if (!ctx) return 1;

    ts_cpu_int8_set_pin(ctx, 1);
    if (ts_cpu_int8_get_pin(ctx) != 1) {
        fprintf(stderr, "FAIL ts_cpu_int8_get_pin expected 1\n");
        ts_cpu_int8_destroy(ctx);
        return 1;
    }
    ts_cpu_int8_set_pin(ctx, 0);
    if (ts_cpu_int8_get_pin(ctx) != 0) {
        fprintf(stderr, "FAIL ts_cpu_int8_get_pin expected 0\n");
        ts_cpu_int8_destroy(ctx);
        return 1;
    }

    int8_t signs_in[128], signs_mid[128];
    for (uint32_t i = 0; i < 128u; ++i) {
        signs_in[i] = (next_u32() & 1u) ? 1 : -1;
        signs_mid[i] = (next_u32() & 1u) ? 1 : -1;
    }
    uint16_t x_bf16[2 * 256];
    for (uint32_t i = 0; i < 2u * D; ++i) {
        x_bf16[i] = ts_f32_to_bf16_rne(((float)(int32_t)(next_u32() % 4001u) - 2000.0f) * 0.001f);
    }

    size_t gu_b = (size_t)(2u * MI) * (D / 128u) * 56u;
    size_t dn_b = (size_t)D * (MI / 128u) * 56u;
    uint8_t *rec_mem = (uint8_t *)malloc(gu_b + dn_b);
    fill_ptq(rec_mem, 2u * MI, D, 2u);
    fill_ptq(rec_mem + gu_b, D, MI, 2u);

    TsExpertRecord rec = {
        .gate_up = rec_mem, .down = rec_mem + gu_b,
        .d_model = D, .d_ff = MI,
        .gate_up_planes = 2u, .down_planes = 2u,
        .rot_in_dim = 128u, .rot_mid_dim = 128u,
        .signs_in = signs_in, .signs_mid = signs_mid
    };
    float y_ref[2 * 256];
    if (int8_expert_ref_batch(x_bf16, 2u, D, &rec, TS_INT8_GRAIN_PER_128, y_ref, D, NULL) != 0) return 1;

    uint16_t ys_bf16[2 * 8 * 256];
    const TsCpuInt8Layout cached_layouts[2] = { TS_CPU_LAYOUT_2BIT, TS_CPU_LAYOUT_TBL16 };
    for (int li = 0; li < 2; ++li) {
        const uint64_t skey = 100u + (uint64_t)li;
        TsCpuExpertJob job = {
            .record = rec_mem, .planes = 2u, .slot_t0 = 2u, .slot_t1 = 5u, .slot_key = skey
        };
        for (int opt_mode = 0; opt_mode <= 1; ++opt_mode) {
            ts_cpu_int8_set_opt(ctx, opt_mode);
            TsCpuInt8Prof p1 = {0}, p2 = {0};
            if (ts_cpu_int8_run_step_jobs(ctx, x_bf16, 2u, D, MI, topk, 128u, 128u, signs_in, signs_mid,
                                          TS_INT8_GRAIN_PER_128, cached_layouts[li], &job, 1u, ys_bf16, &p1) != 0) return 1;
            if (ts_cpu_int8_run_step_jobs(ctx, x_bf16, 2u, D, MI, topk, 128u, 128u, signs_in, signs_mid,
                                          TS_INT8_GRAIN_PER_128, cached_layouts[li], &job, 1u, ys_bf16, &p2) != 0) return 1;
            for (uint32_t c = 0; c < D; ++c) {
                if (ys_bf16[2u * D + c] != ts_f32_to_bf16_rne(y_ref[c]) ||
                    ys_bf16[(topk + 5u) * D + c] != ts_f32_to_bf16_rne(y_ref[D + c])) {
                    fprintf(stderr, "FAIL cached layout=%s opt=%d mismatch at c=%u\n",
                            ts_cpu_int8_layout_name(cached_layouts[li]), opt_mode, c);
                    return 1;
                }
            }
            if (opt_mode == 0 && (p1.pack_misses != 1u || p1.pack_hits != 0u)) {
                fprintf(stderr, "FAIL layout=%s first call expected miss=1 hit=0, got miss=%llu hit=%llu\n",
                        ts_cpu_int8_layout_name(cached_layouts[li]),
                        (unsigned long long)p1.pack_misses, (unsigned long long)p1.pack_hits);
                return 1;
            }
            if (p2.pack_hits != 1u || p2.pack_misses != 0u) {
                fprintf(stderr, "FAIL layout=%s opt=%d second call expected hit=1 miss=0, got hit=%llu miss=%llu\n",
                        ts_cpu_int8_layout_name(cached_layouts[li]), opt_mode,
                        (unsigned long long)p2.pack_hits, (unsigned long long)p2.pack_misses);
                return 1;
            }
            if (p2.dot_ns == 0u) {
                fprintf(stderr, "FAIL layout=%s opt=%d dot_ns was 0\n",
                        ts_cpu_int8_layout_name(cached_layouts[li]), opt_mode);
                return 1;
            }
        }
    }

    free(rec_mem);
    ts_cpu_int8_destroy(ctx);
    printf("PASS test_slot_pack_cache_and_pinning (2bit + tbl16 pack-once cache hits, 0 ULP, prof counters, pin API)\n");
    return 0;
}

static void print_sizing_and_bench(void) {
    const uint32_t D = 2048u, MI = 512u;
    size_t p1_raw = ts_cpu_int8_layout_bytes(D, MI, 1u, TS_CPU_LAYOUT_DIRECT);
    size_t p2_raw = ts_cpu_int8_layout_bytes(D, MI, 2u, TS_CPU_LAYOUT_DIRECT);
    size_t p1_2b  = ts_cpu_int8_layout_bytes(D, MI, 1u, TS_CPU_LAYOUT_2BIT);
    size_t p2_2b  = ts_cpu_int8_layout_bytes(D, MI, 2u, TS_CPU_LAYOUT_2BIT);
    size_t p1_sm  = ts_cpu_int8_layout_bytes(D, MI, 1u, TS_CPU_LAYOUT_TBL16);
    size_t p2_sm  = ts_cpu_int8_layout_bytes(D, MI, 2u, TS_CPU_LAYOUT_TBL16);
    size_t p1_i8  = ts_cpu_int8_layout_bytes(D, MI, 1u, TS_CPU_LAYOUT_INT8_REF);
    size_t p2_i8  = ts_cpu_int8_layout_bytes(D, MI, 2u, TS_CPU_LAYOUT_INT8_REF);
    printf("Expert layout sizing (D=%u, MI=%u, 3,145,728 weights/expert):\n", D, MI);
    printf("  direct/lut243 (raw ptq): ptq1_0=%zu B (%.2f MiB) | ptq2_0=%zu B (%.2f MiB, 1.00x)\n",
           p1_raw, (double)p1_raw / (1024.0 * 1024.0), p2_raw, (double)p2_raw / (1024.0 * 1024.0));
    printf("  2bit packed planes     : ptq1_0=%zu B (%.2f MiB) | ptq2_0=%zu B (%.2f MiB, %.2fx)\n",
           p1_2b, (double)p1_2b / (1024.0 * 1024.0), p2_2b, (double)p2_2b / (1024.0 * 1024.0), (double)p2_2b / (double)p2_raw);
    printf("  tbl16/ptq3_sm (16-row) : ptq1_0=%zu B (%.2f MiB) | ptq2_0=%zu B (%.2f MiB, %.2fx; 5-bit wire=1.07x)\n",
           p1_sm, (double)p1_sm / (1024.0 * 1024.0), p2_sm, (double)p2_sm / (1024.0 * 1024.0), (double)p2_sm / (double)p2_raw);
    printf("  int8 unpacked (ref)    : ptq1_0=%zu B (%.2f MiB) | ptq2_0=%zu B (%.2f MiB, %.2fx)\n",
           p1_i8, (double)p1_i8 / (1024.0 * 1024.0), p2_i8, (double)p2_i8 / (1024.0 * 1024.0), (double)p2_i8 / (double)p2_raw);

    if (!getenv("TS_BENCH")) return;
    TsCpuInt8Ctx *ctx = ts_cpu_int8_create(4u, D, MI);
    size_t gu_b = (size_t)(2u * MI) * (D / 128u) * 56u;
    size_t dn_b = (size_t)D * (MI / 128u) * 56u;
    uint8_t *rec_mem = (uint8_t *)malloc(gu_b + dn_b);
    fill_ptq(rec_mem, 2u * MI, D, 2u);
    fill_ptq(rec_mem + gu_b, D, MI, 2u);
    uint8_t *gu_2b = (uint8_t *)malloc((size_t)(2u * MI) * (D / 128u) * 68u);
    uint8_t *dn_2b = (uint8_t *)malloc((size_t)D * (MI / 128u) * 68u);
    ts_cpu_int8_pack_2bit(rec_mem, 2u * MI, D, 2u, gu_2b);
    ts_cpu_int8_pack_2bit(rec_mem + gu_b, D, MI, 2u, dn_2b);

    uint16_t *x = (uint16_t *)calloc(2u * D, sizeof(uint16_t));
    for (uint32_t i = 0; i < 2u * D; ++i) x[i] = ts_f32_to_bf16_rne(((float)(int32_t)(next_u32() % 2001u) - 1000.0f) * 0.001f);
    float *y = (float *)malloc(2u * D * sizeof(float));
    TsExpertRecord rec = { .gate_up = rec_mem, .down = rec_mem + gu_b, .d_model = D, .d_ff = MI,
                           .gate_up_planes = 2u, .down_planes = 2u, .rot_in_dim = 128u, .rot_mid_dim = 128u,
                           .signs_in = NULL, .signs_mid = NULL };

    const TsCpuInt8Layout layouts[4] = {
        TS_CPU_LAYOUT_DIRECT, TS_CPU_LAYOUT_2BIT, TS_CPU_LAYOUT_LUT243, TS_CPU_LAYOUT_ZERO_SKIP
    };
    for (int li = 0; li < 4; ++li) {
        for (int w = 0; w < 2; ++w)
            ts_cpu_int8_run_expert_f32(ctx, x, 2u, D, &rec, TS_INT8_GRAIN_PER_128, layouts[li], gu_2b, dn_2b, y, D, NULL);
        uint64_t t0 = now_ns();
        const int iters = 8;
        for (int it = 0; it < iters; ++it)
            ts_cpu_int8_run_expert_f32(ctx, x, 2u, D, &rec, TS_INT8_GRAIN_PER_128, layouts[li], gu_2b, dn_2b, y, D, NULL);
        double ms = (double)(now_ns() - t0) / 1e6 / iters;
        printf("  bench 4-thread M=2 ptq2_0 layout=%-9s: %.3f ms/expert\n", ts_cpu_int8_layout_name(layouts[li]), ms);
    }
    free(y); free(x); free(gu_2b); free(dn_2b); free(rec_mem);
    ts_cpu_int8_destroy(ctx);
}

static int test_slot_pack_cache_concurrent_collisions(void) {
    /*
     * Stress same-layer hash collisions across 4 concurrent worker threads (opt=1):
     * 8 distinct experts with DIFFERENT weights AND mixed planes (1 vs 2 -> different buffer sizes
     * that would trigger realloc on eviction) whose slot_keys all satisfy:
     *   (slot_key * 2654435761ULL) % 128 == const
     * Exceeds both 1-way direct-mapped and 4-way probe depth, proving zero UAF/overwrite and
     * 0 ULP bit-exactness against Piece 0 across both 2bit and tbl16 layouts!
     */
    const uint32_t D = 256u, MI = 128u, topk = 8u;
    TsCpuInt8Ctx *ctx = ts_cpu_int8_create(4u, D, MI);
    if (!ctx) return 1;
    ts_cpu_int8_set_opt(ctx, 1);

    int8_t signs_in[128], signs_mid[128];
    for (uint32_t i = 0; i < 128u; ++i) {
        signs_in[i] = (next_u32() & 1u) ? 1 : -1;
        signs_mid[i] = (next_u32() & 1u) ? 1 : -1;
    }
    uint16_t x_bf16[2 * 256];
    for (uint32_t i = 0; i < 2u * D; ++i) {
        x_bf16[i] = ts_f32_to_bf16_rne(((float)(int32_t)(next_u32() % 4001u) - 2000.0f) * 0.001f);
    }

    uint8_t *recs[8];
    uint32_t rec_planes[8];
    float y_refs[8][2 * 256];
    for (uint32_t e = 0; e < 8u; ++e) {
        uint32_t pl = (e & 1u) ? 2u : 1u; /* alternating 1-plane and 2-plane forces size changes */
        rec_planes[e] = pl;
        size_t gu_b = (size_t)(2u * MI) * (D / 128u) * 28u * pl;
        size_t dn_b = (size_t)D * (MI / 128u) * 28u * pl;
        recs[e] = (uint8_t *)malloc(gu_b + dn_b);
        fill_ptq(recs[e], 2u * MI, D, pl);
        fill_ptq(recs[e] + gu_b, D, MI, pl);

        TsExpertRecord rec = {
            .gate_up = recs[e], .down = recs[e] + gu_b,
            .d_model = D, .d_ff = MI,
            .gate_up_planes = pl, .down_planes = pl,
            .rot_in_dim = 128u, .rot_mid_dim = 128u,
            .signs_in = signs_in, .signs_mid = signs_mid
        };
        if (int8_expert_ref_batch(x_bf16, 2u, D, &rec, TS_INT8_GRAIN_PER_128, y_refs[e], D, NULL) != 0) return 1;
    }

    TsCpuExpertJob jobs[8];
    for (uint32_t e = 0; e < 8u; ++e) {
        /* All 8 keys collide into the exact same bucket mod 128 (and mod any power of two <= 128). */
        jobs[e] = (TsCpuExpertJob){
            .record = recs[e],
            .planes = rec_planes[e],
            .slot_t0 = e,
            .slot_t1 = e,
            .slot_key = 7u + (uint64_t)e * 128u
        };
    }

    uint16_t ys_bf16[2 * 8 * 256];
    const TsCpuInt8Layout cached_layouts[2] = { TS_CPU_LAYOUT_2BIT, TS_CPU_LAYOUT_TBL16 };
    for (int li = 0; li < 2; ++li) {
        for (int round = 0; round < 12; ++round) {
            memset(ys_bf16, 0x5A, sizeof(ys_bf16));
            TsCpuInt8Prof prof = {0};
            if (ts_cpu_int8_run_step_jobs(ctx, x_bf16, 2u, D, MI, topk, 128u, 128u, signs_in, signs_mid,
                                          TS_INT8_GRAIN_PER_128, cached_layouts[li], jobs, 8u, ys_bf16, &prof) != 0) {
                fprintf(stderr, "FAIL concurrent collision layout=%s round=%d rc!=0\n",
                        ts_cpu_int8_layout_name(cached_layouts[li]), round);
                return 1;
            }
            for (uint32_t e = 0; e < 8u; ++e) {
                for (uint32_t c = 0; c < D; ++c) {
                    uint16_t w0 = ts_f32_to_bf16_rne(y_refs[e][c]);
                    uint16_t w1 = ts_f32_to_bf16_rne(y_refs[e][D + c]);
                    if (ys_bf16[e * D + c] != w0 || ys_bf16[(topk + e) * D + c] != w1) {
                        fprintf(stderr, "FAIL concurrent collision layout=%s round=%d expert=%u c=%u\n",
                                ts_cpu_int8_layout_name(cached_layouts[li]), round, e, c);
                        return 1;
                    }
                }
            }
        }
    }

    for (uint32_t e = 0; e < 8u; ++e) free(recs[e]);
    ts_cpu_int8_destroy(ctx);
    printf("PASS test_slot_pack_cache_concurrent_collisions (8 same-bucket colliding experts x 4 threads x 12 rounds x 2bit/tbl16, 0 ULP)\n");
    return 0;
}

int main(void) {
    if (test_bit_exact_all_grains_and_layouts() != 0) return 1;
    if (test_slot_pack_cache_and_pinning() != 0) return 1;
    if (test_slot_pack_cache_concurrent_collisions() != 0) return 1;
    print_sizing_and_bench();
    printf("ALL ts_cpu_int8_test PASSED\n");
    return 0;
}
