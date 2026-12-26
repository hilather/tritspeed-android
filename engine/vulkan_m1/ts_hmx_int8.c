/*
 * Piece 2: NPU (Hexagon v81 HMX INT8) twinplane expert runtime + exact readout/scale reference.
 *
 * Implements:
 *   - Exact HMX unsigned-activation (q_u8 = q_i8 ^ 0x80) x signed-trit matmul with per-column
 *     zero-point bias (32768 - 128 * sum_k t_k) and lossless 16-bit uh:2x1 readout.
 *   - Strict Piece 0 non-FMA fp32 per-group scaling order (FP_CONTRACT OFF).
 *   - Both two_pass and interleaved two-plane scheduling modes.
 *   - Reusable 4 MiB double-buffered ION staging (or zero-copy dma-buf when supported) and
 *     per-phase profiling counters (quant, stage, dsp_sum, scale, sync).
 */

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#else
#pragma STDC FP_CONTRACT OFF
#endif

#include "ts_hmx_int8.h"
#include "vk_hmx_bridge.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline uint64_t hmx_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/*
 * Exact HMX INT8 128-K group tile execution model:
 *   Given M tokens (padded in 32-row HMX tiles) of unsigned q_u8 = q_i8 + 128 and one plane
 *   of N output rows x 128 signed trits:
 *   1. Computes column zero-point bias: zp_bias[n] = 32768 - 128 * sum_{k=0..127} t[n][k].
 *   2. Computes exact HMX 37-bit integer accumulator: acc_u[m][n] = sum_{k=0..127} q_u8[m][k] * t[n][k].
 *   3. Applies HMX bias + non-retain uh:2x1 store: u16_out[m][n] = (uint16_t)(acc_u[m][n] + zp_bias[n]).
 *      Assert: acc_u + zp_bias is ALWAYS in [32768 - 16256, 32768 + 16256] = [16512, 49024] (zero overflow!).
 *   4. HVX unpacks u16 -> exact int32 sum128 = (int32_t)u16_out[m][n] - 32768,
 *      then accumulates in strict Piece 0 float order: out[m][n] = out[m][n] + ((float)sum128 * (d[n] * s_act[m])).
 */
static int hmx_int8_gemm_tile_sim(
    const int8_t *q_i8,          /* [M x K] */
    const float *act_scales,     /* grain-dependent scales */
    uint32_t M,
    uint32_t K,
    const uint8_t *w_ptq,        /* [N x (K/128) * planes * 28] */
    uint32_t N,
    uint32_t planes,
    TsInt8Grain grain,
    TsHmxInt8PassMode pass_mode,
    float *out_f32,              /* [M x N], row stride N */
    TsHmxInt8Prof *prof
) {
    uint32_t nb = K / 128u;
    size_t row_bytes = (size_t)nb * planes * 28u;
    memset(out_f32, 0, (size_t)M * N * sizeof(float));

    /* Convert q_i8 -> q_u8 = q_i8 ^ 0x80 (exact q_i8 + 128, 1 HVX vxor cycle) */
    uint8_t *q_u8 = (uint8_t *)malloc((size_t)M * K);
    if (!q_u8) return -2;
    for (size_t i = 0; i < (size_t)M * K; ++i) {
        q_u8[i] = (uint8_t)((uint8_t)q_i8[i] ^ 0x80u);
    }

    /* HMX processes 32-row M-tiles and 32-col N-tiles in VTCM */
    uint16_t u16_tile[2][32 * 32]; /* ping-pong VTCM output buffers for Acc0 / Acc1 */
    float d_tile[2][32];
    int8_t w_trits[2][32][128];
    int32_t zp_bias[2][32];

    for (uint32_t n0 = 0; n0 < N; n0 += 32u) {
        uint32_t n_cur = (N - n0 < 32u) ? (N - n0) : 32u;
        for (uint32_t b = 0; b < nb; ++b) {
            uint64_t t_dsp0 = prof ? hmx_now_ns() : 0;

            /* Unpack plane(s) for this 32-col x 128-K group into VTCM weight.b + compute zp_bias */
            uint32_t n_unpack = (pass_mode == TS_HMX_PASS_INTERLEAVED) ? planes : 1u;
            for (uint32_t p_outer = 0; p_outer < planes; p_outer += n_unpack) {
                uint32_t p_end = p_outer + n_unpack;
                for (uint32_t p = p_outer; p < p_end; ++p) {
                    uint32_t slot = p - p_outer;
                    for (uint32_t nc = 0; nc < n_cur; ++nc) {
                        const uint8_t *pl = w_ptq + (size_t)(n0 + nc) * row_bytes + (size_t)b * planes * 28u + (size_t)p * 28u;
                        d_tile[slot][nc] = ts_ptq1_extract_trits(pl, w_trits[slot][nc]);
                        int32_t tsum = 0;
                        for (uint32_t k = 0; k < 128u; ++k) tsum += (int32_t)w_trits[slot][nc][k];
                        zp_bias[slot][nc] = 32768 - 128 * tsum;
                    }
                }

                for (uint32_t m0 = 0; m0 < M; m0 += 32u) {
                    uint32_t m_cur = (M - m0 < 32u) ? (M - m0) : 32u;

                    if (grain != TS_INT8_GRAIN_PER_32) {
                        /* HMX 128-K group matmul -> lossless uh:2x1 readout (non-retain clear+swap) */
                        for (uint32_t p = p_outer; p < p_end; ++p) {
                            uint32_t slot = p - p_outer;
                            for (uint32_t mr = 0; mr < m_cur; ++mr) {
                                const uint8_t *qu = q_u8 + (size_t)(m0 + mr) * K + (size_t)b * 128u;
                                for (uint32_t nc = 0; nc < n_cur; ++nc) {
                                    int32_t acc_u = 0;
                                    const int8_t *wt = w_trits[slot][nc];
                                    for (uint32_t k = 0; k < 128u; ++k) {
                                        acc_u += (int32_t)qu[k] * (int32_t)wt[k];
                                    }
                                    int32_t biased = acc_u + zp_bias[slot][nc];
                                    /* Must fit strictly inside uint16 [0..65535] */
                                    if (biased < 0 || biased > 65535) { free(q_u8); return -3; }
                                    u16_tile[slot][mr * 32u + nc] = (uint16_t)biased;
                                }
                            }
                        }
                        uint64_t t_dsp1 = prof ? hmx_now_ns() : 0;
                        if (prof) prof->dsp_sum_ns += (t_dsp1 - t_dsp0);

                        /* HVX readout & per-group fp32 scale-accumulate in strict Piece 0 order */
                        for (uint32_t p = p_outer; p < p_end; ++p) {
                            uint32_t slot = p - p_outer;
                            for (uint32_t mr = 0; mr < m_cur; ++mr) {
                                uint32_t m = m0 + mr;
                                float sa = 0.0f;
                                if (grain == TS_INT8_GRAIN_PER_TOKEN) sa = act_scales[m];
                                else if (grain == TS_INT8_GRAIN_PER_128) sa = act_scales[(size_t)m * nb + b];
                                else sa = act_scales[0];
                                float *dst = out_f32 + (size_t)m * N + n0;
                                for (uint32_t nc = 0; nc < n_cur; ++nc) {
                                    int32_t sum128 = (int32_t)u16_tile[slot][mr * 32u + nc] - 32768;
                                    float sc = d_tile[slot][nc] * sa;
                                    float term = (float)sum128 * sc;
                                    dst[nc] = dst[nc] + term;
                                }
                            }
                        }
                        if (prof) {
                            uint64_t t_sc1 = hmx_now_ns();
                            prof->scale_ns += (t_sc1 - t_dsp1);
                            t_dsp0 = t_sc1;
                        }
                    } else {
                        /* PER_32 grain: four 32-K sub-blocks per 128-K group, each with its own zp_bias & uh readout */
                        for (uint32_t p = p_outer; p < p_end; ++p) {
                            uint32_t slot = p - p_outer;
                            for (uint32_t sb = 0; sb < 4u; ++sb) {
                                uint32_t k0 = sb * 32u;
                                int32_t zp32[32];
                                for (uint32_t nc = 0; nc < n_cur; ++nc) {
                                    int32_t tsum = 0;
                                    for (uint32_t j = 0; j < 32u; ++j) tsum += (int32_t)w_trits[slot][nc][k0 + j];
                                    zp32[nc] = 32768 - 128 * tsum;
                                }
                                uint64_t ts0 = prof ? hmx_now_ns() : 0;
                                for (uint32_t mr = 0; mr < m_cur; ++mr) {
                                    const uint8_t *qu = q_u8 + (size_t)(m0 + mr) * K + (size_t)b * 128u + k0;
                                    for (uint32_t nc = 0; nc < n_cur; ++nc) {
                                        int32_t acc_u = 0;
                                        const int8_t *wt = w_trits[slot][nc] + k0;
                                        for (uint32_t j = 0; j < 32u; ++j) acc_u += (int32_t)qu[j] * (int32_t)wt[j];
                                        int32_t biased = acc_u + zp32[nc];
                                        if (biased < 0 || biased > 65535) { free(q_u8); return -3; }
                                        u16_tile[slot][mr * 32u + nc] = (uint16_t)biased;
                                    }
                                }
                                uint64_t ts1 = prof ? hmx_now_ns() : 0;
                                if (prof) prof->dsp_sum_ns += (ts1 - ts0);
                                for (uint32_t mr = 0; mr < m_cur; ++mr) {
                                    uint32_t m = m0 + mr;
                                    float sa = act_scales[(size_t)m * (nb * 4u) + b * 4u + sb];
                                    float *dst = out_f32 + (size_t)m * N + n0;
                                    for (uint32_t nc = 0; nc < n_cur; ++nc) {
                                        int32_t sum32 = (int32_t)u16_tile[slot][mr * 32u + nc] - 32768;
                                        float term = (float)sum32 * (d_tile[slot][nc] * sa);
                                        dst[nc] = dst[nc] + term;
                                    }
                                }
                                if (prof) prof->scale_ns += (hmx_now_ns() - ts1);
                            }
                        }
                    }
                }
            }
        }
    }

    free(q_u8);
    return 0;
}

int ts_hmx_int8_sim_expert_f32(
    const uint16_t *x_bf16,
    uint32_t M,
    uint32_t x_stride,
    const TsExpertRecord *record,
    TsInt8Grain grain,
    TsHmxInt8PassMode pass_mode,
    float *y_f32,
    uint32_t y_stride,
    TsHmxInt8Prof *prof
) {
    if (!x_bf16 || !record || !y_f32 || M == 0u) return -1;
    uint32_t D = record->d_model;
    uint32_t MI = record->d_ff;
    if (x_stride < D || y_stride < D) return -1;

    uint32_t n_sc_in = ts_int8_scale_count(M, D, grain);
    uint32_t n_sc_mid = ts_int8_scale_count(M, MI, grain);
    float *xr = (float *)malloc((size_t)M * D * sizeof(float));
    int8_t *xq = (int8_t *)malloc((size_t)M * D);
    float *xsc = (float *)malloc((size_t)n_sc_in * sizeof(float));
    float *g_out = (float *)malloc((size_t)M * MI * sizeof(float));
    float *u_out = (float *)malloc((size_t)M * MI * sizeof(float));
    float *h = (float *)malloc((size_t)M * MI * sizeof(float));
    float *hr = (float *)malloc((size_t)M * MI * sizeof(float));
    int8_t *hq = (int8_t *)malloc((size_t)M * MI);
    float *hsc = (float *)malloc((size_t)n_sc_mid * sizeof(float));
    float *y_tmp = (float *)malloc((size_t)M * D * sizeof(float));

    if (!xr || !xq || !xsc || !g_out || !u_out || !h || !hr || !hq || !hsc || !y_tmp) {
        free(xr); free(xq); free(xsc); free(g_out); free(u_out);
        free(h); free(hr); free(hq); free(hsc); free(y_tmp);
        return -2;
    }

    uint64_t tq0 = prof ? hmx_now_ns() : 0;
    for (uint32_t m = 0; m < M; ++m) {
        ts_rot_bf16_to_f32(x_bf16 + (size_t)m * x_stride, D, record->rot_in_dim, record->signs_in, xr + (size_t)m * D);
    }
    ts_int8_quantize_batch(xr, M, D, grain, xq, xsc);
    if (prof) prof->quant_ns += (hmx_now_ns() - tq0);

    size_t gu_part_bytes = (size_t)MI * (D / 128u) * record->gate_up_planes * 28u;
    int rc = hmx_int8_gemm_tile_sim(xq, xsc, M, D, record->gate_up, MI, record->gate_up_planes, grain, pass_mode, g_out, prof);
    if (rc == 0) {
        rc = hmx_int8_gemm_tile_sim(xq, xsc, M, D, record->gate_up + gu_part_bytes, MI, record->gate_up_planes, grain, pass_mode, u_out, prof);
    }
    if (rc == 0) {
        uint64_t t_silu0 = prof ? hmx_now_ns() : 0;
        for (size_t i = 0; i < (size_t)M * MI; ++i) h[i] = ts_silu_f32(g_out[i]) * u_out[i];
        uint64_t t_silu1 = prof ? hmx_now_ns() : 0;
        if (prof) prof->scale_ns += (t_silu1 - t_silu0);

        for (uint32_t m = 0; m < M; ++m) {
            ts_rot_f32(h + (size_t)m * MI, MI, record->rot_mid_dim, record->signs_mid, hr + (size_t)m * MI);
        }
        ts_int8_quantize_batch(hr, M, MI, grain, hq, hsc);
        if (prof) prof->quant_ns += (hmx_now_ns() - t_silu1);

        rc = hmx_int8_gemm_tile_sim(hq, hsc, M, MI, record->down, D, record->down_planes, grain, pass_mode, y_tmp, prof);
        if (rc == 0) {
            for (uint32_t m = 0; m < M; ++m) {
                memcpy(y_f32 + (size_t)m * y_stride, y_tmp + (size_t)m * D, (size_t)D * sizeof(float));
            }
            if (prof) {
                prof->npu_experts += 1u;
                prof->npu_rows += M;
            }
        }
    }

    free(xr); free(xq); free(xsc); free(g_out); free(u_out);
    free(h); free(hr); free(hq); free(hsc); free(y_tmp);
    return rc;
}

/* ---- Runtime state (reusable 2 x 1.38 MiB double-buffered ION staging pool + CDSP RPC method 3) ---- */

static int g_hmx_i8_init = 0;
static int g_hmx_i8_zc = 0;
static int g_hmx_i8_try_dsp = 0;
static int g_hmx_i8_dsp_force_hvx = 0;
static int g_hmx_i8_dsp_fallback_logged = 0;
static uint8_t *g_stage_rec[2] = { NULL, NULL };
static int g_stage_rec_rpc[2] = { 0, 0 };
static size_t g_stage_rec_bytes = 0;
static uint32_t g_stage_toggle = 0;
static uint16_t *g_gather_x = NULL;
static float *g_gather_y = NULL;
static uint32_t g_gather_cap_m = 0;
/* Reusable ION buffers for DSP RPC method 3 (A_i8, A_sc, C_f32) */
static int8_t *g_dsp_a_i8 = NULL;
static int g_dsp_a_i8_rpc = 0;
static float *g_dsp_a_sc = NULL;
static int g_dsp_a_sc_rpc = 0;
static float *g_dsp_c_f32 = NULL;
static int g_dsp_c_f32_rpc = 0;
static uint32_t g_dsp_cap_m = 0;

static int ensure_dsp_io_bufs(uint32_t M, uint32_t D, uint32_t MI) {
    if (M <= g_dsp_cap_m) return 0;
    if (g_dsp_a_i8) { tf_hmx_free_staging(g_dsp_a_i8, g_dsp_a_i8_rpc); g_dsp_a_i8 = NULL; }
    if (g_dsp_a_sc) { tf_hmx_free_staging(g_dsp_a_sc, g_dsp_a_sc_rpc); g_dsp_a_sc = NULL; }
    if (g_dsp_c_f32) { tf_hmx_free_staging(g_dsp_c_f32, g_dsp_c_f32_rpc); g_dsp_c_f32 = NULL; }
    g_dsp_cap_m = 0;

    uint32_t max_k = (D > MI) ? D : MI;
    uint32_t max_n = (D > (2u * MI)) ? D : (2u * MI);
    g_dsp_a_i8 = (int8_t *)tf_hmx_alloc_staging((size_t)M * max_k, &g_dsp_a_i8_rpc);
    g_dsp_a_sc = (float *)tf_hmx_alloc_staging((size_t)M * (max_k / 32u) * sizeof(float), &g_dsp_a_sc_rpc);
    g_dsp_c_f32 = (float *)tf_hmx_alloc_staging((size_t)M * max_n * sizeof(float), &g_dsp_c_f32_rpc);
    if (!g_dsp_a_i8 || !g_dsp_a_sc || !g_dsp_c_f32) return -2;
    g_dsp_cap_m = M;
    return 0;
}

static int run_expert_dsp_or_sim(
    const uint16_t *x_bf16,
    uint32_t M,
    const TsExpertRecord *rec,
    TsInt8Grain grain,
    TsHmxInt8PassMode pass_mode,
    float *y_f32,
    TsHmxInt8Prof *prof
) {
    if (!g_hmx_i8_try_dsp || !tf_hmx_ready()) {
        return ts_hmx_int8_sim_expert_f32(x_bf16, M, rec->d_model, rec, grain, pass_mode, y_f32, rec->d_model, prof);
    }
    uint32_t D = rec->d_model;
    uint32_t MI = rec->d_ff;
    if (ensure_dsp_io_bufs(M, D, MI) != 0) {
        return ts_hmx_int8_sim_expert_f32(x_bf16, M, D, rec, grain, pass_mode, y_f32, D, prof);
    }

    float *xr = (float *)malloc((size_t)M * D * sizeof(float));
    float *h  = (float *)malloc((size_t)M * MI * sizeof(float));
    float *hr = (float *)malloc((size_t)M * MI * sizeof(float));
    if (!xr || !h || !hr) { free(xr); free(h); free(hr); return -2; }

    uint64_t tq0 = prof ? hmx_now_ns() : 0;
    for (uint32_t m = 0; m < M; ++m) {
        ts_rot_bf16_to_f32(x_bf16 + (size_t)m * D, D, rec->rot_in_dim, rec->signs_in, xr + (size_t)m * D);
    }
    ts_int8_quantize_batch(xr, M, D, grain, g_dsp_a_i8, g_dsp_a_sc);
    if (prof) prof->quant_ns += (hmx_now_ns() - tq0);

    uint32_t n_sc_in = ts_int8_scale_count(M, D, grain);
    size_t gu_bytes = (size_t)(2u * MI) * (D / 128u) * rec->gate_up_planes * 28u;
    size_t dn_bytes = (size_t)D * (MI / 128u) * rec->down_planes * 28u;

    uint32_t dsp_pm = (uint32_t)pass_mode | (g_hmx_i8_dsp_force_hvx ? 2u : 0u);
    uint64_t td0 = prof ? hmx_now_ns() : 0;
    int rc = tf_hmx_gemm_ts_int8(
        g_dsp_a_i8, g_dsp_a_sc, n_sc_in,
        rec->gate_up, gu_bytes, g_dsp_c_f32,
        M, D, 2u * MI, rec->gate_up_planes, (uint32_t)grain, dsp_pm
    );
    if (rc != 0) {
        free(xr); free(h); free(hr);
        g_hmx_i8_try_dsp = 0;
        if (!g_hmx_i8_dsp_fallback_logged) {
            g_hmx_i8_dsp_fallback_logged = 1;
            fprintf(stderr, "VK_HMX_INT8: DSP method 5 unavailable (rc=0x%x; rebuild libhmx_prefill_skel.so via scripts/build-hmx-skel.sh); using bit-exact host HMX-uh model\n", rc);
        }
        return ts_hmx_int8_sim_expert_f32(x_bf16, M, D, rec, grain, pass_mode, y_f32, D, prof);
    }
    uint64_t td1 = prof ? hmx_now_ns() : 0;
    if (prof) prof->dsp_sum_ns += (td1 - td0);

    for (uint32_t m = 0; m < M; ++m) {
        const float *row = g_dsp_c_f32 + (size_t)m * (2u * MI);
        float *hm = h + (size_t)m * MI;
        for (uint32_t c = 0; c < MI; ++c) hm[c] = ts_silu_f32(row[c]) * row[MI + c];
    }
    uint64_t tq1 = prof ? hmx_now_ns() : 0;
    if (prof) prof->scale_ns += (tq1 - td1);

    for (uint32_t m = 0; m < M; ++m) {
        ts_rot_f32(h + (size_t)m * MI, MI, rec->rot_mid_dim, rec->signs_mid, hr + (size_t)m * MI);
    }
    ts_int8_quantize_batch(hr, M, MI, grain, g_dsp_a_i8, g_dsp_a_sc);
    uint64_t tq2 = prof ? hmx_now_ns() : 0;
    if (prof) prof->quant_ns += (tq2 - tq1);

    uint32_t n_sc_mid = ts_int8_scale_count(M, MI, grain);
    rc = tf_hmx_gemm_ts_int8(
        g_dsp_a_i8, g_dsp_a_sc, n_sc_mid,
        rec->down, dn_bytes, g_dsp_c_f32,
        M, MI, D, rec->down_planes, (uint32_t)grain, dsp_pm
    );
    uint64_t td2 = prof ? hmx_now_ns() : 0;
    if (prof) prof->dsp_sum_ns += (td2 - tq2);

    if (rc == 0) {
        memcpy(y_f32, g_dsp_c_f32, (size_t)M * D * sizeof(float));
        if (prof) {
            prof->npu_experts += 1u;
            prof->npu_rows += M;
            prof->rpc_calls += 2u;
        }
    }
    free(xr); free(h); free(hr);
    return rc;
}

/* ---- PR D: Lossless 1-pass merge64 host model + Method 6 single-call batched runtime ---- */

static int32_t host_round_f32_i32(float x) {
    return (x >= 0.0f) ? (int32_t)(x + 0.5f) : (int32_t)(x - 0.5f);
}

static float host_merge64_128(
    const int8_t t0[128], float d0,
    const int8_t t1[128], float d1,
    int8_t w_out[128]
) {
    const int8_t *p0 = t0, *p1 = t1;
    float s0 = d0, s1 = d1;
    if (fabsf(s1) > fabsf(s0)) { p0 = t1; p1 = t0; s0 = d1; s1 = d0; }
    if (s0 == 0.0f) { memset(w_out, 0, 128); return 0.0f; }
    int32_t r = host_round_f32_i32(64.0f * (s1 / s0));
    if (r > 63) r = 63;
    if (r < -63) r = -63;
    for (uint32_t k = 0; k < 128u; ++k) {
        int32_t v = ((int32_t)p0[k] << 6) + r * (int32_t)p1[k];
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        w_out[k] = (int8_t)v;
    }
    return s0;
}

static int hmx_int8_gemm_merge64_sim(
    const int8_t *q_i8,
    const float *act_scales,
    uint32_t M, uint32_t K,
    const uint8_t *w_ptq, uint32_t N, uint32_t planes,
    TsInt8Grain grain, int simulate_hmx_shift6,
    float *out_f32
) {
    uint32_t nb = K / 128u;
    size_t row_bytes = (size_t)nb * planes * 28u;
    memset(out_f32, 0, (size_t)M * N * sizeof(float));
    int8_t t0[128], t1[128], w[128];

    for (uint32_t n = 0; n < N; ++n) {
        const uint8_t *w_row = w_ptq + (size_t)n * row_bytes;
        for (uint32_t b = 0; b < nb; ++b) {
            float d;
            int is_m64 = (planes == 2u);
            if (is_m64) {
                const uint8_t *pl0 = w_row + (size_t)b * 56u;
                float d0 = ts_ptq1_extract_trits(pl0, t0);
                float d1 = ts_ptq1_extract_trits(pl0 + 28u, t1);
                d = host_merge64_128(t0, d0, t1, d1, w);
            } else {
                d = ts_ptq1_extract_trits(w_row + (size_t)b * 28u, w);
            }
            int32_t wsum = 0;
            for (uint32_t k = 0; k < 128u; ++k) wsum += (int32_t)w[k];
            int32_t zp_center = (is_m64 && simulate_hmx_shift6) ? (32768 << 6) : 32768;
            int32_t ib = zp_center - (wsum << 7);

            for (uint32_t m = 0; m < M; ++m) {
                const int8_t *qm = q_i8 + (size_t)m * K + (size_t)b * 128u;
                if (grain == TS_INT8_GRAIN_PER_32) {
                    const float *scm = act_scales + ((size_t)m * nb + b) * 4u;
                    float sc_mul = is_m64 ? (d * 0.015625f) : d;
                    for (uint32_t sb = 0; sb < 4u; ++sb) {
                        int32_t s32 = 0;
                        for (uint32_t j = 0; j < 32u; ++j) s32 += (int32_t)w[sb * 32u + j] * (int32_t)qm[sb * 32u + j];
                        out_f32[(size_t)m * N + n] += (float)s32 * (sc_mul * scm[sb]);
                    }
                } else {
                    int32_t acc_u = 0;
                    for (uint32_t k = 0; k < 128u; ++k) {
                        uint8_t qu = (uint8_t)((uint8_t)qm[k] ^ 0x80u);
                        acc_u += (int32_t)qu * (int32_t)w[k];
                    }
                    int32_t biased = acc_u + ib;
                    float sa = (grain == TS_INT8_GRAIN_PER_TOKEN) ? act_scales[m]
                             : (grain == TS_INT8_GRAIN_PER_128) ? act_scales[(size_t)m * nb + b]
                             : act_scales[0];
                    if (is_m64 && simulate_hmx_shift6) {
                        if (biased < 0 || (biased >> 6) > 65535) return -3;
                        int32_t shifted = (biased >> 6) - 32768;
                        out_f32[(size_t)m * N + n] += (float)shifted * (d * sa);
                    } else if (is_m64) {
                        int32_t sum128 = biased - 32768;
                        out_f32[(size_t)m * N + n] += (float)sum128 * ((d * 0.015625f) * sa);
                    } else {
                        if (biased < 0 || biased > 65535) return -3;
                        int32_t sum128 = biased - 32768;
                        out_f32[(size_t)m * N + n] += (float)sum128 * (d * sa);
                    }
                }
            }
        }
    }
    return 0;
}

int ts_hmx_int8_sim_expert_merge64_f32(
    const uint16_t *x_bf16,
    uint32_t M, uint32_t x_stride,
    const TsExpertRecord *record,
    TsInt8Grain grain,
    int simulate_hmx_shift6,
    float *y_f32, uint32_t y_stride,
    TsHmxInt8Prof *prof
) {
    if (!x_bf16 || !record || !y_f32 || M == 0u) return -1;
    uint32_t D = record->d_model, MI = record->d_ff;
    uint32_t n_sc_in = ts_int8_scale_count(M, D, grain);
    uint32_t n_sc_mid = ts_int8_scale_count(M, MI, grain);
    float *xr = (float *)malloc((size_t)M * D * sizeof(float));
    int8_t *xq = (int8_t *)malloc((size_t)M * D);
    float *xsc = (float *)malloc((size_t)n_sc_in * sizeof(float));
    float *g_out = (float *)malloc((size_t)M * MI * sizeof(float));
    float *u_out = (float *)malloc((size_t)M * MI * sizeof(float));
    float *h = (float *)malloc((size_t)M * MI * sizeof(float));
    float *hr = (float *)malloc((size_t)M * MI * sizeof(float));
    int8_t *hq = (int8_t *)malloc((size_t)M * MI);
    float *hsc = (float *)malloc((size_t)n_sc_mid * sizeof(float));
    float *y_tmp = (float *)malloc((size_t)M * D * sizeof(float));
    if (!xr || !xq || !xsc || !g_out || !u_out || !h || !hr || !hq || !hsc || !y_tmp) {
        free(xr); free(xq); free(xsc); free(g_out); free(u_out);
        free(h); free(hr); free(hq); free(hsc); free(y_tmp);
        return -2;
    }
    for (uint32_t m = 0; m < M; ++m)
        ts_rot_bf16_to_f32(x_bf16 + (size_t)m * x_stride, D, record->rot_in_dim, record->signs_in, xr + (size_t)m * D);
    ts_int8_quantize_batch(xr, M, D, grain, xq, xsc);
    size_t gu_part = (size_t)MI * (D / 128u) * record->gate_up_planes * 28u;
    int rc = hmx_int8_gemm_merge64_sim(xq, xsc, M, D, record->gate_up, MI, record->gate_up_planes, grain, simulate_hmx_shift6, g_out);
    if (rc == 0) rc = hmx_int8_gemm_merge64_sim(xq, xsc, M, D, record->gate_up + gu_part, MI, record->gate_up_planes, grain, simulate_hmx_shift6, u_out);
    if (rc == 0) {
        for (size_t i = 0; i < (size_t)M * MI; ++i) h[i] = ts_silu_f32(g_out[i]) * u_out[i];
        for (uint32_t m = 0; m < M; ++m)
            ts_rot_f32(h + (size_t)m * MI, MI, record->rot_mid_dim, record->signs_mid, hr + (size_t)m * MI);
        ts_int8_quantize_batch(hr, M, MI, grain, hq, hsc);
        rc = hmx_int8_gemm_merge64_sim(hq, hsc, M, MI, record->down, D, record->down_planes, grain, simulate_hmx_shift6, y_tmp);
        if (rc == 0) {
            for (uint32_t m = 0; m < M; ++m)
                memcpy(y_f32 + (size_t)m * y_stride, y_tmp + (size_t)m * D, (size_t)D * sizeof(float));
            if (prof) { prof->npu_experts += 1u; prof->npu_rows += M; }
        }
    }
    free(xr); free(xq); free(xsc); free(g_out); free(u_out);
    free(h); free(hr); free(hq); free(hsc); free(y_tmp);
    return rc;
}

/* Reusable ION staging pool for Method 6 batched execution (allocated lazily only when batch mode is used). */
static uint8_t  *g_b_wgt = NULL;     static int g_b_wgt_rpc = 0;   static size_t g_b_wgt_cap = 0;
static uint16_t *g_b_x   = NULL;     static int g_b_x_rpc   = 0;   static size_t g_b_x_cap   = 0;
static uint16_t *g_b_y   = NULL;     static int g_b_y_rpc   = 0;   static size_t g_b_y_cap   = 0;
static uint8_t  *g_b_sgn = NULL;     static int g_b_sgn_rpc = 0;   static size_t g_b_sgn_cap = 0;
static int32_t  *g_b_tok = NULL;     static int g_b_tok_rpc = 0;   static size_t g_b_tok_cap = 0;
static int32_t  *g_b_dsc = NULL;     static int g_b_dsc_rpc = 0;   static size_t g_b_dsc_cap = 0;
static int32_t  *g_b_st  = NULL;     static int g_b_st_rpc  = 0;
static int g_b_m6_ok = 1;
static int g_b_st_logged = 0;

static void free_batch_ion_pool(void) {
    tf_hmx_free_staging(g_b_wgt, g_b_wgt_rpc); g_b_wgt = NULL; g_b_wgt_rpc = 0; g_b_wgt_cap = 0;
    tf_hmx_free_staging(g_b_x,   g_b_x_rpc);   g_b_x   = NULL; g_b_x_rpc   = 0; g_b_x_cap   = 0;
    tf_hmx_free_staging(g_b_y,   g_b_y_rpc);   g_b_y   = NULL; g_b_y_rpc   = 0; g_b_y_cap   = 0;
    tf_hmx_free_staging(g_b_sgn, g_b_sgn_rpc); g_b_sgn = NULL; g_b_sgn_rpc = 0; g_b_sgn_cap = 0;
    tf_hmx_free_staging(g_b_tok, g_b_tok_rpc); g_b_tok = NULL; g_b_tok_rpc = 0; g_b_tok_cap = 0;
    tf_hmx_free_staging(g_b_dsc, g_b_dsc_rpc); g_b_dsc = NULL; g_b_dsc_rpc = 0; g_b_dsc_cap = 0;
    tf_hmx_free_staging(g_b_st,  g_b_st_rpc);  g_b_st  = NULL; g_b_st_rpc  = 0;
    g_b_m6_ok = 1;
    g_b_st_logged = 0;
}

static int ensure_batch_ion_pool(size_t wgt_cap_want, size_t x_bytes, size_t y_bytes, size_t sgn_bytes, size_t tok_bytes, size_t dsc_bytes) {
    if (wgt_cap_want > g_b_wgt_cap) {
        tf_hmx_free_staging(g_b_wgt, g_b_wgt_rpc);
        g_b_wgt = (uint8_t *)tf_hmx_alloc_staging(wgt_cap_want, &g_b_wgt_rpc);
        if (!g_b_wgt) { g_b_wgt_cap = 0; return -2; }
        g_b_wgt_cap = wgt_cap_want;
    }
    if (x_bytes > g_b_x_cap) {
        tf_hmx_free_staging(g_b_x, g_b_x_rpc);
        g_b_x = (uint16_t *)tf_hmx_alloc_staging(x_bytes, &g_b_x_rpc);
        if (!g_b_x) { g_b_x_cap = 0; return -2; }
        g_b_x_cap = x_bytes;
    }
    if (y_bytes > g_b_y_cap) {
        tf_hmx_free_staging(g_b_y, g_b_y_rpc);
        g_b_y = (uint16_t *)tf_hmx_alloc_staging(y_bytes, &g_b_y_rpc);
        if (!g_b_y) { g_b_y_cap = 0; return -2; }
        g_b_y_cap = y_bytes;
    }
    if (sgn_bytes > g_b_sgn_cap) {
        tf_hmx_free_staging(g_b_sgn, g_b_sgn_rpc);
        g_b_sgn = (uint8_t *)tf_hmx_alloc_staging(sgn_bytes, &g_b_sgn_rpc);
        if (!g_b_sgn) { g_b_sgn_cap = 0; return -2; }
        g_b_sgn_cap = sgn_bytes;
    }
    if (tok_bytes > g_b_tok_cap) {
        tf_hmx_free_staging(g_b_tok, g_b_tok_rpc);
        g_b_tok = (int32_t *)tf_hmx_alloc_staging(tok_bytes, &g_b_tok_rpc);
        if (!g_b_tok) { g_b_tok_cap = 0; return -2; }
        g_b_tok_cap = tok_bytes;
    }
    if (dsc_bytes > g_b_dsc_cap) {
        tf_hmx_free_staging(g_b_dsc, g_b_dsc_rpc);
        g_b_dsc = (int32_t *)tf_hmx_alloc_staging(dsc_bytes, &g_b_dsc_rpc);
        if (!g_b_dsc) { g_b_dsc_cap = 0; return -2; }
        g_b_dsc_cap = dsc_bytes;
    }
    if (!g_b_st) {
        g_b_st = (int32_t *)tf_hmx_alloc_staging(32u, &g_b_st_rpc);
        if (!g_b_st) return -2;
    }
    return 0;
}

int ts_hmx_int8_run_batch_bf16(
    const uint16_t *x_all_bf16,
    uint32_t n_tok,
    const TsHmxBatchExpert *experts,
    uint32_t n_experts,
    uint32_t d_model,
    uint32_t d_ff,
    uint32_t rot_in_dim,
    uint32_t rot_mid_dim,
    const int8_t *signs_in,
    const int8_t *signs_mid,
    TsInt8Grain grain,
    TsHmxInt8PassMode pass_mode,
    int merge64,
    uint16_t *ys_all_bf16,
    TsHmxInt8Prof *prof
) {
    if (!g_hmx_i8_init) {
        if (ts_hmx_int8_init(d_model, d_ff, NULL) != 0) return -1;
    }
    if (!x_all_bf16 || !experts || !ys_all_bf16 || n_tok == 0u || n_experts == 0u) return -1;

    /* Host simulation fallback when DSP is disabled or Method 6 is unavailable */
    if (!g_hmx_i8_try_dsp || !tf_hmx_ready() || !g_b_m6_ok) {
        for (uint32_t e = 0u; e < n_experts; ++e) {
            const TsHmxBatchExpert *ex = &experts[e];
            if (!merge64) {
                int rc = ts_hmx_int8_run_expert_grouped_bf16(
                    x_all_bf16, ex->pairs_xy, ex->M, ex->record, ex->planes,
                    d_model, d_ff, rot_in_dim, rot_mid_dim, signs_in, signs_mid,
                    grain, pass_mode, ys_all_bf16, prof);
                if (rc != 0) return rc;
            } else {
                uint16_t *gx = (uint16_t *)malloc((size_t)ex->M * d_model * sizeof(uint16_t));
                float *gy = (float *)malloc((size_t)ex->M * d_model * sizeof(float));
                if (!gx || !gy) { free(gx); free(gy); return -2; }
                for (uint32_t m = 0u; m < ex->M; ++m)
                    memcpy(gx + (size_t)m * d_model, x_all_bf16 + (size_t)ex->pairs_xy[m * 2u] * d_model, (size_t)d_model * 2u);
                size_t gu_b = (size_t)(2u * d_ff) * (d_model / 128u) * ex->planes * 28u;
                TsExpertRecord rec = {
                    .gate_up = ex->record, .down = ex->record + gu_b,
                    .d_model = d_model, .d_ff = d_ff,
                    .gate_up_planes = ex->planes, .down_planes = ex->planes,
                    .rot_in_dim = rot_in_dim, .rot_mid_dim = rot_mid_dim,
                    .signs_in = signs_in, .signs_mid = signs_mid
                };
                int rc = ts_hmx_int8_sim_expert_merge64_f32(gx, ex->M, d_model, &rec, grain, 1, gy, d_model, prof);
                if (rc == 0) {
                    for (uint32_t m = 0u; m < ex->M; ++m) {
                        uint16_t *dst = ys_all_bf16 + (size_t)ex->pairs_xy[m * 2u + 1u] * d_model;
                        for (uint32_t c = 0u; c < d_model; ++c) dst[c] = ts_f32_to_bf16_rne(gy[(size_t)m * d_model + c]);
                    }
                }
                free(gx); free(gy);
                if (rc != 0) return rc;
            }
        }
        return 0;
    }

    /* Configurable batched ION staging pool (default 64 MiB -> ~46 2-plane / ~92 1-plane experts = 1 RPC/layer!) */
    size_t batch_mb = 64u;
    const char *emb = getenv("TF_VK_HMX_INT8_BATCH_MB");
    if (emb) {
        int v = atoi(emb);
        if (v >= 4 && v <= 256) batch_mb = (size_t)v;
    }
    size_t wgt_cap_want = batch_mb * 1024u * 1024u;
    uint32_t total_rows_all = 0u;
    for (uint32_t e = 0u; e < n_experts; ++e) total_rows_all += experts[e].M;

    if (ensure_batch_ion_pool(
            wgt_cap_want,
            (size_t)n_tok * d_model * sizeof(uint16_t),
            (size_t)total_rows_all * d_model * sizeof(uint16_t),
            (size_t)d_model + (size_t)d_ff,
            (size_t)total_rows_all * sizeof(int32_t),
            (size_t)n_experts * 4u * sizeof(int32_t)) != 0) {
        g_b_m6_ok = 0;
        return ts_hmx_int8_run_batch_bf16(x_all_bf16, n_tok, experts, n_experts, d_model, d_ff,
                                          rot_in_dim, rot_mid_dim, signs_in, signs_mid, grain, pass_mode, merge64, ys_all_bf16, prof);
    }

    uint64_t ts0 = prof ? hmx_now_ns() : 0;
    memcpy(g_b_x, x_all_bf16, (size_t)n_tok * d_model * sizeof(uint16_t));
    memset(g_b_sgn, 1, (size_t)d_model + (size_t)d_ff);
    if (signs_in && rot_in_dim > 0u) {
        size_t n_in = (rot_in_dim <= d_model) ? (size_t)rot_in_dim : (size_t)d_model;
        memcpy(g_b_sgn, signs_in, n_in);
    }
    if (signs_mid && rot_mid_dim > 0u) {
        size_t n_mid = (rot_mid_dim <= d_ff) ? (size_t)rot_mid_dim : (size_t)d_ff;
        memcpy(g_b_sgn + d_model, signs_mid, n_mid);
    }
    if (prof) prof->stage_ns += (hmx_now_ns() - ts0);

    uint32_t flags = (uint32_t)pass_mode | (g_hmx_i8_dsp_force_hvx ? 2u : 0u) | (merge64 ? 4u : 0u);
    uint32_t e_start = 0u;
    while (e_start < n_experts) {
        uint64_t ts1 = prof ? hmx_now_ns() : 0;
        size_t w_off = 0u;
        uint32_t r_off = 0u;
        uint32_t e_end = e_start;
        while (e_end < n_experts) {
            const TsHmxBatchExpert *ex = &experts[e_end];
            size_t gu_b = (size_t)(2u * d_ff) * (d_model / 128u) * ex->planes * 28u;
            size_t dn_b = (size_t)d_model * (d_ff / 128u) * ex->planes * 28u;
            size_t rec_b = gu_b + dn_b;
            size_t aligned_off = (w_off + 127u) & ~((size_t)127u);
            if (e_end > e_start && aligned_off + rec_b > g_b_wgt_cap) break;
            if (aligned_off + rec_b > g_b_wgt_cap) return -2;
            memcpy(g_b_wgt + aligned_off, ex->record, rec_b);
            uint32_t bi = e_end - e_start;
            g_b_dsc[bi * 4u + 0u] = (int32_t)aligned_off;
            g_b_dsc[bi * 4u + 1u] = (int32_t)ex->planes;
            g_b_dsc[bi * 4u + 2u] = (int32_t)r_off;
            g_b_dsc[bi * 4u + 3u] = (int32_t)ex->M;
            for (uint32_t m = 0u; m < ex->M; ++m) {
                g_b_tok[r_off + m] = (int32_t)ex->pairs_xy[m * 2u + 0u];
            }
            w_off = aligned_off + rec_b;
            r_off += ex->M;
            e_end++;
        }
        uint32_t n_sub = e_end - e_start;
        uint64_t td0 = prof ? hmx_now_ns() : 0;
        if (prof) prof->stage_ns += (td0 - ts1);

        memset(g_b_st, 0, 32u);
        int rc = tf_hmx_gemm_ts_int8_batch(
            g_b_x, n_tok,
            g_b_sgn, d_model + d_ff,
            g_b_tok, r_off,
            g_b_dsc, n_sub,
            g_b_wgt, w_off,
            g_b_y, g_b_st,
            d_model, d_ff, rot_in_dim, rot_mid_dim, (uint32_t)grain, flags
        );
        uint64_t td1 = prof ? hmx_now_ns() : 0;
        if (rc != 0) {
            g_b_m6_ok = 0;
            fprintf(stderr, "VK_HMX_INT8_BATCH: DSP method 6 unavailable (rc=0x%x; rebuild libhmx_prefill_skel.so); falling back\n", rc);
            return ts_hmx_int8_run_batch_bf16(x_all_bf16, n_tok, experts + e_start, n_experts - e_start, d_model, d_ff,
                                              rot_in_dim, rot_mid_dim, signs_in, signs_mid, grain, pass_mode, merge64, ys_all_bf16, prof);
        }
        if (!g_b_st_logged) {
            g_b_st_logged = 1;
            fprintf(stderr, "HMX_I8_SELFTEST status=%d hmx_tiles=%d hvx_fb_exp=%d merge64=%d\n",
                    g_b_st[0], g_b_st[1], g_b_st[2], merge64);
        }

        /* Scatter BF16 outputs from contiguous batch Y into b_moe_ys_mb */
        uint32_t cur_r = 0u;
        for (uint32_t ei = e_start; ei < e_end; ++ei) {
            const TsHmxBatchExpert *ex = &experts[ei];
            for (uint32_t m = 0u; m < ex->M; ++m) {
                uint32_t out_row = ex->pairs_xy[m * 2u + 1u];
                memcpy(ys_all_bf16 + (size_t)out_row * d_model,
                       g_b_y + (size_t)(cur_r + m) * d_model,
                       (size_t)d_model * sizeof(uint16_t));
            }
            cur_r += ex->M;
        }
        uint64_t ts2 = prof ? hmx_now_ns() : 0;
        if (prof) {
            prof->dsp_sum_ns += (td1 - td0);
            prof->scale_ns += (ts2 - td1);
            prof->dsp_prep_in_kcyc  += (uint64_t)(uint32_t)g_b_st[3];
            prof->dsp_unpack_kcyc   += (uint64_t)(uint32_t)g_b_st[4];
            prof->dsp_hmx_kcyc      += (uint64_t)(uint32_t)g_b_st[5];
            prof->dsp_readout_kcyc  += (uint64_t)(uint32_t)g_b_st[6];
            prof->dsp_prep_mid_kcyc += (uint64_t)(uint32_t)g_b_st[7];
            prof->npu_experts += n_sub;
            prof->npu_rows += r_off;
            prof->rpc_calls += 1u;
            prof->selftest_status = (uint32_t)g_b_st[0];
            prof->zero_copy_ok = (uint32_t)g_hmx_i8_zc;
        }
        e_start = e_end;
    }
    return 0;
}

int ts_hmx_int8_init(uint32_t d_model, uint32_t d_ff, int *out_zero_copy_ok) {
    if (g_hmx_i8_init) {
        if (out_zero_copy_ok) *out_zero_copy_ok = g_hmx_i8_zc;
        return 0;
    }
    if (d_model == 0u || (d_model % 128u) != 0u || d_ff == 0u || (d_ff % 128u) != 0u) return -1;

    /*
     * Backend selection:
     *   TF_VK_HMX_INT8_BACKEND=hmx  -> method 5 real Hexagon v81 HMX int8 path (default when DSP ready)
     *   TF_VK_HMX_INT8_BACKEND=hvx  -> method 5 4-thread HVX vrmpy fallback path
     *   TF_VK_HMX_INT8_BACKEND=sim  -> host bit-exact HMX-uh model
     *   TF_VK_HMX_INT8_DSP_MODE=hvx -> alias to force HVX fallback on method 5
     */
    g_hmx_i8_try_dsp = 1;
    g_hmx_i8_dsp_force_hvx = 0;
    const char *ed = getenv("TF_VK_HMX_INT8_DSP_MODE");
    if (ed && (strcmp(ed, "hvx") == 0 || strcmp(ed, "2") == 0)) {
        g_hmx_i8_dsp_force_hvx = 1;
    }
    const char *eb = getenv("TF_VK_HMX_INT8_BACKEND");
    if (eb) {
        if (strcmp(eb, "sim") == 0) {
            g_hmx_i8_try_dsp = 0;
        } else if (strcmp(eb, "hvx") == 0) {
            g_hmx_i8_try_dsp = 1;
            g_hmx_i8_dsp_force_hvx = 1;
        } else if (strcmp(eb, "hmx") == 0 || strcmp(eb, "dsp") == 0 || strcmp(eb, "auto") == 0) {
            g_hmx_i8_try_dsp = 1;
        }
    }
    if (g_hmx_i8_try_dsp && !tf_hmx_ready()) {
        (void)tf_hmx_init();
    }
    if (!tf_hmx_ready()) g_hmx_i8_try_dsp = 0;

    /*
     * Plumbing check: GPU expert cache buffers (3.6-4.7 GB) exceed the ~1.5-2.2 GB Android ION cap,
     * so we allocate a reusable 2 x 1.38 MiB double-buffered ION staging pool (~2.76 MiB total,
     * < 0.4% of the 780 MiB reading reserve; zero impact on expert cache slots).
     * When VK_KHR_external_memory_fd + fastrpc_mmap support is present on device, zero-copy can
     * bypass this copy; until verified on S26 SELinux/SMMU, default safely to staged mode (zc=0).
     */
    size_t max_rec = ((size_t)(2u * d_ff) * (d_model / 128u) + (size_t)d_model * (d_ff / 128u)) * 56u;
    max_rec = (max_rec + 4095u) & ~((size_t)4095u);
    g_stage_rec[0] = (uint8_t *)tf_hmx_alloc_staging(max_rec, &g_stage_rec_rpc[0]);
    g_stage_rec[1] = (uint8_t *)tf_hmx_alloc_staging(max_rec, &g_stage_rec_rpc[1]);
    if (!g_stage_rec[0] || !g_stage_rec[1]) {
        ts_hmx_int8_shutdown();
        return -2;
    }
    g_stage_rec_bytes = max_rec;
    g_hmx_i8_zc = 0;
    g_hmx_i8_dsp_fallback_logged = 0;
    g_hmx_i8_init = 1;
    if (out_zero_copy_ok) *out_zero_copy_ok = g_hmx_i8_zc;
    return 0;
}

void ts_hmx_int8_shutdown(void) {
    free_batch_ion_pool();
    tf_hmx_free_staging(g_stage_rec[0], g_stage_rec_rpc[0]); g_stage_rec[0] = NULL; g_stage_rec_rpc[0] = 0;
    tf_hmx_free_staging(g_stage_rec[1], g_stage_rec_rpc[1]); g_stage_rec[1] = NULL; g_stage_rec_rpc[1] = 0;
    tf_hmx_free_staging(g_dsp_a_i8, g_dsp_a_i8_rpc); g_dsp_a_i8 = NULL; g_dsp_a_i8_rpc = 0;
    tf_hmx_free_staging(g_dsp_a_sc, g_dsp_a_sc_rpc); g_dsp_a_sc = NULL; g_dsp_a_sc_rpc = 0;
    tf_hmx_free_staging(g_dsp_c_f32, g_dsp_c_f32_rpc); g_dsp_c_f32 = NULL; g_dsp_c_f32_rpc = 0;
    free(g_gather_x); g_gather_x = NULL;
    free(g_gather_y); g_gather_y = NULL;
    g_stage_rec_bytes = 0;
    g_gather_cap_m = 0;
    g_dsp_cap_m = 0;
    g_hmx_i8_try_dsp = 0;
    g_hmx_i8_init = 0;
}

int ts_hmx_int8_run_expert_grouped_bf16(
    const uint16_t *x_all_bf16,
    const uint32_t *pairs_xy,
    uint32_t M,
    const uint8_t *record,
    uint32_t planes,
    uint32_t d_model,
    uint32_t d_ff,
    uint32_t rot_in_dim,
    uint32_t rot_mid_dim,
    const int8_t *signs_in,
    const int8_t *signs_mid,
    TsInt8Grain grain,
    TsHmxInt8PassMode pass_mode,
    uint16_t *ys_all_bf16,
    TsHmxInt8Prof *prof
) {
    if (!g_hmx_i8_init) {
        if (ts_hmx_int8_init(d_model, d_ff, NULL) != 0) return -1;
    }
    if (!x_all_bf16 || !pairs_xy || !record || !ys_all_bf16 || M == 0u) return -1;
    if (planes != 1u && planes != 2u) return -1;

    if (M > g_gather_cap_m) {
        uint16_t *nx = (uint16_t *)realloc(g_gather_x, (size_t)M * d_model * sizeof(uint16_t));
        float *ny = (float *)realloc(g_gather_y, (size_t)M * d_model * sizeof(float));
        if (!nx || !ny) {
            if (nx) g_gather_x = nx;
            if (ny) g_gather_y = ny;
            return -2;
        }
        g_gather_x = nx;
        g_gather_y = ny;
        g_gather_cap_m = M;
    }

    size_t gu_bytes = (size_t)(2u * d_ff) * (d_model / 128u) * planes * 28u;
    size_t dn_bytes = (size_t)d_model * (d_ff / 128u) * planes * 28u;
    size_t rec_bytes = gu_bytes + dn_bytes;
    if (rec_bytes > g_stage_rec_bytes) return -1;

    /* Stage expert record into double-buffered staging slot + gather M token inputs */
    uint64_t ts0 = prof ? hmx_now_ns() : 0;
    const uint8_t *use_rec = record;
    if (!g_hmx_i8_zc) {
        uint8_t *dst = g_stage_rec[g_stage_toggle & 1u];
        g_stage_toggle++;
        memcpy(dst, record, rec_bytes);
        use_rec = dst;
    }
    for (uint32_t m = 0; m < M; ++m) {
        uint32_t tok_idx = pairs_xy[m * 2u + 0u];
        memcpy(g_gather_x + (size_t)m * d_model, x_all_bf16 + (size_t)tok_idx * d_model, (size_t)d_model * sizeof(uint16_t));
    }
    if (prof) {
        prof->stage_ns += (hmx_now_ns() - ts0);
        prof->zero_copy_ok = (uint32_t)g_hmx_i8_zc;
    }

    TsExpertRecord rec = {
        .gate_up = use_rec,
        .down = use_rec + gu_bytes,
        .d_model = d_model,
        .d_ff = d_ff,
        .gate_up_planes = planes,
        .down_planes = planes,
        .rot_in_dim = rot_in_dim,
        .rot_mid_dim = rot_mid_dim,
        .signs_in = signs_in,
        .signs_mid = signs_mid
    };

    int rc = run_expert_dsp_or_sim(g_gather_x, M, &rec, grain, pass_mode, g_gather_y, prof);
    if (rc != 0) return rc;

    /* Scatter BF16 results into b_moe_ys_mb[out_row_idx * d_model ..] */
    uint64_t ts1 = prof ? hmx_now_ns() : 0;
    for (uint32_t m = 0; m < M; ++m) {
        uint32_t out_row = pairs_xy[m * 2u + 1u];
        uint16_t *dst = ys_all_bf16 + (size_t)out_row * d_model;
        const float *src = g_gather_y + (size_t)m * d_model;
        for (uint32_t c = 0; c < d_model; ++c) dst[c] = ts_f32_to_bf16_rne(src[c]);
    }
    if (prof) prof->scale_ns += (hmx_now_ns() - ts1);
    return 0;
}
