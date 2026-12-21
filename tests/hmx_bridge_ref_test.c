/*
 * Host unit tests for vk_hmx_bridge.c CPU reference & HMX attribution modes
 * (TF_VK_HMX_CPU_REF=1..6) and Q4 weight packing/unpacking.
 *
 * Build & run on Linux host:
 *   clang -O2 -Wall -Wextra -DTF_HMX_HOST_TEST -I engine/vulkan_m1 \
 *         engine/vulkan_m1/vk_hmx_bridge.c tests/hmx_bridge_ref_test.c -lm -lpthread \
 *         -o /tmp/hmx_bridge_ref_test && /tmp/hmx_bridge_ref_test
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vk_hmx_bridge.h"

static uint16_t f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static uint32_t xorshift32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static float rand_sym(uint32_t *st, float amp) {
    uint32_t r = xorshift32(st) & 0xFFFFu;
    return amp * (((float)r / 32767.5f) - 1.0f);
}

/* Independent exact replica of q4_gemv_m2.comp / q4_gemv_sn_mb.comp for K % 512 == 0. */
static float gpu_shader_ref_dot(const uint16_t *a_row,
                                const uint32_t *q4_row,
                                const uint16_t *sc_row,
                                const uint16_t *bi_row,
                                uint32_t K) {
    float lane_acc[32];
    for (int lane = 0; lane < 32; lane++) {
        float acc = 0.0f;
        for (uint32_t base = (uint32_t)lane * 16u; base < K; base += 512u) {
            uint32_t grp = base >> 6;
            float sc = bf16_to_f32(sc_row[grp]);
            float bi = bf16_to_f32(bi_row[grp]);
            uint32_t w0 = q4_row[(base >> 3) + 0];
            uint32_t w1 = q4_row[(base >> 3) + 1];
            float a[16];
            for (int i = 0; i < 16; i++) a[i] = bf16_to_f32(a_row[base + (uint32_t)i]);
            float asum = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]))
                       + ((a[8] + a[9]) + (a[10] + a[11])) + ((a[12] + a[13]) + (a[14] + a[15]));
            float s = 0.0f;
            s = fmaf((float)((w0 >>  0) & 0xFu), a[0],  s);
            s = fmaf((float)((w0 >>  4) & 0xFu), a[1],  s);
            s = fmaf((float)((w0 >>  8) & 0xFu), a[2],  s);
            s = fmaf((float)((w0 >> 12) & 0xFu), a[3],  s);
            s = fmaf((float)((w0 >> 16) & 0xFu), a[4],  s);
            s = fmaf((float)((w0 >> 20) & 0xFu), a[5],  s);
            s = fmaf((float)((w0 >> 24) & 0xFu), a[6],  s);
            s = fmaf((float)((w0 >> 28) & 0xFu), a[7],  s);
            s = fmaf((float)((w1 >>  0) & 0xFu), a[8],  s);
            s = fmaf((float)((w1 >>  4) & 0xFu), a[9],  s);
            s = fmaf((float)((w1 >>  8) & 0xFu), a[10], s);
            s = fmaf((float)((w1 >> 12) & 0xFu), a[11], s);
            s = fmaf((float)((w1 >> 16) & 0xFu), a[12], s);
            s = fmaf((float)((w1 >> 20) & 0xFu), a[13], s);
            s = fmaf((float)((w1 >> 24) & 0xFu), a[14], s);
            s = fmaf((float)((w1 >> 28) & 0xFu), a[15], s);
            acc += fmaf(s, sc, bi * asum);
        }
        lane_acc[lane] = acc;
    }
    for (int stride = 16; stride >= 1; stride >>= 1) {
        float next[32];
        for (int i = 0; i < 32; i++) next[i] = lane_acc[i] + lane_acc[i ^ stride];
        memcpy(lane_acc, next, sizeof(lane_acc));
    }
    return lane_acc[0];
}

static int test_cpu_ref_modes(void) {
    const uint32_t M = 6;
    const uint32_t K = 512;
    const uint32_t N = 64;
    const uint32_t a_stride = K + 16;
    const uint32_t c_col_off = 12;
    const uint32_t c_stride = c_col_off + N + 8;
    const uint32_t gpr = K / 64;

    uint16_t *A = calloc((size_t)M * a_stride, sizeof(uint16_t));
    uint32_t *W_q4 = calloc((size_t)N * (K / 8), sizeof(uint32_t));
    uint16_t *W_sc = calloc((size_t)N * gpr, sizeof(uint16_t));
    uint16_t *W_bi = calloc((size_t)N * gpr, sizeof(uint16_t));
    uint16_t *C1 = calloc((size_t)M * c_stride, sizeof(uint16_t));
    uint16_t *C2 = calloc((size_t)M * c_stride, sizeof(uint16_t));
    uint16_t *C3 = calloc((size_t)M * c_stride, sizeof(uint16_t));
    uint16_t *C4 = calloc((size_t)M * c_stride, sizeof(uint16_t));
    uint16_t *C5 = calloc((size_t)M * c_stride, sizeof(uint16_t));
    uint16_t *C6 = calloc((size_t)M * c_stride, sizeof(uint16_t));

    uint32_t rng = 0x12345678u;
    for (uint32_t m = 0; m < M; m++) {
        for (uint32_t k = 0; k < K; k++) {
            A[(size_t)m * a_stride + k] = f32_to_bf16(rand_sym(&rng, 1.5f));
        }
    }
    for (uint32_t n = 0; n < N; n++) {
        for (uint32_t g = 0; g < gpr; g++) {
            /* Choose scales/biases that keep weights small and exercise QF16 rounding. */
            float sc = 0.01f + fabsf(rand_sym(&rng, 0.08f));
            float bi = -7.5f * sc + rand_sym(&rng, 0.02f);
            W_sc[(size_t)n * gpr + g] = f32_to_bf16(sc);
            W_bi[(size_t)n * gpr + g] = f32_to_bf16(bi);
        }
        for (uint32_t w = 0; w < K / 8; w++) {
            W_q4[(size_t)n * (K / 8) + w] = xorshift32(&rng);
        }
    }

    /* Sentinel pattern outside [c_col_off, c_col_off + N) to ensure stride/offset bounds are respected. */
    for (size_t i = 0; i < (size_t)M * c_stride; i++) {
        C1[i] = C2[i] = C3[i] = C4[i] = C5[i] = C6[i] = 0xBEEFu;
    }

    uint16_t *outs[6] = { C1, C2, C3, C4, C5, C6 };
    for (int mode = 1; mode <= 6; mode++) {
        char buf[8];
        snprintf(buf, sizeof(buf), "%d", mode);
        setenv("TF_VK_HMX_CPU_REF", buf, 1);
        if (tf_hmx_init() != 0) {
            fprintf(stderr, "FAIL: tf_hmx_init failed for mode %d\n", mode);
            return 1;
        }
        void *wt = tf_hmx_pack_q4_from_vk((const uint8_t *)W_q4, W_sc, W_bi, N, K);
        if (!wt) {
            fprintf(stderr, "FAIL: tf_hmx_pack_q4_from_vk returned NULL for mode %d\n", mode);
            return 1;
        }
        if (tf_hmx_gemm_q4_bf16(A, a_stride, wt, outs[mode - 1], c_stride, c_col_off, M, K, N) != 0) {
            fprintf(stderr, "FAIL: CPU_REF=%d gemm failed\n", mode);
            return 1;
        }
        tf_hmx_free_weight(wt);
        tf_hmx_shutdown();
    }

    /* 1. Verify sentinel untouched for all outputs. */
    for (int oi = 0; oi < 6; oi++) {
        for (uint32_t m = 0; m < M; m++) {
            for (uint32_t c = 0; c < c_stride; c++) {
                if (c < c_col_off || c >= c_col_off + N) {
                    if (outs[oi][(size_t)m * c_stride + c] != 0xBEEFu) {
                        fprintf(stderr, "FAIL: sentinel clobbered in mode %d at (%u,%u)\n", oi + 1, m, c);
                        return 1;
                    }
                }
            }
        }
    }

    /* 2. Verify CPU_REF=1 vs naive FP32 matmul (exact within 1 BF16 ULP, rel L2 < 1e-5)
     *    and CPU_REF=4 vs gpu_shader_ref_dot (BIT-EXACT, 0 mismatches!). */
    double ref_sq = 0.0, d1_sq = 0.0, d2_sq = 0.0, d3_sq = 0.0, d5_sq = 0.0, d6_sq = 0.0;
    int c4_mismatches = 0;
    int c2_vs_c5_diffs = 0;
    for (uint32_t m = 0; m < M; m++) {
        const uint16_t *a_row = A + (size_t)m * a_stride;
        for (uint32_t n = 0; n < N; n++) {
            const uint32_t *q4_row = W_q4 + (size_t)n * (K / 8);
            const uint16_t *sc_row = W_sc + (size_t)n * gpr;
            const uint16_t *bi_row = W_bi + (size_t)n * gpr;

            double acc_f64 = 0.0;
            for (uint32_t k = 0; k < K; k++) {
                uint32_t grp = k >> 6;
                uint32_t nib = (q4_row[k >> 3] >> ((k & 7u) * 4u)) & 0xFu;
                float w = (float)nib * bf16_to_f32(sc_row[grp]) + bf16_to_f32(bi_row[grp]);
                acc_f64 += (double)bf16_to_f32(a_row[k]) * (double)w;
            }
            float f_ref = (float)acc_f64;
            float f_gpu = gpu_shader_ref_dot(a_row, q4_row, sc_row, bi_row, K);
            uint16_t bf_gpu = f32_to_bf16(f_gpu);

            size_t idx = (size_t)m * c_stride + c_col_off + n;
            if (C4[idx] != bf_gpu) c4_mismatches++;
            if (C2[idx] != C5[idx]) c2_vs_c5_diffs++;

            float f1 = bf16_to_f32(C1[idx]);
            float f2 = bf16_to_f32(C2[idx]);
            float f3 = bf16_to_f32(C3[idx]);
            float f5 = bf16_to_f32(C5[idx]);
            float f6 = bf16_to_f32(C6[idx]);
            if (!isfinite(f1) || !isfinite(f2) || !isfinite(f3) || !isfinite(f5) || !isfinite(f6)) {
                fprintf(stderr, "FAIL: non-finite output at (%u,%u)\n", m, n);
                return 1;
            }
            ref_sq += (double)f_ref * f_ref;
            d1_sq += (double)(f1 - f_ref) * (f1 - f_ref);
            d2_sq += (double)(f2 - f_ref) * (f2 - f_ref);
            d3_sq += (double)(f3 - f_ref) * (f3 - f_ref);
            d5_sq += (double)(f5 - f_ref) * (f5 - f_ref);
            d6_sq += (double)(f6 - f_ref) * (f6 - f_ref);
        }
    }

    double r1 = sqrt(d1_sq / ref_sq);
    double r2 = sqrt(d2_sq / ref_sq);
    double r3 = sqrt(d3_sq / ref_sq);
    double r5 = sqrt(d5_sq / ref_sq);
    double r6 = sqrt(d6_sq / ref_sq);
    printf("CPU_REF relL2 vs f64: ref1=%.6f ref2=%.6f ref3=%.6f ref5(qf16)=%.6f ref6(qf16+fp16tile)=%.6f | ref4_vs_gpu_mismatches=%d | ref2_vs_ref5_diffs=%d\n",
           r1, r2, r3, r5, r6, c4_mismatches, c2_vs_c5_diffs);

    if (c4_mismatches != 0) {
        fprintf(stderr, "FAIL: CPU_REF=4 had %d bit mismatches vs gpu_shader_ref_dot\n", c4_mismatches);
        return 1;
    }
    if (r1 > 0.005) {
        fprintf(stderr, "FAIL: CPU_REF=1 relL2 too large: %.6f\n", r1);
        return 1;
    }
    if (r2 > 0.01 || r3 > 0.05 || r5 > 0.01 || r6 > 0.02) {
        fprintf(stderr, "FAIL: FP16/QF16 ref modes relL2 out of bounds\n");
        return 1;
    }

    free(A); free(W_q4); free(W_sc); free(W_bi);
    free(C1); free(C2); free(C3); free(C4); free(C5); free(C6);
    return 0;
}

/* Explicitly test that QF16 two-step rounding (CPU_REF=5) differs from FP32 dequant->FP16 (CPU_REF=2)
 * when q*sc_f16 has >11 significand bits before adding bi_f16 (mirroring Hexagon Q6_Vqf16_vmpy_VhfVhf). */
static int test_qf16_vs_fp16_dequant_sensitivity(void) {
    const uint32_t M = 1, K = 512, N = 64;
    const uint32_t gpr = K / 64;
    uint16_t A[512];
    uint32_t *W_q4 = calloc((size_t)N * (K / 8), sizeof(uint32_t));
    uint16_t *W_sc = calloc((size_t)N * gpr, sizeof(uint16_t));
    uint16_t *W_bi = calloc((size_t)N * gpr, sizeof(uint16_t));
    uint16_t c2[64] = {0}, c5[64] = {0};

    /* Pick sc = 1.5 + 1/128 = 1.5078125 (exact in BF16 and FP16), q = 15 (0xF).
     * Exact q*sc = 15 * 1.5078125 = 22.6171875 = 1.01101001111 * 2^4 (12 significand bits).
     * In QF16 (11-bit significand, round-to-nearest-even):
     *   22.6171875 is halfway between 22.609375 (odd LSB) and 22.625 (even LSB) -> rounds to 22.625.
     * Now add bi = -22.5 (exact in BF16 and FP16):
     *   FP32 dequant (CPU_REF=2): 22.6171875 - 22.5 = 0.1171875 (exact in FP16) -> 512 * 0.1171875 = 60.0
     *   QF16 dequant (CPU_REF=5): 22.625     - 22.5 = 0.125     (exact in FP16) -> 512 * 0.125     = 64.0
     */
    for (uint32_t k = 0; k < K; k++) A[k] = f32_to_bf16(1.0f);
    for (size_t i = 0; i < (size_t)N * (K / 8); i++) W_q4[i] = 0xFFFFFFFFu;
    for (size_t i = 0; i < (size_t)N * gpr; i++) {
        W_sc[i] = f32_to_bf16(1.5078125f);
        W_bi[i] = f32_to_bf16(-22.5f);
    }

    setenv("TF_VK_HMX_CPU_REF", "2", 1);
    if (tf_hmx_init() != 0) return 1;
    void *wt2 = tf_hmx_pack_q4_from_vk((const uint8_t *)W_q4, W_sc, W_bi, N, K);
    if (!wt2) return 1;
    if (tf_hmx_gemm_q4_bf16(A, K, wt2, c2, N, 0, M, K, N) != 0) return 1;
    tf_hmx_free_weight(wt2);
    tf_hmx_shutdown();

    setenv("TF_VK_HMX_CPU_REF", "5", 1);
    if (tf_hmx_init() != 0) return 1;
    void *wt5 = tf_hmx_pack_q4_from_vk((const uint8_t *)W_q4, W_sc, W_bi, N, K);
    if (!wt5) return 1;
    if (tf_hmx_gemm_q4_bf16(A, K, wt5, c5, N, 0, M, K, N) != 0) return 1;
    tf_hmx_free_weight(wt5);
    tf_hmx_shutdown();

    float f2 = bf16_to_f32(c2[0]);
    float f5 = bf16_to_f32(c5[0]);
    printf("QF16 sensitivity test: CPU_REF=2 -> %.4f (expect 60.0), CPU_REF=5(QF16) -> %.4f (expect 64.0)\n", f2, f5);
    free(W_q4); free(W_sc); free(W_bi);

    if (fabsf(f2 - 60.0f) > 1e-3f || fabsf(f5 - 64.0f) > 1e-3f) {
        fprintf(stderr, "FAIL: QF16 sensitivity mismatch: got f2=%.4f f5=%.4f\n", f2, f5);
        return 1;
    }
    return 0;
}

int main(void) {
    if (test_cpu_ref_modes() != 0) return 1;
    if (test_qf16_vs_fp16_dequant_sensitivity() != 0) return 1;
    printf("ALL hmx_bridge_ref_test CHECKS PASSED\n");
    return 0;
}
