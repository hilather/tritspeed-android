/*
 * Host unit tests for neon/npu-exact-opts bridge additions:
 *   1. tf_hmx_pack_q4_concat_from_vk bit-exact match vs concatenated individual packs
 *   2. tf_hmx_packed_bytes accounting & reset on shutdown
 *   3. Fused vs separate vs tf_hmx_gemm_q4_bf16_list bit-exact GEMM output
 *   4. Multi-threaded (4T) vs 1T BF16<->FP16 conversion & strided copy bit-exactness
 *
 * Build & run:
 *   clang -O2 -DTF_HMX_HOST_TEST -I engine/vulkan_m1 \
 *         engine/vulkan_m1/vk_hmx_bridge.c tests/hmx_exact_opts_test.c -lm -lpthread \
 *         -o /tmp/hmx_exact_opts_test && /tmp/hmx_exact_opts_test
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vk_hmx_bridge.h"

extern void tf_hmx_host_test_cvt(int op, uint16_t *dst, const uint16_t *src,
                                 uint32_t ds, uint32_t ss, uint32_t rows, uint32_t cols);

static uint32_t xorshift32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static uint16_t f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static float rand_sym(uint32_t *st, float amp) {
    return amp * (((float)(xorshift32(st) & 0xFFFFu) / 32767.5f) - 1.0f);
}

static int test_fused_pack_and_list_gemm(void) {
    const uint32_t M = 20;
    const uint32_t K = 512;
    const uint32_t N0 = 128, N1 = 64, N2 = 64;
    const uint32_t Ntot = N0 + N1 + N2;
    const uint32_t gpr = K / 64;
    const uint32_t a_stride = K + 64;
    const uint32_t c_stride = Ntot + 64;

    uint16_t *A = calloc((size_t)M * a_stride, sizeof(uint16_t));
    uint8_t *W0 = calloc((size_t)N0 * (K / 2), 1);
    uint8_t *W1 = calloc((size_t)N1 * (K / 2), 1);
    uint8_t *W2 = calloc((size_t)N2 * (K / 2), 1);
    uint16_t *S0 = calloc((size_t)N0 * gpr, sizeof(uint16_t));
    uint16_t *S1 = calloc((size_t)N1 * gpr, sizeof(uint16_t));
    uint16_t *S2 = calloc((size_t)N2 * gpr, sizeof(uint16_t));
    uint16_t *B0 = calloc((size_t)N0 * gpr, sizeof(uint16_t));
    uint16_t *B1 = calloc((size_t)N1 * gpr, sizeof(uint16_t));
    uint16_t *B2 = calloc((size_t)N2 * gpr, sizeof(uint16_t));

    uint32_t rng = 0xCAFEBABEu;
    for (uint32_t m = 0; m < M; m++)
        for (uint32_t k = 0; k < K; k++)
            A[(size_t)m * a_stride + k] = f32_to_bf16(rand_sym(&rng, 2.0f));

    uint8_t *ws[3] = { W0, W1, W2 };
    uint16_t *ss[3] = { S0, S1, S2 };
    uint16_t *bs[3] = { B0, B1, B2 };
    uint32_t ns[3] = { N0, N1, N2 };
    for (int p = 0; p < 3; p++) {
        for (size_t i = 0; i < (size_t)ns[p] * (K / 2); i++) ws[p][i] = (uint8_t)(xorshift32(&rng) & 0xFFu);
        for (size_t i = 0; i < (size_t)ns[p] * gpr; i++) {
            float sc = 0.005f + fabsf(rand_sym(&rng, 0.05f));
            ss[p][i] = f32_to_bf16(sc);
            bs[p][i] = f32_to_bf16(-7.5f * sc + rand_sym(&rng, 0.01f));
        }
    }

    setenv("TF_VK_HMX_CPU_REF", "2", 1);
    if (tf_hmx_init() != 0) return 1;

    void *p0 = tf_hmx_pack_q4_from_vk(W0, S0, B0, N0, K);
    void *p1 = tf_hmx_pack_q4_from_vk(W1, S1, B1, N1, K);
    void *p2 = tf_hmx_pack_q4_from_vk(W2, S2, B2, N2, K);
    const uint8_t *const w_ptrs[3] = { W0, W1, W2 };
    const uint16_t *const s_ptrs[3] = { S0, S1, S2 };
    const uint16_t *const b_ptrs[3] = { B0, B1, B2 };
    void *pfused = tf_hmx_pack_q4_concat_from_vk(w_ptrs, s_ptrs, b_ptrs, ns, 3, K);
    if (!p0 || !p1 || !p2 || !pfused) {
        fprintf(stderr, "FAIL: pack returned NULL\n");
        return 1;
    }

    size_t sz0 = tf_hmx_q4_bytes(N0, K);
    size_t sz1 = tf_hmx_q4_bytes(N1, K);
    size_t sz2 = tf_hmx_q4_bytes(N2, K);
    size_t sztot = tf_hmx_q4_bytes(Ntot, K);
    if (sz0 + sz1 + sz2 != sztot || tf_hmx_packed_bytes() != 2u * sztot) {
        fprintf(stderr, "FAIL: packed_bytes mismatch: got %zu expect %zu\n", tf_hmx_packed_bytes(), 2u * sztot);
        return 1;
    }
    if (memcmp(pfused, p0, sz0) != 0 ||
        memcmp((const uint8_t *)pfused + sz0, p1, sz1) != 0 ||
        memcmp((const uint8_t *)pfused + sz0 + sz1, p2, sz2) != 0) {
        fprintf(stderr, "FAIL: fused pack bytes differ from concatenated individual packs\n");
        return 1;
    }

    uint16_t *C_sep = calloc((size_t)M * c_stride, sizeof(uint16_t));
    uint16_t *C_fus = calloc((size_t)M * c_stride, sizeof(uint16_t));
    uint16_t *C_lst = calloc((size_t)M * c_stride, sizeof(uint16_t));

    if (tf_hmx_gemm_q4_bf16(A, a_stride, p0, C_sep, c_stride, 0, M, K, N0) != 0) return 1;
    if (tf_hmx_gemm_q4_bf16(A, a_stride, p1, C_sep, c_stride, N0, M, K, N1) != 0) return 1;
    if (tf_hmx_gemm_q4_bf16(A, a_stride, p2, C_sep, c_stride, N0 + N1, M, K, N2) != 0) return 1;

    if (tf_hmx_gemm_q4_bf16(A, a_stride, pfused, C_fus, c_stride, 0, M, K, Ntot) != 0) return 1;

    const void *const b_list[3] = { p0, p1, p2 };
    const uint32_t offs[3] = { 0, N0, N0 + N1 };
    if (tf_hmx_gemm_q4_bf16_list(A, a_stride, b_list, ns, offs, 3, C_lst, c_stride, M, K) != 0) return 1;

    if (memcmp(C_sep, C_fus, (size_t)M * c_stride * 2u) != 0) {
        fprintf(stderr, "FAIL: fused GEMM output differs from separate GEMM calls\n");
        return 1;
    }
    if (memcmp(C_sep, C_lst, (size_t)M * c_stride * 2u) != 0) {
        fprintf(stderr, "FAIL: list GEMM output differs from separate GEMM calls\n");
        return 1;
    }

    tf_hmx_free_weight(p0);
    tf_hmx_free_weight(p1);
    tf_hmx_free_weight(p2);
    tf_hmx_free_weight(pfused);
    tf_hmx_shutdown();
    if (tf_hmx_packed_bytes() != 0) {
        fprintf(stderr, "FAIL: packed_bytes not reset on shutdown\n");
        return 1;
    }

    free(A); free(W0); free(W1); free(W2);
    free(S0); free(S1); free(S2); free(B0); free(B1); free(B2);
    free(C_sep); free(C_fus); free(C_lst);
    printf("PASS: fused pack + list GEMM bit-exact + packed_bytes accounting\n");
    return 0;
}

static int test_mt_conversion_bit_exact(void) {
    const uint32_t rows = 131; /* prime row count >= 16 to exercise uneven thread splits */
    const uint32_t cols = 512;
    const uint32_t src_stride = cols + 32;
    const uint32_t dst_stride = cols + 64;

    uint16_t *src = calloc((size_t)rows * src_stride, sizeof(uint16_t));
    uint16_t *fp16_1t = calloc((size_t)rows * dst_stride, sizeof(uint16_t));
    uint16_t *fp16_4t = calloc((size_t)rows * dst_stride, sizeof(uint16_t));
    uint16_t *bf16_1t = calloc((size_t)rows * src_stride, sizeof(uint16_t));
    uint16_t *bf16_4t = calloc((size_t)rows * src_stride, sizeof(uint16_t));
    uint16_t *cp_1t = calloc((size_t)rows * dst_stride, sizeof(uint16_t));
    uint16_t *cp_4t = calloc((size_t)rows * dst_stride, sizeof(uint16_t));

    uint32_t rng = 0xDEADBEEFu;
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t c = 0; c < cols; c++) {
            float v = (c == 0) ? 0.0f : (c == 1 ? -0.0f : rand_sym(&rng, 100.0f));
            src[(size_t)r * src_stride + c] = f32_to_bf16(v);
        }
    }

    setenv("TF_VK_HMX_CVT_THREADS", "1", 1);
    if (tf_hmx_init() != 0) return 1;
    tf_hmx_host_test_cvt(1, fp16_1t, src, dst_stride, src_stride, rows, cols);
    tf_hmx_host_test_cvt(2, bf16_1t, fp16_1t, src_stride, dst_stride, rows, cols);
    tf_hmx_host_test_cvt(3, cp_1t, src, dst_stride, src_stride, rows, cols);
    tf_hmx_shutdown();

    setenv("TF_VK_HMX_CVT_THREADS", "4", 1);
    if (tf_hmx_init() != 0) return 1;
    tf_hmx_host_test_cvt(1, fp16_4t, src, dst_stride, src_stride, rows, cols);
    tf_hmx_host_test_cvt(2, bf16_4t, fp16_4t, src_stride, dst_stride, rows, cols);
    tf_hmx_host_test_cvt(3, cp_4t, src, dst_stride, src_stride, rows, cols);
    tf_hmx_shutdown();

    if (memcmp(fp16_1t, fp16_4t, (size_t)rows * dst_stride * 2u) != 0 ||
        memcmp(bf16_1t, bf16_4t, (size_t)rows * src_stride * 2u) != 0 ||
        memcmp(cp_1t, cp_4t, (size_t)rows * dst_stride * 2u) != 0) {
        fprintf(stderr, "FAIL: 4T conversion/copy differs from 1T\n");
        return 1;
    }

    free(src); free(fp16_1t); free(fp16_4t);
    free(bf16_1t); free(bf16_4t); free(cp_1t); free(cp_4t);
    printf("PASS: 4T vs 1T BF16<->FP16 conversion & strided copy bit-exact\n");
    return 0;
}

int main(void) {
    if (test_fused_pack_and_list_gemm() != 0) return 1;
    if (test_mt_conversion_bit_exact() != 0) return 1;
    printf("ALL hmx_exact_opts_test CHECKS PASSED\n");
    return 0;
}
