/*
 * Host unit test for HMX reserve-release:
 *   1. Bit-identity of multi-threaded packing (1T vs 4T vs 8T) across Qwen4 matrix shapes.
 *   2. Release (tf_hmx_free_weight + tf_hmx_free_scratch) + re-pack cycle bit-identity
 *      for both packed bytes and CPU_REF GEMM outputs, plus g_nwrecs cleanup across cycles.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vk_hmx_bridge.h"

static uint32_t g_rng = 0x12345678u;
static uint32_t xorshift32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}

static uint16_t make_bf16(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    return (uint16_t)(u >> 16);
}

static void fill_q4_mat(uint8_t *w, uint16_t *sc, uint16_t *bi, uint32_t n_out, uint32_t k_in) {
    size_t w_bytes = (size_t)n_out * (k_in / 2u);
    size_t ng = (size_t)n_out * (k_in / 64u);
    for (size_t i = 0; i < w_bytes; i++) {
        w[i] = (uint8_t)(xorshift32() & 0xFFu);
    }
    for (size_t i = 0; i < ng; i++) {
        float s = 0.002f + (float)(xorshift32() & 0xFFu) * 0.0002f;
        float b = -0.25f + (float)(xorshift32() & 0xFFu) * 0.002f;
        sc[i] = make_bf16(s);
        bi[i] = make_bf16(b);
    }
}

static int test_mt_pack_bit_exact(uint32_t n_out, uint32_t k_in) {
    size_t w_bytes = (size_t)n_out * (k_in / 2u);
    size_t ng = (size_t)n_out * (k_in / 64u);
    size_t p_bytes = tf_hmx_q4_bytes(n_out, k_in);
    if (p_bytes == 0) {
        fprintf(stderr, "FAIL: tf_hmx_q4_bytes(%u, %u) == 0\n", n_out, k_in);
        return 1;
    }

    uint8_t *w = (uint8_t *)malloc(w_bytes);
    uint16_t *sc = (uint16_t *)malloc(ng * 2u);
    uint16_t *bi = (uint16_t *)malloc(ng * 2u);
    if (!w || !sc || !bi) return 1;
    fill_q4_mat(w, sc, bi, n_out, k_in);

    void *p1 = tf_hmx_pack_q4_from_vk(w, sc, bi, n_out, k_in);
    void *p4 = tf_hmx_pack_q4_from_vk_mt(w, sc, bi, n_out, k_in, 4u);
    void *p8 = tf_hmx_pack_q4_from_vk_mt(w, sc, bi, n_out, k_in, 8u);
    if (!p1 || !p4 || !p8) {
        fprintf(stderr, "FAIL: pack returned NULL for %ux%u\n", n_out, k_in);
        return 1;
    }
    if (memcmp(p1, p4, p_bytes) != 0) {
        fprintf(stderr, "FAIL: 4T pack differs from 1T for %ux%u\n", n_out, k_in);
        return 1;
    }
    if (memcmp(p1, p8, p_bytes) != 0) {
        fprintf(stderr, "FAIL: 8T pack differs from 1T for %ux%u\n", n_out, k_in);
        return 1;
    }

    tf_hmx_free_weight(p1);
    tf_hmx_free_weight(p4);
    tf_hmx_free_weight(p8);
    free(w);
    free(sc);
    free(bi);
    return 0;
}

static int test_release_and_repack_cycle(void) {
    const uint32_t M = 16u, K = 512u, N = 256u;
    const size_t w_bytes = (size_t)N * (K / 2u);
    const size_t ng = (size_t)N * (K / 64u);
    const size_t p_bytes = tf_hmx_q4_bytes(N, K);

    uint8_t *w = (uint8_t *)malloc(w_bytes);
    uint16_t *sc = (uint16_t *)malloc(ng * 2u);
    uint16_t *bi = (uint16_t *)malloc(ng * 2u);
    uint16_t *a = (uint16_t *)malloc((size_t)M * K * 2u);
    uint16_t *c_ref = (uint16_t *)calloc((size_t)M * N, 2u);
    uint16_t *c_re = (uint16_t *)calloc((size_t)M * N, 2u);
    uint8_t *p_snap = (uint8_t *)malloc(p_bytes);
    if (!w || !sc || !bi || !a || !c_ref || !c_re || !p_snap) return 1;

    fill_q4_mat(w, sc, bi, N, K);
    for (size_t i = 0; i < (size_t)M * K; i++) {
        float v = -1.0f + (float)(xorshift32() & 0xFFu) * (2.0f / 255.0f);
        a[i] = make_bf16(v);
    }

    /* Turn 1: pack (1T), run CPU_REF GEMM, snapshot packed bytes + outputs. */
    void *p1 = tf_hmx_pack_q4_from_vk(w, sc, bi, N, K);
    if (!p1) {
        fprintf(stderr, "FAIL: turn 1 pack failed\n");
        return 1;
    }
    memcpy(p_snap, p1, p_bytes);
    if (tf_hmx_gemm_q4_bf16(a, K, p1, c_ref, N, 0, M, K, N) != 0) {
        fprintf(stderr, "FAIL: turn 1 CPU_REF gemm failed\n");
        return 1;
    }

    /* Simulate post-prefill release + multi-turn re-pack for 4 cycles (also exercises g_nwrecs cleanup). */
    for (int cycle = 0; cycle < 4; cycle++) {
        tf_hmx_free_weight(p1);
        p1 = NULL;
        tf_hmx_free_scratch();

        /* Re-pack with 4 threads from resident Q4 buffers (zero flash I/O). */
        p1 = tf_hmx_pack_q4_from_vk_mt(w, sc, bi, N, K, 4u);
        if (!p1) {
            fprintf(stderr, "FAIL: cycle %d repack failed\n", cycle);
            return 1;
        }
        if (memcmp(p1, p_snap, p_bytes) != 0) {
            fprintf(stderr, "FAIL: cycle %d repacked bytes differ from turn 1\n", cycle);
            return 1;
        }
        memset(c_re, 0, (size_t)M * N * 2u);
        if (tf_hmx_gemm_q4_bf16(a, K, p1, c_re, N, 0, M, K, N) != 0) {
            fprintf(stderr, "FAIL: cycle %d CPU_REF gemm failed\n", cycle);
            return 1;
        }
        if (memcmp(c_re, c_ref, (size_t)M * N * 2u) != 0) {
            fprintf(stderr, "FAIL: cycle %d GEMM output differs from turn 1\n", cycle);
            return 1;
        }
    }

    tf_hmx_free_weight(p1);
    free(w);
    free(sc);
    free(bi);
    free(a);
    free(c_ref);
    free(c_re);
    free(p_snap);
    return 0;
}

static int test_oom_rollback_and_prompt_latch(void) {
    const uint32_t K = 512u, N = 256u;
    const size_t w_bytes = (size_t)N * (K / 2u);
    const size_t ng = (size_t)N * (K / 64u);

    uint8_t *w = (uint8_t *)malloc(w_bytes);
    uint16_t *sc = (uint16_t *)malloc(ng * 2u);
    uint16_t *bi = (uint16_t *)malloc(ng * 2u);
    if (!w || !sc || !bi) return 1;
    fill_q4_mat(w, sc, bi, N, K);

    /* Simulate a 4-chunk prompt where re-pack OOMs on weight 2 of 4. */
    int released = 1;
    int repack_failed_prompt = 0;
    int w3_active = 1;
    int w3_deactivate_cnt = 0;
    int w3_activate_cnt = 0;
    int repack_attempt_cnt = 0;
    void *packed[4] = { NULL, NULL, NULL, NULL };

    tf_hmx_test_set_pack_fail_after(2); /* 2 packs succeed, 3rd returns NULL */
    for (int chunk = 0; chunk < 4; chunk++) {
        if (released && !repack_failed_prompt) {
            repack_attempt_cnt++;
            int had_w3 = w3_active;
            if (had_w3) {
                w3_active = 0;
                w3_deactivate_cnt++;
            }
            int ok = 1;
            for (int i = 0; i < 4; i++) {
                packed[i] = tf_hmx_pack_q4_from_vk_mt(w, sc, bi, N, K, 4u);
                if (!packed[i]) {
                    ok = 0;
                    break;
                }
            }
            if (!ok) {
                for (int i = 0; i < 4; i++) {
                    tf_hmx_free_weight(packed[i]);
                    packed[i] = NULL;
                }
                tf_hmx_free_scratch();
                released = 1;
                repack_failed_prompt = 1;
                if (had_w3) {
                    w3_active = 1;
                    w3_activate_cnt++;
                }
            } else {
                released = 0;
            }
        }
    }

    if (repack_attempt_cnt != 1 || w3_deactivate_cnt != 1 || w3_activate_cnt != 1 || !w3_active || !repack_failed_prompt) {
        fprintf(stderr, "FAIL: OOM latch violated (attempts=%d deact=%d act=%d w3=%d latch=%d)\n",
                repack_attempt_cnt, w3_deactivate_cnt, w3_activate_cnt, w3_active, repack_failed_prompt);
        return 1;
    }
    if (tf_hmx_test_active_wrecs() != 0) {
        fprintf(stderr, "FAIL: partial pack rollback leaked wrecs=%d\n", tf_hmx_test_active_wrecs());
        return 1;
    }

    /* End of prompt clears latch; next prompt succeeds once memory is available. */
    repack_failed_prompt = 0;
    tf_hmx_test_set_pack_fail_after(-1);
    for (int i = 0; i < 4; i++) {
        packed[i] = tf_hmx_pack_q4_from_vk_mt(w, sc, bi, N, K, 4u);
        if (!packed[i]) {
            fprintf(stderr, "FAIL: next-prompt repack failed after OOM cleared\n");
            return 1;
        }
    }
    for (int i = 0; i < 4; i++) {
        tf_hmx_free_weight(packed[i]);
        packed[i] = NULL;
    }
    if (tf_hmx_test_active_wrecs() != 0) {
        fprintf(stderr, "FAIL: final cleanup left wrecs=%d\n", tf_hmx_test_active_wrecs());
        return 1;
    }

    free(w);
    free(sc);
    free(bi);
    return 0;
}

int main(void) {
    setenv("TF_VK_HMX_CPU_REF", "1", 1);
    if (tf_hmx_init() != 0) {
        fprintf(stderr, "FAIL: tf_hmx_init failed\n");
        return 1;
    }

    if (test_mt_pack_bit_exact(192u, 512u) != 0) return 1;
    if (test_mt_pack_bit_exact(512u, 2048u) != 0) return 1;
    if (test_mt_pack_bit_exact(2048u, 4096u) != 0) return 1;
    if (test_mt_pack_bit_exact(4096u, 2048u) != 0) return 1;
    if (test_release_and_repack_cycle() != 0) return 1;
    if (test_oom_rollback_and_prompt_latch() != 0) return 1;

    tf_hmx_shutdown();
    printf("hmx_reserve_release_test: PASS (MT pack + 4x release/repack cycles + multi-chunk OOM latch)\n");
    return 0;
}
