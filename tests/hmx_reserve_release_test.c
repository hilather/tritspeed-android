/*
 * Host unit test for HMX post-prefill memory reclamation (Design A: release-and-repack,
 * Design B: shared ION/DMA-BUF arena):
 *  1. Multi-threaded Q4 packing (1/2/4/8 threads) is bit-identical to single-threaded packing.
 *  2. Shared-arena in-place packing (tf_hmx_pack_q4_into_buf_mt) is bit-identical to rpcmem packing.
 *  3. 4x release + scratch-free + MT re-pack cycles produce bit-identical CPU_REF GEMM outputs.
 *  4. Shared-arena lifecycle: clean decode skips repack with 0-bit GEMM diff; dirty decode
 *     (simulated b_w3 overwrite) repacks in-place with 0-bit GEMM diff and 0 leaked wrecs.
 *  5. Multi-chunk OOM rollback & per-prompt latch for Design A.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vk_hmx_bridge.h"

static uint32_t xorshift32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static uint16_t f32_to_bf16_host(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static void fill_q4_mat(uint8_t *w, uint16_t *sc, uint16_t *bi, uint32_t N, uint32_t K) {
    uint32_t rng = 0x12345678u ^ (N * 131u) ^ (K * 977u);
    size_t w_bytes = (size_t)N * (K / 2u);
    size_t ng = (size_t)N * (K / 64u);
    for (size_t i = 0; i < w_bytes; i++) w[i] = (uint8_t)(xorshift32(&rng) & 0xFFu);
    for (size_t i = 0; i < ng; i++) {
        float sf = 0.005f + 0.04f * ((float)(xorshift32(&rng) & 0xFFFFu) / 65535.0f);
        float bf = -0.3f + 0.6f * ((float)(xorshift32(&rng) & 0xFFFFu) / 65535.0f);
        sc[i] = f32_to_bf16_host(sf);
        bi[i] = f32_to_bf16_host(bf);
    }
}

static int test_mt_and_arena_pack_bit_exact(uint32_t N, uint32_t K) {
    const size_t w_bytes = (size_t)N * (K / 2u);
    const size_t ng = (size_t)N * (K / 64u);
    const size_t packed_bytes = tf_hmx_q4_bytes(N, K);
    if (packed_bytes == 0 || (packed_bytes & 4095u) != 0) {
        fprintf(stderr, "FAIL: bad tf_hmx_q4_bytes(%u,%u)=%zu\n", N, K, packed_bytes);
        return 1;
    }

    uint8_t *w = (uint8_t *)malloc(w_bytes);
    uint16_t *sc = (uint16_t *)malloc(ng * 2u);
    uint16_t *bi = (uint16_t *)malloc(ng * 2u);
    if (!w || !sc || !bi) return 1;
    fill_q4_mat(w, sc, bi, N, K);

    void *ref = tf_hmx_pack_q4_from_vk(w, sc, bi, N, K);
    if (!ref) { fprintf(stderr, "FAIL: single-threaded pack returned NULL\n"); return 1; }

    const uint32_t tcounts[4] = { 1u, 2u, 4u, 8u };
    for (int ti = 0; ti < 4; ti++) {
        void *mt = tf_hmx_pack_q4_from_vk_mt(w, sc, bi, N, K, tcounts[ti]);
        if (!mt) { fprintf(stderr, "FAIL: MT pack(t=%u) returned NULL\n", tcounts[ti]); return 1; }
        if (memcmp(ref, mt, packed_bytes) != 0) {
            fprintf(stderr, "FAIL: MT pack(t=%u, %ux%u) differs from single-threaded\n", tcounts[ti], N, K);
            return 1;
        }
        tf_hmx_free_weight(mt);
    }

    /* Also test shared-arena in-place pack at a 4 KB-aligned non-zero offset. */
    void *arena_base = NULL;
    int arena_fd = -1;
    const size_t pad = 4096u;
    if (tf_hmx_arena_init(pad + packed_bytes, &arena_base, &arena_fd) != 0 || !arena_base) {
        fprintf(stderr, "FAIL: tf_hmx_arena_init(%zu) failed\n", pad + packed_bytes);
        return 1;
    }
    void *in_arena = tf_hmx_pack_q4_into_buf_mt((uint8_t *)arena_base + pad, packed_bytes, w, sc, bi, N, K, 4u);
    if (!in_arena || memcmp(ref, in_arena, packed_bytes) != 0) {
        fprintf(stderr, "FAIL: arena in-place pack(%ux%u) differs from single-threaded\n", N, K);
        return 1;
    }
    /* Calling tf_hmx_free_weight on an arena sub-pointer must NOT free the arena. */
    tf_hmx_free_weight(in_arena);
    tf_hmx_arena_destroy();

    tf_hmx_free_weight(ref);
    free(w); free(sc); free(bi);
    return 0;
}

static int test_release_and_repack_cycle(void) {
    const uint32_t M = 16u, K = 512u, N = 256u;
    const size_t w_bytes = (size_t)N * (K / 2u);
    const size_t ng = (size_t)N * (K / 64u);
    const size_t a_elems = (size_t)M * K;
    const size_t c_elems = (size_t)M * N;

    uint8_t *w = (uint8_t *)malloc(w_bytes);
    uint16_t *sc = (uint16_t *)malloc(ng * 2u);
    uint16_t *bi = (uint16_t *)malloc(ng * 2u);
    uint16_t *A = (uint16_t *)malloc(a_elems * 2u);
    uint16_t *C0 = (uint16_t *)calloc(c_elems, 2u);
    uint16_t *C1 = (uint16_t *)calloc(c_elems, 2u);
    if (!w || !sc || !bi || !A || !C0 || !C1) return 1;

    fill_q4_mat(w, sc, bi, N, K);
    uint32_t rng = 0xDEADBEEFu;
    for (size_t i = 0; i < a_elems; i++) {
        float v = -1.5f + 3.0f * ((float)(xorshift32(&rng) & 0xFFFFu) / 65535.0f);
        A[i] = f32_to_bf16_host(v);
    }

    void *p0 = tf_hmx_pack_q4_from_vk(w, sc, bi, N, K);
    if (!p0 || tf_hmx_gemm_q4_bf16(A, K, p0, C0, N, 0u, M, K, N) != 0) {
        fprintf(stderr, "FAIL: baseline GEMM failed\n");
        return 1;
    }

    for (int cyc = 0; cyc < 4; cyc++) {
        tf_hmx_free_weight(p0);
        tf_hmx_free_scratch();
        p0 = tf_hmx_pack_q4_from_vk_mt(w, sc, bi, N, K, 4u);
        if (!p0) { fprintf(stderr, "FAIL: repack cycle %d failed\n", cyc); return 1; }
        memset(C1, 0, c_elems * 2u);
        if (tf_hmx_gemm_q4_bf16(A, K, p0, C1, N, 0u, M, K, N) != 0) {
            fprintf(stderr, "FAIL: GEMM cycle %d failed\n", cyc);
            return 1;
        }
        if (memcmp(C0, C1, c_elems * 2u) != 0) {
            fprintf(stderr, "FAIL: GEMM cycle %d not bit-identical\n", cyc);
            return 1;
        }
    }

    tf_hmx_free_weight(p0);
    if (tf_hmx_test_active_wrecs() != 0) {
        fprintf(stderr, "FAIL: release-repack leaked wrecs=%d\n", tf_hmx_test_active_wrecs());
        return 1;
    }
    free(w); free(sc); free(bi); free(A); free(C0); free(C1);
    return 0;
}

static int test_shared_arena_clean_and_dirty_cycles(void) {
    const uint32_t M = 16u, K = 512u, N = 256u;
    const size_t w_bytes = (size_t)N * (K / 2u);
    const size_t ng = (size_t)N * (K / 64u);
    const size_t packed_bytes = tf_hmx_q4_bytes(N, K);
    const size_t a_scratch = 128u * 4096u * 2u; /* 1 MiB */
    const size_t c_scratch = 128u * 8192u * 2u; /* 2 MiB */
    const size_t prefill_w3_bytes = 65536u;     /* simulated prefill b_w3 slice before HMX region */
    const size_t total_arena = prefill_w3_bytes + packed_bytes + a_scratch + c_scratch;

    uint8_t *w = (uint8_t *)malloc(w_bytes);
    uint16_t *sc = (uint16_t *)malloc(ng * 2u);
    uint16_t *bi = (uint16_t *)malloc(ng * 2u);
    uint16_t *A = (uint16_t *)malloc((size_t)M * K * 2u);
    uint16_t *C0 = (uint16_t *)calloc((size_t)M * N, 2u);
    uint16_t *C1 = (uint16_t *)calloc((size_t)M * N, 2u);
    if (!w || !sc || !bi || !A || !C0 || !C1) return 1;

    fill_q4_mat(w, sc, bi, N, K);
    uint32_t rng = 0xCAFEBABEu;
    for (size_t i = 0; i < (size_t)M * K; i++) {
        A[i] = f32_to_bf16_host(-1.0f + 2.0f * ((float)(xorshift32(&rng) & 0xFFFFu) / 65535.0f));
    }

    void *arena_base = NULL;
    int arena_fd = -1;
    if (tf_hmx_arena_init(total_arena, &arena_base, &arena_fd) != 0 || !arena_base) {
        fprintf(stderr, "FAIL: arena_init failed\n");
        return 1;
    }
    uint8_t *base = (uint8_t *)arena_base;
    /* Sentinel pattern in prefill b_w3 slice [0 .. prefill_w3_bytes): must NEVER be touched by HMX! */
    memset(base, 0x5Au, prefill_w3_bytes);

    uint8_t *w_slot = base + prefill_w3_bytes;
    uint8_t *a_slot = w_slot + packed_bytes;
    uint8_t *c_slot = a_slot + a_scratch;

    void *pw = tf_hmx_pack_q4_into_buf_mt(w_slot, packed_bytes, w, sc, bi, N, K, 4u);
    if (!pw || tf_hmx_arena_bind_scratch(a_slot, a_scratch, c_slot, c_scratch) != 0) {
        fprintf(stderr, "FAIL: arena initial pack/bind failed\n");
        return 1;
    }
    uint8_t *packed_ref = (uint8_t *)malloc(packed_bytes);
    if (!packed_ref) return 1;
    memcpy(packed_ref, w_slot, packed_bytes);

    /* Reject out-of-bounds and overlapping arena scratch slices without corrupting current scratch. */
    if (tf_hmx_arena_bind_scratch(a_slot, a_scratch, c_slot + 4096u, c_scratch) == 0) {
        fprintf(stderr, "FAIL: arena_bind_scratch accepted out-of-bounds c_ptr\n");
        return 1;
    }
    if (tf_hmx_arena_bind_scratch(a_slot, a_scratch, a_slot + 4096u, c_scratch) == 0) {
        fprintf(stderr, "FAIL: arena_bind_scratch accepted overlapping a/c scratch\n");
        return 1;
    }
    if (tf_hmx_gemm_q4_bf16(A, K, pw, C0, N, 0u, M, K, N) != 0) {
        fprintf(stderr, "FAIL: arena baseline GEMM failed\n");
        return 1;
    }

    /* Cycle 1: clean decode (b_w3 reserved slice NOT written) -> restore without CPU repack! */
    tf_hmx_arena_unbind_scratch();
    if (tf_hmx_arena_bind_scratch(a_slot, a_scratch, c_slot, c_scratch) != 0) {
        fprintf(stderr, "FAIL: arena rebind after clean decode failed\n");
        return 1;
    }
    memset(C1, 0, (size_t)M * N * 2u);
    if (tf_hmx_gemm_q4_bf16(A, K, pw, C1, N, 0u, M, K, N) != 0 || memcmp(C0, C1, (size_t)M * N * 2u) != 0) {
        fprintf(stderr, "FAIL: clean arena restore GEMM mismatch\n");
        return 1;
    }

    /* Cycle 2: dirty decode (simulate Vulkan b_w3 writing expert weights over [prefill_w3_bytes..end)) */
    tf_hmx_arena_unbind_scratch();
    memset(w_slot, 0xA5u, packed_bytes + a_scratch + c_scratch);

    /* Multi-turn prefill: clear arena wrecs, repack in-place, rebind scratch */
    tf_hmx_arena_clear_weights();
    pw = tf_hmx_pack_q4_into_buf_mt(w_slot, packed_bytes, w, sc, bi, N, K, 4u);
    if (!pw || tf_hmx_arena_bind_scratch(a_slot, a_scratch, c_slot, c_scratch) != 0) {
        fprintf(stderr, "FAIL: dirty arena repack failed\n");
        return 1;
    }
    if (memcmp(w_slot, packed_ref, packed_bytes) != 0) {
        fprintf(stderr, "FAIL: dirty arena repacked bytes differ from initial pack\n");
        return 1;
    }
    memset(C1, 0, (size_t)M * N * 2u);
    if (tf_hmx_gemm_q4_bf16(A, K, pw, C1, N, 0u, M, K, N) != 0 || memcmp(C0, C1, (size_t)M * N * 2u) != 0) {
        fprintf(stderr, "FAIL: dirty arena repack GEMM mismatch\n");
        return 1;
    }

    /* Verify prefill b_w3 sentinel slice [0 .. prefill_w3_bytes) was untouched! */
    for (size_t i = 0; i < prefill_w3_bytes; i++) {
        if (base[i] != 0x5Au) {
            fprintf(stderr, "FAIL: prefill b_w3 slice corrupted at byte %zu\n", i);
            return 1;
        }
    }

    tf_hmx_arena_destroy();
    if (tf_hmx_test_active_wrecs() != 0) {
        fprintf(stderr, "FAIL: arena_destroy leaked wrecs=%d\n", tf_hmx_test_active_wrecs());
        return 1;
    }

    free(packed_ref);
    free(w); free(sc); free(bi); free(A); free(C0); free(C1);
    return 0;
}

static int test_qwen4_ion_footprint(void) {
    /* Qwen4-35B-A3B: 30 GDN layers (CH=8192xD=2048, VW=4096xD=2048, D=2048xVW=4096 = 90 matrices)
     * + 10 QSA layers (nq2=8192xD=2048, 2x nkv=512xD=2048, D=2048x4096 = 40 matrices) = 130 matrices. */
    size_t gdn_l = tf_hmx_q4_bytes(8192u, 2048u) + tf_hmx_q4_bytes(4096u, 2048u) + tf_hmx_q4_bytes(2048u, 4096u);
    size_t qsa_l = tf_hmx_q4_bytes(8192u, 2048u) + 2u * tf_hmx_q4_bytes(512u, 2048u) + tf_hmx_q4_bytes(2048u, 4096u);
    size_t weights_bytes = 30u * gdn_l + 10u * qsa_l;
    size_t scratch_bytes = 512u * 4096u * 2u + 512u * 8192u * 2u; /* 4 MiB + 8 MiB */
    size_t want_weights = (size_t)762u * 1048576u + 524288u;      /* 762.50 MiB */
    size_t want_total = (size_t)774u * 1048576u + 524288u;        /* 774.50 MiB */
    if (weights_bytes != want_weights || (weights_bytes + scratch_bytes) != want_total) {
        fprintf(stderr, "FAIL: Qwen4 ION bytes=%zu+%zu (want %zu+%zu)\n",
                weights_bytes, scratch_bytes, want_weights, want_total - want_weights);
        return 1;
    }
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

    int released = 1;
    int repack_failed_prompt = 0;
    int w3_active = 1;
    int w3_deactivate_cnt = 0;
    int w3_activate_cnt = 0;
    int repack_attempt_cnt = 0;
    void *packed[4] = { NULL, NULL, NULL, NULL };

    tf_hmx_test_set_pack_fail_after(2);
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
                if (!packed[i]) { ok = 0; break; }
            }
            if (!ok) {
                for (int i = 0; i < 4; i++) {
                    tf_hmx_free_weight(packed[i]);
                    packed[i] = NULL;
                }
                tf_hmx_free_scratch();
                released = 1;
                repack_failed_prompt = 1;
                if (had_w3) { w3_active = 1; w3_activate_cnt++; }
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

    repack_failed_prompt = 0;
    tf_hmx_test_set_pack_fail_after(-1);
    for (int i = 0; i < 4; i++) {
        packed[i] = tf_hmx_pack_q4_from_vk_mt(w, sc, bi, N, K, 4u);
        if (!packed[i]) { fprintf(stderr, "FAIL: next-prompt repack failed\n"); return 1; }
    }
    for (int i = 0; i < 4; i++) {
        tf_hmx_free_weight(packed[i]);
        packed[i] = NULL;
    }
    if (tf_hmx_test_active_wrecs() != 0) {
        fprintf(stderr, "FAIL: final cleanup left wrecs=%d\n", tf_hmx_test_active_wrecs());
        return 1;
    }

    free(w); free(sc); free(bi);
    return 0;
}

int main(void) {
    setenv("TF_VK_HMX_CPU_REF", "1", 1);
    if (tf_hmx_init() != 0) {
        fprintf(stderr, "FAIL: tf_hmx_init failed\n");
        return 1;
    }
    if (test_qwen4_ion_footprint() != 0) return 1;
    if (test_mt_and_arena_pack_bit_exact(512u, 2048u) != 0) return 1;
    if (test_mt_and_arena_pack_bit_exact(2048u, 4096u) != 0) return 1;
    if (test_mt_and_arena_pack_bit_exact(4096u, 2048u) != 0) return 1;
    if (test_release_and_repack_cycle() != 0) return 1;
    if (test_shared_arena_clean_and_dirty_cycles() != 0) return 1;
    if (test_oom_rollback_and_prompt_latch() != 0) return 1;

    tf_hmx_shutdown();
    printf("hmx_reserve_release_test: PASS (MT+arena pack, 4x release/repack, clean+dirty arena, OOM latch)\n");
    return 0;
}
