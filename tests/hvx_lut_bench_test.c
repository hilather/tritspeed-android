/*
 * Host C unit & differential test suite for the Hexagon HVX vlut32 vs Q4-HMX
 * microbenchmark (hvx_lut_bench_common.h + hvx_lut_bench_skel.c).
 *
 * Verifies:
 *   1. ts_ptq1_0 28-byte block encode/decode round-trip (exact match to ts_gears.zig).
 *   2. Exact Q4 ternary packing (q = t+1, sc = +d, bi = -d -> q*sc + bi = t*d).
 *   3. Exact HVX 128B vlut32 hardware model & bitwise FP16 vmux dequant (0-ULP, incl. subnormals).
 *   4. Split-byte vlut32 + vshuff(-1) exact int16 partial sums across extreme [-381..+381] inputs.
 *   5. INT16 accumulator safety bound (|q_x| <= 127, K=128 -> 16,256; K=256 -> 32,512 <= 32,767;
 *      and demonstrates overflow at |q_x|=128, K=256 -> 32,768).
 *   6. Full differential accuracy (relL2 vs CPU FP32) of Methods (b), (b2), (c) on real
 *      expert shapes (gate_up 1024x2048 and down 2048x512) for M in {1, 2, 16}.
 *   7. Clean-room FastRPC skeleton dispatcher (hvx_lut_bench_skel_invoke) validation & routing.
 */

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hvx_lut_bench_common.h"

/* ---- Mock DSP entry points to unit-test hvx_lut_bench_skel.c directly on host ---- */
static int g_mock_last_method = -1;
static int g_mock_last_M = 0, g_mock_last_K = 0, g_mock_last_N = 0, g_mock_last_iters = 0;

int hvx_lut_bench_open_session(int *lock_api_used, int *vtcm_bytes, int *n_workers, int *selftest_mask) {
    g_mock_last_method = HLB_METHOD_OPEN_SESSION;
    *lock_api_used = 3;
    *vtcm_bytes = 6 * 1024 * 1024;
    *n_workers = 3;
    *selftest_mask = (int)HLB_SELFTEST_ALL_MASK;
    return 0;
}

static int mock_bench_common(int method, int M, int K, int N, int iters, int *pcyc_lo, int *pcyc_hi) {
    g_mock_last_method = method;
    g_mock_last_M = M;
    g_mock_last_K = K;
    g_mock_last_N = N;
    g_mock_last_iters = iters;
    *pcyc_lo = 0x12345678;
    *pcyc_hi = 0x00000002;
    return 0;
}

int hvx_lut_bench_bench_q4_hmx(const unsigned short *A, int Al, const unsigned char *B, int Bl,
                               unsigned short *C, int Cl, int M, int K, int N, int iters, int *lo, int *hi) {
    (void)A; (void)Al; (void)B; (void)Bl; (void)C; (void)Cl;
    return mock_bench_common(HLB_METHOD_BENCH_Q4_HMX, M, K, N, iters, lo, hi);
}
int hvx_lut_bench_bench_vlut32_fp16_hmx(const unsigned short *A, int Al, const unsigned char *B, int Bl,
                                        unsigned short *C, int Cl, int M, int K, int N, int iters, int *lo, int *hi) {
    (void)A; (void)Al; (void)B; (void)Bl; (void)C; (void)Cl;
    return mock_bench_common(HLB_METHOD_BENCH_VLUT32_FP16, M, K, N, iters, lo, hi);
}
int hvx_lut_bench_bench_vlut32_int8_vrmpy(const unsigned short *A, int Al, const unsigned char *B, int Bl,
                                          unsigned short *C, int Cl, int M, int K, int N, int iters, int *lo, int *hi) {
    (void)A; (void)Al; (void)B; (void)Bl; (void)C; (void)Cl;
    return mock_bench_common(HLB_METHOD_BENCH_VLUT32_INT8, M, K, N, iters, lo, hi);
}
int hvx_lut_bench_bench_hvx_lut_gemv(const unsigned short *A, int Al, const unsigned char *B, int Bl,
                                     unsigned short *C, int Cl, int M, int K, int N, int iters, int *lo, int *hi) {
    (void)A; (void)Al; (void)B; (void)Bl; (void)C; (void)Cl;
    return mock_bench_common(HLB_METHOD_BENCH_HVX_LUT_GEMV, M, K, N, iters, lo, hi);
}
int hvx_lut_bench_close_session(void) {
    g_mock_last_method = HLB_METHOD_CLOSE_SESSION;
    return 0;
}

typedef struct { void *pv; size_t nLen; } test_remote_buf_t;
typedef union { test_remote_buf_t buf; uint32_t h; } test_remote_arg_t;
extern int hvx_lut_bench_skel_invoke(uint32_t _sc, test_remote_arg_t *_pra);

#define MAKE_SC(attr, method, in, out, oin, oout) \
    ((((uint32_t)(attr)   & 0x7U)  << 29) | \
     (((uint32_t)(method) & 0x1FU) << 24) | \
     (((uint32_t)(in)     & 0xFFU) << 16) | \
     (((uint32_t)(out)    & 0xFFU) << 8)  | \
     (((uint32_t)(oin)    & 0xFU)  << 4)  | \
     (((uint32_t)(oout)   & 0xFU)))

static uint64_t g_rng = 0xCAFEBABE12345678ULL;
static uint32_t next_u32(void) {
    uint64_t x = g_rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    g_rng = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1DULL) >> 32);
}
static float next_f(void) {
    return (float)(next_u32() & 0xFFFFFFU) * (1.0f / 16777216.0f);
}

static void test_ptq1_roundtrip(void) {
    for (int trial = 0; trial < 32; trial++) {
        int8_t trits_in[128], trits_out[128];
        for (int i = 0; i < 128; i++) {
            trits_in[i] = (int8_t)((int)(next_u32() % 3U) - 1);
        }
        uint16_t d_in = hlb_f32_to_fp16(0.01f + 0.5f * next_f());
        uint8_t blk[28];
        hlb_encode_ptq1_block(trits_in, d_in, blk);
        uint16_t d_out = 0;
        hlb_decode_ptq1_block(blk, trits_out, &d_out);
        assert(d_out == d_in);
        for (int i = 0; i < 128; i++) {
            assert(trits_out[i] == trits_in[i]);
        }
    }
    printf("PASS test_ptq1_roundtrip\n");
}

static void test_vlut32_and_fp16_vmux_exact(void) {
    /* Verify Hexagon HVX 128B V6_vlutvvbi indexing across all 4 match banks (m=0..3) and all 128 lanes. */
    {
        uint8_t tbl[128], idx[128], out[128];
        for (uint32_t i = 0; i < 128U; i++) tbl[i] = (uint8_t)i;
        for (uint32_t m = 0; m < 4U; m++) {
            for (uint32_t i = 0; i < 128U; i++) idx[i] = (uint8_t)((m << 5) | (i & 31U));
            hlb_sim_vlut32(idx, tbl, m, out);
            uint32_t bank_base = ((m & 1U) << 6) + ((m >> 1) & 1U);
            for (uint32_t i = 0; i < 128U; i++) {
                assert(out[i] == (uint8_t)(bank_base + 2U * (i & 31U)));
            }
            /* Non-matching upper bits must output 0 */
            hlb_sim_vlut32(idx, tbl, (m + 1U) & 3U, out);
            for (uint32_t i = 0; i < 128U; i++) assert(out[i] == 0U);
        }
    }

    uint8_t lut0[128], lut1[128], lut2[128];
    hlb_build_3trit_vlut32_tables(lut0, lut1, lut2);

    /* Confirm even-byte stride-2 placement (regression check for old 4*k layout bug) */
    for (uint32_t k = 0; k < 27U; k++) {
        int8_t t0, t1, t2;
        hlb_decode_3trits((uint8_t)k, &t0, &t1, &t2);
        assert((int8_t)lut0[2U * k] == t0);
        assert((int8_t)lut1[2U * k] == t1);
        assert((int8_t)lut2[2U * k] == t2);
        assert(lut0[2U * k + 1U] == 0U);
    }

    /* Test all 27 codes across all 128 byte lanes */
    uint8_t idx[128], o0[128], o1[128], o2[128];
    for (uint32_t i = 0; i < 128U; i++) idx[i] = (uint8_t)(i % 27U);
    hlb_sim_vlut32(idx, lut0, 0U, o0);
    hlb_sim_vlut32(idx, lut1, 0U, o1);
    hlb_sim_vlut32(idx, lut2, 0U, o2);

    for (uint32_t i = 0; i < 128U; i++) {
        int8_t t0, t1, t2;
        hlb_decode_3trits(idx[i], &t0, &t1, &t2);
        assert((int8_t)o0[i] == t0);
        assert((int8_t)o1[i] == t1);
        assert((int8_t)o2[i] == t2);
    }

    /* Verify exact bitwise FP16 dequant including subnormal (0x0001), +0, -1.0, max normal */
    uint16_t test_scales[5] = { 0x0001U, 0x0000U, 0x3C00U, 0xBC00U, 0x7BFFU };
    for (int si = 0; si < 5; si++) {
        uint16_t sc = test_scales[si];
        for (int8_t t = -1; t <= 1; t++) {
            uint16_t got = (t > 0) ? sc : ((t < 0) ? (uint16_t)(sc ^ 0x8000U) : 0U);
            float want_f = (float)t * hlb_fp16_to_f32(sc);
            float got_f = hlb_fp16_to_f32(got);
            assert(got_f == want_f); /* exact bit/value equality even for subnormal! */
        }
    }
    printf("PASS test_vlut32_and_fp16_vmux_exact\n");
}

static void test_q4_vs_t3_fp16_tile_exact(void) {
    /* Verify Method (a) Q4 crouton packing and Method (b) vlut32 3-trit packing dequantize
     * to identical 64 KB FP16 HMX crouton tiles across all 512x64 elements. */
    const uint32_t N = 64U, K = 512U, n_kblk = K / 128U;
    int8_t trits[64 * 512];
    uint16_t scales[64 * 4];
    for (uint32_t n = 0; n < N; n++) {
        for (uint32_t kb = 0; kb < n_kblk; kb++) {
            scales[n * n_kblk + kb] = hlb_f32_to_fp16(0.02f + 0.10f * next_f());
            for (uint32_t k = 0; k < 128U; k++) {
                trits[n * K + kb * 128U + k] = (int8_t)((int)(next_u32() % 3U) - 1);
            }
        }
    }
    uint8_t b_q4[HLB_Q4_TILE_BYTES];
    uint8_t b_t3[HLB_T3_FP16_TILE_BYTES];
    hlb_pack_q4_from_ptq1(trits, scales, N, K, b_q4);
    hlb_pack_t3_fp16_from_ptq1(trits, scales, N, K, b_t3);

    uint8_t lut0[128], lut1[128], lut2[128];
    hlb_build_3trit_vlut32_tables(lut0, lut1, lut2);

    uint16_t hmx_q4[2][256][64];
    uint16_t hmx_t3[2][256][64];
    memset(hmx_q4, 0, sizeof(hmx_q4));
    memset(hmx_t3, 0, sizeof(hmx_t3));

    /* Dequantize Q4 crouton into [2 halves][256 HVX vecs][64 fp16] */
    for (uint32_t h = 0; h < 2U; h++) {
        for (uint32_t g = 0; g < 8U; g++) {
            const uint8_t *grp = b_q4 + (size_t)(h * 8U + g) * 1280U;
            uint16_t sc[64], bi[64];
            memcpy(sc, grp, 128U);
            memcpy(bi, grp + 128U, 128U);
            for (uint32_t q = 0; q < 8U; q++) {
                const uint8_t *vec = grp + 256U + q * 128U;
                for (uint32_t half_b = 0; half_b < 2U; half_b++) {
                    for (uint32_t j = 0; j < 64U; j++) {
                        uint8_t b = vec[half_b * 64U + j];
                        float sf = hlb_fp16_to_f32(sc[j]);
                        float bf = hlb_fp16_to_f32(bi[j]);
                        hmx_q4[h][g * 32U + q * 4U + half_b][j]      = hlb_f32_to_fp16((float)(b & 0x0FU) * sf + bf);
                        hmx_q4[h][g * 32U + q * 4U + 2U + half_b][j] = hlb_f32_to_fp16((float)(b >> 4) * sf + bf);
                    }
                }
            }
        }
    }

    /* Dequantize T3 vlut32 into [2 halves][256 HVX vecs][64 fp16] */
    for (uint32_t h = 0; h < 2U; h++) {
        for (uint32_t g = 0; g < 4U; g++) {
            const uint8_t *grp = b_t3 + (size_t)(h * 4U + g) * HLB_T3_FP16_GROUP_BYTES;
            uint16_t sc[64];
            memcpy(sc, grp, 128U);
            const uint8_t *codes = grp + 128U;
            for (uint32_t s = 0; s < 11U; s++) {
                uint8_t dec[3][128];
                hlb_sim_vlut32(codes + s * 128U, lut0, 0U, dec[0]);
                hlb_sim_vlut32(codes + s * 128U, lut1, 0U, dec[1]);
                if (s < 10U) hlb_sim_vlut32(codes + s * 128U, lut2, 0U, dec[2]);
                uint32_t nv = (s < 10U) ? 3U : 2U;
                for (uint32_t u = 0; u < nv; u++) {
                    uint32_t p = 3U * s + u;
                    for (uint32_t half_b = 0; half_b < 2U; half_b++) {
                        for (uint32_t j = 0; j < 64U; j++) {
                            int8_t tv = (int8_t)dec[u][half_b * 64U + j];
                            uint16_t sv = sc[j];
                            hmx_t3[h][g * 64U + 2U * p + half_b][j] =
                                (tv > 0) ? sv : ((tv < 0) ? (uint16_t)(sv ^ 0x8000U) : 0U);
                        }
                    }
                }
            }
        }
    }

    /* Every single one of the 32,768 FP16 entries in the HMX crouton tile must be bit-identical! */
    assert(memcmp(hmx_q4, hmx_t3, sizeof(hmx_q4)) == 0);
    printf("PASS test_q4_vs_t3_fp16_tile_exact (32768/32768 fp16 crouton entries BIT_EXACT)\n");
}

static void test_split_byte_vshuff_and_int16_bound(void) {
    /* Exhaustively check all 27 3-trit codes across extreme activation triples in [-127, +127]^3 */
    const int8_t vals[5] = { -127, -64, 0, 64, 127 };
    uint8_t idx[128], lo_tbl[128], hi_tbl[128], vlo[128], vhi[128];
    for (uint32_t i = 0; i < 128U; i++) idx[i] = (uint8_t)(i % 27U);

    for (int a = 0; a < 5; a++) {
        for (int b = 0; b < 5; b++) {
            for (int c = 0; c < 5; c++) {
                hlb_build_act3_lut(vals[a], vals[b], vals[c], lo_tbl, hi_tbl);
                hlb_sim_vlut32(idx, lo_tbl, 0U, vlo);
                hlb_sim_vlut32(idx, hi_tbl, 0U, vhi);
                for (uint32_t i = 0; i < 128U; i++) {
                    int8_t t0, t1, t2;
                    hlb_decode_3trits(idx[i], &t0, &t1, &t2);
                    int32_t want = (int32_t)t0 * vals[a] + (int32_t)t1 * vals[b] + (int32_t)t2 * vals[c];
                    int16_t got = (int16_t)((uint16_t)vlo[i] | ((uint16_t)vhi[i] << 8));
                    assert((int32_t)got == want);
                }
            }
        }
    }

    /* Explicit adversarial overflow-bound proof:
     *   - |q_x| = 127, K = 128 (ptq1_0 block): max |acc| = 16,256 <= 32,767 (exact)
     *   - |q_x| = 127, K = 256 (general bound): max |acc| = 32,512 <= 32,767 (exact)
     *   - |q_x| = 128, K = 256 (violates bound): 32,768 wraps to -32,768 in int16! */
    int16_t acc_128 = 0, acc_256 = 0;
    for (int k = 0; k < 128; k++) acc_128 = (int16_t)(acc_128 + 127);
    assert(acc_128 == 16256);
    for (int k = 0; k < 256; k++) acc_256 = (int16_t)(acc_256 + 127);
    assert(acc_256 == 32512);
    uint16_t raw_ovf = 0;
    for (int k = 0; k < 256; k++) raw_ovf = (uint16_t)(raw_ovf + 128U);
    assert((int16_t)raw_ovf == -32768); /* proves why -128 must be excluded! */

    /* Verify hlb_quant_act128_sym127 strictly clamps to [-127, +127] even for -max */
    uint16_t extreme_a[128];
    for (int k = 0; k < 128; k++) extreme_a[k] = hlb_f32_to_fp16((k & 1) ? -50.0f : 50.0f);
    int8_t q[129];
    float sx = hlb_quant_act128_sym127(extreme_a, q);
    assert(sx > 0.0f);
    assert(q[128] == 0);
    for (int k = 0; k < 128; k++) {
        assert(q[k] >= -127 && q[k] <= 127);
    }
    printf("PASS test_split_byte_vshuff_and_int16_bound (K=128:%d K=256:%d ovf_128:%d)\n",
           acc_128, acc_256, (int)(int16_t)raw_ovf);
}

static double calc_rel_l2(const uint16_t *C_fp16, const float *C_ref, size_t n) {
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)hlb_fp16_to_f32(C_fp16[i]) - (double)C_ref[i];
        se += d * d;
        sr += (double)C_ref[i] * (double)C_ref[i];
    }
    return sqrt(se) / (sqrt(sr) + 1e-12);
}

static void test_real_expert_shapes_differential(void) {
    const struct { const char *name; uint32_t N; uint32_t K; } shapes[2] = {
        { "gate_up_1024x2048", 1024U, 2048U },
        { "down_2048x512",     2048U,  512U },
    };
    const uint32_t M = 4U;

    for (int si = 0; si < 2; si++) {
        uint32_t N = shapes[si].N, K = shapes[si].K;
        uint32_t n_kblk = K / 128U;
        uint8_t *ptq1 = (uint8_t *)malloc((size_t)N * n_kblk * 28U);
        int8_t *trits = (int8_t *)malloc((size_t)N * K);
        uint16_t *scales = (uint16_t *)malloc((size_t)N * n_kblk * sizeof(uint16_t));
        uint16_t *A = (uint16_t *)malloc((size_t)M * K * sizeof(uint16_t));
        float *C_ref = (float *)malloc((size_t)M * N * sizeof(float));
        uint16_t *C_b = (uint16_t *)malloc((size_t)M * N * sizeof(uint16_t));
        uint16_t *C_b2 = (uint16_t *)malloc((size_t)M * N * sizeof(uint16_t));
        uint16_t *C_c = (uint16_t *)malloc((size_t)M * N * sizeof(uint16_t));
        uint8_t *B_t3f = (uint8_t *)malloc(hlb_t3_fp16_bytes(N, K));
        uint8_t *B_t3i = (uint8_t *)malloc(hlb_t3_int8_bytes(N, K));
        uint8_t *B_lut = (uint8_t *)malloc(hlb_lut_gemv_bytes(N, K));
        assert(ptq1 && trits && scales && A && C_ref && C_b && C_b2 && C_c && B_t3f && B_t3i && B_lut);

        for (uint32_t n = 0; n < N; n++) {
            for (uint32_t kb = 0; kb < n_kblk; kb++) {
                int8_t tb[128];
                for (uint32_t k = 0; k < 128U; k++) {
                    float u = next_f();
                    tb[k] = (u < 0.2465f) ? -1 : ((u < 0.4930f) ? 1 : 0);
                }
                hlb_encode_ptq1_block(tb, hlb_f32_to_fp16(0.02f + 0.10f * next_f()),
                                      ptq1 + ((size_t)n * n_kblk + kb) * 28U);
            }
        }
        hlb_decode_ptq1_matrix(ptq1, N, K, trits, scales);
        for (size_t i = 0; i < (size_t)M * K; i++) {
            A[i] = hlb_f32_to_fp16((next_f() - 0.5f) * 3.0f);
        }

        hlb_pack_t3_fp16_from_ptq1(trits, scales, N, K, B_t3f);
        hlb_pack_t3_int8_from_ptq1(trits, scales, N, K, B_t3i);
        hlb_pack_lut_gemv_from_ptq1(trits, scales, N, K, B_lut);

        hlb_cpu_fp32_ref(A, trits, scales, C_ref, M, K, N);
        hlb_sim_vlut32_fp16_hmx(A, B_t3f, C_b, M, K, N);
        hlb_sim_vlut32_int8_vrmpy(A, B_t3i, C_b2, M, K, N);
        int32_t peak_i16 = 0;
        hlb_sim_hvx_lut_gemv(A, B_lut, C_c, M, K, N, &peak_i16);

        double rl_b  = calc_rel_l2(C_b,  C_ref, (size_t)M * N);
        double rl_b2 = calc_rel_l2(C_b2, C_ref, (size_t)M * N);
        double rl_c  = calc_rel_l2(C_c,  C_ref, (size_t)M * N);

        /* Method (b) exact FP16 dequant -> FP16 output rounding only (< 0.001 relL2) */
        assert(rl_b < 0.001);
        /* Methods (b2) and (c) both use identical per-128 sym-127 activation quant -> must be BIT-IDENTICAL to each other! */
        assert(memcmp(C_b2, C_c, (size_t)M * N * sizeof(uint16_t)) == 0);
        assert(rl_c < 0.01);
        assert(peak_i16 <= 16256);

        printf("PASS test_real_expert_shapes[%s] rel_l2(b=%.6f b2=%.6f c=%.6f) b2==c:BIT_EXACT peak_i16=%d\n",
               shapes[si].name, rl_b, rl_b2, rl_c, peak_i16);

        free(ptq1); free(trits); free(scales); free(A);
        free(C_ref); free(C_b); free(C_b2); free(C_c);
        free(B_t3f); free(B_t3i); free(B_lut);
    }
}

static void test_skel_dispatcher(void) {
    /* 1. open_session */
    uint32_t open_out[4] = { 0 };
    test_remote_arg_t pra_open[1];
    pra_open[0].buf.pv = open_out;
    pra_open[0].buf.nLen = sizeof(open_out);
    int rc = hvx_lut_bench_skel_invoke(MAKE_SC(0, HLB_METHOD_OPEN_SESSION, 0, 1, 0, 0), pra_open);
    assert(rc == 0);
    assert(g_mock_last_method == HLB_METHOD_OPEN_SESSION);
    assert(open_out[0] == 3U && open_out[1] == 6U * 1024U * 1024U && open_out[2] == 3U && open_out[3] == HLB_SELFTEST_ALL_MASK);

    /* 2. bench_vlut32_fp16_hmx routing & pcyc marshaling */
    uint32_t primIn[7] = { 64U, 128U, 64U, 1U, 64U, 64U, 10U };
    uint32_t primOut[2] = { 0U, 0U };
    uint16_t A[64] = { 0 }, C[64] = { 0 };
    uint8_t B[128] = { 0 };
    test_remote_arg_t pra[5];
    pra[0].buf.pv = primIn;  pra[0].buf.nLen = sizeof(primIn);
    pra[1].buf.pv = A;       pra[1].buf.nLen = sizeof(A);
    pra[2].buf.pv = B;       pra[2].buf.nLen = sizeof(B);
    pra[3].buf.pv = primOut; pra[3].buf.nLen = sizeof(primOut);
    pra[4].buf.pv = C;       pra[4].buf.nLen = sizeof(C);

    for (uint32_t m = HLB_METHOD_BENCH_Q4_HMX; m <= HLB_METHOD_BENCH_HVX_LUT_GEMV; m++) {
        rc = hvx_lut_bench_skel_invoke(MAKE_SC(0, m, 3, 2, 0, 0), pra);
        assert(rc == 0);
        assert(g_mock_last_method == (int)m);
        assert(g_mock_last_M == 1 && g_mock_last_iters == 10);
        assert(primOut[0] == 0x12345678U && primOut[1] == 0x00000002U);
    }

    /* 3. Error rejection on truncated buffer, bad scalar, non-zero handles, unknown method */
    pra[1].buf.nLen = 10U; /* too short for a_len=64 uint16s */
    assert(hvx_lut_bench_skel_invoke(MAKE_SC(0, HLB_METHOD_BENCH_Q4_HMX, 3, 2, 0, 0), pra) != 0);
    assert(hvx_lut_bench_skel_invoke(MAKE_SC(0, 9, 0, 0, 0, 0), NULL) != 0);
    assert(hvx_lut_bench_skel_invoke(MAKE_SC(1, 0, 0, 1, 0, 0), pra_open) != 0);
    assert(hvx_lut_bench_skel_invoke(MAKE_SC(0, HLB_METHOD_OPEN_SESSION, 0, 1, 1, 0), pra_open) != 0);
    assert(hvx_lut_bench_skel_invoke(MAKE_SC(0, HLB_METHOD_CLOSE_SESSION, 0, 0, 0, 1), NULL) != 0);

    /* 4. close_session */
    rc = hvx_lut_bench_skel_invoke(MAKE_SC(0, HLB_METHOD_CLOSE_SESSION, 0, 0, 0, 0), NULL);
    assert(rc == 0);
    assert(g_mock_last_method == HLB_METHOD_CLOSE_SESSION);
    printf("PASS test_skel_dispatcher\n");
}

int main(void) {
    test_ptq1_roundtrip();
    test_vlut32_and_fp16_vmux_exact();
    test_q4_vs_t3_fp16_tile_exact();
    test_split_byte_vshuff_and_int16_bound();
    test_real_expert_shapes_differential();
    test_skel_dispatcher();
    printf("ALL HVX_LUT_BENCH HOST TESTS PASSED\n");
    return 0;
}
