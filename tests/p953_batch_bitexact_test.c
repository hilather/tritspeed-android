/* Host Vulkan 0-bit-diff exactness test for ALL P953 ternary-body batched prefill kernels
 * against their exact M2 per-unit baselines at full Qwen4 / Sinkguard shapes:
 *   D=2048, W=8192, LR=256, VW=4096, NQ=16, NKV=2, HD=256, MI=512, S=4.
 *
 * Tests 0-bit-diff agreement on:
 *   1. p953_gemv_sn64_mb   vs p953_gemv_sn_m2   (hc_down 256x8192, act_mode=1, n_tok=18 = 4x4+2)
 *      + diagnostic count of 32-lane p953_gemv_mb vs 64-lane p953_gemv_sn_m2 (documents root cause)
 *   2. p953_gemv_sn64_mb   vs p953_gemv_sn_m2   (unfused QSA K/V 512x2048, out_off=8192, y_stride=9216, n_tok=10)
 *   3. p953_gemv_mb        vs p953_gemv_m2      (wout 2048x4096 & proj 1024x2048, n_tok=18)
 *   4. hc_up_mix_p953_mb   vs hc_up_mix_p953_m2 (hidden=2048, streams=4, k=256, n_tok=18)
 *   5. shared_gate_up_act_p953_mb vs shared_gate_up_act_p953_m2 (N=512, K=2048, n_tok=18)
 *   6. ts_rot_bf16(B=512) + p953_gemv_mb(K=512) vs p953_gemv_rot512_m2 (sh_down 2048x512, n_tok=18)
 *
 * Build & run (desk host with Vulkan ICD):
 *   zig cc -O2 -Wall -Wextra -Werror -DSLAB_BYTES='(128ull*1024ull*1024ull)' \
 *     -Iengine/vulkan_m1 tests/p953_batch_bitexact_test.c engine/vulkan_m1/vk_layer0.c \
 *     -lvulkan -lm -lpthread -ldl -o /tmp/p953_batch_bitexact_test && /tmp/p953_batch_bitexact_test
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vk_layer0.h"

static uint32_t *load_spv(const char *dir, const char *name, size_t *out_len) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t *buf = (uint32_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "short read %s\n", path);
        exit(1);
    }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static uint32_t rng_st = 0x95306426u;
static uint32_t xorshift32(void) {
    uint32_t x = rng_st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_st = x;
    return x;
}
static float randf(float lo, float hi) {
    return lo + (hi - lo) * ((float)(xorshift32() & 0xFFFFFFu) / 16777216.0f);
}

static uint16_t f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static uint16_t f32_to_f16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

static size_t p953_row_bytes(uint32_t K) {
    return ((size_t)(K / 2u) + (size_t)(K / 8u) + (size_t)(K / 128u) + 15u) & ~15u;
}
static uint32_t encode_5b_code(int v) {
    int enc = (v == 17) ? 15 : (v == -17 ? -15 : v);
    return ((uint32_t)enc) & 31u;
}
static void pack_p953_5b_row(const int8_t *vals, const uint16_t *scales_f16, uint32_t K, uint8_t *row_out) {
    size_t rb = p953_row_bytes(K);
    memset(row_out, 0, rb);
    uint32_t *wa = (uint32_t *)row_out;
    uint32_t *wb = (uint32_t *)(row_out + K / 2u);
    uint32_t chunks = K / 32u;
    for (uint32_t ci = 0; ci < chunks; ++ci) {
        uint32_t base = ci * 32u;
        uint32_t hi10 = encode_5b_code(vals[base + 30u]) | (encode_5b_code(vals[base + 31u]) << 5u);
        uint32_t words[5];
        for (uint32_t j = 0; j < 5u; ++j) {
            uint32_t w = 0u;
            for (uint32_t p = 0; p < 6u; ++p) {
                w |= encode_5b_code(vals[base + j * 6u + p]) << (p * 5u);
            }
            w |= ((hi10 >> (j * 2u)) & 3u) << 30u;
            words[j] = w;
        }
        wa[ci * 4u + 0u] = words[0];
        wa[ci * 4u + 1u] = words[1];
        wa[ci * 4u + 2u] = words[2];
        wa[ci * 4u + 3u] = words[3];
        wb[ci] = words[4];
    }
    uint8_t *sc = row_out + K / 2u + K / 8u;
    uint32_t ng = K / 256u;
    for (uint32_t g = 0; g < ng; ++g) {
        sc[2u * g + 0u] = (uint8_t)(scales_f16[g] & 0xFFu);
        sc[2u * g + 1u] = (uint8_t)(scales_f16[g] >> 8u);
    }
}
static void gen_p953_matrix(uint32_t N, uint32_t K, uint8_t *dst) {
    size_t rb = p953_row_bytes(K);
    uint32_t ng = K / 256u;
    int8_t *vals = (int8_t *)malloc(K);
    uint16_t *scales = (uint16_t *)malloc(ng * 2u);
    if (!vals || !scales) {
        fprintf(stderr, "oom\n");
        exit(1);
    }
    for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t g = 0; g < ng; ++g) {
            scales[g] = f32_to_f16(randf(0.005f, 0.04f));
            for (uint32_t i = 0; i < 256u; ++i) {
                int t0 = (int)(xorshift32() % 3u) - 1;
                int t1 = (int)(xorshift32() % 3u) - 1;
                int t2 = (int)(xorshift32() % 3u) - 1;
                vals[g * 256u + i] = (int8_t)(9 * t0 + 5 * t1 + 3 * t2);
            }
        }
        pack_p953_5b_row(vals, scales, K, dst + (size_t)r * rb);
    }
    free(vals);
    free(scales);
}

static size_t cmp_u16(const char *tag, const uint16_t *a, const uint16_t *b, size_t n, int verbose) {
    size_t diffs = 0;
    size_t first = 0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            if (diffs == 0) first = i;
            diffs++;
        }
    }
    if (diffs > 0 && verbose) {
        fprintf(stderr, "  FAIL %-40s diffs=%zu/%zu first=%zu (a=0x%04x/%.6g b=0x%04x/%.6g)\n",
                tag, diffs, n, first, a[first], bf16_to_f32(a[first]), b[first], bf16_to_f32(b[first]));
    }
    return diffs;
}

typedef struct { uint32_t n, k, out_off, act, streams, y_stride; } PcP953M2;
typedef struct { uint32_t n, k, out_off, act, streams, y_stride, n_tok, tok_off; } PcP953Mb;
typedef struct { uint32_t hidden, streams, k; } PcUpMixM2;
typedef struct { uint32_t hidden, streams, k, n_tok, tok_off; } PcUpMixMb;
typedef struct { uint32_t n, k; } PcShGuaM2;
typedef struct { uint32_t n, k, n_tok; } PcShGuaMb;
typedef struct { uint32_t len, n; float inv_sqrt_n; } PcTsRot;

enum {
    P_SN_M2 = 0,
    P_SN64_MB,
    P_M2,
    P_MB,
    P_HC_UP_M2,
    P_HC_UP_MB,
    P_SH_GUA_M2,
    P_SH_GUA_MB,
    P_ROT512_M2,
    P_TS_ROT_BF16,
    P_COUNT
};

static int test_sn64_vs_sn_m2(void *vk, const char *label,
                              uint32_t N, uint32_t K, uint32_t act_mode,
                              uint32_t out_off, uint32_t y_stride, uint32_t n_tok,
                              int check_32lane_mismatch) {
    size_t rb = p953_row_bytes(K);
    void *mx, *mw, *my_mb, *my_32 = NULL;
    int32_t bx = tf_vk_l0_alloc(vk, (size_t)n_tok * K * 4u, &mx);
    int32_t bw = tf_vk_l0_alloc(vk, (size_t)N * rb, &mw);
    int32_t by_mb = tf_vk_l0_alloc(vk, (size_t)n_tok * y_stride * 2u, &my_mb);
    uint16_t *my_m2 = (uint16_t *)malloc((size_t)n_tok * y_stride * 2u);
    void *mx_u = NULL, *my_u = NULL;
    int32_t bx_u = tf_vk_l0_alloc(vk, 2u * K * 4u, &mx_u);
    int32_t by_u = tf_vk_l0_alloc(vk, 2u * y_stride * 2u, &my_u);
    int32_t by_32 = check_32lane_mismatch ? tf_vk_l0_alloc(vk, (size_t)n_tok * y_stride * 2u, &my_32) : -1;
    if (!my_m2) { fprintf(stderr, "oom\n"); exit(1); }

    float *xf = (float *)mx;
    for (size_t i = 0; i < (size_t)n_tok * K; ++i) xf[i] = randf(-1.2f, 1.2f);
    gen_p953_matrix(N, K, (uint8_t *)mw);
    memset(my_mb, 0x5A, (size_t)n_tok * y_stride * 2u);
    memset(my_m2, 0x5A, (size_t)n_tok * y_stride * 2u);
    if (my_32) memset(my_32, 0x5A, (size_t)n_tok * y_stride * 2u);

    int32_t b_mb[4] = { bx, bw, bw, by_mb };
    int32_t s_mb = tf_vk_l0_make_set(vk, P_SN64_MB, b_mb, 4);
    int32_t b_m2[4] = { bx_u, bw, bw, by_u };
    int32_t s_m2 = tf_vk_l0_make_set(vk, P_SN_M2, b_m2, 4);

    /* Run batched 64-lane p953_gemv_sn64_mb once across all n_tok */
    if (tf_vk_l0_begin(vk) != 0) exit(2);
    PcP953Mb pc_mb = { N, K, out_off, act_mode, 4u, y_stride, n_tok, 0u };
    tf_vk_l0_dispatch(vk, P_SN64_MB, s_mb, &pc_mb, sizeof(pc_mb), N, (n_tok + 3u) / 4u, 1u);
    if (check_32lane_mismatch) {
        int32_t b_32[4] = { bx, bw, bw, by_32 };
        int32_t s_32 = tf_vk_l0_make_set(vk, P_MB, b_32, 4);
        tf_vk_l0_dispatch(vk, P_MB, s_32, &pc_mb, sizeof(pc_mb), (N + 3u) / 4u, (n_tok + 3u) / 4u, 1u);
    }
    if (tf_vk_l0_submit_wait(vk) != 0) exit(2);

    /* Run per-pair 64-lane p953_gemv_sn_m2 baseline */
    for (uint32_t t = 0; t < n_tok; t += 2u) {
        memcpy(mx_u, xf + (size_t)t * K, 2u * K * 4u);
        memset(my_u, 0x5A, 2u * y_stride * 2u);
        if (tf_vk_l0_begin(vk) != 0) exit(2);
        PcP953M2 pc_m2 = { N, K, out_off, act_mode, 4u, y_stride };
        tf_vk_l0_dispatch(vk, P_SN_M2, s_m2, &pc_m2, sizeof(pc_m2), N, 1u, 1u);
        if (tf_vk_l0_submit_wait(vk) != 0) exit(2);
        memcpy((uint16_t *)my_m2 + (size_t)t * y_stride, my_u, 2u * y_stride * 2u);
    }

    size_t diffs = cmp_u16(label, (const uint16_t *)my_mb, (const uint16_t *)my_m2, (size_t)n_tok * y_stride, 1);
    if (check_32lane_mismatch) {
        size_t d32 = cmp_u16("diag_32lane_vs_sn_m2", (const uint16_t *)my_32, (const uint16_t *)my_m2, (size_t)n_tok * y_stride, 0);
        printf("  INFO %-40s (32-lane p953_gemv_mb vs 64-lane sn_m2: %zu/%zu BF16 diffs)\n",
               label, d32, (size_t)n_tok * y_stride);
    }
    printf("  %-4s %-40s (N=%u K=%u tok=%u act=%u diffs=%zu)\n",
           diffs == 0 ? "PASS" : "FAIL", label, N, K, n_tok, act_mode, diffs);
    free(my_m2);
    return diffs == 0 ? 0 : 1;
}

static int test_mb_vs_m2(void *vk, const char *label, uint32_t N, uint32_t K, uint32_t n_tok) {
    size_t rb = p953_row_bytes(K);
    void *mx, *mw, *my_mb, *mx_u, *my_u;
    int32_t bx = tf_vk_l0_alloc(vk, (size_t)n_tok * K * 4u, &mx);
    int32_t bw = tf_vk_l0_alloc(vk, (size_t)N * rb, &mw);
    int32_t by_mb = tf_vk_l0_alloc(vk, (size_t)n_tok * N * 2u, &my_mb);
    uint16_t *my_m2 = (uint16_t *)malloc((size_t)n_tok * N * 2u);
    int32_t bx_u = tf_vk_l0_alloc(vk, 2u * K * 4u, &mx_u);
    int32_t by_u = tf_vk_l0_alloc(vk, 2u * N * 2u, &my_u);
    if (!my_m2) { fprintf(stderr, "oom\n"); exit(1); }

    float *xf = (float *)mx;
    for (size_t i = 0; i < (size_t)n_tok * K; ++i) xf[i] = randf(-1.0f, 1.0f);
    gen_p953_matrix(N, K, (uint8_t *)mw);

    int32_t b_mb[4] = { bx, bw, bw, by_mb };
    int32_t s_mb = tf_vk_l0_make_set(vk, P_MB, b_mb, 4);
    int32_t b_m2[4] = { bx_u, bw, bw, by_u };
    int32_t s_m2 = tf_vk_l0_make_set(vk, P_M2, b_m2, 4);

    if (tf_vk_l0_begin(vk) != 0) exit(2);
    PcP953Mb pc_mb = { N, K, 0u, 0u, 4u, N, n_tok, 0u };
    tf_vk_l0_dispatch(vk, P_MB, s_mb, &pc_mb, sizeof(pc_mb), (N + 3u) / 4u, (n_tok + 3u) / 4u, 1u);
    if (tf_vk_l0_submit_wait(vk) != 0) exit(2);

    for (uint32_t t = 0; t < n_tok; t += 2u) {
        memcpy(mx_u, xf + (size_t)t * K, 2u * K * 4u);
        if (tf_vk_l0_begin(vk) != 0) exit(2);
        PcP953M2 pc_m2 = { N, K, 0u, 0u, 4u, N };
        tf_vk_l0_dispatch(vk, P_M2, s_m2, &pc_m2, sizeof(pc_m2), (N + 3u) / 4u, 1u, 1u);
        if (tf_vk_l0_submit_wait(vk) != 0) exit(2);
        memcpy((uint16_t *)my_m2 + (size_t)t * N, my_u, 2u * N * 2u);
    }

    size_t diffs = cmp_u16(label, (const uint16_t *)my_mb, (const uint16_t *)my_m2, (size_t)n_tok * N, 1);
    printf("  %-4s %-40s (N=%u K=%u tok=%u diffs=%zu)\n",
           diffs == 0 ? "PASS" : "FAIL", label, N, K, n_tok, diffs);
    free(my_m2);
    return diffs == 0 ? 0 : 1;
}

static int test_hc_up(void *vk, uint32_t hidden, uint32_t streams, uint32_t K, uint32_t n_tok) {
    uint32_t rows = hidden * streams;
    size_t rb = p953_row_bytes(K);
    void *mx, *mw, *mn, *my_mb, *mx_u, *mn_u, *my_u;
    int32_t bx = tf_vk_l0_alloc(vk, (size_t)n_tok * K * 4u, &mx);
    int32_t bw = tf_vk_l0_alloc(vk, (size_t)rows * rb, &mw);
    int32_t bn = tf_vk_l0_alloc(vk, (size_t)n_tok * rows * 2u, &mn);
    int32_t by_mb = tf_vk_l0_alloc(vk, (size_t)n_tok * hidden * 2u, &my_mb);
    uint16_t *my_m2 = (uint16_t *)malloc((size_t)n_tok * hidden * 2u);
    int32_t bx_u = tf_vk_l0_alloc(vk, 2u * K * 4u, &mx_u);
    int32_t bn_u = tf_vk_l0_alloc(vk, 2u * rows * 2u, &mn_u);
    int32_t by_u = tf_vk_l0_alloc(vk, 2u * hidden * 2u, &my_u);
    if (!my_m2) { fprintf(stderr, "oom\n"); exit(1); }

    float *xf = (float *)mx;
    for (size_t i = 0; i < (size_t)n_tok * K; ++i) xf[i] = randf(-1.0f, 1.0f);
    uint16_t *nf = (uint16_t *)mn;
    for (size_t i = 0; i < (size_t)n_tok * rows; ++i) nf[i] = f32_to_bf16(randf(-1.0f, 1.0f));
    gen_p953_matrix(rows, K, (uint8_t *)mw);

    int32_t b_mb[5] = { bx, bw, bw, bn, by_mb };
    int32_t s_mb = tf_vk_l0_make_set(vk, P_HC_UP_MB, b_mb, 5);
    int32_t b_m2[5] = { bx_u, bw, bw, bn_u, by_u };
    int32_t s_m2 = tf_vk_l0_make_set(vk, P_HC_UP_M2, b_m2, 5);

    if (tf_vk_l0_begin(vk) != 0) exit(2);
    PcUpMixMb pc_mb = { hidden, streams, K, n_tok, 0u };
    tf_vk_l0_dispatch(vk, P_HC_UP_MB, s_mb, &pc_mb, sizeof(pc_mb), (hidden + 7u) / 8u, (n_tok + 3u) / 4u, 1u);
    if (tf_vk_l0_submit_wait(vk) != 0) exit(2);

    for (uint32_t t = 0; t < n_tok; t += 2u) {
        memcpy(mx_u, xf + (size_t)t * K, 2u * K * 4u);
        memcpy(mn_u, nf + (size_t)t * rows, 2u * rows * 2u);
        if (tf_vk_l0_begin(vk) != 0) exit(2);
        PcUpMixM2 pc_m2 = { hidden, streams, K };
        tf_vk_l0_dispatch(vk, P_HC_UP_M2, s_m2, &pc_m2, sizeof(pc_m2), (hidden + 7u) / 8u, 1u, 1u);
        if (tf_vk_l0_submit_wait(vk) != 0) exit(2);
        memcpy((uint16_t *)my_m2 + (size_t)t * hidden, my_u, 2u * hidden * 2u);
    }

    size_t diffs = cmp_u16("hc_up_mix_p953_mb vs _m2", (const uint16_t *)my_mb, (const uint16_t *)my_m2, (size_t)n_tok * hidden, 1);
    printf("  %-4s %-40s (D=%u S=%u K=%u tok=%u diffs=%zu)\n",
           diffs == 0 ? "PASS" : "FAIL", "hc_up_mix_p953_mb vs _m2", hidden, streams, K, n_tok, diffs);
    free(my_m2);
    return diffs == 0 ? 0 : 1;
}

static int test_sh_gua(void *vk, uint32_t N, uint32_t K, uint32_t n_tok) {
    size_t rb = p953_row_bytes(K);
    void *mx, *mwg, *mwu, *my_mb, *mx_u, *my_u;
    int32_t bx = tf_vk_l0_alloc(vk, (size_t)n_tok * K * 4u, &mx);
    int32_t bwg = tf_vk_l0_alloc(vk, (size_t)N * rb, &mwg);
    int32_t bwu = tf_vk_l0_alloc(vk, (size_t)N * rb, &mwu);
    int32_t by_mb = tf_vk_l0_alloc(vk, (size_t)n_tok * N * 2u, &my_mb);
    uint16_t *my_m2 = (uint16_t *)malloc((size_t)n_tok * N * 2u);
    int32_t bx_u = tf_vk_l0_alloc(vk, 2u * K * 4u, &mx_u);
    int32_t by_u = tf_vk_l0_alloc(vk, 2u * N * 2u, &my_u);
    if (!my_m2) { fprintf(stderr, "oom\n"); exit(1); }

    float *xf = (float *)mx;
    for (size_t i = 0; i < (size_t)n_tok * K; ++i) xf[i] = randf(-1.0f, 1.0f);
    gen_p953_matrix(N, K, (uint8_t *)mwg);
    gen_p953_matrix(N, K, (uint8_t *)mwu);

    int32_t b_mb[6] = { bx, bwg, bwg, bwu, bwu, by_mb };
    int32_t s_mb = tf_vk_l0_make_set(vk, P_SH_GUA_MB, b_mb, 6);
    int32_t b_m2[6] = { bx_u, bwg, bwg, bwu, bwu, by_u };
    int32_t s_m2 = tf_vk_l0_make_set(vk, P_SH_GUA_M2, b_m2, 6);

    if (tf_vk_l0_begin(vk) != 0) exit(2);
    PcShGuaMb pc_mb = { N, K, n_tok };
    tf_vk_l0_dispatch(vk, P_SH_GUA_MB, s_mb, &pc_mb, sizeof(pc_mb), (N + 1u) / 2u, (n_tok + 3u) / 4u, 1u);
    if (tf_vk_l0_submit_wait(vk) != 0) exit(2);

    for (uint32_t t = 0; t < n_tok; t += 2u) {
        memcpy(mx_u, xf + (size_t)t * K, 2u * K * 4u);
        if (tf_vk_l0_begin(vk) != 0) exit(2);
        PcShGuaM2 pc_m2 = { N, K };
        tf_vk_l0_dispatch(vk, P_SH_GUA_M2, s_m2, &pc_m2, sizeof(pc_m2), (N + 3u) / 4u, 1u, 1u);
        if (tf_vk_l0_submit_wait(vk) != 0) exit(2);
        memcpy((uint16_t *)my_m2 + (size_t)t * N, my_u, 2u * N * 2u);
    }

    size_t diffs = cmp_u16("shared_gua_p953_mb vs _m2", (const uint16_t *)my_mb, (const uint16_t *)my_m2, (size_t)n_tok * N, 1);
    printf("  %-4s %-40s (N=%u K=%u tok=%u diffs=%zu)\n",
           diffs == 0 ? "PASS" : "FAIL", "shared_gua_p953_mb vs _m2", N, K, n_tok, diffs);
    free(my_m2);
    return diffs == 0 ? 0 : 1;
}

static int test_sh_down_rot512(void *vk, uint32_t N, uint32_t K, uint32_t n_tok) {
    size_t rb = p953_row_bytes(K);
    void *mx, *msgn, *mrot, *mw, *my_mb, *mx_u, *my_u;
    int32_t bx = tf_vk_l0_alloc(vk, (size_t)n_tok * K * 2u, &mx);
    int32_t bsgn = tf_vk_l0_alloc(vk, K, &msgn);
    int32_t brot = tf_vk_l0_alloc(vk, (size_t)n_tok * K * 4u, &mrot);
    int32_t bw = tf_vk_l0_alloc(vk, (size_t)N * rb, &mw);
    int32_t by_mb = tf_vk_l0_alloc(vk, (size_t)n_tok * N * 2u, &my_mb);
    uint16_t *my_m2 = (uint16_t *)malloc((size_t)n_tok * N * 2u);
    int32_t bx_u = tf_vk_l0_alloc(vk, 2u * K * 2u, &mx_u);
    int32_t by_u = tf_vk_l0_alloc(vk, 2u * N * 2u, &my_u);
    if (!my_m2) { fprintf(stderr, "oom\n"); exit(1); }

    uint16_t *xb = (uint16_t *)mx;
    for (size_t i = 0; i < (size_t)n_tok * K; ++i) xb[i] = f32_to_bf16(randf(-1.0f, 1.0f));
    int8_t *sg = (int8_t *)msgn;
    for (uint32_t i = 0; i < K; ++i) sg[i] = (xorshift32() & 1u) ? 1 : -1;
    gen_p953_matrix(N, K, (uint8_t *)mw);

    int32_t b_rot[3] = { bx, bsgn, brot };
    int32_t s_rot = tf_vk_l0_make_set(vk, P_TS_ROT_BF16, b_rot, 3);
    int32_t b_mb[4] = { brot, bw, bw, by_mb };
    int32_t s_mb = tf_vk_l0_make_set(vk, P_MB, b_mb, 4);
    int32_t b_m2[5] = { bx_u, bw, bw, bsgn, by_u };
    int32_t s_m2 = tf_vk_l0_make_set(vk, P_ROT512_M2, b_m2, 5);

    if (tf_vk_l0_begin(vk) != 0) exit(2);
    PcTsRot pc_r = { K, 512u, 1.0f / sqrtf(512.0f) };
    tf_vk_l0_dispatch(vk, P_TS_ROT_BF16, s_rot, &pc_r, sizeof(pc_r), K / 512u, n_tok, 1u);
    PcP953Mb pc_mb = { N, K, 0u, 0u, 4u, N, n_tok, 0u };
    tf_vk_l0_dispatch(vk, P_MB, s_mb, &pc_mb, sizeof(pc_mb), (N + 3u) / 4u, (n_tok + 3u) / 4u, 1u);
    if (tf_vk_l0_submit_wait(vk) != 0) exit(2);

    for (uint32_t t = 0; t < n_tok; t += 2u) {
        memcpy(mx_u, xb + (size_t)t * K, 2u * K * 2u);
        if (tf_vk_l0_begin(vk) != 0) exit(2);
        PcP953M2 pc_m2 = { N, K, 0u, 0u, 4u, N };
        tf_vk_l0_dispatch(vk, P_ROT512_M2, s_m2, &pc_m2, sizeof(pc_m2), (N + 3u) / 4u, 1u, 1u);
        if (tf_vk_l0_submit_wait(vk) != 0) exit(2);
        memcpy((uint16_t *)my_m2 + (size_t)t * N, my_u, 2u * N * 2u);
    }

    size_t diffs = cmp_u16("rot512+p953_mb vs rot512_m2", (const uint16_t *)my_mb, (const uint16_t *)my_m2, (size_t)n_tok * N, 1);
    printf("  %-4s %-40s (N=%u K=%u tok=%u diffs=%zu)\n",
           diffs == 0 ? "PASS" : "FAIL", "rot512+p953_mb vs rot512_m2", N, K, n_tok, diffs);
    free(my_m2);
    return diffs == 0 ? 0 : 1;
}

int main(void) {
    const char *spv_dir = getenv("TF_SPV_DIR");
    if (!spv_dir || !spv_dir[0]) spv_dir = "engine/vulkan_m1/shaders/spv";

    const char *names[P_COUNT] = {
        "p953_gemv_sn_m2.spv",
        "p953_gemv_sn64_mb.spv",
        "p953_gemv_m2.spv",
        "p953_gemv_mb.spv",
        "hc_up_mix_p953_m2.spv",
        "hc_up_mix_p953_mb.spv",
        "shared_gate_up_act_p953_m2.spv",
        "shared_gate_up_act_p953_mb.spv",
        "p953_gemv_rot512_m2.spv",
        "ts_rot_bf16.spv",
    };
    const uint32_t bindings[P_COUNT] = { 4, 4, 4, 4, 5, 5, 6, 6, 5, 3 };
    const uint32_t pc_bytes[P_COUNT] = { 24, 32, 24, 32, 12, 20, 8, 12, 24, 12 };

    TfVkSpv pipes[P_COUNT];
    uint32_t *words[P_COUNT];
    for (uint32_t i = 0; i < P_COUNT; ++i) {
        size_t len = 0;
        words[i] = load_spv(spv_dir, names[i], &len);
        pipes[i] = (TfVkSpv){ words[i], len, bindings[i], pc_bytes[i] };
    }

    void *vk = tf_vk_l0_open_ephemeral(pipes, P_COUNT);
    if (!vk) {
        fprintf(stderr, "tf_vk_l0_open_ephemeral failed\n");
        return 1;
    }

    int fail = 0;
    printf("=== P953 Batched Prefill 0-Bit-Exact Test ===\n");
    fail += test_sn64_vs_sn_m2(vk, "hc_down (N=256, K=8192, act=1)", 256u, 8192u, 1u, 0u, 256u, 18u, 1);
    fail += test_sn64_vs_sn_m2(vk, "unfused_qsa_kv (N=512, K=2048)", 512u, 2048u, 0u, 8192u, 9216u, 10u, 1);
    fail += test_mb_vs_m2(vk, "wout (N=2048, K=4096)", 2048u, 4096u, 18u);
    fail += test_mb_vs_m2(vk, "proj (N=1024, K=2048)", 1024u, 2048u, 18u);
    fail += test_hc_up(vk, 2048u, 4u, 256u, 18u);
    fail += test_sh_gua(vk, 512u, 2048u, 18u);
    fail += test_sh_down_rot512(vk, 2048u, 512u, 18u);

    tf_vk_l0_close(vk);
    for (uint32_t i = 0; i < P_COUNT; ++i) free(words[i]);

    if (fail == 0) {
        printf("PASS: all 7 P953 batched prefill suites are 0-bit-diff with M2 baselines\n");
        return 0;
    }
    fprintf(stderr, "FAIL: %d suite(s) had bit differences\n", fail);
    return 1;
}
