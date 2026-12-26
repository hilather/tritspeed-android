/* Host Vulkan 0-bit-diff exactness test for P953 ternary-body batched prefill kernels
 * (including Round 2 fast 4r x 4m 64-lane p953_gemv_sn64_mb_r2[_sg64] and full A1/A5 HC chains)
 * against their exact M2 per-unit baselines at full Qwen4 / Sinkguard shapes:
 *   D=2048, W=8192, LR=256, VW=4096, NQ=16, NKV=2, HD=256, MI=512, S=4.
 *
 * Robustness & 32-lane desktop (GTX 1050 Ti) compatibility:
 *   - Opens a fresh tf_vk_l0_open() context per test group (prints VK_CAPS device/subgroupSize,
 *     keeps slab usage bounded, checks every alloc/make_set/begin/submit return code).
 *   - Explicitly initializes every output buffer with a finite BF16 sentinel (0x3F80) and rejects
 *     any NaN/Inf in either output.
 *   - On 32-lane GPUs (e.g. GTX 1050 Ti), runs p953_gemv_sn64_mb_r2.spv (exact hw0+hw1 reduction tree
 *     identical to 64-lane Adreno 840) AND cross-checks act_mode=0 against an exact CPU IEEE-754
 *     fmaf() 64-lane reference. On 64-lane GPUs (tf_vk_l0_has_sg64 == 1), ALSO compiles and tests
 *     the zero-SLM, zero-barrier p953_gemv_sn64_mb_r2_sg64.spv directly.
 *   - Never creates descriptor sets inside tf_vk_l0_begin..submit.
 *
 * Build & run (desk host with NVIDIA Vulkan ICD):
 *   VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json \
 *   zig cc -O2 -Wall -Wextra -Werror -ffp-contract=off -DSLAB_BYTES='(128ull*1024ull*1024ull)' \
 *     -I"$VK_INC" -Iengine/vulkan_m1 tests/p953_batch_bitexact_test.c engine/vulkan_m1/vk_layer0.c \
 *     -lvulkan -lm -lpthread -ldl -o /tmp/p953_batch_bitexact_test && \
 *   VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json /tmp/p953_batch_bitexact_test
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

static int32_t alloc_ok(void *vk, size_t bytes, void **out_ptr) {
    int32_t id = tf_vk_l0_alloc(vk, bytes, out_ptr);
    if (id < 0 || !out_ptr || !*out_ptr) {
        fprintf(stderr, "tf_vk_l0_alloc(%zu) failed\n", bytes);
        exit(2);
    }
    return id;
}

static int32_t make_set_ok(void *vk, uint32_t pipe_id, const int32_t *bufs, uint32_t count) {
    int32_t id = tf_vk_l0_make_set(vk, pipe_id, bufs, count);
    if (id < 0) {
        fprintf(stderr, "tf_vk_l0_make_set(pipe=%u) failed\n", pipe_id);
        exit(2);
    }
    return id;
}

static void fill_u16_sentinel(uint16_t *dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = 0x3F80u; /* finite BF16 +1.0 */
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
static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u;
    if (exp == 0u) {
        if (mant == 0u) u = sign;
        else {
            float v = ldexpf((float)mant, -24);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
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
    if (!vals || !scales) { fprintf(stderr, "oom\n"); exit(1); }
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

/* Exact IEEE-754 FP32 64-lane CPU reference (act_mode == 0) matching S26 Adreno 840 reduction order. */
static float cpu_dec5(uint32_t w, int pos) {
    uint32_t raw = (w >> pos) & 31u;
    int v = (raw & 16u) ? (int)(raw | ~31u) : (int)raw;
    return (float)((v == 15) ? 17 : ((v == -15) ? -17 : v));
}
static float cpu_dot4_fma(const float w[4], const float x[4], float s) {
    s = fmaf(w[0], x[0], s);
    s = fmaf(w[1], x[1], s);
    s = fmaf(w[2], x[2], s);
    s = fmaf(w[3], x[3], s);
    return s;
}
static float cpu_xor_reduce32(const float in[32]) {
    float cur[32], nxt[32];
    memcpy(cur, in, sizeof(cur));
    for (uint32_t s = 16u; s >= 1u; s >>= 1u) {
        for (uint32_t i = 0; i < 32u; ++i) nxt[i] = cur[i] + cur[i ^ s];
        memcpy(cur, nxt, sizeof(cur));
    }
    return cur[0];
}
static void cpu_ref_sn64_act0(const float *X, const uint8_t *W, uint16_t *Y,
                              uint32_t N, uint32_t K, uint32_t out_off, uint32_t y_stride,
                              uint32_t n_tok, uint32_t tok_off) {
    size_t rb = p953_row_bytes(K);
    uint32_t K32 = K >> 5u;
    for (uint32_t loc = 0; loc < n_tok; ++loc) {
        uint32_t tok = tok_off + loc;
        const float *xt = X + (size_t)tok * K;
        for (uint32_t r = 0; r < N; ++r) {
            const uint8_t *rp = W + (size_t)r * rb;
            const uint16_t *sc = (const uint16_t *)(rp + K / 2u + K / 8u);
            float acc[64];
            for (uint32_t tid = 0; tid < 64u; ++tid) acc[tid] = 0.0f;
            for (uint32_t base = 0; base < K32; base += 64u) {
                for (uint32_t tid = 0; tid < 64u; ++tid) {
                    uint32_t wi = base + tid;
                    if (wi >= K32) continue;
                    const uint32_t *wa = (const uint32_t *)rp + wi * 4u;
                    uint32_t wb = ((const uint32_t *)(rp + K / 2u))[wi];
                    uint32_t hi10 = (wa[0] >> 30u) | ((wa[1] >> 28u) & 12u) |
                                    ((wa[2] >> 26u) & 48u) | ((wa[3] >> 24u) & 192u) |
                                    ((wb >> 22u) & 768u);
                    const float *x = xt + (size_t)wi * 32u;
                    float s = 0.0f, w[4];
                    w[0]=cpu_dec5(wa[0],0);  w[1]=cpu_dec5(wa[0],5);  w[2]=cpu_dec5(wa[0],10); w[3]=cpu_dec5(wa[0],15); s=cpu_dot4_fma(w,x+0,s);
                    w[0]=cpu_dec5(wa[0],20); w[1]=cpu_dec5(wa[0],25); w[2]=cpu_dec5(wa[1],0);  w[3]=cpu_dec5(wa[1],5);  s=cpu_dot4_fma(w,x+4,s);
                    w[0]=cpu_dec5(wa[1],10); w[1]=cpu_dec5(wa[1],15); w[2]=cpu_dec5(wa[1],20); w[3]=cpu_dec5(wa[1],25); s=cpu_dot4_fma(w,x+8,s);
                    w[0]=cpu_dec5(wa[2],0);  w[1]=cpu_dec5(wa[2],5);  w[2]=cpu_dec5(wa[2],10); w[3]=cpu_dec5(wa[2],15); s=cpu_dot4_fma(w,x+12,s);
                    w[0]=cpu_dec5(wa[2],20); w[1]=cpu_dec5(wa[2],25); w[2]=cpu_dec5(wa[3],0);  w[3]=cpu_dec5(wa[3],5);  s=cpu_dot4_fma(w,x+16,s);
                    w[0]=cpu_dec5(wa[3],10); w[1]=cpu_dec5(wa[3],15); w[2]=cpu_dec5(wa[3],20); w[3]=cpu_dec5(wa[3],25); s=cpu_dot4_fma(w,x+20,s);
                    w[0]=cpu_dec5(wb,0);     w[1]=cpu_dec5(wb,5);     w[2]=cpu_dec5(wb,10);    w[3]=cpu_dec5(wb,15);    s=cpu_dot4_fma(w,x+24,s);
                    w[0]=cpu_dec5(wb,20);    w[1]=cpu_dec5(wb,25);    w[2]=cpu_dec5(hi10,0);   w[3]=cpu_dec5(hi10,5);   s=cpu_dot4_fma(w,x+28,s);
                    acc[tid] = fmaf(s, f16_to_f32(sc[wi >> 3u]), acc[tid]);
                }
            }
            float res = cpu_xor_reduce32(acc) + cpu_xor_reduce32(acc + 32);
            Y[(size_t)tok * y_stride + out_off + r] = f32_to_bf16(res);
        }
    }
}

static size_t cmp_u16_strict(const char *tag, const uint16_t *a, const uint16_t *b, size_t n, int verbose) {
    size_t diffs = 0, nans_a = 0, nans_b = 0, first = 0;
    for (size_t i = 0; i < n; ++i) {
        int na = ((a[i] & 0x7F80u) == 0x7F80u);
        int nb = ((b[i] & 0x7F80u) == 0x7F80u);
        if (na) nans_a++;
        if (nb) nans_b++;
        if (a[i] != b[i] || na || nb) {
            if (diffs == 0) first = i;
            diffs++;
        }
    }
    if (diffs > 0 && verbose) {
        fprintf(stderr, "  FAIL %-44s diffs=%zu/%zu nans=(%zu,%zu) first=%zu (a=0x%04x/%.6g b=0x%04x/%.6g)\n",
                tag, diffs, n, nans_a, nans_b, first,
                a[first], bf16_to_f32(a[first]), b[first], bf16_to_f32(b[first]));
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
typedef struct { uint32_t hidden, streams, do_wb, round_hf; float eps; uint32_t inj_stride, tok_off; } PcWbNormRot;

enum {
    P_SN_M2 = 0,
    P_SN64_MB,
    P_SN64_MB_R2,
    P_M2,
    P_MB,
    P_HC_UP_M2,
    P_HC_UP_MB,
    P_SH_GUA_M2,
    P_SH_GUA_MB,
    P_ROT512_M2,
    P_TS_ROT_BF16,
    P_HC_WB_NORM_ROT,
    P_COUNT
};

static void fill_f32_with_edges(float *dst, size_t n, float lo, float hi) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t r = xorshift32() & 1023u;
        if (r == 0u) dst[i] = 0.0f;
        else if (r == 1u) dst[i] = -0.0f;
        else dst[i] = randf(lo, hi);
    }
}

static int test_sn64_suite(const TfVkSpv *pipes, const TfVkSpv *sg64_pipe, const char *label,
                           uint32_t N, uint32_t K, uint32_t act_mode,
                           uint32_t out_off, uint32_t y_stride,
                           uint32_t n_tok, uint32_t tok_off,
                           int check_32lane_diag, int check_cpu_ref) {
    void *vk = tf_vk_l0_open(pipes, P_COUNT);
    if (!vk) { fprintf(stderr, "tf_vk_l0_open failed\n"); exit(2); }
    int has_sg64 = tf_vk_l0_has_sg64(vk);

    uint32_t tot_tok = tok_off + n_tok;
    if ((tot_tok & 1u) != 0u) tot_tok++;
    size_t rb = p953_row_bytes(K);
    void *mx, *mw, *my_r1, *my_r2, *my_32 = NULL, *mx_u, *my_u;
    int32_t bx    = alloc_ok(vk, (size_t)tot_tok * K * 4u, &mx);
    int32_t bw    = alloc_ok(vk, (size_t)N * rb, &mw);
    int32_t by_r1 = alloc_ok(vk, (size_t)tot_tok * y_stride * 2u, &my_r1);
    int32_t by_r2 = alloc_ok(vk, (size_t)tot_tok * y_stride * 2u, &my_r2);
    int32_t bx_u  = alloc_ok(vk, 2u * K * 4u, &mx_u);
    int32_t by_u  = alloc_ok(vk, 2u * y_stride * 2u, &my_u);
    int32_t by_32 = check_32lane_diag ? alloc_ok(vk, (size_t)tot_tok * y_stride * 2u, &my_32) : -1;
    uint16_t *my_m2 = (uint16_t *)malloc((size_t)tot_tok * y_stride * 2u);
    if (!my_m2) { fprintf(stderr, "oom\n"); exit(1); }

    float *xf = (float *)mx;
    fill_f32_with_edges(xf, (size_t)tot_tok * K, -1.2f, 1.2f);
    gen_p953_matrix(N, K, (uint8_t *)mw);
    fill_u16_sentinel((uint16_t *)my_r1, (size_t)tot_tok * y_stride);
    fill_u16_sentinel((uint16_t *)my_r2, (size_t)tot_tok * y_stride);
    fill_u16_sentinel(my_m2, (size_t)tot_tok * y_stride);
    if (my_32) fill_u16_sentinel((uint16_t *)my_32, (size_t)tot_tok * y_stride);

    int32_t b_r1[4] = { bx, bw, bw, by_r1 };
    int32_t b_r2[4] = { bx, bw, bw, by_r2 };
    int32_t b_m2[4] = { bx_u, bw, bw, by_u };
    int32_t s_r1 = make_set_ok(vk, P_SN64_MB, b_r1, 4);
    int32_t s_r2 = make_set_ok(vk, P_SN64_MB_R2, b_r2, 4);
    int32_t s_m2 = make_set_ok(vk, P_SN_M2, b_m2, 4);
    int32_t s_32 = -1;
    if (check_32lane_diag) {
        int32_t b_32[4] = { bx, bw, bw, by_32 };
        s_32 = make_set_ok(vk, P_MB, b_32, 4);
    }

    if (tf_vk_l0_begin(vk) != 0) exit(2);
    PcP953Mb pc_mb = { N, K, out_off, act_mode, 4u, y_stride, n_tok, tok_off };
    tf_vk_l0_dispatch(vk, P_SN64_MB,    s_r1, &pc_mb, sizeof(pc_mb), N, (n_tok + 3u) / 4u, 1u);
    tf_vk_l0_dispatch(vk, P_SN64_MB_R2, s_r2, &pc_mb, sizeof(pc_mb), (N + 3u) / 4u, (n_tok + 3u) / 4u, 1u);
    if (check_32lane_diag) {
        tf_vk_l0_dispatch(vk, P_MB, s_32, &pc_mb, sizeof(pc_mb), (N + 3u) / 4u, (n_tok + 3u) / 4u, 1u);
    }
    if (tf_vk_l0_submit_wait(vk) != 0) exit(2);

    /* Per-pair baseline p953_gemv_sn_m2 over [tok_off .. tok_off + n_tok) */
    for (uint32_t loc = 0; loc < n_tok; loc += 2u) {
        uint32_t t0 = tok_off + loc;
        uint32_t cnt2 = (loc + 1u < n_tok) ? 2u : 1u;
        memcpy(mx_u, xf + (size_t)t0 * K, (size_t)cnt2 * K * 4u);
        if (cnt2 == 1u) memcpy((float *)mx_u + K, xf + (size_t)t0 * K, (size_t)K * 4u);
        fill_u16_sentinel((uint16_t *)my_u, 2u * y_stride);
        if (tf_vk_l0_begin(vk) != 0) exit(2);
        PcP953M2 pc_m2 = { N, K, out_off, act_mode, 4u, y_stride };
        tf_vk_l0_dispatch(vk, P_SN_M2, s_m2, &pc_m2, sizeof(pc_m2), N, 1u, 1u);
        if (tf_vk_l0_submit_wait(vk) != 0) exit(2);
        memcpy(my_m2 + (size_t)t0 * y_stride, my_u, (size_t)cnt2 * y_stride * 2u);
    }

    int fail = 0;
    size_t d_r1 = cmp_u16_strict("R1 sn64_mb vs sn_m2", (const uint16_t *)my_r1, my_m2, (size_t)tot_tok * y_stride, 1);
    size_t d_r2 = cmp_u16_strict("R2 sn64_mb_r2 vs sn_m2", (const uint16_t *)my_r2, my_m2, (size_t)tot_tok * y_stride, 1);
    if (d_r1 != 0 || d_r2 != 0) fail++;

    size_t d_cpu = 0;
    if (check_cpu_ref && act_mode == 0u) {
        uint16_t *my_cpu = (uint16_t *)malloc((size_t)tot_tok * y_stride * 2u);
        if (!my_cpu) exit(1);
        fill_u16_sentinel(my_cpu, (size_t)tot_tok * y_stride);
        cpu_ref_sn64_act0(xf, (const uint8_t *)mw, my_cpu, N, K, out_off, y_stride, n_tok, tok_off);
        d_cpu = cmp_u16_strict("R2 sn64_mb_r2 vs CPU-64L", (const uint16_t *)my_r2, my_cpu, (size_t)tot_tok * y_stride, 1);
        if (d_cpu != 0) fail++;
        free(my_cpu);
    }

    if (check_32lane_diag) {
        size_t d32 = cmp_u16_strict("diag_32lane", (const uint16_t *)my_32, my_m2, (size_t)tot_tok * y_stride, 0);
        printf("  INFO %-44s (32-lane p953_gemv_mb vs sn_m2: %zu BF16 diffs)\n", label, d32);
    }
    printf("  %-4s %-44s (N=%u K=%u off=%u tok=%u act=%u r1=%zu r2=%zu cpu64=%zu)\n",
           fail == 0 ? "PASS" : "FAIL", label, N, K, tok_off, n_tok, act_mode, d_r1, d_r2, d_cpu);

    /* If host has subgroupSizeControl + 64-lane support, compile & verify _sg64 at its real pipe slot
     * (VK_PIPE_P953_GEMV_SN64_MB_R2_SG64) so l0_ensure_pipe attaches requiredSubgroupSize=64.
     * On 32-lane or non-subgroup-control hosts, verify l0_ensure_pipe cleanly rejects _sg64 (-1). */
    static int printed_sg32_note = 0;
    if (!has_sg64 && !printed_sg32_note) {
        printed_sg32_note = 1;
        printf("  INFO host GPU lacks sg64 subgroupSizeControl (32-lane / no-ctrl fallback): verifying exact hw0+hw1 reduction tree via p953_gemv_sn64_mb_r2.spv + CPU 64-lane fmaf() reference; checking _sg64 guard.\n");
        if (sg64_pipe) {
            TfVkSpv sg_arr[VK_PIPE_COUNT];
            memset(sg_arr, 0, sizeof(sg_arr));
            sg_arr[VK_PIPE_P953_GEMV_SN64_MB_R2_SG64] = *sg64_pipe;
            void *vk64 = tf_vk_l0_open_ephemeral(sg_arr, VK_PIPE_COUNT);
            if (!vk64) { fprintf(stderr, "sg64 guard open failed\n"); exit(2); }
            int rc_guard = tf_vk_l0_compile_pipe(vk64, VK_PIPE_P953_GEMV_SN64_MB_R2_SG64);
            printf("  %-4s %-44s (compile _sg64 without sg64 ctrl -> rc=%d, expect -1)\n",
                   rc_guard == -1 ? "PASS" : "FAIL", "sg64_guard (rejects _sg64 without sg64 ctrl)", rc_guard);
            if (rc_guard != -1) fail++;
            tf_vk_l0_close(vk64);
        }
    }
    if (has_sg64 && sg64_pipe) {
        TfVkSpv sg_arr[VK_PIPE_COUNT];
        memset(sg_arr, 0, sizeof(sg_arr));
        sg_arr[VK_PIPE_P953_GEMV_SN64_MB_R2_SG64] = *sg64_pipe;
        void *vk64 = tf_vk_l0_open_ephemeral(sg_arr, VK_PIPE_COUNT);
        if (!vk64) { fprintf(stderr, "sg64 open failed\n"); exit(2); }
        if (tf_vk_l0_compile_pipe(vk64, VK_PIPE_P953_GEMV_SN64_MB_R2_SG64) != 0) {
            fprintf(stderr, "sg64 lazy compile failed\n");
            exit(2);
        }
        void *mx64, *mw64, *my64;
        int32_t bx64 = alloc_ok(vk64, (size_t)tot_tok * K * 4u, &mx64);
        int32_t bw64 = alloc_ok(vk64, (size_t)N * rb, &mw64);
        int32_t by64 = alloc_ok(vk64, (size_t)tot_tok * y_stride * 2u, &my64);
        memcpy(mx64, xf, (size_t)tot_tok * K * 4u);
        memcpy(mw64, mw, (size_t)N * rb);
        fill_u16_sentinel((uint16_t *)my64, (size_t)tot_tok * y_stride);
        int32_t b64[4] = { bx64, bw64, bw64, by64 };
        int32_t s64 = make_set_ok(vk64, VK_PIPE_P953_GEMV_SN64_MB_R2_SG64, b64, 4);
        if (tf_vk_l0_begin(vk64) != 0) exit(2);
        tf_vk_l0_dispatch(vk64, VK_PIPE_P953_GEMV_SN64_MB_R2_SG64, s64, &pc_mb, sizeof(pc_mb), (N + 3u) / 4u, (n_tok + 3u) / 4u, 1u);
        if (tf_vk_l0_submit_wait(vk64) != 0) exit(2);
        size_t d_sg = cmp_u16_strict("R2_SG64 vs sn_m2", (const uint16_t *)my64, my_m2, (size_t)tot_tok * y_stride, 1);
        printf("  %-4s %-44s (native sg64 zero-SLM/barrier diffs=%zu)\n",
               d_sg == 0 ? "PASS" : "FAIL", label, d_sg);
        if (d_sg != 0) fail++;
        tf_vk_l0_close(vk64);
    }

    free(my_m2);
    tf_vk_l0_close(vk);
    return fail;
}

/* Full A1 (do_wb=0) & A5 (do_wb=1) hyper-connection chain:
 *   hc_wb_norm_rot -> p953_gemv_sn64_mb_r2 -> ts_rot_bf16(256) -> hc_up_mix_p953_mb
 * vs per-pair unbatched M2 path:
 *   hc_wb_norm_rot(2) -> p953_gemv_sn_m2 -> ts_rot_bf16(256, 2) -> hc_up_mix_p953_m2 */
static int test_full_hc_chain(const TfVkSpv *pipes, uint32_t do_wb, uint32_t n_tok) {
    const uint32_t D = 2048u, S = 4u, W = D * S, LR = 256u, INJ_STRIDE = 128u;
    void *vk = tf_vk_l0_open(pipes, P_COUNT);
    if (!vk) { fprintf(stderr, "tf_vk_l0_open failed\n"); exit(2); }

    void *ph_mb, *ph_u, *pbr, *pbr_u, *pinj, *pinj_u, *pnw, *ps2k, *ps256;
    void *pnorm_mb, *pnorm_u, *prot_mb, *prot_u, *plow_mb, *plow_u, *plrot_mb, *plrot_u;
    void *pmix_mb, *pmix_u, *pwdn, *pwup;

    int32_t bh_mb   = alloc_ok(vk, (size_t)n_tok * W * 2u, &ph_mb);
    int32_t bh_u    = alloc_ok(vk, 2u * W * 2u, &ph_u);
    int32_t bbr     = alloc_ok(vk, (size_t)n_tok * D * 2u, &pbr);
    int32_t bbr_u   = alloc_ok(vk, 2u * D * 2u, &pbr_u);
    int32_t binj    = alloc_ok(vk, (size_t)n_tok * INJ_STRIDE * 2u, &pinj);
    int32_t binj_u  = alloc_ok(vk, 2u * INJ_STRIDE * 2u, &pinj_u);
    int32_t bnw     = alloc_ok(vk, (size_t)W * 4u, &pnw);
    int32_t bs2k    = alloc_ok(vk, D, &ps2k);
    int32_t bs256   = alloc_ok(vk, LR, &ps256);
    int32_t bnorm_mb= alloc_ok(vk, (size_t)n_tok * W * 2u, &pnorm_mb);
    int32_t bnorm_u = alloc_ok(vk, 2u * W * 2u, &pnorm_u);
    int32_t brot_mb = alloc_ok(vk, (size_t)n_tok * W * 4u, &prot_mb);
    int32_t brot_u  = alloc_ok(vk, 2u * W * 4u, &prot_u);
    int32_t blow_mb = alloc_ok(vk, (size_t)n_tok * LR * 2u, &plow_mb);
    int32_t blow_u  = alloc_ok(vk, 2u * LR * 2u, &plow_u);
    int32_t blrot_mb= alloc_ok(vk, (size_t)n_tok * LR * 4u, &plrot_mb);
    int32_t blrot_u = alloc_ok(vk, 2u * LR * 4u, &plrot_u);
    int32_t bmix_mb = alloc_ok(vk, (size_t)n_tok * D * 2u, &pmix_mb);
    int32_t bmix_u  = alloc_ok(vk, 2u * D * 2u, &pmix_u);
    int32_t bwdn    = alloc_ok(vk, (size_t)LR * p953_row_bytes(W), &pwdn);
    int32_t bwup    = alloc_ok(vk, (size_t)W * p953_row_bytes(LR), &pwup);

    uint16_t *h_init = (uint16_t *)malloc((size_t)n_tok * W * 2u);
    uint16_t *h_m2   = (uint16_t *)malloc((size_t)n_tok * W * 2u);
    uint16_t *low_m2 = (uint16_t *)malloc((size_t)n_tok * LR * 2u);
    uint16_t *mix_m2 = (uint16_t *)malloc((size_t)n_tok * D * 2u);
    if (!h_init || !h_m2 || !low_m2 || !mix_m2) exit(1);

    for (size_t i = 0; i < (size_t)n_tok * W; ++i) h_init[i] = f32_to_bf16(randf(-1.5f, 1.5f));
    memcpy(ph_mb, h_init, (size_t)n_tok * W * 2u);
    for (size_t i = 0; i < (size_t)n_tok * D; ++i) ((uint16_t *)pbr)[i] = f32_to_bf16(randf(-1.0f, 1.0f));
    for (size_t i = 0; i < (size_t)n_tok * INJ_STRIDE; ++i) ((uint16_t *)pinj)[i] = f32_to_bf16(randf(-0.5f, 0.5f));
    for (uint32_t i = 0; i < W; ++i) ((float *)pnw)[i] = randf(0.5f, 1.5f);
    for (uint32_t i = 0; i < D; ++i) ((int8_t *)ps2k)[i] = (xorshift32() & 1u) ? 1 : -1;
    for (uint32_t i = 0; i < LR; ++i) ((int8_t *)ps256)[i] = (xorshift32() & 1u) ? 1 : -1;
    gen_p953_matrix(LR, W, (uint8_t *)pwdn);
    gen_p953_matrix(W, LR, (uint8_t *)pwup);

    fill_u16_sentinel((uint16_t *)plow_mb, (size_t)n_tok * LR);
    fill_u16_sentinel((uint16_t *)pmix_mb, (size_t)n_tok * D);
    fill_u16_sentinel(low_m2, (size_t)n_tok * LR);
    fill_u16_sentinel(mix_m2, (size_t)n_tok * D);

    int32_t s_wn_mb  = make_set_ok(vk, P_HC_WB_NORM_ROT, (int32_t[]){ bh_mb, bbr, binj, bnw, bnorm_mb, bs2k, brot_mb }, 7);
    int32_t s_dn_mb  = make_set_ok(vk, P_SN64_MB_R2,     (int32_t[]){ brot_mb, bwdn, bwdn, blow_mb }, 4);
    int32_t s_r256_mb= make_set_ok(vk, P_TS_ROT_BF16,    (int32_t[]){ blow_mb, bs256, blrot_mb }, 3);
    int32_t s_up_mb  = make_set_ok(vk, P_HC_UP_MB,       (int32_t[]){ blrot_mb, bwup, bwup, bnorm_mb, bmix_mb }, 5);

    int32_t s_wn_u   = make_set_ok(vk, P_HC_WB_NORM_ROT, (int32_t[]){ bh_u, bbr_u, binj_u, bnw, bnorm_u, bs2k, brot_u }, 7);
    int32_t s_dn_u   = make_set_ok(vk, P_SN_M2,          (int32_t[]){ brot_u, bwdn, bwdn, blow_u }, 4);
    int32_t s_r256_u = make_set_ok(vk, P_TS_ROT_BF16,    (int32_t[]){ blow_u, bs256, blrot_u }, 3);
    int32_t s_up_u   = make_set_ok(vk, P_HC_UP_M2,       (int32_t[]){ blrot_u, bwup, bwup, bnorm_u, bmix_u }, 5);

    /* Batched R2 HC stage */
    PcWbNormRot pc_wn = { D, S, do_wb, 1u, 1e-6f, INJ_STRIDE, 0u };
    PcP953Mb pc_dn_mb = { LR, W, 0u, 1u, S, LR, n_tok, 0u };
    PcTsRot pc_r256   = { LR, 256u, 1.0f / 16.0f };
    PcUpMixMb pc_up_mb= { D, S, LR, n_tok, 0u };
    if (tf_vk_l0_begin(vk) != 0) exit(2);
    tf_vk_l0_dispatch(vk, P_HC_WB_NORM_ROT, s_wn_mb,   &pc_wn,    sizeof(pc_wn),    S, n_tok, 1u);
    tf_vk_l0_dispatch(vk, P_SN64_MB_R2,     s_dn_mb,   &pc_dn_mb, sizeof(pc_dn_mb), (LR + 3u) / 4u, (n_tok + 3u) / 4u, 1u);
    tf_vk_l0_dispatch(vk, P_TS_ROT_BF16,    s_r256_mb, &pc_r256,  sizeof(pc_r256),  1u, n_tok, 1u);
    tf_vk_l0_dispatch(vk, P_HC_UP_MB,       s_up_mb,   &pc_up_mb, sizeof(pc_up_mb), (D + 7u) / 8u, (n_tok + 3u) / 4u, 1u);
    if (tf_vk_l0_submit_wait(vk) != 0) exit(2);

    /* Per-pair unbatched M2 HC stage */
    PcP953M2 pc_dn_u = { LR, W, 0u, 1u, S, LR };
    PcUpMixM2 pc_up_u= { D, S, LR };
    for (uint32_t t = 0; t < n_tok; t += 2u) {
        memcpy(ph_u, h_init + (size_t)t * W, 2u * W * 2u);
        memcpy(pbr_u, (const uint16_t *)pbr + (size_t)t * D, 2u * D * 2u);
        memcpy(pinj_u, (const uint16_t *)pinj + (size_t)t * INJ_STRIDE, 2u * INJ_STRIDE * 2u);
        if (tf_vk_l0_begin(vk) != 0) exit(2);
        tf_vk_l0_dispatch(vk, P_HC_WB_NORM_ROT, s_wn_u,   &pc_wn,   sizeof(pc_wn),   S, 2u, 1u);
        tf_vk_l0_dispatch(vk, P_SN_M2,          s_dn_u,   &pc_dn_u, sizeof(pc_dn_u), LR, 1u, 1u);
        tf_vk_l0_dispatch(vk, P_TS_ROT_BF16,    s_r256_u, &pc_r256, sizeof(pc_r256), 1u, 2u, 1u);
        tf_vk_l0_dispatch(vk, P_HC_UP_M2,       s_up_u,   &pc_up_u, sizeof(pc_up_u), (D + 7u) / 8u, 1u, 1u);
        if (tf_vk_l0_submit_wait(vk) != 0) exit(2);
        memcpy(h_m2   + (size_t)t * W,  ph_u,   2u * W * 2u);
        memcpy(low_m2 + (size_t)t * LR, plow_u, 2u * LR * 2u);
        memcpy(mix_m2 + (size_t)t * D,  pmix_u, 2u * D * 2u);
    }

    const char *tag = do_wb ? "A5 full HC chain (do_wb=1)" : "A1 full HC chain (do_wb=0)";
    size_t d_h   = cmp_u16_strict("HC chain H",   (const uint16_t *)ph_mb,   h_m2,   (size_t)n_tok * W, 1);
    size_t d_low = cmp_u16_strict("HC chain LOW", (const uint16_t *)plow_mb, low_m2, (size_t)n_tok * LR, 1);
    size_t d_mix = cmp_u16_strict("HC chain MIX", (const uint16_t *)pmix_mb, mix_m2, (size_t)n_tok * D, 1);
    int fail = (d_h != 0 || d_low != 0 || d_mix != 0) ? 1 : 0;
    printf("  %-4s %-44s (tok=%u H=%zu LOW=%zu MIX=%zu)\n",
           fail == 0 ? "PASS" : "FAIL", tag, n_tok, d_h, d_low, d_mix);

    free(h_init); free(h_m2); free(low_m2); free(mix_m2);
    tf_vk_l0_close(vk);
    return fail;
}

static int test_mb_vs_m2(const TfVkSpv *pipes, const char *label, uint32_t N, uint32_t K, uint32_t n_tok) {
    void *vk = tf_vk_l0_open(pipes, P_COUNT);
    if (!vk) { fprintf(stderr, "tf_vk_l0_open failed\n"); exit(2); }
    size_t rb = p953_row_bytes(K);
    void *mx, *mw, *my_mb, *mx_u, *my_u;
    int32_t bx    = alloc_ok(vk, (size_t)n_tok * K * 4u, &mx);
    int32_t bw    = alloc_ok(vk, (size_t)N * rb, &mw);
    int32_t by_mb = alloc_ok(vk, (size_t)n_tok * N * 2u, &my_mb);
    int32_t bx_u  = alloc_ok(vk, 2u * K * 4u, &mx_u);
    int32_t by_u  = alloc_ok(vk, 2u * N * 2u, &my_u);
    uint16_t *my_m2 = (uint16_t *)malloc((size_t)n_tok * N * 2u);
    if (!my_m2) exit(1);

    float *xf = (float *)mx;
    for (size_t i = 0; i < (size_t)n_tok * K; ++i) xf[i] = randf(-1.0f, 1.0f);
    gen_p953_matrix(N, K, (uint8_t *)mw);
    fill_u16_sentinel((uint16_t *)my_mb, (size_t)n_tok * N);
    fill_u16_sentinel(my_m2, (size_t)n_tok * N);

    int32_t s_mb = make_set_ok(vk, P_MB, (int32_t[]){ bx, bw, bw, by_mb }, 4);
    int32_t s_m2 = make_set_ok(vk, P_M2, (int32_t[]){ bx_u, bw, bw, by_u }, 4);

    if (tf_vk_l0_begin(vk) != 0) exit(2);
    PcP953Mb pc_mb = { N, K, 0u, 0u, 4u, N, n_tok, 0u };
    tf_vk_l0_dispatch(vk, P_MB, s_mb, &pc_mb, sizeof(pc_mb), (N + 3u) / 4u, (n_tok + 3u) / 4u, 1u);
    if (tf_vk_l0_submit_wait(vk) != 0) exit(2);

    for (uint32_t t = 0; t < n_tok; t += 2u) {
        memcpy(mx_u, xf + (size_t)t * K, 2u * K * 4u);
        fill_u16_sentinel((uint16_t *)my_u, 2u * N);
        if (tf_vk_l0_begin(vk) != 0) exit(2);
        PcP953M2 pc_m2 = { N, K, 0u, 0u, 4u, N };
        tf_vk_l0_dispatch(vk, P_M2, s_m2, &pc_m2, sizeof(pc_m2), (N + 3u) / 4u, 1u, 1u);
        if (tf_vk_l0_submit_wait(vk) != 0) exit(2);
        memcpy(my_m2 + (size_t)t * N, my_u, 2u * N * 2u);
    }

    size_t diffs = cmp_u16_strict(label, (const uint16_t *)my_mb, my_m2, (size_t)n_tok * N, 1);
    printf("  %-4s %-44s (N=%u K=%u tok=%u diffs=%zu)\n",
           diffs == 0 ? "PASS" : "FAIL", label, N, K, n_tok, diffs);
    free(my_m2);
    tf_vk_l0_close(vk);
    return diffs == 0 ? 0 : 1;
}

static int test_sh_mlp(const TfVkSpv *pipes, uint32_t n_tok) {
    const uint32_t D = 2048u, MI = 512u;
    void *vk = tf_vk_l0_open(pipes, P_COUNT);
    if (!vk) { fprintf(stderr, "tf_vk_l0_open failed\n"); exit(2); }
    int fail = 0;

    /* shared_gate_up_act_p953_mb vs _m2 */
    {
        size_t rb = p953_row_bytes(D);
        void *mx, *mwg, *mwu, *my_mb, *mx_u, *my_u;
        int32_t bx    = alloc_ok(vk, (size_t)n_tok * D * 4u, &mx);
        int32_t bwg   = alloc_ok(vk, (size_t)MI * rb, &mwg);
        int32_t bwu   = alloc_ok(vk, (size_t)MI * rb, &mwu);
        int32_t by_mb = alloc_ok(vk, (size_t)n_tok * MI * 2u, &my_mb);
        int32_t bx_u  = alloc_ok(vk, 2u * D * 4u, &mx_u);
        int32_t by_u  = alloc_ok(vk, 2u * MI * 2u, &my_u);
        uint16_t *my_m2 = (uint16_t *)malloc((size_t)n_tok * MI * 2u);
        if (!my_m2) exit(1);

        float *xf = (float *)mx;
        for (size_t i = 0; i < (size_t)n_tok * D; ++i) xf[i] = randf(-1.0f, 1.0f);
        gen_p953_matrix(MI, D, (uint8_t *)mwg);
        gen_p953_matrix(MI, D, (uint8_t *)mwu);
        fill_u16_sentinel((uint16_t *)my_mb, (size_t)n_tok * MI);
        fill_u16_sentinel(my_m2, (size_t)n_tok * MI);

        int32_t s_mb = make_set_ok(vk, P_SH_GUA_MB, (int32_t[]){ bx, bwg, bwg, bwu, bwu, by_mb }, 6);
        int32_t s_m2 = make_set_ok(vk, P_SH_GUA_M2, (int32_t[]){ bx_u, bwg, bwg, bwu, bwu, by_u }, 6);

        if (tf_vk_l0_begin(vk) != 0) exit(2);
        PcShGuaMb pc_mb = { MI, D, n_tok };
        tf_vk_l0_dispatch(vk, P_SH_GUA_MB, s_mb, &pc_mb, sizeof(pc_mb), (MI + 1u) / 2u, (n_tok + 3u) / 4u, 1u);
        if (tf_vk_l0_submit_wait(vk) != 0) exit(2);

        for (uint32_t t = 0; t < n_tok; t += 2u) {
            memcpy(mx_u, xf + (size_t)t * D, 2u * D * 4u);
            fill_u16_sentinel((uint16_t *)my_u, 2u * MI);
            if (tf_vk_l0_begin(vk) != 0) exit(2);
            PcShGuaM2 pc_m2 = { MI, D };
            tf_vk_l0_dispatch(vk, P_SH_GUA_M2, s_m2, &pc_m2, sizeof(pc_m2), (MI + 3u) / 4u, 1u, 1u);
            if (tf_vk_l0_submit_wait(vk) != 0) exit(2);
            memcpy(my_m2 + (size_t)t * MI, my_u, 2u * MI * 2u);
        }
        size_t diffs = cmp_u16_strict("shared_gua_p953_mb vs _m2", (const uint16_t *)my_mb, my_m2, (size_t)n_tok * MI, 1);
        printf("  %-4s %-44s (N=%u K=%u tok=%u diffs=%zu)\n",
               diffs == 0 ? "PASS" : "FAIL", "shared_gua_p953_mb vs _m2", MI, D, n_tok, diffs);
        if (diffs != 0) fail++;
        free(my_m2);
    }

    /* ts_rot_bf16(B=512) + p953_gemv_mb(K=512) vs p953_gemv_rot512_m2 */
    {
        size_t rb = p953_row_bytes(MI);
        void *mx, *msgn, *mrot, *mw, *my_mb, *mx_u, *my_u;
        int32_t bx    = alloc_ok(vk, (size_t)n_tok * MI * 2u, &mx);
        int32_t bsgn  = alloc_ok(vk, MI, &msgn);
        int32_t brot  = alloc_ok(vk, (size_t)n_tok * MI * 4u, &mrot);
        int32_t bw    = alloc_ok(vk, (size_t)D * rb, &mw);
        int32_t by_mb = alloc_ok(vk, (size_t)n_tok * D * 2u, &my_mb);
        int32_t bx_u  = alloc_ok(vk, 2u * MI * 2u, &mx_u);
        int32_t by_u  = alloc_ok(vk, 2u * D * 2u, &my_u);
        uint16_t *my_m2 = (uint16_t *)malloc((size_t)n_tok * D * 2u);
        if (!my_m2) exit(1);

        uint16_t *xb = (uint16_t *)mx;
        for (size_t i = 0; i < (size_t)n_tok * MI; ++i) xb[i] = f32_to_bf16(randf(-1.0f, 1.0f));
        for (uint32_t i = 0; i < MI; ++i) ((int8_t *)msgn)[i] = (xorshift32() & 1u) ? 1 : -1;
        gen_p953_matrix(D, MI, (uint8_t *)mw);
        fill_u16_sentinel((uint16_t *)my_mb, (size_t)n_tok * D);
        fill_u16_sentinel(my_m2, (size_t)n_tok * D);

        int32_t s_rot = make_set_ok(vk, P_TS_ROT_BF16, (int32_t[]){ bx, bsgn, brot }, 3);
        int32_t s_mb  = make_set_ok(vk, P_MB,          (int32_t[]){ brot, bw, bw, by_mb }, 4);
        int32_t s_m2  = make_set_ok(vk, P_ROT512_M2,   (int32_t[]){ bx_u, bw, bw, bsgn, by_u }, 5);

        if (tf_vk_l0_begin(vk) != 0) exit(2);
        PcTsRot pc_r = { MI, 512u, 1.0f / sqrtf(512.0f) };
        tf_vk_l0_dispatch(vk, P_TS_ROT_BF16, s_rot, &pc_r, sizeof(pc_r), 1u, n_tok, 1u);
        PcP953Mb pc_mb = { D, MI, 0u, 0u, 4u, D, n_tok, 0u };
        tf_vk_l0_dispatch(vk, P_MB, s_mb, &pc_mb, sizeof(pc_mb), (D + 3u) / 4u, (n_tok + 3u) / 4u, 1u);
        if (tf_vk_l0_submit_wait(vk) != 0) exit(2);

        for (uint32_t t = 0; t < n_tok; t += 2u) {
            memcpy(mx_u, xb + (size_t)t * MI, 2u * MI * 2u);
            fill_u16_sentinel((uint16_t *)my_u, 2u * D);
            if (tf_vk_l0_begin(vk) != 0) exit(2);
            PcP953M2 pc_m2 = { D, MI, 0u, 0u, 4u, D };
            tf_vk_l0_dispatch(vk, P_ROT512_M2, s_m2, &pc_m2, sizeof(pc_m2), (D + 3u) / 4u, 1u, 1u);
            if (tf_vk_l0_submit_wait(vk) != 0) exit(2);
            memcpy(my_m2 + (size_t)t * D, my_u, 2u * D * 2u);
        }
        size_t diffs = cmp_u16_strict("rot512+p953_mb vs rot512_m2", (const uint16_t *)my_mb, my_m2, (size_t)n_tok * D, 1);
        printf("  %-4s %-44s (N=%u K=%u tok=%u diffs=%zu)\n",
               diffs == 0 ? "PASS" : "FAIL", "rot512+p953_mb vs rot512_m2", D, MI, n_tok, diffs);
        if (diffs != 0) fail++;
        free(my_m2);
    }

    tf_vk_l0_close(vk);
    return fail;
}

int main(void) {
    const char *spv_dir = getenv("TF_SPV_DIR");
    if (!spv_dir || !spv_dir[0]) spv_dir = "engine/vulkan_m1/shaders/spv";

    const char *names[P_COUNT] = {
        "p953_gemv_sn_m2.spv",
        "p953_gemv_sn64_mb.spv",
        "p953_gemv_sn64_mb_r2.spv",
        "p953_gemv_m2.spv",
        "p953_gemv_mb.spv",
        "hc_up_mix_p953_m2.spv",
        "hc_up_mix_p953_mb.spv",
        "shared_gate_up_act_p953_m2.spv",
        "shared_gate_up_act_p953_mb.spv",
        "p953_gemv_rot512_m2.spv",
        "ts_rot_bf16.spv",
        "hc_wb_norm_rot.spv",
    };
    const uint32_t bindings[P_COUNT] = { 4, 4, 4, 4, 4, 5, 5, 6, 6, 5, 3, 7 };
    const uint32_t pc_bytes[P_COUNT] = { 24, 32, 32, 24, 32, 12, 20, 8, 12, 24, 12, 28 };

    TfVkSpv pipes[P_COUNT];
    uint32_t *words[P_COUNT];
    for (uint32_t i = 0; i < P_COUNT; ++i) {
        size_t len = 0;
        words[i] = load_spv(spv_dir, names[i], &len);
        pipes[i] = (TfVkSpv){ words[i], len, bindings[i], pc_bytes[i] };
    }
    size_t sg64_len = 0;
    uint32_t *sg64_words = load_spv(spv_dir, "p953_gemv_sn64_mb_r2_sg64.spv", &sg64_len);
    TfVkSpv sg64_pipe = { sg64_words, sg64_len, 4u, 32u };

    printf("=== P953 Batched Prefill 0-Bit-Exact Test (Round 2) ===\n");
    int fail = 0;
    fail += test_sn64_suite(pipes, &sg64_pipe, "hc_down (N=256, K=8192, act=1)", 256u, 8192u, 1u, 0u, 256u, 18u, 0u, 1, 0);
    fail += test_sn64_suite(pipes, &sg64_pipe, "unfused_qsa_kv (N=512, K=2048, act=0)", 512u, 2048u, 0u, 8192u, 9216u, 10u, 0u, 1, 1);
    fail += test_sn64_suite(pipes, &sg64_pipe, "odd_N_tail1 (N=259, K=2048, tok=1, off=3)", 259u, 2048u, 0u, 64u, 384u, 1u, 3u, 0, 1);
    fail += test_sn64_suite(pipes, &sg64_pipe, "odd_N_tail3 (N=259, K=2048, tok=7, off=2)", 259u, 2048u, 1u, 0u, 259u, 7u, 2u, 0, 0);
    fail += test_full_hc_chain(pipes, 0u, 10u);
    fail += test_full_hc_chain(pipes, 1u, 10u);
    fail += test_mb_vs_m2(pipes, "wout (N=2048, K=4096)", 2048u, 4096u, 18u);
    fail += test_mb_vs_m2(pipes, "proj (N=1024, K=2048)", 1024u, 2048u, 18u);
    fail += test_sh_mlp(pipes, 18u);

    for (uint32_t i = 0; i < P_COUNT; ++i) free(words[i]);
    free(sg64_words);

    if (fail == 0) {
        printf("PASS: all 10 P953 batched prefill suites are 0-bit-diff with M2 baselines (0 NaNs)\n");
        return 0;
    }
    fprintf(stderr, "FAIL: %d suite(s) failed\n", fail);
    return 1;
}
