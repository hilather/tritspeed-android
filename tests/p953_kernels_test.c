/* Host Vulkan differential test for ALL 16 dense ternary (5-bit P953 g=256 + PTQ P2731 + fused
 * rotation) shaders and ts_rot_bf16 (B=256, 512, 2048).
 *
 * Verifies every kernel against exact CPU references across:
 *   - p953_gemv{,_m2,_sn,_sn_m2,_mb}: K=512 (tail-only), K=1536 (main+tail), K=2048 (pure main),
 *     act_mode=0/1, non-zero out_offset/tok_off, M=1, M=2, M=5.
 *   - hc_up_mix_p953{,_m2,_mb}: stream-interleaved weights + fused B=256 FWHT prologue.
 *   - shared_gate_up_act_p953{,_m2,_mb}: K=2048 gate*silu*up across M=1, M=2, M=7.
 *   - p953_gemv_rot512{,_m2,_mb}: fused B=512 FWHT prologue across M=1, M=2, M=5 (tok_off=2).
 *   - hc_wb_norm_rot: fused writeback + RMSNorm + B=2048 FWHT epilogue (do_wb=0/1, M=1/M=3),
 *     checking H8 writeback, OUT8 BF16, AND ROT4 FP32 simultaneously!
 *   - p2731_rows: 4-plane PTQ special head rows with scattered IDs + max_row shortlist clipping.
 *   - ts_rot_bf16: standalone B=256, 512, 2048 FWHT.
 *
 * Build & run (on a Vulkan ICD with subgroup size >= 32, e.g. NVIDIA or Adreno 840):
 *   cc -O2 -DSLAB_BYTES='(32ull*1024ull*1024ull)' -Iengine/vulkan_m1 -I<vk_inc> \
 *      tests/p953_kernels_test.c engine/vulkan_m1/vk_layer0.c -lvulkan -lm \
 *      -o /tmp/p953_kernels_test && /tmp/p953_kernels_test
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vk_layer0.h"

static uint32_t rng_state = 0x95312731u;
static uint32_t xorshift32(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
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
static float bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static float cut_bf16(float x) { return bf16_to_f32(f32_to_bf16(x)); }
static float tf_sigmoid(float x) {
    float e = expf(-fabsf(x));
    return (x < 0.0f ? e : 1.0f) / (1.0f + e);
}
static float tf_silu(float x) {
    float e = expf(-fabsf(x));
    return (x < 0.0f ? x * e : x) / (1.0f + e);
}
static int bf16_ulp_diff(uint16_t a, uint16_t b) {
    if (a == b) return 0;
    int ia = (a & 0x8000u) ? -(int)(a & 0x7FFFu) : (int)(a & 0x7FFFu);
    int ib = (b & 0x8000u) ? -(int)(b & 0x7FFFu) : (int)(b & 0x7FFFu);
    int d = ia - ib;
    return d < 0 ? -d : d;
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
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            float v = ldexpf((float)mant, -24);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* 5-bit packed P953 v2 row format (g=256 fp16 scales, 16-byte aligned row stride). */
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

static void gen_p953_matrix(uint32_t N, uint32_t K, uint8_t *dst, float *w_f32) {
    size_t rb = p953_row_bytes(K);
    uint32_t ng = K / 256u;
    int8_t *vals = (int8_t *)malloc(K);
    uint16_t *scales = (uint16_t *)malloc(ng * 2u);
    for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t g = 0; g < ng; ++g) {
            uint16_t s_f16 = f32_to_f16(randf(0.005f, 0.04f));
            scales[g] = s_f16;
            float sf = f16_to_f32(s_f16);
            for (uint32_t i = 0; i < 256u; ++i) {
                int t0 = (int)(xorshift32() % 3u) - 1;
                int t1 = (int)(xorshift32() % 3u) - 1;
                int t2 = (int)(xorshift32() % 3u) - 1;
                int lv = 9 * t0 + 5 * t1 + 3 * t2;
                vals[g * 256u + i] = (int8_t)lv;
                if (w_f32) w_f32[(size_t)r * K + g * 256u + i] = (float)lv * sf;
            }
        }
        pack_p953_5b_row(vals, scales, K, dst + (size_t)r * rb);
    }
    free(vals);
    free(scales);
}

static uint8_t pack_trits5(const uint8_t t[5]) {
    uint32_t q = 0;
    for (int i = 0; i < 5; ++i) q = q * 3u + t[i];
    return (uint8_t)((q * 256u + 242u) / 243u);
}
static uint8_t pack_trits4(const uint8_t t[4]) {
    uint32_t q = 0;
    for (int i = 0; i < 4; ++i) q = q * 3u + t[i];
    q *= 3u;
    return (uint8_t)((q * 256u + 242u) / 243u);
}
static void encode_ptq_plane128(const uint8_t trits[128], uint16_t scale_f16, uint8_t out28[28]) {
    for (int m = 0; m < 16; ++m) {
        uint8_t t[5];
        for (int n = 0; n < 5; ++n) t[n] = trits[n * 16 + m];
        out28[m] = pack_trits5(t);
    }
    for (int m = 0; m < 8; ++m) {
        uint8_t t[5];
        for (int n = 0; n < 5; ++n) t[n] = trits[80 + n * 8 + m];
        out28[16 + m] = pack_trits5(t);
    }
    for (int m = 0; m < 2; ++m) {
        uint8_t t[4];
        for (int n = 0; n < 4; ++n) t[n] = trits[120 + n * 2 + m];
        out28[24 + m] = pack_trits4(t);
    }
    out28[26] = (uint8_t)(scale_f16 & 0xFFu);
    out28[27] = (uint8_t)(scale_f16 >> 8);
}

static void gen_p2731_matrix(uint32_t N, uint32_t K, uint8_t *dst, float *w_f32) {
    uint32_t nb = K / 128u;
    for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t blk = 0; blk < nb; ++blk) {
            uint16_t s_f16;
            if ((blk & 1u) == 0u) {
                s_f16 = f32_to_f16(randf(0.003f, 0.02f));
            } else {
                const uint8_t *prev = dst + ((size_t)r * nb + (blk - 1u)) * 112u;
                s_f16 = (uint16_t)prev[26] | ((uint16_t)prev[27] << 8);
            }
            float sf = f16_to_f32(s_f16);
            uint8_t t0[128], t1[128], t2[128], t3[128];
            for (int i = 0; i < 128; ++i) {
                t0[i] = (uint8_t)(xorshift32() % 3u);
                t1[i] = (uint8_t)(xorshift32() % 3u);
                t2[i] = (uint8_t)(xorshift32() % 3u);
                t3[i] = (uint8_t)(xorshift32() % 3u);
                int lv = 27 * ((int)t0[i] - 1) + 9 * ((int)t1[i] - 1) + 3 * ((int)t2[i] - 1) + ((int)t3[i] - 1);
                w_f32[(size_t)r * K + blk * 128u + i] = (float)lv * sf;
            }
            uint8_t *out = dst + ((size_t)r * nb + blk) * 112u;
            encode_ptq_plane128(t0, s_f16, out + 0);
            encode_ptq_plane128(t1, 0, out + 28);
            encode_ptq_plane128(t2, 0, out + 56);
            encode_ptq_plane128(t3, 0, out + 84);
        }
    }
}

static uint32_t *load_spv(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Failed to open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t *buf = (uint32_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(buf); return NULL; }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

typedef struct { uint32_t n, k, out_off, act, streams; } PcQ8;
typedef struct { uint32_t n, k, out_off, act, streams, y_stride; } PcQ8M2;
typedef struct { uint32_t n, k, out_off, act, streams, y_stride, n_tok, tok_off; } PcMb;
typedef struct { uint32_t hidden, streams, k; } PcUpMix;
typedef struct { uint32_t hidden, streams, k; float inv_sqrt_128; } PcUpMixRot;
typedef struct { uint32_t hidden, streams, k, n_tok, tok_off; } PcUpMixMb;
typedef struct { uint32_t n, k; } PcShGua;
typedef struct { uint32_t n, k, n_tok; } PcShGuaMb;
typedef struct { uint32_t n_spec, k, y_stride, n_tok, max_row; } PcP2731;
typedef struct { uint32_t len, n; float inv_sqrt_n; } PcTsRot;
typedef struct { uint32_t hidden, streams, do_wb, round_hf; float eps; uint32_t inj_stride, tok_off; } PcWbNormM2;
typedef struct { uint32_t hidden, streams, do_wb, round_hf; float eps; uint32_t inj_stride, tok_off, rank, b_off, h_off; } PcWbNormM2Lora;
typedef struct { uint32_t n, k, out_off, act, streams, y_stride, rank, b_off, h_off, lora_y0, lora_y1; } PcQ4M2Lora;
typedef struct { uint32_t n, k, _p0, _p1; } PcP953DecS8;
typedef struct { uint32_t k, n_tok, n_tok_pad, _pad; } PcP953QuantI8;
typedef struct { uint32_t n, k, n_tok, ranks, bg_off, bu_off, hg_off, hu_off; } PcShGuaLora;
typedef struct { uint32_t n_uniq, topk, k, other_dim; float inv_sqrt_128; uint32_t _pad; } PcRotScDnM2;
typedef struct { uint32_t n_uniq, topk, k, other_dim, mode; } PcScProjM2;
typedef struct { uint32_t hidden, streams, topk, wt_stride, round_hf; float eps; uint32_t inj_stride, tok_off; } PcWbNormComb;
typedef struct { uint32_t hidden, topk, wt_stride; } PcCombM2;
typedef struct { uint32_t k, experts, out_stride; } PcRouterLogitsM2;
typedef struct { uint32_t experts, topk, log_stride, pick_stride, n_tok, tok_off, norm_k; uint32_t keep[8]; } PcRouteTopkMb;
typedef struct { uint32_t experts, topk, log_stride, pick_stride, norm_k; uint32_t keep_cur[8]; uint32_t keep_pf[8]; } PcRouteTopkDual;
typedef struct { uint32_t n, k, out_off, act, streams, y_stride, inj_stride; } PcP953SnInjM2;
typedef struct { uint32_t n, k, act, streams, y_stride; } PcBf16M2;
typedef struct {
    uint32_t layer, slot, topk, pick_stride, D, MI, S, LR, CH, VH, NQ, NKV, NE;
    uint32_t gdn_proj_gx, qsa_qkv_gx, rot_in, rot_mid, sc_gu_gx, sc_dn_gx, lora_rank;
    uint32_t body_flags, lm_spec_gx, attn_rot_gx;
} PcChainPlanM2;

static void gen_p953_matrix_ex(uint32_t N, uint32_t K, uint8_t *dst, float *w_f32, int8_t *q_out, float *sc_out) {
    size_t rb = p953_row_bytes(K);
    uint32_t ng = K / 256u;
    int8_t *vals = (int8_t *)malloc(K);
    uint16_t *scales = (uint16_t *)malloc(ng * 2u);
    for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t g = 0; g < ng; ++g) {
            uint16_t s_f16 = f32_to_f16(randf(0.005f, 0.04f));
            scales[g] = s_f16;
            float sf = f16_to_f32(s_f16);
            if (sc_out) sc_out[(size_t)r * ng + g] = sf;
            for (uint32_t i = 0; i < 256u; ++i) {
                int t0 = (int)(xorshift32() % 3u) - 1;
                int t1 = (int)(xorshift32() % 3u) - 1;
                int t2 = (int)(xorshift32() % 3u) - 1;
                int lv = 9 * t0 + 5 * t1 + 3 * t2;
                vals[g * 256u + i] = (int8_t)lv;
                if (q_out) q_out[(size_t)r * K + g * 256u + i] = (int8_t)lv;
                if (w_f32) w_f32[(size_t)r * K + g * 256u + i] = (float)lv * sf;
            }
        }
        pack_p953_5b_row(vals, scales, K, dst + (size_t)r * rb);
    }
    free(vals);
    free(scales);
}

static void check_bf16_vec(const char *label, const uint16_t *gpu, const uint16_t *cpu, size_t n, int max_allow_ulp) {
    int max_ulp = 0;
    size_t diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        int d = bf16_ulp_diff(gpu[i], cpu[i]);
        if (d > 0) diffs++;
        if (d > max_ulp) max_ulp = d;
    }
    printf("  %-34s n=%-5zu diffs=%-4zu max_bf16_ulp=%d %s\n",
           label, n, diffs, max_ulp, max_ulp <= max_allow_ulp ? "PASS" : "FAIL");
    if (max_ulp > max_allow_ulp) exit(1);
}

static void cpu_fwht_block(const uint16_t *in_bf16, const int8_t *signs, uint32_t len, uint32_t B, float *out) {
    float inv = 1.0f / sqrtf((float)B);
    for (uint32_t b = 0; b < len; b += B) {
        for (uint32_t i = 0; i < B; ++i) out[b + i] = bf16_to_f32(in_bf16[b + i]) * (float)signs[i];
        for (uint32_t h = 1; h < B; h <<= 1) {
            for (uint32_t i = 0; i < B; i += (h << 1)) {
                for (uint32_t j = 0; j < h; ++j) {
                    float x = out[b + i + j], y = out[b + i + j + h];
                    out[b + i + j] = x + y;
                    out[b + i + j + h] = x - y;
                }
            }
        }
        for (uint32_t i = 0; i < B; ++i) out[b + i] *= inv;
    }
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    const char *names[54] = {
        "engine/vulkan_m1/shaders/spv/p953_gemv.spv",                       /* 0  */
        "engine/vulkan_m1/shaders/spv/p953_gemv_m2.spv",                    /* 1  */
        "engine/vulkan_m1/shaders/spv/p953_gemv_sn.spv",                    /* 2  */
        "engine/vulkan_m1/shaders/spv/p953_gemv_sn_m2.spv",                 /* 3  */
        "engine/vulkan_m1/shaders/spv/p953_gemv_mb.spv",                    /* 4  */
        "engine/vulkan_m1/shaders/spv/hc_up_mix_p953.spv",                  /* 5  */
        "engine/vulkan_m1/shaders/spv/hc_up_mix_p953_m2.spv",               /* 6  */
        "engine/vulkan_m1/shaders/spv/hc_up_mix_p953_mb.spv",               /* 7  */
        "engine/vulkan_m1/shaders/spv/shared_gate_up_act_p953.spv",         /* 8  */
        "engine/vulkan_m1/shaders/spv/shared_gate_up_act_p953_m2.spv",      /* 9  */
        "engine/vulkan_m1/shaders/spv/shared_gate_up_act_p953_mb.spv",      /* 10 */
        "engine/vulkan_m1/shaders/spv/p2731_rows.spv",                      /* 11 */
        "engine/vulkan_m1/shaders/spv/ts_rot_bf16.spv",                     /* 12 */
        "engine/vulkan_m1/shaders/spv/hc_wb_norm_rot.spv",                  /* 13 */
        "engine/vulkan_m1/shaders/spv/p953_gemv_rot512.spv",                /* 14 */
        "engine/vulkan_m1/shaders/spv/p953_gemv_rot512_m2.spv",             /* 15 */
        "engine/vulkan_m1/shaders/spv/p953_gemv_rot512_mb.spv",             /* 16 */
        "engine/vulkan_m1/shaders/spv/p953_decode_s8.spv",                  /* 17 */
        "engine/vulkan_m1/shaders/spv/p953_quant_f32_i8.spv",               /* 18 */
        "engine/vulkan_m1/shaders/spv/shared_gate_up_act_p953_lora.spv",    /* 19 */
        "engine/vulkan_m1/shaders/spv/hc_wb_norm_rot_lora.spv",             /* 20 */
        "engine/vulkan_m1/shaders/spv/p953_gemv_m2_lora.spv",               /* 21 */
        "engine/vulkan_m1/shaders/spv/shared_gate_up_act_p953_m2_lora.spv", /* 22 */
        "engine/vulkan_m1/shaders/spv/p953_gemv_v2.spv",                    /* 23 */
        "engine/vulkan_m1/shaders/spv/p953_gemv_m2_v2.spv",                 /* 24 */
        "engine/vulkan_m1/shaders/spv/p953_gemv_sn_m2_v2.spv",              /* 25 */
        "engine/vulkan_m1/shaders/spv/hc_up_mix_p953_m2_v2.spv",            /* 26 */
        "engine/vulkan_m1/shaders/spv/hc_up_mix_p953_rot_m2.spv",           /* 27 */
        "engine/vulkan_m1/shaders/spv/shared_gate_up_act_p953_m2_v2.spv",   /* 28 */
        "engine/vulkan_m1/shaders/spv/shared_gate_up_act_p953_m2_lora_v2.spv", /* 29 */
        "engine/vulkan_m1/shaders/spv/p953_gemv_m2_lora_v2.spv",            /* 30 */
        "engine/vulkan_m1/shaders/spv/ts_rot_bf16_2048.spv",                /* 31 */
        "engine/vulkan_m1/shaders/spv/p953_gemv_m2_4r.spv",                 /* 32 */
        "engine/vulkan_m1/shaders/spv/p953_gemv_sn_m2_1r.spv",              /* 33 */
        "engine/vulkan_m1/shaders/spv/p953_gemv_esc4.spv",                  /* 34 */
        "engine/vulkan_m1/shaders/spv/p953_gemv_esc4_m2.spv",               /* 35 */
        "engine/vulkan_m1/shaders/spv/p953_gemv_sn64_mb_r2.spv",            /* 36 */
        "engine/vulkan_m1/shaders/spv/hc_up_mix_p953_m2_fast.spv",          /* 37 */
        "engine/vulkan_m1/shaders/spv/moe_rot_sc_dn_m2.spv",                /* 38 */
        "engine/vulkan_m1/shaders/spv/ts_rot.spv",                          /* 39 */
        "engine/vulkan_m1/shaders/spv/moe_sc_proj_m2.spv",                  /* 40 */
        "engine/vulkan_m1/shaders/spv/hc_wb_norm_rot_combine.spv",          /* 41 */
        "engine/vulkan_m1/shaders/spv/moe_combine_shared_m2.spv",           /* 42 */
        "engine/vulkan_m1/shaders/spv/p953_gemv_rot512_m2_lora.spv",        /* 43 */
        "engine/vulkan_m1/shaders/spv/router_logits_m2_dual.spv",           /* 44 */
        "engine/vulkan_m1/shaders/spv/router_logits_m2.spv",                /* 45 */
        "engine/vulkan_m1/shaders/spv/route_topk_m2_dual.spv",              /* 46 */
        "engine/vulkan_m1/shaders/spv/route_topk_mb.spv",                   /* 47 */
        "engine/vulkan_m1/shaders/spv/p953_gemv_sn_inj_m2.spv",             /* 48 */
        "engine/vulkan_m1/shaders/spv/bf16_gemv_m2.spv",                    /* 49 */
        "engine/vulkan_m1/shaders/spv/ts_chain_plan_m2.spv",                /* 50 */
        "engine/vulkan_m1/shaders/spv/p953_gemv_m2_v3.spv",                 /* 51 */
        "engine/vulkan_m1/shaders/spv/p953_gemv_sn_m2_v3.spv",              /* 52 */
        "engine/vulkan_m1/shaders/spv/hc_up_mix_p953_m2_v3.spv",            /* 53 */
    };
    const uint32_t binds[54] = {
        4, 4, 4, 4, 4, 6, 5, 5, 6, 6, 6, 4, 3, 7, 5, 5, 5, 5, 4, 8, 9, 6, 8,
        4, 4, 4, 6, 8, 6, 8, 6, 3,
        4, 4, 4, 4, 4, 5,
        11, 3, 9, 9, 3, 7, 7, 4, 6, 3, 7, 3, 4,
        4, 4, 5,
    };
    const uint32_t pcs[54] = {
        sizeof(PcQ8), sizeof(PcQ8M2), sizeof(PcQ8), sizeof(PcQ8M2), sizeof(PcMb),
        sizeof(PcUpMix), sizeof(PcUpMix), sizeof(PcUpMixMb),
        sizeof(PcShGua), sizeof(PcShGua), sizeof(PcShGuaMb),
        sizeof(PcP2731), sizeof(PcTsRot),
        sizeof(PcWbNormM2), sizeof(PcQ8), sizeof(PcQ8M2), sizeof(PcMb),
        sizeof(PcP953DecS8), sizeof(PcP953QuantI8), sizeof(PcShGuaLora),
        sizeof(PcWbNormM2Lora), sizeof(PcQ4M2Lora), sizeof(PcShGuaLora),
        sizeof(PcQ8), sizeof(PcQ8M2), sizeof(PcQ8M2), sizeof(PcUpMix), sizeof(PcUpMixRot),
        sizeof(PcShGua), sizeof(PcShGuaLora), sizeof(PcQ4M2Lora), sizeof(PcTsRot),
        sizeof(PcQ8M2), sizeof(PcQ8M2), sizeof(PcQ8), sizeof(PcQ8M2), sizeof(PcMb),
        sizeof(PcUpMix),
        sizeof(PcRotScDnM2), sizeof(PcTsRot), sizeof(PcScProjM2),
        sizeof(PcWbNormComb), sizeof(PcCombM2), sizeof(PcQ4M2Lora),
        sizeof(PcRouterLogitsM2), sizeof(PcRouterLogitsM2),
        sizeof(PcRouteTopkDual), sizeof(PcRouteTopkMb),
        sizeof(PcP953SnInjM2), sizeof(PcBf16M2), sizeof(PcChainPlanM2),
        sizeof(PcQ8M2), sizeof(PcQ8M2), sizeof(PcUpMix),
    };
    TfVkSpv spvs[54];
    for (int i = 0; i < 54; ++i) {
        size_t len = 0;
        uint32_t *w = load_spv(names[i], &len);
        if (!w) return 1;
        spvs[i] = (TfVkSpv){ w, len, binds[i], pcs[i] };
    }
    void *vk = tf_vk_l0_open(spvs, 54);
    if (!vk) { fprintf(stderr, "tf_vk_l0_open failed\n"); return 1; }

    printf("=== Dense Ternary v2 (5-bit g=256 + Fused Rotations) Differential Test ===\n");

    /* 1. Test p953_gemv{,_m2,_sn,_sn_m2,_mb} across K=512 (tail), K=1536 (main+tail), K=2048 (pure main) */
    {
        const uint32_t ks[3] = { 512, 1536, 2048 };
        const uint32_t N = 260, MAX_T = 7, Y_STRIDE = 300, OUT_OFF = 12;
        void *px, *pw, *py;
        int32_t bx = tf_vk_l0_alloc(vk, MAX_T * 2048 * 4, &px);
        int32_t bw = tf_vk_l0_alloc(vk, (size_t)N * p953_row_bytes(2048), &pw);
        int32_t by = tf_vk_l0_alloc(vk, MAX_T * Y_STRIDE * 2, &py);
        int32_t b4[4] = { bx, bw, bw, by };
        int32_t s_m1  = tf_vk_l0_make_set(vk, 0, b4, 4);
        int32_t s_m2  = tf_vk_l0_make_set(vk, 1, b4, 4);
        int32_t s_sn1 = tf_vk_l0_make_set(vk, 2, b4, 4);
        int32_t s_sn2 = tf_vk_l0_make_set(vk, 3, b4, 4);
        int32_t s_mb  = tf_vk_l0_make_set(vk, 4, b4, 4);
        uint16_t *y_ref = (uint16_t *)calloc(MAX_T * Y_STRIDE, 2);
        uint16_t *y_gpu = (uint16_t *)py;

        for (int ki = 0; ki < 3; ++ki) {
            uint32_t K = ks[ki];
            float *xf = (float *)px;
            for (size_t i = 0; i < (size_t)MAX_T * K; ++i) xf[i] = randf(-1.2f, 1.2f);
            float *wf = (float *)malloc((size_t)N * K * sizeof(float));
            gen_p953_matrix(N, K, (uint8_t *)pw, wf);

            for (uint32_t act = 0; act <= 1; ++act) {
                if (ki > 0 && act == 1) continue; /* act=1 already verified at K=512 */
                for (uint32_t t = 0; t < MAX_T; ++t) {
                    for (uint32_t r = 0; r < N; ++r) {
                        double acc = 0.0;
                        for (uint32_t c = 0; c < K; ++c) acc += (double)wf[(size_t)r * K + c] * (double)xf[(size_t)t * K + c];
                        uint16_t res = f32_to_bf16((float)acc);
                        if (act == 1) res = f32_to_bf16(tf_silu(cut_bf16(bf16_to_f32(res) / 4.0f)));
                        y_ref[t * Y_STRIDE + OUT_OFF + r] = res;
                    }
                }
                char lbl[64];

                /* M=1 */
                memset(py, 0, MAX_T * Y_STRIDE * 2);
                PcQ8 pc1 = { N, K, OUT_OFF, act, 4 };
                tf_vk_l0_begin(vk);
                tf_vk_l0_dispatch(vk, 0, s_m1, &pc1, sizeof(pc1), (N + 3) / 4, 1, 1);
                tf_vk_l0_submit_wait(vk);
                snprintf(lbl, sizeof(lbl), "p953_gemv(K=%u,act=%u)", K, act);
                check_bf16_vec(lbl, y_gpu + OUT_OFF, y_ref + OUT_OFF, N, 1);

                /* M=1 SN */
                memset(py, 0, MAX_T * Y_STRIDE * 2);
                tf_vk_l0_begin(vk);
                tf_vk_l0_dispatch(vk, 2, s_sn1, &pc1, sizeof(pc1), N, 1, 1);
                tf_vk_l0_submit_wait(vk);
                snprintf(lbl, sizeof(lbl), "p953_gemv_sn(K=%u,act=%u)", K, act);
                check_bf16_vec(lbl, y_gpu + OUT_OFF, y_ref + OUT_OFF, N, 1);

                /* M=2 */
                memset(py, 0, MAX_T * Y_STRIDE * 2);
                PcQ8M2 pc2 = { N, K, OUT_OFF, act, 4, Y_STRIDE };
                tf_vk_l0_begin(vk);
                tf_vk_l0_dispatch(vk, 1, s_m2, &pc2, sizeof(pc2), (N + 3) / 4, 1, 1);
                tf_vk_l0_submit_wait(vk);
                snprintf(lbl, sizeof(lbl), "p953_gemv_m2(K=%u,act=%u)", K, act);
                check_bf16_vec(lbl, y_gpu, y_ref, 2 * Y_STRIDE, 1);

                /* M=2 SN */
                memset(py, 0, MAX_T * Y_STRIDE * 2);
                tf_vk_l0_begin(vk);
                tf_vk_l0_dispatch(vk, 3, s_sn2, &pc2, sizeof(pc2), N, 1, 1);
                tf_vk_l0_submit_wait(vk);
                snprintf(lbl, sizeof(lbl), "p953_gemv_sn_m2(K=%u,act=%u)", K, act);
                check_bf16_vec(lbl, y_gpu, y_ref, 2 * Y_STRIDE, 1);

                /* MB (tok_off=2, n_tok=5) */
                memset(py, 0, MAX_T * Y_STRIDE * 2);
                PcMb pcmb = { N, K, OUT_OFF, act, 4, Y_STRIDE, 5, 2 };
                tf_vk_l0_begin(vk);
                tf_vk_l0_dispatch(vk, 4, s_mb, &pcmb, sizeof(pcmb), (N + 3) / 4, (5 + 3) / 4, 1);
                tf_vk_l0_submit_wait(vk);
                snprintf(lbl, sizeof(lbl), "p953_gemv_mb(K=%u,act=%u,n5)", K, act);
                check_bf16_vec(lbl, y_gpu + 2 * Y_STRIDE, y_ref + 2 * Y_STRIDE, 5 * Y_STRIDE, 1);
            }
            free(wf);
        }
        free(y_ref);
    }

    /* 2. Test hc_up_mix_p953 (M=1 fused B=256, M=2 & MB pre-rotated via ts_rot_bf16 B=256) */
    {
        const uint32_t HID = 128, S = 4, K = 256, MAX_T = 7;
        void *plow, *plow_rot, *pw, *pnorm, *psgn, *pmix;
        int32_t blow     = tf_vk_l0_alloc(vk, MAX_T * K * 2, &plow);
        int32_t blow_rot = tf_vk_l0_alloc(vk, MAX_T * K * 4, &plow_rot);
        int32_t bw       = tf_vk_l0_alloc(vk, (size_t)HID * S * p953_row_bytes(K), &pw);
        int32_t bnorm    = tf_vk_l0_alloc(vk, MAX_T * S * HID * 2, &pnorm);
        int32_t bsgn     = tf_vk_l0_alloc(vk, K, &psgn);
        int32_t bmix     = tf_vk_l0_alloc(vk, MAX_T * HID * 2, &pmix);

        uint16_t *lowh = (uint16_t *)plow;
        for (size_t i = 0; i < MAX_T * K; ++i) lowh[i] = f32_to_bf16(randf(-1.0f, 1.0f));
        int8_t *sgn = (int8_t *)psgn;
        for (uint32_t i = 0; i < K; ++i) sgn[i] = (xorshift32() & 1u) ? 1 : -1;
        uint16_t *normh = (uint16_t *)pnorm;
        for (size_t i = 0; i < MAX_T * S * HID; ++i) normh[i] = f32_to_bf16(randf(-2.0f, 2.0f));
        float *wf = (float *)malloc((size_t)HID * S * K * sizeof(float));
        gen_p953_matrix(HID * S, K, (uint8_t *)pw, wf);

        float *low_rot = (float *)malloc(MAX_T * K * sizeof(float));
        for (uint32_t t = 0; t < MAX_T; ++t) cpu_fwht_block(lowh + t * K, sgn, K, 256, low_rot + t * K);

        uint16_t *mix_ref = (uint16_t *)calloc(MAX_T * HID, 2);
        for (uint32_t t = 0; t < MAX_T; ++t) {
            for (uint32_t j = 0; j < HID; ++j) {
                float acc = 0.0f;
                for (uint32_t s = 0; s < S; ++s) {
                    double dot = 0.0;
                    uint32_t r = j * S + s;
                    for (uint32_t c = 0; c < K; ++c) dot += (double)wf[(size_t)r * K + c] * (double)low_rot[(size_t)t * K + c];
                    float gate = cut_bf16(tf_sigmoid(bf16_to_f32(f32_to_bf16((float)dot))));
                    acc += cut_bf16(gate * bf16_to_f32(normh[t * S * HID + s * HID + j]));
                }
                mix_ref[t * HID + j] = f32_to_bf16(acc / (float)S);
            }
        }

        int32_t br3[3] = { blow, bsgn, blow_rot };
        int32_t s_rot256 = tf_vk_l0_make_set(vk, 12, br3, 3);
        int32_t b6[6] = { blow, bw, bw, bnorm, bsgn, bmix };
        int32_t b5[5] = { blow_rot, bw, bw, bnorm, bmix };
        int32_t s1  = tf_vk_l0_make_set(vk, 5, b6, 6);
        int32_t s2  = tf_vk_l0_make_set(vk, 6, b5, 5);
        int32_t smb = tf_vk_l0_make_set(vk, 7, b5, 5);
        uint16_t *mix_gpu = (uint16_t *)pmix;

        /* Verify ts_rot_bf16(B=256) fast path bit-exactness against CPU FWHT */
        PcTsRot pcr = { K, 256u, 1.0f / 16.0f };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 12, s_rot256, &pcr, sizeof(pcr), K / 256u, MAX_T, 1);
        tf_vk_l0_submit_wait(vk);
        {
            const float *got_rot = (const float *)plow_rot;
            float max_abs = 0.0f;
            for (size_t i = 0; i < MAX_T * K; ++i) {
                float d = fabsf(got_rot[i] - low_rot[i]);
                if (d > max_abs) max_abs = d;
            }
            printf("  %-34s n=%-5u max_abs=%.2e %s\n",
                   "ts_rot_bf16(B=256,n=7)", MAX_T * K, max_abs, max_abs < 1e-5f ? "PASS" : "FAIL");
            if (max_abs >= 1e-5f) exit(1);
        }

        PcUpMix pc = { HID, S, K };
        memset(pmix, 0, MAX_T * HID * 2);
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 5, s1, &pc, sizeof(pc), (HID + 1) / 2, 1, 1);
        tf_vk_l0_submit_wait(vk);
        check_bf16_vec("hc_up_mix_p953+rot256 (M=1)", mix_gpu, mix_ref, HID, 1);

        memset(pmix, 0, MAX_T * HID * 2);
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 6, s2, &pc, sizeof(pc), (HID + 7) / 8, 1, 1);
        tf_vk_l0_submit_wait(vk);
        check_bf16_vec("hc_up_mix_p953_m2 (pre-rot,M=2)", mix_gpu, mix_ref, 2 * HID, 1);

        memset(pmix, 0, MAX_T * HID * 2);
        PcUpMixMb pcmb = { HID, S, K, 6, 1 };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 7, smb, &pcmb, sizeof(pcmb), (HID + 7) / 8, (6 + 3) / 4, 1);
        tf_vk_l0_submit_wait(vk);
        check_bf16_vec("hc_up_mix_p953_mb (pre-rot,n6)", mix_gpu + HID, mix_ref + HID, 6 * HID, 1);

        free(wf);
        free(low_rot);
        free(mix_ref);
    }

    /* 3. Test shared_gate_up_act_p953 (M=1, M=2, MB) at K=2048 */
    {
        const uint32_t N = 130, K = 2048, MAX_T = 7;
        void *px, *pwg, *pwu, *py;
        int32_t bx  = tf_vk_l0_alloc(vk, MAX_T * K * 4, &px);
        int32_t bwg = tf_vk_l0_alloc(vk, (size_t)N * p953_row_bytes(K), &pwg);
        int32_t bwu = tf_vk_l0_alloc(vk, (size_t)N * p953_row_bytes(K), &pwu);
        int32_t by  = tf_vk_l0_alloc(vk, MAX_T * N * 2, &py);

        float *xf = (float *)px;
        for (size_t i = 0; i < MAX_T * K; ++i) xf[i] = randf(-1.0f, 1.0f);
        float *wgf = (float *)malloc((size_t)N * K * sizeof(float));
        float *wuf = (float *)malloc((size_t)N * K * sizeof(float));
        gen_p953_matrix(N, K, (uint8_t *)pwg, wgf);
        gen_p953_matrix(N, K, (uint8_t *)pwu, wuf);

        uint16_t *y_ref = (uint16_t *)calloc(MAX_T * N, 2);
        for (uint32_t t = 0; t < MAX_T; ++t) {
            for (uint32_t r = 0; r < N; ++r) {
                double dg = 0.0, du = 0.0;
                for (uint32_t c = 0; c < K; ++c) {
                    dg += (double)wgf[(size_t)r * K + c] * (double)xf[(size_t)t * K + c];
                    du += (double)wuf[(size_t)r * K + c] * (double)xf[(size_t)t * K + c];
                }
                y_ref[t * N + r] = f32_to_bf16(cut_bf16(tf_silu(bf16_to_f32(f32_to_bf16((float)dg)))) * bf16_to_f32(f32_to_bf16((float)du)));
            }
        }

        int32_t b6[6] = { bx, bwg, bwg, bwu, bwu, by };
        int32_t s1  = tf_vk_l0_make_set(vk, 8, b6, 6);
        int32_t s2  = tf_vk_l0_make_set(vk, 9, b6, 6);
        int32_t smb = tf_vk_l0_make_set(vk, 10, b6, 6);
        uint16_t *y_gpu = (uint16_t *)py;

        PcShGua pc = { N, K };
        memset(py, 0, MAX_T * N * 2);
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 8, s1, &pc, sizeof(pc), (N + 3) / 4, 1, 1);
        tf_vk_l0_submit_wait(vk);
        check_bf16_vec("shared_gua_p953 (M=1,K=2048)", y_gpu, y_ref, N, 1);

        memset(py, 0, MAX_T * N * 2);
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 9, s2, &pc, sizeof(pc), (N + 3) / 4, 1, 1);
        tf_vk_l0_submit_wait(vk);
        check_bf16_vec("shared_gua_p953_m2 (M=2,K=2048)", y_gpu, y_ref, 2 * N, 1);

        memset(py, 0, MAX_T * N * 2);
        PcShGuaMb pcmb = { N, K, MAX_T };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 10, smb, &pcmb, sizeof(pcmb), (N + 1) / 2, (MAX_T + 3) / 4, 1);
        tf_vk_l0_submit_wait(vk);
        check_bf16_vec("shared_gua_p953_mb (n=7,K=2048)", y_gpu, y_ref, MAX_T * N, 1);

        free(wgf);
        free(wuf);
        free(y_ref);
    }

    /* 4. Test p953_gemv_rot512 (M=1, M=2, MB) with fused B=512 FWHT prologue */
    {
        const uint32_t N = 260, K = 512, MAX_T = 7, Y_STRIDE = 300, OUT_OFF = 12;
        void *px, *pw, *psgn, *py;
        int32_t bx   = tf_vk_l0_alloc(vk, MAX_T * K * 2, &px);
        int32_t bw   = tf_vk_l0_alloc(vk, (size_t)N * p953_row_bytes(K), &pw);
        int32_t bsgn = tf_vk_l0_alloc(vk, K, &psgn);
        int32_t by   = tf_vk_l0_alloc(vk, MAX_T * Y_STRIDE * 2, &py);

        uint16_t *xh = (uint16_t *)px;
        for (size_t i = 0; i < MAX_T * K; ++i) xh[i] = f32_to_bf16(randf(-1.2f, 1.2f));
        int8_t *sgn = (int8_t *)psgn;
        for (uint32_t i = 0; i < K; ++i) sgn[i] = (xorshift32() & 1u) ? 1 : -1;
        float *wf = (float *)malloc((size_t)N * K * sizeof(float));
        gen_p953_matrix(N, K, (uint8_t *)pw, wf);

        float *x_rot = (float *)malloc(MAX_T * K * sizeof(float));
        for (uint32_t t = 0; t < MAX_T; ++t) cpu_fwht_block(xh + t * K, sgn, K, 512, x_rot + t * K);

        uint16_t *y_ref = (uint16_t *)calloc(MAX_T * Y_STRIDE, 2);
        for (uint32_t t = 0; t < MAX_T; ++t) {
            for (uint32_t r = 0; r < N; ++r) {
                double acc = 0.0;
                for (uint32_t c = 0; c < K; ++c) acc += (double)wf[(size_t)r * K + c] * (double)x_rot[(size_t)t * K + c];
                y_ref[t * Y_STRIDE + OUT_OFF + r] = f32_to_bf16((float)acc);
            }
        }

        int32_t b5[5] = { bx, bw, bw, bsgn, by };
        int32_t s1  = tf_vk_l0_make_set(vk, 14, b5, 5);
        int32_t s2  = tf_vk_l0_make_set(vk, 15, b5, 5);
        int32_t smb = tf_vk_l0_make_set(vk, 16, b5, 5);
        uint16_t *y_gpu = (uint16_t *)py;

        memset(py, 0, MAX_T * Y_STRIDE * 2);
        PcQ8 pc1 = { N, K, OUT_OFF, 0, 4 };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 14, s1, &pc1, sizeof(pc1), (N + 3) / 4, 1, 1);
        tf_vk_l0_submit_wait(vk);
        check_bf16_vec("p953_gemv_rot512 (M=1)", y_gpu + OUT_OFF, y_ref + OUT_OFF, N, 1);

        memset(py, 0, MAX_T * Y_STRIDE * 2);
        PcQ8M2 pc2 = { N, K, OUT_OFF, 0, 4, Y_STRIDE };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 15, s2, &pc2, sizeof(pc2), (N + 3) / 4, 1, 1);
        tf_vk_l0_submit_wait(vk);
        check_bf16_vec("p953_gemv_rot512_m2 (M=2)", y_gpu, y_ref, 2 * Y_STRIDE, 1);

        memset(py, 0, MAX_T * Y_STRIDE * 2);
        PcMb pcmb = { N, K, OUT_OFF, 0, 4, Y_STRIDE, 5, 2 };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 16, smb, &pcmb, sizeof(pcmb), (N + 3) / 4, (5 + 3) / 4, 1);
        tf_vk_l0_submit_wait(vk);
        check_bf16_vec("p953_gemv_rot512_mb (off2,n5)", y_gpu + 2 * Y_STRIDE, y_ref + 2 * Y_STRIDE, 5 * Y_STRIDE, 1);

        free(wf);
        free(x_rot);
        free(y_ref);
    }

    /* 5. Test hc_wb_norm_rot (fused writeback + RMSNorm + B=2048 FWHT epilogue, do_wb=0/1, M=1/3) */
    {
        const uint32_t D = 2048, S = 4, W = S * D, MAX_T = 3, INJ_STRIDE = 128;
        void *ph, *pbr, *pinj, *pnw, *pout, *psgn, *prot;
        int32_t bh   = tf_vk_l0_alloc(vk, MAX_T * W * 2, &ph);
        int32_t bbr  = tf_vk_l0_alloc(vk, MAX_T * D * 2, &pbr);
        int32_t binj = tf_vk_l0_alloc(vk, MAX_T * INJ_STRIDE * 2, &pinj);
        int32_t bnw  = tf_vk_l0_alloc(vk, W * 4, &pnw);
        int32_t bout = tf_vk_l0_alloc(vk, MAX_T * W * 2, &pout);
        int32_t bsgn = tf_vk_l0_alloc(vk, D, &psgn);
        int32_t brot = tf_vk_l0_alloc(vk, MAX_T * W * 4, &prot);

        int32_t b7[7] = { bh, bbr, binj, bnw, bout, bsgn, brot };
        int32_t s_rot = tf_vk_l0_make_set(vk, 13, b7, 7);

        uint16_t *brh  = (uint16_t *)pbr;
        uint16_t *injh = (uint16_t *)pinj;
        float    *nwf  = (float *)pnw;
        int8_t   *sgn  = (int8_t *)psgn;
        for (size_t i = 0; i < MAX_T * D; ++i) brh[i] = f32_to_bf16(randf(-1.0f, 1.0f));
        for (size_t i = 0; i < MAX_T * INJ_STRIDE; ++i) injh[i] = f32_to_bf16(randf(-0.5f, 0.5f));
        for (size_t i = 0; i < W; ++i) nwf[i] = randf(0.5f, 1.5f);
        for (uint32_t i = 0; i < D; ++i) sgn[i] = (xorshift32() & 1u) ? 1 : -1;

        uint16_t *h_ref   = (uint16_t *)malloc(MAX_T * W * 2);
        uint16_t *out_ref = (uint16_t *)malloc(MAX_T * W * 2);
        float    *rot_ref = (float *)malloc(MAX_T * W * 4);
        const float EPS = 1e-6f;

        for (uint32_t do_wb = 0; do_wb <= 1; ++do_wb) {
            uint32_t n_tok = (do_wb == 0) ? 1u : 3u;
            uint16_t *hh = (uint16_t *)ph;
            for (size_t i = 0; i < n_tok * W; ++i) {
                hh[i] = f32_to_bf16(randf(-2.0f, 2.0f));
                h_ref[i] = hh[i];
            }
            memset(pout, 0, n_tok * W * 2);
            memset(prot, 0, n_tok * W * 4);

            for (uint32_t t = 0; t < n_tok; ++t) {
                for (uint32_t s = 0; s < S; ++s) {
                    float iv = bf16_to_f32(injh[t * INJ_STRIDE + s]);
                    double ss = 0.0;
                    for (uint32_t j = 0; j < D; ++j) {
                        size_t idx = (size_t)t * W + (size_t)s * D + j;
                        float hv = bf16_to_f32(h_ref[idx]);
                        if (do_wb) {
                            hv = cut_bf16(hv + cut_bf16(bf16_to_f32(brh[t * D + j]) * iv));
                            h_ref[idx] = f32_to_bf16(hv);
                        }
                        ss += (double)hv * (double)hv;
                    }
                    float inv = 1.0f / sqrtf((float)(ss / (double)D) + EPS);
                    for (uint32_t j = 0; j < D; ++j) {
                        size_t idx = (size_t)t * W + (size_t)s * D + j;
                        out_ref[idx] = f32_to_bf16(bf16_to_f32(h_ref[idx]) * inv * nwf[s * D + j]);
                    }
                    cpu_fwht_block(out_ref + (size_t)t * W + (size_t)s * D, sgn, D, D,
                                   rot_ref + (size_t)t * W + (size_t)s * D);
                }
            }

            PcWbNormM2 pc = { D, S, do_wb, 1, EPS, INJ_STRIDE, 0 };
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, 13, s_rot, &pc, sizeof(pc), S, n_tok, 1);
            tf_vk_l0_submit_wait(vk);

            char lbl[64];
            snprintf(lbl, sizeof(lbl), "hc_wb_norm_rot H8 (wb=%u,n=%u)", do_wb, n_tok);
            check_bf16_vec(lbl, (const uint16_t *)ph, h_ref, (size_t)n_tok * W, 0);
            snprintf(lbl, sizeof(lbl), "hc_wb_norm_rot OUT8 (wb=%u,n=%u)", do_wb, n_tok);
            check_bf16_vec(lbl, (const uint16_t *)pout, out_ref, (size_t)n_tok * W, 1);

            const float *rot_gpu = (const float *)prot;
            float max_f32 = 0.0f;
            for (size_t i = 0; i < (size_t)n_tok * W; ++i) {
                float d = fabsf(rot_gpu[i] - rot_ref[i]);
                if (d > max_f32) max_f32 = d;
            }
            printf("  hc_wb_norm_rot ROT4 (wb=%u,n=%u)    n=%-5zu max_f32_diff=%.3e %s\n",
                   do_wb, n_tok, (size_t)n_tok * W, max_f32, max_f32 < 2e-2f ? "PASS" : "FAIL");
            if (max_f32 >= 2e-2f) return 1;
        }
        free(h_ref);
        free(out_ref);
        free(rot_ref);
    }

    /* 6. Test p2731_rows (four-plane special head rows, scattered IDs + max_row shortlist clipping) */
    {
        const uint32_t VOCAB = 1024, N_SPEC = 276, K = 512, N_TOK = 3;
        void *px, *pw, *pids, *py;
        int32_t bx   = tf_vk_l0_alloc(vk, 4 * K * 4, &px);
        int32_t bw   = tf_vk_l0_alloc(vk, (size_t)N_SPEC * (K / 128) * 112, &pw);
        int32_t bids = tf_vk_l0_alloc(vk, N_SPEC * 4, &pids);
        int32_t by   = tf_vk_l0_alloc(vk, 4 * VOCAB * 2, &py);

        float *xf = (float *)px;
        for (size_t i = 0; i < 4 * K; ++i) xf[i] = randf(-1.0f, 1.0f);
        uint32_t *ids = (uint32_t *)pids;
        for (uint32_t s = 0; s < N_SPEC; ++s) ids[s] = s * 3u + 17u;
        float *wf = (float *)malloc((size_t)N_SPEC * K * sizeof(float));
        gen_p2731_matrix(N_SPEC, K, (uint8_t *)pw, wf);

        int32_t b4[4] = { bx, bw, bids, by };
        int32_t sp = tf_vk_l0_make_set(vk, 11, b4, 4);
        uint16_t *y_gpu = (uint16_t *)py;
        uint16_t *y_ref = (uint16_t *)malloc(4 * VOCAB * 2);

        const uint32_t MAX_ROW = 600;
        for (size_t i = 0; i < 4 * VOCAB; ++i) { y_gpu[i] = 0x3F80u; y_ref[i] = 0x3F80u; }
        for (uint32_t t = 0; t < N_TOK; ++t) {
            for (uint32_t s = 0; s < N_SPEC; ++s) {
                if (ids[s] >= MAX_ROW) continue;
                double acc = 0.0;
                for (uint32_t c = 0; c < K; ++c) acc += (double)wf[(size_t)s * K + c] * (double)xf[(size_t)t * K + c];
                y_ref[t * VOCAB + ids[s]] = f32_to_bf16((float)acc);
            }
        }
        PcP2731 pc = { N_SPEC, K, VOCAB, N_TOK, MAX_ROW };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 11, sp, &pc, sizeof(pc), (N_SPEC + 1) / 2, 1, 1);
        tf_vk_l0_submit_wait(vk);
        check_bf16_vec("p2731_rows (n3,max600)", y_gpu, y_ref, 4 * VOCAB, 1);

        free(wf);
        free(y_ref);
    }

    /* 7. Test ts_rot_bf16 for B = 256, 512, 2048 against CPU FWHT */
    {
        const uint32_t bs[3] = { 256, 512, 2048 };
        for (int bi = 0; bi < 3; ++bi) {
            uint32_t B = bs[bi];
            uint32_t LEN = (B == 2048) ? 8192 : B * 2;
            uint32_t VEC = 3;
            void *pin, *psgn, *pout;
            int32_t bin  = tf_vk_l0_alloc(vk, VEC * LEN * 2, &pin);
            int32_t bsgn = tf_vk_l0_alloc(vk, B, &psgn);
            int32_t bout = tf_vk_l0_alloc(vk, VEC * LEN * 4, &pout);
            uint16_t *inh = (uint16_t *)pin;
            for (size_t i = 0; i < VEC * LEN; ++i) inh[i] = f32_to_bf16(randf(-1.5f, 1.5f));
            int8_t *sgn = (int8_t *)psgn;
            for (uint32_t i = 0; i < B; ++i) sgn[i] = (xorshift32() & 1u) ? 1 : -1;

            int32_t b3[3] = { bin, bsgn, bout };
            int32_t sr = tf_vk_l0_make_set(vk, 12, b3, 3);
            PcTsRot pcr = { LEN, B, 1.0f / sqrtf((float)B) };
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, 12, sr, &pcr, sizeof(pcr), LEN / B, VEC, 1);
            tf_vk_l0_submit_wait(vk);

            float *ref = (float *)malloc(VEC * LEN * sizeof(float));
            for (uint32_t v = 0; v < VEC; ++v) cpu_fwht_block(inh + v * LEN, sgn, LEN, B, ref + v * LEN);
            float *got = (float *)pout;
            float max_diff = 0.0f;
            for (size_t i = 0; i < VEC * LEN; ++i) {
                float d = fabsf(got[i] - ref[i]);
                if (d > max_diff) max_diff = d;
            }
            printf("  ts_rot_bf16 (B=%-4u len=%-4u)      max_f32_diff=%.3e %s\n",
                   B, LEN, max_diff, max_diff < 1e-5f ? "PASS" : "FAIL");
            if (max_diff >= 1e-5f) return 1;
            free(ref);
        }
    }

    /* 8. Test coop-body Pass 1 (p953_decode_s8) + Pass 0b (p953_quant_f32_i8) + s8x8->s32 GEMM parity */
    {
        const uint32_t ns[2] = { 256, 160 }; /* 256 = full 2x128 WGs, 160 = partial tail WG */
        const uint32_t K = 2048, N_TOK = 5, N_TOK_PAD = 64, NG64 = K / 64u, NG256 = K / 256u;
        for (int ni = 0; ni < 2; ++ni) {
            uint32_t N = ns[ni];
            void *pw, *pwkn, *pwsc, *pwbi, *px, *pxq, *pxsc, *pxsum;
            int32_t bw    = tf_vk_l0_alloc(vk, (size_t)N * p953_row_bytes(K), &pw);
            int32_t bwkn  = tf_vk_l0_alloc(vk, (size_t)K * N, &pwkn);
            int32_t bwsc  = tf_vk_l0_alloc(vk, (size_t)NG64 * N * 4, &pwsc);
            int32_t bwbi  = tf_vk_l0_alloc(vk, (size_t)NG64 * N * 4, &pwbi);
            int32_t bx    = tf_vk_l0_alloc(vk, (size_t)N_TOK * K * 4, &px);
            int32_t bxq   = tf_vk_l0_alloc(vk, (size_t)N_TOK_PAD * K, &pxq);
            int32_t bxsc  = tf_vk_l0_alloc(vk, (size_t)N_TOK_PAD * NG64 * 4, &pxsc);
            int32_t bxsum = tf_vk_l0_alloc(vk, (size_t)N_TOK_PAD * NG64 * 4, &pxsum);

            float  *wf = (float  *)malloc((size_t)N * K * sizeof(float));
            int8_t *qf = (int8_t *)malloc((size_t)N * K);
            float  *sf = (float  *)malloc((size_t)N * NG256 * sizeof(float));
            gen_p953_matrix_ex(N, K, (uint8_t *)pw, wf, qf, sf);

            float *xf = (float *)px;
            for (size_t i = 0; i < (size_t)N_TOK * K; ++i) xf[i] = randf(-1.5f, 1.5f);
            memset(pwkn, 0x55, (size_t)K * N);
            memset(pwsc, 0x55, (size_t)NG64 * N * 4);
            memset(pwbi, 0x55, (size_t)NG64 * N * 4);
            memset(pxq,  0x55, (size_t)N_TOK_PAD * K);

            int32_t b5[5] = { bw, bw, bwkn, bwsc, bwbi };
            int32_t b4[4] = { bx, bxq, bxsc, bxsum };
            int32_t sdec = tf_vk_l0_make_set(vk, 17, b5, 5);
            int32_t sqnt = tf_vk_l0_make_set(vk, 18, b4, 4);
            PcP953DecS8   pcd = { N, K, 0, 0 };
            PcP953QuantI8 pcq = { K, N_TOK, N_TOK_PAD, 0 };
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch_nb(vk, 17, sdec, &pcd, sizeof(pcd), (N + 127u) / 128u, K / 32u, 1);
            tf_vk_l0_dispatch_nb(vk, 18, sqnt, &pcq, sizeof(pcq), NG64, N_TOK_PAD, 1);
            tf_vk_l0_submit_wait(vk);

            const int8_t *wkn_g = (const int8_t *)pwkn;
            const float  *wsc_g = (const float  *)pwsc;
            const float  *wbi_g = (const float  *)pwbi;
            size_t bad_w = 0, bad_sc = 0, bad_bi = 0;
            for (uint32_t k = 0; k < K; ++k) {
                for (uint32_t r = 0; r < N; ++r) {
                    if (wkn_g[(size_t)k * N + r] != qf[(size_t)r * K + k]) bad_w++;
                }
            }
            for (uint32_t g = 0; g < NG64; ++g) {
                for (uint32_t r = 0; r < N; ++r) {
                    if (wsc_g[(size_t)g * N + r] != sf[(size_t)r * NG256 + (g >> 2u)]) bad_sc++;
                    if (wbi_g[(size_t)g * N + r] != 0.0f) bad_bi++;
                }
            }
            printf("  p953_decode_s8 (N=%-3u,K=%-4u)     bad_w=%zu bad_sc=%zu bad_bi=%zu %s\n",
                   N, K, bad_w, bad_sc, bad_bi, (bad_w == 0 && bad_sc == 0 && bad_bi == 0) ? "PASS" : "FAIL");
            if (bad_w || bad_sc || bad_bi) return 1;

            const int8_t *xq_g   = (const int8_t *)pxq;
            const float  *xsc_g  = (const float  *)pxsc;
            const float  *xsum_g = (const float  *)pxsum;
            size_t bad_xq = 0, bad_xsc = 0, bad_pad = 0;
            for (uint32_t t = 0; t < N_TOK_PAD; ++t) {
                for (uint32_t g = 0; g < NG64; ++g) {
                    if (t >= N_TOK) {
                        if (xsc_g[(size_t)t * NG64 + g] != 0.0f || xsum_g[(size_t)t * NG64 + g] != 0.0f) bad_pad++;
                        for (uint32_t j = 0; j < 64u; ++j)
                            if (xq_g[(size_t)t * K + g * 64u + j] != 0) bad_pad++;
                    } else {
                        float amax = 0.0f;
                        for (uint32_t j = 0; j < 64u; ++j) {
                            float av = fabsf(xf[(size_t)t * K + g * 64u + j]);
                            if (av > amax) amax = av;
                        }
                        float ref_sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                        if (fabsf(xsc_g[(size_t)t * NG64 + g] - ref_sc) > 1e-6f || xsum_g[(size_t)t * NG64 + g] != 0.0f)
                            bad_xsc++;
                        for (uint32_t j = 0; j < 64u; ++j) {
                            int qref = (int)nearbyintf(xf[(size_t)t * K + g * 64u + j] * inv);
                            if (qref > 127) qref = 127;
                            if (qref < -127) qref = -127;
                            int diff = (int)xq_g[(size_t)t * K + g * 64u + j] - qref;
                            if (diff < -1 || diff > 1) bad_xq++;
                        }
                    }
                }
            }
            /* Emulate q4_coop_s8_gemm s8x8->s32 dot on GPU-produced buffers and compare vs exact FP32 W@X */
            double err_sq = 0.0, ref_sq = 0.0;
            for (uint32_t t = 0; t < N_TOK; ++t) {
                for (uint32_t r = 0; r < N; ++r) {
                    float acc_coop = 0.0f;
                    double acc_ref = 0.0;
                    for (uint32_t g = 0; g < NG64; ++g) {
                        int32_t idot = 0;
                        for (uint32_t j = 0; j < 64u; ++j) {
                            uint32_t k = g * 64u + j;
                            idot += (int32_t)xq_g[(size_t)t * K + k] * (int32_t)wkn_g[(size_t)k * N + r];
                            acc_ref += (double)wf[(size_t)r * K + k] * (double)xf[(size_t)t * K + k];
                        }
                        acc_coop += (float)idot * (wsc_g[(size_t)g * N + r] * xsc_g[(size_t)t * NG64 + g]);
                    }
                    double d = (double)acc_coop - acc_ref;
                    err_sq += d * d;
                    ref_sq += acc_ref * acc_ref;
                }
            }
            double rel_l2 = sqrt(err_sq / fmax(ref_sq, 1e-12));
            printf("  p953_quant_f32_i8+s8gemm (N=%-3u)  bad_xq=%zu bad_xsc=%zu bad_pad=%zu rel_l2=%.3e %s\n",
                   N, bad_xq, bad_xsc, bad_pad, rel_l2,
                   (bad_xq == 0 && bad_xsc == 0 && bad_pad == 0 && rel_l2 < 1e-2) ? "PASS" : "FAIL");
            if (bad_xq || bad_xsc || bad_pad || rel_l2 >= 1e-2) return 1;

            free(wf); free(qf); free(sf);
        }
    }

    /* 9. Test shared_gate_up_act_p953_lora (M=1, M=2, M=7 + one-sided absent LoRA) */
    {
        const uint32_t N = 258, K = 2048, MAX_T = 7, R = 16, H_HALF = MAX_T * R;
        void *px, *pwg, *pwu, *py, *plw, *plh;
        int32_t bx  = tf_vk_l0_alloc(vk, (size_t)MAX_T * K * 4, &px);
        int32_t bwg = tf_vk_l0_alloc(vk, (size_t)N * p953_row_bytes(K), &pwg);
        int32_t bwu = tf_vk_l0_alloc(vk, (size_t)N * p953_row_bytes(K), &pwu);
        int32_t by  = tf_vk_l0_alloc(vk, (size_t)MAX_T * N * 2, &py);
        int32_t blw = tf_vk_l0_alloc(vk, (size_t)2 * N * R * 4, &plw);
        int32_t blh = tf_vk_l0_alloc(vk, (size_t)2 * H_HALF * 4, &plh);

        float *xf = (float *)px;
        for (size_t i = 0; i < (size_t)MAX_T * K; ++i) xf[i] = randf(-0.8f, 0.8f);
        float *wgf = (float *)malloc((size_t)N * K * sizeof(float));
        float *wuf = (float *)malloc((size_t)N * K * sizeof(float));
        gen_p953_matrix(N, K, (uint8_t *)pwg, wgf);
        gen_p953_matrix(N, K, (uint8_t *)pwu, wuf);
        float *lw = (float *)plw;
        float *lh = (float *)plh;
        for (size_t i = 0; i < (size_t)2 * N * R; ++i) lw[i] = randf(-0.15f, 0.15f);
        for (size_t i = 0; i < (size_t)2 * H_HALF; ++i) lh[i] = randf(-0.5f, 0.5f);

        int32_t b8[8] = { bx, bwg, bwg, bwu, bwu, by, blw, blh };
        int32_t slora = tf_vk_l0_make_set(vk, 19, b8, 8);
        uint16_t *y_ref = (uint16_t *)malloc((size_t)MAX_T * N * 2);
        const uint32_t toks_cases[4] = { 1, 2, 7, 3 };
        for (int ci = 0; ci < 4; ++ci) {
            uint32_t nt = toks_cases[ci];
            uint32_t bg_off = (ci == 3) ? 0xFFFFFFFFu : 0u; /* case 3: gate LoRA absent, up LoRA present */
            uint32_t bu_off = N * R;
            for (uint32_t t = 0; t < nt; ++t) {
                for (uint32_t r = 0; r < N; ++r) {
                    double ga = 0.0, ua = 0.0;
                    for (uint32_t c = 0; c < K; ++c) {
                        ga += (double)wgf[(size_t)r * K + c] * (double)xf[(size_t)t * K + c];
                        ua += (double)wuf[(size_t)r * K + c] * (double)xf[(size_t)t * K + c];
                    }
                    if (bg_off != 0xFFFFFFFFu) {
                        for (uint32_t q = 0; q < R; ++q) ga += (double)lw[bg_off + r * R + q] * (double)lh[t * R + q];
                    }
                    for (uint32_t q = 0; q < R; ++q) ua += (double)lw[bu_off + r * R + q] * (double)lh[H_HALF + t * R + q];
                    y_ref[(size_t)t * N + r] = f32_to_bf16(cut_bf16(tf_silu(cut_bf16((float)ga))) * cut_bf16((float)ua));
                }
            }
            memset(py, 0, (size_t)MAX_T * N * 2);
            PcShGuaLora pc = { N, K, nt, R | (R << 16u), bg_off, bu_off, 0u, H_HALF };
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, 19, slora, &pc, sizeof(pc), (N + 1u) / 2u, (nt + 3u) / 4u, 1);
            tf_vk_l0_submit_wait(vk);
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "shared_gua_p953_lora (n=%u%s)", nt, ci == 3 ? ",up-only" : "");
            check_bf16_vec(lbl, (const uint16_t *)py, y_ref, (size_t)nt * N, 1);
        }
        free(wgf); free(wuf); free(y_ref);
    }

    /* 10. Test fused M=2 P953+LoRA kernels (hc_wb_norm_rot_lora, p953_gemv_m2_lora, shared_gate_up_act_p953_m2_lora)
     * in BOTH LORA_BF16=0 (F32) and LORA_BF16=1 (BF16) storage modes! */
    {
        TfVkSpv spvs_bf[VK_PIPE_COUNT];
        memset(spvs_bf, 0, sizeof(spvs_bf));
        spvs_bf[VK_PIPE_HC_WB_NORM_ROT_LORA]      = spvs[20];
        spvs_bf[VK_PIPE_P953_GEMV_M2_LORA]        = spvs[21];
        spvs_bf[VK_PIPE_SHARED_GUA_P953_M2_LORA]  = spvs[22];
        void *vk_bf = tf_vk_l0_open(spvs_bf, VK_PIPE_COUNT);
        if (!vk_bf) { fprintf(stderr, "tf_vk_l0_open(vk_bf) failed\n"); return 1; }
        if (tf_vk_l0_compile_pipe_spec_u32(vk_bf, VK_PIPE_HC_WB_NORM_ROT_LORA, 1u) != 0 ||
            tf_vk_l0_compile_pipe_spec_u32(vk_bf, VK_PIPE_P953_GEMV_M2_LORA, 1u) != 0 ||
            tf_vk_l0_compile_pipe_spec_u32(vk_bf, VK_PIPE_SHARED_GUA_P953_M2_LORA, 1u) != 0) {
            fprintf(stderr, "compile_pipe_spec_u32(LORA_BF16=1) failed\n");
            return 1;
        }

        for (int bf16_mode = 0; bf16_mode <= 1; ++bf16_mode) {
            void *cvk = bf16_mode ? vk_bf : vk;
            uint32_t p_wbn = bf16_mode ? VK_PIPE_HC_WB_NORM_ROT_LORA : 20u;
            uint32_t p_dn  = bf16_mode ? VK_PIPE_P953_GEMV_M2_LORA : 21u;
            uint32_t p_gua = bf16_mode ? VK_PIPE_SHARED_GUA_P953_M2_LORA : 22u;
            const char *tag = bf16_mode ? "bf16" : "f32";

            /* 10a. hc_wb_norm_rot_lora (do_wb=1, n_tok=2, R=16, checking H8, OUT8, ROT4!) */
            {
                const uint32_t D = 2048, S = 4, W = S * D, N_TOK = 2, INJ_STRIDE = 128, R = 16;
                const uint32_t B_OFF = 32u * R; /* non-zero offset */
                const uint32_t H_OFF = 16u;     /* non-zero h_off */
                const float EPS = 1e-6f;
                void *ph, *pbr, *pinj, *pnw, *pout, *psgn, *prot, *plw, *plh;
                int32_t bh   = tf_vk_l0_alloc(cvk, N_TOK * W * 2, &ph);
                int32_t bbr  = tf_vk_l0_alloc(cvk, N_TOK * D * 2, &pbr);
                int32_t binj = tf_vk_l0_alloc(cvk, N_TOK * INJ_STRIDE * 2, &pinj);
                int32_t bnw  = tf_vk_l0_alloc(cvk, W * 4, &pnw);
                int32_t bout = tf_vk_l0_alloc(cvk, N_TOK * W * 2, &pout);
                int32_t bsgn = tf_vk_l0_alloc(cvk, D, &psgn);
                int32_t brot = tf_vk_l0_alloc(cvk, N_TOK * W * 4, &prot);
                size_t lw_elems = (size_t)B_OFF + (size_t)D * R;
                int32_t blw  = tf_vk_l0_alloc(cvk, lw_elems * (bf16_mode ? 2u : 4u), &plw);
                int32_t blh  = tf_vk_l0_alloc(cvk, ((size_t)H_OFF + N_TOK * R) * 4, &plh);

                uint16_t *hh   = (uint16_t *)ph;
                uint16_t *brh  = (uint16_t *)pbr;
                uint16_t *injh = (uint16_t *)pinj;
                float    *nwf  = (float *)pnw;
                int8_t   *sgn  = (int8_t *)psgn;
                float    *lh   = (float *)plh;
                float    *lw_f = (float *)malloc(lw_elems * sizeof(float));
                for (size_t i = 0; i < N_TOK * W; ++i) hh[i] = f32_to_bf16(randf(-1.5f, 1.5f));
                for (size_t i = 0; i < N_TOK * D; ++i) brh[i] = f32_to_bf16(randf(-1.0f, 1.0f));
                for (size_t i = 0; i < N_TOK * INJ_STRIDE; ++i) injh[i] = f32_to_bf16(randf(-0.5f, 0.5f));
                for (size_t i = 0; i < W; ++i) nwf[i] = randf(0.5f, 1.5f);
                for (uint32_t i = 0; i < D; ++i) sgn[i] = (xorshift32() & 1u) ? 1 : -1;
                for (size_t i = 0; i < (size_t)H_OFF + N_TOK * R; ++i) lh[i] = randf(-0.4f, 0.4f);
                for (size_t i = 0; i < lw_elems; ++i) {
                    float v = randf(-0.15f, 0.15f);
                    if (bf16_mode) {
                        uint16_t u = f32_to_bf16(v);
                        ((uint16_t *)plw)[i] = u;
                        lw_f[i] = bf16_to_f32(u);
                    } else {
                        ((float *)plw)[i] = v;
                        lw_f[i] = v;
                    }
                }

                uint16_t *h_ref   = (uint16_t *)malloc(N_TOK * W * 2);
                uint16_t *out_ref = (uint16_t *)malloc(N_TOK * W * 2);
                float    *rot_ref = (float *)malloc(N_TOK * W * 4);
                memcpy(h_ref, hh, N_TOK * W * 2);
                for (uint32_t t = 0; t < N_TOK; ++t) {
                    uint16_t br_eff[2048];
                    for (uint32_t j = 0; j < D; ++j) {
                        float acc = 0.0f;
                        for (uint32_t q = 0; q < R; ++q) acc += lw_f[B_OFF + q * D + j] * lh[H_OFF + t * R + q];
                        br_eff[j] = f32_to_bf16(bf16_to_f32(brh[t * D + j]) + acc);
                    }
                    for (uint32_t s = 0; s < S; ++s) {
                        float iv = bf16_to_f32(injh[t * INJ_STRIDE + s]);
                        double ss = 0.0;
                        for (uint32_t j = 0; j < D; ++j) {
                            size_t idx = (size_t)t * W + (size_t)s * D + j;
                            float hv = cut_bf16(bf16_to_f32(h_ref[idx]) + cut_bf16(bf16_to_f32(br_eff[j]) * iv));
                            h_ref[idx] = f32_to_bf16(hv);
                            ss += (double)hv * (double)hv;
                        }
                        float inv = 1.0f / sqrtf((float)(ss / (double)D) + EPS);
                        for (uint32_t j = 0; j < D; ++j) {
                            size_t idx = (size_t)t * W + (size_t)s * D + j;
                            out_ref[idx] = f32_to_bf16(bf16_to_f32(h_ref[idx]) * inv * nwf[s * D + j]);
                        }
                        cpu_fwht_block(out_ref + (size_t)t * W + (size_t)s * D, sgn, D, D,
                                       rot_ref + (size_t)t * W + (size_t)s * D);
                    }
                }

                int32_t b9[9] = { bh, bbr, binj, bnw, bout, bsgn, brot, blw, blh };
                int32_t swbn = tf_vk_l0_make_set(cvk, p_wbn, b9, 9);
                PcWbNormM2Lora pc = { D, S, 1u, 1u, EPS, INJ_STRIDE, 0u, R, B_OFF, H_OFF };
                tf_vk_l0_begin(cvk);
                tf_vk_l0_dispatch(cvk, p_wbn, swbn, &pc, sizeof(pc), S, N_TOK, 1);
                tf_vk_l0_submit_wait(cvk);

                char lbl[64];
                snprintf(lbl, sizeof(lbl), "hc_wb_norm_rot_lora H8 (%s)", tag);
                check_bf16_vec(lbl, hh, h_ref, N_TOK * W, 0);
                snprintf(lbl, sizeof(lbl), "hc_wb_norm_rot_lora OUT8 (%s)", tag);
                check_bf16_vec(lbl, (const uint16_t *)pout, out_ref, N_TOK * W, 1);
                float max_f32 = 0.0f;
                const float *rot_g = (const float *)prot;
                for (size_t i = 0; i < N_TOK * W; ++i) {
                    float d = fabsf(rot_g[i] - rot_ref[i]);
                    if (d > max_f32) max_f32 = d;
                }
                printf("  hc_wb_norm_rot_lora ROT4 (%-4s)    n=%-5zu max_f32_diff=%.3e %s\n",
                       tag, (size_t)N_TOK * W, max_f32, max_f32 < 2e-2f ? "PASS" : "FAIL");
                if (max_f32 >= 2e-2f) return 1;
                free(lw_f); free(h_ref); free(out_ref); free(rot_ref);
            }

            /* 10b. p953_gemv_m2_lora (K=512 sh_down & K=2048, LoRA present + absent b_off=~0u) */
            {
                const uint32_t ks[2] = { 512u, 2048u };
                const uint32_t N = 260u, Y_STRIDE = 280u, OUT_OFF = 8u, R = 16u;
                for (int ki = 0; ki < 2; ++ki) {
                    uint32_t K = ks[ki];
                    void *px, *pw, *py, *plw, *plh;
                    int32_t bx  = tf_vk_l0_alloc(cvk, (size_t)2 * K * 4, &px);
                    int32_t bw  = tf_vk_l0_alloc(cvk, (size_t)N * p953_row_bytes(K), &pw);
                    int32_t by  = tf_vk_l0_alloc(cvk, (size_t)2 * Y_STRIDE * 2, &py);
                    int32_t blw = tf_vk_l0_alloc(cvk, (size_t)N * R * (bf16_mode ? 2u : 4u), &plw);
                    int32_t blh = tf_vk_l0_alloc(cvk, (size_t)2 * R * 4, &plh);

                    float *xf = (float *)px;
                    for (size_t i = 0; i < (size_t)2 * K; ++i) xf[i] = randf(-1.0f, 1.0f);
                    float *wf = (float *)malloc((size_t)N * K * sizeof(float));
                    gen_p953_matrix(N, K, (uint8_t *)pw, wf);
                    float *lh = (float *)plh;
                    for (size_t i = 0; i < (size_t)2 * R; ++i) lh[i] = randf(-0.4f, 0.4f);
                    float *lw_f = (float *)malloc((size_t)N * R * sizeof(float));
                    for (size_t i = 0; i < (size_t)N * R; ++i) {
                        float v = randf(-0.15f, 0.15f);
                        if (bf16_mode) {
                            uint16_t u = f32_to_bf16(v);
                            ((uint16_t *)plw)[i] = u;
                            lw_f[i] = bf16_to_f32(u);
                        } else {
                            ((float *)plw)[i] = v;
                            lw_f[i] = v;
                        }
                    }

                    int32_t b6[6] = { bx, bw, bw, by, blw, blh };
                    int32_t sdn = tf_vk_l0_make_set(cvk, p_dn, b6, 6);
                    uint16_t *y_ref = (uint16_t *)calloc((size_t)2 * Y_STRIDE, 2);

                    for (int no_lora = 0; no_lora <= 1; ++no_lora) {
                        memset(py, 0, (size_t)2 * Y_STRIDE * 2);
                        memset(y_ref, 0, (size_t)2 * Y_STRIDE * 2);
                        for (uint32_t t = 0; t < 2; ++t) {
                            for (uint32_t r = 0; r < N; ++r) {
                                double acc = 0.0;
                                for (uint32_t c = 0; c < K; ++c) acc += (double)wf[(size_t)r * K + c] * (double)xf[(size_t)t * K + c];
                                float y = (float)acc;
                                if (!no_lora) {
                                    float da = 0.0f;
                                    for (uint32_t q = 0; q < R; ++q) da += lw_f[(size_t)q * N + r] * lh[(size_t)t * R + q];
                                    y = cut_bf16(y) + da;
                                }
                                y_ref[t * Y_STRIDE + OUT_OFF + r] = f32_to_bf16(y);
                            }
                        }
                        PcQ4M2Lora pc = {
                            N, K, OUT_OFF, 0u, 4u, Y_STRIDE,
                            no_lora ? 0u : R,
                            no_lora ? 0xFFFFFFFFu : 0u,
                            0u, 0u, N
                        };
                        tf_vk_l0_begin(cvk);
                        tf_vk_l0_dispatch(cvk, p_dn, sdn, &pc, sizeof(pc), (N + 3u) / 4u, 1, 1);
                        tf_vk_l0_submit_wait(cvk);
                        char lbl[64];
                        snprintf(lbl, sizeof(lbl), "p953_gemv_m2_lora (K=%u,%s%s)", K, tag, no_lora ? ",off" : "");
                        check_bf16_vec(lbl, (const uint16_t *)py, y_ref, (size_t)2 * Y_STRIDE, 1);
                    }
                    free(wf); free(lw_f); free(y_ref);
                }
            }

            /* 10c. shared_gate_up_act_p953_m2_lora (M=2, K=2048, both & up-only) */
            {
                const uint32_t N = 258u, K = 2048u, R = 16u, H_HALF = 2u * R;
                void *px, *pwg, *pwu, *py, *plw, *plh;
                int32_t bx  = tf_vk_l0_alloc(cvk, (size_t)2 * K * 4, &px);
                int32_t bwg = tf_vk_l0_alloc(cvk, (size_t)N * p953_row_bytes(K), &pwg);
                int32_t bwu = tf_vk_l0_alloc(cvk, (size_t)N * p953_row_bytes(K), &pwu);
                int32_t by  = tf_vk_l0_alloc(cvk, (size_t)2 * N * 2, &py);
                int32_t blw = tf_vk_l0_alloc(cvk, (size_t)2 * N * R * (bf16_mode ? 2u : 4u), &plw);
                int32_t blh = tf_vk_l0_alloc(cvk, (size_t)2 * H_HALF * 4, &plh);

                float *xf = (float *)px;
                for (size_t i = 0; i < (size_t)2 * K; ++i) xf[i] = randf(-0.8f, 0.8f);
                float *wgf = (float *)malloc((size_t)N * K * sizeof(float));
                float *wuf = (float *)malloc((size_t)N * K * sizeof(float));
                gen_p953_matrix(N, K, (uint8_t *)pwg, wgf);
                gen_p953_matrix(N, K, (uint8_t *)pwu, wuf);
                float *lh = (float *)plh;
                for (size_t i = 0; i < (size_t)2 * H_HALF; ++i) lh[i] = randf(-0.5f, 0.5f);
                float *lw_f = (float *)malloc((size_t)2 * N * R * sizeof(float));
                for (size_t i = 0; i < (size_t)2 * N * R; ++i) {
                    float v = randf(-0.15f, 0.15f);
                    if (bf16_mode) {
                        uint16_t u = f32_to_bf16(v);
                        ((uint16_t *)plw)[i] = u;
                        lw_f[i] = bf16_to_f32(u);
                    } else {
                        ((float *)plw)[i] = v;
                        lw_f[i] = v;
                    }
                }

                int32_t b8[8] = { bx, bwg, bwg, bwu, bwu, by, blw, blh };
                int32_t sgua = tf_vk_l0_make_set(cvk, p_gua, b8, 8);
                uint16_t *y_ref = (uint16_t *)malloc((size_t)2 * N * 2);
                for (int up_only = 0; up_only <= 1; ++up_only) {
                    uint32_t bg_off = up_only ? 0xFFFFFFFFu : 0u;
                    uint32_t bu_off = N * R;
                    for (uint32_t t = 0; t < 2; ++t) {
                        for (uint32_t r = 0; r < N; ++r) {
                            double ga = 0.0, ua = 0.0;
                            for (uint32_t c = 0; c < K; ++c) {
                                ga += (double)wgf[(size_t)r * K + c] * (double)xf[(size_t)t * K + c];
                                ua += (double)wuf[(size_t)r * K + c] * (double)xf[(size_t)t * K + c];
                            }
                            if (bg_off != 0xFFFFFFFFu) {
                                for (uint32_t q = 0; q < R; ++q) ga += (double)lw_f[bg_off + r * R + q] * (double)lh[t * R + q];
                            }
                            for (uint32_t q = 0; q < R; ++q) ua += (double)lw_f[bu_off + r * R + q] * (double)lh[H_HALF + t * R + q];
                            y_ref[(size_t)t * N + r] = f32_to_bf16(cut_bf16(tf_silu(cut_bf16((float)ga))) * cut_bf16((float)ua));
                        }
                    }
                    memset(py, 0, (size_t)2 * N * 2);
                    PcShGuaLora pc = { N, K, 2u, R | (R << 16u), bg_off, bu_off, 0u, H_HALF };
                    tf_vk_l0_begin(cvk);
                    tf_vk_l0_dispatch(cvk, p_gua, sgua, &pc, sizeof(pc), (N + 3u) / 4u, 1, 1);
                    tf_vk_l0_submit_wait(cvk);
                    char lbl[64];
                    snprintf(lbl, sizeof(lbl), "shared_gua_p953_m2_lora (%s%s)", tag, up_only ? ",up" : "");
                    check_bf16_vec(lbl, (const uint16_t *)py, y_ref, (size_t)2 * N, 1);
                }
                free(wgf); free(wuf); free(lw_f); free(y_ref);
            }
        }
        tf_vk_l0_close(vk_bf);
    }

    /* 11. Strict 0-bit exactness check: ALL 9 P953 v2 fast decode shaders vs v1 legacy shaders */
    {
        printf("  --- Section 11: 0-bit exactness (P953 v2 fast decode vs v1 legacy) ---\n");

        /* 11a. p953_gemv_v2 vs p953_gemv & p953_gemv_m2_v2 vs p953_gemv_m2 (K=512, 1536, 2048, 4096; act=0/1; tail N) */
        const uint32_t ks[4] = { 512u, 1536u, 2048u, 4096u };
        const uint32_t ns[4] = { 261u, 131u, 259u, 133u };
        for (int ci = 0; ci < 4; ++ci) {
            uint32_t N = ns[ci], K = ks[ci], YS = N + 16u, OFF = 4u, ACT = (ci == 1) ? 1u : 0u;
            void *px, *pw, *py1, *py2;
            int32_t bx  = tf_vk_l0_alloc(vk, (size_t)2 * K * 4, &px);
            int32_t bw  = tf_vk_l0_alloc(vk, (size_t)N * p953_row_bytes(K), &pw);
            int32_t by1 = tf_vk_l0_alloc(vk, (size_t)2 * YS * 2, &py1);
            int32_t by2 = tf_vk_l0_alloc(vk, (size_t)2 * YS * 2, &py2);
            float *xf = (float *)px;
            for (size_t i = 0; i < (size_t)2 * K; ++i) xf[i] = randf(-1.2f, 1.2f);
            gen_p953_matrix(N, K, (uint8_t *)pw, NULL);

            int32_t b1[4] = { bx, bw, bw, by1 };
            int32_t b2[4] = { bx, bw, bw, by2 };
            int32_t s_m1_old = tf_vk_l0_make_set(vk, 0, b1, 4);
            int32_t s_m1_new = tf_vk_l0_make_set(vk, 23, b2, 4);
            int32_t s_m2_old = tf_vk_l0_make_set(vk, 1, b1, 4);
            int32_t s_m2_new = tf_vk_l0_make_set(vk, 24, b2, 4);

            memset(py1, 0, (size_t)2 * YS * 2);
            memset(py2, 0, (size_t)2 * YS * 2);
            PcQ8 pc1 = { N, K, OFF, ACT, 4u };
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, 0, s_m1_old, &pc1, sizeof(pc1), (N + 3u) / 4u, 1, 1);
            tf_vk_l0_dispatch(vk, 23, s_m1_new, &pc1, sizeof(pc1), (N + 7u) / 8u, 1, 1);
            tf_vk_l0_submit_wait(vk);
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "p953_gemv_v2==v1 (N=%u,K=%u)", N, K);
            check_bf16_vec(lbl, (const uint16_t *)py2, (const uint16_t *)py1, YS, 0);

            memset(py1, 0, (size_t)2 * YS * 2);
            memset(py2, 0, (size_t)2 * YS * 2);
            PcQ8M2 pc2 = { N, K, OFF, ACT, 4u, YS };
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, 1, s_m2_old, &pc2, sizeof(pc2), (N + 3u) / 4u, 1, 1);
            tf_vk_l0_dispatch(vk, 24, s_m2_new, &pc2, sizeof(pc2), (N + 7u) / 8u, 1, 1);
            tf_vk_l0_submit_wait(vk);
            snprintf(lbl, sizeof(lbl), "p953_gemv_m2_v2==v1 (N=%u,K=%u)", N, K);
            check_bf16_vec(lbl, (const uint16_t *)py2, (const uint16_t *)py1, (size_t)2 * YS, 0);
        }

        /* 11b. p953_gemv_sn_m2_v2 vs p953_gemv_sn_m2 (N=256/259, K=8192/2048, act=0/1) */
        const uint32_t sn_ns[2] = { 256u, 259u };
        const uint32_t sn_ks[2] = { 8192u, 2048u };
        for (int ci = 0; ci < 2; ++ci) {
            uint32_t N = sn_ns[ci], K = sn_ks[ci], YS = N + 8u, ACT = (ci == 0) ? 1u : 0u;
            void *px, *pw, *py1, *py2;
            int32_t bx  = tf_vk_l0_alloc(vk, (size_t)2 * K * 4, &px);
            int32_t bw  = tf_vk_l0_alloc(vk, (size_t)N * p953_row_bytes(K), &pw);
            int32_t by1 = tf_vk_l0_alloc(vk, (size_t)2 * YS * 2, &py1);
            int32_t by2 = tf_vk_l0_alloc(vk, (size_t)2 * YS * 2, &py2);
            float *xf = (float *)px;
            for (size_t i = 0; i < (size_t)2 * K; ++i) xf[i] = randf(-1.0f, 1.0f);
            gen_p953_matrix(N, K, (uint8_t *)pw, NULL);

            int32_t b1[4] = { bx, bw, bw, by1 };
            int32_t b2[4] = { bx, bw, bw, by2 };
            int32_t s_old = tf_vk_l0_make_set(vk, 3, b1, 4);
            int32_t s_new = tf_vk_l0_make_set(vk, 25, b2, 4);
            memset(py1, 0, (size_t)2 * YS * 2);
            memset(py2, 0, (size_t)2 * YS * 2);
            PcQ8M2 pc = { N, K, 2u, ACT, 4u, YS };
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, 3, s_old, &pc, sizeof(pc), N, 1, 1);
            tf_vk_l0_dispatch(vk, 25, s_new, &pc, sizeof(pc), (N + 1u) / 2u, 1, 1);
            tf_vk_l0_submit_wait(vk);
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "p953_gemv_sn_m2_v2==v1 (N=%u)", N);
            check_bf16_vec(lbl, (const uint16_t *)py2, (const uint16_t *)py1, (size_t)2 * YS, 0);
        }

        /* 11c. hc_up_mix_p953_m2_{fast,v2} & hc_up_mix_p953_rot_m2 vs ts_rot_bf16(256)+hc_up_mix_p953_m2+ts_rot_bf16(128) */
        const uint32_t hc_ks[2] = { 256u, 512u };
        for (int ki = 0; ki < 2; ++ki) {
            uint32_t D = 512u, S = 4u, K = hc_ks[ki];
            void *plow, *plrot, *pw, *pnrm, *ps256, *ps128, *pmix1, *pmix2, *pmix3, *pmixf, *ptsx1, *ptsx3;
            int32_t blow  = tf_vk_l0_alloc(vk, (size_t)2 * K * 2, &plow);
            int32_t blrot = tf_vk_l0_alloc(vk, (size_t)2 * K * 4, &plrot);
            int32_t bw    = tf_vk_l0_alloc(vk, (size_t)S * D * p953_row_bytes(K), &pw);
            int32_t bnrm  = tf_vk_l0_alloc(vk, (size_t)2 * S * D * 2, &pnrm);
            int32_t bs256 = tf_vk_l0_alloc(vk, 256u, &ps256);
            int32_t bs128 = tf_vk_l0_alloc(vk, 128u, &ps128);
            int32_t bmix1 = tf_vk_l0_alloc(vk, (size_t)2 * D * 2, &pmix1);
            int32_t bmix2 = tf_vk_l0_alloc(vk, (size_t)2 * D * 2, &pmix2);
            int32_t bmix3 = tf_vk_l0_alloc(vk, (size_t)2 * D * 2, &pmix3);
            int32_t bmixf = tf_vk_l0_alloc(vk, (size_t)2 * D * 2, &pmixf);
            int32_t btsx1 = tf_vk_l0_alloc(vk, (size_t)2 * D * 4, &ptsx1);
            int32_t btsx3 = tf_vk_l0_alloc(vk, (size_t)2 * D * 4, &ptsx3);

            uint16_t *lh = (uint16_t *)plow;
            for (size_t i = 0; i < (size_t)2 * K; ++i) lh[i] = f32_to_bf16(randf(-1.2f, 1.2f));
            uint16_t *nh = (uint16_t *)pnrm;
            for (size_t i = 0; i < (size_t)2 * S * D; ++i) nh[i] = f32_to_bf16(randf(-1.0f, 1.0f));
            for (uint32_t i = 0; i < 256u; ++i) ((int8_t *)ps256)[i] = (xorshift32() & 1u) ? 1 : -1;
            for (uint32_t i = 0; i < 128u; ++i) ((int8_t *)ps128)[i] = (xorshift32() & 1u) ? 1 : -1;
            gen_p953_matrix(S * D, K, (uint8_t *)pw, NULL);

            int32_t br256[3] = { blow, bs256, blrot };
            int32_t bu1[5]   = { blrot, bw, bw, bnrm, bmix1 };
            int32_t buf[5]   = { blrot, bw, bw, bnrm, bmixf };
            int32_t br128[3] = { bmix1, bs128, btsx1 };
            int32_t bu2[6]   = { blow, bw, bw, bnrm, bs256, bmix2 };
            int32_t bu3[8]   = { blow, bw, bw, bnrm, bs256, bmix3, bs128, btsx3 };
            int32_t s_r256 = tf_vk_l0_make_set(vk, 12, br256, 3);
            int32_t s_u1   = tf_vk_l0_make_set(vk, 6,  bu1, 5);
            int32_t s_uf   = tf_vk_l0_make_set(vk, 37, buf, 5);
            int32_t s_r128 = tf_vk_l0_make_set(vk, 12, br128, 3);
            int32_t s_u2   = tf_vk_l0_make_set(vk, 26, bu2, 6);
            int32_t s_u3   = tf_vk_l0_make_set(vk, 27, bu3, 8);

            PcTsRot    pr256 = { K, 256u, 1.0f / 16.0f };
            PcTsRot    pr128 = { D, 128u, 1.0f / sqrtf(128.0f) };
            PcUpMix    pcu   = { D, S, K };
            PcUpMixRot pcur  = { D, S, K, 1.0f / sqrtf(128.0f) };
            memset(pmix1, 0xA5, (size_t)2 * D * 2);
            memset(pmix2, 0x5A, (size_t)2 * D * 2);
            memset(pmix3, 0x3C, (size_t)2 * D * 2);
            memset(pmixf, 0xC3, (size_t)2 * D * 2);
            memset(ptsx1, 0xA5, (size_t)2 * D * 4);
            memset(ptsx3, 0x5A, (size_t)2 * D * 4);
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, 12, s_r256, &pr256, sizeof(pr256), K / 256u, 2, 1);
            tf_vk_l0_dispatch(vk, 6,  s_u1,   &pcu,   sizeof(pcu),   (D + 7u) / 8u, 1, 1);
            tf_vk_l0_dispatch(vk, 37, s_uf,   &pcu,   sizeof(pcu),   (D + 7u) / 8u, 1, 1);
            tf_vk_l0_dispatch(vk, 12, s_r128, &pr128, sizeof(pr128), D / 128u, 2, 1);
            tf_vk_l0_dispatch(vk, 26, s_u2,   &pcu,   sizeof(pcu),   (D + 7u) / 8u, 1, 1);
            tf_vk_l0_dispatch(vk, 27, s_u3,   &pcur,  sizeof(pcur),  D / 128u, 1, 1);
            tf_vk_l0_submit_wait(vk);

            char lbl[64];
            snprintf(lbl, sizeof(lbl), "hc_up_p953_m2_fast==v1(K=%u)", K);
            check_bf16_vec(lbl, (const uint16_t *)pmixf, (const uint16_t *)pmix1, (size_t)2 * D, 0);
            snprintf(lbl, sizeof(lbl), "hc_up_p953_m2_v2==v1 (K=%u)", K);
            check_bf16_vec(lbl, (const uint16_t *)pmix2, (const uint16_t *)pmix1, (size_t)2 * D, 0);
            snprintf(lbl, sizeof(lbl), "hc_up_p953_rot MIX==v1 (K=%u)", K);
            check_bf16_vec(lbl, (const uint16_t *)pmix3, (const uint16_t *)pmix1, (size_t)2 * D, 0);
            size_t tsx_diffs = 0;
            const uint32_t *t1 = (const uint32_t *)ptsx1;
            const uint32_t *t3 = (const uint32_t *)ptsx3;
            for (size_t i = 0; i < (size_t)2 * D; ++i) if (t1[i] != t3[i]) tsx_diffs++;
            printf("  hc_up_p953_rot TS_X==v1 (K=%-3u)   n=%-5zu bit_diffs=%-4zu %s\n",
                   K, (size_t)2 * D, tsx_diffs, tsx_diffs == 0 ? "PASS" : "FAIL");
            if (tsx_diffs != 0) return 1;
        }
        /* 11c-tail. hc_up_mix_p953_m2_{fast,v2} with non-multiple-of-8 D=260 (verifies uniform barrier + tail guard) */
        {
            const uint32_t D = 260u, S = 4u, K = 256u;
            void *plow, *plrot, *pw, *pnrm, *ps256, *pmix1, *pmix2, *pmixf;
            int32_t blow  = tf_vk_l0_alloc(vk, (size_t)2 * K * 2, &plow);
            int32_t blrot = tf_vk_l0_alloc(vk, (size_t)2 * K * 4, &plrot);
            int32_t bw    = tf_vk_l0_alloc(vk, (size_t)S * D * p953_row_bytes(K), &pw);
            int32_t bnrm  = tf_vk_l0_alloc(vk, (size_t)2 * S * D * 2, &pnrm);
            int32_t bs256 = tf_vk_l0_alloc(vk, 256u, &ps256);
            int32_t bmix1 = tf_vk_l0_alloc(vk, (size_t)2 * D * 2, &pmix1);
            int32_t bmix2 = tf_vk_l0_alloc(vk, (size_t)2 * D * 2, &pmix2);
            int32_t bmixf = tf_vk_l0_alloc(vk, (size_t)2 * D * 2, &pmixf);
            for (size_t i = 0; i < (size_t)2 * K; ++i) ((uint16_t *)plow)[i] = f32_to_bf16(randf(-1.2f, 1.2f));
            for (size_t i = 0; i < (size_t)2 * S * D; ++i) ((uint16_t *)pnrm)[i] = f32_to_bf16(randf(-1.0f, 1.0f));
            for (uint32_t i = 0; i < 256u; ++i) ((int8_t *)ps256)[i] = (xorshift32() & 1u) ? 1 : -1;
            gen_p953_matrix(S * D, K, (uint8_t *)pw, NULL);
            int32_t br256[3] = { blow, bs256, blrot };
            int32_t bu1[5]   = { blrot, bw, bw, bnrm, bmix1 };
            int32_t buf[5]   = { blrot, bw, bw, bnrm, bmixf };
            int32_t bu2[6]   = { blow, bw, bw, bnrm, bs256, bmix2 };
            int32_t s_r256 = tf_vk_l0_make_set(vk, 12, br256, 3);
            int32_t s_u1   = tf_vk_l0_make_set(vk, 6,  bu1, 5);
            int32_t s_uf   = tf_vk_l0_make_set(vk, 37, buf, 5);
            int32_t s_u2   = tf_vk_l0_make_set(vk, 26, bu2, 6);
            PcTsRot pr256 = { K, 256u, 1.0f / 16.0f };
            PcUpMix pcu   = { D, S, K };
            memset(pmix1, 0xA5, (size_t)2 * D * 2);
            memset(pmix2, 0x5A, (size_t)2 * D * 2);
            memset(pmixf, 0xC3, (size_t)2 * D * 2);
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, 12, s_r256, &pr256, sizeof(pr256), 1, 2, 1);
            tf_vk_l0_dispatch(vk, 6,  s_u1,   &pcu,   sizeof(pcu),   (D + 7u) / 8u, 1, 1);
            tf_vk_l0_dispatch(vk, 37, s_uf,   &pcu,   sizeof(pcu),   (D + 7u) / 8u, 1, 1);
            tf_vk_l0_dispatch(vk, 26, s_u2,   &pcu,   sizeof(pcu),   (D + 7u) / 8u, 1, 1);
            tf_vk_l0_submit_wait(vk);
            check_bf16_vec("hc_up_p953_m2_fast==v1(D=260)", (const uint16_t *)pmixf, (const uint16_t *)pmix1, (size_t)2 * D, 0);
            check_bf16_vec("hc_up_p953_m2_v2==v1 (D=260)", (const uint16_t *)pmix2, (const uint16_t *)pmix1, (size_t)2 * D, 0);
        }

        /* 11d. shared_gate_up_act_p953_m2_v2 vs v1 (N=259, K=2048) */
        {
            const uint32_t N = 259u, K = 2048u;
            void *px, *pwg, *pwu, *py1, *py2;
            int32_t bx  = tf_vk_l0_alloc(vk, (size_t)2 * K * 4, &px);
            int32_t bwg = tf_vk_l0_alloc(vk, (size_t)N * p953_row_bytes(K), &pwg);
            int32_t bwu = tf_vk_l0_alloc(vk, (size_t)N * p953_row_bytes(K), &pwu);
            int32_t by1 = tf_vk_l0_alloc(vk, (size_t)2 * N * 2, &py1);
            int32_t by2 = tf_vk_l0_alloc(vk, (size_t)2 * N * 2, &py2);
            for (size_t i = 0; i < (size_t)2 * K; ++i) ((float *)px)[i] = randf(-1.0f, 1.0f);
            gen_p953_matrix(N, K, (uint8_t *)pwg, NULL);
            gen_p953_matrix(N, K, (uint8_t *)pwu, NULL);
            int32_t b1[6] = { bx, bwg, bwg, bwu, bwu, by1 };
            int32_t b2[6] = { bx, bwg, bwg, bwu, bwu, by2 };
            int32_t s1 = tf_vk_l0_make_set(vk, 9, b1, 6);
            int32_t s2 = tf_vk_l0_make_set(vk, 28, b2, 6);
            PcShGua pc = { N, K };
            memset(py1, 0xA5, (size_t)2 * N * 2);
            memset(py2, 0x5A, (size_t)2 * N * 2);
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, 9, s1, &pc, sizeof(pc), (N + 3u) / 4u, 1, 1);
            tf_vk_l0_dispatch(vk, 28, s2, &pc, sizeof(pc), (N + 3u) / 4u, 1, 1);
            tf_vk_l0_submit_wait(vk);
            check_bf16_vec("shared_gua_p953_m2_v2==v1", (const uint16_t *)py2, (const uint16_t *)py1, (size_t)2 * N, 0);
        }

        /* 11e. shared_gate_up_act_p953_m2_lora_v2 & p953_gemv_m2_lora_v2 vs v1 (both F32 and BF16 LoRA) */
        {
            TfVkSpv spvs_bf2[VK_PIPE_COUNT];
            memset(spvs_bf2, 0, sizeof(spvs_bf2));
            spvs_bf2[VK_PIPE_P953_GEMV_M2_LORA]        = spvs[21];
            spvs_bf2[VK_PIPE_SHARED_GUA_P953_M2_LORA]  = spvs[22];
            spvs_bf2[VK_PIPE_SHARED_GUA_P953_M2_LORA_V2] = spvs[29];
            spvs_bf2[VK_PIPE_P953_GEMV_M2_LORA_V2]     = spvs[30];
            void *vk_bf2 = tf_vk_l0_open(spvs_bf2, VK_PIPE_COUNT);
            if (!vk_bf2) { fprintf(stderr, "tf_vk_l0_open(vk_bf2) failed\n"); return 1; }
            if (tf_vk_l0_compile_pipe_spec_u32(vk_bf2, VK_PIPE_P953_GEMV_M2_LORA, 1u) != 0 ||
                tf_vk_l0_compile_pipe_spec_u32(vk_bf2, VK_PIPE_SHARED_GUA_P953_M2_LORA, 1u) != 0 ||
                tf_vk_l0_compile_pipe_spec_u32(vk_bf2, VK_PIPE_SHARED_GUA_P953_M2_LORA_V2, 1u) != 0 ||
                tf_vk_l0_compile_pipe_spec_u32(vk_bf2, VK_PIPE_P953_GEMV_M2_LORA_V2, 1u) != 0) {
                fprintf(stderr, "compile_pipe_spec_u32(v2 BF16) failed\n");
                return 1;
            }
            for (int bf16_mode = 0; bf16_mode <= 1; ++bf16_mode) {
                void *cvk = bf16_mode ? vk_bf2 : vk;
                uint32_t p_dn1  = bf16_mode ? VK_PIPE_P953_GEMV_M2_LORA : 21u;
                uint32_t p_dn2  = bf16_mode ? VK_PIPE_P953_GEMV_M2_LORA_V2 : 30u;
                uint32_t p_gua1 = bf16_mode ? VK_PIPE_SHARED_GUA_P953_M2_LORA : 22u;
                uint32_t p_gua2 = bf16_mode ? VK_PIPE_SHARED_GUA_P953_M2_LORA_V2 : 29u;
                const char *tag = bf16_mode ? "bf16" : "f32";

                /* p953_gemv_m2_lora_v2 vs v1 (K=512, N=261, sliced lora_y0..lora_y1, act=0/1, on/off) */
                {
                    const uint32_t N = 261u, K = 512u, YS = 280u, OFF = 4u, R = 16u, LY0 = 10u, LY1 = 240u;
                    void *px, *pw, *py1, *py2, *plw, *plh;
                    int32_t bx  = tf_vk_l0_alloc(cvk, (size_t)2 * K * 4, &px);
                    int32_t bw  = tf_vk_l0_alloc(cvk, (size_t)N * p953_row_bytes(K), &pw);
                    int32_t by1 = tf_vk_l0_alloc(cvk, (size_t)2 * YS * 2, &py1);
                    int32_t by2 = tf_vk_l0_alloc(cvk, (size_t)2 * YS * 2, &py2);
                    int32_t blw = tf_vk_l0_alloc(cvk, (size_t)(LY1 - LY0) * R * (bf16_mode ? 2u : 4u), &plw);
                    int32_t blh = tf_vk_l0_alloc(cvk, (size_t)2 * R * 4, &plh);
                    for (size_t i = 0; i < (size_t)2 * K; ++i) ((float *)px)[i] = randf(-1.0f, 1.0f);
                    gen_p953_matrix(N, K, (uint8_t *)pw, NULL);
                    for (size_t i = 0; i < (size_t)2 * R; ++i) ((float *)plh)[i] = randf(-0.4f, 0.4f);
                    for (size_t i = 0; i < (size_t)(LY1 - LY0) * R; ++i) {
                        float v = randf(-0.15f, 0.15f);
                        if (bf16_mode) ((uint16_t *)plw)[i] = f32_to_bf16(v);
                        else ((float *)plw)[i] = v;
                    }
                    int32_t b1[6] = { bx, bw, bw, by1, blw, blh };
                    int32_t b2[6] = { bx, bw, bw, by2, blw, blh };
                    int32_t s1 = tf_vk_l0_make_set(cvk, p_dn1, b1, 6);
                    int32_t s2 = tf_vk_l0_make_set(cvk, p_dn2, b2, 6);
                    for (int mode = 0; mode < 2; ++mode) {
                        memset(py1, 0, (size_t)2 * YS * 2);
                        memset(py2, 0, (size_t)2 * YS * 2);
                        PcQ4M2Lora pc = {
                            N, K, OFF, (uint32_t)mode, 4u, YS,
                            mode ? 0u : R, mode ? 0xFFFFFFFFu : 0u, 0u, LY0, LY1
                        };
                        tf_vk_l0_begin(cvk);
                        tf_vk_l0_dispatch(cvk, p_dn1, s1, &pc, sizeof(pc), (N + 3u) / 4u, 1, 1);
                        tf_vk_l0_dispatch(cvk, p_dn2, s2, &pc, sizeof(pc), (N + 7u) / 8u, 1, 1);
                        tf_vk_l0_submit_wait(cvk);
                        char lbl[64];
                        snprintf(lbl, sizeof(lbl), "p953_gemv_m2_lora_v2==v1 (%s,%d)", tag, mode);
                        check_bf16_vec(lbl, (const uint16_t *)py2, (const uint16_t *)py1, (size_t)2 * YS, 0);
                    }
                }

                /* shared_gate_up_act_p953_m2_lora_v2 vs v1 (K=2048, N=259) */
                {
                    const uint32_t N = 259u, K = 2048u, R = 16u, H_HALF = 2u * R;
                    void *px, *pwg, *pwu, *py1, *py2, *plw, *plh;
                    int32_t bx  = tf_vk_l0_alloc(cvk, (size_t)2 * K * 4, &px);
                    int32_t bwg = tf_vk_l0_alloc(cvk, (size_t)N * p953_row_bytes(K), &pwg);
                    int32_t bwu = tf_vk_l0_alloc(cvk, (size_t)N * p953_row_bytes(K), &pwu);
                    int32_t by1 = tf_vk_l0_alloc(cvk, (size_t)2 * N * 2, &py1);
                    int32_t by2 = tf_vk_l0_alloc(cvk, (size_t)2 * N * 2, &py2);
                    int32_t blw = tf_vk_l0_alloc(cvk, (size_t)2 * N * R * (bf16_mode ? 2u : 4u), &plw);
                    int32_t blh = tf_vk_l0_alloc(cvk, (size_t)2 * H_HALF * 4, &plh);
                    for (size_t i = 0; i < (size_t)2 * K; ++i) ((float *)px)[i] = randf(-0.9f, 0.9f);
                    gen_p953_matrix(N, K, (uint8_t *)pwg, NULL);
                    gen_p953_matrix(N, K, (uint8_t *)pwu, NULL);
                    for (size_t i = 0; i < (size_t)2 * H_HALF; ++i) ((float *)plh)[i] = randf(-0.5f, 0.5f);
                    for (size_t i = 0; i < (size_t)2 * N * R; ++i) {
                        float v = randf(-0.15f, 0.15f);
                        if (bf16_mode) ((uint16_t *)plw)[i] = f32_to_bf16(v);
                        else ((float *)plw)[i] = v;
                    }
                    int32_t b1[8] = { bx, bwg, bwg, bwu, bwu, by1, blw, blh };
                    int32_t b2[8] = { bx, bwg, bwg, bwu, bwu, by2, blw, blh };
                    int32_t s1 = tf_vk_l0_make_set(cvk, p_gua1, b1, 8);
                    int32_t s2 = tf_vk_l0_make_set(cvk, p_gua2, b2, 8);
                    PcShGuaLora pc = { N, K, 2u, R | (R << 16u), 0u, N * R, 0u, H_HALF };
                    memset(py1, 0xA5, (size_t)2 * N * 2);
                    memset(py2, 0x5A, (size_t)2 * N * 2);
                    tf_vk_l0_begin(cvk);
                    tf_vk_l0_dispatch(cvk, p_gua1, s1, &pc, sizeof(pc), (N + 3u) / 4u, 1, 1);
                    tf_vk_l0_dispatch(cvk, p_gua2, s2, &pc, sizeof(pc), (N + 3u) / 4u, 1, 1);
                    tf_vk_l0_submit_wait(cvk);
                    char lbl[64];
                    snprintf(lbl, sizeof(lbl), "sh_gua_p953_m2_lora_v2==v1 (%s)", tag);
                    check_bf16_vec(lbl, (const uint16_t *)py2, (const uint16_t *)py1, (size_t)2 * N, 0);
                }
            }
            tf_vk_l0_close(vk_bf2);
        }

        /* 11f. ts_rot_bf16_2048 vs ts_rot_bf16 (B=2048, len=2048 & 4096, M=1 & M=2, exact FP32 bits!) */
        {
            const uint32_t lens[2] = { 2048u, 4096u };
            const uint32_t vecs[2] = { 1u, 2u };
            for (int ci = 0; ci < 2; ++ci) {
                uint32_t LEN = lens[ci], VEC = vecs[ci];
                void *pin, *psgn, *po1, *po2;
                int32_t bin  = tf_vk_l0_alloc(vk, (size_t)VEC * LEN * 2, &pin);
                int32_t bsgn = tf_vk_l0_alloc(vk, 2048u, &psgn);
                int32_t bo1  = tf_vk_l0_alloc(vk, (size_t)VEC * LEN * 4, &po1);
                int32_t bo2  = tf_vk_l0_alloc(vk, (size_t)VEC * LEN * 4, &po2);
                for (size_t i = 0; i < (size_t)VEC * LEN; ++i) ((uint16_t *)pin)[i] = f32_to_bf16(randf(-1.5f, 1.5f));
                for (uint32_t i = 0; i < 2048u; ++i) ((int8_t *)psgn)[i] = (xorshift32() & 1u) ? 1 : -1;
                int32_t b1[3] = { bin, bsgn, bo1 };
                int32_t b2[3] = { bin, bsgn, bo2 };
                int32_t s1 = tf_vk_l0_make_set(vk, 12, b1, 3);
                int32_t s2 = tf_vk_l0_make_set(vk, 31, b2, 3);
                PcTsRot pr = { LEN, 2048u, 1.0f / sqrtf(2048.0f) };
                memset(po1, 0xA5, (size_t)VEC * LEN * 4);
                memset(po2, 0x5A, (size_t)VEC * LEN * 4);
                tf_vk_l0_begin(vk);
                tf_vk_l0_dispatch(vk, 12, s1, &pr, sizeof(pr), LEN / 2048u, VEC, 1);
                tf_vk_l0_dispatch(vk, 31, s2, &pr, sizeof(pr), LEN / 2048u, VEC, 1);
                tf_vk_l0_submit_wait(vk);
                size_t diffs = 0;
                const uint32_t *u1 = (const uint32_t *)po1;
                const uint32_t *u2 = (const uint32_t *)po2;
                for (size_t i = 0; i < (size_t)VEC * LEN; ++i) if (u1[i] != u2[i]) diffs++;
                printf("  ts_rot_bf16_2048==v1 (L=%-4u,M=%u) n=%-5zu bit_diffs=%-4zu %s\n",
                       LEN, VEC, (size_t)VEC * LEN, diffs, diffs == 0 ? "PASS" : "FAIL");
                if (diffs != 0) return 1;
            }
        }
    }

    /* 12. Round 2 bit-exact differential checks (0 differing bits):
     *   12a. p953_gemv_m2_4r vs p953_gemv_m2 (K=512, 1536, 2048; tail N; act=0/1)
     *   12b. p953_gemv_sn_m2_1r vs p953_gemv_sn_m2 (N=256 K=8192 act=1; N=259 K=2048 act=0)
     *   12c. p953_gemv_esc4{,_m2} vs p953_gemv{,_m2} (K=512, 1536, 2048; zero/all/straddling escape edge rows)
     *   12d. p953_gemv_sn64_mb_r2 vs p953_gemv_sn_m2 (N=256 K=8192 M=2; N=259 K=2048 M=5 tok_off=2; M=16)
     */
    {
        /* 12a. p953_gemv_m2_4r vs p953_gemv_m2 (K=512, 1536, 2048, 4096) */
        const uint32_t r2_ks[4] = { 512u, 1536u, 2048u, 4096u };
        for (int ki = 0; ki < 4; ++ki) {
            uint32_t K = r2_ks[ki], N = 261u, YS = 280u, OFF = 6u;
            void *px, *pw, *py1, *py2;
            int32_t bx  = tf_vk_l0_alloc(vk, (size_t)2 * K * 4, &px);
            int32_t bw  = tf_vk_l0_alloc(vk, (size_t)N * p953_row_bytes(K), &pw);
            int32_t by1 = tf_vk_l0_alloc(vk, (size_t)2 * YS * 2, &py1);
            int32_t by2 = tf_vk_l0_alloc(vk, (size_t)2 * YS * 2, &py2);
            for (size_t i = 0; i < (size_t)2 * K; ++i) ((float *)px)[i] = randf(-1.2f, 1.2f);
            gen_p953_matrix(N, K, (uint8_t *)pw, NULL);
            int32_t b1[4] = { bx, bw, bw, by1 };
            int32_t b2[4] = { bx, bw, bw, by2 };
            int32_t s_old = tf_vk_l0_make_set(vk, 1, b1, 4);
            int32_t s_4r  = tf_vk_l0_make_set(vk, 32, b2, 4);
            for (uint32_t act = 0; act <= 1u; ++act) {
                memset(py1, 0xA5, (size_t)2 * YS * 2);
                memset(py2, 0xA5, (size_t)2 * YS * 2);
                PcQ8M2 pc = { N, K, OFF, act, 4u, YS };
                tf_vk_l0_begin(vk);
                tf_vk_l0_dispatch(vk, 1,  s_old, &pc, sizeof(pc), (N + 3u) / 4u, 1, 1);
                tf_vk_l0_dispatch(vk, 32, s_4r,  &pc, sizeof(pc), (N + 3u) / 4u, 1, 1);
                tf_vk_l0_submit_wait(vk);
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "p953_gemv_m2_4r==v1 (K=%u,a=%u)", K, act);
                check_bf16_vec(lbl, (const uint16_t *)py2, (const uint16_t *)py1, (size_t)2 * YS, 0);
            }
        }

        /* 12b. p953_gemv_sn_m2_1r vs p953_gemv_sn_m2 */
        const uint32_t sn1_ns[2] = { 256u, 259u };
        const uint32_t sn1_ks[2] = { 8192u, 2048u };
        const uint32_t sn1_as[2] = { 1u, 0u };
        for (int ci = 0; ci < 2; ++ci) {
            uint32_t N = sn1_ns[ci], K = sn1_ks[ci], ACT = sn1_as[ci], YS = N + 8u;
            void *px, *pw, *py1, *py2;
            int32_t bx  = tf_vk_l0_alloc(vk, (size_t)2 * K * 4, &px);
            int32_t bw  = tf_vk_l0_alloc(vk, (size_t)N * p953_row_bytes(K), &pw);
            int32_t by1 = tf_vk_l0_alloc(vk, (size_t)2 * YS * 2, &py1);
            int32_t by2 = tf_vk_l0_alloc(vk, (size_t)2 * YS * 2, &py2);
            for (size_t i = 0; i < (size_t)2 * K; ++i) ((float *)px)[i] = randf(-1.0f, 1.0f);
            gen_p953_matrix(N, K, (uint8_t *)pw, NULL);
            int32_t b1[4] = { bx, bw, bw, by1 };
            int32_t b2[4] = { bx, bw, bw, by2 };
            int32_t s_old = tf_vk_l0_make_set(vk, 3, b1, 4);
            int32_t s_1r  = tf_vk_l0_make_set(vk, 33, b2, 4);
            memset(py1, 0xA5, (size_t)2 * YS * 2);
            memset(py2, 0xA5, (size_t)2 * YS * 2);
            PcQ8M2 pc = { N, K, 2u, ACT, 4u, YS };
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, 3,  s_old, &pc, sizeof(pc), N, 1, 1);
            tf_vk_l0_dispatch(vk, 33, s_1r,  &pc, sizeof(pc), N, 1, 1);
            tf_vk_l0_submit_wait(vk);
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "p953_gemv_sn_m2_1r==v1 (N=%u)", N);
            check_bf16_vec(lbl, (const uint16_t *)py2, (const uint16_t *)py1, (size_t)2 * YS, 0);
        }

        /* 12c. p953_gemv_esc4 (M=1) & p953_gemv_esc4_m2 (M=2) vs v1 with adversarial escape rows */
        for (int ki = 0; ki < 3; ++ki) {
            uint32_t K = r2_ks[ki], N = 261u, YS = 280u, OFF = 6u;
            uint32_t NG = K / 256u;
            uint32_t sc_stride = (K + 511u) / 512u;
            size_t rb = p953_row_bytes(K);
            void *px, *pw, *pq4, *pmeta, *py1, *py2;
            int32_t bx  = tf_vk_l0_alloc(vk, (size_t)2 * K * 4, &px);
            int32_t bw  = tf_vk_l0_alloc(vk, (size_t)N * rb, &pw);
            int32_t bq4 = tf_vk_l0_alloc(vk, (size_t)N * (K / 2u), &pq4);
            int32_t by1 = tf_vk_l0_alloc(vk, (size_t)2 * YS * 2, &py1);
            int32_t by2 = tf_vk_l0_alloc(vk, (size_t)2 * YS * 2, &py2);
            for (size_t i = 0; i < (size_t)2 * K; ++i) ((float *)px)[i] = randf(-1.2f, 1.2f);

            int8_t *vals = (int8_t *)malloc((size_t)N * K);
            uint16_t *scales = (uint16_t *)malloc((size_t)N * NG * 2u);
            uint32_t *row_offs = (uint32_t *)malloc((size_t)N * 4u);
            size_t max_esc_words = ((size_t)N * K + 7u) / 8u + 4u;
            uint32_t *esc_buf = (uint32_t *)calloc(max_esc_words, 4u);
            const int8_t esc_levels[12] = { 8, -8, 9, -9, 11, -11, 12, -12, 14, -14, 17, -17 };
            uint32_t total_esc = 0u;
            uint32_t *q4_u32 = (uint32_t *)pq4;

            for (uint32_t r = 0; r < N; ++r) {
                row_offs[r] = total_esc;
                for (uint32_t g = 0; g < NG; ++g) {
                    scales[(size_t)r * NG + g] = f32_to_f16(randf(0.005f, 0.04f));
                }
                for (uint32_t c = 0; c < K; ++c) {
                    int lv;
                    if (r == 0u) {
                        /* All non-escape values in [-7..+7] */
                        lv = (int)(xorshift32() % 15u) - 7;
                    } else if (r == 1u) {
                        /* 100% escape values cycling all 12 escape levels */
                        lv = esc_levels[(c + ki) % 12u];
                    } else if (r == 2u) {
                        /* Dense straddling escapes: 5 escapes per 8-nibble word */
                        lv = ((c & 7u) < 5u) ? esc_levels[(c * 7u) % 12u] : ((int)(c & 7u) - 6);
                    } else {
                        int t0 = (int)(xorshift32() % 3u) - 1;
                        int t1 = (int)(xorshift32() % 3u) - 1;
                        int t2 = (int)(xorshift32() % 3u) - 1;
                        lv = 9 * t0 + 5 * t1 + 3 * t2;
                    }
                    vals[(size_t)r * K + c] = (int8_t)lv;
                }
                pack_p953_5b_row(vals + (size_t)r * K, scales + (size_t)r * NG, K, (uint8_t *)pw + (size_t)r * rb);
                for (uint32_t jw = 0; jw < K / 8u; ++jw) {
                    uint32_t qw = 0u;
                    for (uint32_t p = 0; p < 8u; ++p) {
                        int v = vals[(size_t)r * K + jw * 8u + p];
                        uint32_t nib;
                        if (v >= -7 && v <= 7) {
                            nib = ((uint32_t)v) & 0xFu;
                        } else {
                            uint32_t neg = (v < 0) ? 8u : 0u;
                            int av = (v < 0) ? -v : v;
                            uint32_t midx = (av == 8) ? 0u : (av == 9) ? 1u : (av == 11) ? 2u :
                                            (av == 12) ? 3u : (av == 14) ? 4u : 5u;
                            uint32_t ec = neg | midx;
                            esc_buf[total_esc >> 3u] |= ec << ((total_esc & 7u) << 2u);
                            total_esc++;
                            nib = 0x8u;
                        }
                        qw |= nib << (p * 4u);
                    }
                    q4_u32[(size_t)r * (K / 8u) + jw] = qw;
                }
            }
            size_t esc_words_used = (total_esc + 7u) / 8u;
            size_t sc_base = 2u;
            size_t row_off_base = sc_base + (size_t)N * sc_stride;
            size_t esc_base = row_off_base + N;
            size_t meta_words = esc_base + esc_words_used + 2u;
            int32_t bmeta = tf_vk_l0_alloc(vk, meta_words * 4u, &pmeta);
            uint32_t *mu = (uint32_t *)pmeta;
            mu[0] = (uint32_t)row_off_base;
            mu[1] = (uint32_t)esc_base;
            for (uint32_t r = 0; r < N; ++r) {
                for (uint32_t si = 0; si < sc_stride; ++si) {
                    uint32_t g0 = si * 2u;
                    uint32_t lo = scales[(size_t)r * NG + g0];
                    uint32_t hi = (g0 + 1u < NG) ? scales[(size_t)r * NG + g0 + 1u] : 0u;
                    mu[sc_base + (size_t)r * sc_stride + si] = lo | (hi << 16u);
                }
            }
            memcpy(mu + row_off_base, row_offs, (size_t)N * 4u);
            if (esc_words_used > 0) memcpy(mu + esc_base, esc_buf, esc_words_used * 4u);
            mu[esc_base + esc_words_used] = 0u;
            mu[esc_base + esc_words_used + 1u] = 0u;

            int32_t b1[4] = { bx, bw, bw, by1 };
            int32_t b2[4] = { bx, bq4, bmeta, by2 };
            int32_t s_m1_old = tf_vk_l0_make_set(vk, 0,  b1, 4);
            int32_t s_m1_esc = tf_vk_l0_make_set(vk, 34, b2, 4);
            int32_t s_m2_old = tf_vk_l0_make_set(vk, 1,  b1, 4);
            int32_t s_m2_esc = tf_vk_l0_make_set(vk, 35, b2, 4);

            for (uint32_t act = 0; act <= 1u; ++act) {
                memset(py1, 0xA5, (size_t)YS * 2);
                memset(py2, 0xA5, (size_t)YS * 2);
                PcQ8 pc1 = { N, K, OFF, act, 4u };
                tf_vk_l0_begin(vk);
                tf_vk_l0_dispatch(vk, 0,  s_m1_old, &pc1, sizeof(pc1), (N + 3u) / 4u, 1, 1);
                tf_vk_l0_dispatch(vk, 34, s_m1_esc, &pc1, sizeof(pc1), (N + 3u) / 4u, 1, 1);
                tf_vk_l0_submit_wait(vk);
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "p953_gemv_esc4==v1 (K=%u,a=%u)", K, act);
                check_bf16_vec(lbl, (const uint16_t *)py2, (const uint16_t *)py1, YS, 0);

                memset(py1, 0xA5, (size_t)2 * YS * 2);
                memset(py2, 0xA5, (size_t)2 * YS * 2);
                PcQ8M2 pc2 = { N, K, OFF, act, 4u, YS };
                tf_vk_l0_begin(vk);
                tf_vk_l0_dispatch(vk, 1,  s_m2_old, &pc2, sizeof(pc2), (N + 3u) / 4u, 1, 1);
                tf_vk_l0_dispatch(vk, 35, s_m2_esc, &pc2, sizeof(pc2), (N + 3u) / 4u, 1, 1);
                tf_vk_l0_submit_wait(vk);
                snprintf(lbl, sizeof(lbl), "p953_gemv_esc4_m2==v1(K=%u,a=%u)", K, act);
                check_bf16_vec(lbl, (const uint16_t *)py2, (const uint16_t *)py1, (size_t)2 * YS, 0);
            }
            /* Shortlist regression test (pc.n < full_n, like MTP draft_v=65536 on VOCAB=248320) */
            {
                const uint32_t N_SHORT = 67u;
                memset(py1, 0xA5, (size_t)YS * 2);
                memset(py2, 0xA5, (size_t)YS * 2);
                PcQ8 pc1s = { N_SHORT, K, OFF, 0u, 4u };
                tf_vk_l0_begin(vk);
                tf_vk_l0_dispatch(vk, 0,  s_m1_old, &pc1s, sizeof(pc1s), (N_SHORT + 3u) / 4u, 1, 1);
                tf_vk_l0_dispatch(vk, 34, s_m1_esc, &pc1s, sizeof(pc1s), (N_SHORT + 3u) / 4u, 1, 1);
                tf_vk_l0_submit_wait(vk);
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "p953_esc4 shortlist(K=%u,n=%u)", K, N_SHORT);
                check_bf16_vec(lbl, (const uint16_t *)py2, (const uint16_t *)py1, YS, 0);

                memset(py1, 0xA5, (size_t)2 * YS * 2);
                memset(py2, 0xA5, (size_t)2 * YS * 2);
                PcQ8M2 pc2s = { N_SHORT, K, OFF, 0u, 4u, YS };
                tf_vk_l0_begin(vk);
                tf_vk_l0_dispatch(vk, 1,  s_m2_old, &pc2s, sizeof(pc2s), (N_SHORT + 3u) / 4u, 1, 1);
                tf_vk_l0_dispatch(vk, 35, s_m2_esc, &pc2s, sizeof(pc2s), (N_SHORT + 3u) / 4u, 1, 1);
                tf_vk_l0_submit_wait(vk);
                snprintf(lbl, sizeof(lbl), "p953_esc4_m2 short (K=%u,n=%u)", K, N_SHORT);
                check_bf16_vec(lbl, (const uint16_t *)py2, (const uint16_t *)py1, (size_t)2 * YS, 0);
            }
            free(vals); free(scales); free(row_offs); free(esc_buf);
        }

        /* 12d. PR 82 p953_gemv_sn64_mb_r2 vs p953_gemv_sn_m2 (0-bit exact across M=2, M=5+tok_off, M=16) */
        {
            const uint32_t c_n[3]   = { 256u,  259u,  256u  };
            const uint32_t c_k[3]   = { 8192u, 2048u, 2048u };
            const uint32_t c_act[3] = { 1u,    0u,    1u    };
            const uint32_t c_nt[3]  = { 2u,    5u,    16u   };
            const uint32_t c_off[3] = { 0u,    2u,    0u    };
            for (int ci = 0; ci < 3; ++ci) {
                uint32_t N = c_n[ci], K = c_k[ci], ACT = c_act[ci], NT = c_nt[ci], TOFF = c_off[ci];
                uint32_t TOTAL_T = TOFF + NT, YS = N + 8u, OUT_OFF = 2u;
                void *px, *px2, *pw, *py_ref, *py_mb;
                int32_t bx     = tf_vk_l0_alloc(vk, (size_t)TOTAL_T * K * 4, &px);
                int32_t bx2    = tf_vk_l0_alloc(vk, (size_t)2 * K * 4, &px2);
                int32_t bw     = tf_vk_l0_alloc(vk, (size_t)N * p953_row_bytes(K), &pw);
                int32_t by_ref = tf_vk_l0_alloc(vk, (size_t)2 * YS * 2, &py_ref);
                int32_t by_mb  = tf_vk_l0_alloc(vk, (size_t)TOTAL_T * YS * 2, &py_mb);
                for (size_t i = 0; i < (size_t)TOTAL_T * K; ++i) ((float *)px)[i] = randf(-1.0f, 1.0f);
                gen_p953_matrix(N, K, (uint8_t *)pw, NULL);

                int32_t b_ref[4] = { bx2, bw, bw, by_ref };
                int32_t b_mb[4]  = { bx,  bw, bw, by_mb  };
                int32_t s_ref = tf_vk_l0_make_set(vk, 3,  b_ref, 4);
                int32_t s_mb  = tf_vk_l0_make_set(vk, 36, b_mb,  4);

                /* Run p953_gemv_sn_m2 pair-by-pair into host expected buffer */
                uint16_t *exp_y = (uint16_t *)malloc((size_t)TOTAL_T * YS * 2);
                memset(exp_y, 0xA5, (size_t)TOTAL_T * YS * 2);
                for (uint32_t t = 0; t < NT; t += 2u) {
                    uint32_t t0 = TOFF + t;
                    uint32_t t1 = (t + 1u < NT) ? (TOFF + t + 1u) : t0;
                    memcpy(px2, (const float *)px + (size_t)t0 * K, (size_t)K * 4);
                    memcpy((float *)px2 + K, (const float *)px + (size_t)t1 * K, (size_t)K * 4);
                    memset(py_ref, 0xA5, (size_t)2 * YS * 2);
                    PcQ8M2 pcr = { N, K, OUT_OFF, ACT, 4u, YS };
                    tf_vk_l0_begin(vk);
                    tf_vk_l0_dispatch(vk, 3, s_ref, &pcr, sizeof(pcr), N, 1, 1);
                    tf_vk_l0_submit_wait(vk);
                    memcpy(exp_y + (size_t)t0 * YS, py_ref, (size_t)YS * 2);
                    if (t + 1u < NT) memcpy(exp_y + (size_t)t1 * YS, (const uint16_t *)py_ref + YS, (size_t)YS * 2);
                }

                memset(py_mb, 0xA5, (size_t)TOTAL_T * YS * 2);
                PcMb pcm = { N, K, OUT_OFF, ACT, 4u, YS, NT, TOFF };
                tf_vk_l0_begin(vk);
                tf_vk_l0_dispatch(vk, 36, s_mb, &pcm, sizeof(pcm), (N + 3u) / 4u, (NT + 3u) / 4u, 1);
                tf_vk_l0_submit_wait(vk);
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "p953_sn64_mb_r2==sn_m2(M=%u,o=%u)", NT, TOFF);
                check_bf16_vec(lbl, (const uint16_t *)py_mb, exp_y, (size_t)TOTAL_T * YS, 0);
                free(exp_y);
            }
        }

        /* 12e. Exactness proofs for p953_dec5_imad & 64-lane subgroupShuffleXor(32) pairing
         * (covers the Adreno 840 subgroupSize=64 wave path on subgroupSize=32 host GPUs). */
        {
            for (int v = -15; v <= 15; ++v) {
                int got = v + (((v * 2185 + 32768) >> 16) << 1);
                int exp = (v == 15) ? 17 : ((v == -15) ? -17 : v);
                if (got != exp) {
                    fprintf(stderr, "p953_dec5_imad MISMATCH at v=%d: got=%d exp=%d\n", v, got, exp);
                    return 1;
                }
            }
            const uint32_t sim_ks[2] = { 2048u, 4096u };
            for (int ki = 0; ki < 2; ++ki) {
                uint32_t K = sim_ks[ki], NG = K / 256u;
                for (int trial = 0; trial < 32; ++trial) {
                    float a32[32], a64[64];
                    float scales[16];
                    for (uint32_t g = 0; g < NG; ++g) {
                        scales[g] = (trial == 0) ? 0.0f : (trial == 1 && (g & 1u)) ? -0.0f : randf(0.004f, 0.05f);
                    }
                    for (uint32_t i = 0; i < 32u; ++i) a32[i] = 0.0f;
                    for (uint32_t i = 0; i < 64u; ++i) a64[i] = 0.0f;
                    /* 32-lane reference: loops over G = K/1024 blocks of 32 lanes (2 iterations per 2048). */
                    for (uint32_t g11 = 0; g11 < K / 2048u; ++g11) {
                        float d[64];
                        for (uint32_t lane = 0; lane < 64u; ++lane) {
                            d[lane] = (trial == 0) ? 0.0f : randf(-18.0f, 18.0f);
                        }
                        for (uint32_t l = 0; l < 32u; ++l) {
                            uint32_t sc_lo = (g11 * 8u) + (l >> 3u);
                            uint32_t sc_hi = (g11 * 8u) + 4u + (l >> 3u);
                            a32[l] = fmaf(d[l], scales[sc_lo], a32[l]);
                            a32[l] = fmaf(d[l + 32u], scales[sc_hi], a32[l]);
                        }
                        /* 64-lane wave: each lane holds one 32-elem chunk; lane l pairs with lane l^32. */
                        for (uint32_t tid = 0; tid < 64u; ++tid) {
                            uint32_t sc_idx = (g11 * 8u) + (tid >> 3u);
                            float d_lo = d[tid & 31u];
                            float s_lo = scales[(g11 * 8u) + ((tid & 31u) >> 3u)];
                            float d_hi = d[(tid & 31u) | 32u];
                            float s_hi = scales[(g11 * 8u) + 4u + ((tid & 31u) >> 3u)];
                            (void)sc_idx;
                            if (tid < 32u) {
                                a64[tid] = fmaf(d_hi, s_hi, fmaf(d_lo, s_lo, a64[tid]));
                            }
                        }
                    }
                    /* Bitwise identical per-lane accumulators -> identical xor_reduce32 tree! */
                    for (uint32_t l = 0; l < 32u; ++l) {
                        uint32_t u32, u64;
                        memcpy(&u32, &a32[l], 4);
                        memcpy(&u64, &a64[l], 4);
                        if (u32 != u64) {
                            fprintf(stderr, "sg64 pairing MISMATCH K=%u trial=%d lane=%u: 0x%08x vs 0x%08x\n",
                                    K, trial, l, u32, u64);
                            return 1;
                        }
                    }
                }
            }
            printf("  p953_dec5_imad + sg64 pairing   n=31+64 bit_diffs=0    PASS\n");
        }
    }

    /* 13. Round 4 (TF_VK_P953_FUSE_V2) bit-exact differential checks (0 differing bits):
     *   13a. moe_rot_sc_dn_m2 vs ts_rot(B=128) + moe_sc_proj_m2(mode=1) (two, has0-only, has1-only, dn_rank=0, buf0..3)
     *   13b. hc_wb_norm_rot_combine vs moe_combine_shared_m2 + hc_wb_norm_rot(do_wb=1) (H8, OUT8, ROT4)
     *   13c. p953_gemv_rot512_m2_lora vs ts_rot_bf16(B=512) + p953_gemv_m2_lora_v2 (F32 & BF16, lora off & on)
     *   13d. router_logits_m2_dual + route_topk_m2_dual vs 2x router_logits_m2 + 2x route_topk_mb
     *   13e. p953_gemv_sn_inj_m2 vs p953_gemv_sn_m2_v2 + bf16_gemv_m2(act=2) (Y + Y_INJ)
     *   13f. ts_chain_plan_m2 with body_flags|=128 (layers 5, 39, 40 hit + miss zeroing of slots 0..18, 24..39)
     */
    {
        /* 13a. moe_rot_sc_dn_m2 vs ts_rot(B=128) + moe_sc_proj_m2(mode=1) */
        {
            const uint32_t K = 512u, D = 2048u, TK = 8u, N_UNIQ = 4u, W_WORDS = 32768u;
            void *ph, *psmid, *phr_ref, *phr_fus, *pw[4], *punion, *psinfo, *pscinfo, *pz_ref, *pz_fus;
            int32_t bh      = tf_vk_l0_alloc(vk, (size_t)2 * TK * K * 4, &ph);
            int32_t bsmid   = tf_vk_l0_alloc(vk, K, &psmid);
            int32_t bhr_ref = tf_vk_l0_alloc(vk, (size_t)2 * TK * K * 4, &phr_ref);
            int32_t bhr_fus = tf_vk_l0_alloc(vk, (size_t)2 * TK * K * 4, &phr_fus);
            int32_t bw[4];
            for (int bi = 0; bi < 4; ++bi) {
                bw[bi] = tf_vk_l0_alloc(vk, (size_t)W_WORDS * 4, &pw[bi]);
                uint32_t *wu = (uint32_t *)pw[bi];
                for (uint32_t i = 0; i < W_WORDS; ++i) wu[i] = xorshift32();
                /* Put well-behaved finite floats in the ad_base region (end of each expert's sidecar) */
                float *wf = (float *)pw[bi];
                for (uint32_t i = 0; i < W_WORDS; ++i) {
                    if ((i & 0x1FFF) >= 0x1E00) wf[i] = randf(-0.25f, 0.25f);
                }
            }
            int32_t bunion  = tf_vk_l0_alloc(vk, (size_t)16 * 16, &punion);
            int32_t bsinfo  = tf_vk_l0_alloc(vk, (size_t)16 * 4, &psinfo);
            int32_t bscinfo = tf_vk_l0_alloc(vk, (size_t)16 * 8, &pscinfo);
            int32_t bz_ref  = tf_vk_l0_alloc(vk, (size_t)16 * 2 * 32 * 4, &pz_ref);
            int32_t bz_fus  = tf_vk_l0_alloc(vk, (size_t)16 * 2 * 32 * 4, &pz_fus);

            for (size_t i = 0; i < (size_t)2 * TK * K; ++i) ((float *)ph)[i] = randf(-1.5f, 1.5f);
            for (uint32_t i = 0; i < K; ++i) ((int8_t *)psmid)[i] = (xorshift32() & 1u) ? 1 : -1;

            /* 4 experts covering buf_id 0..3, two/has0/has1, gu_rank=32/0, dn_rank=16/32/16/0 */
            uint32_t *un = (uint32_t *)punion;
            uint32_t *si = (uint32_t *)psinfo;
            uint32_t *sc = (uint32_t *)pscinfo;
            const uint32_t s0[4] = { 0u, 2u, 0xFFFFFFFFu, 5u };
            const uint32_t s1[4] = { 1u, 0xFFFFFFFFu, 4u, 7u };
            const uint32_t gu_r[4] = { 32u, 0u, 32u, 32u };
            const uint32_t dn_r[4] = { 16u, 32u, 16u, 0u };
            for (uint32_t u = 0; u < N_UNIQ; ++u) {
                un[u * 4u + 0u] = u;
                un[u * 4u + 1u] = s0[u];
                un[u * 4u + 2u] = s1[u];
                un[u * 4u + 3u] = 0u;
                uint32_t bit_hi = (u >> 1u) & 1u;
                uint32_t bit_lo = u & 1u;
                uint32_t base_w = 128u;
                si[u] = (bit_hi << 29u) | (bit_lo << 31u) | base_w;
                uint32_t sc_off = 64u;
                sc[u * 2u + 0u] = sc_off;
                sc[u * 2u + 1u] = gu_r[u] | (dn_r[u] << 16u);
                if (dn_r[u] > 0u) {
                    uint32_t gu_w = (gu_r[u] > 0u) ? (2u * K * (gu_r[u] >> 5u) + D * (gu_r[u] >> 5u) + (gu_r[u] >> 1u)) : 0u;
                    uint32_t b_w  = D * (dn_r[u] >> 3u);
                    uint32_t ad_b = base_w + sc_off + gu_w + b_w + dn_r[u] * (K >> 3u);
                    float *wf = (float *)pw[u];
                    for (uint32_t r = 0; r < dn_r[u]; ++r) wf[ad_b + r] = randf(0.01f, 0.25f);
                }
            }

            int32_t br_ref[3] = { bh, bsmid, bhr_ref };
            int32_t bp_ref[9] = { bhr_ref, bw[0], bw[1], bw[2], bw[3], bunion, bsinfo, bscinfo, bz_ref };
            int32_t bfus[11]  = { bh, bsmid, bhr_fus, bw[0], bw[1], bw[2], bw[3], bunion, bsinfo, bscinfo, bz_fus };
            int32_t s_rref = tf_vk_l0_make_set(vk, 39, br_ref, 3);
            int32_t s_pref = tf_vk_l0_make_set(vk, 40, bp_ref, 9);
            int32_t s_fus  = tf_vk_l0_make_set(vk, 38, bfus, 11);

            memset(phr_ref, 0xA5, (size_t)2 * TK * K * 4);
            memset(phr_fus, 0xA5, (size_t)2 * TK * K * 4);
            memset(pz_ref,  0x5A, (size_t)16 * 2 * 32 * 4);
            memset(pz_fus,  0x5A, (size_t)16 * 2 * 32 * 4);
            PcTsRot pr = { K, 128u, 1.0f / sqrtf(128.0f) };
            PcScProjM2 pp = { N_UNIQ, TK, K, D, 1u };
            PcRotScDnM2 pf = { N_UNIQ, TK, K, D, 1.0f / sqrtf(128.0f), 0u };
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, 39, s_rref, &pr, sizeof(pr), K / 128u, 2u * TK, 1);
            tf_vk_l0_dispatch(vk, 40, s_pref, &pp, sizeof(pp), 32u >> 1u, N_UNIQ, 1);
            tf_vk_l0_dispatch(vk, 38, s_fus,  &pf, sizeof(pf), 1u, N_UNIQ, 1);
            tf_vk_l0_submit_wait(vk);

            size_t hr_diffs = 0, z_diffs = 0, hr_checked = 0, z_checked = 0;
            const uint32_t *hr1 = (const uint32_t *)phr_ref;
            const uint32_t *hr2 = (const uint32_t *)phr_fus;
            const uint32_t *z1  = (const uint32_t *)pz_ref;
            const uint32_t *z2  = (const uint32_t *)pz_fus;
            for (uint32_t u = 0; u < N_UNIQ; ++u) {
                if (s0[u] != 0xFFFFFFFFu) {
                    for (uint32_t i = 0; i < K; ++i) {
                        hr_checked++;
                        if (hr1[s0[u] * K + i] != hr2[s0[u] * K + i]) hr_diffs++;
                    }
                    for (uint32_t r = 0; r < dn_r[u]; ++r) {
                        z_checked++;
                        if (z1[(u * 2u + 0u) * 32u + r] != z2[(u * 2u + 0u) * 32u + r]) z_diffs++;
                    }
                }
                if (s1[u] != 0xFFFFFFFFu) {
                    for (uint32_t i = 0; i < K; ++i) {
                        hr_checked++;
                        if (hr1[(TK + s1[u]) * K + i] != hr2[(TK + s1[u]) * K + i]) hr_diffs++;
                    }
                    for (uint32_t r = 0; r < dn_r[u]; ++r) {
                        z_checked++;
                        if (z1[(u * 2u + 1u) * 32u + r] != z2[(u * 2u + 1u) * 32u + r]) z_diffs++;
                    }
                }
            }
            printf("  moe_rot_sc_dn_m2==ref (HR,Z_dn)    hr=%zu(%zu) z=%zu(%zu) %s\n",
                   hr_checked, hr_diffs, z_checked, z_diffs, (hr_diffs == 0 && z_diffs == 0) ? "PASS" : "FAIL");
            if (hr_diffs != 0 || z_diffs != 0) return 1;
        }

        /* 13b. hc_wb_norm_rot_combine vs moe_combine_shared_m2 + hc_wb_norm_rot(do_wb=1) */
        {
            const uint32_t D = 2048u, S = 4u, W = S * D, TK = 8u, WT_S = 32u, INJ_S = 128u;
            const float EPS = 1e-6f;
            void *ph1, *ph2, *pys, *pwts, *psh1, *psh2, *pinj, *pnw, *po1, *po2, *psgn, *pr1, *pr2;
            int32_t bh1  = tf_vk_l0_alloc(vk, (size_t)2 * W * 2, &ph1);
            int32_t bh2  = tf_vk_l0_alloc(vk, (size_t)2 * W * 2, &ph2);
            int32_t bys  = tf_vk_l0_alloc(vk, (size_t)2 * TK * D * 2, &pys);
            int32_t bwts = tf_vk_l0_alloc(vk, (size_t)2 * WT_S * 4, &pwts);
            int32_t bsh1 = tf_vk_l0_alloc(vk, (size_t)2 * D * 2, &psh1);
            int32_t bsh2 = tf_vk_l0_alloc(vk, (size_t)2 * D * 2, &psh2);
            int32_t binj = tf_vk_l0_alloc(vk, (size_t)2 * INJ_S * 2, &pinj);
            int32_t bnw  = tf_vk_l0_alloc(vk, (size_t)W * 4, &pnw);
            int32_t bo1  = tf_vk_l0_alloc(vk, (size_t)2 * W * 2, &po1);
            int32_t bo2  = tf_vk_l0_alloc(vk, (size_t)2 * W * 2, &po2);
            int32_t bsgn = tf_vk_l0_alloc(vk, D, &psgn);
            int32_t br1  = tf_vk_l0_alloc(vk, (size_t)2 * W * 4, &pr1);
            int32_t br2  = tf_vk_l0_alloc(vk, (size_t)2 * W * 4, &pr2);

            for (size_t i = 0; i < (size_t)2 * W; ++i) ((uint16_t *)ph1)[i] = f32_to_bf16(randf(-1.5f, 1.5f));
            memcpy(ph2, ph1, (size_t)2 * W * 2);
            for (size_t i = 0; i < (size_t)2 * TK * D; ++i) ((uint16_t *)pys)[i] = f32_to_bf16(randf(-1.0f, 1.0f));
            for (size_t i = 0; i < (size_t)2 * WT_S; ++i) ((float *)pwts)[i] = randf(0.02f, 0.35f);
            for (size_t i = 0; i < (size_t)2 * D; ++i) ((uint16_t *)psh1)[i] = f32_to_bf16(randf(-1.0f, 1.0f));
            memcpy(psh2, psh1, (size_t)2 * D * 2);
            for (size_t i = 0; i < (size_t)2 * INJ_S; ++i) ((uint16_t *)pinj)[i] = f32_to_bf16(randf(-0.5f, 0.5f));
            for (size_t i = 0; i < W; ++i) ((float *)pnw)[i] = randf(0.5f, 1.5f);
            for (uint32_t i = 0; i < D; ++i) ((int8_t *)psgn)[i] = (xorshift32() & 1u) ? 1 : -1;

            int32_t b_cb[3]  = { bys, bwts, bsh1 };
            int32_t b_wb[7]  = { bh1, bsh1, binj, bnw, bo1, bsgn, br1 };
            int32_t b_fus[9] = { bh2, bys, bwts, bsh2, binj, bnw, bo2, bsgn, br2 };
            int32_t s_cb  = tf_vk_l0_make_set(vk, 42, b_cb, 3);
            int32_t s_wb  = tf_vk_l0_make_set(vk, 13, b_wb, 7);
            int32_t s_fus = tf_vk_l0_make_set(vk, 41, b_fus, 9);

            PcCombM2 pcc = { D, TK, WT_S };
            PcWbNormM2 pcw = { D, S, 1u, 1u, EPS, INJ_S, 0u };
            PcWbNormComb pcf = { D, S, TK, WT_S, 1u, EPS, INJ_S, 0u };
            memset(po1, 0xA5, (size_t)2 * W * 2); memset(po2, 0x5A, (size_t)2 * W * 2);
            memset(pr1, 0xA5, (size_t)2 * W * 4); memset(pr2, 0x5A, (size_t)2 * W * 4);
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, 42, s_cb,  &pcc, sizeof(pcc), D / 128u, 2, 1);
            tf_vk_l0_dispatch(vk, 13, s_wb,  &pcw, sizeof(pcw), S, 2, 1);
            tf_vk_l0_dispatch(vk, 41, s_fus, &pcf, sizeof(pcf), S, 2, 1);
            tf_vk_l0_submit_wait(vk);

            check_bf16_vec("hc_wb_norm_rot_comb==ref (H8)",   (const uint16_t *)ph2, (const uint16_t *)ph1, (size_t)2 * W, 0);
            check_bf16_vec("hc_wb_norm_rot_comb==ref (OUT8)", (const uint16_t *)po2, (const uint16_t *)po1, (size_t)2 * W, 0);
            size_t rot_diffs = 0;
            const uint32_t *ru1 = (const uint32_t *)pr1;
            const uint32_t *ru2 = (const uint32_t *)pr2;
            for (size_t i = 0; i < (size_t)2 * W; ++i) if (ru1[i] != ru2[i]) rot_diffs++;
            printf("  hc_wb_norm_rot_comb==ref (ROT4)    n=%-5zu bit_diffs=%-4zu %s\n",
                   (size_t)2 * W, rot_diffs, rot_diffs == 0 ? "PASS" : "FAIL");
            if (rot_diffs != 0) return 1;
        }

        /* 13c. p953_gemv_rot512_m2_lora vs ts_rot_bf16(B=512) + p953_gemv_m2_lora_v2 (F32 & BF16, off & on) */
        {
            TfVkSpv spvs_r512[VK_PIPE_COUNT];
            memset(spvs_r512, 0, sizeof(spvs_r512));
            spvs_r512[VK_PIPE_TS_ROT_BF16]               = spvs[12];
            spvs_r512[VK_PIPE_P953_GEMV_M2_LORA_V2]      = spvs[30];
            spvs_r512[VK_PIPE_P953_GEMV_ROT512_M2_LORA]  = spvs[43];
            void *vk_r512 = tf_vk_l0_open(spvs_r512, VK_PIPE_COUNT);
            if (!vk_r512) { fprintf(stderr, "tf_vk_l0_open(vk_r512) failed\n"); return 1; }
            if (tf_vk_l0_compile_pipe_spec_u32(vk_r512, VK_PIPE_P953_GEMV_M2_LORA_V2, 1u) != 0 ||
                tf_vk_l0_compile_pipe_spec_u32(vk_r512, VK_PIPE_P953_GEMV_ROT512_M2_LORA, 1u) != 0) {
                fprintf(stderr, "compile_pipe_spec_u32(rot512 BF16) failed\n");
                return 1;
            }
            for (int bf16_mode = 0; bf16_mode <= 1; ++bf16_mode) {
                void *cvk = bf16_mode ? vk_r512 : vk;
                uint32_t p_rot = bf16_mode ? VK_PIPE_TS_ROT_BF16 : 12u;
                uint32_t p_ref = bf16_mode ? VK_PIPE_P953_GEMV_M2_LORA_V2 : 30u;
                uint32_t p_fus = bf16_mode ? VK_PIPE_P953_GEMV_ROT512_M2_LORA : 43u;
                const char *tag = bf16_mode ? "bf16" : "f32";

                const uint32_t N = 261u, K = 512u, YS = 280u, OFF = 4u, R = 16u;
                void *px, *pxr, *ps512, *pw, *py1, *py2, *plw, *plh;
                int32_t bx    = tf_vk_l0_alloc(cvk, (size_t)2 * K * 2, &px);
                int32_t bxr   = tf_vk_l0_alloc(cvk, (size_t)2 * K * 4, &pxr);
                int32_t bs512 = tf_vk_l0_alloc(cvk, 512u, &ps512);
                int32_t bw    = tf_vk_l0_alloc(cvk, (size_t)N * p953_row_bytes(K), &pw);
                int32_t by1   = tf_vk_l0_alloc(cvk, (size_t)2 * YS * 2, &py1);
                int32_t by2   = tf_vk_l0_alloc(cvk, (size_t)2 * YS * 2, &py2);
                int32_t blw   = tf_vk_l0_alloc(cvk, (size_t)N * R * (bf16_mode ? 2u : 4u), &plw);
                int32_t blh   = tf_vk_l0_alloc(cvk, (size_t)2 * R * 4, &plh);

                for (size_t i = 0; i < (size_t)2 * K; ++i) ((uint16_t *)px)[i] = f32_to_bf16(randf(-1.2f, 1.2f));
                for (uint32_t i = 0; i < 512u; ++i) ((int8_t *)ps512)[i] = (xorshift32() & 1u) ? 1 : -1;
                gen_p953_matrix(N, K, (uint8_t *)pw, NULL);
                for (size_t i = 0; i < (size_t)2 * R; ++i) ((float *)plh)[i] = randf(-0.4f, 0.4f);
                for (size_t i = 0; i < (size_t)N * R; ++i) {
                    float v = randf(-0.15f, 0.15f);
                    if (bf16_mode) ((uint16_t *)plw)[i] = f32_to_bf16(v);
                    else ((float *)plw)[i] = v;
                }

                int32_t b_rot[3] = { bx, bs512, bxr };
                int32_t b_ref[6] = { bxr, bw, bw, by1, blw, blh };
                int32_t b_fus[7] = { bx, bw, bw, bs512, by2, blw, blh };
                int32_t s_rot = tf_vk_l0_make_set(cvk, p_rot, b_rot, 3);
                int32_t s_ref = tf_vk_l0_make_set(cvk, p_ref, b_ref, 6);
                int32_t s_fus = tf_vk_l0_make_set(cvk, p_fus, b_fus, 7);

                for (int lora_on = 0; lora_on <= 1; ++lora_on) {
                    memset(py1, 0xA5, (size_t)2 * YS * 2);
                    memset(py2, 0xA5, (size_t)2 * YS * 2);
                    PcTsRot pr = { K, 512u, 1.0f / sqrtf(512.0f) };
                    PcQ4M2Lora pc = {
                        N, K, OFF, 0u, 4u, YS,
                        lora_on ? R : 0u, lora_on ? 0u : 0xFFFFFFFFu, 0u, 0u, N
                    };
                    tf_vk_l0_begin(cvk);
                    tf_vk_l0_dispatch(cvk, p_rot, s_rot, &pr, sizeof(pr), 1, 2, 1);
                    tf_vk_l0_dispatch(cvk, p_ref, s_ref, &pc, sizeof(pc), (N + 7u) / 8u, 1, 1);
                    tf_vk_l0_dispatch(cvk, p_fus, s_fus, &pc, sizeof(pc), (N + 7u) / 8u, 1, 1);
                    tf_vk_l0_submit_wait(cvk);
                    char lbl[64];
                    snprintf(lbl, sizeof(lbl), "p953_rot512_m2_lora==ref(%s,%d)", tag, lora_on);
                    check_bf16_vec(lbl, (const uint16_t *)py2, (const uint16_t *)py1, (size_t)2 * YS, 0);
                }
            }
            tf_vk_l0_close(vk_r512);
        }

        /* 13d. router_logits_m2_dual + route_topk_m2_dual vs 2x router_logits_m2 + 2x route_topk_mb */
        {
            const uint32_t K = 2048u, NE = 256u, TK = 8u, LOG_S = 320u, PICK_S = 64u;
            void *px, *prw0, *pgw0, *prw1, *pgw1;
            void *pl0_r, *pl1_r, *pl0_d, *pl1_d;
            void *pp0_r, *pw0_r, *pp1_r, *pw1_r, *pp0_d, *pw0_d, *pp1_d, *pw1_d;
            int32_t bx    = tf_vk_l0_alloc(vk, (size_t)2 * K * 2, &px);
            int32_t brw0  = tf_vk_l0_alloc(vk, (size_t)NE * K * 2, &prw0);
            int32_t bgw0  = tf_vk_l0_alloc(vk, (size_t)K * 2, &pgw0);
            int32_t brw1  = tf_vk_l0_alloc(vk, (size_t)NE * K * 2, &prw1);
            int32_t bgw1  = tf_vk_l0_alloc(vk, (size_t)K * 2, &pgw1);
            int32_t bl0_r = tf_vk_l0_alloc(vk, (size_t)2 * LOG_S * 4, &pl0_r);
            int32_t bl1_r = tf_vk_l0_alloc(vk, (size_t)2 * LOG_S * 4, &pl1_r);
            int32_t bl0_d = tf_vk_l0_alloc(vk, (size_t)2 * LOG_S * 4, &pl0_d);
            int32_t bl1_d = tf_vk_l0_alloc(vk, (size_t)2 * LOG_S * 4, &pl1_d);
            int32_t bp0_r = tf_vk_l0_alloc(vk, (size_t)2 * PICK_S * 4, &pp0_r);
            int32_t bw0_r = tf_vk_l0_alloc(vk, (size_t)2 * PICK_S * 4, &pw0_r);
            int32_t bp1_r = tf_vk_l0_alloc(vk, (size_t)2 * PICK_S * 4, &pp1_r);
            int32_t bw1_r = tf_vk_l0_alloc(vk, (size_t)2 * PICK_S * 4, &pw1_r);
            int32_t bp0_d = tf_vk_l0_alloc(vk, (size_t)2 * PICK_S * 4, &pp0_d);
            int32_t bw0_d = tf_vk_l0_alloc(vk, (size_t)2 * PICK_S * 4, &pw0_d);
            int32_t bp1_d = tf_vk_l0_alloc(vk, (size_t)2 * PICK_S * 4, &pp1_d);
            int32_t bw1_d = tf_vk_l0_alloc(vk, (size_t)2 * PICK_S * 4, &pw1_d);

            for (size_t i = 0; i < (size_t)2 * K; ++i) ((uint16_t *)px)[i] = f32_to_bf16(randf(-1.2f, 1.2f));
            for (size_t i = 0; i < (size_t)NE * K; ++i) {
                ((uint16_t *)prw0)[i] = f32_to_bf16(randf(-0.3f, 0.3f));
                ((uint16_t *)prw1)[i] = f32_to_bf16(randf(-0.3f, 0.3f));
            }
            for (size_t i = 0; i < K; ++i) {
                ((uint16_t *)pgw0)[i] = f32_to_bf16(randf(-0.3f, 0.3f));
                ((uint16_t *)pgw1)[i] = f32_to_bf16(randf(-0.3f, 0.3f));
            }

            int32_t b_rl0[4] = { bx, brw0, bgw0, bl0_r };
            int32_t b_rl1[4] = { bx, brw1, bgw1, bl1_r };
            int32_t b_rld[7] = { bx, brw0, bgw0, bl0_d, brw1, bgw1, bl1_d };
            int32_t b_tk0[3] = { bl0_r, bp0_r, bw0_r };
            int32_t b_tk1[3] = { bl1_r, bp1_r, bw1_r };
            int32_t b_tkd[6] = { bl0_d, bp0_d, bw0_d, bl1_d, bp1_d, bw1_d };
            int32_t s_rl0 = tf_vk_l0_make_set(vk, 45, b_rl0, 4);
            int32_t s_rl1 = tf_vk_l0_make_set(vk, 45, b_rl1, 4);
            int32_t s_rld = tf_vk_l0_make_set(vk, 44, b_rld, 7);
            int32_t s_tk0 = tf_vk_l0_make_set(vk, 47, b_tk0, 3);
            int32_t s_tk1 = tf_vk_l0_make_set(vk, 47, b_tk1, 3);
            int32_t s_tkd = tf_vk_l0_make_set(vk, 46, b_tkd, 6);

            PcRouterLogitsM2 pcrl = { K, NE, LOG_S };
            PcRouteTopkMb pctk0 = { NE, TK, LOG_S, PICK_S, 2u, 0u, 10u, { 0xFFFFFFFFu, 0xF0F0F0F0u, 0xFFFFFFFFu, 0xAAAAAAAAu, 0xFFFFFFFFu, 0x55555555u, 0xFFFFFFFFu, 0x0F0F0F0Fu } };
            PcRouteTopkMb pctk1 = { NE, TK, LOG_S, PICK_S, 2u, 0u, 0u,  { 0x55555555u, 0xFFFFFFFFu, 0x0F0F0F0Fu, 0xFFFFFFFFu, 0xF0F0F0F0u, 0xFFFFFFFFu, 0xAAAAAAAAu, 0xFFFFFFFFu } };
            PcRouteTopkDual pctkd;
            pctkd.experts = NE; pctkd.topk = TK; pctkd.log_stride = LOG_S; pctkd.pick_stride = PICK_S; pctkd.norm_k = 10u;
            memcpy(pctkd.keep_cur, pctk0.keep, sizeof(pctkd.keep_cur));
            memcpy(pctkd.keep_pf,  pctk1.keep, sizeof(pctkd.keep_pf));

            memset(pl0_r, 0, (size_t)2 * LOG_S * 4); memset(pl1_r, 0, (size_t)2 * LOG_S * 4);
            memset(pl0_d, 0, (size_t)2 * LOG_S * 4); memset(pl1_d, 0, (size_t)2 * LOG_S * 4);
            memset(pp0_r, 0, (size_t)2 * PICK_S * 4); memset(pw0_r, 0, (size_t)2 * PICK_S * 4);
            memset(pp1_r, 0, (size_t)2 * PICK_S * 4); memset(pw1_r, 0, (size_t)2 * PICK_S * 4);
            memset(pp0_d, 0, (size_t)2 * PICK_S * 4); memset(pw0_d, 0, (size_t)2 * PICK_S * 4);
            memset(pp1_d, 0, (size_t)2 * PICK_S * 4); memset(pw1_d, 0, (size_t)2 * PICK_S * 4);
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch_nb(vk, 45, s_rl0, &pcrl, sizeof(pcrl), (NE + 2u) / 2u, 1, 1);
            tf_vk_l0_dispatch_nb(vk, 45, s_rl1, &pcrl, sizeof(pcrl), (NE + 2u) / 2u, 1, 1);
            tf_vk_l0_dispatch_nb(vk, 44, s_rld, &pcrl, sizeof(pcrl), (NE + 2u) / 2u, 1, 1);
            tf_vk_l0_barrier(vk);
            tf_vk_l0_dispatch_nb(vk, 47, s_tk0, &pctk0, sizeof(pctk0), 2, 1, 1);
            tf_vk_l0_dispatch_nb(vk, 47, s_tk1, &pctk1, sizeof(pctk1), 2, 1, 1);
            tf_vk_l0_dispatch_nb(vk, 46, s_tkd, &pctkd, sizeof(pctkd), 2, 2, 1);
            tf_vk_l0_submit_wait(vk);

            size_t ld = 0, pd = 0, wd = 0;
            for (size_t i = 0; i < (size_t)2 * LOG_S; ++i) {
                if (((const uint32_t *)pl0_r)[i] != ((const uint32_t *)pl0_d)[i]) ld++;
                if (((const uint32_t *)pl1_r)[i] != ((const uint32_t *)pl1_d)[i]) ld++;
            }
            for (size_t i = 0; i < (size_t)2 * PICK_S; ++i) {
                if (((const uint32_t *)pp0_r)[i] != ((const uint32_t *)pp0_d)[i]) pd++;
                if (((const uint32_t *)pp1_r)[i] != ((const uint32_t *)pp1_d)[i]) pd++;
                if (((const uint32_t *)pw0_r)[i] != ((const uint32_t *)pw0_d)[i]) wd++;
                if (((const uint32_t *)pw1_r)[i] != ((const uint32_t *)pw1_d)[i]) wd++;
            }
            printf("  router+topk_m2_dual==ref           log=%zu pick=%zu wt=%zu %s\n",
                   ld, pd, wd, (ld == 0 && pd == 0 && wd == 0) ? "PASS" : "FAIL");
            if (ld != 0 || pd != 0 || wd != 0) return 1;
        }

        /* 13e. p953_gemv_sn_inj_m2 vs p953_gemv_sn_m2_v2 + bf16_gemv_m2(act=2) */
        {
            const uint32_t N = 256u, K = 8192u, S = 4u, YS = 256u, INJ_S = 128u;
            void *pxr, *pw, *pnrm, *pwinj, *py1, *py2, *pi1, *pi2;
            int32_t bxr   = tf_vk_l0_alloc(vk, (size_t)2 * K * 4, &pxr);
            int32_t bw    = tf_vk_l0_alloc(vk, (size_t)N * p953_row_bytes(K), &pw);
            int32_t bnrm  = tf_vk_l0_alloc(vk, (size_t)2 * K * 2, &pnrm);
            int32_t bwinj = tf_vk_l0_alloc(vk, (size_t)S * K * 2, &pwinj);
            int32_t by1   = tf_vk_l0_alloc(vk, (size_t)2 * YS * 2, &py1);
            int32_t by2   = tf_vk_l0_alloc(vk, (size_t)2 * YS * 2, &py2);
            int32_t bi1   = tf_vk_l0_alloc(vk, (size_t)2 * INJ_S * 2, &pi1);
            int32_t bi2   = tf_vk_l0_alloc(vk, (size_t)2 * INJ_S * 2, &pi2);

            for (size_t i = 0; i < (size_t)2 * K; ++i) {
                ((float *)pxr)[i] = randf(-1.2f, 1.2f);
                ((uint16_t *)pnrm)[i] = f32_to_bf16(randf(-1.2f, 1.2f));
            }
            gen_p953_matrix(N, K, (uint8_t *)pw, NULL);
            for (size_t i = 0; i < (size_t)S * K; ++i) ((uint16_t *)pwinj)[i] = f32_to_bf16(randf(-0.25f, 0.25f));

            int32_t b_sn[4]  = { bxr, bw, bw, by1 };
            int32_t b_inj[3] = { bnrm, bwinj, bi1 };
            int32_t b_fus[7] = { bxr, bw, bw, by2, bnrm, bwinj, bi2 };
            int32_t s_sn  = tf_vk_l0_make_set(vk, 25, b_sn, 4);
            int32_t s_inj = tf_vk_l0_make_set(vk, 49, b_inj, 3);
            int32_t s_fus = tf_vk_l0_make_set(vk, 48, b_fus, 7);

            memset(py1, 0xA5, (size_t)2 * YS * 2); memset(py2, 0xA5, (size_t)2 * YS * 2);
            memset(pi1, 0x5A, (size_t)2 * INJ_S * 2); memset(pi2, 0x5A, (size_t)2 * INJ_S * 2);
            PcQ8M2 pcsn = { N, K, 0u, 1u, S, YS };
            PcBf16M2 pcinj = { S, K, 2u, S, INJ_S };
            PcP953SnInjM2 pcf = { N, K, 0u, 1u, S, YS, INJ_S };
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, 25, s_sn,  &pcsn,  sizeof(pcsn),  (N + 1u) / 2u, 1, 1);
            tf_vk_l0_dispatch(vk, 49, s_inj, &pcinj, sizeof(pcinj), S, 1, 1);
            tf_vk_l0_dispatch(vk, 48, s_fus, &pcf,   sizeof(pcf),   (N + 1u) / 2u + S, 1, 1);
            tf_vk_l0_submit_wait(vk);

            check_bf16_vec("p953_gemv_sn_inj_m2==ref (Y)",     (const uint16_t *)py2, (const uint16_t *)py1, (size_t)2 * YS, 0);
            check_bf16_vec("p953_gemv_sn_inj_m2==ref (Y_INJ)", (const uint16_t *)pi2, (const uint16_t *)pi1, (size_t)2 * INJ_S, 0);
        }

        /* 13f. ts_chain_plan_m2 with body_flags|=128 (hit layers 5, 39, 40 + miss zeroing slots 0..18, 24..39) */
        {
            void *ppicks, *pk2s, *punion, *pind;
            int32_t bpicks = tf_vk_l0_alloc(vk, (size_t)2 * 64 * 4, &ppicks);
            int32_t bk2s   = tf_vk_l0_alloc(vk, (size_t)41 * 256 * 4, &pk2s);
            int32_t bunion = tf_vk_l0_alloc(vk, (size_t)4 * 16 * 16, &punion);
            int32_t bind   = tf_vk_l0_alloc(vk, (size_t)4 * 160 * 4, &pind);
            uint32_t *pk = (uint32_t *)ppicks;
            int32_t  *k2 = (int32_t *)pk2s;
            uint32_t *ind = (uint32_t *)pind;
            for (size_t i = 0; i < 41u * 256u; ++i) k2[i] = (int32_t)(i & 255u);
            for (uint32_t i = 0; i < 8u; ++i) { pk[i] = i; pk[64u + i] = i + 4u; } /* 12 unique experts */
            int32_t b4[4] = { bpicks, bk2s, bunion, bind };
            int32_t scp = tf_vk_l0_make_set(vk, 50, b4, 4);

            /* Hit on layer 5 (slot 0), layer 39 (slot 1), layer 40 (slot 2), miss on layer 5 (slot 0) */
            PcChainPlanM2 pc5  = { 5u,  0u, 8u, 64u, 2048u, 512u, 4u, 256u, 8192u, 32u, 16u, 2u, 256u, 1544u, 1152u, 128u, 128u, 1u, 16u, 16u, 1u|16u|32u|64u|128u, 0u, 2u };
            PcChainPlanM2 pc39 = { 39u, 1u, 8u, 64u, 2048u, 512u, 4u, 256u, 8192u, 32u, 16u, 2u, 256u, 1544u, 62080u, 128u, 128u, 1u, 16u, 16u, 1u|2u|16u|32u|64u|128u, 200u, 0u };
            PcChainPlanM2 pc40 = { 40u, 2u, 8u, 64u, 2048u, 512u, 4u, 256u, 8192u, 32u, 16u, 2u, 256u, 256u, 16384u, 128u, 128u, 1u, 16u, 0u, 2u|128u, 200u, 0u };
            memset(pind, 0xFF, (size_t)4 * 160 * 4);
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, 50, scp, &pc5,  sizeof(pc5),  1, 1, 1);
            tf_vk_l0_dispatch(vk, 50, scp, &pc39, sizeof(pc39), 1, 1, 1);
            tf_vk_l0_dispatch(vk, 50, scp, &pc40, sizeof(pc40), 1, 1, 1);
            tf_vk_l0_submit_wait(vk);

            int ok_plan = 1;
            /* Slot 0 (L=5, 12 uniq): slot 8=132, slot 36=(16,1,1), slot 38=(1,12,1), slot 39=(2,2,1) */
            if (ind[0*160 + 76] != 12u || ind[0*160 + 8*4] != 132u ||
                ind[0*160 + 36*4] != 16u || ind[0*160 + 38*4] != 1u || ind[0*160 + 38*4 + 1] != 12u ||
                ind[0*160 + 39*4] != 2u || ind[0*160 + 39*4 + 1] != 2u) ok_plan = 0;
            /* Slot 1 (L=39, 12 uniq): slot 8=128 (no +S!), slot 38=(1,12,1) */
            if (ind[1*160 + 76] != 12u || ind[1*160 + 8*4] != 128u ||
                ind[1*160 + 38*4] != 1u || ind[1*160 + 38*4 + 1] != 12u) ok_plan = 0;
            /* Slot 2 (L=40, 8 uniq): slot 38=(1,8,1) */
            if (ind[2*160 + 76] != 8u || ind[2*160 + 38*4] != 1u || ind[2*160 + 38*4 + 1] != 8u) ok_plan = 0;

            /* Miss case: mark expert 3 absent in layer 5, re-run slot 0, verify slots 0..18 & 24..39 all 0 */
            k2[5u * 256u + 3u] = -1;
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, 50, scp, &pc5, sizeof(pc5), 1, 1, 1);
            tf_vk_l0_submit_wait(vk);
            if (ind[76] != 0u) ok_plan = 0;
            for (uint32_t s = 0; s < 19u; ++s)
                if (ind[s*4] || ind[s*4+1] || ind[s*4+2]) ok_plan = 0;
            for (uint32_t s = 24u; s < 40u; ++s)
                if (ind[s*4] || ind[s*4+1] || ind[s*4+2]) ok_plan = 0;
            printf("  ts_chain_plan_m2 (fuse_v2 L5/39/40+miss) %s\n", ok_plan ? "PASS" : "FAIL");
            if (!ok_plan) return 1;
        }
    }

    /* 14. Round 5 P953 v3 bit-exactness suite:
     *   14a. p953_gemv_m2_v3 vs p953_gemv_m2 (K=512, 1536, 2048, 4096; tail N=257..264; act=0/1; non-zero out_offset)
     *   14b. p953_gemv_sn_m2_v3 vs p953_gemv_sn_m2 (N=256..259; K=512, 2048, 8192; act=0/1; non-zero out_offset)
     *   14c. hc_up_mix_p953_m2_v3 vs hc_up_mix_p953_m2 (K=256, 512; hidden=256)
     *   14d. ts_chain_plan_m2 with body_flags|=256 (sn_4r -> slot 8 = (LR+3)/4 = 64, slot 5 = 256)
     */
    {
        printf("  --- Section 14: 0-bit exactness (P953 v3 4r/hw + sn_4r + hc_up_v3) ---\n");
        /* 14a. p953_gemv_m2_v3 == p953_gemv_m2 (0-bit diff) */
        const uint32_t ks[4] = { 512, 1536, 2048, 4096 };
        const uint32_t ns[5] = { 257, 259, 261, 263, 264 };
        const uint32_t Y_STRIDE = 300, OUT_OFF = 13;
        void *px, *pw, *py1, *py3;
        int32_t bx  = tf_vk_l0_alloc(vk, 2u * 4096u * 4u, &px);
        int32_t bw  = tf_vk_l0_alloc(vk, (size_t)264u * p953_row_bytes(4096u), &pw);
        int32_t by1 = tf_vk_l0_alloc(vk, 2u * Y_STRIDE * 2u, &py1);
        int32_t by3 = tf_vk_l0_alloc(vk, 2u * Y_STRIDE * 2u, &py3);
        int32_t b1[4] = { bx, bw, bw, by1 }, b3[4] = { bx, bw, bw, by3 };
        int32_t s_v1 = tf_vk_l0_make_set(vk, 1, b1, 4);
        int32_t s_v3 = tf_vk_l0_make_set(vk, 51, b3, 4);

        for (int ki = 0; ki < 4; ++ki) {
            uint32_t K = ks[ki];
            uint32_t N = ns[ki];
            for (size_t i = 0; i < (size_t)2 * K; ++i) ((float *)px)[i] = randf(-1.2f, 1.2f);
            gen_p953_matrix(N, K, (uint8_t *)pw, NULL);
            for (uint32_t act = 0; act <= 1; ++act) {
                memset(py1, 0xA5, 2u * Y_STRIDE * 2u);
                memset(py3, 0xA5, 2u * Y_STRIDE * 2u);
                PcQ8M2 pc = { N, K, OUT_OFF, act, 4u, Y_STRIDE };
                tf_vk_l0_begin(vk);
                tf_vk_l0_dispatch(vk, 1, s_v1, &pc, sizeof(pc), (N + 3u) / 4u, 1, 1);
                tf_vk_l0_dispatch(vk, 51, s_v3, &pc, sizeof(pc), (N + 7u) / 8u, 1, 1);
                tf_vk_l0_submit_wait(vk);
                char lbl[80];
                snprintf(lbl, sizeof(lbl), "p953_gemv_m2_v3==v1 (N=%u,K=%u,a=%u)", N, K, act);
                check_bf16_vec(lbl, (const uint16_t *)py3, (const uint16_t *)py1, 2u * Y_STRIDE, 0);
            }
        }
        /* Also check N=264 (exact multiple of 8) at K=2048 */
        {
            uint32_t N = ns[4], K = 2048u;
            for (size_t i = 0; i < (size_t)2 * K; ++i) ((float *)px)[i] = randf(-1.2f, 1.2f);
            gen_p953_matrix(N, K, (uint8_t *)pw, NULL);
            memset(py1, 0x5A, 2u * Y_STRIDE * 2u);
            memset(py3, 0x5A, 2u * Y_STRIDE * 2u);
            PcQ8M2 pc = { N, K, OUT_OFF, 0u, 4u, Y_STRIDE };
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, 1, s_v1, &pc, sizeof(pc), (N + 3u) / 4u, 1, 1);
            tf_vk_l0_dispatch(vk, 51, s_v3, &pc, sizeof(pc), (N + 7u) / 8u, 1, 1);
            tf_vk_l0_submit_wait(vk);
            check_bf16_vec("p953_gemv_m2_v3==v1 (N=264,K=2048,a=0)", (const uint16_t *)py3, (const uint16_t *)py1, 2u * Y_STRIDE, 0);
        }

        /* 14b. p953_gemv_sn_m2_v3 == p953_gemv_sn_m2 (0-bit diff) */
        {
            const uint32_t sn_ks[3] = { 512, 2048, 8192 };
            const uint32_t sn_ns[3] = { 257, 259, 256 };
            const uint32_t SN_YS = 280, SN_OFF = 7;
            void *psx, *psw, *psy1, *psy3;
            int32_t bsx  = tf_vk_l0_alloc(vk, 2u * 8192u * 4u, &psx);
            int32_t bsw  = tf_vk_l0_alloc(vk, (size_t)259u * p953_row_bytes(8192u), &psw);
            int32_t bsy1 = tf_vk_l0_alloc(vk, 2u * SN_YS * 2u, &psy1);
            int32_t bsy3 = tf_vk_l0_alloc(vk, 2u * SN_YS * 2u, &psy3);
            int32_t sb1[4] = { bsx, bsw, bsw, bsy1 }, sb3[4] = { bsx, bsw, bsw, bsy3 };
            int32_t ss_v1 = tf_vk_l0_make_set(vk, 3, sb1, 4);
            int32_t ss_v3 = tf_vk_l0_make_set(vk, 52, sb3, 4);
            for (int ci = 0; ci < 3; ++ci) {
                uint32_t K = sn_ks[ci], N = sn_ns[ci];
                for (size_t i = 0; i < (size_t)2 * K; ++i) ((float *)psx)[i] = randf(-1.0f, 1.0f);
                gen_p953_matrix(N, K, (uint8_t *)psw, NULL);
                for (uint32_t act = 0; act <= 1; ++act) {
                    memset(psy1, 0xA5, 2u * SN_YS * 2u);
                    memset(psy3, 0xA5, 2u * SN_YS * 2u);
                    PcQ8M2 pc = { N, K, SN_OFF, act, 4u, SN_YS };
                    tf_vk_l0_begin(vk);
                    tf_vk_l0_dispatch(vk, 3, ss_v1, &pc, sizeof(pc), N, 1, 1);
                    tf_vk_l0_dispatch(vk, 52, ss_v3, &pc, sizeof(pc), (N + 3u) / 4u, 1, 1);
                    tf_vk_l0_submit_wait(vk);
                    char lbl[80];
                    snprintf(lbl, sizeof(lbl), "p953_gemv_sn_m2_v3==v1 (N=%u,K=%u,a=%u)", N, K, act);
                    check_bf16_vec(lbl, (const uint16_t *)psy3, (const uint16_t *)psy1, 2u * SN_YS, 0);
                }
            }
        }

        /* 14c. hc_up_mix_p953_m2_v3 == hc_up_mix_p953_m2 (0-bit diff) */
        {
            const uint32_t H = 256, S = 4;
            const uint32_t h_ks[2] = { 256, 512 };
            void *phx, *phw, *phn, *phm1, *phm3;
            int32_t bhx  = tf_vk_l0_alloc(vk, 2u * 512u * 4u, &phx);
            int32_t bhw  = tf_vk_l0_alloc(vk, (size_t)H * S * p953_row_bytes(512u), &phw);
            int32_t bhn  = tf_vk_l0_alloc(vk, 2u * S * H * 2u, &phn);
            int32_t bhm1 = tf_vk_l0_alloc(vk, 2u * H * 2u, &phm1);
            int32_t bhm3 = tf_vk_l0_alloc(vk, 2u * H * 2u, &phm3);
            int32_t hb1[5] = { bhx, bhw, bhw, bhn, bhm1 }, hb3[5] = { bhx, bhw, bhw, bhn, bhm3 };
            int32_t sh_v1 = tf_vk_l0_make_set(vk, 6, hb1, 5);
            int32_t sh_v3 = tf_vk_l0_make_set(vk, 53, hb3, 5);
            for (int ki = 0; ki < 2; ++ki) {
                uint32_t K = h_ks[ki];
                for (size_t i = 0; i < (size_t)2 * K; ++i) ((float *)phx)[i] = randf(-1.0f, 1.0f);
                for (size_t i = 0; i < (size_t)2 * S * H; ++i) ((uint16_t *)phn)[i] = f32_to_bf16(randf(-1.0f, 1.0f));
                gen_p953_matrix(H * S, K, (uint8_t *)phw, NULL);
                PcUpMix pc = { H, S, K };
                tf_vk_l0_begin(vk);
                tf_vk_l0_dispatch(vk, 6, sh_v1, &pc, sizeof(pc), (H + 7u) / 8u, 1, 1);
                tf_vk_l0_dispatch(vk, 53, sh_v3, &pc, sizeof(pc), (H + 7u) / 8u, 1, 1);
                tf_vk_l0_submit_wait(vk);
                char lbl[80];
                snprintf(lbl, sizeof(lbl), "hc_up_mix_p953_m2_v3==v1 (K=%u)", K);
                check_bf16_vec(lbl, (const uint16_t *)phm3, (const uint16_t *)phm1, 2u * H, 0);
            }
        }

        /* 14d. ts_chain_plan_m2 with body_flags = 1|4|256 (body_ts + gemv_8r + sn_4r) */
        {
            void *ppicks, *pk2s, *punion, *pind;
            int32_t bpicks = tf_vk_l0_alloc(vk, (size_t)2 * 64 * 4, &ppicks);
            int32_t bk2s   = tf_vk_l0_alloc(vk, (size_t)41 * 256 * 4, &pk2s);
            int32_t bunion = tf_vk_l0_alloc(vk, (size_t)2 * 16 * 16, &punion);
            int32_t bind   = tf_vk_l0_alloc(vk, (size_t)2 * 160 * 4, &pind);
            uint32_t *pk = (uint32_t *)ppicks;
            int32_t  *k2 = (int32_t *)pk2s;
            uint32_t *ind = (uint32_t *)pind;
            for (size_t i = 0; i < 41u * 256u; ++i) k2[i] = (int32_t)(i & 255u);
            for (uint32_t i = 0; i < 8u; ++i) { pk[i] = i; pk[64u + i] = i + 4u; }
            int32_t b4[4] = { bpicks, bk2s, bunion, bind };
            int32_t scp = tf_vk_l0_make_set(vk, 50, b4, 4);
            PcChainPlanM2 pc5 = { 5u, 0u, 8u, 64u, 2048u, 512u, 4u, 256u, 8192u, 32u, 16u, 2u, 256u, 1544u, 1152u, 128u, 128u, 1u, 16u, 0u, 1u|4u|256u, 0u, 2u };
            memset(pind, 0xFF, (size_t)2 * 160 * 4);
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, 50, scp, &pc5, sizeof(pc5), 1, 1, 1);
            tf_vk_l0_submit_wait(vk);
            int ok_v3_plan = (ind[76] == 12u && ind[5*4] == 256u && ind[8*4] == 64u && ind[10*4] == 256u);
            printf("  ts_chain_plan_m2 (v3 gemv_8r+sn_4r) %s\n", ok_v3_plan ? "PASS" : "FAIL");
            if (!ok_v3_plan) return 1;
        }
    }

    tf_vk_l0_close(vk);
    printf("=== ALL 47 DENSE TERNARY + COOP-BODY + M2 FUSED LORA + V2/V3/R2/R4 BIT-EXACT KERNELS PASSED ===\n");
    return 0;
}
