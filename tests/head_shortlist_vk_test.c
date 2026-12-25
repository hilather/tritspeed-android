/* Host Vulkan differential test for the two-stage output head (TF_VK_HEAD_SHORTLIST=N).
 *
 * Proves greedy argmax equals the full head across both 4-bit Q4 and 5-bit P953 + 276 P2731 heads:
 *   1. lm_proxy_ptq1: 1-plane PTQ1 proxy GEMV (M=1 and M=2) vs CPU f64 ref + Y mask (-1e20 BF16).
 *   2. lm_shortlist_hist + lm_shortlist_scan: 2-pass 11-bit radix top-N (M=1, M=2, back-to-back HIST
 *      auto-clear, and massive-tie stress test with 4095 equal rows + 1 planted top-1).
 *   3. End-to-end Q4 two-stage head vs full q4_gemv / q4_gemv_m2 (V=4096, K=2048, N=128, 276 forced
 *      special rows):
 *        - Planted regular top-1 -> greedy == full head, 0-ULP rescored logits, nonfinite == 0.
 *        - Adversarial forced special row (proxy zeroed out) -> still forced in, greedy == full head!
 *   4. End-to-end P953 + 276 P2731 two-stage head vs full p953_gemv/p953_gemv_m2 + p2731_rows
 *      (V=4096, K=2048, N=128, 276 special P2731 rows):
 *        - Planted regular top-1 -> greedy == full head, 0-ULP rescored logits.
 *        - Adversarial special P2731 row (proxy negated) -> p2731_rows still forces it in, greedy == full head!
 *
 * Build & run (on a Vulkan ICD with subgroup size >= 32, e.g. NVIDIA or Adreno 840):
 *   cc -O2 -DSLAB_BYTES='(64ull*1024ull*1024ull)' -Iengine/vulkan_m1 -I<vk_inc> \
 *      tests/head_shortlist_vk_test.c engine/vulkan_m1/vk_layer0.c -lvulkan -lm -lpthread -ldl \
 *      -o /tmp/head_shortlist_vk_test && /tmp/head_shortlist_vk_test
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vk_layer0.h"

static uint32_t rng_state = 0x35C01276u;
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

static void decode_ptq1_block(const uint8_t blk28[28], float out[128]) {
    static const uint8_t pow3[5] = { 1, 3, 9, 27, 81 };
    uint16_t s_f16 = (uint16_t)blk28[26] | ((uint16_t)blk28[27] << 8);
    float s = f16_to_f32(s_f16);
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 5; ++n) {
            uint8_t sh = (uint8_t)(blk28[m] * pow3[n]);
            int t = (int)(((uint32_t)sh * 3u) >> 8) - 1;
            out[n * 16 + m] = (float)t * s;
        }
    }
    for (int m = 0; m < 8; ++m) {
        for (int n = 0; n < 5; ++n) {
            uint8_t sh = (uint8_t)(blk28[16 + m] * pow3[n]);
            int t = (int)(((uint32_t)sh * 3u) >> 8) - 1;
            out[80 + n * 8 + m] = (float)t * s;
        }
    }
    for (int m = 0; m < 2; ++m) {
        for (int n = 0; n < 4; ++n) {
            uint8_t sh = (uint8_t)(blk28[24 + m] * pow3[n]);
            int t = (int)(((uint32_t)sh * 3u) >> 8) - 1;
            out[120 + n * 2 + m] = (float)t * s;
        }
    }
}

static void fwht_rotate_vec(const float *in, const int8_t *signs, uint32_t len, uint32_t B, float *out) {
    float inv_sqrt = 1.0f / sqrtf((float)B);
    for (uint32_t off = 0; off < len; off += B) {
        for (uint32_t i = 0; i < B; ++i) out[off + i] = in[off + i] * (float)signs[i];
        for (uint32_t h = 1; h < B; h <<= 1) {
            for (uint32_t i = 0; i < B; i += (h << 1)) {
                for (uint32_t j = 0; j < h; ++j) {
                    float a = out[off + i + j];
                    float b = out[off + i + j + h];
                    out[off + i + j] = a + b;
                    out[off + i + j + h] = a - b;
                }
            }
        }
        for (uint32_t i = 0; i < B; ++i) out[off + i] *= inv_sqrt;
    }
}

static void quantize_row_ptq1(const float *w_rot, uint32_t K, uint8_t *dst_row) {
    uint32_t nb = K / 128u;
    for (uint32_t blk = 0; blk < nb; ++blk) {
        const float *g = w_rot + blk * 128u;
        float abs_sum = 0.0f;
        for (int i = 0; i < 128; ++i) abs_sum += fabsf(g[i]);
        float thresh = 0.5f * (abs_sum / 128.0f);
        uint8_t trits_u8[128];
        float num = 0.0f;
        int cnt = 0;
        for (int i = 0; i < 128; ++i) {
            int t = (g[i] > thresh) ? 1 : ((g[i] < -thresh) ? -1 : 0);
            trits_u8[i] = (uint8_t)(t + 1);
            num += g[i] * (float)t;
            cnt += (t != 0);
        }
        float sc = num / (float)(cnt > 0 ? cnt : 1);
        encode_ptq_plane128(trits_u8, f32_to_f16(sc), dst_row + blk * 28u);
    }
}

static void quantize_row_q4(const float *w_f32, uint32_t K, uint8_t *w_row, uint16_t *sc_row, uint16_t *bi_row) {
    uint32_t ng = K / 64u;
    for (uint32_t g = 0; g < ng; ++g) {
        const float *src = w_f32 + g * 64u;
        float lo = src[0], hi = src[0];
        for (int i = 1; i < 64; ++i) {
            if (src[i] < lo) lo = src[i];
            if (src[i] > hi) hi = src[i];
        }
        float span = hi - lo;
        uint16_t sc_bf = f32_to_bf16(span > 0.0f ? span / 15.0f : 0.0f);
        uint16_t bi_bf = f32_to_bf16(lo);
        sc_row[g] = sc_bf;
        bi_row[g] = bi_bf;
        float sc_f = bf16_to_f32(sc_bf);
        float bi_f = bf16_to_f32(bi_bf);
        float inv = sc_f > 0.0f ? 1.0f / sc_f : 0.0f;
        for (int i = 0; i < 64; i += 2) {
            int q0 = (int)lrintf((src[i] - bi_f) * inv);
            int q1 = (int)lrintf((src[i + 1] - bi_f) * inv);
            if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
            w_row[g * 32u + (uint32_t)(i >> 1)] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}

static size_t p953_row_bytes(uint32_t K) {
    size_t kb = (size_t)(K / 2u) + (K / 8u) + (K / 128u);
    return (kb + 15u) & ~(size_t)15u;
}
static uint32_t enc5_code(int v) {
    int e = (v == 17) ? 15 : ((v == -17) ? -15 : v);
    return (uint32_t)e & 31u;
}
static void pack_p953_5b_row(const int8_t *vals, const uint16_t *scales_f16, uint32_t K, uint8_t *dst) {
    size_t rb = p953_row_bytes(K);
    memset(dst, 0, rb);
    uint32_t chunks = K / 32u;
    uint32_t *wa = (uint32_t *)dst;
    uint32_t *wb = (uint32_t *)(dst + K / 2u);
    uint16_t *sc = (uint16_t *)(dst + K / 2u + K / 8u);
    for (uint32_t c = 0; c < chunks; ++c) {
        const int8_t *v = vals + c * 32u;
        uint32_t hi10 = enc5_code(v[30]) | (enc5_code(v[31]) << 5);
        for (uint32_t j = 0; j < 5; ++j) {
            uint32_t w = 0;
            for (uint32_t p = 0; p < 6; ++p) w |= enc5_code(v[j * 6u + p]) << (p * 5u);
            w |= ((hi10 >> (j * 2u)) & 3u) << 30;
            if (j < 4) wa[c * 4u + j] = w; else wb[c] = w;
        }
    }
    memcpy(sc, scales_f16, (K / 256u) * 2u);
}

static void quantize_row_p953(const float *w_rot, uint32_t K, uint8_t *dst_row, float *deq_out) {
    uint32_t ng = K / 256u;
    int8_t vals[2048];
    uint16_t scales[8];
    for (uint32_t g = 0; g < ng; ++g) {
        const float *src = w_rot + g * 256u;
        float mx = 0.0f;
        for (int i = 0; i < 256; ++i) {
            float a = fabsf(src[i]);
            if (a > mx) mx = a;
        }
        uint16_t s_f16 = f32_to_f16(mx > 0.0f ? mx / 17.0f : 0.001f);
        scales[g] = s_f16;
        float sf = f16_to_f32(s_f16);
        float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
        for (int i = 0; i < 256; ++i) {
            float q = src[i] * inv;
            /* Greedy 3-plane 9/5/3 decomposition */
            int t0 = (q > 4.5f) ? 1 : ((q < -4.5f) ? -1 : 0);
            float r1 = q - 9.0f * (float)t0;
            int t1 = (r1 > 2.5f) ? 1 : ((r1 < -2.5f) ? -1 : 0);
            float r2 = r1 - 5.0f * (float)t1;
            int t2 = (r2 > 1.5f) ? 1 : ((r2 < -1.5f) ? -1 : 0);
            int lv = 9 * t0 + 5 * t1 + 3 * t2;
            vals[g * 256u + (uint32_t)i] = (int8_t)lv;
            if (deq_out) deq_out[g * 256u + (uint32_t)i] = (float)lv * sf;
        }
    }
    pack_p953_5b_row(vals, scales, K, dst_row);
}

static void quantize_row_p2731(const float *w_rot, uint32_t K, uint8_t *dst_row, float *deq_out) {
    uint32_t nb = K / 128u;
    for (uint32_t blk = 0; blk < nb; ++blk) {
        const float *src = w_rot + blk * 128u;
        float mx = 0.0f;
        for (int i = 0; i < 128; ++i) {
            float a = fabsf(src[i]);
            if (a > mx) mx = a;
        }
        uint16_t s_f16 = f32_to_f16(mx > 0.0f ? mx / 40.0f : 0.001f);
        float sf = f16_to_f32(s_f16);
        float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
        uint8_t t0[128], t1[128], t2[128], t3[128];
        for (int i = 0; i < 128; ++i) {
            int lv = (int)lrintf(src[i] * inv);
            if (lv > 40) lv = 40; else if (lv < -40) lv = -40;
            /* Balanced ternary in base 3 for [-40..40] */
            int x = lv + 40; /* 0..80 */
            int d3 = x % 3; x /= 3;
            int d2 = x % 3; x /= 3;
            int d1 = x % 3; x /= 3;
            int d0 = x % 3;
            t0[i] = (uint8_t)d0;
            t1[i] = (uint8_t)d1;
            t2[i] = (uint8_t)d2;
            t3[i] = (uint8_t)d3;
            if (deq_out) deq_out[blk * 128u + (uint32_t)i] = (float)lv * sf;
        }
        uint8_t *out = dst_row + blk * 112u;
        encode_ptq_plane128(t0, s_f16, out + 0);
        encode_ptq_plane128(t1, 0, out + 28);
        encode_ptq_plane128(t2, 0, out + 56);
        encode_ptq_plane128(t3, 0, out + 84);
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
typedef struct { uint32_t vocab; } PcArgmax;
typedef struct { uint32_t len, n; float inv_sqrt_n; } PcTsRot;
typedef struct { uint32_t n_spec, k, y_stride, n_tok, max_row; } PcP2731;
typedef struct { uint32_t n, k, proxy_stride, y_stride, n_tok, tok_off; } PcLmProxy;
typedef struct { uint32_t k, tok_off; } PcLmQuantX;
typedef struct { uint32_t n, k, sc_u16_off, sl_stride, y_stride, n_tok, tok_off, k_wg; } PcLmProxySign1;
typedef struct { uint32_t vocab, k_target, proxy_stride, sl_stride, pass, tok_off; } PcLmSlHist;

static uint16_t encode_sign1_row_cpu(const float *w, uint32_t K, uint32_t *w_words_out) {
    double abs_sum = 0.0;
    for (uint32_t j = 0; j < K; ++j) abs_sum += fabs((double)w[j]);
    uint16_t sc_f16 = f32_to_f16((float)(abs_sum / (double)K));
    uint32_t chunks = K / 32u;
    for (uint32_t u = 0; u < chunks; ++u) {
        const float *base = w + u * 32u;
        uint32_t word = 0u;
        for (uint32_t c = 0; c < 8u; ++c) {
            for (uint32_t b = 0; b < 4u; ++b) {
                if (base[c * 4u + b] >= 0.0f) word |= (1u << (b * 8u + c));
            }
        }
        w_words_out[u] = word;
    }
    return sc_f16;
}
typedef struct { uint32_t k_target, pass, tok_off, _pad; } PcLmSlScan;
typedef struct { uint32_t n_ids, k, id_stride, y_stride, max_row, tok_off; } PcLmRescore;

static uint32_t float_to_sortable_cpu(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    uint32_t mask = ((u & 0x80000000u) != 0u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

static const uint16_t SHORTLIST_MASK_BF16 = 0xE1ADu;

/* Exact CPU equivalent of argmax_p1 + argmax_p2 (strict smaller-index tie-break, nonfinite, top1-top2 margin).
 * Runs on ALL Vulkan ICDs (including 32-lane NVIDIA hosts where SG64-only argmax_p1/p2 cannot run). */
static uint32_t cpu_argmax_bf16(const uint16_t *y, uint32_t vocab, uint32_t *out_nf, float *out_margin) {
    float bv = -INFINITY, sv = -INFINITY;
    uint32_t bi = 0xFFFFFFFFu;
    uint32_t nf = 0u;
    for (uint32_t i = 0; i < vocab; ++i) {
        uint32_t bits = ((uint32_t)y[i]) << 16u;
        if ((bits & 0x7F800000u) == 0x7F800000u) nf = 1u;
        float v;
        memcpy(&v, &bits, 4);
        if (v > bv || (v == bv && i < bi)) {
            sv = bv;
            bv = v;
            bi = i;
        } else if (v > sv) {
            sv = v;
        }
    }
    if (out_nf) *out_nf = nf;
    if (out_margin) *out_margin = bv - sv;
    return bi;
}

int main(void) {
    TfVkSpv pipes[VK_PIPE_COUNT];
    memset(pipes, 0, sizeof(pipes));

    struct { uint32_t id; const char *path; uint32_t b; uint32_t pc; } specs[] = {
        { VK_PIPE_ARGMAX_P1,         "engine/vulkan_m1/shaders/spv/argmax_p1.spv",         4, 4  },
        { VK_PIPE_ARGMAX_P2,         "engine/vulkan_m1/shaders/spv/argmax_p2.spv",         4, 0  },
        { VK_PIPE_Q4_GEMV,           "engine/vulkan_m1/shaders/spv/q4_gemv.spv",           5, 20 },
        { VK_PIPE_Q4_GEMV_M2,        "engine/vulkan_m1/shaders/spv/q4_gemv_m2.spv",        5, 24 },
        { VK_PIPE_TS_ROT_BF16,       "engine/vulkan_m1/shaders/spv/ts_rot_bf16.spv",       3, 12 },
        { VK_PIPE_P953_GEMV,         "engine/vulkan_m1/shaders/spv/p953_gemv.spv",         4, 20 },
        { VK_PIPE_P953_GEMV_M2,      "engine/vulkan_m1/shaders/spv/p953_gemv_m2.spv",      4, 24 },
        { VK_PIPE_P2731_ROWS,        "engine/vulkan_m1/shaders/spv/p2731_rows.spv",        4, 20 },
        { VK_PIPE_LM_PROXY_PTQ1,     "engine/vulkan_m1/shaders/spv/lm_proxy_ptq1.spv",     4, 24 },
        { VK_PIPE_LM_SHORTLIST_HIST, "engine/vulkan_m1/shaders/spv/lm_shortlist_hist.spv", 4, 24 },
        { VK_PIPE_LM_SHORTLIST_SCAN, "engine/vulkan_m1/shaders/spv/lm_shortlist_scan.spv", 2, 16 },
        { VK_PIPE_LM_RESCORE_Q4,       "engine/vulkan_m1/shaders/spv/lm_rescore_q4.spv",       6, 24 },
        { VK_PIPE_LM_RESCORE_P953,     "engine/vulkan_m1/shaders/spv/lm_rescore_p953.spv",     5, 24 },
        { VK_PIPE_LM_PROXY_QUANT_X,    "engine/vulkan_m1/shaders/spv/lm_proxy_quant_x.spv",    3, 8  },
        { VK_PIPE_LM_PROXY_SIGN1_IDOT, "engine/vulkan_m1/shaders/spv/lm_proxy_sign1_idot.spv", 6, 32 },
        { VK_PIPE_LM_PROXY_SIGN1_F32,  "engine/vulkan_m1/shaders/spv/lm_proxy_sign1_f32.spv",  5, 32 },
    };
    uint32_t *loaded[24] = {0};
    size_t n_specs = sizeof(specs) / sizeof(specs[0]);
    for (size_t i = 0; i < n_specs; ++i) {
        size_t len = 0;
        loaded[i] = load_spv(specs[i].path, &len);
        if (!loaded[i]) return 1;
        pipes[specs[i].id].words = loaded[i];
        pipes[specs[i].id].byte_len = len;
        pipes[specs[i].id].binding_count = specs[i].b;
        pipes[specs[i].id].pc_bytes = specs[i].pc;
    }

    void *vk = tf_vk_l0_open_ephemeral(pipes, VK_PIPE_COUNT);
    if (!vk) { fprintf(stderr, "tf_vk_l0_open_ephemeral failed\n"); return 1; }
    const int has_idot4x8 = tf_vk_l0_has_idot4x8(vk);
    for (size_t i = 0; i < n_specs; ++i) {
        if (specs[i].id == VK_PIPE_LM_PROXY_SIGN1_IDOT && !has_idot4x8) continue;
        if (tf_vk_l0_compile_pipe(vk, specs[i].id) != 0) {
            fprintf(stderr, "compile_pipe failed for %s\n", specs[i].path);
            return 1;
        }
    }

    const uint32_t V = 4096u;
    const uint32_t K = 2048u;
    const uint32_t SL_N = 128u;
    const uint32_t N_SPEC = 276u;
    const uint32_t SPEC_START = V - N_SPEC; /* 3820..4095 */
    const uint32_t M = 2u;
    const uint32_t M_MAX = 3u;
    const int has_sg64 = tf_vk_l0_has_sg64(vk);

    /* Shared GPU buffers */
    void *p_x_bf = NULL, *p_x_rot = NULL, *p_signs128 = NULL, *p_signs2048 = NULL;
    void *p_y_full = NULL, *p_y_sl = NULL, *p_prox = NULL;
    void *p_hist = NULL, *p_meta = NULL, *p_sl_ids = NULL, *p_forced_ids = NULL;
    void *p_am_pv = NULL, *p_am_pi = NULL, *p_am_pnf = NULL, *p_am_out_full = NULL, *p_am_out_sl = NULL;

    int32_t b_x_bf        = tf_vk_l0_alloc(vk, M_MAX * K * 2u, &p_x_bf);
    int32_t b_x_rot       = tf_vk_l0_alloc(vk, M_MAX * K * 4u, &p_x_rot);
    int32_t b_signs128    = tf_vk_l0_alloc(vk, 128u, &p_signs128);
    int32_t b_signs2048   = tf_vk_l0_alloc(vk, 2048u, &p_signs2048);
    int32_t b_y_full      = tf_vk_l0_alloc(vk, M_MAX * V * 2u, &p_y_full);
    int32_t b_y_sl        = tf_vk_l0_alloc(vk, M_MAX * V * 2u, &p_y_sl);
    int32_t b_prox        = tf_vk_l0_alloc(vk, M_MAX * V * 4u, &p_prox);
    int32_t b_hist        = tf_vk_l0_alloc(vk, M_MAX * 2048u * 4u, &p_hist);
    int32_t b_meta        = tf_vk_l0_alloc(vk, M_MAX * 8u * 4u, &p_meta);
    int32_t b_sl_ids      = tf_vk_l0_alloc(vk, M_MAX * SL_N * 4u, &p_sl_ids);
    int32_t b_forced_ids  = tf_vk_l0_alloc(vk, N_SPEC * 4u, &p_forced_ids);
    int32_t b_am_pv       = tf_vk_l0_alloc(vk, M * 256u * 4u, &p_am_pv);
    int32_t b_am_pi       = tf_vk_l0_alloc(vk, M * 256u * 4u, &p_am_pi);
    int32_t b_am_pnf      = tf_vk_l0_alloc(vk, M * 256u * 4u, &p_am_pnf);
    int32_t b_am_out_full = tf_vk_l0_alloc(vk, 512u, &p_am_out_full);
    int32_t b_am_out_sl   = tf_vk_l0_alloc(vk, 512u, &p_am_out_sl);

    memset(p_hist, 0, M_MAX * 2048u * 4u);
    memset(p_meta, 0, M_MAX * 8u * 4u);
    int8_t *s128 = (int8_t *)p_signs128;
    int8_t *s2048 = (int8_t *)p_signs2048;
    for (uint32_t i = 0; i < 128u; ++i) s128[i] = 1;
    for (uint32_t i = 0; i < 2048u; ++i) s2048[i] = (xorshift32() & 1u) ? 1 : -1;
    uint32_t *forced_ids = (uint32_t *)p_forced_ids;
    for (uint32_t s = 0; s < N_SPEC; ++s) forced_ids[s] = SPEC_START + s;

    /* Hidden states x[0..2] (BF16 quantized so CPU and GPU see identical inputs) */
    float x_f32[3][2048];
    uint16_t *x_bf = (uint16_t *)p_x_bf;
    for (uint32_t t = 0; t < M_MAX; ++t) {
        float norm2 = 0.0f;
        for (uint32_t j = 0; j < K; ++j) {
            float v = randf(-1.0f, 1.0f);
            x_bf[t * K + j] = f32_to_bf16(v);
            x_f32[t][j] = bf16_to_f32(x_bf[t * K + j]);
            norm2 += x_f32[t][j] * x_f32[t][j];
        }
        float inv_n = 1.0f / sqrtf(norm2);
        for (uint32_t j = 0; j < K; ++j) {
            x_bf[t * K + j] = f32_to_bf16(x_f32[t][j] * inv_n);
            x_f32[t][j] = bf16_to_f32(x_bf[t * K + j]);
        }
    }

    /* Argmax descriptor sets for both full and shortlist (tok 0 and tok 1) */
    int32_t s_am1_full_t0 = tf_vk_l0_make_set(vk, VK_PIPE_ARGMAX_P1, (int32_t[]){ b_y_full, b_am_pv, b_am_pi, b_am_pnf }, 4);
    int32_t s_am2_full_t0 = tf_vk_l0_make_set(vk, VK_PIPE_ARGMAX_P2, (int32_t[]){ b_am_pv, b_am_pi, b_am_pnf, b_am_out_full }, 4);
    uint64_t o_a1[4] = { V * 2u, 256u * 4u, 256u * 4u, 256u * 4u };
    uint64_t r_a1[4] = { V * 2u, 256u * 4u, 256u * 4u, 256u * 4u };
    uint64_t o_a2[4] = { 256u * 4u, 256u * 4u, 256u * 4u, 256u };
    uint64_t r_a2[4] = { 256u * 4u, 256u * 4u, 256u * 4u, 256u };
    int32_t s_am1_full_t1 = tf_vk_l0_make_set_ranged(vk, VK_PIPE_ARGMAX_P1, (int32_t[]){ b_y_full, b_am_pv, b_am_pi, b_am_pnf }, o_a1, r_a1, 4);
    int32_t s_am2_full_t1 = tf_vk_l0_make_set_ranged(vk, VK_PIPE_ARGMAX_P2, (int32_t[]){ b_am_pv, b_am_pi, b_am_pnf, b_am_out_full }, o_a2, r_a2, 4);

    int32_t s_am1_sl_t0 = tf_vk_l0_make_set(vk, VK_PIPE_ARGMAX_P1, (int32_t[]){ b_y_sl, b_am_pv, b_am_pi, b_am_pnf }, 4);
    int32_t s_am2_sl_t0 = tf_vk_l0_make_set(vk, VK_PIPE_ARGMAX_P2, (int32_t[]){ b_am_pv, b_am_pi, b_am_pnf, b_am_out_sl }, 4);
    int32_t s_am1_sl_t1 = tf_vk_l0_make_set_ranged(vk, VK_PIPE_ARGMAX_P1, (int32_t[]){ b_y_sl, b_am_pv, b_am_pi, b_am_pnf }, o_a1, r_a1, 4);
    int32_t s_am2_sl_t1 = tf_vk_l0_make_set_ranged(vk, VK_PIPE_ARGMAX_P2, (int32_t[]){ b_am_pv, b_am_pi, b_am_pnf, b_am_out_sl }, o_a2, r_a2, 4);

    int32_t s_hist = tf_vk_l0_make_set(vk, VK_PIPE_LM_SHORTLIST_HIST, (int32_t[]){ b_prox, b_hist, b_meta, b_sl_ids }, 4);
    int32_t s_scan = tf_vk_l0_make_set(vk, VK_PIPE_LM_SHORTLIST_SCAN, (int32_t[]){ b_hist, b_meta }, 2);

    /* ============================================================================
     * TEST 1 & 2: Massive-tie Top-N stress test (4095 identical 0.0 rows + 1 planted winner)
     * ============================================================================ */
    {
        float *prox = (float *)p_prox;
        for (uint32_t t = 0; t < M; ++t) {
            for (uint32_t i = 0; i < V; ++i) prox[t * V + i] = 0.0f;
        }
        const uint32_t tie_win0 = 3173u, tie_win1 = 109u;
        prox[0 * V + tie_win0] = 9.5f;
        prox[1 * V + tie_win1] = 7.25f;

        tf_vk_l0_begin(vk);
        PcLmSlHist ph0 = { V, SL_N, V, SL_N, 0u, 0u };
        PcLmSlScan ps0 = { SL_N, 0u, 0u, 0u };
        PcLmSlHist ph1 = { V, SL_N, V, SL_N, 1u, 0u };
        PcLmSlScan ps1 = { SL_N, 1u, 0u, 0u };
        PcLmSlHist ph2 = { V, SL_N, V, SL_N, 2u, 0u };
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_HIST, s_hist, &ph0, sizeof(ph0), 64, M, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_SCAN, s_scan, &ps0, sizeof(ps0), 1, M, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_HIST, s_hist, &ph1, sizeof(ph1), 64, M, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_SCAN, s_scan, &ps1, sizeof(ps1), 1, M, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_HIST, s_hist, &ph2, sizeof(ph2), 64, M, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "Test 2 submit failed\n"); return 1; }

        const uint32_t *sl = (const uint32_t *)p_sl_ids;
        const uint32_t *meta = (const uint32_t *)p_meta;
        const uint32_t *hist = (const uint32_t *)p_hist;
        for (uint32_t i = 0; i < M * 2048u; ++i) {
            if (hist[i] != 0u) { fprintf(stderr, "FAIL: HIST not auto-cleared at %u (%u)\n", i, hist[i]); return 1; }
        }
        uint32_t wins[2] = { tie_win0, tie_win1 };
        for (uint32_t t = 0; t < M; ++t) {
            if (meta[t * 8u + 5u] != SL_N) {
                fprintf(stderr, "FAIL: tie tok %u out_count=%u want %u\n", t, meta[t * 8u + 5u], SL_N);
                return 1;
            }
            int found = 0;
            uint8_t seen[4096];
            memset(seen, 0, sizeof(seen));
            for (uint32_t i = 0; i < SL_N; ++i) {
                uint32_t rid = sl[t * SL_N + i];
                if (rid >= V || seen[rid]) {
                    fprintf(stderr, "FAIL: tie tok %u invalid/dup rid=%u\n", t, rid);
                    return 1;
                }
                seen[rid] = 1;
                if (rid == wins[t]) found = 1;
            }
            if (!found) { fprintf(stderr, "FAIL: tie tok %u missed planted winner %u\n", t, wins[t]); return 1; }
        }
        printf("PASS Test 1 (radix top-N massive-tie + HIST auto-clear, M=2)\n");
    }

    /* ============================================================================
     * TEST 3: End-to-end 4-bit Q4 two-stage head (planted regular top-1 + adversarial forced special row)
     * ============================================================================ */
    {
        void *p_w_q4 = NULL, *p_sc_q4 = NULL, *p_bi_q4 = NULL, *p_w_proxy = NULL;
        int32_t b_w_q4    = tf_vk_l0_alloc(vk, (size_t)V * (K / 2u), &p_w_q4);
        int32_t b_sc_q4   = tf_vk_l0_alloc(vk, (size_t)V * (K / 64u) * 2u, &p_sc_q4);
        int32_t b_bi_q4   = tf_vk_l0_alloc(vk, (size_t)V * (K / 64u) * 2u, &p_bi_q4);
        int32_t b_w_proxy = tf_vk_l0_alloc(vk, (size_t)V * (K / 128u) * 28u, &p_w_proxy);

        float *w_row = (float *)malloc(K * sizeof(float));
        float *w_rot = (float *)malloc(K * sizeof(float));
        const uint32_t plant_reg0 = 1729u, plant_reg1 = 513u, plant_reg2 = 2897u;

        for (uint32_t r = 0; r < V; ++r) {
            for (uint32_t j = 0; j < K; ++j) w_row[j] = randf(-0.08f, 0.08f);
            if (r == plant_reg0) {
                for (uint32_t j = 0; j < K; ++j) w_row[j] = 0.6f * x_f32[0][j];
            } else if (r == plant_reg1) {
                for (uint32_t j = 0; j < K; ++j) w_row[j] = 0.6f * x_f32[1][j];
            } else if (r == plant_reg2) {
                for (uint32_t j = 0; j < K; ++j) w_row[j] = 0.6f * x_f32[2][j];
            }
            quantize_row_q4(w_row, K, (uint8_t *)p_w_q4 + (size_t)r * (K / 2u),
                            (uint16_t *)p_sc_q4 + (size_t)r * (K / 64u),
                            (uint16_t *)p_bi_q4 + (size_t)r * (K / 64u));
            fwht_rotate_vec(w_row, s128, K, 128u, w_rot);
            quantize_row_ptq1(w_rot, K, (uint8_t *)p_w_proxy + (size_t)r * (K / 128u) * 28u);
        }

        int32_t s_rot128   = tf_vk_l0_make_set(vk, VK_PIPE_TS_ROT_BF16, (int32_t[]){ b_x_bf, b_signs128, b_x_rot }, 3);
        int32_t s_q4_m1    = tf_vk_l0_make_set(vk, VK_PIPE_Q4_GEMV, (int32_t[]){ b_x_bf, b_w_q4, b_sc_q4, b_bi_q4, b_y_full }, 5);
        int32_t s_q4_m2    = tf_vk_l0_make_set(vk, VK_PIPE_Q4_GEMV_M2, (int32_t[]){ b_x_bf, b_w_q4, b_sc_q4, b_bi_q4, b_y_full }, 5);
        int32_t s_proxy    = tf_vk_l0_make_set(vk, VK_PIPE_LM_PROXY_PTQ1, (int32_t[]){ b_x_rot, b_w_proxy, b_prox, b_y_sl }, 4);
        int32_t s_rs_q4    = tf_vk_l0_make_set(vk, VK_PIPE_LM_RESCORE_Q4, (int32_t[]){ b_x_bf, b_w_q4, b_sc_q4, b_bi_q4, b_sl_ids, b_y_sl }, 6);
        int32_t s_rs_q4_fr = tf_vk_l0_make_set(vk, VK_PIPE_LM_RESCORE_Q4, (int32_t[]){ b_x_bf, b_w_q4, b_sc_q4, b_bi_q4, b_forced_ids, b_y_sl }, 6);

        for (uint32_t n_tok = 1; n_tok <= 2; ++n_tok) {
            tf_vk_l0_begin(vk);
            /* Full Q4 head */
            if (n_tok == 1) {
                PcQ8 pcq = { V, K, 0u, 0u, 4u };
                tf_vk_l0_dispatch(vk, VK_PIPE_Q4_GEMV, s_q4_m1, &pcq, sizeof(pcq), (V + 7u) / 8u, 1, 1);
            } else {
                PcQ8M2 pcq2 = { V, K, 0u, 0u, 4u, V };
                tf_vk_l0_dispatch(vk, VK_PIPE_Q4_GEMV_M2, s_q4_m2, &pcq2, sizeof(pcq2), (V + 7u) / 8u, 1, 1);
            }
            PcArgmax pca = { V };
            if (has_sg64) {
                tf_vk_l0_dispatch(vk, VK_PIPE_ARGMAX_P1, s_am1_full_t0, &pca, sizeof(pca), 256, 1, 1);
                tf_vk_l0_dispatch(vk, VK_PIPE_ARGMAX_P2, s_am2_full_t0, &pca, 0, 1, 1, 1);
                if (n_tok == 2) {
                    tf_vk_l0_dispatch(vk, VK_PIPE_ARGMAX_P1, s_am1_full_t1, &pca, sizeof(pca), 256, 1, 1);
                    tf_vk_l0_dispatch(vk, VK_PIPE_ARGMAX_P2, s_am2_full_t1, &pca, 0, 1, 1, 1);
                }
            }
            /* Two-stage Q4 shortlist head */
            PcTsRot pr = { K, 128u, 1.0f / sqrtf(128.0f) };
            tf_vk_l0_dispatch(vk, VK_PIPE_TS_ROT_BF16, s_rot128, &pr, sizeof(pr), K / 128u, n_tok, 1);
            PcLmProxy pp = { V, K, V, V, n_tok, 0u };
            tf_vk_l0_dispatch(vk, VK_PIPE_LM_PROXY_PTQ1, s_proxy, &pp, sizeof(pp), (V + 7u) / 8u, 1, 1);
            PcLmSlHist ph0 = { V, SL_N, V, SL_N, 0u, 0u };
            PcLmSlScan ps0 = { SL_N, 0u, 0u, 0u };
            PcLmSlHist ph1 = { V, SL_N, V, SL_N, 1u, 0u };
            PcLmSlScan ps1 = { SL_N, 1u, 0u, 0u };
            PcLmSlHist ph2 = { V, SL_N, V, SL_N, 2u, 0u };
            tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_HIST, s_hist, &ph0, sizeof(ph0), 64, n_tok, 1);
            tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_SCAN, s_scan, &ps0, sizeof(ps0), 1, n_tok, 1);
            tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_HIST, s_hist, &ph1, sizeof(ph1), 64, n_tok, 1);
            tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_SCAN, s_scan, &ps1, sizeof(ps1), 1, n_tok, 1);
            tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_HIST, s_hist, &ph2, sizeof(ph2), 64, n_tok, 1);
            PcLmRescore prs = { SL_N, K, SL_N, V, V, 0u };
            tf_vk_l0_dispatch(vk, VK_PIPE_LM_RESCORE_Q4, s_rs_q4, &prs, sizeof(prs), (SL_N + 7u) / 8u, n_tok, 1);
            if (n_tok == 2) {
                PcLmRescore pfr = { N_SPEC, K, 0u, V, V, (2u << 16u) };
                tf_vk_l0_dispatch(vk, VK_PIPE_LM_RESCORE_Q4, s_rs_q4_fr, &pfr, sizeof(pfr), (N_SPEC + 7u) / 8u, 1u, 1);
            } else {
                PcLmRescore pfr = { N_SPEC, K, 0u, V, V, 0u };
                tf_vk_l0_dispatch(vk, VK_PIPE_LM_RESCORE_Q4, s_rs_q4_fr, &pfr, sizeof(pfr), (N_SPEC + 7u) / 8u, n_tok, 1);
            }
            if (has_sg64) {
                tf_vk_l0_dispatch(vk, VK_PIPE_ARGMAX_P1, s_am1_sl_t0, &pca, sizeof(pca), 256, 1, 1);
                tf_vk_l0_dispatch(vk, VK_PIPE_ARGMAX_P2, s_am2_sl_t0, &pca, 0, 1, 1, 1);
                if (n_tok == 2) {
                    tf_vk_l0_dispatch(vk, VK_PIPE_ARGMAX_P1, s_am1_sl_t1, &pca, sizeof(pca), 256, 1, 1);
                    tf_vk_l0_dispatch(vk, VK_PIPE_ARGMAX_P2, s_am2_sl_t1, &pca, 0, 1, 1, 1);
                }
            }
            if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "Test 3 submit failed\n"); return 1; }

            /* Verify proxy GEMV accuracy against exact CPU f64 ref */
            const float *prox_gpu = (const float *)p_prox;
            const float *xrot_gpu = (const float *)p_x_rot;
            double max_proxy_err = 0.0;
            for (uint32_t t = 0; t < n_tok; ++t) {
                for (uint32_t r = 0; r < 64u; ++r) {
                    const uint8_t *rb = (const uint8_t *)p_w_proxy + (size_t)r * (K / 128u) * 28u;
                    double acc = 0.0;
                    float blk_w[128];
                    for (uint32_t b = 0; b < K / 128u; ++b) {
                        decode_ptq1_block(rb + b * 28u, blk_w);
                        for (int i = 0; i < 128; ++i) acc += (double)blk_w[i] * (double)xrot_gpu[t * K + b * 128u + (uint32_t)i];
                    }
                    double err = fabs((double)prox_gpu[t * V + r] - acc);
                    if (err > max_proxy_err) max_proxy_err = err;
                }
            }
            if (max_proxy_err > 1e-3) {
                fprintf(stderr, "FAIL: lm_proxy_ptq1 M=%u max_err=%.3e\n", n_tok, max_proxy_err);
                return 1;
            }

            /* Verify greedy top-1 == full head == planted row AND 0-ULP rescored logits AND radix threshold */
            const uint32_t *am_full = (const uint32_t *)p_am_out_full;
            const uint32_t *am_sl   = (const uint32_t *)p_am_out_sl;
            const uint16_t *yf      = (const uint16_t *)p_y_full;
            const uint16_t *ys      = (const uint16_t *)p_y_sl;
            const uint32_t *sl      = (const uint32_t *)p_sl_ids;
            const uint32_t *meta_u  = (const uint32_t *)p_meta;
            uint32_t planted[2] = { plant_reg0, plant_reg1 };
            for (uint32_t t = 0; t < n_tok; ++t) {
                uint32_t thresh22 = meta_u[t * 8u + 3u];
                uint8_t in_sl[4096];
                uint8_t is_rescored[4096];
                memset(in_sl, 0, sizeof(in_sl));
                memset(is_rescored, 0, sizeof(is_rescored));
                for (uint32_t i = 0; i < SL_N; ++i) {
                    in_sl[sl[t * SL_N + i]] = 1;
                    is_rescored[sl[t * SL_N + i]] = 1;
                }
                for (uint32_t s = 0; s < N_SPEC; ++s) is_rescored[forced_ids[s]] = 1;
                for (uint32_t r = 0; r < V; ++r) {
                    uint32_t k22 = float_to_sortable_cpu(prox_gpu[t * V + r]) >> 10u;
                    if (k22 > thresh22 && !in_sl[r]) {
                        fprintf(stderr, "FAIL: Q4 M=%u tok=%u row=%u k22=%u > thresh22=%u missing from shortlist\n",
                                n_tok, t, r, k22, thresh22);
                        return 1;
                    }
                    if (!is_rescored[r] && ys[t * V + r] != SHORTLIST_MASK_BF16) {
                        fprintf(stderr, "FAIL: Q4 M=%u tok=%u unshortlisted row=%u got 0x%04x want 0x%04x\n",
                                n_tok, t, r, ys[t * V + r], SHORTLIST_MASK_BF16);
                        return 1;
                    }
                }
                uint32_t f_nf = 0, s_nf = 0;
                float f_mgn = 0.0f, s_mgn = 0.0f;
                uint32_t f_id = cpu_argmax_bf16(yf + t * V, V, &f_nf, &f_mgn);
                uint32_t s_id = cpu_argmax_bf16(ys + t * V, V, &s_nf, &s_mgn);
                if (f_nf != 0 || s_nf != 0 || !isfinite(f_mgn) || !isfinite(s_mgn) || f_id != planted[t] || s_id != f_id) {
                    fprintf(stderr, "FAIL: Q4 M=%u tok=%u full=%u(nf=%u) sl=%u(nf=%u) want=%u\n",
                            n_tok, t, f_id, f_nf, s_id, s_nf, planted[t]);
                    return 1;
                }
                if (has_sg64) {
                    uint32_t gf_id = am_full[t * 64u + 0u], gf_nf = am_full[t * 64u + 1u];
                    uint32_t gs_id = am_sl[t * 64u + 0u],   gs_nf = am_sl[t * 64u + 1u];
                    if (gf_nf != 0 || gs_nf != 0 || gf_id != f_id || gs_id != s_id) {
                        fprintf(stderr, "FAIL: Q4 GPU argmax M=%u tok=%u full=%u(nf=%u) sl=%u(nf=%u) cpu=%u\n",
                                n_tok, t, gf_id, gf_nf, gs_id, gs_nf, f_id);
                        return 1;
                    }
                }
                for (uint32_t i = 0; i < SL_N; ++i) {
                    uint32_t rid = sl[t * SL_N + i];
                    if (ys[t * V + rid] != yf[t * V + rid]) {
                        fprintf(stderr, "FAIL: Q4 M=%u tok=%u row=%u sl=0x%04x != full=0x%04x\n",
                                n_tok, t, rid, ys[t * V + rid], yf[t * V + rid]);
                        return 1;
                    }
                }
                for (uint32_t s = 0; s < N_SPEC; ++s) {
                    uint32_t rid = forced_ids[s];
                    if (ys[t * V + rid] != yf[t * V + rid]) {
                        fprintf(stderr, "FAIL: Q4 forced M=%u tok=%u row=%u sl=0x%04x != full=0x%04x\n",
                                n_tok, t, rid, ys[t * V + rid], yf[t * V + rid]);
                        return 1;
                    }
                }
            }
            printf("PASS Test 3a (Q4 two-stage head M=%u: proxy max_err=%.2e, greedy==full==planted, 0-ULP rescore, mask exact)\n",
                   n_tok, max_proxy_err);
        }

        /* Test 3b: Adversarial forced special row (row 3999 wins in Q4 even with proxy row zeroed out!) */
        const uint32_t adv_spec = SPEC_START + 179u; /* 3999 */
        for (uint32_t j = 0; j < K; ++j) w_row[j] = 1.2f * x_f32[0][j];
        quantize_row_q4(w_row, K, (uint8_t *)p_w_q4 + (size_t)adv_spec * (K / 2u),
                        (uint16_t *)p_sc_q4 + (size_t)adv_spec * (K / 64u),
                        (uint16_t *)p_bi_q4 + (size_t)adv_spec * (K / 64u));
        memset((uint8_t *)p_w_proxy + (size_t)adv_spec * (K / 128u) * 28u, 0, (K / 128u) * 28u);

        tf_vk_l0_begin(vk);
        PcQ8 pcq = { V, K, 0u, 0u, 4u };
        tf_vk_l0_dispatch(vk, VK_PIPE_Q4_GEMV, s_q4_m1, &pcq, sizeof(pcq), (V + 7u) / 8u, 1, 1);
        PcArgmax pca = { V };
        if (has_sg64) {
            tf_vk_l0_dispatch(vk, VK_PIPE_ARGMAX_P1, s_am1_full_t0, &pca, sizeof(pca), 256, 1, 1);
            tf_vk_l0_dispatch(vk, VK_PIPE_ARGMAX_P2, s_am2_full_t0, &pca, 0, 1, 1, 1);
        }
        PcTsRot pr = { K, 128u, 1.0f / sqrtf(128.0f) };
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_ROT_BF16, s_rot128, &pr, sizeof(pr), K / 128u, 1, 1);
        PcLmProxy pp = { V, K, V, V, 1u, 0u };
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_PROXY_PTQ1, s_proxy, &pp, sizeof(pp), (V + 7u) / 8u, 1, 1);
        PcLmSlHist ph0 = { V, SL_N, V, SL_N, 0u, 0u };
        PcLmSlScan ps0 = { SL_N, 0u, 0u, 0u };
        PcLmSlHist ph1 = { V, SL_N, V, SL_N, 1u, 0u };
        PcLmSlScan ps1 = { SL_N, 1u, 0u, 0u };
        PcLmSlHist ph2 = { V, SL_N, V, SL_N, 2u, 0u };
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_HIST, s_hist, &ph0, sizeof(ph0), 64, 1, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_SCAN, s_scan, &ps0, sizeof(ps0), 1, 1, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_HIST, s_hist, &ph1, sizeof(ph1), 64, 1, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_SCAN, s_scan, &ps1, sizeof(ps1), 1, 1, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_HIST, s_hist, &ph2, sizeof(ph2), 64, 1, 1);
        PcLmRescore prs = { SL_N, K, SL_N, V, V, 0u };
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_RESCORE_Q4, s_rs_q4, &prs, sizeof(prs), (SL_N + 7u) / 8u, 1, 1);
        PcLmRescore pfr = { N_SPEC, K, 0u, V, V, 0u };
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_RESCORE_Q4, s_rs_q4_fr, &pfr, sizeof(pfr), (N_SPEC + 7u) / 8u, 1, 1);
        if (has_sg64) {
            tf_vk_l0_dispatch(vk, VK_PIPE_ARGMAX_P1, s_am1_sl_t0, &pca, sizeof(pca), 256, 1, 1);
            tf_vk_l0_dispatch(vk, VK_PIPE_ARGMAX_P2, s_am2_sl_t0, &pca, 0, 1, 1, 1);
        }
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "Test 3b submit failed\n"); return 1; }

        uint32_t f_nf = 0, s_nf = 0;
        uint32_t f_id = cpu_argmax_bf16((const uint16_t *)p_y_full, V, &f_nf, NULL);
        uint32_t s_id = cpu_argmax_bf16((const uint16_t *)p_y_sl, V, &s_nf, NULL);
        if (f_nf != 0 || s_nf != 0 || f_id != adv_spec || s_id != adv_spec) {
            fprintf(stderr, "FAIL: Q4 forced special adv row=%u full=%u sl=%u\n", adv_spec, f_id, s_id);
            return 1;
        }
        if (has_sg64 && (((const uint32_t *)p_am_out_full)[0] != adv_spec || ((const uint32_t *)p_am_out_sl)[0] != adv_spec)) {
            fprintf(stderr, "FAIL: Q4 GPU argmax forced special adv row=%u\n", adv_spec);
            return 1;
        }
        printf("PASS Test 3b (Q4 adversarial forced special row=%u survives zeroed proxy, greedy==full)\n", adv_spec);

        /* Test 3c: M=3 remainder batch (tok_off=0 n_tok=2, then tok_off=2 n_tok=1) + max_row clipping (MTP draft_v) */
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_ROT_BF16, s_rot128, &pr, sizeof(pr), K / 128u, 3u, 1);
        PcLmProxy pp0 = { SPEC_START, K, V, SPEC_START, 2u, 0u };
        PcLmProxy pp1 = { SPEC_START, K, V, SPEC_START, 1u, 2u };
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_PROXY_PTQ1, s_proxy, &pp0, sizeof(pp0), (SPEC_START + 7u) / 8u, 1, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_PROXY_PTQ1, s_proxy, &pp1, sizeof(pp1), (SPEC_START + 7u) / 8u, 1, 1);
        PcLmSlHist ph3_0 = { SPEC_START, SL_N, V, SL_N, 0u, 0u };
        PcLmSlScan ps3_0 = { SL_N, 0u, 0u, 0u };
        PcLmSlHist ph3_1 = { SPEC_START, SL_N, V, SL_N, 1u, 0u };
        PcLmSlScan ps3_1 = { SL_N, 1u, 0u, 0u };
        PcLmSlHist ph3_2 = { SPEC_START, SL_N, V, SL_N, 2u, 0u };
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_HIST, s_hist, &ph3_0, sizeof(ph3_0), 64, 3u, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_SCAN, s_scan, &ps3_0, sizeof(ps3_0), 1, 3u, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_HIST, s_hist, &ph3_1, sizeof(ph3_1), 64, 3u, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_SCAN, s_scan, &ps3_1, sizeof(ps3_1), 1, 3u, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_HIST, s_hist, &ph3_2, sizeof(ph3_2), 64, 3u, 1);
        PcLmRescore prs3 = { SL_N, K, SL_N, SPEC_START, SPEC_START, 0u };
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_RESCORE_Q4, s_rs_q4, &prs3, sizeof(prs3), (SL_N + 7u) / 8u, 3u, 1);
        PcLmRescore pfr3 = { N_SPEC, K, 0u, SPEC_START, SPEC_START, 0u };
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_RESCORE_Q4, s_rs_q4_fr, &pfr3, sizeof(pfr3), (N_SPEC + 7u) / 8u, 3u, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "Test 3c submit failed\n"); return 1; }
        const uint16_t *ys3 = (const uint16_t *)p_y_sl;
        uint32_t want3[3] = { plant_reg0, plant_reg1, plant_reg2 };
        for (uint32_t t = 0; t < 3u; ++t) {
            uint32_t nf3 = 0;
            uint32_t id3 = cpu_argmax_bf16(ys3 + t * SPEC_START, SPEC_START, &nf3, NULL);
            if (nf3 != 0 || id3 != want3[t]) {
                fprintf(stderr, "FAIL: Q4 M=3 clipped tok=%u got=%u(nf=%u) want=%u\n", t, id3, nf3, want3[t]);
                return 1;
            }
        }
        printf("PASS Test 3c (Q4 M=3 odd-batch tok_off=2 + max_row=%u clipping: all 3 planted winners exact)\n", SPEC_START);
        free(w_row);
        free(w_rot);
    }

    /* ============================================================================
     * TEST 4: End-to-end P953 + 276 P2731 two-stage head (planted regular + adversarial P2731 special)
     * ============================================================================ */
    {
        size_t rb953 = p953_row_bytes(K);
        void *p_w_p953 = NULL, *p_w_p2731 = NULL, *p_w_proxy2 = NULL;
        int32_t b_w_p953   = tf_vk_l0_alloc(vk, (size_t)V * rb953, &p_w_p953);
        int32_t b_w_p2731  = tf_vk_l0_alloc(vk, (size_t)N_SPEC * (K / 128u) * 112u, &p_w_p2731);
        int32_t b_w_proxy2 = tf_vk_l0_alloc(vk, (size_t)V * (K / 128u) * 28u, &p_w_proxy2);

        float x_rot_cpu[2][2048];
        for (uint32_t t = 0; t < M; ++t) fwht_rotate_vec(x_f32[t], s2048, K, 2048u, x_rot_cpu[t]);

        float *w_rot = (float *)malloc(K * sizeof(float));
        float *w_deq = (float *)malloc(K * sizeof(float));
        const uint32_t plant_p0 = 2027u, plant_p1 = 881u;

        for (uint32_t r = 0; r < V; ++r) {
            for (uint32_t j = 0; j < K; ++j) w_rot[j] = randf(-0.08f, 0.08f);
            if (r == plant_p0) {
                for (uint32_t j = 0; j < K; ++j) w_rot[j] = 0.65f * x_rot_cpu[0][j];
            } else if (r == plant_p1) {
                for (uint32_t j = 0; j < K; ++j) w_rot[j] = 0.65f * x_rot_cpu[1][j];
            }
            if (r < SPEC_START) {
                quantize_row_p953(w_rot, K, (uint8_t *)p_w_p953 + (size_t)r * rb953, w_deq);
                quantize_row_ptq1(w_deq, K, (uint8_t *)p_w_proxy2 + (size_t)r * (K / 128u) * 28u);
            } else {
                uint32_t si = r - SPEC_START;
                memset((uint8_t *)p_w_p953 + (size_t)r * rb953, 0, rb953);
                quantize_row_p2731(w_rot, K, (uint8_t *)p_w_p2731 + (size_t)si * (K / 128u) * 112u, w_deq);
                quantize_row_ptq1(w_deq, K, (uint8_t *)p_w_proxy2 + (size_t)r * (K / 128u) * 28u);
            }
        }

        int32_t s_rot2048    = tf_vk_l0_make_set(vk, VK_PIPE_TS_ROT_BF16, (int32_t[]){ b_x_bf, b_signs2048, b_x_rot }, 3);
        int32_t s_p953_m1    = tf_vk_l0_make_set(vk, VK_PIPE_P953_GEMV, (int32_t[]){ b_x_rot, b_w_p953, b_w_p953, b_y_full }, 4);
        int32_t s_p953_m2    = tf_vk_l0_make_set(vk, VK_PIPE_P953_GEMV_M2, (int32_t[]){ b_x_rot, b_w_p953, b_w_p953, b_y_full }, 4);
        int32_t s_sp_full    = tf_vk_l0_make_set(vk, VK_PIPE_P2731_ROWS, (int32_t[]){ b_x_rot, b_w_p2731, b_forced_ids, b_y_full }, 4);
        int32_t s_sp_sl      = tf_vk_l0_make_set(vk, VK_PIPE_P2731_ROWS, (int32_t[]){ b_x_rot, b_w_p2731, b_forced_ids, b_y_sl }, 4);
        int32_t s_proxy2     = tf_vk_l0_make_set(vk, VK_PIPE_LM_PROXY_PTQ1, (int32_t[]){ b_x_rot, b_w_proxy2, b_prox, b_y_sl }, 4);
        int32_t s_rs_p953    = tf_vk_l0_make_set(vk, VK_PIPE_LM_RESCORE_P953, (int32_t[]){ b_x_rot, b_w_p953, b_w_p953, b_sl_ids, b_y_sl }, 5);

        for (uint32_t n_tok = 1; n_tok <= 2; ++n_tok) {
            tf_vk_l0_begin(vk);
            PcTsRot pr = { K, 2048u, 1.0f / sqrtf(2048.0f) };
            tf_vk_l0_dispatch(vk, VK_PIPE_TS_ROT_BF16, s_rot2048, &pr, sizeof(pr), K / 2048u, n_tok, 1);
            /* Full P953 + P2731 head */
            if (n_tok == 1) {
                PcQ8 pcq = { V, K, 0u, 0u, 4u };
                tf_vk_l0_dispatch(vk, VK_PIPE_P953_GEMV, s_p953_m1, &pcq, sizeof(pcq), (V + 3u) / 4u, 1, 1);
            } else {
                PcQ8M2 pcq2 = { V, K, 0u, 0u, 4u, V };
                tf_vk_l0_dispatch(vk, VK_PIPE_P953_GEMV_M2, s_p953_m2, &pcq2, sizeof(pcq2), (V + 3u) / 4u, 1, 1);
            }
            PcP2731 psp = { N_SPEC, K, V, n_tok, V };
            tf_vk_l0_dispatch(vk, VK_PIPE_P2731_ROWS, s_sp_full, &psp, sizeof(psp), (N_SPEC + 1u) / 2u, 1, 1);
            PcArgmax pca = { V };
            if (has_sg64) {
                tf_vk_l0_dispatch(vk, VK_PIPE_ARGMAX_P1, s_am1_full_t0, &pca, sizeof(pca), 256, 1, 1);
                tf_vk_l0_dispatch(vk, VK_PIPE_ARGMAX_P2, s_am2_full_t0, &pca, 0, 1, 1, 1);
                if (n_tok == 2) {
                    tf_vk_l0_dispatch(vk, VK_PIPE_ARGMAX_P1, s_am1_full_t1, &pca, sizeof(pca), 256, 1, 1);
                    tf_vk_l0_dispatch(vk, VK_PIPE_ARGMAX_P2, s_am2_full_t1, &pca, 0, 1, 1, 1);
                }
            }
            /* Two-stage P953 + P2731 shortlist head */
            PcLmProxy pp = { V, K, V, V, n_tok, 0u };
            tf_vk_l0_dispatch(vk, VK_PIPE_LM_PROXY_PTQ1, s_proxy2, &pp, sizeof(pp), (V + 7u) / 8u, 1, 1);
            PcLmSlHist ph0 = { V, SL_N, V, SL_N, 0u, 0u };
            PcLmSlScan ps0 = { SL_N, 0u, 0u, 0u };
            PcLmSlHist ph1 = { V, SL_N, V, SL_N, 1u, 0u };
            PcLmSlScan ps1 = { SL_N, 1u, 0u, 0u };
            PcLmSlHist ph2 = { V, SL_N, V, SL_N, 2u, 0u };
            tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_HIST, s_hist, &ph0, sizeof(ph0), 64, n_tok, 1);
            tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_SCAN, s_scan, &ps0, sizeof(ps0), 1, n_tok, 1);
            tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_HIST, s_hist, &ph1, sizeof(ph1), 64, n_tok, 1);
            tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_SCAN, s_scan, &ps1, sizeof(ps1), 1, n_tok, 1);
            tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_HIST, s_hist, &ph2, sizeof(ph2), 64, n_tok, 1);
            PcLmRescore prs = { SL_N, K, SL_N, V, V, 0u };
            tf_vk_l0_dispatch(vk, VK_PIPE_LM_RESCORE_P953, s_rs_p953, &prs, sizeof(prs), (SL_N + 3u) / 4u, n_tok, 1);
            tf_vk_l0_dispatch(vk, VK_PIPE_P2731_ROWS, s_sp_sl, &psp, sizeof(psp), (N_SPEC + 1u) / 2u, 1, 1);
            if (has_sg64) {
                tf_vk_l0_dispatch(vk, VK_PIPE_ARGMAX_P1, s_am1_sl_t0, &pca, sizeof(pca), 256, 1, 1);
                tf_vk_l0_dispatch(vk, VK_PIPE_ARGMAX_P2, s_am2_sl_t0, &pca, 0, 1, 1, 1);
                if (n_tok == 2) {
                    tf_vk_l0_dispatch(vk, VK_PIPE_ARGMAX_P1, s_am1_sl_t1, &pca, sizeof(pca), 256, 1, 1);
                    tf_vk_l0_dispatch(vk, VK_PIPE_ARGMAX_P2, s_am2_sl_t1, &pca, 0, 1, 1, 1);
                }
            }
            if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "Test 4 submit failed\n"); return 1; }

            const uint32_t *am_full = (const uint32_t *)p_am_out_full;
            const uint32_t *am_sl   = (const uint32_t *)p_am_out_sl;
            const uint16_t *yf      = (const uint16_t *)p_y_full;
            const uint16_t *ys      = (const uint16_t *)p_y_sl;
            const uint32_t *sl      = (const uint32_t *)p_sl_ids;
            uint32_t planted[2] = { plant_p0, plant_p1 };
            for (uint32_t t = 0; t < n_tok; ++t) {
                uint32_t f_nf = 0, s_nf = 0;
                float f_mgn = 0.0f, s_mgn = 0.0f;
                uint32_t f_id = cpu_argmax_bf16(yf + t * V, V, &f_nf, &f_mgn);
                uint32_t s_id = cpu_argmax_bf16(ys + t * V, V, &s_nf, &s_mgn);
                if (f_nf != 0 || s_nf != 0 || !isfinite(f_mgn) || !isfinite(s_mgn) || f_id != planted[t] || s_id != f_id) {
                    fprintf(stderr, "FAIL: P953 M=%u tok=%u full=%u(nf=%u) sl=%u(nf=%u) want=%u\n",
                            n_tok, t, f_id, f_nf, s_id, s_nf, planted[t]);
                    return 1;
                }
                if (has_sg64) {
                    uint32_t gf_id = am_full[t * 64u + 0u], gf_nf = am_full[t * 64u + 1u];
                    uint32_t gs_id = am_sl[t * 64u + 0u],   gs_nf = am_sl[t * 64u + 1u];
                    if (gf_nf != 0 || gs_nf != 0 || gf_id != f_id || gs_id != s_id) {
                        fprintf(stderr, "FAIL: P953 GPU argmax M=%u tok=%u full=%u(nf=%u) sl=%u(nf=%u) cpu=%u\n",
                                n_tok, t, gf_id, gf_nf, gs_id, gs_nf, f_id);
                        return 1;
                    }
                }
                for (uint32_t i = 0; i < SL_N; ++i) {
                    uint32_t rid = sl[t * SL_N + i];
                    if (ys[t * V + rid] != yf[t * V + rid]) {
                        fprintf(stderr, "FAIL: P953 M=%u tok=%u row=%u sl=0x%04x != full=0x%04x\n",
                                n_tok, t, rid, ys[t * V + rid], yf[t * V + rid]);
                        return 1;
                    }
                }
                for (uint32_t s = 0; s < N_SPEC; ++s) {
                    uint32_t rid = forced_ids[s];
                    if (ys[t * V + rid] != yf[t * V + rid]) {
                        fprintf(stderr, "FAIL: P2731 M=%u tok=%u row=%u sl=0x%04x != full=0x%04x\n",
                                n_tok, t, rid, ys[t * V + rid], yf[t * V + rid]);
                        return 1;
                    }
                }
            }
            printf("PASS Test 4a (P953+P2731 two-stage head M=%u: greedy==full==planted, 0-ULP rescore + P2731)\n", n_tok);
        }

        /* Test 4b: Adversarial P2731 special row (proxy negated -> still forced in by p2731_rows!) */
        const uint32_t adv_p2731 = SPEC_START + 42u;
        for (uint32_t j = 0; j < K; ++j) w_rot[j] = 1.2f * x_rot_cpu[0][j];
        quantize_row_p2731(w_rot, K, (uint8_t *)p_w_p2731 + 42u * (K / 128u) * 112u, w_deq);
        for (uint32_t j = 0; j < K; ++j) w_deq[j] = -w_deq[j]; /* adversarially negate proxy! */
        quantize_row_ptq1(w_deq, K, (uint8_t *)p_w_proxy2 + (size_t)adv_p2731 * (K / 128u) * 28u);

        tf_vk_l0_begin(vk);
        PcTsRot pr = { K, 2048u, 1.0f / sqrtf(2048.0f) };
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_ROT_BF16, s_rot2048, &pr, sizeof(pr), K / 2048u, 1, 1);
        PcQ8 pcq = { V, K, 0u, 0u, 4u };
        tf_vk_l0_dispatch(vk, VK_PIPE_P953_GEMV, s_p953_m1, &pcq, sizeof(pcq), (V + 3u) / 4u, 1, 1);
        PcP2731 psp = { N_SPEC, K, V, 1u, V };
        tf_vk_l0_dispatch(vk, VK_PIPE_P2731_ROWS, s_sp_full, &psp, sizeof(psp), (N_SPEC + 1u) / 2u, 1, 1);
        PcArgmax pca = { V };
        if (has_sg64) {
            tf_vk_l0_dispatch(vk, VK_PIPE_ARGMAX_P1, s_am1_full_t0, &pca, sizeof(pca), 256, 1, 1);
            tf_vk_l0_dispatch(vk, VK_PIPE_ARGMAX_P2, s_am2_full_t0, &pca, 0, 1, 1, 1);
        }
        PcLmProxy pp = { V, K, V, V, 1u, 0u };
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_PROXY_PTQ1, s_proxy2, &pp, sizeof(pp), (V + 7u) / 8u, 1, 1);
        PcLmSlHist ph0 = { V, SL_N, V, SL_N, 0u, 0u };
        PcLmSlScan ps0 = { SL_N, 0u, 0u, 0u };
        PcLmSlHist ph1 = { V, SL_N, V, SL_N, 1u, 0u };
        PcLmSlScan ps1 = { SL_N, 1u, 0u, 0u };
        PcLmSlHist ph2 = { V, SL_N, V, SL_N, 2u, 0u };
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_HIST, s_hist, &ph0, sizeof(ph0), 64, 1, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_SCAN, s_scan, &ps0, sizeof(ps0), 1, 1, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_HIST, s_hist, &ph1, sizeof(ph1), 64, 1, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_SCAN, s_scan, &ps1, sizeof(ps1), 1, 1, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_SHORTLIST_HIST, s_hist, &ph2, sizeof(ph2), 64, 1, 1);
        PcLmRescore prs = { SL_N, K, SL_N, V, V, 0u };
        tf_vk_l0_dispatch(vk, VK_PIPE_LM_RESCORE_P953, s_rs_p953, &prs, sizeof(prs), (SL_N + 3u) / 4u, 1, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_P2731_ROWS, s_sp_sl, &psp, sizeof(psp), (N_SPEC + 1u) / 2u, 1, 1);
        if (has_sg64) {
            tf_vk_l0_dispatch(vk, VK_PIPE_ARGMAX_P1, s_am1_sl_t0, &pca, sizeof(pca), 256, 1, 1);
            tf_vk_l0_dispatch(vk, VK_PIPE_ARGMAX_P2, s_am2_sl_t0, &pca, 0, 1, 1, 1);
        }
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "Test 4b submit failed\n"); return 1; }

        uint32_t f_nf = 0, s_nf = 0;
        uint32_t f_id = cpu_argmax_bf16((const uint16_t *)p_y_full, V, &f_nf, NULL);
        uint32_t s_id = cpu_argmax_bf16((const uint16_t *)p_y_sl, V, &s_nf, NULL);
        if (f_nf != 0 || s_nf != 0 || f_id != adv_p2731 || s_id != adv_p2731) {
            fprintf(stderr, "FAIL: P2731 adversarial special row=%u full=%u sl=%u\n", adv_p2731, f_id, s_id);
            return 1;
        }
        if (has_sg64 && (((const uint32_t *)p_am_out_full)[0] != adv_p2731 || ((const uint32_t *)p_am_out_sl)[0] != adv_p2731)) {
            fprintf(stderr, "FAIL: P2731 GPU argmax adversarial special row=%u\n", adv_p2731);
            return 1;
        }
        printf("PASS Test 4b (P2731 adversarial special row=%u survives negated proxy, greedy==full)\n", adv_p2731);
        free(w_rot);
        free(w_deq);
    }

    /* =========================================================================
     * TEST 5: SIGN1 1-bit fused proxy + stratified per-WG Top-K (idot4x8 + f32)
     *         End-to-end vs full Q4 head (M=1 & M=2, planted regular + forced special)
     * ========================================================================= */
    {
        const uint32_t G_S1 = 8u;
        const uint32_t KWG_S1 = 16u; /* G_S1 * KWG_S1 = 128 == SL_N */
        const size_t s1_w_bytes = (size_t)V * (K / 8u);
        const size_t s1_total_bytes = s1_w_bytes + (size_t)V * 2u;
        void *p_s1_w = NULL, *p_xq = NULL, *p_xsum = NULL, *p_s1_ids = NULL;
        int32_t b_s1_w   = tf_vk_l0_alloc(vk, s1_total_bytes, &p_s1_w);
        int32_t b_xq     = tf_vk_l0_alloc(vk, (size_t)M * K, &p_xq);
        int32_t b_xsum   = tf_vk_l0_alloc(vk, (size_t)M * 4u, &p_xsum);
        int32_t b_s1_ids = tf_vk_l0_alloc(vk, (size_t)M * SL_N * 4u, &p_s1_ids);
        if (b_s1_w < 0 || b_xq < 0 || b_xsum < 0 || b_s1_ids < 0) {
            fprintf(stderr, "Test 5 alloc failed\n");
            return 1;
        }

        /* Reuse Q4 weights from Test 3 by rebuilding a fresh Q4 matrix + SIGN1 proxy (H128 rotated). */
        void *p_q4_w5 = NULL, *p_q4_s5 = NULL, *p_q4_b5 = NULL, *p_sign128_5 = NULL;
        int32_t b_q4_w5 = tf_vk_l0_alloc(vk, (size_t)V * (K / 2u), &p_q4_w5);
        int32_t b_q4_s5 = tf_vk_l0_alloc(vk, (size_t)V * (K / 64u) * 2u, &p_q4_s5);
        int32_t b_q4_b5 = tf_vk_l0_alloc(vk, (size_t)V * (K / 64u) * 2u, &p_q4_b5);
        int32_t b_sign128_5 = tf_vk_l0_alloc(vk, 128u, &p_sign128_5);
        int8_t signs128_5[128];
        for (int i = 0; i < 128; ++i) signs128_5[i] = 1;
        memcpy(p_sign128_5, signs128_5, 128u);

        float x_cpu5[2][2048];
        uint16_t *xb5 = (uint16_t *)p_x_bf;
        for (uint32_t t = 0; t < M; ++t) {
            for (uint32_t j = 0; j < K; ++j) {
                float v = randf(-1.0f, 1.0f);
                uint16_t h = f32_to_bf16(v);
                xb5[t * K + j] = h;
                x_cpu5[t][j] = bf16_to_f32(h);
            }
        }
        const uint32_t plant5_0 = 613u;
        const uint32_t plant5_1 = 2905u;
        float *w_row = (float *)malloc(K * sizeof(float));
        float *w_rot = (float *)malloc(K * sizeof(float));
        uint32_t *s1_w_u32 = (uint32_t *)p_s1_w;
        uint16_t *s1_sc_u16 = (uint16_t *)((uint8_t *)p_s1_w + s1_w_bytes);
        for (uint32_t r = 0; r < V; ++r) {
            if (r == plant5_0) {
                for (uint32_t j = 0; j < K; ++j) w_row[j] = 0.65f * x_cpu5[0][j];
            } else if (r == plant5_1) {
                for (uint32_t j = 0; j < K; ++j) w_row[j] = 0.65f * x_cpu5[1][j];
            } else {
                for (uint32_t j = 0; j < K; ++j) w_row[j] = randf(-0.08f, 0.08f);
            }
            quantize_row_q4(w_row, K,
                            (uint8_t *)p_q4_w5 + (size_t)r * (K / 2u),
                            (uint16_t *)p_q4_s5 + (size_t)r * (K / 64u),
                            (uint16_t *)p_q4_b5 + (size_t)r * (K / 64u));
            fwht_rotate_vec(w_row, signs128_5, K, 128u, w_rot);
            s1_sc_u16[r] = encode_sign1_row_cpu(w_rot, K, s1_w_u32 + (size_t)r * (K / 32u));
        }

        int32_t s_rot5_b[3] = { b_x_bf, b_sign128_5, b_x_rot };
        int32_t s_rot5 = tf_vk_l0_make_set(vk, VK_PIPE_TS_ROT_BF16, s_rot5_b, 3);
        int32_t s_qx5_b[3] = { b_x_rot, b_xq, b_xsum };
        int32_t s_qx5 = tf_vk_l0_make_set(vk, VK_PIPE_LM_PROXY_QUANT_X, s_qx5_b, 3);
        int32_t s_s1_f32_b[5] = { b_x_rot, b_s1_w, b_s1_w, b_s1_ids, b_y_sl };
        int32_t s_s1_f32 = tf_vk_l0_make_set(vk, VK_PIPE_LM_PROXY_SIGN1_F32, s_s1_f32_b, 5);
        int32_t s_s1_idot = -1;
        if (has_idot4x8) {
            int32_t s_s1_idot_b[6] = { b_xq, b_xsum, b_s1_w, b_s1_w, b_s1_ids, b_y_sl };
            s_s1_idot = tf_vk_l0_make_set(vk, VK_PIPE_LM_PROXY_SIGN1_IDOT, s_s1_idot_b, 6);
        }
        int32_t s_q4_m1_5b[5] = { b_x_bf, b_q4_w5, b_q4_s5, b_q4_b5, b_y_full };
        int32_t s_q4_m1_5 = tf_vk_l0_make_set(vk, VK_PIPE_Q4_GEMV, s_q4_m1_5b, 5);
        int32_t s_q4_m2_5 = tf_vk_l0_make_set(vk, VK_PIPE_Q4_GEMV_M2, s_q4_m1_5b, 5);
        int32_t s_rs5_b[6] = { b_x_bf, b_q4_w5, b_q4_s5, b_q4_b5, b_s1_ids, b_y_sl };
        int32_t s_rs5 = tf_vk_l0_make_set(vk, VK_PIPE_LM_RESCORE_Q4, s_rs5_b, 6);
        int32_t s_fr5_b[6] = { b_x_bf, b_q4_w5, b_q4_s5, b_q4_b5, b_forced_ids, b_y_sl };
        int32_t s_fr5 = tf_vk_l0_make_set(vk, VK_PIPE_LM_RESCORE_Q4, s_fr5_b, 6);

        for (int mode = 0; mode < 2; ++mode) {
            if (mode == 1 && !has_idot4x8) continue;
            const char *mname = (mode == 1) ? "idot4x8" : "f32";
            for (uint32_t n_tok = 1; n_tok <= 2; ++n_tok) {
                tf_vk_l0_begin(vk);
                if (n_tok == 1) {
                    PcQ8 pcq = { V, K, 0u, 0u, 4u };
                    tf_vk_l0_dispatch(vk, VK_PIPE_Q4_GEMV, s_q4_m1_5, &pcq, sizeof(pcq), (V + 7u) / 8u, 1, 1);
                } else {
                    PcQ8M2 pcq2 = { V, K, 0u, 0u, 4u, V };
                    tf_vk_l0_dispatch(vk, VK_PIPE_Q4_GEMV_M2, s_q4_m2_5, &pcq2, sizeof(pcq2), (V + 7u) / 8u, 1, 1);
                }
                PcTsRot pr5 = { K, 128u, 1.0f / sqrtf(128.0f) };
                tf_vk_l0_dispatch(vk, VK_PIPE_TS_ROT_BF16, s_rot5, &pr5, sizeof(pr5), K / 128u, n_tok, 1);
                PcLmProxySign1 ps1 = { V, K, V * (K >> 4u), SL_N, V, n_tok, 0u, KWG_S1 };
                if (mode == 1) {
                    PcLmQuantX pqx = { K, 0u };
                    tf_vk_l0_dispatch(vk, VK_PIPE_LM_PROXY_QUANT_X, s_qx5, &pqx, sizeof(pqx), 1, n_tok, 1);
                    tf_vk_l0_dispatch(vk, VK_PIPE_LM_PROXY_SIGN1_IDOT, s_s1_idot, &ps1, sizeof(ps1), G_S1, 1, 1);
                } else {
                    tf_vk_l0_dispatch(vk, VK_PIPE_LM_PROXY_SIGN1_F32, s_s1_f32, &ps1, sizeof(ps1), G_S1, 1, 1);
                }
                PcLmRescore prs = { SL_N, K, SL_N, V, V, 0u };
                tf_vk_l0_dispatch(vk, VK_PIPE_LM_RESCORE_Q4, s_rs5, &prs, sizeof(prs), (SL_N + 7u) / 8u, n_tok, 1);
                PcLmRescore pfr = { N_SPEC, K, 0u, V, V, (n_tok == 2u) ? (2u << 16u) : 0u };
                tf_vk_l0_dispatch(vk, VK_PIPE_LM_RESCORE_Q4, s_fr5, &pfr, sizeof(pfr), (N_SPEC + 7u) / 8u, (n_tok == 2u) ? 1u : n_tok, 1);
                if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "Test 5 submit failed\n"); return 1; }

                const uint16_t *yf = (const uint16_t *)p_y_full;
                const uint16_t *ys = (const uint16_t *)p_y_sl;
                const uint32_t *sl = (const uint32_t *)p_s1_ids;
                uint32_t planted[2] = { plant5_0, plant5_1 };
                for (uint32_t t = 0; t < n_tok; ++t) {
                    uint32_t f_nf = 0, s_nf = 0;
                    uint32_t f_id = cpu_argmax_bf16(yf + t * V, V, &f_nf, NULL);
                    uint32_t s_id = cpu_argmax_bf16(ys + t * V, V, &s_nf, NULL);
                    if (f_nf != 0 || s_nf != 0 || f_id != planted[t] || s_id != f_id) {
                        fprintf(stderr, "FAIL: SIGN1(%s) M=%u tok=%u full=%u sl=%u want=%u\n",
                                mname, n_tok, t, f_id, s_id, planted[t]);
                        return 1;
                    }
                    uint8_t seen[4096];
                    memset(seen, 0, sizeof(seen));
                    for (uint32_t i = 0; i < SL_N; ++i) {
                        uint32_t rid = sl[t * SL_N + i];
                        if (rid >= V || seen[rid]) {
                            fprintf(stderr, "FAIL: SIGN1(%s) M=%u tok=%u invalid/dup id=%u at %u\n", mname, n_tok, t, rid, i);
                            return 1;
                        }
                        seen[rid] = 1;
                        if (ys[t * V + rid] != yf[t * V + rid]) {
                            fprintf(stderr, "FAIL: SIGN1(%s) M=%u tok=%u row=%u sl=0x%04x != full=0x%04x\n",
                                    mname, n_tok, t, rid, ys[t * V + rid], yf[t * V + rid]);
                            return 1;
                        }
                    }
                    for (uint32_t s = 0; s < N_SPEC; ++s) seen[forced_ids[s]] = 1;
                    for (uint32_t r = 0; r < V; ++r) {
                        if (!seen[r] && ys[t * V + r] != SHORTLIST_MASK_BF16) {
                            fprintf(stderr, "FAIL: SIGN1(%s) M=%u tok=%u unmasked row=%u got=0x%04x\n",
                                    mname, n_tok, t, r, ys[t * V + r]);
                            return 1;
                        }
                    }
                }
                printf("PASS Test 5 (SIGN1 fused %s M=%u: greedy==full==planted, 0-ULP rescore, 128 distinct IDs + mask)\n", mname, n_tok);
            }
        }
        free(w_row);
        free(w_rot);
    }

    /* Verify pipe-name table covers all shortlist head pipe IDs (139..146). */
    if (strcmp(tf_vk_l0_pipe_name(VK_PIPE_LM_PROXY_PTQ1), "lm_proxy_ptq1") != 0 ||
        strcmp(tf_vk_l0_pipe_name(VK_PIPE_LM_SHORTLIST_HIST), "lm_shortlist_hist") != 0 ||
        strcmp(tf_vk_l0_pipe_name(VK_PIPE_LM_SHORTLIST_SCAN), "lm_shortlist_scan") != 0 ||
        strcmp(tf_vk_l0_pipe_name(VK_PIPE_LM_RESCORE_Q4), "lm_rescore_q4") != 0 ||
        strcmp(tf_vk_l0_pipe_name(VK_PIPE_LM_RESCORE_P953), "lm_rescore_p953") != 0 ||
        strcmp(tf_vk_l0_pipe_name(VK_PIPE_LM_PROXY_QUANT_X), "lm_proxy_quant_x") != 0 ||
        strcmp(tf_vk_l0_pipe_name(VK_PIPE_LM_PROXY_SIGN1_IDOT), "lm_proxy_sign1_idot") != 0 ||
        strcmp(tf_vk_l0_pipe_name(VK_PIPE_LM_PROXY_SIGN1_F32), "lm_proxy_sign1_f32") != 0) {
        fprintf(stderr, "FAIL: tf_vk_l0_pipe_name mismatch for pipes 139..146\n");
        return 1;
    }

    tf_vk_l0_close(vk);
    for (size_t i = 0; i < n_specs; ++i) free(loaded[i]);
    printf("head_shortlist_vk_test: ALL TESTS PASSED\n");
    return 0;
}
