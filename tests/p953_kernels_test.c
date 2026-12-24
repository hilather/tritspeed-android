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
                w_f32[(size_t)r * K + g * 256u + i] = (float)lv * sf;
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
    const char *names[23] = {
        "engine/vulkan_m1/shaders/spv/p953_gemv.spv",                /* 0  */
        "engine/vulkan_m1/shaders/spv/p953_gemv_m2.spv",             /* 1  */
        "engine/vulkan_m1/shaders/spv/p953_gemv_sn.spv",             /* 2  */
        "engine/vulkan_m1/shaders/spv/p953_gemv_sn_m2.spv",          /* 3  */
        "engine/vulkan_m1/shaders/spv/p953_gemv_mb.spv",             /* 4  */
        "engine/vulkan_m1/shaders/spv/hc_up_mix_p953.spv",           /* 5  */
        "engine/vulkan_m1/shaders/spv/hc_up_mix_p953_m2.spv",        /* 6  */
        "engine/vulkan_m1/shaders/spv/hc_up_mix_p953_mb.spv",        /* 7  */
        "engine/vulkan_m1/shaders/spv/shared_gate_up_act_p953.spv",  /* 8  */
        "engine/vulkan_m1/shaders/spv/shared_gate_up_act_p953_m2.spv",/* 9 */
        "engine/vulkan_m1/shaders/spv/shared_gate_up_act_p953_mb.spv",/* 10*/
        "engine/vulkan_m1/shaders/spv/p2731_rows.spv",               /* 11 */
        "engine/vulkan_m1/shaders/spv/ts_rot_bf16.spv",              /* 12 */
        "engine/vulkan_m1/shaders/spv/hc_wb_norm_rot.spv",           /* 13 */
        "engine/vulkan_m1/shaders/spv/p953_gemv_rot512.spv",         /* 14 */
        "engine/vulkan_m1/shaders/spv/p953_gemv_rot512_m2.spv",      /* 15 */
        "engine/vulkan_m1/shaders/spv/p953_gemv_rot512_mb.spv",      /* 16 */
        "engine/vulkan_m1/shaders/spv/p953_decode_s8.spv",           /* 17 */
        "engine/vulkan_m1/shaders/spv/p953_quant_f32_i8.spv",        /* 18 */
        "engine/vulkan_m1/shaders/spv/shared_gate_up_act_p953_lora.spv",    /* 19 */
        "engine/vulkan_m1/shaders/spv/hc_wb_norm_rot_lora.spv",             /* 20 */
        "engine/vulkan_m1/shaders/spv/p953_gemv_m2_lora.spv",               /* 21 */
        "engine/vulkan_m1/shaders/spv/shared_gate_up_act_p953_m2_lora.spv", /* 22 */
    };
    const uint32_t binds[23] = { 4, 4, 4, 4, 4, 6, 5, 5, 6, 6, 6, 4, 3, 7, 5, 5, 5, 5, 4, 8, 9, 6, 8 };
    const uint32_t pcs[23] = {
        sizeof(PcQ8), sizeof(PcQ8M2), sizeof(PcQ8), sizeof(PcQ8M2), sizeof(PcMb),
        sizeof(PcUpMix), sizeof(PcUpMix), sizeof(PcUpMixMb),
        sizeof(PcShGua), sizeof(PcShGua), sizeof(PcShGuaMb),
        sizeof(PcP2731), sizeof(PcTsRot),
        sizeof(PcWbNormM2), sizeof(PcQ8), sizeof(PcQ8M2), sizeof(PcMb),
        sizeof(PcP953DecS8), sizeof(PcP953QuantI8), sizeof(PcShGuaLora),
        sizeof(PcWbNormM2Lora), sizeof(PcQ4M2Lora), sizeof(PcShGuaLora),
    };
    TfVkSpv spvs[23];
    for (int i = 0; i < 23; ++i) {
        size_t len = 0;
        uint32_t *w = load_spv(names[i], &len);
        if (!w) return 1;
        spvs[i] = (TfVkSpv){ w, len, binds[i], pcs[i] };
    }
    void *vk = tf_vk_l0_open(spvs, 23);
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

    /* 11. 0-bit exact differential check of TF_VK_P953_FAST=1 (coalesced X4, BM=8, 8r/WG, sg64 fused up)
     * against TF_VK_P953_FAST=0 baseline across EVERY modified P953 kernel! */
    {
        printf("=== P953 FAST (COAL_X + BM=8 + 8r/WG) 0-BIT EXACT DIFFERENTIAL CHECK ===\n");
        TfVkSpv spvs_fast[VK_PIPE_COUNT];
        memset(spvs_fast, 0, sizeof(spvs_fast));
        size_t sz_rot_coal = 0, sz_up_sg64 = 0;
        uint32_t *w_rot_coal = load_spv("engine/vulkan_m1/shaders/spv/ts_rot_bf16_coal.spv", &sz_rot_coal);
        uint32_t *w_up_sg64  = load_spv("engine/vulkan_m1/shaders/spv/hc_up_mix_p953_m2_sg64.spv", &sz_up_sg64);
        if (!w_rot_coal || !w_up_sg64) { fprintf(stderr, "Missing coal/sg64 spv\n"); return 1; }

        spvs_fast[VK_PIPE_TS_ROT_BF16]               = spvs[12];
        spvs_fast[VK_PIPE_TS_ROT_BF16_COAL]          = (TfVkSpv){ w_rot_coal, sz_rot_coal, 3, 12 };
        spvs_fast[VK_PIPE_P953_GEMV]                 = spvs[0];
        spvs_fast[VK_PIPE_P953_GEMV_M2]              = spvs[1];
        spvs_fast[VK_PIPE_P953_GEMV_SN]              = spvs[2];
        spvs_fast[VK_PIPE_P953_GEMV_SN_M2]           = spvs[3];
        spvs_fast[VK_PIPE_P953_GEMV_MB]              = spvs[4];
        spvs_fast[VK_PIPE_HC_UP_MIX_P953_M2]         = spvs[6];
        spvs_fast[VK_PIPE_HC_UP_MIX_P953_MB]         = spvs[7];
        spvs_fast[VK_PIPE_SHARED_GUA_P953]           = spvs[8];
        spvs_fast[VK_PIPE_SHARED_GUA_P953_M2]        = spvs[9];
        spvs_fast[VK_PIPE_SHARED_GUA_P953_MB]        = spvs[10];
        spvs_fast[VK_PIPE_P2731_ROWS]                = spvs[11];
        spvs_fast[VK_PIPE_HC_WB_NORM_ROT]            = spvs[13];
        spvs_fast[VK_PIPE_P953_QUANT_F32_I8]         = spvs[18];
        spvs_fast[VK_PIPE_SHARED_GUA_P953_LORA]      = spvs[19];
        spvs_fast[VK_PIPE_HC_WB_NORM_ROT_LORA]       = spvs[20];
        spvs_fast[VK_PIPE_P953_GEMV_M2_LORA]         = spvs[21];
        spvs_fast[VK_PIPE_SHARED_GUA_P953_M2_LORA]   = spvs[22];
        spvs_fast[VK_PIPE_HC_UP_MIX_P953_M2_SG64]    = (TfVkSpv){ w_up_sg64, sz_up_sg64, 6, 12 };

        void *vkf = tf_vk_l0_open_ephemeral(spvs_fast, VK_PIPE_COUNT);
        if (!vkf) { fprintf(stderr, "tf_vk_l0_open_ephemeral(vkf) failed\n"); return 1; }
        const uint32_t fast_non_lora[13] = {
            VK_PIPE_P953_GEMV, VK_PIPE_P953_GEMV_SN, VK_PIPE_P953_GEMV_M2, VK_PIPE_P953_GEMV_SN_M2,
            VK_PIPE_P953_GEMV_MB, VK_PIPE_HC_UP_MIX_P953_M2, VK_PIPE_HC_UP_MIX_P953_MB,
            VK_PIPE_SHARED_GUA_P953, VK_PIPE_SHARED_GUA_P953_M2, VK_PIPE_SHARED_GUA_P953_MB,
            VK_PIPE_P2731_ROWS, VK_PIPE_HC_WB_NORM_ROT, VK_PIPE_P953_QUANT_F32_I8
        };
        if (tf_vk_l0_compile_pipe(vkf, VK_PIPE_TS_ROT_BF16_COAL) != 0) return 1;
        for (int i = 0; i < 13; ++i) {
            if (tf_vk_l0_compile_pipe_spec_u32(vkf, fast_non_lora[i], 1u) != 0) {
                fprintf(stderr, "compile fast pipe %u failed\n", fast_non_lora[i]);
                return 1;
            }
        }
        /* LoRA fast (spec=2 for F32, spec=3 for BF16 tested below) */
        const uint32_t fast_lora[4] = {
            VK_PIPE_SHARED_GUA_P953_LORA, VK_PIPE_HC_WB_NORM_ROT_LORA,
            VK_PIPE_P953_GEMV_M2_LORA, VK_PIPE_SHARED_GUA_P953_M2_LORA
        };
        for (int i = 0; i < 4; ++i) {
            if (tf_vk_l0_compile_pipe_spec_u32(vkf, fast_lora[i], 2u) != 0) return 1;
        }
        int has_sg64 = tf_vk_l0_has_sg64(vkf);
        if (has_sg64 && tf_vk_l0_compile_pipe(vkf, VK_PIPE_HC_UP_MIX_P953_M2_SG64) != 0) return 1;

        /* 11a. ts_rot_bf16_coal vs ts_rot_bf16 for B = 256, 512, 2048 (0-bit exact after unswizzle!) */
        const uint32_t bs[3] = { 256u, 512u, 2048u };
        for (int bi = 0; bi < 3; ++bi) {
            uint32_t B = bs[bi], LEN = (B == 2048u) ? 4096u : B * 2u, VEC = 5u;
            uint32_t C = B / 32u;
            void *pin, *psgn, *pl, *pc_out;
            int32_t bin  = tf_vk_l0_alloc(vkf, (size_t)VEC * LEN * 2, &pin);
            int32_t bsgn = tf_vk_l0_alloc(vkf, B, &psgn);
            int32_t bl   = tf_vk_l0_alloc(vkf, (size_t)VEC * LEN * 4, &pl);
            int32_t bc   = tf_vk_l0_alloc(vkf, (size_t)VEC * LEN * 4, &pc_out);
            uint16_t *inh = (uint16_t *)pin;
            for (size_t i = 0; i < (size_t)VEC * LEN; ++i) inh[i] = f32_to_bf16(randf(-1.5f, 1.5f));
            int8_t *sg = (int8_t *)psgn;
            for (uint32_t i = 0; i < B; ++i) sg[i] = (xorshift32() & 1u) ? 1 : -1;
            int32_t s_lin  = tf_vk_l0_make_set(vkf, VK_PIPE_TS_ROT_BF16,      (int32_t[]){ bin, bsgn, bl }, 3);
            int32_t s_coal = tf_vk_l0_make_set(vkf, VK_PIPE_TS_ROT_BF16_COAL, (int32_t[]){ bin, bsgn, bc }, 3);
            PcTsRot pcr = { LEN, B, 1.0f / sqrtf((float)B) };
            tf_vk_l0_begin(vkf);
            tf_vk_l0_dispatch(vkf, VK_PIPE_TS_ROT_BF16,      s_lin,  &pcr, sizeof(pcr), LEN / B, VEC, 1);
            tf_vk_l0_dispatch(vkf, VK_PIPE_TS_ROT_BF16_COAL, s_coal, &pcr, sizeof(pcr), LEN / B, VEC, 1);
            tf_vk_l0_submit_wait(vkf);
            const uint32_t *fl = (const uint32_t *)pl;
            const uint32_t *fc = (const uint32_t *)pc_out;
            size_t bit_diffs = 0;
            for (uint32_t v = 0; v < VEC; ++v) {
                for (uint32_t blk = 0; blk < LEN / B; ++blk) {
                    uint32_t b4 = (v * LEN + blk * B) / 4u;
                    for (uint32_t ch = 0; ch < C; ++ch) {
                        for (uint32_t kk = 0; kk < 8u; ++kk) {
                            uint32_t lin4  = b4 + ch * 8u + kk;
                            uint32_t coal4 = b4 + kk * C + ch;
                            if (memcmp(fl + lin4 * 4u, fc + coal4 * 4u, 16) != 0) bit_diffs++;
                        }
                    }
                }
            }
            printf("  ts_rot_bf16_coal (B=%-4u)          bit_diffs=%-4zu %s\n", B, bit_diffs, bit_diffs == 0 ? "0-BIT PASS" : "FAIL");
            if (bit_diffs != 0) return 1;
        }

        /* 11b. hc_wb_norm_rot (COAL_X=1) + hc_wb_norm_rot_lora (SPEC=2 F32) vs linear */
        {
            const uint32_t D = 2048u, S = 4u, W = S * D, T = 3u, INJ = 128u, R = 16u;
            void *ph0, *ph1, *pbr, *pinj, *pnw, *po0, *po1, *psgn, *pr0, *pr1, *plw, *plh;
            int32_t bh0  = tf_vk_l0_alloc(vk,  T * W * 2, &ph0);
            int32_t bh1  = tf_vk_l0_alloc(vkf, T * W * 2, &ph1);
            int32_t bbr0 = tf_vk_l0_alloc(vk,  T * D * 2, &pbr);
            int32_t bbr1 = tf_vk_l0_alloc(vkf, T * D * 2, &plh); /* reuse tmp ptr */
            int32_t binj0 = tf_vk_l0_alloc(vk,  T * INJ * 2, &pinj);
            int32_t binj1 = tf_vk_l0_alloc(vkf, T * INJ * 2, &plw);
            int32_t bnw0 = tf_vk_l0_alloc(vk,  W * 4, &pnw);
            int32_t bnw1 = tf_vk_l0_alloc(vkf, W * 4, &po0);
            int32_t bsgn0 = tf_vk_l0_alloc(vk,  D, &psgn);
            int32_t bsgn1 = tf_vk_l0_alloc(vkf, D, &po1);
            for (size_t i = 0; i < T * W; ++i) ((uint16_t *)ph0)[i] = f32_to_bf16(randf(-1.2f, 1.2f));
            memcpy(ph1, ph0, T * W * 2);
            for (size_t i = 0; i < T * D; ++i) ((uint16_t *)pbr)[i] = f32_to_bf16(randf(-1.0f, 1.0f));
            memcpy(plh, pbr, T * D * 2);
            for (size_t i = 0; i < T * INJ; ++i) ((uint16_t *)pinj)[i] = f32_to_bf16(randf(-0.5f, 0.5f));
            memcpy(plw, pinj, T * INJ * 2);
            for (size_t i = 0; i < W; ++i) ((float *)pnw)[i] = randf(0.5f, 1.5f);
            memcpy(po0, pnw, W * 4);
            for (uint32_t i = 0; i < D; ++i) ((int8_t *)psgn)[i] = (xorshift32() & 1u) ? 1 : -1;
            memcpy(po1, psgn, D);
            int32_t bo0 = tf_vk_l0_alloc(vk,  T * W * 2, &po0);
            int32_t bo1 = tf_vk_l0_alloc(vkf, T * W * 2, &po1);
            int32_t br0 = tf_vk_l0_alloc(vk,  T * W * 4, &pr0);
            int32_t br1 = tf_vk_l0_alloc(vkf, T * W * 4, &pr1);
            int32_t s0 = tf_vk_l0_make_set(vk,  13,                     (int32_t[]){ bh0, bbr0, binj0, bnw0, bo0, bsgn0, br0 }, 7);
            int32_t s1 = tf_vk_l0_make_set(vkf, VK_PIPE_HC_WB_NORM_ROT, (int32_t[]){ bh1, bbr1, binj1, bnw1, bo1, bsgn1, br1 }, 7);
            PcWbNormM2 pc = { D, S, 1u, 1u, 1e-6f, INJ, 0u };
            tf_vk_l0_begin(vk);  tf_vk_l0_dispatch(vk,  13,                     s0, &pc, sizeof(pc), S, T, 1); tf_vk_l0_submit_wait(vk);
            tf_vk_l0_begin(vkf); tf_vk_l0_dispatch(vkf, VK_PIPE_HC_WB_NORM_ROT, s1, &pc, sizeof(pc), S, T, 1); tf_vk_l0_submit_wait(vkf);
            size_t bad = (memcmp(ph0, ph1, T * W * 2) != 0) + (memcmp(po0, po1, T * W * 2) != 0);
            const uint32_t *r0 = (const uint32_t *)pr0, *r1 = (const uint32_t *)pr1;
            for (uint32_t t = 0; t < T; ++t)
                for (uint32_t s = 0; s < S; ++s) {
                    uint32_t b4 = (t * W + s * D) / 4u;
                    for (uint32_t ch = 0; ch < 64u; ++ch)
                        for (uint32_t kk = 0; kk < 8u; ++kk)
                            if (memcmp(r0 + (b4 + ch * 8u + kk) * 4u, r1 + (b4 + kk * 64u + ch) * 4u, 16) != 0) bad++;
                }
            printf("  hc_wb_norm_rot (COAL_X=1)          bit_diffs=%-4zu %s\n", bad, bad == 0 ? "0-BIT PASS" : "FAIL");
            if (bad != 0) return 1;

            /* Also check hc_wb_norm_rot_lora (SPEC=2 vs SPEC=0) */
            void *plw0, *plw1, *plh0, *plh1;
            int32_t blw0 = tf_vk_l0_alloc(vk,  D * R * 4, &plw0);
            int32_t blw1 = tf_vk_l0_alloc(vkf, D * R * 4, &plw1);
            int32_t blh0 = tf_vk_l0_alloc(vk,  T * R * 4, &plh0);
            int32_t blh1 = tf_vk_l0_alloc(vkf, T * R * 4, &plh1);
            for (size_t i = 0; i < D * R; ++i) ((float *)plw0)[i] = randf(-0.15f, 0.15f);
            for (size_t i = 0; i < T * R; ++i) ((float *)plh0)[i] = randf(-0.4f, 0.4f);
            memcpy(plw1, plw0, D * R * 4); memcpy(plh1, plh0, T * R * 4);
            int32_t sl0 = tf_vk_l0_make_set(vk,  20,                          (int32_t[]){ bh0, bbr0, binj0, bnw0, bo0, bsgn0, br0, blw0, blh0 }, 9);
            int32_t sl1 = tf_vk_l0_make_set(vkf, VK_PIPE_HC_WB_NORM_ROT_LORA, (int32_t[]){ bh1, bbr1, binj1, bnw1, bo1, bsgn1, br1, blw1, blh1 }, 9);
            PcWbNormM2Lora pcl = { D, S, 1u, 1u, 1e-6f, INJ, 0u, R, 0u, 0u };
            tf_vk_l0_begin(vk);  tf_vk_l0_dispatch(vk,  20,                          sl0, &pcl, sizeof(pcl), S, T, 1); tf_vk_l0_submit_wait(vk);
            tf_vk_l0_begin(vkf); tf_vk_l0_dispatch(vkf, VK_PIPE_HC_WB_NORM_ROT_LORA, sl1, &pcl, sizeof(pcl), S, T, 1); tf_vk_l0_submit_wait(vkf);
            bad = (memcmp(ph0, ph1, T * W * 2) != 0) + (memcmp(po0, po1, T * W * 2) != 0);
            for (uint32_t t = 0; t < T; ++t)
                for (uint32_t s = 0; s < S; ++s) {
                    uint32_t b4 = (t * W + s * D) / 4u;
                    for (uint32_t ch = 0; ch < 64u; ++ch)
                        for (uint32_t kk = 0; kk < 8u; ++kk)
                            if (memcmp(r0 + (b4 + ch * 8u + kk) * 4u, r1 + (b4 + kk * 64u + ch) * 4u, 16) != 0) bad++;
                }
            printf("  hc_wb_norm_rot_lora (COAL_X=1)     bit_diffs=%-4zu %s\n", bad, bad == 0 ? "0-BIT PASS" : "FAIL");
            if (bad != 0) return 1;
        }

        /* 11c. p953_gemv_mb (BM=8+COAL vs BM=4+lin) on K=8192 (hc_down), K=2048 (non-mult-4 N), K=512 (sh_down), M=13 & M=3 */
        {
            const struct { uint32_t N, K, T, act, tok_off, out_off, B; const char *name; } cases[4] = {
                { 256u, 8192u, 13u, 1u, 0u, 0u, 2048u, "p953_gemv_mb (hc_down,M=13)" },
                { 131u, 2048u, 11u, 0u, 2u, 4u, 2048u, "p953_gemv_mb (K2048,N131,M11)" },
                { 130u,  512u, 13u, 0u, 0u, 0u,  512u, "p953_gemv_mb (sh_down,M=13)" },
                { 130u,  512u,  3u, 0u, 1u, 0u,  512u, "p953_gemv_mb (sh_down,M=3)"  }
            };
            for (int ci = 0; ci < 4; ++ci) {
                uint32_t N = cases[ci].N, K = cases[ci].K, T = cases[ci].T, B = cases[ci].B;
                uint32_t TOT = T + cases[ci].tok_off, YS = N + cases[ci].out_off + 5u;
                uint32_t C = B / 32u;
                void *px0, *px1, *pw0, *pw1, *py0, *py1;
                int32_t bx0 = tf_vk_l0_alloc(vk,  (size_t)TOT * K * 4, &px0);
                int32_t bx1 = tf_vk_l0_alloc(vkf, (size_t)TOT * K * 4, &px1);
                int32_t bw0 = tf_vk_l0_alloc(vk,  (size_t)N * p953_row_bytes(K), &pw0);
                int32_t bw1 = tf_vk_l0_alloc(vkf, (size_t)N * p953_row_bytes(K), &pw1);
                int32_t by0 = tf_vk_l0_alloc(vk,  (size_t)TOT * YS * 2, &py0);
                int32_t by1 = tf_vk_l0_alloc(vkf, (size_t)TOT * YS * 2, &py1);
                float *wf = (float *)malloc((size_t)N * K * sizeof(float));
                gen_p953_matrix(N, K, (uint8_t *)pw0, wf);
                free(wf);
                memcpy(pw1, pw0, (size_t)N * p953_row_bytes(K));
                for (size_t i = 0; i < (size_t)TOT * K; ++i) ((float *)px0)[i] = randf(-0.8f, 0.8f);
                for (uint32_t t = 0; t < TOT; ++t)
                    for (uint32_t blk = 0; blk < K / B; ++blk) {
                        uint32_t b4 = (t * K + blk * B) / 4u;
                        for (uint32_t ch = 0; ch < C; ++ch)
                            for (uint32_t kk = 0; kk < 8u; ++kk)
                                memcpy((float *)px1 + (b4 + kk * C + ch) * 4u, (float *)px0 + (b4 + ch * 8u + kk) * 4u, 16);
                    }
                memset(py0, 0xA5, (size_t)TOT * YS * 2);
                memset(py1, 0xA5, (size_t)TOT * YS * 2);
                int32_t s0 = tf_vk_l0_make_set(vk,  4,                   (int32_t[]){ bx0, bw0, bw0, by0 }, 4);
                int32_t s1 = tf_vk_l0_make_set(vkf, VK_PIPE_P953_GEMV_MB,(int32_t[]){ bx1, bw1, bw1, by1 }, 4);
                PcMb pc = { N, K, cases[ci].out_off, cases[ci].act, 4u, YS, T, cases[ci].tok_off };
                tf_vk_l0_begin(vk);  tf_vk_l0_dispatch(vk,  4,                    s0, &pc, sizeof(pc), (N + 3u) / 4u, (T + 3u) / 4u, 1); tf_vk_l0_submit_wait(vk);
                tf_vk_l0_begin(vkf); tf_vk_l0_dispatch(vkf, VK_PIPE_P953_GEMV_MB, s1, &pc, sizeof(pc), (N + 3u) / 4u, (T + 7u) / 8u, 1); tf_vk_l0_submit_wait(vkf);
                int eq = (memcmp(py0, py1, (size_t)TOT * YS * 2) == 0);
                printf("  %-34s %s\n", cases[ci].name, eq ? "0-BIT PASS" : "FAIL");
                if (!eq) return 1;
            }
        }

        /* 11d. hc_up_mix_p953_mb (BM=8+COAL vs BM=4+lin) on K=256 (M=13 & M=3) and K=512 (M=11) */
        {
            const struct { uint32_t D, K, T, tok_off; const char *name; } cases[3] = {
                { 260u, 256u, 13u, 2u, "hc_up_mix_p953_mb (D260,K256,M13)" },
                { 260u, 256u,  3u, 1u, "hc_up_mix_p953_mb (D260,K256,M3)"  },
                { 128u, 512u, 11u, 0u, "hc_up_mix_p953_mb (D128,K512,M11)" }
            };
            for (int ci = 0; ci < 3; ++ci) {
                uint32_t D = cases[ci].D, S = 4u, K = cases[ci].K, T = cases[ci].T, TOT = T + cases[ci].tok_off;
                void *px0, *px1, *pw0, *pw1, *pn0, *pn1, *py0, *py1;
                int32_t bx0 = tf_vk_l0_alloc(vk,  (size_t)TOT * K * 4, &px0);
                int32_t bx1 = tf_vk_l0_alloc(vkf, (size_t)TOT * K * 4, &px1);
                int32_t bw0 = tf_vk_l0_alloc(vk,  (size_t)D * S * p953_row_bytes(K), &pw0);
                int32_t bw1 = tf_vk_l0_alloc(vkf, (size_t)D * S * p953_row_bytes(K), &pw1);
                int32_t bn0 = tf_vk_l0_alloc(vk,  (size_t)TOT * S * D * 2, &pn0);
                int32_t bn1 = tf_vk_l0_alloc(vkf, (size_t)TOT * S * D * 2, &pn1);
                int32_t by0 = tf_vk_l0_alloc(vk,  (size_t)TOT * D * 2, &py0);
                int32_t by1 = tf_vk_l0_alloc(vkf, (size_t)TOT * D * 2, &py1);
                float *wf = (float *)malloc((size_t)D * S * K * sizeof(float));
                gen_p953_matrix(D * S, K, (uint8_t *)pw0, wf);
                free(wf);
                memcpy(pw1, pw0, (size_t)D * S * p953_row_bytes(K));
                for (size_t i = 0; i < (size_t)TOT * K; ++i) ((float *)px0)[i] = randf(-0.8f, 0.8f);
                for (size_t i = 0; i < (size_t)TOT * S * D; ++i) ((uint16_t *)pn0)[i] = f32_to_bf16(randf(-1.0f, 1.0f));
                memcpy(pn1, pn0, (size_t)TOT * S * D * 2);
                for (uint32_t t = 0; t < TOT; ++t)
                    for (uint32_t blk = 0; blk < K / 256u; ++blk) {
                        uint32_t b4 = (t * K + blk * 256u) / 4u;
                        for (uint32_t ch = 0; ch < 8u; ++ch)
                            for (uint32_t kk = 0; kk < 8u; ++kk)
                                memcpy((float *)px1 + (b4 + kk * 8u + ch) * 4u, (float *)px0 + (b4 + ch * 8u + kk) * 4u, 16);
                    }
                memset(py0, 0x5A, (size_t)TOT * D * 2);
                memset(py1, 0x5A, (size_t)TOT * D * 2);
                int32_t s0 = tf_vk_l0_make_set(vk,  7,                         (int32_t[]){ bx0, bw0, bw0, bn0, by0 }, 5);
                int32_t s1 = tf_vk_l0_make_set(vkf, VK_PIPE_HC_UP_MIX_P953_MB, (int32_t[]){ bx1, bw1, bw1, bn1, by1 }, 5);
                PcUpMixMb pc = { D, S, K, T, cases[ci].tok_off };
                tf_vk_l0_begin(vk);  tf_vk_l0_dispatch(vk,  7,                         s0, &pc, sizeof(pc), (D + 7u) / 8u, (T + 3u) / 4u, 1); tf_vk_l0_submit_wait(vk);
                tf_vk_l0_begin(vkf); tf_vk_l0_dispatch(vkf, VK_PIPE_HC_UP_MIX_P953_MB, s1, &pc, sizeof(pc), (D + 7u) / 8u, (T + 7u) / 8u, 1); tf_vk_l0_submit_wait(vkf);
                int eq = (memcmp(py0, py1, (size_t)TOT * D * 2) == 0);
                printf("  %-34s %s\n", cases[ci].name, eq ? "0-BIT PASS" : "FAIL");
                if (!eq) return 1;
            }
        }

        /* 11e. M=1 & M=2 decode + LoRA + P2731 + quant_f32_i8 (FAST vs baseline, 0-bit exact!) */
        {
            const uint32_t N = 261u, K = 2048u, YS = 272u, OUT_OFF = 7u, R = 16u;
            void *px0, *px1, *pw0, *pw1, *py0, *py1;
            int32_t bx0 = tf_vk_l0_alloc(vk,  (size_t)2 * K * 4, &px0);
            int32_t bx1 = tf_vk_l0_alloc(vkf, (size_t)2 * K * 4, &px1);
            int32_t bw0 = tf_vk_l0_alloc(vk,  (size_t)N * p953_row_bytes(K), &pw0);
            int32_t bw1 = tf_vk_l0_alloc(vkf, (size_t)N * p953_row_bytes(K), &pw1);
            int32_t by0 = tf_vk_l0_alloc(vk,  (size_t)2 * YS * 2, &py0);
            int32_t by1 = tf_vk_l0_alloc(vkf, (size_t)2 * YS * 2, &py1);
            float *wf = (float *)malloc((size_t)N * K * sizeof(float));
            gen_p953_matrix(N, K, (uint8_t *)pw0, wf);
            free(wf);
            memcpy(pw1, pw0, (size_t)N * p953_row_bytes(K));
            for (size_t i = 0; i < (size_t)2 * K; ++i) ((float *)px0)[i] = randf(-0.9f, 0.9f);
            for (uint32_t t = 0; t < 2u; ++t) {
                uint32_t b4 = (t * K) / 4u;
                for (uint32_t ch = 0; ch < 64u; ++ch)
                    for (uint32_t kk = 0; kk < 8u; ++kk)
                        memcpy((float *)px1 + (b4 + kk * 64u + ch) * 4u, (float *)px0 + (b4 + ch * 8u + kk) * 4u, 16);
            }

            /* p953_gemv_m2 (8r/WG + COAL_X=1 vs 4r/WG + lin, non-mult-8 N=261, act=0 & act=1) */
            int32_t sm2_0 = tf_vk_l0_make_set(vk,  1,                    (int32_t[]){ bx0, bw0, bw0, by0 }, 4);
            int32_t sm2_1 = tf_vk_l0_make_set(vkf, VK_PIPE_P953_GEMV_M2, (int32_t[]){ bx1, bw1, bw1, by1 }, 4);
            for (uint32_t act = 0; act <= 1u; ++act) {
                memset(py0, 0, (size_t)2 * YS * 2); memset(py1, 0, (size_t)2 * YS * 2);
                PcQ8M2 pc = { N, K, OUT_OFF, act, 4u, YS };
                tf_vk_l0_begin(vk);  tf_vk_l0_dispatch(vk,  1,                    sm2_0, &pc, sizeof(pc), (N + 3u) / 4u, 1, 1); tf_vk_l0_submit_wait(vk);
                tf_vk_l0_begin(vkf); tf_vk_l0_dispatch(vkf, VK_PIPE_P953_GEMV_M2, sm2_1, &pc, sizeof(pc), (N + 7u) / 8u, 1, 1); tf_vk_l0_submit_wait(vkf);
                int eq = (memcmp(py0, py1, (size_t)2 * YS * 2) == 0);
                printf("  p953_gemv_m2 (8r,N261,act=%u)      %s\n", act, eq ? "0-BIT PASS" : "FAIL");
                if (!eq) return 1;
            }

            /* p953_gemv_sn_m2 & p953_gemv_sn & p953_gemv */
            int32_t ssn2_0 = tf_vk_l0_make_set(vk,  3,                       (int32_t[]){ bx0, bw0, bw0, by0 }, 4);
            int32_t ssn2_1 = tf_vk_l0_make_set(vkf, VK_PIPE_P953_GEMV_SN_M2, (int32_t[]){ bx1, bw1, bw1, by1 }, 4);
            int32_t ssn1_0 = tf_vk_l0_make_set(vk,  2,                       (int32_t[]){ bx0, bw0, bw0, by0 }, 4);
            int32_t ssn1_1 = tf_vk_l0_make_set(vkf, VK_PIPE_P953_GEMV_SN,    (int32_t[]){ bx1, bw1, bw1, by1 }, 4);
            uint16_t *sn_m2_tok0 = (uint16_t *)malloc((size_t)YS * 2);
            int eq = 1;
            for (uint32_t act = 0; act <= 1u; ++act) {
                memset(py0, 0, (size_t)2 * YS * 2); memset(py1, 0, (size_t)2 * YS * 2);
                PcQ8M2 pcsn = { N, K, OUT_OFF, act, 4u, YS };
                tf_vk_l0_begin(vk);  tf_vk_l0_dispatch(vk,  3,                       ssn2_0, &pcsn, sizeof(pcsn), N, 1, 1); tf_vk_l0_submit_wait(vk);
                tf_vk_l0_begin(vkf); tf_vk_l0_dispatch(vkf, VK_PIPE_P953_GEMV_SN_M2, ssn2_1, &pcsn, sizeof(pcsn), N, 1, 1); tf_vk_l0_submit_wait(vkf);
                eq = (memcmp(py0, py1, (size_t)2 * YS * 2) == 0);
                printf("  p953_gemv_sn_m2 (COAL_X=1,act=%u)   %s\n", act, eq ? "0-BIT PASS" : "FAIL");
                if (!eq) { free(sn_m2_tok0); return 1; }
                memcpy(sn_m2_tok0, py0, (size_t)YS * 2);

                memset(py0, 0, (size_t)YS * 2); memset(py1, 0, (size_t)YS * 2);
                PcQ8 pcm1_sn = { N, K, OUT_OFF, act, 4u };
                tf_vk_l0_begin(vk);  tf_vk_l0_dispatch(vk,  2,                    ssn1_0, &pcm1_sn, sizeof(pcm1_sn), N, 1, 1); tf_vk_l0_submit_wait(vk);
                tf_vk_l0_begin(vkf); tf_vk_l0_dispatch(vkf, VK_PIPE_P953_GEMV_SN, ssn1_1, &pcm1_sn, sizeof(pcm1_sn), N, 1, 1); tf_vk_l0_submit_wait(vkf);
                eq = (memcmp(py0, py1, (size_t)YS * 2) == 0 && memcmp(py0, sn_m2_tok0, (size_t)YS * 2) == 0);
                printf("  p953_gemv_sn (M=1=M2t0,act=%u)     %s\n", act, eq ? "0-BIT PASS" : "FAIL");
                if (!eq) { free(sn_m2_tok0); return 1; }
            }
            free(sn_m2_tok0);

            int32_t sm1_0 = tf_vk_l0_make_set(vk,  0,                 (int32_t[]){ bx0, bw0, bw0, by0 }, 4);
            int32_t sm1_1 = tf_vk_l0_make_set(vkf, VK_PIPE_P953_GEMV, (int32_t[]){ bx1, bw1, bw1, by1 }, 4);
            memset(py0, 0, (size_t)YS * 2); memset(py1, 0, (size_t)YS * 2);
            PcQ8 pcm1 = { N, K, OUT_OFF, 1u, 4u };
            tf_vk_l0_begin(vk);  tf_vk_l0_dispatch(vk,  0,                 sm1_0, &pcm1, sizeof(pcm1), (N + 3u) / 4u, 1, 1); tf_vk_l0_submit_wait(vk);
            tf_vk_l0_begin(vkf); tf_vk_l0_dispatch(vkf, VK_PIPE_P953_GEMV, sm1_1, &pcm1, sizeof(pcm1), (N + 3u) / 4u, 1, 1); tf_vk_l0_submit_wait(vkf);
            eq = (memcmp(py0, py1, (size_t)YS * 2) == 0);
            printf("  p953_gemv (M=1,COAL_X=1)           %s\n", eq ? "0-BIT PASS" : "FAIL");
            if (!eq) return 1;

            /* p953_quant_f32_i8 (COAL_X=1 vs linear) */
            void *pxq0, *pxq1, *pxsc0, *pxsc1, *pxsm0, *pxsm1;
            int32_t bxq0  = tf_vk_l0_alloc(vk,  64u * K, &pxq0);
            int32_t bxq1  = tf_vk_l0_alloc(vkf, 64u * K, &pxq1);
            int32_t bxsc0 = tf_vk_l0_alloc(vk,  64u * (K / 64u) * 4, &pxsc0);
            int32_t bxsc1 = tf_vk_l0_alloc(vkf, 64u * (K / 64u) * 4, &pxsc1);
            int32_t bxsm0 = tf_vk_l0_alloc(vk,  64u * (K / 64u) * 4, &pxsm0);
            int32_t bxsm1 = tf_vk_l0_alloc(vkf, 64u * (K / 64u) * 4, &pxsm1);
            int32_t sq0 = tf_vk_l0_make_set(vk,  18,                         (int32_t[]){ bx0, bxq0, bxsc0, bxsm0 }, 4);
            int32_t sq1 = tf_vk_l0_make_set(vkf, VK_PIPE_P953_QUANT_F32_I8,  (int32_t[]){ bx1, bxq1, bxsc1, bxsm1 }, 4);
            PcP953QuantI8 pcq = { K, 2u, 64u, 0u };
            tf_vk_l0_begin(vk);  tf_vk_l0_dispatch(vk,  18,                        sq0, &pcq, sizeof(pcq), K / 64u, 64u, 1); tf_vk_l0_submit_wait(vk);
            tf_vk_l0_begin(vkf); tf_vk_l0_dispatch(vkf, VK_PIPE_P953_QUANT_F32_I8, sq1, &pcq, sizeof(pcq), K / 64u, 64u, 1); tf_vk_l0_submit_wait(vkf);
            eq = (memcmp(pxq0, pxq1, 64u * K) == 0 && memcmp(pxsc0, pxsc1, 64u * (K / 64u) * 4) == 0);
            printf("  p953_quant_f32_i8 (COAL_X=1)       %s\n", eq ? "0-BIT PASS" : "FAIL");
            if (!eq) return 1;

            /* p2731_rows (COAL_X=1 vs linear) */
            const uint32_t NSPEC = 17u;
            void *pw20, *pw21, *pid0, *pid1;
            int32_t bw20 = tf_vk_l0_alloc(vk,  (size_t)NSPEC * (K / 128u) * 112u, &pw20);
            int32_t bw21 = tf_vk_l0_alloc(vkf, (size_t)NSPEC * (K / 128u) * 112u, &pw21);
            int32_t bid0 = tf_vk_l0_alloc(vk,  NSPEC * 4u, &pid0);
            int32_t bid1 = tf_vk_l0_alloc(vkf, NSPEC * 4u, &pid1);
            float *wf2 = (float *)malloc((size_t)NSPEC * K * sizeof(float));
            gen_p2731_matrix(NSPEC, K, (uint8_t *)pw20, wf2);
            free(wf2);
            memcpy(pw21, pw20, (size_t)NSPEC * (K / 128u) * 112u);
            for (uint32_t s = 0; s < NSPEC; ++s) ((uint32_t *)pid0)[s] = s * 7u + 3u;
            memcpy(pid1, pid0, NSPEC * 4u);
            memset(py0, 0x3C, (size_t)2 * YS * 2); memset(py1, 0x3C, (size_t)2 * YS * 2);
            int32_t sp20 = tf_vk_l0_make_set(vk,  11,                 (int32_t[]){ bx0, bw20, bid0, by0 }, 4);
            int32_t sp21 = tf_vk_l0_make_set(vkf, VK_PIPE_P2731_ROWS, (int32_t[]){ bx1, bw21, bid1, by1 }, 4);
            PcP2731 pc27 = { NSPEC, K, YS, 2u, YS };
            tf_vk_l0_begin(vk);  tf_vk_l0_dispatch(vk,  11,                 sp20, &pc27, sizeof(pc27), (NSPEC + 1u) / 2u, 1, 1); tf_vk_l0_submit_wait(vk);
            tf_vk_l0_begin(vkf); tf_vk_l0_dispatch(vkf, VK_PIPE_P2731_ROWS, sp21, &pc27, sizeof(pc27), (NSPEC + 1u) / 2u, 1, 1); tf_vk_l0_submit_wait(vkf);
            eq = (memcmp(py0, py1, (size_t)2 * YS * 2) == 0);
            printf("  p2731_rows (COAL_X=1)              %s\n", eq ? "0-BIT PASS" : "FAIL");
            if (!eq) return 1;

            /* p953_gemv_m2_lora (8r/WG + COAL B=512 vs 4r/WG + lin, LoRA on & off, N=261) */
            {
                const uint32_t K5 = 512u;
                void *px50, *px51, *pw50, *pw51, *plw0, *plw1, *plh0, *plh1;
                int32_t bx50 = tf_vk_l0_alloc(vk,  (size_t)2 * K5 * 4, &px50);
                int32_t bx51 = tf_vk_l0_alloc(vkf, (size_t)2 * K5 * 4, &px51);
                int32_t bw50 = tf_vk_l0_alloc(vk,  (size_t)N * p953_row_bytes(K5), &pw50);
                int32_t bw51 = tf_vk_l0_alloc(vkf, (size_t)N * p953_row_bytes(K5), &pw51);
                int32_t blw0 = tf_vk_l0_alloc(vk,  (size_t)N * R * 4, &plw0);
                int32_t blw1 = tf_vk_l0_alloc(vkf, (size_t)N * R * 4, &plw1);
                int32_t blh0 = tf_vk_l0_alloc(vk,  (size_t)2 * R * 4, &plh0);
                int32_t blh1 = tf_vk_l0_alloc(vkf, (size_t)2 * R * 4, &plh1);
                float *wf5 = (float *)malloc((size_t)N * K5 * sizeof(float));
                gen_p953_matrix(N, K5, (uint8_t *)pw50, wf5);
                free(wf5);
                memcpy(pw51, pw50, (size_t)N * p953_row_bytes(K5));
                for (size_t i = 0; i < (size_t)2 * K5; ++i) ((float *)px50)[i] = randf(-0.9f, 0.9f);
                for (uint32_t t = 0; t < 2u; ++t) {
                    uint32_t b4 = (t * K5) / 4u;
                    for (uint32_t ch = 0; ch < 16u; ++ch)
                        for (uint32_t kk = 0; kk < 8u; ++kk)
                            memcpy((float *)px51 + (b4 + kk * 16u + ch) * 4u, (float *)px50 + (b4 + ch * 8u + kk) * 4u, 16);
                }
                for (size_t i = 0; i < (size_t)N * R; ++i) ((float *)plw0)[i] = randf(-0.15f, 0.15f);
                for (size_t i = 0; i < (size_t)2 * R; ++i) ((float *)plh0)[i] = randf(-0.4f, 0.4f);
                memcpy(plw1, plw0, (size_t)N * R * 4); memcpy(plh1, plh0, (size_t)2 * R * 4);
                int32_t sdl0 = tf_vk_l0_make_set(vk,  21,                        (int32_t[]){ bx50, bw50, bw50, by0, blw0, blh0 }, 6);
                int32_t sdl1 = tf_vk_l0_make_set(vkf, VK_PIPE_P953_GEMV_M2_LORA, (int32_t[]){ bx51, bw51, bw51, by1, blw1, blh1 }, 6);
                for (int no_lora = 0; no_lora <= 1; ++no_lora) {
                    memset(py0, 0, (size_t)2 * YS * 2); memset(py1, 0, (size_t)2 * YS * 2);
                    PcQ4M2Lora pc = { N, K5, OUT_OFF, 0u, 4u, YS, no_lora ? 0u : R, no_lora ? 0xFFFFFFFFu : 0u, 0u, 0u, N };
                    tf_vk_l0_begin(vk);  tf_vk_l0_dispatch(vk,  21,                        sdl0, &pc, sizeof(pc), (N + 3u) / 4u, 1, 1); tf_vk_l0_submit_wait(vk);
                    tf_vk_l0_begin(vkf); tf_vk_l0_dispatch(vkf, VK_PIPE_P953_GEMV_M2_LORA, sdl1, &pc, sizeof(pc), (N + 7u) / 8u, 1, 1); tf_vk_l0_submit_wait(vkf);
                    eq = (memcmp(py0, py1, (size_t)2 * YS * 2) == 0);
                    printf("  p953_gemv_m2_lora (8r,N261,%s)    %s\n", no_lora ? "off" : "on ", eq ? "0-BIT PASS" : "FAIL");
                    if (!eq) return 1;
                }
            }

            /* shared_gate_up_act_p953{,_m2,_mb,_lora,_m2_lora} (FAST vs baseline, 0-bit exact!) */
            {
                const uint32_t NS = 130u, TMB = 13u;
                void *pxm0, *pxm1, *pwg0, *pwg1, *pwu0, *pwu1, *pym0, *pym1, *plw0, *plw1, *plh0, *plh1;
                int32_t bxm0 = tf_vk_l0_alloc(vk,  (size_t)TMB * K * 4, &pxm0);
                int32_t bxm1 = tf_vk_l0_alloc(vkf, (size_t)TMB * K * 4, &pxm1);
                int32_t bwg0 = tf_vk_l0_alloc(vk,  (size_t)NS * p953_row_bytes(K), &pwg0);
                int32_t bwg1 = tf_vk_l0_alloc(vkf, (size_t)NS * p953_row_bytes(K), &pwg1);
                int32_t bwu0 = tf_vk_l0_alloc(vk,  (size_t)NS * p953_row_bytes(K), &pwu0);
                int32_t bwu1 = tf_vk_l0_alloc(vkf, (size_t)NS * p953_row_bytes(K), &pwu1);
                int32_t bym0 = tf_vk_l0_alloc(vk,  (size_t)TMB * NS * 2, &pym0);
                int32_t bym1 = tf_vk_l0_alloc(vkf, (size_t)TMB * NS * 2, &pym1);
                int32_t blw0 = tf_vk_l0_alloc(vk,  (size_t)2 * NS * R * 4, &plw0);
                int32_t blw1 = tf_vk_l0_alloc(vkf, (size_t)2 * NS * R * 4, &plw1);
                int32_t blh0 = tf_vk_l0_alloc(vk,  (size_t)2 * TMB * R * 4, &plh0);
                int32_t blh1 = tf_vk_l0_alloc(vkf, (size_t)2 * TMB * R * 4, &plh1);
                float *wf_t = (float *)malloc((size_t)NS * K * sizeof(float));
                gen_p953_matrix(NS, K, (uint8_t *)pwg0, wf_t);
                gen_p953_matrix(NS, K, (uint8_t *)pwu0, wf_t);
                free(wf_t);
                memcpy(pwg1, pwg0, (size_t)NS * p953_row_bytes(K));
                memcpy(pwu1, pwu0, (size_t)NS * p953_row_bytes(K));
                for (size_t i = 0; i < (size_t)TMB * K; ++i) ((float *)pxm0)[i] = randf(-0.8f, 0.8f);
                for (uint32_t t = 0; t < TMB; ++t) {
                    uint32_t b4 = (t * K) / 4u;
                    for (uint32_t ch = 0; ch < 64u; ++ch)
                        for (uint32_t kk = 0; kk < 8u; ++kk)
                            memcpy((float *)pxm1 + (b4 + kk * 64u + ch) * 4u, (float *)pxm0 + (b4 + ch * 8u + kk) * 4u, 16);
                }
                for (size_t i = 0; i < (size_t)2 * NS * R; ++i) ((float *)plw0)[i] = randf(-0.15f, 0.15f);
                for (size_t i = 0; i < (size_t)2 * TMB * R; ++i) ((float *)plh0)[i] = randf(-0.5f, 0.5f);
                memcpy(plw1, plw0, (size_t)2 * NS * R * 4); memcpy(plh1, plh0, (size_t)2 * TMB * R * 4);

                /* M=1, M=2, MB, LoRA MB (M=13), M=2 LoRA */
                int32_t sg1_0 = tf_vk_l0_make_set(vk,  8,                              (int32_t[]){ bxm0, bwg0, bwg0, bwu0, bwu0, bym0 }, 6);
                int32_t sg1_1 = tf_vk_l0_make_set(vkf, VK_PIPE_SHARED_GUA_P953,        (int32_t[]){ bxm1, bwg1, bwg1, bwu1, bwu1, bym1 }, 6);
                PcShGua pcg = { NS, K };
                tf_vk_l0_begin(vk);  tf_vk_l0_dispatch(vk,  8,                      sg1_0, &pcg, sizeof(pcg), (NS + 3u) / 4u, 1, 1); tf_vk_l0_submit_wait(vk);
                tf_vk_l0_begin(vkf); tf_vk_l0_dispatch(vkf, VK_PIPE_SHARED_GUA_P953,sg1_1, &pcg, sizeof(pcg), (NS + 3u) / 4u, 1, 1); tf_vk_l0_submit_wait(vkf);
                eq = (memcmp(pym0, pym1, (size_t)NS * 2) == 0);
                printf("  shared_gua_p953 (M=1,COAL_X=1)     %s\n", eq ? "0-BIT PASS" : "FAIL");
                if (!eq) return 1;

                int32_t sg2_0 = tf_vk_l0_make_set(vk,  9,                              (int32_t[]){ bxm0, bwg0, bwg0, bwu0, bwu0, bym0 }, 6);
                int32_t sg2_1 = tf_vk_l0_make_set(vkf, VK_PIPE_SHARED_GUA_P953_M2,     (int32_t[]){ bxm1, bwg1, bwg1, bwu1, bwu1, bym1 }, 6);
                tf_vk_l0_begin(vk);  tf_vk_l0_dispatch(vk,  9,                         sg2_0, &pcg, sizeof(pcg), (NS + 3u) / 4u, 1, 1); tf_vk_l0_submit_wait(vk);
                tf_vk_l0_begin(vkf); tf_vk_l0_dispatch(vkf, VK_PIPE_SHARED_GUA_P953_M2,sg2_1, &pcg, sizeof(pcg), (NS + 3u) / 4u, 1, 1); tf_vk_l0_submit_wait(vkf);
                eq = (memcmp(pym0, pym1, (size_t)2 * NS * 2) == 0);
                printf("  shared_gua_p953_m2 (4xX,COAL_X=1)  %s\n", eq ? "0-BIT PASS" : "FAIL");
                if (!eq) return 1;

                int32_t sgm_0 = tf_vk_l0_make_set(vk,  10,                             (int32_t[]){ bxm0, bwg0, bwg0, bwu0, bwu0, bym0 }, 6);
                int32_t sgm_1 = tf_vk_l0_make_set(vkf, VK_PIPE_SHARED_GUA_P953_MB,     (int32_t[]){ bxm1, bwg1, bwg1, bwu1, bwu1, bym1 }, 6);
                PcShGuaMb pcgm = { NS, K, TMB };
                tf_vk_l0_begin(vk);  tf_vk_l0_dispatch(vk,  10,                        sgm_0, &pcgm, sizeof(pcgm), (NS + 1u) / 2u, (TMB + 3u) / 4u, 1); tf_vk_l0_submit_wait(vk);
                tf_vk_l0_begin(vkf); tf_vk_l0_dispatch(vkf, VK_PIPE_SHARED_GUA_P953_MB,sgm_1, &pcgm, sizeof(pcgm), (NS + 1u) / 2u, (TMB + 7u) / 8u, 1); tf_vk_l0_submit_wait(vkf);
                eq = (memcmp(pym0, pym1, (size_t)TMB * NS * 2) == 0);
                printf("  shared_gua_p953_mb (BM=8,M=13)     %s\n", eq ? "0-BIT PASS" : "FAIL");
                if (!eq) return 1;

                int32_t sgl_0 = tf_vk_l0_make_set(vk,  19,                              (int32_t[]){ bxm0, bwg0, bwg0, bwu0, bwu0, bym0, blw0, blh0 }, 8);
                int32_t sgl_1 = tf_vk_l0_make_set(vkf, VK_PIPE_SHARED_GUA_P953_LORA,    (int32_t[]){ bxm1, bwg1, bwg1, bwu1, bwu1, bym1, blw1, blh1 }, 8);
                PcShGuaLora pcgl = { NS, K, TMB, R | (R << 16u), 0u, NS * R, 0u, TMB * R };
                tf_vk_l0_begin(vk);  tf_vk_l0_dispatch(vk,  19,                           sgl_0, &pcgl, sizeof(pcgl), (NS + 1u) / 2u, (TMB + 3u) / 4u, 1); tf_vk_l0_submit_wait(vk);
                tf_vk_l0_begin(vkf); tf_vk_l0_dispatch(vkf, VK_PIPE_SHARED_GUA_P953_LORA, sgl_1, &pcgl, sizeof(pcgl), (NS + 1u) / 2u, (TMB + 7u) / 8u, 1); tf_vk_l0_submit_wait(vkf);
                eq = (memcmp(pym0, pym1, (size_t)TMB * NS * 2) == 0);
                printf("  shared_gua_p953_lora (BM=8,M=13)   %s\n", eq ? "0-BIT PASS" : "FAIL");
                if (!eq) return 1;

                int32_t sgl2_0 = tf_vk_l0_make_set(vk,  22,                              (int32_t[]){ bxm0, bwg0, bwg0, bwu0, bwu0, bym0, blw0, blh0 }, 8);
                int32_t sgl2_1 = tf_vk_l0_make_set(vkf, VK_PIPE_SHARED_GUA_P953_M2_LORA, (int32_t[]){ bxm1, bwg1, bwg1, bwu1, bwu1, bym1, blw1, blh1 }, 8);
                PcShGuaLora pcgl2 = { NS, K, 2u, R | (R << 16u), 0u, NS * R, 0u, TMB * R };
                tf_vk_l0_begin(vk);  tf_vk_l0_dispatch(vk,  22,                              sgl2_0, &pcgl2, sizeof(pcgl2), (NS + 3u) / 4u, 1, 1); tf_vk_l0_submit_wait(vk);
                tf_vk_l0_begin(vkf); tf_vk_l0_dispatch(vkf, VK_PIPE_SHARED_GUA_P953_M2_LORA, sgl2_1, &pcgl2, sizeof(pcgl2), (NS + 3u) / 4u, 1, 1); tf_vk_l0_submit_wait(vkf);
                eq = (memcmp(pym0, pym1, (size_t)2 * NS * 2) == 0);
                printf("  shared_gua_p953_m2_lora (4xX,COAL) %s\n", eq ? "0-BIT PASS" : "FAIL");
                if (!eq) return 1;
            }

            /* hc_up_mix_p953_m2 (COAL_X=1) + hc_up_mix_p953_m2_sg64 (live on sg64 GPU, or 64-lane exact sim on sg32) */
            {
                const uint32_t D = 260u, S = 4u, K2 = 256u;
                void *plw_in, *psgn, *pxl, *pxc, *pwu0, *pwu1, *pn0, *pn1, *pyu0, *pyu1, *pyu2;
                int32_t blow = tf_vk_l0_alloc(vkf, 2u * K2 * 2, &plw_in);
                int32_t bsgn = tf_vk_l0_alloc(vkf, K2, &psgn);
                int32_t bxl0 = tf_vk_l0_alloc(vk,  2u * K2 * 4, &pxl);
                int32_t bxc1 = tf_vk_l0_alloc(vkf, 2u * K2 * 4, &pxc);
                int32_t bwu0 = tf_vk_l0_alloc(vk,  (size_t)D * S * p953_row_bytes(K2), &pwu0);
                int32_t bwu1 = tf_vk_l0_alloc(vkf, (size_t)D * S * p953_row_bytes(K2), &pwu1);
                int32_t bn0  = tf_vk_l0_alloc(vk,  2u * S * D * 2, &pn0);
                int32_t bn1  = tf_vk_l0_alloc(vkf, 2u * S * D * 2, &pn1);
                int32_t byu0 = tf_vk_l0_alloc(vk,  2u * D * 2, &pyu0);
                int32_t byu1 = tf_vk_l0_alloc(vkf, 2u * D * 2, &pyu1);
                int32_t byu2 = tf_vk_l0_alloc(vkf, 2u * D * 2, &pyu2);
                for (size_t i = 0; i < 2u * K2; ++i) ((uint16_t *)plw_in)[i] = f32_to_bf16(randf(-1.2f, 1.2f));
                for (uint32_t i = 0; i < K2; ++i) ((int8_t *)psgn)[i] = (xorshift32() & 1u) ? 1 : -1;
                float *wf = (float *)malloc((size_t)D * S * K2 * sizeof(float));
                gen_p953_matrix(D * S, K2, (uint8_t *)pwu0, wf);
                free(wf);
                memcpy(pwu1, pwu0, (size_t)D * S * p953_row_bytes(K2));
                for (size_t i = 0; i < 2u * S * D; ++i) ((uint16_t *)pn0)[i] = f32_to_bf16(randf(-1.0f, 1.0f));
                memcpy(pn1, pn0, 2u * S * D * 2);

                /* Rotate via GPU ts_rot_bf16_coal -> bxc1, unswizzle -> bxl0 */
                int32_t srot = tf_vk_l0_make_set(vkf, VK_PIPE_TS_ROT_BF16_COAL, (int32_t[]){ blow, bsgn, bxc1 }, 3);
                PcTsRot pcr = { K2, 256u, 0.0625f };
                tf_vk_l0_begin(vkf); tf_vk_l0_dispatch(vkf, VK_PIPE_TS_ROT_BF16_COAL, srot, &pcr, sizeof(pcr), 1, 2, 1); tf_vk_l0_submit_wait(vkf);
                for (uint32_t t = 0; t < 2u; ++t) {
                    uint32_t b4 = (t * K2) / 4u;
                    for (uint32_t ch = 0; ch < 8u; ++ch)
                        for (uint32_t kk = 0; kk < 8u; ++kk)
                            memcpy((float *)pxl + (b4 + ch * 8u + kk) * 4u, (float *)pxc + (b4 + kk * 8u + ch) * 4u, 16);
                }
                int32_t su0 = tf_vk_l0_make_set(vk,  6,                         (int32_t[]){ bxl0, bwu0, bwu0, bn0, byu0 }, 5);
                int32_t su1 = tf_vk_l0_make_set(vkf, VK_PIPE_HC_UP_MIX_P953_M2, (int32_t[]){ bxc1, bwu1, bwu1, bn1, byu1 }, 5);
                PcUpMix pcu = { D, S, K2 };
                tf_vk_l0_begin(vk);  tf_vk_l0_dispatch(vk,  6,                         su0, &pcu, sizeof(pcu), (D + 7u) / 8u, 1, 1); tf_vk_l0_submit_wait(vk);
                tf_vk_l0_begin(vkf); tf_vk_l0_dispatch(vkf, VK_PIPE_HC_UP_MIX_P953_M2, su1, &pcu, sizeof(pcu), (D + 7u) / 8u, 1, 1); tf_vk_l0_submit_wait(vkf);
                eq = (memcmp(pyu0, pyu1, 2u * D * 2) == 0);
                printf("  hc_up_mix_p953_m2 (COAL_X=1)       %s\n", eq ? "0-BIT PASS" : "FAIL");
                if (!eq) return 1;

                if (has_sg64) {
                    int32_t su2 = tf_vk_l0_make_set(vkf, VK_PIPE_HC_UP_MIX_P953_M2_SG64, (int32_t[]){ blow, bwu1, bwu1, bn1, bsgn, byu2 }, 6);
                    tf_vk_l0_begin(vkf); tf_vk_l0_dispatch(vkf, VK_PIPE_HC_UP_MIX_P953_M2_SG64, su2, &pcu, sizeof(pcu), (D + 7u) / 8u, 1, 1); tf_vk_l0_submit_wait(vkf);
                    eq = (memcmp(pyu0, pyu2, 2u * D * 2) == 0);
                    printf("  hc_up_mix_p953_m2_sg64 (live GPU)  %s\n", eq ? "0-BIT PASS" : "FAIL");
                    if (!eq) return 1;
                } else {
                    /* Exact 64-lane FWHT256 + shuffle indexing verification against GPU ts_rot_bf16 output */
                    float sim[2][64][4];
                    const uint16_t *lh = (const uint16_t *)plw_in;
                    const uint32_t *sg4 = (const uint32_t *)psgn;
                    for (uint32_t t = 0; t < 2u; ++t) {
                        for (uint32_t tid = 0; tid < 64u; ++tid) {
                            uint32_t sg = sg4[tid];
                            uint32_t u0 = ((uint32_t)lh[t * K2 + tid * 4u + 0u] << 16u) ^ ((sg & 0x80u) << 24u);
                            uint32_t u1 = ((uint32_t)lh[t * K2 + tid * 4u + 1u] << 16u) ^ ((sg & 0x8000u) << 16u);
                            uint32_t u2 = ((uint32_t)lh[t * K2 + tid * 4u + 2u] << 16u) ^ ((sg & 0x800000u) << 8u);
                            uint32_t u3 = ((uint32_t)lh[t * K2 + tid * 4u + 3u] << 16u) ^ (sg & 0x80000000u);
                            float v0, v1, v2, v3;
                            memcpy(&v0, &u0, 4); memcpy(&v1, &u1, 4); memcpy(&v2, &u2, 4); memcpy(&v3, &u3, 4);
                            float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
                            sim[t][tid][0] = a0 + a2; sim[t][tid][1] = a1 + a3;
                            sim[t][tid][2] = a0 - a2; sim[t][tid][3] = a1 - a3;
                        }
                        for (uint32_t s = 1u; s <= 32u; s <<= 1u) {
                            float next[64][4];
                            for (uint32_t tid = 0; tid < 64u; ++tid) {
                                uint32_t p = tid ^ s;
                                for (int k = 0; k < 4; ++k)
                                    next[tid][k] = ((tid & s) == 0u) ? (sim[t][tid][k] + sim[t][p][k]) : (sim[t][p][k] - sim[t][tid][k]);
                            }
                            memcpy(sim[t], next, sizeof(next));
                        }
                        for (uint32_t tid = 0; tid < 64u; ++tid)
                            for (int k = 0; k < 4; ++k) sim[t][tid][k] *= 0.0625f;
                    }
                    size_t sdiff = 0;
                    for (uint32_t t = 0; t < 2u; ++t)
                        for (uint32_t lane8 = 0; lane8 < 8u; ++lane8)
                            for (uint32_t kk = 0; kk < 8u; ++kk)
                                if (memcmp(sim[t][lane8 * 8u + kk], (const float *)pxl + (t * 64u + lane8 * 8u + kk) * 4u, 16) != 0) sdiff++;
                    printf("  hc_up_mix_p953_m2_sg64 (64L sim)   bit_diffs=%-4zu %s\n", sdiff, sdiff == 0 ? "0-BIT PASS" : "FAIL");
                    if (sdiff != 0) return 1;
                }
            }
        }
        tf_vk_l0_close(vkf);

        /* 11f. BF16 LoRA + P953_FAST=1 (SPEC_FLAGS=3 vs SPEC_FLAGS=1, 0-bit exact!) */
        {
            TfVkSpv spvs_lb[VK_PIPE_COUNT];
            memset(spvs_lb, 0, sizeof(spvs_lb));
            spvs_lb[VK_PIPE_HC_WB_NORM_ROT_LORA]      = spvs[20];
            spvs_lb[VK_PIPE_P953_GEMV_M2_LORA]        = spvs[21];
            spvs_lb[VK_PIPE_SHARED_GUA_P953_LORA]     = spvs[19];
            spvs_lb[VK_PIPE_SHARED_GUA_P953_M2_LORA]  = spvs[22];
            void *vk0 = tf_vk_l0_open_ephemeral(spvs_lb, VK_PIPE_COUNT);
            void *vk1 = tf_vk_l0_open_ephemeral(spvs_lb, VK_PIPE_COUNT);
            if (!vk0 || !vk1) return 1;
            const uint32_t lps[4] = {
                VK_PIPE_HC_WB_NORM_ROT_LORA, VK_PIPE_P953_GEMV_M2_LORA,
                VK_PIPE_SHARED_GUA_P953_LORA, VK_PIPE_SHARED_GUA_P953_M2_LORA
            };
            for (int i = 0; i < 4; ++i) {
                if (tf_vk_l0_compile_pipe_spec_u32(vk0, lps[i], 1u) != 0 ||
                    tf_vk_l0_compile_pipe_spec_u32(vk1, lps[i], 3u) != 0) return 1;
            }
            const uint32_t N = 130u, K5 = 512u, K2 = 2048u, R = 16u, T = 9u;
            /* p953_gemv_m2_lora BF16 (8r + COAL B=512 vs 4r + lin) */
            void *px0, *px1, *pw0, *pw1, *py0, *py1, *plw0, *plw1, *plh0, *plh1;
            int32_t bx0  = tf_vk_l0_alloc(vk0, 2u * K5 * 4, &px0);
            int32_t bx1  = tf_vk_l0_alloc(vk1, 2u * K5 * 4, &px1);
            int32_t bw0  = tf_vk_l0_alloc(vk0, (size_t)N * p953_row_bytes(K5), &pw0);
            int32_t bw1  = tf_vk_l0_alloc(vk1, (size_t)N * p953_row_bytes(K5), &pw1);
            int32_t by0  = tf_vk_l0_alloc(vk0, 2u * N * 2, &py0);
            int32_t by1  = tf_vk_l0_alloc(vk1, 2u * N * 2, &py1);
            int32_t blw0 = tf_vk_l0_alloc(vk0, (size_t)N * R * 2, &plw0);
            int32_t blw1 = tf_vk_l0_alloc(vk1, (size_t)N * R * 2, &plw1);
            int32_t blh0 = tf_vk_l0_alloc(vk0, 2u * R * 4, &plh0);
            int32_t blh1 = tf_vk_l0_alloc(vk1, 2u * R * 4, &plh1);
            float *wf = (float *)malloc((size_t)N * K5 * sizeof(float));
            gen_p953_matrix(N, K5, (uint8_t *)pw0, wf);
            free(wf);
            memcpy(pw1, pw0, (size_t)N * p953_row_bytes(K5));
            for (size_t i = 0; i < 2u * K5; ++i) ((float *)px0)[i] = randf(-0.8f, 0.8f);
            for (uint32_t t = 0; t < 2u; ++t) {
                uint32_t b4 = (t * K5) / 4u;
                for (uint32_t ch = 0; ch < 16u; ++ch)
                    for (uint32_t kk = 0; kk < 8u; ++kk)
                        memcpy((float *)px1 + (b4 + kk * 16u + ch) * 4u, (float *)px0 + (b4 + ch * 8u + kk) * 4u, 16);
            }
            for (size_t i = 0; i < (size_t)N * R; ++i) ((uint16_t *)plw0)[i] = f32_to_bf16(randf(-0.15f, 0.15f));
            for (size_t i = 0; i < 2u * R; ++i) ((float *)plh0)[i] = randf(-0.4f, 0.4f);
            memcpy(plw1, plw0, (size_t)N * R * 2); memcpy(plh1, plh0, 2u * R * 4);
            int32_t s0 = tf_vk_l0_make_set(vk0, VK_PIPE_P953_GEMV_M2_LORA, (int32_t[]){ bx0, bw0, bw0, by0, blw0, blh0 }, 6);
            int32_t s1 = tf_vk_l0_make_set(vk1, VK_PIPE_P953_GEMV_M2_LORA, (int32_t[]){ bx1, bw1, bw1, by1, blw1, blh1 }, 6);
            PcQ4M2Lora pc = { N, K5, 0u, 0u, 4u, N, R, 0u, 0u, 0u, N };
            tf_vk_l0_begin(vk0); tf_vk_l0_dispatch(vk0, VK_PIPE_P953_GEMV_M2_LORA, s0, &pc, sizeof(pc), (N + 3u) / 4u, 1, 1); tf_vk_l0_submit_wait(vk0);
            tf_vk_l0_begin(vk1); tf_vk_l0_dispatch(vk1, VK_PIPE_P953_GEMV_M2_LORA, s1, &pc, sizeof(pc), (N + 7u) / 8u, 1, 1); tf_vk_l0_submit_wait(vk1);
            int eq = (memcmp(py0, py1, 2u * N * 2) == 0);
            printf("  p953_gemv_m2_lora (bf16,SPEC=3)    %s\n", eq ? "0-BIT PASS" : "FAIL");
            if (!eq) return 1;

            /* shared_gua_p953_lora (BM=8, T=9, BF16) + shared_gua_p953_m2_lora (4xX, BF16) */
            void *pxg0, *pxg1, *pwg0, *pwg1, *pwu0, *pwu1, *pyg0, *pyg1, *plwg0, *plwg1, *plhg0, *plhg1;
            int32_t bxg0  = tf_vk_l0_alloc(vk0, (size_t)T * K2 * 4, &pxg0);
            int32_t bxg1  = tf_vk_l0_alloc(vk1, (size_t)T * K2 * 4, &pxg1);
            int32_t bwg0  = tf_vk_l0_alloc(vk0, (size_t)N * p953_row_bytes(K2), &pwg0);
            int32_t bwg1  = tf_vk_l0_alloc(vk1, (size_t)N * p953_row_bytes(K2), &pwg1);
            int32_t bwu0  = tf_vk_l0_alloc(vk0, (size_t)N * p953_row_bytes(K2), &pwu0);
            int32_t bwu1  = tf_vk_l0_alloc(vk1, (size_t)N * p953_row_bytes(K2), &pwu1);
            int32_t byg0  = tf_vk_l0_alloc(vk0, (size_t)T * N * 2, &pyg0);
            int32_t byg1  = tf_vk_l0_alloc(vk1, (size_t)T * N * 2, &pyg1);
            int32_t blwg0 = tf_vk_l0_alloc(vk0, (size_t)2 * N * R * 2, &plwg0);
            int32_t blwg1 = tf_vk_l0_alloc(vk1, (size_t)2 * N * R * 2, &plwg1);
            int32_t blhg0 = tf_vk_l0_alloc(vk0, (size_t)2 * T * R * 4, &plhg0);
            int32_t blhg1 = tf_vk_l0_alloc(vk1, (size_t)2 * T * R * 4, &plhg1);
            float *wft = (float *)malloc((size_t)N * K2 * sizeof(float));
            gen_p953_matrix(N, K2, (uint8_t *)pwg0, wft);
            gen_p953_matrix(N, K2, (uint8_t *)pwu0, wft);
            free(wft);
            memcpy(pwg1, pwg0, (size_t)N * p953_row_bytes(K2));
            memcpy(pwu1, pwu0, (size_t)N * p953_row_bytes(K2));
            for (size_t i = 0; i < (size_t)T * K2; ++i) ((float *)pxg0)[i] = randf(-0.8f, 0.8f);
            for (uint32_t t = 0; t < T; ++t) {
                uint32_t b4 = (t * K2) / 4u;
                for (uint32_t ch = 0; ch < 64u; ++ch)
                    for (uint32_t kk = 0; kk < 8u; ++kk)
                        memcpy((float *)pxg1 + (b4 + kk * 64u + ch) * 4u, (float *)pxg0 + (b4 + ch * 8u + kk) * 4u, 16);
            }
            for (size_t i = 0; i < (size_t)2 * N * R; ++i) ((uint16_t *)plwg0)[i] = f32_to_bf16(randf(-0.15f, 0.15f));
            for (size_t i = 0; i < (size_t)2 * T * R; ++i) ((float *)plhg0)[i] = randf(-0.4f, 0.4f);
            memcpy(plwg1, plwg0, (size_t)2 * N * R * 2); memcpy(plhg1, plhg0, (size_t)2 * T * R * 4);
            int32_t sg0 = tf_vk_l0_make_set(vk0, VK_PIPE_SHARED_GUA_P953_LORA, (int32_t[]){ bxg0, bwg0, bwg0, bwu0, bwu0, byg0, blwg0, blhg0 }, 8);
            int32_t sg1 = tf_vk_l0_make_set(vk1, VK_PIPE_SHARED_GUA_P953_LORA, (int32_t[]){ bxg1, bwg1, bwg1, bwu1, bwu1, byg1, blwg1, blhg1 }, 8);
            PcShGuaLora pcg = { N, K2, T, R | (R << 16u), 0u, N * R, 0u, T * R };
            tf_vk_l0_begin(vk0); tf_vk_l0_dispatch(vk0, VK_PIPE_SHARED_GUA_P953_LORA, sg0, &pcg, sizeof(pcg), (N + 1u) / 2u, (T + 3u) / 4u, 1); tf_vk_l0_submit_wait(vk0);
            tf_vk_l0_begin(vk1); tf_vk_l0_dispatch(vk1, VK_PIPE_SHARED_GUA_P953_LORA, sg1, &pcg, sizeof(pcg), (N + 1u) / 2u, (T + 7u) / 8u, 1); tf_vk_l0_submit_wait(vk1);
            eq = (memcmp(pyg0, pyg1, (size_t)T * N * 2) == 0);
            printf("  shared_gua_p953_lora (bf16,SPEC=3) %s\n", eq ? "0-BIT PASS" : "FAIL");
            if (!eq) return 1;

            int32_t sm0 = tf_vk_l0_make_set(vk0, VK_PIPE_SHARED_GUA_P953_M2_LORA, (int32_t[]){ bxg0, bwg0, bwg0, bwu0, bwu0, byg0, blwg0, blhg0 }, 8);
            int32_t sm1 = tf_vk_l0_make_set(vk1, VK_PIPE_SHARED_GUA_P953_M2_LORA, (int32_t[]){ bxg1, bwg1, bwg1, bwu1, bwu1, byg1, blwg1, blhg1 }, 8);
            PcShGuaLora pcm = { N, K2, 2u, R | (R << 16u), 0u, N * R, 0u, T * R };
            tf_vk_l0_begin(vk0); tf_vk_l0_dispatch(vk0, VK_PIPE_SHARED_GUA_P953_M2_LORA, sm0, &pcm, sizeof(pcm), (N + 3u) / 4u, 1, 1); tf_vk_l0_submit_wait(vk0);
            tf_vk_l0_begin(vk1); tf_vk_l0_dispatch(vk1, VK_PIPE_SHARED_GUA_P953_M2_LORA, sm1, &pcm, sizeof(pcm), (N + 3u) / 4u, 1, 1); tf_vk_l0_submit_wait(vk1);
            eq = (memcmp(pyg0, pyg1, (size_t)2 * N * 2) == 0);
            printf("  shared_gua_p953_m2_lora (bf16,S=3) %s\n", eq ? "0-BIT PASS" : "FAIL");
            if (!eq) return 1;

            tf_vk_l0_close(vk0);
            tf_vk_l0_close(vk1);
        }
        free(w_rot_coal);
        free(w_up_sg64);
    }

    tf_vk_l0_close(vk);
    printf("=== ALL 22 DENSE TERNARY + COOP-BODY + M2 FUSED LORA + FAST/COAL KERNELS + 3 ROTATION SIZES PASSED ===\n");
    return 0;
}
