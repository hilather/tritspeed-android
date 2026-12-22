/* Host Vulkan differential test for all 12 dense ternary (P953 + P2731) shaders and ts_rot_bf16
 * (B=256, 512, 2048). Verifies every kernel against exact CPU references across M=1, M=2, M=3, M=5, M=7,
 * act_mode=0/1, non-zero out_offset/tok_off, stream-interleaved HC up-mix, shared-expert SwiGLU,
 * P2731 scattered special head rows + max_row shortlist clipping, and end-to-end Hadamard rotation identity.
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

/* Fill N x K P953 weights into `dst` (bytes) and also emit decoded float weights into `w_f32` [N * K]. */
static void gen_p953_matrix(uint32_t N, uint32_t K, uint8_t *dst, float *w_f32) {
    uint32_t nb = K / 128u;
    for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t blk = 0; blk < nb; ++blk) {
            uint16_t s_f16;
            if ((blk & 1u) == 0u) {
                s_f16 = f32_to_f16(randf(0.005f, 0.04f));
            } else {
                const uint8_t *prev = dst + ((size_t)r * nb + (blk - 1u)) * 84u;
                s_f16 = (uint16_t)prev[26] | ((uint16_t)prev[27] << 8);
            }
            float sf = f16_to_f32(s_f16);
            uint8_t t0[128], t1[128], t2[128];
            for (int i = 0; i < 128; ++i) {
                t0[i] = (uint8_t)(xorshift32() % 3u);
                t1[i] = (uint8_t)(xorshift32() % 3u);
                t2[i] = (uint8_t)(xorshift32() % 3u);
                int lv = 9 * ((int)t0[i] - 1) + 5 * ((int)t1[i] - 1) + 3 * ((int)t2[i] - 1);
                w_f32[(size_t)r * K + blk * 128u + i] = (float)lv * sf;
            }
            uint8_t *out = dst + ((size_t)r * nb + blk) * 84u;
            encode_ptq_plane128(t0, s_f16, out + 0);
            encode_ptq_plane128(t1, 0, out + 28);
            encode_ptq_plane128(t2, 0, out + 56);
        }
    }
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

static void check_bf16_vec(const char *label, const uint16_t *gpu, const uint16_t *cpu, size_t n, int max_allow_ulp) {
    int max_ulp = 0;
    size_t diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        int d = bf16_ulp_diff(gpu[i], cpu[i]);
        if (d > 0) diffs++;
        if (d > max_ulp) max_ulp = d;
    }
    printf("  %-28s n=%-5zu diffs=%-4zu max_bf16_ulp=%d %s\n",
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
    const char *names[13] = {
        "engine/vulkan_m1/shaders/spv/p953_gemv.spv",
        "engine/vulkan_m1/shaders/spv/p953_gemv_m2.spv",
        "engine/vulkan_m1/shaders/spv/p953_gemv_sn.spv",
        "engine/vulkan_m1/shaders/spv/p953_gemv_sn_m2.spv",
        "engine/vulkan_m1/shaders/spv/p953_gemv_mb.spv",
        "engine/vulkan_m1/shaders/spv/hc_up_mix_p953.spv",
        "engine/vulkan_m1/shaders/spv/hc_up_mix_p953_m2.spv",
        "engine/vulkan_m1/shaders/spv/hc_up_mix_p953_mb.spv",
        "engine/vulkan_m1/shaders/spv/shared_gate_up_act_p953.spv",
        "engine/vulkan_m1/shaders/spv/shared_gate_up_act_p953_m2.spv",
        "engine/vulkan_m1/shaders/spv/shared_gate_up_act_p953_mb.spv",
        "engine/vulkan_m1/shaders/spv/p2731_rows.spv",
        "engine/vulkan_m1/shaders/spv/ts_rot_bf16.spv",
    };
    const uint32_t binds[13] = { 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 3 };
    const uint32_t pcs[13] = {
        sizeof(PcQ8), sizeof(PcQ8M2), sizeof(PcQ8), sizeof(PcQ8M2), sizeof(PcMb),
        sizeof(PcUpMix), sizeof(PcUpMix), sizeof(PcUpMixMb),
        sizeof(PcShGua), sizeof(PcShGua), sizeof(PcShGuaMb),
        sizeof(PcP2731), sizeof(PcTsRot),
    };
    TfVkSpv spvs[13];
    for (int i = 0; i < 13; ++i) {
        size_t len = 0;
        uint32_t *w = load_spv(names[i], &len);
        if (!w) return 1;
        spvs[i] = (TfVkSpv){ w, len, binds[i], pcs[i] };
    }
    void *vk = tf_vk_l0_open(spvs, 13);
    if (!vk) { fprintf(stderr, "tf_vk_l0_open failed\n"); return 1; }

    printf("=== Piece 1: Dense Ternary Kernels Differential Test ===\n");

    /* 1. Test p953_gemv, p953_gemv_m2, p953_gemv_sn, p953_gemv_sn_m2, p953_gemv_mb */
    {
        const uint32_t N = 260, K = 512, MAX_T = 7, Y_STRIDE = 300, OUT_OFF = 12;
        void *px, *pw, *py;
        int32_t bx = tf_vk_l0_alloc(vk, MAX_T * K * 4, &px);
        int32_t bw = tf_vk_l0_alloc(vk, (size_t)N * (K / 128) * 84, &pw);
        int32_t by = tf_vk_l0_alloc(vk, MAX_T * Y_STRIDE * 2, &py);
        float *xf = (float *)px;
        for (size_t i = 0; i < MAX_T * K; ++i) xf[i] = randf(-1.2f, 1.2f);
        float *wf = (float *)malloc((size_t)N * K * sizeof(float));
        gen_p953_matrix(N, K, (uint8_t *)pw, wf);

        int32_t b3[3] = { bx, bw, by };
        int32_t s_m1 = tf_vk_l0_make_set(vk, 0, b3, 3);
        int32_t s_m2 = tf_vk_l0_make_set(vk, 1, b3, 3);
        int32_t s_sn1 = tf_vk_l0_make_set(vk, 2, b3, 3);
        int32_t s_sn2 = tf_vk_l0_make_set(vk, 3, b3, 3);
        int32_t s_mb = tf_vk_l0_make_set(vk, 4, b3, 3);

        uint16_t *y_ref = (uint16_t *)calloc(MAX_T * Y_STRIDE, 2);
        uint16_t *y_gpu = (uint16_t *)py;

        for (uint32_t act = 0; act <= 1; ++act) {
            for (uint32_t t = 0; t < MAX_T; ++t) {
                for (uint32_t r = 0; r < N; ++r) {
                    double acc = 0.0;
                    for (uint32_t c = 0; c < K; ++c) acc += (double)wf[(size_t)r * K + c] * (double)xf[(size_t)t * K + c];
                    uint16_t res = f32_to_bf16((float)acc);
                    if (act == 1) res = f32_to_bf16(tf_silu(cut_bf16(bf16_to_f32(res) / 4.0f)));
                    y_ref[t * Y_STRIDE + OUT_OFF + r] = res;
                }
            }
            /* M=1 */
            memset(py, 0, MAX_T * Y_STRIDE * 2);
            PcQ8 pc1 = { N, K, OUT_OFF, act, 4 };
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, 0, s_m1, &pc1, sizeof(pc1), (N + 7) / 8, 1, 1);
            tf_vk_l0_submit_wait(vk);
            check_bf16_vec(act ? "p953_gemv(act=1)" : "p953_gemv(act=0)", y_gpu + OUT_OFF, y_ref + OUT_OFF, N, 1);

            /* M=1 SN */
            memset(py, 0, MAX_T * Y_STRIDE * 2);
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, 2, s_sn1, &pc1, sizeof(pc1), N, 1, 1);
            tf_vk_l0_submit_wait(vk);
            check_bf16_vec(act ? "p953_gemv_sn(act=1)" : "p953_gemv_sn(act=0)", y_gpu + OUT_OFF, y_ref + OUT_OFF, N, 1);

            /* M=2 */
            memset(py, 0, MAX_T * Y_STRIDE * 2);
            PcQ8M2 pc2 = { N, K, OUT_OFF, act, 4, Y_STRIDE };
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, 1, s_m2, &pc2, sizeof(pc2), (N + 7) / 8, 1, 1);
            tf_vk_l0_submit_wait(vk);
            check_bf16_vec(act ? "p953_gemv_m2(act=1)" : "p953_gemv_m2(act=0)", y_gpu, y_ref, 2 * Y_STRIDE, 1);

            /* M=2 SN */
            memset(py, 0, MAX_T * Y_STRIDE * 2);
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, 3, s_sn2, &pc2, sizeof(pc2), N, 1, 1);
            tf_vk_l0_submit_wait(vk);
            check_bf16_vec(act ? "p953_gemv_sn_m2(act=1)" : "p953_gemv_sn_m2(act=0)", y_gpu, y_ref, 2 * Y_STRIDE, 1);

            /* MB with tok_off=2, n_tok=5 (covers full tile of 4 + partial tile of 1!) */
            memset(py, 0, MAX_T * Y_STRIDE * 2);
            PcMb pcmb = { N, K, OUT_OFF, act, 4, Y_STRIDE, 5, 2 };
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, 4, s_mb, &pcmb, sizeof(pcmb), (N + 3) / 4, (5 + 3) / 4, 1);
            tf_vk_l0_submit_wait(vk);
            check_bf16_vec(act ? "p953_gemv_mb(act=1,off2,n5)" : "p953_gemv_mb(act=0,off2,n5)",
                           y_gpu + 2 * Y_STRIDE, y_ref + 2 * Y_STRIDE, 5 * Y_STRIDE, 1);
        }
        free(wf);
        free(y_ref);
    }

    /* 2. Test hc_up_mix_p953 (M=1, M=2, MB) with stream-interleaved weights */
    {
        const uint32_t HID = 128, S = 4, K = 256, MAX_T = 7;
        void *plow, *pw, *pnorm, *pmix;
        int32_t blow = tf_vk_l0_alloc(vk, MAX_T * K * 4, &plow);
        int32_t bw = tf_vk_l0_alloc(vk, (size_t)HID * S * (K / 128) * 84, &pw);
        int32_t bnorm = tf_vk_l0_alloc(vk, MAX_T * S * HID * 2, &pnorm);
        int32_t bmix = tf_vk_l0_alloc(vk, MAX_T * HID * 2, &pmix);

        float *lowf = (float *)plow;
        for (size_t i = 0; i < MAX_T * K; ++i) lowf[i] = randf(-1.0f, 1.0f);
        uint16_t *normh = (uint16_t *)pnorm;
        for (size_t i = 0; i < MAX_T * S * HID; ++i) normh[i] = f32_to_bf16(randf(-2.0f, 2.0f));
        float *wf = (float *)malloc((size_t)HID * S * K * sizeof(float));
        gen_p953_matrix(HID * S, K, (uint8_t *)pw, wf); /* already stream-interleaved row r = j*4 + s */

        uint16_t *mix_ref = (uint16_t *)calloc(MAX_T * HID, 2);
        for (uint32_t t = 0; t < MAX_T; ++t) {
            for (uint32_t j = 0; j < HID; ++j) {
                float acc = 0.0f;
                for (uint32_t s = 0; s < S; ++s) {
                    double dot = 0.0;
                    uint32_t r = j * S + s;
                    for (uint32_t c = 0; c < K; ++c) dot += (double)wf[(size_t)r * K + c] * (double)lowf[(size_t)t * K + c];
                    float gate = cut_bf16(tf_sigmoid(bf16_to_f32(f32_to_bf16((float)dot))));
                    acc += cut_bf16(gate * bf16_to_f32(normh[t * S * HID + s * HID + j]));
                }
                mix_ref[t * HID + j] = f32_to_bf16(acc / (float)S);
            }
        }

        int32_t b4[4] = { blow, bw, bnorm, bmix };
        int32_t s1 = tf_vk_l0_make_set(vk, 5, b4, 4);
        int32_t s2 = tf_vk_l0_make_set(vk, 6, b4, 4);
        int32_t smb = tf_vk_l0_make_set(vk, 7, b4, 4);
        uint16_t *mix_gpu = (uint16_t *)pmix;

        PcUpMix pc = { HID, S, K };
        memset(pmix, 0, MAX_T * HID * 2);
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 5, s1, &pc, sizeof(pc), (HID + 1) / 2, 1, 1);
        tf_vk_l0_submit_wait(vk);
        check_bf16_vec("hc_up_mix_p953 (M=1)", mix_gpu, mix_ref, HID, 1);

        memset(pmix, 0, MAX_T * HID * 2);
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 6, s2, &pc, sizeof(pc), (HID + 1) / 2, 1, 1);
        tf_vk_l0_submit_wait(vk);
        check_bf16_vec("hc_up_mix_p953_m2 (M=2)", mix_gpu, mix_ref, 2 * HID, 1);

        memset(pmix, 0, MAX_T * HID * 2);
        PcUpMixMb pcmb = { HID, S, K, 6, 1 };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 7, smb, &pcmb, sizeof(pcmb), (HID + 1) / 2, (6 + 3) / 4, 1);
        tf_vk_l0_submit_wait(vk);
        check_bf16_vec("hc_up_mix_p953_mb (off1,n6)", mix_gpu + HID, mix_ref + HID, 6 * HID, 1);

        free(wf);
        free(mix_ref);
    }

    /* 3. Test shared_gate_up_act_p953 (M=1, M=2, MB) */
    {
        const uint32_t N = 130, K = 512, MAX_T = 7;
        void *px, *pwg, *pwu, *py;
        int32_t bx = tf_vk_l0_alloc(vk, MAX_T * K * 4, &px);
        int32_t bwg = tf_vk_l0_alloc(vk, (size_t)N * (K / 128) * 84, &pwg);
        int32_t bwu = tf_vk_l0_alloc(vk, (size_t)N * (K / 128) * 84, &pwu);
        int32_t by = tf_vk_l0_alloc(vk, MAX_T * N * 2, &py);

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

        int32_t b4[4] = { bx, bwg, bwu, by };
        int32_t s1 = tf_vk_l0_make_set(vk, 8, b4, 4);
        int32_t s2 = tf_vk_l0_make_set(vk, 9, b4, 4);
        int32_t smb = tf_vk_l0_make_set(vk, 10, b4, 4);
        uint16_t *y_gpu = (uint16_t *)py;

        PcShGua pc = { N, K };
        memset(py, 0, MAX_T * N * 2);
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 8, s1, &pc, sizeof(pc), (N + 3) / 4, 1, 1);
        tf_vk_l0_submit_wait(vk);
        check_bf16_vec("shared_gua_p953 (M=1)", y_gpu, y_ref, N, 1);

        memset(py, 0, MAX_T * N * 2);
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 9, s2, &pc, sizeof(pc), (N + 3) / 4, 1, 1);
        tf_vk_l0_submit_wait(vk);
        check_bf16_vec("shared_gua_p953_m2 (M=2)", y_gpu, y_ref, 2 * N, 1);

        memset(py, 0, MAX_T * N * 2);
        PcShGuaMb pcmb = { N, K, MAX_T };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 10, smb, &pcmb, sizeof(pcmb), (N + 1) / 2, (MAX_T + 3) / 4, 1);
        tf_vk_l0_submit_wait(vk);
        check_bf16_vec("shared_gua_p953_mb (n=7)", y_gpu, y_ref, MAX_T * N, 1);

        free(wgf);
        free(wuf);
        free(y_ref);
    }

    /* 4. Test p2731_rows (four-plane special head rows, scattered IDs + max_row shortlist clipping) */
    {
        const uint32_t VOCAB = 1024, N_SPEC = 276, K = 512, N_TOK = 3;
        void *px, *pw, *pids, *py;
        int32_t bx = tf_vk_l0_alloc(vk, 4 * K * 4, &px);
        int32_t bw = tf_vk_l0_alloc(vk, (size_t)N_SPEC * (K / 128) * 112, &pw);
        int32_t bids = tf_vk_l0_alloc(vk, N_SPEC * 4, &pids);
        int32_t by = tf_vk_l0_alloc(vk, 4 * VOCAB * 2, &py);

        float *xf = (float *)px;
        for (size_t i = 0; i < 4 * K; ++i) xf[i] = randf(-1.0f, 1.0f);
        uint32_t *ids = (uint32_t *)pids;
        for (uint32_t s = 0; s < N_SPEC; ++s) ids[s] = s * 3u + 17u; /* scattered in [17..842] */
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

    /* 5. Test ts_rot_bf16 for B = 256, 512, 2048 against CPU FWHT */
    {
        const uint32_t bs[3] = { 256, 512, 2048 };
        for (int bi = 0; bi < 3; ++bi) {
            uint32_t B = bs[bi];
            uint32_t LEN = (B == 2048) ? 8192 : B * 2;
            uint32_t VEC = 3;
            void *pin, *psgn, *pout;
            int32_t bin = tf_vk_l0_alloc(vk, VEC * LEN * 2, &pin);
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
            printf("  ts_rot_bf16 (B=%-4u len=%-4u) max_f32_diff=%.3e %s\n",
                   B, LEN, max_diff, max_diff < 1e-5f ? "PASS" : "FAIL");
            if (max_diff >= 1e-5f) return 1;
            free(ref);
        }
    }

    tf_vk_l0_close(vk);
    printf("=== ALL 12 DENSE TERNARY KERNELS + 3 ROTATION SIZES PASSED ===\n");
    return 0;
}
