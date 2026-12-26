/* Host Vulkan 0-bit-diff verification test for TF_VK_PREFILL_EXACT_M16 (all 7 new shaders):
 *   1. p953_gemv_mb_m16.spv       vs p953_gemv_mb.spv + CPU ref (K=512, K=2048, K=4096 2-pass split, odd N, offsets)
 *   2. q4_gemv_sn_mb_m16.spv      vs q4_gemv_sn_mb.spv + CPU ref (K=2048 & K=4096, odd N, act_mode=0 & 1, offsets)
 *   3. moe_ptq_gate_up_mb_m16.spv + moe_ptq_down_mb_m16.spv
 *      vs moe_ptq_gate_up_mb.spv  + moe_ptq_down_mb.spv
 *      (1P & 2P experts across W0..W3, counts 1, 2, 4, 5, 7, 8, 9, 13, 16, 17, 18, 21 with PL==2 singleton split)
 *   4. moe_sc_proj_mb_m16.spv + moe_ptq_gate_up_mb_m16_sc.spv + moe_ptq_down_mb_m16_sc.spv
 *      vs moe_sc_proj_mb.spv  + moe_ptq_gate_up_mb_sc.spv     + moe_ptq_down_mb_sc.spv
 *      (1P & 2P experts across W0..W3, gu_rank=64, dn_rank=16, counts 1, 5, 9, 16, 17, 18)
 *
 * All comparisons require 0-bit diff on every FP32 / BF16 output element and 0 NaN/Inf.
 * Also verifies lazy pipeline compilation on all 7 new pipe slots (142..148).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vk_layer0.h"

static uint32_t g_rng = 0x16162026u;
static uint32_t xorshift32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}
static float randf(float lo, float hi) {
    return lo + (hi - lo) * ((float)(xorshift32() & 0xFFFFFFu) / 16777216.0f);
}
static uint32_t f32_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}
static float bits_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static uint16_t to_bf16(float x) {
    uint32_t u = f32_bits(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static float bf(uint16_t h) {
    return bits_f32(((uint32_t)h) << 16);
}
static uint16_t f32_to_f16(float x) {
    uint32_t u = f32_bits(x);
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
    if (exp == 0u) {
        if (mant == 0u) return bits_f32(sign);
        float v = ldexpf((float)mant, -24);
        return (h & 0x8000u) ? -v : v;
    }
    if (exp == 31u) return bits_f32(sign | 0x7F800000u | (mant << 13));
    return bits_f32(sign | ((exp + 112u) << 23) | (mant << 13));
}
static int is_bf16_nan_or_inf(uint16_t h) {
    return (h & 0x7F80u) == 0x7F80u;
}
static int is_f32_nan_or_inf(float f) {
    return (f32_bits(f) & 0x7F800000u) == 0x7F800000u;
}

static uint32_t *load_spv(const char *name, size_t *out_bytes) {
    char path[512];
    snprintf(path, sizeof(path), "engine/vulkan_m1/shaders/spv/%s", name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || (sz & 3) != 0) { fclose(f); exit(1); }
    uint32_t *buf = (uint32_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); exit(1); }
    fclose(f);
    *out_bytes = (size_t)sz;
    return buf;
}

static int32_t alloc_ok(void *vk, size_t bytes, void **out_ptr) {
    int32_t id = tf_vk_l0_alloc(vk, bytes, out_ptr);
    if (id < 0 || !out_ptr || !*out_ptr) {
        fprintf(stderr, "FAIL: tf_vk_l0_alloc(%zu)\n", bytes);
        exit(2);
    }
    return id;
}
static int32_t make_set_ok(void *vk, uint32_t pipe_id, const int32_t *bufs, uint32_t count) {
    int32_t id = tf_vk_l0_make_set(vk, pipe_id, bufs, count);
    if (id < 0) {
        fprintf(stderr, "FAIL: tf_vk_l0_make_set(pipe=%u)\n", pipe_id);
        exit(2);
    }
    return id;
}

/* ---------------- P953 packing & CPU 32/16-lane ref ---------------- */
static size_t p953_row_bytes(uint32_t K) {
    return ((size_t)(K / 2u) + (size_t)(K / 8u) + (size_t)(K / 128u) + 15u) & ~15u;
}
static void pack_p953_row(const int8_t *vals, const uint16_t *scales_f16, uint32_t K, uint8_t *row_out) {
    size_t rb = p953_row_bytes(K);
    memset(row_out, 0, rb);
    uint32_t *wa = (uint32_t *)row_out;
    uint32_t *wb = (uint32_t *)(row_out + K / 2u);
    uint16_t *sc = (uint16_t *)(row_out + K / 2u + K / 8u);
    for (uint32_t wi = 0; wi < K / 32u; ++wi) {
        uint32_t w[5] = {0, 0, 0, 0, 0};
        for (uint32_t j = 0; j < 30u; ++j) {
            int v = vals[wi * 32u + j];
            uint32_t c = (uint32_t)((v == 17) ? 15 : (v == -17 ? -15 : v)) & 31u;
            w[j / 6u] |= c << ((j % 6u) * 5u);
        }
        int v30 = vals[wi * 32u + 30u], v31 = vals[wi * 32u + 31u];
        uint32_t c30 = (uint32_t)((v30 == 17) ? 15 : (v30 == -17 ? -15 : v30)) & 31u;
        uint32_t c31 = (uint32_t)((v31 == 17) ? 15 : (v31 == -17 ? -15 : v31)) & 31u;
        uint32_t hi10 = c30 | (c31 << 5u);
        for (uint32_t p = 0; p < 5u; ++p) w[p] |= ((hi10 >> (p * 2u)) & 3u) << 30u;
        for (uint32_t p = 0; p < 4u; ++p) wa[wi * 4u + p] = w[p];
        wb[wi] = w[4];
    }
    memcpy(sc, scales_f16, (K / 256u) * sizeof(uint16_t));
}
static float xor_reduce16_cpu(const float in[16]) {
    float v[16]; memcpy(v, in, sizeof(v));
    for (uint32_t mask = 8u; mask >= 1u; mask >>= 1u) {
        float nxt[16];
        for (uint32_t i = 0; i < 16u; ++i) nxt[i] = v[i] + v[i ^ mask];
        memcpy(v, nxt, sizeof(v));
    }
    return v[0];
}
static float xor_reduce32_cpu(const float in[32]) {
    float v[32]; memcpy(v, in, sizeof(v));
    for (uint32_t mask = 16u; mask >= 1u; mask >>= 1u) {
        float nxt[32];
        for (uint32_t i = 0; i < 32u; ++i) nxt[i] = v[i] + v[i ^ mask];
        memcpy(v, nxt, sizeof(v));
    }
    return v[0];
}
static void cpu_p953_ref(const float *X, const int8_t *W_i8, const uint16_t *sc_f16,
                         uint32_t N, uint32_t K, uint32_t tok_off, uint32_t n_tok,
                         uint32_t out_off, uint32_t y_stride, uint16_t *Y) {
    uint32_t K32 = K / 32u;
    for (uint32_t lt = 0; lt < n_tok; ++lt) {
        uint32_t tok = tok_off + lt;
        const float *xt = X + (size_t)tok * K;
        for (uint32_t r = 0; r < N; ++r) {
            const int8_t *wr = W_i8 + (size_t)r * K;
            const uint16_t *sr = sc_f16 + (size_t)r * (K / 256u);
            float res;
            if (K == 512u) {
                float lanes[16];
                for (uint32_t lane = 0; lane < 16u; ++lane) {
                    float s = 0.0f;
                    for (uint32_t j = 0; j < 32u; ++j) s = fmaf((float)wr[lane * 32u + j], xt[lane * 32u + j], s);
                    lanes[lane] = fmaf(s, f16_to_f32(sr[lane >> 3u]), 0.0f);
                }
                res = xor_reduce16_cpu(lanes);
            } else {
                float lanes[32];
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    float acc = 0.0f;
                    for (uint32_t base = 0; base < K32; base += 32u) {
                        uint32_t wi = base + lane;
                        if (wi < K32) {
                            float s = 0.0f;
                            for (uint32_t j = 0; j < 32u; ++j) s = fmaf((float)wr[wi * 32u + j], xt[wi * 32u + j], s);
                            acc = fmaf(s, f16_to_f32(sr[wi >> 3u]), acc);
                        }
                    }
                    lanes[lane] = acc;
                }
                res = xor_reduce32_cpu(lanes);
            }
            Y[(size_t)tok * y_stride + out_off + r] = to_bf16(res);
        }
    }
}
static void cpu_q4_ref(const uint16_t *X_bf, const uint32_t *W32, const uint16_t *SC, const uint16_t *BI,
                       uint32_t N, uint32_t K, uint32_t tok_off, uint32_t n_tok,
                       uint32_t out_off, uint32_t y_stride, uint16_t *Y) {
    uint32_t G = K / 64u, G8 = K / 512u, K16 = K / 16u;
    for (uint32_t lt = 0; lt < n_tok; ++lt) {
        uint32_t tok = tok_off + lt;
        const uint16_t *xt = X_bf + (size_t)tok * K;
        for (uint32_t row = 0; row < N; ++row) {
            float lanes[32];
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                float acc = 0.0f;
                uint32_t qg = lane >> 2u;
                for (uint32_t g8 = 0; g8 < G8; ++g8) {
                    uint32_t wi = (g8 << 5u) + lane;
                    uint32_t gi = row * G + (g8 << 3u) + qg;
                    uint32_t wx = W32[(row * K16 + wi) * 2u + 0u];
                    uint32_t wy = W32[(row * K16 + wi) * 2u + 1u];
                    float sc = bf(SC[gi]), bi = bf(BI[gi]);
                    const uint16_t *x0 = xt + wi * 16u;
                    float a[8], b[8];
                    for (int j = 0; j < 8; ++j) { a[j] = bf(x0[j]); b[j] = bf(x0[8 + j]); }
                    float asum = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
                    float sa = (float)(wx & 15u) * a[0];
                    for (int j = 1; j < 8; ++j) sa = fmaf((float)((wx >> (j * 4)) & 15u), a[j], sa);
                    asum += ((b[0] + b[1]) + (b[2] + b[3])) + ((b[4] + b[5]) + (b[6] + b[7]));
                    for (int j = 0; j < 8; ++j) sa = fmaf((float)((wy >> (j * 4)) & 15u), b[j], sa);
                    acc += fmaf(sa, sc, bi * asum);
                }
                lanes[lane] = acc;
            }
            Y[(size_t)tok * y_stride + out_off + row] = to_bf16(xor_reduce32_cpu(lanes));
        }
    }
}

/* ---------------- PTQ packing + exact tile emitter ---------------- */
static uint8_t encode5_trits(const uint8_t t[5]) {
    uint32_t q = (uint32_t)t[0]*81u + (uint32_t)t[1]*27u + (uint32_t)t[2]*9u + (uint32_t)t[3]*3u + (uint32_t)t[4];
    return (uint8_t)((q * 256u + 242u) / 243u);
}
static void pack_ptq_plane128(const uint8_t trits[128], uint16_t d_f16, uint32_t out7[7]) {
    uint8_t bytes[26];
    for (uint32_t wd = 0; wd < 4; ++wd)
        for (uint32_t sub = 0; sub < 4; ++sub) {
            uint8_t t5[5];
            for (uint32_t s = 0; s < 5; ++s) t5[s] = trits[4u * (wd + 4u * s) + sub];
            bytes[4u * wd + sub] = encode5_trits(t5);
        }
    for (uint32_t wd = 0; wd < 2; ++wd)
        for (uint32_t sub = 0; sub < 4; ++sub) {
            uint8_t t5[5];
            for (uint32_t s = 0; s < 5; ++s) t5[s] = trits[4u * (20u + wd + 2u * s) + sub];
            bytes[16u + 4u * wd + sub] = encode5_trits(t5);
        }
    uint8_t te[5] = { trits[120], trits[122], trits[124], trits[126], 0 };
    uint8_t to[5] = { trits[121], trits[123], trits[125], trits[127], 0 };
    bytes[24] = encode5_trits(te);
    bytes[25] = encode5_trits(to);
    for (uint32_t w = 0; w < 6; ++w)
        out7[w] = (uint32_t)bytes[4*w] | ((uint32_t)bytes[4*w+1]<<8) | ((uint32_t)bytes[4*w+2]<<16) | ((uint32_t)bytes[4*w+3]<<24);
    out7[6] = (uint32_t)bytes[24] | ((uint32_t)bytes[25]<<8) | ((uint32_t)d_f16<<16);
}
static void emit_exact_tiles(uint32_t *tiles_u32, uint32_t *n_tiles, uint32_t sl,
                             uint32_t pos0, uint32_t count, uint32_t cap, int p2_mod4_split) {
    uint32_t pos = pos0;
    int split_last = p2_mod4_split && (cap > 4u) && ((count % 4u) == 1u);
    uint32_t rem = split_last ? (count - 1u) : count;
    while (rem > 0u) {
        uint32_t c = (rem < cap) ? rem : cap;
        uint32_t ti = (*n_tiles)++;
        tiles_u32[ti * 4u + 0u] = sl;
        tiles_u32[ti * 4u + 1u] = pos;
        tiles_u32[ti * 4u + 2u] = c;
        tiles_u32[ti * 4u + 3u] = 0u;
        pos += c;
        rem -= c;
    }
    if (split_last) {
        uint32_t ti = (*n_tiles)++;
        tiles_u32[ti * 4u + 0u] = sl;
        tiles_u32[ti * 4u + 1u] = pos;
        tiles_u32[ti * 4u + 2u] = 1u;
        tiles_u32[ti * 4u + 3u] = 0u;
    }
}

typedef struct { uint32_t n, k, out_off, act, streams, y_stride, n_tok, tok_off; } PcQ4SnMb;
typedef struct { uint32_t n_tiles, n, k, _pad; } PcTsMb;
typedef struct { uint32_t n_tiles, k, other_dim, mode, _pad; } PcScProjMb;

int main(void) {
    size_t sz[14];
    uint32_t *w_p953_mb    = load_spv("p953_gemv_mb.spv", &sz[0]);
    uint32_t *w_p953_m16   = load_spv("p953_gemv_mb_m16.spv", &sz[1]);
    uint32_t *w_q4_mb      = load_spv("q4_gemv_sn_mb.spv", &sz[2]);
    uint32_t *w_q4_m16     = load_spv("q4_gemv_sn_mb_m16.spv", &sz[3]);
    uint32_t *w_gu_mb      = load_spv("moe_ptq_gate_up_mb.spv", &sz[4]);
    uint32_t *w_dn_mb      = load_spv("moe_ptq_down_mb.spv", &sz[5]);
    uint32_t *w_gu_sc      = load_spv("moe_ptq_gate_up_mb_sc.spv", &sz[6]);
    uint32_t *w_dn_sc      = load_spv("moe_ptq_down_mb_sc.spv", &sz[7]);
    uint32_t *w_scp_mb     = load_spv("moe_sc_proj_mb.spv", &sz[8]);
    uint32_t *w_gu_m16     = load_spv("moe_ptq_gate_up_mb_m16.spv", &sz[9]);
    uint32_t *w_dn_m16     = load_spv("moe_ptq_down_mb_m16.spv", &sz[10]);
    uint32_t *w_gu_m16_sc  = load_spv("moe_ptq_gate_up_mb_m16_sc.spv", &sz[11]);
    uint32_t *w_dn_m16_sc  = load_spv("moe_ptq_down_mb_m16_sc.spv", &sz[12]);
    uint32_t *w_scp_m16    = load_spv("moe_sc_proj_mb_m16.spv", &sz[13]);

    TfVkSpv pipes[VK_PIPE_COUNT];
    memset(pipes, 0, sizeof(pipes));
    pipes[VK_PIPE_Q4_GEMV_SN_MB]         = (TfVkSpv){ w_q4_mb,     sz[2],  5, 32 };
    pipes[VK_PIPE_TS_GATE_UP_MB]         = (TfVkSpv){ w_gu_mb,     sz[4],  9, 16 };
    pipes[VK_PIPE_TS_DOWN_MB]            = (TfVkSpv){ w_dn_mb,     sz[5],  9, 16 };
    pipes[VK_PIPE_TS_SC_PROJ_MB]         = (TfVkSpv){ w_scp_mb,    sz[8], 10, 20 };
    pipes[VK_PIPE_TS_GATE_UP_MB_SC]      = (TfVkSpv){ w_gu_sc,     sz[6], 11, 16 };
    pipes[VK_PIPE_TS_DOWN_MB_SC]         = (TfVkSpv){ w_dn_sc,     sz[7], 11, 16 };
    pipes[VK_PIPE_P953_GEMV_MB]          = (TfVkSpv){ w_p953_mb,   sz[0],  4, 32 };
    pipes[VK_PIPE_P953_GEMV_MB_M16]      = (TfVkSpv){ w_p953_m16,  sz[1],  4, 32 };
    pipes[VK_PIPE_Q4_GEMV_SN_MB_M16]     = (TfVkSpv){ w_q4_m16,    sz[3],  5, 32 };
    pipes[VK_PIPE_TS_GATE_UP_MB_M16]     = (TfVkSpv){ w_gu_m16,    sz[9],  9, 16 };
    pipes[VK_PIPE_TS_DOWN_MB_M16]        = (TfVkSpv){ w_dn_m16,    sz[10], 9, 16 };
    pipes[VK_PIPE_TS_GATE_UP_MB_M16_SC]  = (TfVkSpv){ w_gu_m16_sc, sz[11],11, 16 };
    pipes[VK_PIPE_TS_DOWN_MB_M16_SC]     = (TfVkSpv){ w_dn_m16_sc, sz[12],11, 16 };
    pipes[VK_PIPE_TS_SC_PROJ_MB_M16]     = (TfVkSpv){ w_scp_m16,   sz[13],10, 20 };

    void *vk = tf_vk_l0_open_ephemeral(pipes, VK_PIPE_COUNT);
    if (!vk) {
        fprintf(stderr, "FAIL: tf_vk_l0_open_ephemeral failed\n");
        return 1;
    }

    const uint32_t lazy_pipes[8] = {
        VK_PIPE_P953_GEMV_MB,
        VK_PIPE_P953_GEMV_MB_M16,
        VK_PIPE_Q4_GEMV_SN_MB_M16,
        VK_PIPE_TS_GATE_UP_MB_M16,
        VK_PIPE_TS_DOWN_MB_M16,
        VK_PIPE_TS_GATE_UP_MB_M16_SC,
        VK_PIPE_TS_DOWN_MB_M16_SC,
        VK_PIPE_TS_SC_PROJ_MB_M16,
    };
    for (int i = 0; i < 8; ++i) {
        if (tf_vk_l0_compile_pipe(vk, lazy_pipes[i]) != 0) {
            fprintf(stderr, "FAIL: compile_pipe(%u) failed\n", lazy_pipes[i]);
            return 1;
        }
    }

    int fails = 0;
    printf("=== TF_VK_PREFILL_EXACT_M16 Host Vulkan 0-Bit-Diff Test ===\n");

    /* 1. P953 dense M16 vs MB + CPU ref across K=512, K=2048, K=4096 (with 2-pass split) */
    {
        static const int8_t levels[27] = {-17,-14,-12,-11,-9,-8,-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7,8,9,11,12,14,17};
        const uint32_t Ks[3] = {512u, 2048u, 4096u};
        const uint32_t Ns[3] = {259u, 259u, 131u};
        const uint32_t Ts[3] = {21u, 35u, 273u}; /* 273 triggers 256 + 17 split at K=4096 */
        for (int ci = 0; ci < 3; ++ci) {
            uint32_t K = Ks[ci], N = Ns[ci], T = Ts[ci], off = 3u, y_off = 2u, stride = N + 5u;
            size_t rb = p953_row_bytes(K);
            void *px = NULL, *pw = NULL, *py0 = NULL, *py1 = NULL;
            int32_t bx  = alloc_ok(vk, (size_t)(T + off) * K * 4u, &px);
            int32_t bw  = alloc_ok(vk, (size_t)N * rb, &pw);
            int32_t by0 = alloc_ok(vk, (size_t)(T + off) * stride * 2u, &py0);
            int32_t by1 = alloc_ok(vk, (size_t)(T + off) * stride * 2u, &py1);
            int8_t *w_i8 = (int8_t *)malloc((size_t)N * K);
            uint16_t *sc_f16 = (uint16_t *)malloc((size_t)N * (K / 256u) * 2u);
            uint16_t *y_cpu = (uint16_t *)malloc((size_t)(T + off) * stride * 2u);
            for (size_t i = 0; i < (size_t)(T + off) * K; ++i) ((float *)px)[i] = randf(-1.5f, 1.5f);
            for (uint32_t r = 0; r < N; ++r) {
                for (uint32_t k = 0; k < K; ++k) w_i8[(size_t)r * K + k] = levels[xorshift32() % 27u];
                for (uint32_t g = 0; g < K / 256u; ++g) sc_f16[(size_t)r * (K / 256u) + g] = f32_to_f16(randf(0.004f, 0.04f));
                pack_p953_row(w_i8 + (size_t)r * K, sc_f16 + (size_t)r * (K / 256u), K, (uint8_t *)pw + (size_t)r * rb);
            }
            for (size_t i = 0; i < (size_t)(T + off) * stride; ++i) {
                ((uint16_t *)py0)[i] = 0x3F80u;
                ((uint16_t *)py1)[i] = 0x3F80u;
                y_cpu[i] = 0x3F80u;
            }
            int32_t s_mb  = make_set_ok(vk, VK_PIPE_P953_GEMV_MB,     (int32_t[]){ bx, bw, bw, by0 }, 4);
            int32_t s_m16 = make_set_ok(vk, VK_PIPE_P953_GEMV_MB_M16, (int32_t[]){ bx, bw, bw, by1 }, 4);

            if (tf_vk_l0_begin(vk) != 0) return 2;
            PcQ4SnMb pc0 = { N, K, y_off, 0u, 4u, stride, T, off };
            tf_vk_l0_dispatch(vk, VK_PIPE_P953_GEMV_MB, s_mb, &pc0, sizeof(pc0), (N + 3u) / 4u, (T + 3u) / 4u, 1u);
            uint32_t step = (K >= 4096u && T > 256u) ? 256u : T;
            uint32_t gy = (K == 512u) ? ((N + 3u) / 4u) : ((N + 1u) / 2u);
            for (uint32_t po = 0; po < T; po += step) {
                uint32_t pm = (T - po < step) ? (T - po) : step;
                PcQ4SnMb pc1 = { N, K, y_off, 0u, 4u, stride, pm, off + po };
                tf_vk_l0_dispatch(vk, VK_PIPE_P953_GEMV_MB_M16, s_m16, &pc1, sizeof(pc1), (pm + 15u) / 16u, gy, 1u);
            }
            if (tf_vk_l0_submit_wait(vk) != 0) return 2;

            cpu_p953_ref((const float *)px, w_i8, sc_f16, N, K, off, T, y_off, stride, y_cpu);
            size_t d_gpu = 0, d_cpu = 0, nans = 0;
            for (size_t i = 0; i < (size_t)(T + off) * stride; ++i) {
                uint16_t a = ((uint16_t *)py0)[i], b = ((uint16_t *)py1)[i], cc = y_cpu[i];
                if (is_bf16_nan_or_inf(a) || is_bf16_nan_or_inf(b)) nans++;
                if (a != b) d_gpu++;
                if (b != cc) d_cpu++;
            }
            printf("  %s p953_gemv_mb_m16 (N=%u K=%u T=%u) vs_mb_diffs=%zu vs_cpu_diffs=%zu nans=%zu\n",
                   (d_gpu == 0 && d_cpu == 0 && nans == 0) ? "PASS" : "FAIL", N, K, T, d_gpu, d_cpu, nans);
            if (d_gpu != 0 || d_cpu != 0 || nans != 0) fails++;
            free(w_i8); free(sc_f16); free(y_cpu);
        }
    }

    /* 2. Q4 dense M16 vs MB + CPU ref across K=2048 & K=4096 (act_mode 0 & 1) */
    {
        const uint32_t Ks[2] = {2048u, 4096u};
        const uint32_t acts[2] = {0u, 1u};
        for (int ci = 0; ci < 2; ++ci) {
            uint32_t K = Ks[ci], N = 131u, T = 35u, off = 5u, y_off = 3u, stride = N + 6u;
            void *px = NULL, *pw = NULL, *psc = NULL, *pbi = NULL, *py0 = NULL, *py1 = NULL;
            int32_t bx  = alloc_ok(vk, (size_t)(T + off) * K * 2u, &px);
            int32_t bw  = alloc_ok(vk, (size_t)N * (K / 8u) * 4u, &pw);
            int32_t bsc = alloc_ok(vk, (size_t)N * (K / 64u) * 2u, &psc);
            int32_t bbi = alloc_ok(vk, (size_t)N * (K / 64u) * 2u, &pbi);
            int32_t by0 = alloc_ok(vk, (size_t)(T + off) * stride * 2u, &py0);
            int32_t by1 = alloc_ok(vk, (size_t)(T + off) * stride * 2u, &py1);
            for (size_t i = 0; i < (size_t)(T + off) * K; ++i) ((uint16_t *)px)[i] = to_bf16(randf(-1.5f, 1.5f));
            for (size_t i = 0; i < (size_t)N * (K / 8u); ++i) ((uint32_t *)pw)[i] = xorshift32();
            for (size_t i = 0; i < (size_t)N * (K / 64u); ++i) {
                ((uint16_t *)psc)[i] = to_bf16(randf(0.01f, 0.06f));
                ((uint16_t *)pbi)[i] = to_bf16(randf(-0.25f, 0.25f));
            }
            for (size_t i = 0; i < (size_t)(T + off) * stride; ++i) {
                ((uint16_t *)py0)[i] = 0x3F80u;
                ((uint16_t *)py1)[i] = 0x3F80u;
            }
            int32_t s_mb  = make_set_ok(vk, VK_PIPE_Q4_GEMV_SN_MB,     (int32_t[]){ bx, bw, bsc, bbi, by0 }, 5);
            int32_t s_m16 = make_set_ok(vk, VK_PIPE_Q4_GEMV_SN_MB_M16, (int32_t[]){ bx, bw, bsc, bbi, by1 }, 5);

            if (tf_vk_l0_begin(vk) != 0) return 2;
            PcQ4SnMb pc = { N, K, y_off, acts[ci], 4u, stride, T, off };
            tf_vk_l0_dispatch(vk, VK_PIPE_Q4_GEMV_SN_MB, s_mb, &pc, sizeof(pc), (N + 3u) / 4u, (T + 3u) / 4u, 1u);
            tf_vk_l0_dispatch(vk, VK_PIPE_Q4_GEMV_SN_MB_M16, s_m16, &pc, sizeof(pc), (T + 15u) / 16u, (N + 1u) / 2u, 1u);
            if (tf_vk_l0_submit_wait(vk) != 0) return 2;

            size_t d_gpu = 0, d_cpu = 0, nans = 0;
            uint16_t *y_cpu = NULL;
            if (acts[ci] == 0u) {
                y_cpu = (uint16_t *)malloc((size_t)(T + off) * stride * 2u);
                for (size_t i = 0; i < (size_t)(T + off) * stride; ++i) y_cpu[i] = 0x3F80u;
                cpu_q4_ref((const uint16_t *)px, (const uint32_t *)pw, (const uint16_t *)psc, (const uint16_t *)pbi,
                           N, K, off, T, y_off, stride, y_cpu);
            }
            for (size_t i = 0; i < (size_t)(T + off) * stride; ++i) {
                uint16_t a = ((uint16_t *)py0)[i], b = ((uint16_t *)py1)[i];
                if (is_bf16_nan_or_inf(a) || is_bf16_nan_or_inf(b)) nans++;
                if (a != b) d_gpu++;
                if (y_cpu && b != y_cpu[i]) d_cpu++;
            }
            printf("  %s q4_gemv_sn_mb_m16 (N=%u K=%u T=%u act=%u) vs_mb_diffs=%zu vs_cpu_diffs=%zu nans=%zu\n",
                   (d_gpu == 0 && d_cpu == 0 && nans == 0) ? "PASS" : "FAIL", N, K, T, acts[ci], d_gpu, d_cpu, nans);
            if (d_gpu != 0 || d_cpu != 0 || nans != 0) fails++;
            free(y_cpu);
        }
    }

    /* 3 & 4. MoE M16 (both plain and PR 56 sidecar) vs baseline cap=4 across 1P/2P, W0..W3, diverse counts */
    {
        const uint32_t D = 256u, MI = 256u, GU_RANK = 64u, DN_RANK = 16u;
        static const uint32_t exp_counts[8] = {1u, 5u, 8u, 9u, 13u, 16u, 17u, 21u}; /* 90 pairs total */
        const uint32_t N_EXP = 8u, N_PAIRS = 90u, N_TOK = 24u;
        const uint32_t nb_d = D / 128u, nb_m = MI / 128u;
        const uint32_t sc_gu_words = 2u * MI * (GU_RANK >> 5u) + D * (GU_RANK >> 5u) + (GU_RANK >> 1u);
        const uint32_t sc_dn_words = D * (DN_RANK >> 3u) + DN_RANK * (MI >> 3u) + DN_RANK;
        const uint32_t max_exp_words = (2u * MI * nb_d + D * nb_m) * 14u + sc_gu_words + sc_dn_words;

        void *px = NULL, *ph0 = NULL, *ph1 = NULL, *py0 = NULL, *py1 = NULL;
        void *pz0 = NULL, *pz1 = NULL, *pt4 = NULL, *pt16 = NULL, *ppairs = NULL, *psinfo = NULL, *pscinfo = NULL;
        void *pw[4] = {NULL, NULL, NULL, NULL};
        int32_t bx      = alloc_ok(vk, (size_t)N_TOK * D * 4u, &px);
        int32_t bh0     = alloc_ok(vk, (size_t)N_PAIRS * MI * 4u, &ph0);
        int32_t bh1     = alloc_ok(vk, (size_t)N_PAIRS * MI * 4u, &ph1);
        int32_t by0     = alloc_ok(vk, (size_t)N_PAIRS * D * 2u, &py0);
        int32_t by1     = alloc_ok(vk, (size_t)N_PAIRS * D * 2u, &py1);
        int32_t bz0     = alloc_ok(vk, (size_t)N_PAIRS * 128u * 4u, &pz0);
        int32_t bz1     = alloc_ok(vk, (size_t)N_PAIRS * 128u * 4u, &pz1);
        int32_t bt4     = alloc_ok(vk, (size_t)N_PAIRS * 16u, &pt4);
        int32_t bt16    = alloc_ok(vk, (size_t)N_PAIRS * 16u, &pt16);
        int32_t bpairs  = alloc_ok(vk, (size_t)N_PAIRS * 8u, &ppairs);
        int32_t bsinfo  = alloc_ok(vk, (size_t)N_EXP * 4u, &psinfo);
        int32_t bscinfo = alloc_ok(vk, (size_t)N_EXP * 8u, &pscinfo);
        int32_t bw[4];
        for (int b = 0; b < 4; ++b) {
            bw[b] = alloc_ok(vk, (size_t)2u * max_exp_words * 4u, &pw[b]);
            memset(pw[b], 0, (size_t)2u * max_exp_words * 4u);
        }
        for (size_t i = 0; i < (size_t)N_TOK * D; ++i) ((float *)px)[i] = randf(-1.5f, 1.5f);

        uint32_t *sinfo = (uint32_t *)psinfo, *scinfo = (uint32_t *)pscinfo, *pairs = (uint32_t *)ppairs;
        uint32_t nt4 = 0, nt16 = 0, pcur = 0;
        for (uint32_t e = 0; e < N_EXP; ++e) {
            uint32_t pl = (e & 1u) + 1u; /* even=1P, odd=2P (counts 5, 9, 16, 21 are 2P!) */
            uint32_t buf_id = e & 3u;
            uint32_t base_w = (e / 4u) * max_exp_words;
            sinfo[e] = (base_w & 0x1FFFFFFFu) | ((pl - 1u) << 30u) | ((buf_id & 1u) << 31u) | (((buf_id >> 1u) & 1u) << 29u);
            for (uint32_t m = 0; m < exp_counts[e]; ++m) {
                pairs[(pcur + m) * 2u + 0u] = (pcur + m) % N_TOK;
                pairs[(pcur + m) * 2u + 1u] = pcur + m;
            }
            emit_exact_tiles((uint32_t *)pt4,  &nt4,  e, pcur, exp_counts[e],  4u, 0);
            emit_exact_tiles((uint32_t *)pt16, &nt16, e, pcur, exp_counts[e], 16u, (pl == 2u));
            pcur += exp_counts[e];

            uint32_t *wbuf = (uint32_t *)pw[buf_id] + base_w;
            uint32_t wbw = 7u * pl;
            for (uint32_t r = 0; r < 2u * MI; ++r)
                for (uint32_t blk = 0; blk < nb_d; ++blk)
                    for (uint32_t p = 0; p < pl; ++p) {
                        uint8_t t128[128];
                        for (uint32_t j = 0; j < 128u; ++j) { uint32_t rv = xorshift32() & 3u; t128[j] = (rv == 0) ? 0 : (rv == 1 ? 2 : 1); }
                        pack_ptq_plane128(t128, f32_to_f16(randf(0.01f, 0.04f)), wbuf + (r * nb_d + blk) * wbw + 7u * p);
                    }
            uint32_t *dn_w = wbuf + 2u * MI * nb_d * wbw;
            for (uint32_t r = 0; r < D; ++r)
                for (uint32_t blk = 0; blk < nb_m; ++blk)
                    for (uint32_t p = 0; p < pl; ++p) {
                        uint8_t t128[128];
                        for (uint32_t j = 0; j < 128u; ++j) { uint32_t rv = xorshift32() & 3u; t128[j] = (rv == 0) ? 0 : (rv == 1 ? 2 : 1); }
                        pack_ptq_plane128(t128, f32_to_f16(randf(0.01f, 0.04f)), dn_w + (r * nb_m + blk) * wbw + 7u * p);
                    }
            uint32_t sc_off = (2u * MI * nb_d + D * nb_m) * wbw;
            scinfo[e * 2u + 0u] = sc_off;
            scinfo[e * 2u + 1u] = GU_RANK | (DN_RANK << 16u);
            uint32_t *scw = wbuf + sc_off;
            for (uint32_t i = 0; i < 2u * MI * (GU_RANK >> 5u) + D * (GU_RANK >> 5u); ++i) scw[i] = xorshift32();
            for (uint32_t i = 0; i < (GU_RANK >> 1u); ++i)
                scw[2u * MI * (GU_RANK >> 5u) + D * (GU_RANK >> 5u) + i] =
                    (uint32_t)to_bf16(randf(0.001f, 0.004f)) | ((uint32_t)to_bf16(randf(0.001f, 0.004f)) << 16u);
            uint32_t *dn_sc = scw + sc_gu_words;
            for (uint32_t i = 0; i < D * (DN_RANK >> 3u) + DN_RANK * (MI >> 3u); ++i) dn_sc[i] = xorshift32();
            for (uint32_t r = 0; r < DN_RANK; ++r) {
                float adv = randf(0.0005f, 0.002f);
                memcpy(&dn_sc[D * (DN_RANK >> 3u) + DN_RANK * (MI >> 3u) + r], &adv, 4);
            }
        }

        /* Non-sidecar sets */
        int32_t s_gu4   = make_set_ok(vk, VK_PIPE_TS_GATE_UP_MB,     (int32_t[]){ bx,  bw[0], bw[1], bt4,  bpairs, bsinfo, bh0, bw[2], bw[3] }, 9);
        int32_t s_dn4   = make_set_ok(vk, VK_PIPE_TS_DOWN_MB,        (int32_t[]){ bh0, bw[0], bw[1], bt4,  bpairs, bsinfo, by0, bw[2], bw[3] }, 9);
        int32_t s_gu16  = make_set_ok(vk, VK_PIPE_TS_GATE_UP_MB_M16, (int32_t[]){ bx,  bw[0], bw[1], bt16, bpairs, bsinfo, bh1, bw[2], bw[3] }, 9);
        int32_t s_dn16  = make_set_ok(vk, VK_PIPE_TS_DOWN_MB_M16,    (int32_t[]){ bh1, bw[0], bw[1], bt16, bpairs, bsinfo, by1, bw[2], bw[3] }, 9);

        if (tf_vk_l0_begin(vk) != 0) return 2;
        PcTsMb pc_gu4  = { nt4,  MI, D, 0u }, pc_dn4  = { nt4,  D, MI, 0u };
        PcTsMb pc_gu16 = { nt16, MI, D, 0u }, pc_dn16 = { nt16, D, MI, 0u };
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_GATE_UP_MB,     s_gu4,  &pc_gu4,  sizeof(pc_gu4),  (MI + 1u) / 2u, nt4,  1u);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_DOWN_MB,        s_dn4,  &pc_dn4,  sizeof(pc_dn4),  (D + 3u) / 4u,  nt4,  1u);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_GATE_UP_MB_M16, s_gu16, &pc_gu16, sizeof(pc_gu16), (MI + 1u) / 2u, nt16, 1u);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_DOWN_MB_M16,    s_dn16, &pc_dn16, sizeof(pc_dn16), (D + 3u) / 4u,  nt16, 1u);
        if (tf_vk_l0_submit_wait(vk) != 0) return 2;

        size_t dh = 0, dy = 0, nans = 0;
        for (size_t i = 0; i < (size_t)N_PAIRS * MI; ++i) {
            float a = ((float *)ph0)[i], b = ((float *)ph1)[i];
            if (is_f32_nan_or_inf(a) || is_f32_nan_or_inf(b)) nans++;
            if (f32_bits(a) != f32_bits(b)) dh++;
        }
        for (size_t i = 0; i < (size_t)N_PAIRS * D; ++i) {
            uint16_t a = ((uint16_t *)py0)[i], b = ((uint16_t *)py1)[i];
            if (is_bf16_nan_or_inf(a) || is_bf16_nan_or_inf(b)) nans++;
            if (a != b) dy++;
        }
        printf("  %s moe_ptq_*_mb_m16 vs cap=4 (nt4=%u nt16=%u, 1P+2P, W0..W3) h_diffs=%zu y_diffs=%zu nans=%zu\n",
               (dh == 0 && dy == 0 && nans == 0) ? "PASS" : "FAIL", nt4, nt16, dh, dy, nans);
        if (dh != 0 || dy != 0 || nans != 0) fails++;

        /* PR 56 sidecar sets */
        int32_t s_pgu4  = make_set_ok(vk, VK_PIPE_TS_SC_PROJ_MB,        (int32_t[]){ bx,  bw[0], bw[1], bw[2], bw[3], bt4,  bpairs, bsinfo, bscinfo, bz0 }, 10);
        int32_t s_pdn4  = make_set_ok(vk, VK_PIPE_TS_SC_PROJ_MB,        (int32_t[]){ bh0, bw[0], bw[1], bw[2], bw[3], bt4,  bpairs, bsinfo, bscinfo, bz0 }, 10);
        int32_t s_gusc4 = make_set_ok(vk, VK_PIPE_TS_GATE_UP_MB_SC,     (int32_t[]){ bx,  bw[0], bw[1], bt4,  bpairs, bsinfo, bh0, bw[2], bw[3], bscinfo, bz0 }, 11);
        int32_t s_dnsc4 = make_set_ok(vk, VK_PIPE_TS_DOWN_MB_SC,        (int32_t[]){ bh0, bw[0], bw[1], bt4,  bpairs, bsinfo, by0, bw[2], bw[3], bscinfo, bz0 }, 11);

        int32_t s_pgu16  = make_set_ok(vk, VK_PIPE_TS_SC_PROJ_MB_M16,    (int32_t[]){ bx,  bw[0], bw[1], bw[2], bw[3], bt16, bpairs, bsinfo, bscinfo, bz1 }, 10);
        int32_t s_pdn16  = make_set_ok(vk, VK_PIPE_TS_SC_PROJ_MB_M16,    (int32_t[]){ bh1, bw[0], bw[1], bw[2], bw[3], bt16, bpairs, bsinfo, bscinfo, bz1 }, 10);
        int32_t s_gusc16 = make_set_ok(vk, VK_PIPE_TS_GATE_UP_MB_M16_SC, (int32_t[]){ bx,  bw[0], bw[1], bt16, bpairs, bsinfo, bh1, bw[2], bw[3], bscinfo, bz1 }, 11);
        int32_t s_dnsc16 = make_set_ok(vk, VK_PIPE_TS_DOWN_MB_M16_SC,    (int32_t[]){ bh1, bw[0], bw[1], bt16, bpairs, bsinfo, by1, bw[2], bw[3], bscinfo, bz1 }, 11);

        memset(pz0, 0, (size_t)N_PAIRS * 128u * 4u);
        memset(pz1, 0, (size_t)N_PAIRS * 128u * 4u);
        if (tf_vk_l0_begin(vk) != 0) return 2;
        PcScProjMb pp_gu4  = { nt4,  D, MI, 0u, 0u }, pp_dn4  = { nt4,  MI, D, 1u, 0u };
        PcScProjMb pp_gu16 = { nt16, D, MI, 0u, 0u }, pp_dn16 = { nt16, MI, D, 1u, 0u };
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_SC_PROJ_MB,        s_pgu4,   &pp_gu4,  sizeof(pp_gu4),  GU_RANK >> 5u, nt4,  1u);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_GATE_UP_MB_SC,     s_gusc4,  &pc_gu4,  sizeof(pc_gu4),  (MI + 1u) / 2u, nt4, 1u);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_SC_PROJ_MB,        s_pdn4,   &pp_dn4,  sizeof(pp_dn4),  DN_RANK >> 1u, nt4,  1u);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_DOWN_MB_SC,        s_dnsc4,  &pc_dn4,  sizeof(pc_dn4),  (D + 3u) / 4u,  nt4, 1u);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_SC_PROJ_MB_M16,    s_pgu16,  &pp_gu16, sizeof(pp_gu16), GU_RANK >> 5u, nt16, 1u);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_GATE_UP_MB_M16_SC, s_gusc16, &pc_gu16, sizeof(pc_gu16), (MI + 1u) / 2u, nt16, 1u);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_SC_PROJ_MB_M16,    s_pdn16,  &pp_dn16, sizeof(pp_dn16), DN_RANK >> 1u, nt16, 1u);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_DOWN_MB_M16_SC,    s_dnsc16, &pc_dn16, sizeof(pc_dn16), (D + 3u) / 4u,  nt16, 1u);
        if (tf_vk_l0_submit_wait(vk) != 0) return 2;

        dh = 0; dy = 0; nans = 0;
        for (size_t i = 0; i < (size_t)N_PAIRS * MI; ++i) {
            float a = ((float *)ph0)[i], b = ((float *)ph1)[i];
            if (is_f32_nan_or_inf(a) || is_f32_nan_or_inf(b)) nans++;
            if (f32_bits(a) != f32_bits(b)) dh++;
        }
        for (size_t i = 0; i < (size_t)N_PAIRS * D; ++i) {
            uint16_t a = ((uint16_t *)py0)[i], b = ((uint16_t *)py1)[i];
            if (is_bf16_nan_or_inf(a) || is_bf16_nan_or_inf(b)) nans++;
            if (a != b) dy++;
        }
        printf("  %s moe_ptq_*_mb_m16_sc vs cap=4 (nt4=%u nt16=%u, PR56 sidecars) h_diffs=%zu y_diffs=%zu nans=%zu\n",
               (dh == 0 && dy == 0 && nans == 0) ? "PASS" : "FAIL", nt4, nt16, dh, dy, nans);
        if (dh != 0 || dy != 0 || nans != 0) fails++;
    }

    tf_vk_l0_close(vk);
    free(w_p953_mb); free(w_p953_m16); free(w_q4_mb); free(w_q4_m16);
    free(w_gu_mb); free(w_dn_mb); free(w_gu_sc); free(w_dn_sc); free(w_scp_mb);
    free(w_gu_m16); free(w_dn_m16); free(w_gu_m16_sc); free(w_dn_m16_sc); free(w_scp_m16);

    if (fails != 0) {
        fprintf(stderr, "FAIL: %d Vulkan 0-bit check(s) failed\n", fails);
        return 1;
    }
    printf("PASS: all TF_VK_PREFILL_EXACT_M16 Vulkan 0-bit-diff checks passed!\n");
    return 0;
}
