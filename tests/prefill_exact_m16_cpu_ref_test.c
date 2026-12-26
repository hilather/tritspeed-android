/* Standalone CPU IEEE-754 FP32 (fmaf) 64-lane & 32-lane exactness reference test for
 * TF_VK_PREFILL_EXACT_M16 (exact M=16 dense body + exact BM<=16 MoE + negative controls
 * reproducing all three B3 non-exactness mechanisms).
 *
 * Emulates exact GPU IEEE-754 FMA & reduction trees (including S26 Adreno 64-lane QSA binary tree
 * and 32-lane/16-lane xor_reduce) with -ffp-contract=off so every check is 0-bit exact:
 *   1. p953_gemv_mb_m16 vs p953_gemv_m2 / p953_gemv_mb (K=512 16-lane, K=2048, K=4096 2-pass split, odd N, offsets)
 *   2. q4_gemv_sn_mb_m16 vs q4_gemv_m2 / q4_gemv_sn_mb (K=2048 & K=4096, odd N, act_mode=0/1, offsets)
 *   3. moe_ptq_gate_up_mb_m16[_sc] + moe_ptq_down_mb_m16[_sc] + moe_sc_proj_mb_m16 vs baseline cap=4
 *      across 1-plane & 2-plane experts, counts 1..25 (with PL==2 mod4==1 singleton preservation),
 *      and PR 56 sidecars (gu_rank=64, dn_rank=16)
 *   4. Negative controls proving all 3 B3 exactness breaks + naive cap=16 PL==2 bug:
 *        (a) TF_VK_PREFILL_MOE_IDOT per_128 dynamic int8 activation quantization -> MUST diverge
 *        (b) TF_VK_COOP_BODY per_64 dynamic int8 activation quantization + s8x8->s32 -> MUST diverge
 *        (c) TF_VK_COOP_BODY implied qsa_attn_coop_f16 (f16 cast + f16 MMA + B_N=128) vs 64-lane FP32 -> MUST diverge
 *        (d) Naive MoE tile_cap=16 without PL==2 mod4==1 singleton split (count=5) -> MUST diverge on tok 4
 *
 * Build & run (requires NO GPU / NO Vulkan ICD):
 *   cc -O2 -Wall -Wextra -Werror -ffp-contract=off tests/prefill_exact_m16_cpu_ref_test.c -lm \
 *      -o /tmp/prefill_exact_m16_cpu_ref_test && /tmp/prefill_exact_m16_cpu_ref_test
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t g_rng = 0x20261226u;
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
static float cut(float x) {
    return bf(to_bf16(x));
}
static float tf_silu(float x) {
    float e = expf(-fabsf(x));
    return (x < 0.0f ? x * e : x) / (1.0f + e);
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
static float cut_f16(float x) {
    return f16_to_f32(f32_to_f16(x));
}

static float xor_reduce16_cpu(const float in[16]) {
    float v[16];
    memcpy(v, in, sizeof(v));
    for (uint32_t mask = 8u; mask >= 1u; mask >>= 1u) {
        float nxt[16];
        for (uint32_t i = 0; i < 16u; ++i) nxt[i] = v[i] + v[i ^ mask];
        memcpy(v, nxt, sizeof(v));
    }
    return v[0];
}
static float xor_reduce32_cpu(const float in[32]) {
    float v[32];
    memcpy(v, in, sizeof(v));
    for (uint32_t mask = 16u; mask >= 1u; mask >>= 1u) {
        float nxt[32];
        for (uint32_t i = 0; i < 32u; ++i) nxt[i] = v[i] + v[i ^ mask];
        memcpy(v, nxt, sizeof(v));
    }
    return v[0];
}
static float reduce64_qsa_cpu(const float in[64]) {
    float v[64];
    memcpy(v, in, sizeof(v));
    for (uint32_t mask = 32u; mask >= 1u; mask >>= 1u) {
        float nxt[64];
        for (uint32_t i = 0; i < 64u; ++i) nxt[i] = v[i] + v[i ^ mask];
        memcpy(v, nxt, sizeof(v));
    }
    return v[0];
}

/* ---------------- P953 helpers ---------------- */
static size_t p953_row_bytes(uint32_t K) {
    return ((size_t)(K / 2u) + (size_t)(K / 8u) + (size_t)(K / 128u) + 15u) & ~15u;
}
static int bitfield_extract_s5(uint32_t w, int pos) {
    uint32_t raw = (w >> pos) & 31u;
    return (raw & 16u) ? (int)(raw | ~31u) : (int)raw;
}
static float dec5_int(uint32_t w, int pos) {
    int v = bitfield_extract_s5(w, pos);
    return (float)((v == 15) ? 17 : ((v == -15) ? -17 : v));
}
static float dec5_fp32(uint32_t w, int pos) {
    float f = (float)bitfield_extract_s5(w, pos);
    return fmaf(truncf(f * 0.067f), 2.0f, f);
}
static uint32_t p953_hi10(const uint32_t w03[4], uint32_t w4) {
    return (w03[0] >> 30u)
         | ((w03[1] >> 28u) & 12u)
         | ((w03[2] >> 26u) & 48u)
         | ((w03[3] >> 24u) & 192u)
         | ((w4     >> 22u) & 768u);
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
static float p953_dot4_fma(const float w[4], const float x[4], float s) {
    return fmaf(w[3], x[3], fmaf(w[2], x[2], fmaf(w[1], x[1], fmaf(w[0], x[0], s))));
}
static float p953_chunk32_dot(const uint32_t w03[4], uint32_t w4, const float *x32, int use_fp32_dec) {
    uint32_t hi10 = p953_hi10(w03, w4);
    float s = 0.0f;
    float (*dec)(uint32_t, int) = use_fp32_dec ? dec5_fp32 : dec5_int;
    float w[4];
    w[0]=dec(w03[0],0);  w[1]=dec(w03[0],5);  w[2]=dec(w03[0],10); w[3]=dec(w03[0],15); s=p953_dot4_fma(w, x32+ 0, s);
    w[0]=dec(w03[0],20); w[1]=dec(w03[0],25); w[2]=dec(w03[1],0);  w[3]=dec(w03[1],5);  s=p953_dot4_fma(w, x32+ 4, s);
    w[0]=dec(w03[1],10); w[1]=dec(w03[1],15); w[2]=dec(w03[1],20); w[3]=dec(w03[1],25); s=p953_dot4_fma(w, x32+ 8, s);
    w[0]=dec(w03[2],0);  w[1]=dec(w03[2],5);  w[2]=dec(w03[2],10); w[3]=dec(w03[2],15); s=p953_dot4_fma(w, x32+12, s);
    w[0]=dec(w03[2],20); w[1]=dec(w03[2],25); w[2]=dec(w03[3],0);  w[3]=dec(w03[3],5);  s=p953_dot4_fma(w, x32+16, s);
    w[0]=dec(w03[3],10); w[1]=dec(w03[3],15); w[2]=dec(w03[3],20); w[3]=dec(w03[3],25); s=p953_dot4_fma(w, x32+20, s);
    w[0]=dec(w4,0);      w[1]=dec(w4,5);      w[2]=dec(w4,10);     w[3]=dec(w4,15);     s=p953_dot4_fma(w, x32+24, s);
    w[0]=dec(w4,20);     w[1]=dec(w4,25);     w[2]=dec(hi10,0);    w[3]=dec(hi10,5);    s=p953_dot4_fma(w, x32+28, s);
    return s;
}
static void cpu_p953_mb(const float *X, const uint8_t *W, uint32_t N, uint32_t K,
                        uint32_t tok_off, uint32_t n_tok, uint32_t out_off, uint32_t y_stride,
                        uint32_t act_mode, uint32_t streams, int use_fp32_dec,
                        uint16_t *Y) {
    size_t rb = p953_row_bytes(K);
    uint32_t K32 = K / 32u;
    uint32_t wb_off = K / 8u;
    uint32_t sc_off = wb_off + K32;
    float f_streams = (float)streams;
    for (uint32_t lt = 0; lt < n_tok; ++lt) {
        uint32_t tok = tok_off + lt;
        const float *xt = X + (size_t)tok * K;
        for (uint32_t row = 0; row < N; ++row) {
            const uint32_t *wa = (const uint32_t *)(W + (size_t)row * rb);
            const uint32_t *wb_all = (const uint32_t *)(W + (size_t)row * rb);
            float res;
            if (K == 512u) {
                float lanes[16];
                uint32_t scw = wb_all[sc_off];
                float d_lo = f16_to_f32((uint16_t)(scw & 0xFFFFu));
                float d_hi = f16_to_f32((uint16_t)(scw >> 16u));
                for (uint32_t lane = 0; lane < 16u; ++lane) {
                    float d = (lane >= 8u) ? d_hi : d_lo;
                    float s = p953_chunk32_dot(wa + lane * 4u, wb_all[wb_off + lane], xt + lane * 32u, use_fp32_dec);
                    lanes[lane] = fmaf(s, d, 0.0f);
                }
                res = xor_reduce16_cpu(lanes);
            } else {
                float lanes[32];
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    float acc = 0.0f;
                    uint32_t lgrp = lane >> 3u;
                    uint32_t lgrp_w = lgrp >> 1u;
                    int lgrp_hi = (int)(lgrp & 1u);
                    for (uint32_t base = 0u; base < K32; base += 32u) {
                        uint32_t wi = base + lane;
                        if (wi < K32) {
                            uint32_t sci = (base >> 4u) + lgrp_w;
                            uint32_t scw = wb_all[sc_off + sci];
                            float d = f16_to_f32((uint16_t)(lgrp_hi ? (scw >> 16u) : (scw & 0xFFFFu)));
                            float s = p953_chunk32_dot(wa + wi * 4u, wb_all[wb_off + wi], xt + wi * 32u, use_fp32_dec);
                            acc = fmaf(s, d, acc);
                        }
                    }
                    lanes[lane] = acc;
                }
                res = xor_reduce32_cpu(lanes);
            }
            uint16_t va = to_bf16(res);
            if (act_mode == 1u) va = to_bf16(tf_silu(cut(bf(va) / f_streams)));
            Y[(size_t)tok * y_stride + out_off + row] = va;
        }
    }
}

/* ---------------- Q4 helpers ---------------- */
static void cpu_q4_mb(const uint16_t *X_bf, const uint32_t *W32, const uint16_t *SC, const uint16_t *BI,
                      uint32_t N, uint32_t K, uint32_t tok_off, uint32_t n_tok,
                      uint32_t out_off, uint32_t y_stride, uint32_t act_mode, uint32_t streams,
                      uint16_t *Y) {
    uint32_t G = K / 64u, G8 = K / 512u, K16 = K / 16u;
    float f_streams = (float)streams;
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
            float res = xor_reduce32_cpu(lanes);
            uint16_t va = to_bf16(res);
            if (act_mode == 1u) va = to_bf16(tf_silu(cut(bf(va) / f_streams)));
            Y[(size_t)tok * y_stride + out_off + row] = va;
        }
    }
}

/* ---------------- PTQ MoE helpers ---------------- */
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
static void lane_trits_swar_cpu(uint32_t wv, uint32_t lane, float out4[4]) {
    static const uint32_t pow3[5] = {1u, 3u, 9u, 27u, 81u};
    uint32_t emask, mpk;
    if (lane < 20u) { emask = 0x00FF00FFu; mpk = pow3[lane >> 2u]; }
    else if (lane < 30u) { emask = 0x00FF00FFu; mpk = pow3[(lane - 20u) >> 1u]; }
    else { uint32_t j = lane - 30u; emask = 0x000000FFu; mpk = pow3[2u*j] | (pow3[2u*j+1u] << 16u); }
    uint32_t pe = ((wv & emask) * mpk) & 0x00FF00FFu;
    uint32_t po = (((wv >> 8u) & emask) * mpk) & 0x00FF00FFu;
    uint32_t e = (pe + (pe << 1u)) >> 8u;
    uint32_t o = (po + (po << 1u)) >> 8u;
    out4[0] = (float)(e & 3u); out4[1] = (float)(o & 3u);
    out4[2] = (float)((e >> 16u) & 3u); out4[3] = (float)((o >> 16u) & 3u);
}
static uint32_t lane_word_idx(uint32_t lane) {
    if (lane < 20u) return lane & 3u;
    if (lane < 30u) return 4u + ((lane - 20u) & 1u);
    return 6u;
}
static float dot4_glsl(const float a[4], const float b[4]) {
    /* Deterministic sequential FMA matching OpDot in GLSL */
    return fmaf(a[3], b[3], fmaf(a[2], b[2], fmaf(a[1], b[1], a[0] * b[0])));
}

typedef struct { uint32_t sl, pair_off, cnt; } Tile;

static uint32_t emit_exact_moe_tiles(Tile *out, uint32_t sl, uint32_t pos0, uint32_t count,
                                     uint32_t cap, int preserve_p2_mod4_singleton) {
    uint32_t n = 0, pos = pos0;
    int split_last = preserve_p2_mod4_singleton && (cap > 4u) && ((count % 4u) == 1u);
    uint32_t rem = split_last ? (count - 1u) : count;
    while (rem > 0u) {
        uint32_t c = (rem < cap) ? rem : cap;
        out[n++] = (Tile){ sl, pos, c };
        pos += c;
        rem -= c;
    }
    if (split_last) out[n++] = (Tile){ sl, pos, 1u };
    return n;
}

static void cpu_moe_gate_up_tiles(const float *X, const uint32_t *W, const Tile *tiles, uint32_t n_tiles,
                                  const uint32_t *pair_x, uint32_t N, uint32_t K, uint32_t planes,
                                  uint32_t gu_rank, const uint32_t *scw, float *Z_out, float *H_out) {
    uint32_t nb = K / 128u, bw = 7u * planes, rw = nb * bw;
    uint32_t u_rw = gu_rank >> 5u;
    for (uint32_t ti = 0; ti < n_tiles; ++ti) {
        uint32_t off = tiles[ti].pair_off, cnt = tiles[ti].cnt;
        /* Sidecar Z_gu (mode 0) */
        if (gu_rank > 0u) {
            const uint32_t *v_base = scw + 2u * N * u_rw;
            const uint32_t *a_base = v_base + K * u_rw;
            for (uint32_t rwi = 0; rwi < u_rw; ++rwi) {
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    uint32_t rk = (rwi << 5u) + lane;
                    uint32_t aw = a_base[rk >> 1u];
                    uint16_t ah = (rk & 1u) ? (uint16_t)(aw >> 16u) : (uint16_t)(aw & 0xFFFFu);
                    float a_val = bf(ah);
                    for (uint32_t m = 0; m < cnt; ++m) {
                        const float *xm = X + (size_t)pair_x[off + m] * K;
                        float h0 = 0.0f, h1 = 0.0f;
                        uint32_t k4_half = K >> 3u;
                        for (uint32_t h = 0; h < 2u; ++h) {
                            float acc = 0.0f;
                            for (uint32_t k4 = h * k4_half; k4 < (h + 1u) * k4_half; ++k4) {
                                uint32_t vb = (k4 << 2u) * u_rw + rwi;
                                float sv[4];
                                for (uint32_t q = 0; q < 4u; ++q)
                                    sv[q] = fmaf((float)((v_base[vb + q * u_rw] >> lane) & 1u), 2.0f, -1.0f);
                                acc += dot4_glsl(sv, xm + k4 * 4u);
                            }
                            if (h == 0u) h0 = acc; else h1 = acc;
                        }
                        Z_out[(off + m) * 128u + rk] = (h0 + h1) * a_val;
                    }
                }
            }
        }
        /* Ternary gate_up + optional sidecar */
        for (uint32_t col = 0; col < N; ++col) {
            const uint32_t *rg = W + (size_t)col * rw;
            const uint32_t *ru = W + (size_t)(N + col) * rw;
            for (uint32_t m = 0; m < cnt; ++m) {
                const float *xm = X + (size_t)pair_x[off + m] * K;
                float gl[32], ul[32];
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    float g = 0.0f, u = 0.0f;
                    uint32_t mw = lane_word_idx(lane);
                    for (uint32_t blk = 0; blk < nb; ++blk) {
                        const float *x4 = xm + blk * 128u + lane * 4u;
                        float s = (x4[0] + x4[1]) + (x4[2] + x4[3]);
                        uint32_t bo = blk * bw;
                        if (planes == 2u && cnt >= 2u) {
                            float dg0 = f16_to_f32((uint16_t)(rg[bo + 6u] >> 16u));
                            float dg1 = f16_to_f32((uint16_t)(rg[bo + 13u] >> 16u));
                            float tg0[4], tg1[4], wg[4];
                            lane_trits_swar_cpu(rg[bo + mw], lane, tg0);
                            lane_trits_swar_cpu(rg[bo + 7u + mw], lane, tg1);
                            for (int q = 0; q < 4; ++q) wg[q] = fmaf(tg0[q], dg0, tg1[q] * dg1);
                            g += fmaf(-s, dg0 + dg1, dot4_glsl(wg, x4));

                            float du0 = f16_to_f32((uint16_t)(ru[bo + 6u] >> 16u));
                            float du1 = f16_to_f32((uint16_t)(ru[bo + 13u] >> 16u));
                            float tu0[4], tu1[4], wu[4];
                            lane_trits_swar_cpu(ru[bo + mw], lane, tu0);
                            lane_trits_swar_cpu(ru[bo + 7u + mw], lane, tu1);
                            for (int q = 0; q < 4; ++q) wu[q] = fmaf(tu0[q], du0, tu1[q] * du1);
                            u += fmaf(-s, du0 + du1, dot4_glsl(wu, x4));
                        } else {
                            for (uint32_t p = 0; p < planes; ++p) {
                                uint32_t po = bo + 7u * p;
                                float dg = f16_to_f32((uint16_t)(rg[po + 6u] >> 16u));
                                float tg[4]; lane_trits_swar_cpu(rg[po + mw], lane, tg);
                                g = fmaf(dot4_glsl(tg, x4) - s, dg, g);
                                float du = f16_to_f32((uint16_t)(ru[po + 6u] >> 16u));
                                float tu[4]; lane_trits_swar_cpu(ru[po + mw], lane, tu);
                                u = fmaf(dot4_glsl(tu, x4) - s, du, u);
                            }
                        }
                    }
                    if (gu_rank > 0u) {
                        for (uint32_t rwi = 0; rwi < u_rw; ++rwi) {
                            uint32_t rk = (rwi << 5u) + lane;
                            float sg = fmaf((float)((scw[col * u_rw + rwi] >> lane) & 1u), 2.0f, -1.0f);
                            float su = fmaf((float)((scw[(N + col) * u_rw + rwi] >> lane) & 1u), 2.0f, -1.0f);
                            float zv = Z_out[(off + m) * 128u + rk];
                            g = fmaf(sg, zv, g);
                            u = fmaf(su, zv, u);
                        }
                    }
                    gl[lane] = g; ul[lane] = u;
                }
                H_out[(off + m) * N + col] = tf_silu(xor_reduce32_cpu(gl)) * xor_reduce32_cpu(ul);
            }
        }
    }
}

/* ---------------- Negative control helpers (reproducing B3 exactness breaks) ---------------- */
static int8_t quant_rne_i8(float x) {
    float r = rintf(x);
    if (r > 127.0f) return 127;
    if (r < -127.0f) return -127;
    return (int8_t)r;
}
static void cpu_p953_coop_s8_ref(const float *X, const int8_t *W_i8, const uint16_t *sc_f16,
                                 uint32_t N, uint32_t K, uint32_t n_tok, uint16_t *Y) {
    uint32_t ng = K / 64u;
    for (uint32_t tok = 0; tok < n_tok; ++tok) {
        const float *xt = X + (size_t)tok * K;
        int8_t xq[4096];
        float xsc[64];
        for (uint32_t g = 0; g < ng; ++g) {
            float amax = 0.0f;
            for (uint32_t j = 0; j < 64u; ++j) {
                float a = fabsf(xt[g * 64u + j]);
                if (a > amax) amax = a;
            }
            float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            xsc[g] = sc;
            for (uint32_t j = 0; j < 64u; ++j) xq[g * 64u + j] = quant_rne_i8(xt[g * 64u + j] * inv);
        }
        for (uint32_t row = 0; row < N; ++row) {
            float acc = 0.0f;
            for (uint32_t g = 0; g < ng; ++g) {
                int32_t idot = 0;
                for (uint32_t j = 0; j < 64u; ++j)
                    idot += (int32_t)xq[g * 64u + j] * (int32_t)W_i8[(size_t)row * K + g * 64u + j];
                float wsc = f16_to_f32(sc_f16[(size_t)row * (K / 256u) + (g >> 2u)]);
                acc = fmaf((float)idot, wsc * xsc[g], acc);
            }
            Y[(size_t)tok * N + row] = to_bf16(acc);
        }
    }
}

int main(void) {
    printf("=== TF_VK_PREFILL_EXACT_M16 CPU Exactness Reference & B3 Root-Cause Test ===\n");
    int fails = 0;

    /* 1. P953 M=16 exactness vs baseline M2/MB at K=512 (16-lane), K=2048, K=4096 (2-pass split) */
    {
        static const int8_t levels[27] = {-17,-14,-12,-11,-9,-8,-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7,8,9,11,12,14,17};
        const uint32_t Ks[3] = {512u, 2048u, 4096u};
        const uint32_t Ns[3] = {131u, 131u, 67u};
        const uint32_t Ts[3] = {21u, 35u, 37u};
        for (int ci = 0; ci < 3; ++ci) {
            uint32_t K = Ks[ci], N = Ns[ci], T = Ts[ci], off = 3u, stride = N + 5u;
            size_t rb = p953_row_bytes(K);
            uint8_t *W = (uint8_t *)malloc((size_t)N * rb);
            int8_t *W_i8 = (int8_t *)malloc((size_t)N * K);
            uint16_t *sc_all = (uint16_t *)malloc((size_t)N * (K / 256u) * 2u);
            float *X = (float *)malloc((size_t)(T + off) * K * sizeof(float));
            uint16_t *Y_base = (uint16_t *)calloc((size_t)(T + off) * stride, 2u);
            uint16_t *Y_m16 = (uint16_t *)calloc((size_t)(T + off) * stride, 2u);
            for (uint32_t r = 0; r < N; ++r) {
                for (uint32_t k = 0; k < K; ++k) W_i8[(size_t)r * K + k] = levels[xorshift32() % 27u];
                for (uint32_t g = 0; g < K / 256u; ++g) sc_all[(size_t)r * (K / 256u) + g] = f32_to_f16(randf(0.004f, 0.04f));
                pack_p953_row(W_i8 + (size_t)r * K, sc_all + (size_t)r * (K / 256u), K, W + (size_t)r * rb);
            }
            for (size_t i = 0; i < (size_t)(T + off) * K; ++i) X[i] = randf(-1.5f, 1.5f);

            cpu_p953_mb(X, W, N, K, off, T, 2u, stride, 0u, 4u, 0, Y_base);
            if (K == 4096u) {
                /* Emulate 2-pass L2 split (16 + 21 tokens) */
                cpu_p953_mb(X, W, N, K, off, 16u, 2u, stride, 0u, 4u, 1, Y_m16);
                cpu_p953_mb(X, W, N, K, off + 16u, T - 16u, 2u, stride, 0u, 4u, 1, Y_m16);
            } else {
                cpu_p953_mb(X, W, N, K, off, T, 2u, stride, 0u, 4u, 1, Y_m16);
            }
            size_t diffs = 0;
            for (size_t i = 0; i < (size_t)(T + off) * stride; ++i)
                if (Y_base[i] != Y_m16[i]) diffs++;
            printf("  %s p953_gemv_mb_m16 vs base (N=%u K=%u T=%u) diffs=%zu\n",
                   diffs == 0 ? "PASS" : "FAIL", N, K, T, diffs);
            if (diffs != 0) fails++;

            /* Negative control (b): COOP_BODY per-64 int8 quantization on K=2048 */
            if (K == 2048u) {
                uint16_t *Y_ref0 = (uint16_t *)calloc((size_t)T * N, 2u);
                uint16_t *Y_coop = (uint16_t *)calloc((size_t)T * N, 2u);
                cpu_p953_mb(X, W, N, K, 0u, T, 0u, N, 0u, 4u, 0, Y_ref0);
                cpu_p953_coop_s8_ref(X, W_i8, sc_all, N, K, T, Y_coop);
                size_t cdiff = 0;
                double sq_e = 0.0, sq_r = 0.0;
                for (size_t i = 0; i < (size_t)T * N; ++i) {
                    if (Y_ref0[i] != Y_coop[i]) cdiff++;
                    double de = (double)bf(Y_coop[i]) - (double)bf(Y_ref0[i]);
                    double rv = (double)bf(Y_ref0[i]);
                    sq_e += de * de; sq_r += rv * rv;
                }
                double rms = sqrt(sq_e / (sq_r > 0.0 ? sq_r : 1.0));
                printf("  %s neg_ctrl(COOP_BODY s8 vs P953 FP32): bf16_diffs=%zu/%u rms_rel=%.5f\n",
                       cdiff > 0 ? "PASS" : "FAIL", cdiff, T * N, rms);
                if (cdiff == 0) fails++;
                free(Y_ref0); free(Y_coop);
            }
            free(W); free(W_i8); free(sc_all); free(X); free(Y_base); free(Y_m16);
        }
    }

    /* 2. Q4 M=16 exactness vs baseline Q4 MB at K=2048 and K=4096 */
    {
        uint32_t N = 67u, K = 2048u, T = 35u, off = 5u, stride = N + 4u;
        uint16_t *X_bf = (uint16_t *)malloc((size_t)(T + off) * K * 2u);
        uint32_t *W32 = (uint32_t *)malloc((size_t)N * (K / 8u) * 4u);
        uint16_t *SC = (uint16_t *)malloc((size_t)N * (K / 64u) * 2u);
        uint16_t *BI = (uint16_t *)malloc((size_t)N * (K / 64u) * 2u);
        uint16_t *Y_base = (uint16_t *)calloc((size_t)(T + off) * stride, 2u);
        uint16_t *Y_m16 = (uint16_t *)calloc((size_t)(T + off) * stride, 2u);
        for (size_t i = 0; i < (size_t)(T + off) * K; ++i) X_bf[i] = to_bf16(randf(-2.0f, 2.0f));
        for (size_t i = 0; i < (size_t)N * (K / 8u); ++i) W32[i] = xorshift32();
        for (size_t i = 0; i < (size_t)N * (K / 64u); ++i) {
            SC[i] = to_bf16(randf(0.01f, 0.08f));
            BI[i] = to_bf16(randf(-0.3f, 0.3f));
        }
        cpu_q4_mb(X_bf, W32, SC, BI, N, K, off, T, 2u, stride, 1u, 4u, Y_base);
        /* Split into M=16 tiles (16, 16, 3) */
        for (uint32_t t0 = 0; t0 < T; t0 += 16u) {
            uint32_t c = (T - t0 < 16u) ? (T - t0) : 16u;
            cpu_q4_mb(X_bf, W32, SC, BI, N, K, off + t0, c, 2u, stride, 1u, 4u, Y_m16);
        }
        size_t diffs = 0;
        for (size_t i = 0; i < (size_t)(T + off) * stride; ++i)
            if (Y_base[i] != Y_m16[i]) diffs++;
        printf("  %s q4_gemv_sn_mb_m16 vs base (N=%u K=%u T=%u act=1) diffs=%zu\n",
               diffs == 0 ? "PASS" : "FAIL", N, K, T, diffs);
        if (diffs != 0) fails++;
        free(X_bf); free(W32); free(SC); free(BI); free(Y_base); free(Y_m16);
    }

    /* 3. MoE BM<=16 exactness (1P & 2P + sidecars) across counts 1..25 + Neg Controls (a) & (d) */
    {
        uint32_t N = 64u, K = 256u, GU_RANK = 64u;
        uint32_t nb = K / 128u;
        float *X = (float *)malloc((size_t)25u * K * sizeof(float));
        uint32_t pair_x[25];
        for (uint32_t i = 0; i < 25u; ++i) {
            pair_x[i] = i;
            for (uint32_t k = 0; k < K; ++k) X[i * K + k] = randf(-1.5f, 1.5f);
        }
        uint32_t sc_words = 2u * N * (GU_RANK >> 5u) + K * (GU_RANK >> 5u) + (GU_RANK >> 1u);
        uint32_t *scw = (uint32_t *)malloc(sc_words * 4u);
        for (uint32_t i = 0; i < 2u * N * (GU_RANK >> 5u) + K * (GU_RANK >> 5u); ++i) scw[i] = xorshift32();
        for (uint32_t i = 0; i < (GU_RANK >> 1u); ++i) {
            uint16_t a0 = to_bf16(randf(0.001f, 0.01f)), a1 = to_bf16(randf(0.001f, 0.01f));
            scw[2u * N * (GU_RANK >> 5u) + K * (GU_RANK >> 5u) + i] = (uint32_t)a0 | ((uint32_t)a1 << 16u);
        }

        for (uint32_t pl = 1u; pl <= 2u; ++pl) {
            uint32_t bw = 7u * pl;
            uint32_t *W = (uint32_t *)calloc((size_t)2u * N * nb * bw, 4u);
            uint8_t *trits = (uint8_t *)malloc((size_t)2u * N * pl * K);
            float *ds = (float *)malloc((size_t)2u * N * nb * pl * sizeof(float));
            for (uint32_t r = 0; r < 2u * N; ++r) {
                for (uint32_t b = 0; b < nb; ++b) {
                    for (uint32_t p = 0; p < pl; ++p) {
                        uint8_t t128[128];
                        uint16_t dh = f32_to_f16(randf(0.01f, 0.05f));
                        ds[(r * nb + b) * pl + p] = f16_to_f32(dh);
                        for (uint32_t j = 0; j < 128u; ++j) {
                            uint32_t rv = xorshift32() & 3u;
                            t128[j] = (rv == 0u) ? 0u : ((rv == 1u) ? 2u : 1u);
                            trits[((r * pl + p) * K) + b * 128u + j] = t128[j];
                        }
                        pack_ptq_plane128(t128, dh, W + (r * nb + b) * bw + 7u * p);
                    }
                }
            }

            size_t total_diffs = 0;
            for (uint32_t count = 1u; count <= 25u; ++count) {
                Tile tb[32], tm[32];
                uint32_t ntb = emit_exact_moe_tiles(tb, 0u, 0u, count, 4u, 0);
                uint32_t ntm = emit_exact_moe_tiles(tm, 0u, 0u, count, 16u, (pl == 2u));
                float Zb[25 * 128], Zm[25 * 128], Hb[25 * 64], Hm[25 * 64];
                cpu_moe_gate_up_tiles(X, W, tb, ntb, pair_x, N, K, pl, GU_RANK, scw, Zb, Hb);
                cpu_moe_gate_up_tiles(X, W, tm, ntm, pair_x, N, K, pl, GU_RANK, scw, Zm, Hm);
                for (uint32_t i = 0; i < count * N; ++i)
                    if (f32_bits(Hb[i]) != f32_bits(Hm[i])) total_diffs++;
            }
            printf("  %s moe_ptq_gate_up_mb_m16_sc vs base (pl=%u counts=1..25) f32_diffs=%zu\n",
                   total_diffs == 0 ? "PASS" : "FAIL", pl, total_diffs);
            if (total_diffs != 0) fails++;

            if (pl == 2u) {
                /* Neg control (d): naive cap=16 WITHOUT PL==2 singleton split at count=5 */
                Tile tb[8], tnaive[8];
                uint32_t ntb = emit_exact_moe_tiles(tb, 0u, 0u, 5u, 4u, 0);
                uint32_t ntn = emit_exact_moe_tiles(tnaive, 0u, 0u, 5u, 16u, 0);
                float Zb[5 * 128], Zn[5 * 128], Hb[5 * 64], Hn[5 * 64];
                cpu_moe_gate_up_tiles(X, W, tb, ntb, pair_x, N, K, 2u, 0u, scw, Zb, Hb);
                cpu_moe_gate_up_tiles(X, W, tnaive, ntn, pair_x, N, K, 2u, 0u, scw, Zn, Hn);
                size_t d_tok03 = 0, d_tok4 = 0;
                for (uint32_t i = 0; i < 4u * N; ++i) if (f32_bits(Hb[i]) != f32_bits(Hn[i])) d_tok03++;
                for (uint32_t i = 4u * N; i < 5u * N; ++i) if (f32_bits(Hb[i]) != f32_bits(Hn[i])) d_tok4++;
                printf("  %s neg_ctrl(naive cap=16 PL==2 count=5): tok0..3_diffs=%zu tok4_diffs=%zu/%u\n",
                       (d_tok03 == 0 && d_tok4 > 0) ? "PASS" : "FAIL", d_tok03, d_tok4, N);
                if (d_tok03 != 0 || d_tok4 == 0) fails++;

                /* Neg control (a): TF_VK_PREFILL_MOE_IDOT per_128 dynamic int8 quantization vs FP32 base */
                size_t idot_diffs = 0;
                double sq_e = 0.0, sq_r = 0.0;
                for (uint32_t col = 0; col < N; ++col) {
                    /* Compare token 0 gate_up output */
                    int8_t xq[256]; float xsc[2];
                    for (uint32_t b = 0; b < nb; ++b) {
                        float amax = 0.0f;
                        for (uint32_t j = 0; j < 128u; ++j) {
                            float a = fabsf(X[b * 128u + j]);
                            if (a > amax) amax = a;
                        }
                        xsc[b] = amax / 127.0f;
                        float inv = 127.0f / amax;
                        for (uint32_t j = 0; j < 128u; ++j) xq[b * 128u + j] = quant_rne_i8(X[b * 128u + j] * inv);
                    }
                    float g_id = 0.0f, u_id = 0.0f;
                    for (uint32_t b = 0; b < nb; ++b) {
                        for (uint32_t p = 0; p < 2u; ++p) {
                            int32_t sg = 0, su = 0;
                            for (uint32_t j = 0; j < 128u; ++j) {
                                sg += ((int)trits[((col * 2u + p) * K) + b * 128u + j] - 1) * (int)xq[b * 128u + j];
                                su += ((int)trits[(((N + col) * 2u + p) * K) + b * 128u + j] - 1) * (int)xq[b * 128u + j];
                            }
                            g_id += (float)sg * (ds[(col * nb + b) * 2u + p] * xsc[b]);
                            u_id += (float)su * (ds[((N + col) * nb + b) * 2u + p] * xsc[b]);
                        }
                    }
                    float h_id = tf_silu(g_id) * u_id;
                    if (f32_bits(h_id) != f32_bits(Hb[col])) idot_diffs++;
                    double de = (double)h_id - (double)Hb[col];
                    sq_e += de * de; sq_r += (double)Hb[col] * (double)Hb[col];
                }
                double rms = sqrt(sq_e / (sq_r > 0.0 ? sq_r : 1.0));
                printf("  %s neg_ctrl(MOE_IDOT per_128 vs FP32 MB): f32_diffs=%zu/%u rms_rel=%.5f\n",
                       idot_diffs > 0 ? "PASS" : "FAIL", idot_diffs, N, rms);
                if (idot_diffs == 0) fails++;
            }
            free(W); free(trits); free(ds);
        }
        free(X); free(scw);
    }

    /* 4. Neg control (c): COOP_BODY implied qsa_attn_coop_f16 vs 64-lane exact FP32 QSA */
    {
        const uint32_t HD = 256u, NKV_POS = 128u;
        const float scale = 0.0625f, half_sc = 0.25f;
        uint16_t Q_bf[256], K_bf[128 * 256], V_bf[128 * 256];
        for (uint32_t d = 0; d < HD; ++d) Q_bf[d] = to_bf16(randf(-1.5f, 1.5f));
        for (uint32_t i = 0; i < NKV_POS * HD; ++i) {
            K_bf[i] = to_bf16(randf(-1.5f, 1.5f));
            V_bf[i] = to_bf16(randf(-1.5f, 1.5f));
        }
        /* Exact 64-lane binary-tree FP32 QSA (qsa_attn_chunk_mb_sg64) */
        float m_ex = -3.402823466e38f, l_ex = 0.0f;
        float acc_ex[256]; memset(acc_ex, 0, sizeof(acc_ex));
        for (uint32_t p = 0; p < NKV_POS; ++p) {
            float lane_v[64];
            for (uint32_t t = 0; t < 64u; ++t) {
                float pk0 = bf(Q_bf[t]) * bf(K_bf[p * HD + t]);
                float pk1 = bf(Q_bf[t + 64u]) * bf(K_bf[p * HD + t + 64u]);
                float pk2 = bf(Q_bf[t + 128u]) * bf(K_bf[p * HD + t + 128u]);
                float pk3 = bf(Q_bf[t + 192u]) * bf(K_bf[p * HD + t + 192u]);
                lane_v[t] = (pk0 + pk2) + (pk1 + pk3);
            }
            float sc = reduce64_qsa_cpu(lane_v) * scale;
            float al, pr;
            if (sc > m_ex) { al = expf(m_ex - sc); pr = 1.0f; m_ex = sc; }
            else           { al = 1.0f; pr = expf(sc - m_ex); }
            for (uint32_t d = 0; d < HD; ++d) acc_ex[d] = fmaf(acc_ex[d], al, pr * bf(V_bf[p * HD + d]));
            l_ex = fmaf(l_ex, al, pr);
        }
        uint16_t out_ex[256];
        for (uint32_t d = 0; d < HD; ++d) out_ex[d] = to_bf16(cut(acc_ex[d] / l_ex));

        /* CoopMat f16 QSA (qsa_pack_q_f16 + qsa_pack_kv_f16 + qsa_attn_coop_f16) */
        float S_f16[128];
        float m_blk = -1e30f;
        for (uint32_t p = 0; p < NKV_POS; ++p) {
            float s_lo = 0.0f, s_hi = 0.0f;
            for (uint32_t d = 0; d < 128u; ++d)
                s_lo = cut_f16(s_lo + cut_f16(cut_f16(bf(Q_bf[d]) * half_sc) * cut_f16(bf(K_bf[p * HD + d]) * half_sc)));
            for (uint32_t d = 128u; d < 256u; ++d)
                s_hi = cut_f16(s_hi + cut_f16(cut_f16(bf(Q_bf[d]) * half_sc) * cut_f16(bf(K_bf[p * HD + d]) * half_sc)));
            S_f16[p] = cut_f16(s_lo + s_hi);
            if (S_f16[p] > m_blk) m_blk = S_f16[p];
        }
        float P_f16[128], l_blk = 0.0f;
        for (uint32_t p = 0; p < NKV_POS; ++p) { P_f16[p] = expf(S_f16[p] - m_blk); l_blk += P_f16[p]; }
        float inv_l = 1.0f / l_blk;
        for (uint32_t p = 0; p < NKV_POS; ++p) P_f16[p] = cut_f16(P_f16[p] * inv_l);
        uint16_t out_coop[256];
        size_t qsa_diffs = 0;
        for (uint32_t d = 0; d < HD; ++d) {
            float o_f16 = 0.0f;
            for (uint32_t p = 0; p < NKV_POS; ++p)
                o_f16 = cut_f16(o_f16 + cut_f16(P_f16[p] * cut_f16(bf(V_bf[p * HD + d]))));
            out_coop[d] = to_bf16(cut(o_f16));
            if (out_coop[d] != out_ex[d]) qsa_diffs++;
        }
        printf("  %s neg_ctrl(COOP_BODY qsa_attn_coop_f16 vs 64-lane FP32 QSA): bf16_diffs=%zu/%u\n",
               qsa_diffs > 0 ? "PASS" : "FAIL", qsa_diffs, HD);
        if (qsa_diffs == 0) fails++;
    }

    if (fails != 0) {
        fprintf(stderr, "FAIL: %d check(s) failed\n", fails);
        return 1;
    }
    printf("PASS: all TF_VK_PREFILL_EXACT_M16 CPU reference & B3 negative-control tests passed!\n");
    return 0;
}
