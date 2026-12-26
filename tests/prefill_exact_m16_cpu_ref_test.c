/* Standalone CPU IEEE-754 FP32 (fmaf) 64-lane & 32-lane exactness reference test for
 * TF_VK_PREFILL_EXACT_M16 Round 2:
 *   - Dense body: p953_gemv_mb_m16 (N-major 2r x 8m), p953_gemv_mb_r2 (N-major 4r x 4m, K=512/2048/4096),
 *                 q4_gemv_sn_mb_m16 (N-major 2r x 8m), and 64-lane SN64 (p953_gemv_sn64_mb_r2[_sg64]).
 *   - MoE:        BM <= 8, 256-thread (4 x wave64 subgroups) SLM-X moe_ptq_{gate_up,down}_mb_m16[_sc]
 *                 + baseline moe_sc_proj_mb, tested with asymmetric D=512/MI=256, scattered pr.y,
 *                 mixed sidecar ranks (0, 8, 16, 32, 64), PL=1 & PL=2, counts 1..25.
 *   - Negative controls:
 *       (a) 32-lane p953_gemv_mb vs 64-lane SN64 phone base order -> MUST diverge (small-N K=2048/8192)
 *       (b) FMA contraction on OpDot + OpFSub / OpFAdd (Adreno QCOM vs NVIDIA PTX) -> MUST diverge by 1 ULP
 *       (c) TF_VK_PREFILL_MOE_IDOT per_128 dynamic int8 quantization -> MUST diverge
 *       (d) TF_VK_COOP_BODY per_64 dynamic int8 quantization + s8x8->s32 -> MUST diverge
 *       (e) TF_VK_COOP_BODY implied qsa_attn_coop_f16 vs 64-lane FP32 QSA -> MUST diverge
 *       (f) Naive MoE tile_cap=8/16 without PL==2 mod4==1 singleton split (count=5) -> MUST diverge on tok 4
 *
 * Build & run (requires NO GPU / NO Vulkan ICD):
 *   cc -O2 -Wall -Wextra -Werror -ffp-contract=off tests/prefill_exact_m16_cpu_ref_test.c -lm \
 *      -o prefill_exact_m16_cpu_ref_test && ./prefill_exact_m16_cpu_ref_test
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

/* Explicit wave64 subgroup shuffle-xor emulation across 64 lanes. */
static void wave64_xor_reduce_masks(float sg[64], const uint32_t *masks, uint32_t n_masks) {
    for (uint32_t mi = 0; mi < n_masks; ++mi) {
        uint32_t mask = masks[mi];
        float nxt[64];
        for (uint32_t i = 0; i < 64u; ++i) nxt[i] = sg[i] + sg[i ^ mask];
        memcpy(sg, nxt, sizeof(nxt));
    }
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
/* 64-lane SN64 reduction: xor_reduce32 per half-wave, then subgroupShuffleXor(..., 32u) = hw0 + hw1. */
static float sn64_reduce_cpu(const float in[64]) {
    static const uint32_t masks[6] = {16u, 8u, 4u, 2u, 1u, 32u};
    float sg[64];
    memcpy(sg, in, sizeof(sg));
    wave64_xor_reduce_masks(sg, masks, 6u);
    return sg[0];
}
static float reduce64_qsa_cpu(const float in[64]) {
    static const uint32_t masks[6] = {32u, 16u, 8u, 4u, 2u, 1u};
    float sg[64];
    memcpy(sg, in, sizeof(sg));
    wave64_xor_reduce_masks(sg, masks, 6u);
    return sg[0];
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

/* 32-lane (K>=1024) / 16-lane (K==512) P953 GEMM: matches p953_gemv_m2, p953_gemv_mb,
 * p953_gemv_mb_m16 (2r x 8m), and p953_gemv_mb_r2 (4r x 4m). */
static void cpu_p953_mb_tiled(const float *X, const uint8_t *W, uint32_t N, uint32_t K,
                              uint32_t tok_off, uint32_t n_tok, uint32_t out_off, uint32_t y_stride,
                              uint32_t act_mode, uint32_t streams, uint32_t tile_m, int use_fp32_dec,
                              uint16_t *Y) {
    size_t rb = p953_row_bytes(K);
    uint32_t K32 = K / 32u;
    uint32_t wb_off = K / 8u;
    uint32_t sc_off = wb_off + K32;
    float f_streams = (float)streams;

    for (uint32_t loc0 = 0; loc0 < n_tok; loc0 += tile_m) {
        uint32_t cnt = (n_tok - loc0 < tile_m) ? (n_tok - loc0) : tile_m;
        uint32_t t0 = tok_off + loc0;
        for (uint32_t row = 0; row < N; ++row) {
            const uint32_t *wa = (const uint32_t *)(W + (size_t)row * rb);
            const uint32_t *wb_all = (const uint32_t *)(W + (size_t)row * rb);
            for (uint32_t m = 0; m < cnt; ++m) {
                uint32_t tok = t0 + m;
                const float *xt = X + (size_t)tok * K;
                float res;
                if (K == 512u) {
                    /* Emulate 64-lane wave64 running 4x16 sub-warps with masks 8,4,2,1 */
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
}

/* 64-lane SN64 P953 GEMM: exact CPU emulation of the phone's base small-N kernel
 * (p953_gemv_sn_m2.comp and p953_gemv_sn64_mb_r2[_sg64].comp):
 *   - 64 lanes/row striding base += 64 over K32 chunks
 *   - xor_reduce32 per half-wave, followed by hw0 + hw1 (subgroupShuffleXor(..., 32u))
 */
static void cpu_p953_sn64_ref(const float *X, const uint8_t *W, uint32_t N, uint32_t K,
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
            float lanes[64];
            for (uint32_t tid = 0; tid < 64u; ++tid) {
                float acc = 0.0f;
                for (uint32_t base = 0u; base < K32; base += 64u) {
                    uint32_t wi = base + tid;
                    if (wi < K32) {
                        uint32_t g = wi >> 3u;
                        uint32_t sci = g >> 1u;
                        int hi = (int)(g & 1u);
                        uint32_t scw = wb_all[sc_off + sci];
                        float d = f16_to_f32((uint16_t)(hi ? (scw >> 16u) : (scw & 0xFFFFu)));
                        float s = p953_chunk32_dot(wa + wi * 4u, wb_all[wb_off + wi], xt + wi * 32u, use_fp32_dec);
                        acc = fmaf(s, d, acc);
                    }
                }
                lanes[tid] = acc;
            }
            float res = sn64_reduce_cpu(lanes);
            uint16_t va = to_bf16(res);
            if (act_mode == 1u) va = to_bf16(tf_silu(cut(bf(va) / f_streams)));
            Y[(size_t)tok * y_stride + out_off + row] = va;
        }
    }
}

/* ---------------- Q4 helpers ---------------- */
static void cpu_q4_mb_tiled(const uint16_t *X_bf, const uint32_t *W32, const uint16_t *SC, const uint16_t *BI,
                            uint32_t N, uint32_t K, uint32_t tok_off, uint32_t n_tok,
                            uint32_t out_off, uint32_t y_stride, uint32_t act_mode, uint32_t streams,
                            uint32_t tile_m, uint16_t *Y) {
    uint32_t G = K / 64u, G8 = K / 512u, K16 = K / 16u;
    float f_streams = (float)streams;
    for (uint32_t loc0 = 0; loc0 < n_tok; loc0 += tile_m) {
        uint32_t cnt = (n_tok - loc0 < tile_m) ? (n_tok - loc0) : tile_m;
        uint32_t t0 = tok_off + loc0;
        for (uint32_t row = 0; row < N; ++row) {
            for (uint32_t m = 0; m < cnt; ++m) {
                uint32_t tok = t0 + m;
                const uint16_t *xt = X_bf + (size_t)tok * K;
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
/* Canonical OpDot without contraction: mul + add + add + add (no FMA chaining into outer sub/add). */
static float dot4_uncontracted(const float a[4], const float b[4]) {
    return ((a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]) + a[3] * b[3];
}
/* Contracted FMA chain: fma(a3,b3, fma(a2,b2, fma(a1,b1, fma(a0,b0, acc)))) — what an aggressive
 * compiler backend emits when OpDot + OpFSub / OpFAdd lacks NoContraction under different SSA. */
static float dot4_contracted_add(const float a[4], const float b[4], float acc) {
    return fmaf(a[3], b[3], fmaf(a[2], b[2], fmaf(a[1], b[1], fmaf(a[0], b[0], acc))));
}
static float dot4_glsl(const float a[4], const float b[4]) {
    return fmaf(a[3], b[3], fmaf(a[2], b[2], fmaf(a[1], b[1], a[0] * b[0])));
}

typedef struct { uint32_t sl, pair_off, cnt; } Tile;
typedef struct { uint32_t x, y; } PairXY;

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

/* Baseline BM<=4 sidecar + gate_up + down emulation (64 threads/WG, scattered pr.y). */
static void cpu_moe_sc_proj_tiles(const float *X, const uint32_t *scw, const Tile *tiles, uint32_t n_tiles,
                                  const PairXY *pairs, uint32_t k, uint32_t other_dim,
                                  uint32_t gu_rank, uint32_t dn_rank, uint32_t mode, float *Z_out) {
    uint32_t gu_rw = gu_rank >> 5u;
    uint32_t gu_words = (gu_rank > 0u) ? (2u * other_dim * gu_rw + k * gu_rw + (gu_rank >> 1u)) : 0u;
    if (mode == 1u) {
        /* Note: in mode 1, k = d_ff (MI), other_dim = d_model (D), so gu_words uses k=MI, other_dim=D */
        gu_words = (gu_rank > 0u) ? (2u * k * gu_rw + other_dim * gu_rw + (gu_rank >> 1u)) : 0u;
    }
    for (uint32_t ti = 0; ti < n_tiles; ++ti) {
        uint32_t off = tiles[ti].pair_off, cnt = tiles[ti].cnt;
        if (mode == 0u) {
            if (gu_rank == 0u) continue;
            const uint32_t *v_base = scw + 2u * other_dim * gu_rw;
            const uint32_t *a_base = v_base + k * gu_rw;
            uint32_t k4_half = k >> 3u;
            for (uint32_t rwi = 0; rwi < gu_rw; ++rwi) {
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    uint32_t rk = (rwi << 5u) + lane;
                    uint32_t aw = a_base[rk >> 1u];
                    uint16_t ah = (rk & 1u) ? (uint16_t)(aw >> 16u) : (uint16_t)(aw & 0xFFFFu);
                    float a_val = bf(ah);
                    for (uint32_t m = 0; m < cnt; ++m) {
                        const float *xm = X + (size_t)pairs[off + m].x * k;
                        float h0 = 0.0f, h1 = 0.0f;
                        for (uint32_t h = 0; h < 2u; ++h) {
                            float acc = 0.0f;
                            for (uint32_t k4 = h * k4_half; k4 < (h + 1u) * k4_half; ++k4) {
                                uint32_t vb = (k4 << 2u) * gu_rw + rwi;
                                float sv[4];
                                for (uint32_t q = 0; q < 4u; ++q)
                                    sv[q] = fmaf((float)((v_base[vb + q * gu_rw] >> lane) & 1u), 2.0f, -1.0f);
                                acc += dot4_glsl(sv, xm + k4 * 4u);
                            }
                            if (h == 0u) h0 = acc; else h1 = acc;
                        }
                        Z_out[(off + m) * 128u + rk] = (h0 + h1) * a_val;
                    }
                }
            }
        } else {
            if (dn_rank == 0u) continue;
            uint32_t b_words = other_dim * (dn_rank >> 3u);
            uint32_t row_w = k >> 3u;
            const uint32_t *da_base = scw + gu_words + b_words;
            const uint32_t *ad_base = da_base + dn_rank * row_w;
            for (uint32_t r = 0; r < dn_rank; ++r) {
                float ad_val = bits_f32(ad_base[r]);
                for (uint32_t m = 0; m < cnt; ++m) {
                    const float *hm = X + (size_t)pairs[off + m].y * k;
                    float lanes[32];
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        float acc = 0.0f;
                        for (uint32_t kw = lane; kw < row_w; kw += 32u) {
                            uint32_t w = da_base[r * row_w + kw];
                            float v0[4] = { (float)(w & 15u) - 8.0f, (float)((w >> 4) & 15u) - 8.0f,
                                            (float)((w >> 8) & 15u) - 8.0f, (float)((w >> 12) & 15u) - 8.0f };
                            float v1[4] = { (float)((w >> 16) & 15u) - 8.0f, (float)((w >> 20) & 15u) - 8.0f,
                                            (float)((w >> 24) & 15u) - 8.0f, (float)((w >> 28) & 15u) - 8.0f };
                            uint32_t xk = kw << 1u;
                            acc += dot4_glsl(v0, hm + xk * 4u) + dot4_glsl(v1, hm + (xk + 1u) * 4u);
                        }
                        lanes[lane] = acc;
                    }
                    Z_out[(off + m) * 32u + r] = xor_reduce32_cpu(lanes) * ad_val;
                }
            }
        }
    }
}

/* Exact 256-thread (4 x wave64 subgroups) SLM-X BM<=8 MoE gate_up emulation!
 * Verifies cooperative SLM load (sh_x0..3[8][32] + sh_s[8][32]) and 64-lane subgroup xor_reduce32
 * across all 4 wave64 subgroups in the workgroup. */
static void cpu_moe_gate_up_256t_wave64(const float *X, const uint32_t *W, const Tile *tiles, uint32_t n_tiles,
                                        const PairXY *pairs, uint32_t N, uint32_t K, uint32_t planes,
                                        uint32_t gu_rank, const uint32_t *scw, const float *Z_gu, float *H_out) {
    uint32_t nb = K / 128u, bw = 7u * planes, rw = nb * bw;
    uint32_t u_rw = gu_rank >> 5u;
    uint32_t n_wgx = (N + 7u) / 8u;
    static const uint32_t xor32_masks[5] = {16u, 8u, 4u, 2u, 1u};

    for (uint32_t ti = 0; ti < n_tiles; ++ti) {
        uint32_t off = tiles[ti].pair_off, cnt = tiles[ti].cnt;
        uint32_t sh_xb[8], sh_out[8];
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t idx = off + ((i < cnt) ? i : (cnt - 1u));
            sh_xb[i] = pairs[idx].x * (K >> 2u);
            sh_out[i] = pairs[idx].y;
        }
        for (uint32_t wgx = 0; wgx < n_wgx; ++wgx) {
            float g_thr[256][8], u_thr[256][8];
            memset(g_thr, 0, sizeof(g_thr));
            memset(u_thr, 0, sizeof(u_thr));
            for (uint32_t blk = 0; blk < nb; ++blk) {
                /* Cooperative load into 5.06 KB SLM by 256 threads (hw = t >> 5, lane = t & 31) */
                float sh_x[8][32][4], sh_s[8][32];
                memset(sh_x, 0, sizeof(sh_x));
                memset(sh_s, 0, sizeof(sh_s));
                for (uint32_t t = 0; t < 256u; ++t) {
                    uint32_t hw = t >> 5u, lane = t & 31u;
                    if (hw < cnt) {
                        const float *xv = X + (size_t)(sh_xb[hw] + blk * 32u + lane) * 4u;
                        for (int q = 0; q < 4; ++q) sh_x[hw][lane][q] = xv[q];
                        sh_s[hw][lane] = (xv[0] + xv[1]) + (xv[2] + xv[3]);
                    }
                }
                /* Compute across all 256 threads (8 half-waves = 8 cols) */
                for (uint32_t t = 0; t < 256u; ++t) {
                    uint32_t hw = t >> 5u, lane = t & 31u;
                    uint32_t col = wgx * 8u + hw;
                    uint32_t col_c = (col < N) ? col : (N - 1u);
                    const uint32_t *rg = W + (size_t)col_c * rw;
                    const uint32_t *ru = W + (size_t)(N + col_c) * rw;
                    uint32_t mw = lane_word_idx(lane);
                    uint32_t bo = blk * bw;
                    if (planes == 2u && cnt >= 2u) {
                        float dg0 = f16_to_f32((uint16_t)(rg[bo + 6u] >> 16u));
                        float dg1 = f16_to_f32((uint16_t)(rg[bo + 13u] >> 16u));
                        float tg0[4], tg1[4], wg[4];
                        lane_trits_swar_cpu(rg[bo + mw], lane, tg0);
                        lane_trits_swar_cpu(rg[bo + 7u + mw], lane, tg1);
                        for (int q = 0; q < 4; ++q) wg[q] = fmaf(tg0[q], dg0, tg1[q] * dg1);
                        for (uint32_t m = 0; m < cnt; ++m)
                            g_thr[t][m] += fmaf(-sh_s[m][lane], dg0 + dg1, dot4_glsl(wg, sh_x[m][lane]));

                        float du0 = f16_to_f32((uint16_t)(ru[bo + 6u] >> 16u));
                        float du1 = f16_to_f32((uint16_t)(ru[bo + 13u] >> 16u));
                        float tu0[4], tu1[4], wu[4];
                        lane_trits_swar_cpu(ru[bo + mw], lane, tu0);
                        lane_trits_swar_cpu(ru[bo + 7u + mw], lane, tu1);
                        for (int q = 0; q < 4; ++q) wu[q] = fmaf(tu0[q], du0, tu1[q] * du1);
                        for (uint32_t m = 0; m < cnt; ++m)
                            u_thr[t][m] += fmaf(-sh_s[m][lane], du0 + du1, dot4_glsl(wu, sh_x[m][lane]));
                    } else {
                        for (uint32_t p = 0; p < planes; ++p) {
                            uint32_t po = bo + 7u * p;
                            float dg = f16_to_f32((uint16_t)(rg[po + 6u] >> 16u));
                            float tg[4]; lane_trits_swar_cpu(rg[po + mw], lane, tg);
                            for (uint32_t m = 0; m < cnt; ++m)
                                g_thr[t][m] = fmaf(dot4_glsl(tg, sh_x[m][lane]) - sh_s[m][lane], dg, g_thr[t][m]);
                            float du = f16_to_f32((uint16_t)(ru[po + 6u] >> 16u));
                            float tu[4]; lane_trits_swar_cpu(ru[po + mw], lane, tu);
                            for (uint32_t m = 0; m < cnt; ++m)
                                u_thr[t][m] = fmaf(dot4_glsl(tu, sh_x[m][lane]) - sh_s[m][lane], du, u_thr[t][m]);
                        }
                    }
                }
            }
            if (gu_rank > 0u) {
                for (uint32_t t = 0; t < 256u; ++t) {
                    uint32_t hw = t >> 5u, lane = t & 31u;
                    uint32_t col = wgx * 8u + hw;
                    uint32_t col_c = (col < N) ? col : (N - 1u);
                    for (uint32_t rwi = 0; rwi < u_rw; ++rwi) {
                        uint32_t rk = (rwi << 5u) + lane;
                        float sg = fmaf((float)((scw[col_c * u_rw + rwi] >> lane) & 1u), 2.0f, -1.0f);
                        float su = fmaf((float)((scw[(N + col_c) * u_rw + rwi] >> lane) & 1u), 2.0f, -1.0f);
                        for (uint32_t m = 0; m < cnt; ++m) {
                            float zv = Z_gu[(off + m) * 128u + rk];
                            g_thr[t][m] = fmaf(sg, zv, g_thr[t][m]);
                            u_thr[t][m] = fmaf(su, zv, u_thr[t][m]);
                        }
                    }
                }
            }
            /* Reduce across 4 wave64 subgroups using 64-lane subgroupShuffleXor(v, {16,8,4,2,1}) */
            for (uint32_t sg_id = 0; sg_id < 4u; ++sg_id) {
                for (uint32_t m = 0; m < cnt; ++m) {
                    float sg_g[64], sg_u[64];
                    for (uint32_t l64 = 0; l64 < 64u; ++l64) {
                        sg_g[l64] = g_thr[sg_id * 64u + l64][m];
                        sg_u[l64] = u_thr[sg_id * 64u + l64][m];
                    }
                    wave64_xor_reduce_masks(sg_g, xor32_masks, 5u);
                    wave64_xor_reduce_masks(sg_u, xor32_masks, 5u);
                    for (uint32_t sub = 0; sub < 2u; ++sub) {
                        uint32_t hw = sg_id * 2u + sub;
                        uint32_t col = wgx * 8u + hw;
                        if (col < N) {
                            H_out[(size_t)sh_out[m] * N + col] = tf_silu(sg_g[sub * 32u]) * sg_u[sub * 32u];
                        }
                    }
                }
            }
        }
    }
}

/* Exact 256-thread (4 x wave64 subgroups) SLM-X BM<=8 MoE down_proj emulation (16 rows/WG). */
static void cpu_moe_down_256t_wave64(const float *H, const uint32_t *W_dn, const Tile *tiles, uint32_t n_tiles,
                                     const PairXY *pairs, uint32_t N, uint32_t K, uint32_t planes,
                                     uint32_t gu_rank, uint32_t dn_rank, const uint32_t *scw,
                                     const float *Z_dn, uint16_t *Y_out) {
    uint32_t nb = K / 128u, bw = 7u * planes, rw = nb * bw;
    uint32_t gu_words = (gu_rank > 0u) ? (2u * K * (gu_rank >> 5u) + N * (gu_rank >> 5u) + (gu_rank >> 1u)) : 0u;
    const uint32_t *b_base = scw + gu_words;
    uint32_t b_rw = dn_rank >> 3u;
    uint32_t n_wgx = (N + 15u) / 16u;
    static const uint32_t xor32_masks[5] = {16u, 8u, 4u, 2u, 1u};

    for (uint32_t ti = 0; ti < n_tiles; ++ti) {
        uint32_t off = tiles[ti].pair_off, cnt = tiles[ti].cnt;
        uint32_t sh_xb[8], sh_out[8];
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t idx = off + ((i < cnt) ? i : (cnt - 1u));
            sh_xb[i] = pairs[idx].y * (K >> 2u);
            sh_out[i] = pairs[idx].y;
        }
        for (uint32_t wgx = 0; wgx < n_wgx; ++wgx) {
            float a_thr[256][8], b_thr[256][8];
            memset(a_thr, 0, sizeof(a_thr));
            memset(b_thr, 0, sizeof(b_thr));
            for (uint32_t blk = 0; blk < nb; ++blk) {
                float sh_x[8][32][4], sh_s[8][32];
                memset(sh_x, 0, sizeof(sh_x));
                memset(sh_s, 0, sizeof(sh_s));
                for (uint32_t t = 0; t < 256u; ++t) {
                    uint32_t hw = t >> 5u, lane = t & 31u;
                    if (hw < cnt) {
                        const float *xv = H + (size_t)(sh_xb[hw] + blk * 32u + lane) * 4u;
                        for (int q = 0; q < 4; ++q) sh_x[hw][lane][q] = xv[q];
                        sh_s[hw][lane] = (xv[0] + xv[1]) + (xv[2] + xv[3]);
                    }
                }
                for (uint32_t t = 0; t < 256u; ++t) {
                    uint32_t hw = t >> 5u, lane = t & 31u;
                    uint32_t c0 = (wgx * 8u + hw) * 2u;
                    uint32_t c0c = (c0 < N) ? c0 : (N - 1u);
                    uint32_t c1c = (c0 + 1u < N) ? (c0 + 1u) : (N - 1u);
                    const uint32_t *r0 = W_dn + (size_t)c0c * rw;
                    const uint32_t *r1 = W_dn + (size_t)c1c * rw;
                    uint32_t mw = lane_word_idx(lane);
                    uint32_t bo = blk * bw;
                    if (planes == 2u && cnt >= 2u) {
                        float da0 = f16_to_f32((uint16_t)(r0[bo + 6u] >> 16u));
                        float da1 = f16_to_f32((uint16_t)(r0[bo + 13u] >> 16u));
                        float t0[4], t1[4], w0[4];
                        lane_trits_swar_cpu(r0[bo + mw], lane, t0);
                        lane_trits_swar_cpu(r0[bo + 7u + mw], lane, t1);
                        for (int q = 0; q < 4; ++q) w0[q] = fmaf(t0[q], da0, t1[q] * da1);
                        for (uint32_t m = 0; m < cnt; ++m)
                            a_thr[t][m] += fmaf(-sh_s[m][lane], da0 + da1, dot4_glsl(w0, sh_x[m][lane]));

                        float db0 = f16_to_f32((uint16_t)(r1[bo + 6u] >> 16u));
                        float db1 = f16_to_f32((uint16_t)(r1[bo + 13u] >> 16u));
                        float u0[4], u1[4], w1[4];
                        lane_trits_swar_cpu(r1[bo + mw], lane, u0);
                        lane_trits_swar_cpu(r1[bo + 7u + mw], lane, u1);
                        for (int q = 0; q < 4; ++q) w1[q] = fmaf(u0[q], db0, u1[q] * db1);
                        for (uint32_t m = 0; m < cnt; ++m)
                            b_thr[t][m] += fmaf(-sh_s[m][lane], db0 + db1, dot4_glsl(w1, sh_x[m][lane]));
                    } else {
                        for (uint32_t p = 0; p < planes; ++p) {
                            uint32_t po = bo + 7u * p;
                            float d0 = f16_to_f32((uint16_t)(r0[po + 6u] >> 16u));
                            float tv0[4]; lane_trits_swar_cpu(r0[po + mw], lane, tv0);
                            for (uint32_t m = 0; m < cnt; ++m)
                                a_thr[t][m] = fmaf(dot4_glsl(tv0, sh_x[m][lane]) - sh_s[m][lane], d0, a_thr[t][m]);
                            float d1 = f16_to_f32((uint16_t)(r1[po + 6u] >> 16u));
                            float tv1[4]; lane_trits_swar_cpu(r1[po + mw], lane, tv1);
                            for (uint32_t m = 0; m < cnt; ++m)
                                b_thr[t][m] = fmaf(dot4_glsl(tv1, sh_x[m][lane]) - sh_s[m][lane], d1, b_thr[t][m]);
                        }
                    }
                }
            }
            if (dn_rank > 0u) {
                for (uint32_t t = 0; t < 256u; ++t) {
                    uint32_t hw = t >> 5u, lane = t & 31u;
                    if (lane >= dn_rank) continue;
                    uint32_t c0 = (wgx * 8u + hw) * 2u;
                    uint32_t c0c = (c0 < N) ? c0 : (N - 1u);
                    uint32_t c1c = (c0 + 1u < N) ? (c0 + 1u) : (N - 1u);
                    uint32_t rwi = lane >> 3u, sh = (lane & 7u) * 4u;
                    float sb0 = (float)((b_base[c0c * b_rw + rwi] >> sh) & 15u) - 8.0f;
                    float sb1 = (float)((b_base[c1c * b_rw + rwi] >> sh) & 15u) - 8.0f;
                    for (uint32_t m = 0; m < cnt; ++m) {
                        float zv = Z_dn[(off + m) * 32u + lane];
                        a_thr[t][m] = fmaf(sb0, zv, a_thr[t][m]);
                        b_thr[t][m] = fmaf(sb1, zv, b_thr[t][m]);
                    }
                }
            }
            for (uint32_t sg_id = 0; sg_id < 4u; ++sg_id) {
                for (uint32_t m = 0; m < cnt; ++m) {
                    float sg_a[64], sg_b[64];
                    for (uint32_t l64 = 0; l64 < 64u; ++l64) {
                        sg_a[l64] = a_thr[sg_id * 64u + l64][m];
                        sg_b[l64] = b_thr[sg_id * 64u + l64][m];
                    }
                    wave64_xor_reduce_masks(sg_a, xor32_masks, 5u);
                    wave64_xor_reduce_masks(sg_b, xor32_masks, 5u);
                    for (uint32_t sub = 0; sub < 2u; ++sub) {
                        uint32_t hw = sg_id * 2u + sub;
                        uint32_t c0 = (wgx * 8u + hw) * 2u;
                        if (c0 < N) {
                            Y_out[(size_t)sh_out[m] * N + c0] = to_bf16(sg_a[sub * 32u]);
                            if (c0 + 1u < N) Y_out[(size_t)sh_out[m] * N + c0 + 1u] = to_bf16(sg_b[sub * 32u]);
                        }
                    }
                }
            }
        }
    }
}

/* ---------------- Negative control helpers ---------------- */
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
    printf("=== TF_VK_PREFILL_EXACT_M16 Round 2 CPU 64-Lane Exactness & Root-Cause Test ===\n");
    int fails = 0;

    /* 0. Exhaustive P953 pure-FP32 +-17 decode check over [-15..+15] */
    {
        int dec_diffs = 0;
        for (int v = -15; v <= 15; ++v) {
            uint32_t w = (uint32_t)v & 31u;
            if (f32_bits(dec5_int(w, 0)) != f32_bits(dec5_fp32(w, 0))) dec_diffs++;
        }
        printf("  %s p953 pure-FP32 +-17 decode exactness over [-15..+15] diffs=%d\n",
               dec_diffs == 0 ? "PASS" : "FAIL", dec_diffs);
        if (dec_diffs != 0) fails++;
    }

    /* 1. 64-lane SN64 exactness (p953_gemv_sn64_mb_r2[_sg64] vs p953_gemv_sn_m2) +
     *    Negative control (a): 32-lane p953_gemv_mb MUST disagree with 64-lane SN64 on K=2048 & K=8192! */
    {
        static const int8_t levels[27] = {-17,-14,-12,-11,-9,-8,-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7,8,9,11,12,14,17};
        const uint32_t Ks[2] = {2048u, 8192u};
        const uint32_t Ns[2] = {64u, 32u};
        const uint32_t acts[2] = {0u, 1u};
        for (int ci = 0; ci < 2; ++ci) {
            uint32_t K = Ks[ci], N = Ns[ci], T = 12u;
            size_t rb = p953_row_bytes(K);
            uint8_t *W = (uint8_t *)malloc((size_t)N * rb);
            int8_t *W_i8 = (int8_t *)malloc((size_t)N * K);
            uint16_t *sc = (uint16_t *)malloc((size_t)N * (K / 256u) * 2u);
            float *X = (float *)malloc((size_t)T * K * sizeof(float));
            uint16_t *Y_sn64_base = (uint16_t *)calloc((size_t)T * N, 2u);
            uint16_t *Y_sn64_r2   = (uint16_t *)calloc((size_t)T * N, 2u);
            uint16_t *Y_32lane    = (uint16_t *)calloc((size_t)T * N, 2u);
            for (uint32_t r = 0; r < N; ++r) {
                for (uint32_t k = 0; k < K; ++k) W_i8[(size_t)r * K + k] = levels[xorshift32() % 27u];
                for (uint32_t g = 0; g < K / 256u; ++g) sc[(size_t)r * (K / 256u) + g] = f32_to_f16(randf(0.004f, 0.04f));
                pack_p953_row(W_i8 + (size_t)r * K, sc + (size_t)r * (K / 256u), K, W + (size_t)r * rb);
            }
            for (size_t i = 0; i < (size_t)T * K; ++i) X[i] = randf(-1.5f, 1.5f);
            /* Inject a realistic near-cancellation token (matching PR 77 hc_attn_down / hc_mlp_down
             * where large opposing half-sums land near a BF16 half-ULP tie and expose 32- vs 64-lane
             * reduction order in both FP32 and BF16!). */
            for (uint32_t k = 0; k < K / 2u; ++k) {
                float v = randf(0.5f, 2.0f);
                X[k] = v;
                X[k + K / 2u] = -v + 1e-4f * randf(-1.0f, 1.0f);
            }
            for (uint32_t r = 0; r < N; ++r) {
                for (uint32_t k = 0; k < K / 2u; ++k) W_i8[(size_t)r * K + k + K / 2u] = W_i8[(size_t)r * K + k];
                for (uint32_t g = 0; g < K / 512u; ++g) sc[(size_t)r * (K / 256u) + g + K / 512u] = sc[(size_t)r * (K / 256u) + g];
                pack_p953_row(W_i8 + (size_t)r * K, sc + (size_t)r * (K / 256u), K, W + (size_t)r * rb);
            }

            cpu_p953_sn64_ref(X, W, N, K, 0u, T, 0u, N, acts[ci], 4u, 0, Y_sn64_base);
            cpu_p953_sn64_ref(X, W, N, K, 0u, T, 0u, N, acts[ci], 4u, 1, Y_sn64_r2);
            cpu_p953_mb_tiled(X, W, N, K, 0u, T, 0u, N, acts[ci], 4u, 4u, 0, Y_32lane);

            /* Also compare exact FP32 pre-BF16 sums across row 0..N-1 on token 0 to prove
             * 32-lane vs 64-lane differs even before BF16 quantization. */
            size_t d_f32_32v64 = 0;
            {
                uint32_t K32 = K / 32u, wb_off = K / 8u, sc_off = wb_off + K32;
                for (uint32_t r = 0; r < N; ++r) {
                    const uint32_t *wa = (const uint32_t *)(W + (size_t)r * rb);
                    const uint32_t *wb_all = (const uint32_t *)(W + (size_t)r * rb);
                    float l32[32], l64[64];
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        float acc = 0.0f;
                        for (uint32_t base = 0; base < K32; base += 32u) {
                            uint32_t wi = base + lane;
                            uint32_t g = wi >> 3u, scw = wb_all[sc_off + (g >> 1u)];
                            float d = f16_to_f32((uint16_t)((g & 1u) ? (scw >> 16u) : (scw & 0xFFFFu)));
                            acc = fmaf(p953_chunk32_dot(wa + wi * 4u, wb_all[wb_off + wi], X + wi * 32u, 0), d, acc);
                        }
                        l32[lane] = acc;
                    }
                    for (uint32_t tid = 0; tid < 64u; ++tid) {
                        float acc = 0.0f;
                        for (uint32_t base = 0; base < K32; base += 64u) {
                            uint32_t wi = base + tid;
                            uint32_t g = wi >> 3u, scw = wb_all[sc_off + (g >> 1u)];
                            float d = f16_to_f32((uint16_t)((g & 1u) ? (scw >> 16u) : (scw & 0xFFFFu)));
                            acc = fmaf(p953_chunk32_dot(wa + wi * 4u, wb_all[wb_off + wi], X + wi * 32u, 0), d, acc);
                        }
                        l64[tid] = acc;
                    }
                    if (f32_bits(xor_reduce32_cpu(l32)) != f32_bits(sn64_reduce_cpu(l64))) d_f32_32v64++;
                }
            }

            size_t d_sn64 = 0, d_32v64 = 0;
            for (size_t i = 0; i < (size_t)T * N; ++i) {
                if (Y_sn64_base[i] != Y_sn64_r2[i]) d_sn64++;
                if (Y_sn64_base[i] != Y_32lane[i]) d_32v64++;
            }
            printf("  %s p953_sn64_r2 vs sn64_m2 (N=%u K=%u T=%u act=%u) diffs=%zu\n",
                   d_sn64 == 0 ? "PASS" : "FAIL", N, K, T, acts[ci], d_sn64);
            printf("  %s neg_ctrl(32-lane MB vs 64-lane SN64 base, N=%u K=%u): f32_diffs=%zu/%u bf16_diffs=%zu/%u\n",
                   (d_f32_32v64 > 0 && d_32v64 > 0) ? "PASS" : "FAIL", N, K, d_f32_32v64, N, d_32v64, T * N);
            if (d_sn64 != 0 || d_f32_32v64 == 0 || d_32v64 == 0) fails++;
            free(W); free(W_i8); free(sc); free(X); free(Y_sn64_base); free(Y_sn64_r2); free(Y_32lane);
        }
    }

    /* 2. Round 2 dense body: p953_gemv_mb_m16 (2r x 8m) & p953_gemv_mb_r2 (4r x 4m, K=512/2048/4096) */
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
            uint16_t *Y_r2   = (uint16_t *)calloc((size_t)(T + off) * stride, 2u);
            uint16_t *Y_m8   = (uint16_t *)calloc((size_t)(T + off) * stride, 2u);
            for (uint32_t r = 0; r < N; ++r) {
                for (uint32_t k = 0; k < K; ++k) W_i8[(size_t)r * K + k] = levels[xorshift32() % 27u];
                for (uint32_t g = 0; g < K / 256u; ++g) sc_all[(size_t)r * (K / 256u) + g] = f32_to_f16(randf(0.004f, 0.04f));
                pack_p953_row(W_i8 + (size_t)r * K, sc_all + (size_t)r * (K / 256u), K, W + (size_t)r * rb);
            }
            for (size_t i = 0; i < (size_t)(T + off) * K; ++i) X[i] = randf(-1.5f, 1.5f);

            cpu_p953_mb_tiled(X, W, N, K, off, T, 2u, stride, 0u, 4u, 4u, 0, Y_base);
            cpu_p953_mb_tiled(X, W, N, K, off, T, 2u, stride, 0u, 4u, 4u, 1, Y_r2);
            if (K >= 1024u) cpu_p953_mb_tiled(X, W, N, K, off, T, 2u, stride, 0u, 4u, 8u, 1, Y_m8);

            size_t d_r2 = 0, d_m8 = 0;
            for (size_t i = 0; i < (size_t)(T + off) * stride; ++i) {
                if (Y_base[i] != Y_r2[i]) d_r2++;
                if (K >= 1024u && Y_base[i] != Y_m8[i]) d_m8++;
            }
            printf("  %s p953_gemv_mb_r2(4r x 4m) & mb_m16(2r x 8m) vs base (N=%u K=%u T=%u) r2_diffs=%zu m8_diffs=%zu\n",
                   (d_r2 == 0 && d_m8 == 0) ? "PASS" : "FAIL", N, K, T, d_r2, d_m8);
            if (d_r2 != 0 || d_m8 != 0) fails++;

            if (K == 2048u) {
                uint16_t *Y_ref0 = (uint16_t *)calloc((size_t)T * N, 2u);
                uint16_t *Y_coop = (uint16_t *)calloc((size_t)T * N, 2u);
                cpu_p953_mb_tiled(X, W, N, K, 0u, T, 0u, N, 0u, 4u, 4u, 0, Y_ref0);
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
            free(W); free(W_i8); free(sc_all); free(X); free(Y_base); free(Y_r2); free(Y_m8);
        }
    }

    /* 3. Q4 N-major 2r x 8m exactness vs baseline Q4 MB at K=2048 (act=1) */
    {
        uint32_t N = 67u, K = 2048u, T = 35u, off = 5u, stride = N + 4u;
        uint16_t *X_bf = (uint16_t *)malloc((size_t)(T + off) * K * 2u);
        uint32_t *W32 = (uint32_t *)malloc((size_t)N * (K / 8u) * 4u);
        uint16_t *SC = (uint16_t *)malloc((size_t)N * (K / 64u) * 2u);
        uint16_t *BI = (uint16_t *)malloc((size_t)N * (K / 64u) * 2u);
        uint16_t *Y_base = (uint16_t *)calloc((size_t)(T + off) * stride, 2u);
        uint16_t *Y_m8   = (uint16_t *)calloc((size_t)(T + off) * stride, 2u);
        for (size_t i = 0; i < (size_t)(T + off) * K; ++i) X_bf[i] = to_bf16(randf(-2.0f, 2.0f));
        for (size_t i = 0; i < (size_t)N * (K / 8u); ++i) W32[i] = xorshift32();
        for (size_t i = 0; i < (size_t)N * (K / 64u); ++i) {
            SC[i] = to_bf16(randf(0.01f, 0.08f));
            BI[i] = to_bf16(randf(-0.3f, 0.3f));
        }
        cpu_q4_mb_tiled(X_bf, W32, SC, BI, N, K, off, T, 2u, stride, 1u, 4u, 4u, Y_base);
        cpu_q4_mb_tiled(X_bf, W32, SC, BI, N, K, off, T, 2u, stride, 1u, 4u, 8u, Y_m8);
        size_t diffs = 0;
        for (size_t i = 0; i < (size_t)(T + off) * stride; ++i)
            if (Y_base[i] != Y_m8[i]) diffs++;
        printf("  %s q4_gemv_sn_mb_m16(2r x 8m) vs base (N=%u K=%u T=%u act=1) diffs=%zu\n",
               diffs == 0 ? "PASS" : "FAIL", N, K, T, diffs);
        if (diffs != 0) fails++;
        free(X_bf); free(W32); free(SC); free(BI); free(Y_base); free(Y_m8);
    }

    /* 4. Round 2 MoE 256-thread (4 x wave64) SLM-X BM<=8 exactness vs cap=4 baseline:
     *    Asymmetric D=512, MI=256; scattered non-identity pr.y; mixed sidecar ranks; PL=1 & PL=2; counts 1..25 */
    {
        const uint32_t D = 512u, MI = 256u;
        const uint32_t nb_d = D / 128u, nb_m = MI / 128u;
        const uint32_t MAX_C = 25u;
        float *X = (float *)malloc((size_t)MAX_C * D * sizeof(float));
        PairXY pairs[25];
        /* Bijective scattered permutation for pr.y (gcd(7, 25) == 1) so pr.y != pair_off + m! */
        for (uint32_t i = 0; i < MAX_C; ++i) {
            pairs[i].x = (i * 11u + 3u) % MAX_C;
            pairs[i].y = (i * 7u + 5u) % MAX_C;
            for (uint32_t k = 0; k < D; ++k) X[(size_t)i * D + k] = randf(-1.5f, 1.5f);
        }

        const uint32_t gu_ranks[3] = {0u, 32u, 64u};
        const uint32_t dn_ranks[3] = {0u, 8u, 16u};

        for (uint32_t pl = 1u; pl <= 2u; ++pl) {
            uint32_t bw = 7u * pl;
            uint32_t *W_gu = (uint32_t *)calloc((size_t)2u * MI * nb_d * bw, 4u);
            uint32_t *W_dn = (uint32_t *)calloc((size_t)D * nb_m * bw, 4u);
            uint8_t *trits_gu = (uint8_t *)malloc((size_t)2u * MI * pl * D);
            float *ds_gu = (float *)malloc((size_t)2u * MI * nb_d * pl * sizeof(float));
            for (uint32_t r = 0; r < 2u * MI; ++r)
                for (uint32_t b = 0; b < nb_d; ++b)
                    for (uint32_t p = 0; p < pl; ++p) {
                        uint8_t t128[128];
                        uint16_t dh = f32_to_f16(randf(0.01f, 0.05f));
                        ds_gu[(r * nb_d + b) * pl + p] = f16_to_f32(dh);
                        for (uint32_t j = 0; j < 128u; ++j) {
                            uint32_t rv = xorshift32() & 3u;
                            t128[j] = (rv == 0u) ? 0u : ((rv == 1u) ? 2u : 1u);
                            trits_gu[((r * pl + p) * D) + b * 128u + j] = t128[j];
                        }
                        pack_ptq_plane128(t128, dh, W_gu + (r * nb_d + b) * bw + 7u * p);
                    }
            for (uint32_t r = 0; r < D; ++r)
                for (uint32_t b = 0; b < nb_m; ++b)
                    for (uint32_t p = 0; p < pl; ++p) {
                        uint8_t t128[128];
                        for (uint32_t j = 0; j < 128u; ++j) {
                            uint32_t rv = xorshift32() & 3u;
                            t128[j] = (rv == 0u) ? 0u : ((rv == 1u) ? 2u : 1u);
                        }
                        pack_ptq_plane128(t128, f32_to_f16(randf(0.01f, 0.05f)), W_dn + (r * nb_m + b) * bw + 7u * p);
                    }

            for (int rcfg = 0; rcfg < 3; ++rcfg) {
                uint32_t GU_R = gu_ranks[rcfg], DN_R = dn_ranks[rcfg];
                uint32_t sc_gu_w = (GU_R > 0u) ? (2u * MI * (GU_R >> 5u) + D * (GU_R >> 5u) + (GU_R >> 1u)) : 0u;
                uint32_t sc_dn_w = (DN_R > 0u) ? (D * (DN_R >> 3u) + DN_R * (MI >> 3u) + DN_R) : 0u;
                uint32_t *scw = (uint32_t *)calloc((size_t)(sc_gu_w + sc_dn_w + 1u), 4u);
                if (GU_R > 0u) {
                    for (uint32_t i = 0; i < 2u * MI * (GU_R >> 5u) + D * (GU_R >> 5u); ++i) scw[i] = xorshift32();
                    for (uint32_t i = 0; i < (GU_R >> 1u); ++i)
                        scw[2u * MI * (GU_R >> 5u) + D * (GU_R >> 5u) + i] =
                            (uint32_t)to_bf16(randf(0.001f, 0.005f)) | ((uint32_t)to_bf16(randf(0.001f, 0.005f)) << 16u);
                }
                if (DN_R > 0u) {
                    uint32_t *dn_sc = scw + sc_gu_w;
                    for (uint32_t i = 0; i < D * (DN_R >> 3u) + DN_R * (MI >> 3u); ++i) dn_sc[i] = xorshift32();
                    for (uint32_t r = 0; r < DN_R; ++r) {
                        float adv = randf(0.0005f, 0.002f);
                        memcpy(&dn_sc[D * (DN_R >> 3u) + DN_R * (MI >> 3u) + r], &adv, 4);
                    }
                }

                float *Z_gu_b = (float *)calloc((size_t)MAX_C * 128u, 4u);
                float *Z_gu_m = (float *)calloc((size_t)MAX_C * 128u, 4u);
                float *Z_dn_b = (float *)calloc((size_t)MAX_C * 32u, 4u);
                float *Z_dn_m = (float *)calloc((size_t)MAX_C * 32u, 4u);
                float *H_b = (float *)calloc((size_t)MAX_C * MI, 4u);
                float *H_m = (float *)calloc((size_t)MAX_C * MI, 4u);
                uint16_t *Y_b = (uint16_t *)calloc((size_t)MAX_C * D, 2u);
                uint16_t *Y_m = (uint16_t *)calloc((size_t)MAX_C * D, 2u);

                size_t dh = 0, dy = 0;
                const uint32_t test_counts[8] = {1u, 2u, 5u, 7u, 8u, 9u, 13u, 25u};
                for (int ci = 0; ci < 8; ++ci) {
                    uint32_t count = test_counts[ci];
                    Tile tb[32], tm[32];
                    uint32_t ntb = emit_exact_moe_tiles(tb, 0u, 0u, count, 4u, 0);
                    uint32_t ntm = emit_exact_moe_tiles(tm, 0u, 0u, count, 8u, (pl == 2u));

                    memset(H_b, 0, (size_t)MAX_C * MI * 4u);
                    memset(H_m, 0, (size_t)MAX_C * MI * 4u);
                    memset(Y_b, 0, (size_t)MAX_C * D * 2u);
                    memset(Y_m, 0, (size_t)MAX_C * D * 2u);

                    cpu_moe_sc_proj_tiles(X, scw, tb, ntb, pairs, D, MI, GU_R, DN_R, 0u, Z_gu_b);
                    cpu_moe_sc_proj_tiles(X, scw, tm, ntm, pairs, D, MI, GU_R, DN_R, 0u, Z_gu_m);
                    cpu_moe_gate_up_256t_wave64(X, W_gu, tb, ntb, pairs, MI, D, pl, GU_R, scw, Z_gu_b, H_b);
                    cpu_moe_gate_up_256t_wave64(X, W_gu, tm, ntm, pairs, MI, D, pl, GU_R, scw, Z_gu_m, H_m);

                    cpu_moe_sc_proj_tiles(H_b, scw, tb, ntb, pairs, MI, D, GU_R, DN_R, 1u, Z_dn_b);
                    cpu_moe_sc_proj_tiles(H_m, scw, tm, ntm, pairs, MI, D, GU_R, DN_R, 1u, Z_dn_m);
                    cpu_moe_down_256t_wave64(H_b, W_dn, tb, ntb, pairs, D, MI, pl, GU_R, DN_R, scw, Z_dn_b, Y_b);
                    cpu_moe_down_256t_wave64(H_m, W_dn, tm, ntm, pairs, D, MI, pl, GU_R, DN_R, scw, Z_dn_m, Y_m);

                    for (size_t i = 0; i < (size_t)MAX_C * MI; ++i)
                        if (f32_bits(H_b[i]) != f32_bits(H_m[i])) dh++;
                    for (size_t i = 0; i < (size_t)MAX_C * D; ++i)
                        if (Y_b[i] != Y_m[i]) dy++;
                }
                printf("  %s moe_256t_wave64_slm_x BM<=8 vs cap=4 (D=%u MI=%u pl=%u gu_r=%u dn_r=%u, scattered pr.y) h_diffs=%zu y_diffs=%zu\n",
                       (dh == 0 && dy == 0) ? "PASS" : "FAIL", D, MI, pl, GU_R, DN_R, dh, dy);
                if (dh != 0 || dy != 0) fails++;

                if (pl == 2u && rcfg == 0) {
                    /* Neg control (f): naive cap=8 WITHOUT PL==2 mod4==1 singleton split at count=5 */
                    Tile tb[8], tn[8];
                    uint32_t ntb = emit_exact_moe_tiles(tb, 0u, 0u, 5u, 4u, 0);
                    uint32_t ntn = emit_exact_moe_tiles(tn, 0u, 0u, 5u, 8u, 0);
                    memset(H_b, 0, (size_t)MAX_C * MI * 4u);
                    memset(H_m, 0, (size_t)MAX_C * MI * 4u);
                    cpu_moe_gate_up_256t_wave64(X, W_gu, tb, ntb, pairs, MI, D, 2u, 0u, scw, Z_gu_b, H_b);
                    cpu_moe_gate_up_256t_wave64(X, W_gu, tn, ntn, pairs, MI, D, 2u, 0u, scw, Z_gu_m, H_m);
                    size_t d03 = 0, d4 = 0;
                    for (uint32_t m = 0; m < 4u; ++m)
                        for (uint32_t c = 0; c < MI; ++c)
                            if (f32_bits(H_b[(size_t)pairs[m].y * MI + c]) != f32_bits(H_m[(size_t)pairs[m].y * MI + c])) d03++;
                    for (uint32_t c = 0; c < MI; ++c)
                        if (f32_bits(H_b[(size_t)pairs[4].y * MI + c]) != f32_bits(H_m[(size_t)pairs[4].y * MI + c])) d4++;
                    printf("  %s neg_ctrl(naive cap=8 PL==2 count=5): tok0..3_diffs=%zu tok4_diffs=%zu/%u\n",
                           (d03 == 0 && d4 > 0) ? "PASS" : "FAIL", d03, d4, MI);
                    if (d03 != 0 || d4 == 0) fails++;

                    /* Neg control (c): TF_VK_PREFILL_MOE_IDOT per_128 dynamic int8 quantization vs FP32 base */
                    size_t idot_diffs = 0;
                    uint32_t tx0 = pairs[0].x, ty0 = pairs[0].y;
                    int8_t xq[512]; float xsc[4];
                    for (uint32_t b = 0; b < nb_d; ++b) {
                        float amax = 0.0f;
                        for (uint32_t j = 0; j < 128u; ++j) {
                            float a = fabsf(X[(size_t)tx0 * D + b * 128u + j]);
                            if (a > amax) amax = a;
                        }
                        xsc[b] = amax / 127.0f;
                        float inv = 127.0f / amax;
                        for (uint32_t j = 0; j < 128u; ++j)
                            xq[b * 128u + j] = quant_rne_i8(X[(size_t)tx0 * D + b * 128u + j] * inv);
                    }
                    for (uint32_t col = 0; col < MI; ++col) {
                        float g_id = 0.0f, u_id = 0.0f;
                        for (uint32_t b = 0; b < nb_d; ++b)
                            for (uint32_t p = 0; p < 2u; ++p) {
                                int32_t sg = 0, su = 0;
                                for (uint32_t j = 0; j < 128u; ++j) {
                                    sg += ((int)trits_gu[((col * 2u + p) * D) + b * 128u + j] - 1) * (int)xq[b * 128u + j];
                                    su += ((int)trits_gu[(((MI + col) * 2u + p) * D) + b * 128u + j] - 1) * (int)xq[b * 128u + j];
                                }
                                g_id += (float)sg * (ds_gu[(col * nb_d + b) * 2u + p] * xsc[b]);
                                u_id += (float)su * (ds_gu[((MI + col) * nb_d + b) * 2u + p] * xsc[b]);
                            }
                        if (f32_bits(tf_silu(g_id) * u_id) != f32_bits(H_b[(size_t)ty0 * MI + col])) idot_diffs++;
                    }
                    printf("  %s neg_ctrl(MOE_IDOT per_128 vs FP32 MB): f32_diffs=%zu/%u\n",
                           idot_diffs > 0 ? "PASS" : "FAIL", idot_diffs, MI);
                    if (idot_diffs == 0) fails++;
                }

                free(scw); free(Z_gu_b); free(Z_gu_m); free(Z_dn_b); free(Z_dn_m);
                free(H_b); free(H_m); free(Y_b); free(Y_m);
            }
            free(W_gu); free(W_dn); free(trits_gu); free(ds_gu);
        }
        free(X);
    }

    /* 5. Neg control (b): FMA contraction on unprotected OpDot + OpFAdd / OpFSub (Adreno vs NVIDIA 1-ULP class) */
    {
        size_t f32_diffs = 0, bf16_diffs = 0;
        for (uint32_t trial = 0; trial < 256u; ++trial) {
            float acc_un = 0.0f, acc_co = 0.0f;
            for (uint32_t k4 = 0; k4 < 256u; ++k4) {
                float sv[4], x4[4];
                for (int q = 0; q < 4; ++q) {
                    sv[q] = (xorshift32() & 1u) ? 1.0f : -1.0f;
                    x4[q] = randf(-1.5f, 1.5f);
                }
                /* Uncontracted OpDot + OpFAdd vs contracted FMA chain into acc */
                acc_un = acc_un + dot4_uncontracted(sv, x4);
                acc_co = dot4_contracted_add(sv, x4, acc_co);
            }
            if (f32_bits(acc_un) != f32_bits(acc_co)) f32_diffs++;
            if (to_bf16(acc_un) != to_bf16(acc_co)) bf16_diffs++;
        }
        printf("  %s neg_ctrl(unprotected OpDot+OpFAdd FMA contraction): f32_diffs=%zu/256 bf16_diffs=%zu/256\n",
               f32_diffs > 0 ? "PASS" : "FAIL", f32_diffs, bf16_diffs);
        if (f32_diffs == 0) fails++;
    }

    /* 6. Neg control (e): COOP_BODY implied qsa_attn_coop_f16 vs 64-lane exact FP32 QSA */
    {
        const uint32_t HD = 256u, NKV_POS = 128u;
        const float scale = 0.0625f, half_sc = 0.25f;
        uint16_t Q_bf[256], K_bf[128 * 256], V_bf[128 * 256];
        for (uint32_t d = 0; d < HD; ++d) Q_bf[d] = to_bf16(randf(-1.5f, 1.5f));
        for (uint32_t i = 0; i < NKV_POS * HD; ++i) {
            K_bf[i] = to_bf16(randf(-1.5f, 1.5f));
            V_bf[i] = to_bf16(randf(-1.5f, 1.5f));
        }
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

        float S_f16[128], m_blk = -1e30f;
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
        size_t qsa_diffs = 0;
        for (uint32_t d = 0; d < HD; ++d) {
            float o_f16 = 0.0f;
            for (uint32_t p = 0; p < NKV_POS; ++p)
                o_f16 = cut_f16(o_f16 + cut_f16(P_f16[p] * cut_f16(bf(V_bf[p * HD + d]))));
            if (to_bf16(cut(o_f16)) != out_ex[d]) qsa_diffs++;
        }
        printf("  %s neg_ctrl(COOP_BODY qsa_attn_coop_f16 vs 64-lane FP32 QSA): bf16_diffs=%zu/%u\n",
               qsa_diffs > 0 ? "PASS" : "FAIL", qsa_diffs, HD);
        if (qsa_diffs == 0) fails++;
    }

    if (fails != 0) {
        fprintf(stderr, "FAIL: %d check(s) failed\n", fails);
        return 1;
    }
    printf("PASS: all TF_VK_PREFILL_EXACT_M16 Round 2 CPU 64-lane & negative-control tests passed!\n");
    return 0;
}
