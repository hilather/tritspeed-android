/* Host Vulkan + CPU reference test for 8-bit QSA KV cache (TF_VK_KV8=1):
 *   Format: symmetric INT8, group size 32, FP16 amax scales (272 bytes = 68 uint32 = 17 uvec4 per (pos, kvh)).
 *
 *   Part A (CPU Reference & Accuracy — runs both standalone with -DKV8_TEST_CPU_ONLY and under Vulkan):
 *     1. Bit-exact edge-case checks on kv8_f32_to_f16_pos, kv8_f16_pos_to_f32, quiet blocks (< 0.00775),
 *        extreme outliers (> 65504), zero blocks, and exact [-127, +127] bounds across all 8 groups of 32.
 *     2. Attention output error of KV8 vs BF16 KV at T=4096 and T=32768 on:
 *          - Random Gaussian data (NQ=16, NKV=2, HD=256)
 *          - Real-shaped Qwen4 QSA data (k_norm channel outliers, partial RoPE d<64, attention sinks pos 0..3,
 *            heavy-tailed V with channel outliers + spike tokens, needle-in-a-haystack at pos=T/2)
 *          - Extreme sink/outlier stress (|V| > 600 where FP8 E4M3 clips catastrophically)
 *     3. TFSTATE1 KV8 byte-layout invariants (272 B/head, 11,968 B/tok across 11 layers = -46.875%).
 *
 *   Part B (Live Vulkan GPU Differential & Bit-Exactness — runs on brewtop GTX 1050 Ti & Adreno):
 *     1. qsa_prep_kv8.spv vs qsa_prep_mb_kv8.spv (0 bit diffs on Q, KC, VC; pos0=0 & 137; tok_off=0 & 4;
 *        including nq=0 KV-only MTP batched absorb!) + vs CPU reference (0 bit diffs on VC and NoPE KC).
 *     2. Vulkan vs CPU bit-exact check of qsa_attn_kv8.spv on exact-exp and general inputs (ntok=1..4096).
 *     3. 0-bit-diff cross-kernel parity on GPU:
 *          qsa_attn_kv8.spv == qsa_attn_mb_kv8.spv (cnt=1,2,3,4) == qsa_attn_chunk_mb_kv8.spv (and sg64).
 *     4. Live end-to-end GPU KV8 vs BF16 attention accuracy at T=4096 (real-shaped data).
 *     5. qsa_pack_kv_f16_kv8.spv bit-exact check vs CPU reference (when GPU supports shaderFloat16).
 *     6. Split-KV8 (qsa_attn_split_qk_kv8.spv + qsa_attn_split_v_kv8.spv) 0-bit-diff parity vs serial
 *        KV8 up to 4K across M=1, M=2, specM=3/4, MTP ranged t1, determinism, and ts_chain_plan_m2
 *        indirect Split-KV slots 36 & 37 (plus CPU 64-lane and 32-lane emulation).
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#ifndef KV8_TEST_CPU_ONLY
#include "../engine/vulkan_m1/vk_layer0.h"
#endif

#define KV8_STRIDE_U32 68u
#define KV8_HEAD_BYTES 272u
#define KV8_INV_127    (1.0f / 127.0f)

static uint32_t rng_st = 0x20261226u;
static uint32_t xorshift32(void) {
    uint32_t x = rng_st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_st = x;
    return x;
}
static float randu(void) {
    return (float)(xorshift32() & 0xFFFFFFu) / (float)0x1000000u;
}
static float randf(float lo, float hi) {
    return lo + (hi - lo) * randu();
}
static float randn(void) {
    /* Box-Muller normal(0, 1) */
    float u1 = randu();
    if (u1 < 1e-7f) u1 = 1e-7f;
    float u2 = randu();
    return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307179586f * u2);
}

static uint32_t f32_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}
static float bits_f32(uint32_t u) {
    float x;
    memcpy(&x, &u, 4);
    return x;
}
static float bf16_to_f32(uint16_t b) {
    return bits_f32(((uint32_t)b) << 16);
}
static uint16_t f32_to_bf16(float x) {
    uint32_t u = f32_bits(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static float cut_bf16(float x) {
    return bf16_to_f32(f32_to_bf16(x));
}
static float tf_sigmoid_f(float x) {
    float e = expf(-fabsf(x));
    return (x < 0.0f ? e : 1.0f) / (1.0f + e);
}

/* Exact match to kv8_f32_to_f16_pos() in qsa_kv8_common.glsl */
static uint16_t kv8_f32_to_f16_pos(float x) {
    if (!(x >= 6.103515625e-5f)) return 0u;
    if (x >= 65504.0f) return 0x7bffu;
    uint32_t u = f32_bits(x);
    uint32_t exp = ((u >> 23u) & 0xffu) - 112u;
    uint32_t mant = u & 0x7fffffu;
    uint32_t r = mant + 0xfffu + ((mant >> 13u) & 1u);
    if ((r & 0x800000u) != 0u) {
        r = 0u;
        exp += 1u;
        if (exp >= 31u) return 0x7bffu;
    }
    return (uint16_t)((exp << 10u) | (r >> 13u));
}

/* Exact match to kv8_f16_pos_to_f32() and unpackHalf2x16() for normal non-negative FP16 */
static float kv8_f16_pos_to_f32(uint16_t h) {
    if (h == 0u) return 0.0f;
    return bits_f32((((uint32_t)h & 0x7fffu) + (112u << 10u)) << 13u);
}

/* Exact 0-ULP IEEE-754 RNE computation of (h == 0) ? 0.0 : (127.0 / kv8_f16_pos_to_f32(h)) in pure 32-bit
 * integer math. Exact match to kv8_inv_scale() in shaders/qsa_kv8_common.glsl and kv8_ref.zig. */
static float kv8_inv_scale(uint16_t h) {
    if (h == 0u) return 0.0f;
    uint32_t e = ((uint32_t)h >> 10u) & 0x1fu;
    uint32_t M = 1024u + ((uint32_t)h & 0x3ffu);
    uint32_t hi_shift = (M <= 2032u) ? 3u : 4u;
    uint32_t num = 127u << 24u;
    uint32_t q0 = num / M;
    uint32_t r0 = num - q0 * M;
    uint32_t r1 = r0 << hi_shift;
    uint32_t q1 = r1 / M;
    uint32_t rem = r1 - q1 * M;
    uint32_t sig = (q0 << hi_shift) + q1;
    uint32_t twice_rem = rem << 1u;
    if (twice_rem > M || (twice_rem == M && (sig & 1u) != 0u)) {
        sig += 1u;
    }
    uint32_t exp_f32 = (151u - hi_shift) - e;
    return bits_f32((exp_f32 << 23u) | (sig & 0x7fffffu));
}

/* IEEE-754 general FP16 RNE for qsa_pack_kv_f16_kv8 verification */
static uint16_t f32_to_f16(float x) {
    uint32_t u = f32_bits(x);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half = 1u << (shift - 1u);
        uint32_t res = (mant + half - 1u + ((mant >> shift) & 1u)) >> shift;
        return (uint16_t)(sign | res);
    }
    if (exp >= 31) {
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)(sign | 0x7E00u);
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t round_add = 0xFFFu + ((mant >> 13) & 1u);
    uint32_t m_rnd = mant + round_add;
    if (m_rnd & 0x800000u) {
        m_rnd = 0;
        exp++;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (m_rnd >> 13));
}

/* Portable IEEE-754 round-to-nearest-even (independent of C fesetround state), matching GLSL roundEven(). */
static int kv8_quant_i8(float x, float inv) {
    float scaled = x * inv;
    if (isnan(scaled)) return 0;
    if (scaled <= -127.0f) return -127;
    if (scaled >= 127.0f) return 127;
    float f = floorf(scaled);
    float frac = scaled - f;
    int q;
    if (frac > 0.5f) {
        q = (int)f + 1;
    } else if (frac < 0.5f) {
        q = (int)f;
    } else {
        int fi = (int)f;
        q = ((fi & 1) == 0) ? fi : (fi + 1);
    }
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    return q;
}

/* Quantize one 256-dim head vector (FP32) into 68 uint32 words (272 bytes). */
static void cpu_kv8_quant_head(const float x[256], uint32_t out_u32[KV8_STRIDE_U32]) {
    uint16_t sc16[8];
    for (uint32_t b = 0; b < 8; ++b) {
        const float *xb = x + b * 32u;
        float mx = 0.0f;
        for (uint32_t i = 0; i < 32u; ++i) {
            float a = fabsf(xb[i]);
            if (a > mx) mx = a;
        }
        uint16_t h = kv8_f32_to_f16_pos(mx);
        sc16[b] = h;
        float inv = kv8_inv_scale(h);
        for (uint32_t g = 0; g < 8u; ++g) {
            int q0 = kv8_quant_i8(xb[g * 4u + 0u], inv);
            int q1 = kv8_quant_i8(xb[g * 4u + 1u], inv);
            int q2 = kv8_quant_i8(xb[g * 4u + 2u], inv);
            int q3 = kv8_quant_i8(xb[g * 4u + 3u], inv);
            out_u32[b * 8u + g] =
                ((uint32_t)(uint8_t)(int8_t)q0) |
                (((uint32_t)(uint8_t)(int8_t)q1) << 8u) |
                (((uint32_t)(uint8_t)(int8_t)q2) << 16u) |
                (((uint32_t)(uint8_t)(int8_t)q3) << 24u);
        }
    }
    for (uint32_t p = 0; p < 4u; ++p) {
        out_u32[64u + p] = (uint32_t)sc16[p * 2u] | ((uint32_t)sc16[p * 2u + 1u] << 16u);
    }
}

static void cpu_kv8_dequant_head(const uint32_t in_u32[KV8_STRIDE_U32], float out[256]) {
    for (uint32_t b = 0; b < 8u; ++b) {
        uint32_t sw = in_u32[64u + (b >> 1u)];
        uint16_t h = (b & 1u) ? (uint16_t)(sw >> 16u) : (uint16_t)(sw & 0xffffu);
        float s = kv8_f16_pos_to_f32(h) * KV8_INV_127;
        for (uint32_t g = 0; g < 8u; ++g) {
            uint32_t w = in_u32[b * 8u + g];
            out[b * 32u + g * 4u + 0u] = (float)(int8_t)(w & 0xffu) * s;
            out[b * 32u + g * 4u + 1u] = (float)(int8_t)((w >> 8u) & 0xffu) * s;
            out[b * 32u + g * 4u + 2u] = (float)(int8_t)((w >> 16u) & 0xffu) * s;
            out[b * 32u + g * 4u + 3u] = (float)(int8_t)((w >> 24u) & 0xffu) * s;
        }
    }
}

/* Exact CPU reference matching qsa_prep_kv8.comp and qsa_prep_mb_kv8.comp (including nq == 0). */
static void cpu_qsa_prep_kv8(
    const uint16_t *P, const float *QW, const float *KW,
    uint16_t *Q, uint32_t *KC, uint32_t *VC,
    uint32_t nq, uint32_t nkv, uint32_t hd, uint32_t rd,
    uint32_t pos0, uint32_t n_tok, uint32_t qsa_pw,
    float eps, float log2base, uint32_t tok_off
) {
    uint32_t hr = rd >> 1u;
    for (uint32_t tok = 0; tok < n_tok; ++tok) {
        uint32_t pos = pos0 + tok;
        uint32_t g_tok = tok_off + tok;
        uint32_t p_base = g_tok * qsa_pw;
        for (uint32_t head = 0; head < nq + nkv; ++head) {
            int isq = (head < nq);
            uint32_t src_base = p_base + (isq ? (head * 2u * hd) : (nq * 2u * hd + (head - nq) * hd));
            /* Exact binary-tree reduction matching 64-lane shader order */
            float lane_ss[64];
            for (uint32_t t = 0; t < 64u; ++t) {
                float x0 = bf16_to_f32(P[src_base + t]);
                float x1 = bf16_to_f32(P[src_base + t + 64u]);
                float x2 = bf16_to_f32(P[src_base + t + 128u]);
                float x3 = bf16_to_f32(P[src_base + t + 192u]);
                lane_ss[t] = (x0 * x0 + x2 * x2) + (x1 * x1 + x3 * x3);
            }
            for (uint32_t s = 32u; s > 0u; s >>= 1u) {
                for (uint32_t t = 0; t < s; ++t) lane_ss[t] += lane_ss[t + s];
            }
            float inv = 1.0f / sqrtf(lane_ss[0] / (float)hd + eps);
            float norm[256];
            const float *nw = isq ? QW : KW;
            for (uint32_t d = 0; d < 256u; ++d) {
                norm[d] = cut_bf16((bf16_to_f32(P[src_base + d]) * inv) * nw[d]);
            }
            float vec[256];
            for (uint32_t d = 0; d < 256u; ++d) vec[d] = norm[d];
            for (uint32_t t = 0; t < rd; ++t) {
                uint32_t i = t & 31u;
                float freq = exp2f(-((float)i / (float)hr) * log2base);
                float angle = (float)pos * freq;
                float co = cosf(angle);
                float si = sinf(angle);
                float partner = norm[t ^ 32u];
                vec[t] = (t < hr) ? (norm[t] * co - partner * si) : (partner * si + norm[t] * co);
            }
            if (isq) {
                uint32_t q_base = (g_tok * nq + head) * hd;
                for (uint32_t d = 0; d < 256u; ++d) Q[q_base + d] = f32_to_bf16(vec[d]);
            } else {
                uint32_t kvh = head - nq;
                uint32_t kv_u32 = (pos * nkv + kvh) * KV8_STRIDE_U32;
                cpu_kv8_quant_head(vec, KC + kv_u32);
                uint32_t v_base = p_base + nq * 2u * hd + (nkv + kvh) * hd;
                float v_f32[256];
                for (uint32_t d = 0; d < 256u; ++d) v_f32[d] = bf16_to_f32(P[v_base + d]);
                cpu_kv8_quant_head(v_f32, VC + kv_u32);
            }
        }
    }
}

/* Exact bit-faithful CPU reference matching qsa_attn_kv8, qsa_attn_mb_kv8, and qsa_attn_chunk_mb_kv8.
 * Uses the exact same per-4-dim sum -> * sk -> XOR-tree reduction (32,16,8,4,2,1) -> online softmax -> l*127! */
static void cpu_qsa_attn_kv8_exact(
    const uint16_t *Q, const uint16_t *P, const uint32_t *KC, const uint32_t *VC,
    uint16_t *OUT, uint32_t nq, uint32_t nkv, uint32_t hd,
    uint32_t pos0, uint32_t n_tok, uint32_t qsa_pw, float scale, uint32_t tok_off
) {
    uint32_t g = nq / nkv;
    float eff_scale = scale * KV8_INV_127;
    for (uint32_t tk = 0; tk < n_tok; ++tk) {
        uint32_t g_tok = tok_off + tk;
        uint32_t ntok = pos0 + tk + 1u;
        for (uint32_t head = 0; head < nq; ++head) {
            uint32_t kvh = head / g;
            const uint16_t *qh = Q + ((size_t)g_tok * nq + head) * hd;
            float qf[256];
            for (uint32_t d = 0; d < 256u; ++d) qf[d] = bf16_to_f32(qh[d]);

            float m = -3.402823466e38f;
            float l = 0.0f;
            float acc[256];
            memset(acc, 0, sizeof(acc));

            for (uint32_t pos = 0; pos < ntok; ++pos) {
                const uint32_t *kc = KC + ((size_t)pos * nkv + kvh) * KV8_STRIDE_U32;
                const uint32_t *vc = VC + ((size_t)pos * nkv + kvh) * KV8_STRIDE_U32;

                float lane_v[64];
                for (uint32_t t = 0; t < 64u; ++t) {
                    uint32_t d0 = t << 2u;
                    uint32_t b = t >> 3u;
                    uint32_t sw = kc[64u + (b >> 1u)];
                    uint16_t sh = (b & 1u) ? (uint16_t)(sw >> 16u) : (uint16_t)(sw & 0xffffu);
                    float sk = kv8_f16_pos_to_f32(sh);
                    uint32_t kw = kc[t];
                    float pk0 = qf[d0 + 0u] * (float)(int8_t)(kw & 0xffu);
                    float pk1 = qf[d0 + 1u] * (float)(int8_t)((kw >> 8u) & 0xffu);
                    float pk2 = qf[d0 + 2u] * (float)(int8_t)((kw >> 16u) & 0xffu);
                    float pk3 = qf[d0 + 3u] * (float)(int8_t)((kw >> 24u) & 0xffu);
                    float d4 = (pk0 + pk1) + (pk2 + pk3);
                    lane_v[t] = d4 * sk;
                }
                /* Exact XOR-tree reduction (32, 16, 8, 4, 2, 1) */
                float tmp[64];
                for (uint32_t xor_m = 32u; xor_m > 0u; xor_m >>= 1u) {
                    for (uint32_t t = 0; t < 64u; ++t) tmp[t] = lane_v[t] + lane_v[t ^ xor_m];
                    memcpy(lane_v, tmp, sizeof(lane_v));
                }

                float score = lane_v[0] * eff_scale;
                float alpha, p;
                if (score > m) {
                    alpha = expf(m - score);
                    p = 1.0f;
                    m = score;
                } else {
                    alpha = 1.0f;
                    p = expf(score - m);
                }
                for (uint32_t t = 0; t < 64u; ++t) {
                    uint32_t d0 = t << 2u;
                    uint32_t b = t >> 3u;
                    uint32_t sw = vc[64u + (b >> 1u)];
                    uint16_t sh = (b & 1u) ? (uint16_t)(sw >> 16u) : (uint16_t)(sw & 0xffffu);
                    float sv = kv8_f16_pos_to_f32(sh);
                    uint32_t vw = vc[t];
                    float ps = p * sv;
                    acc[d0 + 0u] = fmaf(acc[d0 + 0u], alpha, ps * (float)(int8_t)(vw & 0xffu));
                    acc[d0 + 1u] = fmaf(acc[d0 + 1u], alpha, ps * (float)(int8_t)((vw >> 8u) & 0xffu));
                    acc[d0 + 2u] = fmaf(acc[d0 + 2u], alpha, ps * (float)(int8_t)((vw >> 16u) & 0xffu));
                    acc[d0 + 3u] = fmaf(acc[d0 + 3u], alpha, ps * (float)(int8_t)((vw >> 24u) & 0xffu));
                }
                l = fmaf(l, alpha, p);
            }

            float l_s = l * 127.0f;
            const uint16_t *gate = P + (size_t)g_tok * qsa_pw + (size_t)head * 2u * hd + hd;
            uint16_t *dst = OUT + ((size_t)g_tok * nq + head) * hd;
            for (uint32_t d = 0; d < 256u; ++d) {
                dst[d] = f32_to_bf16(cut_bf16(acc[d] / l_s) * cut_bf16(tf_sigmoid_f(bf16_to_f32(gate[d]))));
            }
        }
    }
}

/* Exact CPU reference for qsa_pack_kv_f16_kv8.comp */
static void cpu_qsa_pack_kv_f16_kv8(
    const uint32_t *KC, const uint32_t *VC,
    uint16_t *K_T, uint16_t *V_P,
    uint32_t nkv, uint32_t kvh, uint32_t ntok_all, uint32_t n_blk32, float k_scale
) {
    float k_mul = k_scale * KV8_INV_127;
    for (uint32_t blk32 = 0; blk32 < n_blk32; ++blk32) {
        for (uint32_t dtile = 0; dtile < 8u; ++dtile) {
            uint32_t vp_base = (blk32 * 8u + dtile) * 1024u;
            uint32_t kt_base = (blk32 * 256u + dtile * 32u) * 32u;
            uint32_t sw_off = 64u + (dtile >> 1u);
            int hi_sc = (int)(dtile & 1u);
            for (uint32_t j = 0; j < 32u; ++j) {
                uint32_t pos = blk32 * 32u + j;
                for (uint32_t c = 0; c < 32u; ++c) {
                    if (pos < ntok_all) {
                        uint32_t kv_u32 = (pos * nkv + kvh) * KV8_STRIDE_U32;
                        uint32_t word_off = dtile * 8u + (c >> 2u);
                        uint32_t shift = (c & 3u) << 3u;
                        int qk = (int)(int8_t)((KC[kv_u32 + word_off] >> shift) & 0xffu);
                        uint32_t swk = KC[kv_u32 + sw_off];
                        float sk = kv8_f16_pos_to_f32(hi_sc ? (uint16_t)(swk >> 16u) : (uint16_t)(swk & 0xffffu));
                        K_T[kt_base + c * 32u + j] = f32_to_f16(((float)qk * sk) * k_mul);

                        int qv = (int)(int8_t)((VC[kv_u32 + word_off] >> shift) & 0xffu);
                        uint32_t swv = VC[kv_u32 + sw_off];
                        float sv = kv8_f16_pos_to_f32(hi_sc ? (uint16_t)(swv >> 16u) : (uint16_t)(swv & 0xffffu));
                        V_P[vp_base + j * 32u + c] = f32_to_f16(((float)qv * sv) * KV8_INV_127);
                    } else {
                        K_T[kt_base + c * 32u + j] = 0u;
                        V_P[vp_base + j * 32u + c] = 0u;
                    }
                }
            }
        }
    }
}

/* ---------- Part A: CPU Edge Cases + 4K / 32K Accuracy vs BF16 KV ---------- */

static int test_cpu_edge_cases(void) {
    printf("[1/4] CPU KV8 format edge cases & layout invariants...\n");
    int fail = 0;

    /* Scale boundary checks: 0, <2^-14, ==2^-14, quiet 0.003, normal 1.0, >65504, NaN */
    if (kv8_f32_to_f16_pos(0.0f) != 0u) fail++;
    if (kv8_f32_to_f16_pos(6.0e-5f) != 0u) fail++;
    if (kv8_f32_to_f16_pos(6.103515625e-5f) != 0x0400u) fail++;
    if (kv8_f16_pos_to_f32(0x0400u) != 6.103515625e-5f) fail++;
    if (kv8_f32_to_f16_pos(65504.0f) != 0x7bffu) fail++;
    if (kv8_f32_to_f16_pos(1e9f) != 0x7bffu) fail++;
    if (kv8_f32_to_f16_pos(NAN) != 0u) fail++;

    /* Exhaustive 0-ULP check of pure-integer kv8_inv_scale(h) against IEEE-754 127.0f/s across all 30,721 valid scales */
    if (f32_bits(kv8_inv_scale(0u)) != 0u) fail++;
    for (uint32_t h = 0x0400u; h <= 0x7bffu; ++h) {
        float ref = 127.0f / kv8_f16_pos_to_f32((uint16_t)h);
        float got = kv8_inv_scale((uint16_t)h);
        if (f32_bits(ref) != f32_bits(got)) {
            fprintf(stderr, "  FAIL kv8_inv_scale(0x%04x) ref=0x%08x got=0x%08x\n", h, f32_bits(ref), f32_bits(got));
            fail++;
            break;
        }
    }
    /* Exact half-integer rounding ties (including exact round-1 OpFDiv tie v=-1.59375, s=3.1875 -> -63) */
    if (kv8_quant_i8(-1.59375f, kv8_inv_scale(kv8_f32_to_f16_pos(3.1875f))) != -63) fail++;
    if (kv8_quant_i8( 1.1640625f, kv8_inv_scale(kv8_f32_to_f16_pos(2.328125f))) !=  64) fail++;
    if (kv8_quant_i8(-1.7890625f, kv8_inv_scale(kv8_f32_to_f16_pos(3.578125f))) != -64) fail++;
    if (kv8_quant_i8(NAN, kv8_inv_scale(0x3c00u)) != 0) fail++;
    if (kv8_quant_i8(-0.0f, kv8_inv_scale(0x3c00u)) != 0) fail++;
    if (kv8_quant_i8(INFINITY, kv8_inv_scale(0x7bffu)) != 127) fail++;
    if (kv8_quant_i8(-INFINITY, kv8_inv_scale(0x7bffu)) != -127) fail++;

    /* Per-32-dim block independence: block 0 = 0, block 1 = quiet 0.003, block 2 = 1000.0, block 3 = 100000.0 */
    float x[256], y[256];
    memset(x, 0, sizeof(x));
    for (int i = 0; i < 32; ++i) x[32 + i] = 0.003f * sinf((float)i + 0.5f);
    for (int i = 0; i < 32; ++i) x[64 + i] = 1000.0f * cosf((float)i * 0.3f);
    for (int i = 0; i < 32; ++i) x[96 + i] = (i == 7) ? 100000.0f : -50000.0f;
    for (int i = 128; i < 256; ++i) x[i] = randn() * (1.0f + (float)(i / 32));

    uint32_t q[KV8_STRIDE_U32];
    cpu_kv8_quant_head(x, q);
    cpu_kv8_dequant_head(q, y);

    /* Block 0 must remain exact zero */
    for (int i = 0; i < 32; ++i) if (y[i] != 0.0f) fail++;
    /* Block 1 (quiet 0.003) must have <1% relative error (would be 100% zeroed on FP16 FTZ if storing amax/127!) */
    double e1 = 0.0, n1 = 0.0;
    for (int i = 32; i < 64; ++i) { double d = y[i] - x[i]; e1 += d * d; n1 += (double)x[i] * x[i]; }
    double rel1 = sqrt(e1 / n1);
    if (!(rel1 < 0.01)) { fprintf(stderr, "  FAIL quiet block relL2=%.6f\n", rel1); fail++; }
    /* Block 2 (1000.0) must have <1% relative error (would clip at 448 in FP8 E4M3!) */
    double e2 = 0.0, n2 = 0.0;
    for (int i = 64; i < 96; ++i) { double d = y[i] - x[i]; e2 += d * d; n2 += (double)x[i] * x[i]; }
    double rel2 = sqrt(e2 / n2);
    if (!(rel2 < 0.01)) { fprintf(stderr, "  FAIL large block relL2=%.6f\n", rel2); fail++; }
    /* Every stored int8 must stay in [-127, 127] (never -128) */
    for (uint32_t w = 0; w < 64u; ++w) {
        for (uint32_t k = 0; k < 4u; ++k) {
            int8_t v = (int8_t)((q[w] >> (k * 8u)) & 0xffu);
            if (v == -128) { fprintf(stderr, "  FAIL found -128 at word %u byte %u\n", w, k); fail++; }
        }
    }
    /* Byte-size / TFSTATE1 invariants */
    const uint32_t bf16_bpt = 11u * 2u * 256u * 2u * 2u; /* 22,528 */
    const uint32_t kv8_bpt  = 11u * 2u * KV8_HEAD_BYTES * 2u; /* 11,968 */
    if (bf16_bpt != 22528u || kv8_bpt != 11968u) fail++;

    /* Exercise cpu_qsa_prep_kv8 (nq=16 and nq=0 MTP), cpu_qsa_attn_kv8_exact, and cpu_qsa_pack_kv_f16_kv8 */
    {
        const uint32_t NQ = 16u, NKV = 2u, HD = 256u, RD = 64u, QSA_PW = 9216u, NT = 4u;
        uint16_t *P = (uint16_t *)malloc((size_t)NT * QSA_PW * 2u);
        uint16_t *Q = (uint16_t *)calloc((size_t)NT * NQ * HD, 2u);
        uint16_t *OUT = (uint16_t *)calloc((size_t)NT * NQ * HD, 2u);
        uint32_t *KC = (uint32_t *)calloc((size_t)NT * NKV * KV8_STRIDE_U32, 4u);
        uint32_t *VC = (uint32_t *)calloc((size_t)NT * NKV * KV8_STRIDE_U32, 4u);
        uint32_t *KC_mtp = (uint32_t *)calloc((size_t)NT * NKV * KV8_STRIDE_U32, 4u);
        uint32_t *VC_mtp = (uint32_t *)calloc((size_t)NT * NKV * KV8_STRIDE_U32, 4u);
        float QW[256], KW[256];
        for (uint32_t d = 0; d < HD; ++d) { QW[d] = randf(0.5f, 2.0f); KW[d] = randf(0.5f, 2.0f); }
        for (size_t i = 0; i < (size_t)NT * QSA_PW; ++i) P[i] = f32_to_bf16(randn());
        cpu_qsa_prep_kv8(P, QW, KW, Q, KC, VC, NQ, NKV, HD, RD, 0u, NT, QSA_PW, 1e-6f, log2f(1e7f), 0u);
        /* Verify nq=0 KV-only MTP path matches nq=16 KC/VC bit-for-bit on identical K/V rows */
        uint32_t kv_rows = 2u * NKV * HD;
        uint16_t *P_kv = (uint16_t *)malloc((size_t)NT * kv_rows * 2u);
        for (uint32_t t = 0; t < NT; ++t) {
            memcpy(P_kv + t * kv_rows, P + t * QSA_PW + NQ * 2u * HD, kv_rows * 2u);
        }
        cpu_qsa_prep_kv8(P_kv, QW, KW, Q, KC_mtp, VC_mtp, 0u, NKV, HD, RD, 0u, NT, kv_rows, 1e-6f, log2f(1e7f), 0u);
        if (memcmp(KC, KC_mtp, (size_t)NT * NKV * KV8_HEAD_BYTES) != 0) fail++;
        if (memcmp(VC, VC_mtp, (size_t)NT * NKV * KV8_HEAD_BYTES) != 0) fail++;

        cpu_qsa_attn_kv8_exact(Q, P, KC, VC, OUT, NQ, NKV, HD, 0u, NT, QSA_PW, 1.0f / sqrtf((float)HD), 0u);
        int any_nz = 0;
        for (size_t i = 0; i < (size_t)NT * NQ * HD; ++i) {
            float v = bf16_to_f32(OUT[i]);
            if (!isfinite(v)) fail++;
            if (v != 0.0f) any_nz = 1;
        }
        if (!any_nz) fail++;

        uint16_t *KT = (uint16_t *)malloc((size_t)4u * 256u * 32u * 2u);
        uint16_t *VP = (uint16_t *)malloc((size_t)4u * 8u * 32u * 32u * 2u);
        cpu_qsa_pack_kv_f16_kv8(KC, VC, KT, VP, NKV, 0u, NT, 4u, 0.25f);
        /* Verify padding beyond NT (pos=4..31 in blk 0) is exact 0 */
        for (uint32_t d = 0; d < 256u; ++d) {
            if (KT[d * 32u + NT] != 0u) fail++;
        }
        free(P); free(P_kv); free(Q); free(OUT); free(KC); free(VC); free(KC_mtp); free(VC_mtp); free(KT); free(VP);
    }

    printf("  PASS edge cases: quiet_0.003 relL2=%.5f, large_1000 relL2=%.5f, inv_scale 30721/30721 exact, bpt=%u vs %u (-%.3f%%)\n",
           rel1, rel2, kv8_bpt, bf16_bpt, 100.0 * (double)(bf16_bpt - kv8_bpt) / (double)bf16_bpt);
    return fail;
}

/* Explicitly emulate 32-lane (two 32-lane subgroups + shared-mem ^32 exchange, like GTX 1050 Ti) vs
 * 64-lane (one 64-lane subgroup with XOR 32..1 shuffles, like Adreno 840 S26) execution order for BOTH
 * qsa_prep_kv8 (ss, partner, kmx/vmx, pack4_i8, scale store) and qsa_attn_kv8 (dot XOR-tree reduction).
 * Proves 0 differing bits between 32-lane and 64-lane subgroup sizes! */
static int test_cpu_subgroup_order_equivalence(void) {
    uint32_t saved_rng = rng_st;
    rng_st = 0x64326432u;
    int fail = 0;
    const uint32_t NQ = 16u, NKV = 2u, HD = 256u, RD = 64u, QSA_PW = 9216u, NT = 4u;
    uint16_t *P = (uint16_t *)malloc((size_t)NT * QSA_PW * 2u);
    float QW[256], KW[256];
    for (uint32_t d = 0; d < HD; ++d) { QW[d] = randf(0.5f, 2.5f); KW[d] = randf(0.5f, 3.0f); }
    for (size_t i = 0; i < (size_t)NT * QSA_PW; ++i) P[i] = f32_to_bf16(randn() * 2.0f);

    uint16_t *Q32 = (uint16_t *)calloc((size_t)NT * NQ * HD, 2u);
    uint16_t *Q64 = (uint16_t *)calloc((size_t)NT * NQ * HD, 2u);
    uint32_t *KC32 = (uint32_t *)calloc((size_t)NT * NKV * KV8_STRIDE_U32, 4u);
    uint32_t *KC64 = (uint32_t *)calloc((size_t)NT * NKV * KV8_STRIDE_U32, 4u);
    uint32_t *VC32 = (uint32_t *)calloc((size_t)NT * NKV * KV8_STRIDE_U32, 4u);
    uint32_t *VC64 = (uint32_t *)calloc((size_t)NT * NKV * KV8_STRIDE_U32, 4u);

    const float eps = 1e-6f, log2base = log2f(1e7f);
    for (int sg_mode = 0; sg_mode < 2; ++sg_mode) {
        int is_sg64 = (sg_mode == 1);
        uint16_t *Qo = is_sg64 ? Q64 : Q32;
        uint32_t *KCo = is_sg64 ? KC64 : KC32;
        uint32_t *VCo = is_sg64 ? VC64 : VC32;
        for (uint32_t tok = 0; tok < NT; ++tok) {
            uint32_t pos = 137u + tok;
            uint32_t p_base = tok * QSA_PW;
            for (uint32_t head = 0; head < NQ + NKV; ++head) {
                int isq = (head < NQ);
                uint32_t src_base = p_base + (isq ? (head * 2u * HD) : (NQ * 2u * HD + (head - NQ) * HD));
                float x[64][4], ss[64], n[64][4], partner[64], r0[64];
                for (uint32_t t = 0; t < 64u; ++t) {
                    x[t][0] = bf16_to_f32(P[src_base + t]);
                    x[t][1] = bf16_to_f32(P[src_base + t + 64u]);
                    x[t][2] = bf16_to_f32(P[src_base + t + 128u]);
                    x[t][3] = bf16_to_f32(P[src_base + t + 192u]);
                    ss[t] = (x[t][0] * x[t][0] + x[t][2] * x[t][2]) + (x[t][1] * x[t][1] + x[t][3] * x[t][3]);
                }
                /* Step 32: sg64 uses subgroupShuffleXor(32); sg32 uses sh_tmp[t^32] across two 32-lane subgroups */
                float sh_tmp[64];
                if (is_sg64) {
                    float nxt[64];
                    for (uint32_t t = 0; t < 64u; ++t) nxt[t] = ss[t] + ss[t ^ 32u];
                    memcpy(ss, nxt, sizeof(ss));
                } else {
                    for (uint32_t t = 0; t < 64u; ++t) sh_tmp[t] = ss[t];
                    for (uint32_t t = 0; t < 64u; ++t) ss[t] += sh_tmp[t ^ 32u];
                }
                /* Intra-32 XOR masks 16..1 (identical on both 32-lane and 64-lane subgroups) */
                for (uint32_t m = 16u; m > 0u; m >>= 1u) {
                    float nxt[64];
                    for (uint32_t t = 0; t < 64u; ++t) nxt[t] = ss[t] + ss[t ^ m];
                    memcpy(ss, nxt, sizeof(ss));
                }
                const float *nw = isq ? QW : KW;
                for (uint32_t t = 0; t < 64u; ++t) {
                    float inv = 1.0f / sqrtf(ss[t] * (1.0f / (float)HD) + eps);
                    for (uint32_t k = 0; k < 4u; ++k) n[t][k] = cut_bf16((x[t][k] * inv) * nw[t + k * 64u]);
                }
                if (is_sg64) {
                    for (uint32_t t = 0; t < 64u; ++t) partner[t] = n[t ^ 32u][0];
                } else {
                    for (uint32_t t = 0; t < 64u; ++t) sh_tmp[t] = n[t][0];
                    for (uint32_t t = 0; t < 64u; ++t) partner[t] = sh_tmp[t ^ 32u];
                }
                for (uint32_t t = 0; t < 64u; ++t) {
                    uint32_t hr = RD >> 1u, i = t & 31u;
                    float angle = (float)pos * exp2f(-((float)i / (float)hr) * log2base);
                    float co = cosf(angle), si = sinf(angle);
                    r0[t] = (t < hr) ? (n[t][0] * co - partner[t] * si) : (partner[t] * si + n[t][0] * co);
                }
                if (isq) {
                    uint32_t qb = (tok * NQ + head) * HD;
                    for (uint32_t t = 0; t < 64u; ++t) {
                        Qo[qb + t]        = f32_to_bf16(r0[t]);
                        Qo[qb + t + 64u]  = f32_to_bf16(n[t][1]);
                        Qo[qb + t + 128u] = f32_to_bf16(n[t][2]);
                        Qo[qb + t + 192u] = f32_to_bf16(n[t][3]);
                    }
                } else {
                    uint32_t kvh = head - NQ;
                    uint32_t kv_u32 = (tok * NKV + kvh) * KV8_STRIDE_U32;
                    uint32_t v_base = p_base + NQ * 2u * HD + (NKV + kvh) * HD;
                    float kv[64][4], vv[64][4], kmx[64][4], vmx[64][4];
                    for (uint32_t t = 0; t < 64u; ++t) {
                        kv[t][0] = r0[t]; kv[t][1] = n[t][1]; kv[t][2] = n[t][2]; kv[t][3] = n[t][3];
                        for (uint32_t k = 0; k < 4u; ++k) {
                            vv[t][k] = bf16_to_f32(P[v_base + t + k * 64u]);
                            kmx[t][k] = fabsf(kv[t][k]);
                            vmx[t][k] = fabsf(vv[t][k]);
                        }
                    }
                    /* kv8_max32_v4: XOR masks 16..1 never cross bit 5 (32) */
                    for (uint32_t m = 16u; m > 0u; m >>= 1u) {
                        float nk[64][4], nv[64][4];
                        for (uint32_t t = 0; t < 64u; ++t) {
                            for (uint32_t k = 0; k < 4u; ++k) {
                                nk[t][k] = fmaxf(kmx[t][k], kmx[t ^ m][k]);
                                nv[t][k] = fmaxf(vmx[t][k], vmx[t ^ m][k]);
                            }
                        }
                        memcpy(kmx, nk, sizeof(kmx));
                        memcpy(vmx, nv, sizeof(vmx));
                    }
                    uint16_t ks16[64][4], vs16[64][4];
                    int qk[64][4], qv[64][4];
                    for (uint32_t t = 0; t < 64u; ++t) {
                        for (uint32_t k = 0; k < 4u; ++k) {
                            ks16[t][k] = kv8_f32_to_f16_pos(kmx[t][k]);
                            vs16[t][k] = kv8_f32_to_f16_pos(vmx[t][k]);
                            qk[t][k] = kv8_quant_i8(kv[t][k], kv8_inv_scale(ks16[t][k]));
                            qv[t][k] = kv8_quant_i8(vv[t][k], kv8_inv_scale(vs16[t][k]));
                        }
                    }
                    for (uint32_t w = 0; w < 16u; ++w) {
                        uint32_t t = w << 2u;
                        for (uint32_t k = 0; k < 4u; ++k) {
                            KCo[kv_u32 + w + k * 16u] =
                                ((uint32_t)(uint8_t)(int8_t)qk[t + 0u][k]) |
                                (((uint32_t)(uint8_t)(int8_t)qk[t + 1u][k]) << 8u) |
                                (((uint32_t)(uint8_t)(int8_t)qk[t + 2u][k]) << 16u) |
                                (((uint32_t)(uint8_t)(int8_t)qk[t + 3u][k]) << 24u);
                            VCo[kv_u32 + w + k * 16u] =
                                ((uint32_t)(uint8_t)(int8_t)qv[t + 0u][k]) |
                                (((uint32_t)(uint8_t)(int8_t)qv[t + 1u][k]) << 8u) |
                                (((uint32_t)(uint8_t)(int8_t)qv[t + 2u][k]) << 16u) |
                                (((uint32_t)(uint8_t)(int8_t)qv[t + 3u][k]) << 24u);
                        }
                    }
                    /* Scale store: sg64 shuffles t=32 -> t=0; sg32 passes through sh_sc[8] */
                    for (uint32_t k = 0; k < 4u; ++k) {
                        KCo[kv_u32 + 64u + k] = (uint32_t)ks16[0][k] | ((uint32_t)ks16[32][k] << 16u);
                        VCo[kv_u32 + 64u + k] = (uint32_t)vs16[0][k] | ((uint32_t)vs16[32][k] << 16u);
                    }
                }
            }
        }
    }
    if (memcmp(Q32, Q64, (size_t)NT * NQ * HD * 2u) != 0) fail++;
    if (memcmp(KC32, KC64, (size_t)NT * NKV * KV8_HEAD_BYTES) != 0) fail++;
    if (memcmp(VC32, VC64, (size_t)NT * NKV * KV8_HEAD_BYTES) != 0) fail++;

    /* Also verify 64-lane XOR(32,16,8,4,2,1) vs 32-lane (sh_half[^32] + XOR 16..1) attention dot reduction */
    for (uint32_t pos = 0; pos < NT; ++pos) {
        for (uint32_t h = 0; h < NQ; ++h) {
            uint32_t kvh = h / (NQ / NKV);
            const uint32_t *kc = KC64 + ((size_t)pos * NKV + kvh) * KV8_STRIDE_U32;
            float v32[64], v64[64];
            for (uint32_t t = 0; t < 64u; ++t) {
                uint32_t d0 = t << 2u, b = t >> 3u;
                uint32_t sw = kc[64u + (b >> 1u)];
                float sk = kv8_f16_pos_to_f32((b & 1u) ? (uint16_t)(sw >> 16u) : (uint16_t)(sw & 0xffffu));
                uint32_t kw = kc[t];
                const uint16_t *qh = Q64 + ((size_t)pos * NQ + h) * HD + d0;
                float d4 = (bf16_to_f32(qh[0]) * (float)(int8_t)(kw & 0xffu) +
                            bf16_to_f32(qh[1]) * (float)(int8_t)((kw >> 8u) & 0xffu)) +
                           (bf16_to_f32(qh[2]) * (float)(int8_t)((kw >> 16u) & 0xffu) +
                            bf16_to_f32(qh[3]) * (float)(int8_t)((kw >> 24u) & 0xffu));
                v32[t] = d4 * sk;
                v64[t] = d4 * sk;
            }
            /* 32-lane path: sh_half[t^32], then intra-subgroup XOR 16..1 */
            float sh[64];
            memcpy(sh, v32, sizeof(sh));
            for (uint32_t t = 0; t < 64u; ++t) v32[t] += sh[t ^ 32u];
            for (uint32_t m = 16u; m > 0u; m >>= 1u) {
                float nxt[64];
                for (uint32_t t = 0; t < 64u; ++t) nxt[t] = v32[t] + v32[t ^ m];
                memcpy(v32, nxt, sizeof(v32));
            }
            /* 64-lane path: single-subgroup XOR 32, 16, 8, 4, 2, 1 */
            for (uint32_t m = 32u; m > 0u; m >>= 1u) {
                float nxt[64];
                for (uint32_t t = 0; t < 64u; ++t) nxt[t] = v64[t] + v64[t ^ m];
                memcpy(v64, nxt, sizeof(v64));
            }
            /* Every lane 0..63 must hold identical bit pattern in 32-lane and 64-lane modes */
            for (uint32_t t = 0; t < 64u; ++t) {
                if (f32_bits(v32[t]) != f32_bits(v64[t]) || f32_bits(v64[t]) != f32_bits(v64[0])) {
                    fail++;
                    break;
                }
            }
        }
    }

    free(P); free(Q32); free(Q64); free(KC32); free(KC64); free(VC32); free(VC64);
    rng_st = saved_rng;
    if (fail == 0) {
        printf("  PASS subgroup 32-lane vs 64-lane order emulation: 0 differing bits (prep + attn)\n");
    } else {
        fprintf(stderr, "  FAIL subgroup 32-lane vs 64-lane order emulation (%d diffs)\n", fail);
    }
    return fail;
}

/* Exact CPU emulation of two-pass Split-KV8 (qsa_attn_split_qk_kv8 + qsa_attn_split_v_kv8).
 * sg_width == 64 emulates 64-lane Adreno (XOR 32..1 + 6-step Hillis-Steele shuffle prefix-max);
 * sg_width == 32 emulates 32-lane desktop GPUs (sh_half[t^32] + sh_m[64] barrier prefix-max).
 * out_tok_off controls the destination token slot in OUT (0 for MTP ranged s_qsa_split_v_t1). */
static void cpu_qsa_split_kv8_emul(
    const uint16_t *Q, const uint16_t *P, const uint32_t *KC, const uint32_t *VC,
    uint16_t *OUT, uint32_t nq, uint32_t nkv, uint32_t hd,
    uint32_t pos0, uint32_t n_tok, uint32_t qsa_pw, float scale,
    uint32_t tok_off_qk, uint32_t tok_off_v, uint32_t out_tok_off,
    uint32_t chunk_pos, uint32_t score_stride, uint32_t sg_width
) {
    const uint32_t g = nq / nkv;
    const uint32_t ntok_max = pos0 + n_tok;
    const uint32_t n_splits = (ntok_max + chunk_pos - 1u) / chunk_pos;
    const float eff_scale = scale * KV8_INV_127;

    float *SCORES = (float *)calloc((size_t)n_tok * nq * score_stride, sizeof(float));

    /* Pass 1: qsa_attn_split_qk_kv8.comp */
    for (uint32_t head = 0; head < nq; ++head) {
        uint32_t kvh = head / g;
        for (uint32_t split = 0; split < n_splits; ++split) {
            uint32_t pos_start = split * chunk_pos;
            if (pos_start >= ntok_max) continue;
            uint32_t pos_end = pos_start + chunk_pos;
            if (pos_end > ntok_max) pos_end = ntok_max;

            for (uint32_t pos = pos_start; pos < pos_end; ++pos) {
                const uint32_t *kc = KC + ((size_t)pos * nkv + kvh) * KV8_STRIDE_U32;
                for (uint32_t tk = 0; tk < n_tok; ++tk) {
                    if (pos > pos0 + tk) continue;
                    const uint16_t *qh = Q + ((size_t)(tok_off_qk + tk) * nq + head) * hd;
                    float lane_v[64];
                    for (uint32_t t = 0; t < 64u; ++t) {
                        uint32_t d0 = t << 2u;
                        uint32_t b = t >> 3u;
                        uint32_t sw = kc[64u + (b >> 1u)];
                        uint32_t sc_shift = (b & 1u) << 4u;
                        float sk = kv8_f16_pos_to_f32((sw >> sc_shift) & 0xffffu);
                        uint32_t kw = kc[t];
                        float pk0 = bf16_to_f32(qh[d0 + 0u]) * (float)(int8_t)(kw & 0xffu);
                        float pk1 = bf16_to_f32(qh[d0 + 1u]) * (float)(int8_t)((kw >> 8u) & 0xffu);
                        float pk2 = bf16_to_f32(qh[d0 + 2u]) * (float)(int8_t)((kw >> 16u) & 0xffu);
                        float pk3 = bf16_to_f32(qh[d0 + 3u]) * (float)(int8_t)((kw >> 24u) & 0xffu);
                        float s01 = pk0 + pk1;
                        float s23 = pk2 + pk3;
                        float d4 = s01 + s23;
                        lane_v[t] = d4 * sk;
                    }
                    if (sg_width >= 64u) {
                        float tmp[64];
                        for (uint32_t m = 32u; m > 0u; m >>= 1u) {
                            for (uint32_t t = 0; t < 64u; ++t) tmp[t] = lane_v[t] + lane_v[t ^ m];
                            memcpy(lane_v, tmp, sizeof(lane_v));
                        }
                    } else {
                        float sh[64];
                        memcpy(sh, lane_v, sizeof(sh));
                        for (uint32_t t = 0; t < 64u; ++t) lane_v[t] += sh[t ^ 32u];
                        float tmp[64];
                        for (uint32_t m = 16u; m > 0u; m >>= 1u) {
                            for (uint32_t t = 0; t < 64u; ++t) tmp[t] = lane_v[t] + lane_v[t ^ m];
                            memcpy(lane_v, tmp, sizeof(lane_v));
                        }
                    }
                    SCORES[((size_t)tk * nq + head) * score_stride + pos] = lane_v[0] * eff_scale;
                }
            }
        }
    }

    /* Pass 2: qsa_attn_split_v_kv8.comp (4 dtiles x 64 dims = 256) */
    for (uint32_t tk = 0; tk < n_tok; ++tk) {
        uint32_t ntok_tok = pos0 + tk + 1u;
        for (uint32_t head = 0; head < nq; ++head) {
            uint32_t kvh = head / g;
            const float *sc_row = SCORES + ((size_t)tk * nq + head) * score_stride;
            const uint16_t *gate = P + (size_t)(tok_off_v + tk) * qsa_pw + (size_t)head * 2u * hd + hd;
            uint16_t *dst = OUT + ((size_t)(out_tok_off + tk) * nq + head) * hd;

            for (uint32_t dtile = 0; dtile < 4u; ++dtile) {
                uint32_t sw_off = 64u + dtile;
                float m_prev = -3.402823466e38f;
                float l_lane[64];
                float acc_lane[64];
                for (uint32_t t = 0; t < 64u; ++t) { l_lane[t] = 0.0f; acc_lane[t] = 0.0f; }

                for (uint32_t base = 0; base < ntok_tok; base += 64u) {
                    uint32_t tile = ntok_tok - base;
                    if (tile > 64u) tile = 64u;

                    float s[64], sv0[64], sv1[64], cur_m[64], m_before[64];
                    for (uint32_t t = 0; t < 64u; ++t) {
                        if (t < tile) {
                            s[t] = sc_row[base + t];
                            uint32_t sw = VC[((size_t)(base + t) * nkv + kvh) * KV8_STRIDE_U32 + sw_off];
                            sv0[t] = kv8_f16_pos_to_f32(sw & 0xffffu);
                            sv1[t] = kv8_f16_pos_to_f32((sw >> 16u) & 0xffffu);
                        } else {
                            s[t] = -3.402823466e38f;
                            sv0[t] = 0.0f;
                            sv1[t] = 0.0f;
                        }
                        cur_m[t] = (t == 0u)
                            ? ((s[t] > m_prev) ? s[t] : m_prev)
                            : ((s[t] > -3.402823466e38f) ? s[t] : -3.402823466e38f);
                    }
                    /* 64-wide inclusive prefix max (identical for sg64 shuffle and sg32 sh_m) */
                    for (uint32_t step_d = 1u; step_d < 64u; step_d <<= 1u) {
                        float prev[64];
                        memcpy(prev, cur_m, sizeof(prev));
                        for (uint32_t t = 0; t < 64u; ++t) {
                            if (t >= step_d && prev[t - step_d] > cur_m[t]) cur_m[t] = prev[t - step_d];
                        }
                    }
                    for (uint32_t t = 0; t < 64u; ++t) {
                        m_before[t] = (t == 0u) ? m_prev : cur_m[t - 1u];
                    }
                    float m_next = cur_m[63u];

                    float sh_a[64], sh_p[64], sh_ps[2][64];
                    int all_one = (m_next == m_prev);
                    if (all_one) {
                        for (uint32_t t = 0; t < 64u; ++t) {
                            float pv = (t < tile) ? expf(s[t] - m_before[t]) : 0.0f;
                            sh_a[t] = 1.0f;
                            sh_p[t] = pv;
                            sh_ps[0][t] = pv * sv0[t];
                            sh_ps[1][t] = pv * sv1[t];
                        }
                    } else {
                        for (uint32_t t = 0; t < 64u; ++t) {
                            float av = 1.0f, pv = 0.0f;
                            if (t < tile) {
                                if (s[t] > m_before[t]) { av = expf(m_before[t] - s[t]); pv = 1.0f; }
                                else { av = 1.0f; pv = expf(s[t] - m_before[t]); }
                            }
                            sh_a[t] = av;
                            sh_p[t] = pv;
                            sh_ps[0][t] = pv * sv0[t];
                            sh_ps[1][t] = pv * sv1[t];
                        }
                    }

                    for (uint32_t k = 0; k < tile; ++k) {
                        const uint32_t *vc = VC + ((size_t)(base + k) * nkv + kvh) * KV8_STRIDE_U32;
                        float ak = sh_a[k];
                        float pk = sh_p[k];
                        for (uint32_t t = 0; t < 64u; ++t) {
                            uint32_t half_b = t >> 5u;
                            uint32_t w = vc[dtile * 16u + (t >> 2u)];
                            int8_t qi = (int8_t)((w >> ((t & 3u) << 3u)) & 0xffu);
                            float vv = (float)qi;
                            float psk = sh_ps[half_b][k];
                            acc_lane[t] = fmaf(acc_lane[t], ak, psk * vv);
                            l_lane[t] = fmaf(l_lane[t], ak, pk);
                        }
                    }
                    m_prev = m_next;
                }

                for (uint32_t t = 0; t < 64u; ++t) {
                    uint32_t d = dtile * 64u + t;
                    float l_s = l_lane[t] * 127.0f;
                    dst[d] = f32_to_bf16(cut_bf16(acc_lane[t] / l_s) * cut_bf16(tf_sigmoid_f(bf16_to_f32(gate[d]))));
                }
            }
        }
    }
    free(SCORES);
}

static int test_cpu_split_kv8_emulation(void) {
    printf("[1c/4] CPU 64-lane & 32-lane Split-KV8 emulation vs serial KV8 (0 bit diffs up to 4K)...\n");
    uint32_t saved_rng = rng_st;
    rng_st = 0x51782026u;
    const uint32_t NQ = 16u, NKV = 2u, HD = 256u, QSA_PW = 9216u;
    const uint32_t MAX_CTX = 4096u, MAX_TOK = 4u;
    const float scale = 1.0f / sqrtf((float)HD);

    uint16_t *Q = (uint16_t *)malloc((size_t)MAX_TOK * NQ * HD * 2u);
    uint16_t *P = (uint16_t *)malloc((size_t)MAX_TOK * QSA_PW * 2u);
    uint32_t *KC = (uint32_t *)malloc((size_t)MAX_CTX * NKV * KV8_STRIDE_U32 * 4u);
    uint32_t *VC = (uint32_t *)malloc((size_t)MAX_CTX * NKV * KV8_STRIDE_U32 * 4u);
    uint16_t *O_ser = (uint16_t *)malloc((size_t)MAX_TOK * NQ * HD * 2u);
    uint16_t *O_s64 = (uint16_t *)malloc((size_t)MAX_TOK * NQ * HD * 2u);
    uint16_t *O_s32 = (uint16_t *)malloc((size_t)MAX_TOK * NQ * HD * 2u);

    for (size_t i = 0; i < (size_t)MAX_TOK * NQ * HD; ++i) Q[i] = f32_to_bf16(randn() * 1.1f);
    for (size_t i = 0; i < (size_t)MAX_TOK * QSA_PW; ++i) P[i] = f32_to_bf16(randn() * 1.5f);
    for (uint32_t p = 0; p < MAX_CTX; ++p) {
        float sink = (p < 4u) ? 3.5f : ((p == MAX_CTX - 1u) ? 5.0f : 1.0f);
        for (uint32_t kvh = 0; kvh < NKV; ++kvh) {
            float kf[256], vf[256];
            for (uint32_t d = 0; d < HD; ++d) {
                kf[d] = cut_bf16(randn() * sink);
                vf[d] = cut_bf16(randn() * ((d == 44u || d == 200u) ? 12.0f : 0.9f) * sink);
            }
            cpu_kv8_quant_head(kf, KC + ((size_t)p * NKV + kvh) * KV8_STRIDE_U32);
            cpu_kv8_quant_head(vf, VC + ((size_t)p * NKV + kvh) * KV8_STRIDE_U32);
        }
    }

    const struct { const char *tag; uint32_t pos0, n_tok, tok_off, chunk; int mtp_ranged; } cases[] = {
        { "M1_ntok1",          0u,    1u, 0u,  64u, 0 },
        { "M2_ntok2",          0u,    2u, 0u,  64u, 0 },
        { "M1_chunk_edge63",   62u,   1u, 0u,  64u, 0 },
        { "M1_chunk_edge64",   63u,   1u, 0u,  64u, 0 },
        { "M1_chunk_edge65",   64u,   1u, 0u,  64u, 0 },
        { "M1_513_c64",        512u,  1u, 0u,  64u, 0 },
        { "M2_514_c17",        512u,  2u, 0u,  17u, 0 },
        { "specM3_1027_c64",   1024u, 3u, 0u,  64u, 0 },
        { "specM4_2052_c128",  2048u, 4u, 0u, 128u, 0 },
        { "M1_4096_c64",       4095u, 1u, 0u,  64u, 0 },
        { "M2_4096_c64",       4094u, 2u, 0u,  64u, 0 },
        { "MTP_t1_ranged_4k",  4095u, 1u, 1u,  64u, 1 },
    };

    int fail = 0;
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        uint32_t pos0 = cases[ci].pos0, nt = cases[ci].n_tok, toff = cases[ci].tok_off, ch = cases[ci].chunk;
        uint32_t out_off = cases[ci].mtp_ranged ? 0u : toff;
        memset(O_ser, 0xaa, (size_t)MAX_TOK * NQ * HD * 2u);
        memset(O_s64, 0xbb, (size_t)MAX_TOK * NQ * HD * 2u);
        memset(O_s32, 0xcc, (size_t)MAX_TOK * NQ * HD * 2u);

        cpu_qsa_attn_kv8_exact(Q, P, KC, VC, O_ser, NQ, NKV, HD, pos0, nt, QSA_PW, scale, toff);
        cpu_qsa_split_kv8_emul(Q, P, KC, VC, O_s64, NQ, NKV, HD, pos0, nt, QSA_PW, scale, toff, toff, out_off, ch, MAX_CTX, 64u);
        cpu_qsa_split_kv8_emul(Q, P, KC, VC, O_s32, NQ, NKV, HD, pos0, nt, QSA_PW, scale, toff, toff, out_off, ch, MAX_CTX, 32u);

        size_t d64 = 0, d32 = 0;
        const uint16_t *ref_p = O_ser + (size_t)toff * NQ * HD;
        const uint16_t *s64_p = O_s64 + (size_t)out_off * NQ * HD;
        const uint16_t *s32_p = O_s32 + (size_t)out_off * NQ * HD;
        size_t n_el = (size_t)nt * NQ * HD;
        for (size_t i = 0; i < n_el; ++i) {
            if (ref_p[i] != s64_p[i]) d64++;
            if (ref_p[i] != s32_p[i]) d32++;
        }
        if (d64 > 0 || d32 > 0) {
            fprintf(stderr, "  FAIL [CPU] %-18s ntok=%4u M=%u c=%3u diffs(sg64=%zu, sg32=%zu)\n",
                    cases[ci].tag, pos0 + nt, nt, ch, d64, d32);
            fail++;
        }
    }

    /* Special stress: monotonic increasing scores (exercises !all_one on every single 64-pos block) + all-zero scores */
    for (int stress = 0; stress < 2; ++stress) {
        uint32_t pos0 = 255u;
        for (uint32_t p = 0; p <= pos0; ++p) {
            float k_val = (stress == 0) ? ((float)(p + 1u) * 0.02f) : 0.0f;
            float kf[256], vf[256];
            for (uint32_t d = 0; d < HD; ++d) {
                kf[d] = k_val;
                vf[d] = (stress == 0) ? (0.5f * sinf((float)(p * 3u + d))) : (float)((d & 7u) - 3u);
            }
            for (uint32_t kvh = 0; kvh < NKV; ++kvh) {
                cpu_kv8_quant_head(kf, KC + ((size_t)p * NKV + kvh) * KV8_STRIDE_U32);
                cpu_kv8_quant_head(vf, VC + ((size_t)p * NKV + kvh) * KV8_STRIDE_U32);
            }
        }
        for (uint32_t i = 0; i < NQ * HD; ++i) Q[i] = f32_to_bf16((stress == 0) ? 0.5f : 0.0f);
        cpu_qsa_attn_kv8_exact(Q, P, KC, VC, O_ser, NQ, NKV, HD, pos0, 1u, QSA_PW, scale, 0u);
        cpu_qsa_split_kv8_emul(Q, P, KC, VC, O_s64, NQ, NKV, HD, pos0, 1u, QSA_PW, scale, 0u, 0u, 0u, 64u, MAX_CTX, 64u);
        cpu_qsa_split_kv8_emul(Q, P, KC, VC, O_s32, NQ, NKV, HD, pos0, 1u, QSA_PW, scale, 0u, 0u, 0u, 64u, MAX_CTX, 32u);
        for (size_t i = 0; i < (size_t)NQ * HD; ++i) {
            if (O_ser[i] != O_s64[i] || O_ser[i] != O_s32[i]) { fail++; break; }
        }
    }

    free(Q); free(P); free(KC); free(VC); free(O_ser); free(O_s64); free(O_s32);
    rng_st = saved_rng;
    if (fail == 0) {
        printf("  PASS CPU Split-KV8 emulation (12 cases up to 4K + monotonic + zero-score): 0 bit diffs (sg64 & sg32)\n");
    }
    return fail;
}

/* ---- Round 4: CPU 0-bit serial-vs-split parity for all KV8 quality-fix variants ---- */
#define KV8_FLAG_K_BF16_T  1u
#define KV8_FLAG_K_ROT_T   2u
#define KV8_FLAG_K_G8_T    4u
#define KV8_G8_STRIDE_U32  80u
#define KV8_FP_STRIDE_U32  128u

static void cpu_fwht256_exact(const float in[256], float out[256]) {
    float v[256];
    memcpy(v, in, sizeof(v));
    for (uint32_t s = 128u; s >= 1u; s >>= 1u) {
        for (uint32_t i = 0u; i < 256u; i += s * 2u) {
            for (uint32_t j = 0u; j < s; ++j) {
                float a = v[i + j];
                float b = v[i + j + s];
                v[i + j] = a + b;
                v[i + j + s] = a - b;
            }
        }
        if (s == 1u) break;
    }
    for (uint32_t i = 0u; i < 256u; ++i) out[i] = v[i] * 0.0625f;
}

static void cpu_pack_bf16_u32(const float x[256], uint32_t out[KV8_FP_STRIDE_U32]) {
    for (uint32_t i = 0u; i < 128u; ++i) {
        uint32_t h0 = (uint32_t)f32_to_bf16(x[2u * i]);
        uint32_t h1 = (uint32_t)f32_to_bf16(x[2u * i + 1u]);
        out[i] = h0 | (h1 << 16u);
    }
}

static void cpu_kv8_quant_head_g8(const float x[256], uint32_t out_u32[KV8_G8_STRIDE_U32]) {
    uint16_t sc16[32];
    for (uint32_t b = 0u; b < 32u; ++b) {
        float mx = 0.0f;
        for (uint32_t i = 0u; i < 8u; ++i) {
            float a = fabsf(x[b * 8u + i]);
            if (a > mx) mx = a;
        }
        uint16_t h = kv8_f32_to_f16_pos(mx);
        sc16[b] = h;
        float inv = kv8_inv_scale(h);
        for (uint32_t g = 0u; g < 2u; ++g) {
            uint32_t b0 = (uint32_t)(uint8_t)(int8_t)kv8_quant_i8(x[b * 8u + g * 4u + 0u], inv);
            uint32_t b1 = (uint32_t)(uint8_t)(int8_t)kv8_quant_i8(x[b * 8u + g * 4u + 1u], inv);
            uint32_t b2 = (uint32_t)(uint8_t)(int8_t)kv8_quant_i8(x[b * 8u + g * 4u + 2u], inv);
            uint32_t b3 = (uint32_t)(uint8_t)(int8_t)kv8_quant_i8(x[b * 8u + g * 4u + 3u], inv);
            out_u32[b * 2u + g] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
    }
    for (uint32_t p = 0u; p < 16u; ++p) {
        out_u32[64u + p] = (uint32_t)sc16[2u * p] | ((uint32_t)sc16[2u * p + 1u] << 16u);
    }
}

static inline float unpack_bf16_lo(uint32_t w) { return bits_f32(w << 16u); }
static inline float unpack_bf16_hi(uint32_t w) { return bits_f32(w & 0xffff0000u); }

static void cpu_qsa_attn_kv8_cfg_serial(
    const uint16_t *Q, const uint16_t *P, const uint32_t *KC, const uint32_t *VC,
    uint16_t *OUT, uint32_t NQ, uint32_t NKV, uint32_t QSA_PW,
    uint32_t pos0, uint32_t n_tok, float scale, uint32_t cfg)
{
    const int k_bf16 = (cfg & KV8_FLAG_K_BF16_T) != 0u;
    const int k_g8   = !k_bf16 && ((cfg & KV8_FLAG_K_G8_T) != 0u);
    const uint32_t sink_n   = (cfg >> 8u) & 0xffu;
    const uint32_t recent_w = ((cfg >> 16u) & 0xffu) << 2u;
    const uint32_t ring_pow = (cfg >> 24u) & 0xfu;
    const uint32_t ring_w   = ring_pow ? (1u << ring_pow) : 0u;
    const uint32_t ring_msk = ring_w ? (ring_w - 1u) : 0u;
    const uint32_t fp_slots = sink_n + ring_w;
    const int has_fp = fp_slots > 0u;
    const uint32_t k_stride = k_bf16 ? KV8_FP_STRIDE_U32 : (k_g8 ? KV8_G8_STRIDE_U32 : KV8_STRIDE_U32);
    const uint32_t fp_prefix = fp_slots * NKV * KV8_FP_STRIDE_U32;
    const uint32_t k_base0 = k_bf16 ? 0u : fp_prefix;
    const uint32_t v_base0 = fp_prefix;
    const uint32_t ntok_all = pos0 + n_tok;
    const uint32_t fp_rec_start = (recent_w == 0u) ? 0xffffffffu : ((ntok_all > recent_w) ? (ntok_all - recent_w) : 0u);
    const float eff_scale = scale * (1.0f / 127.0f);

    for (uint32_t tok = 0u; tok < n_tok; ++tok) {
        uint32_t ntok_tok = pos0 + tok + 1u;
        for (uint32_t h = 0u; h < NQ; ++h) {
            uint32_t kvh = h / (NQ / NKV);
            const uint16_t *qh = Q + ((size_t)tok * NQ + h) * 256u;
            const uint16_t *gh = P + (size_t)tok * QSA_PW + (size_t)h * 512u + 256u;
            float m = -3.402823466e38f;
            float l = 0.0f;
            float acc[256];
            memset(acc, 0, sizeof(acc));

            for (uint32_t pos = 0u; pos < ntok_tok; ++pos) {
                int use_fp = has_fp && ((pos < sink_n) || (pos >= fp_rec_start));
                uint32_t fp_slot = (pos < sink_n) ? pos : (sink_n + (pos & ring_msk));
                const uint32_t *k_fp = KC + ((size_t)fp_slot * NKV + kvh) * KV8_FP_STRIDE_U32;
                const uint32_t *v_fp = VC + ((size_t)fp_slot * NKV + kvh) * KV8_FP_STRIDE_U32;
                const uint32_t *k_rec = KC + k_base0 + ((size_t)pos * NKV + kvh) * k_stride;
                const uint32_t *v_rec = VC + v_base0 + ((size_t)pos * NKV + kvh) * KV8_STRIDE_U32;

                float lane_v[64];
                for (uint32_t t = 0u; t < 64u; ++t) {
                    uint32_t d0 = t << 2u;
                    float q0 = bf16_to_f32(qh[d0 + 0u]), q1 = bf16_to_f32(qh[d0 + 1u]);
                    float q2 = bf16_to_f32(qh[d0 + 2u]), q3 = bf16_to_f32(qh[d0 + 3u]);
                    if (k_bf16 || use_fp) {
                        const uint32_t *kp = k_bf16 ? k_rec : k_fp;
                        uint32_t w0 = kp[2u * t], w1 = kp[2u * t + 1u];
                        float s01 = q0 * unpack_bf16_lo(w0) + q1 * unpack_bf16_hi(w0);
                        float s23 = q2 * unpack_bf16_lo(w1) + q3 * unpack_bf16_hi(w1);
                        lane_v[t] = s01 + s23;
                    } else {
                        uint32_t b_k = k_g8 ? (t >> 1u) : (t >> 3u);
                        uint32_t sw = k_rec[64u + (b_k >> 1u)];
                        float sk = kv8_f16_pos_to_f32((uint16_t)((sw >> ((b_k & 1u) << 4u)) & 0xffffu));
                        uint32_t kw = k_rec[t];
                        float s01 = q0 * (float)(int8_t)(kw & 0xffu) + q1 * (float)(int8_t)((kw >> 8u) & 0xffu);
                        float s23 = q2 * (float)(int8_t)((kw >> 16u) & 0xffu) + q3 * (float)(int8_t)((kw >> 24u) & 0xffu);
                        lane_v[t] = (s01 + s23) * sk;
                    }
                }
                for (uint32_t mask = 32u; mask > 0u; mask >>= 1u) {
                    float tmp[64];
                    for (uint32_t t = 0u; t < 64u; ++t) tmp[t] = lane_v[t] + lane_v[t ^ mask];
                    memcpy(lane_v, tmp, sizeof(lane_v));
                }
                float score = (k_bf16 || use_fp) ? (lane_v[0] * scale) : (lane_v[0] * eff_scale);
                float alpha, p;
                if (score > m) { alpha = expf(m - score); p = 1.0f; m = score; }
                else { alpha = 1.0f; p = expf(score - m); }

                for (uint32_t t = 0u; t < 64u; ++t) {
                    uint32_t d0 = t << 2u;
                    float sv, v0, v1, v2, v3;
                    if (use_fp) {
                        sv = 127.0f;
                        uint32_t w0 = v_fp[2u * t], w1 = v_fp[2u * t + 1u];
                        v0 = unpack_bf16_lo(w0); v1 = unpack_bf16_hi(w0);
                        v2 = unpack_bf16_lo(w1); v3 = unpack_bf16_hi(w1);
                    } else {
                        uint32_t b_v = t >> 3u;
                        uint32_t sw = v_rec[64u + (b_v >> 1u)];
                        sv = kv8_f16_pos_to_f32((uint16_t)((sw >> ((b_v & 1u) << 4u)) & 0xffffu));
                        uint32_t vw = v_rec[t];
                        v0 = (float)(int8_t)(vw & 0xffu);
                        v1 = (float)(int8_t)((vw >> 8u) & 0xffu);
                        v2 = (float)(int8_t)((vw >> 16u) & 0xffu);
                        v3 = (float)(int8_t)((vw >> 24u) & 0xffu);
                    }
                    float ps = p * sv;
                    acc[d0 + 0u] = fmaf(acc[d0 + 0u], alpha, ps * v0);
                    acc[d0 + 1u] = fmaf(acc[d0 + 1u], alpha, ps * v1);
                    acc[d0 + 2u] = fmaf(acc[d0 + 2u], alpha, ps * v2);
                    acc[d0 + 3u] = fmaf(acc[d0 + 3u], alpha, ps * v3);
                }
                l = fmaf(l, alpha, p);
            }
            float l_scaled = l * 127.0f;
            uint16_t *oh = OUT + ((size_t)tok * NQ + h) * 256u;
            for (uint32_t d = 0u; d < 256u; ++d) {
                oh[d] = f32_to_bf16(cut_bf16(acc[d] / l_scaled) * cut_bf16(tf_sigmoid_f(bf16_to_f32(gh[d]))));
            }
        }
    }
}

static void cpu_qsa_attn_kv8_cfg_split(
    const uint16_t *Q, const uint16_t *P, const uint32_t *KC, const uint32_t *VC,
    uint16_t *OUT, uint32_t NQ, uint32_t NKV, uint32_t QSA_PW,
    uint32_t pos0, uint32_t n_tok, uint32_t chunk_pos, float scale, uint32_t cfg, int emul_sg32)
{
    const int k_bf16 = (cfg & KV8_FLAG_K_BF16_T) != 0u;
    const int k_g8   = !k_bf16 && ((cfg & KV8_FLAG_K_G8_T) != 0u);
    const uint32_t sink_n   = (cfg >> 8u) & 0xffu;
    const uint32_t recent_w = ((cfg >> 16u) & 0xffu) << 2u;
    const uint32_t ring_pow = (cfg >> 24u) & 0xfu;
    const uint32_t ring_w   = ring_pow ? (1u << ring_pow) : 0u;
    const uint32_t ring_msk = ring_w ? (ring_w - 1u) : 0u;
    const uint32_t fp_slots = sink_n + ring_w;
    const int has_fp = fp_slots > 0u;
    const uint32_t k_stride = k_bf16 ? KV8_FP_STRIDE_U32 : (k_g8 ? KV8_G8_STRIDE_U32 : KV8_STRIDE_U32);
    const uint32_t fp_prefix = fp_slots * NKV * KV8_FP_STRIDE_U32;
    const uint32_t k_base0 = k_bf16 ? 0u : fp_prefix;
    const uint32_t v_base0 = fp_prefix;
    const uint32_t ntok_all = pos0 + n_tok;
    const uint32_t fp_rec_start = (recent_w == 0u) ? 0xffffffffu : ((ntok_all > recent_w) ? (ntok_all - recent_w) : 0u);
    const float eff_scale = scale * (1.0f / 127.0f);
    (void)emul_sg32;

    float *scores = (float *)calloc((size_t)n_tok * NQ * ntok_all, sizeof(float));
    uint32_t n_splits = (ntok_all + chunk_pos - 1u) / chunk_pos;

    /* Pass 1: chunk-parallel Q*K */
    for (uint32_t h = 0u; h < NQ; ++h) {
        uint32_t kvh = h / (NQ / NKV);
        for (uint32_t sp = 0u; sp < n_splits; ++sp) {
            uint32_t ps = sp * chunk_pos;
            uint32_t pe = ps + chunk_pos;
            if (pe > ntok_all) pe = ntok_all;
            for (uint32_t pos = ps; pos < pe; ++pos) {
                int use_fp = has_fp && ((pos < sink_n) || (pos >= fp_rec_start));
                uint32_t fp_slot = (pos < sink_n) ? pos : (sink_n + (pos & ring_msk));
                const uint32_t *k_fp = KC + ((size_t)fp_slot * NKV + kvh) * KV8_FP_STRIDE_U32;
                const uint32_t *k_rec = KC + k_base0 + ((size_t)pos * NKV + kvh) * k_stride;
                for (uint32_t tok = 0u; tok < n_tok; ++tok) {
                    if (pos > pos0 + tok) continue;
                    const uint16_t *qh = Q + ((size_t)tok * NQ + h) * 256u;
                    float lane_v[64];
                    for (uint32_t t = 0u; t < 64u; ++t) {
                        uint32_t d0 = t << 2u;
                        float q0 = bf16_to_f32(qh[d0 + 0u]), q1 = bf16_to_f32(qh[d0 + 1u]);
                        float q2 = bf16_to_f32(qh[d0 + 2u]), q3 = bf16_to_f32(qh[d0 + 3u]);
                        if (k_bf16 || use_fp) {
                            const uint32_t *kp = k_bf16 ? k_rec : k_fp;
                            uint32_t w0 = kp[2u * t], w1 = kp[2u * t + 1u];
                            lane_v[t] = (q0 * unpack_bf16_lo(w0) + q1 * unpack_bf16_hi(w0))
                                      + (q2 * unpack_bf16_lo(w1) + q3 * unpack_bf16_hi(w1));
                        } else {
                            uint32_t b_k = k_g8 ? (t >> 1u) : (t >> 3u);
                            uint32_t sw = k_rec[64u + (b_k >> 1u)];
                            float sk = kv8_f16_pos_to_f32((uint16_t)((sw >> ((b_k & 1u) << 4u)) & 0xffffu));
                            uint32_t kw = k_rec[t];
                            float s01 = q0 * (float)(int8_t)(kw & 0xffu) + q1 * (float)(int8_t)((kw >> 8u) & 0xffu);
                            float s23 = q2 * (float)(int8_t)((kw >> 16u) & 0xffu) + q3 * (float)(int8_t)((kw >> 24u) & 0xffu);
                            lane_v[t] = (s01 + s23) * sk;
                        }
                    }
                    for (uint32_t mask = 32u; mask > 0u; mask >>= 1u) {
                        float tmp[64];
                        for (uint32_t t = 0u; t < 64u; ++t) tmp[t] = lane_v[t] + lane_v[t ^ mask];
                        memcpy(lane_v, tmp, sizeof(lane_v));
                    }
                    scores[((size_t)tok * NQ + h) * ntok_all + pos] = (k_bf16 || use_fp) ? (lane_v[0] * scale) : (lane_v[0] * eff_scale);
                }
            }
        }
    }

    /* Pass 2: 64-pos prefix max + hoisted scale / FP-slot V-accumulate */
    for (uint32_t tok = 0u; tok < n_tok; ++tok) {
        uint32_t ntok_tok = pos0 + tok + 1u;
        for (uint32_t h = 0u; h < NQ; ++h) {
            uint32_t kvh = h / (NQ / NKV);
            const uint16_t *gh = P + (size_t)tok * QSA_PW + (size_t)h * 512u + 256u;
            uint16_t *oh = OUT + ((size_t)tok * NQ + h) * 256u;
            const float *sh = scores + ((size_t)tok * NQ + h) * ntok_all;

            for (uint32_t dtile = 0u; dtile < 4u; ++dtile) {
                float m_prev = -3.402823466e38f;
                float l = 0.0f;
                float acc[64];
                memset(acc, 0, sizeof(acc));

                for (uint32_t base = 0u; base < ntok_tok; base += 64u) {
                    uint32_t tile = (ntok_tok - base < 64u) ? (ntok_tok - base) : 64u;
                    float cur_m[64], m_bef[64], s_loc[64], sv0[64], sv1[64], a_loc[64], p_loc[64], ps0[64], ps1[64];
                    int fp_loc[64];
                    for (uint32_t t = 0u; t < 64u; ++t) {
                        uint32_t pos = base + t;
                        s_loc[t] = (t < tile) ? sh[pos] : -3.402823466e38f;
                        fp_loc[t] = (t < tile) && has_fp && ((pos < sink_n) || (pos >= fp_rec_start));
                        if (t < tile) {
                            if (fp_loc[t]) {
                                sv0[t] = 127.0f; sv1[t] = 127.0f;
                            } else {
                                const uint32_t *v_rec = VC + v_base0 + ((size_t)pos * NKV + kvh) * KV8_STRIDE_U32;
                                uint32_t sw = v_rec[64u + dtile];
                                sv0[t] = kv8_f16_pos_to_f32((uint16_t)(sw & 0xffffu));
                                sv1[t] = kv8_f16_pos_to_f32((uint16_t)(sw >> 16u));
                            }
                        } else { sv0[t] = 0.0f; sv1[t] = 0.0f; }
                        cur_m[t] = (t == 0u) ? ((s_loc[t] > m_prev) ? s_loc[t] : m_prev) : s_loc[t];
                    }
                    for (uint32_t sd = 1u; sd < 64u; sd <<= 1u) {
                        float nxt[64];
                        for (uint32_t t = 0u; t < 64u; ++t) {
                            nxt[t] = (t >= sd && cur_m[t - sd] > cur_m[t]) ? cur_m[t - sd] : cur_m[t];
                        }
                        memcpy(cur_m, nxt, sizeof(cur_m));
                    }
                    for (uint32_t t = 0u; t < 64u; ++t) m_bef[t] = (t == 0u) ? m_prev : cur_m[t - 1u];
                    float m_next = cur_m[63];
                    int all_one = (m_next == m_prev);
                    for (uint32_t t = 0u; t < 64u; ++t) {
                        if (all_one) {
                            a_loc[t] = 1.0f;
                            p_loc[t] = (t < tile) ? expf(s_loc[t] - m_bef[t]) : 0.0f;
                        } else if (t < tile) {
                            if (s_loc[t] > m_bef[t]) { a_loc[t] = expf(m_bef[t] - s_loc[t]); p_loc[t] = 1.0f; }
                            else { a_loc[t] = 1.0f; p_loc[t] = expf(s_loc[t] - m_bef[t]); }
                        } else { a_loc[t] = 1.0f; p_loc[t] = 0.0f; }
                        ps0[t] = p_loc[t] * sv0[t];
                        ps1[t] = p_loc[t] * sv1[t];
                    }
                    for (uint32_t k = 0u; k < tile; ++k) {
                        uint32_t pos = base + k;
                        uint32_t fp_slot = (pos < sink_n) ? pos : (sink_n + (pos & ring_msk));
                        const uint32_t *v_fp = VC + ((size_t)fp_slot * NKV + kvh) * KV8_FP_STRIDE_U32;
                        const uint32_t *v_rec = VC + v_base0 + ((size_t)pos * NKV + kvh) * KV8_STRIDE_U32;
                        for (uint32_t t = 0u; t < 64u; ++t) {
                            uint32_t d = dtile * 64u + t;
                            float vv;
                            if (fp_loc[k]) {
                                uint32_t w = v_fp[d >> 1u];
                                vv = (d & 1u) ? unpack_bf16_hi(w) : unpack_bf16_lo(w);
                            } else {
                                uint32_t w = v_rec[dtile * 16u + (t >> 2u)];
                                vv = (float)(int8_t)((w >> ((t & 3u) << 3u)) & 0xffu);
                            }
                            float psk = (t < 32u) ? ps0[k] : ps1[k];
                            acc[t] = fmaf(acc[t], a_loc[k], psk * vv);
                        }
                        l = fmaf(l, a_loc[k], p_loc[k]);
                    }
                    m_prev = m_next;
                }
                float l_scaled = l * 127.0f;
                for (uint32_t t = 0u; t < 64u; ++t) {
                    uint32_t d = dtile * 64u + t;
                    oh[d] = f32_to_bf16(cut_bf16(acc[t] / l_scaled) * cut_bf16(tf_sigmoid_f(bf16_to_f32(gh[d]))));
                }
            }
        }
    }
    free(scores);
}

static int test_cpu_kv8_variants_parity(void) {
    printf("[1d/4] CPU 0-bit serial-vs-split parity for all Round 4 KV8 quality-fix variants...\n");
    uint32_t saved_rng = rng_st;
    rng_st = 0x44556677u;
    int fail = 0;

    const uint32_t NQ = 16u, NKV = 2u, QSA_PW = 9216u;
    const uint32_t T = 640u; /* > 512 so recent ring wraps cleanly */
    const float scale = 1.0f / 16.0f;

    const struct { const char *name; uint32_t cfg; uint32_t n_tok; uint32_t chunk; } variants[] = {
        { "KV8=v (K_BF16, M=2 c64)",              KV8_FLAG_K_BF16_T,                                              2u, 64u },
        { "KV8=v (K_BF16, M=4 c17)",              KV8_FLAG_K_BF16_T,                                              4u, 17u },
        { "K_ROT (FWHT-256, M=2 c64)",            KV8_FLAG_K_ROT_T,                                               2u, 64u },
        { "K_G8 (g=8 K, M=2 c64)",                KV8_FLAG_K_G8_T,                                                2u, 64u },
        { "K_G8 (g=8 K, M=4 c17)",                KV8_FLAG_K_G8_T,                                                4u, 17u },
        { "SINK16+REC128 (ring256, M=1 c64)",     (16u << 8u) | (32u << 16u) | (8u << 24u),                       1u, 64u },
        { "SINK16+REC128 (ring256, M=2 c17)",     (16u << 8u) | (32u << 16u) | (8u << 24u),                       2u, 17u },
        { "K_ROT+SINK16+REC128 (M=4 c64)",        KV8_FLAG_K_ROT_T | (16u << 8u) | (32u << 16u) | (8u << 24u),    4u, 64u },
        { "KV8=v+SINK16+REC128 (M=2 c64)",        KV8_FLAG_K_BF16_T | (16u << 8u) | (32u << 16u) | (8u << 24u),   2u, 64u },
    };

    float *K_raw = (float *)malloc((size_t)T * NKV * 256u * sizeof(float));
    float *V_raw = (float *)malloc((size_t)T * NKV * 256u * sizeof(float));
    uint16_t *P  = (uint16_t *)malloc((size_t)4u * QSA_PW * sizeof(uint16_t));
    float *Q_raw = (float *)malloc((size_t)4u * NQ * 256u * sizeof(float));
    for (size_t i = 0; i < (size_t)T * NKV * 256u; ++i) {
        K_raw[i] = randn() * ((i % 32u == 7u) ? 18.0f : 1.0f);
        V_raw[i] = randn() * ((i < 16u * NKV * 256u) ? 80.0f : 1.0f);
    }
    for (size_t i = 0; i < (size_t)4u * NQ * 256u; ++i) Q_raw[i] = randn() * 1.5f;
    for (size_t i = 0; i < (size_t)4u * QSA_PW; ++i) P[i] = f32_to_bf16(randn() * 1.2f);

    uint16_t *Q_bf  = (uint16_t *)malloc((size_t)4u * NQ * 256u * sizeof(uint16_t));
    uint16_t *O_ser = (uint16_t *)malloc((size_t)4u * NQ * 256u * sizeof(uint16_t));
    uint16_t *O_spl = (uint16_t *)malloc((size_t)4u * NQ * 256u * sizeof(uint16_t));

    for (size_t vi = 0; vi < sizeof(variants) / sizeof(variants[0]); ++vi) {
        uint32_t cfg = variants[vi].cfg;
        uint32_t n_tok = variants[vi].n_tok;
        uint32_t chunk = variants[vi].chunk;
        uint32_t pos0 = T - n_tok;
        int k_bf16 = (cfg & KV8_FLAG_K_BF16_T) != 0u;
        int k_rot  = !k_bf16 && ((cfg & KV8_FLAG_K_ROT_T) != 0u);
        int k_g8   = !k_bf16 && ((cfg & KV8_FLAG_K_G8_T) != 0u);
        uint32_t sink_n   = (cfg >> 8u) & 0xffu;
        uint32_t ring_pow = (cfg >> 24u) & 0xfu;
        uint32_t ring_w   = ring_pow ? (1u << ring_pow) : 0u;
        uint32_t ring_msk = ring_w ? (ring_w - 1u) : 0u;
        uint32_t fp_slots = sink_n + ring_w;
        uint32_t k_stride = k_bf16 ? KV8_FP_STRIDE_U32 : (k_g8 ? KV8_G8_STRIDE_U32 : KV8_STRIDE_U32);
        uint32_t fp_prefix = fp_slots * NKV * KV8_FP_STRIDE_U32;
        uint32_t k_base0 = k_bf16 ? 0u : fp_prefix;
        uint32_t v_base0 = fp_prefix;

        uint32_t *KC = (uint32_t *)calloc((size_t)k_base0 + (size_t)T * NKV * k_stride, sizeof(uint32_t));
        uint32_t *VC = (uint32_t *)calloc((size_t)v_base0 + (size_t)T * NKV * KV8_STRIDE_U32, sizeof(uint32_t));

        for (uint32_t tok = 0u; tok < n_tok; ++tok) {
            for (uint32_t h = 0u; h < NQ; ++h) {
                float qtmp[256];
                const float *src = Q_raw + ((size_t)tok * NQ + h) * 256u;
                if (k_rot) cpu_fwht256_exact(src, qtmp);
                else memcpy(qtmp, src, sizeof(qtmp));
                for (uint32_t d = 0u; d < 256u; ++d) Q_bf[((size_t)tok * NQ + h) * 256u + d] = f32_to_bf16(qtmp[d]);
            }
        }
        for (uint32_t pos = 0u; pos < T; ++pos) {
            for (uint32_t kvh = 0u; kvh < NKV; ++kvh) {
                float ktmp[256];
                const float *ksrc = K_raw + ((size_t)pos * NKV + kvh) * 256u;
                const float *vsrc = V_raw + ((size_t)pos * NKV + kvh) * 256u;
                if (k_rot) cpu_fwht256_exact(ksrc, ktmp);
                else memcpy(ktmp, ksrc, sizeof(ktmp));

                int w_fp = (fp_slots > 0u) && ((pos < sink_n) || (ring_w > 0u));
                uint32_t fp_slot = (pos < sink_n) ? pos : (sink_n + (pos & ring_msk));
                if (k_bf16) {
                    cpu_pack_bf16_u32(ktmp, KC + ((size_t)pos * NKV + kvh) * KV8_FP_STRIDE_U32);
                } else {
                    if (w_fp) cpu_pack_bf16_u32(ktmp, KC + ((size_t)fp_slot * NKV + kvh) * KV8_FP_STRIDE_U32);
                    if (k_g8) cpu_kv8_quant_head_g8(ktmp, KC + k_base0 + ((size_t)pos * NKV + kvh) * KV8_G8_STRIDE_U32);
                    else cpu_kv8_quant_head(ktmp, KC + k_base0 + ((size_t)pos * NKV + kvh) * KV8_STRIDE_U32);
                }
                if (w_fp) cpu_pack_bf16_u32(vsrc, VC + ((size_t)fp_slot * NKV + kvh) * KV8_FP_STRIDE_U32);
                cpu_kv8_quant_head(vsrc, VC + v_base0 + ((size_t)pos * NKV + kvh) * KV8_STRIDE_U32);
            }
        }
        cpu_qsa_attn_kv8_cfg_serial(Q_bf, P, KC, VC, O_ser, NQ, NKV, QSA_PW, pos0, n_tok, scale, cfg);
        cpu_qsa_attn_kv8_cfg_split(Q_bf, P, KC, VC, O_spl, NQ, NKV, QSA_PW, pos0, n_tok, chunk, scale, cfg, 0);
        size_t diffs = 0u;
        for (size_t i = 0; i < (size_t)n_tok * NQ * 256u; ++i) if (O_ser[i] != O_spl[i]) diffs++;
        if (diffs > 0u) {
            fprintf(stderr, "  FAIL CPU variant %s: serial vs split diffs=%zu\n", variants[vi].name, diffs);
            fail++;
        }
        free(KC); free(VC);
    }

    free(K_raw); free(V_raw); free(P); free(Q_raw); free(Q_bf); free(O_ser); free(O_spl);
    rng_st = saved_rng;
    if (fail == 0) {
        printf("  PASS CPU Round 4 variants (9 cases: KV8=v, K_ROT, K_G8, SINK+REC, combos): 0 bit diffs (serial == split)\n");
    }
    return fail;
}

typedef struct {
    double rel_l2;
    double cos_sim;
    double max_abs;
    double attn_kl;
} AttnMetrics;

/* Evaluate single-token decode attention error of KV8 vs BF16 KV over T tokens (NQ=16, NKV=2, HD=256). */
static AttnMetrics eval_kv8_vs_bf16_ctx(uint32_t T, int mode) {
    const uint32_t NQ = 16u, NKV = 2u, HD = 256u, G = NQ / NKV;
    const double scale = 1.0 / sqrt((double)HD);

    float *Q = (float *)malloc((size_t)NQ * HD * sizeof(float));
    uint16_t *K_bf = (uint16_t *)malloc((size_t)T * NKV * HD * sizeof(uint16_t));
    uint16_t *V_bf = (uint16_t *)malloc((size_t)T * NKV * HD * sizeof(uint16_t));
    uint32_t *K_q8 = (uint32_t *)malloc((size_t)T * NKV * KV8_STRIDE_U32 * sizeof(uint32_t));
    uint32_t *V_q8 = (uint32_t *)malloc((size_t)T * NKV * KV8_STRIDE_U32 * sizeof(uint32_t));

    float k_ch[256], v_ch[256];
    for (uint32_t d = 0; d < 256u; ++d) { k_ch[d] = 1.0f; v_ch[d] = 0.8f; }
    if (mode == 1) { /* real-shaped Qwen4 QSA */
        for (uint32_t d = 0; d < 64u; ++d) k_ch[d] = 2.2f;
        const uint32_t ko[8] = { 3, 17, 35, 61, 72, 131, 199, 240 };
        const float kv[8] = { 9.0f, 11.5f, 7.5f, 14.0f, 8.0f, 10.5f, 6.5f, 12.0f };
        for (int i = 0; i < 8; ++i) k_ch[ko[i]] = kv[i];
        const uint32_t vo[6] = { 5, 44, 88, 129, 177, 250 };
        const float vv[6] = { 12.0f, 18.0f, 9.5f, 15.0f, 11.0f, 22.0f };
        for (int i = 0; i < 6; ++i) v_ch[vo[i]] = vv[i];
    } else if (mode == 2) { /* extreme sink/outlier (|V| > 600) */
        k_ch[7] = 30.0f; k_ch[91] = 30.0f; k_ch[211] = 30.0f;
        v_ch[12] = 180.0f; v_ch[140] = 180.0f;
    }

    for (uint32_t h = 0; h < NQ; ++h) {
        for (uint32_t d = 0; d < HD; ++d) {
            float qv = randn() * (mode == 1 ? k_ch[d] * 0.6f : 1.0f);
            Q[h * HD + d] = cut_bf16(qv);
        }
    }
    uint32_t needle = T / 2u;
    for (uint32_t p = 0; p < T; ++p) {
        float sink_k = (mode >= 1 && p < 4u) ? (mode == 2 ? 4.0f : 2.5f) : 1.0f;
        float sink_v = (mode >= 1 && p < 4u) ? (mode == 2 ? 4.0f : 5.0f) : 1.0f;
        float spike_v = (mode == 1 && randu() < 0.01f) ? 6.0f : 1.0f;
        for (uint32_t kvh = 0; kvh < NKV; ++kvh) {
            float kf[256], vf[256];
            for (uint32_t d = 0; d < HD; ++d) {
                float kv = (mode == 1 && p == needle)
                    ? (Q[(kvh * G) * HD + d] * 1.4f + randn() * 0.2f)
                    : (randn() * k_ch[d] * sink_k);
                float vv = randn() * v_ch[d] * sink_v * spike_v * ((mode == 1 && p == needle) ? 3.0f : 1.0f);
                uint16_t kb = f32_to_bf16(kv);
                uint16_t vb = f32_to_bf16(vv);
                K_bf[((size_t)p * NKV + kvh) * HD + d] = kb;
                V_bf[((size_t)p * NKV + kvh) * HD + d] = vb;
                kf[d] = bf16_to_f32(kb);
                vf[d] = bf16_to_f32(vb);
            }
            cpu_kv8_quant_head(kf, K_q8 + ((size_t)p * NKV + kvh) * KV8_STRIDE_U32);
            cpu_kv8_quant_head(vf, V_q8 + ((size_t)p * NKV + kvh) * KV8_STRIDE_U32);
        }
    }

    double *s_ref = (double *)malloc((size_t)T * sizeof(double));
    double *s_q8  = (double *)malloc((size_t)T * sizeof(double));
    double err2 = 0.0, ref2 = 0.0, dot_or = 0.0, q8_2 = 0.0, max_abs = 0.0, kl_sum = 0.0;

    for (uint32_t h = 0; h < NQ; ++h) {
        uint32_t kvh = h / G;
        const float *qh = Q + h * HD;
        double m_ref = -1e300, m_q8 = -1e300;
        for (uint32_t p = 0; p < T; ++p) {
            const uint16_t *kb = K_bf + ((size_t)p * NKV + kvh) * HD;
            const uint32_t *kq = K_q8 + ((size_t)p * NKV + kvh) * KV8_STRIDE_U32;
            float kd[256];
            cpu_kv8_dequant_head(kq, kd);
            double sr = 0.0, sq = 0.0;
            for (uint32_t d = 0; d < HD; ++d) {
                sr += (double)qh[d] * (double)bf16_to_f32(kb[d]);
                sq += (double)qh[d] * (double)kd[d];
            }
            sr *= scale; sq *= scale;
            s_ref[p] = sr; s_q8[p] = sq;
            if (sr > m_ref) m_ref = sr;
            if (sq > m_q8) m_q8 = sq;
        }
        double l_ref = 0.0, l_q8 = 0.0;
        for (uint32_t p = 0; p < T; ++p) {
            s_ref[p] = exp(s_ref[p] - m_ref); l_ref += s_ref[p];
            s_q8[p]  = exp(s_q8[p] - m_q8);   l_q8  += s_q8[p];
        }
        double o_ref[256], o_q8[256];
        memset(o_ref, 0, sizeof(o_ref));
        memset(o_q8, 0, sizeof(o_q8));
        double kl_h = 0.0;
        for (uint32_t p = 0; p < T; ++p) {
            double pr = s_ref[p] / l_ref;
            double pq = s_q8[p] / l_q8;
            if (pr > 1e-30) kl_h += pr * log(pr / (pq > 1e-30 ? pq : 1e-30));
            const uint16_t *vb = V_bf + ((size_t)p * NKV + kvh) * HD;
            const uint32_t *vq = V_q8 + ((size_t)p * NKV + kvh) * KV8_STRIDE_U32;
            float vd[256];
            cpu_kv8_dequant_head(vq, vd);
            for (uint32_t d = 0; d < HD; ++d) {
                o_ref[d] += pr * (double)bf16_to_f32(vb[d]);
                o_q8[d]  += pq * (double)vd[d];
            }
        }
        kl_sum += kl_h;
        for (uint32_t d = 0; d < HD; ++d) {
            double diff = o_q8[d] - o_ref[d];
            err2 += diff * diff;
            ref2 += o_ref[d] * o_ref[d];
            q8_2 += o_q8[d] * o_q8[d];
            dot_or += o_ref[d] * o_q8[d];
            if (fabs(diff) > max_abs) max_abs = fabs(diff);
        }
    }

    free(s_ref); free(s_q8);
    free(Q); free(K_bf); free(V_bf); free(K_q8); free(V_q8);

    AttnMetrics m;
    m.rel_l2 = sqrt(err2 / (ref2 + 1e-24));
    m.cos_sim = dot_or / (sqrt(ref2 * q8_2) + 1e-24);
    m.max_abs = max_abs;
    m.attn_kl = kl_sum / (double)NQ;
    return m;
}

static int test_cpu_accuracy_4k_32k(void) {
    printf("[2/4] Attention error vs BF16 KV at 4K and 32K (random, real-shaped, extreme-sink)...\n");
    int fail = 0;
    const uint32_t ctxs[2] = { 4096u, 32768u };
    const char *mnames[3] = { "gaussian", "qwen_real", "sink_extreme" };
    const double rel_lim[3] = { 0.015, 0.025, 0.10 };
    const double cos_lim[3] = { 0.9999, 0.9997, 0.995 };
    const double kl_lim[3]  = { 0.0002, 0.002, 0.01 };
    for (int ci = 0; ci < 2; ++ci) {
        for (int m = 0; m < 3; ++m) {
            AttnMetrics r = eval_kv8_vs_bf16_ctx(ctxs[ci], m);
            printf("  T=%5u %-12s: relL2=%.6f cos=%.8f maxAbs=%.5f attnKL=%.7f\n",
                   ctxs[ci], mnames[m], r.rel_l2, r.cos_sim, r.max_abs, r.attn_kl);
            if (!(r.rel_l2 < rel_lim[m] && r.cos_sim > cos_lim[m] && r.attn_kl < kl_lim[m])) {
                fprintf(stderr, "  FAIL T=%u %s exceeded accuracy gate!\n", ctxs[ci], mnames[m]);
                fail++;
            }
        }
    }
    return fail;
}

#ifndef KV8_TEST_CPU_ONLY
/* ---------- Part B: Live Vulkan GPU Tests ---------- */

static uint32_t *load_spv(const char *dir, const char *name, size_t *out_len) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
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

typedef struct { uint32_t nq, nkv, hd, rd, pos; float eps, log2base; } PcQsaPrep;
typedef struct { uint32_t nq, nkv, hd, rd, pos0, n_tok, qsa_pw; float eps, log2base; uint32_t tok_off; } PcQsaPrepMb;
typedef struct { uint32_t nq, nkv, hd, ntok; float scale; } PcQsaAttn;
typedef struct { uint32_t nq, nkv, hd, pos0, n_tok, qsa_pw; float scale; uint32_t tok_off; } PcQsaAttnMb;
typedef struct { uint32_t nkv, kvh, ntok_all; float k_scale; } PcQsaPackKvF16;
typedef struct { uint32_t nq, nkv, hd, pos0, n_tok, tok_off, chunk_pos, score_stride; float scale; } PcQsaSplitQk;
typedef struct { uint32_t nq, nkv, hd, pos0, n_tok, qsa_pw, tok_off, score_stride; } PcQsaSplitV;
typedef struct {
    uint32_t layer, slot, topk, pick_stride, D, MI, S, LR, CH, VH, NQ, NKV, NE;
    uint32_t gdn_proj_gx, qsa_qkv_gx, rot_in, rot_mid, sc_gu_gx, sc_dn_gx, lora_rank;
    uint32_t body_flags, lm_spec_gx, attn_rot_gx, qsa_split_gy;
} PcChainPlanM2;

static size_t cmp_u16(const char *tag, const uint16_t *a, const uint16_t *b, size_t n) {
    size_t diffs = 0, first = 0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) { if (diffs == 0) first = i; diffs++; }
    }
    if (diffs > 0) {
        fprintf(stderr, "  FAIL %-38s diffs=%zu/%zu first=%zu (a=0x%04x/%.6g b=0x%04x/%.6g)\n",
                tag, diffs, n, first, a[first], bf16_to_f32(a[first]), b[first], bf16_to_f32(b[first]));
    }
    return diffs;
}

static size_t cmp_u32(const char *tag, const uint32_t *a, const uint32_t *b, size_t n) {
    size_t diffs = 0, first = 0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) { if (diffs == 0) first = i; diffs++; }
    }
    if (diffs > 0) {
        fprintf(stderr, "  FAIL %-38s diffs=%zu/%zu first=%zu (a=0x%08x b=0x%08x)\n",
                tag, diffs, n, first, a[first], b[first]);
    }
    return diffs;
}

/* Compare two KV8 head arrays: exact on scales + V (or NoPE dims 64..255), <=max_i8_tol on RoPE dims 0..63. */
static size_t cmp_kv8_cpu(const char *tag, const uint32_t *gpu, const uint32_t *cpu, uint32_t n_heads, int is_k) {
    size_t bad = 0;
    size_t rope_1lsb = 0;
    uint32_t first_h = 0, first_w = 0, first_g = 0, first_c = 0;
    for (uint32_t h = 0; h < n_heads; ++h) {
        const uint32_t *g = gpu + (size_t)h * KV8_STRIDE_U32;
        const uint32_t *c = cpu + (size_t)h * KV8_STRIDE_U32;
        /* Scales: words 64..67 */
        for (uint32_t p = 0; p < 4u; ++p) {
            if (!is_k || p >= 1u) {
                if (g[64u + p] != c[64u + p]) {
                    if (bad == 0) { first_h = h; first_w = 64u + p; first_g = g[64u + p]; first_c = c[64u + p]; }
                    bad++;
                }
            } else {
                uint16_t gh0 = (uint16_t)(g[64u] & 0xffffu), ch0 = (uint16_t)(c[64u] & 0xffffu);
                uint16_t gh1 = (uint16_t)(g[64u] >> 16u), ch1 = (uint16_t)(c[64u] >> 16u);
                if (abs((int)gh0 - (int)ch0) > 1 || abs((int)gh1 - (int)ch1) > 1) {
                    if (bad == 0) { first_h = h; first_w = 64u; first_g = g[64u]; first_c = c[64u]; }
                    bad++;
                }
            }
        }
        /* Data words 0..63 */
        for (uint32_t w = 0; w < 64u; ++w) {
            if (!is_k || w >= 16u) {
                if (g[w] != c[w]) {
                    if (bad == 0) { first_h = h; first_w = w; first_g = g[w]; first_c = c[w]; }
                    bad++;
                }
            } else if (g[w] != c[w]) {
                for (uint32_t k = 0; k < 4u; ++k) {
                    int8_t gv = (int8_t)((g[w] >> (k * 8u)) & 0xffu);
                    int8_t cv = (int8_t)((c[w] >> (k * 8u)) & 0xffu);
                    int d = abs((int)gv - (int)cv);
                    if (d > 1) {
                        if (bad == 0) { first_h = h; first_w = w; first_g = g[w]; first_c = c[w]; }
                        bad++;
                    } else if (d == 1) {
                        rope_1lsb++;
                    }
                }
            }
        }
    }
    if (bad > 0) {
        fprintf(stderr, "  FAIL %-38s bad=%zu rope_1lsb=%zu first=(h=%u w=%u gpu=0x%08x cpu=0x%08x)\n",
                tag, bad, rope_1lsb, first_h, first_w, first_g, first_c);
    }
    return bad;
}

static int run_vulkan_tests(void) {
    const char *spv_dir = "engine/vulkan_m1/shaders/spv";
    TfVkSpv pipes[VK_PIPE_COUNT];
    memset(pipes, 0, sizeof(pipes));

    size_t l_prep_k8, l_prepmb_k8, l_attn_k8, l_attnmb_k8, l_chk_k8, l_chk64_k8, l_pkv_k8;
    size_t l_sqk_k8, l_sv_k8, l_sqk_bf, l_sv_bf, l_cp_m2;
    size_t l_prepmb_bf, l_attnmb_bf;
    uint32_t *w_prep_k8   = load_spv(spv_dir, "qsa_prep_kv8.spv", &l_prep_k8);
    uint32_t *w_prepmb_k8 = load_spv(spv_dir, "qsa_prep_mb_kv8.spv", &l_prepmb_k8);
    uint32_t *w_attn_k8   = load_spv(spv_dir, "qsa_attn_kv8.spv", &l_attn_k8);
    uint32_t *w_attnmb_k8 = load_spv(spv_dir, "qsa_attn_mb_kv8.spv", &l_attnmb_k8);
    uint32_t *w_chk_k8    = load_spv(spv_dir, "qsa_attn_chunk_mb_kv8.spv", &l_chk_k8);
    uint32_t *w_chk64_k8  = load_spv(spv_dir, "qsa_attn_chunk_mb_sg64_kv8.spv", &l_chk64_k8);
    uint32_t *w_pkv_k8    = load_spv(spv_dir, "qsa_pack_kv_f16_kv8.spv", &l_pkv_k8);
    uint32_t *w_sqk_k8    = load_spv(spv_dir, "qsa_attn_split_qk_kv8.spv", &l_sqk_k8);
    uint32_t *w_sv_k8     = load_spv(spv_dir, "qsa_attn_split_v_kv8.spv", &l_sv_k8);
    uint32_t *w_sqk_bf    = load_spv(spv_dir, "qsa_attn_split_qk.spv", &l_sqk_bf);
    uint32_t *w_sv_bf     = load_spv(spv_dir, "qsa_attn_split_v.spv", &l_sv_bf);
    uint32_t *w_cp_m2     = load_spv(spv_dir, "ts_chain_plan_m2.spv", &l_cp_m2);
    uint32_t *w_prepmb_bf = load_spv(spv_dir, "qsa_prep_mb.spv", &l_prepmb_bf);
    uint32_t *w_attnmb_bf = load_spv(spv_dir, "qsa_attn_mb.spv", &l_attnmb_bf);

    pipes[VK_PIPE_QSA_PREP_MB]                = (TfVkSpv){ w_prepmb_bf, l_prepmb_bf, 6, 40 };
    pipes[VK_PIPE_QSA_ATTN_MB]                = (TfVkSpv){ w_attnmb_bf, l_attnmb_bf, 5, 32 };
    pipes[VK_PIPE_TS_CHAIN_PLAN_M2]           = (TfVkSpv){ w_cp_m2,     l_cp_m2,     4, sizeof(PcChainPlanM2) };
    pipes[VK_PIPE_QSA_PREP_KV8]               = (TfVkSpv){ w_prep_k8,   l_prep_k8,   6, 28 };
    pipes[VK_PIPE_QSA_PREP_MB_KV8]            = (TfVkSpv){ w_prepmb_k8, l_prepmb_k8, 6, 40 };
    pipes[VK_PIPE_QSA_ATTN_KV8]               = (TfVkSpv){ w_attn_k8,   l_attn_k8,   5, 20 };
    pipes[VK_PIPE_QSA_ATTN_MB_KV8]            = (TfVkSpv){ w_attnmb_k8, l_attnmb_k8, 5, 32 };
    pipes[VK_PIPE_QSA_ATTN_CHUNK_MB_KV8]      = (TfVkSpv){ w_chk_k8,    l_chk_k8,    5, 32 };
    pipes[VK_PIPE_QSA_ATTN_CHUNK_MB_SG64_KV8] = (TfVkSpv){ w_chk64_k8,  l_chk64_k8,  5, 32 };
    pipes[VK_PIPE_QSA_PACK_KV_F16_KV8]        = (TfVkSpv){ w_pkv_k8,    l_pkv_k8,    4, 16 };
    pipes[VK_PIPE_QSA_ATTN_SPLIT_QK_KV8]      = (TfVkSpv){ w_sqk_k8,    l_sqk_k8,    3, sizeof(PcQsaSplitQk) };
    pipes[VK_PIPE_QSA_ATTN_SPLIT_V_KV8]       = (TfVkSpv){ w_sv_k8,     l_sv_k8,     4, sizeof(PcQsaSplitV) };
    pipes[VK_PIPE_QSA_ATTN_SPLIT_QK]          = (TfVkSpv){ w_sqk_bf,    l_sqk_bf,    3, sizeof(PcQsaSplitQk) };
    pipes[VK_PIPE_QSA_ATTN_SPLIT_V]           = (TfVkSpv){ w_sv_bf,     l_sv_bf,     4, sizeof(PcQsaSplitV) };

    void *vk = tf_vk_l0_open_ephemeral(pipes, VK_PIPE_COUNT);
    if (!vk) { fprintf(stderr, "tf_vk_l0_open_ephemeral failed\n"); return 1; }

    int fail = 0;
    if (tf_vk_l0_compile_pipe(vk, VK_PIPE_QSA_PREP_KV8) != 0 ||
        tf_vk_l0_compile_pipe(vk, VK_PIPE_QSA_PREP_MB_KV8) != 0 ||
        tf_vk_l0_compile_pipe(vk, VK_PIPE_QSA_ATTN_KV8) != 0 ||
        tf_vk_l0_compile_pipe(vk, VK_PIPE_QSA_ATTN_MB_KV8) != 0 ||
        tf_vk_l0_compile_pipe(vk, VK_PIPE_QSA_ATTN_CHUNK_MB_KV8) != 0 ||
        tf_vk_l0_compile_pipe(vk, VK_PIPE_QSA_ATTN_SPLIT_QK_KV8) != 0 ||
        tf_vk_l0_compile_pipe(vk, VK_PIPE_QSA_ATTN_SPLIT_V_KV8) != 0) {
        fprintf(stderr, "failed to compile core KV8 + Split-KV8 pipelines\n");
        tf_vk_l0_close(vk);
        return 1;
    }
    int has_sg64 = tf_vk_l0_has_sg64(vk) && (tf_vk_l0_compile_pipe(vk, VK_PIPE_QSA_ATTN_CHUNK_MB_SG64_KV8) == 0);
    int has_f16_pack = (tf_vk_l0_compile_pipe(vk, VK_PIPE_QSA_PACK_KV_F16_KV8) == 0);

    const uint32_t NQ = 16u, NKV = 2u, HD = 256u, RD = 64u, QSA_PW = 9216u;
    const uint32_t MAX_CTX = 4096u;
    const uint32_t MAX_TOK = 24u;
    const float eps = 1e-6f;
    const float log2base = log2f(1e7f);
    const float scale = 1.0f / sqrtf((float)HD);

    void *mp_p, *mp_qw, *mp_kw, *mp_q1, *mp_q2;
    void *mp_kc1, *mp_vc1, *mp_kc2, *mp_vc2;
    void *mp_kc_bf, *mp_vc_bf;
    void *mp_o1, *mp_o2, *mp_o3, *mp_o_bf;

    int32_t b_p     = tf_vk_l0_alloc(vk, (size_t)MAX_TOK * QSA_PW * 2u, &mp_p);
    int32_t b_qw    = tf_vk_l0_alloc(vk, (size_t)HD * 4u, &mp_qw);
    int32_t b_kw    = tf_vk_l0_alloc(vk, (size_t)HD * 4u, &mp_kw);
    int32_t b_q1    = tf_vk_l0_alloc(vk, (size_t)MAX_TOK * NQ * HD * 2u, &mp_q1);
    int32_t b_q2    = tf_vk_l0_alloc(vk, (size_t)MAX_TOK * NQ * HD * 2u, &mp_q2);
    int32_t b_kc1   = tf_vk_l0_alloc(vk, (size_t)MAX_CTX * NKV * KV8_HEAD_BYTES, &mp_kc1);
    int32_t b_vc1   = tf_vk_l0_alloc(vk, (size_t)MAX_CTX * NKV * KV8_HEAD_BYTES, &mp_vc1);
    int32_t b_kc2   = tf_vk_l0_alloc(vk, (size_t)MAX_CTX * NKV * KV8_HEAD_BYTES, &mp_kc2);
    int32_t b_vc2   = tf_vk_l0_alloc(vk, (size_t)MAX_CTX * NKV * KV8_HEAD_BYTES, &mp_vc2);
    int32_t b_kc_bf = tf_vk_l0_alloc(vk, (size_t)MAX_CTX * NKV * HD * 2u, &mp_kc_bf);
    int32_t b_vc_bf = tf_vk_l0_alloc(vk, (size_t)MAX_CTX * NKV * HD * 2u, &mp_vc_bf);
    int32_t b_o1    = tf_vk_l0_alloc(vk, (size_t)MAX_TOK * NQ * HD * 2u, &mp_o1);
    int32_t b_o2    = tf_vk_l0_alloc(vk, (size_t)MAX_TOK * NQ * HD * 2u, &mp_o2);
    int32_t b_o3    = tf_vk_l0_alloc(vk, (size_t)MAX_TOK * NQ * HD * 2u, &mp_o3);
    int32_t b_o_bf  = tf_vk_l0_alloc(vk, (size_t)MAX_TOK * NQ * HD * 2u, &mp_o_bf);
    if (b_p < 0 || b_qw < 0 || b_kw < 0 || b_q1 < 0 || b_q2 < 0 ||
        b_kc1 < 0 || b_vc1 < 0 || b_kc2 < 0 || b_vc2 < 0 ||
        b_kc_bf < 0 || b_vc_bf < 0 || b_o1 < 0 || b_o2 < 0 || b_o3 < 0 || b_o_bf < 0) {
        fprintf(stderr, "tf_vk_l0_alloc failed in qsa_kv8_test\n");
        tf_vk_l0_close(vk);
        return 1;
    }

    uint16_t *P   = (uint16_t *)mp_p;
    float    *QW  = (float *)mp_qw;
    float    *KW  = (float *)mp_kw;
    uint16_t *Q1  = (uint16_t *)mp_q1;
    uint16_t *Q2  = (uint16_t *)mp_q2;
    uint32_t *KC1 = (uint32_t *)mp_kc1;
    uint32_t *VC1 = (uint32_t *)mp_vc1;
    uint32_t *KC2 = (uint32_t *)mp_kc2;
    uint32_t *VC2 = (uint32_t *)mp_vc2;
    uint16_t *KC_BF = (uint16_t *)mp_kc_bf;
    uint16_t *VC_BF = (uint16_t *)mp_vc_bf;
    uint16_t *O1  = (uint16_t *)mp_o1;
    uint16_t *O2  = (uint16_t *)mp_o2;
    uint16_t *O3  = (uint16_t *)mp_o3;
    uint16_t *O_BF = (uint16_t *)mp_o_bf;

    for (uint32_t d = 0; d < HD; ++d) {
        QW[d] = randf(0.5f, 2.5f);
        KW[d] = randf(0.5f, 3.0f);
    }
    for (size_t i = 0; i < (size_t)MAX_TOK * QSA_PW; ++i) {
        P[i] = f32_to_bf16(randn() * 1.5f);
    }
    /* Inject quiet block, large outlier, and exact half-integer tie block (v = +-s/2 -> +-63.5,
     * including exact s=3.1875 / v=-1.59375 where OpFDiv rcp differed from IEEE-754 127/s) into V */
    for (uint32_t d = 0; d < 32u; ++d) {
        P[2u * QSA_PW + NQ * 2u * HD + NKV * HD + d] = f32_to_bf16(0.002f * randn());
        P[2u * QSA_PW + NQ * 2u * HD + NKV * HD + 64u + d] = f32_to_bf16(600.0f * randn());
    }
    {
        /* Token 4 (tok=1 inside tok_off=3..8), kvh=1, block 6 (dims 192..223): exact half-integer tie stress */
        uint16_t *v_tie = P + 4u * QSA_PW + NQ * 2u * HD + (NKV + 1u) * HD + 192u;
        const float tie_vals[16] = {
            3.1875f, -3.1875f, -1.59375f, 1.59375f, -0.796875f, 0.796875f, -2.390625f, 2.390625f,
            0.0f, -0.0f, 0.0001f, -0.0001f, 3.171875f, -3.171875f, 1.5859375f, -1.5859375f
        };
        for (uint32_t d = 0; d < 32u; ++d) v_tie[d] = f32_to_bf16(tie_vals[d & 15u]);

        /* Token 5 (tok=2 inside tok_off=3..8), kvh=0: quiet (0.002), large (600), zero, and <2^-14 blocks on live GPU */
        uint16_t *v_edge = P + 5u * QSA_PW + NQ * 2u * HD + NKV * HD;
        for (uint32_t d = 0; d < 32u; ++d) {
            v_edge[0u   + d] = f32_to_bf16(0.002f * sinf((float)d + 0.5f));
            v_edge[64u  + d] = f32_to_bf16(600.0f * cosf((float)d * 0.3f));
            v_edge[128u + d] = 0u;
            v_edge[224u + d] = f32_to_bf16(3.0e-5f * (((d & 1u) != 0u) ? 1.0f : -1.0f));
        }
    }

    /* ---- [3/4] GPU qsa_prep_kv8 vs qsa_prep_mb_kv8 vs CPU (including nq=0 MTP absorb!) ---- */
    printf("[3/4] Vulkan GPU bit-exactness: prep_kv8, attn_kv8, attn_mb_kv8, attn_chunk_mb_kv8, pack_kv_f16_kv8...\n");
    {
        int32_t s_prep_mb = tf_vk_l0_make_set(vk, VK_PIPE_QSA_PREP_MB_KV8, (int32_t[]){ b_p, b_qw, b_kw, b_q2, b_kc2, b_vc2 }, 6);
        const uint32_t pos0 = 137u, n_tok = 6u, tok_off = 3u;
        memset(KC1, 0xaa, (size_t)MAX_CTX * NKV * KV8_HEAD_BYTES);
        memset(VC1, 0xaa, (size_t)MAX_CTX * NKV * KV8_HEAD_BYTES);
        memset(KC2, 0xaa, (size_t)MAX_CTX * NKV * KV8_HEAD_BYTES);
        memset(VC2, 0xaa, (size_t)MAX_CTX * NKV * KV8_HEAD_BYTES);

        /* Run single-token qsa_prep_kv8 for each token via ranged sets */
        for (uint32_t t = 0; t < n_tok; ++t) {
            uint32_t gt = tok_off + t;
            uint64_t offs[6] = { (uint64_t)gt * QSA_PW * 2u, 0, 0, (uint64_t)gt * NQ * HD * 2u, 0, 0 };
            uint64_t rngs[6] = { (uint64_t)QSA_PW * 2u, 0, 0, (uint64_t)NQ * HD * 2u, 0, 0 };
            int32_t s_p1 = tf_vk_l0_make_set_ranged(vk, VK_PIPE_QSA_PREP_KV8,
                (int32_t[]){ b_p, b_qw, b_kw, b_q1, b_kc1, b_vc1 }, offs, rngs, 6);
            PcQsaPrep pc = { NQ, NKV, HD, RD, pos0 + t, eps, log2base };
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, VK_PIPE_QSA_PREP_KV8, s_p1, &pc, sizeof(pc), NQ + NKV, 1, 1);
            tf_vk_l0_submit_wait(vk);
        }
        /* Run batched qsa_prep_mb_kv8 once for all 6 tokens */
        PcQsaPrepMb pcmb = { NQ, NKV, HD, RD, pos0, n_tok, QSA_PW, eps, log2base, tok_off };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, VK_PIPE_QSA_PREP_MB_KV8, s_prep_mb, &pcmb, sizeof(pcmb), NQ + NKV, n_tok, 1);
        tf_vk_l0_submit_wait(vk);

        fail += (cmp_u16("prep_kv8 vs prep_mb_kv8 Q", Q1 + tok_off * NQ * HD, Q2 + tok_off * NQ * HD, n_tok * NQ * HD) > 0);
        fail += (cmp_u32("prep_kv8 vs prep_mb_kv8 KC", KC1 + pos0 * NKV * KV8_STRIDE_U32, KC2 + pos0 * NKV * KV8_STRIDE_U32, n_tok * NKV * KV8_STRIDE_U32) > 0);
        fail += (cmp_u32("prep_kv8 vs prep_mb_kv8 VC", VC1 + pos0 * NKV * KV8_STRIDE_U32, VC2 + pos0 * NKV * KV8_STRIDE_U32, n_tok * NKV * KV8_STRIDE_U32) > 0);

        /* Compare against CPU reference */
        uint16_t *Q_cpu = (uint16_t *)calloc((size_t)MAX_TOK * NQ * HD, 2u);
        uint32_t *KC_cpu = (uint32_t *)calloc((size_t)MAX_CTX * NKV * KV8_STRIDE_U32, 4u);
        uint32_t *VC_cpu = (uint32_t *)calloc((size_t)MAX_CTX * NKV * KV8_STRIDE_U32, 4u);
        cpu_qsa_prep_kv8(P, QW, KW, Q_cpu, KC_cpu, VC_cpu, NQ, NKV, HD, RD, pos0, n_tok, QSA_PW, eps, log2base, tok_off);
        fail += (cmp_kv8_cpu("prep_mb_kv8 vs CPU KC", KC2 + pos0 * NKV * KV8_STRIDE_U32, KC_cpu + pos0 * NKV * KV8_STRIDE_U32, n_tok * NKV, 1) > 0);
        fail += (cmp_kv8_cpu("prep_mb_kv8 vs CPU VC (0-diff)", VC2 + pos0 * NKV * KV8_STRIDE_U32, VC_cpu + pos0 * NKV * KV8_STRIDE_U32, n_tok * NKV, 0) > 0);

        /* Run-to-run determinism check for prep_mb_kv8 (dispatch twice into cleared buffers -> 0 bit diffs) */
        memcpy(KC1 + pos0 * NKV * KV8_STRIDE_U32, KC2 + pos0 * NKV * KV8_STRIDE_U32, n_tok * NKV * KV8_HEAD_BYTES);
        memcpy(VC1 + pos0 * NKV * KV8_STRIDE_U32, VC2 + pos0 * NKV * KV8_STRIDE_U32, n_tok * NKV * KV8_HEAD_BYTES);
        memset(KC2 + pos0 * NKV * KV8_STRIDE_U32, 0x55, n_tok * NKV * KV8_HEAD_BYTES);
        memset(VC2 + pos0 * NKV * KV8_STRIDE_U32, 0x55, n_tok * NKV * KV8_HEAD_BYTES);
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, VK_PIPE_QSA_PREP_MB_KV8, s_prep_mb, &pcmb, sizeof(pcmb), NQ + NKV, n_tok, 1);
        tf_vk_l0_submit_wait(vk);
        fail += (cmp_u32("prep_mb_kv8 run1 vs run2 KC", KC1 + pos0 * NKV * KV8_STRIDE_U32, KC2 + pos0 * NKV * KV8_STRIDE_U32, n_tok * NKV * KV8_STRIDE_U32) > 0);
        fail += (cmp_u32("prep_mb_kv8 run1 vs run2 VC", VC1 + pos0 * NKV * KV8_STRIDE_U32, VC2 + pos0 * NKV * KV8_STRIDE_U32, n_tok * NKV * KV8_STRIDE_U32) > 0);

        /* Test nq == 0 KV-only MTP batched absorb mode! */
        uint32_t kv_rows = 2u * NKV * HD;
        PcQsaPrepMb pc_mtp = { 0u, NKV, HD, RD, 50u, 4u, kv_rows, eps, log2base, 0u };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, VK_PIPE_QSA_PREP_MB_KV8, s_prep_mb, &pc_mtp, sizeof(pc_mtp), NKV, 4u, 1u);
        tf_vk_l0_submit_wait(vk);
        cpu_qsa_prep_kv8(P, QW, KW, Q_cpu, KC_cpu, VC_cpu, 0u, NKV, HD, RD, 50u, 4u, kv_rows, eps, log2base, 0u);
        fail += (cmp_kv8_cpu("prep_mb_kv8 (nq=0 MTP) vs CPU KC", KC2 + 50u * NKV * KV8_STRIDE_U32, KC_cpu + 50u * NKV * KV8_STRIDE_U32, 4u * NKV, 1) > 0);
        fail += (cmp_kv8_cpu("prep_mb_kv8 (nq=0 MTP) vs CPU VC", VC2 + 50u * NKV * KV8_STRIDE_U32, VC_cpu + 50u * NKV * KV8_STRIDE_U32, 4u * NKV, 0) > 0);

        free(Q_cpu); free(KC_cpu); free(VC_cpu);
    }

    /* ---- Fill 4096-pos KV8 + BF16 cache with real-shaped data & test ALL attention kernels ---- */
    {
        for (uint32_t p = 0; p < MAX_CTX; ++p) {
            float sink = (p < 4u) ? 3.0f : 1.0f;
            for (uint32_t kvh = 0; kvh < NKV; ++kvh) {
                float kf[256], vf[256];
                for (uint32_t d = 0; d < HD; ++d) {
                    float ks = (d == 17u || d == 199u) ? 8.0f : 1.0f;
                    float vs = (d == 44u || d == 250u) ? 14.0f : 0.8f;
                    uint16_t kb = f32_to_bf16(randn() * ks * sink);
                    uint16_t vb = f32_to_bf16(randn() * vs * sink);
                    KC_BF[((size_t)p * NKV + kvh) * HD + d] = kb;
                    VC_BF[((size_t)p * NKV + kvh) * HD + d] = vb;
                    kf[d] = bf16_to_f32(kb);
                    vf[d] = bf16_to_f32(vb);
                }
                cpu_kv8_quant_head(kf, KC1 + ((size_t)p * NKV + kvh) * KV8_STRIDE_U32);
                cpu_kv8_quant_head(vf, VC1 + ((size_t)p * NKV + kvh) * KV8_STRIDE_U32);
            }
        }
        for (size_t i = 0; i < (size_t)MAX_TOK * NQ * HD; ++i) Q1[i] = f32_to_bf16(randn() * 1.2f);

        int32_t s_attn_mb = tf_vk_l0_make_set(vk, VK_PIPE_QSA_ATTN_MB_KV8, (int32_t[]){ b_q1, b_p, b_kc1, b_vc1, b_o2 }, 5);
        int32_t s_attn_ck = tf_vk_l0_make_set(vk, VK_PIPE_QSA_ATTN_CHUNK_MB_KV8, (int32_t[]){ b_q1, b_p, b_kc1, b_vc1, b_o3 }, 5);
        int32_t s_attn_ck64 = has_sg64 ? tf_vk_l0_make_set(vk, VK_PIPE_QSA_ATTN_CHUNK_MB_SG64_KV8, (int32_t[]){ b_q1, b_p, b_kc1, b_vc1, b_o3 }, 5) : -1;
        int32_t s_attn_bf = tf_vk_l0_make_set(vk, VK_PIPE_QSA_ATTN_MB, (int32_t[]){ b_q1, b_p, b_kc_bf, b_vc_bf, b_o_bf }, 5);

        /* Test 1: Strict 0-bit-diff Vulkan vs CPU on deterministic zero-score & zero-gate inputs */
        {
            uint16_t *O_cpu = (uint16_t *)malloc((size_t)MAX_TOK * NQ * HD * 2u);
            /* Zero Q + zero gate P -> score == 0.0 -> exp(0) == 1.0, sigmoid(0) == 0.5 exact (0 transcendental drift!) */
            uint16_t *Q_save = (uint16_t *)malloc((size_t)NQ * HD * 2u);
            uint16_t *P_save = (uint16_t *)malloc((size_t)QSA_PW * 2u);
            memcpy(Q_save, Q1, (size_t)NQ * HD * 2u);
            memcpy(P_save, P, (size_t)QSA_PW * 2u);
            memset(Q1, 0, (size_t)NQ * HD * 2u);
            memset(P, 0, (size_t)QSA_PW * 2u);
            int32_t s_a1 = tf_vk_l0_make_set(vk, VK_PIPE_QSA_ATTN_KV8, (int32_t[]){ b_q1, b_p, b_kc1, b_vc1, b_o1 }, 5);
            PcQsaAttn pca = { NQ, NKV, HD, 129u, scale };
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_KV8, s_a1, &pca, sizeof(pca), NQ, 1, 1);
            tf_vk_l0_submit_wait(vk);
            cpu_qsa_attn_kv8_exact(Q1, P, KC1, VC1, O_cpu, NQ, NKV, HD, 128u, 1u, QSA_PW, scale, 0u);
            fail += (cmp_u16("attn_kv8 vs CPU (exact exp=1, 129 tok)", O1, O_cpu, NQ * HD) > 0);
            memcpy(Q1, Q_save, (size_t)NQ * HD * 2u);
            memcpy(P, P_save, (size_t)QSA_PW * 2u);
            free(Q_save);
            free(P_save);

            /* General random/real-shaped Vulkan vs CPU at ntok = 513 (verify <= 1 BF16 ULP from GPU expf) */
            pca.ntok = 513u;
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_KV8, s_a1, &pca, sizeof(pca), NQ, 1, 1);
            tf_vk_l0_submit_wait(vk);
            cpu_qsa_attn_kv8_exact(Q1, P, KC1, VC1, O_cpu, NQ, NKV, HD, 512u, 1u, QSA_PW, scale, 0u);
            size_t exact_diffs = 0, gt1_ulp = 0;
            for (size_t i = 0; i < NQ * HD; ++i) {
                if (O1[i] != O_cpu[i]) {
                    exact_diffs++;
                    int d = abs((int)O1[i] - (int)O_cpu[i]);
                    if (d > 1) gt1_ulp++;
                }
            }
            printf("  attn_kv8 vs CPU (general 513 tok, intentional <=1 bf16 ulp from GPU exp/div): exact_diffs=%zu/%u, gt1_bf16_ulp=%zu\n",
                   exact_diffs, NQ * HD, gt1_ulp);
            if (gt1_ulp > 0 || exact_diffs > 8u) {
                fprintf(stderr, "  FAIL attn_kv8 vs CPU drifted beyond 1-ULP exp tolerance\n");
                fail++;
            }
            /* Explicit run-to-run determinism check on GPU attn_kv8 (0 bit diffs across repeated dispatches) */
            uint16_t *O1_run1 = (uint16_t *)malloc((size_t)NQ * HD * 2u);
            memcpy(O1_run1, O1, (size_t)NQ * HD * 2u);
            memset(O1, 0x55, (size_t)NQ * HD * 2u);
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_KV8, s_a1, &pca, sizeof(pca), NQ, 1, 1);
            tf_vk_l0_submit_wait(vk);
            fail += (cmp_u16("attn_kv8 run1 vs run2 (513 tok)", O1_run1, O1, NQ * HD) > 0);
            free(O1_run1);
            free(O_cpu);
        }

        /* Test 2: Strict 0-bit-diff cross-kernel parity across cnt=1,2,3,4,7,18 & unaligned pos0 */
        const struct { uint32_t pos0, n_tok, tok_off; } cases[] = {
            { 0u,    1u, 0u },
            { 0u,    2u, 0u },
            { 5u,    3u, 1u },
            { 137u,  4u, 2u },
            { 253u,  7u, 3u },
            { 4078u, 18u, 0u },
        };
        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            uint32_t pos0 = cases[ci].pos0, n_tok = cases[ci].n_tok, tok_off = cases[ci].tok_off;
            /* Run single-token qsa_attn_kv8 for each token */
            for (uint32_t t = 0; t < n_tok; ++t) {
                uint32_t gt = tok_off + t;
                uint64_t offs[5] = { (uint64_t)gt * NQ * HD * 2u, (uint64_t)gt * QSA_PW * 2u, 0, 0, (uint64_t)gt * NQ * HD * 2u };
                uint64_t rngs[5] = { (uint64_t)NQ * HD * 2u, (uint64_t)QSA_PW * 2u, 0, 0, (uint64_t)NQ * HD * 2u };
                int32_t s_a = tf_vk_l0_make_set_ranged(vk, VK_PIPE_QSA_ATTN_KV8,
                    (int32_t[]){ b_q1, b_p, b_kc1, b_vc1, b_o1 }, offs, rngs, 5);
                PcQsaAttn pca = { NQ, NKV, HD, pos0 + t + 1u, scale };
                tf_vk_l0_begin(vk);
                tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_KV8, s_a, &pca, sizeof(pca), NQ, 1, 1);
                tf_vk_l0_submit_wait(vk);
            }
            /* Run batched qsa_attn_mb_kv8 */
            PcQsaAttnMb pcmb = { NQ, NKV, HD, pos0, n_tok, QSA_PW, scale, tok_off };
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_MB_KV8, s_attn_mb, &pcmb, sizeof(pcmb), NQ, (n_tok + 3u) / 4u, 1);
            tf_vk_l0_submit_wait(vk);

            /* Run chunk-wide qsa_attn_chunk_mb_kv8 */
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_CHUNK_MB_KV8, s_attn_ck, &pcmb, sizeof(pcmb), NQ / 4u, (n_tok + 3u) / 4u, 1);
            tf_vk_l0_submit_wait(vk);

            char tag[64];
            snprintf(tag, sizeof(tag), "attn_mb_kv8 vs 1tok (p=%u n=%u)", pos0, n_tok);
            fail += (cmp_u16(tag, O2 + tok_off * NQ * HD, O1 + tok_off * NQ * HD, n_tok * NQ * HD) > 0);
            snprintf(tag, sizeof(tag), "attn_chunk_kv8 vs 1tok (p=%u n=%u)", pos0, n_tok);
            fail += (cmp_u16(tag, O3 + tok_off * NQ * HD, O1 + tok_off * NQ * HD, n_tok * NQ * HD) > 0);

            if (has_sg64) {
                memset(O3 + tok_off * NQ * HD, 0, n_tok * NQ * HD * 2u);
                tf_vk_l0_begin(vk);
                tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_CHUNK_MB_SG64_KV8, s_attn_ck64, &pcmb, sizeof(pcmb), NQ / 4u, (n_tok + 3u) / 4u, 1);
                tf_vk_l0_submit_wait(vk);
                snprintf(tag, sizeof(tag), "attn_chunk_sg64_kv8 vs 1tok (p=%u n=%u)", pos0, n_tok);
                fail += (cmp_u16(tag, O3 + tok_off * NQ * HD, O1 + tok_off * NQ * HD, n_tok * NQ * HD) > 0);
            }
            /* Run-to-run determinism on longest case (p=4078, n=18) for attn_mb_kv8 and attn_chunk_mb_kv8 */
            if (ci + 1u == sizeof(cases) / sizeof(cases[0])) {
                uint16_t *O_prev = (uint16_t *)malloc((size_t)n_tok * NQ * HD * 2u);
                memcpy(O_prev, O2 + tok_off * NQ * HD, (size_t)n_tok * NQ * HD * 2u);
                memset(O2 + tok_off * NQ * HD, 0x55, (size_t)n_tok * NQ * HD * 2u);
                tf_vk_l0_begin(vk);
                tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_MB_KV8, s_attn_mb, &pcmb, sizeof(pcmb), NQ, (n_tok + 3u) / 4u, 1);
                tf_vk_l0_submit_wait(vk);
                fail += (cmp_u16("attn_mb_kv8 run1 vs run2 (4096 tok)", O_prev, O2 + tok_off * NQ * HD, n_tok * NQ * HD) > 0);

                memcpy(O_prev, O3 + tok_off * NQ * HD, (size_t)n_tok * NQ * HD * 2u);
                memset(O3 + tok_off * NQ * HD, 0x55, (size_t)n_tok * NQ * HD * 2u);
                tf_vk_l0_begin(vk);
                tf_vk_l0_dispatch(vk, has_sg64 ? VK_PIPE_QSA_ATTN_CHUNK_MB_SG64_KV8 : VK_PIPE_QSA_ATTN_CHUNK_MB_KV8,
                                  has_sg64 ? s_attn_ck64 : s_attn_ck, &pcmb, sizeof(pcmb), NQ / 4u, (n_tok + 3u) / 4u, 1);
                tf_vk_l0_submit_wait(vk);
                fail += (cmp_u16("attn_chunk_kv8 run1 vs run2 (4096)", O_prev, O3 + tok_off * NQ * HD, n_tok * NQ * HD) > 0);
                free(O_prev);
            }
        }

        /* Test 3: Live GPU KV8 vs live GPU BF16 at T=4096 (pos0=4078, n_tok=18) */
        {
            PcQsaAttnMb pcmb = { NQ, NKV, HD, 4078u, 18u, QSA_PW, scale, 0u };
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_MB, s_attn_bf, &pcmb, sizeof(pcmb), NQ, (18u + 3u) / 4u, 1);
            tf_vk_l0_submit_wait(vk);
            double err2 = 0.0, ref2 = 0.0;
            for (size_t i = 0; i < (size_t)18u * NQ * HD; ++i) {
                double a = bf16_to_f32(O2[i]), b = bf16_to_f32(O_BF[i]);
                double d = a - b;
                err2 += d * d; ref2 += b * b;
            }
            double rel = sqrt(err2 / (ref2 + 1e-24));
            printf("  Live GPU KV8 vs BF16 (T=4096, 18 query toks): relL2=%.6f\n", rel);
            if (!(rel < 0.025)) { fprintf(stderr, "  FAIL live GPU KV8 vs BF16 relL2=%.6f\n", rel); fail++; }
        }

        /* Test 4: Strict 0-bit-diff GPU Split-KV8 vs Serial KV8 up to 4K (M=1, M=2, specM=3/4, MTP ranged t1, chain) */
        printf("  Testing GPU Split-KV8 (qsa_attn_split_qk_kv8 + qsa_attn_split_v_kv8) vs serial KV8 up to 4K...\n");
        {
            void *mp_scores = NULL;
            int32_t b_scores = tf_vk_l0_alloc(vk, (size_t)4u * NQ * MAX_CTX * 4u, &mp_scores);
            if (b_scores < 0) {
                fprintf(stderr, "  FAIL alloc b_scores\n");
                fail++;
            } else {
                int32_t s_sqk = tf_vk_l0_make_set(vk, VK_PIPE_QSA_ATTN_SPLIT_QK_KV8, (int32_t[]){ b_q1, b_kc1, b_scores }, 3);
                int32_t s_sv  = tf_vk_l0_make_set(vk, VK_PIPE_QSA_ATTN_SPLIT_V_KV8,  (int32_t[]){ b_scores, b_p, b_vc1, b_o3 }, 4);
                /* MTP ranged t1 sets: P offset QSA_PW*2, OUT offset 0 (exact match to o_mqa_t1 / o_msv_t1 in vk_engine.zig) */
                uint64_t o_mqa_t1[5] = { (uint64_t)NQ * HD * 2u, (uint64_t)QSA_PW * 2u, 0, 0, 0 };
                uint64_t r_mqa_t1[5] = { (uint64_t)NQ * HD * 2u, (uint64_t)QSA_PW * 2u, 0, 0, (uint64_t)NQ * HD * 2u };
                int32_t s_a1_t1 = tf_vk_l0_make_set_ranged(vk, VK_PIPE_QSA_ATTN_KV8, (int32_t[]){ b_q1, b_p, b_kc1, b_vc1, b_o1 }, o_mqa_t1, r_mqa_t1, 5);
                uint64_t o_msv_t1[4] = { 0, (uint64_t)QSA_PW * 2u, 0, 0 };
                uint64_t r_msv_t1[4] = { 0, (uint64_t)QSA_PW * 2u, 0, (uint64_t)NQ * HD * 2u };
                int32_t s_sv_t1 = tf_vk_l0_make_set_ranged(vk, VK_PIPE_QSA_ATTN_SPLIT_V_KV8, (int32_t[]){ b_scores, b_p, b_vc1, b_o3 }, o_msv_t1, r_msv_t1, 4);
                int32_t s_a1_0  = tf_vk_l0_make_set(vk, VK_PIPE_QSA_ATTN_KV8, (int32_t[]){ b_q1, b_p, b_kc1, b_vc1, b_o1 }, 5);

                const struct { const char *tag; uint32_t pos0, n_tok, chunk; int is_mtp_t1; } split_cases[] = {
                    { "split_kv8 M1 512 c64",       511u,  1u,  64u, 0 },
                    { "split_kv8 M1 2048 c17",      2047u, 1u,  17u, 0 },
                    { "split_kv8 M1 4096 c64",      4095u, 1u,  64u, 0 },
                    { "split_kv8 M2 513 c64",       511u,  2u,  64u, 0 },
                    { "split_kv8 M2 2049 c128",     2047u, 2u, 128u, 0 },
                    { "split_kv8 M2 4096 c64",      4094u, 2u,  64u, 0 },
                    { "split_kv8 specM3 1027 c64",  1024u, 3u,  64u, 0 },
                    { "split_kv8 specM3 4096 c64",  4093u, 3u,  64u, 0 },
                    { "split_kv8 specM4 1028 c64",  1024u, 4u,  64u, 0 },
                    { "split_kv8 specM4 4096 c64",  4092u, 4u,  64u, 0 },
                    { "split_kv8 MTP t1 4096 c64",  4095u, 1u,  64u, 1 },
                };

                for (size_t ci = 0; ci < sizeof(split_cases) / sizeof(split_cases[0]); ++ci) {
                    uint32_t pos0 = split_cases[ci].pos0;
                    uint32_t nt = split_cases[ci].n_tok;
                    uint32_t chunk = split_cases[ci].chunk;
                    int mtp_t1 = split_cases[ci].is_mtp_t1;
                    uint32_t n_splits = (pos0 + nt + chunk - 1u) / chunk;

                    memset(O1, 0xaa, (size_t)nt * NQ * HD * 2u);
                    memset(O2, 0xbb, (size_t)nt * NQ * HD * 2u);
                    memset(O3, 0xcc, (size_t)nt * NQ * HD * 2u);
                    memset(mp_scores, 0xdd, (size_t)nt * NQ * MAX_CTX * 4u);

                    const uint16_t *ref_out = NULL;
                    if (mtp_t1) {
                        PcQsaAttn pca = { NQ, NKV, HD, pos0 + 1u, scale };
                        tf_vk_l0_begin(vk);
                        tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_KV8, s_a1_t1, &pca, sizeof(pca), NQ, 1u, 1u);
                        tf_vk_l0_submit_wait(vk);
                        ref_out = O1;
                    } else if (nt == 1u) {
                        PcQsaAttn pca = { NQ, NKV, HD, pos0 + 1u, scale };
                        tf_vk_l0_begin(vk);
                        tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_KV8, s_a1_0, &pca, sizeof(pca), NQ, 1u, 1u);
                        tf_vk_l0_submit_wait(vk);
                        ref_out = O1;
                    } else {
                        PcQsaAttnMb pcmb = { NQ, NKV, HD, pos0, nt, QSA_PW, scale, 0u };
                        tf_vk_l0_begin(vk);
                        tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_MB_KV8, s_attn_mb, &pcmb, sizeof(pcmb), NQ, 1u, 1u);
                        tf_vk_l0_submit_wait(vk);
                        ref_out = O2;
                    }

                    PcQsaSplitQk pc_qk = { NQ, NKV, HD, pos0, nt, mtp_t1 ? 1u : 0u, chunk, MAX_CTX, scale };
                    PcQsaSplitV  pc_v  = { NQ, NKV, HD, pos0, nt, QSA_PW, 0u, MAX_CTX };
                    tf_vk_l0_begin(vk);
                    tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_SPLIT_QK_KV8, s_sqk, &pc_qk, sizeof(pc_qk), NQ, n_splits, 1u);
                    tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_SPLIT_V_KV8, mtp_t1 ? s_sv_t1 : s_sv, &pc_v, sizeof(pc_v), NQ, 4u, nt);
                    tf_vk_l0_submit_wait(vk);

                    fail += (cmp_u16(split_cases[ci].tag, O3, ref_out, (size_t)nt * NQ * HD) > 0);
                }

                /* Run-to-run determinism on Split-KV8 at 4K M=2 */
                {
                    uint16_t *O_prev = (uint16_t *)malloc((size_t)2u * NQ * HD * 2u);
                    PcQsaSplitQk pc_qk = { NQ, NKV, HD, 4094u, 2u, 0u, 64u, MAX_CTX, scale };
                    PcQsaSplitV  pc_v  = { NQ, NKV, HD, 4094u, 2u, QSA_PW, 0u, MAX_CTX };
                    uint32_t n_splits = (4096u + 63u) / 64u;
                    tf_vk_l0_begin(vk);
                    tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_SPLIT_QK_KV8, s_sqk, &pc_qk, sizeof(pc_qk), NQ, n_splits, 1u);
                    tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_SPLIT_V_KV8, s_sv, &pc_v, sizeof(pc_v), NQ, 4u, 2u);
                    tf_vk_l0_submit_wait(vk);
                    memcpy(O_prev, O3, (size_t)2u * NQ * HD * 2u);
                    memset(O3, 0x55, (size_t)2u * NQ * HD * 2u);
                    memset(mp_scores, 0x55, (size_t)2u * NQ * MAX_CTX * 4u);
                    tf_vk_l0_begin(vk);
                    tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_SPLIT_QK_KV8, s_sqk, &pc_qk, sizeof(pc_qk), NQ, n_splits, 1u);
                    tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_SPLIT_V_KV8, s_sv, &pc_v, sizeof(pc_v), NQ, 4u, 2u);
                    tf_vk_l0_submit_wait(vk);
                    fail += (cmp_u16("split_kv8 M2 4K run1 vs run2", O_prev, O3, (size_t)2u * NQ * HD) > 0);
                    free(O_prev);
                }

                /* Verify ts_chain_plan_m2.spv indirect Split-KV slots 36 & 37 (zero-miss hit + miss zeroing) */
                {
                    void *p_picks = NULL, *p_k2s = NULL, *p_union = NULL, *p_ind = NULL;
                    int32_t b_picks = tf_vk_l0_alloc(vk, 2u * 128u * 4u, &p_picks);
                    int32_t b_k2s   = tf_vk_l0_alloc(vk, 41u * 256u * 4u, &p_k2s);
                    int32_t b_union = tf_vk_l0_alloc(vk, 6u * 16u * 16u, &p_union);
                    int32_t b_ind   = tf_vk_l0_alloc(vk, 6u * 160u * 4u, &p_ind);
                    if (b_picks < 0 || b_k2s < 0 || b_union < 0 || b_ind < 0) {
                        fprintf(stderr, "  FAIL alloc ts_chain_plan_m2 buffers\n");
                        fail++;
                    } else {
                        int32_t s_cp = tf_vk_l0_make_set(vk, VK_PIPE_TS_CHAIN_PLAN_M2, (int32_t[]){ b_picks, b_k2s, b_union, b_ind }, 4);
                        uint32_t *picks_u = (uint32_t *)p_picks;
                        int32_t *k2s_i = (int32_t *)p_k2s;
                        memset(picks_u, 0, 2u * 128u * 4u);
                        for (uint32_t i = 0; i < 41u * 256u; ++i) k2s_i[i] = -1;
                        for (uint32_t i = 0; i < 8u; ++i) {
                            picks_u[i] = i;
                            picks_u[32u + i] = i + 4u;
                            k2s_i[2u * 256u + i] = (int32_t)(10u + i);
                            k2s_i[2u * 256u + i + 4u] = (int32_t)(14u + i);
                        }
                        PcChainPlanM2 pc_cp;
                        memset(&pc_cp, 0, sizeof(pc_cp));
                        pc_cp.layer = 2u; pc_cp.slot = 0u; pc_cp.topk = 8u; pc_cp.pick_stride = 32u;
                        pc_cp.D = 2048u; pc_cp.MI = 512u; pc_cp.S = 4u; pc_cp.LR = 256u;
                        pc_cp.CH = 8192u; pc_cp.VH = 32u; pc_cp.NQ = 16u; pc_cp.NKV = 2u; pc_cp.NE = 256u;
                        pc_cp.gdn_proj_gx = 1024u; pc_cp.qsa_qkv_gx = 1024u; pc_cp.rot_in = 128u; pc_cp.rot_mid = 128u;
                        pc_cp.qsa_split_gy = 64u;

                        tf_vk_l0_begin(vk);
                        tf_vk_l0_dispatch(vk, VK_PIPE_TS_CHAIN_PLAN_M2, s_cp, &pc_cp, sizeof(pc_cp), 1u, 1u, 1u);
                        tf_vk_l0_submit_wait(vk);
                        const uint32_t *ind_u = (const uint32_t *)p_ind;
                        if (ind_u[76] != 12u ||
                            ind_u[36u * 4u + 0u] != 16u || ind_u[36u * 4u + 1u] != 64u || ind_u[36u * 4u + 2u] != 1u ||
                            ind_u[37u * 4u + 0u] != 16u || ind_u[37u * 4u + 1u] != 4u  || ind_u[37u * 4u + 2u] != 2u) {
                            fprintf(stderr, "  FAIL ts_chain_plan_m2 Split-KV hit slots 36/37 mismatch\n");
                            fail++;
                        }
                        /* Inject cache miss -> must zero slots 36 & 37 */
                        k2s_i[2u * 256u + 0u] = -1;
                        tf_vk_l0_begin(vk);
                        tf_vk_l0_dispatch(vk, VK_PIPE_TS_CHAIN_PLAN_M2, s_cp, &pc_cp, sizeof(pc_cp), 1u, 1u, 1u);
                        tf_vk_l0_submit_wait(vk);
                        if (ind_u[76] != 0u || ind_u[36u * 4u + 0u] != 0u || ind_u[36u * 4u + 1u] != 0u ||
                            ind_u[37u * 4u + 0u] != 0u || ind_u[37u * 4u + 1u] != 0u) {
                            fprintf(stderr, "  FAIL ts_chain_plan_m2 Split-KV miss zeroing mismatch\n");
                            fail++;
                        }
                    }
                }
            }
        }
    }

    /* ---- [4/4] qsa_pack_kv_f16_kv8 bit-exact check vs CPU (if GPU supports shaderFloat16) ---- */
    if (has_f16_pack) {
        const uint32_t ntok_all = 139u;
        const uint32_t n_blk32 = (((ntok_all + 127u) / 128u) * 128u) / 32u; /* 8 blocks = 256 pos */
        void *mp_kt, *mp_vp;
        int32_t b_kt = tf_vk_l0_alloc(vk, (size_t)n_blk32 * 256u * 32u * 2u, &mp_kt);
        int32_t b_vp = tf_vk_l0_alloc(vk, (size_t)n_blk32 * 8u * 32u * 32u * 2u, &mp_vp);
        int32_t s_pk = tf_vk_l0_make_set(vk, VK_PIPE_QSA_PACK_KV_F16_KV8, (int32_t[]){ b_kc1, b_vc1, b_kt, b_vp }, 4);
        uint16_t *KT_cpu = (uint16_t *)malloc((size_t)n_blk32 * 256u * 32u * 2u);
        uint16_t *VP_cpu = (uint16_t *)malloc((size_t)n_blk32 * 8u * 32u * 32u * 2u);
        for (uint32_t kvh = 0; kvh < NKV; ++kvh) {
            PcQsaPackKvF16 pc = { NKV, kvh, ntok_all, 0.25f };
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, VK_PIPE_QSA_PACK_KV_F16_KV8, s_pk, &pc, sizeof(pc), n_blk32, 8u, 1u);
            tf_vk_l0_submit_wait(vk);
            cpu_qsa_pack_kv_f16_kv8(KC1, VC1, KT_cpu, VP_cpu, NKV, kvh, ntok_all, n_blk32, 0.25f);
            fail += (cmp_u16("pack_kv_f16_kv8 K_T vs CPU", (uint16_t *)mp_kt, KT_cpu, (size_t)n_blk32 * 256u * 32u) > 0);
            fail += (cmp_u16("pack_kv_f16_kv8 V_P vs CPU", (uint16_t *)mp_vp, VP_cpu, (size_t)n_blk32 * 8u * 32u * 32u) > 0);
        }
        free(KT_cpu); free(VP_cpu);
        printf("  PASS qsa_pack_kv_f16_kv8 bit-exact vs CPU (ntok_all=%u, zero-pad verified)\n", ntok_all);
    } else {
        printf("  SKIP qsa_pack_kv_f16_kv8 (GPU lacks shaderFloat16)\n");
    }

    /* ---- [5/5] Round 4 live GPU 0-bit parity: BF16 Split-KV + all KV8 quality-fix variants ---- */
    {
        printf("  Testing GPU BF16 Split-KV + Round 4 KV8 quality-fix variants (0-bit serial == split)...\n");
        void *mp_sc_r4 = NULL;
        int32_t b_sc_r4 = tf_vk_l0_alloc(vk, (size_t)4u * NQ * MAX_CTX * 4u, &mp_sc_r4);
        /* Allocate roomy KV buffers big enough for (16+256) FP prefix + 640*2*512 B */
        const size_t r4_kv_bytes = ((size_t)272u + 640u) * NKV * 512u;
        void *mp_kc_r4 = NULL, *mp_vc_r4 = NULL;
        int32_t b_kc_r4 = tf_vk_l0_alloc(vk, r4_kv_bytes, &mp_kc_r4);
        int32_t b_vc_r4 = tf_vk_l0_alloc(vk, r4_kv_bytes, &mp_vc_r4);
        if (b_sc_r4 < 0 || b_kc_r4 < 0 || b_vc_r4 < 0) {
            fprintf(stderr, "  FAIL alloc Round 4 GPU buffers\n");
            fail++;
        } else {
            /* 5a. BF16 Split-KV vs serial qsa_attn_mb (T=513, M=2) */
            if (tf_vk_l0_compile_pipe(vk, VK_PIPE_QSA_ATTN_SPLIT_QK) != 0 ||
                tf_vk_l0_compile_pipe(vk, VK_PIPE_QSA_ATTN_SPLIT_V) != 0) {
                fprintf(stderr, "  FAIL compile BF16 Split-KV pipes\n");
                fail++;
            } else {
                int32_t s_bf_sqk = tf_vk_l0_make_set(vk, VK_PIPE_QSA_ATTN_SPLIT_QK, (int32_t[]){ b_q1, b_kc_bf, b_sc_r4 }, 3);
                int32_t s_bf_sv  = tf_vk_l0_make_set(vk, VK_PIPE_QSA_ATTN_SPLIT_V,  (int32_t[]){ b_sc_r4, b_p, b_vc_bf, b_o3 }, 4);
                int32_t s_bf_mb  = tf_vk_l0_make_set(vk, VK_PIPE_QSA_ATTN_MB,       (int32_t[]){ b_q1, b_p, b_kc_bf, b_vc_bf, b_o_bf }, 5);
                PcQsaAttnMb pc_mb = { NQ, NKV, HD, 511u, 2u, QSA_PW, scale, 0u };
                PcQsaSplitQk pc_qk = { NQ, NKV, HD, 511u, 2u, 0u, 64u, MAX_CTX, scale };
                PcQsaSplitV pc_v   = { NQ, NKV, HD, 511u, 2u, QSA_PW, 0u, MAX_CTX };
                tf_vk_l0_begin(vk);
                tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_MB, s_bf_mb, &pc_mb, sizeof(pc_mb), NQ, 1u, 1u);
                tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_SPLIT_QK, s_bf_sqk, &pc_qk, sizeof(pc_qk), NQ, (513u + 63u) / 64u, 1u);
                tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_SPLIT_V,  s_bf_sv,  &pc_v,  sizeof(pc_v),  NQ, 4u, 2u);
                tf_vk_l0_submit_wait(vk);
                fail += (cmp_u16("BF16 split vs serial M2 T=513", (uint16_t *)mp_o_bf, O3, (size_t)2u * NQ * HD) > 0);
            }

            /* 5b. All 5 Round 4 KV8 variants via specialization constant KV8_CFG */
            const struct { const char *name; uint32_t cfg; } gpu_vars[] = {
                { "KV8=v (K_BF16)",       KV8_FLAG_K_BF16_T },
                { "K_ROT (FWHT-256)",     KV8_FLAG_K_ROT_T },
                { "K_G8 (g=8 K)",         KV8_FLAG_K_G8_T },
                { "SINK16+REC128",        (16u << 8u) | (32u << 16u) | (8u << 24u) },
                { "K_ROT+SINK16+REC128",  KV8_FLAG_K_ROT_T | (16u << 8u) | (32u << 16u) | (8u << 24u) },
            };
            int32_t s_pr_r4  = tf_vk_l0_make_set(vk, VK_PIPE_QSA_PREP_MB_KV8,       (int32_t[]){ b_p, b_qw, b_kw, b_q1, b_kc_r4, b_vc_r4 }, 6);
            int32_t s_a1_r4  = tf_vk_l0_make_set(vk, VK_PIPE_QSA_ATTN_KV8,          (int32_t[]){ b_q1, b_p, b_kc_r4, b_vc_r4, b_o1 }, 5);
            int32_t s_am_r4  = tf_vk_l0_make_set(vk, VK_PIPE_QSA_ATTN_MB_KV8,       (int32_t[]){ b_q1, b_p, b_kc_r4, b_vc_r4, b_o2 }, 5);
            int32_t s_ck_r4  = tf_vk_l0_make_set(vk, VK_PIPE_QSA_ATTN_CHUNK_MB_KV8, (int32_t[]){ b_q1, b_p, b_kc_r4, b_vc_r4, b_o1 }, 5);
            int32_t s_sq_r4  = tf_vk_l0_make_set(vk, VK_PIPE_QSA_ATTN_SPLIT_QK_KV8, (int32_t[]){ b_q1, b_kc_r4, b_sc_r4 }, 3);
            int32_t s_sv_r4  = tf_vk_l0_make_set(vk, VK_PIPE_QSA_ATTN_SPLIT_V_KV8,  (int32_t[]){ b_sc_r4, b_p, b_vc_r4, b_o3 }, 4);

            for (size_t vi = 0; vi < sizeof(gpu_vars) / sizeof(gpu_vars[0]); ++vi) {
                uint32_t cfg = gpu_vars[vi].cfg;
                if (tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_QSA_PREP_MB_KV8, cfg) != 0 ||
                    tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_QSA_ATTN_KV8, cfg) != 0 ||
                    tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_QSA_ATTN_MB_KV8, cfg) != 0 ||
                    tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_QSA_ATTN_CHUNK_MB_KV8, cfg) != 0 ||
                    tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_QSA_ATTN_SPLIT_QK_KV8, cfg) != 0 ||
                    tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_QSA_ATTN_SPLIT_V_KV8, cfg) != 0) {
                    fprintf(stderr, "  FAIL compile spec_u32=0x%x for %s\n", cfg, gpu_vars[vi].name);
                    fail++;
                    continue;
                }
                /* Populate T=516 positions in 24-token steps (<= 128 so ring never races) */
                const uint32_t T_r4 = 516u;
                for (uint32_t p0 = 0u; p0 < T_r4; p0 += 12u) {
                    uint32_t nt = (T_r4 - p0 < 12u) ? (T_r4 - p0) : 12u;
                    PcQsaPrepMb pc_pr = { NQ, NKV, HD, RD, p0, nt, QSA_PW, eps, log2base, 0u };
                    tf_vk_l0_begin(vk);
                    tf_vk_l0_dispatch(vk, VK_PIPE_QSA_PREP_MB_KV8, s_pr_r4, &pc_pr, sizeof(pc_pr), NQ + NKV, nt, 1u);
                    tf_vk_l0_submit_wait(vk);
                }
                /* M=1: attn_kv8 vs split_kv8 (chunk=64) */
                {
                    memset(O1, 0xaa, (size_t)NQ * HD * 2u);
                    memset(O3, 0xcc, (size_t)NQ * HD * 2u);
                    PcQsaAttn pc_a1 = { NQ, NKV, HD, T_r4, scale };
                    PcQsaSplitQk pc_qk = { NQ, NKV, HD, T_r4 - 1u, 1u, 0u, 64u, MAX_CTX, scale };
                    PcQsaSplitV pc_v   = { NQ, NKV, HD, T_r4 - 1u, 1u, QSA_PW, 0u, MAX_CTX };
                    tf_vk_l0_begin(vk);
                    tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_KV8, s_a1_r4, &pc_a1, sizeof(pc_a1), NQ, 1u, 1u);
                    tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_SPLIT_QK_KV8, s_sq_r4, &pc_qk, sizeof(pc_qk), NQ, (T_r4 + 63u) / 64u, 1u);
                    tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_SPLIT_V_KV8,  s_sv_r4, &pc_v,  sizeof(pc_v),  NQ, 4u, 1u);
                    tf_vk_l0_submit_wait(vk);
                    fail += (cmp_u16(gpu_vars[vi].name, O1, O3, (size_t)NQ * HD) > 0);
                }
                /* M=2: attn_mb_kv8 vs split_kv8 (chunk=17 unaligned) */
                {
                    memset(O2, 0xbb, (size_t)2u * NQ * HD * 2u);
                    memset(O3, 0xcc, (size_t)2u * NQ * HD * 2u);
                    PcQsaAttnMb pc_am = { NQ, NKV, HD, T_r4 - 2u, 2u, QSA_PW, scale, 0u };
                    PcQsaSplitQk pc_qk = { NQ, NKV, HD, T_r4 - 2u, 2u, 0u, 17u, MAX_CTX, scale };
                    PcQsaSplitV pc_v   = { NQ, NKV, HD, T_r4 - 2u, 2u, QSA_PW, 0u, MAX_CTX };
                    tf_vk_l0_begin(vk);
                    tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_MB_KV8, s_am_r4, &pc_am, sizeof(pc_am), NQ, 1u, 1u);
                    tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_SPLIT_QK_KV8, s_sq_r4, &pc_qk, sizeof(pc_qk), NQ, (T_r4 + 16u) / 17u, 1u);
                    tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_SPLIT_V_KV8,  s_sv_r4, &pc_v,  sizeof(pc_v),  NQ, 4u, 2u);
                    tf_vk_l0_submit_wait(vk);
                    fail += (cmp_u16(gpu_vars[vi].name, O2, O3, (size_t)2u * NQ * HD) > 0);
                }
                /* M=4: attn_mb_kv8 vs chunk_mb_kv8 vs split_kv8 (chunk=64) */
                {
                    memset(O1, 0xaa, (size_t)4u * NQ * HD * 2u);
                    memset(O2, 0xbb, (size_t)4u * NQ * HD * 2u);
                    memset(O3, 0xcc, (size_t)4u * NQ * HD * 2u);
                    PcQsaAttnMb pc_am = { NQ, NKV, HD, T_r4 - 4u, 4u, QSA_PW, scale, 0u };
                    PcQsaSplitQk pc_qk = { NQ, NKV, HD, T_r4 - 4u, 4u, 0u, 64u, MAX_CTX, scale };
                    PcQsaSplitV pc_v   = { NQ, NKV, HD, T_r4 - 4u, 4u, QSA_PW, 0u, MAX_CTX };
                    tf_vk_l0_begin(vk);
                    tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_MB_KV8,       s_am_r4, &pc_am, sizeof(pc_am), NQ, 1u, 1u);
                    tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_CHUNK_MB_KV8, s_ck_r4, &pc_am, sizeof(pc_am), NQ / 4u, 1u, 1u);
                    tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_SPLIT_QK_KV8, s_sq_r4, &pc_qk, sizeof(pc_qk), NQ, (T_r4 + 63u) / 64u, 1u);
                    tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_SPLIT_V_KV8,  s_sv_r4, &pc_v,  sizeof(pc_v),  NQ, 4u, 4u);
                    tf_vk_l0_submit_wait(vk);
                    fail += (cmp_u16(gpu_vars[vi].name, O2, O1, (size_t)4u * NQ * HD) > 0);
                    fail += (cmp_u16(gpu_vars[vi].name, O2, O3, (size_t)4u * NQ * HD) > 0);
                }
            }
        }
    }

    tf_vk_l0_close(vk);
    free(w_prep_k8); free(w_prepmb_k8); free(w_attn_k8); free(w_attnmb_k8);
    free(w_chk_k8); free(w_chk64_k8); free(w_pkv_k8); free(w_sqk_k8); free(w_sv_k8);
    free(w_sqk_bf); free(w_sv_bf); free(w_cp_m2);
    free(w_prepmb_bf); free(w_attnmb_bf);
    return fail;
}
#endif

int main(void) {
    int fail = 0;
    fail += test_cpu_edge_cases();
    fail += test_cpu_subgroup_order_equivalence();
    fail += test_cpu_split_kv8_emulation();
    fail += test_cpu_kv8_variants_parity();
    fail += test_cpu_accuracy_4k_32k();
#ifndef KV8_TEST_CPU_ONLY
    fail += run_vulkan_tests();
#else
    printf("[3/4] CPU-only build (-DKV8_TEST_CPU_ONLY): skipped live Vulkan dispatch\n");
#endif
    if (fail == 0) {
        printf("ALL qsa_kv8_test CHECKS PASSED!\n");
        return 0;
    }
    fprintf(stderr, "qsa_kv8_test FAILED (%d checks)\n", fail);
    return 1;
}
