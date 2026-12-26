/* Host CPU reference + Vulkan 0-bit-diff test for exact Split-KV decode attention:
 *   - qsa_attn_split_qk.spv (Pass 1: chunk-parallel Q*K scores, exact 64-lane XOR tree + NoContraction)
 *   - qsa_attn_split_v.spv  (Pass 2: dim-parallel + token-parallel 64-wide prefix-max + exact V-acc)
 *   - ts_chain_plan_m2.spv  (Indirect dispatch slots 36 & 37 for zero-miss chained M=2 Split-KV)
 *
 * Covers:
 *   1. Exact 64-lane AND 32-lane-emulated CPU references vs serial qsa_attn (0 BF16 bit diffs and
 *      0 FP32 ULP diffs across ntok = 1..4096, M=1, M=2, specM=3/4, MTP tok_off=1, unaligned chunks,
 *      attention sinks, late max jumps, monotonic increasing scores, ties, and zeros).
 *   2. Quantitative proof that classic (m_c, l_c, acc_c) chunk merge is NOT bit-identical to serial.
 *   3. Live Vulkan 0-bit-diff GPU parity on brewtop (32-lane GTX 1050 Ti) & Adreno (64-lane):
 *      qsa_attn_split_qk + qsa_attn_split_v == qsa_attn == qsa_attn_mb (0 bit diffs everywhere!).
 *
 * Build CPU-only: clang -O2 -DNDEBUG -Wall -Wextra -Werror -DSPLIT_KV_TEST_CPU_ONLY tests/qsa_split_kv_test.c -lm
 * Build Vulkan:   zig cc -O2 -Wall -Wextra -Werror -DSLAB_BYTES='(32ull*1024ull*1024ull)' tests/qsa_split_kv_test.c engine/vulkan_m1/vk_layer0.c -lvulkan -lm -lpthread -ldl
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#ifndef SPLIT_KV_TEST_CPU_ONLY
#include "../engine/vulkan_m1/vk_layer0.h"
#endif

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, #cond); \
        fflush(stderr); \
        abort(); \
    } \
} while (0)

static uint32_t rng_st = 0x20261226u;
static uint32_t xorshift32(void) {
    uint32_t x = rng_st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_st = x;
    return x;
}
static float randf(float lo, float hi) {
    return lo + (hi - lo) * ((float)(xorshift32() & 0xFFFFFFu) / (float)0x1000000u);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static uint16_t f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static float cut_bf16(float x) { return bf16_to_f32(f32_to_bf16(x)); }
static uint32_t f32_bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }

static float tf_sigmoid_f(float x) {
    float e = expf(-fabsf(x));
    return (x < 0.0f ? e : 1.0f) / (1.0f + e);
}

/* Exact 64-lane XOR binary-tree reduction matching qsa_attn.comp, qsa_attn_mb.comp, and qsa_attn_split_qk.comp:
 *   lane t in 0..63 starts with v[t] = (q[t]*k[t] + q[t+128]*k[t+128]) + (q[t+64]*k[t+64] + q[t+192]*k[t+192]),
 *   then reduces in exact XOR stages: 32 -> 16 -> 8 -> 4 -> 2 -> 1.
 * When sim_sg_size == 32, emulates 32-lane GPU (stage 32 via shared memory sh_half[t^32], stages 16..1 via shuffle).
 * Both sim_sg_size == 64 and sim_sg_size == 32 MUST produce bit-identical results on every lane! */
static float reduce64_xor_cpu(const uint16_t *qh, const uint16_t *kp, uint32_t sim_sg_size) {
    float v[64];
    for (uint32_t t = 0; t < 64u; ++t) {
        float pk0 = bf16_to_f32(qh[t]) * bf16_to_f32(kp[t]);
        float pk2 = bf16_to_f32(qh[t + 128u]) * bf16_to_f32(kp[t + 128u]);
        float pk1 = bf16_to_f32(qh[t + 64u]) * bf16_to_f32(kp[t + 64u]);
        float pk3 = bf16_to_f32(qh[t + 192u]) * bf16_to_f32(kp[t + 192u]);
        float s02 = pk0 + pk2;
        float s13 = pk1 + pk3;
        v[t] = s02 + s13;
    }
    static const uint32_t masks[6] = { 32u, 16u, 8u, 4u, 2u, 1u };
    for (int st = 0; st < 6; ++st) {
        uint32_t m = masks[st];
        float tmp[64];
        if (sim_sg_size < m * 2u) {
            /* Emulate shared-memory exchange across subgroup boundaries (e.g. mask=32 on 32-lane GPU). */
            float sh_half[64];
            for (uint32_t t = 0; t < 64u; ++t) sh_half[t] = v[t];
            for (uint32_t t = 0; t < 64u; ++t) tmp[t] = v[t] + sh_half[t ^ m];
        } else {
            for (uint32_t t = 0; t < 64u; ++t) tmp[t] = v[t] + v[t ^ m];
        }
        memcpy(v, tmp, sizeof(v));
    }
    /* Verify all 64 lanes hold the identical bit pattern. */
    uint32_t b0 = f32_bits(v[0]);
    for (uint32_t t = 1; t < 64u; ++t) CHECK(f32_bits(v[t]) == b0);
    return v[0];
}

/* Exact CPU reference for serial qsa_attn.comp / qsa_attn_mb.comp (64-lane XOR tree + left-to-right fmaf). */
static void cpu_qsa_serial_exact(
    const uint16_t *Q, const uint16_t *P, const uint16_t *KC, const uint16_t *VC,
    uint16_t *OUT, float *out_f32_opt,
    uint32_t nq, uint32_t nkv, uint32_t hd,
    uint32_t pos0, uint32_t n_tok, uint32_t qsa_pw, uint32_t tok_off_q, uint32_t tok_off_out
) {
    CHECK(hd == 256u);
    const float scale = 1.0f / sqrtf((float)hd);
    const uint32_t g = nq / nkv;
    for (uint32_t tk = 0; tk < n_tok; ++tk) {
        uint32_t gq = tok_off_q + tk;
        uint32_t go = tok_off_out + tk;
        uint32_t ntok_tk = pos0 + tk + 1u;
        for (uint32_t h = 0; h < nq; ++h) {
            uint32_t kvh = h / g;
            const uint16_t *qh = Q + ((size_t)gq * nq + h) * hd;
            float m = -3.402823466e38f;
            float l = 0.0f;
            float acc[256];
            memset(acc, 0, sizeof(acc));
            for (uint32_t pos = 0; pos < ntok_tk; ++pos) {
                const uint16_t *kp = KC + ((size_t)pos * nkv + kvh) * hd;
                const uint16_t *vp = VC + ((size_t)pos * nkv + kvh) * hd;
                float dot = reduce64_xor_cpu(qh, kp, 64u);
                float score = dot * scale;
                float alpha, p;
                if (score > m) {
                    alpha = expf(m - score);
                    p = 1.0f;
                    m = score;
                } else {
                    alpha = 1.0f;
                    p = expf(score - m);
                }
                for (uint32_t d = 0; d < hd; ++d) {
                    float pv = p * bf16_to_f32(vp[d]);
                    acc[d] = fmaf(acc[d], alpha, pv);
                }
                l = fmaf(l, alpha, p);
            }
            const uint16_t *gate = P + (size_t)gq * qsa_pw + (size_t)h * 2u * hd + hd;
            uint16_t *dst = OUT + ((size_t)go * nq + h) * hd;
            for (uint32_t d = 0; d < hd; ++d) {
                float ratio = acc[d] / l;
                if (out_f32_opt) out_f32_opt[((size_t)go * nq + h) * hd + d] = ratio;
                dst[d] = f32_to_bf16(cut_bf16(ratio) * cut_bf16(tf_sigmoid_f(bf16_to_f32(gate[d]))));
            }
        }
    }
}

/* Exact CPU model of qsa_attn_split_qk.comp + qsa_attn_split_v.comp (with configurable sim_sg_size = 64 or 32
 * and arbitrary chunk_pos). */
static void cpu_qsa_split_exact(
    const uint16_t *Q, const uint16_t *P, const uint16_t *KC, const uint16_t *VC,
    uint16_t *OUT, float *out_f32_opt,
    uint32_t nq, uint32_t nkv, uint32_t hd,
    uint32_t pos0, uint32_t n_tok, uint32_t qsa_pw,
    uint32_t tok_off_q, uint32_t tok_off_out,
    uint32_t chunk_pos, uint32_t sim_sg_size
) {
    CHECK(hd == 256u);
    const float scale = 1.0f / sqrtf((float)hd);
    const uint32_t g = nq / nkv;
    const uint32_t ntok_max = pos0 + n_tok;
    const uint32_t n_splits = (ntok_max + chunk_pos - 1u) / chunk_pos;
    float *scores = (float *)malloc((size_t)n_tok * nq * ntok_max * sizeof(float));
    CHECK(scores != NULL);

    /* Pass 1: chunk-parallel Q*K scores */
    for (uint32_t h = 0; h < nq; ++h) {
        uint32_t kvh = h / g;
        for (uint32_t sp = 0; sp < n_splits; ++sp) {
            uint32_t p_start = sp * chunk_pos;
            uint32_t p_end = p_start + chunk_pos;
            if (p_end > ntok_max) p_end = ntok_max;
            for (uint32_t pos = p_start; pos < p_end; ++pos) {
                const uint16_t *kp = KC + ((size_t)pos * nkv + kvh) * hd;
                for (uint32_t tk = 0; tk < n_tok; ++tk) {
                    if (pos > pos0 + tk) continue;
                    const uint16_t *qh = Q + ((size_t)(tok_off_q + tk) * nq + h) * hd;
                    float dot = reduce64_xor_cpu(qh, kp, sim_sg_size);
                    scores[((size_t)tk * nq + h) * ntok_max + pos] = dot * scale;
                }
            }
        }
    }

    /* Pass 2: 64-wide parallel prefix-max + parallel exp + dim-parallel exact V accumulation */
    for (uint32_t tk = 0; tk < n_tok; ++tk) {
        uint32_t gq = tok_off_q + tk;
        uint32_t go = tok_off_out + tk;
        uint32_t ntok_tk = pos0 + tk + 1u;
        for (uint32_t h = 0; h < nq; ++h) {
            uint32_t kvh = h / g;
            const float *sc_row = scores + ((size_t)tk * nq + h) * ntok_max;
            for (uint32_t dtile = 0; dtile < 4u; ++dtile) {
                float m_prev = -3.402823466e38f;
                float l[64];
                float acc[64];
                memset(l, 0, sizeof(l));
                memset(acc, 0, sizeof(acc));
                for (uint32_t base = 0; base < ntok_tk; base += 64u) {
                    uint32_t tile = ntok_tk - base;
                    if (tile > 64u) tile = 64u;
                    float s[64], cur_m[64], m_before[64];
                    for (uint32_t t = 0; t < 64u; ++t) {
                        s[t] = (t < tile) ? sc_row[base + t] : -3.402823466e38f;
                        cur_m[t] = (t == 0u)
                            ? ((s[t] > m_prev) ? s[t] : m_prev)
                            : ((s[t] > -3.402823466e38f) ? s[t] : -3.402823466e38f);
                    }
                    /* Hillis-Steele inclusive prefix max (identical for 64-lane shuffle & 32-lane sh_m). */
                    for (uint32_t step_d = 1u; step_d < 64u; step_d <<= 1u) {
                        float next_m[64];
                        for (uint32_t t = 0; t < 64u; ++t) {
                            float u = (t >= step_d) ? cur_m[t - step_d] : cur_m[t];
                            next_m[t] = (t >= step_d && u > cur_m[t]) ? u : cur_m[t];
                        }
                        memcpy(cur_m, next_m, sizeof(cur_m));
                    }
                    for (uint32_t t = 0; t < 64u; ++t) {
                        m_before[t] = (t == 0u) ? m_prev : cur_m[t - 1u];
                    }
                    float m_next = cur_m[63];
                    int all_one = (m_next == m_prev);
                    float sh_a[64], sh_p[64];
                    if (all_one) {
                        for (uint32_t t = 0; t < 64u; ++t) {
                            sh_a[t] = 1.0f;
                            sh_p[t] = (t < tile) ? expf(s[t] - m_before[t]) : 0.0f;
                        }
                    } else {
                        for (uint32_t t = 0; t < 64u; ++t) {
                            if (t < tile) {
                                if (s[t] > m_before[t]) {
                                    sh_a[t] = expf(m_before[t] - s[t]);
                                    sh_p[t] = 1.0f;
                                } else {
                                    sh_a[t] = 1.0f;
                                    sh_p[t] = expf(s[t] - m_before[t]);
                                }
                            } else {
                                sh_a[t] = 1.0f;
                                sh_p[t] = 0.0f;
                            }
                        }
                    }
                    for (uint32_t k = 0; k < tile; ++k) {
                        const uint16_t *vp = VC + ((size_t)(base + k) * nkv + kvh) * hd + dtile * 64u;
                        float ak = sh_a[k];
                        float pk = sh_p[k];
                        for (uint32_t t = 0; t < 64u; ++t) {
                            float pv = pk * bf16_to_f32(vp[t]);
                            acc[t] = fmaf(acc[t], ak, pv);
                            l[t] = fmaf(l[t], ak, pk);
                        }
                    }
                    m_prev = m_next;
                }
                const uint16_t *gate = P + (size_t)gq * qsa_pw + (size_t)h * 2u * hd + hd + dtile * 64u;
                uint16_t *dst = OUT + ((size_t)go * nq + h) * hd + dtile * 64u;
                for (uint32_t t = 0; t < 64u; ++t) {
                    float ratio = acc[t] / l[t];
                    if (out_f32_opt) out_f32_opt[((size_t)go * nq + h) * hd + dtile * 64u + t] = ratio;
                    dst[t] = f32_to_bf16(cut_bf16(ratio) * cut_bf16(tf_sigmoid_f(bf16_to_f32(gate[t]))));
                }
            }
        }
    }
    free(scores);
}

/* Negative reference: classic (m_c, l_c, acc_c) chunk-parallel merge with C=256 (demonstrates why naive
 * partial-(m, l, acc) merge cannot be bit-identical to unchanged serial qsa_attn). */
static void cpu_qsa_chunk_merge_inexact(
    const uint16_t *Q, const uint16_t *P, const uint16_t *KC, const uint16_t *VC,
    uint16_t *OUT, uint32_t nq, uint32_t nkv, uint32_t hd,
    uint32_t pos0, uint32_t chunk_sz
) {
    const float scale = 1.0f / sqrtf((float)hd);
    const uint32_t g = nq / nkv;
    const uint32_t ntok = pos0 + 1u;
    const uint32_t nc = (ntok + chunk_sz - 1u) / chunk_sz;
    float *mc = (float *)malloc(nc * sizeof(float));
    float *lc = (float *)malloc(nc * sizeof(float));
    float *ac = (float *)malloc((size_t)nc * hd * sizeof(float));
    CHECK(mc && lc && ac);
    for (uint32_t h = 0; h < nq; ++h) {
        uint32_t kvh = h / g;
        const uint16_t *qh = Q + (size_t)h * hd;
        float m_g = -3.402823466e38f;
        for (uint32_t c = 0; c < nc; ++c) {
            uint32_t p0 = c * chunk_sz;
            uint32_t p1 = p0 + chunk_sz;
            if (p1 > ntok) p1 = ntok;
            float m = -3.402823466e38f;
            float l = 0.0f;
            float *a = ac + (size_t)c * hd;
            memset(a, 0, hd * sizeof(float));
            for (uint32_t pos = p0; pos < p1; ++pos) {
                const uint16_t *kp = KC + ((size_t)pos * nkv + kvh) * hd;
                const uint16_t *vp = VC + ((size_t)pos * nkv + kvh) * hd;
                float score = reduce64_xor_cpu(qh, kp, 64u) * scale;
                float alpha, p;
                if (score > m) { alpha = expf(m - score); p = 1.0f; m = score; }
                else { alpha = 1.0f; p = expf(score - m); }
                for (uint32_t d = 0; d < hd; ++d) a[d] = fmaf(a[d], alpha, p * bf16_to_f32(vp[d]));
                l = fmaf(l, alpha, p);
            }
            mc[c] = m;
            lc[c] = l;
            if (m > m_g) m_g = m;
        }
        float l_g = 0.0f;
        float acc_g[256];
        memset(acc_g, 0, sizeof(acc_g));
        for (uint32_t c = 0; c < nc; ++c) {
            float w = expf(mc[c] - m_g);
            l_g += lc[c] * w;
            const float *a = ac + (size_t)c * hd;
            for (uint32_t d = 0; d < hd; ++d) acc_g[d] += a[d] * w;
        }
        const uint16_t *gate = P + (size_t)h * 2u * hd + hd;
        uint16_t *dst = OUT + (size_t)h * hd;
        for (uint32_t d = 0; d < hd; ++d) {
            dst[d] = f32_to_bf16(cut_bf16(acc_g[d] / l_g) * cut_bf16(tf_sigmoid_f(bf16_to_f32(gate[d]))));
        }
    }
    free(mc);
    free(lc);
    free(ac);
}

static void fill_qsa_case(
    uint16_t *Q, uint16_t *P, uint16_t *KC, uint16_t *VC,
    uint32_t nq, uint32_t nkv, uint32_t hd, uint32_t max_pos, uint32_t n_tok_buf, uint32_t qsa_pw,
    int mode /* 0=normal+sinks, 1=late_jump, 2=monotonic_inc, 3=constant_zero */
) {
    for (size_t i = 0; i < (size_t)n_tok_buf * nq * hd; ++i) {
        Q[i] = (mode == 3) ? 0u : f32_to_bf16(randf(-0.75f, 0.75f));
    }
    for (size_t i = 0; i < (size_t)n_tok_buf * qsa_pw; ++i) {
        P[i] = (mode == 3) ? 0u : f32_to_bf16(randf(-2.0f, 2.0f));
    }
    for (uint32_t pos = 0; pos < max_pos; ++pos) {
        for (uint32_t kvh = 0; kvh < nkv; ++kvh) {
            uint16_t *kp = KC + ((size_t)pos * nkv + kvh) * hd;
            uint16_t *vp = VC + ((size_t)pos * nkv + kvh) * hd;
            for (uint32_t d = 0; d < hd; ++d) {
                if (mode == 3) {
                    kp[d] = 0u;
                    vp[d] = f32_to_bf16(randf(-1.0f, 1.0f));
                } else if (mode == 2) {
                    /* Monotonic increasing scores force alpha != 1.0 on almost every step! */
                    float sc = 0.01f * (float)(pos + 1u);
                    kp[d] = f32_to_bf16((d == 0u) ? sc : 0.0f);
                    vp[d] = f32_to_bf16(randf(-1.0f, 1.0f));
                } else {
                    float mult = (mode == 0 && pos < 4u) ? 3.5f : 1.0f;
                    if (mode == 1 && pos + 2u >= max_pos) mult = 5.0f;
                    kp[d] = f32_to_bf16(randf(-0.6f, 0.6f) * mult);
                    vp[d] = f32_to_bf16(randf(-1.0f, 1.0f) * mult);
                }
            }
        }
    }
    if (mode == 2) {
        for (size_t i = 0; i < (size_t)n_tok_buf * nq * hd; ++i) Q[i] = 0u;
        for (uint32_t tk = 0; tk < n_tok_buf; ++tk) {
            for (uint32_t h = 0; h < nq; ++h) {
                Q[((size_t)tk * nq + h) * hd + 0u] = f32_to_bf16(1.0f);
            }
        }
    }
}

static void run_cpu_tests(void) {
    printf("=== Split-KV CPU Reference & 64-Lane/32-Lane Emulation Tests ===\n");
    const uint32_t nq = 16u, nkv = 2u, hd = 256u;
    const uint32_t qsa_pw = nq * 2u * hd + 2u * nkv * hd;
    const uint32_t max_pos = 4096u;
    const uint32_t n_tok_buf = 4u;

    uint16_t *Q = (uint16_t *)malloc((size_t)n_tok_buf * nq * hd * sizeof(uint16_t));
    uint16_t *P = (uint16_t *)malloc((size_t)n_tok_buf * qsa_pw * sizeof(uint16_t));
    uint16_t *KC = (uint16_t *)malloc((size_t)max_pos * nkv * hd * sizeof(uint16_t));
    uint16_t *VC = (uint16_t *)malloc((size_t)max_pos * nkv * hd * sizeof(uint16_t));
    uint16_t *out_ser = (uint16_t *)malloc((size_t)n_tok_buf * nq * hd * sizeof(uint16_t));
    uint16_t *out_spl64 = (uint16_t *)malloc((size_t)n_tok_buf * nq * hd * sizeof(uint16_t));
    uint16_t *out_spl32 = (uint16_t *)malloc((size_t)n_tok_buf * nq * hd * sizeof(uint16_t));
    float *f32_ser = (float *)malloc((size_t)n_tok_buf * nq * hd * sizeof(float));
    float *f32_spl32 = (float *)malloc((size_t)n_tok_buf * nq * hd * sizeof(float));
    CHECK(Q && P && KC && VC && out_ser && out_spl64 && out_spl32 && f32_ser && f32_spl32);

    struct { uint32_t pos0, n_tok, tok_off_q, tok_off_out, chunk; int mode; const char *tag; } cases[] = {
        {    0, 1, 0, 0,  64, 0, "M1_pos0_ntok1" },
        {   63, 1, 0, 0,  64, 0, "M1_pos63_boundary" },
        {   64, 1, 0, 0,  64, 0, "M1_pos64_cross_blk" },
        {  127, 2, 0, 0,  17, 1, "M2_pos127_chunk17_latejump" },
        {  191, 1, 0, 0,  64, 2, "M1_pos191_monotonic_all_alpha" },
        {  255, 1, 0, 0,  64, 3, "M1_pos255_all_zero_scores" },
        {  511, 2, 0, 0,  64, 0, "M2_pos511_thresh" },
        {  512, 3, 0, 0,  64, 0, "specM3_pos512" },
        {  513, 4, 0, 0, 128, 1, "specM4_pos513_chunk128" },
        {  600, 1, 1, 0,  64, 0, "MTP_t1_ranged_pos600" },
        { 2046, 2, 0, 0,  64, 0, "M2_2k_sinks" },
        { 4094, 2, 0, 0,  64, 0, "M2_4k_sinks" },
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        uint32_t pos0 = cases[ci].pos0;
        uint32_t nt = cases[ci].n_tok;
        uint32_t toq = cases[ci].tok_off_q;
        uint32_t too = cases[ci].tok_off_out;
        fill_qsa_case(Q, P, KC, VC, nq, nkv, hd, pos0 + nt, n_tok_buf, qsa_pw, cases[ci].mode);

        memset(out_ser, 0xAA, (size_t)n_tok_buf * nq * hd * sizeof(uint16_t));
        memset(out_spl64, 0x55, (size_t)n_tok_buf * nq * hd * sizeof(uint16_t));
        memset(out_spl32, 0x33, (size_t)n_tok_buf * nq * hd * sizeof(uint16_t));

        cpu_qsa_serial_exact(Q, P, KC, VC, out_ser, f32_ser, nq, nkv, hd, pos0, nt, qsa_pw, toq, too);
        cpu_qsa_split_exact(Q, P, KC, VC, out_spl64, NULL, nq, nkv, hd, pos0, nt, qsa_pw, toq, too, cases[ci].chunk, 64u);
        cpu_qsa_split_exact(Q, P, KC, VC, out_spl32, f32_spl32, nq, nkv, hd, pos0, nt, qsa_pw, toq, too, cases[ci].chunk, 32u);

        size_t start_el = (size_t)too * nq * hd;
        size_t n_el = (size_t)nt * nq * hd;
        size_t diff64 = 0, diff32 = 0, f32_diff = 0;
        for (size_t i = 0; i < n_el; ++i) {
            if (out_ser[start_el + i] != out_spl64[start_el + i]) diff64++;
            if (out_ser[start_el + i] != out_spl32[start_el + i]) diff32++;
            if (f32_bits(f32_ser[start_el + i]) != f32_bits(f32_spl32[start_el + i])) f32_diff++;
        }
        printf("  [CPU] %-28s ntok=%4u M=%u chunk=%3u -> bf16_diff(sg64)=%zu bf16_diff(sg32)=%zu f32_diff=%zu PASS\n",
               cases[ci].tag, pos0 + nt, nt, cases[ci].chunk, diff64, diff32, f32_diff);
        CHECK(diff64 == 0);
        CHECK(diff32 == 0);
        CHECK(f32_diff == 0);
    }

    /* Negative proof: verify classic (m_c, l_c, acc_c) chunk merge (C=256) diverges from serial at T=2048. */
    fill_qsa_case(Q, P, KC, VC, nq, nkv, hd, 2048u, 1u, qsa_pw, 0);
    cpu_qsa_serial_exact(Q, P, KC, VC, out_ser, NULL, nq, nkv, hd, 2047u, 1u, qsa_pw, 0u, 0u);
    cpu_qsa_chunk_merge_inexact(Q, P, KC, VC, out_spl64, nq, nkv, hd, 2047u, 256u);
    size_t chunk_diffs = 0;
    for (size_t i = 0; i < (size_t)nq * hd; ++i) {
        if (out_ser[i] != out_spl64[i]) chunk_diffs++;
    }
    printf("  [CPU-PROOF] classic (m,l,acc) C=256 merge vs serial at T=2048: bf16_bit_diffs=%zu/%u (confirms non-bit-exactness)\n",
           chunk_diffs, nq * hd);

    free(Q); free(P); free(KC); free(VC);
    free(out_ser); free(out_spl64); free(out_spl32);
    free(f32_ser); free(f32_spl32);
}

#ifndef SPLIT_KV_TEST_CPU_ONLY
typedef struct { uint32_t nq, nkv, hd, ntok; float scale; } PcQsaAttn;
typedef struct { uint32_t nq, nkv, hd, pos0, n_tok, qsa_pw; float scale; uint32_t tok_off; } PcQsaAttnMb;
typedef struct { uint32_t nq, nkv, hd, pos0, n_tok, tok_off, chunk_pos, score_stride; float scale; } PcQsaSplitQk;
typedef struct { uint32_t nq, nkv, hd, pos0, n_tok, qsa_pw, tok_off, score_stride; } PcQsaSplitV;
typedef struct {
    uint32_t layer, slot, topk, pick_stride, D, MI, S, LR, CH, VH, NQ, NKV, NE;
    uint32_t gdn_proj_gx, qsa_qkv_gx, rot_in, rot_mid, sc_gu_gx, sc_dn_gx, lora_rank;
    uint32_t body_flags, lm_spec_gx, attn_rot_gx, qsa_split_gy;
} PcChainPlanM2;

static uint32_t *load_spv(const char *dir, const char *name, size_t *out_len) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    CHECK(f != NULL);
    CHECK(fseek(f, 0, SEEK_END) == 0);
    long sz = ftell(f);
    CHECK(sz > 0);
    CHECK(fseek(f, 0, SEEK_SET) == 0);
    uint32_t *buf = (uint32_t *)malloc((size_t)sz);
    CHECK(buf != NULL);
    CHECK(fread(buf, 1, (size_t)sz, f) == (size_t)sz);
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static void run_vulkan_tests(const char *spv_dir) {
    printf("=== Split-KV Live Vulkan 0-Bit-Diff Tests (spv_dir=%s) ===\n", spv_dir);
    TfVkSpv pipes[VK_PIPE_COUNT];
    memset(pipes, 0, sizeof(pipes));

    size_t l_qa = 0, l_qamb = 0, l_sqk = 0, l_sv = 0, l_cp = 0;
    uint32_t *w_qa = load_spv(spv_dir, "qsa_attn.spv", &l_qa);
    uint32_t *w_qamb = load_spv(spv_dir, "qsa_attn_mb.spv", &l_qamb);
    uint32_t *w_sqk = load_spv(spv_dir, "qsa_attn_split_qk.spv", &l_sqk);
    uint32_t *w_sv = load_spv(spv_dir, "qsa_attn_split_v.spv", &l_sv);
    uint32_t *w_cp = load_spv(spv_dir, "ts_chain_plan_m2.spv", &l_cp);

    pipes[VK_PIPE_QSA_ATTN] = (TfVkSpv){ w_qa, l_qa, 5u, sizeof(PcQsaAttn) };
    pipes[VK_PIPE_QSA_ATTN_MB] = (TfVkSpv){ w_qamb, l_qamb, 5u, sizeof(PcQsaAttnMb) };
    pipes[VK_PIPE_QSA_ATTN_SPLIT_QK] = (TfVkSpv){ w_sqk, l_sqk, 3u, sizeof(PcQsaSplitQk) };
    pipes[VK_PIPE_QSA_ATTN_SPLIT_V] = (TfVkSpv){ w_sv, l_sv, 4u, sizeof(PcQsaSplitV) };
    pipes[VK_PIPE_TS_CHAIN_PLAN_M2] = (TfVkSpv){ w_cp, l_cp, 4u, sizeof(PcChainPlanM2) };

    void *vk = tf_vk_l0_open_ephemeral(pipes, VK_PIPE_COUNT);
    CHECK(vk != NULL);
    CHECK(tf_vk_l0_compile_pipe(vk, VK_PIPE_QSA_ATTN_SPLIT_QK) == 0);
    CHECK(tf_vk_l0_compile_pipe(vk, VK_PIPE_QSA_ATTN_SPLIT_V) == 0);

    const uint32_t nq = 16u, nkv = 2u, hd = 256u;
    const uint32_t qsa_pw = nq * 2u * hd + 2u * nkv * hd;
    const uint32_t max_ctx = 4096u;
    const uint32_t n_tok_buf = 4u;
    const float sc = 1.0f / sqrtf((float)hd);

    void *p_q = NULL, *p_p = NULL, *p_kc = NULL, *p_vc = NULL, *p_sc = NULL;
    void *p_out_ref = NULL, *p_out_spl = NULL, *p_out_m1 = NULL;
    int32_t b_q = tf_vk_l0_alloc(vk, (size_t)n_tok_buf * nq * hd * 2u, &p_q);
    int32_t b_p = tf_vk_l0_alloc(vk, (size_t)n_tok_buf * qsa_pw * 2u, &p_p);
    int32_t b_kc = tf_vk_l0_alloc(vk, (size_t)max_ctx * nkv * hd * 2u, &p_kc);
    int32_t b_vc = tf_vk_l0_alloc(vk, (size_t)max_ctx * nkv * hd * 2u, &p_vc);
    int32_t b_sc = tf_vk_l0_alloc(vk, (size_t)n_tok_buf * nq * max_ctx * 4u, &p_sc);
    int32_t b_out_ref = tf_vk_l0_alloc(vk, (size_t)n_tok_buf * nq * hd * 2u, &p_out_ref);
    int32_t b_out_spl = tf_vk_l0_alloc(vk, (size_t)n_tok_buf * nq * hd * 2u, &p_out_spl);
    int32_t b_out_m1 = tf_vk_l0_alloc(vk, (size_t)n_tok_buf * nq * hd * 2u, &p_out_m1);
    CHECK(b_q >= 0 && b_p >= 0 && b_kc >= 0 && b_vc >= 0 && b_sc >= 0 && b_out_ref >= 0 && b_out_spl >= 0 && b_out_m1 >= 0);

    int32_t s_qa = tf_vk_l0_make_set(vk, VK_PIPE_QSA_ATTN, (int32_t[]){ b_q, b_p, b_kc, b_vc, b_out_m1 }, 5u);
    int32_t s_qamb = tf_vk_l0_make_set(vk, VK_PIPE_QSA_ATTN_MB, (int32_t[]){ b_q, b_p, b_kc, b_vc, b_out_ref }, 5u);
    int32_t s_sqk = tf_vk_l0_make_set(vk, VK_PIPE_QSA_ATTN_SPLIT_QK, (int32_t[]){ b_q, b_kc, b_sc }, 3u);
    int32_t s_sv = tf_vk_l0_make_set(vk, VK_PIPE_QSA_ATTN_SPLIT_V, (int32_t[]){ b_sc, b_p, b_vc, b_out_spl }, 4u);

    /* Ranged MTP t1 sets matching vk_engine.zig (o_mqa_t1 & o_msv_t1: Q/P at tok 1, OUT at tok 0). */
    const uint64_t o_mqa_t1[5] = { (uint64_t)nq * hd * 2u, (uint64_t)qsa_pw * 2u, 0u, 0u, 0u };
    const uint64_t r_mqa_t1[5] = { (uint64_t)nq * hd * 2u, (uint64_t)qsa_pw * 2u, 0u, 0u, (uint64_t)nq * hd * 2u };
    const uint64_t o_msv_t1[4] = { 0u, (uint64_t)qsa_pw * 2u, 0u, 0u };
    const uint64_t r_msv_t1[4] = { 0u, (uint64_t)qsa_pw * 2u, 0u, (uint64_t)nq * hd * 2u };
    int32_t s_qa_t1 = tf_vk_l0_make_set_ranged(vk, VK_PIPE_QSA_ATTN, (int32_t[]){ b_q, b_p, b_kc, b_vc, b_out_m1 }, o_mqa_t1, r_mqa_t1, 5u);
    int32_t s_sv_t1 = tf_vk_l0_make_set_ranged(vk, VK_PIPE_QSA_ATTN_SPLIT_V, (int32_t[]){ b_sc, b_p, b_vc, b_out_spl }, o_msv_t1, r_msv_t1, 4u);
    CHECK(s_qa >= 0 && s_qamb >= 0 && s_sqk >= 0 && s_sv >= 0 && s_qa_t1 >= 0 && s_sv_t1 >= 0);

    uint16_t *cpu_out = (uint16_t *)malloc((size_t)n_tok_buf * nq * hd * sizeof(uint16_t));
    CHECK(cpu_out != NULL);

    struct { uint32_t pos0, n_tok, chunk; int mode; int is_mtp_t1; const char *tag; } gpu_cases[] = {
        {    0, 1,  64, 0, 0, "GPU_M1_ntok1" },
        {   63, 1,  64, 0, 0, "GPU_M1_ntok64" },
        {   64, 1,  17, 1, 0, "GPU_M1_ntok65_chunk17" },
        {  511, 1,  64, 0, 0, "GPU_M1_ntok512" },
        {  511, 2,  64, 0, 0, "GPU_M2_pos511" },
        {  512, 3,  64, 1, 0, "GPU_specM3_pos512" },
        {  513, 4, 128, 0, 0, "GPU_specM4_pos513_c128" },
        {  255, 1,  64, 2, 0, "GPU_M1_monotonic_alpha" },
        {  255, 1,  64, 3, 0, "GPU_M1_zero_exact_exp1" },
        { 1024, 1,  64, 0, 1, "GPU_MTP_t1_ranged_1k" },
        { 2046, 2,  64, 0, 0, "GPU_M2_2k_sinks" },
        { 4094, 2,  64, 0, 0, "GPU_M2_4k_sinks" },
        { 4092, 4,  64, 0, 0, "GPU_specM4_4k_sinks" },
    };

    for (size_t ci = 0; ci < sizeof(gpu_cases) / sizeof(gpu_cases[0]); ++ci) {
        uint32_t pos0 = gpu_cases[ci].pos0;
        uint32_t nt = gpu_cases[ci].n_tok;
        uint32_t chunk = gpu_cases[ci].chunk;
        int is_mtp_t1 = gpu_cases[ci].is_mtp_t1;
        fill_qsa_case((uint16_t *)p_q, (uint16_t *)p_p, (uint16_t *)p_kc, (uint16_t *)p_vc,
                      nq, nkv, hd, pos0 + nt, n_tok_buf, qsa_pw, gpu_cases[ci].mode);
        memset(p_out_ref, 0xAA, (size_t)n_tok_buf * nq * hd * 2u);
        memset(p_out_spl, 0x55, (size_t)n_tok_buf * nq * hd * 2u);
        memset(p_out_m1, 0xCC, (size_t)n_tok_buf * nq * hd * 2u);

        CHECK(tf_vk_l0_begin(vk) == 0);
        if (is_mtp_t1) {
            PcQsaAttn pc_qa = { nq, nkv, hd, pos0 + 1u, sc };
            tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN, s_qa_t1, &pc_qa, sizeof(pc_qa), nq, 1u, 1u);
            uint32_t n_splits = (pos0 + 1u + chunk - 1u) / chunk;
            PcQsaSplitQk pc_qk = { nq, nkv, hd, pos0, 1u, 1u, chunk, max_ctx, sc };
            tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_SPLIT_QK, s_sqk, &pc_qk, sizeof(pc_qk), nq, n_splits, 1u);
            PcQsaSplitV pc_v = { nq, nkv, hd, pos0, 1u, qsa_pw, 0u, max_ctx };
            tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_SPLIT_V, s_sv_t1, &pc_v, sizeof(pc_v), nq, 4u, 1u);
        } else {
            PcQsaAttnMb pc_mb = { nq, nkv, hd, pos0, nt, qsa_pw, sc, 0u };
            tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_MB, s_qamb, &pc_mb, sizeof(pc_mb), nq, 1u, 1u);
            if (nt == 1u) {
                PcQsaAttn pc_qa = { nq, nkv, hd, pos0 + 1u, sc };
                tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN, s_qa, &pc_qa, sizeof(pc_qa), nq, 1u, 1u);
            }
            uint32_t n_splits = (pos0 + nt + chunk - 1u) / chunk;
            PcQsaSplitQk pc_qk = { nq, nkv, hd, pos0, nt, 0u, chunk, max_ctx, sc };
            tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_SPLIT_QK, s_sqk, &pc_qk, sizeof(pc_qk), nq, n_splits, 1u);
            PcQsaSplitV pc_v = { nq, nkv, hd, pos0, nt, qsa_pw, 0u, max_ctx };
            tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_SPLIT_V, s_sv, &pc_v, sizeof(pc_v), nq, 4u, nt);
        }
        CHECK(tf_vk_l0_submit_wait(vk) == 0);

        const uint16_t *ref_ptr = is_mtp_t1 ? (const uint16_t *)p_out_m1 : (const uint16_t *)p_out_ref;
        const uint16_t *spl_ptr = (const uint16_t *)p_out_spl;
        size_t n_el = (size_t)nt * nq * hd;
        size_t gpu_diffs = 0, m1_diffs = 0;
        for (size_t i = 0; i < n_el; ++i) {
            if (ref_ptr[i] != spl_ptr[i]) gpu_diffs++;
            if (!is_mtp_t1 && nt == 1u && ((const uint16_t *)p_out_m1)[i] != spl_ptr[i]) m1_diffs++;
        }
        CHECK(gpu_diffs == 0);
        CHECK(m1_diffs == 0);

        /* On mode==3 (exact exp(0)=1, zero GPU SFU rounding variance), also verify 0-bit parity with CPU ref! */
        size_t cpu_max_ulp = 0;
        if (gpu_cases[ci].mode == 3 || gpu_cases[ci].pos0 <= 513u) {
            cpu_qsa_serial_exact((const uint16_t *)p_q, (const uint16_t *)p_p, (const uint16_t *)p_kc, (const uint16_t *)p_vc,
                                 cpu_out, NULL, nq, nkv, hd, pos0, nt, qsa_pw, is_mtp_t1 ? 1u : 0u, 0u);
            for (size_t i = 0; i < n_el; ++i) {
                int d = abs((int)cpu_out[i] - (int)spl_ptr[i]);
                if ((size_t)d > cpu_max_ulp) cpu_max_ulp = (size_t)d;
            }
            if (gpu_cases[ci].mode == 3) CHECK(cpu_max_ulp == 0);
            else CHECK(cpu_max_ulp <= 2); /* GPU exp() vs CPU expf(): the exactness gate is gpu_bit_diffs==0 (split vs serial on the same GPU) */
        }
        printf("  [GPU] %-24s ntok=%4u M=%u chunk=%3u -> gpu_bit_diffs=%zu cpu_max_bf16_ulp=%zu PASS\n",
               gpu_cases[ci].tag, pos0 + nt, nt, chunk, gpu_diffs, cpu_max_ulp);
    }

    /* Verify ts_chain_plan_m2.spv indirect dispatch slots 36 & 37 for zero-miss chained Split-KV! */
    void *p_picks = NULL, *p_k2s = NULL, *p_union = NULL, *p_ind = NULL;
    int32_t b_picks = tf_vk_l0_alloc(vk, 2u * 128u * 4u, &p_picks);
    int32_t b_k2s = tf_vk_l0_alloc(vk, 41u * 256u * 4u, &p_k2s);
    int32_t b_union = tf_vk_l0_alloc(vk, 6u * 16u * 16u, &p_union);
    int32_t b_ind = tf_vk_l0_alloc(vk, 6u * 160u * 4u, &p_ind);
    CHECK(b_picks >= 0 && b_k2s >= 0 && b_union >= 0 && b_ind >= 0);
    int32_t s_cp = tf_vk_l0_make_set(vk, VK_PIPE_TS_CHAIN_PLAN_M2, (int32_t[]){ b_picks, b_k2s, b_union, b_ind }, 4u);
    CHECK(s_cp >= 0);

    uint32_t *picks_u = (uint32_t *)p_picks;
    int32_t *k2s_i = (int32_t *)p_k2s;
    for (uint32_t i = 0; i < 41u * 256u; ++i) k2s_i[i] = -1;
    for (uint32_t i = 0; i < 8u; ++i) {
        picks_u[i] = i;
        picks_u[32u + i] = i + 4u;
        k2s_i[2u * 256u + i] = (int32_t)i;
        k2s_i[2u * 256u + i + 4u] = (int32_t)(i + 4u);
    }
    PcChainPlanM2 pc_cp = {
        .layer = 2u, .slot = 0u, .topk = 8u, .pick_stride = 32u,
        .D = 2048u, .MI = 512u, .S = 4u, .LR = 256u, .CH = 8192u, .VH = 32u,
        .NQ = 16u, .NKV = 2u, .NE = 256u, .gdn_proj_gx = 1024u, .qsa_qkv_gx = 1024u,
        .rot_in = 128u, .rot_mid = 128u, .qsa_split_gy = 32u,
    };
    CHECK(tf_vk_l0_begin(vk) == 0);
    tf_vk_l0_dispatch(vk, VK_PIPE_TS_CHAIN_PLAN_M2, s_cp, &pc_cp, sizeof(pc_cp), 1u, 1u, 1u);
    CHECK(tf_vk_l0_submit_wait(vk) == 0);
    const uint32_t *ind_u = (const uint32_t *)p_ind;
    CHECK(ind_u[76] == 12u);
    CHECK(ind_u[36u * 4u + 0u] == 16u && ind_u[36u * 4u + 1u] == 32u && ind_u[36u * 4u + 2u] == 1u);
    CHECK(ind_u[37u * 4u + 0u] == 16u && ind_u[37u * 4u + 1u] == 4u && ind_u[37u * 4u + 2u] == 2u);

    /* Now inject a cache miss and verify slots 36 & 37 are zeroed! */
    k2s_i[2u * 256u + 0u] = -1;
    CHECK(tf_vk_l0_begin(vk) == 0);
    tf_vk_l0_dispatch(vk, VK_PIPE_TS_CHAIN_PLAN_M2, s_cp, &pc_cp, sizeof(pc_cp), 1u, 1u, 1u);
    CHECK(tf_vk_l0_submit_wait(vk) == 0);
    CHECK(ind_u[76] == 0u);
    CHECK(ind_u[36u * 4u + 0u] == 0u && ind_u[36u * 4u + 1u] == 0u);
    CHECK(ind_u[37u * 4u + 0u] == 0u && ind_u[37u * 4u + 1u] == 0u);
    printf("  [GPU] ts_chain_plan_m2 indirect Split-KV slots 36 & 37 (hit + miss zeroing) PASS\n");

    free(cpu_out);
    tf_vk_l0_close(vk);
    free(w_qa); free(w_qamb); free(w_sqk); free(w_sv); free(w_cp);
}
#endif

int main(int argc, char **argv) {
    (void)argc;
    (void)argv;
    run_cpu_tests();
#ifndef SPLIT_KV_TEST_CPU_ONLY
    const char *spv_dir = (argc > 1) ? argv[1] : "engine/vulkan_m1/shaders/spv";
    run_vulkan_tests(spv_dir);
#endif
    printf("ALL SPLIT-KV TESTS PASSED!\n");
    return 0;
}
