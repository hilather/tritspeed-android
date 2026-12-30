/*
 * Host bit-exactness & contract tests for T6 dispatch fusions (#11, #13, ts_chain_plan_m2):
 *   1. #11 hc_up_mix_q4_rot_m2 (256-thread WG simulator: G4==1 fast path & G4>1 loop path,
 *      sh_m0/sh_m1 SLM, sg64 & sg32 wave-separated exchange) vs independent baseline
 *      hc_up_mix_q4_m2 + ts_rot_bf16.
 *   2. #13 moe_ptq_fused_m2 (256-thread WG simulator: XV() bit-31 SLM tag, sh_h[1024],
 *      wht128_slm sg64 & sg32 with adversarial wave scheduling checking WAR-race freedom,
 *      wht_general_slm 256-thread strided butterfly, 4-SSBO buf_id in {0..3}, planes in {1,2},
 *      has=(1,1)/(1,0)/(0,1)/(0,0), MI in {256, 384, 512}) vs independent unfused
 *      moe_ptq_gate_up_m2 + ts_rot_f32 + moe_ptq_down_m2, plus deterministic
 *      moe_combine_shared_m2 buffer-then-reduce identity across split hit/miss orderings.
 *   3. ts_chain_plan_m2 full shader simulation across layer=5, layer=39, layer=40,
 *      flags in {0..3}, miss-abort zeroing, and multi-slot cascade abort.
 *
 * Build & run:
 *   gcc -O2 -Wall -Wextra -Werror tests/vk_dispatch_fusion_test.c -lm -o /tmp/vk_dispatch_fusion_test && /tmp/vk_dispatch_fusion_test
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t f2u(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static float u2f(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

static float bf(uint16_t bits) { return u2f((uint32_t)bits << 16u); }

static uint16_t to_bf16(float x) {
    uint32_t bits = f2u(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((bits >> 16u) | 0x40u);
    return (uint16_t)((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}

static float cut(float x) { return bf(to_bf16(x)); }

static float tf_sigmoid(float x) {
    float e = expf(-fabsf(x));
    return (x < 0.0f ? e : 1.0f) / (1.0f + e);
}

static float tf_silu(float x) {
    float e = expf(-fabsf(x));
    return (x < 0.0f ? x * e : x) / (1.0f + e);
}

static float unpack_half_lo(uint16_t h) {
    uint32_t s = ((uint32_t)h & 0x8000u) << 16u;
    uint32_t e = (h >> 10u) & 31u;
    uint32_t m = h & 1023u;
    if (e == 0u) {
        if (m == 0u) return u2f(s);
        while ((m & 1024u) == 0u) { m <<= 1u; e--; }
        m &= 1023u;
        return u2f(s | ((e + 113u) << 23u) | (m << 13u));
    }
    if (e == 31u) return u2f(s | 0x7f800000u | (m << 13u));
    return u2f(s | ((e + 112u) << 23u) | (m << 13u));
}

static uint32_t xorshift32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    *st = x;
    return x;
}

static float rand_f(uint32_t *st, float scale) {
    int32_t v = (int32_t)(xorshift32(st) & 0xFFFFu) - 32768;
    return ((float)v / 32768.0f) * scale;
}

static void xor_reduce16_arr(float v[16]) {
    float tmp[16];
    for (uint32_t m = 8u; m > 0u; m >>= 1u) {
        for (uint32_t i = 0u; i < 16u; ++i) tmp[i] = v[i] + v[i ^ m];
        memcpy(v, tmp, sizeof(tmp));
    }
}

static void xor_reduce32_arr(float v[32]) {
    float tmp[32];
    for (uint32_t m = 16u; m > 0u; m >>= 1u) {
        for (uint32_t i = 0u; i < 32u; ++i) tmp[i] = v[i] + v[i ^ m];
        memcpy(v, tmp, sizeof(tmp));
    }
}

/* ---------------- Independent reference: ts_rot_body.glsl ---------------- */
static void ref_ts_rot_block(const float *in, const int8_t *signs, float *out, uint32_t n, float inv_sqrt_n) {
    if (n == 128u) {
        float v0[64], v1[64], n0[64], n1[64];
        for (uint32_t t = 0; t < 64u; ++t) {
            v0[t] = in[t] * (float)signs[t];
            v1[t] = in[t + 64u] * (float)signs[t + 64u];
        }
        for (uint32_t h = 1u; h <= 32u; h <<= 1u) {
            for (uint32_t t = 0; t < 64u; ++t) {
                float sgn = ((t & h) == 0u) ? 1.0f : -1.0f;
                n0[t] = fmaf(sgn, v0[t], v0[t ^ h]);
                n1[t] = fmaf(sgn, v1[t], v1[t ^ h]);
            }
            memcpy(v0, n0, sizeof(v0));
            memcpy(v1, n1, sizeof(v1));
        }
        for (uint32_t t = 0; t < 64u; ++t) {
            out[t] = (v0[t] + v1[t]) * inv_sqrt_n;
            out[t + 64u] = (v0[t] - v1[t]) * inv_sqrt_n;
        }
        return;
    }
    float buf[512];
    for (uint32_t i = 0; i < n; ++i) buf[i] = in[i] * (float)signs[i];
    for (uint32_t h = 1u; h < n; h <<= 1u) {
        for (uint32_t p = 0; p < (n >> 1u); ++p) {
            uint32_t i = (p / h) * (h << 1u) + (p % h);
            float a = buf[i], b = buf[i + h];
            buf[i] = a + b;
            buf[i + h] = a - b;
        }
    }
    for (uint32_t i = 0; i < n; ++i) out[i] = buf[i] * inv_sqrt_n;
}

/* ---------------- Test 1: #11 hc_up_mix_q4_rot_m2 vs hc_up_mix_q4_m2 + ts_rot_bf16 ---------------- */
static void dot16_q4_m2(uint32_t w0, uint32_t w1, float sc, float bi,
                        float asum0, float asum1, float bsum0, float bsum1,
                        const float a[16], const float b[16], float *t, float *u) {
    float s0_0 = fmaf((float)(w0 >> 28u), a[7], fmaf((float)((w0 >> 24u) & 15u), a[6],
                 fmaf((float)((w0 >> 20u) & 15u), a[5], fmaf((float)((w0 >> 16u) & 15u), a[4],
                 fmaf((float)((w0 >> 12u) & 15u), a[3], fmaf((float)((w0 >> 8u) & 15u), a[2],
                 fmaf((float)((w0 >> 4u) & 15u), a[1], (float)(w0 & 15u) * a[0])))))));
    float s1_0 = fmaf((float)(w0 >> 28u), b[7], fmaf((float)((w0 >> 24u) & 15u), b[6],
                 fmaf((float)((w0 >> 20u) & 15u), b[5], fmaf((float)((w0 >> 16u) & 15u), b[4],
                 fmaf((float)((w0 >> 12u) & 15u), b[3], fmaf((float)((w0 >> 8u) & 15u), b[2],
                 fmaf((float)((w0 >> 4u) & 15u), b[1], (float)(w0 & 15u) * b[0])))))));
    float s0_1 = fmaf((float)(w1 >> 28u), a[15], fmaf((float)((w1 >> 24u) & 15u), a[14],
                 fmaf((float)((w1 >> 20u) & 15u), a[13], fmaf((float)((w1 >> 16u) & 15u), a[12],
                 fmaf((float)((w1 >> 12u) & 15u), a[11], fmaf((float)((w1 >> 8u) & 15u), a[10],
                 fmaf((float)((w1 >> 4u) & 15u), a[9], (float)(w1 & 15u) * a[8])))))));
    float s1_1 = fmaf((float)(w1 >> 28u), b[15], fmaf((float)((w1 >> 24u) & 15u), b[14],
                 fmaf((float)((w1 >> 20u) & 15u), b[13], fmaf((float)((w1 >> 16u) & 15u), b[12],
                 fmaf((float)((w1 >> 12u) & 15u), b[11], fmaf((float)((w1 >> 8u) & 15u), b[10],
                 fmaf((float)((w1 >> 4u) & 15u), b[9], (float)(w1 & 15u) * b[8])))))));
    *t += fmaf(s0_0, sc, bi * asum0);
    *t += fmaf(s0_1, sc, bi * asum1);
    *u += fmaf(s1_0, sc, bi * bsum0);
    *u += fmaf(s1_1, sc, bi * bsum1);
}

/* Baseline shader: hc_up_mix_q4_m2.comp (64 threads/WG, 4 elements/WG) */
static void ref_hc_up_mix_q4_m2(uint32_t D, uint32_t S, uint32_t K,
                                const uint16_t *low, const uint32_t *w16_pairs,
                                const uint16_t *sc, const uint16_t *bi, const uint16_t *normed,
                                uint16_t *mixed) {
    uint32_t K16 = K >> 4u, G = K >> 6u, G4 = K >> 8u, W = S * D;
    uint32_t n_wg = (D + 3u) / 4u;
    for (uint32_t wgx = 0; wgx < n_wg; ++wgx) {
        for (uint32_t sub = 0; sub < 4u; ++sub) {
            uint32_t j = wgx * 4u + sub;
            if (j >= D) continue;
            float t0_0[16] = {0}, t1_0[16] = {0}, t2_0[16] = {0}, t3_0[16] = {0};
            float t0_1[16] = {0}, t1_1[16] = {0}, t2_1[16] = {0}, t3_1[16] = {0};
            uint32_t r0 = j * 4u, r1 = r0 + 1u, r2 = r0 + 2u, r3 = r0 + 3u;
            for (uint32_t lane = 0; lane < 16u; ++lane) {
                uint32_t qg = lane >> 2u;
                for (uint32_t g4 = 0; g4 < G4; ++g4) {
                    uint32_t wi = (g4 << 4u) + lane;
                    uint32_t g = (g4 << 2u) + qg;
                    float a[16], b[16];
                    for (uint32_t q = 0; q < 16u; ++q) {
                        a[q] = bf(low[wi * 16u + q]);
                        b[q] = bf(low[K + wi * 16u + q]);
                    }
                    float asum0 = ((a[0]+a[1])+(a[2]+a[3]))+((a[4]+a[5])+(a[6]+a[7]));
                    float asum1 = ((a[8]+a[9])+(a[10]+a[11]))+((a[12]+a[13])+(a[14]+a[15]));
                    float bsum0 = ((b[0]+b[1])+(b[2]+b[3]))+((b[4]+b[5])+(b[6]+b[7]));
                    float bsum1 = ((b[8]+b[9])+(b[10]+b[11]))+((b[12]+b[13])+(b[14]+b[15]));
                    uint32_t i0 = (r0*K16+wi)*2u, i1 = (r1*K16+wi)*2u, i2 = (r2*K16+wi)*2u, i3 = (r3*K16+wi)*2u;
                    dot16_q4_m2(w16_pairs[i0], w16_pairs[i0+1], bf(sc[r0*G+g]), bf(bi[r0*G+g]), asum0, asum1, bsum0, bsum1, a, b, &t0_0[lane], &t0_1[lane]);
                    dot16_q4_m2(w16_pairs[i1], w16_pairs[i1+1], bf(sc[r1*G+g]), bf(bi[r1*G+g]), asum0, asum1, bsum0, bsum1, a, b, &t1_0[lane], &t1_1[lane]);
                    dot16_q4_m2(w16_pairs[i2], w16_pairs[i2+1], bf(sc[r2*G+g]), bf(bi[r2*G+g]), asum0, asum1, bsum0, bsum1, a, b, &t2_0[lane], &t2_1[lane]);
                    dot16_q4_m2(w16_pairs[i3], w16_pairs[i3+1], bf(sc[r3*G+g]), bf(bi[r3*G+g]), asum0, asum1, bsum0, bsum1, a, b, &t3_0[lane], &t3_1[lane]);
                }
            }
            xor_reduce16_arr(t0_0); xor_reduce16_arr(t1_0); xor_reduce16_arr(t2_0); xor_reduce16_arr(t3_0);
            xor_reduce16_arr(t0_1); xor_reduce16_arr(t1_1); xor_reduce16_arr(t2_1); xor_reduce16_arr(t3_1);
            float s0 = 0.0f;
            s0 += cut(cut(tf_sigmoid(bf(to_bf16(t0_0[0])))) * bf(normed[j]));
            s0 += cut(cut(tf_sigmoid(bf(to_bf16(t1_0[0])))) * bf(normed[D + j]));
            s0 += cut(cut(tf_sigmoid(bf(to_bf16(t2_0[0])))) * bf(normed[2u * D + j]));
            s0 += cut(cut(tf_sigmoid(bf(to_bf16(t3_0[0])))) * bf(normed[3u * D + j]));
            mixed[j] = to_bf16(s0 / (float)S);

            float s1 = 0.0f;
            s1 += cut(cut(tf_sigmoid(bf(to_bf16(t0_1[0])))) * bf(normed[W + j]));
            s1 += cut(cut(tf_sigmoid(bf(to_bf16(t1_1[0])))) * bf(normed[W + D + j]));
            s1 += cut(cut(tf_sigmoid(bf(to_bf16(t2_1[0])))) * bf(normed[W + 2u * D + j]));
            s1 += cut(cut(tf_sigmoid(bf(to_bf16(t3_1[0])))) * bf(normed[W + 3u * D + j]));
            mixed[D + j] = to_bf16(s1 / (float)S);
        }
    }
}

/* Faithful 256-thread WG simulator of hc_up_mix_q4_rot_m2.comp (explicit G4==1 fast path,
 * G4>1 general path, sh_m0/sh_m1 SLM, and sg64 vs sg32 Phase 2). */
static void sim_hc_up_mix_q4_rot_m2(uint32_t D, uint32_t S, uint32_t K, uint32_t sg_size,
                                    const uint16_t *low, const uint32_t *w16_pairs,
                                    const uint16_t *sc, const uint16_t *bi, const uint16_t *normed,
                                    const int8_t *signs, float inv_sqrt_128,
                                    uint16_t *mixed, float *ts_x) {
    uint32_t K16 = K >> 4u, G = K >> 6u, G4 = K >> 8u, W = S * D;
    for (uint32_t blk = 0; blk < D / 128u; ++blk) {
        uint32_t blk_base = blk * 128u;
        float sh_m0[128], sh_m1[128];
        memset(sh_m0, 0x7f, sizeof(sh_m0));
        memset(sh_m1, 0x7f, sizeof(sh_m1));

        /* Phase 1: 16 subgroups of 16 lanes, 8 iterations covering loc 0..127 */
        if (G4 == 1u) {
            /* Fast path: LOW8 loaded once per lane and reused across all 8 iterations */
            float a_reg[16][16], b_reg[16][16], asum0[16], asum1[16], bsum0[16], bsum1[16];
            for (uint32_t lane = 0; lane < 16u; ++lane) {
                for (uint32_t q = 0; q < 16u; ++q) {
                    a_reg[lane][q] = bf(low[lane * 16u + q]);
                    b_reg[lane][q] = bf(low[K + lane * 16u + q]);
                }
                asum0[lane] = ((a_reg[lane][0]+a_reg[lane][1])+(a_reg[lane][2]+a_reg[lane][3])) +
                              ((a_reg[lane][4]+a_reg[lane][5])+(a_reg[lane][6]+a_reg[lane][7]));
                asum1[lane] = ((a_reg[lane][8]+a_reg[lane][9])+(a_reg[lane][10]+a_reg[lane][11])) +
                              ((a_reg[lane][12]+a_reg[lane][13])+(a_reg[lane][14]+a_reg[lane][15]));
                bsum0[lane] = ((b_reg[lane][0]+b_reg[lane][1])+(b_reg[lane][2]+b_reg[lane][3])) +
                              ((b_reg[lane][4]+b_reg[lane][5])+(b_reg[lane][6]+b_reg[lane][7]));
                bsum1[lane] = ((b_reg[lane][8]+b_reg[lane][9])+(b_reg[lane][10]+b_reg[lane][11])) +
                              ((b_reg[lane][12]+b_reg[lane][13])+(b_reg[lane][14]+b_reg[lane][15]));
            }
            for (uint32_t it = 0; it < 8u; ++it) {
                for (uint32_t sub = 0; sub < 16u; ++sub) {
                    uint32_t loc = (it << 4u) + sub;
                    uint32_t j = blk_base + loc;
                    uint32_t r0 = j * 4u, r1 = r0 + 1u, r2 = r0 + 2u, r3 = r0 + 3u;
                    float t0_0[16]={0}, t1_0[16]={0}, t2_0[16]={0}, t3_0[16]={0};
                    float t0_1[16]={0}, t1_1[16]={0}, t2_1[16]={0}, t3_1[16]={0};
                    for (uint32_t lane = 0; lane < 16u; ++lane) {
                        uint32_t g = lane >> 2u;
                        uint32_t i0=(r0*K16+lane)*2u, i1=(r1*K16+lane)*2u, i2=(r2*K16+lane)*2u, i3=(r3*K16+lane)*2u;
                        dot16_q4_m2(w16_pairs[i0], w16_pairs[i0+1], bf(sc[r0*G+g]), bf(bi[r0*G+g]), asum0[lane], asum1[lane], bsum0[lane], bsum1[lane], a_reg[lane], b_reg[lane], &t0_0[lane], &t0_1[lane]);
                        dot16_q4_m2(w16_pairs[i1], w16_pairs[i1+1], bf(sc[r1*G+g]), bf(bi[r1*G+g]), asum0[lane], asum1[lane], bsum0[lane], bsum1[lane], a_reg[lane], b_reg[lane], &t1_0[lane], &t1_1[lane]);
                        dot16_q4_m2(w16_pairs[i2], w16_pairs[i2+1], bf(sc[r2*G+g]), bf(bi[r2*G+g]), asum0[lane], asum1[lane], bsum0[lane], bsum1[lane], a_reg[lane], b_reg[lane], &t2_0[lane], &t2_1[lane]);
                        dot16_q4_m2(w16_pairs[i3], w16_pairs[i3+1], bf(sc[r3*G+g]), bf(bi[r3*G+g]), asum0[lane], asum1[lane], bsum0[lane], bsum1[lane], a_reg[lane], b_reg[lane], &t3_0[lane], &t3_1[lane]);
                    }
                    xor_reduce16_arr(t0_0); xor_reduce16_arr(t1_0); xor_reduce16_arr(t2_0); xor_reduce16_arr(t3_0);
                    xor_reduce16_arr(t0_1); xor_reduce16_arr(t1_1); xor_reduce16_arr(t2_1); xor_reduce16_arr(t3_1);
                    float s0 = 0.0f;
                    s0 += cut(cut(tf_sigmoid(bf(to_bf16(t0_0[0])))) * bf(normed[j]));
                    s0 += cut(cut(tf_sigmoid(bf(to_bf16(t1_0[0])))) * bf(normed[D + j]));
                    s0 += cut(cut(tf_sigmoid(bf(to_bf16(t2_0[0])))) * bf(normed[2u * D + j]));
                    s0 += cut(cut(tf_sigmoid(bf(to_bf16(t3_0[0])))) * bf(normed[3u * D + j]));
                    uint16_t m0 = to_bf16(s0 / (float)S);
                    mixed[j] = m0; sh_m0[loc] = bf(m0);
                    float s1 = 0.0f;
                    s1 += cut(cut(tf_sigmoid(bf(to_bf16(t0_1[0])))) * bf(normed[W + j]));
                    s1 += cut(cut(tf_sigmoid(bf(to_bf16(t1_1[0])))) * bf(normed[W + D + j]));
                    s1 += cut(cut(tf_sigmoid(bf(to_bf16(t2_1[0])))) * bf(normed[W + 2u * D + j]));
                    s1 += cut(cut(tf_sigmoid(bf(to_bf16(t3_1[0])))) * bf(normed[W + 3u * D + j]));
                    uint16_t m1 = to_bf16(s1 / (float)S);
                    mixed[D + j] = m1; sh_m1[loc] = bf(m1);
                }
            }
        } else {
            for (uint32_t it = 0; it < 8u; ++it) {
                for (uint32_t sub = 0; sub < 16u; ++sub) {
                    uint32_t loc = (it << 4u) + sub;
                    uint32_t j = blk_base + loc;
                    uint32_t r0 = j * 4u, r1 = r0 + 1u, r2 = r0 + 2u, r3 = r0 + 3u;
                    float t0_0[16]={0}, t1_0[16]={0}, t2_0[16]={0}, t3_0[16]={0};
                    float t0_1[16]={0}, t1_1[16]={0}, t2_1[16]={0}, t3_1[16]={0};
                    for (uint32_t lane = 0; lane < 16u; ++lane) {
                        uint32_t qg = lane >> 2u;
                        for (uint32_t g4 = 0; g4 < G4; ++g4) {
                            uint32_t wi = (g4 << 4u) + lane;
                            uint32_t g = (g4 << 2u) + qg;
                            float a[16], b[16];
                            for (uint32_t q = 0; q < 16u; ++q) {
                                a[q] = bf(low[wi * 16u + q]);
                                b[q] = bf(low[K + wi * 16u + q]);
                            }
                            float asum0 = ((a[0]+a[1])+(a[2]+a[3]))+((a[4]+a[5])+(a[6]+a[7]));
                            float asum1 = ((a[8]+a[9])+(a[10]+a[11]))+((a[12]+a[13])+(a[14]+a[15]));
                            float bsum0 = ((b[0]+b[1])+(b[2]+b[3]))+((b[4]+b[5])+(b[6]+b[7]));
                            float bsum1 = ((b[8]+b[9])+(b[10]+b[11]))+((b[12]+b[13])+(b[14]+b[15]));
                            uint32_t i0=(r0*K16+wi)*2u, i1=(r1*K16+wi)*2u, i2=(r2*K16+wi)*2u, i3=(r3*K16+wi)*2u;
                            dot16_q4_m2(w16_pairs[i0], w16_pairs[i0+1], bf(sc[r0*G+g]), bf(bi[r0*G+g]), asum0, asum1, bsum0, bsum1, a, b, &t0_0[lane], &t0_1[lane]);
                            dot16_q4_m2(w16_pairs[i1], w16_pairs[i1+1], bf(sc[r1*G+g]), bf(bi[r1*G+g]), asum0, asum1, bsum0, bsum1, a, b, &t1_0[lane], &t1_1[lane]);
                            dot16_q4_m2(w16_pairs[i2], w16_pairs[i2+1], bf(sc[r2*G+g]), bf(bi[r2*G+g]), asum0, asum1, bsum0, bsum1, a, b, &t2_0[lane], &t2_1[lane]);
                            dot16_q4_m2(w16_pairs[i3], w16_pairs[i3+1], bf(sc[r3*G+g]), bf(bi[r3*G+g]), asum0, asum1, bsum0, bsum1, a, b, &t3_0[lane], &t3_1[lane]);
                        }
                    }
                    xor_reduce16_arr(t0_0); xor_reduce16_arr(t1_0); xor_reduce16_arr(t2_0); xor_reduce16_arr(t3_0);
                    xor_reduce16_arr(t0_1); xor_reduce16_arr(t1_1); xor_reduce16_arr(t2_1); xor_reduce16_arr(t3_1);
                    float s0 = 0.0f;
                    s0 += cut(cut(tf_sigmoid(bf(to_bf16(t0_0[0])))) * bf(normed[j]));
                    s0 += cut(cut(tf_sigmoid(bf(to_bf16(t1_0[0])))) * bf(normed[D + j]));
                    s0 += cut(cut(tf_sigmoid(bf(to_bf16(t2_0[0])))) * bf(normed[2u * D + j]));
                    s0 += cut(cut(tf_sigmoid(bf(to_bf16(t3_0[0])))) * bf(normed[3u * D + j]));
                    uint16_t m0 = to_bf16(s0 / (float)S);
                    mixed[j] = m0; sh_m0[loc] = bf(m0);
                    float s1 = 0.0f;
                    s1 += cut(cut(tf_sigmoid(bf(to_bf16(t0_1[0])))) * bf(normed[W + j]));
                    s1 += cut(cut(tf_sigmoid(bf(to_bf16(t1_1[0])))) * bf(normed[W + D + j]));
                    s1 += cut(cut(tf_sigmoid(bf(to_bf16(t2_1[0])))) * bf(normed[W + 2u * D + j]));
                    s1 += cut(cut(tf_sigmoid(bf(to_bf16(t3_1[0])))) * bf(normed[W + 3u * D + j]));
                    uint16_t m1 = to_bf16(s1 / (float)S);
                    mixed[D + j] = m1; sh_m1[loc] = bf(m1);
                }
            }
        }
        /* barrier() */
        /* Phase 2: 256 threads; tid 0..63 = tok0, tid 64..127 = tok1, tid 128..255 inactive */
        float v0[128], v1[128], n0[128], n1[128];
        for (uint32_t tid = 0; tid < 128u; ++tid) {
            uint32_t tok = tid >> 6u, lt = tid & 63u;
            v0[tid] = ((tok == 0u) ? sh_m0[lt] : sh_m1[lt]) * (float)signs[lt];
            v1[tid] = ((tok == 0u) ? sh_m0[lt + 64u] : sh_m1[lt + 64u]) * (float)signs[lt + 64u];
        }
        for (uint32_t h = 1u; h <= 16u; h <<= 1u) {
            for (uint32_t tid = 0; tid < 128u; ++tid) {
                uint32_t lt = tid & 63u;
                float sgn = ((lt & h) == 0u) ? 1.0f : -1.0f;
                n0[tid] = fmaf(sgn, v0[tid], v0[tid ^ h]);
                n1[tid] = fmaf(sgn, v1[tid], v1[tid ^ h]);
            }
            memcpy(v0, n0, sizeof(v0)); memcpy(v1, n1, sizeof(v1));
        }
        if (sg_size >= 64u) {
            for (uint32_t tid = 0; tid < 128u; ++tid) {
                uint32_t lt = tid & 63u;
                float sgn = ((lt & 32u) == 0u) ? 1.0f : -1.0f;
                n0[tid] = fmaf(sgn, v0[tid], v0[tid ^ 32u]);
                n1[tid] = fmaf(sgn, v1[tid], v1[tid ^ 32u]);
            }
            memcpy(v0, n0, sizeof(v0)); memcpy(v1, n1, sizeof(v1));
        } else {
            /* Explicit sg32 shared-memory exchange through sh_m0/sh_m1 */
            for (uint32_t tid = 0; tid < 128u; ++tid) {
                uint32_t tok = tid >> 6u, lt = tid & 63u;
                if (tok == 0u) { sh_m0[lt] = v0[tid]; sh_m0[lt + 64u] = v1[tid]; }
                else { sh_m1[lt] = v0[tid]; sh_m1[lt + 64u] = v1[tid]; }
            }
            /* barrier() */
            for (uint32_t tid = 0; tid < 128u; ++tid) {
                uint32_t tok = tid >> 6u, lt = tid & 63u, partner = lt ^ 32u;
                float sgn = ((lt & 32u) == 0u) ? 1.0f : -1.0f;
                float p0 = (tok == 0u) ? sh_m0[partner] : sh_m1[partner];
                float p1 = (tok == 0u) ? sh_m0[partner + 64u] : sh_m1[partner + 64u];
                v0[tid] = fmaf(sgn, v0[tid], p0);
                v1[tid] = fmaf(sgn, v1[tid], p1);
            }
        }
        for (uint32_t tid = 0; tid < 128u; ++tid) {
            uint32_t tok = tid >> 6u, lt = tid & 63u;
            uint32_t out_base = tok * D + blk_base;
            ts_x[out_base + lt] = (v0[tid] + v1[tid]) * inv_sqrt_128;
            ts_x[out_base + lt + 64u] = (v0[tid] - v1[tid]) * inv_sqrt_128;
        }
    }
}

static int test_hc_up_mix_rot(uint32_t D, uint32_t K, uint32_t sg_size, uint32_t seed) {
    uint32_t S = 4u, W = S * D, K16 = K >> 4u, G = K >> 6u;
    uint16_t *low = (uint16_t *)malloc(2u * K * sizeof(uint16_t));
    uint32_t *w16 = (uint32_t *)malloc(4u * D * K16 * 2u * sizeof(uint32_t));
    uint16_t *sc = (uint16_t *)malloc(4u * D * G * sizeof(uint16_t));
    uint16_t *bi = (uint16_t *)malloc(4u * D * G * sizeof(uint16_t));
    uint16_t *normed = (uint16_t *)malloc(2u * W * sizeof(uint16_t));
    int8_t signs[128];
    uint16_t *ref_mixed = (uint16_t *)calloc(2u * D, sizeof(uint16_t));
    uint16_t *fus_mixed = (uint16_t *)calloc(2u * D, sizeof(uint16_t));
    float *ref_rot = (float *)calloc(2u * D, sizeof(float));
    float *fus_rot = (float *)calloc(2u * D, sizeof(float));

    for (uint32_t i = 0; i < 2u * K; ++i) low[i] = to_bf16(rand_f(&seed, 1.5f));
    for (uint32_t i = 0; i < 4u * D * K16 * 2u; ++i) w16[i] = xorshift32(&seed);
    for (uint32_t i = 0; i < 4u * D * G; ++i) { sc[i] = to_bf16(rand_f(&seed, 0.2f)); bi[i] = to_bf16(rand_f(&seed, 0.1f)); }
    for (uint32_t i = 0; i < 2u * W; ++i) normed[i] = to_bf16(rand_f(&seed, 2.0f));
    for (uint32_t i = 0; i < 128u; ++i) signs[i] = (xorshift32(&seed) & 1u) ? 1 : -1;

    float inv_sqrt_128 = 1.0f / sqrtf(128.0f);
    ref_hc_up_mix_q4_m2(D, S, K, low, w16, sc, bi, normed, ref_mixed);
    for (uint32_t tok = 0; tok < 2u; ++tok) {
        for (uint32_t blk = 0; blk < D / 128u; ++blk) {
            float tmp[128];
            for (uint32_t i = 0; i < 128u; ++i) tmp[i] = bf(ref_mixed[tok * D + blk * 128u + i]);
            ref_ts_rot_block(tmp, signs, &ref_rot[tok * D + blk * 128u], 128u, inv_sqrt_128);
        }
    }
    sim_hc_up_mix_q4_rot_m2(D, S, K, sg_size, low, w16, sc, bi, normed, signs, inv_sqrt_128, fus_mixed, fus_rot);

    int errs = 0;
    for (uint32_t i = 0; i < 2u * D; ++i) {
        if (ref_mixed[i] != fus_mixed[i]) { errs++; break; }
        if (f2u(ref_rot[i]) != f2u(fus_rot[i])) { errs++; break; }
    }
    free(low); free(w16); free(sc); free(bi); free(normed);
    free(ref_mixed); free(fus_mixed); free(ref_rot); free(fus_rot);
    printf("[#11 hc_up_mix_q4_rot_m2] D=%u K=%u sg=%u: %s (diffs=%d)\n", D, K, sg_size, errs == 0 ? "PASS" : "FAIL", errs);
    return errs;
}

/* ---------------- Test 2: #13 moe_ptq_fused_m2 vs unfused gate_up + rot_mid + down ---------------- */
typedef struct { uint32_t word, emask, mpk; } LaneMap;

static LaneMap lane_map(uint32_t L) {
    static const uint32_t pow3[5] = { 1u, 3u, 9u, 27u, 81u };
    LaneMap m;
    uint32_t byte0, n0, n2;
    if (L < 20u) { byte0 = 4u * (L & 3u); n0 = L >> 2u; n2 = n0; }
    else if (L < 30u) { uint32_t j = L - 20u; byte0 = 16u + 4u * (j & 1u); n0 = j >> 1u; n2 = n0; }
    else { uint32_t j = L - 30u; byte0 = 24u; n0 = 2u * j; n2 = n0 + 1u; }
    m.word = byte0 >> 2u;
    if (L < 30u) { m.emask = 0x00FF00FFu; m.mpk = pow3[n0]; }
    else { m.emask = 0x000000FFu; m.mpk = pow3[n0] | (pow3[n2] << 16u); }
    return m;
}

static void lane_trits_swar(uint32_t wv, LaneMap m, float out[4]) {
    uint32_t pe = ((wv & m.emask) * m.mpk) & 0x00FF00FFu;
    uint32_t po = (((wv >> 8u) & m.emask) * m.mpk) & 0x00FF00FFu;
    uint32_t e = (pe + (pe << 1u)) >> 8u;
    uint32_t o = (po + (po << 1u)) >> 8u;
    out[0] = (float)(e & 3u);
    out[1] = (float)(o & 3u);
    out[2] = (float)(e >> 16u);
    out[3] = (float)(o >> 16u);
}

typedef struct {
    const float *global_x;
    const float *slm_h;
} XvCtx;

static void xv_load(const XvCtx *ctx, uint32_t idx, float out[4]) {
    const float *src;
    if ((idx & 0x80000000u) != 0u) {
        uint32_t o = (idx & 0x7fffffffu) << 2u;
        src = &ctx->slm_h[o];
    } else {
        src = &ctx->global_x[idx << 2u];
    }
    memcpy(out, src, 4u * sizeof(float));
}

static void rows4_dot_4buf(const uint32_t *const Wbufs[4], uint32_t buf_id,
                           const uint32_t row_w[4], uint32_t nb, uint32_t planes,
                           int two, const XvCtx *xv, uint32_t xa4, uint32_t xb4,
                           float out_ra[4], float out_rb[4]) {
    const uint32_t *W = Wbufs[buf_id & 3u];
    float ra_l[4][32], rb_l[4][32];
    memset(ra_l, 0, sizeof(ra_l));
    memset(rb_l, 0, sizeof(rb_l));
    uint32_t bw = 7u * planes;
    for (uint32_t lane = 0; lane < 32u; ++lane) {
        LaneMap m = lane_map(lane);
        for (uint32_t blk = 0; blk < nb; ++blk) {
            float xa[4], xb[4] = {0};
            xv_load(xv, xa4 + blk * 32u + lane, xa);
            if (two) xv_load(xv, xb4 + blk * 32u + lane, xb);
            float sa = (xa[0] + xa[1]) + (xa[2] + xa[3]);
            float sb = two ? ((xb[0] + xb[1]) + (xb[2] + xb[3])) : 0.0f;
            uint32_t bo = blk * bw;
            if (planes == 2u && two) {
                for (int r = 0; r < 4; ++r) {
                    uint32_t b = row_w[r] + bo;
                    float d1 = unpack_half_lo((uint16_t)(W[b + 13u] >> 16u));
                    float t1[4], t0[4], w[4];
                    lane_trits_swar(W[b + 7u + m.word], m, t1);
                    for (int q = 0; q < 4; ++q) w[q] = t1[q] * d1;
                    float d0 = unpack_half_lo((uint16_t)(W[b + 6u] >> 16u));
                    lane_trits_swar(W[b + m.word], m, t0);
                    for (int q = 0; q < 4; ++q) w[q] = fmaf(t0[q], d0, w[q]);
                    float ds = d0 + d1;
                    float ac = fmaf(-sa, ds, ra_l[r][lane]);
                    for (int q = 0; q < 4; ++q) ac = fmaf(w[q], xa[q], ac);
                    ra_l[r][lane] = ac;
                    float bc = fmaf(-sb, ds, rb_l[r][lane]);
                    for (int q = 0; q < 4; ++q) bc = fmaf(w[q], xb[q], bc);
                    rb_l[r][lane] = bc;
                }
            } else {
                for (uint32_t p = 0; p < planes; ++p) {
                    uint32_t po = bo + 7u * p;
                    for (int r = 0; r < 4; ++r) {
                        uint32_t b = row_w[r] + po;
                        float d = unpack_half_lo((uint16_t)(W[b + 6u] >> 16u));
                        float t[4];
                        lane_trits_swar(W[b + m.word], m, t);
                        float dota = t[0]*xa[0] + t[1]*xa[1] + t[2]*xa[2] + t[3]*xa[3];
                        ra_l[r][lane] = fmaf(dota - sa, d, ra_l[r][lane]);
                        if (two) {
                            float dotb = t[0]*xb[0] + t[1]*xb[1] + t[2]*xb[2] + t[3]*xb[3];
                            rb_l[r][lane] = fmaf(dotb - sb, d, rb_l[r][lane]);
                        }
                    }
                }
            }
        }
    }
    for (int r = 0; r < 4; ++r) {
        xor_reduce32_arr(ra_l[r]);
        out_ra[r] = ra_l[r][0];
        if (two) {
            xor_reduce32_arr(rb_l[r]);
            out_rb[r] = rb_l[r][0];
        } else {
            out_rb[r] = out_ra[r];
        }
    }
}

/* Faithful simulator of wht128_slm in moe_ptq_fused_m2.comp, with explicit sg32 wave-order check!
 * When sg_size==32 and include_war_barrier==0, Wave 0 runs to completion (overwriting sh_h) before
 * Wave 1 reads sh_h, reproducing the WAR race that existed before the barrier fix. */
static void sim_wht128_slm(float sh_h[1024], uint32_t vec_base, uint32_t n,
                           const int8_t *signs_mid, float inv_sqrt_mid,
                           uint32_t sg_size, int include_war_barrier) {
    float v0[256] = {0}, v1[256] = {0}, n0[256] = {0}, n1[256] = {0};
    int act[256];
    for (uint32_t tid = 0; tid < 256u; ++tid) {
        uint32_t b_off = (tid >> 6u) * 128u;
        uint32_t lt = tid & 63u;
        act[tid] = (b_off < n);
        if (act[tid]) {
            v0[tid] = sh_h[vec_base + b_off + lt] * (float)signs_mid[lt];
            v1[tid] = sh_h[vec_base + b_off + lt + 64u] * (float)signs_mid[lt + 64u];
        }
    }
    for (uint32_t h = 1u; h <= 16u; h <<= 1u) {
        for (uint32_t tid = 0; tid < 256u; ++tid) {
            if (!act[tid]) continue;
            uint32_t lt = tid & 63u;
            float sgn = ((lt & h) == 0u) ? 1.0f : -1.0f;
            n0[tid] = fmaf(sgn, v0[tid], v0[tid ^ h]);
            n1[tid] = fmaf(sgn, v1[tid], v1[tid ^ h]);
        }
        memcpy(v0, n0, sizeof(v0)); memcpy(v1, n1, sizeof(v1));
    }
    if (sg_size >= 64u) {
        for (uint32_t tid = 0; tid < 256u; ++tid) {
            if (!act[tid]) continue;
            uint32_t lt = tid & 63u;
            float sgn = ((lt & 32u) == 0u) ? 1.0f : -1.0f;
            n0[tid] = fmaf(sgn, v0[tid], v0[tid ^ 32u]);
            n1[tid] = fmaf(sgn, v1[tid], v1[tid ^ 32u]);
        }
        memcpy(v0, n0, sizeof(v0)); memcpy(v1, n1, sizeof(v1));
        for (uint32_t tid = 0; tid < 256u; ++tid) {
            if (!act[tid]) continue;
            uint32_t b_off = (tid >> 6u) * 128u, lt = tid & 63u;
            sh_h[vec_base + b_off + lt] = (v0[tid] + v1[tid]) * inv_sqrt_mid;
            sh_h[vec_base + b_off + lt + 64u] = (v0[tid] - v1[tid]) * inv_sqrt_mid;
        }
    } else {
        for (uint32_t tid = 0; tid < 256u; ++tid) {
            if (!act[tid]) continue;
            uint32_t b_off = (tid >> 6u) * 128u, lt = tid & 63u;
            sh_h[vec_base + b_off + lt] = v0[tid];
            sh_h[vec_base + b_off + lt + 64u] = v1[tid];
        }
        /* barrier() #1 */
        if (include_war_barrier) {
            /* All 8 sg32 waves read partners before barrier() #2 */
            for (uint32_t tid = 0; tid < 256u; ++tid) {
                if (!act[tid]) continue;
                uint32_t b_off = (tid >> 6u) * 128u, lt = tid & 63u, partner = lt ^ 32u;
                float sgn = ((lt & 32u) == 0u) ? 1.0f : -1.0f;
                v0[tid] = fmaf(sgn, v0[tid], sh_h[vec_base + b_off + partner]);
                v1[tid] = fmaf(sgn, v1[tid], sh_h[vec_base + b_off + partner + 64u]);
            }
            /* barrier() #2 (the fix in moe_ptq_fused_m2.comp!) */
            for (uint32_t tid = 0; tid < 256u; ++tid) {
                if (!act[tid]) continue;
                uint32_t b_off = (tid >> 6u) * 128u, lt = tid & 63u;
                sh_h[vec_base + b_off + lt] = (v0[tid] + v1[tid]) * inv_sqrt_mid;
                sh_h[vec_base + b_off + lt + 64u] = (v0[tid] - v1[tid]) * inv_sqrt_mid;
            }
        } else {
            /* Adversarial wave schedule without barrier #2: even sg32 waves complete & overwrite sh_h before odd waves read! */
            for (uint32_t w = 0; w < 8u; ++w) {
                for (uint32_t l = 0; l < 32u; ++l) {
                    uint32_t tid = w * 32u + l;
                    if (!act[tid]) continue;
                    uint32_t b_off = (tid >> 6u) * 128u, lt = tid & 63u, partner = lt ^ 32u;
                    float sgn = ((lt & 32u) == 0u) ? 1.0f : -1.0f;
                    v0[tid] = fmaf(sgn, v0[tid], sh_h[vec_base + b_off + partner]);
                    v1[tid] = fmaf(sgn, v1[tid], sh_h[vec_base + b_off + partner + 64u]);
                    sh_h[vec_base + b_off + lt] = (v0[tid] + v1[tid]) * inv_sqrt_mid;
                    sh_h[vec_base + b_off + lt + 64u] = (v0[tid] - v1[tid]) * inv_sqrt_mid;
                }
            }
        }
    }
}

/* Faithful simulator of wht_general_slm in moe_ptq_fused_m2.comp (256-thread strided gp butterfly). */
static void sim_wht_general_slm(float sh_h[1024], uint32_t vec_base, uint32_t n, uint32_t rot_n,
                                const int8_t *signs_mid, float inv_sqrt_mid) {
    uint32_t rmask = rot_n - 1u;
    for (uint32_t tid = 0; tid < 256u; ++tid) {
        for (uint32_t i = tid; i < n; i += 256u) {
            sh_h[vec_base + i] = sh_h[vec_base + i] * (float)signs_mid[i & rmask];
        }
    }
    uint32_t n_blocks = n / rot_n;
    uint32_t half_n = rot_n >> 1u;
    uint32_t total_pairs = n_blocks * half_n;
    for (uint32_t h = 1u; h < rot_n; h <<= 1u) {
        for (uint32_t tid = 0; tid < 256u; ++tid) {
            for (uint32_t gp = tid; gp < total_pairs; gp += 256u) {
                uint32_t blk = gp / half_n;
                uint32_t p = gp - blk * half_n;
                uint32_t i = vec_base + blk * rot_n + (p / h) * (h << 1u) + (p % h);
                float a = sh_h[i], b = sh_h[i + h];
                sh_h[i] = a + b;
                sh_h[i + h] = a - b;
            }
        }
    }
    for (uint32_t tid = 0; tid < 256u; ++tid) {
        for (uint32_t i = tid; i < n; i += 256u) {
            sh_h[vec_base + i] = sh_h[vec_base + i] * inv_sqrt_mid;
        }
    }
}

typedef struct { uint32_t slot, s0, s1, pad; } UnionEnt;

static void sim_moe_ptq_fused_m2(const float *X, const uint32_t *const Wbufs[4],
                                 const UnionEnt *union_arr, uint32_t n_uniq,
                                 const uint32_t *sinfo, const int8_t *signs_mid,
                                 uint32_t topk, uint32_t d_ff, uint32_t d_model,
                                 uint32_t rot_mid, float inv_sqrt_mid, uint32_t sg_size,
                                 int include_war_barrier, uint16_t *YS) {
    for (uint32_t u = 0; u < n_uniq; ++u) {
        UnionEnt ent = union_arr[u];
        int has0 = (ent.s0 != 0xffffffffu);
        int has1 = (ent.s1 != 0xffffffffu);
        if (!has0 && !has1) continue;
        int two = has0 && has1;

        uint32_t info = sinfo[ent.slot];
        uint32_t buf_id = (((info >> 29u) & 1u) << 1u) | ((info >> 31u) & 1u);
        uint32_t planes = ((info >> 30u) & 1u) + 1u;
        uint32_t base = info & 0x1fffffffu;

        float sh_h[1024];
        memset(sh_h, 0x7f, sizeof(sh_h));
        XvCtx xv = { X, sh_h };

        uint32_t nb_in = d_model >> 7u;
        uint32_t row_words_gu = nb_in * 7u * planes;
        uint32_t xb4_in = has1 ? (d_model >> 2u) : 0u;
        uint32_t xa4_in = has0 ? 0u : xb4_in;

        for (uint32_t hw = 0; hw < 8u; ++hw) {
            for (uint32_t c0 = hw * 2u; c0 < d_ff; c0 += 16u) {
                uint32_t c1 = (c0 + 1u < d_ff) ? (c0 + 1u) : (d_ff - 1u);
                uint32_t rw[4] = { base + c0 * row_words_gu, base + c1 * row_words_gu,
                                   base + (d_ff + c0) * row_words_gu, base + (d_ff + c1) * row_words_gu };
                float ra[4], rb[4];
                rows4_dot_4buf(Wbufs, buf_id, rw, nb_in, planes, two, &xv, xa4_in, xb4_in, ra, rb);
                if (has0) {
                    sh_h[c0] = tf_silu(ra[0]) * ra[2];
                    if (c0 + 1u < d_ff) sh_h[c1] = tf_silu(ra[1]) * ra[3];
                }
                if (has1) {
                    sh_h[d_ff + c0] = tf_silu(rb[0]) * rb[2];
                    if (c0 + 1u < d_ff) sh_h[d_ff + c1] = tf_silu(rb[1]) * rb[3];
                }
            }
        }

        if (rot_mid == 128u) {
            if (has0) sim_wht128_slm(sh_h, 0u, d_ff, signs_mid, inv_sqrt_mid, sg_size, include_war_barrier);
            if (has1) sim_wht128_slm(sh_h, d_ff, d_ff, signs_mid, inv_sqrt_mid, sg_size, include_war_barrier);
        } else if (rot_mid > 1u) {
            if (has0) sim_wht_general_slm(sh_h, 0u, d_ff, rot_mid, signs_mid, inv_sqrt_mid);
            if (has1) sim_wht_general_slm(sh_h, d_ff, d_ff, rot_mid, signs_mid, inv_sqrt_mid);
        }

        uint32_t nb_mid = d_ff >> 7u;
        uint32_t down_base = base + 2u * d_ff * row_words_gu;
        uint32_t row_words_dn = nb_mid * 7u * planes;
        uint32_t r0 = ent.s0;
        uint32_t r1 = topk + ent.s1;
        uint32_t xb4_mid = 0x80000000u | (has1 ? (d_ff >> 2u) : 0u);
        uint32_t xa4_mid = has0 ? 0x80000000u : xb4_mid;

        for (uint32_t hw = 0; hw < 8u; ++hw) {
            for (uint32_t c0 = hw * 4u; c0 < d_model; c0 += 32u) {
                uint32_t rw[4];
                for (uint32_t q = 0; q < 4u; ++q) {
                    uint32_t cc = (c0 + q < d_model) ? (c0 + q) : (d_model - 1u);
                    rw[q] = down_base + cc * row_words_dn;
                }
                float ra[4], rb[4];
                rows4_dot_4buf(Wbufs, buf_id, rw, nb_mid, planes, two, &xv, xa4_mid, xb4_mid, ra, rb);
                if (has0) {
                    for (uint32_t q = 0; q < 4u; ++q) {
                        if (c0 + q < d_model) YS[r0 * d_model + c0 + q] = to_bf16(ra[q]);
                    }
                }
                if (has1) {
                    for (uint32_t q = 0; q < 4u; ++q) {
                        if (c0 + q < d_model) YS[r1 * d_model + c0 + q] = to_bf16(rb[q]);
                    }
                }
            }
        }
    }
}

/* Baseline unfused pipeline: moe_ptq_gate_up_m2 -> ts_rot_f32 -> moe_ptq_down_m2 */
static void ref_moe_ptq_unfused_m2(const float *X, const uint32_t *const Wbufs[4],
                                   const UnionEnt *union_arr, uint32_t n_uniq,
                                   const uint32_t *sinfo, const int8_t *signs_mid,
                                   uint32_t topk, uint32_t d_ff, uint32_t d_model,
                                   uint32_t rot_mid, float inv_sqrt_mid, uint16_t *YS) {
    float *H = (float *)calloc(2u * topk * d_ff, sizeof(float));
    float *HR = (float *)calloc(2u * topk * d_ff, sizeof(float));
    XvCtx xv_in = { X, NULL };
    XvCtx xv_hr = { HR, NULL };

    for (uint32_t u = 0; u < n_uniq; ++u) {
        UnionEnt ent = union_arr[u];
        int has0 = (ent.s0 != 0xffffffffu), has1 = (ent.s1 != 0xffffffffu);
        if (!has0 && !has1) continue;
        int two = has0 && has1;
        uint32_t info = sinfo[ent.slot];
        uint32_t buf_id = (((info >> 29u) & 1u) << 1u) | ((info >> 31u) & 1u);
        uint32_t planes = ((info >> 30u) & 1u) + 1u;
        uint32_t base = info & 0x1fffffffu;
        uint32_t nb = d_model >> 7u, rw_gu = nb * 7u * planes;
        uint32_t xb4 = has1 ? (d_model >> 2u) : 0u, xa4 = has0 ? 0u : xb4;
        for (uint32_t c0 = 0; c0 < d_ff; c0 += 2u) {
            uint32_t c1 = (c0 + 1u < d_ff) ? (c0 + 1u) : (d_ff - 1u);
            uint32_t rw[4] = { base + c0*rw_gu, base + c1*rw_gu, base + (d_ff+c0)*rw_gu, base + (d_ff+c1)*rw_gu };
            float ra[4], rb[4];
            rows4_dot_4buf(Wbufs, buf_id, rw, nb, planes, two, &xv_in, xa4, xb4, ra, rb);
            if (has0) { H[ent.s0*d_ff + c0] = tf_silu(ra[0])*ra[2]; if (c0+1u<d_ff) H[ent.s0*d_ff + c1] = tf_silu(ra[1])*ra[3]; }
            if (has1) { H[(topk+ent.s1)*d_ff + c0] = tf_silu(rb[0])*rb[2]; if (c0+1u<d_ff) H[(topk+ent.s1)*d_ff + c1] = tf_silu(rb[1])*rb[3]; }
        }
    }
    for (uint32_t v = 0; v < 2u * topk; ++v) {
        for (uint32_t blk = 0; blk < d_ff / rot_mid; ++blk) {
            ref_ts_rot_block(&H[v * d_ff + blk * rot_mid], signs_mid, &HR[v * d_ff + blk * rot_mid], rot_mid, inv_sqrt_mid);
        }
    }
    for (uint32_t u = 0; u < n_uniq; ++u) {
        UnionEnt ent = union_arr[u];
        int has0 = (ent.s0 != 0xffffffffu), has1 = (ent.s1 != 0xffffffffu);
        if (!has0 && !has1) continue;
        int two = has0 && has1;
        uint32_t info = sinfo[ent.slot];
        uint32_t buf_id = (((info >> 29u) & 1u) << 1u) | ((info >> 31u) & 1u);
        uint32_t planes = ((info >> 30u) & 1u) + 1u;
        uint32_t base = (info & 0x1fffffffu) + 2u * d_ff * (d_model >> 7u) * 7u * planes;
        uint32_t nb = d_ff >> 7u, rw_dn = nb * 7u * planes;
        uint32_t r0 = ent.s0, r1 = topk + ent.s1;
        uint32_t xb4 = has1 ? (r1 * d_ff) >> 2u : 0u;
        uint32_t xa4 = has0 ? (r0 * d_ff) >> 2u : xb4;
        for (uint32_t c0 = 0; c0 < d_model; c0 += 4u) {
            uint32_t rw[4];
            for (uint32_t q = 0; q < 4u; ++q) {
                uint32_t cc = (c0 + q < d_model) ? (c0 + q) : (d_model - 1u);
                rw[q] = base + cc * rw_dn;
            }
            float ra[4], rb[4];
            rows4_dot_4buf(Wbufs, buf_id, rw, nb, planes, two, &xv_hr, xa4, xb4, ra, rb);
            if (has0) for (uint32_t q = 0; q < 4u; ++q) if (c0+q < d_model) YS[r0*d_model + c0 + q] = to_bf16(ra[q]);
            if (has1) for (uint32_t q = 0; q < 4u; ++q) if (c0+q < d_model) YS[r1*d_model + c0 + q] = to_bf16(rb[q]);
        }
    }
    free(H); free(HR);
}

static uint32_t pack_rand_ternary_word(uint32_t *seed) {
    uint32_t w = 0;
    for (int b = 0; b < 4; ++b) w |= (xorshift32(seed) % 243u) << (b * 8);
    return w;
}

static void fill_expert(uint32_t *dst, uint32_t d_model, uint32_t d_ff, uint32_t planes, uint32_t *seed) {
    uint32_t nb_in = d_model >> 7u, nb_mid = d_ff >> 7u;
    uint32_t rw_gu = nb_in * 7u * planes, rw_dn = nb_mid * 7u * planes;
    uint32_t gu_words = 2u * d_ff * rw_gu;
    for (uint32_t row = 0; row < 2u * d_ff; ++row) {
        for (uint32_t blk = 0; blk < nb_in; ++blk) {
            for (uint32_t p = 0; p < planes; ++p) {
                uint32_t b = row * rw_gu + (blk * planes + p) * 7u;
                for (int i = 0; i < 6; ++i) dst[b + i] = pack_rand_ternary_word(seed);
                uint32_t lo = (xorshift32(seed) % 243u) | ((xorshift32(seed) % 243u) << 8u);
                uint32_t sc_h = 0x2c00u + (xorshift32(seed) & 0x07ffu);
                dst[b + 6] = lo | (sc_h << 16u);
            }
        }
    }
    for (uint32_t row = 0; row < d_model; ++row) {
        for (uint32_t blk = 0; blk < nb_mid; ++blk) {
            for (uint32_t p = 0; p < planes; ++p) {
                uint32_t b = gu_words + row * rw_dn + (blk * planes + p) * 7u;
                for (int i = 0; i < 6; ++i) dst[b + i] = pack_rand_ternary_word(seed);
                uint32_t lo = (xorshift32(seed) % 243u) | ((xorshift32(seed) % 243u) << 8u);
                uint32_t sc_h = 0x2c00u + (xorshift32(seed) & 0x07ffu);
                dst[b + 6] = lo | (sc_h << 16u);
            }
        }
    }
}

static uint32_t encode_sinfo(uint32_t base, uint32_t planes, uint32_t buf_id) {
    uint32_t b29 = (buf_id >> 1u) & 1u;
    uint32_t b31 = buf_id & 1u;
    uint32_t b30 = (planes == 2u) ? 1u : 0u;
    return (base & 0x1fffffffu) | (b29 << 29u) | (b30 << 30u) | (b31 << 31u);
}

static int test_moe_fused_case(uint32_t d_model, uint32_t d_ff, uint32_t rot_mid,
                               uint32_t planes, uint32_t buf_id, uint32_t sg_size,
                               int has0, int has1, uint32_t seed) {
    uint32_t topk = 8u;
    uint32_t exp_words = (2u * d_ff * (d_model >> 7u) + d_model * (d_ff >> 7u)) * 7u * planes;
    uint32_t pad_off = 37u; /* non-zero base offset to test base arithmetic */
    uint32_t *Warr[4];
    for (int b = 0; b < 4; ++b) {
        Warr[b] = (uint32_t *)calloc(pad_off + exp_words, sizeof(uint32_t));
        if ((uint32_t)b == buf_id) fill_expert(Warr[b] + pad_off, d_model, d_ff, planes, &seed);
    }
    const uint32_t *Wconst[4] = { Warr[0], Warr[1], Warr[2], Warr[3] };
    uint32_t sinfo[4] = {0};
    sinfo[2] = encode_sinfo(pad_off, planes, buf_id);

    float *X = (float *)malloc(2u * d_model * sizeof(float));
    for (uint32_t i = 0; i < 2u * d_model; ++i) X[i] = rand_f(&seed, 1.5f);
    int8_t signs_mid[512];
    for (uint32_t i = 0; i < rot_mid; ++i) signs_mid[i] = (xorshift32(&seed) & 1u) ? 1 : -1;
    float inv_sqrt_mid = 1.0f / sqrtf((float)rot_mid);

    UnionEnt ent = { 2u, has0 ? 3u : 0xffffffffu, has1 ? 5u : 0xffffffffu, 0u };
    uint16_t *ref_ys = (uint16_t *)malloc(2u * topk * d_model * sizeof(uint16_t));
    uint16_t *fus_ys = (uint16_t *)malloc(2u * topk * d_model * sizeof(uint16_t));
    memset(ref_ys, 0x5a, 2u * topk * d_model * sizeof(uint16_t));
    memset(fus_ys, 0x5a, 2u * topk * d_model * sizeof(uint16_t));

    ref_moe_ptq_unfused_m2(X, Wconst, &ent, 1u, sinfo, signs_mid, topk, d_ff, d_model, rot_mid, inv_sqrt_mid, ref_ys);
    sim_moe_ptq_fused_m2(X, Wconst, &ent, 1u, sinfo, signs_mid, topk, d_ff, d_model, rot_mid, inv_sqrt_mid, sg_size, 1, fus_ys);

    int errs = 0;
    for (uint32_t i = 0; i < 2u * topk * d_model; ++i) {
        if (ref_ys[i] != fus_ys[i]) { errs++; break; }
    }

    /* Negative regression check: verify that omitting barrier #2 in sg32 wht128_slm actually triggers a WAR mismatch! */
    if (rot_mid == 128u && sg_size == 32u && (has0 || has1)) {
        uint16_t *racy_ys = (uint16_t *)malloc(2u * topk * d_model * sizeof(uint16_t));
        memset(racy_ys, 0x5a, 2u * topk * d_model * sizeof(uint16_t));
        sim_moe_ptq_fused_m2(X, Wconst, &ent, 1u, sinfo, signs_mid, topk, d_ff, d_model, rot_mid, inv_sqrt_mid, 32u, 0, racy_ys);
        int racy_diffs = 0;
        for (uint32_t i = 0; i < 2u * topk * d_model; ++i) if (ref_ys[i] != racy_ys[i]) racy_diffs++;
        if (racy_diffs == 0) {
            printf("  ERROR: sg32 WAR-race negative check unexpectedly matched!\n");
            errs++;
        }
        free(racy_ys);
    }

    for (int b = 0; b < 4; ++b) free(Warr[b]);
    free(X); free(ref_ys); free(fus_ys);
    printf("[#13 moe_ptq_fused_m2] D=%u MI=%u rot=%u p=%u buf=%u sg=%u has=(%d,%d): %s (diffs=%d)\n",
           d_model, d_ff, rot_mid, planes, buf_id, sg_size, has0, has1, errs == 0 ? "PASS" : "FAIL", errs);
    return errs;
}

/* Deterministic moe_combine_shared_m2 check across split hit/miss + fused/unfused combinations */
static int test_moe_combine_determinism(uint32_t seed) {
    const uint32_t D = 512u, MI = 512u, TK = 8u, rot_mid = 128u;
    const uint32_t n_exp = 10u; /* 10 unique experts across 2 tokens */
    uint32_t exp_w2 = (2u * MI * (D >> 7u) + D * (MI >> 7u)) * 7u * 2u;
    uint32_t *Warr[4];
    for (int b = 0; b < 4; ++b) Warr[b] = (uint32_t *)calloc(3u * exp_w2, sizeof(uint32_t));
    const uint32_t *Wconst[4] = { Warr[0], Warr[1], Warr[2], Warr[3] };
    uint32_t sinfo[10];
    for (uint32_t e = 0; e < n_exp; ++e) {
        uint32_t b = e & 3u, slot_in_b = e >> 2u, planes = (b == 2u) ? 1u : 2u;
        uint32_t base = slot_in_b * exp_w2;
        fill_expert(Warr[b] + base, D, MI, planes, &seed);
        sinfo[e] = encode_sinfo(base, planes, b);
    }
    /* Token 0 picks experts 0..7, Token 1 picks experts 2..9 (6 shared, 2 tok0-only, 2 tok1-only) */
    UnionEnt full_u[10];
    for (uint32_t e = 0; e < 10u; ++e) {
        full_u[e].slot = e;
        full_u[e].s0 = (e < 8u) ? e : 0xffffffffu;
        full_u[e].s1 = (e >= 2u) ? (e - 2u) : 0xffffffffu;
        full_u[e].pad = 0u;
    }
    /* Split into hits (even indices, reversed order) and misses (odd indices) */
    UnionEnt hit_u[5] = { full_u[8], full_u[6], full_u[4], full_u[2], full_u[0] };
    UnionEnt miss_u[5] = { full_u[1], full_u[3], full_u[5], full_u[7], full_u[9] };

    float *X = (float *)malloc(2u * D * sizeof(float));
    for (uint32_t i = 0; i < 2u * D; ++i) X[i] = rand_f(&seed, 1.5f);
    int8_t signs_mid[128];
    for (uint32_t i = 0; i < 128u; ++i) signs_mid[i] = (xorshift32(&seed) & 1u) ? 1 : -1;
    float wts[16];
    for (uint32_t i = 0; i < 16u; ++i) wts[i] = 0.05f + 0.02f * (float)(i & 7u);
    uint16_t *sh_out = (uint16_t *)malloc(2u * D * sizeof(uint16_t));
    for (uint32_t i = 0; i < 2u * D; ++i) sh_out[i] = to_bf16(rand_f(&seed, 0.5f));
    float inv_sqrt_mid = 1.0f / sqrtf(128.0f);

    uint16_t *ys_ref = (uint16_t *)calloc(2u * TK * D, sizeof(uint16_t));
    uint16_t *ys_split = (uint16_t *)calloc(2u * TK * D, sizeof(uint16_t));
    ref_moe_ptq_unfused_m2(X, Wconst, full_u, 10u, sinfo, signs_mid, TK, MI, D, rot_mid, inv_sqrt_mid, ys_ref);
    /* Hit batch fused (sg64), miss batch unfused — exercises FUSE_MOE_MIN_UNIQ split composition */
    sim_moe_ptq_fused_m2(X, Wconst, hit_u, 5u, sinfo, signs_mid, TK, MI, D, rot_mid, inv_sqrt_mid, 64u, 1, ys_split);
    ref_moe_ptq_unfused_m2(X, Wconst, miss_u, 5u, sinfo, signs_mid, TK, MI, D, rot_mid, inv_sqrt_mid, ys_split);

    /* Deterministic buffer-then-reduce moe_combine_shared_m2 */
    int errs = 0;
    for (uint32_t tok = 0; tok < 2u; ++tok) {
        for (uint32_t j = 0; j < D; ++j) {
            float a = bf(sh_out[tok * D + j]), b = a;
            for (uint32_t k = 0; k < TK; ++k) {
                a += wts[tok * TK + k] * bf(ys_ref[(tok * TK + k) * D + j]);
                b += wts[tok * TK + k] * bf(ys_split[(tok * TK + k) * D + j]);
            }
            if (to_bf16(a) != to_bf16(b)) { errs++; break; }
        }
    }
    for (int b = 0; b < 4; ++b) free(Warr[b]);
    free(X); free(sh_out); free(ys_ref); free(ys_split);
    printf("[#13 moe_combine_shared_m2 split hit-fused/miss-unfused determinism]: %s (diffs=%d)\n",
           errs == 0 ? "PASS" : "FAIL", errs);
    return errs;
}

/* ---------------- Test 3: Full ts_chain_plan_m2.comp simulation ---------------- */
static void set_ind_u32(uint32_t *IND, uint32_t base, uint32_t idx, uint32_t gx, uint32_t gy, uint32_t gz) {
    uint32_t o = base + idx * 4u;
    IND[o + 0u] = gx; IND[o + 1u] = gy; IND[o + 2u] = gz; IND[o + 3u] = 0u;
}

static void sim_ts_chain_plan_m2(uint32_t layer, uint32_t slot, uint32_t flags,
                                 const uint32_t *PICKS, const int32_t *K2S,
                                 UnionEnt *UNION, uint32_t *IND) {
    const uint32_t topk = 8u, pick_stride = 16u, D = 2048u, MI = 512u, S = 4u, LR = 256u;
    const uint32_t CH = 8192u, VH = 32u, NQ = 16u, NKV = 2u, NE = 256u;
    const uint32_t gdn_proj_gx = 1544u, qsa_qkv_gx = 640u, rot_in = 128u, rot_mid = 128u;
    uint32_t base = slot * 128u;
    int ok = 1;
    if (slot > 0u && IND[(slot - 1u) * 128u + 76u] == 0u) ok = 0;

    uint32_t eids[16], s0s[16], s1s[16], pslots[16], n_uniq = 0u;
    uint32_t lbase = layer * 256u;
    if (ok) {
        for (uint32_t i = 0; i < topk; ++i) {
            uint32_t eid = PICKS[i];
            if (eid >= 256u || K2S[lbase + eid] < 0) { ok = 0; break; }
            eids[n_uniq] = eid; s0s[n_uniq] = i; s1s[n_uniq] = 0xffffffffu;
            pslots[n_uniq] = (uint32_t)K2S[lbase + eid]; n_uniq++;
        }
    }
    if (ok && layer != 40u) {
        for (uint32_t i = 0; i < topk; ++i) {
            uint32_t eid = PICKS[pick_stride + i];
            if (eid >= 256u) { ok = 0; break; }
            int found = 0;
            for (uint32_t u = 0; u < n_uniq; ++u) {
                if (eids[u] == eid) { s1s[u] = i; found = 1; break; }
            }
            if (!found) {
                if (K2S[lbase + eid] < 0) { ok = 0; break; }
                eids[n_uniq] = eid; s0s[n_uniq] = 0xffffffffu; s1s[n_uniq] = i;
                pslots[n_uniq] = (uint32_t)K2S[lbase + eid]; n_uniq++;
            }
        }
    }
    if (ok && n_uniq > 0u) {
        uint32_t ubase = slot * 16u;
        for (uint32_t u = 0; u < n_uniq; ++u) {
            UNION[ubase + u] = (UnionEnt){ pslots[u], s0s[u], s1s[u], 0u };
            uint32_t cnt = (s0s[u] != 0xffffffffu ? 1u : 0u) + (s1s[u] != 0xffffffffu ? 1u : 0u);
            IND[base + 80u + u] = (cnt << 16u) | eids[u];
        }
        if (layer == 40u) {
            set_ind_u32(IND, base, 0u, D / rot_in, 1u, 1u);
            set_ind_u32(IND, base, 1u, (MI + 3u) / 4u, n_uniq, 1u);
            set_ind_u32(IND, base, 2u, (MI + 7u) / 8u, 1u, 1u);
            set_ind_u32(IND, base, 3u, MI / rot_mid, topk, 1u);
            set_ind_u32(IND, base, 4u, (D + 7u) / 8u, n_uniq, 1u);
            set_ind_u32(IND, base, 5u, gdn_proj_gx, 1u, 1u);
            set_ind_u32(IND, base, 6u, D / 128u, 1u, 1u);
            set_ind_u32(IND, base, 7u, S, 1u, 1u);
            set_ind_u32(IND, base, 8u, (LR + 3u) / 4u, 1u, 1u);
            set_ind_u32(IND, base, 9u, (D + 3u) / 4u, 1u, 1u);
            set_ind_u32(IND, base, 10u, qsa_qkv_gx, 1u, 1u);
            set_ind_u32(IND, base, 11u, 256u, 1u, 1u);
            set_ind_u32(IND, base, 12u, 1u, 1u, 1u);
            for (uint32_t e = 13u; e < 19u; ++e) set_ind_u32(IND, base, e, 0u, 0u, 0u);
            set_ind_u32(IND, base, 24u, 0u, 0u, 0u);
            set_ind_u32(IND, base, 25u, 0u, 0u, 0u);
        } else {
            int f_rot = (flags & 1u) != 0u;
            int f_moe = (flags & 2u) != 0u;
            set_ind_u32(IND, base, 0u, f_rot ? 0u : (D / rot_in), f_rot ? 0u : 2u, f_rot ? 0u : 1u);
            set_ind_u32(IND, base, 1u, f_moe ? 0u : ((MI + 3u) / 4u), f_moe ? 0u : n_uniq, f_moe ? 0u : 1u);
            set_ind_u32(IND, base, 2u, (MI + 7u) / 8u, 1u, 1u);
            set_ind_u32(IND, base, 3u, f_moe ? 0u : (MI / rot_mid), f_moe ? 0u : (2u * topk), f_moe ? 0u : 1u);
            set_ind_u32(IND, base, 4u, f_moe ? 0u : ((D + 7u) / 8u), f_moe ? 0u : n_uniq, f_moe ? 0u : 1u);
            set_ind_u32(IND, base, 5u, (D + 7u) / 8u, 1u, 1u);
            set_ind_u32(IND, base, 6u, D / 128u, 2u, 1u);
            set_ind_u32(IND, base, 7u, S, 2u, 1u);
            set_ind_u32(IND, base, 8u, LR, 1u, 1u);
            set_ind_u32(IND, base, 9u, S, 1u, 1u);
            set_ind_u32(IND, base, 10u, (D + 3u) / 4u, 1u, 1u);
            set_ind_u32(IND, base, 11u, gdn_proj_gx, 1u, 1u);
            set_ind_u32(IND, base, 12u, CH / 128u, 1u, 1u);
            set_ind_u32(IND, base, 13u, VH, 1u, 1u);
            set_ind_u32(IND, base, 14u, qsa_qkv_gx, 1u, 1u);
            if (layer == 39u) {
                set_ind_u32(IND, base, 15u, 256u, 1u, 1u);
                set_ind_u32(IND, base, 16u, 1u, 1u, 1u);
            } else {
                set_ind_u32(IND, base, 15u, NQ + NKV, 2u, 1u);
                set_ind_u32(IND, base, 16u, NQ, 1u, 1u);
            }
            set_ind_u32(IND, base, 17u, (NE + 2u) / 2u, 1u, 1u);
            set_ind_u32(IND, base, 18u, 2u, 1u, 1u);
            set_ind_u32(IND, base, 24u, f_rot ? (D / 128u) : 0u, f_rot ? 1u : 0u, f_rot ? 1u : 0u);
            set_ind_u32(IND, base, 25u, f_moe ? 1u : 0u, f_moe ? n_uniq : 0u, f_moe ? 1u : 0u);
        }
        IND[base + 76u] = n_uniq;
    } else {
        for (uint32_t e = 0u; e < 19u; ++e) set_ind_u32(IND, base, e, 0u, 0u, 0u);
        set_ind_u32(IND, base, 24u, 0u, 0u, 0u);
        set_ind_u32(IND, base, 25u, 0u, 0u, 0u);
        IND[base + 76u] = 0u;
    }
}

static int test_chain_plan_full(void) {
    int errs = 0;
    uint32_t PICKS[32] = {0};
    for (uint32_t i = 0; i < 8u; ++i) { PICKS[i] = i; PICKS[16u + i] = i + 3u; } /* 11 unique */
    int32_t *K2S = (int32_t *)malloc(41u * 256u * sizeof(int32_t));
    for (uint32_t i = 0; i < 41u * 256u; ++i) K2S[i] = (int32_t)(i % 1024u);
    UnionEnt UNION[6 * 16];
    uint32_t IND[6 * 128];

    /* 1. Normal layer 5 and final layer 39 across flags 0..3 */
    const uint32_t test_layers[2] = { 5u, 39u };
    for (int li = 0; li < 2; ++li) {
        uint32_t L = test_layers[li];
        for (uint32_t flags = 0; flags < 4u; ++flags) {
            memset(IND, 0xaa, sizeof(IND));
            sim_ts_chain_plan_m2(L, 0u, flags, PICKS, K2S, UNION, IND);
            int f_rot = (flags & 1u) != 0u, f_moe = (flags & 2u) != 0u;
            if (IND[76u] != 11u) errs++;
            if (IND[0u * 4u] != (f_rot ? 0u : 16u)) errs++;
            if (IND[24u * 4u] != (f_rot ? 16u : 0u)) errs++;
            if (IND[1u * 4u + 1u] != (f_moe ? 0u : 11u)) errs++;
            if (IND[3u * 4u] != (f_moe ? 0u : 4u)) errs++;
            if (IND[4u * 4u + 1u] != (f_moe ? 0u : 11u)) errs++;
            if (IND[25u * 4u] != (f_moe ? 1u : 0u) || IND[25u * 4u + 1u] != (f_moe ? 11u : 0u)) errs++;
            /* Verify slots 24/25 never clobber IND[76] or IND[80..90] */
            for (uint32_t u = 0; u < 11u; ++u) {
                uint32_t eid = IND[80u + u] & 0xffffu;
                uint32_t cnt = IND[80u + u] >> 16u;
                uint32_t want_cnt = (eid >= 3u && eid < 8u) ? 2u : 1u;
                if (cnt != want_cnt) errs++;
            }
            if (L == 39u && (IND[15u * 4u] != 256u || IND[16u * 4u] != 1u)) errs++;
            if (L == 5u && (IND[15u * 4u] != 18u || IND[16u * 4u] != 16u)) errs++;
        }
    }

    /* 2. MTP layer 40 ignores fusion flags and zeroes slots 24 & 25 */
    memset(IND, 0xaa, sizeof(IND));
    sim_ts_chain_plan_m2(40u, 0u, 3u, PICKS, K2S, UNION, IND);
    if (IND[76u] != 8u || IND[0u * 4u] != 16u || IND[1u * 4u + 1u] != 8u ||
        IND[24u * 4u] != 0u || IND[25u * 4u] != 0u || IND[25u * 4u + 1u] != 0u) errs++;

    /* 3. Miss-abort on slot 0 zeroes all slots 0..18, 24, 25 and cascades abort to slot 1 */
    memset(IND, 0xaa, sizeof(IND));
    K2S[5u * 256u + 9u] = -1;
    sim_ts_chain_plan_m2(5u, 0u, 3u, PICKS, K2S, UNION, IND);
    sim_ts_chain_plan_m2(6u, 1u, 3u, PICKS, K2S, UNION, IND);
    for (uint32_t s = 0; s < 2u; ++s) {
        uint32_t b = s * 128u;
        if (IND[b + 76u] != 0u) errs++;
        for (uint32_t e = 0; e < 19u; ++e) {
            if (IND[b + e * 4u] != 0u || IND[b + e * 4u + 1u] != 0u || IND[b + e * 4u + 2u] != 0u) errs++;
        }
        if (IND[b + 24u * 4u] != 0u || IND[b + 25u * 4u] != 0u || IND[b + 25u * 4u + 1u] != 0u) errs++;
    }

    free(K2S);
    printf("[chain_plan_m2 L=5/39/40 flags=0..3 + miss/cascade abort]: %s (errs=%d)\n",
           errs == 0 ? "PASS" : "FAIL", errs);
    return errs;
}

int main(void) {
    int errs = 0;
    errs += test_hc_up_mix_rot(2048u, 256u, 64u, 0x11223344u);
    errs += test_hc_up_mix_rot(2048u, 256u, 32u, 0x22334455u);
    errs += test_hc_up_mix_rot(512u, 512u, 64u, 0x55667788u);
    errs += test_hc_up_mix_rot(512u, 512u, 32u, 0x66778899u);

    errs += test_moe_fused_case(512u, 512u, 128u, 1u, 0u, 64u, 1, 1, 0x101u);
    errs += test_moe_fused_case(512u, 512u, 128u, 2u, 1u, 32u, 1, 1, 0x202u);
    errs += test_moe_fused_case(512u, 512u, 512u, 1u, 2u, 64u, 1, 1, 0x303u);
    errs += test_moe_fused_case(512u, 512u, 512u, 2u, 3u, 32u, 1, 1, 0x404u);
    errs += test_moe_fused_case(512u, 512u, 256u, 1u, 2u, 64u, 1, 0, 0x505u);
    errs += test_moe_fused_case(512u, 512u, 128u, 2u, 0u, 32u, 0, 1, 0x606u);
    errs += test_moe_fused_case(512u, 512u, 128u, 2u, 1u, 64u, 0, 0, 0x616u);
    errs += test_moe_fused_case(512u, 256u, 256u, 2u, 3u, 64u, 1, 1, 0x626u);
    errs += test_moe_fused_case(512u, 384u, 128u, 1u, 2u, 32u, 1, 1, 0x636u);
    errs += test_moe_fused_case(2048u, 512u, 128u, 2u, 0u, 64u, 1, 1, 0x707u);
    errs += test_moe_fused_case(2048u, 512u, 512u, 1u, 2u, 64u, 1, 1, 0x808u);

    errs += test_moe_combine_determinism(0x909u);
    errs += test_chain_plan_full();

    if (errs == 0) {
        printf("ALL DISPATCH FUSION BIT-EXACT TESTS PASSED!\n");
        return 0;
    }
    printf("FAILED with %d errors!\n", errs);
    return 1;
}
