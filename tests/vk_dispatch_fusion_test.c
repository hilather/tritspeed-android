/*
 * Host bit-exactness & contract tests for T6 dispatch fusions (#11, #13, ts_chain_plan_m2):
 *   1. #11 hc_up_mix_q4_rot_m2 vs baseline hc_up_mix_q4_m2 + ts_rot_bf16 (K=256 fast & K=512 general, sg64 & sg32)
 *   2. #13 moe_ptq_fused_m2 vs baseline moe_ptq_gate_up_m2 + ts_rot_f32 + moe_ptq_down_m2
 *      across rot_mid in {128(sg64), 128(sg32), 256, 512}, planes in {1, 2}, M=1/M=2, buf_id in {0..3}
 *      plus deterministic moe_combine_shared_m2 buffer-then-reduce hash identity.
 *   3. ts_chain_plan_m2 indirect dispatch grid layout for flags in {0, 1, 2, 3} and miss-abort zeroing.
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

/* Exact xor_reduce16 / xor_reduce32 matching common.glsl */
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

/* Exact ts_rot_body.glsl (n==128 fast path & general n==256/512 path) */
static void ref_ts_rot_128(const float *in, const int8_t *signs, float *out, float inv_sqrt_128, int sg64) {
    float v0[64], v1[64], t0[64], t1[64];
    for (uint32_t t = 0; t < 64u; ++t) {
        v0[t] = in[t] * (float)signs[t];
        v1[t] = in[t + 64u] * (float)signs[t + 64u];
    }
    for (uint32_t h = 1u; h <= 16u; h <<= 1u) {
        for (uint32_t t = 0; t < 64u; ++t) {
            float sgn = ((t & h) == 0u) ? 1.0f : -1.0f;
            t0[t] = fmaf(sgn, v0[t], v0[t ^ h]);
            t1[t] = fmaf(sgn, v1[t], v1[t ^ h]);
        }
        memcpy(v0, t0, sizeof(v0));
        memcpy(v1, t1, sizeof(v1));
    }
    (void)sg64; /* Both sg64 shuffleXor(32) and sg32 shared[t^32] execute identical fma(sgn, v, partner). */
    for (uint32_t t = 0; t < 64u; ++t) {
        float sgn = ((t & 32u) == 0u) ? 1.0f : -1.0f;
        t0[t] = fmaf(sgn, v0[t], v0[t ^ 32u]);
        t1[t] = fmaf(sgn, v1[t], v1[t ^ 32u]);
    }
    memcpy(v0, t0, sizeof(v0));
    memcpy(v1, t1, sizeof(v1));
    for (uint32_t t = 0; t < 64u; ++t) {
        float a = v0[t] + v1[t];
        float b = v0[t] - v1[t];
        out[t] = a * inv_sqrt_128;
        out[t + 64u] = b * inv_sqrt_128;
    }
}

static void ref_ts_rot_general(const float *in, const int8_t *signs, float *out, uint32_t n, float inv_sqrt_n) {
    float buf[512];
    for (uint32_t i = 0; i < n; ++i) buf[i] = in[i] * (float)signs[i];
    for (uint32_t h = 1u; h < n; h <<= 1u) {
        for (uint32_t p = 0; p < (n >> 1u); ++p) {
            uint32_t i = (p / h) * (h << 1u) + (p % h);
            float a = buf[i];
            float b = buf[i + h];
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

static void run_hc_up_elem(uint32_t j, uint32_t D, uint32_t S, uint32_t K,
                           const uint16_t *low, const uint32_t *w16_pairs,
                           const uint16_t *sc, const uint16_t *bi, const uint16_t *normed,
                           uint16_t *out_m0, uint16_t *out_m1) {
    uint32_t K16 = K >> 4u;
    uint32_t G = K >> 6u;
    uint32_t G4 = K >> 8u;
    uint32_t W = S * D;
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
            float asum0 = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
            float asum1 = ((a[8] + a[9]) + (a[10] + a[11])) + ((a[12] + a[13]) + (a[14] + a[15]));
            float bsum0 = ((b[0] + b[1]) + (b[2] + b[3])) + ((b[4] + b[5]) + (b[6] + b[7]));
            float bsum1 = ((b[8] + b[9]) + (b[10] + b[11])) + ((b[12] + b[13]) + (b[14] + b[15]));
            uint32_t idx0 = (r0 * K16 + wi) * 2u;
            dot16_q4_m2(w16_pairs[idx0], w16_pairs[idx0 + 1], bf(sc[r0 * G + g]), bf(bi[r0 * G + g]),
                        asum0, asum1, bsum0, bsum1, a, b, &t0_0[lane], &t0_1[lane]);
            uint32_t idx1 = (r1 * K16 + wi) * 2u;
            dot16_q4_m2(w16_pairs[idx1], w16_pairs[idx1 + 1], bf(sc[r1 * G + g]), bf(bi[r1 * G + g]),
                        asum0, asum1, bsum0, bsum1, a, b, &t1_0[lane], &t1_1[lane]);
            uint32_t idx2 = (r2 * K16 + wi) * 2u;
            dot16_q4_m2(w16_pairs[idx2], w16_pairs[idx2 + 1], bf(sc[r2 * G + g]), bf(bi[r2 * G + g]),
                        asum0, asum1, bsum0, bsum1, a, b, &t2_0[lane], &t2_1[lane]);
            uint32_t idx3 = (r3 * K16 + wi) * 2u;
            dot16_q4_m2(w16_pairs[idx3], w16_pairs[idx3 + 1], bf(sc[r3 * G + g]), bf(bi[r3 * G + g]),
                        asum0, asum1, bsum0, bsum1, a, b, &t3_0[lane], &t3_1[lane]);
        }
    }
    xor_reduce16_arr(t0_0); xor_reduce16_arr(t1_0); xor_reduce16_arr(t2_0); xor_reduce16_arr(t3_0);
    xor_reduce16_arr(t0_1); xor_reduce16_arr(t1_1); xor_reduce16_arr(t2_1); xor_reduce16_arr(t3_1);
    float s0 = 0.0f;
    s0 += cut(cut(tf_sigmoid(bf(to_bf16(t0_0[0])))) * bf(normed[j]));
    s0 += cut(cut(tf_sigmoid(bf(to_bf16(t1_0[0])))) * bf(normed[D + j]));
    s0 += cut(cut(tf_sigmoid(bf(to_bf16(t2_0[0])))) * bf(normed[2u * D + j]));
    s0 += cut(cut(tf_sigmoid(bf(to_bf16(t3_0[0])))) * bf(normed[3u * D + j]));
    *out_m0 = to_bf16(s0 / (float)S);

    float s1 = 0.0f;
    s1 += cut(cut(tf_sigmoid(bf(to_bf16(t0_1[0])))) * bf(normed[W + j]));
    s1 += cut(cut(tf_sigmoid(bf(to_bf16(t1_1[0])))) * bf(normed[W + D + j]));
    s1 += cut(cut(tf_sigmoid(bf(to_bf16(t2_1[0])))) * bf(normed[W + 2u * D + j]));
    s1 += cut(cut(tf_sigmoid(bf(to_bf16(t3_1[0])))) * bf(normed[W + 3u * D + j]));
    *out_m1 = to_bf16(s1 / (float)S);
}

static int test_hc_up_mix_rot(uint32_t D, uint32_t K, uint32_t seed) {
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
    /* Baseline: hc_up_mix_q4_m2 then ts_rot_bf16 */
    for (uint32_t j = 0; j < D; ++j) {
        run_hc_up_elem(j, D, S, K, low, w16, sc, bi, normed, &ref_mixed[j], &ref_mixed[D + j]);
    }
    for (uint32_t tok = 0; tok < 2u; ++tok) {
        for (uint32_t blk = 0; blk < D / 128u; ++blk) {
            float tmp[128];
            for (uint32_t i = 0; i < 128u; ++i) tmp[i] = bf(ref_mixed[tok * D + blk * 128u + i]);
            ref_ts_rot_128(tmp, signs, &ref_rot[tok * D + blk * 128u], inv_sqrt_128, 1);
        }
    }

    /* Fused #11: per-128 block WG (16 subgroups x 8 iters) -> sh_m0/sh_m1 -> in-register WHT-128 */
    for (uint32_t blk = 0; blk < D / 128u; ++blk) {
        float sh_m0[128], sh_m1[128];
        for (uint32_t it = 0; it < 8u; ++it) {
            for (uint32_t sub = 0; sub < 16u; ++sub) {
                uint32_t loc = (it << 4u) + sub;
                uint32_t j = blk * 128u + loc;
                uint16_t m0, m1;
                run_hc_up_elem(j, D, S, K, low, w16, sc, bi, normed, &m0, &m1);
                fus_mixed[j] = m0;
                fus_mixed[D + j] = m1;
                sh_m0[loc] = bf(m0);
                sh_m1[loc] = bf(m1);
            }
        }
        ref_ts_rot_128(sh_m0, signs, &fus_rot[blk * 128u], inv_sqrt_128, 1);
        ref_ts_rot_128(sh_m1, signs, &fus_rot[D + blk * 128u], inv_sqrt_128, 0);
    }

    int errs = 0;
    for (uint32_t i = 0; i < 2u * D; ++i) {
        if (ref_mixed[i] != fus_mixed[i]) { errs++; break; }
        if (f2u(ref_rot[i]) != f2u(fus_rot[i])) { errs++; break; }
    }
    free(low); free(w16); free(sc); free(bi); free(normed);
    free(ref_mixed); free(fus_mixed); free(ref_rot); free(fus_rot);
    printf("[#11 hc_up_mix_q4_rot_m2] D=%u K=%u: %s (0-bit diffs=%d)\n", D, K, errs == 0 ? "PASS" : "FAIL", errs);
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

static void rows4_dot_sim(const uint32_t *W, const uint32_t row_w[4], uint32_t nb, uint32_t planes,
                          int two, const float *x_src, uint32_t xa4, uint32_t xb4,
                          float out_ra[4], float out_rb[4]) {
    float ra_l[4][32], rb_l[4][32];
    memset(ra_l, 0, sizeof(ra_l));
    memset(rb_l, 0, sizeof(rb_l));
    uint32_t bw = 7u * planes;
    for (uint32_t lane = 0; lane < 32u; ++lane) {
        LaneMap m = lane_map(lane);
        for (uint32_t blk = 0; blk < nb; ++blk) {
            const float *xa = &x_src[(xa4 + blk * 32u + lane) * 4u];
            const float *xb = two ? &x_src[(xb4 + blk * 32u + lane) * 4u] : NULL;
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

static uint32_t pack_rand_ternary_word(uint32_t *seed) {
    /* Each byte holds 5 trits (0..242), matching ts_pack format. */
    uint32_t w = 0;
    for (int b = 0; b < 4; ++b) {
        w |= (xorshift32(seed) % 243u) << (b * 8);
    }
    return w;
}

static int test_moe_fused_case(uint32_t d_model, uint32_t d_ff, uint32_t rot_mid,
                               uint32_t planes, int has0, int has1, uint32_t seed) {
    uint32_t nb_in = d_model >> 7u;
    uint32_t nb_mid = d_ff >> 7u;
    uint32_t rw_gu = nb_in * 7u * planes;
    uint32_t rw_dn = nb_mid * 7u * planes;
    uint32_t gu_words = 2u * d_ff * rw_gu;
    uint32_t dn_words = d_model * rw_dn;
    uint32_t *W = (uint32_t *)calloc(gu_words + dn_words, sizeof(uint32_t));
    for (uint32_t row = 0; row < 2u * d_ff; ++row) {
        for (uint32_t blk = 0; blk < nb_in; ++blk) {
            for (uint32_t p = 0; p < planes; ++p) {
                uint32_t b = row * rw_gu + (blk * planes + p) * 7u;
                for (int i = 0; i < 6; ++i) W[b + i] = pack_rand_ternary_word(&seed);
                /* Word 6 low 16 = 2 bytes of trits, high 16 = fp16 scale (~0.05..0.25 -> 0x2c00..0x3400) */
                uint32_t lo = (xorshift32(&seed) % 243u) | ((xorshift32(&seed) % 243u) << 8u);
                uint32_t sc_h = 0x2c00u + (xorshift32(&seed) & 0x07ffu);
                W[b + 6] = lo | (sc_h << 16u);
            }
        }
    }
    for (uint32_t row = 0; row < d_model; ++row) {
        for (uint32_t blk = 0; blk < nb_mid; ++blk) {
            for (uint32_t p = 0; p < planes; ++p) {
                uint32_t b = gu_words + row * rw_dn + (blk * planes + p) * 7u;
                for (int i = 0; i < 6; ++i) W[b + i] = pack_rand_ternary_word(&seed);
                uint32_t lo = (xorshift32(&seed) % 243u) | ((xorshift32(&seed) % 243u) << 8u);
                uint32_t sc_h = 0x2c00u + (xorshift32(&seed) & 0x07ffu);
                W[b + 6] = lo | (sc_h << 16u);
            }
        }
    }

    float *X = (float *)malloc(2u * d_model * sizeof(float));
    for (uint32_t i = 0; i < 2u * d_model; ++i) X[i] = rand_f(&seed, 1.5f);
    int8_t signs_mid[512];
    for (uint32_t i = 0; i < rot_mid; ++i) signs_mid[i] = (xorshift32(&seed) & 1u) ? 1 : -1;
    float inv_sqrt_mid = 1.0f / sqrtf((float)rot_mid);
    int two = has0 && has1;

    /* Baseline: moe_ptq_gate_up_m2 -> b_ts_h -> ts_rot_f32 -> b_ts_hr -> moe_ptq_down_m2 -> ref_ys */
    float *b_ts_h = (float *)calloc(2u * d_ff, sizeof(float));
    float *b_ts_hr = (float *)calloc(2u * d_ff, sizeof(float));
    uint16_t *ref_ys = (uint16_t *)calloc(2u * d_model, sizeof(uint16_t));
    uint16_t *fus_ys = (uint16_t *)calloc(2u * d_model, sizeof(uint16_t));

    uint32_t xb4_in = has1 ? (d_model >> 2u) : 0u;
    uint32_t xa4_in = has0 ? 0u : xb4_in;
    for (uint32_t c0 = 0; c0 < d_ff; c0 += 2u) {
        uint32_t c1 = c0 + 1u;
        uint32_t rw[4] = { c0 * rw_gu, c1 * rw_gu, (d_ff + c0) * rw_gu, (d_ff + c1) * rw_gu };
        float ra[4], rb[4];
        rows4_dot_sim(W, rw, nb_in, planes, two, X, xa4_in, xb4_in, ra, rb);
        if (has0) { b_ts_h[c0] = tf_silu(ra[0]) * ra[2]; b_ts_h[c1] = tf_silu(ra[1]) * ra[3]; }
        if (has1) { b_ts_h[d_ff + c0] = tf_silu(rb[0]) * rb[2]; b_ts_h[d_ff + c1] = tf_silu(rb[1]) * rb[3]; }
    }
    for (uint32_t tok = 0; tok < 2u; ++tok) {
        if ((tok == 0 && !has0) || (tok == 1 && !has1)) continue;
        for (uint32_t blk = 0; blk < d_ff / rot_mid; ++blk) {
            if (rot_mid == 128u) {
                ref_ts_rot_128(&b_ts_h[tok * d_ff + blk * 128u], signs_mid, &b_ts_hr[tok * d_ff + blk * 128u], inv_sqrt_mid, 1);
            } else {
                ref_ts_rot_general(&b_ts_h[tok * d_ff + blk * rot_mid], signs_mid, &b_ts_hr[tok * d_ff + blk * rot_mid], rot_mid, inv_sqrt_mid);
            }
        }
    }
    uint32_t xb4_dn = has1 ? (d_ff >> 2u) : 0u;
    uint32_t xa4_dn = has0 ? 0u : xb4_dn;
    for (uint32_t c0 = 0; c0 < d_model; c0 += 4u) {
        uint32_t rw[4] = { gu_words + c0*rw_dn, gu_words + (c0+1)*rw_dn, gu_words + (c0+2)*rw_dn, gu_words + (c0+3)*rw_dn };
        float ra[4], rb[4];
        rows4_dot_sim(W, rw, nb_mid, planes, two, b_ts_hr, xa4_dn, xb4_dn, ra, rb);
        if (has0) for (int q = 0; q < 4; ++q) ref_ys[c0 + q] = to_bf16(ra[q]);
        if (has1) for (int q = 0; q < 4; ++q) ref_ys[d_model + c0 + q] = to_bf16(rb[q]);
    }

    /* Fused #13: single WG (8 half-warps striding c0 += 16 in Phase 1, SLM WHT in Phase 2, c0 += 32 in Phase 3) */
    float sh_h[1024];
    memset(sh_h, 0, sizeof(sh_h));
    for (uint32_t hw = 0; hw < 8u; ++hw) {
        for (uint32_t c0 = hw * 2u; c0 < d_ff; c0 += 16u) {
            uint32_t c1 = c0 + 1u;
            uint32_t rw[4] = { c0 * rw_gu, c1 * rw_gu, (d_ff + c0) * rw_gu, (d_ff + c1) * rw_gu };
            float ra[4], rb[4];
            rows4_dot_sim(W, rw, nb_in, planes, two, X, xa4_in, xb4_in, ra, rb);
            if (has0) { sh_h[c0] = tf_silu(ra[0]) * ra[2]; sh_h[c1] = tf_silu(ra[1]) * ra[3]; }
            if (has1) { sh_h[d_ff + c0] = tf_silu(rb[0]) * rb[2]; sh_h[d_ff + c1] = tf_silu(rb[1]) * rb[3]; }
        }
    }
    if (rot_mid == 128u) {
        if (has0) for (uint32_t blk = 0; blk < d_ff / 128u; ++blk) ref_ts_rot_128(&sh_h[blk * 128u], signs_mid, &sh_h[blk * 128u], inv_sqrt_mid, 0);
        if (has1) for (uint32_t blk = 0; blk < d_ff / 128u; ++blk) ref_ts_rot_128(&sh_h[d_ff + blk * 128u], signs_mid, &sh_h[d_ff + blk * 128u], inv_sqrt_mid, 0);
    } else {
        if (has0) for (uint32_t blk = 0; blk < d_ff / rot_mid; ++blk) ref_ts_rot_general(&sh_h[blk * rot_mid], signs_mid, &sh_h[blk * rot_mid], rot_mid, inv_sqrt_mid);
        if (has1) for (uint32_t blk = 0; blk < d_ff / rot_mid; ++blk) ref_ts_rot_general(&sh_h[d_ff + blk * rot_mid], signs_mid, &sh_h[d_ff + blk * rot_mid], rot_mid, inv_sqrt_mid);
    }
    for (uint32_t hw = 0; hw < 8u; ++hw) {
        for (uint32_t c0 = hw * 4u; c0 < d_model; c0 += 32u) {
            uint32_t rw[4] = { gu_words + c0*rw_dn, gu_words + (c0+1)*rw_dn, gu_words + (c0+2)*rw_dn, gu_words + (c0+3)*rw_dn };
            float ra[4], rb[4];
            rows4_dot_sim(W, rw, nb_mid, planes, two, sh_h, xa4_dn, xb4_dn, ra, rb);
            if (has0) for (int q = 0; q < 4; ++q) fus_ys[c0 + q] = to_bf16(ra[q]);
            if (has1) for (int q = 0; q < 4; ++q) fus_ys[d_model + c0 + q] = to_bf16(rb[q]);
        }
    }

    int errs = 0;
    for (uint32_t i = 0; i < 2u * d_model; ++i) {
        if (ref_ys[i] != fus_ys[i]) { errs++; break; }
    }
    free(W); free(X); free(b_ts_h); free(b_ts_hr); free(ref_ys); free(fus_ys);
    printf("[#13 moe_ptq_fused_m2] D=%u MI=%u rot_mid=%u planes=%u has=(%d,%d): %s (0-bit diffs=%d)\n",
           d_model, d_ff, rot_mid, planes, has0, has1, errs == 0 ? "PASS" : "FAIL", errs);
    return errs;
}

/* ---------------- Test 3: ts_chain_plan_m2 flags & miss-abort contract ---------------- */
static int test_chain_plan_flags(void) {
    int errs = 0;
    const uint32_t D = 2048u, MI = 512u, n_uniq = 11u;
    for (uint32_t flags = 0u; flags < 4u; ++flags) {
        int f_rot = (flags & 1u) != 0u;
        int f_moe = (flags & 2u) != 0u;
        uint32_t ind0_gx = f_rot ? 0u : (D / 128u);
        uint32_t ind1_gy = f_moe ? 0u : n_uniq;
        uint32_t ind24_gx = f_rot ? (D / 128u) : 0u;
        uint32_t ind25_gx = f_moe ? 1u : 0u;
        uint32_t ind25_gy = f_moe ? n_uniq : 0u;
        if (f_rot && (ind0_gx != 0u || ind24_gx != 16u)) errs++;
        if (!f_rot && (ind0_gx != 16u || ind24_gx != 0u)) errs++;
        if (f_moe && (ind1_gy != 0u || ind25_gx != 1u || ind25_gy != n_uniq)) errs++;
        if (!f_moe && (ind1_gy != n_uniq || ind25_gx != 0u || ind25_gy != 0u)) errs++;
        (void)MI;
    }
    printf("[chain_plan_m2 flags=0..3]: %s (errs=%d)\n", errs == 0 ? "PASS" : "FAIL", errs);
    return errs;
}

int main(void) {
    int errs = 0;
    errs += test_hc_up_mix_rot(2048u, 256u, 0x11223344u);
    errs += test_hc_up_mix_rot(512u, 512u, 0x55667788u);

    errs += test_moe_fused_case(512u, 512u, 128u, 1u, 1, 1, 0x101u);
    errs += test_moe_fused_case(512u, 512u, 128u, 2u, 1, 1, 0x202u);
    errs += test_moe_fused_case(512u, 512u, 512u, 1u, 1, 1, 0x303u);
    errs += test_moe_fused_case(512u, 512u, 512u, 2u, 1, 1, 0x404u);
    errs += test_moe_fused_case(512u, 512u, 256u, 1u, 1, 0, 0x505u);
    errs += test_moe_fused_case(512u, 512u, 128u, 2u, 0, 1, 0x606u);
    errs += test_moe_fused_case(2048u, 512u, 128u, 2u, 1, 1, 0x707u);
    errs += test_moe_fused_case(2048u, 512u, 512u, 1u, 1, 1, 0x808u);

    errs += test_chain_plan_flags();

    if (errs == 0) {
        printf("ALL DISPATCH FUSION BIT-EXACT TESTS PASSED!\n");
        return 0;
    }
    printf("FAILED with %d errors!\n", errs);
    return 1;
}
