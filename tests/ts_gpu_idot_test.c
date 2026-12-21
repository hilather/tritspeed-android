#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#else
#pragma STDC FP_CONTRACT OFF
#endif

#include "../engine/vulkan_m1/ts_int8_ref.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Off-phone host proof for PR C2 (GPU packed 4x8-bit INT8 dotPacked4x8EXT ternary experts).
 * Models the exact GLSL SWAR trit decode (lane_trits_s8x4), packed int8x4 activation quantizer
 * (ts_quant_i8.comp), OpSDot PackedVectorFormat4x8Bit (dotPacked4x8EXT), int32 subgroup XOR
 * reductions, and non-contracted FP32 scale-accumulate, asserting 0 ULP bit-exact equality
 * against Piece 0 int8_expert_ref_batch() across all 4 grains x M=1,2,4 x 1-plane and 2-plane.
 */

static uint32_t xorshift32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

typedef struct {
    uint32_t word;
    uint32_t emask;
    uint32_t mpk;
} LaneMap;

static LaneMap glsl_lane_map(uint32_t L) {
    static const uint32_t pow3[5] = { 1u, 3u, 9u, 27u, 81u };
    LaneMap m;
    uint32_t byte0, n0, n2;
    if (L < 20u) {
        byte0 = 4u * (L & 3u);
        n0 = L >> 2u;
        n2 = n0;
    } else if (L < 30u) {
        uint32_t j = L - 20u;
        byte0 = 16u + 4u * (j & 1u);
        n0 = j >> 1u;
        n2 = n0;
    } else {
        uint32_t j = L - 30u;
        byte0 = 24u;
        n0 = 2u * j;
        n2 = n0 + 1u;
    }
    m.word = byte0 >> 2u;
    if (L < 30u) {
        m.emask = 0x00FF00FFu;
        m.mpk = pow3[n0];
    } else {
        m.emask = 0x000000FFu;
        m.mpk = pow3[n0] | (pow3[n2] << 16u);
    }
    return m;
}

static int32_t glsl_lane_trits_s8x4(uint32_t wv, LaneMap m) {
    uint32_t pe = ((wv & m.emask) * m.mpk) & 0x00FF00FFu;
    uint32_t po = (((wv >> 8u) & m.emask) * m.mpk) & 0x00FF00FFu;
    uint32_t e = ((pe + (pe << 1u)) >> 8u) & 0x00030003u;
    uint32_t o = ((po + (po << 1u)) >> 8u) & 0x00030003u;
    uint32_t p = e | (o << 8u);
    return (int32_t)((p + 0x7F7F7F7Fu) ^ 0x80808080u);
}

static int32_t glsl_dotPacked4x8EXT(int32_t a, int32_t b) {
    uint32_t ua = (uint32_t)a;
    uint32_t ub = (uint32_t)b;
    int32_t s = 0;
    for (uint32_t k = 0; k < 4u; ++k) {
        int8_t sa = (int8_t)((ua >> (k * 8u)) & 0xFFu);
        int8_t sb = (int8_t)((ub >> (k * 8u)) & 0xFFu);
        s += (int32_t)sa * (int32_t)sb;
    }
    return s;
}

static int32_t glsl_ts_step_trit(uint32_t *e, uint32_t *o) {
    uint32_t e3 = *e + (*e << 1u);
    uint32_t o3 = *o + (*o << 1u);
    uint32_t te = (e3 >> 8u) & 0x00030003u;
    uint32_t to = (o3 >> 8u) & 0x00030003u;
    *e = e3 & 0x00FF00FFu;
    *o = o3 & 0x00FF00FFu;
    uint32_t p = te | (to << 8u);
    return (int32_t)((p + 0x7F7F7F7Fu) ^ 0x80808080u);
}

/* Exact host mirror of redesigned 4-lane-per-128-block M2 shader (moe_ptq_*_idot_m2.comp). */
static float sim_idot_4lane_row(
    const uint32_t *row_words,
    uint32_t K,
    uint32_t planes,
    const int32_t *xq4,
    const float *sc,
    uint32_t sc_base,
    TsInt8Grain grain)
{
    uint32_t nb = K >> 7u;
    uint32_t bw = 7u * planes;
    float acc = 0.0f;
    for (uint32_t blk = 0; blk < nb; ++blk) {
        uint32_t bo = blk * bw;
        for (uint32_t p = 0; p < planes; ++p) {
            uint32_t b = bo + 7u * p;
            uint32_t w6 = row_words[b + 6u];
            float d = ts_fp16_to_f32((uint16_t)(w6 >> 16u));
            int32_t s_sb[4][4]; /* [lane4][sb] */
            int32_t s_all[4];
            for (uint32_t lane4 = 0; lane4 < 4u; ++lane4) {
                uint32_t w_a = row_words[b + lane4];
                uint32_t w_b = row_words[b + 4u + (lane4 & 1u)];
                uint32_t w_c = (lane4 < 2u) ? w_b : w6;
                uint32_t m0 = 1u + (lane4 & 2u);
                LaneMap m7 = glsl_lane_map(28u + lane4);
                uint32_t ea = w_a & 0x00FF00FFu;
                uint32_t oa = (w_a >> 8u) & 0x00FF00FFu;
                uint32_t eb = ((w_b & 0x00FF00FFu) * m0) & 0x00FF00FFu;
                uint32_t ob = (((w_b >> 8u) & 0x00FF00FFu) * m0) & 0x00FF00FFu;
                int32_t t0 = glsl_ts_step_trit(&ea, &oa);
                int32_t t1 = glsl_ts_step_trit(&ea, &oa);
                int32_t t2 = glsl_ts_step_trit(&ea, &oa);
                int32_t t3 = glsl_ts_step_trit(&ea, &oa);
                int32_t t4 = glsl_ts_step_trit(&ea, &oa);
                int32_t t5 = glsl_ts_step_trit(&eb, &ob);
                eb = (eb + (eb << 1u)) & 0x00FF00FFu;
                ob = (ob + (ob << 1u)) & 0x00FF00FFu;
                int32_t t6 = glsl_ts_step_trit(&eb, &ob);
                int32_t t7 = glsl_lane_trits_s8x4(w_c, m7);
                uint32_t xb = blk * 32u + lane4;
                int32_t d0 = glsl_dotPacked4x8EXT(t0, xq4[xb + 0u]) + glsl_dotPacked4x8EXT(t1, xq4[xb + 4u]);
                int32_t d1 = glsl_dotPacked4x8EXT(t2, xq4[xb + 8u]) + glsl_dotPacked4x8EXT(t3, xq4[xb + 12u]);
                int32_t d2 = glsl_dotPacked4x8EXT(t4, xq4[xb + 16u]) + glsl_dotPacked4x8EXT(t5, xq4[xb + 20u]);
                int32_t d3 = glsl_dotPacked4x8EXT(t6, xq4[xb + 24u]) + glsl_dotPacked4x8EXT(t7, xq4[xb + 28u]);
                s_sb[lane4][0] = d0;
                s_sb[lane4][1] = d1;
                s_sb[lane4][2] = d2;
                s_sb[lane4][3] = d3;
                s_all[lane4] = d0 + d1 + d2 + d3;
            }
            if (grain == TS_INT8_GRAIN_PER_32) {
                for (uint32_t sb = 0; sb < 4u; ++sb) {
                    int32_t sum32 = s_sb[0][sb] + s_sb[1][sb] + s_sb[2][sb] + s_sb[3][sb];
                    float s_comb = d * sc[sc_base + blk * 4u + sb];
                    acc = acc + ((float)sum32 * s_comb);
                }
            } else {
                int32_t sum128 = s_all[0] + s_all[1] + s_all[2] + s_all[3];
                float sa = sc[sc_base + ((grain == TS_INT8_GRAIN_PER_128) ? blk : 0u)];
                float s_comb = d * sa;
                acc = acc + ((float)sum128 * s_comb);
            }
        }
    }
    return acc;
}

/* Exact host mirror of redesigned 1-lane-per-row + SLM MB shader (moe_ptq_*_idot_mb.comp). */
static float sim_idot_1lane_row(
    const uint32_t *row_words,
    uint32_t K,
    uint32_t planes,
    const int32_t *xq4,
    const float *sc,
    uint32_t sc_base,
    TsInt8Grain grain)
{
    uint32_t nb = K >> 7u;
    uint32_t bw = 7u * planes;
    float acc = 0.0f;
    for (uint32_t blk = 0; blk < nb; ++blk) {
        const int32_t *sh_x = xq4 + blk * 32u;
        uint32_t bo = blk * bw;
        for (uint32_t p = 0; p < planes; ++p) {
            uint32_t b = bo + 7u * p;
            uint32_t w6 = row_words[b + 6u];
            float d = ts_fp16_to_f32((uint16_t)(w6 >> 16u));
            int32_t sb[4] = { 0, 0, 0, 0 };
            for (uint32_t wd = 0; wd < 4u; ++wd) {
                uint32_t wv = row_words[b + wd];
                uint32_t e = wv & 0x00FF00FFu, o = (wv >> 8u) & 0x00FF00FFu;
                sb[0] += glsl_dotPacked4x8EXT(glsl_ts_step_trit(&e, &o), sh_x[wd + 0u]);
                sb[0] += glsl_dotPacked4x8EXT(glsl_ts_step_trit(&e, &o), sh_x[wd + 4u]);
                sb[1] += glsl_dotPacked4x8EXT(glsl_ts_step_trit(&e, &o), sh_x[wd + 8u]);
                sb[1] += glsl_dotPacked4x8EXT(glsl_ts_step_trit(&e, &o), sh_x[wd + 12u]);
                sb[2] += glsl_dotPacked4x8EXT(glsl_ts_step_trit(&e, &o), sh_x[wd + 16u]);
            }
            for (uint32_t wd = 0; wd < 2u; ++wd) {
                uint32_t wv = row_words[b + 4u + wd];
                uint32_t e = wv & 0x00FF00FFu, o = (wv >> 8u) & 0x00FF00FFu;
                sb[2] += glsl_dotPacked4x8EXT(glsl_ts_step_trit(&e, &o), sh_x[20u + wd]);
                sb[2] += glsl_dotPacked4x8EXT(glsl_ts_step_trit(&e, &o), sh_x[22u + wd]);
                sb[3] += glsl_dotPacked4x8EXT(glsl_ts_step_trit(&e, &o), sh_x[24u + wd]);
                sb[3] += glsl_dotPacked4x8EXT(glsl_ts_step_trit(&e, &o), sh_x[26u + wd]);
                sb[3] += glsl_dotPacked4x8EXT(glsl_ts_step_trit(&e, &o), sh_x[28u + wd]);
            }
            uint32_t e6 = w6 & 0xFFu, o6 = (w6 >> 8u) & 0xFFu;
            e6 |= (((e6 + (e6 << 1u)) & 0xFFu) << 16u);
            o6 |= (((o6 + (o6 << 1u)) & 0xFFu) << 16u);
            sb[3] += glsl_dotPacked4x8EXT(glsl_ts_step_trit(&e6, &o6), sh_x[30u]);
            e6 = (e6 + (e6 << 1u)) & 0x00FF00FFu;
            o6 = (o6 + (o6 << 1u)) & 0x00FF00FFu;
            sb[3] += glsl_dotPacked4x8EXT(glsl_ts_step_trit(&e6, &o6), sh_x[31u]);
            if (grain == TS_INT8_GRAIN_PER_32) {
                for (uint32_t q = 0; q < 4u; ++q) {
                    float s_comb = d * sc[sc_base + blk * 4u + q];
                    acc = acc + ((float)sb[q] * s_comb);
                }
            } else {
                int32_t sum128 = sb[0] + sb[1] + sb[2] + sb[3];
                float sa = sc[sc_base + ((grain == TS_INT8_GRAIN_PER_128) ? blk : 0u)];
                float s_comb = d * sa;
                acc = acc + ((float)sum128 * s_comb);
            }
        }
    }
    return acc;
}

static float sim_idot_dot_row(
    const uint32_t *row_words,
    uint32_t K,
    uint32_t planes,
    const int32_t *xq4,
    const float *sc,
    uint32_t sc_base,
    TsInt8Grain grain)
{
    uint32_t nb = K >> 7u;
    uint32_t bw = 7u * planes;
    float acc = 0.0f;
    for (uint32_t blk = 0; blk < nb; ++blk) {
        uint32_t bo = blk * bw;
        for (uint32_t p = 0; p < planes; ++p) {
            uint32_t b = bo + 7u * p;
            uint16_t d_bits = (uint16_t)(row_words[b + 6u] >> 16u);
            float d = ts_fp16_to_f32(d_bits);
            int32_t lane_dots[32];
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                LaneMap m = glsl_lane_map(lane);
                int32_t w4 = glsl_lane_trits_s8x4(row_words[b + m.word], m);
                int32_t x4 = xq4[blk * 32u + lane];
                lane_dots[lane] = glsl_dotPacked4x8EXT(w4, x4);
            }
            if (grain == TS_INT8_GRAIN_PER_32) {
                for (uint32_t sb = 0; sb < 4u; ++sb) {
                    int32_t sum32 = 0;
                    for (uint32_t j = 0; j < 8u; ++j) sum32 += lane_dots[sb * 8u + j];
                    float s_comb = d * sc[sc_base + blk * 4u + sb];
                    float term = (float)sum32 * s_comb;
                    acc = acc + term;
                }
            } else {
                int32_t sum128 = 0;
                for (uint32_t lane = 0; lane < 32u; ++lane) sum128 += lane_dots[lane];
                float sa = sc[sc_base + ((grain == TS_INT8_GRAIN_PER_128) ? blk : 0u)];
                float s_comb = d * sa;
                float term = (float)sum128 * s_comb;
                acc = acc + term;
            }
        }
    }
    return acc;
}

static void pack_ptq_block(uint8_t *dst28, uint32_t *rng) {
    /* Valid base-3 packed bytes: 0..242 for bytes 0..23, 0..80 for bytes 24..25, fp16 scale in bytes 26..27 */
    for (uint32_t i = 0; i < 24u; ++i) dst28[i] = (uint8_t)(xorshift32(rng) % 243u);
    for (uint32_t i = 24u; i < 26u; ++i) dst28[i] = (uint8_t)(xorshift32(rng) % 81u);
    uint16_t d_bits = (uint16_t)(0x2800u + (xorshift32(rng) & 0x0FFFu));
    dst28[26] = (uint8_t)(d_bits & 0xFFu);
    dst28[27] = (uint8_t)(d_bits >> 8u);
}

static void pack_i8_to_i32x4(const int8_t *src, uint32_t n_elems, int32_t *dst) {
    for (uint32_t i = 0; i < (n_elems >> 2u); ++i) {
        uint32_t b0 = (uint8_t)src[i * 4u + 0u];
        uint32_t b1 = (uint8_t)src[i * 4u + 1u];
        uint32_t b2 = (uint8_t)src[i * 4u + 2u];
        uint32_t b3 = (uint8_t)src[i * 4u + 3u];
        dst[i] = (int32_t)(b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
    }
}

static uint32_t sc_base_for(uint32_t tok, uint32_t nb, TsInt8Grain grain) {
    if (grain == TS_INT8_GRAIN_PER_TOKEN) return tok;
    if (grain == TS_INT8_GRAIN_PER_128) return tok * nb;
    if (grain == TS_INT8_GRAIN_PER_32) return tok * nb * 4u;
    return 0u;
}

int main(void) {
    uint32_t rng = 0x1D074801u;
    const uint32_t D = 256u;
    const uint32_t MI = 128u;
    int8_t signs_in[256], signs_mid[128];
    for (uint32_t i = 0; i < D; ++i) signs_in[i] = (xorshift32(&rng) & 1u) ? 1 : -1;
    for (uint32_t i = 0; i < MI; ++i) signs_mid[i] = (xorshift32(&rng) & 1u) ? 1 : -1;

    const uint32_t Ms[3] = { 1u, 2u, 4u };
    const uint32_t Ps[2] = { 1u, 2u };

    for (int pi = 0; pi < 2; ++pi) {
        uint32_t planes = Ps[pi];
        size_t gu_bytes = (size_t)(2u * MI) * (D / 128u) * 28u * planes;
        size_t dn_bytes = (size_t)D * (MI / 128u) * 28u * planes;
        uint8_t *gu = (uint8_t *)malloc(gu_bytes);
        uint8_t *dn = (uint8_t *)malloc(dn_bytes);
        if (!gu || !dn) return 1;
        for (size_t off = 0; off < gu_bytes; off += 28u) pack_ptq_block(gu + off, &rng);
        for (size_t off = 0; off < dn_bytes; off += 28u) pack_ptq_block(dn + off, &rng);

        TsExpertRecord rec;
        memset(&rec, 0, sizeof(rec));
        rec.gate_up = gu;
        rec.down = dn;
        rec.d_model = D;
        rec.d_ff = MI;
        rec.gate_up_planes = planes;
        rec.down_planes = planes;
        rec.rot_in_dim = 128u;
        rec.rot_mid_dim = 128u;
        rec.signs_in = signs_in;
        rec.signs_mid = signs_mid;

        for (int mi = 0; mi < 3; ++mi) {
            uint32_t M = Ms[mi];
            uint16_t *x_bf16 = (uint16_t *)malloc((size_t)M * D * sizeof(uint16_t));
            float *y_ref = (float *)malloc((size_t)M * D * sizeof(float));
            float *y_gpu = (float *)malloc((size_t)M * D * sizeof(float));
            float *xr = (float *)malloc((size_t)M * D * sizeof(float));
            int8_t *xq = (int8_t *)malloc((size_t)M * D);
            int32_t *xq4 = (int32_t *)malloc((size_t)M * (D / 4u) * sizeof(int32_t));
            float *h = (float *)malloc((size_t)M * MI * sizeof(float));
            float *hr = (float *)malloc((size_t)M * MI * sizeof(float));
            int8_t *hq = (int8_t *)malloc((size_t)M * MI);
            int32_t *hq4 = (int32_t *)malloc((size_t)M * (MI / 4u) * sizeof(int32_t));
            if (!x_bf16 || !y_ref || !y_gpu || !xr || !xq || !xq4 || !h || !hr || !hq || !hq4) return 1;

            for (uint32_t i = 0; i < M * D; ++i) {
                float v = ((float)((int32_t)(xorshift32(&rng) & 0xFFFFu) - 32768)) * 0.0005f;
                x_bf16[i] = ts_f32_to_bf16_rne(v);
            }

            for (int gi = 0; gi < 4; ++gi) {
                TsInt8Grain grain = (TsInt8Grain)gi;
                if (int8_expert_ref_batch(x_bf16, M, D, &rec, grain, y_ref, D, NULL) != 0) {
                    fprintf(stderr, "FAIL: ref batch failed\n");
                    return 1;
                }

                uint32_t n_sc_in = ts_int8_scale_count(M, D, grain);
                uint32_t n_sc_mid = ts_int8_scale_count(M, MI, grain);
                float *xsc = (float *)malloc(n_sc_in * sizeof(float));
                float *hsc = (float *)malloc(n_sc_mid * sizeof(float));
                if (!xsc || !hsc) return 1;

                for (uint32_t m = 0; m < M; ++m) {
                    ts_rot_bf16_to_f32(x_bf16 + m * D, D, 128u, signs_in, xr + m * D);
                }
                ts_int8_quantize_batch(xr, M, D, grain, xq, xsc);
                pack_i8_to_i32x4(xq, M * D, xq4);

                const uint32_t *gu_w = (const uint32_t *)gu;
                const uint32_t *dn_w = (const uint32_t *)dn;
                uint32_t gu_row_w = (D >> 7u) * 7u * planes;
                uint32_t dn_row_w = (MI >> 7u) * 7u * planes;

                for (uint32_t m = 0; m < M; ++m) {
                    uint32_t scb = sc_base_for(m, D >> 7u, grain);
                    for (uint32_t c = 0; c < MI; ++c) {
                        float gv = sim_idot_dot_row(gu_w + c * gu_row_w, D, planes, xq4 + m * (D >> 2u), xsc, scb, grain);
                        float gv4 = sim_idot_4lane_row(gu_w + c * gu_row_w, D, planes, xq4 + m * (D >> 2u), xsc, scb, grain);
                        float gv1 = sim_idot_1lane_row(gu_w + c * gu_row_w, D, planes, xq4 + m * (D >> 2u), xsc, scb, grain);
                        float uv = sim_idot_dot_row(gu_w + (MI + c) * gu_row_w, D, planes, xq4 + m * (D >> 2u), xsc, scb, grain);
                        float uv4 = sim_idot_4lane_row(gu_w + (MI + c) * gu_row_w, D, planes, xq4 + m * (D >> 2u), xsc, scb, grain);
                        float uv1 = sim_idot_1lane_row(gu_w + (MI + c) * gu_row_w, D, planes, xq4 + m * (D >> 2u), xsc, scb, grain);
                        if (memcmp(&gv, &gv4, 4) != 0 || memcmp(&gv, &gv1, 4) != 0 ||
                            memcmp(&uv, &uv4, 4) != 0 || memcmp(&uv, &uv1, 4) != 0) {
                            fprintf(stderr, "FAIL: 4-lane/1-lane gate_up mismatch (planes=%u M=%u grain=%s c=%u)\n",
                                    planes, M, ts_int8_grain_name(grain), c);
                            return 1;
                        }
                        h[m * MI + c] = ts_silu_f32(gv4) * uv4;
                    }
                    ts_rot_f32(h + m * MI, MI, 128u, signs_mid, hr + m * MI);
                }

                ts_int8_quantize_batch(hr, M, MI, grain, hq, hsc);
                pack_i8_to_i32x4(hq, M * MI, hq4);

                for (uint32_t m = 0; m < M; ++m) {
                    uint32_t scb = sc_base_for(m, MI >> 7u, grain);
                    for (uint32_t c = 0; c < D; ++c) {
                        float y4 = sim_idot_4lane_row(dn_w + c * dn_row_w, MI, planes, hq4 + m * (MI >> 2u), hsc, scb, grain);
                        float y1 = sim_idot_1lane_row(dn_w + c * dn_row_w, MI, planes, hq4 + m * (MI >> 2u), hsc, scb, grain);
                        if (memcmp(&y4, &y1, 4) != 0) {
                            fprintf(stderr, "FAIL: 4-lane vs 1-lane down mismatch (planes=%u M=%u grain=%s c=%u)\n",
                                    planes, M, ts_int8_grain_name(grain), c);
                            return 1;
                        }
                        y_gpu[m * D + c] = y4;
                    }
                }

                if (memcmp(y_ref, y_gpu, (size_t)M * D * sizeof(float)) != 0) {
                    fprintf(stderr, "FAIL: GPU dotPacked4x8EXT mismatch (planes=%u M=%u grain=%s)\n",
                            planes, M, ts_int8_grain_name(grain));
                    return 1;
                }
                free(xsc);
                free(hsc);
            }

            free(x_bf16); free(y_ref); free(y_gpu);
            free(xr); free(xq); free(xq4);
            free(h); free(hr); free(hq); free(hq4);
        }
        free(gu);
        free(dn);
    }

    printf("ts_gpu_idot_test: PASS (0 ULP vs Piece 0 across all 4 grains x M=1,2,4 x 1p,2p: 4-lane M2 + 1-lane SLM MB + SWAR dotPacked4x8EXT)\n");
    return 0;
}
