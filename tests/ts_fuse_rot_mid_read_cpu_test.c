/*
 * Off-phone CPU 0-ULP bit-exactness test for reading-only fused gate_up + SiLU + H128 rot_mid
 * (moe_ptq_gate_up_rot_mb{,_sc,_bc,_sc_bc}.comp).
 *
 * Models the exact arithmetic, SWAR base-3 trit decode, BITCOS 1-plane decode, Sinkguard +-1
 * pre-SiLU sidecar addition, subgroup xor_reduce32, and H128 butterfly across:
 *   - Workgroup sizes WG in {256, 128, 64} (local_size_x_id = 0)
 *   - Subgroup sizes sg in {64 (Adreno 840), 32 (desktop NVIDIA)}
 *   - Tile counts cnt in {1, 2, 3, 4}
 *   - Plane modes: PTQ 1-plane, PTQ 2-plane, BITCOS 1-plane (including adversarial sparse/dense rows)
 *   - Sidecar ranks: gu_rank in {0, 64, 128}
 *   - Full Qwen4 dimensions: D = 2048, MI = 512, rot_mid = 128
 *
 * Acceptance: literally 0 differing bits (memcmp == 0) vs unfused moe_ptq_gate_up_mb + ts_rot.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    D = 2048,
    MI = 512,
    NB = D / 128,
};

static uint64_t rng_st = 0xB6F05E20261226ULL;
static uint32_t xorshift32(void) {
    uint64_t x = rng_st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_st = x;
    return (uint32_t)(x >> 16);
}

static float rand_f32(float scale) {
    int32_t v = (int32_t)(xorshift32() % 20001u) - 10000;
    return ((float)v / 10000.0f) * scale;
}

static uint16_t f32_to_f16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            float f = ldexpf((float)mant, -24);
            return sign ? -f : f;
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &u, 4);
    return out;
}

static float tf_silu(float x) {
    float e = expf(-fabsf(x));
    return (x < 0.0f ? x * e : x) / (1.0f + e);
}

static uint32_t pow3_u(uint32_t n) {
    return (n == 0u) ? 1u : (n == 1u) ? 3u : (n == 2u) ? 9u : (n == 3u) ? 27u : 81u;
}

typedef struct { uint32_t word, emask, mpk; } LaneMap;

static LaneMap lane_map(uint32_t L) {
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
        m.mpk = pow3_u(n0);
    } else {
        m.emask = 0x000000FFu;
        m.mpk = pow3_u(n0) | (pow3_u(n2) << 16u);
    }
    return m;
}

static void lane_trits_swar(uint32_t wv, LaneMap m, float out[4]) {
    uint32_t pe = ((wv & m.emask) * m.mpk) & 0x00FF00FFu;
    uint32_t po = (((wv >> 8u) & m.emask) * m.mpk) & 0x00FF00FFu;
    uint32_t e = (pe + (pe << 1u)) >> 8u;
    uint32_t o = (po + (po << 1u)) >> 8u;
    out[0] = (float)(e & 3u);
    out[1] = (float)(o & 3u);
    out[2] = (float)((e >> 16u) & 3u);
    out[3] = (float)((o >> 16u) & 3u);
}

static void pack_ptq1_block(const int8_t trits[128], uint16_t scale_f16, uint32_t out_w[7]) {
    uint8_t b[28];
    memset(b, 0, sizeof(b));
    const struct { int first, bytes, digits, base; } parts[3] = {
        { 0, 16, 5, 0 },
        { 16, 8, 5, 80 },
        { 24, 2, 4, 120 },
    };
    for (int pi = 0; pi < 3; ++pi) {
        for (int m = 0; m < parts[pi].bytes; ++m) {
            uint32_t q = 0;
            for (int n = 0; n < parts[pi].digits; ++n) {
                uint32_t d = (uint32_t)(trits[parts[pi].base + n * parts[pi].bytes + m] + 1);
                q = q * 3u + d;
            }
            if (parts[pi].digits == 4) q *= 3u;
            b[parts[pi].first + m] = (uint8_t)((q * 256u + 242u) / 243u);
        }
    }
    b[26] = (uint8_t)(scale_f16 & 0xFFu);
    b[27] = (uint8_t)(scale_f16 >> 8);
    memcpy(out_w, b, 28);
}

static uint32_t *encode_bitcos_matrix(const int8_t *trits, const uint16_t *scales,
                                      uint32_t n_rows, uint32_t nb, uint32_t *out_words) {
    uint32_t nb4 = nb * 4u;
    uint32_t sc_rw = nb >> 1u;
    uint64_t total_nnz = 0;
    for (uint32_t r = 0; r < n_rows; ++r) {
        for (uint32_t i = 0; i < nb * 128u; ++i) {
            if (trits[r * nb * 128u + i] != 0) total_nnz++;
        }
    }
    uint32_t nz_base = 1u + n_rows;
    uint32_t sc_base = nz_base + n_rows * nb4;
    uint32_t sign_base = sc_base + n_rows * sc_rw;
    uint32_t sign_words = (uint32_t)(total_nnz >> 5) + 2u;
    uint32_t total_w = sign_base + sign_words;
    uint32_t *w = (uint32_t *)calloc(total_w, sizeof(uint32_t));
    w[0] = total_w;
    uint32_t sbit = 0;
    for (uint32_t r = 0; r < n_rows; ++r) {
        w[1u + r] = sbit;
        for (uint32_t blk = 0; blk < nb; ++blk) {
            for (uint32_t wi = 0; wi < 4u; ++wi) {
                uint32_t nz = 0;
                for (uint32_t bit = 0; bit < 32u; ++bit) {
                    int8_t tv = trits[r * nb * 128u + blk * 128u + wi * 32u + bit];
                    if (tv != 0) {
                        nz |= (1u << bit);
                        if (tv > 0) {
                            w[sign_base + (sbit >> 5)] |= (1u << (sbit & 31u));
                        }
                        sbit++;
                    }
                }
                w[nz_base + r * nb4 + blk * 4u + wi] = nz;
            }
            uint32_t sc_idx = sc_base + r * sc_rw + (blk >> 1);
            if ((blk & 1u) == 0u) w[sc_idx] |= (uint32_t)scales[r * nb + blk];
            else w[sc_idx] |= ((uint32_t)scales[r * nb + blk]) << 16u;
        }
    }
    *out_words = total_w;
    return w;
}

static void xor_reduce32_arr(float v[32]) {
    float tmp[32];
    for (uint32_t s = 16u; s >= 1u; s >>= 1u) {
        for (uint32_t l = 0; l < 32u; ++l) tmp[l] = v[l] + v[l ^ s];
        memcpy(v, tmp, 32 * sizeof(float));
    }
}

/* Exact model of baseline moe_ptq_gate_up_mb(_sc/_bc).comp for one column across cnt tokens. */
static void eval_col_mb(
    const float *x_all, const uint32_t *x_idx, uint32_t cnt,
    const uint32_t *w_mat, uint32_t planes, int is_bitcos,
    const uint32_t *sc_u, uint32_t gu_rank, const float *z_tile,
    uint32_t col, float out_h[4])
{
    float g[4][32], u[4][32];
    memset(g, 0, sizeof(g));
    memset(u, 0, sizeof(u));

    if (is_bitcos && planes == 1u) {
        uint32_t nb4 = NB * 4u;
        uint32_t sc_rw = NB >> 1u;
        uint32_t n_rows = 2u * MI;
        uint32_t nz_base = 1u + n_rows;
        uint32_t sc_base = nz_base + n_rows * nb4;
        uint32_t sign_base = sc_base + n_rows * sc_rw;
        uint32_t sbit0 = w_mat[1u + col];
        uint32_t sbit1 = w_mat[1u + MI + col];
        for (uint32_t blk = 0; blk < NB; ++blk) {
            uint32_t bo = blk * 4u;
            /* gate row */
            {
                uint32_t nzp = nz_base + col * nb4 + bo;
                uint32_t scp = sc_base + col * sc_rw;
                uint32_t c_w[4];
                for (uint32_t wi = 0; wi < 4u; ++wi) c_w[wi] = (uint32_t)__builtin_popcount(w_mat[nzp + wi]);
                uint32_t scw = w_mat[scp + (blk >> 1)];
                float d = f16_to_f32((uint16_t)(((blk & 1u) != 0u) ? (scw >> 16u) : (scw & 0xFFFFu)));
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    uint32_t w_idx = lane >> 3u;
                    uint32_t b_off = (lane & 7u) << 2u;
                    uint32_t pmask = (1u << b_off) - 1u;
                    uint32_t my_nz = w_mat[nzp + w_idx];
                    uint32_t pre = (((w_idx & 1u) != 0u) ? c_w[w_idx ^ 1u] : 0u) +
                                   ((w_idx >= 2u) ? (c_w[0] + c_w[1]) : 0u);
                    uint32_t my_sbit = sbit0 + pre + (uint32_t)__builtin_popcount(my_nz & pmask);
                    uint32_t nz4 = (my_nz >> b_off) & 15u;
                    uint32_t sw_idx = my_sbit >> 5u;
                    uint32_t sb_off = my_sbit & 31u;
                    uint32_t sbits = w_mat[sign_base + sw_idx] >> sb_off;
                    if (sb_off > 28u) sbits |= w_mat[sign_base + sw_idx + 1u] << (32u - sb_off);
                    float tw[4];
                    for (uint32_t j = 0; j < 4u; ++j) {
                        uint32_t b = (nz4 >> j) & 1u;
                        tw[j] = (b == 0u) ? 1.0f : (((sbits & 1u) != 0u) ? 2.0f : 0.0f);
                        sbits >>= b;
                    }
                    for (uint32_t ti = 0; ti < cnt; ++ti) {
                        const float *xv = x_all + x_idx[ti] * D + blk * 128u + lane * 4u;
                        float s = (xv[0] + xv[1]) + (xv[2] + xv[3]);
                        float dp = tw[0]*xv[0] + tw[1]*xv[1] + tw[2]*xv[2] + tw[3]*xv[3];
                        g[ti][lane] = fmaf(dp - s, d, g[ti][lane]);
                    }
                }
                sbit0 += c_w[0] + c_w[1] + c_w[2] + c_w[3];
            }
            /* up row */
            {
                uint32_t nzp = nz_base + (MI + col) * nb4 + bo;
                uint32_t scp = sc_base + (MI + col) * sc_rw;
                uint32_t c_w[4];
                for (uint32_t wi = 0; wi < 4u; ++wi) c_w[wi] = (uint32_t)__builtin_popcount(w_mat[nzp + wi]);
                uint32_t scw = w_mat[scp + (blk >> 1)];
                float d = f16_to_f32((uint16_t)(((blk & 1u) != 0u) ? (scw >> 16u) : (scw & 0xFFFFu)));
                for (uint32_t lane = 0; lane < 32u; ++lane) {
                    uint32_t w_idx = lane >> 3u;
                    uint32_t b_off = (lane & 7u) << 2u;
                    uint32_t pmask = (1u << b_off) - 1u;
                    uint32_t my_nz = w_mat[nzp + w_idx];
                    uint32_t pre = (((w_idx & 1u) != 0u) ? c_w[w_idx ^ 1u] : 0u) +
                                   ((w_idx >= 2u) ? (c_w[0] + c_w[1]) : 0u);
                    uint32_t my_sbit = sbit1 + pre + (uint32_t)__builtin_popcount(my_nz & pmask);
                    uint32_t nz4 = (my_nz >> b_off) & 15u;
                    uint32_t sw_idx = my_sbit >> 5u;
                    uint32_t sb_off = my_sbit & 31u;
                    uint32_t sbits = w_mat[sign_base + sw_idx] >> sb_off;
                    if (sb_off > 28u) sbits |= w_mat[sign_base + sw_idx + 1u] << (32u - sb_off);
                    float tw[4];
                    for (uint32_t j = 0; j < 4u; ++j) {
                        uint32_t b = (nz4 >> j) & 1u;
                        tw[j] = (b == 0u) ? 1.0f : (((sbits & 1u) != 0u) ? 2.0f : 0.0f);
                        sbits >>= b;
                    }
                    for (uint32_t ti = 0; ti < cnt; ++ti) {
                        const float *xv = x_all + x_idx[ti] * D + blk * 128u + lane * 4u;
                        float s = (xv[0] + xv[1]) + (xv[2] + xv[3]);
                        float dp = tw[0]*xv[0] + tw[1]*xv[1] + tw[2]*xv[2] + tw[3]*xv[3];
                        u[ti][lane] = fmaf(dp - s, d, u[ti][lane]);
                    }
                }
                sbit1 += c_w[0] + c_w[1] + c_w[2] + c_w[3];
            }
        }
    } else {
        uint32_t bw = 7u * planes;
        uint32_t row_words = NB * bw;
        uint32_t rg = col * row_words;
        uint32_t ru = (MI + col) * row_words;
        for (uint32_t lane = 0; lane < 32u; ++lane) {
            LaneMap m = lane_map(lane);
            for (uint32_t blk = 0; blk < NB; ++blk) {
                uint32_t bo = blk * bw;
                if (planes == 2u && cnt >= 2u) {
                    float d0g = f16_to_f32((uint16_t)(w_mat[rg + bo + 6u] >> 16u));
                    float d1g = f16_to_f32((uint16_t)(w_mat[rg + bo + 13u] >> 16u));
                    float t0g[4], t1g[4], wg[4];
                    lane_trits_swar(w_mat[rg + bo + m.word], m, t0g);
                    lane_trits_swar(w_mat[rg + bo + 7u + m.word], m, t1g);
                    for (int j = 0; j < 4; ++j) wg[j] = fmaf(t0g[j], d0g, t1g[j] * d1g);
                    float dsg = d0g + d1g;

                    float d0u = f16_to_f32((uint16_t)(w_mat[ru + bo + 6u] >> 16u));
                    float d1u = f16_to_f32((uint16_t)(w_mat[ru + bo + 13u] >> 16u));
                    float t0u[4], t1u[4], wu[4];
                    lane_trits_swar(w_mat[ru + bo + m.word], m, t0u);
                    lane_trits_swar(w_mat[ru + bo + 7u + m.word], m, t1u);
                    for (int j = 0; j < 4; ++j) wu[j] = fmaf(t0u[j], d0u, t1u[j] * d1u);
                    float dsu = d0u + d1u;

                    for (uint32_t ti = 0; ti < cnt; ++ti) {
                        const float *xv = x_all + x_idx[ti] * D + blk * 128u + lane * 4u;
                        float s = (xv[0] + xv[1]) + (xv[2] + xv[3]);
                        float dpg = wg[0]*xv[0] + wg[1]*xv[1] + wg[2]*xv[2] + wg[3]*xv[3];
                        float dpu = wu[0]*xv[0] + wu[1]*xv[1] + wu[2]*xv[2] + wu[3]*xv[3];
                        g[ti][lane] += fmaf(-s, dsg, dpg);
                        u[ti][lane] += fmaf(-s, dsu, dpu);
                    }
                } else {
                    for (uint32_t p = 0; p < planes; ++p) {
                        uint32_t po = bo + 7u * p;
                        float dg = f16_to_f32((uint16_t)(w_mat[rg + po + 6u] >> 16u));
                        float tg[4];
                        lane_trits_swar(w_mat[rg + po + m.word], m, tg);
                        float du = f16_to_f32((uint16_t)(w_mat[ru + po + 6u] >> 16u));
                        float tu[4];
                        lane_trits_swar(w_mat[ru + po + m.word], m, tu);
                        for (uint32_t ti = 0; ti < cnt; ++ti) {
                            const float *xv = x_all + x_idx[ti] * D + blk * 128u + lane * 4u;
                            float s = (xv[0] + xv[1]) + (xv[2] + xv[3]);
                            float dpg = tg[0]*xv[0] + tg[1]*xv[1] + tg[2]*xv[2] + tg[3]*xv[3];
                            float dpu = tu[0]*xv[0] + tu[1]*xv[1] + tu[2]*xv[2] + tu[3]*xv[3];
                            g[ti][lane] = fmaf(dpg - s, dg, g[ti][lane]);
                            u[ti][lane] = fmaf(dpu - s, du, u[ti][lane]);
                        }
                    }
                }
            }
        }
    }

    if (gu_rank > 0u) {
        uint32_t u_rw = gu_rank >> 5u;
        uint32_t row_g = col * u_rw;
        uint32_t row_u = (MI + col) * u_rw;
        for (uint32_t lane = 0; lane < 32u; ++lane) {
            for (uint32_t rw = 0; rw < u_rw; ++rw) {
                uint32_t rk = (rw << 5u) + lane;
                float sg = fmaf((float)((sc_u[row_g + rw] >> lane) & 1u), 2.0f, -1.0f);
                float su = fmaf((float)((sc_u[row_u + rw] >> lane) & 1u), 2.0f, -1.0f);
                for (uint32_t ti = 0; ti < cnt; ++ti) {
                    float zv = z_tile[ti * 128u + rk];
                    g[ti][lane] = fmaf(sg, zv, g[ti][lane]);
                    u[ti][lane] = fmaf(su, zv, u[ti][lane]);
                }
            }
        }
    }

    for (uint32_t ti = 0; ti < cnt; ++ti) {
        xor_reduce32_arr(g[ti]);
        xor_reduce32_arr(u[ti]);
        out_h[ti] = tf_silu(g[ti][0]) * u[ti][0];
    }
}

/* Exact model of standalone ts_rot.comp / ts_rot_f32_pairs.comp (n == 128). */
static void ref_ts_rot_128(const float *in, const int8_t *signs, float *out, uint32_t len) {
    const float inv_s = 1.0f / sqrtf(128.0f);
    for (uint32_t cb = 0; cb < len; cb += 128u) {
        float buf[128];
        for (uint32_t i = 0; i < 128u; ++i) buf[i] = in[cb + i] * (float)signs[i];
        for (uint32_t h = 1u; h < 128u; h <<= 1u) {
            for (uint32_t b = 0; b < 128u; b += (h << 1u)) {
                for (uint32_t i = 0; i < h; ++i) {
                    float a = buf[b + i];
                    float c = buf[b + i + h];
                    buf[b + i] = a + c;
                    buf[b + i + h] = a - c;
                }
            }
        }
        for (uint32_t i = 0; i < 128u; ++i) out[cb + i] = buf[i] * inv_s;
    }
}

/* Exact model of moe_ptq_gate_up_rot_mb(_sc/_bc).comp for a given (wg_size, sg_size). */
static void sim_fused_rot_mb(
    const float *x_all, const uint32_t *x_idx, const uint32_t *out_rows, uint32_t cnt,
    const uint32_t *w_mat, uint32_t planes, int is_bitcos,
    const uint32_t *sc_u, uint32_t gu_rank, const float *z_tile,
    const int8_t *signs, float *hr_all, uint32_t wg_size, uint32_t sg_size)
{
    const float inv_s = 1.0f / sqrtf(128.0f);
    const uint32_t n_halves = wg_size >> 5u;
    const uint32_t n_iters = 128u / n_halves;
    const uint32_t n_waves = wg_size >> 6u;

    for (uint32_t wg_x = 0; wg_x < MI / 128u; ++wg_x) {
        uint32_t col_base = wg_x * 128u;
        float sh[4][128];
        memset(sh, 0, sizeof(sh));

        for (uint32_t iter = 0; iter < n_iters; ++iter) {
            for (uint32_t h32 = 0; h32 < n_halves; ++h32) {
                uint32_t c_off = iter * n_halves + h32;
                float hcol[4] = {0, 0, 0, 0};
                eval_col_mb(x_all, x_idx, cnt, w_mat, planes, is_bitcos, sc_u, gu_rank, z_tile, col_base + c_off, hcol);
                for (uint32_t ti = 0; ti < cnt; ++ti) sh[ti][c_off] = hcol[ti];
            }
        }

        /* Exact multi-pass rotation epilogue matching moe_ptq_gate_up_rot_mb.comp */
        for (uint32_t pass = 0; pass < cnt; pass += n_waves) {
            float v0[4][64], v1[4][64], tmp0[64], tmp1[64];
            for (uint32_t wl = 0; wl < n_waves; ++wl) {
                uint32_t w = pass + wl;
                if (w >= cnt) continue;
                for (uint32_t lt = 0; lt < 64u; ++lt) {
                    v0[wl][lt] = sh[w][lt] * (float)signs[lt];
                    v1[wl][lt] = sh[w][lt + 64u] * (float)signs[lt + 64u];
                }
                for (uint32_t h = 1u; h <= 16u; h <<= 1u) {
                    for (uint32_t lt = 0; lt < 64u; ++lt) {
                        float sgn = ((lt & h) == 0u) ? 1.0f : -1.0f;
                        tmp0[lt] = fmaf(sgn, v0[wl][lt], v0[wl][lt ^ h]);
                        tmp1[lt] = fmaf(sgn, v1[wl][lt], v1[wl][lt ^ h]);
                    }
                    memcpy(v0[wl], tmp0, sizeof(tmp0));
                    memcpy(v1[wl], tmp1, sizeof(tmp1));
                }
                if (sg_size >= 64u) {
                    for (uint32_t lt = 0; lt < 64u; ++lt) {
                        float sgn = ((lt & 32u) == 0u) ? 1.0f : -1.0f;
                        tmp0[lt] = fmaf(sgn, v0[wl][lt], v0[wl][lt ^ 32u]);
                        tmp1[lt] = fmaf(sgn, v1[wl][lt], v1[wl][lt ^ 32u]);
                    }
                    memcpy(v0[wl], tmp0, sizeof(tmp0));
                    memcpy(v1[wl], tmp1, sizeof(tmp1));
                } else {
                    for (uint32_t lt = 0; lt < 64u; ++lt) {
                        sh[w][lt] = v0[wl][lt];
                        sh[w][lt + 64u] = v1[wl][lt];
                    }
                    for (uint32_t lt = 0; lt < 64u; ++lt) {
                        float sgn = ((lt & 32u) == 0u) ? 1.0f : -1.0f;
                        v0[wl][lt] = fmaf(sgn, v0[wl][lt], sh[w][lt ^ 32u]);
                        v1[wl][lt] = fmaf(sgn, v1[wl][lt], sh[w][(lt ^ 32u) + 64u]);
                    }
                }
                uint32_t out_base = out_rows[w] * MI + col_base;
                for (uint32_t lt = 0; lt < 64u; ++lt) {
                    float a = v0[wl][lt] + v1[wl][lt];
                    float b = v0[wl][lt] - v1[wl][lt];
                    hr_all[out_base + lt] = a * inv_s;
                    hr_all[out_base + lt + 64u] = b * inv_s;
                }
            }
        }
    }
}

static int test_pow3_and_swar(void) {
    const uint32_t exp_p3[5] = { 1u, 3u, 9u, 27u, 81u };
    for (uint32_t i = 0; i < 5u; ++i) {
        if (pow3_u(i) != exp_p3[i]) {
            fprintf(stderr, "FAIL: pow3_u(%u) = %u != %u\n", i, pow3_u(i), exp_p3[i]);
            return 1;
        }
    }
    int8_t trits[128];
    for (int trial = 0; trial < 32; ++trial) {
        for (int i = 0; i < 128; ++i) trits[i] = (int8_t)((int)(xorshift32() % 3u) - 1);
        uint32_t blk[7];
        pack_ptq1_block(trits, f32_to_f16(0.25f), blk);
        for (uint32_t lane = 0; lane < 32u; ++lane) {
            LaneMap m = lane_map(lane);
            float dec[4];
            lane_trits_swar(blk[m.word], m, dec);
            for (int j = 0; j < 4; ++j) {
                float want = (float)(trits[lane * 4u + (uint32_t)j] + 1);
                if (dec[j] != want) {
                    fprintf(stderr, "FAIL: swar decode mismatch trial=%d lane=%u j=%d got=%g want=%g\n",
                            trial, lane, j, dec[j], want);
                    return 1;
                }
            }
        }
    }
    return 0;
}

int main(void) {
    if (test_pow3_and_swar() != 0) return 1;

    float *x_all = (float *)malloc(4u * D * sizeof(float));
    int8_t *t1 = (int8_t *)malloc((size_t)(2u * MI) * D);
    int8_t *t2 = (int8_t *)malloc((size_t)(2u * MI) * D);
    uint16_t *s1 = (uint16_t *)malloc((size_t)(2u * MI) * NB * sizeof(uint16_t));
    uint16_t *s2 = (uint16_t *)malloc((size_t)(2u * MI) * NB * sizeof(uint16_t));
    uint32_t *w_ptq1 = (uint32_t *)malloc((size_t)(2u * MI) * NB * 7u * sizeof(uint32_t));
    uint32_t *w_ptq2 = (uint32_t *)malloc((size_t)(2u * MI) * NB * 14u * sizeof(uint32_t));
    uint32_t *sc_u = (uint32_t *)malloc((size_t)(2u * MI) * 4u * sizeof(uint32_t));
    float *z_tile = (float *)malloc(4u * 128u * sizeof(float));
    int8_t signs[128];
    if (!x_all || !t1 || !t2 || !s1 || !s2 || !w_ptq1 || !w_ptq2 || !sc_u || !z_tile) {
        fprintf(stderr, "OOM\n");
        return 1;
    }

    for (uint32_t i = 0; i < 4u * D; ++i) x_all[i] = rand_f32(1.5f);
    for (uint32_t i = 0; i < 128u; ++i) signs[i] = (xorshift32() & 1u) ? 1 : -1;
    for (uint32_t i = 0; i < 4u * 128u; ++i) z_tile[i] = rand_f32(0.25f);
    for (uint32_t i = 0; i < 2u * MI * 4u; ++i) sc_u[i] = xorshift32();

    for (uint32_t r = 0; r < 2u * MI; ++r) {
        for (uint32_t i = 0; i < D; ++i) {
            if (r == 0u) {
                t1[r * D + i] = 0; /* adversarial all-zero row for BITCOS */
            } else if (r == 1u) {
                t1[r * D + i] = (xorshift32() & 1u) ? 1 : -1; /* adversarial all-nonzero row */
            } else {
                t1[r * D + i] = (int8_t)((int)(xorshift32() % 3u) - 1);
            }
            t2[r * D + i] = (int8_t)((int)(xorshift32() % 3u) - 1);
        }
        for (uint32_t b = 0; b < NB; ++b) {
            s1[r * NB + b] = f32_to_f16(0.02f + fabsf(rand_f32(0.08f)));
            s2[r * NB + b] = f32_to_f16(0.01f + fabsf(rand_f32(0.04f)));
            pack_ptq1_block(t1 + r * D + b * 128u, s1[r * NB + b], w_ptq1 + (r * NB + b) * 7u);
            pack_ptq1_block(t1 + r * D + b * 128u, s1[r * NB + b], w_ptq2 + (r * NB + b) * 14u);
            pack_ptq1_block(t2 + r * D + b * 128u, s2[r * NB + b], w_ptq2 + (r * NB + b) * 14u + 7u);
        }
    }
    uint32_t bc_words = 0;
    uint32_t *w_bc = encode_bitcos_matrix(t1, s1, 2u * MI, NB, &bc_words);

    const uint32_t x_idx[4] = { 3u, 0u, 2u, 1u };
    const uint32_t out_rows[4] = { 7u, 2u, 5u, 0u };
    const uint32_t max_row = 8u;
    float *ref_h = (float *)calloc(max_row * MI, sizeof(float));
    float *ref_hr = (float *)calloc(max_row * MI, sizeof(float));
    float *got_hr = (float *)calloc(max_row * MI, sizeof(float));

    const uint32_t wg_sizes[3] = { 256u, 128u, 64u };
    const uint32_t sg_sizes[2] = { 64u, 32u };
    const uint32_t sc_ranks[3] = { 0u, 64u, 128u };
    int cases_checked = 0;

    for (int mode = 0; mode < 3; ++mode) {
        const uint32_t *w_mat = (mode == 0) ? w_ptq1 : (mode == 1) ? w_ptq2 : w_bc;
        uint32_t planes = (mode == 1) ? 2u : 1u;
        int is_bc = (mode == 2);
        for (int ri = 0; ri < 3; ++ri) {
            uint32_t gu_rank = sc_ranks[ri];
            for (uint32_t cnt = 1u; cnt <= 4u; ++cnt) {
                /* Baseline: unfused moe_ptq_gate_up_mb(_sc/_bc) + ts_rot(n=128) */
                memset(ref_h, 0, max_row * MI * sizeof(float));
                memset(ref_hr, 0, max_row * MI * sizeof(float));
                for (uint32_t col = 0; col < MI; ++col) {
                    float hcol[4] = {0, 0, 0, 0};
                    eval_col_mb(x_all, x_idx, cnt, w_mat, planes, is_bc, sc_u, gu_rank, z_tile, col, hcol);
                    for (uint32_t ti = 0; ti < cnt; ++ti) ref_h[out_rows[ti] * MI + col] = hcol[ti];
                }
                for (uint32_t ti = 0; ti < cnt; ++ti) {
                    ref_ts_rot_128(ref_h + out_rows[ti] * MI, signs, ref_hr + out_rows[ti] * MI, MI);
                }

                for (int wi = 0; wi < 3; ++wi) {
                    for (int si = 0; si < 2; ++si) {
                        memset(got_hr, 0, max_row * MI * sizeof(float));
                        sim_fused_rot_mb(x_all, x_idx, out_rows, cnt, w_mat, planes, is_bc,
                                         sc_u, gu_rank, z_tile, signs, got_hr, wg_sizes[wi], sg_sizes[si]);
                        if (memcmp(ref_hr, got_hr, max_row * MI * sizeof(float)) != 0) {
                            fprintf(stderr, "FAIL: mismatch mode=%d rank=%u cnt=%u wg=%u sg=%u\n",
                                    mode, gu_rank, cnt, wg_sizes[wi], sg_sizes[si]);
                            return 1;
                        }
                        cases_checked++;
                    }
                }
            }
        }
    }

    free(ref_h); free(ref_hr); free(got_hr);
    free(w_bc); free(x_all); free(t1); free(t2); free(s1); free(s2);
    free(w_ptq1); free(w_ptq2); free(sc_u); free(z_tile);
    printf("ts_fuse_rot_mid_read_cpu_test: PASS (%d cases, 0 ULP across PTQ1/PTQ2/BITCOS x sc={0,64,128} x cnt={1..4} x WG={256,128,64} x sg={64,32})\n",
           cases_checked);
    return 0;
}
