/*
 * Host Vulkan GPU 0-ULP differential test for 8-bit scale codebook (CB8) MoE shaders.
 *
 * Compares all 20 CB8 shaders against their FP16-scale baseline shaders using the exact
 * same codebook FP16 scale values on real Qwen4 dimensions (D=2048, MI=512):
 *   - 8 PTQ+CB8 shaders:      moe_ptq_{gate_up,down}_{m2,m2_sc,mb,mb_sc}_cb8.spv
 *   - 8 BITCOS+CB8 shaders:   moe_ptq_{gate_up,down}_{m2,m2_sc,mb,mb_sc}_bc_cb8.spv
 *   - 4 IDOT v2+CB8 shaders:  moe_ptq_{gate_up,down}_idot_v2_mb{,_sc}_cb8.spv (grains 0/1/2, cnt=1..8)
 *
 * Coverage:
 *   - All 4 weight SSBOs (W0..W3) and non-zero word offsets
 *   - Multiple distinct cb_layer indices (0, 17, 40) with distinct per-layer-per-plane codebooks
 *   - Mixed 1-plane (ptq1_cb8 / bitcos1_cb8) and 2-plane (ptq2_cb8) experts
 *   - 2-plane both cnt>=2 fused path and cnt==1 fallback path
 *   - All sidecar rank tiers (0/0, 64/16, 128/32)
 *   - Single-token and token-pair M2, batched MB (cnt=1..4), and IDOT v2 MB (cnt=1..8)
 *   - Adversarial rows (all-zero, all-nonzero, sign-word wraps, scale-index byte lanes 0..3)
 *
 * Acceptance: literally 0 differing bits (0 ULP) across every FP32 and BF16 output element.
 */
#include "vk_layer0.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    D = 2048,
    MI = 512,
    TOPK = 8,
    NB_GU = D / 128,
    NB_DN = MI / 128,
    N_LAYERS = 41,
    CB_PLANES = 2,
    CB_ENTRIES = 256,
};

typedef struct { uint32_t n_uniq, topk, n, k; } PcTsM2;
typedef struct { uint32_t n_uniq, topk, n, k, cb_layer; } PcTsM2Cb8;
typedef struct { uint32_t n_tiles, n, k, cb_layer; } PcTsMb;
typedef struct { uint32_t n_tiles, n, k; } PcTsMbV2;
typedef struct { uint32_t n_tiles, n, k, cb_layer; } PcTsMbV2Cb8;
typedef struct { uint32_t n_uniq, topk, k, other_dim, mode; } PcScProjM2;
typedef struct { uint32_t n_tiles, k, other_dim, mode, _pad; } PcScProjMb;

static uint64_t rng_state = 0x20261226CB8001ULL;
static uint32_t xorshift32(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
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
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            float v = ldexpf((float)mant, -24);
            return sign ? -v : v;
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

static uint32_t encode_sinfo(uint32_t words, uint32_t buf_id, int two_planes) {
    uint32_t bit29 = (buf_id & 2u) ? (1u << 29) : 0u;
    uint32_t bit30 = two_planes ? (1u << 30) : 0u;
    uint32_t bit31 = (buf_id & 1u) ? (1u << 31) : 0u;
    return (words & 0x1FFFFFFFu) | bit29 | bit30 | bit31;
}

static size_t cb8_row_words(size_t nb) {
    return nb * 6u + (nb >> 1u) + ((nb + 3u) >> 2u);
}

static void pack_ptq1_trit_bytes(const int8_t trits[128], uint8_t out26[26]) {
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
            out26[parts[pi].first + m] = (uint8_t)((q * 256u + 242u) / 243u);
        }
    }
}

static void pack_ptq1_block(const int8_t trits[128], uint16_t scale_f16, uint8_t out[28]) {
    pack_ptq1_trit_bytes(trits, out);
    out[26] = (uint8_t)(scale_f16 & 0xFFu);
    out[27] = (uint8_t)(scale_f16 >> 8);
}

static void pack_ptq1_cb8_row_plane(const int8_t *trits_row, const uint8_t *idx_row, size_t nb, uint32_t *dst_words) {
    size_t body_w = nb * 6u;
    size_t tail_w = nb >> 1u;
    size_t rw = cb8_row_words(nb);
    memset(dst_words, 0, rw * 4u);
    for (size_t b = 0; b < nb; ++b) {
        uint8_t tb[26];
        pack_ptq1_trit_bytes(trits_row + b * 128u, tb);
        for (size_t wi = 0; wi < 6u; ++wi) {
            dst_words[b * 6u + wi] =
                (uint32_t)tb[wi * 4u + 0u] |
                ((uint32_t)tb[wi * 4u + 1u] << 8) |
                ((uint32_t)tb[wi * 4u + 2u] << 16) |
                ((uint32_t)tb[wi * 4u + 3u] << 24);
        }
        uint32_t tail16 = (uint32_t)tb[24] | ((uint32_t)tb[25] << 8);
        dst_words[body_w + (b >> 1u)] |= tail16 << ((b & 1u) * 16u);
        dst_words[body_w + tail_w + (b >> 2u)] |= ((uint32_t)idx_row[b]) << ((b & 3u) * 8u);
    }
}

static uint8_t *encode_ptq1_matrix(const int8_t *trits, const uint16_t *scales, size_t rows, size_t cols, size_t *out_bytes) {
    size_t nb = cols / 128u;
    *out_bytes = rows * nb * 28u;
    uint8_t *buf = (uint8_t *)calloc(1, *out_bytes);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            pack_ptq1_block(trits + (r * cols + b * 128u), scales[r * nb + b], buf + (r * nb + b) * 28u);
        }
    }
    return buf;
}

static uint8_t *encode_ptq2_matrix(const int8_t *t1, const uint16_t *s1, const int8_t *t2, const uint16_t *s2,
                                   size_t rows, size_t cols, size_t *out_bytes) {
    size_t nb = cols / 128u;
    *out_bytes = rows * nb * 56u;
    uint8_t *buf = (uint8_t *)calloc(1, *out_bytes);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            uint8_t *dst = buf + (r * nb + b) * 56u;
            pack_ptq1_block(t1 + (r * cols + b * 128u), s1[r * nb + b], dst);
            pack_ptq1_block(t2 + (r * cols + b * 128u), s2[r * nb + b], dst + 28u);
        }
    }
    return buf;
}

static uint8_t *encode_ptq1_cb8_matrix(const int8_t *trits, const uint8_t *idxs, size_t rows, size_t cols, size_t *out_bytes) {
    size_t nb = cols / 128u;
    size_t rw = cb8_row_words(nb);
    *out_bytes = rows * rw * 4u;
    uint32_t *buf = (uint32_t *)calloc(rows * rw, sizeof(uint32_t));
    for (size_t r = 0; r < rows; ++r) {
        pack_ptq1_cb8_row_plane(trits + r * cols, idxs + r * nb, nb, buf + r * rw);
    }
    return (uint8_t *)buf;
}

static uint8_t *encode_ptq2_cb8_matrix(const int8_t *t1, const uint8_t *i1, const int8_t *t2, const uint8_t *i2,
                                       size_t rows, size_t cols, size_t *out_bytes) {
    size_t nb = cols / 128u;
    size_t rw = cb8_row_words(nb);
    *out_bytes = rows * 2u * rw * 4u;
    uint32_t *buf = (uint32_t *)calloc(rows * 2u * rw, sizeof(uint32_t));
    for (size_t r = 0; r < rows; ++r) {
        pack_ptq1_cb8_row_plane(t1 + r * cols, i1 + r * nb, nb, buf + (2u * r + 0u) * rw);
        pack_ptq1_cb8_row_plane(t2 + r * cols, i2 + r * nb, nb, buf + (2u * r + 1u) * rw);
    }
    return (uint8_t *)buf;
}

static uint8_t *encode_bitcos1_cb8_matrix(const int8_t *trits, const uint8_t *idxs, size_t rows, size_t cols, size_t *out_bytes) {
    size_t nb = cols / 128u;
    size_t nz_words = rows * nb * 4u;
    size_t sc_words = (rows * nb + 3u) >> 2u;
    uint32_t *row_offs = (uint32_t *)calloc(rows, sizeof(uint32_t));
    uint32_t *nz = (uint32_t *)calloc(nz_words, sizeof(uint32_t));
    uint32_t *sc = (uint32_t *)calloc(sc_words, sizeof(uint32_t));
    size_t max_sign_words = ((rows * cols) >> 5u) + 2u;
    uint32_t *signs = (uint32_t *)calloc(max_sign_words, sizeof(uint32_t));
    uint32_t total_nnz = 0;

    for (size_t r = 0; r < rows; ++r) {
        row_offs[r] = total_nnz;
        for (size_t b = 0; b < nb; ++b) {
            size_t sc_idx = r * nb + b;
            sc[sc_idx >> 2u] |= ((uint32_t)idxs[sc_idx]) << ((sc_idx & 3u) * 8u);
            for (size_t wi = 0; wi < 4u; ++wi) {
                uint32_t m = 0;
                for (size_t bi = 0; bi < 32u; ++bi) {
                    int8_t v = trits[r * cols + b * 128u + wi * 32u + bi];
                    if (v != 0) {
                        m |= (1u << bi);
                        if (v > 0) signs[total_nnz >> 5u] |= (1u << (total_nnz & 31u));
                        total_nnz++;
                    }
                }
                nz[(r * nb + b) * 4u + wi] = m;
            }
        }
    }
    size_t sign_words = (total_nnz >> 5u) + 2u;
    size_t total_words = 1u + rows + nz_words + sc_words + sign_words;
    *out_bytes = total_words * 4u;
    uint32_t *out = (uint32_t *)calloc(total_words, sizeof(uint32_t));
    size_t p = 0;
    out[p++] = (uint32_t)total_words;
    memcpy(out + p, row_offs, rows * 4u); p += rows;
    memcpy(out + p, nz, nz_words * 4u); p += nz_words;
    memcpy(out + p, sc, sc_words * 4u); p += sc_words;
    memcpy(out + p, signs, sign_words * 4u); p += sign_words;
    free(row_offs); free(nz); free(sc); free(signs);
    return (uint8_t *)out;
}

/* CPU expand-on-load helpers mirroring ts_gears.zig (ptq1_cb8/ptq2_cb8/bitcos1_cb8 -> ptq1_0/ptq2_0). */
static void expand_ptq1_cb8_to_ptq1(const uint8_t *src, const uint16_t cb0[256], size_t rows, size_t cols, uint8_t *dst) {
    size_t nb = cols / 128u;
    size_t src_rb = cb8_row_words(nb) * 4u;
    size_t dst_rb = nb * 28u;
    size_t body_b = nb * 24u;
    size_t sc_off = body_b + nb * 2u;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t *sr = src + r * src_rb;
        uint8_t *dr = dst + r * dst_rb;
        const uint8_t *tails = sr + body_b;
        const uint8_t *idxs = sr + sc_off;
        for (size_t b = 0; b < nb; ++b) {
            uint8_t *ob = dr + b * 28u;
            memcpy(ob, sr + b * 24u, 24u);
            ob[24] = tails[b * 2u + 0u];
            ob[25] = tails[b * 2u + 1u];
            uint16_t sc = cb0[idxs[b]];
            ob[26] = (uint8_t)(sc & 0xFFu);
            ob[27] = (uint8_t)(sc >> 8u);
        }
    }
}

static void expand_ptq2_cb8_to_ptq2(const uint8_t *src, const uint16_t cb0[256], const uint16_t cb1[256], size_t rows, size_t cols, uint8_t *dst) {
    size_t nb = cols / 128u;
    size_t plane_b = cb8_row_words(nb) * 4u;
    size_t src_rb = plane_b * 2u;
    size_t dst_rb = nb * 56u;
    size_t body_b = nb * 24u;
    size_t sc_off = body_b + nb * 2u;
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t *s0 = src + r * src_rb;
        const uint8_t *s1 = s0 + plane_b;
        uint8_t *dr = dst + r * dst_rb;
        for (size_t b = 0; b < nb; ++b) {
            uint8_t *ob = dr + b * 56u;
            memcpy(ob, s0 + b * 24u, 24u);
            ob[24] = s0[body_b + b * 2u + 0u];
            ob[25] = s0[body_b + b * 2u + 1u];
            uint16_t d0 = cb0[s0[sc_off + b]];
            ob[26] = (uint8_t)(d0 & 0xFFu);
            ob[27] = (uint8_t)(d0 >> 8u);
            memcpy(ob + 28u, s1 + b * 24u, 24u);
            ob[52] = s1[body_b + b * 2u + 0u];
            ob[53] = s1[body_b + b * 2u + 1u];
            uint16_t d1 = cb1[s1[sc_off + b]];
            ob[54] = (uint8_t)(d1 & 0xFFu);
            ob[55] = (uint8_t)(d1 >> 8u);
        }
    }
}

static void expand_ptq1_cb8_rows_to_ptq1(const uint8_t *src, const uint16_t cb0[256], size_t rows, size_t cols, size_t r0, size_t r1, uint8_t *dst_rows) {
    (void)rows;
    size_t nb = cols / 128u;
    size_t row_b = cb8_row_words(nb) * 4u;
    size_t body_b = nb * 24u;
    size_t sc_off = body_b + nb * 2u;
    for (size_t r = r0; r < r1; ++r) {
        const uint8_t *sr = src + r * row_b;
        uint8_t *dr = dst_rows + (r - r0) * nb * 28u;
        for (size_t b = 0; b < nb; ++b) {
            uint8_t *ob = dr + b * 28u;
            memcpy(ob, sr + b * 24u, 24u);
            ob[24] = sr[body_b + b * 2u + 0u];
            ob[25] = sr[body_b + b * 2u + 1u];
            uint16_t d = cb0[sr[sc_off + b]];
            ob[26] = (uint8_t)(d & 0xFFu);
            ob[27] = (uint8_t)(d >> 8u);
        }
    }
}

static void expand_ptq2_cb8_rows_to_ptq2(const uint8_t *src, const uint16_t cb0[256], const uint16_t cb1[256], size_t rows, size_t cols, size_t r0, size_t r1, uint8_t *dst_rows) {
    (void)rows;
    size_t nb = cols / 128u;
    size_t p_b = cb8_row_words(nb) * 4u;
    size_t body_b = nb * 24u;
    size_t sc_off = body_b + nb * 2u;
    for (size_t r = r0; r < r1; ++r) {
        const uint8_t *s0 = src + r * 2u * p_b;
        const uint8_t *s1 = s0 + p_b;
        uint8_t *dr = dst_rows + (r - r0) * nb * 56u;
        for (size_t b = 0; b < nb; ++b) {
            uint8_t *ob = dr + b * 56u;
            memcpy(ob, s0 + b * 24u, 24u);
            ob[24] = s0[body_b + b * 2u + 0u];
            ob[25] = s0[body_b + b * 2u + 1u];
            uint16_t d0 = cb0[s0[sc_off + b]];
            ob[26] = (uint8_t)(d0 & 0xFFu);
            ob[27] = (uint8_t)(d0 >> 8u);
            memcpy(ob + 28u, s1 + b * 24u, 24u);
            ob[52] = s1[body_b + b * 2u + 0u];
            ob[53] = s1[body_b + b * 2u + 1u];
            uint16_t d1 = cb1[s1[sc_off + b]];
            ob[54] = (uint8_t)(d1 & 0xFFu);
            ob[55] = (uint8_t)(d1 >> 8u);
        }
    }
}

static void expand_bitcos1_cb8_rows_to_ptq1(const uint8_t *src, const uint16_t cb0[256], size_t rows, size_t cols, size_t r0, size_t r1, uint8_t *dst_rows) {
    const uint32_t *w = (const uint32_t *)src;
    size_t nb = cols / 128u;
    size_t nz_base = 1u + rows;
    size_t sc_base = nz_base + rows * nb * 4u;
    size_t sign_base = sc_base + ((rows * nb + 3u) >> 2u);
    int8_t trits[128];
    for (size_t r = r0; r < r1; ++r) {
        uint32_t sbit = w[1u + r];
        for (size_t b = 0; b < nb; ++b) {
            size_t sc_idx = r * nb + b;
            uint8_t cb_i = (uint8_t)((w[sc_base + (sc_idx >> 2u)] >> ((sc_idx & 3u) * 8u)) & 0xFFu);
            for (size_t wi = 0; wi < 4u; ++wi) {
                uint32_t nz = w[nz_base + (r * nb + b) * 4u + wi];
                for (size_t bi = 0; bi < 32u; ++bi) {
                    if (((nz >> bi) & 1u) == 0u) {
                        trits[wi * 32u + bi] = 0;
                    } else {
                        uint32_t sb = (w[sign_base + (sbit >> 5u)] >> (sbit & 31u)) & 1u;
                        trits[wi * 32u + bi] = sb ? 1 : -1;
                        sbit++;
                    }
                }
            }
            pack_ptq1_block(trits, cb0[cb_i], dst_rows + ((r - r0) * nb + b) * 28u);
        }
    }
}

static void expand_bitcos1_cb8_to_ptq1(const uint8_t *src, const uint16_t cb0[256], size_t rows, size_t cols, uint8_t *dst) {
    expand_bitcos1_cb8_rows_to_ptq1(src, cb0, rows, cols, 0u, rows, dst);
}

static size_t sidecar_size(uint32_t gu_r, uint32_t dn_r) {
    size_t tot = 0;
    if (gu_r > 0) tot += (2u * MI) * (gu_r / 8u) + D * (gu_r / 8u) + gu_r * 2u;
    if (dn_r > 0) tot += D * (dn_r / 2u) + dn_r * (MI / 2u) + dn_r * 4u;
    return tot;
}

static void fill_sidecar(uint8_t *dst, uint32_t gu_r, uint32_t dn_r) {
    size_t p = 0;
    if (gu_r > 0) {
        size_t uv = (2u * MI + D) * (gu_r / 8u);
        for (size_t i = 0; i < uv; ++i) dst[p++] = (uint8_t)(xorshift32() & 0xFFu);
        for (uint32_t i = 0; i < gu_r; ++i) {
            float v = rand_f32(0.02f);
            uint32_t u; memcpy(&u, &v, 4);
            uint16_t bf = (uint16_t)(u >> 16);
            dst[p++] = (uint8_t)(bf & 0xFFu);
            dst[p++] = (uint8_t)(bf >> 8);
        }
    }
    if (dn_r > 0) {
        size_t ba = D * (dn_r / 2u) + dn_r * (MI / 2u);
        for (size_t i = 0; i < ba; ++i) dst[p++] = (uint8_t)(xorshift32() & 0xFFu);
        for (uint32_t i = 0; i < dn_r; ++i) {
            float v = rand_f32(0.01f);
            memcpy(dst + p, &v, 4);
            p += 4;
        }
    }
}

static void fill_trits_and_idxs(int8_t *trits, uint8_t *idxs, size_t rows, size_t cols, uint32_t zero_permille, int adversarial) {
    size_t nb = cols / 128u;
    for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) {
            if (adversarial && r == 0) {
                trits[r * cols + c] = 0;
            } else if (adversarial && r == 1) {
                trits[r * cols + c] = (c & 1u) ? -1 : 1;
            } else if (adversarial && r == 2 && c < 40) {
                trits[r * cols + c] = (c < 35) ? ((c % 3u == 0u) ? 1 : -1) : 0;
            } else if (adversarial && r == rows - 1) {
                trits[r * cols + c] = 0;
            } else {
                uint32_t u = xorshift32() % 1000u;
                trits[r * cols + c] = (u < zero_permille) ? 0 : ((u & 1u) ? 1 : -1);
            }
        }
        for (size_t b = 0; b < nb; ++b) {
            /* Exercise every codebook index 0..255 and every byte lane 0..3. */
            idxs[r * nb + b] = (uint8_t)((r * 37u + b * 73u + (xorshift32() & 0xFFu)) & 0xFFu);
        }
    }
}

static void map_idxs_to_f16(const uint8_t *idxs, const uint16_t *cb_plane, size_t n, uint16_t *out_f16) {
    for (size_t i = 0; i < n; ++i) out_f16[i] = cb_plane[idxs[i]];
}

static int8_t cpu_quant_rne(float x) {
    if (isnan(x) || isinf(x)) return 0;
    float r = rintf(x);
    if (r > 127.0f) return 127;
    if (r < -127.0f) return -127;
    return (int8_t)r;
}

static void cpu_quant_vec(const float *x, uint32_t k, uint32_t grain, int8_t *q_out, float *sc_out) {
    if (grain == 0) {
        float amax = 0.0f;
        for (uint32_t i = 0; i < k; ++i) { float a = fabsf(x[i]); if (a > amax) amax = a; }
        float sc = (amax == 0.0f) ? 0.0f : (amax / 127.0f);
        float inv = (amax == 0.0f) ? 0.0f : (127.0f / amax);
        sc_out[0] = sc;
        for (uint32_t i = 0; i < k; ++i) q_out[i] = (amax == 0.0f) ? 0 : cpu_quant_rne(x[i] * inv);
    } else {
        uint32_t gsz = (grain == 1) ? 128u : 32u;
        uint32_t ng = k / gsz;
        for (uint32_t g = 0; g < ng; ++g) {
            float amax = 0.0f;
            for (uint32_t j = 0; j < gsz; ++j) { float a = fabsf(x[g * gsz + j]); if (a > amax) amax = a; }
            float sc = (amax == 0.0f) ? 0.0f : (amax / 127.0f);
            float inv = (amax == 0.0f) ? 0.0f : (127.0f / amax);
            sc_out[g] = sc;
            for (uint32_t j = 0; j < gsz; ++j) {
                q_out[g * gsz + j] = (amax == 0.0f) ? 0 : cpu_quant_rne(x[g * gsz + j] * inv);
            }
        }
    }
}

static uint32_t *load_spv(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FATAL: cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t *buf = (uint32_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "FATAL: short read %s\n", path); exit(2); }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static int compare_exact(const char *name, const void *a, const void *b, size_t bytes, int is_bf16) {
    if (memcmp(a, b, bytes) == 0) {
        printf("  [PASS] %-40s 0 differing bits (%zu bytes)\n", name, bytes);
        return 0;
    }
    size_t diffs = 0;
    if (is_bf16) {
        const uint16_t *pa = (const uint16_t *)a, *pb = (const uint16_t *)b;
        for (size_t i = 0; i < bytes / 2u; ++i) {
            if (pa[i] != pb[i]) {
                if (diffs < 8) fprintf(stderr, "    diff[%zu]: ref=0x%04x cb8=0x%04x\n", i, pa[i], pb[i]);
                diffs++;
            }
        }
    } else {
        const uint32_t *pa = (const uint32_t *)a, *pb = (const uint32_t *)b;
        for (size_t i = 0; i < bytes / 4u; ++i) {
            if (pa[i] != pb[i]) {
                float fa, fb; memcpy(&fa, &pa[i], 4); memcpy(&fb, &pb[i], 4);
                if (diffs < 8) fprintf(stderr, "    diff[%zu]: ref=%.8g (0x%08x) cb8=%.8g (0x%08x)\n", i, fa, pa[i], fb, pb[i]);
                diffs++;
            }
        }
    }
    fprintf(stderr, "  [FAIL] %-40s %zu differing elements!\n", name, diffs);
    return 1;
}

typedef struct {
    int8_t *t1_gu, *t1_dn, *t2_gu, *t2_dn;
    uint8_t *i1_gu, *i1_dn, *i2_gu, *i2_dn;
    uint8_t *sc_buf;
    size_t sc_b;
    uint32_t buf_id, byte_off, gu_r, dn_r;
    int two;
} ExpertRaw;

int main(void) {
    const char *dir = "engine/vulkan_m1/shaders/spv";
    const struct { uint32_t id; const char *file; uint32_t bindings; uint32_t pc; } specs[] = {
        /* Baselines + sidecar projection */
        { VK_PIPE_TS_GATE_UP_M2,               "moe_ptq_gate_up_m2.spv",                 8, 16 },
        { VK_PIPE_TS_DOWN_M2,                  "moe_ptq_down_m2.spv",                    8, 16 },
        { VK_PIPE_TS_GATE_UP_M2_SC,            "moe_ptq_gate_up_m2_sc.spv",             10, 16 },
        { VK_PIPE_TS_DOWN_M2_SC,               "moe_ptq_down_m2_sc.spv",                10, 16 },
        { VK_PIPE_TS_GATE_UP_MB,               "moe_ptq_gate_up_mb.spv",                 9, 16 },
        { VK_PIPE_TS_DOWN_MB,                  "moe_ptq_down_mb.spv",                    9, 16 },
        { VK_PIPE_TS_GATE_UP_MB_SC,            "moe_ptq_gate_up_mb_sc.spv",             11, 16 },
        { VK_PIPE_TS_DOWN_MB_SC,               "moe_ptq_down_mb_sc.spv",                11, 16 },
        { VK_PIPE_TS_SC_PROJ_M2,               "moe_sc_proj_m2.spv",                     9, 20 },
        { VK_PIPE_TS_SC_PROJ_MB,               "moe_sc_proj_mb.spv",                    10, 20 },
        { VK_PIPE_TS_GATE_UP_IDOT_V2_MB,       "moe_ptq_gate_up_idot_v2_mb.spv",        10, 12 },
        { VK_PIPE_TS_DOWN_IDOT_V2_MB,          "moe_ptq_down_idot_v2_mb.spv",           10, 12 },
        { VK_PIPE_TS_GATE_UP_IDOT_V2_MB_SC,    "moe_ptq_gate_up_idot_v2_mb_sc.spv",     12, 12 },
        { VK_PIPE_TS_DOWN_IDOT_V2_MB_SC,       "moe_ptq_down_idot_v2_mb_sc.spv",        12, 12 },
        /* 8 PTQ+CB8 */
        { VK_PIPE_TS_GATE_UP_M2_CB8,           "moe_ptq_gate_up_m2_cb8.spv",             9, 20 },
        { VK_PIPE_TS_DOWN_M2_CB8,              "moe_ptq_down_m2_cb8.spv",                9, 20 },
        { VK_PIPE_TS_GATE_UP_MB_CB8,           "moe_ptq_gate_up_mb_cb8.spv",            10, 16 },
        { VK_PIPE_TS_DOWN_MB_CB8,              "moe_ptq_down_mb_cb8.spv",               10, 16 },
        { VK_PIPE_TS_GATE_UP_M2_SC_CB8,        "moe_ptq_gate_up_m2_sc_cb8.spv",         11, 20 },
        { VK_PIPE_TS_DOWN_M2_SC_CB8,           "moe_ptq_down_m2_sc_cb8.spv",            11, 20 },
        { VK_PIPE_TS_GATE_UP_MB_SC_CB8,        "moe_ptq_gate_up_mb_sc_cb8.spv",         12, 16 },
        { VK_PIPE_TS_DOWN_MB_SC_CB8,           "moe_ptq_down_mb_sc_cb8.spv",            12, 16 },
        /* 8 BITCOS+CB8 */
        { VK_PIPE_TS_GATE_UP_M2_BC_CB8,        "moe_ptq_gate_up_m2_bc_cb8.spv",          9, 20 },
        { VK_PIPE_TS_DOWN_M2_BC_CB8,           "moe_ptq_down_m2_bc_cb8.spv",             9, 20 },
        { VK_PIPE_TS_GATE_UP_MB_BC_CB8,        "moe_ptq_gate_up_mb_bc_cb8.spv",         10, 16 },
        { VK_PIPE_TS_DOWN_MB_BC_CB8,           "moe_ptq_down_mb_bc_cb8.spv",            10, 16 },
        { VK_PIPE_TS_GATE_UP_M2_SC_BC_CB8,     "moe_ptq_gate_up_m2_sc_bc_cb8.spv",      11, 20 },
        { VK_PIPE_TS_DOWN_M2_SC_BC_CB8,        "moe_ptq_down_m2_sc_bc_cb8.spv",         11, 20 },
        { VK_PIPE_TS_GATE_UP_MB_SC_BC_CB8,     "moe_ptq_gate_up_mb_sc_bc_cb8.spv",      12, 16 },
        { VK_PIPE_TS_DOWN_MB_SC_BC_CB8,        "moe_ptq_down_mb_sc_bc_cb8.spv",         12, 16 },
        /* 4 IDOT v2+CB8 */
        { VK_PIPE_TS_GATE_UP_IDOT_V2_MB_CB8,   "moe_ptq_gate_up_idot_v2_mb_cb8.spv",    11, 16 },
        { VK_PIPE_TS_DOWN_IDOT_V2_MB_CB8,      "moe_ptq_down_idot_v2_mb_cb8.spv",       11, 16 },
        { VK_PIPE_TS_GATE_UP_IDOT_V2_MB_SC_CB8,"moe_ptq_gate_up_idot_v2_mb_sc_cb8.spv",  13, 16 },
        { VK_PIPE_TS_DOWN_IDOT_V2_MB_SC_CB8,   "moe_ptq_down_idot_v2_mb_sc_cb8.spv",     13, 16 },
    };
    const size_t n_specs = sizeof(specs) / sizeof(specs[0]);

    TfVkSpv pipes[VK_PIPE_COUNT];
    memset(pipes, 0, sizeof(pipes));
    uint32_t *spv_mem[64] = {0};
    for (size_t i = 0; i < n_specs; ++i) {
        char path[512];
        snprintf(path, sizeof(path), "%s/%s", dir, specs[i].file);
        size_t len = 0;
        spv_mem[i] = load_spv(path, &len);
        pipes[specs[i].id] = (TfVkSpv){ spv_mem[i], len, specs[i].bindings, specs[i].pc };
    }

    void *vk = tf_vk_l0_open_ephemeral(pipes, VK_PIPE_COUNT);
    if (!vk) { fprintf(stderr, "FATAL: tf_vk_l0_open_ephemeral failed\n"); return 2; }

    /* Compile the 16 non-IDOT lazy CB8/BC_CB8 pipelines. */
    for (uint32_t pid = VK_PIPE_TS_GATE_UP_M2_CB8; pid <= VK_PIPE_TS_DOWN_MB_SC_BC_CB8; ++pid) {
        if (tf_vk_l0_compile_pipe(vk, pid) != 0) {
            fprintf(stderr, "FATAL: compile pipe %u failed\n", pid);
            return 2;
        }
    }

    /* Build 41 layers x 2 planes x 256 FP16 codebooks with distinct per-(layer,plane) values. */
    uint16_t *cb_f16 = (uint16_t *)malloc((size_t)N_LAYERS * CB_PLANES * CB_ENTRIES * sizeof(uint16_t));
    void *cb_f32_p = NULL;
    int32_t b_cb = tf_vk_l0_alloc(vk, (size_t)N_LAYERS * CB_PLANES * CB_ENTRIES * sizeof(float), &cb_f32_p);
    float *cb_f32 = (float *)cb_f32_p;
    for (uint32_t L = 0; L < N_LAYERS; ++L) {
        for (uint32_t p = 0; p < CB_PLANES; ++p) {
            for (uint32_t i = 0; i < CB_ENTRIES; ++i) {
                /* Keep each (L, p) table well-separated so wrong layer/plane lookup fails immediately. */
                float base = (p == 0 ? 0.008f : 0.0025f) * (1.0f + 0.03f * (float)L);
                float val = base * (0.2f + 2.5f * ((float)i / 255.0f)) + fabsf(rand_f32(0.001f));
                uint16_t h = f32_to_f16(val);
                size_t idx = ((size_t)L * CB_PLANES + p) * CB_ENTRIES + i;
                cb_f16[idx] = h;
                cb_f32[idx] = f16_to_f32(h);
            }
        }
    }

    /* 5 experts across W0..W3:
     *   0: W0, 1p, sc 64/16, adversarial
     *   1: W1, 1p, sc 128/32
     *   2: W3, 1p, sc 0/0, high sparsity
     *   3: W2, 2p, sc 0/0 (tested in both cnt>=2 and cnt==1 paths!)
     *   4: W2, 2p, sc 64/16 (non-zero offset in W2, tests 2p+sidecar+cnt>=2)
     */
    const struct { uint32_t buf_id; uint32_t byte_off; int two; uint32_t gu_r; uint32_t dn_r; uint32_t zpm; int adv; } cfg[5] = {
        { 0,       0, 0,  64, 16, 507, 1 },
        { 1,    4096, 0, 128, 32, 507, 0 },
        { 3,    8192, 0,   0,  0, 800, 0 },
        { 2,       0, 1,   0,  0, 507, 0 },
        { 2, 1500000, 1,  64, 16, 507, 0 },
    };

    ExpertRaw raw[5];
    for (int e = 0; e < 5; ++e) {
        raw[e].buf_id = cfg[e].buf_id;
        raw[e].byte_off = cfg[e].byte_off;
        raw[e].two = cfg[e].two;
        raw[e].gu_r = cfg[e].gu_r;
        raw[e].dn_r = cfg[e].dn_r;
        raw[e].t1_gu = (int8_t *)malloc((size_t)(2 * MI) * D);
        raw[e].i1_gu = (uint8_t *)malloc((size_t)(2 * MI) * NB_GU);
        raw[e].t1_dn = (int8_t *)malloc((size_t)D * MI);
        raw[e].i1_dn = (uint8_t *)malloc((size_t)D * NB_DN);
        fill_trits_and_idxs(raw[e].t1_gu, raw[e].i1_gu, 2 * MI, D, cfg[e].zpm, cfg[e].adv);
        fill_trits_and_idxs(raw[e].t1_dn, raw[e].i1_dn, D, MI, cfg[e].zpm, cfg[e].adv);
        if (cfg[e].two) {
            raw[e].t2_gu = (int8_t *)malloc((size_t)(2 * MI) * D);
            raw[e].i2_gu = (uint8_t *)malloc((size_t)(2 * MI) * NB_GU);
            raw[e].t2_dn = (int8_t *)malloc((size_t)D * MI);
            raw[e].i2_dn = (uint8_t *)malloc((size_t)D * NB_DN);
            fill_trits_and_idxs(raw[e].t2_gu, raw[e].i2_gu, 2 * MI, D, 355, 0);
            fill_trits_and_idxs(raw[e].t2_dn, raw[e].i2_dn, D, MI, 355, 0);
        } else {
            raw[e].t2_gu = raw[e].t2_dn = NULL;
            raw[e].i2_gu = raw[e].i2_dn = NULL;
        }
        raw[e].sc_b = sidecar_size(cfg[e].gu_r, cfg[e].dn_r);
        raw[e].sc_buf = raw[e].sc_b ? (uint8_t *)malloc(raw[e].sc_b) : NULL;
        if (raw[e].sc_buf) fill_sidecar(raw[e].sc_buf, cfg[e].gu_r, cfg[e].dn_r);
    }

    /* Weight SSBOs: ref (FP16), ptq_cb8, bc_cb8. */
    const size_t WBUF_SZ = 4 * 1024 * 1024;
    int32_t r_w[4], c_w[4], b_w[4];
    uint8_t *r_wp[4], *c_wp[4], *b_wp[4];
    for (int i = 0; i < 4; ++i) {
        void *mr = NULL, *mc = NULL, *mb = NULL;
        r_w[i] = tf_vk_l0_alloc(vk, WBUF_SZ, &mr);
        c_w[i] = tf_vk_l0_alloc(vk, WBUF_SZ, &mc);
        b_w[i] = tf_vk_l0_alloc(vk, WBUF_SZ, &mb);
        r_wp[i] = (uint8_t *)mr; memset(r_wp[i], 0, WBUF_SZ);
        c_wp[i] = (uint8_t *)mc; memset(c_wp[i], 0, WBUF_SZ);
        b_wp[i] = (uint8_t *)mb; memset(b_wp[i], 0, WBUF_SZ);
    }

    void *r_sinfo_p, *c_sinfo_p, *b_sinfo_p, *r_scinfo_p, *c_scinfo_p, *b_scinfo_p;
    int32_t b_r_sinfo = tf_vk_l0_alloc(vk, 16 * 4, &r_sinfo_p);
    int32_t b_c_sinfo = tf_vk_l0_alloc(vk, 16 * 4, &c_sinfo_p);
    int32_t b_b_sinfo = tf_vk_l0_alloc(vk, 16 * 4, &b_sinfo_p);
    int32_t b_r_scinfo = tf_vk_l0_alloc(vk, 16 * 8, &r_scinfo_p);
    int32_t b_c_scinfo = tf_vk_l0_alloc(vk, 16 * 8, &c_scinfo_p);
    int32_t b_b_scinfo = tf_vk_l0_alloc(vk, 16 * 8, &b_scinfo_p);
    uint32_t *r_sinfo = (uint32_t *)r_sinfo_p, *c_sinfo = (uint32_t *)c_sinfo_p, *b_sinfo = (uint32_t *)b_sinfo_p;
    uint32_t *r_scinfo = (uint32_t *)r_scinfo_p, *c_scinfo = (uint32_t *)c_scinfo_p, *b_scinfo = (uint32_t *)b_scinfo_p;

    /* Pack CB8 and BITCOS+CB8 weight buffers ONCE (layer-independent index streams!). */
    for (int e = 0; e < 5; ++e) {
        size_t c_gu_b, c_dn_b, b_gu_b, b_dn_b;
        uint8_t *c_gu, *c_dn, *b_gu, *b_dn;
        if (raw[e].two) {
            c_gu = encode_ptq2_cb8_matrix(raw[e].t1_gu, raw[e].i1_gu, raw[e].t2_gu, raw[e].i2_gu, 2 * MI, D, &c_gu_b);
            c_dn = encode_ptq2_cb8_matrix(raw[e].t1_dn, raw[e].i1_dn, raw[e].t2_dn, raw[e].i2_dn, D, MI, &c_dn_b);
            b_gu = (uint8_t *)malloc(c_gu_b); memcpy(b_gu, c_gu, c_gu_b); b_gu_b = c_gu_b;
            b_dn = (uint8_t *)malloc(c_dn_b); memcpy(b_dn, c_dn, c_dn_b); b_dn_b = c_dn_b;
        } else {
            c_gu = encode_ptq1_cb8_matrix(raw[e].t1_gu, raw[e].i1_gu, 2 * MI, D, &c_gu_b);
            c_dn = encode_ptq1_cb8_matrix(raw[e].t1_dn, raw[e].i1_dn, D, MI, &c_dn_b);
            b_gu = encode_bitcos1_cb8_matrix(raw[e].t1_gu, raw[e].i1_gu, 2 * MI, D, &b_gu_b);
            b_dn = encode_bitcos1_cb8_matrix(raw[e].t1_dn, raw[e].i1_dn, D, MI, &b_dn_b);
        }
        uint32_t off = raw[e].byte_off;
        memcpy(c_wp[raw[e].buf_id] + off, c_gu, c_gu_b);
        memcpy(c_wp[raw[e].buf_id] + off + c_gu_b, c_dn, c_dn_b);
        if (raw[e].sc_buf) memcpy(c_wp[raw[e].buf_id] + off + c_gu_b + c_dn_b, raw[e].sc_buf, raw[e].sc_b);

        memcpy(b_wp[raw[e].buf_id] + off, b_gu, b_gu_b);
        memcpy(b_wp[raw[e].buf_id] + off + b_gu_b, b_dn, b_dn_b);
        if (raw[e].sc_buf) memcpy(b_wp[raw[e].buf_id] + off + b_gu_b + b_dn_b, raw[e].sc_buf, raw[e].sc_b);

        c_sinfo[e] = encode_sinfo(off / 4u, raw[e].buf_id, raw[e].two);
        b_sinfo[e] = encode_sinfo(off / 4u, raw[e].buf_id, raw[e].two);
        uint32_t ranks = raw[e].gu_r | (raw[e].dn_r << 16);
        c_scinfo[e * 2 + 0] = raw[e].sc_b ? (uint32_t)((c_gu_b + c_dn_b) / 4u) : 0u;
        c_scinfo[e * 2 + 1] = ranks;
        b_scinfo[e * 2 + 0] = raw[e].sc_b ? (uint32_t)((b_gu_b + b_dn_b) / 4u) : 0u;
        b_scinfo[e * 2 + 1] = ranks;

        free(c_gu); free(c_dn); free(b_gu); free(b_dn);
    }

    /* Inputs: 8 tokens of X[8, D], 32 rows of HR[32, MI]. */
    void *x_p, *hr_p, *union_p, *tiles_p, *pairs_p, *tiles_id_p, *pairs_id_p;
    int32_t b_x = tf_vk_l0_alloc(vk, 8 * D * 4, &x_p);
    int32_t b_hr = tf_vk_l0_alloc(vk, 32 * MI * 4, &hr_p);
    int32_t b_union = tf_vk_l0_alloc(vk, 16 * 16, &union_p);
    int32_t b_tiles = tf_vk_l0_alloc(vk, 16 * 16, &tiles_p);
    int32_t b_pairs = tf_vk_l0_alloc(vk, 32 * 8, &pairs_p);
    int32_t b_tiles_id = tf_vk_l0_alloc(vk, 16 * 16, &tiles_id_p);
    int32_t b_pairs_id = tf_vk_l0_alloc(vk, 64 * 8, &pairs_id_p);

    float *xf = (float *)x_p, *hrf = (float *)hr_p;
    for (size_t i = 0; i < 8 * D; ++i) xf[i] = rand_f32(1.5f);
    for (size_t i = 0; i < 32 * MI; ++i) hrf[i] = rand_f32(1.5f);

    /* M2 union: 5 entries covering 1p pair, 1p tok0-only, 1p tok1-only, 2p pair, 2p tok0-only. */
    const uint32_t u_init[5][4] = {
        { 0, 0, 0, 0 },
        { 1, 1, 0xffffffffu, 0 },
        { 2, 0xffffffffu, 1, 0 },
        { 3, 2, 2, 0 },
        { 4, 3, 0xffffffffu, 0 },
    };
    memcpy(union_p, u_init, sizeof(u_init));

    /* MB tiles: 5 tiles covering cnt=4 (1p W0), cnt=3 (1p W1), cnt=2 (2p W2), cnt=1 (2p W2), cnt=2 (1p W3) = 12 pairs. */
    const uint32_t t_init[5][4] = {
        { 0, 0, 4, 0 },
        { 1, 4, 3, 0 },
        { 4, 7, 2, 0 },
        { 3, 9, 1, 0 },
        { 2, 10, 2, 0 },
    };
    memcpy(tiles_p, t_init, sizeof(t_init));
    uint32_t *pm = (uint32_t *)pairs_p;
    for (uint32_t i = 0; i < 12; ++i) {
        pm[i * 2 + 0] = i % 8u;
        pm[i * 2 + 1] = i;
    }

    /* IDOT v2 tiles: 5 tiles with cnt=8, 6, 5, 3, 1 -> 23 pairs total (tests both cnt<=4 and cnt>4 SSA paths!). */
    const uint32_t tid_init[5][4] = {
        { 0,  0, 8, 0 },
        { 4,  8, 6, 0 },
        { 1, 14, 5, 0 },
        { 2, 19, 3, 0 },
        { 3, 22, 1, 0 },
    };
    memcpy(tiles_id_p, tid_init, sizeof(tid_init));
    uint32_t *pmid = (uint32_t *)pairs_id_p;
    for (uint32_t i = 0; i < 23; ++i) {
        pmid[i * 2 + 0] = i % 8u;
        pmid[i * 2 + 1] = i;
    }

    /* Outputs & sidecar Z buffers. */
    void *h_r_p, *h_c_p, *h_b_p, *ys_r_p, *ys_c_p, *ys_b_p, *z_r_p, *z_c_p, *z_b_p;
    int32_t b_h_r  = tf_vk_l0_alloc(vk, 32 * MI * 4, &h_r_p);
    int32_t b_h_c  = tf_vk_l0_alloc(vk, 32 * MI * 4, &h_c_p);
    int32_t b_h_b  = tf_vk_l0_alloc(vk, 32 * MI * 4, &h_b_p);
    int32_t b_ys_r = tf_vk_l0_alloc(vk, 32 * D * 2,  &ys_r_p);
    int32_t b_ys_c = tf_vk_l0_alloc(vk, 32 * D * 2,  &ys_c_p);
    int32_t b_ys_b = tf_vk_l0_alloc(vk, 32 * D * 2,  &ys_b_p);
    int32_t b_z_r  = tf_vk_l0_alloc(vk, 32 * 128 * 4, &z_r_p);
    int32_t b_z_c  = tf_vk_l0_alloc(vk, 32 * 128 * 4, &z_c_p);
    int32_t b_z_b  = tf_vk_l0_alloc(vk, 32 * 128 * 4, &z_b_p);

    /* Descriptor sets (reused across all tested cb_layers!). */
    int32_t s_gu_m2_r  = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_M2,       (int32_t[]){ b_x,  r_w[0], r_w[1], b_union, b_r_sinfo, b_h_r,  r_w[2], r_w[3] }, 8);
    int32_t s_gu_m2_c  = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_M2_CB8,   (int32_t[]){ b_x,  c_w[0], c_w[1], b_union, b_c_sinfo, b_h_c,  c_w[2], c_w[3], b_cb }, 9);
    int32_t s_gu_m2_b  = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_M2_BC_CB8,(int32_t[]){ b_x,  b_w[0], b_w[1], b_union, b_b_sinfo, b_h_b,  b_w[2], b_w[3], b_cb }, 9);
    int32_t s_dn_m2_r  = tf_vk_l0_make_set(vk, VK_PIPE_TS_DOWN_M2,          (int32_t[]){ b_hr, r_w[0], r_w[1], b_union, b_r_sinfo, b_ys_r, r_w[2], r_w[3] }, 8);
    int32_t s_dn_m2_c  = tf_vk_l0_make_set(vk, VK_PIPE_TS_DOWN_M2_CB8,      (int32_t[]){ b_hr, c_w[0], c_w[1], b_union, b_c_sinfo, b_ys_c, c_w[2], c_w[3], b_cb }, 9);
    int32_t s_dn_m2_b  = tf_vk_l0_make_set(vk, VK_PIPE_TS_DOWN_M2_BC_CB8,   (int32_t[]){ b_hr, b_w[0], b_w[1], b_union, b_b_sinfo, b_ys_b, b_w[2], b_w[3], b_cb }, 9);

    int32_t s_pgu_m2_r = tf_vk_l0_make_set(vk, VK_PIPE_TS_SC_PROJ_M2,       (int32_t[]){ b_x,  r_w[0], r_w[1], r_w[2], r_w[3], b_union, b_r_sinfo, b_r_scinfo, b_z_r }, 9);
    int32_t s_pgu_m2_c = tf_vk_l0_make_set(vk, VK_PIPE_TS_SC_PROJ_M2,       (int32_t[]){ b_x,  c_w[0], c_w[1], c_w[2], c_w[3], b_union, b_c_sinfo, b_c_scinfo, b_z_c }, 9);
    int32_t s_pgu_m2_b = tf_vk_l0_make_set(vk, VK_PIPE_TS_SC_PROJ_M2,       (int32_t[]){ b_x,  b_w[0], b_w[1], b_w[2], b_w[3], b_union, b_b_sinfo, b_b_scinfo, b_z_b }, 9);
    int32_t s_pdn_m2_r = tf_vk_l0_make_set(vk, VK_PIPE_TS_SC_PROJ_M2,       (int32_t[]){ b_hr, r_w[0], r_w[1], r_w[2], r_w[3], b_union, b_r_sinfo, b_r_scinfo, b_z_r }, 9);
    int32_t s_pdn_m2_c = tf_vk_l0_make_set(vk, VK_PIPE_TS_SC_PROJ_M2,       (int32_t[]){ b_hr, c_w[0], c_w[1], c_w[2], c_w[3], b_union, b_c_sinfo, b_c_scinfo, b_z_c }, 9);
    int32_t s_pdn_m2_b = tf_vk_l0_make_set(vk, VK_PIPE_TS_SC_PROJ_M2,       (int32_t[]){ b_hr, b_w[0], b_w[1], b_w[2], b_w[3], b_union, b_b_sinfo, b_b_scinfo, b_z_b }, 9);

    int32_t s_gu_m2_sc_r = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_M2_SC,       (int32_t[]){ b_x,  r_w[0], r_w[1], b_union, b_r_sinfo, b_h_r,  r_w[2], r_w[3], b_r_scinfo, b_z_r }, 10);
    int32_t s_gu_m2_sc_c = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_M2_SC_CB8,   (int32_t[]){ b_x,  c_w[0], c_w[1], b_union, b_c_sinfo, b_h_c,  c_w[2], c_w[3], b_c_scinfo, b_z_c, b_cb }, 11);
    int32_t s_gu_m2_sc_b = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_M2_SC_BC_CB8,(int32_t[]){ b_x,  b_w[0], b_w[1], b_union, b_b_sinfo, b_h_b,  b_w[2], b_w[3], b_b_scinfo, b_z_b, b_cb }, 11);
    int32_t s_dn_m2_sc_r = tf_vk_l0_make_set(vk, VK_PIPE_TS_DOWN_M2_SC,          (int32_t[]){ b_hr, r_w[0], r_w[1], b_union, b_r_sinfo, b_ys_r, r_w[2], r_w[3], b_r_scinfo, b_z_r }, 10);
    int32_t s_dn_m2_sc_c = tf_vk_l0_make_set(vk, VK_PIPE_TS_DOWN_M2_SC_CB8,      (int32_t[]){ b_hr, c_w[0], c_w[1], b_union, b_c_sinfo, b_ys_c, c_w[2], c_w[3], b_c_scinfo, b_z_c, b_cb }, 11);
    int32_t s_dn_m2_sc_b = tf_vk_l0_make_set(vk, VK_PIPE_TS_DOWN_M2_SC_BC_CB8,   (int32_t[]){ b_hr, b_w[0], b_w[1], b_union, b_b_sinfo, b_ys_b, b_w[2], b_w[3], b_b_scinfo, b_z_b, b_cb }, 11);

    int32_t s_gu_mb_r  = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_MB,       (int32_t[]){ b_x,  r_w[0], r_w[1], b_tiles, b_pairs, b_r_sinfo, b_h_r,  r_w[2], r_w[3] }, 9);
    int32_t s_gu_mb_c  = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_MB_CB8,   (int32_t[]){ b_x,  c_w[0], c_w[1], b_tiles, b_pairs, b_c_sinfo, b_h_c,  c_w[2], c_w[3], b_cb }, 10);
    int32_t s_gu_mb_b  = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_MB_BC_CB8,(int32_t[]){ b_x,  b_w[0], b_w[1], b_tiles, b_pairs, b_b_sinfo, b_h_b,  b_w[2], b_w[3], b_cb }, 10);
    int32_t s_dn_mb_r  = tf_vk_l0_make_set(vk, VK_PIPE_TS_DOWN_MB,          (int32_t[]){ b_hr, r_w[0], r_w[1], b_tiles, b_pairs, b_r_sinfo, b_ys_r, r_w[2], r_w[3] }, 9);
    int32_t s_dn_mb_c  = tf_vk_l0_make_set(vk, VK_PIPE_TS_DOWN_MB_CB8,      (int32_t[]){ b_hr, c_w[0], c_w[1], b_tiles, b_pairs, b_c_sinfo, b_ys_c, c_w[2], c_w[3], b_cb }, 10);
    int32_t s_dn_mb_b  = tf_vk_l0_make_set(vk, VK_PIPE_TS_DOWN_MB_BC_CB8,   (int32_t[]){ b_hr, b_w[0], b_w[1], b_tiles, b_pairs, b_b_sinfo, b_ys_b, b_w[2], b_w[3], b_cb }, 10);

    int32_t s_pgu_mb_r = tf_vk_l0_make_set(vk, VK_PIPE_TS_SC_PROJ_MB,       (int32_t[]){ b_x,  r_w[0], r_w[1], r_w[2], r_w[3], b_tiles, b_pairs, b_r_sinfo, b_r_scinfo, b_z_r }, 10);
    int32_t s_pgu_mb_c = tf_vk_l0_make_set(vk, VK_PIPE_TS_SC_PROJ_MB,       (int32_t[]){ b_x,  c_w[0], c_w[1], c_w[2], c_w[3], b_tiles, b_pairs, b_c_sinfo, b_c_scinfo, b_z_c }, 10);
    int32_t s_pgu_mb_b = tf_vk_l0_make_set(vk, VK_PIPE_TS_SC_PROJ_MB,       (int32_t[]){ b_x,  b_w[0], b_w[1], b_w[2], b_w[3], b_tiles, b_pairs, b_b_sinfo, b_b_scinfo, b_z_b }, 10);
    int32_t s_pdn_mb_r = tf_vk_l0_make_set(vk, VK_PIPE_TS_SC_PROJ_MB,       (int32_t[]){ b_hr, r_w[0], r_w[1], r_w[2], r_w[3], b_tiles, b_pairs, b_r_sinfo, b_r_scinfo, b_z_r }, 10);
    int32_t s_pdn_mb_c = tf_vk_l0_make_set(vk, VK_PIPE_TS_SC_PROJ_MB,       (int32_t[]){ b_hr, c_w[0], c_w[1], c_w[2], c_w[3], b_tiles, b_pairs, b_c_sinfo, b_c_scinfo, b_z_c }, 10);
    int32_t s_pdn_mb_b = tf_vk_l0_make_set(vk, VK_PIPE_TS_SC_PROJ_MB,       (int32_t[]){ b_hr, b_w[0], b_w[1], b_w[2], b_w[3], b_tiles, b_pairs, b_b_sinfo, b_b_scinfo, b_z_b }, 10);

    int32_t s_gu_mb_sc_r = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_MB_SC,       (int32_t[]){ b_x,  r_w[0], r_w[1], b_tiles, b_pairs, b_r_sinfo, b_h_r,  r_w[2], r_w[3], b_r_scinfo, b_z_r }, 11);
    int32_t s_gu_mb_sc_c = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_MB_SC_CB8,   (int32_t[]){ b_x,  c_w[0], c_w[1], b_tiles, b_pairs, b_c_sinfo, b_h_c,  c_w[2], c_w[3], b_c_scinfo, b_z_c, b_cb }, 12);
    int32_t s_gu_mb_sc_b = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_MB_SC_BC_CB8,(int32_t[]){ b_x,  b_w[0], b_w[1], b_tiles, b_pairs, b_b_sinfo, b_h_b,  b_w[2], b_w[3], b_b_scinfo, b_z_b, b_cb }, 12);
    int32_t s_dn_mb_sc_r = tf_vk_l0_make_set(vk, VK_PIPE_TS_DOWN_MB_SC,          (int32_t[]){ b_hr, r_w[0], r_w[1], b_tiles, b_pairs, b_r_sinfo, b_ys_r, r_w[2], r_w[3], b_r_scinfo, b_z_r }, 11);
    int32_t s_dn_mb_sc_c = tf_vk_l0_make_set(vk, VK_PIPE_TS_DOWN_MB_SC_CB8,      (int32_t[]){ b_hr, c_w[0], c_w[1], b_tiles, b_pairs, b_c_sinfo, b_ys_c, c_w[2], c_w[3], b_c_scinfo, b_z_c, b_cb }, 12);
    int32_t s_dn_mb_sc_b = tf_vk_l0_make_set(vk, VK_PIPE_TS_DOWN_MB_SC_BC_CB8,   (int32_t[]){ b_hr, b_w[0], b_w[1], b_tiles, b_pairs, b_b_sinfo, b_ys_b, b_w[2], b_w[3], b_b_scinfo, b_z_b, b_cb }, 12);

    /* Optional IDOT v2 quantized input buffers and descriptor sets. */
    int has_idot = tf_vk_l0_has_idot4x8(vk);
    void *xq_p = NULL, *xsc_p = NULL, *hq_p = NULL, *hsc_p = NULL;
    int32_t b_xq = -1, b_xsc = -1, b_hq = -1, b_hsc = -1;
    int32_t s_gu_id_r = -1, s_gu_id_c = -1, s_dn_id_r = -1, s_dn_id_c = -1;
    int32_t s_gu_id_sc_r = -1, s_gu_id_sc_c = -1, s_dn_id_sc_r = -1, s_dn_id_sc_c = -1;
    int32_t s_pgu_id_r = -1, s_pgu_id_c = -1, s_pdn_id_r = -1, s_pdn_id_c = -1;
    if (has_idot) {
        b_xq  = tf_vk_l0_alloc(vk, 8 * D, &xq_p);
        b_xsc = tf_vk_l0_alloc(vk, 8 * (D / 32u) * 4u, &xsc_p);
        b_hq  = tf_vk_l0_alloc(vk, 32 * MI, &hq_p);
        b_hsc = tf_vk_l0_alloc(vk, 32 * (MI / 32u) * 4u, &hsc_p);
        s_gu_id_r    = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_IDOT_V2_MB,       (int32_t[]){ b_xq, r_w[0], r_w[1], b_tiles_id, b_pairs_id, b_r_sinfo, b_h_r,  r_w[2], r_w[3], b_xsc }, 10);
        s_gu_id_c    = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_IDOT_V2_MB_CB8,   (int32_t[]){ b_xq, c_w[0], c_w[1], b_tiles_id, b_pairs_id, b_c_sinfo, b_h_c,  c_w[2], c_w[3], b_xsc, b_cb }, 11);
        s_dn_id_r    = tf_vk_l0_make_set(vk, VK_PIPE_TS_DOWN_IDOT_V2_MB,          (int32_t[]){ b_hq, r_w[0], r_w[1], b_tiles_id, b_pairs_id, b_r_sinfo, b_ys_r, r_w[2], r_w[3], b_hsc }, 10);
        s_dn_id_c    = tf_vk_l0_make_set(vk, VK_PIPE_TS_DOWN_IDOT_V2_MB_CB8,      (int32_t[]){ b_hq, c_w[0], c_w[1], b_tiles_id, b_pairs_id, b_c_sinfo, b_ys_c, c_w[2], c_w[3], b_hsc, b_cb }, 11);
        s_pgu_id_r   = tf_vk_l0_make_set(vk, VK_PIPE_TS_SC_PROJ_MB,               (int32_t[]){ b_x,  r_w[0], r_w[1], r_w[2], r_w[3], b_tiles_id, b_pairs_id, b_r_sinfo, b_r_scinfo, b_z_r }, 10);
        s_pgu_id_c   = tf_vk_l0_make_set(vk, VK_PIPE_TS_SC_PROJ_MB,               (int32_t[]){ b_x,  c_w[0], c_w[1], c_w[2], c_w[3], b_tiles_id, b_pairs_id, b_c_sinfo, b_c_scinfo, b_z_c }, 10);
        s_pdn_id_r   = tf_vk_l0_make_set(vk, VK_PIPE_TS_SC_PROJ_MB,               (int32_t[]){ b_hr, r_w[0], r_w[1], r_w[2], r_w[3], b_tiles_id, b_pairs_id, b_r_sinfo, b_r_scinfo, b_z_r }, 10);
        s_pdn_id_c   = tf_vk_l0_make_set(vk, VK_PIPE_TS_SC_PROJ_MB,               (int32_t[]){ b_hr, c_w[0], c_w[1], c_w[2], c_w[3], b_tiles_id, b_pairs_id, b_c_sinfo, b_c_scinfo, b_z_c }, 10);
        s_gu_id_sc_r = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_IDOT_V2_MB_SC,    (int32_t[]){ b_xq, r_w[0], r_w[1], b_tiles_id, b_pairs_id, b_r_sinfo, b_h_r,  r_w[2], r_w[3], b_xsc, b_r_scinfo, b_z_r }, 12);
        s_gu_id_sc_c = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_IDOT_V2_MB_SC_CB8,(int32_t[]){ b_xq, c_w[0], c_w[1], b_tiles_id, b_pairs_id, b_c_sinfo, b_h_c,  c_w[2], c_w[3], b_xsc, b_c_scinfo, b_z_c, b_cb }, 13);
        s_dn_id_sc_r = tf_vk_l0_make_set(vk, VK_PIPE_TS_DOWN_IDOT_V2_MB_SC,       (int32_t[]){ b_hq, r_w[0], r_w[1], b_tiles_id, b_pairs_id, b_r_sinfo, b_ys_r, r_w[2], r_w[3], b_hsc, b_r_scinfo, b_z_r }, 12);
        s_dn_id_sc_c = tf_vk_l0_make_set(vk, VK_PIPE_TS_DOWN_IDOT_V2_MB_SC_CB8,   (int32_t[]){ b_hq, c_w[0], c_w[1], b_tiles_id, b_pairs_id, b_c_sinfo, b_ys_c, c_w[2], c_w[3], b_hsc, b_c_scinfo, b_z_c, b_cb }, 13);
    }

    uint16_t *s1_gu = (uint16_t *)malloc((size_t)(2 * MI) * NB_GU * 2u);
    uint16_t *s1_dn = (uint16_t *)malloc((size_t)D * NB_DN * 2u);
    uint16_t *s2_gu = (uint16_t *)malloc((size_t)(2 * MI) * NB_GU * 2u);
    uint16_t *s2_dn = (uint16_t *)malloc((size_t)D * NB_DN * 2u);

    const uint32_t test_layers[3] = { 0u, 17u, 40u };
    int fails = 0;

    for (int li = 0; li < 3; ++li) {
        uint32_t L = test_layers[li];
        printf("=== Testing cb_layer=%u (of 41) ===\n", L);
        const uint16_t *cb0 = cb_f16 + ((size_t)L * CB_PLANES + 0u) * CB_ENTRIES;
        const uint16_t *cb1 = cb_f16 + ((size_t)L * CB_PLANES + 1u) * CB_ENTRIES;

        /* Repack ONLY the FP16 baseline weights with layer L's codebook values; CB8/BC_CB8 buffers stay untouched! */
        for (int e = 0; e < 5; ++e) {
            map_idxs_to_f16(raw[e].i1_gu, cb0, (size_t)(2 * MI) * NB_GU, s1_gu);
            map_idxs_to_f16(raw[e].i1_dn, cb0, (size_t)D * NB_DN, s1_dn);
            size_t r_gu_b, r_dn_b;
            uint8_t *r_gu, *r_dn;
            if (raw[e].two) {
                map_idxs_to_f16(raw[e].i2_gu, cb1, (size_t)(2 * MI) * NB_GU, s2_gu);
                map_idxs_to_f16(raw[e].i2_dn, cb1, (size_t)D * NB_DN, s2_dn);
                r_gu = encode_ptq2_matrix(raw[e].t1_gu, s1_gu, raw[e].t2_gu, s2_gu, 2 * MI, D, &r_gu_b);
                r_dn = encode_ptq2_matrix(raw[e].t1_dn, s1_dn, raw[e].t2_dn, s2_dn, D, MI, &r_dn_b);
            } else {
                r_gu = encode_ptq1_matrix(raw[e].t1_gu, s1_gu, 2 * MI, D, &r_gu_b);
                r_dn = encode_ptq1_matrix(raw[e].t1_dn, s1_dn, D, MI, &r_dn_b);
            }
            uint32_t off = raw[e].byte_off;
            memcpy(r_wp[raw[e].buf_id] + off, r_gu, r_gu_b);
            memcpy(r_wp[raw[e].buf_id] + off + r_gu_b, r_dn, r_dn_b);
            if (raw[e].sc_buf) memcpy(r_wp[raw[e].buf_id] + off + r_gu_b + r_dn_b, raw[e].sc_buf, raw[e].sc_b);
            r_sinfo[e] = encode_sinfo(off / 4u, raw[e].buf_id, raw[e].two);
            r_scinfo[e * 2 + 0] = raw[e].sc_b ? (uint32_t)((r_gu_b + r_dn_b) / 4u) : 0u;
            r_scinfo[e * 2 + 1] = raw[e].gu_r | (raw[e].dn_r << 16);

            /* Verify expand-on-load from c_wp (ptq1_cb8/ptq2_cb8) and b_wp (bitcos1_cb8) reproduces
             * the exact FP16-scale slot bytes (0 differing bits), proving standard FP16 GPU shaders
             * run on expanded slots produce bit-identical outputs to ref_fp16 and CB8 GPU shaders. */
            uint8_t *exp_gu = (uint8_t *)malloc(r_gu_b);
            uint8_t *exp_dn = (uint8_t *)malloc(r_dn_b);
            const uint8_t *c_base = c_wp[raw[e].buf_id] + off;
            size_t c_gu_len = (size_t)(2 * MI) * cb8_row_words(NB_GU) * 4u * (raw[e].two ? 2u : 1u);
            if (raw[e].two) {
                expand_ptq2_cb8_to_ptq2(c_base, cb0, cb1, 2 * MI, D, exp_gu);
                expand_ptq2_cb8_to_ptq2(c_base + c_gu_len, cb0, cb1, D, MI, exp_dn);
            } else {
                expand_ptq1_cb8_to_ptq1(c_base, cb0, 2 * MI, D, exp_gu);
                expand_ptq1_cb8_to_ptq1(c_base + c_gu_len, cb0, D, MI, exp_dn);
            }
            if (memcmp(exp_gu, r_gu, r_gu_b) != 0 || memcmp(exp_dn, r_dn, r_dn_b) != 0) {
                fprintf(stderr, "FAIL [L%u e%d ptq_cb8_expand]: expanded bytes != FP16 reference\n", L, e);
                fails++;
            }
            /* Also verify 4-chunk row-range resident decode parity (2-way gate_up + 2-way down) == 0 differing bits! */
            memset(exp_gu, 0xA5, r_gu_b);
            memset(exp_dn, 0x5A, r_dn_b);
            if (raw[e].two) {
                expand_ptq2_cb8_rows_to_ptq2(c_base, cb0, cb1, 2 * MI, D, 0u, MI, exp_gu);
                expand_ptq2_cb8_rows_to_ptq2(c_base, cb0, cb1, 2 * MI, D, MI, 2 * MI, exp_gu + r_gu_b / 2u);
                expand_ptq2_cb8_rows_to_ptq2(c_base + c_gu_len, cb0, cb1, D, MI, 0u, D / 2u, exp_dn);
                expand_ptq2_cb8_rows_to_ptq2(c_base + c_gu_len, cb0, cb1, D, MI, D / 2u, D, exp_dn + r_dn_b / 2u);
            } else {
                expand_ptq1_cb8_rows_to_ptq1(c_base, cb0, 2 * MI, D, 0u, MI, exp_gu);
                expand_ptq1_cb8_rows_to_ptq1(c_base, cb0, 2 * MI, D, MI, 2 * MI, exp_gu + r_gu_b / 2u);
                expand_ptq1_cb8_rows_to_ptq1(c_base + c_gu_len, cb0, D, MI, 0u, D / 2u, exp_dn);
                expand_ptq1_cb8_rows_to_ptq1(c_base + c_gu_len, cb0, D, MI, D / 2u, D, exp_dn + r_dn_b / 2u);
            }
            if (memcmp(exp_gu, r_gu, r_gu_b) != 0 || memcmp(exp_dn, r_dn, r_dn_b) != 0) {
                fprintf(stderr, "FAIL [L%u e%d ptq_cb8_resident_rowrange]: 4-chunk bytes != FP16 reference\n", L, e);
                fails++;
            }
            if (!raw[e].two) {
                const uint8_t *b_base = b_wp[raw[e].buf_id] + off;
                uint32_t b_gu_words = 0;
                memcpy(&b_gu_words, b_base, 4u);
                expand_bitcos1_cb8_to_ptq1(b_base, cb0, 2 * MI, D, exp_gu);
                expand_bitcos1_cb8_to_ptq1(b_base + (size_t)b_gu_words * 4u, cb0, D, MI, exp_dn);
                if (memcmp(exp_gu, r_gu, r_gu_b) != 0 || memcmp(exp_dn, r_dn, r_dn_b) != 0) {
                    fprintf(stderr, "FAIL [L%u e%d bitcos_cb8_expand]: expanded bytes != FP16 reference\n", L, e);
                    fails++;
                }
                memset(exp_gu, 0xCC, r_gu_b);
                memset(exp_dn, 0x33, r_dn_b);
                expand_bitcos1_cb8_rows_to_ptq1(b_base, cb0, 2 * MI, D, 0u, MI, exp_gu);
                expand_bitcos1_cb8_rows_to_ptq1(b_base, cb0, 2 * MI, D, MI, 2 * MI, exp_gu + r_gu_b / 2u);
                expand_bitcos1_cb8_rows_to_ptq1(b_base + (size_t)b_gu_words * 4u, cb0, D, MI, 0u, D / 2u, exp_dn);
                expand_bitcos1_cb8_rows_to_ptq1(b_base + (size_t)b_gu_words * 4u, cb0, D, MI, D / 2u, D, exp_dn + r_dn_b / 2u);
                if (memcmp(exp_gu, r_gu, r_gu_b) != 0 || memcmp(exp_dn, r_dn, r_dn_b) != 0) {
                    fprintf(stderr, "FAIL [L%u e%d bitcos_cb8_resident_rowrange]: 4-chunk bytes != FP16 reference\n", L, e);
                    fails++;
                }
            }
            free(exp_gu); free(exp_dn);
            free(r_gu); free(r_dn);
        }

        char tag[64];

        /* 1. M2 plain (CB8 + BC_CB8) */
        memset(h_r_p, 0, 16 * MI * 4); memset(h_c_p, 0, 16 * MI * 4); memset(h_b_p, 0, 16 * MI * 4);
        memset(ys_r_p, 0, 16 * D * 2); memset(ys_c_p, 0, 16 * D * 2); memset(ys_b_p, 0, 16 * D * 2);
        PcTsM2 pc_gu_r = { 5, TOPK, MI, D }, pc_dn_r = { 5, TOPK, D, MI };
        PcTsM2Cb8 pc_gu_c = { 5, TOPK, MI, D, L }, pc_dn_c = { 5, TOPK, D, MI, L };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_GATE_UP_M2,        s_gu_m2_r, &pc_gu_r, sizeof(pc_gu_r), (MI + 3) / 4, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_GATE_UP_M2_CB8,    s_gu_m2_c, &pc_gu_c, sizeof(pc_gu_c), (MI + 3) / 4, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_GATE_UP_M2_BC_CB8, s_gu_m2_b, &pc_gu_c, sizeof(pc_gu_c), (MI + 3) / 4, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_DOWN_M2,           s_dn_m2_r, &pc_dn_r, sizeof(pc_dn_r), (D + 7) / 8, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_DOWN_M2_CB8,       s_dn_m2_c, &pc_dn_c, sizeof(pc_dn_c), (D + 7) / 8, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_DOWN_M2_BC_CB8,    s_dn_m2_b, &pc_dn_c, sizeof(pc_dn_c), (D + 7) / 8, 5, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "submit failed\n"); return 2; }
        snprintf(tag, sizeof(tag), "L%u gate_up_m2_cb8", L);    fails += compare_exact(tag, h_r_p,  h_c_p,  16 * MI * 4, 0);
        snprintf(tag, sizeof(tag), "L%u gate_up_m2_bc_cb8", L); fails += compare_exact(tag, h_r_p,  h_b_p,  16 * MI * 4, 0);
        snprintf(tag, sizeof(tag), "L%u down_m2_cb8", L);       fails += compare_exact(tag, ys_r_p, ys_c_p, 16 * D * 2,  1);
        snprintf(tag, sizeof(tag), "L%u down_m2_bc_cb8", L);    fails += compare_exact(tag, ys_r_p, ys_b_p, 16 * D * 2,  1);

        /* 2. M2 sidecars (CB8 + BC_CB8) */
        memset(h_r_p, 0, 16 * MI * 4); memset(h_c_p, 0, 16 * MI * 4); memset(h_b_p, 0, 16 * MI * 4);
        memset(ys_r_p, 0, 16 * D * 2); memset(ys_c_p, 0, 16 * D * 2); memset(ys_b_p, 0, 16 * D * 2);
        memset(z_r_p, 0, 32 * 128 * 4); memset(z_c_p, 0, 32 * 128 * 4); memset(z_b_p, 0, 32 * 128 * 4);
        PcScProjM2 pp_gu_m2 = { 5, TOPK, D, MI, 0 };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_SC_PROJ_M2,           s_pgu_m2_r,   &pp_gu_m2, sizeof(pp_gu_m2), 128 >> 5, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_SC_PROJ_M2,           s_pgu_m2_c,   &pp_gu_m2, sizeof(pp_gu_m2), 128 >> 5, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_SC_PROJ_M2,           s_pgu_m2_b,   &pp_gu_m2, sizeof(pp_gu_m2), 128 >> 5, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_GATE_UP_M2_SC,        s_gu_m2_sc_r, &pc_gu_r,  sizeof(pc_gu_r),  (MI + 3) / 4, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_GATE_UP_M2_SC_CB8,    s_gu_m2_sc_c, &pc_gu_c,  sizeof(pc_gu_c),  (MI + 3) / 4, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_GATE_UP_M2_SC_BC_CB8, s_gu_m2_sc_b, &pc_gu_c,  sizeof(pc_gu_c),  (MI + 3) / 4, 5, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "submit failed\n"); return 2; }
        snprintf(tag, sizeof(tag), "L%u gate_up_m2_sc_cb8", L);    fails += compare_exact(tag, h_r_p, h_c_p, 16 * MI * 4, 0);
        snprintf(tag, sizeof(tag), "L%u gate_up_m2_sc_bc_cb8", L); fails += compare_exact(tag, h_r_p, h_b_p, 16 * MI * 4, 0);

        memset(z_r_p, 0, 32 * 128 * 4); memset(z_c_p, 0, 32 * 128 * 4); memset(z_b_p, 0, 32 * 128 * 4);
        PcScProjM2 pp_dn_m2 = { 5, TOPK, MI, D, 1 };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_SC_PROJ_M2,        s_pdn_m2_r,   &pp_dn_m2, sizeof(pp_dn_m2), 32 >> 1, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_SC_PROJ_M2,        s_pdn_m2_c,   &pp_dn_m2, sizeof(pp_dn_m2), 32 >> 1, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_SC_PROJ_M2,        s_pdn_m2_b,   &pp_dn_m2, sizeof(pp_dn_m2), 32 >> 1, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_DOWN_M2_SC,        s_dn_m2_sc_r, &pc_dn_r,  sizeof(pc_dn_r),  (D + 7) / 8, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_DOWN_M2_SC_CB8,    s_dn_m2_sc_c, &pc_dn_c,  sizeof(pc_dn_c),  (D + 7) / 8, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_DOWN_M2_SC_BC_CB8, s_dn_m2_sc_b, &pc_dn_c,  sizeof(pc_dn_c),  (D + 7) / 8, 5, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "submit failed\n"); return 2; }
        snprintf(tag, sizeof(tag), "L%u down_m2_sc_cb8", L);    fails += compare_exact(tag, ys_r_p, ys_c_p, 16 * D * 2, 1);
        snprintf(tag, sizeof(tag), "L%u down_m2_sc_bc_cb8", L); fails += compare_exact(tag, ys_r_p, ys_b_p, 16 * D * 2, 1);

        /* 3. MB plain (CB8 + BC_CB8) */
        memset(h_r_p, 0, 16 * MI * 4); memset(h_c_p, 0, 16 * MI * 4); memset(h_b_p, 0, 16 * MI * 4);
        memset(ys_r_p, 0, 16 * D * 2); memset(ys_c_p, 0, 16 * D * 2); memset(ys_b_p, 0, 16 * D * 2);
        PcTsMb pc_gu_mb = { 5, MI, D, L }, pc_dn_mb = { 5, D, MI, L };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_GATE_UP_MB,        s_gu_mb_r, &pc_gu_mb, sizeof(pc_gu_mb), (MI + 1) / 2, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_GATE_UP_MB_CB8,    s_gu_mb_c, &pc_gu_mb, sizeof(pc_gu_mb), (MI + 1) / 2, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_GATE_UP_MB_BC_CB8, s_gu_mb_b, &pc_gu_mb, sizeof(pc_gu_mb), (MI + 1) / 2, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_DOWN_MB,           s_dn_mb_r, &pc_dn_mb, sizeof(pc_dn_mb), (D + 3) / 4,  5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_DOWN_MB_CB8,       s_dn_mb_c, &pc_dn_mb, sizeof(pc_dn_mb), (D + 3) / 4,  5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_DOWN_MB_BC_CB8,    s_dn_mb_b, &pc_dn_mb, sizeof(pc_dn_mb), (D + 3) / 4,  5, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "submit failed\n"); return 2; }
        snprintf(tag, sizeof(tag), "L%u gate_up_mb_cb8", L);    fails += compare_exact(tag, h_r_p,  h_c_p,  16 * MI * 4, 0);
        snprintf(tag, sizeof(tag), "L%u gate_up_mb_bc_cb8", L); fails += compare_exact(tag, h_r_p,  h_b_p,  16 * MI * 4, 0);
        snprintf(tag, sizeof(tag), "L%u down_mb_cb8", L);       fails += compare_exact(tag, ys_r_p, ys_c_p, 16 * D * 2,  1);
        snprintf(tag, sizeof(tag), "L%u down_mb_bc_cb8", L);    fails += compare_exact(tag, ys_r_p, ys_b_p, 16 * D * 2,  1);

        /* 4. MB sidecars (CB8 + BC_CB8) */
        memset(h_r_p, 0, 16 * MI * 4); memset(h_c_p, 0, 16 * MI * 4); memset(h_b_p, 0, 16 * MI * 4);
        memset(ys_r_p, 0, 16 * D * 2); memset(ys_c_p, 0, 16 * D * 2); memset(ys_b_p, 0, 16 * D * 2);
        memset(z_r_p, 0, 32 * 128 * 4); memset(z_c_p, 0, 32 * 128 * 4); memset(z_b_p, 0, 32 * 128 * 4);
        PcScProjMb pp_gu_mb = { 5, D, MI, 0, 0 };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_SC_PROJ_MB,           s_pgu_mb_r,   &pp_gu_mb, sizeof(pp_gu_mb), 128 >> 5, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_SC_PROJ_MB,           s_pgu_mb_c,   &pp_gu_mb, sizeof(pp_gu_mb), 128 >> 5, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_SC_PROJ_MB,           s_pgu_mb_b,   &pp_gu_mb, sizeof(pp_gu_mb), 128 >> 5, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_GATE_UP_MB_SC,        s_gu_mb_sc_r, &pc_gu_mb, sizeof(pc_gu_mb), (MI + 1) / 2, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_GATE_UP_MB_SC_CB8,    s_gu_mb_sc_c, &pc_gu_mb, sizeof(pc_gu_mb), (MI + 1) / 2, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_GATE_UP_MB_SC_BC_CB8, s_gu_mb_sc_b, &pc_gu_mb, sizeof(pc_gu_mb), (MI + 1) / 2, 5, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "submit failed\n"); return 2; }
        snprintf(tag, sizeof(tag), "L%u gate_up_mb_sc_cb8", L);    fails += compare_exact(tag, h_r_p, h_c_p, 16 * MI * 4, 0);
        snprintf(tag, sizeof(tag), "L%u gate_up_mb_sc_bc_cb8", L); fails += compare_exact(tag, h_r_p, h_b_p, 16 * MI * 4, 0);

        memset(z_r_p, 0, 32 * 128 * 4); memset(z_c_p, 0, 32 * 128 * 4); memset(z_b_p, 0, 32 * 128 * 4);
        PcScProjMb pp_dn_mb = { 5, MI, D, 1, 0 };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_SC_PROJ_MB,        s_pdn_mb_r,   &pp_dn_mb, sizeof(pp_dn_mb), 32 >> 1, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_SC_PROJ_MB,        s_pdn_mb_c,   &pp_dn_mb, sizeof(pp_dn_mb), 32 >> 1, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_SC_PROJ_MB,        s_pdn_mb_b,   &pp_dn_mb, sizeof(pp_dn_mb), 32 >> 1, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_DOWN_MB_SC,        s_dn_mb_sc_r, &pc_dn_mb, sizeof(pc_dn_mb), (D + 3) / 4, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_DOWN_MB_SC_CB8,    s_dn_mb_sc_c, &pc_dn_mb, sizeof(pc_dn_mb), (D + 3) / 4, 5, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_DOWN_MB_SC_BC_CB8, s_dn_mb_sc_b, &pc_dn_mb, sizeof(pc_dn_mb), (D + 3) / 4, 5, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "submit failed\n"); return 2; }
        snprintf(tag, sizeof(tag), "L%u down_mb_sc_cb8", L);    fails += compare_exact(tag, ys_r_p, ys_c_p, 16 * D * 2, 1);
        snprintf(tag, sizeof(tag), "L%u down_mb_sc_bc_cb8", L); fails += compare_exact(tag, ys_r_p, ys_b_p, 16 * D * 2, 1);

        /* 5. IDOT v2 MB + SC (CB8 vs baseline) across grains 0/1/2 and cnt=1..8 */
        if (has_idot) {
            for (uint32_t grain = 0; grain <= 2; ++grain) {
                uint32_t ng_d = (grain == 0) ? 1u : (grain == 1 ? (D / 128u) : (D / 32u));
                uint32_t ng_m = (grain == 0) ? 1u : (grain == 1 ? (MI / 128u) : (MI / 32u));
                for (uint32_t tok = 0; tok < 8; ++tok) {
                    cpu_quant_vec(xf + tok * D, D, grain, (int8_t *)xq_p + tok * D, (float *)xsc_p + tok * ng_d);
                }
                for (uint32_t row = 0; row < 23; ++row) {
                    cpu_quant_vec(hrf + row * MI, MI, grain, (int8_t *)hq_p + row * MI, (float *)hsc_p + row * ng_m);
                }
                if (tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_TS_GATE_UP_IDOT_V2_MB, grain) != 0 ||
                    tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_TS_DOWN_IDOT_V2_MB, grain) != 0 ||
                    tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_TS_GATE_UP_IDOT_V2_MB_SC, grain) != 0 ||
                    tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_TS_DOWN_IDOT_V2_MB_SC, grain) != 0 ||
                    tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_TS_GATE_UP_IDOT_V2_MB_CB8, grain) != 0 ||
                    tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_TS_DOWN_IDOT_V2_MB_CB8, grain) != 0 ||
                    tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_TS_GATE_UP_IDOT_V2_MB_SC_CB8, grain) != 0 ||
                    tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_TS_DOWN_IDOT_V2_MB_SC_CB8, grain) != 0) {
                    fprintf(stderr, "FATAL: IDOT compile failed for grain=%u\n", grain);
                    return 2;
                }
                memset(h_r_p, 0, 32 * MI * 4); memset(h_c_p, 0, 32 * MI * 4);
                memset(ys_r_p, 0, 32 * D * 2); memset(ys_c_p, 0, 32 * D * 2);
                PcTsMbV2 pc_gu_v2r = { 5, MI, D }, pc_dn_v2r = { 5, D, MI };
                PcTsMbV2Cb8 pc_gu_v2c = { 5, MI, D, L }, pc_dn_v2c = { 5, D, MI, L };
                tf_vk_l0_begin(vk);
                tf_vk_l0_dispatch(vk, VK_PIPE_TS_GATE_UP_IDOT_V2_MB,     s_gu_id_r, &pc_gu_v2r, sizeof(pc_gu_v2r), (MI + 63) / 64, 5, 1);
                tf_vk_l0_dispatch(vk, VK_PIPE_TS_GATE_UP_IDOT_V2_MB_CB8, s_gu_id_c, &pc_gu_v2c, sizeof(pc_gu_v2c), (MI + 63) / 64, 5, 1);
                tf_vk_l0_dispatch(vk, VK_PIPE_TS_DOWN_IDOT_V2_MB,        s_dn_id_r, &pc_dn_v2r, sizeof(pc_dn_v2r), (D + 63) / 64,  5, 1);
                tf_vk_l0_dispatch(vk, VK_PIPE_TS_DOWN_IDOT_V2_MB_CB8,    s_dn_id_c, &pc_dn_v2c, sizeof(pc_dn_v2c), (D + 63) / 64,  5, 1);
                if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "submit failed\n"); return 2; }
                snprintf(tag, sizeof(tag), "L%u g%u gate_up_idot_v2_mb_cb8", L, grain); fails += compare_exact(tag, h_r_p,  h_c_p,  23 * MI * 4, 0);
                snprintf(tag, sizeof(tag), "L%u g%u down_idot_v2_mb_cb8", L, grain);    fails += compare_exact(tag, ys_r_p, ys_c_p, 23 * D * 2,  1);

                memset(h_r_p, 0, 32 * MI * 4); memset(h_c_p, 0, 32 * MI * 4);
                memset(ys_r_p, 0, 32 * D * 2); memset(ys_c_p, 0, 32 * D * 2);
                memset(z_r_p, 0, 32 * 128 * 4); memset(z_c_p, 0, 32 * 128 * 4);
                PcScProjMb pp_gu_id = { 5, D, MI, 0, 0 };
                tf_vk_l0_begin(vk);
                tf_vk_l0_dispatch(vk, VK_PIPE_TS_SC_PROJ_MB,                 s_pgu_id_r,   &pp_gu_id,  sizeof(pp_gu_id),  128 >> 5, 5, 1);
                tf_vk_l0_dispatch(vk, VK_PIPE_TS_SC_PROJ_MB,                 s_pgu_id_c,   &pp_gu_id,  sizeof(pp_gu_id),  128 >> 5, 5, 1);
                tf_vk_l0_dispatch(vk, VK_PIPE_TS_GATE_UP_IDOT_V2_MB_SC,      s_gu_id_sc_r, &pc_gu_v2r, sizeof(pc_gu_v2r), (MI + 63) / 64, 5, 1);
                tf_vk_l0_dispatch(vk, VK_PIPE_TS_GATE_UP_IDOT_V2_MB_SC_CB8,  s_gu_id_sc_c, &pc_gu_v2c, sizeof(pc_gu_v2c), (MI + 63) / 64, 5, 1);
                if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "submit failed\n"); return 2; }
                snprintf(tag, sizeof(tag), "L%u g%u gate_up_idot_v2_mb_sc_cb8", L, grain); fails += compare_exact(tag, h_r_p, h_c_p, 23 * MI * 4, 0);

                memset(z_r_p, 0, 32 * 128 * 4); memset(z_c_p, 0, 32 * 128 * 4);
                PcScProjMb pp_dn_id = { 5, MI, D, 1, 0 };
                tf_vk_l0_begin(vk);
                tf_vk_l0_dispatch(vk, VK_PIPE_TS_SC_PROJ_MB,              s_pdn_id_r,   &pp_dn_id,  sizeof(pp_dn_id),  32 >> 1, 5, 1);
                tf_vk_l0_dispatch(vk, VK_PIPE_TS_SC_PROJ_MB,              s_pdn_id_c,   &pp_dn_id,  sizeof(pp_dn_id),  32 >> 1, 5, 1);
                tf_vk_l0_dispatch(vk, VK_PIPE_TS_DOWN_IDOT_V2_MB_SC,      s_dn_id_sc_r, &pc_dn_v2r, sizeof(pc_dn_v2r), (D + 63) / 64, 5, 1);
                tf_vk_l0_dispatch(vk, VK_PIPE_TS_DOWN_IDOT_V2_MB_SC_CB8,  s_dn_id_sc_c, &pc_dn_v2c, sizeof(pc_dn_v2c), (D + 63) / 64, 5, 1);
                if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "submit failed\n"); return 2; }
                snprintf(tag, sizeof(tag), "L%u g%u down_idot_v2_mb_sc_cb8", L, grain); fails += compare_exact(tag, ys_r_p, ys_c_p, 23 * D * 2, 1);
            }
        } else if (li == 0) {
            printf("  [SKIP] IDOT v2 CB8 shaders (device lacks VK_KHR_shader_integer_dot_product 4x8)\n");
        }
    }

    free(s1_gu); free(s1_dn); free(s2_gu); free(s2_dn);
    free(cb_f16);
    for (int e = 0; e < 5; ++e) {
        free(raw[e].t1_gu); free(raw[e].i1_gu); free(raw[e].t1_dn); free(raw[e].i1_dn);
        free(raw[e].t2_gu); free(raw[e].i2_gu); free(raw[e].t2_dn); free(raw[e].i2_dn);
        free(raw[e].sc_buf);
    }
    tf_vk_l0_close(vk);
    for (size_t i = 0; i < n_specs; ++i) free(spv_mem[i]);

    if (fails == 0) {
        printf("ALL CB8 VULKAN SHADERS PASSED (%s): 0 DIFFERING BITS (0 ULP)!\n",
               has_idot ? "20/20 incl. IDOT v2 grains 0/1/2" : "16/16 M2+MB+BC_CB8");
        return 0;
    }
    fprintf(stderr, "FAILED: %d CB8 shader check(s) differed\n", fails);
    return 1;
}
