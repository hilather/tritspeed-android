/*
 * Host Vulkan GPU 0-ULP differential test for reading-only fused gate_up + SiLU + H128 rot_mid
 * (`moe_ptq_gate_up_rot_mb{,_sc,_bc,_sc_bc}.spv`) across specialized workgroup sizes WG={256, 128, 64}.
 *
 * Compares the actual compiled fused SPIR-V shaders directly against baseline:
 *   `moe_ptq_gate_up_mb{,_sc,_bc,_sc_bc}.spv` followed by `ts_rot_f32_pairs.spv` (n=128)
 * on real Qwen4 dimensions (D=2048, MI=512), across all 4 SSBOs (W0..W3), 1-plane PTQ1, 2-plane PTQ2,
 * 1-plane BITCOS (with adversarial all-zero/all-nonzero rows), Sinkguard pre-SiLU sidecars (rank 0/64/128),
 * and tile counts cnt in {1, 2, 3, 4}.
 *
 * Acceptance: literally 0 differing bits (memcmp == 0) across every FP32 output element.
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
    NB = D / 128,
};

typedef struct { uint32_t n_tiles, n, k, _pad; } PcTsMb;
typedef struct { uint32_t n_tiles, n, k; float inv_sqrt_128; } PcTsMbRot;
typedef struct { uint32_t len, n; float inv_sqrt_n; uint32_t pair_off, pair_cnt; } PcTsRotPairs;

static uint64_t rng_st = 0x20261226F05E128ULL;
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

static uint32_t encode_sinfo(uint32_t words, uint32_t buf_id, int two_planes) {
    uint32_t bit29 = (buf_id & 2u) ? (1u << 29) : 0u;
    uint32_t bit30 = two_planes ? (1u << 30) : 0u;
    uint32_t bit31 = (buf_id & 1u) ? (1u << 31) : 0u;
    return (words & 0x1FFFFFFFu) | bit29 | bit30 | bit31;
}

static void pack_ptq1_block(const int8_t trits[128], uint16_t scale_f16, uint8_t out[28]) {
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
            out[parts[pi].first + m] = (uint8_t)((q * 256u + 242u) / 243u);
        }
    }
    out[26] = (uint8_t)(scale_f16 & 0xFFu);
    out[27] = (uint8_t)(scale_f16 >> 8);
}

static uint8_t *encode_ptq1(const int8_t *t, const uint16_t *s, size_t rows, size_t *out_bytes) {
    *out_bytes = rows * NB * 28;
    uint8_t *buf = (uint8_t *)calloc(1, *out_bytes);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < NB; ++b) {
            pack_ptq1_block(t + r * D + b * 128, s[r * NB + b], buf + (r * NB + b) * 28);
        }
    }
    return buf;
}

static uint8_t *encode_ptq2(const int8_t *t1, const uint16_t *s1, const int8_t *t2, const uint16_t *s2,
                            size_t rows, size_t *out_bytes) {
    *out_bytes = rows * NB * 56;
    uint8_t *buf = (uint8_t *)calloc(1, *out_bytes);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < NB; ++b) {
            uint8_t *dst = buf + (r * NB + b) * 56;
            pack_ptq1_block(t1 + r * D + b * 128, s1[r * NB + b], dst);
            pack_ptq1_block(t2 + r * D + b * 128, s2[r * NB + b], dst + 28);
        }
    }
    return buf;
}

static uint8_t *encode_bitcos(const int8_t *t, const uint16_t *s, uint32_t rows, size_t *out_bytes) {
    uint32_t nb4 = NB * 4u;
    uint32_t sc_rw = NB >> 1u;
    uint64_t nnz = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t i = 0; i < D; ++i) if (t[r * D + i] != 0) nnz++;
    }
    uint32_t nz_base = 1u + rows;
    uint32_t sc_base = nz_base + rows * nb4;
    uint32_t sign_base = sc_base + rows * sc_rw;
    uint32_t total_w = sign_base + (uint32_t)(nnz >> 5) + 2u;
    uint32_t *w = (uint32_t *)calloc(total_w, sizeof(uint32_t));
    w[0] = total_w;
    uint32_t sbit = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        w[1u + r] = sbit;
        for (uint32_t blk = 0; blk < NB; ++blk) {
            for (uint32_t wi = 0; wi < 4u; ++wi) {
                uint32_t nz = 0;
                for (uint32_t bit = 0; bit < 32u; ++bit) {
                    int8_t tv = t[r * D + blk * 128u + wi * 32u + bit];
                    if (tv != 0) {
                        nz |= (1u << bit);
                        if (tv > 0) w[sign_base + (sbit >> 5)] |= (1u << (sbit & 31u));
                        sbit++;
                    }
                }
                w[nz_base + r * nb4 + blk * 4u + wi] = nz;
            }
            uint32_t sc_idx = sc_base + r * sc_rw + (blk >> 1);
            if ((blk & 1u) == 0u) w[sc_idx] |= (uint32_t)s[r * NB + blk];
            else w[sc_idx] |= ((uint32_t)s[r * NB + blk]) << 16u;
        }
    }
    *out_bytes = (size_t)total_w * 4u;
    return (uint8_t *)w;
}

static uint32_t *load_spv(const char *path, size_t *out_len) {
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

static int compare_f32_exact(const char *label, const float *ref, const float *got, size_t n) {
    size_t diffs = 0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        uint32_t a, b;
        memcpy(&a, &ref[i], 4);
        memcpy(&b, &got[i], 4);
        if (a != b) {
            if (diffs == 0) {
                fprintf(stderr, "FAIL %s: first diff idx=%zu ref=%.8g(0x%08x) got=%.8g(0x%08x)\n",
                        label, i, ref[i], a, got[i], b);
            }
            float d = fabsf(ref[i] - got[i]);
            if (d > max_abs) max_abs = d;
            diffs++;
        }
    }
    if (diffs != 0) {
        fprintf(stderr, "FAIL %s: diffs=%zu/%zu max_abs=%.6e\n", label, diffs, n, max_abs);
        return 1;
    }
    return 0;
}

int main(void) {
    const char *spv_dir = "engine/vulkan_m1/shaders/spv";
    char pbuf[512];

    TfVkSpv pipes[VK_PIPE_COUNT];
    memset(pipes, 0, sizeof(pipes));

    size_t sz_rot_p = 0, sz_gu = 0, sz_gu_sc = 0, sz_gu_bc = 0, sz_gu_sc_bc = 0;
    size_t sz_rot = 0, sz_rot_sc = 0, sz_rot_bc = 0, sz_rot_sc_bc = 0;
    snprintf(pbuf, sizeof(pbuf), "%s/ts_rot_f32_pairs.spv", spv_dir);
    uint32_t *w_rot_p = load_spv(pbuf, &sz_rot_p);
    snprintf(pbuf, sizeof(pbuf), "%s/moe_ptq_gate_up_mb.spv", spv_dir);
    uint32_t *w_gu = load_spv(pbuf, &sz_gu);
    snprintf(pbuf, sizeof(pbuf), "%s/moe_ptq_gate_up_mb_sc.spv", spv_dir);
    uint32_t *w_gu_sc = load_spv(pbuf, &sz_gu_sc);
    snprintf(pbuf, sizeof(pbuf), "%s/moe_ptq_gate_up_mb_bc.spv", spv_dir);
    uint32_t *w_gu_bc = load_spv(pbuf, &sz_gu_bc);
    snprintf(pbuf, sizeof(pbuf), "%s/moe_ptq_gate_up_mb_sc_bc.spv", spv_dir);
    uint32_t *w_gu_sc_bc = load_spv(pbuf, &sz_gu_sc_bc);
    snprintf(pbuf, sizeof(pbuf), "%s/moe_ptq_gate_up_rot_mb.spv", spv_dir);
    uint32_t *w_rot = load_spv(pbuf, &sz_rot);
    snprintf(pbuf, sizeof(pbuf), "%s/moe_ptq_gate_up_rot_mb_sc.spv", spv_dir);
    uint32_t *w_rot_sc = load_spv(pbuf, &sz_rot_sc);
    snprintf(pbuf, sizeof(pbuf), "%s/moe_ptq_gate_up_rot_mb_bc.spv", spv_dir);
    uint32_t *w_rot_bc = load_spv(pbuf, &sz_rot_bc);
    snprintf(pbuf, sizeof(pbuf), "%s/moe_ptq_gate_up_rot_mb_sc_bc.spv", spv_dir);
    uint32_t *w_rot_sc_bc = load_spv(pbuf, &sz_rot_sc_bc);

    pipes[VK_PIPE_TS_ROT_F32_PAIRS]      = (TfVkSpv){ w_rot_p,      sz_rot_p,      4, 20 };
    pipes[VK_PIPE_TS_GATE_UP_MB]         = (TfVkSpv){ w_gu,         sz_gu,         9, 16 };
    pipes[VK_PIPE_TS_GATE_UP_MB_SC]      = (TfVkSpv){ w_gu_sc,      sz_gu_sc,     11, 16 };
    pipes[VK_PIPE_TS_GATE_UP_MB_BC]      = (TfVkSpv){ w_gu_bc,      sz_gu_bc,      9, 16 };
    pipes[VK_PIPE_TS_GATE_UP_MB_SC_BC]   = (TfVkSpv){ w_gu_sc_bc,   sz_gu_sc_bc,  11, 16 };
    pipes[VK_PIPE_TS_GATE_UP_ROT_MB]     = (TfVkSpv){ w_rot,        sz_rot,       10, 16 };
    pipes[VK_PIPE_TS_GATE_UP_ROT_MB_SC]  = (TfVkSpv){ w_rot_sc,     sz_rot_sc,    12, 16 };
    pipes[VK_PIPE_TS_GATE_UP_ROT_MB_BC]  = (TfVkSpv){ w_rot_bc,     sz_rot_bc,    10, 16 };
    pipes[VK_PIPE_TS_GATE_UP_ROT_MB_SC_BC] = (TfVkSpv){ w_rot_sc_bc, sz_rot_sc_bc, 12, 16 };

    void *vk = tf_vk_l0_open_ephemeral(pipes, VK_PIPE_COUNT);
    if (!vk) {
        fprintf(stderr, "tf_vk_l0_open_ephemeral failed\n");
        return 1;
    }
    if (tf_vk_l0_compile_pipe(vk, VK_PIPE_TS_GATE_UP_MB_BC) != 0 ||
        tf_vk_l0_compile_pipe(vk, VK_PIPE_TS_GATE_UP_MB_SC_BC) != 0) {
        fprintf(stderr, "compile baseline bc pipes failed\n");
        return 1;
    }

    /* 8 experts across all 4 SSBOs (W0..W3), mixing 1-plane (PTQ1 or BITCOS) and 2-plane (PTQ2),
     * with sidecar ranks {0, 64, 128} and 4 tiles of cnt={1, 2, 3, 4} (10 pairs total). */
    const uint32_t n_exp = 8;
    const uint32_t n_tok = 16;
    const uint32_t n_pairs = 1 + 2 + 3 + 4 + 4 + 3 + 2 + 1; /* 20 pairs across 8 tiles */
    const uint32_t tile_cnts[8] = { 1, 2, 3, 4, 4, 3, 2, 1 };
    const uint32_t exp_buf[8]   = { 0, 1, 2, 3, 2, 0, 1, 3 };
    const int exp_two_p[8]      = { 0, 1, 0, 1, 0, 1, 0, 1 };
    const uint32_t exp_rank[8]  = { 0, 64, 128, 64, 128, 0, 64, 128 };

    void *m_x = NULL, *m_w[4] = {0}, *m_tiles = NULL, *m_pairs = NULL, *m_sinfo_ptq = NULL, *m_sinfo_bc = NULL;
    void *m_sc_ptq = NULL, *m_sc_bc = NULL, *m_z = NULL, *m_signs = NULL;
    void *m_h = NULL, *m_hr_ref = NULL, *m_hr_got = NULL;

    int32_t b_x = tf_vk_l0_alloc(vk, n_tok * D * 4, &m_x);
    int32_t b_w[4];
    for (int i = 0; i < 4; ++i) b_w[i] = tf_vk_l0_alloc(vk, 4 * 1024 * 1024, &m_w[i]);
    int32_t b_tiles = tf_vk_l0_alloc(vk, n_exp * 16, &m_tiles);
    int32_t b_pairs = tf_vk_l0_alloc(vk, n_pairs * 8, &m_pairs);
    int32_t b_sinfo_ptq = tf_vk_l0_alloc(vk, n_exp * 4, &m_sinfo_ptq);
    int32_t b_sinfo_bc = tf_vk_l0_alloc(vk, n_exp * 4, &m_sinfo_bc);
    int32_t b_sc_ptq = tf_vk_l0_alloc(vk, n_exp * 8, &m_sc_ptq);
    int32_t b_sc_bc = tf_vk_l0_alloc(vk, n_exp * 8, &m_sc_bc);
    int32_t b_z = tf_vk_l0_alloc(vk, n_pairs * 128 * 4, &m_z);
    int32_t b_signs = tf_vk_l0_alloc(vk, 128, &m_signs);
    int32_t b_h = tf_vk_l0_alloc(vk, n_pairs * MI * 4, &m_h);
    int32_t b_hr_ref = tf_vk_l0_alloc(vk, n_pairs * MI * 4, &m_hr_ref);
    int32_t b_hr_got = tf_vk_l0_alloc(vk, n_pairs * MI * 4, &m_hr_got);

    float *xf = (float *)m_x;
    for (uint32_t i = 0; i < n_tok * D; ++i) xf[i] = rand_f32(1.25f);
    float *zf = (float *)m_z;
    for (uint32_t i = 0; i < n_pairs * 128; ++i) zf[i] = rand_f32(0.25f);
    int8_t *sg = (int8_t *)m_signs;
    for (uint32_t i = 0; i < 128; ++i) sg[i] = (xorshift32() & 1u) ? 1 : -1;

    uint32_t *tu = (uint32_t *)m_tiles;
    uint32_t *pu = (uint32_t *)m_pairs;
    uint32_t cur_pair = 0;
    for (uint32_t e = 0; e < n_exp; ++e) {
        tu[e * 4 + 0] = e;
        tu[e * 4 + 1] = cur_pair;
        tu[e * 4 + 2] = tile_cnts[e];
        tu[e * 4 + 3] = 0;
        for (uint32_t j = 0; j < tile_cnts[e]; ++j) {
            pu[(cur_pair + j) * 2 + 0] = (cur_pair + j) % n_tok;
            /* Non-trivial permutation of output rows */
            pu[(cur_pair + j) * 2 + 1] = (n_pairs - 1u) - (cur_pair + j);
        }
        cur_pair += tile_cnts[e];
    }

    int8_t *t1 = (int8_t *)malloc((size_t)(2 * MI) * D);
    int8_t *t2 = (int8_t *)malloc((size_t)(2 * MI) * D);
    uint16_t *s1 = (uint16_t *)malloc((size_t)(2 * MI) * NB * sizeof(uint16_t));
    uint16_t *s2 = (uint16_t *)malloc((size_t)(2 * MI) * NB * sizeof(uint16_t));
    uint32_t buf_off_w[4] = { 17, 31, 7, 23 }; /* non-zero offsets */
    uint32_t *si_ptq = (uint32_t *)m_sinfo_ptq;
    uint32_t *si_bc = (uint32_t *)m_sinfo_bc;
    uint32_t *sc_ptq = (uint32_t *)m_sc_ptq;
    uint32_t *sc_bc = (uint32_t *)m_sc_bc;

    for (uint32_t e = 0; e < n_exp; ++e) {
        for (uint32_t r = 0; r < 2 * MI; ++r) {
            for (uint32_t i = 0; i < D; ++i) {
                if (e == 0 && r == 0) t1[r * D + i] = 0;
                else if (e == 0 && r == 1) t1[r * D + i] = (xorshift32() & 1u) ? 1 : -1;
                else t1[r * D + i] = (int8_t)((int)(xorshift32() % 3u) - 1);
                t2[r * D + i] = (int8_t)((int)(xorshift32() % 3u) - 1);
            }
            for (uint32_t b = 0; b < NB; ++b) {
                s1[r * NB + b] = f32_to_f16(0.02f + fabsf(rand_f32(0.08f)));
                s2[r * NB + b] = f32_to_f16(0.01f + fabsf(rand_f32(0.04f)));
            }
        }
        uint32_t bid = exp_buf[e];
        uint32_t u_words = (2 * MI) * (exp_rank[e] >> 5);
        uint32_t *sc_data = u_words ? (uint32_t *)malloc(u_words * 4) : NULL;
        for (uint32_t i = 0; i < u_words; ++i) sc_data[i] = xorshift32();

        /* PTQ slot */
        size_t nb_ptq = 0;
        uint8_t *enc_ptq = exp_two_p[e] ? encode_ptq2(t1, s1, t2, s2, 2 * MI, &nb_ptq)
                                        : encode_ptq1(t1, s1, 2 * MI, &nb_ptq);
        uint32_t off_p = buf_off_w[bid];
        memcpy((uint8_t *)m_w[bid] + (size_t)off_p * 4, enc_ptq, nb_ptq);
        uint32_t mat_words_p = (uint32_t)(nb_ptq / 4);
        if (u_words) memcpy((uint8_t *)m_w[bid] + (size_t)(off_p + mat_words_p) * 4, sc_data, u_words * 4);
        si_ptq[e] = encode_sinfo(off_p, bid, exp_two_p[e]);
        sc_ptq[e * 2 + 0] = mat_words_p;
        sc_ptq[e * 2 + 1] = exp_rank[e];
        buf_off_w[bid] += mat_words_p + u_words + 4;
        free(enc_ptq);

        /* BITCOS slot (1p uses BITCOS, 2p uses PTQ2) */
        if (exp_two_p[e]) {
            si_bc[e] = si_ptq[e];
            sc_bc[e * 2 + 0] = sc_ptq[e * 2 + 0];
            sc_bc[e * 2 + 1] = sc_ptq[e * 2 + 1];
        } else {
            size_t nb_bc = 0;
            uint8_t *enc_bc = encode_bitcos(t1, s1, 2 * MI, &nb_bc);
            uint32_t off_b = buf_off_w[bid];
            memcpy((uint8_t *)m_w[bid] + (size_t)off_b * 4, enc_bc, nb_bc);
            uint32_t mat_words_b = (uint32_t)(nb_bc / 4);
            if (u_words) memcpy((uint8_t *)m_w[bid] + (size_t)(off_b + mat_words_b) * 4, sc_data, u_words * 4);
            si_bc[e] = encode_sinfo(off_b, bid, 0);
            sc_bc[e * 2 + 0] = mat_words_b;
            sc_bc[e * 2 + 1] = exp_rank[e];
            buf_off_w[bid] += mat_words_b + u_words + 4;
            free(enc_bc);
        }
        free(sc_data);
    }
    free(t1); free(t2); free(s1); free(s2);

    int32_t s_rot_p = tf_vk_l0_make_set(vk, VK_PIPE_TS_ROT_F32_PAIRS, (int32_t[]){ b_h, b_signs, b_hr_ref, b_pairs }, 4);
    int32_t s_base_plain = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_MB, (int32_t[]){ b_x, b_w[0], b_w[1], b_tiles, b_pairs, b_sinfo_ptq, b_h, b_w[2], b_w[3] }, 9);
    int32_t s_base_sc    = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_MB_SC, (int32_t[]){ b_x, b_w[0], b_w[1], b_tiles, b_pairs, b_sinfo_ptq, b_h, b_w[2], b_w[3], b_sc_ptq, b_z }, 11);
    int32_t s_base_bc    = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_MB_BC, (int32_t[]){ b_x, b_w[0], b_w[1], b_tiles, b_pairs, b_sinfo_bc, b_h, b_w[2], b_w[3] }, 9);
    int32_t s_base_sc_bc = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_MB_SC_BC, (int32_t[]){ b_x, b_w[0], b_w[1], b_tiles, b_pairs, b_sinfo_bc, b_h, b_w[2], b_w[3], b_sc_bc, b_z }, 11);

    int32_t s_fuse_plain = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_ROT_MB, (int32_t[]){ b_x, b_w[0], b_w[1], b_tiles, b_pairs, b_sinfo_ptq, b_hr_got, b_w[2], b_w[3], b_signs }, 10);
    int32_t s_fuse_sc    = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_ROT_MB_SC, (int32_t[]){ b_x, b_w[0], b_w[1], b_tiles, b_pairs, b_sinfo_ptq, b_hr_got, b_w[2], b_w[3], b_sc_ptq, b_z, b_signs }, 12);
    int32_t s_fuse_bc    = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_ROT_MB_BC, (int32_t[]){ b_x, b_w[0], b_w[1], b_tiles, b_pairs, b_sinfo_bc, b_hr_got, b_w[2], b_w[3], b_signs }, 10);
    int32_t s_fuse_sc_bc = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_ROT_MB_SC_BC, (int32_t[]){ b_x, b_w[0], b_w[1], b_tiles, b_pairs, b_sinfo_bc, b_hr_got, b_w[2], b_w[3], b_sc_bc, b_z, b_signs }, 12);

    const struct {
        const char *name;
        uint32_t base_pipe, fuse_pipe;
        int32_t base_set, fuse_set;
    } variants[4] = {
        { "plain", VK_PIPE_TS_GATE_UP_MB,       VK_PIPE_TS_GATE_UP_ROT_MB,       s_base_plain, s_fuse_plain },
        { "sc",    VK_PIPE_TS_GATE_UP_MB_SC,    VK_PIPE_TS_GATE_UP_ROT_MB_SC,    s_base_sc,    s_fuse_sc    },
        { "bc",    VK_PIPE_TS_GATE_UP_MB_BC,    VK_PIPE_TS_GATE_UP_ROT_MB_BC,    s_base_bc,    s_fuse_bc    },
        { "sc_bc", VK_PIPE_TS_GATE_UP_MB_SC_BC, VK_PIPE_TS_GATE_UP_ROT_MB_SC_BC, s_base_sc_bc, s_fuse_sc_bc },
    };

    const uint32_t wgs[3] = { 256u, 128u, 64u };
    const PcTsMb pc_base = { n_exp, MI, D, 0 };
    const PcTsMbRot pc_fuse = { n_exp, MI, D, 1.0f / sqrtf(128.0f) };
    const PcTsRotPairs pc_rp = { MI, 128u, 1.0f / sqrtf(128.0f), 0u, n_pairs };
    int checked = 0;

    for (int vi = 0; vi < 4; ++vi) {
        memset(m_h, 0, n_pairs * MI * 4);
        memset(m_hr_ref, 0, n_pairs * MI * 4);
        if (tf_vk_l0_begin(vk) != 0) return 1;
        tf_vk_l0_dispatch(vk, variants[vi].base_pipe, variants[vi].base_set, &pc_base, sizeof(pc_base), (MI + 1) / 2, n_exp, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_ROT_F32_PAIRS, s_rot_p, &pc_rp, sizeof(pc_rp), MI / 128, n_pairs, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) return 1;

        for (int wi = 0; wi < 3; ++wi) {
            if (tf_vk_l0_compile_pipe_spec_u32(vk, variants[vi].fuse_pipe, wgs[wi]) != 0) {
                fprintf(stderr, "FAIL: compile_pipe_spec_u32 %s wg=%u\n", variants[vi].name, wgs[wi]);
                return 1;
            }
            memset(m_hr_got, 0, n_pairs * MI * 4);
            if (tf_vk_l0_begin(vk) != 0) return 1;
            tf_vk_l0_dispatch(vk, variants[vi].fuse_pipe, variants[vi].fuse_set, &pc_fuse, sizeof(pc_fuse), MI / 128, n_exp, 1);
            if (tf_vk_l0_submit_wait(vk) != 0) return 1;

            char lbl[64];
            snprintf(lbl, sizeof(lbl), "%s_wg%u", variants[vi].name, wgs[wi]);
            if (compare_f32_exact(lbl, (const float *)m_hr_ref, (const float *)m_hr_got, (size_t)n_pairs * MI) != 0) {
                return 1;
            }
            checked++;
        }
    }

    tf_vk_l0_close(vk);
    free(w_rot_p); free(w_gu); free(w_gu_sc); free(w_gu_bc); free(w_gu_sc_bc);
    free(w_rot); free(w_rot_sc); free(w_rot_bc); free(w_rot_sc_bc);
    printf("ts_fuse_rot_mid_read_vk_test: PASS (%d variant x WG combinations, 0 bit diffs across plain/sc/bc/sc_bc x WG={256,128,64})\n", checked);
    return 0;
}
