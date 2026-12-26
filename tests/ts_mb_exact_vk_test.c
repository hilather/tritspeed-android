/*
 * Host Vulkan GPU 0-ULP tile-occupancy invariance test for PR 74 Round 2 exact
 * batched prefill MoE shaders (`moe_ptq_*_mb{,_sc}{,_bc}_exact.spv`).
 *
 * Verifies on real Qwen4 dimensions (D=2048, MI=512) across all 4 SSBOs (W0..W3),
 * both 2-plane (PTQ2) and 1-plane (PTQ1 & BITCOS) experts, and all sidecar rank tiers
 * (0/0, 64/16, 128/32):
 *   1. For every shader variant (`mb_exact`, `mb_sc_exact`, `mb_bc_exact`, `mb_sc_bc_exact`,
 *      both `gate_up` and `down`), running the SAME token at tile occupancies
 *      CNT = 1 (slot 0), CNT = 2 (slot 1), CNT = 3 (slot 2), and CNT = 4 (slot 3)
 *      produces literally 0 differing bits (0 ULP).
 *   2. Each BITCOS `*_bc_exact.spv` variant matches its PTQ `*_exact.spv` counterpart
 *      at literally 0 differing bits (0 ULP).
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
    NB_GU = D / 128,
    NB_DN = MI / 128,
    N_EXPS = 4,
    N_PAIRS = 4 * 10, /* 4 experts * (1 + 2 + 3 + 4) = 40 pairs */
};

typedef struct {
    uint32_t n_tiles, n, k, _pad;
} PcTsMb;

typedef struct {
    uint32_t n_tiles, k, other_dim, mode, _pad;
} PcScProjMb;

static uint64_t rng_state = 0x20261226E4AC7001ULL;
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

static uint8_t *encode_ptq1_matrix(const int8_t *trits, const uint16_t *scales, size_t rows, size_t cols, size_t *out_bytes) {
    size_t nb = cols / 128;
    *out_bytes = rows * nb * 28;
    uint8_t *buf = (uint8_t *)calloc(1, *out_bytes);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            pack_ptq1_block(trits + (r * cols + b * 128), scales[r * nb + b], buf + (r * nb + b) * 28);
        }
    }
    return buf;
}

static uint8_t *encode_ptq2_matrix(const int8_t *t1, const uint16_t *s1, const int8_t *t2, const uint16_t *s2,
                                   size_t rows, size_t cols, size_t *out_bytes) {
    size_t nb = cols / 128;
    *out_bytes = rows * nb * 56;
    uint8_t *buf = (uint8_t *)calloc(1, *out_bytes);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            uint8_t *dst = buf + (r * nb + b) * 56;
            pack_ptq1_block(t1 + (r * cols + b * 128), s1[r * nb + b], dst);
            pack_ptq1_block(t2 + (r * cols + b * 128), s2[r * nb + b], dst + 28);
        }
    }
    return buf;
}

static uint8_t *encode_bitcos1_matrix(const int8_t *trits, const uint16_t *scales, size_t rows, size_t cols, size_t *out_bytes) {
    size_t nb = cols / 128;
    size_t sc_rw = nb / 2;
    uint64_t total_nnz = 0;
    for (size_t i = 0; i < rows * cols; ++i) {
        if (trits[i] != 0) total_nnz++;
    }
    uint64_t sign_words = (total_nnz >> 5) + 2;
    uint64_t hdr_words = 1 + rows;
    uint64_t nz_words = (uint64_t)rows * nb * 4;
    uint64_t sc_words = (uint64_t)rows * sc_rw;
    uint64_t total_words = hdr_words + nz_words + sc_words + sign_words;
    *out_bytes = (size_t)(total_words * 4);
    uint32_t *w = (uint32_t *)calloc((size_t)total_words, 4);
    w[0] = (uint32_t)total_words;
    uint32_t *row_sb = w + 1;
    uint32_t *nz = w + hdr_words;
    uint32_t *sc = nz + nz_words;
    uint32_t *signs = sc + sc_words;

    uint32_t sbit = 0;
    for (size_t r = 0; r < rows; ++r) {
        row_sb[r] = sbit;
        for (size_t b = 0; b < nb; ++b) {
            const int8_t *bt = trits + (r * cols + b * 128);
            uint32_t *nzp = nz + (r * nb + b) * 4;
            for (size_t k = 0; k < 128; ++k) {
                int8_t v = bt[k];
                if (v != 0) {
                    nzp[k >> 5] |= (1u << (k & 31));
                    if (v > 0) signs[sbit >> 5] |= (1u << (sbit & 31));
                    sbit++;
                }
            }
            uint16_t sf = scales[r * nb + b];
            size_t sc_idx = r * sc_rw + (b >> 1);
            if ((b & 1) == 0) sc[sc_idx] |= (uint32_t)sf;
            else sc[sc_idx] |= ((uint32_t)sf << 16);
        }
    }
    return (uint8_t *)w;
}

static size_t sidecar_size(uint32_t gu_rank, uint32_t dn_rank) {
    size_t gu_w = gu_rank ? (2u * MI * (gu_rank >> 5) + D * (gu_rank >> 5) + (gu_rank >> 1)) : 0u;
    size_t dn_w = dn_rank ? (D * (dn_rank >> 3) + dn_rank * (MI >> 3) + dn_rank) : 0u;
    return (gu_w + dn_w) * 4u;
}

static void fill_sidecar(uint8_t *buf, uint32_t gu_rank, uint32_t dn_rank) {
    uint32_t *w = (uint32_t *)buf;
    size_t off = 0;
    if (gu_rank) {
        size_t u_words = 2u * MI * (gu_rank >> 5);
        size_t v_words = D * (gu_rank >> 5);
        for (size_t i = 0; i < u_words + v_words; ++i) w[off++] = xorshift32();
        for (size_t i = 0; i < gu_rank / 2u; ++i) {
            float a0 = rand_f32(0.05f), a1 = rand_f32(0.05f);
            uint32_t u0, u1; memcpy(&u0, &a0, 4); memcpy(&u1, &a1, 4);
            w[off++] = (u0 >> 16) | (u1 & 0xFFFF0000u);
        }
    }
    if (dn_rank) {
        size_t ba_words = D * (dn_rank >> 3) + dn_rank * (MI >> 3);
        for (size_t i = 0; i < ba_words; ++i) w[off++] = xorshift32();
        for (size_t i = 0; i < dn_rank; ++i) {
            float ad = rand_f32(0.02f);
            uint32_t u; memcpy(&u, &ad, 4);
            w[off++] = u;
        }
    }
}

static void fill_trits(int8_t *t, uint16_t *sc, size_t rows, size_t cols, uint32_t zero_pm) {
    size_t nb = cols / 128;
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            sc[r * nb + b] = f32_to_f16(0.01f + (float)(xorshift32() % 500u) * 0.0005f);
            int8_t *bt = t + (r * cols + b * 128);
            for (size_t k = 0; k < 128; ++k) {
                uint32_t u = xorshift32() % 1000u;
                bt[k] = (u < zero_pm) ? 0 : ((u & 1u) ? 1 : -1);
            }
        }
    }
}

static uint32_t *load_spv(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t *buf = (uint32_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "read failed: %s\n", path); exit(2);
    }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static int compare_rows_exact(const char *label, const void *buf, uint32_t row_a, uint32_t row_b,
                              size_t row_bytes, int is_bf16) {
    const uint8_t *pa = (const uint8_t *)buf + (size_t)row_a * row_bytes;
    const uint8_t *pb = (const uint8_t *)buf + (size_t)row_b * row_bytes;
    if (memcmp(pa, pb, row_bytes) == 0) return 0;
    size_t diffs = 0;
    if (is_bf16) {
        const uint16_t *ua = (const uint16_t *)pa, *ub = (const uint16_t *)pb;
        for (size_t i = 0; i < row_bytes / 2; ++i) {
            if (ua[i] != ub[i]) {
                if (diffs < 4) fprintf(stderr, "    %s diff[%zu]: 0x%04x vs 0x%04x\n", label, i, ua[i], ub[i]);
                diffs++;
            }
        }
    } else {
        const uint32_t *ua = (const uint32_t *)pa, *ub = (const uint32_t *)pb;
        for (size_t i = 0; i < row_bytes / 4; ++i) {
            if (ua[i] != ub[i]) {
                if (diffs < 4) fprintf(stderr, "    %s diff[%zu]: 0x%08x vs 0x%08x\n", label, i, ua[i], ub[i]);
                diffs++;
            }
        }
    }
    fprintf(stderr, "  [FAIL] %s: %zu differing elements\n", label, diffs);
    return 1;
}

static int verify_cnt_invariance(const char *name, const void *buf, size_t row_bytes, int is_bf16) {
    int f = 0;
    /* Each expert e has 4 tiles of sizes 1, 2, 3, 4 (10 rows total per expert):
     *   CNT=1: row base+0 (target token at slot 0)
     *   CNT=2: row base+2 (target token at slot 1)
     *   CNT=3: row base+5 (target token at slot 2)
     *   CNT=4: row base+9 (target token at slot 3)
     */
    for (uint32_t e = 0; e < N_EXPS; ++e) {
        uint32_t base = e * 10u;
        uint32_t r1 = base + 0u;
        uint32_t rows[3] = { base + 2u, base + 5u, base + 9u };
        const char *tags[3] = { "CNT1_vs_CNT2", "CNT1_vs_CNT3", "CNT1_vs_CNT4" };
        for (int k = 0; k < 3; ++k) {
            char lbl[128];
            snprintf(lbl, sizeof(lbl), "%s[exp%u %s]", name, e, tags[k]);
            f += compare_rows_exact(lbl, buf, r1, rows[k], row_bytes, is_bf16);
        }
    }
    if (f == 0) printf("  [PASS] %-34s 0 differing bits across CNT=1,2,3,4 (4 experts)\n", name);
    return f;
}

static int compare_bufs_exact(const char *name, const void *a, const void *b, size_t bytes) {
    if (memcmp(a, b, bytes) == 0) {
        printf("  [PASS] %-34s 0 differing bits (%zu bytes PTQ vs BITCOS)\n", name, bytes);
        return 0;
    }
    fprintf(stderr, "  [FAIL] %-34s PTQ vs BITCOS differed!\n", name);
    return 1;
}

int main(void) {
    const char *dir = "engine/vulkan_m1/shaders/spv";
    const struct { const char *file; uint32_t bindings; uint32_t pc; } specs[9] = {
        { "moe_ptq_gate_up_mb_exact.spv",       9, 16 }, // 0
        { "moe_ptq_down_mb_exact.spv",          9, 16 }, // 1
        { "moe_ptq_gate_up_mb_sc_exact.spv",   11, 16 }, // 2
        { "moe_ptq_down_mb_sc_exact.spv",      11, 16 }, // 3
        { "moe_ptq_gate_up_mb_bc_exact.spv",    9, 16 }, // 4
        { "moe_ptq_down_mb_bc_exact.spv",       9, 16 }, // 5
        { "moe_ptq_gate_up_mb_sc_bc_exact.spv",11, 16 }, // 6
        { "moe_ptq_down_mb_sc_bc_exact.spv",   11, 16 }, // 7
        { "moe_sc_proj_mb.spv",                10, 20 }, // 8
    };

    TfVkSpv pipes[9];
    uint32_t *spv_mem[9];
    for (int i = 0; i < 9; ++i) {
        char path[512];
        snprintf(path, sizeof(path), "%s/%s", dir, specs[i].file);
        size_t len = 0;
        spv_mem[i] = load_spv(path, &len);
        pipes[i] = (TfVkSpv){ spv_mem[i], len, specs[i].bindings, specs[i].pc };
    }

    void *vk = tf_vk_l0_open_ephemeral(pipes, 9);
    if (!vk) { fprintf(stderr, "FATAL: tf_vk_l0_open_ephemeral failed\n"); return 2; }

    const size_t WBUF_SZ = 4 * 1024 * 1024;
    int32_t p_w[4], b_w[4];
    uint8_t *p_wp[4], *b_wp[4];
    for (int i = 0; i < 4; ++i) {
        void *mp = NULL, *mb = NULL;
        p_w[i] = tf_vk_l0_alloc(vk, WBUF_SZ, &mp);
        b_w[i] = tf_vk_l0_alloc(vk, WBUF_SZ, &mb);
        p_wp[i] = (uint8_t *)mp; memset(p_wp[i], 0, WBUF_SZ);
        b_wp[i] = (uint8_t *)mb; memset(b_wp[i], 0, WBUF_SZ);
    }

    void *p_sinfo_p, *b_sinfo_p, *p_scinfo_p, *b_scinfo_p;
    int32_t b_p_sinfo = tf_vk_l0_alloc(vk, 16 * 4, &p_sinfo_p);
    int32_t b_b_sinfo = tf_vk_l0_alloc(vk, 16 * 4, &b_sinfo_p);
    int32_t b_p_scinfo = tf_vk_l0_alloc(vk, 16 * 8, &p_scinfo_p);
    int32_t b_b_scinfo = tf_vk_l0_alloc(vk, 16 * 8, &b_scinfo_p);
    uint32_t *p_sinfo = (uint32_t *)p_sinfo_p, *b_sinfo = (uint32_t *)b_sinfo_p;
    uint32_t *p_scinfo = (uint32_t *)p_scinfo_p, *b_scinfo = (uint32_t *)b_scinfo_p;

    /* 2x 2-plane experts (W0, W2) + 2x 1-plane experts (W1, W3), with and without sidecars. */
    const struct { uint32_t buf_id; uint32_t byte_off; int two; uint32_t gu_r; uint32_t dn_r; uint32_t zpm; } exps[N_EXPS] = {
        { 0,    0, 1,   0,  0, 507 },
        { 2, 4096, 1,  64, 16, 420 },
        { 1, 4096, 0, 128, 32, 507 },
        { 3, 8192, 0,   0,  0, 650 },
    };

    int8_t *t1_gu = (int8_t *)malloc((size_t)(2 * MI) * D);
    uint16_t *s1_gu = (uint16_t *)malloc((size_t)(2 * MI) * NB_GU * 2);
    int8_t *t1_dn = (int8_t *)malloc((size_t)D * MI);
    uint16_t *s1_dn = (uint16_t *)malloc((size_t)D * NB_DN * 2);
    int8_t *t2_gu = (int8_t *)malloc((size_t)(2 * MI) * D);
    uint16_t *s2_gu = (uint16_t *)malloc((size_t)(2 * MI) * NB_GU * 2);
    int8_t *t2_dn = (int8_t *)malloc((size_t)D * MI);
    uint16_t *s2_dn = (uint16_t *)malloc((size_t)D * NB_DN * 2);

    for (int e = 0; e < N_EXPS; ++e) {
        fill_trits(t1_gu, s1_gu, 2 * MI, D, exps[e].zpm);
        fill_trits(t1_dn, s1_dn, D, MI, exps[e].zpm);
        size_t sc_b = sidecar_size(exps[e].gu_r, exps[e].dn_r);
        uint8_t *sc_buf = sc_b ? (uint8_t *)malloc(sc_b) : NULL;
        if (sc_buf) fill_sidecar(sc_buf, exps[e].gu_r, exps[e].dn_r);

        size_t p_gu_b, p_dn_b, b_gu_b, b_dn_b;
        uint8_t *p_gu, *p_dn, *b_gu, *b_dn;
        if (exps[e].two) {
            fill_trits(t2_gu, s2_gu, 2 * MI, D, 355);
            fill_trits(t2_dn, s2_dn, D, MI, 355);
            p_gu = encode_ptq2_matrix(t1_gu, s1_gu, t2_gu, s2_gu, 2 * MI, D, &p_gu_b);
            p_dn = encode_ptq2_matrix(t1_dn, s1_dn, t2_dn, s2_dn, D, MI, &p_dn_b);
            b_gu = (uint8_t *)malloc(p_gu_b); memcpy(b_gu, p_gu, p_gu_b); b_gu_b = p_gu_b;
            b_dn = (uint8_t *)malloc(p_dn_b); memcpy(b_dn, p_dn, p_dn_b); b_dn_b = p_dn_b;
        } else {
            p_gu = encode_ptq1_matrix(t1_gu, s1_gu, 2 * MI, D, &p_gu_b);
            p_dn = encode_ptq1_matrix(t1_dn, s1_dn, D, MI, &p_dn_b);
            b_gu = encode_bitcos1_matrix(t1_gu, s1_gu, 2 * MI, D, &b_gu_b);
            b_dn = encode_bitcos1_matrix(t1_dn, s1_dn, D, MI, &b_dn_b);
        }

        uint32_t off = exps[e].byte_off;
        memcpy(p_wp[exps[e].buf_id] + off, p_gu, p_gu_b);
        memcpy(p_wp[exps[e].buf_id] + off + p_gu_b, p_dn, p_dn_b);
        if (sc_buf) memcpy(p_wp[exps[e].buf_id] + off + p_gu_b + p_dn_b, sc_buf, sc_b);

        memcpy(b_wp[exps[e].buf_id] + off, b_gu, b_gu_b);
        memcpy(b_wp[exps[e].buf_id] + off + b_gu_b, b_dn, b_dn_b);
        if (sc_buf) memcpy(b_wp[exps[e].buf_id] + off + b_gu_b + b_dn_b, sc_buf, sc_b);

        p_sinfo[e] = encode_sinfo(off / 4u, exps[e].buf_id, exps[e].two);
        b_sinfo[e] = encode_sinfo(off / 4u, exps[e].buf_id, exps[e].two);
        uint32_t ranks = exps[e].gu_r | (exps[e].dn_r << 16);
        p_scinfo[e * 2 + 0] = sc_b ? (uint32_t)((p_gu_b + p_dn_b) / 4u) : 0u;
        p_scinfo[e * 2 + 1] = ranks;
        b_scinfo[e * 2 + 0] = sc_b ? (uint32_t)((b_gu_b + b_dn_b) / 4u) : 0u;
        b_scinfo[e * 2 + 1] = ranks;

        free(p_gu); free(p_dn); free(b_gu); free(b_dn); free(sc_buf);
    }
    free(t1_gu); free(s1_gu); free(t1_dn); free(s1_dn);
    free(t2_gu); free(s2_gu); free(t2_dn); free(s2_dn);

    /* 4 distinct input tokens (token 0 = target token tested at CNT=1,2,3,4; tokens 1..3 = distractors). */
    void *x_p, *hr_p, *tiles_p, *pairs_p;
    int32_t b_x = tf_vk_l0_alloc(vk, 4 * D * 4, &x_p);
    int32_t b_hr = tf_vk_l0_alloc(vk, N_PAIRS * MI * 4, &hr_p);
    int32_t b_tiles = tf_vk_l0_alloc(vk, 16 * 16, &tiles_p);
    int32_t b_pairs = tf_vk_l0_alloc(vk, N_PAIRS * 8, &pairs_p);

    float *xf = (float *)x_p, *hrf = (float *)hr_p;
    for (size_t i = 0; i < 4 * D; ++i) xf[i] = rand_f32(1.5f);
    float target_hr[MI];
    for (size_t i = 0; i < MI; ++i) target_hr[i] = rand_f32(1.5f);

    uint32_t *tm = (uint32_t *)tiles_p;
    uint32_t *pm = (uint32_t *)pairs_p;
    uint32_t n_tiles = 0;
    uint32_t p_idx = 0;
    for (uint32_t e = 0; e < N_EXPS; ++e) {
        for (uint32_t cnt = 1; cnt <= 4; ++cnt) {
            tm[n_tiles * 4 + 0] = e;
            tm[n_tiles * 4 + 1] = p_idx;
            tm[n_tiles * 4 + 2] = cnt;
            tm[n_tiles * 4 + 3] = 0;
            n_tiles++;
            for (uint32_t j = 0; j < cnt; ++j) {
                uint32_t is_target = (j + 1u == cnt) ? 1u : 0u;
                pm[p_idx * 2 + 0] = is_target ? 0u : (1u + (j % 3u));
                pm[p_idx * 2 + 1] = p_idx;
                if (is_target) {
                    memcpy(hrf + (size_t)p_idx * MI, target_hr, sizeof(target_hr));
                } else {
                    for (size_t k = 0; k < MI; ++k) hrf[(size_t)p_idx * MI + k] = rand_f32(1.5f);
                }
                p_idx++;
            }
        }
    }

    void *h_p_p, *h_b_p, *ys_p_p, *ys_b_p, *z_p_p, *z_b_p;
    int32_t b_h_p = tf_vk_l0_alloc(vk, N_PAIRS * MI * 4, &h_p_p);
    int32_t b_h_b = tf_vk_l0_alloc(vk, N_PAIRS * MI * 4, &h_b_p);
    int32_t b_ys_p = tf_vk_l0_alloc(vk, N_PAIRS * D * 2, &ys_p_p);
    int32_t b_ys_b = tf_vk_l0_alloc(vk, N_PAIRS * D * 2, &ys_b_p);
    int32_t b_z_p = tf_vk_l0_alloc(vk, N_PAIRS * 128 * 4, &z_p_p);
    int32_t b_z_b = tf_vk_l0_alloc(vk, N_PAIRS * 128 * 4, &z_b_p);

    int fails = 0;

    /* 1. Plain MB exact (PTQ & BITCOS, gate_up & down) */
    {
        memset(h_p_p, 0, N_PAIRS * MI * 4); memset(h_b_p, 0, N_PAIRS * MI * 4);
        memset(ys_p_p, 0, N_PAIRS * D * 2); memset(ys_b_p, 0, N_PAIRS * D * 2);
        int32_t s_gu_p = tf_vk_l0_make_set(vk, 0, (int32_t[]){ b_x, p_w[0], p_w[1], b_tiles, b_pairs, b_p_sinfo, b_h_p, p_w[2], p_w[3] }, 9);
        int32_t s_gu_b = tf_vk_l0_make_set(vk, 4, (int32_t[]){ b_x, b_w[0], b_w[1], b_tiles, b_pairs, b_b_sinfo, b_h_b, b_w[2], b_w[3] }, 9);
        int32_t s_dn_p = tf_vk_l0_make_set(vk, 1, (int32_t[]){ b_hr, p_w[0], p_w[1], b_tiles, b_pairs, b_p_sinfo, b_ys_p, p_w[2], p_w[3] }, 9);
        int32_t s_dn_b = tf_vk_l0_make_set(vk, 5, (int32_t[]){ b_hr, b_w[0], b_w[1], b_tiles, b_pairs, b_b_sinfo, b_ys_b, b_w[2], b_w[3] }, 9);
        PcTsMb pc_gu = { n_tiles, MI, D, 0 }, pc_dn = { n_tiles, D, MI, 0 };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 0, s_gu_p, &pc_gu, sizeof(pc_gu), (MI + 1) / 2, n_tiles, 1);
        tf_vk_l0_dispatch(vk, 4, s_gu_b, &pc_gu, sizeof(pc_gu), (MI + 1) / 2, n_tiles, 1);
        tf_vk_l0_dispatch(vk, 1, s_dn_p, &pc_dn, sizeof(pc_dn), (D + 3) / 4, n_tiles, 1);
        tf_vk_l0_dispatch(vk, 5, s_dn_b, &pc_dn, sizeof(pc_dn), (D + 3) / 4, n_tiles, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "submit failed\n"); return 2; }
        fails += verify_cnt_invariance("moe_ptq_gate_up_mb_exact", h_p_p, MI * 4, 0);
        fails += verify_cnt_invariance("moe_ptq_gate_up_mb_bc_exact", h_b_p, MI * 4, 0);
        fails += verify_cnt_invariance("moe_ptq_down_mb_exact", ys_p_p, D * 2, 1);
        fails += verify_cnt_invariance("moe_ptq_down_mb_bc_exact", ys_b_p, D * 2, 1);
        fails += compare_bufs_exact("gate_up_mb_exact vs bc_exact", h_p_p, h_b_p, N_PAIRS * MI * 4);
        fails += compare_bufs_exact("down_mb_exact vs bc_exact", ys_p_p, ys_b_p, N_PAIRS * D * 2);
    }

    /* 2. Sidecar MB exact (PTQ & BITCOS, gate_up_sc & down_sc) */
    {
        memset(h_p_p, 0, N_PAIRS * MI * 4); memset(h_b_p, 0, N_PAIRS * MI * 4);
        memset(ys_p_p, 0, N_PAIRS * D * 2); memset(ys_b_p, 0, N_PAIRS * D * 2);
        memset(z_p_p, 0, N_PAIRS * 128 * 4); memset(z_b_p, 0, N_PAIRS * 128 * 4);
        int32_t s_pgu_p = tf_vk_l0_make_set(vk, 8, (int32_t[]){ b_x, p_w[0], p_w[1], p_w[2], p_w[3], b_tiles, b_pairs, b_p_sinfo, b_p_scinfo, b_z_p }, 10);
        int32_t s_pgu_b = tf_vk_l0_make_set(vk, 8, (int32_t[]){ b_x, b_w[0], b_w[1], b_w[2], b_w[3], b_tiles, b_pairs, b_b_sinfo, b_b_scinfo, b_z_b }, 10);
        int32_t s_gu_p  = tf_vk_l0_make_set(vk, 2, (int32_t[]){ b_x, p_w[0], p_w[1], b_tiles, b_pairs, b_p_sinfo, b_h_p, p_w[2], p_w[3], b_p_scinfo, b_z_p }, 11);
        int32_t s_gu_b  = tf_vk_l0_make_set(vk, 6, (int32_t[]){ b_x, b_w[0], b_w[1], b_tiles, b_pairs, b_b_sinfo, b_h_b, b_w[2], b_w[3], b_b_scinfo, b_z_b }, 11);
        PcScProjMb pp_gu = { n_tiles, D, MI, 0, 0 };
        PcTsMb pc_gu = { n_tiles, MI, D, 0 };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 8, s_pgu_p, &pp_gu, sizeof(pp_gu), 128 >> 5, n_tiles, 1);
        tf_vk_l0_dispatch(vk, 8, s_pgu_b, &pp_gu, sizeof(pp_gu), 128 >> 5, n_tiles, 1);
        tf_vk_l0_dispatch(vk, 2, s_gu_p,  &pc_gu, sizeof(pc_gu), (MI + 1) / 2, n_tiles, 1);
        tf_vk_l0_dispatch(vk, 6, s_gu_b,  &pc_gu, sizeof(pc_gu), (MI + 1) / 2, n_tiles, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "submit failed\n"); return 2; }
        fails += verify_cnt_invariance("moe_ptq_gate_up_mb_sc_exact", h_p_p, MI * 4, 0);
        fails += verify_cnt_invariance("moe_ptq_gate_up_mb_sc_bc_exact", h_b_p, MI * 4, 0);
        fails += compare_bufs_exact("gate_up_mb_sc_exact vs bc_exact", h_p_p, h_b_p, N_PAIRS * MI * 4);

        memset(z_p_p, 0, N_PAIRS * 128 * 4); memset(z_b_p, 0, N_PAIRS * 128 * 4);
        int32_t s_pdn_p = tf_vk_l0_make_set(vk, 8, (int32_t[]){ b_hr, p_w[0], p_w[1], p_w[2], p_w[3], b_tiles, b_pairs, b_p_sinfo, b_p_scinfo, b_z_p }, 10);
        int32_t s_pdn_b = tf_vk_l0_make_set(vk, 8, (int32_t[]){ b_hr, b_w[0], b_w[1], b_w[2], b_w[3], b_tiles, b_pairs, b_b_sinfo, b_b_scinfo, b_z_b }, 10);
        int32_t s_dn_p  = tf_vk_l0_make_set(vk, 3, (int32_t[]){ b_hr, p_w[0], p_w[1], b_tiles, b_pairs, b_p_sinfo, b_ys_p, p_w[2], p_w[3], b_p_scinfo, b_z_p }, 11);
        int32_t s_dn_b  = tf_vk_l0_make_set(vk, 7, (int32_t[]){ b_hr, b_w[0], b_w[1], b_tiles, b_pairs, b_b_sinfo, b_ys_b, b_w[2], b_w[3], b_b_scinfo, b_z_b }, 11);
        PcScProjMb pp_dn = { n_tiles, MI, D, 1, 0 };
        PcTsMb pc_dn = { n_tiles, D, MI, 0 };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 8, s_pdn_p, &pp_dn, sizeof(pp_dn), 32 >> 1, n_tiles, 1);
        tf_vk_l0_dispatch(vk, 8, s_pdn_b, &pp_dn, sizeof(pp_dn), 32 >> 1, n_tiles, 1);
        tf_vk_l0_dispatch(vk, 3, s_dn_p,  &pc_dn, sizeof(pc_dn), (D + 3) / 4, n_tiles, 1);
        tf_vk_l0_dispatch(vk, 7, s_dn_b,  &pc_dn, sizeof(pc_dn), (D + 3) / 4, n_tiles, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "submit failed\n"); return 2; }
        fails += verify_cnt_invariance("moe_ptq_down_mb_sc_exact", ys_p_p, D * 2, 1);
        fails += verify_cnt_invariance("moe_ptq_down_mb_sc_bc_exact", ys_b_p, D * 2, 1);
        fails += compare_bufs_exact("down_mb_sc_exact vs bc_exact", ys_p_p, ys_b_p, N_PAIRS * D * 2);
    }

    tf_vk_l0_close(vk);
    for (int i = 0; i < 9; ++i) free(spv_mem[i]);
    if (fails == 0) {
        printf("ALL 8 EXACT MB PREFILL SHADERS PASSED: 0 DIFFERING BITS ACROSS CNT=1..4 & PTQ/BITCOS!\n");
        return 0;
    }
    fprintf(stderr, "FAILED: %d check(s) differed\n", fails);
    return 1;
}
