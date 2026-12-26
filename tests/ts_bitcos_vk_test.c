/*
 * Host Vulkan GPU 0-ULP differential test for BITCOS 1-plane MoE shaders.
 *
 * Compares all 8 BITCOS shaders (`*_bc.spv`) against the original `ptq1_0`/`ptq2_0`
 * shaders on real Qwen4 dimensions (D=2048, MI=512), across all 4 SSBOs (W0..W3),
 * non-zero variable-length word offsets, mixed 1-plane BITCOS + 2-plane PTQ2 experts,
 * all sidecar rank tiers (0/0, 64/16, 128/32), single-token and token-pair M2,
 * batched MB (cnt=1,2,3,4), and adversarial rows (all-zero, all-nonzero, sign-bit wraps).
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
};

typedef struct {
    uint32_t n_uniq, topk, n, k;
} PcTsM2;

typedef struct {
    uint32_t n_tiles, n, k, _pad;
} PcTsMb;

typedef struct {
    uint32_t n_uniq, topk, k, other_dim, mode;
} PcScProjM2;

typedef struct {
    uint32_t n_tiles, k, other_dim, mode, _pad;
} PcScProjMb;

static uint64_t rng_state = 0x20261222B17C05ULL;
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
    size_t nz_words = rows * nb * 4;
    size_t sc_words = (rows * nb + 1) / 2;
    uint32_t *row_offs = (uint32_t *)calloc(rows, sizeof(uint32_t));
    uint32_t *nz = (uint32_t *)calloc(nz_words, sizeof(uint32_t));
    uint32_t *sc = (uint32_t *)calloc(sc_words, sizeof(uint32_t));

    size_t max_sign_words = ((rows * cols) >> 5) + 2;
    uint32_t *signs = (uint32_t *)calloc(max_sign_words, sizeof(uint32_t));
    uint32_t total_nnz = 0;

    for (size_t r = 0; r < rows; ++r) {
        row_offs[r] = total_nnz;
        for (size_t b = 0; b < nb; ++b) {
            size_t sc_idx = r * nb + b;
            if ((sc_idx & 1u) == 0u) sc[sc_idx >> 1] |= (uint32_t)scales[sc_idx];
            else sc[sc_idx >> 1] |= ((uint32_t)scales[sc_idx] << 16);
            for (size_t wi = 0; wi < 4; ++wi) {
                uint32_t m = 0;
                for (size_t bi = 0; bi < 32; ++bi) {
                    int8_t v = trits[r * cols + b * 128 + wi * 32 + bi];
                    if (v != 0) {
                        m |= (1u << bi);
                        if (v > 0) signs[total_nnz >> 5] |= (1u << (total_nnz & 31u));
                        total_nnz++;
                    }
                }
                nz[(r * nb + b) * 4 + wi] = m;
            }
        }
    }
    size_t sign_words = (total_nnz >> 5) + 2;
    size_t total_words = 1 + rows + nz_words + sc_words + sign_words;
    *out_bytes = total_words * 4;
    uint32_t *out = (uint32_t *)calloc(total_words, sizeof(uint32_t));
    size_t p = 0;
    out[p++] = (uint32_t)total_words;
    memcpy(out + p, row_offs, rows * 4); p += rows;
    memcpy(out + p, nz, nz_words * 4); p += nz_words;
    memcpy(out + p, sc, sc_words * 4); p += sc_words;
    memcpy(out + p, signs, sign_words * 4); p += sign_words;
    free(row_offs); free(nz); free(sc); free(signs);
    return (uint8_t *)out;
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

static void fill_trits(int8_t *trits, uint16_t *scales, size_t rows, size_t cols, uint32_t zero_permille, int adversarial) {
    size_t nb = cols / 128;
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
            scales[r * nb + b] = f32_to_f16(rand_f32(0.05f));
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
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "FATAL: short read %s\n", path); exit(2); }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static int compare_exact(const char *name, const void *a, const void *b, size_t bytes, int is_bf16) {
    if (memcmp(a, b, bytes) == 0) {
        printf("  [PASS] %-28s 0 differing bits (%zu bytes checked)\n", name, bytes);
        return 0;
    }
    size_t diffs = 0;
    if (is_bf16) {
        const uint16_t *pa = (const uint16_t *)a, *pb = (const uint16_t *)b;
        for (size_t i = 0; i < bytes / 2; ++i) {
            if (pa[i] != pb[i]) {
                if (diffs < 8) fprintf(stderr, "    diff[%zu]: ptq=0x%04x bc=0x%04x\n", i, pa[i], pb[i]);
                diffs++;
            }
        }
    } else {
        const uint32_t *pa = (const uint32_t *)a, *pb = (const uint32_t *)b;
        for (size_t i = 0; i < bytes / 4; ++i) {
            if (pa[i] != pb[i]) {
                float fa, fb; memcpy(&fa, &pa[i], 4); memcpy(&fb, &pb[i], 4);
                if (diffs < 8) fprintf(stderr, "    diff[%zu]: ptq=%.8g (0x%08x) bc=%.8g (0x%08x)\n", i, fa, pa[i], fb, pb[i]);
                diffs++;
            }
        }
    }
    fprintf(stderr, "  [FAIL] %-28s %zu differing elements!\n", name, diffs);
    return 1;
}

int main(void) {
    const char *dir = "engine/vulkan_m1/shaders/spv";
    const struct { const char *file; uint32_t bindings; uint32_t pc; } specs[18] = {
        { "moe_ptq_gate_up_m2.spv",      8, 16 }, // 0
        { "moe_ptq_down_m2.spv",         8, 16 }, // 1
        { "moe_ptq_gate_up_m2_sc.spv",  10, 16 }, // 2
        { "moe_ptq_down_m2_sc.spv",     10, 16 }, // 3
        { "moe_ptq_gate_up_mb.spv",      9, 16 }, // 4
        { "moe_ptq_down_mb.spv",         9, 16 }, // 5
        { "moe_ptq_gate_up_mb_sc.spv",  11, 16 }, // 6
        { "moe_ptq_down_mb_sc.spv",     11, 16 }, // 7
        { "moe_ptq_gate_up_m2_bc.spv",   8, 16 }, // 8
        { "moe_ptq_down_m2_bc.spv",      8, 16 }, // 9
        { "moe_ptq_gate_up_m2_sc_bc.spv",10, 16 }, // 10
        { "moe_ptq_down_m2_sc_bc.spv",  10, 16 }, // 11
        { "moe_ptq_gate_up_mb_bc.spv",   9, 16 }, // 12
        { "moe_ptq_down_mb_bc.spv",      9, 16 }, // 13
        { "moe_ptq_gate_up_mb_sc_bc.spv",11, 16 }, // 14
        { "moe_ptq_down_mb_sc_bc.spv",  11, 16 }, // 15
        { "moe_sc_proj_m2.spv",          9, 20 }, // 16
        { "moe_sc_proj_mb.spv",         10, 20 }, // 17
    };

    TfVkSpv pipes[18];
    uint32_t *spv_mem[18];
    for (int i = 0; i < 18; ++i) {
        char path[512];
        snprintf(path, sizeof(path), "%s/%s", dir, specs[i].file);
        size_t len = 0;
        spv_mem[i] = load_spv(path, &len);
        pipes[i] = (TfVkSpv){ spv_mem[i], len, specs[i].bindings, specs[i].pc };
    }

    void *vk = tf_vk_l0_open(pipes, 18);
    if (!vk) { fprintf(stderr, "FATAL: tf_vk_l0_open failed\n"); return 2; }

    // Allocate weight SSBOs for PTQ pack (p_w[0..3]) and BITCOS pack (b_w[0..3]).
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

    // Build 4 experts across W0, W1, W3 (1-plane) and W2 (2-plane).
    const struct { uint32_t buf_id; uint32_t byte_off; int two; uint32_t gu_r; uint32_t dn_r; uint32_t zpm; int adv; } exps[4] = {
        { 0,     0, 0,  64, 16, 507, 1 },
        { 1,  4096, 0, 128, 32, 507, 0 },
        { 3,  8192, 0,   0,  0, 800, 0 },
        { 2,     0, 1,   0,  0, 507, 0 },
    };

    int8_t *t1_gu = (int8_t *)malloc((size_t)(2 * MI) * D);
    uint16_t *s1_gu = (uint16_t *)malloc((size_t)(2 * MI) * NB_GU * 2);
    int8_t *t1_dn = (int8_t *)malloc((size_t)D * MI);
    uint16_t *s1_dn = (uint16_t *)malloc((size_t)D * NB_DN * 2);
    int8_t *t2_gu = (int8_t *)malloc((size_t)(2 * MI) * D);
    uint16_t *s2_gu = (uint16_t *)malloc((size_t)(2 * MI) * NB_GU * 2);
    int8_t *t2_dn = (int8_t *)malloc((size_t)D * MI);
    uint16_t *s2_dn = (uint16_t *)malloc((size_t)D * NB_DN * 2);

    for (int e = 0; e < 4; ++e) {
        fill_trits(t1_gu, s1_gu, 2 * MI, D, exps[e].zpm, exps[e].adv);
        fill_trits(t1_dn, s1_dn, D, MI, exps[e].zpm, exps[e].adv);
        size_t sc_b = sidecar_size(exps[e].gu_r, exps[e].dn_r);
        uint8_t *sc_buf = sc_b ? (uint8_t *)malloc(sc_b) : NULL;
        if (sc_buf) fill_sidecar(sc_buf, exps[e].gu_r, exps[e].dn_r);

        size_t p_gu_b, p_dn_b, b_gu_b, b_dn_b;
        uint8_t *p_gu, *p_dn, *b_gu, *b_dn;
        if (exps[e].two) {
            fill_trits(t2_gu, s2_gu, 2 * MI, D, 355, 0);
            fill_trits(t2_dn, s2_dn, D, MI, 355, 0);
            p_gu = encode_ptq2_matrix(t1_gu, s1_gu, t2_gu, s2_gu, 2 * MI, D, &p_gu_b);
            p_dn = encode_ptq2_matrix(t1_dn, s1_dn, t2_dn, s2_dn, D, MI, &p_dn_b);
            b_gu = (uint8_t *)malloc(p_gu_b); memcpy(b_gu, p_gu, p_gu_b); b_gu_b = p_gu_b;
            b_dn = (uint8_t *)malloc(p_dn_b); memcpy(b_dn, p_dn, p_dn_b); b_dn_b = p_dn_b;
        } else {
            p_gu = encode_ptq1_matrix(t1_gu, s1_gu, 2 * MI, D, &p_gu_b);
            p_dn = encode_ptq1_matrix(t1_dn, s1_dn, D, MI, &p_dn_b);
            b_gu = encode_bitcos1_matrix(t1_gu, s1_gu, 2 * MI, D, &b_gu_b);
            b_dn = encode_bitcos1_matrix(t1_dn, s1_dn, D, MI, &b_dn_b);
            printf("  expert %d (1p, W%u, sc=%u/%u): ptq=%zu B -> bitcos=%zu B (saved %+.1f%%)\n",
                   e, exps[e].buf_id, exps[e].gu_r, exps[e].dn_r, p_gu_b + p_dn_b, b_gu_b + b_dn_b,
                   100.0 * (1.0 - (double)(b_gu_b + b_dn_b) / (double)(p_gu_b + p_dn_b)));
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

    // Shared inputs (4 tokens of X[4, D], 16 rows of HR[16, MI]).
    void *x_p, *hr_p, *union_p, *tiles_p, *pairs_p;
    int32_t b_x = tf_vk_l0_alloc(vk, 4 * D * 4, &x_p);
    int32_t b_hr = tf_vk_l0_alloc(vk, 16 * MI * 4, &hr_p);
    int32_t b_union = tf_vk_l0_alloc(vk, 16 * 16, &union_p);
    int32_t b_tiles = tf_vk_l0_alloc(vk, 16 * 16, &tiles_p);
    int32_t b_pairs = tf_vk_l0_alloc(vk, 32 * 8, &pairs_p);

    float *xf = (float *)x_p, *hrf = (float *)hr_p;
    for (size_t i = 0; i < 4 * D; ++i) xf[i] = rand_f32(1.5f);
    for (size_t i = 0; i < 16 * MI; ++i) hrf[i] = rand_f32(1.5f);

    // M2 union: 4 entries covering token-pair (0), tok0-only (1), tok1-only (2), token-pair 2p (3).
    uint32_t *um = (uint32_t *)union_p;
    const uint32_t u_init[4][4] = {
        { 0, 0, 0, 0 },           // slot 0 (W0, 1p, 64/16): two=true
        { 1, 1, 0xffffffffu, 0 }, // slot 1 (W1, 1p, 128/32): tok0 only
        { 2, 0xffffffffu, 1, 0 }, // slot 2 (W3, 1p, 0/0): tok1 only
        { 3, 2, 2, 0 },           // slot 3 (W2, 2p, 0/0): two=true
    };
    memcpy(um, u_init, sizeof(u_init));

    // MB tiles: 4 tiles covering cnt=4 (slot 0), cnt=3 (slot 1), cnt=2 (slot 2), cnt=1 (slot 3) = 10 pairs total!
    uint32_t *tm = (uint32_t *)tiles_p;
    uint32_t *pm = (uint32_t *)pairs_p;
    const uint32_t t_init[4][4] = {
        { 0, 0, 4, 0 },
        { 1, 4, 3, 0 },
        { 2, 7, 2, 0 },
        { 3, 9, 1, 0 },
    };
    memcpy(tm, t_init, sizeof(t_init));
    for (uint32_t i = 0; i < 10; ++i) {
        pm[i * 2 + 0] = i % 4u; // x_tok_idx
        pm[i * 2 + 1] = i;      // out_row_idx
    }

    // Outputs and sidecar Z buffers (PTQ vs BITCOS).
    void *h_p_p, *h_b_p, *ys_p_p, *ys_b_p, *z_p_p, *z_b_p;
    int32_t b_h_p = tf_vk_l0_alloc(vk, 16 * MI * 4, &h_p_p);
    int32_t b_h_b = tf_vk_l0_alloc(vk, 16 * MI * 4, &h_b_p);
    int32_t b_ys_p = tf_vk_l0_alloc(vk, 16 * D * 2, &ys_p_p);
    int32_t b_ys_b = tf_vk_l0_alloc(vk, 16 * D * 2, &ys_b_p);
    int32_t b_z_p = tf_vk_l0_alloc(vk, 32 * 128 * 4, &z_p_p);
    int32_t b_z_b = tf_vk_l0_alloc(vk, 32 * 128 * 4, &z_b_p);

    int fails = 0;

    // --- 1 & 2: M2 plain (gate_up_m2, down_m2) ---
    {
        memset(h_p_p, 0, 16 * MI * 4); memset(h_b_p, 0, 16 * MI * 4);
        memset(ys_p_p, 0, 16 * D * 2); memset(ys_b_p, 0, 16 * D * 2);
        int32_t s_gu_p = tf_vk_l0_make_set(vk, 0, (int32_t[]){ b_x, p_w[0], p_w[1], b_union, b_p_sinfo, b_h_p, p_w[2], p_w[3] }, 8);
        int32_t s_gu_b = tf_vk_l0_make_set(vk, 8, (int32_t[]){ b_x, b_w[0], b_w[1], b_union, b_b_sinfo, b_h_b, b_w[2], b_w[3] }, 8);
        int32_t s_dn_p = tf_vk_l0_make_set(vk, 1, (int32_t[]){ b_hr, p_w[0], p_w[1], b_union, b_p_sinfo, b_ys_p, p_w[2], p_w[3] }, 8);
        int32_t s_dn_b = tf_vk_l0_make_set(vk, 9, (int32_t[]){ b_hr, b_w[0], b_w[1], b_union, b_b_sinfo, b_ys_b, b_w[2], b_w[3] }, 8);
        PcTsM2 pc_gu = { 4, TOPK, MI, D }, pc_dn = { 4, TOPK, D, MI };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 0, s_gu_p, &pc_gu, sizeof(pc_gu), (MI + 3) / 4, 4, 1);
        tf_vk_l0_dispatch(vk, 8, s_gu_b, &pc_gu, sizeof(pc_gu), (MI + 3) / 4, 4, 1);
        tf_vk_l0_dispatch(vk, 1, s_dn_p, &pc_dn, sizeof(pc_dn), (D + 7) / 8, 4, 1);
        tf_vk_l0_dispatch(vk, 9, s_dn_b, &pc_dn, sizeof(pc_dn), (D + 7) / 8, 4, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "submit failed\n"); return 2; }
        fails += compare_exact("moe_ptq_gate_up_m2_bc", h_p_p, h_b_p, 16 * MI * 4, 0);
        fails += compare_exact("moe_ptq_down_m2_bc", ys_p_p, ys_b_p, 16 * D * 2, 1);
    }

    // --- 3 & 4: M2 with sidecars (gate_up_m2_sc, down_m2_sc) ---
    {
        memset(h_p_p, 0, 16 * MI * 4); memset(h_b_p, 0, 16 * MI * 4);
        memset(ys_p_p, 0, 16 * D * 2); memset(ys_b_p, 0, 16 * D * 2);
        memset(z_p_p, 0, 32 * 128 * 4); memset(z_b_p, 0, 32 * 128 * 4);
        int32_t s_pgu_p = tf_vk_l0_make_set(vk, 16, (int32_t[]){ b_x, p_w[0], p_w[1], p_w[2], p_w[3], b_union, b_p_sinfo, b_p_scinfo, b_z_p }, 9);
        int32_t s_pgu_b = tf_vk_l0_make_set(vk, 16, (int32_t[]){ b_x, b_w[0], b_w[1], b_w[2], b_w[3], b_union, b_b_sinfo, b_b_scinfo, b_z_b }, 9);
        int32_t s_gu_p  = tf_vk_l0_make_set(vk,  2, (int32_t[]){ b_x, p_w[0], p_w[1], b_union, b_p_sinfo, b_h_p, p_w[2], p_w[3], b_p_scinfo, b_z_p }, 10);
        int32_t s_gu_b  = tf_vk_l0_make_set(vk, 10, (int32_t[]){ b_x, b_w[0], b_w[1], b_union, b_b_sinfo, b_h_b, b_w[2], b_w[3], b_b_scinfo, b_z_b }, 10);
        PcScProjM2 pp_gu = { 4, TOPK, D, MI, 0 };
        PcTsM2 pc_gu = { 4, TOPK, MI, D };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 16, s_pgu_p, &pp_gu, sizeof(pp_gu), 128 >> 5, 4, 1);
        tf_vk_l0_dispatch(vk, 16, s_pgu_b, &pp_gu, sizeof(pp_gu), 128 >> 5, 4, 1);
        tf_vk_l0_dispatch(vk,  2, s_gu_p,  &pc_gu, sizeof(pc_gu), (MI + 3) / 4, 4, 1);
        tf_vk_l0_dispatch(vk, 10, s_gu_b,  &pc_gu, sizeof(pc_gu), (MI + 3) / 4, 4, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "submit failed\n"); return 2; }
        fails += compare_exact("moe_ptq_gate_up_m2_sc_bc", h_p_p, h_b_p, 16 * MI * 4, 0);

        memset(z_p_p, 0, 32 * 128 * 4); memset(z_b_p, 0, 32 * 128 * 4);
        int32_t s_pdn_p = tf_vk_l0_make_set(vk, 16, (int32_t[]){ b_hr, p_w[0], p_w[1], p_w[2], p_w[3], b_union, b_p_sinfo, b_p_scinfo, b_z_p }, 9);
        int32_t s_pdn_b = tf_vk_l0_make_set(vk, 16, (int32_t[]){ b_hr, b_w[0], b_w[1], b_w[2], b_w[3], b_union, b_b_sinfo, b_b_scinfo, b_z_b }, 9);
        int32_t s_dn_p  = tf_vk_l0_make_set(vk,  3, (int32_t[]){ b_hr, p_w[0], p_w[1], b_union, b_p_sinfo, b_ys_p, p_w[2], p_w[3], b_p_scinfo, b_z_p }, 10);
        int32_t s_dn_b  = tf_vk_l0_make_set(vk, 11, (int32_t[]){ b_hr, b_w[0], b_w[1], b_union, b_b_sinfo, b_ys_b, b_w[2], b_w[3], b_b_scinfo, b_z_b }, 10);
        PcScProjM2 pp_dn = { 4, TOPK, MI, D, 1 };
        PcTsM2 pc_dn = { 4, TOPK, D, MI };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 16, s_pdn_p, &pp_dn, sizeof(pp_dn), 32 >> 1, 4, 1);
        tf_vk_l0_dispatch(vk, 16, s_pdn_b, &pp_dn, sizeof(pp_dn), 32 >> 1, 4, 1);
        tf_vk_l0_dispatch(vk,  3, s_dn_p,  &pc_dn, sizeof(pc_dn), (D + 7) / 8, 4, 1);
        tf_vk_l0_dispatch(vk, 11, s_dn_b,  &pc_dn, sizeof(pc_dn), (D + 7) / 8, 4, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "submit failed\n"); return 2; }
        fails += compare_exact("moe_ptq_down_m2_sc_bc", ys_p_p, ys_b_p, 16 * D * 2, 1);
    }

    // --- 5 & 6: MB plain (gate_up_mb, down_mb) ---
    {
        memset(h_p_p, 0, 16 * MI * 4); memset(h_b_p, 0, 16 * MI * 4);
        memset(ys_p_p, 0, 16 * D * 2); memset(ys_b_p, 0, 16 * D * 2);
        int32_t s_gu_p = tf_vk_l0_make_set(vk,  4, (int32_t[]){ b_x, p_w[0], p_w[1], b_tiles, b_pairs, b_p_sinfo, b_h_p, p_w[2], p_w[3] }, 9);
        int32_t s_gu_b = tf_vk_l0_make_set(vk, 12, (int32_t[]){ b_x, b_w[0], b_w[1], b_tiles, b_pairs, b_b_sinfo, b_h_b, b_w[2], b_w[3] }, 9);
        int32_t s_dn_p = tf_vk_l0_make_set(vk,  5, (int32_t[]){ b_hr, p_w[0], p_w[1], b_tiles, b_pairs, b_p_sinfo, b_ys_p, p_w[2], p_w[3] }, 9);
        int32_t s_dn_b = tf_vk_l0_make_set(vk, 13, (int32_t[]){ b_hr, b_w[0], b_w[1], b_tiles, b_pairs, b_b_sinfo, b_ys_b, b_w[2], b_w[3] }, 9);
        PcTsMb pc_gu = { 4, MI, D, 0 }, pc_dn = { 4, D, MI, 0 };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk,  4, s_gu_p, &pc_gu, sizeof(pc_gu), (MI + 1) / 2, 4, 1);
        tf_vk_l0_dispatch(vk, 12, s_gu_b, &pc_gu, sizeof(pc_gu), (MI + 1) / 2, 4, 1);
        tf_vk_l0_dispatch(vk,  5, s_dn_p, &pc_dn, sizeof(pc_dn), (D + 3) / 4, 4, 1);
        tf_vk_l0_dispatch(vk, 13, s_dn_b, &pc_dn, sizeof(pc_dn), (D + 3) / 4, 4, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "submit failed\n"); return 2; }
        fails += compare_exact("moe_ptq_gate_up_mb_bc", h_p_p, h_b_p, 16 * MI * 4, 0);
        fails += compare_exact("moe_ptq_down_mb_bc", ys_p_p, ys_b_p, 16 * D * 2, 1);
    }

    // --- 7 & 8: MB with sidecars (gate_up_mb_sc, down_mb_sc) ---
    {
        memset(h_p_p, 0, 16 * MI * 4); memset(h_b_p, 0, 16 * MI * 4);
        memset(ys_p_p, 0, 16 * D * 2); memset(ys_b_p, 0, 16 * D * 2);
        memset(z_p_p, 0, 32 * 128 * 4); memset(z_b_p, 0, 32 * 128 * 4);
        int32_t s_pgu_p = tf_vk_l0_make_set(vk, 17, (int32_t[]){ b_x, p_w[0], p_w[1], p_w[2], p_w[3], b_tiles, b_pairs, b_p_sinfo, b_p_scinfo, b_z_p }, 10);
        int32_t s_pgu_b = tf_vk_l0_make_set(vk, 17, (int32_t[]){ b_x, b_w[0], b_w[1], b_w[2], b_w[3], b_tiles, b_pairs, b_b_sinfo, b_b_scinfo, b_z_b }, 10);
        int32_t s_gu_p  = tf_vk_l0_make_set(vk,  6, (int32_t[]){ b_x, p_w[0], p_w[1], b_tiles, b_pairs, b_p_sinfo, b_h_p, p_w[2], p_w[3], b_p_scinfo, b_z_p }, 11);
        int32_t s_gu_b  = tf_vk_l0_make_set(vk, 14, (int32_t[]){ b_x, b_w[0], b_w[1], b_tiles, b_pairs, b_b_sinfo, b_h_b, b_w[2], b_w[3], b_b_scinfo, b_z_b }, 11);
        PcScProjMb pp_gu = { 4, D, MI, 0, 0 };
        PcTsMb pc_gu = { 4, MI, D, 0 };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 17, s_pgu_p, &pp_gu, sizeof(pp_gu), 128 >> 5, 4, 1);
        tf_vk_l0_dispatch(vk, 17, s_pgu_b, &pp_gu, sizeof(pp_gu), 128 >> 5, 4, 1);
        tf_vk_l0_dispatch(vk,  6, s_gu_p,  &pc_gu, sizeof(pc_gu), (MI + 1) / 2, 4, 1);
        tf_vk_l0_dispatch(vk, 14, s_gu_b,  &pc_gu, sizeof(pc_gu), (MI + 1) / 2, 4, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "submit failed\n"); return 2; }
        fails += compare_exact("moe_ptq_gate_up_mb_sc_bc", h_p_p, h_b_p, 16 * MI * 4, 0);

        memset(z_p_p, 0, 32 * 128 * 4); memset(z_b_p, 0, 32 * 128 * 4);
        int32_t s_pdn_p = tf_vk_l0_make_set(vk, 17, (int32_t[]){ b_hr, p_w[0], p_w[1], p_w[2], p_w[3], b_tiles, b_pairs, b_p_sinfo, b_p_scinfo, b_z_p }, 10);
        int32_t s_pdn_b = tf_vk_l0_make_set(vk, 17, (int32_t[]){ b_hr, b_w[0], b_w[1], b_w[2], b_w[3], b_tiles, b_pairs, b_b_sinfo, b_b_scinfo, b_z_b }, 10);
        int32_t s_dn_p  = tf_vk_l0_make_set(vk,  7, (int32_t[]){ b_hr, p_w[0], p_w[1], b_tiles, b_pairs, b_p_sinfo, b_ys_p, p_w[2], p_w[3], b_p_scinfo, b_z_p }, 11);
        int32_t s_dn_b  = tf_vk_l0_make_set(vk, 15, (int32_t[]){ b_hr, b_w[0], b_w[1], b_tiles, b_pairs, b_b_sinfo, b_ys_b, b_w[2], b_w[3], b_b_scinfo, b_z_b }, 11);
        PcScProjMb pp_dn = { 4, MI, D, 1, 0 };
        PcTsMb pc_dn = { 4, D, MI, 0 };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 17, s_pdn_p, &pp_dn, sizeof(pp_dn), 32 >> 1, 4, 1);
        tf_vk_l0_dispatch(vk, 17, s_pdn_b, &pp_dn, sizeof(pp_dn), 32 >> 1, 4, 1);
        tf_vk_l0_dispatch(vk,  7, s_dn_p,  &pc_dn, sizeof(pc_dn), (D + 3) / 4, 4, 1);
        tf_vk_l0_dispatch(vk, 15, s_dn_b,  &pc_dn, sizeof(pc_dn), (D + 3) / 4, 4, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "submit failed\n"); return 2; }
        fails += compare_exact("moe_ptq_down_mb_sc_bc", ys_p_p, ys_b_p, 16 * D * 2, 1);
    }

    // --- 9: Non-multiple-of-4/8 odd-tail `n` uniform-barrier check across M2 + MB BITCOS ---
    {
        // MI_ODD=5 (< 8) and D_ODD=9 (< 16) force half 1 inactive (active_half=false) AND clamped rows
        // on the tail workgroup of gate_up_m2, down_m2, gate_up_mb, and down_mb!
        const uint32_t MI_ODD = 5u;
        const uint32_t D_ODD = 9u;
        const uint32_t OFF_GU = 2u * 1024u * 1024u;
        const uint32_t OFF_DN = 3u * 1024u * 1024u;

        int8_t *ot_gu = (int8_t *)malloc((size_t)(2u * MI_ODD) * D);
        uint16_t *os_gu = (uint16_t *)malloc((size_t)(2u * MI_ODD) * NB_GU * 2u);
        int8_t *ot_dn = (int8_t *)malloc((size_t)D_ODD * MI);
        uint16_t *os_dn = (uint16_t *)malloc((size_t)D_ODD * NB_DN * 2u);
        fill_trits(ot_gu, os_gu, 2u * MI_ODD, D, 507u, 1);
        fill_trits(ot_dn, os_dn, D_ODD, MI, 507u, 1);

        size_t op_gu_b, ob_gu_b, op_dn_b, ob_dn_b;
        uint8_t *op_gu = encode_ptq1_matrix(ot_gu, os_gu, 2u * MI_ODD, D, &op_gu_b);
        uint8_t *ob_gu = encode_bitcos1_matrix(ot_gu, os_gu, 2u * MI_ODD, D, &ob_gu_b);
        uint8_t *op_dn = encode_ptq1_matrix(ot_dn, os_dn, D_ODD, MI, &op_dn_b);
        uint8_t *ob_dn = encode_bitcos1_matrix(ot_dn, os_dn, D_ODD, MI, &ob_dn_b);

        // Slot 4: odd gate_up matrix (2*MI_ODD x D) in W0.
        memcpy(p_wp[0] + OFF_GU, op_gu, op_gu_b);
        memcpy(b_wp[0] + OFF_GU, ob_gu, ob_gu_b);
        p_sinfo[4] = encode_sinfo(OFF_GU / 4u, 0u, 0);
        b_sinfo[4] = encode_sinfo(OFF_GU / 4u, 0u, 0);

        // Slot 5: odd down matrix (D_ODD x MI) in W0. Since D_ODD < 128, ptq1_0 down reads at rec_base + 0;
        // bitcos1_0 down reads at rec_base + W[rec_base], so prefix a 1-word header stub (value 1) before ob_dn.
        uint32_t stub_words = 1u;
        memcpy(p_wp[0] + OFF_DN, op_dn, op_dn_b);
        memcpy(b_wp[0] + OFF_DN, &stub_words, 4u);
        memcpy(b_wp[0] + OFF_DN + 4u, ob_dn, ob_dn_b);
        p_sinfo[5] = encode_sinfo(OFF_DN / 4u, 0u, 0);
        b_sinfo[5] = encode_sinfo(OFF_DN / 4u, 0u, 0);

        free(ot_gu); free(os_gu); free(ot_dn); free(os_dn);
        free(op_gu); free(ob_gu); free(op_dn); free(ob_dn);

        // Reuse union[0] / tile[0] for slot 4 (gate_up) and union[1] / tile[1] for slot 5 (down).
        const uint32_t u_odd_gu[1][4] = { { 4u, 0u, 0u, 0u } };
        const uint32_t u_odd_dn[1][4] = { { 5u, 0u, 0u, 0u } };
        const uint32_t t_odd_gu[1][4] = { { 4u, 0u, 4u, 0u } };
        const uint32_t t_odd_dn[1][4] = { { 5u, 0u, 4u, 0u } };

        int32_t s_gu_m2_p = tf_vk_l0_make_set(vk,  0, (int32_t[]){ b_x, p_w[0], p_w[1], b_union, b_p_sinfo, b_h_p, p_w[2], p_w[3] }, 8);
        int32_t s_gu_m2_b = tf_vk_l0_make_set(vk,  8, (int32_t[]){ b_x, b_w[0], b_w[1], b_union, b_b_sinfo, b_h_b, b_w[2], b_w[3] }, 8);
        int32_t s_dn_m2_p = tf_vk_l0_make_set(vk,  1, (int32_t[]){ b_hr, p_w[0], p_w[1], b_union, b_p_sinfo, b_ys_p, p_w[2], p_w[3] }, 8);
        int32_t s_dn_m2_b = tf_vk_l0_make_set(vk,  9, (int32_t[]){ b_hr, b_w[0], b_w[1], b_union, b_b_sinfo, b_ys_b, b_w[2], b_w[3] }, 8);
        int32_t s_gu_mb_p = tf_vk_l0_make_set(vk,  4, (int32_t[]){ b_x, p_w[0], p_w[1], b_tiles, b_pairs, b_p_sinfo, b_h_p, p_w[2], p_w[3] }, 9);
        int32_t s_gu_mb_b = tf_vk_l0_make_set(vk, 12, (int32_t[]){ b_x, b_w[0], b_w[1], b_tiles, b_pairs, b_b_sinfo, b_h_b, b_w[2], b_w[3] }, 9);
        int32_t s_dn_mb_p = tf_vk_l0_make_set(vk,  5, (int32_t[]){ b_hr, p_w[0], p_w[1], b_tiles, b_pairs, b_p_sinfo, b_ys_p, p_w[2], p_w[3] }, 9);
        int32_t s_dn_mb_b = tf_vk_l0_make_set(vk, 13, (int32_t[]){ b_hr, b_w[0], b_w[1], b_tiles, b_pairs, b_b_sinfo, b_ys_b, b_w[2], b_w[3] }, 9);

        memcpy(um, u_odd_gu, sizeof(u_odd_gu));
        memset(h_p_p, 0, 16 * MI_ODD * 4); memset(h_b_p, 0, 16 * MI_ODD * 4);
        PcTsM2 pc_gu_odd = { 1, TOPK, MI_ODD, D };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 0, s_gu_m2_p, &pc_gu_odd, sizeof(pc_gu_odd), (MI_ODD + 3) / 4, 1, 1);
        tf_vk_l0_dispatch(vk, 8, s_gu_m2_b, &pc_gu_odd, sizeof(pc_gu_odd), (MI_ODD + 3) / 4, 1, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "submit failed (odd gu M2)\n"); return 2; }
        fails += compare_exact("moe_ptq_gate_up_m2_bc_odd", h_p_p, h_b_p, 16 * MI_ODD * 4, 0);

        memcpy(um, u_odd_dn, sizeof(u_odd_dn));
        memset(ys_p_p, 0, 16 * D_ODD * 2); memset(ys_b_p, 0, 16 * D_ODD * 2);
        PcTsM2 pc_dn_odd = { 1, TOPK, D_ODD, MI };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, 1, s_dn_m2_p, &pc_dn_odd, sizeof(pc_dn_odd), (D_ODD + 7) / 8, 1, 1);
        tf_vk_l0_dispatch(vk, 9, s_dn_m2_b, &pc_dn_odd, sizeof(pc_dn_odd), (D_ODD + 7) / 8, 1, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "submit failed (odd dn M2)\n"); return 2; }
        fails += compare_exact("moe_ptq_down_m2_bc_odd", ys_p_p, ys_b_p, 16 * D_ODD * 2, 1);

        memcpy(tm, t_odd_gu, sizeof(t_odd_gu));
        memset(h_p_p, 0, 16 * MI_ODD * 4); memset(h_b_p, 0, 16 * MI_ODD * 4);
        PcTsMb pc_gu_mb_odd = { 1, MI_ODD, D, 0 };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk,  4, s_gu_mb_p, &pc_gu_mb_odd, sizeof(pc_gu_mb_odd), (MI_ODD + 1) / 2, 1, 1);
        tf_vk_l0_dispatch(vk, 12, s_gu_mb_b, &pc_gu_mb_odd, sizeof(pc_gu_mb_odd), (MI_ODD + 1) / 2, 1, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "submit failed (odd gu MB)\n"); return 2; }
        fails += compare_exact("moe_ptq_gate_up_mb_bc_odd", h_p_p, h_b_p, 16 * MI_ODD * 4, 0);

        memcpy(tm, t_odd_dn, sizeof(t_odd_dn));
        memset(ys_p_p, 0, 16 * D_ODD * 2); memset(ys_b_p, 0, 16 * D_ODD * 2);
        PcTsMb pc_dn_mb_odd = { 1, D_ODD, MI, 0 };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk,  5, s_dn_mb_p, &pc_dn_mb_odd, sizeof(pc_dn_mb_odd), (D_ODD + 3) / 4, 1, 1);
        tf_vk_l0_dispatch(vk, 13, s_dn_mb_b, &pc_dn_mb_odd, sizeof(pc_dn_mb_odd), (D_ODD + 3) / 4, 1, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "submit failed (odd dn MB)\n"); return 2; }
        fails += compare_exact("moe_ptq_down_mb_bc_odd", ys_p_p, ys_b_p, 16 * D_ODD * 2, 1);
    }

    tf_vk_l0_close(vk);
    for (int i = 0; i < 18; ++i) free(spv_mem[i]);
    if (fails == 0) {
        printf("ALL 8 BITCOS VULKAN SHADERS PASSED: 0 DIFFERING BITS (0 ULP)!\n");
        return 0;
    }
    fprintf(stderr, "FAILED: %d shader(s) differed\n", fails);
    return 1;
}
