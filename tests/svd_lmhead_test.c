/*
 * Host Vulkan differential test for exact Cauchy-Schwarz SVD lm_head (`svd_lmhead_s0..s6.comp`).
 *
 * Compares the 7-stage GPU SVD lm_head pipeline against dense `q4_gemv_m2.comp` (and exact CPU
 * Q4 group-64 reference) across:
 *   1) M=1, Q8_0, realistic pruning + exact top1 & top2 margin
 *   2) M=2, Q8_0, fused 2-token Stage-2 scan + intentional BF16 tie-break test
 *   3) M=2, Q4_0, fused 2-token Stage-2 scan
 *   4) M=2, Q8_0, high-residual dense fallback (cnt > dense_thresh -> 0 ULP across ALL V logits!)
 *   5) M=4, Q8_0, fused 4-token Stage-2 scan (stepSpecM path)
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../engine/vulkan_m1/vk_layer0.h"

static uint32_t rng_state = 0x56444C4Du;
static uint32_t xorshift32(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}
static float rand_sym(void) {
    return ((float)(xorshift32() & 0xFFFFu) / 32767.5f) - 1.0f;
}

static uint16_t f32_to_bf16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, 4);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((bits >> 16) | 0x40u);
    return (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
static float bf16_to_f32(uint16_t b) {
    uint32_t bits = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}
static uint16_t f32_to_fp16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x7fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7bffu);
    uint32_t h = sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13);
    return (uint16_t)h;
}
static float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant, e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            bits = sign | (e << 23) | ((m & 0x03ffu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static uint32_t *load_spv(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ERROR: cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t *buf = (uint32_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "ERROR: read %s\n", path); exit(1); }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

typedef struct {
    uint32_t n, k, out_off, act, streams, y_stride;
} PcQ4M2;

typedef struct {
    uint32_t D, V, r, u_type, n_tok, top_k, dense_thresh;
    float eps_extra;
    uint32_t slot_words, off_z, off_norms, off_scnt, off_sids, off_ssc, off_ub, off_surv;
} PcSvdLm;

static uint32_t align16(uint32_t x) { return (x + 15u) & ~15u; }

/* Quantize W [V, D] to exact TensorFold Q4 group-64 and overwrite W with its exact dequantized values. */
static void quantize_q4_g64_inplace(float *w, uint32_t V, uint32_t D, uint8_t *w_q4, uint16_t *sc, uint16_t *bi) {
    uint32_t G = D / 64u;
    for (uint32_t v = 0; v < V; ++v) {
        float *row = w + (size_t)v * D;
        for (uint32_t g = 0; g < G; ++g) {
            float lo = row[g * 64], hi = row[g * 64];
            for (uint32_t i = 1; i < 64; ++i) {
                float val = row[g * 64 + i];
                if (val < lo) lo = val;
                if (val > hi) hi = val;
            }
            uint16_t sc16 = f32_to_bf16((hi - lo) / 15.0f);
            uint16_t bi16 = f32_to_bf16(lo);
            float scf = bf16_to_f32(sc16);
            float bif = bf16_to_f32(bi16);
            float inv = scf > 0.0f ? (1.0f / scf) : 0.0f;
            sc[(size_t)v * G + g] = sc16;
            bi[(size_t)v * G + g] = bi16;
            uint8_t *dst = w_q4 + ((size_t)v * (D / 2u)) + g * 32u;
            for (uint32_t i = 0; i < 32; ++i) {
                int q0 = (int)floorf((row[g * 64 + 2 * i] - bif) * inv + 0.5f);
                int q1 = (int)floorf((row[g * 64 + 2 * i + 1] - bif) * inv + 0.5f);
                if (q0 < 0) q0 = 0;
                if (q0 > 15) q0 = 15;
                if (q1 < 0) q1 = 0;
                if (q1 > 15) q1 = 15;
                dst[i] = (uint8_t)((q0 & 15) | ((q1 & 15) << 4));
                row[g * 64 + 2 * i] = (float)q0 * scf + bif;
                row[g * 64 + 2 * i + 1] = (float)q1 * scf + bif;
            }
        }
    }
}

/* Orthonormal block-diagonal Hadamard-like rows V_r [r, D] (exact orthonormal rows: V_r @ V_r^T = I_r). */
static void make_orthonormal_vr(float *vr, uint32_t r, uint32_t D) {
    memset(vr, 0, (size_t)r * D * sizeof(float));
    uint32_t blk = D / r; /* e.g. 2048 / 128 = 16 */
    float inv_s = 1.0f / sqrtf((float)blk);
    for (uint32_t k = 0; k < r; ++k) {
        for (uint32_t j = 0; j < blk; ++j) {
            float sgn = ((xorshift32() & 1u) != 0u) ? 1.0f : -1.0f;
            vr[(size_t)k * D + k * blk + j] = sgn * inv_s;
        }
    }
}

static void find_top2_bf16(const uint16_t *logits, uint32_t V, uint32_t *out_id1, uint16_t *out_v1, float *out_v2, int *out_nf) {
    float bv = -INFINITY, sv = -INFINITY;
    uint32_t bi = 0xffffffffu;
    int nf = 0;
    for (uint32_t v = 0; v < V; ++v) {
        uint32_t b = ((uint32_t)logits[v]) << 16;
        if ((b & 0x7f800000u) == 0x7f800000u) nf = 1;
        float val = bf16_to_f32(logits[v]);
        if (val > bv || (val == bv && v < bi)) {
            sv = bv;
            bv = val;
            bi = v;
        } else if (val > sv) {
            sv = val;
        }
    }
    *out_id1 = bi;
    *out_v1 = logits[bi];
    *out_v2 = sv;
    *out_nf = nf;
}

static int run_case(void *vk, const char *name, uint32_t V, uint32_t D, uint32_t r,
                    uint32_t u_type, uint32_t n_tok, uint32_t top_k, uint32_t dense_thresh,
                    float noise_scale, int force_tie, int compare_all_logits) {
    uint32_t G = D / 64u;
    uint32_t nb = r / 32u;
    size_t u_row_bytes = (u_type == 8u) ? (size_t)nb * 34u : (size_t)nb * 18u;

    float *vr = (float *)malloc((size_t)r * D * sizeof(float));
    float *w_f32 = (float *)malloc((size_t)V * D * sizeof(float));
    uint8_t *w_q4 = (uint8_t *)malloc((size_t)V * (D / 2u));
    uint16_t *sc = (uint16_t *)malloc((size_t)V * G * 2u);
    uint16_t *bi = (uint16_t *)malloc((size_t)V * G * 2u);
    uint8_t *u_packed = (uint8_t *)malloc((size_t)V * u_row_bytes);
    float *rho_par = (float *)malloc((size_t)V * sizeof(float));
    float *rho_perp = (float *)malloc((size_t)V * sizeof(float));
    uint16_t *x_bf16 = (uint16_t *)malloc((size_t)n_tok * D * 2u);

    make_orthonormal_vr(vr, r, D);

    /* Construct hidden states h[0..n_tok) mostly in span(V_r) + small orthogonal component */
    float *h_f32 = (float *)malloc((size_t)n_tok * D * sizeof(float));
    float *z_true = (float *)malloc((size_t)n_tok * r * sizeof(float));
    for (uint32_t t = 0; t < n_tok; ++t) {
        for (uint32_t k = 0; k < r; ++k) z_true[t * r + k] = rand_sym() * 0.5f;
        for (uint32_t d = 0; d < D; ++d) {
            float acc = rand_sym() * (noise_scale * 0.5f);
            for (uint32_t k = 0; k < r; ++k) acc += vr[(size_t)k * D + d] * z_true[t * r + k];
            uint16_t b = f32_to_bf16(acc);
            x_bf16[(size_t)t * D + d] = b;
            h_f32[(size_t)t * D + d] = bf16_to_f32(b);
        }
    }

    /* Construct W = U * V_r + residual, with a few strong winners so realistic pruning (>90%) fires */
    for (uint32_t v = 0; v < V; ++v) {
        float *row = w_f32 + (size_t)v * D;
        memset(row, 0, (size_t)D * sizeof(float));
        float u_row[256];
        for (uint32_t k = 0; k < r; ++k) u_row[k] = rand_sym() * 0.25f;
        /* Boost distinct winner rows for each token */
        if (v < n_tok && noise_scale < 0.2f) {
            for (uint32_t k = 0; k < r; ++k) u_row[k] = z_true[v * r + k] * 2.5f;
        }
        uint32_t blk = D / r;
        for (uint32_t k = 0; k < r; ++k) {
            for (uint32_t j = 0; j < blk; ++j) {
                row[k * blk + j] = u_row[k] * vr[(size_t)k * D + k * blk + j] + rand_sym() * noise_scale;
            }
        }
    }
    if (force_tie && V > 137) {
        /* Copy row 0 into row 137 so row 0 and row 137 tie identically -> row 0 must win! */
        memcpy(w_f32 + (size_t)137 * D, w_f32, (size_t)D * sizeof(float));
    }

    /* Exact Q4 group-64 round-trip (matches vk_engine.zig:loadDenseChunked) */
    quantize_q4_g64_inplace(w_f32, V, D, w_q4, sc, bi);

    /* Project U_exact = W_deq @ V_r^T, pack U_packed, compute exact rho_par & rho_perp */
    uint32_t blk = D / r;
    for (uint32_t v = 0; v < V; ++v) {
        const float *row = w_f32 + (size_t)v * D;
        float u_ex[256], u_hat[256];
        double perp_sq = 0.0;
        for (uint32_t k = 0; k < r; ++k) {
            double dot = 0.0;
            for (uint32_t j = 0; j < blk; ++j) {
                dot += (double)row[k * blk + j] * (double)vr[(size_t)k * D + k * blk + j];
            }
            u_ex[k] = (float)dot;
            for (uint32_t j = 0; j < blk; ++j) {
                double diff = (double)row[k * blk + j] - dot * (double)vr[(size_t)k * D + k * blk + j];
                perp_sq += diff * diff;
            }
        }
        uint8_t *udst = u_packed + (size_t)v * u_row_bytes;
        if (u_type == 8u) {
            for (uint32_t ib = 0; ib < nb; ++ib) {
                float amax = 0.0f;
                for (uint32_t l = 0; l < 32; ++l) {
                    float a = fabsf(u_ex[ib * 32 + l]);
                    if (a > amax) amax = a;
                }
                uint16_t dh = f32_to_fp16(amax / 127.0f);
                float df = fp16_to_f32(dh);
                float inv = df > 0.0f ? (1.0f / df) : 0.0f;
                udst[ib * 34 + 0] = (uint8_t)(dh & 0xffu);
                udst[ib * 34 + 1] = (uint8_t)(dh >> 8);
                for (uint32_t l = 0; l < 32; ++l) {
                    int q = (int)lrintf(u_ex[ib * 32 + l] * inv);
                    if (q < -127) q = -127;
                    if (q > 127) q = 127;
                    udst[ib * 34 + 2 + l] = (uint8_t)(int8_t)q;
                    u_hat[ib * 32 + l] = df * (float)q;
                }
            }
        } else { /* Q4_0 */
            for (uint32_t ib = 0; ib < nb; ++ib) {
                float amax = 0.0f, smax = 0.0f;
                for (uint32_t l = 0; l < 32; ++l) {
                    float a = fabsf(u_ex[ib * 32 + l]);
                    if (a > amax) { amax = a; smax = u_ex[ib * 32 + l]; }
                }
                uint16_t dh = f32_to_fp16(smax / -8.0f);
                float df = fp16_to_f32(dh);
                float inv = df != 0.0f ? (1.0f / df) : 0.0f;
                udst[ib * 18 + 0] = (uint8_t)(dh & 0xffu);
                udst[ib * 18 + 1] = (uint8_t)(dh >> 8);
                for (uint32_t l = 0; l < 16; ++l) {
                    int q0 = (int)floorf(u_ex[ib * 32 + l] * inv + 8.5f);
                    int q1 = (int)floorf(u_ex[ib * 32 + l + 16] * inv + 8.5f);
                    if (q0 < 0) q0 = 0;
                    if (q0 > 15) q0 = 15;
                    if (q1 < 0) q1 = 0;
                    if (q1 > 15) q1 = 15;
                    udst[ib * 18 + 2 + l] = (uint8_t)((q0 & 15) | ((q1 & 15) << 4));
                    u_hat[ib * 32 + l] = df * (float)(q0 - 8);
                    u_hat[ib * 32 + l + 16] = df * (float)(q1 - 8);
                }
            }
        }
        double par_sq = 0.0;
        for (uint32_t k = 0; k < r; ++k) {
            double diff = (double)u_ex[k] - (double)u_hat[k];
            par_sq += diff * diff;
        }
        /* Conservative +2% / +1e-5 margin matching FP16 ceil */
        rho_par[v] = (float)sqrt(par_sq) * 1.005f + 1.0e-5f;
        rho_perp[v] = (float)sqrt(perp_sq) * 1.005f + 1.0e-5f;
    }

    /* Scratch layout */
    uint32_t off_z = 0;
    uint32_t off_norms = align16(off_z + r);
    uint32_t off_scnt = align16(off_norms + 4u);
    uint32_t off_sids = align16(off_scnt + 4u);
    uint32_t off_ssc = align16(off_sids + 256u);
    uint32_t off_ub = align16(off_ssc + 256u);
    uint32_t off_surv = align16(off_ub + V);
    uint32_t slot_words = align16(off_surv + dense_thresh);
    size_t scr_bytes = (size_t)slot_words * n_tok * 4u;

    /* Allocate Vulkan buffers (pad X to >=2 tokens for q4_gemv_m2) */
    uint32_t x_toks = n_tok < 2u ? 2u : n_tok;
    void *mp_x = NULL, *mp_w = NULL, *mp_sc = NULL, *mp_bi = NULL;
    void *mp_vr = NULL, *mp_u = NULL, *mp_rp = NULL, *mp_rq = NULL;
    void *mp_y_svd = NULL, *mp_y_ref = NULL, *mp_scr = NULL;

    int32_t bx = tf_vk_l0_alloc(vk, (size_t)x_toks * D * 2u, &mp_x);
    int32_t bw = tf_vk_l0_alloc(vk, (size_t)V * (D / 2u), &mp_w);
    int32_t bsc = tf_vk_l0_alloc(vk, (size_t)V * G * 2u, &mp_sc);
    int32_t bbi = tf_vk_l0_alloc(vk, (size_t)V * G * 2u, &mp_bi);
    int32_t bvr = tf_vk_l0_alloc(vk, (size_t)r * D * 4u, &mp_vr);
    int32_t bu = tf_vk_l0_alloc(vk, (size_t)V * u_row_bytes, &mp_u);
    int32_t brp = tf_vk_l0_alloc(vk, (size_t)V * 4u, &mp_rp);
    int32_t brq = tf_vk_l0_alloc(vk, (size_t)V * 4u, &mp_rq);
    int32_t by_svd = tf_vk_l0_alloc(vk, (size_t)x_toks * V * 2u, &mp_y_svd);
    int32_t by_ref = tf_vk_l0_alloc(vk, (size_t)x_toks * V * 2u, &mp_y_ref);
    int32_t bscr = tf_vk_l0_alloc(vk, scr_bytes, &mp_scr);
    if (bx < 0 || bw < 0 || bsc < 0 || bbi < 0 || bvr < 0 || bu < 0 || brp < 0 || brq < 0 || by_svd < 0 || by_ref < 0 || bscr < 0) {
        fprintf(stderr, "FAIL %s: buffer alloc failed\n", name);
        return 1;
    }

    memset(mp_x, 0, (size_t)x_toks * D * 2u);
    memcpy(mp_x, x_bf16, (size_t)n_tok * D * 2u);
    memcpy(mp_w, w_q4, (size_t)V * (D / 2u));
    memcpy(mp_sc, sc, (size_t)V * G * 2u);
    memcpy(mp_bi, bi, (size_t)V * G * 2u);
    memcpy(mp_vr, vr, (size_t)r * D * 4u);
    memcpy(mp_u, u_packed, (size_t)V * u_row_bytes);
    memcpy(mp_rp, rho_par, (size_t)V * 4u);
    memcpy(mp_rq, rho_perp, (size_t)V * 4u);
    memset(mp_scr, 0, scr_bytes);

    int32_t svd_bufs[10] = { bx, bw, bsc, bbi, bvr, bu, brp, brq, by_svd, bscr };
    int32_t svd_sets[7];
    for (uint32_t s = 0; s < 7; ++s) {
        svd_sets[s] = tf_vk_l0_make_set(vk, s + 1u, svd_bufs, 10);
        if (svd_sets[s] < 0) { fprintf(stderr, "FAIL %s: make_set s%u\n", name, s); return 1; }
    }
    int32_t ref_bufs[5] = { bx, bw, bsc, bbi, by_ref };
    int32_t s_ref = tf_vk_l0_make_set(vk, 0u, ref_bufs, 5);
    if (s_ref < 0) { fprintf(stderr, "FAIL %s: make_set ref\n", name); return 1; }

    PcSvdLm pc = {
        .D = D, .V = V, .r = r, .u_type = u_type, .n_tok = n_tok,
        .top_k = top_k, .dense_thresh = dense_thresh, .eps_extra = 1.0e-4f,
        .slot_words = slot_words, .off_z = off_z, .off_norms = off_norms,
        .off_scnt = off_scnt, .off_sids = off_sids, .off_ssc = off_ssc,
        .off_ub = off_ub, .off_surv = off_surv,
    };

    if (tf_vk_l0_begin(vk) != 0) return 1;
    if (n_tok <= 2u) {
        PcQ4M2 pc_ref = { .n = V, .k = D, .out_off = 0, .act = 0, .streams = 4, .y_stride = V };
        tf_vk_l0_dispatch(vk, 0u, s_ref, &pc_ref, sizeof(pc_ref), (V + 7u) / 8u, 1, 1);
    }
    tf_vk_l0_dispatch(vk, 1u, svd_sets[0], &pc, sizeof(pc), (r + 3u) / 4u, n_tok, 1);
    tf_vk_l0_dispatch(vk, 2u, svd_sets[1], &pc, sizeof(pc), 1, n_tok, 1);
    tf_vk_l0_dispatch(vk, 3u, svd_sets[2], &pc, sizeof(pc), 256, 1, 1);
    tf_vk_l0_dispatch(vk, 4u, svd_sets[3], &pc, sizeof(pc), 64, n_tok, 1);
    tf_vk_l0_dispatch(vk, 5u, svd_sets[4], &pc, sizeof(pc), 1, n_tok, 1);
    tf_vk_l0_dispatch(vk, 6u, svd_sets[5], &pc, sizeof(pc), 256, n_tok, 1);
    tf_vk_l0_dispatch(vk, 7u, svd_sets[6], &pc, sizeof(pc), 128, n_tok, 1);
    if (tf_vk_l0_submit_wait(vk) != 0) return 1;

    uint16_t *y_svd = (uint16_t *)malloc((size_t)n_tok * V * 2u);
    uint16_t *y_ref = (uint16_t *)malloc((size_t)n_tok * V * 2u);
    uint32_t *scr_host = (uint32_t *)malloc(scr_bytes);
    memcpy(y_svd, mp_y_svd, (size_t)n_tok * V * 2u);
    memcpy(scr_host, mp_scr, scr_bytes);

    if (n_tok <= 2u) {
        memcpy(y_ref, mp_y_ref, (size_t)n_tok * V * 2u);
    } else {
        /* Exact CPU reference for M=4 */
        for (uint32_t t = 0; t < n_tok; ++t) {
            const float *ht = h_f32 + (size_t)t * D;
            for (uint32_t v = 0; v < V; ++v) {
                const float *row = w_f32 + (size_t)v * D;
                double acc = 0.0;
                for (uint32_t d = 0; d < D; ++d) acc += (double)row[d] * (double)ht[d];
                y_ref[(size_t)t * V + v] = f32_to_bf16((float)acc);
            }
        }
    }

    int fail = 0;
    for (uint32_t t = 0; t < n_tok; ++t) {
        uint32_t id_s, id_r;
        uint16_t v1_s, v1_r;
        float v2_s, v2_r;
        int nf_s, nf_r;
        find_top2_bf16(y_svd + (size_t)t * V, V, &id_s, &v1_s, &v2_s, &nf_s);
        find_top2_bf16(y_ref + (size_t)t * V, V, &id_r, &v1_r, &v2_r, &nf_r);
        uint32_t scnt = scr_host[(size_t)t * slot_words + off_scnt];
        double pruned_pct = 100.0 * (1.0 - (double)(scnt > dense_thresh ? V : scnt) / (double)V);

        int tok_bad = (nf_s != 0) || (id_s != id_r) || (v1_s != v1_r);
        if (top_k >= 2u && f32_to_bf16(v2_s) != f32_to_bf16(v2_r)) tok_bad = 1;

        size_t full_diffs = 0;
        if (compare_all_logits) {
            for (uint32_t v = 0; v < V; ++v) {
                if (y_svd[(size_t)t * V + v] != y_ref[(size_t)t * V + v]) full_diffs++;
            }
            if (full_diffs > 0) tok_bad = 1;
        }
        printf("%-26s tok=%u scnt=%5u/%u (pruned=%5.1f%%) id=%u(ref %u) v1=0x%04x(ref 0x%04x) nf=%d",
               name, t, scnt, V, pruned_pct, id_s, id_r, v1_s, v1_r, nf_s);
        if (top_k >= 2u) printf(" v2=%.4f(ref %.4f)", v2_s, v2_r);
        if (compare_all_logits) printf(" full_diffs=%zu", full_diffs);
        printf(" -> %s\n", tok_bad ? "FAIL" : "PASS");
        if (tok_bad) fail = 1;
    }

    free(vr); free(w_f32); free(w_q4); free(sc); free(bi);
    free(u_packed); free(rho_par); free(rho_perp); free(x_bf16);
    free(h_f32); free(z_true); free(y_svd); free(y_ref); free(scr_host);
    return fail;
}

int main(void) {
    const char *spv_dir = "engine/vulkan_m1/shaders/spv";
    const char *names[8] = {
        "q4_gemv_m2",
        "svd_lmhead_s0", "svd_lmhead_s1", "svd_lmhead_s2",
        "svd_lmhead_s3", "svd_lmhead_s4", "svd_lmhead_s5", "svd_lmhead_s6"
    };
    uint32_t *words[8];
    size_t lens[8];
    TfVkSpv pipes[8];
    for (int i = 0; i < 8; ++i) {
        char path[256];
        snprintf(path, sizeof(path), "%s/%s.spv", spv_dir, names[i]);
        words[i] = load_spv(path, &lens[i]);
        pipes[i] = (TfVkSpv){
            .words = words[i],
            .byte_len = lens[i],
            .binding_count = (i == 0) ? 5u : 10u,
            .pc_bytes = (i == 0) ? sizeof(PcQ4M2) : sizeof(PcSvdLm),
        };
    }

    void *vk = tf_vk_l0_open(pipes, 8);
    if (!vk) { fprintf(stderr, "ERROR: tf_vk_l0_open failed\n"); return 1; }

    int fail = 0;
    fail |= run_case(vk, "M1_Q8_0_top2_prune",     4096, 2048, 128, 8u, 1u, 2u, 1024u, 0.02f, 0, 0);
    fail |= run_case(vk, "M2_Q8_0_tie_prune",      4096, 2048, 128, 8u, 2u, 1u, 1024u, 0.02f, 1, 0);
    fail |= run_case(vk, "M2_Q4_0_prune",          4096, 2048, 128, 2u, 2u, 1u, 1024u, 0.02f, 0, 0);
    fail |= run_case(vk, "M2_Q8_0_dense_fallback", 4096, 2048, 128, 8u, 2u, 1u,  512u, 0.35f, 0, 1);
    fail |= run_case(vk, "M4_Q8_0_spec_prune",     2048, 2048, 128, 8u, 4u, 1u,  512u, 0.02f, 0, 0);

    tf_vk_l0_close(vk);
    for (int i = 0; i < 8; ++i) free(words[i]);
    printf("SVD_LMHEAD_TEST: %s\n", fail ? "FAILED" : "ALL PASSED");
    return fail;
}
