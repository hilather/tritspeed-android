/* Host Vulkan + CPU reference test for QSA chunk attention kernels:
 *   1. Bit-exact GPU check: 1D qsa_attn_chunk_mb.spv vs qsa_attn_mb.spv (0 bit diffs across all shapes/positions).
 *   2. Exact FP16 packing check (when GPU supports shaderFloat16) for qsa_pack_q_f16.spv & qsa_pack_kv_f16.spv.
 *   3. Exact-algorithm accuracy check of CoopMat f16 (64x32x16, B_N=128, P_norm=exp(S-m_blk)/l_blk, FP32 O_acc)
 *      both via live GPU dispatch (when GPU exposes coop_f16 64x32x16) and bit-faithful f16 CPU model, including
 *      Sinkguard outlier / attention-sink stress cases and unaligned causal boundaries.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "../engine/vulkan_m1/vk_layer0.h"

static uint32_t *load_spv(const char *dir, const char *name, size_t *out_len) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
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

static uint32_t rng_st = 0x20261222u;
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

/* IEEE-754 binary16 round-to-nearest-even conversion (exact match for GLSL float16_t). */
static uint16_t f32_to_f16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half = 1u << (shift - 1u);
        uint32_t res = (mant + half - 1u + ((mant >> shift) & 1u)) >> shift;
        return (uint16_t)(sign | res);
    }
    if (exp >= 31) {
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)(sign | 0x7E00u);
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t round_add = 0xFFFu + ((mant >> 13) & 1u);
    uint32_t m_rnd = mant + round_add;
    if (m_rnd & 0x800000u) { m_rnd = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7C00u); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (m_rnd >> 13));
}
static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) { u = sign; }
        else {
            float v = ldexpf((float)mant, -24);
            if (sign) v = -v;
            return v;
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
static float q_f16(float x) { return f16_to_f32(f32_to_f16(x)); }

static float tf_sigmoid_f(float x) {
    float e = expf(-fabsf(x));
    return (x < 0.0f ? e : 1.0f) / (1.0f + e);
}

typedef struct { uint32_t nq, nkv, hd, pos0, n_tok, qsa_pw; float scale; uint32_t tok_off; } PcQsaAttnMb;
typedef struct { uint32_t nq, kvh, g_size, g_shift, g_mask, n_tok, tok_off; float scale; } PcQsaPackQF16;
typedef struct { uint32_t nkv, kvh, ntok_all; float k_scale; } PcQsaPackKvF16;
typedef struct { uint32_t nq, kvh, g_size, g_shift, g_mask, pos0, n_tok, qsa_pw, tok_off; } PcQsaAttnCoopF16;

/* Exact FP64 CPU reference for causal GQA attention + sigmoid gate. */
static void cpu_qsa_ref(
    const uint16_t *Q, const uint16_t *P, const uint16_t *KC, const uint16_t *VC,
    float *out_f32, uint32_t nq, uint32_t nkv, uint32_t hd,
    uint32_t pos0, uint32_t n_tok, uint32_t qsa_pw, uint32_t tok_off
) {
    const double scale = 1.0 / sqrt((double)hd);
    const uint32_t g = nq / nkv;
    for (uint32_t t = 0; t < n_tok; ++t) {
        uint32_t gt = tok_off + t;
        uint32_t clim = pos0 + t;
        for (uint32_t h = 0; h < nq; ++h) {
            uint32_t kvh = h / g;
            const uint16_t *qh = Q + ((size_t)gt * nq + h) * hd;
            double m = -1e300;
            double *scores = (double *)malloc((size_t)(clim + 1u) * sizeof(double));
            for (uint32_t p = 0; p <= clim; ++p) {
                const uint16_t *kp = KC + ((size_t)p * nkv + kvh) * hd;
                double s = 0.0;
                for (uint32_t d = 0; d < hd; ++d) s += (double)bf16_to_f32(qh[d]) * (double)bf16_to_f32(kp[d]);
                s *= scale;
                scores[p] = s;
                if (s > m) m = s;
            }
            double l = 0.0;
            for (uint32_t p = 0; p <= clim; ++p) { scores[p] = exp(scores[p] - m); l += scores[p]; }
            const uint16_t *gate = P + (size_t)gt * qsa_pw + (size_t)h * 2u * hd + hd;
            float *dst = out_f32 + ((size_t)gt * nq + h) * hd;
            for (uint32_t d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (uint32_t p = 0; p <= clim; ++p) {
                    const uint16_t *vp = VC + ((size_t)p * nkv + kvh) * hd;
                    acc += scores[p] * (double)bf16_to_f32(vp[d]);
                }
                float y = cut_bf16((float)(acc / l)) * cut_bf16(tf_sigmoid_f(bf16_to_f32(gate[d])));
                dst[d] = bf16_to_f32(f32_to_bf16(y));
            }
            free(scores);
        }
    }
}

/* Exact bit-faithful CPU model of qsa_attn_coop_f16.comp (f16 QK^T split in two D-halves,
 * B_N=128 block-wise P_norm = exp(S - m_blk) / l_blk in f16, f16 P_norm @ V_P, FP32 O_acc). */
static void cpu_qsa_coop_f16_model(
    const uint16_t *QP_f16, const uint16_t *P_bf16, const uint16_t *KT_f16, const uint16_t *VP_f16,
    uint16_t *out_bf16, uint32_t nq, uint32_t kvh, uint32_t g_size,
    uint32_t pos0, uint32_t n_tok, uint32_t qsa_pw, uint32_t tok_off
) {
    uint32_t n_q_rows = n_tok * g_size;
    for (uint32_t r = 0; r < n_q_rows; ++r) {
        uint32_t loc_tok = r / g_size;
        uint32_t g_idx = r % g_size;
        uint32_t head = kvh * g_size + g_idx;
        uint32_t clim = pos0 + loc_tok;
        uint32_t n_outer = (clim + 1u + 127u) / 128u;

        float m_run = -3.402823466e38f;
        float l_run = 0.0f;
        float o_acc[256];
        memset(o_acc, 0, sizeof(o_acc));

        for (uint32_t ob = 0; ob < n_outer; ++ob) {
            uint32_t blk0 = ob * 4u;
            uint32_t kv_base = ob * 128u;
            float s_blk[128];
            float m_blk = -1e30f;
            for (uint32_t sb = 0; sb < 4u; ++sb) {
                uint32_t blk32 = blk0 + sb;
                for (uint32_t j = 0; j < 32u; ++j) {
                    uint32_t pos = kv_base + sb * 32u + j;
                    if (pos > clim) {
                        s_blk[sb * 32u + j] = -1e30f;
                        continue;
                    }
                    /* Two D-halves accumulated in FP16, then added and rounded to FP16 in shP. */
                    float acc_lo = 0.0f, acc_hi = 0.0f;
                    for (uint32_t d = 0; d < 128u; ++d) {
                        float qv = f16_to_f32(QP_f16[r * 256u + d]);
                        float kv = f16_to_f32(KT_f16[(blk32 * 256u + d) * 32u + j]);
                        acc_lo = q_f16(acc_lo + q_f16(qv * kv));
                    }
                    for (uint32_t d = 128u; d < 256u; ++d) {
                        float qv = f16_to_f32(QP_f16[r * 256u + d]);
                        float kv = f16_to_f32(KT_f16[(blk32 * 256u + d) * 32u + j]);
                        acc_hi = q_f16(acc_hi + q_f16(qv * kv));
                    }
                    float sv = q_f16(acc_lo + acc_hi);
                    s_blk[sb * 32u + j] = sv;
                    if (sv > m_blk) m_blk = sv;
                }
            }
            float p_blk[128];
            float l_blk = 0.0f;
            for (uint32_t j = 0; j < 128u; ++j) {
                p_blk[j] = (m_blk > -1e20f) ? expf(s_blk[j] - m_blk) : 0.0f;
                l_blk += p_blk[j];
            }
            float inv_l = (l_blk > 0.0f && m_blk > -1e20f) ? (1.0f / l_blk) : 0.0f;
            uint16_t p_f16[128];
            for (uint32_t j = 0; j < 128u; ++j) p_f16[j] = f32_to_f16(p_blk[j] * inv_l);

            float al = 1.0f, wb = 0.0f;
            if (m_blk > -1e20f && l_blk > 0.0f) {
                float m_new = (m_run > m_blk) ? m_run : m_blk;
                al = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
                wb = expf(m_blk - m_new) * l_blk;
                m_run = m_new;
                l_run = fmaf(l_run, al, wb);
            }

            for (uint32_t dt = 0; dt < 8u; ++dt) {
                for (uint32_t dl = 0; dl < 32u; ++dl) {
                    float o_f16 = 0.0f;
                    for (uint32_t sb = 0; sb < 4u; ++sb) {
                        uint32_t blk32 = blk0 + sb;
                        for (uint32_t j = 0; j < 32u; ++j) {
                            float pv = f16_to_f32(p_f16[sb * 32u + j]);
                            float vv = f16_to_f32(VP_f16[((blk32 * 8u + dt) * 32u + j) * 32u + dl]);
                            o_f16 = q_f16(o_f16 + q_f16(pv * vv));
                        }
                    }
                    o_acc[dt * 32u + dl] = fmaf(o_acc[dt * 32u + dl], al, wb * o_f16);
                }
            }
        }

        uint32_t g_tok = tok_off + loc_tok;
        float inv_l_fin = 1.0f / l_run;
        uint16_t *dst = out_bf16 + ((size_t)g_tok * nq + head) * 256u;
        const uint16_t *gate = P_bf16 + (size_t)g_tok * qsa_pw + (size_t)head * 512u + 256u;
        for (uint32_t d = 0; d < 256u; ++d) {
            dst[d] = f32_to_bf16(cut_bf16(o_acc[d] * inv_l_fin) * cut_bf16(tf_sigmoid_f(bf16_to_f32(gate[d]))));
        }
    }
}

static void check_accuracy(const char *label, const uint16_t *got_bf16, const float *ref_f32,
                           uint32_t nq, uint32_t hd, uint32_t n_tok, uint32_t tok_off,
                           double max_rms, double max_rel_lim) {
    double sum_sq_err = 0.0, sum_sq_ref = 0.0, max_err = 0.0, max_ref = 0.0;
    size_t n = (size_t)n_tok * nq * hd;
    size_t off = (size_t)tok_off * nq * hd;
    for (size_t i = 0; i < n; ++i) {
        float g = bf16_to_f32(got_bf16[off + i]);
        float r = ref_f32[off + i];
        if (!isfinite(g)) {
            fprintf(stderr, "FAIL [%s]: non-finite output at idx %zu (got=%f ref=%f)\n", label, i, g, r);
            exit(1);
        }
        double e = fabs((double)g - (double)r);
        sum_sq_err += e * e;
        sum_sq_ref += (double)r * (double)r;
        if (e > max_err) max_err = e;
        if (fabs((double)r) > max_ref) max_ref = fabs((double)r);
    }
    double rms_rel = sqrt(sum_sq_err / (sum_sq_ref + 1e-30));
    double max_rel = max_err / (max_ref + 1e-30);
    printf("  [PASS-CHECK %s] rms_rel=%.6f max_rel=%.6f\n", label, rms_rel, max_rel);
    if (!(rms_rel <= max_rms && max_rel <= max_rel_lim)) {
        fprintf(stderr, "FAIL [%s]: rms_rel=%.6f (lim %.6f) max_rel=%.6f (lim %.6f)\n",
                label, rms_rel, max_rms, max_rel, max_rel_lim);
        exit(1);
    }
}

int main(int argc, char **argv) {
    const char *spv_dir = argc > 1 ? argv[1] : "engine/vulkan_m1/shaders/spv";

    /* Build a full VK_PIPE_COUNT table so vk_layer0 pipe IDs match production exactly. */
    TfVkSpv pipes[VK_PIPE_COUNT];
    memset(pipes, 0, sizeof(pipes));
    size_t dummy_len = 0;
    uint32_t *dummy_spv = load_spv(spv_dir, "copy_u32.spv", &dummy_len);
    for (uint32_t i = 0; i < VK_PIPE_COUNT; ++i) {
        pipes[i] = (TfVkSpv){ dummy_spv, dummy_len, 2, 16 };
    }
    size_t l_mb, l_ck, l_pq, l_pkv, l_cf16;
    uint32_t *s_mb   = load_spv(spv_dir, "qsa_attn_mb.spv", &l_mb);
    uint32_t *s_ck   = load_spv(spv_dir, "qsa_attn_chunk_mb.spv", &l_ck);
    uint32_t *s_pq   = load_spv(spv_dir, "qsa_pack_q_f16.spv", &l_pq);
    uint32_t *s_pkv  = load_spv(spv_dir, "qsa_pack_kv_f16.spv", &l_pkv);
    uint32_t *s_cf16 = load_spv(spv_dir, "qsa_attn_coop_f16.spv", &l_cf16);

    pipes[VK_PIPE_QSA_ATTN_MB]       = (TfVkSpv){ s_mb,   l_mb,   5, sizeof(PcQsaAttnMb) };
    pipes[VK_PIPE_QSA_ATTN_CHUNK_MB] = (TfVkSpv){ s_ck,   l_ck,   5, sizeof(PcQsaAttnMb) };
    pipes[VK_PIPE_QSA_PACK_Q_F16]    = (TfVkSpv){ s_pq,   l_pq,   2, sizeof(PcQsaPackQF16) };
    pipes[VK_PIPE_QSA_PACK_KV_F16]   = (TfVkSpv){ s_pkv,  l_pkv,  4, sizeof(PcQsaPackKvF16) };
    pipes[VK_PIPE_QSA_ATTN_COOP_F16] = (TfVkSpv){ s_cf16, l_cf16, 5, sizeof(PcQsaAttnCoopF16) };

    void *vk = NULL;
    if (getenv("TF_VK_DEV_IDX")) {
        vk = tf_vk_l0_open(pipes, VK_PIPE_COUNT);
    } else {
        /* Prefer a GPU with coop_f16 (Adreno 840) or fixed warp>=32 (NVIDIA); fall back to dev 0. */
        int best_dev = -1;
        for (int dev = 0; dev < 8; ++dev) {
            char dbuf[16];
            snprintf(dbuf, sizeof(dbuf), "%d", dev);
            setenv("TF_VK_DEV_IDX", dbuf, 1);
            void *cand = tf_vk_l0_open(pipes, VK_PIPE_COUNT);
            if (!cand) break;
            if (tf_vk_l0_has_coop_f16_attn(cand)) { vk = cand; break; }
            if (best_dev < 0) best_dev = dev;
            if (tf_vk_l0_has_idot4x8(cand)) { vk = cand; break; }
            tf_vk_l0_close(cand);
        }
        if (!vk && best_dev >= 0) {
            char dbuf[16];
            snprintf(dbuf, sizeof(dbuf), "%d", best_dev);
            setenv("TF_VK_DEV_IDX", dbuf, 1);
            vk = tf_vk_l0_open(pipes, VK_PIPE_COUNT);
        }
    }
    if (!vk) { fprintf(stderr, "tf_vk_l0_open failed\n"); return 1; }

    const uint32_t NQ = 16, NKV = 2, HD = 256, G = NQ / NKV;
    const uint32_t QSA_PW = NQ * 2u * HD + 2u * NKV * HD;
    const uint32_t MAX_CTX = 512, MAX_TOK = 96;
    const uint32_t MAX_Q_ROWS_PAD = ((MAX_TOK * G + 63u) / 64u) * 64u;
    const uint32_t MAX_KV_PAD = ((MAX_CTX + 127u) / 128u) * 128u;
    const float SCALE = 1.0f / sqrtf((float)HD);
    const float HALF_SC = sqrtf(SCALE);

    void *m_q, *m_p, *m_kc, *m_vc, *m_out_mb, *m_out_ck, *m_out_coop;
    void *m_qp, *m_kt, *m_vp;
    int b_q        = tf_vk_l0_alloc(vk, (size_t)MAX_TOK * NQ * HD * 2, &m_q);
    int b_p        = tf_vk_l0_alloc(vk, (size_t)MAX_TOK * QSA_PW * 2, &m_p);
    int b_kc       = tf_vk_l0_alloc(vk, (size_t)MAX_CTX * NKV * HD * 2, &m_kc);
    int b_vc       = tf_vk_l0_alloc(vk, (size_t)MAX_CTX * NKV * HD * 2, &m_vc);
    int b_out_mb   = tf_vk_l0_alloc(vk, (size_t)MAX_TOK * NQ * HD * 2, &m_out_mb);
    int b_out_ck   = tf_vk_l0_alloc(vk, (size_t)MAX_TOK * NQ * HD * 2, &m_out_ck);
    int b_out_coop = tf_vk_l0_alloc(vk, (size_t)MAX_TOK * NQ * HD * 2, &m_out_coop);
    int b_qp       = tf_vk_l0_alloc(vk, (size_t)MAX_Q_ROWS_PAD * HD * 2, &m_qp);
    int b_kt       = tf_vk_l0_alloc(vk, (size_t)MAX_KV_PAD * HD * 2, &m_kt);
    int b_vp       = tf_vk_l0_alloc(vk, (size_t)MAX_KV_PAD * HD * 2, &m_vp);

    int32_t s_attn_mb = tf_vk_l0_make_set(vk, VK_PIPE_QSA_ATTN_MB, (int32_t[]){ b_q, b_p, b_kc, b_vc, b_out_mb }, 5);
    int32_t s_attn_ck = tf_vk_l0_make_set(vk, VK_PIPE_QSA_ATTN_CHUNK_MB, (int32_t[]){ b_q, b_p, b_kc, b_vc, b_out_ck }, 5);

    int has_pack_f16 = (tf_vk_l0_compile_pipe(vk, VK_PIPE_QSA_PACK_Q_F16) == 0 &&
                        tf_vk_l0_compile_pipe(vk, VK_PIPE_QSA_PACK_KV_F16) == 0);
    int has_coop_f16 = has_pack_f16 && tf_vk_l0_has_coop_f16_attn(vk) &&
                       (tf_vk_l0_compile_pipe(vk, VK_PIPE_QSA_ATTN_COOP_F16) == 0);
    int32_t s_pack_q = -1, s_pack_kv = -1, s_attn_coop = -1;
    if (has_pack_f16) {
        s_pack_q  = tf_vk_l0_make_set(vk, VK_PIPE_QSA_PACK_Q_F16,  (int32_t[]){ b_q, b_qp }, 2);
        s_pack_kv = tf_vk_l0_make_set(vk, VK_PIPE_QSA_PACK_KV_F16, (int32_t[]){ b_kc, b_vc, b_kt, b_vp }, 4);
    }
    if (has_coop_f16) {
        s_attn_coop = tf_vk_l0_make_set(vk, VK_PIPE_QSA_ATTN_COOP_F16, (int32_t[]){ b_qp, b_p, b_kt, b_vp, b_out_coop }, 5);
    }
    printf("qsa_attn_coop_test: pack_f16_gpu=%d coop_f16_gpu=%d\n", has_pack_f16, has_coop_f16);

    typedef struct { uint32_t pos0, n_tok, tok_off; int sink_outliers; const char *name; } Case;
    Case cases[] = {
        {   0, 16,  0, 0, "pos0=0_n16_normal" },
        {  13, 22,  6, 0, "pos0=13_n22_unaligned" },
        { 135, 34,  4, 0, "pos0=135_n34_multiblk" },
        { 160, 40,  8, 1, "pos0=160_n40_sinkguard_outliers" },
    };

    uint16_t *Q = (uint16_t *)m_q;
    uint16_t *P = (uint16_t *)m_p;
    uint16_t *KC = (uint16_t *)m_kc;
    uint16_t *VC = (uint16_t *)m_vc;
    float *ref_f32 = (float *)malloc((size_t)MAX_TOK * NQ * HD * sizeof(float));
    uint16_t *cpu_coop_out = (uint16_t *)malloc((size_t)MAX_TOK * NQ * HD * sizeof(uint16_t));
    uint16_t *cpu_qp = (uint16_t *)malloc((size_t)MAX_Q_ROWS_PAD * HD * sizeof(uint16_t));
    uint16_t *cpu_kt = (uint16_t *)malloc((size_t)MAX_KV_PAD * HD * sizeof(uint16_t));
    uint16_t *cpu_vp = (uint16_t *)malloc((size_t)MAX_KV_PAD * HD * sizeof(uint16_t));

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        Case cs = cases[ci];
        uint32_t ntok_all = cs.pos0 + cs.n_tok;
        for (size_t i = 0; i < (size_t)MAX_TOK * NQ * HD; ++i) Q[i] = f32_to_bf16(randf(-2.0f, 2.0f));
        for (size_t i = 0; i < (size_t)MAX_TOK * QSA_PW; ++i)  P[i] = f32_to_bf16(randf(-3.0f, 3.0f));
        for (size_t i = 0; i < (size_t)ntok_all * NKV * HD; ++i) {
            KC[i] = f32_to_bf16(randf(-2.0f, 2.0f));
            VC[i] = f32_to_bf16(randf(-2.0f, 2.0f));
        }
        if (cs.sink_outliers) {
            /* Inject Sinkguard-style attention sinks at pos 0..1 and outlier channels in Q/K/V. */
            for (uint32_t p = 0; p < 2u; ++p) {
                for (uint32_t kvh = 0; kvh < NKV; ++kvh) {
                    for (uint32_t d = 0; d < HD; ++d) {
                        float kv = (d % 17u == 0u) ? 18.0f : randf(-4.0f, 4.0f);
                        float vv = (d % 23u == 0u) ? 45.0f : randf(-6.0f, 6.0f);
                        KC[(p * NKV + kvh) * HD + d] = f32_to_bf16(kv);
                        VC[(p * NKV + kvh) * HD + d] = f32_to_bf16(vv);
                    }
                }
            }
            for (uint32_t t = 0; t < cs.n_tok; ++t) {
                for (uint32_t h = 0; h < NQ; ++h) {
                    Q[((cs.tok_off + t) * NQ + h) * HD + 0u] = f32_to_bf16(12.0f);
                    Q[((cs.tok_off + t) * NQ + h) * HD + 17u] = f32_to_bf16(10.0f);
                }
            }
        }
        memset(m_out_mb, 0, (size_t)MAX_TOK * NQ * HD * 2);
        memset(m_out_ck, 0, (size_t)MAX_TOK * NQ * HD * 2);
        memset(m_out_coop, 0, (size_t)MAX_TOK * NQ * HD * 2);

        /* 1. Run GPU qsa_attn_mb vs 1D qsa_attn_chunk_mb -> assert 0 bit diffs! */
        PcQsaAttnMb pc_mb = { NQ, NKV, HD, cs.pos0, cs.n_tok, QSA_PW, SCALE, cs.tok_off };
        if (tf_vk_l0_begin(vk) != 0) return 1;
        tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_MB, s_attn_mb, &pc_mb, sizeof(pc_mb), NQ, (cs.n_tok + 3u) / 4u, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_CHUNK_MB, s_attn_ck, &pc_mb, sizeof(pc_mb), NQ / 4u, (cs.n_tok + 3u) / 4u, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) return 1;

        size_t out_off = (size_t)cs.tok_off * NQ * HD;
        size_t out_cnt = (size_t)cs.n_tok * NQ * HD;
        const uint16_t *om = (const uint16_t *)m_out_mb;
        const uint16_t *oc = (const uint16_t *)m_out_ck;
        size_t diffs = 0;
        for (size_t i = 0; i < out_cnt; ++i) {
            if (om[out_off + i] != oc[out_off + i]) {
                if (diffs < 5) {
                    fprintf(stderr, "BIT DIFF [%s] idx=%zu mb=0x%04x chunk=0x%04x\n",
                            cs.name, i, om[out_off + i], oc[out_off + i]);
                }
                diffs++;
            }
        }
        if (diffs > 0) {
            fprintf(stderr, "FAIL [%s]: 1D qsa_attn_chunk_mb had %zu bit diffs vs qsa_attn_mb!\n", cs.name, diffs);
            return 1;
        }
        printf("CASE %s: qsa_attn_chunk_mb (1D) vs qsa_attn_mb = 0/%zu bit diffs (EXACT)\n", cs.name, out_cnt);

        /* Compute FP64 reference and check 1D chunk kernel against it. */
        cpu_qsa_ref(Q, P, KC, VC, ref_f32, NQ, NKV, HD, cs.pos0, cs.n_tok, QSA_PW, cs.tok_off);
        check_accuracy("qsa_attn_chunk_mb_vs_fp64", oc, ref_f32, NQ, HD, cs.n_tok, cs.tok_off, 0.002, 0.01);

        /* 2. Verify Q/KV FP16 packing (on GPU if available, plus CPU reference) and CoopMat f16 model/GPU! */
        uint32_t n_q_rows_pad = ((cs.n_tok * G + 63u) / 64u) * 64u;
        uint32_t n_m_tiles = n_q_rows_pad / 64u;
        uint32_t n_kv_pad = ((ntok_all + 127u) / 128u) * 128u;
        uint32_t n_blk32 = n_kv_pad / 32u;

        memset(cpu_coop_out, 0, (size_t)MAX_TOK * NQ * HD * sizeof(uint16_t));
        for (uint32_t kvh = 0; kvh < NKV; ++kvh) {
            /* CPU reference packing */
            for (uint32_t r = 0; r < n_q_rows_pad; ++r) {
                uint32_t lt = r / G;
                uint32_t h = kvh * G + (r % G);
                for (uint32_t d = 0; d < HD; ++d) {
                    cpu_qp[r * HD + d] = (lt < cs.n_tok)
                        ? f32_to_f16(bf16_to_f32(Q[((cs.tok_off + lt) * NQ + h) * HD + d]) * HALF_SC)
                        : 0u;
                }
            }
            for (uint32_t b = 0; b < n_blk32; ++b) {
                for (uint32_t j = 0; j < 32u; ++j) {
                    uint32_t pos = b * 32u + j;
                    for (uint32_t d = 0; d < HD; ++d) {
                        uint16_t kv = (pos < ntok_all) ? f32_to_f16(bf16_to_f32(KC[(pos * NKV + kvh) * HD + d]) * HALF_SC) : 0u;
                        uint16_t vv = (pos < ntok_all) ? f32_to_f16(bf16_to_f32(VC[(pos * NKV + kvh) * HD + d])) : 0u;
                        cpu_kt[(b * 256u + d) * 32u + j] = kv;
                        cpu_vp[((b * 8u + (d / 32u)) * 32u + j) * 32u + (d & 31u)] = vv;
                    }
                }
            }
            if (has_pack_f16) {
                PcQsaPackQF16 pc_pq = { NQ, kvh, G, 3u, G - 1u, cs.n_tok, cs.tok_off, HALF_SC };
                PcQsaPackKvF16 pc_pkv = { NKV, kvh, ntok_all, HALF_SC };
                if (tf_vk_l0_begin(vk) != 0) return 1;
                tf_vk_l0_dispatch_nb(vk, VK_PIPE_QSA_PACK_Q_F16, s_pack_q, &pc_pq, sizeof(pc_pq), n_q_rows_pad, 1, 1);
                tf_vk_l0_dispatch_nb(vk, VK_PIPE_QSA_PACK_KV_F16, s_pack_kv, &pc_pkv, sizeof(pc_pkv), n_blk32, 8, 1);
                tf_vk_l0_barrier(vk);
                if (has_coop_f16) {
                    PcQsaAttnCoopF16 pc_ac = { NQ, kvh, G, 3u, G - 1u, cs.pos0, cs.n_tok, QSA_PW, cs.tok_off };
                    tf_vk_l0_dispatch(vk, VK_PIPE_QSA_ATTN_COOP_F16, s_attn_coop, &pc_ac, sizeof(pc_ac), n_m_tiles, 1, 1);
                }
                if (tf_vk_l0_submit_wait(vk) != 0) return 1;

                const uint16_t *g_qp = (const uint16_t *)m_qp;
                const uint16_t *g_kt = (const uint16_t *)m_kt;
                const uint16_t *g_vp = (const uint16_t *)m_vp;
                for (size_t i = 0; i < (size_t)n_q_rows_pad * HD; ++i) {
                    if (g_qp[i] != cpu_qp[i]) {
                        fprintf(stderr, "FAIL [%s kvh=%u]: pack_q mismatch at %zu gpu=0x%04x cpu=0x%04x\n",
                                cs.name, kvh, i, g_qp[i], cpu_qp[i]);
                        return 1;
                    }
                }
                for (size_t i = 0; i < (size_t)n_kv_pad * HD; ++i) {
                    if (g_kt[i] != cpu_kt[i]) {
                        fprintf(stderr, "FAIL [%s kvh=%u]: pack_kt mismatch at %zu gpu=0x%04x cpu=0x%04x\n",
                                cs.name, kvh, i, g_kt[i], cpu_kt[i]);
                        return 1;
                    }
                    if (g_vp[i] != cpu_vp[i]) {
                        fprintf(stderr, "FAIL [%s kvh=%u]: pack_vp mismatch at %zu gpu=0x%04x cpu=0x%04x\n",
                                cs.name, kvh, i, g_vp[i], cpu_vp[i]);
                        return 1;
                    }
                }
            }
            cpu_qsa_coop_f16_model(cpu_qp, P, cpu_kt, cpu_vp, cpu_coop_out, NQ, kvh, G,
                                   cs.pos0, cs.n_tok, QSA_PW, cs.tok_off);
        }
        if (has_pack_f16) {
            printf("  [PASS-CHECK pack_q_f16 + pack_kv_f16 GPU] 0 bit diffs vs CPU\n");
        }
        check_accuracy("coop_f16_model_vs_fp64", cpu_coop_out, ref_f32, NQ, HD, cs.n_tok, cs.tok_off, 0.008, 0.025);
        if (has_coop_f16) {
            check_accuracy("coop_f16_GPU_vs_fp64", (const uint16_t *)m_out_coop, ref_f32, NQ, HD, cs.n_tok, cs.tok_off, 0.008, 0.025);
        }
    }

    free(ref_f32); free(cpu_coop_out); free(cpu_qp); free(cpu_kt); free(cpu_vp);
    tf_vk_l0_close(vk);
    free(dummy_spv); free(s_mb); free(s_ck); free(s_pq); free(s_pkv); free(s_cf16);
    printf("qsa_attn_coop_test: ALL PASSED\n");
    return 0;
}
