/* Host Vulkan bit-exact test for batched mtpAbsorbChunk vs per-token recordMtpAbsorb.
 * Verifies that running the 64-token striped KV-only batched MTP absorb pipeline produces
 * 100% bit-identical KC and VC cache entries to running the single-token MTP absorb path
 * token by token across arbitrary token counts and non-zero starting mtp_pos.
 *
 * Build & run (requires Vulkan headers + libvulkan + compiled engine/vulkan_m1/shaders/spv/*.spv):
 *   gcc -O2 -I/path/to/Vulkan-Headers/include -Iengine/vulkan_m1 \
 *       tests/mtp_absorb_batch_test.c engine/vulkan_m1/vk_layer0.c -lvulkan -lm -o /tmp/mtp_abs_test
 *   /tmp/mtp_abs_test engine/vulkan_m1/shaders/spv
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "vk_layer0.h"

static uint32_t *load_spv(const char *dir, const char *name, size_t *out_len) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *buf = (uint32_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "short read %s\n", path); exit(1); }
    fclose(f); *out_len = (size_t)sz; return buf;
}

static uint32_t rng = 0x20261220u;
static uint32_t xorshift32(void) { uint32_t x = rng; x ^= x << 13; x ^= x >> 17; x ^= x << 5; rng = x; return x; }
static uint16_t f32_to_bf16(float x) { uint32_t u; memcpy(&u, &x, 4); u += 0x7FFFu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }
static float randf(float lo, float hi) { return lo + (hi - lo) * ((float)(xorshift32() & 0xFFFFFFu) / (float)0x1000000u); }

typedef struct { uint32_t hidden, wide; float eps; uint32_t tok_off; } PcMtpPreNorm;
typedef struct { uint32_t hidden; } PcMtpAddFe;
typedef struct { uint32_t n, k, out_off, act, streams; } PcQ4;
typedef struct { uint32_t n, k, out_off, act, streams, y_stride, n_tok, tok_off; } PcQ4SnMb;
typedef struct { uint32_t hidden, streams, do_wb, round_hf; float eps; uint32_t inj_stride, tok_off; } PcWbNormM2;
typedef struct { uint32_t hidden, streams, k; } PcUpMix;
typedef struct { uint32_t hidden, streams, k, n_tok, tok_off; } PcUpMixMb;
typedef struct { uint32_t nq, nkv, hd, rd, pos; float eps, log2base; } PcQsaPrep;
typedef struct { uint32_t nq, nkv, hd, rd, pos0, n_tok, qsa_pw; float eps, log2base; uint32_t tok_off; } PcQsaPrepMb;

enum {
    P_PRE = 0, P_ADD, P_Q4, P_Q4_SN, P_Q4_MB, P_WBN, P_UP, P_UP_MB, P_QP, P_QP_MB, P_N
};

int main(int argc, char **argv) {
    const char *spv_dir = argc > 1 ? argv[1] : "engine/vulkan_m1/shaders/spv";
    const char *names[P_N] = {
        "mtp_pre_norm.spv", "mtp_add_fe.spv", "q4_gemv.spv", "q4_gemv_sn.spv",
        "q4_gemv_sn_mb.spv", "hc_wb_norm_m2.spv", "hc_up_mix_q4.spv", "hc_up_mix_q4_mb.spv",
        "qsa_prep.spv", "qsa_prep_mb.spv"
    };
    uint32_t bcnt[P_N] = { 6, 2, 5, 5, 5, 5, 6, 6, 6, 6 };
    uint32_t pcsz[P_N] = {
        sizeof(PcMtpPreNorm), sizeof(PcMtpAddFe), sizeof(PcQ4), sizeof(PcQ4),
        sizeof(PcQ4SnMb), sizeof(PcWbNormM2), sizeof(PcUpMix), sizeof(PcUpMixMb),
        sizeof(PcQsaPrep), sizeof(PcQsaPrepMb)
    };
    TfVkSpv pipes[P_N];
    for (int i = 0; i < P_N; ++i) {
        size_t len;
        uint32_t *words = load_spv(spv_dir, names[i], &len);
        pipes[i] = (TfVkSpv){ words, len, bcnt[i], pcsz[i] };
    }
    void *vk = tf_vk_l0_open(pipes, P_N);
    if (!vk) { fprintf(stderr, "tf_vk_l0_open failed\n"); return 1; }

    // Model-exact shapes for K%512==0, HD=256, RD=64, S=4, NKV=2; smaller NQ=4 keeps VRAM tiny while
    // still exercising non-zero ranged QKV offset (4*2*256 = 2048 rows -> 2MB w_off, 128KB s_off).
    const uint32_t D = 512, S = 4, W = D * S, LR = 128;
    const uint32_t NQ = 4, NKV = 2, HD = 256, RD = 64;
    const uint32_t Q_ROWS = NQ * 2 * HD;     // 2048
    const uint32_t KV_ROWS = 2 * NKV * HD;   // 1024
    const uint32_t QSA_PW = Q_ROWS + KV_ROWS;// 3072
    const uint32_t MAX_CTX = 256, MAX_T = 140, STRIPE = 64;
    const float EPS = 1e-6f, LOG2BASE = (float)log2(1e7);

    // Chunk inputs
    void *m_emb_ck, *m_h_ck;
    int b_emb_ck = tf_vk_l0_alloc(vk, (size_t)MAX_T * D * 2, &m_emb_ck);
    int b_h_ck   = tf_vk_l0_alloc(vk, (size_t)MAX_T * W * 2, &m_h_ck);

    // Weights
    void *m_ne, *m_nh, *m_fce_w, *m_fce_s, *m_fce_b, *m_fch_w, *m_fch_s, *m_fch_b;
    void *m_an, *m_ad_w, *m_ad_s, *m_ad_b, *m_au_w, *m_au_s, *m_au_b;
    void *m_qkv_w, *m_qkv_s, *m_qkv_b, *m_qn, *m_kn;
    int b_ne    = tf_vk_l0_alloc(vk, D * 4, &m_ne);
    int b_nh    = tf_vk_l0_alloc(vk, W * 4, &m_nh);
    int b_fce_w = tf_vk_l0_alloc(vk, (size_t)D * (D / 2), &m_fce_w);
    int b_fce_s = tf_vk_l0_alloc(vk, (size_t)D * (D / 64) * 2, &m_fce_s);
    int b_fce_b = tf_vk_l0_alloc(vk, (size_t)D * (D / 64) * 2, &m_fce_b);
    int b_fch_w = tf_vk_l0_alloc(vk, (size_t)D * (D / 2), &m_fch_w);
    int b_fch_s = tf_vk_l0_alloc(vk, (size_t)D * (D / 64) * 2, &m_fch_s);
    int b_fch_b = tf_vk_l0_alloc(vk, (size_t)D * (D / 64) * 2, &m_fch_b);
    int b_an    = tf_vk_l0_alloc(vk, W * 4, &m_an);
    int b_ad_w  = tf_vk_l0_alloc(vk, (size_t)LR * (W / 2), &m_ad_w);
    int b_ad_s  = tf_vk_l0_alloc(vk, (size_t)LR * (W / 64) * 2, &m_ad_s);
    int b_ad_b  = tf_vk_l0_alloc(vk, (size_t)LR * (W / 64) * 2, &m_ad_b);
    int b_au_w  = tf_vk_l0_alloc(vk, (size_t)W * (LR / 2), &m_au_w);
    int b_au_s  = tf_vk_l0_alloc(vk, (size_t)W * (LR / 64) * 2, &m_au_s);
    int b_au_b  = tf_vk_l0_alloc(vk, (size_t)W * (LR / 64) * 2, &m_au_b);
    int b_qkv_w = tf_vk_l0_alloc(vk, (size_t)QSA_PW * (D / 2), &m_qkv_w);
    int b_qkv_s = tf_vk_l0_alloc(vk, (size_t)QSA_PW * (D / 64) * 2, &m_qkv_s);
    int b_qkv_b = tf_vk_l0_alloc(vk, (size_t)QSA_PW * (D / 64) * 2, &m_qkv_b);
    int b_qn    = tf_vk_l0_alloc(vk, HD * 4, &m_qn);
    int b_kn    = tf_vk_l0_alloc(vk, HD * 4, &m_kn);

    // Single-token scratch & output KV
    void *m_s_emb, *m_s_h, *m_s_en, *m_s_hn, *m_s_fe, *m_s_x, *m_s_nrm, *m_s_low, *m_s_mix, *m_s_qkv, *m_s_q;
    void *m_kc_ref, *m_vc_ref, *m_kc_mb, *m_vc_mb, *m_dum_br, *m_dum_inj;
    int b_s_emb = tf_vk_l0_alloc(vk, D * 2, &m_s_emb);
    int b_s_h   = tf_vk_l0_alloc(vk, W * 2, &m_s_h);
    int b_s_en  = tf_vk_l0_alloc(vk, D * 2, &m_s_en);
    int b_s_hn  = tf_vk_l0_alloc(vk, W * 2, &m_s_hn);
    int b_s_fe  = tf_vk_l0_alloc(vk, D * 2, &m_s_fe);
    int b_s_x   = tf_vk_l0_alloc(vk, W * 2, &m_s_x);
    int b_s_nrm = tf_vk_l0_alloc(vk, W * 2, &m_s_nrm);
    int b_s_low = tf_vk_l0_alloc(vk, LR * 2, &m_s_low);
    int b_s_mix = tf_vk_l0_alloc(vk, D * 2, &m_s_mix);
    int b_s_qkv = tf_vk_l0_alloc(vk, QSA_PW * 2, &m_s_qkv);
    int b_s_q   = tf_vk_l0_alloc(vk, NQ * HD * 2, &m_s_q);
    int b_dum_br  = tf_vk_l0_alloc(vk, D * 2, &m_dum_br);
    int b_dum_inj = tf_vk_l0_alloc(vk, 256, &m_dum_inj);
    int b_kc_ref = tf_vk_l0_alloc(vk, (size_t)MAX_CTX * NKV * HD * 2, &m_kc_ref);
    int b_vc_ref = tf_vk_l0_alloc(vk, (size_t)MAX_CTX * NKV * HD * 2, &m_vc_ref);
    int b_kc_mb  = tf_vk_l0_alloc(vk, (size_t)MAX_CTX * NKV * HD * 2, &m_kc_mb);
    int b_vc_mb  = tf_vk_l0_alloc(vk, (size_t)MAX_CTX * NKV * HD * 2, &m_vc_mb);

    // Batched stripe scratch
    void *m_ae, *m_ah, *m_afe, *m_ax, *m_anrm, *m_alow, *m_amix, *m_akv;
    int b_ae   = tf_vk_l0_alloc(vk, (size_t)STRIPE * D * 2, &m_ae);
    int b_ah   = tf_vk_l0_alloc(vk, (size_t)STRIPE * W * 2, &m_ah);
    int b_afe  = tf_vk_l0_alloc(vk, (size_t)STRIPE * D * 2, &m_afe);
    int b_ax   = tf_vk_l0_alloc(vk, (size_t)STRIPE * W * 2, &m_ax);
    int b_anrm = tf_vk_l0_alloc(vk, (size_t)STRIPE * W * 2, &m_anrm);
    int b_alow = tf_vk_l0_alloc(vk, (size_t)STRIPE * LR * 2, &m_alow);
    int b_amix = tf_vk_l0_alloc(vk, (size_t)STRIPE * D * 2, &m_amix);
    int b_akv  = tf_vk_l0_alloc(vk, (size_t)STRIPE * KV_ROWS * 2, &m_akv);

    // Random inputs & weights
    for (size_t i = 0; i < (size_t)MAX_T * D; ++i) ((uint16_t *)m_emb_ck)[i] = f32_to_bf16(randf(-1.5f, 1.5f));
    for (size_t i = 0; i < (size_t)MAX_T * W; ++i) ((uint16_t *)m_h_ck)[i]   = f32_to_bf16(randf(-1.5f, 1.5f));
    for (uint32_t i = 0; i < D; ++i) ((float *)m_ne)[i] = randf(0.5f, 1.5f);
    for (uint32_t i = 0; i < W; ++i) { ((float *)m_nh)[i] = randf(0.5f, 1.5f); ((float *)m_an)[i] = randf(0.5f, 1.5f); }
    for (uint32_t i = 0; i < HD; ++i) { ((float *)m_qn)[i] = randf(0.5f, 1.5f); ((float *)m_kn)[i] = randf(0.5f, 1.5f); }
    for (size_t i = 0; i < (size_t)D * (D / 8); ++i) { ((uint32_t *)m_fce_w)[i] = xorshift32(); ((uint32_t *)m_fch_w)[i] = xorshift32(); }
    for (size_t i = 0; i < (size_t)D * (D / 64); ++i) {
        ((uint16_t *)m_fce_s)[i] = f32_to_bf16(randf(0.01f, 0.15f)); ((uint16_t *)m_fce_b)[i] = f32_to_bf16(randf(-0.1f, 0.1f));
        ((uint16_t *)m_fch_s)[i] = f32_to_bf16(randf(0.01f, 0.15f)); ((uint16_t *)m_fch_b)[i] = f32_to_bf16(randf(-0.1f, 0.1f));
    }
    for (size_t i = 0; i < (size_t)LR * (W / 8); ++i) ((uint32_t *)m_ad_w)[i] = xorshift32();
    for (size_t i = 0; i < (size_t)LR * (W / 64); ++i) { ((uint16_t *)m_ad_s)[i] = f32_to_bf16(randf(0.01f, 0.15f)); ((uint16_t *)m_ad_b)[i] = f32_to_bf16(randf(-0.1f, 0.1f)); }
    for (size_t i = 0; i < (size_t)W * (LR / 8); ++i) ((uint32_t *)m_au_w)[i] = xorshift32();
    for (size_t i = 0; i < (size_t)W * (LR / 64); ++i) { ((uint16_t *)m_au_s)[i] = f32_to_bf16(randf(0.01f, 0.15f)); ((uint16_t *)m_au_b)[i] = f32_to_bf16(randf(-0.1f, 0.1f)); }
    for (size_t i = 0; i < (size_t)QSA_PW * (D / 8); ++i) ((uint32_t *)m_qkv_w)[i] = xorshift32();
    for (size_t i = 0; i < (size_t)QSA_PW * (D / 64); ++i) { ((uint16_t *)m_qkv_s)[i] = f32_to_bf16(randf(0.01f, 0.15f)); ((uint16_t *)m_qkv_b)[i] = f32_to_bf16(randf(-0.1f, 0.1f)); }

    // Reference single-token sets
    int bs_r_pre[6] = { b_s_emb, b_s_h, b_ne, b_nh, b_s_en, b_s_hn };
    int ds_r_pre = tf_vk_l0_make_set(vk, P_PRE, bs_r_pre, 6);
    int bs_r_fce[5] = { b_s_en, b_fce_w, b_fce_s, b_fce_b, b_s_fe };
    int ds_r_fce = tf_vk_l0_make_set(vk, P_Q4, bs_r_fce, 5);
    int bs_r_fch[5] = { b_s_hn, b_fch_w, b_fch_s, b_fch_b, b_s_x };
    int ds_r_fch = tf_vk_l0_make_set(vk, P_Q4_MB, bs_r_fch, 5);
    int bs_r_add[2] = { b_s_fe, b_s_x };
    int ds_r_add = tf_vk_l0_make_set(vk, P_ADD, bs_r_add, 2);
    int bs_r_an[5]  = { b_s_x, b_dum_br, b_dum_inj, b_an, b_s_nrm };
    int ds_r_an  = tf_vk_l0_make_set(vk, P_WBN, bs_r_an, 5);
    int bs_r_ad[5]  = { b_s_nrm, b_ad_w, b_ad_s, b_ad_b, b_s_low };
    int ds_r_ad  = tf_vk_l0_make_set(vk, P_Q4_SN, bs_r_ad, 5);
    int bs_r_au[6]  = { b_s_low, b_au_w, b_au_s, b_au_b, b_s_nrm, b_s_mix };
    int ds_r_au  = tf_vk_l0_make_set(vk, P_UP, bs_r_au, 6);
    int bs_r_qkv[5] = { b_s_mix, b_qkv_w, b_qkv_s, b_qkv_b, b_s_qkv };
    int ds_r_qkv = tf_vk_l0_make_set(vk, P_Q4, bs_r_qkv, 5);
    int bs_r_qp[6]  = { b_s_qkv, b_qn, b_kn, b_s_q, b_kc_ref, b_vc_ref };
    int ds_r_qp  = tf_vk_l0_make_set(vk, P_QP, bs_r_qp, 6);

    // Batched sets (matching mtpAbsorbChunk exactly!)
    uint64_t kv_w_off = (uint64_t)Q_ROWS * (D / 2);
    uint64_t kv_s_off = (uint64_t)Q_ROWS * (D / 64) * 2;
    uint64_t kv_w_rng = (uint64_t)KV_ROWS * (D / 2);
    uint64_t kv_s_rng = (uint64_t)KV_ROWS * (D / 64) * 2;
    uint64_t o_kv[5] = { 0, kv_w_off, kv_s_off, kv_s_off, 0 };
    uint64_t r_kv[5] = { 0, kv_w_rng, kv_s_rng, kv_s_rng, 0 };

    int bs_m_pre[6] = { b_emb_ck, b_h_ck, b_ne, b_nh, b_ae, b_ah };
    int ds_m_pre = tf_vk_l0_make_set(vk, P_PRE, bs_m_pre, 6);
    int bs_m_fce[5] = { b_ae, b_fce_w, b_fce_s, b_fce_b, b_afe };
    int ds_m_fce = tf_vk_l0_make_set(vk, P_Q4_MB, bs_m_fce, 5);
    int bs_m_fch[5] = { b_ah, b_fch_w, b_fch_s, b_fch_b, b_ax };
    int ds_m_fch = tf_vk_l0_make_set(vk, P_Q4_MB, bs_m_fch, 5);
    int bs_m_add[2] = { b_afe, b_ax };
    int ds_m_add = tf_vk_l0_make_set(vk, P_ADD, bs_m_add, 2);
    int bs_m_an[5]  = { b_ax, b_dum_br, b_dum_inj, b_an, b_anrm };
    int ds_m_an  = tf_vk_l0_make_set(vk, P_WBN, bs_m_an, 5);
    int bs_m_ad[5]  = { b_anrm, b_ad_w, b_ad_s, b_ad_b, b_alow };
    int ds_m_ad  = tf_vk_l0_make_set(vk, P_Q4_MB, bs_m_ad, 5);
    int bs_m_au[6]  = { b_alow, b_au_w, b_au_s, b_au_b, b_anrm, b_amix };
    int ds_m_au  = tf_vk_l0_make_set(vk, P_UP_MB, bs_m_au, 6);
    int bs_m_kv[5]  = { b_amix, b_qkv_w, b_qkv_s, b_qkv_b, b_akv };
    int ds_m_kv  = tf_vk_l0_make_set_ranged(vk, P_Q4_MB, bs_m_kv, o_kv, r_kv, 5);
    int bs_m_qp[6]  = { b_akv, b_qn, b_kn, b_s_q, b_kc_mb, b_vc_mb };
    int ds_m_qp  = tf_vk_l0_make_set(vk, P_QP_MB, bs_m_qp, 6);

    uint32_t cases[] = { 2, 4, 16, 64, 130 };
    uint32_t pos0_cases[] = { 0, 7, 13, 0, 29 };
    for (size_t ci = 0; ci < sizeof(cases)/sizeof(cases[0]); ++ci) {
        uint32_t n_tok = cases[ci], pos0 = pos0_cases[ci];
        memset(m_kc_ref, 0x5A, (size_t)MAX_CTX * NKV * HD * 2);
        memset(m_vc_ref, 0x5A, (size_t)MAX_CTX * NKV * HD * 2);
        memset(m_kc_mb,  0x5A, (size_t)MAX_CTX * NKV * HD * 2);
        memset(m_vc_mb,  0x5A, (size_t)MAX_CTX * NKV * HD * 2);

        // Reference: run per-token absorb n_tok times
        for (uint32_t t = 0; t < n_tok; ++t) {
            memcpy(m_s_emb, (uint16_t *)m_emb_ck + (size_t)t * D, D * 2);
            memcpy(m_s_h,   (uint16_t *)m_h_ck   + (size_t)t * W, W * 2);
            tf_vk_l0_begin(vk);
            PcMtpPreNorm pn = { D, W, EPS, 0 };
            tf_vk_l0_dispatch(vk, P_PRE, ds_r_pre, &pn, sizeof(pn), 2, 1, 1);
            PcQ4 fce = { D, D, 0, 0, S };
            tf_vk_l0_dispatch_nb(vk, P_Q4, ds_r_fce, &fce, sizeof(fce), (D + 7) / 8, 1, 1);
            PcQ4SnMb fch = { D, D, 0, 0, S, D, 4, 0 };
            tf_vk_l0_dispatch_nb(vk, P_Q4_MB, ds_r_fch, &fch, sizeof(fch), (D + 3) / 4, 1, 1);
            tf_vk_l0_barrier(vk);
            PcMtpAddFe af = { D };
            tf_vk_l0_dispatch(vk, P_ADD, ds_r_add, &af, sizeof(af), D / 128, S, 1);
            PcWbNormM2 an = { D, S, 0, 1, EPS, 128, 0 };
            tf_vk_l0_dispatch(vk, P_WBN, ds_r_an, &an, sizeof(an), S, 1, 1);
            PcQ4 ad = { LR, W, 0, 1, S };
            tf_vk_l0_dispatch(vk, P_Q4_SN, ds_r_ad, &ad, sizeof(ad), (LR + 3) / 4, 1, 1);
            PcUpMix au = { D, S, LR };
            tf_vk_l0_dispatch(vk, P_UP, ds_r_au, &au, sizeof(au), (D + 3) / 4, 1, 1);
            PcQ4 qkv = { QSA_PW, D, 0, 0, S };
            tf_vk_l0_dispatch(vk, P_Q4, ds_r_qkv, &qkv, sizeof(qkv), (QSA_PW + 7) / 8, 1, 1);
            PcQsaPrep qp = { NQ, NKV, HD, RD, pos0 + t, EPS, LOG2BASE };
            tf_vk_l0_dispatch(vk, P_QP, ds_r_qp, &qp, sizeof(qp), NQ + NKV, 1, 1);
            if (tf_vk_l0_submit_wait(vk) != 0) return 1;
        }

        // Batched: 1 submit over 64-token stripes (KV-only)
        tf_vk_l0_begin(vk);
        for (uint32_t r0 = 0; r0 < n_tok; r0 += STRIPE) {
            uint32_t m = (n_tok - r0 < STRIPE) ? (n_tok - r0) : STRIPE;
            PcMtpPreNorm pn = { D, W, EPS, r0 };
            tf_vk_l0_dispatch(vk, P_PRE, ds_m_pre, &pn, sizeof(pn), 2, m, 1);
            PcQ4SnMb fce = { D, D, 0, 0, S, D, m, 0 };
            tf_vk_l0_dispatch_nb(vk, P_Q4_MB, ds_m_fce, &fce, sizeof(fce), (D + 3) / 4, (m + 3) / 4, 1);
            PcQ4SnMb fch = { D, D, 0, 0, S, D, m * S, 0 };
            tf_vk_l0_dispatch_nb(vk, P_Q4_MB, ds_m_fch, &fch, sizeof(fch), (D + 3) / 4, (m * S + 3) / 4, 1);
            tf_vk_l0_barrier(vk);
            PcMtpAddFe af = { D };
            tf_vk_l0_dispatch(vk, P_ADD, ds_m_add, &af, sizeof(af), D / 128, S, m);
            PcWbNormM2 an = { D, S, 0, 1, EPS, 128, 0 };
            tf_vk_l0_dispatch(vk, P_WBN, ds_m_an, &an, sizeof(an), S, m, 1);
            PcQ4SnMb ad = { LR, W, 0, 1, S, LR, m, 0 };
            tf_vk_l0_dispatch(vk, P_Q4_MB, ds_m_ad, &ad, sizeof(ad), (LR + 3) / 4, (m + 3) / 4, 1);
            PcUpMixMb au = { D, S, LR, m, 0 };
            tf_vk_l0_dispatch(vk, P_UP_MB, ds_m_au, &au, sizeof(au), (D + 3) / 4, (m + 3) / 4, 1);
            PcQ4SnMb kv = { KV_ROWS, D, 0, 0, S, KV_ROWS, m, 0 };
            tf_vk_l0_dispatch(vk, P_Q4_MB, ds_m_kv, &kv, sizeof(kv), (KV_ROWS + 3) / 4, (m + 3) / 4, 1);
            PcQsaPrepMb qp = { 0, NKV, HD, RD, pos0 + r0, m, KV_ROWS, EPS, LOG2BASE, 0 };
            tf_vk_l0_dispatch(vk, P_QP_MB, ds_m_qp, &qp, sizeof(qp), NKV, m, 1);
        }
        if (tf_vk_l0_submit_wait(vk) != 0) return 1;

        if (memcmp(m_kc_ref, m_kc_mb, (size_t)MAX_CTX * NKV * HD * 2) != 0) {
            fprintf(stderr, "FAIL KC mismatch n_tok=%u pos0=%u\n", n_tok, pos0);
            return 1;
        }
        if (memcmp(m_vc_ref, m_vc_mb, (size_t)MAX_CTX * NKV * HD * 2) != 0) {
            fprintf(stderr, "FAIL VC mismatch n_tok=%u pos0=%u\n", n_tok, pos0);
            return 1;
        }
        printf("PASS mtpAbsorbChunk bit-exact (KC+VC): n_tok=%u pos0=%u\n", n_tok, pos0);
    }

    tf_vk_l0_close(vk);
    printf("ALL MTP ABSORB BATCH TESTS BIT-IDENTICAL!\n");
    return 0;
}
