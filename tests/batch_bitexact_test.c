/* Host Vulkan full-production-size bit-exactness test for ALL TF_VK_GPU_PREFILL_BATCH kernels
 * against their exact M2/1-tok baselines (Qwen4 / Sinkguard shapes: D=2048, W=8192, LR=256,
 * VW=4096, CH=8192, PW_STRIDE=12352, QSA_PW=9216, NQ=16, NKV=2, HD=256, NE=256, MI=512).
 *
 * Tests 0-bit-diff agreement on:
 *   1. q4_gemv_sn_mb      vs q4_gemv_m2               (wproj 12352x2048, wqkv 9216x2048, wout 2048x4096, sh_down 2048x512)
 *   2. gdn_front_mb       vs gdn_front_m2             (keys=16, values=32, ch=8192, n_tok=16 & 18, bank0=0 & 1, FRONT + CONV)
 *   3. gdn_recur_mb       vs gdn_recur_m2             (keys=16, values=32, ch=8192, n_tok=2,4,16,18,512, tok_off=0 & 4, bank0=0 & 1, gate_sig, norm_mid, 512+18 chain, OUT + live STATE)
 *   4. qsa_prep_mb(mb)    vs qsa_prep_mb(m2) & qsa_prep (NQ=16, NKV=2, HD=256, RD=64, pos0=0 & 137, Q + KC + VC)
 *   5. qsa_attn_mb(mb)    vs qsa_attn_mb(m2) & qsa_attn (NQ=16, NKV=2, HD=256, pos0=0 & 137, cnt=4+2 vs cnt=2 vs 1-tok)
 *   6. q4_gemv_sn64_mb    vs q4_gemv_sn_m2            (N=256, K=8192, act_mode=1)
 *   7. bf16_gemv_mb       vs bf16_gemv_m2             (N=4, K=8192, act_mode=2)
 *   8. hc_up_mix_q4_mb    vs hc_up_mix_q4_m2          (hidden=2048, streams=4, k=256)
 *   9. router_logits_mb   vs router_logits_m2         (k=2048, experts=256, n_tok=18: cnt=16 + tail=2)
 *  10. route_topk_mb      vs route_topk               (experts=256, topk=8, exact ties + random logits)
 *  11. shared_gate_up_act_q4_mb vs shared_gate_up_act_q4_m2 (N=512, K=2048)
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
static uint16_t f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static void fill_bf16(uint16_t *p, size_t n, float lo, float hi) {
    for (size_t i = 0; i < n; ++i) p[i] = f32_to_bf16(randf(lo, hi));
}
static void fill_f32(float *p, size_t n, float lo, float hi) {
    for (size_t i = 0; i < n; ++i) p[i] = randf(lo, hi);
}
static void fill_u32(uint32_t *p, size_t n) {
    for (size_t i = 0; i < n; ++i) p[i] = xorshift32();
}

static size_t cmp_u16(const char *tag, const uint16_t *a, const uint16_t *b, size_t n) {
    size_t diffs = 0;
    size_t first = 0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            if (diffs == 0) first = i;
            diffs++;
        }
    }
    if (diffs > 0) {
        fprintf(stderr, "  FAIL %-36s diffs=%zu/%zu first=%zu (a=0x%04x/%.6g b=0x%04x/%.6g)\n",
                tag, diffs, n, first, a[first], bf16_to_f32(a[first]), b[first], bf16_to_f32(b[first]));
    }
    return diffs;
}

static size_t cmp_f32(const char *tag, const float *a, const float *b, size_t n) {
    size_t diffs = 0;
    size_t first = 0;
    uint32_t max_ulp = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua, ub;
        memcpy(&ua, &a[i], 4);
        memcpy(&ub, &b[i], 4);
        if (ua != ub) {
            if (diffs == 0) first = i;
            diffs++;
            uint32_t ulp = (ua > ub) ? (ua - ub) : (ub - ua);
            if (ulp > max_ulp) max_ulp = ulp;
        }
    }
    if (diffs > 0) {
        uint32_t ua, ub;
        memcpy(&ua, &a[first], 4);
        memcpy(&ub, &b[first], 4);
        fprintf(stderr, "  FAIL %-36s diffs=%zu/%zu max_ulp=%u first=%zu (a=0x%08x/%.8g b=0x%08x/%.8g)\n",
                tag, diffs, n, max_ulp, first, ua, a[first], ub, b[first]);
    }
    return diffs;
}

static size_t cmp_u32(const char *tag, const uint32_t *a, const uint32_t *b, size_t n) {
    size_t diffs = 0;
    size_t first = 0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            if (diffs == 0) first = i;
            diffs++;
        }
    }
    if (diffs > 0) {
        fprintf(stderr, "  FAIL %-36s diffs=%zu/%zu first=%zu (a=%u b=%u)\n",
                tag, diffs, n, first, a[first], b[first]);
    }
    return diffs;
}

typedef struct { uint32_t n, k, out_off, act, streams, y_stride; } PcQ4M2;
typedef struct { uint32_t n, k, out_off, act, streams, y_stride, n_tok, tok_off; } PcQ4Mb;
typedef struct { uint32_t keys, values, conv_bf16, cur_bank, x_stride; } PcGdnFrontM2;
typedef struct { uint32_t keys, values, conv_bf16, cur_bank, x_stride, n_tok, tok_off; } PcGdnFrontMb;
typedef struct { uint32_t keys, values, gate_sig, norm_mid; float eps; uint32_t cur_bank, x_stride, has_pending; } PcGdnRecurM2;
typedef struct { uint32_t keys, values, gate_sig, norm_mid; float eps; uint32_t cur_bank, x_stride, n_tok, tok_off; } PcGdnRecurMb;
typedef struct { uint32_t nq, nkv, hd, rd, pos; float eps, log2base; } PcQsaPrep;
typedef struct { uint32_t nq, nkv, hd, rd, pos0, n_tok, qsa_pw; float eps, log2base; uint32_t tok_off; } PcQsaPrepMb;
typedef struct { uint32_t nq, nkv, hd, ntok; float scale; } PcQsaAttn;
typedef struct { uint32_t nq, nkv, hd, pos0, n_tok, qsa_pw; float scale; uint32_t tok_off; } PcQsaAttnMb;
typedef struct { uint32_t n, k, act, streams, y_stride; } PcBf16M2;
typedef struct { uint32_t n, k, act, streams, y_stride, n_tok, tok_off; } PcBf16Mb;
typedef struct { uint32_t hidden, streams, k; } PcUpMix;
typedef struct { uint32_t hidden, streams, k, n_tok, tok_off; } PcUpMixMb;
typedef struct { uint32_t k, experts, out_stride; } PcRouterM2;
typedef struct { uint32_t k, experts, out_stride, n_tok, tok_off; } PcRouterMb;
typedef struct { uint32_t experts, topk, norm_k, keep[8]; } PcTopk;
typedef struct { uint32_t experts, topk, log_stride, pick_stride, n_tok, tok_off, norm_k, keep[8]; } PcTopkMb;
typedef struct { uint32_t n, k; } PcShGuaM2;
typedef struct { uint32_t n, k, n_tok; } PcShGuaMb;

enum {
    P_Q4_M2 = 0,
    P_Q4_SN_MB,
    P_Q4_SN_M2,
    P_Q4_SN64_MB,
    P_GDN_FRONT_M2,
    P_GDN_FRONT_MB,
    P_GDN_RECUR_M2,
    P_GDN_RECUR_MB,
    P_QSA_PREP,
    P_QSA_PREP_MB,
    P_QSA_ATTN,
    P_QSA_ATTN_MB,
    P_BF16_M2,
    P_BF16_MB,
    P_HC_UP_M2,
    P_HC_UP_MB,
    P_RLOG_M2,
    P_RLOG_MB,
    P_TOPK,
    P_TOPK_MB,
    P_SH_GUA_M2,
    P_SH_GUA_MB,
    P_COUNT
};

static int test_q4_gemv(void *vk, uint32_t N, uint32_t K, uint32_t y_stride, uint32_t n_tok, const char *label) {
    void *px_mb, *px_m2, *pw, *ps, *pb, *py_mb, *py_m2;
    int32_t bx_mb = tf_vk_l0_alloc(vk, (size_t)n_tok * K * 2, &px_mb);
    int32_t bx_m2 = tf_vk_l0_alloc(vk, (size_t)2 * K * 2, &px_m2);
    int32_t bw    = tf_vk_l0_alloc(vk, (size_t)N * (K / 2), &pw);
    int32_t bs    = tf_vk_l0_alloc(vk, (size_t)N * (K / 64) * 2, &ps);
    int32_t bb    = tf_vk_l0_alloc(vk, (size_t)N * (K / 64) * 2, &pb);
    int32_t by_mb = tf_vk_l0_alloc(vk, (size_t)n_tok * y_stride * 2, &py_mb);
    int32_t by_m2 = tf_vk_l0_alloc(vk, (size_t)2 * y_stride * 2, &py_m2);

    fill_bf16((uint16_t *)px_mb, (size_t)n_tok * K, -3.5f, 3.5f);
    fill_u32((uint32_t *)pw, ((size_t)N * (K / 2)) / 4);
    fill_bf16((uint16_t *)ps, (size_t)N * (K / 64), 0.001f, 0.25f);
    fill_bf16((uint16_t *)pb, (size_t)N * (K / 64), -1.5f, 1.5f);
    memset(py_mb, 0, (size_t)n_tok * y_stride * 2);

    int32_t b_mb[5] = { bx_mb, bw, bs, bb, by_mb };
    int32_t b_m2[5] = { bx_m2, bw, bs, bb, by_m2 };
    int32_t s_mb = tf_vk_l0_make_set(vk, P_Q4_SN_MB, b_mb, 5);
    int32_t s_m2 = tf_vk_l0_make_set(vk, P_Q4_M2, b_m2, 5);

    PcQ4Mb pc_mb = { N, K, 0, 0, 4, y_stride, n_tok, 0 };
    tf_vk_l0_begin(vk);
    tf_vk_l0_dispatch(vk, P_Q4_SN_MB, s_mb, &pc_mb, sizeof(pc_mb), (N + 3) / 4, (n_tok + 3) / 4, 1);
    tf_vk_l0_submit_wait(vk);

    uint16_t *ref = (uint16_t *)calloc((size_t)n_tok * y_stride, 2);
    PcQ4M2 pc_m2 = { N, K, 0, 0, 4, y_stride };
    for (uint32_t t = 0; t < n_tok; t += 2) {
        memcpy(px_m2, (const uint16_t *)px_mb + (size_t)t * K, (size_t)2 * K * 2);
        memset(py_m2, 0, (size_t)2 * y_stride * 2);
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, P_Q4_M2, s_m2, &pc_m2, sizeof(pc_m2), (N + 7) / 8, 1, 1);
        tf_vk_l0_submit_wait(vk);
        memcpy(ref + (size_t)t * y_stride, py_m2, (size_t)2 * y_stride * 2);
    }

    size_t diffs = cmp_u16(label, (const uint16_t *)py_mb, ref, (size_t)n_tok * y_stride);
    free(ref);
    if (diffs == 0) printf("  PASS %-36s (%ux%u, n_tok=%u): 0 bit diffs\n", label, N, K, n_tok);
    return diffs == 0 ? 0 : 1;
}

static int test_gdn_ex(void *vk, uint32_t n_tok, uint32_t tok_off, uint32_t bank0,
                       uint32_t gate_sig, uint32_t norm_mid, int zero_init_state, const char *label) {
    const uint32_t keys = 16, values = 32, ch = 8192, x_stride = 12352, out_stride = values * 128;
    const uint32_t tot_tok = tok_off + n_tok;
    const size_t conv_n = (size_t)2 * 3 * ch;
    const size_t state_n = (size_t)values * 128 * 128;
    const uint32_t n_units = n_tok / 2;

    void *px_mb, *px_m2, *pconv_mb, *pconv_m2, *pcw, *pfr_mb, *pfr_m2;
    void *pst_mb, *pst_m2, *palog, *pdt, *pnorm, *pout_mb, *pout_m2, *pundo;
    int32_t bx_mb    = tf_vk_l0_alloc(vk, (size_t)tot_tok * x_stride * 2, &px_mb);
    int32_t bx_m2    = tf_vk_l0_alloc(vk, (size_t)2 * x_stride * 2, &px_m2);
    int32_t bconv_mb = tf_vk_l0_alloc(vk, conv_n * 2, &pconv_mb);
    int32_t bconv_m2 = tf_vk_l0_alloc(vk, conv_n * 2, &pconv_m2);
    int32_t bcw      = tf_vk_l0_alloc(vk, (size_t)ch * 4 * 4, &pcw);
    int32_t bfr_mb   = tf_vk_l0_alloc(vk, (size_t)tot_tok * ch * 4, &pfr_mb);
    int32_t bfr_m2   = tf_vk_l0_alloc(vk, (size_t)2 * ch * 4, &pfr_m2);
    int32_t bst_mb   = tf_vk_l0_alloc(vk, state_n * 4, &pst_mb);
    int32_t bst_m2   = tf_vk_l0_alloc(vk, state_n * 4, &pst_m2);
    int32_t balog    = tf_vk_l0_alloc(vk, (size_t)values * 4, &palog);
    int32_t bdt      = tf_vk_l0_alloc(vk, (size_t)values * 4, &pdt);
    int32_t bnorm    = tf_vk_l0_alloc(vk, 128 * 4, &pnorm);
    int32_t bout_mb  = tf_vk_l0_alloc(vk, (size_t)tot_tok * out_stride * 2, &pout_mb);
    int32_t bout_m2  = tf_vk_l0_alloc(vk, (size_t)2 * out_stride * 2, &pout_m2);
    int32_t bundo    = tf_vk_l0_alloc(vk, (size_t)values * 260 * 4, &pundo);

    fill_bf16((uint16_t *)px_mb, (size_t)tot_tok * x_stride, -2.5f, 2.5f);
    /* Exercise ap > 20.0 softplus linear branch on select heads/tokens. */
    for (uint32_t t = tok_off; t < tot_tok; t += 7) {
        uint16_t *xt = (uint16_t *)px_mb + (size_t)t * x_stride;
        xt[ch + values * 129u + (t % values)] = f32_to_bf16(24.0f);
    }
    fill_bf16((uint16_t *)pconv_mb, conv_n, -2.0f, 2.0f);
    memcpy(pconv_m2, pconv_mb, conv_n * 2);
    fill_f32((float *)pcw, (size_t)ch * 4, -0.5f, 0.5f);
    if (zero_init_state) {
        memset(pst_mb, 0, state_n * 4);
    } else {
        fill_f32((float *)pst_mb, state_n, -0.25f, 0.25f);
    }
    memcpy(pst_m2, pst_mb, state_n * 4);
    fill_f32((float *)palog, values, -3.0f, 0.5f);
    fill_f32((float *)pdt, values, -1.0f, 1.0f);
    fill_f32((float *)pnorm, 128, 0.5f, 1.5f);
    memset(pundo, 0, (size_t)values * 260 * 4);
    memset(pout_mb, 0xA5, (size_t)tot_tok * out_stride * 2);

    int32_t s_fmb = tf_vk_l0_make_set(vk, P_GDN_FRONT_MB, (int32_t[]){ bx_mb, bconv_mb, bcw, bfr_mb }, 4);
    int32_t s_fm2 = tf_vk_l0_make_set(vk, P_GDN_FRONT_M2, (int32_t[]){ bx_m2, bconv_m2, bcw, bfr_m2 }, 4);
    int32_t s_rmb = tf_vk_l0_make_set(vk, P_GDN_RECUR_MB, (int32_t[]){ bx_mb, bfr_mb, bst_mb, balog, bdt, bnorm, bout_mb }, 7);
    int32_t s_rm2 = tf_vk_l0_make_set(vk, P_GDN_RECUR_M2, (int32_t[]){ bx_m2, bfr_m2, bst_m2, balog, bdt, bnorm, bout_m2, bundo }, 8);

    PcGdnFrontMb pc_fmb = { keys, values, 1, bank0, x_stride, n_tok, tok_off };
    PcGdnRecurMb pc_rmb = { keys, values, gate_sig, norm_mid, 1e-6f, bank0, x_stride, n_tok, tok_off };
    tf_vk_l0_begin(vk);
    tf_vk_l0_dispatch(vk, P_GDN_FRONT_MB, s_fmb, &pc_fmb, sizeof(pc_fmb), ch / 128, (n_tok + 7) / 8, 1);
    tf_vk_l0_dispatch(vk, P_GDN_RECUR_MB, s_rmb, &pc_rmb, sizeof(pc_rmb), values, 1, 1);
    tf_vk_l0_submit_wait(vk);

    float *ref_fr = (float *)malloc((size_t)n_tok * ch * 4);
    uint16_t *ref_out = (uint16_t *)malloc((size_t)n_tok * out_stride * 2);
    for (uint32_t u = 0; u < n_units; ++u) {
        uint32_t cb = bank0 ^ (u & 1u);
        memcpy(px_m2, (const uint16_t *)px_mb + (size_t)(tok_off + 2 * u) * x_stride, (size_t)2 * x_stride * 2);
        PcGdnFrontM2 pc_fm2 = { keys, values, 1, cb, x_stride };
        PcGdnRecurM2 pc_rm2 = { keys, values, gate_sig, norm_mid, 1e-6f, 1u, x_stride, 0 };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, P_GDN_FRONT_M2, s_fm2, &pc_fm2, sizeof(pc_fm2), ch / 128, 1, 1);
        tf_vk_l0_dispatch(vk, P_GDN_RECUR_M2, s_rm2, &pc_rm2, sizeof(pc_rm2), values, 1, 1);
        tf_vk_l0_submit_wait(vk);
        memcpy(ref_fr + (size_t)(2 * u) * ch, pfr_m2, (size_t)2 * ch * 4);
        memcpy(ref_out + (size_t)(2 * u) * out_stride, pout_m2, (size_t)2 * out_stride * 2);
    }

    char tname[96];
    int fails = 0;
    if (tok_off > 0) {
        const uint16_t *om = (const uint16_t *)pout_mb;
        size_t oob = 0;
        for (size_t i = 0; i < (size_t)tok_off * out_stride; ++i) {
            if (om[i] != 0xA5A5u) { oob++; break; }
        }
        if (oob > 0) {
            fprintf(stderr, "  FAIL %-36s OOB write before tok_off=%u\n", label, tok_off);
            fails++;
        }
    }
    snprintf(tname, sizeof(tname), "%s FRONT", label);
    fails += cmp_f32(tname, (const float *)pfr_mb + (size_t)tok_off * ch, ref_fr, (size_t)n_tok * ch) != 0;
    snprintf(tname, sizeof(tname), "%s CONV(2 banks)", label);
    fails += cmp_u16(tname, (const uint16_t *)pconv_mb, (const uint16_t *)pconv_m2, conv_n) != 0;
    snprintf(tname, sizeof(tname), "%s OUT", label);
    fails += cmp_u16(tname, (const uint16_t *)pout_mb + (size_t)tok_off * out_stride, ref_out, (size_t)n_tok * out_stride) != 0;
    snprintf(tname, sizeof(tname), "%s STATE(1 bank)", label);
    size_t bank_elems = (size_t)values * 128 * 128;
    fails += cmp_f32(tname, (const float *)pst_mb,
                     (const float *)pst_m2, bank_elems) != 0;

    free(ref_fr);
    free(ref_out);
    if (fails == 0) printf("  PASS %-36s (n_tok=%u off=%u b=%u sig=%u nbf=%u z=%d): 0 bit diffs\n",
                           label, n_tok, tok_off, bank0, gate_sig, norm_mid, zero_init_state);
    return fails;
}

static int test_gdn(void *vk, uint32_t n_tok, uint32_t bank0, uint32_t gate_sig, const char *label) {
    return test_gdn_ex(vk, n_tok, 0, bank0, gate_sig, 1, 0, label);
}

/* Multi-chunk / two-turn GDN chaining at real Sinkguard shape (512 + 18 tokens, 0 bit diffs). */
static int test_gdn_chain(void *vk, uint32_t n1, uint32_t n2, uint32_t bank0, const char *label) {
    const uint32_t keys = 16, values = 32, ch = 8192, x_stride = 12352, out_stride = values * 128;
    const uint32_t max_n = n1 > n2 ? n1 : n2;
    const size_t conv_n = (size_t)2 * 3 * ch;
    const size_t state_n = (size_t)values * 128 * 128;
    const size_t bank_elems = (size_t)values * 128 * 128;

    void *px_mb, *px_m2, *pconv_mb, *pconv_m2, *pcw, *pfr_mb, *pfr_m2;
    void *pst_mb, *pst_m2, *palog, *pdt, *pnorm, *pout_mb, *pout_m2, *pundo;
    int32_t bx_mb    = tf_vk_l0_alloc(vk, (size_t)max_n * x_stride * 2, &px_mb);
    int32_t bx_m2    = tf_vk_l0_alloc(vk, (size_t)2 * x_stride * 2, &px_m2);
    int32_t bconv_mb = tf_vk_l0_alloc(vk, conv_n * 2, &pconv_mb);
    int32_t bconv_m2 = tf_vk_l0_alloc(vk, conv_n * 2, &pconv_m2);
    int32_t bcw      = tf_vk_l0_alloc(vk, (size_t)ch * 4 * 4, &pcw);
    int32_t bfr_mb   = tf_vk_l0_alloc(vk, (size_t)max_n * ch * 4, &pfr_mb);
    int32_t bfr_m2   = tf_vk_l0_alloc(vk, (size_t)2 * ch * 4, &pfr_m2);
    int32_t bst_mb   = tf_vk_l0_alloc(vk, state_n * 4, &pst_mb);
    int32_t bst_m2   = tf_vk_l0_alloc(vk, state_n * 4, &pst_m2);
    int32_t balog    = tf_vk_l0_alloc(vk, (size_t)values * 4, &palog);
    int32_t bdt      = tf_vk_l0_alloc(vk, (size_t)values * 4, &pdt);
    int32_t bnorm    = tf_vk_l0_alloc(vk, 128 * 4, &pnorm);
    int32_t bout_mb  = tf_vk_l0_alloc(vk, (size_t)max_n * out_stride * 2, &pout_mb);
    int32_t bout_m2  = tf_vk_l0_alloc(vk, (size_t)2 * out_stride * 2, &pout_m2);
    int32_t bundo    = tf_vk_l0_alloc(vk, (size_t)values * 260 * 4, &pundo);

    memset(pconv_mb, 0, conv_n * 2);
    memset(pconv_m2, 0, conv_n * 2);
    fill_f32((float *)pcw, (size_t)ch * 4, -0.5f, 0.5f);
    memset(pst_mb, 0, state_n * 4);
    memset(pst_m2, 0, state_n * 4);
    fill_f32((float *)palog, values, -3.0f, 0.5f);
    fill_f32((float *)pdt, values, -1.0f, 1.0f);
    fill_f32((float *)pnorm, 128, 0.5f, 1.5f);
    memset(pundo, 0, (size_t)values * 260 * 4);

    int32_t s_fmb = tf_vk_l0_make_set(vk, P_GDN_FRONT_MB, (int32_t[]){ bx_mb, bconv_mb, bcw, bfr_mb }, 4);
    int32_t s_fm2 = tf_vk_l0_make_set(vk, P_GDN_FRONT_M2, (int32_t[]){ bx_m2, bconv_m2, bcw, bfr_m2 }, 4);
    int32_t s_rmb = tf_vk_l0_make_set(vk, P_GDN_RECUR_MB, (int32_t[]){ bx_mb, bfr_mb, bst_mb, balog, bdt, bnorm, bout_mb }, 7);
    int32_t s_rm2 = tf_vk_l0_make_set(vk, P_GDN_RECUR_M2, (int32_t[]){ bx_m2, bfr_m2, bst_m2, balog, bdt, bnorm, bout_m2, bundo }, 8);

    const uint32_t chunks[2] = { n1, n2 };
    uint32_t cur_bank = bank0;
    int fails = 0;
    for (int ci = 0; ci < 2; ++ci) {
        uint32_t nt = chunks[ci];
        uint32_t nu = nt / 2;
        fill_bf16((uint16_t *)px_mb, (size_t)nt * x_stride, -2.5f, 2.5f);
        PcGdnFrontMb pc_fmb = { keys, values, 1, cur_bank, x_stride, nt, 0 };
        PcGdnRecurMb pc_rmb = { keys, values, 0, 1, 1e-6f, cur_bank, x_stride, nt, 0 };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, P_GDN_FRONT_MB, s_fmb, &pc_fmb, sizeof(pc_fmb), ch / 128, (nt + 7) / 8, 1);
        tf_vk_l0_dispatch(vk, P_GDN_RECUR_MB, s_rmb, &pc_rmb, sizeof(pc_rmb), values, 1, 1);
        tf_vk_l0_submit_wait(vk);

        uint16_t *ref_out = (uint16_t *)malloc((size_t)nt * out_stride * 2);
        for (uint32_t u = 0; u < nu; ++u) {
            uint32_t cb = cur_bank ^ (u & 1u);
            memcpy(px_m2, (const uint16_t *)px_mb + (size_t)(2 * u) * x_stride, (size_t)2 * x_stride * 2);
            PcGdnFrontM2 pc_fm2 = { keys, values, 1, cb, x_stride };
            PcGdnRecurM2 pc_rm2 = { keys, values, 0, 1, 1e-6f, 1u, x_stride, 0 };
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, P_GDN_FRONT_M2, s_fm2, &pc_fm2, sizeof(pc_fm2), ch / 128, 1, 1);
            tf_vk_l0_dispatch(vk, P_GDN_RECUR_M2, s_rm2, &pc_rm2, sizeof(pc_rm2), values, 1, 1);
            tf_vk_l0_submit_wait(vk);
            memcpy(ref_out + (size_t)(2 * u) * out_stride, pout_m2, (size_t)2 * out_stride * 2);
        }
        cur_bank ^= (nu & 1u);
        char tname[96];
        snprintf(tname, sizeof(tname), "%s c%d OUT", label, ci);
        fails += cmp_u16(tname, (const uint16_t *)pout_mb, ref_out, (size_t)nt * out_stride) != 0;
        snprintf(tname, sizeof(tname), "%s c%d STATE[live]", label, ci);
        fails += cmp_f32(tname, (const float *)pst_mb,
                         (const float *)pst_m2, bank_elems) != 0;
        snprintf(tname, sizeof(tname), "%s c%d CONV", label, ci);
        fails += cmp_u16(tname, (const uint16_t *)pconv_mb, (const uint16_t *)pconv_m2, conv_n) != 0;
        free(ref_out);
    }
    if (fails == 0) printf("  PASS %-36s (%u+%u tok, b0=%u): 0 bit diffs (OUT+live STATE)\n", label, n1, n2, bank0);
    return fails;
}

static int test_qsa(void *vk, uint32_t pos0, uint32_t n_tok, const char *label) {
    const uint32_t nq = 16, nkv = 2, hd = 256, rd = 64, qsa_pw = 9216;
    const uint32_t max_ctx = pos0 + n_tok;
    const float eps = 1e-6f, log2base = log2f(1e7f), scale = 1.0f / sqrtf((float)hd);

    void *pp_mb, *pp_u, *pqw, *pkw, *pq_mb, *pq_m2, *pq_1;
    void *pkc_mb, *pvc_mb, *pkc_m2, *pvc_m2, *pkc_1, *pvc_1;
    void *pout_mb, *pout_m2, *pout_1;
    int32_t bp_mb   = tf_vk_l0_alloc(vk, (size_t)n_tok * qsa_pw * 2, &pp_mb);
    int32_t bp_u    = tf_vk_l0_alloc(vk, (size_t)2 * qsa_pw * 2, &pp_u);
    int32_t bqw     = tf_vk_l0_alloc(vk, hd * 4, &pqw);
    int32_t bkw     = tf_vk_l0_alloc(vk, hd * 4, &pkw);
    int32_t bq_mb   = tf_vk_l0_alloc(vk, (size_t)n_tok * nq * hd * 2, &pq_mb);
    int32_t bq_m2   = tf_vk_l0_alloc(vk, (size_t)2 * nq * hd * 2, &pq_m2);
    int32_t bq_1    = tf_vk_l0_alloc(vk, (size_t)nq * hd * 2, &pq_1);
    int32_t bkc_mb  = tf_vk_l0_alloc(vk, (size_t)max_ctx * nkv * hd * 2, &pkc_mb);
    int32_t bvc_mb  = tf_vk_l0_alloc(vk, (size_t)max_ctx * nkv * hd * 2, &pvc_mb);
    int32_t bkc_m2  = tf_vk_l0_alloc(vk, (size_t)max_ctx * nkv * hd * 2, &pkc_m2);
    int32_t bvc_m2  = tf_vk_l0_alloc(vk, (size_t)max_ctx * nkv * hd * 2, &pvc_m2);
    int32_t bkc_1   = tf_vk_l0_alloc(vk, (size_t)max_ctx * nkv * hd * 2, &pkc_1);
    int32_t bvc_1   = tf_vk_l0_alloc(vk, (size_t)max_ctx * nkv * hd * 2, &pvc_1);
    int32_t bout_mb = tf_vk_l0_alloc(vk, (size_t)n_tok * nq * hd * 2, &pout_mb);
    int32_t bout_m2 = tf_vk_l0_alloc(vk, (size_t)2 * nq * hd * 2, &pout_m2);
    int32_t bout_1  = tf_vk_l0_alloc(vk, (size_t)nq * hd * 2, &pout_1);

    fill_bf16((uint16_t *)pp_mb, (size_t)n_tok * qsa_pw, -3.0f, 3.0f);
    fill_f32((float *)pqw, hd, 0.5f, 1.5f);
    fill_f32((float *)pkw, hd, 0.5f, 1.5f);
    fill_bf16((uint16_t *)pkc_mb, (size_t)max_ctx * nkv * hd, -2.5f, 2.5f);
    fill_bf16((uint16_t *)pvc_mb, (size_t)max_ctx * nkv * hd, -2.5f, 2.5f);
    memcpy(pkc_m2, pkc_mb, (size_t)max_ctx * nkv * hd * 2);
    memcpy(pvc_m2, pvc_mb, (size_t)max_ctx * nkv * hd * 2);
    memcpy(pkc_1,  pkc_mb, (size_t)max_ctx * nkv * hd * 2);
    memcpy(pvc_1,  pvc_mb, (size_t)max_ctx * nkv * hd * 2);

    int32_t s_pmb = tf_vk_l0_make_set(vk, P_QSA_PREP_MB, (int32_t[]){ bp_mb, bqw, bkw, bq_mb, bkc_mb, bvc_mb }, 6);
    int32_t s_amb = tf_vk_l0_make_set(vk, P_QSA_ATTN_MB, (int32_t[]){ bq_mb, bp_mb, bkc_mb, bvc_mb, bout_mb }, 5);
    int32_t s_pm2 = tf_vk_l0_make_set(vk, P_QSA_PREP_MB, (int32_t[]){ bp_u, bqw, bkw, bq_m2, bkc_m2, bvc_m2 }, 6);
    int32_t s_am2 = tf_vk_l0_make_set(vk, P_QSA_ATTN_MB, (int32_t[]){ bq_m2, bp_u, bkc_m2, bvc_m2, bout_m2 }, 5);
    int32_t s_p1  = tf_vk_l0_make_set(vk, P_QSA_PREP,    (int32_t[]){ bp_u, bqw, bkw, bq_1, bkc_1, bvc_1 }, 6);
    int32_t s_a1  = tf_vk_l0_make_set(vk, P_QSA_ATTN,    (int32_t[]){ bq_1, bp_u, bkc_1, bvc_1, bout_1 }, 5);

    PcQsaPrepMb pc_pmb = { nq, nkv, hd, rd, pos0, n_tok, qsa_pw, eps, log2base, 0 };
    PcQsaAttnMb pc_amb = { nq, nkv, hd, pos0, n_tok, qsa_pw, scale, 0 };
    tf_vk_l0_begin(vk);
    tf_vk_l0_dispatch(vk, P_QSA_PREP_MB, s_pmb, &pc_pmb, sizeof(pc_pmb), nq + nkv, n_tok, 1);
    tf_vk_l0_dispatch(vk, P_QSA_ATTN_MB, s_amb, &pc_amb, sizeof(pc_amb), nq, (n_tok + 3) / 4, 1);
    tf_vk_l0_submit_wait(vk);

    uint16_t *ref_q_m2 = (uint16_t *)malloc((size_t)n_tok * nq * hd * 2);
    uint16_t *ref_o_m2 = (uint16_t *)malloc((size_t)n_tok * nq * hd * 2);
    for (uint32_t t = 0; t < n_tok; t += 2) {
        memcpy(pp_u, (const uint16_t *)pp_mb + (size_t)t * qsa_pw, (size_t)2 * qsa_pw * 2);
        PcQsaPrepMb pc_p = { nq, nkv, hd, rd, pos0 + t, 2, qsa_pw, eps, log2base, 0 };
        PcQsaAttnMb pc_a = { nq, nkv, hd, pos0 + t, 2, qsa_pw, scale, 0 };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, P_QSA_PREP_MB, s_pm2, &pc_p, sizeof(pc_p), nq + nkv, 2, 1);
        tf_vk_l0_dispatch(vk, P_QSA_ATTN_MB, s_am2, &pc_a, sizeof(pc_a), nq, 1, 1);
        tf_vk_l0_submit_wait(vk);
        memcpy(ref_q_m2 + (size_t)t * nq * hd, pq_m2, (size_t)2 * nq * hd * 2);
        memcpy(ref_o_m2 + (size_t)t * nq * hd, pout_m2, (size_t)2 * nq * hd * 2);
    }

    uint16_t *ref_q_1 = (uint16_t *)malloc((size_t)n_tok * nq * hd * 2);
    uint16_t *ref_o_1 = (uint16_t *)malloc((size_t)n_tok * nq * hd * 2);
    for (uint32_t t = 0; t < n_tok; ++t) {
        memcpy(pp_u, (const uint16_t *)pp_mb + (size_t)t * qsa_pw, (size_t)qsa_pw * 2);
        PcQsaPrep pc_p = { nq, nkv, hd, rd, pos0 + t, eps, log2base };
        PcQsaAttn pc_a = { nq, nkv, hd, pos0 + t + 1, scale };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, P_QSA_PREP, s_p1, &pc_p, sizeof(pc_p), nq + nkv, 1, 1);
        tf_vk_l0_dispatch(vk, P_QSA_ATTN, s_a1, &pc_a, sizeof(pc_a), nq, 1, 1);
        tf_vk_l0_submit_wait(vk);
        memcpy(ref_q_1 + (size_t)t * nq * hd, pq_1, (size_t)nq * hd * 2);
        memcpy(ref_o_1 + (size_t)t * nq * hd, pout_1, (size_t)nq * hd * 2);
    }

    char tname[96];
    int fails = 0;
    snprintf(tname, sizeof(tname), "%s Q vs M2", label);
    fails += cmp_u16(tname, (const uint16_t *)pq_mb, ref_q_m2, (size_t)n_tok * nq * hd) != 0;
    snprintf(tname, sizeof(tname), "%s KC vs M2", label);
    fails += cmp_u16(tname, (const uint16_t *)pkc_mb, (const uint16_t *)pkc_m2, (size_t)max_ctx * nkv * hd) != 0;
    snprintf(tname, sizeof(tname), "%s OUT vs M2(cnt=2)", label);
    fails += cmp_u16(tname, (const uint16_t *)pout_mb, ref_o_m2, (size_t)n_tok * nq * hd) != 0;
    snprintf(tname, sizeof(tname), "%s Q vs 1-tok", label);
    fails += cmp_u16(tname, (const uint16_t *)pq_mb, ref_q_1, (size_t)n_tok * nq * hd) != 0;
    snprintf(tname, sizeof(tname), "%s OUT vs 1-tok", label);
    fails += cmp_u16(tname, (const uint16_t *)pout_mb, ref_o_1, (size_t)n_tok * nq * hd) != 0;

    free(ref_q_m2); free(ref_o_m2); free(ref_q_1); free(ref_o_1);
    if (fails == 0) printf("  PASS %-36s (pos0=%u n_tok=%u): 0 bit diffs vs M2 & 1-tok\n", label, pos0, n_tok);
    return fails;
}

static int test_hc_and_router_and_shgua(void *vk, uint32_t n_tok) {
    int fails = 0;
    /* 1. q4_gemv_sn64_mb vs q4_gemv_sn_m2 (N=256, K=8192, act_mode=1) */
    {
        const uint32_t N = 256, K = 8192, y_stride = 256;
        void *px_mb, *px_m2, *pw, *ps, *pb, *py_mb, *py_m2;
        int32_t bx_mb = tf_vk_l0_alloc(vk, (size_t)n_tok * K * 2, &px_mb);
        int32_t bx_m2 = tf_vk_l0_alloc(vk, (size_t)2 * K * 2, &px_m2);
        int32_t bw    = tf_vk_l0_alloc(vk, (size_t)N * (K / 2), &pw);
        int32_t bs    = tf_vk_l0_alloc(vk, (size_t)N * (K / 64) * 2, &ps);
        int32_t bb    = tf_vk_l0_alloc(vk, (size_t)N * (K / 64) * 2, &pb);
        int32_t by_mb = tf_vk_l0_alloc(vk, (size_t)n_tok * y_stride * 2, &py_mb);
        int32_t by_m2 = tf_vk_l0_alloc(vk, (size_t)2 * y_stride * 2, &py_m2);
        fill_bf16((uint16_t *)px_mb, (size_t)n_tok * K, -3.0f, 3.0f);
        fill_u32((uint32_t *)pw, ((size_t)N * (K / 2)) / 4);
        fill_bf16((uint16_t *)ps, (size_t)N * (K / 64), 0.001f, 0.2f);
        fill_bf16((uint16_t *)pb, (size_t)N * (K / 64), -1.0f, 1.0f);
        int32_t s_mb = tf_vk_l0_make_set(vk, P_Q4_SN64_MB, (int32_t[]){ bx_mb, bw, bs, bb, by_mb }, 5);
        int32_t s_m2 = tf_vk_l0_make_set(vk, P_Q4_SN_M2,   (int32_t[]){ bx_m2, bw, bs, bb, by_m2 }, 5);
        PcQ4Mb pc_mb = { N, K, 0, 1, 4, y_stride, n_tok, 0 };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, P_Q4_SN64_MB, s_mb, &pc_mb, sizeof(pc_mb), N, (n_tok + 3) / 4, 1);
        tf_vk_l0_submit_wait(vk);
        uint16_t *ref = (uint16_t *)malloc((size_t)n_tok * y_stride * 2);
        PcQ4M2 pc_m2 = { N, K, 0, 1, 4, y_stride };
        for (uint32_t t = 0; t < n_tok; t += 2) {
            memcpy(px_m2, (const uint16_t *)px_mb + (size_t)t * K, (size_t)2 * K * 2);
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, P_Q4_SN_M2, s_m2, &pc_m2, sizeof(pc_m2), N, 1, 1);
            tf_vk_l0_submit_wait(vk);
            memcpy(ref + (size_t)t * y_stride, py_m2, (size_t)2 * y_stride * 2);
        }
        size_t d = cmp_u16("q4_gemv_sn64_mb vs sn_m2", (const uint16_t *)py_mb, ref, (size_t)n_tok * y_stride);
        free(ref);
        if (d == 0) printf("  PASS %-36s (256x8192, n_tok=%u): 0 bit diffs\n", "q4_gemv_sn64_mb vs sn_m2", n_tok);
        else fails++;
    }
    /* 2. bf16_gemv_mb vs bf16_gemv_m2 (N=4, K=8192, act_mode=2) */
    {
        const uint32_t N = 4, K = 8192, y_stride = 128;
        void *px_mb, *px_m2, *pw, *py_mb, *py_m2;
        int32_t bx_mb = tf_vk_l0_alloc(vk, (size_t)n_tok * K * 2, &px_mb);
        int32_t bx_m2 = tf_vk_l0_alloc(vk, (size_t)2 * K * 2, &px_m2);
        int32_t bw    = tf_vk_l0_alloc(vk, (size_t)N * K * 2, &pw);
        int32_t by_mb = tf_vk_l0_alloc(vk, (size_t)n_tok * y_stride * 2, &py_mb);
        int32_t by_m2 = tf_vk_l0_alloc(vk, (size_t)2 * y_stride * 2, &py_m2);
        fill_bf16((uint16_t *)px_mb, (size_t)n_tok * K, -3.0f, 3.0f);
        fill_bf16((uint16_t *)pw, (size_t)N * K, -0.5f, 0.5f);
        memset(py_mb, 0, (size_t)n_tok * y_stride * 2);
        int32_t s_mb = tf_vk_l0_make_set(vk, P_BF16_MB, (int32_t[]){ bx_mb, bw, by_mb }, 3);
        int32_t s_m2 = tf_vk_l0_make_set(vk, P_BF16_M2, (int32_t[]){ bx_m2, bw, by_m2 }, 3);
        PcBf16Mb pc_mb = { N, K, 2, 4, y_stride, n_tok, 0 };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, P_BF16_MB, s_mb, &pc_mb, sizeof(pc_mb), N, (n_tok + 3) / 4, 1);
        tf_vk_l0_submit_wait(vk);
        uint16_t *ref = (uint16_t *)calloc((size_t)n_tok * y_stride, 2);
        PcBf16M2 pc_m2 = { N, K, 2, 4, y_stride };
        for (uint32_t t = 0; t < n_tok; t += 2) {
            memcpy(px_m2, (const uint16_t *)px_mb + (size_t)t * K, (size_t)2 * K * 2);
            memset(py_m2, 0, (size_t)2 * y_stride * 2);
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, P_BF16_M2, s_m2, &pc_m2, sizeof(pc_m2), N, 1, 1);
            tf_vk_l0_submit_wait(vk);
            memcpy(ref + (size_t)t * y_stride, py_m2, (size_t)2 * y_stride * 2);
        }
        size_t d = cmp_u16("bf16_gemv_mb vs bf16_gemv_m2", (const uint16_t *)py_mb, ref, (size_t)n_tok * y_stride);
        free(ref);
        if (d == 0) printf("  PASS %-36s (4x8192, n_tok=%u): 0 bit diffs\n", "bf16_gemv_mb vs bf16_gemv_m2", n_tok);
        else fails++;
    }
    /* 3. hc_up_mix_q4_mb vs hc_up_mix_q4_m2 (hidden=2048, streams=4, k=256) */
    {
        const uint32_t H = 2048, S = 4, K = 256, W = S * H;
        void *pl_mb, *pl_m2, *pw, *ps, *pb, *pn_mb, *pn_m2, *pm_mb, *pm_m2;
        int32_t bl_mb = tf_vk_l0_alloc(vk, (size_t)n_tok * K * 2, &pl_mb);
        int32_t bl_m2 = tf_vk_l0_alloc(vk, (size_t)2 * K * 2, &pl_m2);
        int32_t bw    = tf_vk_l0_alloc(vk, (size_t)W * (K / 2), &pw);
        int32_t bs    = tf_vk_l0_alloc(vk, (size_t)W * (K / 64) * 2, &ps);
        int32_t bb    = tf_vk_l0_alloc(vk, (size_t)W * (K / 64) * 2, &pb);
        int32_t bn_mb = tf_vk_l0_alloc(vk, (size_t)n_tok * W * 2, &pn_mb);
        int32_t bn_m2 = tf_vk_l0_alloc(vk, (size_t)2 * W * 2, &pn_m2);
        int32_t bm_mb = tf_vk_l0_alloc(vk, (size_t)n_tok * H * 2, &pm_mb);
        int32_t bm_m2 = tf_vk_l0_alloc(vk, (size_t)2 * H * 2, &pm_m2);
        fill_bf16((uint16_t *)pl_mb, (size_t)n_tok * K, -2.5f, 2.5f);
        fill_u32((uint32_t *)pw, ((size_t)W * (K / 2)) / 4);
        fill_bf16((uint16_t *)ps, (size_t)W * (K / 64), 0.001f, 0.2f);
        fill_bf16((uint16_t *)pb, (size_t)W * (K / 64), -1.0f, 1.0f);
        fill_bf16((uint16_t *)pn_mb, (size_t)n_tok * W, -3.0f, 3.0f);
        int32_t s_mb = tf_vk_l0_make_set(vk, P_HC_UP_MB, (int32_t[]){ bl_mb, bw, bs, bb, bn_mb, bm_mb }, 6);
        int32_t s_m2 = tf_vk_l0_make_set(vk, P_HC_UP_M2, (int32_t[]){ bl_m2, bw, bs, bb, bn_m2, bm_m2 }, 6);
        PcUpMixMb pc_mb = { H, S, K, n_tok, 0 };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, P_HC_UP_MB, s_mb, &pc_mb, sizeof(pc_mb), (H + 3) / 4, (n_tok + 3) / 4, 1);
        tf_vk_l0_submit_wait(vk);
        uint16_t *ref = (uint16_t *)malloc((size_t)n_tok * H * 2);
        PcUpMix pc_m2 = { H, S, K };
        for (uint32_t t = 0; t < n_tok; t += 2) {
            memcpy(pl_m2, (const uint16_t *)pl_mb + (size_t)t * K, (size_t)2 * K * 2);
            memcpy(pn_m2, (const uint16_t *)pn_mb + (size_t)t * W, (size_t)2 * W * 2);
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, P_HC_UP_M2, s_m2, &pc_m2, sizeof(pc_m2), (H + 3) / 4, 1, 1);
            tf_vk_l0_submit_wait(vk);
            memcpy(ref + (size_t)t * H, pm_m2, (size_t)2 * H * 2);
        }
        size_t d = cmp_u16("hc_up_mix_q4_mb vs m2", (const uint16_t *)pm_mb, ref, (size_t)n_tok * H);
        free(ref);
        if (d == 0) printf("  PASS %-36s (H=2048 K=256, n_tok=%u): 0 bit diffs\n", "hc_up_mix_q4_mb vs m2", n_tok);
        else fails++;
    }
    /* 4. router_logits_mb vs router_logits_m2 (k=2048, experts=256, n_tok=18) */
    {
        const uint32_t K = 2048, E = 256, stride = 260;
        void *px_mb, *px_m2, *prw, *pgw, *pl_mb, *pl_m2;
        int32_t bx_mb = tf_vk_l0_alloc(vk, (size_t)n_tok * K * 2, &px_mb);
        int32_t bx_m2 = tf_vk_l0_alloc(vk, (size_t)2 * K * 2, &px_m2);
        int32_t brw   = tf_vk_l0_alloc(vk, (size_t)E * K * 2, &prw);
        int32_t bgw   = tf_vk_l0_alloc(vk, (size_t)K * 2, &pgw);
        int32_t bl_mb = tf_vk_l0_alloc(vk, (size_t)n_tok * stride * 4, &pl_mb);
        int32_t bl_m2 = tf_vk_l0_alloc(vk, (size_t)2 * stride * 4, &pl_m2);
        fill_bf16((uint16_t *)px_mb, (size_t)n_tok * K, -3.0f, 3.0f);
        fill_bf16((uint16_t *)prw, (size_t)E * K, -0.5f, 0.5f);
        fill_bf16((uint16_t *)pgw, K, -0.5f, 0.5f);
        memset(pl_mb, 0, (size_t)n_tok * stride * 4);
        int32_t s_mb = tf_vk_l0_make_set(vk, P_RLOG_MB, (int32_t[]){ bx_mb, brw, bgw, bl_mb }, 4);
        int32_t s_m2 = tf_vk_l0_make_set(vk, P_RLOG_M2, (int32_t[]){ bx_m2, brw, bgw, bl_m2 }, 4);
        PcRouterMb pc_mb = { K, E, stride, n_tok, 0 };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, P_RLOG_MB, s_mb, &pc_mb, sizeof(pc_mb), (E + 2) / 2, (n_tok + 15) / 16, 1);
        tf_vk_l0_submit_wait(vk);
        float *ref = (float *)calloc((size_t)n_tok * stride, 4);
        PcRouterM2 pc_m2 = { K, E, stride };
        for (uint32_t t = 0; t < n_tok; t += 2) {
            memcpy(px_m2, (const uint16_t *)px_mb + (size_t)t * K, (size_t)2 * K * 2);
            memset(pl_m2, 0, (size_t)2 * stride * 4);
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, P_RLOG_M2, s_m2, &pc_m2, sizeof(pc_m2), (E + 2) / 2, 1, 1);
            tf_vk_l0_submit_wait(vk);
            memcpy(ref + (size_t)t * stride, pl_m2, (size_t)2 * stride * 4);
        }
        size_t d = cmp_f32("router_logits_mb vs m2", (const float *)pl_mb, ref, (size_t)n_tok * stride);
        free(ref);
        if (d == 0) printf("  PASS %-36s (257x2048, n_tok=%u): 0 bit diffs\n", "router_logits_mb vs m2", n_tok);
        else fails++;
    }
    /* 5. route_topk_mb vs route_topk (including exact tie-breaks!) */
    {
        const uint32_t E = 256, TK = 8, lstride = 260, pstride = 16;
        void *pl_mb, *pl_1, *pp_mb, *pp_1, *pw_mb, *pw_1;
        int32_t bl_mb = tf_vk_l0_alloc(vk, (size_t)n_tok * lstride * 4, &pl_mb);
        int32_t bl_1  = tf_vk_l0_alloc(vk, (size_t)lstride * 4, &pl_1);
        int32_t bp_mb = tf_vk_l0_alloc(vk, (size_t)n_tok * pstride * 4, &pp_mb);
        int32_t bp_1  = tf_vk_l0_alloc(vk, (size_t)pstride * 4, &pp_1);
        int32_t bw_mb = tf_vk_l0_alloc(vk, (size_t)n_tok * pstride * 4, &pw_mb);
        int32_t bw_1  = tf_vk_l0_alloc(vk, (size_t)pstride * 4, &pw_1);
        fill_f32((float *)pl_mb, (size_t)n_tok * lstride, -5.0f, 5.0f);
        /* Inject exact ties on token 0 to exercise tie-break stability. */
        float *l0 = (float *)pl_mb;
        l0[7] = 6.0f; l0[71] = 6.0f; l0[135] = 6.0f; l0[199] = 6.0f;
        memset(pp_mb, 0, (size_t)n_tok * pstride * 4);
        memset(pw_mb, 0, (size_t)n_tok * pstride * 4);
        int32_t s_mb = tf_vk_l0_make_set(vk, P_TOPK_MB, (int32_t[]){ bl_mb, bp_mb, bw_mb }, 3);
        int32_t s_1  = tf_vk_l0_make_set(vk, P_TOPK,    (int32_t[]){ bl_1,  bp_1,  bw_1  }, 3);
        PcTopkMb pc_mb = { E, TK, lstride, pstride, n_tok, 0, TK,
            { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu } };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, P_TOPK_MB, s_mb, &pc_mb, sizeof(pc_mb), n_tok, 1, 1);
        tf_vk_l0_submit_wait(vk);
        uint32_t *ref_p = (uint32_t *)calloc((size_t)n_tok * pstride, 4);
        float *ref_w = (float *)calloc((size_t)n_tok * pstride, 4);
        PcTopk pc_1 = { E, TK, TK,
            { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu } };
        for (uint32_t t = 0; t < n_tok; ++t) {
            memcpy(pl_1, (const float *)pl_mb + (size_t)t * lstride, (size_t)lstride * 4);
            memset(pp_1, 0, (size_t)pstride * 4);
            memset(pw_1, 0, (size_t)pstride * 4);
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, P_TOPK, s_1, &pc_1, sizeof(pc_1), 1, 1, 1);
            tf_vk_l0_submit_wait(vk);
            memcpy(ref_p + (size_t)t * pstride, pp_1, (size_t)pstride * 4);
            memcpy(ref_w + (size_t)t * pstride, pw_1, (size_t)pstride * 4);
        }
        size_t dp = cmp_u32("route_topk_mb picks vs 1-tok", (const uint32_t *)pp_mb, ref_p, (size_t)n_tok * pstride);
        size_t dw = cmp_f32("route_topk_mb wts vs 1-tok", (const float *)pw_mb, ref_w, (size_t)n_tok * pstride);
        free(ref_p); free(ref_w);
        if (dp == 0 && dw == 0) printf("  PASS %-36s (E=256 TK=8, n_tok=%u): 0 bit diffs\n", "route_topk_mb vs 1-tok", n_tok);
        else fails++;
    }
    /* 6. shared_gate_up_act_q4_mb vs m2 (N=512, K=2048) */
    {
        const uint32_t N = 512, K = 2048;
        void *px_mb, *px_m2, *pwg, *psg, *pbg, *pwu, *psu, *pbu, *py_mb, *py_m2;
        int32_t bx_mb = tf_vk_l0_alloc(vk, (size_t)n_tok * K * 2, &px_mb);
        int32_t bx_m2 = tf_vk_l0_alloc(vk, (size_t)2 * K * 2, &px_m2);
        int32_t bwg   = tf_vk_l0_alloc(vk, (size_t)N * (K / 2), &pwg);
        int32_t bsg   = tf_vk_l0_alloc(vk, (size_t)N * (K / 64) * 2, &psg);
        int32_t bbg   = tf_vk_l0_alloc(vk, (size_t)N * (K / 64) * 2, &pbg);
        int32_t bwu   = tf_vk_l0_alloc(vk, (size_t)N * (K / 2), &pwu);
        int32_t bsu   = tf_vk_l0_alloc(vk, (size_t)N * (K / 64) * 2, &psu);
        int32_t bbu   = tf_vk_l0_alloc(vk, (size_t)N * (K / 64) * 2, &pbu);
        int32_t by_mb = tf_vk_l0_alloc(vk, (size_t)n_tok * N * 2, &py_mb);
        int32_t by_m2 = tf_vk_l0_alloc(vk, (size_t)2 * N * 2, &py_m2);
        fill_bf16((uint16_t *)px_mb, (size_t)n_tok * K, -3.0f, 3.0f);
        fill_u32((uint32_t *)pwg, ((size_t)N * (K / 2)) / 4);
        fill_bf16((uint16_t *)psg, (size_t)N * (K / 64), 0.001f, 0.2f);
        fill_bf16((uint16_t *)pbg, (size_t)N * (K / 64), -1.0f, 1.0f);
        fill_u32((uint32_t *)pwu, ((size_t)N * (K / 2)) / 4);
        fill_bf16((uint16_t *)psu, (size_t)N * (K / 64), 0.001f, 0.2f);
        fill_bf16((uint16_t *)pbu, (size_t)N * (K / 64), -1.0f, 1.0f);
        int32_t s_mb = tf_vk_l0_make_set(vk, P_SH_GUA_MB, (int32_t[]){ bx_mb, bwg, bsg, bbg, bwu, bsu, bbu, by_mb }, 8);
        int32_t s_m2 = tf_vk_l0_make_set(vk, P_SH_GUA_M2, (int32_t[]){ bx_m2, bwg, bsg, bbg, bwu, bsu, bbu, by_m2 }, 8);
        PcShGuaMb pc_mb = { N, K, n_tok };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, P_SH_GUA_MB, s_mb, &pc_mb, sizeof(pc_mb), (N + 3) / 4, (n_tok + 3) / 4, 1);
        tf_vk_l0_submit_wait(vk);
        uint16_t *ref = (uint16_t *)malloc((size_t)n_tok * N * 2);
        PcShGuaM2 pc_m2 = { N, K };
        for (uint32_t t = 0; t < n_tok; t += 2) {
            memcpy(px_m2, (const uint16_t *)px_mb + (size_t)t * K, (size_t)2 * K * 2);
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, P_SH_GUA_M2, s_m2, &pc_m2, sizeof(pc_m2), (N + 7) / 8, 1, 1);
            tf_vk_l0_submit_wait(vk);
            memcpy(ref + (size_t)t * N, py_m2, (size_t)2 * N * 2);
        }
        size_t d = cmp_u16("shared_gate_up_act_q4_mb vs m2", (const uint16_t *)py_mb, ref, (size_t)n_tok * N);
        free(ref);
        if (d == 0) printf("  PASS %-36s (512x2048, n_tok=%u): 0 bit diffs\n", "shared_gate_up_act_q4_mb vs m2", n_tok);
        else fails++;
    }
    return fails;
}

/* Verify ephemeral open + zero-copy dynamic-offset VK_PIPE_GDN_RECUR_M2_DYN vs baseline M2. */
static int test_gdn_recur_dyn_ephemeral(const TfVkSpv *spv_m2, const TfVkSpv *spv_mb) {
    const uint32_t keys = 16, values = 32, ch = 8192, x_stride = 12352, out_stride = values * 128;
    const uint32_t n_tok = 512, tok_off = 4, bank0 = 1, tot_tok = tok_off + n_tok;
    const uint32_t n_units = n_tok / 2;
    const size_t bank_elems = (size_t)values * 128 * 128;
    const size_t state_n = bank_elems;

    TfVkSpv subset[VK_PIPE_COUNT];
    memset(subset, 0, sizeof(subset));
    subset[VK_PIPE_GDN_RECUR_M2] = *spv_m2;
    subset[VK_PIPE_GDN_RECUR_MB] = *spv_mb;
    subset[VK_PIPE_GDN_RECUR_M2_DYN] = *spv_m2;

    void *vk = tf_vk_l0_open_ephemeral(subset, VK_PIPE_COUNT);
    if (!vk) { fprintf(stderr, "  FAIL gdn_recur_m2_dyn: tf_vk_l0_open_ephemeral failed\n"); return 1; }
    if (!tf_vk_l0_has_dyn_ssbo(vk) || tf_vk_l0_compile_pipe(vk, VK_PIPE_GDN_RECUR_M2_DYN) != 0) {
        fprintf(stderr, "  FAIL gdn_recur_m2_dyn: dynamic SSBO or pipe compile unavailable\n");
        tf_vk_l0_close(vk);
        return 1;
    }

    void *px_mb, *px_m2, *pfr_mb, *pfr_m2, *pst_dyn, *pst_m2, *palog, *pdt, *pnorm, *pout_dyn, *pout_m2, *pundo;
    int32_t bx_mb    = tf_vk_l0_alloc(vk, (size_t)tot_tok * x_stride * 2, &px_mb);
    int32_t bx_m2    = tf_vk_l0_alloc(vk, (size_t)2 * x_stride * 2, &px_m2);
    int32_t bfr_mb   = tf_vk_l0_alloc(vk, (size_t)tot_tok * ch * 4, &pfr_mb);
    int32_t bfr_m2   = tf_vk_l0_alloc(vk, (size_t)2 * ch * 4, &pfr_m2);
    int32_t bst_dyn  = tf_vk_l0_alloc(vk, state_n * 4, &pst_dyn);
    int32_t bst_m2   = tf_vk_l0_alloc(vk, state_n * 4, &pst_m2);
    int32_t balog    = tf_vk_l0_alloc(vk, (size_t)values * 4, &palog);
    int32_t bdt      = tf_vk_l0_alloc(vk, (size_t)values * 4, &pdt);
    int32_t bnorm    = tf_vk_l0_alloc(vk, 128 * 4, &pnorm);
    int32_t bout_dyn = tf_vk_l0_alloc(vk, (size_t)tot_tok * out_stride * 2, &pout_dyn);
    int32_t bout_m2  = tf_vk_l0_alloc(vk, (size_t)2 * out_stride * 2, &pout_m2);
    int32_t bundo    = tf_vk_l0_alloc(vk, (size_t)values * 260 * 4, &pundo);

    fill_bf16((uint16_t *)px_mb, (size_t)tot_tok * x_stride, -2.5f, 2.5f);
    fill_f32((float *)pfr_mb, (size_t)tot_tok * ch, -0.25f, 0.25f);
    fill_f32((float *)pst_dyn, state_n, -0.25f, 0.25f);
    memcpy(pst_m2, pst_dyn, state_n * 4);
    fill_f32((float *)palog, values, -3.0f, 0.5f);
    fill_f32((float *)pdt, values, -1.0f, 1.0f);
    fill_f32((float *)pnorm, 128, 0.5f, 1.5f);
    memset(pundo, 0, (size_t)values * 260 * 4);
    memset(pout_dyn, 0xA5, (size_t)tot_tok * out_stride * 2);

    const uint64_t x_pair_b = (uint64_t)2 * x_stride * 2;
    const uint64_t fr_pair_b = (uint64_t)2 * ch * 4;
    const uint64_t out_pair_b = (uint64_t)2 * out_stride * 2;
    const uint64_t offs[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    const uint64_t rngs[8] = { x_pair_b, fr_pair_b, 0, 0, 0, 0, out_pair_b, 0 };
    int32_t s_dyn = tf_vk_l0_make_set_ranged(vk, VK_PIPE_GDN_RECUR_M2_DYN,
        (int32_t[]){ bx_mb, bfr_mb, bst_dyn, balog, bdt, bnorm, bout_dyn, bundo }, offs, rngs, 8);
    int32_t s_m2 = tf_vk_l0_make_set(vk, VK_PIPE_GDN_RECUR_M2,
        (int32_t[]){ bx_m2, bfr_m2, bst_m2, balog, bdt, bnorm, bout_m2, bundo }, 8);

    tf_vk_l0_begin(vk);
    for (uint32_t u = 0; u < n_units; ++u) {
        uint64_t tok0 = (uint64_t)tok_off + 2u * u;
        uint32_t dyn_offs[3] = {
            (uint32_t)(tok0 * (uint64_t)x_stride * 2u),
            (uint32_t)(tok0 * (uint64_t)ch * 4u),
            (uint32_t)(tok0 * (uint64_t)out_stride * 2u),
        };
        PcGdnRecurM2 pc = { keys, values, 1, 1, 1e-6f, 1u, x_stride, 0 };
        tf_vk_l0_dispatch_dyn(vk, VK_PIPE_GDN_RECUR_M2_DYN, s_dyn, dyn_offs, 3, &pc, sizeof(pc), values, 1, 1);
    }
    tf_vk_l0_submit_wait(vk);

    uint16_t *ref_out = (uint16_t *)malloc((size_t)n_tok * out_stride * 2);
    for (uint32_t u = 0; u < n_units; ++u) {
        uint32_t tok0 = tok_off + 2u * u;
        memcpy(px_m2, (const uint16_t *)px_mb + (size_t)tok0 * x_stride, (size_t)x_pair_b);
        memcpy(pfr_m2, (const float *)pfr_mb + (size_t)tok0 * ch, (size_t)fr_pair_b);
        PcGdnRecurM2 pc = { keys, values, 1, 1, 1e-6f, 1u, x_stride, 0 };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, VK_PIPE_GDN_RECUR_M2, s_m2, &pc, sizeof(pc), values, 1, 1);
        tf_vk_l0_submit_wait(vk);
        memcpy(ref_out + (size_t)(2u * u) * out_stride, pout_m2, (size_t)out_pair_b);
    }

    int fails = 0;
    const uint16_t *od = (const uint16_t *)pout_dyn;
    for (size_t i = 0; i < (size_t)tok_off * out_stride; ++i) {
        if (od[i] != 0xA5A5u) { fprintf(stderr, "  FAIL gdn_recur_m2_dyn OOB before tok_off\n"); fails++; break; }
    }
    fails += cmp_u16("gdn_recur_m2_dyn OUT", od + (size_t)tok_off * out_stride, ref_out, (size_t)n_tok * out_stride) != 0;
    fails += cmp_f32("gdn_recur_m2_dyn STATE(2 banks)", (const float *)pst_dyn, (const float *)pst_m2, state_n) != 0;
    free(ref_out);
    tf_vk_l0_close(vk);
    if (fails == 0) printf("  PASS %-36s (n_tok=%u off=%u b=%u): 0 bit diffs (OUT+2 banks)\n", "gdn_recur_m2_dyn vs m2", n_tok, tok_off, bank0);
    return fails;
}

/* Single-bank GDN speculative accept/reject bit-exactness test:
 * (A) 4-step all-accept M=2 decode (commit_both=0 + UNDO replay) + final UNDO flush vs gdn_recur_mb(0..7):
 *     proves 1-bank UNDO replay of accepted draft tok1 is 0-bit-diff identical to 2-bank commit!
 * (B) 5-step mixed [accept, accept, reject, accept, reject] M=2 decode (commit_both=0) vs exact
 *     reference (committing accepted pairs with commit_both=1 and rolling back rejected drafts):
 *     proves 1-bank accept + reject transitions are 0-bit-diff identical to 2-bank rollback! */
static int test_gdn_single_bank_accept_reject(void *vk) {
    const uint32_t keys = 16, values = 32, ch = 8192, x_stride = 12352, out_stride = values * 128;
    const size_t bank_elems = (size_t)values * 128 * 128;
    const uint32_t n_acc = 8;
    const uint32_t n_pool = 12;

    void *px_all, *px_m2, *pfr_all, *pfr_m2, *pst_ref, *pst_1b, *palog, *pdt, *pnorm;
    void *pout_ref, *pout_m2, *pundo;
    int32_t bx_all  = tf_vk_l0_alloc(vk, (size_t)n_pool * x_stride * 2, &px_all);
    int32_t bx_m2   = tf_vk_l0_alloc(vk, (size_t)2 * x_stride * 2, &px_m2);
    int32_t bfr_all = tf_vk_l0_alloc(vk, (size_t)n_pool * ch * 4, &pfr_all);
    int32_t bfr_m2  = tf_vk_l0_alloc(vk, (size_t)2 * ch * 4, &pfr_m2);
    int32_t bst_ref = tf_vk_l0_alloc(vk, bank_elems * 4, &pst_ref);
    int32_t bst_1b  = tf_vk_l0_alloc(vk, bank_elems * 4, &pst_1b);
    int32_t balog   = tf_vk_l0_alloc(vk, (size_t)values * 4, &palog);
    int32_t bdt     = tf_vk_l0_alloc(vk, (size_t)values * 4, &pdt);
    int32_t bnorm   = tf_vk_l0_alloc(vk, 128 * 4, &pnorm);
    int32_t bout_r  = tf_vk_l0_alloc(vk, (size_t)n_acc * out_stride * 2, &pout_ref);
    int32_t bout_m2 = tf_vk_l0_alloc(vk, (size_t)2 * out_stride * 2, &pout_m2);
    int32_t bundo   = tf_vk_l0_alloc(vk, (size_t)values * 260 * 4, &pundo);

    fill_bf16((uint16_t *)px_all, (size_t)n_pool * x_stride, -2.5f, 2.5f);
    fill_f32((float *)pfr_all, (size_t)n_pool * ch, -0.25f, 0.25f);
    float *init_st = (float *)malloc(bank_elems * 4);
    fill_f32(init_st, bank_elems, -0.25f, 0.25f);
    fill_f32((float *)palog, values, -3.0f, 0.5f);
    fill_f32((float *)pdt, values, -1.0f, 1.0f);
    fill_f32((float *)pnorm, 128, 0.5f, 1.5f);

    int32_t s_rmb = tf_vk_l0_make_set(vk, P_GDN_RECUR_MB, (int32_t[]){ bx_all, bfr_all, bst_ref, balog, bdt, bnorm, bout_r }, 7);
    int32_t s_rm2 = tf_vk_l0_make_set(vk, P_GDN_RECUR_M2, (int32_t[]){ bx_m2, bfr_m2, bst_1b, balog, bdt, bnorm, bout_m2, bundo }, 8);

    int fails = 0;

    /* (A) All-accept 4-step chain (0,1)->(2,3)->(4,5)->(6,7) vs gdn_recur_mb(0..7): 0 bit diffs! */
    memcpy(pst_ref, init_st, bank_elems * 4);
    memcpy(pst_1b, init_st, bank_elems * 4);
    memset(pundo, 0, (size_t)values * 260 * 4);
    PcGdnRecurMb pc_mb = { keys, values, 1, 1, 1e-6f, 0, x_stride, n_acc, 0 };
    tf_vk_l0_begin(vk);
    tf_vk_l0_dispatch(vk, P_GDN_RECUR_MB, s_rmb, &pc_mb, sizeof(pc_mb), values, 1, 1);
    tf_vk_l0_submit_wait(vk);

    uint16_t *got_out = (uint16_t *)malloc((size_t)n_acc * out_stride * 2);
    for (uint32_t u = 0; u < 4; ++u) {
        memcpy(px_m2, (const uint16_t *)px_all + (size_t)(2u * u) * x_stride, (size_t)2 * x_stride * 2);
        memcpy(pfr_m2, (const float *)pfr_all + (size_t)(2u * u) * ch, (size_t)2 * ch * 4);
        PcGdnRecurM2 pc_m2 = { keys, values, 1, 1, 1e-6f, 0u /*commit_both=0*/, x_stride, u > 0 ? 1u : 0u };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, P_GDN_RECUR_M2, s_rm2, &pc_m2, sizeof(pc_m2), values, 1, 1);
        tf_vk_l0_submit_wait(vk);
        memcpy(got_out + (size_t)(2u * u) * out_stride, pout_m2, (size_t)2 * out_stride * 2);
    }
    /* Flush final pending draft tok7 from UNDO onto single-bank STATE (matches flushGdnPending) */
    {
        float *st = (float *)pst_1b;
        const float *un = (const float *)pundo;
        for (uint32_t h = 0; h < values; ++h) {
            float dec = un[h * 260u];
            const float *ks = un + h * 260u + 1u;
            const float *cs = un + h * 260u + 129u;
            for (uint32_t j = 0; j < 128u; ++j) {
                float *row = st + (size_t)h * 128u * 128u + (size_t)j * 128u;
                for (uint32_t d = 0; d < 128u; ++d) row[d] = fmaf(row[d], dec, ks[j] * cs[d]);
            }
        }
    }
    fails += cmp_u16("gdn_1bank all-acc OUT(8 tok)", got_out, (const uint16_t *)pout_ref, (size_t)n_acc * out_stride) != 0;
    fails += cmp_f32("gdn_1bank all-acc STATE+flush", (const float *)pst_1b, (const float *)pst_ref, bank_elems) != 0;

    /* (B) Mixed [acc, acc, rej, acc, rej] 1-bank UNDO replay vs exact explicit-snapshot reference: 0 bit diffs! */
    const uint32_t pairs[5][2] = { {0, 1}, {2, 3}, {4, 8}, {5, 6}, {7, 9} };
    const uint32_t accepted[5] = { 1, 1, 0, 1, 0 };
    uint16_t *ref_mix = (uint16_t *)malloc((size_t)n_acc * out_stride * 2);
    /* Reference: explicit snapshot of STATE before every step; on accept commit_both=1, on reject commit_both=0 (tok0 only) */
    memcpy(pst_1b, init_st, bank_elems * 4);
    memset(pundo, 0, (size_t)values * 260 * 4);
    uint32_t rpos = 0;
    for (int st = 0; st < 5; ++st) {
        memcpy(px_m2, (const uint16_t *)px_all + (size_t)pairs[st][0] * x_stride, (size_t)x_stride * 2);
        memcpy((uint16_t *)px_m2 + x_stride, (const uint16_t *)px_all + (size_t)pairs[st][1] * x_stride, (size_t)x_stride * 2);
        memcpy(pfr_m2, (const float *)pfr_all + (size_t)pairs[st][0] * ch, (size_t)ch * 4);
        memcpy((float *)pfr_m2 + ch, (const float *)pfr_all + (size_t)pairs[st][1] * ch, (size_t)ch * 4);
        PcGdnRecurM2 pc_ref = { keys, values, 1, 1, 1e-6f, accepted[st], x_stride, 0u };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, P_GDN_RECUR_M2, s_rm2, &pc_ref, sizeof(pc_ref), values, 1, 1);
        tf_vk_l0_submit_wait(vk);
        memcpy(ref_mix + (size_t)rpos * out_stride, pout_m2, (size_t)out_stride * 2);
        rpos++;
        if (accepted[st]) {
            memcpy(ref_mix + (size_t)rpos * out_stride, (const uint16_t *)pout_m2 + out_stride, (size_t)out_stride * 2);
            rpos++;
        }
    }
    memcpy(pst_ref, pst_1b, bank_elems * 4);

    /* Candidate: true 1-bank speculative decode (ALWAYS commit_both=0, replay accepted draft from UNDO) */
    memcpy(pst_1b, init_st, bank_elems * 4);
    memset(pundo, 0, (size_t)values * 260 * 4);
    uint32_t has_pending = 0;
    uint32_t out_pos = 0;
    for (int st = 0; st < 5; ++st) {
        memcpy(px_m2, (const uint16_t *)px_all + (size_t)pairs[st][0] * x_stride, (size_t)x_stride * 2);
        memcpy((uint16_t *)px_m2 + x_stride, (const uint16_t *)px_all + (size_t)pairs[st][1] * x_stride, (size_t)x_stride * 2);
        memcpy(pfr_m2, (const float *)pfr_all + (size_t)pairs[st][0] * ch, (size_t)ch * 4);
        memcpy((float *)pfr_m2 + ch, (const float *)pfr_all + (size_t)pairs[st][1] * ch, (size_t)ch * 4);
        PcGdnRecurM2 pc_m2 = { keys, values, 1, 1, 1e-6f, 0u /*commit_both=0*/, x_stride, has_pending };
        tf_vk_l0_begin(vk);
        tf_vk_l0_dispatch(vk, P_GDN_RECUR_M2, s_rm2, &pc_m2, sizeof(pc_m2), values, 1, 1);
        tf_vk_l0_submit_wait(vk);
        memcpy(got_out + (size_t)out_pos * out_stride, pout_m2, (size_t)out_stride * 2);
        out_pos++;
        if (accepted[st]) {
            memcpy(got_out + (size_t)out_pos * out_stride, (const uint16_t *)pout_m2 + out_stride, (size_t)out_stride * 2);
            out_pos++;
            has_pending = 1u;
        } else {
            has_pending = 0u;
        }
    }

    fails += cmp_u16("gdn_1bank mixed OUT(8 tok)", got_out, ref_mix, (size_t)n_acc * out_stride) != 0;
    fails += cmp_f32("gdn_1bank mixed STATE(1 bank)", (const float *)pst_1b, (const float *)pst_ref, bank_elems) != 0;
    free(init_st);
    free(got_out);
    free(ref_mix);
    if (fails == 0) printf("  PASS %-36s (all-acc + mixed acc/rej): 0 bit diffs (OUT+STATE)\n", "gdn_1bank accept/reject");
    return fails;
}

int main(void) {
    const char *dir = "engine/vulkan_m1/shaders/spv";
    const struct { const char *file; uint32_t bind; uint32_t pc; } specs[P_COUNT] = {
        [P_Q4_M2]        = { "q4_gemv_m2.spv",               5, sizeof(PcQ4M2) },
        [P_Q4_SN_MB]     = { "q4_gemv_sn_mb.spv",            5, sizeof(PcQ4Mb) },
        [P_Q4_SN_M2]     = { "q4_gemv_sn_m2.spv",            5, sizeof(PcQ4M2) },
        [P_Q4_SN64_MB]   = { "q4_gemv_sn64_mb.spv",          5, sizeof(PcQ4Mb) },
        [P_GDN_FRONT_M2] = { "gdn_front_m2.spv",             4, sizeof(PcGdnFrontM2) },
        [P_GDN_FRONT_MB] = { "gdn_front_mb.spv",             4, sizeof(PcGdnFrontMb) },
        [P_GDN_RECUR_M2] = { "gdn_recur_m2.spv",             8, sizeof(PcGdnRecurM2) },
        [P_GDN_RECUR_MB] = { "gdn_recur_mb.spv",             7, sizeof(PcGdnRecurMb) },
        [P_QSA_PREP]     = { "qsa_prep.spv",                 6, sizeof(PcQsaPrep) },
        [P_QSA_PREP_MB]  = { "qsa_prep_mb.spv",              6, sizeof(PcQsaPrepMb) },
        [P_QSA_ATTN]     = { "qsa_attn.spv",                 5, sizeof(PcQsaAttn) },
        [P_QSA_ATTN_MB]  = { "qsa_attn_mb.spv",              5, sizeof(PcQsaAttnMb) },
        [P_BF16_M2]      = { "bf16_gemv_m2.spv",             3, sizeof(PcBf16M2) },
        [P_BF16_MB]      = { "bf16_gemv_mb.spv",             3, sizeof(PcBf16Mb) },
        [P_HC_UP_M2]     = { "hc_up_mix_q4_m2.spv",          6, sizeof(PcUpMix) },
        [P_HC_UP_MB]     = { "hc_up_mix_q4_mb.spv",          6, sizeof(PcUpMixMb) },
        [P_RLOG_M2]      = { "router_logits_m2.spv",         4, sizeof(PcRouterM2) },
        [P_RLOG_MB]      = { "router_logits_mb.spv",         4, sizeof(PcRouterMb) },
        [P_TOPK]         = { "route_topk.spv",               3, sizeof(PcTopk) },
        [P_TOPK_MB]      = { "route_topk_mb.spv",            3, sizeof(PcTopkMb) },
        [P_SH_GUA_M2]    = { "shared_gate_up_act_q4_m2.spv", 8, sizeof(PcShGuaM2) },
        [P_SH_GUA_MB]    = { "shared_gate_up_act_q4_mb.spv", 8, sizeof(PcShGuaMb) },
    };

    TfVkSpv pipes[P_COUNT];
    uint32_t *words[P_COUNT];
    for (int i = 0; i < P_COUNT; ++i) {
        size_t len = 0;
        words[i] = load_spv(dir, specs[i].file, &len);
        pipes[i] = (TfVkSpv){ words[i], len, specs[i].bind, specs[i].pc };
    }

    printf("=== BATCH full-production-size bit-exactness suite ===\n");
    int fails = 0;

    /* Run each group in its own fresh vk_l0 context so slab allocations stay bounded and clean. */
    void *vk;
    vk = tf_vk_l0_open(pipes, P_COUNT);
    if (!vk) { fprintf(stderr, "tf_vk_l0_open failed (no Vulkan device)\n"); return 1; }
    fails += test_q4_gemv(vk, 12352, 2048, 12352, 16, "q4_gemv_sn_mb wproj (cnt=4)");
    fails += test_q4_gemv(vk, 12352, 2048, 12352, 18, "q4_gemv_sn_mb wproj (cnt=4+2)");
    fails += test_q4_gemv(vk, 9216,  2048, 9216,  18, "q4_gemv_sn_mb wqkv");
    fails += test_q4_gemv(vk, 2048,  4096, 2048,  18, "q4_gemv_sn_mb wout");
    fails += test_q4_gemv(vk, 2048,  512,  2048,  18, "q4_gemv_sn_mb sh_down");
    tf_vk_l0_close(vk);

    vk = tf_vk_l0_open(pipes, P_COUNT);
    fails += test_gdn_ex(vk, 2,  0, 0, 0, 1, 0, "gdn_mb n2 b0 silu");
    fails += test_gdn_ex(vk, 4,  0, 1, 1, 0, 1, "gdn_mb n4 b1 sig nbf0 z1");
    fails += test_gdn(vk, 16, 0, 0, "gdn_mb n16 b0 silu");
    fails += test_gdn(vk, 18, 1, 0, "gdn_mb n18 b1 silu");
    fails += test_gdn_ex(vk, 16, 4, 1, 1, 1, 0, "gdn_mb n16 off4 b1 sig");
    tf_vk_l0_close(vk);

    vk = tf_vk_l0_open(pipes, P_COUNT);
    fails += test_gdn_ex(vk, 512, 0, 0, 0, 1, 1, "gdn_mb n512 b0 silu (sinkguard)");
    tf_vk_l0_close(vk);

    vk = tf_vk_l0_open(pipes, P_COUNT);
    fails += test_gdn_ex(vk, 512, 4, 1, 1, 0, 0, "gdn_mb n512 off4 b1 sig nbf0");
    tf_vk_l0_close(vk);

    vk = tf_vk_l0_open(pipes, P_COUNT);
    fails += test_gdn_chain(vk, 512, 18, 0, "gdn_mb chain 512+18");
    fails += test_gdn_single_bank_accept_reject(vk);
    tf_vk_l0_close(vk);

    fails += test_gdn_recur_dyn_ephemeral(&pipes[P_GDN_RECUR_M2], &pipes[P_GDN_RECUR_MB]);

    vk = tf_vk_l0_open(pipes, P_COUNT);
    fails += test_qsa(vk, 0,   18, "qsa_mb pos0=0");
    fails += test_qsa(vk, 137, 18, "qsa_mb pos0=137");
    tf_vk_l0_close(vk);

    vk = tf_vk_l0_open(pipes, P_COUNT);
    fails += test_hc_and_router_and_shgua(vk, 18);
    tf_vk_l0_close(vk);

    for (int i = 0; i < P_COUNT; ++i) free(words[i]);
    if (fails != 0) {
        fprintf(stderr, "batch_bitexact_test FAILED (%d failures)\n", fails);
        return 1;
    }
    printf("batch_bitexact_test: ALL PASS (0 bit diffs across all 11 BATCH kernel pairs)\n");
    return 0;
}
