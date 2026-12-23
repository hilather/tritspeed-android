/* Host Vulkan bit-exact verification test for ALL 12 fused M=2 decode shaders:
 *   1. hc_down_inj_q4_m2            vs q4_gemv_sn_m2 + bf16_gemv_m2
 *   2. gdn_fused_m2                 vs gdn_front_m2 + gdn_recur_m2 (has_pending=0/1, gate_sig=0/1, cur_bank=0/1)
 *   3. qsa_fused_m2                 vs qsa_prep_mb + qsa_attn_mb (pos0=0 and pos0=137)
 *   4. moe_combine_wb_norm_m2       vs moe_combine_shared_m2 + hc_wb_norm_m2 (n_tok=2 and n_tok=1)
 *   5. q4_gemv_wb_norm_m2           vs q4_gemv_m2 + hc_wb_norm_m2 (8 consecutive iterations; wait-free last-WG-wins)
 *   6. router_fused_m2              vs router_logits_m2 + route_topk_mb + ts_chain_plan_m2 (do_chain=0/1, hit/miss, layer=2/39, keep mask, sidecar slots 24-25)
 *   7. moe_ptq_gate_up_rot_sh_m2    vs ts_rot_bf16 + moe_ptq_gate_up_m2 + shared_gate_up_act_q4_m2 (1p/2p, W0..W3, do_shared=0/1, u_base=0/32)
 *   8. moe_ptq_down_rot_sh_m2       vs ts_rot_f32 + moe_ptq_down_m2 + q4_gemv_m2 (1p/2p, W0..W3, do_shared=0/1, u_base=0/32)
 *   9. argmax_m2                    vs CPU BF16 exact ref (normal, tie-break, NaN, n_tok=2/1, 8 iters)
 *  10. moe_sc_proj_rot_m2           vs ts_rot_bf16/ts_rot + moe_sc_proj_m2 (mode=0 & mode=1, mixed ranks 128/64/0 & 32/16/0, u_base=0/32)
 *  11. moe_ptq_gate_up_sc_rot_sh_m2 vs ts_rot_bf16 + moe_sc_proj_m2(0) + moe_ptq_gate_up_m2_sc + shared_gate_up_act_q4_m2
 *  12. moe_ptq_down_sc_rot_sh_m2    vs ts_rot_f32 + moe_sc_proj_m2(1) + moe_ptq_down_m2_sc + q4_gemv_m2
 *
 * Build & run:
 *   gcc -O2 -Iengine/vulkan_m1 tests/decode_fuse_bitexact_test.c engine/vulkan_m1/vk_layer0.c -lvulkan -lm -o /tmp/decode_fuse_test
 *   /tmp/decode_fuse_test engine/vulkan_m1/shaders/spv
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

static uint32_t rng = 0x20261222u;
static uint32_t xorshift32(void) { uint32_t x = rng; x ^= x << 13; x ^= x >> 17; x ^= x << 5; rng = x; return x; }
static float randf(float lo, float hi) { return lo + (hi - lo) * ((float)(xorshift32() & 0xFFFFFFu) / (float)0x1000000u); }
static uint16_t f32_to_bf16(float x) { uint32_t u; memcpy(&u, &x, 4); u += 0x7FFFu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }
static uint16_t f32_to_f16(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t e = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

static void fill_bf16(uint16_t *p, size_t n, float lo, float hi) {
    for (size_t i = 0; i < n; ++i) p[i] = f32_to_bf16(randf(lo, hi));
}
static void fill_f32(float *p, size_t n, float lo, float hi) {
    for (size_t i = 0; i < n; ++i) p[i] = randf(lo, hi);
}
static void fill_f16(uint16_t *p, size_t n, float lo, float hi) {
    for (size_t i = 0; i < n; ++i) p[i] = f32_to_f16(randf(lo, hi));
}
static void fill_u32(uint32_t *p, size_t n) {
    for (size_t i = 0; i < n; ++i) p[i] = xorshift32();
}

static void check_exact(const char *tag, const void *a, const void *b, size_t bytes) {
    if (memcmp(a, b, bytes) != 0) {
        const uint16_t *ha = (const uint16_t *)a, *hb = (const uint16_t *)b;
        const uint32_t *ua = (const uint32_t *)a, *ub = (const uint32_t *)b;
        size_t diffs = 0;
        for (size_t i = 0; i < bytes / 2; ++i) {
            if (ha[i] != hb[i]) {
                if (diffs < 8) {
                    fprintf(stderr, "  DIFF %s @u16[%zu]: ref=0x%04x got=0x%04x (u32[%zu]: ref=0x%08x got=0x%08x)\n",
                            tag, i, ha[i], hb[i], i / 2, ua[i / 2], ub[i / 2]);
                }
                diffs++;
            }
        }
        fprintf(stderr, "FAIL %s: %zu u16 diffs out of %zu bytes\n", tag, diffs, bytes);
        exit(1);
    }
}

/* Push constant structs matching shaders exactly */
typedef struct { uint32_t n, k, out_off, act, streams, y_stride; } PcQ8M2;
typedef struct { uint32_t n, k, act, streams, y_stride; } PcBf16M2;
typedef struct { uint32_t lr, streams, k, inj_stride, act_down, act_inj; } PcHcDownInjM2;

typedef struct { uint32_t keys, values, conv_bf16, cur_bank, x_stride; } PcGdnFrontM2;
typedef struct { uint32_t keys, values, gate_sig, norm_mid; float eps; uint32_t cur_bank, x_stride, has_pending; } PcGdnRecurM2;
typedef struct { uint32_t keys, values, conv_bf16, gate_sig, norm_mid; float eps; uint32_t cur_bank, x_stride, has_pending; } PcGdnFusedM2;

typedef struct { uint32_t nq, nkv, hd, rd, pos0, n_tok, qsa_pw; float eps, log2base; uint32_t tok_off; } PcQsaPrepMb;
typedef struct { uint32_t nq, nkv, hd, pos0, n_tok, qsa_pw; float scale; uint32_t tok_off; } PcQsaAttnMb;
typedef struct { uint32_t nq, nkv, hd, rd, pos0, qsa_pw; float eps, log2base, scale; } PcQsaFusedM2;

typedef struct { uint32_t hidden, topk, wt_stride; } PcCombM2;
typedef struct { uint32_t hidden, streams, do_wb, round_hf; float eps; uint32_t inj_stride, tok_off; } PcWbNormM2;
typedef struct { uint32_t hidden, topk, wt_stride, streams, round_hf; float eps; uint32_t inj_stride; } PcMoeCombWbNormM2;

typedef struct { uint32_t n, k, streams, round_hf; float eps; uint32_t inj_stride, done_idx; } PcQ4GemvWbNormM2;

typedef struct { uint32_t k, experts, out_stride; } PcRouterLogitsM2;
typedef struct { uint32_t experts, topk, log_stride, pick_stride, n_tok, tok_off, norm_k; uint32_t keep[8]; } PcRouteTopkMb;
typedef struct {
    uint32_t layer, slot, topk, pick_stride, D, MI, S, LR, CH, VH, NQ, NKV, NE;
    uint32_t gdn_proj_gx, qsa_qkv_gx, rot_in, rot_mid, sc_gu_gx, sc_dn_gx;
} PcChainPlanM2;
typedef struct {
    uint32_t k, experts, out_stride, topk, pick_stride, norm_k;
    uint32_t keep[8];
    uint32_t do_chain, layer, chain_slot, done_idx;
    uint32_t D_MI, S_LR, CH_VH, NQ_NKV;
    uint32_t gdn_proj_gx, qsa_qkv_gx, rot_in_mid, flags, sc_gx;
} PcRouterFusedM2;

typedef struct { uint32_t len, n; float inv_sqrt_n; } PcTsRot;
typedef struct { uint32_t n_uniq, topk, n, k; } PcTsM2;
typedef struct { uint32_t n_uniq, topk, k, other_dim, mode; } PcScProjM2;
typedef struct { uint32_t u_base, topk, k, other_dim, mode; float inv_sqrt_128; } PcScProjRotM2;
typedef struct { uint32_t n, k; } PcShGua;
typedef struct { uint32_t u_base, do_shared, topk, n, k; float inv_sqrt_128; } PcTsRotShM2;

typedef struct { uint32_t vocab; } PcArgmax;
typedef struct { uint32_t vocab, out_stride, done_base; } PcArgmaxM2;

enum {
    P_Q4_SN_M2 = 0, P_BF16_M2, P_HC_DI,
    P_GDN_F, P_GDN_R, P_GDN_FUSED,
    P_QSA_P, P_QSA_A, P_QSA_FUSED,
    P_COMB_M2, P_WBN_M2, P_COMB_WB,
    P_Q4_M2, P_Q4_WBN,
    P_RL_M2, P_RT_MB, P_CPLAN, P_RFUSED,
    P_ROT_BF16, P_TS_GU, P_SH_GUA, P_TS_GU_RS,
    P_ROT_F32, P_TS_DN, P_TS_DN_RS,
    P_AM1, P_AM2, P_AM_FUSED,
    P_SC_PROJ, P_TS_GU_SC, P_TS_DN_SC,
    P_SC_PROJ_ROT, P_TS_GU_SC_RS, P_TS_DN_SC_RS,
    P_N
};

static void run_cmd(void *vk) {
    if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "submit_wait failed\n"); exit(1); }
}

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

typedef struct {
    const char *name;
    double ref_us;
    double fused_us;
    uint32_t calls_per_step;
    int sinkguard_only; /* 0 = both, 1 = twinplane (no sc), 2 = sinkguard (with sc) */
} BenchRow;

static BenchRow g_bench[16];
static int g_nbench = 0;
static int g_do_bench = 0;

static void record_bench(const char *name, double ref_us, double fused_us, uint32_t calls, int mode) {
    if (g_nbench < 16) {
        g_bench[g_nbench++] = (BenchRow){ name, ref_us, fused_us, calls, mode };
    }
    double ratio = (ref_us > 0.0) ? (fused_us / ref_us) : 0.0;
    double delta_ms = (fused_us - ref_us) * (double)calls / 1000.0;
    printf("BENCH %-30s ref=%7.1f us  fused=%7.1f us  ratio=%5.2fx  (x%-2u/step: %+6.2f ms)\n",
           name, ref_us, fused_us, ratio, calls, delta_ms);
}

#define BENCH_PAIR(NAME, CALLS, MODE, RESET_CODE, REF_CODE, FUSED_CODE) do { \
    if (g_do_bench) { \
        const int WARM = 8, ITERS = 31; \
        double r_us[31], f_us[31]; \
        for (int _it = -WARM; _it < ITERS; ++_it) { \
            double tms[4] = {0}; \
            int swap = (_it & 1); \
            for (int _p = 0; _p < 2; ++_p) { \
                int do_fused = (_p ^ swap); \
                RESET_CODE; \
                tf_vk_l0_begin(vk); \
                tf_vk_l0_ts_reset(vk, 2); \
                tf_vk_l0_ts(vk, 0); \
                if (!do_fused) { REF_CODE; } else { FUSED_CODE; } \
                tf_vk_l0_ts(vk, 1); \
                run_cmd(vk); \
                if (tf_vk_l0_ts_read(vk, 2, tms) == 0 && _it >= 0) { \
                    if (!do_fused) r_us[_it] = tms[1] * 1000.0; \
                    else           f_us[_it] = tms[1] * 1000.0; \
                } \
            } \
        } \
        qsort(r_us, ITERS, sizeof(double), cmp_dbl); \
        qsort(f_us, ITERS, sizeof(double), cmp_dbl); \
        record_bench(NAME, r_us[ITERS / 2], f_us[ITERS / 2], CALLS, MODE); \
    } \
} while (0)

/* Fill valid packed ternary blocks (each 7 uint32s: bytes 0..25 in [0..242], bytes 26..27 = f16 scale). */
static void fill_ternary_words(uint32_t *w, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t bytes[28];
        for (int i = 0; i < 26; ++i) bytes[i] = (uint8_t)(xorshift32() % 243u);
        uint16_t sc = f32_to_f16(randf(0.01f, 0.25f));
        bytes[26] = (uint8_t)(sc & 0xFFu);
        bytes[27] = (uint8_t)(sc >> 8u);
        memcpy(w + b * 7, bytes, 28);
    }
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *spv_dir = "engine/vulkan_m1/shaders/spv";
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--bench") == 0) g_do_bench = 1;
        else spv_dir = argv[i];
    }
    const char *names[P_N] = {
        "q4_gemv_sn_m2.spv", "bf16_gemv_m2.spv", "hc_down_inj_q4_m2.spv",
        "gdn_front_m2.spv", "gdn_recur_m2.spv", "gdn_fused_m2.spv",
        "qsa_prep_mb.spv", "qsa_attn_mb.spv", "qsa_fused_m2.spv",
        "moe_combine_shared_m2.spv", "hc_wb_norm_m2.spv", "moe_combine_wb_norm_m2.spv",
        "q4_gemv_m2.spv", "q4_gemv_wb_norm_m2.spv",
        "router_logits_m2.spv", "route_topk_mb.spv", "ts_chain_plan_m2.spv", "router_fused_m2.spv",
        "ts_rot_bf16.spv", "moe_ptq_gate_up_m2.spv", "shared_gate_up_act_q4_m2.spv", "moe_ptq_gate_up_rot_sh_m2.spv",
        "ts_rot.spv", "moe_ptq_down_m2.spv", "moe_ptq_down_rot_sh_m2.spv",
        "argmax_p1.spv", "argmax_p2.spv", "argmax_m2.spv",
        "moe_sc_proj_m2.spv", "moe_ptq_gate_up_m2_sc.spv", "moe_ptq_down_m2_sc.spv",
        "moe_sc_proj_rot_m2.spv", "moe_ptq_gate_up_sc_rot_sh_m2.spv", "moe_ptq_down_sc_rot_sh_m2.spv",
    };
    uint32_t bcnt[P_N] = {
        5, 3, 7,
        4, 8, 9,
        6, 5, 6,
        3, 5, 7,
        5, 10,
        4, 3, 4, 10,
        3, 8, 8, 16,
        3, 8, 14,
        4, 4, 6,
        9, 10, 10,
        11, 15, 16,
    };
    uint32_t pcsz[P_N] = {
        sizeof(PcQ8M2), sizeof(PcBf16M2), sizeof(PcHcDownInjM2),
        sizeof(PcGdnFrontM2), sizeof(PcGdnRecurM2), sizeof(PcGdnFusedM2),
        sizeof(PcQsaPrepMb), sizeof(PcQsaAttnMb), sizeof(PcQsaFusedM2),
        sizeof(PcCombM2), sizeof(PcWbNormM2), sizeof(PcMoeCombWbNormM2),
        sizeof(PcQ8M2), sizeof(PcQ4GemvWbNormM2),
        sizeof(PcRouterLogitsM2), sizeof(PcRouteTopkMb), sizeof(PcChainPlanM2), sizeof(PcRouterFusedM2),
        sizeof(PcTsRot), sizeof(PcTsM2), sizeof(PcShGua), sizeof(PcTsRotShM2),
        sizeof(PcTsRot), sizeof(PcTsM2), sizeof(PcTsRotShM2),
        sizeof(PcArgmax), 0, sizeof(PcArgmaxM2),
        sizeof(PcScProjM2), sizeof(PcTsM2), sizeof(PcTsM2),
        sizeof(PcScProjRotM2), sizeof(PcTsRotShM2), sizeof(PcTsRotShM2),
    };
    TfVkSpv pipes[P_N];
    for (int i = 0; i < P_N; ++i) {
        size_t len;
        uint32_t *w = load_spv(spv_dir, names[i], &len);
        pipes[i] = (TfVkSpv){ w, len, bcnt[i], pcsz[i] };
    }
    void *vk = tf_vk_l0_open(pipes, P_N);
    if (!vk) { fprintf(stderr, "tf_vk_l0_open failed\n"); return 1; }

    /* Shared sync buffers */
    void *m_ss, *m_done;
    int b_ss = tf_vk_l0_alloc(vk, 8192, &m_ss);
    int b_done = tf_vk_l0_alloc(vk, 1024, &m_done);
    memset(m_done, 0, 1024);

    /* =====================================================================
     * 1. hc_down_inj_q4_m2 vs q4_gemv_sn_m2 + bf16_gemv_m2
     * ===================================================================== */
    {
        const uint32_t LR = 128, S = 4, K = 8192, INJ_S = 128;
        void *m_x, *m_w, *m_s, *m_b, *m_iw, *m_low_r, *m_inj_r, *m_low_f, *m_inj_f;
        int b_x = tf_vk_l0_alloc(vk, 2 * K * 2, &m_x);
        int b_w = tf_vk_l0_alloc(vk, LR * (K / 2), &m_w);
        int b_s = tf_vk_l0_alloc(vk, LR * (K / 64) * 2, &m_s);
        int b_b = tf_vk_l0_alloc(vk, LR * (K / 64) * 2, &m_b);
        int b_iw = tf_vk_l0_alloc(vk, S * K * 2, &m_iw);
        int b_low_r = tf_vk_l0_alloc(vk, 2 * LR * 2, &m_low_r);
        int b_inj_r = tf_vk_l0_alloc(vk, 2 * INJ_S * 2, &m_inj_r);
        int b_low_f = tf_vk_l0_alloc(vk, 2 * LR * 2, &m_low_f);
        int b_inj_f = tf_vk_l0_alloc(vk, 2 * INJ_S * 2, &m_inj_f);

        fill_bf16((uint16_t *)m_x, 2 * K, -1.5f, 1.5f);
        fill_u32((uint32_t *)m_w, (LR * (K / 2)) / 4);
        fill_f16((uint16_t *)m_s, LR * (K / 64), 0.005f, 0.1f);
        fill_f16((uint16_t *)m_b, LR * (K / 64), -0.5f, 0.5f);
        fill_bf16((uint16_t *)m_iw, S * K, -0.3f, 0.3f);
        memset(m_low_r, 0xCC, 2 * LR * 2); memset(m_low_f, 0xCC, 2 * LR * 2);
        memset(m_inj_r, 0xCC, 2 * INJ_S * 2); memset(m_inj_f, 0xCC, 2 * INJ_S * 2);

        int32_t s_dn = tf_vk_l0_make_set(vk, P_Q4_SN_M2, (int32_t[]){ b_x, b_w, b_s, b_b, b_low_r }, 5);
        int32_t s_ij = tf_vk_l0_make_set(vk, P_BF16_M2, (int32_t[]){ b_x, b_iw, b_inj_r }, 3);
        int32_t s_fu = tf_vk_l0_make_set(vk, P_HC_DI, (int32_t[]){ b_x, b_w, b_s, b_b, b_low_f, b_iw, b_inj_f }, 7);

        tf_vk_l0_begin(vk);
        PcQ8M2 pc_dn = { LR, K, 0, 1, S, LR };
        PcBf16M2 pc_ij = { S, K, 2, S, INJ_S };
        PcHcDownInjM2 pc_fu = { LR, S, K, INJ_S, 1, 2 };
        tf_vk_l0_dispatch_nb(vk, P_Q4_SN_M2, s_dn, &pc_dn, sizeof(pc_dn), LR, 1, 1);
        tf_vk_l0_dispatch_nb(vk, P_BF16_M2, s_ij, &pc_ij, sizeof(pc_ij), S, 1, 1);
        tf_vk_l0_dispatch_nb(vk, P_HC_DI, s_fu, &pc_fu, sizeof(pc_fu), LR + S, 1, 1);
        run_cmd(vk);

        check_exact("hc_down_inj_q4_m2 LOW", m_low_r, m_low_f, 2 * LR * 2);
        check_exact("hc_down_inj_q4_m2 INJ", m_inj_r, m_inj_f, 2 * INJ_S * 2);
        printf("PASS [1/12] hc_down_inj_q4_m2\n");
        BENCH_PAIR("1. hc_down_inj_q4_m2", 80, 0,
            {},
            {
                tf_vk_l0_dispatch_nb(vk, P_Q4_SN_M2, s_dn, &pc_dn, sizeof(pc_dn), LR, 1, 1);
                tf_vk_l0_dispatch_nb(vk, P_BF16_M2, s_ij, &pc_ij, sizeof(pc_ij), S, 1, 1);
                tf_vk_l0_barrier(vk);
            },
            {
                tf_vk_l0_dispatch(vk, P_HC_DI, s_fu, &pc_fu, sizeof(pc_fu), LR + S, 1, 1);
            });
    }

    /* =====================================================================
     * 2. gdn_fused_m2 vs gdn_front_m2 + gdn_recur_m2
     * ===================================================================== */
    {
        const uint32_t KEYS = 16, VH = 32, KW = KEYS * 128, VW = VH * 128, CH = 2 * KW + VW;
        const uint32_t X_STRIDE = CH + VW + 2 * VH;
        const size_t conv_bytes = 2 * 3 * (size_t)CH * 2;
        const size_t state_bytes = 2 * (size_t)VH * 128 * 128 * 4;
        const size_t undo_bytes = (size_t)VH * 260 * 4;
        void *m_x, *m_cw, *m_alog, *m_dt, *m_gn, *m_mid;
        void *m_conv_r, *m_st_r, *m_un_r, *m_y_r;
        void *m_conv_f, *m_st_f, *m_un_f, *m_y_f;
        int b_x = tf_vk_l0_alloc(vk, 2 * X_STRIDE * 2, &m_x);
        int b_cw = tf_vk_l0_alloc(vk, CH * 4 * 4, &m_cw);
        int b_alog = tf_vk_l0_alloc(vk, VH * 4, &m_alog);
        int b_dt = tf_vk_l0_alloc(vk, VH * 4, &m_dt);
        int b_gn = tf_vk_l0_alloc(vk, 128 * 4, &m_gn);
        int b_mid = tf_vk_l0_alloc(vk, 2 * CH * 4, &m_mid);
        int b_conv_r = tf_vk_l0_alloc(vk, conv_bytes, &m_conv_r);
        int b_st_r = tf_vk_l0_alloc(vk, state_bytes, &m_st_r);
        int b_un_r = tf_vk_l0_alloc(vk, undo_bytes, &m_un_r);
        int b_y_r = tf_vk_l0_alloc(vk, 2 * VW * 2, &m_y_r);
        int b_conv_f = tf_vk_l0_alloc(vk, conv_bytes, &m_conv_f);
        int b_st_f = tf_vk_l0_alloc(vk, state_bytes, &m_st_f);
        int b_un_f = tf_vk_l0_alloc(vk, undo_bytes, &m_un_f);
        int b_y_f = tf_vk_l0_alloc(vk, 2 * VW * 2, &m_y_f);

        fill_bf16((uint16_t *)m_x, 2 * X_STRIDE, -1.0f, 1.0f);
        fill_f32((float *)m_cw, CH * 4, -0.5f, 0.5f);
        fill_f32((float *)m_alog, VH, -2.0f, 0.5f);
        fill_f32((float *)m_dt, VH, -1.0f, 1.0f);
        fill_f32((float *)m_gn, 128, 0.5f, 1.5f);

        int32_t s_gf = tf_vk_l0_make_set(vk, P_GDN_F, (int32_t[]){ b_x, b_conv_r, b_cw, b_mid }, 4);
        int32_t s_gr = tf_vk_l0_make_set(vk, P_GDN_R, (int32_t[]){ b_x, b_mid, b_st_r, b_alog, b_dt, b_gn, b_y_r, b_un_r }, 8);
        int32_t s_fu = tf_vk_l0_make_set(vk, P_GDN_FUSED, (int32_t[]){ b_x, b_conv_f, b_cw, b_st_f, b_alog, b_dt, b_gn, b_y_f, b_un_f }, 9);

        for (uint32_t cfg = 0; cfg < 8; ++cfg) {
            uint32_t has_p = cfg & 1u, gsig = (cfg >> 1u) & 1u, bank = (cfg >> 2u) & 1u;
            fill_bf16((uint16_t *)m_conv_r, conv_bytes / 2, -1.0f, 1.0f);
            fill_f32((float *)m_st_r, state_bytes / 4, -0.5f, 0.5f);
            fill_f32((float *)m_un_r, undo_bytes / 4, -0.2f, 0.2f);
            memcpy(m_conv_f, m_conv_r, conv_bytes);
            memcpy(m_st_f, m_st_r, state_bytes);
            memcpy(m_un_f, m_un_r, undo_bytes);

            tf_vk_l0_begin(vk);
            PcGdnFrontM2 pc_gf = { KEYS, VH, 1, bank, X_STRIDE };
            PcGdnRecurM2 pc_gr = { KEYS, VH, gsig, 1, 1e-6f, bank, X_STRIDE, has_p };
            PcGdnFusedM2 pc_fu = { KEYS, VH, 1, gsig, 1, 1e-6f, bank, X_STRIDE, has_p };
            tf_vk_l0_dispatch(vk, P_GDN_F, s_gf, &pc_gf, sizeof(pc_gf), CH / 128, 1, 1);
            tf_vk_l0_dispatch(vk, P_GDN_R, s_gr, &pc_gr, sizeof(pc_gr), VH, 1, 1);
            tf_vk_l0_dispatch(vk, P_GDN_FUSED, s_fu, &pc_fu, sizeof(pc_fu), KEYS, 1, 1);
            run_cmd(vk);

            check_exact("gdn_fused_m2 Y", m_y_r, m_y_f, 2 * VW * 2);
            check_exact("gdn_fused_m2 CONV", m_conv_r, m_conv_f, conv_bytes);
            check_exact("gdn_fused_m2 STATE", m_st_r, m_st_f, state_bytes);
            check_exact("gdn_fused_m2 UNDO", m_un_r, m_un_f, undo_bytes);
        }
        printf("PASS [2/12] gdn_fused_m2 (all 8 bank/pending/gate configs)\n");
        {
            PcGdnFrontM2 pc_gf = { KEYS, VH, 1, 0, X_STRIDE };
            PcGdnRecurM2 pc_gr = { KEYS, VH, 1, 1, 1e-6f, 0, X_STRIDE, 0 };
            PcGdnFusedM2 pc_fu = { KEYS, VH, 1, 1, 1, 1e-6f, 0, X_STRIDE, 0 };
            BENCH_PAIR("2. gdn_fused_m2", 30, 0,
                {},
                {
                    tf_vk_l0_dispatch(vk, P_GDN_F, s_gf, &pc_gf, sizeof(pc_gf), CH / 128, 1, 1);
                    tf_vk_l0_dispatch(vk, P_GDN_R, s_gr, &pc_gr, sizeof(pc_gr), VH, 1, 1);
                },
                {
                    tf_vk_l0_dispatch(vk, P_GDN_FUSED, s_fu, &pc_fu, sizeof(pc_fu), KEYS, 1, 1);
                });
        }
    }

    /* =====================================================================
     * 3. qsa_fused_m2 vs qsa_prep_mb + qsa_attn_mb
     * ===================================================================== */
    {
        const uint32_t NQ = 16, NKV = 2, HD = 256, RD = 64;
        const uint32_t QSA_PW = NQ * 2 * HD + 2 * NKV * HD;
        const uint32_t MAX_CTX = 2048;
        const size_t kv_bytes = (size_t)MAX_CTX * NKV * HD * 2;
        void *m_in, *m_qn, *m_kn, *m_q, *m_kc_r, *m_vc_r, *m_o_r, *m_kc_f, *m_vc_f, *m_o_f;
        int b_in = tf_vk_l0_alloc(vk, 2 * QSA_PW * 2, &m_in);
        int b_qn = tf_vk_l0_alloc(vk, HD * 4, &m_qn);
        int b_kn = tf_vk_l0_alloc(vk, HD * 4, &m_kn);
        int b_q = tf_vk_l0_alloc(vk, 2 * NQ * HD * 2, &m_q);
        int b_kc_r = tf_vk_l0_alloc(vk, kv_bytes, &m_kc_r);
        int b_vc_r = tf_vk_l0_alloc(vk, kv_bytes, &m_vc_r);
        int b_o_r = tf_vk_l0_alloc(vk, 2 * NQ * HD * 2, &m_o_r);
        int b_kc_f = tf_vk_l0_alloc(vk, kv_bytes, &m_kc_f);
        int b_vc_f = tf_vk_l0_alloc(vk, kv_bytes, &m_vc_f);
        int b_o_f = tf_vk_l0_alloc(vk, 2 * NQ * HD * 2, &m_o_f);

        fill_bf16((uint16_t *)m_in, 2 * QSA_PW, -1.5f, 1.5f);
        fill_f32((float *)m_qn, HD, 0.5f, 1.5f);
        fill_f32((float *)m_kn, HD, 0.5f, 1.5f);
        fill_bf16((uint16_t *)m_kc_r, kv_bytes / 2, -1.0f, 1.0f);
        fill_bf16((uint16_t *)m_vc_r, kv_bytes / 2, -1.0f, 1.0f);
        memcpy(m_kc_f, m_kc_r, kv_bytes);
        memcpy(m_vc_f, m_vc_r, kv_bytes);

        int32_t s_qp = tf_vk_l0_make_set(vk, P_QSA_P, (int32_t[]){ b_in, b_qn, b_kn, b_q, b_kc_r, b_vc_r }, 6);
        int32_t s_qa = tf_vk_l0_make_set(vk, P_QSA_A, (int32_t[]){ b_q, b_in, b_kc_r, b_vc_r, b_o_r }, 5);
        int32_t s_fu = tf_vk_l0_make_set(vk, P_QSA_FUSED, (int32_t[]){ b_in, b_qn, b_kn, b_kc_f, b_vc_f, b_o_f }, 6);

        uint32_t positions[3] = { 0, 1, 137 };
        for (int pi = 0; pi < 3; ++pi) {
            uint32_t pos0 = positions[pi];
            float sc = 1.0f / sqrtf((float)HD);
            float l2b = (float)log2(1e7);
            tf_vk_l0_begin(vk);
            PcQsaPrepMb pc_p = { NQ, NKV, HD, RD, pos0, 2, QSA_PW, 1e-6f, l2b, 0 };
            PcQsaAttnMb pc_a = { NQ, NKV, HD, pos0, 2, QSA_PW, sc, 0 };
            PcQsaFusedM2 pc_f = { NQ, NKV, HD, RD, pos0, QSA_PW, 1e-6f, l2b, sc };
            tf_vk_l0_dispatch(vk, P_QSA_P, s_qp, &pc_p, sizeof(pc_p), NQ + NKV, 2, 1);
            tf_vk_l0_dispatch(vk, P_QSA_A, s_qa, &pc_a, sizeof(pc_a), NQ, 1, 1);
            tf_vk_l0_dispatch(vk, P_QSA_FUSED, s_fu, &pc_f, sizeof(pc_f), NQ, 1, 1);
            run_cmd(vk);

            check_exact("qsa_fused_m2 OUT", m_o_r, m_o_f, 2 * NQ * HD * 2);
            check_exact("qsa_fused_m2 KC", m_kc_r, m_kc_f, kv_bytes);
            check_exact("qsa_fused_m2 VC", m_vc_r, m_vc_f, kv_bytes);
        }
        printf("PASS [3/12] qsa_fused_m2 (pos0=0, 1, 137)\n");
        {
            uint32_t pos0 = 200;
            float sc = 1.0f / sqrtf((float)HD);
            float l2b = (float)log2(1e7);
            PcQsaPrepMb pc_p = { NQ, NKV, HD, RD, pos0, 2, QSA_PW, 1e-6f, l2b, 0 };
            PcQsaAttnMb pc_a = { NQ, NKV, HD, pos0, 2, QSA_PW, sc, 0 };
            PcQsaFusedM2 pc_f = { NQ, NKV, HD, RD, pos0, QSA_PW, 1e-6f, l2b, sc };
            BENCH_PAIR("3a. qsa_fused_m2 (ctx=200)", 10, 0,
                {},
                {
                    tf_vk_l0_dispatch(vk, P_QSA_P, s_qp, &pc_p, sizeof(pc_p), NQ + NKV, 2, 1);
                    tf_vk_l0_dispatch(vk, P_QSA_A, s_qa, &pc_a, sizeof(pc_a), NQ, 1, 1);
                },
                {
                    tf_vk_l0_dispatch(vk, P_QSA_FUSED, s_fu, &pc_f, sizeof(pc_f), NQ, 1, 1);
                });
            pos0 = 1500;
            pc_p.pos0 = pos0; pc_a.pos0 = pos0; pc_f.pos0 = pos0;
            BENCH_PAIR("3b. qsa_fused_m2 (ctx=1500)", 10, 3,
                {},
                {
                    tf_vk_l0_dispatch(vk, P_QSA_P, s_qp, &pc_p, sizeof(pc_p), NQ + NKV, 2, 1);
                    tf_vk_l0_dispatch(vk, P_QSA_A, s_qa, &pc_a, sizeof(pc_a), NQ, 1, 1);
                },
                {
                    tf_vk_l0_dispatch(vk, P_QSA_FUSED, s_fu, &pc_f, sizeof(pc_f), NQ, 1, 1);
                });
        }
    }

    /* =====================================================================
     * 4. moe_combine_wb_norm_m2 vs moe_combine_shared_m2 + hc_wb_norm_m2
     * ===================================================================== */
    {
        const uint32_t D = 2048, S = 4, W = D * S, TK = 8, WT_S = 64, INJ_S = 128;
        void *m_ys, *m_wts, *m_sh, *m_inj, *m_nw;
        void *m_h_r, *m_n_r, *m_sh_r, *m_h_f, *m_n_f;
        int b_ys = tf_vk_l0_alloc(vk, 2 * TK * D * 2, &m_ys);
        int b_wts = tf_vk_l0_alloc(vk, 2 * WT_S * 4, &m_wts);
        int b_sh_r = tf_vk_l0_alloc(vk, 2 * D * 2, &m_sh_r);
        int b_sh = tf_vk_l0_alloc(vk, 2 * D * 2, &m_sh);
        int b_inj = tf_vk_l0_alloc(vk, 2 * INJ_S * 2, &m_inj);
        int b_nw = tf_vk_l0_alloc(vk, W * 4, &m_nw);
        int b_h_r = tf_vk_l0_alloc(vk, 2 * W * 2, &m_h_r);
        int b_n_r = tf_vk_l0_alloc(vk, 2 * W * 2, &m_n_r);
        int b_h_f = tf_vk_l0_alloc(vk, 2 * W * 2, &m_h_f);
        int b_n_f = tf_vk_l0_alloc(vk, 2 * W * 2, &m_n_f);

        fill_bf16((uint16_t *)m_ys, 2 * TK * D, -1.0f, 1.0f);
        fill_f32((float *)m_wts, 2 * WT_S, 0.01f, 0.3f);
        fill_bf16((uint16_t *)m_sh, 2 * D, -1.0f, 1.0f);
        fill_bf16((uint16_t *)m_inj, 2 * INJ_S, -0.5f, 0.5f);
        fill_f32((float *)m_nw, W, 0.5f, 1.5f);

        int32_t s_cb = tf_vk_l0_make_set(vk, P_COMB_M2, (int32_t[]){ b_ys, b_wts, b_sh_r }, 3);
        int32_t s_wn = tf_vk_l0_make_set(vk, P_WBN_M2, (int32_t[]){ b_h_r, b_sh_r, b_inj, b_nw, b_n_r }, 5);
        int32_t s_fu = tf_vk_l0_make_set(vk, P_COMB_WB, (int32_t[]){ b_ys, b_wts, b_sh, b_h_f, b_inj, b_nw, b_n_f }, 7);

        for (uint32_t ntok = 1; ntok <= 2; ++ntok) {
            fill_bf16((uint16_t *)m_h_r, 2 * W, -2.0f, 2.0f);
            memcpy(m_h_f, m_h_r, 2 * W * 2);
            memcpy(m_sh_r, m_sh, 2 * D * 2);
            memset(m_n_r, 0xAA, 2 * W * 2); memset(m_n_f, 0xAA, 2 * W * 2);

            tf_vk_l0_begin(vk);
            PcCombM2 pc_cb = { D, TK, WT_S };
            PcWbNormM2 pc_wn = { D, S, 1, 1, 1e-6f, INJ_S, 0 };
            PcMoeCombWbNormM2 pc_fu = { D, TK, WT_S, S, 1, 1e-6f, INJ_S };
            tf_vk_l0_dispatch(vk, P_COMB_M2, s_cb, &pc_cb, sizeof(pc_cb), D / 128, ntok, 1);
            tf_vk_l0_dispatch(vk, P_WBN_M2, s_wn, &pc_wn, sizeof(pc_wn), S, ntok, 1);
            tf_vk_l0_dispatch(vk, P_COMB_WB, s_fu, &pc_fu, sizeof(pc_fu), ntok, 1, 1);
            run_cmd(vk);

            check_exact("moe_combine_wb_norm_m2 H", m_h_r, m_h_f, ntok * W * 2);
            check_exact("moe_combine_wb_norm_m2 NORMED", m_n_r, m_n_f, ntok * W * 2);
        }
        printf("PASS [4/12] moe_combine_wb_norm_m2 (n_tok=1, 2)\n");
        {
            PcCombM2 pc_cb = { D, TK, WT_S };
            PcWbNormM2 pc_wn = { D, S, 1, 1, 1e-6f, INJ_S, 0 };
            PcMoeCombWbNormM2 pc_fu = { D, TK, WT_S, S, 1, 1e-6f, INJ_S };
            BENCH_PAIR("4. moe_combine_wb_norm_m2", 40, 0,
                {},
                {
                    tf_vk_l0_dispatch(vk, P_COMB_M2, s_cb, &pc_cb, sizeof(pc_cb), D / 128, 2, 1);
                    tf_vk_l0_dispatch(vk, P_WBN_M2, s_wn, &pc_wn, sizeof(pc_wn), S, 2, 1);
                },
                {
                    tf_vk_l0_dispatch(vk, P_COMB_WB, s_fu, &pc_fu, sizeof(pc_fu), 2, 1, 1);
                });
        }
    }

    /* =====================================================================
     * 5. q4_gemv_wb_norm_m2 vs q4_gemv_m2 + hc_wb_norm_m2 (8 iters)
     * ===================================================================== */
    {
        const uint32_t N = 2048, K = 4096, S = 4, W = N * S, INJ_S = 128;
        void *m_x, *m_w, *m_s, *m_b, *m_inj, *m_nw;
        void *m_br_r, *m_h_r, *m_n_r, *m_h_f, *m_n_f;
        int b_x = tf_vk_l0_alloc(vk, 2 * K * 2, &m_x);
        int b_w = tf_vk_l0_alloc(vk, N * (K / 2), &m_w);
        int b_s = tf_vk_l0_alloc(vk, N * (K / 64) * 2, &m_s);
        int b_b = tf_vk_l0_alloc(vk, N * (K / 64) * 2, &m_b);
        int b_inj = tf_vk_l0_alloc(vk, 2 * INJ_S * 2, &m_inj);
        int b_nw = tf_vk_l0_alloc(vk, W * 4, &m_nw);
        int b_br_r = tf_vk_l0_alloc(vk, 2 * N * 2, &m_br_r);
        int b_h_r = tf_vk_l0_alloc(vk, 2 * W * 2, &m_h_r);
        int b_n_r = tf_vk_l0_alloc(vk, 2 * W * 2, &m_n_r);
        int b_h_f = tf_vk_l0_alloc(vk, 2 * W * 2, &m_h_f);
        int b_n_f = tf_vk_l0_alloc(vk, 2 * W * 2, &m_n_f);

        fill_u32((uint32_t *)m_w, (N * (K / 2)) / 4);
        fill_f16((uint16_t *)m_s, N * (K / 64), 0.005f, 0.1f);
        fill_f16((uint16_t *)m_b, N * (K / 64), -0.5f, 0.5f);
        fill_bf16((uint16_t *)m_inj, 2 * INJ_S, -0.5f, 0.5f);
        fill_f32((float *)m_nw, W, 0.5f, 1.5f);

        int32_t s_q4 = tf_vk_l0_make_set(vk, P_Q4_M2, (int32_t[]){ b_x, b_w, b_s, b_b, b_br_r }, 5);
        int32_t s_wn = tf_vk_l0_make_set(vk, P_WBN_M2, (int32_t[]){ b_h_r, b_br_r, b_inj, b_nw, b_n_r }, 5);
        int32_t s_fu = tf_vk_l0_make_set(vk, P_Q4_WBN, (int32_t[]){ b_x, b_w, b_s, b_b, b_h_f, b_inj, b_nw, b_n_f, b_ss, b_done }, 10);

        for (int it = 0; it < 8; ++it) {
            fill_bf16((uint16_t *)m_x, 2 * K, -1.5f, 1.5f);
            fill_bf16((uint16_t *)m_h_r, 2 * W, -2.0f, 2.0f);
            memcpy(m_h_f, m_h_r, 2 * W * 2);

            tf_vk_l0_begin(vk);
            PcQ8M2 pc_q4 = { N, K, 0, 0, S, N };
            PcWbNormM2 pc_wn = { N, S, 1, 1, 1e-6f, INJ_S, 0 };
            PcQ4GemvWbNormM2 pc_fu = { N, K, S, 1, 1e-6f, INJ_S, 7 };
            tf_vk_l0_dispatch(vk, P_Q4_M2, s_q4, &pc_q4, sizeof(pc_q4), (N + 7) / 8, 1, 1);
            tf_vk_l0_dispatch(vk, P_WBN_M2, s_wn, &pc_wn, sizeof(pc_wn), S, 2, 1);
            tf_vk_l0_dispatch(vk, P_Q4_WBN, s_fu, &pc_fu, sizeof(pc_fu), (N + 7) / 8, 1, 1);
            run_cmd(vk);

            check_exact("q4_gemv_wb_norm_m2 H", m_h_r, m_h_f, 2 * W * 2);
            check_exact("q4_gemv_wb_norm_m2 NORMED", m_n_r, m_n_f, 2 * W * 2);
            if (((uint32_t *)m_done)[7] != 0) { fprintf(stderr, "FAIL q4_gemv_wb_norm_m2 DONE not reset!\n"); exit(1); }
        }
        printf("PASS [5/12] q4_gemv_wb_norm_m2 (8 iters, last-WG-wins exact)\n");
        {
            PcQ8M2 pc_q4 = { N, K, 0, 0, S, N };
            PcWbNormM2 pc_wn = { N, S, 1, 1, 1e-6f, INJ_S, 0 };
            PcQ4GemvWbNormM2 pc_fu = { N, K, S, 1, 1e-6f, INJ_S, 7 };
            BENCH_PAIR("5. q4_gemv_wb_norm_m2", 40, 0,
                {},
                {
                    tf_vk_l0_dispatch(vk, P_Q4_M2, s_q4, &pc_q4, sizeof(pc_q4), (N + 7) / 8, 1, 1);
                    tf_vk_l0_dispatch(vk, P_WBN_M2, s_wn, &pc_wn, sizeof(pc_wn), S, 2, 1);
                },
                {
                    tf_vk_l0_dispatch(vk, P_Q4_WBN, s_fu, &pc_fu, sizeof(pc_fu), (N + 7) / 8, 1, 1);
                });
        }
    }

    /* =====================================================================
     * 6. router_fused_m2 vs router_logits_m2 + route_topk_mb + ts_chain_plan_m2
     * ===================================================================== */
    {
        const uint32_t D = 2048, NE = 256, TK = 8, RLOG_S = 320, PICK_S = 64;
        void *m_x, *m_wr, *m_wg, *m_k2s;
        void *m_rl_r, *m_pk_r, *m_wt_r, *m_un_r, *m_in_r;
        void *m_rl_f, *m_pk_f, *m_wt_f, *m_un_f, *m_in_f;
        int b_x = tf_vk_l0_alloc(vk, 2 * D * 2, &m_x);
        int b_wr = tf_vk_l0_alloc(vk, NE * D * 2, &m_wr);
        int b_wg = tf_vk_l0_alloc(vk, D * 2, &m_wg);
        int b_k2s = tf_vk_l0_alloc(vk, 41 * 256 * 4, &m_k2s);
        int b_rl_r = tf_vk_l0_alloc(vk, 2 * RLOG_S * 4, &m_rl_r);
        int b_pk_r = tf_vk_l0_alloc(vk, 2 * PICK_S * 4, &m_pk_r);
        int b_wt_r = tf_vk_l0_alloc(vk, 2 * PICK_S * 4, &m_wt_r);
        int b_un_r = tf_vk_l0_alloc(vk, 16 * 16 * 16, &m_un_r);
        int b_in_r = tf_vk_l0_alloc(vk, 16 * 512, &m_in_r);
        int b_rl_f = tf_vk_l0_alloc(vk, 2 * RLOG_S * 4, &m_rl_f);
        int b_pk_f = tf_vk_l0_alloc(vk, 2 * PICK_S * 4, &m_pk_f);
        int b_wt_f = tf_vk_l0_alloc(vk, 2 * PICK_S * 4, &m_wt_f);
        int b_un_f = tf_vk_l0_alloc(vk, 16 * 16 * 16, &m_un_f);
        int b_in_f = tf_vk_l0_alloc(vk, 16 * 512, &m_in_f);

        fill_bf16((uint16_t *)m_wr, NE * D, -0.3f, 0.3f);
        fill_bf16((uint16_t *)m_wg, D, -0.3f, 0.3f);
        int32_t *k2s = (int32_t *)m_k2s;
        for (uint32_t i = 0; i < 41 * 256; ++i) k2s[i] = (int32_t)(i % 4096);

        int32_t s_rl = tf_vk_l0_make_set(vk, P_RL_M2, (int32_t[]){ b_x, b_wr, b_wg, b_rl_r }, 4);
        int32_t s_rt = tf_vk_l0_make_set(vk, P_RT_MB, (int32_t[]){ b_rl_r, b_pk_r, b_wt_r }, 3);
        int32_t s_cp = tf_vk_l0_make_set(vk, P_CPLAN, (int32_t[]){ b_pk_r, b_k2s, b_un_r, b_in_r }, 4);
        int32_t s_rf = tf_vk_l0_make_set(vk, P_RFUSED, (int32_t[]){ b_x, b_wr, b_wg, b_rl_f, b_pk_f, b_wt_f, b_k2s, b_un_f, b_in_f, b_done }, 10);

        for (int it = 0; it < 8; ++it) {
            fill_bf16((uint16_t *)m_x, 2 * D, -1.5f, 1.5f);
            memset(m_un_r, 0, 16 * 256); memset(m_un_f, 0, 16 * 256);
            memset(m_in_r, 0, 16 * 512); memset(m_in_f, 0, 16 * 512);
            uint32_t layer = (it == 5) ? 39u : 2u;
            uint32_t cslot = (uint32_t)(it % 4);
            /* For slot > 0, mark previous slot ok=1 in both ref and fused IND buffers */
            if (cslot > 0) {
                ((uint32_t *)m_in_r)[(cslot - 1) * 128 + 76] = 1;
                ((uint32_t *)m_in_f)[(cslot - 1) * 128 + 76] = 1;
            }
            /* Test keep mask on it == 3 */
            uint32_t keep[8];
            for (int w = 0; w < 8; ++w) keep[w] = (it == 3 && w == 2) ? 0x55AA55AAu : 0xFFFFFFFFu;
            /* Test miss abort on it == 6 */
            if (it == 6) {
                for (uint32_t e = 0; e < 256; ++e) k2s[layer * 256 + e] = (e % 3 == 0) ? -1 : (int32_t)e;
            } else {
                for (uint32_t e = 0; e < 256; ++e) k2s[layer * 256 + e] = (int32_t)(layer * 256 + e);
            }
            uint32_t do_ch = (it == 0) ? 0u : 1u;

            tf_vk_l0_begin(vk);
            PcRouterLogitsM2 pc_rl = { D, NE, RLOG_S };
            PcRouteTopkMb pc_rt = { NE, TK, RLOG_S, PICK_S, 2, 0, 1, {0} };
            memcpy(pc_rt.keep, keep, sizeof(keep));
            uint32_t sc_gu_gx = (it % 2 == 1) ? 4u : 0u;
            uint32_t sc_dn_gx = (it % 2 == 1) ? 16u : 0u;
            PcChainPlanM2 pc_cp = { layer, cslot, TK, PICK_S, 2048, 512, 4, 128, 8192, 32, 16, 2, 256, 1544, (layer == 39 ? 31040 : 1152), 128, 128, sc_gu_gx, sc_dn_gx };
            PcRouterFusedM2 pc_rf = {
                D, NE, RLOG_S, TK, PICK_S, 1, {0},
                do_ch, layer, cslot, 40 + layer,
                (2048u << 16) | 512u, (4u << 16) | 128u, (8192u << 16) | 32u, (16u << 16) | 2u,
                1544u, (layer == 39 ? 31040u : 1152u), (128u << 16) | 128u, 0u,
                (sc_gu_gx << 16) | sc_dn_gx
            };
            memcpy(pc_rf.keep, keep, sizeof(keep));
            tf_vk_l0_dispatch(vk, P_RL_M2, s_rl, &pc_rl, sizeof(pc_rl), (NE + 2) / 2, 1, 1);
            tf_vk_l0_dispatch(vk, P_RT_MB, s_rt, &pc_rt, sizeof(pc_rt), 2, 1, 1);
            if (do_ch) tf_vk_l0_dispatch(vk, P_CPLAN, s_cp, &pc_cp, sizeof(pc_cp), 1, 1, 1);
            tf_vk_l0_dispatch(vk, P_RFUSED, s_rf, &pc_rf, sizeof(pc_rf), (NE + 2) / 2, 1, 1);
            run_cmd(vk);

            check_exact("router_fused_m2 LOGS[0]", m_rl_r, m_rl_f, (NE + 1) * 4);
            check_exact("router_fused_m2 LOGS[1]", (uint32_t *)m_rl_r + RLOG_S, (uint32_t *)m_rl_f + RLOG_S, (NE + 1) * 4);
            check_exact("router_fused_m2 PICKS[0]", m_pk_r, m_pk_f, TK * 4);
            check_exact("router_fused_m2 PICKS[1]", (uint32_t *)m_pk_r + PICK_S, (uint32_t *)m_pk_f + PICK_S, TK * 4);
            check_exact("router_fused_m2 WTS[0]", m_wt_r, m_wt_f, (TK + 1) * 4);
            check_exact("router_fused_m2 WTS[1]", (uint32_t *)m_wt_r + PICK_S, (uint32_t *)m_wt_f + PICK_S, (TK + 1) * 4);
            if (do_ch) {
                uint32_t *ir = (uint32_t *)m_in_r + cslot * 128;
                uint32_t *if_ = (uint32_t *)m_in_f + cslot * 128;
                check_exact("router_fused_m2 IND", ir, if_, 128 * 4);
                check_exact("router_fused_m2 UNION", (uint32_t *)m_un_r + cslot * 64, (uint32_t *)m_un_f + cslot * 64, 16 * 16);
            }
            if (((uint32_t *)m_done)[40 + layer] != 0) { fprintf(stderr, "FAIL router_fused_m2 DONE not reset!\n"); exit(1); }
        }
        /* Also verify fused flags on layer 2 vs layer 39 (slot 8 must NOT add S on layer 39!) */
        for (int fl = 0; fl < 2; ++fl) {
            uint32_t layer = (fl == 0) ? 2u : 39u;
            for (uint32_t e = 0; e < 256; ++e) k2s[layer * 256 + e] = (int32_t)e;
            memset(m_in_f, 0, 512);
            PcRouterFusedM2 pc_rf = {
                D, NE, RLOG_S, TK, PICK_S, 1,
                { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu },
                1, layer, 0, 40 + layer,
                (2048u << 16) | 512u, (4u << 16) | 128u, (8192u << 16) | 32u, (16u << 16) | 2u,
                1544u, (layer == 39 ? 31040u : 1152u), (128u << 16) | 128u, (layer == 39 ? 0x51u : 0x33u),
                (4u << 16) | 16u
            };
            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch(vk, P_RFUSED, s_rf, &pc_rf, sizeof(pc_rf), (NE + 2) / 2, 1, 1);
            run_cmd(vk);
            uint32_t *if_ = (uint32_t *)m_in_f;
            uint32_t nu = if_[76];
            if (nu == 0 || if_[1 * 4 + 1] != nu + 1 || if_[4 * 4 + 1] != nu + 1 || if_[6 * 4 + 0] != 2 ||
                if_[24 * 4 + 0] != 4 || if_[24 * 4 + 1] != nu || if_[25 * 4 + 0] != 16 || if_[25 * 4 + 1] != nu) {
                fprintf(stderr, "FAIL router_fused_m2 fused flags layer=%u nu=%u sc24=(%u,%u) sc25=(%u,%u)\n",
                        layer, nu, if_[24 * 4 + 0], if_[24 * 4 + 1], if_[25 * 4 + 0], if_[25 * 4 + 1]); exit(1);
            }
            if (layer == 2 && (if_[8 * 4 + 0] != 132 || if_[12 * 4 + 0] != 16)) {
                fprintf(stderr, "FAIL router_fused_m2 layer=2 slot8=%u slot12=%u\n", if_[8 * 4 + 0], if_[12 * 4 + 0]); exit(1);
            }
            if (layer == 39 && (if_[8 * 4 + 0] != 128 || if_[15 * 4 + 0] != 256 || if_[15 * 4 + 1] != 2)) {
                fprintf(stderr, "FAIL router_fused_m2 layer=39 slot8=%u slot15=(%u,%u)\n", if_[8 * 4 + 0], if_[15 * 4 + 0], if_[15 * 4 + 1]); exit(1);
            }
        }
        printf("PASS [6/12] router_fused_m2 (8 iters + fused flags + layer 39 + sidecar slots 24-25)\n");
        {
            for (uint32_t e = 0; e < 256; ++e) k2s[2 * 256 + e] = (int32_t)e;
            PcRouterLogitsM2 pc_rl = { D, NE, RLOG_S };
            PcRouteTopkMb pc_rt = { NE, TK, RLOG_S, PICK_S, 2, 0, 1, { 0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu } };
            PcChainPlanM2 pc_cp = { 2, 0, TK, PICK_S, 2048, 512, 4, 128, 8192, 32, 16, 2, 256, 1544, 1152, 128, 128, 4, 16 };
            PcRouterFusedM2 pc_rf = {
                D, NE, RLOG_S, TK, PICK_S, 1,
                { 0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu },
                1, 2, 0, 42,
                (2048u << 16) | 512u, (4u << 16) | 128u, (8192u << 16) | 32u, (16u << 16) | 2u,
                1544u, 1152u, (128u << 16) | 128u, 0x33u, (4u << 16) | 16u
            };
            BENCH_PAIR("6. router_fused_m2 (+chain)", 40, 0,
                {},
                {
                    tf_vk_l0_dispatch(vk, P_RL_M2, s_rl, &pc_rl, sizeof(pc_rl), (NE + 2) / 2, 1, 1);
                    tf_vk_l0_dispatch(vk, P_RT_MB, s_rt, &pc_rt, sizeof(pc_rt), 2, 1, 1);
                    tf_vk_l0_dispatch(vk, P_CPLAN, s_cp, &pc_cp, sizeof(pc_cp), 1, 1, 1);
                },
                {
                    tf_vk_l0_dispatch(vk, P_RFUSED, s_rf, &pc_rf, sizeof(pc_rf), (NE + 2) / 2, 1, 1);
                });
        }
    }

    /* =====================================================================
     * 7 & 8. moe_ptq_gate_up_rot_sh_m2 AND moe_ptq_down_rot_sh_m2
     * ===================================================================== */
    {
        const uint32_t D = 2048, MI = 512, TK = 8;
        /* 12 unique experts across 4 buffers (W0..W3), mixing 1-plane & 2-plane! */
        const uint32_t N_UNIQ = 12;
        /* Expert record size (2-plane max): gate+up = 2*512*(2048/128)*14 = 229376 words, down = 2048*(512/128)*14 = 114688 words -> 344064 words/slot */
        const uint32_t SLOT_W = 344064;
        void *m_x, *m_sin, *m_smid, *m_w[4], *m_sinfo, *m_union;
        void *m_xr, *m_h_r, *m_h_f, *m_hr, *m_ys_r, *m_ys_f;
        void *m_sgw, *m_sgs, *m_sgb, *m_suw, *m_sus, *m_sub, *m_sdw, *m_sds, *m_sdb;
        void *m_sha_r, *m_sha_f, *m_sho_r, *m_sho_f;

        int b_x = tf_vk_l0_alloc(vk, 2 * D * 2, &m_x);
        int b_sin = tf_vk_l0_alloc(vk, D, &m_sin);
        int b_smid = tf_vk_l0_alloc(vk, MI, &m_smid);
        int b_w[4];
        for (int b = 0; b < 4; ++b) {
            b_w[b] = tf_vk_l0_alloc(vk, 3 * (size_t)SLOT_W * 4, &m_w[b]);
            fill_ternary_words((uint32_t *)m_w[b], (3 * (size_t)SLOT_W) / 7);
        }
        int b_sinfo = tf_vk_l0_alloc(vk, 32 * 4, &m_sinfo);
        int b_union = tf_vk_l0_alloc(vk, 64 * 16, &m_union);
        int b_xr = tf_vk_l0_alloc(vk, 2 * D * 4, &m_xr);
        int b_h_r = tf_vk_l0_alloc(vk, 2 * TK * MI * 4, &m_h_r);
        int b_h_f = tf_vk_l0_alloc(vk, 2 * TK * MI * 4, &m_h_f);
        int b_hr = tf_vk_l0_alloc(vk, 2 * TK * MI * 4, &m_hr);
        int b_ys_r = tf_vk_l0_alloc(vk, 2 * TK * D * 2, &m_ys_r);
        int b_ys_f = tf_vk_l0_alloc(vk, 2 * TK * D * 2, &m_ys_f);

        int b_sguw = tf_vk_l0_alloc(vk, 2 * MI * (D / 2), &m_sgw);
        int b_sgus = tf_vk_l0_alloc(vk, 2 * MI * (D / 64) * 2, &m_sgs);
        int b_sgub = tf_vk_l0_alloc(vk, 2 * MI * (D / 64) * 2, &m_sgb);
        m_suw = (uint8_t *)m_sgw + MI * (D / 2);
        m_sus = (uint8_t *)m_sgs + MI * (D / 64) * 2;
        m_sub = (uint8_t *)m_sgb + MI * (D / 64) * 2;
        int b_sdw = tf_vk_l0_alloc(vk, D * (MI / 2), &m_sdw);
        int b_sds = tf_vk_l0_alloc(vk, D * (MI / 64) * 2, &m_sds);
        int b_sdb = tf_vk_l0_alloc(vk, D * (MI / 64) * 2, &m_sdb);
        int b_sha_r = tf_vk_l0_alloc(vk, 2 * MI * 2, &m_sha_r);
        int b_sha_f = tf_vk_l0_alloc(vk, 2 * MI * 2, &m_sha_f);
        int b_sho_r = tf_vk_l0_alloc(vk, 2 * D * 2, &m_sho_r);
        int b_sho_f = tf_vk_l0_alloc(vk, 2 * D * 2, &m_sho_f);

        fill_bf16((uint16_t *)m_x, 2 * D, -1.5f, 1.5f);
        for (uint32_t i = 0; i < D; ++i) ((int8_t *)m_sin)[i] = (xorshift32() & 1u) ? 1 : -1;
        for (uint32_t i = 0; i < MI; ++i) ((int8_t *)m_smid)[i] = (xorshift32() & 1u) ? 1 : -1;
        fill_u32((uint32_t *)m_sgw, (MI * (D / 2)) / 4);
        fill_f16((uint16_t *)m_sgs, MI * (D / 64), 0.005f, 0.1f);
        fill_f16((uint16_t *)m_sgb, MI * (D / 64), -0.5f, 0.5f);
        fill_u32((uint32_t *)m_suw, (MI * (D / 2)) / 4);
        fill_f16((uint16_t *)m_sus, MI * (D / 64), 0.005f, 0.1f);
        fill_f16((uint16_t *)m_sub, MI * (D / 64), -0.5f, 0.5f);
        fill_u32((uint32_t *)m_sdw, (D * (MI / 2)) / 4);
        fill_f16((uint16_t *)m_sds, D * (MI / 64), 0.005f, 0.1f);
        fill_f16((uint16_t *)m_sdb, D * (MI / 64), -0.5f, 0.5f);

        uint32_t *sinfo = (uint32_t *)m_sinfo;
        for (uint32_t u = 0; u < N_UNIQ; ++u) {
            uint32_t buf_id = u & 3u;
            uint32_t local_slot = u >> 2u; /* 0..2 */
            uint32_t two_planes = (u % 3 != 0) ? 1u : 0u; /* mix 1-plane and 2-plane */
            uint32_t off = local_slot * SLOT_W;
            sinfo[u] = off | (two_planes << 30u) | ((buf_id & 1u) << 31u) | (((buf_id >> 1u) & 1u) << 29u);
        }
        /* Build union: 4 shared (both tok0 & tok1), 4 tok0-only, 4 tok1-only -> 12 unique, 8+8 slots! */
        uint32_t *un = (uint32_t *)m_union;
        uint32_t ubases[2] = { 0, 32 };
        for (int bi = 0; bi < 2; ++bi) {
            uint32_t ub = ubases[bi];
            for (uint32_t u = 0; u < 4; ++u) { un[(ub + u) * 4 + 0] = u; un[(ub + u) * 4 + 1] = u; un[(ub + u) * 4 + 2] = u; un[(ub + u) * 4 + 3] = 0; }
            for (uint32_t u = 0; u < 4; ++u) { un[(ub + 4 + u) * 4 + 0] = 4 + u; un[(ub + 4 + u) * 4 + 1] = 4 + u; un[(ub + 4 + u) * 4 + 2] = 0xFFFFFFFFu; un[(ub + 4 + u) * 4 + 3] = 0; }
            for (uint32_t u = 0; u < 4; ++u) { un[(ub + 8 + u) * 4 + 0] = 8 + u; un[(ub + 8 + u) * 4 + 1] = 0xFFFFFFFFu; un[(ub + 8 + u) * 4 + 2] = 4 + u; un[(ub + 8 + u) * 4 + 3] = 0; }
        }

        int32_t s_ri = tf_vk_l0_make_set(vk, P_ROT_BF16, (int32_t[]){ b_x, b_sin, b_xr }, 3);
        int32_t s_gu_r = tf_vk_l0_make_set(vk, P_TS_GU, (int32_t[]){ b_xr, b_w[0], b_w[1], b_union, b_sinfo, b_h_r, b_w[2], b_w[3] }, 8);
        uint64_t wh = (uint64_t)MI * (D / 2);
        uint64_t sh = (uint64_t)MI * (D / 64) * 2;
        uint64_t o_shg[8] = { 0, 0, 0, 0, wh, sh, sh, 0 };
        uint64_t r_shg[8] = { 0, wh, sh, sh, wh, sh, sh, 0 };
        uint64_t o_rs[16] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, wh, sh, sh, 0 };
        uint64_t r_rs[16] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, wh, sh, sh, wh, sh, sh, 0 };
        int32_t s_shg = tf_vk_l0_make_set_ranged(vk, P_SH_GUA, (int32_t[]){ b_x, b_sguw, b_sgus, b_sgub, b_sguw, b_sgus, b_sgub, b_sha_r }, o_shg, r_shg, 8);
        int32_t s_gu_f = tf_vk_l0_make_set_ranged(vk, P_TS_GU_RS, (int32_t[]){ b_x, b_w[0], b_w[1], b_w[2], b_w[3], b_union, b_sinfo, b_sin, b_h_f, b_sguw, b_sgus, b_sgub, b_sguw, b_sgus, b_sgub, b_sha_f }, o_rs, r_rs, 16);

        int32_t s_rm = tf_vk_l0_make_set(vk, P_ROT_F32, (int32_t[]){ b_h_r, b_smid, b_hr }, 3);
        int32_t s_dn_r = tf_vk_l0_make_set(vk, P_TS_DN, (int32_t[]){ b_hr, b_w[0], b_w[1], b_union, b_sinfo, b_ys_r, b_w[2], b_w[3] }, 8);
        int32_t s_shd = tf_vk_l0_make_set(vk, P_Q4_M2, (int32_t[]){ b_sha_r, b_sdw, b_sds, b_sdb, b_sho_r }, 5);
        int32_t s_dn_f = tf_vk_l0_make_set(vk, P_TS_DN_RS, (int32_t[]){ b_h_f, b_w[0], b_w[1], b_w[2], b_w[3], b_union, b_sinfo, b_smid, b_ys_f, b_sha_f, b_sdw, b_sds, b_sdb, b_sho_f }, 14);

        const float inv_s128 = 1.0f / sqrtf(128.0f);
        for (int tc = 0; tc < 3; ++tc) {
            uint32_t ubase = (tc == 1) ? 32u : 0u;
            uint32_t do_sh = (tc == 2) ? 0u : 1u;
            memset(m_h_r, 0x55, 2 * TK * MI * 4); memset(m_h_f, 0x55, 2 * TK * MI * 4);
            memset(m_ys_r, 0x66, 2 * TK * D * 2); memset(m_ys_f, 0x66, 2 * TK * D * 2);
            memset(m_sha_r, 0x77, 2 * MI * 2); memset(m_sha_f, 0x77, 2 * MI * 2);
            memset(m_sho_r, 0x88, 2 * D * 2); memset(m_sho_f, 0x88, 2 * D * 2);

            tf_vk_l0_begin(vk);
            PcTsRot pc_ri = { D, 128, inv_s128 };
            PcTsM2 pc_gu = { N_UNIQ, TK, MI, D };
            PcShGua pc_sg = { MI, D };
            PcTsRotShM2 pc_guf = { ubase, do_sh, TK, MI, D, inv_s128 };
            tf_vk_l0_dispatch(vk, P_ROT_BF16, s_ri, &pc_ri, sizeof(pc_ri), D / 128, 2, 1);
            tf_vk_l0_dispatch_nb(vk, P_TS_GU, s_gu_r, &pc_gu, sizeof(pc_gu), (MI + 3) / 4, N_UNIQ, 1);
            if (do_sh) tf_vk_l0_dispatch_nb(vk, P_SH_GUA, s_shg, &pc_sg, sizeof(pc_sg), (MI + 7) / 8, 1, 1);
            tf_vk_l0_dispatch_nb(vk, P_TS_GU_RS, s_gu_f, &pc_guf, sizeof(pc_guf), (MI + 3) / 4, N_UNIQ + do_sh, 1);
            tf_vk_l0_barrier(vk);

            PcTsRot pc_rm = { MI, 128, inv_s128 };
            PcTsM2 pc_dn = { N_UNIQ, TK, D, MI };
            PcQ8M2 pc_sd = { D, MI, 0, 0, 4, D };
            PcTsRotShM2 pc_dnf = { ubase, do_sh, TK, D, MI, inv_s128 };
            tf_vk_l0_dispatch(vk, P_ROT_F32, s_rm, &pc_rm, sizeof(pc_rm), MI / 128, 2 * TK, 1);
            tf_vk_l0_dispatch_nb(vk, P_TS_DN, s_dn_r, &pc_dn, sizeof(pc_dn), (D + 7) / 8, N_UNIQ, 1);
            if (do_sh) tf_vk_l0_dispatch_nb(vk, P_Q4_M2, s_shd, &pc_sd, sizeof(pc_sd), (D + 7) / 8, 1, 1);
            tf_vk_l0_dispatch_nb(vk, P_TS_DN_RS, s_dn_f, &pc_dnf, sizeof(pc_dnf), (D + 7) / 8, N_UNIQ + do_sh, 1);
            run_cmd(vk);

            check_exact("moe_ptq_gate_up_rot_sh_m2 H", m_h_r, m_h_f, 2 * TK * MI * 4);
            check_exact("moe_ptq_gate_up_rot_sh_m2 SH_ACT", m_sha_r, m_sha_f, 2 * MI * 2);
            check_exact("moe_ptq_down_rot_sh_m2 YS", m_ys_r, m_ys_f, 2 * TK * D * 2);
            check_exact("moe_ptq_down_rot_sh_m2 SH_OUT", m_sho_r, m_sho_f, 2 * D * 2);
        }
        printf("PASS [7/12] moe_ptq_gate_up_rot_sh_m2 (1p+2p, W0..W3, u_base=0/32, do_shared=0/1)\n");
        printf("PASS [8/12] moe_ptq_down_rot_sh_m2    (1p+2p, W0..W3, u_base=0/32, do_shared=0/1)\n");
        {
            PcTsRot pc_ri = { D, 128, inv_s128 };
            PcTsM2 pc_gu = { N_UNIQ, TK, MI, D };
            PcShGua pc_sg = { MI, D };
            PcTsRotShM2 pc_guf = { 0, 1, TK, MI, D, inv_s128 };
            BENCH_PAIR("7. moe_gate_up_rot_sh (noSC)", 40, 1,
                {},
                {
                    tf_vk_l0_dispatch(vk, P_ROT_BF16, s_ri, &pc_ri, sizeof(pc_ri), D / 128, 2, 1);
                    tf_vk_l0_dispatch_nb(vk, P_TS_GU, s_gu_r, &pc_gu, sizeof(pc_gu), (MI + 3) / 4, N_UNIQ, 1);
                    tf_vk_l0_dispatch_nb(vk, P_SH_GUA, s_shg, &pc_sg, sizeof(pc_sg), (MI + 7) / 8, 1, 1);
                    tf_vk_l0_barrier(vk);
                },
                {
                    tf_vk_l0_dispatch(vk, P_TS_GU_RS, s_gu_f, &pc_guf, sizeof(pc_guf), (MI + 3) / 4, N_UNIQ + 1, 1);
                });
            PcTsRot pc_rm = { MI, 128, inv_s128 };
            PcTsM2 pc_dn = { N_UNIQ, TK, D, MI };
            PcQ8M2 pc_sd = { D, MI, 0, 0, 4, D };
            PcTsRotShM2 pc_dnf = { 0, 1, TK, D, MI, inv_s128 };
            BENCH_PAIR("8. moe_down_rot_sh (noSC)", 40, 1,
                {},
                {
                    tf_vk_l0_dispatch(vk, P_ROT_F32, s_rm, &pc_rm, sizeof(pc_rm), MI / 128, 2 * TK, 1);
                    tf_vk_l0_dispatch_nb(vk, P_TS_DN, s_dn_r, &pc_dn, sizeof(pc_dn), (D + 7) / 8, N_UNIQ, 1);
                    tf_vk_l0_dispatch_nb(vk, P_Q4_M2, s_shd, &pc_sd, sizeof(pc_sd), (D + 7) / 8, 1, 1);
                    tf_vk_l0_barrier(vk);
                },
                {
                    tf_vk_l0_dispatch(vk, P_TS_DN_RS, s_dn_f, &pc_dnf, sizeof(pc_dnf), (D + 7) / 8, N_UNIQ + 1, 1);
                });
        }
    }

    /* =====================================================================
     * 9. argmax_m2 vs 2x argmax_p1 + 2x argmax_p2 (normal, ties, NaN, n_tok=1/2)
     * ===================================================================== */
    {
        const uint32_t VOCAB = 248320;
        void *m_log, *m_out_r;
        void *m_pv_f, *m_pi_f, *m_pnf_f, *m_out_f;
        int b_log = tf_vk_l0_alloc(vk, 2 * VOCAB * 2, &m_log);
        (void)tf_vk_l0_alloc(vk, 512, &m_out_r);
        int b_pv_f = tf_vk_l0_alloc(vk, 2 * 256 * 4, &m_pv_f);
        int b_pi_f = tf_vk_l0_alloc(vk, 2 * 256 * 4, &m_pi_f);
        int b_pnf_f = tf_vk_l0_alloc(vk, 2 * 256 * 4, &m_pnf_f);
        int b_out_f = tf_vk_l0_alloc(vk, 512, &m_out_f);

        int32_t s_fu = tf_vk_l0_make_set(vk, P_AM_FUSED, (int32_t[]){ b_log, b_pv_f, b_pi_f, b_pnf_f, b_out_f, b_done }, 6);

        for (int it = 0; it < 8; ++it) {
            uint32_t v = (it == 7) ? 49152u : VOCAB;
            uint32_t ntok = (it == 7) ? 1u : 2u;
            fill_bf16((uint16_t *)m_log, 2 * VOCAB, -15.0f, 15.0f);
            uint16_t *lg = (uint16_t *)m_log;
            if (it == 2) {
                /* Tie across WGs */
                uint16_t top = f32_to_bf16(42.0f);
                lg[12345] = top; lg[200001] = top;
                lg[VOCAB + 777] = top; lg[VOCAB + 99999] = top;
            }
            if (it == 3) {
                /* NaN in tok1 */
                lg[VOCAB + 123456] = 0x7FC0u;
            }
            memset(m_out_r, 0, 512); memset(m_out_f, 0, 512);

            /* Exact CPU reference for argmax over BF16 logits (strict smaller-index tie-break, nonfinite, top1-top2 margin).
             * Note: existing argmax_p1/p2 assume gl_SubgroupSize==64 (Adreno), so on 32-lane desktop GPUs CPU ref is exact. */
            for (uint32_t tok = 0; tok < ntok; ++tok) {
                const uint16_t *row = lg + (size_t)tok * v;
                float bv = -INFINITY, sv = -INFINITY;
                uint32_t bi = 0xFFFFFFFFu, nf = 0u;
                for (uint32_t i = 0; i < v; ++i) {
                    uint32_t b = (uint32_t)row[i] << 16u;
                    if ((b & 0x7F800000u) == 0x7F800000u) nf = 1u;
                    float val; memcpy(&val, &b, 4);
                    if (val > bv || (val == bv && i < bi)) { sv = bv; bv = val; bi = i; }
                    else if (val > sv) { sv = val; }
                }
                uint32_t *out = (uint32_t *)((uint8_t *)m_out_r + tok * 256);
                out[0] = bi;
                out[1] = nf;
                float margin = bv - sv;
                memcpy(&out[2], &margin, 4);
            }

            tf_vk_l0_begin(vk);
            PcArgmaxM2 pc_f = { v, 64, 80 };
            tf_vk_l0_dispatch_nb(vk, P_AM_FUSED, s_fu, &pc_f, sizeof(pc_f), 256, ntok, 1);
            run_cmd(vk);

            check_exact("argmax_m2 OUT[0]", m_out_r, m_out_f, 12);
            if (ntok == 2) check_exact("argmax_m2 OUT[1]", (uint8_t *)m_out_r + 256, (uint8_t *)m_out_f + 256, 12);
            if (((uint32_t *)m_done)[80] != 0 || ((uint32_t *)m_done)[81] != 0) {
                fprintf(stderr, "FAIL argmax_m2 DONE not reset!\n"); exit(1);
            }
        }
        printf("PASS [9/12] argmax_m2 (8 iters, ties, NaN, vocab=248320/49152)\n");
        if (g_do_bench) {
            int32_t s_am1 = tf_vk_l0_make_set(vk, P_AM1, (int32_t[]){ b_log, b_pv_f, b_pi_f, b_pnf_f }, 4);
            int32_t s_am2 = tf_vk_l0_make_set(vk, P_AM2, (int32_t[]){ b_pv_f, b_pi_f, b_pnf_f, b_out_f }, 4);
            PcArgmax pc_a = { VOCAB };
            PcArgmaxM2 pc_f = { VOCAB, 64, 80 };
            BENCH_PAIR("9. argmax_m2 (248k x 2)", 1, 0,
                {},
                {
                    tf_vk_l0_dispatch_nb(vk, P_AM1, s_am1, &pc_a, sizeof(pc_a), 256, 1, 1);
                    tf_vk_l0_dispatch_nb(vk, P_AM1, s_am1, &pc_a, sizeof(pc_a), 256, 1, 1);
                    tf_vk_l0_barrier(vk);
                    tf_vk_l0_dispatch_nb(vk, P_AM2, s_am2, &pc_a, 0, 1, 1, 1);
                    tf_vk_l0_dispatch_nb(vk, P_AM2, s_am2, &pc_a, 0, 1, 1, 1);
                    tf_vk_l0_barrier(vk);
                },
                {
                    tf_vk_l0_dispatch(vk, P_AM_FUSED, s_fu, &pc_f, sizeof(pc_f), 256, 2, 1);
                });
        }
    }

    /* =====================================================================
     * 10, 11, 12. Sidecar fused MoE:
     *   moe_sc_proj_rot_m2 (mode 0 & 1), moe_ptq_gate_up_sc_rot_sh_m2, moe_ptq_down_sc_rot_sh_m2
     * ===================================================================== */
    {
        const uint32_t D = 2048, MI = 512, TK = 8, N_UNIQ = 12;
        const uint32_t MAX_GU_R = 128, MAX_DN_R = 32;
        /* Max slot: 2-plane ternary (344064 w) + max sidecar (12352 + 10272 = 22624 w) -> round up to 368640 words */
        const uint32_t SLOT_W = 368640;
        void *m_x, *m_sin, *m_smid, *m_w[4], *m_sinfo, *m_scinfo, *m_union;
        void *m_xr, *m_z_r, *m_z_f, *m_h_r, *m_h_f, *m_hr, *m_ys_r, *m_ys_f;
        void *m_sgw, *m_sgs, *m_sgb, *m_suw, *m_sus, *m_sub, *m_sdw, *m_sds, *m_sdb;
        void *m_sha_r, *m_sha_f, *m_sho_r, *m_sho_f;

        int b_x = tf_vk_l0_alloc(vk, 2 * D * 2, &m_x);
        int b_sin = tf_vk_l0_alloc(vk, D, &m_sin);
        int b_smid = tf_vk_l0_alloc(vk, MI, &m_smid);
        int b_w[4];
        for (int b = 0; b < 4; ++b) {
            b_w[b] = tf_vk_l0_alloc(vk, 3 * (size_t)SLOT_W * 4, &m_w[b]);
        }
        int b_sinfo = tf_vk_l0_alloc(vk, 32 * 4, &m_sinfo);
        int b_scinfo = tf_vk_l0_alloc(vk, 32 * 8, &m_scinfo);
        int b_union = tf_vk_l0_alloc(vk, 64 * 16, &m_union);
        int b_xr = tf_vk_l0_alloc(vk, 2 * D * 4, &m_xr);
        int b_z_r = tf_vk_l0_alloc(vk, 16 * 2 * MAX_GU_R * 4, &m_z_r);
        int b_z_f = tf_vk_l0_alloc(vk, 16 * 2 * MAX_GU_R * 4, &m_z_f);
        int b_h_r = tf_vk_l0_alloc(vk, 2 * TK * MI * 4, &m_h_r);
        int b_h_f = tf_vk_l0_alloc(vk, 2 * TK * MI * 4, &m_h_f);
        int b_hr = tf_vk_l0_alloc(vk, 2 * TK * MI * 4, &m_hr);
        int b_ys_r = tf_vk_l0_alloc(vk, 2 * TK * D * 2, &m_ys_r);
        int b_ys_f = tf_vk_l0_alloc(vk, 2 * TK * D * 2, &m_ys_f);

        int b_sguw = tf_vk_l0_alloc(vk, 2 * MI * (D / 2), &m_sgw);
        int b_sgus = tf_vk_l0_alloc(vk, 2 * MI * (D / 64) * 2, &m_sgs);
        int b_sgub = tf_vk_l0_alloc(vk, 2 * MI * (D / 64) * 2, &m_sgb);
        m_suw = (uint8_t *)m_sgw + MI * (D / 2);
        m_sus = (uint8_t *)m_sgs + MI * (D / 64) * 2;
        m_sub = (uint8_t *)m_sgb + MI * (D / 64) * 2;
        int b_sdw = tf_vk_l0_alloc(vk, D * (MI / 2), &m_sdw);
        int b_sds = tf_vk_l0_alloc(vk, D * (MI / 64) * 2, &m_sds);
        int b_sdb = tf_vk_l0_alloc(vk, D * (MI / 64) * 2, &m_sdb);
        int b_sha_r = tf_vk_l0_alloc(vk, 2 * MI * 2, &m_sha_r);
        int b_sha_f = tf_vk_l0_alloc(vk, 2 * MI * 2, &m_sha_f);
        int b_sho_r = tf_vk_l0_alloc(vk, 2 * D * 2, &m_sho_r);
        int b_sho_f = tf_vk_l0_alloc(vk, 2 * D * 2, &m_sho_f);

        fill_bf16((uint16_t *)m_x, 2 * D, -1.5f, 1.5f);
        for (uint32_t i = 0; i < D; ++i) ((int8_t *)m_sin)[i] = (xorshift32() & 1u) ? 1 : -1;
        for (uint32_t i = 0; i < MI; ++i) ((int8_t *)m_smid)[i] = (xorshift32() & 1u) ? 1 : -1;
        fill_u32((uint32_t *)m_sgw, (MI * (D / 2)) / 4);
        fill_f16((uint16_t *)m_sgs, MI * (D / 64), 0.005f, 0.1f);
        fill_f16((uint16_t *)m_sgb, MI * (D / 64), -0.5f, 0.5f);
        fill_u32((uint32_t *)m_suw, (MI * (D / 2)) / 4);
        fill_f16((uint16_t *)m_sus, MI * (D / 64), 0.005f, 0.1f);
        fill_f16((uint16_t *)m_sub, MI * (D / 64), -0.5f, 0.5f);
        fill_u32((uint32_t *)m_sdw, (D * (MI / 2)) / 4);
        fill_f16((uint16_t *)m_sds, D * (MI / 64), 0.005f, 0.1f);
        fill_f16((uint16_t *)m_sdb, D * (MI / 64), -0.5f, 0.5f);

        uint32_t *sinfo = (uint32_t *)m_sinfo;
        uint32_t *scinfo = (uint32_t *)m_scinfo;
        for (uint32_t u = 0; u < N_UNIQ; ++u) {
            uint32_t buf_id = u & 3u;
            uint32_t local_slot = u >> 2u;
            /* Mix 1p+r128/32, 1p+r64/16, and 2p+r0/0 (sinkguard sinks!) */
            uint32_t two_planes = (u % 3 == 2) ? 1u : 0u;
            uint32_t planes = two_planes + 1u;
            uint32_t gu_r = (u % 3 == 0) ? 128u : (u % 3 == 1) ? 64u : 0u;
            uint32_t dn_r = (u % 3 == 0) ? 32u : (u % 3 == 1) ? 16u : 0u;
            uint32_t off = local_slot * SLOT_W;
            uint32_t tern_w = (2u * MI * (D / 128u) + D * (MI / 128u)) * 7u * planes;
            uint32_t *rec = (uint32_t *)m_w[buf_id] + off;
            fill_ternary_words(rec, tern_w / 7u);
            uint32_t *sc_ptr = rec + tern_w;
            if (gu_r > 0) {
                uint32_t u_w = 2u * MI * (gu_r >> 5u);
                uint32_t v_w = D * (gu_r >> 5u);
                fill_u32(sc_ptr, u_w + v_w);
                fill_bf16((uint16_t *)(sc_ptr + u_w + v_w), gu_r, -0.05f, 0.05f);
                sc_ptr += u_w + v_w + (gu_r >> 1u);
            }
            if (dn_r > 0) {
                uint32_t b_w_cnt = D * (dn_r >> 3u);
                uint32_t a_w_cnt = dn_r * (MI >> 3u);
                fill_u32(sc_ptr, b_w_cnt + a_w_cnt);
                fill_f32((float *)(sc_ptr + b_w_cnt + a_w_cnt), dn_r, -0.02f, 0.02f);
            }
            sinfo[u] = off | (two_planes << 30u) | ((buf_id & 1u) << 31u) | (((buf_id >> 1u) & 1u) << 29u);
            scinfo[u * 2 + 0] = tern_w;
            scinfo[u * 2 + 1] = gu_r | (dn_r << 16u);
        }
        uint32_t *un = (uint32_t *)m_union;
        uint32_t ubases[2] = { 0, 32 };
        for (int bi = 0; bi < 2; ++bi) {
            uint32_t ub = ubases[bi];
            for (uint32_t u = 0; u < 4; ++u) { un[(ub + u) * 4 + 0] = u; un[(ub + u) * 4 + 1] = u; un[(ub + u) * 4 + 2] = u; un[(ub + u) * 4 + 3] = 0; }
            for (uint32_t u = 0; u < 4; ++u) { un[(ub + 4 + u) * 4 + 0] = 4 + u; un[(ub + 4 + u) * 4 + 1] = 4 + u; un[(ub + 4 + u) * 4 + 2] = 0xFFFFFFFFu; un[(ub + 4 + u) * 4 + 3] = 0; }
            for (uint32_t u = 0; u < 4; ++u) { un[(ub + 8 + u) * 4 + 0] = 8 + u; un[(ub + 8 + u) * 4 + 1] = 0xFFFFFFFFu; un[(ub + 8 + u) * 4 + 2] = 4 + u; un[(ub + 8 + u) * 4 + 3] = 0; }
        }

        int32_t s_ri = tf_vk_l0_make_set(vk, P_ROT_BF16, (int32_t[]){ b_x, b_sin, b_xr }, 3);
        int32_t s_pg_r = tf_vk_l0_make_set(vk, P_SC_PROJ, (int32_t[]){ b_xr, b_w[0], b_w[1], b_w[2], b_w[3], b_union, b_sinfo, b_scinfo, b_z_r }, 9);
        int32_t s_gu_r = tf_vk_l0_make_set(vk, P_TS_GU_SC, (int32_t[]){ b_xr, b_w[0], b_w[1], b_union, b_sinfo, b_h_r, b_w[2], b_w[3], b_scinfo, b_z_r }, 10);
        uint64_t wh = (uint64_t)MI * (D / 2);
        uint64_t sh = (uint64_t)MI * (D / 64) * 2;
        uint64_t o_shg[8] = { 0, 0, 0, 0, wh, sh, sh, 0 };
        uint64_t r_shg[8] = { 0, wh, sh, sh, wh, sh, sh, 0 };
        int32_t s_shg = tf_vk_l0_make_set_ranged(vk, P_SH_GUA, (int32_t[]){ b_x, b_sguw, b_sgus, b_sgub, b_sguw, b_sgus, b_sgub, b_sha_r }, o_shg, r_shg, 8);

        int32_t s_pg_f = tf_vk_l0_make_set(vk, P_SC_PROJ_ROT, (int32_t[]){ b_x, b_w[0], b_w[1], b_w[2], b_w[3], b_union, b_sinfo, b_scinfo, b_sin, b_h_f, b_z_f }, 11);
        int32_t s_gu_f = tf_vk_l0_make_set(vk, P_TS_GU_SC_RS, (int32_t[]){ b_x, b_w[0], b_w[1], b_w[2], b_w[3], b_union, b_sinfo, b_sin, b_h_f, b_sguw, b_sgus, b_sgub, b_sha_f, b_scinfo, b_z_f }, 15);
        int32_t s_gu_f2 = tf_vk_l0_make_set(vk, P_TS_GU_SC, (int32_t[]){ b_xr, b_w[0], b_w[1], b_union, b_sinfo, b_h_f, b_w[2], b_w[3], b_scinfo, b_z_f }, 10);

        int32_t s_rm = tf_vk_l0_make_set(vk, P_ROT_F32, (int32_t[]){ b_h_r, b_smid, b_hr }, 3);
        int32_t s_pd_r = tf_vk_l0_make_set(vk, P_SC_PROJ, (int32_t[]){ b_hr, b_w[0], b_w[1], b_w[2], b_w[3], b_union, b_sinfo, b_scinfo, b_z_r }, 9);
        int32_t s_dn_r = tf_vk_l0_make_set(vk, P_TS_DN_SC, (int32_t[]){ b_hr, b_w[0], b_w[1], b_union, b_sinfo, b_ys_r, b_w[2], b_w[3], b_scinfo, b_z_r }, 10);
        int32_t s_shd = tf_vk_l0_make_set(vk, P_Q4_M2, (int32_t[]){ b_sha_r, b_sdw, b_sds, b_sdb, b_sho_r }, 5);

        int32_t s_pd_f = tf_vk_l0_make_set(vk, P_SC_PROJ_ROT, (int32_t[]){ b_x, b_w[0], b_w[1], b_w[2], b_w[3], b_union, b_sinfo, b_scinfo, b_smid, b_h_f, b_z_f }, 11);
        int32_t s_dn_f = tf_vk_l0_make_set(vk, P_TS_DN_SC_RS, (int32_t[]){ b_h_f, b_w[0], b_w[1], b_w[2], b_w[3], b_union, b_sinfo, b_smid, b_ys_f, b_sha_f, b_sdw, b_sds, b_sdb, b_sho_f, b_scinfo, b_z_f }, 16);
        int32_t s_dn_f2 = tf_vk_l0_make_set(vk, P_TS_DN_SC, (int32_t[]){ b_hr, b_w[0], b_w[1], b_union, b_sinfo, b_ys_f, b_w[2], b_w[3], b_scinfo, b_z_f }, 10);

        const float inv_s128 = 1.0f / sqrtf(128.0f);
        for (int tc = 0; tc < 3; ++tc) {
            uint32_t ubase = (tc == 1) ? 32u : 0u;
            uint32_t do_sh = (tc == 2) ? 0u : 1u;
            memset(m_z_r, 0x33, 16 * 2 * MAX_GU_R * 4); memset(m_z_f, 0x33, 16 * 2 * MAX_GU_R * 4);
            memset(m_h_r, 0x55, 2 * TK * MI * 4); memset(m_h_f, 0x55, 2 * TK * MI * 4);
            memset(m_ys_r, 0x66, 2 * TK * D * 2); memset(m_ys_f, 0x66, 2 * TK * D * 2);
            memset(m_sha_r, 0x77, 2 * MI * 2); memset(m_sha_f, 0x77, 2 * MI * 2);
            memset(m_sho_r, 0x88, 2 * D * 2); memset(m_sho_f, 0x88, 2 * D * 2);

            /* Phase A: gate_up sidecar projection + gate_up + shared */
            tf_vk_l0_begin(vk);
            PcTsRot pc_ri = { D, 128, inv_s128 };
            PcScProjM2 pc_pgr = { N_UNIQ, TK, D, MI, 0 };
            PcTsM2 pc_gu = { N_UNIQ, TK, MI, D };
            PcShGua pc_sg = { MI, D };
            PcScProjRotM2 pc_pgf = { ubase, TK, D, MI, 0, inv_s128 };
            PcTsRotShM2 pc_guf = { ubase, do_sh, TK, MI, D, inv_s128 };
            tf_vk_l0_dispatch(vk, P_ROT_BF16, s_ri, &pc_ri, sizeof(pc_ri), D / 128, 2, 1);
            tf_vk_l0_dispatch_nb(vk, P_SC_PROJ, s_pg_r, &pc_pgr, sizeof(pc_pgr), MAX_GU_R >> 5, N_UNIQ, 1);
            tf_vk_l0_dispatch_nb(vk, P_SC_PROJ_ROT, s_pg_f, &pc_pgf, sizeof(pc_pgf), MAX_GU_R >> 5, N_UNIQ, 1);
            tf_vk_l0_barrier(vk);
            run_cmd(vk);
            check_exact("moe_sc_proj_rot_m2(mode=0) Z", m_z_r, m_z_f, N_UNIQ * 2 * MAX_GU_R * 4);

            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch_nb(vk, P_TS_GU_SC, s_gu_r, &pc_gu, sizeof(pc_gu), (MI + 3) / 4, N_UNIQ, 1);
            if (do_sh) tf_vk_l0_dispatch_nb(vk, P_SH_GUA, s_shg, &pc_sg, sizeof(pc_sg), (MI + 7) / 8, 1, 1);
            tf_vk_l0_dispatch_nb(vk, P_TS_GU_SC_RS, s_gu_f, &pc_guf, sizeof(pc_guf), (MI + 3) / 4, N_UNIQ + do_sh, 1);
            tf_vk_l0_barrier(vk);
            run_cmd(vk);
            check_exact("moe_ptq_gate_up_sc_rot_sh_m2 H", m_h_r, m_h_f, 2 * TK * MI * 4);
            check_exact("moe_ptq_gate_up_sc_rot_sh_m2 SH_ACT", m_sha_r, m_sha_f, 2 * MI * 2);

            /* Phase B: down sidecar projection + down + shared */
            memset(m_z_r, 0x44, 16 * 2 * MAX_DN_R * 4); memset(m_z_f, 0x44, 16 * 2 * MAX_DN_R * 4);
            tf_vk_l0_begin(vk);
            PcTsRot pc_rm = { MI, 128, inv_s128 };
            PcScProjM2 pc_pdr = { N_UNIQ, TK, MI, D, 1 };
            PcTsM2 pc_dn = { N_UNIQ, TK, D, MI };
            PcQ8M2 pc_sd = { D, MI, 0, 0, 4, D };
            PcScProjRotM2 pc_pdf = { ubase, TK, MI, D, 1, inv_s128 };
            PcTsRotShM2 pc_dnf = { ubase, do_sh, TK, D, MI, inv_s128 };
            tf_vk_l0_dispatch(vk, P_ROT_F32, s_rm, &pc_rm, sizeof(pc_rm), MI / 128, 2 * TK, 1);
            tf_vk_l0_dispatch_nb(vk, P_SC_PROJ, s_pd_r, &pc_pdr, sizeof(pc_pdr), MAX_DN_R >> 1, N_UNIQ, 1);
            tf_vk_l0_dispatch_nb(vk, P_SC_PROJ_ROT, s_pd_f, &pc_pdf, sizeof(pc_pdf), MAX_DN_R >> 1, N_UNIQ, 1);
            tf_vk_l0_barrier(vk);
            run_cmd(vk);
            check_exact("moe_sc_proj_rot_m2(mode=1) Z", m_z_r, m_z_f, N_UNIQ * 2 * MAX_DN_R * 4);

            tf_vk_l0_begin(vk);
            tf_vk_l0_dispatch_nb(vk, P_TS_DN_SC, s_dn_r, &pc_dn, sizeof(pc_dn), (D + 7) / 8, N_UNIQ, 1);
            if (do_sh) tf_vk_l0_dispatch_nb(vk, P_Q4_M2, s_shd, &pc_sd, sizeof(pc_sd), (D + 7) / 8, 1, 1);
            tf_vk_l0_dispatch_nb(vk, P_TS_DN_SC_RS, s_dn_f, &pc_dnf, sizeof(pc_dnf), (D + 7) / 8, N_UNIQ + do_sh, 1);
            tf_vk_l0_barrier(vk);
            run_cmd(vk);
            check_exact("moe_ptq_down_sc_rot_sh_m2 YS", m_ys_r, m_ys_f, 2 * TK * D * 2);
            check_exact("moe_ptq_down_sc_rot_sh_m2 SH_OUT", m_sho_r, m_sho_f, 2 * D * 2);
        }
        printf("PASS [10/12] moe_sc_proj_rot_m2          (mode=0/1, r128/64/0 & r32/16/0, W0..W3, u_base=0/32)\n");
        printf("PASS [11/12] moe_ptq_gate_up_sc_rot_sh_m2 (1p+sc & 2p sink, W0..W3, u_base=0/32, do_shared=0/1)\n");
        printf("PASS [12/12] moe_ptq_down_sc_rot_sh_m2    (1p+sc & 2p sink, W0..W3, u_base=0/32, do_shared=0/1)\n");
        {
            PcTsRot pc_ri = { D, 128, inv_s128 };
            PcScProjM2 pc_pgr = { N_UNIQ, TK, D, MI, 0 };
            PcTsM2 pc_gu = { N_UNIQ, TK, MI, D };
            PcShGua pc_sg = { MI, D };
            PcScProjRotM2 pc_pgf = { 0, TK, D, MI, 0, inv_s128 };
            PcTsRotShM2 pc_guf = { 0, 1, TK, MI, D, inv_s128 };
            BENCH_PAIR("10a. sc_proj_rot_m2 (gu)", 40, 0,
                {},
                {
                    tf_vk_l0_dispatch(vk, P_ROT_BF16, s_ri, &pc_ri, sizeof(pc_ri), D / 128, 2, 1);
                    tf_vk_l0_dispatch(vk, P_SC_PROJ, s_pg_r, &pc_pgr, sizeof(pc_pgr), MAX_GU_R >> 5, N_UNIQ, 1);
                },
                {
                    tf_vk_l0_dispatch(vk, P_SC_PROJ_ROT, s_pg_f, &pc_pgf, sizeof(pc_pgf), MAX_GU_R >> 5, N_UNIQ, 1);
                });
            BENCH_PAIR("11. moe_gu_sc_rot_sh (SG)", 40, 2,
                {},
                {
                    tf_vk_l0_dispatch(vk, P_ROT_BF16, s_ri, &pc_ri, sizeof(pc_ri), D / 128, 2, 1);
                    tf_vk_l0_dispatch_nb(vk, P_SC_PROJ, s_pg_r, &pc_pgr, sizeof(pc_pgr), MAX_GU_R >> 5, N_UNIQ, 1);
                    tf_vk_l0_dispatch_nb(vk, P_SH_GUA, s_shg, &pc_sg, sizeof(pc_sg), (MI + 7) / 8, 1, 1);
                    tf_vk_l0_barrier(vk);
                    tf_vk_l0_dispatch(vk, P_TS_GU_SC, s_gu_r, &pc_gu, sizeof(pc_gu), (MI + 3) / 4, N_UNIQ, 1);
                },
                {
                    tf_vk_l0_dispatch(vk, P_SC_PROJ_ROT, s_pg_f, &pc_pgf, sizeof(pc_pgf), MAX_GU_R >> 5, N_UNIQ, 1);
                    tf_vk_l0_dispatch(vk, P_TS_GU_SC_RS, s_gu_f, &pc_guf, sizeof(pc_guf), (MI + 3) / 4, N_UNIQ + 1, 1);
                });
            BENCH_PAIR("11b. FUSE=2 gu (rot||sc||sh)", 40, 3,
                {},
                {
                    tf_vk_l0_dispatch(vk, P_ROT_BF16, s_ri, &pc_ri, sizeof(pc_ri), D / 128, 2, 1);
                    tf_vk_l0_dispatch_nb(vk, P_SC_PROJ, s_pg_r, &pc_pgr, sizeof(pc_pgr), MAX_GU_R >> 5, N_UNIQ, 1);
                    tf_vk_l0_dispatch_nb(vk, P_SH_GUA, s_shg, &pc_sg, sizeof(pc_sg), (MI + 7) / 8, 1, 1);
                    tf_vk_l0_barrier(vk);
                    tf_vk_l0_dispatch(vk, P_TS_GU_SC, s_gu_r, &pc_gu, sizeof(pc_gu), (MI + 3) / 4, N_UNIQ, 1);
                },
                {
                    tf_vk_l0_dispatch_nb(vk, P_ROT_BF16, s_ri, &pc_ri, sizeof(pc_ri), D / 128, 2, 1);
                    tf_vk_l0_dispatch_nb(vk, P_SC_PROJ_ROT, s_pg_f, &pc_pgf, sizeof(pc_pgf), MAX_GU_R >> 5, N_UNIQ, 1);
                    tf_vk_l0_dispatch_nb(vk, P_SH_GUA, s_shg, &pc_sg, sizeof(pc_sg), (MI + 7) / 8, 1, 1);
                    tf_vk_l0_barrier(vk);
                    tf_vk_l0_dispatch(vk, P_TS_GU_SC, s_gu_f2, &pc_gu, sizeof(pc_gu), (MI + 3) / 4, N_UNIQ, 1);
                });
            PcTsRot pc_rm = { MI, 128, inv_s128 };
            PcScProjM2 pc_pdr = { N_UNIQ, TK, MI, D, 1 };
            PcTsM2 pc_dn = { N_UNIQ, TK, D, MI };
            PcQ8M2 pc_sd = { D, MI, 0, 0, 4, D };
            PcScProjRotM2 pc_pdf = { 0, TK, MI, D, 1, inv_s128 };
            PcTsRotShM2 pc_dnf = { 0, 1, TK, D, MI, inv_s128 };
            BENCH_PAIR("10b. sc_proj_rot_m2 (dn)", 40, 0,
                {},
                {
                    tf_vk_l0_dispatch(vk, P_ROT_F32, s_rm, &pc_rm, sizeof(pc_rm), MI / 128, 2 * TK, 1);
                    tf_vk_l0_dispatch(vk, P_SC_PROJ, s_pd_r, &pc_pdr, sizeof(pc_pdr), MAX_DN_R >> 1, N_UNIQ, 1);
                },
                {
                    tf_vk_l0_dispatch(vk, P_SC_PROJ_ROT, s_pd_f, &pc_pdf, sizeof(pc_pdf), MAX_DN_R >> 1, N_UNIQ, 1);
                });
            BENCH_PAIR("12. moe_dn_sc_rot_sh (SG)", 40, 2,
                {},
                {
                    tf_vk_l0_dispatch(vk, P_ROT_F32, s_rm, &pc_rm, sizeof(pc_rm), MI / 128, 2 * TK, 1);
                    tf_vk_l0_dispatch_nb(vk, P_SC_PROJ, s_pd_r, &pc_pdr, sizeof(pc_pdr), MAX_DN_R >> 1, N_UNIQ, 1);
                    tf_vk_l0_dispatch_nb(vk, P_Q4_M2, s_shd, &pc_sd, sizeof(pc_sd), (D + 7) / 8, 1, 1);
                    tf_vk_l0_barrier(vk);
                    tf_vk_l0_dispatch(vk, P_TS_DN_SC, s_dn_r, &pc_dn, sizeof(pc_dn), (D + 7) / 8, N_UNIQ, 1);
                },
                {
                    tf_vk_l0_dispatch(vk, P_SC_PROJ_ROT, s_pd_f, &pc_pdf, sizeof(pc_pdf), MAX_DN_R >> 1, N_UNIQ, 1);
                    tf_vk_l0_dispatch(vk, P_TS_DN_SC_RS, s_dn_f, &pc_dnf, sizeof(pc_dnf), (D + 7) / 8, N_UNIQ + 1, 1);
                });
            BENCH_PAIR("12b. FUSE=2 dn (rot||sc||sh)", 40, 3,
                {},
                {
                    tf_vk_l0_dispatch(vk, P_ROT_F32, s_rm, &pc_rm, sizeof(pc_rm), MI / 128, 2 * TK, 1);
                    tf_vk_l0_dispatch_nb(vk, P_SC_PROJ, s_pd_r, &pc_pdr, sizeof(pc_pdr), MAX_DN_R >> 1, N_UNIQ, 1);
                    tf_vk_l0_dispatch_nb(vk, P_Q4_M2, s_shd, &pc_sd, sizeof(pc_sd), (D + 7) / 8, 1, 1);
                    tf_vk_l0_barrier(vk);
                    tf_vk_l0_dispatch(vk, P_TS_DN_SC, s_dn_r, &pc_dn, sizeof(pc_dn), (D + 7) / 8, N_UNIQ, 1);
                },
                {
                    tf_vk_l0_dispatch_nb(vk, P_ROT_F32, s_rm, &pc_rm, sizeof(pc_rm), MI / 128, 2 * TK, 1);
                    tf_vk_l0_dispatch_nb(vk, P_SC_PROJ_ROT, s_pd_f, &pc_pdf, sizeof(pc_pdf), MAX_DN_R >> 1, N_UNIQ, 1);
                    tf_vk_l0_dispatch_nb(vk, P_Q4_M2, s_shd, &pc_sd, sizeof(pc_sd), (D + 7) / 8, 1, 1);
                    tf_vk_l0_barrier(vk);
                    tf_vk_l0_dispatch(vk, P_TS_DN_SC, s_dn_f2, &pc_dn, sizeof(pc_dn), (D + 7) / 8, N_UNIQ, 1);
                });
        }
    }

    if (g_do_bench) {
        double tp_ref = 0, tp_fus = 0, sg_ref = 0, sg_fus = 0;
        for (int i = 0; i < g_nbench; ++i) {
            BenchRow *r = &g_bench[i];
            /* Exclude 10a/10b from totals since 11/12 already include sc_proj */
            if (strncmp(r->name, "10", 2) == 0) continue;
            double rms = r->ref_us * r->calls_per_step / 1000.0;
            double fms = r->fused_us * r->calls_per_step / 1000.0;
            if (r->sinkguard_only == 0 || r->sinkguard_only == 1) { tp_ref += rms; tp_fus += fms; }
            if (r->sinkguard_only == 0 || r->sinkguard_only == 2) { sg_ref += rms; sg_fus += fms; }
        }
        printf("SUMMARY (40-layer M=2 step, fused kernels only):\n");
        printf("  Twinplane (no sidecars): ref=%6.2f ms  fused=%6.2f ms  delta=%+6.2f ms (%5.2fx)\n",
               tp_ref, tp_fus, tp_fus - tp_ref, tp_ref > 0 ? tp_fus / tp_ref : 0.0);
        printf("  Sinkguard (w/ sidecars): ref=%6.2f ms  fused=%6.2f ms  delta=%+6.2f ms (%5.2fx)\n",
               sg_ref, sg_fus, sg_fus - sg_ref, sg_ref > 0 ? sg_fus / sg_ref : 0.0);
    }

    tf_vk_l0_close(vk);
    printf("ALL 12 FUSED DECODE SHADERS: 100%% BIT-EXACT!\n");
    return 0;
}
