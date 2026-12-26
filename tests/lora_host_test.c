/* Host Vulkan GPU-vs-CPU test for runtime LoRA (TF_VK_LORA) at full Qwen4 / Sinkguard shapes:
 *   D=2048, MI=512, VW=4096, NQ*HD=4096, KH=16, VH=32, CH=8192, PW_STRIDE=12352, RANK=32,
 *   effective_scale = 5.6568542495 (rsLoRA alpha=32, rank=32).
 *
 * Verifies:
 *   1. All 6 LoRA module types (in_proj_z slice-only, linear_attn.out_proj, self_attn.o_proj,
 *      shared_expert.down_proj, fused shared_expert.gate_proj + up_proj in both Q4 and Q8)
 *      across n_tok = 1, 2, 3, 4, 18 and non-zero tok_off stripes against FP64 CPU reference.
 *   2. DeltaNet V-head layout alignment end-to-end through gdn_recur_m2:
 *      - Single-head delta on HF V-head 1 (kh=0) in in_proj_z modifies ONLY V-head 1 in b_gdn_in
 *        and ONLY V-head 1 in gdn_recur_m2 output (NOT llama.cpp interleaved index 16!).
 *      - Single-head delta on HF V-head 1 in out_proj reads ONLY V-head 1 from b_gdn_out
 *        (produces exact delta when head 1 is active, and 0-bit diff when head 16 is active!).
 *   3. Chained M=2 indirect dispatch (ts_chain_plan_m2 slots 26..29):
 *      - Hit path matches direct dispatch bit-for-bit (0-bit diff).
 *      - Miss/abort path executes 0 workgroups and leaves outputs 0-bit diff.
 *   4. Unadapted / zero-delta bit-exactness:
 *      - shared_gate_up_act_q4_lora with absent bg_off/bu_off matches shared_gate_up_act_q4_mb
 *        0-bit diff; zero-delta lora_a + lora_b_add leaves Y 0-bit diff.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "../engine/vulkan_m1/vk_layer0.h"

#define D_DIM       2048u
#define MI_DIM      512u
#define KH_DIM      16u
#define VH_DIM      32u
#define HD_V        128u
#define VW_DIM      (VH_DIM * HD_V)          /* 4096 */
#define CH_DIM      (KH_DIM * 256u + VW_DIM) /* 8192 */
#define PW_STRIDE   12352u
#define LORA_RANK   32u
#define LORA_SCALE  5.6568542495f
#define ABSENT_OFF  0xFFFFFFFFu

typedef struct {
    uint32_t k, rank, a_off, h_off, x_stride, n_tok, tok_off;
    float scale;
} PcLoraA;

typedef struct {
    uint32_t k, rank0, rank1, a_off0, a_off1, h_off0, h_off1, x_stride, n_tok, tok_off;
    float scale;
} PcLoraAPair;

typedef struct {
    uint32_t out_dim, rank, b_off, h_off, y_off, y_stride, n_tok, tok_off;
} PcLoraBAdd;

typedef struct {
    uint32_t n, k, n_tok, ranks, bg_off, bu_off, hg_off, hu_off;
} PcShGuaLora;

typedef struct {
    uint32_t n, k, n_tok;
} PcShGuaMb;

typedef struct {
    uint32_t n, k, out_off, act, streams, y_stride;
} PcQ4M2;

typedef struct {
    uint32_t n, k, out_off, act, streams, y_stride;
    uint32_t rank, b_off, h_off, lora_y0, lora_y1;
} PcQ4M2Lora;

typedef struct {
    uint32_t hidden, streams, do_wb, round_hf;
    float eps;
    uint32_t inj_stride, tok_off;
} PcWbNormM2;

typedef struct {
    uint32_t hidden, streams, do_wb, round_hf;
    float eps;
    uint32_t inj_stride, tok_off;
    uint32_t rank, b_off, h_off;
} PcWbNormM2Lora;

typedef struct {
    uint32_t keys, values, gate_sig, norm_mid;
    float eps;
    uint32_t cur_bank, x_stride, has_pending;
} PcGdnRecurM2;

typedef struct {
    uint32_t keys, values, gate_sig, norm_mid;
    float eps;
    uint32_t cur_bank, x_stride, has_pending;
    uint32_t lora_rank, lora_b_off, lora_h_off;
} PcGdnRecurM2Lora;

typedef struct {
    uint32_t layer, slot, topk, pick_stride;
    uint32_t D, MI, S, LR, CH, VH, NQ, NKV, NE;
    uint32_t gdn_proj_gx, qsa_qkv_gx, rot_in, rot_mid, sc_gu_gx, sc_dn_gx, lora_rank;
    uint32_t body_flags, lm_spec_gx, attn_rot_gx, ple_rot_gx, sh_gua_lora_gx;
} PcChainPlanM2;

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

static uint32_t rng_st = 0x20261223u;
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
static float cut_bf16(float x) { return bf16_to_f32(f32_to_bf16(x)); }
static float tf_silu_f(float x) {
    float e = expf(-fabsf(x));
    return (x < 0.0f ? x * e : x) / (1.0f + e);
}

static void fill_bf16(uint16_t *p, size_t n, float lo, float hi) {
    for (size_t i = 0; i < n; ++i) p[i] = f32_to_bf16(randf(lo, hi));
}
static void fill_f32(float *p, size_t n, float lo, float hi) {
    for (size_t i = 0; i < n; ++i) p[i] = randf(lo, hi);
}
static void transpose_b(const float *b_row, float *b_t, uint32_t out_dim, uint32_t rank) {
    for (uint32_t j = 0; j < out_dim; ++j)
        for (uint32_t r = 0; r < rank; ++r)
            b_t[r * out_dim + j] = b_row[j * rank + r];
}

static void cpu_linear_lora_ref(
    const uint16_t *x, const float *A, const float *B_row,
    uint16_t *y, uint32_t in_dim, uint32_t out_dim, uint32_t rank,
    uint32_t x_stride, uint32_t y_off, uint32_t y_stride,
    uint32_t n_tok, uint32_t tok_off, float scale,
    double *out_h /* optional [n_tok * rank] */)
{
    double h[64];
    for (uint32_t t = 0; t < n_tok; ++t) {
        const uint16_t *xr = x + (size_t)(tok_off + t) * x_stride;
        for (uint32_t r = 0; r < rank; ++r) {
            double acc = 0.0;
            const float *ar = A + (size_t)r * in_dim;
            for (uint32_t k = 0; k < in_dim; ++k) acc += (double)ar[k] * (double)bf16_to_f32(xr[k]);
            h[r] = acc * (double)scale;
            if (out_h) out_h[(size_t)t * rank + r] = h[r];
        }
        uint16_t *yr = y + (size_t)(tok_off + t) * y_stride + y_off;
        for (uint32_t j = 0; j < out_dim; ++j) {
            double acc = 0.0;
            const float *br = B_row + (size_t)j * rank;
            for (uint32_t r = 0; r < rank; ++r) acc += (double)br[r] * h[r];
            yr[j] = f32_to_bf16((float)((double)bf16_to_f32(yr[j]) + acc));
        }
    }
}

static size_t count_u16_diffs(const uint16_t *a, const uint16_t *b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) if (a[i] != b[i]) d++;
    return d;
}

static double rel_l2_bf16(const uint16_t *got, const uint16_t *ref, size_t n, float *max_abs_out) {
    double num = 0.0, den = 0.0;
    float ma = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float g = bf16_to_f32(got[i]);
        float r = bf16_to_f32(ref[i]);
        float e = fabsf(g - r);
        if (e > ma) ma = e;
        num += (double)(g - r) * (double)(g - r);
        den += (double)r * (double)r;
    }
    if (max_abs_out) *max_abs_out = ma;
    return sqrt(num / (den > 1e-30 ? den : 1e-30));
}

static int test_linear_module(
    void *vk, const char *label,
    uint32_t in_dim, uint32_t out_dim, uint32_t rank,
    uint32_t x_stride, uint32_t y_off, uint32_t y_stride,
    uint32_t total_tok, uint32_t n_tok, uint32_t tok_off,
    float scale)
{
    void *p_x = NULL, *p_w = NULL, *p_h = NULL, *p_y = NULL;
    size_t a_elems = (size_t)rank * in_dim;
    size_t b_elems = (size_t)out_dim * rank;
    int32_t bx = tf_vk_l0_alloc(vk, (size_t)total_tok * x_stride * 2, &p_x);
    int32_t bw = tf_vk_l0_alloc(vk, (a_elems + b_elems) * 4, &p_w);
    int32_t bh = tf_vk_l0_alloc(vk, (size_t)n_tok * rank * 4, &p_h);
    int32_t by = tf_vk_l0_alloc(vk, (size_t)total_tok * y_stride * 2, &p_y);
    if (bx < 0 || bw < 0 || bh < 0 || by < 0) { fprintf(stderr, "alloc failed (%s)\n", label); return 1; }

    uint16_t *X = (uint16_t *)p_x;
    float *W = (float *)p_w;
    float *H = (float *)p_h;
    uint16_t *Y = (uint16_t *)p_y;

    float *A = W;
    float *B_t = W + a_elems;
    float *B_row = (float *)malloc(b_elems * sizeof(float));
    uint16_t *Y_orig = (uint16_t *)malloc((size_t)total_tok * y_stride * sizeof(uint16_t));
    uint16_t *Y_ref = (uint16_t *)malloc((size_t)total_tok * y_stride * sizeof(uint16_t));
    double *H_ref = (double *)malloc((size_t)n_tok * rank * sizeof(double));

    fill_bf16(X, (size_t)total_tok * x_stride, -0.5f, 0.5f);
    fill_f32(A, a_elems, -0.02f, 0.02f);
    fill_f32(B_row, b_elems, -0.02f, 0.02f);
    transpose_b(B_row, B_t, out_dim, rank);
    fill_bf16(Y_orig, (size_t)total_tok * y_stride, -0.5f, 0.5f);
    memcpy(Y, Y_orig, (size_t)total_tok * y_stride * sizeof(uint16_t));
    memcpy(Y_ref, Y_orig, (size_t)total_tok * y_stride * sizeof(uint16_t));

    cpu_linear_lora_ref(X, A, B_row, Y_ref, in_dim, out_dim, rank, x_stride, y_off, y_stride, n_tok, tok_off, scale, H_ref);

    int32_t sa = tf_vk_l0_make_set(vk, VK_PIPE_LORA_A, (int32_t[]){ bx, bw, bh }, 3);
    int32_t sb = tf_vk_l0_make_set(vk, VK_PIPE_LORA_B_ADD, (int32_t[]){ bh, bw, by }, 3);
    if (sa < 0 || sb < 0) { fprintf(stderr, "make_set failed (%s)\n", label); return 1; }

    PcLoraA pca = { in_dim, rank, 0u, 0u, x_stride, n_tok, tok_off, scale };
    PcLoraBAdd pcb = { out_dim, rank, (uint32_t)a_elems, 0u, y_off, y_stride, n_tok, tok_off };
    uint32_t gy = (n_tok + 3u) / 4u;
    if (tf_vk_l0_begin(vk) != 0) return 1;
    tf_vk_l0_dispatch(vk, VK_PIPE_LORA_A, sa, &pca, sizeof(pca), rank, gy, 1);
    tf_vk_l0_dispatch(vk, VK_PIPE_LORA_B_ADD, sb, &pcb, sizeof(pcb), (out_dim + 63u) / 64u, gy, 1);
    if (tf_vk_l0_submit_wait(vk) != 0) return 1;

    /* Check intermediate H in F32 */
    double h_max_err = 0.0;
    for (size_t i = 0; i < (size_t)n_tok * rank; ++i) {
        double e = fabs((double)H[i] - H_ref[i]);
        if (e > h_max_err) h_max_err = e;
    }

    /* Check untouched tokens and slices outside [y_off, y_off + out_dim) are 0-bit diff! */
    size_t outside_diffs = 0;
    for (uint32_t t = 0; t < total_tok; ++t) {
        for (uint32_t j = 0; j < y_stride; ++j) {
            int in_range = (t >= tok_off && t < tok_off + n_tok && j >= y_off && j < y_off + out_dim);
            if (!in_range && Y[(size_t)t * y_stride + j] != Y_orig[(size_t)t * y_stride + j]) outside_diffs++;
        }
    }

    /* Check active slice vs FP64 CPU reference */
    double num = 0.0, den = 0.0;
    float max_abs = 0.0f;
    size_t changed = 0;
    for (uint32_t t = tok_off; t < tok_off + n_tok; ++t) {
        for (uint32_t j = 0; j < out_dim; ++j) {
            size_t idx = (size_t)t * y_stride + y_off + j;
            if (Y[idx] != Y_orig[idx]) changed++;
            float g = bf16_to_f32(Y[idx]);
            float r = bf16_to_f32(Y_ref[idx]);
            float e = fabsf(g - r);
            if (e > max_abs) max_abs = e;
            num += (double)(g - r) * (double)(g - r);
            den += (double)r * (double)r;
        }
    }
    double rel = sqrt(num / (den > 1e-30 ? den : 1e-30));

    int fail = (h_max_err > 1e-4) || (outside_diffs != 0) || (rel > 2e-3) || (scale != 0.0f && changed == 0);
    printf("  %-34s n_tok=%2u off=%u h_err=%.2e rel_l2=%.2e max_abs=%.2e outside_diffs=%zu %s\n",
           label, n_tok, tok_off, h_max_err, rel, max_abs, outside_diffs, fail ? "FAIL" : "OK");

    free(B_row);
    free(Y_orig);
    free(Y_ref);
    free(H_ref);
    return fail;
}

static int test_shared_gua_lora(void *vk, uint32_t n_tok) {
    const uint32_t N = MI_DIM, K = D_DIM, R = LORA_RANK;
    const uint32_t G = K / 64u;
    void *p_x = NULL, *p_wg = NULL, *p_sg = NULL, *p_bg = NULL;
    void *p_wu = NULL, *p_su = NULL, *p_bu = NULL;
    void *p_y_lora = NULL, *p_y_base = NULL, *p_lw = NULL, *p_lh = NULL;

    int32_t bx = tf_vk_l0_alloc(vk, (size_t)n_tok * K * 2, &p_x);
    int32_t bwg = tf_vk_l0_alloc(vk, (size_t)N * K / 2, &p_wg);
    int32_t bsg = tf_vk_l0_alloc(vk, (size_t)N * G * 2, &p_sg);
    int32_t bbg = tf_vk_l0_alloc(vk, (size_t)N * G * 2, &p_bg);
    int32_t bwu = tf_vk_l0_alloc(vk, (size_t)N * K / 2, &p_wu);
    int32_t bsu = tf_vk_l0_alloc(vk, (size_t)N * G * 2, &p_su);
    int32_t bbu = tf_vk_l0_alloc(vk, (size_t)N * G * 2, &p_bu);
    int32_t by_lora = tf_vk_l0_alloc(vk, (size_t)n_tok * N * 2, &p_y_lora);
    int32_t by_base = tf_vk_l0_alloc(vk, (size_t)n_tok * N * 2, &p_y_base);

    size_t ag_off = 0;
    size_t bg_off = ag_off + (size_t)R * K;
    size_t au_off = bg_off + (size_t)N * R;
    size_t bu_off = au_off + (size_t)R * K;
    size_t tot_w = bu_off + (size_t)N * R;
    uint32_t h_half = n_tok * R;

    int32_t blw = tf_vk_l0_alloc(vk, tot_w * 4, &p_lw);
    int32_t blh = tf_vk_l0_alloc(vk, 2u * (size_t)h_half * 4, &p_lh);
    if (bx < 0 || bwg < 0 || by_lora < 0 || by_base < 0 || blw < 0 || blh < 0) return 1;

    uint16_t *X = (uint16_t *)p_x;
    uint32_t *WG8 = (uint32_t *)p_wg, *WU8 = (uint32_t *)p_wu;
    uint16_t *SG = (uint16_t *)p_sg, *BG = (uint16_t *)p_bg;
    uint16_t *SU = (uint16_t *)p_su, *BU = (uint16_t *)p_bu;
    float *LW = (float *)p_lw;

    fill_bf16(X, (size_t)n_tok * K, -0.5f, 0.5f);
    for (size_t i = 0; i < (size_t)N * (K / 8u); ++i) { WG8[i] = xorshift32(); WU8[i] = xorshift32(); }
    fill_bf16(SG, (size_t)N * G, 0.001f, 0.02f);
    fill_bf16(BG, (size_t)N * G, -0.15f, 0.05f);
    fill_bf16(SU, (size_t)N * G, 0.001f, 0.02f);
    fill_bf16(BU, (size_t)N * G, -0.15f, 0.05f);
    fill_f32(LW, tot_w, -0.02f, 0.02f);

    int32_t sa = tf_vk_l0_make_set(vk, VK_PIPE_LORA_A, (int32_t[]){ bx, blw, blh }, 3);
    int32_t s_gua_lora = tf_vk_l0_make_set(vk, VK_PIPE_SHARED_GUA_Q4_LORA,
        (int32_t[]){ bx, bwg, bsg, bbg, bwu, bsu, bbu, by_lora, blw, blh }, 10);
    int32_t s_gua_base = tf_vk_l0_make_set(vk, VK_PIPE_SHARED_GUA_Q4_MB,
        (int32_t[]){ bx, bwg, bsg, bbg, bwu, bsu, bbu, by_base }, 8);

    uint32_t gy = (n_tok + 3u) / 4u;

    /* 1. Verify no-LoRA (absent bg_off/bu_off) is 0-bit diff with shared_gate_up_act_q4_mb */
    PcShGuaMb pc_mb = { N, K, n_tok };
    PcShGuaLora pc_no_lora = { N, K, n_tok, 0u, ABSENT_OFF, ABSENT_OFF, 0u, h_half };
    if (tf_vk_l0_begin(vk) != 0) return 1;
    tf_vk_l0_dispatch(vk, VK_PIPE_SHARED_GUA_Q4_MB, s_gua_base, &pc_mb, sizeof(pc_mb), (N + 3u) / 4u, gy, 1);
    tf_vk_l0_dispatch(vk, VK_PIPE_SHARED_GUA_Q4_LORA, s_gua_lora, &pc_no_lora, sizeof(pc_no_lora), (N + 3u) / 4u, gy, 1);
    if (tf_vk_l0_submit_wait(vk) != 0) return 1;
    size_t no_lora_diffs = count_u16_diffs((uint16_t *)p_y_lora, (uint16_t *)p_y_base, (size_t)n_tok * N);

    /* 2. Verify active gate_proj + up_proj LoRA against exact FP64 CPU reference */
    PcLoraA pc_ag = { K, R, (uint32_t)ag_off, 0u, K, n_tok, 0u, LORA_SCALE };
    PcLoraA pc_au = { K, R, (uint32_t)au_off, h_half, K, n_tok, 0u, LORA_SCALE };
    PcShGuaLora pc_lora = { N, K, n_tok, R | (R << 16), (uint32_t)bg_off, (uint32_t)bu_off, 0u, h_half };
    if (tf_vk_l0_begin(vk) != 0) return 1;
    tf_vk_l0_dispatch_nb(vk, VK_PIPE_LORA_A, sa, &pc_ag, sizeof(pc_ag), R, gy, 1);
    tf_vk_l0_dispatch_nb(vk, VK_PIPE_LORA_A, sa, &pc_au, sizeof(pc_au), R, gy, 1);
    tf_vk_l0_barrier(vk);
    tf_vk_l0_dispatch(vk, VK_PIPE_SHARED_GUA_Q4_LORA, s_gua_lora, &pc_lora, sizeof(pc_lora), (N + 3u) / 4u, gy, 1);
    if (tf_vk_l0_submit_wait(vk) != 0) return 1;

    uint16_t *Y_ref = (uint16_t *)malloc((size_t)n_tok * N * sizeof(uint16_t));
    double hg[64], hu[64];
    const float *Ag = LW + ag_off, *Bg = LW + bg_off, *Au = LW + au_off, *Bu = LW + bu_off;
    for (uint32_t t = 0; t < n_tok; ++t) {
        const uint16_t *xr = X + (size_t)t * K;
        for (uint32_t r = 0; r < R; ++r) {
            double ag = 0.0, au = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                double xv = (double)bf16_to_f32(xr[k]);
                ag += (double)Ag[(size_t)r * K + k] * xv;
                au += (double)Au[(size_t)r * K + k] * xv;
            }
            hg[r] = ag * (double)LORA_SCALE;
            hu[r] = au * (double)LORA_SCALE;
        }
        for (uint32_t c = 0; c < N; ++c) {
            double tg = 0.0, tu = 0.0;
            for (uint32_t g = 0; g < G; ++g) {
                float scg = bf16_to_f32(SG[(size_t)c * G + g]);
                float big = bf16_to_f32(BG[(size_t)c * G + g]);
                float scu = bf16_to_f32(SU[(size_t)c * G + g]);
                float biu = bf16_to_f32(BU[(size_t)c * G + g]);
                double sg_acc = 0.0, su_acc = 0.0, asum = 0.0;
                for (uint32_t w = 0; w < 8u; ++w) {
                    uint32_t wgw = WG8[(size_t)c * (K / 8u) + g * 8u + w];
                    uint32_t wuw = WU8[(size_t)c * (K / 8u) + g * 8u + w];
                    for (uint32_t nb = 0; nb < 8u; ++nb) {
                        double xv = (double)bf16_to_f32(xr[g * 64u + w * 8u + nb]);
                        asum += xv;
                        sg_acc += (double)((wgw >> (nb * 4u)) & 15u) * xv;
                        su_acc += (double)((wuw >> (nb * 4u)) & 15u) * xv;
                    }
                }
                tg += sg_acc * (double)scg + (double)big * asum;
                tu += su_acc * (double)scu + (double)biu * asum;
            }
            for (uint32_t r = 0; r < R; ++r) {
                tg += (double)Bg[(size_t)c * R + r] * hg[r];
                tu += (double)Bu[(size_t)c * R + r] * hu[r];
            }
            float gv = cut_bf16((float)tg);
            float uv = cut_bf16((float)tu);
            Y_ref[(size_t)t * N + c] = f32_to_bf16(cut_bf16(tf_silu_f(gv)) * uv);
        }
    }

    float max_abs = 0.0f;
    double rel = rel_l2_bf16((uint16_t *)p_y_lora, Y_ref, (size_t)n_tok * N, &max_abs);
    size_t delta_vs_base = count_u16_diffs((uint16_t *)p_y_lora, (uint16_t *)p_y_base, (size_t)n_tok * N);
    int fail = (no_lora_diffs != 0) || (rel > 2e-3) || (delta_vs_base == 0);
    printf("  %-34s n_tok=%2u no_lora_diffs=%zu rel_l2=%.2e max_abs=%.2e changed=%zu %s\n",
           "shared_expert.gate+up (Q4 fused)", n_tok, no_lora_diffs, rel, max_abs, delta_vs_base, fail ? "FAIL" : "OK");
    free(Y_ref);
    return fail;
}

static int test_shared_gua_q8_lora(void *vk, uint32_t n_tok) {
    const uint32_t N = MI_DIM, K = D_DIM, R = LORA_RANK, G = K / 64u;
    void *p_x = NULL, *p_wg = NULL, *p_sg = NULL, *p_bg = NULL;
    void *p_wu = NULL, *p_su = NULL, *p_bu = NULL;
    void *p_y = NULL, *p_lw = NULL, *p_lh = NULL;

    int32_t bx = tf_vk_l0_alloc(vk, (size_t)n_tok * K * 2, &p_x);
    int32_t bwg = tf_vk_l0_alloc(vk, (size_t)N * K, &p_wg);
    int32_t bsg = tf_vk_l0_alloc(vk, (size_t)N * G * 2, &p_sg);
    int32_t bbg = tf_vk_l0_alloc(vk, (size_t)N * G * 2, &p_bg);
    int32_t bwu = tf_vk_l0_alloc(vk, (size_t)N * K, &p_wu);
    int32_t bsu = tf_vk_l0_alloc(vk, (size_t)N * G * 2, &p_su);
    int32_t bbu = tf_vk_l0_alloc(vk, (size_t)N * G * 2, &p_bu);
    int32_t by = tf_vk_l0_alloc(vk, (size_t)n_tok * N * 2, &p_y);

    size_t ag_off = 0, bg_off = (size_t)R * K;
    size_t au_off = bg_off + (size_t)N * R, bu_off = au_off + (size_t)R * K;
    size_t tot_w = bu_off + (size_t)N * R;
    uint32_t h_half = n_tok * R;
    int32_t blw = tf_vk_l0_alloc(vk, tot_w * 4, &p_lw);
    int32_t blh = tf_vk_l0_alloc(vk, 2u * (size_t)h_half * 4, &p_lh);
    if (bx < 0 || bwg < 0 || by < 0 || blw < 0 || blh < 0) return 1;

    uint16_t *X = (uint16_t *)p_x;
    uint8_t *WG = (uint8_t *)p_wg, *WU = (uint8_t *)p_wu;
    uint16_t *SG = (uint16_t *)p_sg, *BG = (uint16_t *)p_bg;
    uint16_t *SU = (uint16_t *)p_su, *BU = (uint16_t *)p_bu;
    float *LW = (float *)p_lw;

    fill_bf16(X, (size_t)n_tok * K, -0.5f, 0.5f);
    for (size_t i = 0; i < (size_t)N * K; ++i) { WG[i] = (uint8_t)(xorshift32() & 255u); WU[i] = (uint8_t)(xorshift32() & 255u); }
    fill_bf16(SG, (size_t)N * G, 0.0002f, 0.002f);
    fill_bf16(BG, (size_t)N * G, -0.25f, 0.05f);
    fill_bf16(SU, (size_t)N * G, 0.0002f, 0.002f);
    fill_bf16(BU, (size_t)N * G, -0.25f, 0.05f);
    fill_f32(LW, tot_w, -0.02f, 0.02f);

    int32_t sa = tf_vk_l0_make_set(vk, VK_PIPE_LORA_A, (int32_t[]){ bx, blw, blh }, 3);
    int32_t s_gua = tf_vk_l0_make_set(vk, VK_PIPE_SHARED_GUA_LORA,
        (int32_t[]){ bx, bwg, bsg, bbg, bwu, bsu, bbu, by, blw, blh }, 10);

    uint32_t gy = (n_tok + 3u) / 4u;
    PcLoraA pc_ag = { K, R, (uint32_t)ag_off, 0u, K, n_tok, 0u, LORA_SCALE };
    PcLoraA pc_au = { K, R, (uint32_t)au_off, h_half, K, n_tok, 0u, LORA_SCALE };
    PcShGuaLora pc_lora = { N, K, n_tok, R | (R << 16), (uint32_t)bg_off, (uint32_t)bu_off, 0u, h_half };
    if (tf_vk_l0_begin(vk) != 0) return 1;
    tf_vk_l0_dispatch_nb(vk, VK_PIPE_LORA_A, sa, &pc_ag, sizeof(pc_ag), R, gy, 1);
    tf_vk_l0_dispatch_nb(vk, VK_PIPE_LORA_A, sa, &pc_au, sizeof(pc_au), R, gy, 1);
    tf_vk_l0_barrier(vk);
    tf_vk_l0_dispatch(vk, VK_PIPE_SHARED_GUA_LORA, s_gua, &pc_lora, sizeof(pc_lora), (N + 7u) / 8u, n_tok, 1);
    if (tf_vk_l0_submit_wait(vk) != 0) return 1;

    uint16_t *Y_ref = (uint16_t *)malloc((size_t)n_tok * N * sizeof(uint16_t));
    double hg[64], hu[64];
    const float *Ag = LW + ag_off, *Bg = LW + bg_off, *Au = LW + au_off, *Bu = LW + bu_off;
    for (uint32_t t = 0; t < n_tok; ++t) {
        const uint16_t *xr = X + (size_t)t * K;
        for (uint32_t r = 0; r < R; ++r) {
            double ag = 0.0, au = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                double xv = (double)bf16_to_f32(xr[k]);
                ag += (double)Ag[(size_t)r * K + k] * xv;
                au += (double)Au[(size_t)r * K + k] * xv;
            }
            hg[r] = ag * (double)LORA_SCALE;
            hu[r] = au * (double)LORA_SCALE;
        }
        for (uint32_t c = 0; c < N; ++c) {
            double tg = 0.0, tu = 0.0;
            for (uint32_t g = 0; g < G; ++g) {
                double scg = bf16_to_f32(SG[(size_t)c * G + g]), big = bf16_to_f32(BG[(size_t)c * G + g]);
                double scu = bf16_to_f32(SU[(size_t)c * G + g]), biu = bf16_to_f32(BU[(size_t)c * G + g]);
                for (uint32_t k = 0; k < 64u; ++k) {
                    double xv = bf16_to_f32(xr[g * 64u + k]);
                    tg += xv * ((double)WG[(size_t)c * K + g * 64u + k] * scg + big);
                    tu += xv * ((double)WU[(size_t)c * K + g * 64u + k] * scu + biu);
                }
            }
            for (uint32_t r = 0; r < R; ++r) {
                tg += (double)Bg[(size_t)c * R + r] * hg[r];
                tu += (double)Bu[(size_t)c * R + r] * hu[r];
            }
            float gv = cut_bf16((float)tg);
            float uv = cut_bf16((float)tu);
            Y_ref[(size_t)t * N + c] = f32_to_bf16(cut_bf16(tf_silu_f(gv)) * uv);
        }
    }
    float max_abs = 0.0f;
    double rel = rel_l2_bf16((uint16_t *)p_y, Y_ref, (size_t)n_tok * N, &max_abs);
    int fail = (rel > 2e-3);
    printf("  %-34s n_tok=%2u rel_l2=%.2e max_abs=%.2e %s\n",
           "shared_expert.gate+up (Q8 fused)", n_tok, rel, max_abs, fail ? "FAIL" : "OK");
    free(Y_ref);
    return fail;
}

/* End-to-end V-head alignment test:
 * In HF grouped order (used natively by gdn_recur*.comp: kh = head / (VH / KH)):
 *   - V-head 1 belongs to key head kh = 0 (NOT llama.cpp interleaved index 16 which belongs to kh = 8!).
 * We inject a single-head delta ONLY on HF V-head 1 in in_proj_z and out_proj, run through real gdn_recur_m2,
 * and verify:
 *   (a) in_proj_z delta lands ONLY on V-head 1 in b_gdn_in (0 diffs on V-head 0, V-head 16, qkv, b, a).
 *   (b) gdn_recur_m2 output changes ONLY on V-head 1 (driven by kh=0 query/key), 0 diffs on all other 31 heads!
 *   (c) out_proj LoRA with weight ONLY on HF V-head 1 fires when V-head 1 is non-zero, and produces exact 0-bit diff
 *       when ONLY V-head 16 (the llama.cpp interleaved partner!) is non-zero!
 */
static int test_vhead_alignment_e2e(void *vk) {
    const uint32_t TARGET_HEAD = 1u;   /* HF (kh=0, g=1); llama.cpp interleaved would misplace this at head 16! */
    const uint32_t WRONG_HEAD = 16u;   /* llama.cpp interleaved index for (kh=0, g=1), which in HF is (kh=8, g=0) */
    const uint32_t N_TOK = 2u;
    const uint32_t R = LORA_RANK;

    void *p_x = NULL, *p_gdn_in = NULL, *p_front = NULL, *p_state = NULL;
    void *p_alog = NULL, *p_dt = NULL, *p_norm = NULL, *p_out_base = NULL, *p_out_lora = NULL, *p_undo = NULL;
    void *p_lw = NULL, *p_lh = NULL, *p_branch = NULL;

    int32_t bx = tf_vk_l0_alloc(vk, N_TOK * D_DIM * 2, &p_x);
    int32_t b_gin = tf_vk_l0_alloc(vk, N_TOK * PW_STRIDE * 2, &p_gdn_in);
    int32_t b_fr = tf_vk_l0_alloc(vk, N_TOK * CH_DIM * 4, &p_front);
    int32_t b_st = tf_vk_l0_alloc(vk, 2u * VH_DIM * 128u * 128u * 4, &p_state);
    int32_t b_al = tf_vk_l0_alloc(vk, VH_DIM * 4, &p_alog);
    int32_t b_dt = tf_vk_l0_alloc(vk, VH_DIM * 4, &p_dt);
    int32_t b_nm = tf_vk_l0_alloc(vk, 128u * 4, &p_norm);
    int32_t b_ob = tf_vk_l0_alloc(vk, N_TOK * VW_DIM * 2, &p_out_base);
    int32_t b_ol = tf_vk_l0_alloc(vk, N_TOK * VW_DIM * 2, &p_out_lora);
    int32_t b_un = tf_vk_l0_alloc(vk, VH_DIM * 260u * 4, &p_undo);

    size_t iz_a_off = 0;
    size_t iz_b_off = iz_a_off + (size_t)R * D_DIM;
    size_t op_a_off = iz_b_off + (size_t)VW_DIM * R;
    size_t op_b_off = op_a_off + (size_t)R * VW_DIM;
    size_t tot_w = op_b_off + (size_t)D_DIM * R;
    int32_t blw = tf_vk_l0_alloc(vk, tot_w * 4, &p_lw);
    int32_t blh = tf_vk_l0_alloc(vk, N_TOK * R * 4, &p_lh);
    int32_t b_br = tf_vk_l0_alloc(vk, N_TOK * D_DIM * 2, &p_branch);
    if (bx < 0 || b_gin < 0 || b_fr < 0 || b_st < 0 || b_ob < 0 || b_ol < 0 || blw < 0 || b_br < 0) return 1;

    uint16_t *X = (uint16_t *)p_x;
    uint16_t *GIN = (uint16_t *)p_gdn_in;
    float *FR = (float *)p_front;
    float *ST = (float *)p_state;
    float *AL = (float *)p_alog;
    float *DT = (float *)p_dt;
    float *NM = (float *)p_norm;
    float *LW = (float *)p_lw;

    fill_bf16(X, N_TOK * D_DIM, 0.25f, 0.75f);
    memset(GIN, 0, N_TOK * PW_STRIDE * 2);
    memset(FR, 0, N_TOK * CH_DIM * 4);
    memset(ST, 0, 2u * VH_DIM * 128u * 128u * 4);
    for (uint32_t h = 0; h < VH_DIM; ++h) { AL[h] = -1.0f; DT[h] = 0.0f; }
    for (uint32_t d = 0; d < 128u; ++d) NM[d] = 1.0f;

    /* Activate Q and K ONLY on key head kh = 0 (which pairs with V-heads 0 and 1 in HF grouped order!),
     * and set V = 1.0 across all 32 value heads, base z = 0.0 across all 32 value heads. */
    for (uint32_t t = 0; t < N_TOK; ++t) {
        float *ft = FR + (size_t)t * CH_DIM;
        for (uint32_t d = 0; d < 128u; ++d) {
            ft[0u * 128u + d] = 0.25f;                    /* q[kh=0] */
            ft[KH_DIM * 128u + 0u * 128u + d] = 0.25f;    /* k[kh=0] */
        }
        for (uint32_t h = 0; h < VH_DIM; ++h) {
            for (uint32_t d = 0; d < 128u; ++d) ft[2u * KH_DIM * 128u + h * 128u + d] = 1.0f;
        }
        /* Non-zero beta/a */
        for (uint32_t h = 0; h < VH_DIM; ++h) {
            GIN[t * PW_STRIDE + CH_DIM + VW_DIM + h] = f32_to_bf16(1.0f);
            GIN[t * PW_STRIDE + CH_DIM + VW_DIM + VH_DIM + h] = f32_to_bf16(0.0f);
        }
    }

    /* Build single-head in_proj_z LoRA targeting ONLY HF V-head TARGET_HEAD (=1) */
    memset(LW, 0, tot_w * 4);
    float *iz_A = LW + iz_a_off;
    float *iz_Bt = LW + iz_b_off;
    for (uint32_t k = 0; k < D_DIM; ++k) iz_A[0u * D_DIM + k] = 0.002f;
    for (uint32_t d = 0; d < HD_V; ++d) iz_Bt[0u * VW_DIM + TARGET_HEAD * HD_V + d] = 0.5f;

    /* Build single-head out_proj LoRA reading ONLY HF V-head TARGET_HEAD (=1) */
    float *op_A = LW + op_a_off;
    float *op_Bt = LW + op_b_off;
    for (uint32_t d = 0; d < HD_V; ++d) op_A[0u * VW_DIM + TARGET_HEAD * HD_V + d] = 0.02f;
    for (uint32_t j = 0; j < D_DIM; ++j) op_Bt[0u * D_DIM + j] = 0.1f + 0.0001f * (float)j;

    int32_t s_recur_base = tf_vk_l0_make_set(vk, VK_PIPE_GDN_RECUR_M2,
        (int32_t[]){ b_gin, b_fr, b_st, b_al, b_dt, b_nm, b_ob, b_un }, 8);
    int32_t s_recur_lora = tf_vk_l0_make_set(vk, VK_PIPE_GDN_RECUR_M2,
        (int32_t[]){ b_gin, b_fr, b_st, b_al, b_dt, b_nm, b_ol, b_un }, 8);
    int32_t s_iz_a = tf_vk_l0_make_set(vk, VK_PIPE_LORA_A, (int32_t[]){ bx, blw, blh }, 3);
    int32_t s_iz_b = tf_vk_l0_make_set(vk, VK_PIPE_LORA_B_ADD, (int32_t[]){ blh, blw, b_gin }, 3);
    int32_t s_op_a = tf_vk_l0_make_set(vk, VK_PIPE_LORA_A, (int32_t[]){ b_ol, blw, blh }, 3);
    int32_t s_op_b = tf_vk_l0_make_set(vk, VK_PIPE_LORA_B_ADD, (int32_t[]){ blh, blw, b_br }, 3);

    /* Run unadapted gdn_recur_m2 */
    PcGdnRecurM2 pgr = { KH_DIM, VH_DIM, 1u, 1u, 1e-6f, 0u, PW_STRIDE, 0u };
    if (tf_vk_l0_begin(vk) != 0) return 1;
    tf_vk_l0_dispatch(vk, VK_PIPE_GDN_RECUR_M2, s_recur_base, &pgr, sizeof(pgr), VH_DIM, 1, 1);
    if (tf_vk_l0_submit_wait(vk) != 0) return 1;

    /* Reset state, apply in_proj_z LoRA on HF head 1, and run adapted gdn_recur_m2 */
    memset(ST, 0, 2u * VH_DIM * 128u * 128u * 4);
    PcLoraA pc_iza = { D_DIM, R, (uint32_t)iz_a_off, 0u, D_DIM, N_TOK, 0u, LORA_SCALE };
    PcLoraBAdd pc_izb = { VW_DIM, R, (uint32_t)iz_b_off, 0u, CH_DIM, PW_STRIDE, N_TOK, 0u };
    if (tf_vk_l0_begin(vk) != 0) return 1;
    tf_vk_l0_dispatch(vk, VK_PIPE_LORA_A, s_iz_a, &pc_iza, sizeof(pc_iza), R, 1, 1);
    tf_vk_l0_dispatch(vk, VK_PIPE_LORA_B_ADD, s_iz_b, &pc_izb, sizeof(pc_izb), (VW_DIM + 63u) / 64u, 1, 1);
    tf_vk_l0_dispatch(vk, VK_PIPE_GDN_RECUR_M2, s_recur_lora, &pgr, sizeof(pgr), VH_DIM, 1, 1);
    if (tf_vk_l0_submit_wait(vk) != 0) return 1;

    /* Verify ONLY V-head 1 changed in gdn_recur_m2 output (all other 31 heads 0-bit diff!) */
    const uint16_t *OB = (const uint16_t *)p_out_base;
    const uint16_t *OL = (const uint16_t *)p_out_lora;
    size_t target_diffs = 0, other_diffs = 0, wrong_head_z_nonzero = 0;
    for (uint32_t t = 0; t < N_TOK; ++t) {
        for (uint32_t d = 0; d < HD_V; ++d) {
            if (GIN[t * PW_STRIDE + CH_DIM + WRONG_HEAD * HD_V + d] != 0u) wrong_head_z_nonzero++;
        }
        for (uint32_t h = 0; h < VH_DIM; ++h) {
            for (uint32_t d = 0; d < HD_V; ++d) {
                size_t idx = (size_t)t * VW_DIM + h * HD_V + d;
                if (OL[idx] != OB[idx]) {
                    if (h == TARGET_HEAD) target_diffs++;
                    else other_diffs++;
                }
            }
        }
    }

    /* Now test out_proj LoRA:
     * Case 1: only TARGET_HEAD (=1) non-zero in b_out_lora -> branch MUST change and match FP64 ref.
     * Case 2: only WRONG_HEAD (=16) non-zero in b_out_lora -> branch MUST remain exact 0 (0-bit diff)! */
    uint16_t *OL_mut = (uint16_t *)p_out_lora;
    uint16_t *BR = (uint16_t *)p_branch;
    memset(OL_mut, 0, N_TOK * VW_DIM * 2);
    memset(BR, 0, N_TOK * D_DIM * 2);
    for (uint32_t t = 0; t < N_TOK; ++t)
        for (uint32_t d = 0; d < HD_V; ++d)
            OL_mut[t * VW_DIM + TARGET_HEAD * HD_V + d] = f32_to_bf16(0.5f);

    PcLoraA pc_opa = { VW_DIM, R, (uint32_t)op_a_off, 0u, VW_DIM, N_TOK, 0u, LORA_SCALE };
    PcLoraBAdd pc_opb = { D_DIM, R, (uint32_t)op_b_off, 0u, 0u, D_DIM, N_TOK, 0u };
    if (tf_vk_l0_begin(vk) != 0) return 1;
    tf_vk_l0_dispatch(vk, VK_PIPE_LORA_A, s_op_a, &pc_opa, sizeof(pc_opa), R, 1, 1);
    tf_vk_l0_dispatch(vk, VK_PIPE_LORA_B_ADD, s_op_b, &pc_opb, sizeof(pc_opb), (D_DIM + 63u) / 64u, 1, 1);
    if (tf_vk_l0_submit_wait(vk) != 0) return 1;

    /* Expected: H[t, 0] = scale * 128 * 0.02 * 0.5 = scale * 1.28; BR[t, j] = op_Bt[j] * H[t, 0] */
    uint16_t *BR_ref = (uint16_t *)malloc(N_TOK * D_DIM * 2);
    double h0_exp = (double)LORA_SCALE * 128.0 * 0.02 * 0.5;
    for (uint32_t t = 0; t < N_TOK; ++t)
        for (uint32_t j = 0; j < D_DIM; ++j)
            BR_ref[t * D_DIM + j] = f32_to_bf16((float)(h0_exp * (double)op_Bt[j]));
    float op_max_abs = 0.0f;
    double op_rel = rel_l2_bf16(BR, BR_ref, N_TOK * D_DIM, &op_max_abs);
    free(BR_ref);

    /* Case 2: only WRONG_HEAD (=16) active -> must produce exact zero! */
    memset(OL_mut, 0, N_TOK * VW_DIM * 2);
    memset(BR, 0, N_TOK * D_DIM * 2);
    for (uint32_t t = 0; t < N_TOK; ++t)
        for (uint32_t d = 0; d < HD_V; ++d)
            OL_mut[t * VW_DIM + WRONG_HEAD * HD_V + d] = f32_to_bf16(0.5f);

    if (tf_vk_l0_begin(vk) != 0) return 1;
    tf_vk_l0_dispatch(vk, VK_PIPE_LORA_A, s_op_a, &pc_opa, sizeof(pc_opa), R, 1, 1);
    tf_vk_l0_dispatch(vk, VK_PIPE_LORA_B_ADD, s_op_b, &pc_opb, sizeof(pc_opb), (D_DIM + 63u) / 64u, 1, 1);
    if (tf_vk_l0_submit_wait(vk) != 0) return 1;

    size_t wrong_head_branch_nonzero = 0;
    for (size_t i = 0; i < N_TOK * D_DIM; ++i) if (BR[i] != 0u) wrong_head_branch_nonzero++;

    int fail = (target_diffs != N_TOK * HD_V) || (other_diffs != 0) ||
               (wrong_head_z_nonzero != 0) || (op_rel > 1e-3) || (wrong_head_branch_nonzero != 0);
    printf("  %-34s target_diffs=%zu/%u other_diffs=%zu wrong_z=%zu op_rel=%.2e wrong_op=%zu %s\n",
           "V-head HF grouped e2e (head=1)",
           target_diffs, N_TOK * HD_V, other_diffs, wrong_head_z_nonzero, op_rel, wrong_head_branch_nonzero,
           fail ? "FAIL" : "OK");
    return fail;
}

static int test_chain_indirect_lora(void *vk) {
    const uint32_t R = LORA_RANK;
    void *p_picks = NULL, *p_k2s = NULL, *p_union = NULL, *p_ind = NULL;
    void *p_x = NULL, *p_w = NULL, *p_h = NULL, *p_y_dir = NULL, *p_y_ind = NULL;

    int32_t b_picks = tf_vk_l0_alloc(vk, 256, &p_picks);
    int32_t b_k2s = tf_vk_l0_alloc(vk, 40u * 256u * 4, &p_k2s);
    int32_t b_union = tf_vk_l0_alloc(vk, 6u * 256u, &p_union);
    int32_t b_ind = tf_vk_l0_alloc(vk, 6u * 640u, &p_ind);

    size_t a_elems = (size_t)R * D_DIM, b_elems = (size_t)VW_DIM * R;
    int32_t bx = tf_vk_l0_alloc(vk, 2u * D_DIM * 2, &p_x);
    int32_t bw = tf_vk_l0_alloc(vk, (a_elems + b_elems) * 4, &p_w);
    int32_t bh = tf_vk_l0_alloc(vk, 2u * R * 4, &p_h);
    int32_t by_dir = tf_vk_l0_alloc(vk, 2u * PW_STRIDE * 2, &p_y_dir);
    int32_t by_ind = tf_vk_l0_alloc(vk, 2u * PW_STRIDE * 2, &p_y_ind);
    if (b_picks < 0 || b_ind < 0 || bx < 0 || bw < 0 || by_dir < 0 || by_ind < 0) return 1;

    uint32_t *PICKS = (uint32_t *)p_picks;
    int32_t *K2S = (int32_t *)p_k2s;
    for (uint32_t i = 0; i < 40u * 256u; ++i) K2S[i] = -1;
    for (uint32_t i = 0; i < 8u; ++i) {
        PICKS[i] = i;
        PICKS[16u + i] = i + 4u;
        K2S[2u * 256u + i] = (int32_t)i;
        K2S[2u * 256u + i + 4u] = (int32_t)(i + 4u);
    }
    fill_bf16((uint16_t *)p_x, 2u * D_DIM, -0.5f, 0.5f);
    fill_f32((float *)p_w, a_elems + b_elems, -0.02f, 0.02f);
    fill_bf16((uint16_t *)p_y_dir, 2u * PW_STRIDE, -0.5f, 0.5f);
    memcpy(p_y_ind, p_y_dir, 2u * PW_STRIDE * 2);

    int32_t s_plan = tf_vk_l0_make_set(vk, VK_PIPE_TS_CHAIN_PLAN_M2, (int32_t[]){ b_picks, b_k2s, b_union, b_ind }, 4);
    int32_t s_a = tf_vk_l0_make_set(vk, VK_PIPE_LORA_A, (int32_t[]){ bx, bw, bh }, 3);
    int32_t s_b_dir = tf_vk_l0_make_set(vk, VK_PIPE_LORA_B_ADD, (int32_t[]){ bh, bw, by_dir }, 3);
    int32_t s_b_ind = tf_vk_l0_make_set(vk, VK_PIPE_LORA_B_ADD, (int32_t[]){ bh, bw, by_ind }, 3);

    PcChainPlanM2 pcp = {
        .layer = 2u, .slot = 0u, .topk = 8u, .pick_stride = 16u,
        .D = D_DIM, .MI = MI_DIM, .S = 4u, .LR = 256u, .CH = CH_DIM, .VH = VH_DIM,
        .NQ = 16u, .NKV = 2u, .NE = 256u, .gdn_proj_gx = (PW_STRIDE + 7u) / 8u,
        .qsa_qkv_gx = (9216u + 7u) / 8u, .rot_in = 128u, .rot_mid = 128u,
        .sc_gu_gx = 0u, .sc_dn_gx = 0u, .lora_rank = R
    };
    PcLoraA pca = { D_DIM, R, 0u, 0u, D_DIM, 2u, 0u, LORA_SCALE };
    PcLoraBAdd pcb = { VW_DIM, R, (uint32_t)a_elems, 0u, CH_DIM, PW_STRIDE, 2u, 0u };

    /* Hit path: indirect dispatch MUST match direct dispatch 0-bit diff! */
    if (tf_vk_l0_begin(vk) != 0) return 1;
    tf_vk_l0_dispatch_nb(vk, VK_PIPE_TS_CHAIN_PLAN_M2, s_plan, &pcp, sizeof(pcp), 1, 1, 1);
    tf_vk_l0_barrier_ind(vk);
    tf_vk_l0_dispatch_ind(vk, VK_PIPE_LORA_A, s_a, &pca, sizeof(pca), b_ind, 26u * 16u);
    tf_vk_l0_dispatch_ind(vk, VK_PIPE_LORA_B_ADD, s_b_ind, &pcb, sizeof(pcb), b_ind, 29u * 16u);
    tf_vk_l0_dispatch(vk, VK_PIPE_LORA_A, s_a, &pca, sizeof(pca), R, 1, 1);
    tf_vk_l0_dispatch(vk, VK_PIPE_LORA_B_ADD, s_b_dir, &pcb, sizeof(pcb), (VW_DIM + 63u) / 64u, 1, 1);
    if (tf_vk_l0_submit_wait(vk) != 0) return 1;
    size_t hit_diffs = count_u16_diffs((uint16_t *)p_y_dir, (uint16_t *)p_y_ind, 2u * PW_STRIDE);

    /* Miss/abort path: set one expert missing in K2S -> indirect dispatches MUST be 0-workgroup no-ops! */
    K2S[2u * 256u + 3u] = -1;
    uint16_t *Y_snap = (uint16_t *)malloc(2u * PW_STRIDE * 2);
    memcpy(Y_snap, p_y_ind, 2u * PW_STRIDE * 2);
    if (tf_vk_l0_begin(vk) != 0) return 1;
    tf_vk_l0_dispatch_nb(vk, VK_PIPE_TS_CHAIN_PLAN_M2, s_plan, &pcp, sizeof(pcp), 1, 1, 1);
    tf_vk_l0_barrier_ind(vk);
    tf_vk_l0_dispatch_ind(vk, VK_PIPE_LORA_A, s_a, &pca, sizeof(pca), b_ind, 26u * 16u);
    tf_vk_l0_dispatch_ind(vk, VK_PIPE_LORA_B_ADD, s_b_ind, &pcb, sizeof(pcb), b_ind, 29u * 16u);
    if (tf_vk_l0_submit_wait(vk) != 0) return 1;
    size_t abort_diffs = count_u16_diffs(Y_snap, (uint16_t *)p_y_ind, 2u * PW_STRIDE);
    free(Y_snap);

    int fail = (hit_diffs != 0) || (abort_diffs != 0);
    printf("  %-34s hit_diffs=%zu abort_diffs=%zu %s\n",
           "chained M2 indirect LoRA (slots)", hit_diffs, abort_diffs, fail ? "FAIL" : "OK");
    return fail;
}

static size_t count_f32_bit_diffs(const float *a, const float *b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua, ub;
        memcpy(&ua, &a[i], 4);
        memcpy(&ub, &b[i], 4);
        if (ua != ub) d++;
    }
    return d;
}

static int test_lora_a_pair_bitexact(void *vk, uint32_t n_tok, uint32_t r0, uint32_t r1) {
    const uint32_t K = D_DIM;
    void *p_x = NULL, *p_w = NULL, *p_h_sep = NULL, *p_h_pair = NULL;
    size_t a0_elems = (size_t)r0 * K;
    size_t a1_elems = (size_t)r1 * K;
    uint32_t h_half = n_tok * (r0 > r1 ? r0 : r1);
    int32_t bx = tf_vk_l0_alloc(vk, (size_t)n_tok * K * 2, &p_x);
    int32_t bw = tf_vk_l0_alloc(vk, (a0_elems + a1_elems) * 4, &p_w);
    int32_t bh_sep = tf_vk_l0_alloc(vk, 2u * (size_t)h_half * 4, &p_h_sep);
    int32_t bh_pair = tf_vk_l0_alloc(vk, 2u * (size_t)h_half * 4, &p_h_pair);
    if (bx < 0 || bw < 0 || bh_sep < 0 || bh_pair < 0) return 1;

    fill_bf16((uint16_t *)p_x, (size_t)n_tok * K, -0.5f, 0.5f);
    fill_f32((float *)p_w, a0_elems + a1_elems, -0.02f, 0.02f);
    memset(p_h_sep, 0, 2u * (size_t)h_half * 4);
    memset(p_h_pair, 0, 2u * (size_t)h_half * 4);

    int32_t sa = tf_vk_l0_make_set(vk, VK_PIPE_LORA_A, (int32_t[]){ bx, bw, bh_sep }, 3);
    int32_t sp = tf_vk_l0_make_set(vk, VK_PIPE_LORA_A_PAIR, (int32_t[]){ bx, bw, bh_pair }, 3);
    uint32_t gy = (n_tok + 3u) / 4u;
    uint32_t rmax = r0 > r1 ? r0 : r1;
    PcLoraA pa0 = { K, r0, 0u, 0u, K, n_tok, 0u, LORA_SCALE };
    PcLoraA pa1 = { K, r1, (uint32_t)a0_elems, h_half, K, n_tok, 0u, LORA_SCALE };
    PcLoraAPair pp = { K, r0, r1, 0u, (uint32_t)a0_elems, 0u, h_half, K, n_tok, 0u, LORA_SCALE };

    if (tf_vk_l0_begin(vk) != 0) return 1;
    tf_vk_l0_dispatch_nb(vk, VK_PIPE_LORA_A, sa, &pa0, sizeof(pa0), r0, gy, 1);
    tf_vk_l0_dispatch_nb(vk, VK_PIPE_LORA_A, sa, &pa1, sizeof(pa1), r1, gy, 1);
    tf_vk_l0_dispatch_nb(vk, VK_PIPE_LORA_A_PAIR, sp, &pp, sizeof(pp), rmax, gy, 2);
    if (tf_vk_l0_submit_wait(vk) != 0) return 1;

    size_t diffs = count_f32_bit_diffs((const float *)p_h_sep, (const float *)p_h_pair, 2u * (size_t)h_half);
    int fail = (diffs != 0);
    printf("  %-34s n_tok=%2u r=(%u,%u) bit_diffs=%zu %s\n",
           "lora_a_pair vs 2x lora_a", n_tok, r0, r1, diffs, fail ? "FAIL" : "OK");
    return fail;
}

static int test_fused_m2_kernels_bitexact(void *vk, int bf16_mode) {
    const uint32_t N_TOK = 2u, R = LORA_RANK, S = 4u, D = D_DIM, MI = MI_DIM;
    const char *tag = bf16_mode ? "BF16" : "F32";
    int fails = 0;

    /* (A) shared_gate_up_act_q4_m2_lora vs shared_gate_up_act_q4_lora (0-bit diff) */
    {
        const uint32_t G = D / 64u;
        void *p_x = NULL, *p_wg = NULL, *p_sg = NULL, *p_bg = NULL;
        void *p_wu = NULL, *p_su = NULL, *p_bu = NULL;
        void *p_y0 = NULL, *p_y1 = NULL, *p_lw = NULL, *p_lh = NULL;
        size_t ag_off = 0, bg_off = (size_t)R * D;
        size_t au_off = bg_off + (size_t)MI * R, bu_off = au_off + (size_t)R * D;
        size_t tot_w = bu_off + (size_t)MI * R;
        uint32_t h_half = N_TOK * R;
        int32_t bx = tf_vk_l0_alloc(vk, N_TOK * D * 2, &p_x);
        int32_t bwg = tf_vk_l0_alloc(vk, (size_t)MI * D / 2, &p_wg);
        int32_t bsg = tf_vk_l0_alloc(vk, (size_t)MI * G * 2, &p_sg);
        int32_t bbg = tf_vk_l0_alloc(vk, (size_t)MI * G * 2, &p_bg);
        int32_t bwu = tf_vk_l0_alloc(vk, (size_t)MI * D / 2, &p_wu);
        int32_t bsu = tf_vk_l0_alloc(vk, (size_t)MI * G * 2, &p_su);
        int32_t bbu = tf_vk_l0_alloc(vk, (size_t)MI * G * 2, &p_bu);
        int32_t by0 = tf_vk_l0_alloc(vk, N_TOK * MI * 2, &p_y0);
        int32_t by1 = tf_vk_l0_alloc(vk, N_TOK * MI * 2, &p_y1);
        int32_t blw = tf_vk_l0_alloc(vk, tot_w * (bf16_mode ? 2u : 4u), &p_lw);
        int32_t blh = tf_vk_l0_alloc(vk, 2u * h_half * 4, &p_lh);
        if (bx < 0 || by0 < 0 || by1 < 0 || blw < 0) return 1;

        fill_bf16((uint16_t *)p_x, N_TOK * D, -0.5f, 0.5f);
        for (size_t i = 0; i < (size_t)MI * (D / 8u); ++i) {
            ((uint32_t *)p_wg)[i] = xorshift32();
            ((uint32_t *)p_wu)[i] = xorshift32();
        }
        fill_bf16((uint16_t *)p_sg, (size_t)MI * G, 0.001f, 0.02f);
        fill_bf16((uint16_t *)p_bg, (size_t)MI * G, -0.15f, 0.05f);
        fill_bf16((uint16_t *)p_su, (size_t)MI * G, 0.001f, 0.02f);
        fill_bf16((uint16_t *)p_bu, (size_t)MI * G, -0.15f, 0.05f);
        float *w_f32 = (float *)malloc(tot_w * 4);
        fill_f32(w_f32, tot_w, -0.02f, 0.02f);
        if (bf16_mode) {
            uint16_t *dst = (uint16_t *)p_lw;
            for (size_t i = 0; i < tot_w; ++i) dst[i] = f32_to_bf16(w_f32[i]);
        } else {
            memcpy(p_lw, w_f32, tot_w * 4);
        }

        int32_t sp = tf_vk_l0_make_set(vk, VK_PIPE_LORA_A_PAIR, (int32_t[]){ bx, blw, blh }, 3);
        int32_t s0 = tf_vk_l0_make_set(vk, VK_PIPE_SHARED_GUA_Q4_LORA,
            (int32_t[]){ bx, bwg, bsg, bbg, bwu, bsu, bbu, by0, blw, blh }, 10);
        int32_t s1 = tf_vk_l0_make_set(vk, VK_PIPE_SHARED_GUA_Q4_M2_LORA,
            (int32_t[]){ bx, bwg, bsg, bbg, bwu, bsu, bbu, by1, blw, blh }, 10);

        PcLoraAPair pp = { D, R, R, (uint32_t)ag_off, (uint32_t)au_off, 0u, h_half, D, N_TOK, 0u, LORA_SCALE };
        PcShGuaLora pl = { MI, D, N_TOK, R | (R << 16), (uint32_t)bg_off, (uint32_t)bu_off, 0u, h_half };
        if (tf_vk_l0_begin(vk) != 0) return 1;
        tf_vk_l0_dispatch(vk, VK_PIPE_LORA_A_PAIR, sp, &pp, sizeof(pp), R, 1, 2);
        tf_vk_l0_dispatch_nb(vk, VK_PIPE_SHARED_GUA_Q4_LORA, s0, &pl, sizeof(pl), (MI + 3u) / 4u, 1, 1);
        tf_vk_l0_dispatch_nb(vk, VK_PIPE_SHARED_GUA_Q4_M2_LORA, s1, &pl, sizeof(pl), (MI + 7u) / 8u, 1, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) return 1;

        size_t diffs = count_u16_diffs((const uint16_t *)p_y0, (const uint16_t *)p_y1, N_TOK * MI);
        int fail = (diffs != 0);
        if (bf16_mode) {
            /* Also measure BF16 rel_l2 vs exact F32 FP64 CPU reference */
            uint16_t *Y_ref = (uint16_t *)malloc(N_TOK * MI * 2);
            double hg[64], hu[64];
            const uint16_t *X = (const uint16_t *)p_x;
            const uint32_t *WG8 = (const uint32_t *)p_wg, *WU8 = (const uint32_t *)p_wu;
            const uint16_t *SG = (const uint16_t *)p_sg, *BG = (const uint16_t *)p_bg;
            const uint16_t *SU = (const uint16_t *)p_su, *BU = (const uint16_t *)p_bu;
            for (uint32_t t = 0; t < N_TOK; ++t) {
                for (uint32_t r = 0; r < R; ++r) {
                    double ag = 0.0, au = 0.0;
                    for (uint32_t k = 0; k < D; ++k) {
                        double xv = (double)bf16_to_f32(X[t * D + k]);
                        ag += (double)w_f32[ag_off + (size_t)r * D + k] * xv;
                        au += (double)w_f32[au_off + (size_t)r * D + k] * xv;
                    }
                    hg[r] = ag * (double)LORA_SCALE;
                    hu[r] = au * (double)LORA_SCALE;
                }
                for (uint32_t c = 0; c < MI; ++c) {
                    double tg = 0.0, tu = 0.0;
                    for (uint32_t g = 0; g < G; ++g) {
                        double scg = bf16_to_f32(SG[c * G + g]), big = bf16_to_f32(BG[c * G + g]);
                        double scu = bf16_to_f32(SU[c * G + g]), biu = bf16_to_f32(BU[c * G + g]);
                        double sg_a = 0.0, su_a = 0.0, asum = 0.0;
                        for (uint32_t w = 0; w < 8u; ++w) {
                            uint32_t wgw = WG8[(size_t)c * (D / 8u) + g * 8u + w];
                            uint32_t wuw = WU8[(size_t)c * (D / 8u) + g * 8u + w];
                            for (uint32_t nb = 0; nb < 8u; ++nb) {
                                double xv = (double)bf16_to_f32(X[t * D + g * 64u + w * 8u + nb]);
                                asum += xv;
                                sg_a += (double)((wgw >> (nb * 4u)) & 15u) * xv;
                                su_a += (double)((wuw >> (nb * 4u)) & 15u) * xv;
                            }
                        }
                        tg += sg_a * scg + big * asum;
                        tu += su_a * scu + biu * asum;
                    }
                    for (uint32_t r = 0; r < R; ++r) {
                        tg += (double)w_f32[bg_off + (size_t)c * R + r] * hg[r];
                        tu += (double)w_f32[bu_off + (size_t)c * R + r] * hu[r];
                    }
                    Y_ref[t * MI + c] = f32_to_bf16(cut_bf16(tf_silu_f(cut_bf16((float)tg))) * cut_bf16((float)tu));
                }
            }
            float ma = 0.0f;
            double rel = rel_l2_bf16((const uint16_t *)p_y1, Y_ref, N_TOK * MI, &ma);
            if (rel > 5e-3) fail = 1;
            printf("  [%4s] %-27s bit_diffs=%zu rel_l2_vs_f32ref=%.2e %s\n",
                   tag, "sh_gua_q4_m2_lora", diffs, rel, fail ? "FAIL" : "OK");
            free(Y_ref);
        } else {
            printf("  [%4s] %-27s bit_diffs=%zu %s\n", tag, "sh_gua_q4_m2_lora", diffs, fail ? "FAIL" : "OK");
        }
        free(w_f32);
        fails += fail;
    }

    /* (B) q4_gemv_m2_lora vs q4_gemv_m2 + lora_b_add (sh_down K=512, N=2048 -> 0-bit diff) */
    {
        const uint32_t K = MI, N = D, G = K / 64u;
        void *p_x = NULL, *p_w = NULL, *p_s = NULL, *p_b = NULL;
        void *p_y0 = NULL, *p_y1 = NULL, *p_lw = NULL, *p_lh = NULL;
        size_t a_elems = (size_t)R * K, b_elems = (size_t)N * R;
        int32_t bx = tf_vk_l0_alloc(vk, N_TOK * K * 2, &p_x);
        int32_t bw = tf_vk_l0_alloc(vk, (size_t)N * K / 2, &p_w);
        int32_t bs = tf_vk_l0_alloc(vk, (size_t)N * G * 2, &p_s);
        int32_t bb = tf_vk_l0_alloc(vk, (size_t)N * G * 2, &p_b);
        int32_t by0 = tf_vk_l0_alloc(vk, N_TOK * N * 2, &p_y0);
        int32_t by1 = tf_vk_l0_alloc(vk, N_TOK * N * 2, &p_y1);
        int32_t blw = tf_vk_l0_alloc(vk, (a_elems + b_elems) * (bf16_mode ? 2u : 4u), &p_lw);
        int32_t blh = tf_vk_l0_alloc(vk, N_TOK * R * 4, &p_lh);
        if (bx < 0 || by0 < 0 || by1 < 0 || blw < 0) return 1;

        fill_bf16((uint16_t *)p_x, N_TOK * K, -0.5f, 0.5f);
        for (size_t i = 0; i < (size_t)N * (K / 8u); ++i) ((uint32_t *)p_w)[i] = xorshift32();
        fill_bf16((uint16_t *)p_s, (size_t)N * G, 0.001f, 0.02f);
        fill_bf16((uint16_t *)p_b, (size_t)N * G, -0.15f, 0.05f);
        float *w_f32 = (float *)malloc((a_elems + b_elems) * 4);
        fill_f32(w_f32, a_elems + b_elems, -0.02f, 0.02f);
        if (bf16_mode) {
            uint16_t *dst = (uint16_t *)p_lw;
            for (size_t i = 0; i < a_elems + b_elems; ++i) dst[i] = f32_to_bf16(w_f32[i]);
        } else {
            memcpy(p_lw, w_f32, (a_elems + b_elems) * 4);
        }

        int32_t sa = tf_vk_l0_make_set(vk, VK_PIPE_LORA_A, (int32_t[]){ bx, blw, blh }, 3);
        int32_t sb = tf_vk_l0_make_set(vk, VK_PIPE_LORA_B_ADD, (int32_t[]){ blh, blw, by0 }, 3);
        int32_t s_base = tf_vk_l0_make_set(vk, VK_PIPE_Q4_GEMV_M2, (int32_t[]){ bx, bw, bs, bb, by0 }, 5);
        int32_t s_fuse = tf_vk_l0_make_set(vk, VK_PIPE_Q4_GEMV_M2_LORA, (int32_t[]){ bx, bw, bs, bb, by1, blw, blh }, 7);

        PcLoraA pca = { K, R, 0u, 0u, K, N_TOK, 0u, LORA_SCALE };
        PcQ4M2 pc_g = { N, K, 0u, 0u, S, N };
        PcLoraBAdd pcb = { N, R, (uint32_t)a_elems, 0u, 0u, N, N_TOK, 0u };
        PcQ4M2Lora pc_fl = { N, K, 0u, 0u, S, N, R, (uint32_t)a_elems, 0u, 0u, N };
        if (tf_vk_l0_begin(vk) != 0) return 1;
        tf_vk_l0_dispatch(vk, VK_PIPE_LORA_A, sa, &pca, sizeof(pca), R, 1, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_Q4_GEMV_M2, s_base, &pc_g, sizeof(pc_g), (N + 7u) / 8u, 1, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_LORA_B_ADD, sb, &pcb, sizeof(pcb), (N + 63u) / 64u, 1, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_Q4_GEMV_M2_LORA, s_fuse, &pc_fl, sizeof(pc_fl), (N + 7u) / 8u, 1, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) return 1;

        size_t diffs = count_u16_diffs((const uint16_t *)p_y0, (const uint16_t *)p_y1, N_TOK * N);
        int fail = (diffs != 0);
        if (bf16_mode) {
            /* Compare BF16 sh_down LoRA delta against F32 FP64 ref */
            uint16_t *Y_ref = (uint16_t *)malloc(N_TOK * N * 2);
            /* Re-run base GEMV only to get exact base Y, then apply FP64 F32 LoRA ref */
            if (tf_vk_l0_begin(vk) != 0) return 1;
            tf_vk_l0_dispatch(vk, VK_PIPE_Q4_GEMV_M2, s_base, &pc_g, sizeof(pc_g), (N + 7u) / 8u, 1, 1);
            if (tf_vk_l0_submit_wait(vk) != 0) return 1;
            memcpy(Y_ref, p_y0, N_TOK * N * 2);
            float *B_row = (float *)malloc(b_elems * 4);
            for (uint32_t j = 0; j < N; ++j)
                for (uint32_t r = 0; r < R; ++r)
                    B_row[(size_t)j * R + r] = w_f32[a_elems + (size_t)r * N + j];
            cpu_linear_lora_ref((const uint16_t *)p_x, w_f32, B_row, Y_ref, K, N, R, K, 0u, N, N_TOK, 0u, LORA_SCALE, NULL);
            float ma = 0.0f;
            double rel = rel_l2_bf16((const uint16_t *)p_y1, Y_ref, N_TOK * N, &ma);
            if (rel > 5e-3) fail = 1;
            printf("  [%4s] %-27s bit_diffs=%zu rel_l2_vs_f32ref=%.2e %s\n",
                   tag, "q4_gemv_m2_lora (sh_down)", diffs, rel, fail ? "FAIL" : "OK");
            free(B_row);
            free(Y_ref);
        } else {
            printf("  [%4s] %-27s bit_diffs=%zu %s\n", tag, "q4_gemv_m2_lora (sh_down)", diffs, fail ? "FAIL" : "OK");
        }
        free(w_f32);
        fails += fail;
    }

    /* (C) hc_wb_norm_m2_lora vs lora_b_add + hc_wb_norm_m2 (D=2048 fast path -> 0-bit diff on H & OUT) */
    {
        void *p_h0 = NULL, *p_h1 = NULL, *p_br0 = NULL, *p_br1 = NULL;
        void *p_inj = NULL, *p_nw = NULL, *p_o0 = NULL, *p_o1 = NULL;
        void *p_lw = NULL, *p_lh = NULL;
        size_t b_elems = (size_t)R * D;
        int32_t bh0 = tf_vk_l0_alloc(vk, N_TOK * S * D * 2, &p_h0);
        int32_t bh1 = tf_vk_l0_alloc(vk, N_TOK * S * D * 2, &p_h1);
        int32_t bbr0 = tf_vk_l0_alloc(vk, N_TOK * D * 2, &p_br0);
        int32_t bbr1 = tf_vk_l0_alloc(vk, N_TOK * D * 2, &p_br1);
        int32_t binj = tf_vk_l0_alloc(vk, N_TOK * 128u * 2, &p_inj);
        int32_t bnw = tf_vk_l0_alloc(vk, S * D * 4, &p_nw);
        int32_t bo0 = tf_vk_l0_alloc(vk, N_TOK * S * D * 2, &p_o0);
        int32_t bo1 = tf_vk_l0_alloc(vk, N_TOK * S * D * 2, &p_o1);
        int32_t blw = tf_vk_l0_alloc(vk, b_elems * (bf16_mode ? 2u : 4u), &p_lw);
        int32_t blh = tf_vk_l0_alloc(vk, N_TOK * R * 4, &p_lh);
        if (bh0 < 0 || bh1 < 0 || bo0 < 0 || bo1 < 0 || blw < 0) return 1;

        fill_bf16((uint16_t *)p_h0, N_TOK * S * D, -0.5f, 0.5f);
        memcpy(p_h1, p_h0, N_TOK * S * D * 2);
        fill_bf16((uint16_t *)p_br0, N_TOK * D, -0.5f, 0.5f);
        memcpy(p_br1, p_br0, N_TOK * D * 2);
        fill_bf16((uint16_t *)p_inj, N_TOK * 128u, -0.5f, 0.5f);
        fill_f32((float *)p_nw, S * D, 0.5f, 1.5f);
        fill_f32((float *)p_lh, N_TOK * R, -0.5f, 0.5f);
        float *b_f32 = (float *)malloc(b_elems * 4);
        fill_f32(b_f32, b_elems, -0.02f, 0.02f);
        if (bf16_mode) {
            uint16_t *dst = (uint16_t *)p_lw;
            for (size_t i = 0; i < b_elems; ++i) dst[i] = f32_to_bf16(b_f32[i]);
        } else {
            memcpy(p_lw, b_f32, b_elems * 4);
        }
        free(b_f32);

        int32_t sb = tf_vk_l0_make_set(vk, VK_PIPE_LORA_B_ADD, (int32_t[]){ blh, blw, bbr0 }, 3);
        int32_t sw0 = tf_vk_l0_make_set(vk, VK_PIPE_HC_WB_NORM_M2, (int32_t[]){ bh0, bbr0, binj, bnw, bo0 }, 5);
        int32_t sw1 = tf_vk_l0_make_set(vk, VK_PIPE_HC_WB_NORM_M2_LORA, (int32_t[]){ bh1, bbr1, binj, bnw, bo1, blw, blh }, 7);

        PcLoraBAdd pcb = { D, R, 0u, 0u, 0u, D, N_TOK, 0u };
        PcWbNormM2 pw0 = { D, S, 1u, 1u, 1e-6f, 128u, 0u };
        PcWbNormM2Lora pw1 = { D, S, 1u, 1u, 1e-6f, 128u, 0u, R, 0u, 0u };
        if (tf_vk_l0_begin(vk) != 0) return 1;
        tf_vk_l0_dispatch(vk, VK_PIPE_LORA_B_ADD, sb, &pcb, sizeof(pcb), (D + 63u) / 64u, 1, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_HC_WB_NORM_M2, sw0, &pw0, sizeof(pw0), S, N_TOK, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_HC_WB_NORM_M2_LORA, sw1, &pw1, sizeof(pw1), S, N_TOK, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) return 1;

        size_t h_diffs = count_u16_diffs((const uint16_t *)p_h0, (const uint16_t *)p_h1, N_TOK * S * D);
        size_t o_diffs = count_u16_diffs((const uint16_t *)p_o0, (const uint16_t *)p_o1, N_TOK * S * D);
        int fail = (h_diffs != 0) || (o_diffs != 0);
        printf("  [%4s] %-27s H_diffs=%zu OUT_diffs=%zu %s\n",
               tag, "hc_wb_norm_m2_lora", h_diffs, o_diffs, fail ? "FAIL" : "OK");
        fails += fail;
    }

    /* (D) gdn_recur_m2_lora vs lora_b_add + gdn_recur_m2 (has_pending=0 and has_pending=1 -> 0-bit diff) */
    for (uint32_t hp = 0u; hp <= 1u; ++hp) {
        void *p_gin0 = NULL, *p_gin1 = NULL, *p_fr = NULL, *p_st0 = NULL, *p_st1 = NULL;
        void *p_al = NULL, *p_dt = NULL, *p_nm = NULL, *p_o0 = NULL, *p_o1 = NULL;
        void *p_un0 = NULL, *p_un1 = NULL, *p_lw = NULL, *p_lh = NULL;
        size_t st_elems = (size_t)VH_DIM * 128u * 128u;
        size_t b_elems = (size_t)R * VW_DIM;
        int32_t bgin0 = tf_vk_l0_alloc(vk, N_TOK * PW_STRIDE * 2, &p_gin0);
        int32_t bgin1 = tf_vk_l0_alloc(vk, N_TOK * PW_STRIDE * 2, &p_gin1);
        int32_t bfr = tf_vk_l0_alloc(vk, N_TOK * CH_DIM * 4, &p_fr);
        int32_t bst0 = tf_vk_l0_alloc(vk, st_elems * 4, &p_st0);
        int32_t bst1 = tf_vk_l0_alloc(vk, st_elems * 4, &p_st1);
        int32_t bal = tf_vk_l0_alloc(vk, VH_DIM * 4, &p_al);
        int32_t bdt = tf_vk_l0_alloc(vk, VH_DIM * 4, &p_dt);
        int32_t bnm = tf_vk_l0_alloc(vk, 128u * 4, &p_nm);
        int32_t bo0 = tf_vk_l0_alloc(vk, N_TOK * VW_DIM * 2, &p_o0);
        int32_t bo1 = tf_vk_l0_alloc(vk, N_TOK * VW_DIM * 2, &p_o1);
        int32_t bun0 = tf_vk_l0_alloc(vk, VH_DIM * 260u * 4, &p_un0);
        int32_t bun1 = tf_vk_l0_alloc(vk, VH_DIM * 260u * 4, &p_un1);
        int32_t blw = tf_vk_l0_alloc(vk, b_elems * (bf16_mode ? 2u : 4u), &p_lw);
        int32_t blh = tf_vk_l0_alloc(vk, N_TOK * R * 4, &p_lh);
        if (bgin0 < 0 || bst0 < 0 || bo0 < 0 || bo1 < 0 || blw < 0) return 1;

        fill_bf16((uint16_t *)p_gin0, N_TOK * PW_STRIDE, -1.5f, 1.5f);
        memcpy(p_gin1, p_gin0, N_TOK * PW_STRIDE * 2);
        fill_f32((float *)p_fr, N_TOK * CH_DIM, -0.25f, 0.25f);
        fill_f32((float *)p_st0, st_elems, -0.25f, 0.25f);
        memcpy(p_st1, p_st0, st_elems * 4);
        fill_f32((float *)p_al, VH_DIM, -3.0f, 0.5f);
        fill_f32((float *)p_dt, VH_DIM, -1.0f, 1.0f);
        fill_f32((float *)p_nm, 128u, 0.5f, 1.5f);
        fill_f32((float *)p_un0, VH_DIM * 260u, -0.2f, 0.2f);
        memcpy(p_un1, p_un0, VH_DIM * 260u * 4);
        fill_f32((float *)p_lh, N_TOK * R, -0.5f, 0.5f);
        float *b_f32 = (float *)malloc(b_elems * 4);
        fill_f32(b_f32, b_elems, -0.02f, 0.02f);
        if (bf16_mode) {
            uint16_t *dst = (uint16_t *)p_lw;
            for (size_t i = 0; i < b_elems; ++i) dst[i] = f32_to_bf16(b_f32[i]);
        } else {
            memcpy(p_lw, b_f32, b_elems * 4);
        }
        free(b_f32);

        int32_t sb = tf_vk_l0_make_set(vk, VK_PIPE_LORA_B_ADD, (int32_t[]){ blh, blw, bgin0 }, 3);
        int32_t sg0 = tf_vk_l0_make_set(vk, VK_PIPE_GDN_RECUR_M2,
            (int32_t[]){ bgin0, bfr, bst0, bal, bdt, bnm, bo0, bun0 }, 8);
        int32_t sg1 = tf_vk_l0_make_set(vk, VK_PIPE_GDN_RECUR_M2_LORA,
            (int32_t[]){ bgin1, bfr, bst1, bal, bdt, bnm, bo1, bun1, blw, blh }, 10);

        PcLoraBAdd pcb = { VW_DIM, R, 0u, 0u, CH_DIM, PW_STRIDE, N_TOK, 0u };
        PcGdnRecurM2 pg0 = { KH_DIM, VH_DIM, 1u, 1u, 1e-6f, 0u, PW_STRIDE, hp };
        PcGdnRecurM2Lora pg1 = { KH_DIM, VH_DIM, 1u, 1u, 1e-6f, 0u, PW_STRIDE, hp, R, 0u, 0u };
        if (tf_vk_l0_begin(vk) != 0) return 1;
        tf_vk_l0_dispatch(vk, VK_PIPE_LORA_B_ADD, sb, &pcb, sizeof(pcb), (VW_DIM + 63u) / 64u, 1, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_GDN_RECUR_M2, sg0, &pg0, sizeof(pg0), VH_DIM, 1, 1);
        tf_vk_l0_dispatch(vk, VK_PIPE_GDN_RECUR_M2_LORA, sg1, &pg1, sizeof(pg1), VH_DIM, 1, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) return 1;

        size_t o_diffs = count_u16_diffs((const uint16_t *)p_o0, (const uint16_t *)p_o1, N_TOK * VW_DIM);
        size_t s_diffs = count_f32_bit_diffs((const float *)p_st0, (const float *)p_st1, st_elems);
        size_t u_diffs = count_f32_bit_diffs((const float *)p_un0, (const float *)p_un1, VH_DIM * 260u);
        int fail = (o_diffs != 0) || (s_diffs != 0) || (u_diffs != 0);
        printf("  [%4s] gdn_recur_m2_lora (pend=%u)   OUT=%zu ST=%zu UNDO=%zu %s\n",
               tag, hp, o_diffs, s_diffs, u_diffs, fail ? "FAIL" : "OK");
        fails += fail;
    }

    return fails;
}

static int test_chain_indirect_fused_slots(void *vk) {
    /* Verifies new ts_chain_plan_m2 slot 30 (lora_a_pair) + slot 27 (shared_gate_up_act_q4_m2_lora, (MI+7)/8)
     * on both hit (0-bit diff vs direct) and miss/abort (0-bit diff, 0 WGs executed). */
    const uint32_t R = LORA_RANK, N = MI_DIM, K = D_DIM, G = K / 64u;
    void *p_picks = NULL, *p_k2s = NULL, *p_union = NULL, *p_ind = NULL;
    void *p_x = NULL, *p_wg = NULL, *p_sg = NULL, *p_bg = NULL;
    void *p_wu = NULL, *p_su = NULL, *p_bu = NULL;
    void *p_y_dir = NULL, *p_y_ind = NULL, *p_lw = NULL, *p_lh = NULL;

    int32_t b_picks = tf_vk_l0_alloc(vk, 256, &p_picks);
    int32_t b_k2s = tf_vk_l0_alloc(vk, 40u * 256u * 4, &p_k2s);
    int32_t b_union = tf_vk_l0_alloc(vk, 6u * 256u, &p_union);
    int32_t b_ind = tf_vk_l0_alloc(vk, 6u * 640u, &p_ind);

    size_t ag_off = 0, bg_off = (size_t)R * K;
    size_t au_off = bg_off + (size_t)N * R, bu_off = au_off + (size_t)R * K;
    size_t tot_w = bu_off + (size_t)N * R;
    uint32_t h_half = 2u * R;
    int32_t bx = tf_vk_l0_alloc(vk, 2u * K * 2, &p_x);
    int32_t bwg = tf_vk_l0_alloc(vk, (size_t)N * K / 2, &p_wg);
    int32_t bsg = tf_vk_l0_alloc(vk, (size_t)N * G * 2, &p_sg);
    int32_t bbg = tf_vk_l0_alloc(vk, (size_t)N * G * 2, &p_bg);
    int32_t bwu = tf_vk_l0_alloc(vk, (size_t)N * K / 2, &p_wu);
    int32_t bsu = tf_vk_l0_alloc(vk, (size_t)N * G * 2, &p_su);
    int32_t bbu = tf_vk_l0_alloc(vk, (size_t)N * G * 2, &p_bu);
    int32_t by_dir = tf_vk_l0_alloc(vk, 2u * N * 2, &p_y_dir);
    int32_t by_ind = tf_vk_l0_alloc(vk, 2u * N * 2, &p_y_ind);
    int32_t blw = tf_vk_l0_alloc(vk, tot_w * 4, &p_lw);
    int32_t blh = tf_vk_l0_alloc(vk, 2u * h_half * 4, &p_lh);
    if (b_picks < 0 || b_ind < 0 || by_dir < 0 || by_ind < 0 || blw < 0) return 1;

    uint32_t *PICKS = (uint32_t *)p_picks;
    int32_t *K2S = (int32_t *)p_k2s;
    for (uint32_t i = 0; i < 40u * 256u; ++i) K2S[i] = -1;
    for (uint32_t i = 0; i < 8u; ++i) {
        PICKS[i] = i;
        PICKS[16u + i] = i + 4u;
        K2S[2u * 256u + i] = (int32_t)i;
        K2S[2u * 256u + i + 4u] = (int32_t)(i + 4u);
    }
    fill_bf16((uint16_t *)p_x, 2u * K, -0.5f, 0.5f);
    for (size_t i = 0; i < (size_t)N * (K / 8u); ++i) {
        ((uint32_t *)p_wg)[i] = xorshift32();
        ((uint32_t *)p_wu)[i] = xorshift32();
    }
    fill_bf16((uint16_t *)p_sg, (size_t)N * G, 0.001f, 0.02f);
    fill_bf16((uint16_t *)p_bg, (size_t)N * G, -0.15f, 0.05f);
    fill_bf16((uint16_t *)p_su, (size_t)N * G, 0.001f, 0.02f);
    fill_bf16((uint16_t *)p_bu, (size_t)N * G, -0.15f, 0.05f);
    fill_f32((float *)p_lw, tot_w, -0.02f, 0.02f);

    int32_t s_plan = tf_vk_l0_make_set(vk, VK_PIPE_TS_CHAIN_PLAN_M2, (int32_t[]){ b_picks, b_k2s, b_union, b_ind }, 4);
    int32_t s_pair = tf_vk_l0_make_set(vk, VK_PIPE_LORA_A_PAIR, (int32_t[]){ bx, blw, blh }, 3);
    int32_t s_dir = tf_vk_l0_make_set(vk, VK_PIPE_SHARED_GUA_Q4_M2_LORA,
        (int32_t[]){ bx, bwg, bsg, bbg, bwu, bsu, bbu, by_dir, blw, blh }, 10);
    int32_t s_ind = tf_vk_l0_make_set(vk, VK_PIPE_SHARED_GUA_Q4_M2_LORA,
        (int32_t[]){ bx, bwg, bsg, bbg, bwu, bsu, bbu, by_ind, blw, blh }, 10);

    PcChainPlanM2 pcp = {
        .layer = 2u, .slot = 0u, .topk = 8u, .pick_stride = 16u,
        .D = D_DIM, .MI = MI_DIM, .S = 4u, .LR = 256u, .CH = CH_DIM, .VH = VH_DIM,
        .NQ = 16u, .NKV = 2u, .NE = 256u, .gdn_proj_gx = (PW_STRIDE + 7u) / 8u,
        .qsa_qkv_gx = (9216u + 7u) / 8u, .rot_in = 128u, .rot_mid = 128u,
        .sc_gu_gx = 0u, .sc_dn_gx = 0u, .lora_rank = R
    };
    PcLoraAPair pp = { K, R, R, (uint32_t)ag_off, (uint32_t)au_off, 0u, h_half, K, 2u, 0u, LORA_SCALE };
    PcShGuaLora pl = { N, K, 2u, R | (R << 16), (uint32_t)bg_off, (uint32_t)bu_off, 0u, h_half };

    if (tf_vk_l0_begin(vk) != 0) return 1;
    tf_vk_l0_dispatch_nb(vk, VK_PIPE_TS_CHAIN_PLAN_M2, s_plan, &pcp, sizeof(pcp), 1, 1, 1);
    tf_vk_l0_barrier_ind(vk);
    tf_vk_l0_dispatch_ind(vk, VK_PIPE_LORA_A_PAIR, s_pair, &pp, sizeof(pp), b_ind, 30u * 16u);
    tf_vk_l0_dispatch_ind(vk, VK_PIPE_SHARED_GUA_Q4_M2_LORA, s_ind, &pl, sizeof(pl), b_ind, 27u * 16u);
    tf_vk_l0_dispatch(vk, VK_PIPE_LORA_A_PAIR, s_pair, &pp, sizeof(pp), R, 1, 2);
    tf_vk_l0_dispatch(vk, VK_PIPE_SHARED_GUA_Q4_M2_LORA, s_dir, &pl, sizeof(pl), (N + 7u) / 8u, 1, 1);
    if (tf_vk_l0_submit_wait(vk) != 0) return 1;
    size_t hit_diffs = count_u16_diffs((const uint16_t *)p_y_dir, (const uint16_t *)p_y_ind, 2u * N);

    K2S[2u * 256u + 3u] = -1;
    memset(p_y_ind, 0x5A, 2u * N * 2);
    uint16_t *snap = (uint16_t *)malloc(2u * N * 2);
    memcpy(snap, p_y_ind, 2u * N * 2);
    if (tf_vk_l0_begin(vk) != 0) return 1;
    tf_vk_l0_dispatch_nb(vk, VK_PIPE_TS_CHAIN_PLAN_M2, s_plan, &pcp, sizeof(pcp), 1, 1, 1);
    tf_vk_l0_barrier_ind(vk);
    tf_vk_l0_dispatch_ind(vk, VK_PIPE_LORA_A_PAIR, s_pair, &pp, sizeof(pp), b_ind, 30u * 16u);
    tf_vk_l0_dispatch_ind(vk, VK_PIPE_SHARED_GUA_Q4_M2_LORA, s_ind, &pl, sizeof(pl), b_ind, 27u * 16u);
    if (tf_vk_l0_submit_wait(vk) != 0) return 1;
    size_t abort_diffs = count_u16_diffs(snap, (const uint16_t *)p_y_ind, 2u * N);
    free(snap);

    int fail = (hit_diffs != 0) || (abort_diffs != 0);
    printf("  %-34s hit_diffs=%zu abort_diffs=%zu %s\n",
           "chained M2 slots 27 & 30 (fused)", hit_diffs, abort_diffs, fail ? "FAIL" : "OK");
    return fail;
}

int main(void) {
    const char *spv_dir = "engine/vulkan_m1/shaders/spv";
    size_t sz_copy = 0, sz_la = 0, sz_lb = 0, sz_sgq4 = 0, sz_sgq8 = 0, sz_sgmb = 0, sz_gdn = 0, sz_cp = 0;
    size_t sz_lap = 0, sz_sgm2l = 0, sz_q4m2 = 0, sz_q4m2l = 0, sz_wbn = 0, sz_wbnl = 0, sz_gdnl = 0;
    uint32_t *w_copy  = load_spv(spv_dir, "copy_u32.spv", &sz_copy);
    uint32_t *w_la    = load_spv(spv_dir, "lora_a.spv", &sz_la);
    uint32_t *w_lb    = load_spv(spv_dir, "lora_b_add.spv", &sz_lb);
    uint32_t *w_sgq4  = load_spv(spv_dir, "shared_gate_up_act_q4_lora.spv", &sz_sgq4);
    uint32_t *w_sgq8  = load_spv(spv_dir, "shared_gate_up_act_lora.spv", &sz_sgq8);
    uint32_t *w_sgmb  = load_spv(spv_dir, "shared_gate_up_act_q4_mb.spv", &sz_sgmb);
    uint32_t *w_gdn   = load_spv(spv_dir, "gdn_recur_m2.spv", &sz_gdn);
    uint32_t *w_cp    = load_spv(spv_dir, "ts_chain_plan_m2.spv", &sz_cp);
    uint32_t *w_lap   = load_spv(spv_dir, "lora_a_pair.spv", &sz_lap);
    uint32_t *w_sgm2l = load_spv(spv_dir, "shared_gate_up_act_q4_m2_lora.spv", &sz_sgm2l);
    uint32_t *w_q4m2  = load_spv(spv_dir, "q4_gemv_m2.spv", &sz_q4m2);
    uint32_t *w_q4m2l = load_spv(spv_dir, "q4_gemv_m2_lora.spv", &sz_q4m2l);
    uint32_t *w_wbn   = load_spv(spv_dir, "hc_wb_norm_m2.spv", &sz_wbn);
    uint32_t *w_wbnl  = load_spv(spv_dir, "hc_wb_norm_m2_lora.spv", &sz_wbnl);
    uint32_t *w_gdnl  = load_spv(spv_dir, "gdn_recur_m2_lora.spv", &sz_gdnl);

    TfVkSpv pipes[VK_PIPE_COUNT];
    for (uint32_t i = 0; i < VK_PIPE_COUNT; ++i) pipes[i] = (TfVkSpv){ w_copy, sz_copy, 2, 12 };
    pipes[VK_PIPE_GDN_RECUR_M2]          = (TfVkSpv){ w_gdn,   sz_gdn,   8, 32 };
    pipes[VK_PIPE_Q4_GEMV_M2]            = (TfVkSpv){ w_q4m2,  sz_q4m2,  5, 24 };
    pipes[VK_PIPE_HC_WB_NORM_M2]         = (TfVkSpv){ w_wbn,   sz_wbn,   5, 28 };
    pipes[VK_PIPE_SHARED_GUA_Q4_MB]      = (TfVkSpv){ w_sgmb,  sz_sgmb,  8, 12 };
    pipes[VK_PIPE_TS_CHAIN_PLAN_M2]      = (TfVkSpv){ w_cp,    sz_cp,    4, 100 };
    pipes[VK_PIPE_LORA_A]                = (TfVkSpv){ w_la,    sz_la,    3, 32 };
    pipes[VK_PIPE_LORA_B_ADD]            = (TfVkSpv){ w_lb,    sz_lb,    3, 32 };
    pipes[VK_PIPE_SHARED_GUA_Q4_LORA]    = (TfVkSpv){ w_sgq4,  sz_sgq4,  10, 32 };
    pipes[VK_PIPE_SHARED_GUA_LORA]       = (TfVkSpv){ w_sgq8,  sz_sgq8,  10, 32 };
    pipes[VK_PIPE_LORA_A_PAIR]           = (TfVkSpv){ w_lap,   sz_lap,   3, 44 };
    pipes[VK_PIPE_SHARED_GUA_Q4_M2_LORA] = (TfVkSpv){ w_sgm2l, sz_sgm2l, 10, 32 };
    pipes[VK_PIPE_Q4_GEMV_M2_LORA]       = (TfVkSpv){ w_q4m2l, sz_q4m2l, 7, 44 };
    pipes[VK_PIPE_HC_WB_NORM_M2_LORA]    = (TfVkSpv){ w_wbnl,  sz_wbnl,  7, 40 };
    pipes[VK_PIPE_GDN_RECUR_M2_LORA]     = (TfVkSpv){ w_gdnl,  sz_gdnl,  10, 44 };

    void *vk = tf_vk_l0_open(pipes, VK_PIPE_COUNT);
    if (!vk) { fprintf(stderr, "tf_vk_l0_open failed\n"); return 1; }
    if (tf_vk_l0_compile_pipe(vk, VK_PIPE_LORA_A) != 0 ||
        tf_vk_l0_compile_pipe(vk, VK_PIPE_LORA_B_ADD) != 0 ||
        tf_vk_l0_compile_pipe(vk, VK_PIPE_SHARED_GUA_Q4_LORA) != 0 ||
        tf_vk_l0_compile_pipe(vk, VK_PIPE_SHARED_GUA_LORA) != 0 ||
        tf_vk_l0_compile_pipe(vk, VK_PIPE_LORA_A_PAIR) != 0 ||
        tf_vk_l0_compile_pipe(vk, VK_PIPE_SHARED_GUA_Q4_M2_LORA) != 0 ||
        tf_vk_l0_compile_pipe(vk, VK_PIPE_Q4_GEMV_M2_LORA) != 0 ||
        tf_vk_l0_compile_pipe(vk, VK_PIPE_HC_WB_NORM_M2_LORA) != 0 ||
        tf_vk_l0_compile_pipe(vk, VK_PIPE_GDN_RECUR_M2_LORA) != 0) {
        fprintf(stderr, "lazy LoRA pipe compile failed\n");
        tf_vk_l0_close(vk);
        return 1;
    }

    int fails = 0;
    printf("=== Host Vulkan LoRA GPU-vs-CPU test (real shapes, rank=32, scale=%.10f) ===\n", LORA_SCALE);

    /* 1. All 4 linear residual LoRA module types across M=1, M=2, M=3, M=4, M=18 and striped tok_off */
    fails += test_linear_module(vk, "linear_attn.in_proj_z (M=1)",  D_DIM,  VW_DIM, LORA_RANK, D_DIM,  CH_DIM, PW_STRIDE, 1,  1,  0, LORA_SCALE);
    fails += test_linear_module(vk, "linear_attn.in_proj_z (M=2)",  D_DIM,  VW_DIM, LORA_RANK, D_DIM,  CH_DIM, PW_STRIDE, 2,  2,  0, LORA_SCALE);
    fails += test_linear_module(vk, "linear_attn.in_proj_z (M=3)",  D_DIM,  VW_DIM, LORA_RANK, D_DIM,  CH_DIM, PW_STRIDE, 3,  3,  0, LORA_SCALE);
    fails += test_linear_module(vk, "linear_attn.in_proj_z (M=18)", D_DIM,  VW_DIM, LORA_RANK, D_DIM,  CH_DIM, PW_STRIDE, 18, 18, 0, LORA_SCALE);
    fails += test_linear_module(vk, "linear_attn.in_proj_z (stripe)", D_DIM, VW_DIM, LORA_RANK, D_DIM, CH_DIM, PW_STRIDE, 16, 6,  4, LORA_SCALE);
    fails += test_linear_module(vk, "linear_attn.out_proj (M=2)",   VW_DIM, D_DIM,  LORA_RANK, VW_DIM, 0u,     D_DIM,     2,  2,  0, LORA_SCALE);
    fails += test_linear_module(vk, "linear_attn.out_proj (M=18)",  VW_DIM, D_DIM,  LORA_RANK, VW_DIM, 0u,     D_DIM,     18, 18, 0, LORA_SCALE);
    fails += test_linear_module(vk, "self_attn.o_proj (M=4)",       VW_DIM, D_DIM,  LORA_RANK, VW_DIM, 0u,     D_DIM,     4,  4,  0, LORA_SCALE);
    fails += test_linear_module(vk, "self_attn.o_proj (stripe)",    VW_DIM, D_DIM,  LORA_RANK, VW_DIM, 0u,     D_DIM,     16, 6,  4, LORA_SCALE);
    fails += test_linear_module(vk, "shared_expert.down_proj (M=1)",MI_DIM, D_DIM,  LORA_RANK, MI_DIM, 0u,     D_DIM,     1,  1,  0, LORA_SCALE);
    fails += test_linear_module(vk, "shared_expert.down_proj (M=18)",MI_DIM,D_DIM,  LORA_RANK, MI_DIM, 0u,     D_DIM,     18, 18, 0, LORA_SCALE);
    /* Zero-scale identity check (0-bit diff) */
    fails += test_linear_module(vk, "zero-scale identity (0-diff)", D_DIM,  VW_DIM, LORA_RANK, D_DIM,  CH_DIM, PW_STRIDE, 4,  4,  0, 0.0f);

    /* 2. Fused shared_expert gate_proj + up_proj + SwiGLU (Q4 + Q8) + no-LoRA 0-bit diff */
    fails += test_shared_gua_lora(vk, 1u);
    fails += test_shared_gua_lora(vk, 2u);
    fails += test_shared_gua_lora(vk, 3u);
    fails += test_shared_gua_lora(vk, 18u);
    fails += test_shared_gua_q8_lora(vk, 2u);

    /* 3. V-head layout end-to-end alignment through gdn_recur_m2 */
    fails += test_vhead_alignment_e2e(vk);

    /* 4. Chained M=2 indirect dispatch hit + miss/abort (legacy + new fused slots 27 & 30) */
    fails += test_chain_indirect_lora(vk);
    fails += test_chain_indirect_fused_slots(vk);

    /* 5. Batched lora_a_pair + all 4 fused M=2 LoRA shaders (0-bit diff in F32) */
    fails += test_lora_a_pair_bitexact(vk, 1u, 32u, 32u);
    fails += test_lora_a_pair_bitexact(vk, 2u, 32u, 32u);
    fails += test_lora_a_pair_bitexact(vk, 3u, 32u, 16u);
    fails += test_lora_a_pair_bitexact(vk, 18u, 32u, 32u);
    fails += test_fused_m2_kernels_bitexact(vk, 0);

    /* 5b. Verify expanded 32-slot GPU timestamp query pool (17 contiguous slots used by VK_LORA_GPU_MS) */
    {
        double tms[17];
        if (tf_vk_l0_begin(vk) != 0) return 1;
        tf_vk_l0_ts_reset(vk, 17u);
        for (uint32_t q = 0u; q < 17u; ++q) tf_vk_l0_ts(vk, q);
        if (tf_vk_l0_submit_wait(vk) != 0) return 1;
        int rc = tf_vk_l0_ts_read(vk, 17u, tms);
        int ts_fail = (rc != 0) || !(tms[16] >= 0.0);
        printf("  %-34s rc=%d span_ms=%.4f %s\n", "gpu timestamp pool (17 slots)", rc, rc == 0 ? tms[16] : -1.0, ts_fail ? "FAIL" : "OK");
        fails += ts_fail;
    }

    tf_vk_l0_close(vk);

    /* 6. Optional BF16 LoRA storage (LORA_BF16=1): 0-bit diff fused vs separate + rel_l2 vs F32 FP64 ref */
    void *vk_bf = tf_vk_l0_open_ephemeral(pipes, VK_PIPE_COUNT);
    if (!vk_bf) { fprintf(stderr, "tf_vk_l0_open_ephemeral(bf16) failed\n"); return 1; }
    if (tf_vk_l0_compile_pipe_spec_u32(vk_bf, VK_PIPE_LORA_A, 1u) != 0 ||
        tf_vk_l0_compile_pipe_spec_u32(vk_bf, VK_PIPE_LORA_B_ADD, 1u) != 0 ||
        tf_vk_l0_compile_pipe_spec_u32(vk_bf, VK_PIPE_LORA_A_PAIR, 1u) != 0 ||
        tf_vk_l0_compile_pipe_spec_u32(vk_bf, VK_PIPE_SHARED_GUA_Q4_LORA, 1u) != 0 ||
        tf_vk_l0_compile_pipe_spec_u32(vk_bf, VK_PIPE_SHARED_GUA_Q4_M2_LORA, 1u) != 0 ||
        tf_vk_l0_compile_pipe_spec_u32(vk_bf, VK_PIPE_Q4_GEMV_M2_LORA, 1u) != 0 ||
        tf_vk_l0_compile_pipe_spec_u32(vk_bf, VK_PIPE_HC_WB_NORM_M2_LORA, 1u) != 0 ||
        tf_vk_l0_compile_pipe_spec_u32(vk_bf, VK_PIPE_GDN_RECUR_M2_LORA, 1u) != 0) {
        fprintf(stderr, "lazy BF16 LoRA pipe compile failed\n");
        tf_vk_l0_close(vk_bf);
        return 1;
    }
    fails += test_fused_m2_kernels_bitexact(vk_bf, 1);
    tf_vk_l0_close(vk_bf);

    free(w_copy); free(w_la); free(w_lb); free(w_sgq4); free(w_sgq8); free(w_sgmb); free(w_gdn); free(w_cp);
    free(w_lap); free(w_sgm2l); free(w_q4m2); free(w_q4m2l); free(w_wbn); free(w_wbnl); free(w_gdnl);

    printf("lora_host_test: %s (fails=%d)\n", fails == 0 ? "ALL OK" : "FAILED", fails);
    return fails == 0 ? 0 : 1;
}
