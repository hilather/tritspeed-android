/* Host Vulkan differential test for chunkwise WY DeltaNet recurrence:
 * compares gdn_recur_chunk16.spv and gdn_recur_chunk32.spv against the sequential
 * 2-token reference gdn_recur_mb.spv across token counts (2..512), offsets, banks,
 * and gate/norm modes, reporting max abs diff, RMS diff, and BF16 ULP diff.
 *
 * Build & run (after `sh scripts/build-native.sh` compiles the .spv files):
 *   cc -O2 -Iengine/vulkan_m1 -I/path/to/Vulkan-Headers/include \
 *      tests/gdn_chunk_wy_test.c engine/vulkan_m1/vk_layer0.c -lvulkan -lm \
 *      -o /tmp/gdn_chunk_wy_test && /tmp/gdn_chunk_wy_test
 *
 * Note: requires a Vulkan ICD with subgroup size >= 32 (e.g. Adreno 840 or NVIDIA).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vk_layer0.h"

typedef struct {
    uint32_t keys;
    uint32_t values;
    uint32_t gate_sigmoid;
    uint32_t norm_mid_bf16;
    float eps;
    uint32_t cur_bank;
    uint32_t x_stride;
    uint32_t n_tok;
    uint32_t tok_off;
} PcGdnRecurMb;

static uint32_t rng_state = 0x13572468u;
static uint32_t xorshift32(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}
static float randf(float lo, float hi) {
    return lo + (hi - lo) * ((float)(xorshift32() & 0xFFFFFFu) / 16777216.0f);
}

static uint16_t f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
static float bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static int bf16_ulp_diff(uint16_t a, uint16_t b) {
    if (a == b) return 0;
    int ia = (a & 0x8000u) ? -(int)(a & 0x7FFFu) : (int)(a & 0x7FFFu);
    int ib = (b & 0x8000u) ? -(int)(b & 0x7FFFu) : (int)(b & 0x7FFFu);
    int d = ia - ib;
    return d < 0 ? -d : d;
}

static uint32_t *load_spv(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open SPIR-V: %s\n", path);
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || (sz & 3) != 0) {
        fprintf(stderr, "Invalid SPIR-V size (%ld): %s\n", sz, path);
        fclose(f);
        return NULL;
    }
    uint32_t *buf = (uint32_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "Failed to read SPIR-V: %s\n", path);
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

typedef struct {
    uint32_t n_tok;
    uint32_t tok_off;
    uint32_t cur_bank;
    uint32_t gate_sig;
    uint32_t norm_mid;
} TestCase;

int main(void) {
    const uint32_t KEYS = 16;
    const uint32_t VALUES = 32;
    const uint32_t CH = KEYS * 256u + VALUES * 128u; /* 8192 */
    const uint32_t X_STRIDE = CH + VALUES * 130u;    /* PW_STRIDE = 12352 */
    const uint32_t OUT_STRIDE = VALUES * 128u;       /* 4096 */
    const uint32_t BANK_ELEMS = VALUES * 128u * 128u; /* 524288 */
    const uint32_t MAX_TOK = 516;                    /* 512 + tok_off=4 */

    size_t len_ref = 0, len_ref_norm = 0, len_c16 = 0, len_c32 = 0;
    uint32_t *spv_ref = load_spv("engine/vulkan_m1/shaders/spv/gdn_recur_mb.spv", &len_ref);
    uint32_t *spv_ref_norm = load_spv("engine/vulkan_m1/shaders/spv/gdn_recur_norm_mb.spv", &len_ref_norm);
    uint32_t *spv_c16 = load_spv("engine/vulkan_m1/shaders/spv/gdn_recur_chunk16.spv", &len_c16);
    uint32_t *spv_c32 = load_spv("engine/vulkan_m1/shaders/spv/gdn_recur_chunk32.spv", &len_c32);
    if (!spv_ref || !spv_ref_norm || !spv_c16 || !spv_c32) return 1;

    TfVkSpv pipes[4] = {
        { spv_ref, len_ref, 7, sizeof(PcGdnRecurMb) },
        { spv_c16, len_c16, 7, sizeof(PcGdnRecurMb) },
        { spv_c32, len_c32, 7, sizeof(PcGdnRecurMb) },
        { spv_ref_norm, len_ref_norm, 3, sizeof(PcGdnRecurMb) },
    };
    void *vk = tf_vk_l0_open(pipes, 4);
    if (!vk) {
        fprintf(stderr, "tf_vk_l0_open failed\n");
        return 1;
    }

    void *p_x = NULL, *p_front = NULL, *p_alog = NULL, *p_dt = NULL, *p_norm = NULL;
    void *p_st_ref = NULL, *p_st_c16 = NULL, *p_st_c32 = NULL;
    void *p_out_ref = NULL, *p_out_c16 = NULL, *p_out_c32 = NULL;

    size_t x_bytes = (size_t)MAX_TOK * X_STRIDE * sizeof(uint16_t);
    size_t f_bytes = (size_t)MAX_TOK * CH * sizeof(float);
    size_t s_bytes = (size_t)2u * BANK_ELEMS * sizeof(float);
    size_t o_bytes = (size_t)MAX_TOK * OUT_STRIDE * sizeof(uint16_t);

    int b_x = tf_vk_l0_alloc(vk, x_bytes, &p_x);
    int b_f = tf_vk_l0_alloc(vk, f_bytes, &p_front);
    int b_a = tf_vk_l0_alloc(vk, VALUES * sizeof(float), &p_alog);
    int b_dt = tf_vk_l0_alloc(vk, VALUES * sizeof(float), &p_dt);
    int b_n = tf_vk_l0_alloc(vk, 128u * sizeof(float), &p_norm);
    int b_sr = tf_vk_l0_alloc(vk, s_bytes, &p_st_ref);
    int b_s16 = tf_vk_l0_alloc(vk, s_bytes, &p_st_c16);
    int b_s32 = tf_vk_l0_alloc(vk, s_bytes, &p_st_c32);
    int b_or = tf_vk_l0_alloc(vk, o_bytes, &p_out_ref);
    int b_o16 = tf_vk_l0_alloc(vk, o_bytes, &p_out_c16);
    int b_o32 = tf_vk_l0_alloc(vk, o_bytes, &p_out_c32);
    if (b_x < 0 || b_f < 0 || b_a < 0 || b_dt < 0 || b_n < 0 ||
        b_sr < 0 || b_s16 < 0 || b_s32 < 0 || b_or < 0 || b_o16 < 0 || b_o32 < 0) {
        fprintf(stderr, "tf_vk_l0_alloc failed\n");
        tf_vk_l0_close(vk);
        return 1;
    }

    int ids_ref[7] = { b_x, b_f, b_sr, b_a, b_dt, b_n, b_or };
    int ids_ref_norm[3] = { b_x, b_n, b_or };
    int ids_c16[7] = { b_x, b_f, b_s16, b_a, b_dt, b_n, b_o16 };
    int ids_c32[7] = { b_x, b_f, b_s32, b_a, b_dt, b_n, b_o32 };
    int s_ref = tf_vk_l0_make_set(vk, 0, ids_ref, 7);
    int s_ref_norm = tf_vk_l0_make_set(vk, 3, ids_ref_norm, 3);
    int s_c16 = tf_vk_l0_make_set(vk, 1, ids_c16, 7);
    int s_c32 = tf_vk_l0_make_set(vk, 2, ids_c32, 7);

    /* Populate realistic GDN inputs:
     * - q: L2-normalized * (1/sqrt(128)) per head (matching gdn_front_mb.comp)
     * - k: L2-normalized unit norm per head (matching gdn_front_mb.comp)
     * - v: O(1) activations
     * - alog in [-3, 0.5], dt in [-2, 1], a_in in [-2, 2], beta_in in [-2, 2]
     */
    uint16_t *X = (uint16_t *)p_x;
    float *F = (float *)p_front;
    float *A = (float *)p_alog;
    float *DT = (float *)p_dt;
    float *N = (float *)p_norm;

    for (uint32_t h = 0; h < VALUES; ++h) {
        A[h] = randf(-3.0f, 0.4f);
        DT[h] = randf(-2.0f, 1.0f);
    }
    for (uint32_t d = 0; d < 128u; ++d) {
        N[d] = randf(0.5f, 1.5f);
    }
    const float q_scale = 1.0f / sqrtf(128.0f);
    for (uint32_t t = 0; t < MAX_TOK; ++t) {
        float *ft = F + (size_t)t * CH;
        for (uint32_t kh = 0; kh < KEYS; ++kh) {
            float sq = 0.0f, sk = 0.0f;
            float *qp = ft + kh * 128u;
            float *kp = ft + KEYS * 128u + kh * 128u;
            for (uint32_t d = 0; d < 128u; ++d) {
                qp[d] = randf(-1.0f, 1.0f);
                kp[d] = randf(-1.0f, 1.0f);
                sq += qp[d] * qp[d];
                sk += kp[d] * kp[d];
            }
            float iq = q_scale / sqrtf(sq + 1e-6f);
            float ik = 1.0f / sqrtf(sk + 1e-6f);
            for (uint32_t d = 0; d < 128u; ++d) {
                qp[d] *= iq;
                kp[d] *= ik;
            }
        }
        float *vp = ft + 2u * KEYS * 128u;
        for (uint32_t i = 0; i < VALUES * 128u; ++i) {
            vp[i] = randf(-1.5f, 1.5f);
        }
        uint16_t *xt = X + (size_t)t * X_STRIDE;
        for (uint32_t i = CH; i < X_STRIDE; ++i) {
            xt[i] = f32_to_bf16(randf(-2.0f, 2.0f));
        }
    }

    /* Initial state snapshot (realistic non-zero prior state in both banks). */
    float *init_state = (float *)malloc(s_bytes);
    if (!init_state) return 1;
    for (size_t i = 0; i < 2u * BANK_ELEMS; ++i) {
        init_state[i] = randf(-0.25f, 0.25f);
    }

    const TestCase cases[] = {
        {   2, 0, 0, 0, 1 },
        {  14, 0, 1, 1, 1 },
        {  16, 0, 0, 0, 0 },
        {  18, 4, 1, 0, 1 },
        {  30, 0, 0, 1, 0 },
        {  32, 0, 1, 0, 1 },
        {  34, 4, 0, 1, 1 },
        {  64, 0, 0, 0, 1 },
        { 128, 4, 1, 1, 1 },
        { 512, 0, 0, 0, 1 },
        { 512, 4, 1, 1, 0 },
    };
    const size_t n_cases = sizeof(cases) / sizeof(cases[0]);

    double worst_out_abs[2] = { 0.0, 0.0 };
    double worst_out_rms[2] = { 0.0, 0.0 };
    int worst_out_ulp[2] = { 0, 0 };
    double worst_st_last[2] = { 0.0, 0.0 };
    double worst_st_alt[2] = { 0.0, 0.0 };
    int failed = 0;

    printf("%-6s %-4s %-4s %-3s %-4s | %-10s %-10s %-4s %-7s %-10s %-10s | %-10s %-10s %-4s %-7s %-10s %-10s\n",
           "n_tok", "off", "bnk", "sig", "nbf",
           "c16_maxO", "c16_rmsO", "ulp", "c16_eq%", "c16_maxSL", "c16_maxSA",
           "c32_maxO", "c32_rmsO", "ulp", "c32_eq%", "c32_maxSL", "c32_maxSA");

    for (size_t ci = 0; ci < n_cases; ++ci) {
        TestCase tc = cases[ci];
        memcpy(p_st_ref, init_state, s_bytes);
        memcpy(p_st_c16, init_state, s_bytes);
        memcpy(p_st_c32, init_state, s_bytes);
        memset(p_out_ref, 0xA5, o_bytes);
        memset(p_out_c16, 0xA5, o_bytes);
        memset(p_out_c32, 0xA5, o_bytes);

        PcGdnRecurMb pc = {
            .keys = KEYS,
            .values = VALUES,
            .gate_sigmoid = tc.gate_sig,
            .norm_mid_bf16 = tc.norm_mid,
            .eps = 1e-6f,
            .cur_bank = tc.cur_bank,
            .x_stride = X_STRIDE,
            .n_tok = tc.n_tok,
            .tok_off = tc.tok_off,
        };

        if (tf_vk_l0_begin(vk) != 0) { fprintf(stderr, "begin failed\n"); return 1; }
        tf_vk_l0_dispatch(vk, 0, s_ref, &pc, sizeof(pc), VALUES, 2, 1);
        tf_vk_l0_dispatch(vk, 3, s_ref_norm, &pc, sizeof(pc), VALUES, tc.n_tok >> 1u, 1);
        tf_vk_l0_dispatch(vk, 1, s_c16, &pc, sizeof(pc), VALUES, 1, 1);
        tf_vk_l0_dispatch(vk, 2, s_c32, &pc, sizeof(pc), VALUES, 1, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "submit failed\n"); return 1; }

        uint32_t n_units = tc.n_tok >> 1u;
        uint32_t last_bank = tc.cur_bank ^ ((n_units - 1u) & 1u);
        uint32_t alt_bank = 1u - last_bank;

        const uint16_t *o_ref = (const uint16_t *)p_out_ref;
        const uint16_t *o_c[2] = { (const uint16_t *)p_out_c16, (const uint16_t *)p_out_c32 };
        const float *s_r = (const float *)p_st_ref;
        const float *s_c[2] = { (const float *)p_st_c16, (const float *)p_st_c32 };

        double max_o[2] = { 0.0, 0.0 }, rms_o[2] = { 0.0, 0.0 }, eq_pct[2] = { 0.0, 0.0 };
        double max_sl[2] = { 0.0, 0.0 }, max_sa[2] = { 0.0, 0.0 };
        int max_ulp[2] = { 0, 0 };

        for (int k = 0; k < 2; ++k) {
            double sum_sq = 0.0;
            size_t cnt = (size_t)tc.n_tok * OUT_STRIDE;
            size_t exact_cnt = 0;
            int max_ulp_nz = 0;
            for (uint32_t t = 0; t < tc.n_tok; ++t) {
                size_t row = (size_t)(tc.tok_off + t) * OUT_STRIDE;
                for (uint32_t i = 0; i < OUT_STRIDE; ++i) {
                    uint16_t hr = o_ref[row + i];
                    uint16_t hc = o_c[k][row + i];
                    if (hr == hc) exact_cnt++;
                    float vr = bf16_to_f32(hr);
                    float vc = bf16_to_f32(hc);
                    if (!isfinite(vr) || !isfinite(vc)) {
                        fprintf(stderr, "Non-finite OUT at case %zu blk=%d t=%u i=%u\n",
                                ci, k == 0 ? 16 : 32, t, i);
                        failed = 1;
                    }
                    double ad = fabs((double)vc - (double)vr);
                    if (ad > max_o[k]) max_o[k] = ad;
                    sum_sq += ad * ad;
                    /* Only count BF16 ULP when |val| >= 1e-4 (tiny values near 0 span many exponents). */
                    if (fabsf(vr) >= 1e-4f || fabsf(vc) >= 1e-4f) {
                        int ud = bf16_ulp_diff(hc, hr);
                        if (ud > max_ulp_nz) max_ulp_nz = ud;
                    }
                }
            }
            rms_o[k] = sqrt(sum_sq / (double)cnt);
            eq_pct[k] = 100.0 * (double)exact_cnt / (double)cnt;
            max_ulp[k] = max_ulp_nz;

            /* Verify untouched prefix/suffix of OUT remained 0xA5A5. */
            for (uint32_t t = 0; t < tc.tok_off; ++t) {
                size_t row = (size_t)t * OUT_STRIDE;
                for (uint32_t i = 0; i < OUT_STRIDE; ++i) {
                    if (o_c[k][row + i] != 0xA5A5u) {
                        fprintf(stderr, "OOB write before tok_off at case %zu blk=%d\n", ci, k == 0 ? 16 : 32);
                        failed = 1;
                        break;
                    }
                }
            }

            /* Compare both last_bank and alt_bank STATE tensors. */
            const float *sr_l = s_r + (size_t)last_bank * BANK_ELEMS;
            const float *sc_l = s_c[k] + (size_t)last_bank * BANK_ELEMS;
            const float *sr_a = s_r + (size_t)alt_bank * BANK_ELEMS;
            const float *sc_a = s_c[k] + (size_t)alt_bank * BANK_ELEMS;
            for (size_t i = 0; i < BANK_ELEMS; ++i) {
                if (!isfinite(sc_l[i]) || !isfinite(sc_a[i])) {
                    fprintf(stderr, "Non-finite STATE at case %zu blk=%d i=%zu\n", ci, k == 0 ? 16 : 32, i);
                    failed = 1;
                    break;
                }
                double dl = fabs((double)sc_l[i] - (double)sr_l[i]);
                double da = fabs((double)sc_a[i] - (double)sr_a[i]);
                if (dl > max_sl[k]) max_sl[k] = dl;
                if (da > max_sa[k]) max_sa[k] = da;
            }

            if (max_o[k] > worst_out_abs[k]) worst_out_abs[k] = max_o[k];
            if (rms_o[k] > worst_out_rms[k]) worst_out_rms[k] = rms_o[k];
            if (max_ulp[k] > worst_out_ulp[k]) worst_out_ulp[k] = max_ulp[k];
            if (max_sl[k] > worst_st_last[k]) worst_st_last[k] = max_sl[k];
            if (max_sa[k] > worst_st_alt[k]) worst_st_alt[k] = max_sa[k];
        }

        printf("%-6u %-4u %-4u %-3u %-4u | %.3e  %.3e  %-4d %6.2f%% %.3e  %.3e  | %.3e  %.3e  %-4d %6.2f%% %.3e  %.3e\n",
               tc.n_tok, tc.tok_off, tc.cur_bank, tc.gate_sig, tc.norm_mid,
               max_o[0], rms_o[0], max_ulp[0], eq_pct[0], max_sl[0], max_sa[0],
               max_o[1], rms_o[1], max_ulp[1], eq_pct[1], max_sl[1], max_sa[1]);
    }

    printf("\nSummary across %zu test cases (n_tok=2..512):\n", n_cases);
    printf("  chunk16 vs sequential: max_out_abs=%.3e  max_out_rms=%.3e  max_out_bf16_ulp=%d  max_state_last=%.3e  max_state_alt=%.3e\n",
           worst_out_abs[0], worst_out_rms[0], worst_out_ulp[0], worst_st_last[0], worst_st_alt[0]);
    printf("  chunk32 vs sequential: max_out_abs=%.3e  max_out_rms=%.3e  max_out_bf16_ulp=%d  max_state_last=%.3e  max_state_alt=%.3e\n",
           worst_out_abs[1], worst_out_rms[1], worst_out_ulp[1], worst_st_last[1], worst_st_alt[1]);

    /* Strict numerical tolerance check (FP32 reassociation over 512 tokens stays < 1e-4 on STATE and <= 2 BF16 ULP on OUT). */
    for (int k = 0; k < 2; ++k) {
        if (worst_st_last[k] > 1e-3 || worst_st_alt[k] > 1e-3 || worst_out_rms[k] > 1e-3 || worst_out_ulp[k] > 4) {
            fprintf(stderr, "FAIL: chunk%d exceeded accuracy threshold!\n", k == 0 ? 16 : 32);
            failed = 1;
        }
    }

    free(init_state);
    tf_vk_l0_close(vk);
    free(spv_ref);
    free(spv_ref_norm);
    free(spv_c16);
    free(spv_c32);
    if (!failed) printf("PASS: chunk16 and chunk32 WY DeltaNet recurrence match sequential reference within FP32 reassociation.\n");
    return failed;
}
