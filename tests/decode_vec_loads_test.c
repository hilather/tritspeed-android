/* Host Vulkan differential test for vectorized uvec2 W16 decode shaders:
 * compares upgraded shared_gate_up_act_q4_m2.spv and q4_gemv_sn_m2.spv against
 * exact FP64 CPU reference across Qwen4 decode shapes including tail shapes
 * (K=384 for shared_gua, K=512/1536 for q4_gemv_sn_m2).
 *
 * Build & run (requires a Vulkan ICD with subgroup size >= 32, e.g. Adreno 840 or NVIDIA):
 *   cc -O2 -Iengine/vulkan_m1 -I/path/to/Vulkan-Headers/include \
 *     tests/decode_vec_loads_test.c engine/vulkan_m1/vk_layer0.c -lvulkan -lm \
 *     -o /tmp/decode_vec_loads_test && /tmp/decode_vec_loads_test
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vk_layer0.h"

typedef struct {
    uint32_t n;
    uint32_t k;
} PcShGua;

typedef struct {
    uint32_t n;
    uint32_t k;
    uint32_t out_offset;
    uint32_t act_mode;
    uint32_t streams;
    uint32_t y_stride;
} PcQ4M2;

static uint32_t rng_state = 0x2468ACE1u;
static uint32_t xorshift32(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}

static float randf(float lo, float hi) {
    float u = (float)(xorshift32() & 0xFFFFFFu) / (float)0x1000000u;
    return lo + u * (hi - lo);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static float cut_bf16(float x) { return bf16_to_f32(f32_to_bf16(x)); }
static float tf_silu(float x) { return x / (1.0f + expf(-x)); }

static uint32_t *load_spv(const char *path, size_t *out_bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t *buf = (uint32_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "read %s failed\n", path); exit(1); }
    fclose(f);
    *out_bytes = (size_t)sz;
    return buf;
}

static int bf16_ulp_diff(uint16_t a, uint16_t b) {
    if (a == b) return 0;
    int32_t ia = (a & 0x8000u) ? -(int32_t)(a & 0x7FFFu) : (int32_t)(a & 0x7FFFu);
    int32_t ib = (b & 0x8000u) ? -(int32_t)(b & 0x7FFFu) : (int32_t)(b & 0x7FFFu);
    int32_t d = ia - ib;
    return d < 0 ? -d : d;
}

static void fill_q4(uint8_t *w, uint16_t *sc, uint16_t *bi, uint32_t n, uint32_t k) {
    uint32_t k2 = k / 2, g = k / 64;
    for (size_t i = 0; i < (size_t)n * k2; i++) w[i] = (uint8_t)(xorshift32() & 0xFFu);
    for (size_t i = 0; i < (size_t)n * g; i++) {
        sc[i] = f32_to_bf16(randf(0.002f, 0.04f));
        bi[i] = f32_to_bf16(randf(-0.25f, 0.05f));
    }
}

static double dot_q4_ref(const uint16_t *x, const uint8_t *w_row, const uint16_t *sc_row, const uint16_t *bi_row, uint32_t k) {
    double acc = 0.0;
    for (uint32_t i = 0; i < k; i++) {
        uint8_t byte = w_row[i >> 1];
        uint8_t q = (i & 1u) ? (byte >> 4) : (byte & 0x0Fu);
        uint32_t g = i >> 6;
        double wv = (double)q * (double)bf16_to_f32(sc_row[g]) + (double)bf16_to_f32(bi_row[g]);
        acc += wv * (double)bf16_to_f32(x[i]);
    }
    return acc;
}

static int test_shared_gua(void *vk, uint32_t pipe_id, uint32_t n, uint32_t k) {
    size_t x_sz = (size_t)2 * k * 2, w_sz = (size_t)n * (k / 2), s_sz = (size_t)n * (k / 64) * 2, y_sz = (size_t)2 * n * 2;
    void *px, *pwg, *psg, *pbg, *pwu, *psu, *pbu, *py;
    int32_t bx  = tf_vk_l0_alloc(vk, x_sz, &px);
    int32_t bwg = tf_vk_l0_alloc(vk, w_sz, &pwg);
    int32_t bsg = tf_vk_l0_alloc(vk, s_sz, &psg);
    int32_t bbg = tf_vk_l0_alloc(vk, s_sz, &pbg);
    int32_t bwu = tf_vk_l0_alloc(vk, w_sz, &pwu);
    int32_t bsu = tf_vk_l0_alloc(vk, s_sz, &psu);
    int32_t bbu = tf_vk_l0_alloc(vk, s_sz, &pbu);
    int32_t by  = tf_vk_l0_alloc(vk, y_sz, &py);
    if (bx < 0 || bwg < 0 || bsg < 0 || bbg < 0 || bwu < 0 || bsu < 0 || bbu < 0 || by < 0) return 1;

    uint16_t *hx  = (uint16_t *)malloc(x_sz);
    uint8_t  *hwg = (uint8_t  *)malloc(w_sz);
    uint16_t *hsg = (uint16_t *)malloc(s_sz);
    uint16_t *hbg = (uint16_t *)malloc(s_sz);
    uint8_t  *hwu = (uint8_t  *)malloc(w_sz);
    uint16_t *hsu = (uint16_t *)malloc(s_sz);
    uint16_t *hbu = (uint16_t *)malloc(s_sz);
    uint16_t *hy  = (uint16_t *)malloc(y_sz);
    for (size_t i = 0; i < (size_t)2 * k; i++) hx[i] = f32_to_bf16(randf(-1.5f, 1.5f));
    fill_q4(hwg, hsg, hbg, n, k);
    fill_q4(hwu, hsu, hbu, n, k);
    memcpy(px, hx, x_sz);
    memcpy(pwg, hwg, w_sz); memcpy(psg, hsg, s_sz); memcpy(pbg, hbg, s_sz);
    memcpy(pwu, hwu, w_sz); memcpy(psu, hsu, s_sz); memcpy(pbu, hbu, s_sz);
    memset(py, 0, y_sz);

    int32_t bufs[8] = { bx, bwg, bsg, bbg, bwu, bsu, bbu, by };
    int32_t sid = tf_vk_l0_make_set(vk, pipe_id, bufs, 8);
    PcShGua pc = { n, k };
    if (tf_vk_l0_begin(vk) != 0) return 1;
    tf_vk_l0_dispatch(vk, pipe_id, sid, &pc, sizeof(pc), (n + 7u) / 8u, 1, 1);
    if (tf_vk_l0_submit_wait(vk) != 0) return 2;
    memcpy(hy, py, y_sz);

    int max_ulp = 0, nonzero_ulp = 0;
    float max_abs = 0.0f;
    for (uint32_t t = 0; t < 2; t++) {
        const uint16_t *xt = hx + (size_t)t * k;
        for (uint32_t c = 0; c < n; c++) {
            double dg = dot_q4_ref(xt, hwg + (size_t)c * (k / 2), hsg + (size_t)c * (k / 64), hbg + (size_t)c * (k / 64), k);
            double du = dot_q4_ref(xt, hwu + (size_t)c * (k / 2), hsu + (size_t)c * (k / 64), hbu + (size_t)c * (k / 64), k);
            float ref_f = cut_bf16(tf_silu(cut_bf16((float)dg))) * cut_bf16((float)du);
            uint16_t ref_b = f32_to_bf16(ref_f);
            uint16_t got_b = hy[(size_t)t * n + c];
            int u = bf16_ulp_diff(got_b, ref_b);
            if (u > 0) nonzero_ulp++;
            if (u > max_ulp) max_ulp = u;
            float ad = fabsf(bf16_to_f32(got_b) - bf16_to_f32(ref_b));
            if (ad > max_abs) max_abs = ad;
        }
    }
    free(hx); free(hwg); free(hsg); free(hbg); free(hwu); free(hsu); free(hbu); free(hy);
    printf("shared_gate_up_act_q4_m2 N=%4u K=%4u: max_bf16_ulp=%d (diff_elems=%d/%u) max_abs=%.3e %s\n",
           n, k, max_ulp, nonzero_ulp, 2u * n, max_abs, max_ulp <= 1 ? "PASS" : "FAIL");
    return max_ulp <= 1 ? 0 : 1;
}

static int test_sn_m2(void *vk, uint32_t pipe_id, uint32_t n, uint32_t k, uint32_t act_mode) {
    uint32_t out_off = 16u;
    uint32_t y_stride = n + 32u;
    size_t x_sz = (size_t)2 * k * 2, w_sz = (size_t)n * (k / 2), s_sz = (size_t)n * (k / 64) * 2, y_sz = (size_t)2 * y_stride * 2;
    void *px, *pw, *ps, *pb, *py;
    int32_t bx = tf_vk_l0_alloc(vk, x_sz, &px);
    int32_t bw = tf_vk_l0_alloc(vk, w_sz, &pw);
    int32_t bs = tf_vk_l0_alloc(vk, s_sz, &ps);
    int32_t bb = tf_vk_l0_alloc(vk, s_sz, &pb);
    int32_t by = tf_vk_l0_alloc(vk, y_sz, &py);
    if (bx < 0 || bw < 0 || bs < 0 || bb < 0 || by < 0) return 1;

    uint16_t *hx = (uint16_t *)malloc(x_sz);
    uint8_t  *hw = (uint8_t  *)malloc(w_sz);
    uint16_t *hs = (uint16_t *)malloc(s_sz);
    uint16_t *hb = (uint16_t *)malloc(s_sz);
    uint16_t *hy = (uint16_t *)malloc(y_sz);
    for (size_t i = 0; i < (size_t)2 * k; i++) hx[i] = f32_to_bf16(randf(-1.5f, 1.5f));
    fill_q4(hw, hs, hb, n, k);
    memcpy(px, hx, x_sz); memcpy(pw, hw, w_sz); memcpy(ps, hs, s_sz); memcpy(pb, hb, s_sz);
    memset(py, 0, y_sz);

    int32_t bufs[5] = { bx, bw, bs, bb, by };
    int32_t sid = tf_vk_l0_make_set(vk, pipe_id, bufs, 5);
    PcQ4M2 pc = { n, k, out_off, act_mode, 4u, y_stride };
    if (tf_vk_l0_begin(vk) != 0) return 1;
    tf_vk_l0_dispatch(vk, pipe_id, sid, &pc, sizeof(pc), n, 1, 1);
    if (tf_vk_l0_submit_wait(vk) != 0) return 2;
    memcpy(hy, py, y_sz);

    int max_ulp = 0, nonzero_ulp = 0;
    float max_abs = 0.0f;
    for (uint32_t t = 0; t < 2; t++) {
        const uint16_t *xt = hx + (size_t)t * k;
        for (uint32_t c = 0; c < n; c++) {
            double d = dot_q4_ref(xt, hw + (size_t)c * (k / 2), hs + (size_t)c * (k / 64), hb + (size_t)c * (k / 64), k);
            uint16_t ref_b = f32_to_bf16((float)d);
            if (act_mode == 1u) {
                ref_b = f32_to_bf16(tf_silu(cut_bf16(bf16_to_f32(ref_b) / 4.0f)));
            }
            uint16_t got_b = hy[(size_t)t * y_stride + out_off + c];
            int u = bf16_ulp_diff(got_b, ref_b);
            if (u > 0) nonzero_ulp++;
            if (u > max_ulp) max_ulp = u;
            float ad = fabsf(bf16_to_f32(got_b) - bf16_to_f32(ref_b));
            if (ad > max_abs) max_abs = ad;
        }
    }
    free(hx); free(hw); free(hs); free(hb); free(hy);
    printf("q4_gemv_sn_m2            N=%4u K=%4u act=%u: max_bf16_ulp=%d (diff_elems=%d/%u) max_abs=%.3e %s\n",
           n, k, act_mode, max_ulp, nonzero_ulp, 2u * n, max_abs, max_ulp <= 1 ? "PASS" : "FAIL");
    return max_ulp <= 1 ? 0 : 1;
}

int main(void) {
    size_t sz0 = 0, sz1 = 0;
    uint32_t *spv0 = load_spv("engine/vulkan_m1/shaders/spv/shared_gate_up_act_q4_m2.spv", &sz0);
    uint32_t *spv1 = load_spv("engine/vulkan_m1/shaders/spv/q4_gemv_sn_m2.spv", &sz1);

    TfVkSpv pipes[2] = {
        { spv0, sz0, 8, sizeof(PcShGua) },
        { spv1, sz1, 5, sizeof(PcQ4M2) },
    };
    void *vk = tf_vk_l0_open(pipes, 2);
    if (!vk) { fprintf(stderr, "tf_vk_l0_open failed\n"); return 1; }

    int rc = 0;
    rc |= test_shared_gua(vk, 0, 512, 2048);
    rc |= test_shared_gua(vk, 0, 512, 384);  // exercises K%256==128 tail
    rc |= test_sn_m2(vk, 1, 256, 8192, 1);   // hc_down
    rc |= test_sn_m2(vk, 1, 512, 2048, 0);   // k_proj / v_proj
    rc |= test_sn_m2(vk, 1, 2048, 4096, 0);  // wout
    rc |= test_sn_m2(vk, 1, 256, 512, 0);    // exercises K%1024==512 tail
    rc |= test_sn_m2(vk, 1, 256, 1536, 1);   // exercises main loop + K%1024==512 tail

    tf_vk_l0_close(vk);
    free(spv0);
    free(spv1);
    return rc;
}
