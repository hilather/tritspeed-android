/*
 * Host Vulkan verification test for the Job 2 batched INT8 ternary expert prefill shaders:
 *   - ts_rot_bf16_q8.spv, ts_rot_f32_q8.spv, ts_rot_f32_pairs_q8.spv, ts_quant_i8.spv
 *   - moe_ptq_gate_up_idot_v2_mb.spv, moe_ptq_down_idot_v2_mb.spv
 *
 * Tests 1-plane & 2-plane packs, all 4 weight buffers (W0..W3 via SINFO), all tile counts
 * cnt=1..8 (both cnt<=4 and cnt>4 SSA paths), and grains 0/1/2 against an exact CPU reference.
 */
#include "../engine/vulkan_m1/vk_layer0.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t g_rng = 0x20261222u;
static uint32_t xorshift32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}
static float rand_f32(float lo, float hi) {
    return lo + (hi - lo) * ((float)(xorshift32() & 0xFFFFFFu) / (float)0x1000000u);
}

static uint16_t f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}
static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            float v = ldexpf((float)mant, -24);
            return sign ? -v : v;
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

static uint8_t encode5_trits(const uint8_t t[5]) {
    uint32_t q = (uint32_t)t[0] * 81u + (uint32_t)t[1] * 27u + (uint32_t)t[2] * 9u +
                 (uint32_t)t[3] * 3u + (uint32_t)t[4];
    return (uint8_t)((q * 256u + 242u) / 243u);
}

static void pack_ptq_plane128(const uint8_t trits[128], uint16_t d_f16, uint32_t out7[7]) {
    uint8_t bytes[26];
    for (uint32_t wd = 0; wd < 4; ++wd) {
        for (uint32_t sub = 0; sub < 4; ++sub) {
            uint8_t t5[5];
            for (uint32_t s = 0; s < 5; ++s) t5[s] = trits[4u * (wd + 4u * s) + sub];
            bytes[4u * wd + sub] = encode5_trits(t5);
        }
    }
    for (uint32_t wd = 0; wd < 2; ++wd) {
        for (uint32_t sub = 0; sub < 4; ++sub) {
            uint8_t t5[5];
            for (uint32_t s = 0; s < 5; ++s) t5[s] = trits[4u * (20u + wd + 2u * s) + sub];
            bytes[16u + 4u * wd + sub] = encode5_trits(t5);
        }
    }
    uint8_t te[5] = { trits[120], trits[122], trits[124], trits[126], 0 };
    uint8_t to[5] = { trits[121], trits[123], trits[125], trits[127], 0 };
    bytes[24] = encode5_trits(te);
    bytes[25] = encode5_trits(to);
    for (uint32_t w = 0; w < 6; ++w) {
        out7[w] = (uint32_t)bytes[4 * w + 0] | ((uint32_t)bytes[4 * w + 1] << 8) |
                  ((uint32_t)bytes[4 * w + 2] << 16) | ((uint32_t)bytes[4 * w + 3] << 24);
    }
    out7[6] = (uint32_t)bytes[24] | ((uint32_t)bytes[25] << 8) | ((uint32_t)d_f16 << 16);
}

static void cpu_h128_rot(const float *in, const int8_t signs[128], float *out) {
    float buf[128];
    for (int i = 0; i < 128; ++i) buf[i] = in[i] * (float)signs[i];
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += 2 * h) {
            for (int j = 0; j < h; ++j) {
                float a = buf[i + j];
                float b = buf[i + j + h];
                buf[i + j] = a + b;
                buf[i + j + h] = a - b;
            }
        }
    }
    const float inv = 1.0f / sqrtf(128.0f);
    for (int i = 0; i < 128; ++i) out[i] = buf[i] * inv;
}

static int8_t cpu_quant_rne(float x) {
    if (isnan(x) || isinf(x)) return 0;
    float r = rintf(x);
    if (r > 127.0f) return 127;
    if (r < -127.0f) return -127;
    return (int8_t)r;
}

static void cpu_quant_vec(const float *x, uint32_t k, uint32_t grain, int8_t *q_out, float *sc_out) {
    if (grain == 0) {
        float amax = 0.0f;
        for (uint32_t i = 0; i < k; ++i) { float a = fabsf(x[i]); if (a > amax) amax = a; }
        float sc = (amax == 0.0f) ? 0.0f : (amax / 127.0f);
        float inv = (amax == 0.0f) ? 0.0f : (127.0f / amax);
        sc_out[0] = sc;
        for (uint32_t i = 0; i < k; ++i) q_out[i] = (amax == 0.0f) ? 0 : cpu_quant_rne(x[i] * inv);
    } else {
        uint32_t gsz = (grain == 1) ? 128u : 32u;
        uint32_t ng = k / gsz;
        for (uint32_t g = 0; g < ng; ++g) {
            float amax = 0.0f;
            for (uint32_t j = 0; j < gsz; ++j) { float a = fabsf(x[g * gsz + j]); if (a > amax) amax = a; }
            float sc = (amax == 0.0f) ? 0.0f : (amax / 127.0f);
            float inv = (amax == 0.0f) ? 0.0f : (127.0f / amax);
            sc_out[g] = sc;
            for (uint32_t j = 0; j < gsz; ++j) {
                q_out[g * gsz + j] = (amax == 0.0f) ? 0 : cpu_quant_rne(x[g * gsz + j] * inv);
            }
        }
    }
}

static uint32_t *load_spv(const char *path, size_t *out_bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "FAIL: cannot open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || (sz & 3) != 0) { fclose(f); return NULL; }
    uint32_t *buf = (uint32_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *out_bytes = (size_t)sz;
    return buf;
}

typedef struct { uint32_t len, n; float inv_sqrt_n; } PcRot;
typedef struct { uint32_t len, n; float inv_sqrt_n; uint32_t pair_off, pair_cnt; } PcRotPairs;
typedef struct { uint32_t M, K, grain, _pad; } PcQuant;
typedef struct { uint32_t n_tiles, n, k; } PcMbV2;
typedef struct { uint32_t n_tiles, k, other_dim, mode, _pad; } PcScProjMb;

int main(void) {
    size_t sz_q8 = 0, sz_rbf = 0, sz_rf32 = 0, sz_rp = 0, sz_gu = 0, sz_dn = 0;
    size_t sz_scp = 0, sz_gusc = 0, sz_dnsc = 0;
    uint32_t *w_q8 = load_spv("engine/vulkan_m1/shaders/spv/ts_quant_i8.spv", &sz_q8);
    uint32_t *w_rbf = load_spv("engine/vulkan_m1/shaders/spv/ts_rot_bf16_q8.spv", &sz_rbf);
    uint32_t *w_rf32 = load_spv("engine/vulkan_m1/shaders/spv/ts_rot_f32_q8.spv", &sz_rf32);
    uint32_t *w_rp = load_spv("engine/vulkan_m1/shaders/spv/ts_rot_f32_pairs_q8.spv", &sz_rp);
    uint32_t *w_gu = load_spv("engine/vulkan_m1/shaders/spv/moe_ptq_gate_up_idot_v2_mb.spv", &sz_gu);
    uint32_t *w_dn = load_spv("engine/vulkan_m1/shaders/spv/moe_ptq_down_idot_v2_mb.spv", &sz_dn);
    uint32_t *w_scp = load_spv("engine/vulkan_m1/shaders/spv/moe_sc_proj_mb.spv", &sz_scp);
    uint32_t *w_gusc = load_spv("engine/vulkan_m1/shaders/spv/moe_ptq_gate_up_idot_v2_mb_sc.spv", &sz_gusc);
    uint32_t *w_dnsc = load_spv("engine/vulkan_m1/shaders/spv/moe_ptq_down_idot_v2_mb_sc.spv", &sz_dnsc);
    if (!w_q8 || !w_rbf || !w_rf32 || !w_rp || !w_gu || !w_dn || !w_scp || !w_gusc || !w_dnsc) return 1;

    TfVkSpv pipes[VK_PIPE_COUNT];
    memset(pipes, 0, sizeof(pipes));
    /* Populate dummy bindings for unused pipes with ts_quant_i8 so tf_vk_l0_open stays fast. */
    for (uint32_t i = 0; i < VK_PIPE_COUNT; ++i) {
        pipes[i] = (TfVkSpv){ w_q8, sz_q8, 3, 16 };
    }
    pipes[VK_PIPE_TS_SC_PROJ_MB] = (TfVkSpv){ w_scp, sz_scp, 10, 20 };
    pipes[VK_PIPE_TS_QUANT_I8] = (TfVkSpv){ w_q8, sz_q8, 3, 16 };
    pipes[VK_PIPE_TS_ROT_BF16_Q8] = (TfVkSpv){ w_rbf, sz_rbf, 4, 12 };
    pipes[VK_PIPE_TS_ROT_F32_Q8] = (TfVkSpv){ w_rf32, sz_rf32, 4, 12 };
    pipes[VK_PIPE_TS_ROT_F32_PAIRS_Q8] = (TfVkSpv){ w_rp, sz_rp, 5, 20 };
    pipes[VK_PIPE_TS_GATE_UP_IDOT_V2_MB] = (TfVkSpv){ w_gu, sz_gu, 10, 12 };
    pipes[VK_PIPE_TS_DOWN_IDOT_V2_MB] = (TfVkSpv){ w_dn, sz_dn, 10, 12 };
    pipes[VK_PIPE_TS_GATE_UP_IDOT_V2_MB_SC] = (TfVkSpv){ w_gusc, sz_gusc, 12, 12 };
    pipes[VK_PIPE_TS_DOWN_IDOT_V2_MB_SC] = (TfVkSpv){ w_dnsc, sz_dnsc, 12, 12 };

    void *vk = NULL;
    for (int dev = 0; dev < 8; ++dev) {
        char dbuf[16];
        snprintf(dbuf, sizeof(dbuf), "%d", dev);
        setenv("TF_VK_DEV_IDX", dbuf, 1);
        void *cand = tf_vk_l0_open(pipes, VK_PIPE_COUNT);
        if (!cand) break;
        if (tf_vk_l0_has_idot4x8(cand)) { vk = cand; break; }
        tf_vk_l0_close(cand);
    }
    if (!vk) {
        printf("ts_prefill_idot_mb_test: SKIP (no Vulkan device with accelerated dot4x8)\n");
        return 0;
    }

    const uint32_t D = 256, MI = 256;
    const uint32_t N_TILES = 8; /* cnt = 1, 2, 3, 4, 5, 6, 7, 8 -> 36 pairs total! */
    const uint32_t N_PAIRS = 36;
    const uint32_t N_TOK = 12;

    void *p_xbf = NULL, *p_xf = NULL, *p_xq = NULL, *p_xsc = NULL;
    void *p_h = NULL, *p_hr = NULL, *p_hq = NULL, *p_hsc = NULL;
    void *p_y = NULL, *p_sin = NULL, *p_smid = NULL;
    void *p_w[4] = {NULL, NULL, NULL, NULL};
    void *p_tiles = NULL, *p_pairs = NULL, *p_sinfo = NULL, *p_scinfo = NULL, *p_z = NULL;

    int32_t b_xbf = tf_vk_l0_alloc(vk, N_TOK * D * 2, &p_xbf);
    int32_t b_xf = tf_vk_l0_alloc(vk, N_TOK * D * 4, &p_xf);
    int32_t b_xq = tf_vk_l0_alloc(vk, N_TOK * D, &p_xq);
    int32_t b_xsc = tf_vk_l0_alloc(vk, N_TOK * (D / 32) * 4, &p_xsc);
    int32_t b_h = tf_vk_l0_alloc(vk, N_PAIRS * MI * 4, &p_h);
    int32_t b_hr = tf_vk_l0_alloc(vk, N_PAIRS * MI * 4, &p_hr);
    int32_t b_hq = tf_vk_l0_alloc(vk, N_PAIRS * MI, &p_hq);
    int32_t b_hsc = tf_vk_l0_alloc(vk, N_PAIRS * (MI / 32) * 4, &p_hsc);
    int32_t b_y = tf_vk_l0_alloc(vk, N_PAIRS * D * 2, &p_y);
    int32_t b_sin = tf_vk_l0_alloc(vk, 128, &p_sin);
    int32_t b_smid = tf_vk_l0_alloc(vk, 128, &p_smid);
    int32_t b_tiles = tf_vk_l0_alloc(vk, N_TILES * 16, &p_tiles);
    int32_t b_pairs = tf_vk_l0_alloc(vk, N_PAIRS * 8, &p_pairs);
    int32_t b_sinfo = tf_vk_l0_alloc(vk, N_TILES * 4, &p_sinfo);
    int32_t b_scinfo = tf_vk_l0_alloc(vk, N_TILES * 8, &p_scinfo);
    int32_t b_z = tf_vk_l0_alloc(vk, N_PAIRS * 128 * 4, &p_z);

    const uint32_t GU_RANK = 32u, DN_RANK = 16u;
    const uint32_t sc_gu_words = 2u * MI * (GU_RANK >> 5u) + D * (GU_RANK >> 5u) + (GU_RANK >> 1u);
    const uint32_t sc_dn_words = D * (DN_RANK >> 3u) + DN_RANK * (MI >> 3u) + DN_RANK;
    const uint32_t max_exp_words = (2 * MI * (D / 128) + D * (MI / 128)) * 14u + sc_gu_words + sc_dn_words;
    int32_t b_w[4];
    for (int bi = 0; bi < 4; ++bi) {
        b_w[bi] = tf_vk_l0_alloc(vk, (size_t)N_TILES * max_exp_words * 4u, &p_w[bi]);
        if (b_w[bi] < 0 || !p_w[bi]) { fprintf(stderr, "FAIL: vk alloc b_w[%d]\n", bi); return 1; }
        memset(p_w[bi], 0, (size_t)N_TILES * max_exp_words * 4u);
    }
    if (b_xbf < 0 || b_xf < 0 || b_xq < 0 || b_xsc < 0 || b_h < 0 || b_hr < 0 ||
        b_hq < 0 || b_hsc < 0 || b_y < 0 || b_sin < 0 || b_smid < 0 ||
        b_tiles < 0 || b_pairs < 0 || b_sinfo < 0 || b_scinfo < 0 || b_z < 0) {
        fprintf(stderr, "FAIL: vk alloc failed\n");
        return 1;
    }

    int8_t *sin8 = (int8_t *)p_sin, *smid8 = (int8_t *)p_smid;
    for (int i = 0; i < 128; ++i) {
        sin8[i] = (xorshift32() & 1u) ? 1 : -1;
        smid8[i] = (xorshift32() & 1u) ? 1 : -1;
    }

    uint16_t *xbf = (uint16_t *)p_xbf;
    float *xf = (float *)p_xf;
    for (uint32_t m = 0; m < N_TOK; ++m) {
        for (uint32_t j = 0; j < D; ++j) {
            uint16_t bh = f32_to_bf16(rand_f32(-1.5f, 1.5f));
            xbf[m * D + j] = bh;
        }
        for (uint32_t b = 0; b < D / 128; ++b) {
            float tmp[128];
            for (uint32_t j = 0; j < 128; ++j) tmp[j] = bf16_to_f32(xbf[m * D + b * 128 + j]);
            cpu_h128_rot(tmp, sin8, xf + m * D + b * 128);
        }
    }

    /* Pack 8 synthetic experts covering both 1-plane (even tid) & 2-plane (odd tid) across W0..W3. */
    uint32_t *sinfo = (uint32_t *)p_sinfo;
    uint32_t *tiles = (uint32_t *)p_tiles;
    uint32_t *pairs = (uint32_t *)p_pairs;
    /* Keep decoded FP32 weights for exact CPU reference: [tid][row][k] */
    float *w_gu_ref[8], *w_dn_ref[8];
    uint8_t *trits_gu[8], *trits_dn[8];
    float *d_gu[8], *d_dn[8];
    uint32_t tile_planes[8];

    uint32_t pair_cur = 0;
    for (uint32_t tid = 0; tid < N_TILES; ++tid) {
        uint32_t pl = (tid & 1u) + 1u; /* 1 or 2 planes */
        uint32_t buf_id = tid & 3u;    /* tests W0, W1, W2, W3 */
        uint32_t cnt = tid + 1u;       /* tests cnt = 1, 2, 3, 4, 5, 6, 7, 8 */
        tile_planes[tid] = pl;
        uint32_t base_w = (tid / 4u) * max_exp_words;
        sinfo[tid] = (base_w & 0x1fffffffu) | ((pl - 1u) << 30u) | ((buf_id & 1u) << 31u) | (((buf_id >> 1u) & 1u) << 29u);
        tiles[tid * 4 + 0] = tid;
        tiles[tid * 4 + 1] = pair_cur;
        tiles[tid * 4 + 2] = cnt;
        tiles[tid * 4 + 3] = 0;
        for (uint32_t m = 0; m < cnt; ++m) {
            pairs[(pair_cur + m) * 2 + 0] = (pair_cur + m) % N_TOK;
            pairs[(pair_cur + m) * 2 + 1] = pair_cur + m;
        }
        pair_cur += cnt;

        uint32_t nb_d = D / 128, nb_m = MI / 128;
        w_gu_ref[tid] = (float *)calloc(2 * MI * D, sizeof(float));
        w_dn_ref[tid] = (float *)calloc(D * MI, sizeof(float));
        trits_gu[tid] = (uint8_t *)malloc(2 * MI * pl * D);
        trits_dn[tid] = (uint8_t *)malloc(D * pl * MI);
        d_gu[tid] = (float *)malloc(2 * MI * nb_d * pl * sizeof(float));
        d_dn[tid] = (float *)malloc(D * nb_m * pl * sizeof(float));

        uint32_t *wbuf = (uint32_t *)p_w[buf_id] + base_w;
        uint32_t bw = 7u * pl;
        for (uint32_t r = 0; r < 2 * MI; ++r) {
            for (uint32_t blk = 0; blk < nb_d; ++blk) {
                for (uint32_t p = 0; p < pl; ++p) {
                    uint8_t t128[128];
                    uint16_t dh = f32_to_f16(rand_f32(0.01f, 0.04f));
                    float df = f16_to_f32(dh);
                    d_gu[tid][(r * nb_d + blk) * pl + p] = df;
                    for (uint32_t j = 0; j < 128; ++j) {
                        uint32_t rv = xorshift32() & 3u;
                        uint8_t tv = (rv == 0) ? 0 : (rv == 1) ? 2 : 1;
                        t128[j] = tv;
                        trits_gu[tid][((r * pl + p) * D) + blk * 128 + j] = tv;
                        w_gu_ref[tid][r * D + blk * 128 + j] += (float)((int)tv - 1) * df;
                    }
                    pack_ptq_plane128(t128, dh, wbuf + r * nb_d * bw + blk * bw + 7u * p);
                }
            }
        }
        uint32_t *dn_w = wbuf + 2 * MI * nb_d * bw;
        for (uint32_t r = 0; r < D; ++r) {
            for (uint32_t blk = 0; blk < nb_m; ++blk) {
                for (uint32_t p = 0; p < pl; ++p) {
                    uint8_t t128[128];
                    uint16_t dh = f32_to_f16(rand_f32(0.01f, 0.04f));
                    float df = f16_to_f32(dh);
                    d_dn[tid][(r * nb_m + blk) * pl + p] = df;
                    for (uint32_t j = 0; j < 128; ++j) {
                        uint32_t rv = xorshift32() & 3u;
                        uint8_t tv = (rv == 0) ? 0 : (rv == 1) ? 2 : 1;
                        t128[j] = tv;
                        trits_dn[tid][((r * pl + p) * MI) + blk * 128 + j] = tv;
                        w_dn_ref[tid][r * MI + blk * 128 + j] += (float)((int)tv - 1) * df;
                    }
                    pack_ptq_plane128(t128, dh, dn_w + r * nb_m * bw + blk * bw + 7u * p);
                }
            }
        }
        /* Pack PR 56 sidecar right after ternary weights: U_g/U_u, V, a (bf16), B (u4), A (u4), ad (f32). */
        uint32_t sc_off = (2u * MI * nb_d + D * nb_m) * bw;
        uint32_t *scinfo = (uint32_t *)p_scinfo;
        scinfo[tid * 2 + 0] = sc_off;
        scinfo[tid * 2 + 1] = GU_RANK | (DN_RANK << 16u);
        uint32_t *scw = wbuf + sc_off;
        for (uint32_t i = 0; i < 2u * MI + D; ++i) scw[i] = xorshift32();
        for (uint32_t i = 0; i < (GU_RANK >> 1u); ++i) {
            uint16_t a0 = f32_to_bf16(rand_f32(0.0005f, 0.002f));
            uint16_t a1 = f32_to_bf16(rand_f32(0.0005f, 0.002f));
            scw[2u * MI + D + i] = (uint32_t)a0 | ((uint32_t)a1 << 16u);
        }
        uint32_t *dn_sc = scw + sc_gu_words;
        for (uint32_t i = 0; i < D * (DN_RANK >> 3u) + DN_RANK * (MI >> 3u); ++i) dn_sc[i] = xorshift32();
        for (uint32_t r = 0; r < DN_RANK; ++r) {
            float adv = rand_f32(0.0001f, 0.0005f);
            memcpy(&dn_sc[D * (DN_RANK >> 3u) + DN_RANK * (MI >> 3u) + r], &adv, 4);
        }
    }

    int32_t s_q_x = tf_vk_l0_make_set(vk, VK_PIPE_TS_QUANT_I8, (int32_t[]){ b_xf, b_xq, b_xsc }, 3);
    int32_t s_q_h = tf_vk_l0_make_set(vk, VK_PIPE_TS_QUANT_I8, (int32_t[]){ b_hr, b_hq, b_hsc }, 3);
    int32_t s_rbf = tf_vk_l0_make_set(vk, VK_PIPE_TS_ROT_BF16_Q8, (int32_t[]){ b_xbf, b_sin, b_xq, b_xsc }, 4);
    int32_t s_rf32 = tf_vk_l0_make_set(vk, VK_PIPE_TS_ROT_F32_Q8, (int32_t[]){ b_h, b_smid, b_hq, b_hsc }, 4);
    int32_t s_rp = tf_vk_l0_make_set(vk, VK_PIPE_TS_ROT_F32_PAIRS_Q8, (int32_t[]){ b_h, b_smid, b_hq, b_hsc, b_pairs }, 5);
    int32_t s_gu = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_IDOT_V2_MB,
                                     (int32_t[]){ b_xq, b_w[0], b_w[1], b_tiles, b_pairs, b_sinfo, b_h, b_w[2], b_w[3], b_xsc }, 10);
    int32_t s_dn = tf_vk_l0_make_set(vk, VK_PIPE_TS_DOWN_IDOT_V2_MB,
                                     (int32_t[]){ b_hq, b_w[0], b_w[1], b_tiles, b_pairs, b_sinfo, b_y, b_w[2], b_w[3], b_hsc }, 10);
    int32_t s_scp_gu = tf_vk_l0_make_set(vk, VK_PIPE_TS_SC_PROJ_MB,
                                         (int32_t[]){ b_xf, b_w[0], b_w[1], b_w[2], b_w[3], b_tiles, b_pairs, b_sinfo, b_scinfo, b_z }, 10);
    int32_t s_scp_dn = tf_vk_l0_make_set(vk, VK_PIPE_TS_SC_PROJ_MB,
                                         (int32_t[]){ b_hr, b_w[0], b_w[1], b_w[2], b_w[3], b_tiles, b_pairs, b_sinfo, b_scinfo, b_z }, 10);
    int32_t s_gu_sc = tf_vk_l0_make_set(vk, VK_PIPE_TS_GATE_UP_IDOT_V2_MB_SC,
                                        (int32_t[]){ b_xq, b_w[0], b_w[1], b_tiles, b_pairs, b_sinfo, b_h, b_w[2], b_w[3], b_xsc, b_scinfo, b_z }, 12);
    int32_t s_dn_sc = tf_vk_l0_make_set(vk, VK_PIPE_TS_DOWN_IDOT_V2_MB_SC,
                                        (int32_t[]){ b_hq, b_w[0], b_w[1], b_tiles, b_pairs, b_sinfo, b_y, b_w[2], b_w[3], b_hsc, b_scinfo, b_z }, 12);

    for (uint32_t grain = 0; grain <= 2; ++grain) {
        if (tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_TS_ROT_BF16_Q8, grain) != 0 ||
            tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_TS_ROT_F32_Q8, grain) != 0 ||
            tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_TS_ROT_F32_PAIRS_Q8, grain) != 0 ||
            tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_TS_GATE_UP_IDOT_V2_MB, grain) != 0 ||
            tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_TS_DOWN_IDOT_V2_MB, grain) != 0) {
            fprintf(stderr, "FAIL: compile_pipe_spec_u32 failed for grain=%u\n", grain);
            return 1;
        }

        /* 1. Quantize X on GPU (fused rot+q8 for grain 1,2; ts_quant_i8 for grain 0) */
        memset(p_xq, 0, N_TOK * D);
        memset(p_xsc, 0, N_TOK * (D / 32) * 4);
        memset(p_h, 0, N_PAIRS * MI * 4);
        memset(p_hq, 0, N_PAIRS * MI);
        memset(p_hsc, 0, N_PAIRS * (MI / 32) * 4);
        memset(p_y, 0, N_PAIRS * D * 2);

        if (tf_vk_l0_begin(vk) != 0) return 1;
        if (grain == 0) {
            PcQuant pcq = { N_TOK, D, grain, 0 };
            tf_vk_l0_dispatch(vk, VK_PIPE_TS_QUANT_I8, s_q_x, &pcq, sizeof(pcq), 1, N_TOK, 1);
        } else {
            PcRot pcr = { D, 128, 1.0f / sqrtf(128.0f) };
            tf_vk_l0_dispatch(vk, VK_PIPE_TS_ROT_BF16_Q8, s_rbf, &pcr, sizeof(pcr), D / 128, N_TOK, 1);
        }
        PcMbV2 pc_gu = { N_TILES, MI, D };
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_GATE_UP_IDOT_V2_MB, s_gu, &pc_gu, sizeof(pc_gu), (MI + 63) / 64, N_TILES, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) return 1;

        /* Verify X quantization vs CPU */
        uint32_t sc_per_tok = (grain == 0) ? 1u : (grain == 1) ? (D / 128) : (D / 32);
        int8_t cpu_xq[N_TOK * D];
        float cpu_xsc[N_TOK * (D / 32)];
        for (uint32_t m = 0; m < N_TOK; ++m) {
            cpu_quant_vec(xf + m * D, D, grain, cpu_xq + m * D, cpu_xsc + m * sc_per_tok);
        }
        int q_diff = 0;
        for (uint32_t i = 0; i < N_TOK * D; ++i) {
            int d = abs((int)((int8_t *)p_xq)[i] - (int)cpu_xq[i]);
            if (d > q_diff) q_diff = d;
        }
        if (q_diff > 1) {
            fprintf(stderr, "FAIL grain=%u rot/quant X max int8 diff=%d\n", grain, q_diff);
            return 1;
        }

        /* Now rotate+quantize H and run down_proj! Test BOTH ts_rot_f32_pairs_q8 (grain 1) & ts_rot_f32_q8 (grain 2). */
        if (grain == 0) {
            for (uint32_t pr = 0; pr < N_PAIRS; ++pr) {
                for (uint32_t b = 0; b < MI / 128; ++b) {
                    cpu_h128_rot((float *)p_h + pr * MI + b * 128, smid8, (float *)p_hr + pr * MI + b * 128);
                }
            }
        }
        if (tf_vk_l0_begin(vk) != 0) return 1;
        if (grain == 0) {
            PcQuant pcq = { N_PAIRS, MI, grain, 0 };
            tf_vk_l0_dispatch(vk, VK_PIPE_TS_QUANT_I8, s_q_h, &pcq, sizeof(pcq), 1, N_PAIRS, 1);
        } else if (grain == 1) {
            PcRotPairs pcrp = { MI, 128, 1.0f / sqrtf(128.0f), 0, N_PAIRS };
            tf_vk_l0_dispatch(vk, VK_PIPE_TS_ROT_F32_PAIRS_Q8, s_rp, &pcrp, sizeof(pcrp), MI / 128, N_PAIRS, 1);
        } else {
            PcRot pcr = { MI, 128, 1.0f / sqrtf(128.0f) };
            tf_vk_l0_dispatch(vk, VK_PIPE_TS_ROT_F32_Q8, s_rf32, &pcr, sizeof(pcr), MI / 128, N_PAIRS, 1);
        }
        PcMbV2 pc_dn = { N_TILES, D, MI };
        tf_vk_l0_dispatch(vk, VK_PIPE_TS_DOWN_IDOT_V2_MB, s_dn, &pc_dn, sizeof(pc_dn), (D + 63) / 64, N_TILES, 1);
        if (tf_vk_l0_submit_wait(vk) != 0) return 1;

        /* Verify end-to-end gate_up + H128 + down against exact FP64 CPU reference AND exact integer dot reference! */
        double sum_sq_err = 0.0, sum_sq_ref = 0.0;
        int max_bf16_ulp = 0;
        for (uint32_t tid = 0; tid < N_TILES; ++tid) {
            uint32_t pair_off = tiles[tid * 4 + 1];
            uint32_t cnt = tiles[tid * 4 + 2];
            uint32_t pl = tile_planes[tid];
            for (uint32_t m = 0; m < cnt; ++m) {
                uint32_t x_tok = pairs[(pair_off + m) * 2 + 0];
                uint32_t out_row = pairs[(pair_off + m) * 2 + 1];
                /* 1. Exact FP64 reference */
                float h_f64[MI], hr_f64[MI];
                for (uint32_t col = 0; col < MI; ++col) {
                    double g = 0.0, u = 0.0;
                    for (uint32_t j = 0; j < D; ++j) {
                        g += (double)w_gu_ref[tid][col * D + j] * (double)xf[x_tok * D + j];
                        u += (double)w_gu_ref[tid][(MI + col) * D + j] * (double)xf[x_tok * D + j];
                    }
                    h_f64[col] = (float)((g / (1.0 + exp(-g))) * u);
                }
                for (uint32_t b = 0; b < MI / 128; ++b) cpu_h128_rot(h_f64 + b * 128, smid8, hr_f64 + b * 128);
                /* 2. Exact integer dot reference using GPU's actual HQ/HSC (checks shader bit-accuracy!) */
                const int8_t *hq_row = (const int8_t *)p_hq + out_row * MI;
                uint32_t hsc_stride = (grain == 0) ? 1u : (grain == 1) ? (MI / 128) : (MI / 32);
                const float *hsc_row = (const float *)p_hsc + out_row * hsc_stride;
                for (uint32_t col = 0; col < D; ++col) {
                    double y_ref = 0.0;
                    for (uint32_t j = 0; j < MI; ++j) y_ref += (double)w_dn_ref[tid][col * MI + j] * (double)hr_f64[j];
                    float y_int = 0.0f;
                    uint32_t nb_m = MI / 128;
                    for (uint32_t blk = 0; blk < nb_m; ++blk) {
                        for (uint32_t p = 0; p < pl; ++p) {
                            float df = d_dn[tid][(col * nb_m + blk) * pl + p];
                            if (grain == 2) {
                                for (uint32_t sb = 0; sb < 4; ++sb) {
                                    int32_t s = 0;
                                    for (uint32_t j = 0; j < 32; ++j) {
                                        int t = (int)trits_dn[tid][((col * pl + p) * MI) + blk * 128 + sb * 32 + j] - 1;
                                        s += t * (int)hq_row[blk * 128 + sb * 32 + j];
                                    }
                                    y_int += (float)s * (df * hsc_row[blk * 4 + sb]);
                                }
                            } else {
                                int32_t s = 0;
                                for (uint32_t j = 0; j < 128; ++j) {
                                    int t = (int)trits_dn[tid][((col * pl + p) * MI) + blk * 128 + j] - 1;
                                    s += t * (int)hq_row[blk * 128 + j];
                                }
                                float sa = hsc_row[(grain == 1) ? blk : 0u];
                                y_int += (float)s * (df * sa);
                            }
                        }
                    }
                    uint16_t h_gpu = ((uint16_t *)p_y)[out_row * D + col];
                    uint16_t h_ref = f32_to_bf16(y_int);
                    int ulp = abs((int)h_gpu - (int)h_ref);
                    if (ulp > max_bf16_ulp) max_bf16_ulp = ulp;
                    float y_gpu = bf16_to_f32(h_gpu);
                    double de = (double)y_gpu - y_ref;
                    sum_sq_err += de * de;
                    sum_sq_ref += y_ref * y_ref;
                }
            }
        }
        double rms_rel = sqrt(sum_sq_err / (sum_sq_ref > 0.0 ? sum_sq_ref : 1.0));
        printf("ts_prefill_idot_mb_test grain=%u: max_bf16_ulp=%d rms_rel_vs_fp64=%.5f\n", grain, max_bf16_ulp, rms_rel);
        if (max_bf16_ulp > 1 || rms_rel > 0.025) {
            fprintf(stderr, "FAIL grain=%u: max_bf16_ulp=%d rms_rel=%.5f\n", grain, max_bf16_ulp, rms_rel);
            return 1;
        }
    }

    /* Now also verify the PR 56 sidecar path (moe_sc_proj_mb cnt=1..8 + _idot_v2_mb_sc) at grain=2! */
    if (tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_TS_GATE_UP_IDOT_V2_MB_SC, 2u) != 0 ||
        tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_TS_DOWN_IDOT_V2_MB_SC, 2u) != 0) {
        fprintf(stderr, "FAIL: compile_pipe_spec_u32 failed for _mb_sc\n");
        return 1;
    }
    memset(p_xq, 0, N_TOK * D);
    memset(p_xsc, 0, N_TOK * (D / 32) * 4);
    memset(p_h, 0, N_PAIRS * MI * 4);
    memset(p_hr, 0, N_PAIRS * MI * 4);
    memset(p_hq, 0, N_PAIRS * MI);
    memset(p_hsc, 0, N_PAIRS * (MI / 32) * 4);
    memset(p_y, 0, N_PAIRS * D * 2);
    memset(p_z, 0, N_PAIRS * 128 * 4);

    if (tf_vk_l0_begin(vk) != 0) return 1;
    PcQuant pcq_x = { N_TOK, D, 2u, 0 };
    tf_vk_l0_dispatch(vk, VK_PIPE_TS_QUANT_I8, s_q_x, &pcq_x, sizeof(pcq_x), D / 128, N_TOK, 1);
    PcScProjMb pcp_gu = { N_TILES, D, MI, 0u, 0u };
    tf_vk_l0_dispatch(vk, VK_PIPE_TS_SC_PROJ_MB, s_scp_gu, &pcp_gu, sizeof(pcp_gu), GU_RANK >> 5u, N_TILES, 1);
    PcMbV2 pc_gusc = { N_TILES, MI, D };
    tf_vk_l0_dispatch(vk, VK_PIPE_TS_GATE_UP_IDOT_V2_MB_SC, s_gu_sc, &pc_gusc, sizeof(pc_gusc), (MI + 63) / 64, N_TILES, 1);
    if (tf_vk_l0_submit_wait(vk) != 0) return 1;

    for (uint32_t pr = 0; pr < N_PAIRS; ++pr) {
        for (uint32_t b = 0; b < MI / 128; ++b) {
            cpu_h128_rot((float *)p_h + pr * MI + b * 128, smid8, (float *)p_hr + pr * MI + b * 128);
        }
    }
    if (tf_vk_l0_begin(vk) != 0) return 1;
    PcQuant pcq_h = { N_PAIRS, MI, 2u, 0 };
    tf_vk_l0_dispatch(vk, VK_PIPE_TS_QUANT_I8, s_q_h, &pcq_h, sizeof(pcq_h), MI / 128, N_PAIRS, 1);
    PcScProjMb pcp_dn = { N_TILES, MI, D, 1u, 0u };
    tf_vk_l0_dispatch(vk, VK_PIPE_TS_SC_PROJ_MB, s_scp_dn, &pcp_dn, sizeof(pcp_dn), DN_RANK >> 1u, N_TILES, 1);
    PcMbV2 pc_dnsc = { N_TILES, D, MI };
    tf_vk_l0_dispatch(vk, VK_PIPE_TS_DOWN_IDOT_V2_MB_SC, s_dn_sc, &pc_dnsc, sizeof(pc_dnsc), (D + 63) / 64, N_TILES, 1);
    if (tf_vk_l0_submit_wait(vk) != 0) return 1;

    double sc_sq_err = 0.0, sc_sq_ref = 0.0;
    for (uint32_t tid = 0; tid < N_TILES; ++tid) {
        uint32_t pair_off = tiles[tid * 4 + 1];
        uint32_t cnt = tiles[tid * 4 + 2];
        uint32_t buf_id = tid & 3u;
        uint32_t base_w = (tid / 4u) * max_exp_words;
        uint32_t sc_off = ((uint32_t *)p_scinfo)[tid * 2 + 0];
        const uint32_t *scw = (const uint32_t *)p_w[buf_id] + base_w + sc_off;
        const uint32_t *dn_sc = scw + sc_gu_words;
        for (uint32_t m = 0; m < cnt; ++m) {
            uint32_t x_tok = pairs[(pair_off + m) * 2 + 0];
            uint32_t out_row = pairs[(pair_off + m) * 2 + 1];
            double z_gu[32];
            for (uint32_t rk = 0; rk < GU_RANK; ++rk) {
                double s = 0.0;
                for (uint32_t k = 0; k < D; ++k) {
                    double sv = ((scw[2u * MI + k] >> rk) & 1u) ? 1.0 : -1.0;
                    s += sv * (double)xf[x_tok * D + k];
                }
                uint32_t aw = scw[2u * MI + D + (rk >> 1u)];
                uint16_t ah = (rk & 1u) ? (uint16_t)(aw >> 16u) : (uint16_t)(aw & 0xffffu);
                z_gu[rk] = s * (double)bf16_to_f32(ah);
            }
            float h_ref[MI], hr_ref[MI];
            for (uint32_t col = 0; col < MI; ++col) {
                double g = 0.0, u = 0.0;
                for (uint32_t j = 0; j < D; ++j) {
                    g += (double)w_gu_ref[tid][col * D + j] * (double)xf[x_tok * D + j];
                    u += (double)w_gu_ref[tid][(MI + col) * D + j] * (double)xf[x_tok * D + j];
                }
                uint32_t wg_bits = scw[col];
                uint32_t wu_bits = scw[MI + col];
                for (uint32_t rk = 0; rk < GU_RANK; ++rk) {
                    g += (((wg_bits >> rk) & 1u) ? 1.0 : -1.0) * z_gu[rk];
                    u += (((wu_bits >> rk) & 1u) ? 1.0 : -1.0) * z_gu[rk];
                }
                h_ref[col] = (float)((g / (1.0 + exp(-g))) * u);
            }
            for (uint32_t b = 0; b < MI / 128; ++b) cpu_h128_rot(h_ref + b * 128, smid8, hr_ref + b * 128);
            double z_dn[16];
            for (uint32_t r = 0; r < DN_RANK; ++r) {
                double s = 0.0;
                for (uint32_t kw = 0; kw < (MI >> 3u); ++kw) {
                    uint32_t w = dn_sc[D * (DN_RANK >> 3u) + r * (MI >> 3u) + kw];
                    for (uint32_t j = 0; j < 8; ++j) {
                        double sv = (double)((int)((w >> (j * 4u)) & 15u) - 8);
                        s += sv * (double)hr_ref[kw * 8u + j];
                    }
                }
                float adv;
                memcpy(&adv, &dn_sc[D * (DN_RANK >> 3u) + DN_RANK * (MI >> 3u) + r], 4);
                z_dn[r] = s * (double)adv;
            }
            for (uint32_t col = 0; col < D; ++col) {
                double y_ref = 0.0;
                for (uint32_t j = 0; j < MI; ++j) y_ref += (double)w_dn_ref[tid][col * MI + j] * (double)hr_ref[j];
                for (uint32_t wi = 0; wi < (DN_RANK >> 3u); ++wi) {
                    uint32_t w = dn_sc[col * (DN_RANK >> 3u) + wi];
                    for (uint32_t j = 0; j < 8; ++j) {
                        double sb = (double)((int)((w >> (j * 4u)) & 15u) - 8);
                        y_ref += sb * z_dn[wi * 8u + j];
                    }
                }
                float y_gpu = bf16_to_f32(((uint16_t *)p_y)[out_row * D + col]);
                double de = (double)y_gpu - y_ref;
                sc_sq_err += de * de;
                sc_sq_ref += y_ref * y_ref;
            }
        }
    }
    double sc_rms = sqrt(sc_sq_err / (sc_sq_ref > 0.0 ? sc_sq_ref : 1.0));
    printf("ts_prefill_idot_mb_test sidecar grain=2 (cnt=1..8): rms_rel_vs_fp64=%.5f\n", sc_rms);
    if (sc_rms > 0.025) {
        fprintf(stderr, "FAIL sidecar: rms_rel=%.5f\n", sc_rms);
        return 1;
    }

    for (uint32_t tid = 0; tid < N_TILES; ++tid) {
        free(w_gu_ref[tid]); free(w_dn_ref[tid]);
        free(trits_gu[tid]); free(trits_dn[tid]);
        free(d_gu[tid]); free(d_dn[tid]);
    }
    tf_vk_l0_close(vk);
    free(w_q8); free(w_rbf); free(w_rf32); free(w_rp); free(w_gu); free(w_dn);
    free(w_scp); free(w_gusc); free(w_dnsc);
    printf("ts_prefill_idot_mb_test: OK (1P+2P, W0..W3, cnt=1..8, grains 0/1/2 + PR56 sidecars)\n");
    return 0;
}
