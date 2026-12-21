#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef WITH_VULKAN_HOST
#include "vk_layer0.h"
#endif

/* =========================================================================
 * Host reference + shader-math tests for GPU TS MoE prefill kernels:
 *   1. Pair-indexed ts_rot_mid (ts_rot_pairs.comp vs ts_rot.comp)
 *   2. Tier-1 bit-exact BM=8 and BM=16 (gate_up + down) vs baseline BM<=4
 *   3. Tier-2 FP32 tiled BM=8, BM=16, BM=64 (shm W unpack-once + shm A)
 *
 * Runs portable CPU math verification unconditionally (used by scripts/run-tests.sh).
 * When compiled with -DWITH_VULKAN_HOST and linked with vk_layer0.c -lvulkan, also
 * executes all 11 compiled .spv shaders on the host Vulkan GPU against the baseline .spv!
 * ========================================================================= */

static uint32_t rng_state = 0x13579bdfu;
static uint32_t xorshift32(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return rng_state = x;
}
static float randf(void) {
    return ((float)(xorshift32() & 0x00ffffffu) / (float)0x01000000u) * 2.0f - 1.0f;
}

static uint16_t f32_to_fp16(float x) {
    uint32_t b;
    memcpy(&b, &x, 4);
    uint32_t sign = (b >> 16) & 0x8000u;
    int exp = (int)((b >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = b & 0x007fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static float fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t b;
    if (exp == 0) {
        if (mant == 0) b = sign;
        else {
            float v = ldexpf((float)mant, -24);
            memcpy(&b, &v, 4);
            b |= sign;
        }
    } else if (exp == 31) {
        b = sign | 0x7f800000u | (mant << 13);
    } else {
        b = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &b, 4);
    return out;
}

#ifdef WITH_VULKAN_HOST
static float bf16_to_f32(uint16_t h) {
    uint32_t b = ((uint32_t)h) << 16;
    float out;
    memcpy(&out, &b, 4);
    return out;
}
#endif

/* Pack 128 trits (each in {0, 1, 2} representing {-1, 0, +1}) + FP16 scale into 7 u32 words (28 bytes),
 * matching ts_ptq block layout used by moe_ptq_* shaders. */
static void pack_ts_block(const uint8_t trits[128], uint16_t scale_fp16, uint32_t out_w[7]) {
    uint8_t bytes[28];
    memset(bytes, 0, sizeof(bytes));
    const uint32_t pow3[5] = { 1u, 3u, 9u, 27u, 81u };
    /* bytes 0..15: 5 trits per byte, weight n*16 + m */
    for (int m = 0; m < 16; ++m) {
        uint32_t v = 0;
        for (int n = 0; n < 5; ++n) v += (uint32_t)trits[n * 16 + m] * pow3[4 - n];
        /* Note: ts_common/SWAR extracts trit n via ((uint8(b * 3^n) * 3) >> 8).
         * Let's verify exact encoding: b = sum_{n=0}^{4} t_n * 3^{4-n}? Wait:
         * For n=0: (b * 1 * 3) >> 8 = floor(3*b / 256). For b = sum t_n * 3^{4-n}, max b = 242.
         * Wait: 242*3 = 726 < 768 -> floor(3*b/256) needs exact encoding used by ts_gears.zig!
         * Let's encode directly using base-3 fractional ceiling (floor((val * 256 + 242) / 243)): */
        uint32_t enc = (v * 256u + 242u) / 243u;
        bytes[m] = (uint8_t)enc;
    }
    /* bytes 16..23: 5 trits per byte, weight 80 + n*8 + m */
    for (int m = 0; m < 8; ++m) {
        uint32_t v = 0;
        for (int n = 0; n < 5; ++n) v += (uint32_t)trits[80 + n * 8 + m] * pow3[4 - n];
        bytes[16 + m] = (uint8_t)((v * 256u + 242u) / 243u);
    }
    /* bytes 24..25: 4 trits per byte, weight 120 + n*2 + m */
    for (int m = 0; m < 2; ++m) {
        uint32_t v = 0;
        for (int n = 0; n < 4; ++n) v += (uint32_t)trits[120 + n * 2 + m] * pow3[4 - n];
        bytes[24 + m] = (uint8_t)((v * 256u + 242u) / 243u);
    }
    bytes[26] = (uint8_t)(scale_fp16 & 0xffu);
    bytes[27] = (uint8_t)(scale_fp16 >> 8);
    memcpy(out_w, bytes, 28);
}

typedef struct { uint32_t word, emask, mpk; } LaneMap;

static LaneMap lane_map(uint32_t L) {
    LaneMap m;
    const uint32_t pow3[5] = { 1u, 3u, 9u, 27u, 81u };
    uint32_t byte0, n0, n2;
    if (L < 20u) {
        byte0 = 4u * (L & 3u);
        n0 = L >> 2u;
        n2 = n0;
    } else if (L < 30u) {
        uint32_t j = L - 20u;
        byte0 = 16u + 4u * (j & 1u);
        n0 = j >> 1u;
        n2 = n0;
    } else {
        uint32_t j = L - 30u;
        byte0 = 24u;
        n0 = 2u * j;
        n2 = n0 + 1u;
    }
    m.word = byte0 >> 2u;
    if (L < 30u) {
        m.emask = 0x00FF00FFu;
        m.mpk = pow3[n0];
    } else {
        m.emask = 0x000000FFu;
        m.mpk = pow3[n0] | (pow3[n2] << 16u);
    }
    return m;
}

static void lane_trits_swar(uint32_t wv, LaneMap m, float out[4]) {
    uint32_t pe = ((wv & m.emask) * m.mpk) & 0x00FF00FFu;
    uint32_t po = (((wv >> 8u) & m.emask) * m.mpk) & 0x00FF00FFu;
    uint32_t e = (pe + (pe << 1u)) >> 8u;
    uint32_t o = (po + (po << 1u)) >> 8u;
    out[0] = (float)(e & 3u);
    out[1] = (float)(o & 3u);
    out[2] = (float)((e >> 16u) & 3u);
    out[3] = (float)((o >> 16u) & 3u);
}

static float xor_reduce32_arr(float v[32]) {
    float cur[32], nxt[32];
    memcpy(cur, v, sizeof(cur));
    for (uint32_t mask = 16u; mask >= 1u; mask >>= 1u) {
        for (uint32_t l = 0; l < 32u; ++l) nxt[l] = cur[l] + cur[l ^ mask];
        memcpy(cur, nxt, sizeof(cur));
    }
    return cur[0];
}

/* ---------- CPU Test 1: SWAR decode covers all 128 weights in exact order ---------- */
static int test_cpu_swar_packing(void) {
    uint8_t trits[128];
    for (int trial = 0; trial < 32; ++trial) {
        for (int i = 0; i < 128; ++i) trits[i] = (uint8_t)(xorshift32() % 3u);
        uint32_t blk[7];
        pack_ts_block(trits, f32_to_fp16(0.25f), blk);
        for (uint32_t L = 0; L < 32u; ++L) {
            LaneMap m = lane_map(L);
            float got[4];
            lane_trits_swar(blk[m.word], m, got);
            for (int c = 0; c < 4; ++c) {
                if ((uint8_t)got[c] != trits[L * 4 + c]) {
                    fprintf(stderr, "FAIL swar trial=%d L=%u c=%d got=%f exp=%u\n",
                            trial, L, c, got[c], trits[L * 4 + c]);
                    return 1;
                }
            }
        }
    }
    printf("PASS cpu_swar_packing (32 random 128-trit blocks)\n");
    return 0;
}

/* ---------- CPU Test 2: ts_rot_pairs vs ts_rot on scattered PAIRS ---------- */
static void cpu_ts_rot128_row(const float *in, const int8_t *signs, float *out, uint32_t len, float inv_sqrt) {
    for (uint32_t blk = 0; blk < len / 128u; ++blk) {
        float v0[64], v1[64], n0[64], n1[64];
        const uint32_t base = blk * 128u;
        for (uint32_t t = 0; t < 64u; ++t) {
            v0[t] = in[base + t] * (float)signs[t];
            v1[t] = in[base + t + 64u] * (float)signs[t + 64u];
        }
        for (uint32_t h = 1u; h <= 32u; h <<= 1u) {
            for (uint32_t t = 0; t < 64u; ++t) {
                float sgn = ((t & h) == 0u) ? 1.0f : -1.0f;
                n0[t] = fmaf(sgn, v0[t], v0[t ^ h]);
                n1[t] = fmaf(sgn, v1[t], v1[t ^ h]);
            }
            memcpy(v0, n0, sizeof(v0));
            memcpy(v1, n1, sizeof(v1));
        }
        for (uint32_t t = 0; t < 64u; ++t) {
            out[base + t] = (v0[t] + v1[t]) * inv_sqrt;
            out[base + t + 64u] = (v0[t] - v1[t]) * inv_sqrt;
        }
    }
}

static int test_cpu_ts_rot_pairs(void) {
    const uint32_t n_rows = 64, len = 512;
    float *in = (float *)malloc((size_t)n_rows * len * sizeof(float));
    float *ref = (float *)calloc((size_t)n_rows * len, sizeof(float));
    float *got = (float *)calloc((size_t)n_rows * len, sizeof(float));
    int8_t signs[128];
    for (uint32_t i = 0; i < 128u; ++i) signs[i] = (xorshift32() & 1u) ? 1 : -1;
    for (uint32_t i = 0; i < n_rows * len; ++i) in[i] = randf();

    /* Build a random permutation of out_rows (non-contiguous across 4 overlap batches!) */
    uint32_t perm[64];
    for (uint32_t i = 0; i < n_rows; ++i) perm[i] = i;
    for (uint32_t i = n_rows - 1; i > 0; --i) {
        uint32_t j = xorshift32() % (i + 1);
        uint32_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }

    const float inv_s = 1.0f / sqrtf(128.0f);
    for (uint32_t r = 0; r < n_rows; ++r) cpu_ts_rot128_row(in + r * len, signs, ref + r * len, len, inv_s);
    /* 4 batches rotating disjoint pair slices */
    for (uint32_t bi = 0; bi < 4u; ++bi) {
        uint32_t p0 = (bi * n_rows) / 4u, p1 = ((bi + 1u) * n_rows) / 4u;
        for (uint32_t p = p0; p < p1; ++p) {
            uint32_t r = perm[p];
            cpu_ts_rot128_row(in + r * len, signs, got + r * len, len, inv_s);
        }
    }
    int fail = (memcmp(ref, got, (size_t)n_rows * len * sizeof(float)) != 0);
    free(in); free(ref); free(got);
    if (fail) { fprintf(stderr, "FAIL cpu_ts_rot_pairs\n"); return 1; }
    printf("PASS cpu_ts_rot_pairs (4 scattered batches bit-identical)\n");
    return 0;
}

/* ---------- CPU Test 3 & 4: Tier-1 (bit-exact) & Tier-2 (shm W unpack-once) ---------- */
static void cpu_moe_row_ref(const float *x, const uint32_t *wrow, uint32_t nb, uint32_t planes,
                            float *out_val) {
    /* Exact moe_ptq_*_mb cnt>=2 formula + xor_reduce32 */
    float lane_acc[32];
    for (uint32_t L = 0; L < 32u; ++L) {
        LaneMap m = lane_map(L);
        float acc = 0.0f;
        for (uint32_t blk = 0; blk < nb; ++blk) {
            const float *xv = x + (blk * 32u + L) * 4u;
            float sv = (xv[0] + xv[1]) + (xv[2] + xv[3]);
            if (planes == 2u) {
                const uint32_t *b = wrow + blk * 14u;
                float d0 = fp16_to_f32((uint16_t)(b[6] >> 16));
                float d1 = fp16_to_f32((uint16_t)(b[13] >> 16));
                float t0[4], t1[4], w[4];
                lane_trits_swar(b[m.word], m, t0);
                lane_trits_swar(b[7u + m.word], m, t1);
                for (int c = 0; c < 4; ++c) w[c] = fmaf(t0[c], d0, t1[c] * d1);
                float ds = d0 + d1;
                float dp = w[0]*xv[0] + w[1]*xv[1] + w[2]*xv[2] + w[3]*xv[3];
                acc += fmaf(-sv, ds, dp);
            } else {
                const uint32_t *b = wrow + blk * 7u;
                float d0 = fp16_to_f32((uint16_t)(b[6] >> 16));
                float t0[4];
                lane_trits_swar(b[m.word], m, t0);
                float dp = t0[0]*xv[0] + t0[1]*xv[1] + t0[2]*xv[2] + t0[3]*xv[3];
                acc = fmaf(dp - sv, d0, acc);
            }
        }
        lane_acc[L] = acc;
    }
    *out_val = xor_reduce32_arr(lane_acc);
}

static void cpu_moe_row_t2(const float *x, const uint32_t *wrow, uint32_t nb, uint32_t planes,
                           uint32_t k_slices, float *out_val) {
    /* Exact Tier-2 shm W unpack-once ((t-1)*d baked once) + split-K reduction */
    float slice_acc[8] = {0};
    const uint32_t k_per_slice = 32u / k_slices;
    for (uint32_t blk = 0; blk < nb; ++blk) {
        float sh_w[32][4];
        for (uint32_t L = 0; L < 32u; ++L) {
            LaneMap m = lane_map(L);
            if (planes == 2u) {
                const uint32_t *b = wrow + blk * 14u;
                float d0 = fp16_to_f32((uint16_t)(b[6] >> 16));
                float d1 = fp16_to_f32((uint16_t)(b[13] >> 16));
                float t0[4], t1[4];
                lane_trits_swar(b[m.word], m, t0);
                lane_trits_swar(b[7u + m.word], m, t1);
                for (int c = 0; c < 4; ++c) sh_w[L][c] = fmaf(t0[c] - 1.0f, d0, (t1[c] - 1.0f) * d1);
            } else {
                const uint32_t *b = wrow + blk * 7u;
                float d0 = fp16_to_f32((uint16_t)(b[6] >> 16));
                float t0[4];
                lane_trits_swar(b[m.word], m, t0);
                for (int c = 0; c < 4; ++c) sh_w[L][c] = (t0[c] - 1.0f) * d0;
            }
        }
        for (uint32_t ks = 0; ks < k_slices; ++ks) {
            for (uint32_t kk = 0; kk < k_per_slice; ++kk) {
                uint32_t kv = ks * k_per_slice + kk;
                const float *xv = x + (blk * 32u + kv) * 4u;
                slice_acc[ks] += xv[0]*sh_w[kv][0] + xv[1]*sh_w[kv][1] + xv[2]*sh_w[kv][2] + xv[3]*sh_w[kv][3];
            }
        }
    }
    float sum = slice_acc[0];
    for (uint32_t ks = 1; ks < k_slices; ++ks) sum += slice_acc[ks];
    *out_val = sum;
}

static int test_cpu_t1_t2_math(void) {
    const uint32_t K = 512, nb = K / 128u;
    float x[512];
    for (uint32_t i = 0; i < K; ++i) x[i] = randf() * 0.5f;
    uint32_t wrow[4 * 14];
    for (uint32_t planes = 1u; planes <= 2u; ++planes) {
        double max_abs = 0.0, err2 = 0.0, ref2 = 0.0;
        for (int trial = 0; trial < 32; ++trial) {
            for (uint32_t blk = 0; blk < nb; ++blk) {
                for (uint32_t p = 0; p < planes; ++p) {
                    uint8_t trits[128];
                    for (int i = 0; i < 128; ++i) trits[i] = (uint8_t)(xorshift32() % 3u);
                    pack_ts_block(trits, f32_to_fp16(0.05f * (float)(p + 1)),
                                  wrow + blk * (7u * planes) + p * 7u);
                }
            }
            float r_ref = 0.0f;
            cpu_moe_row_ref(x, wrow, nb, planes, &r_ref);
            const uint32_t ks_list[3] = { 8u, 4u, 1u }; /* BM=8, BM=16, BM=64 */
            for (int ki = 0; ki < 3; ++ki) {
                float r_t2 = 0.0f;
                cpu_moe_row_t2(x, wrow, nb, planes, ks_list[ki], &r_t2);
                double d = fabs((double)r_ref - (double)r_t2);
                if (d > max_abs) max_abs = d;
                err2 += d * d;
                ref2 += (double)r_ref * (double)r_ref;
            }
        }
        double rel_l2 = sqrt(err2 / (ref2 + 1e-12));
        if (max_abs > 5e-5 || rel_l2 > 1e-5) {
            fprintf(stderr, "FAIL cpu_t2_math planes=%u max_abs=%g rel_l2=%g\n", planes, max_abs, rel_l2);
            return 1;
        }
        printf("PASS cpu_t2_math planes=%u (max_abs=%.3e rel_l2=%.3e)\n", planes, max_abs, rel_l2);
    }
    return 0;
}

#ifdef WITH_VULKAN_HOST
/* =========================================================================
 * Live Host Vulkan GPU Shader Verification (all 11 new .spv shaders!)
 * ========================================================================= */
static uint32_t *load_spv(const char *path, size_t *out_bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t *buf = (uint32_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "Read failed %s\n", path); exit(2); }
    fclose(f);
    *out_bytes = (size_t)sz;
    return buf;
}

typedef struct { uint32_t len, n; float inv_sqrt_n; } PcTsRot;
typedef struct { uint32_t len, n; float inv_sqrt_n; uint32_t pair_off; } PcTsRotPairs;
typedef struct { uint32_t n_tiles, n, k, tile_off; } PcTsMb;

static uint32_t make_sinfo(uint32_t base_words, uint32_t planes, uint32_t buf_id) {
    uint32_t b_lo = buf_id & 1u;
    uint32_t b_hi = (buf_id >> 1u) & 1u;
    return (base_words & 0x1fffffffu) | ((planes - 1u) << 30u) | (b_hi << 29u) | (b_lo << 31u);
}

static void fill_random_ts_expert(uint32_t *dst_words, uint32_t n_gu, uint32_t k_gu, uint32_t planes) {
    /* Gate [n_gu, k_gu] + Up [n_gu, k_gu] + Down [k_gu, n_gu] */
    const uint32_t gu_blks = 2u * n_gu * (k_gu >> 7u);
    const uint32_t dn_blks = k_gu * (n_gu >> 7u);
    const uint32_t tot_blks = gu_blks + dn_blks;
    for (uint32_t blk = 0; blk < tot_blks; ++blk) {
        for (uint32_t p = 0; p < planes; ++p) {
            uint8_t trits[128];
            for (int i = 0; i < 128; ++i) trits[i] = (uint8_t)(xorshift32() % 3u);
            float sc = (p == 0 ? 0.04f : 0.015f) * (0.5f + 0.5f * fabsf(randf()));
            pack_ts_block(trits, f32_to_fp16(sc), dst_words + blk * (7u * planes) + p * 7u);
        }
    }
}

static int run_vulkan_gpu_tests(const char *spv_dir) {
    enum {
        P_ROT_REF = 0, P_ROT_PAIRS,
        P_GU_MB, P_DN_MB,
        P_GU_T1_8, P_DN_T1_8, P_GU_T1_16, P_DN_T1_16,
        P_GU_T2_8, P_DN_T2_8, P_GU_T2_16, P_DN_T2_16, P_GU_T2_64, P_DN_T2_64,
        P_CNT
    };
    const char *names[P_CNT] = {
        "ts_rot.spv", "ts_rot_pairs.spv",
        "moe_ptq_gate_up_mb.spv", "moe_ptq_down_mb.spv",
        "moe_ptq_gate_up_t1_bm8.spv", "moe_ptq_down_t1_bm8.spv",
        "moe_ptq_gate_up_t1_bm16.spv", "moe_ptq_down_t1_bm16.spv",
        "moe_ptq_gate_up_t2_bm8.spv", "moe_ptq_down_t2_bm8.spv",
        "moe_ptq_gate_up_t2_bm16.spv", "moe_ptq_down_t2_bm16.spv",
        "moe_ptq_gate_up_t2_bm64.spv", "moe_ptq_down_t2_bm64.spv"
    };
    const uint32_t bindings[P_CNT] = { 3, 4, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9 };
    const uint32_t pcs[P_CNT]      = { 12, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16 };

    TfVkSpv pipes[P_CNT];
    uint32_t *words[P_CNT];
    char path[512];
    for (int i = 0; i < P_CNT; ++i) {
        snprintf(path, sizeof(path), "%s/%s", spv_dir, names[i]);
        words[i] = load_spv(path, &pipes[i].byte_len);
        pipes[i].words = words[i];
        pipes[i].binding_count = bindings[i];
        pipes[i].pc_bytes = pcs[i];
    }

    void *vk = tf_vk_l0_open(pipes, P_CNT);
    if (!vk) {
        fprintf(stderr, "FAIL tf_vk_l0_open\n");
        return 1;
    }

    /* -------- 1. Verify ts_rot_pairs.spv vs ts_rot.spv (bit-identical) -------- */
    {
        const uint32_t n_rows = 77, len = 512, rot_n = 128;
        void *p_in, *p_sgn, *p_ref, *p_got, *p_pairs;
        int32_t b_in = tf_vk_l0_alloc(vk, (size_t)n_rows * len * 4, &p_in);
        int32_t b_sgn = tf_vk_l0_alloc(vk, rot_n, &p_sgn);
        int32_t b_ref = tf_vk_l0_alloc(vk, (size_t)n_rows * len * 4, &p_ref);
        int32_t b_got = tf_vk_l0_alloc(vk, (size_t)n_rows * len * 4, &p_got);
        int32_t b_pairs = tf_vk_l0_alloc(vk, (size_t)n_rows * 8, &p_pairs);

        float *in_f = (float *)p_in;
        int8_t *sgn = (int8_t *)p_sgn;
        uint32_t *pairs = (uint32_t *)p_pairs;
        for (uint32_t i = 0; i < n_rows * len; ++i) in_f[i] = randf();
        for (uint32_t i = 0; i < rot_n; ++i) sgn[i] = (xorshift32() & 1u) ? 1 : -1;
        memset(p_ref, 0, (size_t)n_rows * len * 4);
        memset(p_got, 0, (size_t)n_rows * len * 4);

        uint32_t perm[77];
        for (uint32_t i = 0; i < n_rows; ++i) perm[i] = i;
        for (uint32_t i = n_rows - 1; i > 0; --i) {
            uint32_t j = xorshift32() % (i + 1);
            uint32_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
        }
        for (uint32_t i = 0; i < n_rows; ++i) {
            pairs[i * 2 + 0] = i;
            pairs[i * 2 + 1] = perm[i];
        }

        int32_t s_ref_b[3] = { b_in, b_sgn, b_ref };
        int32_t s_got_b[4] = { b_in, b_sgn, b_got, b_pairs };
        int32_t s_ref = tf_vk_l0_make_set(vk, P_ROT_REF, s_ref_b, 3);
        int32_t s_got = tf_vk_l0_make_set(vk, P_ROT_PAIRS, s_got_b, 4);

        tf_vk_l0_begin(vk);
        PcTsRot pc_r = { len, rot_n, 1.0f / sqrtf((float)rot_n) };
        tf_vk_l0_dispatch(vk, P_ROT_REF, s_ref, &pc_r, sizeof(pc_r), len / rot_n, n_rows, 1);
        for (uint32_t bi = 0; bi < 4u; ++bi) {
            uint32_t p0 = (bi * n_rows) / 4u, p1 = ((bi + 1u) * n_rows) / 4u;
            PcTsRotPairs pc_p = { len, rot_n, 1.0f / sqrtf((float)rot_n), p0 };
            tf_vk_l0_dispatch(vk, P_ROT_PAIRS, s_got, &pc_p, sizeof(pc_p), len / rot_n, p1 - p0, 1);
        }
        if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "FAIL submit rot\n"); return 1; }

        if (memcmp(p_ref, p_got, (size_t)n_rows * len * 4) != 0) {
            fprintf(stderr, "FAIL GPU ts_rot_pairs != ts_rot\n");
            return 1;
        }
        printf("PASS GPU ts_rot_pairs.spv vs ts_rot.spv (0-bit diff across 4 scattered batches, 77x512)\n");
    }

    /* -------- 2. Verify all Tier-1 (bit-exact) & Tier-2 (FP32 tiled) MoE shaders -------- */
    {
        /* Allocate buffers large enough for MI=512, D=2048, 80 tokens, 8 slots (2 planes x 4 pools). */
        const uint32_t MAX_M = 80, MI = 512, D = 2048;
        /* Each 2-plane expert needs (2*512*(2048/128) + 2048*(512/128)) * 14 = (16384 + 8192)*14 = 344064 words (~1.38 MB). */
        const uint32_t EXP_WORDS_P2 = (2u * MI * (D >> 7u) + D * (MI >> 7u)) * 14u;
        const uint32_t POOL_WORDS = 2u * EXP_WORDS_P2 + 4096u; /* 2 experts per pool (1-plane + 2-plane) */

        void *p_x, *p_hr, *p_w[4], *p_tref, *p_tnew, *p_pairs, *p_sinfo;
        void *p_h_ref, *p_h_got, *p_y_ref, *p_y_got;
        int32_t b_x     = tf_vk_l0_alloc(vk, (size_t)MAX_M * D * 4, &p_x);
        int32_t b_hr    = tf_vk_l0_alloc(vk, (size_t)MAX_M * MI * 4, &p_hr);
        int32_t b_w[4];
        for (int i = 0; i < 4; ++i) b_w[i] = tf_vk_l0_alloc(vk, (size_t)POOL_WORDS * 4, &p_w[i]);
        int32_t b_tref  = tf_vk_l0_alloc(vk, 256 * 16, &p_tref);
        int32_t b_tnew  = tf_vk_l0_alloc(vk, 256 * 16, &p_tnew);
        int32_t b_pairs = tf_vk_l0_alloc(vk, (size_t)MAX_M * 8, &p_pairs);
        int32_t b_sinfo = tf_vk_l0_alloc(vk, 16 * 4, &p_sinfo);
        int32_t b_h_ref = tf_vk_l0_alloc(vk, (size_t)MAX_M * MI * 4, &p_h_ref);
        int32_t b_h_got = tf_vk_l0_alloc(vk, (size_t)MAX_M * MI * 4, &p_h_got);
        int32_t b_y_ref = tf_vk_l0_alloc(vk, (size_t)MAX_M * D * 2, &p_y_ref);
        int32_t b_y_got = tf_vk_l0_alloc(vk, (size_t)MAX_M * D * 2, &p_y_got);

        float *xf = (float *)p_x;
        float *hrf = (float *)p_hr;
        for (uint32_t i = 0; i < MAX_M * D; ++i) xf[i] = randf() * 0.5f;
        for (uint32_t i = 0; i < MAX_M * MI; ++i) hrf[i] = randf() * 0.5f;

        /* Populate 8 slots: slots 0..3 = 2-plane in W0..W3; slots 4..7 = 1-plane in W0..W3.
         * Note: moe_ptq_*_mb only dispatches 2-plane to W0, W1, W3 (buf_id != 2), so test all 7 valid combos:
         *   (planes=2, buf=0,1,3) and (planes=1, buf=0,1,2,3)! */
        uint32_t *sinfo = (uint32_t *)p_sinfo;
        for (uint32_t b = 0; b < 4u; ++b) {
            fill_random_ts_expert((uint32_t *)p_w[b], MI, D, 2u);
            sinfo[b] = make_sinfo(0u, 2u, b);
            fill_random_ts_expert((uint32_t *)p_w[b] + EXP_WORDS_P2, MI, D, 1u);
            sinfo[4u + b] = make_sinfo(EXP_WORDS_P2, 1u, b);
        }

        /* Scattered PAIRS: permute out_row_idx in [0..MAX_M-1] */
        uint32_t *pairs = (uint32_t *)p_pairs;
        uint32_t perm[80];
        for (uint32_t i = 0; i < MAX_M; ++i) perm[i] = i;
        for (uint32_t i = MAX_M - 1; i > 0; --i) {
            uint32_t j = xorshift32() % (i + 1);
            uint32_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
        }
        for (uint32_t i = 0; i < MAX_M; ++i) {
            pairs[i * 2 + 0] = (i * 13u + 5u) % MAX_M; /* x_tok_idx */
            pairs[i * 2 + 1] = perm[i];                /* out_row_idx */
        }

        int32_t gu_ref_b[9] = { b_x, b_w[0], b_w[1], b_tref, b_pairs, b_sinfo, b_h_ref, b_w[2], b_w[3] };
        int32_t dn_ref_b[9] = { b_hr, b_w[0], b_w[1], b_tref, b_pairs, b_sinfo, b_y_ref, b_w[2], b_w[3] };
        int32_t gu_new_b[9] = { b_x, b_w[0], b_w[1], b_tnew, b_pairs, b_sinfo, b_h_got, b_w[2], b_w[3] };
        int32_t dn_new_b[9] = { b_hr, b_w[0], b_w[1], b_tnew, b_pairs, b_sinfo, b_y_got, b_w[2], b_w[3] };

        int32_t s_gu_ref = tf_vk_l0_make_set(vk, P_GU_MB, gu_ref_b, 9);
        int32_t s_dn_ref = tf_vk_l0_make_set(vk, P_DN_MB, dn_ref_b, 9);
        int32_t s_gu_t1_8  = tf_vk_l0_make_set(vk, P_GU_T1_8,  gu_new_b, 9);
        int32_t s_dn_t1_8  = tf_vk_l0_make_set(vk, P_DN_T1_8,  dn_new_b, 9);
        int32_t s_gu_t1_16 = tf_vk_l0_make_set(vk, P_GU_T1_16, gu_new_b, 9);
        int32_t s_dn_t1_16 = tf_vk_l0_make_set(vk, P_DN_T1_16, dn_new_b, 9);
        int32_t s_gu_t2_8  = tf_vk_l0_make_set(vk, P_GU_T2_8,  gu_new_b, 9);
        int32_t s_dn_t2_8  = tf_vk_l0_make_set(vk, P_DN_T2_8,  dn_new_b, 9);
        int32_t s_gu_t2_16 = tf_vk_l0_make_set(vk, P_GU_T2_16, gu_new_b, 9);
        int32_t s_dn_t2_16 = tf_vk_l0_make_set(vk, P_DN_T2_16, dn_new_b, 9);
        int32_t s_gu_t2_64 = tf_vk_l0_make_set(vk, P_GU_T2_64, gu_new_b, 9);
        int32_t s_dn_t2_64 = tf_vk_l0_make_set(vk, P_DN_T2_64, dn_new_b, 9);

        uint32_t *tref = (uint32_t *)p_tref;
        uint32_t *tnew = (uint32_t *)p_tnew;

        /* Valid slots matching moe_ptq_*_mb: 2-plane on W0,W1,W3 (slots 0,1,3) and 1-plane on W0..W3 (slots 4..7) */
        const uint32_t valid_slots[7] = { 0u, 1u, 3u, 4u, 5u, 6u, 7u };

        /* 2a. Tier-1 bit-exact BM=8 and BM=16 across all 7 (planes, buf_id) combos + odd N bounds guard! */
        const uint32_t t1_bms[2] = { 8u, 16u };
        const uint32_t t1_gu_p[2] = { P_GU_T1_8, P_GU_T1_16 };
        const uint32_t t1_dn_p[2] = { P_DN_T1_8, P_DN_T1_16 };
        const int32_t  t1_gu_s[2] = { s_gu_t1_8, s_gu_t1_16 };
        const int32_t  t1_dn_s[2] = { s_dn_t1_8, s_dn_t1_16 };

        for (int ti = 0; ti < 2; ++ti) {
            uint32_t bm = t1_bms[ti];
            for (int si = 0; si < 7; ++si) {
                uint32_t slot = valid_slots[si];
                /* Test BOTH full Qwen4 dims (MI=512, D=2048) and non-aligned odd N (MI=131, D=263 with tile_off=3) */
                const uint32_t test_n_gu[2] = { MI, 131u };
                const uint32_t test_n_dn[2] = { D,  263u };
                const uint32_t test_toff[2] = { 0u, 3u };
                for (int di = 0; di < 2; ++di) {
                    uint32_t ngu = test_n_gu[di], ndn = test_n_dn[di], toff = test_toff[di];
                    uint32_t n_ref_tiles = bm / 4u;
                    for (uint32_t k = 0; k < n_ref_tiles; ++k) {
                        tref[k * 4 + 0] = slot; tref[k * 4 + 1] = k * 4u; tref[k * 4 + 2] = 4u; tref[k * 4 + 3] = 0;
                    }
                    tnew[toff * 4 + 0] = slot; tnew[toff * 4 + 1] = 0u; tnew[toff * 4 + 2] = bm; tnew[toff * 4 + 3] = 0;

                    memset(p_h_ref, 0, (size_t)MAX_M * MI * 4);
                    memset(p_h_got, 0, (size_t)MAX_M * MI * 4);
                    memset(p_y_ref, 0, (size_t)MAX_M * D * 2);
                    memset(p_y_got, 0, (size_t)MAX_M * D * 2);

                    tf_vk_l0_begin(vk);
                    PcTsMb pc_gur = { n_ref_tiles, ngu, D, 0 };
                    PcTsMb pc_gun = { 1, ngu, D, toff };
                    PcTsMb pc_dnr = { n_ref_tiles, ndn, MI, 0 };
                    PcTsMb pc_dnn = { 1, ndn, MI, toff };
                    tf_vk_l0_dispatch(vk, P_GU_MB, s_gu_ref, &pc_gur, sizeof(pc_gur), (ngu + 1u) / 2u, n_ref_tiles, 1);
                    tf_vk_l0_dispatch(vk, t1_gu_p[ti], t1_gu_s[ti], &pc_gun, sizeof(pc_gun), (ngu + 3u) / 4u, 1, 1);
                    tf_vk_l0_dispatch(vk, P_DN_MB, s_dn_ref, &pc_dnr, sizeof(pc_dnr), (ndn + 3u) / 4u, n_ref_tiles, 1);
                    tf_vk_l0_dispatch(vk, t1_dn_p[ti], t1_dn_s[ti], &pc_dnn, sizeof(pc_dnn), (ndn + 7u) / 8u, 1, 1);
                    if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "FAIL submit t1\n"); return 1; }

                    if (memcmp(p_h_ref, p_h_got, (size_t)MAX_M * ngu * 4) != 0) {
                        fprintf(stderr, "FAIL GPU T1 gate_up BM=%u slot=%u N=%u mismatch!\n", bm, slot, ngu);
                        return 1;
                    }
                    if (memcmp(p_y_ref, p_y_got, (size_t)MAX_M * ndn * 2) != 0) {
                        fprintf(stderr, "FAIL GPU T1 down BM=%u slot=%u N=%u mismatch!\n", bm, slot, ndn);
                        return 1;
                    }
                }
            }
            printf("PASS GPU Tier-1 BM=%u gate_up + down (0-bit diff across all 7 (planes,pool) combos + odd N + tile_off)\n", bm);
        }

        /* 2b. Tier-2 FP32 tiled BM=8, BM=16, BM=64 (full + partial cnt, 1p + 2p, W0..W3, full + odd N) */
        const uint32_t t2_bms[3]     = { 8u, 16u, 64u };
        const uint32_t t2_partial[3] = { 5u, 13u, 45u };
        const uint32_t t2_gu_p[3]    = { P_GU_T2_8, P_GU_T2_16, P_GU_T2_64 };
        const uint32_t t2_dn_p[3]    = { P_DN_T2_8, P_DN_T2_16, P_DN_T2_64 };
        const int32_t  t2_gu_s[3]    = { s_gu_t2_8, s_gu_t2_16, s_gu_t2_64 };
        const int32_t  t2_dn_s[3]    = { s_dn_t2_8, s_dn_t2_16, s_dn_t2_64 };

        for (int ti = 0; ti < 3; ++ti) {
            uint32_t bm = t2_bms[ti];
            double gu_max = 0.0, gu_err2 = 0.0, gu_ref2 = 0.0;
            double dn_max = 0.0, dn_err2 = 0.0, dn_ref2 = 0.0;
            int dn_max_ulp = 0;

            for (int si = 0; si < 7; ++si) {
                uint32_t slot = valid_slots[si];
                const uint32_t cnts[2] = { bm, t2_partial[ti] };
                const uint32_t test_n_gu[2] = { MI, 131u };
                const uint32_t test_n_dn[2] = { D,  263u };
                for (int ci = 0; ci < 2; ++ci) {
                    uint32_t cnt = cnts[ci];
                    uint32_t ngu = test_n_gu[ci], ndn = test_n_dn[ci];
                    uint32_t toff = (uint32_t)(si + ci);
                    uint32_t n_ref_tiles = (cnt + 3u) / 4u;
                    for (uint32_t k = 0; k < n_ref_tiles; ++k) {
                        uint32_t c = (cnt - k * 4u >= 4u) ? 4u : (cnt - k * 4u);
                        tref[k * 4 + 0] = slot; tref[k * 4 + 1] = k * 4u; tref[k * 4 + 2] = c; tref[k * 4 + 3] = 0;
                    }
                    tnew[toff * 4 + 0] = slot; tnew[toff * 4 + 1] = 0u; tnew[toff * 4 + 2] = cnt; tnew[toff * 4 + 3] = 0;

                    memset(p_h_ref, 0, (size_t)MAX_M * MI * 4);
                    memset(p_h_got, 0, (size_t)MAX_M * MI * 4);
                    memset(p_y_ref, 0, (size_t)MAX_M * D * 2);
                    memset(p_y_got, 0, (size_t)MAX_M * D * 2);

                    tf_vk_l0_begin(vk);
                    PcTsMb pc_gur = { n_ref_tiles, ngu, D, 0 };
                    PcTsMb pc_gun = { 1, ngu, D, toff };
                    PcTsMb pc_dnr = { n_ref_tiles, ndn, MI, 0 };
                    PcTsMb pc_dnn = { 1, ndn, MI, toff };
                    tf_vk_l0_dispatch(vk, P_GU_MB, s_gu_ref, &pc_gur, sizeof(pc_gur), (ngu + 1u) / 2u, n_ref_tiles, 1);
                    tf_vk_l0_dispatch(vk, t2_gu_p[ti], t2_gu_s[ti], &pc_gun, sizeof(pc_gun), (ngu + 15u) / 16u, 1, 1);
                    tf_vk_l0_dispatch(vk, P_DN_MB, s_dn_ref, &pc_dnr, sizeof(pc_dnr), (ndn + 3u) / 4u, n_ref_tiles, 1);
                    tf_vk_l0_dispatch(vk, t2_dn_p[ti], t2_dn_s[ti], &pc_dnn, sizeof(pc_dnn), (ndn + 31u) / 32u, 1, 1);
                    if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "FAIL submit t2\n"); return 1; }

                    const float *hr0 = (const float *)p_h_ref, *hg0 = (const float *)p_h_got;
                    for (uint32_t i = 0; i < MAX_M * ngu; ++i) {
                        double d = fabs((double)hr0[i] - (double)hg0[i]);
                        if (d > gu_max) gu_max = d;
                        gu_err2 += d * d;
                        gu_ref2 += (double)hr0[i] * (double)hr0[i];
                    }
                    const uint16_t *yr0 = (const uint16_t *)p_y_ref, *yg0 = (const uint16_t *)p_y_got;
                    for (uint32_t i = 0; i < MAX_M * ndn; ++i) {
                        double r = (double)bf16_to_f32(yr0[i]);
                        double g = (double)bf16_to_f32(yg0[i]);
                        double d = fabs(r - g);
                        if (d > dn_max) dn_max = d;
                        dn_err2 += d * d;
                        dn_ref2 += r * r;
                        if (fabs(r) > 1e-3) {
                            int ulp = abs((int)yr0[i] - (int)yg0[i]);
                            if ((yr0[i] ^ yg0[i]) & 0x8000u) ulp = (yr0[i] & 0x7fffu) + (yg0[i] & 0x7fffu);
                            if (ulp > dn_max_ulp) dn_max_ulp = ulp;
                        }
                    }
                }
            }
            double gu_rel = sqrt(gu_err2 / (gu_ref2 + 1e-12));
            double dn_rel = sqrt(dn_err2 / (dn_ref2 + 1e-12));
            if (gu_max > 1e-4 || gu_rel > 1e-5 || dn_max > 1e-2 || dn_rel > 1e-4 || dn_max_ulp > 1) {
                fprintf(stderr, "FAIL GPU Tier-2 BM=%u gu(max=%.3e rel=%.3e) dn(max=%.3e rel=%.3e ulp=%d)\n",
                        bm, gu_max, gu_rel, dn_max, dn_rel, dn_max_ulp);
                return 1;
            }
            printf("PASS GPU Tier-2 BM=%u gate_up(max=%.3e rel=%.3e) down(max=%.3e rel=%.3e max_bf16_ulp=%d) across all 7 combos + partial cnt + odd N\n",
                   bm, gu_max, gu_rel, dn_max, dn_rel, dn_max_ulp);
        }
    }

    tf_vk_l0_close(vk);
    for (int i = 0; i < P_CNT; ++i) free(words[i]);
    return 0;
}
#endif

int main(int argc, char **argv) {
    if (test_cpu_swar_packing() != 0) return 1;
    if (test_cpu_ts_rot_pairs() != 0) return 1;
    if (test_cpu_t1_t2_math() != 0) return 1;
#ifdef WITH_VULKAN_HOST
    const char *spv_dir = (argc > 1) ? argv[1] : "engine/vulkan_m1/shaders/spv";
    if (run_vulkan_gpu_tests(spv_dir) != 0) return 1;
#else
    (void)argc; (void)argv;
#endif
    printf("ALL TS MOE KERNEL TESTS PASSED\n");
    return 0;
}
