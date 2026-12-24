/* Host Vulkan bit-exactness test for ALL changed MB (batched prefill) P953 kernels at
 * n_tok = 512 (full chunk) and n_tok = 310 (2k tail chunk), with and without LoRA (F32 & BF16).
 *
 * Compares the fast/coalesced MB pipelines (P953_FAST=1, COAL_X=1, ts_rot_bf16_coal, SPEC_FLAGS=2/3)
 * bit-for-bit (0-bit diff via memcmp) against baseline pipelines (P953_FAST=0, COAL_X=0, ts_rot_bf16,
 * SPEC_FLAGS=0/1). When REF_SPV_DIR is set, baseline pipelines are loaded directly from that directory
 * (e.g. compiled 0f1d283b shaders) for direct cross-commit bit-for-bit verification.
 *
 * Also queries subgroup-64 capability (tf_vk_l0_has_sg64) and verifies every 64-lane subgroup path
 * (FWHT256/512/2048 + coalesced transposes + non-multiple-of-4/8 N uniform reductions) bit-for-bit.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vk_layer0.h"

static uint32_t rng_state = 0x51231095u;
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
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static uint16_t f32_to_f16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}
static size_t p953_row_bytes(uint32_t K) {
    return ((size_t)(K / 2u) + (size_t)(K / 8u) + (size_t)(K / 128u) + 15u) & ~15u;
}
static uint32_t encode_5b_code(int v) {
    int enc = (v == 17) ? 15 : (v == -17 ? -15 : v);
    return ((uint32_t)enc) & 31u;
}
static void pack_p953_5b_row(const int8_t *vals, const uint16_t *scales_f16, uint32_t K, uint8_t *row_out) {
    size_t rb = p953_row_bytes(K);
    memset(row_out, 0, rb);
    uint32_t *wa = (uint32_t *)row_out;
    uint32_t *wb = (uint32_t *)(row_out + K / 2u);
    uint32_t chunks = K / 32u;
    for (uint32_t ci = 0; ci < chunks; ++ci) {
        uint32_t base = ci * 32u;
        uint32_t hi10 = encode_5b_code(vals[base + 30u]) | (encode_5b_code(vals[base + 31u]) << 5u);
        uint32_t words[5];
        for (uint32_t j = 0; j < 5u; ++j) {
            uint32_t w = 0u;
            for (uint32_t p = 0; p < 6u; ++p) {
                w |= encode_5b_code(vals[base + j * 6u + p]) << (p * 5u);
            }
            w |= ((hi10 >> (j * 2u)) & 3u) << 30u;
            words[j] = w;
        }
        wa[ci * 4u + 0u] = words[0];
        wa[ci * 4u + 1u] = words[1];
        wa[ci * 4u + 2u] = words[2];
        wa[ci * 4u + 3u] = words[3];
        wb[ci] = words[4];
    }
    uint8_t *sc = row_out + K / 2u + K / 8u;
    uint32_t ng = K / 256u;
    for (uint32_t g = 0; g < ng; ++g) {
        sc[2u * g + 0u] = (uint8_t)(scales_f16[g] & 0xFFu);
        sc[2u * g + 1u] = (uint8_t)(scales_f16[g] >> 8u);
    }
}
static void gen_p953_matrix(uint32_t N, uint32_t K, uint8_t *dst) {
    size_t rb = p953_row_bytes(K);
    uint32_t ng = K / 256u;
    int8_t *vals = (int8_t *)malloc(K);
    uint16_t *scales = (uint16_t *)malloc(ng * 2u);
    if (!vals || !scales) { fprintf(stderr, "oom\n"); exit(1); }
    for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t g = 0; g < ng; ++g) {
            scales[g] = f32_to_f16(randf(0.005f, 0.04f));
            for (uint32_t i = 0; i < 256u; ++i) {
                int t0 = (int)(xorshift32() % 3u) - 1;
                int t1 = (int)(xorshift32() % 3u) - 1;
                int t2 = (int)(xorshift32() % 3u) - 1;
                vals[g * 256u + i] = (int8_t)(9 * t0 + 5 * t1 + 3 * t2);
            }
        }
        pack_p953_5b_row(vals, scales, K, dst + (size_t)r * rb);
    }
    free(vals);
    free(scales);
}

static uint32_t *load_spv(const char *dir, const char *name, size_t *out_len) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Failed to open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t *buf = (uint32_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fclose(f);
        free(buf);
        return NULL;
    }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static int32_t alloc_checked(void *vk, size_t bytes, void **out_ptr) {
    int32_t id = tf_vk_l0_alloc(vk, bytes, out_ptr);
    if (id < 0 || !*out_ptr) {
        fprintf(stderr, "tf_vk_l0_alloc(%zu) failed\n", bytes);
        exit(1);
    }
    return id;
}

static int32_t make_set_checked(void *vk, uint32_t pipe_id, const int32_t *bufs, uint32_t cnt) {
    int32_t id = tf_vk_l0_make_set(vk, pipe_id, bufs, cnt);
    if (id < 0) {
        fprintf(stderr, "tf_vk_l0_make_set(pipe=%u) failed\n", pipe_id);
        exit(1);
    }
    return id;
}

static void run_begin(void *vk) {
    if (tf_vk_l0_begin(vk) != 0) { fprintf(stderr, "tf_vk_l0_begin failed\n"); exit(1); }
}

static void run_submit(void *vk) {
    if (tf_vk_l0_submit_wait(vk) != 0) { fprintf(stderr, "tf_vk_l0_submit_wait failed\n"); exit(1); }
}

static void swizzle_x4(const float *lin, float *coal, uint32_t n_tok, uint32_t K, uint32_t B) {
    uint32_t C = B / 32u;
    uint32_t nblk = K / B;
    for (uint32_t t = 0; t < n_tok; ++t) {
        for (uint32_t blk = 0; blk < nblk; ++blk) {
            uint32_t b4 = (t * K + blk * B) / 4u;
            for (uint32_t ch = 0; ch < C; ++ch) {
                for (uint32_t kk = 0; kk < 8u; ++kk) {
                    memcpy(coal + (b4 + kk * C + ch) * 4u,
                           lin  + (b4 + ch * 8u + kk) * 4u, 16u);
                }
            }
        }
    }
}

static size_t count_swizzled_diffs(const float *lin, const float *coal, uint32_t n_tok, uint32_t K, uint32_t B) {
    uint32_t C = B / 32u;
    uint32_t nblk = K / B;
    size_t bad = 0;
    for (uint32_t t = 0; t < n_tok; ++t) {
        for (uint32_t blk = 0; blk < nblk; ++blk) {
            uint32_t b4 = (t * K + blk * B) / 4u;
            for (uint32_t ch = 0; ch < C; ++ch) {
                for (uint32_t kk = 0; kk < 8u; ++kk) {
                    if (memcmp(lin  + (b4 + ch * 8u + kk) * 4u,
                               coal + (b4 + kk * C + ch) * 4u, 16u) != 0) {
                        bad++;
                    }
                }
            }
        }
    }
    return bad;
}

static size_t count_u16_diffs(const uint16_t *a, const uint16_t *b, size_t n) {
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) bad++;
    }
    return bad;
}

static void fill_bf16_with_edges(uint16_t *dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t r = xorshift32() & 1023u;
        if (r == 0u) dst[i] = 0x0000u;       /* +0.0 */
        else if (r == 1u) dst[i] = 0x8000u;  /* -0.0 */
        else if (r == 2u) dst[i] = 0x0001u;  /* +min subnormal */
        else if (r == 3u) dst[i] = 0x8001u;  /* -min subnormal */
        else dst[i] = f32_to_bf16(randf(-1.2f, 1.2f));
    }
}

/* Exact 64-lane software model of ts_rot_bf16_coal for B=256/512/2048 (gl_SubgroupSize == 64). */
static void sim_fwht512_64l(float v[64][8]) {
    for (uint32_t t = 0; t < 64u; ++t) {
        float a0 = v[t][0] + v[t][1], a1 = v[t][0] - v[t][1], a2 = v[t][2] + v[t][3], a3 = v[t][2] - v[t][3];
        float a4 = v[t][4] + v[t][5], a5 = v[t][4] - v[t][5], a6 = v[t][6] + v[t][7], a7 = v[t][6] - v[t][7];
        float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
        float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
        v[t][0] = b0 + b4; v[t][1] = b1 + b5; v[t][2] = b2 + b6; v[t][3] = b3 + b7;
        v[t][4] = b0 - b4; v[t][5] = b1 - b5; v[t][6] = b2 - b6; v[t][7] = b3 - b7;
    }
    for (uint32_t s = 1u; s <= 32u; s <<= 1u) {
        float nxt[64][8];
        for (uint32_t t = 0; t < 64u; ++t) {
            uint32_t p = t ^ s;
            int lo = ((t & s) == 0u);
            for (int k = 0; k < 8; ++k) {
                nxt[t][k] = lo ? (v[t][k] + v[p][k]) : (v[p][k] - v[t][k]);
            }
        }
        memcpy(v, nxt, sizeof(nxt));
    }
}

static size_t verify_ts_rot_coal_sg64_sim(const uint16_t *in_bf, const int8_t *signs,
                                          const float *gpu_coal, uint32_t n_vec, uint32_t B) {
    float inv = 1.0f / sqrtf((float)B);
    size_t bad = 0;
    const uint32_t *sg4 = (const uint32_t *)signs;
    uint32_t check_vecs = n_vec < 16u ? n_vec : 16u;
    for (uint32_t row = 0; row < check_vecs; ++row) {
        uint32_t ridx = (row < 8u) ? row : (n_vec - 16u + row);
        uint32_t base4 = (ridx * B) / 4u;
        if (B == 256u) {
            float v[64][4];
            for (uint32_t t = 0; t < 64u; ++t) {
                uint32_t sg = sg4[t];
                uint32_t u0 = ((uint32_t)in_bf[ridx * B + t * 4u + 0u] << 16u) ^ ((sg & 0x80u) << 24u);
                uint32_t u1 = ((uint32_t)in_bf[ridx * B + t * 4u + 1u] << 16u) ^ ((sg & 0x8000u) << 16u);
                uint32_t u2 = ((uint32_t)in_bf[ridx * B + t * 4u + 2u] << 16u) ^ ((sg & 0x800000u) << 8u);
                uint32_t u3 = ((uint32_t)in_bf[ridx * B + t * 4u + 3u] << 16u) ^ (sg & 0x80000000u);
                float f0, f1, f2, f3;
                memcpy(&f0, &u0, 4); memcpy(&f1, &u1, 4); memcpy(&f2, &u2, 4); memcpy(&f3, &u3, 4);
                float a0 = f0 + f1, a1 = f0 - f1, a2 = f2 + f3, a3 = f2 - f3;
                v[t][0] = a0 + a2; v[t][1] = a1 + a3; v[t][2] = a0 - a2; v[t][3] = a1 - a3;
            }
            for (uint32_t s = 1u; s <= 32u; s <<= 1u) {
                float nxt[64][4];
                for (uint32_t t = 0; t < 64u; ++t) {
                    uint32_t p = t ^ s;
                    int lo = ((t & s) == 0u);
                    for (int k = 0; k < 4; ++k) nxt[t][k] = lo ? (v[t][k] + v[p][k]) : (v[p][k] - v[t][k]);
                }
                memcpy(v, nxt, sizeof(nxt));
            }
            for (uint32_t t = 0; t < 64u; ++t)
                for (int k = 0; k < 4; ++k) v[t][k] *= inv;
            /* Matches padded SLM transpose: dst t reads src = ((t & 7) << 3) | (t >> 3). */
            for (uint32_t t = 0; t < 64u; ++t) {
                uint32_t src = ((t & 7u) << 3u) | (t >> 3u);
                if (memcmp(v[src], gpu_coal + (base4 + t) * 4u, 16u) != 0) bad++;
            }
        } else if (B == 512u) {
            float v[64][8];
            for (uint32_t t = 0; t < 64u; ++t) {
                for (uint32_t h = 0; h < 2u; ++h) {
                    uint32_t sg = sg4[t * 2u + h];
                    uint32_t off = ridx * B + (t * 2u + h) * 4u;
                    uint32_t u0 = ((uint32_t)in_bf[off + 0u] << 16u) ^ ((sg & 0x80u) << 24u);
                    uint32_t u1 = ((uint32_t)in_bf[off + 1u] << 16u) ^ ((sg & 0x8000u) << 16u);
                    uint32_t u2 = ((uint32_t)in_bf[off + 2u] << 16u) ^ ((sg & 0x800000u) << 8u);
                    uint32_t u3 = ((uint32_t)in_bf[off + 3u] << 16u) ^ (sg & 0x80000000u);
                    memcpy(&v[t][h * 4u + 0u], &u0, 4);
                    memcpy(&v[t][h * 4u + 1u], &u1, 4);
                    memcpy(&v[t][h * 4u + 2u], &u2, 4);
                    memcpy(&v[t][h * 4u + 3u], &u3, 4);
                }
            }
            sim_fwht512_64l(v);
            for (uint32_t t = 0; t < 64u; ++t)
                for (int k = 0; k < 8; ++k) v[t][k] *= inv;
            /* Matches sg64 512-point transpose: src0/src1 + odd_kk select oa vs ob. */
            for (uint32_t t = 0; t < 64u; ++t) {
                uint32_t src0 = ((t & 15u) << 2u) | (t >> 5u);
                uint32_t src1 = src0 | 2u;
                int odd_kk = (t & 16u) != 0u;
                const float *o0 = odd_kk ? &v[src0][4] : &v[src0][0];
                const float *o1 = odd_kk ? &v[src1][4] : &v[src1][0];
                if (memcmp(o0, gpu_coal + (base4 + t) * 4u, 16u) != 0) bad++;
                if (memcmp(o1, gpu_coal + (base4 + 64u + t) * 4u, 16u) != 0) bad++;
            }
        } else if (B == 2048u) {
            float q[4][64][8];
            for (uint32_t c = 0; c < 4u; ++c) {
                for (uint32_t t = 0; t < 64u; ++t) {
                    for (uint32_t h = 0; h < 2u; ++h) {
                        uint32_t sg = sg4[c * 128u + t * 2u + h];
                        uint32_t off = ridx * B + (c * 128u + t * 2u + h) * 4u;
                        uint32_t u0 = ((uint32_t)in_bf[off + 0u] << 16u) ^ ((sg & 0x80u) << 24u);
                        uint32_t u1 = ((uint32_t)in_bf[off + 1u] << 16u) ^ ((sg & 0x8000u) << 16u);
                        uint32_t u2 = ((uint32_t)in_bf[off + 2u] << 16u) ^ ((sg & 0x800000u) << 8u);
                        uint32_t u3 = ((uint32_t)in_bf[off + 3u] << 16u) ^ (sg & 0x80000000u);
                        memcpy(&q[c][t][h * 4u + 0u], &u0, 4);
                        memcpy(&q[c][t][h * 4u + 1u], &u1, 4);
                        memcpy(&q[c][t][h * 4u + 2u], &u2, 4);
                        memcpy(&q[c][t][h * 4u + 3u], &u3, 4);
                    }
                }
                sim_fwht512_64l(q[c]);
            }
            for (uint32_t t = 0; t < 64u; ++t) {
                uint32_t kk0 = (t >> 4u) << 1u;
                uint32_t chunk = t & 15u;
                for (uint32_t p = 0; p < 2u; ++p) {
                    uint32_t j = (chunk << 5u) + ((kk0 + p) << 2u);
                    uint32_t lane = j >> 3u;
                    uint32_t sub = j & 7u;
                    float o[4][4];
                    for (int k = 0; k < 4; ++k) {
                        float x0 = q[0][lane][sub + k], x1 = q[1][lane][sub + k];
                        float x2 = q[2][lane][sub + k], x3 = q[3][lane][sub + k];
                        float a0 = x0 + x1, a1 = x0 - x1, a2 = x2 + x3, a3 = x2 - x3;
                        o[0][k] = (a0 + a2) * inv;
                        o[1][k] = (a1 + a3) * inv;
                        o[2][k] = (a0 - a2) * inv;
                        o[3][k] = (a1 - a3) * inv;
                    }
                    uint32_t kb = (kk0 + p) << 6u;
                    for (uint32_t q4 = 0; q4 < 4u; ++q4) {
                        if (memcmp(o[q4], gpu_coal + (base4 + kb + q4 * 16u + chunk) * 4u, 16u) != 0) bad++;
                    }
                }
            }
        }
    }
    return bad;
}

typedef struct { uint32_t n, k, out_off, act, streams, y_stride, n_tok, tok_off; } PcMb;
typedef struct { uint32_t hidden, streams, k, n_tok, tok_off; } PcUpMixMb;
typedef struct { uint32_t n, k, n_tok; } PcShGuaMb;
typedef struct { uint32_t n, k, n_tok, ranks, bg_off, bu_off, hg_off, hu_off; } PcShGuaLora;
typedef struct { uint32_t len, n; float inv_sqrt_n; } PcTsRot;
typedef struct { uint32_t hidden, streams, do_wb, round_hf; float eps; uint32_t inj_stride, tok_off; } PcWbNormM2;
typedef struct { uint32_t k, n_tok, n_tok_pad, _pad; } PcP953QuantI8;

typedef struct {
    TfVkSpv ref[VK_PIPE_COUNT];
    TfVkSpv cur[VK_PIPE_COUNT];
    uint32_t *allocs[16];
    int n_allocs;
} SpvSet;

static void spvset_load(SpvSet *ss, const char *ref_dir, const char *cur_dir) {
    memset(ss, 0, sizeof(*ss));
    const struct { uint32_t id; const char *name; uint32_t binds; uint32_t pc; } defs[7] = {
        { VK_PIPE_TS_ROT_BF16,         "ts_rot_bf16.spv",                 3, sizeof(PcTsRot) },
        { VK_PIPE_HC_WB_NORM_ROT,      "hc_wb_norm_rot.spv",              7, sizeof(PcWbNormM2) },
        { VK_PIPE_P953_GEMV_MB,        "p953_gemv_mb.spv",                4, sizeof(PcMb) },
        { VK_PIPE_HC_UP_MIX_P953_MB,   "hc_up_mix_p953_mb.spv",           5, sizeof(PcUpMixMb) },
        { VK_PIPE_SHARED_GUA_P953_MB,  "shared_gate_up_act_p953_mb.spv",  6, sizeof(PcShGuaMb) },
        { VK_PIPE_SHARED_GUA_P953_LORA,"shared_gate_up_act_p953_lora.spv",8, sizeof(PcShGuaLora) },
        { VK_PIPE_P953_QUANT_F32_I8,   "p953_quant_f32_i8.spv",           4, sizeof(PcP953QuantI8) },
    };
    for (int i = 0; i < 7; ++i) {
        size_t l0 = 0, l1 = 0;
        uint32_t *w0 = load_spv(ref_dir, defs[i].name, &l0);
        uint32_t *w1 = load_spv(cur_dir, defs[i].name, &l1);
        if (!w0 || !w1) exit(1);
        ss->allocs[ss->n_allocs++] = w0;
        ss->allocs[ss->n_allocs++] = w1;
        ss->ref[defs[i].id] = (TfVkSpv){ w0, l0, defs[i].binds, defs[i].pc };
        ss->cur[defs[i].id] = (TfVkSpv){ w1, l1, defs[i].binds, defs[i].pc };
    }
    size_t lc = 0;
    uint32_t *wc = load_spv(cur_dir, "ts_rot_bf16_coal.spv", &lc);
    if (!wc) exit(1);
    ss->allocs[ss->n_allocs++] = wc;
    ss->cur[VK_PIPE_TS_ROT_BF16_COAL] = (TfVkSpv){ wc, lc, 3, sizeof(PcTsRot) };
}

static void spvset_free(SpvSet *ss) {
    for (int i = 0; i < ss->n_allocs; ++i) free(ss->allocs[i]);
}

static void compile_pair(void *vk0, void *vk1, uint32_t lora_bf16) {
    if (tf_vk_l0_compile_pipe(vk0, VK_PIPE_TS_ROT_BF16) != 0 ||
        tf_vk_l0_compile_pipe(vk1, VK_PIPE_TS_ROT_BF16_COAL) != 0 ||
        tf_vk_l0_compile_pipe_spec_u32(vk0, VK_PIPE_HC_WB_NORM_ROT, 0u) != 0 ||
        tf_vk_l0_compile_pipe_spec_u32(vk1, VK_PIPE_HC_WB_NORM_ROT, 1u) != 0 ||
        tf_vk_l0_compile_pipe_spec_u32(vk0, VK_PIPE_P953_GEMV_MB, 0u) != 0 ||
        tf_vk_l0_compile_pipe_spec_u32(vk1, VK_PIPE_P953_GEMV_MB, 1u) != 0 ||
        tf_vk_l0_compile_pipe_spec_u32(vk0, VK_PIPE_HC_UP_MIX_P953_MB, 0u) != 0 ||
        tf_vk_l0_compile_pipe_spec_u32(vk1, VK_PIPE_HC_UP_MIX_P953_MB, 1u) != 0 ||
        tf_vk_l0_compile_pipe_spec_u32(vk0, VK_PIPE_SHARED_GUA_P953_MB, 0u) != 0 ||
        tf_vk_l0_compile_pipe_spec_u32(vk1, VK_PIPE_SHARED_GUA_P953_MB, 1u) != 0 ||
        tf_vk_l0_compile_pipe_spec_u32(vk0, VK_PIPE_SHARED_GUA_P953_LORA, lora_bf16) != 0 ||
        tf_vk_l0_compile_pipe_spec_u32(vk1, VK_PIPE_SHARED_GUA_P953_LORA, lora_bf16 | 2u) != 0 ||
        tf_vk_l0_compile_pipe_spec_u32(vk0, VK_PIPE_P953_QUANT_F32_I8, 0u) != 0 ||
        tf_vk_l0_compile_pipe_spec_u32(vk1, VK_PIPE_P953_QUANT_F32_I8, 1u) != 0) {
        fprintf(stderr, "pipeline compile failed\n");
        exit(1);
    }
}

static void open_pair(const SpvSet *ss, uint32_t lora_bf16, void **out0, void **out1) {
    void *vk0 = tf_vk_l0_open_ephemeral(ss->ref, VK_PIPE_COUNT);
    void *vk1 = tf_vk_l0_open_ephemeral(ss->cur, VK_PIPE_COUNT);
    if (!vk0 || !vk1) { fprintf(stderr, "tf_vk_l0_open_ephemeral failed\n"); exit(1); }
    compile_pair(vk0, vk1, lora_bf16);
    *out0 = vk0;
    *out1 = vk1;
}

static void test_ts_rot_coal(void *vk0, void *vk1, uint32_t n_tok) {
    const uint32_t Bs[3] = { 256u, 512u, 2048u };
    for (int bi = 0; bi < 3; ++bi) {
        uint32_t B = Bs[bi];
        void *pin0, *pin1, *ps0, *ps1, *po0, *po1;
        int32_t bin0 = alloc_checked(vk0, (size_t)n_tok * B * 2u, &pin0);
        int32_t bin1 = alloc_checked(vk1, (size_t)n_tok * B * 2u, &pin1);
        int32_t bs0  = alloc_checked(vk0, B, &ps0);
        int32_t bs1  = alloc_checked(vk1, B, &ps1);
        int32_t bo0  = alloc_checked(vk0, (size_t)n_tok * B * 4u, &po0);
        int32_t bo1  = alloc_checked(vk1, (size_t)n_tok * B * 4u, &po1);
        fill_bf16_with_edges((uint16_t *)pin0, (size_t)n_tok * B);
        memcpy(pin1, pin0, (size_t)n_tok * B * 2u);
        for (uint32_t i = 0; i < B; ++i) ((int8_t *)ps0)[i] = (xorshift32() & 1u) ? 1 : -1;
        memcpy(ps1, ps0, B);

        int32_t s0 = make_set_checked(vk0, VK_PIPE_TS_ROT_BF16,      (int32_t[]){ bin0, bs0, bo0 }, 3);
        int32_t s1 = make_set_checked(vk1, VK_PIPE_TS_ROT_BF16_COAL, (int32_t[]){ bin1, bs1, bo1 }, 3);
        PcTsRot pc = { B, B, 1.0f / sqrtf((float)B) };
        run_begin(vk0); tf_vk_l0_dispatch(vk0, VK_PIPE_TS_ROT_BF16,      s0, &pc, sizeof(pc), 1, n_tok, 1); run_submit(vk0);
        run_begin(vk1); tf_vk_l0_dispatch(vk1, VK_PIPE_TS_ROT_BF16_COAL, s1, &pc, sizeof(pc), 1, n_tok, 1); run_submit(vk1);

        size_t bad = count_swizzled_diffs((const float *)po0, (const float *)po1, n_tok, B, B);
        size_t sim_bad = verify_ts_rot_coal_sg64_sim((const uint16_t *)pin0, (const int8_t *)ps0, (const float *)po1, n_tok, B);
        printf("  ts_rot_bf16_coal B=%-4u T=%-3u       diffs=%-4zu sg64_sim=%-4zu %s\n",
               B, n_tok, bad, sim_bad, (bad == 0 && sim_bad == 0) ? "0-BIT PASS" : "FAIL");
        if (bad != 0 || sim_bad != 0) exit(1);
    }
}

static void test_hc_wb_norm_rot(void *vk0, void *vk1, uint32_t n_tok) {
    const uint32_t D = 2048u, S = 4u, W = D * S, INJ = 128u;
    void *ph0, *ph1, *pbr0, *pbr1, *pinj0, *pinj1, *pnw0, *pnw1, *po0, *po1, *ps0, *ps1, *pr0, *pr1;
    int32_t bh0   = alloc_checked(vk0, (size_t)n_tok * W * 2u, &ph0);
    int32_t bh1   = alloc_checked(vk1, (size_t)n_tok * W * 2u, &ph1);
    int32_t bbr0  = alloc_checked(vk0, (size_t)n_tok * D * 2u, &pbr0);
    int32_t bbr1  = alloc_checked(vk1, (size_t)n_tok * D * 2u, &pbr1);
    int32_t binj0 = alloc_checked(vk0, (size_t)n_tok * INJ * 2u, &pinj0);
    int32_t binj1 = alloc_checked(vk1, (size_t)n_tok * INJ * 2u, &pinj1);
    int32_t bnw0  = alloc_checked(vk0, (size_t)W * 4u, &pnw0);
    int32_t bnw1  = alloc_checked(vk1, (size_t)W * 4u, &pnw1);
    int32_t bo0   = alloc_checked(vk0, (size_t)n_tok * W * 2u, &po0);
    int32_t bo1   = alloc_checked(vk1, (size_t)n_tok * W * 2u, &po1);
    int32_t bs0   = alloc_checked(vk0, D, &ps0);
    int32_t bs1   = alloc_checked(vk1, D, &ps1);
    int32_t br0   = alloc_checked(vk0, (size_t)n_tok * W * 4u, &pr0);
    int32_t br1   = alloc_checked(vk1, (size_t)n_tok * W * 4u, &pr1);
    int32_t s0 = make_set_checked(vk0, VK_PIPE_HC_WB_NORM_ROT, (int32_t[]){ bh0, bbr0, binj0, bnw0, bo0, bs0, br0 }, 7);
    int32_t s1 = make_set_checked(vk1, VK_PIPE_HC_WB_NORM_ROT, (int32_t[]){ bh1, bbr1, binj1, bnw1, bo1, bs1, br1 }, 7);

    for (uint32_t do_wb = 0u; do_wb <= 1u; ++do_wb) {
        fill_bf16_with_edges((uint16_t *)ph0, (size_t)n_tok * W);
        fill_bf16_with_edges((uint16_t *)pbr0, (size_t)n_tok * D);
        fill_bf16_with_edges((uint16_t *)pinj0, (size_t)n_tok * INJ);
        for (size_t i = 0; i < W; ++i) ((float *)pnw0)[i] = randf(0.5f, 1.5f);
        for (uint32_t i = 0; i < D; ++i) ((int8_t *)ps0)[i] = (xorshift32() & 1u) ? 1 : -1;
        memcpy(ph1, ph0, (size_t)n_tok * W * 2u);
        memcpy(pbr1, pbr0, (size_t)n_tok * D * 2u);
        memcpy(pinj1, pinj0, (size_t)n_tok * INJ * 2u);
        memcpy(pnw1, pnw0, (size_t)W * 4u);
        memcpy(ps1, ps0, D);

        PcWbNormM2 pc = { D, S, do_wb, 1u, 1e-6f, INJ, 0u };
        run_begin(vk0); tf_vk_l0_dispatch(vk0, VK_PIPE_HC_WB_NORM_ROT, s0, &pc, sizeof(pc), S, n_tok, 1); run_submit(vk0);
        run_begin(vk1); tf_vk_l0_dispatch(vk1, VK_PIPE_HC_WB_NORM_ROT, s1, &pc, sizeof(pc), S, n_tok, 1); run_submit(vk1);

        size_t dh = count_u16_diffs((const uint16_t *)ph0, (const uint16_t *)ph1, (size_t)n_tok * W);
        size_t do_ = count_u16_diffs((const uint16_t *)po0, (const uint16_t *)po1, (size_t)n_tok * W);
        size_t dr = count_swizzled_diffs((const float *)pr0, (const float *)pr1, n_tok, W, D);
        printf("  hc_wb_norm_rot wb=%u T=%-3u           h=%-4zu out=%-4zu rot=%-4zu %s\n",
               do_wb, n_tok, dh, do_, dr, (dh == 0 && do_ == 0 && dr == 0) ? "0-BIT PASS" : "FAIL");
        if (dh != 0 || do_ != 0 || dr != 0) exit(1);
    }
}

static void test_hc_up_mix_mb(void *vk0, void *vk1, uint32_t D, uint32_t K, uint32_t n_tok, uint32_t tok_off) {
    const uint32_t S = 4u, TOT = n_tok + tok_off;
    void *px0, *px1, *pw0, *pw1, *pn0, *pn1, *py0, *py1;
    int32_t bx0 = alloc_checked(vk0, (size_t)TOT * K * 4u, &px0);
    int32_t bx1 = alloc_checked(vk1, (size_t)TOT * K * 4u, &px1);
    int32_t bw0 = alloc_checked(vk0, (size_t)D * S * p953_row_bytes(K), &pw0);
    int32_t bw1 = alloc_checked(vk1, (size_t)D * S * p953_row_bytes(K), &pw1);
    int32_t bn0 = alloc_checked(vk0, (size_t)TOT * S * D * 2u, &pn0);
    int32_t bn1 = alloc_checked(vk1, (size_t)TOT * S * D * 2u, &pn1);
    int32_t by0 = alloc_checked(vk0, (size_t)TOT * D * 2u, &py0);
    int32_t by1 = alloc_checked(vk1, (size_t)TOT * D * 2u, &py1);

    gen_p953_matrix(D * S, K, (uint8_t *)pw0);
    memcpy(pw1, pw0, (size_t)D * S * p953_row_bytes(K));
    for (size_t i = 0; i < (size_t)TOT * K; ++i) ((float *)px0)[i] = randf(-0.9f, 0.9f);
    swizzle_x4((const float *)px0, (float *)px1, TOT, K, 256u);
    fill_bf16_with_edges((uint16_t *)pn0, (size_t)TOT * S * D);
    /* Force all-4-streams -0.0 channels on multiple tokens (catches 0.0 + (-0.0) sign bug). */
    for (uint32_t t = 0; t < TOT; t += 17u) {
        for (uint32_t s = 0; s < S; ++s) {
            ((uint16_t *)pn0)[(size_t)t * S * D + s * D + 0u] = 0x8000u;
            ((uint16_t *)pn0)[(size_t)t * S * D + s * D + (D - 1u)] = 0x8000u;
        }
    }
    memcpy(pn1, pn0, (size_t)TOT * S * D * 2u);
    memset(py0, 0x5A, (size_t)TOT * D * 2u);
    memset(py1, 0x5A, (size_t)TOT * D * 2u);

    int32_t s0 = make_set_checked(vk0, VK_PIPE_HC_UP_MIX_P953_MB, (int32_t[]){ bx0, bw0, bw0, bn0, by0 }, 5);
    int32_t s1 = make_set_checked(vk1, VK_PIPE_HC_UP_MIX_P953_MB, (int32_t[]){ bx1, bw1, bw1, bn1, by1 }, 5);
    PcUpMixMb pc = { D, S, K, n_tok, tok_off };
    run_begin(vk0); tf_vk_l0_dispatch(vk0, VK_PIPE_HC_UP_MIX_P953_MB, s0, &pc, sizeof(pc), (D + 7u) / 8u, (n_tok + 3u) / 4u, 1); run_submit(vk0);
    run_begin(vk1); tf_vk_l0_dispatch(vk1, VK_PIPE_HC_UP_MIX_P953_MB, s1, &pc, sizeof(pc), (D + 7u) / 8u, (n_tok + 7u) / 8u, 1); run_submit(vk1);

    size_t bad = count_u16_diffs((const uint16_t *)py0, (const uint16_t *)py1, (size_t)TOT * D);
    printf("  hc_up_mix_p953_mb D=%-4u K=%-3u T=%-3u diffs=%-4zu %s\n",
           D, K, n_tok, bad, bad == 0 ? "0-BIT PASS" : "FAIL");
    if (bad != 0) exit(1);
}

static void test_p953_gemv_mb(void *vk0, void *vk1, uint32_t N, uint32_t K, uint32_t B,
                              uint32_t act, uint32_t n_tok, uint32_t tok_off, uint32_t out_off) {
    uint32_t TOT = n_tok + tok_off;
    uint32_t YS = N + out_off + 4u;
    void *px0, *px1, *pw0, *pw1, *py0, *py1;
    int32_t bx0 = alloc_checked(vk0, (size_t)TOT * K * 4u, &px0);
    int32_t bx1 = alloc_checked(vk1, (size_t)TOT * K * 4u, &px1);
    int32_t bw0 = alloc_checked(vk0, (size_t)N * p953_row_bytes(K), &pw0);
    int32_t bw1 = alloc_checked(vk1, (size_t)N * p953_row_bytes(K), &pw1);
    int32_t by0 = alloc_checked(vk0, (size_t)TOT * YS * 2u, &py0);
    int32_t by1 = alloc_checked(vk1, (size_t)TOT * YS * 2u, &py1);

    gen_p953_matrix(N, K, (uint8_t *)pw0);
    memcpy(pw1, pw0, (size_t)N * p953_row_bytes(K));
    for (size_t i = 0; i < (size_t)TOT * K; ++i) ((float *)px0)[i] = randf(-0.9f, 0.9f);
    swizzle_x4((const float *)px0, (float *)px1, TOT, K, B);
    memset(py0, 0xA5, (size_t)TOT * YS * 2u);
    memset(py1, 0xA5, (size_t)TOT * YS * 2u);

    int32_t s0 = make_set_checked(vk0, VK_PIPE_P953_GEMV_MB, (int32_t[]){ bx0, bw0, bw0, by0 }, 4);
    int32_t s1 = make_set_checked(vk1, VK_PIPE_P953_GEMV_MB, (int32_t[]){ bx1, bw1, bw1, by1 }, 4);
    PcMb pc = { N, K, out_off, act, 4u, YS, n_tok, tok_off };
    run_begin(vk0); tf_vk_l0_dispatch(vk0, VK_PIPE_P953_GEMV_MB, s0, &pc, sizeof(pc), (N + 3u) / 4u, (n_tok + 3u) / 4u, 1); run_submit(vk0);
    run_begin(vk1); tf_vk_l0_dispatch(vk1, VK_PIPE_P953_GEMV_MB, s1, &pc, sizeof(pc), (N + 3u) / 4u, (n_tok + 7u) / 8u, 1); run_submit(vk1);

    size_t bad = count_u16_diffs((const uint16_t *)py0, (const uint16_t *)py1, (size_t)TOT * YS);
    printf("  p953_gemv_mb N=%-4u K=%-4u a=%u T=%-3u diffs=%-4zu %s\n",
           N, K, act, n_tok, bad, bad == 0 ? "0-BIT PASS" : "FAIL");
    if (bad != 0) exit(1);
}

static void test_shared_gua_mb(void *vk0, void *vk1, uint32_t N, uint32_t K, uint32_t n_tok) {
    void *px0, *px1, *pwg0, *pwg1, *pwu0, *pwu1, *py0, *py1;
    int32_t bx0  = alloc_checked(vk0, (size_t)n_tok * K * 4u, &px0);
    int32_t bx1  = alloc_checked(vk1, (size_t)n_tok * K * 4u, &px1);
    int32_t bwg0 = alloc_checked(vk0, (size_t)N * p953_row_bytes(K), &pwg0);
    int32_t bwg1 = alloc_checked(vk1, (size_t)N * p953_row_bytes(K), &pwg1);
    int32_t bwu0 = alloc_checked(vk0, (size_t)N * p953_row_bytes(K), &pwu0);
    int32_t bwu1 = alloc_checked(vk1, (size_t)N * p953_row_bytes(K), &pwu1);
    int32_t by0  = alloc_checked(vk0, (size_t)n_tok * N * 2u, &py0);
    int32_t by1  = alloc_checked(vk1, (size_t)n_tok * N * 2u, &py1);

    gen_p953_matrix(N, K, (uint8_t *)pwg0);
    gen_p953_matrix(N, K, (uint8_t *)pwu0);
    memcpy(pwg1, pwg0, (size_t)N * p953_row_bytes(K));
    memcpy(pwu1, pwu0, (size_t)N * p953_row_bytes(K));
    for (size_t i = 0; i < (size_t)n_tok * K; ++i) ((float *)px0)[i] = randf(-0.9f, 0.9f);
    swizzle_x4((const float *)px0, (float *)px1, n_tok, K, 2048u);
    memset(py0, 0x3C, (size_t)n_tok * N * 2u);
    memset(py1, 0x3C, (size_t)n_tok * N * 2u);

    int32_t s0 = make_set_checked(vk0, VK_PIPE_SHARED_GUA_P953_MB, (int32_t[]){ bx0, bwg0, bwg0, bwu0, bwu0, by0 }, 6);
    int32_t s1 = make_set_checked(vk1, VK_PIPE_SHARED_GUA_P953_MB, (int32_t[]){ bx1, bwg1, bwg1, bwu1, bwu1, by1 }, 6);
    PcShGuaMb pc = { N, K, n_tok };
    run_begin(vk0); tf_vk_l0_dispatch(vk0, VK_PIPE_SHARED_GUA_P953_MB, s0, &pc, sizeof(pc), (N + 1u) / 2u, (n_tok + 3u) / 4u, 1); run_submit(vk0);
    run_begin(vk1); tf_vk_l0_dispatch(vk1, VK_PIPE_SHARED_GUA_P953_MB, s1, &pc, sizeof(pc), (N + 1u) / 2u, (n_tok + 7u) / 8u, 1); run_submit(vk1);

    size_t bad = count_u16_diffs((const uint16_t *)py0, (const uint16_t *)py1, (size_t)n_tok * N);
    printf("  shared_gua_p953_mb N=%-4u T=%-3u     diffs=%-4zu %s\n",
           N, n_tok, bad, bad == 0 ? "0-BIT PASS" : "FAIL");
    if (bad != 0) exit(1);
}

static void test_shared_gua_lora(void *vk0, void *vk1, uint32_t N, uint32_t K, uint32_t n_tok, uint32_t lora_bf16) {
    const uint32_t R = 16u;
    if (tf_vk_l0_compile_pipe_spec_u32(vk0, VK_PIPE_SHARED_GUA_P953_LORA, lora_bf16) != 0 ||
        tf_vk_l0_compile_pipe_spec_u32(vk1, VK_PIPE_SHARED_GUA_P953_LORA, lora_bf16 | 2u) != 0) {
        fprintf(stderr, "lora spec compile failed\n");
        exit(1);
    }

    size_t lw_bytes = (size_t)2u * N * R * (lora_bf16 ? 2u : 4u);
    void *px0, *px1, *pwg0, *pwg1, *pwu0, *pwu1, *py0, *py1, *plw0, *plw1, *plh0, *plh1;
    int32_t bx0  = alloc_checked(vk0, (size_t)n_tok * K * 4u, &px0);
    int32_t bx1  = alloc_checked(vk1, (size_t)n_tok * K * 4u, &px1);
    int32_t bwg0 = alloc_checked(vk0, (size_t)N * p953_row_bytes(K), &pwg0);
    int32_t bwg1 = alloc_checked(vk1, (size_t)N * p953_row_bytes(K), &pwg1);
    int32_t bwu0 = alloc_checked(vk0, (size_t)N * p953_row_bytes(K), &pwu0);
    int32_t bwu1 = alloc_checked(vk1, (size_t)N * p953_row_bytes(K), &pwu1);
    int32_t by0  = alloc_checked(vk0, (size_t)n_tok * N * 2u, &py0);
    int32_t by1  = alloc_checked(vk1, (size_t)n_tok * N * 2u, &py1);
    int32_t blw0 = alloc_checked(vk0, lw_bytes, &plw0);
    int32_t blw1 = alloc_checked(vk1, lw_bytes, &plw1);
    int32_t blh0 = alloc_checked(vk0, (size_t)2u * n_tok * R * 4u, &plh0);
    int32_t blh1 = alloc_checked(vk1, (size_t)2u * n_tok * R * 4u, &plh1);

    gen_p953_matrix(N, K, (uint8_t *)pwg0);
    gen_p953_matrix(N, K, (uint8_t *)pwu0);
    memcpy(pwg1, pwg0, (size_t)N * p953_row_bytes(K));
    memcpy(pwu1, pwu0, (size_t)N * p953_row_bytes(K));
    for (size_t i = 0; i < (size_t)n_tok * K; ++i) ((float *)px0)[i] = randf(-0.9f, 0.9f);
    swizzle_x4((const float *)px0, (float *)px1, n_tok, K, 2048u);
    if (lora_bf16) {
        fill_bf16_with_edges((uint16_t *)plw0, (size_t)2u * N * R);
    } else {
        for (size_t i = 0; i < (size_t)2u * N * R; ++i) ((float *)plw0)[i] = randf(-0.2f, 0.2f);
    }
    for (size_t i = 0; i < (size_t)2u * n_tok * R; ++i) ((float *)plh0)[i] = randf(-0.5f, 0.5f);
    memcpy(plw1, plw0, lw_bytes);
    memcpy(plh1, plh0, (size_t)2u * n_tok * R * 4u);

    int32_t s0 = make_set_checked(vk0, VK_PIPE_SHARED_GUA_P953_LORA, (int32_t[]){ bx0, bwg0, bwg0, bwu0, bwu0, by0, blw0, blh0 }, 8);
    int32_t s1 = make_set_checked(vk1, VK_PIPE_SHARED_GUA_P953_LORA, (int32_t[]){ bx1, bwg1, bwg1, bwu1, bwu1, by1, blw1, blh1 }, 8);

    const struct { uint32_t ranks, bg, bu; const char *tag; } modes[3] = {
        { R | (R << 16u), 0u,          N * R,       "both" },
        { R,              0u,          0xFFFFFFFFu, "gate" },
        { R << 16u,       0xFFFFFFFFu, N * R,       "up  " },
    };
    for (int m = 0; m < 3; ++m) {
        memset(py0, 0x69, (size_t)n_tok * N * 2u);
        memset(py1, 0x69, (size_t)n_tok * N * 2u);
        PcShGuaLora pc = { N, K, n_tok, modes[m].ranks, modes[m].bg, modes[m].bu, 0u, n_tok * R };
        run_begin(vk0); tf_vk_l0_dispatch(vk0, VK_PIPE_SHARED_GUA_P953_LORA, s0, &pc, sizeof(pc), (N + 1u) / 2u, (n_tok + 3u) / 4u, 1); run_submit(vk0);
        run_begin(vk1); tf_vk_l0_dispatch(vk1, VK_PIPE_SHARED_GUA_P953_LORA, s1, &pc, sizeof(pc), (N + 1u) / 2u, (n_tok + 7u) / 8u, 1); run_submit(vk1);
        size_t bad = count_u16_diffs((const uint16_t *)py0, (const uint16_t *)py1, (size_t)n_tok * N);
        printf("  shared_gua_lora(%s,%s) N=%-3u T=%-3u diffs=%-4zu %s\n",
               lora_bf16 ? "bf16" : "f32 ", modes[m].tag, N, n_tok, bad, bad == 0 ? "0-BIT PASS" : "FAIL");
        if (bad != 0) exit(1);
    }
}

static void test_quant_f32_i8(void *vk0, void *vk1, uint32_t K, uint32_t n_tok) {
    uint32_t n_pad = ((n_tok + 63u) / 64u) * 64u;
    void *px0, *px1, *pq0, *pq1, *psc0, *psc1, *psm0, *psm1;
    int32_t bx0  = alloc_checked(vk0, (size_t)n_tok * K * 4u, &px0);
    int32_t bx1  = alloc_checked(vk1, (size_t)n_tok * K * 4u, &px1);
    int32_t bq0  = alloc_checked(vk0, (size_t)n_pad * K, &pq0);
    int32_t bq1  = alloc_checked(vk1, (size_t)n_pad * K, &pq1);
    int32_t bsc0 = alloc_checked(vk0, (size_t)n_pad * (K / 64u) * 4u, &psc0);
    int32_t bsc1 = alloc_checked(vk1, (size_t)n_pad * (K / 64u) * 4u, &psc1);
    int32_t bsm0 = alloc_checked(vk0, (size_t)n_pad * (K / 64u) * 4u, &psm0);
    int32_t bsm1 = alloc_checked(vk1, (size_t)n_pad * (K / 64u) * 4u, &psm1);

    for (size_t i = 0; i < (size_t)n_tok * K; ++i) ((float *)px0)[i] = randf(-1.5f, 1.5f);
    swizzle_x4((const float *)px0, (float *)px1, n_tok, K, 2048u);
    memset(pq0, 0x77, (size_t)n_pad * K);
    memset(pq1, 0x77, (size_t)n_pad * K);

    int32_t s0 = make_set_checked(vk0, VK_PIPE_P953_QUANT_F32_I8, (int32_t[]){ bx0, bq0, bsc0, bsm0 }, 4);
    int32_t s1 = make_set_checked(vk1, VK_PIPE_P953_QUANT_F32_I8, (int32_t[]){ bx1, bq1, bsc1, bsm1 }, 4);
    PcP953QuantI8 pc = { K, n_tok, n_pad, 0u };
    run_begin(vk0); tf_vk_l0_dispatch(vk0, VK_PIPE_P953_QUANT_F32_I8, s0, &pc, sizeof(pc), K / 64u, n_pad, 1); run_submit(vk0);
    run_begin(vk1); tf_vk_l0_dispatch(vk1, VK_PIPE_P953_QUANT_F32_I8, s1, &pc, sizeof(pc), K / 64u, n_pad, 1); run_submit(vk1);

    int eq = (memcmp(pq0, pq1, (size_t)n_pad * K) == 0 &&
              memcmp(psc0, psc1, (size_t)n_pad * (K / 64u) * 4u) == 0 &&
              memcmp(psm0, psm1, (size_t)n_pad * (K / 64u) * 4u) == 0);
    printf("  p953_quant_f32_i8 K=%-4u T=%-3u/%-3u  %s\n", K, n_tok, n_pad, eq ? "0-BIT PASS" : "FAIL");
    if (!eq) exit(1);
}

static void test_chained_mb_pipelines(const SpvSet *ss, uint32_t n_tok) {
    const uint32_t D = 2048u, S = 4u, W = D * S, LR = 256u, MI = 512u, INJ = 128u, R = 16u;
    void *vk0 = NULL, *vk1 = NULL;
    open_pair(ss, 1u, &vk0, &vk1); /* BF16 LoRA */

    /* Chain A: hc_wb_norm_rot(do_wb=1) -> p953_gemv_mb(K=8192,N=256,act=1) -> ts_rot(B=256) -> hc_up_mix_p953_mb(D=2048,K=256) */
    {
        void *ph0, *ph1, *pbr0, *pbr1, *pinj0, *pinj1, *pnw0, *pnw1, *pnrm0, *pnrm1;
        void *ps2k0, *ps2k1, *ps256_0, *ps256_1, *prot0, *prot1, *plow0, *plow1;
        void *pwd0, *pwd1, *pwu0, *pwu1, *pmix0, *pmix1;
        int32_t bh0     = alloc_checked(vk0, (size_t)n_tok * W * 2u, &ph0);
        int32_t bh1     = alloc_checked(vk1, (size_t)n_tok * W * 2u, &ph1);
        int32_t bbr0    = alloc_checked(vk0, (size_t)n_tok * D * 2u, &pbr0);
        int32_t bbr1    = alloc_checked(vk1, (size_t)n_tok * D * 2u, &pbr1);
        int32_t binj0   = alloc_checked(vk0, (size_t)n_tok * INJ * 2u, &pinj0);
        int32_t binj1   = alloc_checked(vk1, (size_t)n_tok * INJ * 2u, &pinj1);
        int32_t bnw0    = alloc_checked(vk0, (size_t)W * 4u, &pnw0);
        int32_t bnw1    = alloc_checked(vk1, (size_t)W * 4u, &pnw1);
        int32_t bnrm0   = alloc_checked(vk0, (size_t)n_tok * W * 2u, &pnrm0);
        int32_t bnrm1   = alloc_checked(vk1, (size_t)n_tok * W * 2u, &pnrm1);
        int32_t bs2k0   = alloc_checked(vk0, D, &ps2k0);
        int32_t bs2k1   = alloc_checked(vk1, D, &ps2k1);
        int32_t bs256_0 = alloc_checked(vk0, LR, &ps256_0);
        int32_t bs256_1 = alloc_checked(vk1, LR, &ps256_1);
        int32_t brot0   = alloc_checked(vk0, (size_t)n_tok * W * 4u, &prot0);
        int32_t brot1   = alloc_checked(vk1, (size_t)n_tok * W * 4u, &prot1);
        int32_t blow0   = alloc_checked(vk0, (size_t)n_tok * LR * 2u, &plow0);
        int32_t blow1   = alloc_checked(vk1, (size_t)n_tok * LR * 2u, &plow1);
        int32_t bwd0    = alloc_checked(vk0, (size_t)LR * p953_row_bytes(W), &pwd0);
        int32_t bwd1    = alloc_checked(vk1, (size_t)LR * p953_row_bytes(W), &pwd1);
        int32_t bwu0    = alloc_checked(vk0, (size_t)W * p953_row_bytes(LR), &pwu0);
        int32_t bwu1    = alloc_checked(vk1, (size_t)W * p953_row_bytes(LR), &pwu1);
        int32_t bmix0   = alloc_checked(vk0, (size_t)n_tok * D * 2u, &pmix0);
        int32_t bmix1   = alloc_checked(vk1, (size_t)n_tok * D * 2u, &pmix1);

        fill_bf16_with_edges((uint16_t *)ph0, (size_t)n_tok * W);
        fill_bf16_with_edges((uint16_t *)pbr0, (size_t)n_tok * D);
        fill_bf16_with_edges((uint16_t *)pinj0, (size_t)n_tok * INJ);
        for (size_t i = 0; i < W; ++i) ((float *)pnw0)[i] = randf(0.5f, 1.5f);
        for (uint32_t i = 0; i < D; ++i) ((int8_t *)ps2k0)[i] = (xorshift32() & 1u) ? 1 : -1;
        for (uint32_t i = 0; i < LR; ++i) ((int8_t *)ps256_0)[i] = (xorshift32() & 1u) ? 1 : -1;
        gen_p953_matrix(LR, W, (uint8_t *)pwd0);
        gen_p953_matrix(W, LR, (uint8_t *)pwu0);

        memcpy(ph1, ph0, (size_t)n_tok * W * 2u);
        memcpy(pbr1, pbr0, (size_t)n_tok * D * 2u);
        memcpy(pinj1, pinj0, (size_t)n_tok * INJ * 2u);
        memcpy(pnw1, pnw0, (size_t)W * 4u);
        memcpy(ps2k1, ps2k0, D);
        memcpy(ps256_1, ps256_0, LR);
        memcpy(pwd1, pwd0, (size_t)LR * p953_row_bytes(W));
        memcpy(pwu1, pwu0, (size_t)W * p953_row_bytes(LR));

        int32_t sn0 = make_set_checked(vk0, VK_PIPE_HC_WB_NORM_ROT,    (int32_t[]){ bh0, bbr0, binj0, bnw0, bnrm0, bs2k0, brot0 }, 7);
        int32_t sn1 = make_set_checked(vk1, VK_PIPE_HC_WB_NORM_ROT,    (int32_t[]){ bh1, bbr1, binj1, bnw1, bnrm1, bs2k1, brot1 }, 7);
        int32_t sd0 = make_set_checked(vk0, VK_PIPE_P953_GEMV_MB,      (int32_t[]){ brot0, bwd0, bwd0, blow0 }, 4);
        int32_t sd1 = make_set_checked(vk1, VK_PIPE_P953_GEMV_MB,      (int32_t[]){ brot1, bwd1, bwd1, blow1 }, 4);
        int32_t sr0 = make_set_checked(vk0, VK_PIPE_TS_ROT_BF16,       (int32_t[]){ blow0, bs256_0, brot0 }, 3);
        int32_t sr1 = make_set_checked(vk1, VK_PIPE_TS_ROT_BF16_COAL,  (int32_t[]){ blow1, bs256_1, brot1 }, 3);
        int32_t su0 = make_set_checked(vk0, VK_PIPE_HC_UP_MIX_P953_MB, (int32_t[]){ brot0, bwu0, bwu0, bnrm0, bmix0 }, 5);
        int32_t su1 = make_set_checked(vk1, VK_PIPE_HC_UP_MIX_P953_MB, (int32_t[]){ brot1, bwu1, bwu1, bnrm1, bmix1 }, 5);

        PcWbNormM2 pcn = { D, S, 1u, 1u, 1e-6f, INJ, 0u };
        PcMb pcd = { LR, W, 0u, 1u, S, LR, n_tok, 0u };
        PcTsRot pcr = { LR, LR, 1.0f / 16.0f };
        PcUpMixMb pcu = { D, S, LR, n_tok, 0u };

        run_begin(vk0);
        tf_vk_l0_dispatch(vk0, VK_PIPE_HC_WB_NORM_ROT,    sn0, &pcn, sizeof(pcn), S, n_tok, 1);
        tf_vk_l0_dispatch(vk0, VK_PIPE_P953_GEMV_MB,      sd0, &pcd, sizeof(pcd), (LR + 3u) / 4u, (n_tok + 3u) / 4u, 1);
        tf_vk_l0_dispatch(vk0, VK_PIPE_TS_ROT_BF16,       sr0, &pcr, sizeof(pcr), 1u, n_tok, 1);
        tf_vk_l0_dispatch(vk0, VK_PIPE_HC_UP_MIX_P953_MB, su0, &pcu, sizeof(pcu), (D + 7u) / 8u, (n_tok + 3u) / 4u, 1);
        run_submit(vk0);

        run_begin(vk1);
        tf_vk_l0_dispatch(vk1, VK_PIPE_HC_WB_NORM_ROT,    sn1, &pcn, sizeof(pcn), S, n_tok, 1);
        tf_vk_l0_dispatch(vk1, VK_PIPE_P953_GEMV_MB,      sd1, &pcd, sizeof(pcd), (LR + 3u) / 4u, (n_tok + 7u) / 8u, 1);
        tf_vk_l0_dispatch(vk1, VK_PIPE_TS_ROT_BF16_COAL,  sr1, &pcr, sizeof(pcr), 1u, n_tok, 1);
        tf_vk_l0_dispatch(vk1, VK_PIPE_HC_UP_MIX_P953_MB, su1, &pcu, sizeof(pcu), (D + 7u) / 8u, (n_tok + 7u) / 8u, 1);
        run_submit(vk1);

        size_t bad_low = count_u16_diffs((const uint16_t *)plow0, (const uint16_t *)plow1, (size_t)n_tok * LR);
        size_t bad_mix = count_u16_diffs((const uint16_t *)pmix0, (const uint16_t *)pmix1, (size_t)n_tok * D);
        printf("  chain_hc_a1_a5 T=%-3u                low=%-4zu mix=%-4zu %s\n",
               n_tok, bad_low, bad_mix, (bad_low == 0 && bad_mix == 0) ? "0-BIT PASS" : "FAIL");
        if (bad_low != 0 || bad_mix != 0) exit(1);
    }

    /* Chain B: ts_rot(B=2048) -> shared_gua_p953_lora(BF16) -> ts_rot(B=512) -> p953_gemv_mb(K=512,N=2048) */
    {
        void *pmix0, *pmix1, *ps2k0, *ps2k1, *ps512_0, *ps512_1, *prot0, *prot1;
        void *pwg0, *pwg1, *pwu0, *pwu1, *pwd0, *pwd1, *pact0, *pact1, *pout0, *pout1, *plw0, *plw1, *plh0, *plh1;
        int32_t bmix0   = alloc_checked(vk0, (size_t)n_tok * D * 2u, &pmix0);
        int32_t bmix1   = alloc_checked(vk1, (size_t)n_tok * D * 2u, &pmix1);
        int32_t bs2k0   = alloc_checked(vk0, D, &ps2k0);
        int32_t bs2k1   = alloc_checked(vk1, D, &ps2k1);
        int32_t bs512_0 = alloc_checked(vk0, MI, &ps512_0);
        int32_t bs512_1 = alloc_checked(vk1, MI, &ps512_1);
        int32_t brot0   = alloc_checked(vk0, (size_t)n_tok * D * 4u, &prot0);
        int32_t brot1   = alloc_checked(vk1, (size_t)n_tok * D * 4u, &prot1);
        int32_t bwg0    = alloc_checked(vk0, (size_t)MI * p953_row_bytes(D), &pwg0);
        int32_t bwg1    = alloc_checked(vk1, (size_t)MI * p953_row_bytes(D), &pwg1);
        int32_t bwu0    = alloc_checked(vk0, (size_t)MI * p953_row_bytes(D), &pwu0);
        int32_t bwu1    = alloc_checked(vk1, (size_t)MI * p953_row_bytes(D), &pwu1);
        int32_t bwd0    = alloc_checked(vk0, (size_t)D * p953_row_bytes(MI), &pwd0);
        int32_t bwd1    = alloc_checked(vk1, (size_t)D * p953_row_bytes(MI), &pwd1);
        int32_t bact0   = alloc_checked(vk0, (size_t)n_tok * MI * 2u, &pact0);
        int32_t bact1   = alloc_checked(vk1, (size_t)n_tok * MI * 2u, &pact1);
        int32_t bout0   = alloc_checked(vk0, (size_t)n_tok * D * 2u, &pout0);
        int32_t bout1   = alloc_checked(vk1, (size_t)n_tok * D * 2u, &pout1);
        int32_t blw0    = alloc_checked(vk0, (size_t)2u * MI * R * 2u, &plw0);
        int32_t blw1    = alloc_checked(vk1, (size_t)2u * MI * R * 2u, &plw1);
        int32_t blh0    = alloc_checked(vk0, (size_t)2u * n_tok * R * 4u, &plh0);
        int32_t blh1    = alloc_checked(vk1, (size_t)2u * n_tok * R * 4u, &plh1);

        fill_bf16_with_edges((uint16_t *)pmix0, (size_t)n_tok * D);
        for (uint32_t i = 0; i < D; ++i) ((int8_t *)ps2k0)[i] = (xorshift32() & 1u) ? 1 : -1;
        for (uint32_t i = 0; i < MI; ++i) ((int8_t *)ps512_0)[i] = (xorshift32() & 1u) ? 1 : -1;
        gen_p953_matrix(MI, D, (uint8_t *)pwg0);
        gen_p953_matrix(MI, D, (uint8_t *)pwu0);
        gen_p953_matrix(D, MI, (uint8_t *)pwd0);
        fill_bf16_with_edges((uint16_t *)plw0, (size_t)2u * MI * R);
        for (size_t i = 0; i < (size_t)2u * n_tok * R; ++i) ((float *)plh0)[i] = randf(-0.4f, 0.4f);

        memcpy(pmix1, pmix0, (size_t)n_tok * D * 2u);
        memcpy(ps2k1, ps2k0, D);
        memcpy(ps512_1, ps512_0, MI);
        memcpy(pwg1, pwg0, (size_t)MI * p953_row_bytes(D));
        memcpy(pwu1, pwu0, (size_t)MI * p953_row_bytes(D));
        memcpy(pwd1, pwd0, (size_t)D * p953_row_bytes(MI));
        memcpy(plw1, plw0, (size_t)2u * MI * R * 2u);
        memcpy(plh1, plh0, (size_t)2u * n_tok * R * 4u);

        int32_t sr2k0 = make_set_checked(vk0, VK_PIPE_TS_ROT_BF16,          (int32_t[]){ bmix0, bs2k0, brot0 }, 3);
        int32_t sr2k1 = make_set_checked(vk1, VK_PIPE_TS_ROT_BF16_COAL,     (int32_t[]){ bmix1, bs2k1, brot1 }, 3);
        int32_t sgu0  = make_set_checked(vk0, VK_PIPE_SHARED_GUA_P953_LORA, (int32_t[]){ brot0, bwg0, bwg0, bwu0, bwu0, bact0, blw0, blh0 }, 8);
        int32_t sgu1  = make_set_checked(vk1, VK_PIPE_SHARED_GUA_P953_LORA, (int32_t[]){ brot1, bwg1, bwg1, bwu1, bwu1, bact1, blw1, blh1 }, 8);
        int32_t sr50  = make_set_checked(vk0, VK_PIPE_TS_ROT_BF16,          (int32_t[]){ bact0, bs512_0, brot0 }, 3);
        int32_t sr51  = make_set_checked(vk1, VK_PIPE_TS_ROT_BF16_COAL,     (int32_t[]){ bact1, bs512_1, brot1 }, 3);
        int32_t sdn0  = make_set_checked(vk0, VK_PIPE_P953_GEMV_MB,         (int32_t[]){ brot0, bwd0, bwd0, bout0 }, 4);
        int32_t sdn1  = make_set_checked(vk1, VK_PIPE_P953_GEMV_MB,         (int32_t[]){ brot1, bwd1, bwd1, bout1 }, 4);

        PcTsRot pcr2k = { D, D, 1.0f / sqrtf((float)D) };
        PcShGuaLora pcg = { MI, D, n_tok, R | (R << 16u), 0u, MI * R, 0u, n_tok * R };
        PcTsRot pcr5 = { MI, MI, 1.0f / sqrtf((float)MI) };
        PcMb pcd = { D, MI, 0u, 0u, S, D, n_tok, 0u };

        run_begin(vk0);
        tf_vk_l0_dispatch(vk0, VK_PIPE_TS_ROT_BF16,          sr2k0, &pcr2k, sizeof(pcr2k), 1u, n_tok, 1);
        tf_vk_l0_dispatch(vk0, VK_PIPE_SHARED_GUA_P953_LORA, sgu0,  &pcg,   sizeof(pcg),   (MI + 1u) / 2u, (n_tok + 3u) / 4u, 1);
        tf_vk_l0_dispatch(vk0, VK_PIPE_TS_ROT_BF16,          sr50,  &pcr5,  sizeof(pcr5),  1u, n_tok, 1);
        tf_vk_l0_dispatch(vk0, VK_PIPE_P953_GEMV_MB,         sdn0,  &pcd,   sizeof(pcd),   (D + 3u) / 4u, (n_tok + 3u) / 4u, 1);
        run_submit(vk0);

        run_begin(vk1);
        tf_vk_l0_dispatch(vk1, VK_PIPE_TS_ROT_BF16_COAL,     sr2k1, &pcr2k, sizeof(pcr2k), 1u, n_tok, 1);
        tf_vk_l0_dispatch(vk1, VK_PIPE_SHARED_GUA_P953_LORA, sgu1,  &pcg,   sizeof(pcg),   (MI + 1u) / 2u, (n_tok + 7u) / 8u, 1);
        tf_vk_l0_dispatch(vk1, VK_PIPE_TS_ROT_BF16_COAL,     sr51,  &pcr5,  sizeof(pcr5),  1u, n_tok, 1);
        tf_vk_l0_dispatch(vk1, VK_PIPE_P953_GEMV_MB,         sdn1,  &pcd,   sizeof(pcd),   (D + 3u) / 4u, (n_tok + 7u) / 8u, 1);
        run_submit(vk1);

        size_t bad_act = count_u16_diffs((const uint16_t *)pact0, (const uint16_t *)pact1, (size_t)n_tok * MI);
        size_t bad_out = count_u16_diffs((const uint16_t *)pout0, (const uint16_t *)pout1, (size_t)n_tok * D);
        printf("  chain_shared_mlp_lora T=%-3u         act=%-4zu out=%-4zu %s\n",
               n_tok, bad_act, bad_out, (bad_act == 0 && bad_out == 0) ? "0-BIT PASS" : "FAIL");
        if (bad_act != 0 || bad_out != 0) exit(1);
    }

    tf_vk_l0_close(vk0);
    tf_vk_l0_close(vk1);
}

int main(void) {
    const char *cur_dir = "engine/vulkan_m1/shaders/spv";
    const char *ref_dir = getenv("REF_SPV_DIR");
    if (!ref_dir || !ref_dir[0]) ref_dir = cur_dir;

    SpvSet ss;
    spvset_load(&ss, ref_dir, cur_dir);

    const uint32_t toks[2] = { 512u, 310u };
    for (int ti = 0; ti < 2; ++ti) {
        uint32_t T = toks[ti];
        void *vk0 = NULL, *vk1 = NULL;
        open_pair(&ss, 0u, &vk0, &vk1);
        if (ti == 0) {
            printf("=== P953 MB Bit-Exactness Test (n_tok=512 & 310, ref=%s, device_sg64=%d) ===\n",
                   ref_dir, tf_vk_l0_has_sg64(vk1));
        }
        printf("-- n_tok = %u --\n", T);
        test_ts_rot_coal(vk0, vk1, T);
        test_hc_wb_norm_rot(vk0, vk1, T);
        test_hc_up_mix_mb(vk0, vk1, 2048u, 256u, T, 0u);
        test_p953_gemv_mb(vk0, vk1, 256u,  8192u, 2048u, 1u, T, 0u, 0u);
        test_p953_gemv_mb(vk0, vk1, 2048u,  512u,  512u, 0u, T, 0u, 0u);
        test_shared_gua_mb(vk0, vk1, 512u, 2048u, T);
        test_shared_gua_lora(vk0, vk1, 512u, 2048u, T, 0u);
        test_shared_gua_lora(vk0, vk1, 512u, 2048u, T, 1u);
        test_quant_f32_i8(vk0, vk1, 2048u, T);
        test_quant_f32_i8(vk0, vk1, 4096u, T);
        if (ti == 1) {
            printf("-- Non-multiple-of-4/8 N & offset edge cases (n_tok = 310) --\n");
            test_hc_up_mix_mb(vk0, vk1, 261u, 256u, 310u, 3u);
            test_p953_gemv_mb(vk0, vk1, 259u, 2048u, 2048u, 1u, 310u, 3u, 5u);
            test_p953_gemv_mb(vk0, vk1, 259u,  512u,  512u, 0u, 310u, 3u, 5u);
            test_shared_gua_mb(vk0, vk1, 259u, 2048u, 310u);
            test_shared_gua_lora(vk0, vk1, 259u, 2048u, 310u, 1u);
        }
        tf_vk_l0_close(vk0);
        tf_vk_l0_close(vk1);

        test_chained_mb_pipelines(&ss, T);
    }

    spvset_free(&ss);
    printf("=== ALL P953 MB BIT-EXACTNESS TESTS PASSED (0-BIT DIFF) ===\n");
    return 0;
}
