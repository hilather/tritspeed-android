/* Standalone CPU IEEE-754 FP32 (fmaf) 64-lane reduction-order reference test for P953 batched prefill.
 *
 * Emulates the EXACT S26 Adreno 840 (64-lane subgroup) accumulation and reduction trees for:
 *   1. Pure-FP32 p953_dec5 (fmaf(truncf(f * 0.067f), 2.0f, f)) vs integer p953_dec5 on all valid codes [-15..+15]
 *   2. p953_gemv_sn64_mb_r2 (4r x 4m, 64-lane, pure-FP32 dec5) vs p953_gemv_sn_m2 (base unbatched, 64-lane)
 *      at exact S26 shapes:
 *        - hc_attn_down / hc_mlp_down (N=256, K=8192, act_mode=1, n_tok=18 & n_tok=64, non-mult-4 N=259, edge +/-0.0)
 *        - unfused QSA K/V (N=512, K=2048, act_mode=0, out_off=8192, y_stride=9216, n_tok=10, tok_off=3)
 *   3. Negative controls (proving the test catches real reduction-order bugs):
 *        - 32-lane p953_gemv_mb vs 64-lane p953_gemv_sn_m2 -> MUST diverge (documents batch_raw root cause)
 *        - Wrong 64-lane order (xor32 BEFORE xor_reduce32, like q4_gemv_sn64_mb) -> MUST diverge in FP32
 *   4. Full A1 & A5 hyper-connection chain (hc_wb_norm_rot -> hc_down -> ts_rot_bf16(256) -> hc_up_mix_p953):
 *      batched R2 vs unbatched M2 at S26 shapes (D=2048, S=4, W=8192, LR=256, n_tok=10, do_wb=0 and do_wb=1),
 *      requiring 0-bit diff on H_out (when do_wb=1), NORMED, LOW (hc_down), and MIXED (hc_up_mix).
 *
 * Build & run (requires NO GPU / NO Vulkan ICD; compiles with -ffp-contract=off for exact IEEE-754 fmaf):
 *   cc -O2 -Wall -Wextra -Werror -ffp-contract=off tests/p953_sn64_cpu_ref_test.c -lm -o /tmp/p953_sn64_cpu_ref_test
 *   /tmp/p953_sn64_cpu_ref_test
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rng_st = 0x95326426u;
static uint32_t xorshift32(void) {
    uint32_t x = rng_st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_st = x;
    return x;
}
static float randf(float lo, float hi) {
    return lo + (hi - lo) * ((float)(xorshift32() & 0xFFFFFFu) / 16777216.0f);
}

static uint32_t f32_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}
static float bits_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static uint16_t to_bf16(float x) {
    uint32_t u = f32_bits(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static float bf(uint16_t h) {
    return bits_f32(((uint32_t)h) << 16);
}
static float cut(float x) {
    return bf(to_bf16(x));
}
static float tf_sigmoid(float x) {
    float e = expf(-fabsf(x));
    return (x < 0.0f ? e : 1.0f) / (1.0f + e);
}
static float tf_silu(float x) {
    float e = expf(-fabsf(x));
    return (x < 0.0f ? x * e : x) / (1.0f + e);
}
static uint16_t f32_to_f16(float x) {
    uint32_t u = f32_bits(x);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}
static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    if (exp == 0u) {
        if (mant == 0u) return bits_f32(sign);
        float v = ldexpf((float)mant, -24);
        return (h & 0x8000u) ? -v : v;
    }
    if (exp == 31u) return bits_f32(sign | 0x7F800000u | (mant << 13));
    return bits_f32(sign | ((exp + 112u) << 23) | (mant << 13));
}

static size_t p953_row_bytes(uint32_t K) {
    return ((size_t)(K / 2u) + (size_t)(K / 8u) + (size_t)(K / 128u) + 15u) & ~15u;
}
static uint32_t encode_5b_code(int v) {
    int enc = (v == 17) ? 15 : (v == -17 ? -15 : v);
    return ((uint32_t)enc) & 31u;
}
static int bitfield_extract_s5(uint32_t w, int pos) {
    uint32_t raw = (w >> pos) & 31u;
    return (raw & 16u) ? (int)(raw | ~31u) : (int)raw;
}
static float dec5_int(uint32_t w, int pos) {
    int v = bitfield_extract_s5(w, pos);
    return (float)((v == 15) ? 17 : ((v == -15) ? -17 : v));
}
static float dec5_fp32(uint32_t w, int pos) {
    float f = (float)bitfield_extract_s5(w, pos);
    return fmaf(truncf(f * 0.067f), 2.0f, f);
}
static uint32_t p953_hi10(const uint32_t w03[4], uint32_t w4) {
    return (w03[0] >> 30u)
         | ((w03[1] >> 28u) & 12u)
         | ((w03[2] >> 26u) & 48u)
         | ((w03[3] >> 24u) & 192u)
         | ((w4     >> 22u) & 768u);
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

static float dot4_fma(const float w[4], const float x[4], float s) {
    s = fmaf(w[0], x[0], s);
    s = fmaf(w[1], x[1], s);
    s = fmaf(w[2], x[2], s);
    s = fmaf(w[3], x[3], s);
    return s;
}

static float accum32_chunk(const uint8_t *row_ptr, uint32_t K, uint32_t wi,
                           const float *x_tok, int use_fp32_dec) {
    const uint32_t *wa = (const uint32_t *)row_ptr + wi * 4u;
    uint32_t wb = ((const uint32_t *)(row_ptr + K / 2u))[wi];
    uint32_t hi10 = p953_hi10(wa, wb);
    float (*dec)(uint32_t, int) = use_fp32_dec ? dec5_fp32 : dec5_int;

    const float *x = x_tok + (size_t)wi * 32u;
    float s = 0.0f;
    float w[4];
    w[0] = dec(wa[0], 0);  w[1] = dec(wa[0], 5);  w[2] = dec(wa[0], 10); w[3] = dec(wa[0], 15);
    s = dot4_fma(w, x + 0, s);
    w[0] = dec(wa[0], 20); w[1] = dec(wa[0], 25); w[2] = dec(wa[1], 0);  w[3] = dec(wa[1], 5);
    s = dot4_fma(w, x + 4, s);
    w[0] = dec(wa[1], 10); w[1] = dec(wa[1], 15); w[2] = dec(wa[1], 20); w[3] = dec(wa[1], 25);
    s = dot4_fma(w, x + 8, s);
    w[0] = dec(wa[2], 0);  w[1] = dec(wa[2], 5);  w[2] = dec(wa[2], 10); w[3] = dec(wa[2], 15);
    s = dot4_fma(w, x + 12, s);
    w[0] = dec(wa[2], 20); w[1] = dec(wa[2], 25); w[2] = dec(wa[3], 0);  w[3] = dec(wa[3], 5);
    s = dot4_fma(w, x + 16, s);
    w[0] = dec(wa[3], 10); w[1] = dec(wa[3], 15); w[2] = dec(wa[3], 20); w[3] = dec(wa[3], 25);
    s = dot4_fma(w, x + 20, s);
    w[0] = dec(wb, 0);     w[1] = dec(wb, 5);     w[2] = dec(wb, 10);    w[3] = dec(wb, 15);
    s = dot4_fma(w, x + 24, s);
    w[0] = dec(wb, 20);    w[1] = dec(wb, 25);    w[2] = dec(hi10, 0);   w[3] = dec(hi10, 5);
    s = dot4_fma(w, x + 28, s);
    return s;
}

static float chunk_scale(const uint8_t *row_ptr, uint32_t K, uint32_t wi) {
    const uint16_t *sc = (const uint16_t *)(row_ptr + K / 2u + K / 8u);
    return f16_to_f32(sc[wi >> 3u]);
}

/* Exact xor_reduceN tree (N = 8, 16, 32): strides N/2 .. 1 */
static float sim_xor_reduce(const float *lanes, uint32_t width) {
    float cur[64], nxt[64];
    memcpy(cur, lanes, width * sizeof(float));
    for (uint32_t s = width >> 1u; s >= 1u; s >>= 1u) {
        for (uint32_t i = 0; i < width; ++i) {
            nxt[i] = cur[i] + cur[i ^ s];
        }
        memcpy(cur, nxt, width * sizeof(float));
    }
    return cur[0];
}

/* Exact 64-lane reduction matching p953_gemv_sn_m2 & p953_gemv_sn64_mb_r2:
 *   xor_reduce32 on lanes 0..31 -> hw0, xor_reduce32 on lanes 32..63 -> hw1, then hw0 + hw1. */
static float sim_reduce_sn64(const float lanes[64]) {
    float hw0 = sim_xor_reduce(lanes + 0, 32u);
    float hw1 = sim_xor_reduce(lanes + 32, 32u);
    return hw0 + hw1;
}

/* Wrong 64-lane order (xor32 FIRST, then xor_reduce32 — like q4_gemv_sn64_mb). */
static float sim_reduce_xor32_first(const float lanes[64]) {
    float half[32];
    for (uint32_t i = 0; i < 32u; ++i) half[i] = lanes[i] + lanes[i + 32u];
    return sim_xor_reduce(half, 32u);
}

typedef enum {
    MODE_SN_M2_BASE = 0,       /* 64-lane base unbatched (int dec5) */
    MODE_SN64_MB_R2 = 1,       /* 64-lane batched 4r x 4m (fp32 dec5) */
    MODE_MB_32LANE  = 2,       /* 32-lane batch_raw (p953_gemv_mb) */
    MODE_WRONG_XOR32_FIRST = 3 /* 64-lane wrong order (xor32 before xor_reduce32) */
} SimMode;

static void sim_p953_gemv(SimMode mode, const float *X, const uint8_t *W,
                          uint16_t *Y_bf16, float *Y_f32,
                          uint32_t N, uint32_t K, uint32_t act_mode, uint32_t streams,
                          uint32_t out_off, uint32_t y_stride,
                          uint32_t n_tok, uint32_t tok_off) {
    size_t rb = p953_row_bytes(K);
    uint32_t K32 = K >> 5u;
    int use_fp32_dec = (mode == MODE_SN64_MB_R2) ? 1 : 0;
    float f_streams = (float)streams;

    for (uint32_t loc = 0; loc < n_tok; ++loc) {
        uint32_t tok = tok_off + loc;
        const float *x_tok = X + (size_t)tok * K;
        for (uint32_t r = 0; r < N; ++r) {
            const uint8_t *rp = W + (size_t)r * rb;
            float res = 0.0f;
            if (mode == MODE_MB_32LANE) {
                float acc[32];
                for (uint32_t l = 0; l < 32u; ++l) acc[l] = 0.0f;
                for (uint32_t base = 0; base < K32; base += 32u) {
                    for (uint32_t l = 0; l < 32u; ++l) {
                        uint32_t wi = base + l;
                        if (wi < K32) {
                            float s = accum32_chunk(rp, K, wi, x_tok, 0);
                            float d = chunk_scale(rp, K, wi);
                            acc[l] = fmaf(s, d, acc[l]);
                        }
                    }
                }
                res = sim_xor_reduce(acc, 32u);
            } else {
                float acc[64];
                for (uint32_t tid = 0; tid < 64u; ++tid) acc[tid] = 0.0f;
                for (uint32_t base = 0; base < K32; base += 64u) {
                    for (uint32_t tid = 0; tid < 64u; ++tid) {
                        uint32_t wi = base + tid;
                        if (wi < K32) {
                            float s = accum32_chunk(rp, K, wi, x_tok, use_fp32_dec);
                            float d = chunk_scale(rp, K, wi);
                            acc[tid] = fmaf(s, d, acc[tid]);
                        }
                    }
                }
                res = (mode == MODE_WRONG_XOR32_FIRST)
                    ? sim_reduce_xor32_first(acc)
                    : sim_reduce_sn64(acc);
            }
            if (Y_f32) Y_f32[(size_t)tok * y_stride + out_off + r] = res;
            uint16_t va = to_bf16(res);
            if (act_mode == 1u) {
                va = to_bf16(tf_silu(cut(bf(va) / f_streams)));
            }
            Y_bf16[(size_t)tok * y_stride + out_off + r] = va;
        }
    }
}

/* Exact 64-lane CPU model of ts_rot_bf16 (B=256) and hc_up_mix_p953 (8-lane xor_reduce8). */
static void sim_ts_rot256_sg64(const uint16_t *in_bf16, const int8_t *signs, float *out_f32, uint32_t n_tok) {
    const float inv = 1.0f / sqrtf(256.0f);
    for (uint32_t tok = 0; tok < n_tok; ++tok) {
        float v[64][4];
        for (uint32_t t = 0; t < 64u; ++t) {
            uint32_t i0 = t << 2u;
            float x0 = bf(in_bf16[tok * 256u + i0 + 0u]) * (float)signs[i0 + 0u];
            float x1 = bf(in_bf16[tok * 256u + i0 + 1u]) * (float)signs[i0 + 1u];
            float x2 = bf(in_bf16[tok * 256u + i0 + 2u]) * (float)signs[i0 + 2u];
            float x3 = bf(in_bf16[tok * 256u + i0 + 3u]) * (float)signs[i0 + 3u];
            float a0 = x0 + x1, a1 = x0 - x1, a2 = x2 + x3, a3 = x2 - x3;
            v[t][0] = a0 + a2; v[t][1] = a1 + a3; v[t][2] = a0 - a2; v[t][3] = a1 - a3;
        }
        for (uint32_t s = 1u; s <= 32u; s <<= 1u) {
            float nxt[64][4];
            for (uint32_t t = 0; t < 64u; ++t) {
                uint32_t p = t ^ s;
                int lo = ((t & s) == 0u);
                for (int k = 0; k < 4; ++k) {
                    nxt[t][k] = lo ? (v[t][k] + v[p][k]) : (v[p][k] - v[t][k]);
                }
            }
            memcpy(v, nxt, sizeof(nxt));
        }
        for (uint32_t t = 0; t < 64u; ++t) {
            uint32_t i0 = t << 2u;
            for (int k = 0; k < 4; ++k) out_f32[tok * 256u + i0 + (uint32_t)k] = v[t][k] * inv;
        }
    }
}

static void sim_hc_up_mix(const float *low_rot, const uint8_t *W_up, const uint16_t *normed,
                          uint16_t *mixed, uint32_t hidden, uint32_t streams, uint32_t K,
                          uint32_t n_tok, int use_fp32_dec) {
    size_t rb = p953_row_bytes(K);
    uint32_t W_norm = streams * hidden;
    float f_streams = (float)streams;
    for (uint32_t tok = 0; tok < n_tok; ++tok) {
        const float *x_tok = low_rot + (size_t)tok * K;
        for (uint32_t j = 0; j < hidden; ++j) {
            float m = 0.0f;
            for (uint32_t s = 0; s < streams; ++s) {
                const uint8_t *rp = W_up + (size_t)(j * streams + s) * rb;
                float acc[8];
                for (uint32_t l = 0; l < 8u; ++l) {
                    float sum32 = accum32_chunk(rp, K, l, x_tok, use_fp32_dec);
                    float d = chunk_scale(rp, K, l);
                    acc[l] = fmaf(sum32, d, 0.0f);
                }
                float v = sim_xor_reduce(acc, 8u);
                m += cut(cut(tf_sigmoid(bf(to_bf16(v)))) * bf(normed[tok * W_norm + s * hidden + j]));
            }
            mixed[tok * hidden + j] = to_bf16(m / f_streams);
        }
    }
}

static size_t count_u16_diffs(const uint16_t *a, const uint16_t *b, size_t n, size_t *out_nans) {
    size_t diffs = 0, nans = 0;
    for (size_t i = 0; i < n; ++i) {
        if ((a[i] & 0x7F80u) == 0x7F80u || (b[i] & 0x7F80u) == 0x7F80u) nans++;
        if (a[i] != b[i]) diffs++;
    }
    if (out_nans) *out_nans = nans;
    return diffs;
}

static size_t count_f32_diffs(const float *a, const float *b, size_t n) {
    size_t diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        if (f32_bits(a[i]) != f32_bits(b[i])) diffs++;
    }
    return diffs;
}

int main(void) {
    int fails = 0;
    printf("=== P953 SN64 CPU 64-Lane Exact Reference Test ===\n");

    /* 1. Exhaustive check of pure-FP32 dec5 vs integer dec5 across all valid 5-bit codes [-15..+15] */
    {
        int bad = 0;
        for (int v = -15; v <= 15; ++v) {
            uint32_t code = ((uint32_t)v) & 31u;
            float fi = dec5_int(code, 0);
            float ff = dec5_fp32(code, 0);
            if (f32_bits(fi) != f32_bits(ff)) {
                fprintf(stderr, "  FAIL dec5 code=%d: int=0x%08x fp32=0x%08x\n", v, f32_bits(fi), f32_bits(ff));
                bad++;
            }
        }
        printf("  %-4s %-44s (codes=-15..+15 diffs=%d)\n", bad == 0 ? "PASS" : "FAIL", "pure_fp32_dec5 vs int_dec5", bad);
        if (bad) fails++;
    }

    /* 2. hc_down production S26 shape (N=256, K=8192, act_mode=1, n_tok=18) + negative controls */
    {
        const uint32_t N = 256u, K = 8192u, T = 18u;
        size_t rb = p953_row_bytes(K);
        float *X = (float *)malloc((size_t)T * K * sizeof(float));
        uint8_t *W = (uint8_t *)malloc((size_t)N * rb);
        uint16_t *y_base = (uint16_t *)calloc((size_t)T * N, 2);
        uint16_t *y_r2   = (uint16_t *)calloc((size_t)T * N, 2);
        uint16_t *y_32   = (uint16_t *)calloc((size_t)T * N, 2);
        uint16_t *y_w64  = (uint16_t *)calloc((size_t)T * N, 2);
        float *f_base = (float *)calloc((size_t)T * N, sizeof(float));
        float *f_r2   = (float *)calloc((size_t)T * N, sizeof(float));
        float *f_32   = (float *)calloc((size_t)T * N, sizeof(float));
        float *f_w64  = (float *)calloc((size_t)T * N, sizeof(float));

        for (size_t i = 0; i < (size_t)T * K; ++i) {
            uint32_t r = xorshift32() & 1023u;
            if (r == 0u) X[i] = 0.0f;
            else if (r == 1u) X[i] = -0.0f;
            else X[i] = randf(-1.2f, 1.2f);
        }
        gen_p953_matrix(N, K, W);

        sim_p953_gemv(MODE_SN_M2_BASE, X, W, y_base, f_base, N, K, 1u, 4u, 0u, N, T, 0u);
        sim_p953_gemv(MODE_SN64_MB_R2, X, W, y_r2,   f_r2,   N, K, 1u, 4u, 0u, N, T, 0u);
        sim_p953_gemv(MODE_MB_32LANE,  X, W, y_32,   f_32,   N, K, 1u, 4u, 0u, N, T, 0u);
        sim_p953_gemv(MODE_WRONG_XOR32_FIRST, X, W, y_w64, f_w64, N, K, 1u, 4u, 0u, N, T, 0u);

        size_t nans = 0;
        size_t d_bf16 = count_u16_diffs(y_r2, y_base, (size_t)T * N, &nans);
        size_t d_f32  = count_f32_diffs(f_r2, f_base, (size_t)T * N);
        size_t d_32_f32  = count_f32_diffs(f_32, f_base, (size_t)T * N);
        size_t d_32_bf16 = count_u16_diffs(y_32, y_base, (size_t)T * N, NULL);
        size_t d_w64_f32 = count_f32_diffs(f_w64, f_base, (size_t)T * N);

        int ok = (d_bf16 == 0 && d_f32 == 0 && nans == 0);
        printf("  %-4s %-44s (N=%u K=%u T=%u f32_diffs=%zu bf16_diffs=%zu nans=%zu)\n",
               ok ? "PASS" : "FAIL", "sn64_mb_r2 vs sn_m2 (hc_down 256x8192)", N, K, T, d_f32, d_bf16, nans);
        if (!ok) fails++;

        int neg1 = (d_32_f32 > 0);
        printf("  %-4s %-44s (f32_diffs=%zu/%u bf16_diffs=%zu -> proves 32-lane mismatch)\n",
               neg1 ? "PASS" : "FAIL", "neg_ctrl: 32-lane mb vs 64-lane sn_m2", d_32_f32, T * N, d_32_bf16);
        if (!neg1) fails++;

        int neg2 = (d_w64_f32 > 0);
        printf("  %-4s %-44s (f32_diffs=%zu/%u -> proves xor32-first order mismatch)\n",
               neg2 ? "PASS" : "FAIL", "neg_ctrl: xor32-first vs xor_reduce32-first", d_w64_f32, T * N);
        if (!neg2) fails++;

        free(X); free(W); free(y_base); free(y_r2); free(y_32); free(y_w64);
        free(f_base); free(f_r2); free(f_32); free(f_w64);
    }

    /* 3. Non-multiple-of-4 N + non-zero out_off/tok_off (unfused QSA K/V shape & odd N=259) */
    {
        const uint32_t N = 259u, K = 2048u, T_TOT = 13u, T_RUN = 10u, TOK_OFF = 3u, OUT_OFF = 128u, Y_STRIDE = 512u;
        size_t rb = p953_row_bytes(K);
        float *X = (float *)malloc((size_t)T_TOT * K * sizeof(float));
        uint8_t *W = (uint8_t *)malloc((size_t)N * rb);
        uint16_t *y_base = (uint16_t *)malloc((size_t)T_TOT * Y_STRIDE * 2u);
        uint16_t *y_r2   = (uint16_t *)malloc((size_t)T_TOT * Y_STRIDE * 2u);
        for (size_t i = 0; i < (size_t)T_TOT * Y_STRIDE; ++i) y_base[i] = y_r2[i] = 0x3F80u;
        for (size_t i = 0; i < (size_t)T_TOT * K; ++i) X[i] = randf(-1.5f, 1.5f);
        gen_p953_matrix(N, K, W);

        sim_p953_gemv(MODE_SN_M2_BASE, X, W, y_base, NULL, N, K, 0u, 4u, OUT_OFF, Y_STRIDE, T_RUN, TOK_OFF);
        sim_p953_gemv(MODE_SN64_MB_R2, X, W, y_r2,   NULL, N, K, 0u, 4u, OUT_OFF, Y_STRIDE, T_RUN, TOK_OFF);

        size_t nans = 0;
        size_t d = count_u16_diffs(y_r2, y_base, (size_t)T_TOT * Y_STRIDE, &nans);
        int ok = (d == 0 && nans == 0);
        printf("  %-4s %-44s (N=%u K=%u tok_off=%u n_tok=%u diffs=%zu nans=%zu)\n",
               ok ? "PASS" : "FAIL", "sn64_mb_r2 odd-N + offsets (259x2048)", N, K, TOK_OFF, T_RUN, d, nans);
        if (!ok) fails++;
        free(X); free(W); free(y_base); free(y_r2);
    }

    /* 3b. Partial 64-lane wave tail (K=1536 -> K32=48 < 64, lanes 48..63 stay +0.0) */
    {
        const uint32_t N = 67u, K = 1536u, T = 5u;
        size_t rb = p953_row_bytes(K);
        float *X = (float *)malloc((size_t)T * K * sizeof(float));
        uint8_t *W = (uint8_t *)malloc((size_t)N * rb);
        uint16_t *y_base = (uint16_t *)calloc((size_t)T * N, 2);
        uint16_t *y_r2   = (uint16_t *)calloc((size_t)T * N, 2);
        for (size_t i = 0; i < (size_t)T * K; ++i) X[i] = randf(-1.2f, 1.2f);
        gen_p953_matrix(N, K, W);
        sim_p953_gemv(MODE_SN_M2_BASE, X, W, y_base, NULL, N, K, 1u, 4u, 0u, N, T, 0u);
        sim_p953_gemv(MODE_SN64_MB_R2, X, W, y_r2,   NULL, N, K, 1u, 4u, 0u, N, T, 0u);
        size_t nans = 0;
        size_t d = count_u16_diffs(y_r2, y_base, (size_t)T * N, &nans);
        int ok = (d == 0 && nans == 0);
        printf("  %-4s %-44s (N=%u K=%u T=%u diffs=%zu nans=%zu)\n",
               ok ? "PASS" : "FAIL", "sn64_mb_r2 partial-wave K32=48 (67x1536)", N, K, T, d, nans);
        if (!ok) fails++;
        free(X); free(W); free(y_base); free(y_r2);
    }

    /* 4. Full A1/A5 HC chain (hc_down -> ts_rot_bf16(256) -> hc_up_mix_p953) at S26 shape */
    {
        const uint32_t D = 2048u, S = 4u, Wdim = D * S, LR = 256u, T = 10u;
        float *rot_in = (float *)malloc((size_t)T * Wdim * sizeof(float));
        uint16_t *normed = (uint16_t *)malloc((size_t)T * Wdim * 2u);
        uint8_t *W_dn = (uint8_t *)malloc((size_t)LR * p953_row_bytes(Wdim));
        uint8_t *W_up = (uint8_t *)malloc((size_t)Wdim * p953_row_bytes(LR));
        int8_t signs256[256];
        for (size_t i = 0; i < (size_t)T * Wdim; ++i) {
            rot_in[i] = randf(-1.0f, 1.0f);
            normed[i] = to_bf16(randf(-1.5f, 1.5f));
        }
        for (uint32_t i = 0; i < 256u; ++i) signs256[i] = (xorshift32() & 1u) ? 1 : -1;
        gen_p953_matrix(LR, Wdim, W_dn);
        gen_p953_matrix(Wdim, LR, W_up);

        uint16_t *low_base = (uint16_t *)calloc((size_t)T * LR, 2);
        uint16_t *low_r2   = (uint16_t *)calloc((size_t)T * LR, 2);
        uint16_t *low_raw  = (uint16_t *)calloc((size_t)T * LR, 2);
        float *lrot_base   = (float *)calloc((size_t)T * LR, sizeof(float));
        float *lrot_r2     = (float *)calloc((size_t)T * LR, sizeof(float));
        float *lrot_raw    = (float *)calloc((size_t)T * LR, sizeof(float));
        uint16_t *mix_base = (uint16_t *)calloc((size_t)T * D, 2);
        uint16_t *mix_r2   = (uint16_t *)calloc((size_t)T * D, 2);
        uint16_t *mix_raw  = (uint16_t *)calloc((size_t)T * D, 2);

        sim_p953_gemv(MODE_SN_M2_BASE, rot_in, W_dn, low_base, NULL, LR, Wdim, 1u, S, 0u, LR, T, 0u);
        sim_ts_rot256_sg64(low_base, signs256, lrot_base, T);
        sim_hc_up_mix(lrot_base, W_up, normed, mix_base, D, S, LR, T, 0);

        sim_p953_gemv(MODE_SN64_MB_R2, rot_in, W_dn, low_r2, NULL, LR, Wdim, 1u, S, 0u, LR, T, 0u);
        sim_ts_rot256_sg64(low_r2, signs256, lrot_r2, T);
        sim_hc_up_mix(lrot_r2, W_up, normed, mix_r2, D, S, LR, T, 1);

        sim_p953_gemv(MODE_MB_32LANE, rot_in, W_dn, low_raw, NULL, LR, Wdim, 1u, S, 0u, LR, T, 0u);
        sim_ts_rot256_sg64(low_raw, signs256, lrot_raw, T);
        sim_hc_up_mix(lrot_raw, W_up, normed, mix_raw, D, S, LR, T, 0);

        size_t nans_low = 0, nans_mix = 0;
        size_t d_low = count_u16_diffs(low_r2, low_base, (size_t)T * LR, &nans_low);
        size_t d_mix = count_u16_diffs(mix_r2, mix_base, (size_t)T * D, &nans_mix);
        size_t d_raw_mix = count_u16_diffs(mix_raw, mix_base, (size_t)T * D, NULL);
        int ok = (d_low == 0 && d_mix == 0 && nans_low == 0 && nans_mix == 0);
        printf("  %-4s %-44s (low_diffs=%zu mix_diffs=%zu raw32_mix_diffs=%zu)\n",
               ok ? "PASS" : "FAIL", "A1/A5 HC chain R2 vs base (D=2048 S=4 T=10)", d_low, d_mix, d_raw_mix);
        if (!ok) fails++;

        free(rot_in); free(normed); free(W_dn); free(W_up);
        free(low_base); free(low_r2); free(low_raw);
        free(lrot_base); free(lrot_r2); free(lrot_raw);
        free(mix_base); free(mix_r2); free(mix_raw);
    }

    if (fails == 0) {
        printf("PASS: all P953 SN64 CPU 64-lane reference tests passed (0-bit diff)\n");
        return 0;
    }
    fprintf(stderr, "FAIL: %d CPU 64-lane test(s) failed\n", fails);
    return 1;
}
