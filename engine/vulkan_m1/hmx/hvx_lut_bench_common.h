/*
 * Shared layout constants, ptq1_0 plane-1 codec, weight packers, and exact host
 * reference simulators for the Hexagon HVX vlut32 vs Q4-HMX microbenchmark.
 *
 * Pure C11 with no platform-specific dependencies so both the Hexagon DSP skeleton
 * (when compiled with -DHVX_LUT_BENCH_DSP_ONLY) and the ARM64/x86_64 host binary
 * share identical tile sizes and bit-exact packing conventions.
 */

#ifndef TF_HVX_LUT_BENCH_COMMON_H
#define TF_HVX_LUT_BENCH_COMMON_H

#include <stdint.h>
#include <stddef.h>

/* ---- Shared geometric & format constants ---- */

#define HLB_HMX_TILE_M       32U
#define HLB_HMX_TILE_N       64U
#define HLB_K_TILE           512U
#define HLB_PTQ1_QK          128U
#define HLB_PTQ1_BLOCK_BYTES 28U

/* Method (a): Q4 crouton HMX tile [512_K x 64_N] = 20,480 B (5.00 bpw) */
#define HLB_Q4_TILE_BYTES    20480U

/*
 * Method (b): vlut32 3-trit -> FP16 HMX tile [512_K x 64_N]
 * 2 halves (32 N-cols each) x 4 K-groups (128 K each) x (1 scale vec + 11 code vecs) x 128 B
 * = 2 x 4 x 12 x 128 = 12,288 B (3.00 bpw, 40% fewer bytes than Q4).
 */
#define HLB_T3_FP16_GROUP_VECS   12U
#define HLB_T3_FP16_GROUP_BYTES  (HLB_T3_FP16_GROUP_VECS * 128U)   /* 1,536 B */
#define HLB_T3_FP16_TILE_BYTES   (2U * 4U * HLB_T3_FP16_GROUP_BYTES) /* 12,288 B */

/*
 * Method (b2): vlut32 3-trit -> INT8 VTCM tile -> HVX vrmpy [128_K x 32_N]
 * 1 FP32 scale vec (32 floats = 128 B) + 11 code vecs (11 x 128 = 1,408 B)
 * = 12 x 128 = 1,536 B per 32x128 block (3.00 bpw).
 */
#define HLB_T3_INT8_N_TILE       32U
#define HLB_T3_INT8_BLK_VECS     12U
#define HLB_T3_INT8_BLK_BYTES    (HLB_T3_INT8_BLK_VECS * 128U) /* 1,536 B */

/*
 * Method (c): HVX-only T-MAN-style vlut32 LUT GEMV [128_K x 128_N]
 * 4 FP32 scale vecs (128 floats = 512 B) + 43 3-trit code vecs (43 x 128 = 5,504 B)
 * = 47 x 128 = 6,016 B per 128x128 tile (2.9375 bpw).
 *
 * INT16 accumulator safety bound:
 *   Per-128 activation quantization enforces |q_x| <= 127 strictly (never -128).
 *   For K_acc = 128 weights per ptq1_0 block: |acc| <= 128 * 127 = 16,256 <= 32,767.
 *   General bound without overflow: |q_x| <= 127 and K_acc <= 256 -> 256 * 127 = 32,512 <= 32,767.
 *   (Allowing q_x = -128 at K_acc = 256 yields 32,768 > INT16_MAX and overflows.)
 */
#define HLB_LUT_N_TILE           128U
#define HLB_LUT_GROUPS_PER_128   43U
#define HLB_LUT_BLK_VECS         (4U + HLB_LUT_GROUPS_PER_128) /* 47 vecs */
#define HLB_LUT_BLK_BYTES        (HLB_LUT_BLK_VECS * 128U)     /* 6,016 B */
#define HLB_INT16_ACT_MAX        127
#define HLB_INT16_K_BOUND        256U

/* Hardware self-test bitmask returned by open_session() */
#define HLB_SELFTEST_VLUT32      (1U << 0)
#define HLB_SELFTEST_VSHUFF_I16  (1U << 1)
#define HLB_SELFTEST_FP16_VMUX   (1U << 2)
#define HLB_SELFTEST_SF_TO_HF    (1U << 3)
#define HLB_SELFTEST_VRMPY       (1U << 4)
#define HLB_SELFTEST_UPCYCLE     (1U << 5)
#define HLB_SELFTEST_ALL_MASK    0x3FU

/* FastRPC method IDs matching hvx_lut_bench.idl */
#define HLB_METHOD_OPEN_SESSION         0U
#define HLB_METHOD_BENCH_Q4_HMX         1U
#define HLB_METHOD_BENCH_VLUT32_FP16    2U
#define HLB_METHOD_BENCH_VLUT32_INT8    3U
#define HLB_METHOD_BENCH_HVX_LUT_GEMV   4U
#define HLB_METHOD_CLOSE_SESSION        5U

/* 3-trit encoding: t0, t1, t2 in {-1, 0, +1} -> code in [0..26] (27 <= 32 for vlut32). */
static inline uint8_t hlb_encode_3trits(int8_t t0, int8_t t1, int8_t t2) {
    return (uint8_t)((t0 + 1) + 3 * (t1 + 1) + 9 * (t2 + 1));
}

static inline void hlb_decode_3trits(uint8_t code, int8_t *t0, int8_t *t1, int8_t *t2) {
    uint32_t c = code % 27U;
    uint32_t d0 = c % 3U; c /= 3U;
    uint32_t d1 = c % 3U; c /= 3U;
    uint32_t d2 = c;
    *t0 = (int8_t)((int)d0 - 1);
    *t1 = (int8_t)((int)d1 - 1);
    *t2 = (int8_t)((int)d2 - 1);
}

/* Pure bit-exact IEEE-754 binary16 -> binary32 (no libm / no __extendhfsf2 libcall). */
static inline float hlb_fp16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000U)) << 16;
    uint32_t e = (h >> 10) & 0x1FU;
    uint32_t m = h & 0x03FFU;
    uint32_t u;
    if (e == 0U) {
        if (m == 0U) {
            u = s;
        } else {
            e = 127U - 14U;
            while ((m & 0x0400U) == 0U) {
                m <<= 1;
                e--;
            }
            m &= 0x03FFU;
            u = s | (e << 23) | (m << 13);
        }
    } else if (e == 31U) {
        u = s | 0x7F800000U | (m << 13);
    } else {
        u = s | ((e + 112U) << 23) | (m << 13);
    }
    union { float f; uint32_t u; } cv;
    cv.u = u;
    return cv.f;
}

/* Pure bit-exact IEEE-754 binary32 -> binary16 round-to-nearest-even (no libcall). */
static inline uint16_t hlb_f32_to_fp16(float f) {
    union { float f; uint32_t u; } cv;
    cv.f = f;
    uint32_t u = cv.u;
    uint32_t sign = (u >> 16) & 0x8000U;
    uint32_t abs_u = u & 0x7FFFFFFFU;
    if (abs_u >= 0x47800000U) {
        /* Inf, NaN, or overflow -> clamp/preserve Inf/NaN */
        if (abs_u > 0x7F800000U) {
            return (uint16_t)(sign | 0x7E00U | ((abs_u >> 13) & 0x01FFU));
        }
        return (uint16_t)(sign | 0x7C00U);
    }
    if (abs_u < 0x38800000U) {
        /* Subnormal or zero in fp16 */
        if (abs_u < 0x33000000U) {
            return (uint16_t)sign;
        }
        uint32_t exp = abs_u >> 23;
        uint32_t mant = (abs_u & 0x007FFFFFU) | 0x00800000U;
        uint32_t shift = 113U - exp; /* in [1..11] */
        uint32_t half_lsb = 1U << (shift + 12U);
        uint32_t lsb = (mant >> (shift + 13U)) & 1U;
        uint32_t rounded = (mant + half_lsb - 1U + lsb) >> (shift + 13U);
        return (uint16_t)(sign | rounded);
    }
    uint32_t exp = ((abs_u >> 23) - 112U) << 10;
    uint32_t mant = abs_u & 0x007FFFFFU;
    uint32_t round_bias = 0x0FFFU + ((mant >> 13) & 1U);
    uint32_t h_mag = exp + ((mant + round_bias) >> 13);
    if (h_mag >= 0x7C00U) h_mag = 0x7C00U;
    return (uint16_t)(sign | h_mag);
}

/* Division-free reciprocal 1/a for positive finite a (3 Newton-Raphson steps -> full FP32 precision). */
static inline float hlb_fast_rcp_pos(float a) {
    union { float f; uint32_t u; } x;
    x.f = a;
    x.u = 0x7EF311C3U - x.u;
    float r = x.f;
    r = r * (2.0f - a * r);
    r = r * (2.0f - a * r);
    r = r * (2.0f - a * r);
    return r;
}

/* Byte-size calculators shared between host and DSP */
static inline size_t hlb_q4_bytes(uint32_t N, uint32_t K) {
    if ((N & 63U) != 0U || (K % HLB_K_TILE) != 0U) return 0U;
    return (size_t)(N / 64U) * (size_t)(K / HLB_K_TILE) * HLB_Q4_TILE_BYTES;
}

static inline size_t hlb_t3_fp16_bytes(uint32_t N, uint32_t K) {
    if ((N & 63U) != 0U || (K % HLB_K_TILE) != 0U) return 0U;
    return (size_t)(N / 64U) * (size_t)(K / HLB_K_TILE) * HLB_T3_FP16_TILE_BYTES;
}

static inline size_t hlb_t3_int8_bytes(uint32_t N, uint32_t K) {
    if ((N & 31U) != 0U || (K & 127U) != 0U) return 0U;
    return (size_t)(N / HLB_T3_INT8_N_TILE) * (size_t)(K / HLB_PTQ1_QK) * HLB_T3_INT8_BLK_BYTES;
}

static inline size_t hlb_lut_gemv_bytes(uint32_t N, uint32_t K) {
    if ((N & 127U) != 0U || (K & 127U) != 0U) return 0U;
    return (size_t)(N / HLB_LUT_N_TILE) * (size_t)(K / HLB_PTQ1_QK) * HLB_LUT_BLK_BYTES;
}

/*
 * Build the 3 static 128-byte HVX vlut32 tables for decoding 3-trit codes c in [0..26]
 * into signed int8 trits {-1, 0, +1}.
 *
 * Hexagon HVX 128B vlut32 (V6_vlutvvbi) table layout:
 *   A 128-byte vector holds four 32-entry byte tables selected by match = Iu3 & 3:
 *     match 0 (idx 0..31):   tbl[2*slot + 0]       (even bytes 0..62)
 *     match 1 (idx 32..63):  tbl[64 + 2*slot + 0]  (even bytes 64..126)
 *     match 2 (idx 64..95):  tbl[2*slot + 1]       (odd bytes  1..63)
 *     match 3 (idx 96..127): tbl[64 + 2*slot + 1]  (odd bytes  65..127)
 *   All 3-trit codes live in [0..26] (upper 3 bits == 0, match_id == 0), so entry k
 *   lives at even byte 2*k (and unused bytes are zeroed).
 */
static inline void hlb_build_3trit_vlut32_tables(uint8_t lut0[128], uint8_t lut1[128], uint8_t lut2[128]) {
    for (uint32_t i = 0U; i < 128U; i++) {
        lut0[i] = 0U;
        lut1[i] = 0U;
        lut2[i] = 0U;
    }
    for (uint32_t k = 0U; k < 27U; k++) {
        int8_t t0, t1, t2;
        hlb_decode_3trits((uint8_t)k, &t0, &t1, &t2);
        lut0[2U * k] = (uint8_t)t0;
        lut1[2U * k] = (uint8_t)t1;
        lut2[2U * k] = (uint8_t)t2;
    }
}

/*
 * Quantize 128 FP16 activations into symmetric INT8 strictly within [-127, +127]
 * (excluding -128 so int16 accumulation is overflow-free up to K=256: 256*127=32,512 <= 32,767).
 * Writes q_out[0..127] and sets q_out[128] = 0 for the virtual 3rd slot of group 42.
 * Returns the FP32 dequantization scale s_x (so x[k] ~= q_out[k] * s_x).
 */
static inline float hlb_quant_act128_sym127(const uint16_t *a_fp16, int8_t q_out[129]) {
    float tmp[128];
    float amax = 0.0f;
    for (uint32_t k = 0U; k < 128U; k++) {
        float v = hlb_fp16_to_f32(a_fp16[k]);
        tmp[k] = v;
        float av = v < 0.0f ? -v : v;
        if (av > amax) amax = av;
    }
    if (amax <= 0.0f) {
        for (uint32_t k = 0U; k < 129U; k++) q_out[k] = 0;
        return 0.0f;
    }
    float inv_s = 127.0f * hlb_fast_rcp_pos(amax);
    float s_x = amax * (1.0f / 127.0f);
    for (uint32_t k = 0U; k < 128U; k++) {
        float scaled = tmp[k] * inv_s;
        int q = (int)(scaled + (scaled >= 0.0f ? 0.5f : -0.5f));
        if (q > HLB_INT16_ACT_MAX) q = HLB_INT16_ACT_MAX;
        if (q < -HLB_INT16_ACT_MAX) q = -HLB_INT16_ACT_MAX;
        q_out[k] = (int8_t)q;
    }
    q_out[128] = 0;
    return s_x;
}

/*
 * Build the split-byte 128-byte HVX vlut32 tables (lut_lo, lut_hi) for a 3-element
 * activation triple (q0, q1, q2) in [-127, +127]^3.
 * For each 3-trit code c in [0..26], P(c) = t0*q0 + t1*q1 + t2*q2 in [-381, +381].
 * Stored as exact 16-bit two's-complement split bytes at even byte offsets 2*c
 * (matching Hexagon HVX 128B V6_vlutvvbi with Iu3 = 0):
 *   lut_lo[2*c] = (uint8_t)(P(c) & 0xFF), lut_hi[2*c] = (uint8_t)((P(c) >> 8) & 0xFF).
 */
static inline void hlb_build_act3_lut(int8_t q0, int8_t q1, int8_t q2, uint8_t lut_lo[128], uint8_t lut_hi[128]) {
    uint16_t *h_lo = (uint16_t *)lut_lo;
    uint16_t *h_hi = (uint16_t *)lut_hi;
    int32_t a0 = (int32_t)q0;
    int32_t a1 = (int32_t)q1;
    int32_t a2 = (int32_t)q2;
    uint32_t idx = 0U;
    for (int t2 = -1; t2 <= 1; t2++) {
        int32_t s2 = t2 * a2;
        for (int t1 = -1; t1 <= 1; t1++) {
            int32_t s12 = s2 + t1 * a1;
            for (int t0 = -1; t0 <= 1; t0++) {
                int32_t p = s12 + t0 * a0;
                uint32_t u = (uint32_t)(uint16_t)(int16_t)p;
                h_lo[idx] = (uint16_t)(u & 0xFFU);
                h_hi[idx] = (uint16_t)((u >> 8) & 0xFFU);
                idx++;
            }
        }
    }
    for (; idx < 64U; idx++) {
        h_lo[idx] = 0U;
        h_hi[idx] = 0U;
    }
}

#ifndef HVX_LUT_BENCH_DSP_ONLY

#include <string.h>

/* ---- Host-side ptq1_0 codec, packers, and exact reference simulators ---- */

static inline uint8_t hlb_pack_trits5(const uint8_t t[5]) {
    uint32_t q = 0U;
    for (int k = 0; k < 5; k++) q = q * 3U + (uint32_t)t[k];
    return (uint8_t)((q * 256U + 242U) / 243U);
}

static inline uint8_t hlb_pack_trits4(const uint8_t t[4]) {
    uint32_t q = 0U;
    for (int k = 0; k < 4; k++) q = q * 3U + (uint32_t)t[k];
    q *= 3U;
    return (uint8_t)((q * 256U + 242U) / 243U);
}

static inline int8_t hlb_unpack_ptq1_trit(uint8_t b, uint8_t pow3) {
    uint8_t shifted = (uint8_t)(b * pow3);
    int xi = (int)(((uint32_t)shifted * 3U) >> 8);
    return (int8_t)(xi - 1);
}

/* Encode 128 trits in {-1, 0, +1} + FP16 scale into a 28-byte ts_ptq1_0 block (matches ts_gears.zig). */
static inline void hlb_encode_ptq1_block(const int8_t trits[128], uint16_t d_fp16, uint8_t blk[28]) {
    for (int m = 0; m < 16; m++) {
        uint8_t t[5];
        for (int n = 0; n < 5; n++) t[n] = (uint8_t)(trits[n * 16 + m] + 1);
        blk[m] = hlb_pack_trits5(t);
    }
    for (int m = 0; m < 8; m++) {
        uint8_t t[5];
        for (int n = 0; n < 5; n++) t[n] = (uint8_t)(trits[80 + n * 8 + m] + 1);
        blk[16 + m] = hlb_pack_trits5(t);
    }
    for (int m = 0; m < 2; m++) {
        uint8_t t[4];
        for (int n = 0; n < 4; n++) t[n] = (uint8_t)(trits[120 + n * 2 + m] + 1);
        blk[24 + m] = hlb_pack_trits4(t);
    }
    blk[26] = (uint8_t)(d_fp16 & 0xFFU);
    blk[27] = (uint8_t)(d_fp16 >> 8);
}

/* Decode one 28-byte ts_ptq1_0 block into 128 signed trits {-1, 0, +1} and FP16 scale d. */
static inline void hlb_decode_ptq1_block(const uint8_t blk[28], int8_t trits_out[128], uint16_t *d_fp16_out) {
    static const uint8_t pow3[5] = { 1U, 3U, 9U, 27U, 81U };
    for (int n = 0; n < 5; n++) {
        for (int m = 0; m < 16; m++) {
            trits_out[n * 16 + m] = hlb_unpack_ptq1_trit(blk[m], pow3[n]);
        }
    }
    for (int n = 0; n < 5; n++) {
        for (int m = 0; m < 8; m++) {
            trits_out[80 + n * 8 + m] = hlb_unpack_ptq1_trit(blk[16 + m], pow3[n]);
        }
    }
    for (int n = 0; n < 4; n++) {
        for (int m = 0; m < 2; m++) {
            trits_out[120 + n * 2 + m] = hlb_unpack_ptq1_trit(blk[24 + m], pow3[n]);
        }
    }
    *d_fp16_out = (uint16_t)blk[26] | ((uint16_t)blk[27] << 8);
}

/* Decode a full [N x K] ptq1_0 matrix into trits[N*K] and per-128 scales d_fp16[N*(K/128)]. */
static inline void hlb_decode_ptq1_matrix(
    const uint8_t *ptq1_bytes,
    uint32_t N,
    uint32_t K,
    int8_t *trits_out,
    uint16_t *scales_fp16_out
) {
    uint32_t n_kblk = K / HLB_PTQ1_QK;
    for (uint32_t n = 0U; n < N; n++) {
        for (uint32_t kb = 0U; kb < n_kblk; kb++) {
            const uint8_t *blk = ptq1_bytes + ((size_t)n * n_kblk + kb) * HLB_PTQ1_BLOCK_BYTES;
            hlb_decode_ptq1_block(
                blk,
                trits_out + (size_t)n * K + (size_t)kb * HLB_PTQ1_QK,
                &scales_fp16_out[(size_t)n * n_kblk + kb]
            );
        }
    }
}

/*
 * Pack Method (a) Q4 crouton layout directly from ptq1_0 plane-1 trits & FP16 scales.
 * Exact ternary representation: q = t + 1 in {0, 1, 2}, sc = +d, bi = -d -> q*sc + bi = t*d.
 */
static inline void hlb_pack_q4_from_ptq1(
    const int8_t *trits,
    const uint16_t *scales_fp16,
    uint32_t N,
    uint32_t K,
    uint8_t *dst
) {
    uint32_t n_ntiles = N / 64U;
    uint32_t n_ktiles = K / HLB_K_TILE;
    uint32_t n_kblk = K / HLB_PTQ1_QK;
    uint8_t *out = dst;

    for (uint32_t ni = 0U; ni < n_ntiles; ni++) {
        uint32_t n0 = ni * 64U;
        for (uint32_t kti = 0U; kti < n_ktiles; kti++) {
            uint32_t k0 = kti * HLB_K_TILE;
            for (uint32_t h = 0U; h < 2U; h++) {
                uint32_t col_base = n0 + h * 32U;
                for (uint32_t g = 0U; g < 8U; g++) {
                    uint32_t kg0 = k0 + g * 64U;
                    uint32_t kblk = kg0 / HLB_PTQ1_QK;
                    uint16_t sc_vec[64];
                    uint16_t bi_vec[64];
                    uint8_t q_blk[64][32];

                    for (uint32_t c = 0U; c < 32U; c++) {
                        uint32_t row_n = col_base + c;
                        uint16_t sc_h = scales_fp16[(size_t)row_n * n_kblk + kblk];
                        uint16_t bi_h = (uint16_t)(sc_h ^ 0x8000U); /* -d */
                        sc_vec[2U * c]     = sc_h;
                        sc_vec[2U * c + 1] = sc_h;
                        bi_vec[2U * c]     = bi_h;
                        bi_vec[2U * c + 1] = bi_h;

                        const int8_t *trow = trits + (size_t)row_n * K + kg0;
                        for (uint32_t r = 0U; r < 64U; r++) {
                            q_blk[r][c] = (uint8_t)(trow[r] + 1);
                        }
                    }

                    memcpy(out, sc_vec, 128U); out += 128U;
                    memcpy(out, bi_vec, 128U); out += 128U;

                    for (uint32_t q = 0U; q < 8U; q++) {
                        uint32_t v0 = q * 4U;
                        uint8_t vec[128];
                        for (uint32_t c = 0U; c < 32U; c++) {
                            uint8_t e0_e = q_blk[2U * (v0 + 0U) + 0U][c];
                            uint8_t e0_o = q_blk[2U * (v0 + 0U) + 1U][c];
                            uint8_t e2_e = q_blk[2U * (v0 + 2U) + 0U][c];
                            uint8_t e2_o = q_blk[2U * (v0 + 2U) + 1U][c];
                            vec[2U * c + 0U] = (uint8_t)(e0_e | (e2_e << 4));
                            vec[2U * c + 1U] = (uint8_t)(e0_o | (e2_o << 4));

                            uint8_t e1_e = q_blk[2U * (v0 + 1U) + 0U][c];
                            uint8_t e1_o = q_blk[2U * (v0 + 1U) + 1U][c];
                            uint8_t e3_e = q_blk[2U * (v0 + 3U) + 0U][c];
                            uint8_t e3_o = q_blk[2U * (v0 + 3U) + 1U][c];
                            vec[64U + 2U * c + 0U] = (uint8_t)(e1_e | (e3_e << 4));
                            vec[64U + 2U * c + 1U] = (uint8_t)(e1_o | (e3_o << 4));
                        }
                        memcpy(out, vec, 128U); out += 128U;
                    }
                }
            }
        }
    }
}

/*
 * Pack Method (b) vlut32 3-trit -> FP16 HMX tile layout (12,288 B per 512x64 tile).
 */
static inline void hlb_pack_t3_fp16_from_ptq1(
    const int8_t *trits,
    const uint16_t *scales_fp16,
    uint32_t N,
    uint32_t K,
    uint8_t *dst
) {
    uint32_t n_ntiles = N / 64U;
    uint32_t n_ktiles = K / HLB_K_TILE;
    uint32_t n_kblk = K / HLB_PTQ1_QK;
    uint8_t *out = dst;

    for (uint32_t ni = 0U; ni < n_ntiles; ni++) {
        uint32_t n0 = ni * 64U;
        for (uint32_t kti = 0U; kti < n_ktiles; kti++) {
            uint32_t k0 = kti * HLB_K_TILE;
            for (uint32_t h = 0U; h < 2U; h++) {
                uint32_t col_base = n0 + h * 32U;
                for (uint32_t g = 0U; g < 4U; g++) {
                    uint32_t kg0 = k0 + g * HLB_PTQ1_QK;
                    uint32_t kblk = kti * 4U + g;

                    uint16_t sc_vec[64];
                    int8_t t_vecs[32][128];
                    for (uint32_t c = 0U; c < 32U; c++) {
                        uint32_t row_n = col_base + c;
                        uint16_t sc_h = scales_fp16[(size_t)row_n * n_kblk + kblk];
                        sc_vec[2U * c]     = sc_h;
                        sc_vec[2U * c + 1] = sc_h;

                        const int8_t *trow = trits + (size_t)row_n * K + kg0;
                        for (uint32_t p = 0U; p < 32U; p++) {
                            t_vecs[p][2U * c + 0U]       = trow[4U * p + 0U];
                            t_vecs[p][2U * c + 1U]       = trow[4U * p + 1U];
                            t_vecs[p][64U + 2U * c + 0U] = trow[4U * p + 2U];
                            t_vecs[p][64U + 2U * c + 1U] = trow[4U * p + 3U];
                        }
                    }

                    memcpy(out, sc_vec, 128U); out += 128U;

                    /* 10 full 3-trit triples (t_vecs[0..29]) + 1 tail pair (t_vecs[30..31], 0) */
                    for (uint32_t s = 0U; s < 10U; s++) {
                        for (uint32_t j = 0U; j < 128U; j++) {
                            out[j] = hlb_encode_3trits(
                                t_vecs[3U * s + 0U][j],
                                t_vecs[3U * s + 1U][j],
                                t_vecs[3U * s + 2U][j]
                            );
                        }
                        out += 128U;
                    }
                    for (uint32_t j = 0U; j < 128U; j++) {
                        out[j] = hlb_encode_3trits(t_vecs[30][j], t_vecs[31][j], 0);
                    }
                    out += 128U;
                }
            }
        }
    }
}

/*
 * Pack Method (b2) vlut32 3-trit -> INT8 VTCM tile -> HVX vrmpy layout
 * (1,536 B per 32_N x 128_K block).
 */
static inline void hlb_pack_t3_int8_from_ptq1(
    const int8_t *trits,
    const uint16_t *scales_fp16,
    uint32_t N,
    uint32_t K,
    uint8_t *dst
) {
    uint32_t n_ntiles = N / HLB_T3_INT8_N_TILE;
    uint32_t n_kblk = K / HLB_PTQ1_QK;
    uint8_t *out = dst;

    for (uint32_t nt = 0U; nt < n_ntiles; nt++) {
        uint32_t n0 = nt * HLB_T3_INT8_N_TILE;
        for (uint32_t kb = 0U; kb < n_kblk; kb++) {
            uint32_t k0 = kb * HLB_PTQ1_QK;
            float d_f32[32];
            int8_t w_i8[32][128];

            for (uint32_t r = 0U; r < 32U; r++) {
                uint32_t row_n = n0 + r;
                d_f32[r] = hlb_fp16_to_f32(scales_fp16[(size_t)row_n * n_kblk + kb]);
                const int8_t *trow = trits + (size_t)row_n * K + k0;
                for (uint32_t k4 = 0U; k4 < 32U; k4++) {
                    w_i8[k4][4U * r + 0U] = trow[4U * k4 + 0U];
                    w_i8[k4][4U * r + 1U] = trow[4U * k4 + 1U];
                    w_i8[k4][4U * r + 2U] = trow[4U * k4 + 2U];
                    w_i8[k4][4U * r + 3U] = trow[4U * k4 + 3U];
                }
            }

            memcpy(out, d_f32, 128U); out += 128U;

            for (uint32_t s = 0U; s < 10U; s++) {
                for (uint32_t j = 0U; j < 128U; j++) {
                    out[j] = hlb_encode_3trits(
                        w_i8[3U * s + 0U][j],
                        w_i8[3U * s + 1U][j],
                        w_i8[3U * s + 2U][j]
                    );
                }
                out += 128U;
            }
            for (uint32_t j = 0U; j < 128U; j++) {
                out[j] = hlb_encode_3trits(w_i8[30][j], w_i8[31][j], 0);
            }
            out += 128U;
        }
    }
}

/*
 * Pack Method (c) HVX-only T-MAN-style vlut32 LUT GEMV layout
 * (6,016 B per 128_N x 128_K tile).
 */
static inline void hlb_pack_lut_gemv_from_ptq1(
    const int8_t *trits,
    const uint16_t *scales_fp16,
    uint32_t N,
    uint32_t K,
    uint8_t *dst
) {
    uint32_t n_ntiles = N / HLB_LUT_N_TILE;
    uint32_t n_kblk = K / HLB_PTQ1_QK;
    uint8_t *out = dst;

    for (uint32_t nt = 0U; nt < n_ntiles; nt++) {
        uint32_t n0 = nt * HLB_LUT_N_TILE;
        for (uint32_t kb = 0U; kb < n_kblk; kb++) {
            uint32_t k0 = kb * HLB_PTQ1_QK;
            float d_f32[128];
            for (uint32_t r = 0U; r < 128U; r++) {
                d_f32[r] = hlb_fp16_to_f32(scales_fp16[(size_t)(n0 + r) * n_kblk + kb]);
            }
            memcpy(out, d_f32, 512U); out += 512U;

            for (uint32_t g = 0U; g < HLB_LUT_GROUPS_PER_128; g++) {
                uint32_t kg = k0 + 3U * g;
                for (uint32_t r = 0U; r < 128U; r++) {
                    const int8_t *trow = trits + (size_t)(n0 + r) * K;
                    int8_t t0 = trow[kg + 0U];
                    int8_t t1 = trow[kg + 1U];
                    int8_t t2 = (g < 42U) ? trow[kg + 2U] : (int8_t)0;
                    out[r] = hlb_encode_3trits(t0, t1, t2);
                }
                out += 128U;
            }
        }
    }
}

/* ---- Exact CPU FP32 reference from ptq1_0 plane-1 trits & scales ---- */
static inline void hlb_cpu_fp32_ref(
    const uint16_t *A_fp16,
    const int8_t *trits,
    const uint16_t *scales_fp16,
    float *C_f32,
    uint32_t M,
    uint32_t K,
    uint32_t N
) {
    uint32_t n_kblk = K / HLB_PTQ1_QK;
    for (uint32_t m = 0U; m < M; m++) {
        const uint16_t *arow = A_fp16 + (size_t)m * K;
        float *crow = C_f32 + (size_t)m * N;
        for (uint32_t n = 0U; n < N; n++) {
            const int8_t *trow = trits + (size_t)n * K;
            const uint16_t *srow = scales_fp16 + (size_t)n * n_kblk;
            double total = 0.0;
            for (uint32_t kb = 0U; kb < n_kblk; kb++) {
                float d = hlb_fp16_to_f32(srow[kb]);
                float blk_sum = 0.0f;
                uint32_t k0 = kb * HLB_PTQ1_QK;
                for (uint32_t k = 0U; k < HLB_PTQ1_QK; k++) {
                    blk_sum += (float)trow[k0 + k] * hlb_fp16_to_f32(arow[k0 + k]);
                }
                total += (double)(blk_sum * d);
            }
            crow[n] = (float)total;
        }
    }
}

/* ---- Exact HVX 128B vlut32 (V6_vlutvvbi) instruction model (for host simulation & unit tests) ---- */
static inline void hlb_sim_vlut32(const uint8_t idx[128], const uint8_t tbl[128], uint32_t match_id, uint8_t out[128]) {
    uint32_t m = match_id & 7U;
    uint32_t bank_base = ((m & 1U) << 6) + ((m >> 1) & 1U);
    for (uint32_t i = 0U; i < 128U; i++) {
        uint32_t upper = (idx[i] >> 5) & 7U;
        if (upper == m) {
            uint32_t slot = idx[i] & 0x1FU;
            out[i] = tbl[bank_base + 2U * slot];
        } else {
            out[i] = 0U;
        }
    }
}

/* Exact host simulator of Method (b) vlut32 -> FP16 dequant + HMX FP16 matmul. */
static inline void hlb_sim_vlut32_fp16_hmx(
    const uint16_t *A_fp16,
    const uint8_t *B_t3_fp16,
    uint16_t *C_fp16,
    uint32_t M,
    uint32_t K,
    uint32_t N
) {
    if (K == 0U || K > 2048U || (K % HLB_K_TILE) != 0U || (N & 63U) != 0U) return;
    uint8_t lut0[128], lut1[128], lut2[128];
    hlb_build_3trit_vlut32_tables(lut0, lut1, lut2);

    uint32_t n_ntiles = N / 64U;
    uint32_t n_ktiles = K / HLB_K_TILE;

    for (uint32_t ni = 0U; ni < n_ntiles; ni++) {
        uint32_t n0 = ni * 64U;
        /* Dequant full K for 64 columns using simulated vlut32 + vmux */
        uint16_t w_tile[64][2048]; /* supports K <= 2048 */
        for (uint32_t kti = 0U; kti < n_ktiles; kti++) {
            const uint8_t *tile = B_t3_fp16 + ((size_t)ni * n_ktiles + kti) * HLB_T3_FP16_TILE_BYTES;
            for (uint32_t h = 0U; h < 2U; h++) {
                for (uint32_t g = 0U; g < 4U; g++) {
                    const uint8_t *grp = tile + (size_t)(h * 4U + g) * HLB_T3_FP16_GROUP_BYTES;
                    uint16_t sc[64];
                    memcpy(sc, grp, 128U);
                    const uint8_t *codes = grp + 128U;
                    uint32_t kg0 = kti * HLB_K_TILE + g * HLB_PTQ1_QK;

                    for (uint32_t s = 0U; s < 11U; s++) {
                        uint8_t t_dec[3][128];
                        hlb_sim_vlut32(codes + s * 128U, lut0, 0U, t_dec[0]);
                        hlb_sim_vlut32(codes + s * 128U, lut1, 0U, t_dec[1]);
                        if (s < 10U) hlb_sim_vlut32(codes + s * 128U, lut2, 0U, t_dec[2]);
                        uint32_t n_v = (s < 10U) ? 3U : 2U;
                        for (uint32_t u = 0U; u < n_v; u++) {
                            uint32_t p = 3U * s + u;
                            for (uint32_t half_b = 0U; half_b < 2U; half_b++) {
                                for (uint32_t c = 0U; c < 32U; c++) {
                                    for (uint32_t eo = 0U; eo < 2U; eo++) {
                                        int8_t tv = (int8_t)t_dec[u][half_b * 64U + 2U * c + eo];
                                        uint16_t sv = sc[2U * c + eo];
                                        uint16_t wv = (tv > 0) ? sv : ((tv < 0) ? (uint16_t)(sv ^ 0x8000U) : 0U);
                                        uint32_t k_idx = kg0 + 4U * p + half_b * 2U + eo;
                                        w_tile[h * 32U + c][k_idx] = wv;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        float w_f32[64][2048];
        for (uint32_t c = 0U; c < 64U; c++) {
            for (uint32_t k = 0U; k < K; k++) w_f32[c][k] = hlb_fp16_to_f32(w_tile[c][k]);
        }
        for (uint32_t m = 0U; m < M; m++) {
            float a_f32[2048];
            const uint16_t *arow = A_fp16 + (size_t)m * K;
            for (uint32_t k = 0U; k < K; k++) a_f32[k] = hlb_fp16_to_f32(arow[k]);
            uint16_t *crow = C_fp16 + (size_t)m * N + n0;
            for (uint32_t c = 0U; c < 64U; c++) {
                float acc = 0.0f;
                for (uint32_t k = 0U; k < K; k++) {
                    acc += a_f32[k] * w_f32[c][k];
                }
                crow[c] = hlb_f32_to_fp16(acc);
            }
        }
    }
}

/* Exact host simulator of Method (b2) vlut32 -> INT8 VTCM tile -> HVX vrmpy. */
static inline void hlb_sim_vlut32_int8_vrmpy(
    const uint16_t *A_fp16,
    const uint8_t *B_t3_int8,
    uint16_t *C_fp16,
    uint32_t M,
    uint32_t K,
    uint32_t N
) {
    if (K == 0U || K > 2048U || (K & 127U) != 0U || (N & 31U) != 0U) return;
    uint8_t lut0[128], lut1[128], lut2[128];
    hlb_build_3trit_vlut32_tables(lut0, lut1, lut2);

    uint32_t n_ntiles = N / HLB_T3_INT8_N_TILE;
    uint32_t n_kblk = K / HLB_PTQ1_QK;

    for (uint32_t m = 0U; m < M; m++) {
        int8_t q_act[16][129]; /* K <= 2048 -> <= 16 blocks */
        float s_act[16];
        for (uint32_t kb = 0U; kb < n_kblk; kb++) {
            s_act[kb] = hlb_quant_act128_sym127(A_fp16 + (size_t)m * K + kb * HLB_PTQ1_QK, q_act[kb]);
        }
        uint16_t *crow = C_fp16 + (size_t)m * N;
        for (uint32_t nt = 0U; nt < n_ntiles; nt++) {
            float facc[32];
            for (uint32_t r = 0U; r < 32U; r++) facc[r] = 0.0f;
            for (uint32_t kb = 0U; kb < n_kblk; kb++) {
                const uint8_t *blk = B_t3_int8 + ((size_t)nt * n_kblk + kb) * HLB_T3_INT8_BLK_BYTES;
                float d_f32[32];
                memcpy(d_f32, blk, 128U);
                const uint8_t *codes = blk + 128U;

                uint8_t w_i8[32][128];
                for (uint32_t s = 0U; s < 10U; s++) {
                    hlb_sim_vlut32(codes + s * 128U, lut0, 0U, w_i8[3U * s + 0U]);
                    hlb_sim_vlut32(codes + s * 128U, lut1, 0U, w_i8[3U * s + 1U]);
                    hlb_sim_vlut32(codes + s * 128U, lut2, 0U, w_i8[3U * s + 2U]);
                }
                hlb_sim_vlut32(codes + 10U * 128U, lut0, 0U, w_i8[30]);
                hlb_sim_vlut32(codes + 10U * 128U, lut1, 0U, w_i8[31]);

                int32_t acc[32];
                for (uint32_t r = 0U; r < 32U; r++) acc[r] = 0;
                for (uint32_t k4 = 0U; k4 < 32U; k4++) {
                    for (uint32_t r = 0U; r < 32U; r++) {
                        int32_t dot = 0;
                        for (uint32_t j = 0U; j < 4U; j++) {
                            dot += (int32_t)(int8_t)w_i8[k4][4U * r + j] * (int32_t)q_act[kb][4U * k4 + j];
                        }
                        acc[r] += dot;
                    }
                }
                for (uint32_t r = 0U; r < 32U; r++) {
                    facc[r] += (float)acc[r] * d_f32[r] * s_act[kb];
                }
            }
            for (uint32_t r = 0U; r < 32U; r++) {
                crow[nt * 32U + r] = hlb_f32_to_fp16(facc[r]);
            }
        }
    }
}

/*
 * Exact host simulator of Method (c) HVX-only vlut32 LUT GEMV with split-byte
 * vshuff(-1) and int16 accumulation.
 */
static inline void hlb_sim_hvx_lut_gemv(
    const uint16_t *A_fp16,
    const uint8_t *B_lut,
    uint16_t *C_fp16,
    uint32_t M,
    uint32_t K,
    uint32_t N,
    int32_t *out_max_abs_i16_acc
) {
    if (K == 0U || K > 2048U || (K & 127U) != 0U || (N & 127U) != 0U) return;
    uint32_t n_ntiles = N / HLB_LUT_N_TILE;
    uint32_t n_kblk = K / HLB_PTQ1_QK;
    int32_t peak_acc = 0;

    for (uint32_t m = 0U; m < M; m++) {
        uint8_t lut_lo[16][HLB_LUT_GROUPS_PER_128][128];
        uint8_t lut_hi[16][HLB_LUT_GROUPS_PER_128][128];
        float s_act[16];
        for (uint32_t kb = 0U; kb < n_kblk; kb++) {
            int8_t q[129];
            s_act[kb] = hlb_quant_act128_sym127(A_fp16 + (size_t)m * K + kb * HLB_PTQ1_QK, q);
            for (uint32_t g = 0U; g < HLB_LUT_GROUPS_PER_128; g++) {
                hlb_build_act3_lut(q[3U * g + 0U], q[3U * g + 1U], q[3U * g + 2U], lut_lo[kb][g], lut_hi[kb][g]);
            }
        }
        uint16_t *crow = C_fp16 + (size_t)m * N;
        for (uint32_t nt = 0U; nt < n_ntiles; nt++) {
            float facc[128];
            for (uint32_t r = 0U; r < 128U; r++) facc[r] = 0.0f;
            for (uint32_t kb = 0U; kb < n_kblk; kb++) {
                const uint8_t *blk = B_lut + ((size_t)nt * n_kblk + kb) * HLB_LUT_BLK_BYTES;
                float d_f32[128];
                memcpy(d_f32, blk, 512U);
                const uint8_t *codes = blk + 512U;

                int16_t acc[128];
                for (uint32_t r = 0U; r < 128U; r++) acc[r] = 0;
                for (uint32_t g = 0U; g < HLB_LUT_GROUPS_PER_128; g++) {
                    uint8_t vlo[128], vhi[128];
                    hlb_sim_vlut32(codes + g * 128U, lut_lo[kb][g], 0U, vlo);
                    hlb_sim_vlut32(codes + g * 128U, lut_hi[kb][g], 0U, vhi);
                    /* Simulate Q6_W_vshuff_VVR(vhi, vlo, -1) + Q6_Vh_vadd_VhVh */
                    for (uint32_t r = 0U; r < 128U; r++) {
                        int16_t term = (int16_t)((uint16_t)vlo[r] | ((uint16_t)vhi[r] << 8));
                        acc[r] = (int16_t)(acc[r] + term);
                    }
                }
                for (uint32_t r = 0U; r < 128U; r++) {
                    int32_t av = acc[r] < 0 ? -(int32_t)acc[r] : (int32_t)acc[r];
                    if (av > peak_acc) peak_acc = av;
                    facc[r] += (float)acc[r] * d_f32[r] * s_act[kb];
                }
            }
            for (uint32_t r = 0U; r < 128U; r++) {
                crow[nt * 128U + r] = hlb_f32_to_fp16(facc[r]);
            }
        }
    }
    if (out_max_abs_i16_acc) *out_max_abs_i16_acc = peak_acc;
}

#endif /* !HVX_LUT_BENCH_DSP_ONLY */

#endif /* TF_HVX_LUT_BENCH_COMMON_H */
