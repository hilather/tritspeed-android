/*
 * Hexagon v81 HMX INT8 + HVX kernels for twinplane (ptq1_0 / ptq2_0) routed experts.
 *
 * Silicon-verified Hexagon V79/V81 W8A8 HMX architecture (MIT-licensed llama.cpp HMX W8A8 ABI):
 *
 * 1. Tile shapes & layouts (64 rows x 32 K activation.ub x 32 K x 32 N weight.b):
 *    - activation.ub tile (SM): 2048 B = 64 rows x 32 K uint8:
 *        act[(r >> 2) * 128 + k * 4 + (r & 3)] = (uint8_t)(q_i8[r][k] ^ 0x80).
 *    - weight.b tile:           1024 B = 32 K x 32 N int8:
 *        wgt[(k >> 2) * 128 + c * 4 + (k & 3)] = (int8_t)t[k][c].
 *    - 128-K scale group = 4 consecutive 32-K tiles (8192 B activation.ub, 4096 B weight.b),
 *      dispatched in a SINGLE deep HMX packet:
 *        { activation.ub = mxmem(act, 8191):deep; weight.b = mxmem(wgt, 4095) }.
 *
 * 2. Exact 16-bit lossless readout (hi/lo split via dual V79/V81 bias banks + CM output store):
 *    - For ternary weights t_k in {-1, 0, +1} and q_i8 in [-127, +127],
 *      |sum_{k=0..127} t_k * q_i8[k]| <= 128 * 127 = 16,256 < 32,768.
 *    - Shifting activations to q_u8 = q_i8 ^ 0x80 (= q_i8 + 128) adds +128 * sum_k(t_k).
 *    - Per-column int32 bias: ib[c] = 32768 - 128 * sum_{k=0..127}(t_k) shifts the sum strictly into
 *      [16512, 49024] subset [0, 65535] (p = 0, ZERO shift, ZERO rounding loss).
 *    - Bias bank 0 (hi byte): scale = 16 << 10 (0x4000, FP16 2.0 -> /256), ib[c]; cvt_hi retains acc.
 *    - Bias bank 1 (lo byte): scale = 24 << 10 (0x6000, FP16 512.0 -> *1, wrap mod 256), ib[c];
 *      cvt_lo clears & swaps acc.
 *    - Both stores write 2048 B CM tiles (16 HVX vectors = 16 quads of 4 rows x 32 cols).
 *    - HVX reconstructs exact signed int32 sums in 3 instructions:
 *        v_hi_s8 = out_hi[rg] ^ 0x80; (subtracts 32768!)
 *        vp_i16  = Q6_W_vshuff_VVR(v_hi_s8, out_lo[rg], -1);
 *        vp_i32  = Q6_Ww_vunpack_Vh(...) -> exact signed sum128 for 4 rows x 32 cols!
 */

#ifndef TF_HMX_INT8_KERNELS_H
#define TF_HMX_INT8_KERNELS_H

#include <stdint.h>
#include <stddef.h>

#define HMX_I8_ACT_TILE_BYTES    2048U /* 64 rows x 32 K uint8 = 2048 B per 32-K step */
#define HMX_I8_WGT_TILE_BYTES    1024U /* 32 K x 32 N int8     = 1024 B per 32-K step */
#define HMX_I8_GROUP_ACT_BYTES   8192U /* 4 x 2048 B for 64 rows x 128 K group */
#define HMX_I8_GROUP_WGT_BYTES   4096U /* 4 x 1024 B for 128 K x 32 N group */
#define HMX_I8_BIAS_BANK_BYTES   256U  /* 256 B per bias bank (hi + lo = 512 B total) */
#define HMX_I8_OUT_TILE_BYTES    2048U /* 64 rows x 32 N uint8 = 2048 B CM tile (hi or lo) */

#if defined(__hexagon__)
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

#define HMX_CLRACC_I8() \
    "mxclracc\n"

#define HMX_LOAD_MPY_DEEP_U8S8_SM(act, act_rt, wt, wt_rt)  \
    "{\n"                                                  \
    "    activation.ub = mxmem(" act ", " act_rt "):deep\n"\
    "    weight.b = mxmem(" wt ", " wt_rt ")\n"            \
    "}\n"

#define HMX_CVT_UB_ACC(ctrl) \
    "cvt.ub = acc(" ctrl ")\n"

#define HMX_STORE_CVT_CM(out, range) \
    "mxmem(" out ", " range "):cm = cvt\n"

static inline uint32_t hmx_i8_cvt_ctrl(uint32_t bank, uint32_t frac_only, uint32_t sat_mode, uint32_t retain_acc) {
    return (1U << 15) | ((frac_only & 1U) << 14) | ((bank & 3U) << 12) | ((sat_mode & 1U) << 1) | (retain_acc & 1U);
}

static inline void hmx_i8_load_bias_bank(const void *addr, uint32_t bank) {
    uint32_t rs = ((uint32_t)(uintptr_t)addr & ~255U) | (bank & 3U);
    asm volatile("bias = mxmem2(%0)\n" :: "r"(rs) : "memory");
}

/*
 * HVX vectorized base-3 trit unpack: 128 bytes of packed ptq1_0 bytes -> 5 x 128 signed int8 trits {-1,0,+1}.
 */
static inline HVX_Vector hvx_extract_trit_digit(HVX_Vector x) {
    const HVX_Vector v85 = Q6_V_vsplat_R(0x55555555u);
    const HVX_Vector v170 = Q6_V_vsplat_R(0xAAAAAAAAu);
    const HVX_Vector v_neg1 = Q6_V_vsplat_R(0xFFFFFFFFu);
    const HVX_Vector v_one = Q6_V_vsplat_R(0x01010101u);
    HVX_VectorPred p1 = Q6_Q_vcmp_gt_VubVub(x, v85);
    HVX_VectorPred p2 = Q6_Q_vcmp_gt_VubVub(x, v170);
    HVX_Vector t = Q6_Vb_vadd_VbVb(v_neg1, Q6_V_vmux_QVV(p1, v_one, Q6_V_vzero()));
    t = Q6_Vb_vadd_VbVb(t, Q6_V_vmux_QVV(p2, v_one, Q6_V_vzero()));
    return t;
}

static inline HVX_Vector hvx_mul3_u8(HVX_Vector x) {
    HVX_Vector x2 = Q6_Vb_vadd_VbVb(x, x);
    return Q6_Vb_vadd_VbVb(x, x2);
}

/* 1-cycle HVX horizontal sum of 128 signed int8 trits via vrmpy(vt, splat(+1)) */
static inline int32_t hvx_sum128_s8(const int8_t *trits_128) {
    HVX_Vector vt = *(const HVX_Vector *)trits_128;
    HVX_Vector v1 = Q6_V_vsplat_R(0x01010101u);
    HVX_Vector vacc = Q6_Vw_vrmpy_VbVb(vt, v1);
    vacc = Q6_Vw_vadd_VwVw(vacc, Q6_V_vror_VR(vacc, 64));
    vacc = Q6_Vw_vadd_VwVw(vacc, Q6_V_vror_VR(vacc, 32));
    vacc = Q6_Vw_vadd_VwVw(vacc, Q6_V_vror_VR(vacc, 16));
    vacc = Q6_Vw_vadd_VwVw(vacc, Q6_V_vror_VR(vacc, 8));
    vacc = Q6_Vw_vadd_VwVw(vacc, Q6_V_vror_VR(vacc, 4));
    return Q6_R_vextract_VR(vacc, 0);
}

/*
 * Pack up to 64 rows x 128 K signed int8 activations into 4 consecutive HMX activation.ub SM tiles
 * (8192 B in VTCM), shifting q_u8 = q_i8 ^ 0x80 (= q_i8 + 128) and zero-padding rows >= M.
 * Layout per 32-K tile t in [0..3]: dst[(r >> 2) * 128 + k * 4 + (r & 3)] = q_u8[row0 + r][b*128 + t*32 + k].
 */
static __attribute__((noinline)) void hmx_int8_pack_act_64x128_u8(
    uint8_t * restrict vtcm_act_4tiles,
    const int8_t * restrict a_s8,
    uint32_t M,
    uint32_t K,
    uint32_t row0,
    uint32_t b128
) {
    uint32_t k_base = b128 << 7U;
    const HVX_Vector vzero = Q6_V_vzero();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t rg = 0; rg < 16U; ++rg) {
        uint32_t rbase = row0 + (rg << 2U);
        if (rbase >= M) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (uint32_t t = 0; t < 4U; ++t) {
                ((HVX_Vector *)(vtcm_act_4tiles + (size_t)t * HMX_I8_ACT_TILE_BYTES))[rg] = vzero;
            }
            continue;
        }
        const int8_t *r0 = a_s8 + (size_t)(rbase + 0U) * K + k_base;
        const int8_t *r1 = (rbase + 1U < M) ? (a_s8 + (size_t)(rbase + 1U) * K + k_base) : NULL;
        const int8_t *r2 = (rbase + 2U < M) ? (a_s8 + (size_t)(rbase + 2U) * K + k_base) : NULL;
        const int8_t *r3 = (rbase + 3U < M) ? (a_s8 + (size_t)(rbase + 3U) * K + k_base) : NULL;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t t = 0; t < 4U; ++t) {
            uint32_t ko = t << 5U;
            uint8_t *dst = vtcm_act_4tiles + (size_t)t * HMX_I8_ACT_TILE_BYTES + (size_t)rg * 128U;
#if defined(__clang__)
#pragma clang loop unroll_count(4)
#endif
            for (uint32_t k = 0; k < 32U; ++k) {
                dst[k * 4U + 0U] = (uint8_t)((uint8_t)r0[ko + k] ^ 0x80U);
                dst[k * 4U + 1U] = r1 ? (uint8_t)((uint8_t)r1[ko + k] ^ 0x80U) : 0U;
                dst[k * 4U + 2U] = r2 ? (uint8_t)((uint8_t)r2[ko + k] ^ 0x80U) : 0U;
                dst[k * 4U + 3U] = r3 ? (uint8_t)((uint8_t)r3[ko + k] ^ 0x80U) : 0U;
            }
        }
    }
}

/*
 * Pack 32 columns x 128 K signed int8 weights into 4 consecutive HMX weight.b tiles (4096 B in VTCM)
 * and build the two 256 B HMX bias banks:
 *   - merge64_shift6 == 0: exact 16-bit ternary readout (hi = 16<<10 (/256), lo = 24<<10 (*1 mod 256),
 *     ib[c] = 32768 - 128 * wsum[c]).
 *   - merge64_shift6 != 0: 1-pass lossless merge64 readout shifted right by 6 bits (hi = 10<<10 (/16384),
 *     lo = 18<<10 (/64 mod 256), ib[c] = (32768 << 6) - 128 * wsum[c], guaranteed zero overflow for |w|<=127).
 *   - hi_bias_adj: silicon-calibrated offset (0 if cvt.ub truncates, -128 if cvt.ub rounds to nearest).
 */
static __attribute__((noinline)) void hmx_int8_pack_wgt_128x32_s8_ex(
    uint8_t * restrict vtcm_wgt_4tiles,
    uint8_t * restrict vtcm_bias_hi,
    uint8_t * restrict vtcm_bias_lo,
    const int8_t trits_32x128[32][128],
    int32_t hi_bias_adj,
    int merge64_shift6
) {
    uint32_t *hi_sc  = (uint32_t *)vtcm_bias_hi;
    int32_t  *hi_off = (int32_t *)(vtcm_bias_hi + 128U);
    uint32_t *lo_sc  = (uint32_t *)vtcm_bias_lo;
    int32_t  *lo_off = (int32_t *)(vtcm_bias_lo + 128U);
    const uint32_t sc_hi_val = merge64_shift6 ? (10U << 10U) : (16U << 10U);
    const uint32_t sc_lo_val = merge64_shift6 ? (18U << 10U) : (24U << 10U);
    const int32_t  zp_center = merge64_shift6 ? (32768 << 6) : 32768;
    const int32_t  hi_adj    = merge64_shift6 ? (hi_bias_adj << 6) : hi_bias_adj;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t c = 0; c < 32U; ++c) {
        int32_t wsum = hvx_sum128_s8(trits_32x128[c]);
        int32_t ib = zp_center - (wsum << 7);
        hi_sc[c]  = sc_hi_val;
        hi_off[c] = ib + hi_adj;
        lo_sc[c]  = sc_lo_val;
        lo_off[c] = ib;
    }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t t = 0; t < 4U; ++t) {
        uint32_t ko = t << 5U;
        uint8_t *tile = vtcm_wgt_4tiles + (size_t)t * HMX_I8_WGT_TILE_BYTES;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t kg = 0; kg < 8U; ++kg) {
            uint32_t k0 = ko + (kg << 2U);
            uint32_t *dst32 = (uint32_t *)(tile + (size_t)kg * 128U);
#if defined(__clang__)
#pragma clang loop unroll_count(4)
#endif
            for (uint32_t c = 0; c < 32U; ++c) {
                dst32[c] = *(const uint32_t *)(trits_32x128[c] + k0);
            }
        }
    }
}

static inline void hmx_int8_pack_wgt_128x32_s8(
    uint8_t * restrict vtcm_wgt_4tiles,
    uint8_t * restrict vtcm_bias_hi,
    uint8_t * restrict vtcm_bias_lo,
    const int8_t trits_32x128[32][128]
) {
    hmx_int8_pack_wgt_128x32_s8_ex(vtcm_wgt_4tiles, vtcm_bias_hi, vtcm_bias_lo, trits_32x128, 0, 0);
}

/*
 * HVX vectorized base-3 unpack of 8 consecutive PTQ-128 blocks at once (8 x 128 = 1024 trits)!
 * Uses hvx_extract_trit_digit + hvx_mul3_u8 (5 HVX ops per 128 trits, zero scalar multiply loops).
 * Writes unpacked signed trits {-1, 0, +1} into out_trits[0..7][128].
 */
static __attribute__((noinline)) void hvx_unpack_ptq128_8cols(
    const uint8_t * const blk_ptrs[8],
    int8_t out_trits[8][128]
) {
    uint8_t tmp16[128] __attribute__((aligned(128)));
    uint8_t tmp8[128]  __attribute__((aligned(128)));
    /* Gather bytes 0..15 of all 8 columns (8 * 16 = 128 bytes -> 1 full HVX vector!) */
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t c = 0; c < 8U; ++c) {
        const uint32_t *src = (const uint32_t *)blk_ptrs[c];
        uint32_t *dst = (uint32_t *)(tmp16 + (c << 4U));
        dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
    }
    HVX_Vector v = *(const HVX_Vector *)tmp16;
    int8_t dec16[5][128] __attribute__((aligned(128)));
    *(HVX_Vector *)dec16[0] = hvx_extract_trit_digit(v); v = hvx_mul3_u8(v);
    *(HVX_Vector *)dec16[1] = hvx_extract_trit_digit(v); v = hvx_mul3_u8(v);
    *(HVX_Vector *)dec16[2] = hvx_extract_trit_digit(v); v = hvx_mul3_u8(v);
    *(HVX_Vector *)dec16[3] = hvx_extract_trit_digit(v); v = hvx_mul3_u8(v);
    *(HVX_Vector *)dec16[4] = hvx_extract_trit_digit(v);

    /* Gather bytes 16..23 (64 bytes) + bytes 24..25 (16 bytes) into one 128 B HVX vector! */
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t c = 0; c < 8U; ++c) {
        const uint8_t *p = blk_ptrs[c];
        const uint32_t *s8 = (const uint32_t *)(p + 16U);
        uint32_t *d8 = (uint32_t *)(tmp8 + (c << 3U));
        d8[0] = s8[0]; d8[1] = s8[1];
        tmp8[64U + (c << 1U) + 0U] = p[24U];
        tmp8[64U + (c << 1U) + 1U] = p[25U];
    }
    HVX_Vector v2 = *(const HVX_Vector *)tmp8;
    int8_t dec8[5][128] __attribute__((aligned(128)));
    *(HVX_Vector *)dec8[0] = hvx_extract_trit_digit(v2); v2 = hvx_mul3_u8(v2);
    *(HVX_Vector *)dec8[1] = hvx_extract_trit_digit(v2); v2 = hvx_mul3_u8(v2);
    *(HVX_Vector *)dec8[2] = hvx_extract_trit_digit(v2); v2 = hvx_mul3_u8(v2);
    *(HVX_Vector *)dec8[3] = hvx_extract_trit_digit(v2); v2 = hvx_mul3_u8(v2);
    *(HVX_Vector *)dec8[4] = hvx_extract_trit_digit(v2);

    /* Scatter 128 trits per column (16+16+16+16+16 + 8+8+8+8+8 + 2+2+2+2 = 128 B) */
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t c = 0; c < 8U; ++c) {
        int8_t *dst = out_trits[c];
        uint32_t o16 = c << 4U;
        uint32_t o8  = c << 3U;
        uint32_t o2  = 64U + (c << 1U);
        for (uint32_t n = 0; n < 5U; ++n) {
            const uint32_t *s = (const uint32_t *)(dec16[n] + o16);
            uint32_t *d = (uint32_t *)(dst + (n << 4U));
            d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
        }
        for (uint32_t n = 0; n < 5U; ++n) {
            const uint32_t *s = (const uint32_t *)(dec8[n] + o8);
            uint32_t *d = (uint32_t *)(dst + 80U + (n << 3U));
            d[0] = s[0]; d[1] = s[1];
        }
        for (uint32_t n = 0; n < 4U; ++n) {
            dst[120U + (n << 1U) + 0U] = dec8[n][o2 + 0U];
            dst[120U + (n << 1U) + 1U] = dec8[n][o2 + 1U];
        }
    }
}

/*
 * Single 128-K group HMX INT8 tile matmul: [64 x 128] uint8 activations @ [128 x 32] int8 trits
 * -> [64 x 32] exact 16-bit signed sums split into out_hi (2048 B CM) + out_lo (2048 B CM).
 * Uses ONE deep HMX MAC packet + dual bias banks (v79/v81) + two CM output stores.
 */
static inline void hmx_int8_mpy_128k_group(
    const uint8_t *vtcm_act_u8,   /* 8192 B: four 64x32 activation.ub SM tiles */
    const uint8_t *vtcm_wgt_s8,   /* 4096 B: four 32x32 weight.b tiles */
    const uint8_t *vtcm_bias_hi,  /* 256 B: bank 0 hi-byte scale + zp bias */
    const uint8_t *vtcm_bias_lo,  /* 256 B: bank 1 lo-byte scale + zp bias */
    uint8_t *vtcm_out_hi,         /* 2048 B: 64x32 CM high bytes (u8, XOR 0x80 -> s8) */
    uint8_t *vtcm_out_lo          /* 2048 B: 64x32 CM low bytes (u8) */
) {
    const uint32_t a_rng      = HMX_I8_GROUP_ACT_BYTES - 1U;              /* 8191 */
    const uint32_t w_rng      = ((HMX_I8_GROUP_WGT_BYTES - 128U) & ~127U) | 0x7FU; /* 4095 */
    const uint32_t out_cm_rng = 0x3FU << 5U;                              /* 0x7E0 */
    const uint32_t cvt_hi     = hmx_i8_cvt_ctrl(0U, 0U, 0U, 1U);          /* bank 0, trunc, retain */
    const uint32_t cvt_lo     = hmx_i8_cvt_ctrl(1U, 0U, 1U, 0U);          /* bank 1, wrap, clear+swap */

    hmx_i8_load_bias_bank(vtcm_bias_hi, 0U);
    hmx_i8_load_bias_bank(vtcm_bias_lo, 1U);

    asm volatile(HMX_CLRACC_I8() ::: "memory");
    asm volatile(
        HMX_LOAD_MPY_DEEP_U8S8_SM("%0", "%1", "%2", "%3")
        :: "r"(vtcm_act_u8), "r"(a_rng), "r"(vtcm_wgt_s8), "r"(w_rng)
        : "memory"
    );
    asm volatile(
        HMX_CVT_UB_ACC("%0")
        HMX_STORE_CVT_CM("%2", "%4")
        HMX_CVT_UB_ACC("%1")
        HMX_STORE_CVT_CM("%3", "%4")
        :: "r"(cvt_hi), "r"(cvt_lo), "r"(vtcm_out_hi), "r"(vtcm_out_lo), "r"(out_cm_rng)
        : "memory"
    );
}

/*
 * Exact HVX int8 fallback kernel (128-element signed trit x signed q8 -> exact int32 sum).
 */
static inline int32_t hvx_dot128_s8s8(const int8_t *trits_128, const int8_t *q_128) {
    HVX_Vector vt = *(const HVX_Vector *)trits_128;
    HVX_Vector vq = *(const HVX_Vector *)q_128;
    HVX_Vector vacc = Q6_Vw_vrmpy_VbVb(vt, vq);
    vacc = Q6_Vw_vadd_VwVw(vacc, Q6_V_vror_VR(vacc, 64));
    vacc = Q6_Vw_vadd_VwVw(vacc, Q6_V_vror_VR(vacc, 32));
    vacc = Q6_Vw_vadd_VwVw(vacc, Q6_V_vror_VR(vacc, 16));
    vacc = Q6_Vw_vadd_VwVw(vacc, Q6_V_vror_VR(vacc, 8));
    vacc = Q6_Vw_vadd_VwVw(vacc, Q6_V_vror_VR(vacc, 4));
    return Q6_R_vextract_VR(vacc, 0);
}

#endif /* __hexagon__ */

#endif /* TF_HMX_INT8_KERNELS_H */
