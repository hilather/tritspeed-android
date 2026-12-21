/*
 * MIT-licensed Hexagon HMX FP16 tile matmul and HVX interleave/deinterleave kernels.
 *
 * Adapted from llama.cpp (ggml/src/ggml-hexagon/htp/hmx-utils.h and hmx-mm-kernels-tiled.h):
 *
 * MIT License
 *
 * Copyright (c) 2023-2026 The ggml authors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#ifndef TF_HMX_MIT_KERNELS_H
#define TF_HMX_MIT_KERNELS_H

#include <stdint.h>
#include <stddef.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

#define HMX_FP16_TILE_N_ROWS 32U
#define HMX_FP16_TILE_N_COLS 32U
#define HMX_FP16_TILE_N_ELMS 1024U
#define HMX_FP16_TILE_SIZE   2048U

/* HMX inline assembly macros (v73+ / v81 FP16 tile matmul) */
#define HMX_LOAD_MPY_F16(act, wt, range)              \
    "{\n"                                             \
    "    activation.hf = mxmem(" act ", " range ")\n" \
    "    weight.hf = mxmem(" wt ", " range ")\n"      \
    "}\n"

#define HMX_LOAD_MPY_DEEP_F16(act, wt, range)              \
    "{\n"                                                  \
    "    activation.hf = mxmem(" act ", " range "):deep\n" \
    "    weight.hf = mxmem(" wt ", " range ")\n"           \
    "}\n"

#define HMX_STORE_AFTER_F16(out, scale_reg) \
    "mxmem(" out ", " scale_reg "):after.hf = acc\n"

#define HMX_SET_BIAS(scales) \
    "bias = mxmem2(" scales ")\n"

#define HMX_CLRACC_F16() \
    "mxclracc.hf\n"

/* Initialise 256-byte aligned VTCM area with unit FP16 scale (1.0 = 0x3C00) and zero bias. */
static inline void hmx_mit_init_unit_scales(void *out_scales) {
    volatile HVX_Vector *pv = (volatile HVX_Vector *)out_scales;
    pv[0] = Q6_V_vsplat_R(0x00003C00u); /* scale = 1.0 fp16, out_bias = 0 */
    pv[1] = Q6_V_vzero();
}

static inline void hmx_mit_set_bias(const void *vtcm_scales) {
    asm volatile(HMX_SET_BIAS("%0") :: "r"(vtcm_scales) : "memory");
}

/*
 * Zero-copy strided interleave: reads rows [row0 .. row0+31] cols [k0 .. k0+511] directly from
 * 128B-aligned A_fp16[M x K] (zero-padding rows >= M) into 16 contiguous 2KB HMX tiles in VTCM.
 */
static inline void hmx_mit_interleave_act_32x512_direct(
    uint8_t * restrict vtcm_dst,
    const __fp16 * restrict a_fp16,
    uint32_t M,
    uint32_t K,
    uint32_t row0,
    uint32_t k0
) {
    const HVX_Vector vzero = Q6_V_vzero();
    for (uint32_t r1 = 0; r1 < 16U; r1++) {
        uint32_t ra = row0 + 2U * r1;
        uint32_t rb = ra + 1U;
        const HVX_Vector * restrict pv0 = (ra < M) ? (const HVX_Vector *)(a_fp16 + (size_t)ra * K + k0) : NULL;
        const HVX_Vector * restrict pv1 = (rb < M) ? (const HVX_Vector *)(a_fp16 + (size_t)rb * K + k0) : NULL;
        if (pv0 && pv1) {
            for (uint32_t cv = 0; cv < 8U; cv++) {
                HVX_VectorPair vp = Q6_W_vshuff_VVR(pv1[cv], pv0[cv], -2);
                ((HVX_Vector *)(vtcm_dst + (size_t)(2U * cv + 0U) * HMX_FP16_TILE_SIZE))[r1] = Q6_V_lo_W(vp);
                ((HVX_Vector *)(vtcm_dst + (size_t)(2U * cv + 1U) * HMX_FP16_TILE_SIZE))[r1] = Q6_V_hi_W(vp);
            }
        } else if (pv0) {
            for (uint32_t cv = 0; cv < 8U; cv++) {
                HVX_VectorPair vp = Q6_W_vshuff_VVR(vzero, pv0[cv], -2);
                ((HVX_Vector *)(vtcm_dst + (size_t)(2U * cv + 0U) * HMX_FP16_TILE_SIZE))[r1] = Q6_V_lo_W(vp);
                ((HVX_Vector *)(vtcm_dst + (size_t)(2U * cv + 1U) * HMX_FP16_TILE_SIZE))[r1] = Q6_V_hi_W(vp);
            }
        } else {
            for (uint32_t cv = 0; cv < 16U; cv++) {
                ((HVX_Vector *)(vtcm_dst + (size_t)cv * HMX_FP16_TILE_SIZE))[r1] = vzero;
            }
        }
    }
}

/*
 * Zero-copy strided BF16->FP16 + HMX interleave: reads rows [row0 .. row0+31] cols [k0 .. k0+511]
 * directly from 128B-aligned A_bf16[M x a_stride], converts BF16->FP16 and interleaves (row0, row1)
 * directly into 16 contiguous 2KB HMX FP16 tiles in VTCM.
 */
static inline void hmx_mit_interleave_act_bf16_32x512_direct(
    uint8_t * restrict vtcm_dst,
    const uint16_t * restrict a_bf16,
    uint32_t M,
    uint32_t a_stride,
    uint32_t row0,
    uint32_t k0
) {
    const HVX_Vector vzero = Q6_V_vzero();
    for (uint32_t r1 = 0; r1 < 16U; r1++) {
        uint32_t ra = row0 + 2U * r1;
        uint32_t rb = ra + 1U;
        const HVX_Vector * restrict pv0 = (ra < M) ? (const HVX_Vector *)(a_bf16 + (size_t)ra * a_stride + k0) : NULL;
        const HVX_Vector * restrict pv1 = (rb < M) ? (const HVX_Vector *)(a_bf16 + (size_t)rb * a_stride + k0) : NULL;
        if (pv0 && pv1) {
            for (uint32_t cv = 0; cv < 8U; cv++) {
                HVX_VectorPair p0 = Q6_W_vshuff_VVR(pv0[cv], vzero, -2);
                HVX_VectorPair p1 = Q6_W_vshuff_VVR(pv1[cv], vzero, -2);
                /* Use qf32 vadd with zero so exact 0.0f converts to exact 0.0f16 on Hexagon v81. */
                HVX_Vector q0_lo = Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(p0), vzero);
                HVX_Vector q0_hi = Q6_Vqf32_vadd_VsfVsf(Q6_V_hi_W(p0), vzero);
                HVX_Vector q1_lo = Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(p1), vzero);
                HVX_Vector q1_hi = Q6_Vqf32_vadd_VsfVsf(Q6_V_hi_W(p1), vzero);
                ((HVX_Vector *)(vtcm_dst + (size_t)(2U * cv + 0U) * HMX_FP16_TILE_SIZE))[r1] =
                    Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1_lo, q0_lo));
                ((HVX_Vector *)(vtcm_dst + (size_t)(2U * cv + 1U) * HMX_FP16_TILE_SIZE))[r1] =
                    Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1_hi, q0_hi));
            }
        } else if (pv0) {
            for (uint32_t cv = 0; cv < 8U; cv++) {
                HVX_VectorPair p0 = Q6_W_vshuff_VVR(pv0[cv], vzero, -2);
                HVX_Vector q0_lo = Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(p0), vzero);
                HVX_Vector q0_hi = Q6_Vqf32_vadd_VsfVsf(Q6_V_hi_W(p0), vzero);
                ((HVX_Vector *)(vtcm_dst + (size_t)(2U * cv + 0U) * HMX_FP16_TILE_SIZE))[r1] =
                    Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vzero, q0_lo));
                ((HVX_Vector *)(vtcm_dst + (size_t)(2U * cv + 1U) * HMX_FP16_TILE_SIZE))[r1] =
                    Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vzero, q0_hi));
            }
        } else {
            for (uint32_t cv = 0; cv < 16U; cv++) {
                ((HVX_Vector *)(vtcm_dst + (size_t)cv * HMX_FP16_TILE_SIZE))[r1] = vzero;
            }
        }
    }
}

/*
 * Hardware-pipelined deep HMX matmul: [32 x 32*n_k_tiles] @ [32*n_k_tiles x 32] -> [32 x 32].
 * Explicitly clears accumulator via mxclracc.hf, then streams up to 32 K-tiles (64 KB) per HMX packet.
 */
static inline void hmx_mit_mpy_deep_32x32(
    const uint8_t *vtcm_act,
    const uint8_t *vtcm_wgt,
    uint8_t *vtcm_out,
    uint32_t n_k_tiles
) {
    const __fp16 *act = (const __fp16 *)vtcm_act;
    const __fp16 *wgt = (const __fp16 *)vtcm_wgt;
    asm volatile(HMX_CLRACC_F16());
    uint32_t n_loops = n_k_tiles >> 5; /* / 32 */
    uint32_t rem     = n_k_tiles & 31U;
    for (uint32_t l = 0; l < n_loops; l++) {
        asm volatile(
            HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0")
            :
            : "r"(65535U), "r"(act), "r"(wgt)
        );
        act += 32U * HMX_FP16_TILE_N_ELMS;
        wgt += 32U * HMX_FP16_TILE_N_ELMS;
    }
    if (rem > 0) {
        uint32_t range = 2048U * rem - 1U;
        asm volatile(
            HMX_LOAD_MPY_DEEP_F16("%1", "%2", "%0")
            :
            : "r"(range), "r"(act), "r"(wgt)
        );
    }
    asm volatile(
        HMX_STORE_AFTER_F16("%0", "%1")
        :
        : "r"(vtcm_out), "r"(0)
        : "memory"
    );
}

/*
 * De-interleave two adjacent [32 x 32] HMX output tiles into contiguous [32 x 64] row-major FP16.
 */
static inline void hmx_mit_deinterleave_32x64(
    uint8_t * restrict dst_32x64,
    const uint8_t * restrict vtcm_out0,
    const uint8_t * restrict vtcm_out1
) {
    HVX_Vector * restrict vd = (HVX_Vector *)dst_32x64;
    const HVX_Vector * restrict t0 = (const HVX_Vector *)vtcm_out0;
    const HVX_Vector * restrict t1 = (const HVX_Vector *)vtcm_out1;
    for (uint32_t r1 = 0; r1 < 16U; r1++) {
        HVX_VectorPair vp = Q6_W_vdeal_VVR(t1[r1], t0[r1], -2);
        vd[2U * r1 + 0U] = Q6_V_lo_W(vp);
        vd[2U * r1 + 1U] = Q6_V_hi_W(vp);
    }
}

/*
 * Fused de-interleave + strided store directly into C_fp16[nrows x N] (no intermediate VTCM buffer).
 */
static inline void hmx_mit_deinterleave_store_32x64_strided(
    __fp16 * restrict dst_c,
    const uint8_t * restrict vtcm_out0,
    const uint8_t * restrict vtcm_out1,
    uint32_t N,
    uint32_t nrows
) {
    HVX_Vector * restrict vd = (HVX_Vector *)dst_c;
    const HVX_Vector * restrict t0 = (const HVX_Vector *)vtcm_out0;
    const HVX_Vector * restrict t1 = (const HVX_Vector *)vtcm_out1;
    uint32_t stride_v = N >> 6;
    uint32_t full_pairs = nrows >> 1;
    for (uint32_t r1 = 0; r1 < full_pairs; r1++) {
        HVX_VectorPair vp = Q6_W_vdeal_VVR(t1[r1], t0[r1], -2);
        vd[(size_t)(2U * r1 + 0U) * stride_v] = Q6_V_lo_W(vp);
        vd[(size_t)(2U * r1 + 1U) * stride_v] = Q6_V_hi_W(vp);
    }
    if (nrows & 1U) {
        uint32_t r1 = full_pairs;
        HVX_VectorPair vp = Q6_W_vdeal_VVR(t1[r1], t0[r1], -2);
        vd[(size_t)(2U * r1) * stride_v] = Q6_V_lo_W(vp);
    }
}

/*
 * Fused de-interleave + FP16->RNE-BF16 + strided store directly into C_bf16[nrows x c_stride].
 * Uses Q6_Wsf_vmpy_VhfVhf(t, 1.0) to simultaneously convert FP16->FP32 and separate even (row0)
 * and odd (row1) halfwords, then rounds FP32->BF16 (IEEE round-to-nearest-even) and packs via vpacko.
 */
static inline void hmx_mit_deinterleave_store_bf16_32x64_strided(
    uint16_t * restrict dst_c_bf16,
    const uint8_t * restrict vtcm_out0,
    const uint8_t * restrict vtcm_out1,
    uint32_t c_stride,
    uint32_t nrows
) {
    HVX_Vector * restrict vd = (HVX_Vector *)dst_c_bf16;
    const HVX_Vector * restrict t0 = (const HVX_Vector *)vtcm_out0;
    const HVX_Vector * restrict t1 = (const HVX_Vector *)vtcm_out1;
    const HVX_Vector vone = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector v7fff = Q6_V_vsplat_R(0x00007FFF);
    const HVX_Vector v1 = Q6_V_vsplat_R(0x00000001);
    uint32_t stride_v = c_stride >> 6;
    uint32_t full_pairs = nrows >> 1;
    for (uint32_t r1 = 0; r1 < full_pairs; r1++) {
#if __HVX_ARCH__ >= 79
        HVX_VectorPair p0 = Q6_Wsf_vmpy_VhfVhf(t0[r1], vone);
        HVX_VectorPair p1 = Q6_Wsf_vmpy_VhfVhf(t1[r1], vone);
        HVX_Vector r0_lo = Q6_V_lo_W(p0);
        HVX_Vector r0_hi = Q6_V_lo_W(p1);
        HVX_Vector r1_lo = Q6_V_hi_W(p0);
        HVX_Vector r1_hi = Q6_V_hi_W(p1);
#else
        HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(t0[r1], vone);
        HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(t1[r1], vone);
        HVX_Vector r0_lo = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p0));
        HVX_Vector r0_hi = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p1));
        HVX_Vector r1_lo = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p0));
        HVX_Vector r1_hi = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p1));
#endif
        r0_lo = Q6_Vw_vadd_VwVw(r0_lo, Q6_Vw_vadd_VwVw(v7fff, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(r0_lo, 16), v1)));
        r0_hi = Q6_Vw_vadd_VwVw(r0_hi, Q6_Vw_vadd_VwVw(v7fff, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(r0_hi, 16), v1)));
        vd[(size_t)(2U * r1 + 0U) * stride_v] = Q6_Vh_vpacko_VwVw(r0_hi, r0_lo);

        r1_lo = Q6_Vw_vadd_VwVw(r1_lo, Q6_Vw_vadd_VwVw(v7fff, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(r1_lo, 16), v1)));
        r1_hi = Q6_Vw_vadd_VwVw(r1_hi, Q6_Vw_vadd_VwVw(v7fff, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(r1_hi, 16), v1)));
        vd[(size_t)(2U * r1 + 1U) * stride_v] = Q6_Vh_vpacko_VwVw(r1_hi, r1_lo);
    }
    if (nrows & 1U) {
        uint32_t r1 = full_pairs;
#if __HVX_ARCH__ >= 79
        HVX_VectorPair p0 = Q6_Wsf_vmpy_VhfVhf(t0[r1], vone);
        HVX_VectorPair p1 = Q6_Wsf_vmpy_VhfVhf(t1[r1], vone);
        HVX_Vector r0_lo = Q6_V_lo_W(p0);
        HVX_Vector r0_hi = Q6_V_lo_W(p1);
#else
        HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(t0[r1], vone);
        HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(t1[r1], vone);
        HVX_Vector r0_lo = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p0));
        HVX_Vector r0_hi = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p1));
#endif
        r0_lo = Q6_Vw_vadd_VwVw(r0_lo, Q6_Vw_vadd_VwVw(v7fff, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(r0_lo, 16), v1)));
        r0_hi = Q6_Vw_vadd_VwVw(r0_hi, Q6_Vw_vadd_VwVw(v7fff, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(r0_hi, 16), v1)));
        vd[(size_t)(2U * r1) * stride_v] = Q6_Vh_vpacko_VwVw(r0_hi, r0_lo);
    }
}

#endif /* TF_HMX_MIT_KERNELS_H */
