/*
 * Off-phone Hexagon v81 HMX sub-byte weight proofs (DO NOT integrate into engine runtime
 * until on-phone silicon probe confirms V81 HMX accepts each sub-byte instruction).
 *
 * Proof 1: 4-bit signed nibble weight.n:2x (v73+ / v81)
 *   - Packs two ternary trits {-1=0xF, 0=0x0, +1=0x1} per byte (2x weight density, 2x rate).
 *   - Paired packet: { activation.ub = mxmem(a, r_a):deep; weight.n = mxmem(w, r_w):2x }
 *
 * Proof 2: 2-bit weight.sc (signed 2-bit) and weight.c (unsigned 2-bit)
 *   - weight.sc packs four signed trits {-1=0b11, 0=0b00, +1=0b01} per byte (4x weight density).
 *   - weight.c packs four shifted unsigned trits {0, 1, 2} = t + 1 per byte; exact signed dot
 *     recovered via sum(q_u * (t+1)) - sum(q_u) - 128*sum(t) = sum(q_i * t).
 *   - Paired packets:
 *       { activation.ub = mxmem(a, r_a):deep; weight.sc = mxmem(w, r_w) }
 *       { activation.ub = mxmem(a, r_a):deep; weight.c  = mxmem(w, r_w) }
 *
 * FP8 dropped per audit: 3 mantissa bits vs ~7 bits for INT8 per-128; only revisit if 2x rate proven.
 */

#ifndef TF_HMX_V81_SUBBYTE_PROOF_H
#define TF_HMX_V81_SUBBYTE_PROOF_H

#include <stdint.h>
#include <stddef.h>

#if defined(__hexagon__)

static inline void hmx_v81_proof_weight_n_2x(
    const uint8_t *vtcm_act_u8,
    const uint8_t *vtcm_wgt_n4,
    const uint8_t *vtcm_bias_hi,
    const uint8_t *vtcm_bias_lo,
    uint8_t *vtcm_out_hi,
    uint8_t *vtcm_out_lo
) {
    const uint32_t a_rng = 8191U;
    const uint32_t w_rng = 2047U; /* half byte footprint vs weight.b */
    const uint32_t out_cm_rng = 0x3FU << 5U;
    const uint32_t cvt_hi = (1U << 15) | (0U << 12) | 1U;
    const uint32_t cvt_lo = (1U << 15) | (1U << 12) | (1U << 1);
    uint32_t b0 = ((uint32_t)(uintptr_t)vtcm_bias_hi & ~255U) | 0U;
    uint32_t b1 = ((uint32_t)(uintptr_t)vtcm_bias_lo & ~255U) | 1U;
    asm volatile("bias = mxmem2(%0)\n" :: "r"(b0) : "memory");
    asm volatile("bias = mxmem2(%0)\n" :: "r"(b1) : "memory");
    asm volatile("mxclracc\n" ::: "memory");
    asm volatile(
        "{\n"
        "    activation.ub = mxmem(%0, %1):deep\n"
        "    weight.n = mxmem(%2, %3):2x\n"
        "}\n"
        :: "r"(vtcm_act_u8), "r"(a_rng), "r"(vtcm_wgt_n4), "r"(w_rng)
        : "memory"
    );
    asm volatile(
        "cvt.ub = acc(%0)\n"
        "mxmem(%2, %4):cm = cvt\n"
        "cvt.ub = acc(%1)\n"
        "mxmem(%3, %4):cm = cvt\n"
        :: "r"(cvt_hi), "r"(cvt_lo), "r"(vtcm_out_hi), "r"(vtcm_out_lo), "r"(out_cm_rng)
        : "memory"
    );
}

static inline void hmx_v81_proof_weight_sc_2bit(
    const uint8_t *vtcm_act_u8,
    const uint8_t *vtcm_wgt_sc2,
    const uint8_t *vtcm_bias_hi,
    const uint8_t *vtcm_bias_lo,
    uint8_t *vtcm_out_hi,
    uint8_t *vtcm_out_lo
) {
    const uint32_t a_rng = 8191U;
    const uint32_t w_rng = 1023U; /* quarter byte footprint vs weight.b */
    const uint32_t out_cm_rng = 0x3FU << 5U;
    const uint32_t cvt_hi = (1U << 15) | (0U << 12) | 1U;
    const uint32_t cvt_lo = (1U << 15) | (1U << 12) | (1U << 1);
    uint32_t b0 = ((uint32_t)(uintptr_t)vtcm_bias_hi & ~255U) | 0U;
    uint32_t b1 = ((uint32_t)(uintptr_t)vtcm_bias_lo & ~255U) | 1U;
    asm volatile("bias = mxmem2(%0)\n" :: "r"(b0) : "memory");
    asm volatile("bias = mxmem2(%0)\n" :: "r"(b1) : "memory");
    asm volatile("mxclracc\n" ::: "memory");
    asm volatile(
        "{\n"
        "    activation.ub = mxmem(%0, %1):deep\n"
        "    weight.sc = mxmem(%2, %3)\n"
        "}\n"
        :: "r"(vtcm_act_u8), "r"(a_rng), "r"(vtcm_wgt_sc2), "r"(w_rng)
        : "memory"
    );
    asm volatile(
        "cvt.ub = acc(%0)\n"
        "mxmem(%2, %4):cm = cvt\n"
        "cvt.ub = acc(%1)\n"
        "mxmem(%3, %4):cm = cvt\n"
        :: "r"(cvt_hi), "r"(cvt_lo), "r"(vtcm_out_hi), "r"(vtcm_out_lo), "r"(out_cm_rng)
        : "memory"
    );
}

static inline void hmx_v81_proof_weight_c_2bit(
    const uint8_t *vtcm_act_u8,
    const uint8_t *vtcm_wgt_u2,
    const uint8_t *vtcm_bias_hi,
    const uint8_t *vtcm_bias_lo,
    uint8_t *vtcm_out_hi,
    uint8_t *vtcm_out_lo
) {
    const uint32_t a_rng = 8191U;
    const uint32_t w_rng = 1023U;
    const uint32_t out_cm_rng = 0x3FU << 5U;
    const uint32_t cvt_hi = (1U << 15) | (0U << 12) | 1U;
    const uint32_t cvt_lo = (1U << 15) | (1U << 12) | (1U << 1);
    uint32_t b0 = ((uint32_t)(uintptr_t)vtcm_bias_hi & ~255U) | 0U;
    uint32_t b1 = ((uint32_t)(uintptr_t)vtcm_bias_lo & ~255U) | 1U;
    asm volatile("bias = mxmem2(%0)\n" :: "r"(b0) : "memory");
    asm volatile("bias = mxmem2(%0)\n" :: "r"(b1) : "memory");
    asm volatile("mxclracc\n" ::: "memory");
    asm volatile(
        "{\n"
        "    activation.ub = mxmem(%0, %1):deep\n"
        "    weight.c = mxmem(%2, %3)\n"
        "}\n"
        :: "r"(vtcm_act_u8), "r"(a_rng), "r"(vtcm_wgt_u2), "r"(w_rng)
        : "memory"
    );
    asm volatile(
        "cvt.ub = acc(%0)\n"
        "mxmem(%2, %4):cm = cvt\n"
        "cvt.ub = acc(%1)\n"
        "mxmem(%3, %4):cm = cvt\n"
        :: "r"(cvt_hi), "r"(cvt_lo), "r"(vtcm_out_hi), "r"(vtcm_out_lo), "r"(out_cm_rng)
        : "memory"
    );
}

#endif /* __hexagon__ */

#endif /* TF_HMX_V81_SUBBYTE_PROOF_H */
