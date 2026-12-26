#ifndef TF_TS_HMX_INT8_H
#define TF_TS_HMX_INT8_H

/*
 * Piece 2: NPU (Hexagon v81 HMX INT8) twinplane expert path for reading (prefill).
 *
 * Switch (default OFF -> default path byte-for-byte hash-identical):
 *   TF_VK_HMX_INT8_EXPERTS=1      : enable NPU int8 expert path for reading experts with M >= min_m
 *   TF_VK_INT8_GRAIN=<grain>      : activation quant grain (per_token | per_128 | per_32 | per_expert_call)
 *   TF_VK_HMX_INT8_MIN_M=<int>    : minimum rows-per-expert cutoff to offload to NPU (default 16)
 *   TF_VK_HMX_INT8_PASS_MODE=<m>  : 0 = two_pass (default), 1 = interleaved dual-acc planes
 *
 * Memory plumbing:
 *   - Probes zero-copy dma-buf import of GPU cache allocations at init.
 *   - Automatically falls back to a reusable 4 MiB double-buffered ION staging pool
 *     (0.5% of the 780 MiB reading reserve; zero impact on expert cache slot count).
 */

#include <stddef.h>
#include <stdint.h>
#include "ts_int8_ref.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum TsHmxInt8PassMode {
    TS_HMX_PASS_TWO_PASS = 0,
    TS_HMX_PASS_INTERLEAVED = 1
} TsHmxInt8PassMode;

typedef struct TsHmxInt8Prof {
    uint64_t quant_ns;        /* input rot + int8 quant + mid rot + mid quant */
    uint64_t stage_ns;        /* ION weight staging copy (0 when zero-copy dma-buf active) */
    uint64_t dsp_sum_ns;      /* FastRPC + DSP wall time (HMX int8 matmul + readout + prep) */
    uint64_t scale_ns;        /* host BF16 scatter / fallback scale-accumulate */
    uint64_t sync_ns;         /* host/DSP/GPU sync wait */
    uint64_t dsp_prep_in_kcyc;  /* DSP upcycle >> 10: input H128 + quant */
    uint64_t dsp_unpack_kcyc;   /* DSP upcycle >> 10: pack_act + HVX weight unpack + wait */
    uint64_t dsp_hmx_kcyc;      /* DSP upcycle >> 10: HMX mpy + drain */
    uint64_t dsp_readout_kcyc;  /* DSP upcycle >> 10: HVX Vsf scale-acc + VTCM flush */
    uint64_t dsp_prep_mid_kcyc; /* DSP upcycle >> 10: exact SiLU + rot_mid + quant + bf16 */
    uint32_t npu_experts;     /* experts executed on NPU */
    uint32_t gpu_experts;     /* experts kept on GPU (< min_m) */
    uint32_t npu_rows;        /* total token-rows executed on NPU */
    uint32_t zero_copy_ok;    /* 1 if dma-buf zero-copy succeeded, 0 if using ION staging */
    uint32_t rpc_calls;       /* total FastRPC invocations executed */
    uint32_t selftest_status; /* 0=n/a, 1=HMX exact adj0, 2=HMX exact adj-128, 3=HMX fail->HVX, 4=HVX */
} TsHmxInt8Prof;

typedef struct TsHmxBatchExpert {
    const uint8_t *record;      /* resident ptq1_0 / ptq2_0 expert record */
    uint32_t planes;            /* 1 or 2 */
    const uint32_t *pairs_xy;   /* [M x 2]: (tok_idx, out_row_idx) */
    uint32_t M;                 /* rows routed to this expert */
} TsHmxBatchExpert;

/*
 * Exact host-side model of the Hexagon HMX INT8 unsigned-activation + signed-trit + uh:2x1 readout
 * + HVX per-group fp32 scale-accumulate pipeline.
 *
 * Used by:
 *   1. Host unit tests (tests/ts_hmx_int8_test.c) to prove 0 ULP bit-exactness vs Piece 0 across all 4 grains.
 *   2. Deterministic DSP/host equivalence checking during phone bring-up.
 */
int ts_hmx_int8_sim_expert_f32(
    const uint16_t *x_bf16,
    uint32_t M,
    uint32_t x_stride,
    const TsExpertRecord *record,
    TsInt8Grain grain,
    TsHmxInt8PassMode pass_mode,
    float *y_f32,
    uint32_t y_stride,
    TsHmxInt8Prof *prof
);

/* Host model of lossless 1-pass merge64 (w = clamp(64*t0 + round(64*d1/d0)*t1, -127, 127), p=6 shift). */
int ts_hmx_int8_sim_expert_merge64_f32(
    const uint16_t *x_bf16,
    uint32_t M,
    uint32_t x_stride,
    const TsExpertRecord *record,
    TsInt8Grain grain,
    int simulate_hmx_shift6,
    float *y_f32,
    uint32_t y_stride,
    TsHmxInt8Prof *prof
);

/*
 * PR D: Single-call batched fused-expert NPU INT8 execution (Method 6: gemm_ts_int8_batch).
 * Packs experts into reusable ION staging (default 32 MiB via TF_VK_HMX_INT8_BATCH_MB),
 * runs input H128 rot+quant ONCE on DSP HVX, and executes gate_up -> SiLU+rot_mid+quant -> down -> BF16
 * across all batched experts inside ONE FastRPC call.
 */
int ts_hmx_int8_run_batch_bf16(
    const uint16_t *x_all_bf16,     /* b_moe_x_mb [n_tok x d_model] */
    uint32_t n_tok,
    const TsHmxBatchExpert *experts,
    uint32_t n_experts,
    uint32_t d_model,
    uint32_t d_ff,
    uint32_t rot_in_dim,
    uint32_t rot_mid_dim,
    const int8_t *signs_in,
    const int8_t *signs_mid,
    TsInt8Grain grain,
    TsHmxInt8PassMode pass_mode,
    int merge64,
    uint16_t *ys_all_bf16,          /* b_moe_ys_mb [n_tok * topk x d_model] */
    TsHmxInt8Prof *prof
);

/*
 * Runtime entry point called by vk_engine.zig prefillChunk when TF_VK_HMX_INT8_EXPERTS=1.
 * Initializes reusable 4 MiB ION staging (or zero-copy dma-buf registration) on first use.
 * Returns 0 if ready, non-zero if unavailable (caller safely falls back to GPU MB path).
 */
int ts_hmx_int8_init(uint32_t d_model, uint32_t d_ff, int *out_zero_copy_ok);
void ts_hmx_int8_shutdown(void);

/*
 * Run one grouped reading expert (M tokens gathered from b_moe_x_mb -> scattered to b_moe_ys_mb).
 * pairs_xy holds M (tok_idx, out_row_idx) uint32 pairs matching vk_engine.zig's PAIRS layout.
 * Writes BF16 outputs directly to ys_bf16[pairs_xy[2*m+1] * d_model ..].
 */
int ts_hmx_int8_run_expert_grouped_bf16(
    const uint16_t *x_all_bf16,     /* b_moe_x_mb [n_tok x d_model] */
    const uint32_t *pairs_xy,       /* [M x 2]: (tok_idx, out_row_idx) */
    uint32_t M,
    const uint8_t *record,          /* resident ptq1_0 / ptq2_0 expert record */
    uint32_t planes,                /* 1 or 2 */
    uint32_t d_model,
    uint32_t d_ff,
    uint32_t rot_in_dim,
    uint32_t rot_mid_dim,
    const int8_t *signs_in,
    const int8_t *signs_mid,
    TsInt8Grain grain,
    TsHmxInt8PassMode pass_mode,
    uint16_t *ys_all_bf16,          /* b_moe_ys_mb [n_tok * topk x d_model] */
    TsHmxInt8Prof *prof
);

#ifdef __cplusplus
}
#endif

#endif /* TF_TS_HMX_INT8_H */
