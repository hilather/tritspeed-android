#ifndef TF_TS_CPU_INT8_H
#define TF_TS_CPU_INT8_H

/*
 * Piece 1: CPU integer-activation twinplane expert engine for answering (M = 1..2).
 *
 * Bit-exact against Piece 0 (ts_int8_ref.h) at every activation grain:
 *   - TS_INT8_GRAIN_PER_TOKEN
 *   - TS_INT8_GRAIN_PER_128
 *   - TS_INT8_GRAIN_PER_32
 *   - TS_INT8_GRAIN_PER_EXPERT_CALL
 *
 * Supports three weight layouts for comparison and sizing:
 *   - TS_CPU_LAYOUT_DIRECT (0): zero-copy arm64 NEON compare-mask + SDOT directly over compressed ptq1_0/ptq2_0 (0 extra RAM)
 *   - TS_CPU_LAYOUT_2BIT   (1): pre-unpacked 2-bit signed planes (34 B per 128-weight plane, 1.21x ptq2_0) + NEON SDOT
 *   - TS_CPU_LAYOUT_LUT243 (2): 256-entry 5-trit lookup table over compressed ptq1_0/ptq2_0 (0 extra RAM) + NEON SDOT
 */

#include <stddef.h>
#include <stdint.h>
#include "ts_int8_ref.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum TsCpuInt8Layout {
    TS_CPU_LAYOUT_DIRECT = 0,
    TS_CPU_LAYOUT_2BIT = 1,
    TS_CPU_LAYOUT_LUT243 = 2,
    TS_CPU_LAYOUT_INT8_REF = 3, /* sizing reference only (4.64x ptq2_0) */
    TS_CPU_LAYOUT_ZERO_SKIP = 4 /* Piece 4 (TF_VK_CPU_INT8_EXPERTS=2): add/sub activation-sum LUT + sign-mask zero-skip */
} TsCpuInt8Layout;

typedef struct TsCpuInt8Prof {
    uint64_t quant_ns;   /* rot_in + quant_in + rot_mid + quant_mid */
    uint64_t sum_ns;     /* integer dot products (gate_up + down) */
    uint64_t scale_ns;   /* per-group fp32 scale/acc + SiLU + bf16 store */
    uint64_t experts;    /* expert invocations completed on CPU */
} TsCpuInt8Prof;

/* Per-expert job description for batched multi-threaded CPU execution in stepPair (M=1..2). */
typedef struct TsCpuExpertJob {
    const uint8_t *record;     /* pointer to resident ptq1_0 / ptq2_0 record in cached memory */
    uint32_t planes;           /* 1 or 2 */
    uint32_t slot_t0;          /* output row index for token 0 (0..topk-1), or 0xFFFFFFFF if unused */
    uint32_t slot_t1;          /* output row index for token 1 (0..topk-1), or 0xFFFFFFFF if unused */
} TsCpuExpertJob;

/* Parse layout name ("direct", "2bit", "lut243"). Returns 0 on success. */
int ts_cpu_int8_layout_parse(const char *s, TsCpuInt8Layout *out);
const char *ts_cpu_int8_layout_name(TsCpuInt8Layout l);

/* Exact bytes per expert for each layout (gate_up + down). */
size_t ts_cpu_int8_layout_bytes(uint32_t d_model, uint32_t d_ff, uint32_t planes, TsCpuInt8Layout layout);

/* Pack a raw ptq1_0/ptq2_0 matrix [rows x K] into the 2-bit signed plane layout (34 B per 128w plane). */
size_t ts_cpu_int8_pack_2bit(
    const uint8_t *ptq_src,
    uint32_t rows,
    uint32_t K,
    uint32_t planes,
    uint8_t *dst_2bit
);

/* Persistent worker-pool context for low-latency CPU expert execution. */
typedef struct TsCpuInt8Ctx TsCpuInt8Ctx;

TsCpuInt8Ctx *ts_cpu_int8_create(uint32_t n_threads, uint32_t d_model, uint32_t d_ff);
void ts_cpu_int8_destroy(TsCpuInt8Ctx *ctx);

/*
 * Run a single expert for M tokens (1 <= M <= 2) with chosen grain and layout -> y_f32[M x d_model].
 * Bit-exact against Piece 0 int8_expert_ref_batch.
 * If rec_2bit_gu / rec_2bit_dn are non-NULL and layout == TS_CPU_LAYOUT_2BIT, uses pre-packed 2-bit buffers;
 * otherwise unpacks on the fly into scratch.
 */
int ts_cpu_int8_run_expert_f32(
    TsCpuInt8Ctx *ctx,
    const uint16_t *x_bf16,
    uint32_t M,
    uint32_t x_stride,
    const TsExpertRecord *record,
    TsInt8Grain grain,
    TsCpuInt8Layout layout,
    const uint8_t *rec_2bit_gu,
    const uint8_t *rec_2bit_dn,
    float *y_f32,
    uint32_t y_stride,
    TsCpuInt8Prof *prof
);

/*
 * Execute a list of CPU-assigned experts for a 1- or 2-token answering step and write BF16 outputs
 * directly into the disjoint slot rows of b_moe_ys:
 *   - token 0 slot s0 -> ys_bf16[s0 * d_model ..]
 *   - token 1 slot s1 -> ys_bf16[(topk + s1) * d_model ..]
 * Designed to execute concurrently with GPU execution of the remaining experts + shared expert.
 */
int ts_cpu_int8_run_step_jobs(
    TsCpuInt8Ctx *ctx,
    const uint16_t *x_bf16,    /* [vectors x d_model] from b_mixed */
    uint32_t vectors,          /* 1 or 2 */
    uint32_t d_model,
    uint32_t d_ff,
    uint32_t topk,
    uint32_t rot_in_dim,
    uint32_t rot_mid_dim,
    const int8_t *signs_in,
    const int8_t *signs_mid,
    TsInt8Grain grain,
    TsCpuInt8Layout layout,
    const TsCpuExpertJob *jobs,
    uint32_t n_jobs,
    uint16_t *ys_bf16,         /* b_moe_ys [vectors * topk * d_model] */
    TsCpuInt8Prof *prof
);

#ifdef __cplusplus
}
#endif

#endif /* TF_TS_CPU_INT8_H */
