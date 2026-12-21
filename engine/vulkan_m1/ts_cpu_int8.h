#ifndef TF_TS_CPU_INT8_H
#define TF_TS_CPU_INT8_H

/*
 * Piece 1 + Priority 1 CPU optimizations: CPU integer-activation twinplane expert engine (M = 1..2).
 *
 * Bit-exact (0 ULP) against Piece 0 (ts_int8_ref.h) at every activation grain:
 *   - TS_INT8_GRAIN_PER_TOKEN
 *   - TS_INT8_GRAIN_PER_128
 *   - TS_INT8_GRAIN_PER_32
 *   - TS_INT8_GRAIN_PER_EXPERT_CALL
 *
 * Layouts:
 *   - TS_CPU_LAYOUT_DIRECT    (0): zero-copy arm64 NEON compare-mask + SDOT/I8MM directly over raw ptq1_0/ptq2_0 (0 extra RAM)
 *   - TS_CPU_LAYOUT_2BIT      (1): pre-unpacked 2-bit signed planes (34 B/plane, 1.21x ptq2_0) + NEON SDOT/I8MM
 *   - TS_CPU_LAYOUT_LUT243    (2): 256-entry 5-trit LUT over raw ptq1_0/ptq2_0 (0 extra RAM)
 *   - TS_CPU_LAYOUT_INT8_REF  (3): sizing reference only (4.64x ptq2_0)
 *   - TS_CPU_LAYOUT_ZERO_SKIP (4): Piece 4 activation-sum LUT + sign-mask zero-skip (0 extra RAM)
 *   - TS_CPU_LAYOUT_TBL16     (5): lossless 3-trit sign-magnitude (ptq3_sm, [sign:1|mag:4], 14 mags <= 16)
 *                                  + in-register 16-entry NEON vqtbl1q_s8 LUT (zero weight changes, 0 ULP)
 *
 * Default-off Priority 1 optimizations (TF_VK_CPU_INT8_OPT=1 or ts_cpu_int8_set_opt(ctx, 1)):
 *   - One expert per big core (expert-level work stealing, 1 wakeup/layer instead of 8+)
 *   - Lock-free hybrid atomic spin-then-futex worker barrier
 *   - 4-row register blocking + non-temporal prefetch + register-only NEON tail
 *   - Runtime FEAT_I8MM (SMMLA / vmmlaq_s32) for M=2 with automatic SDOT fallback
 *   - NEON H128 FWHT + NEON hardware RNE quantize (vcvtnq_s32_f32)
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
    TS_CPU_LAYOUT_ZERO_SKIP = 4, /* Piece 4: add/sub activation-sum LUT + sign-mask zero-skip */
    TS_CPU_LAYOUT_TBL16 = 5      /* Lossless 3-trit sign-magnitude (ptq3_sm) + 16-entry NEON vqtbl1q_s8 LUT */
} TsCpuInt8Layout;

typedef struct TsCpuInt8Prof {
    uint64_t quant_ns;    /* rot_in + quant_in + rot_mid + quant_mid */
    uint64_t unpack_ns;   /* weight layout pack/cache-fill + per-expert LUT build */
    uint64_t dot_ns;      /* integer dot products + scale/acc (gate_up + down) */
    uint64_t sum_ns;      /* legacy alias: integer dot products (gate_up + down) */
    uint64_t scale_ns;    /* per-group fp32 scale/acc + SiLU + bf16 store */
    uint64_t experts;     /* expert invocations completed on CPU */
    uint64_t pack_hits;   /* resident pre-packed slot cache hits (2bit/tbl16) */
    uint64_t pack_misses; /* pre-packed slot cache fills (2bit/tbl16) */
} TsCpuInt8Prof;

/* Per-expert job description for batched multi-threaded CPU execution in stepPair (M=1..2). */
typedef struct TsCpuExpertJob {
    const uint8_t *record;     /* pointer to resident ptq1_0 / ptq2_0 record in cached memory */
    uint32_t planes;           /* 1 or 2 */
    uint32_t slot_t0;          /* output row index for token 0 (0..topk-1), or 0xFFFFFFFF if unused */
    uint32_t slot_t1;          /* output row index for token 1 (0..topk-1), or 0xFFFFFFFF if unused */
    uint64_t slot_key;         /* unique nonzero resident expert key for pre-packed slot cache (0 = uncached) */
} TsCpuExpertJob;

/* Parse layout name ("direct", "2bit", "lut243", "zero_skip", "tbl16", "ptq3_sm"). Returns 0 on success. */
int ts_cpu_int8_layout_parse(const char *s, TsCpuInt8Layout *out);
const char *ts_cpu_int8_layout_name(TsCpuInt8Layout l);

/* Exact bytes per expert for each layout (gate_up + down). */
size_t ts_cpu_int8_layout_bytes(uint32_t d_model, uint32_t d_ff, uint32_t planes, TsCpuInt8Layout layout);

/* Runtime check for ARM64 FEAT_I8MM (SMMLA). Returns 1 if supported and not disabled via TF_VK_CPU_INT8_I8MM=0. */
int ts_cpu_int8_has_i8mm(void);

/* Pack a raw ptq1_0/ptq2_0 matrix [rows x K] into the 2-bit signed plane layout (34 B per 128w plane). */
size_t ts_cpu_int8_pack_2bit(
    const uint8_t *ptq_src,
    uint32_t rows,
    uint32_t K,
    uint32_t planes,
    uint8_t *dst_2bit
);

/*
 * Pack a raw ptq1_0/ptq2_0 matrix [rows x K] losslessly into 16-row-tiled 3-trit sign-magnitude
 * (ptq3_sm: [sign<<7 | mag], 14 magnitudes in [0..13] <= 16, 44 codes/128w = 11 codes/32w sub-block,
 * 736 B per 16-row x 128w plane = 46 B/plane). Changes ZERO weights; 0 ULP bit-exact for all 4 grains.
 * Compact 5-bit wire equivalent is 30 B/plane (1.07x raw ptq2_0).
 */
size_t ts_cpu_int8_ptq3_sm_bytes(uint32_t rows, uint32_t K, uint32_t planes);
size_t ts_cpu_int8_pack_ptq3_sm(
    const uint8_t *ptq_src,
    uint32_t rows,
    uint32_t K,
    uint32_t planes,
    uint8_t *dst_sm
);

/* Persistent worker-pool context for low-latency CPU expert execution. */
typedef struct TsCpuInt8Ctx TsCpuInt8Ctx;

TsCpuInt8Ctx *ts_cpu_int8_create(uint32_t n_threads, uint32_t d_model, uint32_t d_ff);
void ts_cpu_int8_destroy(TsCpuInt8Ctx *ctx);

/* Explicitly toggle Priority 1 optimizations (default: read from TF_VK_CPU_INT8_OPT env, default 0). */
void ts_cpu_int8_set_opt(TsCpuInt8Ctx *ctx, int opt_enabled);
int ts_cpu_int8_get_opt(const TsCpuInt8Ctx *ctx);

/* Enable or disable big-core thread pinning via sched_setaffinity (Linux/Android). */
void ts_cpu_int8_set_pin(TsCpuInt8Ctx *ctx, int pin_enabled);
int ts_cpu_int8_get_pin(const TsCpuInt8Ctx *ctx);

/* Eagerly pre-pack a resident expert into the context's fixed-budget slot-pack cache (for 2bit / tbl16). */
int ts_cpu_int8_prepack_slot(
    TsCpuInt8Ctx *ctx,
    uint64_t slot_key,
    const uint8_t *record,
    uint32_t planes,
    TsCpuInt8Layout layout
);

/*
 * Run a single expert for M tokens (1 <= M <= 2) with chosen grain and layout -> y_f32[M x d_model].
 * Bit-exact against Piece 0 int8_expert_ref_batch.
 * If rec_packed_gu / rec_packed_dn are non-NULL and layout is TS_CPU_LAYOUT_2BIT or TS_CPU_LAYOUT_TBL16,
 * uses the pre-packed buffers; otherwise packs on the fly into scratch.
 */
int ts_cpu_int8_run_expert_f32(
    TsCpuInt8Ctx *ctx,
    const uint16_t *x_bf16,
    uint32_t M,
    uint32_t x_stride,
    const TsExpertRecord *record,
    TsInt8Grain grain,
    TsCpuInt8Layout layout,
    const uint8_t *rec_packed_gu,
    const uint8_t *rec_packed_dn,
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
