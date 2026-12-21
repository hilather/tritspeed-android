#ifndef TF_TS_INT8_REF_H
#define TF_TS_INT8_REF_H

/*
 * Host-side C reference for integer-activation twinplane (ptq1_0 / ptq2_0) routed experts.
 *
 * Arithmetic contract (every CPU / NPU / GPU integer expert backend must match bit-for-bit):
 *
 * 1. Rotation (blockwise signed Walsh-Hadamard, matching ts_rot_body.glsl):
 *    - Input x_bf16[M, d_model] is widened to IEEE-754 fp32 via (u32)bits << 16.
 *    - Split into blocks of rot_in_dim (power of 2, 128..2048); multiply by signs_in[0..rot_in_dim-1]
 *      (values +1 or -1; NULL means all +1), apply in-place Sylvester FWHT butterfly for
 *      h = 1, 2, ..., rot_in_dim/2 (a+b, a-b), then multiply by inv_sqrt_n = 1.0f / sqrtf((float)rot_in_dim).
 *    - Same for h_f32[M, d_ff] before down_proj using rot_mid_dim and signs_mid.
 *
 * 2. Symmetric INT8 activation quantization (round-to-nearest-even, clamp [-127, +127]):
 *    - Grain selects the slice over which absmax = max |v_i| is computed:
 *        TS_INT8_GRAIN_PER_TOKEN       : one scale per token across all K elements.
 *        TS_INT8_GRAIN_PER_128         : one scale per 128-element group (K/128 per token).
 *        TS_INT8_GRAIN_PER_32          : one scale per 32-element block (K/32 per token).
 *        TS_INT8_GRAIN_PER_EXPERT_CALL : one scale across all M*K elements in the expert call.
 *    - If absmax == 0.0f (or non-finite): scale = 0.0f, inv_scale = 0.0f, all q[i] = 0.
 *    - Otherwise:
 *        scale     = absmax / 127.0f   (IEEE-754 fp32)
 *        inv_scale = 127.0f / absmax   (IEEE-754 fp32)
 *        q[i]      = clamp_s8_127(rne_f32_to_i32(v[i] * inv_scale))
 *      where rne_f32_to_i32 is exact IEEE-754 round-to-nearest-even (ties to even), independent
 *      of hardware rounding mode or FMA contraction.
 *
 * 3. Exact integer sums & fixed float accumulation order (FP_CONTRACT OFF, no fused FMA):
 *    - Weight blocks are 128 weights per group (nb = K / 128), 1 plane (ptq1_0, 28 B) or
 *      2 planes (ptq2_0, 56 B = plane 0 then plane 1). Each plane has trits t in {-1, 0, +1}
 *      in ts_gears.zig ptqPlane() order and fp16 scale d decoded to IEEE-754 fp32.
 *    - For PER_TOKEN, PER_128, PER_EXPERT_CALL (constant s_act per 128-group b):
 *        acc = 0.0f
 *        for b = 0 .. nb-1:
 *          for p = 0 .. n_planes-1:
 *            int32_t sum = sum_{i=0..127} (int32_t)t[p][i] * (int32_t)q[b*128 + i]  // |sum| <= 16256
 *            acc = acc + ((float)sum * (d[p] * s_act_b))
 *    - For PER_32 (four activation scales s_act[b*4 + sb] inside each 128-group b):
 *        acc = 0.0f
 *        for b = 0 .. nb-1:
 *          for p = 0 .. n_planes-1:
 *            for sb = 0 .. 3:
 *              int32_t sum32 = sum_{j=0..31} (int32_t)t[p][sb*32 + j] * (int32_t)q[b*128 + sb*32 + j]
 *              acc = acc + ((float)sum32 * (d[p] * s_act[b*4 + sb]))
 *
 * 4. Gate/Up -> SiLU*mul -> rot_mid -> second int8 quant -> Down:
 *    - g = dot(gate_row, xr_q), u = dot(up_row, xr_q)
 *    - h[r] = tf_silu(g) * u, where tf_silu(z) = (z < 0 ? z * expf(-fabsf(z)) : z) / (1 + expf(-fabsf(z)))
 *    - hr = rot_mid(h)
 *    - quantize hr at the same grain -> hr_q, s_hr
 *    - y_f32[c] = dot(down_row, hr_q)
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum TsInt8Grain {
    TS_INT8_GRAIN_PER_TOKEN = 0,
    TS_INT8_GRAIN_PER_128 = 1,
    TS_INT8_GRAIN_PER_32 = 2,
    TS_INT8_GRAIN_PER_EXPERT_CALL = 3
} TsInt8Grain;

typedef struct TsExpertRecord {
    const uint8_t *gate_up;      /* 2 * d_ff rows of d_model weights (gate rows then up rows) */
    const uint8_t *down;         /* d_model rows of d_ff weights */
    uint32_t d_model;            /* multiple of 128 */
    uint32_t d_ff;               /* multiple of 128 */
    uint32_t gate_up_planes;     /* 1 (ptq1_0) or 2 (ptq2_0) */
    uint32_t down_planes;        /* 1 (ptq1_0) or 2 (ptq2_0) */
    uint32_t rot_in_dim;         /* power of 2 in [128, 2048], divides d_model (0 = no rotation) */
    uint32_t rot_mid_dim;        /* power of 2 in [128, 2048], divides d_ff (0 = no rotation) */
    const int8_t *signs_in;      /* rot_in_dim values in {-1, +1}, or NULL for all +1 */
    const int8_t *signs_mid;     /* rot_mid_dim values in {-1, +1}, or NULL for all +1 */
} TsExpertRecord;

typedef struct TsInt8RefOpts {
    int bypass_quant;            /* if non-zero: do not scale/quantize; cast integer-valued inputs directly to int8 with scale=1 */
    int64_t *gate_sums_out;      /* optional: captures exact int32 sums [M * d_ff * (d_model/128) * gate_up_planes] (or *4 for PER_32) */
    int64_t *up_sums_out;        /* optional: same for up rows */
    int64_t *down_sums_out;      /* optional: captures exact int32 sums [M * d_model * (d_ff/128) * down_planes] (or *4 for PER_32) */
} TsInt8RefOpts;

/* Parse grain name ("per_token"|"token"|"0", "per_128"|"128"|"1", "per_32"|"32"|"2", "per_expert_call"|"per_call"|"call"|"3"). */
int ts_int8_grain_parse(const char *s, TsInt8Grain *out);
const char *ts_int8_grain_name(TsInt8Grain g);

/* Exact scalar conversion helpers matching common.glsl and ts_gears.zig. */
float ts_bf16_to_f32(uint16_t bits);
uint16_t ts_f32_to_bf16_rne(float x);
float ts_fp16_to_f32(uint16_t bits);
int8_t ts_f32_to_i8_rne_clamp127(float x);
float ts_silu_f32(float x);

/* Extract 128 signed trits {-1, 0, +1} and fp32 scale from a 28-byte ptq1_0 plane block. */
float ts_ptq1_extract_trits(const uint8_t *plane_28b, int8_t trits_out[128]);

/* Decode a full row of ptq1_0 (planes=1) or ptq2_0 (planes=2) blocks to fp32 (matches ts_gears.zig). */
void ts_ptq_decode_row_f32(const uint8_t *row_bytes, uint32_t k, uint32_t planes, float *out_f32);

/* Blockwise signed Hadamard rotation (matches ts_rot_body.glsl). */
void ts_rot_bf16_to_f32(
    const uint16_t *in_bf16,
    uint32_t len,
    uint32_t rot_dim,
    const int8_t *signs,
    float *out_f32
);
void ts_rot_f32(
    const float *in_f32,
    uint32_t len,
    uint32_t rot_dim,
    const int8_t *signs,
    float *out_f32
);

/* Number of fp32 scales needed per token (or total for PER_EXPERT_CALL) for shape [M x K]. */
uint32_t ts_int8_scale_count(uint32_t M, uint32_t K, TsInt8Grain grain);

/*
 * Quantize a batch of M rotated activation vectors [M x K] (row stride K) to int8 + fp32 scales.
 * For PER_TOKEN:       scales_out has M entries (scales_out[m]).
 * For PER_128:         scales_out has M * (K / 128) entries (scales_out[m * (K/128) + b]).
 * For PER_32:          scales_out has M * (K / 32)  entries (scales_out[m * (K/32) + sb]).
 * For PER_EXPERT_CALL: scales_out has 1 entry (scales_out[0]).
 */
void ts_int8_quantize_batch(
    const float *x_f32,
    uint32_t M,
    uint32_t K,
    TsInt8Grain grain,
    int8_t *q_out,
    float *scales_out
);

/*
 * Exact integer-activation dot product of one ptq1_0 / ptq2_0 weight row against quantized activations
 * for token index `tok_idx` within a batch quantized with `grain`.
 * If sums_out != NULL, writes each integer partial sum (1 per (block, plane), or 4 per (block, plane) for PER_32).
 */
float ts_int8_dot_row_ptq(
    const uint8_t *row_bytes,
    uint32_t K,
    uint32_t planes,
    const int8_t *q_row,
    const float *tok_scales,
    TsInt8Grain grain,
    int64_t *sums_out
);

/* Single-token reference: int8_expert_ref(x_bf16, record, grain) -> y_f32. Returns 0 on success. */
int int8_expert_ref(
    const uint16_t *x_bf16,
    const TsExpertRecord *record,
    TsInt8Grain grain,
    float *y_f32
);

/* Batched reference (M >= 1 tokens; required to exercise TS_INT8_GRAIN_PER_EXPERT_CALL). Returns 0 on success. */
int int8_expert_ref_batch(
    const uint16_t *x_bf16,
    uint32_t M,
    uint32_t x_stride,
    const TsExpertRecord *record,
    TsInt8Grain grain,
    float *y_f32,
    uint32_t y_stride,
    const TsInt8RefOpts *opts
);

/* Pure-float twinplane reference (using decoded ptq weights, for unit tests and accuracy comparisons). */
int ts_float_expert_ref_batch(
    const uint16_t *x_bf16,
    uint32_t M,
    uint32_t x_stride,
    const TsExpertRecord *record,
    float *y_f32,
    uint32_t y_stride
);

#ifdef __cplusplus
}
#endif

#endif /* TF_TS_INT8_REF_H */
