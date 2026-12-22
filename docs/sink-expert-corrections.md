# Per-Expert FP16 Low-Rank Sink Corrections (`TF_VK_EXPERT_CORR`)

## Overview

Allows the 53 massive-activation "sink" experts of Qwen4-35B-A3B (`drop_sum > 15x` layer median) to run on a single ternary plane (`ts_ptq1_0`) like the rest of the phone build while restoring precision via compact per-expert FP16 low-rank corrections `(x · A_f16) · B_f16`.

- **Memory footprint (53 sinks, `D = 2048`, `I = 512`, `40 × 256` lookup table):**
  - `r = 4`: **3.28 MB** (saves ~31.5 MB vs 2-plane sinkguard)
  - `r = 8`: **6.53 MB** (saves ~28.3 MB vs 2-plane sinkguard)
  - `r = 16`: **13.05 MB** (saves ~21.7 MB vs 2-plane sinkguard)

## Mathematical Exactness: Pre-SiLU Gate/Up Fusion

In `engine/vulkan_m1/shaders/moe_ptq_gate_up_m2.comp`, `tf_silu(gate) * up` is fused inline and separate `gate`/`up` buffers are never written to memory. Adding a low-rank term *after* `moe_ptq_gate_up_m2` would be mathematically wrong (`silu(g) * u + corr != silu(g + corr_g) * (u + corr_u)`).

Instead, when enabled, the engine runs three lightweight Vulkan compute shaders:

1. **`moe_corr_proj.comp`** (`mode = 0` for gate/up, `mode = 1` for down):
   - Reads `UNION[u].w` (`corr_slot` in `0..n_corr-1`, or `~0u` for unflagged experts).
   - Unflagged experts exit immediately (zero factor reads).
   - Computes tiny FP32 intermediates `z = x · A_f16^T` (`<= 16` floats per active sink expert).
2. **`moe_ptq_gate_up_m2_corr.comp`**:
   - Companion to `moe_ptq_gate_up_m2.comp` (the default kernel stays **100% untouched**!).
   - Adds `dot(z_gate, B_gate)` to `gate` and `dot(z_up, B_up)` to `up` in FP32 **right before** `tf_silu(gate) * up`.
3. **`moe_corr_down_add.comp`**:
   - Runs after `moe_ptq_down_m2.comp` and `moe_corr_proj.comp (mode = 1)`.
   - Adds `dot(z_down, B_down)` onto `b_moe_ys` in FP32 before BF16 store (only for flagged experts).

## Zero-Overhead Default Off-Path

- **Strictly opt-in** via `TF_VK_EXPERT_CORR=1` (default **OFF**).
- When OFF:
  - `eng.expert_corr_state` is `null`.
  - Zero GPU buffers allocated, zero descriptor sets created, zero branches added to `moe_ptq_gate_up_m2.comp` or `moe_ptq_down_m2.comp`, and GPU multi-layer chaining remains 100% intact.
- When ON (`TF_VK_EXPERT_CORR=1`, optional `TF_VK_EXPERT_CORR_PATH=/path/to/file.tfcorr`, defaults to `<model_dir>/expert_corr.tfcorr`):
  - Requires a rotated-basis pack (`flags & 1 != 0`) matching `d_model` (even), `d_ff`, and `n_experts`.
  - Only layers that actually contain flagged experts (`layer_has_corr[L] == true`) bypass GPU chaining and hit-overlap; clean layers stay on the fast chained path.
  - Even inside a layer containing a sink expert, if none of the routed top-K experts for the current token pair is a flagged sink, the engine falls straight back to `moe_ptq_gate_up_m2` / `moe_ptq_down_m2` with zero extra dispatches!
  - Prefill runs with `moe_mb_on = false` using pre-annotated `ck.b_umap` per unit (applying exact sink corrections across both `ut = 2` and `ut = 1` prefill units), and `TF_VK_SPEC_M > 2` automatically falls back to `M = 2` (`stepPair`) so `stepSpecM` (`moe_ptq_*_mb`) never silently bypasses sink corrections.

## Binary Format (`TFCORR01`)

Little-endian binary file produced by `ternary-recovery/tools/qwen4-twinplane-lora/sink_expert_repair.py`:

| Section | Layout | Notes |
|---|---|---|
| Header (40 B) | `magic[8]="TFCORR01"`, `version=1`, `n_layers`, `n_experts`, `d_model`, `d_ff`, `rank`, `n_corr`, `flags` (`u32`) | `rank <= 16`, `flags & 1` = rotated basis |
| Lookup table | `i16[n_layers * n_experts]` (4-byte padded) | `-1` = no correction, `0..n_corr-1` = dense sink slot |
| `gate_a`, `gate_b` | `f16[n_corr, rank, d_model]`, `f16[n_corr, d_ff, rank]` | Each array 4-byte padded |
| `up_a`, `up_b` | `f16[n_corr, rank, d_model]`, `f16[n_corr, d_ff, rank]` | Each array 4-byte padded |
| `down_a`, `down_b` | `f16[n_corr, rank, d_ff]`, `f16[n_corr, d_model, rank]` | Each array 4-byte padded |

## Verification

```bash
# 1. Verify exact CPU reference + pre-SiLU vs post-SiLU + rank 4/8/16 parity + off-path identity:
zig test -lc engine/vulkan_m1/expert_corr.zig

# 2. Verify all 3 new compute shaders compile cleanly for Vulkan 1.2:
for s in moe_corr_proj moe_ptq_gate_up_m2_corr moe_corr_down_add; do
  glslc --target-env=vulkan1.2 -O engine/vulkan_m1/shaders/$s.comp -o /tmp/$s.spv
done

# 3. Run full Android + Zig host test suite:
sh scripts/run-tests.sh
```
