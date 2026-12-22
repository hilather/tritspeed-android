# Cache-Friendly MoE Routing (Stage 1: Run-Time Opt-In)

Opt-in CPU-side cache-aware expert rerouting in the TritSpeed Vulkan engine (`engine/vulkan_m1/cache_routing.zig`, hooked into `vk_engine.zig`). Disabled by default (`TF_VK_CACHE_ROUTE_MODE=off`), leaving the exact default path bit-identical with zero overhead.

## Design & Invariants

- **Zero GPU shader edits**: operates on host-visible `b_rlog` / `b_picks` / `b_wts` right after `route_topk` / `route_topk_mb` readback and before `demand8` / `demandUnionM2` / `planUnionM2Split` / `planUnionMbSplit`.
- **Deterministic committed residency (PSR, arXiv 2610.34721) & independent drain switch**: synchronous prefetch draining (`waitBgPrefetch`) is controlled independently by `TF_VK_PF_DRAIN_SYNC=1|0` (alias `TF_VK_CACHE_ROUTE_DRAIN`). It defaults to `0` when `mode=off` and auto-enables (`1`) when `mode != off` unless explicitly overridden to `0`, and can be turned on in baseline `mode=off` runs so baseline and treatment share the exact same prefetch drain for apples-to-apples speed pairs. GPU multi-layer chaining is disabled only when `mode != off` (set `TF_VK_CHAIN_LAYERS=0` on baseline if also isolating chaining).
- **Separate drain vs flash wait accounting**: `waitBgPrefetch()` duration is timed into `drain_wait_ns` (`drain_wait_ms` / `drain_wait_ms_per_step`) and is never folded into demand `flash_wait_ns` (`flash_wait_ms` / `flash_wait_ms_per_step`).
- **No TriviaQA-trained scorer (CECAR, arXiv 2611.20119)**: `bonus` mode computes `z'[e] = z[e] + Δ · b · δ_e` with `Δ = z[top1] - z[topk]` and `δ_e ∈ [0.05, 1.0]` derived solely from the engine's online LFU heat + recency clock (or uniform `δ_e = 1.0` when `TF_VK_CACHE_ROUTE_RECENCY=0`).
- **Original-logit mixing weights**: in every mode, final mixing weights are renormalised FP32 softmax over the chosen active experts using their **original** router logits `z`.
- **Shared expert & MTP draft layer untouched**: `picks[topk]` / `wts[topk]` and layer `>= 40` (MTP) are never modified.
- **Keep-mask safe (PR #51)**: per-layer router keep masks (`eng.keepOf(L)`, `[8]u32`) and non-finite / `<= -1e30` logits strictly exclude pruned/absent experts in all three modes (`tie_break`, `bonus`, `drop`) — never picked, swapped in, or used as a zero-weight drop substitute.
- **Cache-lock visibility**: per-run counters report both **early-half** and **late-half** cache hit rates (`early_hit_rate` vs `late_hit_rate`) to catch "rich get richer" cache lock, and always flush cleanly even on 1-token runs (`flush()` on reply end, `reset()`, and `deinit()`).

## Environment Switches

| Variable | Values | Default | Notes |
|---|---|---|---|
| `TF_VK_CACHE_ROUTE_MODE` | `off` \| `tie_break` \| `bonus` \| `drop` | `off` | Opt-in routing policy (`off` = exact passthrough) |
| `TF_VK_PF_DRAIN_SYNC` | `0` \| `1` | `0` (`1` when `mode != off`) | Independent synchronous `waitBgPrefetch()` drain switch (alias `TF_VK_CACHE_ROUTE_DRAIN`); set `1` with `mode=off` for matched baseline runs |
| `TF_VK_CACHE_ROUTE_MARGIN` | float `>= 0` (sweep: `0.05`, `0.1`, `0.2`, `0.4`) | `0.1` | Logit margin `m` for `tie_break` |
| `TF_VK_CACHE_ROUTE_BONUS` | float `>= 0` (sweep: `0.1`, `0.25`, `0.5`) | `0.25` | CECAR bonus scale `b` for `bonus` |
| `TF_VK_CACHE_ROUTE_RECENCY` | `1` \| `0` | `1` | `1` = online LFU heat + recency `δ_e`; `0` = uniform `δ_e = 1.0` |
| `TF_VK_CACHE_ROUTE_DROP_RANK` | int `>= 1` (default `6` => ranks 7th & 8th) | `6` | 0-indexed rank threshold for `drop` (`min_k = 1` enforced) |
| `TF_VK_CACHE_ROUTE_STATS` | `0` \| `1` | `0` | Emit `VK_CACHE_ROUTE` counters even when `mode=off` (also auto-enabled when `TF_VK_PF_DRAIN_SYNC=1`) |

### Mode Summary

1. **`tie_break`**: for each non-resident slot in top-`k` (lowest-logit slot first for minimal logit distortion), if the best resident kept expert outside top-`k` satisfies `z_res >= z_slot - m`, swap them without duplicates and renormalise softmax over original logits.
2. **`bonus`**: compute `Δ = z[rank 0] - z[rank k-1]`; add `Δ · b · δ_e` to resident kept experts; select top-`k` on `z'`; compute mixing weights via renormalised softmax over original logits `z`.
3. **`drop`**: drop non-resident experts at 0-indexed rank `>= drop_rank` (`min_k = 1`). Each dropped slot is substituted with a distinct unused resident kept expert at weight `0.0` (guaranteeing zero flash reads and valid finite BF16 outputs with zero contribution in combine), and surviving weights are renormalised to `1.0`.

## Counter Output

Printed as `VK_CACHE_ROUTE ...` at reply end (and on engine `reset()` / `deinit()`):

- `mode`, `pf_drain_sync`, `hits_per_tok`, `misses_per_tok`, `hit_rate`
- `early_hit_rate` vs `late_hit_rate` (first half vs second half of routed tokens)
- `flash_bytes_per_tok`, `flash_kb_per_tok`
- `flash_wait_ms`, `flash_wait_ms_per_step` (demand flash I/O wait ONLY)
- `drain_wait_ms`, `drain_wait_ms_per_step` (`waitBgPrefetch()` duration ONLY, reported strictly apart from `flash_wait_ms`)
- `swaps_per_tok`, `drops_per_tok`, `avg_eff_k`

## Phone Benchmark Commands (Cooled Matched Pairs)

Wait `>= 60 s` between runs, confirm thermal status 0 and battery `< 37 C` (same protocol as `docs/BENCHMARKS.md`).

### 1. Matched baseline (`mode=off` with the exact same prefetch drain)

```sh
# 600-token answering run (cooled apples-to-apples baseline: same TF_VK_PF_DRAIN_SYNC=1 drain!)
adb shell 'TF_VK_TS_PACK=/data/local/tmp/model/experts_ts.bin \
  TF_VK_CACHE_ROUTE_MODE=off TF_VK_PF_DRAIN_SYNC=1 TF_VK_CACHE_ROUTE_STATS=1 \
  TF_VK_STEP_TIMING=1 TF_VK_MAX_TOKENS=600 \
  /data/local/tmp/fold8-vk-chat /data/local/tmp/model \
  "Explain in thorough detail how modern CPU branch predictors, caches, and out-of-order execution interact." \
  2>&1 | grep -E "VK_ENGINE_READY|VK_CACHE_ROUTE|VK_STEP_TIMING|VK_CHAT_DONE"'
```

### 2. Stage 1 Sweep (600-token answering + 2,000-token reading)

```sh
# tie_break margin sweep: 0.05 / 0.1 / 0.2 / 0.4 (TF_VK_PF_DRAIN_SYNC=1 auto-enabled; pass explicitly for clarity)
for m in 0.05 0.1 0.2 0.4; do
  adb shell "TF_VK_TS_PACK=/data/local/tmp/model/experts_ts.bin \
    TF_VK_CACHE_ROUTE_MODE=tie_break TF_VK_CACHE_ROUTE_MARGIN=$m TF_VK_PF_DRAIN_SYNC=1 \
    TF_VK_STEP_TIMING=1 TF_VK_MAX_TOKENS=600 \
    /data/local/tmp/fold8-vk-chat /data/local/tmp/model \
    'Explain in thorough detail how modern CPU branch predictors, caches, and out-of-order execution interact.' \
    2>&1 | grep -E 'VK_ENGINE_READY|VK_CACHE_ROUTE|VK_STEP_TIMING|VK_CHAT_DONE'"
done

# bonus (CECAR-style) sweep: 0.1 / 0.25 / 0.5 (with online LFU+recency delta_e)
for b in 0.1 0.25 0.5; do
  adb shell "TF_VK_TS_PACK=/data/local/tmp/model/experts_ts.bin \
    TF_VK_CACHE_ROUTE_MODE=bonus TF_VK_CACHE_ROUTE_BONUS=$b TF_VK_CACHE_ROUTE_RECENCY=1 TF_VK_PF_DRAIN_SYNC=1 \
    TF_VK_STEP_TIMING=1 TF_VK_MAX_TOKENS=600 \
    /data/local/tmp/fold8-vk-chat /data/local/tmp/model \
    'Explain in thorough detail how modern CPU branch predictors, caches, and out-of-order execution interact.' \
    2>&1 | grep -E 'VK_ENGINE_READY|VK_CACHE_ROUTE|VK_STEP_TIMING|VK_CHAT_DONE'"
done

# drop mode (drop non-resident 7th/8th experts)
adb shell 'TF_VK_TS_PACK=/data/local/tmp/model/experts_ts.bin \
  TF_VK_CACHE_ROUTE_MODE=drop TF_VK_CACHE_ROUTE_DROP_RANK=6 TF_VK_PF_DRAIN_SYNC=1 \
  TF_VK_STEP_TIMING=1 TF_VK_MAX_TOKENS=600 \
  /data/local/tmp/fold8-vk-chat /data/local/tmp/model \
  "Explain in thorough detail how modern CPU branch predictors, caches, and out-of-order execution interact." \
  2>&1 | grep -E "VK_ENGINE_READY|VK_CACHE_ROUTE|VK_STEP_TIMING|VK_CHAT_DONE"'

# 2,000-token reading (prefill) matched pair with HMX prefill enabled
adb shell 'TF_VK_TS_PACK=/data/local/tmp/model/experts_ts.bin \
  TF_VK_PREFILL_CHUNK=512 TF_VK_HMX_PREFILL=1 TF_VK_PROFILE=1 \
  TF_VK_CACHE_ROUTE_MODE=tie_break TF_VK_CACHE_ROUTE_MARGIN=0.1 TF_VK_PF_DRAIN_SYNC=1 \
  TF_VK_MAX_TOKENS=32 \
  /data/local/tmp/fold8-vk-chat /data/local/tmp/model "$(cat /data/local/tmp/prompt_2k.txt)" \
  2>&1 | grep -E "VK_ENGINE_READY|VK_CACHE_ROUTE|VK_PREFILL_PROF|VK_CHAT_DONE"'
```

### 3. Trivia 500 Gate (off / high / forced)

Run the phone trivia-500 harness once per candidate setting (`tie_break` margin, `bonus` scale, `drop`) across thinking `off`, `high`, and `forced`, comparing score and never-closed count against the matched `TF_VK_CACHE_ROUTE_MODE=off` build (differences `< ~10` are noise):

```sh
# Example wrapper environment for each candidate arm:
TF_VK_CACHE_ROUTE_MODE=tie_break TF_VK_CACHE_ROUTE_MARGIN=0.1 \
  ./run_phone_trivia500.sh --thinking off,high,forced
```

### Stage 1 -> Stage 2 Decision Gate

- **Ship Stage 1 & start Stage 2**: flash wait cut by `>= 1/3` at trivia within noise (win target: answering tok/s `+>= 15%`).
- **Try Stage 2 once**: misses move meaningfully only with a visible trivia drop (router training can teach routers to tolerate locality).
- **Stop**: misses barely move at any Stage 1 setting.
