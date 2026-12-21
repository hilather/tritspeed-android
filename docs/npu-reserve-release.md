# NPU Reserve-Release & Reserved `b_w3` Decode Slab

## Motivation

On a 12 GB phone (e.g. Galaxy S26), running NPU chunked prefill (`TF_VK_HMX_PREFILL=1`) holds ~774.5 MiB of CDSP ION memory (`762.5 MiB` of packed HMX Q4 weights across 40 layers + `12.0 MiB` of ION scratch buffers `g_a_buf`/`g_c_buf`). Because the GPU path does not allocate those ION buffers, the GPU path gets a `5458 MB` `ExpertCache` while the NPU path must reduce its `ExpertCache` during prefill (`4678 MB` after PR #28, vs `3584 MB` on `main`).

Once prompt prefill finishes, HMX is idle for the entire decode phase, yet those `774.5 MiB` of ION buffers stay pinned and keep `~590` 2-plane expert slots out of the decode cache (contributing to the observed `11.55` vs `14.19 tok/s` answering gap on `main`).

This change adds a **default-off** switch (`TF_VK_HMX_RELEASE_AFTER_PREFILL=1`) that:
1. Frees all 130 packed `ls.hmx_*` ION weight buffers and `g_a_buf`/`g_c_buf` ION scratch buffers right after prompt prefill finishes.
2. Activates a reserved Vulkan `b_w3` `ExpertCache` slab (dedicated `VkDeviceMemory`, capped at `<= 774 MiB` so decode peak RAM never exceeds prefill peak RAM) and rebinds it into all 24 ternary MoE descriptor sets.
3. Re-packs `ls.hmx_*` from the already-resident Vulkan Q4 weight buffers (**zero UFS flash reads**) only if a later multi-turn chunked prefill needs HMX (`n_units >= 8`, i.e. `>= 16` tokens), first deactivating and freeing `b_w3` so peak RAM stays bounded.

---

## Exact NPU Memory Footprint Accounting (Qwen4-35B-A3B, `M=512`)

Every packed HMX weight has size `tf_hmx_q4_bytes(N, K) = (N / 64) * (K / 512) * 20480` bytes (`20480 B = 5 * 4096 B`, exact 4 KB page alignment).

| Component | Calculation | Size (MiB) | Freed by `releaseHmxForDecode()`? |
|---|---|---:|---|
| GDN packed ION weights (30 layers) | `30 * (10.0 qkv + 5.0 z + 5.0 wout)` | **600.00** | Yes (`tf_hmx_free_weight`) |
| QSA packed ION weights (10 layers) | `10 * (10.0 q + 0.625 k + 0.625 v + 5.0 wo)` | **162.50** | Yes (`tf_hmx_free_weight`) |
| Bridge ION scratch (`g_a_buf` + `g_c_buf`) | `512*4096*2` (4.0) + `512*8192*2` (8.0) | **12.00** | Yes (`tf_hmx_free_scratch`) |
| **Subtotal freed ION** | **132 ION allocations** | **774.50** | **Yes** |
| Vulkan HMX staging (`b_hmx_*` + `wb`/`wa` Q4) | `mixed(2) + gdn_in(12.125) + qsa_in(9) + attn_out(4) + branch(2) + wb/wa(2)` | 31.13 | No (persistent Vulkan SSBOs) |
| Optional Vulkan `_MB` staging (`QSA/GDN/HC_MB`) | `qsa_q(4) + gdn_front(16) + hc/mlp/sh(14)` | 34.00 | No (only when `_MB=1`) |
| FastRPC/CDSP driver + DMA-BUF alignment slack | worst-case 64 KB align across 132 allocs + session | ~10–20 | Session stays open (`g_h` kept) |
| **Total NPU overhead (prefill)** | **ION + Vulkan staging + FastRPC** | **~820–855** | **774.50 MiB freed** |

Because `releaseHmxForDecode()` frees **774.50 MiB** of ION while leaving the smaller Vulkan staging buffers intact, the reserved `b_w3` decode slab is capped to `@min(decode_cache_mb - cache_mb, 774)` MiB (`<= 589` 2-plane ternary slots ≈ `773.1 MiB`). This guarantees:
- **Decode peak RAM <= Prefill peak RAM** (net `-1.4 MiB` on 12 GB S26).
- On a 12 GB phone with ternary pack (`w_stride = 1.3125 MiB`, `max_per_ssbo = 1554`):
  - **Prefill active cache**: `b_w0` (1554) + `b_w1` (1554) + `b_w2` (~911 1-plane) = **~4019 active slots (`4678 MB`)** + `774.5 MiB` HMX ION.
  - **Decode active cache**: `b_w0` (1554) + `b_w1` (1554) + **`b_w3` (589)** + `b_w2` (~911) = **~4608 active slots (`5452 MB`)** + `0 MiB` HMX ION — matching the GPU path's decode cache capacity.

---

## Zero-Renumbering `ExpertCache` Layout

When `TF_VK_HMX_RELEASE_AFTER_PREFILL=1` and a ternary pack (`ts_stride > 0`) is loaded with `extra_decode_mb > 0`:

```
Slot index range            Backing Vulkan buffer     Active during prefill?   Active during decode?
-------------------------   -----------------------   ----------------------   ---------------------
[0          .. p2_w0_end)   b_w0 (<= 2040 MiB)        Yes                      Yes
[p2_w0_end  .. p2_w1_end)   b_w1 (<= 2040 MiB)        Yes                      Yes
[p2_w1_end  .. slots_p2)    b_w3 (reserved <=774 MiB) No (4 KB b_w3_dummy)     Yes (dedicated alloc)
[slots_p2   .. slots)       b_w2 (1-plane pool)       Yes                      Yes
```

Key properties:
- **Zero slot renumbering, zero data movement**: existing warm experts in `b_w0`, `b_w1`, `b_w2` (including all permanently pinned experts from `loadHeatAndPermPin`, which only populates `[0..p2_w1_end)` and `[slots_p2..slots)`) never move or change slot IDs across `activateReservedW3` / `deactivateReservedW3`.
- **Metadata overhead**: `slots` is sized up front for the full range; the ~589 reserved slots add `< 170 KB` of host/Vulkan metadata (`slot_key`, `lru_*`, `b_ts_sinfo`, `b_s`, `pinned`).
- **Eviction gating**: `activeP2End()`, `activeSlots()`, and `isSlotActive()` prevent LRU/LFU eviction and permanent pinning from ever touching `[p2_w1_end..slots_p2)` while `w3_active == false`.
- **Dedicated Vulkan memory**: `b_w3` is allocated via `tf_vk_l0_alloc_dedicated()` (dedicated `VkDeviceMemory`, not sub-allocated from the bump slab) so `tf_vk_l0_free_buf()` (`vkDeviceWaitIdle` + `vkUnmapMemory` + `vkDestroyBuffer` + `vkFreeMemory`) returns the full ~773 MiB immediately to the Android kernel on multi-turn deactivate, and reuses the `VkCtx.bufs[]` slot with no buffer-table growth.
- **Descriptor updates**: All 24 ternary MoE descriptor sets (`s_ts_gu`, `s_ts_dn`, `s_ts_gu_hit`, `s_ts_dn_hit`, `s_ts_gu_chain[0..5]`, `s_ts_dn_chain[0..5]` at binding 7; `s_ts_gu_spec_hit/miss`, `s_ts_dn_spec_hit/miss`, `ck.s_moe_gus_mb/_alt`, `ck.s_moe_down_mb/_alt` at binding 8) are updated in place via `tf_vk_l0_update_set_buf()` after draining the GPU queue. No static command buffers exist (`static_cmds` is unused).

---

## Re-Pack Cost (Multi-Turn)

Re-packing reads only from the already-resident, persistently mapped Vulkan Q4 weight buffers (`HmxSrcMat` pointers stored on `LayerSets`, **zero UFS flash I/O** and **zero extra RAM**) and writes the `762.5 MiB` packed HMX layout into fresh ION allocations using `tf_hmx_pack_q4_from_vk_mt(..., TF_VK_HMX_REPACK_THREADS)` (default 4 threads, clamped `1..8`, bit-identical to 1T).

| Scenario | Re-pack cost | Notes |
|---|---|---|
| Single-turn reading + answering | **0.00 s** | Initial pack happens at model load; released once after prefill, never re-packed. |
| Multi-turn short follow-up (`< 16` new tokens, `n_units < 8`) | **0.00 s** | Runs on GPU path without touching HMX or deactivating `b_w3`; warm decode cache stays intact. |
| Multi-turn long follow-up (`>= 16` new tokens, 1 thread) | **1.13 s** (host measured) / **~0.8–1.4 s** (S26 est.) | `29.58 ms` per linear layer equivalent on x86_64 host (`clang -O3`). |
| Multi-turn long follow-up (`>= 16` new tokens, 4 threads, default) | **0.63 s** (host measured) / **~0.4–0.6 s** (S26 est.) | `16.55 ms` per linear layer equivalent on host; LPDDR5X memory-bandwidth bound (~610 MiB read + 762.5 MiB write ≈ 1.37 GB). |

Post-prefill release (`releaseHmxForDecode`) only frees ION buffers, allocates `b_w3`, and updates 24 descriptors (~5–15 ms, negligible).

---

## OOM & Error Handling

1. **Reserved `b_w3` slab cannot be allocated (`activateReservedW3` fails)**:
   - `VkBuf.allocDedicated()` returns `error.VkAllocFailed` (or `tf_vk_l0_update_set_buf` fails, in which case all descriptors are rolled back to `b_w3_dummy` and the partial buffer is freed).
   - Logs: `VK_HMX_RELEASE: reserved b_w3 alloc (... MiB, ... slots) failed (...); continuing decode with ... active slots`.
   - `ec.b_w3` stays bound to the 4 KB `b_w3_dummy`, `ec.w3_active` remains `false`, and decode proceeds normally using the active base slots (`b_w0 + b_w1 + b_w2`) while Android still gets the `774.5 MiB` of freed ION RAM back. **No crash, no corruption, bit-identical outputs.**
2. **Multi-turn HMX re-pack ION allocation fails (`ensureHmxPackedForPrefill` fails)**:
   - `deactivateReservedW3` runs first (waiting on background prefetch workers + GPU idle, evicting only `[p2_w1_end..slots_p2)`, rebinding `b_w3_dummy`, freeing `b_w3`).
   - If any of the 130 `tf_hmx_pack_q4_from_vk_mt()` calls returns `NULL`:
     - All already-packed weights from the partial pass are freed (`freeHmxWeights()` + `tf_hmx_free_scratch()`).
     - `eng.hmx_lifecycle.released` stays `true`, and `repack_failed_prompt` latches `true` for the rest of the current prompt so subsequent chunks stay on the GPU path immediately without repeatedly deactivating/reallocating `b_w3` or retrying the failing ION allocation. The latch clears automatically at prompt end (`releaseHmxForDecode()`) and on `reset()`.
     - If `b_w3` was previously active, `activateReservedW3()` is called to restore the decode slab if possible.
     - Logs: `VK_HMX_REPACK failed (ION OOM); falling back to GPU chunked prefill for this prompt`.
     - `prefillChunk()` sets `use_hmx_chunk = false` for that chunk and executes cleanly on the GPU chunked-prefill path (consistent across Phase A, A5 `fast_a5`, and `c_moe` combine).
3. **Initial model-load HMX pack OOM**:
   - Existing fallback frees partial HMX weights, shuts down HMX, and sets `eng.hmx_prefill = false`.
   - If `ec.w3_reserved_slots > 0`, `open()` immediately calls `activateReservedW3()` so the reserved decode slab is not left dormant.
4. **Non-ternary packs (`ts_info == null`) or 16 GB phones where `decode_mb == cache_mb`**:
   - `w3_reserved_slots == 0`; `releaseHmxForDecode()` still frees the `774.5 MiB` of ION RAM for the OS after prefill and re-packs on long multi-turn follow-ups, without touching `b_w3`.

---

## Bit-Identity Guarantee

- **`TF_VK_HMX_RELEASE_AFTER_PREFILL=0` (default)**: `extra_decode_mb = 0`, `w3_reserved_slots = 0`, `activeP2End() == slots_p2`, `activeSlots() == slots`, `releaseHmxForDecode()` is an immediate no-op, and initial packing uses the exact 1T path. **Bit-identical and behavior-identical to today.**
- **`TF_VK_HMX_RELEASE_AFTER_PREFILL=1`**:
  - **Prefill**: identical active cache size (`4678 MB`), identical HMX weights, identical kernels → **bit-identical prompt-end logits** to `=0`.
  - **Decode**: expert weights loaded into `b_w3` use the exact same ternary slot encoding (`ts_sinfo` buffer 3) and exact same `TS_GATE_UP_*`/`TS_DOWN_*` shaders as the GPU path → **bit-identical greedy decode tokens and logits** to `=0` (only expert cache hit rate improves).
  - **Multi-turn re-pack**: `tf_hmx_pack_q4_from_vk_mt()` writes the exact same byte layout per 64-row block regardless of thread count (`1..8`), verified bit-for-bit by `tests/hmx_reserve_release_test.c`.

---

## Switches & Phone Verification Runbook

| Env var | Default | Description |
|---|---|---|
| `TF_VK_HMX_RELEASE_AFTER_PREFILL` | `0` (off) | Set `1` to free HMX ION after prefill and activate reserved `b_w3` decode slab |
| `TF_VK_HMX_REPACK_THREADS` | `4` (`1..8`) | CPU threads for multi-turn HMX re-pack from resident Vulkan Q4 buffers |

Phone A/B check (matched cool pair on 12 GB S26):
1. **Baseline (`=0`)**: `TF_VK_HMX_PREFILL=1 TF_VK_PREFILL_CHUNK=512 TF_VK_LOGITS_SHA=1` → record `VK_ENGINE_READY`, `VK_CHAT_PROFILE`, decode tok/s, and logits SHA.
2. **Release (`=1`)**: add `TF_VK_HMX_RELEASE_AFTER_PREFILL=1` → verify:
   - `VK_ENGINE_READY` shows `hmx_release=1 w3_res=589` (active slots ~4019 during prefill).
   - `VK_HMX_RELEASE` logs `w3_activated=1 active_slots=~4608`.
   - Prompt-end and decode logits SHA match `=0` bit-for-bit.
   - Answering tok/s recovers toward the GPU-mode `14.19 tok/s` baseline.
3. **Multi-turn**: send a short `<16`-token follow-up (confirm no `VK_HMX_REPACK` log) and a long `>=64`-token follow-up (confirm `VK_HMX_REPACK ok repack_ms=...` followed by `VK_HMX_RELEASE` and bit-exact logits).
