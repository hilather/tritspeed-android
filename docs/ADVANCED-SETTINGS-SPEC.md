# Advanced settings: audit and build spec (Dec 25, 2026)

Matt's ask: "add an advanced settings section to the app with all the experimental options and settings we have and their defaults toggled and captured there. That way we don't forget about this stuff in the future."

Code audited: `main` (ea3dde9), the shipping phone stack PR 60 (`neon/p953-body-phone-stack`, 0f1d283), `claude/phone-release-stack` (8432d94), and the open engine PRs 5, 6, 15, 48, 52, 53, 59, 61, 64-71.

Labels used below:
- **Exact**: same output bits, only speed or memory changes. Safe to try.
- **Changes answers**: the numbers change. Needs a Dell trivia read with the exact phone file and prompt before it becomes a default.
- **Diagnostic**: prints or writes logs only.

## 1. Findings from the audit

1. **The app can't load the attention adapter.** The engine on PR 60 reads `TF_VK_LORA` (and `TF_VK_LORA_BF16`), and the champion phone build (sinkguard + adapter + ternary body) is measured with it. No branch's app code ever sets it. So the app runs sinkguard *without* its adapter. Fix: a `loraFile` field in the model manifest and catalog (like `bodyFile`), set `TF_VK_LORA` when the file is present, and add an Advanced row so it can be switched off. It should default **on** when the file is present, because that's how the champion is measured.
2. **`TF_VK_PREFILL_MB=1` turns off PR 60's batched prompt reading.** The engine wants GPU prefill batching on with the P953 body (`body_mb_default = body_on and TF_VK_PREFILL_MB unset`, vk_engine.zig 6311). But `EngineSetup.apply()` always sets `TF_VK_PREFILL_MB=1` when a pack is used, and that turns the default off. The batch path has a 0-bit host test (`tests/batch_bitexact_test.c`). The phone A/B (reading time at 512 / 2k / 4k, `TF_VK_LOGITS_SHA=1` over a full chat) hasn't been run yet.
3. **Most engine switches don't trigger a reload.** The engine is reused unless the load signature changes (`computeLoadSig`: pack, Heretic, exp bits, q2 pack, pin %, heat file, LoRA). Any other switch the app sets is read once at open, so changing it in settings does nothing until the app restarts. Saved readings (`.tfs` files) also don't know about these switches, so a saved reading made under one value-changing setting can be reused under another.
4. **The app forces some engine switches with no way to see or change them.** With a ternary pack it sets: `TF_VK_PREFILL_CHUNK=512`, `TF_VK_PREFILL_MOE_MB=1`, `TF_VK_PREFILL_MB=1`, `TF_VK_GDN_CHUNK=16`, `TF_VK_PF_AUTO=1`, `TF_VK_HERETIC_EXPERTS_ONLY=1` and `TF_VK_CACHE_SAFE_CLAMP=1`. When the ternary body is present it also forces NPU prompt reading off, and it sets `TF_VK_ROUTER_OVERRIDE` whenever `router_override.safetensors` is in the model folder (a value change, on by presence alone).
5. **Repeat control differs from the best measured Dell setup.** The app's DRY (off by default) uses strength 0.70, base 1.75, allowed length 8, window 1024. The best twinplane Dell read used 0.8 / 1.75 / 2 / 4096 plus presence penalty 0.15, and the phone engine has no presence penalty. Changing this changes answers, so it needs a phone-file trivia read. Not part of this build: capture the values only.
6. **PR 60 is behind main in the app.** Its `EngineSetup.java` drops main's `effectiveTwoBit` / `ternaryPackActive` guards and the memory-card helpers, which came from later merges. Merge main into the base before building, and keep main's versions.
7. **There are about 160 `TF_VK_*` switches across main and the open PRs.** The settings sheet exposes about 15 of them.

## 2. What to build

### 2.1 Where

Add a fifth Settings tab, **Advanced**, after Server. At the top, show one line: "Experimental switches. Each one says whether it only changes speed and memory, or changes answers."

### 2.2 One registry, not hand-written rows

Add `AdvancedOptions.java` as the single source of truth. Each entry has:
- `key` (pref key `adv_<env>`)
- `env` (engine variable)
- `title`
- `explainer` (one line)
- `group`
- `kind` (bool / enum / int / float / path-from-model-folder)
- `defaultValue`, where `ENGINE_DEFAULT` means leave the variable unset
- allowed values or range
- `label` (EXACT / CHANGES_ANSWERS / DIAGNOSTIC)
- `readAt` (OPEN or TURN)
- `status`: a short measured-result string (see the tables), or "not measured on the phone yet"
- `helpAnchor`

The UI renders straight from the registry. Each row shows:
- the title and the explainer
- a coloured label chip
- "Default: …" in plain words
- the status line
- the variable name in small monospace text
- a dot when the value differs from the default

At the bottom of the tab:
- **Reset all advanced settings to defaults**.
- **Copy advanced settings** (also added to the existing Diagnostics copy): every row whose value isn't the default, as `ENV=value` lines.
- **Extra engine flags**: a free-text box, one `ENV=value` per line, applied last. Accept only `TF_VK_[A-Z0-9_]+` keys. Show a warning chip that these aren't checked.

### 2.3 Applying

`EngineSetup.apply()` keeps its current logic, then applies the registry:
- A row at its default leaves the app's current behaviour exactly as it is today, including what the app forces in finding 4. Nothing changes for a user who never opens the tab.
- A row the user changed sets or unsets its variable.
- Then the extra flags apply.
- The same code path runs for chat and `ConnectServer`.

### 2.4 Reload and saved readings (needed for the tab to work)

- Hash every applied OPEN-time advanced variable and fold it into the engine's load signature. Either pass it as `TF_VK_APP_LOAD_SIG` and include it in `computeLoadSig`, or have the app close and reopen the engine when the hash changes. A change must take effect on the next message.
- Fold the hash of the CHANGES_ANSWERS rows into the saved-reading name or signature, so a saved reading is never reused under different answer-changing settings.

### 2.5 The "don't forget" guard

- Add a Java test, `AdvancedOptionsCoverageTest`. It scans `engine/vulkan_m1/*.zig` for `getenv("TF_VK_…")` and fails if a variable is neither in the registry nor on a short `INTERNAL_ONLY` list. Each `INTERNAL_ONLY` entry carries a reason, such as test hooks, teacher capture or device index.
- A second check fails if a registry row has no help entry.
- From now on, every engine PR that adds a switch adds its row too.

### 2.6 Help

Add a "## Advanced settings" section to `app/src/main/res/raw/help.md` with one short entry per row. Each entry says:
- what the option does
- exact or not
- its default
- what was measured

This covers Matt's Dec 20 ask for an in-app explainer for every feature.

### 2.7 Rows for unmerged PRs

The base is PR 60 with main merged in. For each open engine PR (5/68, 6, 15, 48, 52, 53, 59/61, 64, 65, 66, 67, 69, 71), add one small commit on that PR's own branch with its registry rows and help entries, so the rows arrive with the engine code. The coverage test enforces this once those PRs rebase on the new base.

## 3. Rows to add

The defaults are today's behaviour. "Measured" means a phone (Galaxy S26) result unless it says otherwise.

### 3.1 Already in Settings: list them in Advanced as read-only "current / default"

| Setting | Default | Label |
|---|---|---|
| Answer quality (4-bit / 2-bit stock experts) | 4-bit; 2-bit hidden for ternary packs | Changes answers |
| Prompt reading device | Auto = GPU; NPU opt-in, forced off with the ternary body | Exact (NPU path is its own numbers) |
| Context window | 4,096 | Exact below about 2k tokens. Bigger windows shrink the cache |
| Default thinking effort | Off | Changes answers |
| Cool mode | Off (10 tok/s + 400 ms read pace) | Exact |
| Thermal speed limit | Auto | Exact |
| Guess ahead (draft head) | On | Exact |
| Model memory (cache MB) | Auto (manifest: one-plane 5,000 MB) | Exact |
| Pin most-used experts | Off, 50% | Exact |
| Remove refusals (Heretic) | On when the pack is present | Changes answers |
| Top-6 specialists | Off | Changes answers |
| DRY | Off; 0.70 / base 1.75 / allowed 8 / window 1024 | Changes answers |
| Web strict mode after lookups | Off | n/a (tools) |

Show these with an "edit in Engine tab" link, so the tab really is the full list.

### 3.2 New toggles: prompt reading

| Row | Variable | Default | Label | Measured / status |
|---|---|---|---|---|
| Chunked prompt reading | `TF_VK_PREFILL_CHUNK` | 512 with a pack (app-forced) | Exact | Shipping |
| Grouped expert reading | `TF_VK_PREFILL_MOE_MB` | 1 with a pack | Exact | Shipping |
| Batched reading, all stages | `TF_VK_PREFILL_MB` | 1 with a pack (finding 2) | Exact | Shipping, but it turns off the next row |
| Batched reading for the ternary body | `TF_VK_GPU_PREFILL_BATCH` | engine default (off while the row above is set) | Exact (0-bit host test) | Phone A/B owed, see section 4 |
| Chunked DeltaNet in reading | `TF_VK_GDN_CHUNK` (0/16/32) | 16 with a pack | Exact | Phone hashes identical (Dec 22) |
| Per-stage batch fallbacks | `TF_VK_BATCH_FALLBACK` (list) | none | Exact | Bisect tool |
| Cooperative body kernels | `TF_VK_COOP_BODY` (+ `_MIN_TOK`, `_SPLIT_2048X4096`) | off | Changes answers (s8) | Needs KL + trivia |
| Cooperative attention in reading | `TF_VK_QSA_COOP_ATTN` | off | Changes answers (FP16) | The fix for the slowdown on long reads (about 7.5k tokens); needs KL + trivia |
| Chunked attention in reading | `TF_VK_QSA_CHUNK_ATTN`, `TF_VK_QSA_CHUNK_MIN_CTX` | engine default | Check: Neon to label | — |
| INT8 expert reading | `TF_VK_PREFILL_MOE_IDOT` (= `GPU_INT8_V2`), `TF_VK_INT8_GRAIN` | off | Changes answers | Parked |
| DeltaNet recurrence kernel | `TF_VK_GDN_RECUR_MODE`, `TF_VK_GDN_4TOK` | engine default | Exact per Neon (mb_reg / mb_hyb / mb_l2r) | — |
| NPU prompt reading | `TF_VK_HMX_PREFILL` | off (Auto) | Own numbers | 74-76 tok/s path stays opt-in |
| Layer-major reading (PR 66) | `TF_VK_PREFILL_LAYER_MAJOR` | off | Exact | Slower on the phone (Dec 25) |
| Prefill arena (PR 48) | `TF_VK_PREFILL_ARENA` | off | Exact | Memory only; not measured |

### 3.3 New toggles: answering speed

| Row | Variable | Default | Label | Measured / status |
|---|---|---|---|---|
| Skip prefetch router when idle | `TF_VK_PF_AUTO` | 1 with a pack | Exact | Shipping |
| Prefetch depth / guard / async | `TF_VK_PF_MAX` (2), `TF_VK_PF_GUARD` (on), `TF_VK_ASYNC_PF` (on), `TF_VK_PF_SHARED_ONLY` (off) | as shown | Exact | — |
| Chained layers per submit | `TF_VK_CHAIN_LAYERS` (0-6) | 4 | Exact | Census owed (Heretic/LoRA layers break chains) |
| Overlap hits with misses | `TF_VK_HIT_OVERLAP` | on | Exact | — |
| Drafts per step | `TF_VK_SPEC_M` (2-4), `TF_VK_NGRAM_DRAFT`, `TF_VK_SPEC_GATE2/3` | 2 / off / 0 | Exact | — |
| Two-stage output head (PR 65) | `TF_VK_HEAD_SHORTLIST` (N), `TF_VK_HEAD_PROXY` | off | Changes answers (not exact by construction) | 4-9% faster; keep N=2048 if used |
| Dispatch fusions (PR 69) | `TF_VK_FUSE_ROT`, `TF_VK_FUSE_MOE` (+`_MIN_UNIQ`), `TF_VK_TIMELINE_STEP` (+`_LAYERS`), `TF_VK_FUSE_ALL` | off | Exact (host tests) | Not yet on P953 |
| Expert cache bonus / prefetch ahead (PR 71) | `TF_VK_CACHE_BONUS` (+`_TARGET`, `_MAX`), `TF_VK_SOON_WINDOW`, `TF_VK_PREFETCH_AHEAD` (1-3) | off | Exact | No gain (Dec 25) |
| Cache-friendly routing (PR 52) | `TF_VK_CACHE_ROUTE_MODE` (off/tie_break/bonus/drop) + knobs | off | Changes answers | Not measured |
| CPU prefetch (PR 50) | `TF_VK_PF_CPU`, `TF_VK_PF_CHAIN_FULL`, `TF_VK_PF_LOOKAHEAD2` | off | Exact | — |
| Cached readbacks (PR 6) | `TF_VK_CACHED_READBACK` | off | Exact | No gain |
| Decode exact opts (PR 15) | `TF_VK_SPEC_CHAIN`, `TF_VK_SPEC_MISS_GATE`, `TF_VK_SVD_LM_HEAD` | off | Exact | Not measured |
| Answer fusion (gpu-answer-speed) | `TF_VK_FUSE_DECODE` (1/2/3) | off | Neon to label | — |

### 3.4 New toggles: memory

| Row | Variable | Default | Label | Status |
|---|---|---|---|---|
| Safe cache clamp | `TF_VK_CACHE_SAFE_CLAMP` | 1 (app) | Exact | Shipping |
| Cache reserve | `TF_VK_CACHE_RESERVE_MB` | from window / vision | Exact | — |
| Eviction policy | `TF_VK_EVICT` (lfu/lru) | lfu | Exact | — |
| Flash read mode / threads | `TF_VK_IO_MODE` (odirect/pread), `TF_VK_IO_THREADS` (8), `TF_VK_IO_CHUNKS` (2) | as shown | Exact | — |
| Slab size (PR 59/61) | `TF_VK_SLAB_MB`, `TF_VK_DEDICATED_MB` / `_MIN_MB` | 256 on main, 64 in PR 59 | Exact | Speed within noise |
| NPU memory reclaim (PR 67) | `TF_VK_HMX_RELEASE_AFTER_PREFILL` (0/1/arena), `TF_VK_HMX_SHARED_ARENA`, `TF_VK_HMX_RESERVE_MB`, `TF_VK_HMX_CAP_MB` | off | Exact | Phone check owed |
| 4-bit body / head | `TF_VK_Q4`, `TF_VK_Q4_LM` | on | Changes answers | P953 body stays (Matt Dec 24) |

### 3.5 New toggles: model and quality (all change answers)

| Row | Variable | Default | Status |
|---|---|---|---|
| Ternary body | `TF_VK_TERNARY_BODY` (from `bodyFile`) | on when present | Champion setup |
| Attention adapter | `TF_VK_LORA`, `TF_VK_LORA_BF16` | **on when present (new, finding 1)** | Champion setup |
| Router replacement | `TF_VK_ROUTER_OVERRIDE` | on when the file is present | Trained routers cost about 10-14 trivia answers on twinplane; make it visible |
| Heretic experts-only / strength | `TF_VK_HERETIC_EXPERTS_ONLY` (1), `TF_VK_HERETIC_SCALE` (1.0) | as shown | — |
| Expert count normaliser | `TF_VK_TOPK`, `TF_VK_TOPK_NORM_K` | via Top-6 | — |
| Sink expert correction (PR 53) | `TF_VK_EXPERT_CORR`, `_PATH` | off | Not measured |
| DRY window | `TF_VK_DRY_LAST_N` (1024), `TF_VK_DRY_BASE` (1.75) | as shown | Best Dell row used 4096 / allowed 2: capture only |

### 3.6 New toggles: heat and pacing (PRs 5 / 68, all exact)

| Variables | Default |
|---|---|
| `TF_VK_SUSTAINED_PACE` (off/adpf/adpf_eff/thermal/cool), `TF_VK_ADPF`, `TF_VK_ADPF_POWER_EFF`, `TF_VK_ADPF_TARGET_MS`, `TF_VK_ADPF_WARM/COOL_HEADROOM`, `TF_VK_THERMAL_PACE`, `TF_VK_PACE_TARGET_TEMP_C/HEADROOM`, `TF_VK_PACE_MAX_SLEEP_MS`, `TF_VK_PACE_MAX_READ_SLEEP_MS`, `TF_VK_STEP_SLEEP_MS`, `TF_VK_STEP_TARGET_MS`, `TF_VK_PIN_DECODE`, `TF_VK_PIN_IO` | off. Pacing sweep owed |

### 3.7 Diagnostics group (all off; each one adds a log line)

`TF_VK_CACHE_AUDIT`, `TF_VK_SLAB_AUDIT`, `TF_VK_KERNEL_PROF` (1/2), `TF_VK_GPU_PROF`, `TF_VK_STEP_TIMING`, `TF_VK_PROFILE`, `TF_VK_MINUTE_STATS`, `TF_VK_LOGITS_SHA`, `TF_VK_PRINT_IDS`, `TF_VK_TS_CHECK`, `TF_VK_TS_BODY_CHECK`, `TF_VK_BATCH_SELFTEST`, `TF_VK_GDN_SELFTEST`, `TF_VK_CHAIN_PROBE`, `TF_VK_ROUTE_TRACE` / `TF_VK_EXPERT_TRACE` (write to the app files folder), and `TF_VK_DISABLE_PREFIX_REUSE`.

Add a **Share last engine log** action next to them, so the output can be read without adb.

### 3.8 INTERNAL_ONLY (with a reason, not shown)

| Variables | Reason |
|---|---|
| `TF_VK_TEACHER_IDS`, `TF_VK_TEACHER_LOGITS_OUT` | Teacher capture |
| `TF_VK_TEST_HMX_FAIL`, `TF_VK_HMX_AUDIT*`, `TF_VK_HMX_CPU_*`, `TF_VK_HMX_MAX_M` | Test hooks |
| `TF_VK_DEV_IDX` | Device index |
| `TF_VK_PIPELINE_CACHE*` | App-managed |
| `TF_VK_TS_PACK`, `TF_VK_HEAT_FILE`, `TF_VK_HERETIC_EDIT` | App-managed paths |
| `TF_VK_MAX_CTX`, `TF_VK_CHAT_MAX_TOKENS`, `TF_VK_REASONING_EFFORT`, `TF_VK_DRY_MULT/ALLOWED`, `TF_VK_PIN_PCT`, `TF_VK_CACHE_MB`, `TF_VK_MTP`, `TF_VK_EXP_Q2/Q3/BITS`, `TF_VK_Q2_PACK` | Owned by existing settings |
| `TF_VK_SPEC_TOPK/MAX/MARGIN`, `TF_VK_MTP_VOCAB` | NVFP4-only staged loads, off with ternary packs |
| `TF_VK_A23_PIPE`, `TF_VK_A45_PIPE`, `TF_VK_OVERLAP_BATCHES`, `TF_VK_CK_SUBMIT_UNITS`, `TF_VK_PLE_ODIRECT/THREADS`, `TF_VK_SPIN_US`, `TF_VK_PIPE_THREADS`, `TF_VK_AUTO_FLUSH` | Move these to a collapsed "Developer tuning" group if they're cheap to add |

## 4. Phone checks in this build (exact items only)

1. Run the prefill batch A/B (finding 2): reading at 512 / 2k / 4k with `TF_VK_GPU_PREFILL_BATCH` on vs off, and `TF_VK_LOGITS_SHA=1` over a full chat with the P953 body. If identical and faster, make on the default (stop forcing `TF_VK_PREFILL_MB`) and record the numbers in the row's status.
2. Toggle three OPEN-time rows (one exact, one diagnostic, one answer-changing) and confirm each takes effect on the next message without an app restart, and that a saved reading isn't reused after the answer-changing toggle.
3. Champion check with the adapter now loaded from the app: one short chat, `TF_VK_LOGITS_SHA` matching the adb run of sinkguard + adapter + body.

Value-changing defaults stay as they are in this build.
