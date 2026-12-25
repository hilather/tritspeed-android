#!/usr/bin/env bash
# Phone benchmark & bit-identity suite for exact mFlashKV-inspired expert-cache features:
#   - TF_VK_CACHE_BONUS=1     (per-layer adaptive residency bonus for keep/evict & admission only)
#   - TF_VK_PREFETCH_AHEAD=k  (earlier GPU router lookahead k=1,2,3: router_{L+k}(h_L))
#
# Designed for a ~30-minute Galaxy S26 phone sitting via adb.
# Configurations tested (6):
#   off     : TF_VK_CACHE_BONUS=0  TF_VK_PREFETCH_AHEAD=0  (shipping baseline)
#   bonus   : TF_VK_CACHE_BONUS=1  TF_VK_PREFETCH_AHEAD=0
#   pf_k1   : TF_VK_CACHE_BONUS=0  TF_VK_PREFETCH_AHEAD=1
#   pf_k2   : TF_VK_CACHE_BONUS=0  TF_VK_PREFETCH_AHEAD=2
#   pf_k3   : TF_VK_CACHE_BONUS=0  TF_VK_PREFETCH_AHEAD=3
#   both    : TF_VK_CACHE_BONUS=1  TF_VK_PREFETCH_AHEAD=${BOTH_K} (default BOTH_K=2)
#
# Workloads covered (3):
#   short    : short factual/technical answer (thinking off, 128 tok)
#   think_hi : reasoning high answer (TF_VK_REASONING_EFFORT=high, 512 tok)
#   read_48k : ~4.8k-token document read (layer-major chunked prefill) + 128-token answer
#
# Usage:
#   MODEL_DIR=/data/local/tmp/qwen4-35b-a3b \
#   TS_PACK=/data/local/tmp/qwen4-35b-a3b/experts_ts.bin \
#     ./scripts/phone-cache-bonus.sh
#
# Optional env overrides:
#   ADB_SERIAL      adb serial (default: single connected device)
#   PHONE_BIN_DIR   device staging directory (default: /data/local/tmp/tf_cache_bonus)
#   VK_OUT_DIR      host native build dir with fold8-vk-chat & libtensorfold_vulkan.so (default: ./.native)
#   P48K_FILE       optional host text file for ~4.8k-token doc (auto-generated deterministic prose if unset)
#   CACHE_MB        optional TF_VK_CACHE_MB override (unset = shipping 5458 MB; set 3584 for NPU-reserve pressure)
#   BOTH_K          lookahead distance k for the 'both' arm (default: 2)
#   COOLDOWN_S      seconds between runs for S26 thermal recovery (default: 40; ~28 min total)
#   SKIP_PUSH       set to 1 to reuse binaries already on device (default: 0)
#   DUMP_TRACE      set to 1 to capture TF_VK_EXPERT_TRACE binary traces on the phone and pull to OUT_DIR (default: 0)
#   OUT_DIR         host output dir for raw logs and summary.tsv (default: ./bench-cache-bonus-<timestamp>)

set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
VK_OUT_DIR="${VK_OUT_DIR:-$ROOT/.native}"
PHONE_BIN_DIR="${PHONE_BIN_DIR:-/data/local/tmp/tf_cache_bonus}"
MODEL_DIR="${MODEL_DIR:-/data/local/tmp/qwen4-35b-a3b}"
TS_PACK="${TS_PACK:-$MODEL_DIR/experts_ts.bin}"
BOTH_K="${BOTH_K:-2}"
COOLDOWN_S="${COOLDOWN_S:-40}"
SKIP_PUSH="${SKIP_PUSH:-0}"
DUMP_TRACE="${DUMP_TRACE:-0}"
CACHE_MB="${CACHE_MB:-}"
RUN_STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-$ROOT/bench-cache-bonus-$RUN_STAMP}"

ADB=(adb)
if [ -n "${ADB_SERIAL:-}" ]; then
  ADB=(adb -s "$ADB_SERIAL")
fi

mkdir -p "$OUT_DIR"

echo "=== Exact Expert-Cache Phone Suite (Bonus + Earlier Prefetch) ==="
echo "MODEL_DIR=$MODEL_DIR"
echo "TS_PACK=$TS_PACK"
echo "PHONE_BIN_DIR=$PHONE_BIN_DIR"
echo "CACHE_MB=${CACHE_MB:-auto}"
echo "BOTH_K=$BOTH_K COOLDOWN_S=$COOLDOWN_S DUMP_TRACE=$DUMP_TRACE"
echo "OUT_DIR=$OUT_DIR"

"${ADB[@]}" get-state >/dev/null
DEV_MODEL="$("${ADB[@]}" shell getprop ro.product.model | tr -d '\r')"
MEM_TOTAL="$("${ADB[@]}" shell grep -m1 '^MemTotal:' /proc/meminfo | tr -d '\r')"
echo "DEVICE=$DEV_MODEL ($MEM_TOTAL)"

"${ADB[@]}" shell "mkdir -p '$PHONE_BIN_DIR/run_$RUN_STAMP'"
if [ "$SKIP_PUSH" != "1" ]; then
  for f in "$VK_OUT_DIR/fold8-vk-chat" "$VK_OUT_DIR/libtensorfold_vulkan.so"; do
    if [ ! -f "$f" ]; then
      echo "ERROR: missing $f — run ./scripts/build-native.sh first." >&2
      exit 1
    fi
  done
  "${ADB[@]}" push "$VK_OUT_DIR/fold8-vk-chat" "$PHONE_BIN_DIR/fold8-vk-chat" >/dev/null
  "${ADB[@]}" push "$VK_OUT_DIR/libtensorfold_vulkan.so" "$PHONE_BIN_DIR/libtensorfold_vulkan.so" >/dev/null
  "${ADB[@]}" shell "chmod 755 '$PHONE_BIN_DIR/fold8-vk-chat'"
fi

# Generate deterministic JSON prompt files for short, think_hi, and read_48k.
python3 - "$OUT_DIR" "${P48K_FILE:-}" <<'PY'
import json, os, sys

out_dir, p48k_path = sys.argv[1], sys.argv[2]

def synth_doc(target_sections: int) -> str:
    topics = [
        ("memory_hierarchy", "L1/L2 cache line alignment, UFS 4.0 random-read latency hiding, and slab residency across 40 sparse MoE layers"),
        ("expert_routing", "Zipfian expert hot-sets, temporal locality across consecutive tokens, and per-layer eviction pressure during decode"),
        ("vulkan_dispatch", "indirect multi-layer GPU chaining, hit-first asynchronous overlap, and non-blocking background flash reads"),
        ("thermal_control", "sustained clock pacing on mobile SoCs, junction temperature hysteresis, and bandwidth-versus-compute balance"),
        ("quantization_error", "ternary two-plane bit-packing, Hadamard rotation invariance, and bit-identical logits verification"),
    ]
    parts = [
        "Technical Architecture Monograph: Mobile Sparse Mixture-of-Experts Inference.\n"
        "Each numbered engineering section below documents a distinct subsystem measurement and design trade-off.\n"
    ]
    for i in range(1, target_sections + 1):
        name, desc = topics[(i - 1) % len(topics)]
        parts.append(
            f"\nSection {i:03d} [{name}]: "
            f"In revision {100 + i}, the engineering team analyzed {desc}. "
            f"Benchmark trial T-{i:03d} recorded {24 + (i * 7) % 61} ms median latency across "
            f"{32 + (i * 13) % 96} active experts per chunk, with a cache hit ratio of "
            f"{81 + (i * 3) % 18}.{i % 10}% and storage throughput of {1800 + (i * 29) % 900} MB/s. "
            f"Key engineering conclusion {i:03d}: tuning eviction residency bonuses per layer from "
            f"measured misses stabilizes active expert working sets without altering router top-k "
            f"selections or floating-point reduction order."
        )
    return "\n".join(parts)

if p48k_path and os.path.isfile(p48k_path):
    doc_48k = open(p48k_path, "r", encoding="utf-8").read()
else:
    # 36 sections (~20.2 KB, ~2.8k words) ~= ~4,800 tokens with Qwen tokenizer
    doc_48k = synth_doc(36)

def write_json(fname, msgs):
    with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as f:
        json.dump(msgs, f, ensure_ascii=True)

write_json("msg_short.json", [
    {"role": "user", "content": "Explain clearly in one concise paragraph how a CPU cache replacement policy balances recency and frequency to minimize storage misses."}
])
write_json("msg_think_hi.json", [
    {"role": "user", "content": "A mobile MoE engine has 40 layers, 256 experts per layer, top-8 routing, and a 3,584 MB expert cache holding roughly 4,800 expert slots. Compare Belady-weighted LFU, adaptive per-layer residency bonus eviction, and k-layer-ahead router prefetching. Derive when prefetch pollution outweighs latency hiding and give a concrete numerical example."}
])
write_json("msg_read_48k.json", [
    {"role": "user", "content": doc_48k + "\n\nSummarize the five engineering themes above and cite the trial numbers from Sections 001, 018, and 036."}
])
PY

for jf in msg_short.json msg_think_hi.json msg_read_48k.json; do
  "${ADB[@]}" push "$OUT_DIR/$jf" "$PHONE_BIN_DIR/$jf" >/dev/null
done

read_temp_c() {
  "${ADB[@]}" shell 'for z in /sys/class/thermal/thermal_zone*/temp; do
    t=$(cat "$z" 2>/dev/null || echo 0)
    if [ "$t" -gt 20000 ] && [ "$t" -lt 120000 ]; then echo $((t / 1000)); exit 0; fi
  done; echo 0' | tr -d '\r'
}

cooldown() {
  if [ "$COOLDOWN_S" -gt 0 ]; then
    local t0
    t0="$(read_temp_c)"
    echo "# cooldown ${COOLDOWN_S}s (soc_temp=${t0}C)..." >&2
    sleep "$COOLDOWN_S"
  fi
}

SUMMARY_TSV="$OUT_DIR/summary.tsv"
printf "workload\tconfig\tmisses_per_step\tflash_loads\tprefill_loads\ttok_s\tpf_used\tpf_wasted\tpf_late\tpred_hit_pct\tsoon_reused_ev\tpf_poll_ev\tlogits_sha\texact\n" > "$SUMMARY_TSV"

printf "%-9s %-8s %8s %9s %9s %8s %13s %7s %7s %8s %8s %-16s %s\n" \
  "WORKLOAD" "CONFIG" "MISS/STP" "LOADS" "PF_LOADS" "TOK/S" "PF_USE/WASTE" "PF_LATE" "PRED%" "SOON_EV" "POLL_EV" "LOGITS_HASH" "EXACT"

BASE_SHA_short="NONE"
BASE_SHA_think_hi="NONE"
BASE_SHA_read_48k="NONE"

set_base_sha() {
  case "$1" in
    short) BASE_SHA_short="$2" ;;
    think_hi) BASE_SHA_think_hi="$2" ;;
    read_48k) BASE_SHA_read_48k="$2" ;;
  esac
}

get_base_sha() {
  case "$1" in
    short) printf '%s' "$BASE_SHA_short" ;;
    think_hi) printf '%s' "$BASE_SHA_think_hi" ;;
    read_48k) printf '%s' "$BASE_SHA_read_48k" ;;
    *) printf 'NONE' ;;
  esac
}

EXACT_FAILS=0
RUN_IDX=0

run_arm() {
  local wl="$1"
  local cfg="$2"
  local bonus="$3"
  local pf_ahead="$4"
  local msg_file="$5"
  local max_toks="$6"
  local max_ctx="$7"
  local effort="$8"
  local prefill_flags="$9"

  if [ "$RUN_IDX" -gt 0 ]; then
    cooldown
  fi
  RUN_IDX=$((RUN_IDX + 1))

  local log_file="$OUT_DIR/${wl}_${cfg}.log"
  local heat_dev="$PHONE_BIN_DIR/run_$RUN_STAMP/heat_${wl}_${cfg}.bin"
  local extra_env=""
  if [ -n "$CACHE_MB" ]; then
    extra_env="TF_VK_CACHE_MB=$CACHE_MB"
  fi
  local trace_dev=""
  if [ "$DUMP_TRACE" = "1" ] && { [ "$cfg" = "off" ] || [ "$cfg" = "pf_k2" ]; }; then
    trace_dev="$PHONE_BIN_DIR/run_$RUN_STAMP/trace_${wl}_${cfg}.bin"
    extra_env="$extra_env TF_VK_EXPERT_TRACE=$trace_dev"
  fi

  local cmd="cd '$PHONE_BIN_DIR' && \
    TF_VK_TS_PACK='$TS_PACK' \
    TF_VK_HEAT_FILE='$heat_dev' \
    TF_VK_PIN_PCT=0 \
    TF_VK_CACHE_BONUS=$bonus \
    TF_VK_PREFETCH_AHEAD=$pf_ahead \
    TF_VK_LOGITS_SHA=1 \
    TF_VK_STEP_TIMING=1 \
    TF_VK_MAX_CTX=$max_ctx \
    TF_VK_CHAT_MAX_TOKENS=$max_toks \
    TF_VK_REASONING_EFFORT=$effort \
    $prefill_flags $extra_env \
    ./fold8-vk-chat '$MODEL_DIR' \"\$(cat '$PHONE_BIN_DIR/$msg_file')\""

  local rc=0
  "${ADB[@]}" shell "$cmd" >"$log_file" 2>&1 || rc=$?

  if [ -n "$trace_dev" ]; then
    "${ADB[@]}" pull "$trace_dev" "$OUT_DIR/trace_${wl}_${cfg}.bin" >/dev/null 2>&1 || true
  fi

  local parsed
  parsed="$(python3 - "$log_file" <<'PY'
import re, sys

txt = open(sys.argv[1], "r", encoding="utf-8", errors="replace").read()
done_m = re.findall(r"VK_CHAT_DONE[^\n]*", txt)
prof_m = re.findall(r"VK_CHAT_PROFILE[^\n]*", txt)
pol_m  = re.findall(r"VK_CACHE_POLICY[^\n]*", txt)

done = done_m[-1] if done_m else ""
prof = prof_m[-1] if prof_m else ""
pol  = pol_m[-1]  if pol_m  else ""

def kv(line, key, default="-"):
    m = re.search(rf"\b{re.escape(key)}=([^\s)]+)", line)
    return m.group(1) if m else default

tps_m = re.search(r"\(([0-9.]+)\s+tok/s\)", done)
tok_s = tps_m.group(1) if tps_m else "-"

print("\t".join([
    kv(pol, "misses_per_step"),
    kv(pol, "flash_loads"),
    kv(prof, "prefill_expert_loads", "0"),
    tok_s,
    kv(pol, "pf_used", "0"),
    kv(pol, "pf_wasted", "0"),
    kv(pol, "pf_late", "0"),
    kv(pol, "pred_hit_pct", "0.0"),
    kv(pol, "soon_reused_ev", "0"),
    kv(pol, "pf_poll_ev", "0"),
    kv(done, "logits_sha", "MISSING"),
]))
PY
)"

  IFS=$'\t' read -r miss_stp loads pf_loads tok_s pf_use pf_wst pf_late pred_pct soon_ev poll_ev sha <<< "$parsed"

  local exact="BASE"
  if [ "$cfg" = "off" ]; then
    set_base_sha "$wl" "$sha"
    if [ "$rc" -ne 0 ] || [ "$sha" = "MISSING" ]; then
      exact="ERR(rc=$rc)"
      EXACT_FAILS=$((EXACT_FAILS + 1))
    fi
  else
    local base_sha
    base_sha="$(get_base_sha "$wl")"
    if [ "$rc" -eq 0 ] && [ "$sha" = "$base_sha" ] && [ "$sha" != "MISSING" ]; then
      exact="PASS"
    else
      exact="FAIL(rc=$rc)"
      EXACT_FAILS=$((EXACT_FAILS + 1))
    fi
  fi

  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "$wl" "$cfg" "$miss_stp" "$loads" "$pf_loads" "$tok_s" "$pf_use" "$pf_wst" "$pf_late" "$pred_pct" "$soon_ev" "$poll_ev" "$sha" "$exact" >> "$SUMMARY_TSV"

  printf "%-9s %-8s %8s %9s %9s %8s %13s %7s %7s %8s %8s %-16s %s\n" \
    "$wl" "$cfg" "$miss_stp" "$loads" "$pf_loads" "$tok_s" "${pf_use}/${pf_wst}" "$pf_late" "${pred_pct}%" "$soon_ev" "$poll_ev" "$sha" "$exact"
}

CONFIGS=(
  "off:0:0"
  "bonus:1:0"
  "pf_k1:0:1"
  "pf_k2:0:2"
  "pf_k3:0:3"
  "both:1:${BOTH_K}"
)

# 1. Short answer (thinking off, 128 tokens)
for entry in "${CONFIGS[@]}"; do
  IFS=':' read -r cfg b k <<< "$entry"
  run_arm "short" "$cfg" "$b" "$k" "msg_short.json" 128 2048 "off" ""
done

# 2. Thinking high (reasoning high, 512 tokens)
for entry in "${CONFIGS[@]}"; do
  IFS=':' read -r cfg b k <<< "$entry"
  run_arm "think_hi" "$cfg" "$b" "$k" "msg_think_hi.json" 512 4096 "high" ""
done

# 3. 4.8k document read + 128-token answer (shipping layer-major chunked prefill flags)
for entry in "${CONFIGS[@]}"; do
  IFS=':' read -r cfg b k <<< "$entry"
  run_arm "read_48k" "$cfg" "$b" "$k" "msg_read_48k.json" 128 8192 "off" \
    "TF_VK_PREFILL_CHUNK=512 TF_VK_PREFILL_MOE_MB=1 TF_VK_PREFILL_MB=1 TF_VK_PROFILE=1"
done

echo ""
echo "Summary TSV saved to: $SUMMARY_TSV"
if [ "$EXACT_FAILS" -ne 0 ]; then
  echo "BIT_IDENTITY_CHECK: FAILED ($EXACT_FAILS mismatches/errors)" >&2
  exit 1
fi
echo "BIT_IDENTITY_CHECK: PASS (all configurations bit-identical to off across all 3 workloads)"
