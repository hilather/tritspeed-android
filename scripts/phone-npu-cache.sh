#!/usr/bin/env bash
# Phone benchmark & bit-identity verification script for T3 (NPU cache cap fix + post-prefill reclaim).
# Runs on a connected Android device (Samsung Galaxy S26 / Snapdragon 8 Elite) via adb (~45 min full suite).
#
# Measurements:
#   Arms:
#     gpu_base    : NPU off (shipping GPU chunked prefill flags, 5458 MB cache baseline)
#     npu_legacy  : NPU on, Dec-21 legacy cap (reserve=900, cap=3584, reclaim=off)
#     npu_cap720  : NPU on, slab-audit cap fix (reserve=720, cap=4738, reclaim=off)
#     npu_release : NPU on, Design A (TF_VK_HMX_RELEASE_AFTER_PREFILL=1)
#     npu_arena   : NPU on, Design B (TF_VK_HMX_SHARED_ARENA=1, auto-fallback to Design A)
#   Workloads:
#     p2k         : ~2k-token document reading + 64-token answer
#     4.8k+600    : ~4.8k-token document reading + 600-token answer
#     2turn       : 2-turn conversation (p2k read + 64-token answer, then follow-up + 64-token answer)
#
# Usage:
#   MODEL_DIR=/data/local/tmp/qwen4-35b-a3b \
#   TS_PACK=/data/local/tmp/qwen4-35b-a3b/experts_ts.bin \
#     ./scripts/phone-npu-cache.sh
#
# Optional env overrides:
#   ADB_SERIAL      adb device serial (default: single connected device)
#   PHONE_BIN_DIR   device staging directory (default: /data/local/tmp/tf_npu_cache)
#   VK_OUT_DIR      host native build dir containing fold8-vk-chat & libtensorfold_vulkan.so (default: ./.native)
#   HMX_SKEL_SO     path to libhmx_prefill_skel.so on host (default: app/src/main/jniLibs/arm64-v8a/libhmx_prefill_skel.so)
#   P2K_FILE        optional host text file for ~2k-token doc (auto-generated synthetic prose if unset)
#   P48K_FILE       optional host text file for ~4.8k-token doc (auto-generated synthetic prose if unset)
#   COOLDOWN_S      seconds to wait between arms for S26 thermal recovery (default: 75)
#   SKIP_PUSH       set to 1 to reuse binaries already on device (default: 0)
#   INCLUDE_LEGACY  set to 0 to skip the Dec-21 3584 MB legacy reference arm (default: 1)
#   OUT_DIR         host directory for raw logs and summary table (default: ./bench-npu-cache-<timestamp>)

set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
VK_OUT_DIR="${VK_OUT_DIR:-$ROOT/.native}"
HMX_SKEL_SO="${HMX_SKEL_SO:-$ROOT/app/src/main/jniLibs/arm64-v8a/libhmx_prefill_skel.so}"
PHONE_BIN_DIR="${PHONE_BIN_DIR:-/data/local/tmp/tf_npu_cache}"
MODEL_DIR="${MODEL_DIR:-/data/local/tmp/qwen4-35b-a3b}"
TS_PACK="${TS_PACK:-$MODEL_DIR/experts_ts.bin}"
COOLDOWN_S="${COOLDOWN_S:-75}"
SKIP_PUSH="${SKIP_PUSH:-0}"
INCLUDE_LEGACY="${INCLUDE_LEGACY:-1}"
RUN_STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-$ROOT/bench-npu-cache-$RUN_STAMP}"

ADB=(adb)
if [ -n "${ADB_SERIAL:-}" ]; then
  ADB=(adb -s "$ADB_SERIAL")
fi

mkdir -p "$OUT_DIR"

echo "=== T3 Phone NPU Cache Suite ==="
echo "MODEL_DIR=$MODEL_DIR"
echo "TS_PACK=$TS_PACK"
echo "PHONE_BIN_DIR=$PHONE_BIN_DIR"
echo "OUT_DIR=$OUT_DIR"
echo "COOLDOWN_S=$COOLDOWN_S"

# Verify adb connection and device info.
"${ADB[@]}" get-state >/dev/null
DEV_MODEL="$("${ADB[@]}" shell getprop ro.product.model | tr -d '\r')"
MEM_TOTAL="$("${ADB[@]}" shell grep -m1 '^MemTotal:' /proc/meminfo | tr -d '\r')"
echo "DEVICE=$DEV_MODEL ($MEM_TOTAL)"

# Stage binaries on phone unless SKIP_PUSH=1.
"${ADB[@]}" shell "mkdir -p '$PHONE_BIN_DIR'"
if [ "$SKIP_PUSH" != "1" ]; then
  for f in "$VK_OUT_DIR/fold8-vk-chat" "$VK_OUT_DIR/libtensorfold_vulkan.so"; do
    if [ ! -f "$f" ]; then
      echo "ERROR: missing $f — run ./scripts/build-native.sh first." >&2
      exit 1
    fi
  done
  "${ADB[@]}" push "$VK_OUT_DIR/fold8-vk-chat" "$PHONE_BIN_DIR/fold8-vk-chat" >/dev/null
  "${ADB[@]}" push "$VK_OUT_DIR/libtensorfold_vulkan.so" "$PHONE_BIN_DIR/libtensorfold_vulkan.so" >/dev/null
  if [ -f "$HMX_SKEL_SO" ]; then
    "${ADB[@]}" push "$HMX_SKEL_SO" "$PHONE_BIN_DIR/libhmx_prefill_skel.so" >/dev/null
  else
    echo "WARN: $HMX_SKEL_SO not found locally; assuming phone already has libhmx_prefill_skel.so in $PHONE_BIN_DIR or system paths." >&2
  fi
  "${ADB[@]}" shell "chmod 755 '$PHONE_BIN_DIR/fold8-vk-chat'"
fi

# Generate deterministic, self-contained synthetic reading documents (no private eval text)
# or load user-provided P2K_FILE / P48K_FILE, and serialize them as JSON message arrays.
python3 - "$OUT_DIR" "${P2K_FILE:-}" "${P48K_FILE:-}" <<'PY'
import json, os, sys

out_dir, p2k_path, p48k_path = sys.argv[1], sys.argv[2], sys.argv[3]

def synth_doc(target_sections: int) -> str:
    topics = [
        ("memory_hierarchy", "L1/L2 cache line alignment, DMA-BUF coherency across heterogeneous compute engines, and slab fragmentation behavior under 64 MiB virtual pools"),
        ("expert_routing", "sparse mixture-of-experts activation skew, Zipfian expert hot-sets across 40 transformer layers, and LFU eviction decay curves during long-horizon decoding"),
        ("vulkan_dispatch", "indirect compute dispatch batching, subgroup size control, cooperative matrix accumulation, and pipeline barrier minimization on mobile GPUs"),
        ("hexagon_hmx", "INT4 weight packing with 64-element group scales, FP16 activation staging in FastRPC ION buffers, and tile-major throughput scaling across 512-token chunks"),
        ("thermal_control", "sustained clock stability under passively cooled smartphone envelopes, die temperature monitoring, and bandwidth-versus-compute energy trade-offs"),
        ("quantization_error", "ternary two-plane bit-packing, Hadamard rotation invariance, outlier sidecar low-rank compensation, and bit-identical logits verification"),
    ]
    parts = [
        "Technical Architecture Monograph: Mobile Heterogeneous Inference Systems.\n"
        "Each numbered engineering section below documents a distinct subsystem measurement and design trade-off.\n"
    ]
    for i in range(1, target_sections + 1):
        name, desc = topics[(i - 1) % len(topics)]
        parts.append(
            f"\nSection {i:03d} [{name}]: "
            f"In revision {100 + i}, the runtime team analyzed {desc}. "
            f"Benchmark trial T-{i:03d} recorded {24 + (i * 7) % 61} ms median latency across "
            f"{32 + (i * 13) % 96} active experts per chunk, with a cache hit ratio of "
            f"{81 + (i * 3) % 18}.{i % 10}% and storage throughput of {1800 + (i * 29) % 900} MB/s. "
            f"Key engineering conclusion {i:03d}: keeping non-cache allocations compact in 64 MiB slabs "
            f"reduces page-table pressure and preserves contiguous capacity for routed weights without altering "
            f"floating-point reduction order or deterministic argmax outputs."
        )
    return "\n".join(parts)

if p2k_path and os.path.isfile(p2k_path):
    p2k_text = open(p2k_path, "r", encoding="utf-8").read()
else:
    # ~19 sections ~= ~2,100 tokens with Qwen tokenizer
    p2k_text = synth_doc(19)

if p48k_path and os.path.isfile(p48k_path):
    p48k_text = open(p48k_path, "r", encoding="utf-8").read()
else:
    # ~44 sections ~= ~4,800 tokens with Qwen tokenizer
    p48k_text = synth_doc(44)

def write_json(fname, msgs):
    with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as f:
        json.dump(msgs, f, ensure_ascii=True)

write_json("msg_p2k.json", [
    {"role": "user", "content": p2k_text + "\n\nSummarize the three main engineering themes from the sections above in one concise paragraph."}
])
write_json("msg_48k.json", [
    {"role": "user", "content": p48k_text + "\n\nWrite a thorough, structured technical summary covering every major subsystem described above (memory hierarchy, expert routing, Vulkan dispatch, Hexagon HMX, thermal control, and quantization error) with specific trial numbers cited from the text."}
])
write_json("msg_2turn_t1.json", [
    {"role": "user", "content": p2k_text + "\n\nList the five highest-numbered sections mentioned above and their subsystem names."}
])
write_json("msg_2turn_t2.json", [
    {"role": "user", "content": p2k_text + "\n\nList the five highest-numbered sections mentioned above and their subsystem names."},
    {"role": "assistant", "content": "The highest-numbered sections cover thermal control, quantization error, memory hierarchy, expert routing, and Vulkan dispatch."},
    {"role": "user", "content": "Now explain how slab fragmentation interacts with expert cache capacity across turns, citing the numbers from Section 001 and Section 010."}
])
PY

for jf in msg_p2k.json msg_48k.json msg_2turn_t1.json msg_2turn_t2.json; do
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
printf "arm\tdoc\tmode\tprefill_toks\tprefill_tps\tgen_toks\tdecode_tps\tprefill_loads\tdecode_loads\ttotal_loads\tread_cache_mb\tdecode_cache_mb\trss_mb\tpeak_rss_mb\tlogits_sha\n" > "$SUMMARY_TSV"
printf "%-12s %-10s %-8s %7s %8s %6s %8s %8s %8s %8s %8s %8s %7s %8s %s\n" \
  "ARM" "DOC" "MODE" "PF_TOK" "PF_TPS" "GEN" "DEC_TPS" "PF_LD" "DEC_LD" "TOT_LD" "RD_MB" "DEC_MB" "RSS_MB" "PEAK_MB" "LOGITS_SHA"

parse_and_emit() {
  local arm="$1"
  local doc="$2"
  local log_file="$3"
  local turn_idx="$4"
  python3 - "$arm" "$doc" "$log_file" "$turn_idx" "$SUMMARY_TSV" <<'PY'
import re, sys

arm, doc, log_path, turn_idx_s, tsv_path = sys.argv[1:6]
turn_idx = int(turn_idx_s)
txt = open(log_path, "r", encoding="utf-8", errors="replace").read()

profs = re.findall(r"VK_CHAT_PROFILE[^\n]*", txt)
dones = re.findall(r"VK_CHAT_DONE[^\n]*", txt)
reps  = re.findall(r"VK_CACHE_REPORT[^\n]*", txt)

def get_kv(line, key, default="-"):
    m = re.search(rf"\b{re.escape(key)}=([^\s)]+)", line)
    return m.group(1) if m else default

prof = profs[turn_idx] if turn_idx < len(profs) else ""
done = dones[turn_idx] if turn_idx < len(dones) else ""
rep  = reps[turn_idx]  if turn_idx < len(reps)  else ""

mode    = get_kv(rep, "hmx_reclaim")
pf_tok  = get_kv(prof, "prefill_tokens")
pf_tps  = get_kv(prof, "prefill_tps")
gen_tok = get_kv(done, "generated")
m_dtps  = re.search(r"\(([0-9.]+)\s+tok/s\)", done)
dec_tps = m_dtps.group(1) if m_dtps else "-"

pf_ld   = get_kv(rep, "prefill_loads", get_kv(prof, "prefill_expert_loads"))
dec_ld  = get_kv(rep, "decode_loads")
tot_ld  = get_kv(rep, "total_loads")
rd_mb   = get_kv(rep, "read_cache_mb", get_kv(prof, "read_cache_mb"))
dec_mb  = get_kv(rep, "decode_cache_mb")
rss_mb  = get_kv(rep, "rss_mb")
peak_mb = get_kv(rep, "vm_hwm_mb")
sha     = get_kv(rep, "logits_sha", get_kv(done, "logits_sha"))

with open(tsv_path, "a", encoding="utf-8") as f:
    f.write("\t".join([arm, doc, mode, pf_tok, pf_tps, gen_tok, dec_tps, pf_ld, dec_ld, tot_ld, rd_mb, dec_mb, rss_mb, peak_mb, sha]) + "\n")

print(f"{arm:<12} {doc:<10} {mode:<8} {pf_tok:>7} {pf_tps:>8} {gen_tok:>6} {dec_tps:>8} {pf_ld:>8} {dec_ld:>8} {tot_ld:>8} {rd_mb:>8} {dec_mb:>8} {rss_mb:>7} {peak_mb:>8} {sha}")
PY
}

run_case() {
  local arm="$1"
  local doc="$2"
  local max_tok="$3"
  local env_extra="$4"
  local msg1="$5"
  local msg2="${6:-}"
  local log_file="$OUT_DIR/${arm}_${doc}.log"
  local dsp_path="$PHONE_BIN_DIR;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"

  local remote_cmd="cd '$PHONE_BIN_DIR' && \
    LD_LIBRARY_PATH='$PHONE_BIN_DIR' \
    ADSP_LIBRARY_PATH='$dsp_path' \
    DSP_LIBRARY_PATH='$dsp_path' \
    TF_VK_TS_PACK='$TS_PACK' \
    TF_VK_HEAT_FILE='$PHONE_BIN_DIR/bench_heat.bin' \
    TF_VK_MAX_CTX=8192 \
    TF_VK_PREFILL_CHUNK=512 \
    TF_VK_PREFILL_MOE_MB=1 \
    TF_VK_PREFILL_MB=1 \
    TF_VK_GDN_CHUNK=16 \
    TF_VK_PF_AUTO=1 \
    TF_VK_REASONING_EFFORT=off \
    TF_VK_LOGITS_SHA=1 \
    TF_VK_SLAB_AUDIT=1 \
    TF_VK_CHAT_MAX_TOKENS='$max_tok' \
    $env_extra \
    ./fold8-vk-chat '$MODEL_DIR' \"\$(cat '$PHONE_BIN_DIR/$msg1')\""

  if [ -n "$msg2" ]; then
    remote_cmd="$remote_cmd \"\$(cat '$PHONE_BIN_DIR/$msg2')\""
  fi

  "${ADB[@]}" shell "$remote_cmd" >"$log_file" 2>&1 || {
    echo "ERROR: $arm/$doc failed — inspect $log_file" >&2
    tail -n 30 "$log_file" >&2
    return 1
  }

  if [ -n "$msg2" ]; then
    parse_and_emit "$arm" "${doc}-t1" "$log_file" 0
    parse_and_emit "$arm" "${doc}-t2" "$log_file" 1
  else
    parse_and_emit "$arm" "$doc" "$log_file" 0
  fi
}

ARMS=("gpu_base")
if [ "$INCLUDE_LEGACY" = "1" ]; then
  ARMS+=("npu_legacy")
fi
ARMS+=("npu_cap720" "npu_release" "npu_arena")

arm_env() {
  case "$1" in
    gpu_base)
      echo "TF_VK_HMX_PREFILL=0 TF_VK_HMX_RELEASE_AFTER_PREFILL=0 TF_VK_HMX_SHARED_ARENA=0"
      ;;
    npu_legacy)
      echo "TF_VK_HMX_PREFILL=1 TF_VK_HMX_RESERVE_MB=900 TF_VK_HMX_CAP_MB=3584 TF_VK_HMX_RELEASE_AFTER_PREFILL=0 TF_VK_HMX_SHARED_ARENA=0"
      ;;
    npu_cap720)
      echo "TF_VK_HMX_PREFILL=1 TF_VK_HMX_RELEASE_AFTER_PREFILL=0 TF_VK_HMX_SHARED_ARENA=0"
      ;;
    npu_release)
      echo "TF_VK_HMX_PREFILL=1 TF_VK_HMX_RELEASE_AFTER_PREFILL=1 TF_VK_HMX_SHARED_ARENA=0"
      ;;
    npu_arena)
      echo "TF_VK_HMX_PREFILL=1 TF_VK_HMX_RELEASE_AFTER_PREFILL=0 TF_VK_HMX_SHARED_ARENA=1"
      ;;
    *)
      echo "Unknown arm: $1" >&2; exit 1
      ;;
  esac
}

first_run=1
for arm in "${ARMS[@]}"; do
  env_str="$(arm_env "$arm")"

  if [ "$first_run" = "0" ]; then cooldown; fi
  first_run=0
  run_case "$arm" "p2k" 64 "$env_str" "msg_p2k.json"

  cooldown
  run_case "$arm" "4.8k+600" 600 "$env_str" "msg_48k.json"

  if [ "$arm" = "npu_cap720" ] || [ "$arm" = "npu_release" ] || [ "$arm" = "npu_arena" ]; then
    cooldown
    run_case "$arm" "2turn" 64 "$env_str" "msg_2turn_t1.json" "msg_2turn_t2.json"
  fi
done

echo ""
echo "=== Bit-Identity Check Across NPU Arms (logits_sha) ==="
python3 - "$SUMMARY_TSV" <<'PY'
import csv, sys

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8"), delimiter="\t"))
by_doc = {}
for r in rows:
    if r["arm"].startswith("npu_"):
        by_doc.setdefault(r["doc"], []).append((r["arm"], r["logits_sha"]))

ok = True
for doc, pairs in by_doc.items():
    shas = {s for _, s in pairs}
    valid = all(s not in ("-", "", "0000000000000000") for _, s in pairs)
    if len(shas) == 1 and valid:
        print(f"PASS  {doc:<10} logits_sha={next(iter(shas))} ({len(pairs)} NPU arms identical)")
    else:
        ok = False
        detail = ", ".join(f"{a}={s}" for a, s in pairs)
        print(f"FAIL  {doc:<10} mismatch/invalid: {detail}")

print("OVERALL_EXACTNESS=" + ("PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
PY

echo "Full logs and TSV saved in: $OUT_DIR"
