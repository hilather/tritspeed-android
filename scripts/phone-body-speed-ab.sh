#!/usr/bin/env bash
# Cooled, interleaved phone A/B benchmark for P953 ternary body decode speed vs 4-bit body.
#
# Modes (MODE=core|ablation|all, default core; ABLATION=1 is an alias for MODE=all):
#   core     : 6 core arms ({p953_new, p953_old, q4_4bit} x {lora_off, lora_on})
#   ablation : per-item ablation arms isolating each Round 1 & Round 2 switch on top of p953_old/p953_new
#              (gemv_4r, gemv_8r, sn_1r, sn_4r, fuse_hc_up, fuse_mlp_rot, sh_v2, rot2048_v2,
#               lora_ovl, deep_chain=12, chain38, esc4 sub-4.94 bpw, 4r+1r combo, sn64_mb=0)
#   all      : both core + full per-item ablation suite
# Protocol:
#   - Temperature-gated cooldown before every run (polls battery/thermal temp <= MAX_TEMP_C).
#   - Interleaved arm order across REPS >= 3 repetitions (rotated order each rep).
#   - Warm Turn 2 (Turn 1 warms caches & KV; Turn 2 measures 96-token decode).
#   - Per-kernel GPU breakdown pass (TF_VK_KERNEL_PROF=1 by default) for core arms.
#   - Prints tok/s per arm, vs p953_old and vs 4-bit, empirical VK_P953_ESC4 weight stats,
#     LOGITS_SHA / top1_sha bit-exactness across EVERY P953 arm, and a strict GATE line.
#
# Usage:
#   bash scripts/phone-body-speed-ab.sh
#   MODE=ablation bash scripts/phone-body-speed-ab.sh
#   MODE=all bash scripts/phone-body-speed-ab.sh
# Optional overrides:
#   MODE=core|ablation|all REPS=3 MAX_TOKENS=96 MAX_TEMP_C=35 MIN_COOLDOWN_S=10 COOLDOWN_MAX_S=180 \
#   KPROF_MODE=1 BUILD_PUSH=0 PHONE_BIN_DIR=/data/local/tmp/tf_p953_speed_ab \
#   MODEL_DIR=/sdcard/Android/data/io.hilather.tritspeed/files/Qwen4-35B-A3B-Heretic-NVFP4 \
#     bash scripts/phone-body-speed-ab.sh

set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
APP_PKG="${APP_PKG:-io.hilather.tritspeed}"
APP_FILES_ROOT="${APP_FILES_ROOT:-/sdcard/Android/data/${APP_PKG}/files}"
MODEL_DIR="${MODEL_DIR:-$APP_FILES_ROOT/Qwen4-35B-A3B-Heretic-NVFP4}"
TS_PACK="${TS_PACK:-$MODEL_DIR/experts_sg.bin}"
ROUTER_OVERRIDE="${ROUTER_OVERRIDE:-$MODEL_DIR/router_sg.safetensors}"
BODY_PACK="${BODY_PACK:-$MODEL_DIR/body_ts.bin}"
LORA_PATH="${LORA_PATH:-$MODEL_DIR/lora_sg.safetensors}"
HERETIC_PACK="${HERETIC_PACK:-}"
CACHE_MB="${CACHE_MB:-5000}"

MODE="${MODE:-core}"
if [ "${ABLATION:-0}" = "1" ] && [ "$MODE" = "core" ]; then
  MODE="all"
fi
REPS="${REPS:-3}"
MAX_TOKENS="${MAX_TOKENS:-96}"
MAX_TEMP_C="${MAX_TEMP_C:-35.0}"
MIN_COOLDOWN_S="${MIN_COOLDOWN_S:-10}"
COOLDOWN_MAX_S="${COOLDOWN_MAX_S:-180}"
KPROF_MODE="${KPROF_MODE:-1}"
BUILD_PUSH="${BUILD_PUSH:-0}"
VK_OUT_DIR="${VK_OUT_DIR:-$ROOT/.native}"
PHONE_BIN_DIR="${PHONE_BIN_DIR:-/data/local/tmp/tf_p953_speed_ab}"
PHONE_CLI="${PHONE_CLI:-}"
RUN_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${OUT_DIR:-$ROOT/.phone-body-speed-ab-$RUN_STAMP}"

if [ "$REPS" -lt 3 ]; then
  echo "ERROR: REPS must be >= 3 for interleaved A/B validity (got REPS=$REPS)" >&2
  exit 1
fi

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x "/home/brewerm/venvs/t05-build/bin/python" ]; then
    PY="/home/brewerm/venvs/t05-build/bin/python"
  else
    PY="$(command -v python3)"
  fi
fi

ADB=(adb)
if [ -n "${ADB_SERIAL:-}" ]; then
  ADB=(adb -s "$ADB_SERIAL")
fi

mkdir -p "$OUT_DIR"
"${ADB[@]}" get-state >/dev/null
DEV_MODEL="$("${ADB[@]}" shell getprop ro.product.model | tr -d '\r')"

if [ "$BUILD_PUSH" = "1" ]; then
  sh "$ROOT/scripts/build-native.sh"
  sh "$ROOT/engine/vulkan_m1/build_chat_cli.sh"
fi

"${ADB[@]}" shell "mkdir -p '$PHONE_BIN_DIR'"

if [ -z "$PHONE_CLI" ]; then
  if [ -x "$VK_OUT_DIR/fold8-vk-chat" ] && [ -f "$VK_OUT_DIR/libtensorfold_vulkan.so" ]; then
    "${ADB[@]}" push "$VK_OUT_DIR/fold8-vk-chat" "$PHONE_BIN_DIR/fold8-vk-chat" >/dev/null
    "${ADB[@]}" push "$VK_OUT_DIR/libtensorfold_vulkan.so" "$PHONE_BIN_DIR/libtensorfold_vulkan.so" >/dev/null
    "${ADB[@]}" shell "chmod 755 '$PHONE_BIN_DIR/fold8-vk-chat'"
    PHONE_CLI="$PHONE_BIN_DIR/fold8-vk-chat"
  else
    for cand in \
      "$PHONE_BIN_DIR/fold8-vk-chat" \
      /data/local/tmp/fold8-vk-chat \
      /data/local/tmp/tritspeed-one-submit/fold8-vk-chat; do
      if "${ADB[@]}" shell "[ -x '$cand' ]" >/dev/null 2>&1; then
        PHONE_CLI="$cand"
        break
      fi
    done
  fi
fi

if [ -z "$PHONE_CLI" ] || ! "${ADB[@]}" shell "[ -x '$PHONE_CLI' ]" >/dev/null 2>&1; then
  echo "ERROR: fold8-vk-chat not found. Build with BUILD_PUSH=1 or set PHONE_CLI=/path/on/phone/fold8-vk-chat." >&2
  exit 1
fi
PHONE_CLI_DIR="$(dirname "$PHONE_CLI")"

# Verify required model files on device before starting.
for rf in "$MODEL_DIR/config.json" "$TS_PACK" "$BODY_PACK" "$LORA_PATH"; do
  if ! "${ADB[@]}" shell "[ -f '$rf' ]" >/dev/null 2>&1; then
    echo "ERROR: missing required file on phone: $rf" >&2
    exit 1
  fi
done
if [ -n "$ROUTER_OVERRIDE" ]; then
  if ! "${ADB[@]}" shell "[ -f '$ROUTER_OVERRIDE' ]" >/dev/null 2>&1; then
    echo "ERROR: missing router override on phone: $ROUTER_OVERRIDE" >&2
    exit 1
  fi
fi

echo "# phone-body-speed-ab device=${DEV_MODEL} cli=${PHONE_CLI} reps=${REPS} max_tokens=${MAX_TOKENS} max_temp_c=${MAX_TEMP_C} out=${OUT_DIR}"

# Build fixed 2-turn prompts: Turn 1 warms caches/KV; Turn 2 generates 96 measured answer tokens.
"$PY" - "$OUT_DIR/turn1.json" "$OUT_DIR/turn2.json" <<'PY'
import json, sys
t1_path, t2_path = sys.argv[1], sys.argv[2]
turn1 = [
    {"role": "system", "content": "You are a concise, technically precise assistant."},
    {"role": "user", "content": "Briefly explain how a Walsh-Hadamard transform spreads outliers across coordinates."},
]
turn2 = turn1 + [
    {"role": "assistant", "content": "A Walsh-Hadamard transform mixes every coordinate with equal magnitude +-1/sqrt(N) weights, redistributing isolated large activations uniformly across the block so low-bit quantizers see near-Gaussian inputs."},
    {"role": "user", "content": "Now explain step by step how a mobile GPU executes a quantized matrix-vector multiply during token-by-token decoding, covering memory bandwidth, cache reuse, warp reductions, and pipeline barriers."},
]
with open(t1_path, "w", encoding="utf-8") as f:
    json.dump(turn1, f)
with open(t2_path, "w", encoding="utf-8") as f:
    json.dump(turn2, f)
PY

"${ADB[@]}" push "$OUT_DIR/turn1.json" "$PHONE_BIN_DIR/turn1.json" >/dev/null
"${ADB[@]}" push "$OUT_DIR/turn2.json" "$PHONE_BIN_DIR/turn2.json" >/dev/null

read_phone_temp_c() {
  local raw
  raw="$("${ADB[@]}" shell "dumpsys battery 2>/dev/null | grep -m1 'temperature:'" | tr -d '\r' || true)"
  if [ -n "$raw" ]; then
    local t10
    t10="$(printf '%s\n' "$raw" | awk '{print $2}')"
    if [ -n "$t10" ] && printf '%s' "$t10" | grep -qE '^[0-9]+$'; then
      "$PY" -c "print(f'{int($t10)/10.0:.1f}')"
      return
    fi
  fi
  local tz
  tz="$("${ADB[@]}" shell "cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null" | tr -d '\r' || true)"
  if [ -n "$tz" ] && printf '%s' "$tz" | grep -qE '^[0-9]+$'; then
    "$PY" -c "v=int($tz); print(f'{(v/1000.0 if v>1000 else v/10.0):.1f}')"
    return
  fi
  echo "0.0"
}

wait_for_cool() {
  sleep "$MIN_COOLDOWN_S"
  local waited="$MIN_COOLDOWN_S"
  local temp_c
  temp_c="$(read_phone_temp_c)"
  while [ "$waited" -lt "$COOLDOWN_MAX_S" ]; do
    local is_cool
    is_cool="$("$PY" -c "t=float('$temp_c'); print(1 if (t <= 0.0 or t <= float('$MAX_TEMP_C')) else 0)")"
    if [ "$is_cool" = "1" ]; then
      break
    fi
    sleep 5
    waited=$((waited + 5))
    temp_c="$(read_phone_temp_c)"
  done
  echo "$temp_c"
}

build_arm_env() {
  local arm="$1"
  local heat_file="$2"
  local kprof="$3"
  local env_str="LD_LIBRARY_PATH='$PHONE_CLI_DIR' TF_VK_TS_PACK='$TS_PACK' TF_VK_PREFILL_CHUNK=512 TF_VK_PREFILL_MOE_MB=1 TF_VK_PREFILL_MB=1 TF_VK_GDN_CHUNK=16 TF_VK_PF_AUTO=1 TF_VK_CACHE_SAFE_CLAMP=1 TF_VK_CACHE_MB=$CACHE_MB TF_VK_MAX_CTX=4096 TF_VK_CHAT_MAX_TOKENS=$MAX_TOKENS TF_VK_REASONING_EFFORT=off TF_VK_MTP=1 TF_VK_EXP_Q2=0 TF_VK_HMX_PREFILL=0 TF_VK_LOGITS_SHA=1 TF_VK_HEAT_FILE='$heat_file'"
  if [ -n "$ROUTER_OVERRIDE" ]; then
    env_str="$env_str TF_VK_ROUTER_OVERRIDE='$ROUTER_OVERRIDE'"
  fi
  if [ -n "$HERETIC_PACK" ]; then
    env_str="$env_str TF_VK_HERETIC_EDIT='$HERETIC_PACK' TF_VK_HERETIC_EXPERTS_ONLY=1"
  fi
  if [ "$kprof" != "0" ]; then
    env_str="$env_str TF_VK_KERNEL_PROF=$kprof"
  fi
  case "$arm" in
    p953_new_lora_off)
      env_str="$env_str TF_VK_TERNARY_BODY='$BODY_PACK' TF_VK_P953_LEGACY=0"
      ;;
    p953_old_lora_off)
      env_str="$env_str TF_VK_TERNARY_BODY='$BODY_PACK' TF_VK_P953_LEGACY=1"
      ;;
    q4_4bit_lora_off)
      env_str="$env_str TF_VK_P953_LEGACY=0"
      ;;
    p953_new_lora_on)
      env_str="$env_str TF_VK_TERNARY_BODY='$BODY_PACK' TF_VK_P953_LEGACY=0 TF_VK_LORA='$LORA_PATH'"
      ;;
    p953_old_lora_on)
      env_str="$env_str TF_VK_TERNARY_BODY='$BODY_PACK' TF_VK_P953_LEGACY=1 TF_VK_LORA='$LORA_PATH'"
      ;;
    q4_4bit_lora_on)
      env_str="$env_str TF_VK_P953_LEGACY=0 TF_VK_LORA='$LORA_PATH'"
      ;;
    p953_add_gemv_4r)
      env_str="$env_str TF_VK_TERNARY_BODY='$BODY_PACK' TF_VK_P953_LEGACY=1 TF_VK_P953_GEMV_V2=1"
      ;;
    p953_add_gemv_8r)
      env_str="$env_str TF_VK_TERNARY_BODY='$BODY_PACK' TF_VK_P953_LEGACY=1 TF_VK_P953_GEMV_V2=2"
      ;;
    p953_add_sn_1r)
      env_str="$env_str TF_VK_TERNARY_BODY='$BODY_PACK' TF_VK_P953_LEGACY=1 TF_VK_P953_SN_V2=1"
      ;;
    p953_add_sn_4r)
      env_str="$env_str TF_VK_TERNARY_BODY='$BODY_PACK' TF_VK_P953_LEGACY=1 TF_VK_P953_SN_V2=2"
      ;;
    p953_add_fuse_hc_up)
      env_str="$env_str TF_VK_TERNARY_BODY='$BODY_PACK' TF_VK_P953_LEGACY=1 TF_VK_P953_FUSE_HC_UP=1"
      ;;
    p953_add_fuse_mlp_rot)
      env_str="$env_str TF_VK_TERNARY_BODY='$BODY_PACK' TF_VK_P953_LEGACY=1 TF_VK_P953_FUSE_MLP_ROT=1"
      ;;
    p953_add_sh_v2)
      env_str="$env_str TF_VK_TERNARY_BODY='$BODY_PACK' TF_VK_P953_LEGACY=1 TF_VK_P953_SH_V2=1"
      ;;
    p953_add_rot2048_v2)
      env_str="$env_str TF_VK_TERNARY_BODY='$BODY_PACK' TF_VK_P953_LEGACY=1 TF_VK_P953_ROT2048_V2=1"
      ;;
    p953_add_lora_ovl_on)
      env_str="$env_str TF_VK_TERNARY_BODY='$BODY_PACK' TF_VK_P953_LEGACY=1 TF_VK_P953_LORA_OVL=1 TF_VK_LORA='$LORA_PATH'"
      ;;
    p953_add_deep_chain)
      env_str="$env_str TF_VK_TERNARY_BODY='$BODY_PACK' TF_VK_P953_LEGACY=0 TF_VK_P953_DEEP_CHAIN=1"
      ;;
    p953_add_chain38)
      env_str="$env_str TF_VK_TERNARY_BODY='$BODY_PACK' TF_VK_P953_LEGACY=0 TF_VK_P953_DEEP_CHAIN=1 TF_VK_CHAIN_LAYERS=38"
      ;;
    p953_add_esc4)
      env_str="$env_str TF_VK_TERNARY_BODY='$BODY_PACK' TF_VK_P953_LEGACY=0 TF_VK_P953_ESC4=1"
      ;;
    p953_new_4r1r)
      env_str="$env_str TF_VK_TERNARY_BODY='$BODY_PACK' TF_VK_P953_LEGACY=0 TF_VK_P953_GEMV_V2=1 TF_VK_P953_SN_V2=1"
      ;;
    p953_new_sn64_off)
      env_str="$env_str TF_VK_TERNARY_BODY='$BODY_PACK' TF_VK_P953_LEGACY=0 TF_VK_P953_SN64_MB=0"
      ;;
    *)
      echo "ERROR: unknown arm $arm" >&2
      exit 1
      ;;
  esac
  printf '%s' "$env_str"
}

RESULTS_TSV="$OUT_DIR/reps.tsv"
printf 'rep\tarm\ttemp_c\tt2_gen\tt2_ms\tt2_tps\tmtp_acc\tdisp_tok\tbar_tok\tsub_tok\tlogits_sha\ttop1_sha\n' > "$RESULTS_TSV"

run_one() {
  local rep="$1"
  local arm="$2"
  local kprof="$3"
  local tag="$4"
  local temp_c
  temp_c="$(wait_for_cool)"
  local log_file="$OUT_DIR/${tag}_${arm}.log"
  local heat_file="$PHONE_BIN_DIR/heat_${RUN_STAMP}_${tag}_${arm}.bin"
  local env_str
  env_str="$(build_arm_env "$arm" "$heat_file" "$kprof")"

  "${ADB[@]}" shell "$env_str '$PHONE_CLI' '$MODEL_DIR' \"\$(cat '$PHONE_BIN_DIR/turn1.json')\" \"\$(cat '$PHONE_BIN_DIR/turn2.json')\"" \
    >"$log_file" 2>&1 || true

  if [ "$kprof" = "0" ]; then
    "$PY" - "$rep" "$arm" "$temp_c" "$log_file" <<'PY' | tee -a "$RESULTS_TSV"
import re, sys
rep, arm, temp_c, path = sys.argv[1:5]
txt = open(path, encoding="utf-8", errors="replace").read()
dones = re.findall(
    r"VK_CHAT_DONE generated=(\d+) decode_ms=(\d+) \(([0-9.]+) tok/s\) mtp_acc=(\d+/\d+).*?logits_sha=([0-9a-f]+)(?:\s+top1_sha=([0-9a-f]+))?",
    txt,
)
counts = re.findall(
    r"VK_DECODE_COUNTS tokens=\d+ dispatches=\d+ barriers=\d+ submits=\d+ disp_per_tok=([0-9.]+) bar_per_tok=([0-9.]+) sub_per_tok=([0-9.]+)",
    txt,
)
if len(dones) < 2:
    print(f"{rep}\t{arm}\t{temp_c}\t0\t0\t0.00\t0/0\t0.0\t0.0\t0.00\tERROR\tERROR")
    sys.exit(0)
d = dones[-1]
c = counts[-1] if len(counts) >= 2 else ("0.0", "0.0", "0.00")
top1 = d[5] if d[5] else "none"
print(f"{rep}\t{arm}\t{temp_c}\t{d[0]}\t{d[1]}\t{d[2]}\t{d[3]}\t{c[0]}\t{c[1]}\t{c[2]}\t{d[4]}\t{top1}")
PY
  fi
}

CORE_ARMS=(
  p953_new_lora_off
  p953_old_lora_off
  q4_4bit_lora_off
  p953_new_lora_on
  p953_old_lora_on
  q4_4bit_lora_on
)
ABLATION_ARMS=(
  p953_add_gemv_4r
  p953_add_gemv_8r
  p953_add_sn_1r
  p953_add_sn_4r
  p953_add_fuse_hc_up
  p953_add_fuse_mlp_rot
  p953_add_sh_v2
  p953_add_rot2048_v2
  p953_add_lora_ovl_on
  p953_add_deep_chain
  p953_add_chain38
  p953_add_esc4
  p953_new_4r1r
  p953_new_sn64_off
)

case "$MODE" in
  core)
    ARMS=("${CORE_ARMS[@]}")
    KPROF_ARMS=("${CORE_ARMS[@]}")
    ;;
  ablation)
    ARMS=("${CORE_ARMS[@]}" "${ABLATION_ARMS[@]}")
    KPROF_ARMS=(p953_new_lora_off p953_old_lora_off q4_4bit_lora_off p953_add_esc4 p953_add_deep_chain p953_new_4r1r)
    ;;
  all)
    ARMS=("${CORE_ARMS[@]}" "${ABLATION_ARMS[@]}")
    KPROF_ARMS=("${CORE_ARMS[@]}" p953_add_esc4 p953_add_deep_chain p953_add_chain38 p953_new_4r1r)
    ;;
  *)
    echo "ERROR: unknown MODE=$MODE (expected core, ablation, or all)" >&2
    exit 1
    ;;
esac

echo ""
echo "=== Interleaved Warm Turn-2 Decode Benchmark (mode=${MODE}, ${REPS} reps x ${#ARMS[@]} arms, ${MAX_TOKENS} tokens) ==="
printf 'rep\tarm\ttemp_c\tt2_gen\tt2_ms\tt2_tps\tmtp_acc\tdisp_tok\tbar_tok\tsub_tok\tlogits_sha\ttop1_sha\n'

for ((rep = 1; rep <= REPS; rep++)); do
  # Rotate starting arm each rep to eliminate systematic thermal ordering bias.
  shift_idx=$(( (rep - 1) % ${#ARMS[@]} ))
  for ((k = 0; k < ${#ARMS[@]}; k++)); do
    idx=$(( (k + shift_idx) % ${#ARMS[@]} ))
    run_one "$rep" "${ARMS[$idx]}" 0 "rep${rep}"
  done
done

echo ""
echo "=== Per-Kernel GPU Breakdown Pass (TF_VK_KERNEL_PROF=${KPROF_MODE}) ==="
for arm in "${KPROF_ARMS[@]}"; do
  run_one "kprof" "$arm" "$KPROF_MODE" "kprof"
done

EXPECT_ARMS="${ARMS[*]}" EXPECT_REPS="$REPS" "$PY" - "$RESULTS_TSV" "$OUT_DIR" <<'PY'
import csv, os, re, statistics, sys

tsv_path, out_dir = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(tsv_path, encoding="utf-8"), delimiter="\t"))

by_arm = {}
arms_order = []
for r in rows:
    if r["arm"] not in by_arm:
        arms_order.append(r["arm"])
    by_arm.setdefault(r["arm"], []).append(r)

print("\n=== Warm Turn-2 Summary (median / mean tok/s across reps) ===")
print(f"{'arm':22s} {'reps':>4s} {'med_tps':>8s} {'mean_tps':>8s} {'vs_old':>8s} {'vs_4bit':>8s} {'disp/t':>7s} {'bar/t':>7s} {'sub/t':>6s} {'exact':>5s} {'logits_sha':>16s}")

med_tps = {}
shas = {}
top1s = {}
for arm in arms_order:
    rs = by_arm.get(arm, [])
    tps_vals = [float(r["t2_tps"]) for r in rs if float(r["t2_tps"]) > 0]
    med = statistics.median(tps_vals) if tps_vals else 0.0
    mean = statistics.mean(tps_vals) if tps_vals else 0.0
    med_tps[arm] = med
    d_tok = statistics.median([float(r["disp_tok"]) for r in rs]) if rs else 0.0
    b_tok = statistics.median([float(r["bar_tok"]) for r in rs]) if rs else 0.0
    s_tok = statistics.median([float(r["sub_tok"]) for r in rs]) if rs else 0.0
    lset = sorted(set(r["logits_sha"] for r in rs))
    tset = sorted(set(r["top1_sha"] for r in rs))
    shas[arm] = lset
    top1s[arm] = tset
    lstr = lset[0] if len(lset) == 1 else "MIXED"
    tstr = tset[0] if len(tset) == 1 else "MIXED"
    shas[arm + "_row"] = (len(tps_vals), med, mean, d_tok, b_tok, s_tok, lstr, tstr)

all_p953_exact = True
for arm in arms_order:
    n_ok, med, mean, d_tok, b_tok, s_tok, lstr, tstr = shas[arm + "_row"]
    is_lora_on = arm.endswith("_lora_on") or arm.endswith("_ovl_on")
    q4_key = "q4_4bit_lora_on" if is_lora_on else "q4_4bit_lora_off"
    old_key = "p953_old_lora_on" if is_lora_on else "p953_old_lora_off"
    q4_m = med_tps.get(q4_key, 0.0)
    old_m = med_tps.get(old_key, 0.0)
    pct_q4 = ((med - q4_m) / q4_m * 100.0) if (q4_m > 0 and med > 0) else 0.0
    pct_old = ((med - old_m) / old_m * 100.0) if (old_m > 0 and med > 0) else 0.0
    pct_q4_s = f"{pct_q4:+6.2f}%" if arm != q4_key else "  base"
    pct_old_s = f"{pct_old:+6.2f}%" if (arm.startswith("p953_") and arm != old_key and old_m > 0) else ("  base" if arm == old_key else "   n/a")
    if arm.startswith("p953_"):
        ok_ex = (
            len(shas[arm]) == 1 and shas[arm][0] != "ERROR"
            and shas[arm] == shas.get(old_key, [])
            and top1s[arm] == top1s.get(old_key, [])
        )
        if not ok_ex:
            all_p953_exact = False
        ex_s = "OK" if ok_ex else "FAIL"
    else:
        ex_s = "ref"
    print(f"{arm:22s} {n_ok:4d} {med:8.2f} {mean:8.2f} {pct_old_s:>8s} {pct_q4_s:>8s} {d_tok:7.1f} {b_tok:7.1f} {s_tok:6.2f} {ex_s:>5s} {lstr:>16s}")

# Print empirical esc4 weight telemetry if present in any log
for fn in sorted(os.listdir(out_dir)):
    if not fn.endswith(".log"):
        continue
    txt = open(os.path.join(out_dir, fn), encoding="utf-8", errors="replace").read()
    m = re.search(r"^(VK_P953_ESC4 .*)$", txt, re.M)
    if m:
        print(f"\n=== Real-Model Weight Telemetry ({fn}) ===\n  {m.group(1)}")
        break

print("\n=== Per-Kernel GPU Decode Breakdown (Turn 2, top 15 kernels per arm) ===")
for arm in arms_order:
    kp = os.path.join(out_dir, f"kprof_{arm}.log")
    if not os.path.isfile(kp):
        continue
    txt = open(kp, encoding="utf-8", errors="replace").read()
    blocks = re.split(r"(?=VK_KPROF_SUMMARY tag=decode )", txt)
    dec_blocks = [b for b in blocks if b.startswith("VK_KPROF_SUMMARY tag=decode ")]
    if not dec_blocks:
        print(f"  [{arm}] no VK_KPROF_SUMMARY tag=decode block found")
        continue
    lines = dec_blocks[-1].splitlines()
    print(f"\n  [{arm}] {lines[0]}")
    shown = 0
    for line in lines[1:]:
        if line.startswith("VK_KPROF_KERNEL tag=decode "):
            print("    " + line)
            shown += 1
            if shown >= 15:
                break
        elif line.startswith("VK_KPROF_SUMMARY "):
            break

# Gate evaluation:
# 1. Bit-exactness: EVERY p953_* arm matches p953_old on BOTH logits_sha and top1_sha.
# 2. Speed: p953_new median tok/s >= 0.98 * q4_4bit median tok/s (<=2% gap) on BOTH lora_off and lora_on.
exact_off = (
    len(shas.get("p953_new_lora_off", [])) == 1 and shas["p953_new_lora_off"][0] != "ERROR"
    and shas["p953_new_lora_off"] == shas.get("p953_old_lora_off", [])
    and top1s["p953_new_lora_off"] == top1s.get("p953_old_lora_off", [])
)
exact_on = (
    len(shas.get("p953_new_lora_on", [])) == 1 and shas["p953_new_lora_on"][0] != "ERROR"
    and shas["p953_new_lora_on"] == shas.get("p953_old_lora_on", [])
    and top1s["p953_new_lora_on"] == top1s.get("p953_old_lora_on", [])
)
gap_off = ((med_tps.get("p953_new_lora_off", 0.0) - med_tps.get("q4_4bit_lora_off", 0.0)) / med_tps["q4_4bit_lora_off"] * 100.0) if med_tps.get("q4_4bit_lora_off", 0.0) > 0 else -100.0
gap_on = ((med_tps.get("p953_new_lora_on", 0.0) - med_tps.get("q4_4bit_lora_on", 0.0)) / med_tps["q4_4bit_lora_on"] * 100.0) if med_tps.get("q4_4bit_lora_on", 0.0) > 0 else -100.0
speed_off = (med_tps.get("p953_new_lora_off", 0.0) > 0 and gap_off >= -2.0)
speed_on = (med_tps.get("p953_new_lora_on", 0.0) > 0 and gap_on >= -2.0)

gate_ok = all_p953_exact and exact_off and exact_on and speed_off and speed_on
print(
    f"\nGATE={'PASS' if gate_ok else 'FAIL'} "
    f"all_p953_exact={int(all_p953_exact)} exact_off={int(exact_off)} exact_on={int(exact_on)} "
    f"gap_off={gap_off:+.2f}% (limit>=-2.00%) "
    f"gap_on={gap_on:+.2f}% (limit>=-2.00%)"
)
# Completeness: every arm the run was asked for needs EXPECT_REPS good reps (tok/s > 0, no ERROR sha).
expect_arms = os.environ.get("EXPECT_ARMS", "").split()
expect_reps = int(os.environ.get("EXPECT_REPS", "0") or 0)
incomplete = []
for arm in expect_arms:
    good = sum(1 for r in by_arm.get(arm, [])
               if float(r["t2_tps"]) > 0 and r["logits_sha"] != "ERROR" and r["top1_sha"] != "ERROR")
    if good < expect_reps:
        incomplete.append(f"{arm} {good}/{expect_reps}")
for arm in arms_order:
    if expect_arms and arm not in expect_arms:
        incomplete.append(f"{arm} unexpected")
if not expect_arms and not rows:
    incomplete.append("no rows")

# Exit status: a completed run whose only miss is the speed gate exits 0 (the verdict is in the GATE line),
# so job trackers record it as finished. A missing or errored arm exits 3, a bit-exactness break exits 2.
# GATE_EXIT=strict restores the old behaviour (exit 1 on any GATE=FAIL), and also exits 1 when incomplete.
if os.environ.get("GATE_EXIT", "") == "strict":
    sys.exit(0 if (gate_ok and not incomplete) else 1)
if incomplete:
    print("GATE_EXIT=3 (incomplete: " + ", ".join(incomplete) + ")")
    sys.exit(3)
if not all_p953_exact:
    print("GATE_EXIT=2 (bit-exactness break)")
    sys.exit(2)
print(f"GATE_EXIT=0 (run completed; verdict {'PASS' if gate_ok else 'FAIL'} above)")
sys.exit(0)
PY
