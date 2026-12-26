#!/usr/bin/env bash
# Round 3 (PR 75): Interleaved, cooled phone A/B benchmark & bit-exactness gate for:
#   1) Base (`off_base`): default chain_max=4 baseline.
#   2) Round 2 monolithic 1-submit (`on_one_submit` / `on_one_submit_overlap`): TF_VK_ONE_SUBMIT=1.
#   3) Round 3 pipelined split-submit (`on_split_submit` / `on_split_submit_overlap`):
#      TF_VK_ONE_SUBMIT=split (default 3 balanced chunks: 13+14+13 = 40 layers, double-CB pipelined,
#      ~2.76 submits/tok on warm Sinkguard, <= 383 dispatches/CB, ~16.7 ms/chunk).
#
# Runs Sinkguard first (cold Turn 1 + warm 0-miss Turn 2, mirroring EngineSetup.java:
# TF_VK_ROUTER_OVERRIDE, TF_VK_GDN_CHUNK=16, TF_VK_PF_AUTO=1), then Twinplane.
#
# Prints on EVERY turn of EVERY run:
#   submits_per_tok, main_gpu, wait_ms, ms_per_tok, mtp_ms, post_sha_ms, gpu_busy_tok,
#   gpu_idle_tok, flash_read_tok, one_submit (+ os_splits/os_chunks/os_rec/os_exec/os_fb),
#   LOGITS_SHA, top1_sha, temp_c, and bit_exact (hard non-zero exit gate on any SHA mismatch).
#
# Runtime budget: ~10-14 min (< 25 min) on Galaxy S26 (12 interleaved runs, COOLDOWN_S=30).
#
# Usage:
#   MODEL_DIR=/sdcard/tritspeed/qwen4-35b-a3b \
#     SINKGUARD_PACK=/sdcard/tritspeed/sinkguard/experts_ts.bin \
#     ROUTER_OVERRIDE=/sdcard/tritspeed/sinkguard/router_override.safetensors \
#     TWINPLANE_PACK=/sdcard/tritspeed/twinplane/experts_ts.bin \
#     [TWINPLANE_HERETIC=/sdcard/tritspeed/twinplane/heretic_experts.tshe] \
#     [TWINPLANE_FOLDED_PACK=/sdcard/tritspeed/twinplane/experts_ts_folded.bin] \
#     [LORA_PATH=/sdcard/tritspeed/adapter.safetensors] \
#     [SPLIT_MODE=split] [EXTRA_SPLIT_MODE=] [INCLUDE_READ_OVERLAP=0] \
#     [SINKGUARD_TURNS=2] [PF_AUTO=1] [RUN_KPROF=0] [COOLDOWN_S=30] [SKIP_BUILD=0] \
#     bash scripts/phone-one-submit-ab.sh
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
TSA_DIR="$ROOT"
if [ ! -f "$TSA_DIR/scripts/build-native.sh" ] && [ -f "$ROOT/tsa/scripts/build-native.sh" ]; then
  TSA_DIR="$ROOT/tsa"
fi
ADB="${ADB:-adb}"
PHONE_DIR="${PHONE_DIR:-/data/local/tmp/tritspeed-one-submit}"
COOLDOWN_S="${COOLDOWN_S:-30}"
SKIP_BUILD="${SKIP_BUILD:-0}"
RUN_KPROF="${RUN_KPROF:-0}"
SPLIT_MODE="${SPLIT_MODE:-split}"
EXTRA_SPLIT_MODE="${EXTRA_SPLIT_MODE:-}"
INCLUDE_READ_OVERLAP="${INCLUDE_READ_OVERLAP:-0}"
CACHE_MB="${CACHE_MB:-}"
MIN_FREE_MB="${MIN_FREE_MB:-1024}"
MAX_TOKENS="${MAX_TOKENS:-128}"
REASONING="${REASONING:-off}"
PF_AUTO="${PF_AUTO:-1}"
SINKGUARD_TURNS="${SINKGUARD_TURNS:-2}"
LORA_PATH="${LORA_PATH:-}"
ROUTER_OVERRIDE="${ROUTER_OVERRIDE:-}"
SINKGUARD_ROUTER_OVERRIDE="${SINKGUARD_ROUTER_OVERRIDE:-$ROUTER_OVERRIDE}"
TWINPLANE_ROUTER_OVERRIDE="${TWINPLANE_ROUTER_OVERRIDE:-}"
TWINPLANE_HERETIC="${TWINPLANE_HERETIC:-}"
TWINPLANE_FOLDED_PACK="${TWINPLANE_FOLDED_PACK:-}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${OUT_DIR:-$ROOT/.phone-one-submit-ab-$STAMP}"
mkdir -p "$OUT_DIR"

PY="${PYTHON:-/home/brewerm/venvs/t05-build/bin/python}"
if [ ! -x "$PY" ] && [ -x "$ROOT/venv-t05/bin/python" ]; then
  PY="$ROOT/venv-t05/bin/python"
fi
if [ ! -x "$PY" ]; then
  PY="$(command -v python3)"
fi

if [ "$SKIP_BUILD" != "1" ]; then
  sh "$TSA_DIR/scripts/build-native.sh"
fi

BIN="$TSA_DIR/.native/fold8-vk-chat"
LIB="$TSA_DIR/.native/libtensorfold_vulkan.so"
if [ ! -x "$BIN" ] || [ ! -f "$LIB" ]; then
  echo "ERROR: Missing $BIN or $LIB; run scripts/build-native.sh first." >&2
  exit 1
fi

"$ADB" wait-for-device
"$ADB" shell "mkdir -p '$PHONE_DIR/pipe_cache'"
"$ADB" push "$BIN" "$PHONE_DIR/fold8-vk-chat" >/dev/null
"$ADB" push "$LIB" "$PHONE_DIR/libtensorfold_vulkan.so" >/dev/null
"$ADB" shell "chmod 755 '$PHONE_DIR/fold8-vk-chat'"

MODEL_DIR="${MODEL_DIR:-}"
if [ -z "$MODEL_DIR" ]; then
  for cand in \
    /data/local/tmp/qwen4-35b-a3b \
    /sdcard/tritspeed/qwen4-35b-a3b \
    /sdcard/Download/qwen4-35b-a3b \
    /data/local/tmp/model; do
    if "$ADB" shell "[ -f '$cand/config.json' ]" 2>/dev/null; then
      MODEL_DIR="$cand"
      break
    fi
  done
fi
if [ -z "$MODEL_DIR" ]; then
  echo "ERROR: Set MODEL_DIR to the model directory on the phone (containing config.json)." >&2
  exit 1
fi

SINKGUARD_PACK="${SINKGUARD_PACK:-}"
TWINPLANE_PACK="${TWINPLANE_PACK:-}"
if [ -z "$TWINPLANE_PACK" ] && "$ADB" shell "[ -f '$MODEL_DIR/experts_ts.bin' ]" 2>/dev/null; then
  TWINPLANE_PACK="$MODEL_DIR/experts_ts.bin"
fi

# Mirror EngineSetup.java (ROUTER_OVERRIDE_FILE = "router_override.safetensors", TF_VK_ROUTER_OVERRIDE):
# auto-detect router_override.safetensors next to SINKGUARD_PACK or in MODEL_DIR if not explicitly set.
if [ -n "$SINKGUARD_PACK" ] && [ -z "$SINKGUARD_ROUTER_OVERRIDE" ]; then
  sg_dir="$(dirname -- "$SINKGUARD_PACK")"
  for rcand in "$sg_dir/router_override.safetensors" "$MODEL_DIR/router_override.safetensors"; do
    if "$ADB" shell "[ -f '$rcand' ]" 2>/dev/null; then
      SINKGUARD_ROUTER_OVERRIDE="$rcand"
      break
    fi
  done
fi

# Always run sinkguard FIRST, then twinplane.
MODELS_LIST=""
if [ -n "$SINKGUARD_PACK" ]; then MODELS_LIST="$MODELS_LIST sinkguard"; fi
if [ -n "$TWINPLANE_PACK" ]; then MODELS_LIST="$MODELS_LIST twinplane"; fi
if [ -z "$MODELS_LIST" ]; then
  echo "ERROR: Set SINKGUARD_PACK and/or TWINPLANE_PACK to experts_ts.bin paths on the phone." >&2
  exit 1
fi

PROMPT_JSON='[{"role":"user","content":"Explain in four concise sentences how deep-ocean hydrothermal vents support ecosystems without sunlight."}]'

battery_temp_c() {
  local raw
  raw="$("$ADB" shell "dumpsys battery 2>/dev/null | awk '/^[[:space:]]*temperature:[[:space:]]*-?[0-9]+/{print \$2; exit}'" 2>/dev/null | tr -d '\r' || true)"
  if [ -z "$raw" ]; then
    raw="$("$ADB" shell "cat /sys/class/power_supply/battery/temp 2>/dev/null" 2>/dev/null | tr -d '\r' || true)"
  fi
  awk -v t="${raw:-}" 'BEGIN {
    if (t == "" || t !~ /^-?[0-9]+$/) { print "na"; exit }
    v = t + 0
    c = (v > 2000 || v < -2000) ? (v / 1000.0) : (v / 10.0)
    if (c < -20.0 || c > 120.0) { print "na"; exit }
    printf "%.1f", c
  }'
}

check_mem_available() {
  local kb mb
  kb="$("$ADB" shell "awk '/^MemAvailable:/{print \$2; exit}' /proc/meminfo" 2>/dev/null | tr -d '\r' || true)"
  mb=$(( ${kb:-0} / 1024 ))
  if [ "$mb" -lt "$MIN_FREE_MB" ]; then
    echo "ERROR: Phone MemAvailable=${mb} MiB < ${MIN_FREE_MB} MiB guard; aborting to avoid OOM." >&2
    exit 1
  fi
}

parse_log() {
  local log_file="$1"
  "$PY" -I -B - "$log_file" <<'PYEOF'
import hashlib, re, sys
txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()

# Split per-turn sections emitted by fold8-vk-chat ("=== TURN N ===").
parts = re.split(r"===\s*TURN\s+(\d+)\s*===", txt)
turns = []
if len(parts) >= 3:
    for i in range(1, len(parts), 2):
        turns.append((parts[i], parts[i + 1]))
else:
    turns.append(("1", txt))

def grab(block, pat, default="na"):
    m = re.search(pat, block)
    return m.group(1) if m else default

for turn_id, block in turns:
    ids_m = re.search(r"VK_CHAT_IDS\s+\{\s*([^}]*)\}", block)
    top1_sha = hashlib.sha256(ids_m.group(1).encode("utf-8")).hexdigest()[:16] if ids_m else "na"
    print("|".join([
        turn_id,
        grab(block, r"VK_HOST_GAP[^\n]*\bms_per_tok=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bgpu_busy_per_tok=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bgpu_idle_per_tok=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bpost_step_per_tok=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bpost_sha_per_tok=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bpost_dec_per_tok=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bpost_cb_per_tok=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bflash_read_per_tok=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bsubmits_per_tok=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bsubmits=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\baux_submits=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\baux2_submits=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bwait_ms=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bgpu_busy_ms=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bgpu_idle_step_ms=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bgpu_wait_oh_ms=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bone_submit=([0-9]+/[0-9]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bos_rec_avg=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bos_exec_avg=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bos_splits=([0-9]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bos_chunks=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bos_fb=([^\s]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\baux_gpu_ms=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\baux2_gpu_ms=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bmain_gpu_ms=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bmtp_ms=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bpost_sha_ms=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bchain_exec=([0-9]+/[0-9]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bwave_splits=([0-9]+)"),
        grab(block, r"VK_CHAT_DONE[^\n]*\(([0-9.]+) tok/s\)"),
        grab(block, r"VK_CHAT_DONE[^\n]*\bgenerated=(\d+)"),
        grab(block, r"VK_CHAT_DONE[^\n]*\bmisses=(\d+)"),
        grab(block, r"VK_CHAT_DONE[^\n]*\blogits_sha=([0-9a-f]+)"),
        top1_sha,
    ]))
PYEOF
}

declare -A BASE_LOGITS_SHA
declare -A BASE_TOP1_SHA
MISMATCHES=0
FIRST_RUN=1

run_arm() {
  local model="$1" arm="$2" rep="$3"
  local pack_path="" heretic_env="" router_env="" arm_env="" is_non_exact=0 n_turns=1
  case "$model" in
    sinkguard)
      pack_path="$SINKGUARD_PACK"
      n_turns="$SINKGUARD_TURNS"
      if [ -n "$SINKGUARD_ROUTER_OVERRIDE" ]; then
        router_env="TF_VK_ROUTER_OVERRIDE='$SINKGUARD_ROUTER_OVERRIDE'"
      fi
      ;;
    twinplane)
      pack_path="$TWINPLANE_PACK"
      if [ -n "$TWINPLANE_ROUTER_OVERRIDE" ]; then
        router_env="TF_VK_ROUTER_OVERRIDE='$TWINPLANE_ROUTER_OVERRIDE'"
      fi
      if [ -n "$TWINPLANE_HERETIC" ]; then
        # Mirror EngineSetup.java: enforce experts-only so phone dense weights are never edited twice.
        heretic_env="TF_VK_HERETIC_EDIT='$TWINPLANE_HERETIC' TF_VK_HERETIC_EXPERTS_ONLY=1"
      fi
      ;;
  esac

  case "$arm" in
    off_base)
      arm_env="TF_VK_HOST_GAP_ALL=0 TF_VK_ONE_SUBMIT=0 TF_VK_LORA_CHAIN=0 TF_VK_READ_OVERLAP=0 TF_VK_HERETIC_HIT_OVERLAP=0 TF_VK_SHARED_OVERLAP=0 TF_VK_WAVE_OVERLAP=0 TF_VK_FAST_DECODE=0 TF_VK_CACHED_LOGITS=0 TF_VK_HERETIC_FOLDED_MOE_COL=0"
      ;;
    on_one_submit)
      arm_env="TF_VK_HOST_GAP_ALL=1 TF_VK_ONE_SUBMIT=1 TF_VK_LORA_CHAIN=1 TF_VK_READ_OVERLAP=0 TF_VK_FAST_DECODE=1 TF_VK_CACHED_LOGITS=1 TF_VK_HERETIC_FOLDED_MOE_COL=0"
      ;;
    on_split_submit)
      arm_env="TF_VK_HOST_GAP_ALL=1 TF_VK_ONE_SUBMIT='$SPLIT_MODE' TF_VK_LORA_CHAIN=1 TF_VK_READ_OVERLAP=0 TF_VK_FAST_DECODE=1 TF_VK_CACHED_LOGITS=1 TF_VK_HERETIC_FOLDED_MOE_COL=0"
      ;;
    on_split_submit_extra)
      arm_env="TF_VK_HOST_GAP_ALL=1 TF_VK_ONE_SUBMIT='$EXTRA_SPLIT_MODE' TF_VK_LORA_CHAIN=1 TF_VK_READ_OVERLAP=0 TF_VK_FAST_DECODE=1 TF_VK_CACHED_LOGITS=1 TF_VK_HERETIC_FOLDED_MOE_COL=0"
      ;;
    on_read_overlap)
      arm_env="TF_VK_HOST_GAP_ALL=0 TF_VK_ONE_SUBMIT=0 TF_VK_LORA_CHAIN=0 TF_VK_READ_OVERLAP=1 TF_VK_FAST_DECODE=1 TF_VK_CACHED_LOGITS=1 TF_VK_HERETIC_FOLDED_MOE_COL=0"
      ;;
    on_one_submit_overlap)
      arm_env="TF_VK_HOST_GAP_ALL=1 TF_VK_ONE_SUBMIT=1 TF_VK_LORA_CHAIN=1 TF_VK_READ_OVERLAP=1 TF_VK_FAST_DECODE=1 TF_VK_CACHED_LOGITS=1 TF_VK_HERETIC_FOLDED_MOE_COL=0"
      ;;
    on_split_submit_overlap)
      arm_env="TF_VK_HOST_GAP_ALL=1 TF_VK_ONE_SUBMIT='$SPLIT_MODE' TF_VK_LORA_CHAIN=1 TF_VK_READ_OVERLAP=1 TF_VK_FAST_DECODE=1 TF_VK_CACHED_LOGITS=1 TF_VK_HERETIC_FOLDED_MOE_COL=0"
      ;;
    on_split_submit_overlap_extra)
      arm_env="TF_VK_HOST_GAP_ALL=1 TF_VK_ONE_SUBMIT='$EXTRA_SPLIT_MODE' TF_VK_LORA_CHAIN=1 TF_VK_READ_OVERLAP=1 TF_VK_FAST_DECODE=1 TF_VK_CACHED_LOGITS=1 TF_VK_HERETIC_FOLDED_MOE_COL=0"
      ;;
    on_heretic_folded_nonexact)
      pack_path="$TWINPLANE_FOLDED_PACK"
      arm_env="TF_VK_HOST_GAP_ALL=1 TF_VK_ONE_SUBMIT=1 TF_VK_LORA_CHAIN=1 TF_VK_READ_OVERLAP=1 TF_VK_FAST_DECODE=1 TF_VK_CACHED_LOGITS=1 TF_VK_HERETIC_FOLDED_MOE_COL=1"
      is_non_exact=1
      ;;
    diag_kprof_base)
      arm_env="TF_VK_KERNEL_PROF=1 TF_VK_HOST_GAP_ALL=0 TF_VK_ONE_SUBMIT=0 TF_VK_READ_OVERLAP=0 TF_VK_FAST_DECODE=0 TF_VK_CACHED_LOGITS=0 TF_VK_HERETIC_FOLDED_MOE_COL=0"
      ;;
    *) echo "ERROR: unknown arm '$arm'" >&2; exit 2 ;;
  esac

  if [ "$FIRST_RUN" = "0" ] && [ "$COOLDOWN_S" -gt 0 ]; then
    sleep "$COOLDOWN_S"
  fi
  FIRST_RUN=0
  check_mem_available

  local log_file="$OUT_DIR/${model}_${arm}_r${rep}.log"
  local env_str="LD_LIBRARY_PATH='$PHONE_DIR' TF_VK_PIPELINE_CACHE_DIR='$PHONE_DIR/pipe_cache'"
  env_str="$env_str TF_VK_HEAT_FILE='$PHONE_DIR/heat_${model}_${arm}_r${rep}.bin'"
  env_str="$env_str TF_VK_HOST_TIMING=1 TF_VK_GPU_TIMING=1 TF_VK_LOGITS_SHA=1 TF_VK_PRINT_IDS=1"
  env_str="$env_str TF_VK_PREFILL_CHUNK=512 TF_VK_PREFILL_MOE_MB=1 TF_VK_PREFILL_MB=1"
  env_str="$env_str TF_VK_GDN_CHUNK=16 TF_VK_PF_AUTO='$PF_AUTO'"
  env_str="$env_str TF_VK_REASONING_EFFORT='$REASONING' TF_VK_CHAT_MAX_TOKENS='$MAX_TOKENS' TF_VK_MAX_CTX=2048"
  env_str="$env_str TF_VK_TS_PACK='$pack_path' $router_env $heretic_env $arm_env"
  if [ -n "$LORA_PATH" ]; then env_str="$env_str TF_VK_LORA='$LORA_PATH'"; fi
  if [ -n "$CACHE_MB" ]; then env_str="$env_str TF_VK_CACHE_MB='$CACHE_MB'"; fi

  # On sinkguard (n_turns=2), pass the same prompt twice in one process:
  #   Turn 1 = cold cache (directly comparable to single-turn cold runs)
  #   Turn 2 = warm 100%-resident cache after eng.reset() (0 misses, identical LOGITS_SHA!)
  local prompt_args="'$PROMPT_JSON'"
  if [ "$n_turns" -ge 2 ]; then
    prompt_args="'$PROMPT_JSON' '$PROMPT_JSON'"
  fi

  local temp0 temp1 run_rc=0
  temp0="$(battery_temp_c)"
  "$ADB" shell "$env_str '$PHONE_DIR/fold8-vk-chat' '$MODEL_DIR' $prompt_args" >"$log_file" 2>&1 || run_rc=$?
  temp1="$(battery_temp_c)"

  local parsed_lines
  parsed_lines="$(parse_log "$log_file")"
  while IFS='|' read -r turn_id ms_tok gbusy_tok gidle_tok post_tok psha_tok pdec_tok pcb_tok flash_tok sub_tok sub_step aux_step aux2_step wait_step gbusy_step gidle_step gwoh_step one_sub os_rec os_exec os_splits os_chunks os_fb aux_gpu aux2_gpu main_gpu mtp_step sha_step chain_ex wsplits dec_tps gen_n misses lsha tsha; do
    [ -z "$turn_id" ] && continue
    local bkey="${model}_t${turn_id}"
    local status="BASE"
    if [ "$run_rc" -ne 0 ] || [ "$lsha" = "na" ]; then
      status="RUN_FAIL(rc=$run_rc)"
      MISMATCHES=$((MISMATCHES + 1))
    elif [ "$is_non_exact" = "1" ]; then
      status="NON_EXACT_FOLD"
    elif [ "$arm" = "off_base" ]; then
      if [ -z "${BASE_LOGITS_SHA[$bkey]:-}" ]; then
        BASE_LOGITS_SHA["$bkey"]="$lsha"
        BASE_TOP1_SHA["$bkey"]="$tsha"
        status="BASE"
      elif [ "$lsha" = "${BASE_LOGITS_SHA[$bkey]}" ] && [ "$tsha" = "${BASE_TOP1_SHA[$bkey]}" ]; then
        status="OK"
      else
        status="BASE_DRIFT"
        MISMATCHES=$((MISMATCHES + 1))
      fi
    else
      if [ "$lsha" = "${BASE_LOGITS_SHA[$bkey]:-}" ] && [ "$tsha" = "${BASE_TOP1_SHA[$bkey]:-}" ]; then
        status="OK"
      else
        status="MISMATCH"
        MISMATCHES=$((MISMATCHES + 1))
      fi
    fi

    echo "AB_SUMMARY model=$model turn=$turn_id arm=$arm rep=$rep submits_per_tok=$sub_tok main_gpu=$main_gpu wait_ms=$wait_step ms_per_tok=$ms_tok LOGITS_SHA=$lsha top1_sha=$tsha bit_exact=$status submits_step=$sub_step aux=$aux_step aux2=$aux2_step aux_gpu=$aux_gpu aux2_gpu=$aux2_gpu gbusy_step=$gbusy_step gidle_step=$gidle_step gwoh_step=$gwoh_step mtp_ms=$mtp_step post_sha_ms=$sha_step gpu_busy_tok=$gbusy_tok gpu_idle_tok=$gidle_tok post_step_tok=$post_tok(sha=$psha_tok,dec=$pdec_tok,cb=$pcb_tok) flash_read_tok=$flash_tok one_submit=$one_sub os_splits=$os_splits os_chunks=$os_chunks os_rec=$os_rec os_exec=$os_exec os_fb=$os_fb chain_exec=$chain_ex wave_splits=$wsplits decode_tps=$dec_tps generated=$gen_n misses=$misses temp_c=${temp0}->${temp1}"
  done <<<"$parsed_lines"
}

echo "# PR 75 round-3 A/B (base / one_submit R2 / split_submit R3; MODEL_DIR=$MODEL_DIR MODELS='$MODELS_LIST' SPLIT_MODE=$SPLIT_MODE COOLDOWN_S=$COOLDOWN_S ROUTER_OVERRIDE=${SINKGUARD_ROUTER_OVERRIDE:-none} PF_AUTO=$PF_AUTO SG_TURNS=$SINKGUARD_TURNS LORA=${LORA_PATH:-none} OUT_DIR=$OUT_DIR)"
for model in $MODELS_LIST; do
  if [ "$model" = "sinkguard" ]; then
    # Sinkguard first: interleaved base / R2 one-submit / R3 split-submit x 2 reps (cold Turn 1 + warm Turn 2)
    for rep in 1 2; do
      run_arm sinkguard off_base "$rep"
      run_arm sinkguard on_one_submit "$rep"
      run_arm sinkguard on_split_submit "$rep"
      if [ -n "$EXTRA_SPLIT_MODE" ]; then
        run_arm sinkguard on_split_submit_extra "$rep"
      fi
    done
  else
    # Twinplane: interleaved base / R2 one-submit+overlap / R3 split-submit+overlap x 2 reps
    for rep in 1 2; do
      run_arm twinplane off_base "$rep"
      if [ "$INCLUDE_READ_OVERLAP" = "1" ]; then
        run_arm twinplane on_read_overlap "$rep"
      fi
      run_arm twinplane on_one_submit_overlap "$rep"
      run_arm twinplane on_split_submit_overlap "$rep"
      if [ -n "$EXTRA_SPLIT_MODE" ]; then
        run_arm twinplane on_split_submit_overlap_extra "$rep"
      fi
    done
    # Optional non-byte-identical Heretic folded arm on twinplane (explicitly labelled, outside byte-exact gate)
    if [ -n "$TWINPLANE_FOLDED_PACK" ]; then
      run_arm twinplane on_heretic_folded_nonexact 1
    fi
  fi
  if [ "$RUN_KPROF" = "1" ]; then
    run_arm "$model" diag_kprof_base 1
  fi
done

echo "# Logs saved in $OUT_DIR (mismatches=$MISMATCHES)"
if [ "$MISMATCHES" -gt 0 ]; then
  echo "ERROR: $MISMATCHES byte-exact arm(s) failed LOGITS_SHA / top1_sha check!" >&2
  exit 1
fi
