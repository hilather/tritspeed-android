#!/usr/bin/env bash
# Job B (PR 75 salvage): Phone A/B benchmark & bit-exactness gate for:
#   1) Sinkguard first (mirroring EngineSetup.java: TF_VK_ROUTER_OVERRIDE, TF_VK_GDN_CHUNK=16,
#      TF_VK_PF_AUTO=1), measuring BOTH cold Turn 1 and warm 100%-resident Turn 2 in one process.
#   2) 40-layer one-submit decode chaining (TF_VK_ONE_SUBMIT=1) + per-reason fallback counters (os_fb).
#   3) GPU timestamp split (TF_VK_GPU_TIMING=1): gpu_busy, gpu_idle (between submits), aux/aux2/main GPU ms.
#   4) Post-step breakdown & exact removal (TF_VK_FAST_DECODE=1, TF_VK_CACHED_LOGITS=1).
#   5) Twinplane exact read/compute overlap (TF_VK_READ_OVERLAP=1), coordinated with neon/expert-prefetch.
#
# Prints per token on EVERY turn of EVERY run:
#   gpu_busy_per_tok, gpu_idle_per_tok (between submits), post_step_per_tok (+ sha/dec/cb breakdown),
#   flash_read_per_tok, submits_per_tok, ms_per_tok, one_submit (+ os_rec/os_exec/os_fb),
#   aux_gpu/aux2_gpu/main_gpu, LOGITS_SHA, and top1_sha.
#
# Byte-exact arms MUST match logits_sha & top1_sha identically (script exits non-zero on mismatch).
# Optional folded-Heretic arm (if TWINPLANE_FOLDED_PACK is provided) is explicitly labelled
# NON_EXACT_FOLD and kept separate from the byte-exact gate.
#
# Runtime budget: ~8-14 min (< 25 min) on Galaxy S26.
#
# Usage:
#   MODEL_DIR=/sdcard/tritspeed/qwen4-35b-a3b \
#     SINKGUARD_PACK=/sdcard/tritspeed/sinkguard/experts_ts.bin \
#     ROUTER_OVERRIDE=/sdcard/tritspeed/sinkguard/router_override.safetensors \
#     TWINPLANE_PACK=/sdcard/tritspeed/twinplane/experts_ts.bin \
#     [TWINPLANE_HERETIC=/sdcard/tritspeed/twinplane/heretic_experts.tshe] \
#     [TWINPLANE_FOLDED_PACK=/sdcard/tritspeed/twinplane/experts_ts_folded.bin] \
#     [LORA_PATH=/sdcard/tritspeed/adapter.safetensors] \
#     [SINKGUARD_TURNS=2] [PF_AUTO=1] [RUN_KPROF=0] [COOLDOWN_S=20] [SKIP_BUILD=0] \
#     bash scripts/phone-one-submit-ab.sh
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
TSA_DIR="$ROOT"
if [ ! -f "$TSA_DIR/scripts/build-native.sh" ] && [ -f "$ROOT/tsa/scripts/build-native.sh" ]; then
  TSA_DIR="$ROOT/tsa"
fi
ADB="${ADB:-adb}"
PHONE_DIR="${PHONE_DIR:-/data/local/tmp/tritspeed-one-submit}"
COOLDOWN_S="${COOLDOWN_S:-20}"
SKIP_BUILD="${SKIP_BUILD:-0}"
RUN_KPROF="${RUN_KPROF:-0}"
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
        grab(block, r"VK_HOST_GAP[^\n]*\bos_fb=([^\s]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\baux_gpu_ms=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\baux2_gpu_ms=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bmain_gpu_ms=([0-9.]+)"),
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
    on_read_overlap)
      arm_env="TF_VK_HOST_GAP_ALL=0 TF_VK_ONE_SUBMIT=0 TF_VK_LORA_CHAIN=0 TF_VK_READ_OVERLAP=1 TF_VK_FAST_DECODE=1 TF_VK_CACHED_LOGITS=1 TF_VK_HERETIC_FOLDED_MOE_COL=0"
      ;;
    on_one_submit_overlap)
      arm_env="TF_VK_HOST_GAP_ALL=1 TF_VK_ONE_SUBMIT=1 TF_VK_LORA_CHAIN=1 TF_VK_READ_OVERLAP=1 TF_VK_FAST_DECODE=1 TF_VK_CACHED_LOGITS=1 TF_VK_HERETIC_FOLDED_MOE_COL=0"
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
  while IFS='|' read -r turn_id ms_tok gbusy_tok gidle_tok post_tok psha_tok pdec_tok pcb_tok flash_tok sub_tok sub_step aux_step aux2_step wait_step gbusy_step gidle_step gwoh_step one_sub os_rec os_exec os_fb aux_gpu aux2_gpu main_gpu chain_ex wsplits dec_tps gen_n misses lsha tsha; do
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

    echo "AB_SUMMARY model=$model turn=$turn_id arm=$arm rep=$rep ms_per_tok=$ms_tok gpu_busy_tok=$gbusy_tok gpu_idle_tok=$gidle_tok post_step_tok=$post_tok(sha=$psha_tok,dec=$pdec_tok,cb=$pcb_tok) flash_read_tok=$flash_tok submits_per_tok=$sub_tok submits_step=$sub_step aux=$aux_step aux2=$aux2_step wait_step=$wait_step gbusy_step=$gbusy_step gidle_step=$gidle_step gwoh_step=$gwoh_step aux_gpu=$aux_gpu aux2_gpu=$aux2_gpu main_gpu=$main_gpu one_submit=$one_sub os_rec=$os_rec os_exec=$os_exec os_fb=$os_fb chain_exec=$chain_ex wave_splits=$wsplits decode_tps=$dec_tps generated=$gen_n misses=$misses logits_sha=$lsha top1_sha=$tsha bit_exact=$status temp_c=${temp0}->${temp1}"
  done <<<"$parsed_lines"
}

echo "# PR 75 salvage A/B (sinkguard first; MODEL_DIR=$MODEL_DIR MODELS='$MODELS_LIST' ROUTER_OVERRIDE=${SINKGUARD_ROUTER_OVERRIDE:-none} PF_AUTO=$PF_AUTO SG_TURNS=$SINKGUARD_TURNS LORA=${LORA_PATH:-none} OUT_DIR=$OUT_DIR)"
for model in $MODELS_LIST; do
  if [ "$model" = "sinkguard" ]; then
    # Sinkguard first: interleaved OFF / ON / OFF / ON (byte-exact gate, cold Turn 1 + warm Turn 2)
    run_arm sinkguard off_base 1
    run_arm sinkguard on_one_submit 1
    run_arm sinkguard off_base 2
    run_arm sinkguard on_one_submit 2
  else
    # Twinplane: interleaved OFF / overlap / overlap+one-submit (2 reps, byte-exact gate)
    run_arm twinplane off_base 1
    run_arm twinplane on_read_overlap 1
    run_arm twinplane on_one_submit_overlap 1
    run_arm twinplane off_base 2
    run_arm twinplane on_read_overlap 2
    run_arm twinplane on_one_submit_overlap 2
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
