#!/usr/bin/env bash
# Round 5 (PR 75): Focused Twinplane Turn 2 A/B & bit-exactness gate (default MODE=focused),
# plus full Round 4 Sinkguard+Twinplane suite via MODE=full.
#
# Default focused rerun (MODE=focused):
#   - Twinplane, 2 turns (Turn 1 warms cache, Turn 2 is the exact warm Twinplane Turn 2 target).
#   - Interleaved cooled reps (REPS=6, >=6) of:
#       1) off_base                  (TF_VK_ONE_SUBMIT=0)
#       2) on_one_submit_overlap     (TF_VK_ONE_SUBMIT=1 TF_VK_READ_OVERLAP=1)
#       3) on_one_submit_forced_slow (TF_VK_ONE_SUBMIT=1 TF_VK_READ_OVERLAP=1 TF_VK_FORCE_OS_SLOW=10)
#          for FORCED_SLOW_REPS=2 (configurable) to exercise GpuSlowdownGuard mid-turn escalation
#          (splits=1->4 pipelined + deferred TS harvest) on purpose!
#   - Merges stderr into stdout INSIDE adb shell (`2>&1` on device) so adbd shell_v2 never
#     interleaves stdout/stderr across separate USB streams.
#   - Verifies engine-computed `top1_sha`, normalized `VK_CHAT_IDS` parity, `TOP1_SRC`
#     (CPU BF16 argmax of the hashed `b_logits` vs GPU `b_am_out` on every step), `LOGITS_SHA`,
#     and forced `os_slow >= 1` trigger; prints per-arm hashes and a final `GATE: PASS|FAIL` line.
#
# Usage (focused rerun, default):
#   MODEL_DIR=/sdcard/Android/data/io.hilather.tritspeed/files/Qwen4-35B-A3B-Heretic-NVFP4 \
#     TWINPLANE_PACK=/sdcard/Android/data/io.hilather.tritspeed/files/Qwen4-35B-A3B-Heretic-NVFP4/experts_ts.bin \
#     TWINPLANE_HERETIC=/sdcard/Android/data/io.hilather.tritspeed/files/Qwen4-35B-A3B-Heretic-NVFP4/heretic_experts.tshe \
#     LORA_PATH=/sdcard/Android/data/io.hilather.tritspeed/files/Qwen4-35B-A3B-Heretic-NVFP4/adapter.safetensors \
#     REPS=6 FORCED_SLOW_REPS=2 FORCE_OS_SLOW_STEP=10 COOLDOWN_S=20 \
#     bash scripts/phone-one-submit-ab.sh
#
# Usage (full Sinkguard + Twinplane suite):
#   MODE=full SINKGUARD_PACK=... TWINPLANE_PACK=... bash scripts/phone-one-submit-ab.sh
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
TSA_DIR="$ROOT"
if [ ! -f "$TSA_DIR/scripts/build-native.sh" ] && [ -f "$ROOT/tsa/scripts/build-native.sh" ]; then
  TSA_DIR="$ROOT/tsa"
fi
ADB="${ADB:-adb}"
PHONE_DIR="${PHONE_DIR:-/data/local/tmp/tritspeed-one-submit}"
MODE="${MODE:-focused}"
REPS="${REPS:-6}"
FORCED_SLOW_REPS="${FORCED_SLOW_REPS:-2}"
FORCE_OS_SLOW_STEP="${FORCE_OS_SLOW_STEP:-10}"
INCLUDE_DEFAULT="${INCLUDE_DEFAULT:-0}"
COOLDOWN_S="${COOLDOWN_S:-20}"
SKIP_BUILD="${SKIP_BUILD:-0}"
RUN_KPROF="${RUN_KPROF:-0}"
SPLIT_MODE="${SPLIT_MODE:-}"
EXTRA_SPLIT_MODE="${EXTRA_SPLIT_MODE:-}"
INCLUDE_READ_OVERLAP="${INCLUDE_READ_OVERLAP:-0}"
THINK_HIGH_CHECK="${THINK_HIGH_CHECK:-1}"
CACHE_MB="${CACHE_MB:-}"
MIN_FREE_MB="${MIN_FREE_MB:-1024}"
MAX_TOKENS="${MAX_TOKENS:-128}"
MAX_TOKENS_THINK="${MAX_TOKENS_THINK:-128}"
REASONING="${REASONING:-off}"
PF_AUTO="${PF_AUTO:-1}"
SINKGUARD_TURNS="${SINKGUARD_TURNS:-2}"
TWINPLANE_TURNS="${TWINPLANE_TURNS:-2}"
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

MODELS_LIST=""
if [ "$MODE" = "focused" ]; then
  if [ -z "$TWINPLANE_PACK" ]; then
    echo "ERROR: MODE=focused requires TWINPLANE_PACK (or \$MODEL_DIR/experts_ts.bin on phone)." >&2
    exit 1
  fi
  MODELS_LIST="twinplane"
else
  # Always run sinkguard FIRST, then twinplane.
  if [ -n "$SINKGUARD_PACK" ]; then MODELS_LIST="$MODELS_LIST sinkguard"; fi
  if [ -n "$TWINPLANE_PACK" ]; then MODELS_LIST="$MODELS_LIST twinplane"; fi
  if [ -z "$MODELS_LIST" ]; then
    echo "ERROR: Set SINKGUARD_PACK and/or TWINPLANE_PACK to experts_ts.bin paths on the phone." >&2
    exit 1
  fi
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
    if ids_m:
        # Canonicalize token IDs (decimal integers separated by ',') so whitespace or
        # legacy stdout/stderr newlines inside VK_CHAT_IDS can never perturb the hash.
        ids_norm = ",".join(re.findall(r"\d+", ids_m.group(1)))
        ids_sha = hashlib.sha256(ids_norm.encode("utf-8")).hexdigest()[:16]
    else:
        ids_sha = "na"
    done_tsha = grab(block, r"VK_CHAT_DONE[^\n]*\btop1_sha=([0-9a-f]+)")
    top1_src = grab(block, r"VK_CHAT_DONE[^\n]*\btop1_src=([^\s]+)")
    if done_tsha != "na":
        top1_sha = done_tsha
        ids_match = "1" if (ids_sha == "na" or ids_sha == done_tsha) else "0"
    else:
        top1_sha = ids_sha
        ids_match = "1"
    slow_logs = str(len(re.findall(r"VK_GPU_SLOWDOWN\b", block)))
    print("|".join([
        turn_id,
        grab(block, r"VK_HOST_GAP[^\n]*\bsteps=(\d+)"),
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
        grab(block, r"VK_HOST_GAP[^\n]*\bos_elig=([0-9]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bos_eng=([0-9]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bos_full=([0-9]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bos_probes=([0-9]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bos_slow=([0-9]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bos_rec_avg=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bos_exec_avg=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bos_splits=([0-9]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bos_chunks=([0-9.]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bos_fb=([^\s]+)"),
        grab(block, r"VK_HOST_GAP[^\n]*\bdiag=([^\s]+)"),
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
        slow_logs,
        top1_src,
        ids_match,
    ]))
PYEOF
}

declare -A BASE_LOGITS_SHA
declare -A BASE_TOP1_SHA
MISMATCHES=0
TOTAL_ARMS=0
FORCED_SLOW_VERIFIED=0
FIRST_RUN=1

run_arm() {
  local model="$1" arm="$2" rep="$3" reasoning_ovr="${4:-$REASONING}" turns_ovr="${5:-}" max_tok_ovr="${6:-$MAX_TOKENS}"
  local pack_path="" heretic_env="" router_env="" arm_env="" is_non_exact=0 expect_slow=0 n_turns=1
  case "$model" in
    sinkguard)
      pack_path="$SINKGUARD_PACK"
      n_turns="${turns_ovr:-$SINKGUARD_TURNS}"
      if [ -n "$SINKGUARD_ROUTER_OVERRIDE" ]; then
        router_env="TF_VK_ROUTER_OVERRIDE='$SINKGUARD_ROUTER_OVERRIDE'"
      fi
      ;;
    twinplane)
      pack_path="$TWINPLANE_PACK"
      n_turns="${turns_ovr:-$TWINPLANE_TURNS}"
      if [ -n "$TWINPLANE_ROUTER_OVERRIDE" ]; then
        router_env="TF_VK_ROUTER_OVERRIDE='$TWINPLANE_ROUTER_OVERRIDE'"
      fi
      if [ -n "$TWINPLANE_HERETIC" ]; then
        # Mirror EngineSetup.java: enforce experts-only so phone dense weights are never edited twice.
        heretic_env="TF_VK_HERETIC_EDIT='$TWINPLANE_HERETIC' TF_VK_HERETIC_EXPERTS_ONLY=1"
      fi
      ;;
  esac

  local split_override_env=""
  if [ -n "$SPLIT_MODE" ]; then
    split_override_env="TF_VK_ONE_SUBMIT='$SPLIT_MODE'"
  fi

  case "$arm" in
    off_base)
      arm_env="TF_VK_HOST_GAP_ALL=0 TF_VK_ONE_SUBMIT=0 TF_VK_LORA_CHAIN=0 TF_VK_READ_OVERLAP=0 TF_VK_HERETIC_HIT_OVERLAP=0 TF_VK_SHARED_OVERLAP=0 TF_VK_WAVE_OVERLAP=0 TF_VK_FAST_DECODE=0 TF_VK_CACHED_LOGITS=0 TF_VK_HERETIC_FOLDED_MOE_COL=0"
      ;;
    on_default)
      # Leaves TF_VK_ONE_SUBMIT unset (unless SPLIT_MODE is explicitly set) to verify default-ON split4!
      arm_env="TF_VK_HOST_GAP_ALL=1 $split_override_env TF_VK_READ_OVERLAP=0 TF_VK_FAST_DECODE=1 TF_VK_CACHED_LOGITS=1 TF_VK_HERETIC_FOLDED_MOE_COL=0"
      ;;
    on_one_submit)
      arm_env="TF_VK_HOST_GAP_ALL=1 TF_VK_ONE_SUBMIT=1 TF_VK_LORA_CHAIN=1 TF_VK_READ_OVERLAP=0 TF_VK_FAST_DECODE=1 TF_VK_CACHED_LOGITS=1 TF_VK_HERETIC_FOLDED_MOE_COL=0"
      ;;
    on_split_submit_extra)
      arm_env="TF_VK_HOST_GAP_ALL=1 TF_VK_ONE_SUBMIT='$EXTRA_SPLIT_MODE' TF_VK_LORA_CHAIN=1 TF_VK_READ_OVERLAP=0 TF_VK_FAST_DECODE=1 TF_VK_CACHED_LOGITS=1 TF_VK_HERETIC_FOLDED_MOE_COL=0"
      ;;
    on_read_overlap)
      arm_env="TF_VK_HOST_GAP_ALL=0 TF_VK_ONE_SUBMIT=0 TF_VK_LORA_CHAIN=0 TF_VK_READ_OVERLAP=1 TF_VK_FAST_DECODE=1 TF_VK_CACHED_LOGITS=1 TF_VK_HERETIC_FOLDED_MOE_COL=0"
      ;;
    on_default_overlap)
      # Leaves TF_VK_ONE_SUBMIT unset (unless SPLIT_MODE is explicitly set) to verify default-ON split4 + overlap!
      arm_env="TF_VK_HOST_GAP_ALL=1 $split_override_env TF_VK_READ_OVERLAP=1 TF_VK_FAST_DECODE=1 TF_VK_CACHED_LOGITS=1 TF_VK_HERETIC_FOLDED_MOE_COL=0"
      ;;
    on_one_submit_overlap)
      arm_env="TF_VK_HOST_GAP_ALL=1 TF_VK_ONE_SUBMIT=1 TF_VK_LORA_CHAIN=1 TF_VK_READ_OVERLAP=1 TF_VK_FAST_DECODE=1 TF_VK_CACHED_LOGITS=1 TF_VK_HERETIC_FOLDED_MOE_COL=0"
      ;;
    on_one_submit_forced_slow)
      arm_env="TF_VK_HOST_GAP_ALL=1 TF_VK_ONE_SUBMIT=1 TF_VK_FORCE_OS_SLOW='$FORCE_OS_SLOW_STEP' TF_VK_LORA_CHAIN=1 TF_VK_READ_OVERLAP=1 TF_VK_FAST_DECODE=1 TF_VK_CACHED_LOGITS=1 TF_VK_HERETIC_FOLDED_MOE_COL=0"
      expect_slow=1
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

  local tag_suffix=""
  if [ "$reasoning_ovr" != "$REASONING" ]; then
    tag_suffix="_think_${reasoning_ovr}"
  fi
  local log_file="$OUT_DIR/${model}_${arm}${tag_suffix}_r${rep}.log"
  local env_str="LD_LIBRARY_PATH='$PHONE_DIR' TF_VK_PIPELINE_CACHE_DIR='$PHONE_DIR/pipe_cache'"
  env_str="$env_str TF_VK_HEAT_FILE='$PHONE_DIR/heat_${model}_${arm}${tag_suffix}_r${rep}.bin'"
  env_str="$env_str TF_VK_HOST_TIMING=1 TF_VK_GPU_TIMING=1 TF_VK_LOGITS_SHA=1 TF_VK_PRINT_IDS=1"
  env_str="$env_str TF_VK_PREFILL_CHUNK=512 TF_VK_PREFILL_MOE_MB=1 TF_VK_PREFILL_MB=1"
  env_str="$env_str TF_VK_GDN_CHUNK=16 TF_VK_PF_AUTO='$PF_AUTO'"
  env_str="$env_str TF_VK_REASONING_EFFORT='$reasoning_ovr' TF_VK_CHAT_MAX_TOKENS='$max_tok_ovr' TF_VK_MAX_CTX=2048"
  env_str="$env_str TF_VK_TS_PACK='$pack_path' $router_env $heretic_env $arm_env"
  if [ -n "$LORA_PATH" ]; then env_str="$env_str TF_VK_LORA='$LORA_PATH'"; fi
  if [ -n "$CACHE_MB" ]; then env_str="$env_str TF_VK_CACHE_MB='$CACHE_MB'"; fi

  # On 2-turn runs (both sinkguard and twinplane), pass the same prompt twice in one process:
  #   Turn 1 = cold cache
  #   Turn 2 = warm resident cache after eng.reset() (identical LOGITS_SHA & top1_sha to Turn 1!)
  local prompt_args="'$PROMPT_JSON'"
  if [ "$n_turns" -ge 2 ]; then
    prompt_args="'$PROMPT_JSON' '$PROMPT_JSON'"
  fi

  local temp0 temp1 run_rc=0
  temp0="$(battery_temp_c)"
  # Merge stderr into stdout INSIDE the device shell (`2>&1` on phone) so adbd shell_v2 carries
  # one ordered stream and stdout newlines never interleave into stderr VK_CHAT_IDS / VK_CHAT_PROFILE lines
  # (host `2>&1` only captures any adb client-side transport errors).
  "$ADB" shell "$env_str '$PHONE_DIR/fold8-vk-chat' '$MODEL_DIR' $prompt_args 2>&1" >"$log_file" 2>&1 || run_rc=$?
  temp1="$(battery_temp_c)"

  local parsed_lines
  parsed_lines="$(parse_log "$log_file")"
  while IFS='|' read -r turn_id steps_n ms_tok gbusy_tok gidle_tok post_tok psha_tok pdec_tok pcb_tok flash_tok sub_tok sub_step aux_step aux2_step wait_step gbusy_step gidle_step gwoh_step one_sub os_elig os_eng os_full os_probes os_slow os_rec os_exec os_splits os_chunks os_fb diag_str aux_gpu aux2_gpu main_gpu mtp_step sha_step chain_ex wsplits dec_tps gen_n misses lsha tsha slow_logs top1_src ids_match; do
    [ -z "$turn_id" ] && continue
    TOTAL_ARMS=$((TOTAL_ARMS + 1))
    local bkey="${model}_${reasoning_ovr}_t${turn_id}"
    local status="BASE"
    local src_bad=0
    if [ "$top1_src" != "na" ] && [ "$top1_src" != "off" ]; then
      case "$top1_src" in
        ok\([1-9]*\)) src_bad=0 ;;
        *) src_bad=1 ;;
      esac
    fi
    if [ "$run_rc" -ne 0 ] || [ "$lsha" = "na" ] || [ "$tsha" = "na" ]; then
      status="RUN_FAIL(rc=$run_rc)"
      MISMATCHES=$((MISMATCHES + 1))
    elif [ "$src_bad" = "1" ]; then
      status="TOP1_SRC_FAIL($top1_src)"
      MISMATCHES=$((MISMATCHES + 1))
    elif [ "$ids_match" != "1" ]; then
      status="IDS_LOG_MISMATCH"
      MISMATCHES=$((MISMATCHES + 1))
    elif [ "$expect_slow" = "1" ] && { [ "$os_slow" = "na" ] || [ "$os_slow" -lt 1 ] || [ "$slow_logs" -lt 1 ]; }; then
      status="FORCED_SLOW_NOT_TRIGGERED(os_slow=$os_slow,logs=$slow_logs)"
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
        if [ "$expect_slow" = "1" ]; then
          FORCED_SLOW_VERIFIED=$((FORCED_SLOW_VERIFIED + 1))
        fi
      else
        status="MISMATCH"
        MISMATCHES=$((MISMATCHES + 1))
      fi
    fi

    echo "AB_SUMMARY model=$model think=$reasoning_ovr turn=$turn_id arm=$arm rep=$rep steps=$steps_n eligible=$os_elig engaged=$os_eng full=$os_full one_submit=$one_sub os_probes=$os_probes os_slow=$os_slow slow_logs=$slow_logs submits_per_tok=$sub_tok main_gpu=$main_gpu wait_ms=$wait_step ms_per_tok=$ms_tok LOGITS_SHA=$lsha top1_sha=$tsha top1_src=$top1_src bit_exact=$status submits_step=$sub_step aux=$aux_step aux2=$aux2_step aux_gpu=$aux_gpu aux2_gpu=$aux2_gpu gbusy_step=$gbusy_step gidle_step=$gidle_step gwoh_step=$gwoh_step mtp_ms=$mtp_step post_sha_ms=$sha_step gpu_busy_tok=$gbusy_tok gpu_idle_tok=$gidle_tok post_step_tok=$post_tok(sha=$psha_tok,dec=$pdec_tok,cb=$pcb_tok) flash_read_tok=$flash_tok os_splits=$os_splits os_chunks=$os_chunks os_rec=$os_rec os_exec=$os_exec os_fb=$os_fb diag=$diag_str chain_exec=$chain_ex wave_splits=$wsplits decode_tps=$dec_tps generated=$gen_n misses=$misses temp_c=${temp0}->${temp1}"
  done <<<"$parsed_lines"
}

echo "# PR 75 round-5 A/B (MODE=$MODE REPS=$REPS FORCED_SLOW_REPS=$FORCED_SLOW_REPS FORCE_OS_SLOW_STEP=$FORCE_OS_SLOW_STEP MODEL_DIR=$MODEL_DIR MODELS='$MODELS_LIST' SPLIT_MODE=${SPLIT_MODE:-default} COOLDOWN_S=$COOLDOWN_S ROUTER_OVERRIDE=${SINKGUARD_ROUTER_OVERRIDE:-none} PF_AUTO=$PF_AUTO SG_TURNS=$SINKGUARD_TURNS TP_TURNS=$TWINPLANE_TURNS THINK_HIGH_CHECK=$THINK_HIGH_CHECK LORA=${LORA_PATH:-none} OUT_DIR=$OUT_DIR)"

if [ "$MODE" = "focused" ]; then
  # Focused Round 5 rerun: Twinplane Turn 2 (2-turn runs), base vs one_submit x REPS (>=6)
  # plus forced-os_slow arm (TF_VK_FORCE_OS_SLOW) exercising GpuSlowdownGuard mid-turn on purpose.
  rep=1
  while [ "$rep" -le "$REPS" ]; do
    run_arm twinplane off_base "$rep"
    if [ "$INCLUDE_DEFAULT" = "1" ]; then
      run_arm twinplane on_default_overlap "$rep"
    fi
    run_arm twinplane on_one_submit_overlap "$rep"
    if [ "$rep" -le "$FORCED_SLOW_REPS" ]; then
      run_arm twinplane on_one_submit_forced_slow "$rep"
    fi
    rep=$((rep + 1))
  done
  if [ "$RUN_KPROF" = "1" ]; then
    run_arm twinplane diag_kprof_base 1
  fi
else
  for model in $MODELS_LIST; do
    if [ "$model" = "sinkguard" ]; then
      # Sinkguard: interleaved base / default-ON split4 / monolithic 1-submit x 2 reps (cold Turn 1 + warm Turn 2)
      for rep in 1 2; do
        run_arm sinkguard off_base "$rep"
        run_arm sinkguard on_default "$rep"
        run_arm sinkguard on_one_submit "$rep"
        if [ -n "$EXTRA_SPLIT_MODE" ]; then
          run_arm sinkguard on_split_submit_extra "$rep"
        fi
      done
      if [ "$THINK_HIGH_CHECK" = "1" ] && [ "$REASONING" = "off" ]; then
        run_arm sinkguard off_base 1 high 1 "$MAX_TOKENS_THINK"
        run_arm sinkguard on_default 1 high 1 "$MAX_TOKENS_THINK"
      fi
    else
      # Twinplane: interleaved base / default-ON split4+overlap / monolithic 1-submit+overlap x 2 reps (Turns 1 + 2)
      for rep in 1 2; do
        run_arm twinplane off_base "$rep"
        if [ "$INCLUDE_READ_OVERLAP" = "1" ]; then
          run_arm twinplane on_read_overlap "$rep"
        fi
        run_arm twinplane on_default_overlap "$rep"
        run_arm twinplane on_one_submit_overlap "$rep"
        if [ "$rep" -le "$FORCED_SLOW_REPS" ]; then
          run_arm twinplane on_one_submit_forced_slow "$rep"
        fi
        if [ -n "$EXTRA_SPLIT_MODE" ]; then
          run_arm twinplane on_split_submit_overlap_extra "$rep"
        fi
      done
      if [ "$THINK_HIGH_CHECK" = "1" ] && [ "$REASONING" = "off" ]; then
        run_arm twinplane off_base 1 high 1 "$MAX_TOKENS_THINK"
        run_arm twinplane on_default_overlap 1 high 1 "$MAX_TOKENS_THINK"
      fi
      # Optional non-byte-identical Heretic folded arm on twinplane (explicitly labelled, outside byte-exact gate)
      if [ -n "$TWINPLANE_FOLDED_PACK" ]; then
        run_arm twinplane on_heretic_folded_nonexact 1
      fi
    fi
    if [ "$RUN_KPROF" = "1" ]; then
      run_arm "$model" diag_kprof_base 1
    fi
  done
fi

echo "# Logs saved in $OUT_DIR (arms=$TOTAL_ARMS mismatches=$MISMATCHES forced_slow_verified=$FORCED_SLOW_VERIFIED)"
if [ "$MISMATCHES" -gt 0 ] || [ "$TOTAL_ARMS" -eq 0 ]; then
  echo "GATE: FAIL mode=$MODE arms=$TOTAL_ARMS mismatches=$MISMATCHES forced_slow_verified=$FORCED_SLOW_VERIFIED"
  exit 1
fi
echo "GATE: PASS mode=$MODE arms=$TOTAL_ARMS mismatches=0 forced_slow_verified=$FORCED_SLOW_VERIFIED"
