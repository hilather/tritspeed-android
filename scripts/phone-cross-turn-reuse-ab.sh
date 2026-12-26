#!/usr/bin/env bash
# Job A: Phone A/B benchmark & bit-exactness gate for cross-turn answer-start snapshot reuse.
# Compares Turn 2 with TF_VK_CROSS_TURN_REUSE=1 (ON) against a fresh full read of the exact
# same Turn 2 prompt with TF_VK_DISABLE_PREFIX_REUSE=1 (OFF), interleaved OFF/ON/OFF/ON,
# plus a saveState -> fresh-process loadState reopen check.
# Prints ONE summary line per run with prefix_reused, snapshot_pos, prefill_ms, logits_sha,
# and top1_sha, and exits non-zero if any ON or reopen run diverges from OFF's logits_sha.
#
# Runtime budget: ~10-16 min (< 25 min) on Galaxy S26.
#
# Usage:
#   MODEL_DIR=/sdcard/tritspeed/qwen4-35b-a3b [TS_PACK=/path/to/experts_ts.bin] \
#     [COOLDOWN_S=25] [SKIP_BUILD=0] bash scripts/phone-cross-turn-reuse-ab.sh
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
ADB="${ADB:-adb}"
PHONE_DIR="${PHONE_DIR:-/data/local/tmp/tritspeed-cross-turn}"
COOLDOWN_S="${COOLDOWN_S:-25}"
SKIP_BUILD="${SKIP_BUILD:-0}"
CACHE_MB="${CACHE_MB:-}"
MIN_FREE_MB="${MIN_FREE_MB:-1024}"
WORKLOADS="${WORKLOADS:-doc_off chat_high}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${OUT_DIR:-$ROOT/.phone-cross-turn-ab-$STAMP}"
mkdir -p "$OUT_DIR"

PY="${PYTHON:-/home/brewerm/claude-project/builds/neon-phone-removal-20261226/venv-t05/bin/python}"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3)"
fi

if [ "$SKIP_BUILD" != "1" ]; then
  sh "$ROOT/scripts/build-native.sh"
fi

BIN="$ROOT/.native/fold8-vk-chat"
LIB="$ROOT/.native/libtensorfold_vulkan.so"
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

TS_PACK="${TS_PACK:-}"
if [ -z "$TS_PACK" ] && "$ADB" shell "[ -f '$MODEL_DIR/experts_ts.bin' ]" 2>/dev/null; then
  TS_PACK="$MODEL_DIR/experts_ts.bin"
fi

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

# Build Turn 1 and Turn 2 message JSON payloads (past assistant reply stripped of <think>, matching app behavior).
"$PY" -I -B - "$OUT_DIR" <<'PYEOF'
import json, os, sys

out_dir = sys.argv[1]

# Workload 1: doc_off (~1.6k-token technical document in Turn 1, concise follow-up in Turn 2, thinking OFF)
paragraphs = []
topics = [
    ("abyssal plains", "sediment transport", "turbidity currents", "continental rise"),
    ("hydrothermal vents", "chemosynthesis", "sulfide chimneys", "mid-ocean ridge"),
    ("thermohaline circulation", "deep water formation", "salinity gradients", "heat transport"),
    ("carbonate compensation", "pelagic ooze", "calcite dissolution", "bathymetry"),
]
for i in range(1, 41):
    t = topics[(i - 1) % len(topics)]
    paragraphs.append(
        f"Section {i}: Marine surveys of {t[0]} show how {t[1]} interacts with {t[2]} across the {t[3]}. "
        f"Autonomous gliders recorded pressure, conductivity, and temperature profiles at station {100 + i}, "
        f"noting steady seasonal stratification and measurable bottom-boundary mixing over 48-hour cycles."
    )
doc_user1 = (
    "Read the technical notes below and answer in one sentence: which station number corresponds to Section 27?\n\n"
    + "\n".join(paragraphs)
)
doc_asst1 = "Section 27 corresponds to station 127."
doc_user2 = "Now list the four processes mentioned in Section 1 in one short sentence."

with open(os.path.join(out_dir, "doc_off_t1.json"), "w", encoding="utf-8") as f:
    json.dump([{"role": "user", "content": doc_user1}], f)
with open(os.path.join(out_dir, "doc_off_t2.json"), "w", encoding="utf-8") as f:
    json.dump([
        {"role": "user", "content": doc_user1},
        {"role": "assistant", "content": doc_asst1},
        {"role": "user", "content": doc_user2},
    ], f)

# Workload 2: chat_high (multi-turn reasoning with thinking HIGH, where Turn 1 generates <think>...</think>)
hi_user1 = "A train travels 180 km in 2 hours and 15 minutes. What is its average speed in km/h? Reply briefly."
hi_asst1 = "The average speed is 80 km/h."
hi_user2 = "If it keeps that speed for 3.5 hours more, what total distance has it covered?"

with open(os.path.join(out_dir, "chat_high_t1.json"), "w", encoding="utf-8") as f:
    json.dump([{"role": "user", "content": hi_user1}], f)
with open(os.path.join(out_dir, "chat_high_t2.json"), "w", encoding="utf-8") as f:
    json.dump([
        {"role": "user", "content": hi_user1},
        {"role": "assistant", "content": hi_asst1},
        {"role": "user", "content": hi_user2},
    ], f)
PYEOF

for wl in $WORKLOADS; do
  "$ADB" push "$OUT_DIR/${wl}_t1.json" "$PHONE_DIR/${wl}_t1.json" >/dev/null
  "$ADB" push "$OUT_DIR/${wl}_t2.json" "$PHONE_DIR/${wl}_t2.json" >/dev/null
done

parse_turn_log() {
  local log_file="$1"
  local turn_idx="$2" # 1 or 2 (1-based occurrence in log)
  "$PY" -I -B - "$log_file" "$turn_idx" <<'PYEOF'
import hashlib, re, sys

txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
idx = int(sys.argv[2]) - 1

profs = re.findall(r"VK_CHAT_PROFILE[^\n]+", txt)
dones = re.findall(r"VK_CHAT_DONE[^\n]+", txt)
id_lines = re.findall(r"VK_CHAT_IDS\s+\{\s*([^}]*)\}", txt)
loaded_lines = re.findall(r"VK_STATE_LOADED[^\n]+", txt)

def grab(line, pat, default="na"):
    m = re.search(pat, line)
    return m.group(1) if m else default

prof = profs[idx] if idx < len(profs) else ""
done = dones[idx] if idx < len(dones) else ""
ids_raw = id_lines[idx] if idx < len(id_lines) else ""
top1_sha = hashlib.sha256(ids_raw.encode("utf-8")).hexdigest()[:16] if ids_raw else "na"
snaps_loaded = grab(loaded_lines[-1], r"snaps=(\d+)") if loaded_lines else "0"

print("|".join([
    grab(prof, r"prefill_tokens=(\d+)"),
    grab(prof, r"prefix_reused=(\d+)"),
    grab(prof, r"snapshot_pos=(\d+)"),
    grab(prof, r"snapshot_saved=(\d+)"),
    grab(prof, r"prefill_ms=(\d+)"),
    grab(prof, r"prefill_tps=([0-9.]+)"),
    grab(done, r"generated=(\d+)"),
    grab(done, r"logits_sha=([0-9a-f]+)"),
    top1_sha,
    snaps_loaded,
]))
PYEOF
}

declare -A BASE_LOGITS_SHA
declare -A BASE_TOP1_SHA
MISMATCHES=0
FIRST_RUN=1

base_env_for() {
  local reasoning="$1" max_tok="$2" max_ctx="$3" prefill_chunk="$4" heat_tag="$5"
  local s="LD_LIBRARY_PATH='$PHONE_DIR' TF_VK_PIPELINE_CACHE_DIR='$PHONE_DIR/pipe_cache'"
  s="$s TF_VK_HEAT_FILE='$PHONE_DIR/heat_${heat_tag}.bin'"
  s="$s TF_VK_LOGITS_SHA=1 TF_VK_PRINT_IDS=1 TF_VK_PREFILL_MB=1"
  s="$s TF_VK_REASONING_EFFORT='$reasoning' TF_VK_CHAT_MAX_TOKENS='$max_tok' TF_VK_MAX_CTX='$max_ctx'"
  if [ -n "$TS_PACK" ]; then s="$s TF_VK_TS_PACK='$TS_PACK'"; fi
  if [ -n "$CACHE_MB" ]; then s="$s TF_VK_CACHE_MB='$CACHE_MB'"; fi
  if [ "$prefill_chunk" != "0" ]; then s="$s TF_VK_PREFILL_CHUNK='$prefill_chunk'"; fi
  echo "$s"
}

run_arm() {
  local wl="$1" arm="$2" rep="$3"
  local reasoning max_tok max_ctx prefill_chunk
  case "$wl" in
    doc_off)   reasoning="off";  max_tok=32; max_ctx=4096; prefill_chunk=512 ;;
    chat_high) reasoning="high"; max_tok=64; max_ctx=4096; prefill_chunk=0 ;;
    *) echo "ERROR: unknown workload '$wl'" >&2; exit 2 ;;
  esac

  if [ "$FIRST_RUN" = "0" ] && [ "$COOLDOWN_S" -gt 0 ]; then
    sleep "$COOLDOWN_S"
  fi
  FIRST_RUN=0
  check_mem_available

  local log_file="$OUT_DIR/${wl}_${arm}_r${rep}.log"
  local benv temp0 temp1 run_rc=0 turn_pick=1
  benv="$(base_env_for "$reasoning" "$max_tok" "$max_ctx" "$prefill_chunk" "${wl}_${arm}_r${rep}")"
  temp0="$(battery_temp_c)"

  case "$arm" in
    off_fresh)
      # Fresh full read of Turn 2 with prefix reuse explicitly disabled.
      "$ADB" shell "$benv TF_VK_DISABLE_PREFIX_REUSE=1 TF_VK_CROSS_TURN_REUSE=0 '$PHONE_DIR/fold8-vk-chat' '$MODEL_DIR' \"\$(cat '$PHONE_DIR/${wl}_t2.json')\"" >"$log_file" 2>&1 || run_rc=$?
      turn_pick=1
      ;;
    on_reuse)
      # Two-turn chat in one process: Turn 1 captures snapshot, Turn 2 rolls back and reuses it.
      "$ADB" shell "$benv TF_VK_DISABLE_PREFIX_REUSE=0 TF_VK_CROSS_TURN_REUSE=1 '$PHONE_DIR/fold8-vk-chat' '$MODEL_DIR' \"\$(cat '$PHONE_DIR/${wl}_t1.json')\" \"\$(cat '$PHONE_DIR/${wl}_t2.json')\"" >"$log_file" 2>&1 || run_rc=$?
      turn_pick=2
      ;;
    on_reopen)
      # SaveState after Turn 1, then reopen in a fresh process and run Turn 2.
      local st_path="$PHONE_DIR/reopen_${wl}_r${rep}.tfs"
      local save_log="$OUT_DIR/${wl}_reopen_save_r${rep}.log"
      "$ADB" shell "$benv TF_VK_DISABLE_PREFIX_REUSE=0 TF_VK_CROSS_TURN_REUSE=1 TF_VK_STATE_SAVE='$st_path' '$PHONE_DIR/fold8-vk-chat' '$MODEL_DIR' \"\$(cat '$PHONE_DIR/${wl}_t1.json')\"" >"$save_log" 2>&1 || run_rc=$?
      if [ "$run_rc" -eq 0 ]; then
        "$ADB" shell "$benv TF_VK_DISABLE_PREFIX_REUSE=0 TF_VK_CROSS_TURN_REUSE=1 TF_VK_STATE_LOAD='$st_path' '$PHONE_DIR/fold8-vk-chat' '$MODEL_DIR' \"\$(cat '$PHONE_DIR/${wl}_t2.json')\"" >"$log_file" 2>&1 || run_rc=$?
      else
        cp "$save_log" "$log_file"
      fi
      turn_pick=1
      ;;
    *) echo "ERROR: unknown arm '$arm'" >&2; exit 2 ;;
  esac

  temp1="$(battery_temp_c)"
  local parsed
  parsed="$(parse_turn_log "$log_file" "$turn_pick")"
  IFS='|' read -r pf_toks pf_reused snap_pos snap_saved pf_ms pf_tps gen_n lsha tsha snaps_loaded <<<"$parsed"

  local status="BASE"
  if [ "$run_rc" -ne 0 ] || [ "$lsha" = "na" ]; then
    status="RUN_FAIL(rc=$run_rc)"
    MISMATCHES=$((MISMATCHES + 1))
  elif [ "$arm" = "off_fresh" ]; then
    if [ -z "${BASE_LOGITS_SHA[$wl]:-}" ]; then
      BASE_LOGITS_SHA["$wl"]="$lsha"
      BASE_TOP1_SHA["$wl"]="$tsha"
      status="BASE"
    elif [ "$lsha" = "${BASE_LOGITS_SHA[$wl]}" ] && [ "$tsha" = "${BASE_TOP1_SHA[$wl]}" ]; then
      status="OK"
    else
      status="BASE_DRIFT"
      MISMATCHES=$((MISMATCHES + 1))
    fi
  else
    if [ "$lsha" = "${BASE_LOGITS_SHA[$wl]:-}" ] && [ "$tsha" = "${BASE_TOP1_SHA[$wl]:-}" ] && [ "${pf_reused:-0}" != "0" ] && [ "${snap_pos:-0}" != "0" ]; then
      if [ "$arm" = "on_reopen" ] && [ "${snaps_loaded:-0}" = "0" ]; then
        status="REOPEN_NO_SNAP"
        MISMATCHES=$((MISMATCHES + 1))
      else
        status="OK"
      fi
    else
      status="MISMATCH"
      MISMATCHES=$((MISMATCHES + 1))
    fi
  fi

  echo "AB_SUMMARY workload=$wl arm=$arm rep=$rep prefill_tokens=$pf_toks prefix_reused=$pf_reused snapshot_pos=$snap_pos snapshot_saved=$snap_saved prefill_ms=$pf_ms prefill_tps=$pf_tps generated=$gen_n snaps_loaded=$snaps_loaded logits_sha=$lsha top1_sha=$tsha bit_exact=$status temp_c=${temp0}->${temp1}"
}

echo "# Job A cross-turn snapshot reuse A/B (MODEL_DIR=$MODEL_DIR TS_PACK=${TS_PACK:-none} OUT_DIR=$OUT_DIR)"
for wl in $WORKLOADS; do
  # Interleaved OFF / ON / OFF / ON + saveState/reopen check
  run_arm "$wl" off_fresh 1
  run_arm "$wl" on_reuse 1
  run_arm "$wl" off_fresh 2
  run_arm "$wl" on_reuse 2
  run_arm "$wl" on_reopen 1
done

echo "# Logs saved in $OUT_DIR (mismatches=$MISMATCHES)"
if [ "$MISMATCHES" -gt 0 ]; then
  echo "ERROR: $MISMATCHES arm(s) failed bit-exact LOGITS_SHA / snapshot reuse check!" >&2
  exit 1
fi
