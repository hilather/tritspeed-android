#!/usr/bin/env bash
# PR 74 bit-exact cross-turn prefix reuse phone gate (Galaxy S26).
#
# Runs interleaved fresh vs reuse vs reopen across four workloads:
#   - chat_off  : 3-turn chat, thinking OFF
#   - chat_high : 3-turn chat, thinking HIGH
#   - doc_off   : 2-turn ~1.9k-tok document chat, thinking OFF (prefill_chunk=512)
#   - doc_high  : 2-turn ~1.9k-tok document chat, thinking HIGH (prefill_chunk=512)
#
# Interleaving order per workload:
#   - 3-turn (chat_off, chat_high):
#       off_fresh T2 -> on_reopen T2 -> off_fresh T3 -> on_reuse (T1 -> T2 -> T3)
#   - 2-turn (doc_off, doc_high):
#       off_fresh T2 -> on_reuse (T1 -> T2) -> on_reopen T2
#
# Stdout (.out) and stderr (.err) are redirected separately on the device so
# streamed token text can never tear VK_CHAT_PROFILE / VK_CHAT_DONE lines.
#
# Strict pass gate:
#   - Every reused turn (on_reuse T2/T3, on_reopen T2) MUST match the fresh full
#     read (TF_VK_DISABLE_PREFIX_REUSE=1) bit-for-bit:
#       logits_sha == fresh_logits_sha AND top1_sha == fresh_top1_sha
#   - In default exact mode (TF_VK_CROSS_TURN_CHUNK_ALIGN=0), every reused turn
#     MUST have prefix_reused > 0, snapshot_pos == prefix_reused, and (on reopen)
#     snaps_loaded >= 1.
#   - Prints prefix_reused, tokens re-read (prefill_tokens), and prefill_ms for
#     every turn.
#
# Estimated runtime on Galaxy S26: ~13-16 min (< 25 min budget).
#
# Usage:
#   MODEL_DIR=/sdcard/tritspeed/qwen4-35b-a3b [TS_PACK=/path/to/experts_ts.bin] \
#     [COOLDOWN_S=10] [SKIP_BUILD=0] [CHUNK_ALIGN=0] \
#     bash scripts/phone-cross-turn-exact-gate.sh
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
ADB="${ADB:-adb}"
PHONE_DIR="${PHONE_DIR:-/data/local/tmp/tritspeed-cross-turn-exact}"
COOLDOWN_S="${COOLDOWN_S:-10}"
SKIP_BUILD="${SKIP_BUILD:-0}"
CACHE_MB="${CACHE_MB:-}"
CHUNK_ALIGN="${CHUNK_ALIGN:-0}"
MIN_FREE_MB="${MIN_FREE_MB:-1024}"
WORKLOADS="${WORKLOADS:-chat_off chat_high doc_off doc_high}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${OUT_DIR:-$ROOT/.phone-cross-turn-exact-$STAMP}"
mkdir -p "$OUT_DIR"

PY="${PYTHON:-/home/brewerm/venvs/t05-build/bin/python}"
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
HERETIC_EDIT="${HERETIC_EDIT:-}"
HERETIC_EXPERTS_ONLY="${HERETIC_EXPERTS_ONLY:-1}"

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

# Generate workload prompt specs and Turn 1 JSON files.
"$PY" -I -B - "$OUT_DIR" <<'PYEOF'
import json, os, sys

out_dir = sys.argv[1]

chat_sys = "You are a concise assistant. Answer briefly in one or two sentences."
chat_u1 = "A train travels 180 km in 2 hours and 15 minutes. What is its average speed in km/h?"
chat_u2 = "If it keeps that same speed for 3.5 hours more, what total distance has it covered?"
chat_u3 = "If it stops for 30 minutes at the midpoint of that second leg, what is the average speed over the full trip?"

for wl in ("chat_off", "chat_high"):
    spec = {"system": chat_sys, "users": [chat_u1, chat_u2, chat_u3]}
    with open(os.path.join(out_dir, f"{wl}_spec.json"), "w", encoding="utf-8") as f:
        json.dump(spec, f)
    t1 = [{"role": "system", "content": chat_sys}, {"role": "user", "content": chat_u1}]
    with open(os.path.join(out_dir, f"{wl}_t1.json"), "w", encoding="utf-8") as f:
        json.dump(t1, f)

paragraphs = []
topics = [
    ("abyssal plains", "sediment transport", "turbidity currents", "continental rise"),
    ("hydrothermal vents", "chemosynthesis", "sulfide chimneys", "mid-ocean ridge"),
    ("thermohaline circulation", "deep water formation", "salinity gradients", "heat transport"),
    ("carbonate compensation", "pelagic ooze", "calcite dissolution", "bathymetry"),
]
for i in range(1, 29):
    t = topics[(i - 1) % len(topics)]
    paragraphs.append(
        f"Section {i}: Marine surveys of {t[0]} show how {t[1]} interacts with {t[2]} across the {t[3]}. "
        f"Autonomous gliders recorded pressure, conductivity, and temperature profiles at station {100 + i}, "
        f"noting steady seasonal stratification and measurable bottom-boundary mixing over 48-hour cycles."
    )
doc_body = "\n".join(paragraphs)
doc_u1 = (
    "Attached file: marine_survey.txt\n\n<file>\n"
    + doc_body
    + "\n</file>\n\nAnswer in one short sentence: which station number corresponds to Section 27?"
)
doc_u2 = "Now list the four processes mentioned in Section 1 in one short sentence."
doc_sys = "Answer concisely from the attached document."

for wl in ("doc_off", "doc_high"):
    spec = {"system": doc_sys, "users": [doc_u1, doc_u2]}
    with open(os.path.join(out_dir, f"{wl}_spec.json"), "w", encoding="utf-8") as f:
        json.dump(spec, f)
    t1 = [{"role": "system", "content": doc_sys}, {"role": "user", "content": doc_u1}]
    with open(os.path.join(out_dir, f"{wl}_t1.json"), "w", encoding="utf-8") as f:
        json.dump(t1, f)
PYEOF

build_next_turn_json() {
  local wl="$1" prev_json="$2" reply_file="$3" user_idx="$4" out_json="$5"
  "$PY" -I -B - "$OUT_DIR/${wl}_spec.json" "$prev_json" "$reply_file" "$user_idx" "$out_json" <<'PYEOF'
import json, sys

spec = json.load(open(sys.argv[1], encoding="utf-8"))
msgs = json.load(open(sys.argv[2], encoding="utf-8"))
raw = open(sys.argv[3], encoding="utf-8", errors="strict").read()
user_idx = int(sys.argv[4])
out_json = sys.argv[5]

if raw.endswith("\n"):
    raw = raw[:-1]

# Mirror ThinkParser.stripThinkingFromHistory verbatim.
if "<think>" in raw:
    open_idx = raw.find("<think>")
    prefix = raw[:open_idx]
    close_idx = raw.find("</think>", open_idx + len("<think>"))
    if close_idx >= 0:
        after = raw[close_idx + len("</think>"):].lstrip("\r\n")
        asst = (prefix + after).strip()
    else:
        asst = prefix.strip()
    if not asst:
        asst = "Understood."
else:
    asst = raw

msgs.append({"role": "assistant", "content": asst})
msgs.append({"role": "user", "content": spec["users"][user_idx]})
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(msgs, f, ensure_ascii=False)
PYEOF
}

parse_turn_err() {
  local err_file="$1"
  local turn_idx="$2" # 1-based occurrence in .err file
  "$PY" -I -B - "$err_file" "$turn_idx" <<'PYEOF'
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
REUSED_TURNS=0
FIRST_RUN=1

cooldown_and_check() {
  if [ "$FIRST_RUN" = "0" ] && [ "$COOLDOWN_S" -gt 0 ]; then
    sleep "$COOLDOWN_S"
  fi
  FIRST_RUN=0
  check_mem_available
}

workload_params() {
  local wl="$1"
  case "$wl" in
    chat_off)  echo "off 64 4096 0 3" ;;
    chat_high) echo "high 256 4096 0 3" ;;
    doc_off)   echo "off 48 4096 512 2" ;;
    doc_high)  echo "high 160 4096 512 2" ;;
    *) echo "ERROR: unknown workload '$wl'" >&2; exit 2 ;;
  esac
}

base_env_for() {
  local reasoning="$1" max_tok="$2" max_ctx="$3" prefill_chunk="$4" heat_tag="$5"
  local s="LD_LIBRARY_PATH='$PHONE_DIR' TF_VK_PIPELINE_CACHE_DIR='$PHONE_DIR/pipe_cache'"
  s="$s TF_VK_HEAT_FILE='$PHONE_DIR/heat_${heat_tag}.bin'"
  s="$s TF_VK_LOGITS_SHA=1 TF_VK_PRINT_IDS=1 TF_VK_PREFILL_MB=1"
  s="$s TF_VK_REASONING_EFFORT='$reasoning' TF_VK_CHAT_MAX_TOKENS='$max_tok' TF_VK_MAX_CTX='$max_ctx'"
  if [ "$CHUNK_ALIGN" = "1" ]; then s="$s TF_VK_CROSS_TURN_CHUNK_ALIGN=1"; fi
  if [ -n "$TS_PACK" ]; then s="$s TF_VK_TS_PACK='$TS_PACK'"; fi
  if [ -n "$HERETIC_EDIT" ]; then s="$s TF_VK_HERETIC_EDIT='$HERETIC_EDIT' TF_VK_HERETIC_EXPERTS_ONLY='$HERETIC_EXPERTS_ONLY'"; fi
  if [ -n "$CACHE_MB" ]; then s="$s TF_VK_CACHE_MB='$CACHE_MB'"; fi
  if [ "$prefill_chunk" != "0" ]; then s="$s TF_VK_PREFILL_CHUNK='$prefill_chunk'"; fi
  echo "$s"
}

run_phone_cmd() {
  local tag="$1" cmd_env="$2"
  shift 2
  local remote_out="$PHONE_DIR/${tag}.out"
  local remote_err="$PHONE_DIR/${tag}.err"
  local args_cmd=""
  local jf
  for jf in "$@"; do
    args_cmd="$args_cmd \"\$(cat '$jf')\""
  done
  local rc=0
  "$ADB" shell "$cmd_env '$PHONE_DIR/fold8-vk-chat' '$MODEL_DIR'$args_cmd >'$remote_out' 2>'$remote_err'" || rc=$?
  "$ADB" pull "$remote_out" "$OUT_DIR/${tag}.out" >/dev/null 2>&1 || true
  "$ADB" pull "$remote_err" "$OUT_DIR/${tag}.err" >/dev/null 2>&1 || true
  return "$rc"
}

calibrate_workload() {
  local wl="$1" reasoning="$2" max_tok="$3" max_ctx="$4" prefill_chunk="$5" n_turns="$6"
  "$ADB" push "$OUT_DIR/${wl}_t1.json" "$PHONE_DIR/${wl}_t1.json" >/dev/null

  # Capture real greedy Turn 1 reply and save Turn 1 TFSTATE1 v2 snapshot for on_reopen.
  cooldown_and_check
  local benv st_path="$PHONE_DIR/reopen_${wl}.tfs"
  benv="$(base_env_for "$reasoning" "$max_tok" "$max_ctx" "$prefill_chunk" "${wl}_cal_t1")"
  run_phone_cmd "${wl}_cal_t1" "$benv TF_VK_DISABLE_PREFIX_REUSE=0 TF_VK_CROSS_TURN_REUSE=1 TF_VK_STATE_SAVE='$st_path'" "$PHONE_DIR/${wl}_t1.json"
  build_next_turn_json "$wl" "$OUT_DIR/${wl}_t1.json" "$OUT_DIR/${wl}_cal_t1.out" 1 "$OUT_DIR/${wl}_t2.json"
  "$ADB" push "$OUT_DIR/${wl}_t2.json" "$PHONE_DIR/${wl}_t2.json" >/dev/null

  if [ "$n_turns" -ge 3 ]; then
    cooldown_and_check
    benv="$(base_env_for "$reasoning" "$max_tok" "$max_ctx" "$prefill_chunk" "${wl}_cal_t2")"
    run_phone_cmd "${wl}_cal_t2" "$benv TF_VK_DISABLE_PREFIX_REUSE=0 TF_VK_CROSS_TURN_REUSE=1 TF_VK_STATE_LOAD='$st_path'" "$PHONE_DIR/${wl}_t2.json"
    build_next_turn_json "$wl" "$OUT_DIR/${wl}_t2.json" "$OUT_DIR/${wl}_cal_t2.out" 2 "$OUT_DIR/${wl}_t3.json"
    "$ADB" push "$OUT_DIR/${wl}_t3.json" "$PHONE_DIR/${wl}_t3.json" >/dev/null
  fi
}

evaluate_and_print() {
  local wl="$1" reasoning="$2" arm="$3" turn_num="$4" run_rc="$5" err_file="$6" turn_pick="$7" temp0="$8" temp1="$9"
  local parsed
  parsed="$(parse_turn_err "$err_file" "$turn_pick")"
  IFS='|' read -r pf_toks pf_reused snap_pos snap_saved pf_ms pf_tps gen_n lsha tsha snaps_loaded <<<"$parsed"

  local key="${wl}_t${turn_num}"
  local fresh_sha="${BASE_LOGITS_SHA[$key]:-na}"
  local status="BASE"

  if [ "$run_rc" -ne 0 ] || [ "$lsha" = "na" ] || [ "$pf_toks" = "na" ] || [ "$pf_reused" = "na" ]; then
    status="RUN_FAIL(rc=$run_rc)"
    MISMATCHES=$((MISMATCHES + 1))
  elif [ "$arm" = "off_fresh" ]; then
    BASE_LOGITS_SHA["$key"]="$lsha"
    BASE_TOP1_SHA["$key"]="$tsha"
    fresh_sha="$lsha"
    status="BASE"
  else
    REUSED_TURNS=$((REUSED_TURNS + 1))
    local expect_reuse=1
    if [ "$CHUNK_ALIGN" = "1" ] && { [ "$wl" = "chat_off" ] || [ "$wl" = "chat_high" ]; }; then
      expect_reuse=0
    fi

    if [ "$expect_reuse" = "1" ] && [ "${pf_reused:-0}" = "0" ]; then
      status="NO_REUSE"
      MISMATCHES=$((MISMATCHES + 1))
    elif [ "$expect_reuse" = "1" ] && { [ "${snap_pos:-0}" = "0" ] || [ "$snap_pos" != "$pf_reused" ]; }; then
      status="NO_SNAPSHOT_ROLLBACK"
      MISMATCHES=$((MISMATCHES + 1))
    elif [ "$expect_reuse" = "1" ] && [ "$arm" = "on_reopen" ] && [ "${snaps_loaded:-0}" = "0" ]; then
      status="REOPEN_NO_SNAP"
      MISMATCHES=$((MISMATCHES + 1))
    elif [ "$lsha" != "${BASE_LOGITS_SHA[$key]:-}" ]; then
      status="LOGITS_MISMATCH"
      MISMATCHES=$((MISMATCHES + 1))
    elif [ "$tsha" != "${BASE_TOP1_SHA[$key]:-}" ]; then
      status="TOP1_MISMATCH"
      MISMATCHES=$((MISMATCHES + 1))
    else
      status="EXACT_OK"
    fi
  fi

  echo "EXACT_GATE workload=$wl thinking=$reasoning arm=$arm turn=$turn_num prefix_reused=$pf_reused prefill_tokens=$pf_toks prefill_ms=$pf_ms prefill_tps=$pf_tps snapshot_pos=$snap_pos snapshot_saved=$snap_saved snaps_loaded=$snaps_loaded generated=$gen_n logits_sha=$lsha fresh_logits_sha=$fresh_sha top1_sha=$tsha bit_exact=$status temp_c=${temp0}->${temp1}"
}

run_workload() {
  local wl="$1"
  local reasoning max_tok max_ctx prefill_chunk n_turns
  read -r reasoning max_tok max_ctx prefill_chunk n_turns <<<"$(workload_params "$wl")"

  echo "# --- Workload $wl (thinking=$reasoning turns=$n_turns max_tok=$max_tok max_ctx=$max_ctx chunk=$prefill_chunk chunk_align=$CHUNK_ALIGN) ---"
  calibrate_workload "$wl" "$reasoning" "$max_tok" "$max_ctx" "$prefill_chunk" "$n_turns"

  local benv temp0 temp1 run_rc st_path="$PHONE_DIR/reopen_${wl}.tfs"

  # 1) Fresh full read of Turn 2 in exact-reuse mode (TF_VK_DISABLE_PREFIX_REUSE=1 TF_VK_CROSS_TURN_REUSE=1)
  cooldown_and_check
  benv="$(base_env_for "$reasoning" "$max_tok" "$max_ctx" "$prefill_chunk" "${wl}_fresh_t2")"
  temp0="$(battery_temp_c)"
  run_rc=0
  run_phone_cmd "${wl}_off_fresh_t2" "$benv TF_VK_DISABLE_PREFIX_REUSE=1 TF_VK_CROSS_TURN_REUSE=1" "$PHONE_DIR/${wl}_t2.json" || run_rc=$?
  temp1="$(battery_temp_c)"
  evaluate_and_print "$wl" "$reasoning" off_fresh 2 "$run_rc" "$OUT_DIR/${wl}_off_fresh_t2.err" 1 "$temp0" "$temp1"

  if [ "$n_turns" -ge 3 ]; then
    # Interleaved 3-turn order: off_fresh T2 -> on_reopen T2 -> off_fresh T3 -> on_reuse (T1->T2->T3)

    # 2) Fresh-process reopen from saved Turn 1 state -> Turn 2
    cooldown_and_check
    benv="$(base_env_for "$reasoning" "$max_tok" "$max_ctx" "$prefill_chunk" "${wl}_on_reopen_t2")"
    temp0="$(battery_temp_c)"
    run_rc=0
    run_phone_cmd "${wl}_on_reopen_t2" "$benv TF_VK_DISABLE_PREFIX_REUSE=0 TF_VK_CROSS_TURN_REUSE=1 TF_VK_STATE_LOAD='$st_path'" "$PHONE_DIR/${wl}_t2.json" || run_rc=$?
    temp1="$(battery_temp_c)"
    evaluate_and_print "$wl" "$reasoning" on_reopen 2 "$run_rc" "$OUT_DIR/${wl}_on_reopen_t2.err" 1 "$temp0" "$temp1"

    # 3) Fresh full read of Turn 3 in exact-reuse mode (interleaved between reopen and multi-turn reuse)
    cooldown_and_check
    benv="$(base_env_for "$reasoning" "$max_tok" "$max_ctx" "$prefill_chunk" "${wl}_fresh_t3")"
    temp0="$(battery_temp_c)"
    run_rc=0
    run_phone_cmd "${wl}_off_fresh_t3" "$benv TF_VK_DISABLE_PREFIX_REUSE=1 TF_VK_CROSS_TURN_REUSE=1" "$PHONE_DIR/${wl}_t3.json" || run_rc=$?
    temp1="$(battery_temp_c)"
    evaluate_and_print "$wl" "$reasoning" off_fresh 3 "$run_rc" "$OUT_DIR/${wl}_off_fresh_t3.err" 1 "$temp0" "$temp1"

    # 4) Multi-turn single-process reuse (Turn 1 -> Turn 2 -> Turn 3)
    cooldown_and_check
    benv="$(base_env_for "$reasoning" "$max_tok" "$max_ctx" "$prefill_chunk" "${wl}_on_reuse")"
    temp0="$(battery_temp_c)"
    run_rc=0
    run_phone_cmd "${wl}_on_reuse" "$benv TF_VK_DISABLE_PREFIX_REUSE=0 TF_VK_CROSS_TURN_REUSE=1" "$PHONE_DIR/${wl}_t1.json" "$PHONE_DIR/${wl}_t2.json" "$PHONE_DIR/${wl}_t3.json" || run_rc=$?
    temp1="$(battery_temp_c)"
    evaluate_and_print "$wl" "$reasoning" on_reuse 2 "$run_rc" "$OUT_DIR/${wl}_on_reuse.err" 2 "$temp0" "$temp1"
    evaluate_and_print "$wl" "$reasoning" on_reuse 3 "$run_rc" "$OUT_DIR/${wl}_on_reuse.err" 3 "$temp0" "$temp1"
  else
    # Interleaved 2-turn order: off_fresh T2 -> on_reuse (T1->T2) -> on_reopen T2

    # 2) Multi-turn single-process reuse (Turn 1 -> Turn 2)
    cooldown_and_check
    benv="$(base_env_for "$reasoning" "$max_tok" "$max_ctx" "$prefill_chunk" "${wl}_on_reuse")"
    temp0="$(battery_temp_c)"
    run_rc=0
    run_phone_cmd "${wl}_on_reuse" "$benv TF_VK_DISABLE_PREFIX_REUSE=0 TF_VK_CROSS_TURN_REUSE=1" "$PHONE_DIR/${wl}_t1.json" "$PHONE_DIR/${wl}_t2.json" || run_rc=$?
    temp1="$(battery_temp_c)"
    evaluate_and_print "$wl" "$reasoning" on_reuse 2 "$run_rc" "$OUT_DIR/${wl}_on_reuse.err" 2 "$temp0" "$temp1"

    # 3) Fresh-process reopen from saved Turn 1 state -> Turn 2
    cooldown_and_check
    benv="$(base_env_for "$reasoning" "$max_tok" "$max_ctx" "$prefill_chunk" "${wl}_on_reopen_t2")"
    temp0="$(battery_temp_c)"
    run_rc=0
    run_phone_cmd "${wl}_on_reopen_t2" "$benv TF_VK_DISABLE_PREFIX_REUSE=0 TF_VK_CROSS_TURN_REUSE=1 TF_VK_STATE_LOAD='$st_path'" "$PHONE_DIR/${wl}_t2.json" || run_rc=$?
    temp1="$(battery_temp_c)"
    evaluate_and_print "$wl" "$reasoning" on_reopen 2 "$run_rc" "$OUT_DIR/${wl}_on_reopen_t2.err" 1 "$temp0" "$temp1"
  fi
}

echo "# PR 74 bit-exact cross-turn gate (MODEL_DIR=$MODEL_DIR TS_PACK=${TS_PACK:-none} CHUNK_ALIGN=$CHUNK_ALIGN OUT_DIR=$OUT_DIR)"
for wl in $WORKLOADS; do
  run_workload "$wl"
done

echo "# Exact gate complete: reused_turns=$REUSED_TURNS mismatches=$MISMATCHES logs=$OUT_DIR"
if [ "$REUSED_TURNS" -eq 0 ] || [ "$MISMATCHES" -gt 0 ]; then
  echo "ERROR: Exact gate FAILED (reused_turns=$REUSED_TURNS mismatches=$MISMATCHES)!" >&2
  exit 1
fi
echo "PASS: All $REUSED_TURNS reused turns matched fresh full read bit-for-bit (logits_sha + top1_sha)."
