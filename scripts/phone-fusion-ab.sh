#!/usr/bin/env bash
# T6 Step 2: Phone A/B benchmark & bit-exactness gate for dispatch fusions (#11, #13, #41).
# Measures short-prompt answer, thinking-high answer, and p2k reading across:
#   base, fuse_rot (#11), fuse_moe (#13), fuse_rot_moe (#11+#13), timeline (#41), fuse_all (#11+#13+#41).
# Prints ONE summary line per measurement (ms/step, submits/step, dispatches/step, tok/s, logits_sha)
# and fails non-zero if any fusion arm diverges from base's logits_sha!
#
# Usage:
#   MODEL_DIR=/sdcard/tritspeed/qwen4-35b-a3b [TS_PACK=/path/to/experts_ts.bin] \
#     [ARMS="base fuse_rot fuse_moe fuse_rot_moe timeline fuse_all"] \
#     [COOLDOWN_S=60] [SKIP_BUILD=0] bash scripts/phone-fusion-ab.sh
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
ADB="${ADB:-adb}"
PHONE_DIR="${PHONE_DIR:-/data/local/tmp/tritspeed-t6}"
COOLDOWN_S="${COOLDOWN_S:-60}"
SKIP_BUILD="${SKIP_BUILD:-0}"
CACHE_MB="${CACHE_MB:-}"
ALLOW_NO_TS_PACK="${ALLOW_NO_TS_PACK:-0}"
ARMS="${ARMS:-base fuse_rot fuse_moe fuse_rot_moe timeline fuse_all}"
WORKLOADS="${WORKLOADS:-short_answer thinking_high p2k_reading}"
TIMELINE_LAYERS="${TIMELINE_LAYERS:-4}"
FUSE_MOE_MIN_UNIQ="${FUSE_MOE_MIN_UNIQ:-1}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${OUT_DIR:-$ROOT/.phone-fusion-ab-$STAMP}"
mkdir -p "$OUT_DIR"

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
if [ -z "$TS_PACK" ]; then
  if "$ADB" shell "[ -f '$MODEL_DIR/experts_ts.bin' ]" 2>/dev/null; then
    TS_PACK="$MODEL_DIR/experts_ts.bin"
  fi
fi
if [ -z "$TS_PACK" ] && [ "$ALLOW_NO_TS_PACK" != "1" ]; then
  echo "ERROR: TS_PACK not found ($MODEL_DIR/experts_ts.bin missing). All T6 fusions (#11/#13/#41) require a ternary pack; set TS_PACK or ALLOW_NO_TS_PACK=1." >&2
  exit 1
fi

SHORT_JSON='[{"role":"user","content":"Give a concise three-sentence explanation of how volcanic islands form."}]'
THINK_JSON='[{"role":"user","content":"A train leaves City A at 60 km/h and another leaves City B 300 km away at 90 km/h toward City A. A bird flies back and forth between them at 120 km/h until they meet. How far does the bird fly? Show your steps clearly."}]'

P2K_LOCAL="$OUT_DIR/p2k_prompt.json"
python3 - "$P2K_LOCAL" <<'PYEOF'
import json, sys
paragraphs = []
topics = [
    ("abyssal plains", "sediment transport", "turbidity currents", "continental rise"),
    ("hydrothermal vents", "chemosynthesis", "sulfide chimneys", "mid-ocean ridge"),
    ("thermohaline circulation", "deep water formation", "salinity gradients", "heat transport"),
    ("carbonate compensation", "pelagic ooze", "calcite dissolution", "bathymetry"),
]
for i in range(1, 53):
    t = topics[(i - 1) % len(topics)]
    paragraphs.append(
        f"Section {i}: Marine surveys of {t[0]} show how {t[1]} interacts with {t[2]} across the {t[3]}. "
        f"Autonomous gliders recorded pressure, conductivity, and temperature profiles at station {100 + i}, "
        f"noting steady seasonal stratification and measurable bottom-boundary mixing over 48-hour cycles."
    )
body = "\n".join(paragraphs)
prompt = (
    "Read the technical notes below and answer in two sentences: "
    "which station number corresponds to Section 37, and what four processes are mentioned in Section 1?\n\n"
    + body
)
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump([{"role": "user", "content": prompt}], f)
PYEOF
"$ADB" push "$P2K_LOCAL" "$PHONE_DIR/p2k_prompt.json" >/dev/null

battery_temp_c() {
  local raw
  raw="$("$ADB" shell "dumpsys battery" 2>/dev/null | awk '
    /^[[:space:]]*temperature:[[:space:]]*-?[0-9]+/ {
      val = $2; gsub(/[^0-9-]/, "", val);
      if (val != "") { print val; exit }
    }' || true)"
  if [ -z "$raw" ]; then
    raw="$("$ADB" shell "cat /sys/class/power_supply/battery/temp 2>/dev/null" 2>/dev/null | tr -dc '0-9-' | head -c 10 || true)"
  fi
  if [ -n "$raw" ]; then
    awk -v t="$raw" 'BEGIN {
      v = t + 0;
      if (v > 2000 || v < -2000) v = v / 1000.0; else v = v / 10.0;
      if (v >= -20.0 && v <= 120.0) printf "%.1f", v; else print "na";
    }'
  else
    echo "na"
  fi
}

arm_env() {
  case "$1" in
    base)         echo "TF_VK_FUSE_ROT=0 TF_VK_FUSE_MOE=0 TF_VK_TIMELINE_STEP=0" ;;
    fuse_rot)     echo "TF_VK_FUSE_ROT=1 TF_VK_FUSE_MOE=0 TF_VK_TIMELINE_STEP=0" ;;
    fuse_moe)     echo "TF_VK_FUSE_ROT=0 TF_VK_FUSE_MOE=1 TF_VK_FUSE_MOE_MIN_UNIQ=$FUSE_MOE_MIN_UNIQ TF_VK_TIMELINE_STEP=0" ;;
    fuse_rot_moe) echo "TF_VK_FUSE_ROT=1 TF_VK_FUSE_MOE=1 TF_VK_FUSE_MOE_MIN_UNIQ=$FUSE_MOE_MIN_UNIQ TF_VK_TIMELINE_STEP=0" ;;
    timeline)     echo "TF_VK_FUSE_ROT=0 TF_VK_FUSE_MOE=0 TF_VK_TIMELINE_STEP=1 TF_VK_TIMELINE_LAYERS=$TIMELINE_LAYERS" ;;
    fuse_all)     echo "TF_VK_FUSE_ALL=1 TF_VK_FUSE_MOE_MIN_UNIQ=$FUSE_MOE_MIN_UNIQ TF_VK_TIMELINE_LAYERS=$TIMELINE_LAYERS" ;;
    *)            echo "ERROR: unknown arm '$1'" >&2; exit 2 ;;
  esac
}

declare -A BASE_SHA
MISMATCHES=0
FIRST_RUN=1

run_case() {
  local arm="$1"
  local wl="$2"
  local reasoning max_tok max_ctx prefill_chunk prompt_mode prompt_arg
  case "$wl" in
    short_answer)  reasoning="off";  max_tok=128; max_ctx=2048; prefill_chunk=0;   prompt_mode="inline"; prompt_arg="$SHORT_JSON" ;;
    thinking_high) reasoning="high"; max_tok=512; max_ctx=4096; prefill_chunk=0;   prompt_mode="inline"; prompt_arg="$THINK_JSON" ;;
    p2k_reading)   reasoning="off";  max_tok=32;  max_ctx=4096; prefill_chunk=512; prompt_mode="file";   prompt_arg="$PHONE_DIR/p2k_prompt.json" ;;
    *) echo "ERROR: unknown workload '$wl'" >&2; exit 2 ;;
  esac

  if [ "$FIRST_RUN" = "0" ] && [ "$COOLDOWN_S" -gt 0 ]; then
    sleep "$COOLDOWN_S"
  fi
  FIRST_RUN=0

  local log_file="$OUT_DIR/${wl}_${arm}.log"
  local aenv
  aenv="$(arm_env "$arm")"
  local env_str="LD_LIBRARY_PATH='$PHONE_DIR' TF_VK_PIPELINE_CACHE_DIR='$PHONE_DIR/pipe_cache'"
  env_str="$env_str TF_VK_HEAT_FILE='$PHONE_DIR/heat_${wl}_${arm}.bin'"
  env_str="$env_str TF_VK_KERNEL_PROF=0 TF_VK_STEP_TIMING=1 TF_VK_LOGITS_SHA=1"
  env_str="$env_str TF_VK_REASONING_EFFORT='$reasoning' TF_VK_CHAT_MAX_TOKENS='$max_tok' TF_VK_MAX_CTX='$max_ctx' $aenv"
  if [ -n "$TS_PACK" ]; then
    env_str="$env_str TF_VK_TS_PACK='$TS_PACK'"
  fi
  if [ -n "$CACHE_MB" ]; then
    env_str="$env_str TF_VK_CACHE_MB='$CACHE_MB'"
  fi
  if [ "$prefill_chunk" != "0" ]; then
    env_str="$env_str TF_VK_PREFILL_CHUNK='$prefill_chunk' TF_VK_PREFILL_MB=1"
  fi

  local temp0 temp1 run_rc=0
  temp0="$(battery_temp_c)"
  if [ "$prompt_mode" = "file" ]; then
    "$ADB" shell "$env_str '$PHONE_DIR/fold8-vk-chat' '$MODEL_DIR' \"\$(cat '$prompt_arg')\"" >"$log_file" 2>&1 || run_rc=$?
  else
    "$ADB" shell "$env_str '$PHONE_DIR/fold8-vk-chat' '$MODEL_DIR' '$prompt_arg'" >"$log_file" 2>&1 || run_rc=$?
  fi
  temp1="$(battery_temp_c)"

  local parsed
  parsed="$(python3 - "$log_file" <<'PYEOF'
import re, sys
txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
def grab(pat, default="na"):
    m = re.search(pat, txt)
    return m.group(1) if m else default
m_f = re.search(r"VK_FUSION fuse_rot=(\d+) fuse_moe=(\d+) fuse_moe_min=(\d+) timeline_step=(\d+) timeline_layers=(\d+) has_timeline=(\d+)", txt)
fusion_tag = f"r{m_f.group(1)}m{m_f.group(2)}t{m_f.group(4)}ht{m_f.group(6)}" if m_f else "off"
print("|".join([
    grab(r"VK_CHAT_PROFILE[^\n]*prefill_tps=([0-9.]+)"),
    grab(r"VK_CHAT_PROFILE[^\n]*prefill_ms=([0-9]+)"),
    grab(r"VK_CHAT_DONE[^\n]*\(([0-9.]+) tok/s\)"),
    grab(r"VK_CHAT_DONE[^\n]*generated=([0-9]+)"),
    grab(r"VK_DECODE_COUNTS[^\n]*ms_per_step=([0-9.]+)"),
    grab(r"VK_DECODE_COUNTS[^\n]*submits_per_step=([0-9.]+)"),
    grab(r"VK_DECODE_COUNTS[^\n]*disp_per_step=([0-9.]+)"),
    grab(r"VK_DECODE_COUNTS[^\n]*bar_per_step=([0-9.]+)"),
    grab(r"VK_CHAT_DONE[^\n]*logits_sha=([0-9a-f]+)"),
    grab(r"VK_CHAT_DONE[^\n]*misses=([0-9]+)"),
    fusion_tag,
]))
PYEOF
)"
  IFS='|' read -r pre_tps pre_ms dec_tps gen_n ms_step sub_step disp_step bar_step sha misses fusion_tag <<<"$parsed"

  local status="BASE"
  if [ "$run_rc" -ne 0 ] || [ "$sha" = "na" ]; then
    status="RUN_FAIL(rc=$run_rc)"
    MISMATCHES=$((MISMATCHES + 1))
  elif [ "$arm" = "base" ]; then
    BASE_SHA["$wl"]="$sha"
  elif [ -n "${BASE_SHA[$wl]:-}" ]; then
    if [ "$sha" = "${BASE_SHA[$wl]}" ]; then
      status="OK"
    else
      status="MISMATCH"
      MISMATCHES=$((MISMATCHES + 1))
    fi
  else
    status="NO_BASE"
  fi

  echo "AB_SUMMARY workload=$wl arm=$arm fusion=$fusion_tag prefill_tps=$pre_tps prefill_ms=$pre_ms decode_tps=$dec_tps generated=$gen_n ms_per_step=$ms_step submits_per_step=$sub_step disp_per_step=$disp_step bar_per_step=$bar_step misses=$misses logits_sha=$sha bit_exact=$status temp_c=${temp0}->${temp1}"
}

echo "# T6 phone fusion A/B (MODEL_DIR=$MODEL_DIR TS_PACK=${TS_PACK:-none} ARMS='$ARMS' OUT_DIR=$OUT_DIR)"
for wl in $WORKLOADS; do
  for arm in $ARMS; do
    run_case "$arm" "$wl"
  done
done
echo "# Logs saved in $OUT_DIR (mismatches=$MISMATCHES)"
if [ "$MISMATCHES" -gt 0 ]; then
  echo "ERROR: $MISMATCHES arm(s) failed bit-exact logits_sha check!" >&2
  exit 1
fi
