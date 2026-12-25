#!/usr/bin/env bash
# T6 Step 1: Per-kernel Vulkan GPU profile on Galaxy S26 over adb.
# Captures per-kernel ms, direct/indirect dispatches, barriers, and submits per decode step
# and per prefill chunk across short-prompt answer, thinking-high answer, and p2k reading.
#
# Usage:
#   MODEL_DIR=/sdcard/tritspeed/qwen4-35b-a3b [TS_PACK=/path/to/experts_ts.bin] \
#     [KPROF_MODE=1] [COOLDOWN_S=60] [SKIP_BUILD=0] bash scripts/phone-kernel-prof.sh
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
ADB="${ADB:-adb}"
PHONE_DIR="${PHONE_DIR:-/data/local/tmp/tritspeed-t6}"
KPROF_MODE="${KPROF_MODE:-1}"       # 1 = non-invasive timestamps, 2 = serialized isolated per-kernel timestamps
COOLDOWN_S="${COOLDOWN_S:-60}"
SKIP_BUILD="${SKIP_BUILD:-0}"
CACHE_MB="${CACHE_MB:-}"            # optional TF_VK_CACHE_MB override
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${OUT_DIR:-$ROOT/.phone-prof-$STAMP}"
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

# Auto-detect MODEL_DIR if not set.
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

# Generate deterministic public prompts (zero private eval text).
SHORT_JSON='[{"role":"user","content":"Give a concise three-sentence explanation of how volcanic islands form."}]'
THINK_JSON='[{"role":"user","content":"A train leaves City A at 60 km/h and another leaves City B 300 km away at 90 km/h toward City A. A bird flies back and forth between them at 120 km/h until they meet. How far does the bird fly? Show your steps clearly."}]'

# Build a deterministic ~2,048-token synthetic reading prompt and push it to the phone.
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

run_prof() {
  local name="$1"
  local reasoning="$2"
  local max_tok="$3"
  local max_ctx="$4"
  local prefill_chunk="$5"
  local prompt_mode="$6"
  local prompt_arg="$7"
  local log_file="$OUT_DIR/${name}.log"

  local env_str="LD_LIBRARY_PATH='$PHONE_DIR' TF_VK_PIPELINE_CACHE_DIR='$PHONE_DIR/pipe_cache'"
  env_str="$env_str TF_VK_HEAT_FILE='$PHONE_DIR/heat_prof_${name}.bin'"
  env_str="$env_str TF_VK_KERNEL_PROF='$KPROF_MODE' TF_VK_STEP_TIMING=1 TF_VK_PROFILE=1 TF_VK_LOGITS_SHA=1"
  env_str="$env_str TF_VK_REASONING_EFFORT='$reasoning' TF_VK_CHAT_MAX_TOKENS='$max_tok' TF_VK_MAX_CTX='$max_ctx'"
  env_str="$env_str TF_VK_FUSE_ROT=0 TF_VK_FUSE_MOE=0 TF_VK_TIMELINE_STEP=0"
  if [ -n "$TS_PACK" ]; then
    env_str="$env_str TF_VK_TS_PACK='$TS_PACK'"
  fi
  if [ -n "$CACHE_MB" ]; then
    env_str="$env_str TF_VK_CACHE_MB='$CACHE_MB'"
  fi
  if [ "$prefill_chunk" != "0" ]; then
    env_str="$env_str TF_VK_PREFILL_CHUNK='$prefill_chunk' TF_VK_PREFILL_MB=1"
  fi

  local temp0
  temp0="$(battery_temp_c)"
  if [ "$prompt_mode" = "file" ]; then
    "$ADB" shell "$env_str '$PHONE_DIR/fold8-vk-chat' '$MODEL_DIR' \"\$(cat '$prompt_arg')\"" >"$log_file" 2>&1
  else
    "$ADB" shell "$env_str '$PHONE_DIR/fold8-vk-chat' '$MODEL_DIR' '$prompt_arg'" >"$log_file" 2>&1
  fi
  local temp1
  temp1="$(battery_temp_c)"

  # Emit one summary line per measurement (prefill + decode) and top kernels.
  python3 - "$name" "$log_file" "$temp0" "$temp1" <<'PYEOF'
import re, sys
name, path, t0, t1 = sys.argv[1:]
txt = open(path, encoding="utf-8", errors="replace").read()

def grab(pat, default="na"):
    m = re.search(pat, txt)
    return m.group(1) if m else default

prefill_tps = grab(r"VK_CHAT_PROFILE[^\n]*prefill_tps=([0-9.]+)")
prefill_toks = grab(r"VK_CHAT_PROFILE[^\n]*prefill_tokens=([0-9]+)")
decode_tps = grab(r"VK_CHAT_DONE[^\n]*\(([0-9.]+) tok/s\)")
logits_sha = grab(r"VK_CHAT_DONE[^\n]*logits_sha=([0-9a-f]+)")
ms_per_step = grab(r"VK_DECODE_COUNTS[^\n]*ms_per_step=([0-9.]+)")
sub_per_step = grab(r"VK_DECODE_COUNTS[^\n]*submits_per_step=([0-9.]+)")
disp_per_step = grab(r"VK_DECODE_COUNTS[^\n]*disp_per_step=([0-9.]+)")
bar_per_step = grab(r"VK_DECODE_COUNTS[^\n]*bar_per_step=([0-9.]+)")

for tag in ("prefill", "decode"):
    sm = re.search(rf"VK_KPROF_SUMMARY tag={tag} ([^\n]+)", txt)
    kv = {}
    if sm:
        for tok in sm.group(1).split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[k] = v
    kernels = re.findall(
        rf"VK_KPROF_KERNEL tag={tag} pipe=(\d+) name=(\S+) disp=(\d+) ind=(\d+) disp_per_unit=([0-9.]+) total_ms=([0-9.]+) ms_per_unit=([0-9.]+) us_per_disp=([0-9.]+) pct=([0-9.]+)",
        txt,
    )
    top3 = ",".join(f"{k[1]}:{k[6]}ms({k[8]}%)" for k in kernels[:3]) if kernels else "none"
    extra = (
        f"prefill_tokens={prefill_toks} prefill_tps={prefill_tps}"
        if tag == "prefill"
        else f"decode_tps={decode_tps} wall_ms_per_step={ms_per_step} wall_submits_per_step={sub_per_step} wall_disp_per_step={disp_per_step} wall_bar_per_step={bar_per_step} logits_sha={logits_sha}"
    )
    print(
        f"PROF_SUMMARY workload={name} phase={tag} units={kv.get('units','na')} "
        f"submits_per_unit={kv.get('submits_per_unit','na')} disp_per_unit={kv.get('disp_per_unit','na')} "
        f"bar_per_unit={kv.get('bar_per_unit','na')} gpu_ms_per_unit={kv.get('kernel_ms_per_unit','na')} "
        f"span_ms_per_unit={kv.get('span_ms_per_unit','na')} temp_c={t0}->{t1} {extra} top3={top3}"
    )
    for k in kernels[:12]:
        print(
            f"  KPROF_TOP workload={name} phase={tag} name={k[1]} disp_per_unit={k[4]} ind={k[3]} "
            f"ms_per_unit={k[6]} us_per_disp={k[7]} pct={k[8]}%"
        )
PYEOF
}

echo "# T6 phone kernel profile (KPROF_MODE=$KPROF_MODE MODEL_DIR=$MODEL_DIR TS_PACK=${TS_PACK:-none} OUT_DIR=$OUT_DIR)"
run_prof "short_answer"  "off"  128 2048 0   "inline" "$SHORT_JSON"
if [ "$COOLDOWN_S" -gt 0 ]; then sleep "$COOLDOWN_S"; fi
run_prof "thinking_high" "high" 512 4096 0   "inline" "$THINK_JSON"
if [ "$COOLDOWN_S" -gt 0 ]; then sleep "$COOLDOWN_S"; fi
run_prof "p2k_reading"   "off"  32  4096 512 "file"   "$PHONE_DIR/p2k_prompt.json"
echo "# Logs saved in $OUT_DIR"
