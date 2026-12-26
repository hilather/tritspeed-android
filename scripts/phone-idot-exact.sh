#!/usr/bin/env bash
# Interleaved & cooled S26 phone benchmark and per-family 0-bit-exactness gate for Sinkguard:
#   - Compares 5 core arms (per-family bisection so the first failing family shows up immediately):
#       base       : unbatched exact reference (TF_VK_GPU_PREFILL_BATCH=0, TF_VK_PREFILL_MB=1)
#       exact_r2   : PR 77 exact batched default (TF_VK_GPU_PREFILL_BATCH=1, TF_VK_P953_SN64_MB=2)
#       exact_body : Round 2 dense body only (TF_VK_PREFILL_EXACT_M16=body: 2r x 8m A2 + 4r x 4m R2 A4/sh_down)
#       exact_moe  : Round 2 MoE only        (TF_VK_PREFILL_EXACT_M16=moe:  BM<=8 256t SLM-X + baseline sc_proj)
#       exact_all  : Round 2 body + MoE      (TF_VK_PREFILL_EXACT_M16=1)
#     Optional (INCLUDE_B3=1, default 0 to stay < 25 min):
#       b3_old, only_idot, only_coop, only_coop_no_qsa
#   - Runs BOTH:
#       1) p863 : 863-token-class prompt (default ROUNDS_863=2 mirrored ABBA rounds -> 10 runs, ~6.5 min)
#       2) p4k  : ~4k-token technical document (default ROUNDS_4K=1 interleaved round -> 5 runs, ~11 min)
#     Total budgeted runtime on S26: ~17-19 minutes (< 25 min cap) with inter-run cooling & MemAvailable guard.
#   - Records TF_VK_LOGITS_SHA=1, read (prefill) tok/s, answer (decode) tok/s, and VK_PREFILL_PROF
#     stage timings (a1..a5, b_io, b_gpu_wait, c_moe) on every run.
#   - Gate: PASS (exit 0) ONLY if every exact_body, exact_moe, and exact_all run succeeds AND matches
#     base's logits_sha on BOTH p863 and p4k! Reports FIRST_FAILING_FAMILY if any family diverges.
#
# Usage:
#   MODEL_DIR=/sdcard/Android/data/io.hilather.tritspeed/files/Qwen4-35B-A3B-Heretic-NVFP4 \
#     BODY_TS=/data/local/tmp/body_ts.bin \
#     TS_PACK=/data/local/tmp/experts_sg.bin \
#     [ROUNDS_863=2] [ROUNDS_4K=1] [COOLDOWN_863_S=20] [COOLDOWN_4K_S=35] \
#     [MAX_TEMP_C=36] [MIN_MEM_MB=1024] [SKIP_BUILD=0] [INCLUDE_B3=0] \
#     bash scripts/phone-idot-exact.sh
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
ADB="${ADB:-adb}"
PHONE_DIR="${PHONE_DIR:-/data/local/tmp/tritspeed-idot-exact}"
ROUNDS_863="${ROUNDS_863:-2}"
ROUNDS_4K="${ROUNDS_4K:-1}"
COOLDOWN_863_S="${COOLDOWN_863_S:-20}"
COOLDOWN_4K_S="${COOLDOWN_4K_S:-35}"
MAX_TEMP_C="${MAX_TEMP_C:-36}"
MAX_WAIT_COOL_S="${MAX_WAIT_COOL_S:-90}"
MIN_MEM_MB="${MIN_MEM_MB:-1024}"
SKIP_BUILD="${SKIP_BUILD:-0}"
CACHE_MB="${CACHE_MB:-5000}"
MTP="${MTP:-1}"
MAX_TOKENS="${MAX_TOKENS:-64}"
PREFILL_CHUNK="${PREFILL_CHUNK:-512}"
MAX_CTX_863="${MAX_CTX_863:-2048}"
MAX_CTX_4K="${MAX_CTX_4K:-6144}"
ROUTER_OVERRIDE="${ROUTER_OVERRIDE:-}"
LORA_FILE="${LORA_FILE:-}"
PROMPT_863_JSON="${PROMPT_863_JSON:-}"
PROMPT_4K_JSON="${PROMPT_4K_JSON:-}"
INCLUDE_B3="${INCLUDE_B3:-0}"
INCLUDE_COOP_NO_QSA="${INCLUDE_COOP_NO_QSA:-0}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${OUT_DIR:-$ROOT/.phone-idot-exact-$STAMP}"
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
    /sdcard/Android/data/io.hilather.tritspeed/files/Qwen4-35B-A3B-Heretic-NVFP4 \
    /sdcard/tritspeed/qwen4-35b-a3b \
    /data/local/tmp/qwen4-35b-a3b \
    /sdcard/Download/qwen4-35b-a3b; do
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
  for cand in \
    /data/local/tmp/experts_sg.bin \
    "$MODEL_DIR/experts_ts.bin" \
    /data/local/tmp/experts_ts_sinkguard.bin \
    /data/local/tmp/experts_ts.bin; do
    if "$ADB" shell "[ -f '$cand' ]" 2>/dev/null; then
      TS_PACK="$cand"
      break
    fi
  done
fi
if [ -z "$TS_PACK" ]; then
  echo "ERROR: Set TS_PACK to the Sinkguard experts_sg.bin / experts_ts.bin on the phone." >&2
  exit 1
fi

if [ -z "$ROUTER_OVERRIDE" ]; then
  for cand in /data/local/tmp/router_sg.safetensors "$MODEL_DIR/router_sg.safetensors"; do
    if "$ADB" shell "[ -f '$cand' ]" 2>/dev/null; then
      ROUTER_OVERRIDE="$cand"
      break
    fi
  done
fi
if [ -z "$LORA_FILE" ]; then
  for cand in /data/local/tmp/lora_sg.safetensors "$MODEL_DIR/lora_sg.safetensors"; do
    if "$ADB" shell "[ -f '$cand' ]" 2>/dev/null; then
      LORA_FILE="$cand"
      break
    fi
  done
fi

BODY_TS="${BODY_TS:-}"
if [ -z "$BODY_TS" ]; then
  for cand in /data/local/tmp/body_ts.bin "$MODEL_DIR/body_ts.bin"; do
    if "$ADB" shell "[ -f '$cand' ]" 2>/dev/null; then
      BODY_TS="$cand"
      break
    fi
  done
fi
if [ -z "$BODY_TS" ]; then
  echo "ERROR: Set BODY_TS to the P953 ternary body file on the phone (e.g. /data/local/tmp/body_ts.bin)." >&2
  exit 1
fi

PROMPT_863_LOCAL="$OUT_DIR/prompt_863.json"
PROMPT_4K_LOCAL="$OUT_DIR/prompt_4k.json"
if [ -n "$PROMPT_863_JSON" ] && [ -f "$PROMPT_863_JSON" ]; then
  cp "$PROMPT_863_JSON" "$PROMPT_863_LOCAL"
else
  # Identical 13-section synthetic prompt (~863 Qwen4 tokens) used in PR 77 / Round 1.
  python3 - "$PROMPT_863_LOCAL" <<'PYEOF'
import json, sys
topics = [
    ("abyssal plains", "sediment transport", "turbidity currents", "continental rise"),
    ("hydrothermal vents", "chemosynthesis", "sulfide chimneys", "mid-ocean ridge"),
    ("thermohaline circulation", "deep water formation", "salinity gradients", "heat transport"),
    ("carbonate compensation", "pelagic ooze", "calcite dissolution", "bathymetry"),
]
paragraphs = []
for i in range(1, 14):
    t = topics[(i - 1) % len(topics)]
    paragraphs.append(
        f"Section {i}: Marine surveys of {t[0]} show how {t[1]} interacts with {t[2]} across the {t[3]}. "
        f"Autonomous gliders recorded pressure, conductivity, and temperature profiles at station {100 + i}, "
        f"noting steady seasonal stratification and measurable bottom-boundary mixing over 48-hour cycles."
    )
prompt = (
    "Read the technical notes below and state in one sentence which station number corresponds to Section 9.\n\n"
    + "\n".join(paragraphs)
)
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump([{"role": "user", "content": prompt}], f)
PYEOF
fi

if [ -n "$PROMPT_4K_JSON" ] && [ -f "$PROMPT_4K_JSON" ]; then
  cp "$PROMPT_4K_JSON" "$PROMPT_4K_LOCAL"
else
  # 62-section synthetic technical document (~4,050 Qwen4 tokens, exercises 8x512 chunks + QSA >2049 switch).
  python3 - "$PROMPT_4K_LOCAL" <<'PYEOF'
import json, sys
topics = [
    ("abyssal plains", "sediment transport", "turbidity currents", "continental rise"),
    ("hydrothermal vents", "chemosynthesis", "sulfide chimneys", "mid-ocean ridge"),
    ("thermohaline circulation", "deep water formation", "salinity gradients", "heat transport"),
    ("carbonate compensation", "pelagic ooze", "calcite dissolution", "bathymetry"),
    ("upwelling zones", "nutrient entrainment", "Ekman transport", "eastern boundary currents"),
    ("mesoscale eddies", "baroclinic instability", "geostrophic balance", "western intensification"),
]
paragraphs = []
for i in range(1, 63):
    t = topics[(i - 1) % len(topics)]
    paragraphs.append(
        f"Section {i}: Marine surveys of {t[0]} show how {t[1]} interacts with {t[2]} across the {t[3]}. "
        f"Autonomous gliders recorded pressure, conductivity, dissolved oxygen, and temperature profiles at station {200 + i}, "
        f"noting steady seasonal stratification and measurable bottom-boundary mixing over 48-hour cycles."
    )
prompt = (
    "Read the technical survey document below and state in one sentence which station number corresponds to Section 47.\n\n"
    + "\n".join(paragraphs)
)
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump([{"role": "user", "content": prompt}], f)
PYEOF
fi

"$ADB" push "$PROMPT_863_LOCAL" "$PHONE_DIR/prompt_863.json" >/dev/null
"$ADB" push "$PROMPT_4K_LOCAL" "$PHONE_DIR/prompt_4k.json" >/dev/null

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

mem_avail_mb() {
  "$ADB" shell "awk '/^MemAvailable:/ {printf \"%d\", \$2/1024}' /proc/meminfo" 2>/dev/null | tr -dc '0-9' || echo "0"
}

cool_wait() {
  local base_s="$1"
  if [ "$base_s" -gt 0 ]; then
    sleep "$base_s"
  fi
  local waited=0
  while [ "$waited" -lt "$MAX_WAIT_COOL_S" ]; do
    local tc
    tc="$(battery_temp_c)"
    if [ "$tc" = "na" ]; then
      break
    fi
    local hot
    hot="$(awk -v cur="$tc" -v lim="$MAX_TEMP_C" 'BEGIN { print (cur + 0 > lim + 0) ? 1 : 0 }')"
    if [ "$hot" = "0" ]; then
      break
    fi
    sleep 10
    waited=$((waited + 10))
  done
}

arm_env() {
  case "$1" in
    base)
      echo "TF_VK_GPU_PREFILL_BATCH=0 TF_VK_PREFILL_MB=1 TF_VK_P953_SN64_MB=0 TF_VK_PREFILL_MOE_IDOT=0 TF_VK_COOP_BODY=0 TF_VK_QSA_COOP_ATTN=0 TF_VK_PREFILL_EXACT_M16=0" ;;
    exact_r2)
      echo "TF_VK_GPU_PREFILL_BATCH=1 TF_VK_P953_SN64_MB=2 TF_VK_PREFILL_MOE_IDOT=0 TF_VK_COOP_BODY=0 TF_VK_QSA_COOP_ATTN=0 TF_VK_PREFILL_EXACT_M16=0" ;;
    exact_body)
      echo "TF_VK_GPU_PREFILL_BATCH=1 TF_VK_P953_SN64_MB=2 TF_VK_PREFILL_MOE_IDOT=0 TF_VK_COOP_BODY=0 TF_VK_QSA_COOP_ATTN=0 TF_VK_PREFILL_EXACT_M16=body" ;;
    exact_moe)
      echo "TF_VK_GPU_PREFILL_BATCH=1 TF_VK_P953_SN64_MB=2 TF_VK_PREFILL_MOE_IDOT=0 TF_VK_COOP_BODY=0 TF_VK_QSA_COOP_ATTN=0 TF_VK_PREFILL_EXACT_M16=moe" ;;
    exact_all)
      echo "TF_VK_GPU_PREFILL_BATCH=1 TF_VK_P953_SN64_MB=2 TF_VK_PREFILL_MOE_IDOT=0 TF_VK_COOP_BODY=0 TF_VK_QSA_COOP_ATTN=0 TF_VK_PREFILL_EXACT_M16=1" ;;
    b3_old)
      echo "TF_VK_GPU_PREFILL_BATCH=1 TF_VK_P953_SN64_MB=2 TF_VK_PREFILL_MOE_IDOT=1 TF_VK_COOP_BODY=1 TF_VK_PREFILL_EXACT_M16=0" ;;
    only_idot)
      echo "TF_VK_GPU_PREFILL_BATCH=1 TF_VK_P953_SN64_MB=2 TF_VK_PREFILL_MOE_IDOT=1 TF_VK_COOP_BODY=0 TF_VK_QSA_COOP_ATTN=0 TF_VK_PREFILL_EXACT_M16=0" ;;
    only_coop)
      echo "TF_VK_GPU_PREFILL_BATCH=1 TF_VK_P953_SN64_MB=2 TF_VK_PREFILL_MOE_IDOT=0 TF_VK_COOP_BODY=1 TF_VK_PREFILL_EXACT_M16=0" ;;
    only_coop_no_qsa)
      echo "TF_VK_GPU_PREFILL_BATCH=1 TF_VK_P953_SN64_MB=2 TF_VK_PREFILL_MOE_IDOT=0 TF_VK_COOP_BODY=1 TF_VK_QSA_COOP_ATTN=0 TF_VK_PREFILL_EXACT_M16=0" ;;
    *)
      echo "ERROR: unknown arm '$1'" >&2; exit 2 ;;
  esac
}

RESULTS_TSV="$OUT_DIR/results.tsv"
printf "prompt\tround\tarm\tprefill_tok\tprefill_tps\tprefill_ms\ta1_ms\ta2_ms\ta3_ms\tqsa_ms\ta4_ms\ta5_ms\tb_io_ms\tb_gw_ms\tc_moe_ms\tdecode_tps\tlogits_sha\tgate\ttemp_c\tmem_mb\trc\n" >"$RESULTS_TSV"

BASE_SHA_863=""
BASE_SHA_4K=""
FAILURES=0
FIRST_FAILING_FAMILY=""
FIRST_RUN=1

record_family_fail() {
  local fam="$1"
  FAILURES=$((FAILURES + 1))
  if [ -z "$FIRST_FAILING_FAMILY" ]; then
    FIRST_FAILING_FAMILY="$fam"
  fi
}

run_arm() {
  local ptag="$1"
  local round="$2"
  local arm="$3"
  local prompt_phone="$4"
  local max_ctx="$5"
  local cooldown_s="$6"

  if [ "$FIRST_RUN" = "0" ]; then
    cool_wait "$cooldown_s"
  fi
  FIRST_RUN=0

  local mem_mb
  mem_mb="$(mem_avail_mb)"
  if [ -z "$mem_mb" ] || [ "$mem_mb" -lt "$MIN_MEM_MB" ]; then
    echo "ERROR: Phone MemAvailable=${mem_mb:-0} MiB < MIN_MEM_MB=${MIN_MEM_MB} MiB before ${ptag} r${round} ${arm}; aborting safely." >&2
    exit 3
  fi

  local log_file="$OUT_DIR/${ptag}_r${round}_${arm}.log"
  local aenv
  aenv="$(arm_env "$arm")"
  local env_str="LD_LIBRARY_PATH='$PHONE_DIR' TF_VK_PIPELINE_CACHE_DIR='$PHONE_DIR/pipe_cache'"
  env_str="$env_str TF_VK_HEAT_FILE='$PHONE_DIR/heat_${ptag}_r${round}_${arm}.bin'"
  env_str="$env_str TF_VK_PREFILL_MOE_MB=1 TF_VK_MTP='$MTP' TF_VK_GDN_CHUNK=16 TF_VK_PF_AUTO=1"
  env_str="$env_str TF_VK_PROFILE=1 TF_VK_LOGITS_SHA=1"
  env_str="$env_str TF_VK_PREFILL_CHUNK='$PREFILL_CHUNK' TF_VK_MAX_CTX='$max_ctx'"
  env_str="$env_str TF_VK_REASONING_EFFORT=off TF_VK_CHAT_MAX_TOKENS='$MAX_TOKENS'"
  env_str="$env_str TF_VK_TERNARY_BODY='$BODY_TS' TF_VK_TS_PACK='$TS_PACK' $aenv"
  if [ -n "$ROUTER_OVERRIDE" ]; then
    env_str="$env_str TF_VK_ROUTER_OVERRIDE='$ROUTER_OVERRIDE'"
  fi
  if [ -n "$LORA_FILE" ]; then
    env_str="$env_str TF_VK_LORA='$LORA_FILE'"
  fi
  if [ -n "$CACHE_MB" ]; then
    env_str="$env_str TF_VK_CACHE_MB='$CACHE_MB'"
  fi

  local temp0 temp1 run_rc=0
  temp0="$(battery_temp_c)"
  "$ADB" shell "$env_str '$PHONE_DIR/fold8-vk-chat' '$MODEL_DIR' \"\$(cat '$prompt_phone')\"" >"$log_file" 2>&1 || run_rc=$?
  temp1="$(battery_temp_c)"

  local parsed
  parsed="$(python3 - "$log_file" <<'PYEOF'
import re, sys
txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
def grab(pat, default="na"):
    m = re.search(pat, txt)
    return m.group(1) if m else default
def sum_prof(key):
    vals = [int(x) for x in re.findall(rf"VK_PREFILL_PROF[^\n]*{key}=(\d+)ms", txt)]
    return str(sum(vals)) if vals else "na"
print("|".join([
    grab(r"VK_CHAT_PROFILE[^\n]*prefill_tokens=([0-9]+)"),
    grab(r"VK_CHAT_PROFILE[^\n]*prefill_tps=([0-9.]+)"),
    grab(r"VK_CHAT_PROFILE[^\n]*prefill_ms=([0-9]+)"),
    sum_prof("a1_gpu"),
    sum_prof("a2_hmx"),
    sum_prof("a3_gpu"),
    sum_prof("qsa"),
    sum_prof("a4_hmx"),
    sum_prof("a5_gpu"),
    sum_prof("b_io"),
    sum_prof("b_gpu_wait"),
    sum_prof("c_moe"),
    grab(r"VK_CHAT_DONE[^\n]*\(([0-9.]+) tok/s\)"),
    grab(r"VK_CHAT_DONE[^\n]*logits_sha=([0-9a-f]+)"),
]))
PYEOF
)"
  IFS='|' read -r pre_tok pre_tps pre_ms a1_ms a2_ms a3_ms qsa_ms a4_ms a5_ms bio_ms bgw_ms cmoe_ms dec_tps sha <<<"$parsed"

  local base_ref=""
  if [ "$ptag" = "p863" ]; then
    base_ref="$BASE_SHA_863"
  else
    base_ref="$BASE_SHA_4K"
  fi

  local status="INFO"
  if [ "$run_rc" -ne 0 ] || [ "$sha" = "na" ]; then
    status="RUN_FAIL(rc=$run_rc)"
    case "$arm" in
      base|exact_body|exact_moe|exact_all) record_family_fail "${ptag}:${arm}(rc=${run_rc})" ;;
    esac
  elif [ "$arm" = "base" ]; then
    if [ -z "$base_ref" ]; then
      if [ "$ptag" = "p863" ]; then BASE_SHA_863="$sha"; else BASE_SHA_4K="$sha"; fi
      status="BASE"
    elif [ "$sha" = "$base_ref" ]; then
      status="BASE_OK"
    else
      status="BASE_DRIFT"
      record_family_fail "${ptag}:base_drift"
    fi
  elif [ "$arm" = "exact_body" ] || [ "$arm" = "exact_moe" ] || [ "$arm" = "exact_all" ]; then
    if [ -n "$base_ref" ] && [ "$sha" = "$base_ref" ]; then
      status="EXACT_PASS"
    else
      status="EXACT_FAIL"
      record_family_fail "${ptag}:${arm}"
    fi
  elif [ "$arm" = "exact_r2" ]; then
    if [ -n "$base_ref" ] && [ "$sha" = "$base_ref" ]; then
      status="EXACT_R2_OK"
    else
      status="EXACT_R2_DIFF"
    fi
  else
    if [ -n "$base_ref" ] && [ "$sha" = "$base_ref" ]; then
      status="UNEXPECTED_MATCH"
    else
      status="NONEXACT_EXPECTED"
    fi
  fi

  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s->%s\t%s\t%s\n" \
    "$ptag" "$round" "$arm" "$pre_tok" "$pre_tps" "$pre_ms" \
    "$a1_ms" "$a2_ms" "$a3_ms" "$qsa_ms" "$a4_ms" "$a5_ms" "$bio_ms" "$bgw_ms" "$cmoe_ms" \
    "$dec_tps" "$sha" "$status" "$temp0" "$temp1" "$mem_mb" "$run_rc" >>"$RESULTS_TSV"

  echo "RUN prompt=$ptag round=$round arm=$arm tok=$pre_tok read_tps=$pre_tps answer_tps=$dec_tps a2=${a2_ms}ms a4=${a4_ms}ms qsa=${qsa_ms}ms b_gw=${bgw_ms}ms c_moe=${cmoe_ms}ms sha=$sha gate=$status temp=${temp0}->${temp1}C mem=${mem_mb}MB"
}

ARMS_FWD="base exact_r2 exact_body exact_moe exact_all"
ARMS_REV="exact_all exact_moe exact_body exact_r2 base"
if [ "$INCLUDE_B3" = "1" ]; then
  if [ "$INCLUDE_COOP_NO_QSA" = "1" ]; then
    ARMS_FWD="$ARMS_FWD only_idot only_coop only_coop_no_qsa b3_old"
    ARMS_REV="b3_old only_coop_no_qsa only_coop only_idot $ARMS_REV"
  else
    ARMS_FWD="$ARMS_FWD only_idot only_coop b3_old"
    ARMS_REV="b3_old only_coop only_idot $ARMS_REV"
  fi
fi

echo "# Exact Prefill Round 2 Per-Family Bisection & Benchmark (Sinkguard S26)"
echo "# MODEL_DIR=$MODEL_DIR BODY_TS=$BODY_TS TS_PACK=$TS_PACK"
echo "# ARMS_FWD=$ARMS_FWD"
echo "# ROUNDS_863=$ROUNDS_863 (cool=${COOLDOWN_863_S}s) ROUNDS_4K=$ROUNDS_4K (cool=${COOLDOWN_4K_S}s) MAX_TEMP_C=$MAX_TEMP_C OUT_DIR=$OUT_DIR"

for r in $(seq 1 "$ROUNDS_863"); do
  if [ $((r % 2)) -eq 1 ]; then ORDER="$ARMS_FWD"; else ORDER="$ARMS_REV"; fi
  for arm in $ORDER; do
    run_arm "p863" "$r" "$arm" "$PHONE_DIR/prompt_863.json" "$MAX_CTX_863" "$COOLDOWN_863_S"
  done
done

for r in $(seq 1 "$ROUNDS_4K"); do
  if [ $((r % 2)) -eq 1 ]; then ORDER="$ARMS_FWD"; else ORDER="$ARMS_REV"; fi
  for arm in $ORDER; do
    run_arm "p4k" "$r" "$arm" "$PHONE_DIR/prompt_4k.json" "$MAX_CTX_4K" "$COOLDOWN_4K_S"
  done
done

echo ""
echo "# Summary ($RESULTS_TSV)"
python3 - "$RESULTS_TSV" <<'PYEOF'
import csv, statistics, sys
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8"), delimiter="\t"))
for ptag in ("p863", "p4k"):
    prows = [r for r in rows if r["prompt"] == ptag]
    if not prows:
        continue
    by_arm = {}
    for r in prows:
        by_arm.setdefault(r["arm"], []).append(r)
    def mean_num(rs, key):
        vals = [float(r[key]) for r in rs if r[key] not in ("na", "")]
        return statistics.mean(vals) if vals else float("nan")
    base_tps = mean_num(by_arm.get("base", []), "prefill_tps")
    r2_tps = mean_num(by_arm.get("exact_r2", []), "prefill_tps")
    base_shas = {r["logits_sha"] for r in by_arm.get("base", []) if r["logits_sha"] != "na"}
    print(f"\n=== Prompt: {ptag} (base_sha={','.join(sorted(base_shas)) or 'na'}) ===")
    print(f"{'Arm':<18} {'Runs':>4} {'Read tok/s':>11} {'vs Base':>8} {'vs R2':>7} {'Ans tok/s':>10} {'A2+A4 ms':>9} {'b_gw ms':>8} {'c_moe ms':>9} {'Exact?':<7} {'logits_sha'}")
    for arm in ("base", "exact_r2", "exact_body", "exact_moe", "exact_all", "only_idot", "only_coop", "only_coop_no_qsa", "b3_old"):
        rs = by_arm.get(arm, [])
        if not rs:
            continue
        rtps = mean_num(rs, "prefill_tps")
        atps = mean_num(rs, "decode_tps")
        a24 = mean_num(rs, "a2_ms") + mean_num(rs, "a4_ms")
        bgw = mean_num(rs, "b_gw_ms")
        cmoe = mean_num(rs, "c_moe_ms")
        spd = (rtps / base_tps) if (base_tps > 0 and rtps == rtps) else float("nan")
        spdr2 = (rtps / r2_tps) if (r2_tps > 0 and rtps == rtps) else float("nan")
        shas = sorted({r["logits_sha"] for r in rs})
        exact = "YES" if (base_shas and set(shas) == base_shas) else "NO"
        print(f"{arm:<18} {len(rs):>4} {rtps:>11.2f} {spd:>7.2f}x {spdr2:>6.2f}x {atps:>10.2f} {a24:>9.0f} {bgw:>8.0f} {cmoe:>9.0f} {exact:<7} {','.join(shas)}")
PYEOF

echo ""
echo "# Logs saved in $OUT_DIR (base_sha_863=${BASE_SHA_863:-na} base_sha_4k=${BASE_SHA_4K:-na} failures=$FAILURES first_failing_family=${FIRST_FAILING_FAMILY:-none})"
if [ -z "$BASE_SHA_863" ] || [ "$FAILURES" -gt 0 ]; then
  echo "FAIL: per-family 0-bit-exact logits_sha gate failed (FIRST_FAILING_FAMILY=${FIRST_FAILING_FAMILY:-missing_base})!" >&2
  exit 1
fi
if [ "$ROUNDS_4K" -gt 0 ] && [ -z "$BASE_SHA_4K" ]; then
  echo "FAIL: missing 4k base logits_sha!" >&2
  exit 1
fi
echo "PASS: exact_body, exact_moe, and exact_all all match base logits_sha on all prompts (p863=${BASE_SHA_863}, p4k=${BASE_SHA_4K:-skipped})!"
