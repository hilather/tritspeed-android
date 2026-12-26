#!/usr/bin/env bash
# Salvage Round 2: Interleaved S26 phone benchmark & 0-bit-exactness gate for P953 batched prefill.
#
# Interleaves 4 arms across ROUNDS (default 2 mirrored ABBA rounds to cancel thermal drift, < 25 min):
#   base             : unbatched reference (TF_VK_PREFILL_MB=1, TF_VK_P953_SN64_MB=0)
#   batch_exact_old  : Round 1 1r x 4m 64-lane exact (TF_VK_PREFILL_MB unset, TF_VK_P953_SN64_MB=1)
#   batch_exact_r2   : Round 2 4r x 4m 64-lane exact (TF_VK_PREFILL_MB unset, TF_VK_P953_SN64_MB=2)
#   batch_raw        : 32-lane raw batched (TF_VK_PREFILL_MB unset, TF_VK_P953_SN64_MB=0)
#
# Prints prefill_tps, VK_PREFILL_PROF, and logits_sha for every run, plus an interleaved summary.
# Passes (exit 0) ONLY if every batch_exact_r2 run succeeds and matches base's logits_sha!
#
# Usage:
#   MODEL_DIR=/sdcard/Android/data/io.hilather.tritspeed/files/Qwen4-35B-A3B-Heretic-NVFP4 \
#     BODY_TS=/data/local/tmp/body_ts.bin \
#     [TS_PACK=...] [ROUNDS=2] [COOLDOWN_S=35] [MIN_MEM_MB=1024] [SKIP_BUILD=0] \
#     bash scripts/phone-prefill-exact-r2.sh
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
ADB="${ADB:-adb}"
PHONE_DIR="${PHONE_DIR:-/data/local/tmp/tritspeed-pbe-r2}"
ROUNDS="${ROUNDS:-2}"
COOLDOWN_S="${COOLDOWN_S:-35}"
MIN_MEM_MB="${MIN_MEM_MB:-1024}"
SKIP_BUILD="${SKIP_BUILD:-0}"
CACHE_MB="${CACHE_MB:-}"
MAX_TOKENS="${MAX_TOKENS:-16}"
PREFILL_CHUNK="${PREFILL_CHUNK:-512}"
MAX_CTX="${MAX_CTX:-2048}"
PROMPT_JSON="${PROMPT_JSON:-}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${OUT_DIR:-$ROOT/.phone-prefill-exact-r2-$STAMP}"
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
  if "$ADB" shell "[ -f '$MODEL_DIR/experts_ts.bin' ]" 2>/dev/null; then
    TS_PACK="$MODEL_DIR/experts_ts.bin"
  fi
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

PROMPT_LOCAL="$OUT_DIR/p512_prompt.json"
if [ -n "$PROMPT_JSON" ] && [ -f "$PROMPT_JSON" ]; then
  cp "$PROMPT_JSON" "$PROMPT_LOCAL"
else
  # Identical 13-section synthetic prompt (863 Qwen4 tokens) used in round 1 bisect.
  python3 - "$PROMPT_LOCAL" <<'PYEOF'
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
"$ADB" push "$PROMPT_LOCAL" "$PHONE_DIR/p512_prompt.json" >/dev/null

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

arm_env() {
  case "$1" in
    base)             echo "TF_VK_PREFILL_MB=1 TF_VK_P953_SN64_MB=0" ;;
    batch_exact_old)  echo "TF_VK_P953_SN64_MB=1" ;;
    batch_exact_r2)   echo "TF_VK_P953_SN64_MB=2" ;;
    batch_raw)        echo "TF_VK_P953_SN64_MB=0" ;;
    *)                echo "ERROR: unknown arm '$1'" >&2; exit 2 ;;
  esac
}

RESULTS_TSV="$OUT_DIR/results.tsv"
printf "round\tarm\tprefill_tps\tprefill_ms\ta1_sum_ms\ta5_sum_ms\tdecode_tps\tlogits_sha\tsn64_tag\tbit_exact\ttemp_c\tmem_mb\trc\n" >"$RESULTS_TSV"

BASE_SHA=""
FAILURES=0
FIRST_RUN=1

run_arm() {
  local round="$1"
  local arm="$2"

  if [ "$FIRST_RUN" = "0" ] && [ "$COOLDOWN_S" -gt 0 ]; then
    sleep "$COOLDOWN_S"
  fi
  FIRST_RUN=0

  local mem_mb
  mem_mb="$(mem_avail_mb)"
  if [ -z "$mem_mb" ] || [ "$mem_mb" -lt "$MIN_MEM_MB" ]; then
    echo "ERROR: Phone MemAvailable=${mem_mb:-0} MiB < MIN_MEM_MB=${MIN_MEM_MB} MiB before round=${round} arm=${arm}; aborting safely." >&2
    exit 3
  fi

  local log_file="$OUT_DIR/r${round}_${arm}.log"
  local aenv
  aenv="$(arm_env "$arm")"
  local env_str="LD_LIBRARY_PATH='$PHONE_DIR' TF_VK_PIPELINE_CACHE_DIR='$PHONE_DIR/pipe_cache'"
  env_str="$env_str TF_VK_HEAT_FILE='$PHONE_DIR/heat_r${round}_${arm}.bin'"
  env_str="$env_str TF_VK_PROFILE=1 TF_VK_LOGITS_SHA=1"
  env_str="$env_str TF_VK_PREFILL_CHUNK='$PREFILL_CHUNK' TF_VK_MAX_CTX='$MAX_CTX'"
  env_str="$env_str TF_VK_REASONING_EFFORT=off TF_VK_CHAT_MAX_TOKENS='$MAX_TOKENS'"
  env_str="$env_str TF_VK_TERNARY_BODY='$BODY_TS' $aenv"
  if [ -n "$TS_PACK" ]; then
    env_str="$env_str TF_VK_TS_PACK='$TS_PACK'"
  fi
  if [ -n "$CACHE_MB" ]; then
    env_str="$env_str TF_VK_CACHE_MB='$CACHE_MB'"
  fi

  local temp0 temp1 run_rc=0
  temp0="$(battery_temp_c)"
  "$ADB" shell "$env_str '$PHONE_DIR/fold8-vk-chat' '$MODEL_DIR' \"\$(cat '$PHONE_DIR/p512_prompt.json')\"" >"$log_file" 2>&1 || run_rc=$?
  temp1="$(battery_temp_c)"

  local parsed
  parsed="$(python3 - "$log_file" <<'PYEOF'
import re, sys
txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
def grab(pat, default="na"):
    m = re.search(pat, txt)
    return m.group(1) if m else default
a1s = [int(x) for x in re.findall(r"VK_PREFILL_PROF[^\n]*a1_gpu=(\d+)ms", txt)]
a5s = [int(x) for x in re.findall(r"VK_PREFILL_PROF[^\n]*a5_gpu=(\d+)ms", txt)]
m_sn = re.search(r"VK_P953_SN64_MB on: mode=([a-z0-9]+)(?:[^\n]*sg64=(\d+))?", txt)
if m_sn:
    sn_tag = f"{m_sn.group(1)}_sg64={m_sn.group(2)}" if m_sn.group(2) is not None else m_sn.group(1)
elif "VK_P953_SN64_MB on:" in txt:
    sn_tag = "r1"
else:
    sn_tag = "off"
print("|".join([
    grab(r"VK_CHAT_PROFILE[^\n]*prefill_tps=([0-9.]+)"),
    grab(r"VK_CHAT_PROFILE[^\n]*prefill_ms=([0-9]+)"),
    str(sum(a1s)) if a1s else "na",
    str(sum(a5s)) if a5s else "na",
    grab(r"VK_CHAT_DONE[^\n]*\(([0-9.]+) tok/s\)"),
    grab(r"VK_CHAT_DONE[^\n]*logits_sha=([0-9a-f]+)"),
    sn_tag,
]))
PYEOF
)"
  IFS='|' read -r pre_tps pre_ms a1_ms a5_ms dec_tps sha sn_tag <<<"$parsed"

  local status="INFO"
  if [ "$run_rc" -ne 0 ] || [ "$sha" = "na" ]; then
    status="RUN_FAIL(rc=$run_rc)"
    if [ "$arm" = "base" ] || [ "$arm" = "batch_exact_r2" ]; then
      FAILURES=$((FAILURES + 1))
    fi
  elif [ "$arm" = "base" ]; then
    if [ -z "$BASE_SHA" ]; then
      BASE_SHA="$sha"
      status="BASE"
    elif [ "$sha" = "$BASE_SHA" ]; then
      status="BASE_OK"
    else
      status="BASE_DRIFT"
      FAILURES=$((FAILURES + 1))
    fi
  elif [ "$arm" = "batch_exact_r2" ]; then
    if [ -n "$BASE_SHA" ] && [ "$sha" = "$BASE_SHA" ] && [[ "$sn_tag" == r2* ]]; then
      status="EXACT_PASS"
    else
      status="EXACT_FAIL"
      FAILURES=$((FAILURES + 1))
    fi
  elif [ "$arm" = "batch_exact_old" ]; then
    if [ -n "$BASE_SHA" ] && [ "$sha" = "$BASE_SHA" ]; then
      status="EXACT_OLD_OK"
    else
      status="EXACT_OLD_DIFF"
    fi
  else
    if [ -n "$BASE_SHA" ] && [ "$sha" = "$BASE_SHA" ]; then
      status="RAW_MATCH"
    else
      status="RAW_DIFF_EXPECTED"
    fi
  fi

  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s->%s\t%s\t%s\n" \
    "$round" "$arm" "$pre_tps" "$pre_ms" "$a1_ms" "$a5_ms" "$dec_tps" "$sha" "$sn_tag" "$status" "$temp0" "$temp1" "$mem_mb" "$run_rc" >>"$RESULTS_TSV"

  echo "R2_RUN round=$round arm=$arm sn64=$sn_tag prefill_tps=$pre_tps prefill_ms=$pre_ms a1_ms=$a1_ms a5_ms=$a5_ms decode_tps=$dec_tps logits_sha=$sha bit_exact=$status temp_c=${temp0}->${temp1} mem_mb=$mem_mb"
  grep "VK_PREFILL_PROF " "$log_file" | sed "s/^/  [r${round} ${arm}] /" || true
}

echo "# P953 Prefill Exact R2 Interleaved Phone Gate"
echo "# MODEL_DIR=$MODEL_DIR BODY_TS=$BODY_TS TS_PACK=${TS_PACK:-none} ROUNDS=$ROUNDS COOLDOWN_S=$COOLDOWN_S MIN_MEM_MB=$MIN_MEM_MB OUT_DIR=$OUT_DIR"

for r in $(seq 1 "$ROUNDS"); do
  if [ $((r % 2)) -eq 1 ]; then
    ARM_ORDER="base batch_exact_old batch_exact_r2 batch_raw"
  else
    ARM_ORDER="batch_raw batch_exact_r2 batch_exact_old base"
  fi
  for arm in $ARM_ORDER; do
    run_arm "$r" "$arm"
  done
done

echo ""
echo "# Interleaved Summary ($RESULTS_TSV)"
python3 - "$RESULTS_TSV" <<'PYEOF'
import csv, statistics, sys
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8"), delimiter="\t"))
by_arm = {}
for r in rows:
    by_arm.setdefault(r["arm"], []).append(r)

def mean_num(rs, key):
    vals = [float(r[key]) for r in rs if r[key] not in ("na", "")]
    return statistics.mean(vals) if vals else float("nan")

base_tps = mean_num(by_arm.get("base", []), "prefill_tps")
print(f"{'Arm':<18} {'Runs':>4} {'Mean tok/s':>11} {'Speedup':>9} {'Mean A1 ms':>11} {'Mean A5 ms':>11} {'logits_sha (unique)':<22}")
for arm in ("base", "batch_exact_old", "batch_exact_r2", "batch_raw"):
    rs = by_arm.get(arm, [])
    if not rs:
        continue
    tps = mean_num(rs, "prefill_tps")
    a1 = mean_num(rs, "a1_sum_ms")
    a5 = mean_num(rs, "a5_sum_ms")
    spd = (tps / base_tps) if (base_tps > 0 and tps == tps) else float("nan")
    shas = ",".join(sorted({r["logits_sha"] for r in rs}))
    print(f"{arm:<18} {len(rs):>4} {tps:>11.2f} {spd:>8.2f}x {a1:>11.1f} {a5:>11.1f} {shas:<22}")
PYEOF

echo "# Logs saved in $OUT_DIR (base_sha=${BASE_SHA:-na} failures=$FAILURES)"
if [ -z "$BASE_SHA" ] || [ "$FAILURES" -gt 0 ]; then
  echo "FAIL: batch_exact_r2 did not pass 0-bit-exact logits_sha check against base!" >&2
  exit 1
fi
echo "PASS: batch_exact_r2 logits_sha == base ($BASE_SHA) across all $ROUNDS interleaved round(s)!"
