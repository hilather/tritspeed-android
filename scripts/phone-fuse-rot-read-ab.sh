#!/usr/bin/env bash
# Block 6: S26 cooled A/B benchmark + 1-second memory logger for reading-only fused H128 rot_mid.
#
# Measures:
#   1. short_answer  (decode-only check: verifies 0% answering regression + bit-exact logits_sha)
#   2. p2k_reading   (~2k prompt, 512-tok chunks: measures current-stack reading gain + bit-exactness)
#   3. p4800_reading (~4.8k prompt, 512-tok chunks, max_ctx=8192 + 1-second MemAvailable/VmRSS/KGSL log
#                     + lmkd/am_kill check to settle the Dec 21 4.8k SIGKILL)
#
# Usage (from tritspeed-android repo root):
#   MODEL_DIR=/data/local/tmp/qwen4-35b-a3b [TS_PACK=/path/to/experts_ts.bin] \
#     [BODY_PACK=/path/to/body_ts.bin] [LORA_PATH=/path/to/lora.bin] \
#     [ARMS="base fuse_256 fuse_128 base"] [WORKLOADS="short_answer p2k_reading p4800_reading"] \
#     [COOLDOWN_S=60] [TARGET_TEMP_C=35.0] [SKIP_BUILD=0] \
#     bash scripts/phone-fuse-rot-read-ab.sh
#
# Safety:
#   - Checks MemAvailable before starting.
#   - Never reboots the phone, never touches other apps' data, and never invokes destructive delete commands.
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
ADB="${ADB:-adb}"
PHONE_DIR="${PHONE_DIR:-/data/local/tmp/tritspeed-b6-rot}"
COOLDOWN_S="${COOLDOWN_S:-60}"
TARGET_TEMP_C="${TARGET_TEMP_C:-35.0}"
MAX_COOL_WAIT_S="${MAX_COOL_WAIT_S:-120}"
SKIP_BUILD="${SKIP_BUILD:-0}"
CACHE_MB="${CACHE_MB:-}"
BODY_PACK="${BODY_PACK:-}"
LORA_PATH="${LORA_PATH:-}"
LORA_BF16="${LORA_BF16:-0}"
ARMS="${ARMS:-base fuse_256 fuse_128 base}"
WORKLOADS="${WORKLOADS:-short_answer p2k_reading p4800_reading}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${OUT_DIR:-$ROOT/.phone-fuse-rot-read-ab-$STAMP}"
mkdir -p "$OUT_DIR"

if [ "$SKIP_BUILD" != "1" ]; then
  sh "$ROOT/scripts/build-native.sh"
fi

BIN="$ROOT/.native/fold8-vk-chat"
LIB="$ROOT/.native/libtensorfold_vulkan.so"
if [ ! -x "$BIN" ] || [ ! -f "$LIB" ]; then
  echo "ERROR: Missing $BIN or $LIB; run scripts/build-native.sh first (or build fold8-vk-chat)." >&2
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
if [ -z "$TS_PACK" ]; then
  echo "ERROR: TS_PACK not found ($MODEL_DIR/experts_ts.bin missing). Fused rot_mid requires a ternary expert pack." >&2
  exit 1
fi

battery_temp_c() {
  "$ADB" shell "dumpsys battery" 2>/dev/null | awk '
    /^[[:space:]]*temperature:[[:space:]]*[0-9]+/ {
      printf "%.1f", $2 / 10.0;
      found = 1;
      exit;
    }
    END { if (!found) printf "na"; }
  '
}

mem_info_mb() {
  "$ADB" shell "cat /proc/meminfo" 2>/dev/null | awk '
    /^MemTotal:/     { tot = int($2 / 1024) }
    /^MemAvailable:/ { avl = int($2 / 1024) }
    /^SwapFree:/     { swp = int($2 / 1024) }
    END { printf "%d %d %d", avl, tot, swp }
  '
}

read -r PRE_AVAIL_MB PRE_TOTAL_MB PRE_SWAP_MB <<<"$(mem_info_mb)"
PRE_TEMP_C="$(battery_temp_c)"
echo "PREFLIGHT mem_avail_mb=${PRE_AVAIL_MB} mem_total_mb=${PRE_TOTAL_MB} swap_free_mb=${PRE_SWAP_MB} temp_c=${PRE_TEMP_C} model=${MODEL_DIR} ts_pack=${TS_PACK}"
if [ "${PRE_AVAIL_MB:-0}" -lt 2500 ]; then
  echo "WARNING: MemAvailable (${PRE_AVAIL_MB} MB) is below 2500 MB; 4.8k reading may hit Android lmkd." >&2
fi

SHORT_JSON='[{"role":"user","content":"Give a concise three-sentence explanation of how volcanic islands form."}]'

P2K_LOCAL="$OUT_DIR/p2k_prompt.json"
P4800_LOCAL="$OUT_DIR/p4800_prompt.json"
python3 - "$P2K_LOCAL" "$P4800_LOCAL" <<'PYEOF'
import json, sys

topics = [
    ("abyssal plains", "sediment transport", "turbidity currents", "continental rise"),
    ("hydrothermal vents", "chemosynthesis", "sulfide chimneys", "mid-ocean ridge"),
    ("thermohaline circulation", "deep water formation", "salinity gradients", "heat transport"),
    ("carbonate compensation", "pelagic ooze", "calcite dissolution", "bathymetry"),
]

def build_prompt(n_sections, target_sec):
    paragraphs = []
    for i in range(1, n_sections + 1):
        t = topics[(i - 1) % len(topics)]
        paragraphs.append(
            f"Section {i}: Marine surveys of {t[0]} show how {t[1]} interacts with {t[2]} across the {t[3]}. "
            f"Autonomous gliders recorded pressure, conductivity, and temperature profiles at station {100 + i}, "
            f"noting steady seasonal stratification and measurable bottom-boundary mixing over 48-hour cycles."
        )
    prompt = (
        f"Read the technical notes below and answer in two sentences: "
        f"which station number corresponds to Section {target_sec}, and what four processes are mentioned in Section 1?\n\n"
        + "\n".join(paragraphs)
    )
    return [{"role": "user", "content": prompt}]

with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(build_prompt(40, 29), f)
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(build_prompt(86, 61), f)
PYEOF

"$ADB" push "$P2K_LOCAL" "$PHONE_DIR/p2k_prompt.json" >/dev/null
"$ADB" push "$P4800_LOCAL" "$PHONE_DIR/p4800_prompt.json" >/dev/null

# Push on-device 1-second memory sampler helper for 4.8k reading runs (pure /system/bin/sh, no awk needed).
MEM_RUNNER_LOCAL="$OUT_DIR/run_with_memlog.sh"
cat > "$MEM_RUNNER_LOCAL" <<'SHEOF'
#!/system/bin/sh
# Runs fold8-vk-chat while logging /proc/meminfo, process VmRSS/VmSwap, and KGSL page_alloc every 1 second.
# Usage: run_with_memlog.sh <mem_csv> <out_log> <cmd...>
MEM_CSV="$1"
OUT_LOG="$2"
shift 2

sample_mem() {
  _t="$1"
  _pid="$2"
  AVAIL=0; FREE=0; SWPF=0; RSS=0; PSWP=0; KGSL="na"
  while read -r k v _rest; do
    case "$k" in
      MemAvailable:) AVAIL="$v" ;;
      MemFree:)      FREE="$v" ;;
      SwapFree:)     SWPF="$v" ;;
    esac
  done < /proc/meminfo
  if [ -n "$_pid" ] && [ -r "/proc/$_pid/status" ]; then
    while read -r k v _rest; do
      case "$k" in
        VmRSS:)  RSS="$v" ;;
        VmSwap:) PSWP="$v" ;;
      esac
    done < "/proc/$_pid/status"
  fi
  if [ -r /sys/class/kgsl/kgsl-3d0/page_alloc ]; then
    KB=$(cat /sys/class/kgsl/kgsl-3d0/page_alloc 2>/dev/null || echo "")
    if [ -n "$KB" ]; then
      KGSL=$((KB / 1024))
    fi
  fi
  echo "${_t},${AVAIL},${FREE},${SWPF},${RSS},${PSWP},${KGSL}" >> "$MEM_CSV"
}

echo "elapsed_s,mem_avail_kb,mem_free_kb,swap_free_kb,proc_rss_kb,proc_swap_kb,kgsl_alloc_kb" > "$MEM_CSV"

"$@" > "$OUT_LOG" 2>&1 &
PID=$!
T=0
while kill -0 "$PID" 2>/dev/null; do
  sample_mem "$T" "$PID"
  sleep 1
  T=$((T + 1))
done
wait "$PID"
RC=$?
sample_mem "$T" ""
exit "$RC"
SHEOF
"$ADB" push "$MEM_RUNNER_LOCAL" "$PHONE_DIR/run_with_memlog.sh" >/dev/null
"$ADB" shell "chmod 755 '$PHONE_DIR/run_with_memlog.sh'"

cooldown_phone() {
  if [ "$COOLDOWN_S" -gt 0 ]; then
    sleep "$COOLDOWN_S"
  fi
  local waited=0
  while [ "$waited" -lt "$MAX_COOL_WAIT_S" ]; do
    local tc
    tc="$(battery_temp_c)"
    if [ "$tc" = "na" ]; then
      break
    fi
    if awk -v a="$tc" -v b="$TARGET_TEMP_C" 'BEGIN { exit !(a <= b) }'; then
      break
    fi
    sleep 10
    waited=$((waited + 10))
  done
}

arm_env() {
  case "$1" in
    base)     echo "TF_VK_TS_FUSE_ROT_MID_READ=0" ;;
    fuse_256) echo "TF_VK_TS_FUSE_ROT_MID_READ=256" ;;
    fuse_128) echo "TF_VK_TS_FUSE_ROT_MID_READ=128" ;;
    fuse_64)  echo "TF_VK_TS_FUSE_ROT_MID_READ=64" ;;
    *)        echo "ERROR: unknown arm '$1' (use base|fuse_256|fuse_128|fuse_64)" >&2; exit 2 ;;
  esac
}

declare -A BASE_SHA
MISMATCHES=0
FIRST_RUN=1
RUN_IDX=0

run_case() {
  local arm="$1"
  local wl="$2"
  RUN_IDX=$((RUN_IDX + 1))
  local tag="${RUN_IDX}_${wl}_${arm}"

  local reasoning max_tok max_ctx prefill_chunk prompt_mode prompt_arg use_memlog
  case "$wl" in
    short_answer)  reasoning="off"; max_tok=128; max_ctx=2048; prefill_chunk=0;   prompt_mode="inline"; prompt_arg="$SHORT_JSON";                use_memlog=0 ;;
    p2k_reading)   reasoning="off"; max_tok=32;  max_ctx=4096; prefill_chunk=512; prompt_mode="file";   prompt_arg="$PHONE_DIR/p2k_prompt.json";   use_memlog=0 ;;
    p4800_reading) reasoning="off"; max_tok=16;  max_ctx=8192; prefill_chunk=512; prompt_mode="file";   prompt_arg="$PHONE_DIR/p4800_prompt.json"; use_memlog=1 ;;
    *) echo "ERROR: unknown workload '$wl'" >&2; exit 2 ;;
  esac

  if [ "$FIRST_RUN" = "0" ]; then
    cooldown_phone
  fi
  FIRST_RUN=0

  local log_file="$OUT_DIR/${tag}.log"
  local mem_local="$OUT_DIR/mem_${tag}.csv"
  local lmkd_local="$OUT_DIR/lmkd_${tag}.log"
  local aenv
  aenv="$(arm_env "$arm")"

  local env_str="LD_LIBRARY_PATH='$PHONE_DIR' TF_VK_PIPELINE_CACHE_DIR='$PHONE_DIR/pipe_cache'"
  env_str="$env_str TF_VK_HEAT_FILE='$PHONE_DIR/heat_${tag}.bin'"
  env_str="$env_str TF_VK_STEP_TIMING=1 TF_VK_LOGITS_SHA=1"
  env_str="$env_str TF_VK_REASONING_EFFORT='$reasoning' TF_VK_CHAT_MAX_TOKENS='$max_tok' TF_VK_MAX_CTX='$max_ctx'"
  env_str="$env_str TF_VK_TS_PACK='$TS_PACK' $aenv"
  if [ -n "$CACHE_MB" ]; then
    env_str="$env_str TF_VK_CACHE_MB='$CACHE_MB'"
  fi
  if [ -n "$BODY_PACK" ]; then
    env_str="$env_str TF_VK_BODY_PACK='$BODY_PACK'"
  fi
  if [ -n "$LORA_PATH" ]; then
    env_str="$env_str TF_VK_LORA='$LORA_PATH' TF_VK_LORA_BF16='$LORA_BF16'"
  fi
  if [ "$prefill_chunk" != "0" ]; then
    env_str="$env_str TF_VK_PREFILL_CHUNK='$prefill_chunk' TF_VK_PREFILL_MOE_MB=1"
  fi

  local temp0 temp1 run_rc=0
  temp0="$(battery_temp_c)"
  if [ "$use_memlog" = "1" ]; then
    local remote_csv="$PHONE_DIR/mem_${tag}.csv"
    local remote_log="$PHONE_DIR/out_${tag}.log"
    "$ADB" shell "$env_str '$PHONE_DIR/run_with_memlog.sh' '$remote_csv' '$remote_log' '$PHONE_DIR/fold8-vk-chat' '$MODEL_DIR' \"\$(cat '$prompt_arg')\"" >/dev/null 2>&1 || run_rc=$?
    "$ADB" pull "$remote_log" "$log_file" >/dev/null 2>&1 || true
    "$ADB" pull "$remote_csv" "$mem_local" >/dev/null 2>&1 || true
    "$ADB" shell "logcat -d -b events -t 200 | grep -iE 'am_kill|lmkd|lowmemorykiller|fold8'" > "$lmkd_local" 2>&1 || true
  elif [ "$prompt_mode" = "file" ]; then
    "$ADB" shell "$env_str '$PHONE_DIR/fold8-vk-chat' '$MODEL_DIR' \"\$(cat '$prompt_arg')\"" >"$log_file" 2>&1 || run_rc=$?
  else
    "$ADB" shell "$env_str '$PHONE_DIR/fold8-vk-chat' '$MODEL_DIR' '$prompt_arg'" >"$log_file" 2>&1 || run_rc=$?
  fi
  temp1="$(battery_temp_c)"

  local parsed
  parsed="$(python3 - "$log_file" "$mem_local" "$lmkd_local" <<'PYEOF'
import csv, os, re, sys

log_path, mem_path, lmkd_path = sys.argv[1], sys.argv[2], sys.argv[3]
txt = open(log_path, encoding="utf-8", errors="replace").read() if os.path.exists(log_path) else ""
def grab(pat, default="na"):
    m = re.search(pat, txt)
    return m.group(1) if m else default

m_f = re.search(r"VK_TS_FUSE_ROT_MID_READ on: wg=(\d+) sc=(\w+) bc=(\w+) saved_vram_mb=([0-9.]+)", txt)
fuse_tag = f"wg{m_f.group(1)}_sc{m_f.group(2)}_bc{m_f.group(3)}" if m_f else "off"

min_avail = "na"
peak_rss = "na"
peak_swap = "na"
peak_kgsl = "na"
if os.path.exists(mem_path):
    avails, rsss, swaps, kgsls = [], [], [], []
    with open(mem_path, encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            try: avails.append(int(row["mem_avail_kb"]))
            except Exception: pass
            try: rsss.append(int(row["proc_rss_kb"]))
            except Exception: pass
            try: swaps.append(int(row["proc_swap_kb"]))
            except Exception: pass
            if row.get("kgsl_alloc_kb", "na") != "na":
                try: kgsls.append(int(row["kgsl_alloc_kb"]))
                except Exception: pass
    if avails: min_avail = f"{min(avails)/1024.0:.0f}"
    if rsss:   peak_rss  = f"{max(rsss)/1024.0:.0f}"
    if swaps:  peak_swap = f"{max(swaps)/1024.0:.0f}"
    if kgsls:  peak_kgsl = f"{max(kgsls)/1024.0:.0f}"

lmkd_n = "na"
if os.path.exists(lmkd_path):
    lines = [l for l in open(lmkd_path, encoding="utf-8", errors="replace") if l.strip()]
    lmkd_n = str(len(lines))

print("|".join([
    fuse_tag,
    grab(r"VK_CHAT_PROFILE[^\n]*load_ms=([0-9]+)"),
    grab(r"VK_CHAT_PROFILE[^\n]*prefill_tokens=([0-9]+)"),
    grab(r"VK_CHAT_PROFILE[^\n]*prefill_tps=([0-9.]+)"),
    grab(r"VK_CHAT_PROFILE[^\n]*prefill_ms=([0-9]+)"),
    grab(r"VK_CHAT_DONE[^\n]*\(([0-9.]+) tok/s\)"),
    grab(r"VK_CHAT_DONE[^\n]*generated=([0-9]+)"),
    grab(r"VK_CHAT_DONE[^\n]*misses=([0-9]+)"),
    grab(r"VK_CHAT_DONE[^\n]*logits_sha=([0-9a-f]+)"),
    min_avail,
    peak_rss,
    peak_swap,
    peak_kgsl,
    lmkd_n,
]))
PYEOF
)"
  IFS='|' read -r fuse_tag load_ms pre_toks pre_tps pre_ms dec_tps gen_n misses sha min_avail peak_rss peak_swap peak_kgsl lmkd_n <<<"$parsed"

  local status="BASE"
  if [ "$run_rc" -ne 0 ] || [ "$sha" = "na" ]; then
    status="RUN_FAIL(rc=$run_rc)"
    MISMATCHES=$((MISMATCHES + 1))
  elif [ "$arm" = "base" ]; then
    if [ -z "${BASE_SHA[$wl]:-}" ]; then
      BASE_SHA["$wl"]="$sha"
    elif [ "$sha" = "${BASE_SHA[$wl]}" ]; then
      status="BASE_REPEAT_OK"
    else
      status="BASE_DRIFT"
      MISMATCHES=$((MISMATCHES + 1))
    fi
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

  echo "AB_SUMMARY idx=$RUN_IDX workload=$wl arm=$arm fuse=$fuse_tag load_ms=$load_ms prefill_toks=$pre_toks prefill_tps=$pre_tps prefill_ms=$pre_ms decode_tps=$dec_tps gen=$gen_n misses=$misses logits_sha=$sha bit_exact=$status temp_c=${temp0}->${temp1} min_avail_mb=$min_avail peak_rss_mb=$peak_rss peak_swap_mb=$peak_swap peak_kgsl_mb=$peak_kgsl lmkd_hits=$lmkd_n rc=$run_rc"
}

echo "# Block 6 phone reading-only fused rot_mid A/B (MODEL_DIR=$MODEL_DIR TS_PACK=$TS_PACK BODY_PACK=${BODY_PACK:-none} ARMS='$ARMS' WORKLOADS='$WORKLOADS' OUT_DIR=$OUT_DIR)"
for wl in $WORKLOADS; do
  for arm in $ARMS; do
    run_case "$arm" "$wl"
  done
done
echo "# Logs and 1s memory CSVs saved in $OUT_DIR (mismatches=$MISMATCHES)"
if [ "$MISMATCHES" -gt 0 ]; then
  echo "ERROR: $MISMATCHES arm(s) failed bit-exact logits_sha or exited non-zero!" >&2
  exit 1
fi
