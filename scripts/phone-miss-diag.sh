#!/usr/bin/env bash
# Short (<10 min) on-device ExpertCache miss & prefetch diagnostic benchmark for standard packs
# (Sinkguard + optional Twinplane if present on device).
#
# Runs `TF_VK_MISS_DIAG=0` vs `TF_VK_MISS_DIAG=1` paired checks (verifying bit-identical LOGITS_SHA
# and zero diagnostic output when OFF) plus long-context `doc_4k` with `TF_VK_MISS_DIAG=1`, and
# prints per-run and summary `MISS_DIAG` lines (prefill vs decode breakdown).
#
# Usage:
#   [MODEL_DIR=/sdcard/Android/data/io.hilather.tritspeed/files/Qwen4-35B-A3B-OnePlane] \
#   [SG_PACK=/data/local/tmp/experts_sg.bin] \
#   [TP_PACK=/data/local/tmp/experts_ts.bin] \
#   [BODY_TS=/data/local/tmp/body_ts.bin] \
#   [CACHE_MB=5000] [COOLDOWN_S=10] [SKIP_BUILD=0] \
#   bash scripts/phone-miss-diag.sh
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
HELPER="$ROOT/scripts/miss_diag_report.py"

ADB_CMD=(adb)
if [ -n "${ADB_SERIAL:-}" ]; then
  ADB_CMD=(adb -s "$ADB_SERIAL")
fi

PHONE_DIR="${PHONE_DIR:-/data/local/tmp/tritspeed-miss-diag}"
COOLDOWN_S="${COOLDOWN_S:-10}"
MAX_TEMP_C="${MAX_TEMP_C:-37.0}"
MAX_COOL_WAIT_S="${MAX_COOL_WAIT_S:-60}"
MIN_MEM_MB="${MIN_MEM_MB:-1500}"
SKIP_BUILD="${SKIP_BUILD:-0}"
CACHE_MB="${CACHE_MB:-5000}"
PREFILL_CHUNK="${PREFILL_CHUNK:-512}"
GPU_PREFILL_BATCH="${GPU_PREFILL_BATCH:-1}"
MAX_TOK_SHORT="${MAX_TOK_SHORT:-96}"
MAX_TOK_THINK="${MAX_TOK_THINK:-384}"
MAX_TOK_DOC4K="${MAX_TOK_DOC4K:-64}"
MAX_CTX_SHORT="${MAX_CTX_SHORT:-2048}"
MAX_CTX_THINK="${MAX_CTX_THINK:-2048}"
MAX_CTX_DOC4K="${MAX_CTX_DOC4K:-8192}"
CHECK_DOC4K_OFF="${CHECK_DOC4K_OFF:-0}"
RUN_TP_DOC4K="${RUN_TP_DOC4K:-0}"
PROMPT_SHORT="${PROMPT_SHORT:-}"
PROMPT_THINK="${PROMPT_THINK:-}"
PROMPT_DOC4K="${PROMPT_DOC4K:-}"

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${OUT_DIR:-$ROOT/.phone-miss-diag-$STAMP}"
mkdir -p "$OUT_DIR"
echo "=== Output & kept .err profiles dir: $OUT_DIR ==="

if [ "$SKIP_BUILD" != "1" ]; then
  sh "$ROOT/scripts/build-native.sh"
fi

BIN="$ROOT/.native/fold8-vk-chat"
LIB="$ROOT/.native/libtensorfold_vulkan.so"
if [ ! -x "$BIN" ] || [ ! -f "$LIB" ]; then
  echo "ERROR: Missing $BIN or $LIB; run scripts/build-native.sh first." >&2
  exit 1
fi

"${ADB_CMD[@]}" wait-for-device
"${ADB_CMD[@]}" shell "mkdir -p '$PHONE_DIR/pcache'"
"${ADB_CMD[@]}" push "$BIN" "$PHONE_DIR/fold8-vk-chat" >/dev/null
"${ADB_CMD[@]}" push "$LIB" "$PHONE_DIR/libtensorfold_vulkan.so" >/dev/null
"${ADB_CMD[@]}" shell "chmod 755 '$PHONE_DIR/fold8-vk-chat'"

# Auto-detect model dir and standard Sinkguard / Twinplane packs on device.
MODEL_DIR="${MODEL_DIR:-}"
if [ -z "$MODEL_DIR" ]; then
  for cand in \
    /sdcard/Android/data/io.hilather.tritspeed/files/Qwen4-35B-A3B-OnePlane \
    /sdcard/Android/data/io.hilather.tritspeed/files/Qwen4-35B-A3B-Heretic-NVFP4 \
    /data/local/tmp/qwen4-35b-a3b; do
    if "${ADB_CMD[@]}" shell "[ -f '$cand/config.json' ]" 2>/dev/null; then
      MODEL_DIR="$cand"
      break
    fi
  done
fi
if [ -z "$MODEL_DIR" ]; then
  echo "ERROR: Set MODEL_DIR to the model folder on the phone (containing config.json)." >&2
  exit 1
fi

SG_PACK="${SG_PACK:-}"
if [ -z "$SG_PACK" ]; then
  for cand in \
    "$MODEL_DIR/experts_oneplane.bin" \
    /data/local/tmp/experts_oneplane.bin \
    /data/local/tmp/experts_sg.bin; do
    if "${ADB_CMD[@]}" shell "[ -f '$cand' ]" 2>/dev/null; then
      SG_PACK="$cand"
      break
    fi
  done
fi

TP_MODEL_DIR="${TP_MODEL_DIR:-$MODEL_DIR}"
TP_PACK="${TP_PACK:-}"
if [ -z "$TP_PACK" ]; then
  for cand in \
    "$TP_MODEL_DIR/experts_ts.bin" \
    /sdcard/Android/data/io.hilather.tritspeed/files/Qwen4-35B-A3B-Heretic-NVFP4/experts_ts.bin \
    /data/local/tmp/experts_ts.bin; do
    if [ "$cand" != "$SG_PACK" ] && "${ADB_CMD[@]}" shell "[ -f '$cand' ]" 2>/dev/null; then
      TP_PACK="$cand"
      break
    fi
  done
fi

if [ -z "$SG_PACK" ] && [ -z "$TP_PACK" ]; then
  echo "ERROR: No standard pack found on device. Set SG_PACK and/or TP_PACK." >&2
  exit 1
fi

BODY_TS="${BODY_TS:-}"
if [ -z "$BODY_TS" ]; then
  for cand in "$MODEL_DIR/body_ts.bin" /data/local/tmp/body_ts.bin; do
    if "${ADB_CMD[@]}" shell "[ -f '$cand' ]" 2>/dev/null; then
      BODY_TS="$cand"
      break
    fi
  done
fi

"$PYTHON" "$HELPER" gen-prompts "$OUT_DIR" "$PROMPT_SHORT" "$PROMPT_THINK" "$PROMPT_DOC4K" \
  "$MAX_TOK_SHORT" "$MAX_TOK_THINK" "$MAX_TOK_DOC4K" \
  "$MAX_CTX_SHORT" "$MAX_CTX_THINK" "$MAX_CTX_DOC4K"

CTX_SHORT="$("$PYTHON" -c "import json; print(json.load(open('$OUT_DIR/ctx_plan.json'))['short_chat'])")"
CTX_THINK="$("$PYTHON" -c "import json; print(json.load(open('$OUT_DIR/ctx_plan.json'))['think_high'])")"
CTX_DOC4K="$("$PYTHON" -c "import json; print(json.load(open('$OUT_DIR/ctx_plan.json'))['doc_4k'])")"
echo "=== Planned MAX_CTX: short_chat=$CTX_SHORT think_high=$CTX_THINK doc_4k=$CTX_DOC4K ==="

"${ADB_CMD[@]}" push "$OUT_DIR/prompt_short.json" "$PHONE_DIR/prompt_short.json" >/dev/null
"${ADB_CMD[@]}" push "$OUT_DIR/prompt_think.json" "$PHONE_DIR/prompt_think.json" >/dev/null
"${ADB_CMD[@]}" push "$OUT_DIR/prompt_doc4k.json" "$PHONE_DIR/prompt_doc4k.json" >/dev/null

battery_temp_c() {
  "${ADB_CMD[@]}" shell "dumpsys battery" 2>/dev/null | tr -d '\r' | awk '
    /^[[:space:]]*temperature:[[:space:]]*-?[0-9]+/ { if (!d) printf "%.1f\n", $2 / 10.0; d=1 }
  '
}

mem_avail_mb() {
  "${ADB_CMD[@]}" shell "cat /proc/meminfo" 2>/dev/null | tr -d '\r' | awk '
    /^MemAvailable:/ { if (!d) printf "%d\n", $2 / 1024; d=1 }
  '
}

cool_wait() {
  local tag="$1"
  if [ "$COOLDOWN_S" -gt 0 ]; then
    sleep "$COOLDOWN_S"
  fi
  local waited=0
  while [ "$waited" -lt "$MAX_COOL_WAIT_S" ]; do
    local t_c
    t_c="$(battery_temp_c || echo 0.0)"
    local ok
    ok="$("$PYTHON" -c "print(1 if float('${t_c:-0.0}') <= float('$MAX_TEMP_C') else 0)")"
    if [ "$ok" = "1" ]; then
      break
    fi
    sleep 10
    waited=$((waited + 10))
  done
  local avail
  avail="$(mem_avail_mb || echo 0)"
  if [ "${avail:-0}" -lt "$MIN_MEM_MB" ]; then
    echo "WARN [$tag]: MemAvailable=${avail} MB < MIN_MEM_MB=${MIN_MEM_MB} MB" >&2
  fi
}

run_case() {
  local suite="$1"      # sg | tp
  local workload="$2"   # short_chat | think_high | doc_4k
  local diag_flag="$3"  # 0 | 1
  local mdir="$4"
  local pack_path="$5"
  local prompt_dev="$6"
  local effort="$7"
  local max_tok="$8"
  local max_ctx="$9"

  local tag="off"
  if [ "$diag_flag" = "1" ]; then
    tag="on"
  fi
  local label="${suite}_${workload}_diag_${tag}"
  local out_file="$OUT_DIR/${label}.out"
  local err_file="$OUT_DIR/${label}.err"

  cool_wait "$label"
  local t_before
  t_before="$(battery_temp_c || echo NA)"

  local env_str="LD_LIBRARY_PATH='$PHONE_DIR' TF_VK_PIPELINE_CACHE_DIR='$PHONE_DIR/pcache'"
  env_str="$env_str TF_VK_TS_PACK='$pack_path' TF_VK_MISS_DIAG='$diag_flag'"
  env_str="$env_str TF_VK_LOGITS_SHA=1 TF_VK_MTP=1 TF_VK_GDN_CHUNK=16 TF_VK_PF_AUTO=1"
  env_str="$env_str TF_VK_REASONING_EFFORT='$effort' TF_VK_CHAT_MAX_TOKENS='$max_tok' TF_VK_MAX_CTX='$max_ctx'"
  env_str="$env_str TF_VK_PREFILL_CHUNK='$PREFILL_CHUNK' TF_VK_PREFILL_MOE_MB=1 TF_VK_PREFILL_PROF=1"
  if [ -n "$CACHE_MB" ]; then
    env_str="$env_str TF_VK_CACHE_MB='$CACHE_MB' TF_VK_CACHE_SAFE_CLAMP=1"
  fi
  if [ -n "$BODY_TS" ]; then
    env_str="$env_str TF_VK_TERNARY_BODY='$BODY_TS'"
  fi
  if [ "$GPU_PREFILL_BATCH" = "1" ]; then
    env_str="$env_str TF_VK_GPU_PREFILL_BATCH=1"
  else
    env_str="$env_str TF_VK_PREFILL_MB=1"
  fi

  "${ADB_CMD[@]}" shell "
    PROMPT_STR=\$(cat '$prompt_dev')
    $env_str '$PHONE_DIR/fold8-vk-chat' '$mdir' \"\$PROMPT_STR\" >'$PHONE_DIR/${label}.stdout' 2>'$PHONE_DIR/${label}.stderr' &
    pid=\$!
    peak_rss=0
    peak_hwm=0
    peak_pss=0
    while kill -0 \"\$pid\" 2>/dev/null; do
      {
        if [ -r \"/proc/\$pid/status\" ]; then
          r=0
          h=0
          while read k v rest; do
            case \"\$k\" in
              VmRSS:) r=\"\$v\" ;;
              VmHWM:) h=\"\$v\" ;;
            esac
          done < \"/proc/\$pid/status\"
          [ \"\${r:-0}\" -gt \"\$peak_rss\" ] && peak_rss=\$r
          [ \"\${h:-0}\" -gt \"\$peak_hwm\" ] && peak_hwm=\$h
        fi
        if [ -r \"/proc/\$pid/smaps_rollup\" ]; then
          p=0
          while read k v rest; do
            case \"\$k\" in
              Pss:) p=\"\$v\"; break ;;
            esac
          done < \"/proc/\$pid/smaps_rollup\"
          [ \"\${p:-0}\" -gt \"\$peak_pss\" ] && peak_pss=\$p
        fi
      } 2>/dev/null || true
      sleep 0.5
    done
    wait \"\$pid\"
    rc=\$?
    echo \"PHONE_MEM_PEAK peak_rss_kb=\$peak_rss peak_hwm_kb=\$peak_hwm peak_pss_kb=\$peak_pss rc=\$rc\" >>'$PHONE_DIR/${label}.stderr'
    exit \$rc
  " || true

  "${ADB_CMD[@]}" pull "$PHONE_DIR/${label}.stdout" "$out_file" >/dev/null 2>&1 || true
  "${ADB_CMD[@]}" pull "$PHONE_DIR/${label}.stderr" "$err_file" >/dev/null 2>&1 || true

  local t_after
  t_after="$(battery_temp_c || echo NA)"
  echo "PHONE_TEMP before_c=$t_before after_c=$t_after" >>"$err_file"

  "$PYTHON" "$HELPER" parse-run "$label" "$suite" "$workload" "$diag_flag" "$err_file" "$OUT_DIR/results.jsonl"
}

if [ -n "$SG_PACK" ]; then
  echo "=== Sinkguard std pack: $SG_PACK (CACHE_MB=$CACHE_MB, GPU_PREFILL_BATCH=$GPU_PREFILL_BATCH) ==="
  "${ADB_CMD[@]}" shell "wc -c '$SG_PACK'"
  run_case sg short_chat 0 "$MODEL_DIR" "$SG_PACK" "$PHONE_DIR/prompt_short.json" off  "$MAX_TOK_SHORT" "$CTX_SHORT"
  run_case sg short_chat 1 "$MODEL_DIR" "$SG_PACK" "$PHONE_DIR/prompt_short.json" off  "$MAX_TOK_SHORT" "$CTX_SHORT"
  run_case sg think_high 0 "$MODEL_DIR" "$SG_PACK" "$PHONE_DIR/prompt_think.json" high "$MAX_TOK_THINK" "$CTX_THINK"
  run_case sg think_high 1 "$MODEL_DIR" "$SG_PACK" "$PHONE_DIR/prompt_think.json" high "$MAX_TOK_THINK" "$CTX_THINK"
  if [ "$CHECK_DOC4K_OFF" = "1" ]; then
    run_case sg doc_4k 0 "$MODEL_DIR" "$SG_PACK" "$PHONE_DIR/prompt_doc4k.json" off "$MAX_TOK_DOC4K" "$CTX_DOC4K"
  fi
  run_case sg doc_4k 1 "$MODEL_DIR" "$SG_PACK" "$PHONE_DIR/prompt_doc4k.json" off "$MAX_TOK_DOC4K" "$CTX_DOC4K"
fi

if [ -n "$TP_PACK" ]; then
  echo "=== Twinplane std pack: $TP_PACK (CACHE_MB=$CACHE_MB, GPU_PREFILL_BATCH=$GPU_PREFILL_BATCH) ==="
  "${ADB_CMD[@]}" shell "wc -c '$TP_PACK'"
  run_case tp short_chat 0 "$TP_MODEL_DIR" "$TP_PACK" "$PHONE_DIR/prompt_short.json" off  "$MAX_TOK_SHORT" "$CTX_SHORT"
  run_case tp short_chat 1 "$TP_MODEL_DIR" "$TP_PACK" "$PHONE_DIR/prompt_short.json" off  "$MAX_TOK_SHORT" "$CTX_SHORT"
  run_case tp think_high 1 "$TP_MODEL_DIR" "$TP_PACK" "$PHONE_DIR/prompt_think.json" high "$MAX_TOK_THINK" "$CTX_THINK"
  if [ "$RUN_TP_DOC4K" = "1" ]; then
    run_case tp doc_4k 1 "$TP_MODEL_DIR" "$TP_PACK" "$PHONE_DIR/prompt_doc4k.json" off "$MAX_TOK_DOC4K" "$CTX_DOC4K"
  fi
fi

echo "=== Summary & LOGITS_SHA Gate Verification ==="
echo "=== Kept .err profiles in: $OUT_DIR ==="
"$PYTHON" "$HELPER" summarize "$OUT_DIR/results.jsonl"
