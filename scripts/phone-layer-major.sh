#!/bin/sh
# Phone benchmark for T2 layer-major (depth-first) prefill (TF_VK_PREFILL_LAYER_MAJOR).
# Measures p2k (~2,048 tok) and 4.8k (~4,800 tok) reading for T in {off, 2048, 4096}:
#   prefill speed (tok/s, ms), flash loads, peak RSS (VmHWM MiB), skin temperature (C),
#   and greedy logits SHA-256 against the chunk=512 baseline.
#
# Prints one SUMMARY line per measurement (6 lines total). Runs ~45 min with cool-downs.
#
# Usage:
#   MODEL_DIR=/sdcard/Download/qwen4-35b DEVICE_BIN_DIR=/data/local/tmp/tf-vk \
#     sh scripts/phone-layer-major.sh
# Optional env overrides:
#   ADB=adb  TS_PACK=$MODEL_DIR/experts_ts.bin  HERETIC_EDIT=  CACHE_MB=
#   HMX=0    ADSP_LIBRARY_PATH=  MAX_CTX=8192  MAX_TOKENS=16  COOL_WAIT_S=60  MAX_TEMP_C=37
#   P2K_JSON=/path/to/p2k.json  P48K_JSON=/path/to/p48k.json  OUT_DIR=/tmp/lm-bench
set -eu

ADB="${ADB:-adb}"
DEVICE_BIN_DIR="${DEVICE_BIN_DIR:-/data/local/tmp/tf-vk}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to the on-device Qwen4 model directory}"
TS_PACK="${TS_PACK:-}"
HERETIC_EDIT="${HERETIC_EDIT:-}"
CACHE_MB="${CACHE_MB:-}"
HMX="${HMX:-0}"
ADSP_LIBRARY_PATH="${ADSP_LIBRARY_PATH:-$DEVICE_BIN_DIR;/vendor/lib/rfsa/dsp/sdk;/vendor/lib/rfsa/adsp}"
MAX_CTX="${MAX_CTX:-8192}"
MAX_TOKENS="${MAX_TOKENS:-16}"
COOL_WAIT_S="${COOL_WAIT_S:-60}"
MAX_TEMP_C="${MAX_TEMP_C:-37}"
P2K_JSON="${P2K_JSON:-}"
P48K_JSON="${P48K_JSON:-}"
STAMP=$(date +%Y%m%d-%H%M%S)
OUT_DIR="${OUT_DIR:-/tmp/phone-layer-major-$STAMP}"
DEV_WORK="/data/local/tmp/lm-bench-$STAMP"

mkdir -p "$OUT_DIR"
"$ADB" shell "mkdir -p '$DEV_WORK'"

# Verify on-device binary exists before spending time building prompts.
"$ADB" shell "test -x '$DEVICE_BIN_DIR/fold8-vk-chat'" || {
  echo "Missing $DEVICE_BIN_DIR/fold8-vk-chat on device; push .native/fold8-vk-chat and libtensorfold_vulkan.so first." >&2
  exit 1
}

# Auto-detect experts_ts.bin if TS_PACK was not explicitly provided.
if [ -z "$TS_PACK" ]; then
  if "$ADB" shell "test -f '$MODEL_DIR/experts_ts.bin'"; then
    TS_PACK="$MODEL_DIR/experts_ts.bin"
  fi
fi

# Build deterministic synthetic public-text reading prompts when P2K_JSON / P48K_JSON are unset.
build_prompt_json() {
  target_paras="$1"
  out_path="$2"
  {
    printf '[{"role":"user","content":"Read the following technical briefing carefully and answer the final question in one sentence.\\n\\n'
    i=1
    while [ "$i" -le "$target_paras" ]; do
      printf 'Section %d: Distributed storage systems balance sequential flash bandwidth, page alignment, and working-set locality when streaming large quantized parameter blocks across memory hierarchies. Scheduling all tokens of one transformer layer before advancing to the next layer keeps each parameter block resident in memory and prevents cross-layer eviction thrashing during long document ingestion. In practice, internal sub-chunking preserves bounded scratch memory while retaining exact numerical order across recurrent and attention state updates.\\n\\n' "$i"
      i=$((i + 1))
    done
    printf 'Question: Summarize the main memory benefit described in the briefing above."}]'
  } > "$out_path"
}

if [ -z "$P2K_JSON" ]; then
  P2K_JSON="$OUT_DIR/p2k.json"
  build_prompt_json 30 "$P2K_JSON"
fi
if [ -z "$P48K_JSON" ]; then
  P48K_JSON="$OUT_DIR/p48k.json"
  build_prompt_json 68 "$P48K_JSON"
fi

"$ADB" push "$P2K_JSON" "$DEV_WORK/p2k.json" >/dev/null
"$ADB" push "$P48K_JSON" "$DEV_WORK/p48k.json" >/dev/null

# Read skin (or battery fallback) temperature in tenths of a degree C from the device.
read_skin_temp_d10() {
  "$ADB" shell '
    best=""
    for z in /sys/class/thermal/thermal_zone*; do
      t=$(cat "$z/type" 2>/dev/null || true)
      case "$t" in
        *skin*|*SKIN*|*quiet-therm*|*xo-therm*|*battery*)
          v=$(cat "$z/temp" 2>/dev/null || true)
          if [ -n "$v" ]; then
            if [ "$v" -gt 1000 ] 2>/dev/null; then
              v=$((v / 100))
            fi
            best="$v"
            case "$t" in *skin*|*SKIN*) break ;; esac
          fi
          ;;
      esac
    done
    if [ -z "$best" ]; then
      best=$(dumpsys battery 2>/dev/null | while read k v rest; do
        case "$k" in
          temperature:) printf "%s\n" "$v"; break ;;
        esac
      done)
    fi
    printf "%s\n" "${best:-0}"
  ' | tr -d '\r\n'
}

fmt_d10() {
  awk -v v="$1" 'BEGIN { printf "%.1f", v / 10.0 }'
}

wait_cool() {
  if [ "$COOL_WAIT_S" -le 0 ]; then
    return
  fi
  sleep "$COOL_WAIT_S"
  waited=0
  max_d10=$((MAX_TEMP_C * 10))
  while [ "$waited" -lt 300 ]; do
    cur_d10=$(read_skin_temp_d10)
    if [ "$cur_d10" -le "$max_d10" ] 2>/dev/null; then
      break
    fi
    sleep 10
    waited=$((waited + 10))
  done
}

extract_kv() {
  line="$1"
  key="$2"
  printf '%s\n' "$line" | sed -n "s/.*${key}=\([^ ]*\).*/\1/p" | head -n 1
}

run_one() {
  doc_label="$1"
  dev_json="$2"
  lm_label="$3"
  lm_val="$4"
  base_sha="$5"

  log_file="$OUT_DIR/${doc_label}_lm_${lm_label}.log"
  dev_log="$DEV_WORK/${doc_label}_lm_${lm_label}.log"
  dev_mon="$DEV_WORK/${doc_label}_lm_${lm_label}.mon"

  t_start_d10=$(read_skin_temp_d10)

  env_str="TF_VK_MAX_CTX=$MAX_CTX TF_VK_CHAT_MAX_TOKENS=$MAX_TOKENS TF_VK_PREFILL_CHUNK=512 TF_VK_PREFILL_MOE_MB=1 TF_VK_PREFILL_MB=1 TF_VK_HMX_PREFILL=$HMX TF_VK_LOGITS_SHA=1 TF_VK_PROFILE=1 TF_VK_PREFILL_LAYER_MAJOR=$lm_val"
  if [ "$HMX" != "0" ]; then
    env_str="$env_str ADSP_LIBRARY_PATH='$ADSP_LIBRARY_PATH'"
  fi
  if [ -n "$TS_PACK" ]; then
    env_str="$env_str TF_VK_TS_PACK='$TS_PACK'"
  fi
  if [ -n "$HERETIC_EDIT" ]; then
    env_str="$env_str TF_VK_HERETIC_EDIT='$HERETIC_EDIT' TF_VK_HERETIC_EXPERTS_ONLY=1"
  fi
  if [ -n "$CACHE_MB" ]; then
    env_str="$env_str TF_VK_CACHE_MB=$CACHE_MB"
  fi

  # Launch on device and sample VmHWM (peak RSS kB) and peak skin temp while running.
  # Pure POSIX shell parsing on device (Android toybox does not ship awk).
  "$ADB" shell "
    PROMPT_STR=\$(cat '$dev_json')
    LD_LIBRARY_PATH='$DEVICE_BIN_DIR' $env_str '$DEVICE_BIN_DIR/fold8-vk-chat' '$MODEL_DIR' \"\$PROMPT_STR\" >'$dev_log' 2>&1 &
    pid=\$!
    peak_hwm_kb=0
    peak_temp_d10=0
    while kill -0 \"\$pid\" 2>/dev/null; do
      hwm=0
      if [ -r \"/proc/\$pid/status\" ]; then
        while read k v rest; do
          case \"\$k\" in
            VmHWM:) hwm=\"\$v\"; break ;;
          esac
        done < \"/proc/\$pid/status\" 2>/dev/null || true
      fi
      if [ \"\${hwm:-0}\" -gt \"\$peak_hwm_kb\" ] 2>/dev/null; then
        peak_hwm_kb=\$hwm
      fi
      cur_t=\"\"
      for z in /sys/class/thermal/thermal_zone*; do
        zt=\$(cat \"\$z/type\" 2>/dev/null || true)
        case \"\$zt\" in
          *skin*|*SKIN*|*quiet-therm*|*xo-therm*|*battery*)
            zv=\$(cat \"\$z/temp\" 2>/dev/null || true)
            if [ -n \"\$zv\" ]; then
              if [ \"\$zv\" -gt 1000 ] 2>/dev/null; then zv=\$((zv / 100)); fi
              cur_t=\"\$zv\"
              case \"\$zt\" in *skin*|*SKIN*) break ;; esac
            fi
            ;;
        esac
      done
      if [ -z \"\$cur_t\" ]; then
        cur_t=\$(dumpsys battery 2>/dev/null | while read k v rest; do
          case \"\$k\" in
            temperature:) printf '%s\n' \"\$v\"; break ;;
          esac
        done)
      fi
      if [ \"\${cur_t:-0}\" -gt \"\$peak_temp_d10\" ] 2>/dev/null; then
        peak_temp_d10=\$cur_t
      fi
      sleep 1
    done
    wait \"\$pid\"
    rc=\$?
    printf 'rc=%s peak_hwm_kb=%s peak_temp_d10=%s\n' \"\$rc\" \"\$peak_hwm_kb\" \"\$peak_temp_d10\" >'$dev_mon'
    exit \"\$rc\"
  "

  "$ADB" pull "$dev_log" "$log_file" >/dev/null
  mon_line=$("$ADB" shell "cat '$dev_mon'" | tr -d '\r\n')
  t_end_d10=$(read_skin_temp_d10)

  ready_line=$(grep "VK_ENGINE_READY " "$log_file" | tail -n 1 || true)
  prof_line=$(grep "VK_CHAT_PROFILE " "$log_file" | tail -n 1 || true)
  done_line=$(grep "VK_CHAT_DONE " "$log_file" | tail -n 1 || true)

  actual_hmx=$(extract_kv "$ready_line" "hmx_prefill")
  actual_lm=$(extract_kv "$prof_line" "prefill_lm")
  pf_toks=$(extract_kv "$prof_line" "prefill_tokens")
  pf_ms=$(extract_kv "$prof_line" "prefill_ms")
  pf_tps=$(extract_kv "$prof_line" "prefill_tps")
  fl_loads=$(extract_kv "$prof_line" "prefill_expert_loads")
  logits_sha=$(extract_kv "$done_line" "logits_sha")
  hwm_kb=$(extract_kv "$mon_line" "peak_hwm_kb")
  t_peak_d10=$(extract_kv "$mon_line" "peak_temp_d10")
  if [ -z "$t_peak_d10" ] || [ "$t_peak_d10" -eq 0 ] 2>/dev/null; then
    t_peak_d10="$t_end_d10"
  fi
  if [ -n "$actual_hmx" ] && [ "$actual_hmx" != "$HMX" ]; then
    echo "WARNING: requested HMX=$HMX but VK_ENGINE_READY reported hmx_prefill=$actual_hmx (check libhmx_prefill_skel.so / ADSP_LIBRARY_PATH)" >&2
  fi
  if [ -n "$actual_lm" ] && [ "$actual_lm" != "$lm_val" ]; then
    echo "WARNING: requested TF_VK_PREFILL_LAYER_MAJOR=$lm_val but VK_CHAT_PROFILE reported prefill_lm=$actual_lm" >&2
  fi
  peak_rss_mb=$(awk -v kb="${hwm_kb:-0}" 'BEGIN { printf "%.1f", kb / 1024.0 }')
  skin_start=$(fmt_d10 "$t_start_d10")
  skin_peak=$(fmt_d10 "$t_peak_d10")
  skin_end=$(fmt_d10 "$t_end_d10")

  if [ "$lm_label" = "off" ]; then
    if [ -n "$logits_sha" ]; then
      sha_cmp="BASE"
    else
      sha_cmp="MISSING"
    fi
  elif [ -z "$base_sha" ] || [ -z "$logits_sha" ]; then
    sha_cmp="MISSING"
  elif [ "$logits_sha" = "$base_sha" ]; then
    sha_cmp="MATCH"
  else
    sha_cmp="DIFF"
  fi

  printf 'SUMMARY doc=%s lm=%s hmx=%s tokens=%s prefill_ms=%s prefill_tps=%s flash_loads=%s peak_rss_mb=%s skin_c=%s/%s/%s logits_sha=%s sha_vs_512=%s\n' \
    "$doc_label" "$lm_label" "${actual_hmx:-$HMX}" "${pf_toks:-?}" "${pf_ms:-?}" "${pf_tps:-?}" \
    "${fl_loads:-?}" "$peak_rss_mb" "$skin_start" "$skin_peak" "$skin_end" \
    "${logits_sha:-?}" "$sha_cmp"

  LAST_SHA="${logits_sha:-}"
}

LAST_SHA=""
run_idx=0
for doc in p2k p48k; do
  if [ "$doc" = "p2k" ]; then
    djson="$DEV_WORK/p2k.json"
  else
    djson="$DEV_WORK/p48k.json"
  fi
  base_sha=""
  for mode in off 2048 4096; do
    if [ "$mode" = "off" ]; then
      lm_val="0"
    else
      lm_val="$mode"
    fi
    run_idx=$((run_idx + 1))
    run_one "$doc" "$djson" "$mode" "$lm_val" "$base_sha"
    if [ "$mode" = "off" ]; then
      base_sha="$LAST_SHA"
    fi
    if [ "$run_idx" -lt 6 ]; then
      wait_cool
    fi
  done
done

echo "Logs saved in $OUT_DIR (device artifacts in $DEV_WORK)"
