#!/bin/sh
# Interleaved, thermally-cooled Galaxy S26 benchmark:
#   FP16 baseline vs CB8 expand-on-load (Round 2) vs CB8 resident-RAM (Round 3, parallel NEON row-range decode)
#   [+ optional old GPU-LUT path via INCLUDE_OLD_CB8=1].
#
# Measures per run:
#   - Prompt read speed (prefill_tps) & answer speed (decode_tps)
#   - Ready RSS (VK_ENGINE_READY rss_mb), peak VmHWM / VmRSS MiB, and system MemAvailable delta
#   - Expert pool stats: cache_slots, cache_mb, hits, misses, mtp_acc
#   - Resident-CB8 per-miss decode counters (VK_CB8_RESIDENT_STATS):
#       res_ram_mb, flash_loads, ram_hits, decode_ms, avg_decode_us
#   - LOGITS_SHA on EVERY run (TF_VK_LOGITS_SHA=1)
#   - Phase 0 0-ULP on-device parity: ref_check == cb8_check == cb8exp_check == cb8res_check (plus VK_TS_CHECK=2)
#
# Speed gate: CB8 expand-on-load >= 0.980x of FP16; resident-CB8 saves ~150-165 MiB RAM (PTQ+CB8) or ~405 MiB (BITCOS+CB8).
# Runtime budget: ~13-17 min (< 25 min) with default REPS=3, COOL_SEC=40, MAX_COOL_SEC=70 (INCLUDE_OLD_CB8=0).
#
# Usage:
#   MODEL_DIR=/data/local/tmp/qwen4 \
#   SINK_FP16_PACK=/data/local/tmp/experts_sg.bin \
#   SINK_CB8_PACK=/data/local/tmp/experts_sg_cb8.bin \
#   SINK_REF_PACK=/data/local/tmp/experts_sg_cb8ref.bin \
#   BODY_TS=/data/local/tmp/body_ts.bin \
#   sh scripts/bench-scale-cb8-phone.sh
#
# Optional arms / controls:
#   INCLUDE_OLD_CB8=0            # set 1 to also include Round 1 GPU-LUT arm in Phase 1 (~18-21 min total)
#   CB8_GPU_MB=48                # TF_VK_TS_CB8_GPU_MB for resident-CB8 arm (Tier-1 FP16 GPU slot window MiB)
#   SINK_BC_CB8_PACK=...         # optional BITCOS+CB8 interleaved arm (expand-on-load + resident-CB8)
#   TWIN_FP16_PACK=...           # optional Twinplane FP16 pack
#   TWIN_CB8_PACK=...            # optional Twinplane CB8 pack
#   PROMPT_FILE=...              # optional local JSON messages file (auto-sizes TF_VK_MAX_CTX)
#   MAX_CTX=...                  # optional explicit TF_VK_MAX_CTX (default: auto >= 2048, avoids PromptTooLong)
#   PIPE_CACHE_DIR=...           # on-device VkPipelineCache dir (default: ${BIN_DIR}/vk_pipe_cache_cb8; "" disables)
#   ADB="adb"                    # or "adb -s <serial>"
#   BIN_DIR=/data/local/tmp      # directory with fold8-vk-chat + libtensorfold_vulkan.so
#   REPS=3                       # 3-arm Latin-square interleaved reps (9 runs, ~14 min)
#   TWIN_REPS=2                  # interleaved reps for Twinplane arm
#   MAX_TOKENS=128               # generated tokens per timed run
#   COOL_SEC=40                  # minimum cooldown seconds between runs
#   MAX_TEMP_C=36                # wait until battery temp <= MAX_TEMP_C (up to MAX_COOL_SEC)
#   MAX_COOL_SEC=70              # cap cooldown wait per gap so total time stays < 25 min
#   PREFILL_IDOT=0               # set 1 to benchmark with TF_VK_PREFILL_MOE_IDOT=1
#   CACHE_MB=5000                # TF_VK_CACHE_MB (default 5000)
#   DRY_RUN=0                    # set 1 to print schedule without executing adb

set -eu

ADB="${ADB:-adb}"
BIN_DIR="${BIN_DIR:-/data/local/tmp}"
MODEL_DIR="${MODEL_DIR:-/data/local/tmp/qwen4}"
BODY_TS="${BODY_TS:-}"
SINK_FP16_PACK="${SINK_FP16_PACK:-}"
SINK_CB8_PACK="${SINK_CB8_PACK:-}"
SINK_REF_PACK="${SINK_REF_PACK:-}"
SINK_BC_CB8_PACK="${SINK_BC_CB8_PACK:-}"
TWIN_FP16_PACK="${TWIN_FP16_PACK:-}"
TWIN_CB8_PACK="${TWIN_CB8_PACK:-}"
PROMPT_FILE="${PROMPT_FILE:-}"
MAX_CTX="${MAX_CTX:-}"
PIPE_CACHE_DIR="${PIPE_CACHE_DIR-${BIN_DIR}/vk_pipe_cache_cb8}"

REPS="${REPS:-3}"
TWIN_REPS="${TWIN_REPS:-2}"
MAX_TOKENS="${MAX_TOKENS:-128}"
COOL_SEC="${COOL_SEC:-40}"
MAX_TEMP_C="${MAX_TEMP_C:-36}"
MAX_COOL_SEC="${MAX_COOL_SEC:-70}"
PREFILL_CHUNK="${PREFILL_CHUNK:-512}"
PREFILL_IDOT="${PREFILL_IDOT:-0}"
CACHE_MB="${CACHE_MB:-5000}"
CB8_GPU_MB="${CB8_GPU_MB:-48}"
INCLUDE_OLD_CB8="${INCLUDE_OLD_CB8:-0}"
DRY_RUN="${DRY_RUN:-0}"

TS="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_DIR="${LOG_DIR:-/tmp/cb8_phone_bench_${TS}}"
mkdir -p "$LOG_DIR"
CSV_FILE="$LOG_DIR/results.tsv"

# Deterministic prompt exercising both prefill (read) and decode (answer) paths.
DEFAULT_PROMPT_JSON='[{"role":"user","content":"Summarize the architecture and memory tradeoffs of sparse Mixture-of-Experts transformers on mobile GPUs. Cover routing, expert weight caching, ternary quantization with blockwise scales, Hadamard incoherence rotations, low-rank residual sidecars, and KV cache scaling across long contexts. Keep your answer structured in six concise numbered sections with concrete technical reasoning for each stage of prompt reading and token generation."}]'
if [ -n "$PROMPT_FILE" ]; then
    if [ ! -r "$PROMPT_FILE" ]; then
        echo "ERROR: PROMPT_FILE not readable: ${PROMPT_FILE}" >&2
        exit 1
    fi
    PROMPT_JSON="$(cat "$PROMPT_FILE")"
else
    PROMPT_JSON="${PROMPT_JSON:-$DEFAULT_PROMPT_JSON}"
fi

# Auto-size TF_VK_MAX_CTX from prompt length + MAX_TOKENS so long prompts never hit PromptTooLong
# (vk_android_chat.zig rejects prompts with tokens > max_ctx - 256; worst-case ~2 chars/token).
prompt_bytes=$(printf "%s" "$PROMPT_JSON" | wc -c | tr -d ' ')
if [ -n "$MAX_CTX" ]; then
    EFF_MAX_CTX="$MAX_CTX"
else
    EFF_MAX_CTX=$(awk -v pb="$prompt_bytes" -v mt="$MAX_TOKENS" 'BEGIN{
        need = int((pb + 1) / 2) + mt + 512;
        ctx = 2048;
        while (ctx < need && ctx < 32768) ctx *= 2;
        if (ctx > 32768) ctx = 32768;
        print ctx;
    }')
fi

if [ -z "$SINK_FP16_PACK" ] || [ -z "$SINK_CB8_PACK" ]; then
    echo "Usage: MODEL_DIR=... SINK_FP16_PACK=... SINK_CB8_PACK=... [SINK_REF_PACK=...] [BODY_TS=...] [TWIN_FP16_PACK=... TWIN_CB8_PACK=...] sh $0" >&2
    exit 1
fi

printf "arm\trep\ttemp_c\tprefill_tps\tdecode_tps\tready_rss_mb\tpeak_hwm_mb\tpeak_rss_mb\tmem_avail_drop_mb\tcache_slots\tcache_mb\thits\tmisses\tmtp_acc\tlogits_sha\tres_ram_mb\tflash_loads\tram_hits\tdecode_ms\tavg_decode_us\n" > "$CSV_FILE"

# Safe under set -o pipefail: drains stdin completely (no head -n 1, no awk exit) so dumpsys never gets SIGPIPE.
device_temp_c() {
    if [ "$DRY_RUN" = "1" ]; then
        echo "32.0"
        return
    fi
    raw=$($ADB shell "if [ -r /sys/class/power_supply/battery/temp ]; then cat /sys/class/power_supply/battery/temp; else dumpsys battery 2>/dev/null; fi" 2>/dev/null | tr -d '\r' || true)
    tenths=$(printf "%s\n" "$raw" | awk '
        BEGIN { t = "" }
        /^[0-9]+$/ { if (t == "") t = $1 }
        /temperature:/ {
            for (i = 1; i <= NF; i++) {
                if ($i ~ /^[0-9]+$/ && t == "") t = $i
            }
        }
        END { if (t != "") print t }
    ')
    if [ -n "${tenths:-}" ]; then
        awk -v t="$tenths" 'BEGIN{printf "%.1f", t/10.0}'
    else
        echo "NA"
    fi
}

cooldown() {
    if [ "$DRY_RUN" = "1" ]; then
        echo "[cooldown] DRY_RUN skip (${COOL_SEC}s, target <=${MAX_TEMP_C}C, cap ${MAX_COOL_SEC}s)"
        return
    fi
    elapsed=0
    sleep "$COOL_SEC"
    elapsed=$((elapsed + COOL_SEC))
    while [ "$elapsed" -lt "$MAX_COOL_SEC" ]; do
        tc=$(device_temp_c)
        if [ "$tc" = "NA" ]; then
            break
        fi
        ok=$(awk -v c="$tc" -v lim="$MAX_TEMP_C" 'BEGIN{print (c <= lim) ? 1 : 0}')
        if [ "$ok" = "1" ]; then
            break
        fi
        sleep 10
        elapsed=$((elapsed + 10))
    done
}

# Push prompt payload once to device to avoid shell quoting/length limits on long (e.g. 4K) prompts.
REMOTE_PROMPT_FILE="${BIN_DIR}/cb8_bench_prompt.json"
if [ "$DRY_RUN" != "1" ]; then
    local_prompt_file="$LOG_DIR/prompt.json"
    printf "%s" "$PROMPT_JSON" > "$local_prompt_file"
    $ADB push "$local_prompt_file" "$REMOTE_PROMPT_FILE" >/dev/null
    if [ -n "$PIPE_CACHE_DIR" ]; then
        $ADB shell "mkdir -p '${PIPE_CACHE_DIR}'" >/dev/null 2>&1 || true
    fi
fi

run_one() {
    arm="$1"
    rep="$2"
    pack_path="$3"
    cb8_flag="$4"
    expand_flag="$5"
    resident_flag="$6"
    max_tok="$7"
    ts_check="$8"

    temp_c=$(device_temp_c)
    run_log="$LOG_DIR/${arm}_r${rep}.log"

    env_str="LD_LIBRARY_PATH=${BIN_DIR} TF_VK_TS_PACK=${pack_path}"
    env_str="${env_str} TF_VK_TS_SCALE_CB8=${cb8_flag} TF_VK_TS_SCALE_CB8_EXPAND=${expand_flag} TF_VK_TS_SCALE_CB8_RESIDENT=${resident_flag}"
    if [ "$resident_flag" = "1" ]; then
        env_str="${env_str} TF_VK_TS_CB8_GPU_MB=${CB8_GPU_MB}"
    fi
    env_str="${env_str} TF_VK_LOGITS_SHA=1 TF_VK_CHAT_MAX_TOKENS=${max_tok} TF_VK_MAX_CTX=${EFF_MAX_CTX}"
    env_str="${env_str} TF_VK_CACHE_MB=${CACHE_MB} TF_VK_HMX_PREFILL=0"
    env_str="${env_str} TF_VK_PREFILL_CHUNK=${PREFILL_CHUNK} TF_VK_PREFILL_MB=1 TF_VK_PREFILL_MOE_MB=1 TF_VK_GDN_CHUNK=16"
    if [ -n "$PIPE_CACHE_DIR" ]; then
        env_str="${env_str} TF_VK_PIPELINE_CACHE_DIR=${PIPE_CACHE_DIR}"
    fi
    if [ "$PREFILL_IDOT" = "1" ]; then
        env_str="${env_str} TF_VK_PREFILL_MOE_IDOT=1"
    fi
    if [ -n "$BODY_TS" ]; then
        env_str="${env_str} TF_VK_TERNARY_BODY=${BODY_TS}"
    fi
    if [ "$ts_check" != "0" ]; then
        env_str="${env_str} TF_VK_TS_CHECK=${ts_check}"
    fi

    # Remote wrapper captures VmHWM/VmRSS peak and MemAvailable delta without /usr/bin/time.
    remote_cmd="
prompt_arg=\$(cat '${REMOTE_PROMPT_FILE}')
ma0=\$(awk '/^MemAvailable:/{print \$2}' /proc/meminfo 2>/dev/null || echo 0)
min_ma=\$ma0
max_hwm=0
max_rss=0
${env_str} ${BIN_DIR}/fold8-vk-chat '${MODEL_DIR}' \"\$prompt_arg\" &
pid=\$!
while kill -0 \$pid 2>/dev/null; do
  if [ -r /proc/\$pid/status ]; then
    h=\$(awk '/^VmHWM:/{print \$2}' /proc/\$pid/status 2>/dev/null || echo 0)
    r=\$(awk '/^VmRSS:/{print \$2}' /proc/\$pid/status 2>/dev/null || echo 0)
    [ \"\${h:-0}\" -gt \"\$max_hwm\" ] && max_hwm=\$h
    [ \"\${r:-0}\" -gt \"\$max_rss\" ] && max_rss=\$r
  fi
  ma=\$(awk '/^MemAvailable:/{print \$2}' /proc/meminfo 2>/dev/null || echo 0)
  [ \"\${ma:-0}\" -gt 0 ] && [ \"\$ma\" -lt \"\$min_ma\" ] && min_ma=\$ma
  sleep 0.25
done
wait \$pid
rc=\$?
drop=\$((ma0 - min_ma))
[ \"\$drop\" -lt 0 ] && drop=0
echo \"CB8_BENCH_MEM hwm_kb=\${max_hwm} rss_kb=\${max_rss} ma_drop_kb=\${drop} rc=\${rc}\"
exit \$rc
"

    if [ "$DRY_RUN" = "1" ]; then
        echo "[DRY_RUN] arm=${arm} rep=${rep} pack=${pack_path} cb8=${cb8_flag} expand=${expand_flag} resident=${resident_flag} gpu_mb=${CB8_GPU_MB} max_tok=${max_tok} max_ctx=${EFF_MAX_CTX} ts_check=${ts_check}"
        return 0
    fi

    $ADB shell "$remote_cmd" > "$run_log" 2>&1 || {
        echo "ERROR: run failed for arm=${arm} rep=${rep} (see ${run_log})" >&2
        tail -n 30 "$run_log" >&2 || true
        exit 1
    }

    if grep -Eq "PromptTooLong|ContextOverflow" "$run_log"; then
        echo "ERROR: PromptTooLong/ContextOverflow on arm=${arm} rep=${rep} with TF_VK_MAX_CTX=${EFF_MAX_CTX} (see ${run_log})" >&2
        exit 1
    fi

    prefill_tps=$(awk '/VK_CHAT_PROFILE/{for(i=1;i<=NF;i++) if($i ~ /^prefill_tps=/){sub(/^prefill_tps=/,"",$i); v=$i}} END{if(v!="") print v}' "$run_log")
    decode_tps=$(awk '/VK_CHAT_DONE/{for(i=1;i<=NF;i++) if($i ~ /^\([0-9]/){gsub(/^\(/,"",$i); v=$i}} END{if(v!="") print v}' "$run_log")
    ready_rss_mb=$(awk '/VK_ENGINE_READY/{for(i=1;i<=NF;i++) if($i ~ /^rss_mb=/){sub(/^rss_mb=/,"",$i); v=$i}} END{if(v!="") print v}' "$run_log")
    cache_slots=$(awk '/VK_ENGINE_READY/{for(i=1;i<=NF;i++) if($i ~ /^cache_slots=/){sub(/^cache_slots=/,"",$i); v=$i}} END{if(v!="") print v}' "$run_log")
    cache_mb_rep=$(awk '/VK_ENGINE_READY/{for(i=1;i<=NF;i++) if($i ~ /^cache_mb=/){sub(/^cache_mb=/,"",$i); v=$i}} END{if(v!="") print v}' "$run_log")
    hits=$(awk '/VK_CHAT_DONE/{for(i=1;i<=NF;i++) if($i ~ /^hits=/){sub(/^hits=/,"",$i); v=$i}} END{if(v!="") print v}' "$run_log")
    misses=$(awk '/VK_CHAT_DONE/{for(i=1;i<=NF;i++) if($i ~ /^misses=/){sub(/^misses=/,"",$i); v=$i}} END{if(v!="") print v}' "$run_log")
    mtp_acc=$(awk '/VK_CHAT_DONE/{for(i=1;i<=NF;i++) if($i ~ /^mtp_acc=/){sub(/^mtp_acc=/,"",$i); v=$i}} END{if(v!="") print v}' "$run_log")
    lsha=$(awk '/VK_CHAT_DONE/{for(i=1;i<=NF;i++) if($i ~ /^logits_sha=/){sub(/^logits_sha=/,"",$i); v=$i}} END{if(v!="") print v}' "$run_log")
    hwm_kb=$(awk '/CB8_BENCH_MEM/{for(i=1;i<=NF;i++) if($i ~ /^hwm_kb=/){sub(/^hwm_kb=/,"",$i); v=$i}} END{if(v!="") print v}' "$run_log")
    rss_kb=$(awk '/CB8_BENCH_MEM/{for(i=1;i<=NF;i++) if($i ~ /^rss_kb=/){sub(/^rss_kb=/,"",$i); v=$i}} END{if(v!="") print v}' "$run_log")
    drop_kb=$(awk '/CB8_BENCH_MEM/{for(i=1;i<=NF;i++) if($i ~ /^ma_drop_kb=/){sub(/^ma_drop_kb=/,"",$i); v=$i}} END{if(v!="") print v}' "$run_log")
    res_ram_mb=$(awk '/VK_CB8_RESIDENT_STATS/{for(i=1;i<=NF;i++) if($i ~ /^res_ram_mb=/){sub(/^res_ram_mb=/,"",$i); v=$i}} END{if(v!="") print v}' "$run_log")
    flash_loads=$(awk '/VK_CB8_RESIDENT_STATS/{for(i=1;i<=NF;i++) if($i ~ /^flash_loads=/){sub(/^flash_loads=/,"",$i); v=$i}} END{if(v!="") print v}' "$run_log")
    ram_hits=$(awk '/VK_CB8_RESIDENT_STATS/{for(i=1;i<=NF;i++) if($i ~ /^ram_hits=/){sub(/^ram_hits=/,"",$i); v=$i}} END{if(v!="") print v}' "$run_log")
    decode_ms=$(awk '/VK_CB8_RESIDENT_STATS/{for(i=1;i<=NF;i++) if($i ~ /^decode_ms=/){sub(/^decode_ms=/,"",$i); v=$i}} END{if(v!="") print v}' "$run_log")
    avg_dec_us=$(awk '/VK_CB8_RESIDENT_STATS/{for(i=1;i<=NF;i++) if($i ~ /^avg_decode_us=/){sub(/^avg_decode_us=/,"",$i); v=$i}} END{if(v!="") print v}' "$run_log")

    prefill_tps="${prefill_tps:-NA}"
    decode_tps="${decode_tps:-NA}"
    ready_rss_mb="${ready_rss_mb:-NA}"
    cache_slots="${cache_slots:-NA}"
    cache_mb_rep="${cache_mb_rep:-NA}"
    hits="${hits:-0}"
    misses="${misses:-0}"
    mtp_acc="${mtp_acc:-NA}"
    lsha="${lsha:-MISSING}"
    res_ram_mb="${res_ram_mb:-0.0}"
    flash_loads="${flash_loads:-0}"
    ram_hits="${ram_hits:-0}"
    decode_ms="${decode_ms:-0.0}"
    avg_dec_us="${avg_dec_us:-0.0}"
    hwm_mb=$(awk -v k="${hwm_kb:-0}" 'BEGIN{printf "%.1f", k/1024.0}')
    rss_mb=$(awk -v k="${rss_kb:-0}" 'BEGIN{printf "%.1f", k/1024.0}')
    drop_mb=$(awk -v k="${drop_kb:-0}" 'BEGIN{printf "%.1f", k/1024.0}')

    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
        "$arm" "$rep" "$temp_c" "$prefill_tps" "$decode_tps" "$ready_rss_mb" "$hwm_mb" "$rss_mb" "$drop_mb" \
        "$cache_slots" "$cache_mb_rep" "$hits" "$misses" "$mtp_acc" "$lsha" \
        "$res_ram_mb" "$flash_loads" "$ram_hits" "$decode_ms" "$avg_dec_us" >> "$CSV_FILE"
    printf "  %-18s rep=%-2s T=%-4sC  read=%-6s  ans=%-6s  ready=%-5s  peak=%-7s MiB  slots=%-5s  hits/miss=%s/%s  resMB=%-6s fl/rh=%s/%s dec=%sms(%sus)  sha=%s\n" \
        "$arm" "$rep" "$temp_c" "$prefill_tps" "$decode_tps" "$ready_rss_mb" "$hwm_mb" \
        "$cache_slots" "$hits" "$misses" "$res_ram_mb" "$flash_loads" "$ram_hits" "$decode_ms" "$avg_dec_us" "$lsha"

    if [ "$ts_check" != "0" ]; then
        if grep -Eq "VK_TS_CHECK.*FAIL|CORRUPT_RECORD" "$run_log"; then
            echo "ERROR: VK_TS_CHECK failed on arm=${arm} (see ${run_log})" >&2
            exit 1
        fi
    fi
}

echo "=== CB8 Scale Codebook Phone Benchmark — Round 3 (${TS}) ==="
echo "Logs: ${LOG_DIR}"
echo "Model: ${MODEL_DIR}  Body: ${BODY_TS:-Q4_default}  IDOT=${PREFILL_IDOT}  Cache=${CACHE_MB}MB  ResGpuMB=${CB8_GPU_MB}MB  MaxCtx=${EFF_MAX_CTX}  PipeCache=${PIPE_CACHE_DIR:-off}"
echo ""

# Phase 0: On-device CPU-reference check (TS_CHECK=2) + 0-ULP parity pair (ref_check == cb8_check == cb8exp_check == cb8res_check)
# Also warms the persistent VkPipelineCache so Phase 1 timed runs do not pay cold JIT compile thermal spikes.
echo "--- Phase 0: On-device correctness & 0-ULP parity (TS_CHECK=2, MAX_TOKENS=16) ---"
if [ -n "$SINK_REF_PACK" ]; then
    run_one "sink_ref_check"    "0" "$SINK_REF_PACK" "0" "0" "0" "16" "2"
fi
run_one "sink_cb8_check"        "0" "$SINK_CB8_PACK" "1" "0" "0" "16" "2"
run_one "sink_cb8exp_check"     "0" "$SINK_CB8_PACK" "1" "1" "0" "16" "2"
run_one "sink_cb8res_check"     "0" "$SINK_CB8_PACK" "1" "0" "1" "16" "2"
if [ -n "$SINK_BC_CB8_PACK" ]; then
    run_one "sink_bccb8exp_check" "0" "$SINK_BC_CB8_PACK" "1" "1" "0" "16" "2"
    run_one "sink_bccb8res_check" "0" "$SINK_BC_CB8_PACK" "1" "0" "1" "16" "2"
fi
cooldown

# Phase 1: Sinkguard 3-arm Latin-square interleaved benchmark (fp16, cb8_expand, cb8_resident [+ optional old cb8])
echo ""
echo "--- Phase 1: Sinkguard interleaved A/B/C (REPS=${REPS}, MAX_TOKENS=${MAX_TOKENS}, INCLUDE_OLD_CB8=${INCLUDE_OLD_CB8}) ---"
i=1
while [ "$i" -le "$REPS" ]; do
    rot=$(( (i - 1) % 3 ))
    if [ "$rot" -eq 0 ]; then
        run_one "sink_fp16"         "$i" "$SINK_FP16_PACK" "0" "0" "0" "$MAX_TOKENS" "0"; cooldown
        run_one "sink_cb8_expand"   "$i" "$SINK_CB8_PACK"  "1" "1" "0" "$MAX_TOKENS" "0"; cooldown
        run_one "sink_cb8_resident" "$i" "$SINK_CB8_PACK"  "1" "0" "1" "$MAX_TOKENS" "0"; cooldown
    elif [ "$rot" -eq 1 ]; then
        run_one "sink_cb8_expand"   "$i" "$SINK_CB8_PACK"  "1" "1" "0" "$MAX_TOKENS" "0"; cooldown
        run_one "sink_cb8_resident" "$i" "$SINK_CB8_PACK"  "1" "0" "1" "$MAX_TOKENS" "0"; cooldown
        run_one "sink_fp16"         "$i" "$SINK_FP16_PACK" "0" "0" "0" "$MAX_TOKENS" "0"; cooldown
    else
        run_one "sink_cb8_resident" "$i" "$SINK_CB8_PACK"  "1" "0" "1" "$MAX_TOKENS" "0"; cooldown
        run_one "sink_fp16"         "$i" "$SINK_FP16_PACK" "0" "0" "0" "$MAX_TOKENS" "0"; cooldown
        run_one "sink_cb8_expand"   "$i" "$SINK_CB8_PACK"  "1" "1" "0" "$MAX_TOKENS" "0"; cooldown
    fi
    if [ "$INCLUDE_OLD_CB8" = "1" ]; then
        run_one "sink_cb8"          "$i" "$SINK_CB8_PACK"  "1" "0" "0" "$MAX_TOKENS" "0"; cooldown
    fi
    if [ -n "$SINK_BC_CB8_PACK" ]; then
        run_one "sink_bc_cb8_expand"   "$i" "$SINK_BC_CB8_PACK" "1" "1" "0" "$MAX_TOKENS" "0"; cooldown
        run_one "sink_bc_cb8_resident" "$i" "$SINK_BC_CB8_PACK" "1" "0" "1" "$MAX_TOKENS" "0"; cooldown
    fi
    i=$((i + 1))
done

# Phase 2: Optional Twinplane interleaved A/B/C
if [ -n "$TWIN_FP16_PACK" ] && [ -n "$TWIN_CB8_PACK" ]; then
    echo ""
    echo "--- Phase 2: Twinplane interleaved A/B/C (TWIN_REPS=${TWIN_REPS}, MAX_TOKENS=${MAX_TOKENS}) ---"
    i=1
    while [ "$i" -le "$TWIN_REPS" ]; do
        if [ $((i % 2)) -eq 1 ]; then
            run_one "twin_fp16"         "$i" "$TWIN_FP16_PACK" "0" "0" "0" "$MAX_TOKENS" "0"; cooldown
            run_one "twin_cb8_expand"   "$i" "$TWIN_CB8_PACK"  "1" "1" "0" "$MAX_TOKENS" "0"; cooldown
            run_one "twin_cb8_resident" "$i" "$TWIN_CB8_PACK"  "1" "0" "1" "$MAX_TOKENS" "0"; cooldown
        else
            run_one "twin_cb8_resident" "$i" "$TWIN_CB8_PACK"  "1" "0" "1" "$MAX_TOKENS" "0"; cooldown
            run_one "twin_cb8_expand"   "$i" "$TWIN_CB8_PACK"  "1" "1" "0" "$MAX_TOKENS" "0"; cooldown
            run_one "twin_fp16"         "$i" "$TWIN_FP16_PACK" "0" "0" "0" "$MAX_TOKENS" "0"; cooldown
        fi
        i=$((i + 1))
    done
fi

if [ "$DRY_RUN" = "1" ]; then
    echo "DRY_RUN complete."
    exit 0
fi

echo ""
echo "=== Summary (medians, parity & 2% speed gate) ==="
awk -F'\t' '
function median(arr, n,    i, j, tmp) {
    for (i = 1; i <= n; i++)
        for (j = i + 1; j <= n; j++)
            if (arr[j] < arr[i]) { tmp = arr[i]; arr[i] = arr[j]; arr[j] = tmp; }
    if (n == 0) return 0;
    if (n % 2 == 1) return arr[(n + 1) / 2];
    return 0.5 * (arr[n / 2] + arr[n / 2 + 1]);
}
NR > 1 {
    a = $1;
    cnt[a]++;
    k = cnt[a];
    pf[a, k] = $4 + 0.0;
    dc[a, k] = $5 + 0.0;
    rr[a, k] = $6 + 0.0;
    hw[a, k] = $7 + 0.0;
    slots[a] = $10;
    cmb[a] = $11;
    ht[a, k] = $12 + 0.0;
    ms[a, k] = $13 + 0.0;
    if (k == 1) sha[a] = $15;
    else if (sha[a] != $15) sha_bad[a] = 1;
    rmb[a, k] = $16 + 0.0;
    fl[a, k] = $17 + 0.0;
    rh[a, k] = $18 + 0.0;
    dms[a, k] = $19 + 0.0;
    aus[a, k] = $20 + 0.0;
}
END {
    arms[1]  = "sink_ref_check";
    arms[2]  = "sink_cb8_check";
    arms[3]  = "sink_cb8exp_check";
    arms[4]  = "sink_cb8res_check";
    arms[5]  = "sink_fp16";
    arms[6]  = "sink_cb8";
    arms[7]  = "sink_cb8_expand";
    arms[8]  = "sink_cb8_resident";
    arms[9]  = "sink_bc_cb8_expand";
    arms[10] = "sink_bc_cb8_resident";
    arms[11] = "twin_fp16";
    arms[12] = "twin_cb8_expand";
    arms[13] = "twin_cb8_resident";
    printf "%-20s %2s %8s %8s %9s %9s %6s %8s %7s %7s %7s %7s %8s %7s  %s\n",
        "ARM", "N", "READ_TPS", "ANS_TPS", "READY_MB", "PEAK_MB", "SLOTS", "HITS", "MISSES", "RES_MB", "FLASH_L", "RAM_HIT", "DEC_MS", "AVG_US", "LOGITS_SHA";
    for (ai = 1; ai <= 13; ai++) {
        a = arms[ai];
        n = cnt[a] + 0;
        if (n == 0) continue;
        for (i = 1; i <= n; i++) {
            apf[i] = pf[a,i]; adc[i] = dc[a,i]; arr[i] = rr[a,i];
            ahw[i] = hw[a,i]; aht[i] = ht[a,i]; ams[i] = ms[a,i];
            armb[i] = rmb[a,i]; afl[i] = fl[a,i]; arh[i] = rh[a,i];
            adms[i] = dms[a,i]; aaus[i] = aus[a,i];
        }
        mpf[a] = median(apf, n);
        mdc[a] = median(adc, n);
        mrr[a] = median(arr, n);
        mhw[a] = median(ahw, n);
        mht[a] = median(aht, n);
        mms[a] = median(ams, n);
        mrmb[a] = median(armb, n);
        mfl[a] = median(afl, n);
        mrh[a] = median(arh, n);
        mdms[a] = median(adms, n);
        maus[a] = median(aaus, n);
        st = sha_bad[a] ? "DRIFT!" : sha[a];
        printf "%-20s %2d %8.2f %8.2f %9.1f %9.1f %6s %8.0f %7.0f %7.1f %7.0f %7.0f %8.1f %7.1f  %s\n",
            a, n, mpf[a], mdc[a], mrr[a], mhw[a], slots[a], mht[a], mms[a], mrmb[a], mfl[a], mrh[a], mdms[a], maus[a], st;
    }
    if (cnt["sink_cb8_check"] > 0 && cnt["sink_ref_check"] > 0) {
        ok1 = (sha["sink_cb8_check"] == sha["sink_ref_check"]);
        printf "\nPARITY (old GPU-LUT):    %s (cb8_check=%s vs ref_check=%s)\n",
            ok1 ? "PASS" : "FAIL", sha["sink_cb8_check"], sha["sink_ref_check"];
    }
    if (cnt["sink_cb8exp_check"] > 0 && cnt["sink_ref_check"] > 0) {
        ok2 = (sha["sink_cb8exp_check"] == sha["sink_ref_check"]);
        printf "PARITY (expand-on-load): %s (cb8exp_check=%s vs ref_check=%s)\n",
            ok2 ? "PASS" : "FAIL", sha["sink_cb8exp_check"], sha["sink_ref_check"];
    }
    if (cnt["sink_cb8res_check"] > 0 && cnt["sink_ref_check"] > 0) {
        ok2b = (sha["sink_cb8res_check"] == sha["sink_ref_check"]);
        printf "PARITY (resident-cb8):   %s (cb8res_check=%s vs ref_check=%s)\n",
            ok2b ? "PASS" : "FAIL", sha["sink_cb8res_check"], sha["sink_ref_check"];
    }
    if (cnt["sink_cb8_resident"] > 0 && cnt["sink_cb8_expand"] > 0) {
        ok3 = (sha["sink_cb8_resident"] == sha["sink_cb8_expand"]);
        printf "PARITY (timed arms):     %s (cb8_resident=%s vs cb8_expand=%s)\n",
            ok3 ? "PASS" : "FAIL", sha["sink_cb8_resident"], sha["sink_cb8_expand"];
    }
    if (cnt["sink_fp16"] > 0 && cnt["sink_cb8"] > 0) {
        r_pf = mpf["sink_cb8"] / mpf["sink_fp16"];
        r_dc = mdc["sink_cb8"] / mdc["sink_fp16"];
        printf "\nSINKGUARD CB8 (old GPU-LUT) vs FP16:      read=%.3fx (%+.2f%%)  ans=%.3fx (%+.2f%%)  peak=%+.1f MiB\n",
            r_pf, (r_pf - 1.0)*100.0, r_dc, (r_dc - 1.0)*100.0, mhw["sink_cb8"] - mhw["sink_fp16"];
    }
    if (cnt["sink_fp16"] > 0 && cnt["sink_cb8_expand"] > 0) {
        r_pf = mpf["sink_cb8_expand"] / mpf["sink_fp16"];
        r_dc = mdc["sink_cb8_expand"] / mdc["sink_fp16"];
        verdict = (r_pf >= 0.98 && r_dc >= 0.98) ? "PASS (>= 0.98x)" : "FAIL (< 0.98x)";
        printf "SINKGUARD CB8_EXPAND (r2) vs FP16:        read=%.3fx (%+.2f%%)  ans=%.3fx (%+.2f%%)  peak=%+.1f MiB  GATE=%s\n",
            r_pf, (r_pf - 1.0)*100.0, r_dc, (r_dc - 1.0)*100.0, mhw["sink_cb8_expand"] - mhw["sink_fp16"], verdict;
    }
    if (cnt["sink_fp16"] > 0 && cnt["sink_cb8_resident"] > 0) {
        r_pf = mpf["sink_cb8_resident"] / mpf["sink_fp16"];
        r_dc = mdc["sink_cb8_resident"] / mdc["sink_fp16"];
        printf "SINKGUARD CB8_RESIDENT (r3) vs FP16:      read=%.3fx (%+.2f%%)  ans=%.3fx (%+.2f%%)  peak=%+.1f MiB  resMB=%.1f  flash=%.0f  ram_hits=%.0f  dec=%.1fms (%.1fus/miss)\n",
            r_pf, (r_pf - 1.0)*100.0, r_dc, (r_dc - 1.0)*100.0, mhw["sink_cb8_resident"] - mhw["sink_fp16"],
            mrmb["sink_cb8_resident"], mfl["sink_cb8_resident"], mrh["sink_cb8_resident"], mdms["sink_cb8_resident"], maus["sink_cb8_resident"];
    }
    if (cnt["twin_fp16"] > 0 && cnt["twin_cb8_resident"] > 0) {
        r_pf = mpf["twin_cb8_resident"] / mpf["twin_fp16"];
        r_dc = mdc["twin_cb8_resident"] / mdc["twin_fp16"];
        printf "TWINPLANE CB8_RESIDENT (r3) vs FP16:      read=%.3fx (%+.2f%%)  ans=%.3fx (%+.2f%%)  peak=%+.1f MiB  resMB=%.1f  flash=%.0f  ram_hits=%.0f  dec=%.1fms\n",
            r_pf, (r_pf - 1.0)*100.0, r_dc, (r_dc - 1.0)*100.0, mhw["twin_cb8_resident"] - mhw["twin_fp16"],
            mrmb["twin_cb8_resident"], mfl["twin_cb8_resident"], mrh["twin_cb8_resident"], mdms["twin_cb8_resident"];
    }
}
' "$CSV_FILE"
echo ""
echo "Full TSV: ${CSV_FILE}"
