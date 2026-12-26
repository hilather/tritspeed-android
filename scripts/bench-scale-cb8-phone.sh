#!/bin/sh
# Interleaved, thermally-cooled Galaxy S26 benchmark: FP16 expert scales vs 8-bit scale codebooks (CB8).
#
# Measures:
#   - Prompt read speed (prefill_tps)
#   - Answer speed (decode_tps)
#   - Peak memory (VmHWM / VmRSS MiB + GPU/system MemAvailable delta)
#   - LOGITS_SHA on EVERY run (TF_VK_LOGITS_SHA=1)
#   - Optional 0-ULP on-device bit-exact check against the dequantized FP16 reference pack (--out-ref-pack)
#   - Sinkguard arm (with optional P953 ternary body) and optional Twinplane arm
#
# Speed gate: CB8 median prefill_tps and decode_tps within 2% of FP16 baseline (ratio >= 0.980).
# Runtime budget: ~12-18 min (< 25 min) with default REPS=3, COOL_SEC=45.
#
# Usage:
#   MODEL_DIR=/data/local/tmp/qwen4 \
#   SINK_FP16_PACK=/data/local/tmp/experts_ts_sinkguard_fp16.bin \
#   SINK_CB8_PACK=/data/local/tmp/experts_ts_sinkguard_cb8.bin \
#   BODY_TS=/data/local/tmp/body_ts.bin \
#   sh scripts/bench-scale-cb8-phone.sh
#
# Optional arms / controls:
#   SINK_REF_PACK=/data/local/tmp/experts_ts_sinkguard_ref_fp16.bin   # 0-ULP logits_sha parity check vs CB8
#   SINK_BC_CB8_PACK=/data/local/tmp/experts_ts_sinkguard_bc_cb8.bin  # optional BITCOS+CB8 interleaved arm
#   TWIN_FP16_PACK=/data/local/tmp/experts_ts_twinplane_fp16.bin      # optional Twinplane FP16 pack
#   TWIN_CB8_PACK=/data/local/tmp/experts_ts_twinplane_cb8.bin        # optional Twinplane CB8 pack
#   ADB="adb"                    # or "adb -s <serial>"
#   BIN_DIR=/data/local/tmp      # directory with fold8-vk-chat + libtensorfold_vulkan.so
#   REPS=3                       # interleaved pairs per model arm (ABABAB)
#   TWIN_REPS=2                  # interleaved pairs for Twinplane arm
#   MAX_TOKENS=128               # generated tokens per timed run
#   COOL_SEC=45                  # minimum cooldown seconds between runs
#   MAX_TEMP_C=36                # wait until battery temp <= MAX_TEMP_C (up to MAX_COOL_SEC)
#   MAX_COOL_SEC=90              # cap cooldown wait per gap so total time stays < 25 min
#   PREFILL_IDOT=0               # set 1 to benchmark with TF_VK_PREFILL_MOE_IDOT=1
#   CACHE_MB=5000                # TF_VK_CACHE_MB (default 5000)
#   DRY_RUN=0                    # set 1 to print commands without executing adb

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

REPS="${REPS:-3}"
TWIN_REPS="${TWIN_REPS:-2}"
MAX_TOKENS="${MAX_TOKENS:-128}"
COOL_SEC="${COOL_SEC:-45}"
MAX_TEMP_C="${MAX_TEMP_C:-36}"
MAX_COOL_SEC="${MAX_COOL_SEC:-90}"
PREFILL_CHUNK="${PREFILL_CHUNK:-512}"
PREFILL_IDOT="${PREFILL_IDOT:-0}"
CACHE_MB="${CACHE_MB:-5000}"
DRY_RUN="${DRY_RUN:-0}"

TS="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_DIR="${LOG_DIR:-/tmp/cb8_phone_bench_${TS}}"
mkdir -p "$LOG_DIR"
CSV_FILE="$LOG_DIR/results.tsv"

# Deterministic ~512-token prompt exercising both prefill (read) and decode (answer) paths.
PROMPT_JSON='[{"role":"user","content":"Summarize the architecture and memory tradeoffs of sparse Mixture-of-Experts transformers on mobile GPUs. Cover routing, expert weight caching, ternary quantization with blockwise scales, Hadamard incoherence rotations, low-rank residual sidecars, and KV cache scaling across long contexts. Keep your answer structured in six concise numbered sections with concrete technical reasoning for each stage of prompt reading and token generation."}]'

if [ -z "$SINK_FP16_PACK" ] || [ -z "$SINK_CB8_PACK" ]; then
    echo "Usage: MODEL_DIR=... SINK_FP16_PACK=... SINK_CB8_PACK=... [BODY_TS=...] [SINK_REF_PACK=...] [TWIN_FP16_PACK=... TWIN_CB8_PACK=...] sh $0" >&2
    exit 1
fi

printf "arm\trep\ttemp_c\tprefill_tps\tdecode_tps\tpeak_hwm_mb\tpeak_rss_mb\tmem_avail_drop_mb\thits\tmisses\tlogits_sha\n" > "$CSV_FILE"

device_temp_c() {
    if [ "$DRY_RUN" = "1" ]; then
        echo "32.0"
        return
    fi
    raw=$($ADB shell "dumpsys battery 2>/dev/null | grep -E 'temperature:' | head -n 1" | tr -d '\r' || true)
    tenths=$(printf "%s" "$raw" | awk '{for(i=1;i<=NF;i++) if($i ~ /^[0-9]+$/) {print $i; exit}}')
    if [ -n "${tenths:-}" ]; then
        awk -v t="$tenths" 'BEGIN{printf "%.1f", t/10.0}'
    else
        echo "NA"
    fi
}

cooldown() {
    if [ "$DRY_RUN" = "1" ]; then
        echo "[cooldown] DRY_RUN skip (${COOL_SEC}s, target <=${MAX_TEMP_C}C)"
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

run_one() {
    arm="$1"
    rep="$2"
    pack_path="$3"
    cb8_flag="$4"
    max_tok="$5"
    ts_check="$6"

    temp_c=$(device_temp_c)
    run_log="$LOG_DIR/${arm}_r${rep}.log"

    env_str="LD_LIBRARY_PATH=${BIN_DIR} TF_VK_TS_PACK=${pack_path} TF_VK_TS_SCALE_CB8=${cb8_flag}"
    env_str="${env_str} TF_VK_LOGITS_SHA=1 TF_VK_CHAT_MAX_TOKENS=${max_tok}"
    env_str="${env_str} TF_VK_CACHE_MB=${CACHE_MB} TF_VK_HMX_PREFILL=0"
    env_str="${env_str} TF_VK_PREFILL_CHUNK=${PREFILL_CHUNK} TF_VK_PREFILL_MB=1 TF_VK_PREFILL_MOE_MB=1 TF_VK_GDN_CHUNK=16"
    if [ "$PREFILL_IDOT" = "1" ]; then
        env_str="${env_str} TF_VK_PREFILL_MOE_IDOT=1"
    fi
    if [ -n "$BODY_TS" ]; then
        env_str="${env_str} TF_VK_TERNARY_BODY=${BODY_TS}"
    fi
    if [ "$ts_check" != "0" ]; then
        env_str="${env_str} TF_VK_TS_CHECK=${ts_check}"
    fi

    # Remote wrapper captures VmHWM/VmRSS peak and MemAvailable delta without using /usr/bin/time.
    remote_cmd="
ma0=\$(awk '/^MemAvailable:/{print \$2}' /proc/meminfo 2>/dev/null || echo 0)
min_ma=\$ma0
max_hwm=0
max_rss=0
${env_str} ${BIN_DIR}/fold8-vk-chat '${MODEL_DIR}' '${PROMPT_JSON}' &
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
        echo "[DRY_RUN] arm=${arm} rep=${rep} pack=${pack_path} cb8=${cb8_flag} max_tok=${max_tok} ts_check=${ts_check}"
        return 0
    fi

    $ADB shell "$remote_cmd" > "$run_log" 2>&1 || {
        echo "ERROR: run failed for arm=${arm} rep=${rep} (see ${run_log})" >&2
        tail -n 30 "$run_log" >&2 || true
        exit 1
    }

    prefill_tps=$(awk '/VK_CHAT_PROFILE/{for(i=1;i<=NF;i++) if($i ~ /^prefill_tps=/){sub(/^prefill_tps=/,"",$i); print $i}}' "$run_log" | tail -n 1)
    decode_tps=$(awk '/VK_CHAT_DONE/{for(i=1;i<=NF;i++) if($i ~ /^\([0-9]/){gsub(/^\(/,"",$i); print $i}}' "$run_log" | tail -n 1)
    hits=$(awk '/VK_CHAT_DONE/{for(i=1;i<=NF;i++) if($i ~ /^hits=/){sub(/^hits=/,"",$i); print $i}}' "$run_log" | tail -n 1)
    misses=$(awk '/VK_CHAT_DONE/{for(i=1;i<=NF;i++) if($i ~ /^misses=/){sub(/^misses=/,"",$i); print $i}}' "$run_log" | tail -n 1)
    lsha=$(awk '/VK_CHAT_DONE/{for(i=1;i<=NF;i++) if($i ~ /^logits_sha=/){sub(/^logits_sha=/,"",$i); print $i}}' "$run_log" | tail -n 1)
    hwm_kb=$(awk '/CB8_BENCH_MEM/{for(i=1;i<=NF;i++) if($i ~ /^hwm_kb=/){sub(/^hwm_kb=/,"",$i); print $i}}' "$run_log" | tail -n 1)
    rss_kb=$(awk '/CB8_BENCH_MEM/{for(i=1;i<=NF;i++) if($i ~ /^rss_kb=/){sub(/^rss_kb=/,"",$i); print $i}}' "$run_log" | tail -n 1)
    drop_kb=$(awk '/CB8_BENCH_MEM/{for(i=1;i<=NF;i++) if($i ~ /^ma_drop_kb=/){sub(/^ma_drop_kb=/,"",$i); print $i}}' "$run_log" | tail -n 1)

    prefill_tps="${prefill_tps:-NA}"
    decode_tps="${decode_tps:-NA}"
    hits="${hits:-0}"
    misses="${misses:-0}"
    lsha="${lsha:-MISSING}"
    hwm_mb=$(awk -v k="${hwm_kb:-0}" 'BEGIN{printf "%.1f", k/1024.0}')
    rss_mb=$(awk -v k="${rss_kb:-0}" 'BEGIN{printf "%.1f", k/1024.0}')
    drop_mb=$(awk -v k="${drop_kb:-0}" 'BEGIN{printf "%.1f", k/1024.0}')

    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
        "$arm" "$rep" "$temp_c" "$prefill_tps" "$decode_tps" "$hwm_mb" "$rss_mb" "$drop_mb" "$hits" "$misses" "$lsha" >> "$CSV_FILE"
    printf "  %-18s rep=%-2s T=%-4sC  read=%-7s tok/s  ans=%-6s tok/s  HWM=%-7s MiB  drop=%-7s MiB  hits/miss=%s/%s  LOGITS_SHA=%s\n" \
        "$arm" "$rep" "$temp_c" "$prefill_tps" "$decode_tps" "$hwm_mb" "$drop_mb" "$hits" "$misses" "$lsha"

    if [ "$ts_check" != "0" ]; then
        if grep -q "VK_TS_CHECK.*FAIL\|CORRUPT_RECORD" "$run_log"; then
            echo "ERROR: VK_TS_CHECK failed on arm=${arm} (see ${run_log})" >&2
            exit 1
        fi
    fi
}

echo "=== CB8 Scale Codebook Phone Benchmark (${TS}) ==="
echo "Logs: ${LOG_DIR}"
echo "Model: ${MODEL_DIR}  Body: ${BODY_TS:-Q4_default}  IDOT=${PREFILL_IDOT}  Cache=${CACHE_MB}MB"
echo ""

# 0. Quick CPU-reference check (TS_CHECK=2) + optional 0-ULP parity check vs --out-ref-pack
echo "--- Phase 0: On-device correctness (TS_CHECK=2 & LOGITS_SHA parity) ---"
run_one "sink_cb8_check" "0" "$SINK_CB8_PACK" "1" "16" "2"
if [ -n "$SINK_REF_PACK" ]; then
    run_one "sink_ref_check" "0" "$SINK_REF_PACK" "0" "16" "2"
fi
if [ -n "$SINK_BC_CB8_PACK" ]; then
    run_one "sink_bccb8_check" "0" "$SINK_BC_CB8_PACK" "1" "16" "2"
fi
cooldown

# 1. Sinkguard interleaved ABAB... (plus optional BITCOS+CB8 arm)
echo ""
echo "--- Phase 1: Sinkguard interleaved A/B (REPS=${REPS}, MAX_TOKENS=${MAX_TOKENS}) ---"
i=1
while [ "$i" -le "$REPS" ]; do
    if [ $((i % 2)) -eq 1 ]; then
        run_one "sink_fp16" "$i" "$SINK_FP16_PACK" "0" "$MAX_TOKENS" "0"
        cooldown
        run_one "sink_cb8" "$i" "$SINK_CB8_PACK" "1" "$MAX_TOKENS" "0"
        cooldown
        if [ -n "$SINK_BC_CB8_PACK" ]; then
            run_one "sink_bc_cb8" "$i" "$SINK_BC_CB8_PACK" "1" "$MAX_TOKENS" "0"
            cooldown
        fi
    else
        if [ -n "$SINK_BC_CB8_PACK" ]; then
            run_one "sink_bc_cb8" "$i" "$SINK_BC_CB8_PACK" "1" "$MAX_TOKENS" "0"
            cooldown
        fi
        run_one "sink_cb8" "$i" "$SINK_CB8_PACK" "1" "$MAX_TOKENS" "0"
        cooldown
        run_one "sink_fp16" "$i" "$SINK_FP16_PACK" "0" "$MAX_TOKENS" "0"
        cooldown
    fi
    i=$((i + 1))
done

# 2. Optional Twinplane interleaved A/B
if [ -n "$TWIN_FP16_PACK" ] && [ -n "$TWIN_CB8_PACK" ]; then
    echo ""
    echo "--- Phase 2: Twinplane interleaved A/B (TWIN_REPS=${TWIN_REPS}, MAX_TOKENS=${MAX_TOKENS}) ---"
    i=1
    while [ "$i" -le "$TWIN_REPS" ]; do
        if [ $((i % 2)) -eq 1 ]; then
            run_one "twin_fp16" "$i" "$TWIN_FP16_PACK" "0" "$MAX_TOKENS" "0"
            cooldown
            run_one "twin_cb8" "$i" "$TWIN_CB8_PACK" "1" "$MAX_TOKENS" "0"
            cooldown
        else
            run_one "twin_cb8" "$i" "$TWIN_CB8_PACK" "1" "$MAX_TOKENS" "0"
            cooldown
            run_one "twin_fp16" "$i" "$TWIN_FP16_PACK" "0" "$MAX_TOKENS" "0"
            cooldown
        fi
        i=$((i + 1))
    done
fi

if [ "$DRY_RUN" = "1" ]; then
    echo "DRY_RUN complete."
    exit 0
fi

echo ""
echo "=== Summary (medians & 2% speed gate) ==="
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
    hw[a, k] = $6 + 0.0;
    dr[a, k] = $8 + 0.0;
    if (k == 1) sha[a] = $11;
    else if (sha[a] != $11) sha_bad[a] = 1;
}
END {
    arms[1] = "sink_fp16"; arms[2] = "sink_cb8"; arms[3] = "sink_bc_cb8";
    arms[4] = "twin_fp16"; arms[5] = "twin_cb8";
    printf "%-14s %4s %10s %10s %10s %10s  %s\n", "ARM", "N", "READ_TPS", "ANS_TPS", "HWM_MiB", "DROP_MiB", "LOGITS_SHA";
    for (ai = 1; ai <= 5; ai++) {
        a = arms[ai];
        n = cnt[a] + 0;
        if (n == 0) continue;
        for (i = 1; i <= n; i++) { apf[i] = pf[a,i]; adc[i] = dc[a,i]; ahw[i] = hw[a,i]; adr[i] = dr[a,i]; }
        mpf[a] = median(apf, n);
        mdc[a] = median(adc, n);
        mhw[a] = median(ahw, n);
        mdr[a] = median(adr, n);
        st = sha_bad[a] ? "DRIFT!" : sha[a];
        printf "%-14s %4d %10.2f %10.2f %10.1f %10.1f  %s\n", a, n, mpf[a], mdc[a], mhw[a], mdr[a], st;
    }
    if (cnt["sink_cb8_check"] > 0 && cnt["sink_ref_check"] > 0) {
        if (sha["sink_cb8_check"] == sha["sink_ref_check"])
            printf "\nPARITY: PASS (sink_cb8_check == sink_ref_check, LOGITS_SHA=%s)\n", sha["sink_cb8_check"];
        else
            printf "\nPARITY: FAIL (cb8=%s != ref=%s)\n", sha["sink_cb8_check"], sha["sink_ref_check"];
    }
    if (cnt["sink_fp16"] > 0 && cnt["sink_cb8"] > 0) {
        r_pf = mpf["sink_cb8"] / mpf["sink_fp16"];
        r_dc = mdc["sink_cb8"] / mdc["sink_fp16"];
        d_hw = mhw["sink_cb8"] - mhw["sink_fp16"];
        verdict = (r_pf >= 0.98 && r_dc >= 0.98) ? "PASS (within 2%)" : "FAIL (>2% slowdown)";
        printf "\nSINKGUARD CB8 vs FP16: read=%.3fx (%+.2f%%)  ans=%.3fx (%+.2f%%)  HWM=%+.1f MiB  GATE=%s\n",
            r_pf, (r_pf - 1.0)*100.0, r_dc, (r_dc - 1.0)*100.0, d_hw, verdict;
    }
    if (cnt["twin_fp16"] > 0 && cnt["twin_cb8"] > 0) {
        r_pf = mpf["twin_cb8"] / mpf["twin_fp16"];
        r_dc = mdc["twin_cb8"] / mdc["twin_fp16"];
        d_hw = mhw["twin_cb8"] - mhw["twin_fp16"];
        verdict = (r_pf >= 0.98 && r_dc >= 0.98) ? "PASS (within 2%)" : "FAIL (>2% slowdown)";
        printf "TWINPLANE CB8 vs FP16: read=%.3fx (%+.2f%%)  ans=%.3fx (%+.2f%%)  HWM=%+.1f MiB  GATE=%s\n",
            r_pf, (r_pf - 1.0)*100.0, r_dc, (r_dc - 1.0)*100.0, d_hw, verdict;
    }
}
' "$CSV_FILE"
echo ""
echo "Full TSV: ${CSV_FILE}"
