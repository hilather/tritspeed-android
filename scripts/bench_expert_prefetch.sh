#!/usr/bin/env bash
# Interleaved Galaxy S26 phone benchmark for exact expert prefetch (Spec §4 & §5).
#
# Covers:
#   - Twinplane (all 5 arms: pf=0, today/4.1, queue/4.2, d2+fullchain/4.3, xstep/4.4)
#   - Sinkguard (no-regression check: pf=0, today, queue, full stack)
#   - Fixed short (thinking off), thinking (high), and document prompts (zero private eval text)
#   - LOGITS_SHA=1 on every run with automatic bit-exact match verification vs pf=0
#   - Optional M2 binary route trace capture (TF_VK_ROUTE_TRACE) for Spec §3.4 phone-vs-Dell check
#
# Estimated total runtime: ~15-20 minutes (under 25 min budget).
# Usage:
#   bash scripts/bench_expert_prefetch.sh [--out-dir DIR] [--skip-sinkguard] [--no-trace]
set -euo pipefail

ADB="${ADB:-adb}"
DEVICE_BIN="${DEVICE_BIN:-/data/local/tmp/fold8-vk-chat}"
DEVICE_LIB_DIR="${DEVICE_LIB_DIR:-/data/local/tmp}"
DEVICE_TMP="${DEVICE_TMP:-/data/local/tmp/pf_bench}"

# Model paths on device (override via env vars to match your phone layout)
TP_MODEL_DIR="${TP_MODEL_DIR:-/data/local/tmp/qwen4_model}"
TP_TS_PACK="${TP_TS_PACK:-/data/local/tmp/twinplane_experts_ts.bin}"
TP_BODY_PACK="${TP_BODY_PACK:-/data/local/tmp/p953_body_ts.bin}"
TP_LORA="${TP_LORA:-/data/local/tmp/twinplane_r1_lora.tflr}"
TP_HERETIC="${TP_HERETIC:-/data/local/tmp/heretic.tshe}"

SG_MODEL_DIR="${SG_MODEL_DIR:-/data/local/tmp/qwen4_model}"
SG_TS_PACK="${SG_TS_PACK:-/data/local/tmp/sinkguard_experts_ts.bin}"
SG_BODY_PACK="${SG_BODY_PACK:-$TP_BODY_PACK}"
SG_LORA="${SG_LORA:-/data/local/tmp/sinkguard_lora.tflr}"
SG_HERETIC="${SG_HERETIC:-$TP_HERETIC}"

COOL_SEC="${COOL_SEC:-20}"
MAX_BATT_C="${MAX_BATT_C:-38}"
RUN_SINKGUARD=1
CAPTURE_TRACE=1
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="bench_expert_prefetch_${STAMP}"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --skip-sinkguard) RUN_SINKGUARD=0; shift ;;
        --no-trace) CAPTURE_TRACE=0; shift ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [ -e "$OUT_DIR" ] && [ -n "$(ls -A "$OUT_DIR" 2>/dev/null || true)" ]; then
    echo "REFUSE: output directory $OUT_DIR already exists and is non-empty." >&2
    exit 1
fi
mkdir -p "$OUT_DIR/logs"

RESULTS_TSV="$OUT_DIR/results.tsv"
printf 'model\tprompt\tarm\tgenerated\tdecode_ms\ttok_s\tms_per_tok\tstep_ms\tdemand_ms\twait_on_pf_ms\tmisses_step\tpf_loads_step\tpf_used\tpf_wasted\tpf_late\tsubmits_step\tlogits_sha\tsha_ok\n' > "$RESULTS_TSV"

# Fixed public prompts (short, thinking, document; no private eval text).
MSG_SHORT='[{"role":"user","content":"Explain in four concise bullet points how a hash table resolves collisions using open addressing vs separate chaining."}]'
MSG_THINK='[{"role":"user","content":"A small warehouse has 3 shelves holding red, blue, and green crates. Shelf A holds twice as many red crates as Shelf B holds blue crates. Shelf C holds 5 more green crates than Shelf B holds blue crates. Together there are 37 crates and Shelf B has only blue crates. Find the number of crates on each shelf and verify your answer."}]'
DOC_TEXT="System Architecture Note: Modular Storage Telemetry Pipeline. Section 1 Overview: The telemetry collector ingests append-only binary frames from sixteen sensor nodes over a shared serial bus running at 2 Mbps. Each frame contains a 16-byte header (magic, sequence number, monotonic microsecond timestamp, payload byte count, and CRC-32C checksum) followed by up to 1024 bytes of quantized readings. Section 2 Buffering: Incoming frames land in a lock-free ring buffer sized at 8 MiB in host RAM. A dedicated writer thread flushes 256 KiB aligned extents to flash storage using direct I/O to avoid polluting the operating system page cache. If flash write latency spikes above 40 ms, the ring absorbs up to 32 seconds of peak sensor traffic before asserting backpressure. Section 3 Compaction: Every hour, a background worker merges six 10-minute segment files into a single indexed archive. The archive header stores per-sensor min, max, and 64-entry skip offsets so range queries read at most two 4 KiB pages per sensor per hour. Corrupt frames fail CRC validation and are isolated in a quarantine log without interrupting live ingestion. Section 4 Power and Thermal Policy: On battery power below 20 percent, compaction is deferred until external power is attached, and the sampling cadence halves from 200 Hz to 100 Hz while preserving exact frame timestamps. On thermal excursion above 65 C, the collector switches to burst-sleep mode: active for 500 ms, sleeping for 1500 ms, guaranteeing deterministic recovery."
MSG_DOC="[{\"role\":\"user\",\"content\":\"Read the following engineering note carefully and answer: (1) How many seconds of peak traffic can the RAM ring buffer absorb during a flash latency spike? (2) What two actions happen when battery falls below 20 percent? (3) At most how many 4 KiB pages per sensor per hour does an archived range query read?\\n\\n${DOC_TEXT}\"}]"

wait_cool() {
    if [ "$COOL_SEC" -gt 0 ]; then
        sleep "$COOL_SEC"
    fi
    local tries=0
    while [ "$tries" -lt 12 ]; do
        local temp_raw
        temp_raw=$("$ADB" shell "cat /sys/class/power_supply/battery/temp 2>/dev/null || echo 300" | tr -d '\r\n')
        local temp_c=$(( temp_raw / 10 ))
        if [ "$temp_c" -le "$MAX_BATT_C" ]; then
            break
        fi
        echo "  [cool] battery=${temp_c}C > ${MAX_BATT_C}C; waiting 15s..."
        sleep 15
        tries=$((tries + 1))
    done
}

build_model_env() {
    local model="$1"
    local ts_pack body_pack lora_p heretic_p
    if [ "$model" = "twinplane" ]; then
        ts_pack="$TP_TS_PACK"
        body_pack="$TP_BODY_PACK"
        lora_p="$TP_LORA"
        heretic_p="$TP_HERETIC"
    else
        ts_pack="$SG_TS_PACK"
        body_pack="$SG_BODY_PACK"
        lora_p="$SG_LORA"
        heretic_p="$SG_HERETIC"
    fi
    local env_str="LD_LIBRARY_PATH=$DEVICE_LIB_DIR TF_VK_TS_PACK=$ts_pack TF_VK_STEP_TIMING=1 TF_VK_LOGITS_SHA=1"
    if [ -n "$body_pack" ]; then env_str="$env_str TF_VK_TERNARY_BODY=$body_pack"; fi
    if [ -n "$lora_p" ]; then env_str="$env_str TF_VK_LORA=$lora_p"; fi
    if [ -n "$heretic_p" ]; then env_str="$env_str TF_VK_HERETIC_EDIT=$heretic_p"; fi
    printf '%s' "$env_str"
}

arm_env_flags() {
    local arm="$1"
    case "$arm" in
        A_pf0)
            printf 'TF_VK_PF_MAX=0 TF_VK_PF_QUEUE=0 TF_VK_PF_D2=0 TF_VK_PF_FULL_CHAIN=0 TF_VK_PF_XSTEP=0'
            ;;
        B_today)
            printf 'TF_VK_PF_MAX=2 TF_VK_PF_QUEUE=0 TF_VK_PF_D2=0 TF_VK_PF_FULL_CHAIN=0 TF_VK_PF_XSTEP=0'
            ;;
        C_queue)
            printf 'TF_VK_PF_MAX=3 TF_VK_PF_QUEUE=1 TF_VK_PF_BATCHES=3 TF_VK_PF_D2=0 TF_VK_PF_FULL_CHAIN=0 TF_VK_PF_XSTEP=0'
            ;;
        D_d2)
            printf 'TF_VK_PF_MAX=3 TF_VK_PF_QUEUE=1 TF_VK_PF_BATCHES=3 TF_VK_PF_D2=1 TF_VK_PF_D2_MAX=2 TF_VK_PF_FULL_CHAIN=1 TF_VK_PF_XSTEP=0'
            ;;
        E_xstep)
            printf 'TF_VK_PF_MAX=3 TF_VK_PF_QUEUE=1 TF_VK_PF_BATCHES=3 TF_VK_PF_D2=1 TF_VK_PF_D2_MAX=2 TF_VK_PF_FULL_CHAIN=1 TF_VK_PF_XSTEP=1'
            ;;
        *)
            echo "Unknown arm: $arm" >&2
            exit 2
            ;;
    esac
}

prompt_payload() {
    case "$1" in
        short)    printf '%s' "$MSG_SHORT" ;;
        thinking) printf '%s' "$MSG_THINK" ;;
        document) printf '%s' "$MSG_DOC" ;;
    esac
}

prompt_env_flags() {
    case "$1" in
        short)    printf 'TF_VK_MAX_TOKENS=128 TF_VK_THINK=off' ;;
        thinking) printf 'TF_VK_MAX_TOKENS=256 TF_VK_THINK=high' ;;
        document) printf 'TF_VK_MAX_TOKENS=96 TF_VK_THINK=off TF_VK_PREFILL_CHUNK=512' ;;
    esac
}

declare -A REF_SHA
SHA_FAILURES=0

run_one() {
    local model="$1"
    local prompt="$2"
    local arm="$3"
    local extra_env="${4:-}"

    local mdir
    if [ "$model" = "twinplane" ]; then mdir="$TP_MODEL_DIR"; else mdir="$SG_MODEL_DIR"; fi

    local base_env arm_env p_env msg_json
    base_env="$(build_model_env "$model")"
    arm_env="$(arm_env_flags "$arm")"
    p_env="$(prompt_env_flags "$prompt")"
    msg_json="$(prompt_payload "$prompt")"

    local logf="$OUT_DIR/logs/${model}_${prompt}_${arm}.log"
    echo "[run] model=${model} prompt=${prompt} arm=${arm}"
    wait_cool

    # Write prompt JSON to a device file to avoid shell quoting hazards over adb
    local dev_msg="$DEVICE_TMP/msg_${model}_${prompt}.json"
    "$ADB" shell "mkdir -p '$DEVICE_TMP'"
    printf '%s' "$msg_json" > "$OUT_DIR/logs/tmp_msg.json"
    "$ADB" push "$OUT_DIR/logs/tmp_msg.json" "$dev_msg" >/dev/null

    "$ADB" shell "MSG=\$(cat '$dev_msg'); $base_env $arm_env $p_env $extra_env '$DEVICE_BIN' '$mdir' \"\$MSG\"" \
        > "$logf" 2>&1 || true

    # Parse VK_CHAT_DONE and the last VK_STEP_TIMING line
    local done_line step_line
    done_line="$(grep 'VK_CHAT_DONE' "$logf" | tail -n 1 || true)"
    step_line="$(grep 'VK_STEP_TIMING' "$logf" | tail -n 1 || true)"

    if [ -z "$done_line" ]; then
        echo "  ERROR: missing VK_CHAT_DONE in $logf" >&2
        SHA_FAILURES=$((SHA_FAILURES + 1))
        return
    fi

    local gen dec_ms tok_s ms_tok sha
    gen="$(printf '%s\n' "$done_line" | sed -n 's/.*generated=\([0-9]*\).*/\1/p')"
    dec_ms="$(printf '%s\n' "$done_line" | sed -n 's/.*decode_ms=\([0-9]*\).*/\1/p')"
    tok_s="$(printf '%s\n' "$done_line" | sed -n 's/.*(\([0-9.]*\) tok\/s).*/\1/p')"
    sha="$(printf '%s\n' "$done_line" | sed -n 's/.*logits_sha=\([0-9a-fA-F]*\).*/\1/p')"
    ms_tok="$(awk -v t="${tok_s:-0}" 'BEGIN{if(t>0) printf "%.2f", 1000.0/t; else printf "0.00"}')"

    local st_tot st_dem st_wpf st_miss st_pfl st_pfu st_pfw st_pflat st_sub
    st_tot="$(printf '%s\n' "$step_line" | sed -n 's/.*total=\([0-9.]*\).*/\1/p')"
    st_dem="$(printf '%s\n' "$step_line" | sed -n 's/.*demand=\([0-9.]*\).*/\1/p')"
    st_wpf="$(printf '%s\n' "$step_line" | sed -n 's/.*wait_on_pf_ms=\([0-9.]*\).*/\1/p')"
    st_miss="$(printf '%s\n' "$step_line" | sed -n 's/.*demand_misses_per_step=\([0-9.]*\).*/\1/p')"
    st_pfl="$(printf '%s\n' "$step_line" | sed -n 's/.*prefetch_loads_per_step=\([0-9.]*\).*/\1/p')"
    st_pfu="$(printf '%s\n' "$step_line" | sed -n 's/.*pf_used=\([0-9.]*\).*/\1/p')"
    st_pfw="$(printf '%s\n' "$step_line" | sed -n 's/.*pf_wasted=\([0-9.]*\).*/\1/p')"
    st_pflat="$(printf '%s\n' "$step_line" | sed -n 's/.*pf_late=\([0-9.]*\).*/\1/p')"
    st_sub="$(printf '%s\n' "$step_line" | sed -n 's/.*submits_per_step=\([0-9.]*\).*/\1/p')"

    local key="${model}:${prompt}"
    local sha_ok="REF"
    if [ -z "${REF_SHA[$key]:-}" ]; then
        REF_SHA[$key]="$sha"
        if [ "$arm" != "A_pf0" ]; then
            sha_ok="FIRST"
        fi
    else
        if [ "$sha" = "${REF_SHA[$key]}" ]; then
            sha_ok="MATCH"
        else
            sha_ok="MISMATCH"
            SHA_FAILURES=$((SHA_FAILURES + 1))
            echo "  FAIL: LOGITS_SHA mismatch on ${key} arm=${arm}: got=${sha} expected=${REF_SHA[$key]}" >&2
        fi
    fi

    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$model" "$prompt" "$arm" "${gen:-0}" "${dec_ms:-0}" "${tok_s:-0}" "$ms_tok" \
        "${st_tot:-0}" "${st_dem:-0}" "${st_wpf:-0}" "${st_miss:-0}" "${st_pfl:-0}" \
        "${st_pfu:-0}" "${st_pfw:-0}" "${st_pflat:-0}" "${st_sub:-0}" "${sha:-none}" "$sha_ok" \
        >> "$RESULTS_TSV"

    echo "  -> tok/s=${tok_s:-0} (${ms_tok} ms/tok) demand=${st_dem:-0}ms wait_pf=${st_wpf:-0}ms pf_used=${st_pfu:-0} wasted=${st_pfw:-0} late=${st_pflat:-0} sha=${sha:-none} [${sha_ok}]"
}

echo "=== Exact Expert Prefetch Phone Benchmark (out=$OUT_DIR) ==="
"$ADB" devices

# 1. Twinplane: Latin-shifted interleaved order across short, thinking, document (15 runs, ~8 min)
echo "--- Twinplane: short (interleaved A, B, C, D, E) ---"
for arm in A_pf0 B_today C_queue D_d2 E_xstep; do
    run_one twinplane short "$arm"
done

echo "--- Twinplane: thinking (interleaved B, C, D, E, A) ---"
for arm in B_today C_queue D_d2 E_xstep A_pf0; do
    run_one twinplane thinking "$arm"
done

echo "--- Twinplane: document (interleaved C, D, E, A, B) ---"
for arm in C_queue D_d2 E_xstep A_pf0 B_today; do
    run_one twinplane document "$arm"
done

# 2. Sinkguard no-regression check (interleaved across all 3 prompts, 12 runs, ~6 min)
if [ "$RUN_SINKGUARD" -eq 1 ]; then
    echo "--- Sinkguard: short (interleaved A, B, C, E) ---"
    for arm in A_pf0 B_today C_queue E_xstep; do
        run_one sinkguard short "$arm"
    done
    echo "--- Sinkguard: thinking (interleaved B, C, E, A) ---"
    for arm in B_today C_queue E_xstep A_pf0; do
        run_one sinkguard thinking "$arm"
    done
    echo "--- Sinkguard: document (interleaved C, E, A, B) ---"
    for arm in C_queue E_xstep A_pf0 B_today; do
        run_one sinkguard document "$arm"
    done
fi

# 3. Optional Spec §3.4 M2 binary route trace capture on twinplane (1 short run, ~20s)
if [ "$CAPTURE_TRACE" -eq 1 ]; then
    echo "--- Capturing M2 binary route trace (TFVRT2) for Spec §3.4 phone-vs-Dell check ---"
    DEV_TRACE="$DEVICE_TMP/route_trace_m2_${STAMP}.bin"
    run_one twinplane thinking D_d2 "TF_VK_ROUTE_TRACE_M2=$DEV_TRACE"
    "$ADB" pull "$DEV_TRACE" "$OUT_DIR/phone_m2_trace_${STAMP}.bin" || true
fi

# Generate clean Markdown summary table
SUMMARY_MD="$OUT_DIR/summary.md"
{
    echo "# Phone Expert Prefetch Benchmark Summary ($STAMP)"
    echo ""
    echo "| Model | Prompt | Arm | tok/s | ms/tok | Step ms | Demand ms | Wait-PF ms | Miss/step | PF used | PF wasted | PF late | Submits | LOGITS_SHA | Match |"
    echo "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"
    tail -n +2 "$RESULTS_TSV" | awk -F'\t' '{printf "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | `%s` | %s |\n", $1,$2,$3,$6,$7,$8,$9,$10,$11,$13,$14,$15,$16,$17,$18}'
} > "$SUMMARY_MD"

echo ""
cat "$SUMMARY_MD"

if [ "$SHA_FAILURES" -gt 0 ]; then
    echo "FAILED: $SHA_FAILURES LOGITS_SHA mismatch(es) or incomplete runs detected!" >&2
    exit 1
fi
echo "ALL RUNS PASSED WITH BIT-IDENTICAL LOGITS_SHA!"
