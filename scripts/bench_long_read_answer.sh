#!/usr/bin/env bash
# Interleaved, cooled Galaxy S26 phone benchmark for Long-Read Answer Speedup:
#   1. Exact Split-KV decode attention (TF_VK_SPLIT_KV=1)
#   2. Post-prefill expert cache re-warm & decode-hot protection (TF_VK_REWARM=1)
#
# Coverage:
#   - Models: Twinplane (all 4 arms: base, split_kv, rewarm, both across short, 2k, 4k)
#             + Sinkguard no-regression check (base vs both across short, 2k, 4k; --full-sinkguard for all 4)
#   - Interleaved Latin-shifted arm order per workload + battery thermal cooling (< 25 min total)
#   - Strict LOGITS_SHA=1 verification: every arm MUST match base bit-for-bit
#   - Reports: answer tok/s, attn_ms, misses/step, ufs_io_ms, draft acceptance (%), LOGITS_SHA
#
# Usage:
#   bash scripts/bench_long_read_answer.sh [--out-dir DIR] [--skip-sinkguard] [--full-sinkguard]
set -euo pipefail

ADB="${ADB:-adb}"
DEVICE_BIN="${DEVICE_BIN:-/data/local/tmp/fold8-vk-chat}"
DEVICE_LIB_DIR="${DEVICE_LIB_DIR:-/data/local/tmp}"
DEVICE_TMP="${DEVICE_TMP:-/data/local/tmp/lr_answer_bench}"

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
MAX_TOKENS="${MAX_TOKENS:-96}"
MAX_CTX="${MAX_CTX:-4608}"
RUN_SINKGUARD=1
FULL_SINKGUARD=0
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="bench_long_read_answer_${STAMP}"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --skip-sinkguard) RUN_SINKGUARD=0; shift ;;
        --full-sinkguard) FULL_SINKGUARD=1; shift ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [ -e "$OUT_DIR" ] && [ -n "$(ls -A "$OUT_DIR" 2>/dev/null || true)" ]; then
    echo "REFUSE: output directory $OUT_DIR already exists and is non-empty." >&2
    exit 1
fi
mkdir -p "$OUT_DIR/logs" "$OUT_DIR/prompts"

RESULTS_TSV="$OUT_DIR/results.tsv"
printf 'model\tworkload\tarm\tprefill_toks\tgenerated\tdecode_ms\ttok_s\tattn_ms\tmisses_step\tufs_io_ms\tmtp_acc\tmtp_pct\trewarm_issued\tlogits_sha\tsha_ok\n' > "$RESULTS_TSV"

# Generate deterministic public prompts:
#   - short:  ~36 tokens (volcanic islands baseline question)
#   - read2k: ~2,000 tokens of structured public technical notes + volcanic islands question
#   - read4k: ~4,000 tokens of structured public technical notes + volcanic islands question
generate_prompts() {
    local p_short="$OUT_DIR/prompts/short.json"
    local p_2k="$OUT_DIR/prompts/read2k.json"
    local p_4k="$OUT_DIR/prompts/read4k.json"

    printf '%s' '[{"role":"user","content":"Explain clearly in three concise sentences how volcanic islands form on the ocean floor."}]' > "$p_short"

    local para="Field Survey Record: Bathymetric and seismic station logs from mid-ocean ridge transects record basaltic crust thickness between six and seven kilometers, with hydrothermal vent plumes rising up to three hundred meters above axial fissures. Automated profiling floats sample salinity, dissolved oxygen, and potential temperature every six hours across abyssal plains while acoustic transponders measure seafloor spreading rates in millimeters per year. Sediment cores recovered near seamount flanks show alternating layers of pelagic ooze, hyaloclastite glass shards, and vesicular lava fragments deposited over successive eruptive cycles. Magnetometer arrays towed along parallel tracklines reveal symmetric polarity stripes locked into cooling magma as tectonic plates diverge from spreading centers."

    local body2k=""
    local i=1
    while [ "$i" -le 15 ]; do
        body2k="${body2k}Section ${i}. ${para} "
        i=$((i + 1))
    done
    printf '[{"role":"user","content":"Background oceanography survey notes:\\n\\n%s\\n\\nBased on general geology and the notes above, explain clearly in three concise sentences how volcanic islands form on the ocean floor."}]' "$body2k" > "$p_2k"

    local body4k=""
    i=1
    while [ "$i" -le 31 ]; do
        body4k="${body4k}Section ${i}. ${para} "
        i=$((i + 1))
    done
    printf '[{"role":"user","content":"Extended oceanography survey notes:\\n\\n%s\\n\\nBased on general geology and the notes above, explain clearly in three concise sentences how volcanic islands form on the ocean floor."}]' "$body4k" > "$p_4k"
}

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
    local heat_file="$DEVICE_TMP/decode_heat_${model}.bin"
    local env_str="LD_LIBRARY_PATH=$DEVICE_LIB_DIR TF_VK_TS_PACK=$ts_pack TF_VK_MAX_CTX=$MAX_CTX TF_VK_PREFILL_CHUNK=512 TF_VK_THINK=off TF_VK_MAX_TOKENS=$MAX_TOKENS TF_VK_STEP_TIMING=1 TF_VK_GPU_PROF=1 TF_VK_LOGITS_SHA=1 TF_VK_PIN_PCT=0 TF_VK_HEAT_FILE=$heat_file"
    if [ -n "$body_pack" ]; then env_str="$env_str TF_VK_TERNARY_BODY=$body_pack"; fi
    if [ -n "$lora_p" ]; then env_str="$env_str TF_VK_LORA=$lora_p"; fi
    if [ -n "$heretic_p" ]; then env_str="$env_str TF_VK_HERETIC_EDIT=$heretic_p"; fi
    printf '%s' "$env_str"
}

arm_env_flags() {
    local arm="$1"
    case "$arm" in
        base)
            printf 'TF_VK_SPLIT_KV=0 TF_VK_REWARM=0 TF_VK_PF_QUEUE=0 TF_VK_PF_D2=0 TF_VK_PF_XSTEP=0'
            ;;
        split_kv)
            printf 'TF_VK_SPLIT_KV=1 TF_VK_SPLIT_KV_MIN_CTX=512 TF_VK_SPLIT_KV_CHUNK=64 TF_VK_REWARM=0 TF_VK_PF_QUEUE=0 TF_VK_PF_D2=0 TF_VK_PF_XSTEP=0'
            ;;
        rewarm)
            printf 'TF_VK_SPLIT_KV=0 TF_VK_REWARM=1 TF_VK_REWARM_MIN_CTX=512 TF_VK_REWARM_MAX=256 TF_VK_REWARM_PROTECT_PCT=40 TF_VK_PF_QUEUE=1 TF_VK_PF_D2=1 TF_VK_PF_XSTEP=1'
            ;;
        both)
            printf 'TF_VK_SPLIT_KV=1 TF_VK_SPLIT_KV_MIN_CTX=512 TF_VK_SPLIT_KV_CHUNK=64 TF_VK_REWARM=1 TF_VK_REWARM_MIN_CTX=512 TF_VK_REWARM_MAX=256 TF_VK_REWARM_PROTECT_PCT=40 TF_VK_PF_QUEUE=1 TF_VK_PF_D2=1 TF_VK_PF_XSTEP=1'
            ;;
        *)
            echo "Unknown arm: $arm" >&2
            exit 2
            ;;
    esac
}

seed_decode_heat() {
    local model="$1"
    local mdir
    if [ "$model" = "twinplane" ]; then mdir="$TP_MODEL_DIR"; else mdir="$SG_MODEL_DIR"; fi
    local base_env
    base_env="$(build_model_env "$model")"
    local dev_msg="$DEVICE_TMP/msg_short.json"
    local seed_log="$OUT_DIR/logs/${model}_seed_heat.log"
    echo "[seed] model=${model} populating decode heat file via short warm-up..."
    "$ADB" shell "MSG=\$(cat '$dev_msg'); $base_env TF_VK_MAX_TOKENS=64 TF_VK_GPU_PROF=0 TF_VK_REWARM=1 '$DEVICE_BIN' '$mdir' \"\$MSG\"" \
        > "$seed_log" 2>&1 || true
    # Preserve an immutable baseline snapshot of the seeded heat file to restore before every timed run.
    "$ADB" shell "cp '$DEVICE_TMP/decode_heat_${model}.bin' '$DEVICE_TMP/decode_heat_${model}.seed.bin' 2>/dev/null || true"
}

declare -A REF_SHA
SHA_FAILURES=0

run_one() {
    local model="$1"
    local workload="$2"
    local arm="$3"

    local mdir
    if [ "$model" = "twinplane" ]; then mdir="$TP_MODEL_DIR"; else mdir="$SG_MODEL_DIR"; fi

    local base_env arm_env
    base_env="$(build_model_env "$model")"
    arm_env="$(arm_env_flags "$arm")"

    local logf="$OUT_DIR/logs/${model}_${workload}_${arm}.log"
    echo "[run] model=${model} workload=${workload} arm=${arm}"
    wait_cool

    # Restore identical seeded decode heat file before each run so every arm starts from identical disk state.
    "$ADB" shell "cp '$DEVICE_TMP/decode_heat_${model}.seed.bin' '$DEVICE_TMP/decode_heat_${model}.bin' 2>/dev/null || true"

    local dev_msg="$DEVICE_TMP/msg_${workload}.json"
    "$ADB" shell "MSG=\$(cat '$dev_msg'); $base_env $arm_env '$DEVICE_BIN' '$mdir' \"\$MSG\"" \
        > "$logf" 2>&1 || true

    local prof_line done_line final_line step_line front_line
    prof_line="$(grep 'VK_CHAT_PROFILE' "$logf" | tail -n 1 || true)"
    done_line="$(grep 'VK_CHAT_DONE' "$logf" | tail -n 1 || true)"
    final_line="$(grep 'VK_STEP_TIMING_FINAL' "$logf" | tail -n 1 || true)"
    step_line="$(grep 'VK_STEP_TIMING ' "$logf" | tail -n 1 || true)"
    front_line="$(grep 'VK_GPU_PROF_FRONT' "$logf" | tail -n 1 || true)"

    if [ -z "$done_line" ]; then
        echo "  ERROR: missing VK_CHAT_DONE in $logf" >&2
        SHA_FAILURES=$((SHA_FAILURES + 1))
        return
    fi

    local pf_toks gen dec_ms tok_s mtp_acc mtp_pct sha
    pf_toks="$(printf '%s\n' "$prof_line" | sed -n 's/.*prefill_tokens=\([0-9]*\).*/\1/p')"
    gen="$(printf '%s\n' "$done_line" | sed -n 's/.*generated=\([0-9]*\).*/\1/p')"
    dec_ms="$(printf '%s\n' "$done_line" | sed -n 's/.*decode_ms=\([0-9]*\).*/\1/p')"
    tok_s="$(printf '%s\n' "$done_line" | sed -n 's/.*(\([0-9.]*\) tok\/s).*/\1/p')"
    mtp_acc="$(printf '%s\n' "$done_line" | sed -n 's/.*mtp_acc=\([0-9]*\/[0-9]*\).*/\1/p')"
    sha="$(printf '%s\n' "$done_line" | sed -n 's/.*logits_sha=\([0-9a-fA-F]*\).*/\1/p')"
    mtp_pct="$(awk -v m="${mtp_acc:-0/0}" 'BEGIN{split(m,a,"/"); if(a[2]+0>0) printf "%.1f%%", 100.0*a[1]/a[2]; else printf "0.0%%"}')"

    local attn_ms miss_step ufs_ms rw_iss
    if [ -n "$final_line" ]; then
        attn_ms="$(printf '%s\n' "$final_line" | sed -n 's/.*attn_ms=\([0-9.]*\).*/\1/p')"
        miss_step="$(printf '%s\n' "$final_line" | sed -n 's/.*demand_misses_per_step=\([0-9.]*\).*/\1/p')"
        ufs_ms="$(printf '%s\n' "$final_line" | sed -n 's/.*ufs_io_ms=\([0-9.]*\).*/\1/p')"
        rw_iss="$(printf '%s\n' "$final_line" | sed -n 's/.*rewarm_issued=\([0-9]*\).*/\1/p')"
    else
        attn_ms="$(printf '%s\n' "$front_line" | sed -n 's/.*attention=\([0-9.]*\).*/\1/p')"
        miss_step="$(printf '%s\n' "$step_line" | sed -n 's/.*demand_misses_per_step=\([0-9.]*\).*/\1/p')"
        ufs_ms="$(printf '%s\n' "$step_line" | sed -n 's/.*demand=\([0-9.]*\).*/\1/p')"
        rw_iss="0"
    fi

    local key="${model}:${workload}"
    local sha_ok="REF"
    if [ -z "${REF_SHA[$key]:-}" ]; then
        REF_SHA[$key]="$sha"
        if [ "$arm" != "base" ]; then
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

    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$model" "$workload" "$arm" "${pf_toks:-0}" "${gen:-0}" "${dec_ms:-0}" "${tok_s:-0}" \
        "${attn_ms:-0}" "${miss_step:-0}" "${ufs_ms:-0}" "${mtp_acc:-0/0}" "$mtp_pct" \
        "${rw_iss:-0}" "${sha:-none}" "$sha_ok" \
        >> "$RESULTS_TSV"

    echo "  -> tok/s=${tok_s:-0} attn_ms=${attn_ms:-0} misses/step=${miss_step:-0} ufs_io_ms=${ufs_ms:-0} mtp_acc=${mtp_acc:-0/0} (${mtp_pct}) rewarm=${rw_iss:-0} sha=${sha:-none} [${sha_ok}]"
}

echo "=== Long-Read Answer Speedup Phone Benchmark (out=$OUT_DIR) ==="
"$ADB" devices
generate_prompts
"$ADB" shell "mkdir -p '$DEVICE_TMP'"
for wl in short read2k read4k; do
    "$ADB" push "$OUT_DIR/prompts/${wl}.json" "$DEVICE_TMP/msg_${wl}.json" >/dev/null
done

# 1. Twinplane: Latin-shifted interleaved order across short, read2k, read4k (12 timed runs, ~17 min)
seed_decode_heat twinplane

echo "--- Twinplane: short (interleaved base, split_kv, rewarm, both) ---"
for arm in base split_kv rewarm both; do
    run_one twinplane short "$arm"
done

echo "--- Twinplane: read2k (interleaved split_kv, rewarm, both, base) ---"
for arm in split_kv rewarm both base; do
    run_one twinplane read2k "$arm"
done

echo "--- Twinplane: read4k (interleaved rewarm, both, base, split_kv) ---"
for arm in rewarm both base split_kv; do
    run_one twinplane read4k "$arm"
done

# 2. Sinkguard no-regression check (interleaved, ~5.5 min)
if [ "$RUN_SINKGUARD" -eq 1 ]; then
    seed_decode_heat sinkguard
    if [ "$FULL_SINKGUARD" -eq 1 ]; then
        echo "--- Sinkguard (full): short ---"
        for arm in base split_kv rewarm both; do run_one sinkguard short "$arm"; done
        echo "--- Sinkguard (full): read2k ---"
        for arm in split_kv rewarm both base; do run_one sinkguard read2k "$arm"; done
        echo "--- Sinkguard (full): read4k ---"
        for arm in rewarm both base split_kv; do run_one sinkguard read4k "$arm"; done
    else
        echo "--- Sinkguard (no-regression): short (base, both) ---"
        for arm in base both; do run_one sinkguard short "$arm"; done
        echo "--- Sinkguard (no-regression): read2k (both, base) ---"
        for arm in both base; do run_one sinkguard read2k "$arm"; done
        echo "--- Sinkguard (no-regression): read4k (base, both) ---"
        for arm in base both; do run_one sinkguard read4k "$arm"; done
    fi
fi

# Generate Markdown summary table
SUMMARY_MD="$OUT_DIR/summary.md"
{
    echo "# Long-Read Answer Speedup Benchmark Summary ($STAMP)"
    echo ""
    echo "| Model | Workload | Arm | Prefill Tok | Answer tok/s | attn_ms | Miss/step | ufs_io_ms | Draft Acc | Rewarm | LOGITS_SHA | Match |"
    echo "|---|---|---|---:|---:|---:|---:|---:|---|---:|---|---|"
    tail -n +2 "$RESULTS_TSV" | awk -F'\t' '{printf "| %s | %s | %s | %s | %s | %s | %s | %s | %s (%s) | %s | `%s` | %s |\n", $1,$2,$3,$4,$7,$8,$9,$10,$11,$12,$13,$14,$15}'
} > "$SUMMARY_MD"

echo ""
cat "$SUMMARY_MD"

if [ "$SHA_FAILURES" -gt 0 ]; then
    echo "FAILED: $SHA_FAILURES LOGITS_SHA mismatch(es) or incomplete runs detected!" >&2
    exit 1
fi
echo "ALL RUNS PASSED WITH BIT-IDENTICAL LOGITS_SHA!"
