#!/usr/bin/env bash
# Sustained-clock & thermal pacing sweep on an unrooted Android phone via adb.
#
# Runs two real-use workloads against fold8-vk-chat (same libtensorfold_vulkan.so as the app):
#   1) think1100: 1,100-token thinking-high answer (~60-120 s)
#   2) read4800:  ~4.8k-token technical document read followed by a 384-token answer (~160-240 s)
#
# Sweeps ADPF target durations, setPreferPowerEfficiency, CPU cluster pinning, fixed step pacing,
# and closed-loop thermal pacing. Probes and reports plainly what Android exposes vs blocks without root.
# Waits for the phone to cool between runs, verifies logits_sha bit-exactness against baseline,
# and prints one SUMMARY line per setting (plus summary.tsv and per-run logs in OUT_DIR).
#
# Usage:
#   scripts/phone-pacing-sweep.sh [options]
#
# Options:
#   --serial <id>         adb device serial (default: auto / $ADB_SERIAL)
#   --workload <w>        both (default) | think | read
#   --mode <m>            full (default, ~90 min) | quick (~20 min)
#   --all-read            run all 12 settings on read4800 too (default: 6 representative)
#   --probe-only          run only the non-root capability & sensor probe and exit
#   --push-bin <dir>      push libtensorfold_vulkan.so + fold8-vk-chat from <dir> to /data/local/tmp
#   --model-dir <path>    model directory on phone
#   --ts-pack <path>      ternary expert pack on phone (default: auto-detect experts_ts.bin)
#   --heretic <path>      optional heretic_experts.tshe on phone (default: auto-detect)
#   --out-dir <dir>       host output directory (default: ./pacing-sweep-<timestamp>)
#   --cooldown-min <sec>  minimum wait between runs in seconds (default: 60)
#   --cooldown-max <sec>  maximum cool-down wait in seconds (default: 360)
#   --cooldown-bat <c>    cool-down battery temp threshold in C (default: 36.0)
#   --cooldown-skin <c>   cool-down skin temp threshold in C (default: 37.5)
#   --no-cooldown         skip cool-down wait (for smoke tests only)
#   --help                show this help
#
# Environment overrides:
#   ADB_BIN, ADB_SERIAL, CLI_BIN, MODEL_DIR, TS_PACK, HERETIC_PACK, OUT_DIR,
#   COOLDOWN_MIN_S, COOLDOWN_MAX_S, COOLDOWN_BAT_C, COOLDOWN_SKIN_C, MIN_FREE_MB,
#   POLL_INTERVAL_S, THINK_MAX_TOKENS, READ_MAX_TOKENS.

set -euo pipefail

ADB_BIN="${ADB_BIN:-adb}"
ADB_SERIAL="${ADB_SERIAL:-}"
CLI_BIN="${CLI_BIN:-/data/local/tmp/fold8-vk-chat}"
REMOTE_DIR="${REMOTE_DIR:-/data/local/tmp}"
MODEL_DIR="${MODEL_DIR:-/sdcard/Android/data/com.thinkoff.tensorfold/files/Qwen4-35B-A3B-Heretic-NVFP4}"
TS_PACK="${TS_PACK:-}"
HERETIC_PACK="${HERETIC_PACK:-}"
WORKLOAD="both"
MODE="full"
ALL_READ=0
PROBE_ONLY=0
PUSH_BIN_DIR=""
OUT_DIR="${OUT_DIR:-pacing-sweep-$(date +%Y%m%d-%H%M%S)}"
COOLDOWN_MIN_S="${COOLDOWN_MIN_S:-60}"
COOLDOWN_MAX_S="${COOLDOWN_MAX_S:-360}"
COOLDOWN_BAT_C="${COOLDOWN_BAT_C:-36.0}"
COOLDOWN_SKIN_C="${COOLDOWN_SKIN_C:-37.5}"
MIN_FREE_MB="${MIN_FREE_MB:-6500}"
POLL_INTERVAL_S="${POLL_INTERVAL_S:-2}"
THINK_MAX_TOKENS="${THINK_MAX_TOKENS:-1100}"
READ_MAX_TOKENS="${READ_MAX_TOKENS:-384}"
NO_COOLDOWN=0

usage() {
    sed -n '2,37p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
    case "$1" in
        --serial)        ADB_SERIAL="$2"; shift 2 ;;
        --workload)      WORKLOAD="$2"; shift 2 ;;
        --mode)          MODE="$2"; shift 2 ;;
        --all-read)      ALL_READ=1; shift ;;
        --probe-only)    PROBE_ONLY=1; shift ;;
        --push-bin)      PUSH_BIN_DIR="$2"; shift 2 ;;
        --model-dir)     MODEL_DIR="$2"; shift 2 ;;
        --ts-pack)       TS_PACK="$2"; shift 2 ;;
        --heretic)       HERETIC_PACK="$2"; shift 2 ;;
        --out-dir)       OUT_DIR="$2"; shift 2 ;;
        --cooldown-min)  COOLDOWN_MIN_S="$2"; shift 2 ;;
        --cooldown-max)  COOLDOWN_MAX_S="$2"; shift 2 ;;
        --cooldown-bat)  COOLDOWN_BAT_C="$2"; shift 2 ;;
        --cooldown-skin) COOLDOWN_SKIN_C="$2"; shift 2 ;;
        --no-cooldown)   NO_COOLDOWN=1; shift ;;
        --help|-h)       usage; exit 0 ;;
        *)               echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

case "$WORKLOAD" in
    both|think|read) ;;
    *) echo "Invalid --workload: $WORKLOAD (expected both|think|read)" >&2; exit 2 ;;
esac
case "$MODE" in
    full|quick) ;;
    *) echo "Invalid --mode: $MODE (expected full|quick)" >&2; exit 2 ;;
esac

ADB_CMD=("$ADB_BIN")
if [ -n "$ADB_SERIAL" ]; then
    ADB_CMD+=(-s "$ADB_SERIAL")
fi

adb_sh() {
    "${ADB_CMD[@]}" shell "$@" | tr -d '\r'
}

now_ms() {
    local v
    v=$(date +%s%3N 2>/dev/null || true)
    case "$v" in
        ''|*[!0-9]*) echo "$(date +%s)000" ;;
        *) echo "$v" ;;
    esac
}

mkdir -p "$OUT_DIR"

ACTIVE_POLL_PID=""
cleanup_poller() {
    if [ -n "${ACTIVE_POLL_PID:-}" ]; then
        kill "$ACTIVE_POLL_PID" 2>/dev/null || true
        wait "$ACTIVE_POLL_PID" 2>/dev/null || true
        ACTIVE_POLL_PID=""
    fi
}
trap cleanup_poller EXIT INT TERM

# ---------- Prompt builders (synthetic technical prompts; zero private eval text) ----------

build_think1100_prompt() {
    local dst="$1"
    cat > "$dst" <<'EOF'
[{"role":"system","content":"You are a careful systems engineer. Reason thoroughly and show complete derivations."},{"role":"user","content":"Design a single-producer, single-consumer bounded ring buffer in C11 for a 64-bit ARMv8-A processor with weak memory ordering, then extend it to a multi-producer, single-consumer variant. For both designs: (1) write the exact struct layout with cache-line padding to avoid false sharing, (2) justify every atomic_load_explicit and atomic_store_explicit memory order (relaxed, acquire, release) using happens-before edges and show what breaks if release is downgraded to relaxed, (3) derive the exact condition for full vs empty with a power-of-two capacity using wrap-around unsigned indices, (4) analyze batch enqueue/dequeue amortization when the consumer sleeps on a futex, and (5) compare wait-free vs lock-free progress guarantees under priority inversion."}]
EOF
}

build_read4800_prompt() {
    local dst="$1"
    # Deterministically generates a ~4,800-token structured engineering design specification (~44 sections * ~108 tokens).
    {
        printf '[{"role":"system","content":"You are a concise hardware and systems analyst."},{"role":"user","content":"Review the following mobile inference subsystem specification and then answer the synthesis questions at the end.\\n\\n'
        local i
        for i in $(seq 1 44); do
            local mod4=$((i % 4))
            local budget_mw=$((1800 + (i * 47) % 1400))
            local lat_ms=$((42 + (i * 13) % 75))
            local slots=$((2048 + (i * 113) % 3072))
            local skin_lim=$((38 + (i % 5)))
            printf 'Section %02d (Module-%02d): Pipeline stage %d manages descriptor ring %d with a nominal thermal envelope of %d mW, target step latency %d ms, and %d resident weight slots. ' \
                "$i" "$i" "$mod4" "$((i + 10))" "$budget_mw" "$lat_ms" "$slots"
            printf 'When skin temperature exceeds %d C the scheduler lowers operating points before hardware throttling trips, shifting background prefetch I/O onto efficiency cores while preserving deterministic reduction order across all lanes and maintaining identical quantized outputs under greedy decoding. ' \
                "$skin_lim"
            printf 'Telemetry counter R%02d records misses, barrier stalls, and tail throughput every thirty seconds for offline calibration.\\n' "$i"
        done
        printf '\\nSynthesis task: (1) Summarize the thermal envelope range (min and max mW and skin C thresholds) across Sections 01-44, (2) identify which architectural invariants stay bit-exact when operating points drop, (3) explain how telemetry counters R01-R44 separate burst speed from sustained throughput, and (4) recommend a concrete pacing policy for a 3-minute session."}]'
    } > "$dst"
}

# ---------- Telemetry parsing helpers ----------

# Single adb shell call returning: bat_c|skin_c|soc_c|thermal_status|gpu_mhz|mem_avail_mb
sample_phone_telemetry() {
    adb_sh '
        bat_raw=$(dumpsys battery 2>/dev/null | awk "/temperature:/ {print \$2; exit}")
        ts_out=$(dumpsys thermalservice 2>/dev/null || true)
        th_st=$(printf "%s\n" "$ts_out" | awk -F": " "tolower(\$0) ~ /thermal status:/ {gsub(/[^0-9]/, \"\", \$2); if (\$2 != \"\") { print \$2; exit }}")
        skin_c=$(printf "%s\n" "$ts_out" | awk "
            /Current temperatures from HAL:/ { in_hal = 1; next }
            in_hal && /^[A-Za-z]/ { in_hal = 0 }
            /mType=3([^0-9]|\$)/ && /mValue=/ {
                if (match(\$0, /mValue=[0-9.-]+/)) {
                    v = substr(\$0, RSTART+7, RLENGTH-7) + 0
                    if (v > 5 && v < 85) {
                        if (in_hal && (hal_max == \"\" || v > hal_max)) hal_max = v
                        if (any_max == \"\" || v > any_max) any_max = v
                    }
                }
            }
            END {
                m = (hal_max != \"\") ? hal_max : any_max
                if (m != \"\") printf \"%.2f\", m; else print \"NA\"
            }
        ")
        soc_c=$(printf "%s\n" "$ts_out" | awk "
            /Current temperatures from HAL:/ { in_hal = 1; next }
            in_hal && /^[A-Za-z]/ { in_hal = 0 }
            (/mType=0([^0-9]|\$)/ || /mType=1([^0-9]|\$)/ || /mType=13([^0-9]|\$)/) && /mValue=/ {
                if (match(\$0, /mValue=[0-9.-]+/)) {
                    v = substr(\$0, RSTART+7, RLENGTH-7) + 0
                    if (v > 5 && v < 130) {
                        if (in_hal && (hal_max == \"\" || v > hal_max)) hal_max = v
                        if (any_max == \"\" || v > any_max) any_max = v
                    }
                }
            }
            END {
                m = (hal_max != \"\") ? hal_max : any_max
                if (m != \"\") printf \"%.2f\", m; else print \"NA\"
            }
        ")
        gpu_hz=""
        if [ -r /sys/class/kgsl/kgsl-3d0/gpuclk ]; then
            gpu_hz=$(cat /sys/class/kgsl/kgsl-3d0/gpuclk 2>/dev/null || true)
        fi
        mem_kb=$(awk "/^MemAvailable:/ {print \$2; exit}" /proc/meminfo 2>/dev/null || true)
        awk -v bat="$bat_raw" -v skin="$skin_c" -v soc="$soc_c" -v st="$th_st" -v ghz="$gpu_hz" -v mkb="$mem_kb" "
            BEGIN {
                bat_c = (bat != \"\") ? sprintf(\"%.2f\", bat / 10.0) : \"NA\"
                th = (st != \"\") ? st : \"0\"
                gmhz = (ghz != \"\" && ghz + 0 > 0) ? sprintf(\"%.0f\", (ghz + 0) / 1000000.0) : \"NA\"
                mmb = (mkb != \"\" && mkb + 0 > 0) ? sprintf(\"%d\", int((mkb + 0) / 1024)) : \"0\"
                printf \"%s|%s|%s|%s|%s|%s\n\", bat_c, skin, soc, th, gmhz, mmb
            }"
    '
}

float_le() {
    awk -v a="$1" -v b="$2" 'BEGIN { exit !((a + 0) <= (b + 0)) }'
}

# ---------- Non-root capability & sensor probe ----------

probe_nonroot_caps() {
    echo "=== Non-root Android clock, ADPF & thermal capability probe ==="
    adb_sh '
        echo "DEVICE model=$(getprop ro.product.model) soc=$(getprop ro.board.platform) android=$(getprop ro.build.version.release) sdk=$(getprop ro.build.version.sdk) uid=$(id -u)"
        sust=$(dumpsys power 2>/dev/null | grep -i "sustained" | head -n 3 | tr "\n" "; ")
        echo "POWER_SUSTAINED ${sust:-none_reported}"
        for p in \
            /sys/class/kgsl/kgsl-3d0/gpuclk \
            /sys/class/kgsl/kgsl-3d0/devfreq/available_frequencies \
            /sys/class/kgsl/kgsl-3d0/devfreq/max_freq \
            /sys/class/kgsl/kgsl-3d0/devfreq/min_freq \
            /sys/class/kgsl/kgsl-3d0/max_pwrlevel \
            /sys/class/kgsl/kgsl-3d0/min_pwrlevel \
            /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq \
            /sys/devices/system/cpu/cpufreq/policy6/scaling_max_freq; do
            r=0; w=0; val=""
            [ -r "$p" ] && r=1
            [ -w "$p" ] && w=1
            if [ "$r" = "1" ]; then
                val=$(head -c 80 "$p" 2>/dev/null | tr "\n" " " || true)
            fi
            echo "SYSFS path=$p read=$r write=$w sample=${val:-unreadable}"
        done
        z_ok=0
        for z in /sys/class/thermal/thermal_zone*/temp; do
            [ -r "$z" ] && z_ok=$((z_ok + 1))
        done
        echo "SYSFS_THERMAL_ZONES readable_count=$z_ok"
    ' | tee "$OUT_DIR/probe.log"
    local sample
    sample=$(sample_phone_telemetry)
    echo "TELEMETRY_SAMPLE bat_c|skin_c|soc_c|thermal_st|gpu_mhz|mem_avail_mb = $sample" | tee -a "$OUT_DIR/probe.log"
    echo "NONROOT_SUMMARY reachable=ADPF(target_ms,setPreferPowerEfficiency),sched_setaffinity,step_sleep/target_ms,read_pace_ms,Window.setSustainedPerformanceMode(app_if_supported) unreachable_without_root=kgsl_max_freq/pwrlevel_write,cpufreq_scaling_max_freq_write,vendor_thermal_engine_override" | tee -a "$OUT_DIR/probe.log"
}

# ---------- Cool-down wait between runs ----------

wait_for_cooldown() {
    local min_wait="$1"
    if [ "$NO_COOLDOWN" -eq 1 ]; then
        return 0
    fi
    local t0 now elapsed sample bat_c skin_c soc_c th_st gpu_mhz mem_mb
    t0=$(date +%s)
    echo "# Cool-down wait: min=${min_wait}s max=${COOLDOWN_MAX_S}s bat<=${COOLDOWN_BAT_C}C skin<=${COOLDOWN_SKIN_C}C thermal=0 mem>=${MIN_FREE_MB}MB" >&2
    while true; do
        now=$(date +%s)
        elapsed=$((now - t0))
        sample=$(sample_phone_telemetry)
        IFS='|' read -r bat_c skin_c soc_c th_st gpu_mhz mem_mb <<< "$sample"

        local ready=1
        if [ "$elapsed" -lt "$min_wait" ]; then ready=0; fi
        if [ "${th_st:-0}" != "0" ]; then ready=0; fi
        if [ "$bat_c" != "NA" ] && ! float_le "$bat_c" "$COOLDOWN_BAT_C"; then ready=0; fi
        if [ "$skin_c" != "NA" ] && ! float_le "$skin_c" "$COOLDOWN_SKIN_C"; then ready=0; fi
        if [ "${mem_mb:-0}" -lt "$MIN_FREE_MB" ] && [ "${mem_mb:-0}" -gt 0 ]; then ready=0; fi

        if [ "$ready" -eq 1 ]; then
            echo "# Cool-down complete after ${elapsed}s (bat=${bat_c}C skin=${skin_c}C soc=${soc_c}C thermal=${th_st} mem=${mem_mb}MB)" >&2
            return 0
        fi
        if [ "$elapsed" -ge "$COOLDOWN_MAX_S" ]; then
            echo "# WARNING: Cool-down cap (${COOLDOWN_MAX_S}s) reached (bat=${bat_c}C skin=${skin_c}C soc=${soc_c}C thermal=${th_st} mem=${mem_mb}MB); continuing" >&2
            return 0
        fi
        sleep 5
    done
}

# ---------- Single setting execution ----------

BASE_SHA_THINK=""
BASE_SHA_READ=""

run_one_setting() {
    local workload="$1"
    local setting="$2"
    local extra_env="$3"
    local is_first="$4"

    if [ "$is_first" -eq 1 ]; then
        wait_for_cooldown 0
    else
        wait_for_cooldown "$COOLDOWN_MIN_S"
    fi

    local prompt_remote max_ctx max_toks effort
    if [ "$workload" = "think1100" ]; then
        prompt_remote="$REMOTE_DIR/pacing_prompt_think1100.json"
        max_ctx=4096
        max_toks="$THINK_MAX_TOKENS"
        effort="high"
    else
        prompt_remote="$REMOTE_DIR/pacing_prompt_read4800.json"
        max_ctx=8192
        max_toks="$READ_MAX_TOKENS"
        effort="off"
    fi

    local tag="${workload}_${setting}"
    local run_err="$OUT_DIR/${tag}.stderr.log"
    local run_out="$OUT_DIR/${tag}.stdout.log"
    local tele_csv="$OUT_DIR/${tag}.telemetry.csv"
    echo "t_s,bat_c,skin_c,soc_c,thermal_st,gpu_mhz,mem_avail_mb" > "$tele_csv"

    local t_start_s
    t_start_s=$(date +%s)

    # Start background telemetry poller (reads dumpsys thermalservice + battery + kgsl gpuclk every POLL_INTERVAL_S).
    (
        trap 'exit 0' TERM INT
        while true; do
            local now_s dt s b sk so th gm mm
            now_s=$(date +%s)
            dt=$((now_s - t_start_s))
            s=$(sample_phone_telemetry 2>/dev/null || echo "NA|NA|NA|0|NA|0")
            IFS='|' read -r b sk so th gm mm <<< "$s"
            printf '%d,%s,%s,%s,%s,%s,%s\n' "$dt" "$b" "$sk" "$so" "$th" "$gm" "$mm" >> "$tele_csv"
            sleep "$POLL_INTERVAL_S" &
            wait $! || exit 0
        done
    ) >/dev/null 2>&1 &
    ACTIVE_POLL_PID=$!

    local env_prefix="LD_LIBRARY_PATH=$REMOTE_DIR"
    env_prefix="$env_prefix TF_VK_MAX_CTX=$max_ctx"
    env_prefix="$env_prefix TF_VK_CHAT_MAX_TOKENS=$max_toks"
    env_prefix="$env_prefix TF_VK_REASONING_EFFORT=$effort"
    env_prefix="$env_prefix TF_VK_MTP=1"
    env_prefix="$env_prefix TF_VK_PREFILL_CHUNK=512"
    env_prefix="$env_prefix TF_VK_PREFILL_MOE_MB=1"
    env_prefix="$env_prefix TF_VK_PREFILL_MB=1"
    env_prefix="$env_prefix TF_VK_GDN_CHUNK=16"
    env_prefix="$env_prefix TF_VK_PF_AUTO=1"
    env_prefix="$env_prefix TF_VK_CACHE_SAFE_CLAMP=1"
    env_prefix="$env_prefix TF_VK_LOGITS_SHA=1"
    env_prefix="$env_prefix TF_VK_MINUTE_STATS=1"
    env_prefix="$env_prefix TF_VK_PIPELINE_CACHE_DIR=$REMOTE_DIR/vk_pipe_cache"
    if [ -n "$TS_PACK" ]; then
        env_prefix="$env_prefix TF_VK_TS_PACK=$TS_PACK"
    fi
    if [ -n "$HERETIC_PACK" ]; then
        env_prefix="$env_prefix TF_VK_HERETIC_EDIT=$HERETIC_PACK TF_VK_HERETIC_EXPERTS_ONLY=1"
    fi
    if [ -n "$extra_env" ]; then
        env_prefix="$env_prefix $extra_env"
    fi

    local t0_ms t1_ms rc=0
    local remote_err="$REMOTE_DIR/pacing_last.stderr"
    : > "$run_err"
    # Truncate remote stderr beforehand so a failed adb connection cannot pull stale metrics from a prior run.
    adb_sh ": > '$remote_err'" 2>/dev/null || true
    t0_ms=$(now_ms)
    "${ADB_CMD[@]}" shell "$env_prefix $CLI_BIN '$MODEL_DIR' \"\$(cat '$prompt_remote')\" 2>'$remote_err'" \
        > "$run_out" 2>> "$run_err" || rc=$?
    t1_ms=$(now_ms)

    # Pull remote stderr cleanly (avoids adb PTY stdout/stderr merging across Android/adb versions).
    adb_sh "cat '$remote_err' 2>/dev/null || true" >> "$run_err" || true

    # Take one final telemetry sample immediately on completion, then stop poller.
    cleanup_poller
    local final_s dt_end b sk so th gm mm
    dt_end=$(( (t1_ms - t0_ms) / 1000 ))
    final_s=$(sample_phone_telemetry 2>/dev/null || echo "NA|NA|NA|0|NA|0")
    IFS='|' read -r b sk so th gm mm <<< "$final_s"
    printf '%d,%s,%s,%s,%s,%s,%s\n' "$dt_end" "$b" "$sk" "$so" "$th" "$gm" "$mm" >> "$tele_csv"

    # Parse engine metrics from stderr.
    local prof_line tail_line done_line win_line
    prof_line=$(grep -m1 'VK_CHAT_PROFILE ' "$run_err" || true)
    tail_line=$(grep -m1 'VK_CHAT_TAIL30 ' "$run_err" || true)
    win_line=$(grep -m1 'VK_CHAT_WINDOW ' "$run_err" || true)
    done_line=$(grep -m1 'VK_CHAT_DONE ' "$run_err" || true)

    local prefill_toks prefill_ms gen_toks decode_ms decode_tps tail30_tps wall_ms logits_sha
    prefill_toks=$(printf '%s\n' "$prof_line" | sed -n 's/.*prefill_tokens=\([0-9][0-9]*\).*/\1/p')
    prefill_ms=$(printf '%s\n' "$prof_line" | sed -n 's/.*prefill_ms=\([0-9][0-9]*\).*/\1/p')
    gen_toks=$(printf '%s\n' "$done_line" | sed -n 's/.*generated=\([0-9][0-9]*\).*/\1/p')
    decode_ms=$(printf '%s\n' "$done_line" | sed -n 's/.*decode_ms=\([0-9][0-9]*\).*/\1/p')
    decode_tps=$(printf '%s\n' "$done_line" | sed -n 's/.*(\([0-9.][0-9.]*\) tok\/s).*/\1/p')
    logits_sha=$(printf '%s\n' "$done_line" | sed -n 's/.*logits_sha=\([0-9a-fA-F][0-9a-fA-F]*\).*/\1/p')
    tail30_tps=$(printf '%s\n' "$tail_line" | sed -n 's/.*tail30_tps=\([0-9.][0-9.]*\).*/\1/p')
    wall_ms=$(printf '%s\n' "$tail_line" | sed -n 's/.*wall_ms=\([0-9][0-9]*\).*/\1/p')

    if [ -z "$tail30_tps" ]; then
        tail30_tps=$(printf '%s\n' "$win_line" | sed -n 's/.*last256_tps=\([0-9.][0-9.]*\).*/\1/p')
    fi
    [ -z "$tail30_tps" ] && tail30_tps="${decode_tps:-0.00}"
    [ -z "$prefill_toks" ] && prefill_toks=0
    [ -z "$prefill_ms" ] && prefill_ms=0
    [ -z "$gen_toks" ] && gen_toks=0
    [ -z "$decode_ms" ] && decode_ms=0
    [ -z "$decode_tps" ] && decode_tps="0.00"
    if [ -z "$wall_ms" ]; then
        wall_ms=$((prefill_ms + decode_ms))
        if [ "$wall_ms" -eq 0 ]; then
            wall_ms=$((t1_ms - t0_ms))
        fi
    fi

    local wall_s prefill_s
    wall_s=$(awk -v ms="$wall_ms" 'BEGIN { printf "%.2f", ms / 1000.0 }')
    prefill_s=$(awk -v ms="$prefill_ms" 'BEGIN { printf "%.2f", ms / 1000.0 }')

    # Aggregate peak/final skin (or battery fallback) temp, peak SoC temp, max thermal status, and peak GPU MHz.
    local agg
    agg=$(awk -F',' '
        NR == 1 { next }
        {
            bat = $2; skin = $3; soc = $4; th = $5 + 0; gm = $6
            if (th > max_th) max_th = th
            if (skin != "NA" && skin != "") {
                sv = skin + 0
                if (!has_skin || sv > peak_skin) peak_skin = sv
                final_skin = sv
                has_skin = 1
            }
            if (bat != "NA" && bat != "") {
                bv = bat + 0
                if (!has_bat || bv > peak_bat) peak_bat = bv
                final_bat = bv
                has_bat = 1
            }
            if (soc != "NA" && soc != "") {
                cv = soc + 0
                if (!has_soc || cv > peak_soc) peak_soc = cv
                has_soc = 1
            }
            if (gm != "NA" && gm != "") {
                gv = gm + 0
                sum_gm += gv; cnt_gm++
            }
        }
        END {
            if (has_skin) {
                src = "skin"
                pt = sprintf("%.1f", peak_skin)
                ft = sprintf("%.1f", final_skin)
            } else if (has_bat) {
                src = "battery"
                pt = sprintf("%.1f", peak_bat)
                ft = sprintf("%.1f", final_bat)
            } else {
                src = "none"
                pt = "NA"
                ft = "NA"
            }
            psoc = has_soc ? sprintf("%.1f", peak_soc) : "NA"
            agm = (cnt_gm > 0) ? sprintf("%.0f", sum_gm / cnt_gm) : "NA"
            printf "%s|%s|%s|%s|%d|%s\n", pt, ft, src, psoc, max_th, agm
        }
    ' "$tele_csv")
    local peak_temp_c final_temp_c temp_src peak_soc_c thermal_max avg_gpu_mhz
    IFS='|' read -r peak_temp_c final_temp_c temp_src peak_soc_c thermal_max avg_gpu_mhz <<< "$agg"

    # Bit-identity verification against baseline logits_sha for this workload.
    local sha_status="NA"
    if [ -n "$logits_sha" ]; then
        if [ "$workload" = "think1100" ]; then
            if [ -z "$BASE_SHA_THINK" ]; then
                BASE_SHA_THINK="$logits_sha"
                sha_status="BASE"
            elif [ "$logits_sha" = "$BASE_SHA_THINK" ]; then
                sha_status="OK"
            else
                sha_status="MISMATCH"
            fi
        else
            if [ -z "$BASE_SHA_READ" ]; then
                BASE_SHA_READ="$logits_sha"
                sha_status="BASE"
            elif [ "$logits_sha" = "$BASE_SHA_READ" ]; then
                sha_status="OK"
            else
                sha_status="MISMATCH"
            fi
        fi
    fi

    # Required one-line summary per setting: total wall time, tokens, tail tok/s (last 30 s), peak and final temperature.
    printf 'SUMMARY workload=%s setting=%s wall_s=%s tokens=%s prompt_toks=%s prefill_s=%s decode_tps=%s tail30_tps=%s peak_temp_c=%s final_temp_c=%s temp_src=%s peak_soc_c=%s thermal_max=%s avg_gpu_mhz=%s sha=%s rc=%d\n' \
        "$workload" "$setting" "$wall_s" "$gen_toks" "$prefill_toks" "$prefill_s" "$decode_tps" \
        "$tail30_tps" "$peak_temp_c" "$final_temp_c" "$temp_src" "$peak_soc_c" "$thermal_max" \
        "$avg_gpu_mhz" "$sha_status" "$rc"

    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%d\n' \
        "$workload" "$setting" "$wall_s" "$gen_toks" "$prefill_toks" "$prefill_s" "$decode_tps" \
        "$tail30_tps" "$peak_temp_c" "$final_temp_c" "$temp_src" "$peak_soc_c" "$thermal_max" \
        "$avg_gpu_mhz" "$sha_status" "$rc" >> "$OUT_DIR/summary.tsv"
}

# ---------- Setup & preflight ----------

if ! command -v "$ADB_BIN" >/dev/null 2>&1; then
    echo "ERROR: adb binary not found ($ADB_BIN)" >&2
    exit 1
fi

probe_nonroot_caps

if [ "$PROBE_ONLY" -eq 1 ]; then
    exit 0
fi

if [ -n "$PUSH_BIN_DIR" ]; then
    echo "# Pushing libtensorfold_vulkan.so and fold8-vk-chat from $PUSH_BIN_DIR to $REMOTE_DIR" >&2
    "${ADB_CMD[@]}" push "$PUSH_BIN_DIR/libtensorfold_vulkan.so" "$REMOTE_DIR/libtensorfold_vulkan.so" >/dev/null
    "${ADB_CMD[@]}" push "$PUSH_BIN_DIR/fold8-vk-chat" "$REMOTE_DIR/fold8-vk-chat" >/dev/null
    adb_sh "chmod +x '$REMOTE_DIR/fold8-vk-chat'" >/dev/null
fi

# Auto-detect TS_PACK and HERETIC_PACK on phone if not explicitly supplied.
if [ -z "$TS_PACK" ]; then
    TS_PACK=$(adb_sh "
        if [ -f '$MODEL_DIR/experts_ts.bin' ]; then echo '$MODEL_DIR/experts_ts.bin'
        elif [ -f '$REMOTE_DIR/experts_ts.bin' ]; then echo '$REMOTE_DIR/experts_ts.bin'
        fi
    ")
fi
if [ -z "$HERETIC_PACK" ]; then
    HERETIC_PACK=$(adb_sh "
        if [ -f '$MODEL_DIR/heretic_experts.tshe' ]; then echo '$MODEL_DIR/heretic_experts.tshe'
        elif [ -f '$REMOTE_DIR/heretic_experts.tshe' ]; then echo '$REMOTE_DIR/heretic_experts.tshe'
        fi
    ")
fi

echo "# Config: cli=$CLI_BIN model=$MODEL_DIR ts_pack=${TS_PACK:-none} heretic=${HERETIC_PACK:-none} out=$OUT_DIR" >&2

# Build and push deterministic prompt JSON files.
build_think1100_prompt "$OUT_DIR/prompt_think1100.json"
build_read4800_prompt "$OUT_DIR/prompt_read4800.json"
"${ADB_CMD[@]}" push "$OUT_DIR/prompt_think1100.json" "$REMOTE_DIR/pacing_prompt_think1100.json" >/dev/null
"${ADB_CMD[@]}" push "$OUT_DIR/prompt_read4800.json" "$REMOTE_DIR/pacing_prompt_read4800.json" >/dev/null

printf 'workload\tsetting\twall_s\ttokens\tprompt_toks\tprefill_s\tdecode_tps\ttail30_tps\tpeak_temp_c\tfinal_temp_c\ttemp_src\tpeak_soc_c\tthermal_max\tavg_gpu_mhz\tsha\trc\n' \
    > "$OUT_DIR/summary.tsv"

# ---------- Sweep matrix ----------

THINK_SETTINGS_FULL=(
    "baseline|TF_VK_ADPF=0"
    "adpf_adapt|TF_VK_ADPF=1 TF_VK_ADPF_POWER_EFF=auto"
    "adpf_t100|TF_VK_ADPF=1 TF_VK_ADPF_TARGET_MS=100 TF_VK_ADPF_POWER_EFF=off"
    "adpf_t140|TF_VK_ADPF=1 TF_VK_ADPF_TARGET_MS=140 TF_VK_ADPF_POWER_EFF=off"
    "adpf_t180|TF_VK_ADPF=1 TF_VK_ADPF_TARGET_MS=180 TF_VK_ADPF_POWER_EFF=off"
    "adpf_eff_on|TF_VK_ADPF=1 TF_VK_ADPF_POWER_EFF=on"
    "adpf_t140_eff_perf|TF_VK_ADPF=1 TF_VK_ADPF_TARGET_MS=140 TF_VK_ADPF_POWER_EFF=on TF_VK_PIN_DECODE=perf"
    "pace_step140|TF_VK_STEP_TARGET_MS=140"
    "pace_sleep25|TF_VK_STEP_SLEEP_MS=25"
    "pace_tps12|TF_VK_PACE_TPS=12"
    "thermal_39c|TF_VK_ADPF=1 TF_VK_ADPF_POWER_EFF=on TF_VK_THERMAL_PACE=1 TF_VK_PACE_TARGET_TEMP_C=39.0 TF_VK_PACE_TARGET_HEADROOM=0.78 TF_VK_PIN_DECODE=auto"
    "thermal_41c|TF_VK_ADPF=1 TF_VK_ADPF_POWER_EFF=on TF_VK_THERMAL_PACE=1 TF_VK_PACE_TARGET_TEMP_C=41.0 TF_VK_PACE_TARGET_HEADROOM=0.82 TF_VK_PIN_DECODE=auto"
)

THINK_SETTINGS_QUICK=(
    "baseline|TF_VK_ADPF=0"
    "adpf_eff_on|TF_VK_ADPF=1 TF_VK_ADPF_POWER_EFF=on"
    "adpf_t140_eff_perf|TF_VK_ADPF=1 TF_VK_ADPF_TARGET_MS=140 TF_VK_ADPF_POWER_EFF=on TF_VK_PIN_DECODE=perf"
    "thermal_40c|TF_VK_SUSTAINED_PACE=thermal"
)

READ_SETTINGS_DEFAULT=(
    "baseline|TF_VK_ADPF=0"
    "adpf_adapt|TF_VK_ADPF=1 TF_VK_ADPF_POWER_EFF=auto"
    "adpf_eff_on|TF_VK_ADPF=1 TF_VK_ADPF_POWER_EFF=on"
    "adpf_t140_eff_perf|TF_VK_ADPF=1 TF_VK_ADPF_TARGET_MS=140 TF_VK_ADPF_POWER_EFF=on TF_VK_PIN_DECODE=perf"
    "pace_tps12_r400|TF_VK_PACE_TPS=12 TF_VK_READ_PACE_MS=400"
    "thermal_40c|TF_VK_SUSTAINED_PACE=thermal"
)

READ_SETTINGS_QUICK=(
    "baseline|TF_VK_ADPF=0"
    "adpf_eff_on|TF_VK_ADPF=1 TF_VK_ADPF_POWER_EFF=on"
    "thermal_40c|TF_VK_SUSTAINED_PACE=thermal"
)

run_idx=0

if [ "$WORKLOAD" = "both" ] || [ "$WORKLOAD" = "think" ]; then
    if [ "$MODE" = "quick" ]; then
        think_list=("${THINK_SETTINGS_QUICK[@]}")
    else
        think_list=("${THINK_SETTINGS_FULL[@]}")
    fi
    for entry in "${think_list[@]}"; do
        IFS='|' read -r s_name s_env <<< "$entry"
        run_idx=$((run_idx + 1))
        run_one_setting "think1100" "$s_name" "$s_env" "$([ "$run_idx" -eq 1 ] && echo 1 || echo 0)"
    done
fi

if [ "$WORKLOAD" = "both" ] || [ "$WORKLOAD" = "read" ]; then
    if [ "$MODE" = "quick" ]; then
        read_list=("${READ_SETTINGS_QUICK[@]}")
    elif [ "$ALL_READ" -eq 1 ]; then
        read_list=("${THINK_SETTINGS_FULL[@]}")
    else
        read_list=("${READ_SETTINGS_DEFAULT[@]}")
    fi
    for entry in "${read_list[@]}"; do
        IFS='|' read -r s_name s_env <<< "$entry"
        run_idx=$((run_idx + 1))
        run_one_setting "read4800" "$s_name" "$s_env" "$([ "$run_idx" -eq 1 ] && echo 1 || echo 0)"
    done
fi

echo "# Sweep complete. Summary table saved to $OUT_DIR/summary.tsv" >&2
awk -F'\t' '
    NR == 1 { next }
    {
        n++
        row_w[n] = $1; row_set[n] = $2; row_wall[n] = $3; row_tok[n] = $4; row_ptok[n] = $5
        row_tail[n] = $8; row_pt[n] = $9; row_ft[n] = $10; row_sha[n] = $15; row_rc[n] = $16 + 0
        if ($15 == "BASE") has_base[$1] = 1
    }
    END {
        for (i = 1; i <= n; i++) {
            w = row_w[i]
            sha = row_sha[i]
            if (row_rc[i] != 0) continue
            if ((row_wall[i] + 0) <= 0 || (row_tok[i] + 0) <= 0) continue
            if (has_base[w] && sha != "BASE" && sha != "OK") continue
            if (!has_base[w] && sha == "MISMATCH") continue
            tok = (w == "read4800") ? ((row_tok[i] + 0) + (row_ptok[i] + 0)) : (row_tok[i] + 0)
            rate = tok / (row_wall[i] + 0)
            if (!(w in best_rate) || rate > best_rate[w]) {
                best_rate[w] = rate
                best_row[w] = sprintf("WINNER workload=%s setting=%s wall_s=%s tokens=%s tail30_tps=%s peak_temp_c=%s final_temp_c=%s eff_tok_per_s=%.2f sha=%s",
                    w, row_set[i], row_wall[i], row_tok[i], row_tail[i], row_pt[i], row_ft[i], rate, sha)
            }
        }
        for (w in best_row) print best_row[w]
    }
' "$OUT_DIR/summary.tsv"
