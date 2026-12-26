#!/bin/sh
# Interleaved, cooled phone benchmark & quality script for 8-bit QSA KV cache (TF_VK_KV8=1 vs BF16).
# Targets Galaxy S26 over adb using .native/fold8-vk-chat + .native/libtensorfold_vulkan.so.
# Captures LOGITS_SHA on every run, read/answer tok/s, KV MiB & peak RSS (VmHWM), TFSTATE1 round-trip,
# and teacher-forced next-token KL at 4K and 16K+. Total default runtime: ~22 min (< 25 min budget).
#
# Usage:
#   MODEL_DIR=/data/local/tmp/qwen4_dir \
#   TS_PACK=/data/local/tmp/experts_sinkguard.ts \
#   BODY_PACK=/data/local/tmp/body_ts.bin \
#   sh scripts/bench-phone-kv8.sh [--pack sinkguard|twinplane] [--mode all|speed|kl|state]
set -eu

PACK="sinkguard"
MODE="all"
while [ $# -gt 0 ]; do
    case "$1" in
        --pack) PACK="$2"; shift 2 ;;
        --mode) MODE="$2"; shift 2 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done

ADB="${ADB:-adb}"
BIN_DIR="${BIN_DIR:-/data/local/tmp}"
WORK_DIR="${WORK_DIR:-/data/local/tmp/kv8_bench}"
LOCAL_OUT="${LOCAL_OUT:-.native/kv8_bench_out}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to the on-device Qwen4 model folder}"
TS_PACK="${TS_PACK:-}"
BODY_PACK="${BODY_PACK:-}"
COOL_S="${COOL_S:-20}"
MAX_TEMP_MC="${MAX_TEMP_MC:-34000}"
GEN_TOKS="${GEN_TOKS:-64}"
TAIL_N="${TAIL_N:-64}"
CTX_SHORT="${CTX_SHORT:-4608}"
CTX_LONG="${CTX_LONG:-16896}"   # Override to 32768 for 32K peak-memory / speed test
PROMPT_4K_WORDS="${PROMPT_4K_WORDS:-2800}"
PROMPT_LONG_WORDS="${PROMPT_LONG_WORDS:-11500}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "$LOCAL_OUT"
"$ADB" shell "mkdir -p '$WORK_DIR'"

# Push freshly built binaries if present locally.
if [ -f .native/libtensorfold_vulkan.so ] && [ -f .native/fold8-vk-chat ]; then
    "$ADB" push .native/libtensorfold_vulkan.so .native/fold8-vk-chat "$BIN_DIR/" >/dev/null
    "$ADB" shell "chmod +x '$BIN_DIR/fold8-vk-chat'"
fi

# Generate deterministic synthetic technical documents on host (no private eval text) and push to device.
"$PYTHON_BIN" - "$LOCAL_OUT" "$PROMPT_4K_WORDS" "$PROMPT_LONG_WORDS" <<'PY'
import json, os, sys
out_dir, w4, wlong = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
topics = [
    "In section {i}, the Vulkan compute pipeline allocates storage buffers aligned to 256 bytes and dispatches 64-lane waves.",
    "Record {i} logs cache residency: 6923 kept ternary experts occupy 4959 MiB while 10 full-attention layers hold K and V states.",
    "Measurement {i} verifies deterministic online softmax reduction across GQA groups of 8 query heads sharing 2 key-value heads.",
    "Audit {i} notes that partial rotary position embeddings transform dimensions 0 through 63 while dimensions 64 through 255 stay unrotated.",
]
def build_msg(n_words, tag):
    parts = [f"Technical log {tag}. Read carefully and summarize the key architecture parameters in three concise bullet points.\n"]
    cur = 18
    idx = 1
    while cur < n_words:
        s = topics[idx % len(topics)].format(i=idx)
        parts.append(s)
        cur += len(s.split())
        idx += 1
    parts.append("\nNow give the three concise bullet points.")
    return json.dumps([{"role": "user", "content": " ".join(parts)}])

with open(os.path.join(out_dir, "msg_4k.json"), "w") as f:
    f.write(build_msg(w4, "DOC-4K"))
with open(os.path.join(out_dir, "msg_long.json"), "w") as f:
    f.write(build_msg(wlong, "DOC-LONG"))
with open(os.path.join(out_dir, "msg_t2.json"), "w") as f:
    f.write(json.dumps([
        {"role": "user", "content": "Explain why 32-element block scaling preserves outlier channels in attention caches in two short sentences."},
        {"role": "assistant", "content": "Each 32-element block gets its own FP16 scale, preventing a single large channel from crushing precision across the full 256-dim head."},
        {"role": "user", "content": "Now state the exact memory reduction percentage for 272 bytes vs 512 bytes per head."}
    ]))
PY

"$ADB" push "$LOCAL_OUT/msg_4k.json" "$LOCAL_OUT/msg_long.json" "$LOCAL_OUT/msg_t2.json" "$WORK_DIR/" >/dev/null

# Wait for phone battery/skin temperature to settle before each run.
cool_down() {
    sleep "$COOL_S"
    _waited=0
    while [ "$_waited" -lt 45 ]; do
        _t=$("$ADB" shell "cat /sys/class/power_supply/battery/temp 2>/dev/null || echo 300" | tr -d '\r\n ')
        # battery/temp is in tenths of degC (e.g. 330 == 33.0 C == 33000 mC)
        _mc=$((_t * 100))
        if [ "$_mc" -le "$MAX_TEMP_MC" ]; then
            break
        fi
        sleep 5
        _waited=$((_waited + 5))
    done
}

# Build common engine environment string.
common_env() {
    _e="LD_LIBRARY_PATH=$BIN_DIR TF_VK_LOGITS_SHA=1 TF_VK_PREFILL_CHUNK=512 TF_VK_PREFILL_MB=1 TF_VK_PREFILL_MOE_MB=1 TF_VK_GPU_PREFILL_BATCH=1 TF_VK_HMX_PREFILL=0"
    if [ -n "$TS_PACK" ]; then _e="$_e TF_VK_TS_PACK=$TS_PACK"; fi
    if [ -n "$BODY_PACK" ]; then _e="$_e TF_VK_TERNARY_BODY=$BODY_PACK"; fi
    printf '%s' "$_e"
}

# Run one timed measurement capturing VmHWM (peak RSS) + VK_ENGINE_READY + VK_CHAT_PROFILE + VK_CHAT_DONE.
run_arm() {
    _label="$1"
    _kv8="$2"
    _max_ctx="$3"
    _msg_file="$4"
    _extra_env="$5"
    _log="$LOCAL_OUT/${PACK}_${_label}.log"
    _env="$(common_env) TF_VK_KV8=$_kv8 TF_VK_MAX_CTX=$_max_ctx TF_VK_CHAT_MAX_TOKENS=$GEN_TOKS $_extra_env"

    cool_down
    _t_pre=$("$ADB" shell "cat /sys/class/power_supply/battery/temp 2>/dev/null || echo 0" | tr -d '\r\n ')
    # Run with /proc/self/status VmHWM capture via a tiny shell wrapper on device.
    "$ADB" shell "sh -c '
        $_env \"$BIN_DIR/fold8-vk-chat\" \"$MODEL_DIR\" \"\$(cat \"$WORK_DIR/$_msg_file\")\" >\"$WORK_DIR/out.txt\" 2>\"$WORK_DIR/err.txt\" &
        pid=\$!
        hwm=0
        while kill -0 \$pid 2>/dev/null; do
            v=\$(awk \"/^VmHWM:/ {print \\\$2}\" /proc/\$pid/status 2>/dev/null || echo 0)
            if [ -n \"\$v\" ] && [ \"\$v\" -gt \"\$hwm\" ]; then hwm=\$v; fi
            sleep 0.25
        done
        wait \$pid
        rc=\$?
        echo \"KV8_PEAK_VMHWM_KB=\$hwm RC=\$rc\" >>\"$WORK_DIR/err.txt\"
        cat \"$WORK_DIR/err.txt\"
        exit \$rc
    '" >"$_log" 2>&1

    _ready=$(grep 'VK_ENGINE_READY' "$_log" | tail -n 1 || true)
    _prof=$(grep 'VK_CHAT_PROFILE' "$_log" | tail -n 1 || true)
    _done=$(grep 'VK_CHAT_DONE' "$_log" | tail -n 1 || true)
    _hwm=$(grep 'KV8_PEAK_VMHWM_KB=' "$_log" | tail -n 1 || true)
    echo "RUN pack=$PACK label=$_label kv8=$_kv8 max_ctx=$_max_ctx temp_dC=$_t_pre | $_hwm | $_ready | $_prof | $_done"
}

echo "=== KV8 Phone Benchmark & Quality Suite (pack=$PACK mode=$MODE ctx_short=$CTX_SHORT ctx_long=$CTX_LONG) ==="

if [ "$MODE" = "all" ] || [ "$MODE" = "speed" ]; then
    echo "--- Phase 1: Interleaved 4K Speed + Peak Memory + LOGITS_SHA (ABBA) ---"
    run_arm "4k_r1_bf16" 0 "$CTX_SHORT" "msg_4k.json" ""
    run_arm "4k_r2_kv8"  1 "$CTX_SHORT" "msg_4k.json" ""
    run_arm "4k_r3_kv8"  1 "$CTX_SHORT" "msg_4k.json" ""
    run_arm "4k_r4_bf16" 0 "$CTX_SHORT" "msg_4k.json" ""

    echo "--- Phase 2: Interleaved Long-Context ($CTX_LONG) Speed + Peak Memory + LOGITS_SHA (BA) ---"
    run_arm "long_r1_kv8"  1 "$CTX_LONG" "msg_long.json" ""
    run_arm "long_r2_bf16" 0 "$CTX_LONG" "msg_long.json" ""
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "state" ]; then
    echo "--- Phase 3: TFSTATE1 Save/Load Round-Trip (Prefix Reuse + Bit Identity + Cross-Dtype Refusal) ---"
    _st="$WORK_DIR/kv8_state.tfstate"
    # Turn 1 save under KV8 (generates 16 tokens and saves TFSTATE1).
    run_arm "state_save_kv8" 1 "$CTX_SHORT" "msg_4k.json" "TF_VK_STATE_SAVE=$_st TF_VK_CHAT_MAX_TOKENS=16"
    "$ADB" pull "$WORK_DIR/out.txt" "$LOCAL_OUT/state_t1_reply.txt" >/dev/null
    # Build Turn 2 JSON extending Turn 1's exact messages + assistant reply so prefix_reused triggers.
    "$PYTHON_BIN" - "$LOCAL_OUT/msg_4k.json" "$LOCAL_OUT/state_t1_reply.txt" "$LOCAL_OUT/msg_state_t2.json" <<'PY'
import json, sys
msgs = json.load(open(sys.argv[1]))
reply = open(sys.argv[2]).read().strip()
msgs.append({"role": "assistant", "content": reply})
msgs.append({"role": "user", "content": "State the exact number of QSA layers in one sentence."})
with open(sys.argv[3], "w") as f:
    json.dump(msgs, f)
PY
    "$ADB" push "$LOCAL_OUT/msg_state_t2.json" "$WORK_DIR/" >/dev/null
    # Turn 2 reload into KV8 (must report VK_CLI_STATE_LOAD_STATUS > 0 and prefix_reused > 0).
    run_arm "state_load_kv8_t2" 1 "$CTX_SHORT" "msg_state_t2.json" "TF_VK_STATE_LOAD=$_st TF_VK_CHAT_MAX_TOKENS=16"
    # Cross-dtype load into BF16 (must refuse with VK_CLI_STATE_LOAD_STATUS -3 and read cleanly).
    run_arm "state_refuse_bf16" 0 "$CTX_SHORT" "msg_state_t2.json" "TF_VK_STATE_LOAD=$_st TF_VK_CHAT_MAX_TOKENS=16"
    echo "STATE_BYTES=$("$ADB" shell "wc -c < '$_st' 2>/dev/null || echo 0" | tr -d '\r\n ')"
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "kl" ]; then
    echo "--- Phase 4: Teacher-Forced Next-Token KL at 4K and $CTX_LONG (tail_n=$TAIL_N) ---"
    run_arm "kl_4k_bf16" 0 "$CTX_SHORT" "msg_4k.json" "TF_VK_EVAL_TAIL_LOGITS=$WORK_DIR/kl_4k_bf16.bin TF_VK_EVAL_TAIL_N=$TAIL_N"
    run_arm "kl_4k_kv8"  1 "$CTX_SHORT" "msg_4k.json" "TF_VK_EVAL_TAIL_LOGITS=$WORK_DIR/kl_4k_kv8.bin TF_VK_EVAL_TAIL_N=$TAIL_N"
    "$ADB" pull "$WORK_DIR/kl_4k_bf16.bin" "$LOCAL_OUT/kl_4k_bf16.bin" >/dev/null
    "$ADB" pull "$WORK_DIR/kl_4k_kv8.bin"  "$LOCAL_OUT/kl_4k_kv8.bin"  >/dev/null
    "$PYTHON_BIN" scripts/compare_kv8_logits.py "$LOCAL_OUT/kl_4k_bf16.bin" "$LOCAL_OUT/kl_4k_kv8.bin" --kl-gate 0.015

    run_arm "kl_long_bf16" 0 "$CTX_LONG" "msg_long.json" "TF_VK_EVAL_TAIL_LOGITS=$WORK_DIR/kl_long_bf16.bin TF_VK_EVAL_TAIL_N=$TAIL_N"
    run_arm "kl_long_kv8"  1 "$CTX_LONG" "msg_long.json" "TF_VK_EVAL_TAIL_LOGITS=$WORK_DIR/kl_long_kv8.bin TF_VK_EVAL_TAIL_N=$TAIL_N"
    "$ADB" pull "$WORK_DIR/kl_long_bf16.bin" "$LOCAL_OUT/kl_long_bf16.bin" >/dev/null
    "$ADB" pull "$WORK_DIR/kl_long_kv8.bin"  "$LOCAL_OUT/kl_long_kv8.bin"  >/dev/null
    "$PYTHON_BIN" scripts/compare_kv8_logits.py "$LOCAL_OUT/kl_long_bf16.bin" "$LOCAL_OUT/kl_long_kv8.bin" --kl-gate 0.015
fi

echo "=== KV8 Phone Suite Complete (logs in $LOCAL_OUT) ==="
