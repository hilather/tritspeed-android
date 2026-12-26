#!/bin/sh
# Interleaved, cooled phone benchmark & quality script for 8-bit QSA KV cache (BF16 vs KV8 old vs KV8 Split-KV).
# Targets Galaxy S26 over adb using .native/fold8-vk-chat + .native/libtensorfold_vulkan.so.
# Captures read/answer tok/s, attn_ms, mtp_ms, KV MiB, peak RSS (VmHWM), LOGITS_SHA (verifying 0-bit
# split == serial KV8 parity), and teacher-forced next-token KL on the long prompt via compare_kv8_logits.py.
# Total default runtime (--mode all): ~22-23 min (< 25 min budget).
#
# Usage:
#   MODEL_DIR=/data/local/tmp/qwen4_dir \
#   TS_PACK=/data/local/tmp/experts_sg.bin \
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
LORA_PACK="${LORA_PACK:-}"
COOL_S="${COOL_S:-15}"
MAX_TEMP_MC="${MAX_TEMP_MC:-36000}"
GEN_TOKS="${GEN_TOKS:-64}"
TAIL_N="${TAIL_N:-64}"
GPU_PROF="${GPU_PROF:-1}"
SPLIT_KV_MIN_CTX="${SPLIT_KV_MIN_CTX:-512}"
SPLIT_KV_CHUNK="${SPLIT_KV_CHUNK:-64}"
CTX_SHORT="${CTX_SHORT:-0}"         # 0 = auto-size from prompt token estimate + GEN_TOKS + headroom
CTX_LONG="${CTX_LONG:-0}"           # 0 = auto-size from prompt token estimate + GEN_TOKS + headroom
PROMPT_4K_WORDS="${PROMPT_4K_WORDS:-2350}"     # ~4,000 tokens under Qwen4 BPE (~1.7 tok/word)
PROMPT_LONG_WORDS="${PROMPT_LONG_WORDS:-4200}" # ~7,150 tokens under Qwen4 BPE (fits < 25 min total)
PROMPT_4K_FILE="${PROMPT_4K_FILE:-}"
PROMPT_LONG_FILE="${PROMPT_LONG_FILE:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "$LOCAL_OUT"
"$ADB" shell "mkdir -p '$WORK_DIR'"

# Push freshly built binaries if present locally.
if [ -f .native/libtensorfold_vulkan.so ] && [ -f .native/fold8-vk-chat ]; then
    "$ADB" push .native/libtensorfold_vulkan.so .native/fold8-vk-chat "$BIN_DIR/" >/dev/null
    "$ADB" shell "chmod +x '$BIN_DIR/fold8-vk-chat'"
fi

# Generate (or copy) deterministic prompts on host and auto-compute safe TF_VK_MAX_CTX for each phase
# so neither Phase 1, Phase 2 (long), nor the KL phase can ever fail with VK_CHAT_ERROR PromptTooLong.
CTX_SIZES=$("$PYTHON_BIN" - "$LOCAL_OUT" "$PROMPT_4K_WORDS" "$PROMPT_LONG_WORDS" "$GEN_TOKS" "$CTX_SHORT" "$CTX_LONG" "$PROMPT_4K_FILE" "$PROMPT_LONG_FILE" <<'PY'
import json, math, os, shutil, sys

out_dir = sys.argv[1]
w4, wlong, gen_toks = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
req_short, req_long = int(sys.argv[5]), int(sys.argv[6])
f4_in, flong_in = sys.argv[7], sys.argv[8]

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

p4 = os.path.join(out_dir, "msg_4k.json")
plong = os.path.join(out_dir, "msg_long.json")
pstate = os.path.join(out_dir, "msg_state.json")

if f4_in:
    shutil.copyfile(f4_in, p4)
else:
    with open(p4, "w") as f:
        f.write(build_msg(w4, "DOC-4K"))

if flong_in:
    shutil.copyfile(flong_in, plong)
else:
    with open(plong, "w") as f:
        f.write(build_msg(wlong, "DOC-LONG"))

with open(pstate, "w") as f:
    f.write(build_msg(180, "DOC-STATE"))

def safe_ctx(path, req_ctx):
    raw = open(path, "rb").read()
    words = len(raw.split())
    # Qwen4 BPE on technical ASCII runs ~3.9 bytes/tok and ~1.69 tok/word.
    # Sizing with bytes/2.8 and words*2.0 + 256 chat-template overhead gives >40% safety margin.
    tok_upper = max(int(math.ceil(len(raw) / 2.8)), int(math.ceil(words * 2.0))) + 256
    need = tok_upper + gen_toks + 512
    aligned = ((need + 511) // 512) * 512
    ctx = max(req_ctx, aligned, 1024)
    if ctx > 32768:
        sys.stderr.write(f"WARN: {path} estimated ctx {ctx} exceeds MAX_CTX_LIMIT=32768; clamping to 32768\n")
        ctx = 32768
    return ctx, tok_upper

ctx_s, est_s = safe_ctx(p4, req_short)
ctx_l, est_l = safe_ctx(plong, req_long)
ctx_st, _ = safe_ctx(pstate, 1024)
print(f"{ctx_s} {ctx_l} {ctx_st} {est_s} {est_l}")
PY
)

set -- $CTX_SIZES
CTX_SHORT_EFF="$1"
CTX_LONG_EFF="$2"
CTX_STATE_EFF="$3"
EST_SHORT_TOK="$4"
EST_LONG_TOK="$5"

"$ADB" push "$LOCAL_OUT/msg_4k.json" "$LOCAL_OUT/msg_long.json" "$LOCAL_OUT/msg_state.json" "$WORK_DIR/" >/dev/null

# Read battery temperature in tenths of degC (e.g. 335 == 33.5 C).
# Never uses awk `exit`, so it is completely safe even if the caller runs under `set -o pipefail`.
read_batt_dc() {
    _t=$("$ADB" shell "dumpsys battery 2>/dev/null || true" \
        | awk '/temperature:/ { val=$2 } END { if (val != "") print val; else print 0 }' \
        | tr -d '\r\n ')
    case "$_t" in
        ''|*[!0-9]*) _t=0 ;;
    esac
    if [ "$_t" -eq 0 ]; then
        _t=$("$ADB" shell "cat /sys/class/power_supply/battery/temp 2>/dev/null || echo 0" | tr -d '\r\n ')
        case "$_t" in
            ''|*[!0-9]*) _t=0 ;;
        esac
    fi
    printf '%s' "$_t"
}

# Wait for phone battery temperature to settle before each run.
cool_down() {
    sleep "$COOL_S"
    _waited=0
    while [ "$_waited" -lt 45 ]; do
        _t=$(read_batt_dc)
        if [ "$_t" -eq 0 ]; then
            break
        fi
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
    if [ -n "$LORA_PACK" ]; then _e="$_e TF_VK_LORA=$LORA_PACK"; fi
    printf '%s' "$_e"
}

# Extract a key=value token from a log line (safe without awk exit).
extract_kv() {
    _line="$1"
    _key="$2"
    printf '%s\n' "$_line" | awk -v k="${_key}=" '{
        for (i = 1; i <= NF; ++i) {
            if (index($i, k) == 1) {
                v = substr($i, length(k) + 1)
            }
        }
    } END { if (v != "") print v; else print "n/a" }'
}

# Run one timed measurement capturing VmHWM (peak RSS), attn_ms, read/answer tok/s, KV MB, and LOGITS_SHA.
run_arm() {
    _label="$1"
    _kv8="$2"
    _split="$3"
    _max_ctx="$4"
    _msg_file="$5"
    _extra_env="$6"
    _log="$LOCAL_OUT/${PACK}_${_label}.log"
    _prof_env=""
    if [ "$GPU_PROF" = "1" ]; then
        _prof_env="TF_VK_STEP_TIMING=1 TF_VK_GPU_PROF=1"
    fi
    _env="$(common_env) $_prof_env TF_VK_KV8=$_kv8 TF_VK_SPLIT_KV=$_split TF_VK_SPLIT_KV_MIN_CTX=$SPLIT_KV_MIN_CTX TF_VK_SPLIT_KV_CHUNK=$SPLIT_KV_CHUNK TF_VK_MAX_CTX=$_max_ctx TF_VK_CHAT_MAX_TOKENS=$GEN_TOKS $_extra_env"

    cool_down
    _t_pre=$(read_batt_dc)
    "$ADB" shell "sh -c '
        $_env \"$BIN_DIR/fold8-vk-chat\" \"$MODEL_DIR\" \"\$(cat \"$WORK_DIR/$_msg_file\")\" >\"$WORK_DIR/out.txt\" 2>\"$WORK_DIR/err.txt\" &
        pid=\$!
        hwm=0
        while kill -0 \$pid 2>/dev/null; do
            v=\$(awk \"/^VmHWM:/ { val=\\\$2 } END { if (val != \\\"\\\") print val; else print 0 }\" /proc/\$pid/status 2>/dev/null || echo 0)
            case \"\$v\" in \"\"|*[!0-9]*) v=0 ;; esac
            if [ \"\$v\" -gt \"\$hwm\" ]; then hwm=\$v; fi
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
    _stf=$(grep 'VK_STEP_TIMING_FINAL' "$_log" | tail -n 1 || true)
    _gpf=$(grep 'VK_GPU_PROF_FRONT' "$_log" | tail -n 1 || true)
    _hwm=$(grep 'KV8_PEAK_VMHWM_KB=' "$_log" | tail -n 1 || true)

    _read_tps=$(extract_kv "$_prof" "prefill_tps")
    _ptoks=$(extract_kv "$_prof" "prefill_tokens")
    _kv_mb=$(extract_kv "$_ready" "kv_mb")
    _sha=$(extract_kv "$_done" "logits_sha")
    _dec_ms=$(extract_kv "$_done" "decode_ms")
    _mtp_acc=$(extract_kv "$_done" "mtp_acc")
    _ans_tps=$(printf '%s\n' "$_done" | awk '{
        for (i = 1; i <= NF; ++i) {
            if ($i == "tok/s)" && i > 1) {
                v = $(i - 1)
                gsub(/^\(/, "", v)
            }
        }
    } END { if (v != "") print v; else print "n/a" }')
    _attn_ms=$(extract_kv "$_stf" "attn_ms")
    if [ "$_attn_ms" = "n/a" ] && [ -n "$_gpf" ]; then
        _attn_ms=$(extract_kv "$_gpf" "attention")
    fi
    _mtp_ms=$(extract_kv "$_stf" "mtp_ms")
    _hwm_kb=$(extract_kv "$_hwm" "KV8_PEAK_VMHWM_KB")
    _rss_mb=$(awk -v kb="$_hwm_kb" 'BEGIN { if (kb+0 > 0) printf "%.1f", (kb+0)/1024.0; else print "n/a" }')
    _eval_line=$(grep 'VK_EVAL_TAIL_LOGITS_DONE' "$_log" | tail -n 1 || true)

    if [ -n "$_eval_line" ]; then
        echo "RUN pack=$PACK label=$_label kv8=$_kv8 split=$_split max_ctx=$_max_ctx temp_dC=$_t_pre | kv_mb=$_kv_mb peak_rss_mb=$_rss_mb | $_eval_line"
    else
        echo "RUN pack=$PACK label=$_label kv8=$_kv8 split=$_split max_ctx=$_max_ctx ptoks=$_ptoks temp_dC=$_t_pre | read_tps=$_read_tps answer_tps=$_ans_tps decode_ms=$_dec_ms attn_ms=$_attn_ms mtp_ms=$_mtp_ms mtp_acc=$_mtp_acc kv_mb=$_kv_mb peak_rss_mb=$_rss_mb LOGITS_SHA=$_sha"
    fi
    LAST_SHA="$_sha"
}

check_sha_match() {
    _tag="$1"
    _a="$2"
    _b="$3"
    if [ "$_a" != "n/a" ] && [ "$_b" != "n/a" ] && [ "$_a" = "$_b" ]; then
        echo "SHA_CHECK $_tag: PASS exact match ($_a)"
    else
        echo "SHA_CHECK $_tag: FAIL mismatch (old=$_a split=$_b)" >&2
        return 1
    fi
}

LAST_SHA="n/a"
echo "=== KV8 Phone Benchmark & Quality Suite (pack=$PACK mode=$MODE ctx_short=$CTX_SHORT_EFF [est<=$EST_SHORT_TOK] ctx_long=$CTX_LONG_EFF [est<=$EST_LONG_TOK] gpu_prof=$GPU_PROF) ==="

if [ "$MODE" = "all" ] || [ "$MODE" = "speed" ]; then
    echo "--- Phase 1: Interleaved 4K Speed + attn_ms + Memory + LOGITS_SHA (bf16 / kv8_old / kv8_split ABCCBA) ---"
    run_arm "4k_r1_bf16"      0 0 "$CTX_SHORT_EFF" "msg_4k.json" ""
    run_arm "4k_r2_kv8_old"   1 0 "$CTX_SHORT_EFF" "msg_4k.json" ""; SHA_4K_OLD_1="$LAST_SHA"
    run_arm "4k_r3_kv8_split" 1 1 "$CTX_SHORT_EFF" "msg_4k.json" ""; SHA_4K_SPL_1="$LAST_SHA"
    run_arm "4k_r4_kv8_split" 1 1 "$CTX_SHORT_EFF" "msg_4k.json" ""; SHA_4K_SPL_2="$LAST_SHA"
    run_arm "4k_r5_kv8_old"   1 0 "$CTX_SHORT_EFF" "msg_4k.json" ""; SHA_4K_OLD_2="$LAST_SHA"
    run_arm "4k_r6_bf16"      0 0 "$CTX_SHORT_EFF" "msg_4k.json" ""
    check_sha_match "4k_kv8_old_vs_split_r1" "$SHA_4K_OLD_1" "$SHA_4K_SPL_1"
    check_sha_match "4k_kv8_old_vs_split_r2" "$SHA_4K_OLD_2" "$SHA_4K_SPL_2"

    echo "--- Phase 2: Interleaved Long-Context ($CTX_LONG_EFF) Speed + attn_ms + Memory + LOGITS_SHA ---"
    run_arm "long_r1_kv8_split" 1 1 "$CTX_LONG_EFF" "msg_long.json" ""; SHA_LONG_SPL="$LAST_SHA"
    run_arm "long_r2_bf16"      0 0 "$CTX_LONG_EFF" "msg_long.json" ""
    run_arm "long_r3_kv8_old"   1 0 "$CTX_LONG_EFF" "msg_long.json" ""; SHA_LONG_OLD="$LAST_SHA"
    check_sha_match "long_kv8_old_vs_split" "$SHA_LONG_OLD" "$SHA_LONG_SPL"
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "kl" ]; then
    echo "--- Phase 3: Teacher-Forced Next-Token KL on Long Prompt (ctx=$CTX_LONG_EFF tail_n=$TAIL_N) ---"
    run_arm "kl_long_bf16"      0 0 "$CTX_LONG_EFF" "msg_long.json" "TF_VK_EVAL_TAIL_LOGITS=$WORK_DIR/kl_long_bf16.bin TF_VK_EVAL_TAIL_N=$TAIL_N TF_VK_GPU_PROF=0 TF_VK_STEP_TIMING=0"
    run_arm "kl_long_kv8_split" 1 1 "$CTX_LONG_EFF" "msg_long.json" "TF_VK_EVAL_TAIL_LOGITS=$WORK_DIR/kl_long_kv8_split.bin TF_VK_EVAL_TAIL_N=$TAIL_N TF_VK_GPU_PROF=0 TF_VK_STEP_TIMING=0"
    "$ADB" pull "$WORK_DIR/kl_long_bf16.bin"      "$LOCAL_OUT/kl_long_bf16.bin"      >/dev/null
    "$ADB" pull "$WORK_DIR/kl_long_kv8_split.bin" "$LOCAL_OUT/kl_long_kv8_split.bin" >/dev/null
    "$PYTHON_BIN" scripts/compare_kv8_logits.py "$LOCAL_OUT/kl_long_bf16.bin" "$LOCAL_OUT/kl_long_kv8_split.bin" --kl-gate 0.015
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "state" ]; then
    echo "--- Phase 4: TFSTATE1 Save/Load Round-Trip (Prefix Reuse + Bit Identity + Cross-Dtype Refusal) ---"
    _st="$WORK_DIR/kv8_state.tfstate"
    run_arm "state_save_kv8"    1 1 "$CTX_STATE_EFF" "msg_state.json" "TF_VK_STATE_SAVE=$_st TF_VK_CHAT_MAX_TOKENS=16 TF_VK_GPU_PROF=0 TF_VK_STEP_TIMING=0"
    "$ADB" pull "$WORK_DIR/out.txt" "$LOCAL_OUT/state_t1_reply.txt" >/dev/null
    "$PYTHON_BIN" - "$LOCAL_OUT/msg_state.json" "$LOCAL_OUT/state_t1_reply.txt" "$LOCAL_OUT/msg_state_t2.json" <<'PY'
import json, sys
msgs = json.load(open(sys.argv[1]))
reply = open(sys.argv[2]).read().strip()
msgs.append({"role": "assistant", "content": reply})
msgs.append({"role": "user", "content": "State the exact number of QSA layers in one sentence."})
with open(sys.argv[3], "w") as f:
    json.dump(msgs, f)
PY
    "$ADB" push "$LOCAL_OUT/msg_state_t2.json" "$WORK_DIR/" >/dev/null
    run_arm "state_load_kv8_t2" 1 1 "$CTX_STATE_EFF" "msg_state_t2.json" "TF_VK_STATE_LOAD=$_st TF_VK_CHAT_MAX_TOKENS=16 TF_VK_GPU_PROF=0 TF_VK_STEP_TIMING=0"
    run_arm "state_refuse_bf16" 0 0 "$CTX_STATE_EFF" "msg_state_t2.json" "TF_VK_STATE_LOAD=$_st TF_VK_CHAT_MAX_TOKENS=16 TF_VK_GPU_PROF=0 TF_VK_STEP_TIMING=0"
    echo "STATE_BYTES=$("$ADB" shell "wc -c < '$_st' 2>/dev/null || echo 0" | tr -d '\r\n ')"
fi

echo "=== KV8 Phone Suite Complete (logs in $LOCAL_OUT) ==="
