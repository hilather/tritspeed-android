#!/bin/sh
# Interleaved, cooled phone benchmark & quality salvage suite for 8-bit QSA KV cache (Round 4).
# Targets Galaxy S26 over adb using .native/fold8-vk-chat + .native/libtensorfold_vulkan.so.
#
# Runs interleaved within <= 25 min (--mode r4 default, ~23-24 min):
#   Phase 0 (~2.0 min): Serial vs Split 0-bit LOGITS_SHA parity gate (ptoks~560 > min_ctx=512)
#                       for every KV8 arm (kv8_split, kv8_v, kv8_krot, kv8_kg8, kv8_sr).
#   Phase 1 (~7.0 min): Interleaved 4K speed + attn_ms + kv_mb + LOGITS_SHA (ptoks~3972, ctx=6656):
#                       bf16, bf16_split, kv8_split, kv8_v (plus all arms under --all-4k).
#   Phase 2 (~14.8 min): Interleaved 11K (ctx=11264, ptoks~5400, TAIL_N=128) single-pass
#                       speed + attn_ms + kv_mb + LOGITS_SHA + 128-token teacher-forced KL +
#                       BF16 per-layer/per-head/per-token diagnostic (TF_VK_EVAL_TAIL_DIAG)
#                       across ALL 7 arms: bf16, bf16_split, kv8_split, kv8_v, kv8_krot, kv8_kg8, kv8_sr.
#
# Usage:
#   MODEL_DIR=/data/local/tmp/qwen4_dir \
#   TS_PACK=/data/local/tmp/experts_sg.bin \
#   BODY_PACK=/data/local/tmp/body_ts.bin \
#   sh scripts/bench-phone-kv8.sh [--pack sinkguard|twinplane] [--mode r4|speed|kl|state|all] [--all-4k]
set -eu

PACK="sinkguard"
MODE="r4"
ALL_4K=0
while [ $# -gt 0 ]; do
    case "$1" in
        --pack) PACK="$2"; shift 2 ;;
        --mode) MODE="$2"; shift 2 ;;
        --all-4k) ALL_4K=1; shift 1 ;;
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
COOL_S="${COOL_S:-6}"
MAX_TEMP_MC="${MAX_TEMP_MC:-38000}"
GEN_TOKS="${GEN_TOKS:-48}"
SHA_GEN_TOKS="${SHA_GEN_TOKS:-16}"
TAIL_N="${TAIL_N:-128}"
GPU_PROF="${GPU_PROF:-1}"
SPLIT_KV_MIN_CTX="${SPLIT_KV_MIN_CTX:-512}"
SPLIT_KV_CHUNK="${SPLIT_KV_CHUNK:-64}"
CTX_SHORT="${CTX_SHORT:-0}"
CTX_LONG="${CTX_LONG:-11264}"
PROMPT_SHA_WORDS="${PROMPT_SHA_WORDS:-340}"     # ~580 tokens (> SPLIT_KV_MIN_CTX=512)
PROMPT_4K_WORDS="${PROMPT_4K_WORDS:-2350}"      # ~3,972 tokens (exact Round 3 4K prompt)
PROMPT_LONG_WORDS="${PROMPT_LONG_WORDS:-3200}"  # ~5,400 tokens at ctx=11264 (fits all 7 arms <= 25 min; set 4200 for 7,139 tok)
PROMPT_4K_FILE="${PROMPT_4K_FILE:-}"
PROMPT_LONG_FILE="${PROMPT_LONG_FILE:-}"
VOCAB_SIZE="${VOCAB_SIZE:-248320}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "$LOCAL_OUT"
"$ADB" shell "mkdir -p '$WORK_DIR'"

if [ -f .native/libtensorfold_vulkan.so ] && [ -f .native/fold8-vk-chat ]; then
    "$ADB" push .native/libtensorfold_vulkan.so .native/fold8-vk-chat "$BIN_DIR/" >/dev/null
    "$ADB" shell "chmod +x '$BIN_DIR/fold8-vk-chat'"
fi

CTX_SIZES=$("$PYTHON_BIN" - "$LOCAL_OUT" "$PROMPT_SHA_WORDS" "$PROMPT_4K_WORDS" "$PROMPT_LONG_WORDS" "$GEN_TOKS" "$CTX_SHORT" "$CTX_LONG" "$PROMPT_4K_FILE" "$PROMPT_LONG_FILE" <<'PY'
import json, math, os, shutil, sys

out_dir = sys.argv[1]
wsha, w4, wlong, gen_toks = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
req_short, req_long = int(sys.argv[6]), int(sys.argv[7])
f4_in, flong_in = sys.argv[8], sys.argv[9]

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

psha = os.path.join(out_dir, "msg_sha.json")
p4 = os.path.join(out_dir, "msg_4k.json")
plong = os.path.join(out_dir, "msg_long.json")
pstate = os.path.join(out_dir, "msg_state.json")

with open(psha, "w") as f:
    f.write(build_msg(wsha, "DOC-SHA"))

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
    tok_upper = max(int(math.ceil(len(raw) / 2.8)), int(math.ceil(words * 2.0))) + 256
    need = tok_upper + gen_toks + 512
    aligned = ((need + 511) // 512) * 512
    ctx = max(req_ctx, aligned, 1024)
    if ctx > 32768:
        ctx = 32768
    return ctx, tok_upper

ctx_sha, _ = safe_ctx(psha, 1024)
ctx_s, est_s = safe_ctx(p4, req_short)
ctx_l, est_l = safe_ctx(plong, req_long)
ctx_st, _ = safe_ctx(pstate, 1024)
print(f"{ctx_sha} {ctx_s} {ctx_l} {ctx_st} {est_s} {est_l}")
PY
)

set -- $CTX_SIZES
CTX_SHA_EFF="$1"
CTX_SHORT_EFF="$2"
CTX_LONG_EFF="$3"
CTX_STATE_EFF="$4"
EST_SHORT_TOK="$5"
EST_LONG_TOK="$6"

"$ADB" push "$LOCAL_OUT/msg_sha.json" "$LOCAL_OUT/msg_4k.json" "$LOCAL_OUT/msg_long.json" "$LOCAL_OUT/msg_state.json" "$WORK_DIR/" >/dev/null

# Read battery temperature in tenths of degC (safe under pipefail, never uses awk exit).
# Tries dumpsys battery, thermal_zone0, and battery/temp.
read_batt_dc() {
    _t=$("$ADB" shell "dumpsys battery 2>/dev/null || true" \
        | awk '/temperature:/ { val=$2 } END { if (val != "") print val; else print 0 }' \
        | tr -d '\r\n ')
    case "$_t" in ''|*[!0-9]*) _t=0 ;; esac
    if [ "$_t" -eq 0 ]; then
        _t=$("$ADB" shell "cat /sys/class/power_supply/battery/temp 2>/dev/null || echo 0" | tr -d '\r\n ')
        case "$_t" in ''|*[!0-9]*) _t=0 ;; esac
    fi
    if [ "$_t" -eq 0 ]; then
        _tz=$("$ADB" shell "cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null || echo 0" | tr -d '\r\n ')
        case "$_tz" in ''|*[!0-9]*) _tz=0 ;; esac
        if [ "$_tz" -gt 1000 ]; then _t=$((_tz / 100)); elif [ "$_tz" -gt 100 ]; then _t="$_tz"; fi
    fi
    printf '%s' "$_t"
}

cool_down() {
    sleep "$COOL_S"
    _waited=0
    while [ "$_waited" -lt 30 ]; do
        _t=$(read_batt_dc)
        if [ "$_t" -eq 0 ]; then break; fi
        if [ $((_t * 100)) -le "$MAX_TEMP_MC" ]; then break; fi
        sleep 5
        _waited=$((_waited + 5))
    done
}

common_env() {
    _e="LD_LIBRARY_PATH=$BIN_DIR TF_VK_LOGITS_SHA=1 TF_VK_PREFILL_CHUNK=512 TF_VK_PREFILL_MB=1 TF_VK_PREFILL_MOE_MB=1 TF_VK_GPU_PREFILL_BATCH=1 TF_VK_HMX_PREFILL=0"
    if [ -n "$TS_PACK" ]; then _e="$_e TF_VK_TS_PACK=$TS_PACK"; fi
    if [ -n "$BODY_PACK" ]; then _e="$_e TF_VK_TERNARY_BODY=$BODY_PACK"; fi
    if [ -n "$LORA_PACK" ]; then _e="$_e TF_VK_LORA=$LORA_PACK"; fi
    printf '%s' "$_e"
}

# Map arm name -> KV8 environment flags (split flag is passed separately so serial & split share one table).
arm_kv8_env() {
    case "$1" in
        bf16|bf16_split) printf '%s' "TF_VK_KV8=0" ;;
        kv8|kv8_split)   printf '%s' "TF_VK_KV8=1" ;;
        kv8_v)           printf '%s' "TF_VK_KV8=v" ;;
        kv8_krot)        printf '%s' "TF_VK_KV8=1 TF_VK_KV8_K_ROT=1" ;;
        kv8_kg8)         printf '%s' "TF_VK_KV8=1 TF_VK_KV8_K_G8=1" ;;
        kv8_sr)          printf '%s' "TF_VK_KV8=1 TF_VK_KV8_SINK_N=16 TF_VK_KV8_RECENT_W=128" ;;
        kv8_krot_sr)     printf '%s' "TF_VK_KV8=1 TF_VK_KV8_K_ROT=1 TF_VK_KV8_SINK_N=16 TF_VK_KV8_RECENT_W=128" ;;
        *) echo "unknown arm: $1" >&2; exit 2 ;;
    esac
}

extract_kv() {
    _line="$1"
    _key="$2"
    printf '%s\n' "$_line" | awk -v k="${_key}=" '{
        for (i = 1; i <= NF; ++i) {
            if (index($i, k) == 1) v = substr($i, length(k) + 1)
        }
    } END { if (v != "") print v; else print "n/a" }'
}

run_arm() {
    _label="$1"
    _arm="$2"
    _split="$3"
    _max_ctx="$4"
    _msg_file="$5"
    _gen_toks="$6"
    _extra_env="$7"
    _log="$LOCAL_OUT/${PACK}_${_label}.log"
    _prof_env=""
    if [ "$GPU_PROF" = "1" ]; then
        _prof_env="TF_VK_STEP_TIMING=1 TF_VK_GPU_PROF=1"
    fi
    _kv_env="$(arm_kv8_env "$_arm")"
    _env="$(common_env) $_prof_env $_kv_env TF_VK_SPLIT_KV=$_split TF_VK_SPLIT_KV_MIN_CTX=$SPLIT_KV_MIN_CTX TF_VK_SPLIT_KV_CHUNK=$SPLIT_KV_CHUNK TF_VK_MAX_CTX=$_max_ctx TF_VK_CHAT_MAX_TOKENS=$_gen_toks $_extra_env"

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
    _kv_cfg=$(extract_kv "$_ready" "kv8_cfg")
    _sha=$(extract_kv "$_done" "logits_sha")
    _dec_ms=$(extract_kv "$_done" "decode_ms")
    _mtp_acc=$(extract_kv "$_done" "mtp_acc")
    _ans_tps=$(printf '%s\n' "$_done" | awk '{
        for (i = 1; i <= NF; ++i) {
            if ($i == "tok/s)" && i > 1) { v = $(i - 1); gsub(/^\(/, "", v) }
        }
    } END { if (v != "") print v; else print "n/a" }')
    _attn_ms=$(extract_kv "$_stf" "attn_ms")
    if [ "$_attn_ms" = "n/a" ] && [ -n "$_gpf" ]; then _attn_ms=$(extract_kv "$_gpf" "attention"); fi
    _mtp_ms=$(extract_kv "$_stf" "mtp_ms")
    _hwm_kb=$(extract_kv "$_hwm" "KV8_PEAK_VMHWM_KB")
    _rss_mb=$(awk -v kb="$_hwm_kb" 'BEGIN { if (kb+0 > 0) printf "%.1f", (kb+0)/1024.0; else print "n/a" }')

    echo "RUN pack=$PACK label=$_label arm=$_arm split=$_split kv8_cfg=$_kv_cfg max_ctx=$_max_ctx ptoks=$_ptoks temp_dC=$_t_pre | read_tps=$_read_tps answer_tps=$_ans_tps decode_ms=$_dec_ms attn_ms=$_attn_ms mtp_ms=$_mtp_ms mtp_acc=$_mtp_acc kv_mb=$_kv_mb peak_rss_mb=$_rss_mb LOGITS_SHA=$_sha"
    LAST_SHA="$_sha"
}

check_sha_match() {
    _tag="$1"; _a="$2"; _b="$3"
    if [ "$_a" != "n/a" ] && [ "$_b" != "n/a" ] && [ "$_a" = "$_b" ]; then
        echo "SHA_CHECK $_tag: PASS exact match ($_a)"
    else
        echo "SHA_CHECK $_tag: FAIL mismatch (serial=$_a split=$_b)" >&2
        SHA_FAILS=$((SHA_FAILS + 1))
    fi
}

LAST_SHA="n/a"
SHA_FAILS=0
echo "=== KV8 Round 4 Phone Benchmark & Quality Suite (pack=$PACK mode=$MODE ctx_short=$CTX_SHORT_EFF [est<=$EST_SHORT_TOK] ctx_long=$CTX_LONG_EFF [est<=$EST_LONG_TOK] tail_n=$TAIL_N gpu_prof=$GPU_PROF) ==="

if [ "$MODE" = "r4" ] || [ "$MODE" = "all" ] || [ "$MODE" = "speed" ]; then
    echo "--- Phase 0: Serial vs Split 0-Bit LOGITS_SHA Parity Gate (ctx=$CTX_SHA_EFF, ptoks>512) ---"
    for _a in kv8_split kv8_v kv8_krot kv8_kg8 kv8_sr; do
        run_arm "sha_${_a}_ser" "$_a" 0 "$CTX_SHA_EFF" "msg_sha.json" "$SHA_GEN_TOKS" "TF_VK_GPU_PROF=0 TF_VK_STEP_TIMING=0"
        _s_ser="$LAST_SHA"
        run_arm "sha_${_a}_spl" "$_a" 1 "$CTX_SHA_EFF" "msg_sha.json" "$SHA_GEN_TOKS" "TF_VK_GPU_PROF=0 TF_VK_STEP_TIMING=0"
        _s_spl="$LAST_SHA"
        check_sha_match "sha_${_a}_serial_vs_split" "$_s_ser" "$_s_spl"
    done

    echo "--- Phase 1: Interleaved 4K Speed + attn_ms + KV Size + LOGITS_SHA (ctx=$CTX_SHORT_EFF) ---"
    run_arm "4k_bf16"       "bf16"       0 "$CTX_SHORT_EFF" "msg_4k.json" "$GEN_TOKS" ""; SHA_4K_BF16="$LAST_SHA"
    run_arm "4k_bf16_split" "bf16_split" 1 "$CTX_SHORT_EFF" "msg_4k.json" "$GEN_TOKS" ""; SHA_4K_BF16_SPL="$LAST_SHA"
    run_arm "4k_kv8_split"  "kv8_split"  1 "$CTX_SHORT_EFF" "msg_4k.json" "$GEN_TOKS" ""
    run_arm "4k_kv8_v"      "kv8_v"      1 "$CTX_SHORT_EFF" "msg_4k.json" "$GEN_TOKS" ""
    check_sha_match "4k_bf16_serial_vs_split" "$SHA_4K_BF16" "$SHA_4K_BF16_SPL"
    if [ "$ALL_4K" = "1" ]; then
        run_arm "4k_kv8_krot" "kv8_krot" 1 "$CTX_SHORT_EFF" "msg_4k.json" "$GEN_TOKS" ""
        run_arm "4k_kv8_kg8"  "kv8_kg8"  1 "$CTX_SHORT_EFF" "msg_4k.json" "$GEN_TOKS" ""
        run_arm "4k_kv8_sr"   "kv8_sr"   1 "$CTX_SHORT_EFF" "msg_4k.json" "$GEN_TOKS" ""
    fi
fi

if [ "$MODE" = "r4" ] || [ "$MODE" = "all" ] || [ "$MODE" = "kl" ]; then
    echo "--- Phase 2: Interleaved 11K (ctx=$CTX_LONG_EFF) Speed + attn_ms + KV Size + LOGITS_SHA + ${TAIL_N}-Token KL + BF16 Diag ---"
    _diag_dev="$WORK_DIR/kl_11k_bf16_diag.tsv"
    run_arm "11k_bf16"       "bf16"       0 "$CTX_LONG_EFF" "msg_long.json" "$GEN_TOKS" "TF_VK_EVAL_TAIL_LOGITS=$WORK_DIR/kl_11k_bf16.bin TF_VK_EVAL_TAIL_N=$TAIL_N TF_VK_EVAL_TAIL_DIAG=$_diag_dev TF_VK_EVAL_TAIL_AND_GEN=1"
    SHA_11K_BF16="$LAST_SHA"
    run_arm "11k_kv8_split"  "kv8_split"  1 "$CTX_LONG_EFF" "msg_long.json" "$GEN_TOKS" "TF_VK_EVAL_TAIL_LOGITS=$WORK_DIR/kl_11k_kv8_split.bin TF_VK_EVAL_TAIL_N=$TAIL_N TF_VK_EVAL_TAIL_AND_GEN=1"
    run_arm "11k_kv8_v"      "kv8_v"      1 "$CTX_LONG_EFF" "msg_long.json" "$GEN_TOKS" "TF_VK_EVAL_TAIL_LOGITS=$WORK_DIR/kl_11k_kv8_v.bin TF_VK_EVAL_TAIL_N=$TAIL_N TF_VK_EVAL_TAIL_AND_GEN=1"
    run_arm "11k_kv8_krot"   "kv8_krot"   1 "$CTX_LONG_EFF" "msg_long.json" "$GEN_TOKS" "TF_VK_EVAL_TAIL_LOGITS=$WORK_DIR/kl_11k_kv8_krot.bin TF_VK_EVAL_TAIL_N=$TAIL_N TF_VK_EVAL_TAIL_AND_GEN=1"
    run_arm "11k_kv8_kg8"    "kv8_kg8"    1 "$CTX_LONG_EFF" "msg_long.json" "$GEN_TOKS" "TF_VK_EVAL_TAIL_LOGITS=$WORK_DIR/kl_11k_kv8_kg8.bin TF_VK_EVAL_TAIL_N=$TAIL_N TF_VK_EVAL_TAIL_AND_GEN=1"
    run_arm "11k_kv8_sr"     "kv8_sr"     1 "$CTX_LONG_EFF" "msg_long.json" "$GEN_TOKS" "TF_VK_EVAL_TAIL_LOGITS=$WORK_DIR/kl_11k_kv8_sr.bin TF_VK_EVAL_TAIL_N=$TAIL_N TF_VK_EVAL_TAIL_AND_GEN=1"
    run_arm "11k_bf16_split" "bf16_split" 1 "$CTX_LONG_EFF" "msg_long.json" "$GEN_TOKS" "TF_VK_EVAL_TAIL_LOGITS=$WORK_DIR/kl_11k_bf16_split.bin TF_VK_EVAL_TAIL_N=$TAIL_N TF_VK_EVAL_TAIL_AND_GEN=1"
    SHA_11K_BF16_SPL="$LAST_SHA"
    check_sha_match "11k_bf16_serial_vs_split" "$SHA_11K_BF16" "$SHA_11K_BF16_SPL"

    echo "--- Phase 2b: Pull Logits + Diag & Score KL Gate (kl<=0.015, top1>=95%, tail_n=$TAIL_N) ---"
    "$ADB" pull "$WORK_DIR/kl_11k_bf16.bin" "$LOCAL_OUT/kl_11k_bf16.bin" >/dev/null
    "$ADB" pull "$_diag_dev" "$LOCAL_OUT/kl_11k_bf16_diag.tsv" >/dev/null || true
    for _a in kv8_split kv8_v kv8_krot kv8_kg8 kv8_sr; do
        "$ADB" pull "$WORK_DIR/kl_11k_${_a}.bin" "$LOCAL_OUT/kl_11k_${_a}.bin" >/dev/null
        if [ "$_a" = "kv8_split" ] && [ -f "$LOCAL_OUT/kl_11k_bf16_diag.tsv" ]; then
            "$PYTHON_BIN" scripts/compare_kv8_logits.py "$LOCAL_OUT/kl_11k_bf16.bin" "$LOCAL_OUT/kl_11k_${_a}.bin" \
                --vocab "$VOCAB_SIZE" --kl-gate 0.015 --top1-gate 0.95 --tag "$_a" --tail-top 10 --diag "$LOCAL_OUT/kl_11k_bf16_diag.tsv" --no-fail-exit
        else
            "$PYTHON_BIN" scripts/compare_kv8_logits.py "$LOCAL_OUT/kl_11k_bf16.bin" "$LOCAL_OUT/kl_11k_${_a}.bin" \
                --vocab "$VOCAB_SIZE" --kl-gate 0.015 --top1-gate 0.95 --tag "$_a" --tail-top 5 --no-fail-exit
        fi
    done
fi

if [ "$MODE" = "all" ] || [ "$MODE" = "state" ]; then
    echo "--- Phase 3: TFSTATE1 Save/Load Round-Trip + Cross-Variant Refusal ---"
    _st="$WORK_DIR/kv8_state.tfstate"
    run_arm "state_save_kv8"      "kv8_krot" 1 "$CTX_STATE_EFF" "msg_state.json" 16 "TF_VK_STATE_SAVE=$_st TF_VK_GPU_PROF=0 TF_VK_STEP_TIMING=0"
    run_arm "state_load_same"     "kv8_krot" 1 "$CTX_STATE_EFF" "msg_state.json" 16 "TF_VK_STATE_LOAD=$_st TF_VK_GPU_PROF=0 TF_VK_STEP_TIMING=0"
    run_arm "state_refuse_diff"   "kv8_split" 1 "$CTX_STATE_EFF" "msg_state.json" 16 "TF_VK_STATE_LOAD=$_st TF_VK_GPU_PROF=0 TF_VK_STEP_TIMING=0"
    run_arm "state_refuse_bf16"   "bf16"      0 "$CTX_STATE_EFF" "msg_state.json" 16 "TF_VK_STATE_LOAD=$_st TF_VK_GPU_PROF=0 TF_VK_STEP_TIMING=0"
    echo "STATE_BYTES=$("$ADB" shell "wc -c < '$_st' 2>/dev/null || echo 0" | tr -d '\r\n ')"
fi

if [ "$SHA_FAILS" -gt 0 ]; then
    echo "=== KV8 Round 4 Suite FAILED ($SHA_FAILS SHA mismatch(es)) ===" >&2
    exit 1
fi
echo "=== KV8 Round 4 Phone Suite Complete (logs in $LOCAL_OUT) ==="
