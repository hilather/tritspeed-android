#!/usr/bin/env bash
# On-device verification for in-budget reasoning reserve, presence penalty, and DRY defaults.
# Runs in one sitting (<= 20 min) over adb using fold8-vk-chat, discovering twinplane and/or
# sinkguard packs the same way the app and existing scripts do.
#
# Logs IDs, SHA digests, and counts ONLY (stdout from fold8-vk-chat is discarded so no model
# text is ever written to logs).
#
# Usage:
#   sh scripts/build-native.sh
#   bash scripts/phone-think-reserve.sh
#
# Optional env overrides:
#   ADB_SERIAL           adb device serial (if multiple devices attached)
#   PACKS                auto | twinplane | sinkguard | both   (default: auto)
#   MODEL_DIR            override base model folder on phone
#   TWINPLANE_PACK       override experts_ts.bin path on phone
#   SINKGUARD_PACK       override experts_oneplane.bin path on phone
#   HERETIC_EDIT         override heretic_experts.tshe path on phone
#   ROUTER_OVERRIDE      override router_override.safetensors path on phone
#   LORA_PATH            optional TF_VK_LORA path on phone
#   BODY_PACK            optional TF_VK_TERNARY_BODY path on phone
#   BASELINE_SHA         optional 16-hex baseline logits_sha for flags-off identity check
#   BUDGET_SMALL         small budget for exact force test (default: 64)
#   RESERVE_SMALL        reserve for small-budget force test (default: 16; trigger at 48)
#   TRIVIA_BUDGET        budget for short trivia-style set (default: 256)
#   TRIVIA_RESERVE       reserve for short trivia-style set (default: 64; trigger at 192)
#   COOLDOWN_S           seconds between packs (default: 5)
#   LOG_DIR              local log directory (default: .native/phone-think-reserve-logs)

set -euo pipefail

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
VK_OUT_DIR="${VK_OUT_DIR:-$ROOT/.native}"
LOG_DIR="${LOG_DIR:-$VK_OUT_DIR/phone-think-reserve-logs}"
mkdir -p "$LOG_DIR"

ADB=(adb)
if [ -n "${ADB_SERIAL:-}" ]; then
    ADB=(adb -s "$ADB_SERIAL")
fi

PACKS="${PACKS:-auto}"
BUDGET_SMALL="${BUDGET_SMALL:-64}"
RESERVE_SMALL="${RESERVE_SMALL:-16}"
TRIVIA_BUDGET="${TRIVIA_BUDGET:-256}"
TRIVIA_RESERVE="${TRIVIA_RESERVE:-64}"
COOLDOWN_S="${COOLDOWN_S:-5}"
THINK_CLOSE_ID=248069
PHONE_BIN_DIR="${PHONE_BIN_DIR:-/data/local/tmp/tf_think_reserve}"

adb_sh() {
    "${ADB[@]}" shell "$@"
}

phone_file_exists() {
    adb_sh "[ -f '$1' ] && [ -r '$1' ] && echo 1 || echo 0" | tr -d '\r\n'
}

phone_dir_exists() {
    adb_sh "[ -d '$1' ] && echo 1 || echo 0" | tr -d '\r\n'
}

find_first_file() {
    for p in "$@"; do
        if [ -n "$p" ] && [ "$(phone_file_exists "$p")" = "1" ]; then
            printf '%s\n' "$p"
            return 0
        fi
    done
    return 1
}

find_first_dir() {
    for d in "$@"; do
        if [ -n "$d" ] && [ "$(phone_dir_exists "$d")" = "1" ]; then
            printf '%s\n' "$d"
            return 0
        fi
    done
    return 1
}

# Verify binary + device before running.
if [ ! -x "$VK_OUT_DIR/fold8-vk-chat" ] || [ ! -f "$VK_OUT_DIR/libtensorfold_vulkan.so" ]; then
    echo "ERROR: Missing $VK_OUT_DIR/fold8-vk-chat or libtensorfold_vulkan.so. Run 'sh scripts/build-native.sh' first." >&2
    exit 1
fi

"${ADB[@]}" get-state >/dev/null
adb_sh "mkdir -p '$PHONE_BIN_DIR'"
"${ADB[@]}" push "$VK_OUT_DIR/libtensorfold_vulkan.so" "$PHONE_BIN_DIR/libtensorfold_vulkan.so" >/dev/null
"${ADB[@]}" push "$VK_OUT_DIR/fold8-vk-chat" "$PHONE_BIN_DIR/fold8-vk-chat" >/dev/null
adb_sh "chmod 755 '$PHONE_BIN_DIR/fold8-vk-chat'"

# Discover model dirs and packs the same way EngineSetup.java / ModelCatalog.java do.
EXT_BASE="/sdcard/Android/data/com.thinkoff.tensorfold/files"
TP_DIR_CAND="${MODEL_DIR:-}"
if [ -z "$TP_DIR_CAND" ]; then
    TP_DIR_CAND=$(find_first_dir \
        "$EXT_BASE/Qwen4-35B-A3B-Heretic-NVFP4" \
        "/data/local/tmp/Qwen4-35B-A3B-Heretic-NVFP4" || true)
fi
SG_DIR_CAND=$(find_first_dir \
    "$EXT_BASE/Qwen4-35B-A3B-OnePlane" \
    "/data/local/tmp/Qwen4-35B-A3B-OnePlane" \
    "$TP_DIR_CAND" || true)

TP_PACK="${TWINPLANE_PACK:-}"
if [ -z "$TP_PACK" ]; then
    TP_PACK=$(find_first_file \
        "${TP_DIR_CAND:+$TP_DIR_CAND/experts_ts.bin}" \
        "/data/local/tmp/experts_ts.bin" || true)
fi

SG_PACK="${SINKGUARD_PACK:-}"
if [ -z "$SG_PACK" ]; then
    SG_PACK=$(find_first_file \
        "${SG_DIR_CAND:+$SG_DIR_CAND/experts_oneplane.bin}" \
        "${TP_DIR_CAND:+$TP_DIR_CAND/experts_oneplane.bin}" \
        "/data/local/tmp/experts_oneplane.bin" \
        "/data/local/tmp/experts_sinkguard.bin" || true)
fi

TP_HERETIC="${HERETIC_EDIT:-}"
if [ -z "$TP_HERETIC" ]; then
    TP_HERETIC=$(find_first_file \
        "${TP_DIR_CAND:+$TP_DIR_CAND/heretic_experts.tshe}" \
        "${TP_DIR_CAND:+$TP_DIR_CAND/heretic_qwen4_nocol_experts_only.tshe}" \
        "/data/local/tmp/heretic_experts.tshe" || true)
fi

SG_ROUTER="${ROUTER_OVERRIDE:-}"
if [ -z "$SG_ROUTER" ] && [ -n "$SG_DIR_CAND" ]; then
    SG_ROUTER=$(find_first_file \
        "$SG_DIR_CAND/router_override.safetensors" \
        "/data/local/tmp/router_override.safetensors" || true)
fi

# Helper: run one fold8-vk-chat invocation on phone; discard stdout (no text in logs), save stderr.
run_phone_case() {
    local out_err="$1"
    local mdir="$2"
    local extra_env="$3"
    local msg_json="$4"
    # Escape single quotes in JSON for remote sh -c.
    local esc_json
    esc_json=$(printf '%s' "$msg_json" | sed "s/'/'\\\\''/g")
    local cmd="LD_LIBRARY_PATH='$PHONE_BIN_DIR' TF_VK_DISABLE_PREFIX_REUSE=1 TF_VK_LOGITS_SHA=1 TF_VK_PRINT_IDS=1 $extra_env '$PHONE_BIN_DIR/fold8-vk-chat' '$mdir' '$esc_json' 2>&1 >/dev/null"
    adb_sh "$cmd" >"$out_err" || {
        echo "ERROR: fold8-vk-chat failed; see $out_err" >&2
        tail -n 20 "$out_err" >&2
        return 1
    }
}

parse_field() {
    local file="$1"
    local pattern="$2"
    local key="$3"
    grep "$pattern" "$file" | tail -n 1 | sed -n "s/.*${key}=\([^ ]*\).*/\1/p" | tr -d '\r\n'
}

parse_ids_csv() {
    local file="$1"
    # Extract integer list from: VK_CHAT_IDS { 12, 34, ... }
    grep 'VK_CHAT_IDS' "$file" | tail -n 1 | sed 's/.*{//; s/}.*//; s/ //g' | tr -d '\r\n'
}

id_at_index() {
    local csv="$1"
    local idx="$2" # 0-based
    local one_based=$((idx + 1))
    printf '%s\n' "$csv" | cut -d',' -f"$one_based"
}

ids_prefix() {
    local csv="$1"
    local count="$2"
    printf '%s\n' "$csv" | cut -d',' -f"1-${count}"
}

count_csv() {
    local csv="$1"
    if [ -z "$csv" ]; then
        echo 0
    else
        printf '%s\n' "$csv" | awk -F',' '{print NF}'
    fi
}

# Fixed public prompts (no private eval text).
PROMPT_FIXED='[{"role":"user","content":"Compare the best, average, and worst-case time complexity of merge sort, heapsort, and quicksort, and derive the recurrence relation for each."}]'
PROMPT_FLAGS_OFF='[{"role":"user","content":"What is the capital of Finland? Answer in one word."}]'
TRIVIA_PROMPTS=(
    '[{"role":"user","content":"What is the chemical symbol for tungsten? Reply briefly."}]'
    '[{"role":"user","content":"Which planet in the solar system has the most known moons? Reply briefly."}]'
    '[{"role":"user","content":"In what year did the Apollo 11 Moon landing take place? Reply briefly."}]'
    '[{"role":"user","content":"What is the largest river in South America by discharge volume? Reply briefly."}]'
    '[{"role":"user","content":"Who wrote the novel Pride and Prejudice? Reply briefly."}]'
)

FAILS=0
fail() {
    echo "FAIL: $*" >&2
    FAILS=$((FAILS + 1))
}

pass() {
    echo "PASS: $*"
}

check_pack() {
    local label="$1"
    local mdir="$2"
    local pack_path="$3"
    local heretic_path="$4"
    local router_path="$5"

    echo "================================================================"
    echo "Pack: $label"
    echo "  model_dir: $mdir"
    echo "  pack:      $pack_path"
    echo "  heretic:   ${heretic_path:-none}"
    echo "  router:    ${router_path:-none}"
    echo "================================================================"

    local base_env="TF_VK_TS_PACK='$pack_path' TF_VK_PREFILL_CHUNK=512 TF_VK_PREFILL_MOE_MB=1 TF_VK_PREFILL_MB=1 TF_VK_GDN_CHUNK=16 TF_VK_PF_AUTO=1 TF_VK_MAX_CTX=4096"
    if [ -n "$heretic_path" ]; then
        base_env="$base_env TF_VK_HERETIC_EDIT='$heretic_path' TF_VK_HERETIC_EXPERTS_ONLY=1"
    fi
    if [ -n "$router_path" ]; then
        base_env="$base_env TF_VK_ROUTER_OVERRIDE='$router_path'"
    fi
    if [ -n "${LORA_PATH:-}" ]; then
        base_env="$base_env TF_VK_LORA='$LORA_PATH'"
    fi
    if [ -n "${BODY_PACK:-}" ]; then
        base_env="$base_env TF_VK_TERNARY_BODY='$BODY_PACK'"
    fi

    local eff_small
    local quarter=$((BUDGET_SMALL / 4))
    if [ "$quarter" -lt 1 ]; then quarter=1; fi
    if [ "$RESERVE_SMALL" -lt "$quarter" ]; then eff_small="$RESERVE_SMALL"; else eff_small="$quarter"; fi
    local trigger_pos=$((BUDGET_SMALL - eff_small))

    # --- 1. Flags-off identity (reproduces current build SHA + deterministic repeat) ---
    local f_off1="$LOG_DIR/${label}_flags_off_1.err"
    local f_off2="$LOG_DIR/${label}_flags_off_2.err"
    run_phone_case "$f_off1" "$mdir" "$base_env TF_VK_REASONING_EFFORT=off TF_VK_CHAT_MAX_TOKENS=64" "$PROMPT_FLAGS_OFF"
    run_phone_case "$f_off2" "$mdir" "$base_env TF_VK_REASONING_EFFORT=off TF_VK_CHAT_MAX_TOKENS=64 TF_VK_THINK_RESERVE=0 TF_VK_PRESENCE=0 TF_VK_DRY_MULT=0" "$PROMPT_FLAGS_OFF"
    local sha_off1 sha_off2 rf_off1 rf_off2
    sha_off1=$(parse_field "$f_off1" 'VK_CHAT_DONE' 'logits_sha')
    sha_off2=$(parse_field "$f_off2" 'VK_CHAT_DONE' 'logits_sha')
    rf_off1=$(parse_field "$f_off1" 'VK_CHAT_DONE' 'reserve_forced')
    rf_off2=$(parse_field "$f_off2" 'VK_CHAT_DONE' 'reserve_forced')
    echo "  [1] flags_off unset_sha=$sha_off1 zero_sha=$sha_off2 reserve_forced=$rf_off1/$rf_off2"
    if [ -n "$sha_off1" ] && [ "$sha_off1" = "$sha_off2" ] && [ "$rf_off1" = "0" ] && [ "$rf_off2" = "0" ]; then
        pass "[$label] flags unset == explicit 0 (logits_sha=$sha_off1)"
    else
        fail "[$label] flags unset vs explicit 0 mismatch ($sha_off1 vs $sha_off2, rf=$rf_off1/$rf_off2)"
    fi
    if [ -n "${BASELINE_SHA:-}" ]; then
        if [ "$sha_off1" = "$BASELINE_SHA" ]; then
            pass "[$label] flags-off matches BASELINE_SHA=$BASELINE_SHA"
        else
            fail "[$label] flags-off sha $sha_off1 != BASELINE_SHA $BASELINE_SHA"
        fi
    fi

    # --- 2. Fixed prompt: reserve off vs on at small budget ---
    local f_res_off="$LOG_DIR/${label}_res_off.err"
    local f_res_on="$LOG_DIR/${label}_res_on.err"
    run_phone_case "$f_res_off" "$mdir" "$base_env TF_VK_REASONING_EFFORT=high TF_VK_CHAT_MAX_TOKENS=$BUDGET_SMALL TF_VK_LOGITS_SHA_AT=$trigger_pos" "$PROMPT_FIXED"
    run_phone_case "$f_res_on"  "$mdir" "$base_env TF_VK_REASONING_EFFORT=high TF_VK_CHAT_MAX_TOKENS=$BUDGET_SMALL TF_VK_THINK_RESERVE=$RESERVE_SMALL TF_VK_LOGITS_SHA_AT=$trigger_pos" "$PROMPT_FIXED"

    local sha_at_off sha_at_on sha_full_off sha_full_on rf_on ids_off ids_on tok_at_trig pre_off pre_on
    sha_at_off=$(parse_field "$f_res_off" 'VK_LOGITS_SHA_AT' 'sha')
    sha_at_on=$(parse_field "$f_res_on" 'VK_LOGITS_SHA_AT' 'sha')
    sha_full_off=$(parse_field "$f_res_off" 'VK_CHAT_DONE' 'logits_sha')
    sha_full_on=$(parse_field "$f_res_on" 'VK_CHAT_DONE' 'logits_sha')
    rf_on=$(parse_field "$f_res_on" 'VK_CHAT_DONE' 'reserve_forced')
    ids_off=$(parse_ids_csv "$f_res_off")
    ids_on=$(parse_ids_csv "$f_res_on")
    tok_at_trig=$(id_at_index "$ids_on" "$trigger_pos")
    pre_off=$(ids_prefix "$ids_off" "$trigger_pos")
    pre_on=$(ids_prefix "$ids_on" "$trigger_pos")
    echo "  [2] small_budget=$BUDGET_SMALL reserve=$RESERVE_SMALL trigger=$trigger_pos sha_at_off=$sha_at_off sha_at_on=$sha_at_on tok[$trigger_pos]=$tok_at_trig reserve_forced=$rf_on full_off=$sha_full_off full_on=$sha_full_on"

    if [ -n "$sha_at_off" ] && [ "$sha_at_off" = "$sha_at_on" ] && [ "$pre_off" = "$pre_on" ]; then
        pass "[$label] logits SHA and token IDs identical up to forced position $trigger_pos ($sha_at_on)"
    else
        fail "[$label] prefix diverged before forced position $trigger_pos (sha $sha_at_off vs $sha_at_on)"
    fi
    if [ "$rf_on" = "1" ] && [ "$tok_at_trig" = "$THINK_CLOSE_ID" ]; then
        pass "[$label] forced </think> ($THINK_CLOSE_ID) landed at exact index $trigger_pos"
    else
        fail "[$label] expected reserve_forced=1 and tok[$trigger_pos]=$THINK_CLOSE_ID (got rf=$rf_on, tok=$tok_at_trig)"
    fi

    # Already-closed prompt (thinking off) with reserve enabled -> no-op, identical SHA.
    local f_closed="$LOG_DIR/${label}_closed_res.err"
    run_phone_case "$f_closed" "$mdir" "$base_env TF_VK_REASONING_EFFORT=off TF_VK_CHAT_MAX_TOKENS=64 TF_VK_THINK_RESERVE=$RESERVE_SMALL" "$PROMPT_FLAGS_OFF"
    local sha_closed rf_closed
    sha_closed=$(parse_field "$f_closed" 'VK_CHAT_DONE' 'logits_sha')
    rf_closed=$(parse_field "$f_closed" 'VK_CHAT_DONE' 'reserve_forced')
    if [ "$sha_closed" = "$sha_off1" ] && [ "$rf_closed" = "0" ]; then
        pass "[$label] already-closed prompt unaffected by reserve (sha=$sha_closed, rf=0)"
    else
        fail "[$label] already-closed prompt changed under reserve (sha=$sha_closed vs $sha_off1, rf=$rf_closed)"
    fi

    # --- 3. Presence penalty 0 vs 0.15 ---
    local f_pres0="$LOG_DIR/${label}_pres_0.err"
    local f_pres15="$LOG_DIR/${label}_pres_015.err"
    run_phone_case "$f_pres0"  "$mdir" "$base_env TF_VK_REASONING_EFFORT=off TF_VK_CHAT_MAX_TOKENS=64 TF_VK_PRESENCE=0" "$PROMPT_FIXED"
    run_phone_case "$f_pres15" "$mdir" "$base_env TF_VK_REASONING_EFFORT=off TF_VK_CHAT_MAX_TOKENS=64 TF_VK_PRESENCE=0.15" "$PROMPT_FIXED"
    local f_pres_unset="$LOG_DIR/${label}_pres_unset.err"
    run_phone_case "$f_pres_unset" "$mdir" "$base_env TF_VK_REASONING_EFFORT=off TF_VK_CHAT_MAX_TOKENS=64" "$PROMPT_FIXED"
    local sha_pu sha_p0 sha_p15
    sha_pu=$(parse_field "$f_pres_unset" 'VK_CHAT_DONE' 'logits_sha')
    sha_p0=$(parse_field "$f_pres0" 'VK_CHAT_DONE' 'logits_sha')
    sha_p15=$(parse_field "$f_pres15" 'VK_CHAT_DONE' 'logits_sha')
    echo "  [3] presence unset=$sha_pu p0=$sha_p0 p0.15=$sha_p15"
    if [ -n "$sha_pu" ] && [ "$sha_pu" = "$sha_p0" ]; then
        pass "[$label] presence=0 identical to unset ($sha_p0)"
    else
        fail "[$label] presence=0 differed from unset ($sha_p0 vs $sha_pu)"
    fi
    if [ -n "$sha_p15" ] && [ "$sha_p15" != "$sha_p0" ]; then
        pass "[$label] presence=0.15 modifies logits ($sha_p15 != $sha_p0)"
    else
        fail "[$label] presence=0.15 did not change logits ($sha_p15 == $sha_p0)"
    fi

    # --- 4. Short trivia-style set: closed share & answer tokens (IDs and counts only, no text) ---
    local dell_env="$base_env TF_VK_REASONING_EFFORT=high TF_VK_CHAT_MAX_TOKENS=$TRIVIA_BUDGET TF_VK_DRY_MULT=0.8 TF_VK_DRY_BASE=1.75 TF_VK_DRY_ALLOWED=2 TF_VK_DRY_LAST_N=4096 TF_VK_PRESENCE=0.15"
    local n_items="${#TRIVIA_PROMPTS[@]}"
    for mode in off on; do
        local res_val=0
        if [ "$mode" = "on" ]; then res_val="$TRIVIA_RESERVE"; fi
        local closed_cnt=0
        local forced_cnt=0
        local total_ans_toks=0
        local total_gen_toks=0
        echo "  [4] trivia set (n=$n_items, budget=$TRIVIA_BUDGET, reserve=$res_val, DRY=0.8/1.75/2/4096, presence=0.15):"
        local idx=0
        while [ "$idx" -lt "$n_items" ]; do
            local f_tr="$LOG_DIR/${label}_trivia_${mode}_${idx}.err"
            run_phone_case "$f_tr" "$mdir" "$dell_env TF_VK_THINK_RESERVE=$res_val" "${TRIVIA_PROMPTS[$idx]}"
            local gen_n think_t rf_t sha_t ans_t closed_i
            gen_n=$(parse_field "$f_tr" 'VK_CHAT_DONE' 'generated')
            think_t=$(parse_field "$f_tr" 'VK_THINK_SPLIT' 'think_tokens')
            rf_t=$(parse_field "$f_tr" 'VK_CHAT_DONE' 'reserve_forced')
            sha_t=$(parse_field "$f_tr" 'VK_CHAT_DONE' 'logits_sha')
            if [ -n "$think_t" ] && [ "$think_t" != "none" ]; then
                closed_i=1
                ans_t=$((gen_n - think_t - 1))
                if [ "$ans_t" -lt 0 ]; then ans_t=0; fi
            else
                closed_i=0
                ans_t=0
            fi
            closed_cnt=$((closed_cnt + closed_i))
            if [ "$rf_t" = "1" ]; then forced_cnt=$((forced_cnt + 1)); fi
            total_ans_toks=$((total_ans_toks + ans_t))
            total_gen_toks=$((total_gen_toks + gen_n))
            echo "      item=$idx gen=$gen_n think=$think_t answer_toks=$ans_t closed=$closed_i reserve_forced=$rf_t sha=$sha_t"
            idx=$((idx + 1))
        done
        echo "      SUMMARY mode=$mode closed=${closed_cnt}/${n_items} forced=${forced_cnt}/${n_items} total_answer_toks=$total_ans_toks total_gen_toks=$total_gen_toks"
        if [ "$mode" = "on" ]; then
            if [ "$closed_cnt" -eq "$n_items" ]; then
                pass "[$label] trivia reserve=$res_val closed 100% (${closed_cnt}/${n_items}), answer_toks=$total_ans_toks"
            else
                fail "[$label] trivia reserve=$res_val closed only ${closed_cnt}/${n_items}"
            fi
        fi
    done
}

RAN=0
if [ "$PACKS" = "auto" ] || [ "$PACKS" = "twinplane" ] || [ "$PACKS" = "both" ]; then
    if [ -n "$TP_DIR_CAND" ] && [ -n "$TP_PACK" ]; then
        check_pack "twinplane" "$TP_DIR_CAND" "$TP_PACK" "$TP_HERETIC" ""
        RAN=$((RAN + 1))
    elif [ "$PACKS" = "twinplane" ] || [ "$PACKS" = "both" ]; then
        fail "Twinplane pack requested but not found on phone"
    fi
fi

if [ "$PACKS" = "auto" ] || [ "$PACKS" = "sinkguard" ] || [ "$PACKS" = "both" ]; then
    if [ -n "$SG_DIR_CAND" ] && [ -n "$SG_PACK" ]; then
        if [ "$RAN" -gt 0 ] && [ "$COOLDOWN_S" -gt 0 ]; then
            sleep "$COOLDOWN_S"
        fi
        check_pack "sinkguard" "$SG_DIR_CAND" "$SG_PACK" "" "$SG_ROUTER"
        RAN=$((RAN + 1))
    elif [ "$PACKS" = "sinkguard" ] || [ "$PACKS" = "both" ]; then
        fail "Sinkguard pack requested but not found on phone"
    fi
fi

if [ "$RAN" -eq 0 ]; then
    echo "ERROR: No twinplane or sinkguard pack found on phone. Set MODEL_DIR and TWINPLANE_PACK or SINKGUARD_PACK." >&2
    exit 2
fi

echo "================================================================"
echo "Phone think-reserve check finished: packs=$RAN fails=$FAILS logs=$LOG_DIR"
if [ "$FAILS" -ne 0 ]; then
    exit 1
fi
