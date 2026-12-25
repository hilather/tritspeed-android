#!/usr/bin/env bash
# Phone benchmark + bit-identity + long-thinking recall audit for two-stage output head (PR 65 round 2).
#
# Runs on an adb-connected Android phone (~18-22 min total, strictly under 25 min):
#   1. Chained per-pipe head profiler (TF_VK_PIPE_PROF=head, chaining ON) for off / SHORTLIST_N (/ ALT).
#   2. Unchained GPU head profiler (TF_VK_GPU_PROF=1) for off / SHORTLIST_N (/ ALT), incl. MTP breakdown.
#   3. Interleaved OFF/ON short-prompt tok/s — 3 repeats each (off1, on1, off2, on2, off3, on3).
#   4. Interleaved OFF/ON thinking-high tok/s — 3 repeats each (off1, on1, off2, on2, off3, on3) w/ f256/l256.
#   5. Long-thinking on-phone recall audit (TF_VK_HEAD_SHORTLIST_AUDIT=1, 1024 tok): exact top-1 misses & top-20 recall.
#   6. 50-item public general-knowledge trivia spot check (off vs SHORTLIST_N; skip with --skip-trivia).
#
# Captures TF_VK_LOGITS_SHA=1 (logits_sha + top1_sha) and TF_VK_PRINT_IDS=1 on every run,
# hard-fails on empty logits_sha or silent shortlist fallback, and prints one HEAD_SL_SUMMARY line per run
# plus one HEAD_SL_DECISION aggregate line at the end.
#
# Usage:
#   scripts/phone-head-shortlist.sh [--push] [--skip-trivia] [--shortlist N] [--alt-shortlist N2] [--repeats R]
#
# Environment overrides:
#   ADB_SERIAL      adb device serial (optional)
#   PHONE_DIR       device scratch dir for binaries/logs (default: /data/local/tmp/tf_head_sl)
#   MODEL_DIR       device model directory (default: /data/local/tmp/model)
#   TS_PACK         optional TF_VK_TS_PACK path on device
#   BODY_TS         optional TF_VK_TERNARY_BODY path on device (body_ts.bin containing lm_head.proxy)
#   HEAD_PROXY      optional TF_VK_HEAD_PROXY path on device (standalone head_proxy_sign1.bin / head_proxy.bin)
#   SHORTLIST_N     primary shortlist size N (default: 2048)
#   ALT_SHORTLIST_N secondary shortlist size N2 for profiling & recall audit (default: 1024; 0 to skip)
#   REPEATS         number of interleaved OFF/ON repeat pairs (default: 3)
#   MAX_TOK_SHORT   max tokens for short prompt (default: 128)
#   MAX_TOK_THINK   max tokens for thinking-high prompt (default: 512)
#   MAX_TOK_AUDIT   max tokens for long-thinking recall audit (default: 1024)
#   COOL_PROF_S     cooldown seconds between profiler runs (default: 20)
#   COOL_SLEEP_S    cooldown seconds between short runs (default: 25)
#   COOL_THINK_S    cooldown seconds between thinking-high runs (default: 40)
set -euo pipefail

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PHONE_DIR="${PHONE_DIR:-/data/local/tmp/tf_head_sl}"
MODEL_DIR="${MODEL_DIR:-/data/local/tmp/model}"
TS_PACK="${TS_PACK:-}"
BODY_TS="${BODY_TS:-}"
HEAD_PROXY="${HEAD_PROXY:-}"
SHORTLIST_N="${SHORTLIST_N:-2048}"
ALT_SHORTLIST_N="${ALT_SHORTLIST_N:-1024}"
REPEATS="${REPEATS:-3}"
MAX_TOK_SHORT="${MAX_TOK_SHORT:-128}"
MAX_TOK_THINK="${MAX_TOK_THINK:-512}"
MAX_TOK_AUDIT="${MAX_TOK_AUDIT:-1024}"
COOL_PROF_S="${COOL_PROF_S:-20}"
COOL_SLEEP_S="${COOL_SLEEP_S:-25}"
COOL_THINK_S="${COOL_THINK_S:-40}"
DO_PUSH=0
SKIP_TRIVIA=0

while [ $# -gt 0 ]; do
    case "$1" in
        --push) DO_PUSH=1; shift ;;
        --skip-trivia) SKIP_TRIVIA=1; shift ;;
        --shortlist) SHORTLIST_N="$2"; shift 2 ;;
        --alt-shortlist) ALT_SHORTLIST_N="$2"; shift 2 ;;
        --repeats) REPEATS="$2"; shift 2 ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

ADB=(adb)
if [ -n "${ADB_SERIAL:-}" ]; then
    ADB=(adb -s "$ADB_SERIAL")
fi

LOG_DIR="${LOG_DIR:-$ROOT/.phone-head-shortlist-logs}"
if [ -d "$LOG_DIR" ]; then
    ts=$(date -u +%Y%m%dT%H%M%SZ)
    mv "$LOG_DIR" "${LOG_DIR}.prev.${ts}"
fi
mkdir -p "$LOG_DIR"
SUMMARY_FILE="$LOG_DIR/summary.txt"
: > "$SUMMARY_FILE"

if [ "$DO_PUSH" -eq 1 ]; then
    VK_OUT="${VK_OUT_DIR:-$ROOT/.native}"
    if [ ! -f "$VK_OUT/fold8-vk-chat" ] || [ ! -f "$VK_OUT/libtensorfold_vulkan.so" ]; then
        echo "ERROR: $VK_OUT/fold8-vk-chat or libtensorfold_vulkan.so missing; run scripts/build-native.sh first" >&2
        exit 1
    fi
    "${ADB[@]}" shell "mkdir -p '$PHONE_DIR'"
    "${ADB[@]}" push "$VK_OUT/fold8-vk-chat" "$PHONE_DIR/fold8-vk-chat" >/dev/null
    "${ADB[@]}" push "$VK_OUT/libtensorfold_vulkan.so" "$PHONE_DIR/libtensorfold_vulkan.so" >/dev/null
    "${ADB[@]}" shell "chmod 755 '$PHONE_DIR/fold8-vk-chat'"
fi

COMMON_ENV="LD_LIBRARY_PATH='$PHONE_DIR' TF_VK_PIPELINE_CACHE_DIR='$PHONE_DIR/pcache' TF_VK_LOGITS_SHA=1 TF_VK_PRINT_IDS=1"
if [ -n "$TS_PACK" ]; then
    COMMON_ENV="$COMMON_ENV TF_VK_TS_PACK='$TS_PACK'"
fi
if [ -n "$BODY_TS" ]; then
    COMMON_ENV="$COMMON_ENV TF_VK_TERNARY_BODY='$BODY_TS'"
fi
if [ -n "$HEAD_PROXY" ]; then
    COMMON_ENV="$COMMON_ENV TF_VK_HEAD_PROXY='$HEAD_PROXY'"
fi
"${ADB[@]}" shell "mkdir -p '$PHONE_DIR/pcache'"

read_skin_temp_c() {
    "${ADB[@]}" shell '
        best=""
        for z in /sys/class/thermal/thermal_zone*; do
            t=$(cat "$z/type" 2>/dev/null || true)
            case "$t" in
                *skin*|*SKIN*|*quiet-therm*|*xo-therm*|*battery*)
                    v=$(cat "$z/temp" 2>/dev/null || true)
                    if [ -n "$v" ]; then
                        if [ "$v" -gt 1000 ] 2>/dev/null; then v=$((v / 100)); fi
                        best="$v"
                        case "$t" in *skin*|*SKIN*) break ;; esac
                    fi
                    ;;
            esac
        done
        if [ -z "$best" ]; then
            best=$(dumpsys battery 2>/dev/null | while read k v rest; do
                case "$k" in temperature:) printf "%s\n" "$v"; break ;; esac
            done)
        fi
        printf "%s\n" "${best:-0}"
    ' | tr -d '\r\n' | awk '{ printf "%.1f", $1 / 10.0 }'
}

run_turn() {
    local label="$1"
    local extra_env="$2"
    local msg_json="$3"
    local out_file="$LOG_DIR/${label}.out"
    local err_file="$LOG_DIR/${label}.err"
    local t0 t1
    t0=$(read_skin_temp_c)
    "${ADB[@]}" shell "$COMMON_ENV $extra_env '$PHONE_DIR/fold8-vk-chat' '$MODEL_DIR' '$msg_json'" \
        >"$out_file" 2>"$err_file"
    t1=$(read_skin_temp_c)
    printf '%s/%s\n' "$t0" "$t1" > "$LOG_DIR/${label}.temp"
}

emit_summary() {
    echo "$1" | tee -a "$SUMMARY_FILE"
}

parse_perf() {
    local err_file="$1"
    local temp_file="$2"
    local want_sl="$3"
    local ref_top1="${4:-}"
    local ref_ids="${5:-}"
    python3 - "$err_file" "$temp_file" "$want_sl" "$ref_top1" "$ref_ids" <<'PY'
import hashlib, re, sys

txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
skin_c = open(sys.argv[2], encoding="utf-8", errors="replace").read().strip() if sys.argv[2] else "NA"
want_sl = int(sys.argv[3])
ref_top1 = sys.argv[4]
ref_ids = sys.argv[5]

active_sl = "NA"
em = re.search(r"VK_ENGINE_READY[^\n]*?\bhead_shortlist=(\d+)", txt)
if em:
    active_sl = em.group(1)
if want_sl > 0 and (active_sl == "NA" or int(active_sl) == 0):
    print(f"ERROR: requested TF_VK_HEAD_SHORTLIST={want_sl} but engine reported head_shortlist={active_sl} (check BODY_TS / HEAD_PROXY)", file=sys.stderr)
    sys.exit(1)

proxy_gear = "NA"
gm = re.search(r"VK_HEAD_SHORTLIST enabled:[^\n]*?\bgear=([a-z0-9_]+)", txt)
if gm:
    proxy_gear = gm.group(1)
elif want_sl > 0 and re.search(r"VK_HEAD_SHORTLIST enabled:", txt):
    proxy_gear = "ptq1"

tok_s = gen = mtp_acc = chat_misses = logits_sha = top1_sha = "NA"
m = re.search(
    r"VK_CHAT_DONE\s+generated=(\d+)\s+decode_ms=\d+\s+\(([0-9.]+)\s+tok/s\)\s+mtp_acc=(\d+/\d+)\s+hits=\d+\s+misses=(\d+)(?:[^\n]*?\blogits_sha=([0-9a-f]+))?(?:[^\n]*?\btop1_sha=([0-9a-f]+))?",
    txt,
)
if m:
    gen, tok_s, mtp_acc, chat_misses = m.group(1), m.group(2), m.group(3), m.group(4)
    if m.group(5):
        logits_sha = m.group(5)
    if m.group(6):
        top1_sha = m.group(6)

if logits_sha in ("NA", "e3b0c44298fc1c14"):
    print(f"ERROR: LOGITS_SHA not captured (logits_sha={logits_sha}) in {sys.argv[1]}", file=sys.stderr)
    sys.exit(1)

ids_sha = "NA"
im = re.search(r"VK_CHAT_IDS\s+([^\n]+)", txt)
if im:
    ids_sha = hashlib.sha256(im.group(1).strip().encode("utf-8")).hexdigest()[:16]

if not ref_top1:
    bit_id = "BASE"
else:
    top1_ok = (top1_sha != "NA" and top1_sha == ref_top1)
    ids_ok = (ref_ids == "" or (ids_sha != "NA" and ids_sha == ref_ids))
    if top1_ok and ids_ok:
        bit_id = "MATCH"
    elif ids_ok and top1_sha == "NA":
        bit_id = "IDS_MATCH"
    else:
        bit_id = "DIFF"

f256 = l256 = "NA"
wm = re.search(r"VK_CHAT_WINDOW[^\n]*?first256_tps=([0-9.]+)\s+last256_tps=([0-9.]+)", txt)
if wm:
    f256, l256 = wm.groups()

head_ms = proxy_ms = topn_ms = rescore_ms = head_total = head_pct = mtp_lm = "NA"
mtp_px = mtp_tn = mtp_rs = "NA"
hm = list(re.finditer(
    r"VK_GPU_PROF_HEAD[^\n]*?lm_head=([0-9.]+)\s*\(proxy=([0-9.]+)\s+topn=([0-9.]+)\s+rescore=([0-9.]+)\)[^\n]*?head_total=([0-9.]+)\s+head_pct=([0-9.]+)%[^\n]*?mtp_lm_head=([0-9.]+)(?:\s*\(proxy=([0-9.]+)\s+topn=([0-9.]+)\s+rescore=([0-9.]+)\))?",
    txt,
))
if hm:
    g = hm[-1].groups()
    head_ms, proxy_ms, topn_ms, rescore_ms, head_total, head_pct, mtp_lm = g[:7]
    if g[7] is not None:
        mtp_px, mtp_tn, mtp_rs = g[7], g[8], g[9]

step_ms = demand_ms = gpu_wait_ms = step_misses = chain_str = "NA"
sm = list(re.finditer(
    r"VK_STEP_TIMING[^\n]*?total=([0-9.]+)[^\n]*?demand=([0-9.]+)[^\n]*?gpu_wait=([0-9.]+)[^\n]*?\(chain=(\d+/\d+)\)[^\n]*?demand_misses_per_step=([0-9.]+)",
    txt,
))
if sm:
    step_ms, demand_ms, gpu_wait_ms, chain_str, step_misses = sm[-1].groups()

pipe_str = ""
pm = list(re.finditer(r"VK_PIPE_PROF\s+([^\n]+)", txt))
if pm:
    line = pm[-1].group(1)
    parts = []
    pt = re.search(r"\bper_step_ms=([0-9.]+)", line)
    if pt:
        parts.append(f"pipe_head_ms={pt.group(1)}")
    for pid, pname in [
        ("144", "p144_qx"),
        ("145", "p145_s1_idot"),
        ("146", "p146_s1_f32"),
        ("139", "p139_ptq1"),
        ("140", "p140_hist"),
        ("141", "p141_scan"),
        ("142", "p142_rs_q4"),
        ("143", "p143_rs_p953"),
        ("31", "p31_q4m2"),
        ("29", "p29_q4m1"),
        ("111", "p111_p953m2"),
        ("120", "p120_p2731"),
        ("19", "p19_am1"),
    ]:
        km = re.search(rf"\b{pid}:[a-z0-9_]+=([0-9.]+)ms/([0-9.]+)\((\d+)\)", line)
        if km:
            parts.append(f"{pname}={km.group(2)}ms")
    if parts:
        pipe_str = " " + " ".join(parts)

audit_str = ""
am = list(re.finditer(
    r"VK_HEAD_SL_AUDIT\s+tokens=(\d+)\s+top1_misses=(\d+)\s+top1_recall=([0-9.]+)%\s+top20_recall=([0-9.]+)%\s+greedy_match=(\d+/\d+)",
    txt,
))
if am:
    at, amiss, at1, at20, agm = am[-1].groups()
    audit_str = f" audit_tokens={at} top1_misses={amiss} top1_recall={at1}% top20_recall={at20}% greedy_match={agm}"

print(
    f"active_sl={active_sl} gear={proxy_gear} gen={gen} decode_tps={tok_s} f256={f256} l256={l256} mtp_acc={mtp_acc} "
    f"step_ms={step_ms} demand_ms={demand_ms} gpu_wait_ms={gpu_wait_ms} chain={chain_str} misses_per_step={step_misses} "
    f"lm_head_ms={head_ms} proxy_ms={proxy_ms} topn_ms={topn_ms} rescore_ms={rescore_ms} "
    f"head_total_ms={head_total} head_pct={head_pct}% mtp_lm_ms={mtp_lm}({mtp_px}/{mtp_tn}/{mtp_rs}) "
    f"skin_c={skin_c} logits_sha={logits_sha} top1_sha={top1_sha} ids_sha={ids_sha} bit_id={bit_id}{pipe_str}{audit_str}"
)
PY
}

extract_field() {
    local line="$1"
    local key="$2"
    printf '%s\n' "$line" | sed -n "s/.*${key}=\([^ ]*\).*/\1/p"
}

SHORT_MSG='[{"role":"user","content":"Explain in four clear sentences how a rainbow forms after rain."}]'
THINK_MSG='[{"role":"user","content":"A train leaves City A at 60 km/h and another leaves City B 300 km away at 90 km/h toward City A. A bird flies back and forth between them at 120 km/h until they meet. Show the step-by-step reasoning and total distance the bird flies."}]'
AUDIT_MSG='[{"role":"user","content":"Prove that there are infinitely many primes of the form 4k+3, then find all integer solutions to x^2 - 2y^2 = 1 with 1 <= x <= 100. Show every reasoning step carefully."}]'

PROF_MODES=("off:0" "on_${SHORTLIST_N}:${SHORTLIST_N}")
AUDIT_MODES=("on_${SHORTLIST_N}:${SHORTLIST_N}")
if [ "$ALT_SHORTLIST_N" -gt 0 ] && [ "$ALT_SHORTLIST_N" != "$SHORTLIST_N" ]; then
    PROF_MODES+=("on_${ALT_SHORTLIST_N}:${ALT_SHORTLIST_N}")
    AUDIT_MODES+=("on_${ALT_SHORTLIST_N}:${ALT_SHORTLIST_N}")
fi

# 1. Chained per-pipe head profiler (TF_VK_PIPE_PROF=head, GPU chaining ON)
ref_top1=""
ref_ids=""
for mode in "${PROF_MODES[@]}"; do
    tag="${mode%%:*}"
    sl="${mode##*:}"
    run_turn "pipeprof_${tag}" \
        "TF_VK_HEAD_SHORTLIST=${sl} TF_VK_PIPE_PROF=head TF_VK_STEP_TIMING=1 TF_VK_CHAT_MAX_TOKENS=${MAX_TOK_SHORT} TF_VK_REASONING_EFFORT=off" \
        "$SHORT_MSG"
    stats=$(parse_perf "$LOG_DIR/pipeprof_${tag}.err" "$LOG_DIR/pipeprof_${tag}.temp" "$sl" "$ref_top1" "$ref_ids")
    if [ "$tag" = "off" ]; then
        ref_top1=$(extract_field "$stats" "top1_sha")
        ref_ids=$(extract_field "$stats" "ids_sha")
    fi
    emit_summary "HEAD_SL_SUMMARY test=pipe_prof mode=${tag} shortlist=${sl} ${stats}"
    sleep "$COOL_PROF_S"
done

# 2. Unchained GPU head profiler (TF_VK_GPU_PROF=1) — stage breakdown incl. MTP proxy/topn/rescore
for mode in "${PROF_MODES[@]}"; do
    tag="${mode%%:*}"
    sl="${mode##*:}"
    run_turn "gpuprof_${tag}" \
        "TF_VK_HEAD_SHORTLIST=${sl} TF_VK_GPU_PROF=1 TF_VK_CHAT_MAX_TOKENS=${MAX_TOK_SHORT} TF_VK_REASONING_EFFORT=off" \
        "$SHORT_MSG"
    stats=$(parse_perf "$LOG_DIR/gpuprof_${tag}.err" "$LOG_DIR/gpuprof_${tag}.temp" "$sl" "$ref_top1" "$ref_ids")
    emit_summary "HEAD_SL_SUMMARY test=gpu_prof mode=${tag} shortlist=${sl} ${stats}"
    sleep "$COOL_PROF_S"
done

# 3. Interleaved OFF/ON short-prompt tok/s — REPEATS pairs (off1, on1, off2, on2, off3, on3)
short_ref_top1=""
short_ref_ids=""
for rep in $(seq 1 "$REPEATS"); do
    for arm in "off:0" "on_${SHORTLIST_N}:${SHORTLIST_N}"; do
        base="${arm%%:*}"
        sl="${arm##*:}"
        tag="${base}_r${rep}"
        run_turn "short_${tag}" \
            "TF_VK_HEAD_SHORTLIST=${sl} TF_VK_STEP_TIMING=1 TF_VK_CHAT_MAX_TOKENS=${MAX_TOK_SHORT} TF_VK_REASONING_EFFORT=off" \
            "$SHORT_MSG"
        stats=$(parse_perf "$LOG_DIR/short_${tag}.err" "$LOG_DIR/short_${tag}.temp" "$sl" "$short_ref_top1" "$short_ref_ids")
        if [ -z "$short_ref_top1" ] && [ "$sl" -eq 0 ]; then
            short_ref_top1=$(extract_field "$stats" "top1_sha")
            short_ref_ids=$(extract_field "$stats" "ids_sha")
        fi
        emit_summary "HEAD_SL_SUMMARY test=short_prompt mode=${tag} rep=${rep} shortlist=${sl} ${stats}"
        sleep "$COOL_SLEEP_S"
    done
done

# 4. Interleaved OFF/ON thinking-high tok/s — REPEATS pairs (off1, on1, off2, on2, off3, on3)
think_ref_top1=""
think_ref_ids=""
for rep in $(seq 1 "$REPEATS"); do
    for arm in "off:0" "on_${SHORTLIST_N}:${SHORTLIST_N}"; do
        base="${arm%%:*}"
        sl="${arm##*:}"
        tag="${base}_r${rep}"
        run_turn "think_high_${tag}" \
            "TF_VK_HEAD_SHORTLIST=${sl} TF_VK_STEP_TIMING=1 TF_VK_CHAT_MAX_TOKENS=${MAX_TOK_THINK} TF_VK_REASONING_EFFORT=high" \
            "$THINK_MSG"
        stats=$(parse_perf "$LOG_DIR/think_high_${tag}.err" "$LOG_DIR/think_high_${tag}.temp" "$sl" "$think_ref_top1" "$think_ref_ids")
        if [ -z "$think_ref_top1" ] && [ "$sl" -eq 0 ]; then
            think_ref_top1=$(extract_field "$stats" "top1_sha")
            think_ref_ids=$(extract_field "$stats" "ids_sha")
        fi
        emit_summary "HEAD_SL_SUMMARY test=thinking_high mode=${tag} rep=${rep} shortlist=${sl} ${stats}"
        sleep "$COOL_THINK_S"
    done
done

# 5. Long-thinking on-phone recall audit (TF_VK_HEAD_SHORTLIST_AUDIT=1): counts exact top-1 misses & top-20 recall
for mode in "${AUDIT_MODES[@]}"; do
    tag="${mode%%:*}"
    sl="${mode##*:}"
    run_turn "audit_${tag}" \
        "TF_VK_HEAD_SHORTLIST=${sl} TF_VK_HEAD_SHORTLIST_AUDIT=1 TF_VK_CHAT_MAX_TOKENS=${MAX_TOK_AUDIT} TF_VK_REASONING_EFFORT=high" \
        "$AUDIT_MSG"
    stats=$(parse_perf "$LOG_DIR/audit_${tag}.err" "$LOG_DIR/audit_${tag}.temp" "$sl")
    emit_summary "HEAD_SL_SUMMARY test=recall_audit mode=${tag} shortlist=${sl} ${stats}"
    sleep "$COOL_PROF_S"
done

# 6. 50-item public trivia spot check (single fold8-vk-chat process per mode -> 1 model load)
if [ "$SKIP_TRIVIA" -eq 0 ]; then
    python3 - "$LOG_DIR" "$PHONE_DIR" "$MODEL_DIR" "$COMMON_ENV" "$SHORTLIST_N" "${ADB_SERIAL:-}" <<'PY' | tee -a "$SUMMARY_FILE"
import json, re, shlex, subprocess, sys

log_dir, phone_dir, model_dir, common_env, sl_n, serial = sys.argv[1:7]
adb = ["adb"] + (["-s", serial] if serial else [])

ITEMS = [
    ("What is the capital of France?", ["paris"]),
    ("What is the chemical symbol for gold?", ["au"]),
    ("Which planet is closest to the Sun?", ["mercury"]),
    ("Who wrote the play Romeo and Juliet?", ["shakespeare"]),
    ("What is the largest ocean on Earth?", ["pacific"]),
    ("In what year did the Apollo 11 Moon landing take place?", ["1969"]),
    ("What is the square root of 144?", ["12"]),
    ("Which element has atomic number 1?", ["hydrogen"]),
    ("What is the capital of Japan?", ["tokyo"]),
    ("Who painted the Mona Lisa?", ["da vinci", "leonardo"]),
    ("How many continents are there on Earth?", ["7", "seven"]),
    ("What gas do plants primarily absorb from the atmosphere for photosynthesis?", ["carbon dioxide", "co2"]),
    ("What is the longest river in Africa?", ["nile"]),
    ("Who developed the theory of general relativity?", ["einstein"]),
    ("What is the capital of Australia?", ["canberra"]),
    ("Which organ pumps blood through the human body?", ["heart"]),
    ("What is the freezing point of water in degrees Celsius?", ["0", "zero"]),
    ("In which country is the ancient city of Petra located?", ["jordan"]),
    ("What is the chemical symbol for sodium?", ["na"]),
    ("Who was the first President of the United States?", ["washington"]),
    ("Which planet is known as the Red Planet?", ["mars"]),
    ("What is the hardest naturally occurring mineral on the Mohs scale?", ["diamond"]),
    ("What is the capital of Canada?", ["ottawa"]),
    ("How many sides does a hexagon have?", ["6", "six"]),
    ("Which scientist proposed the three laws of motion?", ["newton"]),
    ("What is the currency of Japan?", ["yen"]),
    ("What is the largest mammal on Earth?", ["blue whale"]),
    ("In which Italian city is the Colosseum located?", ["rome"]),
    ("What is the boiling point of water at sea level in degrees Celsius?", ["100"]),
    ("Which metal is liquid at standard room temperature?", ["mercury"]),
    ("Who wrote the novel 1984?", ["orwell"]),
    ("What is the capital of Brazil?", ["brasilia", "brasília"]),
    ("How many planets are in our Solar System?", ["8", "eight"]),
    ("Which vitamin is primarily produced in human skin by sunlight?", ["vitamin d", "d"]),
    ("What is the smallest prime number?", ["2", "two"]),
    ("In which mountain range is Mount Everest located?", ["himalaya"]),
    ("What is the chemical formula for table salt?", ["nacl", "sodium chloride"]),
    ("Who invented the telephone?", ["bell"]),
    ("What is the capital of Egypt?", ["cairo"]),
    ("Which blood cells carry oxygen in the human body?", ["red blood", "erythrocytes"]),
    ("How many degrees are in a right angle?", ["90"]),
    ("What is the largest desert in the world by area (hot desert)?", ["sahara"]),
    ("Who composed the Ninth Symphony?", ["beethoven"]),
    ("What is the capital of South Korea?", ["seoul"]),
    ("What is the speed of light in vacuum in km/s (rounded to nearest thousand)?", ["300,000", "300000"]),
    ("Which country gifted the Statue of Liberty to the United States?", ["france"]),
    ("What is the chemical symbol for potassium?", ["k"]),
    ("Who discovered penicillin?", ["fleming"]),
    ("What is the capital of Spain?", ["madrid"]),
    ("How many bones are in the adult human body?", ["206"]),
]

def run_set(tag, sl):
    lines = [
        "#!/system/bin/sh",
        "set -eu",
        f"{common_env} TF_VK_HEAD_SHORTLIST={sl} TF_VK_DISABLE_PREFIX_REUSE=1 TF_VK_CHAT_MAX_TOKENS=32 TF_VK_REASONING_EFFORT=off \\",
        f"  {shlex.quote(phone_dir + '/fold8-vk-chat')} {shlex.quote(model_dir)} \\",
    ]
    for idx, (q, _ans) in enumerate(ITEMS):
        msg = json.dumps([{"role": "user", "content": f"Answer concisely in a few words: {q}"}])
        sep = " \\" if idx + 1 < len(ITEMS) else ""
        lines.append(f"  {shlex.quote(msg)}{sep}")
    local_sh = f"{log_dir}/run_trivia50_{tag}.sh"
    with open(local_sh, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    remote_sh = f"{phone_dir}/run_trivia50_{tag}.sh"
    subprocess.run(adb + ["push", local_sh, remote_sh], check=True, stdout=subprocess.DEVNULL)
    res = subprocess.run(
        adb + ["shell", f"sh {shlex.quote(remote_sh)} 2>&1"],
        capture_output=True, text=True, check=True,
    )
    with open(f"{log_dir}/trivia50_{tag}.log", "w", encoding="utf-8") as f:
        f.write(res.stdout)
    em = re.search(r"VK_ENGINE_READY[^\n]*?\bhead_shortlist=(\d+)", res.stdout)
    active_sl = int(em.group(1)) if em else -1
    if int(sl) > 0 and active_sl <= 0:
        raise SystemExit(f"ERROR: trivia50 mode={tag} requested shortlist={sl} but engine reported head_shortlist={active_sl}")
    turns = res.stdout.split("=== TURN ")
    outs, ids_list, top1_list = [], [], []
    for k in range(1, len(ITEMS) + 1):
        body = turns[k] if k < len(turns) else ""
        body_lines = body.splitlines()[1:] if body else []
        tok_ids = ""
        top1_s = ""
        ans_lines = []
        in_gen = False
        for ln in body_lines:
            if ln.startswith("VK_CHAT_PROFILE "):
                in_gen = True
                continue
            if ln.startswith("VK_CHAT_IDS "):
                tok_ids = ln[len("VK_CHAT_IDS "):].strip()
                in_gen = False
                continue
            if ln.startswith("VK_CHAT_DONE "):
                tm = re.search(r"\btop1_sha=([0-9a-f]+)", ln)
                if tm:
                    top1_s = tm.group(1)
                in_gen = False
                continue
            if ln.startswith("VK_THINK_SPLIT "):
                in_gen = False
                continue
            if not in_gen or ln.startswith("VK_") or ln.startswith("[vk_"):
                continue
            ans_lines.append(ln)
        outs.append("\n".join(ans_lines).strip())
        ids_list.append(tok_ids)
        top1_list.append(top1_s)
    hits = 0
    for ans_txt, (_q, ans) in zip(outs, ITEMS):
        low = ans_txt.lower()
        if any(re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", low) for a in ans):
            hits += 1
    with open(f"{log_dir}/trivia50_{tag}.json", "w", encoding="utf-8") as f:
        json.dump([{"answer": a, "ids": i, "top1_sha": t} for a, i, t in zip(outs, ids_list, top1_list)], f, indent=1)
    return outs, ids_list, top1_list, hits, active_sl

off_outs, off_ids, off_t1, off_hits, off_sl = run_set("off", "0")
print(f"HEAD_SL_SUMMARY test=trivia50 mode=off shortlist=0 active_sl={off_sl} correct={off_hits}/50")
on_outs, on_ids, on_t1, on_hits, on_sl = run_set("on_" + sl_n, sl_n)
exact_agree = sum(1 for a, b in zip(off_ids, on_ids) if a and a == b)
top1_agree = sum(1 for a, b in zip(off_t1, on_t1) if a and a == b)
text_agree = sum(1 for a, b in zip(off_outs, on_outs) if a == b)
print(f"HEAD_SL_SUMMARY test=trivia50 mode=on_{sl_n} shortlist={sl_n} active_sl={on_sl} correct={on_hits}/50 token_exact_agree={exact_agree}/50 top1_sha_agree={top1_agree}/50 text_agree={text_agree}/50")
PY
fi

# 7. Aggregate interleaved decision summary
python3 - "$SUMMARY_FILE" "$SHORTLIST_N" <<'PY' | tee -a "$SUMMARY_FILE"
import re, statistics, sys

lines = open(sys.argv[1], encoding="utf-8").read().splitlines()
sl_n = sys.argv[2]

def kv(line):
    return dict(re.findall(r"([A-Za-z0-9_]+)=([^ ]+)", line))

short_off, short_on, think_off, think_on = [], [], [], []
head_off = head_on = "NA"
pipe_off = pipe_on = "NA"
audit_miss = audit_rec = audit_t20 = "NA"
bit_diffs = 0

for ln in lines:
    if not ln.startswith("HEAD_SL_SUMMARY "):
        continue
    d = kv(ln)
    t = d.get("test")
    sl = d.get("shortlist")
    if d.get("bit_id") == "DIFF":
        bit_diffs += 1
    if t == "gpu_prof":
        if sl == "0": head_off = d.get("lm_head_ms", "NA")
        elif sl == sl_n: head_on = d.get("lm_head_ms", "NA")
    elif t == "pipe_prof":
        if sl == "0": pipe_off = d.get("pipe_head_ms", "NA")
        elif sl == sl_n: pipe_on = d.get("pipe_head_ms", "NA")
    elif t == "short_prompt":
        v = float(d["decode_tps"])
        (short_off if sl == "0" else short_on).append(v)
    elif t == "thinking_high":
        v = float(d["decode_tps"])
        (think_off if sl == "0" else think_on).append(v)
    elif t == "recall_audit" and sl == sl_n:
        audit_miss = d.get("top1_misses", "NA")
        audit_rec = d.get("top1_recall", "NA")
        audit_t20 = d.get("top20_recall", "NA")

def mean_pct(a, b):
    if not a or not b:
        return "NA", "NA", "NA"
    ma, mb = statistics.mean(a), statistics.mean(b)
    pct = (mb - ma) * 100.0 / ma if ma > 0 else 0.0
    return f"{ma:.2f}", f"{mb:.2f}", f"{pct:+.2f}%"

so, sn, sd = mean_pct(short_off, short_on)
to, tn, td = mean_pct(think_off, think_on)
print(
    f"HEAD_SL_DECISION shortlist={sl_n} gpu_head_ms={head_off}->{head_on} pipe_head_ms={pipe_off}->{pipe_on} "
    f"short_tps={so}->{sn}({sd}) think_tps={to}->{tn}({td}) "
    f"audit_top1_misses={audit_miss} audit_top1_recall={audit_rec} audit_top20_recall={audit_t20} "
    f"bit_id_diffs={bit_diffs}"
)
PY
