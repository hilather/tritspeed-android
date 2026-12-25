#!/usr/bin/env bash
# Phone benchmark + 50-item trivia spot check for two-stage output head (TF_VK_HEAD_SHORTLIST=N).
#
# Runs on an adb-connected Android phone (~20-30 min total):
#   1. GPU head profiler (TF_VK_GPU_PROF=1) with shortlist OFF vs ON -> head ms/step & head share %.
#   2. Short-prompt answer tok/s (clean, no profiler) OFF vs ON.
#   3. Thinking-high answer tok/s (TF_VK_REASONING_EFFORT=high, clean, no profiler) OFF vs ON.
#   4. 50-item public general-knowledge trivia spot check (OFF vs ON): accuracy & greedy parity.
#
# Prints one parseable summary line per measurement: HEAD_SL_SUMMARY ...
#
# Usage:
#   scripts/phone-head-shortlist.sh [--push] [--skip-trivia] [--shortlist N]
#
# Environment overrides:
#   ADB_SERIAL     adb device serial (optional)
#   PHONE_DIR      device scratch dir for binaries/logs (default: /data/local/tmp/tf_head_sl)
#   MODEL_DIR      device model directory (default: /data/local/tmp/model)
#   TS_PACK        optional TF_VK_TS_PACK path on device
#   BODY_TS        optional TF_VK_TERNARY_BODY path on device (body_ts.bin containing lm_head.proxy)
#   HEAD_PROXY     optional TF_VK_HEAD_PROXY path on device (standalone head_proxy.bin for Q4 head)
#   SHORTLIST_N    shortlist size N (default: 2048)
#   MAX_TOK_SHORT  max tokens for short prompt (default: 128)
#   MAX_TOK_THINK  max tokens for thinking-high prompt (default: 512)
#   COOL_SLEEP_S   cooldown seconds between timed runs (default: 20)
set -euo pipefail

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PHONE_DIR="${PHONE_DIR:-/data/local/tmp/tf_head_sl}"
MODEL_DIR="${MODEL_DIR:-/data/local/tmp/model}"
TS_PACK="${TS_PACK:-}"
BODY_TS="${BODY_TS:-}"
HEAD_PROXY="${HEAD_PROXY:-}"
SHORTLIST_N="${SHORTLIST_N:-2048}"
MAX_TOK_SHORT="${MAX_TOK_SHORT:-128}"
MAX_TOK_THINK="${MAX_TOK_THINK:-512}"
COOL_SLEEP_S="${COOL_SLEEP_S:-20}"
DO_PUSH=0
SKIP_TRIVIA=0

while [ $# -gt 0 ]; do
    case "$1" in
        --push) DO_PUSH=1; shift ;;
        --skip-trivia) SKIP_TRIVIA=1; shift ;;
        --shortlist) SHORTLIST_N="$2"; shift 2 ;;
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

COMMON_ENV="LD_LIBRARY_PATH='$PHONE_DIR' TF_VK_PIPELINE_CACHE_DIR='$PHONE_DIR/pcache'"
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

run_turn() {
    local label="$1"
    local extra_env="$2"
    local msg_json="$3"
    local out_file="$LOG_DIR/${label}.out"
    local err_file="$LOG_DIR/${label}.err"
    "${ADB[@]}" shell "$COMMON_ENV $extra_env '$PHONE_DIR/fold8-vk-chat' '$MODEL_DIR' '$msg_json'" \
        >"$out_file" 2>"$err_file"
}

parse_perf() {
    local err_file="$1"
    local want_sl="$2"
    python3 - "$err_file" "$want_sl" <<'PY'
import re, sys
txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
want_sl = int(sys.argv[2])
active_sl = "NA"
em = re.search(r"VK_ENGINE_READY[^\n]*?\bhead_shortlist=(\d+)", txt)
if em:
    active_sl = em.group(1)
if want_sl > 0 and (active_sl == "NA" or int(active_sl) == 0):
    print(f"ERROR: requested TF_VK_HEAD_SHORTLIST={want_sl} but engine reported head_shortlist={active_sl} (check BODY_TS / HEAD_PROXY)", file=sys.stderr)
    sys.exit(1)
tok_s = gen = mtp_acc = chat_misses = "NA"
m = re.search(
    r"VK_CHAT_DONE\s+generated=(\d+)\s+decode_ms=\d+\s+\(([0-9.]+)\s+tok/s\)\s+mtp_acc=(\d+/\d+)\s+hits=\d+\s+misses=(\d+)",
    txt,
)
if m:
    gen, tok_s, mtp_acc, chat_misses = m.groups()
head_ms = proxy_ms = topn_ms = rescore_ms = head_total = head_pct = mtp_lm = "NA"
hm = list(re.finditer(
    r"VK_GPU_PROF_HEAD[^\n]*?lm_head=([0-9.]+)\s*\(proxy=([0-9.]+)\s+topn=([0-9.]+)\s+rescore=([0-9.]+)\)[^\n]*?head_total=([0-9.]+)\s+head_pct=([0-9.]+)%[^\n]*?mtp_lm_head=([0-9.]+)",
    txt,
))
if hm:
    head_ms, proxy_ms, topn_ms, rescore_ms, head_total, head_pct, mtp_lm = hm[-1].groups()
step_ms = step_misses = "NA"
sm = list(re.finditer(r"VK_STEP_TIMING[^\n]*?total=([0-9.]+)[^\n]*?demand_misses_per_step=([0-9.]+)", txt))
if sm:
    step_ms, step_misses = sm[-1].groups()
print(
    f"active_sl={active_sl} gen={gen} decode_tps={tok_s} mtp_acc={mtp_acc} step_ms={step_ms} misses_per_step={step_misses} "
    f"lm_head_ms={head_ms} proxy_ms={proxy_ms} topn_ms={topn_ms} rescore_ms={rescore_ms} "
    f"head_total_ms={head_total} head_pct={head_pct}% mtp_lm_ms={mtp_lm}"
)
PY
}

SHORT_MSG='[{"role":"user","content":"Explain in four clear sentences how a rainbow forms after rain."}]'
THINK_MSG='[{"role":"user","content":"A train leaves City A at 60 km/h and another leaves City B 300 km away at 90 km/h toward City A. A bird flies back and forth between them at 120 km/h until they meet. Show the step-by-step reasoning and total distance the bird flies."}]'

# 1. Head GPU profiler share (OFF vs ON) — measures head ms/step and % of GPU busy time first.
for mode in "off:0" "on:${SHORTLIST_N}"; do
    tag="${mode%%:*}"
    sl="${mode##*:}"
    run_turn "prof_${tag}" \
        "TF_VK_HEAD_SHORTLIST=${sl} TF_VK_GPU_PROF=1 TF_VK_CHAT_MAX_TOKENS=${MAX_TOK_SHORT} TF_VK_REASONING_EFFORT=off" \
        "$SHORT_MSG"
    stats=$(parse_perf "$LOG_DIR/prof_${tag}.err" "$sl")
    echo "HEAD_SL_SUMMARY test=gpu_prof mode=${tag} shortlist=${sl} ${stats}"
    sleep "$COOL_SLEEP_S"
done

# 2. Short-prompt answer tok/s (clean, no profiler)
for mode in "off:0" "on:${SHORTLIST_N}"; do
    tag="${mode%%:*}"
    sl="${mode##*:}"
    run_turn "short_${tag}" \
        "TF_VK_HEAD_SHORTLIST=${sl} TF_VK_STEP_TIMING=1 TF_VK_CHAT_MAX_TOKENS=${MAX_TOK_SHORT} TF_VK_REASONING_EFFORT=off" \
        "$SHORT_MSG"
    stats=$(parse_perf "$LOG_DIR/short_${tag}.err" "$sl")
    echo "HEAD_SL_SUMMARY test=short_prompt mode=${tag} shortlist=${sl} ${stats}"
    sleep "$COOL_SLEEP_S"
done

# 3. Thinking-high answer tok/s (clean, no profiler)
for mode in "off:0" "on:${SHORTLIST_N}"; do
    tag="${mode%%:*}"
    sl="${mode##*:}"
    run_turn "think_high_${tag}" \
        "TF_VK_HEAD_SHORTLIST=${sl} TF_VK_STEP_TIMING=1 TF_VK_CHAT_MAX_TOKENS=${MAX_TOK_THINK} TF_VK_REASONING_EFFORT=high" \
        "$THINK_MSG"
    stats=$(parse_perf "$LOG_DIR/think_high_${tag}.err" "$sl")
    echo "HEAD_SL_SUMMARY test=thinking_high mode=${tag} shortlist=${sl} ${stats}"
    sleep "$COOL_SLEEP_S"
done

# 4. 50-item public trivia spot check (runs in a single fold8-vk-chat process per mode -> 1 model load!)
if [ "$SKIP_TRIVIA" -eq 0 ]; then
    python3 - "$LOG_DIR" "$PHONE_DIR" "$MODEL_DIR" "$COMMON_ENV" "$SHORTLIST_N" "${ADB_SERIAL:-}" <<'PY'
import json, re, shlex, subprocess, sys

log_dir, phone_dir, model_dir, common_env, sl_n, serial = sys.argv[1:7]
adb = ["adb"] + (["-s", serial] if serial else [])

# 50 public general-knowledge short-answer trivia items (no private eval text).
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
    # Push a tiny runner script so all 50 turns share ONE model load (no shell argv length risk).
    lines = [
        "#!/system/bin/sh",
        "set -eu",
        f"{common_env} TF_VK_HEAD_SHORTLIST={sl} TF_VK_DISABLE_PREFIX_REUSE=1 TF_VK_PRINT_IDS=1 TF_VK_CHAT_MAX_TOKENS=32 TF_VK_REASONING_EFFORT=off \\",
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
    # Merge stdout+stderr so each turn is strictly bracketed by "=== TURN k ===" and "VK_CHAT_DONE".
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
    outs, ids_list = [], []
    for k in range(1, len(ITEMS) + 1):
        body = turns[k] if k < len(turns) else ""
        # Strip the "k ===" header line; collect answer lines strictly between VK_CHAT_PROFILE and VK_CHAT_IDS/DONE
        # so Turn-1 load/pin/driver stderr never pollutes Turn-1's extracted answer.
        body_lines = body.splitlines()[1:] if body else []
        tok_ids = ""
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
            if ln.startswith("VK_THINK_SPLIT ") or ln.startswith("VK_CHAT_DONE "):
                in_gen = False
                continue
            if not in_gen or ln.startswith("VK_") or ln.startswith("[vk_"):
                continue
            ans_lines.append(ln)
        outs.append("\n".join(ans_lines).strip())
        ids_list.append(tok_ids)
    hits = 0
    for ans_txt, (_q, ans) in zip(outs, ITEMS):
        low = ans_txt.lower()
        if any(re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", low) for a in ans):
            hits += 1
    with open(f"{log_dir}/trivia50_{tag}.json", "w", encoding="utf-8") as f:
        json.dump([{"answer": a, "ids": i} for a, i in zip(outs, ids_list)], f, indent=1)
    return outs, ids_list, hits, active_sl

off_outs, off_ids, off_hits, off_sl = run_set("off", "0")
on_outs, on_ids, on_hits, on_sl = run_set("on", sl_n)
exact_agree = sum(1 for a, b in zip(off_ids, on_ids) if a and a == b)
text_agree = sum(1 for a, b in zip(off_outs, on_outs) if a == b)
print(f"HEAD_SL_SUMMARY test=trivia50 mode=off shortlist=0 active_sl={off_sl} correct={off_hits}/50")
print(f"HEAD_SL_SUMMARY test=trivia50 mode=on shortlist={sl_n} active_sl={on_sl} correct={on_hits}/50 token_exact_agree={exact_agree}/50 text_agree={text_agree}/50")
PY
fi
