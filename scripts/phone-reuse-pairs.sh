#!/usr/bin/env bash
# PR 74 Round 2 interleaved, cooled S26 pair benchmark + exactness gate
# (PR 60 base vs PR 74 Round 2, twinplane + Heretic setup matching pair_inner2.sh).
#
# Measures in interleaved, battery-temperature-gated pairs:
#   1. Answer speed (tok/s, 128 tok, thinking OFF):
#        PR 60 vs Round 2 flag-OFF (TF_VK_CROSS_TURN_REUSE=0) vs Round 2 flag-ON (TF_VK_CROSS_TURN_REUSE=1)
#      Gate: Round 2 flag-OFF logits_sha MUST equal PR 60 logits_sha (flag-off identity).
#   2. Prefill speed (prefill_tps, ~2k doc, 1 tok, thinking OFF):
#        PR 60 vs Round 2 flag-OFF vs Round 2 flag-ON
#      Gate: Round 2 flag-OFF logits_sha MUST equal PR 60 logits_sha (flag-off identity).
#   3. Document Turn-2 time & Exact Gate (2-turn ~1.9k-tok doc, thinking OFF & HIGH):
#        PR 60 fresh T2 vs PR 60 T1->T2 vs Round 2 fresh T2 vs Round 2 reuse T1->T2 vs Round 2 reopen T2
#      Gate: Round 2 reuse & reopen T2 MUST match Round 2 fresh T2 bit-for-bit
#            (logits_sha + top1_sha) with prefix_reused > 0, snapshot_pos == prefix_reused,
#            and snaps_loaded >= 1 on reopen.
#
# Separate .out and .err redirection on device guarantees clean stderr telemetry.
#
# Usage:
#   # Using existing PR 60 binary at /data/local/tmp/p60e on device:
#   bash scripts/phone-reuse-pairs.sh
#
#   # Or with custom paths / rounds / cooling threshold (tenths of deg C):
#   PR60_PHONE_DIR=/data/local/tmp/p60e ROUNDS=2 COOL_MAX_TENTHS=345 \
#     MODEL_DIR=/sdcard/Android/data/io.hilather.tritspeed/files/Qwen4-35B-A3B-Heretic-NVFP4 \
#     bash scripts/phone-reuse-pairs.sh
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
ADB="${ADB:-adb}"
MODEL_DIR="${MODEL_DIR:-/sdcard/Android/data/io.hilather.tritspeed/files/Qwen4-35B-A3B-Heretic-NVFP4}"
TS_PACK="${TS_PACK:-$MODEL_DIR/experts_ts.bin}"
HERETIC_EDIT="${HERETIC_EDIT:-$MODEL_DIR/heretic_experts.tshe}"
HERETIC_EXPERTS_ONLY="${HERETIC_EXPERTS_ONLY:-1}"

PR60_PHONE_DIR="${PR60_PHONE_DIR:-/data/local/tmp/p60e}"
PR60_LOCAL_DIR="${PR60_LOCAL_DIR:-}"
R2_PHONE_DIR="${R2_PHONE_DIR:-/data/local/tmp/pr74r2}"
WORK_PHONE_DIR="${WORK_PHONE_DIR:-/data/local/tmp/pair74r2}"

ROUNDS="${ROUNDS:-2}"
COOL_MAX_TENTHS="${COOL_MAX_TENTHS:-345}"
COOL_POLL_S="${COOL_POLL_S:-10}"
COOL_MAX_ITERS="${COOL_MAX_ITERS:-30}"
MIN_FREE_MB="${MIN_FREE_MB:-1024}"
SKIP_BUILD="${SKIP_BUILD:-0}"
DOC_MODES="${DOC_MODES:-off high}"
RD_MSG_PHONE="${RD_MSG_PHONE:-/data/local/tmp/sgp/p2k_msg.json}"
TIMEOUT_S="${TIMEOUT_S:-900}"

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${OUT_DIR:-$ROOT/.phone-reuse-pairs-$STAMP}"
mkdir -p "$OUT_DIR"

PY="${PYTHON:-/home/brewerm/venvs/t05-build/bin/python}"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3)"
fi

if [ "$SKIP_BUILD" != "1" ]; then
  sh "$ROOT/scripts/build-native.sh"
fi

R2_BIN="$ROOT/.native/fold8-vk-chat"
R2_LIB="$ROOT/.native/libtensorfold_vulkan.so"
if [ ! -x "$R2_BIN" ] || [ ! -f "$R2_LIB" ]; then
  echo "ERROR: Missing $R2_BIN or $R2_LIB; run scripts/build-native.sh first." >&2
  exit 1
fi

"$ADB" wait-for-device
"$ADB" shell "mkdir -p '$R2_PHONE_DIR' '$WORK_PHONE_DIR' /data/local/tmp/pc_p60e /data/local/tmp/pc_pr74r2"
"$ADB" push "$R2_BIN" "$R2_PHONE_DIR/fold8-vk-chat" >/dev/null
"$ADB" push "$R2_LIB" "$R2_PHONE_DIR/libtensorfold_vulkan.so" >/dev/null
"$ADB" shell "chmod 755 '$R2_PHONE_DIR/fold8-vk-chat'"

if [ -n "$PR60_LOCAL_DIR" ]; then
  "$ADB" shell "mkdir -p '$PR60_PHONE_DIR'"
  "$ADB" push "$PR60_LOCAL_DIR/fold8-vk-chat" "$PR60_PHONE_DIR/fold8-vk-chat" >/dev/null
  "$ADB" push "$PR60_LOCAL_DIR/libtensorfold_vulkan.so" "$PR60_PHONE_DIR/libtensorfold_vulkan.so" >/dev/null
  "$ADB" shell "chmod 755 '$PR60_PHONE_DIR/fold8-vk-chat'"
fi

if ! "$ADB" shell "[ -x '$PR60_PHONE_DIR/fold8-vk-chat' ] && [ -f '$PR60_PHONE_DIR/libtensorfold_vulkan.so' ]" 2>/dev/null; then
  echo "ERROR: PR 60 binary not found at $PR60_PHONE_DIR (set PR60_PHONE_DIR or PR60_LOCAL_DIR)." >&2
  exit 1
fi

if ! "$ADB" shell "[ -f '$MODEL_DIR/config.json' ]" 2>/dev/null; then
  echo "ERROR: Model config.json not found under $MODEL_DIR." >&2
  exit 1
fi

# Generate prompt JSON files locally:
#   - ans_q.json       : identical prompt Q from pair_inner2.sh
#   - rd_fallback.json : deterministic ~2k-tok doc if RD_MSG_PHONE does not exist on device
#   - doc_{off,high}_t1.json + spec for Turn-2 doc reuse + exact gate
"$PY" -I -B - "$OUT_DIR" <<'PYEOF'
import json, os, sys

out_dir = sys.argv[1]

q_msgs = [{"role": "user", "content": "Give a concise three-sentence explanation of how volcanic islands form."}]
with open(os.path.join(out_dir, "ans_q.json"), "w", encoding="utf-8") as f:
    json.dump(q_msgs, f)

paragraphs = []
topics = [
    ("abyssal plains", "sediment transport", "turbidity currents", "continental rise"),
    ("hydrothermal vents", "chemosynthesis", "sulfide chimneys", "mid-ocean ridge"),
    ("thermohaline circulation", "deep water formation", "salinity gradients", "heat transport"),
    ("carbonate compensation", "pelagic ooze", "calcite dissolution", "bathymetry"),
]
for i in range(1, 29):
    t = topics[(i - 1) % len(topics)]
    paragraphs.append(
        f"Section {i}: Marine surveys of {t[0]} show how {t[1]} interacts with {t[2]} across the {t[3]}. "
        f"Autonomous gliders recorded pressure, conductivity, and temperature profiles at station {100 + i}, "
        f"noting steady seasonal stratification and measurable bottom-boundary mixing over 48-hour cycles."
    )
doc_body = "\n".join(paragraphs)
doc_u1 = (
    "Attached file: marine_survey.txt\n\n<file>\n"
    + doc_body
    + "\n</file>\n\nAnswer in one short sentence: which station number corresponds to Section 27?"
)
doc_u2 = "Now list the four processes mentioned in Section 1 in one short sentence."
doc_sys = "Answer concisely from the attached document."

rd_fallback = [{"role": "system", "content": doc_sys}, {"role": "user", "content": doc_u1}]
with open(os.path.join(out_dir, "rd_fallback.json"), "w", encoding="utf-8") as f:
    json.dump(rd_fallback, f)

for mode in ("off", "high"):
    spec = {"system": doc_sys, "users": [doc_u1, doc_u2]}
    with open(os.path.join(out_dir, f"doc_{mode}_spec.json"), "w", encoding="utf-8") as f:
        json.dump(spec, f)
    with open(os.path.join(out_dir, f"doc_{mode}_t1.json"), "w", encoding="utf-8") as f:
        json.dump(rd_fallback, f)
PYEOF

"$ADB" push "$OUT_DIR/ans_q.json" "$WORK_PHONE_DIR/ans_q.json" >/dev/null
if "$ADB" shell "[ -f '$RD_MSG_PHONE' ]" 2>/dev/null; then
  RD_PHONE_JSON="$RD_MSG_PHONE"
else
  "$ADB" push "$OUT_DIR/rd_fallback.json" "$WORK_PHONE_DIR/rd_fallback.json" >/dev/null
  RD_PHONE_JSON="$WORK_PHONE_DIR/rd_fallback.json"
fi

battery_temp_tenths() {
  local raw
  raw="$("$ADB" shell "dumpsys battery 2>/dev/null | awk '/^[[:space:]]*temperature:[[:space:]]*-?[0-9]+/{print \$2; exit}'" 2>/dev/null | tr -d '\r' || true)"
  if [ -z "$raw" ]; then
    raw="$("$ADB" shell "cat /sys/class/power_supply/battery/temp 2>/dev/null" 2>/dev/null | tr -d '\r' || true)"
  fi
  awk -v t="${raw:-}" 'BEGIN {
    if (t == "" || t !~ /^-?[0-9]+$/) { print 0; exit }
    v = t + 0
    if (v > 2000 || v < -2000) v = int(v / 100)
    print v
  }'
}

cool_wait() {
  local i=0 t
  while [ "$i" -lt "$COOL_MAX_ITERS" ]; do
    t="$(battery_temp_tenths)"
    if [ "$t" -le "$COOL_MAX_TENTHS" ]; then
      return 0
    fi
    sleep "$COOL_POLL_S"
    i=$((i + 1))
  done
}

check_mem_available() {
  local kb mb
  kb="$("$ADB" shell "awk '/^MemAvailable:/{print \$2; exit}' /proc/meminfo" 2>/dev/null | tr -d '\r' || true)"
  mb=$(( ${kb:-0} / 1024 ))
  if [ "$mb" -lt "$MIN_FREE_MB" ]; then
    echo "ERROR: Phone MemAvailable=${mb} MiB < ${MIN_FREE_MB} MiB guard; aborting." >&2
    exit 1
  fi
}

build_next_turn_json() {
  local mode="$1" prev_json="$2" reply_file="$3" out_json="$4"
  "$PY" -I -B - "$OUT_DIR/doc_${mode}_spec.json" "$prev_json" "$reply_file" "$out_json" <<'PYEOF'
import json, sys

spec = json.load(open(sys.argv[1], encoding="utf-8"))
msgs = json.load(open(sys.argv[2], encoding="utf-8"))
raw = open(sys.argv[3], encoding="utf-8", errors="strict").read()
out_json = sys.argv[4]

if raw.endswith("\n"):
    raw = raw[:-1]

if "<think>" in raw:
    open_idx = raw.find("<think>")
    prefix = raw[:open_idx]
    close_idx = raw.find("</think>", open_idx + len("<think>"))
    if close_idx >= 0:
        after = raw[close_idx + len("</think>"):].lstrip("\r\n")
        asst = (prefix + after).strip()
    else:
        asst = prefix.strip()
    if not asst:
        asst = "Understood."
else:
    asst = raw

msgs.append({"role": "assistant", "content": asst})
msgs.append({"role": "user", "content": spec["users"][1]})
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(msgs, f, ensure_ascii=False)
PYEOF
}

parse_err() {
  local err_file="$1" turn_idx="$2"
  "$PY" -I -B - "$err_file" "$turn_idx" <<'PYEOF'
import hashlib, re, sys

txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
idx = int(sys.argv[2]) - 1

profs = re.findall(r"VK_CHAT_PROFILE[^\n]+", txt)
dones = re.findall(r"VK_CHAT_DONE[^\n]+", txt)
id_lines = re.findall(r"VK_CHAT_IDS\s+\{\s*([^}]*)\}", txt)
loaded_lines = re.findall(r"VK_STATE_LOADED[^\n]+", txt)

def grab(line, pat, default="na"):
    m = re.search(pat, line)
    return m.group(1) if m else default

prof = profs[idx] if idx < len(profs) else ""
done = dones[idx] if idx < len(dones) else ""
ids_raw = id_lines[idx] if idx < len(id_lines) else ""
top1_sha = hashlib.sha256(ids_raw.encode("utf-8")).hexdigest()[:16] if ids_raw else "na"
snaps_loaded = grab(loaded_lines[-1], r"snaps=(\d+)") if loaded_lines else "0"

print("|".join([
    grab(prof, r"prefill_tokens=(\d+)"),
    grab(prof, r"prefix_reused=(\d+)"),
    grab(prof, r"snapshot_pos=(\d+)", "0"),
    grab(prof, r"snapshot_saved=(\d+)", "0"),
    grab(prof, r"prefill_ms=(\d+)"),
    grab(prof, r"prefill_tps=([0-9.]+)"),
    grab(done, r"generated=(\d+)"),
    grab(done, r"\(([0-9.]+) tok/s\)"),
    grab(done, r"logits_sha=([0-9a-f]+)"),
    top1_sha,
    snaps_loaded,
]))
PYEOF
}

common_env() {
  local bin_dir="$1" pcache_dir="$2" reasoning="$3" max_tok="$4" extra_env="$5"
  local s="LD_LIBRARY_PATH='$bin_dir' TF_VK_PIPELINE_CACHE_DIR='$pcache_dir'"
  s="$s TF_VK_TS_PACK='$TS_PACK'"
  if [ -n "$HERETIC_EDIT" ]; then
    s="$s TF_VK_HERETIC_EDIT='$HERETIC_EDIT' TF_VK_HERETIC_EXPERTS_ONLY='$HERETIC_EXPERTS_ONLY'"
  fi
  s="$s TF_VK_LOGITS_SHA=1 TF_VK_PROFILE=1 TF_VK_PRINT_IDS=1 TF_VK_MAX_CTX=4096"
  s="$s TF_VK_REASONING_EFFORT='$reasoning' TF_VK_CHAT_MAX_TOKENS='$max_tok'"
  if [ -n "$extra_env" ]; then s="$s $extra_env"; fi
  echo "$s"
}

RESULTS_TSV="$OUT_DIR/results.tsv"
printf "section\tround\tarm\trc\ttemp0\ttemp1\tprefill_tokens\tprefix_reused\tsnapshot_pos\tsnapshot_saved\tprefill_ms\tprefill_tps\tgenerated\tdecode_tps\tlogits_sha\ttop1_sha\tsnaps_loaded\n" > "$RESULTS_TSV"

run_case() {
  local section="$1" round_id="$2" arm="$3" bin_dir="$4" pcache_dir="$5" reasoning="$6" max_tok="$7" extra_env="$8" turn_pick="$9"
  shift 9
  cool_wait
  check_mem_available
  local t0 t1 rc=0
  t0="$(battery_temp_tenths)"
  local remote_out="$WORK_PHONE_DIR/${arm}.out"
  local remote_err="$WORK_PHONE_DIR/${arm}.err"
  local cmd_env
  cmd_env="$(common_env "$bin_dir" "$pcache_dir" "$reasoning" "$max_tok" "$extra_env")"
  local args_cmd=""
  local jf
  for jf in "$@"; do
    args_cmd="$args_cmd \"\$(cat '$jf')\""
  done
  "$ADB" shell "timeout '$TIMEOUT_S' env $cmd_env '$bin_dir/fold8-vk-chat' '$MODEL_DIR'$args_cmd >'$remote_out' 2>'$remote_err'" || rc=$?
  t1="$(battery_temp_tenths)"
  "$ADB" pull "$remote_out" "$OUT_DIR/${arm}.out" >/dev/null 2>&1 || true
  "$ADB" pull "$remote_err" "$OUT_DIR/${arm}.err" >/dev/null 2>&1 || true

  local parsed
  parsed="$(parse_err "$OUT_DIR/${arm}.err" "$turn_pick")"
  IFS='|' read -r pf_toks pf_reused snap_pos snap_saved pf_ms pf_tps gen_n dec_tps lsha tsha snaps_loaded <<<"$parsed"
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "$section" "$round_id" "$arm" "$rc" "$t0" "$t1" "$pf_toks" "$pf_reused" "$snap_pos" "$snap_saved" \
    "$pf_ms" "$pf_tps" "$gen_n" "$dec_tps" "$lsha" "$tsha" "$snaps_loaded" >> "$RESULTS_TSV"
  echo "${arm}: rc=${rc} temp=${t0}->${t1} prefill_tps=${pf_tps} prefill_ms=${pf_ms} reused=${pf_reused} (${dec_tps} tok/s) logits_sha=${lsha} top1_sha=${tsha}"
}

echo "# PR 74 Round 2 cooled S26 pair suite (MODEL_DIR=$MODEL_DIR PR60=$PR60_PHONE_DIR R2=$R2_PHONE_DIR ROUNDS=$ROUNDS COOL<=${COOL_MAX_TENTHS} OUT=$OUT_DIR)"

# --- Part 1 & 2: Interleaved, cooled Answer (128 tok) and Prefill (~2k doc) pairs ---
for r in $(seq 1 "$ROUNDS"); do
  if [ $((r % 2)) -eq 1 ]; then
    run_case ans "$r" "ans_pr60_${r}"   "$PR60_PHONE_DIR" /data/local/tmp/pc_p60e   off 128 "" 1 "$WORK_PHONE_DIR/ans_q.json"
    run_case ans "$r" "ans_r2_off_${r}" "$R2_PHONE_DIR"   /data/local/tmp/pc_pr74r2 off 128 "TF_VK_CROSS_TURN_REUSE=0" 1 "$WORK_PHONE_DIR/ans_q.json"
    run_case ans "$r" "ans_r2_on_${r}"  "$R2_PHONE_DIR"   /data/local/tmp/pc_pr74r2 off 128 "TF_VK_CROSS_TURN_REUSE=1" 1 "$WORK_PHONE_DIR/ans_q.json"

    run_case rd  "$r" "rd_r2_on_${r}"   "$R2_PHONE_DIR"   /data/local/tmp/pc_pr74r2 off 1   "TF_VK_CROSS_TURN_REUSE=1" 1 "$RD_PHONE_JSON"
    run_case rd  "$r" "rd_r2_off_${r}"  "$R2_PHONE_DIR"   /data/local/tmp/pc_pr74r2 off 1   "TF_VK_CROSS_TURN_REUSE=0" 1 "$RD_PHONE_JSON"
    run_case rd  "$r" "rd_pr60_${r}"    "$PR60_PHONE_DIR" /data/local/tmp/pc_p60e   off 1   "" 1 "$RD_PHONE_JSON"
  else
    run_case ans "$r" "ans_r2_on_${r}"  "$R2_PHONE_DIR"   /data/local/tmp/pc_pr74r2 off 128 "TF_VK_CROSS_TURN_REUSE=1" 1 "$WORK_PHONE_DIR/ans_q.json"
    run_case ans "$r" "ans_r2_off_${r}" "$R2_PHONE_DIR"   /data/local/tmp/pc_pr74r2 off 128 "TF_VK_CROSS_TURN_REUSE=0" 1 "$WORK_PHONE_DIR/ans_q.json"
    run_case ans "$r" "ans_pr60_${r}"   "$PR60_PHONE_DIR" /data/local/tmp/pc_p60e   off 128 "" 1 "$WORK_PHONE_DIR/ans_q.json"

    run_case rd  "$r" "rd_pr60_${r}"    "$PR60_PHONE_DIR" /data/local/tmp/pc_p60e   off 1   "" 1 "$RD_PHONE_JSON"
    run_case rd  "$r" "rd_r2_off_${r}"  "$R2_PHONE_DIR"   /data/local/tmp/pc_pr74r2 off 1   "TF_VK_CROSS_TURN_REUSE=0" 1 "$RD_PHONE_JSON"
    run_case rd  "$r" "rd_r2_on_${r}"   "$R2_PHONE_DIR"   /data/local/tmp/pc_pr74r2 off 1   "TF_VK_CROSS_TURN_REUSE=1" 1 "$RD_PHONE_JSON"
  fi
done

# --- Part 3: Document Turn-2 time & Exact Gate (PR 60 vs Round 2) ---
for mode in $DOC_MODES; do
  max_tok=48
  if [ "$mode" = "high" ]; then max_tok=160; fi
  "$ADB" push "$OUT_DIR/doc_${mode}_t1.json" "$WORK_PHONE_DIR/doc_${mode}_t1.json" >/dev/null
  st_path="$WORK_PHONE_DIR/doc_${mode}_r2.tfs"

  # Calibrate Turn 1 reply + save TFSTATE1 v2 snapshot for Round 2 reopen
  run_case "doc_${mode}_cal" 1 "doc_${mode}_cal_t1" "$R2_PHONE_DIR" /data/local/tmp/pc_pr74r2 "$mode" "$max_tok" \
    "TF_VK_PREFILL_CHUNK=512 TF_VK_DISABLE_PREFIX_REUSE=0 TF_VK_CROSS_TURN_REUSE=1 TF_VK_STATE_SAVE='$st_path'" \
    1 "$WORK_PHONE_DIR/doc_${mode}_t1.json"
  build_next_turn_json "$mode" "$OUT_DIR/doc_${mode}_t1.json" "$OUT_DIR/doc_${mode}_cal_t1.out" "$OUT_DIR/doc_${mode}_t2.json"
  "$ADB" push "$OUT_DIR/doc_${mode}_t2.json" "$WORK_PHONE_DIR/doc_${mode}_t2.json" >/dev/null

  # Interleaved cooled Turn-2 runs: PR 60 fresh -> Round 2 fresh -> PR 60 T1->T2 -> Round 2 reuse T1->T2 -> Round 2 reopen T2
  run_case "doc_${mode}" 1 "doc_${mode}_pr60_fresh_t2" "$PR60_PHONE_DIR" /data/local/tmp/pc_p60e "$mode" "$max_tok" \
    "TF_VK_PREFILL_CHUNK=512 TF_VK_DISABLE_PREFIX_REUSE=1" \
    1 "$WORK_PHONE_DIR/doc_${mode}_t2.json"
  run_case "doc_${mode}" 1 "doc_${mode}_r2_fresh_t2"   "$R2_PHONE_DIR"   /data/local/tmp/pc_pr74r2 "$mode" "$max_tok" \
    "TF_VK_PREFILL_CHUNK=512 TF_VK_DISABLE_PREFIX_REUSE=1 TF_VK_CROSS_TURN_REUSE=1" \
    1 "$WORK_PHONE_DIR/doc_${mode}_t2.json"
  run_case "doc_${mode}" 1 "doc_${mode}_pr60_reuse_t2" "$PR60_PHONE_DIR" /data/local/tmp/pc_p60e "$mode" "$max_tok" \
    "TF_VK_PREFILL_CHUNK=512 TF_VK_DISABLE_PREFIX_REUSE=0" \
    2 "$WORK_PHONE_DIR/doc_${mode}_t1.json" "$WORK_PHONE_DIR/doc_${mode}_t2.json"
  run_case "doc_${mode}" 1 "doc_${mode}_r2_reuse_t2"   "$R2_PHONE_DIR"   /data/local/tmp/pc_pr74r2 "$mode" "$max_tok" \
    "TF_VK_PREFILL_CHUNK=512 TF_VK_DISABLE_PREFIX_REUSE=0 TF_VK_CROSS_TURN_REUSE=1" \
    2 "$WORK_PHONE_DIR/doc_${mode}_t1.json" "$WORK_PHONE_DIR/doc_${mode}_t2.json"
  run_case "doc_${mode}" 1 "doc_${mode}_r2_reopen_t2"  "$R2_PHONE_DIR"   /data/local/tmp/pc_pr74r2 "$mode" "$max_tok" \
    "TF_VK_PREFILL_CHUNK=512 TF_VK_DISABLE_PREFIX_REUSE=0 TF_VK_CROSS_TURN_REUSE=1 TF_VK_STATE_LOAD='$st_path'" \
    1 "$WORK_PHONE_DIR/doc_${mode}_t2.json"
done

# --- Summary & Strict Pass Gate ---
"$PY" -I -B - "$RESULTS_TSV" "$DOC_MODES" <<'PYEOF'
import csv, statistics, sys

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8"), delimiter="\t"))
doc_modes = sys.argv[2].split()
fails = []

def by_prefix(sec, pfx):
    return [r for r in rows if r["section"] == sec and r["arm"].startswith(pfx)]

def fvals(rs, col):
    out = []
    for r in rs:
        try:
            out.append(float(r[col]))
        except Exception:
            pass
    return out

def check_rc(r):
    if r["rc"] != "0" or r["logits_sha"] == "na":
        fails.append(f"RUN_FAIL {r['arm']} rc={r['rc']} sha={r['logits_sha']}")

for r in rows:
    check_rc(r)

print("\n=== PR 74 Round 2 vs PR 60 Summary ===")

# 1. Answer speed & flag-off SHA identity
ans_p60 = by_prefix("ans", "ans_pr60_")
ans_off = by_prefix("ans", "ans_r2_off_")
ans_on  = by_prefix("ans", "ans_r2_on_")
if ans_p60 and ans_off and ans_on:
    m60 = statistics.mean(fvals(ans_p60, "decode_tps"))
    moff = statistics.mean(fvals(ans_off, "decode_tps"))
    mon = statistics.mean(fvals(ans_on, "decode_tps"))
    sha60 = {r["logits_sha"] for r in ans_p60}
    shaoff = {r["logits_sha"] for r in ans_off}
    shaon = {r["logits_sha"] for r in ans_on}
    off_ok = (len(sha60) == 1 and sha60 == shaoff)
    if not off_ok:
        fails.append(f"FLAG_OFF_ANS_SHA_MISMATCH pr60={sha60} r2_off={shaoff}")
    print(f"Answer tok/s : PR60={m60:.2f}  R2_off={moff:.2f} ({(moff-m60)/m60*100:+.2f}%)  R2_on={mon:.2f} ({(mon-m60)/m60*100:+.2f}%)")
    print(f"Answer SHA   : PR60={sorted(sha60)}  R2_off={sorted(shaoff)} [{'MATCH_PR60' if off_ok else 'MISMATCH'}]  R2_on={sorted(shaon)}")

# 2. Prefill speed & flag-off SHA identity
rd_p60 = by_prefix("rd", "rd_pr60_")
rd_off = by_prefix("rd", "rd_r2_off_")
rd_on  = by_prefix("rd", "rd_r2_on_")
if rd_p60 and rd_off and rd_on:
    m60 = statistics.mean(fvals(rd_p60, "prefill_tps"))
    moff = statistics.mean(fvals(rd_off, "prefill_tps"))
    mon = statistics.mean(fvals(rd_on, "prefill_tps"))
    sha60 = {r["logits_sha"] for r in rd_p60}
    shaoff = {r["logits_sha"] for r in rd_off}
    shaon = {r["logits_sha"] for r in rd_on}
    off_ok = (len(sha60) == 1 and sha60 == shaoff)
    if not off_ok:
        fails.append(f"FLAG_OFF_RD_SHA_MISMATCH pr60={sha60} r2_off={shaoff}")
    print(f"Prefill tok/s: PR60={m60:.2f}  R2_off={moff:.2f} ({(moff-m60)/m60*100:+.2f}%)  R2_on={mon:.2f} ({(mon-m60)/m60*100:+.2f}%)")
    print(f"Prefill SHA  : PR60={sorted(sha60)}  R2_off={sorted(shaoff)} [{'MATCH_PR60' if off_ok else 'MISMATCH'}]  R2_on={sorted(shaon)}")

# 3. Document Turn-2 time & Exact Gate
for mode in doc_modes:
    sec = f"doc_{mode}"
    def one(arm):
        ms = [r for r in rows if r["section"] == sec and r["arm"] == arm]
        return ms[0] if ms else None
    p60_f = one(f"doc_{mode}_pr60_fresh_t2")
    p60_r = one(f"doc_{mode}_pr60_reuse_t2")
    r2_f  = one(f"doc_{mode}_r2_fresh_t2")
    r2_r  = one(f"doc_{mode}_r2_reuse_t2")
    r2_ro = one(f"doc_{mode}_r2_reopen_t2")
    if not (p60_f and p60_r and r2_f and r2_r and r2_ro):
        fails.append(f"MISSING_DOC_ROWS mode={mode}")
        continue
    p60_exact = (p60_r["logits_sha"] == p60_f["logits_sha"] and p60_r["top1_sha"] == p60_f["top1_sha"])
    r2_r_exact = (
        r2_r["logits_sha"] == r2_f["logits_sha"]
        and r2_r["top1_sha"] == r2_f["top1_sha"]
        and int(r2_r["prefix_reused"]) > 0
        and r2_r["snapshot_pos"] == r2_r["prefix_reused"]
    )
    r2_ro_exact = (
        r2_ro["logits_sha"] == r2_f["logits_sha"]
        and r2_ro["top1_sha"] == r2_f["top1_sha"]
        and int(r2_ro["prefix_reused"]) > 0
        and r2_ro["snapshot_pos"] == r2_ro["prefix_reused"]
        and int(r2_ro["snaps_loaded"]) >= 1
    )
    if not r2_r_exact:
        fails.append(f"DOC_EXACT_REUSE_FAIL mode={mode} fresh={r2_f['logits_sha']}/{r2_f['top1_sha']} reuse={r2_r['logits_sha']}/{r2_r['top1_sha']} reused={r2_r['prefix_reused']} snap={r2_r['snapshot_pos']}")
    if not r2_ro_exact:
        fails.append(f"DOC_EXACT_REOPEN_FAIL mode={mode} fresh={r2_f['logits_sha']}/{r2_f['top1_sha']} reopen={r2_ro['logits_sha']}/{r2_ro['top1_sha']} snaps={r2_ro['snaps_loaded']}")
    print(
        f"Doc T2 ({mode:4s}): "
        f"PR60 fresh={p60_f['prefill_ms']}ms reuse={p60_r['prefill_ms']}ms(reused={p60_r['prefix_reused']},exact={'YES' if p60_exact else 'NO'}) | "
        f"R2 fresh={r2_f['prefill_ms']}ms reuse={r2_r['prefill_ms']}ms(reused={r2_r['prefix_reused']},exact={'EXACT_OK' if r2_r_exact else 'FAIL'}) "
        f"reopen={r2_ro['prefill_ms']}ms(snaps={r2_ro['snaps_loaded']},exact={'EXACT_OK' if r2_ro_exact else 'FAIL'})"
    )

if fails:
    print("\nFAILURES:", file=sys.stderr)
    for f in fails:
        print(f"  - {f}", file=sys.stderr)
    sys.exit(1)

print("\nPASS: Flag-off SHA matches PR 60 on ans & rd, and all Round 2 document Turn-2 reuse/reopen runs are bit-exact!")
PYEOF
