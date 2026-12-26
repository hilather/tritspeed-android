#!/usr/bin/env bash
# Interleaved, cooled S26 phone benchmark & 0-bit-exactness gate for lossless BITCOS Sinkguard packing.
#
# Compares Sinkguard BITCOS vs standard PTQ1 pack across mirrored ABBA rounds (default ROUNDS=2, < 25 min):
#   1. short_chat : concise technical prompt (effort=off, max_tokens=96)   -> answer + read tok/s, RSS/PSS, LOGITS_SHA
#   2. think_high : multi-step reasoning prompt (effort=high, max_tok=384) -> thinking-high answer tok/s, RSS/PSS, LOGITS_SHA
#   3. doc_4k     : ~4,096-token synthetic technical doc (max_tok=64)      -> 4k read + answer tok/s, RSS/PSS, LOGITS_SHA
#
# Optional Twinplane A/B arm: if both TWINPLANE_STD and TWINPLANE_BC are set (paths on device),
# runs an additional mirrored AB pair on short_chat + doc_4k for Twinplane too.
#
# Hard gate (exit 0 ONLY if ALL checks pass):
#   - Every BITCOS run reports bitcos=1 and matches the standard pack's LOGITS_SHA identically.
#   - Both answer tok/s and read tok/s for BITCOS are within 2% of standard (>= 0.98x) or better.
#
# Usage:
#   MODEL_DIR=/sdcard/Android/data/io.hilather.tritspeed/files/Qwen4-35B-A3B-OnePlane \
#     SG_STD=/sdcard/Android/data/io.hilather.tritspeed/files/Qwen4-35B-A3B-OnePlane/experts_oneplane.bin \
#     SG_BC=/sdcard/Android/data/io.hilather.tritspeed/files/Qwen4-35B-A3B-OnePlane/experts_oneplane_bitcos.bin \
#     [BODY_TS=/data/local/tmp/body_ts.bin] [ROUNDS=2] [COOLDOWN_S=35] [MAX_TEMP_C=36.0] \
#     [GPU_PREFILL_BATCH=1] [CACHE_MB=5000] [SKIP_BUILD=0] \
#     bash scripts/phone-bitcos-sg.sh
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
ADB_CMD=(adb)
if [ -n "${ADB_SERIAL:-}" ]; then
  ADB_CMD=(adb -s "$ADB_SERIAL")
fi

PHONE_DIR="${PHONE_DIR:-/data/local/tmp/tritspeed-bitcos-sg}"
ROUNDS="${ROUNDS:-2}"
COOLDOWN_S="${COOLDOWN_S:-35}"
MAX_TEMP_C="${MAX_TEMP_C:-36.0}"
MAX_COOL_WAIT_S="${MAX_COOL_WAIT_S:-120}"
MIN_MEM_MB="${MIN_MEM_MB:-1500}"
SKIP_BUILD="${SKIP_BUILD:-0}"
CACHE_MB="${CACHE_MB:-5000}"
PREFILL_CHUNK="${PREFILL_CHUNK:-512}"
GPU_PREFILL_BATCH="${GPU_PREFILL_BATCH:-1}"
RUN_MICROBENCH="${RUN_MICROBENCH:-0}"
MAX_TOK_SHORT="${MAX_TOK_SHORT:-96}"
MAX_TOK_THINK="${MAX_TOK_THINK:-384}"
MAX_TOK_DOC4K="${MAX_TOK_DOC4K:-64}"
GATE_RATIO="${GATE_RATIO:-0.98}"

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${OUT_DIR:-$ROOT/.phone-bitcos-sg-$STAMP}"
mkdir -p "$OUT_DIR"

if [ "$SKIP_BUILD" != "1" ]; then
  sh "$ROOT/scripts/build-native.sh"
fi

BIN="$ROOT/.native/fold8-vk-chat"
LIB="$ROOT/.native/libtensorfold_vulkan.so"
if [ ! -x "$BIN" ] || [ ! -f "$LIB" ]; then
  echo "ERROR: Missing $BIN or $LIB; run scripts/build-native.sh first." >&2
  exit 1
fi

"${ADB_CMD[@]}" wait-for-device
"${ADB_CMD[@]}" shell "mkdir -p '$PHONE_DIR/pcache'"
"${ADB_CMD[@]}" push "$BIN" "$PHONE_DIR/fold8-vk-chat" >/dev/null
"${ADB_CMD[@]}" push "$LIB" "$PHONE_DIR/libtensorfold_vulkan.so" >/dev/null
"${ADB_CMD[@]}" shell "chmod 755 '$PHONE_DIR/fold8-vk-chat'"

# Auto-detect Sinkguard model dir and packs if not provided.
MODEL_DIR="${MODEL_DIR:-}"
if [ -z "$MODEL_DIR" ]; then
  for cand in \
    /sdcard/Android/data/io.hilather.tritspeed/files/Qwen4-35B-A3B-OnePlane \
    /sdcard/Android/data/io.hilather.tritspeed/files/Qwen4-35B-A3B-Heretic-NVFP4 \
    /data/local/tmp/qwen4-35b-a3b; do
    if "${ADB_CMD[@]}" shell "[ -f '$cand/config.json' ]" 2>/dev/null; then
      MODEL_DIR="$cand"
      break
    fi
  done
fi
if [ -z "$MODEL_DIR" ]; then
  echo "ERROR: Set MODEL_DIR to the model folder on the phone (containing config.json)." >&2
  exit 1
fi

SG_STD="${SG_STD:-}"
if [ -z "$SG_STD" ]; then
  for cand in "$MODEL_DIR/experts_oneplane.bin" "$MODEL_DIR/experts_ts.bin" /data/local/tmp/experts_oneplane.bin; do
    if "${ADB_CMD[@]}" shell "[ -f '$cand' ]" 2>/dev/null; then
      SG_STD="$cand"
      break
    fi
  done
fi
SG_BC="${SG_BC:-}"
if [ -z "$SG_BC" ]; then
  for cand in "$MODEL_DIR/experts_oneplane_bitcos.bin" "$MODEL_DIR/experts_ts_bitcos.bin" /data/local/tmp/experts_oneplane_bitcos.bin /data/local/tmp/experts_ts_bitcos.bin; do
    if "${ADB_CMD[@]}" shell "[ -f '$cand' ]" 2>/dev/null; then
      SG_BC="$cand"
      break
    fi
  done
fi
if [ -z "$SG_STD" ] || [ -z "$SG_BC" ]; then
  echo "ERROR: Set SG_STD and SG_BC to the standard and BITCOS Sinkguard pack paths on device." >&2
  exit 1
fi

BODY_TS="${BODY_TS:-}"
if [ -z "$BODY_TS" ]; then
  for cand in "$MODEL_DIR/body_ts.bin" /data/local/tmp/body_ts.bin; do
    if "${ADB_CMD[@]}" shell "[ -f '$cand' ]" 2>/dev/null; then
      BODY_TS="$cand"
      break
    fi
  done
fi

TWINPLANE_MODEL_DIR="${TWINPLANE_MODEL_DIR:-$MODEL_DIR}"
TWINPLANE_STD="${TWINPLANE_STD:-}"
TWINPLANE_BC="${TWINPLANE_BC:-}"

# Generate deterministic public synthetic prompts (short_chat, think_high, doc_4k).
python3 - "$OUT_DIR" <<'PYEOF'
import json, sys
from pathlib import Path

out = Path(sys.argv[1])

short_msg = [{
    "role": "user",
    "content": (
        "Explain in three concise bullet points how Vulkan storage buffer alignment "
        "and subgroup reductions affect memory-bound compute shaders on mobile GPUs."
    ),
}]
(out / "prompt_short.json").write_text(json.dumps(short_msg), encoding="utf-8")

think_msg = [{
    "role": "user",
    "content": (
        "A cache holds 6,998 variable-sized records averaging 696 KiB each across three 2,040 MiB buffers, "
        "plus 53 fixed records of 1,344 KiB in a fourth buffer. "
        "Compute the total MiB used, verify whether every buffer stays under 2,040 MiB under balanced placement, "
        "and show how many additional 696 KiB records fit inside a 5,000 MiB total budget."
    ),
}]
(out / "prompt_think.json").write_text(json.dumps(think_msg), encoding="utf-8")

# ~4,096-token deterministic synthetic technical document (68 sections x ~60 tokens each).
domains = [
    ("abyssal plains", "sediment transport", "turbidity currents", "continental rise"),
    ("hydrothermal vents", "chemosynthesis", "sulfide chimneys", "mid-ocean ridge"),
    ("thermohaline circulation", "deep water formation", "salinity gradients", "heat transport"),
    ("carbonate compensation", "pelagic ooze", "calcite dissolution", "bathymetry"),
    ("mesoscale eddies", "baroclinic instability", "geostrophic balance", "pycnocline tilt"),
    ("internal tides", "topographic scattering", "diapycnal mixing", "abyssal stratification"),
]
sections = []
for i in range(1, 69):
    d = domains[(i - 1) % len(domains)]
    sections.append(
        f"Section {i:02d}: Autonomous glider transect {200 + i} surveyed {d[0]} to quantify how {d[1]} "
        f"couples with {d[2]} along the {d[3]}. Conductivity, temperature, and pressure sensors logged "
        f"hourly profiles at station S-{400 + i} across depths from 400 m to 3,600 m, showing steady "
        f"seasonal stratification, reproducible acoustic backscatter, and bounded boundary-layer mixing."
    )
doc_prompt = (
    "Read the 68 technical survey notes below and answer in two sentences: "
    "(1) which station code corresponds to Section 47, and (2) which transect number corresponds to Section 62.\n\n"
    + "\n".join(sections)
)
(out / "prompt_doc4k.json").write_text(
    json.dumps([{"role": "user", "content": doc_prompt}]), encoding="utf-8"
)
PYEOF

"${ADB_CMD[@]}" push "$OUT_DIR/prompt_short.json" "$PHONE_DIR/prompt_short.json" >/dev/null
"${ADB_CMD[@]}" push "$OUT_DIR/prompt_think.json" "$PHONE_DIR/prompt_think.json" >/dev/null
"${ADB_CMD[@]}" push "$OUT_DIR/prompt_doc4k.json" "$PHONE_DIR/prompt_doc4k.json" >/dev/null

battery_temp_c() {
  "${ADB_CMD[@]}" shell "dumpsys battery" 2>/dev/null | tr -d '\r' | awk '
    /^[[:space:]]*temperature:[[:space:]]*-?[0-9]+/ { printf "%.1f\n", $2 / 10.0; exit }
  '
}

mem_avail_mb() {
  "${ADB_CMD[@]}" shell "cat /proc/meminfo" 2>/dev/null | tr -d '\r' | awk '
    /^MemAvailable:/ { printf "%d\n", $2 / 1024; exit }
  '
}

cool_wait() {
  local tag="$1"
  if [ "$COOLDOWN_S" -gt 0 ]; then
    sleep "$COOLDOWN_S"
  fi
  local waited=0
  while [ "$waited" -lt "$MAX_COOL_WAIT_S" ]; do
    local t_c
    t_c="$(battery_temp_c || echo 0.0)"
    local ok
    ok="$(python3 -c "print(1 if float('${t_c:-0.0}') <= float('$MAX_TEMP_C') else 0)")"
    if [ "$ok" = "1" ]; then
      break
    fi
    sleep 10
    waited=$((waited + 10))
  done
  local avail
  avail="$(mem_avail_mb || echo 0)"
  if [ "${avail:-0}" -lt "$MIN_MEM_MB" ]; then
    echo "WARN [$tag]: MemAvailable=${avail} MB < MIN_MEM_MB=${MIN_MEM_MB} MB" >&2
  fi
}

# Run one arm on the device, sampling peak RSS/PSS/VmHWM live from /proc/<pid> every 0.25s.
run_arm() {
  local suite="$1"     # sg | tp
  local workload="$2"  # short_chat | think_high | doc_4k
  local round="$3"
  local arm="$4"       # std | bitcos
  local mdir="$5"
  local pack_path="$6"
  local prompt_dev="$7"
  local effort="$8"
  local max_tok="$9"
  local max_ctx="${10}"

  local label="${suite}_${workload}_r${round}_${arm}"
  local out_file="$OUT_DIR/${label}.out"
  local err_file="$OUT_DIR/${label}.err"

  local t_before
  t_before="$(battery_temp_c || echo NA)"

  local env_str="LD_LIBRARY_PATH='$PHONE_DIR' TF_VK_PIPELINE_CACHE_DIR='$PHONE_DIR/pcache'"
  env_str="$env_str TF_VK_TS_PACK='$pack_path'"
  env_str="$env_str TF_VK_LOGITS_SHA=1 TF_VK_MTP=1 TF_VK_GDN_CHUNK=16 TF_VK_PF_AUTO=1"
  env_str="$env_str TF_VK_REASONING_EFFORT='$effort' TF_VK_CHAT_MAX_TOKENS='$max_tok' TF_VK_MAX_CTX='$max_ctx'"
  env_str="$env_str TF_VK_PREFILL_CHUNK='$PREFILL_CHUNK' TF_VK_PREFILL_MOE_MB=1 TF_VK_PREFILL_PROF=1"
  if [ -n "$CACHE_MB" ]; then
    env_str="$env_str TF_VK_CACHE_MB='$CACHE_MB' TF_VK_CACHE_SAFE_CLAMP=1"
  fi
  if [ -n "$BODY_TS" ]; then
    env_str="$env_str TF_VK_TERNARY_BODY='$BODY_TS'"
  fi
  if [ "$GPU_PREFILL_BATCH" = "1" ]; then
    env_str="$env_str TF_VK_GPU_PREFILL_BATCH=1"
  else
    env_str="$env_str TF_VK_PREFILL_MB=1"
  fi

  # Run on device with live peak VmRSS / VmHWM / PSS polling (pure POSIX shell; Android toybox lacks awk).
  "${ADB_CMD[@]}" shell "
    PROMPT_STR=\$(cat '$prompt_dev')
    $env_str '$PHONE_DIR/fold8-vk-chat' '$mdir' \"\$PROMPT_STR\" >'$PHONE_DIR/${label}.stdout' 2>'$PHONE_DIR/${label}.stderr' &
    pid=\$!
    peak_rss=0
    peak_hwm=0
    peak_pss=0
    while kill -0 \"\$pid\" 2>/dev/null; do
      if [ -r \"/proc/\$pid/status\" ]; then
        r=0
        h=0
        while read k v rest; do
          case \"\$k\" in
            VmRSS:) r=\"\$v\" ;;
            VmHWM:) h=\"\$v\" ;;
          esac
        done < \"/proc/\$pid/status\" 2>/dev/null || true
        [ \"\${r:-0}\" -gt \"\$peak_rss\" ] 2>/dev/null && peak_rss=\$r
        [ \"\${h:-0}\" -gt \"\$peak_hwm\" ] 2>/dev/null && peak_hwm=\$h
      fi
      if [ -r \"/proc/\$pid/smaps_rollup\" ]; then
        p=0
        while read k v rest; do
          case \"\$k\" in
            Pss:) p=\"\$v\"; break ;;
          esac
        done < \"/proc/\$pid/smaps_rollup\" 2>/dev/null || true
        [ \"\${p:-0}\" -gt \"\$peak_pss\" ] 2>/dev/null && peak_pss=\$p
      fi
      sleep 0.5
    done
    wait \"\$pid\"
    rc=\$?
    echo \"PHONE_MEM_PEAK peak_rss_kb=\$peak_rss peak_hwm_kb=\$peak_hwm peak_pss_kb=\$peak_pss rc=\$rc\" >>'$PHONE_DIR/${label}.stderr'
    exit \$rc
  " || true

  "${ADB_CMD[@]}" pull "$PHONE_DIR/${label}.stdout" "$out_file" >/dev/null 2>&1 || true
  "${ADB_CMD[@]}" pull "$PHONE_DIR/${label}.stderr" "$err_file" >/dev/null 2>&1 || true

  local t_after
  t_after="$(battery_temp_c || echo NA)"
  echo "PHONE_TEMP before_c=$t_before after_c=$t_after" >>"$err_file"

  python3 - "$label" "$suite" "$workload" "$round" "$arm" "$err_file" "$OUT_DIR/results.jsonl" <<'PYEOF'
import json, re, sys
label, suite, workload, rnd, arm, err_path, jsonl_path = sys.argv[1:8]
txt = open(err_path, encoding="utf-8", errors="replace").read()

rec = {
    "label": label, "suite": suite, "workload": workload, "round": int(rnd), "arm": arm,
    "bitcos": -1, "varpool": -1, "ready_rss_mb": None, "cache_mb": None,
    "prefill_tokens": 0, "prefill_ms": 0, "read_tps": 0.0,
    "generated": 0, "decode_ms": 0, "answer_tps": 0.0, "mtp_acc": "NA",
    "hits": 0, "misses": 0, "logits_sha": "MISSING",
    "peak_rss_mb": None, "peak_hwm_mb": None, "peak_pss_mb": None,
    "temp_before_c": "NA", "temp_after_c": "NA", "rc": -1,
}
m = re.search(r"VK_ENGINE_READY[^\n]*?cache_mb=(\d+)\s+rss_mb=(\d+)[^\n]*?bitcos=(\d+)\s+bitcos_varpool=(\d+)", txt)
if m:
    rec["cache_mb"], rec["ready_rss_mb"], rec["bitcos"], rec["varpool"] = map(int, m.groups())
m = re.search(r"VK_CHAT_PROFILE[^\n]*?prefill_tokens=(\d+)[^\n]*?prefill_ms=(\d+)\s+prefill_tps=([0-9.]+)", txt)
if m:
    rec["prefill_tokens"], rec["prefill_ms"] = int(m.group(1)), int(m.group(2))
    rec["read_tps"] = float(m.group(3))
m = re.search(
    r"VK_CHAT_DONE\s+generated=(\d+)\s+decode_ms=(\d+)\s+\(([0-9.]+)\s+tok/s\)\s+mtp_acc=(\d+/\d+)\s+hits=(\d+)\s+misses=(\d+)\s+logits_sha=([0-9a-fA-F]+)",
    txt,
)
if m:
    rec["generated"] = int(m.group(1))
    rec["decode_ms"] = int(m.group(2))
    rec["answer_tps"] = float(m.group(3))
    rec["mtp_acc"] = m.group(4)
    rec["hits"] = int(m.group(5))
    rec["misses"] = int(m.group(6))
    rec["logits_sha"] = m.group(7).lower()
m = re.search(r"PHONE_MEM_PEAK\s+peak_rss_kb=(\d+)\s+peak_hwm_kb=(\d+)\s+peak_pss_kb=(\d+)\s+rc=(-?\d+)", txt)
if m:
    rec["peak_rss_mb"] = round(int(m.group(1)) / 1024.0, 1)
    rec["peak_hwm_mb"] = round(int(m.group(2)) / 1024.0, 1)
    rec["peak_pss_mb"] = round(int(m.group(3)) / 1024.0, 1)
    rec["rc"] = int(m.group(4))
m = re.search(r"PHONE_TEMP\s+before_c=(\S+)\s+after_c=(\S+)", txt)
if m:
    rec["temp_before_c"], rec["temp_after_c"] = m.group(1), m.group(2)

with open(jsonl_path, "a", encoding="utf-8") as jf:
    jf.write(json.dumps(rec) + "\n")

print(
    f"BITCOS_RUN {label:28s} bitcos={rec['bitcos']} varpool={rec['varpool']} "
    f"read={rec['read_tps']:6.2f} tok/s ({rec['prefill_tokens']}t) "
    f"ans={rec['answer_tps']:6.2f} tok/s ({rec['generated']}t mtp={rec['mtp_acc']}) "
    f"rss={rec['peak_rss_mb']}MB hwm={rec['peak_hwm_mb']}MB pss={rec['peak_pss_mb']}MB "
    f"temp={rec['temp_before_c']}->{rec['temp_after_c']}C sha={rec['logits_sha']} rc={rec['rc']}"
)
PYEOF
}

# Report exact device pack byte sizes up front.
echo "=== Pack sizes on device ==="
"${ADB_CMD[@]}" shell "wc -c '$SG_STD' '$SG_BC'"

run_suite_workload() {
  local suite="$1"
  local workload="$2"
  local mdir="$3"
  local std_pack="$4"
  local bc_pack="$5"
  local prompt_dev="$6"
  local effort="$7"
  local max_tok="$8"
  local max_ctx="$9"
  local n_rounds="${10}"

  local r=1
  while [ "$r" -le "$n_rounds" ]; do
    # Mirrored ABBA interleaving: odd rounds run std -> bitcos; even rounds run bitcos -> std.
    if [ $((r % 2)) -eq 1 ]; then
      cool_wait "${suite}_${workload}_r${r}_std"
      run_arm "$suite" "$workload" "$r" std "$mdir" "$std_pack" "$prompt_dev" "$effort" "$max_tok" "$max_ctx"
      cool_wait "${suite}_${workload}_r${r}_bitcos"
      run_arm "$suite" "$workload" "$r" bitcos "$mdir" "$bc_pack" "$prompt_dev" "$effort" "$max_tok" "$max_ctx"
    else
      cool_wait "${suite}_${workload}_r${r}_bitcos"
      run_arm "$suite" "$workload" "$r" bitcos "$mdir" "$bc_pack" "$prompt_dev" "$effort" "$max_tok" "$max_ctx"
      cool_wait "${suite}_${workload}_r${r}_std"
      run_arm "$suite" "$workload" "$r" std "$mdir" "$std_pack" "$prompt_dev" "$effort" "$max_tok" "$max_ctx"
    fi
    r=$((r + 1))
  done
}

echo "=== Sinkguard BITCOS vs Standard (ROUNDS=$ROUNDS, GPU_PREFILL_BATCH=$GPU_PREFILL_BATCH, CACHE_MB=$CACHE_MB) ==="
run_suite_workload sg short_chat "$MODEL_DIR" "$SG_STD" "$SG_BC" "$PHONE_DIR/prompt_short.json" off  "$MAX_TOK_SHORT" 2048 "$ROUNDS"
run_suite_workload sg think_high "$MODEL_DIR" "$SG_STD" "$SG_BC" "$PHONE_DIR/prompt_think.json" high "$MAX_TOK_THINK" 2048 "$ROUNDS"
run_suite_workload sg doc_4k     "$MODEL_DIR" "$SG_STD" "$SG_BC" "$PHONE_DIR/prompt_doc4k.json" off  "$MAX_TOK_DOC4K" 6144 "$ROUNDS"

if [ -n "$TWINPLANE_STD" ] && [ -n "$TWINPLANE_BC" ]; then
  echo "=== Optional Twinplane BITCOS vs Standard (1 mirrored AB round) ==="
  run_suite_workload tp short_chat "$TWINPLANE_MODEL_DIR" "$TWINPLANE_STD" "$TWINPLANE_BC" "$PHONE_DIR/prompt_short.json" off "$MAX_TOK_SHORT" 2048 1
  run_suite_workload tp doc_4k     "$TWINPLANE_MODEL_DIR" "$TWINPLANE_STD" "$TWINPLANE_BC" "$PHONE_DIR/prompt_doc4k.json" off "$MAX_TOK_DOC4K" 6144 1
fi

if [ "$RUN_MICROBENCH" = "1" ] && [ -x "$ROOT/.native/bitcos-bench" ]; then
  echo "=== Optional kernel microbenchmark (bitcos-bench) ==="
  "${ADB_CMD[@]}" push "$ROOT/.native/bitcos-bench" "$PHONE_DIR/bitcos-bench" >/dev/null
  "${ADB_CMD[@]}" shell "chmod 755 '$PHONE_DIR/bitcos-bench' && '$PHONE_DIR/bitcos-bench'" | tee "$OUT_DIR/bitcos-bench.txt"
fi

echo "=== Summary & Gate Verification (LOGITS_SHA identical + read/answer >= ${GATE_RATIO}x) ==="
python3 - "$OUT_DIR/results.jsonl" "$GATE_RATIO" <<'PYEOF'
import json, statistics, sys
from collections import defaultdict

rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8") if line.strip()]
gate_ratio = float(sys.argv[2])

groups = defaultdict(lambda: {"std": [], "bitcos": []})
for r in rows:
    groups[(r["suite"], r["workload"])][r["arm"]].append(r)

gate_ok = True
for (suite, wl), arms in sorted(groups.items()):
    std_list = arms["std"]
    bc_list = arms["bitcos"]
    if not std_list or not bc_list:
        print(f"FAIL {suite}/{wl}: missing arm data")
        gate_ok = False
        continue

    std_shas = {r["logits_sha"] for r in std_list}
    bc_shas = {r["logits_sha"] for r in bc_list}
    sha_ok = (len(std_shas) == 1 and std_shas == bc_shas and "missing" not in std_shas)
    rc_ok = all(r["rc"] == 0 for r in std_list + bc_list)
    bc_flag_ok = all(r["bitcos"] == 1 for r in bc_list) and all(r["bitcos"] == 0 for r in std_list)

    def _med(vals):
        v = [x for x in vals if x is not None]
        return statistics.median(v) if v else 0.0

    std_ans = _med(r["answer_tps"] for r in std_list)
    bc_ans = _med(r["answer_tps"] for r in bc_list)
    ans_ratio = (bc_ans / std_ans) if std_ans > 0 else 0.0

    std_rd = _med(r["read_tps"] for r in std_list)
    bc_rd = _med(r["read_tps"] for r in bc_list)
    rd_ratio = (bc_rd / std_rd) if std_rd > 0 else 1.0

    std_rss = _med(r["peak_rss_mb"] for r in std_list)
    bc_rss = _med(r["peak_rss_mb"] for r in bc_list)
    std_pss = _med(r["peak_pss_mb"] for r in std_list)
    bc_pss = _med(r["peak_pss_mb"] for r in bc_list)

    ans_ok = ans_ratio >= gate_ratio
    # Gate read tok/s on multi-chunk prefill workloads (prefill_tokens >= 128).
    need_rd_gate = max(r["prefill_tokens"] for r in std_list) >= 128
    rd_ok = (rd_ratio >= gate_ratio) if need_rd_gate else True
    ok = sha_ok and rc_ok and bc_flag_ok and ans_ok and rd_ok
    if not ok:
        gate_ok = False

    print(
        f"BITCOS_GATE {suite}/{wl:10s} "
        f"read={std_rd:6.2f}->{bc_rd:6.2f} ({rd_ratio:.4f}x) "
        f"ans={std_ans:6.2f}->{bc_ans:6.2f} ({ans_ratio:.4f}x) "
        f"rss={std_rss:.1f}->{bc_rss:.1f}MB ({bc_rss - std_rss:+.1f}MB) "
        f"pss={std_pss:.1f}->{bc_pss:.1f}MB ({bc_pss - std_pss:+.1f}MB) "
        f"sha={'MATCH(' + next(iter(std_shas)) + ')' if sha_ok else 'MISMATCH'} "
        f"-> {'PASS' if ok else 'FAIL'}"
    )

sys.exit(0 if gate_ok else 1)
PYEOF
