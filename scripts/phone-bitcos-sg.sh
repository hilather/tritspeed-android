#!/usr/bin/env bash
# Interleaved, cooled, diagnostic S26 phone benchmark & 0-bit-exactness gate for lossless BITCOS Sinkguard packing.
#
# Compares three arms across mirrored rounds (odd: std -> bitcos_unpack -> bitcos_fast;
# even: bitcos_fast -> bitcos_unpack -> std; default ROUNDS=2, ~16-20 min total, < 25 min):
#   - std           : standard PTQ1 Sinkguard pack (TF_VK_BITCOS_UNPACK=0)
#   - bitcos_unpack : Round 2 sync 2-chunk scalar unpack-on-load (TF_VK_BITCOS_UNPACK=1) [ROUND 2 BASELINE]
#   - bitcos_fast   : Round 3 pipelined multi-core QD=4 + SIMD row-stripe unpack (TF_VK_BITCOS_UNPACK=2) [GATED]
#
# Enables TF_VK_BITCOS_DIAG=1 on every arm to print per-miss decode/IO/stage/demand-block ms and
# prefetch landed/late/skipped/hit counts for both prefill and decode, and keeps all *.err profiles in OUT_DIR.
#
# Workloads:
#   1. short_chat : concise technical prompt (effort=off, max_tokens=96)
#   2. think_high : multi-step reasoning prompt (effort=high, max_tokens=384)
#   3. doc_4k     : ~4,096-token synthetic technical doc (effort=off, max_tokens=64, dynamic MAX_CTX >= 8192)
#
# Hard gate (exit 0 ONLY if ALL checks pass):
#   - Every arm matches the standard pack's LOGITS_SHA identically (0-bit diff) with rc=0.
#   - bitcos_fast reports bitcos=1, varpool=0, bitcos_unpack=2 and reaches >= GATE_RATIO (0.98x) of std
#     on both answer tok/s and read tok/s.
#
# Usage:
#   MODEL_DIR=/sdcard/Android/data/io.hilather.tritspeed/files/Qwen4-35B-A3B-OnePlane \
#     SG_STD=/sdcard/Android/data/io.hilather.tritspeed/files/Qwen4-35B-A3B-OnePlane/experts_oneplane.bin \
#     SG_BC=/sdcard/Android/data/io.hilather.tritspeed/files/Qwen4-35B-A3B-OnePlane/experts_oneplane_bitcos.bin \
#     [BODY_TS=/data/local/tmp/body_ts.bin] [ROUNDS=2] [COOLDOWN_S=20] [MAX_TEMP_C=36.0] \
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
COOLDOWN_S="${COOLDOWN_S:-20}"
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
MAX_CTX_SHORT="${MAX_CTX_SHORT:-2048}"
MAX_CTX_THINK="${MAX_CTX_THINK:-2048}"
MAX_CTX_DOC4K="${MAX_CTX_DOC4K:-8192}"
GATE_RATIO="${GATE_RATIO:-0.98}"
PROMPT_SHORT="${PROMPT_SHORT:-}"
PROMPT_THINK="${PROMPT_THINK:-}"
PROMPT_DOC4K="${PROMPT_DOC4K:-}"

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${OUT_DIR:-$ROOT/.phone-bitcos-sg-$STAMP}"
mkdir -p "$OUT_DIR"
echo "=== Output & kept .err profiles dir: $OUT_DIR ==="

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
  for cand in "$MODEL_DIR/experts_oneplane.bin" "$MODEL_DIR/experts_ts.bin" /data/local/tmp/experts_oneplane.bin /data/local/tmp/experts_sg.bin; do
    if "${ADB_CMD[@]}" shell "[ -f '$cand' ]" 2>/dev/null; then
      SG_STD="$cand"
      break
    fi
  done
fi
SG_BC="${SG_BC:-}"
if [ -z "$SG_BC" ]; then
  for cand in "$MODEL_DIR/experts_oneplane_bitcos.bin" "$MODEL_DIR/experts_ts_bitcos.bin" /data/local/tmp/experts_oneplane_bitcos.bin /data/local/tmp/experts_sg_bitcos.bin /data/local/tmp/experts_ts_bitcos.bin; do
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

# Generate deterministic public synthetic prompts (short_chat, think_high, doc_4k) unless overridden,
# and size TF_VK_MAX_CTX safely above prompt token count + max_tokens + 256 prompt_cap reserve.
python3 - "$OUT_DIR" "$PROMPT_SHORT" "$PROMPT_THINK" "$PROMPT_DOC4K" \
  "$MAX_TOK_SHORT" "$MAX_TOK_THINK" "$MAX_TOK_DOC4K" \
  "$MAX_CTX_SHORT" "$MAX_CTX_THINK" "$MAX_CTX_DOC4K" <<'PYEOF'
import json, re, shutil, sys
from pathlib import Path

out = Path(sys.argv[1])
p_short_ov, p_think_ov, p_doc4k_ov = sys.argv[2:5]
max_tok_s, max_tok_t, max_tok_d = map(int, sys.argv[5:8])
min_ctx_s, min_ctx_t, min_ctx_d = map(int, sys.argv[8:11])

if p_short_ov:
    shutil.copyfile(p_short_ov, out / "prompt_short.json")
else:
    short_msg = [{
        "role": "user",
        "content": (
            "Explain in three concise bullet points how Vulkan storage buffer alignment "
            "and subgroup reductions affect memory-bound compute shaders on mobile GPUs."
        ),
    }]
    (out / "prompt_short.json").write_text(json.dumps(short_msg), encoding="utf-8")

if p_think_ov:
    shutil.copyfile(p_think_ov, out / "prompt_think.json")
else:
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

if p_doc4k_ov:
    shutil.copyfile(p_doc4k_ov, out / "prompt_doc4k.json")
else:
    # ~4,100 Qwen BPE tokens (48 sections x ~85 BPE tokens/section; safely < 8192 - 256).
    domains = [
        ("abyssal plains", "sediment transport", "turbidity currents", "continental rise"),
        ("hydrothermal vents", "chemosynthesis", "sulfide chimneys", "mid-ocean ridge"),
        ("thermohaline circulation", "deep water formation", "salinity gradients", "heat transport"),
        ("carbonate compensation", "pelagic ooze", "calcite dissolution", "bathymetry"),
        ("mesoscale eddies", "baroclinic instability", "geostrophic balance", "pycnocline tilt"),
        ("internal tides", "topographic scattering", "diapycnal mixing", "abyssal stratification"),
    ]
    sections = []
    for i in range(1, 49):
        d = domains[(i - 1) % len(domains)]
        sections.append(
            f"Section {i:02d}: Autonomous glider transect {200 + i} surveyed {d[0]} to quantify how {d[1]} "
            f"couples with {d[2]} along the {d[3]}. Conductivity, temperature, and pressure sensors logged "
            f"hourly profiles at station S-{400 + i} across depths from 400 m to 3,600 m, showing steady "
            f"seasonal stratification, reproducible acoustic backscatter, and bounded boundary-layer mixing."
        )
    doc_prompt = (
        "Read the 48 technical survey notes below and answer in two sentences: "
        "(1) which station code corresponds to Section 35, and (2) which transect number corresponds to Section 46.\n\n"
        + "\n".join(sections)
    )
    (out / "prompt_doc4k.json").write_text(
        json.dumps([{"role": "user", "content": doc_prompt}]), encoding="utf-8"
    )


def safe_max_ctx(prompt_path: Path, max_tok: int, min_ctx: int) -> int:
    raw = prompt_path.read_text(encoding="utf-8")
    try:
        msgs = json.loads(raw)
        text = "\n".join(m.get("content", "") for m in msgs if isinstance(m, dict))
    except Exception:
        text = raw
    # Conservative upper bound on BPE token count: handles technical subwords and single-digit tokens.
    approx_words = len(re.findall(r"[A-Za-z]+|[0-9]|[^A-Za-z0-9\s]", text))
    tok_upper = max((len(text) + 2) // 3, int(approx_words * 1.45))
    # Engine enforces ids.len <= max_ctx - 256 and ctx_room = max_ctx - ids.len - 2; add 1024 headroom.
    need = tok_upper + max_tok + 1024
    rounded = ((need + 1023) // 1024) * 1024
    return max(min_ctx, min(32768, rounded))


ctx_map = {
    "short_chat": safe_max_ctx(out / "prompt_short.json", max_tok_s, min_ctx_s),
    "think_high": safe_max_ctx(out / "prompt_think.json", max_tok_t, min_ctx_t),
    "doc_4k": safe_max_ctx(out / "prompt_doc4k.json", max_tok_d, min_ctx_d),
}
(out / "ctx_plan.json").write_text(json.dumps(ctx_map, indent=2), encoding="utf-8")
PYEOF

CTX_SHORT="$(python3 -c "import json; print(json.load(open('$OUT_DIR/ctx_plan.json'))['short_chat'])")"
CTX_THINK="$(python3 -c "import json; print(json.load(open('$OUT_DIR/ctx_plan.json'))['think_high'])")"
CTX_DOC4K="$(python3 -c "import json; print(json.load(open('$OUT_DIR/ctx_plan.json'))['doc_4k'])")"
echo "=== Planned MAX_CTX: short_chat=$CTX_SHORT think_high=$CTX_THINK doc_4k=$CTX_DOC4K ==="

"${ADB_CMD[@]}" push "$OUT_DIR/prompt_short.json" "$PHONE_DIR/prompt_short.json" >/dev/null
"${ADB_CMD[@]}" push "$OUT_DIR/prompt_think.json" "$PHONE_DIR/prompt_think.json" >/dev/null
"${ADB_CMD[@]}" push "$OUT_DIR/prompt_doc4k.json" "$PHONE_DIR/prompt_doc4k.json" >/dev/null

# Drain upstream stdout completely in awk (no early `exit`) so `set -o pipefail` never trips on SIGPIPE.
battery_temp_c() {
  "${ADB_CMD[@]}" shell "dumpsys battery" 2>/dev/null | tr -d '\r' | awk '
    /^[[:space:]]*temperature:[[:space:]]*-?[0-9]+/ { if (!d) printf "%.1f\n", $2 / 10.0; d=1 }
  '
}

mem_avail_mb() {
  "${ADB_CMD[@]}" shell "cat /proc/meminfo" 2>/dev/null | tr -d '\r' | awk '
    /^MemAvailable:/ { if (!d) printf "%d\n", $2 / 1024; d=1 }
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

# Run one arm on the device, sampling peak RSS/PSS/VmHWM live from /proc/<pid> every 0.5s.
run_arm() {
  local suite="$1"     # sg | tp
  local workload="$2"  # short_chat | think_high | doc_4k
  local round="$3"
  local arm="$4"       # std | bitcos_unpack | bitcos_fast | bitcos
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

  local unpack_val="0"
  if [ "$arm" = "bitcos_unpack" ]; then
    unpack_val="1"
  elif [ "$arm" = "bitcos_fast" ]; then
    unpack_val="2"
  fi

  local env_str="LD_LIBRARY_PATH='$PHONE_DIR' TF_VK_PIPELINE_CACHE_DIR='$PHONE_DIR/pcache'"
  env_str="$env_str TF_VK_TS_PACK='$pack_path' TF_VK_BITCOS_UNPACK='$unpack_val' TF_VK_BITCOS_DIAG=1"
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
      {
        if [ -r \"/proc/\$pid/status\" ]; then
          r=0
          h=0
          while read k v rest; do
            case \"\$k\" in
              VmRSS:) r=\"\$v\" ;;
              VmHWM:) h=\"\$v\" ;;
            esac
          done < \"/proc/\$pid/status\"
          [ \"\${r:-0}\" -gt \"\$peak_rss\" ] && peak_rss=\$r
          [ \"\${h:-0}\" -gt \"\$peak_hwm\" ] && peak_hwm=\$h
        fi
        if [ -r \"/proc/\$pid/smaps_rollup\" ]; then
          p=0
          while read k v rest; do
            case \"\$k\" in
              Pss:) p=\"\$v\"; break ;;
            esac
          done < \"/proc/\$pid/smaps_rollup\"
          [ \"\${p:-0}\" -gt \"\$peak_pss\" ] && peak_pss=\$p
        fi
      } 2>/dev/null || true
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
    "err_file": err_path,
    "bitcos": -1, "varpool": -1, "bitcos_unpack": -1,
    "ready_rss_mb": None, "cache_mb": None,
    "prefill_tokens": 0, "prefill_ms": 0, "read_tps": 0.0, "prefill_expert_loads": 0,
    "generated": 0, "decode_ms": 0, "answer_tps": 0.0, "mtp_acc": "NA",
    "decode_steps": 0, "hits": 0, "misses": 0, "decode_misses": 0, "misses_per_step": 0.0,
    "logits_sha": "MISSING",
    "peak_rss_mb": None, "peak_hwm_mb": None, "peak_pss_mb": None,
    "temp_before_c": "NA", "temp_after_c": "NA", "rc": -1,
    "diag_prefill": {}, "diag_decode": {},
}
m = re.search(
    r"VK_ENGINE_READY[^\n]*?cache_mb=(\d+)\s+rss_mb=(\d+)[^\n]*?bitcos=(\d+)\s+bitcos_varpool=(\d+)(?:\s+bitcos_unpack=(\d+))?",
    txt,
)
if m:
    rec["cache_mb"] = int(m.group(1))
    rec["ready_rss_mb"] = int(m.group(2))
    rec["bitcos"] = int(m.group(3))
    rec["varpool"] = int(m.group(4))
    rec["bitcos_unpack"] = int(m.group(5)) if m.group(5) is not None else 0
m = re.search(
    r"VK_CHAT_PROFILE[^\n]*?prefill_tokens=(\d+)[^\n]*?prefill_ms=(\d+)\s+prefill_tps=([0-9.]+)(?:[^\n]*?prefill_expert_loads=(\d+))?",
    txt,
)
if m:
    rec["prefill_tokens"], rec["prefill_ms"] = int(m.group(1)), int(m.group(2))
    rec["read_tps"] = float(m.group(3))
    rec["prefill_expert_loads"] = int(m.group(4)) if m.group(4) is not None else 0
m = re.search(
    r"VK_CHAT_DONE\s+generated=(\d+)\s+decode_ms=(\d+)\s+\(([0-9.]+)\s+tok/s\)\s+mtp_acc=(\d+)/(\d+)\s+hits=(\d+)\s+misses=(\d+)\s+logits_sha=([0-9a-fA-F]+)",
    txt,
)
if m:
    rec["generated"] = int(m.group(1))
    rec["decode_ms"] = int(m.group(2))
    rec["answer_tps"] = float(m.group(3))
    mtp_acc_n, mtp_draft_n = int(m.group(4)), int(m.group(5))
    rec["mtp_acc"] = f"{mtp_acc_n}/{mtp_draft_n}"
    rec["decode_steps"] = mtp_draft_n if mtp_draft_n > 0 else rec["generated"]
    rec["hits"] = int(m.group(6))
    rec["misses"] = int(m.group(7))
    rec["decode_misses"] = max(0, rec["misses"] - rec["prefill_expert_loads"])
    rec["misses_per_step"] = round(rec["decode_misses"] / rec["decode_steps"], 2) if rec["decode_steps"] > 0 else 0.0
    rec["logits_sha"] = m.group(8).lower()
for dm in re.finditer(r"VK_MISS_DIAG\s+phase=(\w+)([^\n]*)", txt):
    phase = dm.group(1)
    kv = {}
    for k, v in re.findall(r"([a-z0-9_]+)=([0-9.]+)", dm.group(2)):
        kv[k] = float(v) if "." in v else int(v)
    if phase == "prefill":
        rec["diag_prefill"] = kv
    elif phase == "decode":
        rec["diag_decode"] = kv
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
    f"BITCOS_RUN  {label:35s} bc={rec['bitcos']}/vp={rec['varpool']}/unp={rec['bitcos_unpack']} "
    f"read={rec['read_tps']:6.2f} ({rec['prefill_tokens']}t) "
    f"ans={rec['answer_tps']:6.2f} ({rec['generated']}t mtp={rec['mtp_acc']}) "
    f"ready_rss={rec['ready_rss_mb']}MB max_rss={rec['peak_rss_mb']}MB cache_mb={rec['cache_mb']} "
    f"miss/step={rec['misses_per_step']:.2f} "
    f"temp={rec['temp_before_c']}->{rec['temp_after_c']}C sha={rec['logits_sha']} rc={rec['rc']}"
)
dd = rec["diag_decode"]
dp = rec["diag_prefill"]
if dd or dp:
    print(
        f"BITCOS_DIAG {label:35s} "
        f"dec[io={dd.get('io_per_load_ms', 0.0):.3f} dec={dd.get('decode_per_load_ms', 0.0):.3f} "
        f"stg={dd.get('stage_per_load_ms', 0.0):.3f} blk/m={dd.get('block_per_miss_ms', 0.0):.3f}ms "
        f"tot_blk={dd.get('demand_block_ms', 0.0):.1f}ms bgw={dd.get('bg_wait_ms', 0.0):.1f}ms "
        f"pf={dd.get('pf_landed', 0)}/{dd.get('pf_late', 0)}/{dd.get('pf_skipped_busy', 0)}/{dd.get('pf_hits', 0)}] "
        f"pre[io={dp.get('io_per_load_ms', 0.0):.3f} dec={dp.get('decode_per_load_ms', 0.0):.3f} "
        f"stg={dp.get('stage_per_load_ms', 0.0):.3f} blk/m={dp.get('block_per_miss_ms', 0.0):.3f}ms "
        f"tot_blk={dp.get('demand_block_ms', 0.0):.1f}ms]"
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
    # Mirrored 3-arm interleaving (ABC / CBA): every arm has mean position 2.0 across paired rounds.
    if [ $((r % 2)) -eq 1 ]; then
      cool_wait "${suite}_${workload}_r${r}_std"
      run_arm "$suite" "$workload" "$r" std "$mdir" "$std_pack" "$prompt_dev" "$effort" "$max_tok" "$max_ctx"
      cool_wait "${suite}_${workload}_r${r}_bitcos_unpack"
      run_arm "$suite" "$workload" "$r" bitcos_unpack "$mdir" "$bc_pack" "$prompt_dev" "$effort" "$max_tok" "$max_ctx"
      cool_wait "${suite}_${workload}_r${r}_bitcos_fast"
      run_arm "$suite" "$workload" "$r" bitcos_fast "$mdir" "$bc_pack" "$prompt_dev" "$effort" "$max_tok" "$max_ctx"
    else
      cool_wait "${suite}_${workload}_r${r}_bitcos_fast"
      run_arm "$suite" "$workload" "$r" bitcos_fast "$mdir" "$bc_pack" "$prompt_dev" "$effort" "$max_tok" "$max_ctx"
      cool_wait "${suite}_${workload}_r${r}_bitcos_unpack"
      run_arm "$suite" "$workload" "$r" bitcos_unpack "$mdir" "$bc_pack" "$prompt_dev" "$effort" "$max_tok" "$max_ctx"
      cool_wait "${suite}_${workload}_r${r}_std"
      run_arm "$suite" "$workload" "$r" std "$mdir" "$std_pack" "$prompt_dev" "$effort" "$max_tok" "$max_ctx"
    fi
    r=$((r + 1))
  done
}

echo "=== Sinkguard 3-arm diagnostic benchmark: std vs bitcos_unpack (R2) vs bitcos_fast (R3) (ROUNDS=$ROUNDS, GPU_PREFILL_BATCH=$GPU_PREFILL_BATCH, CACHE_MB=$CACHE_MB) ==="
run_suite_workload sg short_chat "$MODEL_DIR" "$SG_STD" "$SG_BC" "$PHONE_DIR/prompt_short.json" off  "$MAX_TOK_SHORT" "$CTX_SHORT" "$ROUNDS"
run_suite_workload sg think_high "$MODEL_DIR" "$SG_STD" "$SG_BC" "$PHONE_DIR/prompt_think.json" high "$MAX_TOK_THINK" "$CTX_THINK" "$ROUNDS"
run_suite_workload sg doc_4k     "$MODEL_DIR" "$SG_STD" "$SG_BC" "$PHONE_DIR/prompt_doc4k.json" off  "$MAX_TOK_DOC4K" "$CTX_DOC4K" "$ROUNDS"

if [ -n "$TWINPLANE_STD" ] && [ -n "$TWINPLANE_BC" ]; then
  echo "=== Optional Twinplane 3-arm benchmark (1 round) ==="
  run_suite_workload tp short_chat "$TWINPLANE_MODEL_DIR" "$TWINPLANE_STD" "$TWINPLANE_BC" "$PHONE_DIR/prompt_short.json" off "$MAX_TOK_SHORT" "$CTX_SHORT" 1
  run_suite_workload tp doc_4k     "$TWINPLANE_MODEL_DIR" "$TWINPLANE_STD" "$TWINPLANE_BC" "$PHONE_DIR/prompt_doc4k.json" off "$MAX_TOK_DOC4K" "$CTX_DOC4K" 1
fi

if [ "$RUN_MICROBENCH" = "1" ] && [ -x "$ROOT/.native/bitcos-bench" ]; then
  echo "=== Optional kernel microbenchmark (bitcos-bench) ==="
  "${ADB_CMD[@]}" push "$ROOT/.native/bitcos-bench" "$PHONE_DIR/bitcos-bench" >/dev/null
  "${ADB_CMD[@]}" shell "chmod 755 '$PHONE_DIR/bitcos-bench' && '$PHONE_DIR/bitcos-bench'" | tee "$OUT_DIR/bitcos-bench.txt"
fi

echo "=== Summary & Gate Verification (LOGITS_SHA identical + bitcos_fast read/answer >= ${GATE_RATIO}x) ==="
echo "=== Kept .err profiles in: $OUT_DIR ==="
python3 - "$OUT_DIR/results.jsonl" "$GATE_RATIO" <<'PYEOF'
import json, statistics, sys
from collections import defaultdict

rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8") if line.strip()]
gate_ratio = float(sys.argv[2])

groups = defaultdict(lambda: {"std": [], "bitcos_unpack": [], "bitcos_fast": []})
for r in rows:
    if r["arm"] in groups[(r["suite"], r["workload"])]:
        groups[(r["suite"], r["workload"])][r["arm"]].append(r)

def _med(vals):
    v = [x for x in vals if x is not None]
    return statistics.median(v) if v else 0.0

gate_ok = True
for (suite, wl), arms in sorted(groups.items()):
    std_list = arms["std"]
    r2_list = arms["bitcos_unpack"]
    r3_list = arms["bitcos_fast"]
    if not std_list or not r3_list:
        print(f"FAIL {suite}/{wl}: missing std or bitcos_fast arm data")
        gate_ok = False
        continue

    std_shas = {r["logits_sha"] for r in std_list}
    r2_shas = {r["logits_sha"] for r in r2_list}
    r3_shas = {r["logits_sha"] for r in r3_list}
    sha_ok = (len(std_shas) == 1 and std_shas == r3_shas and "missing" not in std_shas)
    r2_sha_ok = (not r2_list) or (r2_shas == std_shas and all(r["rc"] == 0 for r in r2_list))
    rc_ok = all(r["rc"] == 0 for r in std_list + r3_list)
    flag_ok = (
        all(r["bitcos"] == 0 and r["bitcos_unpack"] == 0 for r in std_list)
        and all(r["bitcos"] == 1 and r["varpool"] == 0 and r["bitcos_unpack"] == 2 for r in r3_list)
        and all(r["bitcos"] == 1 and r["varpool"] == 0 and r["bitcos_unpack"] == 1 for r in r2_list)
    )

    std_rd = _med(r["read_tps"] for r in std_list)
    r2_rd = _med(r["read_tps"] for r in r2_list)
    r3_rd = _med(r["read_tps"] for r in r3_list)
    r2_rd_ratio = (r2_rd / std_rd) if std_rd > 0 else 0.0
    r3_rd_ratio = (r3_rd / std_rd) if std_rd > 0 else 0.0

    std_ans = _med(r["answer_tps"] for r in std_list)
    r2_ans = _med(r["answer_tps"] for r in r2_list)
    r3_ans = _med(r["answer_tps"] for r in r3_list)
    r2_ans_ratio = (r2_ans / std_ans) if std_ans > 0 else 0.0
    r3_ans_ratio = (r3_ans / std_ans) if std_ans > 0 else 0.0

    for arm_name, lst, rd_r, ans_r in [
        ("std", std_list, 1.0, 1.0),
        ("bitcos_unpack", r2_list, r2_rd_ratio, r2_ans_ratio),
        ("bitcos_fast", r3_list, r3_rd_ratio, r3_ans_ratio),
    ]:
        if not lst:
            continue
        dd_io = _med(r["diag_decode"].get("io_per_load_ms", 0.0) for r in lst)
        dd_dec = _med(r["diag_decode"].get("decode_per_load_ms", 0.0) for r in lst)
        dd_stg = _med(r["diag_decode"].get("stage_per_load_ms", 0.0) for r in lst)
        dd_blk = _med(r["diag_decode"].get("block_per_miss_ms", 0.0) for r in lst)
        dd_tot_blk = _med(r["diag_decode"].get("demand_block_ms", 0.0) for r in lst)
        dd_bgw = _med(r["diag_decode"].get("bg_wait_ms", 0.0) for r in lst)
        dd_land = _med(r["diag_decode"].get("pf_landed", 0) for r in lst)
        dd_late = _med(r["diag_decode"].get("pf_late", 0) for r in lst)
        dd_skip = _med(r["diag_decode"].get("pf_skipped_busy", 0) for r in lst)
        dd_pfh = _med(r["diag_decode"].get("pf_hits", 0) for r in lst)
        dp_io = _med(r["diag_prefill"].get("io_per_load_ms", 0.0) for r in lst)
        dp_dec = _med(r["diag_prefill"].get("decode_per_load_ms", 0.0) for r in lst)
        dp_stg = _med(r["diag_prefill"].get("stage_per_load_ms", 0.0) for r in lst)
        dp_tot_blk = _med(r["diag_prefill"].get("demand_block_ms", 0.0) for r in lst)
        print(
            f"  {suite}/{wl:10s} [{arm_name:13s}] "
            f"read={_med(r['read_tps'] for r in lst):6.2f} ({rd_r:.4f}x) "
            f"ans={_med(r['answer_tps'] for r in lst):6.2f} ({ans_r:.4f}x) "
            f"ready_rss={_med(r['ready_rss_mb'] for r in lst):6.1f}MB "
            f"max_rss={_med(r['peak_rss_mb'] for r in lst):6.1f}MB "
            f"cache_mb={_med(r['cache_mb'] for r in lst):5.0f} "
            f"miss/step={_med(r['misses_per_step'] for r in lst):5.2f} "
            f"sha={','.join(sorted({r['logits_sha'] for r in lst}))}"
        )
        print(
            f"    diag dec[io={dd_io:.3f} dec={dd_dec:.3f} stg={dd_stg:.3f} blk/m={dd_blk:.3f}ms "
            f"tot_blk={dd_tot_blk:.1f}ms bgw={dd_bgw:.1f}ms "
            f"pf(land/late/skip/hit)={dd_land:.0f}/{dd_late:.0f}/{dd_skip:.0f}/{dd_pfh:.0f}] "
            f"pre[io={dp_io:.3f} dec={dp_dec:.3f} stg={dp_stg:.3f}ms tot_blk={dp_tot_blk:.1f}ms]"
        )

    ans_ok = r3_ans_ratio >= gate_ratio
    rd_ok = r3_rd_ratio >= gate_ratio
    ok = sha_ok and r2_sha_ok and rc_ok and flag_ok and ans_ok and rd_ok
    if not ok:
        gate_ok = False

    print(
        f"BITCOS_GATE {suite}/{wl:10s} (bitcos_fast vs std): "
        f"read={r3_rd_ratio:.4f}x ans={r3_ans_ratio:.4f}x "
        f"(R2 unpack: read={r2_rd_ratio:.4f}x ans={r2_ans_ratio:.4f}x) "
        f"sha={'MATCH(' + next(iter(std_shas)) + ')' if (sha_ok and r2_sha_ok) else 'MISMATCH'} "
        f"-> {'PASS' if ok else 'FAIL'}"
    )

sys.exit(0 if gate_ok else 1)
PYEOF
