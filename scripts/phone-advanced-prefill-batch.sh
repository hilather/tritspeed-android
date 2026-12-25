#!/usr/bin/env bash
# Section 4 Phone Check 1: Prefill batch A/B with the P953 ternary body (Finding 2).
#
# Measures prompt reading time at 512 / 2k / 4k tokens with GPU prefill batching OFF
# (today's app-forced TF_VK_PREFILL_MB=1) vs ON (TF_VK_PREFILL_MB unset + TF_VK_GPU_PREFILL_BATCH=1),
# plus TF_VK_LOGITS_SHA=1 over a full 2-turn chat with the P953 body.
#
# One line per measurement. Expected runtime: ~8-12 min on Galaxy S26 (well under 30 min).
# Safety: never reboots the phone; never touches other apps' data; stages only under /data/local/tmp.
#
# Usage:
#   MODEL_DIR=/data/local/tmp/qwen4-35b-a3b \
#   TS_PACK=/data/local/tmp/qwen4-35b-a3b/experts_ts.bin \
#   BODY_PACK=/data/local/tmp/qwen4-35b-a3b/body_ts.bin \
#   LORA_PATH=/data/local/tmp/qwen4-35b-a3b/lora_adapter.safetensors \
#     bash scripts/phone-advanced-prefill-batch.sh

set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
VK_OUT_DIR="${VK_OUT_DIR:-$ROOT/.native}"
PHONE_BIN_DIR="${PHONE_BIN_DIR:-/data/local/tmp/tf_adv_prefill_batch}"
MODEL_DIR="${MODEL_DIR:-/data/local/tmp/qwen4-35b-a3b}"
TS_PACK="${TS_PACK:-$MODEL_DIR/experts_ts.bin}"
BODY_PACK="${BODY_PACK:-$MODEL_DIR/body_ts.bin}"
LORA_PATH="${LORA_PATH:-}"
HERETIC_PACK="${HERETIC_PACK:-}"
COOLDOWN_S="${COOLDOWN_S:-20}"
SKIP_PUSH="${SKIP_PUSH:-0}"
RUN_STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-$ROOT/bench-adv-prefill-batch-$RUN_STAMP}"

ADB=(adb)
if [ -n "${ADB_SERIAL:-}" ]; then
  ADB=(adb -s "$ADB_SERIAL")
fi

mkdir -p "$OUT_DIR"
"${ADB[@]}" get-state >/dev/null
DEV_MODEL="$("${ADB[@]}" shell getprop ro.product.model | tr -d '\r')"
echo "# phone-advanced-prefill-batch device=${DEV_MODEL} model=${MODEL_DIR} out=${OUT_DIR}"

"${ADB[@]}" shell "mkdir -p '$PHONE_BIN_DIR'"
if [ "$SKIP_PUSH" != "1" ]; then
  for f in "$VK_OUT_DIR/fold8-vk-chat" "$VK_OUT_DIR/libtensorfold_vulkan.so"; do
    if [ ! -f "$f" ]; then
      echo "ERROR: missing $f (run sh scripts/build-native.sh first)" >&2
      exit 1
    fi
  done
  "${ADB[@]}" push "$VK_OUT_DIR/fold8-vk-chat" "$PHONE_BIN_DIR/fold8-vk-chat" >/dev/null
  "${ADB[@]}" push "$VK_OUT_DIR/libtensorfold_vulkan.so" "$PHONE_BIN_DIR/libtensorfold_vulkan.so" >/dev/null
  "${ADB[@]}" shell "chmod 755 '$PHONE_BIN_DIR/fold8-vk-chat'"
fi

# Auto-detect optional LoRA / Heretic files in MODEL_DIR if not passed explicitly.
if [ -z "$LORA_PATH" ]; then
  for cand in lora_adapter.safetensors adapter_model.safetensors lora.safetensors; do
    if "${ADB[@]}" shell "[ -f '$MODEL_DIR/$cand' ]" >/dev/null 2>&1; then
      LORA_PATH="$MODEL_DIR/$cand"
      break
    fi
  done
fi
if [ -z "$HERETIC_PACK" ]; then
  for cand in heretic_experts.tshe heretic_qwen4_nocol_experts_only.tshe; do
    if "${ADB[@]}" shell "[ -f '$MODEL_DIR/$cand' ]" >/dev/null 2>&1; then
      HERETIC_PACK="$MODEL_DIR/$cand"
      break
    fi
  done
fi

# Verify required files exist on device.
for req in "$TS_PACK" "$BODY_PACK"; do
  if ! "${ADB[@]}" shell "[ -f '$req' ]" >/dev/null 2>&1; then
    echo "ERROR: required file missing on device: $req" >&2
    exit 1
  fi
done

# Generate deterministic 512 / 2k / 4k prompt JSONs and a 2-turn full chat JSON.
python3 - "$OUT_DIR" <<'PY'
import json, os, sys

out_dir = sys.argv[1]
paragraphs = [
    "Section {n}: Vulkan compute pipelines on mobile GPUs benefit from amortizing weight bandwidth across batched prompt tokens while keeping subgroup reductions deterministic and cache footprints inside the device L2 hierarchy.",
    "Notes {n}: Sparse mixture-of-experts layers route each token to eight of two hundred fifty-six specialists, so reading tokens in 512-token chunks allows each active expert to load once from flash storage per layer.",
    "Checks {n}: Bit-exact verification hashes both prompt-end logits and every decode step logits buffer with SHA-256 to prove that batched reading kernels match the reference path without altering a single answer token.",
    "Thermal {n}: Sustaining high throughput on passively cooled smartphones requires balancing peak prompt reading speed against memory pressure, slab fragmentation, and thermal headroom limits across long conversations.",
]

def build_prompt(target_words: int, question: str) -> str:
    parts = []
    words = 0
    idx = 1
    while words < target_words:
        p = paragraphs[(idx - 1) % len(paragraphs)].format(n=idx)
        parts.append(p)
        words += len(p.split())
        idx += 1
    return "\n\n".join(parts) + "\n\nQuestion: " + question

cases = [
    ("p512", 340, "List the two main benefits of chunked prompt reading in one sentence."),
    ("p2k", 1420, "Summarize the relationship between chunk size, flash reads, and bit-exact verification."),
    ("p4k", 2850, "Give a concise three-point summary of the engineering notes above."),
]

for name, wcount, q in cases:
    msgs = [
        {"role": "system", "content": "You are a concise, accurate assistant."},
        {"role": "user", "content": build_prompt(wcount, q)},
    ]
    with open(os.path.join(out_dir, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(msgs, f)

# Full 2-turn chat messages for LOGITS_SHA end-to-end check with P953 body.
turn1 = [
    {"role": "system", "content": "You are a concise, accurate assistant."},
    {"role": "user", "content": build_prompt(340, "Explain why batched prefill helps ternary dense bodies in two sentences.")},
]
turn2 = turn1 + [
    {"role": "assistant", "content": "Batched prefill reuses each ternary dense body weight across many prompt tokens per memory read, reducing memory bandwidth pressure while preserving bit-exact output logits."},
    {"role": "user", "content": "Now give one concrete check to confirm the batched path has zero numerical drift."},
]
with open(os.path.join(out_dir, "chat_t1.json"), "w", encoding="utf-8") as f:
    json.dump(turn1, f)
with open(os.path.join(out_dir, "chat_t2.json"), "w", encoding="utf-8") as f:
    json.dump(turn2, f)
PY

for jf in p512.json p2k.json p4k.json chat_t1.json chat_t2.json; do
  "${ADB[@]}" push "$OUT_DIR/$jf" "$PHONE_BIN_DIR/$jf" >/dev/null
done

run_case() {
  local arm="$1"
  local case_name="$2"
  local max_tok="$3"
  local msg1="$4"
  local msg2="${5:-}"
  local log_file="$OUT_DIR/${arm}_${case_name}.log"
  local heat_file="$PHONE_BIN_DIR/heat_${arm}_${case_name}_${RUN_STAMP}.bin"

  local env_str="LD_LIBRARY_PATH='$PHONE_BIN_DIR' TF_VK_TS_PACK='$TS_PACK' TF_VK_TERNARY_BODY='$BODY_PACK' TF_VK_PREFILL_CHUNK=512 TF_VK_PREFILL_MOE_MB=1 TF_VK_GDN_CHUNK=16 TF_VK_PF_AUTO=1 TF_VK_CACHE_SAFE_CLAMP=1 TF_VK_MAX_CTX=8192 TF_VK_CHAT_MAX_TOKENS=$max_tok TF_VK_REASONING_EFFORT=off TF_VK_LOGITS_SHA=1 TF_VK_HEAT_FILE='$heat_file'"
  if [ -n "$LORA_PATH" ]; then
    env_str="$env_str TF_VK_LORA='$LORA_PATH'"
  fi
  if [ -n "$HERETIC_PACK" ]; then
    env_str="$env_str TF_VK_HERETIC_EDIT='$HERETIC_PACK' TF_VK_HERETIC_EXPERTS_ONLY=1"
  fi
  if [ "$arm" = "batch_off" ]; then
    # Matches current app-forced TF_VK_PREFILL_MB=1 which disables PR 60's body_mb_default.
    env_str="$env_str TF_VK_PREFILL_MB=1 TF_VK_GPU_PREFILL_BATCH=0"
  else
    # PR 60 intended default: TF_VK_PREFILL_MB unset and GPU prefill batching active.
    env_str="$env_str TF_VK_GPU_PREFILL_BATCH=1"
  fi

  local cmd="$env_str '$PHONE_BIN_DIR/fold8-vk-chat' '$MODEL_DIR' \"\$(cat '$PHONE_BIN_DIR/$msg1')\""
  if [ -n "$msg2" ]; then
    cmd="$cmd \"\$(cat '$PHONE_BIN_DIR/$msg2')\""
  fi

  "${ADB[@]}" shell "$cmd" >"$log_file" 2>&1 || true

  # Emit exactly one structured line per measurement.
  python3 - "$arm" "$case_name" "$log_file" <<'PY'
import re, sys
arm, case_name, path = sys.argv[1], sys.argv[2], sys.argv[3]
txt = open(path, encoding="utf-8", errors="replace").read()
profs = re.findall(r"VK_CHAT_PROFILE load_ms=(\d+) prefill_tokens=(\d+) prefix_reused=(\d+) prefill_ms=(\d+) prefill_tps=([0-9.]+)", txt)
dones = re.findall(r"VK_CHAT_DONE generated=(\d+) decode_ms=(\d+) \(([0-9.]+) tok/s\).*?logits_sha=([0-9a-f]+)", txt)
if not profs or not dones:
    print(f"arm={arm}\tcase={case_name}\tstatus=ERROR\tlog={path}")
    sys.exit(0)
for idx, (p, d) in enumerate(zip(profs, dones), 1):
    turn_tag = case_name if len(profs) == 1 else f"{case_name}_t{idx}"
    print(f"arm={arm}\tcase={turn_tag}\tprefill_tok={p[1]}\tprefill_ms={p[3]}\tprefill_tps={p[4]}\tgen_tok={d[0]}\tdecode_tps={d[2]}\tlogits_sha={d[3]}")
PY
}

echo "arm	case	prefill_tok	prefill_ms	prefill_tps	gen_tok	decode_tps	logits_sha"
RESULTS_TSV="$OUT_DIR/summary.tsv"
: > "$RESULTS_TSV"

for arm in batch_off batch_on; do
  run_case "$arm" p512 16 p512.json | tee -a "$RESULTS_TSV"
  sleep "$COOLDOWN_S"
  run_case "$arm" p2k 16 p2k.json | tee -a "$RESULTS_TSV"
  sleep "$COOLDOWN_S"
  run_case "$arm" p4k 16 p4k.json | tee -a "$RESULTS_TSV"
  sleep "$COOLDOWN_S"
  run_case "$arm" full_chat 64 chat_t1.json chat_t2.json | tee -a "$RESULTS_TSV"
  sleep "$COOLDOWN_S"
done

# Compare LOGITS_SHA across arms and report speedup.
python3 - "$RESULTS_TSV" <<'PY'
import sys
rows = {}
for line in open(sys.argv[1], encoding="utf-8"):
    parts = dict(kv.split("=", 1) for kv in line.strip().split("\t") if "=" in kv)
    if "arm" in parts and "case" in parts:
        rows[(parts["arm"], parts["case"])] = parts

cases = sorted({c for _, c in rows})
all_sha_match = True
for c in cases:
    off = rows.get(("batch_off", c))
    on = rows.get(("batch_on", c))
    if not off or not on or off.get("status") == "ERROR" or on.get("status") == "ERROR":
        print(f"compare\tcase={c}\tverdict=ERROR")
        all_sha_match = False
        continue
    sha_ok = (off["logits_sha"] == on["logits_sha"])
    if not sha_ok:
        all_sha_match = False
    off_ms = float(off["prefill_ms"])
    on_ms = float(on["prefill_ms"])
    speedup = (off_ms / on_ms) if on_ms > 0 else 0.0
    print(f"compare\tcase={c}\toff_ms={off['prefill_ms']}\ton_ms={on['prefill_ms']}\tspeedup={speedup:.2f}x\tsha_match={sha_ok}\toff_sha={off['logits_sha']}\ton_sha={on['logits_sha']}")

print(f"verdict\tprefill_batch_ab={'PASS_BITEXACT' if all_sha_match else 'CHECK_DIFF'}")
PY
