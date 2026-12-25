#!/usr/bin/env bash
# Section 4 Phone Check 3: Attention adapter parity check (Finding 1).
#
# Confirms that with the attention adapter file present in the app's model folder
# (loaded automatically by default in Finding 1), the app's TF_VK_LOGITS_SHA matches
# a manual adb `fold8-vk-chat` run with `TF_VK_LORA` set by hand on the exact same
# prompt and token budget.
#
# One line per measurement. Expected runtime: ~3-5 min on Galaxy S26 (well under 30 min).
# Safety: never reboots the phone; never touches other apps' data.
#
# Usage:
#   MODEL_DIR=/sdcard/Android/data/io.hilather.tritspeed/files/Qwen4-35B-A3B-Heretic-NVFP4 \
#   TS_PACK=$MODEL_DIR/experts_ts.bin \
#   BODY_PACK=$MODEL_DIR/body_ts.bin \
#   LORA_PATH=$MODEL_DIR/lora_adapter.safetensors \
#   CONNECT_KEY=<key-from-settings-server-mode> \
#     bash scripts/phone-advanced-adapter.sh

set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
APP_PKG="${APP_PKG:-io.hilather.tritspeed}"
CONNECT_PORT="${CONNECT_PORT:-8765}"
CONNECT_KEY="${CONNECT_KEY:-}"
VK_OUT_DIR="${VK_OUT_DIR:-$ROOT/.native}"
PHONE_BIN_DIR="${PHONE_BIN_DIR:-/data/local/tmp/tf_adv_adapter}"
MODEL_DIR="${MODEL_DIR:-/data/local/tmp/qwen4-35b-a3b}"
TS_PACK="${TS_PACK:-$MODEL_DIR/experts_ts.bin}"
BODY_PACK="${BODY_PACK:-$MODEL_DIR/body_ts.bin}"
LORA_PATH="${LORA_PATH:-$MODEL_DIR/lora_adapter.safetensors}"
HERETIC_PACK="${HERETIC_PACK:-}"
MAX_TOKENS="${MAX_TOKENS:-64}"
PROMPT_TEXT="${PROMPT_TEXT:-Explain in two concise sentences why Helsinki is the capital of Finland.}"
SKIP_PUSH="${SKIP_PUSH:-0}"
RUN_STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-$ROOT/bench-adv-adapter-$RUN_STAMP}"

ADB=(adb)
if [ -n "${ADB_SERIAL:-}" ]; then
  ADB=(adb -s "$ADB_SERIAL")
fi

mkdir -p "$OUT_DIR"
"${ADB[@]}" get-state >/dev/null
DEV_MODEL="$("${ADB[@]}" shell getprop ro.product.model | tr -d '\r')"
echo "# phone-advanced-adapter device=${DEV_MODEL} lora=${LORA_PATH} max_tokens=${MAX_TOKENS} out=${OUT_DIR}"

# Stage native CLI binary under /data/local/tmp (never touching other apps' data).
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

# Verify adapter file exists on device.
if ! "${ADB[@]}" shell "[ -f '$LORA_PATH' ]" >/dev/null 2>&1; then
  echo "ERROR: attention adapter file missing on device: $LORA_PATH" >&2
  exit 1
fi
if [ -z "$HERETIC_PACK" ]; then
  for cand in heretic_experts.tshe heretic_qwen4_nocol_experts_only.tshe; do
    if "${ADB[@]}" shell "[ -f '$MODEL_DIR/$cand' ]" >/dev/null 2>&1; then
      HERETIC_PACK="$MODEL_DIR/$cand"
      break
    fi
  done
fi

# Build exact same messages JSON used by ConnectServer and fold8-vk-chat.
python3 - "$OUT_DIR" "$PROMPT_TEXT" "$MAX_TOKENS" <<'PY'
import json, os, sys
out_dir, prompt, max_tok = sys.argv[1], sys.argv[2], int(sys.argv[3])
msgs = [{"role": "user", "content": prompt}]
with open(os.path.join(out_dir, "prompt.json"), "w", encoding="utf-8") as f:
    json.dump(msgs, f)
with open(os.path.join(out_dir, "connect_req.json"), "w", encoding="utf-8") as f:
    json.dump({
        "model": "qwen4-35b-a3b-heretic",
        "messages": msgs,
        "max_tokens": max_tok,
        "reasoning_effort": "off",
        "stream": False,
    }, f)
PY
"${ADB[@]}" push "$OUT_DIR/prompt.json" "$PHONE_BIN_DIR/prompt.json" >/dev/null

echo "arm	lora_active	gen_tok	decode_tps	logits_sha	text_sha"

# 1. Manual adb engine run with TF_VK_LORA set explicitly by hand.
ADB_ENV="LD_LIBRARY_PATH='$PHONE_BIN_DIR' TF_VK_TS_PACK='$TS_PACK' TF_VK_LORA='$LORA_PATH' TF_VK_PREFILL_CHUNK=512 TF_VK_PREFILL_MOE_MB=1 TF_VK_PREFILL_MB=1 TF_VK_GDN_CHUNK=16 TF_VK_PF_AUTO=1 TF_VK_CACHE_SAFE_CLAMP=1 TF_VK_MAX_CTX=4096 TF_VK_CHAT_MAX_TOKENS=$MAX_TOKENS TF_VK_REASONING_EFFORT=off TF_VK_LOGITS_SHA=1 TF_VK_DISABLE_PREFIX_REUSE=1 TF_VK_HEAT_FILE='$PHONE_BIN_DIR/heat_adb_${RUN_STAMP}.bin'"
if [ -n "$BODY_PACK" ] && "${ADB[@]}" shell "[ -f '$BODY_PACK' ]" >/dev/null 2>&1; then
  ADB_ENV="$ADB_ENV TF_VK_TERNARY_BODY='$BODY_PACK'"
fi
if [ -n "$HERETIC_PACK" ]; then
  ADB_ENV="$ADB_ENV TF_VK_HERETIC_EDIT='$HERETIC_PACK' TF_VK_HERETIC_EXPERTS_ONLY=1"
fi

"${ADB[@]}" shell "$ADB_ENV '$PHONE_BIN_DIR/fold8-vk-chat' '$MODEL_DIR' \"\$(cat '$PHONE_BIN_DIR/prompt.json')\"" \
  >"$OUT_DIR/adb_stdout.txt" 2>"$OUT_DIR/adb_stderr.log" || true

# 2. App run (with TF_VK_LORA loaded automatically by the app, TF_VK_LOGITS_SHA=1 enabled in Advanced).
"${ADB[@]}" logcat -c
if [ -n "$CONNECT_KEY" ]; then
  "${ADB[@]}" forward "tcp:${CONNECT_PORT}" "tcp:${CONNECT_PORT}" >/dev/null
  curl -fsS --max-time 300 "http://127.0.0.1:${CONNECT_PORT}/v1/chat/completions" \
    -H "Authorization: Bearer ${CONNECT_KEY}" \
    -H "Content-Type: application/json" \
    --data-binary "@$OUT_DIR/connect_req.json" >"$OUT_DIR/app_resp.json"
else
  echo "# Ensure TF_VK_LOGITS_SHA=1 and TF_VK_DISABLE_PREFIX_REUSE=1 are ON in Settings -> Advanced (Attention adapter at Default)," >&2
  echo "# start a fresh chat in $APP_PKG, send the exact prompt below, then press Enter once the reply finishes:" >&2
  echo "#   $PROMPT_TEXT" >&2
  read -r _
  : > "$OUT_DIR/app_resp.json"
fi
"${ADB[@]}" logcat -d -s tritspeed tritspeed-engine >"$OUT_DIR/app_logcat.log"

python3 - "$OUT_DIR" <<'PY'
import hashlib, json, os, re, sys

out_dir = sys.argv[1]
adb_err = open(os.path.join(out_dir, "adb_stderr.log"), encoding="utf-8", errors="replace").read()
adb_out = open(os.path.join(out_dir, "adb_stdout.txt"), encoding="utf-8", errors="replace").read().strip()
app_log = open(os.path.join(out_dir, "app_logcat.log"), encoding="utf-8", errors="replace").read()

adb_done = re.findall(r"VK_CHAT_DONE generated=(\d+) decode_ms=(\d+) \(([0-9.]+) tok/s\).*?logits_sha=([0-9a-f]+)", adb_err)
adb_lora = 1 if ("VK_LORA" in adb_err or "lora" in adb_err.lower()) else 0
adb_gen, adb_tps, adb_sha = (adb_done[-1][0], adb_done[-1][2], adb_done[-1][3]) if adb_done else ("0", "0.00", "none")
adb_txt_sha = hashlib.sha256(adb_out.encode("utf-8")).hexdigest()[:16] if adb_out else "none"
print(f"adb_manual_lora\t{adb_lora}\t{adb_gen}\t{adb_tps}\t{adb_sha}\t{adb_txt_sha}")

app_done = re.findall(r"VK_CHAT_DONE generated=(\d+) decode_ms=(\d+) \(([0-9.]+) tok/s\).*?logits_sha=([0-9a-f]+)", app_log)
app_lora = 1 if ("TF_VK_LORA=" in app_log or "VK_LORA" in app_log) else 0
app_gen, app_tps, app_sha = (app_done[-1][0], app_done[-1][2], app_done[-1][3]) if app_done else ("0", "0.00", "none")
app_txt = ""
resp_path = os.path.join(out_dir, "app_resp.json")
if os.path.isfile(resp_path) and os.path.getsize(resp_path) > 0:
    try:
        j = json.load(open(resp_path, encoding="utf-8"))
        app_txt = j["choices"][0]["message"]["content"].strip()
    except Exception:
        pass
app_txt_sha = hashlib.sha256(app_txt.encode("utf-8")).hexdigest()[:16] if app_txt else "interactive"
print(f"app_auto_lora\t{app_lora}\t{app_gen}\t{app_tps}\t{app_sha}\t{app_txt_sha}")

sha_match = (adb_sha != "none" and adb_sha == app_sha)
tok_match = (adb_gen != "0" and adb_gen == app_gen)
verdict = "PASS_MATCH" if (sha_match and tok_match and app_lora == 1) else "FAIL_MISMATCH"
print(f"verdict\tadapter_parity={verdict}\tsha_match={sha_match}\ttok_match={tok_match}\tadb_sha={adb_sha}\tapp_sha={app_sha}")
if verdict != "PASS_MATCH":
    sys.exit(1)
PY
