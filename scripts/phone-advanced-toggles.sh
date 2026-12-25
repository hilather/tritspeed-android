#!/usr/bin/env bash
# Section 4 Phone Check 2: Advanced toggles take effect WITHOUT an app restart.
#
# Verifies three OPEN-time Advanced rows (one Exact, one Diagnostic, one Changes-answers)
# take effect on the next message with the SAME app PID (no restart):
#   1. Exact OPEN-time:           TF_VK_CHAIN_LAYERS=2 (triggers reload via TF_VK_APP_LOAD_SIG)
#   2. Diagnostic OPEN-time:      TF_VK_CACHE_AUDIT=1  (triggers reload + prints VK_CACHE_AUDIT)
#   3. Answer-changing OPEN-time: TF_VK_LORA=__OFF__   (or TF_VK_QSA_COOP_ATTN=1; triggers reload
#                                 AND ensures baseline saved reading is NOT reused)
#
# Supports two modes:
#   MODE=app (default): drives the already-running tritspeed app via its local Connect API
#     (or interactive UI taps) while checking `pidof io.hilather.tritspeed` never changes,
#     reading `ADV_ENV_APPLIED` and `tritspeed-engine` log lines from logcat.
#   MODE=cli: runs a single headless multi-step check with `fold8-vk-chat` verifying
#     TF_VK_APP_LOAD_SIG and TF_VK_APP_STATE_SIG state refusal directly on device.
#
# One line per measurement. Expected runtime: ~5-8 min (well under 30 min).
# Safety: never reboots the phone; never restarts the app; never touches other apps' data.
#
# Usage (app mode, with Server mode enabled or local Connect key):
#   APP_PKG=io.hilather.tritspeed CONNECT_KEY=<key> bash scripts/phone-advanced-toggles.sh
# Usage (headless CLI verification of reload + state-sig refusal):
#   MODE=cli MODEL_DIR=/data/local/tmp/qwen4-35b-a3b TS_PACK=/data/local/tmp/qwen4-35b-a3b/experts_ts.bin \
#     bash scripts/phone-advanced-toggles.sh

set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
MODE="${MODE:-app}"
APP_PKG="${APP_PKG:-io.hilather.tritspeed}"
CONNECT_PORT="${CONNECT_PORT:-8765}"
CONNECT_KEY="${CONNECT_KEY:-}"
VK_OUT_DIR="${VK_OUT_DIR:-$ROOT/.native}"
PHONE_BIN_DIR="${PHONE_BIN_DIR:-/data/local/tmp/tf_adv_toggles}"
MODEL_DIR="${MODEL_DIR:-/data/local/tmp/qwen4-35b-a3b}"
TS_PACK="${TS_PACK:-$MODEL_DIR/experts_ts.bin}"
BODY_PACK="${BODY_PACK:-}"
SKIP_PUSH="${SKIP_PUSH:-0}"
RUN_STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-$ROOT/bench-adv-toggles-$RUN_STAMP}"

ADB=(adb)
if [ -n "${ADB_SERIAL:-}" ]; then
  ADB=(adb -s "$ADB_SERIAL")
fi

mkdir -p "$OUT_DIR"
"${ADB[@]}" get-state >/dev/null
DEV_MODEL="$("${ADB[@]}" shell getprop ro.product.model | tr -d '\r')"
echo "# phone-advanced-toggles mode=${MODE} device=${DEV_MODEL} out=${OUT_DIR}"

if [ "$MODE" = "cli" ]; then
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

  STATE_FILE="$PHONE_BIN_DIR/toggles_${RUN_STAMP}.tfs"
  MSG_JSON='[{"role":"user","content":"Name the capital of France in one word."}]'
  BASE_ENV="LD_LIBRARY_PATH='$PHONE_BIN_DIR' TF_VK_TS_PACK='$TS_PACK' TF_VK_PREFILL_CHUNK=512 TF_VK_PREFILL_MOE_MB=1 TF_VK_PREFILL_MB=1 TF_VK_GDN_CHUNK=16 TF_VK_PF_AUTO=1 TF_VK_CACHE_SAFE_CLAMP=1 TF_VK_MAX_CTX=4096 TF_VK_CHAT_MAX_TOKENS=16 TF_VK_REASONING_EFFORT=off TF_VK_LOGITS_SHA=1"
  if [ -n "$BODY_PACK" ]; then
    BASE_ENV="$BASE_ENV TF_VK_TERNARY_BODY='$BODY_PACK'"
  fi

  echo "step	env_override	open_sig	ans_sig	state_load_rc	cache_audit	logits_sha	verdict"

  # Step 1: Baseline + save state
  "${ADB[@]}" shell "$BASE_ENV TF_VK_STATE_SAVE='$STATE_FILE' '$PHONE_BIN_DIR/fold8-vk-chat' '$MODEL_DIR' '$MSG_JSON'" >"$OUT_DIR/cli_base.log" 2>&1 || true
  python3 - "$OUT_DIR/cli_base.log" <<'PY'
import re, sys
txt = open(sys.argv[1], errors="replace").read()
sha = (re.findall(r"logits_sha=([0-9a-f]+)", txt) or ["none"])[-1]
saved = (re.findall(r"VK_CLI_STATE_SAVE rc=(-?\d+)", txt) or ["-99"])[-1]
ok = int(saved) > 0 and sha != "none"
print(f"baseline_save\tnone\tdefault\tdefault\tsave={saved}\t0\t{sha}\t{'PASS' if ok else 'FAIL'}")
PY

  # Step 2: Diagnostic OPEN-time (TF_VK_CACHE_AUDIT=1) with distinct TF_VK_APP_LOAD_SIG
  "${ADB[@]}" shell "$BASE_ENV TF_VK_CACHE_AUDIT=1 TF_VK_APP_LOAD_SIG=diag000000000001 '$PHONE_BIN_DIR/fold8-vk-chat' '$MODEL_DIR' '$MSG_JSON'" >"$OUT_DIR/cli_diag.log" 2>&1 || true
  python3 - "$OUT_DIR/cli_diag.log" <<'PY'
import re, sys
txt = open(sys.argv[1], errors="replace").read()
sha = (re.findall(r"logits_sha=([0-9a-f]+)", txt) or ["none"])[-1]
audit = 1 if ("VK_CACHE_AUDIT" in txt or "CACHE_AUDIT" in txt) else 0
print(f"diag_open\tTF_VK_CACHE_AUDIT=1\tdiag000000000001\tdefault\tn/a\t{audit}\t{sha}\t{'PASS' if audit else 'FAIL'}")
PY

  # Step 3: Answer-changing OPEN-time with distinct TF_VK_APP_STATE_SIG -> saved state MUST be refused (-3)
  "${ADB[@]}" shell "$BASE_ENV TF_VK_QSA_COOP_ATTN=1 TF_VK_APP_LOAD_SIG=ans0000000000002 TF_VK_APP_STATE_SIG=ans0000000000002 TF_VK_STATE_LOAD='$STATE_FILE' '$PHONE_BIN_DIR/fold8-vk-chat' '$MODEL_DIR' '$MSG_JSON'" >"$OUT_DIR/cli_ans.log" 2>&1 || true
  python3 - "$OUT_DIR/cli_ans.log" <<'PY'
import re, sys
txt = open(sys.argv[1], errors="replace").read()
sha = (re.findall(r"logits_sha=([0-9a-f]+)", txt) or ["none"])[-1]
st = (re.findall(r"VK_CLI_STATE_LOAD_STATUS (-?\d+)", txt) or ["0"])[-1]
refused = (st == "-3")
print(f"ans_state_refuse\tTF_VK_QSA_COOP_ATTN=1\tans0000000000002\tans0000000000002\tstatus={st}\t0\t{sha}\t{'PASS' if refused else 'FAIL'}")
PY
  exit 0
fi

# ---------------------------------------------------------------------------
# MODE=app: verify live toggles in the running app without any app restart.
# ---------------------------------------------------------------------------
PID0="$("${ADB[@]}" shell pidof "$APP_PKG" | tr -d '\r' | awk '{print $1}')"
if [ -z "$PID0" ]; then
  echo "ERROR: $APP_PKG is not running. Open the app first (this script never restarts or reboots)." >&2
  exit 1
fi
echo "# app_pid_start=${PID0}"

send_turn_or_wait() {
  local label="$1"
  local prompt="$2"
  local out_log="$OUT_DIR/app_${label}.log"

  "${ADB[@]}" logcat -c
  if [ -n "$CONNECT_KEY" ]; then
    "${ADB[@]}" forward "tcp:${CONNECT_PORT}" "tcp:${CONNECT_PORT}" >/dev/null
    local payload
    payload="$(python3 - "$prompt" <<'PY'
import json, sys
print(json.dumps({
    "model": "qwen4-35b-a3b-heretic",
    "messages": [{"role": "user", "content": sys.argv[1]}],
    "max_tokens": 24,
    "reasoning_effort": "off",
    "stream": False,
}))
PY
)"
    curl -fsS --max-time 300 "http://127.0.0.1:${CONNECT_PORT}/v1/chat/completions" \
      -H "Authorization: Bearer ${CONNECT_KEY}" \
      -H "Content-Type: application/json" \
      -d "$payload" >"$OUT_DIR/resp_${label}.json"
  else
    echo "# ACTION REQUIRED [$label]: send a message in $APP_PKG now, then press Enter once the reply finishes..." >&2
    read -r _
  fi

  "${ADB[@]}" logcat -d -s tritspeed tritspeed-engine >"$out_log"
  local pid_now
  pid_now="$("${ADB[@]}" shell pidof "$APP_PKG" | tr -d '\r' | awk '{print $1}')"

  python3 - "$label" "$PID0" "$pid_now" "$out_log" <<'PY'
import re, sys
label, pid0, pid_now, path = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
txt = open(path, encoding="utf-8", errors="replace").read()
same_pid = (pid0 == pid_now and pid_now != "")
adv_lines = re.findall(r"ADV_ENV_APPLIED.*", txt)
adv = adv_lines[-1] if adv_lines else "none"
open_sig = (re.findall(r"open_sig=([a-z0-9]+)", adv) or ["default"])[-1]
ans_sig = (re.findall(r"ans_sig=([a-z0-9]+)", adv) or ["default"])[-1]
reload_flag = "1" if "reload=1" in adv else "0"
prof = re.findall(r"VK_CHAT_PROFILE load_ms=(\d+) prefill_tokens=(\d+) prefix_reused=(\d+)", txt)
load_ms, pf_tok, reused = prof[-1] if prof else ("0", "0", "0")
sha = (re.findall(r"logits_sha=([0-9a-f]+)", txt) or ["none"])[-1]
audit = "1" if ("VK_CACHE_AUDIT" in txt or "CACHE_AUDIT" in txt) else "0"
state_loaded = "1" if "VK_STATE_LOADED" in txt else "0"
print(f"step={label}\tsame_pid={same_pid}\tpid={pid_now}\topen_sig={open_sig}\tans_sig={ans_sig}\treload={reload_flag}\tload_ms={load_ms}\tprefill_tok={pf_tok}\treused={reused}\tstate_loaded={state_loaded}\tcache_audit={audit}\tlogits_sha={sha}")
PY
}

echo "step	same_pid	pid	open_sig	ans_sig	reload	load_ms	prefill_tok	reused	state_loaded	cache_audit	logits_sha"
echo "# Step 1/4: Baseline (Advanced at defaults; turn on TF_VK_LOGITS_SHA=1 in Diagnostics if you also want SHA logging)" >&2
send_turn_or_wait "01_baseline" "Name the capital of Finland in one word."

echo "# Step 2/4: In Settings -> Advanced (WITHOUT restarting app), set Exact OPEN-time TF_VK_CHAIN_LAYERS=2 -> Save changes, then press Enter." >&2
read -r _
send_turn_or_wait "02_exact_open" "Name the capital of Sweden in one word."

echo "# Step 3/4: In Settings -> Advanced (WITHOUT restarting app), set Diagnostic OPEN-time TF_VK_CACHE_AUDIT=1 -> Save changes, then press Enter." >&2
read -r _
send_turn_or_wait "03_diag_open" "Name the capital of Norway in one word."

echo "# Step 4/4: In Settings -> Advanced (WITHOUT restarting app), set Answer-changing OPEN-time TF_VK_QSA_COOP_ATTN=1 (or Attention adapter = Off) -> Save changes, then press Enter." >&2
read -r _
send_turn_or_wait "04_ans_open" "Name the capital of Denmark in one word."
