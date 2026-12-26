#!/usr/bin/env bash
# Phone verification for default-on P953 ternary body loading across Twinplane and Sinkguard.
#
# Installs NOTHING itself (no adb install, no build, no downloads).
# For each pack (twinplane, sinkguard):
#   1. Launches the app's debug engine-test entry point (`ChatActivity --ez tf_engine_test true`)
#      with NO pack/body/LoRA/router/edit env overrides.
#   2. Confirms the `TF_PACK` log line reports body, LoRA, and edit or router as expected,
#      and confirms the `TF_CACHE` startup line reports declared/granted slots and reason.
#   3. Captures `LOGITS_SHA` on the fixed greedy prompt from the app run (and for Sinkguard,
#      runs warm turn 2 without reloading the engine to report `granted_slots`, misses, and tok/s).
#   4. Runs the exact same fixed greedy prompt via `fold8-vk-chat` with explicit env vars
#      and verifies `LOGITS_SHA` and token count match bit-for-bit.
#
# Expected runtime: ~5-10 min for both packs (< 15 min on Galaxy S26).
# Safety: never installs APKs, never reboots the phone, never touches other apps' data.
#
# Usage:
#   bash scripts/phone-app-ternary-body.sh
# Optional overrides:
#   APP_PKG=io.hilather.tritspeed \
#   APP_FILES_ROOT=/sdcard/Android/data/io.hilather.tritspeed/files \
#   TWINPLANE_DIR=$APP_FILES_ROOT/Qwen4-35B-A3B-Heretic-NVFP4 \
#   SINKGUARD_DIR=$TWINPLANE_DIR \
#   TWINPLANE_PACK=experts_ts.bin \
#   SINKGUARD_PACK=experts_sg.bin \
#   SINKGUARD_LORA=lora_sg.safetensors \
#   SINKGUARD_ROUTER=router_sg.safetensors \
#   PHONE_CLI=/data/local/tmp/fold8-vk-chat \
#   PACKS="twinplane sinkguard" MAX_TOKENS=32 COOLDOWN_S=15 \
#     bash scripts/phone-app-ternary-body.sh

set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
APP_PKG="${APP_PKG:-io.hilather.tritspeed}"
APP_ACTIVITY="${APP_ACTIVITY:-com.thinkoff.tensorfold.ChatActivity}"
APP_FILES_ROOT="${APP_FILES_ROOT:-/sdcard/Android/data/${APP_PKG}/files}"
TWINPLANE_DIR="${TWINPLANE_DIR:-$APP_FILES_ROOT/Qwen4-35B-A3B-Heretic-NVFP4}"
SINKGUARD_DIR="${SINKGUARD_DIR:-$TWINPLANE_DIR}"
TWINPLANE_PACK="${TWINPLANE_PACK:-experts_ts.bin}"
SINKGUARD_PACK="${SINKGUARD_PACK:-experts_sg.bin}"
TWINPLANE_LORA="${TWINPLANE_LORA:-lora_tw_r1.safetensors}"
TWINPLANE_HERETIC="${TWINPLANE_HERETIC:-heretic_experts.tshe}"
SINKGUARD_LORA="${SINKGUARD_LORA:-lora_sg.safetensors}"
SINKGUARD_ROUTER="${SINKGUARD_ROUTER:-router_sg.safetensors}"
BODY_FILE="${BODY_FILE:-body_ts.bin}"
PACKS="${PACKS:-twinplane sinkguard}"
MAX_TOKENS="${MAX_TOKENS:-32}"
COOLDOWN_S="${COOLDOWN_S:-15}"
TIMEOUT_S="${TIMEOUT_S:-360}"
PROMPT_TEXT="${PROMPT_TEXT:-Explain in two concise sentences why Helsinki is the capital of Finland.}"
WARM_TURN2_SINKGUARD="${WARM_TURN2_SINKGUARD:-1}"
WARM_PROMPT_TEXT="${WARM_PROMPT_TEXT:-Explain in two concise sentences why Tokyo is the capital of Japan.}"
PHONE_CLI="${PHONE_CLI:-}"
PHONE_TMP_DIR="${PHONE_TMP_DIR:-/data/local/tmp/tf_app_ternary_body}"
RUN_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="${OUT_DIR:-$ROOT/.phone-app-ternary-body-$RUN_STAMP}"

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x "/home/brewerm/venvs/t05-build/bin/python" ]; then
    PY="/home/brewerm/venvs/t05-build/bin/python"
  else
    PY="$(command -v python3)"
  fi
fi

ADB=(adb)
if [ -n "${ADB_SERIAL:-}" ]; then
  ADB=(adb -s "$ADB_SERIAL")
fi

mkdir -p "$OUT_DIR"
"${ADB[@]}" get-state >/dev/null
DEV_MODEL="$("${ADB[@]}" shell getprop ro.product.model | tr -d '\r')"

# Verify the app is already installed (this script installs nothing itself).
if ! "${ADB[@]}" shell pm path "$APP_PKG" >/dev/null 2>&1; then
  echo "ERROR: $APP_PKG is not installed on device (this script installs nothing itself)." >&2
  exit 1
fi

# Locate an already-staged fold8-vk-chat binary on the phone for the explicit-env reference run.
if [ -z "$PHONE_CLI" ]; then
  for cand in \
    /data/local/tmp/fold8-vk-chat \
    /data/local/tmp/tritspeed-one-submit/fold8-vk-chat \
    /data/local/tmp/tf_adv_adapter/fold8-vk-chat \
    /data/local/tmp/tf_adv_prefill_batch/fold8-vk-chat; do
    if "${ADB[@]}" shell "[ -x '$cand' ]" >/dev/null 2>&1; then
      PHONE_CLI="$cand"
      break
    fi
  done
fi
if [ -z "$PHONE_CLI" ] || ! "${ADB[@]}" shell "[ -x '$PHONE_CLI' ]" >/dev/null 2>&1; then
  echo "ERROR: fold8-vk-chat not found on phone. Set PHONE_CLI=/path/on/phone/fold8-vk-chat (this script installs nothing itself)." >&2
  exit 1
fi
PHONE_CLI_DIR="$(dirname "$PHONE_CLI")"

echo "# phone-app-ternary-body device=${DEV_MODEL} pkg=${APP_PKG} cli=${PHONE_CLI} max_tokens=${MAX_TOKENS} out=${OUT_DIR}"

# Build the exact fixed greedy messages JSON used by both the app and fold8-vk-chat.
"$PY" - "$OUT_DIR/prompt.json" "$PROMPT_TEXT" <<'PY'
import json, sys
out_path, prompt = sys.argv[1], sys.argv[2]
with open(out_path, "w", encoding="utf-8") as f:
    json.dump([{"role": "user", "content": prompt}], f)
PY

"${ADB[@]}" shell "mkdir -p '$PHONE_TMP_DIR'"
"${ADB[@]}" push "$OUT_DIR/prompt.json" "$PHONE_TMP_DIR/prompt.json" >/dev/null

echo "pack	arm	tf_pack_ok	granted_slots	misses	gen_tok	decode_tps	logits_sha	verdict"
RESULTS_TSV="$OUT_DIR/results.tsv"
: > "$RESULTS_TSV"
OVERALL_OK=1

verify_pack() {
  local pack_name="$1"
  local model_id model_dir exp_pack exp_lora exp_router exp_edit exp_eo exp_cache_mb exp_res_slots do_warm_t2
  if [ "$pack_name" = "twinplane" ]; then
    model_id="qwen4-twinplane"
    model_dir="$TWINPLANE_DIR"
    exp_pack="$TWINPLANE_PACK"
    exp_lora="$TWINPLANE_LORA"
    exp_router="off"
    exp_edit="on"
    exp_eo="1"
    exp_cache_mb=""
    exp_res_slots="0"
    do_warm_t2="0"
  elif [ "$pack_name" = "sinkguard" ]; then
    model_id="qwen4-sinkguard"
    model_dir="$SINKGUARD_DIR"
    exp_pack="$SINKGUARD_PACK"
    exp_lora="$SINKGUARD_LORA"
    exp_router="$SINKGUARD_ROUTER"
    exp_edit="off"
    exp_eo="0"
    exp_cache_mb="5000"
    exp_res_slots="7051"
    do_warm_t2="$WARM_TURN2_SINKGUARD"
  else
    echo "ERROR: unknown pack '$pack_name' (expected twinplane or sinkguard)" >&2
    OVERALL_OK=0
    return
  fi

  # Verify required pack files already exist in the phone's model folder.
  local req_files=("$model_dir/config.json" "$model_dir/$exp_pack" "$model_dir/$BODY_FILE" "$model_dir/$exp_lora")
  if [ "$exp_router" != "off" ]; then
    req_files+=("$model_dir/$exp_router")
  fi
  if [ "$exp_edit" = "on" ]; then
    req_files+=("$model_dir/$TWINPLANE_HERETIC")
  fi
  for rf in "${req_files[@]}"; do
    if ! "${ADB[@]}" shell "[ -f '$rf' ]" >/dev/null 2>&1; then
      echo "ERROR: [$pack_name] missing required file on device: $rf" >&2
      echo "${pack_name}	preflight	0	0	0	0	0.00	none	FAIL_MISSING_FILE" | tee -a "$RESULTS_TSV"
      OVERALL_OK=0
      return
    fi
  done

  # ------------------------------------------------------------------
  # 1. App run via debug engine-test entry point (NO env overrides).
  #    For Sinkguard (WARM_TURN2_SINKGUARD=1), also runs warm turn 2 without
  #    unloading the engine to verify zero reload ping-pong and resident slots.
  # ------------------------------------------------------------------
  local app_log="$OUT_DIR/${pack_name}_app_logcat.log"
  "${ADB[@]}" logcat -c
  local q_prompt="${PROMPT_TEXT//\'/\'\\\'\'}"
  local am_cmd="am start -W -n '${APP_PKG}/${APP_ACTIVITY}' --ez tf_engine_test true --es tf_model_id '${model_id}' --es tf_prompt '${q_prompt}' --ei tf_max_tokens ${MAX_TOKENS} --ez tf_logits_sha true"
  if [ "$do_warm_t2" = "1" ]; then
    local q_prompt2="${WARM_PROMPT_TEXT//\'/\'\\\'\'}"
    am_cmd="$am_cmd --es tf_prompt2 '${q_prompt2}'"
  fi
  "${ADB[@]}" shell "$am_cmd" >/dev/null

  local elapsed=0
  local done_found=0
  while [ "$elapsed" -lt "$TIMEOUT_S" ]; do
    "${ADB[@]}" logcat -d -s tritspeed tritspeed-engine >"$app_log"
    if grep -q "TF_ENGINE_TEST_DONE model=${model_id} " "$app_log"; then
      done_found=1
      break
    fi
    sleep 3
    elapsed=$((elapsed + 3))
  done
  if [ "$done_found" -ne 1 ]; then
    echo "ERROR: [$pack_name] timed out waiting ${TIMEOUT_S}s for TF_ENGINE_TEST_DONE (see $app_log)" >&2
    echo "${pack_name}	app_default	0	0	0	0	0.00	none	FAIL_TIMEOUT" | tee -a "$RESULTS_TSV"
    OVERALL_OK=0
    return
  fi

  sleep "$COOLDOWN_S"

  # ------------------------------------------------------------------
  # 2. Reference explicit-env run via fold8-vk-chat (engine-test path).
  # ------------------------------------------------------------------
  local ref_out="$OUT_DIR/${pack_name}_ref_stdout.txt"
  local ref_err="$OUT_DIR/${pack_name}_ref_stderr.log"
  local ref_env="LD_LIBRARY_PATH='$PHONE_CLI_DIR' TF_VK_MODEL_ID='$model_id' TF_VK_TS_PACK='$model_dir/$exp_pack' TF_VK_TERNARY_BODY='$model_dir/$BODY_FILE' TF_VK_LORA='$model_dir/$exp_lora' TF_VK_PREFILL_CHUNK=512 TF_VK_PREFILL_MOE_MB=1 TF_VK_PREFILL_MB=1 TF_VK_GDN_CHUNK=16 TF_VK_PF_AUTO=1 TF_VK_CACHE_SAFE_CLAMP=1 TF_VK_MAX_CTX=4096 TF_VK_CHAT_MAX_TOKENS=$MAX_TOKENS TF_VK_REASONING_EFFORT=off TF_VK_MTP=1 TF_VK_EXP_Q2=0 TF_VK_HMX_PREFILL=0 TF_VK_LOGITS_SHA=1 TF_VK_DISABLE_PREFIX_REUSE=1 TF_VK_HEAT_FILE='$PHONE_TMP_DIR/heat_${pack_name}_${RUN_STAMP}.bin'"
  if [ -n "$exp_cache_mb" ]; then
    ref_env="$ref_env TF_VK_CACHE_MB=$exp_cache_mb"
  fi
  if [ "$exp_res_slots" != "0" ]; then
    ref_env="$ref_env TF_VK_CACHE_RESIDENT_SLOTS=$exp_res_slots TF_VK_CACHE_RESIDENT_MB=$exp_cache_mb"
  fi
  if [ "$exp_router" != "off" ]; then
    ref_env="$ref_env TF_VK_ROUTER_OVERRIDE='$model_dir/$exp_router'"
  fi
  if [ "$exp_edit" = "on" ]; then
    ref_env="$ref_env TF_VK_HERETIC_EDIT='$model_dir/$TWINPLANE_HERETIC' TF_VK_HERETIC_EXPERTS_ONLY=1"
  fi

  "${ADB[@]}" shell "$ref_env '$PHONE_CLI' '$model_dir' \"\$(cat '$PHONE_TMP_DIR/prompt.json')\"" \
    >"$ref_out" 2>"$ref_err" || true

  # ------------------------------------------------------------------
  # 3. Validate TF_PACK, TF_CACHE, LOGITS_SHA parity, and warm turn 2.
  # ------------------------------------------------------------------
  if ! "$PY" - "$pack_name" "$model_id" "$exp_lora" "$exp_router" "$exp_edit" "$exp_eo" "$do_warm_t2" "$app_log" "$ref_err" <<'PY' | tee -a "$RESULTS_TSV"
import re, sys

pack_name, model_id, exp_lora, exp_router, exp_edit, exp_eo, do_warm_t2, app_log_p, ref_err_p = sys.argv[1:10]
want_warm = (do_warm_t2 == "1")
app_txt = open(app_log_p, encoding="utf-8", errors="replace").read()
ref_txt = open(ref_err_p, encoding="utf-8", errors="replace").read()

tf_packs = re.findall(r"TF_PACK\s+([^\r\n]+)", app_txt)
tf_pack_ok = False
tf_pack_reason = "missing_tf_pack"
if tf_packs:
    kv = dict(tok.split("=", 1) for tok in tf_packs[-1].split() if "=" in tok)
    body_bytes = int(kv.get("body_bytes", "0")) if kv.get("body_bytes", "").isdigit() else 0
    checks = [
        ("model", kv.get("model") == model_id),
        ("body", kv.get("body") == "on"),
        ("body_bytes", body_bytes > 0),
        ("lora", kv.get("lora") == exp_lora),
        ("router", kv.get("router") == exp_router),
        ("edit", kv.get("edit") == exp_edit),
        ("experts_only", kv.get("experts_only") == exp_eo),
    ]
    bad = [k for k, ok in checks if not ok]
    tf_pack_ok = (len(bad) == 0)
    tf_pack_reason = "ok" if tf_pack_ok else ("bad:" + ",".join(bad))

tf_caches = re.findall(r"TF_CACHE\s+([^\r\n]+)", app_txt)
cache_ok = False
cache_reason = "missing_tf_cache"
declared_slots = 0
granted_slots = 0
cache_mb = 0
cache_decision_reason = "none"
if tf_caches:
    ckv = dict(tok.split("=", 1) for tok in tf_caches[-1].split() if "=" in tok)
    declared_slots = int(ckv.get("declared_slots", "0")) if ckv.get("declared_slots", "").isdigit() else 0
    granted_slots = int(ckv.get("granted_slots", "0")) if ckv.get("granted_slots", "").isdigit() else 0
    cache_mb = int(ckv.get("mb", "0")) if ckv.get("mb", "").isdigit() else 0
    cache_decision_reason = ckv.get("reason", "unknown")
    single_open = (len(tf_caches) == 1)
    model_ok = (ckv.get("model") == model_id)
    resident_ok = (cache_decision_reason != "resident_fit") or (declared_slots > 0 and granted_slots >= declared_slots)
    cache_ok = single_open and model_ok and granted_slots > 0 and resident_ok
    if cache_ok:
        cache_reason = f"{cache_decision_reason},mb={cache_mb}"
    else:
        cache_reason = f"bad_cache(opens={len(tf_caches)},model={ckv.get('model')},decl={declared_slots},grant={granted_slots},reason={cache_decision_reason})"

ref_caches = re.findall(r"TF_CACHE\s+([^\r\n]+)", ref_txt)
ref_granted_slots = 0
if ref_caches:
    rkv = dict(tok.split("=", 1) for tok in ref_caches[-1].split() if "=" in tok)
    if rkv.get("granted_slots", "").isdigit():
        ref_granted_slots = int(rkv["granted_slots"])

done_re = r"VK_CHAT_DONE generated=(\d+) decode_ms=(\d+) \(([0-9.]+) tok/s\)[^\r\n]*?misses=(\d+)[^\r\n]*?logits_sha=([0-9a-f]+)"
app_dones = re.findall(done_re, app_txt)
ref_dones = re.findall(done_re, ref_txt)

app_gen, app_tps, app_misses, app_sha = (
    (app_dones[0][0], app_dones[0][2], app_dones[0][3], app_dones[0][4]) if app_dones else ("0", "0.00", "0", "none")
)
ref_gen, ref_tps, ref_misses, ref_sha = (
    (ref_dones[-1][0], ref_dones[-1][2], ref_dones[-1][3], ref_dones[-1][4]) if ref_dones else ("0", "0.00", "0", "none")
)

test_done = re.findall(r"TF_ENGINE_TEST_DONE model=\S+ ok=(\d+)", app_txt)
app_run_ok = bool(test_done and test_done[-1] == "1")
sha_match = (app_sha != "none" and ref_sha != "none" and app_sha == ref_sha and app_gen == ref_gen)

app_ok = app_run_ok and tf_pack_ok and cache_ok and sha_match
app_verdict = f"PASS({cache_reason})" if app_ok else f"FAIL({tf_pack_reason},{cache_reason},sha_match={sha_match})"
ref_verdict = "REF_OK" if (ref_sha != "none") else "FAIL_REF"

print(f"{pack_name}\tapp_default\t{1 if tf_pack_ok else 0}\t{granted_slots}\t{app_misses}\t{app_gen}\t{app_tps}\t{app_sha}\t{app_verdict}")

warm_ok = True
if want_warm:
    if len(app_dones) >= 2:
        t2_gen, t2_tps, t2_misses, t2_sha = app_dones[1][0], app_dones[1][2], app_dones[1][3], app_dones[1][4]
        warm_ok = app_run_ok and cache_ok and (int(t2_gen) > 0)
        t2_verdict = f"PASS_WARM(decl={declared_slots},grant={granted_slots},mb={cache_mb},reason={cache_decision_reason})" if warm_ok else f"FAIL_WARM({cache_reason})"
        print(f"{pack_name}\tapp_warm_t2\t{1 if tf_pack_ok else 0}\t{granted_slots}\t{t2_misses}\t{t2_gen}\t{t2_tps}\t{t2_sha}\t{t2_verdict}")
    else:
        warm_ok = False
        print(f"{pack_name}\tapp_warm_t2\t{1 if tf_pack_ok else 0}\t{granted_slots}\t0\t0\t0.00\tnone\tFAIL_NO_TURN2")

print(f"{pack_name}\texplicit_env\t-\t{ref_granted_slots}\t{ref_misses}\t{ref_gen}\t{ref_tps}\t{ref_sha}\t{ref_verdict}")

if not (app_ok and warm_ok):
    sys.exit(1)
PY
  then
    OVERALL_OK=0
  fi
}

first=1
for p in $PACKS; do
  if [ "$first" -ne 1 ]; then
    sleep "$COOLDOWN_S"
  fi
  first=0
  verify_pack "$p"
done

if [ "$OVERALL_OK" -eq 1 ]; then
  echo "summary	verdict=PASS_ALL_PACKS	out=${OUT_DIR}"
  exit 0
else
  echo "summary	verdict=FAIL	out=${OUT_DIR}" >&2
  exit 1
fi
