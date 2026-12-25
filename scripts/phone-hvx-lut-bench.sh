#!/bin/sh
# Builds and runs the standalone Hexagon HVX vlut32 vs Q4-HMX DSP microbenchmark
# on a connected Android phone (e.g. Samsung Galaxy S26 / Snapdragon SM8850) over adb.
#
# Prints one machine-readable BENCH line per (shape, method, M) across:
#   shapes : gate_up_1024x2048, down_2048x512 (ptq1_0 plane-1 trits)
#   methods: a_q4_hmx, b_vlut32_fp16_hmx, b2_vlut32_int8_vrmpy, c_hvx_lut_gemv
#   M      : 1, 2, 16, 64, 256
# plus DSP hardware self-test, FastRPC overhead, effective CDSP MHz, relL2 vs CPU FP32,
# and best-effort CDSP devfreq utilisation / battery power / thermal readings.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
HMX_DIR="$ROOT/engine/vulkan_m1/hmx"
OUT_DIR="${VK_OUT_DIR:-$ROOT/.native}/hvx_lut_bench"
PHONE_DIR="/data/local/tmp/hvx_lut_bench"
ARCH="${HMX_ARCH:-v81}"
KIT_DIR="${NPU_KIT_DIR:-}"
TOOLCHAIN_DIR="${NPU_TOOLCHAIN_DIR:-}"
POWER_MS="${HLB_POWER_MS:-1500}"
COLD_MB="${HLB_COLD_MB:-24}"
QUICK=0
NO_BUILD=0
ADB_SERIAL="${ANDROID_SERIAL:-}"
EXTRA_ARGS=""

usage() {
  cat <<EOF
Usage: $(basename -- "$0") [options]

Builds (clean-room skel + ARM64 Android host binary), pushes to phone, and runs
the Hexagon HVX vlut32 vs Q4-HMX microbenchmark (~5-10 min; ~30 min with thermal
cooldowns or repeated power sweeps).

Options:
  --kit <dir>         Path to npu-cleanroom-kit (passed to build-hvx-lut-bench-skel-cleanroom.sh)
  --toolchain <dir>   Path to pinned upstream Hexagon LLVM prefix
  --arch <rev>        Hexagon architecture revision (default: v81)
  --power-ms <ms>     Sustained burst duration per (method, M) for power/util sampling (default: 1500; 0 disables)
  --cold-mb <mb>      Weight-bank size in MiB to stream L2/SLC-cold weights across iters (default: 24; 0 = L2-hot)
  --hot               Alias for --cold-mb 0 (single weight buffer reused across iters)
  --quick             Quick smoke run (fewer repeats, power-ms=0)
  --no-build          Reuse already-built binaries in $OUT_DIR
  --serial <id>       adb device serial (default: \$ANDROID_SERIAL)
  -h, --help          Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --kit)
      [ $# -ge 2 ] || { echo "ERROR: --kit requires a path" >&2; exit 2; }
      KIT_DIR="$2"; shift 2 ;;
    --kit=*)
      KIT_DIR="${1#*=}"; shift ;;
    --toolchain)
      [ $# -ge 2 ] || { echo "ERROR: --toolchain requires a path" >&2; exit 2; }
      TOOLCHAIN_DIR="$2"; shift 2 ;;
    --toolchain=*)
      TOOLCHAIN_DIR="${1#*=}"; shift ;;
    --arch)
      [ $# -ge 2 ] || { echo "ERROR: --arch requires a revision" >&2; exit 2; }
      ARCH="$2"; shift 2 ;;
    --arch=*)
      ARCH="${1#*=}"; shift ;;
    --power-ms)
      [ $# -ge 2 ] || { echo "ERROR: --power-ms requires milliseconds" >&2; exit 2; }
      POWER_MS="$2"; shift 2 ;;
    --power-ms=*)
      POWER_MS="${1#*=}"; shift ;;
    --cold-mb)
      [ $# -ge 2 ] || { echo "ERROR: --cold-mb requires MiB" >&2; exit 2; }
      COLD_MB="$2"; shift 2 ;;
    --cold-mb=*)
      COLD_MB="${1#*=}"; shift ;;
    --hot)
      COLD_MB=0; shift ;;
    --quick)
      QUICK=1; POWER_MS=0; shift ;;
    --no-build)
      NO_BUILD=1; shift ;;
    --serial)
      [ $# -ge 2 ] || { echo "ERROR: --serial requires a device id" >&2; exit 2; }
      ADB_SERIAL="$2"; shift 2 ;;
    --serial=*)
      ADB_SERIAL="${1#*=}"; shift ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "ERROR: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$POWER_MS" in
  ''|*[!0-9]*)
    echo "ERROR: --power-ms must be a non-negative integer (got '$POWER_MS')" >&2
    exit 2
    ;;
esac
case "$COLD_MB" in
  ''|*[!0-9]*)
    echo "ERROR: --cold-mb must be a non-negative integer (got '$COLD_MB')" >&2
    exit 2
    ;;
esac

adb_cmd() {
  if [ -n "$ADB_SERIAL" ]; then
    adb -s "$ADB_SERIAL" "$@"
  else
    adb "$@"
  fi
}

mkdir -p "$OUT_DIR" "$ROOT/runs"
SKEL_SO="$OUT_DIR/libhvx_lut_bench_skel.so"
HOST_BIN="$OUT_DIR/hvx_lut_bench"

if [ "$NO_BUILD" -eq 0 ]; then
  # 1. Build clean-room Hexagon v81 DSP skeleton
  set -- --arch "$ARCH" --out "$SKEL_SO"
  if [ -n "$KIT_DIR" ]; then set -- "$@" --kit "$KIT_DIR"; fi
  if [ -n "$TOOLCHAIN_DIR" ]; then set -- "$@" --toolchain "$TOOLCHAIN_DIR"; fi
  sh "$ROOT/scripts/build-hvx-lut-bench-skel-cleanroom.sh" "$@"

  # 2. Auto-detect Android NDK and build ARM64 host benchmark binary
  if [ -z "${ANDROID_HOME:-}" ]; then
    for sdk in "${ANDROID_SDK_ROOT:-}" "$HOME/.local/opt/android-sdk" "$HOME/Android/Sdk"; do
      if [ -n "$sdk" ] && [ -d "$sdk/platforms" ]; then
        ANDROID_HOME="$sdk"
        export ANDROID_HOME
        break
      fi
    done
  fi
  if [ -z "${ANDROID_NDK_HOME:-}" ] && [ -n "${ANDROID_HOME:-}" ] && [ -d "$ANDROID_HOME/ndk" ]; then
    if [ -d "$ANDROID_HOME/ndk/27.2.12479018" ]; then
      ANDROID_NDK_HOME="$ANDROID_HOME/ndk/27.2.12479018"
    else
      ANDROID_NDK_HOME=$(ls -d "$ANDROID_HOME"/ndk/* 2>/dev/null | sort -V | tail -n 1 || true)
    fi
  fi
  : "${ANDROID_NDK_HOME:?Set ANDROID_NDK_HOME to the Android NDK directory (27.2 is the tested one)}"

  if [ -z "${NDK_HOST_TAG:-}" ]; then
    case "$(uname -s)" in
      Linux) HOST=linux-x86_64 ;;
      Darwin) HOST=darwin-x86_64 ;;
      *) HOST=linux-x86_64 ;;
    esac
  else
    HOST="$NDK_HOST_TAG"
  fi
  CLANG28="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/$HOST/bin/aarch64-linux-android28-clang"
  if [ ! -x "$CLANG28" ]; then
    echo "ERROR: Android NDK clang not found at $CLANG28" >&2
    exit 1
  fi

  "$CLANG28" -O3 -Wall -Wextra -I"$HMX_DIR" \
    "$HMX_DIR/hvx_lut_bench_host.c" -ldl -lm \
    -o "$HOST_BIN"
  ls -lh -- "$HOST_BIN" "$SKEL_SO"
fi

if [ ! -x "$HOST_BIN" ] || [ ! -f "$SKEL_SO" ]; then
  echo "ERROR: missing built artifacts in $OUT_DIR (run without --no-build)" >&2
  exit 1
fi

# 3. Verify adb connection and capture phone metadata
adb_cmd get-state >/dev/null
MODEL=$(adb_cmd shell getprop ro.product.model | tr -d '\r')
SOC=$(adb_cmd shell getprop ro.soc.model | tr -d '\r')
ANDROID_VER=$(adb_cmd shell getprop ro.build.version.release | tr -d '\r')
BATT_STATUS=$(adb_cmd shell "cat /sys/class/power_supply/battery/status 2>/dev/null || echo n/a" | tr -d '\r')
echo "PHONE model=$MODEL soc=$SOC android=$ANDROID_VER battery_status=$BATT_STATUS"
if [ "$BATT_STATUS" = "Charging" ] || [ "$BATT_STATUS" = "Full" ]; then
  echo "NOTE: phone is USB-powered ($BATT_STATUS); battery current_now reflects net charge current. For isolated SoC power, run over Wi-Fi adb on battery."
fi

# 4. Push binaries and execute on CDSP
adb_cmd shell "mkdir -p $PHONE_DIR"
adb_cmd push "$HOST_BIN" "$PHONE_DIR/hvx_lut_bench" >/dev/null
adb_cmd push "$SKEL_SO"  "$PHONE_DIR/libhvx_lut_bench_skel.so" >/dev/null
adb_cmd shell "chmod 755 $PHONE_DIR/hvx_lut_bench"

if [ "$QUICK" -eq 1 ]; then
  EXTRA_ARGS="--quick --cold-mb $COLD_MB"
else
  EXTRA_ARGS="--power-ms $POWER_MS --cold-mb $COLD_MB"
fi

STAMP=$(date -u +%Y%m%d-%H%M%SZ)
LOG_FILE="$ROOT/runs/hvx-lut-bench-$STAMP.log"
echo "Running on phone (log: $LOG_FILE)..."

adb_cmd shell "ADSP_LIBRARY_PATH='$PHONE_DIR;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp;/dsp' $PHONE_DIR/hvx_lut_bench $EXTRA_ARGS; echo HLB_REMOTE_RC=\$?" \
  | tr -d '\r' | tee "$LOG_FILE"

REMOTE_RC=$(awk -F= '/^HLB_REMOTE_RC=/{rc=$2} END{print (rc=="" ? 1 : rc)}' "$LOG_FILE")
echo "Saved full benchmark log to $LOG_FILE"
if [ "$REMOTE_RC" -ne 0 ]; then
  echo "ERROR: phone benchmark exited with status $REMOTE_RC" >&2
  exit "$REMOTE_RC"
fi
