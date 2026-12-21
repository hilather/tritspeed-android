#!/bin/sh
# Builds the Hexagon v81 CDSP skeleton (libhmx_prefill_skel.so) using the
# clean-room open-source build kit (https://github.com/hilather/npu-cleanroom-kit)
# and pinned upstream LLVM/clang/lld/compiler-rt.
#
# Needs NO Qualcomm Hexagon SDK (HEXAGON_SDK_ROOT is explicitly ignored) and
# NO -lm. Built Hexagon binaries are gitignored and never committed.
#
# Note: scripts/build-native.sh and scripts/build-apk.sh are intentionally
# unchanged; running scripts/build-native.sh without HEXAGON_SDK_ROOT removes
# any existing libhmx_prefill_skel.so. To package the clean-room skeleton into
# an APK, run scripts/build-native.sh first, then this script, then Gradle
# (e.g. ./gradlew assembleDebug).
set -eu

# Clean-room guarantee: never read HEXAGON_SDK_ROOT even if set in caller env.
unset HEXAGON_SDK_ROOT

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
HMX_DIR="$ROOT/engine/vulkan_m1/hmx"
OUT_SO="$ROOT/app/src/main/jniLibs/arm64-v8a/libhmx_prefill_skel.so"
ARCH="${HMX_ARCH:-v81}"
KIT_DIR="${NPU_KIT_DIR:-}"
TOOLCHAIN_DIR="${NPU_TOOLCHAIN_DIR:-}"
NO_VERIFY=0

usage() {
  cat <<EOF
Usage: $(basename -- "$0") [options]

Builds libhmx_prefill_skel.so using npu-cleanroom-kit (no HEXAGON_SDK_ROOT).

Options:
  --kit <dir>        Path to npu-cleanroom-kit checkout (default: \$NPU_KIT_DIR,
                     ../npu-cleanroom-kit, or third_party/npu-cleanroom-kit)
  --toolchain <dir>  Path to pinned upstream Hexagon LLVM prefix
                     (default: \$NPU_TOOLCHAIN_DIR or \$HOME/opt/hexagon-llvm)
  --arch <rev>       Hexagon architecture revision (default: \$HMX_ARCH or v81)
  --out <path>       Output .so path
                     (default: app/src/main/jniLibs/arm64-v8a/libhmx_prefill_skel.so)
  --no-verify        Skip post-link ELF/disassembly verification in build.sh
  -h, --help         Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --kit)
      [ $# -ge 2 ] && [ -n "$2" ] || { echo "ERROR: --kit requires a non-empty path" >&2; exit 2; }
      KIT_DIR="$2"
      shift 2
      ;;
    --kit=*)
      KIT_DIR="${1#*=}"
      [ -n "$KIT_DIR" ] || { echo "ERROR: --kit requires a non-empty path" >&2; exit 2; }
      shift
      ;;
    --toolchain)
      [ $# -ge 2 ] && [ -n "$2" ] || { echo "ERROR: --toolchain requires a non-empty path" >&2; exit 2; }
      TOOLCHAIN_DIR="$2"
      shift 2
      ;;
    --toolchain=*)
      TOOLCHAIN_DIR="${1#*=}"
      [ -n "$TOOLCHAIN_DIR" ] || { echo "ERROR: --toolchain requires a non-empty path" >&2; exit 2; }
      shift
      ;;
    --arch)
      [ $# -ge 2 ] && [ -n "$2" ] || { echo "ERROR: --arch requires a non-empty revision" >&2; exit 2; }
      ARCH="$2"
      shift 2
      ;;
    --arch=*)
      ARCH="${1#*=}"
      [ -n "$ARCH" ] || { echo "ERROR: --arch requires a non-empty revision" >&2; exit 2; }
      shift
      ;;
    --out)
      [ $# -ge 2 ] && [ -n "$2" ] || { echo "ERROR: --out requires a non-empty path" >&2; exit 2; }
      OUT_SO="$2"
      shift 2
      ;;
    --out=*)
      OUT_SO="${1#*=}"
      [ -n "$OUT_SO" ] || { echo "ERROR: --out requires a non-empty path" >&2; exit 2; }
      shift
      ;;
    --no-verify)
      NO_VERIFY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

[ -n "$OUT_SO" ] || { echo "ERROR: output path must be non-empty" >&2; exit 2; }
[ -n "$ARCH" ] || { echo "ERROR: architecture revision must be non-empty" >&2; exit 2; }

if [ -z "$KIT_DIR" ]; then
  for cand in "$ROOT/../npu-cleanroom-kit" "$ROOT/third_party/npu-cleanroom-kit"; do
    if [ -x "$cand/build.sh" ]; then
      KIT_DIR=$(CDPATH= cd -- "$cand" && pwd)
      break
    fi
  done
fi

if [ -z "$KIT_DIR" ] || [ ! -x "$KIT_DIR/build.sh" ]; then
  echo "ERROR: npu-cleanroom-kit not found." >&2
  echo "Clone https://github.com/hilather/npu-cleanroom-kit and set NPU_KIT_DIR or pass --kit <dir>." >&2
  exit 1
fi

if [ ! -f "$HMX_DIR/hmx_prefill_dsp.c" ] || [ ! -f "$HMX_DIR/hmx_mit_kernels.h" ]; then
  echo "ERROR: NPU DSP sources not found in $HMX_DIR" >&2
  exit 1
fi

if [ ! -f "$KIT_DIR/dispatcher/hmx_prefill_skel.c" ]; then
  echo "ERROR: dispatcher/hmx_prefill_skel.c not found in NPU_KIT_DIR=$KIT_DIR" >&2
  exit 1
fi

set -- \
  --name hmx_prefill \
  --out "$OUT_SO" \
  --src "$HMX_DIR/hmx_prefill_dsp.c" \
  --src "$KIT_DIR/dispatcher/hmx_prefill_skel.c" \
  -I "$HMX_DIR" \
  -D NPU_CLEANROOM_KIT=1 \
  --arch "$ARCH"

if [ -n "$TOOLCHAIN_DIR" ]; then
  set -- "$@" --toolchain "$TOOLCHAIN_DIR"
fi

if [ "$NO_VERIFY" -eq 1 ]; then
  set -- "$@" --no-verify
fi

"$KIT_DIR/build.sh" "$@"

echo "Clean-room NPU skeleton ready (no HEXAGON_SDK_ROOT, no -lm): $OUT_SO"
ls -lh -- "$OUT_SO"
