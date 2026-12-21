#!/bin/sh
# Builds the optional Hexagon v81 CDSP skeleton (libhmx_prefill_skel.so) locally
# using the user's own Qualcomm Hexagon SDK installation (HEXAGON_SDK_ROOT).
# Built Hexagon binaries and qaic outputs are gitignored and never committed.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
HMX_DIR="$ROOT/engine/vulkan_m1/hmx"
OUT_JNI="$ROOT/app/src/main/jniLibs/arm64-v8a"
GEN_DIR="$HMX_DIR/gen"

if [ -z "${HEXAGON_SDK_ROOT:-}" ]; then
  echo "HEXAGON_SDK_ROOT is not set. Point it at your local Qualcomm Hexagon SDK 6.x directory to build libhmx_prefill_skel.so." >&2
  exit 1
fi

QAIC="$HEXAGON_SDK_ROOT/ipc/fastrpc/qaic/bin/qaic"
if [ ! -x "$QAIC" ]; then
  QAIC=$(find "$HEXAGON_SDK_ROOT" -maxdepth 6 \( -type f -o -type l \) -name qaic -perm -111 2>/dev/null | head -n 1 || true)
fi
CLANG=$(find "$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools" -maxdepth 5 \( -type f -o -type l \) -name hexagon-clang 2>/dev/null | sort -V | tail -n 1 || true)

if [ -z "$QAIC" ] || [ ! -x "$QAIC" ] || [ -z "$CLANG" ] || [ ! -x "$CLANG" ]; then
  echo "Could not find qaic and hexagon-clang under HEXAGON_SDK_ROOT=$HEXAGON_SDK_ROOT" >&2
  exit 1
fi

ARCH=${HMX_ARCH:-v81}
QURT_DIR="$HEXAGON_SDK_ROOT/rtos/qurt/compute${ARCH}"
if [ ! -d "$QURT_DIR" ]; then
  QURT_DIR=$(ls -d "$HEXAGON_SDK_ROOT"/rtos/qurt/computev* 2>/dev/null | sort -V | tail -n 1 || true)
fi

rm -rf "$GEN_DIR"
mkdir -p "$GEN_DIR" "$OUT_JNI"

"$QAIC" -mdll -o "$GEN_DIR" \
  -I"$HEXAGON_SDK_ROOT/incs" \
  -I"$HEXAGON_SDK_ROOT/incs/stddef" \
  -I"$HEXAGON_SDK_ROOT/ipc/fastrpc/incs" \
  "$HMX_DIR/hmx_prefill.idl"

"$CLANG" -m"$ARCH" -mhvx -mhvx-length=128B -mhmx -O3 -fPIC \
  -I"$HMX_DIR" -I"$GEN_DIR" \
  -I"$HEXAGON_SDK_ROOT/incs" \
  -I"$HEXAGON_SDK_ROOT/incs/stddef" \
  -I"$HEXAGON_SDK_ROOT/ipc/fastrpc/incs" \
  -I"$QURT_DIR/include/qurt" \
  -I"$QURT_DIR/include/posix" \
  -c "$HMX_DIR/hmx_prefill_dsp.c" -o "$GEN_DIR/hmx_prefill_dsp.o"

"$CLANG" -m"$ARCH" -mhvx -mhvx-length=128B -O3 -fPIC \
  -I"$HMX_DIR" -I"$GEN_DIR" \
  -I"$HEXAGON_SDK_ROOT/incs" \
  -I"$HEXAGON_SDK_ROOT/incs/stddef" \
  -I"$HEXAGON_SDK_ROOT/ipc/fastrpc/incs" \
  -c "$GEN_DIR/hmx_prefill_skel.c" -o "$GEN_DIR/hmx_prefill_skel.o"

"$CLANG" -m"$ARCH" -shared -fPIC -nostdlib \
  -Wl,-soname,libhmx_prefill_skel.so \
  "$GEN_DIR/hmx_prefill_dsp.o" "$GEN_DIR/hmx_prefill_skel.o" -lm \
  -o "$OUT_JNI/libhmx_prefill_skel.so"

if command -v readelf >/dev/null 2>&1; then
  if readelf --dyn-syms -W "$OUT_JNI/libhmx_prefill_skel.so" | grep -q "__hexagon"; then
    echo "ERROR: libhmx_prefill_skel.so has unresolved __hexagon runtime helper symbol" >&2
    rm -f "$OUT_JNI/libhmx_prefill_skel.so"
    exit 1
  fi
fi

rm -rf "$GEN_DIR"
echo "NPU skeleton ready: $OUT_JNI/libhmx_prefill_skel.so"
ls -lh "$OUT_JNI/libhmx_prefill_skel.so"
