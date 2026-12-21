#!/bin/sh
# Builds the standalone MIT llama.cpp DeltaNet HVX 1-layer benchmark probe into .native/gdn_probe/.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
DIR="$ROOT/tests/gdn_hvx_probe"
OUT="$ROOT/.native/gdn_probe"
GEN="$OUT/gen"

: "${HEXAGON_SDK_ROOT:?Set HEXAGON_SDK_ROOT to your Qualcomm Hexagon SDK 6.x directory}"
if [ -z "${ANDROID_NDK_HOME:-}" ]; then
  for p in "$HOME/.local/opt/android-sdk/ndk/27.2.12479018" "$HOME/Android/Sdk/ndk/"*; do
    if [ -d "$p" ]; then ANDROID_NDK_HOME="$p"; break; fi
  done
fi
: "${ANDROID_NDK_HOME:?Set ANDROID_NDK_HOME}"

QAIC="$HEXAGON_SDK_ROOT/ipc/fastrpc/qaic/bin/qaic"
CLANG=$(find "$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools" -maxdepth 5 \( -type f -o -type l \) -name hexagon-clang 2>/dev/null | sort -V | tail -n 1)
ARCH=${HMX_ARCH:-v81}
QURT_DIR="$HEXAGON_SDK_ROOT/rtos/qurt/compute${ARCH}"

rm -rf "$GEN"
mkdir -p "$GEN" "$OUT"

"$QAIC" -mdll -o "$GEN" \
  -I"$HEXAGON_SDK_ROOT/incs" \
  -I"$HEXAGON_SDK_ROOT/incs/stddef" \
  -I"$HEXAGON_SDK_ROOT/ipc/fastrpc/incs" \
  "$DIR/gdn_probe.idl"

"$CLANG" -m"$ARCH" -mhvx -mhvx-length=128B -O3 -fPIC \
  -I"$DIR" -I"$GEN" \
  -I"$HEXAGON_SDK_ROOT/incs" -I"$HEXAGON_SDK_ROOT/incs/stddef" -I"$HEXAGON_SDK_ROOT/ipc/fastrpc/incs" \
  -I"$QURT_DIR/include/qurt" -I"$QURT_DIR/include/posix" \
  -c "$DIR/gdn_probe_dsp.c" -o "$GEN/gdn_probe_dsp.o"

"$CLANG" -m"$ARCH" -mhvx -mhvx-length=128B -O3 -fPIC \
  -I"$DIR" -I"$GEN" \
  -I"$HEXAGON_SDK_ROOT/incs" -I"$HEXAGON_SDK_ROOT/incs/stddef" -I"$HEXAGON_SDK_ROOT/ipc/fastrpc/incs" \
  -c "$GEN/gdn_probe_skel.c" -o "$GEN/gdn_probe_skel.o"

"$CLANG" -m"$ARCH" -shared -fPIC -nostdlib \
  -Wl,-soname,libgdn_probe_skel.so \
  "$GEN/gdn_probe_dsp.o" "$GEN/gdn_probe_skel.o" -lm \
  -o "$OUT/libgdn_probe_skel.so"

if command -v readelf >/dev/null 2>&1; then
  if readelf --dyn-syms -W "$OUT/libgdn_probe_skel.so" | grep -q "__hexagon"; then
    echo "ERROR: libgdn_probe_skel.so has unresolved __hexagon symbol" >&2
    readelf --dyn-syms -W "$OUT/libgdn_probe_skel.so" | grep "__hexagon" >&2
    exit 1
  fi
fi

ARM_CC="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android28-clang"
"$ARM_CC" -O3 "$DIR/gdn_probe_arm64.c" -ldl -lm -o "$OUT/gdn_probe_arm64"

echo "Built standalone DeltaNet HVX probe in $OUT:"
ls -lh "$OUT/libgdn_probe_skel.so" "$OUT/gdn_probe_arm64"
