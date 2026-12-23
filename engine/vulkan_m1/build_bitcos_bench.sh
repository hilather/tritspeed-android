#!/bin/sh
# Builds the BITCOS vs ptq1_0 1-plane expert decode-speed microbenchmark
# (arm64 Android CLI binary, API 35). Set HOST=1 to build and run on local host Vulkan.
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)

if [ -z "${ZIG:-}" ]; then
  if [ -x "$HOME/.local/share/mise/installs/zig/0.17.0/zig" ]; then
    ZIG="$HOME/.local/share/mise/installs/zig/0.17.0/zig"
  elif command -v zig >/dev/null 2>&1; then
    ZIG=$(command -v zig)
  fi
fi
: "${ZIG:?Set ZIG to a Zig 0.17.0 executable}"
export ZIG

compile_bc_shaders() {
  _glslc="$1"
  mkdir -p "$SCRIPT_DIR/shaders/spv"
  for s in moe_ptq_gate_up_m2 moe_ptq_down_m2; do
    "$_glslc" --target-env=vulkan1.2 -O "$SCRIPT_DIR/shaders/$s.comp" -o "$SCRIPT_DIR/shaders/spv/$s.spv"
    "$_glslc" --target-env=vulkan1.2 -O -DTS_BITCOS_1P=1 "$SCRIPT_DIR/shaders/$s.comp" -o "$SCRIPT_DIR/shaders/spv/${s}_bc.spv"
  done
}

if [ "${HOST:-0}" = "1" ]; then
  GLSLC=$(command -v glslc)
  compile_bc_shaders "$GLSLC"
  OUT_DIR="${VK_OUT_DIR:-$REPO_ROOT/.native-host}"
  mkdir -p "$OUT_DIR"
  VK_INC_FLAG=""
  if [ ! -f /usr/include/vulkan/vulkan.h ]; then
    for cand in "${VULKAN_INCLUDE_DIR:-}" "$HOME/.local/opt/android-sdk/ndk/27.2.12479018/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/include"; do
      if [ -n "$cand" ] && [ -f "$cand/vulkan/vulkan.h" ]; then
        mkdir -p "$OUT_DIR/vk_inc"
        ln -sfn "$cand/vulkan" "$OUT_DIR/vk_inc/vulkan"
        if [ -d "$cand/vk_video" ]; then ln -sfn "$cand/vk_video" "$OUT_DIR/vk_inc/vk_video"; fi
        VK_INC_FLAG="-I$OUT_DIR/vk_inc"
        break
      fi
    done
  fi
  cc -O3 -DSLAB_BYTES='(64ull*1024ull*1024ull)' $VK_INC_FLAG -c "$SCRIPT_DIR/vk_layer0.c" -o "$OUT_DIR/vk_layer0_64.o"
  "$ZIG" build-exe -O ReleaseFast \
    -I "$SCRIPT_DIR" \
    -lc -lvulkan -lm \
    "$OUT_DIR/vk_layer0_64.o" \
    -Mroot="$SCRIPT_DIR/bitcos_bench.zig" \
    -femit-bin="$OUT_DIR/bitcos-bench"
  ls -lh "$OUT_DIR/bitcos-bench"
  if [ -f /usr/share/vulkan/icd.d/nvidia_icd.json ]; then
    export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/nvidia_icd.json}"
  fi
  exec "$OUT_DIR/bitcos-bench"
fi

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
export ANDROID_NDK_HOME
export VK_OUT_DIR="${VK_OUT_DIR:-$REPO_ROOT/.native}"

. "$SCRIPT_DIR/toolchain.sh"
compile_bc_shaders "$GLSLC"
build_harness bitcos_bench.zig bitcos-bench
