#!/bin/sh
# Builds the Piece 0 P953 vs Q4 dense GEMV microbenchmark (arm64 Android CLI binary, API 35).
# Set HOST=1 to build and run on the local Linux host Vulkan device instead.
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)

# Auto-detect ZIG and ANDROID_NDK_HOME (matching scripts/build-native.sh).
if [ -z "${ZIG:-}" ]; then
  if [ -x "$HOME/.local/share/mise/installs/zig/0.17.0/zig" ]; then
    ZIG="$HOME/.local/share/mise/installs/zig/0.17.0/zig"
  elif command -v zig >/dev/null 2>&1; then
    ZIG=$(command -v zig)
  fi
fi
: "${ZIG:?Set ZIG to a Zig 0.17.0 executable}"
export ZIG

compile_bench_shaders() {
  _glslc="$1"
  mkdir -p "$SCRIPT_DIR/shaders/spv"
  for s in q4_gemv q4_gemv_m2 p953_gemv p953_gemv_m2; do
    "$_glslc" --target-env=vulkan1.2 -O "$SCRIPT_DIR/shaders/$s.comp" -o "$SCRIPT_DIR/shaders/spv/$s.spv"
  done
  # Tuned 4+1 candidate (16w/lane uvec2, 8r/WG, pure ALU)
  "$_glslc" --target-env=vulkan1.2 -O "$SCRIPT_DIR/shaders/bench/p953_4p1_u2.comp"    -o "$SCRIPT_DIR/shaders/spv/bench_4p1_u2_alu.spv"
  "$_glslc" --target-env=vulkan1.2 -O "$SCRIPT_DIR/shaders/bench/p953_4p1_u2_m2.comp" -o "$SCRIPT_DIR/shaders/spv/bench_4p1_u2_alu_m2.spv"
  # Tuned 5-bit packed candidates (32w/lane uvec4+uint, 4r/WG & 8r/WG, ALU / SLUT / CLUT)
  "$_glslc" --target-env=vulkan1.2 -O -DROWS_PER_HW=2 "$SCRIPT_DIR/shaders/bench/p953_5b_u4.comp"    -o "$SCRIPT_DIR/shaders/spv/bench_5b_u4_4r_alu.spv"
  "$_glslc" --target-env=vulkan1.2 -O -DROWS_PER_HW=2 "$SCRIPT_DIR/shaders/bench/p953_5b_u4_m2.comp" -o "$SCRIPT_DIR/shaders/spv/bench_5b_u4_4r_alu_m2.spv"
  "$_glslc" --target-env=vulkan1.2 -O -DROWS_PER_HW=2 -DMODE_SLUT "$SCRIPT_DIR/shaders/bench/p953_5b_u4.comp"    -o "$SCRIPT_DIR/shaders/spv/bench_5b_u4_4r_slut.spv"
  "$_glslc" --target-env=vulkan1.2 -O -DROWS_PER_HW=2 -DMODE_SLUT "$SCRIPT_DIR/shaders/bench/p953_5b_u4_m2.comp" -o "$SCRIPT_DIR/shaders/spv/bench_5b_u4_4r_slut_m2.spv"
  "$_glslc" --target-env=vulkan1.2 -O -DROWS_PER_HW=4 "$SCRIPT_DIR/shaders/bench/p953_5b_u4.comp"    -o "$SCRIPT_DIR/shaders/spv/bench_5b_u4_8r_alu.spv"
  "$_glslc" --target-env=vulkan1.2 -O -DROWS_PER_HW=4 "$SCRIPT_DIR/shaders/bench/p953_5b_u4_m2.comp" -o "$SCRIPT_DIR/shaders/spv/bench_5b_u4_8r_alu_m2.spv"
  "$_glslc" --target-env=vulkan1.2 -O -DROWS_PER_HW=4 -DMODE_SLUT "$SCRIPT_DIR/shaders/bench/p953_5b_u4.comp"    -o "$SCRIPT_DIR/shaders/spv/bench_5b_u4_8r_slut.spv"
  "$_glslc" --target-env=vulkan1.2 -O -DROWS_PER_HW=4 -DMODE_SLUT "$SCRIPT_DIR/shaders/bench/p953_5b_u4_m2.comp" -o "$SCRIPT_DIR/shaders/spv/bench_5b_u4_8r_slut_m2.spv"
  "$_glslc" --target-env=vulkan1.2 -O -DROWS_PER_HW=4 -DMODE_CLUT "$SCRIPT_DIR/shaders/bench/p953_5b_u4.comp"    -o "$SCRIPT_DIR/shaders/spv/bench_5b_u4_8r_clut.spv"
  "$_glslc" --target-env=vulkan1.2 -O -DROWS_PER_HW=4 -DMODE_CLUT "$SCRIPT_DIR/shaders/bench/p953_5b_u4_m2.comp" -o "$SCRIPT_DIR/shaders/spv/bench_5b_u4_8r_clut_m2.spv"
}

if [ "${HOST:-0}" = "1" ]; then
  GLSLC=$(command -v glslc)
  compile_bench_shaders "$GLSLC"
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
  cc -O3 -DSLAB_BYTES='(32ull*1024ull*1024ull)' $VK_INC_FLAG -c "$SCRIPT_DIR/vk_layer0.c" -o "$OUT_DIR/vk_layer0.o"
  "$ZIG" build-exe -O ReleaseFast \
    -I "$SCRIPT_DIR" \
    -lc -lvulkan -lm \
    "$OUT_DIR/vk_layer0.o" \
    -Mroot="$SCRIPT_DIR/p953_bench.zig" \
    -femit-bin="$OUT_DIR/p953-bench"
  ls -lh "$OUT_DIR/p953-bench"
  exec "$OUT_DIR/p953-bench"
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
compile_bench_shaders "$GLSLC"
build_harness p953_bench.zig p953-bench
