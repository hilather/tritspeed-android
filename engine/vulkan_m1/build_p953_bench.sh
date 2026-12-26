#!/bin/sh
# Builds the Piece 0 P953 (5-bit packed 4r/WG pure-ALU) vs Q4 dense GEMV microbenchmark
# (arm64 Android CLI binary, API 35). Set HOST=1 to build and run on local host Vulkan.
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
  for s in \
    q4_gemv q4_gemv_m2 q4_gemv_sn_m2 hc_up_mix_q4_m2 shared_gate_up_act_q4_m2 q4_gemv_m2_lora \
    p953_gemv p953_gemv_m2 p953_gemv_sn_m2 hc_up_mix_p953_m2 shared_gate_up_act_p953_m2 p953_gemv_m2_lora ts_rot_bf16 \
    p953_gemv_v2 p953_gemv_m2_v2 p953_gemv_sn_m2_v2 hc_up_mix_p953_m2_v2 hc_up_mix_p953_rot_m2 \
    shared_gate_up_act_p953_m2_v2 p953_gemv_m2_lora_v2 ts_rot_bf16_2048 \
    p953_gemv_m2_4r p953_gemv_sn_m2_1r p953_gemv_esc4 p953_gemv_esc4_m2; do
    "$_glslc" --target-env=vulkan1.2 -O "$SCRIPT_DIR/shaders/$s.comp" -o "$SCRIPT_DIR/shaders/spv/$s.spv"
  done
  for s in p953_gguf_b256 p953_gguf_b256_m2 p953_5b_m2_fast p953_5b_m2_stream \
    p953_bitplane_addsub_m2 p953_bitplane_fused_m2 p953_idot_m2; do
    "$_glslc" --target-env=vulkan1.2 -O "$SCRIPT_DIR/shaders/bench/$s.comp" -o "$SCRIPT_DIR/shaders/spv/$s.spv"
  done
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
  if [ -z "${VK_ICD_FILENAMES:-}" ] && [ -f /usr/share/vulkan/icd.d/nvidia_icd.json ]; then
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
  fi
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
