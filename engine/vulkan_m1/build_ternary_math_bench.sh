#!/bin/sh
# Builds the standalone Vulkan 1.3 Ternary GPU Math Benchmark (arm64 Android API 35).
# Set HOST=1 to build and run on local host Vulkan.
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

# Prefer modern glslc (supports GL_KHR_cooperative_matrix under vulkan1.3).
# NDK 27.2's bundled glslc is shaderc v2022.3 which predates GL_KHR_cooperative_matrix.
pick_glslc() {
  if [ -n "${MB_GLSLC:-}" ] && [ -x "$MB_GLSLC" ]; then
    echo "$MB_GLSLC"
    return
  fi
  if [ -x /usr/bin/glslc ]; then
    echo /usr/bin/glslc
    return
  fi
  if command -v glslc >/dev/null 2>&1; then
    command -v glslc
    return
  fi
  echo ""
}

# Compile VK_KHR_cooperative_matrix shaders with -O0 (no --ssa-rewrite!) to avoid the
# Qualcomm Adreno 840 libllvm-qgl.so SPVCodegen.cpp SIGSEGV when an OpPhi of a cooperative
# matrix feeds OpCooperativeMatrixMulAddKHR (see ggml-org/llama.cpp#29952).
# If spirv-opt is available, inline helper functions and remove dead functions without SSA rewrite.
compile_coop_shader() {
  _glslc="$1"
  _out_spv="$2"
  shift 2
  "$_glslc" --target-env=vulkan1.3 -O0 "$@" -o "$_out_spv"
  if command -v spirv-opt >/dev/null 2>&1; then
    # Selective scalar/local optimization passes WITHOUT --ssa-rewrite: promotes ~90% of unpack
    # local variables to SSA registers while guaranteeing zero OpPhi of OpTypeCooperativeMatrixKHR!
    spirv-opt --merge-return --inline-entry-points-exhaustive --eliminate-dead-functions \
      --eliminate-local-single-block --eliminate-local-single-store \
      --simplify-instructions --redundancy-elimination --eliminate-dead-code-aggressive --ccp \
      "$_out_spv" -o "${_out_spv}.tmp"
    mv "${_out_spv}.tmp" "$_out_spv"
  fi
  if command -v spirv-dis >/dev/null 2>&1; then
    _coop_ids=$(spirv-dis "$_out_spv" | awk '/OpTypeCooperativeMatrixKHR/ { gsub(/^ +/, ""); print $1 }')
    for _cid in $_coop_ids; do
      if spirv-dis "$_out_spv" | grep -qE "OpPhi ${_cid}( |$)"; then
        echo "ERROR: $_out_spv contains OpPhi of cooperative matrix type $_cid (crashes Adreno 840)!" >&2
        exit 1
      fi
    done
  fi
}

compile_mb_shaders() {
  _glslc="$1"
  _sh="$SCRIPT_DIR/shaders/math_bench"
  _out="$SCRIPT_DIR/shaders/spv_mb"
  mkdir -p "$_out"
  rm -f "$_out"/*.spv

  "$_glslc" --target-env=vulkan1.3 -O "$_sh/mb_read_roofline.comp" -o "$_out/mb_read_roofline.spv"
  "$_glslc" --target-env=vulkan1.3 -O "$_sh/mb_arith_f32.comp" -o "$_out/mb_arith_f32.spv"
  "$_glslc" --target-env=vulkan1.3 -O "$_sh/mb_arith_f16.comp" -o "$_out/mb_arith_f16.spv"
  "$_glslc" --target-env=vulkan1.3 -O "$_sh/mb_arith_idot.comp" -o "$_out/mb_arith_idot.spv"
  compile_coop_shader "$_glslc" "$_out/mb_coop_test_f16.spv" "$_sh/mb_coop_test_f16.comp"
  compile_coop_shader "$_glslc" "$_out/mb_coop_test_s8.spv" "$_sh/mb_coop_test_s8.comp"
  compile_coop_shader "$_glslc" "$_out/mb_arith_coop_s8.spv" "$_sh/mb_arith_coop_s8.comp"
  compile_coop_shader "$_glslc" "$_out/mb_arith_coop_f16.spv" "$_sh/mb_arith_coop_f16.comp"

  "$_glslc" --target-env=vulkan1.3 -O "$SCRIPT_DIR/shaders/p953_gemv.comp" -o "$_out/p953_gemv.spv"
  "$_glslc" --target-env=vulkan1.3 -O "$SCRIPT_DIR/shaders/p953_gemv_m2.comp" -o "$_out/p953_gemv_m2.spv"
  "$_glslc" --target-env=vulkan1.3 -O "$SCRIPT_DIR/shaders/p953_gemv_mb.comp" -o "$_out/p953_gemv_mb.spv"

  "$_glslc" --target-env=vulkan1.3 -O "$_sh/mb_exp_base_m2.comp" -o "$_out/mb_exp_base_m2.spv"
  "$_glslc" --target-env=vulkan1.3 -O "$_sh/mb_exp_base_mb.comp" -o "$_out/mb_exp_base_mb.spv"

  for m in 1 2 4; do
    "$_glslc" --target-env=vulkan1.3 -O -DM_TILE=$m "$_sh/mb_exp_arma_f16.comp" -o "$_out/mb_exp_arma_f16_m$m.spv"
    "$_glslc" --target-env=vulkan1.3 -O -DM_TILE=$m "$_sh/mb_p953_arma_f16.comp" -o "$_out/mb_p953_arma_f16_m$m.spv"
    "$_glslc" --target-env=vulkan1.3 -O -DM_TILE=$m "$_sh/mb_exp_pr45_idot.comp" -o "$_out/mb_exp_pr45_m$m.spv"
    "$_glslc" --target-env=vulkan1.3 -O -DM_TILE=$m "$_sh/mb_exp_armb_idot.comp" -o "$_out/mb_exp_armb_m$m.spv"
    "$_glslc" --target-env=vulkan1.3 -O -DM_TILE=$m "$_sh/mb_p953_armb_idot.comp" -o "$_out/mb_p953_armb_m$m.spv"
    "$_glslc" --target-env=vulkan1.3 -O -DM_TILE=$m "$_sh/mb_exp_k64_fp32.comp" -o "$_out/mb_exp_k64_fp32_m$m.spv"
    "$_glslc" --target-env=vulkan1.3 -O -DM_TILE=$m "$_sh/mb_exp_k64_idot.comp" -o "$_out/mb_exp_k64_idot_m$m.spv"
  done
  "$_glslc" --target-env=vulkan1.3 -O -DUSE_SLM_1LANE -DM_TILE=4 "$_sh/mb_exp_pr45_idot.comp" -o "$_out/mb_exp_pr45_slm_m4.spv"
  "$_glslc" --target-env=vulkan1.3 -O -DUSE_SLM_1LANE -DM_TILE=4 "$_sh/mb_exp_armb_idot.comp" -o "$_out/mb_exp_armb_slm_m4.spv"
  "$_glslc" --target-env=vulkan1.3 -O -DUSE_SLM_1LANE -DM_TILE=8 "$_sh/mb_exp_armb_idot.comp" -o "$_out/mb_exp_armb_slm_m8.spv"
  "$_glslc" --target-env=vulkan1.3 -O -DM_TILE=4 "$_sh/mb_exp_k64_idot_slm.comp" -o "$_out/mb_exp_k64_slm_m4.spv"
  "$_glslc" --target-env=vulkan1.3 -O -DM_TILE=8 "$_sh/mb_exp_k64_idot_slm.comp" -o "$_out/mb_exp_k64_slm_m8.spv"

  compile_coop_shader "$_glslc" "$_out/mb_exp_armc_down.spv" -DN_TILE=32 -DFUSED_GU=0 -DM_TILES=1 "$_sh/mb_exp_armc_coop_s8.comp"
  compile_coop_shader "$_glslc" "$_out/mb_exp_armc_down_m4.spv" -DN_TILE=16 -DFUSED_GU=0 -DM_TILES=4 "$_sh/mb_exp_armc_coop_s8.comp"
  compile_coop_shader "$_glslc" "$_out/mb_exp_armc_gu.spv" -DN_TILE=16 -DFUSED_GU=1 -DM_TILES=1 "$_sh/mb_exp_armc_coop_s8.comp"
  compile_coop_shader "$_glslc" "$_out/mb_exp_armc_gu_m2.spv" -DN_TILE=16 -DFUSED_GU=1 -DM_TILES=2 "$_sh/mb_exp_armc_coop_s8.comp"
  compile_coop_shader "$_glslc" "$_out/mb_p953_armc.spv" -DN_TILE=32 -DM_TILES=1 "$_sh/mb_p953_armc_coop_s8.comp"
  compile_coop_shader "$_glslc" "$_out/mb_p953_armc_n16.spv" -DN_TILE=16 -DM_TILES=1 "$_sh/mb_p953_armc_coop_s8.comp"
  compile_coop_shader "$_glslc" "$_out/mb_p953_armc_m4.spv" -DN_TILE=16 -DM_TILES=4 "$_sh/mb_p953_armc_coop_s8.comp"

  compile_coop_shader "$_glslc" "$_out/mb_exp_p1_down.spv" -DN_TILE=32 -DFUSED_GU=0 -DM_TILES=1 "$_sh/mb_exp_p1_coop_f16.comp"
  compile_coop_shader "$_glslc" "$_out/mb_exp_p1_down_m4.spv" -DN_TILE=16 -DFUSED_GU=0 -DM_TILES=4 "$_sh/mb_exp_p1_coop_f16.comp"
  compile_coop_shader "$_glslc" "$_out/mb_exp_p1_gu.spv" -DN_TILE=16 -DFUSED_GU=1 -DM_TILES=1 "$_sh/mb_exp_p1_coop_f16.comp"
  compile_coop_shader "$_glslc" "$_out/mb_exp_p1_gu_m2.spv" -DN_TILE=16 -DFUSED_GU=1 -DM_TILES=2 "$_sh/mb_exp_p1_coop_f16.comp"
  compile_coop_shader "$_glslc" "$_out/mb_p953_p1.spv" -DN_TILE=32 -DM_TILES=1 "$_sh/mb_p953_p1_coop_f16.comp"
  compile_coop_shader "$_glslc" "$_out/mb_p953_p1_n16.spv" -DN_TILE=16 -DM_TILES=1 "$_sh/mb_p953_p1_coop_f16.comp"
  compile_coop_shader "$_glslc" "$_out/mb_p953_p1_m4.spv" -DN_TILE=16 -DM_TILES=4 "$_sh/mb_p953_p1_coop_f16.comp"

  if command -v spirv-val >/dev/null 2>&1; then
    for _spv in "$_out"/*.spv; do
      spirv-val --target-env vulkan1.3 "$_spv"
    done
  fi
}

GLSLC_USE=$(pick_glslc)
: "${GLSLC_USE:?Could not find glslc supporting Vulkan 1.3 + GL_KHR_cooperative_matrix}"
compile_mb_shaders "$GLSLC_USE"

if [ "${HOST:-0}" = "1" ]; then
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
  cc -O3 -DMB_SLAB_BYTES='(32ull*1024ull*1024ull)' $VK_INC_FLAG -c "$SCRIPT_DIR/vk_math_bench_l0.c" -o "$OUT_DIR/vk_math_bench_l0.o"
  "$ZIG" build-exe -O ReleaseFast \
    -I "$SCRIPT_DIR" \
    -lc -lvulkan -lm \
    "$OUT_DIR/vk_math_bench_l0.o" \
    -Mroot="$SCRIPT_DIR/ternary_math_bench.zig" \
    -femit-bin="$OUT_DIR/ternary-math-bench"
  ls -lh "$OUT_DIR/ternary-math-bench"
  exec "$OUT_DIR/ternary-math-bench"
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
mkdir -p "$VK_OUT_DIR"

. "$SCRIPT_DIR/toolchain.sh"
write_libc 35 "$VK_OUT_DIR/libc35.txt"
"$TOOL/bin/aarch64-linux-android35-clang" -O3 -c "$SCRIPT_DIR/vk_math_bench_l0.c" -o "$VK_OUT_DIR/vk_math_bench_l0.o"
"$ZIG" build-exe -O ReleaseFast \
  -target aarch64-linux-android \
  -mcpu baseline \
  --libc "$VK_OUT_DIR/libc35.txt" \
  -I "$SCRIPT_DIR" \
  -I "$SYSROOT/usr/include" \
  -L "$SYSROOT/usr/lib/aarch64-linux-android/35" \
  -lc -lvulkan \
  "$VK_OUT_DIR/vk_math_bench_l0.o" \
  -Mroot="$SCRIPT_DIR/ternary_math_bench.zig" \
  -femit-bin="$VK_OUT_DIR/ternary-math-bench"
ls -lh "$VK_OUT_DIR/ternary-math-bench"
