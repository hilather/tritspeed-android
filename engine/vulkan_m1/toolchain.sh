# Sourced by the build scripts: toolchain and output locations from the environment.
: "${ANDROID_NDK_HOME:?Set ANDROID_NDK_HOME to the Android NDK directory (27.2 is the tested one)}"
: "${ZIG:?Set ZIG to a Zig 0.17.0 executable}"
: "${VK_OUT_DIR:?Set VK_OUT_DIR to the directory that receives the built files}"
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
if [ -z "${NDK_HOST_TAG:-}" ]; then
  case "$(uname -s)" in
    Linux) HOST=linux-x86_64 ;;
    Darwin) HOST=darwin-x86_64 ;;
    *) HOST=linux-x86_64 ;;
  esac
else
  HOST=$NDK_HOST_TAG
fi
TOOL="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/$HOST"
SYSROOT="$TOOL/sysroot"
GLSLC="$ANDROID_NDK_HOME/shader-tools/$HOST/glslc"
if [ ! -x "$GLSLC" ]; then
  GLSLC=$(command -v glslc)
fi
mkdir -p "$VK_OUT_DIR"

# The Zig sources embed shaders/spv/*.spv, so the compiled shaders stay beside the sources (ignored by Git).
compile_coop_spv() {
  _glslc="$1"
  _out_spv="$2"
  shift 2
  "$_glslc" --target-env=vulkan1.3 -O0 "$@" -o "$_out_spv"
  if command -v spirv-opt >/dev/null 2>&1; then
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

compile_shaders() {
  mkdir -p "$ROOT/vulkan_m1/shaders/spv"
  glslc_idot="$GLSLC"
  if ! printf '#version 450\n#extension GL_EXT_integer_dot_product : require\nlayout(local_size_x=1) in; void main(){}\n' \
       | "$glslc_idot" --target-env=vulkan1.2 -fshader-stage=comp - -o /dev/null 2>/dev/null; then
    sys_glslc=$(command -v glslc 2>/dev/null || true)
    if [ -n "$sys_glslc" ] && printf '#version 450\n#extension GL_EXT_integer_dot_product : require\nlayout(local_size_x=1) in; void main(){}\n' \
       | "$sys_glslc" --target-env=vulkan1.2 -fshader-stage=comp - -o /dev/null 2>/dev/null; then
      glslc_idot="$sys_glslc"
    fi
  fi
  glslc_coop="$glslc_idot"
  if [ -x /usr/bin/glslc ]; then
    glslc_coop=/usr/bin/glslc
  fi
  for f in "$ROOT/vulkan_m1/shaders"/*.comp; do
    base=$(basename "$f" .comp)
    if [ "$base" = "q4_coop_s8_gemm" ] || [ "$base" = "qsa_attn_coop_f16" ]; then
      compile_coop_spv "$glslc_coop" "$ROOT/vulkan_m1/shaders/spv/$base.spv" "$f"
    elif grep -q 'GL_EXT_integer_dot_product' "$f"; then
      "$glslc_idot" --target-env=vulkan1.2 -O "$f" -o "$ROOT/vulkan_m1/shaders/spv/$base.spv"
    else
      "$GLSLC" --target-env=vulkan1.2 -O "$f" -o "$ROOT/vulkan_m1/shaders/spv/$base.spv"
    fi
  done
  for base in \
    moe_ptq_gate_up_m2 moe_ptq_down_m2 \
    moe_ptq_gate_up_m2_sc moe_ptq_down_m2_sc \
    moe_ptq_gate_up_mb moe_ptq_down_mb \
    moe_ptq_gate_up_mb_sc moe_ptq_down_mb_sc; do
    "$GLSLC" --target-env=vulkan1.2 -O -DTS_BITCOS_1P=1 \
      "$ROOT/vulkan_m1/shaders/$base.comp" \
      -o "$ROOT/vulkan_m1/shaders/spv/${base}_bc.spv"
    "$GLSLC" --target-env=vulkan1.2 -O -DTS_SCALE_CB8=1 \
      "$ROOT/vulkan_m1/shaders/$base.comp" \
      -o "$ROOT/vulkan_m1/shaders/spv/${base}_cb8.spv"
    "$GLSLC" --target-env=vulkan1.2 -O -DTS_BITCOS_1P=1 -DTS_SCALE_CB8=1 \
      "$ROOT/vulkan_m1/shaders/$base.comp" \
      -o "$ROOT/vulkan_m1/shaders/spv/${base}_bc_cb8.spv"
  done
  for base in \
    moe_ptq_gate_up_idot_v2_mb moe_ptq_down_idot_v2_mb \
    moe_ptq_gate_up_idot_v2_mb_sc moe_ptq_down_idot_v2_mb_sc; do
    "$glslc_idot" --target-env=vulkan1.2 -O -DTS_SCALE_CB8=1 \
      "$ROOT/vulkan_m1/shaders/$base.comp" \
      -o "$ROOT/vulkan_m1/shaders/spv/${base}_cb8.spv"
  done
}

# write_libc <api level> <file>: the libc description Zig needs to link against the NDK's Bionic.
write_libc() {
  cat > "$2" <<LIBC
include_dir=$SYSROOT/usr/include
sys_include_dir=$SYSROOT/usr/include/aarch64-linux-android
crt_dir=$SYSROOT/usr/lib/aarch64-linux-android/$1
msvc_lib_dir=
kernel32_lib_dir=
gcc_dir=
darwin_sdk_dir=
cc_dir=$SYSROOT/usr/lib/aarch64-linux-android/$1
LIBC
}

# build_harness <root .zig> <binary name>: a command-line test binary for `adb shell` (API 35).
build_harness() {
  compile_shaders
  write_libc 35 "$VK_OUT_DIR/libc35.txt"
  "$TOOL/bin/aarch64-linux-android35-clang" -O3 -c "$ROOT/vulkan_m1/vk_layer0.c" -o "$VK_OUT_DIR/vk_layer0.o"
  "$ZIG" build-exe -O ReleaseFast \
    -target aarch64-linux-android \
    -mcpu baseline \
    --libc "$VK_OUT_DIR/libc35.txt" \
    -I "$ROOT/vulkan_m1" \
    -I "$SYSROOT/usr/include" \
    -L "$SYSROOT/usr/lib/aarch64-linux-android/35" \
    -lc -lvulkan \
    "$VK_OUT_DIR/vk_layer0.o" \
    --dep qwen4 --dep hybrid_ngram \
    -Mroot="$ROOT/vulkan_m1/$1" \
    --dep core --dep hybrid_ngram --dep sys \
    -Mqwen4="$ROOT/zig/qwen4_family.zig" \
    -Mhybrid_ngram="$ROOT/zig/src/families/flashnext/ngram_geometry.zig" \
    --dep bf16_round --dep sys --dep profile --dep save_guard --dep checkpoint_config \
    -Mcore="$ROOT/zig/src/core/root.zig" \
    -Mbf16_round="$ROOT/zig/src/core/bf16_round.zig" \
    -Msys="$ROOT/zig/src/platform/sys.zig" \
    -Mprofile="$ROOT/zig/src/core/profile.zig" \
    -Msave_guard="$ROOT/zig/src/core/save_guard.zig" \
    -Mcheckpoint_config="$ROOT/zig/src/core/checkpoint_config.zig" \
    -femit-bin="$VK_OUT_DIR/$2"
  ls -lh "$VK_OUT_DIR/$2"
}
