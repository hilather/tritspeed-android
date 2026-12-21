#!/bin/sh
# Builds the in-tree native libraries into app/src/main/jniLibs/arm64-v8a:
#   libtensorfold_vulkan.so  the TensorFold Vulkan engine (from engine/vulkan_m1/build_android_lib.sh)
#   libtensorfold_chat.so    the JNI bridge (app/src/main/cpp/chat_jni.c), linked against it
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)

# Auto-detect ANDROID_HOME / ANDROID_NDK_HOME when not explicitly set.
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
export ANDROID_NDK_HOME

# Auto-detect Zig 0.17.0 when ZIG is not explicitly set.
if [ -z "${ZIG:-}" ]; then
  if [ -x "$HOME/.local/share/mise/installs/zig/0.17.0/zig" ]; then
    ZIG="$HOME/.local/share/mise/installs/zig/0.17.0/zig"
  elif command -v zig >/dev/null 2>&1; then
    ZIG=$(command -v zig)
  fi
fi
: "${ZIG:?Set ZIG to a Zig 0.17.0 executable}"
export ZIG

VK_OUT_DIR=${VK_OUT_DIR:-$ROOT/.native}
export VK_OUT_DIR

if [ -z "${NDK_HOST_TAG:-}" ]; then
  case "$(uname -s)" in
    Linux) HOST=linux-x86_64 ;;
    Darwin) HOST=darwin-x86_64 ;;
    *) HOST=linux-x86_64 ;;
  esac
else
  HOST=$NDK_HOST_TAG
fi
export NDK_HOST_TAG="$HOST"

TOOL="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/$HOST"
JNI="$ROOT/app/src/main/jniLibs/arm64-v8a"
mkdir -p "$VK_OUT_DIR" "$JNI"

sh "$ROOT/engine/vulkan_m1/build_android_lib.sh"

"$TOOL/bin/aarch64-linux-android28-clang" -O2 -fPIC -shared "$ROOT/app/src/main/cpp/chat_jni.c" \
  -L "$VK_OUT_DIR" -ltensorfold_vulkan -ldl \
  -Wl,-z,max-page-size=16384 -Wl,-soname,libtensorfold_chat.so \
  -o "$VK_OUT_DIR/libtensorfold_chat.so"

# Debug info would carry the build machine's paths; the app ships stripped libraries.
"$TOOL/bin/llvm-strip" --strip-debug -o "$JNI/libtensorfold_vulkan.so" "$VK_OUT_DIR/libtensorfold_vulkan.so"
"$TOOL/bin/llvm-strip" --strip-debug -o "$JNI/libtensorfold_chat.so" "$VK_OUT_DIR/libtensorfold_chat.so"
rm -f "$JNI/libtensorfold_engine.so"

# Optional local NPU skeleton build: runs automatically only when the user has a local Hexagon SDK.
if [ -n "${HEXAGON_SDK_ROOT:-}" ] && [ -d "$HEXAGON_SDK_ROOT" ]; then
  sh "$ROOT/scripts/build-hmx-skel.sh"
else
  rm -f "$JNI/libhmx_prefill_skel.so"
fi

echo "Native libraries ready in $JNI:"
ls -lh "$JNI"/lib*.so
