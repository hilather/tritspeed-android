#!/bin/sh
# One-command build from a clean clone:
#   engine/ (libtensorfold_vulkan.so) -> JNI bridge (libtensorfold_chat.so) -> Gradle APK.
# Usage:
#   sh scripts/build-apk.sh           # builds debug APK
#   sh scripts/build-apk.sh release   # builds release APK (set TF_STORE_* env vars for signing)
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"

VARIANT="${1:-debug}"
case "$VARIANT" in
  debug|--debug)
    GRADLE_TASK="assembleDebug"
    APK_OUT="app/build/outputs/apk/debug/app-debug.apk"
    ;;
  release|--release)
    GRADLE_TASK="assembleRelease"
    APK_OUT="app/build/outputs/apk/release/app-release.apk"
    ;;
  *)
    echo "Usage: $0 [debug|release]" >&2
    exit 2
    ;;
esac

# Auto-detect ANDROID_HOME if unset.
if [ -z "${ANDROID_HOME:-}" ]; then
  for sdk in "${ANDROID_SDK_ROOT:-}" "$HOME/.local/opt/android-sdk" "$HOME/Android/Sdk"; do
    if [ -n "$sdk" ] && [ -d "$sdk/platforms" ]; then
      ANDROID_HOME="$sdk"
      export ANDROID_HOME
      break
    fi
  done
fi
: "${ANDROID_HOME:?Set ANDROID_HOME to the Android SDK directory (platform 36)}"

# Auto-detect JDK 17+ if java is not directly usable (e.g. mise-managed Zulu JDK).
if [ -z "${JAVA_HOME:-}" ]; then
  if ! java -version >/dev/null 2>&1; then
    for cand in "$HOME/.local/share/mise/installs/java"/*; do
      if [ -x "$cand/bin/java" ]; then
        JAVA_HOME="$cand"
        export JAVA_HOME
        PATH="$JAVA_HOME/bin:$PATH"
        export PATH
        break
      fi
    done
  fi
fi

sh "$ROOT/scripts/build-native.sh"
"$ROOT/gradlew" "$GRADLE_TASK"

if [ -f "$APK_OUT" ]; then
  echo "APK built: $ROOT/$APK_OUT"
  ls -lh "$APK_OUT"
fi
