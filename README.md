# TritSpeed for Android

On-device 35B MoE language model chat for Android phones (Vulkan GPU, flash-streamed experts,
two-tokens-per-pass draft head, files & PDFs, configurable context windows up to 32,768 tokens,
and local Connect / Server mode API).

Based on [LocalFrontier](https://github.com/ThinkOffApp/tensorfold-android) (AGPL-3.0) and the
[TensorFold](https://github.com/ThinkOffApp/TensorFold) engine (Apache-2.0, originally
[ashhart/TensorFold](https://github.com/ashhart/TensorFold)).

## Repository Layout

```text
tritspeed-android/
  app/                   Android app (Java UI, JNI bridge, manifest, resources)
  engine/
    vulkan_m1/           Vulkan Android engine (Zig, C, GLSL compute shaders, build scripts)
    zig/                 Exact Zig module closure compiled by libtensorfold_vulkan.so
    LICENSE              Apache-2.0
    NOTICE               TensorFold NOTICE + TritSpeed modification list
  connect/               OpenAI-compatible local Connect / Server mode docs & example (MIT)
  docs/brand/            Original TritSpeed icon and branding assets
  scripts/
    build-apk.sh         One-command clean build: engine -> JNI -> APK
    build-native.sh      Builds libtensorfold_vulkan.so + libtensorfold_chat.so into jniLibs
    run-tests.sh         App JVM unit tests (incl. PDF extraction) + engine Zig host tests
    port-upstream.sh     Helper for porting upstream commits with path rewriting
  tests/                 App unit tests and bundled test fixtures (sample.pdf, notes-golden.json)
  LICENSE                AGPL-3.0-only (governs the combined app)
  NOTICE                 Combined attribution & modification notice
  THIRD_PARTY_NOTICES.md Third-party software notices (incl. pdfbox-android)
  TRADEMARKS.md          Upstream trademark terms (carried over from tensorfold-android)
```

## Build from a Clean Clone

### Prerequisites

- **JDK 17+** (JDK 21 tested)
- **Android SDK** (API 36 platform + build-tools) and **Android NDK 27.2**
- **Zig 0.17.0**
- **glslc** (from the Android NDK `shader-tools` or system PATH)

### Build APK (one command)

```sh
sh scripts/build-apk.sh          # debug APK -> app/build/outputs/apk/debug/app-debug.apk
sh scripts/build-apk.sh release  # release APK (pass TF_STORE_* env vars for signing)
```

`build-apk.sh` auto-detects `ANDROID_HOME`, `ANDROID_NDK_HOME`, `ZIG`, and `JAVA_HOME` in standard
locations (or honors explicit environment variables), compiles the in-tree `engine/` shaders and
`libtensorfold_vulkan.so` (`-O ReleaseFast`, 16 KB pages), compiles `libtensorfold_chat.so`,
strips debug symbols into `app/src/main/jniLibs/arm64-v8a/`, and builds the APK with Gradle.

### How Gradle Picks Up Engine Libraries

`app/src/main/jniLibs/` is gitignored so compiled `.so` binaries are never committed. Gradle
packages everything under `app/src/main/jniLibs/arm64-v8a/` into the APK's `lib/arm64-v8a/`:

- **Required engine libraries** (built and stripped into `app/src/main/jniLibs/arm64-v8a/` by
  `sh scripts/build-native.sh`):
  - `app/src/main/jniLibs/arm64-v8a/libtensorfold_vulkan.so` — TensorFold Vulkan engine
    (compiled by `engine/vulkan_m1/build_android_lib.sh`)
  - `app/src/main/jniLibs/arm64-v8a/libtensorfold_chat.so` — JNI bridge
    (`app/src/main/cpp/chat_jni.c`)
- **Optional Hexagon NPU skeleton** (enables the experimental NPU prompt-reading option in
  Settings on Snapdragon Hexagon v81 devices):
  - `app/src/main/jniLibs/arm64-v8a/libhmx_prefill_skel.so` — built automatically by
    `scripts/build-native.sh` when `HEXAGON_SDK_ROOT` is set (via `scripts/build-hmx-skel.sh`),
    or built without the Qualcomm SDK by running `sh scripts/build-hmx-skel-cleanroom.sh`
    *after* `scripts/build-native.sh` and before `./gradlew`.
- **Prebuilt libraries**: if you already built the `.so` files elsewhere, copy both
  `libtensorfold_vulkan.so` and `libtensorfold_chat.so` (and optionally `libhmx_prefill_skel.so`)
  into `app/src/main/jniLibs/arm64-v8a/` before running `./gradlew assembleDebug` or
  `./gradlew assembleRelease`.
- **Missing-library guard**: Gradle's `verifyNativeLibs` task runs automatically before both
  debug and release APK packaging and fails loudly if either required `.so` is missing from
  `app/src/main/jniLibs/arm64-v8a/`. To run a non-runnable UI-only compile check without building
  native libraries, pass `-PTF_ALLOW_MISSING_NATIVE_LIBS=true`.

### Run Tests

```sh
sh scripts/run-tests.sh
```

Runs all 16 app JVM test suites (including `FilesAndScreenshotsTest` and `PdfExtractionTest` on
`tests/sample.pdf`) plus all 8 kept engine host `zig test` suites (`dry`, `heretic_edit`,
`perf_runtime`, `ple_decode`, `think_template`, `ts_gears`, `ts_pack`, `ngram_geometry`).

## Porting Upstream Fixes

This repository keeps full Git authorship history from both upstream trees. To port an upstream
commit later:

```sh
git remote add upstream-app https://github.com/ThinkOffApp/tensorfold-android.git
git remote add upstream-engine https://github.com/ThinkOffApp/TensorFold.git
git fetch upstream-engine
sh scripts/port-upstream.sh engine <commit-sha>
```

## Import Provenance

Created on 2026-12-20 with full per-file Git history preserved via `git-filter-repo`:

- **App source commit:** `hilather/tensorfold-android` @ `0582223` (`feat/tritspeed-files-screenshots`,
  including `claude/tritspeed-heretic-memory` @ `d5b2b1a`, `feat/tritspeed-branding` @ `dd66141`,
  and `fork/heretic-web-thinking-dry` @ `f875b11`)
- **Engine source commit:** `hilather/TensorFold` @ `f3462f83d` (`claude/ts-android-reload-on-env`,
  exact compiler-derived closure of 1,125 files built by `vulkan_m1/build_android_lib.sh`)

## Licences & Trademarks

- Combined app: **AGPL-3.0-only** ([LICENSE](LICENSE)).
- In-tree engine (`engine/`): **Apache-2.0** ([engine/LICENSE](engine/LICENSE), [engine/NOTICE](engine/NOTICE)).
- Local Connect docs & example (`connect/`): **MIT** ([connect/LICENSE](connect/LICENSE)).
- Third-party notices (including `com.tom-roush:pdfbox-android`): [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- Trademarks: [TRADEMARKS.md](TRADEMARKS.md) — **LocalFrontier**, **ThinkOff**, and **TensorFold**
  remain the trademarks of their respective owners.
