#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

# Auto-detect JDK if javac is not directly runnable (e.g. mise-managed JDK).
if [ -z "${JAVA_HOME:-}" ]; then
    if ! javac -version >/dev/null 2>&1; then
        for cand in "$HOME/.local/share/mise/installs/java"/*; do
            if [ -x "$cand/bin/javac" ]; then
                JAVA_HOME="$cand"
                export JAVA_HOME
                break
            fi
        done
    fi
fi

JAVAC="${JAVA_HOME:+$JAVA_HOME/bin/}javac"
JAVA="${JAVA_HOME:+$JAVA_HOME/bin/}java"
JAR="${JAVA_HOME:+$JAVA_HOME/bin/}jar"

ANDROID_JAR="${ANDROID_JAR:-}"
if [ -z "$ANDROID_JAR" ]; then
    for sdk in "${ANDROID_HOME:-}" "${ANDROID_SDK_ROOT:-}" "$HOME/.local/opt/android-sdk" "$HOME/Android/Sdk"; do
        if [ -n "$sdk" ] && [ -d "$sdk/platforms" ]; then
            cand=$(ls -d "$sdk"/platforms/android-*/android.jar 2>/dev/null | sort -V | tail -n 1 || true)
            if [ -n "$cand" ]; then ANDROID_JAR="$cand"; break; fi
        fi
    done
fi
if [ -z "$ANDROID_JAR" ] || [ ! -f "$ANDROID_JAR" ]; then
    echo "Set ANDROID_HOME or ANDROID_JAR to a valid android.jar" >&2
    exit 1
fi

JSON_JAR="${ORG_JSON_JAR:-/tmp/tf-test-org-json.jar}"
if [ ! -f "$JSON_JAR" ]; then
    curl -fsSL "https://repo1.maven.org/maven2/org/json/json/20240303/json-20240303.jar" -o "$JSON_JAR"
fi

PDFBOX_AAR="${PDFBOX_ANDROID_AAR:-}"
if [ -z "$PDFBOX_AAR" ]; then
    PDFBOX_AAR=$(find "$HOME/.gradle/caches" -name 'pdfbox-android-2.0.27.0.aar' 2>/dev/null | head -n 1 || true)
fi
if [ -z "$PDFBOX_AAR" ] || [ ! -f "$PDFBOX_AAR" ]; then
    PDFBOX_AAR="/tmp/tf-test-pdfbox-android-2.0.27.0.aar"
    if [ ! -f "$PDFBOX_AAR" ]; then
        curl -fsSL "https://repo1.maven.org/maven2/com/tom-roush/pdfbox-android/2.0.27.0/pdfbox-android-2.0.27.0.aar" -o "$PDFBOX_AAR"
    fi
fi

out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT HUP INT TERM

mkdir -p "$out/pdfbox"
(cd "$out/pdfbox" && "$JAR" xf "$PDFBOX_AAR" classes.jar assets)
PDFBOX_CP="$out/pdfbox/classes.jar:$out/pdfbox/assets"

# Minimal Android shims so pdfbox-android's PDFTextStripper can run on host JVM in unit tests.
mkdir -p "$out/shim/android/util" "$out/shim/android/graphics"
cat > "$out/shim/android/util/Log.java" <<'EOF'
package android.util;
public final class Log {
    public static int d(String t, String m) { return 0; }
    public static int i(String t, String m) { return 0; }
    public static int w(String t, String m) { return 0; }
    public static int w(String t, String m, Throwable tr) { return 0; }
    public static int e(String t, String m) { return 0; }
    public static int e(String t, String m, Throwable tr) { return 0; }
    public static int v(String t, String m) { return 0; }
    public static boolean isLoggable(String t, int l) { return false; }
}
EOF
cat > "$out/shim/android/graphics/Path.java" <<'EOF'
package android.graphics;
public class Path {
    public enum FillType { WINDING, EVEN_ODD, INVERSE_WINDING, INVERSE_EVEN_ODD }
    public enum Op { DIFFERENCE, INTERSECT, UNION, XOR, REVERSE_DIFFERENCE }
    public enum Direction { CW, CCW }
    public Path() {}
    public Path(Path src) {}
    public void moveTo(float x, float y) {}
    public void lineTo(float x, float y) {}
    public void cubicTo(float x1, float y1, float x2, float y2, float x3, float y3) {}
    public void quadTo(float x1, float y1, float x2, float y2) {}
    public void close() {}
    public void reset() {}
    public void rewind() {}
    public void setFillType(FillType ft) {}
    public void computeBounds(RectF bounds, boolean exact) {}
    public void transform(Matrix matrix) {}
    public void transform(Matrix matrix, Path dst) {}
    public boolean op(Path path, Op op) { return true; }
    public void addPath(Path src) {}
    public void addRect(float l, float t, float r, float b, Direction dir) {}
}
EOF
cat > "$out/shim/android/graphics/RectF.java" <<'EOF'
package android.graphics;
public class RectF {
    public float left, top, right, bottom;
    public RectF() {}
    public RectF(float l, float t, float r, float b) { left = l; top = t; right = r; bottom = b; }
    public RectF(RectF r) { if (r != null) { left = r.left; top = r.top; right = r.right; bottom = r.bottom; } }
    public float width() { return right - left; }
    public float height() { return bottom - top; }
    public void set(float l, float t, float r, float b) { left = l; top = t; right = r; bottom = b; }
    public boolean isEmpty() { return left >= right || top >= bottom; }
}
EOF
cat > "$out/shim/android/graphics/PointF.java" <<'EOF'
package android.graphics;
public class PointF {
    public float x, y;
    public PointF() {}
    public PointF(float x, float y) { this.x = x; this.y = y; }
    public void set(float x, float y) { this.x = x; this.y = y; }
}
EOF
cat > "$out/shim/android/graphics/Matrix.java" <<'EOF'
package android.graphics;
public class Matrix {
    private final float[] v = {1,0,0, 0,1,0, 0,0,1};
    public Matrix() {}
    public Matrix(Matrix src) { if (src != null) System.arraycopy(src.v, 0, v, 0, 9); }
    public void getValues(float[] values) { System.arraycopy(v, 0, values, 0, 9); }
    public void setValues(float[] values) { System.arraycopy(values, 0, v, 0, 9); }
    public void reset() { float[] id = {1,0,0, 0,1,0, 0,0,1}; System.arraycopy(id, 0, v, 0, 9); }
    public void setScale(float sx, float sy) { reset(); v[0] = sx; v[4] = sy; }
    public void setRotate(float deg) { reset(); double r = Math.toRadians(deg); float c = (float)Math.cos(r), s = (float)Math.sin(r); v[0]=c; v[1]=-s; v[3]=s; v[4]=c; }
    public boolean postScale(float sx, float sy) { v[0]*=sx; v[1]*=sx; v[2]*=sx; v[3]*=sy; v[4]*=sy; v[5]*=sy; return true; }
    public boolean postConcat(Matrix other) { return preConcat(other); }
    public boolean preConcat(Matrix other) {
        if (other == null) return false;
        float[] a = v, b = other.v, r = new float[9];
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++)
            r[i*3+j] = a[i*3]*b[j] + a[i*3+1]*b[3+j] + a[i*3+2]*b[6+j];
        System.arraycopy(r, 0, v, 0, 9);
        return true;
    }
    public void mapPoints(float[] pts) {
        for (int i = 0; i + 1 < pts.length; i += 2) {
            float x = pts[i], y = pts[i+1];
            pts[i] = v[0]*x + v[1]*y + v[2];
            pts[i+1] = v[3]*x + v[4]*y + v[5];
        }
    }
    public boolean mapRect(RectF dst, RectF src) {
        float[] pts = {src.left, src.top, src.right, src.bottom};
        mapPoints(pts);
        dst.set(Math.min(pts[0], pts[2]), Math.min(pts[1], pts[3]), Math.max(pts[0], pts[2]), Math.max(pts[1], pts[3]));
        return true;
    }
}
EOF
"$JAVAC" -cp "$ANDROID_JAR" -d "$out/shim" \
    "$out/shim/android/util/Log.java" \
    "$out/shim/android/graphics/RectF.java" \
    "$out/shim/android/graphics/PointF.java" \
    "$out/shim/android/graphics/Matrix.java" \
    "$out/shim/android/graphics/Path.java"

SRC="app/src/main/java/com/thinkoff/tensorfold"
"$JAVAC" -cp "$out/shim:$PDFBOX_CP:$JSON_JAR:$ANDROID_JAR" -d "$out" \
    "$SRC/AppInfo.java" \
    "$SRC/EngineCaps.java" \
    "$SRC/HelpCatalog.java" \
    "$SRC/ContextWindow.java" \
    "$SRC/DocumentAttachment.java" \
    "$SRC/ImageAttachment.java" \
    "$SRC/ShareHelper.java" \
    "$SRC/PdfTextExtractor.java" \
    "$SRC/LibraryChunker.java" \
    "$SRC/LibraryQuery.java" \
    "$SRC/LibraryIndex.java" \
    "$SRC/LibraryIndexJobService.java" \
    "$SRC/DraftHeadBuilder.java" \
    "$SRC/SpeechText.java" \
    "$SRC/RichText.java" \
    "$SRC/SvgSanitizer.java" \
    "$SRC/MarkdownParser.java" \
    "$SRC/ChatContext.java" \
    "$SRC/StateStore.java" \
    "$SRC/ChatListFormat.java" \
    "$SRC/ChatStore.java" \
    "$SRC/ConnectHttp.java" \
    "$SRC/EngineSetup.java" \
    "$SRC/ModelCatalog.java" \
    "$SRC/ModelCheck.java" \
    "$SRC/ModelDownloader.java" \
    "$SRC/NotesMemory.java" \
    "$SRC/EngineBridge.java" \
    "$SRC/PerfStats.java" \
    "$SRC/Pace.java" \
    "$SRC/SecurePrefs.java" \
    "$SRC/ThinkParser.java" \
    "$SRC/WebSecurity.java" \
    "$SRC/WebTools.java" \
    "$SRC/AgentTools.java" \
    "$SRC/MemoryCleaner.java" \
    tests/SpeechTextTest.java \
    tests/RichTextTest.java \
    tests/MarkdownRenderTest.java \
    tests/AgentToolsParseTest.java \
    tests/ChatContextTest.java \
    tests/ChatListFormatTest.java \
    tests/ChatStoreTest.java \
    tests/StateStoreTest.java \
    tests/ConnectHttpTest.java \
    tests/ModelCatalogTest.java \
    tests/ModelCheckTest.java \
    tests/NotesMemoryTest.java \
    tests/ManifestSchemaTest.java \
    tests/ThinkParserTest.java \
    tests/WebToolsTest.java \
    tests/PerfSettingsTest.java \
    tests/MemoryCleanerTest.java \
    tests/DraftHeadBuilderTest.java \
    tests/FilesAndScreenshotsTest.java \
    tests/ShareHelperTest.java \
    tests/LibraryTest.java \
    tests/HelpCatalogTest.java \
    tests/PdfExtractionTest.java

echo "=== App unit tests ==="
for cls in SpeechTextTest RichTextTest MarkdownRenderTest AgentToolsParseTest ChatContextTest ChatListFormatTest ChatStoreTest StateStoreTest ConnectHttpTest ModelCatalogTest ModelCheckTest ManifestSchemaTest ThinkParserTest WebToolsTest PerfSettingsTest DraftHeadBuilderTest MemoryCleanerTest FilesAndScreenshotsTest ShareHelperTest LibraryTest; do
    "$JAVA" -cp "$out:$out/shim:$PDFBOX_CP:$JSON_JAR:$ANDROID_JAR" "com.thinkoff.tensorfold.$cls"
done
"$JAVA" -cp "$out:$out/shim:$PDFBOX_CP:$JSON_JAR:$ANDROID_JAR" com.thinkoff.tensorfold.HelpCatalogTest app/src/main/res/raw/help.md
"$JAVA" -cp "$out:$out/shim:$PDFBOX_CP:$JSON_JAR:$ANDROID_JAR" com.thinkoff.tensorfold.PdfExtractionTest tests/sample.pdf
"$JAVA" -cp "$out:$out/shim:$PDFBOX_CP:$JSON_JAR:$ANDROID_JAR" com.thinkoff.tensorfold.NotesMemoryTest tests/notes-golden.json
sh scripts/test-voice-text.sh

echo "=== Engine host tests (Zig) ==="
if [ -z "${ZIG:-}" ]; then
    if [ -x "$HOME/.local/share/mise/installs/zig/0.17.0/zig" ]; then
        ZIG="$HOME/.local/share/mise/installs/zig/0.17.0/zig"
    elif command -v zig >/dev/null 2>&1; then
        ZIG=$(command -v zig)
    fi
fi
if [ -n "${ZIG:-}" ] && [ -x "$ZIG" ]; then
    for tf in \
        engine/vulkan_m1/dry.zig \
        engine/vulkan_m1/heretic_edit.zig \
        engine/vulkan_m1/lora_adapter.zig \
        engine/vulkan_m1/perf_runtime.zig \
        engine/vulkan_m1/ple_decode.zig \
        engine/vulkan_m1/think_template.zig \
        engine/vulkan_m1/ts_gears.zig \
        engine/vulkan_m1/router_override.zig \
        engine/vulkan_m1/ts_pack.zig \
        engine/vulkan_m1/ts_sidecar.zig \
        engine/vulkan_m1/vk_batch_selftest.zig \
        engine/zig/src/families/flashnext/ngram_geometry.zig; do
        echo "zig test $tf"
        "$ZIG" test -lc "$tf"
    done
    if command -v python3 >/dev/null 2>&1 && python3 -c "import numpy" >/dev/null 2>&1; then
        echo "cross-language sidecar pack test (build_sinkguard_pack.py -> ts_sidecar.zig)"
        sc_dir="$out/ts_sidecar_selftest"
        rm -rf "$sc_dir"
        python3 scripts/build_sinkguard_pack.py --self-test "$sc_dir"
        TS_SIDECAR_TEST_DIR="$sc_dir" "$ZIG" test -lc engine/vulkan_m1/ts_sidecar.zig
        rm -rf "$sc_dir"
    fi
    echo "c test tests/vk_pipe_cache_test.c"
    "$ZIG" cc -O2 -Wall -Wextra -Werror tests/vk_pipe_cache_test.c -o "$out/vk_pipe_cache_test"
    "$out/vk_pipe_cache_test"
    if [ -f tests/p953_sn64_cpu_ref_test.c ]; then
        echo "c test tests/p953_sn64_cpu_ref_test.c"
        "$ZIG" cc -O2 -Wall -Wextra -Werror -ffp-contract=off tests/p953_sn64_cpu_ref_test.c -lm -o "$out/p953_sn64_cpu_ref_test"
        "$out/p953_sn64_cpu_ref_test"
    fi
    if [ -f tests/prefill_exact_m16_cpu_ref_test.c ]; then
        echo "c test tests/prefill_exact_m16_cpu_ref_test.c"
        "$ZIG" cc -O2 -Wall -Wextra -Werror -ffp-contract=off tests/prefill_exact_m16_cpu_ref_test.c -lm -o "$out/prefill_exact_m16_cpu_ref_test"
        "$out/prefill_exact_m16_cpu_ref_test"
    fi
    if [ -f engine/vulkan_m1/shaders/spv/moe_ptq_gate_up_idot_v2_mb.spv ] && [ -f /usr/lib/libvulkan.so -o -f /usr/lib/x86_64-linux-gnu/libvulkan.so.1 -o -f /usr/lib/libvulkan.so.1 ]; then
        vk_inc=""
        if [ ! -f /usr/include/vulkan/vulkan.h ]; then
            for cand in "${VULKAN_INCLUDE_DIR:-}" "$HOME/.local/opt/android-sdk/ndk/27.2.12479018/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/include"; do
                if [ -n "$cand" ] && [ -f "$cand/vulkan/vulkan.h" ]; then
                    mkdir -p "$out/vk_inc"
                    ln -sfn "$cand/vulkan" "$out/vk_inc/vulkan"
                    if [ -d "$cand/vk_video" ]; then ln -sfn "$cand/vk_video" "$out/vk_inc/vk_video"; fi
                    vk_inc="-I$out/vk_inc"
                    break
                fi
            done
        fi
        vk_env=""
        if [ -z "${VK_ICD_FILENAMES:-}" ] && [ -f /usr/share/vulkan/icd.d/nvidia_icd.json ]; then
            vk_env="VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json"
        fi
        echo "c test tests/ts_prefill_idot_mb_test.c"
        "$ZIG" cc -O2 -DSLAB_BYTES='(32ull*1024ull*1024ull)' $vk_inc tests/ts_prefill_idot_mb_test.c engine/vulkan_m1/vk_layer0.c -lvulkan -lm -lpthread -ldl -o "$out/ts_prefill_idot_mb_test"
        env $vk_env "$out/ts_prefill_idot_mb_test"
        if [ -f engine/vulkan_m1/shaders/spv/qsa_attn_coop_f16.spv ]; then
            echo "c test tests/qsa_attn_coop_test.c"
            "$ZIG" cc -O2 -DSLAB_BYTES='(32ull*1024ull*1024ull)' $vk_inc tests/qsa_attn_coop_test.c engine/vulkan_m1/vk_layer0.c -lvulkan -lm -lpthread -ldl -o "$out/qsa_attn_coop_test"
            env $vk_env "$out/qsa_attn_coop_test"
            echo "c test tests/vk_lazy_pipe_cache_test.c"
            "$ZIG" cc -O2 -Wall -Wextra -Werror -DSLAB_BYTES='(32ull*1024ull*1024ull)' $vk_inc tests/vk_lazy_pipe_cache_test.c engine/vulkan_m1/vk_layer0.c -lvulkan -lm -lpthread -ldl -o "$out/vk_lazy_pipe_cache_test"
            env $vk_env "$out/vk_lazy_pipe_cache_test"
        fi
        if [ -f engine/vulkan_m1/shaders/spv/q4_gemv_sn_mb.spv ] && [ -f tests/batch_bitexact_test.c ]; then
            echo "c test tests/batch_bitexact_test.c"
            "$ZIG" cc -O2 -DSLAB_BYTES='(128ull*1024ull*1024ull)' $vk_inc tests/batch_bitexact_test.c engine/vulkan_m1/vk_layer0.c -lvulkan -lm -lpthread -ldl -o "$out/batch_bitexact_test"
            env $vk_env "$out/batch_bitexact_test"
        fi
        if [ -f engine/vulkan_m1/shaders/spv/lora_a.spv ] && [ -f tests/lora_host_test.c ]; then
            echo "c test tests/lora_host_test.c"
            "$ZIG" cc -O2 -Wall -Wextra -Werror -DSLAB_BYTES='(128ull*1024ull*1024ull)' $vk_inc tests/lora_host_test.c engine/vulkan_m1/vk_layer0.c -lvulkan -lm -lpthread -ldl -o "$out/lora_host_test"
            env $vk_env "$out/lora_host_test"
        fi
        if [ -f engine/vulkan_m1/shaders/spv/p953_decode_s8.spv ] && [ -f tests/p953_kernels_test.c ]; then
            echo "zig test engine/vulkan_m1/ts_body.zig"
            "$ZIG" test -lc engine/vulkan_m1/ts_body.zig
            echo "c test tests/p953_kernels_test.c"
            "$ZIG" cc -O2 -DSLAB_BYTES='(64ull*1024ull*1024ull)' $vk_inc -Iengine/vulkan_m1 tests/p953_kernels_test.c engine/vulkan_m1/vk_layer0.c -lvulkan -lm -lpthread -ldl -o "$out/p953_kernels_test"
            env $vk_env "$out/p953_kernels_test"
        fi
        if [ -f engine/vulkan_m1/shaders/spv/p953_gemv_sn64_mb_r2.spv ] && [ -f tests/p953_batch_bitexact_test.c ]; then
            echo "c test tests/p953_batch_bitexact_test.c"
            "$ZIG" cc -O2 -Wall -Wextra -Werror -ffp-contract=off -DSLAB_BYTES='(128ull*1024ull*1024ull)' $vk_inc -Iengine/vulkan_m1 tests/p953_batch_bitexact_test.c engine/vulkan_m1/vk_layer0.c -lvulkan -lm -lpthread -ldl -o "$out/p953_batch_bitexact_test"
            env $vk_env "$out/p953_batch_bitexact_test"
        fi
        if [ -f engine/vulkan_m1/shaders/spv/p953_gemv_mb_m16.spv ] && [ -f tests/prefill_exact_m16_test.c ]; then
            echo "c test tests/prefill_exact_m16_test.c"
            "$ZIG" cc -O2 -Wall -Wextra -Werror -ffp-contract=off -DSLAB_BYTES='(128ull*1024ull*1024ull)' $vk_inc -Iengine/vulkan_m1 tests/prefill_exact_m16_test.c engine/vulkan_m1/vk_layer0.c -lvulkan -lm -lpthread -ldl -o "$out/prefill_exact_m16_test"
            env $vk_env "$out/prefill_exact_m16_test"
        fi
        if [ -f engine/vulkan_m1/shaders/spv/moe_ptq_gate_up_m2_bc.spv ] && [ -f tests/ts_bitcos_vk_test.c ]; then
            echo "c test tests/ts_bitcos_vk_test.c"
            "$ZIG" cc -O2 -DSLAB_BYTES='(32ull*1024ull*1024ull)' $vk_inc -Iengine/vulkan_m1 tests/ts_bitcos_vk_test.c engine/vulkan_m1/vk_layer0.c -lvulkan -lm -lpthread -ldl -o "$out/ts_bitcos_vk_test"
            env $vk_env "$out/ts_bitcos_vk_test"
        fi
    fi
else
    echo "WARNING: zig not found; skipped engine host tests (set ZIG to Zig 0.17.0)." >&2
    exit 1
fi
