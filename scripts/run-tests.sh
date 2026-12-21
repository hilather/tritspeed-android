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
    "$SRC/ContextWindow.java" \
    "$SRC/DocumentAttachment.java" \
    "$SRC/ImageAttachment.java" \
    "$SRC/PdfTextExtractor.java" \
    "$SRC/DraftHeadBuilder.java" \
    "$SRC/SpeechText.java" \
    "$SRC/RichText.java" \
    "$SRC/ChatContext.java" \
    "$SRC/ChatStore.java" \
    "$SRC/ConnectHttp.java" \
    "$SRC/EngineSetup.java" \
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
    tests/AgentToolsParseTest.java \
    tests/ChatContextTest.java \
    tests/ChatStoreTest.java \
    tests/ConnectHttpTest.java \
    tests/ModelCheckTest.java \
    tests/NotesMemoryTest.java \
    tests/ManifestSchemaTest.java \
    tests/ThinkParserTest.java \
    tests/WebToolsTest.java \
    tests/PerfSettingsTest.java \
    tests/MemoryCleanerTest.java \
    tests/DraftHeadBuilderTest.java \
    tests/FilesAndScreenshotsTest.java \
    tests/PdfExtractionTest.java

echo "=== App unit tests ==="
for cls in SpeechTextTest RichTextTest AgentToolsParseTest ChatContextTest ChatStoreTest ConnectHttpTest ModelCheckTest ManifestSchemaTest ThinkParserTest WebToolsTest PerfSettingsTest DraftHeadBuilderTest MemoryCleanerTest FilesAndScreenshotsTest; do
    "$JAVA" -cp "$out:$out/shim:$PDFBOX_CP:$JSON_JAR:$ANDROID_JAR" "com.thinkoff.tensorfold.$cls"
done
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
        engine/vulkan_m1/perf_runtime.zig \
        engine/vulkan_m1/ple_decode.zig \
        engine/vulkan_m1/think_template.zig \
        engine/vulkan_m1/ts_gears.zig \
        engine/vulkan_m1/ts_pack.zig \
        engine/zig/src/families/flashnext/ngram_geometry.zig; do
        echo "zig test $tf"
        "$ZIG" test -lc "$tf"
    done
else
    echo "WARNING: zig not found; skipped engine host tests (set ZIG to Zig 0.17.0)." >&2
    exit 1
fi

echo "=== HMX bridge host tests (C) ==="
HOST_CC="${CC:-}"
if [ -z "$HOST_CC" ]; then
    if command -v clang >/dev/null 2>&1; then HOST_CC=clang
    elif command -v gcc >/dev/null 2>&1; then HOST_CC=gcc
    elif command -v cc >/dev/null 2>&1; then HOST_CC=cc
    fi
fi
if [ -n "$HOST_CC" ]; then
    "$HOST_CC" -O2 -DTF_HMX_HOST_TEST -I engine/vulkan_m1 \
        engine/vulkan_m1/vk_hmx_bridge.c tests/hmx_bridge_ref_test.c \
        -lm -lpthread -o "$out/hmx_bridge_ref_test"
    "$out/hmx_bridge_ref_test"
else
    echo "WARNING: no host C compiler found; skipped hmx_bridge_ref_test" >&2
fi
if command -v python3 >/dev/null 2>&1; then
    PYTHONDONTWRITEBYTECODE=1 python3 - "$out" <<'PY'
import os, struct, subprocess, sys
tmp = sys.argv[1]
f1 = os.path.join(tmp, "dump_ref.bin")
f2 = os.path.join(tmp, "dump_same.bin")
f3 = os.path.join(tmp, "dump_diff.bin")
fhdr = struct.pack("<8sII", b"TFLDUMP1", 1, 0)
assert len(fhdr) == 16
# Exact 48-byte RecHdr matching vk_engine.zig maybeDumpLayer extern struct:
# 6x u32 (24B) + u64 sha64 (8B) + f64 l2_all (8B) + f32 max_abs (4B) + u32 flags (4B) = 48B
rhdr_a = struct.pack("<IIIIIIQdfI", 0, 0, 4, 0, 4, 2, 0x1122334455667788, 2.5, 1.5, 0)
rhdr_b = struct.pack("<IIIIIIQdfI", 0, 0, 4, 0, 4, 2, 0x99aabbccddeeff00, 2.6, 1.5, 1)
assert len(rhdr_a) == 48
idxs = struct.pack("<2I", 0, 3)
vals_a = struct.pack("<8H", 0x3f80, 0x4000, 0x3f80, 0x0000, 0xbf80, 0x3f80, 0x0000, 0x3f80)
vals_b = struct.pack("<8H", 0x3f80, 0x4001, 0x3f80, 0x0000, 0xbf80, 0x3f80, 0x0000, 0x3f80)
with open(f1, "wb") as fp: fp.write(fhdr + rhdr_a + idxs + vals_a)
with open(f2, "wb") as fp: fp.write(fhdr + rhdr_a + idxs + vals_a)
with open(f3, "wb") as fp: fp.write(fhdr + rhdr_b + idxs + vals_b)
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
r0 = subprocess.run([sys.executable, "scripts/cmp-layer-dump.py", f1, f2], env=env, capture_output=True, text=True)
assert r0.returncode == 0 and "BIT-IDENTICAL" in r0.stdout, (r0.returncode, r0.stdout, r0.stderr)
r1 = subprocess.run([sys.executable, "scripts/cmp-layer-dump.py", f1, f3], env=env, capture_output=True, text=True)
assert r1.returncode == 1 and "FIRST SHA DIVERGENCE: chunk=0 layer=L00" in r1.stdout, (r1.returncode, r1.stdout, r1.stderr)
print("cmp-layer-dump.py self-test OK")
PY
fi
