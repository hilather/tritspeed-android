package com.thinkoff.tensorfold;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Matrix;
import android.media.ExifInterface;
import android.net.Uri;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayInputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.Locale;

/**
 * Image & screenshot preparation for the vision contract (Section 4.1).
 *
 * Pure-Java geometry, token counting, ARGB->RGB conversion, and OpenAI-style multimodal message JSON
 * live alongside Android Bitmap/EXIF decoding, raw RGB cache writing, JPEG thumbnail generation,
 * and automatic cache cleanup.
 */
final class ImageAttachment {
    private ImageAttachment() {}

    static final int DEFAULT_MAX_PIXELS = EngineCaps.DEFAULT_IMAGE_MAX_PIXELS;
    static final int DEFAULT_MULTIPLE = EngineCaps.DEFAULT_IMAGE_MULTIPLE;
    static final int MIN_SIDE = 64;
    static final int THUMB_MAX_SIDE = 360;
    private static final long MAX_DECODE_PIXELS = 100_000_000L; // guard against decompression bombs

    static final String RGB_CACHE_SUBDIR = "img";
    static final String THUMB_FILES_SUBDIR = "thumbs";

    static final class Prepared {
        final String displayName;
        final String rgbPath;      // temporary cache/img/<id>.rgb, deleted after reply finishes
        final String thumbPath;    // relative under filesDir, e.g. "thumbs/<id>.jpg"
        final int width;
        final int height;
        final int tokenCount;

        Prepared(String displayName, String rgbPath, String thumbPath, int width, int height, int tokenCount) {
            this.displayName = DocumentAttachment.sanitizeFileName(displayName);
            this.rgbPath = rgbPath;
            this.thumbPath = thumbPath;
            this.width = width;
            this.height = height;
            this.tokenCount = tokenCount;
        }

        String chipLabel() {
            return String.format(Locale.US, "%s · %d×%d · ~%s tokens",
                    displayName, width, height, ContextWindow.formatCount(tokenCount));
        }
    }

    /**
     * Resize rule (Section 4.1):
     * - Preserve aspect ratio
     * - {@code width * height <= maxPixels}
     * - Each side {@code >= 64} and a multiple of {@code multiple} (default 32)
     * - Round each side to the nearest multiple of {@code multiple}, stepping down if rounding pushed
     *   {@code width * height} over {@code maxPixels}.
     */
    static int[] computeTargetSize(int srcW, int srcH, int maxPixels, int multiple) {
        if (srcW <= 0 || srcH <= 0) {
            throw new IllegalArgumentException("Image dimensions must be positive");
        }
        int mult = Math.max(1, multiple);
        int minSide = ((MIN_SIDE + mult - 1) / mult) * mult;
        long budget = Math.max((long) minSide * minSide, maxPixels);

        double area = (double) srcW * (double) srcH;
        double scale = area > budget ? Math.sqrt(budget / area) : 1.0;
        double rw = srcW * scale;
        double rh = srcH * scale;

        int w = Math.max(minSide, (int) (Math.round(rw / mult) * mult));
        int h = Math.max(minSide, (int) (Math.round(rh / mult) * mult));

        double origAspect = (double) srcW / (double) srcH;
        while ((long) w * h > budget && (w > minSide || h > minSide)) {
            boolean canDecW = w - mult >= minSide;
            boolean canDecH = h - mult >= minSide;
            if (canDecW && canDecH) {
                double errW = Math.abs(((double) (w - mult) / h) - origAspect);
                double errH = Math.abs(((double) w / (h - mult)) - origAspect);
                if (errW <= errH) w -= mult;
                else h -= mult;
            } else if (canDecW) {
                w -= mult;
            } else {
                h -= mult;
            }
        }
        return new int[]{w, h};
    }

    /** Image tokens per picture = {@code (width / multiple) * (height / multiple)} (patch 16 × merge 2 = 32). */
    static int imageTokenCount(int width, int height, int multiple) {
        if (width <= 0 || height <= 0) return 0;
        int mult = Math.max(1, multiple);
        return (width / mult) * (height / mult);
    }

    /**
     * Converts packed ARGB_8888 pixel integers into tightly packed 8-bit RGB row-major bytes
     * ({@code width * height * 3} bytes, no header), compositing partial alpha over opaque white.
     */
    static byte[] argbToRgbBytes(int[] argb, int width, int height) {
        int n = width * height;
        if (argb == null || argb.length < n) {
            throw new IllegalArgumentException("Pixel buffer too small");
        }
        byte[] out = new byte[n * 3];
        for (int i = 0, o = 0; i < n; i++, o += 3) {
            int px = argb[i];
            int a = (px >>> 24) & 0xFF;
            int r = (px >>> 16) & 0xFF;
            int g = (px >>> 8) & 0xFF;
            int b = px & 0xFF;
            if (a != 255) {
                int inv = 255 - a;
                r = (r * a + 255 * inv + 127) / 255;
                g = (g * a + 255 * inv + 127) / 255;
                b = (b * a + 255 * inv + 127) / 255;
            }
            out[o] = (byte) r;
            out[o + 1] = (byte) g;
            out[o + 2] = (byte) b;
        }
        return out;
    }

    /**
     * Builds the OpenAI-style multimodal user message JSON per Section 4.1:
     * {@code {"role":"user","content":[{"type":"image","rgb_path":...,"width":W,"height":H},{"type":"text","text":...}]}}
     */
    static JSONObject buildUserMessageJson(String rgbPath, int width, int height, String userText) throws JSONException {
        JSONArray parts = new JSONArray();
        parts.put(new JSONObject()
                .put("type", "image")
                .put("rgb_path", rgbPath)
                .put("width", width)
                .put("height", height));
        parts.put(new JSONObject()
                .put("type", "text")
                .put("text", userText == null ? "" : userText));
        return new JSONObject()
                .put("role", "user")
                .put("content", parts);
    }

    /**
     * Prepends a note block (from NotesMemory) to a user message whose content may be either
     * a plain String or a multimodal JSONArray without corrupting the parts array.
     */
    static JSONObject prependNotesToUserMessage(JSONObject userMsg, String notesPrefix) throws JSONException {
        if (userMsg == null || notesPrefix == null || notesPrefix.isEmpty()) return userMsg;
        Object content = userMsg.opt("content");
        if (content instanceof String) {
            return new JSONObject()
                    .put("role", userMsg.optString("role", "user"))
                    .put("content", notesPrefix + content);
        }
        if (content instanceof JSONArray) {
            JSONArray orig = (JSONArray) content;
            JSONArray copy = new JSONArray();
            boolean prepended = false;
            for (int i = 0; i < orig.length(); i++) {
                JSONObject part = orig.optJSONObject(i);
                if (part == null) continue;
                if (!prepended && "text".equals(part.optString("type"))) {
                    copy.put(new JSONObject()
                            .put("type", "text")
                            .put("text", notesPrefix + part.optString("text", "")));
                    prepended = true;
                } else {
                    copy.put(new JSONObject(part.toString()));
                }
            }
            if (!prepended) {
                copy.put(new JSONObject().put("type", "text").put("text", notesPrefix));
            }
            return new JSONObject()
                    .put("role", userMsg.optString("role", "user"))
                    .put("content", copy);
        }
        return userMsg;
    }

    private static final java.util.concurrent.atomic.AtomicInteger UNIQUE_SEQ = new java.util.concurrent.atomic.AtomicInteger();

    /**
     * Converts a live multimodal image message into its saved-history form (Section 4.1):
     * deletes the temporary {@code rgb_path} reference and keeps {@code "[image]"} (or {@code "[N images]"}) plus text.
     */
    static JSONObject sanitizeImageMessageForSavedHistory(JSONObject userMsg) throws JSONException {
        if (userMsg == null) return null;
        Object content = userMsg.opt("content");
        if (!(content instanceof JSONArray)) return userMsg;
        JSONArray parts = (JSONArray) content;
        StringBuilder text = new StringBuilder();
        int imageCount = 0;
        for (int i = 0; i < parts.length(); i++) {
            JSONObject p = parts.optJSONObject(i);
            if (p == null) continue;
            String type = p.optString("type", "");
            if ("image".equals(type)) {
                imageCount++;
            } else if ("text".equals(type)) {
                String t = p.optString("text", "").trim();
                if (!t.isEmpty()) {
                    if (text.length() > 0) text.append('\n');
                    text.append(t);
                }
            }
        }
        if (imageCount == 0) return userMsg;
        String marker = imageCount == 1 ? "[image]" : ("[" + imageCount + " images]");
        String merged = text.length() > 0 ? marker + "\n" + text : marker;
        return new JSONObject()
                .put("role", userMsg.optString("role", "user"))
                .put("content", merged);
    }

    /** Decodes an image URI with EXIF rotation, resizes to the vision contract, writes raw RGB + JPEG thumb. */
    static Prepared prepareFromUri(Context ctx, Uri uri, String displayName, EngineCaps caps) throws IOException {
        if (ctx == null || uri == null) throw new IOException("Missing image URI.");
        byte[] raw;
        try (InputStream in = ctx.getContentResolver().openInputStream(uri)) {
            raw = DocumentAttachment.readBounded(in, DocumentAttachment.MAX_FILE_BYTES);
        }
        if (raw.length == 0) throw new IOException("Image file is empty.");

        int orientation = ExifInterface.ORIENTATION_NORMAL;
        try {
            ExifInterface exif = new ExifInterface(new ByteArrayInputStream(raw));
            orientation = exif.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL);
        } catch (Exception ignored) {
            // PNG/WebP or stripped JPEG without EXIF header
        }

        BitmapFactory.Options bounds = new BitmapFactory.Options();
        bounds.inJustDecodeBounds = true;
        BitmapFactory.decodeByteArray(raw, 0, raw.length, bounds);
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
            throw new IOException("Could not decode image.");
        }
        long srcPixels = (long) bounds.outWidth * (long) bounds.outHeight;
        if (srcPixels > MAX_DECODE_PIXELS) {
            throw new IOException("Image resolution is too large.");
        }

        EngineCaps c = caps != null ? caps : EngineCaps.DEFAULT;
        boolean swapAxes = orientation == ExifInterface.ORIENTATION_ROTATE_90
                || orientation == ExifInterface.ORIENTATION_ROTATE_270
                || orientation == ExifInterface.ORIENTATION_TRANSPOSE
                || orientation == ExifInterface.ORIENTATION_TRANSVERSE;
        int rotW = swapAxes ? bounds.outHeight : bounds.outWidth;
        int rotH = swapAxes ? bounds.outWidth : bounds.outHeight;
        int[] target = computeTargetSize(rotW, rotH, c.imageMaxPixels, c.imageMultiple);

        // Compute conservative power-of-2 subsampling so we never decode a 50 MP photo full-res into RAM.
        int inSample = 1;
        int halfW = bounds.outWidth / 2;
        int halfH = bounds.outHeight / 2;
        int wantRawW = swapAxes ? target[1] : target[0];
        int wantRawH = swapAxes ? target[0] : target[1];
        while ((halfW / inSample) >= wantRawW * 2 && (halfH / inSample) >= wantRawH * 2) {
            inSample *= 2;
        }

        BitmapFactory.Options opts = new BitmapFactory.Options();
        opts.inSampleSize = inSample;
        opts.inPreferredConfig = Bitmap.Config.ARGB_8888;
        Bitmap decoded = BitmapFactory.decodeByteArray(raw, 0, raw.length, opts);
        if (decoded == null) throw new IOException("Could not decode image.");

        Bitmap oriented = applyExifOrientation(decoded, orientation);
        if (oriented != decoded) decoded.recycle();
        try {
            return prepareFromBitmap(ctx, oriented, displayName, c);
        } finally {
            oriented.recycle();
        }
    }

    /** Resizes a Bitmap to the vision contract, writes cache/img/<id>.rgb and files/thumbs/<id>.jpg. */
    static Prepared prepareFromBitmap(Context ctx, Bitmap src, String displayName, EngineCaps caps) throws IOException {
        if (ctx == null || src == null || src.getWidth() <= 0 || src.getHeight() <= 0) {
            throw new IOException("Invalid image.");
        }
        EngineCaps c = caps != null ? caps : EngineCaps.DEFAULT;
        int[] target = computeTargetSize(src.getWidth(), src.getHeight(), c.imageMaxPixels, c.imageMultiple);
        int w = target[0], h = target[1];

        Bitmap scaled = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
        try {
            Canvas canvas = new Canvas(scaled);
            canvas.drawColor(Color.WHITE);
            Bitmap resized = (src.getWidth() == w && src.getHeight() == h)
                    ? src : Bitmap.createScaledBitmap(src, w, h, true);
            canvas.drawBitmap(resized, 0f, 0f, null);
            if (resized != src) resized.recycle();

            int[] pixels = new int[w * h];
            scaled.getPixels(pixels, 0, w, 0, 0, w, h);
            byte[] rgb = argbToRgbBytes(pixels, w, h);

            String id = System.currentTimeMillis() + "-" + UNIQUE_SEQ.incrementAndGet();
            File rgbDir = new File(ctx.getCacheDir(), RGB_CACHE_SUBDIR);
            if (!rgbDir.isDirectory() && !rgbDir.mkdirs()) {
                throw new IOException("Could not create image cache folder.");
            }
            File rgbFile = new File(rgbDir, id + ".rgb");
            File rgbTmp = new File(rgbDir, id + ".rgb.tmp");
            try (FileOutputStream fos = new FileOutputStream(rgbTmp)) {
                fos.write(rgb);
            }
            if (!rgbTmp.renameTo(rgbFile)) {
                rgbTmp.delete();
                throw new IOException("Could not write RGB cache file.");
            }

            String thumbRel = saveThumbnail(ctx, scaled, id);
            int tokens = imageTokenCount(w, h, c.imageMultiple);
            return new Prepared(displayName, rgbFile.getAbsolutePath(), thumbRel, w, h, tokens);
        } finally {
            scaled.recycle();
        }
    }

    private static Bitmap applyExifOrientation(Bitmap src, int orientation) {
        Matrix m = new Matrix();
        switch (orientation) {
            case ExifInterface.ORIENTATION_FLIP_HORIZONTAL:
                m.setScale(-1f, 1f);
                break;
            case ExifInterface.ORIENTATION_ROTATE_180:
                m.setRotate(180f);
                break;
            case ExifInterface.ORIENTATION_FLIP_VERTICAL:
                m.setRotate(180f);
                m.postScale(-1f, 1f);
                break;
            case ExifInterface.ORIENTATION_TRANSPOSE:
                m.setRotate(90f);
                m.postScale(-1f, 1f);
                break;
            case ExifInterface.ORIENTATION_ROTATE_90:
                m.setRotate(90f);
                break;
            case ExifInterface.ORIENTATION_TRANSVERSE:
                m.setRotate(-90f);
                m.postScale(-1f, 1f);
                break;
            case ExifInterface.ORIENTATION_ROTATE_270:
                m.setRotate(-90f);
                break;
            default:
                return src;
        }
        return Bitmap.createBitmap(src, 0, 0, src.getWidth(), src.getHeight(), m, true);
    }

    private static String saveThumbnail(Context ctx, Bitmap scaled, String id) {
        File dir = new File(ctx.getFilesDir(), THUMB_FILES_SUBDIR);
        if (!dir.isDirectory() && !dir.mkdirs()) return null;
        int w = scaled.getWidth(), h = scaled.getHeight();
        float ratio = Math.min(1f, (float) THUMB_MAX_SIDE / Math.max(w, h));
        int tw = Math.max(1, Math.round(w * ratio));
        int th = Math.max(1, Math.round(h * ratio));
        Bitmap thumb = (tw == w && th == h) ? scaled : Bitmap.createScaledBitmap(scaled, tw, th, true);
        File out = new File(dir, id + ".jpg");
        try (FileOutputStream fos = new FileOutputStream(out)) {
            thumb.compress(Bitmap.CompressFormat.JPEG, 78, fos);
            return THUMB_FILES_SUBDIR + "/" + id + ".jpg";
        } catch (IOException e) {
            out.delete();
            return null;
        } finally {
            if (thumb != scaled) thumb.recycle();
        }
    }

    static void deleteRgbFile(String rgbPath) {
        if (rgbPath == null || rgbPath.isEmpty()) return;
        try {
            new File(rgbPath).delete();
        } catch (Exception ignored) {}
    }

    static void deleteThumbnail(Context ctx, String thumbRel) {
        if (ctx == null || thumbRel == null || thumbRel.isEmpty()) return;
        try {
            File f = resolveThumbFile(ctx.getFilesDir(), thumbRel);
            if (f != null) f.delete();
        } catch (Exception ignored) {}
    }

    /** Safely resolves a relative thumbnail path under filesDir/thumbs/. */
    static File resolveThumbFile(File filesDir, String thumbRel) {
        if (filesDir == null || thumbRel == null || thumbRel.isEmpty()) return null;
        if (!thumbRel.startsWith(THUMB_FILES_SUBDIR + "/") || thumbRel.contains("..")) return null;
        return new File(filesDir, thumbRel);
    }

    /** Deletes any orphaned temporary {@code .rgb} files left behind if the app was killed mid-reply. */
    static void sweepOrphanedRgbCache(Context ctx) {
        if (ctx == null) return;
        File dir = new File(ctx.getCacheDir(), RGB_CACHE_SUBDIR);
        if (!dir.isDirectory()) return;
        File[] files = dir.listFiles();
        if (files == null) return;
        for (File f : files) {
            if (f.isFile()) f.delete();
        }
    }
}
