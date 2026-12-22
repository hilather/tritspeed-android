package com.thinkoff.tensorfold;

import org.json.JSONObject;

/**
 * Engine capability snapshot returned by {@code tf_vk_caps} (Section 4.2 of the handoff contract).
 *
 * When the installed engine does not yet export {@code tf_vk_caps}, {@link #DEFAULT} reports
 * {@code vision = false} and {@code readPace = false} while keeping standard geometry, KV memory,
 * and window defaults so all window and document flows work cleanly.
 */
final class EngineCaps {
    static final int DEFAULT_IMAGE_MAX_PIXELS = 1_003_520;
    static final int DEFAULT_IMAGE_MULTIPLE = 32;
    static final int DEFAULT_MAX_CTX_LIMIT = 32_768;
    static final int DEFAULT_KV_BYTES_PER_TOKEN = 22_528;
    static final long DEFAULT_VISION_WEIGHT_BYTES = 893_000_000L;

    static final EngineCaps DEFAULT = new EngineCaps(
            false,
            DEFAULT_IMAGE_MAX_PIXELS,
            DEFAULT_IMAGE_MULTIPLE,
            DEFAULT_MAX_CTX_LIMIT,
            DEFAULT_KV_BYTES_PER_TOKEN,
            DEFAULT_VISION_WEIGHT_BYTES,
            false,
            false,
            false);

    final boolean vision;
    final int imageMaxPixels;
    final int imageMultiple;
    final int maxCtxLimit;
    final int kvBytesPerToken;
    final long visionWeightBytes;
    final boolean stateSave;
    final boolean readPace;
    final boolean fromEngine;

    EngineCaps(boolean vision, int imageMaxPixels, int imageMultiple,
               int maxCtxLimit, int kvBytesPerToken, long visionWeightBytes,
               boolean stateSave, boolean readPace, boolean fromEngine) {
        this.vision = vision;
        this.imageMaxPixels = Math.max(64 * 64, imageMaxPixels);
        this.imageMultiple = Math.max(1, imageMultiple);
        this.maxCtxLimit = Math.max(4096, maxCtxLimit);
        this.kvBytesPerToken = Math.max(1024, kvBytesPerToken);
        this.visionWeightBytes = Math.max(0L, visionWeightBytes);
        this.stateSave = stateSave;
        this.readPace = readPace;
        this.fromEngine = fromEngine;
    }

    /** Memory reserved for vision encoder weights during an image turn, rounded up to MiB. */
    int visionWeightMb() {
        if (!vision || visionWeightBytes <= 0L) return 0;
        return (int) ((visionWeightBytes + (1024L * 1024L) - 1L) / (1024L * 1024L));
    }

    static EngineCaps parse(String json) {
        if (json == null || json.trim().isEmpty()) return DEFAULT;
        try {
            JSONObject o = new JSONObject(json);
            boolean vision = o.optBoolean("vision", false);
            int maxPx = o.optInt("image_max_pixels", DEFAULT_IMAGE_MAX_PIXELS);
            int mult = o.optInt("image_multiple", DEFAULT_IMAGE_MULTIPLE);
            int ctxLim = o.optInt("max_ctx_limit", DEFAULT_MAX_CTX_LIMIT);
            int kvBpt = o.optInt("kv_bytes_per_token", DEFAULT_KV_BYTES_PER_TOKEN);
            long visBytes = o.optLong("vision_weight_bytes", DEFAULT_VISION_WEIGHT_BYTES);
            boolean stateSave = o.optBoolean("state_save", false);
            boolean readPace = o.optBoolean("read_pace", false);
            return new EngineCaps(vision, maxPx, mult, ctxLim, kvBpt, visBytes, stateSave, readPace, true);
        } catch (Exception e) {
            return DEFAULT;
        }
    }
}
