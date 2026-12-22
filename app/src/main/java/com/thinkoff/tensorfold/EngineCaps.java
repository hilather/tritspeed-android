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
            false,
            false);

    static final String FLAG_VISION = "vision";
    static final String FLAG_STATE_SAVE = "state_save";
    static final String FLAG_READ_PACE = "read_pace";
    static final String FLAG_ONE_PLANE_PACK = "one_plane_pack";

    /** Every engine-advertised feature capability flag (verified by HelpCatalogTest). */
    static final String[] ALL_FEATURE_FLAGS = {
            FLAG_VISION,
            FLAG_STATE_SAVE,
            FLAG_READ_PACE,
            FLAG_ONE_PLANE_PACK
    };

    final boolean vision;
    final int imageMaxPixels;
    final int imageMultiple;
    final int maxCtxLimit;
    final int kvBytesPerToken;
    final long visionWeightBytes;
    final boolean stateSave;
    final boolean readPace;
    final boolean onePlanePack;
    final boolean fromEngine;

    EngineCaps(boolean vision, int imageMaxPixels, int imageMultiple,
               int maxCtxLimit, int kvBytesPerToken, long visionWeightBytes,
               boolean stateSave, boolean readPace, boolean fromEngine) {
        this(vision, imageMaxPixels, imageMultiple, maxCtxLimit, kvBytesPerToken,
                visionWeightBytes, stateSave, readPace, false, fromEngine);
    }

    EngineCaps(boolean vision, int imageMaxPixels, int imageMultiple,
               int maxCtxLimit, int kvBytesPerToken, long visionWeightBytes,
               boolean stateSave, boolean readPace, boolean onePlanePack, boolean fromEngine) {
        this.vision = vision;
        this.imageMaxPixels = Math.max(64 * 64, imageMaxPixels);
        this.imageMultiple = Math.max(1, imageMultiple);
        this.maxCtxLimit = Math.max(4096, maxCtxLimit);
        this.kvBytesPerToken = Math.max(1024, kvBytesPerToken);
        this.visionWeightBytes = Math.max(0L, visionWeightBytes);
        this.stateSave = stateSave;
        this.readPace = readPace;
        this.onePlanePack = onePlanePack;
        this.fromEngine = fromEngine;
    }

    /** Returns whether the named engine capability flag is enabled on this build. */
    boolean hasFlag(String flag) {
        if (FLAG_VISION.equals(flag)) return vision;
        if (FLAG_STATE_SAVE.equals(flag)) return stateSave;
        if (FLAG_READ_PACE.equals(flag)) return readPace;
        if (FLAG_ONE_PLANE_PACK.equals(flag)) return onePlanePack;
        return false;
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
            boolean vision = o.optBoolean(FLAG_VISION, false);
            int maxPx = o.optInt("image_max_pixels", DEFAULT_IMAGE_MAX_PIXELS);
            int mult = o.optInt("image_multiple", DEFAULT_IMAGE_MULTIPLE);
            int ctxLim = o.optInt("max_ctx_limit", DEFAULT_MAX_CTX_LIMIT);
            int kvBpt = o.optInt("kv_bytes_per_token", DEFAULT_KV_BYTES_PER_TOKEN);
            long visBytes = o.optLong("vision_weight_bytes", DEFAULT_VISION_WEIGHT_BYTES);
            boolean stateSave = o.optBoolean(FLAG_STATE_SAVE, false);
            boolean readPace = o.optBoolean(FLAG_READ_PACE, false);
            boolean onePlane = o.optBoolean(FLAG_ONE_PLANE_PACK, false) || o.optBoolean("dropped_experts", false);
            return new EngineCaps(vision, maxPx, mult, ctxLim, kvBpt, visBytes, stateSave, readPace, onePlane, true);
        } catch (Exception e) {
            return DEFAULT;
        }
    }
}
