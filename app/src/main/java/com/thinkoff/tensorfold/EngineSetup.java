package com.thinkoff.tensorfold;

import android.content.Context;
import android.content.SharedPreferences;
import android.system.Os;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.util.Locale;

/**
 * The engine's switches, set from the app's settings before a generation. Shared by the chat (ChatActivity) and
 * connected apps (ConnectServer), which can run in a process where the chat screen was never opened.
 */
final class EngineSetup {
    private EngineSetup() {}

    static final String EFFORT_OFF = "off";
    static final String EFFORT_LOW = "low";
    static final String EFFORT_HIGH = "high";
    static final String EFFORT_XHIGH = "xhigh";

    static final String PREF_DEFAULT_EFFORT = "default_reasoning_effort";
    static final String PREF_DRY_ENABLED = "dry_enabled";
    static final String PREF_DRY_MULT = "dry_multiplier";
    static final String PREF_DRY_ALLOWED = "dry_allowed_length";
    static final String PREF_THINK_RESERVE_MODE = "think_reserve_mode";     // "off" (default) | "1024" | "custom"
    static final String PREF_THINK_RESERVE_CUSTOM = "think_reserve_custom"; // 1..4096, default 1024
    static final String PREF_PRESENCE_PENALTY = "presence_penalty";         // 0.0 (off, default) .. 2.0

    static final String RESERVE_MODE_OFF = "off";
    static final String RESERVE_MODE_1024 = "1024";
    static final String RESERVE_MODE_CUSTOM = "custom";
    static final int DEFAULT_THINK_RESERVE = 1024;
    static final int MIN_THINK_RESERVE = 1;
    static final int MAX_THINK_RESERVE = 4096;

    static final double DEFAULT_PRESENCE_PENALTY = 0.15;
    static final double MIN_PRESENCE_PENALTY = 0.0;
    static final double MAX_PRESENCE_PENALTY = 2.0;
    static final double MIN_PRESENCE_API = -2.0;
    static final int PRESENCE_LAST_N = 64; // llama.cpp default penalty_last_n

    // Section 5: Performance & Heat settings
    static final String PREF_SHOW_SPEED = "show_speed_details";
    static final String PREF_DRAFTER = "drafter";                // "builtin" | "none" (extensible to "file:<name>")
    static final String PREF_EXPERT_BITS = "expert_bits";        // 4 (default) or 2
    static final String PREF_PROMPT_DEVICE = "prompt_device";    // "auto" | "gpu" | "npu"
    static final String PREF_EXPERT_MIGRATED = "perf_split_migrated_v1";
    static final String PREF_CACHE_MB = "expert_cache_mb";       // 0 = auto, else 256..5458 (legacy global)
    static final String PREF_CACHE_MB_PREFIX = "expert_cache_mb_"; // per-model override keyed by model id
    static final String PREF_PIN_ENABLED = "expert_pin_enabled"; // default false
    static final String PREF_PIN_PCT = "expert_pin_pct";         // 0..80, default 50
    static final String PREF_TOP6 = "experts_top6";              // default false: top-8 experts
    static final String PREF_HERETIC = "heretic_edit";           // default true: use the Heretic pack when present
    static final String PREF_PACE_MODE = "pace_mode";            // "auto" | "off" | "fixed"
    static final String PREF_PACE_FIXED_TPS = "pace_fixed_tps";  // 4..30, default 8
    static final String PREF_COOL_MODE = "cool_mode";            // Item 8: one-tap Cool mode (10 tok/s + 400 ms read pace)
    static final int COOL_FIXED_TPS = 10;
    static final int COOL_READ_PACE_MS = 400;
    static final String PREF_MAX_CTX = "max_ctx";                // 4096 (default), 8192, 16384, 32768
    static final String PREF_PROMPT_SPEEDS = "prompt_speed_samples";

    static final String DRAFTER_BUILTIN = "builtin";
    static final String DRAFTER_NONE = "none";

    static final String PROMPT_AUTO = "auto";
    static final String PROMPT_GPU = "gpu";
    static final String PROMPT_NPU = "npu";

    static final int MIN_CACHE_MB = 256;
    static final int MAX_CACHE_MB = 5458;
    static final int MAX_CACHE_12GB_NPU_MB = 3584;
    static final String TWINPLANE_PACK_NAME = "experts_ts.bin";
    static final String TWINPLANE_FALLBACK_PATH = "/data/local/tmp/experts_ts.bin";
    static final String TERNARY_BODY_PACK_NAME = "body_ts.bin";
    static final String HERETIC_EXPERTS_PACK_NAME = "heretic_experts.tshe";
    static final String HERETIC_EXPERTS_ALT_NAME = "heretic_qwen4_nocol_experts_only.tshe";
    static final String HERETIC_EXPERTS_FALLBACK_PATH = "/data/local/tmp/heretic_experts.tshe";
    static final int DEFAULT_PIN_PCT = 50;
    static final int MAX_PIN_PCT = 80;

    static final double DEFAULT_DRY_MULT = 0.80;
    static final double DRY_BASE = 1.75;
    static final int DEFAULT_DRY_ALLOWED = 2;
    static final int DRY_LAST_N = 4096;
    static final double MIN_DRY_MULT = 0.0, MAX_DRY_MULT = 2.0;
    static final int MIN_DRY_ALLOWED = 2, MAX_DRY_ALLOWED = 64;

    private static final String FALLBACK_MODEL_FOLDER = "Qwen4-35B-A3B-Heretic-NVFP4";
    private static volatile String cachedModelFolder;

    /** The chat screen's preferences (Activity.getPreferences uses the activity's class name). */
    static SharedPreferences prefs(Context c) {
        return c.getSharedPreferences("ChatActivity", Context.MODE_PRIVATE);
    }

    /**
     * One-time migration from legacy single fast_mode_q2 switch (Section 5d):
     * New installs default to 4-bit experts and Auto prompt reading. Existing installs that explicitly
     * saved fast_mode_q2 keep their choice on migration.
     */
    private static void ensurePerfMigrated(Context c) {
        SharedPreferences p = prefs(c);
        if (p.getBoolean(PREF_EXPERT_MIGRATED, false)) return;
        SharedPreferences.Editor ed = p.edit().putBoolean(PREF_EXPERT_MIGRATED, true);
        if (!p.contains(PREF_EXPERT_BITS)) {
            if (p.contains("fast_mode_q2") && p.getBoolean("fast_mode_q2", false)) {
                ed.putInt(PREF_EXPERT_BITS, 2);
                if (!p.contains(PREF_PROMPT_DEVICE)) ed.putString(PREF_PROMPT_DEVICE, PROMPT_AUTO);
            } else {
                ed.putInt(PREF_EXPERT_BITS, 4);
                if (!p.contains(PREF_PROMPT_DEVICE)) ed.putString(PREF_PROMPT_DEVICE, PROMPT_AUTO);
            }
        }
        ed.apply();
    }

    /** Legacy helper kept for compatibility: true when 2-bit experts are selected. */
    static boolean fastModeOn(Context c) {
        return expertBits(c) == 2;
    }

    // ---------- 5b: Speed & cache readout ----------

    static boolean showSpeedDetails(Context c) {
        return prefs(c).getBoolean(PREF_SHOW_SPEED, false);
    }

    // ---------- 5c: Drafting (two tokens per pass) ----------

    static String drafter(Context c) {
        String d = prefs(c).getString(PREF_DRAFTER, DRAFTER_BUILTIN);
        if (DRAFTER_NONE.equals(d) || DRAFTER_BUILTIN.equals(d)) return d;
        return DRAFTER_BUILTIN;
    }

    static boolean draftingOn(Context c) {
        return !DRAFTER_NONE.equals(drafter(c));
    }

    static boolean draftHeadPresent(Context c) {
        File dir = modelDir(c);
        return dir != null && DraftHeadBuilder.present(dir);
    }

    // ---------- 5d: Expert precision & Prompt reading device ----------

    static int expertBits(Context c) {
        ensurePerfMigrated(c);
        int b = prefs(c).getInt(PREF_EXPERT_BITS, 4);
        return b == 2 ? 2 : 4;
    }

    static String promptDevice(Context c) {
        ensurePerfMigrated(c);
        String d = prefs(c).getString(PREF_PROMPT_DEVICE, PROMPT_AUTO);
        if (PROMPT_GPU.equals(d) || PROMPT_NPU.equals(d) || PROMPT_AUTO.equals(d)) return d;
        return PROMPT_AUTO;
    }

    static final String NPU_SKEL_NAME = "libhmx_prefill_skel.so";

    /**
     * Resolves the directory containing libhmx_prefill_skel.so: checks nativeLibraryDir first
     * (local SDK APK build), then filesDir/npu (locally imported module). Returns null if absent.
     */
    static File resolveNpuLibDir(File nativeLibDir, File filesDir) {
        if (nativeLibDir != null && new File(nativeLibDir, NPU_SKEL_NAME).isFile()) {
            return nativeLibDir;
        }
        if (filesDir != null) {
            File npuDir = new File(filesDir, "npu");
            if (new File(npuDir, NPU_SKEL_NAME).isFile()) {
                return npuDir;
            }
        }
        return null;
    }

    /** Final ADSP_LIBRARY_PATH written by apply(): the resolved NPU skeleton dir (nativeLibraryDir or
     *  filesDir/npu for an imported module) first when NPU is on, then nativeLibraryDir if different, then vendor paths. */
    static String adspLibraryPath(String nativeLibraryDir, boolean npu, File npuDir) {
        String vendor = ";/vendor/lib/rfsa/dsp/sdk;/vendor/lib/rfsa/adsp";
        if (!npu || npuDir == null) return nativeLibraryDir + vendor;
        String skel = npuDir.getAbsolutePath();
        if (skel.equals(nativeLibraryDir)) return nativeLibraryDir + vendor;
        return skel + ";" + nativeLibraryDir + vendor;
    }

    /** Directory containing libhmx_prefill_skel.so on this install, or null if absent. */
    static File npuLibDir(Context c) {
        try {
            String dir = c.getApplicationInfo().nativeLibraryDir;
            return resolveNpuLibDir(dir != null ? new File(dir) : null, c.getFilesDir());
        } catch (Exception ignored) {
            return null;
        }
    }

    /** True when the NPU skeleton library (libhmx_prefill_skel.so) is present locally. */
    static boolean npuSupported(Context c) {
        return npuLibDir(c) != null;
    }

    /**
     * Effective NPU prefill choice:
     *  - "gpu"  -> false
     *  - "npu"  -> npuSupported(c) (opt-in; engine falls back to GPU without reload if DSP init fails)
     *  - "auto" -> false (NPU stays off by default until coding and trivia reads pass)
     */
    static boolean effectiveNpuPrefill(Context c) {
        if (!npuSupported(c)) return false;
        return PROMPT_NPU.equals(promptDevice(c));
    }

    /** Clears GPU self-check so it re-runs after changing expert precision or prompt-reading device (5d). */
    static void invalidateGpuCheck(Context c) {
        long installed = 0;
        try {
            installed = c.getPackageManager().getPackageInfo(c.getPackageName(), 0).lastUpdateTime;
        } catch (Exception ignored) {}
        prefs(c).edit()
                .remove("gpu_check@" + installed)
                .remove("gpu_check_override")
                .apply();
    }

    /** True when this install passed the chat's GPU check (or the user chose Try anyway in the chat). */
    static boolean gpuChecked(Context c) {
        long installed = 0;
        try {
            installed = c.getPackageManager().getPackageInfo(c.getPackageName(), 0).lastUpdateTime;
        } catch (Exception ignored) {}
        SharedPreferences p = prefs(c);
        return "ok".equals(p.getString("gpu_check@" + installed, null)) || p.getBoolean("gpu_check_override", false);
    }

    // ---------- 5e: Expert cache slider & pinning ----------

    static int cacheMbPref(Context c) {
        return cacheMbForModel(c, activeModel(c));
    }

    /**
     * Resolves the effective expert cache MB for a model:
     *  - If the user saved a per-model override (>= 0), returns it (0 = Auto, else clamped to MIN..MAX).
     *  - Otherwise uses {@code manifestRecommendedMb} from the model's manifest (0 = Auto, else clamped).
     */
    static int resolveModelCacheMb(int userOverrideMb, int manifestRecommendedMb) {
        if (userOverrideMb == 0) return 0;
        if (userOverrideMb > 0) return Math.max(MIN_CACHE_MB, Math.min(MAX_CACHE_MB, userOverrideMb));
        if (manifestRecommendedMb <= 0) return 0;
        return Math.max(MIN_CACHE_MB, Math.min(MAX_CACHE_MB, manifestRecommendedMb));
    }

    static int cacheMbForModel(Context c, ModelCatalog.ModelEntry entry) {
        SharedPreferences p = prefs(c);
        if (entry != null) {
            String key = PREF_CACHE_MB_PREFIX + entry.id;
            if (p.contains(key)) {
                return resolveModelCacheMb(p.getInt(key, -1), entry.recommendedCacheMb);
            }
            if (ModelCatalog.ID_TWINPLANE.equals(entry.id) && p.contains(PREF_CACHE_MB)) {
                int legacy = p.getInt(PREF_CACHE_MB, 0);
                if (legacy > 0) return resolveModelCacheMb(legacy, entry.recommendedCacheMb);
            }
            return resolveModelCacheMb(-1, entry.recommendedCacheMb);
        }
        int v = p.getInt(PREF_CACHE_MB, 0);
        return v <= 0 ? 0 : Math.max(MIN_CACHE_MB, Math.min(MAX_CACHE_MB, v));
    }

    static void setCacheMbForModel(Context c, String modelId, int cacheMb) {
        int norm = cacheMb <= 0 ? 0 : Math.max(MIN_CACHE_MB, Math.min(MAX_CACHE_MB, cacheMb));
        SharedPreferences.Editor ed = prefs(c).edit();
        if (modelId != null && !modelId.isEmpty()) {
            ed.putInt(PREF_CACHE_MB_PREFIX + modelId, norm);
        }
        if (modelId == null || modelId.isEmpty() || ModelCatalog.ID_TWINPLANE.equals(modelId)) {
            ed.putInt(PREF_CACHE_MB, norm);
        }
        ed.apply();
    }

    /** Six experts per token instead of eight, weighted by the top-8 sum (not renormalized). Off by default. */
    static boolean top6(Context c) {
        return prefs(c).getBoolean(PREF_TOP6, false);
    }

    /** Engine variables for the expert count: {TF_VK_TOPK, TF_VK_TOPK_NORM_K}, or null to leave both unset. */
    static String[] topkEnv(boolean top6) {
        return top6 ? new String[] {"6", "8"} : null;
    }

    /**
     * Deterministic cache env values for a turn: {TF_VK_CACHE_MB (null = Auto), TF_VK_CACHE_RESERVE_MB (null = 0),
     * TF_VK_CACHE_SAFE_CLAMP ("1")}. Does not depend on live /proc/meminfo so follow-up turns never see
     * MemAvailable drop from our own loaded engine and trigger a full reload ping-pong.
     */
    static String[] cacheEnv(int cacheMbPref, int extraReserveMb) {
        String cacheVal = cacheMbPref >= MIN_CACHE_MB
                ? String.valueOf(Math.min(MAX_CACHE_MB, cacheMbPref))
                : null;
        String reserveVal = extraReserveMb > 0 ? String.valueOf(Math.min(4096, extraReserveMb)) : null;
        return new String[] { cacheVal, reserveVal, "1" };
    }

    static boolean pinEnabled(Context c) {
        return prefs(c).getBoolean(PREF_PIN_ENABLED, false);
    }

    static int pinPct(Context c) {
        return clampPinPct(prefs(c).getInt(PREF_PIN_PCT, DEFAULT_PIN_PCT));
    }

    static int clampPinPct(int pct) {
        return Math.max(0, Math.min(MAX_PIN_PCT, pct));
    }

    /** Reads MemTotal and MemAvailable (in MiB) from /proc/meminfo; returns [totalMb, availMb]. */
    static long[] readMemInfoMb() {
        long total = 0, avail = 0;
        try (BufferedReader br = new BufferedReader(new FileReader("/proc/meminfo"))) {
            String line;
            while ((line = br.readLine()) != null) {
                if (line.startsWith("MemTotal:")) total = parseMemInfoKb(line) / 1024L;
                else if (line.startsWith("MemAvailable:")) avail = parseMemInfoKb(line) / 1024L;
                if (total > 0 && avail > 0) break;
            }
        } catch (Exception ignored) {}
        return new long[]{total, avail};
    }

    private static long parseMemInfoKb(String line) {
        String[] parts = line.trim().split("\\s+");
        if (parts.length < 2) return 0;
        try { return Long.parseLong(parts[1]); } catch (NumberFormatException e) { return 0; }
    }

    static int maxCtx(Context c) {
        return ContextWindow.normalize(prefs(c).getInt(PREF_MAX_CTX, ContextWindow.DEFAULT_WINDOW));
    }

    static ContextWindow.PromptSpeedTracker loadPromptSpeeds(Context c) {
        return ContextWindow.PromptSpeedTracker.deserialize(prefs(c).getString(PREF_PROMPT_SPEEDS, ""));
    }

    static void recordPromptSpeed(Context c, double tps) {
        ContextWindow.PromptSpeedTracker tracker = loadPromptSpeeds(c);
        tracker.record(tps);
        prefs(c).edit().putString(PREF_PROMPT_SPEEDS, tracker.serialize()).apply();
    }

    /** Free memory the engine wants for full speed (largest cache + dense/Android reserve + extra KV for window). */
    static long memWantMb(int window, int kvBytesPerToken) {
        return MAX_CACHE_MB + 1500L + ContextWindow.extraKvMb(window, kvBytesPerToken);
    }

    /**
     * Pure-Java safe slider upper bound for Section 5e:
     * MemAvailable - 1.5 GB margin - drafterMb - npuMb (900 MB when NPU prefill is on) - extraReserveMb (KV/vision),
     * capped at 3584 MB on 12 GB phones with NPU and never above engine's 5458 MB clamp.
     */
    static int safeMaxCacheMb(long memAvailMb, long memTotalMb, int drafterMb, boolean npuOn) {
        return safeMaxCacheMb(memAvailMb, memTotalMb, drafterMb, npuOn, 0);
    }

    static int safeMaxCacheMb(long memAvailMb, long memTotalMb, int drafterMb, boolean npuOn, int extraReserveMb) {
        long marginMb = 1536L + Math.max(0, drafterMb) + (npuOn ? 900L : 0L) + Math.max(0, extraReserveMb);
        int cap = MAX_CACHE_MB;
        if (npuOn && memTotalMb > 0 && memTotalMb < 13500L) {
            cap = Math.min(cap, MAX_CACHE_12GB_NPU_MB);
        }
        if (memAvailMb <= 0) return Math.min(cap, 2048);
        long allowed = memAvailMb - marginMb;
        if (allowed <= MIN_CACHE_MB) return MIN_CACHE_MB;
        return (int) Math.min(cap, allowed);
    }

    /** Pure-Java mirror of vk_engine.zig pickSafeCacheMb so Settings displays the current Auto cache size. */
    static int autoCacheMb(long memAvailMb, long memTotalMb, boolean q4Mode, boolean npuOn) {
        return autoCacheMb(memAvailMb, memTotalMb, q4Mode, npuOn, 0);
    }

    static int autoCacheMb(long memAvailMb, long memTotalMb, boolean q4Mode, boolean npuOn, int extraReserveMb) {
        if (memAvailMb <= 0) return 1280;
        boolean is8gb = memTotalMb > 0 && memTotalMb < 9500L;
        int cap;
        if (is8gb) cap = q4Mode ? 1280 : 512;
        else if (memTotalMb >= 13500L) cap = MAX_CACHE_MB;
        else if (npuOn) cap = MAX_CACHE_12GB_NPU_MB;
        else cap = q4Mode ? MAX_CACHE_MB : 2560;
        long reserve = (is8gb ? (q4Mode ? 1600L : 2500L) : (q4Mode ? 1500L : 2500L))
                + (npuOn ? 900L : 0L) + Math.max(0, extraReserveMb);
        int floor = is8gb ? 384 : 512;
        if (memAvailMb <= reserve + floor) return floor;
        return (int) Math.min(cap, memAvailMb - reserve);
    }

    /** Pure-Java helper: locates the active model's pack file (from manifest) in modelDir, with optional fallback. */
    static File resolveModelPack(ModelCatalog.ModelEntry entry, File modelDir, File twinplaneFallbackFile) {
        String packName = (entry != null && entry.packFile != null && !entry.packFile.isEmpty())
                ? entry.packFile : TWINPLANE_PACK_NAME;
        if (modelDir != null) {
            File local = new File(modelDir, packName);
            if (local.isFile() && local.canRead() && local.length() > 0L) return local;
        }
        boolean allowFallback = (entry == null || entry.packKind == ModelCatalog.PackKind.TWINPLANE);
        if (allowFallback && twinplaneFallbackFile != null
                && twinplaneFallbackFile.isFile() && twinplaneFallbackFile.canRead() && twinplaneFallbackFile.length() > 0L) {
            return twinplaneFallbackFile;
        }
        return null;
    }

    /** Pure-Java helper: locates a readable experts_ts.bin in modelDir first, then fallbackFile. */
    static File resolveTwinplanePack(File modelDir, File fallbackFile) {
        return resolveModelPack(null, modelDir, fallbackFile);
    }

    static File activeModelPackFile(Context c) {
        ModelCatalog.ModelEntry active = activeModel(c);
        return resolveModelPack(active, modelDir(c), new File(TWINPLANE_FALLBACK_PATH));
    }

    static File twinplanePackFile(Context c) {
        return activeModelPackFile(c);
    }

    /**
     * Pure-Java helper: locates the active model's ternary dense body pack in modelDir ONLY when its
     * catalog entry declares a {@code bodyFile} (e.g. {@code body_ts.bin}). Never falls back to
     * {@code /data/local/tmp} so unrelated catalog models keep NPU prefill and default weights untouched.
     */
    static File resolveTernaryBodyPack(ModelCatalog.ModelEntry entry, File modelDir) {
        if (entry == null || entry.bodyFile == null || entry.bodyFile.isEmpty() || modelDir == null) {
            return null;
        }
        File local = new File(modelDir, entry.bodyFile);
        if (local.isFile() && local.canRead() && local.length() > 0L) return local;
        return null;
    }

    static File ternaryBodyPackFile(Context c) {
        return resolveTernaryBodyPack(activeModel(c), modelDir(c));
    }

    /**
     * Pure-Java helper: locates an optional expert-only Heretic `.tshe` runtime edit pack
     * in modelDir first (heretic_experts.tshe or heretic_qwen4_nocol_experts_only.tshe),
     * then fallbackFile.
     */
    static File resolveHereticExpertsPack(File modelDir, File fallbackFile) {
        if (modelDir != null) {
            File primary = new File(modelDir, HERETIC_EXPERTS_PACK_NAME);
            if (primary.isFile() && primary.canRead() && primary.length() > 0L) return primary;
            File alt = new File(modelDir, HERETIC_EXPERTS_ALT_NAME);
            if (alt.isFile() && alt.canRead() && alt.length() > 0L) return alt;
        }
        if (fallbackFile != null && fallbackFile.isFile() && fallbackFile.canRead() && fallbackFile.length() > 0L) {
            return fallbackFile;
        }
        return null;
    }

    static File hereticExpertsPackFile(Context c) {
        return resolveHereticExpertsPack(modelDir(c), new File(HERETIC_EXPERTS_FALLBACK_PATH));
    }

    /** File name of an optional router replacement in the model folder (a router retrained for a pruned pack). */
    static final String ROUTER_OVERRIDE_FILE = "router_override.safetensors";

    /** The model folder's router replacement, or null when the folder has none. */
    static File routerOverrideFile(Context c) {
        File d = modelDir(c);
        if (d == null) return null;
        File f = new File(d, ROUTER_OVERRIDE_FILE);
        return f.isFile() ? f : null;
    }

    /** The Heretic expert edit, on by default; it only takes effect when the pack file is present. */
    static boolean hereticOn(Context c) {
        return prefs(c).getBoolean(PREF_HERETIC, true);
    }

    // ---------- 5a: Pace cap ----------

    static String paceMode(Context c) {
        return Pace.normalizeMode(prefs(c).getString(PREF_PACE_MODE, Pace.DEFAULT_MODE));
    }

    static int paceFixedTps(Context c) {
        return Pace.clampFixedTps(prefs(c).getInt(PREF_PACE_FIXED_TPS, Pace.DEFAULT_FIXED_TPS));
    }

    static boolean coolMode(Context c) {
        return prefs(c).getBoolean(PREF_COOL_MODE, false);
    }

    static void setCoolMode(Context c, boolean on) {
        prefs(c).edit().putBoolean(PREF_COOL_MODE, on).apply();
    }

    // ---------- Model folder, Thinking & DRY ----------

    static ModelCatalog.ModelEntry activeModel(Context c) {
        return ModelCatalog.activeModel(c, EngineBridge.currentCaps());
    }

    static ModelCatalog.ModelEntry activeModel(Context c, EngineCaps caps) {
        return ModelCatalog.activeModel(c, caps);
    }

    static String modelFolder(Context c) {
        try {
            ModelCatalog.ModelEntry active = activeModel(c);
            if (active != null && active.folder != null && !active.folder.isEmpty()) {
                return active.folder;
            }
        } catch (Exception ignored) {}
        String f = cachedModelFolder;
        if (f != null) return f;
        try {
            f = ModelDownloader.loadManifest(c).folder;
        } catch (Exception ignored) {
            f = FALLBACK_MODEL_FOLDER;
        }
        cachedModelFolder = f;
        return f;
    }

    static File modelDir(Context c) {
        File ext = c.getExternalFilesDir(null);
        return ext == null ? null : new File(ext, modelFolder(c));
    }

    static String modelPath(Context c) {
        File dir = modelDir(c);
        return dir == null ? null : dir.getAbsolutePath();
    }

    static boolean isValidEffort(String effort) {
        return EFFORT_OFF.equals(effort) || EFFORT_LOW.equals(effort)
                || EFFORT_HIGH.equals(effort) || EFFORT_XHIGH.equals(effort);
    }

    static String normalizeEffort(String effort) {
        if (effort == null) return EFFORT_OFF;
        String e = effort.trim().toLowerCase(Locale.ROOT);
        return isValidEffort(e) ? e : EFFORT_OFF;
    }

    static boolean isHighThinkingEffort(String effort) {
        String e = normalizeEffort(effort);
        return EFFORT_HIGH.equals(e) || EFFORT_XHIGH.equals(e);
    }

    static int defaultReplyTokensForEffort(String effort, boolean canvasMode) {
        String e = normalizeEffort(effort);
        if (isHighThinkingEffort(e)) return THINK_HIGH_MAX_REPLY;
        if (canvasMode || EFFORT_LOW.equals(e)) return MAX_REPLY;
        return 768;
    }

    static String defaultReasoningEffort(Context c) {
        return normalizeEffort(prefs(c).getString(PREF_DEFAULT_EFFORT, EFFORT_OFF));
    }

    static String normalizeReserveMode(String mode) {
        if (mode == null) return RESERVE_MODE_OFF;
        String m = mode.trim().toLowerCase(Locale.ROOT);
        if (RESERVE_MODE_1024.equals(m) || RESERVE_MODE_CUSTOM.equals(m) || RESERVE_MODE_OFF.equals(m)) return m;
        return RESERVE_MODE_OFF;
    }

    static int clampThinkReserve(int v) {
        return Math.max(MIN_THINK_RESERVE, Math.min(MAX_THINK_RESERVE, v));
    }

    static int resolveThinkReserve(String mode, int customValue) {
        String m = normalizeReserveMode(mode);
        if (RESERVE_MODE_1024.equals(m)) return DEFAULT_THINK_RESERVE;
        if (RESERVE_MODE_CUSTOM.equals(m)) return clampThinkReserve(customValue);
        return 0;
    }

    static String thinkReserveMode(Context c) {
        return normalizeReserveMode(prefs(c).getString(PREF_THINK_RESERVE_MODE, RESERVE_MODE_OFF));
    }

    static int thinkReserveCustom(Context c) {
        return clampThinkReserve(prefs(c).getInt(PREF_THINK_RESERVE_CUSTOM, DEFAULT_THINK_RESERVE));
    }

    static int thinkReserveTokens(Context c) {
        return resolveThinkReserve(thinkReserveMode(c), thinkReserveCustom(c));
    }

    static int resolveEffectiveThinkReserve(int prefReserve, Integer reserveOverride) {
        if (reserveOverride != null) {
            return reserveOverride <= 0 ? 0 : Math.min(MAX_THINK_RESERVE, reserveOverride);
        }
        return prefReserve <= 0 ? 0 : Math.min(MAX_THINK_RESERVE, prefReserve);
    }

    static double clampPresencePenalty(double v) {
        if (!Double.isFinite(v) || v <= 0.0) return 0.0;
        return Math.max(MIN_PRESENCE_PENALTY, Math.min(MAX_PRESENCE_PENALTY, v));
    }

    static double clampPresencePenaltyApi(double v) {
        if (!Double.isFinite(v) || v == 0.0) return 0.0;
        return Math.max(MIN_PRESENCE_API, Math.min(MAX_PRESENCE_PENALTY, v));
    }

    static double presencePenalty(Context c) {
        return clampPresencePenalty(prefs(c).getFloat(PREF_PRESENCE_PENALTY, 0.0f));
    }

    static double resolveEffectivePresence(double prefPresence, Double presenceOverride) {
        if (presenceOverride != null) {
            return clampPresencePenaltyApi(presenceOverride);
        }
        return clampPresencePenalty(prefPresence);
    }

    /**
     * Resolves DRY multiplier and allowed length for a turn:
     *  - An explicit per-request override ({@code dryMultOverride != null}) is honored on any mode (0 = off).
     *  - Otherwise, when DRY is enabled in Settings, it applies on thinking-high ({@code high}/{@code xhigh}) only,
     *    matching the Dell twinplane read (0.8 / 1.75 / 2 / 4096).
     */
    static double[] resolveDrySettings(String effort, boolean dryPrefEnabled, double dryPrefMult, int dryPrefAllowed,
                                       Double dryMultOverride, Integer dryAllowedOverride) {
        double mult;
        int allowed;
        if (dryMultOverride != null) {
            mult = clampDryMultiplier(dryMultOverride);
            allowed = dryAllowedOverride != null ? clampDryAllowedLength(dryAllowedOverride) : DEFAULT_DRY_ALLOWED;
        } else if (dryPrefEnabled && isHighThinkingEffort(effort)) {
            mult = clampDryMultiplier(dryPrefMult);
            allowed = dryAllowedOverride != null ? clampDryAllowedLength(dryAllowedOverride) : clampDryAllowedLength(dryPrefAllowed);
        } else {
            mult = 0.0;
            allowed = DEFAULT_DRY_ALLOWED;
        }
        return new double[]{mult, allowed};
    }

    static boolean dryEnabled(Context c) {
        return prefs(c).getBoolean(PREF_DRY_ENABLED, false);
    }

    static double dryMultiplier(Context c) {
        return clampDryMultiplier(prefs(c).getFloat(PREF_DRY_MULT, (float) DEFAULT_DRY_MULT));
    }

    static int dryAllowedLength(Context c) {
        return clampDryAllowedLength(prefs(c).getInt(PREF_DRY_ALLOWED, DEFAULT_DRY_ALLOWED));
    }

    static double clampDryMultiplier(double v) {
        if (!Double.isFinite(v)) return DEFAULT_DRY_MULT;
        return Math.max(MIN_DRY_MULT, Math.min(MAX_DRY_MULT, v));
    }

    static int clampDryAllowedLength(int v) {
        return Math.max(MIN_DRY_ALLOWED, Math.min(MAX_DRY_ALLOWED, v));
    }

    /** Free storage the packed experts file needs before it is built: its 10.4 GB and room left for the phone. */
    static final long PACK_FREE_BYTES = 12L * 1024 * 1024 * 1024;

    static boolean packOn(Context c) {
        SharedPreferences p = prefs(c);
        if (p.contains("q2_pack")) return p.getBoolean("q2_pack", false);
        String dir = modelPath(c);
        if (dir == null) return false;
        if (new File(dir, "experts_q2.bin").exists()) return true;
        return new File(dir).getUsableSpace() >= PACK_FREE_BYTES;
    }

    static final int MAX_CTX = 4096, MAX_REPLY = 2048, THINK_HIGH_MAX_REPLY = 8192;
    /** Default prompt cap when web tools aren't configured for larger page excerpts. */
    private static final int PROMPT_CAP = 1792;

    /** Prompt tokens that fit next to a reply of this length; 64 are kept spare for the chat template. */
    static int promptBudget(int replyTokens) {
        return Math.max(256, Math.min(PROMPT_CAP, MAX_CTX - replyTokens) - 64);
    }

    /**
     * Prompt token budget taking into account a user-configured web fetch char limit.
     * When webMaxChars > 4000, opens the prompt cap up to the engine's actual available context
     * (MAX_CTX - max(256, replyTokens) - 64) so larger fetched pages fit instead of being truncated.
     */
    static int promptBudget(int replyTokens, int webMaxChars) {
        int base = promptBudget(replyTokens);
        if (webMaxChars <= 4000) return base;
        int neededCap = Math.min(MAX_CTX - 256, Math.max(PROMPT_CAP, (webMaxChars / 3) + 768));
        return Math.min(neededCap, MAX_CTX - replyTokens) - 64;
    }

    /** Prompt budget for a configurable context window (4,096..32,768) and optional attachment/web usage. */
    static int promptBudget(int replyTokens, int webMaxChars, int windowCtx, boolean hasAttachment) {
        int win = ContextWindow.normalize(windowCtx);
        if (win == MAX_CTX && !hasAttachment) {
            return promptBudget(replyTokens, webMaxChars);
        }
        return Math.max(256, win - Math.max(256, replyTokens) - 64);
    }

    static void apply(Context c, boolean twoBitExperts, int maxTokens) {
        apply(c, twoBitExperts, maxTokens, defaultReasoningEffort(c), null, null, 0, 0, null, null);
    }

    static void apply(Context c, boolean twoBitExperts, int maxTokens, String reasoningEffort,
                      Double dryMultiplierOverride, Integer dryAllowedOverride) {
        apply(c, twoBitExperts, maxTokens, reasoningEffort, dryMultiplierOverride, dryAllowedOverride, 0, 0, null, null);
    }

    static void apply(Context c, boolean twoBitExperts, int maxTokens, String reasoningEffort,
                      Double dryMultiplierOverride, Integer dryAllowedOverride,
                      int maxCtxOverride, int extraVisionMb) {
        apply(c, twoBitExperts, maxTokens, reasoningEffort, dryMultiplierOverride, dryAllowedOverride,
                maxCtxOverride, extraVisionMb, null, null);
    }

    static void apply(Context c, boolean twoBitExperts, int maxTokens, String reasoningEffort,
                      Double dryMultiplierOverride, Integer dryAllowedOverride,
                      int maxCtxOverride, int extraVisionMb,
                      Integer thinkReserveOverride, Double presenceOverride) {
        EngineCaps caps = EngineBridge.caps(modelPath(c));
        ModelCatalog.ModelEntry active = activeModel(c, caps);
        File activeDir = modelDir(c);
        boolean allowHeretic = active == null ? hereticOn(c) : (active.hereticEdit && hereticOn(c));
        boolean isOnePlane = active != null && active.packKind == ModelCatalog.PackKind.ONEPLANE;
        boolean effectiveTwoBit = !isOnePlane && twoBitExperts;
        File packFile = effectiveTwoBit ? null : resolveModelPack(active, activeDir, new File(TWINPLANE_FALLBACK_PATH));
        boolean usePack = (packFile != null);
        File ternaryBodyFile = resolveTernaryBodyPack(active, activeDir);
        boolean useTernaryBody = (ternaryBodyFile != null);
        boolean npu = !useTernaryBody && effectiveNpuPrefill(c);
        File npuDir = npu ? npuLibDir(c) : null;
        if (npuDir == null) npu = false;
        boolean draft = draftingOn(c);
        int effectiveMaxCtx = maxCtxOverride > 0 ? ContextWindow.normalize(maxCtxOverride) : maxCtx(c);
        int extraKvMb = ContextWindow.extraKvMb(effectiveMaxCtx, caps.kvBytesPerToken);
        int extraReserveMb = extraKvMb + Math.max(0, extraVisionMb);
        try {
            Os.setenv("TF_VK_MAX_CTX", String.valueOf(effectiveMaxCtx), true);
            Os.setenv("TF_VK_CHAT_MAX_TOKENS", String.valueOf(maxTokens), true);
            Os.setenv("TF_VK_EXP_Q2", effectiveTwoBit ? "1" : "0", true);
            Os.setenv("TF_VK_HMX_PREFILL", npu ? "1" : "0", true);
            if (useTernaryBody) {
                Os.setenv("TF_VK_TERNARY_BODY", ternaryBodyFile.getAbsolutePath(), true);
            } else {
                Os.unsetenv("TF_VK_TERNARY_BODY");
            }
            if (npu && npuDir != null) {
                String dspPath = npuDir.getAbsolutePath() + ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp";
                Os.setenv("ADSP_LIBRARY_PATH", dspPath, true);
                Os.setenv("DSP_LIBRARY_PATH", dspPath, true);
            }
            if (usePack) {
                Os.setenv("TF_VK_TS_PACK", packFile.getAbsolutePath(), true);
                Os.setenv("TF_VK_PREFILL_CHUNK", "512", true);
                Os.setenv("TF_VK_PREFILL_MOE_MB", "1", true);
                Os.setenv("TF_VK_PREFILL_MB", "1", true);
                // Exact speedups checked on the phone with ternary packs (same output hashes as without):
                // chunked DeltaNet recurrence in reading, and skipping the prefetch router while flash is idle.
                Os.setenv("TF_VK_GDN_CHUNK", "16", true);
                Os.setenv("TF_VK_PF_AUTO", "1", true);
                File hereticPack = allowHeretic ? hereticExpertsPackFile(c) : null;
                if (hereticPack != null) {
                    Os.setenv("TF_VK_HERETIC_EDIT", hereticPack.getAbsolutePath(), true);
                    // Phone dense weights already carry the attention part of the Heretic edit;
                    // enforce experts-only at load time so attention is never applied twice.
                    Os.setenv("TF_VK_HERETIC_EXPERTS_ONLY", "1", true);
                } else {
                    Os.unsetenv("TF_VK_HERETIC_EDIT");
                    Os.unsetenv("TF_VK_HERETIC_EXPERTS_ONLY");
                }
            } else {
                Os.unsetenv("TF_VK_TS_PACK");
                Os.unsetenv("TF_VK_HERETIC_EDIT");
                Os.unsetenv("TF_VK_HERETIC_EXPERTS_ONLY");
                Os.unsetenv("TF_VK_GDN_CHUNK");
                Os.unsetenv("TF_VK_PF_AUTO");
                Os.setenv("TF_VK_PREFILL_CHUNK", (npu || useTernaryBody) ? (npu ? "1024" : "512") : "0", true);
                Os.setenv("TF_VK_PREFILL_MOE_MB", (effectiveTwoBit || npu || useTernaryBody) ? "1" : "0", true);
                Os.setenv("TF_VK_PREFILL_MB", (effectiveTwoBit || npu || useTernaryBody) ? "1" : "0", true);
            }
            File routerOverride = usePack ? routerOverrideFile(c) : null;
            if (routerOverride != null) Os.setenv("TF_VK_ROUTER_OVERRIDE", routerOverride.getAbsolutePath(), true);
            else Os.unsetenv("TF_VK_ROUTER_OVERRIDE");
            Os.setenv("TF_VK_MTP", draft ? "1" : "0", true);

            if (effectiveTwoBit && packOn(c)) Os.setenv("TF_VK_Q2_PACK", "1", true);
            else Os.unsetenv("TF_VK_Q2_PACK");

            String[] cEnv = cacheEnv(cacheMbForModel(c, active), extraReserveMb);
            if (cEnv[0] != null) Os.setenv("TF_VK_CACHE_MB", cEnv[0], true);
            else Os.unsetenv("TF_VK_CACHE_MB");
            if (cEnv[1] != null) Os.setenv("TF_VK_CACHE_RESERVE_MB", cEnv[1], true);
            else Os.unsetenv("TF_VK_CACHE_RESERVE_MB");
            Os.setenv("TF_VK_CACHE_SAFE_CLAMP", cEnv[2], true);

            // 5e: Persistent expert heat file & pinning
            String mDir = modelPath(c);
            if (mDir != null) {
                Os.setenv("TF_VK_HEAT_FILE", new File(mDir, "expert_heat.bin").getAbsolutePath(), true);
            } else {
                Os.unsetenv("TF_VK_HEAT_FILE");
            }
            String[] tk = topkEnv(top6(c));
            if (tk != null) {
                Os.setenv("TF_VK_TOPK", tk[0], true);
                Os.setenv("TF_VK_TOPK_NORM_K", tk[1], true);
            } else {
                Os.unsetenv("TF_VK_TOPK");
                Os.unsetenv("TF_VK_TOPK_NORM_K");
            }
            Os.unsetenv("TRITSPEED_TOPK_NORM_K");
            if (pinEnabled(c) && pinPct(c) > 0) {
                Os.setenv("TF_VK_PIN_PCT", String.valueOf(pinPct(c)), true);
            } else {
                Os.unsetenv("TF_VK_PIN_PCT");
            }

            String eff = normalizeEffort(reasoningEffort);
            Os.setenv("TF_VK_REASONING_EFFORT", eff, true);

            double[] dryResolved = resolveDrySettings(
                    eff, dryEnabled(c), dryMultiplier(c), dryAllowedLength(c),
                    dryMultiplierOverride, dryAllowedOverride);
            double dryMult = dryResolved[0];
            int dryAllowed = (int) dryResolved[1];

            if (dryMult > 0.0) {
                Os.setenv("TF_VK_DRY_MULT", String.format(Locale.US, "%.4f", dryMult), true);
                Os.setenv("TF_VK_DRY_BASE", String.format(Locale.US, "%.4f", DRY_BASE), true);
                Os.setenv("TF_VK_DRY_ALLOWED", String.valueOf(dryAllowed), true);
                Os.setenv("TF_VK_DRY_LAST_N", String.valueOf(DRY_LAST_N), true);
            } else {
                Os.unsetenv("TF_VK_DRY_MULT");
                Os.unsetenv("TF_VK_DRY_BASE");
                Os.unsetenv("TF_VK_DRY_ALLOWED");
                Os.unsetenv("TF_VK_DRY_LAST_N");
            }

            int effReserve = resolveEffectiveThinkReserve(thinkReserveTokens(c), thinkReserveOverride);
            if (effReserve > 0) {
                Os.setenv("TF_VK_THINK_RESERVE", String.valueOf(effReserve), true);
            } else {
                Os.unsetenv("TF_VK_THINK_RESERVE");
            }

            double effPresence = resolveEffectivePresence(presencePenalty(c), presenceOverride);
            if (effPresence != 0.0) {
                Os.setenv("TF_VK_PRESENCE", String.format(Locale.US, "%.4f", effPresence), true);
                Os.setenv("TF_VK_PRESENCE_LAST_N", String.valueOf(PRESENCE_LAST_N), true);
            } else {
                Os.unsetenv("TF_VK_PRESENCE");
                Os.unsetenv("TF_VK_PRESENCE_LAST_N");
            }

            Os.setenv("TF_VK_PIPELINE_CACHE_DIR",
                    new File(c.getCacheDir(), "vk_pipeline_cache").getAbsolutePath(), true);
            Os.setenv("ADSP_LIBRARY_PATH", adspLibraryPath(c.getApplicationInfo().nativeLibraryDir, npu, npuDir), true);
        } catch (Exception ignored) {
            // A switch that cannot be set leaves the engine's default.
        }
    }
}
