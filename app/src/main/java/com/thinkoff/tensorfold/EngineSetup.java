package com.thinkoff.tensorfold;

import android.content.Context;
import android.content.SharedPreferences;
import android.system.Os;
import android.util.Log;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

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
    static final String PREF_CLOCK_HOLD = "decode_clock_hold"; // default false: busy core keeps the CPU clock up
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
    static final String TERNARY_BODY_PACK_NAME = "body_ts.bin";
    static final String LORA_ADAPTER_NAME = "lora_adapter.safetensors";
    static final String LORA_ADAPTER_ALT_NAME = "adapter_model.safetensors";
    static final String LORA_ADAPTER_SHORT_NAME = "lora.safetensors";
    static final String HERETIC_EXPERTS_PACK_NAME = "heretic_experts.tshe";
    static final String HERETIC_EXPERTS_ALT_NAME = "heretic_qwen4_nocol_experts_only.tshe";
    static final int DEFAULT_PIN_PCT = 50;
    static final int MAX_PIN_PCT = 80;

    static final double DEFAULT_DRY_MULT = 0.70;
    static final double DRY_BASE = 1.75;
    static final int DEFAULT_DRY_ALLOWED = 8;
    static final int DRY_LAST_N = 1024;
    static final double MIN_DRY_MULT = 0.0, MAX_DRY_MULT = 2.0;
    static final int MIN_DRY_ALLOWED = 2, MAX_DRY_ALLOWED = 64;

    private static final String FALLBACK_MODEL_FOLDER = "Qwen4-35B-A3B-Heretic-NVFP4";
    private static volatile String cachedModelFolder;
    private static final Object ADV_APPLY_LOCK = new Object();
    private static String lastAppliedOpenSig;
    private static volatile boolean pendingEngineReload;
    private static Set<String> lastAppliedExtraKeys = Collections.emptySet();

    static void clearPendingReload() {
        pendingEngineReload = false;
    }

    /** Old file name: right only while the app id matched the code package (com.thinkoff.tensorfold). */
    static final String LEGACY_PREFS_NAME = "ChatActivity";
    private static final String PREF_LEGACY_MERGED = "legacy_chat_prefs_merged_v1";
    private static volatile boolean legacyMergeChecked;

    /**
     * The file {@code ChatActivity.getPreferences(0)} uses, which is where the Settings sheet saves: Android names it
     * after the activity's class with the app id prefix removed, so under the io.hilather.tritspeed app id it is the
     * full class name. Reading a fixed "ChatActivity" file there meant no Settings choice reached the engine.
     */
    static String chatPrefsName(String packageName) {
        String cls = EngineSetup.class.getPackage().getName() + ".ChatActivity";
        if (packageName != null && cls.length() > packageName.length() && cls.startsWith(packageName)
                && cls.charAt(packageName.length()) == '.') {
            return cls.substring(packageName.length() + 1);
        }
        return cls;
    }

    /** The chat screen's preferences: the same file as ChatActivity.getPreferences(0). */
    static SharedPreferences prefs(Context c) {
        String name = chatPrefsName(c.getPackageName());
        SharedPreferences p = c.getSharedPreferences(name, Context.MODE_PRIVATE);
        if (!legacyMergeChecked) mergeLegacyPrefs(c, name, p);
        return p;
    }

    /**
     * One-time copy of keys that only exist in the old file (values the engine side wrote there, such as measured
     * prompt speeds and cache sizes). A key already in the Settings file keeps its value.
     */
    private static synchronized void mergeLegacyPrefs(Context c, String name, SharedPreferences p) {
        if (legacyMergeChecked) return;
        legacyMergeChecked = true;
        if (LEGACY_PREFS_NAME.equals(name) || p.getBoolean(PREF_LEGACY_MERGED, false)) return;
        SharedPreferences old = c.getSharedPreferences(LEGACY_PREFS_NAME, Context.MODE_PRIVATE);
        SharedPreferences.Editor e = p.edit();
        for (Map.Entry<String, ?> kv : old.getAll().entrySet()) {
            String k = kv.getKey();
            Object v = kv.getValue();
            if (p.contains(k) || v == null) continue;
            if (v instanceof Boolean) e.putBoolean(k, (Boolean) v);
            else if (v instanceof Integer) e.putInt(k, (Integer) v);
            else if (v instanceof Long) e.putLong(k, (Long) v);
            else if (v instanceof Float) e.putFloat(k, (Float) v);
            else if (v instanceof String) e.putString(k, (String) v);
            else if (v instanceof java.util.Set) {
                @SuppressWarnings("unchecked") java.util.Set<String> set = (java.util.Set<String>) v;
                e.putStringSet(k, set);
            }
        }
        e.putBoolean(PREF_LEGACY_MERGED, true).apply();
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
        return expertBits(c) == 2 && !ternaryPackActive(c);
    }

    /**
     * True when the active model has its own ternary expert pack on the phone (twinplane, sinkguard, One-Plane).
     * The 2-bit setting quantises the stock NVFP4 experts at load and drops the pack, which replaces the model,
     * so for these models the 2-bit choice is ignored and its controls are hidden. The 2-bit engine path stays
     * for a model folder with no pack.
     */
    /** Pure-Java rule: 2-bit runs only when asked for, not One-Plane, and the model has no ternary pack. */
    static boolean effectiveTwoBit(boolean isOnePlane, boolean twoBitExperts, File ternaryPack) {
        return !isOnePlane && twoBitExperts && ternaryPack == null;
    }

    static boolean ternaryPackActive(Context c) {
        return activeModelPackFile(c) != null;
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

    /** Faster replies: a helper thread keeps one CPU core busy during replies so the clock stays up. Off by default. */
    static boolean clockHold(Context c) {
        return prefs(c).getBoolean(PREF_CLOCK_HOLD, false);
    }

    /**
     * CPU mask for the reply-time clock keepalive: cpu3 (0x8). Measured on the Galaxy S26; harmless on other phones,
     * where it is still just one spinning thread.
     */
    static final String CLOCK_HOLD_CPU_MASK = "8";

    /** Spin 90% of each 20 ms period: holds the clock as well as 100% on the S26 with about 10% less CPU. */
    static final String CLOCK_HOLD_DUTY_PCT = "90";
    static final String CLOCK_HOLD_PERIOD_US = "20000";

    /**
     * Engine values {TF_VK_CPU_KEEPALIVE, TF_VK_CPU_KEEPALIVE_DUTY, TF_VK_CPU_KEEPALIVE_PERIOD_US} when on and Cool
     * mode is off, or null to leave all three unset.
     */
    static String[] clockHoldEnv(boolean on, boolean coolMode) {
        return on && !coolMode ? new String[] {CLOCK_HOLD_CPU_MASK, CLOCK_HOLD_DUTY_PCT, CLOCK_HOLD_PERIOD_US} : null;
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
     * True when free memory meets the full-speed target at the displayed 0.1 GB precision,
     * so the memory card never tells the user "6.8 GB free / needs 6.8 GB free; close apps".
     */
    static boolean hasEnoughMemForFullSpeed(long availMb, long wantMb) {
        if (availMb >= wantMb) return true;
        long availTenths = Math.round(availMb * 10.0 / 1024.0);
        long wantTenths = Math.round(wantMb * 10.0 / 1024.0);
        return availTenths >= wantTenths;
    }

    /** Formats the Home memory card text plainly, advising to close apps only when below the full-speed need. */
    static String formatMemoryCard(long availMb, long totalMb, int window, int kvBytesPerToken) {
        long wantMb = memWantMb(window, kvBytesPerToken);
        boolean ok = hasEnoughMemForFullSpeed(availMb, wantMb);
        String detail = ok
                ? "Enough memory for full speed"
                : String.format(Locale.US, "Needs %.1f GB free for full speed — close other apps for a bigger cache",
                        wantMb / 1024.0);
        return String.format(Locale.US, "Memory: %.1f GB free of %.1f GB (window %s)\n%s",
                availMb / 1024.0, totalMb / 1024.0, ContextWindow.formatCount(window), detail);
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

    /** Rejects any fallback path under {@code /data/local/tmp}; model assets live only in the model folder. */
    private static boolean isDisallowedTmpPath(File f) {
        if (f == null) return false;
        String p = f.getPath();
        return "/data/local/tmp".equals(p) || p.startsWith("/data/local/tmp/");
    }

    /** Pure-Java helper: locates the active model's pack file (from manifest) in modelDir (never /data/local/tmp). */
    static File resolveModelPack(ModelCatalog.ModelEntry entry, File modelDir, File fallbackFile) {
        String packName = (entry != null && entry.packFile != null && !entry.packFile.isEmpty())
                ? entry.packFile : TWINPLANE_PACK_NAME;
        if (modelDir != null) {
            File local = new File(modelDir, packName);
            if (local.isFile() && local.canRead() && local.length() > 0L) return local;
        }
        boolean allowFallback = (entry == null || entry.packKind == ModelCatalog.PackKind.TWINPLANE);
        if (allowFallback && fallbackFile != null && !isDisallowedTmpPath(fallbackFile)
                && fallbackFile.isFile() && fallbackFile.canRead() && fallbackFile.length() > 0L) {
            return fallbackFile;
        }
        return null;
    }

    /** Pure-Java helper: locates a readable experts_ts.bin in modelDir (never /data/local/tmp). */
    static File resolveTwinplanePack(File modelDir, File fallbackFile) {
        return resolveModelPack(null, modelDir, fallbackFile);
    }

    static File activeModelPackFile(Context c) {
        ModelCatalog.ModelEntry active = activeModel(c);
        return resolveModelPack(active, modelDir(c), null);
    }

    static File twinplanePackFile(Context c) {
        return activeModelPackFile(c);
    }

    /**
     * Pure-Java helper: locates and header-verifies the active model's ternary dense body pack in
     * {@code modelDir} ONLY when its catalog entry declares a {@code bodyFile} (e.g. {@code body_ts.bin}).
     * Never falls back to {@code /data/local/tmp}.
     */
    static File resolveTernaryBodyPack(ModelCatalog.ModelEntry entry, File modelDir) {
        if (entry == null || entry.bodyFile == null || entry.bodyFile.isEmpty() || modelDir == null) {
            return null;
        }
        File local = new File(modelDir, entry.bodyFile);
        if (!local.isFile() || !local.canRead() || local.length() <= 0L) return null;
        return PackVerifier.verifyTernaryBody(local).ok ? local : null;
    }

    static File ternaryBodyPackFile(Context c) {
        return resolvePack(c).body.file;
    }

    /**
     * Pure-Java helper: locates and header/shape-verifies the active model's runtime attention LoRA
     * adapter in {@code modelDir}. When the catalog entry declares {@code loraFile}, resolves that exact
     * file in {@code modelDir}. Otherwise checks standard adapter filenames inside {@code modelDir}
     * (never falls back to {@code /data/local/tmp}).
     */
    static File resolveLoraAdapter(ModelCatalog.ModelEntry entry, File modelDir) {
        if (modelDir == null) return null;
        if (entry != null && entry.loraFile != null && !entry.loraFile.isEmpty()) {
            File local = new File(modelDir, entry.loraFile);
            if (!local.isFile() || !local.canRead() || local.length() <= 0L) return null;
            return PackVerifier.verifyLora(local, modelDir).ok ? local : null;
        }
        String[] candidates = {LORA_ADAPTER_NAME, LORA_ADAPTER_ALT_NAME, LORA_ADAPTER_SHORT_NAME};
        for (String name : candidates) {
            File f = new File(modelDir, name);
            if (f.isFile() && f.canRead() && f.length() > 0L) {
                return PackVerifier.verifyLora(f, modelDir).ok ? f : null;
            }
        }
        return null;
    }

    static File loraAdapterFile(Context c) {
        return resolvePack(c).lora.file;
    }

    /**
     * Pure-Java helper: locates an optional expert-only Heretic `.tshe` runtime edit pack
     * in {@code modelDir} (never falls back to {@code /data/local/tmp}).
     */
    static File resolveHereticExpertsPack(File modelDir, File fallbackFile) {
        if (modelDir != null) {
            File primary = new File(modelDir, HERETIC_EXPERTS_PACK_NAME);
            if (primary.isFile() && primary.canRead() && primary.length() > 0L) return primary;
            File alt = new File(modelDir, HERETIC_EXPERTS_ALT_NAME);
            if (alt.isFile() && alt.canRead() && alt.length() > 0L) return alt;
        }
        if (fallbackFile != null && !isDisallowedTmpPath(fallbackFile)
                && fallbackFile.isFile() && fallbackFile.canRead() && fallbackFile.length() > 0L) {
            return fallbackFile;
        }
        return null;
    }

    static File hereticExpertsPackFile(Context c) {
        return resolvePack(c).edit.file;
    }

    /** File name of an optional router replacement in the model folder (a router retrained for a pruned pack). */
    static final String ROUTER_OVERRIDE_FILE = "router_override.safetensors";

    /** The model folder's verified router replacement (when declared or overridden), or null. */
    static File routerOverrideFile(Context c) {
        ModelCatalog.ModelEntry active = activeModel(c, EngineBridge.caps(modelPath(c)));
        File dir = modelDir(c);
        SharedPreferences p = prefs(c);
        return resolvePack(active, dir, expertBits(c) == 2, hereticOn(c),
                AdvancedOptions.readOverrides(p)).router.file;
    }

    /**
     * A model that names its own {@code routerFile} uses only that file; any other model uses the
     * folder's legacy {@link #ROUTER_OVERRIDE_FILE}. Two models sharing a folder never pick up each other's router.
     * Verifies the safetensors header and router tensor shapes before returning.
     */
    static File resolveRouterOverride(ModelCatalog.ModelEntry entry, File dir) {
        if (dir == null) return null;
        String name = (entry != null && entry.routerFile != null && !entry.routerFile.isEmpty())
                ? entry.routerFile : ROUTER_OVERRIDE_FILE;
        File f = new File(dir, name);
        if (!f.isFile() || !f.canRead() || f.length() <= 0L) return null;
        return PackVerifier.verifyRouterOverride(f, dir).ok ? f : null;
    }

    // ---------- Unified Pack Resolution, Verification, Status & TF_PACK Startup Line ----------

    enum PartStatus {
        ON,
        OFF,
        NOT_FOUND,
        UNREADABLE,
        REFUSED
    }

    static final class PartState {
        final String label;
        final PartStatus status;
        final String declaredName;
        final File file;
        final long fileBytes;
        final String detail;

        private PartState(String label, PartStatus status, String declaredName,
                          File file, long fileBytes, String detail) {
            this.label = label;
            this.status = status;
            this.declaredName = declaredName == null ? "" : declaredName;
            this.file = file;
            this.fileBytes = Math.max(0L, fileBytes);
            this.detail = detail == null ? "" : detail;
        }

        static PartState on(String label, String declaredName, File file, long fileBytes, String detail) {
            return new PartState(label, PartStatus.ON, declaredName, file, fileBytes, detail);
        }

        static PartState off(String label, String declaredName, String detail) {
            return new PartState(label, PartStatus.OFF, declaredName, null, 0L, detail);
        }

        static PartState notFound(String label, String declaredName) {
            return new PartState(label, PartStatus.NOT_FOUND, declaredName, null, 0L, "");
        }

        static PartState unreadable(String label, String declaredName) {
            return new PartState(label, PartStatus.UNREADABLE, declaredName, null, 0L, "");
        }

        static PartState refused(String label, String declaredName, String reason) {
            return new PartState(label, PartStatus.REFUSED, declaredName, null, 0L, reason);
        }

        boolean isOn() {
            return status == PartStatus.ON && file != null;
        }

        boolean isProblem() {
            return status == PartStatus.NOT_FOUND || status == PartStatus.UNREADABLE || status == PartStatus.REFUSED;
        }

        boolean shouldShowOnCard() {
            return status != PartStatus.OFF || !declaredName.isEmpty() || !detail.isEmpty();
        }

        /** Clear one-line status for model cards and Settings, e.g. {@code Ternary body: not found (body_ts.bin)}. */
        String oneLineStatus() {
            switch (status) {
                case ON: {
                    String name = file != null ? file.getName() : declaredName;
                    return detail.isEmpty()
                            ? (label + ": on (" + name + ")")
                            : (label + ": on (" + name + ", " + detail + ")");
                }
                case NOT_FOUND:
                    return label + ": not found (" + declaredName + ")";
                case UNREADABLE:
                    return label + ": unreadable (" + declaredName + ")";
                case REFUSED:
                    return label + ": refused (" + declaredName + ": " + detail + ")";
                case OFF:
                default:
                    if (!detail.isEmpty()) return label + ": off (" + detail + ")";
                    return label + ": off";
            }
        }
    }

    static final class PackResolution {
        final String modelId;
        final File expertPack;
        final boolean effectiveTwoBit;
        final PartState body;
        final PartState lora;
        final PartState router;
        final PartState edit;
        final boolean editExpertsOnly;

        PackResolution(String modelId, File expertPack, boolean effectiveTwoBit,
                       PartState body, PartState lora, PartState router,
                       PartState edit, boolean editExpertsOnly) {
            this.modelId = modelId == null ? "" : modelId;
            this.expertPack = expertPack;
            this.effectiveTwoBit = effectiveTwoBit;
            this.body = body;
            this.lora = lora;
            this.router = router;
            this.edit = edit;
            this.editExpertsOnly = editExpertsOnly;
        }

        List<PartState> parts() {
            return Collections.unmodifiableList(Arrays.asList(body, lora, router, edit));
        }

        List<String> cardStatusLines() {
            List<String> out = new ArrayList<>();
            for (PartState p : parts()) {
                if (p.shouldShowOnCard()) out.add(p.oneLineStatus());
            }
            return out;
        }

        /**
         * Canonical startup log line checked by phone scripts:
         * {@code TF_PACK model=<id> body=<on|off> body_bytes=<n> lora=<file|off> router=<file|off> edit=<on|off> experts_only=<1|0>}
         */
        String formatLogLine() {
            String id = modelId.isEmpty() ? "unknown" : modelId;
            return "TF_PACK model=" + id
                    + " body=" + (body.isOn() ? "on" : "off")
                    + " body_bytes=" + (body.isOn() ? body.fileBytes : 0L)
                    + " lora=" + (lora.isOn() ? lora.file.getName() : "off")
                    + " router=" + (router.isOn() ? router.file.getName() : "off")
                    + " edit=" + (edit.isOn() ? "on" : "off")
                    + " experts_only=" + (edit.isOn() && editExpertsOnly ? "1" : "0");
        }
    }

    private static String cleanAdvOverride(Map<String, String> advOverrides, String env) {
        if (advOverrides == null) return "";
        String raw = advOverrides.get(env);
        if (raw == null) return "";
        String trimmed = raw.trim();
        if (trimmed.isEmpty()) return "";
        if (AdvancedOptions.OFF_SENTINEL.equals(trimmed)) return AdvancedOptions.OFF_SENTINEL;
        AdvancedOptions.Option opt = AdvancedOptions.BY_ENV.get(env);
        if (opt != null && AdvancedOptions.validateValue(opt, trimmed) != null) return "";
        return trimmed;
    }

    /**
     * Pure-Java pack resolver: resolves expert pack, ternary body, attention LoRA, router override,
     * and Heretic edit strictly within {@code modelDir} (never {@code /data/local/tmp}), honoring
     * Advanced settings overrides and verifying file headers/shapes before use.
     */
    static PackResolution resolvePack(ModelCatalog.ModelEntry entry, File modelDir,
                                      boolean twoBitExperts, boolean hereticPref,
                                      Map<String, String> advOverrides) {
        String modelId = (entry != null && entry.id != null) ? entry.id : "";
        boolean isOnePlane = entry != null && entry.packKind == ModelCatalog.PackKind.ONEPLANE;
        File ternaryPack = resolveModelPack(entry, modelDir, null);
        boolean effTwoBit = effectiveTwoBit(isOnePlane, twoBitExperts, ternaryPack);
        File activePack = effTwoBit ? null : ternaryPack;
        boolean usePack = (activePack != null);
        PackVerifier.ModelGeometry geom = PackVerifier.ModelGeometry.fromModelDir(modelDir);

        // 1. Ternary body (TF_VK_TERNARY_BODY)
        String entryBody = (entry != null && entry.bodyFile != null) ? entry.bodyFile.trim() : "";
        String advBody = cleanAdvOverride(advOverrides, "TF_VK_TERNARY_BODY");
        PartState bodyState;
        if (AdvancedOptions.OFF_SENTINEL.equals(advBody)) {
            bodyState = PartState.off("Ternary body", entryBody, "disabled in Advanced");
        } else {
            String candidate = !advBody.isEmpty() ? advBody : entryBody;
            if (candidate.isEmpty()) {
                bodyState = PartState.off("Ternary body", "", "");
            } else if (modelDir == null) {
                bodyState = PartState.notFound("Ternary body", candidate);
            } else {
                File f = new File(modelDir, candidate);
                if (!f.isFile()) {
                    bodyState = PartState.notFound("Ternary body", candidate);
                } else if (!f.canRead()) {
                    bodyState = PartState.unreadable("Ternary body", candidate);
                } else {
                    PackVerifier.Result vr = PackVerifier.verifyTernaryBody(f);
                    bodyState = vr.ok
                            ? PartState.on("Ternary body", candidate, f, vr.fileBytes, "")
                            : PartState.refused("Ternary body", candidate, vr.error);
                }
            }
        }

        // 2. Attention adapter / LoRA (TF_VK_LORA)
        String entryLora = (entry != null && entry.loraFile != null) ? entry.loraFile.trim() : "";
        String advLora = cleanAdvOverride(advOverrides, "TF_VK_LORA");
        PartState loraState;
        if (AdvancedOptions.OFF_SENTINEL.equals(advLora)) {
            loraState = PartState.off("Attention adapter", entryLora, "disabled in Advanced");
        } else {
            String candidate = !advLora.isEmpty() ? advLora : entryLora;
            boolean declared = !candidate.isEmpty();
            if (!declared && modelDir != null) {
                String[] stdNames = {LORA_ADAPTER_NAME, LORA_ADAPTER_ALT_NAME, LORA_ADAPTER_SHORT_NAME};
                for (String std : stdNames) {
                    File probe = new File(modelDir, std);
                    if (probe.isFile()) {
                        candidate = std;
                        break;
                    }
                }
            }
            if (candidate.isEmpty()) {
                loraState = PartState.off("Attention adapter", "", "");
            } else if (modelDir == null) {
                loraState = PartState.notFound("Attention adapter", candidate);
            } else {
                File f = new File(modelDir, candidate);
                if (!f.isFile()) {
                    loraState = PartState.notFound("Attention adapter", candidate);
                } else if (!f.canRead()) {
                    loraState = PartState.unreadable("Attention adapter", candidate);
                } else {
                    PackVerifier.Result vr = PackVerifier.verifyLora(f, geom);
                    loraState = vr.ok
                            ? PartState.on("Attention adapter", candidate, f, vr.fileBytes, "")
                            : PartState.refused("Attention adapter", candidate, vr.error);
                }
            }
        }

        // 3. Router replacement (TF_VK_ROUTER_OVERRIDE)
        // A model that declares routerFile uses only that file; any other model probes legacy
        // ROUTER_OVERRIDE_FILE when present so two models sharing a folder never cross-load routers.
        String entryRouter = (entry != null && entry.routerFile != null) ? entry.routerFile.trim() : "";
        String advRouter = cleanAdvOverride(advOverrides, "TF_VK_ROUTER_OVERRIDE");
        PartState routerState;
        if (AdvancedOptions.OFF_SENTINEL.equals(advRouter)) {
            routerState = PartState.off("Router replacement", entryRouter, "disabled in Advanced");
        } else {
            String candidate = !advRouter.isEmpty() ? advRouter : (usePack ? entryRouter : "");
            if (candidate.isEmpty() && usePack && entryRouter.isEmpty() && modelDir != null) {
                File legacy = new File(modelDir, ROUTER_OVERRIDE_FILE);
                if (legacy.isFile()) {
                    candidate = ROUTER_OVERRIDE_FILE;
                }
            }
            if (candidate.isEmpty()) {
                if (!entryRouter.isEmpty() && !usePack) {
                    routerState = PartState.off("Router replacement", entryRouter, "no expert pack");
                } else {
                    routerState = PartState.off("Router replacement", "", "");
                }
            } else if (modelDir == null) {
                routerState = PartState.notFound("Router replacement", candidate);
            } else {
                File f = new File(modelDir, candidate);
                if (!f.isFile()) {
                    routerState = PartState.notFound("Router replacement", candidate);
                } else if (!f.canRead()) {
                    routerState = PartState.unreadable("Router replacement", candidate);
                } else {
                    PackVerifier.Result vr = PackVerifier.verifyRouterOverride(f, geom);
                    routerState = vr.ok
                            ? PartState.on("Router replacement", candidate, f, vr.fileBytes, "")
                            : PartState.refused("Router replacement", candidate, vr.error);
                }
            }
        }

        // 4. Heretic edit (TF_VK_HERETIC_EDIT + TF_VK_HERETIC_EXPERTS_ONLY)
        boolean entryAllowsHeretic = (entry == null) || entry.hereticEdit;
        String declaredHeretic = (entry != null && entry.hereticFile != null && !entry.hereticFile.isEmpty())
                ? entry.hereticFile.trim()
                : HERETIC_EXPERTS_PACK_NAME;
        String advExpOnly = cleanAdvOverride(advOverrides, "TF_VK_HERETIC_EXPERTS_ONLY");
        boolean expertsOnly = !"0".equals(advExpOnly);
        PartState editState;
        if (!entryAllowsHeretic) {
            editState = PartState.off("Heretic edit", "", "");
            expertsOnly = false;
        } else if (!hereticPref) {
            editState = PartState.off("Heretic edit", declaredHeretic, "disabled in Settings");
            expertsOnly = false;
        } else if (!usePack) {
            editState = PartState.off("Heretic edit", declaredHeretic, "no expert pack");
            expertsOnly = false;
        } else if (modelDir == null) {
            editState = PartState.notFound("Heretic edit", declaredHeretic);
            expertsOnly = false;
        } else {
            File f = new File(modelDir, declaredHeretic);
            String usedName = declaredHeretic;
            if (!f.isFile() && HERETIC_EXPERTS_PACK_NAME.equals(declaredHeretic)) {
                File alt = new File(modelDir, HERETIC_EXPERTS_ALT_NAME);
                if (alt.isFile()) {
                    f = alt;
                    usedName = HERETIC_EXPERTS_ALT_NAME;
                }
            }
            if (!f.isFile()) {
                editState = PartState.notFound("Heretic edit", declaredHeretic);
                expertsOnly = false;
            } else if (!f.canRead()) {
                editState = PartState.unreadable("Heretic edit", usedName);
                expertsOnly = false;
            } else {
                PackVerifier.Result vr = PackVerifier.verifyHereticEdit(f);
                if (vr.ok) {
                    editState = PartState.on("Heretic edit", usedName, f, vr.fileBytes,
                            expertsOnly ? "experts-only" : "");
                } else {
                    editState = PartState.refused("Heretic edit", usedName, vr.error);
                    expertsOnly = false;
                }
            }
        }

        return new PackResolution(modelId, activePack, effTwoBit,
                bodyState, loraState, routerState, editState, expertsOnly);
    }

    static PackResolution resolvePack(Context c) {
        ModelCatalog.ModelEntry active = activeModel(c);
        File dir = modelDir(c);
        SharedPreferences p = prefs(c);
        return resolvePack(active, dir, expertBits(c) == 2, hereticOn(c), AdvancedOptions.readOverrides(p));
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

    static String defaultReasoningEffort(Context c) {
        return normalizeEffort(prefs(c).getString(PREF_DEFAULT_EFFORT, EFFORT_OFF));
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

    static final int MAX_CTX = 4096, MAX_REPLY = 2048;
    /** Default prompt cap when web tools aren't configured for larger page excerpts. */
    private static final int PROMPT_CAP = 1792;

    /** Prompt tokens that fit next to a reply of this length; 64 are kept spare for the chat template. */
    static int promptBudget(int replyTokens) {
        return Math.min(PROMPT_CAP, MAX_CTX - replyTokens) - 64;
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
        apply(c, twoBitExperts, maxTokens, defaultReasoningEffort(c), null, null, 0, 0);
    }

    static void apply(Context c, boolean twoBitExperts, int maxTokens, String reasoningEffort,
                      Double dryMultiplierOverride, Integer dryAllowedOverride) {
        apply(c, twoBitExperts, maxTokens, reasoningEffort, dryMultiplierOverride, dryAllowedOverride, 0, 0);
    }

    private static void baselineSet(Set<String> touched, String key, String value) throws Exception {
        Os.setenv(key, value, true);
        touched.add(key);
    }

    private static void baselineUnset(Set<String> touched, String key) throws Exception {
        Os.unsetenv(key);
        touched.add(key);
    }

    static void apply(Context c, boolean twoBitExperts, int maxTokens, String reasoningEffort,
                      Double dryMultiplierOverride, Integer dryAllowedOverride,
                      int maxCtxOverride, int extraVisionMb) {
        EngineCaps caps = EngineBridge.caps(modelPath(c));
        ModelCatalog.ModelEntry active = activeModel(c, caps);
        File activeDir = modelDir(c);
        SharedPreferences advPrefs = prefs(c);
        Map<String, String> advOverrides = AdvancedOptions.readOverrides(advPrefs);
        String extraRaw = AdvancedOptions.readExtraFlags(advPrefs);
        PackResolution pack = resolvePack(active, activeDir, twoBitExperts, hereticOn(c), advOverrides);
        boolean effectiveTwoBit = pack.effectiveTwoBit;
        File packFile = pack.expertPack;
        boolean usePack = (packFile != null);
        File ternaryBodyFile = pack.body.file;
        boolean useTernaryBody = pack.body.isOn();
        boolean npu = !useTernaryBody && effectiveNpuPrefill(c);
        File npuDir = npu ? npuLibDir(c) : null;
        if (npuDir == null) npu = false;
        boolean draft = draftingOn(c);
        int effectiveMaxCtx = maxCtxOverride > 0 ? ContextWindow.normalize(maxCtxOverride) : maxCtx(c);
        int extraKvMb = ContextWindow.extraKvMb(effectiveMaxCtx, caps.kvBytesPerToken);
        int extraReserveMb = extraKvMb + Math.max(0, extraVisionMb);
        // Track every env var set or unset during the baseline pass so AdvancedOptions.buildPlan
        // never clears an app-owned variable when a previous extra flag is removed.
        Set<String> baselineTouched = new LinkedHashSet<>();
        try {
            baselineSet(baselineTouched, "TF_VK_MAX_CTX", String.valueOf(effectiveMaxCtx));
            baselineSet(baselineTouched, "TF_VK_CHAT_MAX_TOKENS", String.valueOf(maxTokens));
            baselineSet(baselineTouched, "TF_VK_EXP_Q2", effectiveTwoBit ? "1" : "0");
            baselineSet(baselineTouched, "TF_VK_HMX_PREFILL", npu ? "1" : "0");
            if (useTernaryBody) {
                baselineSet(baselineTouched, "TF_VK_TERNARY_BODY", ternaryBodyFile.getAbsolutePath());
            } else {
                baselineUnset(baselineTouched, "TF_VK_TERNARY_BODY");
            }
            if (npu && npuDir != null) {
                String dspPath = npuDir.getAbsolutePath() + ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp";
                baselineSet(baselineTouched, "ADSP_LIBRARY_PATH", dspPath);
                baselineSet(baselineTouched, "DSP_LIBRARY_PATH", dspPath);
            }
            if (usePack) {
                baselineSet(baselineTouched, "TF_VK_TS_PACK", packFile.getAbsolutePath());
                baselineSet(baselineTouched, "TF_VK_PREFILL_CHUNK", "512");
                baselineSet(baselineTouched, "TF_VK_PREFILL_MOE_MB", "1");
                baselineSet(baselineTouched, "TF_VK_PREFILL_MB", "1");
                // Exact speedups checked on the phone with ternary packs (same output hashes as without):
                // chunked DeltaNet recurrence in reading, and skipping the prefetch router while flash is idle.
                baselineSet(baselineTouched, "TF_VK_GDN_CHUNK", "16");
                baselineSet(baselineTouched, "TF_VK_PF_AUTO", "1");
                if (pack.edit.isOn()) {
                    baselineSet(baselineTouched, "TF_VK_HERETIC_EDIT", pack.edit.file.getAbsolutePath());
                    // Phone dense weights already carry the attention part of the Heretic edit;
                    // enforce experts-only at load time so attention is never applied twice.
                    baselineSet(baselineTouched, "TF_VK_HERETIC_EXPERTS_ONLY", pack.editExpertsOnly ? "1" : "0");
                } else {
                    baselineUnset(baselineTouched, "TF_VK_HERETIC_EDIT");
                    baselineUnset(baselineTouched, "TF_VK_HERETIC_EXPERTS_ONLY");
                }
            } else {
                baselineUnset(baselineTouched, "TF_VK_TS_PACK");
                baselineUnset(baselineTouched, "TF_VK_HERETIC_EDIT");
                baselineUnset(baselineTouched, "TF_VK_HERETIC_EXPERTS_ONLY");
                baselineUnset(baselineTouched, "TF_VK_GDN_CHUNK");
                baselineUnset(baselineTouched, "TF_VK_PF_AUTO");
                baselineSet(baselineTouched, "TF_VK_PREFILL_CHUNK", (npu || useTernaryBody) ? (npu ? "1024" : "512") : "0");
                baselineSet(baselineTouched, "TF_VK_PREFILL_MOE_MB", (effectiveTwoBit || npu || useTernaryBody) ? "1" : "0");
                baselineSet(baselineTouched, "TF_VK_PREFILL_MB", (effectiveTwoBit || npu || useTernaryBody) ? "1" : "0");
            }
            if (pack.router.isOn()) {
                baselineSet(baselineTouched, "TF_VK_ROUTER_OVERRIDE", pack.router.file.getAbsolutePath());
            } else {
                baselineUnset(baselineTouched, "TF_VK_ROUTER_OVERRIDE");
            }

            // Load verified runtime attention adapter by default whenever the file is present.
            File loraFile = pack.lora.file;
            if (pack.lora.isOn()) baselineSet(baselineTouched, "TF_VK_LORA", loraFile.getAbsolutePath());
            else baselineUnset(baselineTouched, "TF_VK_LORA");

            baselineSet(baselineTouched, "TF_VK_MTP", draft ? "1" : "0");

            if (effectiveTwoBit && packOn(c)) baselineSet(baselineTouched, "TF_VK_Q2_PACK", "1");
            else baselineUnset(baselineTouched, "TF_VK_Q2_PACK");

            String[] cEnv = cacheEnv(cacheMbForModel(c, active), extraReserveMb);
            if (cEnv[0] != null) baselineSet(baselineTouched, "TF_VK_CACHE_MB", cEnv[0]);
            else baselineUnset(baselineTouched, "TF_VK_CACHE_MB");
            if (cEnv[1] != null) baselineSet(baselineTouched, "TF_VK_CACHE_RESERVE_MB", cEnv[1]);
            else baselineUnset(baselineTouched, "TF_VK_CACHE_RESERVE_MB");
            baselineSet(baselineTouched, "TF_VK_CACHE_SAFE_CLAMP", cEnv[2]);

            // 5e: Persistent expert heat file & pinning
            String mDir = modelPath(c);
            if (mDir != null) {
                baselineSet(baselineTouched, "TF_VK_HEAT_FILE", new File(mDir, "expert_heat.bin").getAbsolutePath());
            } else {
                baselineUnset(baselineTouched, "TF_VK_HEAT_FILE");
            }
            String[] tk = topkEnv(top6(c));
            if (tk != null) {
                baselineSet(baselineTouched, "TF_VK_TOPK", tk[0]);
                baselineSet(baselineTouched, "TF_VK_TOPK_NORM_K", tk[1]);
            } else {
                baselineUnset(baselineTouched, "TF_VK_TOPK");
                baselineUnset(baselineTouched, "TF_VK_TOPK_NORM_K");
            }
            baselineUnset(baselineTouched, "TRITSPEED_TOPK_NORM_K");
            if (pinEnabled(c) && pinPct(c) > 0) {
                baselineSet(baselineTouched, "TF_VK_PIN_PCT", String.valueOf(pinPct(c)));
            } else {
                baselineUnset(baselineTouched, "TF_VK_PIN_PCT");
            }

            String[] ka = clockHoldEnv(clockHold(c), coolMode(c));
            if (ka != null) {
                baselineSet(baselineTouched, "TF_VK_CPU_KEEPALIVE", ka[0]);
                baselineSet(baselineTouched, "TF_VK_CPU_KEEPALIVE_DUTY", ka[1]);
                baselineSet(baselineTouched, "TF_VK_CPU_KEEPALIVE_PERIOD_US", ka[2]);
            } else {
                baselineUnset(baselineTouched, "TF_VK_CPU_KEEPALIVE");
                baselineUnset(baselineTouched, "TF_VK_CPU_KEEPALIVE_DUTY");
                baselineUnset(baselineTouched, "TF_VK_CPU_KEEPALIVE_PERIOD_US");
            }

            String eff = normalizeEffort(reasoningEffort);
            baselineSet(baselineTouched, "TF_VK_REASONING_EFFORT", eff);

            double dryMult;
            int dryAllowed;
            if (dryMultiplierOverride != null) {
                dryMult = clampDryMultiplier(dryMultiplierOverride);
                dryAllowed = dryAllowedOverride != null ? clampDryAllowedLength(dryAllowedOverride) : DEFAULT_DRY_ALLOWED;
            } else if (dryEnabled(c)) {
                dryMult = dryMultiplier(c);
                dryAllowed = dryAllowedOverride != null ? clampDryAllowedLength(dryAllowedOverride) : dryAllowedLength(c);
            } else {
                dryMult = 0.0;
                dryAllowed = DEFAULT_DRY_ALLOWED;
            }

            if (dryMult > 0.0) {
                baselineSet(baselineTouched, "TF_VK_DRY_MULT", String.format(Locale.US, "%.4f", dryMult));
                baselineSet(baselineTouched, "TF_VK_DRY_BASE", String.format(Locale.US, "%.4f", DRY_BASE));
                baselineSet(baselineTouched, "TF_VK_DRY_ALLOWED", String.valueOf(dryAllowed));
                baselineSet(baselineTouched, "TF_VK_DRY_LAST_N", String.valueOf(DRY_LAST_N));
            } else {
                baselineUnset(baselineTouched, "TF_VK_DRY_MULT");
                baselineUnset(baselineTouched, "TF_VK_DRY_BASE");
                baselineUnset(baselineTouched, "TF_VK_DRY_ALLOWED");
                baselineUnset(baselineTouched, "TF_VK_DRY_LAST_N");
            }

            baselineSet(baselineTouched, "TF_VK_PIPELINE_CACHE_DIR",
                    new File(c.getCacheDir(), "vk_pipeline_cache").getAbsolutePath());
            baselineSet(baselineTouched, "ADSP_LIBRARY_PATH", adspLibraryPath(c.getApplicationInfo().nativeLibraryDir, npu, npuDir));

            // Capture native engine stderr into last_engine.log + logcat (idempotent, safe no-op on old .so).
            File filesDir = c.getFilesDir();
            if (filesDir != null) {
                EngineBridge.initEngineLog(new File(filesDir, "last_engine.log").getAbsolutePath());
            }

            // §2.3 & §2.4: apply AdvancedOptions registry overrides and extra flags on top of baseline,
            // fold OPEN-time hash into TF_VK_APP_LOAD_SIG, and fold CHANGES_ANSWERS hash into TF_VK_APP_STATE_SIG.
            AdvancedOptions.Plan advPlan;
            boolean openSigChanged;
            synchronized (ADV_APPLY_LOCK) {
                advPlan = AdvancedOptions.buildPlan(advOverrides, extraRaw, activeDir, filesDir,
                        lastAppliedExtraKeys, baselineTouched);
                openSigChanged = lastAppliedOpenSig != null && !lastAppliedOpenSig.equals(advPlan.openLoadSigHash);
                if (openSigChanged) pendingEngineReload = true;
                lastAppliedOpenSig = advPlan.openLoadSigHash;
                lastAppliedExtraKeys = new LinkedHashSet<>(advPlan.extraKeys);
            }
            if (!advPlan.extraWarnings.isEmpty()) {
                for (String w : advPlan.extraWarnings) {
                    Log.w("tritspeed", "ADV_EXTRA_OWNED_KEY " + w);
                }
            }
            for (Map.Entry<String, String> entry : advPlan.mutations.entrySet()) {
                String key = entry.getKey();
                // Verified pack file rows (body, LoRA, router) were already resolved & header-checked
                // by resolvePack() above; never let a registry path override bypass PackVerifier refusal.
                if (!advPlan.extraKeys.contains(key)
                        && ("TF_VK_TERNARY_BODY".equals(key)
                        || "TF_VK_LORA".equals(key)
                        || "TF_VK_ROUTER_OVERRIDE".equals(key))) {
                    continue;
                }
                if (entry.getValue() != null) {
                    Os.setenv(key, entry.getValue(), true);
                } else {
                    Os.unsetenv(key);
                }
            }
            // If Advanced explicitly enabled NPU prompt reading, ensure ADSP_LIBRARY_PATH includes the skeleton dir.
            if ("1".equals(advPlan.mutations.get("TF_VK_HMX_PREFILL"))) {
                File advNpuDir = npuLibDir(c);
                if (advNpuDir != null) {
                    String dspPath = adspLibraryPath(c.getApplicationInfo().nativeLibraryDir, true, advNpuDir);
                    Os.setenv("ADSP_LIBRARY_PATH", dspPath, true);
                    Os.setenv("DSP_LIBRARY_PATH", dspPath, true);
                }
            }
            if (!advPlan.openLoadSigHash.isEmpty()) {
                Os.setenv("TF_VK_APP_LOAD_SIG", advPlan.openLoadSigHash, true);
            } else {
                Os.unsetenv("TF_VK_APP_LOAD_SIG");
            }
            if (!advPlan.answerChangeHash.isEmpty()) {
                Os.setenv("TF_VK_APP_STATE_SIG", advPlan.answerChangeHash, true);
            } else {
                Os.unsetenv("TF_VK_APP_STATE_SIG");
            }
            if (pendingEngineReload && EngineBridge.isHeldByCurrentThread()) {
                pendingEngineReload = false;
                EngineBridge.unloadEngine();
            }
            for (PartState part : pack.parts()) {
                if (part.status == PartStatus.REFUSED || part.status == PartStatus.UNREADABLE) {
                    Log.w("tritspeed", "TF_PACK_REFUSE " + part.oneLineStatus());
                }
            }
            Log.i("tritspeed", pack.formatLogLine());
            if (!advPlan.activeOverrides.isEmpty() || loraFile != null || openSigChanged) {
                StringBuilder logLine = new StringBuilder("ADV_ENV_APPLIED");
                logLine.append(" open_sig=").append(advPlan.openLoadSigHash.isEmpty() ? "default" : advPlan.openLoadSigHash);
                logLine.append(" ans_sig=").append(advPlan.answerChangeHash.isEmpty() ? "default" : advPlan.answerChangeHash);
                if (openSigChanged) logLine.append(" reload=1");
                if (loraFile != null && !advPlan.activeOverrides.containsKey("TF_VK_LORA")) {
                    logLine.append(" TF_VK_LORA=").append(loraFile.getName());
                }
                for (Map.Entry<String, String> ov : advPlan.activeOverrides.entrySet()) {
                    logLine.append(' ').append(ov.getKey()).append('=')
                            .append(ov.getValue().isEmpty() ? "<unset>" : ov.getValue());
                }
                Log.i("tritspeed", logLine.toString());
            }
        } catch (Exception ignored) {
            // A switch that cannot be set leaves the engine's default.
        }
    }
}
