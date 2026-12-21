package com.thinkoff.tensorfold;

/**
 * JVM unit tests for Section 5 (Performance and Heat settings):
 *  - 5b: PerfStats formatting with 0 drafted ("draft off"), 0 cache lookups (no div-by-zero),
 *        normal values, battery temperature + thermal state, missing thermal data ("no thermal data"),
 *        and pinning warm-up indicator.
 *  - 5a: Pace.Controller state machine (Off, Fixed 4..15, Auto cool / MODERATE 70% / headroom >= 0.85 /
 *        SEVERE 50% / CRITICAL pause, and missing thermal fallback).
 *  - 5e/5d: EngineSetup safeMaxCacheMb (12 GB + NPU <= 3584, <= MemAvailable - 1.5 GB, drafter deduction),
 *        autoCacheMb, and pinPct clamping.
 */
public final class PerfSettingsTest {
    private static void check(boolean cond, String msg) {
        if (!cond) throw new AssertionError(msg);
    }

    public static void main(String[] args) {
        testPerfStatsFormatting();
        testPaceController();
        testCacheAndPinMath();
        System.out.println("PerfSettingsTest ok");
    }

    private static void testPerfStatsFormatting() {
        // 1. Zero drafted & zero cache lookups (no div-by-zero; shows "draft off")
        PerfStats.Snapshot empty = new PerfStats.Snapshot(10, 1000, 0, 0, 0, 0, 0, 0, 0f, 0f, 0f, 0, 512);
        String sEmpty = PerfStats.formatReadout(empty, null, null, false, false);
        check(sEmpty.contains("draft off"), "expected draft off: " + sEmpty);
        check(!sEmpty.contains("cache "), "0 cache lookups must not show cache %: " + sEmpty);
        check(sEmpty.contains("no thermal data"), "missing thermal must say no thermal data: " + sEmpty);
        check(!sEmpty.contains("°C"), "missing battery temp must not be guessed: " + sEmpty);

        // 2. Full realistic snapshot matching Section 5b example
        PerfStats.Snapshot full = new PerfStats.Snapshot(
                113, 10000, 170, 10000, 71, 100, 880, 120, 12.0f, 10.5f, 0f, 200, 1000);
        String sFull = PerfStats.formatReadout(full, 38.5f, "MODERATE", true, true);
        check(sFull.contains("11.2 tok/s"), "decode tps: " + sFull);
        check(sFull.contains("draft 71%"), "draft pct: " + sFull);
        check(sFull.contains("cache 88%"), "cache pct: " + sFull);
        check(sFull.contains("prompt 17 tok/s"), "prompt tps: " + sFull);
        check(sFull.contains("38.5°C MODERATE"), "temp+thermal: " + sFull);
        check(sFull.contains("pin 200/1000"), "pin slots: " + sFull);

        // 3. Pinning requested before heat file exists -> "pin warming up"
        PerfStats.Snapshot cold = new PerfStats.Snapshot(5, 500, 10, 100, 0, 0, 10, 10, 0f, 0f, 6.0f, 0, 500);
        String sCold = PerfStats.formatReadout(cold, 35.0f, "NONE", true, true);
        check(sCold.contains("pin warming up"), "expected pin warming up: " + sCold);
        check(sCold.contains("cap 6.0"), "expected pace cap: " + sCold);

        // 4. Diagnostics string includes all fields cleanly
        String diag = PerfStats.formatDiagnostics(full, 38.5f, "MODERATE", true);
        check(diag.contains("generated=113") && diag.contains("draft=71/100") && diag.contains("battery_c=38.5"),
                "diagnostics incomplete: " + diag);
        check(diag.contains("prefill_dev=gpu"), "expected prefill_dev=gpu: " + diag);
        check(sFull.contains("prompt 17 tok/s (GPU)"), "expected (GPU) tag: " + sFull);

        // 5. Active NPU readout from 16-element JNI stats array
        long[] rawNpu = new long[]{10, 1000, 540, 10000, 0, 0, 10, 0, 0, 0, 0, 0, 512, 540, 540, 1};
        PerfStats.Snapshot npuSnap = PerfStats.Snapshot.fromRaw(rawNpu);
        check(npuSnap.prefillNpu, "expected prefillNpu=true");
        String sNpu = PerfStats.formatReadout(npuSnap, 36.0f, "NONE", true, false);
        check(sNpu.contains("prompt 54 tok/s (NPU)"), "expected (NPU) tag: " + sNpu);
        String dNpu = PerfStats.formatDiagnostics(npuSnap, 36.0f, "NONE", true);
        check(dNpu.contains("prefill_dev=npu"), "expected prefill_dev=npu: " + dNpu);
    }

    private static void testPaceController() {
        // Off mode always returns 0
        Pace.Controller off = new Pace.Controller(Pace.MODE_OFF, 8, true);
        Pace.Action aOff = off.updateThermal(Pace.ThermalLevel.CRITICAL, 0.99f);
        check(aOff.targetTps == 0f && !aOff.stopTooHot, "Off mode must not cap or stop");

        // Fixed mode clamps to 4..30
        Pace.Controller fixLow = new Pace.Controller(Pace.MODE_FIXED, 1, true);
        check(fixLow.evaluate().targetTps == 4f, "Fixed min clamp");
        Pace.Controller fixHigh = new Pace.Controller(Pace.MODE_FIXED, 99, true);
        check(fixHigh.evaluate().targetTps == 30f, "Fixed max clamp");

        // Auto mode with thermal data: observe 64 tokens at ~10 tok/s baseline
        Pace.Controller auto = new Pace.Controller(Pace.MODE_AUTO, 8, true);
        // 65 tokens in 6400 ms -> (65-1)/6.4 = 10.0 tok/s, locks baseline
        auto.observeStats(new PerfStats.Snapshot(65, 6400, 0, 0, 0, 0, 0, 0, 0f, 0f, 0f, 0, 0));
        check(Math.abs(auto.baselineTps() - 10.0f) < 0.05f, "baseline: " + auto.baselineTps());

        // Cool -> uncapped
        Pace.Action cool = auto.updateThermal(Pace.ThermalLevel.LIGHT, 0.50f);
        check(cool.targetTps == 0f && !cool.stopTooHot, "cool uncapped");

        // Headroom >= 0.85 promotes to MODERATE -> 70% of 10.0 = 7.0 tok/s
        Pace.Action hr = auto.updateThermal(Pace.ThermalLevel.LIGHT, 0.86f);
        check(Math.abs(hr.targetTps - 7.0f) < 0.05f && !hr.stopTooHot, "headroom 70%: " + hr.targetTps);

        // SEVERE -> 50% of 10.0 = 5.0 tok/s
        Pace.Action sev = auto.updateThermal(Pace.ThermalLevel.SEVERE, 0.92f);
        check(Math.abs(sev.targetTps - 5.0f) < 0.05f && !sev.stopTooHot, "severe 50%: " + sev.targetTps);

        // CRITICAL -> stopTooHot
        Pace.Action crit = auto.updateThermal(Pace.ThermalLevel.CRITICAL, 1.0f);
        check(crit.stopTooHot, "critical must stop");

        // No thermal data -> Auto behaves like Off
        Pace.Controller noTherm = new Pace.Controller(Pace.MODE_AUTO, 8, false);
        Pace.Action aNoTherm = noTherm.updateThermal(Pace.ThermalLevel.CRITICAL, 1.0f);
        check(aNoTherm.targetTps == 0f && !aNoTherm.stopTooHot, "no thermal data acts like Off");
    }

    private static void testCacheAndPinMath() {
        // 12 GB phone (11800 MB total, 7000 MB avail) with NPU on -> <= 3584 AND <= MemAvail - 1536 - 900
        int max12Npu = EngineSetup.safeMaxCacheMb(7000, 11800, 0, true);
        check(max12Npu <= 3584 && max12Npu <= 7000 - 1536, "12 GB NPU cap: " + max12Npu);

        // Tighter memory: 4500 MB avail, NPU off, 300 MB drafter -> 4500 - 1536 - 300 = 2664 MB
        int maxTight = EngineSetup.safeMaxCacheMb(4500, 12000, 300, false);
        check(maxTight == 2664, "tight drafter deduction: " + maxTight);

        // 16 GB phone (16000 MB total, 12000 MB avail) -> never above engine 5458 MB clamp
        int max16 = EngineSetup.safeMaxCacheMb(12000, 16000, 0, false);
        check(max16 == 5458, "16 GB engine clamp: " + max16);

        // 12 GB phone autoCacheMb leaves 1500 MB OS reserve (matches vk_engine.zig pickSafeCacheMb)
        int auto12 = EngineSetup.autoCacheMb(6500, 11085, true, false);
        check(auto12 == 5000, "12 GB autoCacheMb reserve: " + auto12);
        int auto12Full = EngineSetup.autoCacheMb(8000, 11085, true, false);
        check(auto12Full == 5458, "12 GB autoCacheMb cap: " + auto12Full);

        // Twinplane pack discovery returns null when absent
        check(EngineSetup.resolveTwinplanePack(new java.io.File("/nonexistent_tf_dir"),
                new java.io.File("/nonexistent_tf_pack.bin")) == null, "missing pack must return null");

        // Heretic expert-only pack discovery: missing -> null, fallback -> fallback, alt -> alt, primary wins
        check(EngineSetup.resolveHereticExpertsPack(new java.io.File("/nonexistent_tf_dir"),
                new java.io.File("/nonexistent_tf_heretic.tshe")) == null, "missing heretic pack must return null");
        try {
            java.nio.file.Path tmp = java.nio.file.Files.createTempDirectory("tf_heretic_test");
            java.io.File dir = tmp.toFile();
            java.io.File fb = new java.io.File(dir, "fallback.tshe");
            java.nio.file.Files.write(fb.toPath(), new byte[]{1, 2, 3, 4});
            check(fb.equals(EngineSetup.resolveHereticExpertsPack(new java.io.File(dir, "empty"), fb)),
                    "fallback heretic pack should resolve");
            java.io.File alt = new java.io.File(dir, EngineSetup.HERETIC_EXPERTS_ALT_NAME);
            java.nio.file.Files.write(alt.toPath(), new byte[]{1, 2, 3, 4});
            check(alt.equals(EngineSetup.resolveHereticExpertsPack(dir, fb)),
                    "alt heretic pack in modelDir should beat fallback");
            java.io.File primary = new java.io.File(dir, EngineSetup.HERETIC_EXPERTS_PACK_NAME);
            java.nio.file.Files.write(primary.toPath(), new byte[]{1, 2, 3, 4});
            check(primary.equals(EngineSetup.resolveHereticExpertsPack(dir, fb)),
                    "primary heretic pack should beat alt");
            primary.delete();
            alt.delete();
            fb.delete();
            dir.delete();
        } catch (java.io.IOException e) {
            throw new AssertionError("temp dir failed", e);
        }

        // Pin % clamp 0..80
        check(EngineSetup.clampPinPct(-5) == 0, "pin min");
        check(EngineSetup.clampPinPct(50) == 50, "pin mid");
        check(EngineSetup.clampPinPct(95) == 80, "pin max");

        // Top-6 with the top-8 denominator: off leaves the engine at its default top-8
        check(EngineSetup.topkEnv(false) == null, "top-8 sets no engine variables");
        String[] tk = EngineSetup.topkEnv(true);
        check(tk != null && "6".equals(tk[0]) && "8".equals(tk[1]), "top-6 sets TF_VK_TOPK=6 and TF_VK_TOPK_NORM_K=8");

        // Deterministic cache env (never reads live MemAvailable per turn -> prevents reload ping-pong)
        String[] cAuto4k = EngineSetup.cacheEnv(0, 0);
        check(cAuto4k[0] == null && cAuto4k[1] == null && "1".equals(cAuto4k[2]), "auto 4K cacheEnv");
        String[] cAuto32k = EngineSetup.cacheEnv(0, 616);
        check(cAuto32k[0] == null && "616".equals(cAuto32k[1]) && "1".equals(cAuto32k[2]), "auto 32K cacheEnv");
        String[] cManual = EngineSetup.cacheEnv(4096, 264);
        check("4096".equals(cManual[0]) && "264".equals(cManual[1]) && "1".equals(cManual[2]), "manual 16K cacheEnv");

        // Android onTrimMemory -> native trim depth mapping
        check(EngineBridge.trimDepthForLevel(0) == 0, "trim 0 -> 0");
        check(EngineBridge.trimDepthForLevel(android.content.ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN) == 1,
                "UI_HIDDEN -> tokenizer only");
        check(EngineBridge.trimDepthForLevel(android.content.ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL) == 2,
                "RUNNING_CRITICAL -> tokenizer + idle engine");
        check(EngineBridge.trimDepthForLevel(android.content.ComponentCallbacks2.TRIM_MEMORY_COMPLETE) == 2,
                "COMPLETE -> tokenizer + idle engine");

        // NPU skeleton resolution: nativeLibraryDir wins, else filesDir/npu, else null
        try {
            java.nio.file.Path tmp = java.nio.file.Files.createTempDirectory("tf_npu_test");
            java.io.File base = tmp.toFile();
            java.io.File nat = new java.io.File(base, "native");
            java.io.File files = new java.io.File(base, "files");
            java.io.File npuDir = new java.io.File(files, "npu");
            nat.mkdirs();
            npuDir.mkdirs();
            check(EngineSetup.resolveNpuLibDir(nat, files) == null, "empty dirs must return null");
            java.io.File fImp = new java.io.File(npuDir, EngineSetup.NPU_SKEL_NAME);
            java.nio.file.Files.write(fImp.toPath(), new byte[]{0x7f, 'E', 'L', 'F'});
            check(npuDir.equals(EngineSetup.resolveNpuLibDir(nat, files)), "imported npu dir should resolve");
            java.io.File fNat = new java.io.File(nat, EngineSetup.NPU_SKEL_NAME);
            java.nio.file.Files.write(fNat.toPath(), new byte[]{0x7f, 'E', 'L', 'F'});
            check(nat.equals(EngineSetup.resolveNpuLibDir(nat, files)), "nativeLibraryDir should win over files/npu");
            fNat.delete(); fImp.delete(); npuDir.delete(); files.delete(); nat.delete(); base.delete();
        } catch (java.io.IOException e) {
            throw new AssertionError("npu temp dir failed", e);
        }

        // Final ADSP_LIBRARY_PATH: packaged or off stays nativeLibraryDir + vendor; imported filesDir/npu leads
        java.io.File natLib = new java.io.File("/data/app/native");
        java.io.File filesNpu = new java.io.File("/data/user/files/npu");
        String nativeLibraryDir = natLib.getAbsolutePath();
        String unchanged = nativeLibraryDir + ";/vendor/lib/rfsa/dsp/sdk;/vendor/lib/rfsa/adsp";
        check(unchanged.equals(EngineSetup.adspLibraryPath(nativeLibraryDir, false, filesNpu)),
                "NPU off keeps nativeLibraryDir + vendor");
        check(unchanged.equals(EngineSetup.adspLibraryPath(nativeLibraryDir, true, natLib)),
                "packaged skeleton keeps nativeLibraryDir + vendor");
        check(unchanged.equals(EngineSetup.adspLibraryPath(nativeLibraryDir, true, null)),
                "null npuDir keeps nativeLibraryDir + vendor");
        String imported = EngineSetup.adspLibraryPath(nativeLibraryDir, true, filesNpu);
        String skel = filesNpu.getAbsolutePath();
        check(imported.startsWith(skel), "imported skeleton leads ADSP_LIBRARY_PATH: " + imported);
        check(imported.contains(nativeLibraryDir), "imported path keeps nativeLibraryDir: " + imported);
        check(imported.contains("/vendor/lib/rfsa/dsp/sdk") && imported.contains("/vendor/lib/rfsa/adsp"),
                "imported path keeps both vendor paths: " + imported);
        check(imported.indexOf(skel) < imported.indexOf(nativeLibraryDir),
                "filesDir/npu precedes nativeLibraryDir: " + imported);
    }
}
