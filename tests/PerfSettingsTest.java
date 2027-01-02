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

    public static void main(String[] args) throws Exception {
        testPerfStatsFormatting();
        testPaceController();
        testCoolModeAndReadPace();
        testLiveHeatAndReplyFooterPersistence();
        testCacheAndPinMath();
        testTwoBitIgnoredForTernaryPacks();
        testClockHoldWiring();
        testChatPrefsFileName();
        testMemoryCardReadout();
        System.out.println("PerfSettingsTest ok");
    }

    private static void testMemoryCardReadout() {
        long wantMb = EngineSetup.memWantMb(4096, 0); // 6958 MB -> 6.8 GB
        // 6920 MB also formats as 6.8 GB: must report enough memory, never "6.8 GB free ... Needs 6.8 GB free"
        check(EngineSetup.hasEnoughMemForFullSpeed(6920, wantMb), "6.8 GB rounded must satisfy 6.8 GB need");
        String metCard = EngineSetup.formatMemoryCard(6920, 11059, 4096, 0);
        check(metCard.contains("Enough memory for full speed") && !metCard.contains("close other apps"),
                "met card should say enough memory: " + metCard);

        // Clearly below need (6.0 GB < 6.8 GB): must show close-apps advice with distinct numbers
        check(!EngineSetup.hasEnoughMemForFullSpeed(6144, wantMb), "6.0 GB must be below 6.8 GB need");
        String lowCard = EngineSetup.formatMemoryCard(6144, 11059, 4096, 0);
        check(lowCard.contains("6.0 GB free") && lowCard.contains("6.8 GB free") && lowCard.contains("close other apps"),
                "low card should show clear deficit advice: " + lowCard);
    }

    /** The app sets the same variable the engine reads, and the switch is saved under its pref (off by default). */
    private static void testClockHoldWiring() throws Exception {
        String setup = readSource("app/src/main/java/com/thinkoff/tensorfold/EngineSetup.java");
        for (String v : new String[] {"TF_VK_CPU_KEEPALIVE", "TF_VK_CPU_KEEPALIVE_DUTY", "TF_VK_CPU_KEEPALIVE_PERIOD_US"}) {
            check((setup.contains("Os.setenv(\"" + v + "\"") || setup.contains("baselineSet(baselineTouched, \"" + v + "\""))
                    && (setup.contains("Os.unsetenv(\"" + v + "\")") || setup.contains("baselineUnset(baselineTouched, \"" + v + "\")")),
                    "EngineSetup.apply must set " + v + " when on and unset it when off");
        }
        String layer0 = readSource("engine/vulkan_m1/vk_layer0.c");
        check(layer0.contains("getenv(\"TF_VK_CPU_KEEPALIVE_DUTY\")") && layer0.contains("getenv(\"TF_VK_CPU_KEEPALIVE_PERIOD_US\")"),
                "engine must read the keepalive duty and period");
        check(setup.contains("getBoolean(PREF_CLOCK_HOLD, false)"), "clock hold must default to off");
        String sheet = readSource("app/src/main/java/com/thinkoff/tensorfold/SettingsSheet.java");
        check(sheet.contains("Faster replies (keeps one CPU core busy)"), "Settings must show the Faster replies switch");
        check(sheet.contains(".putBoolean(EngineSetup.PREF_CLOCK_HOLD, clockSw.isChecked())"), "Settings must save the switch");
        String engine = readSource("engine/vulkan_m1/vk_engine.zig");
        check(engine.contains("getenv(\"TF_VK_CPU_KEEPALIVE\")"), "engine must read TF_VK_CPU_KEEPALIVE");
        String chat = readSource("engine/vulkan_m1/vk_android_chat.zig");
        check(chat.contains("defer keepalive.end();"),
                "chat loop must stop the keepalive from a defer (error and cancel paths)");
        check(!chat.contains("perf.monotonicNowNs, perf.posixSleepNs"),
                "every decode pacer sleep must go through the keepalive so heat/pace sleeps stop the helper");
    }

    private static String readSource(String path) throws java.io.IOException {
        return new String(java.nio.file.Files.readAllBytes(java.nio.file.Paths.get(path)), java.nio.charset.StandardCharsets.UTF_8);
    }

    private static void testTwoBitIgnoredForTernaryPacks() throws Exception {
        java.io.File pack = java.io.File.createTempFile("experts_ts", ".bin");
        pack.deleteOnExit();
        check(!EngineSetup.effectiveTwoBit(false, true, pack), "2-bit must be ignored when a ternary pack is present");
        check(!EngineSetup.effectiveTwoBit(true, true, null), "2-bit must be ignored for One-Plane");
        check(EngineSetup.effectiveTwoBit(false, true, null), "2-bit still runs for a model folder with no pack");
        check(!EngineSetup.effectiveTwoBit(false, false, null), "4-bit stays 4-bit");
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

        // Faster replies (CPU clock keepalive): off leaves TF_VK_CPU_KEEPALIVE unset; on pins one busy thread to cpu3
        check(EngineSetup.clockHoldEnv(false, false) == null, "clock hold off sets no engine variable");
        String[] ka = EngineSetup.clockHoldEnv(true, false);
        check(ka != null && ka.length == 3 && "8".equals(ka[0]) && "90".equals(ka[1]) && "20000".equals(ka[2]),
                "clock hold on sets TF_VK_CPU_KEEPALIVE=8 (cpu3), _DUTY=90, _PERIOD_US=20000");
        check(EngineSetup.clockHoldEnv(true, true) == null, "Cool mode leaves TF_VK_CPU_KEEPALIVE unset");
        check(EngineSetup.clockHoldEnv(false, true) == null, "clock hold off in Cool mode sets no engine variable");
        check("decode_clock_hold".equals(EngineSetup.PREF_CLOCK_HOLD), "clock hold pref key is stable");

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

    private static void testCoolModeAndReadPace() {
        // EngineCaps.read_pace parsing
        check(!EngineCaps.DEFAULT.readPace, "default readPace false");
        check(EngineCaps.parse("{\"read_pace\":true}").readPace, "read_pace=true parsed");
        check(!EngineCaps.parse("{\"vision\":true}").readPace, "missing read_pace defaults false");

        // Cool mode with read_pace=true -> Fixed 10 tok/s + 400 ms read pace; still stops at CRITICAL
        Pace.Controller cool = new Pace.Controller(Pace.MODE_COOL, 20, true, true);
        Pace.Action aCool = cool.updateThermal(Pace.ThermalLevel.NONE, 0.2f);
        check(aCool.targetTps == 10f && aCool.readPaceMs == 400 && !aCool.stopTooHot,
                "cool mode: tps=" + aCool.targetTps + " rp=" + aCool.readPaceMs);
        Pace.Action aCoolCrit = cool.updateThermal(Pace.ThermalLevel.CRITICAL, 1.0f);
        check(aCoolCrit.stopTooHot, "cool mode must still pause at CRITICAL");

        // Cool mode with read_pace=false -> Fixed 10 tok/s + 0 ms read pace
        Pace.Controller coolNoRp = new Pace.Controller(Pace.MODE_COOL, 20, true, false);
        Pace.Action aNoRp = coolNoRp.updateThermal(Pace.ThermalLevel.NONE, 0.2f);
        check(aNoRp.targetTps == 10f && aNoRp.readPaceMs == 0, "cool mode without read_pace cap");

        // Auto mode reading pace ramp (calibrated from S26 measurements + API 35 headroom thresholds)
        Pace.Controller autoRp = new Pace.Controller(Pace.MODE_AUTO, 8, true, true);
        autoRp.observeStats(new PerfStats.Snapshot(65, 6400, 0, 0, 0, 0, 0, 0, 0f, 0f, 0f, 0, 0));
        check(autoRp.updateThermal(Pace.ThermalLevel.NONE, 0.40f).readPaceMs == 0, "NONE -> 0 ms");
        Pace.Action aLight = autoRp.updateThermal(Pace.ThermalLevel.NONE, 0.72f);
        check(aLight.targetTps == 0f && aLight.readPaceMs == Pace.AUTO_READ_PACE_LIGHT_MS, "headroom 0.72 -> LIGHT 150ms");
        Pace.Action aMod = autoRp.updateThermal(Pace.ThermalLevel.LIGHT, 0.86f);
        check(Math.abs(aMod.targetTps - 7.0f) < 0.05f && aMod.readPaceMs == Pace.AUTO_READ_PACE_MODERATE_MS,
                "headroom 0.86 -> MODERATE 70% + 400ms");
        Pace.Action aSev = autoRp.updateThermal(Pace.ThermalLevel.MODERATE, 0.93f);
        check(Math.abs(aSev.targetTps - 5.0f) < 0.05f && aSev.readPaceMs == Pace.AUTO_READ_PACE_SEVERE_MS,
                "headroom 0.93 -> SEVERE 50% + 800ms");

        // Custom API 35 headroom thresholds override defaults cleanly (including SEVERE == 1.0f per API 35 contract)
        Pace.Controller custom = new Pace.Controller(Pace.MODE_AUTO, 8, true, true, 0.60f, 0.75f, 1.0f);
        check(custom.updateThermal(Pace.ThermalLevel.NONE, 0.62f).readPaceMs == Pace.AUTO_READ_PACE_LIGHT_MS,
                "custom light threshold 0.60");
        check(custom.updateThermal(Pace.ThermalLevel.NONE, 0.78f).readPaceMs == Pace.AUTO_READ_PACE_MODERATE_MS,
                "custom moderate threshold 0.75");
        check(custom.effectiveLevel() == Pace.ThermalLevel.MODERATE
                && PerfStats.heatDotColor(custom.effectiveLevel()) == PerfStats.DOT_HOT,
                "dot color reflects custom API 35 threshold");
        check(custom.updateThermal(Pace.ThermalLevel.NONE, 1.0f).readPaceMs == Pace.AUTO_READ_PACE_SEVERE_MS,
                "API 35 SEVERE == 1.0f threshold accepted");

        // Mid-reply switch to Cool mode via setMode() updates both decode & read pace and enables CRITICAL stop
        Pace.Controller mid = new Pace.Controller(Pace.MODE_OFF, 20, true, true);
        check(mid.evaluate().targetTps == 0f && !mid.isCoolMode(), "starts in Off mode");
        Pace.Action switched = mid.setMode(Pace.MODE_COOL);
        check(mid.isCoolMode() && switched.targetTps == 10f && switched.readPaceMs == 400,
                "mid-reply setMode(COOL): tps=" + switched.targetTps + " rp=" + switched.readPaceMs);
        check(mid.updateThermal(Pace.ThermalLevel.CRITICAL, 1.0f).stopTooHot,
                "switched-to-Cool controller pauses on CRITICAL");
    }

    private static void testLiveHeatAndReplyFooterPersistence() throws Exception {
        // Colour dot mapping
        check(PerfStats.heatDotColor(Pace.ThermalLevel.NONE, 0.30f) == PerfStats.DOT_COOL, "green dot");
        check(PerfStats.heatDotColor(Pace.ThermalLevel.LIGHT, 0.50f) == PerfStats.DOT_WARM, "amber dot");
        check(PerfStats.heatDotColor(Pace.ThermalLevel.NONE, 0.86f) == PerfStats.DOT_HOT, "orange dot via headroom");
        check(PerfStats.heatDotColor(Pace.ThermalLevel.SEVERE, 0.95f) == PerfStats.DOT_CRITICAL, "red dot");

        // Live heat line: battery temp, skin temp, reading progress, headroom fallback, and level fallback
        PerfStats.Snapshot snap = new PerfStats.Snapshot(143, 10000, 0, 0, 0, 0, 0, 0, 0f, 0f, 0f, 0, 0);
        String liveTemp = PerfStats.formatLiveHeatLine(snap, 38.5f, false, 0.55f, Pace.ThermalLevel.NONE, true);
        check(liveTemp.contains("14.2 tok/s") && liveTemp.contains("38.5 °C") && liveTemp.contains("Cool"),
                "live heat line: " + liveTemp);
        String liveSkin = PerfStats.formatLiveHeatLine(snap, 39.8f, true, 0.60f, Pace.ThermalLevel.LIGHT, false);
        check(liveSkin.contains("39.8 °C skin"), "skin temp label: " + liveSkin);
        PerfStats.Snapshot readingSnap = new PerfStats.Snapshot(0, 0, 0, 0, 0, 0, 0, 0, 0f, 0f, 0f, 0, 0, 1024, 4096);
        String liveReading = PerfStats.formatLiveHeatLine(readingSnap, null, false, Float.NaN, Pace.ThermalLevel.MODERATE, true);
        check(liveReading.contains("reading 1024/4096") && liveReading.contains("moderate") && liveReading.contains("Cool"),
                "reading progress + level fallback: " + liveReading);
        String liveHr = PerfStats.formatLiveHeatLine(snap, null, false, 0.68f, Pace.ThermalLevel.LIGHT, false);
        check(liveHr.contains("14.2 tok/s") && liveHr.contains("thermal 68%") && !liveHr.contains("°C"),
                "headroom fallback: " + liveHr);

        // End-of-reply summary footer: both read + write sides (NPU & GPU), reused prefix (< 32 new tokens), and legacy write-only
        PerfStats.ReplyStats npuFull = new PerfStats.ReplyStats(4781, 64608, true, 812, 14.2, 41.2f);
        String fNpu = PerfStats.formatReplyFooter(npuFull);
        check("Read 4,781 tokens at 74 tok/s (NPU) · wrote 812 at 14.2 tok/s · peak 41 °C".equals(fNpu),
                "NPU read+write footer: " + fNpu);
        String stNpu = PerfStats.formatReplyStatus(npuFull);
        check("read 74 tok/s (NPU) · wrote 14.2 tok/s".equals(stNpu), "NPU status line: " + stNpu);

        PerfStats.ReplyStats gpuFull = new PerfStats.ReplyStats(1024, 46545, false, 1234, 14.2, null);
        String fGpu = PerfStats.formatReplyFooter(gpuFull);
        check("Read 1,024 tokens at 22 tok/s (GPU) · wrote 1,234 at 14.2 tok/s".equals(fGpu),
                "GPU read+write footer: " + fGpu);
        check("read 22 tok/s (GPU) · wrote 14.2 tok/s".equals(PerfStats.formatReplyStatus(gpuFull)),
                "GPU status line: " + PerfStats.formatReplyStatus(gpuFull));

        // Exact 32-token boundary includes read part; 31 tokens omits read part and says "reused"
        PerfStats.ReplyStats at32 = new PerfStats.ReplyStats(32, 500, false, 100, 12.0, null);
        check("Read 32 tokens at 64 tok/s (GPU) · wrote 100 at 12.0 tok/s".equals(PerfStats.formatReplyFooter(at32)),
                "32-token boundary footer: " + PerfStats.formatReplyFooter(at32));
        PerfStats.ReplyStats under32 = new PerfStats.ReplyStats(31, 400, true, 100, 12.0, null);
        check("Wrote 100 tokens at 12.0 tok/s · reused".equals(PerfStats.formatReplyFooter(under32)),
                "31-token reused footer: " + PerfStats.formatReplyFooter(under32));
        check("reused · wrote 12.0 tok/s".equals(PerfStats.formatReplyStatus(under32)),
                "reused status line: " + PerfStats.formatReplyStatus(under32));

        PerfStats.ReplyStats reusedWithPeak = new PerfStats.ReplyStats(0, 0, false, 812, 14.2, 41.2f);
        String fReusedPeak = PerfStats.formatReplyFooter(reusedWithPeak);
        check("Wrote 812 tokens at 14.2 tok/s · reused · peak 41 °C".equals(fReusedPeak),
                "reused footer with peak: " + fReusedPeak);
        PerfStats.ReplyStats reusedSingle = new PerfStats.ReplyStats(5, 80, true, 1, 0.0, 38.0f);
        check("Wrote 1 token · reused · peak 38 °C".equals(PerfStats.formatReplyFooter(reusedSingle)),
                "singular reused footer: " + PerfStats.formatReplyFooter(reusedSingle));
        check("reused · wrote 1 tok".equals(PerfStats.formatReplyStatus(reusedSingle)),
                "singular reused status: " + PerfStats.formatReplyStatus(reusedSingle));

        // Legacy write-only overload (no prefill info -> neither read part nor "reused")
        String f1 = PerfStats.formatReplyFooter(812, 14.2, 41.2f);
        check("Wrote 812 tokens at 14.2 tok/s · peak 41 °C".equals(f1), "footer with peak: " + f1);
        String fSingular = PerfStats.formatReplyFooter(1, 0.0, 38.0f);
        check("Wrote 1 token · peak 38 °C".equals(fSingular), "singular footer: " + fSingular);
        String f2 = PerfStats.formatReplyFooter(50, 12.0, null);
        check("Wrote 50 tokens at 12.0 tok/s".equals(f2), "footer without peak: " + f2);
        check("".equals(PerfStats.formatReplyFooter(0, 0.0, 40f)), "0 tokens -> empty footer");
        check("wrote 14.2 tok/s".equals(PerfStats.formatReplyStatus(new PerfStats.ReplyStats(-1, 0, false, 812, 14.2, null))),
                "unknown-prefill status line");

        // ChatStore round-trip persistence of structured read+write metrics ("perf") and legacy "footer"
        java.io.File dir = java.nio.file.Files.createTempDirectory("tf-heat-footer").toFile();
        try {
            String id = ChatStore.newId();
            org.json.JSONArray bubbles = new org.json.JSONArray()
                    .put(new org.json.JSONObject().put("role", "user").put("text", "Hi"))
                    .put(new org.json.JSONObject().put("role", "assistant").put("text", "First")
                            .put("perf", npuFull.toJson()))
                    .put(new org.json.JSONObject().put("role", "assistant").put("text", "Second")
                            .put("perf", reusedWithPeak.toJson()))
                    .put(new org.json.JSONObject().put("role", "assistant").put("text", "Legacy")
                            .put("footer", f1));
            ChatStore.save(dir, id, new org.json.JSONArray(), bubbles, false, null, "off");
            org.json.JSONObject loaded = ChatStore.load(dir, id);
            check(loaded != null, "loaded chat non-null");
            org.json.JSONObject b1 = loaded.getJSONArray("bubbles").getJSONObject(1);
            org.json.JSONObject b1Perf = b1.optJSONObject("perf");
            check(b1Perf != null && b1Perf.optInt("prefillTokens") == 4781
                    && b1Perf.optInt("prefillMs") == 64608 && b1Perf.optBoolean("prefillNpu")
                    && b1Perf.optInt("generatedTokens") == 812,
                    "read+write metrics persisted in perf JSON: " + b1Perf);
            check(fNpu.equals(PerfStats.bubbleFooter(b1)),
                    "reloaded NPU footer reconstructed from perf JSON: " + PerfStats.bubbleFooter(b1));
            org.json.JSONObject b2 = loaded.getJSONArray("bubbles").getJSONObject(2);
            check(fReusedPeak.equals(PerfStats.bubbleFooter(b2)),
                    "reloaded reused footer reconstructed from perf JSON: " + PerfStats.bubbleFooter(b2));
            org.json.JSONObject b3 = loaded.getJSONArray("bubbles").getJSONObject(3);
            check(f1.equals(PerfStats.bubbleFooter(b3)),
                    "legacy footer fallback preserved: " + PerfStats.bubbleFooter(b3));
        } finally {
            deleteRecursively(dir);
        }
    }

    private static void deleteRecursively(java.io.File f) {
        if (f == null || !f.exists()) return;
        java.io.File[] kids = f.listFiles();
        if (kids != null) for (java.io.File k : kids) deleteRecursively(k);
        f.delete();
    }

    /** EngineSetup must read the file ChatActivity.getPreferences(0) writes, under any app id. */
    private static void testChatPrefsFileName() throws Exception {
        check(EngineSetup.chatPrefsName("io.hilather.tritspeed").equals("com.thinkoff.tensorfold.ChatActivity"),
                "fork app id: full class name, got " + EngineSetup.chatPrefsName("io.hilather.tritspeed"));
        check(EngineSetup.chatPrefsName("com.thinkoff.tensorfold").equals("ChatActivity"), "original app id: short name");
        check(EngineSetup.chatPrefsName("com.thinkoff.tensor").equals("com.thinkoff.tensorfold.ChatActivity"),
                "a package that only shares a prefix is not stripped");
        String setup = readSource("app/src/main/java/com/thinkoff/tensorfold/EngineSetup.java");
        check(!setup.contains("getSharedPreferences(\"ChatActivity\""), "no fixed ChatActivity prefs file");
        String sheet = readSource("app/src/main/java/com/thinkoff/tensorfold/SettingsSheet.java");
        check(sheet.contains("activity.getPreferences(0)"), "Settings saves through the activity's preferences");
    }
}
