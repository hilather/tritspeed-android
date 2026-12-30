package com.thinkoff.tensorfold;

import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.os.BatteryManager;
import android.os.Build;
import android.os.Handler;
import android.os.HardwarePropertiesManager;
import android.os.Looper;
import android.os.PowerManager;
import android.os.SystemClock;

import java.util.Map;

/**
 * Section 5a & Item 8: Thermal-aware decode + prompt-reading pace control and Cool mode.
 *
 * Calibrated from Galaxy S26 measured thermal behavior (neon-android-twinplane-30tps-report-2026-12-20.md:
 * pace=12 flat at 38.5 °C bat / 39.8 °C skin with Status LIGHT max and zero cliff; thermal throttling
 * begins at MODERATE / headroom >= 0.85, SEVERE >= 0.92) and Android 15+ (API 35+)
 * {@code PowerManager.getThermalHeadroomThresholds()} when available.
 *
 * Pure-Java {@link Controller} holds the decision engine and is fully JVM-testable.
 */
final class Pace {
    private Pace() {}

    static final String MODE_OFF = "off";
    static final String MODE_AUTO = "auto";
    static final String MODE_FIXED = "fixed";
    static final String MODE_COOL = "cool";
    static final String DEFAULT_MODE = MODE_AUTO;

    static final int MIN_FIXED_TPS = 4;
    static final int MAX_FIXED_TPS = 30;
    static final int DEFAULT_FIXED_TPS = 8;

    static final int COOL_DECODE_TPS = EngineSetup.COOL_FIXED_TPS;     // 10 tok/s
    static final int COOL_READ_PACE_MS = EngineSetup.COOL_READ_PACE_MS; // 400 ms between reading chunks

    static final float HEADROOM_LIGHT_THRESHOLD = 0.70f;
    static final float HEADROOM_MODERATE_THRESHOLD = 0.85f;
    static final float HEADROOM_SEVERE_THRESHOLD = 0.92f;
    static final float MIN_AUTO_CAP_TPS = 2.0f;

    static final int AUTO_READ_PACE_LIGHT_MS = 150;
    static final int AUTO_READ_PACE_MODERATE_MS = 400;
    static final int AUTO_READ_PACE_SEVERE_MS = 800;

    private static final long HEADROOM_MIN_POLL_MS = 1500L;

    static final String PAUSED_TOO_HOT = "Paused: the phone is too hot";

    private static volatile boolean skinTempDenied = false;
    private static volatile float[] cachedHeadroomThresholds;

    enum ThermalLevel {
        NONE,
        LIGHT,
        MODERATE,
        SEVERE,
        CRITICAL;

        static ThermalLevel fromAndroidStatus(int status) {
            if (status >= PowerManager.THERMAL_STATUS_CRITICAL) return CRITICAL;
            if (status >= PowerManager.THERMAL_STATUS_SEVERE) return SEVERE;
            if (status >= PowerManager.THERMAL_STATUS_MODERATE) return MODERATE;
            if (status >= PowerManager.THERMAL_STATUS_LIGHT) return LIGHT;
            return NONE;
        }
    }

    static final class Action {
        final float targetTps;       // 0 = uncapped
        final int readPaceMs;        // 0 = uncapped, >0 = ms pause between prefill chunks
        final boolean stopTooHot;    // true at CRITICAL in Auto or Cool mode

        Action(float targetTps, boolean stopTooHot) {
            this(targetTps, 0, stopTooHot);
        }

        Action(float targetTps, int readPaceMs, boolean stopTooHot) {
            this.targetTps = targetTps;
            this.readPaceMs = Math.max(0, readPaceMs);
            this.stopTooHot = stopTooHot;
        }
    }

    static final class ThermalReading {
        final Float tempC;          // skin temp if readable, else battery temp, else null (never fabricated)
        final boolean isSkinTemp;
        final float headroom;       // 0..1+ (NaN if unavailable)
        final ThermalLevel level;

        ThermalReading(Float tempC, boolean isSkinTemp, float headroom, ThermalLevel level) {
            this.tempC = tempC;
            this.isSkinTemp = isSkinTemp;
            this.headroom = headroom;
            this.level = level == null ? ThermalLevel.NONE : level;
        }
    }

    static String normalizeMode(String m) {
        if (MODE_OFF.equals(m) || MODE_FIXED.equals(m) || MODE_AUTO.equals(m) || MODE_COOL.equals(m)) return m;
        return DEFAULT_MODE;
    }

    static int clampFixedTps(int tps) {
        return Math.max(MIN_FIXED_TPS, Math.min(MAX_FIXED_TPS, tps));
    }

    /**
     * Pure-Java pacing decision engine.
     *  - Off: decode 0 (uncapped), read pace 0.
     *  - Fixed: decode fixedTps (4..30), read pace 0.
     *  - Cool: decode Fixed 10 tok/s, read pace 400 ms (when readPaceAvailable), pause at CRITICAL.
     *  - Auto: decode uncapped through LIGHT, 70% at MODERATE, 50% at SEVERE, pause at CRITICAL;
     *          reading pace ramps gently with headroom/thermal status:
     *          NONE -> 0 ms, LIGHT (or headroom >= lightThresh) -> 150 ms,
     *          MODERATE (or headroom >= modThresh) -> 400 ms, SEVERE (or headroom >= sevThresh) -> 800 ms.
     */
    static final class Controller {
        private String mode;
        private final int fixedTps;
        private final boolean thermalAvailable;
        private final boolean readPaceAvailable;
        private final float lightHeadroom;
        private final float moderateHeadroom;
        private final float severeHeadroom;

        private float baselineTps = 0f;
        private boolean baselineLocked = false;
        private ThermalLevel thermal = ThermalLevel.NONE;
        private float headroom = Float.NaN;

        Controller(String mode, int fixedTps, boolean thermalAvailable) {
            this(mode, fixedTps, thermalAvailable, false,
                    HEADROOM_LIGHT_THRESHOLD, HEADROOM_MODERATE_THRESHOLD, HEADROOM_SEVERE_THRESHOLD);
        }

        Controller(String mode, int fixedTps, boolean thermalAvailable, boolean readPaceAvailable) {
            this(mode, fixedTps, thermalAvailable, readPaceAvailable,
                    HEADROOM_LIGHT_THRESHOLD, HEADROOM_MODERATE_THRESHOLD, HEADROOM_SEVERE_THRESHOLD);
        }

        Controller(String mode, int fixedTps, boolean thermalAvailable, boolean readPaceAvailable,
                   float lightHeadroom, float moderateHeadroom, float severeHeadroom) {
            this.mode = normalizeMode(mode);
            this.fixedTps = clampFixedTps(fixedTps);
            this.thermalAvailable = thermalAvailable;
            this.readPaceAvailable = readPaceAvailable;
            this.lightHeadroom = clampThresh(lightHeadroom, HEADROOM_LIGHT_THRESHOLD, 0.90f);
            this.moderateHeadroom = Math.max(this.lightHeadroom + 0.05f,
                    clampThresh(moderateHeadroom, HEADROOM_MODERATE_THRESHOLD, 0.96f));
            // Android 15's getThermalHeadroomThresholds() defines SEVERE == 1.0f; allow up to 1.0f.
            this.severeHeadroom = Math.max(this.moderateHeadroom + 0.03f,
                    clampThresh(severeHeadroom, HEADROOM_SEVERE_THRESHOLD, 1.0f));
        }

        private static float clampThresh(float v, float fallback, float maxAllowed) {
            return (Float.isFinite(v) && v >= 0.40f && v <= maxAllowed) ? v : fallback;
        }

        /** Switches pacing mode mid-reply cleanly (e.g. toggling Cool mode on during generation). */
        synchronized Action setMode(String newMode) {
            this.mode = normalizeMode(newMode);
            return evaluate();
        }

        synchronized boolean isCoolMode() {
            return MODE_COOL.equals(mode);
        }

        /** Updates the baseline rate from live stats; locks once >= 64 tokens are generated. */
        synchronized void observeStats(PerfStats.Snapshot stats) {
            if (stats == null || baselineLocked) return;
            double tps = stats.decodeTps();
            if (tps > 0.0) {
                baselineTps = (float) tps;
                if (stats.generated >= 64) {
                    baselineLocked = true;
                }
            }
        }

        synchronized float baselineTps() {
            return baselineTps;
        }

        synchronized Action updateThermal(ThermalLevel level, float headroom10s) {
            this.thermal = level == null ? ThermalLevel.NONE : level;
            this.headroom = headroom10s;
            return evaluate();
        }

        synchronized ThermalLevel effectiveLevel() {
            if (!thermalAvailable) return ThermalLevel.NONE;
            ThermalLevel eff = thermal;
            if (Float.isFinite(headroom)) {
                if (headroom >= severeHeadroom && eff.ordinal() < ThermalLevel.SEVERE.ordinal()) {
                    eff = ThermalLevel.SEVERE;
                } else if (headroom >= moderateHeadroom && eff.ordinal() < ThermalLevel.MODERATE.ordinal()) {
                    eff = ThermalLevel.MODERATE;
                } else if (headroom >= lightHeadroom && eff.ordinal() < ThermalLevel.LIGHT.ordinal()) {
                    eff = ThermalLevel.LIGHT;
                }
            }
            return eff;
        }

        synchronized Action evaluate() {
            if (MODE_OFF.equals(mode)) return new Action(0f, 0, false);
            if (MODE_FIXED.equals(mode)) return new Action(fixedTps, 0, false);
            if (MODE_COOL.equals(mode)) {
                if (thermalAvailable && effectiveLevel() == ThermalLevel.CRITICAL) {
                    return new Action(0f, 0, true);
                }
                int rp = readPaceAvailable ? COOL_READ_PACE_MS : 0;
                return new Action(COOL_DECODE_TPS, rp, false);
            }
            // Auto mode
            if (!thermalAvailable) return new Action(0f, 0, false);
            ThermalLevel eff = effectiveLevel();
            if (eff == ThermalLevel.CRITICAL) {
                return new Action(0f, 0, true);
            }
            if (eff == ThermalLevel.SEVERE) {
                float base = baselineTps > 0f ? baselineTps : DEFAULT_FIXED_TPS;
                int rp = readPaceAvailable ? AUTO_READ_PACE_SEVERE_MS : 0;
                return new Action(Math.max(MIN_AUTO_CAP_TPS, base * 0.50f), rp, false);
            }
            if (eff == ThermalLevel.MODERATE) {
                float base = baselineTps > 0f ? baselineTps : DEFAULT_FIXED_TPS;
                int rp = readPaceAvailable ? AUTO_READ_PACE_MODERATE_MS : 0;
                return new Action(Math.max(MIN_AUTO_CAP_TPS, base * 0.70f), rp, false);
            }
            if (eff == ThermalLevel.LIGHT) {
                int rp = readPaceAvailable ? AUTO_READ_PACE_LIGHT_MS : 0;
                return new Action(0f, rp, false);
            }
            return new Action(0f, 0, false);
        }
    }

    /**
     * Reads skin temperature via {@link HardwarePropertiesManager} if the ROM permits it,
     * otherwise falls back cleanly to battery temperature (never fabricating a skin number).
     */
    static ThermalReading readThermal(Context c) {
        return readThermal(c, currentThermalHeadroom(c), currentThermalLevel(c));
    }

    private static ThermalReading readThermal(Context c, float headroom, ThermalLevel level) {
        Float skin = trySkinTempC(c);
        Float temp = skin != null ? skin : batteryTempC(c);
        boolean isSkin = (skin != null);
        return new ThermalReading(temp, isSkin, headroom, level);
    }

    private static Float trySkinTempC(Context c) {
        if (skinTempDenied) return null;
        try {
            HardwarePropertiesManager hpm = (HardwarePropertiesManager)
                    c.getApplicationContext().getSystemService(Context.HARDWARE_PROPERTIES_SERVICE);
            if (hpm == null) return null;
            float[] temps = hpm.getDeviceTemperatures(
                    HardwarePropertiesManager.DEVICE_TEMPERATURE_SKIN,
                    HardwarePropertiesManager.TEMPERATURE_CURRENT);
            if (temps != null) {
                Float maxValid = null;
                for (float t : temps) {
                    if (Float.isFinite(t) && t > -40f && t < 120f
                            && t != HardwarePropertiesManager.UNDEFINED_TEMPERATURE) {
                        if (maxValid == null || t > maxValid) maxValid = t;
                    }
                }
                return maxValid;
            }
        } catch (SecurityException se) {
            // Non-system apps receive SecurityException on Android 10+; cache so we don't repeat Binder IPC every 2 s.
            skinTempDenied = true;
        } catch (Throwable ignored) {}
        return null;
    }

    /**
     * Queries API 35+ {@code PowerManager.getThermalHeadroomThresholds()} once per process for
     * device-calibrated LIGHT / MODERATE / SEVERE headroom thresholds, falling back to S26 defaults.
     */
    static float[] queryHeadroomThresholds(Context c) {
        float[] cached = cachedHeadroomThresholds;
        if (cached != null) return cached;
        float[] res = {HEADROOM_LIGHT_THRESHOLD, HEADROOM_MODERATE_THRESHOLD, HEADROOM_SEVERE_THRESHOLD};
        if (Build.VERSION.SDK_INT >= 35) {
            try {
                PowerManager pm = (PowerManager) c.getApplicationContext().getSystemService(Context.POWER_SERVICE);
                if (pm != null) {
                    @SuppressWarnings("unchecked")
                    Map<Integer, Float> map = (Map<Integer, Float>) PowerManager.class
                            .getMethod("getThermalHeadroomThresholds").invoke(pm);
                    if (map != null) {
                        Float l = map.get(PowerManager.THERMAL_STATUS_LIGHT);
                        Float m = map.get(PowerManager.THERMAL_STATUS_MODERATE);
                        Float s = map.get(PowerManager.THERMAL_STATUS_SEVERE);
                        if (l != null && Float.isFinite(l) && l >= 0.40f && l <= 0.90f) res[0] = l;
                        if (m != null && Float.isFinite(m) && m >= 0.50f && m <= 0.96f) res[1] = m;
                        if (s != null && Float.isFinite(s) && s >= 0.60f && s <= 1.0f) res[2] = s;
                    }
                }
            } catch (Throwable ignored) {}
        }
        cachedHeadroomThresholds = res;
        return res;
    }

    /** Reads battery temperature in Celsius from the sticky BATTERY_CHANGED broadcast, or null if unavailable. */
    static Float batteryTempC(Context c) {
        try {
            Intent i = c.getApplicationContext().registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
            if (i == null) return null;
            int tenths = i.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Integer.MIN_VALUE);
            if (tenths == Integer.MIN_VALUE || tenths < -400 || tenths > 1200) return null;
            return tenths / 10.0f;
        } catch (Exception ignored) {
            return null;
        }
    }

    static boolean isThermalAvailable(Context c) {
        if (Build.VERSION.SDK_INT < 29) return false;
        PowerManager pm = (PowerManager) c.getSystemService(Context.POWER_SERVICE);
        return pm != null;
    }

    static ThermalLevel currentThermalLevel(Context c) {
        if (Build.VERSION.SDK_INT < 29) return ThermalLevel.NONE;
        PowerManager pm = (PowerManager) c.getSystemService(Context.POWER_SERVICE);
        if (pm == null) return ThermalLevel.NONE;
        try {
            return ThermalLevel.fromAndroidStatus(pm.getCurrentThermalStatus());
        } catch (Exception ignored) {
            return ThermalLevel.NONE;
        }
    }

    static float currentThermalHeadroom(Context c) {
        if (Build.VERSION.SDK_INT < 30) return Float.NaN;
        PowerManager pm = (PowerManager) c.getSystemService(Context.POWER_SERVICE);
        if (pm == null) return Float.NaN;
        try {
            return pm.getThermalHeadroom(10);
        } catch (Exception ignored) {
            return Float.NaN;
        }
    }

    static String currentThermalLabel(Context c) {
        if (!isThermalAvailable(c)) return null;
        return currentThermalLevel(c).name();
    }

    /**
     * Per-reply thermal & pace monitor:
     *  - Registers PowerManager.OnThermalStatusChangedListener on API 29+
     *  - Polls getThermalHeadroom(10) (rate-limit-safe >= 1.5 s) and skin/battery temperature every 2 s
     *  - Calls EngineBridge.setPace() and (when readPaceAvailable) EngineBridge.setReadPace()
     *  - Supports safe mid-reply Cool mode switch without poller overwrite races
     *  - Tracks peak temperature across the entire reply (including final sample on stop())
     */
    static final class Monitor {
        private final Context app;
        private final Controller controller;
        private final boolean readPaceAvailable;
        private final Runnable onTooHot;
        private final Handler handler = new Handler(Looper.getMainLooper());
        private PowerManager.OnThermalStatusChangedListener listener;
        private volatile boolean running;
        private boolean stoppedForHeat;
        private float lastAppliedPace = -1f;
        private int lastAppliedReadPaceMs = -1;
        private Float peakTempC = null;
        private float lastFiniteHeadroom = Float.NaN;
        private long lastHeadroomPollMs = 0L;
        private ThermalReading latestReading = new ThermalReading(null, false, Float.NaN, ThermalLevel.NONE);

        private final Runnable headroomPoller = this::tickPoller;

        Monitor(Context c, String mode, int fixedTps, Runnable onTooHot) {
            this(c, mode, fixedTps, false, onTooHot);
        }

        Monitor(Context c, String mode, int fixedTps, boolean readPaceAvailable, Runnable onTooHot) {
            this.app = c.getApplicationContext();
            this.readPaceAvailable = readPaceAvailable;
            float[] thresh = queryHeadroomThresholds(app);
            this.controller = new Controller(mode, fixedTps, isThermalAvailable(app), readPaceAvailable,
                    thresh[0], thresh[1], thresh[2]);
            this.onTooHot = onTooHot;
        }

        synchronized void start() {
            if (running) return;
            running = true;
            stoppedForHeat = false;
            lastAppliedPace = -1f;
            lastAppliedReadPaceMs = -1;
            peakTempC = null;
            lastFiniteHeadroom = Float.NaN;
            lastHeadroomPollMs = 0L;
            // Poll once BEFORE registering the thermal status listener so we don't hit Android's 1 s
            // getThermalHeadroom() rate limiter and clobber headroom with NaN.
            pollNow();
            if (Build.VERSION.SDK_INT >= 29) {
                PowerManager pm = (PowerManager) app.getSystemService(Context.POWER_SERVICE);
                if (pm != null) {
                    listener = status -> pollWithLevel(ThermalLevel.fromAndroidStatus(status));
                    try {
                        pm.addThermalStatusListener(listener);
                    } catch (Exception ignored) {
                        listener = null;
                    }
                }
            }
            handler.postDelayed(headroomPoller, 2000);
        }

        private synchronized void tickPoller() {
            if (!running) return;
            pollNow();
            if (running) handler.postDelayed(headroomPoller, 2000);
        }

        /** Safely switches this active reply monitor into Cool mode without racing with the 2 s poller. */
        synchronized void switchToCoolMode() {
            if (!running) return;
            apply(controller.setMode(MODE_COOL));
        }

        synchronized boolean isCoolMode() {
            return controller.isCoolMode();
        }

        synchronized ThermalLevel effectiveLevel() {
            return controller.effectiveLevel();
        }

        synchronized void observeStats(PerfStats.Snapshot stats) {
            if (!running) return;
            controller.observeStats(stats);
            apply(controller.evaluate());
        }

        synchronized boolean wasStoppedForHeat() {
            return stoppedForHeat;
        }

        synchronized Float peakTempC() {
            return peakTempC;
        }

        synchronized ThermalReading latestReading() {
            return latestReading;
        }

        private float readHeadroomRateSafe() {
            long now = SystemClock.elapsedRealtime();
            if (lastHeadroomPollMs != 0L && (now - lastHeadroomPollMs) < HEADROOM_MIN_POLL_MS) {
                return lastFiniteHeadroom;
            }
            lastHeadroomPollMs = now;
            float hr = currentThermalHeadroom(app);
            if (Float.isFinite(hr)) {
                lastFiniteHeadroom = hr;
                return hr;
            }
            // Do not clobber a recent valid headroom with a rate-limited NaN.
            return lastFiniteHeadroom;
        }

        private synchronized void pollNow() {
            if (!running) return;
            float hr = readHeadroomRateSafe();
            ThermalLevel lvl = currentThermalLevel(app);
            ThermalReading r = readThermal(app, hr, lvl);
            recordReading(r);
            apply(controller.updateThermal(r.level, r.headroom));
        }

        private synchronized void pollWithLevel(ThermalLevel level) {
            if (!running) return;
            float hr = readHeadroomRateSafe();
            ThermalReading r = readThermal(app, hr, level);
            recordReading(r);
            apply(controller.updateThermal(level, r.headroom));
        }

        private void recordReading(ThermalReading r) {
            latestReading = r;
            if (r.tempC != null && Float.isFinite(r.tempC)) {
                if (peakTempC == null || r.tempC > peakTempC) {
                    peakTempC = r.tempC;
                }
                EngineBridge.setTempC(r.tempC);
            }
        }

        private synchronized void apply(Action act) {
            if (!running) return;
            if (act.stopTooHot) {
                if (!stoppedForHeat) {
                    stoppedForHeat = true;
                    EngineBridge.setPace(0f);
                    if (readPaceAvailable) EngineBridge.setReadPace(0);
                    EngineBridge.stop();
                    if (onTooHot != null) handler.post(onTooHot);
                }
                return;
            }
            if (Math.abs(act.targetTps - lastAppliedPace) > 0.05f) {
                lastAppliedPace = act.targetTps;
                EngineBridge.setPace(act.targetTps);
            }
            if (readPaceAvailable && act.readPaceMs != lastAppliedReadPaceMs) {
                lastAppliedReadPaceMs = act.readPaceMs;
                EngineBridge.setReadPace(act.readPaceMs);
            }
        }

        synchronized void stop() {
            if (running) {
                // Take one final temperature sample so short (<2 s) or finishing replies capture peak heat.
                recordReading(readThermal(app, lastFiniteHeadroom, currentThermalLevel(app)));
            }
            running = false;
            handler.removeCallbacks(headroomPoller);
            if (Build.VERSION.SDK_INT >= 29 && listener != null) {
                PowerManager pm = (PowerManager) app.getSystemService(Context.POWER_SERVICE);
                if (pm != null) {
                    try { pm.removeThermalStatusListener(listener); } catch (Exception ignored) {}
                }
                listener = null;
            }
            EngineBridge.setPace(0f);
            if (readPaceAvailable) EngineBridge.setReadPace(0);
            EngineBridge.setTempC(Float.NaN);
        }
    }
}
