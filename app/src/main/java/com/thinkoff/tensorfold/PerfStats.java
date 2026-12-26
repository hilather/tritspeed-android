package com.thinkoff.tensorfold;

import org.json.JSONException;
import org.json.JSONObject;

import java.util.Locale;

/**
 * Pure-Java formatter and data model for Section 5b live speed & cache readout.
 * Never shows guessed values: omits any metric the phone/engine did not report.
 */
final class PerfStats {
    private PerfStats() {}

    static final class Snapshot {
        static final Snapshot EMPTY = new Snapshot(0, 0, 0, 0, 0, 0, 0, 0, 0f, 0f, 0f, 0, 0, 0, 0, false, false);

        final int generated;
        final int decodeMs;
        final int prefillTokens;
        final int prefillMs;
        final int mtpAccepted;
        final int mtpDrafted;
        final long cacheHits;
        final long cacheMisses;
        final float first256Tps;
        final float last256Tps;
        final float paceTps;
        final int pinnedSlots;
        final int cacheSlots;
        final int promptTokensDone;
        final int promptTokensTotal;
        final boolean prefillNpu;
        final boolean reserveForced;

        Snapshot(int generated, int decodeMs, int prefillTokens, int prefillMs,
                 int mtpAccepted, int mtpDrafted, long cacheHits, long cacheMisses,
                 float first256Tps, float last256Tps, float paceTps,
                 int pinnedSlots, int cacheSlots) {
            this(generated, decodeMs, prefillTokens, prefillMs, mtpAccepted, mtpDrafted,
                    cacheHits, cacheMisses, first256Tps, last256Tps, paceTps,
                    pinnedSlots, cacheSlots, 0, 0, false, false);
        }

        Snapshot(int generated, int decodeMs, int prefillTokens, int prefillMs,
                 int mtpAccepted, int mtpDrafted, long cacheHits, long cacheMisses,
                 float first256Tps, float last256Tps, float paceTps,
                 int pinnedSlots, int cacheSlots, int promptTokensDone, int promptTokensTotal) {
            this(generated, decodeMs, prefillTokens, prefillMs, mtpAccepted, mtpDrafted,
                    cacheHits, cacheMisses, first256Tps, last256Tps, paceTps,
                    pinnedSlots, cacheSlots, promptTokensDone, promptTokensTotal, false, false);
        }

        Snapshot(int generated, int decodeMs, int prefillTokens, int prefillMs,
                 int mtpAccepted, int mtpDrafted, long cacheHits, long cacheMisses,
                 float first256Tps, float last256Tps, float paceTps,
                 int pinnedSlots, int cacheSlots, int promptTokensDone, int promptTokensTotal,
                 boolean prefillNpu) {
            this(generated, decodeMs, prefillTokens, prefillMs, mtpAccepted, mtpDrafted,
                    cacheHits, cacheMisses, first256Tps, last256Tps, paceTps,
                    pinnedSlots, cacheSlots, promptTokensDone, promptTokensTotal, prefillNpu, false);
        }

        Snapshot(int generated, int decodeMs, int prefillTokens, int prefillMs,
                 int mtpAccepted, int mtpDrafted, long cacheHits, long cacheMisses,
                 float first256Tps, float last256Tps, float paceTps,
                 int pinnedSlots, int cacheSlots, int promptTokensDone, int promptTokensTotal,
                 boolean prefillNpu, boolean reserveForced) {
            this.generated = generated;
            this.decodeMs = decodeMs;
            this.prefillTokens = prefillTokens;
            this.prefillMs = prefillMs;
            this.mtpAccepted = mtpAccepted;
            this.mtpDrafted = mtpDrafted;
            this.cacheHits = cacheHits;
            this.cacheMisses = cacheMisses;
            this.first256Tps = first256Tps;
            this.last256Tps = last256Tps;
            this.paceTps = paceTps;
            this.pinnedSlots = pinnedSlots;
            this.cacheSlots = cacheSlots;
            this.promptTokensDone = Math.max(0, promptTokensDone);
            this.promptTokensTotal = Math.max(0, promptTokensTotal);
            this.prefillNpu = prefillNpu;
            this.reserveForced = reserveForced;
        }

        static Snapshot fromRaw(long[] v) {
            if (v == null || v.length < 13) return EMPTY;
            int pDone = v.length >= 15 ? (int) v[13] : 0;
            int pTotal = v.length >= 15 ? (int) v[14] : 0;
            boolean pNpu = v.length >= 16 && v[15] != 0;
            boolean resForced = v.length >= 17 && v[16] != 0;
            return new Snapshot(
                    (int) v[0], (int) v[1], (int) v[2], (int) v[3],
                    (int) v[4], (int) v[5], v[6], v[7],
                    v[8] / 1000.0f, v[9] / 1000.0f, v[10] / 1000.0f,
                    (int) v[11], (int) v[12], pDone, pTotal, pNpu, resForced);
        }

        double decodeTps() {
            if (generated <= 1 || decodeMs <= 0) return 0.0;
            return (generated - 1) * 1000.0 / decodeMs;
        }

        double prefillTps() {
            if (prefillTokens <= 0 || prefillMs <= 0) return 0.0;
            return prefillTokens * 1000.0 / prefillMs;
        }

        /** Returns -1 when no drafts were made. */
        int draftPct() {
            if (mtpDrafted <= 0) return -1;
            return (int) Math.round(100.0 * mtpAccepted / mtpDrafted);
        }

        /** Returns -1 when no cache lookups occurred. */
        int cacheHitPct() {
            long total = cacheHits + cacheMisses;
            if (total <= 0) return -1;
            return (int) Math.round(100.0 * cacheHits / total);
        }
    }

    /**
     * Formats the thin readout line shown under the status line, e.g.:
     * {@code 11.2 tok/s · draft 71% · cache 88% · prompt 17 tok/s · 38.5°C MODERATE}
     */
    static String formatReadout(Snapshot s, Float batteryTempC, String thermalLabel,
                                boolean thermalAvailable, boolean pinningRequested) {
        if (s == null) s = Snapshot.EMPTY;
        StringBuilder sb = new StringBuilder();

        double decTps = s.decodeTps();
        if (decTps > 0.0) {
            appendPart(sb, String.format(Locale.US, "%.1f tok/s", decTps));
        } else if (s.generated > 0) {
            appendPart(sb, s.generated + " tok");
        }

        if (s.paceTps > 0f) {
            appendPart(sb, String.format(Locale.US, "cap %.1f", s.paceTps));
        }

        int draft = s.draftPct();
        appendPart(sb, draft >= 0 ? ("draft " + draft + "%") : "draft off");

        int cache = s.cacheHitPct();
        if (cache >= 0) {
            appendPart(sb, "cache " + cache + "%");
        }

        if (pinningRequested) {
            if (s.pinnedSlots > 0) {
                appendPart(sb, "pin " + s.pinnedSlots + "/" + s.cacheSlots);
            } else {
                appendPart(sb, "pin warming up");
            }
        }

        double pfTps = s.prefillTps();
        if (pfTps > 0.0) {
            appendPart(sb, String.format(Locale.US, "prompt %.0f tok/s (%s)", pfTps, s.prefillNpu ? "NPU" : "GPU"));
        }

        StringBuilder therm = new StringBuilder();
        if (batteryTempC != null && Float.isFinite(batteryTempC) && batteryTempC > -40f && batteryTempC < 120f) {
            therm.append(String.format(Locale.US, "%.1f°C", batteryTempC));
        }
        if (thermalAvailable && thermalLabel != null && !thermalLabel.isEmpty()) {
            if (therm.length() > 0) therm.append(' ');
            therm.append(thermalLabel);
        } else if (!thermalAvailable) {
            if (therm.length() > 0) therm.append(' ');
            therm.append("no thermal data");
        }
        if (therm.length() > 0) {
            appendPart(sb, therm.toString());
        }
        return sb.toString();
    }

    /** Multi-field diagnostics snippet for Settings -> Copy diagnostics. */
    static String formatDiagnostics(Snapshot s, Float batteryTempC, String thermalLabel, boolean thermalAvailable) {
        if (s == null) s = Snapshot.EMPTY;
        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.US,
                "last_reply: generated=%d decode_ms=%d decode_tps=%.2f prefill_tokens=%d prefill_ms=%d prefill_tps=%.2f prefill_dev=%s",
                s.generated, s.decodeMs, s.decodeTps(), s.prefillTokens, s.prefillMs, s.prefillTps(),
                s.prefillNpu ? "npu" : "gpu"));
        sb.append(String.format(Locale.US,
                " draft=%d/%d cache_hits=%d cache_misses=%d pinned=%d/%d pace_tps=%.2f",
                s.mtpAccepted, s.mtpDrafted, s.cacheHits, s.cacheMisses, s.pinnedSlots, s.cacheSlots, s.paceTps));
        if (s.first256Tps > 0f || s.last256Tps > 0f) {
            sb.append(String.format(Locale.US, " first256_tps=%.2f last256_tps=%.2f", s.first256Tps, s.last256Tps));
        }
        if (batteryTempC != null) {
            sb.append(String.format(Locale.US, " battery_c=%.1f", batteryTempC));
        }
        sb.append(" reserve_forced=").append(s.reserveForced ? 1 : 0);
        sb.append(" thermal=").append(thermalAvailable && thermalLabel != null ? thermalLabel : "none");
        return sb.toString();
    }

    static final int DOT_COOL = 0xFF4ADE80;    // green: NONE
    static final int DOT_WARM = 0xFFFBBF24;    // amber: LIGHT
    static final int DOT_HOT = 0xFFFB923C;     // orange: MODERATE
    static final int DOT_CRITICAL = 0xFFF87171; // red: SEVERE / CRITICAL

    /** Maps a pre-computed effective thermal level (respecting API 35 headroom thresholds) to a colour dot. */
    static int heatDotColor(Pace.ThermalLevel effectiveLevel) {
        if (effectiveLevel == null) return DOT_COOL;
        switch (effectiveLevel) {
            case SEVERE:
            case CRITICAL:
                return DOT_CRITICAL;
            case MODERATE:
                return DOT_HOT;
            case LIGHT:
                return DOT_WARM;
            default:
                return DOT_COOL;
        }
    }

    /** Maps current thermal status & headroom (using default S26 thresholds) to a clear colour dot (Item 8). */
    static int heatDotColor(Pace.ThermalLevel level, float headroom) {
        Pace.ThermalLevel eff = level == null ? Pace.ThermalLevel.NONE : level;
        if (Float.isFinite(headroom)) {
            if (headroom >= Pace.HEADROOM_SEVERE_THRESHOLD && eff.ordinal() < Pace.ThermalLevel.SEVERE.ordinal()) {
                eff = Pace.ThermalLevel.SEVERE;
            } else if (headroom >= Pace.HEADROOM_MODERATE_THRESHOLD && eff.ordinal() < Pace.ThermalLevel.MODERATE.ordinal()) {
                eff = Pace.ThermalLevel.MODERATE;
            } else if (headroom >= Pace.HEADROOM_LIGHT_THRESHOLD && eff.ordinal() < Pace.ThermalLevel.LIGHT.ordinal()) {
                eff = Pace.ThermalLevel.LIGHT;
            }
        }
        return heatDotColor(eff);
    }

    /**
     * Compact live heat readout shown under the streaming reply (Item 8):
     * shows decode tok/s (or reading progress), skin/battery temperature (or thermal headroom %
     * when temperature is unavailable), and Cool chip marker. Never guesses missing sensors.
     */
    static String formatLiveHeatLine(Snapshot s, Float tempC, boolean isSkinTemp,
                                     float headroom, Pace.ThermalLevel level, boolean coolMode) {
        if (s == null) s = Snapshot.EMPTY;
        StringBuilder sb = new StringBuilder();
        double decTps = s.decodeTps();
        if (decTps > 0.0) {
            appendPart(sb, String.format(Locale.US, "%.1f tok/s", decTps));
        } else if (s.promptTokensTotal > 0 && s.promptTokensDone < s.promptTokensTotal) {
            appendPart(sb, "reading " + s.promptTokensDone + "/" + s.promptTokensTotal);
        } else if (s.generated > 0) {
            appendPart(sb, s.generated + " tok");
        }

        if (tempC != null && Float.isFinite(tempC) && tempC > -40f && tempC < 120f) {
            appendPart(sb, String.format(Locale.US, isSkinTemp ? "%.1f °C skin" : "%.1f °C", tempC));
        } else if (Float.isFinite(headroom) && headroom >= 0f) {
            int pct = Math.min(100, Math.max(0, Math.round(headroom * 100f)));
            appendPart(sb, "thermal " + pct + "%");
        } else if (level != null && level != Pace.ThermalLevel.NONE) {
            appendPart(sb, level.name().toLowerCase(Locale.ROOT));
        }

        if (coolMode) {
            appendPart(sb, "Cool");
        }
        return sb.toString();
    }

    /** Minimum new prompt tokens read before reporting reading speed (below this, the prefix was reused). */
    static final int MIN_READ_TOKENS = 32;

    /**
     * Structured read + write metrics for a finished assistant reply, saved in the bubble JSON
     * under {@code "perf"} so both sides survive a reload.
     */
    static final class ReplyStats {
        /** New prompt tokens read ({@code >= 0} when reported by the engine; {@code -1} when unavailable). */
        final int prefillTokens;
        final int prefillMs;
        final boolean prefillNpu;
        final int generatedTokens;
        final double decodeTps;
        final Float peakTempC;
        /** Active model short label (e.g. "Twinplane", "One-Plane"), or "" when omitted. */
        final String modelName;

        ReplyStats(int prefillTokens, int prefillMs, boolean prefillNpu,
                   int generatedTokens, double decodeTps, Float peakTempC) {
            this(prefillTokens, prefillMs, prefillNpu, generatedTokens, decodeTps, peakTempC, "");
        }

        ReplyStats(int prefillTokens, int prefillMs, boolean prefillNpu,
                   int generatedTokens, double decodeTps, Float peakTempC, String modelName) {
            this.prefillTokens = prefillTokens < 0 ? -1 : prefillTokens;
            this.prefillMs = prefillTokens < 0 ? 0 : Math.max(0, prefillMs);
            this.prefillNpu = prefillTokens >= 0 && prefillNpu;
            this.generatedTokens = Math.max(0, generatedTokens);
            this.decodeTps = (Double.isFinite(decodeTps) && decodeTps > 0.0) ? decodeTps : 0.0;
            this.peakTempC = (peakTempC != null && Float.isFinite(peakTempC) && peakTempC > -40f && peakTempC < 120f)
                    ? peakTempC : null;
            this.modelName = modelName == null ? "" : modelName.trim();
        }

        double prefillTps() {
            if (prefillTokens <= 0 || prefillMs <= 0) return 0.0;
            return prefillTokens * 1000.0 / prefillMs;
        }

        boolean hasReadSpeed() {
            return prefillTokens >= MIN_READ_TOKENS && prefillTps() > 0.0;
        }

        boolean isPrefixReused() {
            return prefillTokens >= 0 && prefillTokens < MIN_READ_TOKENS;
        }

        JSONObject toJson() {
            if (generatedTokens <= 0 && !hasReadSpeed()) return null;
            try {
                JSONObject o = new JSONObject();
                if (prefillTokens >= 0) {
                    o.put("prefillTokens", prefillTokens);
                    o.put("prefillMs", prefillMs);
                    o.put("prefillNpu", prefillNpu);
                }
                o.put("generatedTokens", generatedTokens);
                if (decodeTps > 0.0) {
                    o.put("decodeTps", Math.round(decodeTps * 100.0) / 100.0);
                }
                if (peakTempC != null) {
                    o.put("peakTempC", Math.round(peakTempC * 10.0) / 10.0);
                }
                if (!modelName.isEmpty()) {
                    o.put("model", modelName);
                }
                return o;
            } catch (JSONException e) {
                return null;
            }
        }

        static ReplyStats fromJson(JSONObject o) {
            if (o == null) return null;
            int gen = Math.max(0, o.optInt("generatedTokens", 0));
            int pfTok = o.has("prefillTokens") ? Math.max(0, o.optInt("prefillTokens", 0)) : -1;
            int pfMs = pfTok >= 0 ? Math.max(0, o.optInt("prefillMs", 0)) : 0;
            boolean pfNpu = pfTok >= 0 && o.optBoolean("prefillNpu", false);
            double decTps = o.optDouble("decodeTps", 0.0);
            if (!Double.isFinite(decTps) || decTps < 0.0) decTps = 0.0;
            Float peak = null;
            if (o.has("peakTempC")) {
                double p = o.optDouble("peakTempC", Double.NaN);
                if (Double.isFinite(p) && p > -40.0 && p < 120.0) peak = (float) p;
            }
            String model = o.optString("model", "").trim();
            if (gen <= 0 && (pfTok < MIN_READ_TOKENS || pfMs <= 0)) return null;
            return new ReplyStats(pfTok, pfMs, pfNpu, gen, decTps, peak, model);
        }
    }

    /** Formats a bubble's saved footer from structured {@code "perf"} metrics, falling back to legacy {@code "footer"}. */
    static String bubbleFooter(JSONObject bubble) {
        if (bubble == null) return "";
        ReplyStats stats = ReplyStats.fromJson(bubble.optJSONObject("perf"));
        if (stats != null) {
            String f = formatReplyFooter(stats);
            if (!f.isEmpty()) return f;
        }
        return bubble.optString("footer", "");
    }

    /**
     * One-line end-of-reply summary footer saved with the assistant bubble (Item 8), e.g.:
     * {@code Read 4,781 tokens at 74 tok/s (NPU) · wrote 812 at 14.2 tok/s · peak 41 °C}
     * or when fewer than 32 new tokens were read (reused prefix):
     * {@code Wrote 812 tokens at 14.2 tok/s · reused · peak 41 °C}
     */
    static String formatReplyFooter(ReplyStats s) {
        if (s == null || s.generatedTokens <= 0) return "";
        StringBuilder sb = new StringBuilder();
        if (s.hasReadSpeed()) {
            sb.append(String.format(Locale.US, "Read %,d tokens at %s tok/s (%s)",
                    s.prefillTokens, formatReadTps(s.prefillTps()), s.prefillNpu ? "NPU" : "GPU"));
            sb.append(String.format(Locale.US, " · wrote %,d", s.generatedTokens));
            if (s.decodeTps > 0.0) {
                sb.append(String.format(Locale.US, " at %.1f tok/s", s.decodeTps));
            }
        } else {
            sb.append(String.format(Locale.US, "Wrote %,d %s",
                    s.generatedTokens, s.generatedTokens == 1 ? "token" : "tokens"));
            if (s.decodeTps > 0.0) {
                sb.append(String.format(Locale.US, " at %.1f tok/s", s.decodeTps));
            }
            if (s.isPrefixReused()) {
                sb.append(" · reused");
            }
        }
        if (s.peakTempC != null) {
            sb.append(String.format(Locale.US, " · peak %.0f °C", s.peakTempC));
        }
        if (!s.modelName.isEmpty()) {
            sb.append(" · ").append(s.modelName);
        }
        return sb.toString();
    }

    /** Convenience overload when only write-side metrics are known (no prefill info). */
    static String formatReplyFooter(int generatedTokens, double decodeTps, Float peakTempC) {
        return formatReplyFooter(new ReplyStats(-1, 0, false, generatedTokens, decodeTps, peakTempC));
    }

    /**
     * End-of-reply status line showing both reading and writing speeds, e.g.:
     * {@code read 74 tok/s (NPU) · wrote 14.2 tok/s} or {@code reused · wrote 14.2 tok/s}.
     */
    static String formatReplyStatus(ReplyStats s) {
        if (s == null) return "";
        StringBuilder sb = new StringBuilder();
        if (s.hasReadSpeed()) {
            appendPart(sb, String.format(Locale.US, "read %s tok/s (%s)",
                    formatReadTps(s.prefillTps()), s.prefillNpu ? "NPU" : "GPU"));
        } else if (s.isPrefixReused()) {
            appendPart(sb, "reused");
        }
        if (s.decodeTps > 0.0) {
            appendPart(sb, String.format(Locale.US, "wrote %.1f tok/s", s.decodeTps));
        } else if (s.generatedTokens > 0) {
            appendPart(sb, String.format(Locale.US, "wrote %,d tok", s.generatedTokens));
        }
        return sb.toString();
    }

    private static String formatReadTps(double tps) {
        return tps >= 0.95 ? String.format(Locale.US, "%.0f", tps) : String.format(Locale.US, "%.1f", tps);
    }

    private static void appendPart(StringBuilder sb, String part) {
        if (part == null || part.isEmpty()) return;
        if (sb.length() > 0) sb.append(" · ");
        sb.append(part);
    }
}
