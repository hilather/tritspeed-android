package com.thinkoff.tensorfold;

import java.util.Locale;

/**
 * Pure-Java formatter and data model for Section 5b live speed & cache readout.
 * Never shows guessed values: omits any metric the phone/engine did not report.
 */
final class PerfStats {
    private PerfStats() {}

    static final class Snapshot {
        static final Snapshot EMPTY = new Snapshot(0, 0, 0, 0, 0, 0, 0, 0, 0f, 0f, 0f, 0, 0, 0, 0, false);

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

        Snapshot(int generated, int decodeMs, int prefillTokens, int prefillMs,
                 int mtpAccepted, int mtpDrafted, long cacheHits, long cacheMisses,
                 float first256Tps, float last256Tps, float paceTps,
                 int pinnedSlots, int cacheSlots) {
            this(generated, decodeMs, prefillTokens, prefillMs, mtpAccepted, mtpDrafted,
                    cacheHits, cacheMisses, first256Tps, last256Tps, paceTps,
                    pinnedSlots, cacheSlots, 0, 0, false);
        }

        Snapshot(int generated, int decodeMs, int prefillTokens, int prefillMs,
                 int mtpAccepted, int mtpDrafted, long cacheHits, long cacheMisses,
                 float first256Tps, float last256Tps, float paceTps,
                 int pinnedSlots, int cacheSlots, int promptTokensDone, int promptTokensTotal) {
            this(generated, decodeMs, prefillTokens, prefillMs, mtpAccepted, mtpDrafted,
                    cacheHits, cacheMisses, first256Tps, last256Tps, paceTps,
                    pinnedSlots, cacheSlots, promptTokensDone, promptTokensTotal, false);
        }

        Snapshot(int generated, int decodeMs, int prefillTokens, int prefillMs,
                 int mtpAccepted, int mtpDrafted, long cacheHits, long cacheMisses,
                 float first256Tps, float last256Tps, float paceTps,
                 int pinnedSlots, int cacheSlots, int promptTokensDone, int promptTokensTotal,
                 boolean prefillNpu) {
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
        }

        static Snapshot fromRaw(long[] v) {
            if (v == null || v.length < 13) return EMPTY;
            int pDone = v.length >= 15 ? (int) v[13] : 0;
            int pTotal = v.length >= 15 ? (int) v[14] : 0;
            boolean pNpu = v.length >= 16 && v[15] != 0;
            return new Snapshot(
                    (int) v[0], (int) v[1], (int) v[2], (int) v[3],
                    (int) v[4], (int) v[5], v[6], v[7],
                    v[8] / 1000.0f, v[9] / 1000.0f, v[10] / 1000.0f,
                    (int) v[11], (int) v[12], pDone, pTotal, pNpu);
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
        sb.append(" thermal=").append(thermalAvailable && thermalLabel != null ? thermalLabel : "none");
        return sb.toString();
    }

    private static void appendPart(StringBuilder sb, String part) {
        if (part == null || part.isEmpty()) return;
        if (sb.length() > 0) sb.append(" · ");
        sb.append(part);
    }
}
