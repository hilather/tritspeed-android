package com.thinkoff.tensorfold;

import android.content.Context;
import android.content.SharedPreferences;

import java.util.HashMap;
import java.util.Locale;
import java.util.Map;

/**
 * Sites that refused an automated page read (HTTP 401/403/451 or a login wall), learned from real fetches rather
 * than a fixed list. A blocked site is marked in later search results and skipped by auto-fetch, so the model picks
 * a readable page instead of spending a lookup round on one that will fail again. Entries expire after
 * {@link #TTL_MS} and are cleared the moment a read from that site succeeds, so a site that starts working again
 * is not held back.
 */
final class BlockedSites {
    static final long TTL_MS = 14L * 24 * 60 * 60 * 1000;
    static final int MAX_ENTRIES = 200;
    private static final String PREFS = "web_blocked_sites";

    private final Map<String, Long> blockedAt = new HashMap<>();
    private final SharedPreferences prefs; // null in tests

    BlockedSites() {
        this.prefs = null;
    }

    private BlockedSites(SharedPreferences prefs) {
        this.prefs = prefs;
        for (Map.Entry<String, ?> e : prefs.getAll().entrySet()) {
            if (e.getValue() instanceof Long) blockedAt.put(e.getKey(), (Long) e.getValue());
        }
    }

    private static BlockedSites shared;

    static synchronized BlockedSites get(Context c) {
        if (shared == null) {
            shared = new BlockedSites(c.getApplicationContext().getSharedPreferences(PREFS, Context.MODE_PRIVATE));
        }
        return shared;
    }

    /** HTTP statuses that mean the site refuses automated readers (not a passing outage or rate limit). */
    static boolean isBlockStatus(int code) {
        return code == 401 || code == 403 || code == 451;
    }

    /** Lower-cased host without a leading "www.", so www.yelp.ca and yelp.ca are one site. */
    static String key(String host) {
        if (host == null) return "";
        String h = host.trim().toLowerCase(Locale.ROOT);
        return h.startsWith("www.") ? h.substring(4) : h;
    }

    synchronized void record(String host, long nowMs) {
        String k = key(host);
        if (k.isEmpty()) return;
        if (!blockedAt.containsKey(k) && blockedAt.size() >= MAX_ENTRIES) {
            String oldest = null;
            long t = Long.MAX_VALUE;
            for (Map.Entry<String, Long> e : blockedAt.entrySet()) {
                if (e.getValue() < t) { t = e.getValue(); oldest = e.getKey(); }
            }
            if (oldest != null) {
                blockedAt.remove(oldest);
                if (prefs != null) prefs.edit().remove(oldest).apply();
            }
        }
        blockedAt.put(k, nowMs);
        if (prefs != null) prefs.edit().putLong(k, nowMs).apply();
    }

    synchronized void clear(String host) {
        String k = key(host);
        if (blockedAt.remove(k) != null && prefs != null) prefs.edit().remove(k).apply();
    }

    /** Blocked within the last {@code withinMs}: a repeat request in the same question, so skip the network. */
    synchronized boolean isRecentlyBlocked(String host, long nowMs, long withinMs) {
        Long t = blockedAt.get(key(host));
        return t != null && nowMs >= t && nowMs - t <= withinMs;
    }

    synchronized boolean isBlocked(String host, long nowMs) {
        String k = key(host);
        Long t = blockedAt.get(k);
        if (t == null) return false;
        if (nowMs - t > TTL_MS || nowMs < t) {
            blockedAt.remove(k);
            if (prefs != null) prefs.edit().remove(k).apply();
            return false;
        }
        return true;
    }
}
