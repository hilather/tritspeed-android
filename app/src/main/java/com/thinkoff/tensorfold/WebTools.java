package com.thinkoff.tensorfold;

import android.content.Context;
import android.content.SharedPreferences;
import android.net.ConnectivityManager;
import android.net.Network;
import android.net.NetworkCapabilities;
import android.os.PowerManager;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.net.URI;
import java.net.URL;
import java.net.URLDecoder;
import java.net.URLEncoder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.zip.GZIPInputStream;

import javax.net.ssl.HttpsURLConnection;
import javax.net.ssl.SSLSocketFactory;

/**
 * Web lookup tools ({@code web_search} and {@code fetch_page}) with:
 *  - Four search backends: DuckDuckGo HTML (default, with Wikipedia fallback), Wikipedia API, SearXNG, Brave Search API
 *  - Configurable page character limit (default 4000, range 500..16000)
 *  - Strict HTTPS-only fetch, pinned-IP DNS-rebinding defense, private-IP/port refusal on every redirect hop,
 *    2 MB cap on both wire and decompressed bytes, no cookies, no JS, non-text refusal, and Stop cancellation
 *  - Untrusted content sanitization & nonce wrapping via {@link WebSecurity}
 */
final class WebTools {
    private WebTools() {}

    static final String PREF_ENABLED = "web_tools";
    static final String PREF_NOTICE_SHOWN = "web_tools_notice_shown";
    static final String PREF_PROVIDER = "web_provider";
    static final String PREF_SEARXNG_URL = "web_searxng_url";
    static final String PREF_WIKI_LANG = "web_wiki_lang";
    static final String PREF_MAX_CHARS = "web_max_chars";
    static final String PREF_AUTO_FETCH_TOP = "web_auto_fetch_top";
    static final String PREF_WIFI_ONLY = "web_wifi_only";
    static final String PREF_STRICT_AFTER_LOOKUP = "web_strict_after_lookup";

    static final String PROVIDER_DDG = "duckduckgo";
    static final String PROVIDER_WIKI = "wikipedia";
    static final String PROVIDER_SEARXNG = "searxng";
    static final String PROVIDER_BRAVE = "brave";

    static final int DEFAULT_MAX_CHARS = 4000;
    static final int MIN_MAX_CHARS = 500;
    static final int MAX_MAX_CHARS = 16000;

    static final int TIMEOUT_MS = 10_000;
    static final int MAX_DOWNLOAD_BYTES = 2 * 1024 * 1024;
    static final int MAX_REDIRECTS = 5;
    static final int MAX_SEARCH_RESULTS = 5;
    static final int MAX_SNIPPET_CHARS = 200;
    static final int AUTO_FETCH_TOP_COUNT = 2;
    static final int AUTO_FETCH_MAX_ATTEMPTS = 3;
    static final boolean DEFAULT_AUTO_FETCH_TOP = false;

    private static volatile HttpURLConnection activeConn;
    private static volatile boolean cancelled;

    static boolean enabled(Context c) {
        SharedPreferences p = EngineSetup.prefs(c);
        return p.getBoolean(AgentTools.PREF, true) && p.getBoolean(PREF_ENABLED, true);
    }

    static boolean enabledPref(Context c) {
        return EngineSetup.prefs(c).getBoolean(PREF_ENABLED, true);
    }

    static String provider(Context c) {
        String p = EngineSetup.prefs(c).getString(PREF_PROVIDER, PROVIDER_DDG);
        if (PROVIDER_WIKI.equals(p) || PROVIDER_SEARXNG.equals(p) || PROVIDER_BRAVE.equals(p)) return p;
        return PROVIDER_DDG;
    }

    static String providerDisplayName(String provider) {
        if (PROVIDER_WIKI.equals(provider)) return "Wikipedia";
        if (PROVIDER_SEARXNG.equals(provider)) return "SearXNG";
        if (PROVIDER_BRAVE.equals(provider)) return "Brave Search";
        return "DuckDuckGo";
    }

    static String searxngUrl(Context c) {
        return EngineSetup.prefs(c).getString(PREF_SEARXNG_URL, "").trim();
    }

    static String wikiLang(Context c) {
        String lang = EngineSetup.prefs(c).getString(PREF_WIKI_LANG, "en").trim().toLowerCase(Locale.ROOT);
        return lang.matches("[a-z]{2,3}(-[a-z0-9]+)?") ? lang : "en";
    }

    static int maxFetchChars(Context c) {
        return clampMaxChars(EngineSetup.prefs(c).getInt(PREF_MAX_CHARS, DEFAULT_MAX_CHARS));
    }

    static boolean autoFetchTop(Context c) {
        return EngineSetup.prefs(c).getBoolean(PREF_AUTO_FETCH_TOP, DEFAULT_AUTO_FETCH_TOP);
    }

    static boolean wifiOnly(Context c) {
        return EngineSetup.prefs(c).getBoolean(PREF_WIFI_ONLY, false);
    }

    static boolean strictAfterLookup(Context c) {
        return EngineSetup.prefs(c).getBoolean(PREF_STRICT_AFTER_LOOKUP, false);
    }

    static int clampMaxChars(int n) {
        return Math.max(MIN_MAX_CHARS, Math.min(MAX_MAX_CHARS, n));
    }

    static void resetCancel() {
        cancelled = false;
    }

    /** Cancels any in-flight HTTP request immediately when the user presses Stop. */
    static void cancelActive() {
        cancelled = true;
        HttpURLConnection conn = activeConn;
        if (conn != null) {
            new Thread(conn::disconnect, "web-cancel").start();
        }
    }

    static boolean hasInternet(Context c) {
        ConnectivityManager cm = (ConnectivityManager) c.getSystemService(Context.CONNECTIVITY_SERVICE);
        if (cm == null) return false;
        Network n = cm.getActiveNetwork();
        NetworkCapabilities caps = n == null ? null : cm.getNetworkCapabilities(n);
        return caps != null && caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET);
    }

    /**
     * Pure-Java Wi-Fi / Ethernet check that never mistakes a VPN over mobile data for Wi-Fi
     * (even when the VPN service marks its TUN interface NOT_METERED without declaring underlying transports).
     */
    static boolean isWifiOrEthernetTransports(boolean activeWifi, boolean activeEthernet,
                                              boolean activeCellular, boolean activeVpn,
                                              boolean anyNonVpnWifiOrEthernet) {
        if (activeCellular) return false;
        if (activeWifi || activeEthernet) return true;
        return activeVpn && anyNonVpnWifiOrEthernet;
    }

    static boolean isOnWifiOrEthernet(Context c) {
        ConnectivityManager cm = (ConnectivityManager) c.getSystemService(Context.CONNECTIVITY_SERVICE);
        if (cm == null) return false;
        Network n = cm.getActiveNetwork();
        NetworkCapabilities caps = n == null ? null : cm.getNetworkCapabilities(n);
        if (caps == null) return false;
        boolean activeWifi = caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI);
        boolean activeEth = caps.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET);
        boolean activeCell = caps.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR);
        boolean activeVpn = caps.hasTransport(NetworkCapabilities.TRANSPORT_VPN);
        boolean anyNonVpnWifiOrEth = false;
        if (activeVpn && !activeWifi && !activeEth && !activeCell) {
            Network[] all = cm.getAllNetworks();
            if (all != null) {
                for (Network net : all) {
                    NetworkCapabilities nc = cm.getNetworkCapabilities(net);
                    if (nc == null || nc.hasTransport(NetworkCapabilities.TRANSPORT_VPN)) continue;
                    if (!nc.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)) continue;
                    if (nc.hasTransport(NetworkCapabilities.TRANSPORT_WIFI)
                            || nc.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET)) {
                        anyNonVpnWifiOrEth = true;
                        break;
                    }
                }
            }
        }
        return isWifiOrEthernetTransports(activeWifi, activeEth, activeCell, activeVpn, anyNonVpnWifiOrEth);
    }

    /**
     * Pure-Java decision for whether web lookups can run on the current network.
     * Returns null when allowed, or a short one-line user note when unavailable.
     */
    static String offlineDecision(boolean webEnabled, boolean hasInternet, boolean wifiOnly, boolean onWifi) {
        if (!webEnabled) return null;
        if (!hasInternet) return "No internet connection — answering without web lookups.";
        if (wifiOnly && !onWifi) return "Web lookups are limited to Wi-Fi — answering without web lookups.";
        return null;
    }

    /** Returns null when web lookups are ready to run, or a one-line status note when offline / Wi-Fi-blocked. */
    static String availabilityNote(Context c) {
        return offlineDecision(enabled(c), hasInternet(c), wifiOnly(c), isOnWifiOrEthernet(c));
    }

    /** True when web lookups are both enabled in Settings and permitted on the current connection. */
    static boolean canUseWebNow(Context c) {
        return enabled(c) && availabilityNote(c) == null;
    }

    /** Returns an optional status note when on a metered network or Battery Saver, else null. */
    static String networkConditionNote(Context c) {
        List<String> notes = new ArrayList<>();
        ConnectivityManager cm = (ConnectivityManager) c.getSystemService(Context.CONNECTIVITY_SERVICE);
        if (cm != null && cm.isActiveNetworkMetered()) notes.add("metered network");
        PowerManager pm = (PowerManager) c.getSystemService(Context.POWER_SERVICE);
        if (pm != null && pm.isPowerSaveMode()) notes.add("Battery Saver on");
        return notes.isEmpty() ? null : String.join(", ", notes);
    }

    static final class SearchHit {
        final String title;
        final String url;
        final String snippet;

        SearchHit(String title, String url, String snippet) {
            this.title = title;
            this.url = url;
            this.snippet = snippet;
        }
    }

    interface StatusSink {
        void update(String status);
    }

    // ---------- Tool entry points (MUST be called off the UI thread) ----------

    static AgentTools.Result runSearch(Context c, String query, WebSecurity.TurnGuard guard, StatusSink status) {
        String q = query == null ? "" : query.replaceAll("\\s+", " ").trim();
        if (q.isEmpty()) return AgentTools.Result.refused("the search query is empty");
        if (q.length() > 300) q = q.substring(0, 300).trim();
        String offline = availabilityNote(c);
        if (offline != null) {
            List<AgentTools.Step> st = java.util.Collections.singletonList(
                    new AgentTools.Step("Offline · web lookup skipped", offline));
            return new AgentTools.Result(
                    "No internet access for web lookups (" + offline + "). Answer from your own knowledge and note that you could not check the web.",
                    "📡 " + offline, true, st);
        }

        String cond = networkConditionNote(c);
        String prov = provider(c);
        if (status != null) {
            status.update("🔎 Searching " + providerDisplayName(prov) + (cond != null ? " (" + cond + ")" : "") + "…");
        }

        List<SearchHit> hits = null;
        String usedProvider = providerDisplayName(prov);
        String failureNote = null;
        try {
            if (PROVIDER_WIKI.equals(prov)) {
                hits = searchWikipedia(q, wikiLang(c));
            } else if (PROVIDER_SEARXNG.equals(prov)) {
                hits = searchSearxng(q, searxngUrl(c));
            } else if (PROVIDER_BRAVE.equals(prov)) {
                String key = SecurePrefs.getSecret(c, SecurePrefs.KEY_BRAVE_API);
                if (key.isEmpty()) return AgentTools.Result.refused("Brave Search API key is not set in Settings");
                hits = searchBrave(q, key);
            } else {
                try {
                    hits = searchDuckDuckGo(q);
                } catch (Exception ddgErr) {
                    if (cancelled) return AgentTools.Result.refused("search stopped");
                    // Automatic fallback to Wikipedia API when DuckDuckGo rate-limits or changes layout
                    if (status != null) status.update("🔎 DuckDuckGo unavailable; falling back to Wikipedia…");
                    hits = searchWikipedia(q, wikiLang(c));
                    usedProvider = "Wikipedia (fallback)";
                }
            }
        } catch (Exception e) {
            if (cancelled) return AgentTools.Result.refused("search stopped");
            failureNote = e.getMessage();
        }

        guard.markTainted();
        if (hits == null) {
            String msg = "Search is unavailable right now" + (failureNote != null && !failureNote.isEmpty() ? " (" + failureNote + ")" : "");
            List<AgentTools.Step> st = java.util.Collections.singletonList(
                    new AgentTools.Step("Search unavailable: " + q, msg));
            return new AgentTools.Result(msg, "🔎 Search unavailable: " + q, true, st);
        }
        if (hits.isEmpty()) {
            List<AgentTools.Step> st = java.util.Collections.singletonList(
                    new AgentTools.Step("Searched: " + q + " · 0 results", "No results returned by " + usedProvider + "."));
            return new AgentTools.Result("No search results found for: " + q, "🔎 Searched: " + q + " · 0 results", true, st);
        }

        int maxTotalChars = maxFetchChars(c);
        java.util.Map<String, WebSecurity.StrippedPage> autoFetched = new java.util.LinkedHashMap<>();
        final BlockedSites blockedSites = BlockedSites.get(c);
        final long nowMs = System.currentTimeMillis();
        if (autoFetchTop(c)) {
            int attempts = 0;
            java.util.Set<String> triedNormUrls = new java.util.HashSet<>();
            for (SearchHit hit : hits) {
                if (cancelled || autoFetched.size() >= AUTO_FETCH_TOP_COUNT || attempts >= AUTO_FETCH_MAX_ATTEMPTS) break;
                String norm = WebSecurity.normalizeUrl(hit.url);
                if (norm == null || WebSecurity.validatePublicHttpsUrl(norm) != null || !triedNormUrls.add(norm)) {
                    continue;
                }
                String host = WebSecurity.hostOf(norm);
                if (blockedSites.isBlocked(host, nowMs)) continue; // known to refuse automated reads
                attempts++;
                if (status != null) {
                    status.update("🌐 Reading " + host + " (" + (autoFetched.size() + 1) + "/" + AUTO_FETCH_TOP_COUNT + ")…");
                }
                try {
                    // Fetch up to maxTotalChars so if only 1 of 2 pages succeeds it gets the full budget;
                    // formatSearchResult divides the total budget cleanly across all fetched pages.
                    WebSecurity.StrippedPage page = fetchPageContent(norm, maxTotalChars);
                    if (page != null && page.text != null && !page.text.trim().isEmpty()) {
                        autoFetched.put(norm, page);
                        blockedSites.clear(host);
                    }
                } catch (PageRefusedException pr) {
                    if (WebSecurity.isSiteRefusal(pr.kind)) blockedSites.record(host, nowMs);
                } catch (HttpStatusException he) {
                    if (BlockedSites.isBlockStatus(he.code)) blockedSites.record(host, nowMs);
                } catch (Exception ignored) {
                    // Best-effort auto-fetch: skip inaccessible or captive pages and continue to the next result.
                }
            }
            if (cancelled) return AgentTools.Result.refused("search stopped");
        }

        return formatSearchResult(q, usedProvider, hits, autoFetched, maxTotalChars, guard,
                h -> blockedSites.isBlocked(h, nowMs));
    }

    /**
     * Pure-Java formatter for {@code web_search} results with optional auto-fetched page excerpts folded into
     * the same turn, trimmed to {@code maxTotalChars}, plus structured collapsible {@link AgentTools.Step} records.
     */
    static AgentTools.Result formatSearchResult(String rawQuery, String usedProvider, List<SearchHit> hits,
                                                java.util.Map<String, WebSecurity.StrippedPage> autoFetched,
                                                int maxTotalChars, WebSecurity.TurnGuard guard) {
        return formatSearchResult(rawQuery, usedProvider, hits, autoFetched, maxTotalChars, guard, null);
    }

    /**
     * As above; results on sites {@code blockedHost} knows refuse automated reads are left out (unless every result
     * is on one), so the model neither spends tokens on them nor picks a page that will not open.
     */
    static AgentTools.Result formatSearchResult(String rawQuery, String usedProvider, List<SearchHit> hits,
                                                java.util.Map<String, WebSecurity.StrippedPage> autoFetched,
                                                int maxTotalChars, WebSecurity.TurnGuard guard,
                                                java.util.function.Predicate<String> blockedHost) {
        if (blockedHost != null && hits != null) {
            List<SearchHit> readable = new ArrayList<>();
            for (SearchHit h : hits) {
                String norm = WebSecurity.normalizeUrl(h.url);
                String host = norm == null ? null : WebSecurity.hostOf(norm);
                if (host == null || !blockedHost.test(host)) readable.add(h);
            }
            if (!readable.isEmpty()) hits = readable; // all blocked: keep them so the model still sees snippets
        }
        String q = rawQuery == null ? "" : rawQuery.replaceAll("\\s+", " ").trim();
        int totalPageBudget = clampMaxChars(maxTotalChars);
        StringBuilder modelBody = new StringBuilder();
        modelBody.append("Search results for \"").append(WebSecurity.sanitizeUntrustedText(q))
                .append("\" via ").append(usedProvider).append(":\n");

        StringBuilder searchDetail = new StringBuilder();
        List<AgentTools.Step> steps = new ArrayList<>();
        List<WebSecurity.Source> keptSources = new ArrayList<>();
        List<String> keptNormUrls = new ArrayList<>();
        java.util.Set<String> seenNormUrls = new java.util.HashSet<>();

        int kept = 0;
        for (SearchHit hit : hits) {
            if (kept >= MAX_SEARCH_RESULTS) break;
            WebSecurity.Source src = guard.registerSearchResult(hit.url, hit.title);
            if (src == null || !seenNormUrls.add(src.url)) continue; // skip unsafe or duplicate normalized URLs
            String snip = WebSecurity.sanitizeUntrustedText(hit.snippet).replace('\n', ' ').trim();
            if (snip.length() > MAX_SNIPPET_CHARS) snip = snip.substring(0, MAX_SNIPPET_CHARS).trim() + "…";
            modelBody.append("\n[").append(src.number).append("] ").append(src.title).append(" — ").append(src.host)
                    .append("\nURL: ").append(src.url);
            if (!snip.isEmpty()) modelBody.append("\nSnippet: ").append(snip);
            modelBody.append('\n');

            if (searchDetail.length() > 0) searchDetail.append("\n\n");
            searchDetail.append("[").append(src.number).append("] ").append(src.title).append(" — ").append(src.host);
            if (!snip.isEmpty()) searchDetail.append('\n').append(snip);

            keptSources.add(src);
            keptNormUrls.add(src.url);
            kept++;
        }

        if (kept == 0) {
            steps.add(new AgentTools.Step("Searched: " + q + " · 0 results", "No safe public search results found."));
            return new AgentTools.Result("No safe public search results found for: " + q,
                    "🔎 Searched: " + q + " · 0 safe results", true, steps);
        }

        steps.add(new AgentTools.Step(
                "Searched: " + q + " · " + kept + (kept == 1 ? " result" : " results"),
                searchDetail.toString()));

        StringBuilder shown = new StringBuilder();
        shown.append("🔎 Searched: ").append(q).append(" · ").append(kept).append(kept == 1 ? " result" : " results");

        if (autoFetched != null && !autoFetched.isEmpty()) {
            int matchingPages = 0;
            for (String normUrl : keptNormUrls) {
                WebSecurity.StrippedPage p = autoFetched.get(normUrl);
                if (p != null && p.text != null && !p.text.trim().isEmpty()) matchingPages++;
            }
            if (matchingPages > 0) {
                int remainingBudget = totalPageBudget;
                int pagesLeft = matchingPages;
                modelBody.append("\nFetched page excerpts:\n");
                for (int i = 0; i < keptSources.size(); i++) {
                    String normUrl = keptNormUrls.get(i);
                    WebSecurity.StrippedPage page = autoFetched.get(normUrl);
                    if (page == null || page.text == null || page.text.trim().isEmpty()) continue;
                    int share = Math.max(100, remainingBudget / Math.max(1, pagesLeft));
                    String text = WebSecurity.sanitizeUntrustedText(page.text).trim();
                    boolean wasCut = page.cut;
                    if (text.endsWith("\n[cut]")) {
                        text = text.substring(0, text.length() - 6).trim();
                        wasCut = true;
                    } else if (text.endsWith("[cut]")) {
                        text = text.substring(0, text.length() - 5).trim();
                        wasCut = true;
                    }
                    final String cutSuffix = "\n[cut]";
                    if (text.length() > share - (wasCut ? cutSuffix.length() : 0)) {
                        int bodyCap = Math.max(32, share - cutSuffix.length());
                        text = text.substring(0, Math.min(text.length(), bodyCap)).trim() + cutSuffix;
                    } else if (wasCut) {
                        text = text + cutSuffix;
                    }
                    remainingBudget = Math.max(0, remainingBudget - text.length());
                    pagesLeft--;

                    WebSecurity.Source src = guard.registerFetchedPage(normUrl,
                            (page.title != null && !page.title.isEmpty()) ? page.title : keptSources.get(i).title);
                    int num = src != null ? src.number : keptSources.get(i).number;
                    String title = src != null ? src.title : keptSources.get(i).title;
                    String host = src != null ? src.host : keptSources.get(i).host;

                    modelBody.append("\n--- [").append(num).append("] ").append(title).append(" — ").append(host)
                            .append(" ---\n").append(text).append('\n');
                    steps.add(new AgentTools.Step("Read: " + host,
                            "[" + num + "] " + title + " — " + host + "\n\n" + text));
                    shown.append("\n🌐 Read: ").append(host);
                }
            }
        }

        String wrapped = WebSecurity.wrapUntrusted(usedProvider, "", modelBody.toString());
        return new AgentTools.Result(wrapped, shown.toString(), true, steps);
    }

    /** Fetches and strips a single public HTTPS page, returning null if it is a captive portal or login wall. */
    private static WebSecurity.StrippedPage fetchPageContent(String normUrl, int maxChars) throws IOException {
        WebSecurity.StrippedPage page = tryFetchWikipediaExtract(normUrl, maxChars);
        if (page != null) return page;
        FetchResponse resp = fetchPublicHttps(normUrl, true);
        String ct = resp.contentType.toLowerCase(Locale.ROOT);
        if (!isAllowedTextContentType(ct)) {
            throw new IOException("unsupported content type: " + (ct.isEmpty() ? "unknown" : ct));
        }
        String bodyStr = new String(resp.bytes, StandardCharsets.UTF_8);
        String host = WebSecurity.hostOf(normUrl);
        if (ct.contains("html") || ct.contains("xhtml")) {
            page = WebSecurity.stripHtml(bodyStr, maxChars);
            String refusal = WebSecurity.pageRefusalKind(bodyStr, page.text);
            if (refusal != null) throw new PageRefusedException(refusal);
            return page;
        }
        boolean cut = bodyStr.length() > maxChars;
        String text = cut ? bodyStr.substring(0, maxChars).trim() + "\n[cut]" : bodyStr.trim();
        return new WebSecurity.StrippedPage(host, text, cut);
    }

    static AgentTools.Result runFetch(Context c, String rawUrl, WebSecurity.TurnGuard guard, StatusSink status) {
        String urlErr = WebSecurity.validatePublicHttpsUrl(rawUrl);
        if (urlErr != null) return AgentTools.Result.refused(urlErr);
        if (!guard.isUrlAllowedForFetch(rawUrl)) {
            return AgentTools.Result.refused("URL was not in this turn's search results or your message");
        }
        String offline = availabilityNote(c);
        if (offline != null) {
            List<AgentTools.Step> st = java.util.Collections.singletonList(
                    new AgentTools.Step("Offline · page read skipped", offline));
            return new AgentTools.Result(
                    "No internet access to read web pages (" + offline + "). Answer from what you know and note that the page could not be opened.",
                    "📡 " + offline, true, st);
        }

        String normUrl = WebSecurity.normalizeUrl(rawUrl);
        String host = WebSecurity.hostOf(normUrl);
        int maxChars = maxFetchChars(c);
        String cond = networkConditionNote(c);
        if (status != null) {
            status.update("🌐 Reading " + host + (cond != null ? " (" + cond + ")" : "") + "…");
        }

        guard.markTainted();
        final BlockedSites blockedSites = BlockedSites.get(c);
        final long nowMs = System.currentTimeMillis();
        // A site that refuses automated readers is handled here, not by the model: the app moves on to the next
        // unread, not-known-blocked result from this turn's searches and hands the model only the page that opened.
        List<String> tryUrls = new ArrayList<>();
        tryUrls.add(normUrl);
        tryUrls.addAll(fallbackUrls(guard.allSources(), normUrl, h -> blockedSites.isBlocked(h, nowMs), MAX_BLOCK_FALLBACKS));
        List<AgentTools.Step> steps = new ArrayList<>();
        List<String> blockedHosts = new ArrayList<>();
        List<String> emptyHosts = new ArrayList<>();
        for (int i = 0; i < tryUrls.size(); i++) {
            if (cancelled) return AgentTools.Result.refused("fetch stopped");
            String url = tryUrls.get(i);
            String h = WebSecurity.hostOf(url);
            if (i > 0 && status != null) status.update("🌐 " + host + " could not be read; trying " + h + "…");
            String why;
            try {
                WebSecurity.StrippedPage page = fetchPageContent(url, maxChars);
                if (page != null) {
                    blockedSites.clear(h);
                    WebSecurity.Source src = guard.registerFetchedPage(url, page.title);
                    String label = src != null
                            ? "[" + src.number + "] " + src.title + " — " + src.host
                            : (page.title.isEmpty() ? h : page.title + " — " + h);
                    String wrapped = WebSecurity.wrapUntrusted(h, label, page.text);
                    steps.add(new AgentTools.Step("Read: " + h,
                            label + "\n\n" + WebSecurity.sanitizeUntrustedText(page.text).trim()));
                    String shown = "🌐 Read: " + h + " (" + page.text.length() + " chars)";
                    if (!blockedHosts.isEmpty()) {
                        shown = "🌐 Site blocks automated reading: " + String.join(", ", blockedHosts) + "\n" + shown;
                    }
                    if (!emptyHosts.isEmpty()) {
                        shown = "🌐 Empty page: " + String.join(", ", emptyHosts) + "\n" + shown;
                    }
                    return new AgentTools.Result(wrapped, shown, true, steps);
                }
                why = WebSecurity.REFUSAL_EMPTY;
            } catch (PageRefusedException pr) {
                if (WebSecurity.REFUSAL_CAPTIVE.equals(pr.kind)) {
                    // The phone's network wants a sign-in: no other page will open either.
                    steps.add(new AgentTools.Step("Unavailable: " + h, "Captive portal: sign in to the Wi-Fi network."));
                    return new AgentTools.Result("Page unavailable (captive portal on this network).",
                            "🌐 Unavailable: " + h + " (Wi-Fi sign-in page)", true, steps);
                }
                why = pr.kind;
            } catch (SecurityException se) {
                if (i == 0) return AgentTools.Result.refused(se.getMessage());
                continue;
            } catch (HttpStatusException he) {
                if (cancelled) return AgentTools.Result.refused("fetch stopped");
                if (!BlockedSites.isBlockStatus(he.code)) {
                    if (i == 0) return readFailedResult(host, he);
                    continue;
                }
                why = "HTTP " + he.code;
            } catch (Exception e) {
                if (cancelled) return AgentTools.Result.refused("fetch stopped");
                if (i == 0) return readFailedResult(host, e);
                continue;
            }
            if (WebSecurity.REFUSAL_EMPTY.equals(why)) {
                // An empty page is not a refusal: try the next result, but don't remember the site as blocking.
                emptyHosts.add(BlockedSites.key(h));
                steps.add(new AgentTools.Step("Empty page: " + h, why));
                continue;
            }
            blockedSites.record(h, nowMs);
            blockedHosts.add(BlockedSites.key(h));
            steps.add(new AgentTools.Step("Site blocks automated reading: " + h, why));
        }
        return noReadablePageResult(blockedHosts, emptyHosts, steps);
    }

    /** At most this many other search results are tried, by the app, after the requested page blocks reading. */
    static final int MAX_BLOCK_FALLBACKS = 3;

    /**
     * This turn's search results to try in place of a blocked page, in result order: web results not yet read,
     * not the page that blocked, and not on a site known to block.
     */
    static List<String> fallbackUrls(List<WebSecurity.Source> sources, String firstNormUrl,
                                     java.util.function.Predicate<String> blockedHost, int max) {
        List<String> out = new ArrayList<>();
        java.util.Set<String> hosts = new java.util.HashSet<>();
        hosts.add(BlockedSites.key(WebSecurity.hostOf(firstNormUrl)));
        for (WebSecurity.Source s : sources) {
            if (out.size() >= max) break;
            if (s.isLibrary() || s.fetched || s.url.equals(firstNormUrl)) continue;
            if (blockedHost != null && blockedHost.test(s.host)) continue;
            if (!hosts.add(BlockedSites.key(s.host))) continue; // one try per site
            out.add(s.url);
        }
        return out;
    }

    /**
     * No page tried could be read. The model gets one short line that ends the lookups; the chat shows which sites
     * refused and which pages were empty.
     */
    static AgentTools.Result noReadablePageResult(List<String> blocked, List<String> empty, List<AgentTools.Step> steps) {
        List<String> parts = new ArrayList<>();
        if (!blocked.isEmpty()) parts.add(String.join(", ", blocked) + " block automated reading");
        if (!empty.isEmpty()) parts.add(String.join(", ", empty) + (empty.size() == 1 ? " is" : " are") + " empty");
        String what = String.join("; ", parts);
        List<String> shown = new ArrayList<>();
        if (!blocked.isEmpty()) shown.add("🌐 Site blocks automated reading: " + String.join(", ", blocked));
        if (!empty.isEmpty()) shown.add("🌐 Empty page: " + String.join(", ", empty));
        return new AgentTools.Result("No readable page: " + what + "; answer from the search snippets.",
                String.join("\n", shown), true, steps);
    }

    private static AgentTools.Result readFailedResult(String host, Exception e) {
        List<AgentTools.Step> st = java.util.Collections.singletonList(
                new AgentTools.Step("Read failed: " + host, e.getMessage() != null ? e.getMessage() : "network error"));
        return new AgentTools.Result("Could not read page from " + host + ": " + e.getMessage(),
                "🌐 Read failed: " + host, true, st);
    }

    /**
     * Fetches and strips a user-shared public HTTPS URL (Item 3: Share-to-app) using the same
     * hardened HTTPS/DNS-pinning/2MB-cap/HTML-stripper pipeline as {@link #runFetch}.
     * Must be called off the UI thread.
     */
    static WebSecurity.StrippedPage fetchSharedPage(Context c, String rawUrl, StatusSink status) throws IOException {
        String urlErr = WebSecurity.validatePublicHttpsUrl(rawUrl);
        if (urlErr != null) throw new SecurityException(urlErr);
        // Respect both offline state and the Wi-Fi-only web lookup preference.
        String availErr = availabilityNote(c);
        if (availErr == null) {
            availErr = offlineDecision(true, hasInternet(c), wifiOnly(c), isOnWifiOrEthernet(c));
        }
        if (availErr != null) throw new IOException(availErr);

        resetCancel();
        String normUrl = WebSecurity.normalizeUrl(rawUrl);
        if (normUrl == null) throw new SecurityException("malformed URL");
        String host = WebSecurity.hostOf(normUrl);
        int maxChars = maxFetchChars(c);
        if (status != null) {
            status.update("🌐 Fetching shared page from " + host + "…");
        }
        WebSecurity.StrippedPage page = tryFetchWikipediaExtract(normUrl, maxChars);
        if (page == null) {
            FetchResponse resp = fetchPublicHttps(normUrl, true);
            String ct = resp.contentType.toLowerCase(Locale.ROOT);
            if (!isAllowedTextContentType(ct)) {
                throw new IOException("Unsupported page type: " + (ct.isEmpty() ? "unknown" : ct));
            }
            String bodyStr = new String(resp.bytes, StandardCharsets.UTF_8);
            if (ct.contains("html") || ct.contains("xhtml")) {
                page = WebSecurity.stripHtml(bodyStr, maxChars);
                if (WebSecurity.isCaptiveOrLoginPage(bodyStr, page.text)) {
                    throw new IOException("Page requires sign-in or returned no readable text");
                }
            } else {
                boolean cut = bodyStr.length() > maxChars;
                String text = cut ? bodyStr.substring(0, maxChars).trim() + "\n[cut]" : bodyStr.trim();
                page = new WebSecurity.StrippedPage(host, text, cut);
            }
        }
        String cleanTitle = WebSecurity.sanitizeUntrustedText(page.title == null ? "" : page.title).replace('\n', ' ').trim();
        String cleanBody = WebSecurity.sanitizeUntrustedText(page.text == null ? "" : page.text).trim();
        String wrapped = WebSecurity.wrapUntrusted(host, cleanTitle.isEmpty() ? host : (cleanTitle + " — " + host), cleanBody);
        return new WebSecurity.StrippedPage(cleanTitle, wrapped, page.cut);
    }

    static boolean isAllowedTextContentType(String contentType) {
        if (contentType == null) return false;
        String ct = contentType.toLowerCase(Locale.ROOT);
        int semi = ct.indexOf(';');
        if (semi >= 0) ct = ct.substring(0, semi).trim();
        return ct.equals("text/html")
                || ct.equals("text/plain")
                || ct.equals("application/xhtml+xml")
                || ct.equals("text/markdown")
                || ct.equals("application/json")
                || ct.equals("text/xml")
                || ct.equals("application/xml");
    }

    // ---------- Search backends (network + pure-Java fixture-testable parsers) ----------

    private static List<SearchHit> searchDuckDuckGo(String query) throws IOException {
        String url = "https://html.duckduckgo.com/html/?q=" + URLEncoder.encode(query, "UTF-8");
        FetchResponse resp = fetchPublicHttps(url, true);
        String html = new String(resp.bytes, StandardCharsets.UTF_8);
        if (html.contains("anomaly-modal") || html.contains("Unfortunately, bots use DuckDuckGo")) {
            throw new IOException("DuckDuckGo rate-limited");
        }
        List<SearchHit> hits = parseDuckDuckGoHtml(html);
        if (hits.isEmpty()) throw new IOException("DuckDuckGo returned no parseable results");
        return hits;
    }

    private static final Pattern DDG_ANCHOR_RE = Pattern.compile(
            "(?is)<a\\b([^>]*class\\s*=\\s*['\"][^'\"]*result__a[^'\"]*['\"][^>]*)>(.*?)</a>");
    private static final Pattern HREF_ATTR_RE = Pattern.compile(
            "(?is)\\bhref\\s*=\\s*['\"]([^'\"]+)['\"]");
    private static final Pattern DDG_SNIP_RE = Pattern.compile(
            "(?is)<(?:a|div|span)\\b[^>]*class\\s*=\\s*['\"][^'\"]*result__snippet[^'\"]*['\"][^>]*>(.*?)</(?:a|div|span)>");
    private static final Pattern TAG_STRIP_RE = Pattern.compile("(?s)<[^>]+>");

    static List<SearchHit> parseDuckDuckGoHtml(String html) {
        List<SearchHit> out = new ArrayList<>();
        if (html == null || html.isEmpty()) return out;
        List<String> titles = new ArrayList<>();
        List<String> urls = new ArrayList<>();
        Matcher lm = DDG_ANCHOR_RE.matcher(html);
        while (lm.find() && urls.size() < MAX_SEARCH_RESULTS * 2) {
            Matcher hm = HREF_ATTR_RE.matcher(lm.group(1));
            if (!hm.find()) continue;
            String rawHref = WebSecurity.decodeEntities(hm.group(1)).trim();
            String unwrapped = unwrapDdgRedirect(rawHref);
            if (WebSecurity.validatePublicHttpsUrl(unwrapped) != null) continue;
            String title = WebSecurity.decodeEntities(TAG_STRIP_RE.matcher(lm.group(2)).replaceAll("")).replaceAll("\\s+", " ").trim();
            urls.add(unwrapped);
            titles.add(title);
        }
        List<String> snippets = new ArrayList<>();
        Matcher sm = DDG_SNIP_RE.matcher(html);
        while (sm.find() && snippets.size() < urls.size()) {
            snippets.add(WebSecurity.decodeEntities(TAG_STRIP_RE.matcher(sm.group(1)).replaceAll("")).replaceAll("\\s+", " ").trim());
        }
        for (int i = 0; i < Math.min(urls.size(), MAX_SEARCH_RESULTS); i++) {
            String snip = i < snippets.size() ? snippets.get(i) : "";
            out.add(new SearchHit(titles.get(i), urls.get(i), snip));
        }
        return out;
    }

    static String unwrapDdgRedirect(String href) {
        if (href == null) return "";
        if (href.startsWith("//")) href = "https:" + href;
        if (href.startsWith("/l/?") || href.contains("duckduckgo.com/l/?")) {
            int idx = href.indexOf("uddg=");
            if (idx >= 0) {
                String tail = href.substring(idx + 5);
                int amp = tail.indexOf('&');
                if (amp >= 0) tail = tail.substring(0, amp);
                try {
                    return URLDecoder.decode(tail, "UTF-8");
                } catch (Exception ignored) {}
            }
        }
        return href;
    }

    private static List<SearchHit> searchWikipedia(String query, String lang) throws IOException {
        String safeLang = (lang != null && lang.matches("[a-z]{2,3}(-[a-z0-9]+)?")) ? lang : "en";
        String url = "https://" + safeLang + ".wikipedia.org/w/api.php?action=query&list=search&srsearch="
                + URLEncoder.encode(query, "UTF-8") + "&srlimit=" + MAX_SEARCH_RESULTS + "&utf8=1&format=json";
        FetchResponse resp = fetchPublicHttps(url, true);
        return parseWikipediaSearchJson(new String(resp.bytes, StandardCharsets.UTF_8), safeLang);
    }

    static List<SearchHit> parseWikipediaSearchJson(String json, String lang) {
        List<SearchHit> out = new ArrayList<>();
        if (json == null || json.isEmpty()) return out;
        String safeLang = (lang != null && lang.matches("[a-z]{2,3}(-[a-z0-9]+)?")) ? lang : "en";
        try {
            JSONObject root = new JSONObject(json);
            JSONObject q = root.optJSONObject("query");
            JSONArray arr = q == null ? null : q.optJSONArray("search");
            if (arr == null) return out;
            for (int i = 0; i < arr.length() && out.size() < MAX_SEARCH_RESULTS; i++) {
                JSONObject item = arr.optJSONObject(i);
                if (item == null) continue;
                String title = item.optString("title", "").trim();
                if (title.isEmpty()) continue;
                String slug = URLEncoder.encode(title.replace(' ', '_'), "UTF-8").replace("%2F", "/");
                String url = "https://" + safeLang + ".wikipedia.org/wiki/" + slug;
                String rawSnip = item.optString("snippet", "");
                String snip = WebSecurity.decodeEntities(TAG_STRIP_RE.matcher(rawSnip).replaceAll("")).replaceAll("\\s+", " ").trim();
                out.add(new SearchHit(title, url, snip));
            }
        } catch (Exception ignored) {}
        return out;
    }

    private static final Pattern WIKI_ARTICLE_URL = Pattern.compile("^https://([a-z]{2,3}(?:-[a-z0-9]+)?)\\.wikipedia\\.org/wiki/([^?#]+)$");

    private static WebSecurity.StrippedPage tryFetchWikipediaExtract(String normUrl, int maxChars) {
        Matcher m = WIKI_ARTICLE_URL.matcher(normUrl);
        if (!m.matches()) return null;
        try {
            String lang = m.group(1);
            String title = URLDecoder.decode(m.group(2), "UTF-8").replace('_', ' ');
            String api = "https://" + lang + ".wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&redirects=1&titles="
                    + URLEncoder.encode(title, "UTF-8") + "&format=json";
            FetchResponse resp = fetchPublicHttps(api, true);
            return parseWikipediaExtractJson(new String(resp.bytes, StandardCharsets.UTF_8), maxChars);
        } catch (Exception ignored) {
            return null;
        }
    }

    static WebSecurity.StrippedPage parseWikipediaExtractJson(String json, int maxChars) {
        if (json == null || json.isEmpty()) return null;
        try {
            JSONObject root = new JSONObject(json);
            JSONObject q = root.optJSONObject("query");
            JSONObject pages = q == null ? null : q.optJSONObject("pages");
            if (pages == null) return null;
            java.util.Iterator<String> it = pages.keys();
            while (it.hasNext()) {
                JSONObject page = pages.optJSONObject(it.next());
                if (page == null) continue;
                String extract = page.optString("extract", "").trim();
                if (extract.isEmpty()) continue;
                String title = page.optString("title", "").trim();
                boolean cut = extract.length() > maxChars;
                String body = cut ? extract.substring(0, maxChars).trim() + "\n[cut]" : extract;
                return new WebSecurity.StrippedPage(title, body, cut);
            }
        } catch (Exception ignored) {}
        return null;
    }

    private static List<SearchHit> searchSearxng(String query, String baseUrl) throws IOException {
        String err = WebSecurity.validateSearxngBaseUrl(baseUrl);
        if (err != null) throw new IOException(err);
        String trimmed = baseUrl.endsWith("/") ? baseUrl.substring(0, baseUrl.length() - 1) : baseUrl;
        String url = trimmed + "/search?q=" + URLEncoder.encode(query, "UTF-8") + "&format=json";
        FetchResponse resp = fetchRaw(url, false, null);
        return parseSearxngJson(new String(resp.bytes, StandardCharsets.UTF_8));
    }

    static List<SearchHit> parseSearxngJson(String json) {
        List<SearchHit> out = new ArrayList<>();
        if (json == null || json.isEmpty()) return out;
        try {
            JSONObject root = new JSONObject(json);
            JSONArray arr = root.optJSONArray("results");
            if (arr == null) return out;
            for (int i = 0; i < arr.length() && out.size() < MAX_SEARCH_RESULTS; i++) {
                JSONObject item = arr.optJSONObject(i);
                if (item == null) continue;
                String url = item.optString("url", "").trim();
                if (WebSecurity.validatePublicHttpsUrl(url) != null) continue;
                String title = item.optString("title", "").trim();
                String content = item.optString("content", "").replaceAll("\\s+", " ").trim();
                out.add(new SearchHit(title, url, content));
            }
        } catch (Exception ignored) {}
        return out;
    }

    private static List<SearchHit> searchBrave(String query, String apiKey) throws IOException {
        String url = "https://api.search.brave.com/res/v1/web/search?q="
                + URLEncoder.encode(query, "UTF-8") + "&count=" + MAX_SEARCH_RESULTS;
        FetchResponse resp = fetchRaw(url, true, apiKey);
        return parseBraveJson(new String(resp.bytes, StandardCharsets.UTF_8));
    }

    static List<SearchHit> parseBraveJson(String json) {
        List<SearchHit> out = new ArrayList<>();
        if (json == null || json.isEmpty()) return out;
        try {
            JSONObject root = new JSONObject(json);
            JSONObject web = root.optJSONObject("web");
            JSONArray arr = web == null ? null : web.optJSONArray("results");
            if (arr == null) return out;
            for (int i = 0; i < arr.length() && out.size() < MAX_SEARCH_RESULTS; i++) {
                JSONObject item = arr.optJSONObject(i);
                if (item == null) continue;
                String url = item.optString("url", "").trim();
                if (WebSecurity.validatePublicHttpsUrl(url) != null) continue;
                String title = item.optString("title", "").trim();
                String desc = item.optString("description", "").replaceAll("\\s+", " ").trim();
                out.add(new SearchHit(title, url, desc));
            }
        } catch (Exception ignored) {}
        return out;
    }

    // ---------- Hardened HTTP client (pinned DNS, strict HTTPS, redirect re-validation, gzip-bomb safe) ----------

    /** A fetched page with nothing to read; {@link #kind} is one of the WebSecurity.REFUSAL_* values. */
    static final class PageRefusedException extends IOException {
        final String kind;

        PageRefusedException(String kind) {
            super(kind);
            this.kind = kind;
        }
    }

    /** A non-2xx HTTP answer; the message stays "HTTP <code>" as before. */
    static final class HttpStatusException extends IOException {
        final int code;

        HttpStatusException(int code) {
            super("HTTP " + code);
            this.code = code;
        }
    }

    static final class FetchResponse {
        final int code;
        final String contentType;
        final byte[] bytes;

        FetchResponse(int code, String contentType, byte[] bytes) {
            this.code = code;
            this.contentType = contentType == null ? "" : contentType;
            this.bytes = bytes;
        }
    }

    private static FetchResponse fetchPublicHttps(String url, boolean enforcePublic) throws IOException {
        return fetchRaw(url, enforcePublic, null);
    }

    static boolean sameOrigin(URI a, URI b) {
        if (a == null || b == null) return false;
        String sa = a.getScheme() == null ? "" : a.getScheme().toLowerCase(Locale.ROOT);
        String sb = b.getScheme() == null ? "" : b.getScheme().toLowerCase(Locale.ROOT);
        String ha = a.getHost() == null ? "" : a.getHost().toLowerCase(Locale.ROOT);
        String hb = b.getHost() == null ? "" : b.getHost().toLowerCase(Locale.ROOT);
        int pa = a.getPort() != -1 ? a.getPort() : ("https".equals(sa) ? 443 : 80);
        int pb = b.getPort() != -1 ? b.getPort() : ("https".equals(sb) ? 443 : 80);
        return sa.equals(sb) && ha.equals(hb) && pa == pb;
    }

    private static FetchResponse fetchRaw(String initialUrl, boolean enforcePublicHttps, String braveKey) throws IOException {
        String current = initialUrl;
        URI initialOrigin = null;
        if (!enforcePublicHttps) {
            try {
                initialOrigin = new URI(initialUrl);
            } catch (Exception e) {
                throw new SecurityException("malformed SearXNG URL");
            }
        }
        for (int hops = 0; hops <= MAX_REDIRECTS; hops++) {
            if (cancelled) throw new IOException("cancelled");
            InetAddress pinnedAddr = null;
            if (enforcePublicHttps) {
                String err = WebSecurity.validatePublicHttpsUrl(current);
                if (err != null) throw new SecurityException(err);
                String host = WebSecurity.hostOf(current);
                InetAddress[] validated = WebSecurity.resolveAndValidatePublic(host);
                pinnedAddr = validated[0];
            } else {
                String err = WebSecurity.validateSearxngBaseUrl(current);
                if (err != null) throw new SecurityException(err);
                try {
                    if (hops > 0 && !sameOrigin(initialOrigin, new URI(current))) {
                        throw new SecurityException("Cross-origin SearXNG redirect blocked");
                    }
                } catch (SecurityException se) {
                    throw se;
                } catch (Exception e) {
                    throw new SecurityException("malformed redirect URL");
                }
            }

            URL u = new URL(current);
            HttpURLConnection conn = (HttpURLConnection) u.openConnection();
            if (conn instanceof HttpsURLConnection && pinnedAddr != null) {
                HttpsURLConnection https = (HttpsURLConnection) conn;
                https.setSSLSocketFactory(new PinnedIpSslSocketFactory(
                        HttpsURLConnection.getDefaultSSLSocketFactory(), pinnedAddr));
            }
            conn.setInstanceFollowRedirects(false);
            conn.setUseCaches(false);
            conn.setConnectTimeout(TIMEOUT_MS);
            conn.setReadTimeout(TIMEOUT_MS);
            conn.setRequestProperty("User-Agent", AppInfo.USER_AGENT);
            conn.setRequestProperty("Accept", "text/html,application/xhtml+xml,application/json,text/plain;q=0.9");
            conn.setRequestProperty("Accept-Encoding", "gzip");
            // Explicitly no Cookie header; only pass Brave API key to api.search.brave.com on hop 0
            if (braveKey != null && hops == 0 && "api.search.brave.com".equalsIgnoreCase(u.getHost())) {
                conn.setRequestProperty("X-Subscription-Token", braveKey);
            }

            activeConn = conn;
            try {
                if (cancelled) throw new IOException("cancelled");
                int code = conn.getResponseCode();
                if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                    String loc = conn.getHeaderField("Location");
                    if (loc == null || loc.isEmpty()) throw new IOException("Redirect without Location");
                    URI nextUri = u.toURI().resolve(loc);
                    current = nextUri.toString();
                    // Never downgrade HTTPS to HTTP on redirect
                    if (enforcePublicHttps && WebSecurity.validatePublicHttpsUrl(current) != null) {
                        throw new SecurityException("Redirect blocked: " + WebSecurity.validatePublicHttpsUrl(current));
                    }
                    continue;
                }
                if (code < 200 || code >= 300) {
                    throw new HttpStatusException(code);
                }
                long contentLen = conn.getContentLengthLong();
                if (contentLen > MAX_DOWNLOAD_BYTES) {
                    throw new IOException("Response exceeds 2 MB cap");
                }
                String ct = conn.getContentType();
                String enc = conn.getContentEncoding();
                InputStream rawIn = conn.getInputStream();
                byte[] wire = readCapped(rawIn, MAX_DOWNLOAD_BYTES);
                byte[] body;
                if (enc != null && enc.toLowerCase(Locale.ROOT).contains("gzip")) {
                    try (GZIPInputStream gz = new GZIPInputStream(new java.io.ByteArrayInputStream(wire))) {
                        body = readCapped(gz, MAX_DOWNLOAD_BYTES);
                    }
                } else {
                    body = wire;
                }
                return new FetchResponse(code, ct, body);
            } catch (java.net.URISyntaxException e) {
                throw new IOException("Bad redirect URL");
            } finally {
                activeConn = null;
                conn.disconnect();
            }
        }
        throw new IOException("Too many redirects");
    }

    static byte[] readCapped(InputStream in, int maxBytes) throws IOException {
        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        byte[] buf = new byte[16384];
        int total = 0;
        int n;
        while ((n = in.read(buf)) != -1) {
            if (cancelled) throw new IOException("cancelled");
            int take = Math.min(n, maxBytes - total);
            if (take > 0) {
                bos.write(buf, 0, take);
                total += take;
            }
            if (total >= maxBytes) break;
        }
        return bos.toByteArray();
    }

    /**
     * Connects the underlying TCP socket to the pre-validated public IP address while preserving
     * standard TLS SNI and hostname certificate verification for the requested domain (anti-DNS-rebinding).
     */
    private static final class PinnedIpSslSocketFactory extends SSLSocketFactory {
        private final SSLSocketFactory delegate;
        private final InetAddress pinned;

        PinnedIpSslSocketFactory(SSLSocketFactory delegate, InetAddress pinned) {
            this.delegate = delegate;
            this.pinned = pinned;
        }

        @Override public String[] getDefaultCipherSuites() { return delegate.getDefaultCipherSuites(); }
        @Override public String[] getSupportedCipherSuites() { return delegate.getSupportedCipherSuites(); }

        @Override
        public Socket createSocket() throws IOException {
            // Never return an unconnected default socket that could bypass IP validation on connect().
            throw new SecurityException("Unvalidated unconnected socket blocked");
        }

        @Override
        public Socket createSocket(Socket s, String host, int port, boolean autoClose) throws IOException {
            // Android's OkHttp HttpsURLConnection layers TLS over an already-connected plain socket.
            // Re-verify the actual connected peer IP here to block any DNS-rebinding race.
            InetAddress peer = s == null ? null : s.getInetAddress();
            if (peer == null || WebSecurity.isPrivateOrReserved(peer)) {
                if (s != null) {
                    try { s.close(); } catch (IOException ignored) {}
                }
                throw new SecurityException("Blocked private/reserved peer IP on TLS upgrade");
            }
            return delegate.createSocket(s, host, port, autoClose);
        }

        @Override
        public Socket createSocket(String host, int port) throws IOException {
            Socket plain = new Socket();
            plain.connect(new InetSocketAddress(pinned, port), TIMEOUT_MS);
            return delegate.createSocket(plain, host, port, true);
        }

        @Override
        public Socket createSocket(String host, int port, InetAddress localHost, int localPort) throws IOException {
            Socket plain = new Socket();
            plain.bind(new InetSocketAddress(localHost, localPort));
            plain.connect(new InetSocketAddress(pinned, port), TIMEOUT_MS);
            return delegate.createSocket(plain, host, port, true);
        }

        @Override
        public Socket createSocket(InetAddress host, int port) throws IOException {
            Socket plain = new Socket();
            plain.connect(new InetSocketAddress(pinned, port), TIMEOUT_MS);
            return delegate.createSocket(plain, host.getHostName(), port, true);
        }

        @Override
        public Socket createSocket(InetAddress address, int port, InetAddress localAddress, int localPort) throws IOException {
            Socket plain = new Socket();
            plain.bind(new InetSocketAddress(localAddress, localPort));
            plain.connect(new InetSocketAddress(pinned, port), TIMEOUT_MS);
            return delegate.createSocket(plain, address.getHostName(), port, true);
        }
    }
}
