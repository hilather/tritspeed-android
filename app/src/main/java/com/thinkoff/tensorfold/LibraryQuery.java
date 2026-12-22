package com.thinkoff.tensorfold;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Pure-Java FTS5 query builder, Okapi BM25 fallback ranker, and prompt-budgeted result formatter
 * for Local Library search (Item 4).
 */
final class LibraryQuery {
    private LibraryQuery() {}

    static final int DEFAULT_TOP_PASSAGES = 5;
    private static final int MAX_QUERY_TERMS = 12;

    private static final Set<String> STOP_WORDS = new HashSet<>(Arrays.asList(
            "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
            "have", "has", "had", "what", "when", "where", "which", "who", "how", "why",
            "did", "does", "about", "into", "your", "our", "their", "there", "been", "being",
            "say", "said", "tell", "show", "find", "can", "could", "would", "should", "not"
    ));

    static final class PassageHit {
        final String fileUri;
        final String fileName;
        final int page;
        final String heading;
        final String body;
        final double score;

        PassageHit(String fileUri, String fileName, int page, String heading, String body, double score) {
            this.fileUri = fileUri == null ? "" : fileUri;
            this.fileName = DocumentAttachment.sanitizeFileName(fileName);
            this.page = Math.max(0, page);
            this.heading = heading == null ? "" : heading.trim();
            this.body = body == null ? "" : body.trim();
            this.score = score;
        }
    }

    /** Extracts clean lowercase search terms from raw text (Unicode letters/digits, length >= 2). */
    static List<String> tokenize(String raw) {
        if (raw == null || raw.isEmpty()) return Collections.emptyList();
        List<String> all = new ArrayList<>();
        StringBuilder cur = new StringBuilder();
        for (int i = 0; i < raw.length(); i++) {
            char c = raw.charAt(i);
            if (Character.isLetterOrDigit(c)) {
                cur.append(Character.toLowerCase(c));
            } else if (cur.length() > 0) {
                if (cur.length() >= 2) all.add(cur.toString());
                cur.setLength(0);
            }
        }
        if (cur.length() >= 2) all.add(cur.toString());
        return all;
    }

    /**
     * Builds a syntax-safe SQLite FTS5 {@code MATCH} query string from arbitrary user/model input.
     * Quotes every term so FTS5 operators (AND/OR/NOT/NEAR), colons, hyphens, and quotes can never
     * trigger a SQLite syntax error. Returns empty string if no searchable terms remain.
     */
    static String buildFts5Query(String rawQuery) {
        List<String> rawTerms = tokenize(rawQuery);
        if (rawTerms.isEmpty()) return "";

        LinkedHashSet<String> filtered = new LinkedHashSet<>();
        for (String t : rawTerms) {
            if (!STOP_WORDS.contains(t)) filtered.add(t);
        }
        // If all terms were stop words (e.g. "what was that"), fall back to keeping them.
        if (filtered.isEmpty()) filtered.addAll(rawTerms);

        StringBuilder sb = new StringBuilder();
        int count = 0;
        for (String t : filtered) {
            if (count >= MAX_QUERY_TERMS) break;
            if (count > 0) sb.append(" OR ");
            String safe = t.replace("\"", "");
            sb.append('"').append(safe).append('"');
            if (safe.length() >= 4) sb.append('*');
            count++;
        }
        return sb.toString();
    }

    /**
     * Pure-Java Okapi BM25 ranker (k1=1.5, b=0.75) used both as a fallback if a device lacks
     * SQLite FTS5 and for host JVM verification of ranking behavior.
     * Tracks only query-term frequencies per chunk ({@code int[n][numQueryTerms]}) rather than full
     * per-document HashMaps so large fallback corpora stay well under ~1 MB RAM.
     */
    static List<PassageHit> rankBm25(String rawQuery, List<LibraryChunker.Chunk> corpus, int limit) {
        if (corpus == null || corpus.isEmpty() || limit <= 0) return Collections.emptyList();
        List<String> qList = extractQueryTerms(rawQuery);
        if (qList.isEmpty()) return Collections.emptyList();

        int n = corpus.size();
        int qCount = qList.size();
        String[] qArr = qList.toArray(new String[0]);
        int[][] termFreqs = new int[n][qCount];
        int[] docLens = new int[n];
        int[] df = new int[qCount];
        long totalLen = 0;

        for (int i = 0; i < n; i++) {
            LibraryChunker.Chunk ch = corpus.get(i);
            String combined = ch.fileName + " " + ch.heading + " " + ch.heading + " " + ch.body;
            int len = countQueryTermFreqs(combined, qArr, termFreqs[i]);
            docLens[i] = Math.max(1, len);
            totalLen += docLens[i];
            for (int j = 0; j < qCount; j++) {
                if (termFreqs[i][j] > 0) df[j]++;
            }
        }

        double avgdl = Math.max(1.0, totalLen / (double) n);
        final double k1 = 1.5;
        final double b = 0.75;
        List<PassageHit> scored = new ArrayList<>();

        for (int i = 0; i < n; i++) {
            double score = 0.0;
            for (int j = 0; j < qCount; j++) {
                int f = termFreqs[i][j];
                if (f <= 0) continue;
                int docFreq = df[j];
                double idf = Math.log(1.0 + (n - docFreq + 0.5) / (docFreq + 0.5));
                double denom = f + k1 * (1.0 - b + b * (docLens[i] / avgdl));
                score += idf * (f * (k1 + 1.0) / denom);
            }
            if (score > 0.0) {
                LibraryChunker.Chunk ch = corpus.get(i);
                scored.add(new PassageHit(ch.fileUri, ch.fileName, ch.page, ch.heading, ch.body, score));
            }
        }

        scored.sort(Comparator.comparingDouble((PassageHit h) -> h.score).reversed());
        return scored.size() <= limit ? scored : new ArrayList<>(scored.subList(0, limit));
    }

    /** Extracts deduplicated, stop-word-filtered query terms capped at {@link #MAX_QUERY_TERMS}. */
    static List<String> extractQueryTerms(String rawQuery) {
        List<String> rawTerms = tokenize(rawQuery);
        if (rawTerms.isEmpty()) return Collections.emptyList();
        LinkedHashSet<String> filtered = new LinkedHashSet<>();
        for (String t : rawTerms) if (!STOP_WORDS.contains(t)) filtered.add(t);
        if (filtered.isEmpty()) filtered.addAll(rawTerms);
        List<String> out = new ArrayList<>(Math.min(MAX_QUERY_TERMS, filtered.size()));
        for (String t : filtered) {
            out.add(t);
            if (out.size() >= MAX_QUERY_TERMS) break;
        }
        return out;
    }

    /**
     * Counts exact + prefix (len >= 4) matches for each query term in a single streaming pass
     * without allocating a per-document token list or HashMap. Returns total document token count.
     */
    static int countQueryTermFreqs(String text, String[] qTerms, int[] outFreqs) {
        if (text == null || text.isEmpty()) return 0;
        int totalToks = 0;
        StringBuilder cur = new StringBuilder();
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (Character.isLetterOrDigit(c)) {
                cur.append(Character.toLowerCase(c));
            } else if (cur.length() > 0) {
                if (cur.length() >= 2) {
                    totalToks++;
                    matchToken(cur.toString(), qTerms, outFreqs);
                }
                cur.setLength(0);
            }
        }
        if (cur.length() >= 2) {
            totalToks++;
            matchToken(cur.toString(), qTerms, outFreqs);
        }
        return totalToks;
    }

    private static void matchToken(String tok, String[] qTerms, int[] outFreqs) {
        for (int j = 0; j < qTerms.length; j++) {
            String q = qTerms[j];
            if (q.length() >= 4 ? tok.startsWith(q) : tok.equals(q)) {
                outFreqs[j]++;
            }
        }
    }

    /** Formats a local library source label as "file.pdf p. 12" or "notes.md". */
    static String formatSourceLabel(String fileName, int page) {
        String name = WebSecurity.sanitizeUntrustedText(DocumentAttachment.sanitizeFileName(fileName))
                .replace('\n', ' ').trim();
        if (name.isEmpty()) name = "document.txt";
        return page > 0 ? (name + " p. " + page) : name;
    }

    /**
     * Formats up to {@link #DEFAULT_TOP_PASSAGES} library hits into a strictly prompt-budgeted,
     * nonce-wrapped tool result with {@code [n]} source numbers registered in {@code guard},
     * marking the turn local-tainted against prompt injection inside PDFs/documents.
     */
    static AgentTools.Result formatPassagesForModel(String query, List<PassageHit> hits,
                                                    int maxTotalChars, WebSecurity.TurnGuard guard) {
        String q = WebSecurity.sanitizeUntrustedText(query == null ? "" : query).replaceAll("\\s+", " ").trim();
        if (hits == null || hits.isEmpty()) {
            return new AgentTools.Result("No matching passages found in your local library for: " + q,
                    "📚 Library: nothing found for \"" + q + "\"", true);
        }

        int totalBudget = WebTools.clampMaxChars(maxTotalChars);
        String headerLine = "Local library passages for \"" + q + "\" (cite as [n]):";
        // Reserve exact overhead for wrapUntrustedLibrary() markers (~130 chars) + header.
        final int wrapperOverhead = 140 + headerLine.length();
        int remaining = Math.max(80, totalBudget - wrapperOverhead);

        int limit = Math.min(DEFAULT_TOP_PASSAGES, hits.size());
        StringBuilder passages = new StringBuilder();

        int kept = 0;
        for (int i = 0; i < limit; i++) {
            if (remaining < 60) break;
            PassageHit h = hits.get(i);
            String label = formatSourceLabel(h.fileName, h.page);
            WebSecurity.Source src = guard != null
                    ? guard.registerLocalSource(h.fileUri, h.fileName, h.page)
                    : (WebSecurity.Source.isSafeLibraryUri(h.fileUri)
                        ? new WebSecurity.Source(i + 1, label, "library", h.fileUri, true, "library", h.page)
                        : null);
            if (src == null) continue; // never invent a fallback [n] that could collide with web sources

            StringBuilder entryHead = new StringBuilder();
            if (passages.length() > 0) entryHead.append('\n');
            entryHead.append('[').append(src.number).append("] ").append(label);
            String cleanHeading = WebSecurity.sanitizeUntrustedText(h.heading).replace('\n', ' ').trim();
            if (!cleanHeading.isEmpty()) {
                entryHead.append(" — ").append(cleanHeading);
            }
            entryHead.append('\n');

            if (entryHead.length() + 40 > remaining) break;
            int bodyAvail = remaining - entryHead.length() - 1;
            int share = Math.min(bodyAvail, Math.max(60, bodyAvail / Math.max(1, limit - i)));
            String body = WebSecurity.sanitizeUntrustedText(h.body).trim();
            if (body.length() > share) {
                int cutAt = Math.max(20, share - 6);
                if (cutAt > body.length()) cutAt = body.length();
                body = body.substring(0, cutAt).trim() + "\n[cut]";
            }

            passages.append(entryHead).append(body).append('\n');
            remaining = Math.max(0, remaining - entryHead.length() - body.length() - 1);
            kept++;
        }

        if (kept == 0) {
            return new AgentTools.Result("No valid readable passages found in your local library for: " + q,
                    "📚 Library: nothing found for \"" + q + "\"", true);
        }
        if (guard != null) {
            guard.markLocalTainted();
        }
        String wrapped = WebSecurity.wrapUntrustedLibrary(headerLine, passages.toString());
        String shown = "📚 Library: " + kept + (kept == 1 ? " passage" : " passages") + " for \"" + q + "\"";
        return new AgentTools.Result(wrapped, shown, true);
    }
}
