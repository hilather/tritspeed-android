package com.thinkoff.tensorfold;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Pure-Java document chunker for the Local Library (Item 4).
 *
 * Splits extracted PDF, Markdown, and plain-text documents into ~400-token passages while
 * preserving file name, 1-based PDF page number (parsed from {@code --- page N ---} markers),
 * and the nearest Markdown or section heading.
 */
final class LibraryChunker {
    private LibraryChunker() {}

    static final int TARGET_CHUNK_TOKENS = 400;
    static final int MAX_CHUNK_TOKENS = 480;
    static final int OVERLAP_TOKENS = 40;
    static final int MAX_CHUNKS_PER_FILE = 2000;

    private static final Pattern PAGE_MARKER_RE = Pattern.compile("^--- page (\\d{1,7}) ---$");
    private static final Pattern MD_HEADING_RE = Pattern.compile("^#{1,6}\\s+(.+?)\\s*#*$");

    static final class Chunk {
        final String fileUri;
        final String fileName;
        final int page;        // 1-based for PDFs, 0 for non-paginated text/md
        final String heading;
        final String body;
        final int tokens;

        Chunk(String fileUri, String fileName, int page, String heading, String body, int tokens) {
            this.fileUri = fileUri == null ? "" : fileUri;
            this.fileName = DocumentAttachment.sanitizeFileName(fileName);
            this.page = Math.max(0, page);
            this.heading = heading == null ? "" : heading.trim();
            this.body = body == null ? "" : body.trim();
            this.tokens = Math.max(0, tokens);
        }
    }

    /** True if the file extension or MIME type is supported by the local library indexer. */
    static boolean isSupportedLibraryFile(String fileName, String mimeType) {
        String name = fileName == null ? "" : fileName.toLowerCase(Locale.ROOT);
        if (name.endsWith(".pdf") || name.endsWith(".md") || name.endsWith(".markdown")
                || name.endsWith(".txt") || name.endsWith(".csv") || name.endsWith(".tsv")
                || name.endsWith(".json") || name.endsWith(".rst") || name.endsWith(".org")) {
            return true;
        }
        String mime = mimeType == null ? "" : mimeType.toLowerCase(Locale.ROOT);
        return "application/pdf".equals(mime)
                || "text/plain".equals(mime)
                || "text/markdown".equals(mime)
                || "text/csv".equals(mime)
                || "application/json".equals(mime);
    }

    /** Chunks extracted document text into ~400-token passages with page & heading metadata. */
    static List<Chunk> chunkDocument(String fileUri, String fileName, String rawText, boolean isPdf) {
        if (rawText == null || rawText.trim().isEmpty()) return Collections.emptyList();
        String norm = DocumentAttachment.normalizeLineEndings(rawText);
        String cleanName = DocumentAttachment.sanitizeFileName(fileName);

        List<PageSlice> slices = isPdf ? splitPdfPages(norm) : Collections.singletonList(new PageSlice(0, norm));
        List<Chunk> out = new ArrayList<>();
        String currentHeading = "";

        for (PageSlice slice : slices) {
            if (out.size() >= MAX_CHUNKS_PER_FILE) break;
            String pageText = slice.text.trim();
            if (pageText.isEmpty()) continue;

            List<String> paragraphs = splitParagraphs(pageText);
            StringBuilder buf = new StringBuilder();
            String chunkHeading = currentHeading;
            int bufTokens = 0;

            for (String para : paragraphs) {
                if (out.size() >= MAX_CHUNKS_PER_FILE) break;
                String detected = detectHeading(para);
                if (detected != null) {
                    // Flush before a new major heading if we already have substantial content.
                    if (bufTokens >= TARGET_CHUNK_TOKENS / 2) {
                        emitChunk(out, fileUri, cleanName, slice.page, chunkHeading, buf.toString());
                        buf.setLength(0);
                        bufTokens = 0;
                    }
                    currentHeading = detected;
                    if (buf.length() == 0) chunkHeading = currentHeading;
                }

                int pTok = ContextWindow.estimateTokensFallback(para);
                if (pTok > MAX_CHUNK_TOKENS) {
                    // Flush current buffer first, then slice the oversized paragraph cleanly.
                    if (buf.length() > 0) {
                        emitChunk(out, fileUri, cleanName, slice.page, chunkHeading, buf.toString());
                        buf.setLength(0);
                        bufTokens = 0;
                    }
                    for (String piece : splitLargeParagraph(para, TARGET_CHUNK_TOKENS, OVERLAP_TOKENS)) {
                        if (out.size() >= MAX_CHUNKS_PER_FILE) break;
                        emitChunk(out, fileUri, cleanName, slice.page, currentHeading, piece);
                    }
                    chunkHeading = currentHeading;
                    continue;
                }

                if (buf.length() > 0 && bufTokens + pTok > TARGET_CHUNK_TOKENS) {
                    String finished = buf.toString();
                    emitChunk(out, fileUri, cleanName, slice.page, chunkHeading, finished);
                    // Keep a small tail overlap for boundary continuity.
                    String overlap = tailOverlap(finished, OVERLAP_TOKENS);
                    buf.setLength(0);
                    if (!overlap.isEmpty()) {
                        buf.append(overlap);
                        bufTokens = ContextWindow.estimateTokensFallback(overlap);
                    } else {
                        bufTokens = 0;
                    }
                    chunkHeading = currentHeading;
                }

                if (buf.length() > 0) buf.append("\n\n");
                buf.append(para);
                bufTokens += pTok;
            }

            if (buf.length() > 0 && out.size() < MAX_CHUNKS_PER_FILE) {
                emitChunk(out, fileUri, cleanName, slice.page, chunkHeading, buf.toString());
            }
        }
        return out;
    }

    private static void emitChunk(List<Chunk> out, String fileUri, String fileName, int page,
                                  String heading, String body) {
        String trimmed = body == null ? "" : body.trim();
        if (trimmed.isEmpty()) return;
        int tok = ContextWindow.estimateTokensFallback(trimmed);
        out.add(new Chunk(fileUri, fileName, page, heading, trimmed, tok));
    }

    private static final class PageSlice {
        final int page;
        final String text;
        PageSlice(int page, String text) { this.page = page; this.text = text; }
    }

    private static List<PageSlice> splitPdfPages(String text) {
        String[] lines = text.split("\n", -1);
        List<PageSlice> pages = new ArrayList<>();
        int curPage = 1;
        StringBuilder sb = new StringBuilder();
        boolean sawMarker = false;
        for (String line : lines) {
            Matcher m = PAGE_MARKER_RE.matcher(line.trim());
            if (m.matches()) {
                int parsedPage = curPage;
                try {
                    parsedPage = Math.max(1, Integer.parseInt(m.group(1)));
                } catch (NumberFormatException ignored) {
                    if (sb.length() > 0) sb.append('\n');
                    sb.append(line);
                    continue;
                }
                if (sb.length() > 0) {
                    String pre = sb.toString().trim();
                    if (!pre.isEmpty()) {
                        pages.add(new PageSlice(sawMarker ? curPage : 1, pre));
                    }
                    sb.setLength(0);
                }
                curPage = parsedPage;
                sawMarker = true;
            } else {
                if (sb.length() > 0) sb.append('\n');
                sb.append(line);
            }
        }
        if (sb.length() > 0) {
            String rem = sb.toString().trim();
            if (!rem.isEmpty()) {
                pages.add(new PageSlice(sawMarker ? curPage : 1, rem));
            }
        }
        return pages;
    }

    private static List<String> splitParagraphs(String text) {
        String[] raw = text.split("\\n\\s*\\n+");
        List<String> out = new ArrayList<>(raw.length);
        for (String p : raw) {
            String t = p.trim();
            if (!t.isEmpty()) out.add(t);
        }
        return out;
    }

    static String detectHeading(String paragraph) {
        if (paragraph == null || paragraph.isEmpty()) return null;
        int nl = paragraph.indexOf('\n');
        String firstLine = (nl >= 0 ? paragraph.substring(0, nl) : paragraph).trim();
        if (firstLine.isEmpty() || firstLine.length() > 120) return null;
        Matcher m = MD_HEADING_RE.matcher(firstLine);
        if (m.matches()) return m.group(1).trim();
        // Numbered section heading in PDFs, e.g. "3.2 Expert Pruning Results" (either standalone or first line before body)
        if (firstLine.matches("^\\d+(?:\\.\\d+){0,3}\\s+[A-Z][A-Za-z0-9 ,:\\-()]{3,80}$")
                && !firstLine.endsWith(".")) {
            return firstLine;
        }
        return null;
    }

    private static List<String> splitLargeParagraph(String para, int targetTokens, int overlapTokens) {
        List<String> parts = new ArrayList<>();
        int n = para.length();
        int start = 0;
        while (start < n) {
            // Find max end index whose estimated token count stays within targetTokens (handles CJK & emoji cleanly).
            int end = advanceByTokens(para, start, targetTokens);
            if (end < n) {
                int minCut = advanceByTokens(para, start, Math.max(1, targetTokens / 2));
                int cut = findNiceCut(para, Math.max(start + 1, minCut), end);
                if (cut > start) end = cut;
            }
            end = avoidSurrogateSplit(para, start, end);
            if (end <= start) end = Math.min(n, start + Character.charCount(para.codePointAt(start)));
            String piece = para.substring(start, end).trim();
            if (!piece.isEmpty()) parts.add(piece);
            if (end >= n) break;
            int nextStart = retreatByTokens(para, start, end, overlapTokens);
            nextStart = Math.max(start + 1, nextStart);
            // Align nextStart to a word boundary when spaces exist.
            int sp = para.indexOf(' ', nextStart);
            if (sp > nextStart && sp < end) nextStart = sp + 1;
            nextStart = avoidSurrogateSplit(para, start + 1, nextStart);
            start = nextStart;
        }
        return parts;
    }

    /** Advances from {@code start} until estimated tokens reaches {@code targetTokens}. */
    private static int advanceByTokens(String s, int start, int targetTokens) {
        int n = s.length();
        if (start >= n) return n;
        int maxByLatin = Math.min(n, start + (int) Math.ceil(targetTokens * ContextWindow.FALLBACK_CHARS_PER_TOKEN) + 16);
        // Quick path: if the full Latin-sized window fits within targetTokens, use it.
        if (ContextWindow.estimateTokensFallback(s.substring(start, maxByLatin)) <= targetTokens) {
            return maxByLatin;
        }
        // Binary search in [start+1, maxByLatin] for CJK/wide-script dense text.
        int lo = start + 1, hi = maxByLatin;
        while (lo < hi) {
            int mid = (lo + hi + 1) >>> 1;
            int tok = ContextWindow.estimateTokensFallback(s.substring(start, mid));
            if (tok <= targetTokens) lo = mid;
            else hi = mid - 1;
        }
        return lo;
    }

    /** Walks backward from {@code end} by approximately {@code overlapTokens} tokens. */
    private static int retreatByTokens(String s, int floor, int end, int overlapTokens) {
        if (overlapTokens <= 0 || end <= floor) return end;
        int minIdx = Math.max(floor, end - (int) Math.ceil(overlapTokens * ContextWindow.FALLBACK_CHARS_PER_TOKEN) - 8);
        if (ContextWindow.estimateTokensFallback(s.substring(minIdx, end)) <= overlapTokens) {
            return minIdx;
        }
        int lo = minIdx, hi = end;
        while (lo < hi) {
            int mid = (lo + hi) >>> 1;
            int tok = ContextWindow.estimateTokensFallback(s.substring(mid, end));
            if (tok <= overlapTokens) hi = mid;
            else lo = mid + 1;
        }
        return lo;
    }

    private static int avoidSurrogateSplit(String s, int minIdx, int idx) {
        if (idx > minIdx && idx < s.length()
                && Character.isLowSurrogate(s.charAt(idx))
                && Character.isHighSurrogate(s.charAt(idx - 1))) {
            return idx - 1;
        }
        return idx;
    }

    private static int findNiceCut(String s, int minIdx, int maxIdx) {
        for (int i = maxIdx; i >= minIdx; i--) {
            char c = s.charAt(i - 1);
            if (c == '\n' || c == '.' || c == '!' || c == '?' || c == '。' || c == '！' || c == '？') return i;
        }
        for (int i = maxIdx; i >= minIdx; i--) {
            if (Character.isWhitespace(s.charAt(i - 1))) return i;
        }
        return maxIdx;
    }

    private static String tailOverlap(String text, int overlapTokens) {
        if (text == null || text.isEmpty() || overlapTokens <= 0) return "";
        int start = retreatByTokens(text, 0, text.length(), overlapTokens);
        if (start <= 0) return text.trim();
        int sp = text.indexOf(' ', start);
        if (sp >= 0 && sp < text.length() - 1) start = sp + 1;
        start = avoidSurrogateSplit(text, 0, start);
        return text.substring(start).trim();
    }
}
