package com.thinkoff.tensorfold;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Pure-Java helpers for Share-to-App (Item 3):
 *  - Detects shared public HTTPS URLs (including Wikipedia/MDN balanced parentheses & Chrome title+URL shares)
 *  - Quotes selected text from ACTION_PROCESS_TEXT
 *  - Formats multi-file and multi-screenshot attachments for model prompts and chip labels
 */
final class ShareHelper {
    private ShareHelper() {}

    static final int MAX_SHARED_ITEMS = 8;
    static final long MAX_BATCH_BYTES = 40L * 1024L * 1024L; // 40 MB combined cap across a shared batch

    private static final Pattern ANY_URL_RE = Pattern.compile("(?i)https?://[^\\s<>\"']+");

    static final class SharedLink {
        final String title;
        final String url;

        SharedLink(String title, String url) {
            this.title = title == null ? "" : title.trim();
            this.url = url;
        }
    }

    /**
     * Extracts a shared public HTTPS URL when the shared text is a bare link or a short browser
     * title + link (e.g. Chrome's Share sheet). Returns null for multi-sentence prose, multiple URLs,
     * or unsafe/non-HTTPS URLs. Preserves balanced parentheses in URLs like Wikipedia articles.
     */
    static SharedLink extractSharedUrl(String subject, String rawText) {
        if (rawText == null) return null;
        String text = rawText.trim();
        if (text.isEmpty() || text.length() > 2500) return null;

        Matcher m = ANY_URL_RE.matcher(text);
        if (!m.find()) return null;
        int matchStart = m.start();
        int matchEnd = m.end();
        String rawUrl = trimTrailingPunctuation(m.group());
        // If there is a second URL (http:// or https://), treat the whole string as plain text.
        if (m.find()) return null;

        if (WebSecurity.validatePublicHttpsUrl(rawUrl) != null) return null;
        String normUrl = WebSecurity.normalizeUrl(rawUrl);
        if (normUrl == null) return null;

        String remainder = (text.substring(0, matchStart) + " " + text.substring(matchEnd))
                .replace('\r', '\n').trim();
        remainder = remainder.replaceAll("[\\s\\-–—:|]+$", "").replaceAll("^[\\s\\-–—:|]+", "").trim();
        if (remainder.length() > 240) return null;
        if (remainder.indexOf('\n') >= 0) {
            String[] lines = remainder.split("\n+");
            if (lines.length > 2) return null;
            remainder = String.join(" ", lines).replaceAll("\\s+", " ").trim();
        }
        if (remainder.matches(".*[.!?]\\s+\\S.*")) return null;

        String title = remainder;
        if (title.isEmpty() && subject != null) {
            title = subject.replaceAll("\\s+", " ").trim();
        }
        if (title.length() > 160) title = title.substring(0, 159).trim() + "…";
        return new SharedLink(title, normUrl);
    }

    static String trimTrailingPunctuation(String url) {
        String s = url;
        while (s.length() > 8) {
            char last = s.charAt(s.length() - 1);
            if (last == '.' || last == ',' || last == ';' || last == ':' || last == '!' || last == '?' || last == ']') {
                s = s.substring(0, s.length() - 1);
            } else if (last == ')' && countChar(s, ')') > countChar(s, '(')) {
                s = s.substring(0, s.length() - 1);
            } else {
                break;
            }
        }
        return s;
    }

    private static int countChar(String s, char target) {
        int n = 0;
        for (int i = 0; i < s.length(); i++) if (s.charAt(i) == target) n++;
        return n;
    }

    /** Formats text selected via ACTION_PROCESS_TEXT as a Markdown block quote with cursor ready below. */
    static String quoteSelection(String rawSelection) {
        if (rawSelection == null) return "";
        String norm = DocumentAttachment.normalizeLineEndings(rawSelection).trim();
        if (norm.isEmpty()) return "";
        String[] lines = norm.split("\n", -1);
        StringBuilder sb = new StringBuilder(norm.length() + lines.length * 2 + 4);
        for (int i = 0; i < lines.length; i++) {
            if (i > 0) sb.append('\n');
            sb.append("> ").append(lines[i]);
        }
        sb.append("\n\n");
        return sb.toString();
    }

    /** Joins multiple documents cleanly without <file> tags (for trimming or previewing). */
    static String joinRawDocuments(List<DocumentAttachment.Extracted> docs) {
        if (docs == null || docs.isEmpty()) return "";
        if (docs.size() == 1) {
            DocumentAttachment.Extracted d = docs.get(0);
            return d == null ? "" : d.text;
        }
        StringBuilder sb = new StringBuilder();
        for (DocumentAttachment.Extracted d : docs) {
            if (d == null) continue;
            if (sb.length() > 0) sb.append("\n\n");
            sb.append("=== ").append(d.fileName).append(" ===\n").append(d.text);
        }
        return sb.toString();
    }

    /** Formats 1 or more attached documents + optional user prompt into a single user message string. */
    static String formatDocumentsForModel(List<DocumentAttachment.Extracted> docs, String userPrompt) {
        if (docs == null || docs.isEmpty()) return userPrompt == null ? "" : userPrompt.trim();
        StringBuilder sb = new StringBuilder();
        int count = 0;
        for (DocumentAttachment.Extracted d : docs) {
            if (d == null) continue;
            if (count > 0) sb.append("\n\n");
            sb.append(DocumentAttachment.formatForModel(d.fileName, d.pageCount, d.text, ""));
            count++;
        }
        String user = userPrompt == null ? "" : userPrompt.trim();
        if (!user.isEmpty()) {
            if (sb.length() > 0) sb.append("\n\n");
            sb.append(user);
        }
        return sb.toString();
    }

    /**
     * Builds an OpenAI-format multimodal user message JSON supporting multiple images,
     * optional document attachments, and user text (always appending a text part for engine parity).
     */
    static JSONObject buildMultiAttachmentUserMessage(List<ImageAttachment.Prepared> images,
                                                      List<DocumentAttachment.Extracted> docs,
                                                      String userPrompt) throws JSONException {
        String textBody = formatDocumentsForModel(docs, userPrompt);
        if (images == null || images.isEmpty()) {
            return new JSONObject().put("role", "user").put("content", textBody);
        }
        JSONArray parts = new JSONArray();
        for (ImageAttachment.Prepared img : images) {
            if (img == null) continue;
            parts.put(new JSONObject()
                    .put("type", "image")
                    .put("rgb_path", img.rgbPath)
                    .put("width", img.width)
                    .put("height", img.height));
        }
        if (parts.length() == 0) {
            return new JSONObject().put("role", "user").put("content", textBody);
        }
        parts.put(new JSONObject().put("type", "text").put("text", textBody));
        return new JSONObject().put("role", "user").put("content", parts);
    }

    /** Builds a concise summary chip label for single or multiple pending attachments. */
    static String chipSummary(List<DocumentAttachment.Extracted> docs, int totalDocTokens,
                              List<ImageAttachment.Prepared> images) {
        int docCount = docs == null ? 0 : docs.size();
        int imgCount = images == null ? 0 : images.size();
        int imgTokens = 0;
        if (images != null) {
            for (ImageAttachment.Prepared img : images) if (img != null) imgTokens += img.tokenCount;
        }
        if (docCount == 1 && imgCount == 0) {
            DocumentAttachment.Extracted d = docs.get(0);
            return DocumentAttachment.chipLabel(d.fileName, d.pageCount, totalDocTokens);
        }
        if (imgCount == 1 && docCount == 0) {
            return images.get(0).chipLabel();
        }
        StringBuilder sb = new StringBuilder();
        if (imgCount > 0) {
            sb.append(imgCount).append(imgCount == 1 ? " image" : " images");
        }
        if (docCount > 0) {
            if (sb.length() > 0) sb.append(" + ");
            if (docCount == 1) {
                sb.append(docs.get(0).fileName);
            } else {
                sb.append(docCount).append(" files");
            }
        }
        int totalTok = totalDocTokens + imgTokens;
        if (totalTok > 0) {
            sb.append(" · ~").append(ContextWindow.formatCount(totalTok)).append(" tokens");
        }
        return sb.toString();
    }

    /** Returns true when a shared batch exceeds the active window's safe prompt budget. */
    static boolean needsWindowWarning(int estimatedTokens, int currentWindow, boolean thinkingOn) {
        return !ContextWindow.fitsWindow(estimatedTokens, currentWindow, thinkingOn);
    }
}
