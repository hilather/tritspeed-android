package com.thinkoff.tensorfold;

import org.json.JSONArray;
import org.json.JSONObject;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

/**
 * Pure-Java context window policy, KV memory math, reply-room budgeting, wait-time estimation,
 * fallback token counting (1 token per 3.6 chars + image tokens), and document trim-to-fit.
 */
final class ContextWindow {
    private ContextWindow() {}

    static final int[] CHOICES = {4096, 8192, 16384, 32768};
    static final int DEFAULT_WINDOW = 4096;
    static final int MAX_WINDOW = 32768;

    static final int MIN_REPLY_NORMAL = 512;
    static final int MIN_REPLY_THINKING = 1500;

    static final double FALLBACK_CHARS_PER_TOKEN = 3.6;
    static final double DEFAULT_PROMPT_TPS = 20.0;
    static final double RELOAD_OVERHEAD_SECS = 20.0;
    static final int SPEED_HISTORY_SIZE = 5;

    /** Snaps any stored or requested window to a valid choice, defaulting to 4,096. */
    static int normalize(int ctx) {
        for (int c : CHOICES) {
            if (c == ctx) return c;
        }
        return DEFAULT_WINDOW;
    }

    /**
     * Engine KV cache size in MiB for a given context window (11 attention layers x 2 KV heads x 256 x K/V x f16;
     * default 22,528 bytes/token = 22 KiB/token -> 4,096: 88 MiB, 8,192: 176 MiB, 16,384: 352 MiB, 32,768: 704 MiB).
     */
    static int kvCacheMb(int window, int kvBytesPerToken) {
        if (window <= 0) return 0;
        int bpt = kvBytesPerToken > 0 ? kvBytesPerToken : EngineCaps.DEFAULT_KV_BYTES_PER_TOKEN;
        long bytes = (long) window * (long) bpt;
        return (int) ((bytes + (1024L * 1024L) - 1L) / (1024L * 1024L));
    }

    /** Extra KV cache MB above the 4,096 baseline (subtracted from available RAM before sizing expert cache). */
    static int extraKvMb(int window, int kvBytesPerToken) {
        if (window <= DEFAULT_WINDOW) return 0;
        return Math.max(0, kvCacheMb(window, kvBytesPerToken) - kvCacheMb(DEFAULT_WINDOW, kvBytesPerToken));
    }

    static int minReplyRoom(boolean thinkingOn) {
        return thinkingOn ? MIN_REPLY_THINKING : MIN_REPLY_NORMAL;
    }

    /** Reply tokens allowed for a turn: min(maxReply, window - promptTokens), clamped >= 0. */
    static int replyRoom(int window, int promptTokens, int maxReply) {
        int avail = window - Math.max(0, promptTokens);
        if (avail <= 0) return 0;
        return Math.min(maxReply, avail);
    }

    /** True if promptTokens fits in {@code window} while preserving the required minimum reply room. */
    static boolean fitsWindow(int promptTokens, int window, boolean thinkingOn) {
        return promptTokens >= 0 && (long) promptTokens + minReplyRoom(thinkingOn) <= window;
    }

    /**
     * Picks the smallest window choice in {@link #CHOICES} (and <= {@code maxCtxLimit}) that fits
     * {@code promptTokens + minReplyRoom(thinkingOn)}, or -1 if even the largest window cannot fit it.
     */
    static int chooseWindow(int promptTokens, boolean thinkingOn, int maxCtxLimit) {
        int lim = Math.max(DEFAULT_WINDOW, maxCtxLimit);
        long needed = (long) Math.max(0, promptTokens) + minReplyRoom(thinkingOn);
        for (int w : CHOICES) {
            if (w <= lim && w >= needed) return w;
        }
        return -1;
    }

    /**
     * Fallback token count until {@code tf_vk_count_tokens} lands in the engine:
     * 1 token per 3.6 Latin/ASCII characters, and 1 token per wide/CJK/emoji code point.
     */
    static int estimateTokensFallback(String text) {
        if (text == null || text.isEmpty()) return 0;
        int narrow = 0, wide = 0;
        for (int i = 0; i < text.length(); ) {
            int cp = text.codePointAt(i);
            i += Character.charCount(cp);
            if (cp < 0x0250 || (cp >= 0x2000 && cp < 0x2E80)) narrow++;
            else wide++;
        }
        int narrowTok = narrow == 0 ? 0 : (int) Math.ceil(narrow / FALLBACK_CHARS_PER_TOKEN);
        return narrowTok + wide;
    }

    /** Estimates tokens for a single OpenAI-format message (string or multimodal content array). */
    static int estimateMessageTokensFallback(JSONObject msg, int imageMultiple) {
        if (msg == null) return 0;
        int mult = Math.max(1, imageMultiple);
        int total = 8; // role / chat-template overhead
        Object content = msg.opt("content");
        if (content instanceof String) {
            total += estimateTokensFallback((String) content);
        } else if (content instanceof JSONArray) {
            JSONArray parts = (JSONArray) content;
            for (int i = 0; i < parts.length(); i++) {
                JSONObject p = parts.optJSONObject(i);
                if (p == null) continue;
                String type = p.optString("type", "");
                if ("image".equals(type)) {
                    int w = p.optInt("width", 0);
                    int h = p.optInt("height", 0);
                    total += ImageAttachment.imageTokenCount(w, h, mult) + 2; // vision_start + vision_end
                } else if ("text".equals(type)) {
                    total += estimateTokensFallback(p.optString("text", ""));
                }
            }
        }
        JSONArray calls = msg.optJSONArray("tool_calls");
        if (calls != null) {
            total += estimateTokensFallback(calls.toString());
        }
        return total;
    }

    /** Estimates total prompt tokens for a full messages array. */
    static int estimateMessagesTokensFallback(JSONArray messages, int imageMultiple) {
        if (messages == null) return 0;
        int sum = 4; // assistant generation prompt suffix
        for (int i = 0; i < messages.length(); i++) {
            sum += estimateMessageTokensFallback(messages.optJSONObject(i), imageMultiple);
        }
        return sum;
    }

    /** Wait estimate in seconds: promptTokens / promptSpeedTps + (20 s reload when raising window). */
    static long estimateWaitSeconds(int promptTokens, double promptSpeedTps, boolean includesReload) {
        double speed = (Double.isFinite(promptSpeedTps) && promptSpeedTps >= 1.0)
                ? promptSpeedTps : DEFAULT_PROMPT_TPS;
        double secs = Math.max(0, promptTokens) / speed + (includesReload ? RELOAD_OVERHEAD_SECS : 0.0);
        return Math.max(1L, Math.round(secs));
    }

    /** Formats wait seconds as "about N seconds" up to 90 s, and "about N minute(s)" above 90 s. */
    static String formatWait(long seconds) {
        long s = Math.max(1L, seconds);
        if (s <= 90L) {
            return "about " + s + (s == 1L ? " second" : " seconds");
        }
        long mins = Math.max(2L, Math.round(s / 60.0));
        return "about " + mins + " minutes";
    }

    /** Formats an integer with US grouping commas (e.g. 16,384). */
    static String formatCount(long n) {
        return String.format(Locale.US, "%,d", n);
    }

    /**
     * Tracks the last 5 measured prompt-reading speeds (tok/s) and returns their median,
     * or {@link #DEFAULT_PROMPT_TPS} (20 tok/s) when there is no history.
     */
    static final class PromptSpeedTracker {
        private final double[] samples;
        private int count;

        PromptSpeedTracker() {
            this.samples = new double[SPEED_HISTORY_SIZE];
            this.count = 0;
        }

        synchronized void record(double tps) {
            if (!Double.isFinite(tps) || tps < 0.5 || tps > 5000.0) return;
            if (count < samples.length) {
                samples[count++] = tps;
            } else {
                System.arraycopy(samples, 1, samples, 0, samples.length - 1);
                samples[samples.length - 1] = tps;
            }
        }

        synchronized double medianTps() {
            if (count == 0) return DEFAULT_PROMPT_TPS;
            double[] copy = Arrays.copyOf(samples, count);
            Arrays.sort(copy);
            int mid = count / 2;
            return (count % 2 == 1) ? copy[mid] : 0.5 * (copy[mid - 1] + copy[mid]);
        }

        synchronized int size() {
            return count;
        }

        synchronized String serialize() {
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < count; i++) {
                if (i > 0) sb.append(',');
                sb.append(String.format(Locale.US, "%.2f", samples[i]));
            }
            return sb.toString();
        }

        static PromptSpeedTracker deserialize(String raw) {
            PromptSpeedTracker t = new PromptSpeedTracker();
            if (raw == null || raw.trim().isEmpty()) return t;
            for (String part : raw.split(",")) {
                try {
                    t.record(Double.parseDouble(part.trim()));
                } catch (NumberFormatException ignored) {}
            }
            return t;
        }
    }

    /**
     * Trims extracted document text to fit within {@code maxTokens} (estimated via fallback token count),
     * cutting cleanly at a page marker ({@code --- page N ---}) for PDFs or a paragraph boundary
     * ({@code \n\n}), falling back to a line or word boundary when a single paragraph is larger than the budget.
     */
    static String trimDocumentToFit(String text, int maxTokens, boolean isPdf) {
        if (text == null || text.isEmpty() || maxTokens <= 0) return "";
        if (estimateTokensFallback(text) <= maxTokens) return text;

        // Reserve room for the trailing marker we append.
        final String suffix = "\n\n[trimmed to fit window]";
        int suffixTokens = estimateTokensFallback(suffix) + 4;
        int targetTokens = Math.max(16, maxTokens - suffixTokens);

        // Find the largest prefix character index whose token count <= targetTokens via binary search.
        int lo = 0, hi = text.length();
        while (lo < hi) {
            int mid = (lo + hi + 1) >>> 1;
            if (estimateTokensFallback(text.substring(0, mid)) <= targetTokens) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        int maxIdx = lo;
        if (maxIdx <= 0) return "";

        int cut = -1;
        // 1. For PDFs, prefer cutting right before a page marker ("--- page N ---").
        if (isPdf) {
            cut = lastPageBoundary(text, maxIdx);
        }
        // 2. Otherwise (or if even page 1 exceeds budget), prefer a paragraph boundary ("\n\n").
        if (cut <= 0) {
            cut = text.lastIndexOf("\n\n", maxIdx);
        }
        // 3. Fall back to a line boundary ("\n") if paragraph boundary is missing or loses >50% of budget.
        if (cut < maxIdx / 2) {
            int lineCut = text.lastIndexOf('\n', maxIdx);
            if (lineCut > cut) cut = lineCut;
        }
        // 4. Fall back to a word boundary (whitespace).
        if (cut < maxIdx / 2) {
            int wordCut = lastWhitespace(text, maxIdx);
            if (wordCut > cut) cut = wordCut;
        }
        if (cut <= 0) cut = maxIdx;

        // Avoid splitting a UTF-16 surrogate pair.
        if (cut > 0 && cut < text.length() && Character.isLowSurrogate(text.charAt(cut))) {
            cut--;
        }
        String head = text.substring(0, cut).trim();
        if (head.isEmpty()) {
            head = text.substring(0, maxIdx).trim();
        }
        return head + suffix;
    }

    private static int lastPageBoundary(String text, int maxIdx) {
        int searchFrom = Math.min(maxIdx, text.length());
        int pos = searchFrom;
        while (pos > 0) {
            int idx = text.lastIndexOf("\n--- page ", pos - 1);
            if (idx <= 0) return -1;
            // Ensure this is a real page marker line ("--- page <digits> ---")
            int lineEnd = text.indexOf('\n', idx + 1);
            String line = lineEnd > idx ? text.substring(idx + 1, lineEnd).trim() : text.substring(idx + 1).trim();
            if (line.startsWith("--- page ") && line.endsWith(" ---")) {
                return idx;
            }
            pos = idx;
        }
        return -1;
    }

    private static int lastWhitespace(String text, int maxIdx) {
        for (int i = Math.min(maxIdx, text.length() - 1); i > 0; i--) {
            if (Character.isWhitespace(text.charAt(i))) return i;
        }
        return -1;
    }

    /** Formats the over-limit dialog body text per Section 3.2. */
    static String buildOverLimitMessage(String appName, boolean hasFile, int promptTokens,
                                        int currentWindow, int targetWindow, int settingWindow,
                                        int maxLimit, long waitSeconds) {
        StringBuilder sb = new StringBuilder();
        sb.append("It is about ").append(formatCount(promptTokens))
                .append(" tokens; the window is ").append(formatCount(currentWindow)).append(". ");
        if (targetWindow > 0) {
            sb.append(appName).append(" can raise the window to ")
                    .append(formatCount(targetWindow)).append(" for this chat.\n\n")
                    .append("Reading it will take ").append(formatWait(waitSeconds))
                    .append(" before the answer starts, and the phone will get warm.\n\n")
                    .append("Raising the window applies to this chat only; a new chat goes back to ")
                    .append(formatCount(settingWindow)).append(".");
        } else {
            sb.append("That is longer than the largest window (")
                    .append(formatCount(maxLimit)).append(" tokens).");
            if (hasFile) {
                sb.append("\n\nYou can send only the first part that fits in the current window.");
            }
        }
        return sb.toString();
    }

    /** Utility for building a list of window choice labels for Settings. */
    static List<String> settingLabels() {
        List<String> out = new ArrayList<>(CHOICES.length);
        for (int w : CHOICES) {
            String base = formatCount(w) + " tokens";
            if (w == DEFAULT_WINDOW) base += " (default)";
            out.add(base);
        }
        return out;
    }
}
