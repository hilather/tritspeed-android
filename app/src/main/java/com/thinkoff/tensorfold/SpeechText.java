package com.thinkoff.tensorfold;

import java.net.URI;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Pure-Java speech text cleaner and streaming sentence splitter (Item 7).
 * Kept completely independent of Android for exhaustive host JVM verification.
 */
final class SpeechText {
    static final float MIN_SPEECH_RATE = 0.7f;
    static final float MAX_SPEECH_RATE = 1.5f;
    static final float DEFAULT_SPEECH_RATE = 1.0f;
    static final long IDLE_TIMEOUT_MS = 120_000L; // 2 minutes without speech pauses hands-free

    static float clampSpeechRate(float rate) {
        if (!Float.isFinite(rate)) return DEFAULT_SPEECH_RATE;
        return Math.max(MIN_SPEECH_RATE, Math.min(MAX_SPEECH_RATE, rate));
    }

    /**
     * Converts raw Markdown answer text into clean spoken prose for TTS:
     *  - Drops Markdown syntax (`*`, `#`, `` ` ``, `~~`, `>`, list bullets, horizontal rules) and `[n]` citations.
     *  - Reads Markdown links `[label](url)` as `label` and images `![alt](url)` as `alt`.
     *  - Reads bare `https://...` / `http://...` URLs by host name only (never raw query/path noise).
     *  - Replaces fenced code blocks with `"code block, see the screen."`.
     *  - Replaces Markdown tables with `"table, see the screen."`.
     *  - Replaces display math (`$$...$$` and `\[...\]`) with `"formula, see the screen."`.
     *
     * Strictly prefix-stable while streaming (`finished == false`): any incomplete construct at the tail
     * is held back until resolved, and inter-word spaces are emitted lazily before the next token, so
     * `forSpeech(s.substring(0, k + 1), false).startsWith(forSpeech(s.substring(0, k), false))`
     * holds for every character boundary `k` and `forSpeech(s, true).startsWith(forSpeech(s, false))`.
     */
    static String forSpeech(String cumulative, boolean finished) {
        if (cumulative == null || cumulative.isEmpty()) return "";
        String s = cumulative.replace("\r\n", "\n").replace('\r', '\n');
        int n = s.length();

        StringBuilder out = new StringBuilder(n);
        boolean needSpace = false;

        boolean atLineStart = true;
        boolean inCodeFence = false;
        char fenceChar = 0;
        int fenceLen = 0;
        boolean inDisplayMathDollar = false;
        boolean inDisplayMathBracket = false;
        boolean inTable = false;

        int i = 0;
        while (i < n) {
            // 1. Inside fenced code block: consume whole lines until matching closing fence.
            if (inCodeFence) {
                int nl = s.indexOf('\n', i);
                if (nl < 0) {
                    if (!finished) break;
                    nl = n;
                }
                String line = s.substring(i, nl).trim();
                if (isClosingFence(line, fenceChar, fenceLen)) {
                    inCodeFence = false;
                    atLineStart = true;
                }
                i = (nl < n) ? nl + 1 : n;
                continue;
            }

            // 2. Inside display math $$...$$ or \[...\]
            if (inDisplayMathDollar) {
                int close = s.indexOf("$$", i);
                if (close < 0) break;
                inDisplayMathDollar = false;
                i = close + 2;
                atLineStart = false;
                continue;
            }
            if (inDisplayMathBracket) {
                int close = s.indexOf("\\]", i);
                if (close < 0) break;
                inDisplayMathBracket = false;
                i = close + 2;
                atLineStart = false;
                continue;
            }

            // 3. Inside Markdown table: skip subsequent table rows (lines containing '|').
            if (inTable) {
                int nl = s.indexOf('\n', i);
                if (nl < 0) {
                    if (!finished) break;
                    nl = n;
                }
                String line = s.substring(i, nl).trim();
                if (!line.isEmpty() && (line.startsWith("|") || isTableSeparatorLine(line) || line.indexOf('|') >= 0)) {
                    i = (nl < n) ? nl + 1 : n;
                    atLineStart = true;
                    continue;
                }
                inTable = false;
                atLineStart = true;
                // fall through to process this non-table line normally
            }

            // 4. Line-start checks: fences, tables, headings, blockquotes, horizontal rules, list bullets.
            if (atLineStart) {
                int nl = s.indexOf('\n', i);
                boolean lineComplete = nl >= 0 || finished;
                int lineEnd = nl >= 0 ? nl : n;

                // Skip leading spaces/tabs on line
                int p = i;
                while (p < lineEnd && (s.charAt(p) == ' ' || s.charAt(p) == '\t')) p++;
                if (p == lineEnd) {
                    if (!lineComplete) break; // still accumulating leading spaces
                    if (out.length() > 0) needSpace = true;
                    i = (nl >= 0) ? nl + 1 : n;
                    continue;
                }

                char first = s.charAt(p);

                // Fenced code block start: ``` or ~~~
                if (first == '`' || first == '~') {
                    int q = p;
                    while (q < lineEnd && s.charAt(q) == first) q++;
                    int run = q - p;
                    if (run < 3 && q == lineEnd && !lineComplete) break; // could still become ``` or ~~~
                    if (run >= 3) {
                        // Wait for newline after info string so we don't partially read the language name
                        if (!lineComplete) break;
                        inCodeFence = true;
                        fenceChar = first;
                        fenceLen = run;
                        needSpace = emitPhrase(out, needSpace, "code block, see the screen.");
                        i = (nl >= 0) ? nl + 1 : n;
                        atLineStart = true;
                        continue;
                    }
                }

                // Display math starting on its own line: $$ or \[
                if (first == '$') {
                    if (p + 1 == lineEnd && !lineComplete) break;
                    if (p + 1 < lineEnd && s.charAt(p + 1) == '$') {
                        inDisplayMathDollar = true;
                        needSpace = emitPhrase(out, needSpace, "formula, see the screen.");
                        i = p + 2;
                        atLineStart = false;
                        continue;
                    }
                }
                if (first == '\\') {
                    if (p + 1 == lineEnd && !lineComplete) break;
                    if (p + 1 < lineEnd && s.charAt(p + 1) == '[') {
                        inDisplayMathBracket = true;
                        needSpace = emitPhrase(out, needSpace, "formula, see the screen.");
                        i = p + 2;
                        atLineStart = false;
                        continue;
                    }
                }

                // Pipe-started Markdown table row: | Col1 | Col2 |
                if (first == '|') {
                    if (!lineComplete) break; // wait for end of first row to confirm table
                    String trimmed = s.substring(p, lineEnd).trim();
                    if (trimmed.indexOf('|', 1) > 0 || isTableSeparatorLine(trimmed)) {
                        inTable = true;
                        needSpace = emitPhrase(out, needSpace, "table, see the screen.");
                        i = (nl >= 0) ? nl + 1 : n;
                        atLineStart = true;
                        continue;
                    }
                }

                // Horizontal rule (---, ***, ___) or pipe-less table separator row (---|---, :---:|:---:)
                if (first == '-' || first == '*' || first == '_' || first == ':') {
                    String trimmed = s.substring(p, lineEnd).trim();
                    if (!lineComplete && (isOnlyRuleChars(trimmed, first) || isPotentialTableSeparator(trimmed))) break;
                    if (trimmed.indexOf('|') >= 0 && isTableSeparatorLine(trimmed)) {
                        inTable = true;
                        needSpace = emitPhrase(out, needSpace, "table, see the screen.");
                        i = (nl >= 0) ? nl + 1 : n;
                        atLineStart = true;
                        continue;
                    }
                    if (isHorizontalRule(trimmed)) {
                        if (out.length() > 0) needSpace = true;
                        i = (nl >= 0) ? nl + 1 : n;
                        continue;
                    }
                }

                // Heading: #{1,6} followed by space
                if (first == '#') {
                    int q = p;
                    while (q < lineEnd && q - p < 6 && s.charAt(q) == '#') q++;
                    if (q == lineEnd && !lineComplete) break;
                    if (q < lineEnd && (s.charAt(q) == ' ' || s.charAt(q) == '\t')) {
                        if (out.length() > 0) needSpace = true;
                        i = q + 1;
                        atLineStart = false;
                        continue;
                    }
                }

                // Blockquote: > ...
                if (first == '>') {
                    int q = p;
                    while (q < lineEnd && (s.charAt(q) == '>' || s.charAt(q) == ' ')) q++;
                    if (q == lineEnd && !lineComplete) break;
                    if (out.length() > 0) needSpace = true;
                    i = q;
                    atLineStart = false;
                    continue;
                }

                // Unordered list bullet: "- ", "* ", "+ ", "• "
                if (first == '-' || first == '*' || first == '+' || first == '•') {
                    if (p + 1 == lineEnd && !lineComplete) break;
                    if (p + 1 < lineEnd && (s.charAt(p + 1) == ' ' || s.charAt(p + 1) == '\t')) {
                        if (out.length() > 0) needSpace = true;
                        i = p + 2;
                        atLineStart = false;
                        continue;
                    }
                }

                i = p;
                atLineStart = false;
            }

            // 5. Inline scanning
            char c = s.charAt(i);

            if (c == '\n') {
                if (out.length() > 0) needSpace = true;
                atLineStart = true;
                i++;
                continue;
            }

            if (Character.isWhitespace(c)) {
                if (out.length() > 0) needSpace = true;
                i++;
                continue;
            }

            // Inline display math $$ or \[ mid-line
            if (c == '$') {
                if (i + 1 == n && !finished) break;
                if (i + 1 < n && s.charAt(i + 1) == '$') {
                    inDisplayMathDollar = true;
                    needSpace = emitPhrase(out, needSpace, "formula, see the screen.");
                    i += 2;
                    continue;
                }
                // Single $ inline math delimiter or currency: drop $ only if it looks like $x$ (non-digit after $)
                if (i + 1 < n && Character.isDigit(s.charAt(i + 1))) {
                    needSpace = emitChar(out, needSpace, '$');
                    i++;
                    continue;
                }
                i++; // drop inline math $
                continue;
            }

            if (c == '\\') {
                if (i + 1 == n && !finished) break;
                char next = i + 1 < n ? s.charAt(i + 1) : 0;
                if (next == '[') {
                    inDisplayMathBracket = true;
                    needSpace = emitPhrase(out, needSpace, "formula, see the screen.");
                    i += 2;
                    continue;
                }
                if (next == '(' || next == ')') {
                    i += 2;
                    continue;
                }
                // Markdown escaped punctuation like \* \[ \# \_
                if (next != 0 && "*_`~[]()#>+-|!\\".indexOf(next) >= 0) {
                    needSpace = emitChar(out, needSpace, next);
                    i += 2;
                    continue;
                }
                i++;
                continue;
            }

            // Markdown image ![alt](url)
            if (c == '!' && i + 1 == n && !finished) break;
            if (c == '!' && i + 1 < n && s.charAt(i + 1) == '[') {
                int[] state = {needSpace ? 1 : 0};
                int nextIdx = parseBracketConstruct(s, i, n, finished, true, out, state);
                if (nextIdx == HOLD_BACK) break;
                needSpace = state[0] != 0;
                i = nextIdx;
                continue;
            }

            // Markdown link [label](url) or citation [1]
            if (c == '[') {
                int[] state = {needSpace ? 1 : 0};
                int nextIdx = parseBracketConstruct(s, i, n, finished, false, out, state);
                if (nextIdx == HOLD_BACK) break;
                needSpace = state[0] != 0;
                i = nextIdx;
                continue;
            }

            // Bare URL: http://... or https://...
            if ((c == 'h' || c == 'H') && isUrlOrPrefix(s, i, n, finished)) {
                int urlCheck = matchBareUrl(s, i, n, finished);
                if (urlCheck == HOLD_BACK) break;
                if (urlCheck > i) {
                    String host = extractReadableHost(s.substring(i, urlCheck));
                    if (!host.isEmpty()) {
                        needSpace = emitText(out, needSpace, host);
                    }
                    i = urlCheck;
                    continue;
                }
            }

            // Drop inline Markdown formatting symbols: *, `, |, ~~, __
            if (c == '*' || c == '`') {
                i++;
                continue;
            }
            if (c == '|') {
                if (out.length() > 0) needSpace = true;
                i++;
                continue;
            }
            if (c == '~') {
                if (i + 1 == n && !finished) break;
                if (i + 1 < n && s.charAt(i + 1) == '~') {
                    i += 2;
                    continue;
                }
                // Single tilde (~10 minutes): keep
                needSpace = emitChar(out, needSpace, '~');
                i++;
                continue;
            }
            if (c == '_') {
                if (i + 1 == n && !finished) break;
                if (i + 1 < n && s.charAt(i + 1) == '_') {
                    i += 2;
                    continue;
                }
                // Drop emphasis underscore at word boundaries; turn snake_case underscore into space
                boolean prevWord = i > 0 && Character.isLetterOrDigit(s.charAt(i - 1));
                boolean nextWord = i + 1 < n && Character.isLetterOrDigit(s.charAt(i + 1));
                if (prevWord && nextWord && out.length() > 0) needSpace = true;
                i++;
                continue;
            }

            // Trailing heading hashes: "Title ###" before newline
            if (c == '#' && i > 0 && s.charAt(i - 1) == ' ') {
                int q = i;
                while (q < n && s.charAt(q) == '#') q++;
                if (q == n && !finished) break;
                if (q == n || s.charAt(q) == '\n') {
                    i = q;
                    continue;
                }
            }

            // Hold back if a single trailing '#' could be part of an incomplete token? No, '#' in middle like C# is fine.
            // Hold back if we're at the start of a potential surrogate pair (not needed since Java strings are complete UTF-16).
            needSpace = emitChar(out, needSpace, c);
            i++;
        }

        return out.toString();
    }

    private static final int HOLD_BACK = -1;

    /**
     * Parses `[label](url)`, `![alt](url)`, `[1]` citations, or plain `[text]`.
     * Returns {@link #HOLD_BACK} if the construct is incomplete and {@code !finished},
     * otherwise returns the next index to scan after consuming it.
     */
    private static int parseBracketConstruct(String s, int start, int n, boolean finished,
                                             boolean isImage, StringBuilder out, int[] needSpaceState) {
        int openBracket = isImage ? start + 1 : start;
        int closeBracket = -1;
        int maxScan = Math.min(n, openBracket + 160);
        for (int j = openBracket + 1; j < maxScan; j++) {
            char ch = s.charAt(j);
            if (ch == '\n') break;
            if (ch == ']') {
                closeBracket = j;
                break;
            }
        }
        if (closeBracket < 0) {
            // Still inside [...] on the current line: hold back while streaming up to 160 chars
            if (!finished && n < openBracket + 160 && s.indexOf('\n', openBracket) < 0) {
                return HOLD_BACK;
            }
            // Too long or hit newline / finished without closing ']': drop '[' and advance 1 char
            return start + 1;
        }

        String inner = s.substring(openBracket + 1, closeBracket);
        int afterBracket = closeBracket + 1;

        // If ']' is at the very end of the stream, hold back 1 char to see if '(' (a link URL) follows!
        if (afterBracket == n && !finished) {
            return HOLD_BACK;
        }

        // Case A: Markdown link [label](url) or image ![alt](url)
        if (afterBracket < n && s.charAt(afterBracket) == '(') {
            int closeParen = findBalancedClosingParen(s, afterBracket, Math.min(n, afterBracket + 512));
            if (closeParen < 0) {
                if (!finished && n < afterBracket + 512 && s.indexOf('\n', afterBracket) < 0) {
                    return HOLD_BACK;
                }
                // Malformed unclosed link: speak inner label and move past '['..']'
                emitCleanedInline(out, needSpaceState, inner);
                return afterBracket;
            }
            String label = inner.trim();
            if (!label.isEmpty() && !(isImage && label.equalsIgnoreCase("image"))) {
                emitCleanedInline(out, needSpaceState, label);
            }
            return closeParen + 1;
        }

        // Case B: No valid link URL follows ']' — if '!' preceded '[', emit '!' first (e.g. "Wow![1]" -> "Wow!")
        if (isImage) {
            needSpaceState[0] = emitChar(out, needSpaceState[0] != 0, '!') ? 1 : 0;
        }

        // Numeric citation [1], [12], or multi-citation [1, 2] -> drop completely!
        if (isCitationContent(inner)) {
            return afterBracket;
        }

        // Case C: Plain bracketed text [note] -> read the inner text cleanly without brackets
        emitCleanedInline(out, needSpaceState, inner);
        return afterBracket;
    }

    private static int findBalancedClosingParen(String s, int openParen, int maxEnd) {
        int depth = 0;
        for (int j = openParen; j < maxEnd; j++) {
            char ch = s.charAt(j);
            if (ch == '\n') return -1;
            if (ch == '(') depth++;
            else if (ch == ')') {
                depth--;
                if (depth == 0) return j;
            }
        }
        return -1;
    }

    private static boolean isCitationContent(String inner) {
        String t = inner.trim();
        if (t.isEmpty() || t.length() > 16) return false;
        boolean hasDigit = false;
        for (int i = 0; i < t.length(); i++) {
            char ch = t.charAt(i);
            if (ch >= '0' && ch <= '9') hasDigit = true;
            else if (ch != ',' && ch != ' ' && ch != '-' && ch != '–') return false;
        }
        return hasDigit;
    }

    private static void emitCleanedInline(StringBuilder out, int[] needSpaceState, String raw) {
        String cleaned = forSpeech(raw, true).trim();
        if (!cleaned.isEmpty()) {
            needSpaceState[0] = emitText(out, needSpaceState[0] != 0, cleaned) ? 1 : 0;
        }
    }

    private static boolean isUrlOrPrefix(String s, int i, int n, boolean finished) {
        // Must start at beginning or after whitespace / opening punctuation
        if (i > 0) {
            char prev = s.charAt(i - 1);
            if (Character.isLetterOrDigit(prev)) return false;
        }
        int rem = n - i;
        String sub = s.substring(i, Math.min(n, i + 8)).toLowerCase(Locale.ROOT);
        if (sub.startsWith("https://") || sub.startsWith("http://")) return true;
        if (!finished && rem < 8) {
            return "https://".startsWith(sub) || "http://".startsWith(sub);
        }
        return false;
    }

    private static int matchBareUrl(String s, int i, int n, boolean finished) {
        String sub = s.substring(i, Math.min(n, i + 8)).toLowerCase(Locale.ROOT);
        if (!sub.startsWith("https://") && !sub.startsWith("http://")) {
            return finished ? i : HOLD_BACK;
        }
        int j = i + (sub.startsWith("https://") ? 8 : 7);
        while (j < n) {
            char ch = s.charAt(j);
            if (Character.isWhitespace(ch) || ch == ')' || ch == ']' || ch == '>' || ch == '"' || ch == '\'' || ch == '`') {
                break;
            }
            j++;
        }
        if (j == n && !finished) return HOLD_BACK;
        // Don't swallow trailing sentence punctuation like "https://example.com."
        while (j > i && ".,;:!?".indexOf(s.charAt(j - 1)) >= 0) j--;
        return j;
    }

    private static String extractReadableHost(String url) {
        try {
            String host = new URI(url).getHost();
            if (host != null && !host.isEmpty()) {
                host = host.toLowerCase(Locale.ROOT);
                if (host.startsWith("www.")) host = host.substring(4);
                return host;
            }
        } catch (Exception ignored) {}
        return "";
    }

    private static boolean isClosingFence(String trimmedLine, char fenceChar, int minLen) {
        if (trimmedLine.length() < minLen) return false;
        for (int i = 0; i < trimmedLine.length(); i++) {
            if (trimmedLine.charAt(i) != fenceChar) return false;
        }
        return true;
    }

    private static boolean isTableSeparatorLine(String trimmed) {
        if (trimmed.isEmpty() || trimmed.indexOf('-') < 0) return false;
        int dashes = 0;
        for (int i = 0; i < trimmed.length(); i++) {
            char c = trimmed.charAt(i);
            if (c == '-') dashes++;
            else if (c != '|' && c != ':' && c != ' ' && c != '\t') return false;
        }
        return dashes >= 3;
    }

    private static boolean isPotentialTableSeparator(String s) {
        if (s.isEmpty()) return false;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c != '-' && c != '|' && c != ':' && c != ' ' && c != '\t') return false;
        }
        return true;
    }

    private static boolean isOnlyRuleChars(String s, char ch) {
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c != ch && c != ' ' && c != '\t') return false;
        }
        return true;
    }

    private static boolean isHorizontalRule(String trimmed) {
        if (trimmed.length() < 3) return false;
        char first = trimmed.charAt(0);
        if (first != '-' && first != '*' && first != '_') return false;
        int count = 0;
        for (int i = 0; i < trimmed.length(); i++) {
            char c = trimmed.charAt(i);
            if (c == first) count++;
            else if (c != ' ' && c != '\t') return false;
        }
        return count >= 3;
    }

    private static boolean emitChar(StringBuilder out, boolean needSpace, char c) {
        if (needSpace && out.length() > 0 && ".,!?;:)]}".indexOf(c) < 0) {
            out.append(' ');
        }
        out.append(c);
        return false;
    }

    private static boolean emitText(StringBuilder out, boolean needSpace, String text) {
        if (text == null || text.isEmpty()) return needSpace;
        if (needSpace && out.length() > 0 && ".,!?;:)]}".indexOf(text.charAt(0)) < 0) {
            out.append(' ');
        }
        out.append(text);
        return false;
    }

    private static boolean emitPhrase(StringBuilder out, boolean needSpace, String phrase) {
        if (out.length() > 0) {
            char last = out.charAt(out.length() - 1);
            if (".!?;:".indexOf(last) < 0) out.append('.');
            out.append(' ');
        }
        out.append(phrase);
        return true;
    }

    static final class Stream {
        private String previous = "";
        private int spoken;
        private boolean first = true;

        List<String> update(String cumulative, boolean finished) {
            if (!cumulative.startsWith(previous))
                throw new IllegalArgumentException("Reply prefix changed after streaming");
            previous = cumulative;
            List<String> result = new ArrayList<>();
            while (spoken < cumulative.length()) {
                int words = 0, end = -1;
                boolean inWord = false;
                for (int i = spoken; i < cumulative.length(); i++) {
                    char c = cumulative.charAt(i);
                    if (Character.isWhitespace(c)) {
                        if (inWord) words++;
                        inWord = false;
                        if (words >= (first ? 6 : 24)) { end = i + 1; break; }
                    } else inWord = true;
                    if (".!?;,:\n".indexOf(c) >= 0) { end = i + 1; break; }
                }
                if (end < 0 && finished) end = cumulative.length();
                if (end < 0) break;
                String part = cumulative.substring(spoken, end).trim();
                spoken = end;
                if (!part.isEmpty()) { result.add(part); first = false; }
            }
            return result;
        }

        /** Feeds raw Markdown through {@link SpeechText#forSpeech(String, boolean)} into the sentence stream. */
        List<String> updateMarkdown(String rawCumulative, boolean finished) {
            return update(forSpeech(rawCumulative, finished), finished);
        }

        /**
         * Resyncs the stream cursor if a mid-stream tool tag clipping slightly shortened {@code rawCumulative},
         * preserving the already-spoken prefix so previously spoken prose is never repeated from index 0.
         */
        List<String> updateMarkdownResync(String rawCumulative, boolean finished) {
            String clean = forSpeech(rawCumulative, finished);
            if (!clean.startsWith(previous)) {
                int lcp = 0;
                int lim = Math.min(previous.length(), clean.length());
                while (lcp < lim && previous.charAt(lcp) == clean.charAt(lcp)) lcp++;
                previous = clean.substring(0, lcp);
                spoken = Math.min(spoken, lcp);
            }
            return update(clean, finished);
        }
    }

    static List<String> chunks(String text, int limit) {
        if (limit < 2) throw new IllegalArgumentException("limit");
        List<String> parts = new ArrayList<>();
        text = text.trim();
        while (!text.isEmpty()) {
            int end = Math.min(limit, text.length());
            if (end < text.length()) {
                if (Character.isHighSurrogate(text.charAt(end - 1))) end--;
                int space = text.lastIndexOf(' ', end - 1);
                if (space > end / 2) end = space;
            }
            parts.add(text.substring(0, end));
            text = text.substring(end).trim();
        }
        return parts;
    }
}
