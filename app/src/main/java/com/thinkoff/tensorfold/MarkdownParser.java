package com.thinkoff.tensorfold;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Pure-Java block & inline Markdown parser for rendered answers (Item 6).
 *
 * Supports:
 *  - Fenced code blocks (3+ backticks or tildes, including ```svg) and bare <svg>...</svg> (standalone or inline)
 *  - Markdown pipe tables (including narrow GFM `| - | -- |` separators) with RFC 4180 CSV export
 *  - Display math ($$...$$ and \[...\]) and inline math ($...$ and \(...\), guarding against currency like $5-$10)
 *  - Headings (#..######), nested bulleted/numbered lists, and block quotes (>)
 *  - Inline bold, italic, strikethrough, inline code, and verified public HTTPS links (balanced parentheses)
 *  - Streaming incremental stability: closed blocks retain a stable signature so the renderer only updates
 *    the trailing open block while tokens arrive.
 */
final class MarkdownParser {
    private MarkdownParser() {}

    enum BlockKind {
        PARAGRAPH,
        HEADING,
        LIST_ITEM,
        BLOCKQUOTE,
        CODE_BLOCK,
        TABLE,
        MATH_DISPLAY,
        SVG
    }

    static final class Block {
        final BlockKind kind;
        final String text;
        final String language;
        final int level;
        final boolean ordered;
        final String marker;
        final List<String> headers;
        final List<List<String>> rows;
        final boolean closed;

        private Block(BlockKind kind, String text, String language, int level, boolean ordered, String marker,
                      List<String> headers, List<List<String>> rows, boolean closed) {
            this.kind = kind;
            this.text = text == null ? "" : text;
            this.language = language == null ? "" : language;
            this.level = level;
            this.ordered = ordered;
            this.marker = marker == null ? "" : marker;
            this.headers = headers == null ? Collections.emptyList() : Collections.unmodifiableList(headers);
            this.rows = rows == null ? Collections.emptyList() : Collections.unmodifiableList(rows);
            this.closed = closed;
        }

        static Block paragraph(String text, boolean closed) {
            return new Block(BlockKind.PARAGRAPH, text, "", 0, false, "", null, null, closed);
        }

        static Block heading(int level, String text, boolean closed) {
            return new Block(BlockKind.HEADING, text, "", Math.max(1, Math.min(6, level)), false, "", null, null, closed);
        }

        static Block listItem(int indent, boolean ordered, String marker, String text, boolean closed) {
            return new Block(BlockKind.LIST_ITEM, text, "", Math.max(0, Math.min(4, indent)), ordered, marker, null, null, closed);
        }

        static Block blockquote(int depth, String text, boolean closed) {
            return new Block(BlockKind.BLOCKQUOTE, text, "", Math.max(1, Math.min(4, depth)), false, "", null, null, closed);
        }

        static Block codeBlock(String language, String code, boolean closed) {
            return new Block(BlockKind.CODE_BLOCK, code, language, 0, false, "", null, null, closed);
        }

        static Block table(List<String> headers, List<List<String>> rows, boolean closed) {
            return new Block(BlockKind.TABLE, "", "", 0, false, "", headers, rows, closed);
        }

        static Block mathDisplay(String latex, boolean closed) {
            return new Block(BlockKind.MATH_DISPLAY, latex, "", 0, false, "", null, null, closed);
        }

        static Block svg(String rawSvg, boolean closed) {
            return new Block(BlockKind.SVG, rawSvg, "svg", 0, false, "", null, null, closed);
        }

        /** Exports a TABLE block as RFC 4180 CSV. */
        String toCsv() {
            if (kind != BlockKind.TABLE) return "";
            StringBuilder sb = new StringBuilder();
            appendCsvRow(sb, headers);
            for (List<String> row : rows) {
                sb.append('\n');
                appendCsvRow(sb, row);
            }
            return sb.toString();
        }

        /** Stable content signature used for incremental diffing during streaming. */
        String signature() {
            if (kind == BlockKind.TABLE) {
                StringBuilder sb = new StringBuilder("TABLE:");
                sb.append(headers.size()).append(':').append(rows.size()).append(':').append(closed).append(':');
                for (String h : headers) sb.append(h).append('|');
                for (List<String> r : rows) {
                    sb.append('\n');
                    for (String c : r) sb.append(c).append('|');
                }
                return sb.toString();
            }
            return kind.name() + ":" + level + ":" + ordered + ":" + marker + ":" + language + ":" + closed + ":" + text;
        }
    }

    enum InlineKind {
        BOLD,
        ITALIC,
        STRIKE,
        CODE_INLINE,
        LINK,
        MATH_INLINE
    }

    static final class InlineRun {
        final int start, end;
        final InlineKind kind;
        final String target;

        InlineRun(int start, int end, InlineKind kind, String target) {
            this.start = start;
            this.end = end;
            this.kind = kind;
            this.target = target == null ? "" : target;
        }
    }

    static final class InlineResult {
        final String text;
        final List<InlineRun> runs;
        final boolean hasMath;

        InlineResult(String text, List<InlineRun> runs, boolean hasMath) {
            this.text = text;
            this.runs = runs;
            this.hasMath = hasMath;
        }
    }

    private static final Pattern HEADING_RE = Pattern.compile("^(#{1,6})\\s+(.+?)\\s*#*$");
    private static final Pattern UL_RE = Pattern.compile("^(\\s*)[-*+]\\s+(.*)$");
    private static final Pattern OL_RE = Pattern.compile("^(\\s*)(\\d{1,3}[.)])\\s+(.*)$");
    private static final Pattern QUOTE_RE = Pattern.compile("^(>+)\\s?(.*)$");
    private static final Pattern TABLE_SEP_RE = Pattern.compile("^\\s*\\|?(?:\\s*:?-{1,}:?\\s*\\|)+\\s*:?-{1,}:?\\s*\\|?\\s*$");
    private static final Pattern TABLE_SEP_SINGLE_RE = Pattern.compile("^\\s*\\|\\s*:?-{1,}:?\\s*\\|\\s*$");
    private static final Pattern FENCE_OPEN_RE = Pattern.compile("^(`{3,}|~{3,})(.*)$");
    private static final Pattern SVG_OPEN_RE = Pattern.compile("(?i)<svg(?=\\s|>|/)");

    static List<Block> parseBlocks(String src) {
        return parseBlocks(src, true);
    }

    static List<Block> parseBlocks(String src, boolean finished) {
        List<Block> out = new ArrayList<>();
        if (src == null || src.isEmpty()) return out;
        String norm = src.replace("\r\n", "\n").replace('\r', '\n');
        String[] lines = norm.split("\n", -1);
        int n = lines.length;
        int i = 0;

        while (i < n) {
            String line = lines[i];
            String trimmed = line.trim();
            if (trimmed.isEmpty()) {
                i++;
                continue;
            }

            // 1. Fenced code block (3+ backticks or tildes), including ```svg
            Matcher fm = FENCE_OPEN_RE.matcher(trimmed);
            if (fm.matches()) {
                String fence = fm.group(1);
                char fenceChar = fence.charAt(0);
                int fenceLen = fence.length();
                String rest = fm.group(2).trim();

                // Single-line fenced block e.g. ```svg <svg>...</svg>```
                int inlineClose = rest.indexOf(fence);
                if (inlineClose >= 0) {
                    String inner = rest.substring(0, inlineClose).trim();
                    String lowerInner = inner.toLowerCase(Locale.ROOT);
                    if (lowerInner.startsWith("svg ") && lowerInner.contains("<svg")) {
                        out.add(Block.svg(inner.substring(4).trim(), true));
                    } else {
                        out.add(Block.codeBlock("", inner, true));
                    }
                    i++;
                    continue;
                }

                String lang = rest;
                StringBuilder code = new StringBuilder();
                int j = i + 1;
                boolean closed = false;
                while (j < n) {
                    if (isClosingFence(lines[j].trim(), fenceChar, fenceLen)) {
                        closed = true;
                        j++;
                        break;
                    }
                    if (code.length() > 0) code.append('\n');
                    code.append(lines[j]);
                    j++;
                }
                String body = code.toString();
                if ("svg".equalsIgnoreCase(lang) && closed) {
                    out.add(Block.svg(body, true));
                } else {
                    out.add(Block.codeBlock(lang, body, closed || finished));
                }
                i = j;
                continue;
            }

            // 2. Bare <svg ...>...</svg> (standalone OR inline on a line, tracking nested <svg> depth)
            Matcher svgM = SVG_OPEN_RE.matcher(line);
            if (svgM.find()) {
                int svgStartCol = svgM.start();
                String before = line.substring(0, svgStartCol).trim();
                if (!before.isEmpty()) {
                    out.add(Block.paragraph(before, true));
                }
                StringBuilder svg = new StringBuilder();
                int j = i;
                int depth = 0;
                boolean closed = false;
                String trailingAfterSvg = "";
                while (j < n) {
                    String curLine = (j == i) ? line.substring(svgStartCol) : lines[j];
                    int[] scan = scanSvgLine(curLine, depth);
                    depth = scan[0];
                    int closeEndCol = scan[1];
                    if (closeEndCol >= 0) {
                        if (svg.length() > 0) svg.append('\n');
                        svg.append(curLine, 0, closeEndCol);
                        trailingAfterSvg = curLine.substring(closeEndCol).trim();
                        closed = true;
                        j++;
                        break;
                    }
                    if (svg.length() > 0) svg.append('\n');
                    svg.append(curLine);
                    j++;
                }
                if (closed) {
                    out.add(Block.svg(svg.toString(), true));
                    if (!trailingAfterSvg.isEmpty()) {
                        out.add(Block.paragraph(trailingAfterSvg, (j < n) || finished));
                    }
                } else {
                    out.add(Block.codeBlock("svg", svg.toString(), finished));
                }
                i = j;
                continue;
            }

            // 3. Display math block: $$...$$ or \[...\] (preserving trailing text & handling unclosed at EOF)
            if (trimmed.startsWith("$$") || trimmed.startsWith("\\[")) {
                boolean isDollar = trimmed.startsWith("$$");
                String closeTok = isDollar ? "$$" : "\\]";
                String after = trimmed.substring(2);
                int sameLineEnd = after.indexOf(closeTok);
                if (sameLineEnd >= 0) {
                    String expr = after.substring(0, sameLineEnd).trim();
                    String trailing = after.substring(sameLineEnd + 2).trim();
                    if (!expr.isEmpty()) out.add(Block.mathDisplay(expr, true));
                    if (!trailing.isEmpty()) out.add(Block.paragraph(trailing, (i + 1 < n) || finished));
                    i++;
                    continue;
                }
                StringBuilder math = new StringBuilder();
                if (!after.trim().isEmpty()) math.append(after.trim());
                int j = i + 1;
                boolean closed = false;
                String trailing = "";
                while (j < n) {
                    String l = lines[j];
                    int closeIdx = l.indexOf(closeTok);
                    if (closeIdx >= 0) {
                        String before = l.substring(0, closeIdx).trim();
                        if (!before.isEmpty()) {
                            if (math.length() > 0) math.append('\n');
                            math.append(before);
                        }
                        trailing = l.substring(closeIdx + 2).trim();
                        closed = true;
                        j++;
                        break;
                    }
                    if (math.length() > 0) math.append('\n');
                    math.append(l);
                    j++;
                }
                if (closed) {
                    out.add(Block.mathDisplay(math.toString().trim(), true));
                    if (!trailing.isEmpty()) out.add(Block.paragraph(trailing, (j < n) || finished));
                    i = j;
                    continue;
                } else if (!finished) {
                    // Still streaming an unclosed display math block
                    out.add(Block.mathDisplay(math.toString().trim(), false));
                    i = j;
                    continue;
                }
                // Unclosed $$ or \[ in a finished message: fall through and parse this line as a normal paragraph.
            }

            // 4. Markdown pipe table
            if (i + 1 < n && line.indexOf('|') >= 0 && isTableSeparator(lines[i + 1])) {
                List<String> headers = splitTableRow(line);
                int colCount = headers.size();
                List<List<String>> rows = new ArrayList<>();
                int j = i + 2;
                while (j < n) {
                    String rl = lines[j];
                    if (rl.trim().isEmpty() || rl.indexOf('|') < 0) break;
                    List<String> cells = splitTableRow(rl);
                    while (cells.size() < colCount) cells.add("");
                    if (cells.size() > colCount && colCount > 0) cells = new ArrayList<>(cells.subList(0, colCount));
                    rows.add(cells);
                    j++;
                }
                boolean closed = (j < n) || finished;
                out.add(Block.table(headers, rows, closed));
                i = j;
                continue;
            }

            // 5. Heading (# .. ######)
            Matcher hm = HEADING_RE.matcher(trimmed);
            if (hm.matches()) {
                boolean closed = (i + 1 < n) || finished;
                out.add(Block.heading(hm.group(1).length(), hm.group(2).trim(), closed));
                i++;
                continue;
            }

            // 6. Block quote (> ...)
            Matcher qm = QUOTE_RE.matcher(trimmed);
            if (qm.matches()) {
                int depth = qm.group(1).length();
                StringBuilder qbuf = new StringBuilder(qm.group(2));
                int j = i + 1;
                while (j < n) {
                    Matcher q2 = QUOTE_RE.matcher(lines[j].trim());
                    if (!q2.matches()) break;
                    qbuf.append('\n').append(q2.group(2));
                    j++;
                }
                boolean closed = (j < n) || finished;
                out.add(Block.blockquote(depth, qbuf.toString().trim(), closed));
                i = j;
                continue;
            }

            // 7. Bulleted or numbered list item
            Matcher ulm = UL_RE.matcher(line);
            if (ulm.matches()) {
                int indent = computeIndentLevel(ulm.group(1));
                boolean closed = (i + 1 < n) || finished;
                out.add(Block.listItem(indent, false, "•", ulm.group(2).trim(), closed));
                i++;
                continue;
            }
            Matcher olm = OL_RE.matcher(line);
            if (olm.matches()) {
                int indent = computeIndentLevel(olm.group(1));
                boolean closed = (i + 1 < n) || finished;
                out.add(Block.listItem(indent, true, olm.group(2), olm.group(3).trim(), closed));
                i++;
                continue;
            }

            // 8. Paragraph (also splits out any single-line inline display math $$...$$ or \[...\] cleanly)
            StringBuilder para = new StringBuilder(line);
            int j = i + 1;
            while (j < n) {
                String next = lines[j];
                String nt = next.trim();
                if (nt.isEmpty() || startsSpecialBlock(lines, j)) break;
                para.append('\n').append(next);
                j++;
            }
            boolean closed = (j < n) || finished;
            emitParagraphWithInlineDisplayMath(para.toString(), closed, out);
            i = j;
        }
        return out;
    }

    /** Splits mid-line `$$...$$` or `\[...\]` inside a paragraph into paragraph + MATH_DISPLAY + paragraph. */
    private static void emitParagraphWithInlineDisplayMath(String text, boolean closed, List<Block> out) {
        int pos = 0;
        int n = text.length();
        while (pos < n) {
            int dStart = text.indexOf("$$", pos);
            int bStart = text.indexOf("\\[", pos);
            int start;
            String closeTok;
            if (dStart >= 0 && (bStart < 0 || dStart < bStart)) {
                start = dStart;
                closeTok = "$$";
            } else if (bStart >= 0) {
                start = bStart;
                closeTok = "\\]";
            } else {
                break;
            }
            int end = text.indexOf(closeTok, start + 2);
            if (end < 0) break;
            String expr = text.substring(start + 2, end).trim();
            if (expr.isEmpty()) {
                pos = end + 2;
                continue;
            }
            String before = text.substring(pos, start).trim();
            if (!before.isEmpty()) out.add(Block.paragraph(before, true));
            out.add(Block.mathDisplay(expr, true));
            pos = end + 2;
        }
        String rest = text.substring(pos).trim();
        if (!rest.isEmpty()) out.add(Block.paragraph(rest, closed));
    }

    private static boolean isClosingFence(String trimmedLine, char fenceChar, int minLen) {
        if (trimmedLine.length() < minLen) return false;
        int count = 0;
        while (count < trimmedLine.length() && trimmedLine.charAt(count) == fenceChar) count++;
        return count >= minLen && trimmedLine.substring(count).trim().isEmpty();
    }

    /** Scans one line of an SVG block, updating nested `<svg>` depth and returning `[newDepth, closeEndCol]`. */
    private static int[] scanSvgLine(String line, int depth) {
        String lower = line.toLowerCase(Locale.ROOT);
        int idx = 0;
        while (idx < lower.length()) {
            int nextOpen = findSvgOpen(lower, idx);
            int nextClose = lower.indexOf("</svg>", idx);
            if (nextOpen < 0 && nextClose < 0) break;
            if (nextOpen >= 0 && (nextClose < 0 || nextOpen < nextClose)) {
                depth++;
                idx = nextOpen + 4;
            } else {
                depth--;
                int endCol = nextClose + 6;
                if (depth <= 0) return new int[]{0, endCol};
                idx = endCol;
            }
        }
        return new int[]{depth, -1};
    }

    private static int findSvgOpen(String lower, int from) {
        int i = from;
        while ((i = lower.indexOf("<svg", i)) >= 0) {
            int after = i + 4;
            if (after < lower.length()) {
                char c = lower.charAt(after);
                if (c == '>' || c == '/' || Character.isWhitespace(c)) return i;
            }
            i = after;
        }
        return -1;
    }

    private static boolean startsSpecialBlock(String[] lines, int idx) {
        String line = lines[idx];
        String t = line.trim();
        if (FENCE_OPEN_RE.matcher(t).matches()) return true;
        if (t.startsWith("$$") || t.startsWith("\\[")) return true;
        if (SVG_OPEN_RE.matcher(line).find()) return true;
        if (HEADING_RE.matcher(t).matches()) return true;
        if (QUOTE_RE.matcher(t).matches()) return true;
        if (UL_RE.matcher(line).matches() || OL_RE.matcher(line).matches()) return true;
        if (idx + 1 < lines.length && line.indexOf('|') >= 0 && isTableSeparator(lines[idx + 1])) return true;
        return false;
    }

    static boolean isTableSeparator(String line) {
        if (line == null) return false;
        return TABLE_SEP_RE.matcher(line).matches() || TABLE_SEP_SINGLE_RE.matcher(line).matches();
    }

    static List<String> splitTableRow(String line) {
        String s = line.trim();
        if (s.startsWith("|")) s = s.substring(1);
        if (s.endsWith("|") && !s.endsWith("\\|")) s = s.substring(0, s.length() - 1);
        List<String> cells = new ArrayList<>();
        StringBuilder cur = new StringBuilder();
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\\' && i + 1 < s.length() && s.charAt(i + 1) == '|') {
                cur.append('|');
                i++;
            } else if (c == '|') {
                cells.add(cur.toString().trim());
                cur.setLength(0);
            } else {
                cur.append(c);
            }
        }
        cells.add(cur.toString().trim());
        return cells;
    }

    private static int computeIndentLevel(String ws) {
        int spaces = 0;
        for (int i = 0; i < ws.length(); i++) {
            spaces += (ws.charAt(i) == '\t') ? 4 : 1;
        }
        return Math.min(4, spaces / 2);
    }

    private static void appendCsvRow(StringBuilder sb, List<String> cells) {
        for (int i = 0; i < cells.size(); i++) {
            if (i > 0) sb.append(',');
            String cell = cells.get(i) == null ? "" : cells.get(i);
            boolean needsQuote = cell.indexOf(',') >= 0 || cell.indexOf('"') >= 0
                    || cell.indexOf('\n') >= 0 || cell.indexOf('\r') >= 0;
            if (needsQuote) {
                sb.append('"').append(cell.replace("\"", "\"\"")).append('"');
            } else {
                sb.append(cell);
            }
        }
    }

    /** Parses inline Markdown spans (bold, italic, strikethrough, inline code, verified HTTPS links, inline math). */
    static InlineResult parseInline(String s) {
        if (s == null || s.isEmpty()) return new InlineResult("", Collections.emptyList(), false);
        StringBuilder out = new StringBuilder(s.length());
        List<InlineRun> runs = new ArrayList<>();
        boolean hasMath = false;
        int n = s.length();
        int i = 0;

        while (i < n) {
            char c = s.charAt(i);

            // Inline code: `...`
            if (c == '`') {
                int e = s.indexOf('`', i + 1);
                if (e > i + 1 && s.substring(i + 1, e).indexOf('\n') < 0) {
                    int st = out.length();
                    out.append(s, i + 1, e);
                    runs.add(new InlineRun(st, out.length(), InlineKind.CODE_INLINE, ""));
                    i = e + 1;
                    continue;
                }
            }

            // Inline LaTeX math: \( ... \)
            if (c == '\\' && i + 1 < n && s.charAt(i + 1) == '(') {
                int e = s.indexOf("\\)", i + 2);
                if (e > i + 2) {
                    String expr = s.substring(i + 2, e).trim();
                    if (!expr.isEmpty()) {
                        int st = out.length();
                        out.append(expr);
                        runs.add(new InlineRun(st, out.length(), InlineKind.MATH_INLINE, expr));
                        hasMath = true;
                        i = e + 2;
                        continue;
                    }
                }
            }

            // Inline LaTeX math: $...$ (guarding against currency like $5 and $10)
            if (c == '$' && (i == 0 || s.charAt(i - 1) != '\\') && !(i + 1 < n && s.charAt(i + 1) == '$')) {
                int e = findInlineDollarClose(s, i);
                if (e > i + 1) {
                    String expr = s.substring(i + 1, e);
                    int st = out.length();
                    out.append(expr);
                    runs.add(new InlineRun(st, out.length(), InlineKind.MATH_INLINE, expr));
                    hasMath = true;
                    i = e + 1;
                    continue;
                }
            }

            // Markdown link: [label](url) with balanced parentheses — clickable ONLY if public HTTPS
            if (c == '[') {
                int closeBracket = findClosingBracket(s, i + 1);
                if (closeBracket > i + 1 && closeBracket + 1 < n && s.charAt(closeBracket + 1) == '(') {
                    int closeParen = findBalancedClosingParen(s, closeBracket + 2);
                    if (closeParen > closeBracket + 2) {
                        String label = s.substring(i + 1, closeBracket);
                        String url = s.substring(closeBracket + 2, closeParen).trim();
                        int st = out.length();
                        out.append(label);
                        if (WebSecurity.validatePublicHttpsUrl(url) == null) {
                            runs.add(new InlineRun(st, out.length(), InlineKind.LINK, url));
                        }
                        i = closeParen + 1;
                        continue;
                    }
                }
            }

            // Bold: **...**
            if (c == '*' && s.startsWith("**", i)) {
                int e = s.indexOf("**", i + 2);
                if (e > i + 2 && s.substring(i + 2, e).indexOf('\n') < 0) {
                    int st = out.length();
                    out.append(s, i + 2, e);
                    runs.add(new InlineRun(st, out.length(), InlineKind.BOLD, ""));
                    i = e + 2;
                    continue;
                }
            }

            // Strikethrough: ~~...~~
            if (c == '~' && s.startsWith("~~", i)) {
                int e = s.indexOf("~~", i + 2);
                if (e > i + 2 && s.substring(i + 2, e).indexOf('\n') < 0) {
                    int st = out.length();
                    out.append(s, i + 2, e);
                    runs.add(new InlineRun(st, out.length(), InlineKind.STRIKE, ""));
                    i = e + 2;
                    continue;
                }
            }

            // Italic: *...*
            if (c == '*' && i + 1 < n && s.charAt(i + 1) != '*' && !Character.isWhitespace(s.charAt(i + 1))) {
                int e = findSingleMarkerClose(s, i + 1, '*');
                if (e > i + 1) {
                    int st = out.length();
                    out.append(s, i + 1, e);
                    runs.add(new InlineRun(st, out.length(), InlineKind.ITALIC, ""));
                    i = e + 1;
                    continue;
                }
            }

            // Italic: _..._ (word-boundary guarded so snake_case stays intact)
            if (c == '_' && (i == 0 || !Character.isLetterOrDigit(s.charAt(i - 1)))
                    && i + 1 < n && s.charAt(i + 1) != '_' && !Character.isWhitespace(s.charAt(i + 1))) {
                int e = findSingleMarkerClose(s, i + 1, '_');
                if (e > i + 1 && (e + 1 >= n || !Character.isLetterOrDigit(s.charAt(e + 1)))) {
                    int st = out.length();
                    out.append(s, i + 1, e);
                    runs.add(new InlineRun(st, out.length(), InlineKind.ITALIC, ""));
                    i = e + 1;
                    continue;
                }
            }

            out.append(c);
            i++;
        }

        return new InlineResult(out.toString(), runs, hasMath);
    }

    private static int findBalancedClosingParen(String s, int from) {
        int depth = 1;
        for (int i = from; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\n') return -1;
            if (c == '\\') { i++; continue; }
            if (c == '(') depth++;
            else if (c == ')') {
                depth--;
                if (depth == 0) return i;
            }
        }
        return -1;
    }

    private static int findInlineDollarClose(String s, int openIdx) {
        int n = s.length();
        if (openIdx + 1 >= n) return -1;
        char first = s.charAt(openIdx + 1);
        if (Character.isWhitespace(first)) return -1;

        for (int j = openIdx + 1; j < n; j++) {
            char ch = s.charAt(j);
            if (ch == '\n') return -1;
            if (ch == '\\') { j++; continue; }
            if (ch == '$') {
                if (j == openIdx + 1) return -1;
                if (Character.isWhitespace(s.charAt(j - 1))) return -1;
                if (j + 1 < n && Character.isDigit(s.charAt(j + 1))) return -1;
                String inner = s.substring(openIdx + 1, j);
                if (looksLikeCurrencySpan(inner)) return -1;
                return j;
            }
        }
        return -1;
    }

    private static boolean looksLikeCurrencySpan(String inner) {
        if (inner.isEmpty()) return true;
        if (!Character.isDigit(inner.charAt(0))) return false;
        for (int i = 0; i < inner.length(); i++) {
            char c = inner.charAt(i);
            if (c == '\\' || c == '^' || c == '_' || c == '=' || c == '+' || c == '*'
                    || c == '/' || c == '{' || c == '}' || c == '<' || c == '>') {
                return false;
            }
        }
        return inner.indexOf(' ') >= 0;
    }

    private static int findClosingBracket(String s, int from) {
        for (int i = from; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\n') return -1;
            if (c == '\\') { i++; continue; }
            if (c == ']') return i;
        }
        return -1;
    }

    private static int findSingleMarkerClose(String s, int from, char marker) {
        for (int i = from; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\n') return -1;
            if (c == '\\') { i++; continue; }
            if (c == marker && !Character.isWhitespace(s.charAt(i - 1))) {
                if (i + 1 < s.length() && s.charAt(i + 1) == marker) {
                    i++;
                    continue;
                }
                return i;
            }
        }
        return -1;
    }
}
