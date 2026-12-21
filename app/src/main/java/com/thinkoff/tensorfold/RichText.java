package com.thinkoff.tensorfold;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;

/**
 * Turns a model reply into display text plus style runs: fenced code blocks lose their ``` lines and get
 * syntax colours (HTML, CSS, JavaScript and other C-like code), `inline code` loses its backticks, and
 * **bold** loses its asterisks. Pure Java so it can be tested on the host; ChatActivity turns the runs into
 * Android spans. A code block that is still streaming (no closing ```) is styled as code up to the end.
 */
final class RichText {
    enum Kind { CODE_BLOCK, CODE_INLINE, BOLD, KEYWORD, STRING, COMMENT, NUMBER, TAG, ATTRIBUTE, FUNCTION, LABEL }

    static final class Run {
        final int start, end;
        final Kind kind;
        Run(int start, int end, Kind kind) { this.start = start; this.end = end; this.kind = kind; }
        @Override public String toString() { return kind + "[" + start + "," + end + ")"; }
    }

    final String text;
    final List<Run> runs;

    private RichText(String text, List<Run> runs) { this.text = text; this.runs = runs; }

    private static final Set<String> KEYWORDS = Set.of(
            "function", "const", "let", "var", "return", "if", "else", "for", "while", "do", "switch", "case",
            "break", "continue", "new", "class", "extends", "this", "super", "import", "export", "from",
            "default", "try", "catch", "finally", "throw", "typeof", "instanceof", "in", "of", "async", "await",
            "yield", "true", "false", "null", "undefined", "void", "delete", "static", "public", "private",
            "protected", "def", "self", "None", "True", "False", "and", "or", "not", "elif", "lambda", "pass",
            "int", "float", "double", "char", "bool", "boolean", "String", "fn", "pub", "struct", "impl",
            "match", "mut", "use", "package", "interface", "enum", "with", "as", "is");

    static RichText parse(String src) {
        StringBuilder out = new StringBuilder(src.length());
        List<Run> runs = new ArrayList<>();
        int i = 0;
        while (i < src.length()) {
            int fence = src.indexOf("```", i);
            if (fence < 0) { prose(src.substring(i), out, runs); break; }
            prose(src.substring(i, fence), out, runs);
            int lineEnd = src.indexOf('\n', fence + 3);
            if (lineEnd < 0) break;                          // fence line still streaming: show nothing yet
            String lang = src.substring(fence + 3, lineEnd).trim();
            int close = src.indexOf("```", lineEnd + 1);
            String code = close < 0 ? src.substring(lineEnd + 1) : src.substring(lineEnd + 1, close);
            if (code.endsWith("\n")) code = code.substring(0, code.length() - 1);
            if (out.length() > 0 && out.charAt(out.length() - 1) != '\n') out.append('\n');
            if (!lang.isEmpty()) {
                int ls = out.length();
                out.append(lang).append('\n');
                runs.add(new Run(ls, out.length() - 1, Kind.LABEL));
            }
            int cs = out.length();
            out.append(code);
            runs.add(new Run(cs, out.length(), Kind.CODE_BLOCK));
            highlight(code, cs, lang.toLowerCase(), runs);
            if (close < 0) break;
            i = close + 3;
            if (i < src.length() && src.charAt(i) == '\n') { out.append('\n'); i++; }
        }
        return new RichText(out.toString(), runs);
    }

    /** Plain text with `inline code` and **bold**; unmatched markers are kept as typed. */
    private static void prose(String s, StringBuilder out, List<Run> runs) {
        int i = 0;
        while (i < s.length()) {
            char c = s.charAt(i);
            if (c == '`') {
                int e = s.indexOf('`', i + 1);
                if (e > i + 1 && s.indexOf('\n', i) > e - 1 || e > i + 1 && s.indexOf('\n', i) < 0) {
                    int st = out.length();
                    out.append(s, i + 1, e);
                    runs.add(new Run(st, out.length(), Kind.CODE_INLINE));
                    i = e + 1;
                    continue;
                }
            } else if (c == '*' && s.startsWith("**", i)) {
                int e = s.indexOf("**", i + 2);
                if (e > i + 2 && s.substring(i + 2, e).indexOf('\n') < 0) {
                    int st = out.length();
                    out.append(s, i + 2, e);
                    runs.add(new Run(st, out.length(), Kind.BOLD));
                    i = e + 2;
                    continue;
                }
            }
            out.append(c);
            i++;
        }
    }

    static void highlight(String code, int base, String lang, List<Run> runs) {
        boolean markup = lang.equals("html") || lang.equals("htm") || lang.equals("xml") || lang.equals("svg")
                || (lang.isEmpty() && code.trim().startsWith("<"));
        if (!markup) { script(code, 0, code.length(), base, lang.equals("css"), runs); return; }
        int i = 0, n = code.length();
        while (i < n) {
            if (code.startsWith("<!--", i)) {
                int e = code.indexOf("-->", i + 4);
                e = e < 0 ? n : e + 3;
                runs.add(new Run(base + i, base + e, Kind.COMMENT));
                i = e;
            } else if (code.charAt(i) == '<' && i + 1 < n && (Character.isLetter(code.charAt(i + 1))
                    || code.charAt(i + 1) == '/' || code.charAt(i + 1) == '!')) {
                int j = i + 1;
                if (code.charAt(j) == '/' || code.charAt(j) == '!') j++;
                int ns = j;
                while (j < n && (Character.isLetterOrDigit(code.charAt(j)) || code.charAt(j) == '-')) j++;
                String tag = code.substring(ns, j).toLowerCase();
                runs.add(new Run(base + i, base + j, Kind.TAG));
                while (j < n && code.charAt(j) != '>') {          // attributes
                    char c = code.charAt(j);
                    if (c == '"' || c == '\'') {
                        int e = code.indexOf(c, j + 1);
                        e = e < 0 ? n : e + 1;
                        runs.add(new Run(base + j, base + e, Kind.STRING));
                        j = e;
                    } else if (Character.isLetter(c)) {
                        int s = j;
                        while (j < n && (Character.isLetterOrDigit(code.charAt(j)) || code.charAt(j) == '-')) j++;
                        runs.add(new Run(base + s, base + j, Kind.ATTRIBUTE));
                    } else j++;
                }
                if (j < n) { runs.add(new Run(base + j, base + j + 1, Kind.TAG)); j++; }
                i = j;
                if (tag.equals("script") || tag.equals("style")) {   // embedded JavaScript or CSS
                    int e = code.toLowerCase().indexOf("</" + tag, i);
                    if (e < 0) e = n;
                    script(code, i, e, base, tag.equals("style"), runs);
                    i = e;
                }
            } else i++;
        }
    }

    /** JavaScript-like (or CSS) tokens in code[from, to). */
    private static void script(String code, int from, int to, int base, boolean css, List<Run> runs) {
        int i = from;
        while (i < to) {
            char c = code.charAt(i);
            if (c == '/' && i + 1 < to && code.charAt(i + 1) == '/' && !css) {
                int e = code.indexOf('\n', i);
                e = e < 0 || e > to ? to : e;
                runs.add(new Run(base + i, base + e, Kind.COMMENT));
                i = e;
            } else if (c == '#' && !css && (i == from || code.charAt(i - 1) == '\n' || code.charAt(i - 1) == ' ')
                    && (i + 1 >= to || code.charAt(i + 1) == ' ' || code.charAt(i + 1) == '!')) {
                int e = code.indexOf('\n', i);                  // Python / shell comment
                e = e < 0 || e > to ? to : e;
                runs.add(new Run(base + i, base + e, Kind.COMMENT));
                i = e;
            } else if (c == '/' && i + 1 < to && code.charAt(i + 1) == '*') {
                int e = code.indexOf("*/", i + 2);
                e = e < 0 || e + 2 > to ? to : e + 2;
                runs.add(new Run(base + i, base + e, Kind.COMMENT));
                i = e;
            } else if (c == '"' || c == '\'' || c == '`') {
                int j = i + 1;
                while (j < to && code.charAt(j) != c) {
                    if (code.charAt(j) == '\\') j++;
                    else if (code.charAt(j) == '\n' && c != '`') break;
                    j++;
                }
                int e = Math.min(to, j + 1);
                runs.add(new Run(base + i, base + e, Kind.STRING));
                i = e;
            } else if (Character.isDigit(c) && (i == from || !Character.isLetterOrDigit(code.charAt(i - 1))
                    && code.charAt(i - 1) != '_')) {
                int j = i;
                while (j < to && (Character.isLetterOrDigit(code.charAt(j)) || code.charAt(j) == '.')) j++;
                runs.add(new Run(base + i, base + j, Kind.NUMBER));
                i = j;
            } else if (Character.isLetter(c) || c == '_' || c == '$') {
                int j = i;
                while (j < to && (Character.isLetterOrDigit(code.charAt(j)) || code.charAt(j) == '_'
                        || code.charAt(j) == '$' || (css && code.charAt(j) == '-'))) j++;
                String word = code.substring(i, j);
                int k = j;
                while (k < to && code.charAt(k) == ' ') k++;
                if (css) {
                    if (k < to && code.charAt(k) == ':') runs.add(new Run(base + i, base + j, Kind.ATTRIBUTE));
                } else if (KEYWORDS.contains(word)) {
                    runs.add(new Run(base + i, base + j, Kind.KEYWORD));
                } else if (k < to && code.charAt(k) == '(') {
                    runs.add(new Run(base + i, base + j, Kind.FUNCTION));
                }
                i = j;
            } else i++;
        }
    }
}
