package com.thinkoff.tensorfold;

import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.Deque;
import java.util.HashSet;
import java.util.Locale;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Pure-Java linear-time allowlist SVG sanitizer for inline model-generated diagrams (Item 6).
 *
 * Defense-in-depth (paired with a network-locked, JS-disabled WebView):
 *  - Explicit allowlist of safe geometric/graphics SVG elements (drops script, foreignObject, iframe,
 *    img, a, HTML5 breakout tags, SMIL animate/set, image/feImage, etc. along with unsafe subtrees)
 *  - Drops XML prologs, DOCTYPE/ENTITY declarations (including internal subsets), and comments
 *  - Strips CDATA/raw-angle-brackets inside <style> so </style> HTML5 breakout is impossible
 *  - Strips CSS comments & backslash escapes before validating CSS, blocking @import, image-set(),
 *    expression(), javascript:, vbscript:, data:, and any external url(...)
 *  - Allows only local fragment references (#id) for href/xlink:href and CSS url(#id)
 *  - Enforces a 256 KB input size cap
 */
final class SvgSanitizer {
    private SvgSanitizer() {}

    static final int MAX_SVG_BYTES = 256 * 1024;

    private static final Set<String> ALLOWED_TAGS = new HashSet<>(Arrays.asList(
            "svg", "g", "defs", "symbol", "use", "title", "desc",
            "path", "rect", "circle", "ellipse", "line", "polyline", "polygon",
            "text", "tspan", "textpath",
            "lineargradient", "radialgradient", "stop",
            "clippath", "mask", "pattern", "marker",
            "filter", "fegaussianblur", "feoffset", "feblend", "fecolormatrix",
            "fecomponenttransfer", "fefuncr", "fefuncg", "fefuncb", "fefunca",
            "fecomposite", "feflood", "femerge", "femergenode", "fedropshadow",
            "style"
    ));

    /** Dangerous container elements whose entire inner text/subtree must be discarded. */
    private static final Set<String> DROP_SUBTREE_TAGS = new HashSet<>(Arrays.asList(
            "script", "foreignobject", "iframe", "object", "embed", "applet", "feimage", "image",
            "audio", "video", "form", "textarea", "select", "noscript", "template",
            "handler", "listener", "animate", "animatetransform", "animatecolor", "animatemotion", "set"
    ));

    /** Metadata elements whose body must remain plain escaped text (no nested markup/breakouts). */
    private static final Set<String> PLAIN_TEXT_TAGS = new HashSet<>(Arrays.asList("title", "desc"));

    private static final Set<String> URL_ATTRS = new HashSet<>(Arrays.asList(
            "href", "xlink:href", "src", "action", "formaction", "poster", "data", "codebase"
    ));

    private static final Pattern CSS_COMMENT_RE = Pattern.compile("/\\*[\\s\\S]*?\\*/");
    private static final Pattern CSS_ESCAPE_RE = Pattern.compile("\\\\(?:[0-9a-fA-F]{1,6}\\s?|.)");
    private static final Pattern CSS_IMPORT_RE = Pattern.compile("(?is)@import\\b[^;\\n]*(?:;|$)");
    private static final Pattern CSS_FONT_FACE_RE = Pattern.compile("(?is)@font-face\\b\\s*\\{[^}]*(?:\\}|$)");
    private static final Pattern CSS_DANGEROUS_RE = Pattern.compile(
            "(?i)(?:expression\\s*\\(|javascript\\s*:|vbscript\\s*:|behavior\\s*:|(?:-webkit-)?image-set\\s*\\(|data\\s*:)");
    private static final Pattern CSS_URL_RE = Pattern.compile("(?i)url\\s*\\(([^)]*)\\)");
    private static final Pattern CSS_EXTERNAL_SCHEME_RE = Pattern.compile("(?i)(?:https?:|//|file:|ftp:)");
    private static final Pattern XML_ENTITY_RE = Pattern.compile(
            "&(?:#x([0-9a-fA-F]{1,6});?|#([0-9]{1,7});?|([A-Za-z][A-Za-z0-9]{1,15});)");
    private static final Pattern ATTR_RE = Pattern.compile(
            "([A-Za-z_][A-Za-z0-9_:\\-.]*)\\s*=\\s*(?:\"([^\"]*)\"|'([^']*)'|([^\\s\"'=<>`]+))");
    private static final Pattern LOCAL_FRAGMENT = Pattern.compile("^#[A-Za-z_][A-Za-z0-9_:\\-.]*$");

    private static final class OpenTag {
        final String localName;
        final String rawName;
        OpenTag(String localName, String rawName) {
            this.localName = localName;
            this.rawName = rawName;
        }
    }

    /**
     * Sanitizes an SVG string. Returns clean {@code <svg ...>...</svg>} markup, or {@code null}
     * if the input is empty, oversized, or does not contain a valid root {@code <svg>} element.
     */
    static String sanitize(String raw) {
        if (raw == null) return null;
        String s = raw.trim();
        if (s.isEmpty() || s.length() > MAX_SVG_BYTES) return null;

        int svgStart = indexOfTagIgnoreCase(s, "<svg");
        if (svgStart < 0) return null;
        int svgEnd = lastIndexOfIgnoreCase(s, "</svg>");
        if (svgEnd < svgStart) return null;
        s = s.substring(svgStart, svgEnd + 6);

        StringBuilder out = new StringBuilder(s.length());
        int n = s.length();
        int i = 0;
        int skipDepth = 0;
        String skipTag = null;
        boolean inStyle = false;
        StringBuilder styleBuf = new StringBuilder();
        String plainTextTag = null;
        StringBuilder plainTextBuf = new StringBuilder();
        Deque<OpenTag> openTags = new ArrayDeque<>();
        boolean sawRootSvg = false;

        while (i < n) {
            int lt = s.indexOf('<', i);
            if (lt < 0) {
                if (skipDepth == 0) {
                    if (inStyle) styleBuf.append(s, i, n);
                    else if (plainTextTag != null) plainTextBuf.append(s, i, n);
                    else out.append(escapeXmlText(s.substring(i, n)));
                }
                break;
            }
            if (lt > i && skipDepth == 0) {
                if (inStyle) styleBuf.append(s, i, lt);
                else if (plainTextTag != null) plainTextBuf.append(s, i, lt);
                else out.append(escapeXmlText(s.substring(i, lt)));
            }

            // Comments: <!-- ... -->
            if (s.startsWith("<!--", lt)) {
                int end = s.indexOf("-->", lt + 4);
                i = end < 0 ? n : end + 3;
                continue;
            }
            // CDATA: <![CDATA[ ... ]]>
            if (s.startsWith("<![CDATA[", lt)) {
                int end = s.indexOf("]]>", lt + 9);
                if (end < 0) break;
                if (skipDepth == 0) {
                    String inner = s.substring(lt + 9, end);
                    if (inStyle) {
                        // Drop any CDATA inside <style> containing '<' (HTML5 </style> breakout attempt).
                        if (inner.indexOf('<') < 0) {
                            styleBuf.append(inner);
                        }
                    } else if (plainTextTag != null) {
                        if (inner.indexOf('<') < 0) {
                            plainTextBuf.append(inner);
                        }
                    } else {
                        out.append(escapeXmlText(inner));
                    }
                }
                i = end + 3;
                continue;
            }
            // Processing instructions or DOCTYPE/ENTITY declarations (including internal [...] subsets).
            if (lt + 1 < n && (s.charAt(lt + 1) == '?' || s.charAt(lt + 1) == '!')) {
                int gt = findDeclarationEnd(s, lt + 2);
                i = gt < 0 ? n : gt + 1;
                continue;
            }

            int gt = findTagEnd(s, lt + 1);
            if (gt < 0) break;

            String inside = s.substring(lt + 1, gt).trim();
            i = gt + 1;
            if (inside.isEmpty()) continue;

            boolean closing = inside.charAt(0) == '/';
            boolean selfClosing = !closing && inside.endsWith("/");
            String body = closing ? inside.substring(1).trim()
                    : (selfClosing ? inside.substring(0, inside.length() - 1).trim() : inside);

            int nameEnd = 0;
            while (nameEnd < body.length() && !Character.isWhitespace(body.charAt(nameEnd))) nameEnd++;
            if (nameEnd == 0) continue;

            String rawName = body.substring(0, nameEnd);
            String tag = rawName.toLowerCase(Locale.ROOT);
            int colon = tag.indexOf(':');
            String localTag = colon >= 0 ? tag.substring(colon + 1) : tag;
            String attrPart = nameEnd < body.length() ? body.substring(nameEnd) : "";

            if (skipDepth > 0) {
                if (localTag.equals(skipTag)) {
                    if (closing) {
                        skipDepth--;
                        if (skipDepth == 0) skipTag = null;
                    } else if (!selfClosing) {
                        skipDepth++;
                    }
                }
                continue;
            }

            if (inStyle) {
                if (closing && "style".equals(localTag)) {
                    out.append(sanitizeCss(styleBuf.toString()));
                    styleBuf.setLength(0);
                    closeMatchingTag(openTags, "style", out);
                    inStyle = false;
                }
                continue;
            }

            if (plainTextTag != null) {
                if (closing && plainTextTag.equals(localTag)) {
                    out.append(escapeXmlText(plainTextBuf.toString()));
                    plainTextBuf.setLength(0);
                    closeMatchingTag(openTags, plainTextTag, out);
                    plainTextTag = null;
                }
                // Drop any nested tags inside <title>/<desc> so HTML5 breakouts cannot smuggle markup.
                continue;
            }

            if (DROP_SUBTREE_TAGS.contains(localTag)) {
                if (!closing && !selfClosing) {
                    skipDepth = 1;
                    skipTag = localTag;
                }
                continue;
            }

            if (!ALLOWED_TAGS.contains(localTag) || !isSafeTagName(rawName)) {
                // Unknown or disallowed tag (e.g. <img>, <div>, <a>): drop the tag itself.
                continue;
            }

            if (closing) {
                closeMatchingTag(openTags, localTag, out);
                continue;
            }

            if ("svg".equals(localTag)) sawRootSvg = true;

            String cleanAttrs = sanitizeAttributes(attrPart, "svg".equals(localTag));
            out.append('<').append(rawName).append(cleanAttrs);
            if (selfClosing) {
                out.append("/>");
            } else {
                out.append('>');
                openTags.push(new OpenTag(localTag, rawName));
                if ("style".equals(localTag)) {
                    inStyle = true;
                    styleBuf.setLength(0);
                } else if (PLAIN_TEXT_TAGS.contains(localTag)) {
                    plainTextTag = localTag;
                    plainTextBuf.setLength(0);
                }
            }
        }

        if (inStyle) {
            out.append(sanitizeCss(styleBuf.toString()));
            styleBuf.setLength(0);
        }
        if (plainTextTag != null) {
            out.append(escapeXmlText(plainTextBuf.toString()));
            plainTextBuf.setLength(0);
        }
        while (!openTags.isEmpty()) {
            out.append("</").append(openTags.pop().rawName).append('>');
        }

        if (!sawRootSvg) return null;
        String result = out.toString().trim();
        if (result.isEmpty() || !result.toLowerCase(Locale.ROOT).startsWith("<svg")) return null;
        return result;
    }

    private static void closeMatchingTag(Deque<OpenTag> openTags, String localTag, StringBuilder out) {
        boolean found = false;
        for (OpenTag t : openTags) {
            if (t.localName.equals(localTag)) {
                found = true;
                break;
            }
        }
        if (!found) return;
        while (!openTags.isEmpty()) {
            OpenTag top = openTags.pop();
            out.append("</").append(top.rawName).append('>');
            if (top.localName.equals(localTag)) break;
        }
    }

    private static String sanitizeAttributes(String attrPart, boolean isRootSvg) {
        StringBuilder sb = new StringBuilder();
        boolean hasXmlns = false;
        Matcher m = ATTR_RE.matcher(attrPart);
        while (m.find()) {
            String name = m.group(1);
            String lower = name.toLowerCase(Locale.ROOT);
            String rawVal = m.group(2) != null ? m.group(2)
                    : (m.group(3) != null ? m.group(3) : m.group(4));
            // Decode XML/HTML entities BEFORE validating URL/CSS/scheme payloads (blocks &#x75;rl, &#x6a;avascript:).
            String val = stripControlChars(decodeXmlEntities(rawVal == null ? "" : rawVal));

            if (lower.startsWith("on")) continue;
            if ("xmlns".equals(lower)) {
                hasXmlns = true;
                sb.append(" xmlns=\"http://www.w3.org/2000/svg\"");
                continue;
            }
            if (URL_ATTRS.contains(lower) || lower.endsWith(":href")) {
                String trimmed = val.trim();
                if (!LOCAL_FRAGMENT.matcher(trimmed).matches()) {
                    continue;
                }
                sb.append(' ').append(name).append("=\"").append(escapeXmlAttr(trimmed)).append('"');
                continue;
            }
            if ("style".equals(lower)) {
                String safeCss = sanitizeCss(val);
                if (!safeCss.isEmpty()) {
                    sb.append(" style=\"").append(escapeXmlAttr(safeCss)).append('"');
                }
                continue;
            }
            String compactLower = val.replaceAll("\\s+", "").toLowerCase(Locale.ROOT);
            if (compactLower.startsWith("javascript:") || compactLower.startsWith("vbscript:")
                    || compactLower.startsWith("data:") || val.contains("\\")) {
                continue;
            }
            String safeVal = sanitizeCssUrls(val);
            if (CSS_EXTERNAL_SCHEME_RE.matcher(safeVal).find()) continue;
            sb.append(' ').append(name).append("=\"").append(escapeXmlAttr(safeVal)).append('"');
        }
        if (isRootSvg && !hasXmlns) {
            sb.insert(0, " xmlns=\"http://www.w3.org/2000/svg\"");
        }
        return sb.toString();
    }

    /**
     * Hardened CSS sanitizer for SVG {@code <style>} blocks and {@code style=""} attributes:
     * decodes XML entities, strips comments, backslash escapes (preventing {@code \75rl(...)} / {@code @\69mport}),
     * angle brackets (preventing {@code </style>} breakout), {@code @import}, {@code @font-face}, {@code image-set()},
     * dangerous schemes, and any {@code url(...)} other than local {@code url(#id)}.
     */
    static String sanitizeCss(String css) {
        if (css == null || css.isEmpty()) return "";
        String cleaned = stripControlChars(decodeXmlEntities(css));
        cleaned = CSS_COMMENT_RE.matcher(cleaned).replaceAll("");
        cleaned = CSS_ESCAPE_RE.matcher(cleaned).replaceAll("");
        cleaned = cleaned.replace('<', ' ').replace('>', ' ');
        cleaned = CSS_IMPORT_RE.matcher(cleaned).replaceAll("");
        cleaned = CSS_FONT_FACE_RE.matcher(cleaned).replaceAll("");
        cleaned = CSS_DANGEROUS_RE.matcher(cleaned).replaceAll("");
        cleaned = sanitizeCssUrls(cleaned);
        String lower = cleaned.toLowerCase(Locale.ROOT);
        if (CSS_EXTERNAL_SCHEME_RE.matcher(cleaned).find()
                || lower.contains("@import")
                || lower.contains("@font-face")) {
            return "";
        }
        return cleaned.trim();
    }

    /** Decodes XML/HTML numeric and common named entities (including repeated encoding passes, bounded to 2 passes). */
    private static String decodeXmlEntities(String s) {
        if (s == null || s.indexOf('&') < 0) return s == null ? "" : s;
        String cur = s;
        for (int pass = 0; pass < 2 && cur.indexOf('&') >= 0; pass++) {
            Matcher m = XML_ENTITY_RE.matcher(cur);
            StringBuffer sb = new StringBuffer();
            boolean changed = false;
            while (m.find()) {
                String repl = null;
                if (m.group(1) != null) {
                    try {
                        int cp = Integer.parseInt(m.group(1), 16);
                        if (cp > 0 && cp <= 0x10FFFF) repl = new String(Character.toChars(cp));
                    } catch (IllegalArgumentException ignored) {}
                } else if (m.group(2) != null) {
                    try {
                        int cp = Integer.parseInt(m.group(2), 10);
                        if (cp > 0 && cp <= 0x10FFFF) repl = new String(Character.toChars(cp));
                    } catch (IllegalArgumentException ignored) {}
                } else if (m.group(3) != null) {
                    String ent = m.group(3).toLowerCase(Locale.ROOT);
                    if ("amp".equals(ent)) repl = "&";
                    else if ("lt".equals(ent)) repl = "<";
                    else if ("gt".equals(ent)) repl = ">";
                    else if ("quot".equals(ent)) repl = "\"";
                    else if ("apos".equals(ent)) repl = "'";
                    else if ("colon".equals(ent)) repl = ":";
                    else if ("tab".equals(ent)) repl = "\t";
                    else if ("newline".equals(ent)) repl = "\n";
                }
                if (repl != null) {
                    changed = true;
                    m.appendReplacement(sb, Matcher.quoteReplacement(repl));
                } else {
                    m.appendReplacement(sb, Matcher.quoteReplacement(m.group(0)));
                }
            }
            m.appendTail(sb);
            cur = sb.toString();
            if (!changed) break;
        }
        return cur;
    }

    private static String stripControlChars(String s) {
        if (s == null || s.isEmpty()) return "";
        StringBuilder sb = new StringBuilder(s.length());
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c >= 0x20 || c == '\t' || c == '\n' || c == '\r') {
                sb.append(c);
            }
        }
        return sb.toString();
    }

    private static String sanitizeCssUrls(String s) {
        if (s == null || !s.toLowerCase(Locale.ROOT).contains("url")) return s;
        Matcher m = CSS_URL_RE.matcher(s);
        StringBuffer sb = new StringBuffer();
        while (m.find()) {
            String inner = m.group(1).trim();
            if ((inner.startsWith("\"") && inner.endsWith("\"")) || (inner.startsWith("'") && inner.endsWith("'"))) {
                inner = inner.substring(1, inner.length() - 1).trim();
            }
            if (LOCAL_FRAGMENT.matcher(inner).matches()) {
                m.appendReplacement(sb, Matcher.quoteReplacement("url(" + inner + ")"));
            } else {
                m.appendReplacement(sb, "none");
            }
        }
        m.appendTail(sb);
        // Strip any remaining unclosed url(
        String out = sb.toString();
        if (out.toLowerCase(Locale.ROOT).matches("(?s).*url\\s*\\([^)]*$")) {
            out = out.replaceAll("(?is)url\\s*\\([^)]*$", "none");
        }
        return out;
    }

    private static boolean isSafeTagName(String name) {
        if (name == null || name.isEmpty()) return false;
        for (int i = 0; i < name.length(); i++) {
            char c = name.charAt(i);
            boolean ok = Character.isLetterOrDigit(c) || c == '-' || c == '_' || c == ':';
            if (!ok) return false;
        }
        return Character.isLetter(name.charAt(0));
    }

    private static int findTagEnd(String s, int from) {
        char quote = 0;
        for (int i = from; i < s.length(); i++) {
            char c = s.charAt(i);
            if (quote != 0) {
                if (c == quote) quote = 0;
            } else if (c == '"' || c == '\'') {
                quote = c;
            } else if (c == '>') {
                return i;
            }
        }
        return -1;
    }

    /** Handles DOCTYPE declarations with nested [...] internal subsets like <!DOCTYPE svg [<!ENTITY ...>]>. */
    private static int findDeclarationEnd(String s, int from) {
        int bracketDepth = 0;
        char quote = 0;
        for (int i = from; i < s.length(); i++) {
            char c = s.charAt(i);
            if (quote != 0) {
                if (c == quote) quote = 0;
            } else if (c == '"' || c == '\'') {
                quote = c;
            } else if (c == '[') {
                bracketDepth++;
            } else if (c == ']' && bracketDepth > 0) {
                bracketDepth--;
            } else if (c == '>' && bracketDepth == 0) {
                return i;
            }
        }
        return -1;
    }

    private static int indexOfTagIgnoreCase(String s, String needle) {
        String lower = s.toLowerCase(Locale.ROOT);
        int idx = 0;
        while ((idx = lower.indexOf(needle, idx)) >= 0) {
            int after = idx + needle.length();
            if (after < lower.length()) {
                char c = lower.charAt(after);
                if (c == '>' || c == '/' || Character.isWhitespace(c)) return idx;
            }
            idx = after;
        }
        return -1;
    }

    private static int lastIndexOfIgnoreCase(String s, String needle) {
        return s.toLowerCase(Locale.ROOT).lastIndexOf(needle);
    }

    private static String escapeXmlAttr(String s) {
        return s.replace("&", "&amp;").replace("\"", "&quot;").replace("<", "&lt;").replace(">", "&gt;");
    }

    private static String escapeXmlText(String s) {
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;");
    }
}
