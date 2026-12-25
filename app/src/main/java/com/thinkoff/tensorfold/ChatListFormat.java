package com.thinkoff.tensorfold;

import org.json.JSONArray;
import org.json.JSONObject;

import java.time.Instant;
import java.time.LocalDate;
import java.time.ZoneId;
import java.time.format.DateTimeFormatter;
import java.time.temporal.ChronoUnit;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.regex.Pattern;

/**
 * Pure-Java formatting, date-section grouping, marker detection, and light/dark palettes
 * for the redesigned Chats popup card list.
 */
final class ChatListFormat {
    private ChatListFormat() {}

    static final int MAX_TITLE_CHARS = 80;
    static final int MAX_PREVIEW_CHARS = 160;
    private static final long MINUTE_MS = 60_000L;
    private static final long HOUR_MS = 3_600_000L;
    private static final long FUTURE_SKEW_MS = 5L * MINUTE_MS;

    private static final DateTimeFormatter SAME_YEAR_FMT = DateTimeFormatter.ofPattern("MMM d", Locale.US);
    private static final DateTimeFormatter OTHER_YEAR_FMT = DateTimeFormatter.ofPattern("MMM d, yyyy", Locale.US);
    private static final Pattern THINK_BLOCK = Pattern.compile("(?is)<think>.*?</think>");
    private static final Pattern THINK_UNCLOSED = Pattern.compile("(?is)<think>.*$");
    private static final Pattern CODE_FENCE_LINE = Pattern.compile("(?m)^[ \\t]*(?:`{3,}|~{3,})[^\\n]*$");
    private static final Pattern CODE_FENCE_INLINE = Pattern.compile("(?:`{3,}|~{3,})[a-zA-Z0-9_+.-]*");
    private static final Pattern TABLE_SEP_ROW = Pattern.compile(
            "^[ \\t]*\\|?[ \\t]*:?-{2,}:?[ \\t]*(?:\\|[ \\t]*:?-{2,}:?[ \\t]*)+\\|?[ \\t]*$"
                    + "|^[ \\t]*\\|[ \\t]*:?-{2,}:?[ \\t]*\\|[ \\t]*$");
    private static final Pattern HORIZONTAL_RULE = Pattern.compile("^[ \\t]*(?:[-*_][ \\t]*){3,}$");
    private static final Pattern MD_IMAGE = Pattern.compile("!\\[([^\\]]*)]\\([^)]+\\)");
    private static final Pattern MD_LINK = Pattern.compile("\\[([^\\]]+)]\\([^)]+\\)");
    private static final Pattern HEADING_PREFIX = Pattern.compile("(?m)^[ \\t]{0,3}#{1,6}[ \\t]+");
    private static final Pattern HEADING_SUFFIX = Pattern.compile("(?m)[ \\t]+#+[ \\t]*$");
    private static final Pattern BLOCKQUOTE_PREFIX = Pattern.compile("(?m)^[ \\t]*>+[ \\t]?");
    private static final Pattern LIST_BULLET = Pattern.compile("(?m)^[ \\t]*[-*+][ \\t]+");
    private static final Pattern ITALIC_STAR = Pattern.compile("(?<!\\*)\\*(?!\\s)([^*\n]+?)(?<!\\s)\\*(?!\\*)");
    private static final Pattern ITALIC_UNDER = Pattern.compile("(?<![\\p{L}\\p{N}_])_(?!\\s)([^_\n]+?)(?<!\\s)_(?![\\p{L}\\p{N}_])");
    private static final Pattern WHITESPACE = Pattern.compile("\\s+");

    enum DateGroup {
        PINNED("Pinned"),
        TODAY("Today"),
        YESTERDAY("Yesterday"),
        EARLIER_THIS_WEEK("Earlier this week"),
        OLDER("Older");

        final String label;

        DateGroup(String label) {
            this.label = label;
        }
    }

    /** Flat list item for recycled ListView rows: either a section header or a chat card. */
    static final class Row {
        static final int TYPE_HEADER = 0;
        static final int TYPE_CHAT = 1;

        final int type;
        final DateGroup group;
        final String headerLabel;
        final ChatStore.Summary chat;

        private Row(int type, DateGroup group, String headerLabel, ChatStore.Summary chat) {
            this.type = type;
            this.group = group;
            this.headerLabel = headerLabel;
            this.chat = chat;
        }

        static Row header(DateGroup group) {
            return new Row(TYPE_HEADER, group, group.label, null);
        }

        static Row chat(ChatStore.Summary chat) {
            return new Row(TYPE_CHAT, null, null, chat);
        }
    }

    /** Light and dark color palettes with distinct popup vs. card surfaces and active highlight. */
    static final class Palette {
        final boolean dark;
        final int popupBg;
        final int cardBg;
        final int cardBorder;
        final int activeCardBg;
        final int activeCardBorder;
        final int activeAccentBar;
        final int titleColor;
        final int previewColor;
        final int timeColor;
        final int headerColor;
        final int badgeBg;
        final int badgeBorder;
        final int badgeText;
        final int actionTint;
        final int rippleColor;

        private Palette(boolean dark, int popupBg, int cardBg, int cardBorder,
                        int activeCardBg, int activeCardBorder, int activeAccentBar,
                        int titleColor, int previewColor, int timeColor, int headerColor,
                        int badgeBg, int badgeBorder, int badgeText,
                        int actionTint, int rippleColor) {
            this.dark = dark;
            this.popupBg = popupBg;
            this.cardBg = cardBg;
            this.cardBorder = cardBorder;
            this.activeCardBg = activeCardBg;
            this.activeCardBorder = activeCardBorder;
            this.activeAccentBar = activeAccentBar;
            this.titleColor = titleColor;
            this.previewColor = previewColor;
            this.timeColor = timeColor;
            this.headerColor = headerColor;
            this.badgeBg = badgeBg;
            this.badgeBorder = badgeBorder;
            this.badgeText = badgeText;
            this.actionTint = actionTint;
            this.rippleColor = rippleColor;
        }

        static final Palette DARK = new Palette(
                true,
                0xFF10121A, // popupBg (Phosphor smoked-glass sheet)
                0xFF181B28, // cardBg (distinct from popupBg)
                0x17FFFFFF, // cardBorder
                0xFF1A1D36, // activeCardBg (Phosphor electric indigo tint)
                0x736366F1, // activeCardBorder
                0xFF6366F1, // activeAccentBar (electric indigo)
                0xFFFFFFFF, // titleColor
                0xFF9DA4C4, // previewColor
                0xFF7E85A3, // timeColor
                0xFF7E85A3, // headerColor
                0x1A6366F1, // badgeBg
                0x47818CF8, // badgeBorder
                0xFFC7D2FE, // badgeText
                0xFF9DA4C4, // actionTint
                0x286366F1  // rippleColor
        );

        static final Palette LIGHT = new Palette(
                false,
                0xFFF2F2F7, // popupBg (soft light grouped background)
                0xFFFFFFFF, // cardBg (crisp white card distinct from popupBg)
                0x1A000000, // cardBorder
                0xFFEEF2FF, // activeCardBg (soft indigo tint)
                0xB84F46E5, // activeCardBorder
                0xFF4F46E5, // activeAccentBar
                0xFF14141F, // titleColor
                0xFF5A576B, // previewColor
                0xFF6E6A80, // timeColor
                0xFF635F76, // headerColor
                0xFFECEAF5, // badgeBg
                0x1A000000, // badgeBorder
                0xFF3E3856, // badgeText
                0xFF5A576B, // actionTint
                0x1F4F46E5  // rippleColor
        );

        /** App is currently always dark; kept as a single switch for future light-theme support. */
        static final boolean APP_DARK_THEME = true;

        static Palette forDarkMode(boolean dark) {
            return dark ? DARK : LIGHT;
        }

        /** Picks the popup palette from the app's own theme rather than the OS night-mode setting. */
        static Palette forAppTheme(boolean appDarkTheme) {
            return forDarkMode(appDarkTheme);
        }
    }

    /**
     * Resolves the card title: uses the saved title when non-blank, otherwise falls back
     * to the first user message trimmed onto one line (or attachment/image fallback).
     */
    static String resolveTitle(String savedTitle, JSONArray bubbles) {
        String cleanSaved = normalizeOneLine(savedTitle);
        if (!cleanSaved.isEmpty()) {
            return ellipsize(cleanSaved, MAX_TITLE_CHARS);
        }
        return firstUserTitle(bubbles);
    }

    /** Extracts a single-line title from the first user message in {@code bubbles}. */
    static String firstUserTitle(JSONArray bubbles) {
        if (bubbles != null) {
            for (int i = 0; i < bubbles.length(); i++) {
                JSONObject b = bubbles.optJSONObject(i);
                if (b != null && "user".equals(b.optString("role"))) {
                    String t = normalizeOneLine(b.optString("text", ""));
                    if (!t.isEmpty()) return ellipsize(t, MAX_TITLE_CHARS);
                    JSONObject att = b.optJSONObject("attachment");
                    if (att != null) {
                        String fn = normalizeOneLine(att.optString("name", ""));
                        if (!fn.isEmpty()) return ellipsize(fn, MAX_TITLE_CHARS);
                    }
                    if (b.optJSONObject("image") != null) return "[Photo]";
                }
            }
        }
        return "Chat";
    }

    /**
     * Builds a clean 1-2 line preview from the latest message in {@code bubbles},
     * stripping noisy Markdown syntax and collapsing newlines/whitespace with ellipsis.
     */
    static String previewOf(JSONArray bubbles) {
        if (bubbles == null || bubbles.length() == 0) return "";
        for (int i = bubbles.length() - 1; i >= 0; i--) {
            JSONObject b = bubbles.optJSONObject(i);
            if (b == null) continue;
            String cleaned = cleanMarkdownForPreview(b.optString("text", ""));
            if (!cleaned.isEmpty()) {
                return ellipsize(cleaned, MAX_PREVIEW_CHARS);
            }
            JSONObject att = b.optJSONObject("attachment");
            if (att != null) {
                String fn = normalizeOneLine(att.optString("name", ""));
                if (!fn.isEmpty()) return ellipsize("Attached: " + fn, MAX_PREVIEW_CHARS);
                return "Attached document";
            }
            if (b.optJSONObject("image") != null) return "[Photo]";
        }
        return "";
    }

    /** Returns true if any bubble in the chat carries an attached document. */
    static boolean hasAttachedDocument(JSONArray bubbles) {
        if (bubbles == null) return false;
        for (int i = 0; i < bubbles.length(); i++) {
            JSONObject b = bubbles.optJSONObject(i);
            if (b != null && b.optJSONObject("attachment") != null) return true;
        }
        return false;
    }

    /**
     * Returns true if the chat used web lookups (either HTTP(S) verified sources or
     * web search/page-read steps; excludes local library {@code content://} sources).
     */
    static boolean hasWebLookups(JSONArray bubbles) {
        if (bubbles == null) return false;
        for (int i = 0; i < bubbles.length(); i++) {
            JSONObject b = bubbles.optJSONObject(i);
            if (b == null) continue;
            JSONArray sources = b.optJSONArray("sources");
            if (sources != null) {
                for (int s = 0; s < sources.length(); s++) {
                    JSONObject src = sources.optJSONObject(s);
                    if (src == null) continue;
                    String url = src.optString("url", "").trim().toLowerCase(Locale.ROOT);
                    if (url.startsWith("https://") || url.startsWith("http://")) return true;
                }
            }
            JSONArray steps = b.optJSONArray("steps");
            if (steps != null) {
                for (int s = 0; s < steps.length(); s++) {
                    JSONObject st = steps.optJSONObject(s);
                    if (st == null) continue;
                    String sum = st.optString("summary", "").trim();
                    if (sum.startsWith("Searched:") || sum.startsWith("Read:")) return true;
                }
            }
        }
        return false;
    }

    /** Formats a compact right-aligned relative time ("Just now", "15 m ago", "2 h ago", "Yesterday", "3 d ago", "Dec 3"). */
    static String formatRelativeTime(long timestampMs, long nowMs, ZoneId zone) {
        if (timestampMs <= 0L) return "";
        ZoneId z = zone != null ? zone : ZoneId.systemDefault();
        long diffMs = nowMs - timestampMs;
        if (diffMs < 0L && diffMs > -FUTURE_SKEW_MS) return "Just now";
        if (diffMs >= 0L && diffMs < MINUTE_MS) return "Just now";
        if (diffMs >= 0L && diffMs < HOUR_MS) {
            return (diffMs / MINUTE_MS) + " m ago";
        }

        LocalDate msgDate = Instant.ofEpochMilli(timestampMs).atZone(z).toLocalDate();
        LocalDate nowDate = Instant.ofEpochMilli(nowMs).atZone(z).toLocalDate();
        long daysBetween = ChronoUnit.DAYS.between(msgDate, nowDate);
        if (daysBetween == 0 && diffMs >= 0L) {
            long hours = Math.max(1L, diffMs / HOUR_MS);
            return hours + " h ago";
        }
        if (daysBetween == 1) return "Yesterday";
        if (daysBetween >= 2 && daysBetween <= 6) return daysBetween + " d ago";
        if (daysBetween > 0 && msgDate.getYear() == nowDate.getYear()) {
            return SAME_YEAR_FMT.format(msgDate);
        }
        return OTHER_YEAR_FMT.format(msgDate);
    }

    /** Maps a chat timestamp into one of the four date section headers. */
    static DateGroup dateGroup(long timestampMs, long nowMs, ZoneId zone) {
        if (timestampMs <= 0L) return DateGroup.OLDER;
        ZoneId z = zone != null ? zone : ZoneId.systemDefault();
        LocalDate msgDate = Instant.ofEpochMilli(timestampMs).atZone(z).toLocalDate();
        LocalDate nowDate = Instant.ofEpochMilli(nowMs).atZone(z).toLocalDate();
        long daysBetween = ChronoUnit.DAYS.between(msgDate, nowDate);
        if (daysBetween <= 0) return DateGroup.TODAY;
        if (daysBetween == 1) return DateGroup.YESTERDAY;
        if (daysBetween <= 6) return DateGroup.EARLIER_THIS_WEEK;
        return DateGroup.OLDER;
    }

    /**
     * Groups newest-first chat summaries under section headers (Pinned, Today, Yesterday,
     * Earlier this week, Older), emitting only non-empty sections.
     */
    static List<Row> buildRows(List<ChatStore.Summary> chats, long nowMs, ZoneId zone) {
        List<Row> rows = new ArrayList<>();
        if (chats == null || chats.isEmpty()) return rows;
        DateGroup current = null;
        for (ChatStore.Summary c : chats) {
            if (c == null) continue;
            DateGroup g = c.pinned ? DateGroup.PINNED : dateGroup(c.updated, nowMs, zone);
            if (g != current) {
                rows.add(Row.header(g));
                current = g;
            }
            rows.add(Row.chat(c));
        }
        return rows;
    }

    /** Instant case-insensitive local search across title and preview. */
    static List<ChatStore.Summary> filter(List<ChatStore.Summary> chats, String query) {
        if (chats == null || chats.isEmpty()) return new ArrayList<>();
        String q = normalizeOneLine(query).toLowerCase(Locale.ROOT);
        if (q.isEmpty()) return new ArrayList<>(chats);
        List<ChatStore.Summary> out = new ArrayList<>();
        for (ChatStore.Summary c : chats) {
            if (c == null) continue;
            String title = c.title != null ? c.title.toLowerCase(Locale.ROOT) : "";
            String prev = c.preview != null ? c.preview.toLowerCase(Locale.ROOT) : "";
            if (title.contains(q) || prev.contains(q)) out.add(c);
        }
        return out;
    }

    static String normalizeOneLine(String raw) {
        if (raw == null || raw.isEmpty()) return "";
        return WHITESPACE.matcher(raw).replaceAll(" ").trim();
    }

    static String cleanMarkdownForPreview(String raw) {
        if (raw == null || raw.isEmpty()) return "";
        String s = THINK_BLOCK.matcher(raw).replaceAll(" ");
        s = THINK_UNCLOSED.matcher(s).replaceAll(" ");
        s = CODE_FENCE_LINE.matcher(s).replaceAll("");
        s = CODE_FENCE_INLINE.matcher(s).replaceAll(" ");

        // Strip markdown table separator rows and table pipes line by line so cells stay readable.
        String[] lines = s.split("\\r?\\n", -1);
        StringBuilder sb = new StringBuilder(s.length());
        for (String line : lines) {
            if (TABLE_SEP_ROW.matcher(line).matches() || HORIZONTAL_RULE.matcher(line).matches()) {
                continue;
            }
            if (line.indexOf('|') >= 0) {
                String cleanedRow = cleanTableRow(line);
                if (!cleanedRow.isEmpty()) {
                    if (sb.length() > 0) sb.append('\n');
                    sb.append(cleanedRow);
                }
            } else {
                if (sb.length() > 0) sb.append('\n');
                sb.append(line);
            }
        }
        s = sb.toString();

        s = MD_IMAGE.matcher(s).replaceAll("$1");
        s = MD_LINK.matcher(s).replaceAll("$1");
        s = HEADING_PREFIX.matcher(s).replaceAll("");
        s = HEADING_SUFFIX.matcher(s).replaceAll("");
        s = BLOCKQUOTE_PREFIX.matcher(s).replaceAll("");
        s = LIST_BULLET.matcher(s).replaceAll("");
        s = s.replace("***", "").replace("___", "")
                .replace("**", "").replace("__", "")
                .replace("~~", "").replace("`", "");
        s = ITALIC_STAR.matcher(s).replaceAll("$1");
        s = ITALIC_UNDER.matcher(s).replaceAll("$1");
        return normalizeOneLine(s);
    }

    private static String cleanTableRow(String line) {
        String unescaped = line.replace("\\|", "\u0000");
        String[] cells = unescaped.split("\\|", -1);
        StringBuilder out = new StringBuilder();
        for (String rawCell : cells) {
            String cell = rawCell.replace('\u0000', ' ').trim();
            if (cell.isEmpty()) continue;
            if (out.length() > 0) out.append(" · ");
            out.append(cell);
        }
        return out.toString();
    }

    static String ellipsize(String s, int maxChars) {
        if (s == null) return "";
        if (maxChars <= 1 || s.length() <= maxChars) return s;
        return s.substring(0, maxChars - 1).trim() + "…";
    }
}
