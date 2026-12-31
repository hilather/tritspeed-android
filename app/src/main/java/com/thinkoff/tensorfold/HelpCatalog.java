package com.thinkoff.tensorfold;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Pure-Java parser and capability filter for the in-app Help explainer ({@code res/raw/help.md}, Item 9).
 *
 * Each card carries plain-language copy (what it is for, where to find it, an example, and any time/memory/battery
 * cost) plus optional {@code requires:} engine capability flags so cards for features absent on the user's build
 * are hidden automatically.
 */
final class HelpCatalog {
    private HelpCatalog() {}

    /** Every settings section in Settings must be explained by at least one Help card (verified by HelpCatalogTest). */
    static final String[] REQUIRED_SETTINGS_SECTIONS = {
            "system",
            "voice",
            "thinking",
            "context_window",
            "performance_heat",
            "heretic",
            "dry",
            "tools",
            "web_lookups",
            "library",
            "models",
            "custom_model_url",
            "model_files",
            "connect_server",
            "about",
            "advanced"
    };

    static final class Card {
        final String id;
        final String title;
        final String summary;
        final String where;
        final String example;
        final String cost;
        final Set<String> requires;
        final Set<String> sections;

        Card(String id, String title, String summary, String where, String example, String cost,
             Set<String> requires, Set<String> sections) {
            this.id = id == null ? "" : id.trim();
            this.title = title == null ? "" : title.trim();
            this.summary = summary == null ? "" : summary.trim();
            this.where = where == null ? "" : where.trim();
            this.example = example == null ? "" : example.trim();
            this.cost = cost == null ? "" : cost.trim();
            this.requires = requires == null || requires.isEmpty()
                    ? Collections.emptySet()
                    : Collections.unmodifiableSet(new LinkedHashSet<>(requires));
            this.sections = sections == null || sections.isEmpty()
                    ? Collections.emptySet()
                    : Collections.unmodifiableSet(new LinkedHashSet<>(sections));
        }

        /** Combined user-visible plain text of this card (inline markdown markers stripped for clean search/audits). */
        String visibleText() {
            StringBuilder sb = new StringBuilder(title);
            if (!summary.isEmpty()) sb.append('\n').append(summary);
            if (!where.isEmpty()) sb.append("\nWhere: ").append(where);
            if (!example.isEmpty()) sb.append("\nExample: ").append(example);
            if (!cost.isEmpty()) sb.append("\nCost: ").append(cost);
            return sb.toString().replace("`", "").replace("**", "");
        }
    }

    private enum Field { SUMMARY, WHERE, EXAMPLE, COST }

    private static final Pattern META_COMMENT_RE = Pattern.compile("^<!--\\s*(.*?)\\s*-->$");

    /** Parses {@code res/raw/help.md} into an ordered list of feature cards. */
    static List<Card> parse(String markdown) {
        if (markdown == null || markdown.trim().isEmpty()) return Collections.emptyList();
        String norm = markdown;
        if (norm.startsWith("\uFEFF")) norm = norm.substring(1);
        norm = norm.replace("\r\n", "\n").replace('\r', '\n');
        String[] lines = norm.split("\n", -1);

        List<Card> out = new ArrayList<>();
        String pendingId = "";
        Set<String> pendingRequires = new LinkedHashSet<>();
        Set<String> pendingSections = new LinkedHashSet<>();

        String curId = null;
        String curTitle = null;
        Set<String> curRequires = null;
        Set<String> curSections = null;
        StringBuilder curSummary = new StringBuilder();
        StringBuilder curWhere = new StringBuilder();
        StringBuilder curExample = new StringBuilder();
        StringBuilder curCost = new StringBuilder();
        Field activeField = Field.SUMMARY;

        for (String rawLine : lines) {
            String line = rawLine.trim();
            if (line.startsWith("# ")) {
                if (curTitle != null) {
                    out.add(new Card(curId, curTitle, curSummary.toString(), curWhere.toString(),
                            curExample.toString(), curCost.toString(), curRequires, curSections));
                    curTitle = null;
                }
                continue; // top-level heading
            }
            Matcher mm = META_COMMENT_RE.matcher(line);
            if (mm.matches()) {
                String body = mm.group(1);
                if (isMetadataComment(body)) {
                    // Metadata comment introduces the next card: flush any open card, then merge pending metadata.
                    if (curTitle != null) {
                        out.add(new Card(curId, curTitle, curSummary.toString(), curWhere.toString(),
                                curExample.toString(), curCost.toString(), curRequires, curSections));
                        curTitle = null;
                    }
                    String metaId = extractMetaId(body);
                    if (!metaId.isEmpty()) pendingId = metaId;
                    parseMeta(body, pendingRequires, pendingSections);
                }
                // Non-metadata editor/translator comments are ignored without disrupting the open card or pending metadata.
                continue;
            }
            if (line.startsWith("## ")) {
                if (curTitle != null) {
                    out.add(new Card(curId, curTitle, curSummary.toString(), curWhere.toString(),
                            curExample.toString(), curCost.toString(), curRequires, curSections));
                }
                curTitle = line.substring(3).trim();
                curId = pendingId.isEmpty() ? slugify(curTitle) : pendingId;
                curRequires = pendingRequires;
                curSections = pendingSections;
                pendingId = "";
                pendingRequires = new LinkedHashSet<>();
                pendingSections = new LinkedHashSet<>();
                curSummary.setLength(0);
                curWhere.setLength(0);
                curExample.setLength(0);
                curCost.setLength(0);
                activeField = Field.SUMMARY;
                continue;
            }
            if (curTitle == null || line.isEmpty()) continue;

            if (line.startsWith("**Where:**")) {
                activeField = Field.WHERE;
                appendField(curWhere, line.substring("**Where:**".length()).trim());
            } else if (line.startsWith("**Example:**")) {
                activeField = Field.EXAMPLE;
                appendField(curExample, line.substring("**Example:**".length()).trim());
            } else if (line.startsWith("**Cost:**")) {
                activeField = Field.COST;
                appendField(curCost, line.substring("**Cost:**".length()).trim());
            } else {
                switch (activeField) {
                    case WHERE: appendField(curWhere, line); break;
                    case EXAMPLE: appendField(curExample, line); break;
                    case COST: appendField(curCost, line); break;
                    default: appendField(curSummary, line); break;
                }
            }
        }

        if (curTitle != null) {
            out.add(new Card(curId, curTitle, curSummary.toString(), curWhere.toString(),
                    curExample.toString(), curCost.toString(), curRequires, curSections));
        }
        return out;
    }

    private static void appendField(StringBuilder sb, String text) {
        if (text == null || text.isEmpty()) return;
        if (sb.length() > 0) sb.append(' ');
        sb.append(text);
    }

    /** Returns only cards whose required {@link EngineCaps} flags are enabled on this build. */
    static List<Card> filterVisible(List<Card> all, EngineCaps caps) {
        if (all == null || all.isEmpty()) return Collections.emptyList();
        EngineCaps c = caps != null ? caps : EngineCaps.DEFAULT;
        List<Card> visible = new ArrayList<>();
        for (Card card : all) {
            boolean ok = true;
            for (String req : card.requires) {
                if (!c.hasFlag(req)) {
                    ok = false;
                    break;
                }
            }
            if (ok) visible.add(card);
        }
        return visible;
    }

    /** Filters visible cards by a plain case-insensitive substring query. */
    static List<Card> search(List<Card> cards, String query) {
        if (cards == null || cards.isEmpty()) return Collections.emptyList();
        String q = query == null ? "" : query.trim().toLowerCase(Locale.ROOT);
        if (q.isEmpty()) return cards;
        List<Card> out = new ArrayList<>();
        for (Card c : cards) {
            if (c.visibleText().toLowerCase(Locale.ROOT).contains(q)) {
                out.add(c);
            }
        }
        return out;
    }

    private static boolean isMetadataComment(String meta) {
        for (String part : meta.split(";")) {
            String p = part.trim();
            int colon = p.indexOf(':');
            if (colon < 0) continue;
            String key = p.substring(0, colon).trim().toLowerCase(Locale.ROOT);
            if ("id".equals(key) || "requires".equals(key) || "sections".equals(key) || "section".equals(key)) {
                return true;
            }
        }
        return false;
    }

    private static String extractMetaId(String meta) {
        for (String part : meta.split(";")) {
            String p = part.trim();
            if (p.toLowerCase(Locale.ROOT).startsWith("id:")) {
                return p.substring(3).trim();
            }
        }
        return "";
    }

    private static void parseMeta(String meta, Set<String> requires, Set<String> sections) {
        for (String part : meta.split(";")) {
            String p = part.trim();
            int colon = p.indexOf(':');
            if (colon < 0) continue;
            String key = p.substring(0, colon).trim().toLowerCase(Locale.ROOT);
            String val = p.substring(colon + 1).trim();
            if ("requires".equals(key)) {
                for (String tok : val.split(",")) {
                    String t = tok.trim().toLowerCase(Locale.ROOT);
                    if (!t.isEmpty()) requires.add(t);
                }
            } else if ("sections".equals(key) || "section".equals(key)) {
                for (String tok : val.split(",")) {
                    String t = tok.trim().toLowerCase(Locale.ROOT);
                    if (!t.isEmpty()) sections.add(t);
                }
            }
        }
    }

    private static String slugify(String title) {
        return title.toLowerCase(Locale.ROOT).replaceAll("[^a-z0-9]+", "_").replaceAll("^_|_$", "");
    }
}
