package com.thinkoff.tensorfold;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.nio.file.Files;
import java.time.ZoneId;
import java.time.ZonedDateTime;
import java.util.Arrays;
import java.util.List;

/**
 * JVM unit tests for the redesigned Chats popup card list:
 *  - Title resolution (saved custom title vs. first user message trimmed, attachment/image fallbacks, truncation)
 *  - Preview extraction from latest message (Markdown cleanup, multi-line collapse, ellipsis, attachment fallback)
 *  - Relative time formatting ("Just now", "15 m ago", "2 h ago", "Yesterday", "3 d ago", "Dec 3", prior year)
 *  - Date grouping headers (Today, Yesterday, Earlier this week, Older) with non-empty section emission
 *  - Card marker detection (attached document, remembered document state, web lookups vs. local library)
 *  - Light & dark palettes (distinct popup vs. card surfaces and active highlight)
 *  - ChatStore.rename() + custom title preservation across subsequent ChatStore.save() calls
 */
public final class ChatListFormatTest {
    private static void check(boolean cond, String msg) {
        if (!cond) throw new AssertionError(msg);
    }

    public static void main(String[] args) throws Exception {
        testTitleResolution();
        testPreviewFormatting();
        testRelativeTimeAndDateGroups();
        testSectionRowBuilding();
        testMarkersAndPalettes();
        testRenameAndSummaryPersistence();
        testPinAndSearchFilter();
        System.out.println("ChatListFormatTest ok");
    }

    private static void testTitleResolution() throws Exception {
        JSONArray bubbles = new JSONArray()
                .put(new JSONObject().put("role", "user").put("text", "  First\n  question   about\tVulkan  "))
                .put(new JSONObject().put("role", "assistant").put("text", "Here is the answer."));

        // Saved title wins over first user message when non-blank
        check("My Custom Title".equals(ChatListFormat.resolveTitle("  My   Custom\nTitle  ", bubbles)),
                "saved title should be normalized and used");

        // Blank/null saved title falls back to trimmed first user message
        check("First question about Vulkan".equals(ChatListFormat.resolveTitle("   ", bubbles)),
                "blank saved title should fall back to first user message");
        check("First question about Vulkan".equals(ChatListFormat.resolveTitle(null, bubbles)),
                "null saved title should fall back to first user message");

        // Long title ellipsizes cleanly to MAX_TITLE_CHARS
        StringBuilder longQ = new StringBuilder();
        for (int i = 0; i < 20; i++) longQ.append("abcdef ");
        String resolved = ChatListFormat.resolveTitle(longQ.toString(), bubbles);
        check(resolved.length() <= ChatListFormat.MAX_TITLE_CHARS && resolved.endsWith("…"),
                "long title should ellipsize: len=" + resolved.length() + " val=" + resolved);

        // Attachment-only and image-only fallbacks
        JSONArray attOnly = new JSONArray()
                .put(new JSONObject().put("role", "user").put("text", "")
                        .put("attachment", new JSONObject().put("name", "lease-2026.pdf")));
        check("lease-2026.pdf".equals(ChatListFormat.resolveTitle(null, attOnly)), "attachment title fallback");

        JSONArray imgOnly = new JSONArray()
                .put(new JSONObject().put("role", "user").put("text", "")
                        .put("image", new JSONObject().put("thumb", "a.jpg")));
        check("[Photo]".equals(ChatListFormat.resolveTitle(null, imgOnly)), "image title fallback");
        check("Chat".equals(ChatListFormat.resolveTitle(null, new JSONArray())), "empty bubbles fallback");
    }

    private static void testPreviewFormatting() throws Exception {
        // Uses latest message (not first) and strips Markdown clutter cleanly
        JSONArray bubbles = new JSONArray()
                .put(new JSONObject().put("role", "user").put("text", "Compare the two plans"))
                .put(new JSONObject().put("role", "assistant").put("text",
                        "## Summary\n\n- **Plan A** costs $20 via [official page](https://example.com/a).\n"
                                + "```python\nprint(1)\n```\nSee `notes` for details."));
        String prev = ChatListFormat.previewOf(bubbles);
        check(!prev.contains("##") && !prev.contains("**") && !prev.contains("```") && !prev.contains("https://"),
                "preview should strip Markdown noise: " + prev);
        check(prev.contains("Summary") && prev.contains("Plan A costs $20 via official page") && prev.contains("notes"),
                "preview should preserve readable text: " + prev);

        // Long latest message truncates with ellipsis
        StringBuilder longReply = new StringBuilder();
        for (int i = 0; i < 30; i++) longReply.append("sentence ");
        JSONArray longBubbles = new JSONArray()
                .put(new JSONObject().put("role", "user").put("text", "Hi"))
                .put(new JSONObject().put("role", "assistant").put("text", longReply.toString()));
        String longPrev = ChatListFormat.previewOf(longBubbles);
        check(longPrev.length() <= ChatListFormat.MAX_PREVIEW_CHARS && longPrev.endsWith("…"),
                "long preview should ellipsize: len=" + longPrev.length());

        // Attachment-only latest message falls back to "Attached: <name>"
        JSONArray attLast = new JSONArray()
                .put(new JSONObject().put("role", "user").put("text", "")
                        .put("attachment", new JSONObject().put("name", "report.pdf")));
        check("Attached: report.pdf".equals(ChatListFormat.previewOf(attLast)),
                "attachment preview fallback: " + ChatListFormat.previewOf(attLast));
        check("".equals(ChatListFormat.previewOf(new JSONArray())), "empty bubbles -> empty preview");

        // Table pipes, separator rows, think blocks, emphasis, headings, blockquotes, and tilde fences
        String tableMd = "<think>Let me look up planet distances.\nCheck units carefully.</think>\n"
                + "### Solar System ###\n"
                + "| Planet | Mean diameter | Mean distance from the Sun |\n"
                + "|---|:---:|---:|\n"
                + "| **Mercury** | 4,879 km | *57.9M km* |\n"
                + "| _Venus_ | ~~12,100~~ 12,104 km | 108.2M km |\n";
        String tablePrev = ChatListFormat.cleanMarkdownForPreview(tableMd);
        check(!tablePrev.contains("|") && !tablePrev.contains("---") && !tablePrev.contains("<think>")
                        && !tablePrev.contains("Check units") && !tablePrev.contains("###")
                        && !tablePrev.contains("**") && !tablePrev.contains("*57.9M")
                        && !tablePrev.contains("_Venus_") && !tablePrev.contains("~~"),
                "table preview must strip markdown & think blocks: " + tablePrev);
        check(tablePrev.contains("Solar System") && tablePrev.contains("Planet")
                        && tablePrev.contains("Mean diameter") && tablePrev.contains("Mean distance from the Sun")
                        && tablePrev.contains("Mercury") && tablePrev.contains("57.9M km")
                        && tablePrev.contains("Venus"),
                "table preview must keep plain text content: " + tablePrev);

        // Unclosed think block, tilde code fence, blockquote, and snake_case preservation
        String miscMd = "> _Note:_ call `run_model_step` soon.\n~~~bash\necho ok\n~~~\n<think>unclosed reasoning";
        String miscPrev = ChatListFormat.cleanMarkdownForPreview(miscMd);
        check(!miscPrev.contains(">") && !miscPrev.contains("~~~") && !miscPrev.contains("`")
                        && !miscPrev.contains("<think>") && !miscPrev.contains("unclosed reasoning")
                        && !miscPrev.contains("_Note:_"),
                "misc preview must strip fences, quotes, emphasis, unclosed think: " + miscPrev);
        check(miscPrev.contains("Note: call run_model_step soon.") && miscPrev.contains("echo ok"),
                "misc preview must preserve snake_case and text: " + miscPrev);
    }

    private static void testRelativeTimeAndDateGroups() {
        ZoneId zone = ZoneId.of("America/Toronto");
        // Reference: Mon Dec 21, 2026 at 14:30 local
        ZonedDateTime now = ZonedDateTime.of(2026, 12, 21, 14, 30, 0, 0, zone);
        long nowMs = now.toInstant().toEpochMilli();

        long tJustNow = now.minusSeconds(35).toInstant().toEpochMilli();
        long t15m = now.minusMinutes(15).toInstant().toEpochMilli();
        long t2h = now.minusHours(2).toInstant().toEpochMilli();
        long tYesterday = now.minusDays(1).withHour(23).withMinute(15).toInstant().toEpochMilli();
        long t3d = now.minusDays(3).toInstant().toEpochMilli();
        long t6d = now.minusDays(6).toInstant().toEpochMilli();
        long t10d = now.minusDays(10).toInstant().toEpochMilli();
        long tLastYear = ZonedDateTime.of(2025, 11, 18, 9, 0, 0, 0, zone).toInstant().toEpochMilli();

        check("Just now".equals(ChatListFormat.formatRelativeTime(tJustNow, nowMs, zone)), "just now");
        check("15 m ago".equals(ChatListFormat.formatRelativeTime(t15m, nowMs, zone)), "15 m ago");
        check("2 h ago".equals(ChatListFormat.formatRelativeTime(t2h, nowMs, zone)), "2 h ago");
        check("Yesterday".equals(ChatListFormat.formatRelativeTime(tYesterday, nowMs, zone)),
                "yesterday: " + ChatListFormat.formatRelativeTime(tYesterday, nowMs, zone));
        check("3 d ago".equals(ChatListFormat.formatRelativeTime(t3d, nowMs, zone)), "3 d ago");
        check("6 d ago".equals(ChatListFormat.formatRelativeTime(t6d, nowMs, zone)), "6 d ago");
        check("Dec 11".equals(ChatListFormat.formatRelativeTime(t10d, nowMs, zone)),
                "same year date: " + ChatListFormat.formatRelativeTime(t10d, nowMs, zone));
        check("Nov 18, 2025".equals(ChatListFormat.formatRelativeTime(tLastYear, nowMs, zone)),
                "prior year date: " + ChatListFormat.formatRelativeTime(tLastYear, nowMs, zone));
        check("".equals(ChatListFormat.formatRelativeTime(0L, nowMs, zone)), "zero timestamp -> empty");

        // Date group buckets
        check(ChatListFormat.dateGroup(t2h, nowMs, zone) == ChatListFormat.DateGroup.TODAY, "today group");
        check(ChatListFormat.dateGroup(tYesterday, nowMs, zone) == ChatListFormat.DateGroup.YESTERDAY, "yesterday group");
        check(ChatListFormat.dateGroup(t3d, nowMs, zone) == ChatListFormat.DateGroup.EARLIER_THIS_WEEK, "3d earlier this week");
        check(ChatListFormat.dateGroup(t6d, nowMs, zone) == ChatListFormat.DateGroup.EARLIER_THIS_WEEK, "6d earlier this week");
        check(ChatListFormat.dateGroup(t10d, nowMs, zone) == ChatListFormat.DateGroup.OLDER, "10d older");
        check(ChatListFormat.dateGroup(tLastYear, nowMs, zone) == ChatListFormat.DateGroup.OLDER, "last year older");
    }

    private static void testSectionRowBuilding() {
        ZoneId zone = ZoneId.of("America/Toronto");
        ZonedDateTime now = ZonedDateTime.of(2026, 12, 21, 14, 30, 0, 0, zone);
        long nowMs = now.toInstant().toEpochMilli();

        List<ChatStore.Summary> chats = Arrays.asList(
                new ChatStore.Summary("1", "Today A", "prev a", now.minusMinutes(10).toInstant().toEpochMilli(), false, false, false),
                new ChatStore.Summary("2", "Today B", "prev b", now.minusHours(3).toInstant().toEpochMilli(), true, false, false),
                new ChatStore.Summary("3", "Week C", "prev c", now.minusDays(4).toInstant().toEpochMilli(), false, true, true),
                new ChatStore.Summary("4", "Old D", "prev d", now.minusDays(14).toInstant().toEpochMilli(), false, false, false)
        );
        // Yesterday is empty -> must not emit a "Yesterday" header
        List<ChatListFormat.Row> rows = ChatListFormat.buildRows(chats, nowMs, zone);
        check(rows.size() == 7, "expected 3 headers + 4 chats, got " + rows.size());
        check(rows.get(0).type == ChatListFormat.Row.TYPE_HEADER && "Today".equals(rows.get(0).headerLabel), "row 0 Today");
        check(rows.get(1).type == ChatListFormat.Row.TYPE_CHAT && "1".equals(rows.get(1).chat.id), "row 1 chat 1");
        check(rows.get(2).type == ChatListFormat.Row.TYPE_CHAT && "2".equals(rows.get(2).chat.id), "row 2 chat 2");
        check(rows.get(3).type == ChatListFormat.Row.TYPE_HEADER && "Earlier this week".equals(rows.get(3).headerLabel), "row 3 Earlier this week");
        check(rows.get(4).type == ChatListFormat.Row.TYPE_CHAT && "3".equals(rows.get(4).chat.id), "row 4 chat 3");
        check(rows.get(5).type == ChatListFormat.Row.TYPE_HEADER && "Older".equals(rows.get(5).headerLabel), "row 5 Older");
        check(rows.get(6).type == ChatListFormat.Row.TYPE_CHAT && "4".equals(rows.get(6).chat.id), "row 6 chat 4");
    }

    private static void testMarkersAndPalettes() throws Exception {
        // Attached document marker
        JSONArray withDoc = new JSONArray()
                .put(new JSONObject().put("role", "user").put("text", "Summarize")
                        .put("attachment", new JSONObject().put("name", "spec.pdf")))
                .put(new JSONObject().put("role", "assistant").put("text", "Summary here."));
        check(ChatListFormat.hasAttachedDocument(withDoc), "attached doc detected");
        check(!ChatListFormat.hasWebLookups(withDoc), "no web lookups in plain doc chat");

        // Web lookup marker via HTTP(S) sources vs. local library content:// sources
        JSONArray withWebSource = new JSONArray()
                .put(new JSONObject().put("role", "assistant").put("text", "Answer [1]")
                        .put("sources", new JSONArray().put(
                                new JSONObject().put("n", 1).put("url", "https://example.org/news").put("title", "News"))));
        check(ChatListFormat.hasWebLookups(withWebSource), "https source triggers web marker");

        JSONArray withWebStep = new JSONArray()
                .put(new JSONObject().put("role", "assistant").put("text", "Answer")
                        .put("steps", new JSONArray().put(
                                new JSONObject().put("summary", "Searched: weather today · 3 results").put("detail", "..."))));
        check(ChatListFormat.hasWebLookups(withWebStep), "Searched step triggers web marker");

        JSONArray withLibraryOnly = new JSONArray()
                .put(new JSONObject().put("role", "assistant").put("text", "From your notes [1]")
                        .put("sources", new JSONArray().put(
                                new JSONObject().put("n", 1).put("url", "content://com.android.externalstorage/doc/1").put("title", "Lease.pdf")))
                        .put("steps", new JSONArray().put(
                                new JSONObject().put("summary", "Offline · web lookup skipped").put("detail", ""))));
        check(!ChatListFormat.hasWebLookups(withLibraryOnly), "content:// library source and offline skip must not trigger web marker");

        // App theme defaults to dark (never follows OS light mode over a dark app); light palette kept ready for future light theme
        ChatListFormat.Palette appDefault = ChatListFormat.Palette.forAppTheme(ChatListFormat.Palette.APP_DARK_THEME);
        check(appDefault == ChatListFormat.Palette.DARK && appDefault.dark,
                "app theme must default to DARK palette");
        check(ChatListFormat.Palette.forAppTheme(false) == ChatListFormat.Palette.LIGHT,
                "light palette remains available if the app adds a light theme");
        for (boolean dark : new boolean[]{true, false}) {
            ChatListFormat.Palette p = ChatListFormat.Palette.forAppTheme(dark);
            check(p.dark == dark, "palette dark flag");
            check(p.popupBg != p.cardBg, "cardBg must differ from popupBg (dark=" + dark + ")");
            check(p.activeCardBg != p.cardBg, "activeCardBg must differ from cardBg (dark=" + dark + ")");
            check(p.activeAccentBar != p.cardBg, "activeAccentBar must stand out (dark=" + dark + ")");
        }
    }

    private static void testRenameAndSummaryPersistence() throws Exception {
        File dir = Files.createTempDirectory("tf-chatlist").toFile();
        try {
            String id = String.valueOf(System.currentTimeMillis());
            JSONArray bubbles = new JSONArray()
                    .put(new JSONObject().put("role", "user").put("text", "Draft my S26 launch checklist")
                            .put("attachment", new JSONObject().put("name", "checklist.md")))
                    .put(new JSONObject().put("role", "assistant").put("text", "**Step 1:** Verify benchmarks.")
                            .put("sources", new JSONArray().put(
                                    new JSONObject().put("n", 1).put("url", "https://example.com/s26").put("title", "S26"))));
            ChatStore.save(dir, id, new JSONArray(), bubbles, false, null, "off");

            // Create a fake non-empty remembered state file to verify remembered-document marker
            File stateFile = StateStore.stateFile(dir, id);
            stateFile.getParentFile().mkdirs();
            Files.write(stateFile.toPath(), new byte[]{1, 2, 3, 4});

            List<ChatStore.Summary> list1 = ChatStore.list(dir);
            check(list1.size() == 1, "expected 1 chat");
            ChatStore.Summary s1 = list1.get(0);
            check("Draft my S26 launch checklist".equals(s1.title), "default title: " + s1.title);
            check("Step 1: Verify benchmarks.".equals(s1.preview), "cleaned preview: " + s1.preview);
            check(s1.hasAttachment && s1.hasRememberedDoc && s1.hasWebLookups,
                    "all three markers detected");

            // Rename persists and survives subsequent ChatStore.save()
            String renamed = ChatStore.rename(dir, id, "  S26 Launch Plan  ");
            check("S26 Launch Plan".equals(renamed), "rename returned normalized title: " + renamed);
            bubbles.put(new JSONObject().put("role", "assistant").put("text", "Added final sign-off."));
            ChatStore.save(dir, id, new JSONArray(), bubbles, false, null, "off");
            ChatStore.Summary s2 = ChatStore.list(dir).get(0);
            check("S26 Launch Plan".equals(s2.title), "custom title survived save: " + s2.title);
            check("Added final sign-off.".equals(s2.preview), "preview updated to latest message: " + s2.preview);

            // Blank rename restores default title from first user message
            String restored = ChatStore.rename(dir, id, "   ");
            check("Draft my S26 launch checklist".equals(restored), "blank rename restored default: " + restored);
            check("Draft my S26 launch checklist".equals(ChatStore.list(dir).get(0).title),
                    "restored default title persisted");
        } finally {
            deleteRecursively(dir);
        }
    }

    private static void testPinAndSearchFilter() throws Exception {
        File dir = Files.createTempDirectory("tf-chatlist-pin").toFile();
        try {
            String idOld = String.valueOf(System.currentTimeMillis() - 10000);
            String idNew = String.valueOf(System.currentTimeMillis());
            JSONArray bOld = new JSONArray()
                    .put(new JSONObject().put("role", "user").put("text", "Vulkan shader notes"))
                    .put(new JSONObject().put("role", "assistant").put("text", "Subgroup ballot optimization"));
            JSONArray bNew = new JSONArray()
                    .put(new JSONObject().put("role", "user").put("text", "Grocery list"))
                    .put(new JSONObject().put("role", "assistant").put("text", "Apples and coffee"));
            ChatStore.save(dir, idOld, new JSONArray(), bOld, false, null, "off");
            Thread.sleep(10);
            ChatStore.save(dir, idNew, new JSONArray(), bNew, false, null, "off");

            // Pin the older chat -> it sorts first and survives subsequent save()
            check(ChatStore.setPinned(dir, idOld, true), "setPinned true");
            ChatStore.save(dir, idOld, new JSONArray(), bOld, false, null, "off");
            List<ChatStore.Summary> list = ChatStore.list(dir);
            check(list.size() == 2 && idOld.equals(list.get(0).id) && list.get(0).pinned,
                    "pinned chat must sort first and preserve pin across save");

            // Section rows emit Pinned header first
            ZoneId zone = ZoneId.of("America/Toronto");
            List<ChatListFormat.Row> rows = ChatListFormat.buildRows(list, System.currentTimeMillis(), zone);
            check(rows.get(0).type == ChatListFormat.Row.TYPE_HEADER && "Pinned".equals(rows.get(0).headerLabel),
                    "pinned header emitted first");

            // Instant local search matches title or preview case-insensitively
            List<ChatStore.Summary> hitPreview = ChatListFormat.filter(list, "BALLOT");
            check(hitPreview.size() == 1 && idOld.equals(hitPreview.get(0).id), "search matches preview");
            List<ChatStore.Summary> hitTitle = ChatListFormat.filter(list, "grocery");
            check(hitTitle.size() == 1 && idNew.equals(hitTitle.get(0).id), "search matches title");
            check(ChatListFormat.filter(list, "  ").size() == 2, "blank search returns all");

            // Unpinning clears pinned flag
            check(ChatStore.setPinned(dir, idOld, false), "setPinned false");
            check(!ChatStore.list(dir).get(0).pinned && !ChatStore.list(dir).get(1).pinned, "unpin persisted");
        } finally {
            deleteRecursively(dir);
        }
    }

    private static void deleteRecursively(File f) {
        if (f == null || !f.exists()) return;
        File[] kids = f.listFiles();
        if (kids != null) for (File k : kids) deleteRecursively(k);
        f.delete();
    }
}
