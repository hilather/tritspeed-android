package com.thinkoff.tensorfold;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import org.json.JSONArray;
import org.json.JSONObject;

/** Chats are kept one file each, listed newest first, reopened and deleted; the old single chat moves in once. */
public final class ChatStoreTest {
    private static void check(boolean value, String what) {
        if (!value) throw new AssertionError(what);
    }
    private static JSONArray bubbles(String q) throws Exception {
        return new JSONArray().put(new JSONObject().put("role", "user").put("text", q))
                .put(new JSONObject().put("role", "assistant").put("text", "ok"));
    }
    public static void main(String[] args) throws Exception {
        File dir = Files.createTempDirectory("tf-chatstore").toFile();
        // An old install: one chat in chat.json.
        JSONObject legacy = new JSONObject().put("version", 1).put("history", new JSONArray())
                .put("bubbles", bubbles("What did I plant in May?")).put("canvas", false);
        Files.write(new File(dir, "chat.json").toPath(), legacy.toString().getBytes(StandardCharsets.UTF_8));
        JSONObject cur = ChatStore.loadCurrent(dir);
        check(cur != null && cur.getJSONArray("bubbles").length() == 2, "legacy chat not restored");
        check(!new File(dir, "chat.json").exists(), "legacy file left behind");
        String legacyId = ChatStore.current(dir);
        check(legacyId != null, "legacy chat not current");

        ChatStore.setCurrent(dir, null);   // New chat
        Thread.sleep(5);
        String id2 = ChatStore.newId();
        ChatStore.save(dir, id2, new JSONArray(), bubbles("Second chat question"), false, null);
        check(id2.equals(ChatStore.current(dir)), "new chat not current");
        java.util.List<ChatStore.Summary> list = ChatStore.list(dir);
        check(list.size() == 2, "list size " + list.size());
        check(list.get(0).id.equals(id2), "newest first");
        check(list.get(1).title.equals("What did I plant in May?"), "title " + list.get(1).title);
        check(ChatStore.load(dir, legacyId) != null, "old chat not reopenable");
        check(ChatStore.load(dir, "../x") == null, "bad id accepted");

        ChatStore.delete(dir, id2);
        check(ChatStore.current(dir) == null, "deleted chat still current");
        check(ChatStore.list(dir).size() == 1, "delete");

        // Sources and collapsible lookup steps survive save/reload per assistant bubble.
        String id3 = String.valueOf(System.currentTimeMillis() + 50);
        WebSecurity.TurnGuard g = new WebSecurity.TurnGuard();
        g.startTurn("When does the Galaxy S26 ship?");
        g.registerSearchResult("https://news.samsung.com/global/s26", "Samsung S26 Announcement");
        g.registerFetchedPage("https://news.samsung.com/global/s26", "Samsung S26 Announcement");
        g.registerSearchResult("https://www.gsmarena.com/samsung_s26.php", "GSMArena S26");
        java.util.List<WebSecurity.Source> srcs = g.finalSources("Ships in March [1] per [2].");
        java.util.List<AgentTools.Step> steps = java.util.Arrays.asList(
                new AgentTools.Step("Searched: S26 release date · 2 results", "[1] Samsung S26 — news.samsung.com"),
                new AgentTools.Step("Read: news.samsung.com", "Official launch details."));
        JSONArray bWithWeb = new JSONArray()
                .put(new JSONObject().put("role", "user").put("text", "When does the Galaxy S26 ship?"))
                .put(new JSONObject().put("role", "assistant").put("text", "Ships in March [1] per [2].")
                        .put("sources", WebSecurity.TurnGuard.sourcesToJson(srcs))
                        .put("steps", AgentTools.Step.listToJson(steps)));
        ChatStore.save(dir, id3, new JSONArray(), bWithWeb, false, null, "off");
        JSONObject loadedWeb = ChatStore.load(dir, id3);
        check(loadedWeb != null, "web chat reload");
        JSONObject assistantBubble = loadedWeb.getJSONArray("bubbles").getJSONObject(1);
        java.util.List<WebSecurity.Source> restoredSrcs = ChatStore.bubbleSources(assistantBubble);
        check(restoredSrcs.size() == 2, "restored sources count: " + restoredSrcs.size());
        check(restoredSrcs.get(0).number == 1 && restoredSrcs.get(0).fetched
                && "https://news.samsung.com/global/s26".equals(restoredSrcs.get(0).url), "source 1 intact");
        check(restoredSrcs.get(1).number == 2 && !restoredSrcs.get(1).fetched
                && "https://www.gsmarena.com/samsung_s26.php".equals(restoredSrcs.get(1).url), "source 2 intact");
        java.util.List<AgentTools.Step> restoredSteps = ChatStore.bubbleSteps(assistantBubble);
        check(restoredSteps.size() == 2, "restored steps count: " + restoredSteps.size());
        check(restoredSteps.get(0).summary.contains("Searched: S26 release date"), "step 0 summary");
        check(restoredSteps.get(0).detail.contains("news.samsung.com"), "step 0 detail");
        check("Read: news.samsung.com".equals(restoredSteps.get(1).summary), "step 1 summary");

        // Legacy bubbles without sources/steps return empty lists; unsafe/malformed entries are filtered out.
        JSONObject legacyBubble = new JSONObject().put("role", "assistant").put("text", "plain");
        check(ChatStore.bubbleSources(legacyBubble).isEmpty(), "legacy bubble sources empty");
        check(ChatStore.bubbleSteps(legacyBubble).isEmpty(), "legacy bubble steps empty");
        JSONArray dirtySources = new JSONArray()
                .put(new JSONObject().put("n", 1).put("url", "javascript:alert(1)").put("title", "bad"))
                .put(new JSONObject().put("n", 2).put("url", "http://127.0.0.1/").put("title", "local"))
                .put(new JSONObject().put("n", 3).put("url", "https://example.org/ok").put("title", "").put("host", ""));
        JSONArray dirtySteps = new JSONArray()
                .put(new JSONObject().put("summary", "   ").put("detail", "empty"))
                .put(new JSONObject().put("summary", "Read: example.org").put("detail", "safe excerpt"));
        JSONObject dirtyBubble = new JSONObject().put("role", "assistant").put("text", "x")
                .put("sources", dirtySources).put("steps", dirtySteps);
        java.util.List<WebSecurity.Source> cleanSrcs = ChatStore.bubbleSources(dirtyBubble);
        check(cleanSrcs.size() == 1 && "example.org".equals(cleanSrcs.get(0).host)
                && "example.org".equals(cleanSrcs.get(0).title), "only safe source survives with host/title fallback");
        java.util.List<AgentTools.Step> cleanSteps = ChatStore.bubbleSteps(dirtyBubble);
        check(cleanSteps.size() == 1 && "Read: example.org".equals(cleanSteps.get(0).summary), "only valid step survives");

        System.out.println("ChatStoreTest ok");
    }
}
