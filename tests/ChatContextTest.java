package com.thinkoff.tensorfold;

import org.json.JSONArray;
import org.json.JSONObject;

/** A long chat keeps its system message and newest whole turns; a short one is sent as it is. */
public final class ChatContextTest {
    private static void check(boolean value, String what) {
        if (!value) throw new AssertionError(what);
    }
    private static JSONObject m(String role, String text) throws Exception {
        return new JSONObject().put("role", role).put("content", text);
    }
    public static void main(String[] args) throws Exception {
        JSONArray h = new JSONArray().put(m("system", "Be brief."));
        for (int i = 0; i < 20; i++) {
            h.put(m("user", "question " + i + " " + "x".repeat(300)));
            h.put(m("assistant", "answer " + i + " " + "y".repeat(300)));
        }
        h.put(m("user", "last question"));
        JSONArray s = ChatContext.fit(h, 1000);
        check(s.length() < h.length(), "not trimmed");
        check("system".equals(s.getJSONObject(0).getString("role")), "system kept");
        check("user".equals(s.getJSONObject(1).getString("role")), "starts at a user turn");
        check(s.getJSONObject(s.length() - 1).getString("content").equals("last question"), "last kept");
        int total = 0;
        for (int i = 0; i < s.length(); i++) total += ChatContext.estimate(s.getJSONObject(i));
        check(total <= 1000, "over budget " + total);

        JSONArray small = new JSONArray().put(m("system", "a")).put(m("user", "hi"));
        check(ChatContext.fit(small, 1000) == small, "short chat changed");

        JSONArray huge = new JSONArray().put(m("system", "a")).put(m("user", "z".repeat(9000)));
        check(ChatContext.fit(huge, 1000).length() == 2, "last turn dropped");
        check(ChatContext.tokens("日本語のテキスト") == 8, "CJK counts one each");
        check(ChatContext.tokens("hello world!") == 4, "Latin a third each");

        // EngineSetup.promptBudget always uses win - max(256, reply) - 64 (no 1792 cap dropping 4k docs/chats)
        check(EngineSetup.promptBudget(128) == 4096 - 256 - 64, "reply < 256 floored to 256");
        check(EngineSetup.promptBudget(512) == 4096 - 512 - 64, "default 4k 512-reply budget");
        check(EngineSetup.promptBudget(768, 0, 4096, false) == 4096 - 768 - 64, "4k 768-reply no-attachment budget");
        check(EngineSetup.promptBudget(768, 0, 4096, true) == 4096 - 768 - 64, "4k 768-reply attachment budget");
        check(EngineSetup.promptBudget(2048, 0, 4096, false) == 4096 - 2048 - 64, "4k 2048-reply budget");
        check(EngineSetup.promptBudget(768, 0, 8192, false) == 8192 - 768 - 64, "8k 768-reply budget");
        check(EngineSetup.promptBudget(2048, 0, 16384, false) == 16384 - 2048 - 64, "16k 2048-reply budget");
        check(EngineSetup.promptBudget(2048, 0, 32768, false) == 32768 - 2048 - 64, "32k 2048-reply budget");
        check(EngineSetup.promptBudget(4096, 0, 4096, false) == 256, "minimum 256 floor");

        // Document chat on default 4k window keeps Turn 1 (attached document) on Turn 2 (hasAttachment=false).
        // ~2,200 estimated tokens (> old 1,728 cap, < new 3,264 budget for 768-token reply).
        String docBody = "Section summary: ocean survey station data. ".repeat(150); // 6600 chars -> ~2200 est tokens
        String turn1Doc = DocumentAttachment.formatForModel("survey.txt", 0, docBody, "Which station is listed?");
        JSONArray docChat = new JSONArray()
                .put(m("system", "Be concise and accurate."))
                .put(m("user", turn1Doc))
                .put(m("assistant", "Station 127 is listed in the survey."))
                .put(m("user", "What else does the document say about seasonal mixing?"));
        int turn1Est = ChatContext.estimate(docChat.getJSONObject(1));
        check(turn1Est > 1792 && turn1Est < 3000, "doc turn1 should exceed old 1792 cap: " + turn1Est);
        int turn2Budget = EngineSetup.promptBudget(768, 0, 4096, false);
        JSONArray keptDocChat = ChatContext.fit(docChat, turn2Budget);
        check(keptDocChat.length() == 4, "document chat dropped turn 1 on turn 2: len=" + keptDocChat.length());
        check(keptDocChat.getJSONObject(1).getString("content").contains("survey.txt"),
                "turn 1 document content missing on turn 2");
        check("What else does the document say about seasonal mixing?".equals(
                keptDocChat.getJSONObject(3).getString("content")), "turn 2 question missing");

        // Normal 4k multi-turn chat (~2,400 est tokens) is not prematurely trimmed at 1.7k (preserving prefix reuse).
        JSONArray chat4k = new JSONArray().put(m("system", "Be helpful."));
        for (int i = 0; i < 6; i++) {
            chat4k.put(m("user", "Turn " + i + " question: " + "a".repeat(540)));
            chat4k.put(m("assistant", "Turn " + i + " answer: " + "b".repeat(540)));
        }
        chat4k.put(m("user", "Follow-up question on turn 0."));
        int chat4kEst = 0;
        for (int i = 0; i < chat4k.length(); i++) chat4kEst += ChatContext.estimate(chat4k.getJSONObject(i));
        check(chat4kEst > 1792 && chat4kEst <= turn2Budget, "chat4kEst=" + chat4kEst + " budget=" + turn2Budget);
        check(ChatContext.fit(chat4k, turn2Budget) == chat4k, "4k chat trimmed below budget");
        System.out.println("ChatContextTest ok");
    }
}
