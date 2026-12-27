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
        try {
            // Trimming older tool results is a no-op when only one tool result exists, and keeps the newest.
            org.json.JSONArray h2 = new org.json.JSONArray()
                    .put(new org.json.JSONObject().put("role", "user").put("content", "q"))
                    .put(new org.json.JSONObject().put("role", "tool").put("content", "a".repeat(2000)))
                    .put(new org.json.JSONObject().put("role", "tool").put("content", "b".repeat(2000)));
            check(ChatContext.estimateAll(h2) > 1000, "estimateAll");
            org.json.JSONArray t2 = ChatContext.trimOlderToolResults(h2, 600);
            check(t2.getJSONObject(1).getString("content").length() <= 600, "older trimmed");
            check(t2.getJSONObject(2).getString("content").length() == 2000, "newest kept");
            check(ChatContext.trimOlderToolResults(t2, 600).toString().equals(t2.toString()), "second trim changes nothing");
        } catch (org.json.JSONException e) { throw new AssertionError(e); }

        try {
            // The lookup-limit note goes on the last tool result, so fitting a long chat keeps the question.
            org.json.JSONArray h = new org.json.JSONArray()
                    .put(new org.json.JSONObject().put("role", "system").put("content", "sys"))
                    .put(new org.json.JSONObject().put("role", "user").put("content", "best pizza?"))
                    .put(new org.json.JSONObject().put("role", "assistant").put("content", ""))
                    .put(new org.json.JSONObject().put("role", "tool").put("content", "x".repeat(3000)));
            org.json.JSONArray n = ChatContext.appendToLastTool(h, "Answer now.");
            check(n.length() == 4 && n.getJSONObject(3).getString("content").endsWith("[App] Answer now."), "note on tool");
            check(h.getJSONObject(3).getString("content").length() == 3000, "original changed");
            org.json.JSONArray f = ChatContext.fit(n, 200);
            boolean hasQ = false;
            for (int k = 0; k < f.length(); k++) hasQ |= "best pizza?".equals(f.getJSONObject(k).optString("content"));
            check(hasQ, "question dropped by fit");
        } catch (org.json.JSONException e) { throw new AssertionError(e); }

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
        System.out.println("ChatContextTest ok");
    }
}
