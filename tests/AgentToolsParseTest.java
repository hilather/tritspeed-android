package com.thinkoff.tensorfold;

/** A save_note quoted inside a code block is text; a real call after it still runs. */
public final class AgentToolsParseTest {
    private static void check(boolean value, String what) {
        if (!value) throw new AssertionError(what);
    }
    public static void main(String[] args) {
        // 26 Dec phone: fetch_page calls with URL in capitals, or with the parameter left unclosed, reached the
        // tool with no url and were blocked as "URL is empty".
        String upper = "<function=fetch_page>\n<parameter=URL>\nhttps://www.example.com/a\n</parameter>\n</function>";
        check("https://www.example.com/a".equals(AgentTools.parse(upper).calls.get(0).args.get("url")), "URL upper " + AgentTools.parse(upper).calls.get(0).args);
        String open = "<function=fetch_page>\n<parameter=url>\nhttps://www.example.com/b\n</function>";
        check("https://www.example.com/b".equals(AgentTools.parse(open).calls.get(0).args.get("url")), "unclosed " + AgentTools.parse(open).calls.get(0).args);
        String named = "<function=fetch_page><parameter name=\"url\">https://www.example.com/c</parameter></function>";
        check("https://www.example.com/c".equals(AgentTools.parse(named).calls.get(0).args.get("url")), "name= " + AgentTools.parse(named).calls.get(0).args);
        String alias = "<function=fetch_page><parameter=link>https://www.example.com/d</parameter></function>";
        check("https://www.example.com/d".equals(AgentTools.parse(alias).calls.get(0).args.get("url")), "alias " + AgentTools.parse(alias).calls.get(0).args);
        String bare = "<function=fetch_page>\nhttps://www.example.com/e).\n</function>";
        check("https://www.example.com/e".equals(AgentTools.parse(bare).calls.get(0).args.get("url")), "bare " + AgentTools.parse(bare).calls.get(0).args);
        String qUp = "<function=web_search><parameter=Query>pizza</parameter></function>";
        check("pizza".equals(AgentTools.parse(qUp).calls.get(0).args.get("query")), "Query upper");
        String twoP = "<function=add_event><parameter=title>Lunch<parameter=start>2026-12-27 12:00</parameter></function>";
        java.util.Map<String, String> ta = AgentTools.parse(twoP).calls.get(0).args;
        check("Lunch".equals(ta.get("title")) && "2026-12-27 12:00".equals(ta.get("start")), "unclosed before next " + ta);
        String ex = "Example only:\n```xml\n<function=save_note>\n<parameter=text>\nmilk\n</parameter>\n</function>\n```\nThat is the format.";
        AgentTools.Parsed p = AgentTools.parse(ex);
        check(p.calls.isEmpty(), "example parsed as a call");
        check(p.text.contains("That is the format."), "text after example: " + p.text);
        check(AgentTools.visible(ex).contains("That is the format."), "visible cut at example");

        String both = ex + "\n<function=save_note>\n<parameter=text>\neggs\n</parameter>\n</function>";
        AgentTools.Parsed q = AgentTools.parse(both);
        check(q.calls.size() == 1, "calls " + q.calls.size());
        check("eggs".equals(q.calls.get(0).args.get("text")), "arg " + q.calls.get(0).args);
        check(!AgentTools.visible(both).contains("eggs"), "real call shown");
        String tilde = "Example:\n~~~xml\n<function=save_note>\n<parameter=text>\nmilk\n</parameter>\n</function>\n~~~\nDone.";
        check(AgentTools.parse(tilde).calls.isEmpty(), "~~~ example parsed as a call");
        String plain = "The format looks like <function=save_note><parameter=text>milk</parameter></function> and that is all.";
        AgentTools.Parsed r = AgentTools.parse(plain);
        check(r.calls.isEmpty(), "unfenced example parsed as a call");
        check(r.text.contains("and that is all."), "unfenced text " + r.text);
        String real = "Sure.\n<function=set_timer>\n<parameter=minutes>\n10\n</parameter>\n</function>\n</tool_call>";
        AgentTools.Parsed t = AgentTools.parse(real);
        check(t.calls.size() == 1 && t.text.equals("Sure."), "real call " + t.calls.size() + " " + t.text);
        String two = "Okay.\n<function=set_timer><parameter=minutes>5</parameter></function>\n<function=save_note><parameter=text>x</parameter></function>";
        check(AgentTools.parse(two).calls.size() == 2, "two trailing calls");
        String endInline = "To save one, write <function=save_note><parameter=text>milk</parameter></function>";
        check(AgentTools.parse(endInline).calls.isEmpty(), "inline example at the end parsed as a call");
        String endTick = "Write this:\n`<function=save_note><parameter=text>milk</parameter></function>`";
        check(AgentTools.parse(endTick).calls.isEmpty(), "inline-code example at the end parsed as a call");
        String endLead = "For example:\n<function=save_note>\n<parameter=text>\nmilk\n</parameter>\n</function>";
        AgentTools.Parsed u = AgentTools.parse(endLead);
        check(u.calls.isEmpty(), "example after a lead-in parsed as a call");
        check(u.text.contains("milk"), "example text kept " + u.text);
        String wrapped = "Saving it.\n\n<tool_call>\n<function=save_note>\n<parameter=text>\neggs\n</parameter>\n</function>\n</tool_call>";
        check(AgentTools.parse(wrapped).calls.size() == 1, "wrapped real call");
        check(AgentTools.parse("<function=save_note><parameter=text>x</parameter></function>").calls.size() == 1, "call alone");
        String colon = "The note command looks like this: <function=save_note><parameter=text>milk</parameter></function>";
        check(AgentTools.parse(colon).calls.isEmpty(), "example after a colon parsed as a call");
        AgentTools.Parsed sure = AgentTools.parse("Sure! function=set_alarm>\n<parameter=time>\n07:30\n</parameter>\n</function>");
        check(sure.calls.size() == 1 && sure.text.equals("Sure!"), "call after a finished sentence " + sure.calls.size());
        System.out.println("AgentToolsParseTest ok");
    }
}
