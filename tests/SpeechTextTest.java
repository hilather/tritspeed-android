package com.thinkoff.tensorfold;

import java.util.ArrayList;
import java.util.List;

public final class SpeechTextTest {
    private static void check(boolean value) {
        if (!value) throw new AssertionError();
    }

    private static void check(boolean value, String msg) {
        if (!value) throw new AssertionError(msg);
    }

    public static void main(String[] args) {
        // --- Existing 17 baseline checks ---
        check(SpeechText.chunks("  ", 8).isEmpty());
        check(SpeechText.chunks(" hello ", 8).equals(List.of("hello")));
        check(SpeechText.chunks("12345678", 8).equals(List.of("12345678")));
        check(SpeechText.chunks("123456789", 8).equals(List.of("12345678", "9")));
        check(SpeechText.chunks("hello world again", 12).equals(List.of("hello world", "again")));
        String emoji = "a😀😀😀b";
        List<String> parts = SpeechText.chunks(emoji, 2);
        check(String.join("", parts).equals(emoji));
        for (String part : parts) {
            check(part.length() <= 2);
            check(!Character.isHighSurrogate(part.charAt(part.length() - 1)));
            check(!Character.isLowSurrogate(part.charAt(0)));
        }
        String longText = "word ".repeat(3000);
        List<String> longParts = SpeechText.chunks(longText, 3999);
        check(String.join(" ", longParts).equals(longText.trim()));
        check(longParts.stream().allMatch(s -> s.length() <= 3999));
        boolean rejected = false;
        try { SpeechText.chunks("test", 1); } catch (IllegalArgumentException e) { rejected = true; }
        check(rejected);
        SpeechText.Stream stream = new SpeechText.Stream();
        check(stream.update("One two three four five six", false).isEmpty());
        check(stream.update("One two three four five six seven", false).equals(List.of("One two three four five six")));
        check(stream.update("One two three four five six seven.", false).equals(List.of("seven.")));
        check(stream.update("One two three four five six seven.", true).isEmpty());
        stream = new SpeechText.Stream();
        check(stream.update("Hello, next", false).equals(List.of("Hello,")));
        check(stream.update("Hello, next words", true).equals(List.of("next words")));
        stream = new SpeechText.Stream();
        check(stream.update("first incomplete", false).isEmpty());
        check(stream.update("first incomplete", true).equals(List.of("first incomplete")));
        rejected = false;
        try { stream.update("revised", true); } catch (IllegalArgumentException e) { rejected = true; }
        check(rejected);

        // --- Item 7: SpeechText.forSpeech() Markdown cleaning & strict prefix stability ---
        testMarkdownCleaning();
        testBlocksCodeTableMath();
        testExhaustiveCharacterPrefixStability();
        testReviewEdgeCasesAndResync();
        testRateClamping();

        System.out.println("SpeechText: all checks passed (stream boundaries, Markdown cleaning, prefix stability, rate clamping)");
    }

    private static void testMarkdownCleaning() {
        String md = "### Boiling an Egg\n\n"
                + "Boil for **6 minutes** for a *soft yolk* [1][2] using `medium` heat.\n"
                + "See [Serious Eats](https://www.seriouseats.com/eggs_(soft)) and ~~overcooked~~ tips.\n"
                + "> Keep water at a gentle simmer.\n"
                + "- Ice bath immediately.\n"
                + "Cost is $3 for a dozen at https://www.example.org/groceries?q=eggs.";
        String clean = SpeechText.forSpeech(md, true);
        check(!clean.contains("###"), "headings stripped: " + clean);
        check(!clean.contains("**") && !clean.contains("*"), "asterisks stripped: " + clean);
        check(!clean.contains("`"), "backticks stripped: " + clean);
        check(!clean.contains("~~"), "strikethrough stripped: " + clean);
        check(!clean.contains("[1]") && !clean.contains("[2]"), "citations stripped: " + clean);
        check(!clean.contains("https://"), "raw URLs stripped: " + clean);
        check(clean.contains("Serious Eats"), "link label kept: " + clean);
        check(clean.contains("example.org"), "bare URL host spoken cleanly: " + clean);
        check(clean.contains("$3"), "currency preserved: " + clean);
        check(clean.contains("Boiling an Egg") && clean.contains("Ice bath immediately."), "prose preserved: " + clean);
    }

    private static void testBlocksCodeTableMath() {
        String withCode = "Here is the script:\n```python\nfor i in range(10):\n    print(i)\n```\nDone.";
        String sCode = SpeechText.forSpeech(withCode, true);
        check(sCode.contains("code block, see the screen."), "code block replaced: " + sCode);
        check(!sCode.contains("range(10)"), "code body omitted: " + sCode);
        check(sCode.endsWith("Done."), "post-code prose preserved: " + sCode);

        String withTable = "Results:\n| Mode | Speed |\n| --- | --- |\n| 4-bit | 14 tok/s |\n| 2-bit | 22 tok/s |\nSummary follows.";
        String sTable = SpeechText.forSpeech(withTable, true);
        check(sTable.contains("table, see the screen."), "pipe table replaced: " + sTable);
        check(!sTable.contains("14 tok/s") && !sTable.contains("|"), "table cells omitted: " + sTable);
        check(sTable.endsWith("Summary follows."), "post-table prose preserved: " + sTable);

        String withPipeLessTable = "Comparison:\nItem | Value\n---|---\nA | 10\nB | 20\nEnd.";
        String sPipeLess = SpeechText.forSpeech(withPipeLessTable, true);
        check(sPipeLess.contains("table, see the screen."), "pipeless table replaced: " + sPipeLess);
        check(!sPipeLess.contains("10") && sPipeLess.endsWith("End."), "pipeless cells omitted: " + sPipeLess);

        String withMath = "Einstein showed:\n$$\nE = mc^2\n$$\nAnd also \\[a^2 + b^2 = c^2\\] in geometry.";
        String sMath = SpeechText.forSpeech(withMath, true);
        check(sMath.indexOf("formula, see the screen.") >= 0, "$$ math replaced: " + sMath);
        check(sMath.indexOf("formula, see the screen.", sMath.indexOf("formula, see the screen.") + 1) > 0,
                "\\[ \\] math replaced: " + sMath);
        check(!sMath.contains("mc^2") && !sMath.contains("a^2"), "formula body omitted: " + sMath);
        check(sMath.endsWith("in geometry."), "post-math prose preserved: " + sMath);
    }

    private static void testExhaustiveCharacterPrefixStability() {
        String[] docs = {
                "# Weather Report\n\nToday in **Ottawa** it is `12 C` [1] with light rain [2, 3].\n\n"
                        + "| Day | High |\n|---|---|\n| Mon | 14 |\n| Tue | 16 |\n\n"
                        + "See [Environment Canada](https://weather.gc.ca/city/pages/on-118) or https://example.com/radar.\n\n"
                        + "```bash\ncurl -s https://example.com\n```\n\n"
                        + "Formula:\n$$T_f = \\frac{9}{5} T_c + 32$$\n"
                        + "Also \\[x + y = z\\] and ~10 minutes for $5.\n"
                        + "---\n> Stay dry!\n- Bring an umbrella.\nDone!",
                "Comparison:\nCol A | Col B\n---|---\n1 | 2\n\nInline ![chart](https://a.com/x.png) and **bold_text** ~~old~~."
        };

        for (String doc : docs) {
            SpeechText.Stream st = new SpeechText.Stream();
            List<String> spoken = new ArrayList<>();
            String prevClean = "";
            for (int k = 0; k <= doc.length(); k++) {
                String prefix = doc.substring(0, k);
                String clean = SpeechText.forSpeech(prefix, false);
                check(clean.startsWith(prevClean),
                        "PREFIX STABILITY VIOLATED at k=" + k
                                + "\n  prev:  \"" + prevClean + "\""
                                + "\n  curr:  \"" + clean + "\""
                                + "\n  slice: \"" + prefix.substring(Math.max(0, k - 20), k) + "\"");
                prevClean = clean;
                spoken.addAll(st.updateMarkdown(prefix, false));
            }
            String finalClean = SpeechText.forSpeech(doc, true);
            check(finalClean.startsWith(prevClean),
                    "FINAL PREFIX VIOLATED:\n  prev:  \"" + prevClean + "\"\n  final: \"" + finalClean + "\"");
            spoken.addAll(st.updateMarkdown(doc, true));
            check(!spoken.isEmpty(), "streaming produced spoken segments");
        }
    }

    private static void testReviewEdgeCasesAndResync() {
        // 1. "Wow![1]" must keep '!' and drop citation [1] (not treat as broken image!)
        String bangCite = SpeechText.forSpeech("Wow![1] Amazing![2, 3]", true);
        check("Wow! Amazing!".equals(bangCite), "bang+cite: " + bangCite);

        // 2. Bare URL inside backticks must extract readable host
        String codeUrl = SpeechText.forSpeech("Open `https://www.example.org/docs` now.", true);
        check(codeUrl.contains("example.org") && !codeUrl.contains("`"), "backtick URL: " + codeUrl);

        // 3. Unclosed constructs at end of finished text must not crash or hang
        String[] unclosed = {
                "Hello [unclosed", "Wait ![unclosed", "Link [ok](https://x",
                "```python\ncode without end", "$$x^2 + y^2", "\\[a+b", "Title ###",
                "snake_case_name and emoji 😀😀 end"
        };
        for (String u : unclosed) {
            String prev = "";
            for (int k = 0; k <= u.length(); k++) {
                String c = SpeechText.forSpeech(u.substring(0, k), false);
                check(c.startsWith(prev), "prefix stability on unclosed \"" + u + "\" at k=" + k);
                prev = c;
            }
            String fin = SpeechText.forSpeech(u, true);
            check(fin.startsWith(prev), "final prefix on unclosed \"" + u + "\"");
        }

        // 4. Stream.updateMarkdownResync must not re-speak already spoken text after mid-stream clipping
        SpeechText.Stream s = new SpeechText.Stream();
        List<String> seg1 = s.updateMarkdownResync("First sentence is done. Second part", false);
        check(seg1.equals(List.of("First sentence is done.")), "seg1: " + seg1);
        // Simulate AgentTools.visible retracting "part" -> "First sentence is done. Second"
        List<String> seg2 = s.updateMarkdownResync("First sentence is done. Second", false);
        check(seg2.isEmpty(), "resync must NOT re-emit First sentence: " + seg2);
        List<String> seg3 = s.updateMarkdownResync("First sentence is done. Second answer.", true);
        check(seg3.equals(List.of("Second answer.")), "resync continues cleanly: " + seg3);
    }

    private static void testRateClamping() {
        check(SpeechText.clampSpeechRate(0.2f) == 0.7f, "min clamp");
        check(SpeechText.clampSpeechRate(3.0f) == 1.5f, "max clamp");
        check(SpeechText.clampSpeechRate(Float.NaN) == 1.0f, "NaN clamp");
        check(SpeechText.clampSpeechRate(1.2f) == 1.2f, "in-range rate");
    }
}
