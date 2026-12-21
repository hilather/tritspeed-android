package com.thinkoff.tensorfold;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

/**
 * JVM tests for Item 9 (Feature explainer / in-app Help):
 *  - Parses app/src/main/res/raw/help.md
 *  - Verifies every EngineCaps feature flag has a card, no unknown flags exist, and single/multi-flag gating works
 *  - Verifies every Settings section has a matching Help card and no unknown sections exist
 *  - Verifies user-visible copy contains no internal identifiers, filenames, or env-var names
 *  - Verifies parser & search edge cases (BOM, CRLF, non-metadata comments, wrapped fields, backtick stripping)
 */
public final class HelpCatalogTest {
    private static void check(boolean cond, String msg) {
        if (!cond) throw new AssertionError(msg);
    }

    public static void main(String[] args) throws Exception {
        File mdFile = new File(args.length > 0 ? args[0] : "app/src/main/res/raw/help.md");
        check(mdFile.isFile(), "help.md missing at " + mdFile.getAbsolutePath());
        String raw = new String(Files.readAllBytes(mdFile.toPath()), StandardCharsets.UTF_8);

        List<HelpCatalog.Card> all = HelpCatalog.parse(raw);
        check(all.size() >= 18, "expected at least 18 Help cards, got " + all.size());

        Set<String> validFlags = new HashSet<>(Arrays.asList(EngineCaps.ALL_FEATURE_FLAGS));
        Set<String> validSections = new HashSet<>(Arrays.asList(HelpCatalog.REQUIRED_SETTINGS_SECTIONS));
        Set<String> seenIds = new HashSet<>();
        Set<String> coveredFlags = new HashSet<>();
        Set<String> coveredSections = new HashSet<>();
        String[] forbiddenJargon = {
                "TF_VK_", "tf_vk_", "EngineCaps", "EngineSetup", "EngineBridge",
                "PREF_", "ChatStore", "WebSecurity", "TurnGuard", "SharedPreferences",
                "AgentTools", "ConnectServer", "SpeechLoop", "DraftHeadBuilder",
                "heretic_experts.tshe", "experts_q2.bin", "experts_ts.bin", "ADSP_LIBRARY_PATH"
        };

        for (HelpCatalog.Card c : all) {
            check(!c.id.isEmpty() && seenIds.add(c.id), "duplicate or empty card id: " + c.id);
            check(!c.title.isEmpty(), "empty title on card " + c.id);
            check(!c.summary.isEmpty(), "empty summary on card " + c.id);
            check(!c.where.isEmpty(), "missing Where on card " + c.id);
            check(!c.example.isEmpty(), "missing Example on card " + c.id);
            check(!c.cost.isEmpty(), "missing Cost on card " + c.id);
            for (String req : c.requires) {
                check(validFlags.contains(req), "unknown EngineCaps flag '" + req + "' on card " + c.id);
                coveredFlags.add(req);
            }
            for (String sec : c.sections) {
                check(validSections.contains(sec), "unknown Settings section '" + sec + "' on card " + c.id);
                coveredSections.add(sec);
            }
            String visible = c.visibleText();
            for (String bad : forbiddenJargon) {
                check(!visible.contains(bad), "internal name '" + bad + "' leaked into Help card " + c.id);
            }
        }

        // 1. Every EngineCaps feature flag must have a Help card
        for (String flag : EngineCaps.ALL_FEATURE_FLAGS) {
            check(coveredFlags.contains(flag), "EngineCaps flag '" + flag + "' has no Help card in help.md!");
        }

        // 2. Every Settings section must have a Help card
        for (String sec : HelpCatalog.REQUIRED_SETTINGS_SECTIONS) {
            check(coveredSections.contains(sec), "Settings section '" + sec + "' has no Help card in help.md!");
        }

        // 3. Capability gating: DEFAULT, null, single-flag, and all-on
        List<HelpCatalog.Card> visNone = HelpCatalog.filterVisible(all, EngineCaps.DEFAULT);
        List<HelpCatalog.Card> visNull = HelpCatalog.filterVisible(all, null);
        check(visNone.size() == visNull.size(), "null caps falls back to DEFAULT");
        for (HelpCatalog.Card c : visNone) {
            check(c.requires.isEmpty(), "card " + c.id + " requires " + c.requires + " but was shown with DEFAULT caps");
        }

        EngineCaps visionOnly = EngineCaps.parse("{\"vision\":true}");
        List<HelpCatalog.Card> visVision = HelpCatalog.filterVisible(all, visionOnly);
        check(hasId(visVision, "images_screenshots")
                && !hasId(visVision, "cool_mode")
                && !hasId(visVision, "remembered_docs"),
                "vision-only caps shows only vision card");

        EngineCaps stateOnly = EngineCaps.parse("{\"state_save\":true}");
        List<HelpCatalog.Card> visState = HelpCatalog.filterVisible(all, stateOnly);
        check(hasId(visState, "remembered_docs")
                && !hasId(visState, "images_screenshots")
                && !hasId(visState, "cool_mode"),
                "state_save-only caps shows only remembered_docs");

        EngineCaps allOn = EngineCaps.parse("{\"vision\":true,\"state_save\":true,\"read_pace\":true,\"one_plane_pack\":true}");
        check(allOn.vision && allOn.stateSave && allOn.readPace && allOn.onePlanePack, "EngineCaps.parse parsed all 4 flags");
        List<HelpCatalog.Card> visAll = HelpCatalog.filterVisible(all, allOn);
        check(visAll.size() == all.size(), "all cards should be visible when all caps flags are true");
        check(hasId(visNone, "model_manager"), "model_manager card always visible");
        check(!hasId(visNone, "one_plane_model") && hasId(visAll, "one_plane_model"),
                "one_plane_model gated on one_plane_pack capability");

        // 4. Search filtering edge cases
        check(HelpCatalog.search(visAll, null).size() == visAll.size(), "null query returns all");
        check(HelpCatalog.search(visAll, "   ").size() == visAll.size(), "blank query returns all");
        List<HelpCatalog.Card> eggHits = HelpCatalog.search(visAll, "SOFT YOLK");
        check(eggHits.size() == 1 && "voice".equals(eggHits.get(0).id), "case-insensitive search found voice card");
        check(eggHits.get(0).visibleText().contains("Hands-free") && eggHits.get(0).visibleText().contains("dictate"),
                "voice card describes split mic + Hands-free");
        check(hasId(visNone, "local_library"), "local_library card present");
        check(hasId(visNone, "rendered_answers"), "rendered_answers card present");
        List<HelpCatalog.Card> strictHits = HelpCatalog.search(visNone, "Strict mode");
        check(strictHits.size() == 1 && "web_lookups".equals(strictHits.get(0).id),
                "web_lookups card explains Strict mode");
        List<HelpCatalog.Card> libCardHits = HelpCatalog.search(visNone, "library search is blocked");
        check(libCardHits.size() == 1 && "local_library".equals(libCardHits.get(0).id)
                && libCardHits.get(0).visibleText().contains("asks before running a web search"),
                "local_library card explains web-memory block & web search confirmation");
        List<HelpCatalog.Card> coolHits = HelpCatalog.search(visNone, "Cool");
        check(!coolHits.isEmpty(), "Cool mode mentioned even when read_pace is false");
        List<HelpCatalog.Card> reportHits = HelpCatalog.search(visAll, "Attach report.pdf");
        check(reportHits.size() == 1 && "attach_file".equals(reportHits.get(0).id),
                "inline backticks stripped in search");
        check(HelpCatalog.search(visAll, "zzzz_no_match_999").isEmpty(), "non-matching search returns empty");

        // 5. Parser edge cases: BOM, CRLF, non-metadata comments, multi-line fields, multi-flag gating, slugify
        check(HelpCatalog.parse(null).isEmpty() && HelpCatalog.parse("  ").isEmpty(), "empty input");
        String synthetic = "\uFEFF# Title\r\n"
                + "<!-- requires: VISION, STATE_SAVE -->\r\n"
                + "<!-- translator note: keep short -->\r\n"
                + "## Combo Feature!\r\n"
                + "Line one.\r\n"
                + "<!-- internal note inside card -->\r\n"
                + "Line two.\r\n"
                + "**Where:** Top bar\r\n"
                + "and Settings.\r\n"
                + "**Example:** \"Try it\"\r\n"
                + "**Cost:** Tiny\r\n"
                + "battery cost.\r\n"
                + "# Mid-file section header\r\n"
                + "## Unknown Flag Card\r\n"
                + "Summary.\r\n";
        List<HelpCatalog.Card> syn = HelpCatalog.parse(synthetic);
        check(syn.size() == 2, "parsed 2 synthetic cards, got " + syn.size());
        HelpCatalog.Card c0 = syn.get(0);
        check("combo_feature".equals(c0.id), "slugified id: " + c0.id);
        check("Line one. Line two.".equals(c0.summary), "summary unaffected by inline comment: " + c0.summary);
        check("Top bar and Settings.".equals(c0.where), "multi-line Where preserved: " + c0.where);
        check("Tiny battery cost.".equals(c0.cost), "multi-line Cost preserved: " + c0.cost);
        check(c0.requires.contains("vision") && c0.requires.contains("state_save"), "multi-flag lowercased & preserved");
        check(HelpCatalog.filterVisible(syn, visionOnly).size() == 1, "combo card hidden when only 1 of 2 flags set");
        check(HelpCatalog.filterVisible(syn, allOn).size() == 2, "combo card shown when both flags set");

        System.out.println("HelpCatalogTest ok (" + all.size() + " cards, " + coveredFlags.size()
                + " caps flags, " + coveredSections.size() + " settings sections verified)");
    }

    private static boolean hasId(List<HelpCatalog.Card> cards, String id) {
        for (HelpCatalog.Card c : cards) if (id.equals(c.id)) return true;
        return false;
    }
}
