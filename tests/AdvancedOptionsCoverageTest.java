package com.thinkoff.tensorfold;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Guardrail and unit tests for the Advanced settings registry (§2.5):
 *  1. Scans {@code engine/vulkan_m1/*.zig} (and {@code *.c}) for {@code getenv("TF_VK_...")} /
 *     {@code getenvSlice("TF_VK_...")} and fails if any variable is neither in {@link AdvancedOptions#ROWS}
 *     nor in {@link AdvancedOptions#INTERNAL_ONLY} (with a non-empty reason).
 *  2. Fails if any registry row has no help entry in {@code app/src/main/res/raw/help.md}.
 *  3. Verifies defaults, validation, Extra engine flags allowlist, OPEN-time load sig hashing,
 *     CHANGES_ANSWERS saved-reading hash folding, and Finding 1 adapter resolution.
 */
public final class AdvancedOptionsCoverageTest {
    private static void check(boolean cond, String msg) {
        if (!cond) throw new AssertionError(msg);
    }

    public static void main(String[] args) throws Exception {
        File engineDir = new File(args.length > 0 ? args[0] : "engine/vulkan_m1");
        File helpFile = new File(args.length > 1 ? args[1] : "app/src/main/res/raw/help.md");

        testEngineEnvCoverage(engineDir);
        testHelpEntriesCoverage(helpFile);
        testRegistryInvariants();
        testValidationAndExtraFlags();
        testPlanHashesAndDefaults();

        System.out.println("AdvancedOptionsCoverageTest ok (" + AdvancedOptions.ROWS.size()
                + " rows, " + AdvancedOptions.INTERNAL_ONLY.size() + " internal-only entries verified)");
    }

    private static void testEngineEnvCoverage(File engineDir) throws Exception {
        check(engineDir.isDirectory(), "engine/vulkan_m1 directory missing at " + engineDir.getAbsolutePath());
        File[] files = engineDir.listFiles((d, name) -> name.endsWith(".zig") || name.endsWith(".c"));
        check(files != null && files.length > 0, "no .zig/.c files found in " + engineDir.getAbsolutePath());

        Pattern envPat = Pattern.compile("(?:getenv|getenvSlice)\\s*\\(\\s*\"(TF_VK_[A-Z0-9_]+)\"");
        Set<String> scanned = new TreeSet<>();
        for (File f : files) {
            List<String> lines = Files.readAllLines(f.toPath(), StandardCharsets.UTF_8);
            for (String line : lines) {
                String trimmed = line.trim();
                if (trimmed.startsWith("//") || trimmed.startsWith("/*") || trimmed.startsWith("*")) continue;
                Matcher m = envPat.matcher(line);
                while (m.find()) {
                    scanned.add(m.group(1));
                }
            }
        }
        check(scanned.size() >= 80, "expected >=80 TF_VK_* vars in engine/vulkan_m1, found " + scanned.size());

        List<String> uncovered = new ArrayList<>();
        for (String env : scanned) {
            boolean inRegistry = AdvancedOptions.BY_ENV.containsKey(env);
            boolean inInternal = AdvancedOptions.INTERNAL_ONLY.containsKey(env);
            if (!inRegistry && !inInternal) {
                uncovered.add(env);
            }
        }
        check(uncovered.isEmpty(),
                "Uncovered TF_VK_* variables in engine/vulkan_m1 (add to AdvancedOptions.ROWS or INTERNAL_ONLY): "
                        + uncovered);

        // No overlap between registry ROWS and INTERNAL_ONLY, and every INTERNAL_ONLY entry carries a non-empty reason
        for (Map.Entry<String, String> e : AdvancedOptions.INTERNAL_ONLY.entrySet()) {
            check(!AdvancedOptions.BY_ENV.containsKey(e.getKey()),
                    "Variable appears in both ROWS and INTERNAL_ONLY: " + e.getKey());
            check(e.getValue() != null && !e.getValue().trim().isEmpty(),
                    "INTERNAL_ONLY entry missing reason: " + e.getKey());
        }
    }

    private static void testHelpEntriesCoverage(File helpFile) throws Exception {
        check(helpFile.isFile(), "help.md missing at " + helpFile.getAbsolutePath());
        String raw = new String(Files.readAllBytes(helpFile.toPath()), StandardCharsets.UTF_8);
        Map<String, String> helpEntries = AdvancedOptions.parseHelpEntries(raw);

        List<String> missingHelp = new ArrayList<>();
        Set<String> seenAnchors = new HashSet<>();
        for (AdvancedOptions.Option opt : AdvancedOptions.ROWS) {
            check(opt.helpAnchor != null && !opt.helpAnchor.isEmpty(),
                    "Registry row missing helpAnchor: " + opt.env);
            check(seenAnchors.add(opt.helpAnchor),
                    "Duplicate helpAnchor '" + opt.helpAnchor + "' on " + opt.env);
            String entry = helpEntries.get(opt.helpAnchor);
            if (entry == null || entry.trim().isEmpty()) {
                missingHelp.add(opt.env + " (" + opt.helpAnchor + ")");
            } else {
                String low = entry.toLowerCase(java.util.Locale.ROOT);
                check(low.contains("default:"),
                        "Help entry for " + opt.env + " should state its default: " + entry);
                check(low.contains("measured:") || low.contains("diagnostic"),
                        "Help entry for " + opt.env + " should state what was measured: " + entry);
                check(low.contains("exact") || low.contains("changes answers") || low.contains("diagnostic"),
                        "Help entry for " + opt.env + " should state Exact / Changes answers / Diagnostic: " + entry);
            }
        }
        check(missingHelp.isEmpty(),
                "Registry rows missing help entries in res/raw/help.md: " + missingHelp);
    }

    private static void testRegistryInvariants() {
        check(!AdvancedOptions.ROWS.isEmpty(), "ROWS must not be empty");
        check(AdvancedOptions.EXISTING_SETTINGS.size() == 13, "expected 13 existing settings refs (§3.1)");
        for (AdvancedOptions.Option opt : AdvancedOptions.ROWS) {
            check(opt.key.equals("adv_" + opt.env), "pref key format mismatch: " + opt.key);
            check(AdvancedOptions.EXTRA_KEY_PATTERN.matcher(opt.env).matches(), "invalid env name: " + opt.env);
            check(opt.title != null && !opt.title.trim().isEmpty(), "empty title for " + opt.env);
            check(opt.explainer != null && !opt.explainer.trim().isEmpty(), "empty explainer for " + opt.env);
            check(opt.group != null && opt.kind != null && opt.label != null && opt.readAt != null,
                    "null metadata on " + opt.env);
            check(AdvancedOptions.ENGINE_DEFAULT.equals(opt.defaultValue),
                    "defaultValue must be ENGINE_DEFAULT so defaults match existing behaviour: " + opt.env);
            if (opt.kind == AdvancedOptions.Kind.ENUM) {
                check(!opt.enumValues.isEmpty(), "ENUM option missing choices: " + opt.env);
            }
        }
        for (String owned : AdvancedOptions.APP_OWNED_ENVS) {
            check(AdvancedOptions.INTERNAL_ONLY.containsKey(owned),
                    "APP_OWNED_ENVS key must be documented in INTERNAL_ONLY: " + owned);
            check(!AdvancedOptions.BY_ENV.containsKey(owned),
                    "APP_OWNED_ENVS key must not overlap registry ROWS: " + owned);
        }
    }

    private static void testValidationAndExtraFlags() {
        AdvancedOptions.Option chunk = AdvancedOptions.BY_ENV.get("TF_VK_PREFILL_CHUNK");
        check(AdvancedOptions.validateValue(chunk, "") == null, "default valid");
        check(AdvancedOptions.validateValue(chunk, "512") == null, "512 valid");
        check(AdvancedOptions.validateValue(chunk, "-1") != null, "-1 rejected");
        check(AdvancedOptions.validateValue(chunk, "2048") != null, "2048 rejected");
        check(AdvancedOptions.validateValue(chunk, "abc") != null, "non-int rejected");

        AdvancedOptions.Option evict = AdvancedOptions.BY_ENV.get("TF_VK_EVICT");
        check(AdvancedOptions.validateValue(evict, "lru") == null, "lru valid");
        check(AdvancedOptions.validateValue(evict, "fifo") != null, "fifo rejected");

        AdvancedOptions.Option lora = AdvancedOptions.BY_ENV.get("TF_VK_LORA");
        check(AdvancedOptions.validateValue(lora, AdvancedOptions.OFF_SENTINEL) == null, "OFF sentinel valid");
        check(AdvancedOptions.validateValue(lora, "adapter.safetensors") == null, "safe relative filename valid");
        check(AdvancedOptions.validateValue(lora, "../evil.safetensors") != null, "path traversal rejected");

        AdvancedOptions.ExtraFlagsParse ok = AdvancedOptions.parseExtraFlags(
                "# comment\nTF_VK_LOGITS_SHA=1\nTF_VK_PREFILL_MB=\n");
        check(!ok.hasErrors(), "valid extra flags should parse cleanly: " + ok.errors);
        check(!ok.hasWarnings(), "non-owned extra flags should not emit warnings: " + ok.warnings);
        check("1".equals(ok.entries.get("TF_VK_LOGITS_SHA")), "extra set parsed");
        check(ok.entries.containsKey("TF_VK_PREFILL_MB") && ok.entries.get("TF_VK_PREFILL_MB") == null,
                "blank value represents unset");

        AdvancedOptions.ExtraFlagsParse bad = AdvancedOptions.parseExtraFlags(
                "PATH=/tmp\nLD_PRELOAD=foo.so\ntf_vk_lower=1\nNO_EQUALS\n");
        check(bad.hasErrors() && bad.errors.size() == 4,
                "all non-TF_VK_* / malformed extra lines must be rejected: " + bad.errors);
        check(bad.entries.isEmpty(), "no invalid keys accepted");
    }

    private static void testPlanHashesAndDefaults() {
        File modelDir = new File("/tmp/fake_model");
        File filesDir = new File("/tmp/fake_files");

        // 1. All defaults: baseline-managed vars untouched, non-baseline vars unset, empty sig hashes
        AdvancedOptions.Plan defPlan = AdvancedOptions.buildPlan(Collections.emptyMap(), "", modelDir, filesDir, null);
        check(defPlan.activeOverrides.isEmpty(), "default plan has no active overrides");
        check(defPlan.openLoadSigHash.isEmpty(), "default plan has empty openLoadSigHash");
        check(defPlan.answerChangeHash.isEmpty(), "default plan has empty answerChangeHash");
        check(!defPlan.mutations.containsKey("TF_VK_PREFILL_MB"),
                "baseline-managed TF_VK_PREFILL_MB must stay untouched at default");
        check(!defPlan.mutations.containsKey("TF_VK_LORA"),
                "baseline-managed TF_VK_LORA must stay untouched at default");
        check(defPlan.mutations.containsKey("TF_VK_GPU_PREFILL_BATCH")
                && defPlan.mutations.get("TF_VK_GPU_PREFILL_BATCH") == null,
                "non-baseline vars at default are explicitly unset");

        // 2. Exact OPEN-time toggle changes openLoadSigHash ONLY (not answerChangeHash)
        Map<String, String> exactOpen = new LinkedHashMap<>();
        exactOpen.put("TF_VK_GPU_PREFILL_BATCH", "1");
        AdvancedOptions.Plan pExact = AdvancedOptions.buildPlan(exactOpen, "", modelDir, filesDir, null);
        check("1".equals(pExact.mutations.get("TF_VK_GPU_PREFILL_BATCH")), "batch=1 set");
        check(!pExact.openLoadSigHash.isEmpty(), "OPEN-time toggle sets openLoadSigHash");
        check(pExact.answerChangeHash.isEmpty(), "EXACT toggle leaves answerChangeHash empty");

        // 3. Diagnostic TURN-time toggle leaves both openLoadSigHash and answerChangeHash empty
        Map<String, String> diagTurn = new LinkedHashMap<>();
        diagTurn.put("TF_VK_LOGITS_SHA", "1");
        AdvancedOptions.Plan pDiagTurn = AdvancedOptions.buildPlan(diagTurn, "", modelDir, filesDir, null);
        check("1".equals(pDiagTurn.mutations.get("TF_VK_LOGITS_SHA")), "logits_sha=1 set");
        check(pDiagTurn.openLoadSigHash.isEmpty(), "TURN-time toggle does not trigger reload");
        check(pDiagTurn.answerChangeHash.isEmpty(), "DIAGNOSTIC toggle does not change answer hash");

        // 4. Diagnostic OPEN-time toggle (e.g. TF_VK_CACHE_AUDIT) triggers reload via openLoadSigHash
        Map<String, String> diagOpen = new LinkedHashMap<>();
        diagOpen.put("TF_VK_CACHE_AUDIT", "1");
        AdvancedOptions.Plan pDiagOpen = AdvancedOptions.buildPlan(diagOpen, "", modelDir, filesDir, null);
        check(!pDiagOpen.openLoadSigHash.isEmpty(), "OPEN-time diagnostic toggle triggers reload");
        check(pDiagOpen.answerChangeHash.isEmpty(), "DIAGNOSTIC toggle leaves answer hash empty");

        // 5. Answer-changing OPEN-time toggle sets BOTH openLoadSigHash and answerChangeHash
        Map<String, String> ansOpen = new LinkedHashMap<>();
        ansOpen.put("TF_VK_LORA", AdvancedOptions.OFF_SENTINEL);
        AdvancedOptions.Plan pAns = AdvancedOptions.buildPlan(ansOpen, "", modelDir, filesDir, null);
        check(pAns.mutations.containsKey("TF_VK_LORA") && pAns.mutations.get("TF_VK_LORA") == null,
                "OFF_SENTINEL unsets TF_VK_LORA");
        check(!pAns.openLoadSigHash.isEmpty(), "LoRA off sets openLoadSigHash");
        check(!pAns.answerChangeHash.isEmpty(), "LoRA off sets answerChangeHash");
        String folded = AdvancedOptions.foldAnswerHashIntoPackHash("0123456789abcdef", pAns.answerChangeHash);
        check(folded.startsWith("0123456789abcdef-a") && StateStore.validStem("123__m__" + folded),
                "folded pack hash must remain a valid StateStore stem: " + folded);
        check("0123456789abcdef".equals(AdvancedOptions.foldAnswerHashIntoPackHash("0123456789abcdef", "")),
                "empty answerChangeHash preserves legacy pack hash");

        // 6. Trace file resolves into app filesDir when on, unsets when off
        Map<String, String> traceOn = new LinkedHashMap<>();
        traceOn.put("TF_VK_ROUTE_TRACE", "1");
        AdvancedOptions.Plan pTrace = AdvancedOptions.buildPlan(traceOn, "", modelDir, filesDir, null);
        check(new File(filesDir, "route_trace.bin").getAbsolutePath().equals(pTrace.mutations.get("TF_VK_ROUTE_TRACE")),
                "route trace resolves inside filesDir");

        // 7. Extra flags apply last, override registry, and clear removed extra keys from previous turn
        Set<String> prevExtras = new LinkedHashSet<>(Arrays.asList("TF_VK_OLD_CUSTOM"));
        AdvancedOptions.Plan pExtra = AdvancedOptions.buildPlan(exactOpen,
                "TF_VK_GPU_PREFILL_BATCH=0\nTF_VK_NEW_CUSTOM=42\n", modelDir, filesDir, prevExtras);
        check("0".equals(pExtra.mutations.get("TF_VK_GPU_PREFILL_BATCH")), "extra flags override registry");
        check("42".equals(pExtra.mutations.get("TF_VK_NEW_CUSTOM")), "extra custom flag applied");
        check(pExtra.mutations.containsKey("TF_VK_OLD_CUSTOM") && pExtra.mutations.get("TF_VK_OLD_CUSTOM") == null,
                "removed extra flag from previous turn is unset");
        check(!pExtra.openLoadSigHash.isEmpty() && !pExtra.answerChangeHash.isEmpty(),
                "unknown extra flags conservatively fold into both reload and answer-change hashes");

        // 8. Copy formatting outputs ENV=value lines
        String copied = AdvancedOptions.formatNonDefaultLines(exactOpen, "TF_VK_LOGITS_SHA=1", modelDir, filesDir);
        check(copied.contains("TF_VK_GPU_PREFILL_BATCH=1") && copied.contains("TF_VK_LOGITS_SHA=1"),
                "formatNonDefaultLines output: " + copied);
    }
}
