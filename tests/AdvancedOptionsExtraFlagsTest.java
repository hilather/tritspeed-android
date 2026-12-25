package com.thinkoff.tensorfold;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * JVM unit tests for PR 72 review fix (extra-flag removal vs app-owned env vars and owned-key warnings):
 *  1. Removing an extra flag for an app-owned key (recorded in {@code baselineTouchedKeys}) leaves the
 *     app's value intact instead of unsetting it.
 *  2. An extra flag for an app-owned / Settings-owned key emits a warning in {@link AdvancedOptions#parseExtraFlags}.
 *  3. Removing an extra flag for a non-owned key still unsets it cleanly.
 *  4. {@link EngineSetup#apply} routes every baseline env mutation through {@code baselineSet}/{@code baselineUnset}
 *     into {@code baselineTouched} before calling {@link AdvancedOptions#buildPlan}.
 */
public final class AdvancedOptionsExtraFlagsTest {
    private static void check(boolean cond, String msg) {
        if (!cond) throw new AssertionError(msg);
    }

    private static final List<String> BUG_REPORT_APP_OWNED_KEYS = Arrays.asList(
            "TF_VK_TS_PACK",
            "TF_VK_MAX_CTX",
            "TF_VK_CACHE_MB",
            "TF_VK_HERETIC_EDIT",
            "TF_VK_MTP",
            "TF_VK_HEAT_FILE",
            "TF_VK_PIN_PCT",
            "TF_VK_REASONING_EFFORT",
            "TF_VK_DRY_MULT",
            "TF_VK_DRY_ALLOWED",
            "TF_VK_EXP_Q2",
            "TF_VK_Q2_PACK"
    );

    public static void main(String[] args) throws Exception {
        testRemovingExtraFlagLeavesAppOwnedValues();
        testAppOwnedExtraFlagsProduceWarnings();
        testRemovingNonOwnedExtraFlagStillUnsetsIt();
        testEngineSetupBaselineTrackingInvariant();
        System.out.println("AdvancedOptionsExtraFlagsTest ok");
    }

    private static void applyMutations(Map<String, String> env, Map<String, String> mutations) {
        for (Map.Entry<String, String> e : mutations.entrySet()) {
            if (e.getValue() == null) env.remove(e.getKey());
            else env.put(e.getKey(), e.getValue());
        }
    }

    /**
     * Simulates two consecutive turns where Turn 1 overrides app-owned keys via Extra engine flags
     * and Turn 2 deletes those extra flags. Every key touched by EngineSetup.apply()'s baseline pass
     * must retain the app's value on Turn 2 (never unset by buildPlan).
     */
    private static void testRemovingExtraFlagLeavesAppOwnedValues() {
        File modelDir = new File("/tmp/fake_model");
        File filesDir = new File("/tmp/fake_files");

        Map<String, String> baselineValues = new LinkedHashMap<>();
        baselineValues.put("TF_VK_TS_PACK", "/models/qwen4/experts_ts.bin");
        baselineValues.put("TF_VK_MAX_CTX", "8192");
        baselineValues.put("TF_VK_CACHE_MB", "4096");
        baselineValues.put("TF_VK_HERETIC_EDIT", "/models/qwen4/heretic_experts.tshe");
        baselineValues.put("TF_VK_MTP", "1");
        baselineValues.put("TF_VK_HEAT_FILE", "/models/qwen4/expert_heat.bin");
        baselineValues.put("TF_VK_PIN_PCT", "50");
        baselineValues.put("TF_VK_REASONING_EFFORT", "low");
        baselineValues.put("TF_VK_DRY_MULT", "0.7000");
        baselineValues.put("TF_VK_DRY_ALLOWED", "8");
        baselineValues.put("TF_VK_EXP_Q2", "0");
        baselineValues.put("TF_VK_Q2_PACK", null); // baseline explicitly unset this key
        baselineValues.put("TF_VK_CHAT_MAX_TOKENS", "2048");
        baselineValues.put("TF_VK_PIPELINE_CACHE_DIR", "/cache/vk_pipeline_cache");
        baselineValues.put("TF_VK_FUTURE_APP_KEY", "app_v1"); // proves dynamic tracking works for any future key

        Set<String> baselineTouched = new LinkedHashSet<>(AdvancedOptions.BASELINE_MANAGED_ENVS);
        baselineTouched.addAll(baselineValues.keySet());

        // Turn 1: baseline runs, then user's extra flags override all bug-report app-owned keys + a future key + non-owned key
        Map<String, String> env = new LinkedHashMap<>();
        applyMutations(env, baselineValues);

        StringBuilder turn1Extra = new StringBuilder();
        for (String key : BUG_REPORT_APP_OWNED_KEYS) {
            turn1Extra.append(key).append("=override_").append(key).append('\n');
        }
        turn1Extra.append("TF_VK_FUTURE_APP_KEY=override_future\n");
        turn1Extra.append("TF_VK_TEMP_CUSTOM=99\n");

        AdvancedOptions.Plan plan1 = AdvancedOptions.buildPlan(
                Collections.emptyMap(), turn1Extra.toString(), modelDir, filesDir,
                Collections.emptySet(), baselineTouched);
        applyMutations(env, plan1.mutations);
        check("override_TF_VK_TS_PACK".equals(env.get("TF_VK_TS_PACK")), "Turn 1 override applied");
        check("99".equals(env.get("TF_VK_TEMP_CUSTOM")), "Turn 1 custom extra applied");
        check(plan1.extraKeys.contains("TF_VK_TS_PACK") && plan1.extraKeys.contains("TF_VK_TEMP_CUSTOM"),
                "Turn 1 extraKeys recorded");

        // Turn 2: user deletes every extra flag. Baseline runs first and sets app-owned values again.
        applyMutations(env, baselineValues);
        AdvancedOptions.Plan plan2 = AdvancedOptions.buildPlan(
                Collections.emptyMap(), "", modelDir, filesDir,
                plan1.extraKeys, baselineTouched);

        for (String key : BUG_REPORT_APP_OWNED_KEYS) {
            check(!plan2.mutations.containsKey(key),
                    "buildPlan must not emit a clear mutation for app-owned key: " + key);
        }
        check(!plan2.mutations.containsKey("TF_VK_FUTURE_APP_KEY"),
                "buildPlan must not clear any dynamically tracked baselineTouched key");
        check(plan2.mutations.containsKey("TF_VK_TEMP_CUSTOM") && plan2.mutations.get("TF_VK_TEMP_CUSTOM") == null,
                "non-owned extra key must still be scheduled for unset");

        applyMutations(env, plan2.mutations);

        check("/models/qwen4/experts_ts.bin".equals(env.get("TF_VK_TS_PACK")),
                "TF_VK_TS_PACK must keep the app's pack path after deleting extra flag: " + env.get("TF_VK_TS_PACK"));
        check("8192".equals(env.get("TF_VK_MAX_CTX")),
                "TF_VK_MAX_CTX must keep the app's window: " + env.get("TF_VK_MAX_CTX"));
        check("4096".equals(env.get("TF_VK_CACHE_MB")),
                "TF_VK_CACHE_MB must keep the app's cache MB: " + env.get("TF_VK_CACHE_MB"));
        check("/models/qwen4/heretic_experts.tshe".equals(env.get("TF_VK_HERETIC_EDIT")),
                "TF_VK_HERETIC_EDIT must keep the app's path");
        check("1".equals(env.get("TF_VK_MTP")), "TF_VK_MTP must keep the app's value");
        check("/models/qwen4/expert_heat.bin".equals(env.get("TF_VK_HEAT_FILE")),
                "TF_VK_HEAT_FILE must keep the app's path");
        check("50".equals(env.get("TF_VK_PIN_PCT")), "TF_VK_PIN_PCT must keep the app's value");
        check("low".equals(env.get("TF_VK_REASONING_EFFORT")), "TF_VK_REASONING_EFFORT must keep the app's value");
        check("0.7000".equals(env.get("TF_VK_DRY_MULT")), "TF_VK_DRY_MULT must keep the app's value");
        check("8".equals(env.get("TF_VK_DRY_ALLOWED")), "TF_VK_DRY_ALLOWED must keep the app's value");
        check("0".equals(env.get("TF_VK_EXP_Q2")), "TF_VK_EXP_Q2 must keep the app's value");
        check(!env.containsKey("TF_VK_Q2_PACK"), "TF_VK_Q2_PACK remains unset as set by baseline");
        check("app_v1".equals(env.get("TF_VK_FUTURE_APP_KEY")),
                "dynamically tracked app key keeps its baseline value");
        check(!env.containsKey("TF_VK_TEMP_CUSTOM"),
                "removed non-owned extra key must be unset from env");
    }

    /**
     * Verifies that parseExtraFlags warns on every app-owned / Settings-owned key (whether set or unset),
     * deduplicates repeated keys, does not warn on non-owned keys, and still rejects invalid key names.
     */
    private static void testAppOwnedExtraFlagsProduceWarnings() {
        for (String key : BUG_REPORT_APP_OWNED_KEYS) {
            check(AdvancedOptions.APP_OWNED_ENVS.contains(key),
                    "bug-report app-owned key missing from APP_OWNED_ENVS: " + key);
        }

        for (String owned : AdvancedOptions.APP_OWNED_ENVS) {
            AdvancedOptions.ExtraFlagsParse setRes = AdvancedOptions.parseExtraFlags(owned + "=1");
            check(!setRes.hasErrors(), "owned key should warn rather than hard-error: " + owned + " -> " + setRes.errors);
            check(setRes.hasWarnings() && setRes.warnings.size() == 1,
                    "owned key must produce exactly 1 warning: " + owned + " -> " + setRes.warnings);
            check(setRes.warnings.get(0).contains(owned),
                    "warning text must name offending key: " + setRes.warnings.get(0));
            check("1".equals(setRes.entries.get(owned)), "owned key entry still parsed when warned");

            AdvancedOptions.ExtraFlagsParse unsetRes = AdvancedOptions.parseExtraFlags(owned + "=");
            check(!unsetRes.hasErrors() && unsetRes.hasWarnings(),
                    "explicitly unsetting an owned key must also warn: " + owned);
        }

        // Duplicate entries for the same owned key produce a single warning and keep the last value
        AdvancedOptions.ExtraFlagsParse dup = AdvancedOptions.parseExtraFlags(
                "TF_VK_CACHE_MB=2048\nTF_VK_CACHE_MB=3072\nTF_VK_MAX_CTX=16384\n");
        check(!dup.hasErrors(), "duplicate owned keys should not error");
        check(dup.warnings.size() == 2, "expected 2 unique warnings, got " + dup.warnings);
        check("3072".equals(dup.entries.get("TF_VK_CACHE_MB")), "last value wins on duplicate key");

        // Non-owned valid keys produce zero warnings and zero errors
        AdvancedOptions.ExtraFlagsParse clean = AdvancedOptions.parseExtraFlags(
                "# safe experimental flags\nTF_VK_LOGITS_SHA=1\nTF_VK_GPU_PREFILL_BATCH=1\nTF_VK_CUSTOM_EXP=7\n");
        check(!clean.hasErrors() && !clean.hasWarnings(),
                "non-owned flags should have neither errors nor warnings: err="
                        + clean.errors + " warn=" + clean.warnings);

        // Invalid keys are still rejected as errors
        AdvancedOptions.ExtraFlagsParse invalid = AdvancedOptions.parseExtraFlags("PATH=/tmp\nFOO=bar\n");
        check(invalid.hasErrors() && invalid.errors.size() == 2 && invalid.entries.isEmpty(),
                "invalid keys must still be rejected");

        // Plan exposes extraWarnings for logging
        AdvancedOptions.Plan warnPlan = AdvancedOptions.buildPlan(
                Collections.emptyMap(), "TF_VK_TS_PACK=/tmp/a.bin\n",
                new File("/tmp/m"), new File("/tmp/f"), null, null);
        check(warnPlan.extraWarnings.size() == 1 && warnPlan.extraWarnings.get(0).contains("TF_VK_TS_PACK"),
                "Plan must surface extraWarnings: " + warnPlan.extraWarnings);
    }

    /**
     * Verifies removing a non-owned extra flag unsets it while keeping any still-present extra flag.
     */
    private static void testRemovingNonOwnedExtraFlagStillUnsetsIt() {
        File modelDir = new File("/tmp/fake_model");
        File filesDir = new File("/tmp/fake_files");
        Set<String> baselineTouched = new LinkedHashSet<>(Arrays.asList(
                "TF_VK_TS_PACK", "TF_VK_MAX_CTX", "TF_VK_CACHE_MB", "TF_VK_PREFILL_MB"));
        Set<String> prevExtras = new LinkedHashSet<>(Arrays.asList(
                "TF_VK_REMOVED_ONE", "TF_VK_REMOVED_TWO", "TF_VK_KEPT_FLAG"));

        AdvancedOptions.Plan plan = AdvancedOptions.buildPlan(
                Collections.emptyMap(), "TF_VK_KEPT_FLAG=hello\n",
                modelDir, filesDir, prevExtras, baselineTouched);

        check(plan.mutations.containsKey("TF_VK_REMOVED_ONE") && plan.mutations.get("TF_VK_REMOVED_ONE") == null,
                "TF_VK_REMOVED_ONE must be unset");
        check(plan.mutations.containsKey("TF_VK_REMOVED_TWO") && plan.mutations.get("TF_VK_REMOVED_TWO") == null,
                "TF_VK_REMOVED_TWO must be unset");
        check("hello".equals(plan.mutations.get("TF_VK_KEPT_FLAG")),
                "TF_VK_KEPT_FLAG must retain its active value");
        check(!plan.mutations.containsKey("TF_VK_TS_PACK"),
                "baseline-touched TF_VK_TS_PACK must stay untouched");
    }

    /**
     * Static guard on EngineSetup.java: ensures every baseline Os.setenv/Os.unsetenv call in
     * EngineSetup.apply() before AdvancedOptions.buildPlan() goes through baselineSet/baselineUnset
     * and covers every app-owned key from the PR 72 review finding.
     */
    private static void testEngineSetupBaselineTrackingInvariant() throws Exception {
        File f = new File("app/src/main/java/com/thinkoff/tensorfold/EngineSetup.java");
        if (!f.isFile()) return;
        String src = new String(Files.readAllBytes(f.toPath()), StandardCharsets.UTF_8);
        int start = src.indexOf("Set<String> baselineTouched = new LinkedHashSet<>();");
        check(start > 0, "EngineSetup.apply() must create baselineTouched set");
        int end = src.indexOf("AdvancedOptions.buildPlan(", start);
        check(end > start, "EngineSetup.apply() must call AdvancedOptions.buildPlan after baseline");
        String baselineSection = src.substring(start, end);

        check(!baselineSection.contains("Os.setenv(") && !baselineSection.contains("Os.unsetenv("),
                "EngineSetup.apply() baseline must route every env change through baselineSet/baselineUnset");

        for (String key : BUG_REPORT_APP_OWNED_KEYS) {
            boolean tracked = baselineSection.contains("baselineSet(baselineTouched, \"" + key + "\"")
                    || baselineSection.contains("baselineUnset(baselineTouched, \"" + key + "\"");
            check(tracked, "EngineSetup.apply() baseline must track app-owned key: " + key);
        }
        for (String key : AdvancedOptions.BASELINE_MANAGED_ENVS) {
            boolean tracked = baselineSection.contains("baselineSet(baselineTouched, \"" + key + "\"")
                    || baselineSection.contains("baselineUnset(baselineTouched, \"" + key + "\"");
            check(tracked, "EngineSetup.apply() baseline must track BASELINE_MANAGED_ENVS key: " + key);
        }
        int buildCallEnd = src.indexOf(");", end);
        check(buildCallEnd > end && src.substring(end, buildCallEnd).contains("baselineTouched"),
                "EngineSetup.apply() must pass baselineTouched into AdvancedOptions.buildPlan");
    }
}
