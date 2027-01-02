package com.thinkoff.tensorfold;

import android.content.SharedPreferences;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Single source of truth for the Advanced settings tab and engine switch registry.
 *
 * Every {@code TF_VK_*} environment variable read by {@code engine/vulkan_m1/*.zig} (and {@code *.c})
 * must appear either in {@link #ROWS} or in {@link #INTERNAL_ONLY} with a plain reason; this invariant
 * is enforced by {@code tests/AdvancedOptionsCoverageTest.java}.
 *
 * Design rules:
 *  - Every row at {@link #ENGINE_DEFAULT} leaves {@link EngineSetup#apply} behaviour unchanged
 *    (except the attention adapter, which is on by default when its file is present).
 *  - OPEN-time overrides are hashed into {@code TF_VK_APP_LOAD_SIG} so changing any OPEN-time switch
 *    takes effect on the next message without restarting the app.
 *  - CHANGES_ANSWERS overrides are hashed into {@code TF_VK_APP_STATE_SIG} and the saved-reading
 *    fingerprint so a saved {@code .tfs} state is never reused under different answer-changing settings.
 */
final class AdvancedOptions {
    private AdvancedOptions() {}

    /** Sentinel value meaning "leave the app's current behaviour / engine default untouched". */
    static final String ENGINE_DEFAULT = "";
    /** Sentinel stored for PATH_FROM_MODEL_FOLDER rows when the user explicitly forces an auto-loaded file off. */
    static final String OFF_SENTINEL = "__OFF__";
    /** SharedPreferences key for the free-text Extra engine flags box. */
    static final String PREF_EXTRA_FLAGS = "adv_extra_flags";
    /** Strict allowlist for extra engine flag keys. */
    static final Pattern EXTRA_KEY_PATTERN = Pattern.compile("^TF_VK_[A-Z0-9_]+$");

    enum Group {
        PROMPT_READING("Prompt reading", false),
        ANSWERING_SPEED("Answering speed", false),
        MEMORY("Memory", false),
        MODEL_QUALITY("Model and quality", false),
        HEAT_PACING("Heat and pacing", false),
        DIAGNOSTICS("Diagnostics", false),
        DEVELOPER_TUNING("Developer tuning", true);

        final String title;
        final boolean collapsedByDefault;

        Group(String title, boolean collapsedByDefault) {
            this.title = title;
            this.collapsedByDefault = collapsedByDefault;
        }
    }

    enum Kind {
        BOOL,
        ENUM,
        INT,
        FLOAT,
        PATH_FROM_MODEL_FOLDER,
        STRING,
        TRACE_FILE
    }

    enum Label {
        EXACT("Exact"),
        CHANGES_ANSWERS("Changes answers"),
        DIAGNOSTIC("Diagnostic");

        final String chipText;

        Label(String chipText) {
            this.chipText = chipText;
        }
    }

    enum ReadAt {
        OPEN,
        TURN
    }

    static final class Option {
        final String key;
        final String env;
        final String title;
        final String explainer;
        final Group group;
        final Kind kind;
        final String defaultValue;
        final String defaultDisplay;
        final List<String> enumValues;
        final double minNum;
        final double maxNum;
        final String fileHint;
        final Label label;
        final ReadAt readAt;
        final String status;
        final String helpAnchor;
        final boolean unsetWhenZero;

        Option(String env, String title, String explainer, Group group, Kind kind,
               String defaultValue, String defaultDisplay, String[] enumValues,
               double minNum, double maxNum, String fileHint,
               Label label, ReadAt readAt, String status, String helpAnchor, boolean unsetWhenZero) {
            this.key = prefKey(env);
            this.env = env;
            this.title = title;
            this.explainer = explainer;
            this.group = group;
            this.kind = kind;
            this.defaultValue = defaultValue == null ? ENGINE_DEFAULT : defaultValue;
            this.defaultDisplay = defaultDisplay == null ? "Engine default" : defaultDisplay;
            this.enumValues = enumValues == null
                    ? Collections.emptyList()
                    : Collections.unmodifiableList(Arrays.asList(enumValues));
            this.minNum = minNum;
            this.maxNum = maxNum;
            this.fileHint = fileHint == null ? "" : fileHint;
            this.label = label;
            this.readAt = readAt;
            this.status = status == null || status.isEmpty() ? "Not measured on the phone yet" : status;
            this.helpAnchor = helpAnchor;
            this.unsetWhenZero = unsetWhenZero;
        }

        boolean isModified(String storedValue) {
            if (storedValue == null) return false;
            return !storedValue.equals(defaultValue);
        }
    }

    /** Read-only summary entry for a setting that already lives in another Settings tab (§3.1). */
    static final class ExistingSettingRef {
        final String id;
        final String title;
        final String defaultSummary;
        final String labelText;
        final int targetTab;
        final String targetTabLabel;

        ExistingSettingRef(String id, String title, String defaultSummary, String labelText,
                           int targetTab, String targetTabLabel) {
            this.id = id;
            this.title = title;
            this.defaultSummary = defaultSummary;
            this.labelText = labelText;
            this.targetTab = targetTab;
            this.targetTabLabel = targetTabLabel;
        }
    }

    static String prefKey(String env) {
        return "adv_" + env;
    }

    private static Option boolOpt(String env, String title, String explainer, Group group,
                                  String defaultDisplay, Label label, ReadAt readAt,
                                  String status, String helpAnchor, boolean unsetWhenZero) {
        return new Option(env, title, explainer, group, Kind.BOOL, ENGINE_DEFAULT, defaultDisplay,
                null, Double.NaN, Double.NaN, "", label, readAt, status, helpAnchor, unsetWhenZero);
    }

    private static Option enumOpt(String env, String title, String explainer, Group group,
                                  String defaultDisplay, String[] choices, Label label, ReadAt readAt,
                                  String status, String helpAnchor) {
        return new Option(env, title, explainer, group, Kind.ENUM, ENGINE_DEFAULT, defaultDisplay,
                choices, Double.NaN, Double.NaN, "", label, readAt, status, helpAnchor, false);
    }

    private static Option intOpt(String env, String title, String explainer, Group group,
                                 String defaultDisplay, int min, int max, Label label, ReadAt readAt,
                                 String status, String helpAnchor) {
        return new Option(env, title, explainer, group, Kind.INT, ENGINE_DEFAULT, defaultDisplay,
                null, min, max, "", label, readAt, status, helpAnchor, false);
    }

    private static Option floatOpt(String env, String title, String explainer, Group group,
                                   String defaultDisplay, double min, double max, Label label, ReadAt readAt,
                                   String status, String helpAnchor) {
        return new Option(env, title, explainer, group, Kind.FLOAT, ENGINE_DEFAULT, defaultDisplay,
                null, min, max, "", label, readAt, status, helpAnchor, false);
    }

    private static Option pathOpt(String env, String title, String explainer, Group group,
                                  String defaultDisplay, String fileSuffix, Label label, ReadAt readAt,
                                  String status, String helpAnchor) {
        return new Option(env, title, explainer, group, Kind.PATH_FROM_MODEL_FOLDER, ENGINE_DEFAULT, defaultDisplay,
                null, Double.NaN, Double.NaN, fileSuffix, label, readAt, status, helpAnchor, false);
    }

    private static Option stringOpt(String env, String title, String explainer, Group group,
                                    String defaultDisplay, String hint, Label label, ReadAt readAt,
                                    String status, String helpAnchor) {
        return new Option(env, title, explainer, group, Kind.STRING, ENGINE_DEFAULT, defaultDisplay,
                null, Double.NaN, Double.NaN, hint, label, readAt, status, helpAnchor, false);
    }

    private static Option traceOpt(String env, String title, String explainer, Group group,
                                   String defaultDisplay, String traceFileName, Label label, ReadAt readAt,
                                   String status, String helpAnchor) {
        return new Option(env, title, explainer, group, Kind.TRACE_FILE, ENGINE_DEFAULT, defaultDisplay,
                null, Double.NaN, Double.NaN, traceFileName, label, readAt, status, helpAnchor, true);
    }

    /** §3.1: Settings already exposed in the main tabs, listed read-only at the top of Advanced. */
    static final List<ExistingSettingRef> EXISTING_SETTINGS = Collections.unmodifiableList(Arrays.asList(
            new ExistingSettingRef("expert_bits", "Answer quality (4-bit / 2-bit stock experts)",
                    "4-bit; 2-bit hidden for ternary packs", "Changes answers", 0, "Edit in Engine tab"),
            new ExistingSettingRef("prompt_device", "Prompt reading device",
                    "Auto = GPU; NPU opt-in, forced off with the ternary body", "Exact (NPU has own numbers)", 0, "Edit in Engine tab"),
            new ExistingSettingRef("max_ctx", "Context window",
                    "4,096 (exact below ~2k tokens; bigger windows shrink cache)", "Exact", 0, "Edit in Engine tab"),
            new ExistingSettingRef("default_effort", "Default thinking effort",
                    "Off", "Changes answers", 0, "Edit in Engine tab"),
            new ExistingSettingRef("cool_mode", "Cool mode",
                    "Off (10 tok/s + 400 ms read pace)", "Exact", 0, "Edit in Engine tab"),
            new ExistingSettingRef("pace_mode", "Thermal speed limit",
                    "Auto", "Exact", 0, "Edit in Engine tab"),
            new ExistingSettingRef("drafter", "Guess ahead (draft head)",
                    "On", "Exact", 0, "Edit in Engine tab"),
            new ExistingSettingRef("cache_mb", "Model memory (cache MB)",
                    "Auto (manifest: one-plane 5,000 MB)", "Exact", 0, "Edit in Engine tab"),
            new ExistingSettingRef("pin_experts", "Pin most-used experts",
                    "Off, 50%", "Exact", 0, "Edit in Engine tab"),
            new ExistingSettingRef("heretic", "Remove refusals (Heretic)",
                    "On when the pack is present", "Changes answers", 0, "Edit in Engine tab"),
            new ExistingSettingRef("top6", "Top-6 specialists",
                    "Off", "Changes answers", 0, "Edit in Engine tab"),
            new ExistingSettingRef("dry", "DRY repeat control",
                    "Off; 0.70 / base 1.75 / allowed 8 / window 1024", "Changes answers", 0, "Edit in Engine tab"),
            new ExistingSettingRef("web_strict", "Web strict mode after lookups",
                    "Off", "Tools", 2, "Edit in Privacy tab")
    ));

    /** All experimental and diagnostic rows rendered by the Advanced settings tab. */
    static final List<Option> ROWS;
    /** Fast lookup by env var name. */
    static final Map<String, Option> BY_ENV;
    /** Variables intentionally excluded from Advanced UI, each with a documented reason (§3.8). */
    static final Map<String, String> INTERNAL_ONLY;

    static {
        List<Option> r = new ArrayList<>();

        // -------------------------------------------------------------------------
        // §3.2 Prompt reading
        // -------------------------------------------------------------------------
        r.add(intOpt("TF_VK_PREFILL_CHUNK", "Chunked prompt reading",
                "Tokens processed per layer pass so each expert is read once per chunk (0 = off, 2–1024).",
                Group.PROMPT_READING, "512 with a pack (app-forced)", 0, 1024,
                Label.EXACT, ReadAt.OPEN, "Shipping", "adv_prefill_chunk"));

        r.add(boolOpt("TF_VK_PREFILL_MOE_MB", "Grouped expert reading",
                "Group routed expert work by expert ID across the prefill chunk.",
                Group.PROMPT_READING, "On (1) with a pack",
                Label.EXACT, ReadAt.OPEN, "Shipping", "adv_prefill_moe_mb", false));

        r.add(boolOpt("TF_VK_PREFILL_MB", "Batched reading, all stages",
                "Enable multi-token batched prefill stages (setting this turns off the GPU body batch default).",
                Group.PROMPT_READING, "On (1) with a pack",
                Label.EXACT, ReadAt.OPEN, "Shipping (turns off GPU body batch default)", "adv_prefill_mb", false));

        r.add(boolOpt("TF_VK_GPU_PREFILL_BATCH", "Batched reading for the ternary body",
                "Chunk-wide GPU prefill batching across HC, dense body, attention, and DeltaNet.",
                Group.PROMPT_READING, "Engine default (off while all-stages switch is forced)",
                Label.EXACT, ReadAt.OPEN, "Exact (0-bit host test); phone A/B owed", "adv_gpu_prefill_batch", false));

        r.add(boolOpt("TF_VK_PREFILL_QSA_MB", "Batched attention stage (QSA)",
                "Override batched attention prep and KV-reuse stage independently of all-stages batching.",
                Group.PROMPT_READING, "Follows batched reading",
                Label.EXACT, ReadAt.OPEN, "Shipping stage switch", "adv_prefill_qsa_mb", false));

        r.add(boolOpt("TF_VK_PREFILL_HC_MB", "Batched hyper-connections stage (HC)",
                "Override batched hyper-connection and router stage independently of all-stages batching.",
                Group.PROMPT_READING, "Follows batched reading",
                Label.EXACT, ReadAt.OPEN, "Shipping stage switch", "adv_prefill_hc_mb", false));

        r.add(boolOpt("TF_VK_PREFILL_GDN_MB", "Batched DeltaNet stage (GDN)",
                "Override batched DeltaNet conv1d and recurrence stage independently of all-stages batching.",
                Group.PROMPT_READING, "Follows batched reading",
                Label.EXACT, ReadAt.OPEN, "Shipping stage switch", "adv_prefill_gdn_mb", false));

        r.add(enumOpt("TF_VK_GDN_CHUNK", "Chunked DeltaNet in reading",
                "Block size for chunkwise parallel WY DeltaNet recurrence (0 = sequential, 16, or 32).",
                Group.PROMPT_READING, "16 with a pack", new String[]{"0", "16", "32"},
                Label.EXACT, ReadAt.OPEN, "Phone hashes identical (Dec 22)", "adv_gdn_chunk"));

        r.add(stringOpt("TF_VK_BATCH_FALLBACK", "Per-stage batch fallbacks",
                "Comma-separated list of stages to fall back to M=2 during GPU batch bisection (e.g. a2,a4,qsa,gdn,hc,all).",
                Group.PROMPT_READING, "None", "a2,a4,gdn,qsa,hc,overlap,sh_mlp,all",
                Label.EXACT, ReadAt.OPEN, "Bisect tool", "adv_batch_fallback"));

        r.add(boolOpt("TF_VK_COOP_BODY", "Cooperative body kernels",
                "Decode-once cooperative-matrix INT8 GEMM for dense body projections in long chunks.",
                Group.PROMPT_READING, "Off",
                Label.CHANGES_ANSWERS, ReadAt.OPEN, "Changes answers (s8); needs KL + trivia", "adv_coop_body", false));

        r.add(intOpt("TF_VK_COOP_BODY_MIN_TOK", "Cooperative body min tokens",
                "Minimum chunk token count before engaging cooperative INT8 body kernels (64–1024).",
                Group.PROMPT_READING, "256", 64, 1024,
                Label.CHANGES_ANSWERS, ReadAt.OPEN, "Not measured on the phone yet", "adv_coop_body_min_tok"));

        r.add(boolOpt("TF_VK_COOP_BODY_SPLIT_2048X4096", "Cooperative body split 2048x4096",
                "Split 512-token chunks into two 256-token cooperative GEMM passes on wide projections.",
                Group.PROMPT_READING, "On (1)",
                Label.CHANGES_ANSWERS, ReadAt.OPEN, "Not measured on the phone yet", "adv_coop_body_split", false));

        r.add(boolOpt("TF_VK_QSA_COOP_ATTN", "Cooperative attention in reading",
                "FP16 cooperative-matrix FlashAttention for long prompt reading.",
                Group.PROMPT_READING, "Off (on when coop body is on)",
                Label.CHANGES_ANSWERS, ReadAt.OPEN, "Fixes long-read slowdown (~7.5k tok); needs KL + trivia", "adv_qsa_coop_attn", false));

        r.add(boolOpt("TF_VK_QSA_CHUNK_ATTN", "Chunked attention in reading",
                "4-GQA-head x 4-token shared-memory attention kernel for 16x KV reuse.",
                Group.PROMPT_READING, "Engine default (on with GPU batch)",
                Label.EXACT, ReadAt.OPEN, "Exact (0-bit host test vs qsa_attn_mb)", "adv_qsa_chunk_attn", false));

        r.add(intOpt("TF_VK_QSA_CHUNK_MIN_CTX", "Chunked attention min context",
                "Context length threshold where attention switches to the chunked shared-memory kernel.",
                Group.PROMPT_READING, "2049 (0 when forced on)", 0, 131072,
                Label.EXACT, ReadAt.OPEN, "Exact (0-bit host test)", "adv_qsa_chunk_min_ctx"));

        r.add(boolOpt("TF_VK_PREFILL_MOE_IDOT", "INT8 expert reading",
                "Batched INT8 dotPacked4x8EXT ternary expert prefill path.",
                Group.PROMPT_READING, "Off",
                Label.CHANGES_ANSWERS, ReadAt.OPEN, "Parked", "adv_prefill_moe_idot", false));

        r.add(enumOpt("TF_VK_INT8_GRAIN", "INT8 activation grain",
                "Activation quantization granularity when INT8 expert reading is active.",
                Group.PROMPT_READING, "per_128", new String[]{"per_token", "per_128", "per_32"},
                Label.CHANGES_ANSWERS, ReadAt.OPEN, "Parked", "adv_int8_grain"));

        r.add(enumOpt("TF_VK_GDN_RECUR_MODE", "DeltaNet recurrence kernel",
                "Select DeltaNet batched recurrence kernel variant for reading and self-tests.",
                Group.PROMPT_READING, "auto", new String[]{"auto", "mb", "m2_dyn", "m2_copy"},
                Label.EXACT, ReadAt.OPEN, "Exact (host/selftest verified)", "adv_gdn_recur_mode"));

        r.add(boolOpt("TF_VK_HMX_PREFILL", "NPU prompt reading",
                "Run prompt reading on Hexagon NPU (incompatible with the ternary dense body).",
                Group.PROMPT_READING, "Off (Auto; follows Engine tab)",
                Label.CHANGES_ANSWERS, ReadAt.OPEN, "74–76 tok/s path stays opt-in (own numbers)", "adv_hmx_prefill", false));

        // -------------------------------------------------------------------------
        // §3.3 Answering speed
        // -------------------------------------------------------------------------
        r.add(intOpt("TF_VK_PF_AUTO", "Skip prefetch router when idle",
                "Skip speculative prefetch routing when flash I/O is idle (0 = off, 1 = default 2-step, 2–16 = step window).",
                Group.ANSWERING_SPEED, "1 with a pack", 0, 16,
                Label.EXACT, ReadAt.OPEN, "Shipping", "adv_pf_auto"));

        r.add(intOpt("TF_VK_PF_MAX", "Prefetch depth",
                "Maximum number of experts prefetched ahead per layer during decode (0–8).",
                Group.ANSWERING_SPEED, "2", 0, 8,
                Label.EXACT, ReadAt.OPEN, "Not measured on the phone yet", "adv_pf_max"));

        r.add(boolOpt("TF_VK_PF_GUARD", "Prefetch anti-thrash guard",
                "Avoid evicting recently used experts when prefetching ahead.",
                Group.ANSWERING_SPEED, "On (1)",
                Label.EXACT, ReadAt.OPEN, "Not measured on the phone yet", "adv_pf_guard", false));

        r.add(boolOpt("TF_VK_ASYNC_PF", "Async background prefetch",
                "Run speculative expert prefetch reads asynchronously off the decode critical path.",
                Group.ANSWERING_SPEED, "On (1)",
                Label.EXACT, ReadAt.OPEN, "Not measured on the phone yet", "adv_async_pf", false));

        r.add(boolOpt("TF_VK_PF_SHARED_ONLY", "Prefetch shared weights only",
                "Restrict prefetching to shared-only patterns.",
                Group.ANSWERING_SPEED, "Off (0)",
                Label.EXACT, ReadAt.OPEN, "Not measured on the phone yet", "adv_pf_shared_only", false));

        r.add(intOpt("TF_VK_CHAIN_LAYERS", "Chained layers per submit",
                "Maximum consecutive MoE layers chained into one GPU command buffer submit (0–6).",
                Group.ANSWERING_SPEED, "4", 0, 6,
                Label.EXACT, ReadAt.OPEN, "Census owed (Heretic/LoRA layers break chains)", "adv_chain_layers"));

        r.add(boolOpt("TF_VK_HIT_OVERLAP", "Overlap hits with misses",
                "Run GPU compute for cache-hit experts while flash threads load missed experts.",
                Group.ANSWERING_SPEED, "On (1)",
                Label.EXACT, ReadAt.OPEN, "Not measured on the phone yet", "adv_hit_overlap", false));

        r.add(enumOpt("TF_VK_SPEC_M", "Drafts per step",
                "Tokens verified per speculative decode step with the draft head (2, 3, or 4).",
                Group.ANSWERING_SPEED, "2", new String[]{"2", "3", "4"},
                Label.EXACT, ReadAt.TURN, "Not measured on the phone yet", "adv_spec_m"));

        r.add(boolOpt("TF_VK_NGRAM_DRAFT", "N-gram draft helper",
                "Fill additional draft slots from recent prompt and reply n-gram matches.",
                Group.ANSWERING_SPEED, "Off (0)",
                Label.EXACT, ReadAt.TURN, "Not measured on the phone yet", "adv_ngram_draft", false));

        r.add(floatOpt("TF_VK_SPEC_GATE2", "Draft step-2 confidence gate",
                "Minimum draft probability required before speculating a second draft token (0.0–1.0).",
                Group.ANSWERING_SPEED, "0.0", 0.0, 1.0,
                Label.EXACT, ReadAt.TURN, "Not measured on the phone yet", "adv_spec_gate2"));

        r.add(floatOpt("TF_VK_SPEC_GATE3", "Draft step-3 confidence gate",
                "Minimum draft probability required before speculating a third draft token (0.0–1.0).",
                Group.ANSWERING_SPEED, "0.0", 0.0, 1.0,
                Label.EXACT, ReadAt.TURN, "Not measured on the phone yet", "adv_spec_gate3"));

        // -------------------------------------------------------------------------
        // §3.4 Memory
        // -------------------------------------------------------------------------
        r.add(boolOpt("TF_VK_CACHE_SAFE_CLAMP", "Safe cache clamp",
                "Clamp expert cache size against live free RAM to avoid Android low-memory kills.",
                Group.MEMORY, "On (1, app)",
                Label.EXACT, ReadAt.OPEN, "Shipping", "adv_cache_safe_clamp", false));

        r.add(intOpt("TF_VK_CACHE_RESERVE_MB", "Cache reserve (MB)",
                "Extra RAM in MB reserved outside the expert cache for KV window and vision buffers.",
                Group.MEMORY, "From window / vision", 0, 4096,
                Label.EXACT, ReadAt.OPEN, "Not measured on the phone yet", "adv_cache_reserve_mb"));

        r.add(enumOpt("TF_VK_EVICT", "Eviction policy",
                "Cache replacement policy when loading a missed expert into a full cache.",
                Group.MEMORY, "lfu", new String[]{"lfu", "lru"},
                Label.EXACT, ReadAt.OPEN, "Not measured on the phone yet", "adv_evict"));

        r.add(enumOpt("TF_VK_IO_MODE", "Flash read mode",
                "Use O_DIRECT (avoids page-cache thrash) or buffered pread for expert reads.",
                Group.MEMORY, "odirect", new String[]{"odirect", "pread"},
                Label.EXACT, ReadAt.OPEN, "Not measured on the phone yet", "adv_io_mode"));

        r.add(intOpt("TF_VK_IO_THREADS", "Flash read threads",
                "Worker threads reading missed experts from flash storage (1–16).",
                Group.MEMORY, "8", 1, 16,
                Label.EXACT, ReadAt.OPEN, "Not measured on the phone yet", "adv_io_threads"));

        r.add(intOpt("TF_VK_IO_CHUNKS", "Flash read chunks",
                "Parallel read chunks per expert transfer (1–8).",
                Group.MEMORY, "2", 1, 8,
                Label.EXACT, ReadAt.OPEN, "Not measured on the phone yet", "adv_io_chunks"));

        r.add(boolOpt("TF_VK_Q4", "4-bit dense body",
                "Use 4-bit quantized dense body weights (off falls back to 8-bit dense weights).",
                Group.MEMORY, "On (1)",
                Label.CHANGES_ANSWERS, ReadAt.OPEN, "P953 body stays (Matt Dec 24)", "adv_q4", false));

        r.add(boolOpt("TF_VK_Q4_LM", "4-bit output head",
                "Use 4-bit quantized LM output head weights (off uses 8-bit output head).",
                Group.MEMORY, "On (1, follows 4-bit body)",
                Label.CHANGES_ANSWERS, ReadAt.OPEN, "P953 body stays (Matt Dec 24)", "adv_q4_lm", false));

        // -------------------------------------------------------------------------
        // §3.5 Model and quality (all change answers)
        // -------------------------------------------------------------------------
        r.add(pathOpt("TF_VK_TERNARY_BODY", "Ternary body",
                "P953 ternary dense body pack from the model folder (body_ts.bin); header-checked before load.",
                Group.MODEL_QUALITY, "On when present (Twinplane & Sinkguard)", ".bin",
                Label.CHANGES_ANSWERS, ReadAt.OPEN, "Champion setup (on when file present)", "adv_ternary_body"));

        r.add(pathOpt("TF_VK_LORA", "Attention adapter",
                "Runtime attention LoRA adapter from the model folder; shape-checked and on by default when present.",
                Group.MODEL_QUALITY, "On when present (Twinplane: lora_tw_r1.safetensors; Sinkguard: lora_sg.safetensors)", ".safetensors",
                Label.CHANGES_ANSWERS, ReadAt.OPEN, "Champion setup (on when file present)", "adv_lora"));

        r.add(boolOpt("TF_VK_LORA_BF16", "Attention adapter BF16 weights",
                "Store runtime attention adapter weights in BF16 instead of FP32.",
                Group.MODEL_QUALITY, "Off (FP32)",
                Label.CHANGES_ANSWERS, ReadAt.OPEN, "Not measured on the phone yet", "adv_lora_bf16", false));

        r.add(pathOpt("TF_VK_ROUTER_OVERRIDE", "Router replacement",
                "Retrained router weights in the model folder (per-model routerFile such as router_sg.safetensors, or legacy router_override.safetensors).",
                Group.MODEL_QUALITY, "On when present for Sinkguard (router_sg.safetensors); legacy router_override.safetensors otherwise", ".safetensors",
                Label.CHANGES_ANSWERS, ReadAt.OPEN, "Sinkguard recipe (off on Twinplane unless router_override.safetensors is placed)", "adv_router_override"));

        r.add(boolOpt("TF_VK_HERETIC_EXPERTS_ONLY", "Heretic experts-only",
                "Zero the attention half of the Heretic edit because dense weights already carry it.",
                Group.MODEL_QUALITY, "On (1) with a pack",
                Label.CHANGES_ANSWERS, ReadAt.OPEN, "Shipping", "adv_heretic_experts_only", false));

        r.add(floatOpt("TF_VK_HERETIC_SCALE", "Heretic strength",
                "Scale factor applied to the Heretic refusal-removal edit (0.0–2.0).",
                Group.MODEL_QUALITY, "1.0", 0.0, 2.0,
                Label.CHANGES_ANSWERS, ReadAt.OPEN, "Not measured on the phone yet", "adv_heretic_scale"));

        r.add(intOpt("TF_VK_TOPK", "Active experts per token",
                "Number of routed experts evaluated per token (1–16; normally driven by Top-6).",
                Group.MODEL_QUALITY, "Via Top-6 setting (8 default)", 1, 16,
                Label.CHANGES_ANSWERS, ReadAt.OPEN, "Via Top-6 setting", "adv_topk"));

        r.add(intOpt("TF_VK_TOPK_NORM_K", "Expert weight normaliser",
                "Denominator top-K count for softmax router weight normalization (0 = renormalize to active K).",
                Group.MODEL_QUALITY, "Via Top-6 setting (0 / 8)", 0, 256,
                Label.CHANGES_ANSWERS, ReadAt.OPEN, "Via Top-6 setting", "adv_topk_norm_k"));

        r.add(intOpt("TF_VK_DRY_LAST_N", "DRY repeat window",
                "Lookback window in tokens for DRY repetition penalty when DRY is enabled.",
                Group.MODEL_QUALITY, "1024", 64, 8192,
                Label.CHANGES_ANSWERS, ReadAt.TURN, "Best Dell row used 4096 / allowed 2 (capture only)", "adv_dry_last_n"));

        r.add(floatOpt("TF_VK_DRY_BASE", "DRY exponential base",
                "Base exponent for DRY repetition penalty growth when DRY is enabled.",
                Group.MODEL_QUALITY, "1.75", 1.0, 4.0,
                Label.CHANGES_ANSWERS, ReadAt.TURN, "Best Dell row used 1.75 (capture only)", "adv_dry_base"));

        // -------------------------------------------------------------------------
        // §3.6 Heat and pacing
        // -------------------------------------------------------------------------
        r.add(floatOpt("TF_VK_PACE_TPS", "Fixed decode pace override (tok/s)",
                "Override engine decode speed cap directly in tokens/sec (0 = uncapped; normally set by Thermal speed limit).",
                Group.HEAT_PACING, "Off (follows Thermal speed limit)", 0.0, 60.0,
                Label.EXACT, ReadAt.TURN, "Pacing sweep owed (PRs 5/68 add ADPF & thermal pacing)", "adv_pace_tps"));

        // -------------------------------------------------------------------------
        // §3.7 Diagnostics (all off by default; each adds log output)
        // -------------------------------------------------------------------------
        r.add(boolOpt("TF_VK_CACHE_AUDIT", "Cache audit log",
                "Log expert cache hit, miss, overlap, and eviction audit lines after each turn.",
                Group.DIAGNOSTICS, "Off",
                Label.DIAGNOSTIC, ReadAt.OPEN, "Diagnostic only", "adv_cache_audit", true));

        r.add(boolOpt("TF_VK_GPU_PROF", "GPU kernel profiler",
                "Collect per-kernel Vulkan timestamp profiles during decode and prefill.",
                Group.DIAGNOSTICS, "Off",
                Label.DIAGNOSTIC, ReadAt.OPEN, "Diagnostic only", "adv_gpu_prof", true));

        r.add(boolOpt("TF_VK_STEP_TIMING", "Per-step timing log",
                "Print per-token step timing breakdown to the engine log.",
                Group.DIAGNOSTICS, "Off",
                Label.DIAGNOSTIC, ReadAt.OPEN, "Diagnostic only", "adv_step_timing", true));

        r.add(boolOpt("TF_VK_PROFILE", "Full engine profiler",
                "Print detailed stage timings for prefill, PLE loading, and decode.",
                Group.DIAGNOSTICS, "Off",
                Label.DIAGNOSTIC, ReadAt.OPEN, "Diagnostic only", "adv_profile", true));

        r.add(boolOpt("TF_VK_LOGITS_SHA", "Logits SHA-256 hash",
                "Print SHA-256 hashes of prompt-end and decode logits for bit-exact A/B checks.",
                Group.DIAGNOSTICS, "Off",
                Label.DIAGNOSTIC, ReadAt.TURN, "Diagnostic only", "adv_logits_sha", true));

        r.add(boolOpt("TF_VK_PRINT_IDS", "Print token IDs",
                "Print encoded prompt and generated token IDs to the engine log.",
                Group.DIAGNOSTICS, "Off",
                Label.DIAGNOSTIC, ReadAt.TURN, "Diagnostic only", "adv_print_ids", true));

        r.add(intOpt("TF_VK_TS_CHECK", "Ternary expert check",
                "Verify N ternary expert and LoRA GPU outputs against CPU reference at open (0 = off).",
                Group.DIAGNOSTICS, "Off (0)", 0, 100,
                Label.DIAGNOSTIC, ReadAt.OPEN, "Diagnostic only", "adv_ts_check"));

        r.add(intOpt("TF_VK_TS_BODY_CHECK", "Ternary body check",
                "Verify N ternary body GPU projections against CPU reference at open (0 = off).",
                Group.DIAGNOSTICS, "Off (0)", 0, 100,
                Label.DIAGNOSTIC, ReadAt.OPEN, "Diagnostic only", "adv_ts_body_check"));

        r.add(stringOpt("TF_VK_BATCH_SELFTEST", "Batch kernel self-test",
                "Run batched-vs-M2 GPU kernel self-tests at engine open (blank = off, or 1 / all / pair names).",
                Group.DIAGNOSTICS, "Off", "1, all, or pair names",
                Label.DIAGNOSTIC, ReadAt.OPEN, "Diagnostic only", "adv_batch_selftest"));

        r.add(stringOpt("TF_VK_GDN_SELFTEST", "DeltaNet kernel self-test",
                "Run DeltaNet recurrence GPU kernel self-tests at engine open (blank = off, or 1 / all).",
                Group.DIAGNOSTICS, "Off", "1 or all",
                Label.DIAGNOSTIC, ReadAt.OPEN, "Diagnostic only", "adv_gdn_selftest"));

        r.add(boolOpt("TF_VK_CHAIN_PROBE", "Chain layer probe",
                "Log why each layer broke or continued command-buffer chaining.",
                Group.DIAGNOSTICS, "Off",
                Label.DIAGNOSTIC, ReadAt.TURN, "Diagnostic only", "adv_chain_probe", true));

        r.add(traceOpt("TF_VK_ROUTE_TRACE", "Router trace dump",
                "Append per-layer router logits to route_trace.bin in the app files folder.",
                Group.DIAGNOSTICS, "Off", "route_trace.bin",
                Label.DIAGNOSTIC, ReadAt.OPEN, "Diagnostic only (writes app files folder)", "adv_route_trace"));

        r.add(boolOpt("TF_VK_DISABLE_PREFIX_REUSE", "Disable KV prefix reuse",
                "Force full prompt re-reading on every turn instead of reusing the matching KV prefix.",
                Group.DIAGNOSTICS, "Off",
                Label.DIAGNOSTIC, ReadAt.TURN, "Diagnostic only", "adv_disable_prefix_reuse", true));

        // -------------------------------------------------------------------------
        // §3.8 Developer tuning (collapsed by default)
        // -------------------------------------------------------------------------
        r.add(boolOpt("TF_VK_A23_PIPE", "Pipeline A2/A3 stripes",
                "Overlap NPU A2 and GPU A3 in 128-token stripes during NPU prefill.",
                Group.DEVELOPER_TUNING, "On (1)",
                Label.EXACT, ReadAt.TURN, "Exact (bit-identical)", "adv_a23_pipe", false));

        r.add(boolOpt("TF_VK_A45_PIPE", "Pipeline A4/A5 stripes",
                "Overlap NPU A4 and GPU A5 in 128-token stripes during NPU prefill.",
                Group.DEVELOPER_TUNING, "On (1)",
                Label.EXACT, ReadAt.TURN, "Exact (bit-identical)", "adv_a45_pipe", false));

        r.add(intOpt("TF_VK_OVERLAP_BATCHES", "Prefill overlap batches",
                "Number of sub-batches overlapped during chunked MoE prefill (2–16).",
                Group.DEVELOPER_TUNING, "4", 2, 16,
                Label.EXACT, ReadAt.TURN, "Exact", "adv_overlap_batches"));

        r.add(intOpt("TF_VK_CK_SUBMIT_UNITS", "Chunk submit units",
                "Token-pair units per GPU submit in chunked prefill MoE stage (1–512).",
                Group.DEVELOPER_TUNING, "64", 1, 512,
                Label.EXACT, ReadAt.TURN, "Exact", "adv_ck_submit_units"));

        r.add(boolOpt("TF_VK_PLE_ODIRECT", "PLE O_DIRECT reads",
                "Use O_DIRECT when loading per-layer embedding rows during chunked prefill.",
                Group.DEVELOPER_TUNING, "On (1)",
                Label.EXACT, ReadAt.TURN, "Exact", "adv_ple_odirect", false));

        r.add(intOpt("TF_VK_PLE_THREADS", "PLE reader threads",
                "Parallel threads loading per-layer embedding rows during chunked prefill (1–32).",
                Group.DEVELOPER_TUNING, "16", 1, 32,
                Label.EXACT, ReadAt.TURN, "Exact", "adv_ple_threads"));

        r.add(intOpt("TF_VK_SPIN_US", "Fence busy-spin (us)",
                "Microseconds to busy-spin before blocking on Vulkan fences (0 = kernel wait).",
                Group.DEVELOPER_TUNING, "0 (kernel wait)", 0, 5000,
                Label.EXACT, ReadAt.OPEN, "0 measured -3.3 ms/step faster on Adreno 840", "adv_spin_us"));

        r.add(intOpt("TF_VK_PIPE_THREADS", "Pipeline compile threads",
                "Parallel threads compiling Vulkan compute shaders at cold start (1–8).",
                Group.DEVELOPER_TUNING, "Auto", 1, 8,
                Label.EXACT, ReadAt.OPEN, "Exact", "adv_pipe_threads"));

        r.add(intOpt("TF_VK_AUTO_FLUSH", "Auto-flush dispatch limit",
                "Submit and wait after this many GPU dispatches to avoid Adreno watchdog timeouts (0 = off).",
                Group.DEVELOPER_TUNING, "1024", 0, 8192,
                Label.EXACT, ReadAt.OPEN, "Exact", "adv_auto_flush"));

        ROWS = Collections.unmodifiableList(r);

        Map<String, Option> byEnv = new LinkedHashMap<>();
        for (Option opt : ROWS) {
            if (byEnv.put(opt.env, opt) != null) {
                throw new IllegalStateException("Duplicate AdvancedOptions env: " + opt.env);
            }
        }
        BY_ENV = Collections.unmodifiableMap(byEnv);

        // -------------------------------------------------------------------------
        // §3.8 INTERNAL_ONLY (with reasons; not shown in UI)
        // -------------------------------------------------------------------------
        Map<String, String> internal = new LinkedHashMap<>();
        internal.put("TF_VK_TEACHER_IDS", "Teacher capture");
        internal.put("TF_VK_TEACHER_LOGITS_OUT", "Teacher capture");
        internal.put("TF_VK_TEST_HMX_FAIL", "Test hook for NPU fallback");
        internal.put("TF_VK_HMX_AUDIT", "Test hook for NPU audit");
        internal.put("TF_VK_HMX_AUDIT_MAX", "Test hook for NPU audit");
        internal.put("TF_VK_HMX_CPU_REF", "Test hook for NPU CPU reference");
        internal.put("TF_VK_HMX_CPU_LAYERS", "Test hook for NPU CPU reference");
        internal.put("TF_VK_HMX_MAX_M", "Test hook for NPU tile cap");
        internal.put("TF_VK_DEV_IDX", "Device index");
        internal.put("TF_VK_PIPELINE_CACHE", "App-managed pipeline cache");
        internal.put("TF_VK_PIPELINE_CACHE_DIR", "App-managed pipeline cache directory");
        internal.put("TF_VK_TS_PACK", "App-managed model pack path");
        internal.put("TF_VK_HEAT_FILE", "App-managed expert heat file path");
        internal.put("TF_VK_HERETIC_EDIT", "App-managed Heretic pack path");
        internal.put("TF_VK_MAX_CTX", "Owned by existing Settings (Context window)");
        internal.put("TF_VK_CHAT_MAX_TOKENS", "Owned by app reply token budget");
        internal.put("TF_VK_REASONING_EFFORT", "Owned by existing Settings (Thinking effort)");
        internal.put("TF_VK_DRY_MULT", "Owned by existing Settings (DRY strength)");
        internal.put("TF_VK_DRY_ALLOWED", "Owned by existing Settings (DRY allowed length)");
        internal.put("TF_VK_PIN_PCT", "Owned by existing Settings (Pin most-used experts)");
        internal.put("TF_VK_CACHE_MB", "Owned by existing Settings (Model memory)");
        internal.put("TF_VK_MTP", "Owned by existing Settings (Guess ahead draft head)");
        internal.put("TF_VK_EXP_Q2", "Owned by existing Settings (Answer quality)");
        internal.put("TF_VK_EXP_Q3", "Legacy 3-bit expert switch (unused in app)");
        internal.put("TF_VK_EXP_BITS", "Owned by existing Settings (Answer quality)");
        internal.put("TF_VK_Q2_PACK", "Owned by existing Settings (2-bit faster loading pack)");
        internal.put("TF_VK_SPEC_TOPK", "NVFP4-only staged loads, off with ternary packs");
        internal.put("TF_VK_SPEC_MAX", "NVFP4-only staged loads, off with ternary packs");
        internal.put("TF_VK_SPEC_MARGIN", "NVFP4-only staged loads, off with ternary packs");
        internal.put("TF_VK_MTP_VOCAB", "NVFP4-only staged loads / MTP vocab cap");
        internal.put("TF_VK_GPU_INT8_V2", "Legacy alias for TF_VK_PREFILL_MOE_IDOT");
        internal.put("TF_VK_APP_LOAD_SIG", "App-managed OPEN-time advanced settings reload signature");
        internal.put("TF_VK_APP_STATE_SIG", "App-managed CHANGES_ANSWERS signature for saved readings");
        internal.put("TF_VK_KERNEL_PROF", "Per-kernel GPU timestamp profiler for CLI benchmarks");
        internal.put("TF_VK_P953_LEGACY", "A/B switch forcing legacy P953 decode kernels and scheduling");
        internal.put("TF_VK_P953_GEMV_V2", "Per-item A/B switch for P953 dense GEMV (0=v1 4r, 1=v2 4r low-VGPR, 2=v2 8r, 3=v3 8r 4r/hw fp32)");
        internal.put("TF_VK_P953_SN_V2", "Per-item A/B switch for P953 small-N hc_down GEMV (0=v1 1r, 1=v2 1r 256-WG, 2=v2 2r 128-WG, 3=v3 4r 64-WG fp32)");
        internal.put("TF_VK_P953_V3", "Opt-in bit-exact P953 v3 kernel bundle (4r/hw 8r/WG fp32 GEMV, 4r/WG fp32 hc_down, compact fp32 hc_up)");
        internal.put("TF_VK_P953_FUSE_HC_UP", "Per-item A/B switch for 256-WG DRAM-hidden fused B=256 FWHT in hc_up_mix_p953_m2_v2");
        internal.put("TF_VK_P953_FUSE_MLP_ROT", "Per-item A/B switch for overlapped B=128 + B=2048 + LoRA A MLP pre-rotation behind router_logits");
        internal.put("TF_VK_P953_FUSE_V2", "Opt-in bit-exact dispatch/barrier fusion bundle for P953 ternary body (hc_up_rot, moe_rot_sc_dn, combine_wbnorm, sh_down_rot512, dual_router, sn_inj)");
        internal.put("TF_VK_P953_SH_V2", "Per-item A/B switch for v2 shared_expert gate/up and 8r sh_down kernels");
        internal.put("TF_VK_P953_ROT2048_V2", "Per-item A/B switch for fused 256-thread B=2048 FWHT rotation kernel");
        internal.put("TF_VK_P953_LORA_OVL", "Per-item A/B switch for overlapping LoRA A with heavy P953 dense GEMVs");
        internal.put("TF_VK_P953_ESC4", "Opt-in bit-exact 4-bit + sparse escape P953 dense repack (<4.94 bpw)");
        internal.put("TF_VK_P953_DEEP_CHAIN", "Opt-in deeper zero-miss multi-layer GPU chaining (up to 38 slots, default 12)");
        internal.put("TF_VK_P953_SN64_MB", "Per-item A/B switch for PR 82 exact 64-lane batched small-N P953 prefill (0=raw, 2=r2)");
        INTERNAL_ONLY = Collections.unmodifiableMap(internal);
    }

    /** Returns all registry rows belonging to {@code group}, in registration order. */
    static List<Option> rowsInGroup(Group group) {
        List<Option> out = new ArrayList<>();
        for (Option o : ROWS) {
            if (o.group == group) out.add(o);
        }
        return out;
    }

    /** Reads all stored advanced option values from SharedPreferences into a plain map. */
    static Map<String, String> readOverrides(SharedPreferences prefs) {
        Map<String, String> out = new LinkedHashMap<>();
        if (prefs == null) return out;
        for (Option o : ROWS) {
            String v = prefs.getString(o.key, ENGINE_DEFAULT);
            if (v != null && o.isModified(v)) {
                out.put(o.env, v);
            }
        }
        return out;
    }

    static String readExtraFlags(SharedPreferences prefs) {
        return prefs == null ? "" : prefs.getString(PREF_EXTRA_FLAGS, "");
    }

    /** Removes every advanced preference key (all rows + extra flags) to restore defaults. */
    static void resetAll(SharedPreferences prefs) {
        if (prefs == null) return;
        SharedPreferences.Editor ed = prefs.edit();
        for (Option o : ROWS) {
            ed.remove(o.key);
        }
        ed.remove(PREF_EXTRA_FLAGS);
        ed.apply();
    }

    /** Writes validated row values and extra flags into SharedPreferences. */
    static void saveAll(SharedPreferences prefs, Map<String, String> valuesByEnv, String extraFlagsRaw) {
        if (prefs == null) return;
        SharedPreferences.Editor ed = prefs.edit();
        for (Option o : ROWS) {
            String v = valuesByEnv == null ? ENGINE_DEFAULT : valuesByEnv.get(o.env);
            if (v == null || !o.isModified(v)) {
                ed.remove(o.key);
            } else {
                ed.putString(o.key, v);
            }
        }
        String extra = extraFlagsRaw == null ? "" : extraFlagsRaw.trim();
        if (extra.isEmpty()) ed.remove(PREF_EXTRA_FLAGS);
        else ed.putString(PREF_EXTRA_FLAGS, extra);
        ed.apply();
    }

    /** Validates a single row's candidate value. Returns null if valid, or a user-facing error message. */
    static String validateValue(Option opt, String raw) {
        if (opt == null) return "Unknown option";
        if (raw == null || raw.equals(opt.defaultValue)) return null;
        String v = raw.trim();
        if (v.isEmpty()) return null;
        switch (opt.kind) {
            case BOOL:
            case TRACE_FILE:
                if ("0".equals(v) || "1".equals(v)) return null;
                return opt.title + " must be Default, On (1), or Off (0)";
            case ENUM:
                for (String c : opt.enumValues) {
                    if (c.equals(v)) return null;
                }
                return opt.title + " must be one of " + opt.enumValues;
            case INT:
                try {
                    int n = Integer.parseInt(v);
                    if (n < (int) opt.minNum || n > (int) opt.maxNum) {
                        return opt.title + " must be between " + (int) opt.minNum + " and " + (int) opt.maxNum;
                    }
                    return null;
                } catch (NumberFormatException e) {
                    return opt.title + " must be a whole number (" + (int) opt.minNum + "–" + (int) opt.maxNum + ")";
                }
            case FLOAT:
                try {
                    double d = Double.parseDouble(v.replace(',', '.'));
                    if (!Double.isFinite(d) || d < opt.minNum || d > opt.maxNum) {
                        return String.format(Locale.US, "%s must be between %.2f and %.2f", opt.title, opt.minNum, opt.maxNum);
                    }
                    return null;
                } catch (NumberFormatException e) {
                    return String.format(Locale.US, "%s must be a number (%.2f–%.2f)", opt.title, opt.minNum, opt.maxNum);
                }
            case PATH_FROM_MODEL_FOLDER:
                if (OFF_SENTINEL.equals(v)) return null;
                try {
                    ModelDownloader.validateRelativePath(v);
                    return null;
                } catch (IOException e) {
                    return opt.title + ": invalid relative file name";
                }
            case STRING:
                if (v.length() > 256 || v.indexOf('\n') >= 0 || v.indexOf('\r') >= 0) {
                    return opt.title + " must be a single line (max 256 chars)";
                }
                return null;
            default:
                return null;
        }
    }

    /**
     * Keys owned by existing Settings tabs or managed internally by the app (paths, memory math,
     * reply budget, reload/state signatures). Passing these in Extra engine flags can fight a
     * Settings value or bypass cache/window memory math, so {@link #parseExtraFlags} warns on them.
     */
    static final Set<String> APP_OWNED_ENVS = Collections.unmodifiableSet(new LinkedHashSet<>(Arrays.asList(
            "TF_VK_TS_PACK",
            "TF_VK_HEAT_FILE",
            "TF_VK_HERETIC_EDIT",
            "TF_VK_PIPELINE_CACHE",
            "TF_VK_PIPELINE_CACHE_DIR",
            "TF_VK_MAX_CTX",
            "TF_VK_CHAT_MAX_TOKENS",
            "TF_VK_REASONING_EFFORT",
            "TF_VK_DRY_MULT",
            "TF_VK_DRY_ALLOWED",
            "TF_VK_PIN_PCT",
            "TF_VK_CACHE_MB",
            "TF_VK_MTP",
            "TF_VK_EXP_Q2",
            "TF_VK_EXP_Q3",
            "TF_VK_EXP_BITS",
            "TF_VK_Q2_PACK",
            "TF_VK_APP_LOAD_SIG",
            "TF_VK_APP_STATE_SIG"
    )));

    static final class ExtraFlagsParse {
        /** Map from validated TF_VK_* key to value (null value means explicitly unset via "KEY="). */
        final Map<String, String> entries;
        final List<String> errors;
        /** Non-fatal warnings (e.g. keys already owned by existing Settings or managed by the app). */
        final List<String> warnings;

        ExtraFlagsParse(Map<String, String> entries, List<String> errors) {
            this(entries, errors, Collections.emptyList());
        }

        ExtraFlagsParse(Map<String, String> entries, List<String> errors, List<String> warnings) {
            this.entries = Collections.unmodifiableMap(entries);
            this.errors = Collections.unmodifiableList(errors);
            this.warnings = Collections.unmodifiableList(warnings);
        }

        boolean hasErrors() { return !errors.isEmpty(); }
        boolean hasWarnings() { return !warnings.isEmpty(); }
    }

    /**
     * Parses the free-text Extra engine flags box (one {@code ENV=value} per line; blank lines and
     * {@code #} comments ignored). Accepts ONLY keys matching {@code TF_VK_[A-Z0-9_]+}.
     * {@code TF_VK_FOO=} (empty value) unsets the variable.
     * Emits a warning for any key in {@link #APP_OWNED_ENVS} so an extra flag cannot silently
     * fight an existing Settings value or bypass the app's cache/window memory math.
     */
    static ExtraFlagsParse parseExtraFlags(String raw) {
        Map<String, String> entries = new LinkedHashMap<>();
        List<String> errors = new ArrayList<>();
        List<String> warnings = new ArrayList<>();
        Set<String> warnedKeys = new LinkedHashSet<>();
        if (raw == null || raw.trim().isEmpty()) {
            return new ExtraFlagsParse(entries, errors, warnings);
        }
        String[] lines = raw.replace("\r\n", "\n").replace('\r', '\n').split("\n");
        for (int i = 0; i < lines.length; i++) {
            String line = lines[i].trim();
            if (line.isEmpty() || line.startsWith("#")) continue;
            int eq = line.indexOf('=');
            if (eq <= 0) {
                errors.add("Line " + (i + 1) + ": expected TF_VK_NAME=value");
                continue;
            }
            String key = line.substring(0, eq).trim();
            String val = line.substring(eq + 1).trim();
            if (!EXTRA_KEY_PATTERN.matcher(key).matches()) {
                errors.add("Line " + (i + 1) + ": key '" + key + "' must match TF_VK_[A-Z0-9_]+");
                continue;
            }
            if (APP_OWNED_ENVS.contains(key) && warnedKeys.add(key)) {
                String owner = INTERNAL_ONLY.get(key);
                if (owner == null || owner.isEmpty()) owner = "Owned by existing Settings";
                warnings.add(key + ": " + owner + " (fights app Settings; may bypass cache/window memory math)");
            }
            entries.put(key, val.isEmpty() ? null : val);
        }
        return new ExtraFlagsParse(entries, errors, warnings);
    }

    /**
     * Resolves what environment mutations to apply AFTER {@link EngineSetup#apply}'s baseline logic.
     *
     * Rules:
     *  - Keys touched (set or unset) earlier in {@link EngineSetup#apply} (or {@link #BASELINE_MANAGED_ENVS}
     *    when no dynamic baseline set is supplied) are never cleared when a row is at default or when a
     *    previous turn's extra flag is removed.
     *  - Non-baseline registry rows at default are unset (so reverting a row from On back to Default
     *    clears its value from the process environment cleanly).
     *  - Modified rows set or unset their env var.
     *  - Extra flags apply last and can set or unset any valid {@code TF_VK_*} key.
     */
    static final class Plan {
        /** Env vars to set (non-null value) or unset (null value), in application order. */
        final Map<String, String> mutations;
        /** Modified rows + extra flags formatted for logging / copying (key -> display value or "<unset>"). */
        final Map<String, String> activeOverrides;
        /** Deterministic hash of all applied OPEN-time advanced settings (empty when none modified). */
        final String openLoadSigHash;
        /** Deterministic hash of all applied CHANGES_ANSWERS settings + extra flags (empty when none modified). */
        final String answerChangeHash;
        /** Validated extra-flag keys applied in this plan (tracked for next-turn cleanup). */
        final Set<String> extraKeys;
        /** Warnings emitted by {@link #parseExtraFlags} for app-owned keys. */
        final List<String> extraWarnings;

        Plan(Map<String, String> mutations, Map<String, String> activeOverrides,
             String openLoadSigHash, String answerChangeHash,
             Set<String> extraKeys, List<String> extraWarnings) {
            this.mutations = Collections.unmodifiableMap(mutations);
            this.activeOverrides = Collections.unmodifiableMap(activeOverrides);
            this.openLoadSigHash = openLoadSigHash;
            this.answerChangeHash = answerChangeHash;
            this.extraKeys = Collections.unmodifiableSet(new LinkedHashSet<>(extraKeys));
            this.extraWarnings = Collections.unmodifiableList(new ArrayList<>(extraWarnings));
        }
    }

    /** Env vars already managed (set or unset) by EngineSetup's baseline apply() logic. */
    static final Set<String> BASELINE_MANAGED_ENVS = Collections.unmodifiableSet(new LinkedHashSet<>(Arrays.asList(
            "TF_VK_PREFILL_CHUNK",
            "TF_VK_PREFILL_MOE_MB",
            "TF_VK_PREFILL_MB",
            "TF_VK_GDN_CHUNK",
            "TF_VK_PF_AUTO",
            "TF_VK_HERETIC_EXPERTS_ONLY",
            "TF_VK_CACHE_SAFE_CLAMP",
            "TF_VK_CACHE_RESERVE_MB",
            "TF_VK_TERNARY_BODY",
            "TF_VK_LORA",
            "TF_VK_ROUTER_OVERRIDE",
            "TF_VK_HMX_PREFILL",
            "TF_VK_TOPK",
            "TF_VK_TOPK_NORM_K",
            "TF_VK_DRY_BASE",
            "TF_VK_DRY_LAST_N"
    )));

    /** Pure-Java planner: builds the env mutation plan and reload/state hashes without Android dependencies. */
    static Plan buildPlan(Map<String, String> overridesByEnv, String extraFlagsRaw,
                          File modelDir, File filesDir, Set<String> previousExtraKeys) {
        return buildPlan(overridesByEnv, extraFlagsRaw, modelDir, filesDir, previousExtraKeys, null);
    }

    /**
     * Pure-Java planner accepting {@code baselineTouchedKeys}: every env var that {@link EngineSetup#apply}
     * set or unset earlier in the same call. Keys in that set are never cleared when a previous extra flag
     * is removed or a registry row is at default, preventing an extra-flag deletion from wiping app-owned
     * values like {@code TF_VK_TS_PACK}, {@code TF_VK_MAX_CTX}, or {@code TF_VK_CACHE_MB}.
     */
    static Plan buildPlan(Map<String, String> overridesByEnv, String extraFlagsRaw,
                          File modelDir, File filesDir, Set<String> previousExtraKeys,
                          Set<String> baselineTouchedKeys) {
        Map<String, String> mutations = new LinkedHashMap<>();
        Map<String, String> active = new LinkedHashMap<>();
        Map<String, String> openHashInputs = new LinkedHashMap<>();
        Map<String, String> answerHashInputs = new LinkedHashMap<>();
        Set<String> protectedKeys = baselineTouchedKeys != null ? baselineTouchedKeys : BASELINE_MANAGED_ENVS;

        // Clear any extra flag key set in a previous turn that was NOT set/unset by EngineSetup's baseline pass
        if (previousExtraKeys != null) {
            for (String prev : previousExtraKeys) {
                if (prev != null && !protectedKeys.contains(prev)) {
                    mutations.put(prev, null);
                }
            }
        }

        for (Option opt : ROWS) {
            String raw = overridesByEnv == null ? null : overridesByEnv.get(opt.env);
            if (raw == null || !opt.isModified(raw) || validateValue(opt, raw) != null) {
                // Row is at default: preserve baseline-managed vars, unset non-baseline vars cleanly
                if (!protectedKeys.contains(opt.env)) {
                    mutations.put(opt.env, null);
                }
                continue;
            }
            String v = raw.trim();
            String resolvedVal;
            if (opt.kind == Kind.PATH_FROM_MODEL_FOLDER) {
                if (OFF_SENTINEL.equals(v)) {
                    resolvedVal = null;
                } else {
                    resolvedVal = modelDir != null ? new File(modelDir, v).getAbsolutePath() : v;
                }
            } else if (opt.kind == Kind.TRACE_FILE) {
                if ("1".equals(v)) {
                    String fname = opt.fileHint.isEmpty() ? (opt.env.toLowerCase(Locale.ROOT) + ".bin") : opt.fileHint;
                    resolvedVal = filesDir != null ? new File(filesDir, fname).getAbsolutePath() : fname;
                } else {
                    resolvedVal = null;
                }
            } else if (opt.kind == Kind.BOOL && opt.unsetWhenZero && "0".equals(v)) {
                resolvedVal = null;
            } else if (opt.kind == Kind.FLOAT) {
                resolvedVal = v.replace(',', '.');
            } else {
                resolvedVal = v;
            }

            mutations.put(opt.env, resolvedVal);
            String sigToken = resolvedVal == null ? "__UNSET__" : resolvedVal;
            active.put(opt.env, resolvedVal == null ? "" : resolvedVal);
            if (opt.readAt == ReadAt.OPEN) {
                openHashInputs.put(opt.env, sigToken);
            }
            if (opt.label == Label.CHANGES_ANSWERS) {
                answerHashInputs.put(opt.env, sigToken);
            }
        }

        // Extra engine flags apply last (unchecked -> conservatively fold into BOTH open load sig and answer-change sig)
        ExtraFlagsParse extra = parseExtraFlags(extraFlagsRaw);
        for (Map.Entry<String, String> e : extra.entries.entrySet()) {
            String k = e.getKey();
            String v = e.getValue();
            mutations.put(k, v);
            String sigToken = v == null ? "__UNSET__" : v;
            active.put(k, v == null ? "" : v);
            Option known = BY_ENV.get(k);
            if (known == null || known.readAt == ReadAt.OPEN) {
                openHashInputs.put(k, sigToken);
            }
            if (known == null || known.label == Label.CHANGES_ANSWERS) {
                answerHashInputs.put(k, sigToken);
            }
        }

        String openHash = openHashInputs.isEmpty() ? "" : sha256Hex16(openHashInputs);
        String ansHash = answerHashInputs.isEmpty() ? "" : sha256Hex16(answerHashInputs);
        return new Plan(mutations, active, openHash, ansHash, extra.entries.keySet(), extra.warnings);
    }

    /** Formats all non-default advanced rows and extra flags as {@code ENV=value} lines for Copy & Diagnostics. */
    static String formatNonDefaultLines(SharedPreferences prefs, File modelDir, File filesDir) {
        return formatNonDefaultLines(readOverrides(prefs), readExtraFlags(prefs), modelDir, filesDir);
    }

    static String formatNonDefaultLines(Map<String, String> overridesByEnv, String extraFlagsRaw,
                                        File modelDir, File filesDir) {
        Plan plan = buildPlan(overridesByEnv, extraFlagsRaw, modelDir, filesDir, null);
        if (plan.activeOverrides.isEmpty()) return "";
        StringBuilder sb = new StringBuilder();
        for (Map.Entry<String, String> e : plan.activeOverrides.entrySet()) {
            if (sb.length() > 0) sb.append('\n');
            sb.append(e.getKey()).append('=').append(e.getValue());
        }
        return sb.toString();
    }

    /** Computes the 16-hex-char hash of all modified CHANGES_ANSWERS rows (empty string when all are at default). */
    static String answerChangeHash(SharedPreferences prefs, File modelDir, File filesDir) {
        return buildPlan(readOverrides(prefs), readExtraFlags(prefs), modelDir, filesDir, null).answerChangeHash;
    }

    /** Computes the 16-hex-char hash of all modified OPEN-time rows (empty string when all are at default). */
    static String openLoadSigHash(SharedPreferences prefs, File modelDir, File filesDir) {
        return buildPlan(readOverrides(prefs), readExtraFlags(prefs), modelDir, filesDir, null).openLoadSigHash;
    }

    /**
     * Folds the answer-changing hash into a model pack hash for saved-reading keying ({@link StateStore}).
     * When all answer-changing advanced settings are at default, returns {@code basePackHash} unchanged
     * so existing saved readings stay valid.
     */
    static String foldAnswerHashIntoPackHash(String basePackHash, String answerChangeHash) {
        String base = basePackHash == null ? "" : basePackHash;
        if (base.isEmpty() || answerChangeHash == null || answerChangeHash.isEmpty()) {
            return base;
        }
        String suffix = answerChangeHash.length() > 8 ? answerChangeHash.substring(0, 8) : answerChangeHash;
        return base + "-a" + suffix;
    }

    /** Lists candidate files in {@code modelDir} matching {@code suffix} (e.g. ".safetensors", ".bin"). */
    static List<String> listModelFolderFiles(File modelDir, String suffix) {
        List<String> out = new ArrayList<>();
        if (modelDir == null || !modelDir.isDirectory()) return out;
        File[] kids = modelDir.listFiles();
        if (kids == null) return out;
        String suf = suffix == null ? "" : suffix.toLowerCase(Locale.ROOT);
        for (File f : kids) {
            if (!f.isFile() || f.length() <= 0L) continue;
            String name = f.getName();
            if (suf.isEmpty() || name.toLowerCase(Locale.ROOT).endsWith(suf)) {
                out.add(name);
            }
        }
        Collections.sort(out);
        return out;
    }

    /**
     * Parses per-row help entries from the {@code ## Advanced settings} section of {@code res/raw/help.md}.
     * Each entry is anchored by {@code <!-- adv: <helpAnchor> -->} followed by a markdown bullet line.
     */
    static Map<String, String> parseHelpEntries(String helpMarkdown) {
        Map<String, String> out = new LinkedHashMap<>();
        if (helpMarkdown == null || helpMarkdown.isEmpty()) return out;
        String norm = helpMarkdown.replace("\r\n", "\n").replace('\r', '\n');
        int secIdx = norm.indexOf("## Advanced settings");
        if (secIdx < 0) return out;
        int nextSec = norm.indexOf("\n## ", secIdx + 20);
        String section = nextSec >= 0 ? norm.substring(secIdx, nextSec) : norm.substring(secIdx);
        Pattern anchorPat = Pattern.compile("^<!--\\s*adv:\\s*([a-z0-9_]+)\\s*-->$");
        String[] lines = section.split("\n");
        String pendingAnchor = null;
        for (String rawLine : lines) {
            String line = rawLine.trim();
            if (line.isEmpty()) continue;
            Matcher m = anchorPat.matcher(line);
            if (m.matches()) {
                pendingAnchor = m.group(1);
                continue;
            }
            if (pendingAnchor != null) {
                String clean = line.startsWith("- ") ? line.substring(2).trim() : line;
                out.put(pendingAnchor, clean);
                pendingAnchor = null;
            }
        }
        return out;
    }

    private static String sha256Hex16(Map<String, String> orderedKv) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            List<String> keys = new ArrayList<>(orderedKv.keySet());
            Collections.sort(keys);
            for (String k : keys) {
                md.update(k.getBytes(StandardCharsets.UTF_8));
                md.update((byte) '=');
                String v = orderedKv.get(k);
                if (v != null) md.update(v.getBytes(StandardCharsets.UTF_8));
                md.update((byte) 0);
            }
            return ModelCheck.hex(md.digest()).substring(0, 16);
        } catch (Exception e) {
            return Integer.toHexString(orderedKv.hashCode());
        }
    }
}
