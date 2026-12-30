package com.thinkoff.tensorfold;

import android.app.Activity;
import android.app.Dialog;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.SharedPreferences;
import android.content.pm.ApplicationInfo;
import android.content.res.ColorStateList;
import android.graphics.Typeface;
import android.os.Handler;
import android.os.Looper;
import android.text.Editable;
import android.text.InputFilter;
import android.text.InputType;
import android.text.TextWatcher;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.TextView;
import android.widget.Toast;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ExecutorService;

/**
 * Full-screen true-black Phosphor OLED Settings split into 5 crisp tabs:
 *   Engine | Voice | Privacy | Server | Advanced
 * with a sticky smoked-glass bottom "Cancel / Save changes" bar so CANCEL never clips.
 * Preserves every main tritspeed setting (expert precision, prompt device, per-model cache MB,
 * Cool mode & pace, draft head, context window, DRY, Heretic, Top-6, offline voice picker & Test voice,
 * Web lookups + strict mode, Local Library FTS5, Remembered documents, Server mode, Connected apps)
 * and renders the Advanced tab directly from {@link AdvancedOptions}.
 */
final class SettingsSheet {
    interface Host {
        EngineCaps currentCaps();
        ModelCatalog.ModelEntry activeModelEntry();
        String activeModelDisplayName();
        String activeModelShortName();
        String defaultSystemInstruction();
        boolean shortSpokenAnswers();
        SpeechLoop voiceLoop();
        ExecutorService libraryWorker();
        void onCopyDiagnostics();
        void onOpenModels();
        void onOpenModelCheck();
        void onRunDriverTest();
        void onBuildDraftHead();
        void onAddLibraryFolder();
        void onReindexLibrary();
        void onForgetSavedDocuments(Runnable onDone);
        void onOpenConnectedApps();
        void onOpenServerInfo();
        void onOpenHelp();
        void onOpenAbout();
        void onShareEngineLog();
        void onSettingsSaved(SaveResult result);
    }

    static final class SaveResult {
        final boolean fastMode;
        final boolean ternaryModel;
        final int chosenExpBits;
        final int chosenMaxCtx;
        final int prevMaxCtx;
        final int newStateCapMb;
        final int prevStateCapMb;
        final boolean chatChanged;
        final boolean engineEnvChanged;
        final boolean advOpenChanged;
        final boolean advAnswerChanged;
        final boolean serverToggledOn;
        final boolean packChanged;
        final boolean packEnabled;
        final String modelDir;

        SaveResult(boolean fastMode, boolean ternaryModel, int chosenExpBits, int chosenMaxCtx, int prevMaxCtx,
                   int newStateCapMb, int prevStateCapMb, boolean chatChanged, boolean engineEnvChanged,
                   boolean advOpenChanged, boolean advAnswerChanged,
                   boolean serverToggledOn, boolean packChanged, boolean packEnabled, String modelDir) {
            this.fastMode = fastMode;
            this.ternaryModel = ternaryModel;
            this.chosenExpBits = chosenExpBits;
            this.chosenMaxCtx = chosenMaxCtx;
            this.prevMaxCtx = prevMaxCtx;
            this.newStateCapMb = newStateCapMb;
            this.prevStateCapMb = prevStateCapMb;
            this.chatChanged = chatChanged;
            this.engineEnvChanged = engineEnvChanged;
            this.advOpenChanged = advOpenChanged;
            this.advAnswerChanged = advAnswerChanged;
            this.serverToggledOn = serverToggledOn;
            this.packChanged = packChanged;
            this.packEnabled = packEnabled;
            this.modelDir = modelDir;
        }
    }

    private final Activity activity;
    private final Host host;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private Dialog dialog;
    private boolean dismissed;

    SettingsSheet(Activity activity, Host host) {
        this.activity = activity;
        this.host = host;
    }

    void show() {
        show(0);
    }

    void show(int initialTab) {
        final SpeechLoop voice = host.voiceLoop();
        voice.pauseForSettings();

        final SharedPreferences prefs = activity.getPreferences(0);
        final ModelCatalog.ModelEntry activeModel = host.activeModelEntry();
        final boolean customSys = prefs.getBoolean("system_text_custom", false);
        final String currentDefaultSys = host.defaultSystemInstruction();
        final boolean npuAvail = EngineSetup.npuSupported(activity);
        final boolean hasDraftFile = EngineSetup.draftHeadPresent(activity);
        final int curMaxCtx = EngineSetup.maxCtx(activity);
        final int curStateCapMb = StateStore.normalizeCapMb(prefs.getInt(StateStore.PREF_CAP_MB, StateStore.DEFAULT_CAP_MB));

        // Root screen container
        LinearLayout screen = new LinearLayout(activity);
        screen.setOrientation(LinearLayout.VERTICAL);
        screen.setBackgroundColor(PhosphorTheme.BG_CANVAS);

        // Top bar
        TextView diagPill = PhosphorTheme.pillIndigo(activity, "Diagnostics");
        diagPill.setOnClickListener(v -> host.onCopyDiagnostics());
        screen.addView(PhosphorTheme.buildScreenTopBar(activity, "Settings", this::dismiss, diagPill));

        // 5-tab segmented bar (Engine | Voice | Privacy | Server | Advanced)
        int clampedTab = Math.max(0, Math.min(4, initialTab));
        PhosphorTheme.SegmentedControl tabBar = new PhosphorTheme.SegmentedControl(
                activity, new String[]{"Engine", "Voice", "Privacy", "Server", "Advanced"}, clampedTab, true, false);
        LinearLayout.LayoutParams tblp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        tblp.setMargins(PhosphorTheme.dp(activity, 16), PhosphorTheme.dp(activity, 4),
                PhosphorTheme.dp(activity, 16), PhosphorTheme.dp(activity, 10));
        screen.addView(tabBar, tblp);
        screen.addView(PhosphorTheme.divider(activity));

        // Scrollable tab content host
        ScrollView scroller = new ScrollView(activity);
        scroller.setVerticalScrollBarEnabled(false);
        FrameLayout tabHost = new FrameLayout(activity);
        scroller.addView(tabHost, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        screen.addView(scroller, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        final LinearLayout[] tabs = new LinearLayout[5];
        for (int i = 0; i < 5; i++) {
            tabs[i] = new LinearLayout(activity);
            tabs[i].setOrientation(LinearLayout.VERTICAL);
            tabs[i].setPadding(PhosphorTheme.dp(activity, 16), PhosphorTheme.dp(activity, 14),
                    PhosphorTheme.dp(activity, 16), PhosphorTheme.dp(activity, 20));
            tabs[i].setVisibility(i == clampedTab ? View.VISIBLE : View.GONE);
            tabHost.addView(tabs[i], new FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        }
        tabBar.setOnSelectListener(idx -> {
            for (int i = 0; i < 5; i++) tabs[i].setVisibility(i == idx ? View.VISIBLE : View.GONE);
            scroller.scrollTo(0, 0);
        });

        // =========================================================================
        // TAB 0: ENGINE
        // =========================================================================
        LinearLayout tEngine = tabs[0];

        // Models shortcut card
        LinearLayout modelRow = actionRowCard("Active model", host.activeModelDisplayName(), "Manage →", () -> {
            dismiss();
            host.onOpenModels();
        });
        tEngine.addView(modelRow, spaced(0, 14));

        // Precision, Prompt Device & Context card
        tEngine.addView(PhosphorTheme.sectionKicker(activity, "Precision, Prefill & Context"), spaced(0, 8));
        LinearLayout precCard = glassBox();

        // Expert precision (4-bit / 2-bit) — hidden for ternary-pack models (EngineSetup.ternaryPackActive)
        final boolean ternaryModel = EngineSetup.ternaryPackActive(activity);
        final int[] expValues = {4, 2};
        final String[] expNames = {"4-bit experts (default)", "2-bit experts (faster)"};
        final int[] expIdx = {EngineSetup.expertBits(activity) == 2 ? 1 : 0};
        final TextView expValView = rowSub(expNames[expIdx[0]]);
        expValView.setTextColor(PhosphorTheme.INDIGO_LIGHT);

        final PhosphorTheme.PhosphorSwitch packSw = new PhosphorTheme.PhosphorSwitch(
                activity, EngineSetup.packOn(activity), false);
        packSw.setEnabled(expValues[expIdx[0]] == 2);

        LinearLayout expRow = pickerRow("Answer quality", expValView, () ->
                PhosphorTheme.showOptionSheet(activity, "Answer quality", expNames,
                        new String[]{"Best answers, recommended", "Faster but slightly less accurate"},
                        expIdx[0], which -> {
                            expIdx[0] = which;
                            expValView.setText(expNames[which]);
                            packSw.setEnabled(expValues[which] == 2);
                        }));
        View expDiv = innerDivider();
        precCard.addView(expRow);
        precCard.addView(expDiv);

        // Prompt reading device (matches main: EngineSetup.npuSupported checks for libhmx_prefill_skel.so)
        final String[] promptValues = npuAvail
                ? new String[]{EngineSetup.PROMPT_AUTO, EngineSetup.PROMPT_GPU, EngineSetup.PROMPT_NPU}
                : new String[]{EngineSetup.PROMPT_AUTO, EngineSetup.PROMPT_GPU};
        final String[] promptNames = npuAvail
                ? new String[]{"Auto (GPU, default)", "GPU (Vulkan)", "NPU (Hexagon v81, experimental)"}
                : new String[]{"Auto (GPU)", "GPU (Vulkan)"};
        final int[] promptIdx = {0};
        String curPromptDev = EngineSetup.promptDevice(activity);
        for (int i = 0; i < promptValues.length; i++) if (promptValues[i].equals(curPromptDev)) promptIdx[0] = i;
        final TextView promptValView = rowSub(promptNames[promptIdx[0]]);
        promptValView.setTextColor(PhosphorTheme.INDIGO_LIGHT);

        precCard.addView(pickerRow("Prompt reading" + (npuAvail ? " (writing replies always runs on GPU)" : " (GPU only on this phone)"), promptValView, () ->
                PhosphorTheme.showOptionSheet(activity, "Prompt reading device", promptNames, null, promptIdx[0], which -> {
                    promptIdx[0] = which;
                    promptValView.setText(promptNames[which]);
                })));
        precCard.addView(innerDivider());

        // 2-bit faster loading pack + Fast mode preset button
        LinearLayout packRow = switchRow(
                "Faster loading for 2-bit mode",
                "Extra 10.4 GB packed file (needs 12 GB free; off deletes it)",
                packSw);
        precCard.addView(packRow);

        TextView fastPresetBtn = PhosphorTheme.ghostButton(activity,
                "Apply Fast mode preset (2-bit" + (npuAvail ? " + NPU)" : ")"));
        fastPresetBtn.setTextSize(11.5f);
        fastPresetBtn.setPadding(PhosphorTheme.dp(activity, 12), PhosphorTheme.dp(activity, 7),
                PhosphorTheme.dp(activity, 12), PhosphorTheme.dp(activity, 7));
        fastPresetBtn.setOnClickListener(v -> {
            expIdx[0] = 1;
            expValView.setText(expNames[1]);
            packSw.setEnabled(true);
            if (npuAvail) {
                promptIdx[0] = 2;
                promptValView.setText(promptNames[2]);
            }
            Toast.makeText(activity, "Fast mode preset selected — tap Save changes", Toast.LENGTH_SHORT).show();
        });
        LinearLayout.LayoutParams fplp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        fplp.topMargin = PhosphorTheme.dp(activity, 6);
        fplp.bottomMargin = PhosphorTheme.dp(activity, 6);
        precCard.addView(fastPresetBtn, fplp);
        View packDiv = innerDivider();
        precCard.addView(packDiv);

        if (ternaryModel) {
            expRow.setVisibility(View.GONE);
            expDiv.setVisibility(View.GONE);
            packRow.setVisibility(View.GONE);
            fastPresetBtn.setVisibility(View.GONE);
            packDiv.setVisibility(View.GONE);
        }

        // Context window selector + live KV hint
        final int[] ctxValues = ContextWindow.CHOICES;
        final String[] ctxNames = ContextWindow.settingLabels().toArray(new String[0]);
        final int[] ctxIdx = {0};
        for (int i = 0; i < ctxValues.length; i++) if (ctxValues[i] == curMaxCtx) ctxIdx[0] = i;
        final int kvBpt = host.currentCaps().kvBytesPerToken;
        final TextView ctxValView = rowSub(ctxNames[ctxIdx[0]]);
        ctxValView.setTextColor(PhosphorTheme.INDIGO_LIGHT);
        final TextView ctxHint = rowSub("");
        ctxHint.setTextSize(11f);
        ctxHint.setTypeface(Typeface.MONOSPACE);
        final java.util.function.IntConsumer updateCtxHint = winVal -> {
            int kvMb = ContextWindow.kvCacheMb(winVal, kvBpt);
            int extraMb = ContextWindow.extraKvMb(winVal, kvBpt);
            ctxHint.setText(extraMb > 0
                    ? String.format(Locale.US, "Window memory: %d MB (%d MB less for model cache)", kvMb, extraMb)
                    : String.format(Locale.US, "Window memory: %d MB (standard)", kvMb));
        };
        updateCtxHint.accept(curMaxCtx);
        precCard.addView(pickerRow("Context window", ctxValView, () ->
                PhosphorTheme.showOptionSheet(activity, "Conversation length (window)", ctxNames, null, ctxIdx[0], which -> {
                    ctxIdx[0] = which;
                    ctxValView.setText(ctxNames[which]);
                    updateCtxHint.accept(ctxValues[which]);
                })));
        precCard.addView(ctxHint);
        precCard.addView(innerDivider());

        // Default thinking effort segmented control
        final String[] effortValues = {EngineSetup.EFFORT_OFF, EngineSetup.EFFORT_LOW, EngineSetup.EFFORT_HIGH, EngineSetup.EFFORT_XHIGH};
        final String[] effortNames = {"Off", "Low", "High", "XHigh"};
        String curDefEff = EngineSetup.defaultReasoningEffort(activity);
        int defEffIdx = 0;
        for (int i = 0; i < effortValues.length; i++) if (effortValues[i].equals(curDefEff)) defEffIdx = i;
        precCard.addView(rowTitle("Default thinking effort"));
        precCard.addView(rowSub("Off recommended on phone; deeper thinking takes minutes"));
        PhosphorTheme.SegmentedControl effortSeg = new PhosphorTheme.SegmentedControl(
                activity, effortNames, defEffIdx, true, true);
        LinearLayout.LayoutParams eslp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        eslp.topMargin = PhosphorTheme.dp(activity, 8);
        precCard.addView(effortSeg, eslp);

        tEngine.addView(precCard, spaced(0, 14));

        // Performance & Heat Card
        tEngine.addView(PhosphorTheme.sectionKicker(activity, "Performance & Heat"), spaced(0, 8));
        LinearLayout perfCard = glassBox();

        PhosphorTheme.PhosphorSwitch coolSw = new PhosphorTheme.PhosphorSwitch(
                activity, EngineSetup.coolMode(activity), true);
        perfCard.addView(switchRow(
                "Cool mode (10 tok/s + 400 ms read pace)",
                "One-tap thermal cap to keep the phone comfortable",
                coolSw));
        perfCard.addView(innerDivider());

        PhosphorTheme.PhosphorSwitch speedSw = new PhosphorTheme.PhosphorSwitch(
                activity, EngineSetup.showSpeedDetails(activity), false);
        perfCard.addView(switchRow(
                "Live speed & telemetry readout",
                "Shows tok/s, draft acceptance, cache hits, prompt speed & temperature",
                speedSw));
        perfCard.addView(innerDivider());

        // Pace cap (Auto / Off / Fixed)
        final String[] paceValues = {Pace.MODE_AUTO, Pace.MODE_OFF, Pace.MODE_FIXED};
        final String[] paceNames = {"Auto (default)", "Off (full speed)", "Fixed tok/s"};
        final int[] paceIdx = {0};
        String curPace = EngineSetup.paceMode(activity);
        for (int i = 0; i < paceValues.length; i++) if (paceValues[i].equals(curPace)) paceIdx[0] = i;
        final TextView paceValView = rowSub(paceNames[paceIdx[0]]);
        paceValView.setTextColor(PhosphorTheme.INDIGO_LIGHT);

        final int curFixedTps = EngineSetup.paceFixedTps(activity);
        final LinearLayout paceFixedRow = new LinearLayout(activity);
        paceFixedRow.setOrientation(LinearLayout.VERTICAL);
        paceFixedRow.setVisibility(Pace.MODE_FIXED.equals(curPace) ? View.VISIBLE : View.GONE);
        final String paceRange = " (" + Pace.MIN_FIXED_TPS + "–" + Pace.MAX_FIXED_TPS + ")";
        final TextView paceFixedLbl = rowSub("Fixed speed limit: " + curFixedTps + " tok/s" + paceRange);
        paceFixedLbl.setTypeface(Typeface.MONOSPACE);
        paceFixedRow.addView(paceFixedLbl);
        final SeekBar paceSeek = styledSeek(Pace.MAX_FIXED_TPS - Pace.MIN_FIXED_TPS, curFixedTps - Pace.MIN_FIXED_TPS);
        paceSeek.setOnSeekBarChangeListener(new SimpleSeekListener(p ->
                paceFixedLbl.setText("Fixed speed limit: " + (Pace.MIN_FIXED_TPS + p) + " tok/s" + paceRange)));
        paceFixedRow.addView(paceSeek);

        perfCard.addView(pickerRow("Thermal speed limit", paceValView, () ->
                PhosphorTheme.showOptionSheet(activity, "Speed limit to keep phone cool", paceNames, null, paceIdx[0], which -> {
                    paceIdx[0] = which;
                    paceValView.setText(paceNames[which]);
                    paceFixedRow.setVisibility(Pace.MODE_FIXED.equals(paceValues[which]) ? View.VISIBLE : View.GONE);
                })));
        perfCard.addView(paceFixedRow);
        perfCard.addView(innerDivider());

        // Drafting (Built-in / Off, or Build draft head)
        final String[] draftValues = {EngineSetup.DRAFTER_BUILTIN, EngineSetup.DRAFTER_NONE};
        final String[] draftNames = {"Built-in draft head (default)", "Off"};
        final int[] draftIdx = {0};
        final String curDrafter = EngineSetup.drafter(activity);
        for (int i = 0; i < draftValues.length; i++) if (draftValues[i].equals(curDrafter)) draftIdx[0] = i;
        if (hasDraftFile) {
            final TextView draftValView = rowSub(draftNames[draftIdx[0]]);
            draftValView.setTextColor(PhosphorTheme.INDIGO_LIGHT);
            perfCard.addView(pickerRow("Guess ahead (draft head)", draftValView, () ->
                    PhosphorTheme.showOptionSheet(activity, "Guess ahead (two tokens per step)", draftNames, null, draftIdx[0], which -> {
                        draftIdx[0] = which;
                        draftValView.setText(draftNames[which]);
                    })));
        } else {
            LinearLayout buildRow = actionRowInner("Guess ahead (draft head)",
                    "Build helper (0.45 GB, a few minutes)", "Build →", () -> {
                        dismiss();
                        host.onBuildDraftHead();
                    });
            perfCard.addView(buildRow);
        }
        tEngine.addView(perfCard, spaced(0, 14));

        // Expert Cache, Pinning, Heretic, Top-6 & DRY Card
        tEngine.addView(PhosphorTheme.sectionKicker(activity, "Model Memory & Sampling"), spaced(0, 8));
        LinearLayout memCard = glassBox();

        final long[] memInfo = EngineSetup.readMemInfoMb();
        final boolean curNpuEff = EngineSetup.effectiveNpuPrefill(activity);
        final int curKvExtra = ContextWindow.extraKvMb(curMaxCtx, kvBpt);
        final int autoCacheVal = EngineSetup.autoCacheMb(memInfo[1], memInfo[0], true, curNpuEff, curKvExtra);
        final int safeMaxCache = Math.max(EngineSetup.MIN_CACHE_MB,
                EngineSetup.safeMaxCacheMb(memInfo[1], memInfo[0], 0, curNpuEff, curKvExtra));
        final int curCachePref = EngineSetup.cacheMbForModel(activity, activeModel);
        final int curCacheUserOv = EngineSetup.userCacheMbOverride(activity, activeModel);
        final int manifestRecCache = activeModel != null ? activeModel.recommendedCacheMb : 0;
        final int effectiveAutoCache = Math.min(autoCacheVal, safeMaxCache);
        final EngineSetup.ResidentSet residentSet = EngineSetup.resolveResidentSet(
                activeModel, EngineSetup.resolveModelPack(activeModel, EngineSetup.modelDir(activity), null));
        final String cacheSubExtra;
        if (residentSet.isDeclared()) {
            String slotsNote = residentSet.declaredSlots > 0 ? (" · " + residentSet.declaredSlots + " slots") : "";
            int resMb = residentSet.declaredMb > 0 ? residentSet.declaredMb : manifestRecCache;
            cacheSubExtra = " · resident " + resMb + " MB" + slotsNote
                    + (curCacheUserOv < 0 ? " (default)" : "");
        } else if (manifestRecCache > 0) {
            cacheSubExtra = " · manifest rec. " + manifestRecCache + " MB";
        } else {
            cacheSubExtra = "";
        }

        final boolean[] cacheTouched = {false};
        final PhosphorTheme.PhosphorSwitch cacheAutoSw = new PhosphorTheme.PhosphorSwitch(
                activity, curCachePref == 0, false);
        memCard.addView(switchRow(
                "Auto model memory (" + host.activeModelShortName() + ")",
                "Auto " + effectiveAutoCache + " MB"
                        + cacheSubExtra
                        + " · safe max " + safeMaxCache + " MB",
                cacheAutoSw));

        final int initSliderVal = curCachePref == 0
                ? Math.min(autoCacheVal, safeMaxCache)
                : Math.max(EngineSetup.MIN_CACHE_MB, Math.min(curCachePref, safeMaxCache));
        final LinearLayout cacheManualBox = new LinearLayout(activity);
        cacheManualBox.setOrientation(LinearLayout.VERTICAL);
        cacheManualBox.setVisibility(curCachePref == 0 ? View.GONE : View.VISIBLE);
        final TextView cacheSliderLbl = rowSub("Manual cache: " + initSliderVal + " MB (256–" + safeMaxCache + " MB)");
        cacheSliderLbl.setTypeface(Typeface.MONOSPACE);
        cacheManualBox.addView(cacheSliderLbl);
        final int sliderSteps = Math.max(1, (safeMaxCache - EngineSetup.MIN_CACHE_MB) / 64);
        final SeekBar cacheSeek = styledSeek(sliderSteps,
                Math.min(sliderSteps, Math.max(0, (initSliderVal - EngineSetup.MIN_CACHE_MB) / 64)));
        cacheSeek.setOnSeekBarChangeListener(new SimpleSeekListener(p -> {
            cacheTouched[0] = true;
            int mb = Math.min(safeMaxCache, EngineSetup.MIN_CACHE_MB + p * 64);
            cacheSliderLbl.setText("Manual cache: " + mb + " MB (256–" + safeMaxCache + " MB)");
        }));
        cacheManualBox.addView(cacheSeek);
        memCard.addView(cacheManualBox);
        cacheAutoSw.setOnToggleListener(isAuto -> {
            cacheTouched[0] = true;
            cacheManualBox.setVisibility(isAuto ? View.GONE : View.VISIBLE);
        });
        memCard.addView(innerDivider());

        // Pin experts
        PhosphorTheme.PhosphorSwitch pinSw = new PhosphorTheme.PhosphorSwitch(
                activity, EngineSetup.pinEnabled(activity), false);
        memCard.addView(switchRow("Pin most-used experts in memory", "Keeps hot specialists resident (off by default)", pinSw));
        memCard.addView(fieldLabel("Pinned share % (0–80, default 50)"));
        EditText pinPctEdit = glassInput("50", String.valueOf(EngineSetup.pinPct(activity)), InputType.TYPE_CLASS_NUMBER);
        memCard.addView(pinPctEdit, spaced(4, 8));
        memCard.addView(innerDivider());

        // Heretic & Top-6
        final EngineSetup.PackResolution initialPackRes = EngineSetup.resolvePack(activity);
        PhosphorTheme.PhosphorSwitch hereticSw = new PhosphorTheme.PhosphorSwitch(
                activity, EngineSetup.hereticOn(activity), true);
        memCard.addView(switchRow(
                "Remove refusals (Heretic)",
                initialPackRes.edit.oneLineStatus(),
                hereticSw));
        memCard.addView(innerDivider());

        PhosphorTheme.PhosphorSwitch top6Sw = new PhosphorTheme.PhosphorSwitch(
                activity, EngineSetup.top6(activity), false);
        memCard.addView(switchRow(
                "Faster Top-6 specialists",
                "Use 6 of 8 specialists per token (slightly less exact; off by default)",
                top6Sw));
        memCard.addView(innerDivider());

        // DRY sampler
        PhosphorTheme.PhosphorSwitch drySw = new PhosphorTheme.PhosphorSwitch(
                activity, EngineSetup.dryEnabled(activity), false);
        memCard.addView(switchRow("Stop repeating phrases (DRY)", "Reduces loops in long answers (off by default)", drySw));
        LinearLayout dryRow = new LinearLayout(activity);
        dryRow.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout dCol1 = new LinearLayout(activity);
        dCol1.setOrientation(LinearLayout.VERTICAL);
        dCol1.addView(fieldLabel("Strength (0.0–2.0)"));
        EditText dryMultEdit = glassInput("0.70",
                String.format(Locale.US, "%.2f", EngineSetup.dryMultiplier(activity)),
                InputType.TYPE_CLASS_NUMBER | InputType.TYPE_NUMBER_FLAG_DECIMAL);
        dCol1.addView(dryMultEdit, spaced(4, 0));
        dryRow.addView(dCol1, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        LinearLayout dCol2 = new LinearLayout(activity);
        dCol2.setOrientation(LinearLayout.VERTICAL);
        dCol2.addView(fieldLabel("Allowed repeat (2–64)"));
        EditText dryAllowEdit = glassInput("8", String.valueOf(EngineSetup.dryAllowedLength(activity)), InputType.TYPE_CLASS_NUMBER);
        dCol2.addView(dryAllowEdit, spaced(4, 0));
        LinearLayout.LayoutParams d2lp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        d2lp.setMarginStart(PhosphorTheme.dp(activity, 10));
        dryRow.addView(dCol2, d2lp);
        memCard.addView(dryRow, spaced(4, 2));

        tEngine.addView(memCard, spaced(0, 8));

        // =========================================================================
        // TAB 1: VOICE & SYSTEM PROMPT
        // =========================================================================
        LinearLayout tVoice = tabs[1];
        tVoice.addView(PhosphorTheme.sectionKicker(activity, "Offline Speech & Hands-Free"), spaced(0, 8));
        LinearLayout voiceCard = glassBox();

        PhosphorTheme.PhosphorSwitch shortSpokenSw = new PhosphorTheme.PhosphorSwitch(
                activity, host.shortSpokenAnswers(), true);
        voiceCard.addView(switchRow(
                "Short spoken answers",
                "1–2 concise sentences while Hands-free voice is active",
                shortSpokenSw));
        voiceCard.addView(innerDivider());

        voiceCard.addView(fieldLabel("Silence before sending, seconds (0.5–5.0)"));
        EditText silenceEdit = glassInput("1.5",
                String.valueOf(prefs.getInt("voice_silence_ms", 1500) / 1000.0),
                InputType.TYPE_CLASS_NUMBER | InputType.TYPE_NUMBER_FLAG_DECIMAL);
        voiceCard.addView(silenceEdit, spaced(4, 10));

        final float curRate = SpeechText.clampSpeechRate(prefs.getFloat("voice_speech_rate", SpeechText.DEFAULT_SPEECH_RATE));
        final int curRateStep = Math.max(0, Math.min(8, Math.round((curRate - 0.7f) * 10f)));
        final TextView rateLbl = rowSub(String.format(Locale.US, "Speaking rate: %.1f× (0.7×–1.5×)", 0.7f + curRateStep * 0.1f));
        rateLbl.setTypeface(Typeface.MONOSPACE);
        voiceCard.addView(rateLbl);
        final SeekBar rateSeek = styledSeek(8, curRateStep);
        rateSeek.setOnSeekBarChangeListener(new SimpleSeekListener(p ->
                rateLbl.setText(String.format(Locale.US, "Speaking rate: %.1f× (0.7×–1.5×)", 0.7f + p * 0.1f))));
        voiceCard.addView(rateSeek, spaced(2, 10));
        voiceCard.addView(innerDivider());

        // Offline voice picker + Test voice button
        final String curVoiceName = prefs.getString("voice_tts_name", "");
        final List<String> voiceNamesList = new ArrayList<>();
        final List<String> voiceLabelsList = new ArrayList<>();
        voiceNamesList.add("");
        voiceLabelsList.add("System default (offline)");
        final int[] voiceIdx = {0};
        final TextView voiceValView = rowSub(voiceLabelsList.get(0));
        voiceValView.setTextColor(PhosphorTheme.INDIGO_LIGHT);

        voiceCard.addView(pickerRow("Offline TTS voice (device language only)", voiceValView, () -> {
            String[] lbls = voiceLabelsList.toArray(new String[0]);
            PhosphorTheme.showOptionSheet(activity, "Offline voice", lbls, null, voiceIdx[0], which -> {
                voiceIdx[0] = which;
                voiceValView.setText(voiceLabelsList.get(which));
            });
        }));

        LinearLayout testVoiceBtn = PhosphorTheme.vectorChip(activity, R.drawable.ic_phosphor_speaker, "Test voice",
                PhosphorTheme.INDIGO_TINT, PhosphorTheme.TEXT_SOFT,
                PhosphorTheme.SURFACE_GHOST, 0x1AFFFFFF);
        testVoiceBtn.setPadding(PhosphorTheme.dp(activity, 14), PhosphorTheme.dp(activity, 8),
                PhosphorTheme.dp(activity, 14), PhosphorTheme.dp(activity, 8));
        testVoiceBtn.setOnClickListener(v -> {
            float previewRate = 0.7f + rateSeek.getProgress() * 0.1f;
            String previewName = (voiceIdx[0] >= 0 && voiceIdx[0] < voiceNamesList.size())
                    ? voiceNamesList.get(voiceIdx[0]) : "";
            voice.testVoice(previewRate, previewName);
        });
        LinearLayout.LayoutParams tvlp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        tvlp.topMargin = PhosphorTheme.dp(activity, 8);
        voiceCard.addView(testVoiceBtn, tvlp);

        voice.queryOfflineVoices(opts -> {
            if (dismissed) return;
            voiceNamesList.clear();
            voiceLabelsList.clear();
            voiceNamesList.add("");
            voiceLabelsList.add(opts.isEmpty() ? "No offline voice installed for this language" : "System default (offline)");
            int selected = 0;
            for (SpeechLoop.VoiceOption opt : opts) {
                voiceNamesList.add(opt.name);
                voiceLabelsList.add(opt.label);
                if (opt.name.equals(curVoiceName)) selected = voiceNamesList.size() - 1;
            }
            voiceIdx[0] = selected;
            voiceValView.setText(voiceLabelsList.get(selected));
        });
        tVoice.addView(voiceCard, spaced(0, 14));

        // System instruction card
        tVoice.addView(PhosphorTheme.sectionKicker(activity, "System Instruction"), spaced(0, 8));
        LinearLayout sysCard = glassBox();
        sysCard.addView(rowSub("Leave unchanged to follow Web lookups mode; changing it starts a new chat."));
        EditText systemEdit = new EditText(activity);
        systemEdit.setMinLines(3);
        systemEdit.setMaxLines(7);
        systemEdit.setGravity(Gravity.TOP | Gravity.START);
        systemEdit.setTextColor(PhosphorTheme.TEXT_PRIMARY);
        systemEdit.setHintTextColor(PhosphorTheme.TEXT_DIM);
        systemEdit.setTextSize(13f);
        systemEdit.setFilters(new InputFilter[]{new InputFilter.LengthFilter(2000)});
        systemEdit.setText(customSys ? prefs.getString("system_text", currentDefaultSys) : currentDefaultSys);
        systemEdit.setPadding(PhosphorTheme.dp(activity, 11), PhosphorTheme.dp(activity, 9),
                PhosphorTheme.dp(activity, 11), PhosphorTheme.dp(activity, 9));
        systemEdit.setBackground(PhosphorTheme.rounded(activity, PhosphorTheme.SURFACE_INPUT, 12,
                PhosphorTheme.BORDER_HAIRLINE, 1));
        sysCard.addView(systemEdit, spaced(8, 2));
        tVoice.addView(sysCard, spaced(0, 8));

        // =========================================================================
        // TAB 2: PRIVACY (Tools, Web Lookups, Local Library, Remembered Docs, Help)
        // =========================================================================
        LinearLayout tPriv = tabs[2];

        tPriv.addView(PhosphorTheme.sectionKicker(activity, "Tools & Web Lookups"), spaced(0, 8));
        LinearLayout privWebCard = glassBox();

        PhosphorTheme.PhosphorSwitch toolsSw = new PhosphorTheme.PhosphorSwitch(
                activity, prefs.getBoolean(AgentTools.PREF, true), false);
        privWebCard.addView(switchRow(
                "Phone tools (+140 tok)",
                "Timer, alarm, calendar, messages, notes",
                toolsSw));
        privWebCard.addView(innerDivider());

        final String[] provValues = {WebTools.PROVIDER_DDG, WebTools.PROVIDER_WIKI, WebTools.PROVIDER_SEARXNG, WebTools.PROVIDER_BRAVE};
        final String[] provNames = {"DuckDuckGo (default, keyless)", "Wikipedia API (keyless)", "SearXNG (self-hosted URL)", "Brave Search API (key)"};
        final int[] provIdx = {0};
        String curProv = WebTools.provider(activity);
        for (int i = 0; i < provValues.length; i++) if (provValues[i].equals(curProv)) provIdx[0] = i;

        PhosphorTheme.PhosphorSwitch webSw = new PhosphorTheme.PhosphorSwitch(
                activity, WebTools.enabledPref(activity), false);
        final TextView webSub = rowSub("Sends search words to " + WebTools.providerDisplayName(curProv));
        LinearLayout webRow = new LinearLayout(activity);
        webRow.setOrientation(LinearLayout.HORIZONTAL);
        webRow.setGravity(Gravity.CENTER_VERTICAL);
        webRow.setPadding(0, PhosphorTheme.dp(activity, 4), 0, PhosphorTheme.dp(activity, 6));
        LinearLayout webCol = new LinearLayout(activity);
        webCol.setOrientation(LinearLayout.VERTICAL);
        webCol.addView(rowTitle("Web lookups"));
        webCol.addView(webSub);
        webRow.addView(webCol, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        webRow.addView(webSw);
        privWebCard.addView(webRow);

        PhosphorTheme.PhosphorSwitch autoFetchSw = new PhosphorTheme.PhosphorSwitch(
                activity, WebTools.autoFetchTop(activity), false);
        privWebCard.addView(switchRow("Auto-read top 2 results", "Adds ~20–30 s reading per search (off by default)", autoFetchSw));

        PhosphorTheme.PhosphorSwitch wifiOnlySw = new PhosphorTheme.PhosphorSwitch(
                activity, WebTools.wifiOnly(activity), false);
        privWebCard.addView(switchRow("Wi-Fi only web lookups", "Skip web searches on mobile data", wifiOnlySw));

        PhosphorTheme.PhosphorSwitch webStrictSw = new PhosphorTheme.PhosphorSwitch(
                activity, WebTools.strictAfterLookup(activity), true);
        privWebCard.addView(switchRow(
                "Strict mode after web lookups",
                "Asks before later searches; disables notes, library & Canvas while web text is in memory",
                webStrictSw));
        privWebCard.addView(innerDivider());

        final TextView provValView = rowSub(provNames[provIdx[0]]);
        provValView.setTextColor(PhosphorTheme.INDIGO_LIGHT);
        privWebCard.addView(pickerRow("Search provider", provValView, () ->
                PhosphorTheme.showOptionSheet(activity, "Search provider", provNames, null, provIdx[0], which -> {
                    provIdx[0] = which;
                    provValView.setText(provNames[which]);
                    webSub.setText("Sends search words to " + WebTools.providerDisplayName(provValues[which]));
                })));

        privWebCard.addView(fieldLabel("Max web page characters per fetch (500–16000)"));
        EditText webCharsEdit = glassInput("4000", String.valueOf(WebTools.maxFetchChars(activity)), InputType.TYPE_CLASS_NUMBER);
        privWebCard.addView(webCharsEdit, spaced(4, 8));

        privWebCard.addView(fieldLabel("SearXNG base URL (only for SearXNG provider)"));
        EditText searxEdit = glassInput("https://search.example.com", WebTools.searxngUrl(activity),
                InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        privWebCard.addView(searxEdit, spaced(4, 8));

        privWebCard.addView(fieldLabel("Brave Search API key (AndroidKeyStore; blank keeps saved"
                + (SecurePrefs.hasSecret(activity, SecurePrefs.KEY_BRAVE_API) ? " — key saved)" : ")")));
        EditText braveEdit = glassInput(
                SecurePrefs.hasSecret(activity, SecurePrefs.KEY_BRAVE_API) ? "•••••••• (saved)" : "Optional Brave API key",
                "", InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD);
        privWebCard.addView(braveEdit, spaced(4, 2));

        tPriv.addView(privWebCard, spaced(0, 14));

        // Local Library FTS5 Card
        tPriv.addView(PhosphorTheme.sectionKicker(activity, "Local Library (Offline FTS5)"), spaced(0, 8));
        LinearLayout libCard = glassBox();

        PhosphorTheme.PhosphorSwitch librarySw = new PhosphorTheme.PhosphorSwitch(
                activity, LibraryIndex.enabledPref(activity), true);
        libCard.addView(switchRow("Allow model to search your library",
                "Off hides search_library from the model", librarySw));
        libCard.addView(innerDivider());

        final TextView libSummary = rowSub("Loading library…");
        libSummary.setTypeface(Typeface.MONOSPACE);
        libCard.addView(libSummary, spaced(4, 6));
        final LinearLayout libFoldersBox = new LinearLayout(activity);
        libFoldersBox.setOrientation(LinearLayout.VERTICAL);
        libCard.addView(libFoldersBox);

        LinearLayout libBtnRow = new LinearLayout(activity);
        libBtnRow.setOrientation(LinearLayout.HORIZONTAL);
        TextView addFolderBtn = PhosphorTheme.ghostButton(activity, "+ Add folder");
        addFolderBtn.setTextSize(12f);
        addFolderBtn.setOnClickListener(v -> {
            dismiss();
            host.onAddLibraryFolder();
        });
        libBtnRow.addView(addFolderBtn, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        final TextView reindexBtn = PhosphorTheme.ghostButton(activity, "Re-index now");
        reindexBtn.setTextSize(12f);
        reindexBtn.setEnabled(false);
        reindexBtn.setAlpha(0.45f);
        reindexBtn.setOnClickListener(v -> {
            dismiss();
            host.onReindexLibrary();
        });
        LinearLayout.LayoutParams rlp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        rlp.setMarginStart(PhosphorTheme.dp(activity, 8));
        libBtnRow.addView(reindexBtn, rlp);
        libCard.addView(libBtnRow, spaced(6, 2));

        final Runnable[] refreshLib = new Runnable[1];
        refreshLib[0] = () -> {
            final Context appCtx = activity.getApplicationContext();
            host.libraryWorker().execute(() -> {
                final LibraryIndex.Stats st = LibraryIndex.stats(appCtx);
                final List<LibraryIndex.FolderInfo> folders = LibraryIndex.listFolders(appCtx);
                final String sz = st.dbBytes < 1024L * 1024L
                        ? String.format(Locale.US, "%.0f KB", st.dbBytes / 1024.0)
                        : String.format(Locale.US, "%.1f MB", st.dbBytes / (1024.0 * 1024.0));
                final String text = folders.isEmpty()
                        ? "No folders indexed yet."
                        : String.format(Locale.US, "%d %s · %d files · %d passages · %s",
                                folders.size(), folders.size() == 1 ? "folder" : "folders",
                                st.fileCount, st.passageCount, sz);
                ui.post(() -> {
                    if (dismissed) return;
                    libSummary.setText(text);
                    reindexBtn.setEnabled(!folders.isEmpty());
                    reindexBtn.setAlpha(folders.isEmpty() ? 0.45f : 1f);
                    libFoldersBox.removeAllViews();
                    for (final LibraryIndex.FolderInfo fi : folders) {
                        TextView fRow = new TextView(activity);
                        fRow.setText(fi.name + "  ·  tap to remove");
                        fRow.setTextColor(PhosphorTheme.TEXT_SECONDARY);
                        fRow.setTextSize(12f);
                        fRow.setPadding(PhosphorTheme.dp(activity, 4), PhosphorTheme.dp(activity, 5), 0, PhosphorTheme.dp(activity, 5));
                        fRow.setOnClickListener(v -> PhosphorTheme.showMessageSheet(
                                activity,
                                "Remove library folder?",
                                "Remove \"" + fi.name + "\" from the search index? Your files on disk are not touched.",
                                null, true,
                                PhosphorTheme.SheetAction.ghost("Cancel", null),
                                PhosphorTheme.SheetAction.danger("Remove", () -> {
                                    fRow.setVisibility(View.GONE);
                                    host.libraryWorker().execute(() -> {
                                        LibraryIndex.removeFolder(appCtx, fi.treeUri);
                                        ui.post(() -> {
                                            refreshLib[0].run();
                                            Toast.makeText(activity, "Removed from library index", Toast.LENGTH_SHORT).show();
                                        });
                                    });
                                })));
                        libFoldersBox.addView(fRow);
                    }
                });
            });
        };
        refreshLib[0].run();
        tPriv.addView(libCard, spaced(0, 14));

        // Sync tools/web/library enabled state
        Runnable syncPrivSwitches = () -> {
            boolean tOn = toolsSw.isChecked();
            boolean wOn = tOn && webSw.isChecked();
            webSw.setEnabled(tOn);
            autoFetchSw.setEnabled(wOn);
            wifiOnlySw.setEnabled(wOn);
            webStrictSw.setEnabled(wOn);
            librarySw.setEnabled(tOn);
        };
        toolsSw.setOnToggleListener(on -> syncPrivSwitches.run());
        webSw.setOnToggleListener(on -> syncPrivSwitches.run());
        syncPrivSwitches.run();

        // Remembered Documents Card
        final int[] stateCapIdx = {0};
        final String[] stateCapLabels = StateStore.capChoiceLabels();
        for (int i = 0; i < StateStore.CAP_MB_CHOICES.length; i++) {
            if (StateStore.CAP_MB_CHOICES[i] == curStateCapMb) stateCapIdx[0] = i;
        }
        final int savedStateCount = StateStore.count(activity.getFilesDir());
        final long savedStateBytes = StateStore.totalBytes(activity.getFilesDir());
        if (host.currentCaps().stateSave || savedStateCount > 0) {
            tPriv.addView(PhosphorTheme.sectionKicker(activity, "Remembered Documents"), spaced(0, 8));
            LinearLayout stateCard = glassBox();
            final TextView stateInfo = rowSub(savedStateCount == 0
                    ? "No saved documents yet (chats over 1,000 tokens save automatically)"
                    : String.format(Locale.US, "%d saved %s · %s used (oldest evicted first)",
                            savedStateCount, savedStateCount == 1 ? "document" : "documents",
                            StateStore.formatSize(savedStateBytes)));
            stateCard.addView(stateInfo, spaced(0, 8));

            final TextView capValView = rowSub(stateCapLabels[stateCapIdx[0]]);
            capValView.setTextColor(PhosphorTheme.INDIGO_LIGHT);
            stateCard.addView(pickerRow("Storage cap for remembered documents", capValView, () ->
                    PhosphorTheme.showOptionSheet(activity, "Storage cap", stateCapLabels, null, stateCapIdx[0], which -> {
                        stateCapIdx[0] = which;
                        capValView.setText(stateCapLabels[which]);
                    })));

            TextView forgetBtn = PhosphorTheme.dangerButton(activity, "Forget saved documents");
            forgetBtn.setTextSize(12f);
            forgetBtn.setEnabled(savedStateCount > 0);
            forgetBtn.setAlpha(savedStateCount > 0 ? 1f : 0.4f);
            forgetBtn.setOnClickListener(v -> {
                forgetBtn.setEnabled(false);
                forgetBtn.setAlpha(0.4f);
                stateInfo.setText("Clearing saved documents…");
                host.onForgetSavedDocuments(() -> ui.post(() -> {
                    if (!dismissed) stateInfo.setText("No saved documents yet");
                }));
            });
            LinearLayout.LayoutParams fblp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            fblp.topMargin = PhosphorTheme.dp(activity, 8);
            stateCard.addView(forgetBtn, fblp);
            tPriv.addView(stateCard, spaced(0, 14));
        }

        // Help, Model Check, Driver Test, About Card
        tPriv.addView(PhosphorTheme.sectionKicker(activity, "Help & Verification"), spaced(0, 8));
        LinearLayout helpCard = glassBox();
        helpCard.addView(actionRowInner("Help: what tritspeed can do offline",
                "Searchable offline guide", "Open →", () -> host.onOpenHelp()));
        helpCard.addView(innerDivider());
        helpCard.addView(actionRowInner("Check model files",
                "Verify sizes and full SHA-256 hashes", "Run →", () -> {
                    dismiss();
                    host.onOpenModelCheck();
                }));
        if ((activity.getApplicationInfo().flags & ApplicationInfo.FLAG_DEBUGGABLE) != 0) {
            helpCard.addView(innerDivider());
            helpCard.addView(actionRowInner("Run graphics driver test",
                    "Diagnostic check for Vulkan shader drivers", "Run →", () -> {
                        dismiss();
                        host.onRunDriverTest();
                    }));
        }
        helpCard.addView(innerDivider());
        helpCard.addView(actionRowInner("About " + AppInfo.APP_NAME + " & Licences",
                "AGPL-3.0 source & model attributions", "View →", () -> {
                    dismiss();
                    host.onOpenAbout();
                }));
        tPriv.addView(helpCard, spaced(0, 8));

        // =========================================================================
        // TAB 3: SERVER & CONNECT
        // =========================================================================
        LinearLayout tServer = tabs[3];

        tServer.addView(PhosphorTheme.sectionKicker(activity, "Local Wi-Fi Server & Connect"), spaced(0, 8));
        LinearLayout srvCard = glassBox();

        PhosphorTheme.PhosphorSwitch serverSw = new PhosphorTheme.PhosphorSwitch(
                activity, ServerMode.on(activity), true);
        srvCard.addView(switchRow(
                "Wi-Fi Server mode",
                "Other devices on your Wi-Fi can call the model with a key (best on charger)",
                serverSw));
        srvCard.addView(innerDivider());
        srvCard.addView(actionRowInner("Server address & API key",
                "View LAN endpoint, key, and curl example", "Show →", () -> {
                    dismiss();
                    host.onOpenServerInfo();
                }));
        srvCard.addView(innerDivider());
        int connected = ConnectGrants.packages(activity).size();
        srvCard.addView(actionRowInner("Connected apps (" + connected + ")",
                "Apps on this phone allowed to use tritspeed", "Manage →", () -> {
                    dismiss();
                    host.onOpenConnectedApps();
                }));
        tServer.addView(srvCard, spaced(0, 14));

        tServer.addView(PhosphorTheme.sectionKicker(activity, "Custom Model Download URL"), spaced(0, 8));
        LinearLayout customCard = glassBox();
        customCard.addView(rowSub("Allows LAN IPs (e.g. http://192.168.1.50:8000/Qwen4-35B-A3B-Heretic-NVFP4). Blank uses Hugging Face. Files are always SHA-256 verified."));
        EditText customModelEdit = glassInput("Blank = Hugging Face (default)",
                ModelDownloader.customBaseUrl(activity),
                InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        customCard.addView(customModelEdit, spaced(8, 2));
        tServer.addView(customCard, spaced(0, 8));

        // =========================================================================
        // TAB 4: ADVANCED (rendered directly from AdvancedOptions registry)
        // =========================================================================
        LinearLayout tAdv = tabs[4];
        final File activeModelDirFile = EngineSetup.modelDir(activity);
        final File appFilesDir = activity.getFilesDir();
        final Map<String, String> prevAdvOverrides = AdvancedOptions.readOverrides(prefs);
        final String prevExtraFlagsRaw = AdvancedOptions.readExtraFlags(prefs);
        final Map<String, String> advDraftValues = new LinkedHashMap<>(prevAdvOverrides);
        final List<Runnable> advResetRefreshers = new ArrayList<>();
        final Map<String, EditText> advEditViews = new LinkedHashMap<>();
        final Map<AdvancedOptions.Group, Runnable> advGroupExpanders = new LinkedHashMap<>();
        final Map<String, String> helpByAnchor = loadAdvancedHelpEntries();

        // Top one-line explainer (§2.1)
        TextView advBanner = rowSub("Experimental switches. Each one says whether it only changes speed and memory, or changes answers.");
        advBanner.setTextColor(PhosphorTheme.TEXT_SECONDARY);
        tAdv.addView(advBanner, spaced(0, 12));

        // §3.1 Already in Settings: read-only "current / default" summary with tab jump links
        tAdv.addView(PhosphorTheme.sectionKicker(activity, "Already in Settings (Current / Default)"), spaced(0, 8));
        LinearLayout existingCard = glassBox();
        for (int ei = 0; ei < AdvancedOptions.EXISTING_SETTINGS.size(); ei++) {
            final AdvancedOptions.ExistingSettingRef ref = AdvancedOptions.EXISTING_SETTINGS.get(ei);
            if (ei > 0) existingCard.addView(innerDivider());
            LinearLayout erow = new LinearLayout(activity);
            erow.setOrientation(LinearLayout.VERTICAL);
            erow.setPadding(0, PhosphorTheme.dp(activity, 4), 0, PhosphorTheme.dp(activity, 4));

            LinearLayout eTop = new LinearLayout(activity);
            eTop.setOrientation(LinearLayout.HORIZONTAL);
            eTop.setGravity(Gravity.CENTER_VERTICAL);
            TextView eTitle = rowTitle(ref.title);
            eTop.addView(eTitle, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
            TextView eChip;
            if (ref.labelText.startsWith("Changes")) eChip = PhosphorTheme.pillAmber(activity, ref.labelText);
            else if (ref.labelText.startsWith("Exact")) eChip = PhosphorTheme.pillEmerald(activity, ref.labelText);
            else eChip = PhosphorTheme.pillIndigo(activity, ref.labelText);
            eChip.setTextSize(9.5f);
            LinearLayout.LayoutParams eclp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            eclp.setMarginStart(PhosphorTheme.dp(activity, 8));
            eTop.addView(eChip, eclp);
            erow.addView(eTop);

            String curSummary = existingSettingCurrentValue(ref.id, prefs, activeModel, ternaryModel, curMaxCtx);
            erow.addView(rowSub("Current: " + curSummary + "  ·  Default: " + ref.defaultSummary));

            TextView jumpLink = new TextView(activity);
            jumpLink.setText(ref.targetTabLabel + " →");
            jumpLink.setTextSize(11.5f);
            jumpLink.setTypeface(null, Typeface.BOLD);
            jumpLink.setTextColor(PhosphorTheme.INDIGO_LIGHT);
            jumpLink.setPadding(0, PhosphorTheme.dp(activity, 3), 0, 0);
            jumpLink.setOnClickListener(v -> tabBar.setSelected(ref.targetTab, true));
            erow.addView(jumpLink);
            existingCard.addView(erow);
        }
        tAdv.addView(existingCard, spaced(0, 14));

        final Runnable[] advHereticStatusRefresher = {null};
        // Registry-driven groups (§2.2, §3.2–§3.8)
        for (final AdvancedOptions.Group group : AdvancedOptions.Group.values()) {
            List<AdvancedOptions.Option> groupRows = AdvancedOptions.rowsInGroup(group);
            if (groupRows.isEmpty()) continue;

            LinearLayout groupHeader = new LinearLayout(activity);
            groupHeader.setOrientation(LinearLayout.HORIZONTAL);
            groupHeader.setGravity(Gravity.CENTER_VERTICAL);
            TextView kicker = PhosphorTheme.sectionKicker(activity,
                    group.title + " (" + groupRows.size() + ")");
            groupHeader.addView(kicker, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

            if (group == AdvancedOptions.Group.DIAGNOSTICS) {
                TextView shareLogBtn = PhosphorTheme.pillIndigo(activity, "Share last engine log");
                shareLogBtn.setOnClickListener(v -> host.onShareEngineLog());
                groupHeader.addView(shareLogBtn);
            }

            final LinearLayout groupCard = glassBox();
            if (group.collapsedByDefault) {
                final boolean[] expanded = {false};
                final TextView toggleHint = new TextView(activity);
                toggleHint.setText("Show ▸");
                toggleHint.setTextSize(11f);
                toggleHint.setTypeface(null, Typeface.BOLD);
                toggleHint.setTextColor(PhosphorTheme.INDIGO_LIGHT);
                groupHeader.addView(toggleHint);
                groupCard.setVisibility(View.GONE);
                groupHeader.setOnClickListener(v -> {
                    expanded[0] = !expanded[0];
                    groupCard.setVisibility(expanded[0] ? View.VISIBLE : View.GONE);
                    toggleHint.setText(expanded[0] ? "Hide ▾" : "Show ▸");
                });
                advGroupExpanders.put(group, () -> {
                    if (!expanded[0]) {
                        expanded[0] = true;
                        groupCard.setVisibility(View.VISIBLE);
                        toggleHint.setText("Hide ▾");
                    }
                });
            }
            tAdv.addView(groupHeader, spaced(0, 8));

            for (int ri = 0; ri < groupRows.size(); ri++) {
                final AdvancedOptions.Option opt = groupRows.get(ri);
                if (ri > 0) groupCard.addView(innerDivider());
                if (group == AdvancedOptions.Group.MODEL_QUALITY && "TF_VK_HERETIC_EXPERTS_ONLY".equals(opt.env)) {
                    groupCard.addView(buildAdvancedHereticEditRow(activeModel, activeModelDirFile,
                            hereticSw, advDraftValues, advResetRefreshers, advHereticStatusRefresher));
                    groupCard.addView(innerDivider());
                }
                groupCard.addView(buildAdvancedOptionRow(opt, activeModel, advDraftValues, activeModelDirFile,
                        hereticSw, helpByAnchor, advResetRefreshers, advEditViews, advHereticStatusRefresher));
            }
            tAdv.addView(groupCard, spaced(0, 14));
        }

        // Extra engine flags card (§2.2)
        LinearLayout extraHeader = new LinearLayout(activity);
        extraHeader.setOrientation(LinearLayout.HORIZONTAL);
        extraHeader.setGravity(Gravity.CENTER_VERTICAL);
        extraHeader.addView(PhosphorTheme.sectionKicker(activity, "Extra engine flags"),
                new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        TextView uncheckedChip = PhosphorTheme.pillAmber(activity, "Unchecked");
        uncheckedChip.setTextSize(9.5f);
        extraHeader.addView(uncheckedChip);
        tAdv.addView(extraHeader, spaced(0, 8));

        LinearLayout extraCard = glassBox();
        extraCard.addView(rowSub("One TF_VK_NAME=value per line (blank value unsets). Applied last; not range-checked."));
        final EditText extraFlagsEdit = new EditText(activity);
        extraFlagsEdit.setMinLines(3);
        extraFlagsEdit.setMaxLines(6);
        extraFlagsEdit.setGravity(Gravity.TOP | Gravity.START);
        extraFlagsEdit.setTypeface(Typeface.MONOSPACE);
        extraFlagsEdit.setTextColor(PhosphorTheme.TEXT_PRIMARY);
        extraFlagsEdit.setHintTextColor(PhosphorTheme.TEXT_DIM);
        extraFlagsEdit.setTextSize(12f);
        extraFlagsEdit.setHint("TF_VK_LOGITS_SHA=1");
        extraFlagsEdit.setText(prevExtraFlagsRaw);
        extraFlagsEdit.setPadding(PhosphorTheme.dp(activity, 11), PhosphorTheme.dp(activity, 9),
                PhosphorTheme.dp(activity, 11), PhosphorTheme.dp(activity, 9));
        extraFlagsEdit.setBackground(PhosphorTheme.rounded(activity, PhosphorTheme.SURFACE_INPUT, 12,
                PhosphorTheme.BORDER_HAIRLINE, 1));
        extraCard.addView(extraFlagsEdit, spaced(8, 2));

        // Live warning chip + details when extra flags touch keys owned by existing Settings (§3.8).
        final LinearLayout extraWarnBox = new LinearLayout(activity);
        extraWarnBox.setOrientation(LinearLayout.VERTICAL);
        extraWarnBox.setVisibility(View.GONE);
        TextView ownedWarnChip = PhosphorTheme.pillAmber(activity, "Overrides Settings");
        ownedWarnChip.setTextSize(9.5f);
        extraWarnBox.addView(ownedWarnChip, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        final TextView extraWarnText = new TextView(activity);
        extraWarnText.setTextSize(11f);
        extraWarnText.setTextColor(PhosphorTheme.AMBER);
        extraWarnText.setLineSpacing(PhosphorTheme.dp(activity, 2), 1f);
        extraWarnBox.addView(extraWarnText, spaced(4, 0));
        extraCard.addView(extraWarnBox, spaced(8, 2));

        final Runnable refreshExtraWarnings = () -> {
            AdvancedOptions.ExtraFlagsParse parsed = AdvancedOptions.parseExtraFlags(
                    extraFlagsEdit.getText().toString());
            if (parsed.hasWarnings()) {
                StringBuilder sb = new StringBuilder();
                for (int wi = 0; wi < parsed.warnings.size(); wi++) {
                    if (wi > 0) sb.append('\n');
                    sb.append("• ").append(parsed.warnings.get(wi));
                }
                extraWarnText.setText(sb.toString());
                extraWarnBox.setVisibility(View.VISIBLE);
            } else {
                extraWarnText.setText("");
                extraWarnBox.setVisibility(View.GONE);
            }
        };
        extraFlagsEdit.addTextChangedListener(new TextWatcher() {
            @Override public void beforeTextChanged(CharSequence s, int start, int count, int after) {}
            @Override public void onTextChanged(CharSequence s, int start, int before, int count) {}
            @Override public void afterTextChanged(Editable s) {
                refreshExtraWarnings.run();
            }
        });
        refreshExtraWarnings.run();
        tAdv.addView(extraCard, spaced(0, 14));

        // Bottom Advanced actions: Copy advanced settings + Reset all to defaults (§2.2)
        LinearLayout advActions = new LinearLayout(activity);
        advActions.setOrientation(LinearLayout.VERTICAL);

        TextView copyAdvBtn = PhosphorTheme.ghostButton(activity, "Copy advanced settings");
        copyAdvBtn.setOnClickListener(v -> {
            String lines = AdvancedOptions.formatNonDefaultLines(
                    advDraftValues, extraFlagsEdit.getText().toString(), activeModelDirFile, appFilesDir);
            if (lines.isEmpty()) {
                Toast.makeText(activity, "All advanced settings are at defaults.", Toast.LENGTH_SHORT).show();
                return;
            }
            ClipboardManager cm = (ClipboardManager) activity.getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm != null) {
                cm.setPrimaryClip(ClipData.newPlainText("tritspeed advanced settings", lines));
                Toast.makeText(activity, "Copied non-default advanced settings.", Toast.LENGTH_SHORT).show();
            }
        });
        advActions.addView(copyAdvBtn, spaced(0, 8));

        TextView resetAdvBtn = PhosphorTheme.dangerButton(activity, "Reset all advanced settings to defaults");
        resetAdvBtn.setOnClickListener(v -> PhosphorTheme.showMessageSheet(
                activity,
                "Reset advanced settings?",
                "Clear every experimental override and extra flag back to defaults? Tap Save changes afterwards to apply.",
                null, true,
                PhosphorTheme.SheetAction.ghost("Cancel", null),
                PhosphorTheme.SheetAction.danger("Reset all", () -> {
                    advDraftValues.clear();
                    extraFlagsEdit.setText("");
                    extraFlagsEdit.setError(null);
                    for (Runnable r : advResetRefreshers) r.run();
                    Toast.makeText(activity, "Advanced settings reset — tap Save changes", Toast.LENGTH_SHORT).show();
                })));
        advActions.addView(resetAdvBtn, spaced(0, 8));
        tAdv.addView(advActions, spaced(0, 8));

        // =========================================================================
        // STICKY BOTTOM GLASS BAR: Cancel | Save changes (never clips!)
        // =========================================================================
        screen.addView(PhosphorTheme.divider(activity));
        LinearLayout bottomBar = new LinearLayout(activity);
        bottomBar.setOrientation(LinearLayout.HORIZONTAL);
        bottomBar.setGravity(Gravity.CENTER_VERTICAL);
        bottomBar.setBackgroundColor(PhosphorTheme.SURFACE_GLASS_STRONG);
        bottomBar.setPadding(PhosphorTheme.dp(activity, 16), PhosphorTheme.dp(activity, 12),
                PhosphorTheme.dp(activity, 16), PhosphorTheme.dp(activity, 14));

        TextView cancelBtn = PhosphorTheme.ghostButton(activity, "Cancel");
        cancelBtn.setPadding(PhosphorTheme.dp(activity, 16), PhosphorTheme.dp(activity, 11),
                PhosphorTheme.dp(activity, 16), PhosphorTheme.dp(activity, 11));
        cancelBtn.setOnClickListener(v -> dismiss());
        bottomBar.addView(cancelBtn, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView saveBtn = PhosphorTheme.primaryButton(activity, "Save changes");
        saveBtn.setPadding(PhosphorTheme.dp(activity, 16), PhosphorTheme.dp(activity, 11),
                PhosphorTheme.dp(activity, 16), PhosphorTheme.dp(activity, 11));
        LinearLayout.LayoutParams svlp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1.35f);
        svlp.setMarginStart(PhosphorTheme.dp(activity, 10));
        bottomBar.addView(saveBtn, svlp);
        screen.addView(bottomBar);

        saveBtn.setOnClickListener(v -> {
            // 1. Validate Voice silence
            double seconds;
            try {
                seconds = Double.parseDouble(silenceEdit.getText().toString().replace(',', '.').trim());
            } catch (NumberFormatException e) {
                tabBar.setSelected(1, true);
                silenceEdit.setError("Enter 0.5 to 5.0 seconds");
                silenceEdit.requestFocus();
                return;
            }
            if (!Double.isFinite(seconds) || seconds < 0.5 || seconds > 5.0) {
                tabBar.setSelected(1, true);
                silenceEdit.setError("Enter 0.5 to 5.0 seconds");
                silenceEdit.requestFocus();
                return;
            }

            // 2. Validate Pin %
            int pinPct;
            try {
                pinPct = Integer.parseInt(pinPctEdit.getText().toString().trim());
            } catch (NumberFormatException e) {
                tabBar.setSelected(0, true);
                pinPctEdit.setError("Enter 0 to 80");
                pinPctEdit.requestFocus();
                return;
            }
            if (pinPct < 0 || pinPct > EngineSetup.MAX_PIN_PCT) {
                tabBar.setSelected(0, true);
                pinPctEdit.setError("Enter 0 to 80");
                pinPctEdit.requestFocus();
                return;
            }

            // 3. Validate DRY
            double dryMult;
            try {
                dryMult = Double.parseDouble(dryMultEdit.getText().toString().replace(',', '.').trim());
            } catch (NumberFormatException e) {
                tabBar.setSelected(0, true);
                dryMultEdit.setError("Enter 0.0 to 2.0");
                dryMultEdit.requestFocus();
                return;
            }
            if (!Double.isFinite(dryMult) || dryMult < EngineSetup.MIN_DRY_MULT || dryMult > EngineSetup.MAX_DRY_MULT) {
                tabBar.setSelected(0, true);
                dryMultEdit.setError("Enter 0.0 to 2.0");
                dryMultEdit.requestFocus();
                return;
            }
            int dryAllowed;
            try {
                dryAllowed = Integer.parseInt(dryAllowEdit.getText().toString().trim());
            } catch (NumberFormatException e) {
                tabBar.setSelected(0, true);
                dryAllowEdit.setError("Enter 2 to 64");
                dryAllowEdit.requestFocus();
                return;
            }
            if (dryAllowed < EngineSetup.MIN_DRY_ALLOWED || dryAllowed > EngineSetup.MAX_DRY_ALLOWED) {
                tabBar.setSelected(0, true);
                dryAllowEdit.setError("Enter 2 to 64");
                dryAllowEdit.requestFocus();
                return;
            }

            // 4. Validate Web chars & SearXNG URL
            int webMaxChars;
            try {
                webMaxChars = Integer.parseInt(webCharsEdit.getText().toString().trim());
            } catch (NumberFormatException e) {
                tabBar.setSelected(2, true);
                webCharsEdit.setError("Enter " + WebTools.MIN_MAX_CHARS + " to " + WebTools.MAX_MAX_CHARS);
                webCharsEdit.requestFocus();
                return;
            }
            if (webMaxChars < WebTools.MIN_MAX_CHARS || webMaxChars > WebTools.MAX_MAX_CHARS) {
                tabBar.setSelected(2, true);
                webCharsEdit.setError("Enter " + WebTools.MIN_MAX_CHARS + " to " + WebTools.MAX_MAX_CHARS);
                webCharsEdit.requestFocus();
                return;
            }
            String chosenProv = provValues[provIdx[0]];
            String searxVal = searxEdit.getText().toString().trim();
            if (WebTools.PROVIDER_SEARXNG.equals(chosenProv) && webSw.isChecked() && toolsSw.isChecked()) {
                String serr = WebSecurity.validateSearxngBaseUrl(searxVal);
                if (serr != null) {
                    tabBar.setSelected(2, true);
                    searxEdit.setError(serr);
                    searxEdit.requestFocus();
                    return;
                }
            }

            // 5. Validate Custom Model URL
            String customModelVal = customModelEdit.getText().toString().trim();
            String customModelErr = ModelDownloader.validateCustomBaseUrl(customModelVal);
            if (customModelErr != null) {
                tabBar.setSelected(3, true);
                customModelEdit.setError(customModelErr);
                customModelEdit.requestFocus();
                return;
            }

            // 5b. Validate Advanced options & Extra engine flags
            for (AdvancedOptions.Option opt : AdvancedOptions.ROWS) {
                String val = advDraftValues.get(opt.env);
                String err = AdvancedOptions.validateValue(opt, val);
                if (err != null) {
                    tabBar.setSelected(4, true);
                    Runnable expander = advGroupExpanders.get(opt.group);
                    if (expander != null) expander.run();
                    EditText et = advEditViews.get(opt.env);
                    if (et != null) {
                        et.setError(err);
                        et.requestFocus();
                    }
                    Toast.makeText(activity, err, Toast.LENGTH_LONG).show();
                    return;
                }
            }
            String extraFlagsEntered = extraFlagsEdit.getText().toString().trim();
            AdvancedOptions.ExtraFlagsParse extraParsed = AdvancedOptions.parseExtraFlags(extraFlagsEntered);
            if (extraParsed.hasErrors()) {
                tabBar.setSelected(4, true);
                String errMsg = extraParsed.errors.get(0);
                extraFlagsEdit.setError(errMsg);
                extraFlagsEdit.requestFocus();
                Toast.makeText(activity, errMsg, Toast.LENGTH_LONG).show();
                return;
            }

            // 6. Compute cache MB & 2-bit pack free-space check
            int cacheMb = cacheAutoSw.isChecked()
                    ? 0
                    : Math.min(safeMaxCache, EngineSetup.MIN_CACHE_MB + cacheSeek.getProgress() * 64);
            int chosenExpBits = ternaryModel ? EngineSetup.expertBits(activity) : expValues[expIdx[0]];
            int chosenMaxCtx = ctxValues[ctxIdx[0]];
            String chosenPromptDev = promptValues[promptIdx[0]];
            String chosenDrafter = hasDraftFile ? draftValues[draftIdx[0]] : curDrafter;
            String chosenPace = paceValues[paceIdx[0]];
            int chosenFixedTps = Pace.MIN_FIXED_TPS + paceSeek.getProgress();
            boolean fastMode = (chosenExpBits == 2) && !ternaryModel;
            boolean chosenNpuEff = npuAvail && EngineSetup.PROMPT_NPU.equals(chosenPromptDev);
            int chosenKvExtra = ContextWindow.extraKvMb(chosenMaxCtx, kvBpt);
            int effectiveSafeMax = Math.max(EngineSetup.MIN_CACHE_MB,
                    EngineSetup.safeMaxCacheMb(memInfo[1], memInfo[0], 0, chosenNpuEff, chosenKvExtra));
            if (cacheMb > 0) {
                int saveCap = Math.min(EngineSetup.MAX_CACHE_MB, Math.max(effectiveSafeMax, curCachePref));
                cacheMb = Math.min(cacheMb, saveCap);
            }

            boolean packWas = EngineSetup.packOn(activity);
            boolean pack = ternaryModel ? packWas : packSw.isChecked();
            String modelDir = EngineSetup.modelPath(activity);
            if (pack && !packWas) {
                long free = modelDir == null ? 0 : new File(modelDir).getUsableSpace();
                if (free < EngineSetup.PACK_FREE_BYTES) {
                    tabBar.setSelected(0, true);
                    Toast.makeText(activity, "Packed experts need 12 GB of free storage; this phone has "
                            + (free >> 30) + " GB free.", Toast.LENGTH_LONG).show();
                    return;
                }
            }

            // 7. Detect changes & persist all preferences
            String sysEntered = systemEdit.getText().toString();
            boolean sysEdited = !sysEntered.equals(currentDefaultSys);
            String chosenDefEff = effortValues[effortSeg.getSelected()];

            boolean prevTools = prefs.getBoolean(AgentTools.PREF, true);
            boolean prevWeb = WebTools.enabledPref(activity);
            boolean prevLibrary = LibraryIndex.enabledPref(activity);
            int prevExpBits = EngineSetup.expertBits(activity);
            String prevPromptDev = EngineSetup.promptDevice(activity);
            boolean placementOrPrecisionChanged = chosenExpBits != prevExpBits || !chosenPromptDev.equals(prevPromptDev);
            boolean chatChanged = (sysEdited && !sysEntered.equals(prefs.getString("system_text", currentDefaultSys)))
                    || (!sysEdited && prefs.getBoolean("system_text_custom", false))
                    || placementOrPrecisionChanged
                    || toolsSw.isChecked() != prevTools
                    || webSw.isChecked() != prevWeb
                    || librarySw.isChecked() != prevLibrary;
            AdvancedOptions.Plan prevAdvPlan = AdvancedOptions.buildPlan(
                    prevAdvOverrides, prevExtraFlagsRaw, activeModelDirFile, appFilesDir, null);
            AdvancedOptions.Plan nextAdvPlan = AdvancedOptions.buildPlan(
                    advDraftValues, extraFlagsEntered, activeModelDirFile, appFilesDir, null);
            boolean advOpenChanged = !prevAdvPlan.openLoadSigHash.equals(nextAdvPlan.openLoadSigHash);
            boolean advAnswerChanged = !prevAdvPlan.answerChangeHash.equals(nextAdvPlan.answerChangeHash);
            boolean advChanged = !prevAdvOverrides.equals(advDraftValues)
                    || !prevExtraFlagsRaw.trim().equals(extraFlagsEntered)
                    || advOpenChanged || advAnswerChanged;

            boolean engineEnvChanged = cacheMb != EngineSetup.cacheMbPref(activity)
                    || chosenMaxCtx != EngineSetup.maxCtx(activity)
                    || !chosenDrafter.equals(EngineSetup.drafter(activity))
                    || pinSw.isChecked() != EngineSetup.pinEnabled(activity)
                    || pinPct != EngineSetup.pinPct(activity)
                    || top6Sw.isChecked() != EngineSetup.top6(activity)
                    || hereticSw.isChecked() != EngineSetup.hereticOn(activity)
                    || drySw.isChecked() != EngineSetup.dryEnabled(activity)
                    || Math.abs(dryMult - EngineSetup.dryMultiplier(activity)) > 1e-4
                    || dryAllowed != EngineSetup.dryAllowedLength(activity)
                    || advChanged;

            int newStateCapMb = StateStore.CAP_MB_CHOICES[stateCapIdx[0]];
            int ms = (int) Math.round(seconds * 1000.0);
            float chosenRate = SpeechText.clampSpeechRate(0.7f + rateSeek.getProgress() * 0.1f);
            String chosenVoiceName = (voiceIdx[0] >= 0 && voiceIdx[0] < voiceNamesList.size())
                    ? voiceNamesList.get(voiceIdx[0]) : curVoiceName;

            prefs.edit()
                    .putBoolean("system_text_custom", sysEdited)
                    .putString("system_text", sysEntered)
                    .putInt("voice_silence_ms", ms)
                    .putBoolean("voice_short_answers", shortSpokenSw.isChecked())
                    .putFloat("voice_speech_rate", chosenRate)
                    .putString("voice_tts_name", chosenVoiceName)
                    .putBoolean("fast_mode_q2", fastMode)
                    .putInt(EngineSetup.PREF_EXPERT_BITS, chosenExpBits)
                    .putInt(EngineSetup.PREF_MAX_CTX, chosenMaxCtx)
                    .putInt(StateStore.PREF_CAP_MB, newStateCapMb)
                    .putString(EngineSetup.PREF_PROMPT_DEVICE, chosenPromptDev)
                    .putString(EngineSetup.PREF_DRAFTER, chosenDrafter)
                    .putBoolean(EngineSetup.PREF_SHOW_SPEED, speedSw.isChecked())
                    .putBoolean(EngineSetup.PREF_COOL_MODE, coolSw.isChecked())
                    .putString(EngineSetup.PREF_PACE_MODE, chosenPace)
                    .putInt(EngineSetup.PREF_PACE_FIXED_TPS, chosenFixedTps)
                    .putInt(EngineSetup.PREF_CACHE_MB, cacheMb)
                    .putBoolean(EngineSetup.PREF_PIN_ENABLED, pinSw.isChecked())
                    .putInt(EngineSetup.PREF_PIN_PCT, pinPct)
                    .putBoolean(EngineSetup.PREF_TOP6, top6Sw.isChecked())
                    .putBoolean(EngineSetup.PREF_HERETIC, hereticSw.isChecked())
                    .putString(EngineSetup.PREF_DEFAULT_EFFORT, chosenDefEff)
                    .putBoolean(EngineSetup.PREF_DRY_ENABLED, drySw.isChecked())
                    .putFloat(EngineSetup.PREF_DRY_MULT, (float) dryMult)
                    .putInt(EngineSetup.PREF_DRY_ALLOWED, dryAllowed)
                    .putBoolean(AgentTools.PREF, toolsSw.isChecked())
                    .putBoolean(LibraryIndex.PREF_ENABLED, librarySw.isChecked())
                    .putBoolean(WebTools.PREF_ENABLED, webSw.isChecked())
                    .putBoolean(WebTools.PREF_AUTO_FETCH_TOP, autoFetchSw.isChecked())
                    .putBoolean(WebTools.PREF_WIFI_ONLY, wifiOnlySw.isChecked())
                    .putBoolean(WebTools.PREF_STRICT_AFTER_LOOKUP, webStrictSw.isChecked())
                    .putString(WebTools.PREF_PROVIDER, chosenProv)
                    .putInt(WebTools.PREF_MAX_CHARS, webMaxChars)
                    .putString(WebTools.PREF_SEARXNG_URL, searxVal)
                    .apply();

            if (activeModel != null && cacheTouched[0]) {
                EngineSetup.setCacheMbForModel(activity, activeModel.id, cacheMb);
            }
            AdvancedOptions.saveAll(prefs, advDraftValues, extraFlagsEntered);
            if (placementOrPrecisionChanged) {
                EngineSetup.invalidateGpuCheck(activity);
            }
            ModelDownloader.setCustomBaseUrl(activity, customModelVal);
            String braveEntered = braveEdit.getText().toString().trim();
            if (!braveEntered.isEmpty()) {
                SecurePrefs.putSecret(activity, SecurePrefs.KEY_BRAVE_API, braveEntered);
            }

            voice.silenceMillis(ms);
            voice.speechRate(chosenRate);
            voice.preferredVoiceName(chosenVoiceName);

            boolean serverToggledOn = false;
            if (serverSw.isChecked() != ServerMode.on(activity)) {
                ServerMode.setOn(activity, serverSw.isChecked());
                serverToggledOn = serverSw.isChecked();
            }

            SaveResult res = new SaveResult(
                    fastMode, ternaryModel, chosenExpBits, chosenMaxCtx, curMaxCtx,
                    newStateCapMb, curStateCapMb, chatChanged, engineEnvChanged,
                    advOpenChanged, advAnswerChanged,
                    serverToggledOn, pack != packWas, pack, modelDir);
            dismiss();
            host.onSettingsSaved(res);
        });

        dialog = PhosphorTheme.createFullScreenDialog(activity, screen);
        dialog.setOnDismissListener(d -> {
            dismissed = true;
            voice.resumeAfterSettings();
        });
        dialog.show();
    }

    void dismiss() {
        if (dialog != null && dialog.isShowing()) dialog.dismiss();
    }

    private Map<String, String> loadAdvancedHelpEntries() {
        try (InputStream in = activity.getResources().openRawResource(R.raw.help)) {
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] buf = new byte[4096];
            int n;
            while ((n = in.read(buf)) >= 0) bos.write(buf, 0, n);
            return AdvancedOptions.parseHelpEntries(new String(bos.toByteArray(), StandardCharsets.UTF_8));
        } catch (Exception ignored) {
            return java.util.Collections.emptyMap();
        }
    }

    private String existingSettingCurrentValue(String id, SharedPreferences prefs,
                                               ModelCatalog.ModelEntry activeModel,
                                               boolean ternaryModel, int curMaxCtx) {
        switch (id) {
            case "expert_bits":
                return ternaryModel ? "Ternary pack (2-bit hidden)" : (EngineSetup.expertBits(activity) + "-bit");
            case "prompt_device": {
                String d = EngineSetup.promptDevice(activity);
                boolean bodyOn = EngineSetup.ternaryBodyPackFile(activity) != null;
                if (bodyOn && EngineSetup.PROMPT_NPU.equals(d)) return "NPU (forced GPU by ternary body)";
                return d.toUpperCase(Locale.US);
            }
            case "max_ctx":
                return ContextWindow.formatCount(curMaxCtx);
            case "default_effort":
                return EngineSetup.defaultReasoningEffort(activity);
            case "cool_mode":
                return EngineSetup.coolMode(activity) ? "On" : "Off";
            case "pace_mode": {
                String pm = EngineSetup.paceMode(activity);
                return Pace.MODE_FIXED.equals(pm) ? ("Fixed " + EngineSetup.paceFixedTps(activity) + " tok/s") : pm;
            }
            case "drafter":
                return EngineSetup.draftingOn(activity) ? "On" : "Off";
            case "cache_mb": {
                int mb = EngineSetup.cacheMbForModel(activity, activeModel);
                return mb == 0 ? "Auto" : (mb + " MB");
            }
            case "pin_experts":
                return EngineSetup.pinEnabled(activity) ? ("On (" + EngineSetup.pinPct(activity) + "%)") : "Off";
            case "heretic":
                return EngineSetup.resolvePack(activity).edit.oneLineStatus();
            case "top6":
                return EngineSetup.top6(activity) ? "On (6 of 8)" : "Off (8 of 8)";
            case "dry":
                return EngineSetup.dryEnabled(activity)
                        ? String.format(Locale.US, "On (%.2f / %d)",
                                EngineSetup.dryMultiplier(activity), EngineSetup.dryAllowedLength(activity))
                        : "Off";
            case "web_strict":
                return WebTools.strictAfterLookup(activity) ? "On" : "Off";
            default:
                return "—";
        }
    }

    private static int packPartColor(EngineSetup.PartState part) {
        if (part == null) return PhosphorTheme.TEXT_MUTED;
        switch (part.status) {
            case ON: return PhosphorTheme.EMERALD;
            case REFUSED:
            case UNREADABLE: return PhosphorTheme.DANGER_TEXT;
            case NOT_FOUND: return PhosphorTheme.AMBER;
            default: return PhosphorTheme.TEXT_MUTED;
        }
    }

    private static EngineSetup.PartState packPartForEnv(EngineSetup.PackResolution res, String env) {
        if (res == null || env == null) return null;
        if ("TF_VK_TERNARY_BODY".equals(env)) return res.body;
        if ("TF_VK_LORA".equals(env)) return res.lora;
        if ("TF_VK_ROUTER_OVERRIDE".equals(env)) return res.router;
        return null;
    }

    private LinearLayout buildAdvancedHereticEditRow(final ModelCatalog.ModelEntry activeModel,
                                                     final File modelDir,
                                                     final PhosphorTheme.PhosphorSwitch engineHereticSw,
                                                     final Map<String, String> draftValues,
                                                     final List<Runnable> resetRefreshers,
                                                     final Runnable[] statusRefresherOut) {
        LinearLayout box = new LinearLayout(activity);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(0, PhosphorTheme.dp(activity, 5), 0, PhosphorTheme.dp(activity, 6));

        LinearLayout top = new LinearLayout(activity);
        top.setOrientation(LinearLayout.HORIZONTAL);
        top.setGravity(Gravity.CENTER_VERTICAL);
        top.addView(rowTitle("Heretic edit"), new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        TextView chip = PhosphorTheme.pillAmber(activity, "Changes answers");
        chip.setTextSize(9.5f);
        LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        clp.setMarginEnd(PhosphorTheme.dp(activity, 8));
        top.addView(chip, clp);

        final PhosphorTheme.PhosphorSwitch advHereticSw = new PhosphorTheme.PhosphorSwitch(
                activity, engineHereticSw.isChecked(), true);
        top.addView(advHereticSw);
        box.addView(top);

        box.addView(rowSub("Directional refusal-removal edit pack (heretic_experts.tshe); on by default for Twinplane, off for Sinkguard."));

        final TextView liveStatus = new TextView(activity);
        liveStatus.setTextSize(11f);
        liveStatus.setTypeface(Typeface.MONOSPACE);
        Runnable refreshStatus = () -> {
            EngineSetup.PackResolution pr = EngineSetup.resolvePack(
                    activeModel, modelDir, false, advHereticSw.isChecked(), draftValues);
            liveStatus.setText(pr.edit.oneLineStatus());
            liveStatus.setTextColor(packPartColor(pr.edit));
        };
        refreshStatus.run();
        if (statusRefresherOut != null && statusRefresherOut.length > 0) {
            statusRefresherOut[0] = refreshStatus;
        }
        box.addView(liveStatus, spaced(3, 2));

        TextView envTv = new TextView(activity);
        envTv.setText("TF_VK_HERETIC_EDIT  ·  read at open (synced with Engine tab)");
        envTv.setTextSize(10.5f);
        envTv.setTypeface(Typeface.MONOSPACE);
        envTv.setTextColor(PhosphorTheme.TEXT_DIM);
        box.addView(envTv, spaced(0, 2));

        advHereticSw.setOnToggleListener(on -> {
            engineHereticSw.setCheckedSilently(on);
            refreshStatus.run();
        });
        engineHereticSw.setOnToggleListener(on -> {
            advHereticSw.setCheckedSilently(on);
            refreshStatus.run();
        });
        resetRefreshers.add(refreshStatus);
        return box;
    }

    private LinearLayout buildAdvancedOptionRow(final AdvancedOptions.Option opt,
                                                final ModelCatalog.ModelEntry activeModel,
                                                final Map<String, String> draftValues,
                                                final File modelDir,
                                                final PhosphorTheme.PhosphorSwitch hereticSw,
                                                final Map<String, String> helpByAnchor,
                                                final List<Runnable> resetRefreshers,
                                                final Map<String, EditText> editViews,
                                                final Runnable[] hereticStatusRefresher) {
        LinearLayout box = new LinearLayout(activity);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(0, PhosphorTheme.dp(activity, 5), 0, PhosphorTheme.dp(activity, 6));

        // Top line: modified dot + title + label chip + help "?" pill
        LinearLayout top = new LinearLayout(activity);
        top.setOrientation(LinearLayout.HORIZONTAL);
        top.setGravity(Gravity.CENTER_VERTICAL);

        final View modDot = new View(activity);
        int dotColor = opt.label == AdvancedOptions.Label.CHANGES_ANSWERS
                ? PhosphorTheme.AMBER
                : (opt.label == AdvancedOptions.Label.DIAGNOSTIC ? PhosphorTheme.INDIGO_LIGHT : PhosphorTheme.EMERALD);
        modDot.setBackground(PhosphorTheme.circle(dotColor, 0, 0));
        LinearLayout.LayoutParams dlp = new LinearLayout.LayoutParams(
                PhosphorTheme.dp(activity, 7), PhosphorTheme.dp(activity, 7));
        dlp.setMarginEnd(PhosphorTheme.dp(activity, 6));
        modDot.setVisibility(opt.isModified(draftValues.get(opt.env)) ? View.VISIBLE : View.GONE);
        top.addView(modDot, dlp);

        TextView titleTv = rowTitle(opt.title);
        top.addView(titleTv, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView chip;
        if (opt.label == AdvancedOptions.Label.EXACT) {
            chip = PhosphorTheme.pillEmerald(activity, opt.label.chipText);
        } else if (opt.label == AdvancedOptions.Label.CHANGES_ANSWERS) {
            chip = PhosphorTheme.pillAmber(activity, opt.label.chipText);
        } else {
            chip = PhosphorTheme.pillIndigo(activity, opt.label.chipText);
        }
        chip.setTextSize(9.5f);
        LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        clp.setMarginStart(PhosphorTheme.dp(activity, 6));
        top.addView(chip, clp);

        final String helpText = helpByAnchor.get(opt.helpAnchor);
        if (helpText != null && !helpText.isEmpty()) {
            TextView qBtn = PhosphorTheme.circleIconBtn(activity, "?", 22);
            qBtn.setTextSize(11f);
            LinearLayout.LayoutParams qlp = new LinearLayout.LayoutParams(
                    PhosphorTheme.dp(activity, 22), PhosphorTheme.dp(activity, 22));
            qlp.setMarginStart(PhosphorTheme.dp(activity, 6));
            qBtn.setOnClickListener(v -> PhosphorTheme.showMessageSheet(
                    activity, opt.title,
                    helpText.replace("**", "") + "\n\nEnv: " + opt.env + " (" + opt.readAt.name() + ")",
                    null, true, PhosphorTheme.SheetAction.primary("OK", null)));
            top.addView(qBtn, qlp);
        }
        box.addView(top);

        // Explainer
        box.addView(rowSub(opt.explainer));

        // Default + status line
        TextView metaTv = rowSub("Default: " + opt.defaultDisplay + "  ·  " + opt.status);
        metaTv.setTextSize(11f);
        metaTv.setTextColor(PhosphorTheme.TEXT_SECONDARY);
        box.addView(metaTv, spaced(2, 2));

        // Env var name in small monospace text
        TextView envTv = new TextView(activity);
        envTv.setText(opt.env + "  ·  read at " + opt.readAt.name().toLowerCase(Locale.US));
        envTv.setTextSize(10.5f);
        envTv.setTypeface(Typeface.MONOSPACE);
        envTv.setTextColor(PhosphorTheme.TEXT_DIM);
        box.addView(envTv, spaced(0, 6));

        // Control based on Kind
        final String initial = draftValues.containsKey(opt.env) ? draftValues.get(opt.env) : opt.defaultValue;
        if (opt.kind == AdvancedOptions.Kind.BOOL || opt.kind == AdvancedOptions.Kind.TRACE_FILE) {
            final String[] vals = {AdvancedOptions.ENGINE_DEFAULT, "1", "0"};
            final String[] labels = {"Default", "On (1)", "Off (0)"};
            final int[] sel = {0};
            for (int i = 0; i < vals.length; i++) if (vals[i].equals(initial)) sel[0] = i;
            final TextView valTv = rowSub(labels[sel[0]]);
            LinearLayout pill = PhosphorTheme.pickerValuePill(activity, valTv);
            pill.setOnClickListener(v -> PhosphorTheme.showOptionSheet(activity, opt.title, labels, null, sel[0], which -> {
                sel[0] = which;
                valTv.setText(labels[which]);
                if (which == 0) draftValues.remove(opt.env);
                else draftValues.put(opt.env, vals[which]);
                modDot.setVisibility(opt.isModified(draftValues.get(opt.env)) ? View.VISIBLE : View.GONE);
                if ("TF_VK_HERETIC_EXPERTS_ONLY".equals(opt.env)
                        && hereticStatusRefresher != null && hereticStatusRefresher[0] != null) {
                    hereticStatusRefresher[0].run();
                }
            }));
            LinearLayout.LayoutParams plp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            box.addView(pill, plp);
            resetRefreshers.add(() -> {
                sel[0] = 0;
                valTv.setText(labels[0]);
                modDot.setVisibility(View.GONE);
            });
        } else if (opt.kind == AdvancedOptions.Kind.ENUM) {
            final String[] vals = new String[opt.enumValues.size() + 1];
            final String[] labels = new String[opt.enumValues.size() + 1];
            vals[0] = AdvancedOptions.ENGINE_DEFAULT;
            labels[0] = "Default";
            for (int i = 0; i < opt.enumValues.size(); i++) {
                vals[i + 1] = opt.enumValues.get(i);
                labels[i + 1] = opt.enumValues.get(i);
            }
            final int[] sel = {0};
            for (int i = 0; i < vals.length; i++) if (vals[i].equals(initial)) sel[0] = i;
            final TextView valTv = rowSub(labels[sel[0]]);
            LinearLayout pill = PhosphorTheme.pickerValuePill(activity, valTv);
            pill.setOnClickListener(v -> PhosphorTheme.showOptionSheet(activity, opt.title, labels, null, sel[0], which -> {
                sel[0] = which;
                valTv.setText(labels[which]);
                if (which == 0) draftValues.remove(opt.env);
                else draftValues.put(opt.env, vals[which]);
                modDot.setVisibility(opt.isModified(draftValues.get(opt.env)) ? View.VISIBLE : View.GONE);
                if ("TF_VK_HERETIC_EXPERTS_ONLY".equals(opt.env)
                        && hereticStatusRefresher != null && hereticStatusRefresher[0] != null) {
                    hereticStatusRefresher[0].run();
                }
            }));
            box.addView(pill, new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));
            resetRefreshers.add(() -> {
                sel[0] = 0;
                valTv.setText(labels[0]);
                modDot.setVisibility(View.GONE);
            });
        } else if (opt.kind == AdvancedOptions.Kind.PATH_FROM_MODEL_FOLDER) {
            final TextView livePackStatus = new TextView(activity);
            livePackStatus.setTextSize(11f);
            livePackStatus.setTypeface(Typeface.MONOSPACE);
            final Runnable refreshPackStatus = () -> {
                EngineSetup.PackResolution pr = EngineSetup.resolvePack(
                        activeModel, modelDir, false, hereticSw.isChecked(), draftValues);
                EngineSetup.PartState part = packPartForEnv(pr, opt.env);
                if (part != null) {
                    livePackStatus.setText(part.oneLineStatus());
                    livePackStatus.setTextColor(packPartColor(part));
                    livePackStatus.setVisibility(View.VISIBLE);
                } else {
                    livePackStatus.setVisibility(View.GONE);
                }
            };
            refreshPackStatus.run();
            box.addView(livePackStatus, spaced(0, 5));

            List<String> files = AdvancedOptions.listModelFolderFiles(modelDir, opt.fileHint);
            final List<String> valsList = new ArrayList<>();
            final List<String> labelsList = new ArrayList<>();
            valsList.add(AdvancedOptions.ENGINE_DEFAULT);
            labelsList.add("Default");
            valsList.add(AdvancedOptions.OFF_SENTINEL);
            labelsList.add("Off (unset)");
            for (String fn : files) {
                valsList.add(fn);
                labelsList.add(fn);
            }
            if (initial != null && !initial.isEmpty() && !valsList.contains(initial)) {
                valsList.add(initial);
                labelsList.add(initial);
            }
            final String[] vals = valsList.toArray(new String[0]);
            final String[] labels = labelsList.toArray(new String[0]);
            final int[] sel = {0};
            for (int i = 0; i < vals.length; i++) if (vals[i].equals(initial)) sel[0] = i;
            final TextView valTv = rowSub(labels[sel[0]]);
            LinearLayout pill = PhosphorTheme.pickerValuePill(activity, valTv);
            pill.setOnClickListener(v -> PhosphorTheme.showOptionSheet(activity, opt.title, labels, null, sel[0], which -> {
                sel[0] = which;
                valTv.setText(labels[which]);
                if (which == 0) draftValues.remove(opt.env);
                else draftValues.put(opt.env, vals[which]);
                modDot.setVisibility(opt.isModified(draftValues.get(opt.env)) ? View.VISIBLE : View.GONE);
                refreshPackStatus.run();
            }));
            box.addView(pill, new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT));
            resetRefreshers.add(() -> {
                sel[0] = 0;
                valTv.setText(labels[0]);
                modDot.setVisibility(View.GONE);
                refreshPackStatus.run();
            });
        } else {
            int inputType = InputType.TYPE_CLASS_TEXT;
            String hint = "Default (" + opt.defaultDisplay + ")";
            if (opt.kind == AdvancedOptions.Kind.INT) {
                inputType = InputType.TYPE_CLASS_NUMBER;
                hint = "Default (" + (int) opt.minNum + "–" + (int) opt.maxNum + ")";
            } else if (opt.kind == AdvancedOptions.Kind.FLOAT) {
                inputType = InputType.TYPE_CLASS_NUMBER | InputType.TYPE_NUMBER_FLAG_DECIMAL;
                hint = String.format(Locale.US, "Default (%.2f–%.2f)", opt.minNum, opt.maxNum);
            } else if (!opt.fileHint.isEmpty()) {
                hint = "Default (" + opt.fileHint + ")";
            }
            final EditText et = glassInput(hint, initial == null ? "" : initial, inputType);
            et.setTypeface(Typeface.MONOSPACE);
            et.setTextSize(12f);
            et.addTextChangedListener(new TextWatcher() {
                @Override public void beforeTextChanged(CharSequence s, int start, int count, int after) {}
                @Override public void onTextChanged(CharSequence s, int start, int before, int count) {}
                @Override public void afterTextChanged(Editable s) {
                    String t = s == null ? "" : s.toString().trim();
                    if (t.isEmpty()) draftValues.remove(opt.env);
                    else draftValues.put(opt.env, t);
                    modDot.setVisibility(opt.isModified(draftValues.get(opt.env)) ? View.VISIBLE : View.GONE);
                }
            });
            editViews.put(opt.env, et);
            box.addView(et, spaced(0, 2));
            resetRefreshers.add(() -> {
                et.setText("");
                et.setError(null);
                modDot.setVisibility(View.GONE);
            });
        }
        return box;
    }

    private LinearLayout glassBox() {
        LinearLayout card = new LinearLayout(activity);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setBackground(PhosphorTheme.glassCard(activity, 18));
        card.setPadding(PhosphorTheme.dp(activity, 14), PhosphorTheme.dp(activity, 12),
                PhosphorTheme.dp(activity, 14), PhosphorTheme.dp(activity, 12));
        return card;
    }

    private LinearLayout actionRowCard(String title, String sub, String actionLabel, Runnable onClick) {
        LinearLayout card = glassBox();
        card.addView(actionRowInner(title, sub, actionLabel, onClick));
        return card;
    }

    private LinearLayout actionRowInner(String title, String sub, String actionLabel, Runnable onClick) {
        LinearLayout row = new LinearLayout(activity);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.setPadding(0, PhosphorTheme.dp(activity, 4), 0, PhosphorTheme.dp(activity, 4));
        LinearLayout col = new LinearLayout(activity);
        col.setOrientation(LinearLayout.VERTICAL);
        col.addView(rowTitle(title));
        if (sub != null && !sub.isEmpty()) col.addView(rowSub(sub));
        row.addView(col, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        TextView act = new TextView(activity);
        act.setText(actionLabel);
        act.setTextSize(12f);
        act.setTypeface(null, Typeface.BOLD);
        act.setTextColor(PhosphorTheme.INDIGO_LIGHT);
        LinearLayout.LayoutParams alp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        alp.setMarginStart(PhosphorTheme.dp(activity, 8));
        row.addView(act, alp);
        row.setOnClickListener(v -> onClick.run());
        return row;
    }

    private LinearLayout pickerRow(String title, TextView valueView, Runnable onPick) {
        LinearLayout row = new LinearLayout(activity);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.setPadding(0, PhosphorTheme.dp(activity, 7), 0, PhosphorTheme.dp(activity, 7));
        TextView titleView = rowTitle(title);
        LinearLayout.LayoutParams tlp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        tlp.setMarginEnd(PhosphorTheme.dp(activity, 10));
        row.addView(titleView, tlp);
        row.addView(PhosphorTheme.pickerValuePill(activity, valueView));
        row.setOnClickListener(v -> onPick.run());
        return row;
    }

    private LinearLayout switchRow(String title, String sub, PhosphorTheme.PhosphorSwitch sw) {
        LinearLayout row = new LinearLayout(activity);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.setPadding(0, PhosphorTheme.dp(activity, 4), 0, PhosphorTheme.dp(activity, 6));
        LinearLayout col = new LinearLayout(activity);
        col.setOrientation(LinearLayout.VERTICAL);
        col.addView(rowTitle(title));
        if (sub != null && !sub.isEmpty()) col.addView(rowSub(sub));
        LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        clp.setMarginEnd(PhosphorTheme.dp(activity, 10));
        row.addView(col, clp);
        row.addView(sw);
        return row;
    }

    private TextView rowTitle(String text) {
        TextView tv = new TextView(activity);
        tv.setText(text);
        tv.setTextSize(13.5f);
        tv.setTypeface(null, Typeface.BOLD);
        tv.setTextColor(PhosphorTheme.TEXT_BODY);
        return tv;
    }

    private TextView rowSub(String text) {
        TextView tv = new TextView(activity);
        tv.setText(text);
        tv.setTextSize(11.5f);
        tv.setTextColor(PhosphorTheme.TEXT_MUTED);
        tv.setLineSpacing(PhosphorTheme.dp(activity, 2), 1f);
        return tv;
    }

    private TextView fieldLabel(String text) {
        TextView tv = new TextView(activity);
        tv.setText(text);
        tv.setTextSize(11.5f);
        tv.setTypeface(null, Typeface.BOLD);
        tv.setTextColor(PhosphorTheme.TEXT_SECONDARY);
        return tv;
    }

    private EditText glassInput(String hint, String value, int inputType) {
        EditText et = new EditText(activity);
        et.setHint(hint);
        et.setText(value);
        et.setTextColor(PhosphorTheme.TEXT_PRIMARY);
        et.setHintTextColor(PhosphorTheme.TEXT_DIM);
        et.setTextSize(13f);
        et.setSingleLine(true);
        et.setInputType(inputType);
        et.setPadding(PhosphorTheme.dp(activity, 11), PhosphorTheme.dp(activity, 9),
                PhosphorTheme.dp(activity, 11), PhosphorTheme.dp(activity, 9));
        et.setBackground(PhosphorTheme.rounded(activity, PhosphorTheme.SURFACE_INPUT, 12,
                PhosphorTheme.BORDER_HAIRLINE, 1));
        return et;
    }

    private SeekBar styledSeek(int max, int progress) {
        SeekBar sb = new SeekBar(activity);
        sb.setMax(max);
        sb.setProgress(progress);
        sb.setProgressTintList(ColorStateList.valueOf(PhosphorTheme.INDIGO));
        sb.setThumbTintList(ColorStateList.valueOf(PhosphorTheme.TEXT_PRIMARY));
        return sb;
    }

    private View innerDivider() {
        View v = PhosphorTheme.divider(activity);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 1);
        lp.topMargin = PhosphorTheme.dp(activity, 6);
        lp.bottomMargin = PhosphorTheme.dp(activity, 4);
        v.setLayoutParams(lp);
        return v;
    }

    private LinearLayout.LayoutParams spaced(int topDp, int bottomDp) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.topMargin = PhosphorTheme.dp(activity, topDp);
        lp.bottomMargin = PhosphorTheme.dp(activity, bottomDp);
        return lp;
    }

    private static final class SimpleSeekListener implements SeekBar.OnSeekBarChangeListener {
        private final java.util.function.IntConsumer onChange;
        SimpleSeekListener(java.util.function.IntConsumer onChange) { this.onChange = onChange; }
        @Override public void onProgressChanged(SeekBar sb, int p, boolean user) { onChange.accept(p); }
        @Override public void onStartTrackingTouch(SeekBar sb) {}
        @Override public void onStopTrackingTouch(SeekBar sb) {}
    }
}
