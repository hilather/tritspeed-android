package com.thinkoff.tensorfold;

import android.app.ActivityManager;
import android.app.Dialog;
import android.content.Context;
import android.content.res.ColorStateList;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.Handler;
import android.os.Looper;
import android.os.StatFs;
import android.text.InputType;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.HorizontalScrollView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;

/**
 * Full-screen true-black Phosphor OLED Model Manager and smoked-glass quick model switcher.
 * Renders one card per visible model from {@link ModelCatalog}, shows live storage headroom
 * and RAM headroom bar with Free RAM, supports LAN HTTP and HTTPS manifest/base URLs
 * (no default host baked in), local folder import + adb push rescan, resumable foreground
 * downloads with pause/cancel, per-model delete, verify, and model switching.
 */
final class ModelManagerDialog {
    interface Host {
        EngineCaps caps();
        boolean isBusy();
        ExecutorService ioExecutor();
        void onSwitchModel(ModelCatalog.ModelEntry target);
        void onDeleteModel(ModelCatalog.ModelEntry target, Runnable onDone);
        void onStartDownload(ModelCatalog.ModelEntry target, ModelDownloader.Listener listener);
        void onPauseDownload();
        void onCancelDownload();
        void onImportFolder(ModelCatalog.ModelEntry target);
        void onVerifyModel(ModelCatalog.ModelEntry target);
        void onCatalogChanged();
        default int activeWindow() { return 4096; }
        default void onFreeRam() {}
    }

    private ModelManagerDialog() {}

    /** Compact Phosphor OLED smoked-glass quick-switcher opened from the chat header model pill. */
    static void showQuickSwitcher(Context ctx, Host host) {
        if (host.isBusy()) {
            Toast.makeText(ctx, "Wait for the current reply to finish before switching models.", Toast.LENGTH_SHORT).show();
            return;
        }
        EngineCaps caps = host.caps();
        List<ModelCatalog.ModelEntry> visible = ModelCatalog.visibleEntries(ctx, caps);
        ModelCatalog.ModelEntry active = ModelCatalog.activeModel(ctx, caps);
        File ext = ctx.getExternalFilesDir(null);

        final List<ModelCatalog.ModelEntry> installed = new ArrayList<>();
        for (ModelCatalog.ModelEntry e : visible) {
            if (ModelCatalog.isInstalled(ext, e)) installed.add(e);
        }

        if (installed.isEmpty()) {
            show(ctx, host);
            return;
        }

        String[] labels = new String[installed.size()];
        String[] subs = new String[installed.size()];
        int selectedIdx = -1;
        for (int i = 0; i < installed.size(); i++) {
            ModelCatalog.ModelEntry e = installed.get(i);
            boolean cur = active != null && e.id.equals(active.id);
            if (cur) selectedIdx = i;
            labels[i] = e.name;
            String cacheNote = e.recommendedCacheMb > 0
                    ? ("cache " + e.recommendedCacheMb + " MB")
                    : "auto cache";
            String sz = ModelCatalog.formatSizeSummary(ModelCatalog.modelDir(ext, e), e);
            subs[i] = e.packKind.label + " · " + sz + " · " + cacheNote;
        }

        PhosphorTheme.showOptionSheet(
                ctx,
                "Switch model",
                "Installed on this phone",
                labels,
                subs,
                selectedIdx,
                which -> {
                    if (which >= 0 && which < installed.size()) {
                        ModelCatalog.ModelEntry picked = installed.get(which);
                        if (active == null || !picked.id.equals(active.id)) {
                            host.onSwitchModel(picked);
                        }
                    }
                },
                PhosphorTheme.SheetAction.ghost("Manage models (download, import, source)…", () -> show(ctx, host))
        );
    }

    /** Full-screen true-black Phosphor OLED Model Manager. */
    static void show(Context ctx, Host host) {
        final Handler ui = new Handler(Looper.getMainLooper());
        final boolean[] dismissed = {false};
        final Dialog[] dialogRef = new Dialog[1];

        LinearLayout screen = new LinearLayout(ctx);
        screen.setOrientation(LinearLayout.VERTICAL);
        screen.setBackgroundColor(PhosphorTheme.BG_CANVAS);

        File extInit = ctx.getExternalFilesDir(null);
        TextView diskFreePill = PhosphorTheme.pillEmerald(ctx, formatFreeDisk(extInit));
        screen.addView(PhosphorTheme.buildScreenTopBar(ctx, "Models", () -> {
            if (dialogRef[0] != null) dialogRef[0].dismiss();
        }, diskFreePill));
        screen.addView(PhosphorTheme.divider(ctx));

        ScrollView scroller = new ScrollView(ctx);
        scroller.setVerticalScrollBarEnabled(false);
        scroller.setBackgroundColor(PhosphorTheme.BG_CANVAS);

        LinearLayout body = new LinearLayout(ctx);
        body.setOrientation(LinearLayout.VERTICAL);
        body.setPadding(PhosphorTheme.dp(ctx, 16), PhosphorTheme.dp(ctx, 14),
                PhosphorTheme.dp(ctx, 16), PhosphorTheme.dp(ctx, 22));
        scroller.addView(body, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        screen.addView(scroller, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        // --- 1. Live RAM Headroom Card ---
        LinearLayout ramCard = new LinearLayout(ctx);
        ramCard.setOrientation(LinearLayout.VERTICAL);
        ramCard.setBackground(PhosphorTheme.glassCard(ctx, 18));
        ramCard.setPadding(PhosphorTheme.dp(ctx, 14), PhosphorTheme.dp(ctx, 12),
                PhosphorTheme.dp(ctx, 14), PhosphorTheme.dp(ctx, 12));

        LinearLayout ramTop = new LinearLayout(ctx);
        ramTop.setOrientation(LinearLayout.HORIZONTAL);
        ramTop.setGravity(Gravity.CENTER_VERTICAL);

        LinearLayout ramInfo = new LinearLayout(ctx);
        ramInfo.setOrientation(LinearLayout.VERTICAL);

        TextView ramTitle = new TextView(ctx);
        ramTitle.setTextSize(13f);
        ramTitle.setTypeface(null, Typeface.BOLD);
        ramTitle.setTextColor(PhosphorTheme.AMBER);
        ramInfo.addView(ramTitle);

        TextView ramSub = new TextView(ctx);
        ramSub.setTextSize(11f);
        ramSub.setTextColor(PhosphorTheme.TEXT_MUTED);
        LinearLayout.LayoutParams rslp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        rslp.topMargin = PhosphorTheme.dp(ctx, 2);
        ramInfo.addView(ramSub, rslp);
        ramTop.addView(ramInfo, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView freeRamBtn = new TextView(ctx);
        freeRamBtn.setText("Free RAM");
        freeRamBtn.setTextSize(11.5f);
        freeRamBtn.setTypeface(null, Typeface.BOLD);
        freeRamBtn.setTextColor(PhosphorTheme.INDIGO_TINT);
        freeRamBtn.setPadding(PhosphorTheme.dp(ctx, 11), PhosphorTheme.dp(ctx, 6),
                PhosphorTheme.dp(ctx, 11), PhosphorTheme.dp(ctx, 6));
        freeRamBtn.setBackground(PhosphorTheme.rounded(ctx, 0x246366F1, 99, PhosphorTheme.INDIGO_BORDER, 1));
        LinearLayout.LayoutParams frLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        frLp.setMarginStart(PhosphorTheme.dp(ctx, 8));
        ramTop.addView(freeRamBtn, frLp);
        ramCard.addView(ramTop);

        FrameLayout ramTrack = new FrameLayout(ctx);
        ramTrack.setBackground(PhosphorTheme.rounded(ctx, 0x14FFFFFF, 99, 0, 0));
        View ramFill = new View(ctx);
        GradientDrawable barGrad = new GradientDrawable(
                GradientDrawable.Orientation.LEFT_RIGHT,
                new int[]{PhosphorTheme.EMERALD, PhosphorTheme.AMBER});
        barGrad.setCornerRadius(PhosphorTheme.dp(ctx, 99));
        ramFill.setBackground(barGrad);
        ramTrack.addView(ramFill, new FrameLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT));
        LinearLayout.LayoutParams rtlp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, PhosphorTheme.dp(ctx, 5));
        rtlp.topMargin = PhosphorTheme.dp(ctx, 9);
        ramCard.addView(ramTrack, rtlp);

        LinearLayout.LayoutParams rclp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        rclp.bottomMargin = PhosphorTheme.dp(ctx, 14);
        body.addView(ramCard, rclp);

        Runnable refreshRam = () -> {
            if (dismissed[0]) return;
            File ext = ctx.getExternalFilesDir(null);
            diskFreePill.setText(formatFreeDisk(ext));
            ActivityManager am = (ActivityManager) ctx.getSystemService(Context.ACTIVITY_SERVICE);
            if (am == null) return;
            ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
            am.getMemoryInfo(mi);
            long availMb = mi.availMem / (1024L * 1024L);
            double availGb = availMb / 1024.0;
            double totalGb = Math.max(1.0, mi.totalMem / (1024.0 * 1024.0 * 1024.0));
            EngineCaps curCaps = host.caps();
            long wantMb = EngineSetup.memWantMb(host.activeWindow(),
                    curCaps != null ? curCaps.kvBytesPerToken : 0);
            double idealGb = wantMb / 1024.0;
            boolean plenty = EngineSetup.hasEnoughMemForFullSpeed(availMb, wantMb);
            ramTitle.setTextColor(plenty ? PhosphorTheme.EMERALD
                    : (availGb >= 4.0 ? PhosphorTheme.AMBER : PhosphorTheme.DANGER_TEXT));
            ramTitle.setText(String.format(Locale.US, "RAM %.1f / %.1f GB free", availGb, totalGb));
            ramSub.setText(plenty
                    ? String.format(Locale.US, "Window %,d · enough memory for full speed", host.activeWindow())
                    : String.format(Locale.US, "Window %,d · needs %.1f GB free for full speed",
                            host.activeWindow(), idealGb));
            final float frac = (float) Math.max(0.06, Math.min(1.0, availGb / totalGb));
            ramTrack.post(() -> {
                int w = ramTrack.getWidth();
                if (w > 0) {
                    ViewGroup.LayoutParams lp = ramFill.getLayoutParams();
                    lp.width = Math.round(w * frac);
                    ramFill.setLayoutParams(lp);
                }
            });
        };

        freeRamBtn.setOnClickListener(v -> {
            host.onFreeRam();
            ui.postDelayed(refreshRam, 600);
        });

        // --- 2. Installed & Available Model Cards ---
        TextView modelsKicker = PhosphorTheme.sectionKicker(ctx, "Installed & Available");
        LinearLayout.LayoutParams mklp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        mklp.bottomMargin = PhosphorTheme.dp(ctx, 8);
        body.addView(modelsKicker, mklp);

        LinearLayout cardsBox = new LinearLayout(ctx);
        cardsBox.setOrientation(LinearLayout.VERTICAL);
        LinearLayout.LayoutParams cblp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        cblp.bottomMargin = PhosphorTheme.dp(ctx, 14);
        body.addView(cardsBox, cblp);

        // --- 3. Inline Model Source Card (LAN HTTP or Hugging Face HTTPS) ---
        TextView srcKicker = PhosphorTheme.sectionKicker(ctx, "Model Source (LAN or Hugging Face)");
        LinearLayout.LayoutParams sklp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        sklp.bottomMargin = PhosphorTheme.dp(ctx, 8);
        body.addView(srcKicker, sklp);

        LinearLayout srcCard = new LinearLayout(ctx);
        srcCard.setOrientation(LinearLayout.VERTICAL);
        srcCard.setBackground(PhosphorTheme.glassCard(ctx, 18));
        srcCard.setPadding(PhosphorTheme.dp(ctx, 14), PhosphorTheme.dp(ctx, 13),
                PhosphorTheme.dp(ctx, 14), PhosphorTheme.dp(ctx, 13));

        TextView srcHint = new TextView(ctx);
        srcHint.setText("No default download host is baked in. Point at a LAN models.json (http://192.168.x.x:8000/models.json) or an https:// host, or import a local folder.");
        srcHint.setTextSize(11.5f);
        srcHint.setTextColor(PhosphorTheme.TEXT_MUTED);
        srcHint.setLineSpacing(PhosphorTheme.dp(ctx, 2), 1f);
        srcHint.setPadding(0, 0, 0, PhosphorTheme.dp(ctx, 10));
        srcCard.addView(srcHint);

        srcCard.addView(fieldLabel(ctx, "Manifest URL"));
        EditText mfEdit = urlField(ctx, "http://192.168.1.50:8000/models.json", ModelCatalog.manifestUrl(ctx));
        LinearLayout.LayoutParams mflp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        mflp.topMargin = PhosphorTheme.dp(ctx, 4);
        mflp.bottomMargin = PhosphorTheme.dp(ctx, 10);
        srcCard.addView(mfEdit, mflp);

        srcCard.addView(fieldLabel(ctx, "File base URL (optional; blank = manifest folder, or https://huggingface.co)"));
        EditText baseEdit = urlField(ctx, "Blank = manifest folder, or https://huggingface.co", ModelCatalog.fileBaseUrl(ctx));
        LinearLayout.LayoutParams blp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        blp.topMargin = PhosphorTheme.dp(ctx, 4);
        blp.bottomMargin = PhosphorTheme.dp(ctx, 12);
        srcCard.addView(baseEdit, blp);

        // Wi-Fi only switch row
        LinearLayout wifiRow = new LinearLayout(ctx);
        wifiRow.setOrientation(LinearLayout.HORIZONTAL);
        wifiRow.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout wifiText = new LinearLayout(ctx);
        wifiText.setOrientation(LinearLayout.VERTICAL);
        TextView wifiTitle = new TextView(ctx);
        wifiTitle.setText("Wi-Fi only downloads");
        wifiTitle.setTextSize(13f);
        wifiTitle.setTypeface(null, Typeface.BOLD);
        wifiTitle.setTextColor(PhosphorTheme.TEXT_BODY);
        wifiText.addView(wifiTitle);
        TextView wifiSub = new TextView(ctx);
        wifiSub.setText("Pause large model downloads on cellular data");
        wifiSub.setTextSize(11f);
        wifiSub.setTextColor(PhosphorTheme.TEXT_MUTED);
        wifiText.addView(wifiSub);
        wifiRow.addView(wifiText, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        PhosphorTheme.PhosphorSwitch wifiSw = new PhosphorTheme.PhosphorSwitch(
                ctx, !ModelDownloader.mobileDataAllowed(ctx), true);
        wifiSw.setOnToggleListener(wifiOnly -> ModelDownloader.setMobileDataAllowed(ctx, !wifiOnly));
        wifiRow.addView(wifiSw);
        LinearLayout.LayoutParams wrlp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        wrlp.bottomMargin = PhosphorTheme.dp(ctx, 12);
        srcCard.addView(wifiRow, wrlp);

        // Fetch manifest + Rescan disk buttons
        LinearLayout srcBtnRow = new LinearLayout(ctx);
        srcBtnRow.setOrientation(LinearLayout.HORIZONTAL);
        srcBtnRow.setGravity(Gravity.CENTER_VERTICAL);

        TextView fetchBtn = PhosphorTheme.primaryButton(ctx, "Fetch manifest");
        fetchBtn.setTextSize(12f);
        fetchBtn.setPadding(PhosphorTheme.dp(ctx, 14), PhosphorTheme.dp(ctx, 9),
                PhosphorTheme.dp(ctx, 14), PhosphorTheme.dp(ctx, 9));
        srcBtnRow.addView(fetchBtn, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1.2f));

        TextView rescanBtn = PhosphorTheme.ghostButton(ctx, "Rescan disk");
        rescanBtn.setTextSize(12f);
        rescanBtn.setPadding(PhosphorTheme.dp(ctx, 12), PhosphorTheme.dp(ctx, 9),
                PhosphorTheme.dp(ctx, 12), PhosphorTheme.dp(ctx, 9));
        LinearLayout.LayoutParams rsLp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        rsLp.setMarginStart(PhosphorTheme.dp(ctx, 8));
        srcBtnRow.addView(rescanBtn, rsLp);
        srcCard.addView(srcBtnRow);

        TextView srcStatus = new TextView(ctx);
        srcStatus.setTextSize(11f);
        srcStatus.setTypeface(Typeface.MONOSPACE);
        srcStatus.setTextColor(PhosphorTheme.TEXT_DIM);
        srcStatus.setPadding(0, PhosphorTheme.dp(ctx, 9), 0, 0);
        srcCard.addView(srcStatus);

        body.addView(srcCard);

        final Runnable[] rebuildCardsRef = new Runnable[1];
        final ProgressBar[] activeProgBar = {null};
        final TextView[] activeProgText = {null};
        final ModelDownloader.Listener liveListener = new ModelDownloader.Listener() {
            @Override
            public void onProgress(long d, long tot, int idx, int cnt, String file, double mbps, String phase) {
                ui.post(() -> {
                    if (dismissed[0]) return;
                    if (activeProgBar[0] != null) {
                        activeProgBar[0].setVisibility(View.VISIBLE);
                        int p = tot > 0 ? (int) ((d * 1000L) / tot) : 0;
                        activeProgBar[0].setProgress(p);
                    }
                    if (activeProgText[0] != null) {
                        activeProgText[0].setVisibility(View.VISIBLE);
                        activeProgText[0].setTextColor(PhosphorTheme.INDIGO_LIGHT);
                        double pct = tot > 0 ? (100.0 * d / tot) : 0.0;
                        String spd = mbps > 0.05 ? String.format(Locale.US, " · %.1f MB/s", mbps) : "";
                        activeProgText[0].setText(String.format(Locale.US, "%s (%d/%d): %s · %.1f%%%s",
                                phase, idx, cnt, file, pct, spd));
                    }
                });
            }

            @Override
            public void onComplete() {
                ui.post(() -> {
                    host.onCatalogChanged();
                    if (!dismissed[0]) rebuildCardsRef[0].run();
                });
            }

            @Override
            public void onPaused(long d, long tot) {
                ui.post(() -> {
                    if (!dismissed[0]) rebuildCardsRef[0].run();
                });
            }

            @Override
            public void onError(String message) {
                ui.post(() -> {
                    if (dismissed[0]) return;
                    if (activeProgText[0] != null) {
                        activeProgText[0].setVisibility(View.VISIBLE);
                        activeProgText[0].setTextColor(PhosphorTheme.DANGER_TEXT);
                        activeProgText[0].setText("Error: " + message);
                    }
                });
            }
        };

        rebuildCardsRef[0] = () -> {
            if (dismissed[0]) return;
            refreshRam.run();
            cardsBox.removeAllViews();
            activeProgBar[0] = null;
            activeProgText[0] = null;
            EngineCaps caps = host.caps();
            List<ModelCatalog.ModelEntry> visible = ModelCatalog.visibleEntries(ctx, caps);
            ModelCatalog.ModelEntry active = ModelCatalog.activeModel(ctx, caps);
            File ext = ctx.getExternalFilesDir(null);
            long freeBytes = availableStorageBytes(ext);
            if (srcStatus.getText() == null || srcStatus.getText().length() == 0) {
                srcStatus.setText("Storage: " + ModelDownloader.formatBytes(freeBytes) + " free"
                        + (ext != null ? "\nadb push root: " + ext.getAbsolutePath() : ""));
            }

            for (ModelCatalog.ModelEntry entry : visible) {
                boolean installed = ModelCatalog.isInstalled(ext, entry);
                boolean isActive = installed && active != null && entry.id.equals(active.id);
                boolean isDownloadingThis = entry.id.equals(DownloadService.activeModelId());
                File dir = ModelCatalog.modelDir(ext, entry);

                LinearLayout card = new LinearLayout(ctx);
                card.setOrientation(LinearLayout.VERTICAL);
                card.setBackground(isActive
                        ? PhosphorTheme.activeIndigoCard(ctx, 18)
                        : PhosphorTheme.glassCard(ctx, 18));
                card.setPadding(PhosphorTheme.dp(ctx, 14), PhosphorTheme.dp(ctx, 13),
                        PhosphorTheme.dp(ctx, 14), PhosphorTheme.dp(ctx, 13));

                // Title row + status pill
                LinearLayout topRow = new LinearLayout(ctx);
                topRow.setOrientation(LinearLayout.HORIZONTAL);
                topRow.setGravity(Gravity.CENTER_VERTICAL);

                TextView nameTv = new TextView(ctx);
                nameTv.setText(entry.name);
                nameTv.setTextSize(15f);
                nameTv.setTypeface(null, Typeface.BOLD);
                nameTv.setTextColor(PhosphorTheme.TEXT_PRIMARY);
                topRow.addView(nameTv, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

                TextView statusPill = isActive
                        ? PhosphorTheme.pillEmerald(ctx, "Active")
                        : isDownloadingThis
                        ? PhosphorTheme.pillIndigo(ctx, "Downloading")
                        : installed
                        ? PhosphorTheme.pillIndigo(ctx, "Installed")
                        : PhosphorTheme.pill(ctx, "Not installed", PhosphorTheme.TEXT_MUTED,
                                PhosphorTheme.SURFACE_GHOST, PhosphorTheme.BORDER_HAIRLINE);
                topRow.addView(statusPill);
                card.addView(topRow);

                // Description
                if (!entry.description.isEmpty()) {
                    TextView descTv = new TextView(ctx);
                    descTv.setText(entry.description);
                    descTv.setTextSize(12.5f);
                    descTv.setTextColor(PhosphorTheme.TEXT_SECONDARY);
                    descTv.setLineSpacing(PhosphorTheme.dp(ctx, 2), 1f);
                    descTv.setPadding(0, PhosphorTheme.dp(ctx, 5), 0, PhosphorTheme.dp(ctx, 5));
                    card.addView(descTv);
                }

                // Metadata details (pack kind, shared folder/pack size summary, recommended cache MB, Heretic, min free, file count)
                String sizePart = ModelCatalog.formatSizeSummary(dir, entry);
                String cachePart = entry.recommendedCacheMb > 0
                        ? ("cache " + entry.recommendedCacheMb + " MB")
                        : "auto cache";
                String hereticPart = entry.hereticEdit ? "Heretic on" : "Heretic off";
                String freePart = entry.minFreeBytes > 0L
                        ? ("min free " + ModelDownloader.formatBytes(entry.minFreeBytes))
                        : "";
                StringBuilder metaLine = new StringBuilder();
                metaLine.append(entry.packKind.label).append(" · ").append(sizePart)
                        .append(" · ").append(cachePart).append(" · ").append(hereticPart);
                if (!freePart.isEmpty()) metaLine.append(" · ").append(freePart);
                if (entry.hasDownloadFiles()) {
                    metaLine.append(" · ").append(entry.files.size()).append(" files");
                }
                TextView metaTv = new TextView(ctx);
                metaTv.setText(metaLine.toString());
                metaTv.setTextSize(11f);
                metaTv.setTypeface(Typeface.MONOSPACE);
                metaTv.setTextColor(PhosphorTheme.TEXT_MUTED);
                card.addView(metaTv);

                if (dir != null) {
                    TextView pathTv = new TextView(ctx);
                    pathTv.setText("Folder: " + entry.folder + " (" + entry.packFile + ")");
                    pathTv.setTextSize(10.5f);
                    pathTv.setTypeface(Typeface.MONOSPACE);
                    pathTv.setTextColor(PhosphorTheme.TEXT_DIM);
                    pathTv.setPadding(0, PhosphorTheme.dp(ctx, 2), 0, PhosphorTheme.dp(ctx, 4));
                    card.addView(pathTv);

                    if (installed) {
                        EngineSetup.PackResolution packRes = EngineSetup.resolvePack(
                                entry, dir, false, EngineSetup.hereticOn(ctx),
                                AdvancedOptions.readOverrides(EngineSetup.prefs(ctx)));
                        for (EngineSetup.PartState part : packRes.parts()) {
                            if (!part.shouldShowOnCard()) continue;
                            TextView partTv = new TextView(ctx);
                            partTv.setText(part.oneLineStatus());
                            partTv.setTextSize(10.5f);
                            partTv.setTypeface(Typeface.MONOSPACE);
                            int color;
                            if (part.status == EngineSetup.PartStatus.ON) {
                                color = PhosphorTheme.EMERALD;
                            } else if (part.status == EngineSetup.PartStatus.REFUSED
                                    || part.status == EngineSetup.PartStatus.UNREADABLE) {
                                color = PhosphorTheme.DANGER_TEXT;
                            } else if (part.status == EngineSetup.PartStatus.NOT_FOUND) {
                                color = PhosphorTheme.AMBER;
                            } else {
                                color = PhosphorTheme.TEXT_MUTED;
                            }
                            partTv.setTextColor(color);
                            partTv.setPadding(0, PhosphorTheme.dp(ctx, 1), 0, PhosphorTheme.dp(ctx, 1));
                            card.addView(partTv);
                        }
                    }
                }

                // Inline download progress bar
                ProgressBar progBar = new ProgressBar(ctx, null, android.R.attr.progressBarStyleHorizontal);
                progBar.setMax(1000);
                progBar.setProgressTintList(ColorStateList.valueOf(PhosphorTheme.INDIGO));
                progBar.setProgressBackgroundTintList(ColorStateList.valueOf(0x18FFFFFF));
                progBar.setVisibility(isDownloadingThis ? View.VISIBLE : View.GONE);
                LinearLayout.LayoutParams pbLp = new LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, PhosphorTheme.dp(ctx, 6));
                pbLp.bottomMargin = PhosphorTheme.dp(ctx, 4);
                card.addView(progBar, pbLp);

                TextView progText = new TextView(ctx);
                progText.setTextSize(11f);
                progText.setTypeface(Typeface.MONOSPACE);
                progText.setTextColor(PhosphorTheme.INDIGO_LIGHT);
                progText.setVisibility(isDownloadingThis ? View.VISIBLE : View.GONE);
                if (isDownloadingThis) {
                    progText.setText("Downloading in background…");
                    activeProgBar[0] = progBar;
                    activeProgText[0] = progText;
                    DownloadService.ui = liveListener;
                }
                card.addView(progText);

                // Horizontally scrollable pill action row so buttons never clip
                HorizontalScrollView actScroll = new HorizontalScrollView(ctx);
                actScroll.setHorizontalScrollBarEnabled(false);
                LinearLayout actions = new LinearLayout(ctx);
                actions.setOrientation(LinearLayout.HORIZONTAL);
                actions.setGravity(Gravity.CENTER_VERTICAL);
                actScroll.addView(actions);
                LinearLayout.LayoutParams aLp = new LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                aLp.topMargin = PhosphorTheme.dp(ctx, 8);

                if (installed && !isActive) {
                    TextView useBtn = PhosphorTheme.primaryButton(ctx, "Switch");
                    useBtn.setTextSize(11.5f);
                    useBtn.setPadding(PhosphorTheme.dp(ctx, 14), PhosphorTheme.dp(ctx, 7),
                            PhosphorTheme.dp(ctx, 14), PhosphorTheme.dp(ctx, 7));
                    useBtn.setOnClickListener(v -> {
                        if (host.isBusy()) {
                            Toast.makeText(ctx, "Wait for generation to finish first.", Toast.LENGTH_SHORT).show();
                            return;
                        }
                        host.onSwitchModel(entry);
                        if (dialogRef[0] != null) dialogRef[0].dismiss();
                    });
                    addActionBtn(ctx, actions, useBtn);
                }

                if (!installed) {
                    if (isDownloadingThis) {
                        TextView pauseBtn = PhosphorTheme.ghostButton(ctx, "Pause");
                        pauseBtn.setTextSize(11.5f);
                        pauseBtn.setPadding(PhosphorTheme.dp(ctx, 13), PhosphorTheme.dp(ctx, 7),
                                PhosphorTheme.dp(ctx, 13), PhosphorTheme.dp(ctx, 7));
                        pauseBtn.setOnClickListener(v -> {
                            host.onPauseDownload();
                            progText.setText("Pausing…");
                        });
                        addActionBtn(ctx, actions, pauseBtn);

                        TextView cancelBtn = PhosphorTheme.dangerButton(ctx, "Cancel");
                        cancelBtn.setTextSize(11.5f);
                        cancelBtn.setPadding(PhosphorTheme.dp(ctx, 13), PhosphorTheme.dp(ctx, 7),
                                PhosphorTheme.dp(ctx, 13), PhosphorTheme.dp(ctx, 7));
                        cancelBtn.setOnClickListener(v -> {
                            host.onCancelDownload();
                            progText.setText("Cancelled");
                            ui.postDelayed(rebuildCardsRef[0], 300);
                        });
                        addActionBtn(ctx, actions, cancelBtn);
                    } else {
                        TextView dlBtn = PhosphorTheme.primaryButton(ctx, "Download");
                        dlBtn.setTextSize(11.5f);
                        dlBtn.setPadding(PhosphorTheme.dp(ctx, 14), PhosphorTheme.dp(ctx, 7),
                                PhosphorTheme.dp(ctx, 14), PhosphorTheme.dp(ctx, 7));
                        dlBtn.setOnClickListener(v -> {
                            if (!saveUrls(ctx, mfEdit, baseEdit, srcStatus)) return;
                            if (!entry.hasDownloadFiles()) {
                                Toast.makeText(ctx, "Fetch a Manifest URL first (or use Import folder).", Toast.LENGTH_LONG).show();
                                return;
                            }
                            String base = ModelCatalog.effectiveBaseUrl(ctx);
                            if (base.isEmpty()) {
                                Toast.makeText(ctx, "Set a Manifest URL or File base URL first.", Toast.LENGTH_LONG).show();
                                return;
                            }
                            String netErr = ModelDownloader.networkProblem(ctx, base);
                            if (netErr != null) {
                                Toast.makeText(ctx, netErr, Toast.LENGTH_LONG).show();
                                return;
                            }
                            progBar.setVisibility(View.VISIBLE);
                            progText.setVisibility(View.VISIBLE);
                            progText.setTextColor(PhosphorTheme.INDIGO_LIGHT);
                            progText.setText("Starting download…");
                            activeProgBar[0] = progBar;
                            activeProgText[0] = progText;
                            host.onStartDownload(entry, liveListener);
                            ui.postDelayed(rebuildCardsRef[0], 200);
                        });
                        addActionBtn(ctx, actions, dlBtn);
                    }
                }

                TextView importBtn = PhosphorTheme.ghostButton(ctx, "Import folder");
                importBtn.setTextSize(11.5f);
                importBtn.setPadding(PhosphorTheme.dp(ctx, 13), PhosphorTheme.dp(ctx, 7),
                        PhosphorTheme.dp(ctx, 13), PhosphorTheme.dp(ctx, 7));
                importBtn.setOnClickListener(v -> {
                    if (host.isBusy()) {
                        Toast.makeText(ctx, "Wait for generation to finish first.", Toast.LENGTH_SHORT).show();
                        return;
                    }
                    if (dialogRef[0] != null) dialogRef[0].dismiss();
                    host.onImportFolder(entry);
                });
                addActionBtn(ctx, actions, importBtn);

                if (installed) {
                    TextView verifyBtn = PhosphorTheme.ghostButton(ctx, "Verify files");
                    verifyBtn.setTextSize(11.5f);
                    verifyBtn.setPadding(PhosphorTheme.dp(ctx, 13), PhosphorTheme.dp(ctx, 7),
                            PhosphorTheme.dp(ctx, 13), PhosphorTheme.dp(ctx, 7));
                    verifyBtn.setOnClickListener(v -> {
                        if (dialogRef[0] != null) dialogRef[0].dismiss();
                        host.onVerifyModel(entry);
                    });
                    addActionBtn(ctx, actions, verifyBtn);
                }

                if (installed && !isDownloadingThis) {
                    TextView delBtn = PhosphorTheme.dangerButton(ctx, "Delete");
                    delBtn.setTextSize(11.5f);
                    delBtn.setPadding(PhosphorTheme.dp(ctx, 13), PhosphorTheme.dp(ctx, 7),
                            PhosphorTheme.dp(ctx, 13), PhosphorTheme.dp(ctx, 7));
                    delBtn.setOnClickListener(v -> {
                        if (host.isBusy()) {
                            Toast.makeText(ctx, "Wait for generation to finish before deleting a model.", Toast.LENGTH_SHORT).show();
                            return;
                        }
                        long delBytes = ModelCatalog.deletableBytes(ext, entry);
                        boolean sharesFolder = !ModelCatalog.folderSharers(entry).isEmpty();
                        String delMsg = sharesFolder
                                ? ("Removes " + ModelDownloader.formatBytes(delBytes)
                                        + " of " + entry.shortName
                                        + " files and any saved reading states for this model. Shared base files and your chat text stay.")
                                : ("Removes " + ModelDownloader.formatBytes(delBytes)
                                        + " of model files and any saved reading states for this model. Your chat text stays.");
                        PhosphorTheme.showMessageSheet(
                                ctx,
                                "Delete " + entry.name + "?",
                                delMsg,
                                null,
                                true,
                                PhosphorTheme.SheetAction.ghost("Cancel", null),
                                PhosphorTheme.SheetAction.danger("Delete", () -> host.onDeleteModel(entry, () -> ui.post(() -> {
                                    host.onCatalogChanged();
                                    if (!dismissed[0]) rebuildCardsRef[0].run();
                                })))
                        );
                    });
                    addActionBtn(ctx, actions, delBtn);
                }

                card.addView(actScroll, aLp);

                LinearLayout.LayoutParams cLp = new LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                cLp.bottomMargin = PhosphorTheme.dp(ctx, 10);
                cardsBox.addView(card, cLp);
            }
        };

        fetchBtn.setOnClickListener(v -> {
            if (!saveUrls(ctx, mfEdit, baseEdit, srcStatus)) return;
            String mUrl = ModelCatalog.manifestUrl(ctx);
            if (mUrl.isEmpty()) {
                srcStatus.setTextColor(PhosphorTheme.INDIGO_LIGHT);
                srcStatus.setText("Saved URL settings. Enter a Manifest URL to fetch a catalog.");
                host.onCatalogChanged();
                rebuildCardsRef[0].run();
                return;
            }
            srcStatus.setTextColor(PhosphorTheme.INDIGO_SOFT);
            srcStatus.setText("Fetching manifest…");
            fetchBtn.setEnabled(false);
            host.ioExecutor().execute(() -> {
                try {
                    String raw = ModelCatalog.fetchManifestJson(mUrl);
                    List<ModelCatalog.ModelEntry> parsed = ModelCatalog.parseCatalogJson(raw);
                    ModelCatalog.saveCachedManifest(ctx.getFilesDir(), raw);
                    ui.post(() -> {
                        fetchBtn.setEnabled(true);
                        if (dismissed[0]) return;
                        srcStatus.setTextColor(PhosphorTheme.EMERALD);
                        srcStatus.setText("Loaded manifest (" + parsed.size() + " models)");
                        host.onCatalogChanged();
                        rebuildCardsRef[0].run();
                    });
                } catch (Exception e) {
                    ui.post(() -> {
                        fetchBtn.setEnabled(true);
                        if (dismissed[0]) return;
                        srcStatus.setTextColor(PhosphorTheme.DANGER_TEXT);
                        srcStatus.setText("Manifest fetch failed: " + e.getMessage());
                    });
                }
            });
        });

        rescanBtn.setOnClickListener(v -> {
            saveUrls(ctx, mfEdit, baseEdit, srcStatus);
            host.onCatalogChanged();
            rebuildCardsRef[0].run();
            Toast.makeText(ctx, "Rescanned local model folders", Toast.LENGTH_SHORT).show();
        });

        rebuildCardsRef[0].run();

        Dialog dialog = PhosphorTheme.createFullScreenDialog(ctx, screen);
        dialog.setOnDismissListener(d -> {
            dismissed[0] = true;
            if (DownloadService.ui == liveListener) DownloadService.ui = null;
            saveUrls(ctx, mfEdit, baseEdit, srcStatus);
        });
        dialogRef[0] = dialog;
        dialog.show();
    }

    private static boolean saveUrls(Context ctx, EditText mfEdit, EditText baseEdit, TextView status) {
        String mfRaw = mfEdit.getText() == null ? "" : mfEdit.getText().toString().trim();
        String baseRaw = baseEdit.getText() == null ? "" : baseEdit.getText().toString().trim();
        String mfErr = ModelCatalog.validateModelUrl(mfRaw, false);
        if (mfErr != null) {
            mfEdit.setError(mfErr);
            status.setTextColor(PhosphorTheme.DANGER_TEXT);
            status.setText(mfErr);
            return false;
        }
        String baseErr = ModelCatalog.validateModelUrl(baseRaw, true);
        if (baseErr != null) {
            baseEdit.setError(baseErr);
            status.setTextColor(PhosphorTheme.DANGER_TEXT);
            status.setText(baseErr);
            return false;
        }
        ModelCatalog.setManifestUrl(ctx, mfRaw);
        ModelCatalog.setFileBaseUrl(ctx, baseRaw);
        return true;
    }

    private static String formatFreeDisk(File dir) {
        long bytes = availableStorageBytes(dir);
        if (bytes < 0) return "Storage";
        return String.format(Locale.US, "%.1f GB free", bytes / (1024.0 * 1024.0 * 1024.0));
    }

    private static long availableStorageBytes(File dir) {
        if (dir == null) return -1L;
        File probe = dir.exists() ? dir : dir.getParentFile();
        if (probe == null || !probe.exists()) return -1L;
        try {
            return new StatFs(probe.getAbsolutePath()).getAvailableBytes();
        } catch (Exception e) {
            return -1L;
        }
    }

    private static void addActionBtn(Context ctx, LinearLayout row, View btn) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        if (row.getChildCount() > 0) lp.setMarginStart(PhosphorTheme.dp(ctx, 7));
        row.addView(btn, lp);
    }

    private static TextView fieldLabel(Context ctx, String text) {
        TextView tv = new TextView(ctx);
        tv.setText(text);
        tv.setTextColor(PhosphorTheme.TEXT_SECONDARY);
        tv.setTextSize(11.5f);
        tv.setTypeface(null, Typeface.BOLD);
        return tv;
    }

    private static EditText urlField(Context ctx, String hint, String value) {
        EditText et = new EditText(ctx);
        et.setHint(hint);
        et.setText(value);
        et.setTextColor(PhosphorTheme.TEXT_PRIMARY);
        et.setHintTextColor(PhosphorTheme.TEXT_DIM);
        et.setTextSize(12.5f);
        et.setTypeface(Typeface.MONOSPACE);
        et.setSingleLine(true);
        et.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        et.setPadding(PhosphorTheme.dp(ctx, 11), PhosphorTheme.dp(ctx, 9),
                PhosphorTheme.dp(ctx, 11), PhosphorTheme.dp(ctx, 9));
        et.setBackground(PhosphorTheme.rounded(ctx, PhosphorTheme.SURFACE_INPUT, 12,
                PhosphorTheme.BORDER_HAIRLINE, 1));
        return et;
    }
}
