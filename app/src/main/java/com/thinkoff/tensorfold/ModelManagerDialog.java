package com.thinkoff.tensorfold;

import android.app.AlertDialog;
import android.content.Context;
import android.content.res.ColorStateList;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.Handler;
import android.os.Looper;
import android.os.StatFs;
import android.text.InputType;
import android.view.Gravity;
import android.view.View;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;

/**
 * Settings > Models manager dialog and chat-header quick model switcher.
 * Renders one card per visible model from {@link ModelCatalog}, supports LAN HTTP and HTTPS
 * manifest/base URLs (no default host baked in), local folder import + adb push rescan,
 * resumable foreground downloads with pause/cancel, per-model delete, and model switching.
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
        void onRescanDisk(Runnable onDone);
        void onCatalogChanged();
    }

    private static final int POPUP_BG = 0xFF101018;
    private static final int CARD_BG = 0xFF1B1B28;
    private static final int ACTIVE_BG = 0xFF281930;
    private static final int BORDER = 0x24FFFFFF;
    private static final int ACTIVE_BORDER = 0xA6FF69B4;
    private static final int HOTPINK = 0xFFFF69B4;
    private static final int LAVENDER = 0xFFE6B8FF;
    private static final int TEXT_MAIN = 0xFFF5F4FA;
    private static final int TEXT_SOFT = 0xFFD2D0DC;
    private static final int TEXT_MUTED = 0xFF9894A8;
    private static final int TEXT_DIM = 0xFF6B6680;
    private static final int BADGE_BG = 0xFF252538;
    private static final int DOT_READY = 0xFF4CD985;
    private static final int DOT_ERROR = 0xFFFF5252;

    private ModelManagerDialog() {}

    /** Compact quick-switcher opened from the chat header model title. */
    static void showQuickSwitcher(Context ctx, Host host) {
        if (host.isBusy()) {
            Toast.makeText(ctx, "Wait for the current reply to finish before switching models.", Toast.LENGTH_SHORT).show();
            return;
        }
        EngineCaps caps = host.caps();
        List<ModelCatalog.ModelEntry> visible = ModelCatalog.visibleEntries(ctx, caps);
        ModelCatalog.ModelEntry active = ModelCatalog.activeModel(ctx, caps);
        File ext = ctx.getExternalFilesDir(null);

        final List<ModelCatalog.ModelEntry> installed = new java.util.ArrayList<>();
        for (ModelCatalog.ModelEntry e : visible) {
            if (ModelCatalog.isInstalled(ext, e)) installed.add(e);
        }

        String[] rows = new String[installed.size() + 1];
        for (int i = 0; i < installed.size(); i++) {
            ModelCatalog.ModelEntry e = installed.get(i);
            boolean cur = active != null && e.id.equals(active.id);
            rows[i] = (cur ? "● " : "   ") + e.name + " (" + e.packKind.label + ")";
        }
        rows[installed.size()] = "Manage models (download, import, settings)…";

        new AlertDialog.Builder(ctx, android.R.style.Theme_Material_Dialog_Alert)
                .setTitle("Switch model")
                .setItems(rows, (d, which) -> {
                    if (which < installed.size()) {
                        ModelCatalog.ModelEntry picked = installed.get(which);
                        if (active == null || !picked.id.equals(active.id)) {
                            host.onSwitchModel(picked);
                        }
                    } else {
                        show(ctx, host);
                    }
                })
                .setNegativeButton("Close", null)
                .show();
    }

    /** Full Settings > Models manager dialog with manifest/base URLs, local import, and per-model cards. */
    static void show(Context ctx, Host host) {
        final float density = ctx.getResources().getDisplayMetrics().density;
        final Handler ui = new Handler(Looper.getMainLooper());
        final boolean[] dismissed = {false};

        ScrollView scroller = new ScrollView(ctx);
        scroller.setBackgroundColor(POPUP_BG);
        LinearLayout root = new LinearLayout(ctx);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(dp(density, 14), dp(density, 12), dp(density, 14), dp(density, 14));
        scroller.addView(root, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));

        // --- Source & URLs section (no default host baked in) ---
        LinearLayout srcCard = new LinearLayout(ctx);
        srcCard.setOrientation(LinearLayout.VERTICAL);
        srcCard.setBackground(rounded(CARD_BG, BORDER, dp(density, 14), dp(density, 1)));
        srcCard.setPadding(dp(density, 12), dp(density, 10), dp(density, 12), dp(density, 10));

        TextView srcTitle = new TextView(ctx);
        srcTitle.setText("Model source (LAN HTTP or HTTPS)");
        srcTitle.setTextSize(14f);
        srcTitle.setTypeface(null, Typeface.BOLD);
        srcTitle.setTextColor(TEXT_MAIN);
        srcCard.addView(srcTitle);

        TextView srcHint = new TextView(ctx);
        srcHint.setText("No default download host is baked in. Point at a JSON manifest on your local Wi-Fi (http://192.168.x.x:8000/models.json) or an https:// host, or import a local folder below.");
        srcHint.setTextSize(11.5f);
        srcHint.setTextColor(TEXT_MUTED);
        srcHint.setPadding(0, dp(density, 3), 0, dp(density, 8));
        srcCard.addView(srcHint);

        TextView mfLbl = label(ctx, "Manifest URL", TEXT_SOFT, 12f);
        srcCard.addView(mfLbl);
        EditText mfEdit = urlField(ctx, "http://192.168.1.50:8000/models.json", ModelCatalog.manifestUrl(ctx), density);
        srcCard.addView(mfEdit);

        TextView baseLbl = label(ctx, "File base URL (optional; defaults to Manifest URL folder; supports Hugging Face resolve layout)", TEXT_SOFT, 12f);
        baseLbl.setPadding(0, dp(density, 8), 0, dp(density, 2));
        srcCard.addView(baseLbl);
        EditText baseEdit = urlField(ctx, "Blank = manifest folder, or https://huggingface.co", ModelCatalog.fileBaseUrl(ctx), density);
        srcCard.addView(baseEdit);

        CheckBox wifiOnlyBox = new CheckBox(ctx);
        wifiOnlyBox.setText("Wi-Fi only (default on)");
        wifiOnlyBox.setTextSize(12.5f);
        wifiOnlyBox.setTextColor(TEXT_SOFT);
        wifiOnlyBox.setButtonTintList(ColorStateList.valueOf(HOTPINK));
        wifiOnlyBox.setChecked(!ModelDownloader.mobileDataAllowed(ctx));
        wifiOnlyBox.setOnCheckedChangeListener((cb, wifiOnly) -> ModelDownloader.setMobileDataAllowed(ctx, !wifiOnly));
        LinearLayout.LayoutParams wLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        wLp.topMargin = dp(density, 6);
        srcCard.addView(wifiOnlyBox, wLp);

        LinearLayout srcBtnRow = new LinearLayout(ctx);
        srcBtnRow.setOrientation(LinearLayout.HORIZONTAL);
        srcBtnRow.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams sbrLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        sbrLp.topMargin = dp(density, 8);

        TextView fetchBtn = chipButton(ctx, "Save & fetch manifest", HOTPINK, 0xFF2D142C, density);
        srcBtnRow.addView(fetchBtn);

        TextView rescanBtn = chipButton(ctx, "Rescan disk", LAVENDER, BADGE_BG, density);
        LinearLayout.LayoutParams rsLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        rsLp.setMarginStart(dp(density, 8));
        srcBtnRow.addView(rescanBtn, rsLp);
        srcCard.addView(srcBtnRow, sbrLp);

        TextView srcStatus = new TextView(ctx);
        srcStatus.setTextSize(11.5f);
        srcStatus.setTextColor(TEXT_MUTED);
        srcStatus.setPadding(0, dp(density, 6), 0, 0);
        File extDir = ctx.getExternalFilesDir(null);
        srcStatus.setText("Free storage: " + ModelDownloader.formatBytes(availableStorageBytes(extDir)));
        srcCard.addView(srcStatus);

        LinearLayout.LayoutParams scLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        scLp.bottomMargin = dp(density, 12);
        root.addView(srcCard, scLp);

        // --- Dynamic model cards container ---
        LinearLayout cardsBox = new LinearLayout(ctx);
        cardsBox.setOrientation(LinearLayout.VERTICAL);
        root.addView(cardsBox, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));

        final AlertDialog[] dialogRef = new AlertDialog[1];
        final Runnable[] rebuildCardsRef = new Runnable[1];

        rebuildCardsRef[0] = () -> {
            if (dismissed[0]) return;
            cardsBox.removeAllViews();
            EngineCaps caps = host.caps();
            List<ModelCatalog.ModelEntry> allEntries = ModelCatalog.loadEntries(ctx);
            List<ModelCatalog.ModelEntry> visible = ModelCatalog.visibleEntries(allEntries, caps);
            ModelCatalog.ModelEntry active = ModelCatalog.activeModel(ctx, caps);
            File ext = ctx.getExternalFilesDir(null);
            long freeBytes = availableStorageBytes(ext);
            SharedModelStore.StorageSummary storage = SharedModelStore.summarizeStorage(ext, allEntries);
            StringBuilder statusSb = new StringBuilder();
            statusSb.append("Free storage: ").append(ModelDownloader.formatBytes(freeBytes));
            if (storage.totalRealOnDiskBytes > 0L) {
                statusSb.append(" · Models on disk: ").append(ModelDownloader.formatBytes(storage.totalRealOnDiskBytes));
                if (storage.totalSavedBytes > 0L) {
                    statusSb.append(" (").append(ModelDownloader.formatBytes(storage.totalSavedBytes)).append(" saved by sharing)");
                }
            }
            if (ext != null) {
                statusSb.append("\nadb push root: ").append(ext.getAbsolutePath());
            }
            srcStatus.setText(statusSb.toString());

            for (ModelCatalog.ModelEntry entry : visible) {
                boolean installed = ModelCatalog.isInstalled(ext, entry);
                boolean isActive = installed && active != null && entry.id.equals(active.id);
                boolean isDownloadingThis = entry.id.equals(DownloadService.activeModelId());
                File dir = ModelCatalog.modelDir(ext, entry);
                SharedModelStore.ModelDiskUsage usage = installed ? storage.forModel(entry.id) : null;
                long diskBytes = usage != null ? usage.logicalBytes : (installed ? ModelCatalog.installedSizeBytes(dir) : 0L);
                long uniqueDiskBytes = usage != null ? usage.uniqueOnDiskBytes : diskBytes;

                LinearLayout card = new LinearLayout(ctx);
                card.setOrientation(LinearLayout.VERTICAL);
                card.setBackground(rounded(
                        isActive ? ACTIVE_BG : CARD_BG,
                        isActive ? ACTIVE_BORDER : BORDER,
                        dp(density, 14), dp(density, 1)));
                card.setPadding(dp(density, 12), dp(density, 11), dp(density, 12), dp(density, 11));

                // Title row + badges
                LinearLayout topRow = new LinearLayout(ctx);
                topRow.setOrientation(LinearLayout.HORIZONTAL);
                topRow.setGravity(Gravity.CENTER_VERTICAL);

                TextView nameTv = new TextView(ctx);
                nameTv.setText(entry.name);
                nameTv.setTextSize(15f);
                nameTv.setTypeface(null, Typeface.BOLD);
                nameTv.setTextColor(TEXT_MAIN);
                topRow.addView(nameTv, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

                String statusLabel = isActive ? "Active"
                        : isDownloadingThis ? "Downloading"
                        : installed ? "Installed"
                        : "Not installed";
                int statusColor = isActive ? DOT_READY : (isDownloadingThis ? HOTPINK : (installed ? LAVENDER : TEXT_MUTED));
                TextView statusPill = badge(ctx, statusLabel, statusColor, BADGE_BG, density);
                topRow.addView(statusPill);
                card.addView(topRow);

                // Description
                if (!entry.description.isEmpty()) {
                    TextView descTv = new TextView(ctx);
                    descTv.setText(entry.description);
                    descTv.setTextSize(12.5f);
                    descTv.setTextColor(TEXT_SOFT);
                    descTv.setPadding(0, dp(density, 4), 0, dp(density, 4));
                    card.addView(descTv);
                }

                // Metadata details (pack kind, size, recommended cache MB, min free storage)
                String sizePart = entry.totalBytes > 0L
                        ? ModelDownloader.formatBytes(entry.totalBytes)
                        : (diskBytes > 0L ? ModelDownloader.formatBytes(diskBytes) : "size from manifest");
                String cachePart = entry.recommendedCacheMb > 0
                        ? ("cache " + entry.recommendedCacheMb + " MB")
                        : "default auto cache";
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
                metaTv.setTextSize(11.5f);
                metaTv.setTextColor(TEXT_MUTED);
                card.addView(metaTv);

                if (installed && usage != null) {
                    String sharedLine = usage.formatSharedLine();
                    TextView diskTv = new TextView(ctx);
                    if (!sharedLine.isEmpty()) {
                        diskTv.setText("On disk: " + ModelDownloader.formatBytes(usage.uniqueOnDiskBytes)
                                + " unique · " + sharedLine);
                        diskTv.setTextColor(DOT_READY);
                    } else {
                        diskTv.setText("On disk: " + ModelDownloader.formatBytes(usage.uniqueOnDiskBytes));
                        diskTv.setTextColor(LAVENDER);
                    }
                    diskTv.setTextSize(11.5f);
                    diskTv.setPadding(0, dp(density, 2), 0, 0);
                    card.addView(diskTv);
                }

                if (dir != null) {
                    TextView pathTv = new TextView(ctx);
                    pathTv.setText("Folder: " + entry.folder + " (" + entry.packFile + ")");
                    pathTv.setTextSize(10.5f);
                    pathTv.setTextColor(TEXT_DIM);
                    pathTv.setPadding(0, dp(density, 2), 0, dp(density, 6));
                    card.addView(pathTv);
                }

                // Inline progress area for active download
                ProgressBar progBar = new ProgressBar(ctx, null, android.R.attr.progressBarStyleHorizontal);
                progBar.setMax(1000);
                progBar.setProgressTintList(ColorStateList.valueOf(HOTPINK));
                progBar.setProgressBackgroundTintList(ColorStateList.valueOf(BADGE_BG));
                progBar.setVisibility(isDownloadingThis ? View.VISIBLE : View.GONE);
                LinearLayout.LayoutParams pbLp = new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT, dp(density, 7));
                pbLp.bottomMargin = dp(density, 4);
                card.addView(progBar, pbLp);

                TextView progText = new TextView(ctx);
                progText.setTextSize(11f);
                progText.setTextColor(TEXT_MUTED);
                progText.setVisibility(isDownloadingThis ? View.VISIBLE : View.GONE);
                if (isDownloadingThis) progText.setText("Downloading in background…");
                card.addView(progText);

                // Action buttons row
                LinearLayout actions = new LinearLayout(ctx);
                actions.setOrientation(LinearLayout.HORIZONTAL);
                actions.setGravity(Gravity.CENTER_VERTICAL);
                LinearLayout.LayoutParams aLp = new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
                aLp.topMargin = dp(density, 6);

                if (installed && !isActive) {
                    TextView useBtn = chipButton(ctx, "Switch to model", Color.WHITE, 0xFFC71585, density);
                    useBtn.setOnClickListener(v -> {
                        if (host.isBusy()) {
                            Toast.makeText(ctx, "Wait for generation to finish first.", Toast.LENGTH_SHORT).show();
                            return;
                        }
                        host.onSwitchModel(entry);
                        if (dialogRef[0] != null) dialogRef[0].dismiss();
                    });
                    addActionBtn(actions, useBtn, density);
                }

                if (!installed) {
                    if (isDownloadingThis) {
                        TextView pauseBtn = chipButton(ctx, "Pause", LAVENDER, BADGE_BG, density);
                        pauseBtn.setOnClickListener(v -> {
                            host.onPauseDownload();
                            progText.setText("Pausing…");
                        });
                        addActionBtn(actions, pauseBtn, density);

                        TextView cancelBtn = chipButton(ctx, "Cancel", DOT_ERROR, BADGE_BG, density);
                        cancelBtn.setOnClickListener(v -> {
                            host.onCancelDownload();
                            progText.setText("Cancelled");
                            ui.postDelayed(rebuildCardsRef[0], 300);
                        });
                        addActionBtn(actions, cancelBtn, density);
                    } else {
                        String dlLabel = entry.hasDownloadFiles() ? "Download" : "Download";
                        TextView dlBtn = chipButton(ctx, dlLabel, Color.WHITE, 0xFFC71585, density);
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
                            progText.setTextColor(TEXT_MUTED);
                            progText.setText("Starting download…");
                            host.onStartDownload(entry, new ModelDownloader.Listener() {
                                @Override
                                public void onProgress(long d, long tot, int idx, int cnt, String file, double mbps, String phase) {
                                    ui.post(() -> {
                                        if (dismissed[0]) return;
                                        progBar.setVisibility(View.VISIBLE);
                                        progText.setVisibility(View.VISIBLE);
                                        int p = tot > 0 ? (int) ((d * 1000L) / tot) : 0;
                                        progBar.setProgress(p);
                                        double pct = tot > 0 ? (100.0 * d / tot) : 0.0;
                                        String spd = mbps > 0.05 ? String.format(Locale.US, " · %.1f MB/s", mbps) : "";
                                        progText.setText(String.format(Locale.US, "%s (%d/%d): %s · %.1f%%%s",
                                                phase, idx, cnt, file, pct, spd));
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
                                        progText.setVisibility(View.VISIBLE);
                                        progText.setTextColor(DOT_ERROR);
                                        progText.setText("Error: " + message);
                                    });
                                }
                            });
                            ui.postDelayed(rebuildCardsRef[0], 200);
                        });
                        addActionBtn(actions, dlBtn, density);
                    }
                }

                TextView importBtn = chipButton(ctx, "Import folder", LAVENDER, BADGE_BG, density);
                importBtn.setOnClickListener(v -> {
                    if (host.isBusy()) {
                        Toast.makeText(ctx, "Wait for generation to finish first.", Toast.LENGTH_SHORT).show();
                        return;
                    }
                    if (dialogRef[0] != null) dialogRef[0].dismiss();
                    host.onImportFolder(entry);
                });
                addActionBtn(actions, importBtn, density);

                if (installed && entry.hasDownloadFiles()) {
                    TextView verifyBtn = chipButton(ctx, "Verify", TEXT_SOFT, BADGE_BG, density);
                    verifyBtn.setOnClickListener(v -> {
                        if (dialogRef[0] != null) dialogRef[0].dismiss();
                        host.onVerifyModel(entry);
                    });
                    addActionBtn(actions, verifyBtn, density);
                }

                if (installed && !isDownloadingThis) {
                    TextView delBtn = chipButton(ctx, "Delete", DOT_ERROR, BADGE_BG, density);
                    delBtn.setOnClickListener(v -> {
                        if (host.isBusy()) {
                            Toast.makeText(ctx, "Wait for generation to finish before deleting a model.", Toast.LENGTH_SHORT).show();
                            return;
                        }
                        String delMsg;
                        if (usage != null && usage.sharedBytes > 0L) {
                            delMsg = "Removes " + ModelDownloader.formatBytes(uniqueDiskBytes)
                                    + " unique to " + entry.name + " and its saved reading states. "
                                    + usage.formatSharedLine() + " will be kept. Your chat text stays.";
                        } else {
                            delMsg = "Removes " + ModelDownloader.formatBytes(uniqueDiskBytes)
                                    + " of model files and any saved reading states for this model. Your chat text stays.";
                        }
                        new AlertDialog.Builder(ctx, android.R.style.Theme_Material_Dialog_Alert)
                                .setTitle("Delete " + entry.name + "?")
                                .setMessage(delMsg)
                                .setPositiveButton("Delete", (d2, w2) -> host.onDeleteModel(entry, () -> ui.post(() -> {
                                    host.onCatalogChanged();
                                    if (!dismissed[0]) rebuildCardsRef[0].run();
                                })))
                                .setNegativeButton("Cancel", null)
                                .show();
                    });
                    addActionBtn(actions, delBtn, density);
                }

                card.addView(actions, aLp);

                LinearLayout.LayoutParams cLp = new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
                cLp.bottomMargin = dp(density, 10);
                cardsBox.addView(card, cLp);
            }
        };

        fetchBtn.setOnClickListener(v -> {
            if (!saveUrls(ctx, mfEdit, baseEdit, srcStatus)) return;
            String mUrl = ModelCatalog.manifestUrl(ctx);
            if (mUrl.isEmpty()) {
                srcStatus.setTextColor(LAVENDER);
                srcStatus.setText("Saved URL settings. Enter a Manifest URL to fetch a catalog.");
                host.onCatalogChanged();
                rebuildCardsRef[0].run();
                return;
            }
            srcStatus.setTextColor(HOTPINK);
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
                        srcStatus.setTextColor(DOT_READY);
                        srcStatus.setText("Loaded manifest (" + parsed.size() + " models)");
                        host.onCatalogChanged();
                        rebuildCardsRef[0].run();
                    });
                } catch (Exception e) {
                    ui.post(() -> {
                        fetchBtn.setEnabled(true);
                        if (dismissed[0]) return;
                        srcStatus.setTextColor(DOT_ERROR);
                        srcStatus.setText("Manifest fetch failed: " + e.getMessage());
                    });
                }
            });
        });

        rescanBtn.setOnClickListener(v -> {
            if (host.isBusy()) {
                Toast.makeText(ctx, "Wait for generation to finish before rescanning disk.", Toast.LENGTH_SHORT).show();
                return;
            }
            saveUrls(ctx, mfEdit, baseEdit, srcStatus);
            rescanBtn.setEnabled(false);
            srcStatus.setTextColor(HOTPINK);
            srcStatus.setText("Rescanning & deduplicating local model folders…");
            host.onRescanDisk(() -> ui.post(() -> {
                rescanBtn.setEnabled(true);
                if (!dismissed[0]) {
                    srcStatus.setTextColor(TEXT_MUTED);
                    rebuildCardsRef[0].run();
                }
            }));
        });

        rebuildCardsRef[0].run();

        AlertDialog dialog = new AlertDialog.Builder(ctx, android.R.style.Theme_Material_Dialog_Alert)
                .setTitle("Models")
                .setView(scroller)
                .setNegativeButton("Close", null)
                .create();
        dialog.setOnDismissListener(d -> {
            dismissed[0] = true;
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
            status.setTextColor(DOT_ERROR);
            status.setText(mfErr);
            return false;
        }
        String baseErr = ModelCatalog.validateModelUrl(baseRaw, true);
        if (baseErr != null) {
            baseEdit.setError(baseErr);
            status.setTextColor(DOT_ERROR);
            status.setText(baseErr);
            return false;
        }
        ModelCatalog.setManifestUrl(ctx, mfRaw);
        ModelCatalog.setFileBaseUrl(ctx, baseRaw);
        return true;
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

    private static void addActionBtn(LinearLayout row, View btn, float density) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        if (row.getChildCount() > 0) lp.setMarginStart(dp(density, 6));
        row.addView(btn, lp);
    }

    private static TextView label(Context ctx, String text, int color, float sizeSp) {
        TextView tv = new TextView(ctx);
        tv.setText(text);
        tv.setTextColor(color);
        tv.setTextSize(sizeSp);
        return tv;
    }

    private static EditText urlField(Context ctx, String hint, String value, float density) {
        EditText et = new EditText(ctx);
        et.setHint(hint);
        et.setText(value);
        et.setTextColor(TEXT_MAIN);
        et.setHintTextColor(TEXT_DIM);
        et.setTextSize(12.5f);
        et.setSingleLine(true);
        et.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        et.setMinHeight(dp(density, 44));
        return et;
    }

    private static TextView badge(Context ctx, String text, int fg, int bg, float density) {
        TextView tv = new TextView(ctx);
        tv.setText(text);
        tv.setTextSize(11f);
        tv.setTypeface(null, Typeface.BOLD);
        tv.setTextColor(fg);
        tv.setPadding(dp(density, 8), dp(density, 3), dp(density, 8), dp(density, 3));
        tv.setBackground(rounded(bg, BORDER, dp(density, 10), dp(density, 1)));
        return tv;
    }

    private static TextView chipButton(Context ctx, String text, int fg, int bg, float density) {
        TextView tv = new TextView(ctx);
        tv.setText(text);
        tv.setTextSize(12f);
        tv.setTypeface(null, Typeface.BOLD);
        tv.setTextColor(fg);
        tv.setGravity(Gravity.CENTER);
        tv.setMinHeight(dp(density, 40));
        tv.setPadding(dp(density, 11), dp(density, 7), dp(density, 11), dp(density, 7));
        tv.setBackground(rounded(bg, BORDER, dp(density, 10), dp(density, 1)));
        return tv;
    }

    private static GradientDrawable rounded(int fill, int stroke, int radiusPx, int strokePx) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(fill);
        d.setCornerRadius(radiusPx);
        if (strokePx > 0) d.setStroke(strokePx, stroke);
        return d;
    }

    private static int dp(float density, int v) {
        return Math.round(v * density);
    }
}
