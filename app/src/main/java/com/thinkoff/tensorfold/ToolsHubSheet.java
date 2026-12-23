package com.thinkoff.tensorfold;

import android.app.Activity;
import android.app.Dialog;
import android.content.Context;
import android.content.SharedPreferences;
import android.graphics.Typeface;
import android.os.Handler;
import android.os.Looper;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.FrameLayout;
import android.widget.HorizontalScrollView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;

/**
 * Full-screen true-black Phosphor OLED Tools & Connect Hub:
 *  - Phone Actions (Timer, Alarm, Calendar, Messages, Notes with +140 tok badge)
 *  - Web Lookups (keyless DuckDuckGo / Wikipedia / SearXNG / Brave, Wi-Fi only, Strict privacy after lookup)
 *  - Local Library (SQLite FTS5 folders via LibraryIndex, + Add folder, Re-index, tap to remove, plus saved docs summary)
 *  - tritspeed Connect & Wi-Fi Server mode
 */
final class ToolsHubSheet {
    interface Host {
        boolean isBusy();
        ExecutorService libraryWorker();
        void onToolsSettingsChanged(boolean promptResetNeeded);
        void onAddLibraryFolder();
        void onReindexLibrary();
        void onForgetSavedDocuments(Runnable onDone);
        void onOpenConnectedApps();
        void onOpenServerInfo();
        void onOpenFullSettings(int tabIndex);
    }

    private final Activity activity;
    private final Host host;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private Dialog dialog;
    private boolean dismissed;

    private TextView headerBadge;
    private TextView providerVal;
    private PhosphorTheme.PhosphorSwitch webSw;
    private PhosphorTheme.PhosphorSwitch wifiSw;
    private PhosphorTheme.PhosphorSwitch strictSw;
    private PhosphorTheme.PhosphorSwitch libSw;
    private TextView libSummary;
    private LinearLayout libFoldersBox;
    private TextView reindexBtn;
    private TextView stateSummary;
    private TextView forgetDocsBtn;
    private TextView serverStatusPill;

    ToolsHubSheet(Activity activity, Host host) {
        this.activity = activity;
        this.host = host;
    }

    void show() {
        final SharedPreferences prefs = activity.getPreferences(0);
        final boolean initialTools = prefs.getBoolean(AgentTools.PREF, true);
        final boolean initialWeb = WebTools.enabledPref(activity);
        final boolean initialLib = LibraryIndex.enabledPref(activity);
        final boolean[] promptResetNeeded = {false};

        LinearLayout screen = new LinearLayout(activity);
        screen.setOrientation(LinearLayout.VERTICAL);
        screen.setBackgroundColor(PhosphorTheme.BG_CANVAS);

        headerBadge = PhosphorTheme.pillEmerald(activity, "LOCAL ONLY");
        screen.addView(PhosphorTheme.buildScreenTopBar(activity, "Tools & Connect", this::dismiss, headerBadge));
        screen.addView(PhosphorTheme.divider(activity));

        ScrollView scroll = new ScrollView(activity);
        scroll.setVerticalScrollBarEnabled(false);
        LinearLayout body = new LinearLayout(activity);
        body.setOrientation(LinearLayout.VERTICAL);
        body.setPadding(PhosphorTheme.dp(activity, 16), PhosphorTheme.dp(activity, 14),
                PhosphorTheme.dp(activity, 16), PhosphorTheme.dp(activity, 24));
        scroll.addView(body, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        screen.addView(scroll, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        // --- 1. Phone Actions Card ---
        body.addView(PhosphorTheme.sectionKicker(activity, "Phone Actions"), spaced(0, 8));
        LinearLayout phoneCard = glassBox();

        LinearLayout phoneTop = new LinearLayout(activity);
        phoneTop.setOrientation(LinearLayout.HORIZONTAL);
        phoneTop.setGravity(Gravity.CENTER_VERTICAL);

        LinearLayout phoneTitles = new LinearLayout(activity);
        phoneTitles.setOrientation(LinearLayout.VERTICAL);

        LinearLayout titleWithTok = new LinearLayout(activity);
        titleWithTok.setOrientation(LinearLayout.HORIZONTAL);
        titleWithTok.setGravity(Gravity.CENTER_VERTICAL);
        TextView phoneTitle = rowTitle("On-device actions");
        titleWithTok.addView(phoneTitle);
        TextView tokBadge = PhosphorTheme.pillIndigo(activity, "+140 tok");
        tokBadge.setTextSize(9.5f);
        LinearLayout.LayoutParams tblp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        tblp.setMarginStart(PhosphorTheme.dp(activity, 8));
        titleWithTok.addView(tokBadge, tblp);
        phoneTitles.addView(titleWithTok);

        phoneTitles.addView(rowSub("Opens your phone's own apps — nothing runs silently"));
        phoneTop.addView(phoneTitles, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        PhosphorTheme.PhosphorSwitch toolsSw = new PhosphorTheme.PhosphorSwitch(activity, initialTools, false);
        phoneTop.addView(toolsSw);
        phoneCard.addView(phoneTop);

        // 5 tool chips (Timer, Alarm, Calendar, Messages, Notes)
        HorizontalScrollView chipScroll = new HorizontalScrollView(activity);
        chipScroll.setHorizontalScrollBarEnabled(false);
        LinearLayout chipRow = new LinearLayout(activity);
        chipRow.setOrientation(LinearLayout.HORIZONTAL);
        String[] toolChips = {"⏱ Timer", "⏰ Alarm", "📅 Calendar", "💬 Messages", "📝 Notes"};
        for (int i = 0; i < toolChips.length; i++) {
            final int idx = i;
            TextView chip = PhosphorTheme.pill(activity, toolChips[i],
                    PhosphorTheme.TEXT_SOFT, PhosphorTheme.SURFACE_GHOST, PhosphorTheme.BORDER_HAIRLINE);
            chip.setPadding(PhosphorTheme.dp(activity, 11), PhosphorTheme.dp(activity, 6),
                    PhosphorTheme.dp(activity, 11), PhosphorTheme.dp(activity, 6));
            chip.setOnClickListener(v -> {
                if (idx == 4) {
                    showSavedNotesSheet();
                } else {
                    Toast.makeText(activity, "Ask tritspeed in chat to use " + toolChips[idx].substring(2).trim(),
                            Toast.LENGTH_SHORT).show();
                }
            });
            LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            if (i > 0) clp.setMarginStart(PhosphorTheme.dp(activity, 6));
            chipRow.addView(chip, clp);
        }
        chipScroll.addView(chipRow);
        LinearLayout.LayoutParams cslp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        cslp.topMargin = PhosphorTheme.dp(activity, 11);
        phoneCard.addView(chipScroll, cslp);
        body.addView(phoneCard, spaced(0, 14));

        // --- 2. Web Lookups Card ---
        body.addView(PhosphorTheme.sectionKicker(activity, "Web Lookups"), spaced(0, 8));
        LinearLayout webCard = glassBox();

        webSw = new PhosphorTheme.PhosphorSwitch(activity, initialWeb, false);
        webCard.addView(switchRow(
                "Search & read web pages",
                "Sends only your search words to the selected provider",
                webSw));
        webCard.addView(innerDivider());

        // Provider picker row
        final String[] provValues = {WebTools.PROVIDER_DDG, WebTools.PROVIDER_WIKI, WebTools.PROVIDER_SEARXNG, WebTools.PROVIDER_BRAVE};
        final String[] provNames = {"DuckDuckGo (keyless)", "Wikipedia API (keyless)", "SearXNG (self-hosted)", "Brave Search API (key)"};
        LinearLayout provRow = new LinearLayout(activity);
        provRow.setOrientation(LinearLayout.HORIZONTAL);
        provRow.setGravity(Gravity.CENTER_VERTICAL);
        provRow.setPadding(0, PhosphorTheme.dp(activity, 10), 0, PhosphorTheme.dp(activity, 10));
        LinearLayout provLeft = new LinearLayout(activity);
        provLeft.setOrientation(LinearLayout.VERTICAL);
        provLeft.addView(rowTitle("Search provider"));
        providerVal = rowSub(WebTools.providerDisplayName(WebTools.provider(activity)));
        providerVal.setTextColor(PhosphorTheme.INDIGO_LIGHT);
        provLeft.addView(providerVal);
        provRow.addView(provLeft, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        TextView chev = new TextView(activity);
        chev.setText("▾");
        chev.setTextSize(14f);
        chev.setTextColor(PhosphorTheme.TEXT_MUTED);
        provRow.addView(chev);
        provRow.setOnClickListener(v -> {
            String cur = WebTools.provider(activity);
            int sel = 0;
            for (int i = 0; i < provValues.length; i++) if (provValues[i].equals(cur)) sel = i;
            PhosphorTheme.showOptionSheet(activity, "Search provider", provNames, null, sel, which -> {
                String chosen = provValues[which];
                prefs.edit().putString(WebTools.PREF_PROVIDER, chosen).apply();
                providerVal.setText(WebTools.providerDisplayName(chosen));
                if (WebTools.PROVIDER_SEARXNG.equals(chosen) || WebTools.PROVIDER_BRAVE.equals(chosen)) {
                    Toast.makeText(activity, "Configure URL / API key in Settings → Privacy", Toast.LENGTH_SHORT).show();
                }
            });
        });
        webCard.addView(provRow);
        webCard.addView(innerDivider());

        wifiSw = new PhosphorTheme.PhosphorSwitch(activity, WebTools.wifiOnly(activity), false);
        webCard.addView(switchRow(
                "Wi-Fi only web lookups",
                "Skip web searches when on cellular data",
                wifiSw));
        webCard.addView(innerDivider());

        strictSw = new PhosphorTheme.PhosphorSwitch(activity, WebTools.strictAfterLookup(activity), true);
        webCard.addView(switchRow(
                "Strict privacy after lookup",
                "Asks before later searches; hides notes, library & Canvas while web text is in memory",
                strictSw));
        body.addView(webCard, spaced(0, 14));

        // --- 3. Local Library Card (SQLite FTS5) ---
        body.addView(PhosphorTheme.sectionKicker(activity, "Local Library (Offline FTS5)"), spaced(0, 8));
        LinearLayout libCard = glassBox();

        libSw = new PhosphorTheme.PhosphorSwitch(activity, initialLib, true);
        libCard.addView(switchRow(
                "Allow model to search library",
                "Indexes PDFs, Markdown & text folders locally on device",
                libSw));
        libCard.addView(innerDivider());

        libSummary = new TextView(activity);
        libSummary.setText("Loading library…");
        libSummary.setTextSize(12f);
        libSummary.setTypeface(Typeface.MONOSPACE);
        libSummary.setTextColor(PhosphorTheme.TEXT_SECONDARY);
        libSummary.setPadding(0, PhosphorTheme.dp(activity, 9), 0, PhosphorTheme.dp(activity, 6));
        libCard.addView(libSummary);

        libFoldersBox = new LinearLayout(activity);
        libFoldersBox.setOrientation(LinearLayout.VERTICAL);
        libCard.addView(libFoldersBox);

        LinearLayout libBtns = new LinearLayout(activity);
        libBtns.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams lblp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lblp.topMargin = PhosphorTheme.dp(activity, 8);

        TextView addFolderBtn = PhosphorTheme.primaryButton(activity, "+ Add folder");
        addFolderBtn.setTextSize(12f);
        addFolderBtn.setPadding(PhosphorTheme.dp(activity, 14), PhosphorTheme.dp(activity, 8),
                PhosphorTheme.dp(activity, 14), PhosphorTheme.dp(activity, 8));
        addFolderBtn.setOnClickListener(v -> {
            dismiss();
            host.onAddLibraryFolder();
        });
        libBtns.addView(addFolderBtn, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1.15f));

        reindexBtn = PhosphorTheme.ghostButton(activity, "Re-index now");
        reindexBtn.setTextSize(12f);
        reindexBtn.setPadding(PhosphorTheme.dp(activity, 12), PhosphorTheme.dp(activity, 8),
                PhosphorTheme.dp(activity, 12), PhosphorTheme.dp(activity, 8));
        reindexBtn.setEnabled(false);
        reindexBtn.setAlpha(0.45f);
        reindexBtn.setOnClickListener(v -> {
            dismiss();
            host.onReindexLibrary();
        });
        LinearLayout.LayoutParams rilp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        rilp.setMarginStart(PhosphorTheme.dp(activity, 8));
        libBtns.addView(reindexBtn, rilp);
        libCard.addView(libBtns, lblp);

        // Remembered documents compact footer inside Local Library card
        libCard.addView(innerDivider());
        LinearLayout stateRow = new LinearLayout(activity);
        stateRow.setOrientation(LinearLayout.HORIZONTAL);
        stateRow.setGravity(Gravity.CENTER_VERTICAL);
        stateRow.setPadding(0, PhosphorTheme.dp(activity, 10), 0, 0);
        LinearLayout stateInfoCol = new LinearLayout(activity);
        stateInfoCol.setOrientation(LinearLayout.VERTICAL);
        stateInfoCol.addView(rowTitle("Remembered documents"));
        stateSummary = rowSub("");
        stateInfoCol.addView(stateSummary);
        stateRow.addView(stateInfoCol, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        forgetDocsBtn = PhosphorTheme.dangerButton(activity, "Forget");
        forgetDocsBtn.setTextSize(11f);
        forgetDocsBtn.setPadding(PhosphorTheme.dp(activity, 12), PhosphorTheme.dp(activity, 6),
                PhosphorTheme.dp(activity, 12), PhosphorTheme.dp(activity, 6));
        forgetDocsBtn.setOnClickListener(v -> {
            forgetDocsBtn.setEnabled(false);
            forgetDocsBtn.setAlpha(0.4f);
            stateSummary.setText("Clearing saved documents…");
            host.onForgetSavedDocuments(() -> ui.post(this::refreshSavedDocs));
        });
        stateRow.addView(forgetDocsBtn);
        libCard.addView(stateRow);
        body.addView(libCard, spaced(0, 14));

        // --- 4. tritspeed Connect & Wi-Fi Server Card ---
        body.addView(PhosphorTheme.sectionKicker(activity, "tritspeed Connect & Wi-Fi Server"), spaced(0, 8));
        LinearLayout connCard = glassBox();

        int connectedCount = ConnectGrants.packages(activity).size();
        LinearLayout connectRow = new LinearLayout(activity);
        connectRow.setOrientation(LinearLayout.HORIZONTAL);
        connectRow.setGravity(Gravity.CENTER_VERTICAL);
        connectRow.setPadding(0, PhosphorTheme.dp(activity, 4), 0, PhosphorTheme.dp(activity, 10));
        LinearLayout connLeft = new LinearLayout(activity);
        connLeft.setOrientation(LinearLayout.VERTICAL);
        connLeft.addView(rowTitle("Connected apps (" + connectedCount + ")"));
        connLeft.addView(rowSub("Apps on this phone allowed to call tritspeed locally"));
        connectRow.addView(connLeft, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        TextView connArrow = new TextView(activity);
        connArrow.setText("→");
        connArrow.setTextSize(15f);
        connArrow.setTextColor(PhosphorTheme.INDIGO_LIGHT);
        connectRow.addView(connArrow);
        connectRow.setOnClickListener(v -> {
            dismiss();
            host.onOpenConnectedApps();
        });
        connCard.addView(connectRow);
        connCard.addView(innerDivider());

        boolean srvOn = ServerMode.on(activity);
        PhosphorTheme.PhosphorSwitch serverSw = new PhosphorTheme.PhosphorSwitch(activity, srvOn, true);
        LinearLayout srvRow = switchRow(
                "Wi-Fi Server mode",
                "Serve local OpenAI-compatible API on your Wi-Fi with a key",
                serverSw);
        connCard.addView(srvRow);

        LinearLayout srvInfoRow = new LinearLayout(activity);
        srvInfoRow.setOrientation(LinearLayout.HORIZONTAL);
        srvInfoRow.setGravity(Gravity.CENTER_VERTICAL);
        srvInfoRow.setPadding(0, PhosphorTheme.dp(activity, 8), 0, PhosphorTheme.dp(activity, 2));
        serverStatusPill = srvOn
                ? PhosphorTheme.pillEmerald(activity, "SERVER ACTIVE")
                : PhosphorTheme.pill(activity, "SERVER OFF", PhosphorTheme.TEXT_MUTED,
                        PhosphorTheme.SURFACE_GHOST, PhosphorTheme.BORDER_HAIRLINE);
        srvInfoRow.addView(serverStatusPill);
        srvInfoRow.addView(new View(activity), new LinearLayout.LayoutParams(0, 1, 1f));
        TextView srvLink = new TextView(activity);
        srvLink.setText("Address & API key →");
        srvLink.setTextSize(12f);
        srvLink.setTypeface(null, Typeface.BOLD);
        srvLink.setTextColor(PhosphorTheme.INDIGO_LIGHT);
        srvInfoRow.addView(srvLink);
        srvInfoRow.setOnClickListener(v -> {
            dismiss();
            host.onOpenServerInfo();
        });
        connCard.addView(srvInfoRow);
        body.addView(connCard, spaced(0, 12));

        // Footer shortcut to full Settings → Privacy
        TextView moreLink = PhosphorTheme.ghostButton(activity, "Advanced web, SearXNG & API keys in Settings →");
        moreLink.setTextSize(12f);
        moreLink.setOnClickListener(v -> {
            dismiss();
            host.onOpenFullSettings(2);
        });
        body.addView(moreLink, spaced(2, 8));

        // Wire toggle logic
        Runnable syncState = () -> {
            boolean tOn = toolsSw.isChecked();
            boolean wOn = tOn && webSw.isChecked();
            webSw.setEnabled(tOn);
            wifiSw.setEnabled(wOn);
            strictSw.setEnabled(wOn);
            libSw.setEnabled(tOn);
            if (wOn) {
                headerBadge.setText("WEB ON");
                headerBadge.setTextColor(PhosphorTheme.INDIGO_TINT);
                headerBadge.setBackground(PhosphorTheme.rounded(activity, PhosphorTheme.INDIGO_BG, 99, PhosphorTheme.INDIGO_BORDER, 1));
            } else {
                headerBadge.setText("LOCAL ONLY");
                headerBadge.setTextColor(PhosphorTheme.EMERALD);
                headerBadge.setBackground(PhosphorTheme.rounded(activity, PhosphorTheme.EMERALD_BG, 99, PhosphorTheme.EMERALD_BORDER, 1));
            }
        };

        toolsSw.setOnToggleListener(on -> {
            prefs.edit().putBoolean(AgentTools.PREF, on).apply();
            promptResetNeeded[0] = (on != initialTools) || (webSw.isChecked() != initialWeb) || (libSw.isChecked() != initialLib);
            syncState.run();
        });
        webSw.setOnToggleListener(on -> {
            prefs.edit().putBoolean(WebTools.PREF_ENABLED, on).apply();
            promptResetNeeded[0] = (toolsSw.isChecked() != initialTools) || (on != initialWeb) || (libSw.isChecked() != initialLib);
            syncState.run();
        });
        wifiSw.setOnToggleListener(on -> prefs.edit().putBoolean(WebTools.PREF_WIFI_ONLY, on).apply());
        strictSw.setOnToggleListener(on -> prefs.edit().putBoolean(WebTools.PREF_STRICT_AFTER_LOOKUP, on).apply());
        libSw.setOnToggleListener(on -> {
            prefs.edit().putBoolean(LibraryIndex.PREF_ENABLED, on).apply();
            promptResetNeeded[0] = (toolsSw.isChecked() != initialTools) || (webSw.isChecked() != initialWeb) || (on != initialLib);
            syncState.run();
        });
        serverSw.setOnToggleListener(on -> {
            ServerMode.setOn(activity, on);
            if (on) {
                serverStatusPill.setText("SERVER ACTIVE");
                serverStatusPill.setTextColor(PhosphorTheme.EMERALD);
                serverStatusPill.setBackground(PhosphorTheme.rounded(activity, PhosphorTheme.EMERALD_BG, 99, PhosphorTheme.EMERALD_BORDER, 1));
                dismiss();
                host.onOpenServerInfo();
            } else {
                serverStatusPill.setText("SERVER OFF");
                serverStatusPill.setTextColor(PhosphorTheme.TEXT_MUTED);
                serverStatusPill.setBackground(PhosphorTheme.rounded(activity, PhosphorTheme.SURFACE_GHOST, 99, PhosphorTheme.BORDER_HAIRLINE, 1));
            }
        });

        syncState.run();
        refreshLibraryAsync();
        refreshSavedDocs();

        dialog = PhosphorTheme.createFullScreenDialog(activity, screen);
        dialog.setOnDismissListener(d -> {
            dismissed = true;
            host.onToolsSettingsChanged(promptResetNeeded[0]);
        });
        dialog.show();
    }

    void dismiss() {
        if (dialog != null && dialog.isShowing()) dialog.dismiss();
    }

    private void refreshSavedDocs() {
        if (dismissed || stateSummary == null) return;
        int count = StateStore.count(activity.getFilesDir());
        long bytes = StateStore.totalBytes(activity.getFilesDir());
        if (count == 0) {
            stateSummary.setText("No saved reading states yet");
            forgetDocsBtn.setEnabled(false);
            forgetDocsBtn.setAlpha(0.38f);
        } else {
            stateSummary.setText(String.format(Locale.US, "%d saved %s · %s",
                    count, count == 1 ? "doc" : "docs", StateStore.formatSize(bytes)));
            forgetDocsBtn.setEnabled(true);
            forgetDocsBtn.setAlpha(1f);
        }
    }

    private void refreshLibraryAsync() {
        final Context appCtx = activity.getApplicationContext();
        host.libraryWorker().execute(() -> {
            final LibraryIndex.Stats st = LibraryIndex.stats(appCtx);
            final List<LibraryIndex.FolderInfo> folders = LibraryIndex.listFolders(appCtx);
            final String sz = st.dbBytes < 1024L * 1024L
                    ? String.format(Locale.US, "%.0f KB", st.dbBytes / 1024.0)
                    : String.format(Locale.US, "%.1f MB", st.dbBytes / (1024.0 * 1024.0));
            final String text = folders.isEmpty()
                    ? "No folders indexed yet. Add a folder of PDFs, Markdown, or text files."
                    : String.format(Locale.US, "%d %s · %d files · %d passages · %s",
                            folders.size(), folders.size() == 1 ? "folder" : "folders",
                            st.fileCount, st.passageCount, sz);
            ui.post(() -> {
                if (dismissed || libSummary == null) return;
                libSummary.setText(text);
                boolean hasFolders = !folders.isEmpty();
                reindexBtn.setEnabled(hasFolders);
                reindexBtn.setAlpha(hasFolders ? 1f : 0.42f);
                libFoldersBox.removeAllViews();
                for (final LibraryIndex.FolderInfo fi : folders) {
                    LinearLayout fRow = new LinearLayout(activity);
                    fRow.setOrientation(LinearLayout.HORIZONTAL);
                    fRow.setGravity(Gravity.CENTER_VERTICAL);
                    fRow.setPadding(PhosphorTheme.dp(activity, 11), PhosphorTheme.dp(activity, 8),
                            PhosphorTheme.dp(activity, 11), PhosphorTheme.dp(activity, 8));
                    fRow.setBackground(PhosphorTheme.rounded(activity, PhosphorTheme.SURFACE_ROW, 12,
                            PhosphorTheme.BORDER_SUBTLE, 1));
                    TextView name = new TextView(activity);
                    name.setText("📁 " + fi.name);
                    name.setTextSize(12.5f);
                    name.setTextColor(PhosphorTheme.TEXT_BODY);
                    fRow.addView(name, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
                    TextView rm = new TextView(activity);
                    rm.setText("Remove");
                    rm.setTextSize(11f);
                    rm.setTypeface(null, Typeface.BOLD);
                    rm.setTextColor(PhosphorTheme.DANGER_TEXT);
                    fRow.addView(rm);
                    fRow.setOnClickListener(v -> PhosphorTheme.showMessageSheet(
                            activity,
                            "Remove library folder?",
                            "Remove \"" + fi.name + "\" from the search index? Your files on disk are not touched.",
                            null,
                            true,
                            PhosphorTheme.SheetAction.ghost("Cancel", null),
                            PhosphorTheme.SheetAction.danger("Remove", () -> {
                                fRow.setVisibility(View.GONE);
                                host.libraryWorker().execute(() -> {
                                    LibraryIndex.removeFolder(appCtx, fi.treeUri);
                                    ui.post(() -> {
                                        refreshLibraryAsync();
                                        Toast.makeText(activity, "Removed from library index", Toast.LENGTH_SHORT).show();
                                    });
                                });
                            })));
                    LinearLayout.LayoutParams flp = new LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                    flp.bottomMargin = PhosphorTheme.dp(activity, 6);
                    libFoldersBox.addView(fRow, flp);
                }
            });
        });
    }

    private void showSavedNotesSheet() {
        List<NotesMemory.Note> notes = AgentTools.notesForLookup(activity);
        StringBuilder sb = new StringBuilder();
        if (notes.isEmpty()) {
            sb.append("No saved notes yet.\n\nTell tritspeed \"remember that…\" in chat to store local facts on this phone.");
        } else {
            for (int i = notes.size() - 1; i >= 0; i--) {
                if (sb.length() > 0) sb.append("\n\n");
                sb.append("• ").append(notes.get(i).text);
            }
        }
        PhosphorTheme.showMessageSheet(
                activity,
                "Saved notes (" + notes.size() + ")",
                sb.toString(),
                null,
                true,
                PhosphorTheme.SheetAction.primary("Close", null));
    }

    private LinearLayout glassBox() {
        LinearLayout card = new LinearLayout(activity);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setBackground(PhosphorTheme.glassCard(activity, 18));
        card.setPadding(PhosphorTheme.dp(activity, 14), PhosphorTheme.dp(activity, 12),
                PhosphorTheme.dp(activity, 14), PhosphorTheme.dp(activity, 12));
        return card;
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
}
