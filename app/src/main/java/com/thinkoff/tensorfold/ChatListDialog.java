package com.thinkoff.tensorfold;

import android.app.Dialog;
import android.content.Context;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.ColorDrawable;
import android.text.Editable;
import android.text.InputType;
import android.text.TextUtils;
import android.text.TextWatcher;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.BaseAdapter;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ListView;
import android.widget.TextView;
import android.widget.Toast;

import java.time.ZoneId;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Phosphor OLED Chats Sheet: smoked-glass bottom sheet over dimmed Home with
 * drag handle, + New chat pill, instant local search, date groups (Pinned, Today,
 * Yesterday, Earlier this week, Older), document/remembered/web badges, and inline
 * Pin / Rename / Delete pills on the active or expanded thread (zero nested popups).
 */
final class ChatListDialog {
    interface Callbacks {
        void onOpen(String chatId);
        /** Returns the new saved title, or null on failure. */
        String onRename(String chatId, String newTitle);
        void onDelete(String chatId);
        default void onNewChat() {}
        default boolean onTogglePin(String chatId, boolean pinned) { return false; }
    }

    private ChatListDialog() {}

    static void show(Context ctx, List<ChatStore.Summary> initialChats, String currentChatId,
                     boolean appDarkTheme, Callbacks callbacks) {
        final List<ChatStore.Summary> allChats = initialChats != null
                ? new ArrayList<>(initialChats)
                : new ArrayList<>();
        final String[] activeId = {currentChatId};
        final String[] expandedId = {currentChatId};
        final String[] renamingId = {null};
        final String[] pendingDeleteId = {null};
        final String[] searchQuery = {""};

        LinearLayout root = new LinearLayout(ctx);
        root.setOrientation(LinearLayout.VERTICAL);

        // Header row: "Chats" + count badge + "+ New chat" indigo pill
        LinearLayout headerBar = new LinearLayout(ctx);
        headerBar.setOrientation(LinearLayout.HORIZONTAL);
        headerBar.setGravity(Gravity.CENTER_VERTICAL);
        headerBar.setPadding(PhosphorTheme.dp(ctx, 18), PhosphorTheme.dp(ctx, 2),
                PhosphorTheme.dp(ctx, 18), PhosphorTheme.dp(ctx, 12));

        TextView titleView = new TextView(ctx);
        titleView.setText("Chats");
        titleView.setTextSize(20f);
        titleView.setTypeface(null, Typeface.BOLD);
        titleView.setTextColor(PhosphorTheme.TEXT_PRIMARY);
        headerBar.addView(titleView);

        TextView countBadge = PhosphorTheme.pillIndigo(ctx, String.valueOf(allChats.size()));
        LinearLayout.LayoutParams countLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        countLp.setMarginStart(PhosphorTheme.dp(ctx, 8));
        headerBar.addView(countBadge, countLp);

        headerBar.addView(new View(ctx), new LinearLayout.LayoutParams(0, 1, 1f));

        final Dialog[] dialogRef = new Dialog[1];

        TextView newChatBtn = PhosphorTheme.primaryButton(ctx, "+ New chat");
        newChatBtn.setTextSize(12f);
        newChatBtn.setPadding(PhosphorTheme.dp(ctx, 14), PhosphorTheme.dp(ctx, 7),
                PhosphorTheme.dp(ctx, 14), PhosphorTheme.dp(ctx, 7));
        newChatBtn.setOnClickListener(v -> {
            if (dialogRef[0] != null) dialogRef[0].dismiss();
            if (callbacks != null) callbacks.onNewChat();
        });
        headerBar.addView(newChatBtn);
        root.addView(headerBar);

        // Instant local search bar
        LinearLayout searchWrap = new LinearLayout(ctx);
        searchWrap.setOrientation(LinearLayout.HORIZONTAL);
        searchWrap.setGravity(Gravity.CENTER_VERTICAL);
        searchWrap.setPadding(PhosphorTheme.dp(ctx, 12), PhosphorTheme.dp(ctx, 4),
                PhosphorTheme.dp(ctx, 10), PhosphorTheme.dp(ctx, 4));
        searchWrap.setBackground(PhosphorTheme.rounded(ctx, PhosphorTheme.SURFACE_INPUT, 14,
                PhosphorTheme.BORDER_HAIRLINE, 1));

        TextView searchIcon = new TextView(ctx);
        searchIcon.setText("⌕");
        searchIcon.setTextSize(16f);
        searchIcon.setTextColor(PhosphorTheme.TEXT_DIM);
        searchWrap.addView(searchIcon);

        EditText searchInput = new EditText(ctx);
        searchInput.setHint("Search chats…");
        searchInput.setHintTextColor(PhosphorTheme.TEXT_DIM);
        searchInput.setTextColor(PhosphorTheme.TEXT_PRIMARY);
        searchInput.setTextSize(13.5f);
        searchInput.setSingleLine(true);
        searchInput.setBackground(null);
        searchInput.setPadding(PhosphorTheme.dp(ctx, 8), PhosphorTheme.dp(ctx, 7),
                PhosphorTheme.dp(ctx, 8), PhosphorTheme.dp(ctx, 7));
        searchWrap.addView(searchInput, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView clearSearch = new TextView(ctx);
        clearSearch.setText("✕");
        clearSearch.setTextSize(12f);
        clearSearch.setTextColor(PhosphorTheme.TEXT_MUTED);
        clearSearch.setPadding(PhosphorTheme.dp(ctx, 8), PhosphorTheme.dp(ctx, 6),
                PhosphorTheme.dp(ctx, 6), PhosphorTheme.dp(ctx, 6));
        clearSearch.setVisibility(View.GONE);
        clearSearch.setOnClickListener(v -> searchInput.setText(""));
        searchWrap.addView(clearSearch);

        LinearLayout.LayoutParams swLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        swLp.setMargins(PhosphorTheme.dp(ctx, 16), 0, PhosphorTheme.dp(ctx, 16), PhosphorTheme.dp(ctx, 8));
        root.addView(searchWrap, swLp);

        // Empty state label
        TextView emptyView = new TextView(ctx);
        emptyView.setTextSize(13f);
        emptyView.setTextColor(PhosphorTheme.TEXT_MUTED);
        emptyView.setGravity(Gravity.CENTER);
        emptyView.setPadding(PhosphorTheme.dp(ctx, 24), PhosphorTheme.dp(ctx, 36),
                PhosphorTheme.dp(ctx, 24), PhosphorTheme.dp(ctx, 36));
        emptyView.setVisibility(View.GONE);
        root.addView(emptyView, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        // Thread list
        ListView listView = new ListView(ctx);
        listView.setDivider(null);
        listView.setDividerHeight(0);
        listView.setClipToPadding(false);
        listView.setPadding(0, PhosphorTheme.dp(ctx, 2), 0, PhosphorTheme.dp(ctx, 10));
        listView.setSelector(new ColorDrawable(Color.TRANSPARENT));
        listView.setOverScrollMode(View.OVER_SCROLL_IF_CONTENT_SCROLLS);
        listView.setItemsCanFocus(true);
        listView.setDescendantFocusability(ViewGroup.FOCUS_AFTER_DESCENDANTS);
        root.addView(listView, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        // Offline privacy footer
        root.addView(PhosphorTheme.divider(ctx));
        TextView footer = new TextView(ctx);
        footer.setText("Stored locally on device · No cloud sync");
        footer.setTextSize(10.5f);
        footer.setTypeface(Typeface.MONOSPACE);
        footer.setTextColor(PhosphorTheme.TEXT_DIM);
        footer.setGravity(Gravity.CENTER);
        footer.setPadding(PhosphorTheme.dp(ctx, 16), PhosphorTheme.dp(ctx, 10),
                PhosphorTheme.dp(ctx, 16), PhosphorTheme.dp(ctx, 12));
        root.addView(footer);

        final ChatListAdapter[] adapterRef = new ChatListAdapter[1];

        final Runnable refreshUi = () -> {
            Collections.sort(allChats, (a, b) -> {
                if (a.pinned != b.pinned) return a.pinned ? -1 : 1;
                return Long.compare(b.updated, a.updated);
            });
            List<ChatStore.Summary> filtered = ChatListFormat.filter(allChats, searchQuery[0]);
            countBadge.setText(String.valueOf(allChats.size()));
            if (filtered.isEmpty()) {
                listView.setVisibility(View.GONE);
                emptyView.setVisibility(View.VISIBLE);
                emptyView.setText(allChats.isEmpty()
                        ? "No saved chats yet.\nTap + New chat to start a conversation."
                        : "No chats match \"" + searchQuery[0].trim() + "\".");
            } else {
                emptyView.setVisibility(View.GONE);
                listView.setVisibility(View.VISIBLE);
                adapterRef[0].update(filtered, activeId[0], expandedId[0], renamingId[0], pendingDeleteId[0]);
            }
        };

        final RowHost host = new RowHost() {
            @Override
            public void open(ChatStore.Summary chat) {
                if (dialogRef[0] != null) dialogRef[0].dismiss();
                if (callbacks != null) callbacks.onOpen(chat.id);
            }

            @Override
            public void toggleExpand(ChatStore.Summary chat) {
                if (chat.id.equals(expandedId[0])) {
                    expandedId[0] = null;
                    if (chat.id.equals(renamingId[0])) renamingId[0] = null;
                    if (chat.id.equals(pendingDeleteId[0])) pendingDeleteId[0] = null;
                } else {
                    expandedId[0] = chat.id;
                    renamingId[0] = null;
                    pendingDeleteId[0] = null;
                }
                refreshUi.run();
            }

            @Override
            public void togglePin(ChatStore.Summary chat) {
                boolean next = !chat.pinned;
                if (callbacks != null && callbacks.onTogglePin(chat.id, next)) {
                    for (int i = 0; i < allChats.size(); i++) {
                        ChatStore.Summary cur = allChats.get(i);
                        if (cur.id.equals(chat.id)) {
                            allChats.set(i, new ChatStore.Summary(
                                    cur.id, cur.title, cur.preview, cur.updated,
                                    cur.hasAttachment, cur.hasRememberedDoc, cur.hasWebLookups, next));
                            break;
                        }
                    }
                    pendingDeleteId[0] = null;
                    Toast.makeText(ctx, next ? "Chat pinned" : "Chat unpinned", Toast.LENGTH_SHORT).show();
                    refreshUi.run();
                }
            }

            @Override
            public void beginRename(ChatStore.Summary chat) {
                expandedId[0] = chat.id;
                renamingId[0] = chat.id;
                pendingDeleteId[0] = null;
                refreshUi.run();
            }

            @Override
            public void cancelRename() {
                renamingId[0] = null;
                refreshUi.run();
            }

            @Override
            public void commitRename(ChatStore.Summary chat, String newTitle) {
                String savedTitle = callbacks != null ? callbacks.onRename(chat.id, newTitle) : null;
                renamingId[0] = null;
                if (savedTitle != null) {
                    for (int i = 0; i < allChats.size(); i++) {
                        ChatStore.Summary cur = allChats.get(i);
                        if (cur.id.equals(chat.id)) {
                            allChats.set(i, new ChatStore.Summary(
                                    cur.id, savedTitle, cur.preview, cur.updated,
                                    cur.hasAttachment, cur.hasRememberedDoc, cur.hasWebLookups, cur.pinned));
                            break;
                        }
                    }
                    Toast.makeText(ctx, "Chat renamed", Toast.LENGTH_SHORT).show();
                }
                refreshUi.run();
            }

            @Override
            public void requestDelete(ChatStore.Summary chat) {
                if (!chat.id.equals(pendingDeleteId[0])) {
                    pendingDeleteId[0] = chat.id;
                    refreshUi.run();
                    return;
                }
                pendingDeleteId[0] = null;
                if (callbacks != null) callbacks.onDelete(chat.id);
                if (chat.id.equals(activeId[0])) activeId[0] = null;
                if (chat.id.equals(expandedId[0])) expandedId[0] = null;
                if (chat.id.equals(renamingId[0])) renamingId[0] = null;
                for (int i = 0; i < allChats.size(); i++) {
                    if (allChats.get(i).id.equals(chat.id)) {
                        allChats.remove(i);
                        break;
                    }
                }
                Toast.makeText(ctx, "Chat deleted", Toast.LENGTH_SHORT).show();
                refreshUi.run();
            }
        };

        adapterRef[0] = new ChatListAdapter(ctx, host);
        listView.setAdapter(adapterRef[0]);

        searchInput.addTextChangedListener(new TextWatcher() {
            @Override public void beforeTextChanged(CharSequence s, int start, int count, int after) {}
            @Override public void onTextChanged(CharSequence s, int start, int before, int count) {}
            @Override public void afterTextChanged(Editable s) {
                searchQuery[0] = s != null ? s.toString() : "";
                clearSearch.setVisibility(searchQuery[0].isEmpty() ? View.GONE : View.VISIBLE);
                refreshUi.run();
            }
        });

        refreshUi.run();

        Dialog dialog = PhosphorTheme.createBottomSheetDialog(ctx, root, true);
        dialogRef[0] = dialog;
        dialog.show();
    }

    private interface RowHost {
        void open(ChatStore.Summary chat);
        void toggleExpand(ChatStore.Summary chat);
        void togglePin(ChatStore.Summary chat);
        void beginRename(ChatStore.Summary chat);
        void cancelRename();
        void commitRename(ChatStore.Summary chat, String newTitle);
        void requestDelete(ChatStore.Summary chat);
    }

    private static final class ChatListAdapter extends BaseAdapter {
        private final Context ctx;
        private final RowHost host;
        private final ZoneId zone = ZoneId.systemDefault();
        private List<ChatListFormat.Row> rows = new ArrayList<>();
        private long nowMs;
        private String activeId;
        private String expandedId;
        private String renamingId;
        private String pendingDeleteId;

        ChatListAdapter(Context ctx, RowHost host) {
            this.ctx = ctx;
            this.host = host;
        }

        void update(List<ChatStore.Summary> chats, String activeId, String expandedId,
                    String renamingId, String pendingDeleteId) {
            this.activeId = activeId;
            this.expandedId = expandedId;
            this.renamingId = renamingId;
            this.pendingDeleteId = pendingDeleteId;
            this.nowMs = System.currentTimeMillis();
            this.rows = ChatListFormat.buildRows(chats, nowMs, zone);
            notifyDataSetChanged();
        }

        @Override public int getCount() { return rows.size(); }
        @Override public ChatListFormat.Row getItem(int position) { return rows.get(position); }
        @Override public long getItemId(int position) { return position; }
        @Override public int getViewTypeCount() { return 2; }
        @Override public int getItemViewType(int position) { return rows.get(position).type; }
        @Override public boolean areAllItemsEnabled() { return false; }
        @Override public boolean isEnabled(int position) { return rows.get(position).type == ChatListFormat.Row.TYPE_CHAT; }

        @Override
        public View getView(int position, View convertView, ViewGroup parent) {
            ChatListFormat.Row row = rows.get(position);
            if (row.type == ChatListFormat.Row.TYPE_HEADER) {
                LinearLayout wrap;
                TextView tv;
                if (convertView == null) {
                    wrap = new LinearLayout(ctx);
                    wrap.setPadding(PhosphorTheme.dp(ctx, 18), PhosphorTheme.dp(ctx, 10),
                            PhosphorTheme.dp(ctx, 18), PhosphorTheme.dp(ctx, 4));
                    tv = PhosphorTheme.sectionKicker(ctx, "");
                    wrap.addView(tv);
                    wrap.setTag(tv);
                } else {
                    wrap = (LinearLayout) convertView;
                    tv = (TextView) wrap.getTag();
                }
                tv.setText(row.headerLabel.toUpperCase(java.util.Locale.US));
                return wrap;
            }

            final ChatStore.Summary chat = row.chat;
            boolean isCurrent = chat.id.equals(activeId);
            boolean isExpanded = isCurrent || chat.id.equals(expandedId);
            boolean isRenaming = chat.id.equals(renamingId);
            boolean isPendingDelete = chat.id.equals(pendingDeleteId);

            FrameLayout outer = new FrameLayout(ctx);
            outer.setPadding(PhosphorTheme.dp(ctx, 14), PhosphorTheme.dp(ctx, 3.5f),
                    PhosphorTheme.dp(ctx, 14), PhosphorTheme.dp(ctx, 3.5f));

            LinearLayout card = new LinearLayout(ctx);
            card.setOrientation(LinearLayout.VERTICAL);
            card.setPadding(PhosphorTheme.dp(ctx, 14), PhosphorTheme.dp(ctx, 11),
                    PhosphorTheme.dp(ctx, 12), PhosphorTheme.dp(ctx, 11));
            card.setBackground(isCurrent
                    ? PhosphorTheme.activeIndigoCard(ctx, 16)
                    : PhosphorTheme.rounded(ctx, PhosphorTheme.SURFACE_ROW, 16,
                            isExpanded ? PhosphorTheme.INDIGO_BORDER : PhosphorTheme.BORDER_SUBTLE, 1));

            // Top row: bold title + optional PINNED badge + relative time + overflow toggle
            LinearLayout topRow = new LinearLayout(ctx);
            topRow.setOrientation(LinearLayout.HORIZONTAL);
            topRow.setGravity(Gravity.CENTER_VERTICAL);

            TextView titleView = new TextView(ctx);
            titleView.setText(chat.title);
            titleView.setTextSize(14.5f);
            titleView.setTypeface(null, Typeface.BOLD);
            titleView.setTextColor(isCurrent ? PhosphorTheme.TEXT_PRIMARY : PhosphorTheme.TEXT_BODY);
            titleView.setSingleLine(true);
            titleView.setEllipsize(TextUtils.TruncateAt.END);
            topRow.addView(titleView, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

            if (chat.pinned) {
                TextView pinBadge = PhosphorTheme.pillIndigo(ctx, "PINNED");
                pinBadge.setTextSize(9f);
                pinBadge.setPadding(PhosphorTheme.dp(ctx, 7), PhosphorTheme.dp(ctx, 2),
                        PhosphorTheme.dp(ctx, 7), PhosphorTheme.dp(ctx, 2));
                LinearLayout.LayoutParams pblp = new LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                pblp.setMarginStart(PhosphorTheme.dp(ctx, 6));
                topRow.addView(pinBadge, pblp);
            }

            TextView timeView = new TextView(ctx);
            timeView.setText(ChatListFormat.formatRelativeTime(chat.updated, nowMs, zone));
            timeView.setTextSize(10.5f);
            timeView.setTypeface(Typeface.MONOSPACE);
            timeView.setTextColor(isCurrent ? PhosphorTheme.INDIGO_LIGHT : PhosphorTheme.TEXT_DIM);
            timeView.setSingleLine(true);
            LinearLayout.LayoutParams timeLp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            timeLp.setMarginStart(PhosphorTheme.dp(ctx, 8));
            topRow.addView(timeView, timeLp);

            if (!isCurrent) {
                TextView moreBtn = new TextView(ctx);
                moreBtn.setText(isExpanded ? "▴" : "⋮");
                moreBtn.setContentDescription("Chat actions");
                moreBtn.setTextSize(15f);
                moreBtn.setTextColor(PhosphorTheme.TEXT_MUTED);
                moreBtn.setGravity(Gravity.CENTER);
                moreBtn.setMinWidth(PhosphorTheme.dp(ctx, 32));
                moreBtn.setMinHeight(PhosphorTheme.dp(ctx, 28));
                moreBtn.setOnClickListener(v -> host.toggleExpand(chat));
                LinearLayout.LayoutParams mlp = new LinearLayout.LayoutParams(
                        PhosphorTheme.dp(ctx, 32), PhosphorTheme.dp(ctx, 28));
                mlp.setMarginStart(PhosphorTheme.dp(ctx, 4));
                topRow.addView(moreBtn, mlp);
            }
            card.addView(topRow);

            // Preview line
            if (chat.preview != null && !chat.preview.isEmpty()) {
                TextView previewView = new TextView(ctx);
                previewView.setText(chat.preview);
                previewView.setTextSize(12.5f);
                previewView.setTextColor(PhosphorTheme.TEXT_SECONDARY);
                previewView.setMaxLines(2);
                previewView.setEllipsize(TextUtils.TruncateAt.END);
                LinearLayout.LayoutParams plp = new LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                plp.topMargin = PhosphorTheme.dp(ctx, 3);
                card.addView(previewView, plp);
            }

            // Document / Remembered / Web badges
            boolean showDoc = chat.hasRememberedDoc || chat.hasAttachment;
            if (showDoc || chat.hasWebLookups) {
                LinearLayout markerRow = new LinearLayout(ctx);
                markerRow.setOrientation(LinearLayout.HORIZONTAL);
                markerRow.setGravity(Gravity.CENTER_VERTICAL);
                LinearLayout.LayoutParams mrLp = new LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                mrLp.topMargin = PhosphorTheme.dp(ctx, 6);
                if (showDoc) {
                    TextView docBadge = chat.hasRememberedDoc
                            ? PhosphorTheme.pillEmerald(ctx, "Remembered")
                            : PhosphorTheme.pillIndigo(ctx, "Document");
                    docBadge.setTextSize(10f);
                    LinearLayout.LayoutParams dlp = new LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                    dlp.setMarginEnd(PhosphorTheme.dp(ctx, 6));
                    markerRow.addView(docBadge, dlp);
                }
                if (chat.hasWebLookups) {
                    TextView webBadge = PhosphorTheme.pillIndigo(ctx, "Web");
                    webBadge.setTextSize(10f);
                    markerRow.addView(webBadge);
                }
                card.addView(markerRow, mrLp);
            }

            // Inline Rename editor OR inline Pin / Rename / Delete action pills (zero nested popups)
            if (isRenaming) {
                LinearLayout renRow = new LinearLayout(ctx);
                renRow.setOrientation(LinearLayout.HORIZONTAL);
                renRow.setGravity(Gravity.CENTER_VERTICAL);
                LinearLayout.LayoutParams rlp = new LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                rlp.topMargin = PhosphorTheme.dp(ctx, 10);

                EditText edit = new EditText(ctx);
                edit.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);
                edit.setSingleLine(true);
                edit.setHint("Title (blank for default)");
                edit.setHintTextColor(PhosphorTheme.TEXT_DIM);
                edit.setTextColor(PhosphorTheme.TEXT_PRIMARY);
                edit.setTextSize(13f);
                edit.setText(chat.title);
                edit.setSelection(edit.getText().length());
                edit.setPadding(PhosphorTheme.dp(ctx, 10), PhosphorTheme.dp(ctx, 7),
                        PhosphorTheme.dp(ctx, 10), PhosphorTheme.dp(ctx, 7));
                edit.setBackground(PhosphorTheme.rounded(ctx, PhosphorTheme.SURFACE_INPUT, 10,
                        PhosphorTheme.INDIGO_BORDER, 1));
                renRow.addView(edit, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

                TextView saveBtn = PhosphorTheme.primaryButton(ctx, "Save");
                saveBtn.setTextSize(11.5f);
                saveBtn.setPadding(PhosphorTheme.dp(ctx, 12), PhosphorTheme.dp(ctx, 7),
                        PhosphorTheme.dp(ctx, 12), PhosphorTheme.dp(ctx, 7));
                saveBtn.setOnClickListener(v -> host.commitRename(chat,
                        edit.getText() != null ? edit.getText().toString() : ""));
                LinearLayout.LayoutParams slp = new LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                slp.setMarginStart(PhosphorTheme.dp(ctx, 6));
                renRow.addView(saveBtn, slp);

                TextView cancelBtn = PhosphorTheme.ghostButton(ctx, "Cancel");
                cancelBtn.setTextSize(11.5f);
                cancelBtn.setPadding(PhosphorTheme.dp(ctx, 10), PhosphorTheme.dp(ctx, 7),
                        PhosphorTheme.dp(ctx, 10), PhosphorTheme.dp(ctx, 7));
                cancelBtn.setOnClickListener(v -> host.cancelRename());
                LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                clp.setMarginStart(PhosphorTheme.dp(ctx, 6));
                renRow.addView(cancelBtn, clp);

                card.addView(renRow, rlp);
            } else if (isExpanded) {
                LinearLayout pills = new LinearLayout(ctx);
                pills.setOrientation(LinearLayout.HORIZONTAL);
                pills.setGravity(Gravity.CENTER_VERTICAL);
                LinearLayout.LayoutParams plp = new LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                plp.topMargin = PhosphorTheme.dp(ctx, 9);

                TextView pinPill = PhosphorTheme.pill(ctx,
                        chat.pinned ? "Unpin" : "Pin",
                        chat.pinned ? PhosphorTheme.INDIGO_TINT : PhosphorTheme.TEXT_SOFT,
                        chat.pinned ? PhosphorTheme.INDIGO_BG : PhosphorTheme.SURFACE_GHOST,
                        chat.pinned ? PhosphorTheme.INDIGO_BORDER : PhosphorTheme.BORDER_HAIRLINE);
                pinPill.setPadding(PhosphorTheme.dp(ctx, 11), PhosphorTheme.dp(ctx, 5),
                        PhosphorTheme.dp(ctx, 11), PhosphorTheme.dp(ctx, 5));
                pinPill.setOnClickListener(v -> host.togglePin(chat));
                pills.addView(pinPill);

                TextView renPill = PhosphorTheme.pill(ctx, "Rename",
                        PhosphorTheme.TEXT_SOFT, PhosphorTheme.SURFACE_GHOST, PhosphorTheme.BORDER_HAIRLINE);
                renPill.setPadding(PhosphorTheme.dp(ctx, 11), PhosphorTheme.dp(ctx, 5),
                        PhosphorTheme.dp(ctx, 11), PhosphorTheme.dp(ctx, 5));
                renPill.setOnClickListener(v -> host.beginRename(chat));
                LinearLayout.LayoutParams rlp = new LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                rlp.setMarginStart(PhosphorTheme.dp(ctx, 6));
                pills.addView(renPill, rlp);

                TextView delPill = PhosphorTheme.pillDanger(ctx,
                        isPendingDelete ? "Tap again to delete" : "Delete");
                delPill.setPadding(PhosphorTheme.dp(ctx, 11), PhosphorTheme.dp(ctx, 5),
                        PhosphorTheme.dp(ctx, 11), PhosphorTheme.dp(ctx, 5));
                delPill.setOnClickListener(v -> host.requestDelete(chat));
                LinearLayout.LayoutParams dlp = new LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                dlp.setMarginStart(PhosphorTheme.dp(ctx, 6));
                pills.addView(delPill, dlp);

                card.addView(pills, plp);
            }

            card.setOnClickListener(v -> {
                if (!isRenaming) host.open(chat);
            });
            card.setOnLongClickListener(v -> {
                host.toggleExpand(chat);
                return true;
            });

            outer.addView(card, new FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
            return outer;
        }
    }
}
