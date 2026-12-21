package com.thinkoff.tensorfold;

import android.app.AlertDialog;
import android.content.Context;
import android.content.res.ColorStateList;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.ColorDrawable;
import android.graphics.drawable.Drawable;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.RippleDrawable;
import android.text.InputType;
import android.text.TextUtils;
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
import java.util.List;

/**
 * Redesigned Chats popup: rounded cards grouped under Today / Yesterday / Earlier this week / Older,
 * bold title + 2-line muted preview + right-aligned relative time, active-chat accent highlight,
 * document/remembered/web markers, 48 dp touch targets for open/rename/delete, and ViewHolder-recycled
 * rows with zero layout or drawable churn during scrolling.
 */
final class ChatListDialog {
    interface Callbacks {
        void onOpen(String chatId);
        /** Returns the new saved title, or null on failure. */
        String onRename(String chatId, String newTitle);
        void onDelete(String chatId);
    }

    private ChatListDialog() {}

    static void show(Context ctx, List<ChatStore.Summary> initialChats, String currentChatId,
                     boolean appDarkTheme, Callbacks callbacks) {
        if (initialChats == null || initialChats.isEmpty()) {
            Toast.makeText(ctx, "No saved chats yet. Each chat is kept here when you start a new one.",
                    Toast.LENGTH_LONG).show();
            return;
        }

        final ChatListFormat.Palette pal = ChatListFormat.Palette.forAppTheme(appDarkTheme);
        final int dialogTheme = pal.dark
                ? android.R.style.Theme_Material_Dialog_Alert
                : android.R.style.Theme_Material_Light_Dialog_Alert;
        final float density = ctx.getResources().getDisplayMetrics().density;
        final List<ChatStore.Summary> chats = new ArrayList<>(initialChats);
        final String[] activeId = {currentChatId};

        LinearLayout root = new LinearLayout(ctx);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(pal.popupBg);

        // Popup header bar: "Chats" title, count pill, and 48dp Close button
        LinearLayout headerBar = new LinearLayout(ctx);
        headerBar.setOrientation(LinearLayout.HORIZONTAL);
        headerBar.setGravity(Gravity.CENTER_VERTICAL);
        headerBar.setPadding(dp(density, 16), dp(density, 10), dp(density, 6), dp(density, 6));

        TextView titleView = new TextView(ctx);
        titleView.setText("Chats");
        titleView.setTextSize(18f);
        titleView.setTypeface(null, Typeface.BOLD);
        titleView.setTextColor(pal.titleColor);
        headerBar.addView(titleView);

        TextView countBadge = new TextView(ctx);
        countBadge.setText(String.valueOf(chats.size()));
        countBadge.setTextSize(12f);
        countBadge.setTextColor(pal.badgeText);
        countBadge.setPadding(dp(density, 8), dp(density, 2), dp(density, 8), dp(density, 2));
        countBadge.setBackground(pillDrawable(pal.badgeBg, pal.badgeBorder, dp(density, 10), dp(density, 1)));
        LinearLayout.LayoutParams countLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        countLp.setMarginStart(dp(density, 8));
        headerBar.addView(countBadge, countLp);

        View spacer = new View(ctx);
        headerBar.addView(spacer, new LinearLayout.LayoutParams(0, 1, 1f));

        TextView closeBtn = new TextView(ctx);
        closeBtn.setText("✕");
        closeBtn.setContentDescription("Close chats");
        closeBtn.setTextSize(16f);
        closeBtn.setTextColor(pal.actionTint);
        closeBtn.setGravity(Gravity.CENTER);
        closeBtn.setMinWidth(dp(density, 48));
        closeBtn.setMinHeight(dp(density, 48));
        closeBtn.setBackground(circleRipple(pal.rippleColor));
        headerBar.addView(closeBtn, new LinearLayout.LayoutParams(dp(density, 48), dp(density, 48)));
        root.addView(headerBar, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));

        final AlertDialog[] dialogRef = new AlertDialog[1];

        final ListView listView = new ListView(ctx) {
            @Override
            protected void onMeasure(int widthMeasureSpec, int heightMeasureSpec) {
                int maxH = (int) (getResources().getDisplayMetrics().heightPixels * 0.68f);
                int clampedH = View.MeasureSpec.makeMeasureSpec(Math.max(dp(density, 220), maxH), View.MeasureSpec.AT_MOST);
                super.onMeasure(widthMeasureSpec, clampedH);
            }
        };
        listView.setDivider(null);
        listView.setDividerHeight(0);
        listView.setClipToPadding(false);
        listView.setPadding(0, dp(density, 2), 0, dp(density, 12));
        listView.setSelector(new ColorDrawable(Color.TRANSPARENT));
        listView.setCacheColorHint(pal.popupBg);
        listView.setOverScrollMode(View.OVER_SCROLL_IF_CONTENT_SCROLLS);

        final ChatListAdapter[] adapterRef = new ChatListAdapter[1];
        final Runnable refreshUi = () -> {
            if (chats.isEmpty()) {
                if (dialogRef[0] != null) dialogRef[0].dismiss();
                return;
            }
            countBadge.setText(String.valueOf(chats.size()));
            adapterRef[0].setChats(chats, activeId[0]);
        };

        final ActionHost actionHost = new ActionHost() {
            @Override
            public void open(ChatStore.Summary chat) {
                if (dialogRef[0] != null) dialogRef[0].dismiss();
                callbacks.onOpen(chat.id);
            }

            @Override
            public void showActions(ChatStore.Summary chat) {
                boolean isCurrent = chat.id.equals(activeId[0]);
                final String[] items = isCurrent
                        ? new String[]{"Rename", "Delete"}
                        : new String[]{"Open", "Rename", "Delete"};
                new AlertDialog.Builder(ctx, dialogTheme)
                        .setTitle(chat.title)
                        .setItems(items, (d, which) -> {
                            String chosen = items[which];
                            if ("Open".equals(chosen)) {
                                open(chat);
                            } else if ("Rename".equals(chosen)) {
                                promptRename(ctx, dialogTheme, pal, density, chat, chats, callbacks, refreshUi);
                            } else if ("Delete".equals(chosen)) {
                                promptDelete(ctx, dialogTheme, chat, chats, activeId, callbacks, refreshUi);
                            }
                        })
                        .setNegativeButton("Cancel", null)
                        .show();
            }
        };

        adapterRef[0] = new ChatListAdapter(ctx, pal, density, chats, activeId[0], actionHost);
        listView.setAdapter(adapterRef[0]);
        root.addView(listView, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));

        AlertDialog dialog = new AlertDialog.Builder(ctx, dialogTheme)
                .setView(root)
                .create();
        dialogRef[0] = dialog;
        closeBtn.setOnClickListener(v -> dialog.dismiss());
        dialog.show();
        if (dialog.getWindow() != null) {
            dialog.getWindow().setBackgroundDrawable(
                    pillDrawable(pal.popupBg, pal.cardBorder, dp(density, 18), dp(density, 1)));
        }
    }

    private static void promptRename(Context ctx, int dialogTheme, ChatListFormat.Palette pal, float density,
                                     ChatStore.Summary chat, List<ChatStore.Summary> chats,
                                     Callbacks callbacks, Runnable refreshUi) {
        FrameLayout wrap = new FrameLayout(ctx);
        wrap.setPadding(dp(density, 20), dp(density, 12), dp(density, 20), dp(density, 4));
        EditText edit = new EditText(ctx);
        edit.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);
        edit.setSingleLine(true);
        edit.setHint("Chat title (leave blank for default)");
        edit.setText(chat.title);
        edit.setSelectAllOnFocus(true);
        edit.setTextColor(pal.titleColor);
        edit.setHintTextColor(pal.timeColor);
        edit.setMinHeight(dp(density, 48));
        wrap.addView(edit, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.WRAP_CONTENT));

        new AlertDialog.Builder(ctx, dialogTheme)
                .setTitle("Rename chat")
                .setView(wrap)
                .setPositiveButton("Save", (d, w) -> {
                    String entered = edit.getText() != null ? edit.getText().toString() : "";
                    String savedTitle = callbacks.onRename(chat.id, entered);
                    if (savedTitle != null) {
                        for (int i = 0; i < chats.size(); i++) {
                            ChatStore.Summary cur = chats.get(i);
                            if (cur.id.equals(chat.id)) {
                                chats.set(i, new ChatStore.Summary(
                                        cur.id, savedTitle, cur.preview, cur.updated,
                                        cur.hasAttachment, cur.hasRememberedDoc, cur.hasWebLookups));
                                break;
                            }
                        }
                        refreshUi.run();
                        Toast.makeText(ctx, "Chat renamed", Toast.LENGTH_SHORT).show();
                    }
                })
                .setNegativeButton("Cancel", null)
                .show();
    }

    private static void promptDelete(Context ctx, int dialogTheme, ChatStore.Summary chat,
                                     List<ChatStore.Summary> chats, String[] activeId,
                                     Callbacks callbacks, Runnable refreshUi) {
        new AlertDialog.Builder(ctx, dialogTheme)
                .setTitle("Delete this chat?")
                .setMessage(chat.title + "\n\nIt is removed from this phone and cannot be brought back.")
                .setPositiveButton("Delete", (d, w) -> {
                    callbacks.onDelete(chat.id);
                    if (chat.id.equals(activeId[0])) activeId[0] = null;
                    for (int i = 0; i < chats.size(); i++) {
                        if (chats.get(i).id.equals(chat.id)) {
                            chats.remove(i);
                            break;
                        }
                    }
                    refreshUi.run();
                    Toast.makeText(ctx, "Chat deleted", Toast.LENGTH_SHORT).show();
                })
                .setNegativeButton("Cancel", null)
                .show();
    }

    private interface ActionHost {
        void open(ChatStore.Summary chat);
        void showActions(ChatStore.Summary chat);
    }

    private static final class ChatListAdapter extends BaseAdapter {
        private final Context ctx;
        private final ChatListFormat.Palette pal;
        private final float density;
        private final ActionHost host;
        private final ZoneId zone = ZoneId.systemDefault();
        private List<ChatListFormat.Row> rows = new ArrayList<>();
        private long nowMs;
        private String activeChatId;

        ChatListAdapter(Context ctx, ChatListFormat.Palette pal, float density,
                        List<ChatStore.Summary> chats, String activeChatId, ActionHost host) {
            this.ctx = ctx;
            this.pal = pal;
            this.density = density;
            this.host = host;
            setChats(chats, activeChatId);
        }

        void setChats(List<ChatStore.Summary> chats, String activeChatId) {
            this.activeChatId = activeChatId;
            this.nowMs = System.currentTimeMillis();
            this.rows = ChatListFormat.buildRows(chats, nowMs, zone);
            notifyDataSetChanged();
        }

        @Override
        public int getCount() {
            return rows.size();
        }

        @Override
        public ChatListFormat.Row getItem(int position) {
            return rows.get(position);
        }

        @Override
        public long getItemId(int position) {
            return position;
        }

        @Override
        public int getViewTypeCount() {
            return 2;
        }

        @Override
        public int getItemViewType(int position) {
            return rows.get(position).type;
        }

        @Override
        public boolean areAllItemsEnabled() {
            return false;
        }

        @Override
        public boolean isEnabled(int position) {
            return rows.get(position).type == ChatListFormat.Row.TYPE_CHAT;
        }

        @Override
        public View getView(int position, View convertView, ViewGroup parent) {
            ChatListFormat.Row row = rows.get(position);
            if (row.type == ChatListFormat.Row.TYPE_HEADER) {
                HeaderHolder hh;
                if (convertView == null) {
                    hh = createHeaderHolder(ctx, pal, density);
                    convertView = hh.root;
                    convertView.setTag(hh);
                } else {
                    hh = (HeaderHolder) convertView.getTag();
                }
                hh.label.setText(row.headerLabel);
                return convertView;
            }

            CardHolder ch;
            if (convertView == null) {
                ch = createCardHolder(ctx, pal, density, host);
                convertView = ch.root;
                convertView.setTag(ch);
            } else {
                ch = (CardHolder) convertView.getTag();
            }
            bindCardHolder(ch, row.chat, row.chat.id.equals(activeChatId), nowMs, zone);
            return convertView;
        }
    }

    private static final class HeaderHolder {
        final LinearLayout root;
        final TextView label;

        HeaderHolder(LinearLayout root, TextView label) {
            this.root = root;
            this.label = label;
        }
    }

    private static final class CardHolder {
        final FrameLayout root;
        final LinearLayout card;
        final View accentBar;
        final TextView titleView;
        final TextView timeView;
        final TextView previewView;
        final LinearLayout markerRow;
        final TextView docBadge;
        final TextView webBadge;
        final TextView moreBtn;
        final Drawable normalCardBg;
        final Drawable activeCardBg;
        Boolean boundActive;
        ChatStore.Summary boundChat;

        CardHolder(FrameLayout root, LinearLayout card, View accentBar,
                   TextView titleView, TextView timeView, TextView previewView,
                   LinearLayout markerRow, TextView docBadge, TextView webBadge,
                   TextView moreBtn, Drawable normalCardBg, Drawable activeCardBg) {
            this.root = root;
            this.card = card;
            this.accentBar = accentBar;
            this.titleView = titleView;
            this.timeView = timeView;
            this.previewView = previewView;
            this.markerRow = markerRow;
            this.docBadge = docBadge;
            this.webBadge = webBadge;
            this.moreBtn = moreBtn;
            this.normalCardBg = normalCardBg;
            this.activeCardBg = activeCardBg;
        }
    }

    private static HeaderHolder createHeaderHolder(Context ctx, ChatListFormat.Palette pal, float density) {
        LinearLayout root = new LinearLayout(ctx);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(dp(density, 16), dp(density, 10), dp(density, 16), dp(density, 4));
        TextView tv = new TextView(ctx);
        tv.setTextSize(11.5f);
        tv.setTypeface(null, Typeface.BOLD);
        tv.setAllCaps(true);
        tv.setLetterSpacing(0.06f);
        tv.setTextColor(pal.headerColor);
        root.addView(tv);
        return new HeaderHolder(root, tv);
    }

    private static CardHolder createCardHolder(Context ctx, ChatListFormat.Palette pal, float density, ActionHost host) {
        // Outer wrapper provides crisp spacing between cards (8dp vertical gap, 12dp side insets)
        FrameLayout root = new FrameLayout(ctx);
        root.setPadding(dp(density, 12), dp(density, 4), dp(density, 12), dp(density, 4));

        Drawable normalBg = cardRippleDrawable(pal.cardBg, pal.cardBorder, pal.rippleColor, dp(density, 14), dp(density, 1));
        Drawable activeBg = cardRippleDrawable(pal.activeCardBg, pal.activeCardBorder, pal.rippleColor, dp(density, 14), dp(density, 1));

        LinearLayout card = new LinearLayout(ctx);
        card.setOrientation(LinearLayout.HORIZONTAL);
        card.setGravity(Gravity.CENTER_VERTICAL);
        card.setBaselineAligned(false);
        card.setMinimumHeight(dp(density, 64));
        card.setBackground(normalBg);
        card.setClickable(true);
        card.setFocusable(true);

        // Left accent edge for currently open chat (INVISIBLE when inactive -> zero relayout on recycle)
        View accentBar = new View(ctx);
        GradientDrawable barBg = new GradientDrawable();
        barBg.setColor(pal.activeAccentBar);
        barBg.setCornerRadius(dp(density, 2));
        accentBar.setBackground(barBg);
        LinearLayout.LayoutParams barLp = new LinearLayout.LayoutParams(dp(density, 4), LinearLayout.LayoutParams.MATCH_PARENT);
        barLp.setMargins(dp(density, 6), dp(density, 10), dp(density, 8), dp(density, 10));
        card.addView(accentBar, barLp);

        // Main text column
        LinearLayout content = new LinearLayout(ctx);
        content.setOrientation(LinearLayout.VERTICAL);
        content.setPadding(0, dp(density, 11), dp(density, 4), dp(density, 11));

        // Top row: bold 1-line title + small right-aligned relative time
        LinearLayout topRow = new LinearLayout(ctx);
        topRow.setOrientation(LinearLayout.HORIZONTAL);
        topRow.setGravity(Gravity.CENTER_VERTICAL);

        TextView titleView = new TextView(ctx);
        titleView.setTextSize(15f);
        titleView.setTypeface(null, Typeface.BOLD);
        titleView.setTextColor(pal.titleColor);
        titleView.setSingleLine(true);
        titleView.setMaxLines(1);
        titleView.setEllipsize(TextUtils.TruncateAt.END);
        topRow.addView(titleView, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        TextView timeView = new TextView(ctx);
        timeView.setTextSize(11.5f);
        timeView.setTextColor(pal.timeColor);
        timeView.setSingleLine(true);
        timeView.setGravity(Gravity.END);
        LinearLayout.LayoutParams timeLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        timeLp.setMarginStart(dp(density, 8));
        topRow.addView(timeView, timeLp);
        content.addView(topRow, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));

        // 1-2 line muted preview from latest message
        TextView previewView = new TextView(ctx);
        previewView.setTextSize(13f);
        previewView.setTextColor(pal.previewColor);
        previewView.setMaxLines(2);
        previewView.setEllipsize(TextUtils.TruncateAt.END);
        previewView.setLineSpacing(dp(density, 1), 1.0f);
        LinearLayout.LayoutParams prevLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        prevLp.topMargin = dp(density, 3);
        content.addView(previewView, prevLp);

        // Optional small marker pills (pre-created once; visibility toggled on bind)
        LinearLayout markerRow = new LinearLayout(ctx);
        markerRow.setOrientation(LinearLayout.HORIZONTAL);
        markerRow.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams mrLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        mrLp.topMargin = dp(density, 6);

        TextView docBadge = createMarkerBadge(ctx, pal, density);
        LinearLayout.LayoutParams dbLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        dbLp.setMarginEnd(dp(density, 6));
        markerRow.addView(docBadge, dbLp);

        TextView webBadge = createMarkerBadge(ctx, pal, density);
        webBadge.setText("🌐 Web");
        markerRow.addView(webBadge);

        content.addView(markerRow, mrLp);
        card.addView(content, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        // Right-side overflow menu button (strict >= 48dp touch target)
        TextView moreBtn = new TextView(ctx);
        moreBtn.setText("⋮");
        moreBtn.setContentDescription("Chat actions");
        moreBtn.setTextSize(19f);
        moreBtn.setTextColor(pal.actionTint);
        moreBtn.setGravity(Gravity.CENTER);
        moreBtn.setMinWidth(dp(density, 48));
        moreBtn.setMinHeight(dp(density, 48));
        moreBtn.setBackground(circleRipple(pal.rippleColor));
        moreBtn.setClickable(true);
        moreBtn.setFocusable(true);
        card.addView(moreBtn, new LinearLayout.LayoutParams(dp(density, 48), dp(density, 48)));

        root.addView(card, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.WRAP_CONTENT));

        final CardHolder holder = new CardHolder(
                root, card, accentBar, titleView, timeView, previewView,
                markerRow, docBadge, webBadge, moreBtn, normalBg, activeBg);

        card.setOnClickListener(v -> {
            if (holder.boundChat != null) host.open(holder.boundChat);
        });
        card.setOnLongClickListener(v -> {
            if (holder.boundChat != null) host.showActions(holder.boundChat);
            return true;
        });
        moreBtn.setOnClickListener(v -> {
            if (holder.boundChat != null) host.showActions(holder.boundChat);
        });
        return holder;
    }

    private static void bindCardHolder(CardHolder h, ChatStore.Summary chat, boolean isCurrent,
                                       long nowMs, ZoneId zone) {
        h.boundChat = chat;
        if (h.boundActive == null || h.boundActive != isCurrent) {
            h.boundActive = isCurrent;
            h.card.setBackground(isCurrent ? h.activeCardBg : h.normalCardBg);
            h.accentBar.setVisibility(isCurrent ? View.VISIBLE : View.INVISIBLE);
        }
        h.titleView.setText(chat.title);
        h.timeView.setText(ChatListFormat.formatRelativeTime(chat.updated, nowMs, zone));

        if (chat.preview != null && !chat.preview.isEmpty()) {
            h.previewView.setText(chat.preview);
            h.previewView.setVisibility(View.VISIBLE);
        } else {
            h.previewView.setVisibility(View.GONE);
        }

        boolean showDoc = chat.hasRememberedDoc || chat.hasAttachment;
        if (showDoc) {
            h.docBadge.setText(chat.hasRememberedDoc ? "📄 Remembered" : "📎 Document");
            h.docBadge.setVisibility(View.VISIBLE);
        } else {
            h.docBadge.setVisibility(View.GONE);
        }
        h.webBadge.setVisibility(chat.hasWebLookups ? View.VISIBLE : View.GONE);
        h.markerRow.setVisibility((showDoc || chat.hasWebLookups) ? View.VISIBLE : View.GONE);
    }

    private static TextView createMarkerBadge(Context ctx, ChatListFormat.Palette pal, float density) {
        TextView tv = new TextView(ctx);
        tv.setTextSize(11f);
        tv.setTextColor(pal.badgeText);
        tv.setSingleLine(true);
        tv.setPadding(dp(density, 7), dp(density, 2), dp(density, 7), dp(density, 2));
        tv.setBackground(pillDrawable(pal.badgeBg, pal.badgeBorder, dp(density, 8), dp(density, 1)));
        return tv;
    }

    private static Drawable pillDrawable(int fill, int stroke, int radiusPx, int strokePx) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(fill);
        d.setCornerRadius(radiusPx);
        if (strokePx > 0 && stroke != 0) d.setStroke(strokePx, stroke);
        return d;
    }

    private static Drawable cardRippleDrawable(int fill, int stroke, int rippleColor, int radiusPx, int strokePx) {
        GradientDrawable content = new GradientDrawable();
        content.setColor(fill);
        content.setCornerRadius(radiusPx);
        if (strokePx > 0 && stroke != 0) content.setStroke(strokePx, stroke);
        GradientDrawable mask = new GradientDrawable();
        mask.setColor(Color.WHITE);
        mask.setCornerRadius(radiusPx);
        return new RippleDrawable(ColorStateList.valueOf(rippleColor), content, mask);
    }

    private static Drawable circleRipple(int rippleColor) {
        GradientDrawable mask = new GradientDrawable();
        mask.setShape(GradientDrawable.OVAL);
        mask.setColor(Color.WHITE);
        return new RippleDrawable(ColorStateList.valueOf(rippleColor), null, mask);
    }

    private static int dp(float density, int v) {
        return Math.round(v * density);
    }
}
