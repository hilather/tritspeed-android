package com.thinkoff.tensorfold;

import android.app.Activity;
import android.app.Dialog;
import android.content.Context;
import android.content.res.ColorStateList;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.ColorDrawable;
import android.graphics.drawable.Drawable;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.LayerDrawable;
import android.os.Build;
import android.text.TextUtils;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.view.WindowManager;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

/**
 * Phosphor OLED Design System tokens and reusable pure-Android UI primitives:
 * True #000000 OLED canvas, specular-edge smoked glass cards & bottom sheets,
 * electric indigo (#6366F1) + emerald (#34D399) accents, custom pill switches,
 * segmented controls, and zero-stock-AlertDialog modal sheets.
 */
final class PhosphorTheme {
    private PhosphorTheme() {}

    // ---------- 1. Color Tokens (True-Black OLED) ----------
    static final int BG_CANVAS = 0xFF000000;
    static final int SURFACE_GLASS = 0xE0141620;        // rgba(20, 22, 32, 0.88)
    static final int SURFACE_GLASS_STRONG = 0xF4141620; // rgba(20, 22, 32, 0.96)
    static final int SURFACE_CARD = 0xE612141C;         // rgba(18, 20, 28, 0.90)
    static final int SURFACE_SHEET = 0xF710121A;        // rgba(16, 18, 26, 0.97)
    static final int SURFACE_ROW = 0x0AFFFFFF;          // rgba(255, 255, 255, 0.04)
    static final int SURFACE_GHOST = 0x12FFFFFF;        // rgba(255, 255, 255, 0.07)
    static final int SURFACE_INPUT = 0x8C000000;        // rgba(0, 0, 0, 0.55)
    static final int STAGE_TOP = 0xFF0D1020;
    static final int STAGE_BOTTOM = 0xFF07080F;

    static final int BORDER_SUBTLE = 0x10FFFFFF;        // rgba(255, 255, 255, 0.06)
    static final int BORDER_HAIRLINE = 0x17FFFFFF;      // rgba(255, 255, 255, 0.09)
    static final int BORDER_STRONG = 0x1FFFFFFF;        // rgba(255, 255, 255, 0.12)
    static final int BORDER_SPECULAR = 0x2EFFFFFF;      // rgba(255, 255, 255, 0.18)

    static final int TEXT_PRIMARY = 0xFFFFFFFF;
    static final int TEXT_BODY = 0xFFF0F2FF;
    static final int TEXT_SOFT = 0xFFD8DDF5;
    static final int TEXT_SECONDARY = 0xFF9DA4C4;
    static final int TEXT_MUTED = 0xFF8C92B0;
    static final int TEXT_DIM = 0xFF6C7390;
    static final int TEXT_KICKER = 0xFF7E85A3;

    static final int INDIGO = 0xFF6366F1;
    static final int INDIGO_DARK = 0xFF4F46E5;
    static final int INDIGO_SOFT = 0xFF818CF8;
    static final int INDIGO_LIGHT = 0xFFA5B4FC;
    static final int INDIGO_TINT = 0xFFC7D2FE;
    static final int INDIGO_BG = 0x2E6366F1;            // rgba(99, 102, 241, 0.18)
    static final int INDIGO_BG_SOFT = 0x176366F1;       // rgba(99, 102, 241, 0.09)
    static final int INDIGO_BORDER = 0x66818CF8;        // rgba(129, 140, 248, 0.40)

    static final int EMERALD = 0xFF34D399;
    static final int EMERALD_SOLID = 0xFF10B981;
    static final int EMERALD_BG = 0x1F34D399;           // rgba(52, 211, 153, 0.12)
    static final int EMERALD_BORDER = 0x4734D399;       // rgba(52, 211, 153, 0.28)

    static final int AMBER = 0xFFFBBF24;
    static final int AMBER_BG = 0x1FFBBF24;
    static final int AMBER_BORDER = 0x4DFBBF24;

    static final int DANGER = 0xFFEF4444;
    static final int DANGER_TEXT = 0xFFFCA5A5;
    static final int DANGER_BG = 0x24EF4444;
    static final int DANGER_BORDER = 0x55EF4444;

    // ---------- 2. Sizing & Drawable Factories ----------

    static int dp(Context c, float v) {
        return Math.round(v * c.getResources().getDisplayMetrics().density);
    }

    static Drawable rounded(Context c, int fill, float radiusDp, int strokeColor, int strokePx) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(fill);
        d.setCornerRadius(dp(c, radiusDp));
        if (strokePx > 0 && strokeColor != 0) d.setStroke(strokePx, strokeColor);
        return d;
    }

    static Drawable roundedRadii(Context c, int fill, float tl, float tr, float br, float bl, int strokeColor, int strokePx) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(fill);
        float dtl = dp(c, tl), dtr = dp(c, tr), dbr = dp(c, br), dbl = dp(c, bl);
        d.setCornerRadii(new float[]{dtl, dtl, dtr, dtr, dbr, dbr, dbl, dbl});
        if (strokePx > 0 && strokeColor != 0) d.setStroke(strokePx, strokeColor);
        return d;
    }

    /** Smoked-glass card with subtle specular top edge highlight. */
    static Drawable glassCard(Context c, float radiusDp) {
        return glassCard(c, SURFACE_GLASS, radiusDp, BORDER_HAIRLINE, BORDER_SPECULAR);
    }

    static Drawable glassCard(Context c, int fill, float radiusDp, int borderColor, int topHighlight) {
        GradientDrawable topEdge = new GradientDrawable();
        topEdge.setColor(topHighlight);
        topEdge.setCornerRadius(dp(c, radiusDp));

        GradientDrawable body = new GradientDrawable();
        body.setColor(fill);
        body.setCornerRadius(dp(c, radiusDp));
        body.setStroke(1, borderColor);

        LayerDrawable ld = new LayerDrawable(new Drawable[]{topEdge, body});
        ld.setLayerInset(1, 0, 1, 0, 0);
        return ld;
    }

    static Drawable activeIndigoCard(Context c, float radiusDp) {
        GradientDrawable d = new GradientDrawable(
                GradientDrawable.Orientation.TL_BR,
                new int[]{0xFF1A1D36, 0xFF12141E});
        d.setCornerRadius(dp(c, radiusDp));
        d.setStroke(dp(c, 1), 0x736366F1);
        return d;
    }

    static Drawable userBubble(Context c) {
        GradientDrawable d = new GradientDrawable(
                GradientDrawable.Orientation.TL_BR,
                new int[]{INDIGO_DARK, INDIGO});
        float r20 = dp(c, 20), r4 = dp(c, 4);
        d.setCornerRadii(new float[]{r20, r20, r20, r20, r4, r4, r20, r20});
        return d;
    }

    static Drawable canvasStageBg(Context c, float radiusDp) {
        GradientDrawable d = new GradientDrawable(
                GradientDrawable.Orientation.TL_BR,
                new int[]{STAGE_TOP, STAGE_BOTTOM});
        d.setCornerRadius(dp(c, radiusDp));
        d.setStroke(1, 0x47818CF8);
        return d;
    }

    static Drawable bottomSheetBg(Context c) {
        GradientDrawable top = new GradientDrawable();
        top.setColor(BORDER_SPECULAR);
        float r = dp(c, 32);
        top.setCornerRadii(new float[]{r, r, r, r, 0, 0, 0, 0});

        GradientDrawable fill = new GradientDrawable();
        fill.setColor(SURFACE_SHEET);
        fill.setCornerRadii(new float[]{r, r, r, r, 0, 0, 0, 0});

        LayerDrawable ld = new LayerDrawable(new Drawable[]{top, fill});
        ld.setLayerInset(1, 0, 1, 0, 0);
        return ld;
    }

    static Drawable circle(int fill, int strokeColor, int strokePx) {
        GradientDrawable d = new GradientDrawable();
        d.setShape(GradientDrawable.OVAL);
        d.setColor(fill);
        if (strokePx > 0 && strokeColor != 0) d.setStroke(strokePx, strokeColor);
        return d;
    }

    static Drawable homeOrbBg(Context c) {
        GradientDrawable d = new GradientDrawable(
                GradientDrawable.Orientation.TL_BR,
                new int[]{0x476366F1, 0xE610121C});
        d.setCornerRadius(dp(c, 20));
        d.setStroke(1, 0x4DA5B4FC);
        return d;
    }

    static Drawable homeRadialBackdrop() {
        GradientDrawable d = new GradientDrawable();
        d.setGradientType(GradientDrawable.RADIAL_GRADIENT);
        d.setColors(new int[]{0x286366F1, 0x00000000});
        d.setGradientCenter(0.5f, 0.14f);
        d.setGradientRadius(620f);
        return d;
    }

    // ---------- 3. Typography & Small Component Builders ----------

    static TextView sectionKicker(Context c, String label) {
        TextView tv = new TextView(c);
        tv.setText(label.toUpperCase(java.util.Locale.US));
        tv.setTextSize(10f);
        tv.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        tv.setTextColor(TEXT_KICKER);
        tv.setLetterSpacing(0.08f);
        return tv;
    }

    static TextView pill(Context c, String text, int textColor, int bgColor, int borderColor) {
        TextView tv = new TextView(c);
        tv.setText(text);
        tv.setTextSize(10.5f);
        tv.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        tv.setTextColor(textColor);
        tv.setGravity(Gravity.CENTER);
        tv.setSingleLine(true);
        tv.setPadding(dp(c, 9), dp(c, 3.5f), dp(c, 9), dp(c, 3.5f));
        tv.setBackground(rounded(c, bgColor, 99, borderColor, 1));
        return tv;
    }

    static TextView pillEmerald(Context c, String text) {
        return pill(c, text, EMERALD, EMERALD_BG, EMERALD_BORDER);
    }

    static TextView pillIndigo(Context c, String text) {
        return pill(c, text, INDIGO_TINT, INDIGO_BG, INDIGO_BORDER);
    }

    static TextView pillAmber(Context c, String text) {
        return pill(c, text, AMBER, AMBER_BG, AMBER_BORDER);
    }

    static TextView pillDanger(Context c, String text) {
        return pill(c, text, DANGER_TEXT, DANGER_BG, DANGER_BORDER);
    }

    static TextView primaryButton(Context c, String text) {
        TextView tv = new TextView(c);
        tv.setText(text);
        tv.setTextSize(12.5f);
        tv.setTypeface(null, Typeface.BOLD);
        tv.setTextColor(TEXT_PRIMARY);
        tv.setGravity(Gravity.CENTER);
        tv.setSingleLine(true);
        tv.setPadding(dp(c, 16), dp(c, 9), dp(c, 16), dp(c, 9));
        tv.setBackground(rounded(c, INDIGO, 99, 0, 0));
        return tv;
    }

    static TextView ghostButton(Context c, String text) {
        TextView tv = new TextView(c);
        tv.setText(text);
        tv.setTextSize(12.5f);
        tv.setTypeface(null, Typeface.BOLD);
        tv.setTextColor(TEXT_SOFT);
        tv.setGravity(Gravity.CENTER);
        tv.setSingleLine(true);
        tv.setPadding(dp(c, 14), dp(c, 9), dp(c, 14), dp(c, 9));
        tv.setBackground(rounded(c, SURFACE_GHOST, 99, 0x1AFFFFFF, 1));
        return tv;
    }

    static TextView dangerButton(Context c, String text) {
        TextView tv = new TextView(c);
        tv.setText(text);
        tv.setTextSize(12.5f);
        tv.setTypeface(null, Typeface.BOLD);
        tv.setTextColor(DANGER_TEXT);
        tv.setGravity(Gravity.CENTER);
        tv.setSingleLine(true);
        tv.setPadding(dp(c, 14), dp(c, 9), dp(c, 14), dp(c, 9));
        tv.setBackground(rounded(c, DANGER_BG, 99, DANGER_BORDER, 1));
        return tv;
    }

    static TextView circleIconBtn(Context c, String glyph, int sizeDp) {
        TextView tv = new TextView(c);
        tv.setText(glyph);
        tv.setTextSize(14f);
        tv.setTextColor(TEXT_SOFT);
        tv.setGravity(Gravity.CENTER);
        tv.setBackground(circle(0x10FFFFFF, 0, 0));
        tv.setLayoutParams(new LinearLayout.LayoutParams(dp(c, sizeDp), dp(c, sizeDp)));
        return tv;
    }

    /** Crisp monochrome vector icon inside a circular glass button. */
    static ImageView circleVectorBtn(Context c, int drawableRes, int sizeDp, int iconDp,
                                     int tintColor, int bgFill, int borderColor) {
        ImageView iv = new ImageView(c);
        iv.setImageResource(drawableRes);
        iv.setImageTintList(ColorStateList.valueOf(tintColor));
        iv.setScaleType(ImageView.ScaleType.CENTER_INSIDE);
        int pad = Math.max(0, (dp(c, sizeDp) - dp(c, iconDp)) / 2);
        iv.setPadding(pad, pad, pad, pad);
        iv.setBackground(circle(bgFill, borderColor, borderColor != 0 ? 1 : 0));
        iv.setLayoutParams(new LinearLayout.LayoutParams(dp(c, sizeDp), dp(c, sizeDp)));
        return iv;
    }

    /** Monochrome vector icon + bold text pill chip (replaces mixed color emojis). */
    static LinearLayout vectorChip(Context c, int drawableRes, String text, int iconTint, int textColor,
                                   int bgColor, int borderColor) {
        LinearLayout chip = new LinearLayout(c);
        chip.setOrientation(LinearLayout.HORIZONTAL);
        chip.setGravity(Gravity.CENTER_VERTICAL);
        chip.setPadding(dp(c, 11), dp(c, 6), dp(c, 12), dp(c, 6));
        chip.setBackground(rounded(c, bgColor, 99, borderColor, 1));

        ImageView icon = new ImageView(c);
        icon.setImageResource(drawableRes);
        icon.setImageTintList(ColorStateList.valueOf(iconTint));
        LinearLayout.LayoutParams ilp = new LinearLayout.LayoutParams(dp(c, 14), dp(c, 14));
        ilp.setMarginEnd(dp(c, 6));
        chip.addView(icon, ilp);

        TextView tv = new TextView(c);
        tv.setText(text);
        tv.setTextSize(11.5f);
        tv.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        tv.setTextColor(textColor);
        tv.setSingleLine(true);
        chip.addView(tv);
        return chip;
    }

    /** Bordered smoked-glass value selector pill with crisp monochrome chevron-down icon. */
    static LinearLayout pickerValuePill(Context c, TextView valueView) {
        LinearLayout pill = new LinearLayout(c);
        pill.setOrientation(LinearLayout.HORIZONTAL);
        pill.setGravity(Gravity.CENTER_VERTICAL);
        pill.setPadding(dp(c, 11), dp(c, 6), dp(c, 9), dp(c, 6));
        pill.setBackground(rounded(c, SURFACE_GHOST, 99, BORDER_STRONG, 1));

        valueView.setTextSize(12f);
        valueView.setTypeface(null, Typeface.BOLD);
        valueView.setTextColor(INDIGO_TINT);
        valueView.setSingleLine(true);
        valueView.setEllipsize(TextUtils.TruncateAt.END);
        valueView.setMaxWidth(dp(c, 165));
        pill.addView(valueView);

        ImageView chev = new ImageView(c);
        chev.setImageResource(R.drawable.ic_phosphor_chevron_down);
        chev.setImageTintList(ColorStateList.valueOf(INDIGO_LIGHT));
        LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(dp(c, 14), dp(c, 14));
        clp.setMarginStart(dp(c, 5));
        pill.addView(chev, clp);
        return pill;
    }

    /** Pure-Android wrapping FlowLayout for multi-row chip groups (zero clipping on narrow screens). */
    static final class FlowLayout extends ViewGroup {
        private final int hGap;
        private final int vGap;

        FlowLayout(Context c, int hGapDp, int vGapDp) {
            super(c);
            this.hGap = dp(c, hGapDp);
            this.vGap = dp(c, vGapDp);
        }

        @Override
        protected void onMeasure(int widthMeasureSpec, int heightMeasureSpec) {
            int maxWidth = MeasureSpec.getMode(widthMeasureSpec) == MeasureSpec.UNSPECIFIED
                    ? Integer.MAX_VALUE : MeasureSpec.getSize(widthMeasureSpec);
            int availW = Math.max(0, maxWidth - getPaddingLeft() - getPaddingRight());
            int x = 0, y = 0, rowH = 0, maxRowW = 0;
            int childWSpec = MeasureSpec.makeMeasureSpec(availW, MeasureSpec.AT_MOST);
            int childHSpec = MeasureSpec.makeMeasureSpec(0, MeasureSpec.UNSPECIFIED);
            for (int i = 0; i < getChildCount(); i++) {
                View child = getChildAt(i);
                if (child.getVisibility() == GONE) continue;
                child.measure(childWSpec, childHSpec);
                int cw = child.getMeasuredWidth();
                int ch = child.getMeasuredHeight();
                if (x > 0 && x + hGap + cw > availW) {
                    maxRowW = Math.max(maxRowW, x);
                    x = 0;
                    y += rowH + vGap;
                    rowH = 0;
                }
                if (x > 0) x += hGap;
                x += cw;
                rowH = Math.max(rowH, ch);
            }
            maxRowW = Math.max(maxRowW, x);
            int totalH = y + rowH + getPaddingTop() + getPaddingBottom();
            int totalW = MeasureSpec.getMode(widthMeasureSpec) == MeasureSpec.EXACTLY
                    ? maxWidth : Math.min(maxWidth, maxRowW + getPaddingLeft() + getPaddingRight());
            setMeasuredDimension(totalW, resolveSize(totalH, heightMeasureSpec));
        }

        @Override
        protected void onLayout(boolean changed, int l, int t, int r, int b) {
            int availW = (r - l) - getPaddingLeft() - getPaddingRight();
            int x = getPaddingLeft();
            int y = getPaddingTop();
            int rowH = 0;
            for (int i = 0; i < getChildCount(); i++) {
                View child = getChildAt(i);
                if (child.getVisibility() == GONE) continue;
                int cw = child.getMeasuredWidth();
                int ch = child.getMeasuredHeight();
                if (x > getPaddingLeft() && (x - getPaddingLeft()) + hGap + cw > availW) {
                    x = getPaddingLeft();
                    y += rowH + vGap;
                    rowH = 0;
                }
                if (x > getPaddingLeft()) x += hGap;
                child.layout(x, y, x + cw, y + ch);
                x += cw;
                rowH = Math.max(rowH, ch);
            }
        }
    }

    static View divider(Context c) {
        View v = new View(c);
        v.setBackgroundColor(BORDER_SUBTLE);
        v.setLayoutParams(new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 1));
        return v;
    }

    /** Crisp 48dp Phosphor OLED top bar with circular vector back button, bold title, and optional right badge/views. */
    static LinearLayout buildScreenTopBar(Context c, String title, Runnable onBack, View rightView) {
        LinearLayout bar = new LinearLayout(c);
        bar.setOrientation(LinearLayout.HORIZONTAL);
        bar.setGravity(Gravity.CENTER_VERTICAL);
        bar.setBackgroundColor(BG_CANVAS);
        bar.setPadding(dp(c, 16), dp(c, 8), dp(c, 16), dp(c, 8));
        bar.setMinimumHeight(dp(c, 48));

        ImageView back = circleVectorBtn(c, R.drawable.ic_phosphor_back, 34, 18,
                TEXT_PRIMARY, 0x16FFFFFF, BORDER_HAIRLINE);
        back.setContentDescription("Back");
        back.setOnClickListener(v -> { if (onBack != null) onBack.run(); });
        bar.addView(back);

        TextView tv = new TextView(c);
        tv.setText(title);
        tv.setTextSize(16f);
        tv.setTypeface(null, Typeface.BOLD);
        tv.setTextColor(TEXT_PRIMARY);
        tv.setSingleLine(true);
        tv.setEllipsize(TextUtils.TruncateAt.END);
        LinearLayout.LayoutParams tlp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        tlp.setMarginStart(dp(c, 10));
        tlp.setMarginEnd(dp(c, 8));
        bar.addView(tv, tlp);

        if (rightView != null) {
            bar.addView(rightView);
        }
        return bar;
    }

    // ---------- 4. Custom Pill Switch (38 x 22 dp, Indigo or Emerald ON) ----------

    static final class PhosphorSwitch extends FrameLayout {
        interface OnToggleListener {
            void onToggle(boolean checked);
        }

        private boolean checked;
        private boolean enabled = true;
        private final int onColor;
        private final View knob;
        private OnToggleListener listener;

        PhosphorSwitch(Context c, boolean initial, boolean emeraldAccent) {
            super(c);
            this.checked = initial;
            this.onColor = emeraldAccent ? EMERALD_SOLID : INDIGO;
            int w = dp(c, 40), h = dp(c, 24), pad = dp(c, 3), ks = dp(c, 18);
            setLayoutParams(new LinearLayout.LayoutParams(w, h));
            setPadding(pad, pad, pad, pad);
            knob = new View(c);
            knob.setBackground(circle(TEXT_PRIMARY, 0, 0));
            LayoutParams klp = new LayoutParams(ks, ks);
            klp.gravity = Gravity.CENTER_VERTICAL | Gravity.START;
            addView(knob, klp);
            applyVisual(false);
            setOnClickListener(v -> {
                if (!enabled) return;
                setChecked(!checked, true);
            });
        }

        boolean isChecked() { return checked; }

        void setChecked(boolean value, boolean notify) {
            if (this.checked == value) return;
            this.checked = value;
            applyVisual(true);
            if (notify && listener != null) listener.onToggle(checked);
        }

        void setCheckedSilently(boolean value) {
            this.checked = value;
            applyVisual(false);
        }

        void setOnToggleListener(OnToggleListener l) {
            this.listener = l;
        }

        @Override
        public void setEnabled(boolean en) {
            super.setEnabled(en);
            this.enabled = en;
            applyVisual(false);
        }

        private void applyVisual(boolean animate) {
            int track = !enabled ? 0x16FFFFFF : (checked ? onColor : 0x1FFFFFFF);
            int knobColor = enabled ? TEXT_PRIMARY : 0x66FFFFFF;
            setBackground(rounded(getContext(), track, 99, !enabled ? BORDER_SUBTLE : 0, !enabled ? 1 : 0));
            knob.setBackground(circle(knobColor, 0, 0));
            setAlpha(enabled ? 1f : 0.65f);
            float tx = checked ? dp(getContext(), 16) : 0f;
            if (animate) {
                knob.animate().translationX(tx).setDuration(140).start();
            } else {
                knob.setTranslationX(tx);
            }
        }
    }

    // ---------- 5. Segmented Control (Tabs or Mini Pill Segments) ----------

    static final class SegmentedControl extends LinearLayout {
        interface OnSelectListener {
            void onSelect(int index);
        }

        private final TextView[] tabs;
        private int selected;
        private final boolean fullPill;
        private final float innerRadius;
        private OnSelectListener listener;

        SegmentedControl(Context c, String[] labels, int initial, boolean equalWidth, boolean fullPill) {
            super(c);
            this.fullPill = fullPill;
            this.innerRadius = fullPill ? 99f : 8f;
            this.selected = Math.max(0, Math.min(labels.length - 1, initial));
            setOrientation(HORIZONTAL);
            setGravity(Gravity.CENTER_VERTICAL);
            int pad = dp(c, fullPill ? 2.5f : 3f);
            setPadding(pad, pad, pad, pad);
            setBackground(rounded(c, fullPill ? 0x10FFFFFF : SURFACE_INPUT, fullPill ? 99f : 11f, BORDER_HAIRLINE, 1));

            tabs = new TextView[labels.length];
            float tabTextSp = equalWidth ? (labels.length >= 5 ? 10.5f : 11.5f) : 11f;
            int tabPadH = equalWidth ? (labels.length >= 5 ? 2 : 4) : 10;
            for (int i = 0; i < labels.length; i++) {
                final int idx = i;
                TextView tv = new TextView(c);
                tv.setText(labels[i]);
                tv.setTextSize(tabTextSp);
                tv.setTypeface(null, Typeface.BOLD);
                tv.setGravity(Gravity.CENTER);
                tv.setSingleLine(true);
                tv.setPadding(dp(c, tabPadH), dp(c, equalWidth ? 6 : 5),
                        dp(c, tabPadH), dp(c, equalWidth ? 6 : 5));
                tv.setOnClickListener(v -> setSelected(idx, true));
                LayoutParams lp = equalWidth
                        ? new LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
                        : new LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                if (i > 0) lp.setMarginStart(dp(c, 2));
                addView(tv, lp);
                tabs[i] = tv;
            }
            applyVisual();
        }

        int getSelected() { return selected; }

        void setSelected(int index, boolean notify) {
            if (index < 0 || index >= tabs.length) return;
            boolean changed = (this.selected != index);
            this.selected = index;
            applyVisual();
            if (notify && changed && listener != null) listener.onSelect(index);
        }

        void setOnSelectListener(OnSelectListener l) { this.listener = l; }

        private void applyVisual() {
            for (int i = 0; i < tabs.length; i++) {
                boolean on = (i == selected);
                tabs[i].setTextColor(on ? TEXT_PRIMARY : TEXT_MUTED);
                tabs[i].setBackground(on ? rounded(getContext(), INDIGO, innerRadius, 0, 0) : null);
            }
        }
    }

    // ---------- 6. Full-Screen OLED & Smoked-Glass Bottom Sheet Dialogs ----------

    static void applySystemBarInsets(View target, boolean includeIme) {
        target.setOnApplyWindowInsetsListener((v, insets) -> {
            if (Build.VERSION.SDK_INT >= 30) {
                int mask = android.view.WindowInsets.Type.systemBars()
                        | android.view.WindowInsets.Type.displayCutout()
                        | (includeIme ? android.view.WindowInsets.Type.ime() : 0);
                android.graphics.Insets sys = insets.getInsets(mask);
                v.setPadding(sys.left, sys.top, sys.right, sys.bottom);
            } else {
                v.setPadding(
                        insets.getSystemWindowInsetLeft(),
                        insets.getSystemWindowInsetTop(),
                        insets.getSystemWindowInsetRight(),
                        insets.getSystemWindowInsetBottom());
            }
            return insets;
        });
    }

    /** Creates a true-black full-screen modal dialog with proper edge-to-edge OLED status/nav bars. */
    static Dialog createFullScreenDialog(Context ctx, View content) {
        Dialog d = new Dialog(ctx, android.R.style.Theme_Material_NoActionBar);
        d.requestWindowFeature(Window.FEATURE_NO_TITLE);
        FrameLayout wrapper = new FrameLayout(ctx);
        wrapper.setBackgroundColor(BG_CANVAS);
        applySystemBarInsets(wrapper, true);
        wrapper.addView(content, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
        d.setContentView(wrapper);
        Window w = d.getWindow();
        if (w != null) {
            w.setLayout(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT);
            w.setBackgroundDrawable(new ColorDrawable(BG_CANVAS));
            w.setStatusBarColor(BG_CANVAS);
            w.setNavigationBarColor(BG_CANVAS);
            w.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE);
        }
        return d;
    }

    /**
     * Creates a Phosphor OLED smoked-glass bottom sheet sliding up over a dimmed OLED backdrop
     * (32dp top corners, specular top border highlight, drag handle).
     */
    static Dialog createBottomSheetDialog(Context ctx, View content, boolean tallSheet) {
        return createBottomSheetDialog(ctx, content, tallSheet, true);
    }

    static Dialog createBottomSheetDialog(Context ctx, View content, boolean tallSheet, boolean cancelable) {
        Dialog d = new Dialog(ctx, android.R.style.Theme_Material_NoActionBar);
        d.requestWindowFeature(Window.FEATURE_NO_TITLE);

        FrameLayout backdrop = new FrameLayout(ctx);
        backdrop.setBackgroundColor(0xB8000000);
        if (cancelable) {
            backdrop.setOnClickListener(v -> {
                if (d.isShowing()) d.cancel();
            });
        }

        LinearLayout sheet = new LinearLayout(ctx);
        sheet.setOrientation(LinearLayout.VERTICAL);
        sheet.setBackground(bottomSheetBg(ctx));
        sheet.setClickable(true); // prevent clicks inside sheet from dismissing

        // Top drag handle
        View handle = new View(ctx);
        handle.setBackground(rounded(ctx, 0x38FFFFFF, 99, 0, 0));
        LinearLayout.LayoutParams hlp = new LinearLayout.LayoutParams(dp(ctx, 40), dp(ctx, 4));
        hlp.gravity = Gravity.CENTER_HORIZONTAL;
        hlp.topMargin = dp(ctx, 10);
        hlp.bottomMargin = dp(ctx, 10);
        sheet.addView(handle, hlp);

        sheet.addView(content, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                tallSheet ? 0 : ViewGroup.LayoutParams.WRAP_CONTENT,
                tallSheet ? 1f : 0f));

        int screenH = ctx.getResources().getDisplayMetrics().heightPixels;
        FrameLayout.LayoutParams slp = new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                tallSheet ? Math.round(screenH * 0.86f) : ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.BOTTOM);
        backdrop.addView(sheet, slp);

        backdrop.setOnApplyWindowInsetsListener((v, insets) -> {
            int bottom = 0;
            if (Build.VERSION.SDK_INT >= 30) {
                android.graphics.Insets sys = insets.getInsets(
                        android.view.WindowInsets.Type.systemBars() | android.view.WindowInsets.Type.ime());
                bottom = sys.bottom;
            } else {
                bottom = insets.getSystemWindowInsetBottom();
            }
            sheet.setPadding(0, 0, 0, bottom);
            return insets;
        });

        d.setContentView(backdrop);
        Window w = d.getWindow();
        if (w != null) {
            w.setLayout(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT);
            w.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
            w.setStatusBarColor(Color.TRANSPARENT);
            w.setNavigationBarColor(SURFACE_SHEET);
            w.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE);
        }
        return d;
    }

    /** Action descriptor for smoked-glass bottom sheets (replaces stock AlertDialog buttons). */
    static final class SheetAction {
        final String label;
        final int style; // 0 = ghost, 1 = primary indigo, 2 = danger
        final Runnable onClick;

        SheetAction(String label, int style, Runnable onClick) {
            this.label = label;
            this.style = style;
            this.onClick = onClick;
        }

        static SheetAction ghost(String label, Runnable onClick) { return new SheetAction(label, 0, onClick); }
        static SheetAction primary(String label, Runnable onClick) { return new SheetAction(label, 1, onClick); }
        static SheetAction danger(String label, Runnable onClick) { return new SheetAction(label, 2, onClick); }
    }

    /** Replaces stock Android AlertDialog with a Phosphor OLED smoked-glass bottom sheet. */
    static Dialog showMessageSheet(Context ctx, String title, String message,
                                   View customView, boolean cancelable, SheetAction... actions) {
        LinearLayout box = new LinearLayout(ctx);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(ctx, 18), dp(ctx, 4), dp(ctx, 18), dp(ctx, 16));

        if (title != null && !title.isEmpty()) {
            TextView tvTitle = new TextView(ctx);
            tvTitle.setText(title);
            tvTitle.setTextSize(17f);
            tvTitle.setTypeface(null, Typeface.BOLD);
            tvTitle.setTextColor(TEXT_PRIMARY);
            LinearLayout.LayoutParams tlp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            tlp.bottomMargin = dp(ctx, 8);
            box.addView(tvTitle, tlp);
        }

        if (message != null && !message.isEmpty()) {
            ScrollView sv = new ScrollView(ctx);
            sv.setVerticalScrollBarEnabled(false);
            TextView tvMsg = new TextView(ctx);
            tvMsg.setText(message);
            tvMsg.setTextSize(13f);
            tvMsg.setTextColor(TEXT_SECONDARY);
            tvMsg.setLineSpacing(dp(ctx, 3), 1f);
            tvMsg.setTextIsSelectable(true);
            sv.addView(tvMsg);
            int maxH = Math.round(ctx.getResources().getDisplayMetrics().heightPixels * 0.48f);
            LinearLayout.LayoutParams mlp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            mlp.bottomMargin = dp(ctx, 14);
            box.addView(sv, mlp);
            sv.post(() -> {
                if (sv.getHeight() > maxH) {
                    ViewGroup.LayoutParams lp = sv.getLayoutParams();
                    lp.height = maxH;
                    sv.setLayoutParams(lp);
                }
            });
        }

        if (customView != null) {
            LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            clp.bottomMargin = dp(ctx, 14);
            box.addView(customView, clp);
        }

        final Dialog[] holder = new Dialog[1];
        if (actions != null && actions.length > 0) {
            int nonNull = 0;
            for (SheetAction a : actions) if (a != null) nonNull++;
            LinearLayout btnRow = new LinearLayout(ctx);
            btnRow.setOrientation(nonNull > 2 ? LinearLayout.VERTICAL : LinearLayout.HORIZONTAL);
            int added = 0;
            for (SheetAction a : actions) {
                if (a == null) continue;
                TextView btn = a.style == 1 ? primaryButton(ctx, a.label)
                        : (a.style == 2 ? dangerButton(ctx, a.label) : ghostButton(ctx, a.label));
                btn.setPadding(dp(ctx, 14), dp(ctx, 10), dp(ctx, 14), dp(ctx, 10));
                btn.setOnClickListener(v -> {
                    if (holder[0] != null) holder[0].dismiss();
                    if (a.onClick != null) a.onClick.run();
                });
                LinearLayout.LayoutParams blp;
                if (nonNull > 2) {
                    blp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
                    if (added > 0) blp.topMargin = dp(ctx, 8);
                } else {
                    blp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, a.style == 1 ? 1.3f : 1f);
                    if (added > 0) blp.setMarginStart(dp(ctx, 8));
                }
                btnRow.addView(btn, blp);
                added++;
            }
            box.addView(btnRow);
        }

        Dialog d = createBottomSheetDialog(ctx, box, false, cancelable);
        holder[0] = d;
        d.setCancelable(cancelable);
        d.setCanceledOnTouchOutside(cancelable);
        d.show();
        return d;
    }

    /** Smoked-glass list/option picker sheet replacing stock Android Spinner/AlertDialog lists. */
    static Dialog showOptionSheet(Context ctx, String title, String[] labels, String[] subtitles,
                                  int selectedIndex, java.util.function.IntConsumer onPick) {
        return showOptionSheet(ctx, title, null, labels, subtitles, selectedIndex, onPick, null);
    }

    /** Smoked-glass option picker with optional subtitle and bottom footer action. */
    static Dialog showOptionSheet(Context ctx, String title, String subtitle, String[] labels, String[] subtitles,
                                  int selectedIndex, java.util.function.IntConsumer onPick, SheetAction footerAction) {
        LinearLayout box = new LinearLayout(ctx);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(ctx, 16), dp(ctx, 4), dp(ctx, 16), dp(ctx, 16));

        TextView tvTitle = new TextView(ctx);
        tvTitle.setText(title);
        tvTitle.setTextSize(16.5f);
        tvTitle.setTypeface(null, Typeface.BOLD);
        tvTitle.setTextColor(TEXT_PRIMARY);
        LinearLayout.LayoutParams tlp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        tlp.bottomMargin = dp(ctx, subtitle != null && !subtitle.isEmpty() ? 3 : 10);
        box.addView(tvTitle, tlp);

        if (subtitle != null && !subtitle.isEmpty()) {
            TextView tvSub = new TextView(ctx);
            tvSub.setText(subtitle);
            tvSub.setTextSize(12f);
            tvSub.setTextColor(TEXT_MUTED);
            LinearLayout.LayoutParams slp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            slp.bottomMargin = dp(ctx, 10);
            box.addView(tvSub, slp);
        }

        ScrollView sv = new ScrollView(ctx);
        sv.setVerticalScrollBarEnabled(false);
        LinearLayout listCol = new LinearLayout(ctx);
        listCol.setOrientation(LinearLayout.VERTICAL);

        final Dialog[] holder = new Dialog[1];
        for (int i = 0; i < labels.length; i++) {
            final int idx = i;
            boolean sel = (i == selectedIndex);
            LinearLayout row = new LinearLayout(ctx);
            row.setOrientation(LinearLayout.HORIZONTAL);
            row.setGravity(Gravity.CENTER_VERTICAL);
            row.setPadding(dp(ctx, 14), dp(ctx, 11), dp(ctx, 14), dp(ctx, 11));
            row.setBackground(rounded(ctx,
                    sel ? 0x286366F1 : SURFACE_ROW,
                    14,
                    sel ? INDIGO_BORDER : BORDER_SUBTLE, 1));

            LinearLayout col = new LinearLayout(ctx);
            col.setOrientation(LinearLayout.VERTICAL);
            TextView main = new TextView(ctx);
            main.setText(labels[i]);
            main.setTextSize(13.5f);
            main.setTypeface(null, sel ? Typeface.BOLD : Typeface.NORMAL);
            main.setTextColor(sel ? TEXT_PRIMARY : TEXT_SOFT);
            col.addView(main);
            if (subtitles != null && i < subtitles.length && subtitles[i] != null && !subtitles[i].isEmpty()) {
                TextView sub = new TextView(ctx);
                sub.setText(subtitles[i]);
                sub.setTextSize(11f);
                sub.setTextColor(TEXT_MUTED);
                col.addView(sub);
            }
            row.addView(col, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

            if (sel) {
                TextView check = new TextView(ctx);
                check.setText("✓");
                check.setTextSize(14f);
                check.setTypeface(null, Typeface.BOLD);
                check.setTextColor(EMERALD);
                row.addView(check);
            }
            row.setOnClickListener(v -> {
                if (holder[0] != null) holder[0].dismiss();
                if (onPick != null) onPick.accept(idx);
            });
            LinearLayout.LayoutParams rlp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            rlp.bottomMargin = dp(ctx, 7);
            listCol.addView(row, rlp);
        }
        sv.addView(listCol);
        int maxH = Math.round(ctx.getResources().getDisplayMetrics().heightPixels * 0.56f);
        box.addView(sv, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        sv.post(() -> {
            if (sv.getHeight() > maxH) {
                ViewGroup.LayoutParams lp = sv.getLayoutParams();
                lp.height = maxH;
                sv.setLayoutParams(lp);
            }
        });

        if (footerAction != null) {
            TextView btn = footerAction.style == 1 ? primaryButton(ctx, footerAction.label)
                    : (footerAction.style == 2 ? dangerButton(ctx, footerAction.label) : ghostButton(ctx, footerAction.label));
            btn.setPadding(dp(ctx, 14), dp(ctx, 10), dp(ctx, 14), dp(ctx, 10));
            btn.setOnClickListener(v -> {
                if (holder[0] != null) holder[0].dismiss();
                if (footerAction.onClick != null) footerAction.onClick.run();
            });
            LinearLayout.LayoutParams flp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            flp.topMargin = dp(ctx, 6);
            box.addView(btn, flp);
        }

        Dialog d = createBottomSheetDialog(ctx, box, false);
        holder[0] = d;
        d.show();
        return d;
    }
}
