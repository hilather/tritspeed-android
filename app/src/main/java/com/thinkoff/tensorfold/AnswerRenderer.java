package com.thinkoff.tensorfold;

import android.app.Dialog;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.text.Layout;
import android.text.Spannable;
import android.text.SpannableStringBuilder;
import android.text.Spanned;
import android.text.TextPaint;
import android.text.method.ArrowKeyMovementMethod;
import android.text.style.BackgroundColorSpan;
import android.text.style.ClickableSpan;
import android.text.style.ForegroundColorSpan;
import android.text.style.StrikethroughSpan;
import android.text.style.StyleSpan;
import android.text.style.TypefaceSpan;
import android.view.ActionMode;
import android.view.Gravity;
import android.view.Menu;
import android.view.MenuItem;
import android.view.MotionEvent;
import android.view.View;
import android.view.ViewConfiguration;
import android.view.ViewGroup;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;
import android.widget.HorizontalScrollView;
import android.widget.LinearLayout;
import android.widget.TableLayout;
import android.widget.TableRow;
import android.widget.TextView;
import android.widget.Toast;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Incremental Android renderer for structured Markdown answers (Item 6).
 */
final class AnswerRenderer {
    interface LinkOpener {
        void openVerifiedUrl(String url);
        void openSource(WebSecurity.Source source);
    }

    private static final int SURFACE_RAISED = 0xFF161926;
    private static final int CODE_BG = 0xFF0A0C14;
    private static final int TABLE_HEADER_BG = 0xFF171A29;
    private static final int TABLE_ALT_BG = 0xFF101320;
    private static final int BORDER = PhosphorTheme.BORDER_HAIRLINE;
    private static final int HOTPINK = PhosphorTheme.INDIGO_SOFT;
    private static final int LAVENDER = PhosphorTheme.INDIGO_TINT;
    private static final int TEXT_SOFT = PhosphorTheme.TEXT_BODY;
    private static final int TEXT_MUTED = PhosphorTheme.TEXT_SECONDARY;

    /** WebView budget: caps both per-bubble and total live WebViews across the whole chat (math + SVG). */
    private static final int MAX_WEBVIEWS_PER_BUBBLE = 16;
    private static final int MAX_WEBVIEWS_PER_CHAT = 24;
    private static final String KATEX_ORIGIN = "https://katex.local/";
    private static final String SOURCE_LINK_PREFIX = "https://source.local/";
    private static final Pattern INLINE_CITE = Pattern.compile("\\[(\\d{1,2})\\]");
    private static final int MENU_COPY_CSV = 9101;
    private static final int MENU_COPY_CODE = 9102;

    private final Context ctx;
    private final LinkOpener linkOpener;
    private final float density;
    private final Set<WebView> liveWebViews = Collections.newSetFromMap(new IdentityHashMap<>());

    AnswerRenderer(Context ctx, LinkOpener linkOpener) {
        this.ctx = ctx;
        this.linkOpener = linkOpener;
        this.density = ctx.getResources().getDisplayMetrics().density;
    }

    private boolean canAllocateWebView(ContainerState state) {
        return state.webViewCount() < MAX_WEBVIEWS_PER_BUBBLE
                && liveWebViews.size() < MAX_WEBVIEWS_PER_CHAT;
    }

    private static final class RenderedEntry {
        MarkdownParser.BlockKind kind;
        String signature;
        View view;
        TextView fastTextTarget;
        TextView langLabelTarget;
        String currentRawText;
        boolean hasWebView;
    }

    private static final class ContainerState {
        final List<RenderedEntry> entries = new ArrayList<>();
        String lastSourcesKey = "";
        View.OnLongClickListener messageLongClick;

        int webViewCount() {
            int n = 0;
            for (RenderedEntry e : entries) if (e.hasWebView) n++;
            return n;
        }
    }

    void render(LinearLayout container, String markdown, List<WebSecurity.Source> sources, boolean finished) {
        render(container, markdown, sources, finished, null);
    }

    void render(LinearLayout container, String markdown, List<WebSecurity.Source> sources, boolean finished,
                View.OnLongClickListener messageLongClick) {
        ContainerState state = (ContainerState) container.getTag();
        if (state == null) {
            state = new ContainerState();
            container.setTag(state);
        }
        state.messageLongClick = messageLongClick;

        List<MarkdownParser.Block> blocks = MarkdownParser.parseBlocks(markdown == null ? "" : markdown, finished);
        String sourcesKey = buildSourcesKey(sources);
        boolean sourcesChanged = !sourcesKey.equals(state.lastSourcesKey);
        state.lastSourcesKey = sourcesKey;

        int matchCount = 0;
        if (!sourcesChanged) {
            int limit = Math.min(state.entries.size(), blocks.size());
            while (matchCount < limit) {
                RenderedEntry prev = state.entries.get(matchCount);
                MarkdownParser.Block blk = blocks.get(matchCount);
                if (prev.kind == blk.kind && prev.signature.equals(blk.signature())) {
                    matchCount++;
                } else {
                    break;
                }
            }
        }

        // Fast in-place streaming update for the trailing open block (updates mutable copy text + language label too!)
        if (!sourcesChanged && matchCount == state.entries.size() - 1 && blocks.size() == state.entries.size()) {
            RenderedEntry lastEntry = state.entries.get(matchCount);
            MarkdownParser.Block lastBlock = blocks.get(matchCount);
            if (lastEntry.fastTextTarget != null && lastEntry.kind == lastBlock.kind) {
                if (lastBlock.kind == MarkdownParser.BlockKind.PARAGRAPH
                        || lastBlock.kind == MarkdownParser.BlockKind.HEADING
                        || lastBlock.kind == MarkdownParser.BlockKind.BLOCKQUOTE) {
                    MarkdownParser.InlineResult ir = MarkdownParser.parseInline(lastBlock.text);
                    if (!ir.hasMath || !finished) {
                        lastEntry.fastTextTarget.setText(styleInline(ir, sources));
                        lastEntry.currentRawText = lastBlock.text;
                        lastEntry.signature = lastBlock.signature();
                        return;
                    }
                } else if (lastBlock.kind == MarkdownParser.BlockKind.CODE_BLOCK) {
                    lastEntry.currentRawText = lastBlock.text;
                    if (lastEntry.langLabelTarget != null) {
                        lastEntry.langLabelTarget.setText(lastBlock.language.isEmpty() ? "code" : lastBlock.language);
                    }
                    lastEntry.fastTextTarget.setText(highlightCode(lastBlock.language, lastBlock.text));
                    lastEntry.signature = lastBlock.signature();
                    return;
                }
            }
        }

        while (state.entries.size() > matchCount) {
            int idx = state.entries.size() - 1;
            RenderedEntry removed = state.entries.remove(idx);
            container.removeView(removed.view);
            destroyWebViewsIn(removed.view);
        }

        for (int i = matchCount; i < blocks.size(); i++) {
            MarkdownParser.Block b = blocks.get(i);
            boolean allowWebView = canAllocateWebView(state);
            RenderedEntry entry = buildBlockEntry(b, sources, finished, allowWebView, state.messageLongClick);
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            if (i > 0) {
                lp.topMargin = b.kind == MarkdownParser.BlockKind.HEADING ? dp(10)
                        : (b.kind == MarkdownParser.BlockKind.LIST_ITEM ? dp(3) : dp(6));
            }
            container.addView(entry.view, lp);
            state.entries.add(entry);
        }
    }

    static void clear(LinearLayout container) {
        if (container == null) return;
        ContainerState state = (ContainerState) container.getTag();
        List<View> toDestroy = new ArrayList<>();
        if (state != null) {
            for (RenderedEntry e : state.entries) toDestroy.add(e.view);
            state.entries.clear();
            state.lastSourcesKey = "";
        }
        container.removeAllViews();
        for (View v : toDestroy) destroyWebViewsIn(v);
    }

    private RenderedEntry buildBlockEntry(MarkdownParser.Block b, List<WebSecurity.Source> sources,
                                          boolean finished, boolean allowMathWebView,
                                          View.OnLongClickListener messageLongClick) {
        RenderedEntry entry = new RenderedEntry();
        entry.kind = b.kind;
        entry.signature = b.signature();
        entry.currentRawText = b.text;

        switch (b.kind) {
            case HEADING: {
                TextView tv = makeProseTextView(messageLongClick);
                float sp = b.level == 1 ? 20f : (b.level == 2 ? 18f : (b.level == 3 ? 16.5f : 15.5f));
                tv.setTextSize(sp);
                tv.setTypeface(null, Typeface.BOLD);
                tv.setTextColor(Color.WHITE);
                tv.setText(styleInline(MarkdownParser.parseInline(b.text), sources));
                entry.view = tv;
                entry.fastTextTarget = tv;
                break;
            }
            case LIST_ITEM: {
                LinearLayout row = new LinearLayout(ctx);
                row.setOrientation(LinearLayout.HORIZONTAL);
                row.setPadding(dp(b.level * 16), 0, 0, 0);
                if (messageLongClick != null) row.setOnLongClickListener(messageLongClick);

                TextView marker = new TextView(ctx);
                marker.setText(b.marker);
                marker.setTextSize(15f);
                marker.setTextColor(b.ordered ? LAVENDER : HOTPINK);
                marker.setTypeface(null, Typeface.BOLD);
                marker.setMinWidth(dp(b.ordered ? 24 : 16));
                if (messageLongClick != null) marker.setOnLongClickListener(messageLongClick);
                row.addView(marker);

                MarkdownParser.InlineResult ir = MarkdownParser.parseInline(b.text);
                View content;
                if (ir.hasMath && (b.closed || finished) && allowMathWebView) {
                    content = buildInlineMathView(b.text, sources);
                    entry.hasWebView = (content instanceof WebView);
                } else {
                    content = makeStyledProse(ir, sources, messageLongClick);
                }
                LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                        0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
                clp.setMarginStart(dp(4));
                row.addView(content, clp);
                entry.view = row;
                break;
            }
            case BLOCKQUOTE: {
                LinearLayout box = new LinearLayout(ctx);
                box.setOrientation(LinearLayout.HORIZONTAL);
                box.setBackground(rounded(SURFACE_RAISED, 8, BORDER, 1));
                box.setPadding(dp(8 + Math.max(0, b.level - 1) * 10), dp(6), dp(10), dp(6));
                if (messageLongClick != null) box.setOnLongClickListener(messageLongClick);

                View bar = new View(ctx);
                bar.setBackgroundColor(HOTPINK);
                LinearLayout.LayoutParams barLp = new LinearLayout.LayoutParams(
                        dp(3), LinearLayout.LayoutParams.MATCH_PARENT);
                barLp.setMarginEnd(dp(10));
                box.addView(bar, barLp);

                TextView tv = makeProseTextView(messageLongClick);
                tv.setTextColor(TEXT_MUTED);
                tv.setTextSize(14.5f);
                tv.setText(styleInline(MarkdownParser.parseInline(b.text), sources));
                box.addView(tv, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
                entry.view = box;
                entry.fastTextTarget = tv;
                break;
            }
            case CODE_BLOCK: {
                LinearLayout card = new LinearLayout(ctx);
                card.setOrientation(LinearLayout.VERTICAL);
                card.setBackground(rounded(CODE_BG, 10, BORDER, 1));

                LinearLayout top = new LinearLayout(ctx);
                top.setOrientation(LinearLayout.HORIZONTAL);
                top.setGravity(Gravity.CENTER_VERTICAL);
                top.setPadding(dp(10), dp(5), dp(8), dp(4));

                TextView langLbl = new TextView(ctx);
                langLbl.setText(b.language.isEmpty() ? "code" : b.language);
                langLbl.setTextSize(11f);
                langLbl.setTypeface(Typeface.MONOSPACE);
                langLbl.setTextColor(TEXT_MUTED);
                top.addView(langLbl, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

                TextView copyBtn = new TextView(ctx);
                copyBtn.setText("Copy code");
                copyBtn.setTextSize(11f);
                copyBtn.setTypeface(null, Typeface.BOLD);
                copyBtn.setTextColor(LAVENDER);
                copyBtn.setPadding(dp(8), dp(3), dp(8), dp(3));
                copyBtn.setBackground(rounded(SURFACE_RAISED, 8, BORDER, 1));
                copyBtn.setOnClickListener(v -> copyToClipboard("Code", entry.currentRawText, "Code copied"));
                top.addView(copyBtn);
                card.addView(top);

                HorizontalScrollView hsv = new HorizontalScrollView(ctx);
                hsv.setHorizontalScrollBarEnabled(true);
                TextView codeView = new TextView(ctx);
                codeView.setTypeface(Typeface.MONOSPACE);
                codeView.setTextSize(13f);
                codeView.setTextColor(0xFFECECEC);
                codeView.setPadding(dp(10), dp(4), dp(10), dp(10));
                codeView.setTextIsSelectable(true);
                codeView.setText(highlightCode(b.language, b.text));
                // Keep code selectable AND add "Copy code" into the selection action bar + header long-press!
                codeView.setCustomSelectionActionModeCallback(new CopyActionModeCallback(
                        MENU_COPY_CODE, "Copy code", () -> copyToClipboard("Code", entry.currentRawText, "Code copied")));
                top.setOnLongClickListener(v -> {
                    showCopyAction("Code block", "Copy code", () -> copyToClipboard("Code", entry.currentRawText, "Code copied"));
                    return true;
                });
                hsv.addView(codeView);
                card.addView(hsv);

                entry.view = card;
                entry.fastTextTarget = codeView;
                entry.langLabelTarget = langLbl;
                break;
            }
            case TABLE: {
                entry.view = buildTableView(b, sources);
                break;
            }
            case MATH_DISPLAY: {
                if ((b.closed || finished) && allowMathWebView) {
                    View v = buildDisplayMathView(b.text);
                    entry.view = v;
                    entry.hasWebView = containsWebView(v);
                } else {
                    TextView preview = makeProseTextView(messageLongClick);
                    preview.setTypeface(Typeface.MONOSPACE);
                    preview.setTextSize(13.5f);
                    preview.setTextColor(LAVENDER);
                    preview.setText(b.text);
                    entry.view = preview;
                }
                break;
            }
            case SVG: {
                View v = buildSvgView(b.text, allowMathWebView);
                entry.view = v;
                entry.hasWebView = containsWebView(v);
                break;
            }
            case PARAGRAPH:
            default: {
                MarkdownParser.InlineResult ir = MarkdownParser.parseInline(b.text);
                if (ir.hasMath && (b.closed || finished) && allowMathWebView) {
                    entry.view = buildInlineMathView(b.text, sources);
                    entry.hasWebView = (entry.view instanceof WebView);
                } else {
                    TextView tv = makeStyledProse(ir, sources, messageLongClick);
                    entry.view = tv;
                    entry.fastTextTarget = tv;
                }
                break;
            }
        }
        return entry;
    }

    private View buildTableView(final MarkdownParser.Block b, List<WebSecurity.Source> sources) {
        LinearLayout wrapper = new LinearLayout(ctx);
        wrapper.setOrientation(LinearLayout.VERTICAL);
        wrapper.setBackground(PhosphorTheme.glassCard(ctx, CODE_BG, 16, BORDER, PhosphorTheme.BORDER_SPECULAR));
        wrapper.setClipToOutline(true);

        HorizontalScrollView hsv = new HorizontalScrollView(ctx);
        hsv.setHorizontalScrollBarEnabled(true);
        hsv.setFillViewport(true);

        TableLayout table = new TableLayout(ctx);
        table.setStretchAllColumns(true);
        table.setShrinkAllColumns(false);

        final Runnable copyCsv = () -> copyToClipboard("CSV", b.toCsv(), "Table copied as CSV");
        View.OnLongClickListener copyCsvLongPress = v -> {
            showCopyAction("Table", "Copy as CSV", copyCsv);
            return true;
        };

        // Header row (long-press header row copies CSV; cells stay selectable too via custom action mode)
        TableRow headerRow = new TableRow(ctx);
        headerRow.setBackgroundColor(TABLE_HEADER_BG);
        for (String h : b.headers) {
            TextView cell = makeTableCell(h, true, sources, copyCsv);
            headerRow.addView(cell);
        }
        table.addView(headerRow);

        // Data rows: cells remain fully selectable; selection bar includes "Copy as CSV"
        for (int r = 0; r < b.rows.size(); r++) {
            TableRow tr = new TableRow(ctx);
            tr.setBackgroundColor((r % 2 == 1) ? TABLE_ALT_BG : CODE_BG);
            List<String> row = b.rows.get(r);
            for (String val : row) {
                TextView cell = makeTableCell(val, false, sources, copyCsv);
                tr.addView(cell);
            }
            table.addView(tr);
        }

        hsv.addView(table);

        // Wrap table scroll in a FrameLayout so we can overlay subtle edge fades when the table overflows horizontally.
        FrameLayout tableFrame = new FrameLayout(ctx);
        tableFrame.addView(hsv, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.WRAP_CONTENT));

        View leftFade = new View(ctx);
        leftFade.setBackground(new GradientDrawable(
                GradientDrawable.Orientation.LEFT_RIGHT, new int[]{0xE60A0C14, 0x000A0C14}));
        leftFade.setClickable(false);
        leftFade.setFocusable(false);
        leftFade.setVisibility(View.GONE);
        tableFrame.addView(leftFade, new FrameLayout.LayoutParams(
                dp(24), FrameLayout.LayoutParams.MATCH_PARENT, Gravity.START));

        View rightFade = new View(ctx);
        rightFade.setBackground(new GradientDrawable(
                GradientDrawable.Orientation.LEFT_RIGHT, new int[]{0x000A0C14, 0xEB0A0C14}));
        rightFade.setClickable(false);
        rightFade.setFocusable(false);
        rightFade.setVisibility(View.GONE);
        tableFrame.addView(rightFade, new FrameLayout.LayoutParams(
                dp(28), FrameLayout.LayoutParams.MATCH_PARENT, Gravity.END));

        wrapper.addView(tableFrame);

        LinearLayout footer = new LinearLayout(ctx);
        footer.setOrientation(LinearLayout.HORIZONTAL);
        footer.setGravity(Gravity.CENTER_VERTICAL);
        footer.setPadding(dp(10), dp(5), dp(10), dp(6));

        TextView hint = new TextView(ctx);
        hint.setText("Copy as CSV");
        hint.setTextSize(11f);
        hint.setTypeface(null, Typeface.BOLD);
        hint.setTextColor(LAVENDER);
        hint.setOnClickListener(v -> copyCsv.run());
        hint.setOnLongClickListener(copyCsvLongPress);
        footer.addView(hint);

        footer.addView(new View(ctx), new LinearLayout.LayoutParams(0, 1, 1f));

        TextView scrollHint = new TextView(ctx);
        scrollHint.setText("Scroll →");
        scrollHint.setTextSize(10.5f);
        scrollHint.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        scrollHint.setTextColor(PhosphorTheme.INDIGO_LIGHT);
        scrollHint.setVisibility(View.GONE);
        footer.addView(scrollHint);

        wrapper.addView(footer);

        final Runnable updateScrollHint = () -> {
            int maxScroll = Math.max(0, table.getWidth() - hsv.getWidth());
            boolean overflows = maxScroll > dp(2);
            if (!overflows) {
                leftFade.setVisibility(View.GONE);
                rightFade.setVisibility(View.GONE);
                scrollHint.setVisibility(View.GONE);
                return;
            }
            int sx = hsv.getScrollX();
            boolean canLeft = sx > dp(2);
            boolean canRight = sx < maxScroll - dp(2);
            leftFade.setVisibility(canLeft ? View.VISIBLE : View.GONE);
            rightFade.setVisibility(canRight ? View.VISIBLE : View.GONE);
            scrollHint.setVisibility(View.VISIBLE);
            if (canLeft && canRight) scrollHint.setText("← Scroll →");
            else if (canRight) scrollHint.setText("Scroll →");
            else scrollHint.setText("← Scroll");
        };
        hsv.addOnLayoutChangeListener((v, l, t, r, bot, ol, ot, or, ob) -> updateScrollHint.run());
        table.addOnLayoutChangeListener((v, l, t, r, bot, ol, ot, or, ob) -> updateScrollHint.run());
        hsv.setOnScrollChangeListener((v, scrollX, scrollY, oldScrollX, oldScrollY) -> updateScrollHint.run());
        hsv.post(updateScrollHint);

        wrapper.setOnLongClickListener(copyCsvLongPress);
        return wrapper;
    }

    private TextView makeTableCell(String raw, boolean isHeader, List<WebSecurity.Source> sources, Runnable copyCsv) {
        TextView cell = new TextView(ctx);
        cell.setTextSize(isHeader ? 12.5f : 13.5f);
        cell.setTextColor(isHeader ? LAVENDER : TEXT_SOFT);
        if (isHeader) {
            cell.setTypeface(null, Typeface.BOLD);
            cell.setSingleLine(false);
            cell.setMaxLines(2);
            cell.setMaxWidth(dp(155));
        } else {
            cell.setMaxWidth(dp(240));
        }
        cell.setPadding(dp(10), dp(7), dp(10), dp(7));
        cell.setTextIsSelectable(true);
        cell.setMovementMethod(new SelectableLinkMovementMethod());
        cell.setCustomSelectionActionModeCallback(new CopyActionModeCallback(MENU_COPY_CSV, "Copy as CSV", copyCsv));
        cell.setBackground(cellBorder(isHeader ? TABLE_HEADER_BG : Color.TRANSPARENT));
        cell.setText(styleInline(MarkdownParser.parseInline(raw), sources));
        return cell;
    }

    private View buildDisplayMathView(final String latex) {
        try {
            WebView wv = createLockedWebView(true, false, null, true);
            wv.loadDataWithBaseURL(KATEX_ORIGIN, buildKatexHtml(latex), "text/html", "UTF-8", null);
            LinearLayout card = new LinearLayout(ctx);
            card.setOrientation(LinearLayout.VERTICAL);
            card.setBackground(rounded(CODE_BG, 10, BORDER, 1));
            card.setPadding(dp(8), dp(6), dp(8), dp(4));
            card.addView(wv, new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(52)));

            TextView copyLatex = new TextView(ctx);
            copyLatex.setText("Copy LaTeX");
            copyLatex.setTextSize(10.5f);
            copyLatex.setTextColor(TEXT_MUTED);
            copyLatex.setGravity(Gravity.END);
            copyLatex.setPadding(dp(4), dp(2), dp(4), dp(2));
            copyLatex.setOnClickListener(v -> copyToClipboard("LaTeX", latex, "Formula copied"));
            card.addView(copyLatex, new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));
            return card;
        } catch (Throwable fallback) {
            TextView tv = makeProseTextView();
            tv.setTypeface(Typeface.MONOSPACE);
            tv.setTextColor(LAVENDER);
            tv.setText("$$ " + latex + " $$");
            return tv;
        }
    }

    private View buildInlineMathView(String rawParagraph, List<WebSecurity.Source> sources) {
        try {
            Map<Integer, WebSecurity.Source> byNum = new HashMap<>();
            if (sources != null) {
                for (WebSecurity.Source s : sources) byNum.put(s.number, s);
            }
            WebView wv = createLockedWebView(true, true, byNum, true);
            wv.setLayoutParams(new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(36)));
            wv.loadDataWithBaseURL(KATEX_ORIGIN, buildInlineMathHtml(rawParagraph, byNum), "text/html", "UTF-8", null);
            return wv;
        } catch (Throwable fallback) {
            return makeStyledProse(MarkdownParser.parseInline(rawParagraph), sources);
        }
    }

    private View buildSvgView(final String rawSvg, boolean allowWebView) {
        final String cleanSvg = SvgSanitizer.sanitize(rawSvg);
        if (cleanSvg == null) {
            return buildBlockEntry(MarkdownParser.Block.codeBlock("svg", rawSvg, true), null, true, false, null).view;
        }
        if (!allowWebView) {
            // Per-chat or per-bubble WebView cap reached: show highlighted SVG code with a tap-to-view diagram button.
            LinearLayout fallbackCard = new LinearLayout(ctx);
            fallbackCard.setOrientation(LinearLayout.VERTICAL);
            fallbackCard.setBackground(rounded(CODE_BG, 10, BORDER, 1));
            fallbackCard.setPadding(dp(8), dp(8), dp(8), dp(6));

            HorizontalScrollView codeScroll = buildSvgCodeScroll(rawSvg);
            fallbackCard.addView(codeScroll, new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));

            LinearLayout actions = new LinearLayout(ctx);
            actions.setOrientation(LinearLayout.HORIZONTAL);
            actions.setGravity(Gravity.END);
            actions.setPadding(0, dp(6), 0, 0);

            TextView viewBtn = makeSvgActionButton("View diagram", LAVENDER);
            viewBtn.setOnClickListener(v -> showSvgZoomDialog(cleanSvg, rawSvg));
            actions.addView(viewBtn);

            TextView copyBtn = makeSvgActionButton("Copy SVG", HOTPINK);
            copyBtn.setOnClickListener(v -> copyToClipboard("SVG", rawSvg, "SVG copied"));
            LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            clp.setMarginStart(dp(6));
            actions.addView(copyBtn, clp);

            fallbackCard.addView(actions);
            return fallbackCard;
        }
        try {
            LinearLayout card = new LinearLayout(ctx);
            card.setOrientation(LinearLayout.VERTICAL);
            card.setBackground(rounded(CODE_BG, 10, BORDER, 1));
            card.setPadding(dp(8), dp(8), dp(8), dp(6));

            // FrameLayout with a transparent click overlay so tapping directly on the SVG reliably opens zoom
            // without WebView swallowing the tap or hijacking vertical scroll.
            final FrameLayout previewFrame = new FrameLayout(ctx);
            WebView wv = createLockedWebView(false, false, null, true); // JS STRICTLY OFF for SVG
            wv.loadDataWithBaseURL("https://svg.local/", buildSvgHtml(cleanSvg, false), "text/html", "UTF-8", null);
            previewFrame.addView(wv, new FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.MATCH_PARENT, dp(220)));

            View tapOverlay = new View(ctx);
            tapOverlay.setClickable(true);
            tapOverlay.setOnClickListener(v -> showSvgZoomDialog(cleanSvg, rawSvg));
            previewFrame.addView(tapOverlay, new FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.MATCH_PARENT, dp(220)));
            card.addView(previewFrame, new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, dp(220)));

            final HorizontalScrollView codeScroll = buildSvgCodeScroll(rawSvg);
            codeScroll.setVisibility(View.GONE);
            card.addView(codeScroll, new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));

            LinearLayout actions = new LinearLayout(ctx);
            actions.setOrientation(LinearLayout.HORIZONTAL);
            actions.setGravity(Gravity.END);
            actions.setPadding(0, dp(6), 0, 0);

            final boolean[] showingCode = {false};
            final TextView codeToggleBtn = makeSvgActionButton("Show code", TEXT_SOFT);
            codeToggleBtn.setOnClickListener(v -> {
                showingCode[0] = !showingCode[0];
                previewFrame.setVisibility(showingCode[0] ? View.GONE : View.VISIBLE);
                codeScroll.setVisibility(showingCode[0] ? View.VISIBLE : View.GONE);
                codeToggleBtn.setText(showingCode[0] ? "Show diagram" : "Show code");
            });
            actions.addView(codeToggleBtn);

            TextView zoomBtn = makeSvgActionButton("Tap to zoom", LAVENDER);
            zoomBtn.setOnClickListener(v -> showSvgZoomDialog(cleanSvg, rawSvg));
            LinearLayout.LayoutParams zlp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            zlp.setMarginStart(dp(6));
            actions.addView(zoomBtn, zlp);

            TextView copyBtn = makeSvgActionButton("Copy SVG", HOTPINK);
            // Copy the model's original SVG source rather than the rewritten sanitized markup.
            copyBtn.setOnClickListener(v -> copyToClipboard("SVG", rawSvg, "SVG copied"));
            LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            clp.setMarginStart(dp(6));
            actions.addView(copyBtn, clp);

            card.addView(actions);
            return card;
        } catch (Throwable fallback) {
            return buildBlockEntry(MarkdownParser.Block.codeBlock("svg", rawSvg, true), null, true, false, null).view;
        }
    }

    private HorizontalScrollView buildSvgCodeScroll(String rawSvg) {
        HorizontalScrollView hsv = new HorizontalScrollView(ctx);
        hsv.setHorizontalScrollBarEnabled(true);
        TextView codeView = new TextView(ctx);
        codeView.setTypeface(Typeface.MONOSPACE);
        codeView.setTextSize(12.5f);
        codeView.setTextColor(0xFFECECEC);
        codeView.setPadding(dp(6), dp(4), dp(6), dp(4));
        codeView.setTextIsSelectable(true);
        codeView.setText(highlightCode("xml", rawSvg));
        hsv.addView(codeView);
        return hsv;
    }

    private TextView makeSvgActionButton(String label, int color) {
        TextView btn = new TextView(ctx);
        btn.setText(label);
        btn.setTextSize(11.5f);
        btn.setTypeface(null, Typeface.BOLD);
        btn.setTextColor(color);
        btn.setPadding(dp(10), dp(4), dp(10), dp(4));
        btn.setBackground(rounded(SURFACE_RAISED, 8, BORDER, 1));
        return btn;
    }

    private void showSvgZoomDialog(String cleanSvg, String rawSvg) {
        try {
            final WebView wv = createLockedWebView(false, false, null, false);
            WebSettings s = wv.getSettings();
            s.setBuiltInZoomControls(true);
            s.setDisplayZoomControls(false);
            s.setSupportZoom(true);
            wv.loadDataWithBaseURL("https://svg.local/", buildSvgHtml(cleanSvg, true), "text/html", "UTF-8", null);
            wv.setLayoutParams(new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, dp(400)));
            Dialog dlg = PhosphorTheme.showMessageSheet(
                    ctx,
                    "Diagram",
                    null,
                    wv,
                    true,
                    PhosphorTheme.SheetAction.ghost("Copy SVG", () -> copyToClipboard("SVG", rawSvg, "SVG copied")),
                    PhosphorTheme.SheetAction.primary("Close", null));
            dlg.setOnDismissListener(d -> destroyWebViewsIn(wv));
        } catch (Throwable e) {
            Toast.makeText(ctx, "Could not open diagram viewer", Toast.LENGTH_SHORT).show();
        }
    }

    /** Creates a WebView locked down identically to Canvas; optionally serves bundled KaTeX assets and opens verified links/sources. */
    private WebView createLockedWebView(final boolean serveKatex, final boolean allowVerifiedLinks,
                                        final Map<Integer, WebSecurity.Source> citationSources,
                                        final boolean trackInBudget) {
        final WebView wv = new WebView(ctx);
        if (trackInBudget) {
            liveWebViews.add(wv);
            wv.setTag((Runnable) () -> liveWebViews.remove(wv));
        }
        wv.setBackgroundColor(Color.TRANSPARENT);
        WebSettings ws = wv.getSettings();
        ws.setJavaScriptEnabled(serveKatex);
        ws.setDomStorageEnabled(false);
        ws.setDatabaseEnabled(false);
        ws.setAllowFileAccess(false);
        ws.setAllowContentAccess(false);
        ws.setAllowFileAccessFromFileURLs(false);
        ws.setAllowUniversalAccessFromFileURLs(false);
        ws.setBlockNetworkLoads(true);
        ws.setBlockNetworkImage(true);
        ws.setGeolocationEnabled(false);
        ws.setSupportMultipleWindows(false);
        ws.setJavaScriptCanOpenWindowsAutomatically(false);

        wv.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                if (allowVerifiedLinks && request != null && request.getUrl() != null && linkOpener != null) {
                    String u = request.getUrl().toString();
                    if (u.startsWith(SOURCE_LINK_PREFIX) && citationSources != null) {
                        try {
                            int n = Integer.parseInt(u.substring(SOURCE_LINK_PREFIX.length()));
                            WebSecurity.Source src = citationSources.get(n);
                            if (src != null) linkOpener.openSource(src);
                        } catch (NumberFormatException ignored) {}
                    } else if (WebSecurity.validatePublicHttpsUrl(u) == null) {
                        linkOpener.openVerifiedUrl(u);
                    }
                }
                return true; // never navigate inside the WebView
            }

            @Override
            public void onPageFinished(WebView view, String url) {
                if (!serveKatex) return;
                // Measure exact rendered KaTeX height (including after web fonts settle) so tall formulas never clip.
                Runnable measure = () -> view.evaluateJavascript(
                        "(function(){return Math.ceil(Math.max(document.body.scrollHeight,document.documentElement.scrollHeight));})()",
                        val -> {
                            try {
                                int cssPx = Integer.parseInt(val == null ? "0" : val.replace("\"", "").trim());
                                if (cssPx > 0) {
                                    ViewGroup.LayoutParams lp = view.getLayoutParams();
                                    if (lp != null) {
                                        lp.height = Math.max(dp(28), Math.min(dp(600), Math.round((cssPx + 4) * density)));
                                        view.setLayoutParams(lp);
                                    }
                                }
                            } catch (Exception ignored) {}
                        });
                measure.run();
                view.postDelayed(measure, 150);
            }

            @Override
            public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
                if (serveKatex && request != null && request.getUrl() != null) {
                    String u = request.getUrl().toString();
                    if (u.startsWith(KATEX_ORIGIN)) {
                        String rel = u.substring(KATEX_ORIGIN.length());
                        WebResourceResponse asset = loadBundledKatexAsset(rel);
                        if (asset != null) return asset;
                    }
                }
                return new WebResourceResponse("text/plain", "UTF-8", 403, "Blocked", null,
                        new ByteArrayInputStream(new byte[0]));
            }
        });
        return wv;
    }

    private WebResourceResponse loadBundledKatexAsset(String relPath) {
        if (relPath == null || relPath.contains("..") || relPath.startsWith("/")) return null;
        if (!relPath.matches("^(katex\\.min\\.(js|css)|fonts/[A-Za-z0-9_-]+\\.woff2)$")) return null;
        try {
            InputStream in = ctx.getAssets().open("katex/" + relPath);
            String mime = relPath.endsWith(".js") ? "application/javascript"
                    : (relPath.endsWith(".css") ? "text/css" : "font/woff2");
            return new WebResourceResponse(mime, relPath.endsWith(".woff2") ? null : "UTF-8", in);
        } catch (IOException e) {
            return null;
        }
    }

    /** Display math HTML: zero JS string interpolation — fixed static script reads textContent and renders with trust:false. */
    private static String buildKatexHtml(String latex) {
        String escaped = escapeHtml(latex == null ? "" : latex);
        return "<!doctype html><html><head><meta charset='utf-8'>"
                + "<meta http-equiv='Content-Security-Policy' content=\"default-src 'none'; base-uri 'none'; form-action 'none'; style-src 'unsafe-inline' https://katex.local; font-src https://katex.local; script-src 'unsafe-inline' https://katex.local;\">"
                + "<link rel='stylesheet' href='https://katex.local/katex.min.css'>"
                + "<script src='https://katex.local/katex.min.js'></script>"
                + "<style>html,body{margin:0;padding:4px 2px;background:transparent;color:#ECECF4;font-size:16px;overflow-x:auto;}"
                + ".katex-display{margin:4px 0;}</style></head><body><div class='k-tex'>" + escaped + "</div>"
                + "<script>try{if(window.katex){var el=document.querySelector('.k-tex');"
                + "if(el){katex.render(el.textContent,el,{displayMode:true,throwOnError:false,strict:false,trust:false,maxSize:10});}}}catch(e){}</script>"
                + "</body></html>";
    }

    /** Inline math HTML: preserves bold, italic, strikethrough, inline code, verified HTTPS links, and [n] citations. */
    private static String buildInlineMathHtml(String rawParagraph, Map<Integer, WebSecurity.Source> byNum) {
        MarkdownParser.InlineResult ir = MarkdownParser.parseInline(rawParagraph);
        StringBuilder body = new StringBuilder();
        int pos = 0;
        for (MarkdownParser.InlineRun r : ir.runs) {
            if (r.start > pos) {
                body.append(escapeAndLinkCitations(ir.text.substring(pos, r.start), byNum));
            }
            String seg = ir.text.substring(r.start, r.end);
            if (r.kind == MarkdownParser.InlineKind.MATH_INLINE) {
                body.append("<span class='k-tex'>").append(escapeHtml(r.target)).append("</span>");
            } else if (r.kind == MarkdownParser.InlineKind.BOLD) {
                body.append("<b>").append(escapeAndLinkCitations(seg, byNum)).append("</b>");
            } else if (r.kind == MarkdownParser.InlineKind.ITALIC) {
                body.append("<i>").append(escapeAndLinkCitations(seg, byNum)).append("</i>");
            } else if (r.kind == MarkdownParser.InlineKind.STRIKE) {
                body.append("<s>").append(escapeAndLinkCitations(seg, byNum)).append("</s>");
            } else if (r.kind == MarkdownParser.InlineKind.CODE_INLINE) {
                body.append("<code>").append(escapeHtml(seg)).append("</code>");
            } else if (r.kind == MarkdownParser.InlineKind.LINK && WebSecurity.validatePublicHttpsUrl(r.target) == null) {
                body.append("<a href='").append(escapeHtml(r.target)).append("'>").append(escapeHtml(seg)).append("</a>");
            } else {
                body.append(escapeAndLinkCitations(seg, byNum));
            }
            pos = r.end;
        }
        if (pos < ir.text.length()) {
            body.append(escapeAndLinkCitations(ir.text.substring(pos), byNum));
        }
        return "<!doctype html><html><head><meta charset='utf-8'>"
                + "<meta http-equiv='Content-Security-Policy' content=\"default-src 'none'; base-uri 'none'; form-action 'none'; style-src 'unsafe-inline' https://katex.local; font-src https://katex.local; script-src 'unsafe-inline' https://katex.local;\">"
                + "<link rel='stylesheet' href='https://katex.local/katex.min.css'>"
                + "<script src='https://katex.local/katex.min.js'></script>"
                + "<style>html,body{margin:0;padding:2px 0;background:transparent;color:#F0F2FF;font-family:sans-serif;font-size:15.5px;line-height:1.45;}"
                + "code{font-family:monospace;background:rgba(99,102,241,0.18);color:#C7D2FE;padding:1px 4px;border-radius:4px;}"
                + "b{color:#FFFFFF;}a{color:#818CF8;text-decoration:underline;}</style></head><body><div>" + body + "</div>"
                + "<script>try{if(window.katex){document.querySelectorAll('.k-tex').forEach(function(el){"
                + "katex.render(el.textContent,el,{displayMode:false,throwOnError:false,strict:false,trust:false,maxSize:10});});}}catch(e){}</script>"
                + "</body></html>";
    }

    private static String escapeAndLinkCitations(String raw, Map<Integer, WebSecurity.Source> byNum) {
        if (byNum == null || byNum.isEmpty()) return escapeHtml(raw).replace("\n", "<br>");
        StringBuilder sb = new StringBuilder();
        Matcher m = INLINE_CITE.matcher(raw);
        int last = 0;
        while (m.find()) {
            sb.append(escapeHtml(raw.substring(last, m.start())).replace("\n", "<br>"));
            int n = -1;
            try { n = Integer.parseInt(m.group(1)); } catch (NumberFormatException ignored) {}
            WebSecurity.Source src = byNum.get(n);
            if (src != null) {
                sb.append("<a href='").append(SOURCE_LINK_PREFIX).append(n).append("'>")
                        .append(escapeHtml(m.group())).append("</a>");
            } else {
                sb.append(escapeHtml(m.group()));
            }
            last = m.end();
        }
        sb.append(escapeHtml(raw.substring(last)).replace("\n", "<br>"));
        return sb.toString();
    }

    private static String buildSvgHtml(String cleanSvg, boolean zoomable) {
        String viewport = zoomable
                ? "<meta name='viewport' content='width=device-width,initial-scale=1.0,maximum-scale=6.0,user-scalable=yes'>"
                : "<meta name='viewport' content='width=device-width,initial-scale=1.0'>";
        return "<!doctype html><html><head><meta charset='utf-8'>" + viewport
                + "<meta http-equiv='Content-Security-Policy' content=\"default-src 'none'; base-uri 'none'; form-action 'none'; style-src 'unsafe-inline'; img-src 'none'; script-src 'none';\">"
                + "<style>html,body{margin:0;padding:6px;background:#0C0C13;width:100%;height:100%;box-sizing:border-box;display:flex;align-items:center;justify-content:center;}"
                + "svg{width:100%;height:auto;max-width:100%;max-height:100%;display:block;}</style></head><body>"
                + cleanSvg + "</body></html>";
    }

    private TextView makeStyledProse(MarkdownParser.InlineResult ir, List<WebSecurity.Source> sources) {
        return makeStyledProse(ir, sources, null);
    }

    private TextView makeStyledProse(MarkdownParser.InlineResult ir, List<WebSecurity.Source> sources,
                                     View.OnLongClickListener messageLongClick) {
        TextView tv = makeProseTextView(messageLongClick);
        tv.setText(styleInline(ir, sources));
        return tv;
    }

    private TextView makeProseTextView() {
        return makeProseTextView(null);
    }

    private TextView makeProseTextView(View.OnLongClickListener messageLongClick) {
        TextView tv = new TextView(ctx);
        tv.setTextSize(15.5f);
        tv.setLineSpacing(dp(3), 1.0f);
        tv.setTextColor(TEXT_SOFT);
        tv.setTextIsSelectable(true);
        tv.setMovementMethod(new SelectableLinkMovementMethod());
        if (messageLongClick != null) {
            tv.setLongClickable(true);
            tv.setOnLongClickListener(messageLongClick);
        }
        return tv;
    }

    CharSequence styleInline(MarkdownParser.InlineResult ir, List<WebSecurity.Source> sources) {
        SpannableStringBuilder sb = new SpannableStringBuilder(ir.text);
        int flags = Spanned.SPAN_EXCLUSIVE_EXCLUSIVE;
        for (MarkdownParser.InlineRun run : ir.runs) {
            if (run.end <= run.start || run.end > sb.length()) continue;
            switch (run.kind) {
                case BOLD:
                    sb.setSpan(new StyleSpan(Typeface.BOLD), run.start, run.end, flags);
                    sb.setSpan(new ForegroundColorSpan(Color.WHITE), run.start, run.end, flags);
                    break;
                case ITALIC:
                    sb.setSpan(new StyleSpan(Typeface.ITALIC), run.start, run.end, flags);
                    break;
                case STRIKE:
                    sb.setSpan(new StrikethroughSpan(), run.start, run.end, flags);
                    break;
                case CODE_INLINE:
                    sb.setSpan(new TypefaceSpan("monospace"), run.start, run.end, flags);
                    sb.setSpan(new BackgroundColorSpan(0x286366F1), run.start, run.end, flags);
                    sb.setSpan(new ForegroundColorSpan(PhosphorTheme.INDIGO_TINT), run.start, run.end, flags);
                    break;
                case MATH_INLINE:
                    sb.setSpan(new TypefaceSpan("monospace"), run.start, run.end, flags);
                    sb.setSpan(new ForegroundColorSpan(LAVENDER), run.start, run.end, flags);
                    break;
                case LINK: {
                    final String url = run.target;
                    if (WebSecurity.validatePublicHttpsUrl(url) == null) {
                        sb.setSpan(new ClickableSpan() {
                            @Override public void onClick(View widget) {
                                if (linkOpener != null) linkOpener.openVerifiedUrl(url);
                            }
                            @Override public void updateDrawState(TextPaint ds) {
                                ds.setColor(HOTPINK);
                                ds.setUnderlineText(true);
                            }
                        }, run.start, run.end, flags);
                    }
                    break;
                }
            }
        }

        if (sources != null && !sources.isEmpty()) {
            Map<Integer, WebSecurity.Source> byNum = new HashMap<>();
            for (WebSecurity.Source s : sources) byNum.put(s.number, s);
            Matcher m = INLINE_CITE.matcher(sb.toString());
            while (m.find()) {
                if (sb.getSpans(m.start(), m.end(), TypefaceSpan.class).length > 0) continue;
                int n;
                try { n = Integer.parseInt(m.group(1)); } catch (NumberFormatException e) { continue; }
                final WebSecurity.Source src = byNum.get(n);
                if (src == null) continue;
                sb.setSpan(new ClickableSpan() {
                    @Override public void onClick(View widget) {
                        if (linkOpener != null) linkOpener.openSource(src);
                    }
                    @Override public void updateDrawState(TextPaint ds) {
                        ds.setColor(HOTPINK);
                        ds.setUnderlineText(true);
                    }
                }, m.start(), m.end(), flags);
            }
        }
        return sb;
    }

    /** Calls RichText.highlight directly so code containing literal triple backticks is never corrupted. */
    private CharSequence highlightCode(String lang, String code) {
        String safeCode = code == null ? "" : code;
        List<RichText.Run> runs = new ArrayList<>();
        RichText.highlight(safeCode, 0, lang == null ? "" : lang.toLowerCase(java.util.Locale.ROOT), runs);
        SpannableStringBuilder sb = new SpannableStringBuilder(safeCode);
        int flags = Spanned.SPAN_EXCLUSIVE_EXCLUSIVE;
        for (RichText.Run run : runs) {
            if (run.end <= run.start || run.start < 0 || run.end > sb.length()) continue;
            switch (run.kind) {
                case COMMENT:
                    sb.setSpan(new StyleSpan(Typeface.ITALIC), run.start, run.end, flags);
                    sb.setSpan(new ForegroundColorSpan(0xFF7E85A3), run.start, run.end, flags);
                    break;
                case KEYWORD:
                    sb.setSpan(new ForegroundColorSpan(0xFFA5B4FC), run.start, run.end, flags);
                    break;
                case STRING:
                    sb.setSpan(new ForegroundColorSpan(0xFF34D399), run.start, run.end, flags);
                    break;
                case NUMBER:
                    sb.setSpan(new ForegroundColorSpan(0xFFFBBF24), run.start, run.end, flags);
                    break;
                case TAG:
                    sb.setSpan(new ForegroundColorSpan(0xFF818CF8), run.start, run.end, flags);
                    break;
                case ATTRIBUTE:
                    sb.setSpan(new ForegroundColorSpan(0xFFC7D2FE), run.start, run.end, flags);
                    break;
                case FUNCTION:
                    sb.setSpan(new ForegroundColorSpan(0xFF67E8F9), run.start, run.end, flags);
                    break;
                default:
                    break;
            }
        }
        return sb;
    }

    private void showCopyAction(String title, String actionLabel, Runnable action) {
        PhosphorTheme.showOptionSheet(ctx, title, new String[]{actionLabel}, null, -1, which -> action.run());
    }

    private void copyToClipboard(String label, String text, String toast) {
        ClipboardManager cm = (ClipboardManager) ctx.getSystemService(Context.CLIPBOARD_SERVICE);
        if (cm != null) {
            cm.setPrimaryClip(ClipData.newPlainText(label, text == null ? "" : text));
            Toast.makeText(ctx, toast, Toast.LENGTH_SHORT).show();
        }
    }

    private static boolean containsWebView(View v) {
        if (v instanceof WebView) return true;
        if (v instanceof ViewGroup) {
            ViewGroup vg = (ViewGroup) v;
            for (int i = 0; i < vg.getChildCount(); i++) {
                if (containsWebView(vg.getChildAt(i))) return true;
            }
        }
        return false;
    }

    /** Detaches every WebView from its parent before calling destroy(), preventing Chromium leaks/crashes. */
    static void destroyWebViewsIn(View v) {
        if (v instanceof WebView) {
            WebView wv = (WebView) v;
            Object tag = wv.getTag();
            if (tag instanceof Runnable) ((Runnable) tag).run();
            wv.setTag(null);
            if (wv.getParent() instanceof ViewGroup) {
                ((ViewGroup) wv.getParent()).removeView(wv);
            }
            wv.stopLoading();
            wv.loadUrl("about:blank");
            wv.destroy();
        } else if (v instanceof ViewGroup) {
            ViewGroup vg = (ViewGroup) v;
            List<View> children = new ArrayList<>(vg.getChildCount());
            for (int i = 0; i < vg.getChildCount(); i++) children.add(vg.getChildAt(i));
            for (View child : children) destroyWebViewsIn(child);
        }
    }

    private static String buildSourcesKey(List<WebSecurity.Source> sources) {
        if (sources == null || sources.isEmpty()) return "";
        StringBuilder sb = new StringBuilder();
        for (WebSecurity.Source s : sources) sb.append(s.number).append('=').append(s.url).append(';');
        return sb.toString();
    }

    private static String escapeHtml(String s) {
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\"", "&quot;").replace("'", "&#39;");
    }

    private int dp(int v) {
        return Math.round(v * density);
    }

    private GradientDrawable rounded(int fill, int radiusDp, int strokeColor, int strokePx) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(fill);
        d.setCornerRadius(dp(radiusDp));
        if (strokePx > 0) d.setStroke(strokePx, strokeColor);
        return d;
    }

    private GradientDrawable cellBorder(int fill) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(fill);
        d.setStroke(1, BORDER);
        return d;
    }

    private static final class CopyActionModeCallback implements ActionMode.Callback {
        private final int itemId;
        private final String label;
        private final Runnable action;

        CopyActionModeCallback(int itemId, String label, Runnable action) {
            this.itemId = itemId;
            this.label = label;
            this.action = action;
        }

        @Override public boolean onCreateActionMode(ActionMode mode, Menu menu) {
            menu.add(Menu.NONE, itemId, Menu.NONE, label);
            return true;
        }

        @Override public boolean onPrepareActionMode(ActionMode mode, Menu menu) { return false; }

        @Override public boolean onActionItemClicked(ActionMode mode, MenuItem item) {
            if (item.getItemId() == itemId) {
                action.run();
                mode.finish();
                return true;
            }
            return false;
        }

        @Override public void onDestroyActionMode(ActionMode mode) {}
    }

    /** Per-TextView movement method preserving both ClickableSpan taps and long-press text selection. */
    static final class SelectableLinkMovementMethod extends ArrowKeyMovementMethod {
        private ClickableSpan downSpan;

        @Override
        public boolean onTouchEvent(TextView widget, Spannable buffer, MotionEvent event) {
            int action = event.getAction();
            if (action == MotionEvent.ACTION_CANCEL) {
                downSpan = null;
                return super.onTouchEvent(widget, buffer, event);
            }
            if (action == MotionEvent.ACTION_UP || action == MotionEvent.ACTION_DOWN) {
                ClickableSpan hit = findSpan(widget, buffer, event);
                if (action == MotionEvent.ACTION_DOWN) {
                    downSpan = hit;
                    super.onTouchEvent(widget, buffer, event);
                    return true;
                }
                ClickableSpan pressed = downSpan;
                downSpan = null;
                boolean isLongPress = (event.getEventTime() - event.getDownTime())
                        >= ViewConfiguration.getLongPressTimeout();
                if (pressed != null && pressed == hit && !isLongPress && !widget.hasSelection()) {
                    pressed.onClick(widget);
                    return true;
                }
            }
            return super.onTouchEvent(widget, buffer, event);
        }

        private static ClickableSpan findSpan(TextView widget, Spannable buffer, MotionEvent event) {
            int x = (int) event.getX() - widget.getTotalPaddingLeft() + widget.getScrollX();
            int y = (int) event.getY() - widget.getTotalPaddingTop() + widget.getScrollY();
            Layout layout = widget.getLayout();
            if (layout == null || y < 0 || y > layout.getHeight()) return null;
            int line = layout.getLineForVertical(y);
            if (x < layout.getLineLeft(line) || x > layout.getLineRight(line)) return null;
            int off = layout.getOffsetForHorizontal(line, x);
            ClickableSpan[] links = buffer.getSpans(off, off, ClickableSpan.class);
            return (links != null && links.length > 0) ? links[0] : null;
        }
    }
}
