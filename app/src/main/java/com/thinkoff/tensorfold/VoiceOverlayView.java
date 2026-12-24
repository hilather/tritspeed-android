package com.thinkoff.tensorfold;

import android.animation.ValueAnimator;
import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.RadialGradient;
import android.graphics.RectF;
import android.graphics.Shader;
import android.graphics.Typeface;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.animation.LinearInterpolator;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;

import java.util.Locale;

/**
 * Pure #000000 OLED Hands-free Voice overlay:
 *  - Luminous pulsing indigo-emerald waveform orb reacting to live mic RMS / speaking / thinking
 *  - Live listening transcript & assistant captions
 *  - Single-line "Offline TTS · 1.0× · Short answers" interactive pill
 *  - Top "39°C · Cool" thermal badge
 *  - Thumb-reachable bottom voice deck (Mute, Tap to send / Stop, Text, End)
 */
final class VoiceOverlayView extends LinearLayout {
    interface Host {
        void onVoiceMuteToggle();
        void onVoiceCenterTap();
        void onVoiceTextView();
        void onVoiceEnd();
        void onVoiceCycleRate();
    }

    private final Host host;
    private final OrbView orb;
    private final TextView thermalBadge;
    private final TextView stateLabel;
    private final TextView captionView;
    private final TextView metaPill;
    private final ImageView muteCircle;
    private final TextView muteLabel;
    private final TextView centerCircle;
    private final TextView centerLabel;

    VoiceOverlayView(Context c, Host host) {
        super(c);
        this.host = host;
        setOrientation(VERTICAL);
        setBackgroundColor(PhosphorTheme.BG_CANVAS);
        setClickable(true);

        // 1. Top bar (transparent border, true black)
        LinearLayout topBar = new LinearLayout(c);
        topBar.setOrientation(HORIZONTAL);
        topBar.setGravity(Gravity.CENTER_VERTICAL);
        topBar.setPadding(PhosphorTheme.dp(c, 16), PhosphorTheme.dp(c, 10),
                PhosphorTheme.dp(c, 16), PhosphorTheme.dp(c, 8));
        topBar.setMinimumHeight(PhosphorTheme.dp(c, 48));

        ImageView back = PhosphorTheme.circleVectorBtn(c, R.drawable.ic_phosphor_back, 34, 18,
                PhosphorTheme.TEXT_PRIMARY, 0x16FFFFFF, PhosphorTheme.BORDER_HAIRLINE);
        back.setContentDescription("End hands-free voice");
        back.setOnClickListener(v -> host.onVoiceEnd());
        topBar.addView(back);

        ImageView mark = new ImageView(c);
        mark.setImageResource(R.drawable.tritspeed_mark);
        LayoutParams markLp = new LayoutParams(PhosphorTheme.dp(c, 18), PhosphorTheme.dp(c, 18));
        markLp.setMarginStart(PhosphorTheme.dp(c, 10));
        topBar.addView(mark, markLp);

        TextView title = new TextView(c);
        title.setText("Hands-free");
        title.setTextSize(15f);
        title.setTypeface(null, Typeface.BOLD);
        title.setTextColor(PhosphorTheme.TEXT_PRIMARY);
        LayoutParams tlp = new LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        tlp.setMarginStart(PhosphorTheme.dp(c, 6));
        topBar.addView(title, tlp);

        thermalBadge = PhosphorTheme.pillEmerald(c, "LOCAL · Cool");
        topBar.addView(thermalBadge);
        addView(topBar, new LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        // 2. Center Voice Stage
        LinearLayout stage = new LinearLayout(c);
        stage.setOrientation(VERTICAL);
        stage.setGravity(Gravity.CENTER);
        stage.setPadding(PhosphorTheme.dp(c, 24), PhosphorTheme.dp(c, 12),
                PhosphorTheme.dp(c, 24), PhosphorTheme.dp(c, 12));

        orb = new OrbView(c);
        LayoutParams orbLp = new LayoutParams(PhosphorTheme.dp(c, 236), PhosphorTheme.dp(c, 236));
        orbLp.bottomMargin = PhosphorTheme.dp(c, 16);
        stage.addView(orb, orbLp);

        stateLabel = new TextView(c);
        stateLabel.setText("● LISTENING");
        stateLabel.setTextSize(11.5f);
        stateLabel.setTypeface(Typeface.MONOSPACE, Typeface.BOLD);
        stateLabel.setLetterSpacing(0.12f);
        stateLabel.setTextColor(PhosphorTheme.EMERALD);
        LayoutParams slp = new LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        slp.bottomMargin = PhosphorTheme.dp(c, 14);
        stage.addView(stateLabel, slp);

        captionView = new TextView(c);
        captionView.setText("Listening on device…");
        captionView.setTextSize(19f);
        captionView.setTypeface(null, Typeface.BOLD);
        captionView.setTextColor(PhosphorTheme.TEXT_BODY);
        captionView.setGravity(Gravity.CENTER);
        captionView.setLineSpacing(PhosphorTheme.dp(c, 4), 1f);
        captionView.setMaxWidth(PhosphorTheme.dp(c, 320));
        captionView.setMaxLines(4);
        LayoutParams clp = new LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        clp.bottomMargin = PhosphorTheme.dp(c, 20);
        stage.addView(captionView, clp);

        metaPill = new TextView(c);
        metaPill.setText("Offline TTS · 1.0× · Short answers");
        metaPill.setTextSize(10.5f);
        metaPill.setTypeface(Typeface.MONOSPACE);
        metaPill.setTextColor(PhosphorTheme.TEXT_SECONDARY);
        metaPill.setSingleLine(true);
        metaPill.setPadding(PhosphorTheme.dp(c, 13), PhosphorTheme.dp(c, 6),
                PhosphorTheme.dp(c, 13), PhosphorTheme.dp(c, 6));
        metaPill.setBackground(PhosphorTheme.rounded(c, 0xD9141620, 99, 0x1AFFFFFF, 1));
        metaPill.setOnClickListener(v -> host.onVoiceCycleRate());
        stage.addView(metaPill);

        addView(stage, new LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        // 3. Thumb-First Bottom Voice Deck
        LinearLayout deck = new LinearLayout(c);
        deck.setOrientation(HORIZONTAL);
        deck.setGravity(Gravity.CENTER_VERTICAL);
        deck.setBackground(PhosphorTheme.glassCard(
                c, 0xEB141620, 30, PhosphorTheme.BORDER_STRONG, PhosphorTheme.BORDER_SPECULAR));
        deck.setPadding(PhosphorTheme.dp(c, 18), PhosphorTheme.dp(c, 14),
                PhosphorTheme.dp(c, 18), PhosphorTheme.dp(c, 14));

        // Mute button (monochrome vector mic)
        LinearLayout muteCol = deckButtonCol(c);
        muteCircle = PhosphorTheme.circleVectorBtn(c, R.drawable.ic_phosphor_mic, 46, 20,
                PhosphorTheme.TEXT_PRIMARY, 0x14FFFFFF, 0x1AFFFFFF);
        muteLabel = deckLabel(c, "Mute", 0xFFA5ACC9);
        muteCol.addView(muteCircle);
        muteCol.addView(muteLabel, labelTopMargin(c));
        muteCol.setOnClickListener(v -> host.onVoiceMuteToggle());
        deck.addView(muteCol, new LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        // Center primary button: Tap to send / Stop
        LinearLayout centerCol = deckButtonCol(c);
        centerCircle = deckCircle(c, "■", 58, PhosphorTheme.INDIGO, PhosphorTheme.INDIGO_LIGHT, PhosphorTheme.TEXT_PRIMARY);
        centerCircle.setTextSize(18f);
        centerLabel = deckLabel(c, "Tap to send", PhosphorTheme.TEXT_PRIMARY);
        centerCol.addView(centerCircle);
        centerCol.addView(centerLabel, labelTopMargin(c));
        centerCol.setOnClickListener(v -> host.onVoiceCenterTap());
        deck.addView(centerCol, new LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1.15f));

        // Text button
        LinearLayout textCol = deckButtonCol(c);
        TextView textCircle = deckCircle(c, "≡", 46, 0x14FFFFFF, 0x1AFFFFFF, PhosphorTheme.TEXT_PRIMARY);
        TextView textLabel = deckLabel(c, "Text", 0xFFA5ACC9);
        textCol.addView(textCircle);
        textCol.addView(textLabel, labelTopMargin(c));
        textCol.setOnClickListener(v -> host.onVoiceTextView());
        deck.addView(textCol, new LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        // End button
        LinearLayout endCol = deckButtonCol(c);
        TextView endCircle = deckCircle(c, "×", 46, 0x2EEF4444, 0x66EF4444, PhosphorTheme.DANGER_TEXT);
        endCircle.setTextSize(22f);
        TextView endLabel = deckLabel(c, "End", PhosphorTheme.DANGER_TEXT);
        endCol.addView(endCircle);
        endCol.addView(endLabel, labelTopMargin(c));
        endCol.setOnClickListener(v -> host.onVoiceEnd());
        deck.addView(endCol, new LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        LayoutParams dlp = new LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        dlp.setMargins(PhosphorTheme.dp(c, 18), PhosphorTheme.dp(c, 4),
                PhosphorTheme.dp(c, 18), PhosphorTheme.dp(c, 12));
        addView(deck, dlp);
    }

    private LinearLayout deckButtonCol(Context c) {
        LinearLayout col = new LinearLayout(c);
        col.setOrientation(VERTICAL);
        col.setGravity(Gravity.CENTER_HORIZONTAL);
        return col;
    }

    private TextView deckCircle(Context c, String glyph, int sizeDp, int fill, int stroke, int textColor) {
        TextView tv = new TextView(c);
        tv.setText(glyph);
        tv.setTextSize(17f);
        tv.setTextColor(textColor);
        tv.setGravity(Gravity.CENTER);
        tv.setBackground(PhosphorTheme.circle(fill, stroke, sizeDp >= 56 ? PhosphorTheme.dp(c, 2) : 1));
        tv.setLayoutParams(new LayoutParams(PhosphorTheme.dp(c, sizeDp), PhosphorTheme.dp(c, sizeDp)));
        return tv;
    }

    private TextView deckLabel(Context c, String text, int color) {
        TextView tv = new TextView(c);
        tv.setText(text);
        tv.setTextSize(10.5f);
        tv.setTypeface(null, Typeface.BOLD);
        tv.setTextColor(color);
        tv.setSingleLine(true);
        return tv;
    }

    private LayoutParams labelTopMargin(Context c) {
        LayoutParams lp = new LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.topMargin = PhosphorTheme.dp(c, 6);
        return lp;
    }

    void startAnimating() {
        orb.start();
        refreshThermalAndMeta();
    }

    void stopAnimating() {
        orb.stop();
    }

    void refreshThermalAndMeta() {
        Context c = getContext();
        Float temp = Pace.batteryTempC(c);
        boolean cool = EngineSetup.coolMode(c);
        String paceWord = cool ? "Cool" : (Pace.MODE_OFF.equals(EngineSetup.paceMode(c)) ? "Full" : "Auto");
        String badge;
        if (temp != null) {
            badge = String.format(Locale.US, "%.0f°C · %s", temp, paceWord);
        } else {
            badge = "LOCAL · " + paceWord;
        }
        thermalBadge.setText(badge);
        boolean warm = temp != null && temp >= 42.0f;
        boolean hot = temp != null && temp >= 45.0f;
        if (hot) {
            thermalBadge.setTextColor(PhosphorTheme.DANGER_TEXT);
            thermalBadge.setBackground(PhosphorTheme.rounded(c, PhosphorTheme.DANGER_BG, 99, PhosphorTheme.DANGER_BORDER, 1));
        } else if (warm) {
            thermalBadge.setTextColor(PhosphorTheme.AMBER);
            thermalBadge.setBackground(PhosphorTheme.rounded(c, PhosphorTheme.AMBER_BG, 99, PhosphorTheme.AMBER_BORDER, 1));
        } else {
            thermalBadge.setTextColor(PhosphorTheme.EMERALD);
            thermalBadge.setBackground(PhosphorTheme.rounded(c, PhosphorTheme.EMERALD_BG, 99, PhosphorTheme.EMERALD_BORDER, 1));
        }

        android.content.SharedPreferences prefs = EngineSetup.prefs(c);
        float rate = SpeechText.clampSpeechRate(prefs.getFloat("voice_speech_rate", SpeechText.DEFAULT_SPEECH_RATE));
        boolean shortAns = prefs.getBoolean("voice_short_answers", true);
        String rateStr = String.format(Locale.US, "%.1f×", rate);
        metaPill.setText("Offline TTS · " + rateStr + " · " + (shortAns ? "Short answers" : "Full answers"));
    }

    void setPhase(String phase, boolean muted) {
        String p = phase == null ? SpeechLoop.PHASE_LISTENING : phase;
        orb.setPhase(p);

        if (muted || SpeechLoop.PHASE_MUTED.equals(p)) {
            stateLabel.setText("● MUTED");
            stateLabel.setTextColor(PhosphorTheme.AMBER);
            muteCircle.setBackground(PhosphorTheme.circle(PhosphorTheme.AMBER_BG, PhosphorTheme.AMBER_BORDER, 1));
            muteCircle.setImageTintList(android.content.res.ColorStateList.valueOf(PhosphorTheme.AMBER));
            muteLabel.setText("Unmute");
            muteLabel.setTextColor(PhosphorTheme.AMBER);
            centerLabel.setText("Resume");
        } else {
            muteCircle.setBackground(PhosphorTheme.circle(0x14FFFFFF, 0x1AFFFFFF, 1));
            muteCircle.setImageTintList(android.content.res.ColorStateList.valueOf(PhosphorTheme.TEXT_PRIMARY));
            muteLabel.setText("Mute");
            muteLabel.setTextColor(0xFFA5ACC9);
            if (SpeechLoop.PHASE_THINKING.equals(p)) {
                stateLabel.setText("● THINKING");
                stateLabel.setTextColor(PhosphorTheme.INDIGO_LIGHT);
                centerLabel.setText("Stop");
            } else if (SpeechLoop.PHASE_SPEAKING.equals(p)) {
                stateLabel.setText("● SPEAKING");
                stateLabel.setTextColor(PhosphorTheme.EMERALD);
                centerLabel.setText("Interrupt");
            } else if (SpeechLoop.PHASE_RECOGNIZING.equals(p)) {
                stateLabel.setText("● RECOGNIZING");
                stateLabel.setTextColor(PhosphorTheme.INDIGO_LIGHT);
                centerLabel.setText("Tap to send");
            } else {
                stateLabel.setText("● LISTENING");
                stateLabel.setTextColor(PhosphorTheme.EMERALD);
                centerLabel.setText("Tap to send");
            }
        }
        refreshThermalAndMeta();
    }

    void setCaption(String text, boolean quoted) {
        if (text == null || text.trim().isEmpty()) {
            captionView.setText("Speak naturally — offline on this phone");
            captionView.setTextColor(PhosphorTheme.TEXT_MUTED);
        } else {
            String t = text.trim();
            captionView.setText(quoted ? ("“" + t + "”") : t);
            captionView.setTextColor(PhosphorTheme.TEXT_BODY);
        }
    }

    void onRms(float rms) {
        orb.setRms(rms);
    }

    /** Custom luminous indigo-emerald pulsing waveform orb drawn smoothly on Canvas. */
    private static final class OrbView extends View {
        private final Paint haloPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint ringOuter = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint ringInner = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint corePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint barPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final RectF barRect = new RectF();

        private ValueAnimator anim;
        private float phaseAngle = 0f;
        private float smoothRms = 0.25f;
        private float targetRms = 0.25f;
        private String mode = SpeechLoop.PHASE_LISTENING;

        OrbView(Context c) {
            super(c);
            ringOuter.setStyle(Paint.Style.STROKE);
            ringOuter.setStrokeWidth(PhosphorTheme.dp(c, 1));
            ringOuter.setColor(0x38818CF8);

            ringInner.setStyle(Paint.Style.STROKE);
            ringInner.setStrokeWidth(PhosphorTheme.dp(c, 1.2f));
            ringInner.setColor(0x4D34D399);

            barPaint.setStyle(Paint.Style.FILL);
            barPaint.setColor(0xEBFFFFFF);
        }

        void setPhase(String phase) {
            this.mode = phase == null ? SpeechLoop.PHASE_LISTENING : phase;
        }

        void setRms(float rms) {
            float norm = Math.max(0f, Math.min(1f, (rms + 2f) / 12f));
            targetRms = 0.22f + norm * 0.78f;
        }

        void start() {
            if (anim != null && anim.isRunning()) return;
            anim = ValueAnimator.ofFloat(0f, (float) (Math.PI * 2.0));
            anim.setDuration(2400);
            anim.setRepeatCount(ValueAnimator.INFINITE);
            anim.setInterpolator(new LinearInterpolator());
            anim.addUpdateListener(a -> {
                phaseAngle = (float) a.getAnimatedValue();
                float idleTarget = SpeechLoop.PHASE_MUTED.equals(mode) ? 0.1f
                        : (SpeechLoop.PHASE_SPEAKING.equals(mode) ? 0.65f
                        : (SpeechLoop.PHASE_THINKING.equals(mode) ? 0.45f : targetRms));
                smoothRms += (idleTarget - smoothRms) * 0.16f;
                targetRms = Math.max(0.22f, targetRms * 0.94f);
                invalidate();
            });
            anim.start();
        }

        void stop() {
            if (anim != null) {
                anim.cancel();
                anim = null;
            }
        }

        @Override
        protected void onDetachedFromWindow() {
            stop();
            super.onDetachedFromWindow();
        }

        @Override
        protected void onDraw(Canvas canvas) {
            super.onDraw(canvas);
            float cx = getWidth() / 2f;
            float cy = getHeight() / 2f;
            float maxR = Math.min(cx, cy);
            if (maxR <= 0) return;

            float pulse = (float) Math.sin(phaseAngle) * 0.04f + smoothRms * 0.08f;

            // Ambient indigo-emerald halo
            haloPaint.setShader(new RadialGradient(
                    cx, cy, maxR,
                    new int[]{0x426366F1, 0x1C34D399, 0x00000000},
                    new float[]{0.35f, 0.70f, 1.0f},
                    Shader.TileMode.CLAMP));
            canvas.drawCircle(cx, cy, maxR * (0.94f + pulse * 0.5f), haloPaint);

            // Outer & inner concentric rings
            canvas.drawCircle(cx, cy, maxR * (0.87f + pulse * 0.45f), ringOuter);
            canvas.drawCircle(cx, cy, maxR * (0.69f + pulse * 0.35f), ringInner);

            // Luminous core sphere
            float coreR = maxR * (0.55f + pulse * 0.25f);
            corePaint.setShader(new RadialGradient(
                    cx - coreR * 0.30f, cy - coreR * 0.35f, coreR * 1.45f,
                    new int[]{0xFFA5B4FC, 0xFF6366F1, 0xFF1E1B4B, 0xFF060712},
                    new float[]{0f, 0.46f, 0.85f, 1.0f},
                    Shader.TileMode.CLAMP));
            canvas.drawCircle(cx, cy, coreR, corePaint);

            // 5 centered waveform bars
            float barW = PhosphorTheme.dp(getContext(), 5);
            float gap = PhosphorTheme.dp(getContext(), 5.5f);
            float totalW = 5 * barW + 4 * gap;
            float startX = cx - totalW / 2f;
            float[] baseWeights = {0.40f, 0.72f, 1.00f, 0.62f, 0.36f};
            float maxBarH = coreR * 0.92f;
            float minBarH = PhosphorTheme.dp(getContext(), 12);

            for (int i = 0; i < 5; i++) {
                float wave = (float) Math.sin(phaseAngle * 2f + i * 1.15f);
                float amp = SpeechLoop.PHASE_MUTED.equals(mode)
                        ? 0.16f
                        : baseWeights[i] * (0.55f + 0.45f * smoothRms) + wave * 0.14f * smoothRms;
                float h = Math.max(minBarH, Math.min(maxBarH, maxBarH * amp));
                float left = startX + i * (barW + gap);
                barRect.set(left, cy - h / 2f, left + barW, cy + h / 2f);
                canvas.drawRoundRect(barRect, barW / 2f, barW / 2f, barPaint);
            }
        }
    }
}
