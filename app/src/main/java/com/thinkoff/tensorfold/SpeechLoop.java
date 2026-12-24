package com.thinkoff.tensorfold;

import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.speech.RecognitionListener;
import android.speech.RecognizerIntent;
import android.speech.SpeechRecognizer;
import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;
import android.speech.tts.Voice;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.function.Consumer;

/**
 * Strictly on-device, offline-only speech engine (Item 7):
 *  1. Tap-to-dictate into the message box (no auto-send, no TTS readout).
 *  2. Hands-free loop: listen -> auto-send -> stream-speak cleaned prose -> listen again,
 *     surviving rotation, Settings open/close, and background/foreground resume, with a 2-minute
 *     silence idle timeout and smooth web-lookup tool transitions ("Searching the web" once).
 *  3. Per-answer read-aloud speaker button (works even with hands-free off).
 *  4. Speaking rate (0.7x-1.5x), offline-only installed voice picker, and "Test voice" preview.
 */
final class SpeechLoop {
    static final int MICROPHONE_REQUEST = 41;
    static final String PHASE_LISTENING = "LISTENING";
    static final String PHASE_RECOGNIZING = "RECOGNIZING";
    static final String PHASE_THINKING = "THINKING";
    static final String PHASE_SPEAKING = "SPEAKING";
    static final String PHASE_MUTED = "MUTED";

    static final class VoiceOption {
        final String name;
        final String label;

        VoiceOption(String name, String label) {
            this.name = name;
            this.label = label;
        }
    }

    interface Host {
        /** Final hands-free utterance to submit as a chat turn. */
        void transcript(String text);
        /** Live dictation text to place in the composer (finalResult=true when dictation ends). */
        void dictationText(String text, boolean finalResult);
        void dictationActive(boolean active);
        void voiceStatus(String text);
        void voiceActive(boolean active);
        /** Notifies UI which answer bubble (by ID, or null if none) is currently being read aloud. */
        void speakingMessageChanged(String messageId);
        /** Live partial transcript during hands-free listening (for the OLED voice overlay). */
        default void partialTranscript(String text) {}
        /** Live microphone RMS dB during hands-free listening (drives the waveform orb). */
        default void voiceRms(float rms) {}
        /** Live phase transition (LISTENING / RECOGNIZING / THINKING / SPEAKING / MUTED). */
        default void voicePhase(String phase) {}
    }

    private enum PendingMicAction { NONE, HANDS_FREE, DICTATE }

    private final Activity activity;
    private final Host host;
    private final Handler main = new Handler(Looper.getMainLooper());
    private final Runnable listenTask = this::listenHandsFree;
    private final Runnable idleTimeoutTask = this::onIdleTimeout;

    private SpeechRecognizer recognizer;
    private TextToSpeech tts;
    private boolean handsFreeActive;
    private boolean handsFreeDesired; // preserved across onPause/onResume, Settings, and rotation
    private boolean dictating;
    private boolean pendingDictationOnForeground;
    private boolean foreground;
    private boolean generating;
    private boolean ttsReady;
    private boolean ttsInitializing;
    private boolean ttsNotifyOnFailure;
    private boolean destroyed;
    private boolean muted;
    private String lastPartial = "";
    private PendingMicAction pendingMicAction = PendingMicAction.NONE;

    private int silenceMillis = 1500;
    private float speechRate = SpeechText.DEFAULT_SPEECH_RATE;
    private String preferredVoiceName = "";

    private SpeechText.Stream stream = new SpeechText.Stream();
    private boolean webAnnouncedThisTurn;
    private int recognitionEpoch, speechEpoch, pending, utteranceNumber, speakerRequestEpoch;
    private long lastSpeechActivityMs;

    private String speakingMessageId;
    private final List<Runnable> onTtsReadyQueue = new ArrayList<>();
    private final List<Consumer<List<VoiceOption>>> pendingVoiceQueries = new ArrayList<>();

    SpeechLoop(Activity activity, Host host) {
        this.activity = activity;
        this.host = host;
    }

    /** True while hands-free loop is actively running. */
    boolean active() { return handsFreeActive; }
    /** True if the user left hands-free switched on (survives backgrounding/Settings/rotation). */
    boolean handsFreeDesired() { return handsFreeDesired; }
    boolean dictating() { return dictating; }
    boolean muted() { return muted; }
    float speechRate() { return speechRate; }
    String speakingMessageId() { return speakingMessageId; }

    /** Mutes or unmutes hands-free listening while keeping the OLED voice overlay open. */
    void setMuted(boolean m) {
        if (muted == m) return;
        muted = m;
        if (muted) {
            main.removeCallbacks(listenTask);
            disposeRecognizer();
            host.voicePhase(PHASE_MUTED);
            host.voiceStatus("Voice muted");
        } else if (handsFreeActive && foreground && !generating && pending == 0 && !destroyed) {
            lastSpeechActivityMs = SystemClock.elapsedRealtime();
            host.voicePhase(PHASE_LISTENING);
            listenLater();
        }
    }

    /** Primary center-deck action: unmute, interrupt TTS, or commit current spoken utterance immediately. */
    void tapCenterAction() {
        if (!handsFreeActive) return;
        if (muted) {
            setMuted(false);
            return;
        }
        if (pending > 0) {
            speechEpoch++;
            pending = 0;
            if (tts != null) {
                try { tts.stop(); } catch (Exception ignored) {}
            }
            if (!generating) {
                lastSpeechActivityMs = SystemClock.elapsedRealtime();
                host.voicePhase(PHASE_LISTENING);
                listenLater();
            }
            return;
        }
        if (recognizer != null) {
            try { recognizer.stopListening(); } catch (Exception ignored) {}
            if (!lastPartial.isEmpty()) {
                String commit = lastPartial;
                lastPartial = "";
                disposeRecognizer();
                lastSpeechActivityMs = SystemClock.elapsedRealtime();
                host.voicePhase(PHASE_THINKING);
                host.transcript(commit);
            }
        }
    }

    void silenceMillis(int value) { silenceMillis = Math.max(500, Math.min(5000, value)); }

    void speechRate(float rate) {
        speechRate = SpeechText.clampSpeechRate(rate);
        if (ttsReady && tts != null) {
            try { tts.setSpeechRate(speechRate); } catch (Exception ignored) {}
        }
    }

    void preferredVoiceName(String name) {
        preferredVoiceName = name == null ? "" : name.trim();
        if (ttsReady && tts != null) {
            applyOfflineVoice(tts, preferredVoiceName);
        }
    }

    /** Restores saved offline voice & rate and stops any preview audio (e.g. on Settings Cancel). */
    void restoreSavedVoiceSettings() {
        if (ttsReady && tts != null) {
            if (!handsFreeActive && speakingMessageId == null) {
                speechEpoch++;
                pending = 0;
                try { tts.stop(); } catch (Exception ignored) {}
            }
            applyOfflineVoice(tts, preferredVoiceName);
            try { tts.setSpeechRate(speechRate); } catch (Exception ignored) {}
        }
    }

    /** Pauses active mic/TTS while Settings dialog is open without clearing {@code handsFreeDesired}. */
    void pauseForSettings() {
        stopDictation(false);
        stopSpeakerPlayback();
        stopHandsFree(false);
    }

    /** Resumes hands-free if desired after Settings closes (unless user cleared chat or stopped). */
    void resumeAfterSettings() {
        restoreSavedVoiceSettings();
        if (handsFreeDesired && foreground && !handsFreeActive && !destroyed && pendingMicAction == PendingMicAction.NONE) {
            startHandsFree();
        }
    }

    /** Re-arms listening in hands-free mode when a spoken submit() was cancelled (e.g. over-limit dialog). */
    void resumeListeningIfActive() {
        if (handsFreeActive && foreground && ttsReady && !generating && pending == 0 && !destroyed) {
            lastSpeechActivityMs = SystemClock.elapsedRealtime();
            listenLater();
        }
    }

    /** Restores hands-free intent after Activity recreation (e.g. rotation / process restore). */
    void restoreHandsFreeDesired(boolean desired) {
        handsFreeDesired = desired;
        if (desired && foreground && !handsFreeActive) {
            startHandsFree();
        }
    }

    void foreground() {
        foreground = true;
        if (destroyed) return;
        if (pendingDictationOnForeground) {
            pendingDictationOnForeground = false;
            startDictation();
            return;
        }
        if (handsFreeDesired && !handsFreeActive && pendingMicAction == PendingMicAction.NONE) {
            startHandsFree();
        } else if (handsFreeActive && ttsReady && pendingMicAction == PendingMicAction.NONE) {
            armIdleTimer();
            listenLater();
        }
    }

    // ---------- 1. Composer Mic: Tap-to-Dictate (no auto-send, no TTS) ----------

    void toggleDictate() {
        if (dictating) {
            stopDictation(true);
            return;
        }
        if (Build.VERSION.SDK_INT < 31 || !SpeechRecognizer.isOnDeviceRecognitionAvailable(activity)) {
            host.voiceStatus("On-device speech recognition is unavailable. Text chat still works.");
            return;
        }
        // Dictation is distinct from hands-free and bubble playback.
        if (handsFreeActive || handsFreeDesired) stopHandsFree(true);
        stopSpeakerPlayback();

        if (activity.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            pendingMicAction = PendingMicAction.DICTATE;
            activity.requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, MICROPHONE_REQUEST);
            return;
        }
        startDictation();
    }

    private void startDictation() {
        if (Build.VERSION.SDK_INT < 31 || destroyed) return;
        if (!foreground) {
            pendingDictationOnForeground = true;
            return;
        }
        pendingDictationOnForeground = false;
        disposeRecognizer();
        dictating = true;
        host.dictationActive(true);
        final int epoch = recognitionEpoch;
        try {
            recognizer = SpeechRecognizer.createOnDeviceSpeechRecognizer(activity);
            recognizer.setRecognitionListener(new RecognitionListener() {
                private boolean valid() { return epoch == recognitionEpoch && dictating && foreground && !destroyed; }
                public void onReadyForSpeech(Bundle b) { if (valid()) host.voiceStatus("Dictating… tap Stop to finish"); }
                public void onBeginningOfSpeech() {}
                public void onRmsChanged(float rms) {}
                public void onBufferReceived(byte[] bytes) {}
                public void onEndOfSpeech() { if (valid()) host.voiceStatus("Finishing dictation…"); }
                public void onPartialResults(Bundle b) {
                    if (!valid() || b == null) return;
                    ArrayList<String> list = b.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION);
                    if (list != null && !list.isEmpty() && !list.get(0).trim().isEmpty()) {
                        host.dictationText(list.get(0).trim(), false);
                    }
                }
                public void onEvent(int type, Bundle b) {}
                public void onError(int error) {
                    if (!valid()) return;
                    stopDictation(false);
                    if (error == SpeechRecognizer.ERROR_NO_MATCH || error == SpeechRecognizer.ERROR_SPEECH_TIMEOUT) {
                        host.voiceStatus("No speech detected");
                    } else {
                        host.voiceStatus("Dictation stopped (error " + error + ")");
                    }
                }
                public void onResults(Bundle b) {
                    if (!valid()) return;
                    ArrayList<String> list = b != null ? b.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION) : null;
                    String text = (list != null && !list.isEmpty()) ? list.get(0).trim() : "";
                    stopDictation(false);
                    if (!text.isEmpty()) {
                        host.dictationText(text, true);
                        host.voiceStatus("Dictated into message box");
                    }
                }
            });
            Intent intent = new Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH);
            intent.putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM);
            intent.putExtra(RecognizerIntent.EXTRA_LANGUAGE, Locale.getDefault().toLanguageTag());
            intent.putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true);
            intent.putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true);
            intent.putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1);
            intent.putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, (long) silenceMillis);
            intent.putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, (long) silenceMillis);
            recognizer.startListening(intent);
        } catch (RuntimeException e) {
            stopDictation(false);
            host.voiceStatus("On-device dictation could not start: " + e.getMessage());
        }
    }

    void stopDictation(boolean notifyStatus) {
        pendingDictationOnForeground = false;
        if (!dictating && pendingMicAction != PendingMicAction.DICTATE) return;
        if (pendingMicAction == PendingMicAction.DICTATE) pendingMicAction = PendingMicAction.NONE;
        dictating = false;
        disposeRecognizer();
        host.dictationActive(false);
        if (notifyStatus) host.voiceStatus("Dictation stopped");
    }

    // ---------- 2. Header Hands-Free Toggle ----------

    void toggleHandsFree() {
        if (handsFreeActive || handsFreeDesired) {
            stopHandsFree(true);
            host.voiceStatus("Hands-free off");
            return;
        }
        startHandsFree();
    }

    private void startHandsFree() {
        if (Build.VERSION.SDK_INT < 31 || !SpeechRecognizer.isOnDeviceRecognitionAvailable(activity)) {
            handsFreeDesired = false;
            host.voiceStatus("On-device speech recognition is unavailable. Text chat still works.");
            return;
        }
        stopDictation(false);
        stopSpeakerPlayback();
        handsFreeDesired = true;
        handsFreeActive = true;
        muted = false;
        lastPartial = "";
        lastSpeechActivityMs = SystemClock.elapsedRealtime();
        host.voiceActive(true);
        host.voicePhase(PHASE_LISTENING);
        if (activity.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            pendingMicAction = PendingMicAction.HANDS_FREE;
            activity.requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, MICROPHONE_REQUEST);
            return;
        }
        ensureTtsReady(() -> {
            if (!handsFreeActive || destroyed) return;
            if (!applyOfflineVoice(tts, preferredVoiceName)) {
                failHandsFree("Install an offline voice for your device language, then try Voice again.");
                return;
            }
            try { tts.setSpeechRate(speechRate); } catch (Exception ignored) {}
            if (foreground) {
                armIdleTimer();
                listenLater();
            }
        });
    }

    void permissionResult(boolean granted) {
        PendingMicAction action = pendingMicAction;
        pendingMicAction = PendingMicAction.NONE;
        if (action == PendingMicAction.DICTATE) {
            if (!granted) {
                host.voiceStatus("Microphone permission denied. Text chat still works.");
                return;
            }
            // onRequestPermissionsResult arrives before onResume(); startDictation defers until foreground() if needed.
            startDictation();
            return;
        }
        if (action == PendingMicAction.HANDS_FREE) {
            if (!handsFreeActive) return;
            if (!granted) {
                failHandsFree("Microphone permission denied. Text chat still works.");
                return;
            }
            ensureTtsReady(() -> {
                if (!handsFreeActive || destroyed) return;
                if (!applyOfflineVoice(tts, preferredVoiceName)) {
                    failHandsFree("Install an offline voice for your device language, then try Voice again.");
                    return;
                }
                try { tts.setSpeechRate(speechRate); } catch (Exception ignored) {}
                if (foreground) {
                    armIdleTimer();
                    listenLater();
                }
            });
        }
    }

    // ---------- 3. Per-Answer Speaker Button & Voice Settings Preview ----------

    void toggleSpeakMessage(String messageId, String rawMarkdown) {
        if (messageId == null || rawMarkdown == null) return;
        if (messageId.equals(speakingMessageId)) {
            stopSpeakerPlayback();
            return;
        }
        String clean = SpeechText.forSpeech(rawMarkdown, true).trim();
        if (clean.isEmpty()) {
            host.voiceStatus("Nothing to read aloud in this answer");
            return;
        }
        stopDictation(false);
        if (handsFreeActive || handsFreeDesired) stopHandsFree(true);
        stopSpeakerPlayback();

        final String targetId = messageId;
        final int reqEpoch = ++speakerRequestEpoch;
        speakingMessageId = targetId;
        host.speakingMessageChanged(targetId);

        ensureTtsReady(() -> {
            if (destroyed || reqEpoch != speakerRequestEpoch || !targetId.equals(speakingMessageId)) return;
            if (tts == null || !applyOfflineVoice(tts, preferredVoiceName)) {
                stopSpeakerPlayback();
                host.voiceStatus("Install an offline voice for your device language, then try Voice again.");
                return;
            }
            try { tts.setSpeechRate(speechRate); } catch (Exception ignored) {}
            speechEpoch++;
            pending = 0;
            tts.stop();
            host.voiceStatus("Reading aloud… tap ⏹ to stop");
            enqueueSpeakerText(clean);
        });
    }

    void stopSpeakerPlayback() {
        speakerRequestEpoch++;
        boolean wasSpeaking = speakingMessageId != null;
        speakingMessageId = null;
        if (wasSpeaking) {
            speechEpoch++;
            pending = 0;
            if (tts != null) tts.stop();
            host.speakingMessageChanged(null);
            host.voiceStatus("Stopped reading aloud");
        }
    }

    /** Queries installed offline-only TTS voices matching the device language. */
    void queryOfflineVoices(Consumer<List<VoiceOption>> callback) {
        if (ttsReady && tts != null) {
            callback.accept(listOfflineVoices());
            return;
        }
        pendingVoiceQueries.add(callback);
        if (ttsInitializing) return;
        ttsInitializing = true;
        initTtsInternal();
    }

    /** Plays a short offline voice preview with the supplied rate and voice name (even before Save). */
    void testVoice(float previewRate, String previewVoiceName) {
        stopDictation(false);
        stopSpeakerPlayback();
        final float clampedRate = SpeechText.clampSpeechRate(previewRate);
        final String chosenName = previewVoiceName == null ? "" : previewVoiceName.trim();
        ensureTtsReady(() -> {
            if (destroyed || tts == null) return;
            if (!applyOfflineVoice(tts, chosenName)) {
                host.voiceStatus("Install an offline voice for your device language to test speech.");
                return;
            }
            try { tts.setSpeechRate(clampedRate); } catch (Exception ignored) {}
            speechEpoch++;
            pending = 0;
            tts.stop();
            String id = speechEpoch + ":" + (++utteranceNumber);
            tts.speak("Hello! This is how TritSpeed sounds offline on your phone.",
                    TextToSpeech.QUEUE_FLUSH, null, id);
        });
    }

    private List<VoiceOption> listOfflineVoices() {
        List<VoiceOption> out = new ArrayList<>();
        if (tts == null || !ttsReady) return out;
        String lang = Locale.getDefault().getLanguage();
        Set<Voice> all;
        try { all = tts.getVoices(); } catch (Exception e) { return out; }
        if (all == null) return out;
        List<Voice> offline = new ArrayList<>();
        for (Voice v : all) {
            if (!isInstalledOfflineVoice(v, lang)) continue;
            offline.add(v);
        }
        offline.sort(Comparator
                .comparingInt(Voice::getQuality).reversed()
                .thenComparingInt(Voice::getLatency)
                .thenComparing(Voice::getName));
        int idx = 1;
        for (Voice v : offline) {
            String country = v.getLocale().getDisplayCountry();
            String qual = v.getQuality() >= Voice.QUALITY_HIGH ? "High"
                    : (v.getQuality() >= Voice.QUALITY_NORMAL ? "Normal" : "Compact");
            String lbl = "Voice " + (idx++) + (country != null && !country.isEmpty() ? (" · " + country) : "")
                    + " (" + qual + ", offline)";
            out.add(new VoiceOption(v.getName(), lbl));
        }
        return out;
    }

    /** True ONLY when voice requires no network, is already installed locally, and matches device language. */
    private static boolean isInstalledOfflineVoice(Voice v, String lang) {
        if (v == null || v.isNetworkConnectionRequired()) return false;
        if (v.getLocale() == null || !lang.equals(v.getLocale().getLanguage())) return false;
        Set<String> features = v.getFeatures();
        if (features != null && features.contains(TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED)) {
            return false;
        }
        return true;
    }

    // ---------- Offline-only TTS Initialization ----------

    private void ensureTtsReady(Runnable onReady) {
        if (ttsReady && tts != null) {
            onReady.run();
            return;
        }
        ttsNotifyOnFailure = true;
        onTtsReadyQueue.add(onReady);
        if (ttsInitializing) return;
        ttsInitializing = true;
        host.voiceStatus("Preparing on-device voice…");
        initTtsInternal();
    }

    private void initTtsInternal() {
        if (tts != null) {
            try { tts.shutdown(); } catch (Exception ignored) {}
            tts = null;
        }
        tts = new TextToSpeech(activity, status -> main.post(() -> {
            ttsInitializing = false;
            boolean notify = ttsNotifyOnFailure;
            ttsNotifyOnFailure = false;
            if (destroyed) {
                shutdownTts();
                onTtsReadyQueue.clear();
                pendingVoiceQueries.clear();
                return;
            }
            if (status != TextToSpeech.SUCCESS) {
                shutdownTts();
                onTtsReadyQueue.clear();
                deliverEmptyVoiceQueries();
                failActiveOrSpeaker(notify ? "Speech output is unavailable." : null);
                return;
            }
            if (!applyOfflineVoice(tts, preferredVoiceName)) {
                shutdownTts();
                onTtsReadyQueue.clear();
                deliverEmptyVoiceQueries();
                failActiveOrSpeaker(notify
                        ? "Install an offline voice for your device language, then try Voice again." : null);
                return;
            }
            try { tts.setSpeechRate(speechRate); } catch (Exception ignored) {}
            ttsReady = true;
            tts.setOnUtteranceProgressListener(new UtteranceProgressListener() {
                public void onStart(String id) {}
                public void onDone(String id) { main.post(() -> completed(id, false)); }
                public void onError(String id) { main.post(() -> completed(id, true)); }
            });
            List<VoiceOption> opts = listOfflineVoices();
            List<Consumer<List<VoiceOption>>> queries = new ArrayList<>(pendingVoiceQueries);
            pendingVoiceQueries.clear();
            for (Consumer<List<VoiceOption>> q : queries) q.accept(opts);

            List<Runnable> tasks = new ArrayList<>(onTtsReadyQueue);
            onTtsReadyQueue.clear();
            for (Runnable r : tasks) r.run();
        }));
    }

    private void deliverEmptyVoiceQueries() {
        List<Consumer<List<VoiceOption>>> queries = new ArrayList<>(pendingVoiceQueries);
        pendingVoiceQueries.clear();
        for (Consumer<List<VoiceOption>> q : queries) q.accept(Collections.emptyList());
    }

    private void shutdownTts() {
        ttsReady = false;
        if (tts != null) {
            try { tts.shutdown(); } catch (Exception ignored) {}
            tts = null;
        }
    }

    /** Selects ONLY an installed offline voice for the device language. Never falls back to a network voice. */
    private static boolean applyOfflineVoice(TextToSpeech engine, String requestedName) {
        if (engine == null) return false;
        String lang = Locale.getDefault().getLanguage();
        Set<Voice> voices;
        try { voices = engine.getVoices(); } catch (Exception e) { voices = null; }

        Voice chosen = null;
        if (requestedName != null && !requestedName.isEmpty() && voices != null) {
            for (Voice v : voices) {
                if (v != null && requestedName.equals(v.getName()) && isInstalledOfflineVoice(v, lang)) {
                    chosen = v;
                    break;
                }
            }
        }
        if (chosen == null) {
            Voice def = null;
            try { def = engine.getDefaultVoice(); } catch (Exception ignored) {}
            if (isInstalledOfflineVoice(def, lang)) {
                chosen = def;
            }
        }
        if (chosen == null && voices != null) {
            for (Voice v : voices) {
                if (!isInstalledOfflineVoice(v, lang)) continue;
                if (chosen == null
                        || v.getQuality() > chosen.getQuality()
                        || (v.getQuality() == chosen.getQuality() && v.getLatency() < chosen.getLatency())) {
                    chosen = v;
                }
            }
        }
        return chosen != null && engine.setVoice(chosen) == TextToSpeech.SUCCESS;
    }

    // ---------- Hands-Free Listening & 2-Minute Idle Timeout ----------

    private void armIdleTimer() {
        main.removeCallbacks(idleTimeoutTask);
        if (!handsFreeActive || destroyed) return;
        long elapsed = SystemClock.elapsedRealtime() - lastSpeechActivityMs;
        long remaining = Math.max(1000L, SpeechText.IDLE_TIMEOUT_MS - elapsed);
        main.postDelayed(idleTimeoutTask, remaining);
    }

    private void onIdleTimeout() {
        if (!handsFreeActive || destroyed) return;
        if (generating || pending > 0) {
            lastSpeechActivityMs = SystemClock.elapsedRealtime();
            armIdleTimer();
            return;
        }
        long elapsed = SystemClock.elapsedRealtime() - lastSpeechActivityMs;
        if (elapsed >= SpeechText.IDLE_TIMEOUT_MS) {
            failHandsFree("Voice paused: no speech for 2 minutes");
        } else {
            armIdleTimer();
        }
    }

    private void listenLater() {
        main.removeCallbacks(listenTask);
        if (handsFreeActive && foreground && ttsReady && !generating && pending == 0 && !muted) {
            armIdleTimer();
            main.postDelayed(listenTask, 650);
        }
    }

    private void listenHandsFree() {
        if (Build.VERSION.SDK_INT < 31) { failHandsFree("On-device voice requires Android 12 or later."); return; }
        if (!handsFreeActive || !foreground || generating || pending != 0 || destroyed || muted) return;
        if (SystemClock.elapsedRealtime() - lastSpeechActivityMs >= SpeechText.IDLE_TIMEOUT_MS) {
            failHandsFree("Voice paused: no speech for 2 minutes");
            return;
        }
        disposeRecognizer();
        lastPartial = "";
        final int epoch = recognitionEpoch;
        try {
            recognizer = SpeechRecognizer.createOnDeviceSpeechRecognizer(activity);
            recognizer.setRecognitionListener(new RecognitionListener() {
                private boolean valid() { return epoch == recognitionEpoch && handsFreeActive && foreground && !destroyed && !muted; }
                public void onReadyForSpeech(Bundle b) {
                    if (valid()) {
                        host.voicePhase(PHASE_LISTENING);
                        host.voiceStatus("Listening… tap Hands-free to pause");
                    }
                }
                public void onBeginningOfSpeech() {
                    if (valid()) {
                        lastSpeechActivityMs = SystemClock.elapsedRealtime();
                        armIdleTimer();
                    }
                }
                public void onRmsChanged(float rms) {
                    if (valid()) host.voiceRms(rms);
                }
                public void onBufferReceived(byte[] bytes) {}
                public void onEndOfSpeech() {
                    if (valid()) {
                        host.voicePhase(PHASE_RECOGNIZING);
                        host.voiceStatus("Recognizing on device…");
                    }
                }
                public void onPartialResults(Bundle b) {
                    if (!valid() || b == null) return;
                    ArrayList<String> list = b.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION);
                    if (list != null && !list.isEmpty() && !list.get(0).trim().isEmpty()) {
                        lastSpeechActivityMs = SystemClock.elapsedRealtime();
                        lastPartial = list.get(0).trim();
                        host.partialTranscript(lastPartial);
                    }
                }
                public void onEvent(int type, Bundle b) {}
                public void onError(int error) {
                    if (!valid()) return;
                    disposeRecognizer();
                    if (error == SpeechRecognizer.ERROR_NO_MATCH || error == SpeechRecognizer.ERROR_SPEECH_TIMEOUT) {
                        if (SystemClock.elapsedRealtime() - lastSpeechActivityMs >= SpeechText.IDLE_TIMEOUT_MS) {
                            failHandsFree("Voice paused: no speech for 2 minutes");
                        } else {
                            listenLater();
                        }
                    } else {
                        failHandsFree("Voice paused (recognition error " + error + "). Tap Hands-free to retry.");
                    }
                }
                public void onResults(Bundle b) {
                    if (!valid()) return;
                    ArrayList<String> results = b != null ? b.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION) : null;
                    disposeRecognizer();
                    lastPartial = "";
                    if (results == null || results.isEmpty() || results.get(0).trim().isEmpty()) {
                        listenLater();
                        return;
                    }
                    lastSpeechActivityMs = SystemClock.elapsedRealtime();
                    host.voicePhase(PHASE_THINKING);
                    host.transcript(results.get(0).trim());
                }
            });
            Intent intent = new Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH);
            intent.putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM);
            intent.putExtra(RecognizerIntent.EXTRA_LANGUAGE, Locale.getDefault().toLanguageTag());
            intent.putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true);
            intent.putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true);
            intent.putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1);
            intent.putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, (long) silenceMillis);
            intent.putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, (long) silenceMillis);
            recognizer.startListening(intent);
        } catch (RuntimeException e) {
            failHandsFree("On-device recognition could not start: " + e.getMessage());
        }
    }

    // ---------- Streaming Generation & Web-Lookup Tool Handoff ----------

    void generationStarted() {
        generationStarted(false);
    }

    /**
     * Called when generation starts (`isFollowUp=false` for Turn start, `isFollowUp=true` for tool follow-up).
     * On a tool follow-up, resets ONLY the streaming text cursor so the final answer speaks cleanly
     * after `"Searching the web."` without pausing hands-free!
     */
    void generationStarted(boolean isFollowUp) {
        generating = true;
        stopDictation(false);
        stopSpeakerPlayback();
        main.removeCallbacks(listenTask);
        main.removeCallbacks(idleTimeoutTask);
        disposeRecognizer();
        lastSpeechActivityMs = SystemClock.elapsedRealtime();
        stream = new SpeechText.Stream();
        if (!isFollowUp) {
            webAnnouncedThisTurn = false;
            speechEpoch++;
            pending = 0;
            if (tts != null) tts.stop();
        }
        if (handsFreeActive) host.voicePhase(PHASE_THINKING);
    }

    /** Announces `"Searching the web"` once per turn in hands-free mode without pausing the loop. */
    void announceWebSearchOnce() {
        if (!handsFreeActive || !foreground || !ttsReady || destroyed || webAnnouncedThisTurn) return;
        webAnnouncedThisTurn = true;
        stream = new SpeechText.Stream();
        enqueueHandsFree(Collections.singletonList("Searching the web."));
    }

    void generationText(String cumulative) {
        if (!handsFreeActive || !foreground || !ttsReady || destroyed) return;
        enqueueHandsFree(stream.updateMarkdownResync(cumulative, false));
    }

    void generationFinished(String answer, boolean success) {
        generating = false;
        lastSpeechActivityMs = SystemClock.elapsedRealtime();
        if (!handsFreeActive || !foreground || destroyed) return;
        if (!success) {
            failHandsFree("Voice paused: generation stopped or failed.");
            return;
        }
        String trimmed = answer == null ? "" : answer.trim();
        if (!trimmed.isEmpty()) {
            enqueueHandsFree(stream.updateMarkdownResync(trimmed, true));
        }
        if (pending == 0) listenLater();
        else host.voiceStatus("Speaking… tap Hands-free to stop");
    }

    private void enqueueHandsFree(List<String> segments) {
        if (tts == null || !ttsReady || segments.isEmpty()) return;
        if (!applyOfflineVoice(tts, preferredVoiceName)) {
            failHandsFree("Install an offline voice for your device language, then try Voice again.");
            return;
        }
        try { tts.setSpeechRate(speechRate); } catch (Exception ignored) {}
        String statusMsg = generating ? "Speaking… tap Stop to interrupt" : "Speaking… tap Hands-free to stop";
        for (String segment : segments) {
            for (String chunk : SpeechText.chunks(segment, TextToSpeech.getMaxSpeechInputLength() - 1)) {
                pending++;
                host.voicePhase(PHASE_SPEAKING);
                host.voiceStatus(statusMsg);
                String id = speechEpoch + ":" + (++utteranceNumber);
                if (tts.speak(chunk, TextToSpeech.QUEUE_ADD, null, id) == TextToSpeech.ERROR) {
                    failHandsFree("Speech output failed. Tap Hands-free to retry.");
                    return;
                }
            }
        }
    }

    private void enqueueSpeakerText(String cleanText) {
        if (tts == null || !ttsReady) return;
        for (String chunk : SpeechText.chunks(cleanText, TextToSpeech.getMaxSpeechInputLength() - 1)) {
            pending++;
            String id = speechEpoch + ":" + (++utteranceNumber);
            if (tts.speak(chunk, TextToSpeech.QUEUE_ADD, null, id) == TextToSpeech.ERROR) {
                stopSpeakerPlayback();
                host.voiceStatus("Speech output failed.");
                return;
            }
        }
    }

    private void completed(String id, boolean error) {
        if (id == null || !id.startsWith(speechEpoch + ":")) return;
        if (speakingMessageId != null) {
            if (error) {
                stopSpeakerPlayback();
                host.voiceStatus("Speech output failed.");
                return;
            }
            if (pending > 0) pending--;
            if (pending == 0) {
                speakingMessageId = null;
                host.speakingMessageChanged(null);
                host.voiceStatus("Finished reading aloud");
            }
            return;
        }
        if (!handsFreeActive) return;
        if (error) {
            failHandsFree("Speech output failed. Tap Hands-free to retry.");
            return;
        }
        if (pending > 0) pending--;
        if (pending == 0) {
            lastSpeechActivityMs = SystemClock.elapsedRealtime();
            if (generating) {
                host.voicePhase(PHASE_THINKING);
                host.voiceStatus("Thinking on device…");
            } else {
                host.voicePhase(muted ? PHASE_MUTED : PHASE_LISTENING);
                listenLater();
            }
        }
    }

    private void disposeRecognizer() {
        recognitionEpoch++;
        if (recognizer != null) {
            try { recognizer.destroy(); } catch (Exception ignored) {}
            recognizer = null;
        }
    }

    private void failHandsFree(String message) {
        stopHandsFree(true);
        if (message != null) host.voiceStatus(message);
    }

    private void failActiveOrSpeaker(String message) {
        if (handsFreeActive || handsFreeDesired) stopHandsFree(true);
        if (speakingMessageId != null) {
            speakingMessageId = null;
            speechEpoch++;
            pending = 0;
            host.speakingMessageChanged(null);
        }
        if (message != null) host.voiceStatus(message);
    }

    private void stopHandsFree(boolean clearDesired) {
        if (clearDesired) handsFreeDesired = false;
        handsFreeActive = false;
        muted = false;
        lastPartial = "";
        if (pendingMicAction == PendingMicAction.HANDS_FREE) pendingMicAction = PendingMicAction.NONE;
        main.removeCallbacks(listenTask);
        main.removeCallbacks(idleTimeoutTask);
        disposeRecognizer();
        speechEpoch++;
        pending = 0;
        if (tts != null) tts.stop();
        host.voiceActive(false);
    }

    /** Stops hands-free, dictation, and speaker playback completely (user intent). */
    void stop() {
        stopDictation(false);
        stopSpeakerPlayback();
        stopHandsFree(true);
    }

    /**
     * Called on Activity onPause: pauses active mic/TTS while preserving {@code handsFreeDesired}
     * so returning to foreground resumes hands-free automatically if the user left it on.
     */
    void background() {
        foreground = false;
        if (pendingMicAction != PendingMicAction.NONE) {
            disposeRecognizer();
            return;
        }
        stopDictation(false);
        stopSpeakerPlayback();
        stopHandsFree(false); // preserve handsFreeDesired for foreground() resume!
    }

    void destroy() {
        destroyed = true;
        onTtsReadyQueue.clear();
        pendingVoiceQueries.clear();
        stop();
        shutdownTts();
    }
}
