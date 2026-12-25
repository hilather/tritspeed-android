package com.thinkoff.tensorfold;

import java.util.concurrent.locks.ReentrantLock;

/**
 * The native engine. One generation at a time in the whole process: the chat waits for the lock, a connected app
 * (ConnectServer) only tries it and answers "busy" when the chat or another app holds it.
 */
final class EngineBridge {
    interface Stream { void token(byte[] text); }

    private static final boolean loaded;
    static {
        boolean ok = false;
        try {
            System.loadLibrary("tensorfold_chat");
            ok = true;
        } catch (UnsatisfiedLinkError e) {
            ok = false;
        }
        loaded = ok;
    }
    private static final ReentrantLock LOCK = new ReentrantLock();

    static boolean ready() { return loaded; }

    /** True while any chat or ConnectServer generation holds the native engine lock. */
    static boolean isBusy() { return LOCK.isLocked(); }

    /** True when the calling thread currently holds the native engine lock (re-entrant safe). */
    static boolean isHeldByCurrentThread() { return LOCK.isHeldByCurrentThread(); }

    /** Starts native stderr capture to {@code logPath} and Android logcat (idempotent, no-op on older .so). */
    static void initEngineLog(String logPath) {
        if (!loaded || logPath == null || logPath.isEmpty()) return;
        try {
            initEngineLogNative(logPath);
        } catch (UnsatisfiedLinkError ignored) {}
    }

    /** Non-colliding sentinel returned when the engine binary does not export state save/load symbols. */
    static final long ERR_UNSUPPORTED = Long.MIN_VALUE;
    /** Returned by {@link #saveState(String, String)} when another caller displaced the live engine state. */
    static final long ERR_DISPLACED = Long.MIN_VALUE + 1L;
    /** Returned by {@link #stateLoadStatus()} while a deferred state load is still waiting for model load. */
    static final long STATE_STATUS_DEFERRED = -4L;

    /** True when {@code tf_vk_state_load_status()} reports a refused/stale state file ({@code -1} or {@code -3}). */
    static boolean isStateLoadRefused(long status) {
        return status == -1L || status == -3L;
    }

    static void generate(String model, String prompt, Stream stream) {
        generate(model, prompt, null, null, stream);
    }

    /**
     * setup runs while holding the lock, just before the engine starts: the engine reads its switches (reply length,
     * precision, drafter, cache, thinking, DRY) at the start of each run.
     */
    static void generate(String model, String prompt, Runnable setup, Stream stream) {
        generate(model, prompt, null, setup, stream);
    }

    /**
     * Runs generation under {@link #LOCK}, atomically updating {@link #activeStateChatId} inside the lock:
     * clears it on entry (so non-chat callers like GPU self-check or failed runs never leave stale ownership)
     * and sets it to {@code chatId} on clean return before releasing {@link #LOCK}.
     */
    static void generate(String model, String prompt, String chatId, Runnable setup, Stream stream) {
        if (!loaded) throw new IllegalStateException("Native engine unavailable");
        LOCK.lock();
        try {
            if (setup != null) setup.run();
            // Clear after setup (setup may have preloaded state for chatId) and before native run so
            // any exception leaves activeStateChatId null rather than pointing at a previous chat.
            activeStateChatId = null;
            generateNative(model, prompt.getBytes(java.nio.charset.StandardCharsets.UTF_8), stream);
            activeStateChatId = chatId;
        } finally {
            LOCK.unlock();
        }
    }

    private static volatile String activeStateChatId;

    /** Like generate, but returns false at once when another generation is running. */
    static boolean tryGenerate(String model, String prompt, Runnable setup, Stream stream) {
        if (!loaded) throw new IllegalStateException("Native engine unavailable");
        if (!LOCK.tryLock()) return false;
        try {
            // A connected app overwrites the engine's live KV/DeltaNet state.
            activeStateChatId = null;
            if (setup != null) setup.run();
            generateNative(model, prompt.getBytes(java.nio.charset.StandardCharsets.UTF_8), stream);
            return true;
        } finally {
            LOCK.unlock();
        }
    }

    static void stop() { if (loaded) stopNative(); }
    static void reset() {
        activeStateChatId = null;
        if (loaded) resetNative();
    }

    /**
     * Unloads the cached native engine and tokenizer under {@link #LOCK} (used when switching or
     * deleting models), dropping live reading state and cached capabilities so the next turn
     * cleanly loads the newly selected model pack.
     */
    static void unloadEngine() {
        cachedCapsModel = null;
        cachedCaps = null;
        activeStateChatId = null;
        EngineSetup.clearPendingReload();
        if (!loaded) return;
        LOCK.lock();
        try {
            activeStateChatId = null;
            try {
                trimMemoryNative(2);
            } catch (UnsatisfiedLinkError ignored) {}
            resetNative();
        } finally {
            LOCK.unlock();
        }
    }

    static String activeStateChatId() { return activeStateChatId; }
    static void markActiveStateChatId(String chatId) { activeStateChatId = chatId; }

    /**
     * Saves the live KV/DeltaNet engine state to {@code path} under {@link #LOCK}, atomically verifying
     * inside the lock that {@code expectedChatId} still owns the live engine state (preventing TOCTOU
     * corruption if {@link #tryGenerate} ran between generation and save).
     * Returns bytes written (>0), {@link #ERR_DISPLACED}, {@link #ERR_UNSUPPORTED}, or a negative engine error.
     */
    static long saveState(String expectedChatId, String path) {
        if (!loaded || expectedChatId == null || path == null || path.isEmpty()) return -1L;
        LOCK.lock();
        try {
            if (!expectedChatId.equals(activeStateChatId)) return ERR_DISPLACED;
            return saveStateNative(path);
        } catch (UnsatisfiedLinkError e) {
            return ERR_UNSUPPORTED;
        } finally {
            LOCK.unlock();
        }
    }

    /**
     * Loads a saved state file into the engine under {@link #LOCK} (optionally running {@code setup}
     * first so the model/window env vars match). Returns token count (>=0), {@link #ERR_UNSUPPORTED},
     * or a negative engine refusal/error code.
     */
    static long loadState(String path, String chatId, Runnable setup) {
        if (!loaded || path == null || path.isEmpty()) return -1L;
        LOCK.lock();
        try {
            if (setup != null) setup.run();
            long tok = loadStateNative(path);
            activeStateChatId = tok >= 0 ? chatId : null;
            return tok;
        } catch (UnsatisfiedLinkError e) {
            return ERR_UNSUPPORTED;
        } finally {
            LOCK.unlock();
        }
    }

    /**
     * Lock-free query for the outcome of the most recent state load (including deferred loads):
     * {@code > 0} tokens restored, {@code 0} none asked, {@link #STATE_STATUS_DEFERRED} ({@code -4}) still deferred,
     * {@code -1} or {@code -3} refused/stale, or {@link #ERR_UNSUPPORTED} when the engine does not export it.
     */
    static long stateLoadStatus() {
        if (!loaded) return ERR_UNSUPPORTED;
        try {
            return stateLoadStatusNative();
        } catch (UnsatisfiedLinkError e) {
            return ERR_UNSUPPORTED;
        }
    }

    /** Sets the mid-run decode pace cap in tokens/sec (0 = uncapped). Safe to call from any thread mid-reply. */
    static void setPace(float tps) {
        if (loaded) setPaceNative(Float.isFinite(tps) && tps > 0f ? tps : 0f);
    }

    /**
     * Sets the mid-run prompt-reading pause between chunks in milliseconds (0 = uncapped, Item 8).
     * Resolved via dlsym against {@code tf_vk_chat_set_read_pace}; no-op if absent on older engines.
     */
    static void setReadPace(int msBetweenChunks) {
        if (!loaded) return;
        try {
            setReadPaceNative(Math.max(0, msBetweenChunks));
        } catch (UnsatisfiedLinkError ignored) {}
    }

    /** Reads the live per-reply engine stats snapshot (safe to poll every 1 s during generation). */
    static PerfStats.Snapshot readStats() {
        if (!loaded) return PerfStats.Snapshot.EMPTY;
        long[] v = statsNative();
        return PerfStats.Snapshot.fromRaw(v);
    }

    private static volatile String cachedCapsModel;
    private static volatile EngineCaps cachedCaps;

    /**
     * Returns the current engine capabilities, querying the native binary once if not yet cached.
     * Safe to call before a model folder is chosen (returns {@link EngineCaps#DEFAULT} when unloaded).
     */
    static EngineCaps currentCaps() {
        EngineCaps cur = cachedCaps;
        if (cur != null) return cur;
        if (!loaded) return EngineCaps.DEFAULT;
        return caps("");
    }

    /**
     * Queries {@code tf_vk_caps} for the given model folder (cached per model path).
     * Returns {@link EngineCaps#DEFAULT} if the engine does not yet export {@code tf_vk_caps}.
     */
    static EngineCaps caps(String modelPath) {
        if (!loaded || modelPath == null) return EngineCaps.DEFAULT;
        EngineCaps cur = cachedCaps;
        if (cur != null && modelPath.equals(cachedCapsModel)) return cur;
        try {
            byte[] raw = capsNative(modelPath);
            EngineCaps parsed = raw != null && raw.length > 0
                    ? EngineCaps.parse(new String(raw, java.nio.charset.StandardCharsets.UTF_8))
                    : EngineCaps.DEFAULT;
            cachedCapsModel = modelPath;
            cachedCaps = parsed;
            return parsed;
        } catch (UnsatisfiedLinkError e) {
            return EngineCaps.DEFAULT;
        }
    }

    /**
     * Exact prompt token count via {@code tf_vk_count_tokens} (tokenizer only, no GPU, safe to call
     * concurrently with generation). Returns a negative value when unavailable so callers fall back
     * to the character/image estimator.
     */
    static long countTokens(String modelPath, String messagesJson) {
        if (!loaded || modelPath == null || modelPath.isEmpty() || messagesJson == null) return -1L;
        try {
            return countTokensNative(modelPath, messagesJson.getBytes(java.nio.charset.StandardCharsets.UTF_8));
        } catch (UnsatisfiedLinkError e) {
            return -1L;
        }
    }

    /**
     * Maps Android {@link android.content.ComponentCallbacks2} trim levels to native trim depth:
     * 0 = no-op, 1 = drop cached tokenizer (~80 MB), 2 = drop tokenizer + unload idle engine.
     */
    static int trimDepthForLevel(int androidTrimLevel) {
        if (androidTrimLevel == android.content.ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL
                || androidTrimLevel >= android.content.ComponentCallbacks2.TRIM_MEMORY_MODERATE) {
            return 2;
        }
        if (androidTrimLevel >= android.content.ComponentCallbacks2.TRIM_MEMORY_RUNNING_MODERATE) {
            return 1;
        }
        return 0;
    }

    private static final java.util.concurrent.ExecutorService TRIM_EXEC =
            java.util.concurrent.Executors.newSingleThreadExecutor(r -> {
                Thread t = new Thread(r, "tf-trim");
                t.setDaemon(true);
                return t;
            });

    /**
     * Releases native caches under Android memory pressure without ever blocking the UI thread or
     * racing with an in-flight generation.
     */
    static void trimMemory(int androidTrimLevel) {
        if (!loaded) return;
        final int depth = trimDepthForLevel(androidTrimLevel);
        if (depth <= 0) return;
        TRIM_EXEC.execute(() -> {
            if (depth >= 2 && LOCK.tryLock()) {
                try {
                    activeStateChatId = null;
                    trimMemoryNative(2);
                } catch (UnsatisfiedLinkError ignored) {
                } finally {
                    LOCK.unlock();
                }
            } else {
                try {
                    trimMemoryNative(1);
                } catch (UnsatisfiedLinkError ignored) {}
            }
        });
    }

    private static native void generateNative(String model, byte[] prompt, Stream stream);
    private static native void stopNative();
    private static native void resetNative();
    private static native void setPaceNative(float tps);
    private static native void setReadPaceNative(int msBetweenChunks);
    private static native long[] statsNative();
    private static native byte[] capsNative(String model);
    private static native long countTokensNative(String model, byte[] messages);
    private static native void trimMemoryNative(int level);
    private static native long saveStateNative(String path);
    private static native long loadStateNative(String path);
    private static native long stateLoadStatusNative();
    private static native void initEngineLogNative(String path);
}
