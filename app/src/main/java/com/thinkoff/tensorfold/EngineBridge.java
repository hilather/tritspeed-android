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

    static void generate(String model, String prompt, Stream stream) {
        generate(model, prompt, null, stream);
    }

    /**
     * setup runs while holding the lock, just before the engine starts: the engine reads its switches (reply length,
     * precision, drafter, cache, thinking, DRY) at the start of each run.
     */
    static void generate(String model, String prompt, Runnable setup, Stream stream) {
        if (!loaded) throw new IllegalStateException("Native engine unavailable");
        LOCK.lock();
        try {
            if (setup != null) setup.run();
            generateNative(model, prompt.getBytes(java.nio.charset.StandardCharsets.UTF_8), stream);
        } finally {
            LOCK.unlock();
        }
    }

    /** Like generate, but returns false at once when another generation is running. */
    static boolean tryGenerate(String model, String prompt, Runnable setup, Stream stream) {
        if (!loaded) throw new IllegalStateException("Native engine unavailable");
        if (!LOCK.tryLock()) return false;
        try {
            if (setup != null) setup.run();
            generateNative(model, prompt.getBytes(java.nio.charset.StandardCharsets.UTF_8), stream);
            return true;
        } finally {
            LOCK.unlock();
        }
    }

    static void stop() { if (loaded) stopNative(); }
    static void reset() { if (loaded) resetNative(); }

    /** Sets the mid-run decode pace cap in tokens/sec (0 = uncapped). Safe to call from any thread mid-reply. */
    static void setPace(float tps) {
        if (loaded) setPaceNative(Float.isFinite(tps) && tps > 0f ? tps : 0f);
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
     * Queries {@code tf_vk_caps} for the given model folder (cached per model path).
     * Returns {@link EngineCaps#DEFAULT} if the engine does not yet export {@code tf_vk_caps}.
     */
    static EngineCaps caps(String modelPath) {
        if (!loaded || modelPath == null || modelPath.isEmpty()) return EngineCaps.DEFAULT;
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
    private static native long[] statsNative();
    private static native byte[] capsNative(String model);
    private static native long countTokensNative(String model, byte[] messages);
    private static native void trimMemoryNative(int level);
}
