package com.thinkoff.tensorfold;

import org.json.JSONObject;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.function.BooleanSupplier;
import java.util.regex.Pattern;

/**
 * Pure-Java storage manager and oldest-first eviction policy for Remembered Documents (Item 2).
 *
 * Saved engine KV/DeltaNet states live in {@code files/states/<chatId>.tfs} with a JSON fingerprint
 * sidecar {@code files/states/<chatId>.tfs.meta} (model pack, engine build, context window, prompt tokens).
 * Writes always go to {@code <chatId>.tfs.tmp} and are atomically renamed over {@code <chatId>.tfs}
 * without unlinking the previous file first, under {@link #IO_LOCK} so background saves, evictions,
 * and deletes never race or corrupt state.
 */
final class StateStore {
    private StateStore() {}

    static final String DIR = "states";
    static final String EXT = ".tfs";
    static final String TMP_EXT = ".tfs.tmp";
    /** Native tf_vk_state_save writes <path>.tmp before renaming to <path>; clean it if killed mid-write. */
    static final String NATIVE_TMP_EXT = ".tfs.tmp.tmp";
    static final String META_EXT = ".tfs.meta";
    static final String META_TMP_EXT = ".tfs.meta.tmp";

    static final String PREF_CAP_MB = "state_store_cap_mb";
    static final int[] CAP_MB_CHOICES = {512, 1024, 2048, 4096};
    static final int DEFAULT_CAP_MB = 2048; // 2 GB
    static final int DEFAULT_MIN_TOKENS = 1000;
    /** Minimum prompt growth before auto-resaving an already-saved state after a reply (avoids large writes every turn). */
    static final int MIN_GROWTH_TOKENS_TO_RESAVE = 512;
    static final long MIN_FREE_SPACE_BYTES = 512L * 1024L * 1024L; // 512 MB safety reserve
    /** Fixed DeltaNet recurrent/conv + hidden/PLE state overhead (~140 MB; 4.8K tokens measures ~243 MB on S26). */
    private static final long DELTANET_BASE_BYTES = 140L * 1024L * 1024L;

    private static final Pattern ID_PATTERN = Pattern.compile("[0-9]{1,19}");
    private static final Object IO_LOCK = new Object();

    static final class Meta {
        final String modelPack;
        final String engineBuild;
        final int maxCtx;
        final int promptTokens;
        final long savedAt;

        Meta(String modelPack, String engineBuild, int maxCtx, int promptTokens, long savedAt) {
            this.modelPack = modelPack == null ? "" : modelPack;
            this.engineBuild = engineBuild == null ? "" : engineBuild;
            this.maxCtx = maxCtx;
            this.promptTokens = Math.max(0, promptTokens);
            this.savedAt = savedAt;
        }

        boolean matches(String expectedModelPack, String expectedEngineBuild, int expectedMaxCtx) {
            return !modelPack.isEmpty()
                    && !engineBuild.isEmpty()
                    && modelPack.equals(expectedModelPack)
                    && engineBuild.equals(expectedEngineBuild)
                    && maxCtx == expectedMaxCtx;
        }

        String toJsonString() {
            try {
                return new JSONObject()
                        .put("modelPack", modelPack)
                        .put("engineBuild", engineBuild)
                        .put("maxCtx", maxCtx)
                        .put("promptTokens", promptTokens)
                        .put("savedAt", savedAt)
                        .toString();
            } catch (Exception e) {
                return "{}";
            }
        }

        static Meta fromJsonString(String raw) {
            if (raw == null || raw.trim().isEmpty()) return null;
            try {
                JSONObject o = new JSONObject(raw);
                String mp = o.optString("modelPack", "");
                String eb = o.optString("engineBuild", "");
                int ctx = o.optInt("maxCtx", 0);
                int pt = o.optInt("promptTokens", 0);
                long at = o.optLong("savedAt", 0L);
                if (mp.isEmpty() || eb.isEmpty() || ctx <= 0) return null;
                return new Meta(mp, eb, ctx, pt, at);
            } catch (Exception e) {
                return null;
            }
        }
    }

    static boolean validId(String chatId) {
        return chatId != null && ID_PATTERN.matcher(chatId).matches();
    }

    static int normalizeCapMb(int mb) {
        for (int c : CAP_MB_CHOICES) if (c == mb) return c;
        return DEFAULT_CAP_MB;
    }

    static long capBytesFromMb(int mb) {
        return normalizeCapMb(mb) * 1024L * 1024L;
    }

    private static File statesDirPath(File filesDir) {
        return new File(filesDir, DIR);
    }

    private static File ensureStatesDir(File filesDir) {
        File d = statesDirPath(filesDir);
        if (!d.isDirectory()) d.mkdirs();
        return d;
    }

    /** Returns the state file path without creating the directory on read/check. */
    static File stateFile(File filesDir, String chatId) {
        if (filesDir == null || !validId(chatId)) return null;
        return new File(statesDirPath(filesDir), chatId + EXT);
    }

    /** Returns the sidecar metadata file path without creating the directory. */
    static File metaFile(File filesDir, String chatId) {
        if (filesDir == null || !validId(chatId)) return null;
        return new File(statesDirPath(filesDir), chatId + META_EXT);
    }

    /** Returns the temp file path, creating {@code files/states/} so native writers can open it. */
    static File tempFile(File filesDir, String chatId) {
        if (filesDir == null || !validId(chatId)) return null;
        return new File(ensureStatesDir(filesDir), chatId + TMP_EXT);
    }

    static boolean hasState(File filesDir, String chatId) {
        synchronized (IO_LOCK) {
            File f = stateFile(filesDir, chatId);
            return f != null && f.isFile() && f.length() > 0L;
        }
    }

    /** Returns the set of chat IDs that currently have a non-empty saved reading state (one directory read). */
    static java.util.Set<String> savedChatIds(File filesDir) {
        java.util.Set<String> out = new java.util.HashSet<>();
        if (filesDir == null) return out;
        synchronized (IO_LOCK) {
            File dir = statesDirPath(filesDir);
            if (!dir.isDirectory()) return out;
            File[] files = dir.listFiles();
            if (files == null) return out;
            for (File f : files) {
                if (!f.isFile() || f.length() <= 0L) continue;
                String name = f.getName();
                if (!name.endsWith(EXT)) continue;
                String id = name.substring(0, name.length() - EXT.length());
                if (validId(id)) out.add(id);
            }
        }
        return out;
    }

    static Meta readMeta(File filesDir, String chatId) {
        synchronized (IO_LOCK) {
            File mf = metaFile(filesDir, chatId);
            if (mf == null || !mf.isFile()) return null;
            try {
                byte[] bytes = Files.readAllBytes(mf.toPath());
                return Meta.fromJsonString(new String(bytes, StandardCharsets.UTF_8));
            } catch (Exception e) {
                return null;
            }
        }
    }

    /**
     * Checks that a saved state file's sidecar matches the active model pack, engine build, and context window.
     * If a state file exists with missing or mismatched metadata, deletes BOTH the state file and its sidecar
     * immediately without ever invoking native {@code loadState}, returning {@code false}.
     */
    static boolean verifyOrDeleteMismatch(File filesDir, String chatId,
                                          String expectedModelPack, String expectedEngineBuild,
                                          int expectedMaxCtx) {
        synchronized (IO_LOCK) {
            File f = stateFile(filesDir, chatId);
            if (f == null || !f.isFile() || f.length() <= 0L) return false;
            Meta meta = readMeta(filesDir, chatId);
            if (meta != null && meta.matches(expectedModelPack, expectedEngineBuild, expectedMaxCtx)) {
                return true;
            }
            delete(filesDir, chatId);
            return false;
        }
    }

    /** Atomically moves {@code <chatId>.tfs.tmp} over {@code <chatId>.tfs}, preserving prior file on failure. */
    static boolean commitTemp(File filesDir, String chatId) {
        return commitTempWithMeta(filesDir, chatId, null, null);
    }

    /**
     * Atomically commits {@code <chatId>.tfs.tmp} -> {@code <chatId>.tfs} under {@link #IO_LOCK},
     * checking {@code allowCommit} right before renaming so a concurrent delete / Forget / chat switch
     * cannot be resurrected by a finishing background save.
     */
    static boolean commitTempIf(File filesDir, String chatId, BooleanSupplier allowCommit) {
        return commitTempWithMeta(filesDir, chatId, null, allowCommit);
    }

    /**
     * Atomically commits {@code <chatId>.tfs.tmp} -> {@code <chatId>.tfs} and writes {@code <chatId>.tfs.meta}
     * (when {@code meta != null}) under {@link #IO_LOCK}.
     */
    static boolean commitTempWithMeta(File filesDir, String chatId, Meta meta, BooleanSupplier allowCommit) {
        synchronized (IO_LOCK) {
            if (filesDir == null || !validId(chatId)) return false;
            File dir = statesDirPath(filesDir);
            File tmp = new File(dir, chatId + TMP_EXT);
            File dst = new File(dir, chatId + EXT);
            if (allowCommit != null && !allowCommit.getAsBoolean()) {
                if (tmp.exists()) tmp.delete();
                return false;
            }
            if (!tmp.isFile() || tmp.length() <= 0L) {
                if (tmp.exists()) tmp.delete();
                return false;
            }
            ensureStatesDir(filesDir);
            boolean moved = false;
            try {
                Files.move(tmp.toPath(), dst.toPath(),
                        StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
                moved = true;
            } catch (Exception atomicErr) {
                // Fallback on filesystems that don't support ATOMIC_MOVE flag in java.nio.file
                if (tmp.renameTo(dst)) {
                    moved = true;
                }
            }
            if (!moved) {
                tmp.delete();
                return false;
            }
            dst.setLastModified(System.currentTimeMillis());
            if (meta != null) {
                writeMetaLocked(dir, chatId, meta);
            }
            return true;
        }
    }

    private static void writeMetaLocked(File dir, String chatId, Meta meta) {
        File mtmp = new File(dir, chatId + META_TMP_EXT);
        File mdst = new File(dir, chatId + META_EXT);
        try {
            Files.write(mtmp.toPath(), meta.toJsonString().getBytes(StandardCharsets.UTF_8));
            try {
                Files.move(mtmp.toPath(), mdst.toPath(),
                        StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
            } catch (Exception atomicErr) {
                if (!mtmp.renameTo(mdst)) mtmp.delete();
            }
        } catch (Exception e) {
            if (mtmp.exists()) mtmp.delete();
        }
    }

    /** Refreshes last-used timestamp on load so oldest-unused states evict first. */
    static void touch(File filesDir, String chatId) {
        synchronized (IO_LOCK) {
            File f = stateFile(filesDir, chatId);
            if (f != null && f.isFile()) {
                f.setLastModified(System.currentTimeMillis());
            }
        }
    }

    static void delete(File filesDir, String chatId) {
        synchronized (IO_LOCK) {
            if (filesDir == null || !validId(chatId)) return;
            File d = statesDirPath(filesDir);
            if (!d.isDirectory()) return;
            File f = new File(d, chatId + EXT);
            if (f.exists()) f.delete();
            File tmp = new File(d, chatId + TMP_EXT);
            if (tmp.exists()) tmp.delete();
            File ntmp = new File(d, chatId + NATIVE_TMP_EXT);
            if (ntmp.exists()) ntmp.delete();
            File mf = new File(d, chatId + META_EXT);
            if (mf.exists()) mf.delete();
            File mtmp = new File(d, chatId + META_TMP_EXT);
            if (mtmp.exists()) mtmp.delete();
        }
    }

    /** Deletes orphaned .tfs.tmp / .tfs.tmp.tmp / .tfs.meta.tmp files left behind by a killed save. */
    static int sweepOrphanedTemps(File filesDir) {
        synchronized (IO_LOCK) {
            if (filesDir == null) return 0;
            File d = statesDirPath(filesDir);
            if (!d.isDirectory()) return 0;
            File[] tmps = d.listFiles((dir, name) -> name.endsWith(TMP_EXT)
                    || name.endsWith(NATIVE_TMP_EXT) || name.endsWith(META_TMP_EXT));
            if (tmps == null) return 0;
            int removed = 0;
            for (File f : tmps) {
                if (f.delete()) removed++;
            }
            return removed;
        }
    }

    /** Removes all saved reading states ("Forget saved documents"). Returns total bytes freed. */
    static long clearAll(File filesDir) {
        synchronized (IO_LOCK) {
            if (filesDir == null) return 0L;
            File d = statesDirPath(filesDir);
            if (!d.isDirectory()) return 0L;
            File[] all = d.listFiles();
            if (all == null) return 0L;
            long freed = 0L;
            for (File f : all) {
                String name = f.getName();
                if (f.isFile() && (name.endsWith(EXT) || name.endsWith(TMP_EXT) || name.endsWith(NATIVE_TMP_EXT)
                        || name.endsWith(META_EXT) || name.endsWith(META_TMP_EXT))) {
                    long len = f.length();
                    if (f.delete() && (name.endsWith(EXT) || name.endsWith(TMP_EXT) || name.endsWith(NATIVE_TMP_EXT))) {
                        freed += len;
                    }
                }
            }
            return freed;
        }
    }

    static List<File> listStates(File filesDir) {
        synchronized (IO_LOCK) {
            List<File> out = new ArrayList<>();
            if (filesDir == null) return out;
            File d = statesDirPath(filesDir);
            if (!d.isDirectory()) return out;
            File[] files = d.listFiles((dir, name) -> name.endsWith(EXT));
            if (files == null) return out;
            for (File f : files) {
                String name = f.getName();
                String id = name.substring(0, name.length() - EXT.length());
                if (f.isFile() && validId(id)) out.add(f);
            }
            return out;
        }
    }

    static long totalBytes(File filesDir) {
        synchronized (IO_LOCK) {
            long sum = 0L;
            for (File f : listStates(filesDir)) sum += f.length();
            return sum;
        }
    }

    static int count(File filesDir) {
        return listStates(filesDir).size();
    }

    private static final class SnapshotEntry {
        final File file;
        final String name;
        final long mtime;
        final long size;

        SnapshotEntry(File file) {
            this.file = file;
            this.name = file.getName();
            this.mtime = file.lastModified();
            this.size = file.length();
        }
    }

    /**
     * Evicts oldest {@code .tfs} files first (by snapshotted lastModified ascending, tie-broken by name)
     * until total storage is {@code <= capBytes}, never evicting {@code protectedChatId}.
     * Returns the number of evicted files.
     */
    static int evictToCap(File filesDir, long capBytes, String protectedChatId) {
        synchronized (IO_LOCK) {
            long cap = Math.max(0L, capBytes);
            List<File> rawFiles = listStates(filesDir);
            List<SnapshotEntry> entries = new ArrayList<>(rawFiles.size());
            long total = 0L;
            for (File f : rawFiles) {
                SnapshotEntry e = new SnapshotEntry(f);
                entries.add(e);
                total += e.size;
            }
            if (total <= cap) return 0;

            entries.sort(Comparator.comparingLong((SnapshotEntry e) -> e.mtime).thenComparing(e -> e.name));
            String protectedName = validId(protectedChatId) ? (protectedChatId + EXT) : null;
            int evicted = 0;
            for (SnapshotEntry e : entries) {
                if (total <= cap) break;
                if (protectedName != null && protectedName.equals(e.name)) continue;
                if (e.file.delete()) {
                    String chatId = e.name.substring(0, e.name.length() - EXT.length());
                    File mf = new File(statesDirPath(filesDir), chatId + META_EXT);
                    if (mf.exists()) mf.delete();
                    total -= e.size;
                    evicted++;
                }
            }
            return evicted;
        }
    }

    /** Estimates saved state file size for {@code promptTokens} (KV cache + DeltaNet recurrent states). */
    static long estimatedStateBytes(int promptTokens, int kvBytesPerToken) {
        long bpt = Math.max(1024L, kvBytesPerToken);
        return DELTANET_BASE_BYTES + Math.max(0L, promptTokens) * bpt;
    }

    static boolean shouldAutoSave(int promptTokens, int minTokens, long usableDiskBytes) {
        return shouldAutoSave(promptTokens, minTokens, usableDiskBytes, EngineCaps.DEFAULT_KV_BYTES_PER_TOKEN);
    }

    static boolean shouldAutoSave(int promptTokens, int minTokens, long usableDiskBytes, int kvBytesPerToken) {
        if (promptTokens < Math.max(1, minTokens)) return false;
        long needed = MIN_FREE_SPACE_BYTES + estimatedStateBytes(promptTokens, kvBytesPerToken);
        return usableDiskBytes >= needed;
    }

    /** True if the estimated state file fits inside the user's configured total storage budget. */
    static boolean fitsBudget(int promptTokens, int kvBytesPerToken, long capBytes) {
        return capBytes > 0L && estimatedStateBytes(promptTokens, kvBytesPerToken) <= capBytes;
    }

    static boolean shouldSaveAfterReply(int promptTokens, int lastSavedTokens, boolean hasExistingState,
                                        int minTokens, long usableDiskBytes, int kvBytesPerToken) {
        return shouldSaveAfterReply(promptTokens, lastSavedTokens, hasExistingState,
                minTokens, usableDiskBytes, kvBytesPerToken, capBytesFromMb(DEFAULT_CAP_MB));
    }

    /**
     * Decides whether to auto-save immediately after a reply completes:
     *  - Skips if the estimated state exceeds the configured storage cap or free disk reserve.
     *  - First save once the chat crosses {@code minTokens} (default 1,000).
     *  - Subsequent saves ONLY when the prompt has grown meaningfully (at least max(512, 25% of lastSavedTokens)),
     *    avoiding rewriting large state files under EngineBridge.LOCK after every short follow-up turn.
     */
    static boolean shouldSaveAfterReply(int promptTokens, int lastSavedTokens, boolean hasExistingState,
                                        int minTokens, long usableDiskBytes, int kvBytesPerToken, long capBytes) {
        if (!fitsBudget(promptTokens, kvBytesPerToken, capBytes)) return false;
        if (!shouldAutoSave(promptTokens, minTokens, usableDiskBytes, kvBytesPerToken)) return false;
        if (!hasExistingState || lastSavedTokens <= 0) return true;
        int growthThreshold = Math.max(MIN_GROWTH_TOKENS_TO_RESAVE, lastSavedTokens / 4);
        return (promptTokens - lastSavedTokens) >= growthThreshold;
    }

    static boolean shouldSaveOnLeave(int promptTokens, int lastSavedTokens, boolean hasExistingState,
                                     int minTokens, long usableDiskBytes, int kvBytesPerToken) {
        return shouldSaveOnLeave(promptTokens, lastSavedTokens, hasExistingState,
                minTokens, usableDiskBytes, kvBytesPerToken, capBytesFromMb(DEFAULT_CAP_MB));
    }

    /**
     * Decides whether to save when leaving the chat (switching chats, starting a new chat, or backgrounding):
     * saves any unsaved tokens above {@code minTokens} that fit within the configured storage budget.
     */
    static boolean shouldSaveOnLeave(int promptTokens, int lastSavedTokens, boolean hasExistingState,
                                     int minTokens, long usableDiskBytes, int kvBytesPerToken, long capBytes) {
        if (!fitsBudget(promptTokens, kvBytesPerToken, capBytes)) return false;
        if (!shouldAutoSave(promptTokens, minTokens, usableDiskBytes, kvBytesPerToken)) return false;
        return !hasExistingState || promptTokens > lastSavedTokens;
    }

    static String formatSize(long bytes) {
        if (bytes <= 0L) return "0 MB";
        double mb = bytes / (1024.0 * 1024.0);
        if (mb >= 1024.0) {
            return String.format(Locale.US, "%.2f GB", mb / 1024.0);
        }
        return String.format(Locale.US, "%.0f MB", Math.max(1.0, mb));
    }

    static String[] capChoiceLabels() {
        String[] labels = new String[CAP_MB_CHOICES.length];
        for (int i = 0; i < CAP_MB_CHOICES.length; i++) {
            int mb = CAP_MB_CHOICES[i];
            String base = mb >= 1024 ? String.format(Locale.US, "%.1f GB", mb / 1024.0) : (mb + " MB");
            labels[i] = (mb == DEFAULT_CAP_MB) ? (base + " (default)") : base;
        }
        return labels;
    }
}
