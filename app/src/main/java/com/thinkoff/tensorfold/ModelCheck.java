package com.thinkoff.tensorfold;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Checks the installed model against its manifest (no network). First every file's presence and size
 * (resolving {@link SharedModelStore} redirects), which takes under a second and finds an unfinished or
 * older download; then, if those all match, each file's SHA-256 in 1 MB pieces, so it can be stopped
 * between pieces. Shared store blobs are hashed at most once across a check session and reported per model.
 */
final class ModelCheck {
    private ModelCheck() {}

    enum State { OK, MISSING, WRONG_SIZE, DAMAGED, NOT_CHECKED }

    static final class FileResult {
        final String path;
        final State state;
        final long expectedSize, actualSize;
        final boolean shared;
        final List<String> sharedWith;
        final boolean verifiedFromCache;

        FileResult(String path, State state, long expectedSize, long actualSize) {
            this(path, state, expectedSize, actualSize, false, Collections.emptyList(), false);
        }

        FileResult(String path, State state, long expectedSize, long actualSize,
                   boolean shared, List<String> sharedWith, boolean verifiedFromCache) {
            this.path = path;
            this.state = state;
            this.expectedSize = expectedSize;
            this.actualSize = actualSize;
            this.shared = shared;
            this.sharedWith = sharedWith == null
                    ? Collections.emptyList()
                    : Collections.unmodifiableList(new ArrayList<>(sharedWith));
            this.verifiedFromCache = verifiedFromCache;
        }
    }

    static final class Report {
        final List<FileResult> files;
        /** True when every file was hashed (or verified from the session's shared-blob hash cache). */
        final boolean hashed;
        final boolean stopped;
        final int verified;
        /** Number of distinct files actually hashed from disk during this report. */
        final int diskHashedCount;

        Report(List<FileResult> files, boolean hashed, boolean stopped, int verified) {
            this(files, hashed, stopped, verified, verified);
        }

        Report(List<FileResult> files, boolean hashed, boolean stopped, int verified, int diskHashedCount) {
            this.files = files;
            this.hashed = hashed;
            this.stopped = stopped;
            this.verified = verified;
            this.diskHashedCount = diskHashedCount;
        }

        int count(State s) {
            int n = 0;
            for (FileResult f : files) if (f.state == s) n++;
            return n;
        }

        int sharedCount() {
            int n = 0;
            for (FileResult f : files) if (f.shared) n++;
            return n;
        }

        long sharedBytes() {
            long sum = 0L;
            for (FileResult f : files) if (f.shared) sum += f.expectedSize;
            return sum;
        }

        List<String> sharedFilePaths() {
            List<String> out = new ArrayList<>();
            for (FileResult f : files) if (f.shared) out.add(f.path);
            return out;
        }

        boolean intact() {
            return hashed && !stopped && count(State.OK) == files.size();
        }

        /** Files to delete so the download fetches them again (damaged or of the wrong size). */
        List<String> toFetchAgain() {
            List<String> out = new ArrayList<>();
            for (FileResult f : files) if (f.state == State.DAMAGED || f.state == State.WRONG_SIZE) out.add(f.path);
            return out;
        }

        String summary() {
            StringBuilder sb = new StringBuilder();
            int n = files.size();
            if (count(State.MISSING) + count(State.WRONG_SIZE) > 0) {
                sb.append("The model is incomplete or from another version: ")
                        .append(count(State.OK) + count(State.NOT_CHECKED)).append(" of ").append(n)
                        .append(" files have the size this build expects.\n");
            } else if (stopped) {
                int bad = count(State.DAMAGED);
                sb.append("Stopped: ").append(verified).append(" of ").append(n).append(" files verified, ")
                        .append(bad == 0 ? "none damaged so far.\n" : bad + " damaged.\n");
            } else if (intact()) {
                sb.append("All ").append(n).append(" model files are intact (SHA-256 checked).\n");
            } else {
                sb.append(count(State.DAMAGED)).append(" of ").append(n).append(" files are damaged.\n");
            }
            for (FileResult f : files) {
                switch (f.state) {
                    case MISSING: sb.append("\nMissing: ").append(f.path); break;
                    case WRONG_SIZE:
                        sb.append("\nWrong size: ").append(f.path).append(" (")
                                .append(ModelDownloader.formatBytes(f.actualSize)).append(", expected ")
                                .append(ModelDownloader.formatBytes(f.expectedSize)).append(")");
                        break;
                    case DAMAGED: sb.append("\nDamaged: ").append(f.path); break;
                    default: break;
                }
            }
            int shCount = sharedCount();
            if (shCount > 0) {
                sb.append("\nShared files (").append(shCount).append(" of ").append(n)
                        .append(", ").append(ModelDownloader.formatBytes(sharedBytes())).append("):");
                for (FileResult f : files) {
                    if (!f.shared) continue;
                    sb.append("\n  • ").append(f.path);
                    if (!f.sharedWith.isEmpty()) {
                        sb.append(" (shared with ").append(String.join(", ", f.sharedWith)).append(")");
                    } else {
                        sb.append(" (shared)");
                    }
                }
            }
            return sb.toString();
        }
    }

    interface Progress {
        /** doneBytes of totalBytes hashed; file is the one being hashed (index from 1). */
        void update(long doneBytes, long totalBytes, int fileIndex, int fileCount, String file);
    }

    /** Presence and size of every file (resolving shared redirects); no reading of payloads. */
    static Report sizes(File dir, List<ModelDownloader.ManifestFile> manifest) {
        List<FileResult> out = new ArrayList<>();
        for (ModelDownloader.ManifestFile m : manifest) {
            File raw = new File(dir, m.path);
            if (SharedModelStore.isMalformedRedirect(raw)) {
                out.add(new FileResult(m.path, State.WRONG_SIZE, m.size, raw.length()));
                continue;
            }
            File resolved = SharedModelStore.resolveFile(raw);
            if (resolved == null || !resolved.isFile()) {
                out.add(new FileResult(m.path, State.MISSING, m.size, 0));
            } else if (resolved.length() != m.size) {
                out.add(new FileResult(m.path, State.WRONG_SIZE, m.size, resolved.length()));
            } else {
                out.add(new FileResult(m.path, State.NOT_CHECKED, m.size, m.size));
            }
        }
        return new Report(out, false, false, 0, 0);
    }

    /** Sizes first; when all match, every file's SHA-256. stop ends it between 1 MB pieces. */
    static Report run(File dir, List<ModelDownloader.ManifestFile> manifest, AtomicBoolean stop, Progress progress)
            throws Exception {
        return run(dir != null ? dir.getParentFile() : null, dir, manifest, null, null, null, stop, progress);
    }

    /**
     * Shared-store-aware verification:
     *  - Resolves redirect pointers transparently.
     *  - Hashes each distinct backing blob at most once across {@code verifiedBlobHashes} (so verifying
     *    multiple models or duplicate paths in one model never re-hashes a 47 GB shared base).
     *  - Records per-file shared status and which other installed models share each file.
     */
    static Report run(File extFilesDir, File dir, List<ModelDownloader.ManifestFile> manifest,
                      ModelCatalog.ModelEntry selfEntry, List<ModelCatalog.ModelEntry> allEntries,
                      Map<String, String> verifiedBlobHashes,
                      AtomicBoolean stop, Progress progress) throws Exception {
        Report pre = sizes(dir, manifest);
        if (pre.count(State.MISSING) + pre.count(State.WRONG_SIZE) > 0) return pre;

        File effExt = extFilesDir != null ? extFilesDir : (dir != null ? dir.getParentFile() : null);
        Map<String, String> hashCache = verifiedBlobHashes != null ? verifiedBlobHashes : new HashMap<>();

        long total = 0L;
        for (ModelDownloader.ManifestFile m : manifest) total += m.size;
        List<FileResult> out = new ArrayList<>();
        long done = 0L;
        byte[] buf = new byte[1024 * 1024];
        int verified = 0;
        int diskHashed = 0;

        for (int i = 0; i < manifest.size(); i++) {
            ModelDownloader.ManifestFile m = manifest.get(i);
            if (stop.get()) {
                for (int j = i; j < manifest.size(); j++) {
                    out.add(new FileResult(manifest.get(j).path, State.NOT_CHECKED, manifest.get(j).size, manifest.get(j).size));
                }
                return new Report(out, false, true, verified, diskHashed);
            }

            File raw = new File(dir, m.path);
            File resolved = SharedModelStore.resolveFile(raw);
            String sharedSha = SharedModelStore.sharedShaForFile(effExt, raw, m.sha256);
            boolean inSharedStore = sharedSha != null;
            List<String> sharedWith = (inSharedStore && allEntries != null)
                    ? SharedModelStore.otherModelsSharingFile(effExt, selfEntry, allEntries, sharedSha)
                    : Collections.emptyList();
            boolean isShared = inSharedStore && (allEntries == null || !sharedWith.isEmpty());

            String cacheKey = inSharedStore ? ("shared:" + sharedSha) : canonicalKey(resolved);
            String cachedHex = cacheKey != null ? hashCache.get(cacheKey) : null;
            if (cachedHex != null) {
                done += m.size;
                progress.update(done, total, i + 1, manifest.size(), m.path + " (shared)");
                State st = cachedHex.equals(m.sha256.toLowerCase(Locale.ROOT)) ? State.OK : State.DAMAGED;
                out.add(new FileResult(m.path, st, m.size, m.size, isShared, sharedWith, true));
                verified++;
                continue;
            }

            MessageDigest md = MessageDigest.getInstance("SHA-256");
            boolean cut = false;
            try (InputStream in = new FileInputStream(resolved)) {
                int n;
                while ((n = in.read(buf)) != -1) {
                    md.update(buf, 0, n);
                    done += n;
                    progress.update(done, total, i + 1, manifest.size(), m.path);
                    if (stop.get()) {
                        cut = true;
                        break;
                    }
                }
            }
            if (cut) {
                for (int j = i; j < manifest.size(); j++) {
                    out.add(new FileResult(manifest.get(j).path, State.NOT_CHECKED, manifest.get(j).size, manifest.get(j).size));
                }
                return new Report(out, false, true, verified, diskHashed);
            }
            String hex = hex(md.digest());
            if (cacheKey != null) hashCache.put(cacheKey, hex);
            diskHashed++;
            out.add(new FileResult(m.path, hex.equals(m.sha256.toLowerCase(Locale.ROOT)) ? State.OK : State.DAMAGED,
                    m.size, m.size, isShared, sharedWith, false));
            verified++;
        }
        return new Report(out, true, false, verified, diskHashed);
    }

    /**
     * Deletes damaged/wrong-size files so a subsequent download fetches clean copies.
     * If a damaged file points into the shared store, deletes both the model pointer/link and
     * the damaged shared blob so the next download does not reuse corrupt bytes.
     */
    static int deleteDamagedFiles(File extFilesDir, File dir, List<String> paths) {
        if (dir == null || paths == null) return 0;
        int gone = 0;
        for (String path : paths) {
            File raw = new File(dir, path);
            File resolved = SharedModelStore.resolveFile(raw);
            String sharedSha = SharedModelStore.sharedShaForFile(extFilesDir, raw, null);
            boolean deletedAny = false;
            if (sharedSha != null) {
                try {
                    File blob = SharedModelStore.blobFile(extFilesDir, sharedSha);
                    if (blob.isFile() && blob.delete()) deletedAny = true;
                } catch (IOException ignored) {}
            } else if (resolved != null && !resolved.equals(raw) && resolved.isFile()) {
                if (resolved.delete()) deletedAny = true;
            }
            if (raw.exists() && raw.delete()) deletedAny = true;
            if (deletedAny) gone++;
        }
        return gone;
    }

    private static String canonicalKey(File f) {
        if (f == null) return null;
        try {
            return f.getCanonicalPath();
        } catch (IOException e) {
            return f.getAbsolutePath();
        }
    }

    static String hex(byte[] d) {
        StringBuilder sb = new StringBuilder(d.length * 2);
        for (byte b : d) {
            sb.append(Character.forDigit((b >> 4) & 0xF, 16)).append(Character.forDigit(b & 0xF, 16));
        }
        return sb.toString();
    }
}
