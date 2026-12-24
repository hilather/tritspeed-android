package com.thinkoff.tensorfold;

import java.io.BufferedInputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Content-addressed shared model file store at {@code <extFilesDir>/shared/sha256/<first2>/<sha256>}.
 *
 * <p>Model folders keep their normal relative paths (e.g. {@code Qwen4-35B-A3B-OnePlane/model-00001-of-00011.safetensors}),
 * pointing at the single shared copy via:
 * <ol>
 *   <li>A POSIX hard link when the filesystem supports {@link Files#createLink} (typical Linux/ext4/f2fs).</li>
 *   <li>A small, self-describing UTF-8 redirect file ({@code TF_SHARED_REF_V1}) resolved by both the Java app
 *       and the native Zig engine when hard links are disallowed (e.g. Android FUSE / sdcardfs external storage).</li>
 * </ol>
 *
 * <p>Reference counting is derived directly from installed model manifests and live model folder links/redirects,
 * never from a separate counter file that could drift.
 */
final class SharedModelStore {
    private SharedModelStore() {}

    static final String SHARED_DIR = "shared";
    static final String SHA256_DIR = "sha256";
    static final String REDIRECT_MAGIC = "TF_SHARED_REF_V1";
    static final int MAX_REDIRECT_BYTES = 512;
    private static final int MAX_REL_DEPTH = 8;

    enum LinkMode {
        /** Try hard link first; fall back cleanly to redirect pointer on any FS error. */
        AUTO,
        /** Always write a redirect pointer file (used for testing Android FUSE fallback on host JVM). */
        REDIRECT_ONLY
    }

    /** Global link mode override (default AUTO; tests may switch to REDIRECT_ONLY). */
    private static volatile LinkMode defaultLinkMode = LinkMode.AUTO;

    static LinkMode defaultLinkMode() {
        return defaultLinkMode;
    }

    static void setDefaultLinkMode(LinkMode mode) {
        defaultLinkMode = mode == null ? LinkMode.AUTO : mode;
    }

    static final class RedirectRef {
        final String sha256;
        final long size;
        final String targetRel;
        final File targetFile;

        RedirectRef(String sha256, long size, String targetRel, File targetFile) {
            this.sha256 = sha256;
            this.size = size;
            this.targetRel = targetRel;
            this.targetFile = targetFile;
        }
    }

    enum ReuseOutcome {
        REUSED_SHARED,
        PROMOTED_SIBLING,
        NOT_FOUND,
        CANCELLED
    }

    interface HashProgress {
        void onBytesHashed(long bytesDelta);
    }

    static final class DedupeResult {
        final int filesDeduped;
        final long bytesSaved;
        final int blobsPruned;
        final long bytesPruned;

        DedupeResult(int filesDeduped, long bytesSaved, int blobsPruned, long bytesPruned) {
            this.filesDeduped = filesDeduped;
            this.bytesSaved = bytesSaved;
            this.blobsPruned = blobsPruned;
            this.bytesPruned = bytesPruned;
        }
    }

    static final class ModelDiskUsage {
        final String modelId;
        final String shortName;
        /** Bytes on disk used exclusively by this model (private files + refcount-1 shared blobs). */
        final long uniqueOnDiskBytes;
        /** Bytes in shared blobs also used by at least one other installed model. */
        final long sharedBytes;
        /** Full logical size of this model if it stood alone (uniqueOnDiskBytes + sharedBytes). */
        final long logicalBytes;
        /** Other installed model shortNames -> bytes shared with that model. */
        final Map<String, Long> sharedWithBytes;

        ModelDiskUsage(String modelId, String shortName, long uniqueOnDiskBytes, long sharedBytes,
                       Map<String, Long> sharedWithBytes) {
            this.modelId = modelId;
            this.shortName = shortName;
            this.uniqueOnDiskBytes = uniqueOnDiskBytes;
            this.sharedBytes = sharedBytes;
            this.logicalBytes = uniqueOnDiskBytes + sharedBytes;
            this.sharedWithBytes = Collections.unmodifiableMap(new LinkedHashMap<>(sharedWithBytes));
        }

        /** Formats e.g. "Shared with Twinplane: 46.92 GB" or "" if nothing is shared with other models. */
        String formatSharedLine() {
            if (sharedBytes <= 0L || sharedWithBytes.isEmpty()) return "";
            StringBuilder names = new StringBuilder();
            for (String other : sharedWithBytes.keySet()) {
                if (names.length() > 0) names.append(", ");
                names.append(other);
            }
            return "Shared with " + names + ": " + ModelDownloader.formatBytes(sharedBytes);
        }
    }

    static final class StorageSummary {
        final Map<String, ModelDiskUsage> byModelId;
        final long totalRealOnDiskBytes;
        final long totalLogicalBytes;
        final long totalSavedBytes;

        StorageSummary(Map<String, ModelDiskUsage> byModelId, long totalRealOnDiskBytes, long totalLogicalBytes) {
            this.byModelId = Collections.unmodifiableMap(byModelId);
            this.totalRealOnDiskBytes = totalRealOnDiskBytes;
            this.totalLogicalBytes = totalLogicalBytes;
            this.totalSavedBytes = Math.max(0L, totalLogicalBytes - totalRealOnDiskBytes);
        }

        ModelDiskUsage forModel(String modelId) {
            return byModelId.get(modelId);
        }
    }

    // ---------- Path and hash helpers ----------

    static boolean isValidSha256(String sha) {
        if (sha == null || sha.length() != 64) return false;
        for (int i = 0; i < 64; i++) {
            char c = sha.charAt(i);
            boolean ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
            if (!ok) return false;
        }
        return true;
    }

    static String normalizeSha256(String sha) {
        if (sha == null) return "";
        String s = sha.trim().toLowerCase(Locale.US);
        return isValidSha256(s) ? s : "";
    }

    static File sharedRoot(File extFilesDir) {
        if (extFilesDir == null) return null;
        return new File(new File(extFilesDir, SHARED_DIR), SHA256_DIR);
    }

    static File blobFile(File extFilesDir, String rawSha256) throws IOException {
        if (extFilesDir == null) throw new IOException("External storage unavailable");
        String sha = normalizeSha256(rawSha256);
        if (sha.isEmpty()) throw new IOException("Invalid sha256: " + rawSha256);
        return new File(new File(sharedRoot(extFilesDir), sha.substring(0, 2)), sha);
    }

    static boolean isReservedSharedFolder(String folderName) {
        return SHARED_DIR.equals(folderName);
    }

    /** Runtime probe: returns true iff the filesystem hosting {@code extFilesDir} permits hard links. */
    static boolean supportsHardLinks(File extFilesDir) {
        if (extFilesDir == null) return false;
        File dir = new File(extFilesDir, SHARED_DIR);
        if (!dir.exists() && !dir.mkdirs()) return false;
        long salt = System.nanoTime();
        File src = new File(dir, ".link_probe_src_" + salt + ".tmp");
        File dst = new File(dir, ".link_probe_dst_" + salt + ".tmp");
        try {
            try (FileOutputStream out = new FileOutputStream(src)) {
                out.write('p');
            }
            Files.createLink(dst.toPath(), src.toPath());
            return dst.isFile() && Files.isSameFile(src.toPath(), dst.toPath());
        } catch (Throwable ignored) {
            return false;
        } finally {
            if (dst.exists()) dst.delete();
            if (src.exists()) src.delete();
        }
    }

    // ---------- Redirect read / write / resolution ----------

    /**
     * Parses a redirect pointer file if {@code file} is a valid {@code TF_SHARED_REF_V1} redirect.
     * Fast-paths out immediately (without reading any bytes) for any file larger than 512 bytes.
     */
    static RedirectRef readRedirect(File file) {
        if (file == null || !file.isFile()) return null;
        long len = file.length();
        if (len < REDIRECT_MAGIC.length() + 1L || len > MAX_REDIRECT_BYTES) return null;
        try {
            byte[] raw = Files.readAllBytes(file.toPath());
            String text = new String(raw, StandardCharsets.UTF_8);
            if (!text.startsWith(REDIRECT_MAGIC + "\n")) return null;
            return parseRedirectContent(file, text);
        } catch (IOException ignored) {
            return null;
        }
    }

    /** True if {@code file} begins with {@code TF_SHARED_REF_V1} magic but fails strict validation. */
    static boolean isMalformedRedirect(File file) {
        if (file == null || !file.isFile()) return false;
        long len = file.length();
        if (len < REDIRECT_MAGIC.length() || len > MAX_REDIRECT_BYTES) return false;
        try {
            byte[] raw = Files.readAllBytes(file.toPath());
            String text = new String(raw, StandardCharsets.UTF_8);
            if (!text.startsWith(REDIRECT_MAGIC)) return false;
            return parseRedirectContent(file, text) == null;
        } catch (IOException ignored) {
            return false;
        }
    }

    static RedirectRef parseRedirectContent(File refFile, String text) {
        if (refFile == null || text == null || !text.startsWith(REDIRECT_MAGIC + "\n")) return null;
        String sha = null;
        long size = -1L;
        String target = null;
        String[] lines = text.split("\n");
        for (int i = 1; i < lines.length; i++) {
            String ln = lines[i].endsWith("\r") ? lines[i].substring(0, lines[i].length() - 1) : lines[i];
            if (ln.isEmpty()) continue;
            if (ln.startsWith("sha256=")) sha = ln.substring("sha256=".length());
            else if (ln.startsWith("size=")) {
                try {
                    size = Long.parseLong(ln.substring("size=".length()));
                } catch (NumberFormatException e) {
                    return null;
                }
            } else if (ln.startsWith("target=")) {
                target = ln.substring("target=".length());
            } else {
                return null;
            }
        }
        if (sha == null || !isValidSha256(sha) || size <= 0L || target == null) return null;
        if (!isValidRedirectTarget(target, sha)) return null;
        File resolved = resolveRelativeTarget(refFile, target);
        if (resolved == null) return null;
        return new RedirectRef(sha, size, target, resolved);
    }

    private static boolean isValidRedirectTarget(String target, String sha256) {
        if (target == null || target.isEmpty() || target.startsWith("/") || target.contains("\\")) return false;
        String rest = target;
        int ups = 0;
        while (rest.startsWith("../")) {
            ups++;
            if (ups > MAX_REL_DEPTH) return false;
            rest = rest.substring(3);
        }
        if (ups < 1) return false;
        String expectedSuffix = SHARED_DIR + "/" + SHA256_DIR + "/" + sha256.substring(0, 2) + "/" + sha256;
        return expectedSuffix.equals(rest);
    }

    private static File resolveRelativeTarget(File refFile, String target) {
        File dir = refFile.getParentFile();
        if (dir == null) return null;
        String rest = target;
        while (rest.startsWith("../")) {
            dir = dir.getParentFile();
            if (dir == null) return null;
            rest = rest.substring(3);
        }
        return new File(dir, rest);
    }

    /**
     * Resolves {@code file} through a {@code TF_SHARED_REF_V1} redirect if present; otherwise returns {@code file}.
     * Never follows chained redirects (blobs in the shared store are always regular payload files).
     */
    static File resolveFile(File file) {
        if (file == null) return null;
        RedirectRef ref = readRedirect(file);
        return ref != null ? ref.targetFile : file;
    }

    /** Returns true if {@code file} resolves to an existing regular file (non-malformed redirect). */
    static boolean isPresent(File file) {
        if (file == null || isMalformedRedirect(file)) return false;
        File resolved = resolveFile(file);
        return resolved != null && resolved.isFile();
    }

    /** Returns the resolved payload size in bytes, or -1 if missing / malformed redirect. */
    static long resolvedLength(File file) {
        if (file == null || isMalformedRedirect(file)) return -1L;
        File resolved = resolveFile(file);
        if (resolved == null || !resolved.isFile()) return -1L;
        return resolved.length();
    }

    /**
     * Computes the relative path from {@code modelFile}'s parent directory to
     * {@code <extFilesDir>/shared/sha256/<first2>/<sha256>}.
     */
    static String computeRelativeTarget(File extFilesDir, File modelFile, String sha256) throws IOException {
        String normSha = normalizeSha256(sha256);
        if (normSha.isEmpty()) throw new IOException("Invalid sha256: " + sha256);
        Path root = extFilesDir.getCanonicalFile().toPath();
        File parentFile = modelFile.getParentFile();
        if (parentFile == null) throw new IOException("Model file has no parent: " + modelFile);
        Path parent = parentFile.getCanonicalFile().toPath();
        if (!parent.startsWith(root) || parent.equals(root)) {
            throw new IOException("Model file is not inside a model folder under " + extFilesDir);
        }
        Path rel = root.relativize(parent);
        int depth = rel.getNameCount();
        if (depth < 1 || depth > MAX_REL_DEPTH) {
            throw new IOException("Unsupported model file nesting depth: " + depth);
        }
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < depth; i++) sb.append("../");
        sb.append(SHARED_DIR).append('/').append(SHA256_DIR).append('/')
                .append(normSha, 0, 2).append('/').append(normSha);
        return sb.toString();
    }

    /**
     * Points {@code modelFile} at the shared blob for {@code sha256}.
     * Attempts a hard link first when {@code mode == AUTO}; falls back cleanly to an atomic
     * {@code TF_SHARED_REF_V1} redirect file when hard links are unsupported or {@code mode == REDIRECT_ONLY}.
     * Returns {@code true} if a hard link was created, {@code false} if a redirect file was written.
     */
    static boolean linkOrRedirect(File extFilesDir, File modelFile, String rawSha256,
                                  long expectedSize, LinkMode mode) throws IOException {
        String sha = normalizeSha256(rawSha256);
        if (sha.isEmpty()) throw new IOException("Invalid sha256: " + rawSha256);
        File blob = blobFile(extFilesDir, sha);
        if (!blob.isFile()) {
            throw new IOException("Shared blob missing for " + sha);
        }
        long size = expectedSize > 0L ? expectedSize : blob.length();
        File parent = modelFile.getParentFile();
        if (parent != null && !parent.exists() && !parent.mkdirs()) {
            throw new IOException("Could not create folder: " + parent.getAbsolutePath());
        }

        LinkMode effMode = mode == null ? defaultLinkMode : mode;
        if (effMode == LinkMode.AUTO) {
            // If already hard-linked to the exact blob, nothing to do.
            try {
                if (modelFile.isFile() && Files.isSameFile(modelFile.toPath(), blob.toPath())) {
                    return true;
                }
            } catch (IOException ignored) {}

            File tmpLink = new File(parent, "." + modelFile.getName() + ".link.tmp");
            if (tmpLink.exists()) tmpLink.delete();
            try {
                Files.createLink(tmpLink.toPath(), blob.toPath());
                if (modelFile.exists() && !tmpLink.renameTo(modelFile)) {
                    // Some filesystems disallow rename over existing destination; delete then rename.
                    if (!modelFile.delete() || !tmpLink.renameTo(modelFile)) {
                        tmpLink.delete();
                        throw new IOException("Could not move hard link into place: " + modelFile.getName());
                    }
                } else if (!modelFile.exists() && !tmpLink.renameTo(modelFile)) {
                    tmpLink.delete();
                    throw new IOException("Could not rename hard link into place: " + modelFile.getName());
                }
                return true;
            } catch (UnsupportedOperationException | IOException | SecurityException ignored) {
                if (tmpLink.exists()) tmpLink.delete();
                // Clean fallback to redirect file (expected on Android FUSE / sdcardfs external storage).
            }
        }

        String relTarget = computeRelativeTarget(extFilesDir, modelFile, sha);
        String body = REDIRECT_MAGIC + "\n"
                + "sha256=" + sha + "\n"
                + "size=" + size + "\n"
                + "target=" + relTarget + "\n";
        writeAtomically(modelFile, body.getBytes(StandardCharsets.UTF_8));
        return false;
    }

    private static void writeAtomically(File dst, byte[] bytes) throws IOException {
        File parent = dst.getParentFile();
        if (parent != null && !parent.exists() && !parent.mkdirs()) {
            throw new IOException("Could not create folder: " + parent.getAbsolutePath());
        }
        File tmp = new File(parent, "." + dst.getName() + ".ref.tmp");
        try (FileOutputStream out = new FileOutputStream(tmp)) {
            out.write(bytes);
            out.getFD().sync();
        }
        if (dst.exists() && !tmp.renameTo(dst)) {
            if (!dst.delete() || !tmp.renameTo(dst)) {
                tmp.delete();
                throw new IOException("Could not finalize redirect file: " + dst.getName());
            }
        } else if (!dst.exists() && !tmp.renameTo(dst)) {
            tmp.delete();
            throw new IOException("Could not rename redirect file: " + dst.getName());
        }
    }

    // ---------- Hashing & blob verification ----------

    static String sha256File(File file, AtomicBoolean cancelled, HashProgress progress) throws IOException {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] buf = new byte[1024 * 1024];
            try (InputStream in = new BufferedInputStream(new FileInputStream(file), 256 * 1024)) {
                int n;
                while ((n = in.read(buf)) != -1) {
                    if (cancelled != null && cancelled.get()) return null;
                    md.update(buf, 0, n);
                    if (progress != null) progress.onBytesHashed(n);
                }
            }
            return ModelCheck.hex(md.digest());
        } catch (IOException ioe) {
            throw ioe;
        } catch (Exception e) {
            throw new IOException("SHA-256 failed: " + e.getMessage(), e);
        }
    }

    /**
     * Checks whether {@code <extFilesDir>/shared/sha256/<first2>/<sha256>} exists at {@code expectedSize}
     * and passes full SHA-256 verification. Deletes a corrupted blob if its hash mismatches.
     * Returns {@code null} if cancelled.
     */
    static Boolean verifySharedBlob(File extFilesDir, String rawSha256, long expectedSize,
                                    AtomicBoolean cancelled, HashProgress progress) throws IOException {
        String sha = normalizeSha256(rawSha256);
        if (sha.isEmpty()) return Boolean.FALSE;
        File blob = blobFile(extFilesDir, sha);
        if (!blob.isFile()) return Boolean.FALSE;
        if (expectedSize > 0L && blob.length() != expectedSize) {
            blob.delete();
            return Boolean.FALSE;
        }
        String actual = sha256File(blob, cancelled, progress);
        if (actual == null) return null; // cancelled
        if (!sha.equals(actual)) {
            blob.delete();
            return Boolean.FALSE;
        }
        return Boolean.TRUE;
    }

    /**
     * Moves a freshly verified file {@code verifiedTempFile} into the shared store and links/redirects
     * {@code modelTargetFile} to it.
     */
    static boolean storeVerifiedFile(File extFilesDir, File verifiedTempFile, String rawSha256,
                                     long expectedSize, File modelTargetFile, LinkMode mode) throws IOException {
        String sha = normalizeSha256(rawSha256);
        if (sha.isEmpty()) throw new IOException("Invalid sha256: " + rawSha256);
        File blob = blobFile(extFilesDir, sha);
        File blobParent = blob.getParentFile();
        if (blobParent != null && !blobParent.exists() && !blobParent.mkdirs()) {
            throw new IOException("Could not create shared store folder: " + blobParent.getAbsolutePath());
        }
        long size = expectedSize > 0L ? expectedSize : verifiedTempFile.length();
        boolean placedBlob = false;
        if (blob.isFile() && blob.length() == size) {
            // Blob already exists at expected size; remove redundant temp file after verifying it isn't the same file.
            try {
                if (!Files.isSameFile(verifiedTempFile.toPath(), blob.toPath())) {
                    verifiedTempFile.delete();
                }
                placedBlob = true;
            } catch (IOException ignored) {}
        }
        if (!placedBlob) {
            if (blob.exists()) blob.delete();
            if (!verifiedTempFile.renameTo(blob)) {
                copyAtomically(verifiedTempFile, blob);
                verifiedTempFile.delete();
            }
        }
        return linkOrRedirect(extFilesDir, modelTargetFile, sha, size, mode);
    }

    private static void copyAtomically(File src, File dst) throws IOException {
        File tmp = new File(dst.getParentFile(), "." + dst.getName() + ".copy.tmp");
        byte[] buf = new byte[256 * 1024];
        try (InputStream in = new FileInputStream(src);
             FileOutputStream out = new FileOutputStream(tmp)) {
            int n;
            while ((n = in.read(buf)) != -1) out.write(buf, 0, n);
            out.getFD().sync();
        }
        if (dst.exists()) dst.delete();
        if (!tmp.renameTo(dst)) {
            tmp.delete();
            throw new IOException("Could not copy file into shared store: " + dst.getName());
        }
    }

    /**
     * Atomically promotes an existing verified file {@code existingFile} from a model folder into the shared
     * store (using same-filesystem rename, so zero extra disk space is needed) and replaces {@code existingFile}
     * with a hard link or redirect. Rolls back cleanly if linking/redirecting fails.
     */
    static void promoteExistingToShared(File extFilesDir, File existingFile, String rawSha256,
                                        long expectedSize, LinkMode mode) throws IOException {
        String sha = normalizeSha256(rawSha256);
        if (sha.isEmpty()) throw new IOException("Invalid sha256: " + rawSha256);
        File blob = blobFile(extFilesDir, sha);
        File blobParent = blob.getParentFile();
        if (blobParent != null && !blobParent.exists() && !blobParent.mkdirs()) {
            throw new IOException("Could not create shared store folder: " + blobParent.getAbsolutePath());
        }
        long size = expectedSize > 0L ? expectedSize : existingFile.length();
        // If existingFile is already pointing at blob (redirect or same inode), nothing to move.
        RedirectRef existingRef = readRedirect(existingFile);
        if (existingRef != null && sha.equals(existingRef.sha256) && blob.isFile()) {
            return;
        }
        try {
            if (blob.isFile() && Files.isSameFile(existingFile.toPath(), blob.toPath())) {
                return;
            }
        } catch (IOException ignored) {}

        if (blob.isFile() && blob.length() == size) {
            // Verified shared blob already present: just replace existingFile with link/redirect.
            linkOrRedirect(extFilesDir, existingFile, sha, size, mode);
            return;
        }

        if (blob.exists()) blob.delete();
        if (!existingFile.renameTo(blob)) {
            copyAtomically(existingFile, blob);
            try {
                linkOrRedirect(extFilesDir, existingFile, sha, size, mode);
            } catch (IOException e) {
                throw e;
            }
            return;
        }
        try {
            linkOrRedirect(extFilesDir, existingFile, sha, size, mode);
        } catch (IOException e) {
            // Roll back so the sibling model folder is never left missing its file.
            if (!existingFile.exists() && blob.isFile()) {
                blob.renameTo(existingFile);
            }
            throw e;
        }
    }

    // ---------- Download reuse ----------

    /**
     * Before downloading {@code mf}, checks if a SHA-256-verified copy already exists in the shared store
     * or in another installed model folder under {@code extFilesDir}. If found, reuses/promotes it into
     * the shared store and points {@code destDir/mf.path} at it.
     */
    static ReuseOutcome tryReuseForDownload(File extFilesDir, File destDir, ModelDownloader.ManifestFile mf,
                                            LinkMode mode, AtomicBoolean cancelled,
                                            HashProgress progress) throws IOException {
        if (extFilesDir == null || destDir == null || mf == null) return ReuseOutcome.NOT_FOUND;
        String sha = normalizeSha256(mf.sha256);
        if (sha.isEmpty()) return ReuseOutcome.NOT_FOUND;

        File target = new File(destDir, mf.path);
        // 1. Check shared store first (verified by SHA-256).
        Boolean sharedOk = verifySharedBlob(extFilesDir, sha, mf.size, cancelled, progress);
        if (sharedOk == null) return ReuseOutcome.CANCELLED;
        if (sharedOk) {
            linkOrRedirect(extFilesDir, target, sha, mf.size, mode);
            return ReuseOutcome.REUSED_SHARED;
        }

        // 2. Check sibling model folders for an exact-size candidate, then verify SHA-256 (never trust size alone).
        File canonDest = destDir.getCanonicalFile();
        List<File> siblingDirs = listModelFolders(extFilesDir, canonDest);
        for (File sibDir : siblingDirs) {
            if (cancelled != null && cancelled.get()) return ReuseOutcome.CANCELLED;
            List<File> candidates = findSizeCandidates(sibDir, mf.path, mf.size);
            for (File cand : candidates) {
                if (cancelled != null && cancelled.get()) return ReuseOutcome.CANCELLED;
                File resolved = resolveFile(cand);
                if (resolved == null || !resolved.isFile() || resolved.length() != mf.size) continue;
                String actualSha = sha256File(resolved, cancelled, progress);
                if (actualSha == null) return ReuseOutcome.CANCELLED;
                if (!sha.equals(actualSha)) continue; // Hash mismatch -> never dedupe!

                // Verified match! Promote sibling file into shared store (zero extra disk space) and point both models at it.
                promoteExistingToShared(extFilesDir, cand, sha, mf.size, mode);
                linkOrRedirect(extFilesDir, target, sha, mf.size, mode);
                return ReuseOutcome.PROMOTED_SIBLING;
            }
        }
        return ReuseOutcome.NOT_FOUND;
    }

    /**
     * Estimates how many bytes of {@code files} are likely already satisfied by the shared store or
     * exact-path sibling files (used to avoid false "Not enough storage" refusals when installing a second model).
     * Never used to skip verification — actual reuse always verifies SHA-256.
     */
    static long estimateReusableBytes(File extFilesDir, File destDir, List<ModelDownloader.ManifestFile> files) {
        if (extFilesDir == null || destDir == null || files == null || files.isEmpty()) return 0L;
        File canonDest;
        try {
            canonDest = destDir.getCanonicalFile();
        } catch (IOException e) {
            canonDest = destDir;
        }
        List<File> siblingDirs = listModelFolders(extFilesDir, canonDest);
        long reusable = 0L;
        for (ModelDownloader.ManifestFile mf : files) {
            File target = new File(destDir, mf.path);
            if (resolvedLength(target) == mf.size) continue; // already counted in currentDownloadedBytes()
            String sha = normalizeSha256(mf.sha256);
            if (sha.isEmpty()) continue;
            try {
                File blob = blobFile(extFilesDir, sha);
                if (blob.isFile() && blob.length() == mf.size) {
                    reusable += mf.size;
                    continue;
                }
            } catch (IOException ignored) {}
            for (File sibDir : siblingDirs) {
                File cand = new File(sibDir, mf.path);
                if (resolvedLength(cand) == mf.size) {
                    reusable += mf.size;
                    break;
                }
            }
        }
        return reusable;
    }

    // ---------- Import & Rescan deduplication ----------

    /**
     * Deduplicates a single file (whose SHA-256 has already been computed from its real bytes) against
     * the shared store and sibling model folders. Never trusts size alone: every candidate in the shared
     * store or sibling folder is SHA-256 verified before deduplicating.
     *
     * @return bytes saved (> 0 if deduplicated, 0 if kept as a private file).
     */
    static long dedupeVerifiedFile(File extFilesDir, File file, String relPath, String verifiedSha256,
                                   long fileSize, LinkMode mode, AtomicBoolean cancelled) throws IOException {
        if (extFilesDir == null || file == null || !file.isFile() || fileSize <= 0L) return 0L;
        String sha = normalizeSha256(verifiedSha256);
        if (sha.isEmpty()) return 0L;

        // 1. Match against existing shared store blob (verified by SHA-256).
        Boolean sharedOk = verifySharedBlob(extFilesDir, sha, fileSize, cancelled, null);
        if (Boolean.TRUE.equals(sharedOk)) {
            linkOrRedirect(extFilesDir, file, sha, fileSize, mode);
            return fileSize;
        }
        if (sharedOk == null) return 0L;

        // 2. Match against sibling model folders by exact size + full SHA-256 verification.
        File modelRoot = topModelFolderFor(extFilesDir, file);
        List<File> siblingDirs = listModelFolders(extFilesDir, modelRoot);
        for (File sibDir : siblingDirs) {
            if (cancelled != null && cancelled.get()) return 0L;
            List<File> candidates = findSizeCandidates(sibDir, relPath, fileSize);
            for (File cand : candidates) {
                if (cancelled != null && cancelled.get()) return 0L;
                File resolved = resolveFile(cand);
                if (resolved == null || !resolved.isFile() || resolved.length() != fileSize) continue;
                String sibSha = sha256File(resolved, cancelled, null);
                if (sibSha == null) return 0L;
                if (!sha.equals(sibSha)) continue; // Hash mismatch -> never dedupe!

                promoteExistingToShared(extFilesDir, cand, sha, fileSize, mode);
                linkOrRedirect(extFilesDir, file, sha, fileSize, mode);
                return fileSize;
            }
        }
        return 0L;
    }

    /**
     * Deduplicates all regular files in an imported/staged model directory against the shared store and
     * sibling model folders, verifying SHA-256 of every candidate file (never trusting size alone).
     */
    static DedupeResult dedupeModelDirectory(File extFilesDir, File modelDir, LinkMode mode,
                                             AtomicBoolean cancelled) throws IOException {
        if (extFilesDir == null || modelDir == null || !modelDir.isDirectory()) {
            return new DedupeResult(0, 0L, 0, 0L);
        }
        int deduped = 0;
        long saved = 0L;
        List<File> files = collectModelFiles(modelDir);
        for (File f : files) {
            if (cancelled != null && cancelled.get()) break;
            if (readRedirect(f) != null) continue;
            long len = f.length();
            if (len <= 0L) continue;
            String rel = relativePathUnder(modelDir, f);
            // Quick pre-filter: only hash if a shared blob OR a sibling file has the exact same size.
            if (!hasAnySizeMatch(extFilesDir, modelDir, f, rel, len)) continue;
            String sha = sha256File(f, cancelled, null);
            if (sha == null) break;
            long s = dedupeVerifiedFile(extFilesDir, f, rel, sha, len, mode, cancelled);
            if (s > 0L) {
                deduped++;
                saved += s;
            }
        }
        return new DedupeResult(deduped, saved, 0, 0L);
    }

    /**
     * Rescan disk across all installed model folders under {@code extFilesDir}:
     *  - If only one model folder exists and no shared store exists, leaves it completely untouched (migration rule).
     *  - Otherwise finds files matching existing shared blobs or files in other model folders by size,
     *    verifies full SHA-256 (never trusting size alone), and dedupes identical copies into the shared store.
     *  - Prunes any orphaned shared blobs not referenced by any remaining installed model.
     */
    static DedupeResult rescanAndDedupe(File extFilesDir, List<ModelCatalog.ModelEntry> catalogEntries,
                                        LinkMode mode, AtomicBoolean cancelled) throws IOException {
        if (extFilesDir == null || !extFilesDir.isDirectory()) {
            return new DedupeResult(0, 0L, 0, 0L);
        }
        List<File> modelDirs = listModelFolders(extFilesDir, null);
        Map<String, File> sharedBlobs = indexSharedBlobs(extFilesDir);

        // Migration invariant: an existing single-model install with no shared store stays untouched.
        if (modelDirs.size() <= 1 && sharedBlobs.isEmpty()) {
            return new DedupeResult(0, 0L, 0, 0L);
        }

        // Index all non-redirect files by size across all model folders.
        Map<Long, List<FileWithRoot>> bySize = new HashMap<>();
        for (File dir : modelDirs) {
            for (File f : collectModelFiles(dir)) {
                if (readRedirect(f) != null) continue;
                long len = f.length();
                if (len <= 0L) continue;
                bySize.computeIfAbsent(len, k -> new ArrayList<>()).add(new FileWithRoot(dir, f));
            }
        }

        // Map shared blob sizes for quick lookup.
        Map<Long, List<Map.Entry<String, File>>> sharedBySize = new HashMap<>();
        for (Map.Entry<String, File> e : sharedBlobs.entrySet()) {
            long len = e.getValue().length();
            if (len > 0L) sharedBySize.computeIfAbsent(len, k -> new ArrayList<>()).add(e);
        }

        int deduped = 0;
        long saved = 0L;

        for (Map.Entry<Long, List<FileWithRoot>> entry : bySize.entrySet()) {
            if (cancelled != null && cancelled.get()) break;
            long size = entry.getKey();
            List<FileWithRoot> group = entry.getValue();
            boolean hasSharedCandidate = sharedBySize.containsKey(size);

            // Check whether this size appears in >= 2 distinct model folders (or matches a shared blob).
            Set<File> distinctRoots = new HashSet<>();
            for (FileWithRoot fw : group) distinctRoots.add(fw.root);
            if (distinctRoots.size() < 2 && !hasSharedCandidate) continue;

            // Group by verified SHA-256 (never trust size alone).
            Map<String, List<FileWithRoot>> bySha = new LinkedHashMap<>();
            for (FileWithRoot fw : group) {
                if (cancelled != null && cancelled.get()) break;
                if (!fw.file.isFile() || readRedirect(fw.file) != null) continue;
                String sha = sha256File(fw.file, cancelled, null);
                if (sha == null) break;
                bySha.computeIfAbsent(sha, k -> new ArrayList<>()).add(fw);
            }
            if (cancelled != null && cancelled.get()) break;

            for (Map.Entry<String, List<FileWithRoot>> se : bySha.entrySet()) {
                String sha = se.getKey();
                List<FileWithRoot> matches = se.getValue();
                File existingBlob = sharedBlobs.get(sha);

                boolean blobValid = false;
                if (existingBlob != null && existingBlob.isFile()) {
                    Boolean ok = verifySharedBlob(extFilesDir, sha, size, cancelled, null);
                    if (ok == null) break;
                    blobValid = ok;
                    if (!blobValid) sharedBlobs.remove(sha);
                }

                // Count distinct model folders with this exact verified SHA-256.
                Set<File> shaRoots = new HashSet<>();
                for (FileWithRoot fw : matches) shaRoots.add(fw.root);

                if (blobValid) {
                    for (FileWithRoot fw : matches) {
                        if (isSameFileQuietly(fw.file, existingBlob)) continue;
                        linkOrRedirect(extFilesDir, fw.file, sha, size, mode);
                        deduped++;
                        saved += size;
                    }
                } else if (shaRoots.size() >= 2) {
                    // Promote the first copy into the shared store (zero extra disk space),
                    // then point all other matching copies at it!
                    FileWithRoot first = matches.get(0);
                    promoteExistingToShared(extFilesDir, first.file, sha, size, mode);
                    File newBlob = blobFile(extFilesDir, sha);
                    sharedBlobs.put(sha, newBlob);
                    for (int i = 1; i < matches.size(); i++) {
                        FileWithRoot other = matches.get(i);
                        if (isSameFileQuietly(other.file, newBlob)) continue;
                        linkOrRedirect(extFilesDir, other.file, sha, size, mode);
                        deduped++;
                        saved += size;
                    }
                }
            }
        }

        long[] pruned = pruneUnreferencedBlobs(extFilesDir, catalogEntries);
        return new DedupeResult(deduped, saved, (int) pruned[0], pruned[1]);
    }

    // ---------- Reference-counted garbage collection (derived from installed manifests + live folders) ----------

    /**
     * Computes the set of SHA-256 hashes still referenced by any remaining installed/present model:
     *  1. Every {@code mf.sha256} in the manifest of any {@link ModelCatalog.ModelEntry} whose folder
     *     exists on disk under {@code extFilesDir}.
     *  2. Every shared blob actively referenced via redirect file or hard link from any remaining
     *     non-shared folder under {@code extFilesDir} (protects adb-pushed / unmanifested models).
     */
    static Set<String> referencedHashes(File extFilesDir, List<ModelCatalog.ModelEntry> catalogEntries) {
        Set<String> refs = new HashSet<>();
        if (extFilesDir == null || !extFilesDir.isDirectory()) return refs;

        // 1. Reference count directly from installed/present models' manifests.
        if (catalogEntries != null) {
            for (ModelCatalog.ModelEntry entry : catalogEntries) {
                if (entry == null) continue;
                File dir = ModelCatalog.modelDir(extFilesDir, entry);
                if (dir == null || !dir.isDirectory()) continue;
                for (ModelDownloader.ManifestFile mf : entry.files) {
                    String sha = normalizeSha256(mf.sha256);
                    if (!sha.isEmpty()) refs.add(sha);
                }
            }
        }

        // 2. Also include any live redirect or hard link inside remaining model folders on disk.
        Map<String, File> sharedBlobs = indexSharedBlobs(extFilesDir);
        if (sharedBlobs.isEmpty()) return refs;
        Map<Long, List<Map.Entry<String, File>>> blobsBySize = new HashMap<>();
        for (Map.Entry<String, File> e : sharedBlobs.entrySet()) {
            blobsBySize.computeIfAbsent(e.getValue().length(), k -> new ArrayList<>()).add(e);
        }

        for (File dir : listModelFolders(extFilesDir, null)) {
            for (File f : collectModelFiles(dir)) {
                RedirectRef rr = readRedirect(f);
                if (rr != null) {
                    refs.add(rr.sha256);
                    continue;
                }
                List<Map.Entry<String, File>> sameSize = blobsBySize.get(f.length());
                if (sameSize != null) {
                    for (Map.Entry<String, File> b : sameSize) {
                        if (isSameFileQuietly(f, b.getValue())) {
                            refs.add(b.getKey());
                            break;
                        }
                    }
                }
            }
        }
        return refs;
    }

    /**
     * Deletes every blob in {@code <extFilesDir>/shared/sha256/} that is no longer referenced by any
     * remaining installed model's manifest or live folder. Returns {@code [blobsDeleted, bytesFreed]}.
     */
    static long[] pruneUnreferencedBlobs(File extFilesDir, List<ModelCatalog.ModelEntry> remainingEntries) {
        if (extFilesDir == null) return new long[]{0L, 0L};
        File root = sharedRoot(extFilesDir);
        if (root == null || !root.isDirectory()) return new long[]{0L, 0L};

        Set<String> keep = referencedHashes(extFilesDir, remainingEntries);
        long count = 0L;
        long bytes = 0L;

        File[] buckets = root.listFiles();
        if (buckets != null) {
            for (File bucket : buckets) {
                if (!bucket.isDirectory()) continue;
                File[] blobs = bucket.listFiles();
                if (blobs != null) {
                    for (File blob : blobs) {
                        if (!blob.isFile()) continue;
                        String name = blob.getName();
                        if (!isValidSha256(name)) continue;
                        if (!keep.contains(name)) {
                            long sz = blob.length();
                            if (blob.delete()) {
                                count++;
                                bytes += sz;
                            }
                        }
                    }
                }
                // Remove empty two-hex bucket directory.
                File[] left = bucket.listFiles();
                if (left != null && left.length == 0) bucket.delete();
            }
        }
        return new long[]{count, bytes};
    }

    // ---------- Shared-file detection & space accounting for Verify and Model Manager UI ----------

    /**
     * Returns the shared blob's SHA-256 if {@code modelFile} is stored in {@code <extFilesDir>/shared/sha256/}
     * (either via redirect file or via hard link to the shared blob), else {@code null}.
     */
    static String sharedShaForFile(File extFilesDir, File modelFile, String expectedShaHint) {
        if (extFilesDir == null || modelFile == null || !modelFile.isFile()) return null;
        RedirectRef rr = readRedirect(modelFile);
        if (rr != null) {
            return rr.targetFile.isFile() ? rr.sha256 : null;
        }
        String hint = normalizeSha256(expectedShaHint);
        if (!hint.isEmpty()) {
            try {
                File blob = blobFile(extFilesDir, hint);
                if (blob.isFile() && isSameFileQuietly(modelFile, blob)) {
                    return hint;
                }
            } catch (IOException ignored) {}
        }
        Map<String, File> blobs = indexSharedBlobs(extFilesDir);
        long len = modelFile.length();
        for (Map.Entry<String, File> e : blobs.entrySet()) {
            if (e.getValue().length() == len && isSameFileQuietly(modelFile, e.getValue())) {
                return e.getKey();
            }
        }
        return null;
    }

    /**
     * Computes real on-disk usage and sharing savings for all installed models in {@code entries}.
     */
    static StorageSummary summarizeStorage(File extFilesDir, List<ModelCatalog.ModelEntry> entries) {
        Map<String, ModelDiskUsage> out = new LinkedHashMap<>();
        if (extFilesDir == null || entries == null) {
            return new StorageSummary(out, 0L, 0L);
        }

        Map<String, File> sharedBlobs = indexSharedBlobs(extFilesDir);
        Map<Long, List<Map.Entry<String, File>>> blobsBySize = new HashMap<>();
        for (Map.Entry<String, File> e : sharedBlobs.entrySet()) {
            blobsBySize.computeIfAbsent(e.getValue().length(), k -> new ArrayList<>()).add(e);
        }

        // First pass: for each installed model, separate private files from referenced shared blobs.
        List<ModelCatalog.ModelEntry> installed = new ArrayList<>();
        Map<String, Long> privateByModel = new HashMap<>();
        Map<String, Set<String>> sharedShasByModel = new HashMap<>();
        Map<String, List<ModelCatalog.ModelEntry>> ownersBySha = new HashMap<>();

        for (ModelCatalog.ModelEntry entry : entries) {
            if (entry == null || !ModelCatalog.isInstalled(extFilesDir, entry)) continue;
            installed.add(entry);
            File dir = ModelCatalog.modelDir(extFilesDir, entry);
            long priv = 0L;
            Set<String> shas = new LinkedHashSet<>();

            if (dir != null && dir.isDirectory()) {
                for (File f : collectModelFiles(dir)) {
                    RedirectRef rr = readRedirect(f);
                    if (rr != null) {
                        if (sharedBlobs.containsKey(rr.sha256)) {
                            shas.add(rr.sha256);
                        }
                        continue;
                    }
                    String matchedSha = null;
                    List<Map.Entry<String, File>> sameSize = blobsBySize.get(f.length());
                    if (sameSize != null) {
                        for (Map.Entry<String, File> b : sameSize) {
                            if (isSameFileQuietly(f, b.getValue())) {
                                matchedSha = b.getKey();
                                break;
                            }
                        }
                    }
                    if (matchedSha != null) {
                        shas.add(matchedSha);
                    } else {
                        priv += f.length();
                    }
                }
            }
            privateByModel.put(entry.id, priv);
            sharedShasByModel.put(entry.id, shas);
            for (String sha : shas) {
                ownersBySha.computeIfAbsent(sha, k -> new ArrayList<>()).add(entry);
            }
        }

        long totalLogical = 0L;
        long totalRealPrivate = 0L;
        Set<String> countedSharedBlobs = new HashSet<>();
        long totalRealShared = 0L;

        for (ModelCatalog.ModelEntry entry : installed) {
            long uniqueBytes = privateByModel.getOrDefault(entry.id, 0L);
            totalRealPrivate += uniqueBytes;
            long sharedBytes = 0L;
            Map<String, Long> sharedWith = new LinkedHashMap<>();

            for (String sha : sharedShasByModel.getOrDefault(entry.id, Collections.emptySet())) {
                File blob = sharedBlobs.get(sha);
                if (blob == null || !blob.isFile()) continue;
                long bSize = blob.length();
                if (countedSharedBlobs.add(sha)) {
                    totalRealShared += bSize;
                }
                List<ModelCatalog.ModelEntry> owners = ownersBySha.get(sha);
                if (owners == null || owners.size() <= 1) {
                    // Only this model references this blob -> unique to this model.
                    uniqueBytes += bSize;
                } else {
                    sharedBytes += bSize;
                    for (ModelCatalog.ModelEntry other : owners) {
                        if (!other.id.equals(entry.id)) {
                            sharedWith.put(other.shortName,
                                    sharedWith.getOrDefault(other.shortName, 0L) + bSize);
                        }
                    }
                }
            }
            ModelDiskUsage usage = new ModelDiskUsage(entry.id, entry.shortName, uniqueBytes, sharedBytes, sharedWith);
            out.put(entry.id, usage);
            totalLogical += usage.logicalBytes;
        }

        return new StorageSummary(out, totalRealPrivate + totalRealShared, totalLogical);
    }

    /**
     * For a given model and file, returns the names of OTHER installed models that also share the same
     * blob (empty list if not shared with any other installed model).
     */
    static List<String> otherModelsSharingFile(File extFilesDir, ModelCatalog.ModelEntry selfEntry,
                                               List<ModelCatalog.ModelEntry> allEntries, String sha256) {
        String sha = normalizeSha256(sha256);
        if (extFilesDir == null || sha.isEmpty() || allEntries == null) return Collections.emptyList();
        File blob;
        try {
            blob = blobFile(extFilesDir, sha);
        } catch (IOException e) {
            return Collections.emptyList();
        }
        if (!blob.isFile()) return Collections.emptyList();

        List<String> others = new ArrayList<>();
        for (ModelCatalog.ModelEntry other : allEntries) {
            if (other == null) continue;
            if (selfEntry != null && other.id.equals(selfEntry.id)) continue;
            if (!ModelCatalog.isInstalled(extFilesDir, other)) continue;
            if (modelReferencesBlob(extFilesDir, other, sha, blob)) {
                others.add(other.shortName);
            }
        }
        return others;
    }

    private static boolean modelReferencesBlob(File extFilesDir, ModelCatalog.ModelEntry entry,
                                               String sha, File blob) {
        for (ModelDownloader.ManifestFile mf : entry.files) {
            if (sha.equals(normalizeSha256(mf.sha256))) return true;
        }
        File dir = ModelCatalog.modelDir(extFilesDir, entry);
        if (dir == null || !dir.isDirectory()) return false;
        long len = blob.length();
        for (File f : collectModelFiles(dir)) {
            RedirectRef rr = readRedirect(f);
            if (rr != null && sha.equals(rr.sha256)) return true;
            if (rr == null && f.length() == len && isSameFileQuietly(f, blob)) return true;
        }
        return false;
    }

    // ---------- Internal directory scanning helpers ----------

    private static final class FileWithRoot {
        final File root;
        final File file;
        FileWithRoot(File root, File file) { this.root = root; this.file = file; }
    }

    static Map<String, File> indexSharedBlobs(File extFilesDir) {
        Map<String, File> map = new HashMap<>();
        File root = sharedRoot(extFilesDir);
        if (root == null || !root.isDirectory()) return map;
        File[] buckets = root.listFiles();
        if (buckets == null) return map;
        for (File b : buckets) {
            if (!b.isDirectory() || b.getName().length() != 2) continue;
            File[] files = b.listFiles();
            if (files == null) continue;
            for (File f : files) {
                if (f.isFile() && isValidSha256(f.getName()) && f.getName().startsWith(b.getName())) {
                    map.put(f.getName(), f);
                }
            }
        }
        return map;
    }

    private static List<File> listModelFolders(File extFilesDir, File excludeCanonDir) {
        List<File> out = new ArrayList<>();
        if (extFilesDir == null || !extFilesDir.isDirectory()) return out;
        File[] kids = extFilesDir.listFiles();
        if (kids == null) return out;
        for (File k : kids) {
            if (!k.isDirectory()) continue;
            String name = k.getName();
            if (name.startsWith(".") || SHARED_DIR.equals(name)
                    || name.endsWith(ModelCatalog.IMPORT_STAGING_SUFFIX)
                    || name.endsWith(ModelCatalog.IMPORT_BACKUP_SUFFIX)
                    || name.endsWith(ModelCatalog.IMPORT_MOVED_SUFFIX)) {
                continue;
            }
            if (excludeCanonDir != null) {
                try {
                    if (k.getCanonicalFile().equals(excludeCanonDir.getCanonicalFile())) continue;
                } catch (IOException ignored) {
                    if (k.equals(excludeCanonDir)) continue;
                }
            }
            out.add(k);
        }
        return out;
    }

    private static File topModelFolderFor(File extFilesDir, File file) {
        try {
            Path root = extFilesDir.getCanonicalFile().toPath();
            Path p = file.getCanonicalFile().toPath();
            if (p.startsWith(root) && p.getNameCount() > root.getNameCount()) {
                return root.resolve(p.getName(root.getNameCount())).toFile();
            }
        } catch (IOException ignored) {}
        return null;
    }

    private static List<File> findSizeCandidates(File dir, String preferredRelPath, long targetSize) {
        List<File> out = new ArrayList<>();
        File preferred = null;
        if (preferredRelPath != null && !preferredRelPath.isEmpty()) {
            preferred = new File(dir, preferredRelPath);
            if (preferred.isFile() && resolvedLength(preferred) == targetSize) {
                out.add(preferred);
            }
        }
        for (File f : collectModelFiles(dir)) {
            if (preferred != null && f.equals(preferred)) continue;
            if (resolvedLength(f) == targetSize) {
                out.add(f);
            }
        }
        return out;
    }

    private static boolean hasAnySizeMatch(File extFilesDir, File selfDir, File selfFile, String relPath, long size) {
        Map<String, File> blobs = indexSharedBlobs(extFilesDir);
        for (File b : blobs.values()) {
            if (b.length() == size && !isSameFileQuietly(selfFile, b)) return true;
        }
        File selfCanon;
        try {
            selfCanon = selfDir.getCanonicalFile();
        } catch (IOException e) {
            selfCanon = selfDir;
        }
        for (File sib : listModelFolders(extFilesDir, selfCanon)) {
            if (!findSizeCandidates(sib, relPath, size).isEmpty()) return true;
        }
        return false;
    }

    static List<File> collectModelFiles(File dir) {
        List<File> out = new ArrayList<>();
        collectModelFilesRec(dir, out);
        return out;
    }

    private static void collectModelFilesRec(File dir, List<File> out) {
        if (dir == null || !dir.isDirectory()) return;
        File[] kids = dir.listFiles();
        if (kids == null) return;
        for (File k : kids) {
            String name = k.getName();
            if (name.startsWith(".") || name.endsWith(".part") || name.endsWith(".part.meta")
                    || name.endsWith(".tmp")) {
                continue;
            }
            if (k.isDirectory()) collectModelFilesRec(k, out);
            else if (k.isFile()) out.add(k);
        }
    }

    private static String relativePathUnder(File root, File child) {
        try {
            Path rp = root.getCanonicalFile().toPath();
            Path cp = child.getCanonicalFile().toPath();
            if (cp.startsWith(rp)) {
                return rp.relativize(cp).toString().replace('\\', '/');
            }
        } catch (IOException ignored) {}
        return child.getName();
    }

    static boolean isSameFileQuietly(File a, File b) {
        if (a == null || b == null || !a.exists() || !b.exists()) return false;
        try {
            return Files.isSameFile(a.toPath(), b.toPath());
        } catch (IOException ignored) {
            return false;
        }
    }
}
