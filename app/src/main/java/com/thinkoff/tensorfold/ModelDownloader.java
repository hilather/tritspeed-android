package com.thinkoff.tensorfold;

import android.content.Context;
import android.content.SharedPreferences;
import android.net.ConnectivityManager;
import android.net.Network;
import android.net.NetworkCapabilities;
import android.os.StatFs;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedInputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Resumable, SHA-256-verified Hugging Face model downloader driven by
 * app/src/main/assets/qwen4.manifest.json (same pinned manifest as tensorfold-iphone).
 */
final class ModelDownloader {

    private static final String MANIFEST_ASSET = "qwen4.manifest.json";
    private static final String HF_BASE = "https://huggingface.co";
    private static final long SAFETY_MARGIN_BYTES = 1024L * 1024L * 1024L; // 1 GiB
    private static final int MAX_REDIRECTS = 8;
    private static final int CONNECT_TIMEOUT_MS = 30_000;
    private static final int READ_TIMEOUT_MS = 60_000;
    /** Waits before retry 1..5 after a dropped connection; the 6th failure is shown to the user. */
    private static final int[] RETRY_WAIT_S = {5, 10, 20, 40, 60};
    static final String PREFS = "tf.download";
    static final String PREF_ALLOW_MOBILE = "allowMobileData";
    static final String PREF_CUSTOM_BASE_URL = "customModelBaseUrl";
    private static final int MAX_CUSTOM_URL_LEN = 512;

    static final class ManifestFile {
        final String path;
        final long size;
        final String sha256;
        /** Optional per-file override (schema 2); null inherits Manifest.repo / Manifest.revision. */
        final String repo;
        final String revision;

        ManifestFile(String path, long size, String sha256) {
            this(path, size, sha256, null, null);
        }

        ManifestFile(String path, long size, String sha256, String repo, String revision) {
            this.path = path;
            this.size = size;
            this.sha256 = sha256;
            this.repo = repo;
            this.revision = revision;
        }
    }

    static final class ManifestCopy {
        final String path;
        final String from;
        ManifestCopy(String path, String from) {
            this.path = path;
            this.from = from;
        }
    }

    static final class Manifest {
        final int schema;
        final String name;
        final String folder;
        final String repo;
        final String revision;
        final String licenseName;
        final String attribution;
        final long totalBytes;
        final List<ManifestFile> files;
        final List<ManifestCopy> copies;

        Manifest(String name, String repo, String revision, String licenseName,
                 String attribution, long totalBytes,
                 List<ManifestFile> files, List<ManifestCopy> copies) {
            this(1, name, "model", repo, revision, licenseName, attribution, totalBytes, files, copies);
        }

        Manifest(int schema, String name, String folder, String repo, String revision, String licenseName,
                 String attribution, long totalBytes,
                 List<ManifestFile> files, List<ManifestCopy> copies) {
            this.schema = schema;
            this.name = name;
            this.folder = folder;
            this.repo = repo;
            this.revision = revision;
            this.licenseName = licenseName;
            this.attribution = attribution;
            this.totalBytes = totalBytes;
            this.files = files;
            this.copies = copies;
        }

        String fileUrl(ManifestFile f) {
            String r = (f.repo != null && !f.repo.isEmpty()) ? f.repo : repo;
            String rev = (f.revision != null && !f.revision.isEmpty()) ? f.revision : revision;
            return HF_BASE + "/" + r + "/resolve/" + rev + "/" + f.path;
        }
    }

    interface Listener {
        void onProgress(long downloadedBytes, long totalBytes, int fileIndex, int fileCount,
                        String currentFile, double mbPerSec, String phase);
        void onComplete();
        void onPaused(long downloadedBytes, long totalBytes);
        void onError(String message);
    }

    private final Manifest manifest;
    private final ModelCatalog.ModelEntry catalogEntry;
    private final File destDir;
    private final Context appContext;
    private final String baseUrlOverride;
    private final AtomicBoolean cancelled = new AtomicBoolean(false);
    private final AtomicBoolean deletePartsOnStop = new AtomicBoolean(false);
    private final AtomicBoolean running = new AtomicBoolean(false);
    private Thread worker;
    /** The connection being read, so pause() can close it instead of waiting out a blocked read (up to 60 s). */
    private volatile HttpURLConnection activeConn;

    private static ModelDownloader instance;
    private static String instanceModelId = "";

    /** One downloader per process, shared by the activity (progress) and DownloadService (the work). */
    static synchronized ModelDownloader get(Context ctx) throws Exception {
        if (instance == null) {
            Context app = ctx.getApplicationContext();
            Manifest mf = loadManifest(app);
            File ext = app.getExternalFilesDir(null);
            if (ext == null) throw new IOException("External storage unavailable");
            instance = new ModelDownloader(app, mf, null, new File(ext, mf.folder));
            instanceModelId = "";
        }
        return instance;
    }

    /**
     * Returns a downloader bound to a specific {@link ModelCatalog.ModelEntry}.
     * Refuses to replace an actively running download for another model.
     */
    static synchronized ModelDownloader forEntry(Context ctx, ModelCatalog.ModelEntry entry) throws Exception {
        if (entry == null) throw new IOException("No model selected");
        if (instance != null && instance.isRunning()) {
            if (entry.id.equals(instanceModelId)) return instance;
            throw new IOException("Another model download is already running (" + instance.manifest.name + "). Pause or cancel it first.");
        }
        Context app = ctx.getApplicationContext();
        File ext = app.getExternalFilesDir(null);
        if (ext == null) throw new IOException("External storage unavailable");
        Manifest mf = entry.toDownloaderManifest();
        File dir = new File(ext, entry.folder);
        instance = new ModelDownloader(app, mf, entry, dir);
        instanceModelId = entry.id;
        return instance;
    }

    static synchronized ModelDownloader currentInstance() {
        return instance;
    }

    static synchronized String activeModelId() {
        return (instance != null && instance.isRunning()) ? instanceModelId : "";
    }

    static synchronized boolean isAnyRunning() {
        return instance != null && instance.isRunning();
    }

    ModelDownloader(Context ctx, File destDir) throws Exception {
        this(ctx, loadManifest(ctx), null, destDir);
    }

    ModelDownloader(Context ctx, Manifest manifest, File destDir) {
        this(ctx, manifest, null, destDir);
    }

    ModelDownloader(Context ctx, Manifest manifest, ModelCatalog.ModelEntry catalogEntry, File destDir) {
        this(ctx, manifest, catalogEntry, destDir, null);
    }

    ModelDownloader(Context ctx, Manifest manifest, ModelCatalog.ModelEntry catalogEntry,
                    File destDir, String baseUrlOverride) {
        this.appContext = ctx == null ? null : ctx.getApplicationContext();
        this.manifest = manifest;
        this.catalogEntry = catalogEntry;
        this.destDir = destDir;
        this.baseUrlOverride = baseUrlOverride;
    }

    ModelCatalog.ModelEntry getCatalogEntry() { return catalogEntry; }

    File getDestDir() { return destDir; }

    static boolean mobileDataAllowed(Context ctx) {
        return ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getBoolean(PREF_ALLOW_MOBILE, false);
    }

    static void setMobileDataAllowed(Context ctx, boolean allowed) {
        SharedPreferences.Editor e = ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit();
        e.putBoolean(PREF_ALLOW_MOBILE, allowed).apply();
    }

    /** Returns the normalized custom model base URL (e.g. http://192.168.1.50:8000/qwen4), or "" for Hugging Face. */
    static String customBaseUrl(Context ctx) {
        String raw = ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(PREF_CUSTOM_BASE_URL, "");
        if (raw == null || raw.trim().isEmpty()) return "";
        if (validateCustomBaseUrl(raw) != null) return "";
        return normalizeBaseUrl(raw);
    }

    static void setCustomBaseUrl(Context ctx, String raw) {
        SharedPreferences.Editor e = ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit();
        if (raw == null || raw.trim().isEmpty()) {
            e.remove(PREF_CUSTOM_BASE_URL).apply();
        } else {
            e.putString(PREF_CUSTOM_BASE_URL, normalizeBaseUrl(raw)).apply();
        }
    }

    /**
     * Validates an optional user-configured custom model mirror base URL.
     * Blank/empty is valid (uses Hugging Face). Non-empty allows http:// or https:// including local/LAN IPs,
     * hostnames, and custom ports; refuses embedded credentials, query/fragment, control chars, or non-HTTP schemes.
     * Every downloaded file is still verified against its pinned SHA-256 in the manifest.
     */
    static String validateCustomBaseUrl(String raw) {
        if (raw == null || raw.trim().isEmpty()) return null;
        String s = raw.trim();
        if (s.length() > MAX_CUSTOM_URL_LEN) return "URL is too long (max " + MAX_CUSTOM_URL_LEN + " chars)";
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c <= 0x20 || c == 0x7F) return "URL contains spaces or control characters";
        }
        try {
            java.net.URI u = new java.net.URI(s);
            String scheme = u.getScheme();
            if (scheme == null || (!"http".equalsIgnoreCase(scheme) && !"https".equalsIgnoreCase(scheme))) {
                return "URL must start with http:// or https://";
            }
            if (u.getRawUserInfo() != null) {
                return "URL must not include embedded credentials";
            }
            String host = u.getHost();
            if (host == null || host.isEmpty()) {
                return "URL has no host or IP address";
            }
            if (u.getRawQuery() != null || u.getRawFragment() != null) {
                return "Base URL must not include ?query or #fragment";
            }
            new URL(s);
            return null;
        } catch (Exception e) {
            return "Malformed URL (example: http://192.168.1.50:8000/Qwen4-35B-A3B-Heretic-NVFP4)";
        }
    }

    static String normalizeBaseUrl(String raw) {
        if (raw == null) return "";
        String s = raw.trim();
        while (s.endsWith("/")) s = s.substring(0, s.length() - 1);
        return s;
    }

    /** Resolves the download URL for one manifest file using customBaseUrl when set, otherwise Hugging Face. */
    static String resolveFileUrl(Manifest manifest, ManifestFile f, String customBase) {
        if (customBase != null && !customBase.trim().isEmpty() && validateCustomBaseUrl(customBase) == null) {
            return normalizeBaseUrl(customBase) + "/" + f.path;
        }
        return manifest.fileUrl(f);
    }

    /** Null if downloading is fine on the current network, else the reason it is not. */
    static String networkProblem(Context ctx) {
        return networkProblem(ctx, ModelCatalog.effectiveBaseUrl(ctx));
    }

    static String networkProblem(Context ctx, String targetBaseUrl) {
        ConnectivityManager cm = (ConnectivityManager) ctx.getSystemService(Context.CONNECTIVITY_SERVICE);
        Network n = cm == null ? null : cm.getActiveNetwork();
        NetworkCapabilities caps = n == null ? null : cm.getNetworkCapabilities(n);
        boolean hasCustom = targetBaseUrl != null && !targetBaseUrl.trim().isEmpty();
        boolean isLan = false;
        if (hasCustom) {
            try {
                isLan = ModelCatalog.isPrivateLanHost(new java.net.URI(targetBaseUrl.trim()).getHost());
            } catch (Exception ignored) {}
        }
        if (caps == null) {
            return isLan ? "No Wi-Fi or local network connection." : "No internet connection.";
        }
        boolean hasLocalTransport = caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI)
                || caps.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET);
        if (isLan && !hasLocalTransport) {
            return "Connect to your local Wi-Fi network for LAN downloads.";
        }
        if (!caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) && !(isLan && hasLocalTransport)) {
            return isLan ? "Connect to your local Wi-Fi network." : "No internet connection.";
        }
        boolean unmetered = caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED) || (isLan && hasLocalTransport);
        if (!unmetered && !mobileDataAllowed(ctx)) {
            return "On mobile data. Connect to Wi-Fi, or allow mobile data in Settings → Models.";
        }
        return null;
    }

    Manifest getManifest() { return manifest; }
    boolean isRunning() { return running.get(); }

    static Manifest loadManifest(Context ctx) throws Exception {
        try (InputStream in = ctx.getAssets().open(MANIFEST_ASSET)) {
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] buf = new byte[8192];
            int n;
            while ((n = in.read(buf)) > 0) bos.write(buf, 0, n);
            return parseManifest(bos.toString(StandardCharsets.UTF_8.name()));
        }
    }

    static Manifest parseManifest(String jsonText) throws Exception {
        JSONObject root = new JSONObject(jsonText);
        int schema = root.optInt("schema", 1);
        if (schema != 1 && schema != 2) {
            throw new IOException("Unsupported manifest schema: " + schema);
        }
        String name = root.getString("name");
        String folder = root.optString("folder", "model").trim();
        validateFolder(folder);
        String repo = root.getString("repo");
        validateRepo(repo);
        String rev = root.getString("revision");
        validateRevision(rev);
        String lic = root.optJSONObject("license") != null
                ? root.getJSONObject("license").optString("name", "Apache License 2.0")
                : "Apache License 2.0";
        StringBuilder attr = new StringBuilder();
        JSONArray attrArr = root.optJSONArray("attribution");
        if (attrArr != null) {
            for (int i = 0; i < attrArr.length(); i++) {
                if (i > 0) attr.append(" ");
                attr.append(attrArr.getString(i));
            }
        }
        long total = root.getLong("totalBytes");
        JSONArray filesArr = root.getJSONArray("files");
        List<ManifestFile> files = new ArrayList<>(filesArr.length());
        for (int i = 0; i < filesArr.length(); i++) {
            JSONObject fo = filesArr.getJSONObject(i);
            String p = fo.getString("path");
            validateRelativePath(p);
            String fRepo = fo.has("repo") && !fo.isNull("repo") ? fo.getString("repo") : null;
            String fRev = fo.has("revision") && !fo.isNull("revision") ? fo.getString("revision") : null;
            if (fRepo != null) {
                if (schema < 2) throw new IOException("Per-file repo override requires schema 2: " + p);
                validateRepo(fRepo);
            }
            if (fRev != null) {
                if (schema < 2) throw new IOException("Per-file revision override requires schema 2: " + p);
                validateRevision(fRev);
            }
            files.add(new ManifestFile(p, fo.getLong("size"), fo.getString("sha256").toLowerCase(Locale.US), fRepo, fRev));
        }
        List<ManifestCopy> copies = new ArrayList<>();
        JSONArray copiesArr = root.optJSONArray("copies");
        if (copiesArr != null) {
            for (int i = 0; i < copiesArr.length(); i++) {
                JSONObject co = copiesArr.getJSONObject(i);
                String p = co.getString("path");
                String f = co.getString("from");
                validateRelativePath(p);
                validateRelativePath(f);
                copies.add(new ManifestCopy(p, f));
            }
        }
        return new Manifest(schema, name, folder, repo, rev, lic, attr.toString(), total, files, copies);
    }

    static void validateRelativePath(String p) throws IOException {
        if (p == null || p.isEmpty() || p.startsWith("/") || p.contains("..") || p.contains("\\")) {
            throw new IOException("Unsafe manifest path: " + p);
        }
    }

    static void validateFolder(String folder) throws IOException {
        if (folder == null || folder.isEmpty() || folder.startsWith(".")
                || folder.contains("/") || folder.contains("\\")
                || folder.contains("..") || SharedModelStore.isReservedSharedFolder(folder)
                || !folder.matches("[A-Za-z0-9][A-Za-z0-9._-]{0,127}")) {
            throw new IOException("Unsafe manifest folder: " + folder);
        }
    }

    static void validateRepo(String repo) throws IOException {
        if (repo == null || repo.isEmpty() || repo.contains("..")
                || !repo.matches("[A-Za-z0-9._-]+/[A-Za-z0-9._-]+")) {
            throw new IOException("Unsafe manifest repo: " + repo);
        }
    }

    static void validateRevision(String rev) throws IOException {
        if (rev == null || rev.isEmpty() || rev.contains("..")
                || !rev.matches("[A-Za-z0-9._-]+")) {
            throw new IOException("Unsafe manifest revision: " + rev);
        }
    }

    /** Returns how many bytes of the manifest are already present on disk (finished + .part). */
    long currentDownloadedBytes() {
        long done = 0;
        for (ManifestFile f : manifest.files) {
            File target = new File(destDir, f.path);
            if (SharedModelStore.resolvedLength(target) == f.size) {
                done += f.size;
            } else {
                File part = new File(destDir, f.path + ".part");
                if (part.isFile()) {
                    done += Math.min(part.length(), f.size);
                }
            }
        }
        return done;
    }

    long availableBytes() {
        File probe = destDir.exists() ? destDir : destDir.getParentFile();
        if (probe == null || !probe.exists()) return -1;
        try {
            StatFs stat = new StatFs(probe.getAbsolutePath());
            return stat.getAvailableBytes();
        } catch (Throwable ignored) {
            return probe.getUsableSpace();
        }
    }

    long remainingBytes() {
        return Math.max(0L, manifest.totalBytes - currentDownloadedBytes());
    }

    void pause() {
        deletePartsOnStop.set(false);
        cancelled.set(true);
        Thread t = worker;
        if (t != null) t.interrupt();
        HttpURLConnection c = activeConn;
        if (c != null) new Thread(c::disconnect, "download-pause").start();
    }

    /** Stops the transfer and removes partial .part files so the download is cancelled cleanly. */
    void cancel() {
        deletePartsOnStop.set(true);
        cancelled.set(true);
        Thread t = worker;
        if (t != null) t.interrupt();
        HttpURLConnection c = activeConn;
        if (c != null) new Thread(c::disconnect, "download-cancel").start();
        cleanupPartialFiles();
    }

    void cleanupPartialFiles() {
        for (ManifestFile f : manifest.files) {
            File part = new File(destDir, f.path + ".part");
            File meta = new File(destDir, f.path + ".part.meta");
            if (part.isFile()) part.delete();
            if (meta.isFile()) meta.delete();
        }
    }

    void start(Listener listener) {
        if (!running.compareAndSet(false, true)) return;
        cancelled.set(false);
        deletePartsOnStop.set(false);
        worker = new Thread(() -> {
            try {
                runDownload(listener);
            } finally {
                if (deletePartsOnStop.get()) cleanupPartialFiles();
                running.set(false);
            }
        }, "tf-model-dl");
        worker.start();
    }

    private String resolveUrlForDownload(ManifestFile f) throws IOException {
        if (baseUrlOverride != null && !baseUrlOverride.isEmpty()) {
            if (catalogEntry != null) {
                return ModelCatalog.resolveDownloadUrl(catalogEntry, f, baseUrlOverride);
            }
            return resolveFileUrl(manifest, f, baseUrlOverride);
        }
        if (catalogEntry != null) {
            return ModelCatalog.resolveDownloadUrl(catalogEntry, f, ModelCatalog.effectiveBaseUrl(appContext));
        }
        return resolveFileUrl(manifest, f, customBaseUrl(appContext));
    }

    private boolean isCustomSourceForDownload() {
        if (baseUrlOverride != null && !baseUrlOverride.isEmpty()) {
            return !ModelCatalog.isHuggingFaceHost(baseUrlOverride);
        }
        if (catalogEntry != null) {
            String base = ModelCatalog.effectiveBaseUrl(appContext);
            return !ModelCatalog.isHuggingFaceHost(base);
        }
        return !customBaseUrl(appContext).isEmpty();
    }

    /** Package-private synchronous entry point for JVM tests. */
    void runDownloadSync(Listener listener) {
        cancelled.set(false);
        deletePartsOnStop.set(false);
        runDownload(listener);
    }

    private void runDownload(Listener listener) {
        try {
            if (manifest.files.isEmpty()) {
                listener.onError("No file list in manifest. Fetch a manifest URL in Settings → Models or import a local folder.");
                return;
            }
            if (!destDir.exists() && !destDir.mkdirs()) {
                listener.onError("Could not create model directory: " + destDir.getAbsolutePath());
                return;
            }
            File extDir = destDir.getParentFile();
            long doneBeforeStart = currentDownloadedBytes();
            long rem = remainingBytes();
            long reusableEst = SharedModelStore.estimateReusableBytes(extDir, destDir, manifest.files);
            long diskRem = Math.max(0L, rem - reusableEst);
            boolean expectsSafetensorsDraft = false;
            for (ManifestFile f : manifest.files) {
                if ("model.safetensors.index.json".equals(f.path)) {
                    expectsSafetensorsDraft = true;
                    break;
                }
            }
            if (expectsSafetensorsDraft && !DraftHeadBuilder.present(destDir)) {
                diskRem += DraftHeadBuilder.expectedSize();
            }
            long needBytes = diskRem + SAFETY_MARGIN_BYTES;
            if (catalogEntry != null && catalogEntry.minFreeBytes > 0L && doneBeforeStart == 0L) {
                long adjustedMin = Math.max(0L, catalogEntry.minFreeBytes - reusableEst);
                needBytes = Math.max(needBytes, adjustedMin);
            }
            long avail = availableBytes();
            if (avail >= 0 && needBytes > avail) {
                listener.onError(String.format(Locale.US,
                        "Not enough storage: need %s free, only %s available.",
                        formatBytes(needBytes), formatBytes(avail)));
                return;
            }

            long completedBeforeCurrent = 0;
            // Pre-sum already finished files
            for (ManifestFile f : manifest.files) {
                File target = new File(destDir, f.path);
                if (SharedModelStore.resolvedLength(target) == f.size) {
                    completedBeforeCurrent += f.size;
                }
            }

            int totalFiles = manifest.files.size();
            for (int i = 0; i < totalFiles; i++) {
                if (cancelled.get()) {
                    listener.onPaused(currentDownloadedBytes(), manifest.totalBytes);
                    return;
                }
                ManifestFile f = manifest.files.get(i);
                File target = new File(destDir, f.path);
                if (SharedModelStore.resolvedLength(target) == f.size) {
                    continue;
                }

                File parent = target.getParentFile();
                if (parent != null && !parent.exists() && !parent.mkdirs()) {
                    listener.onError("Could not create folder: " + parent.getAbsolutePath());
                    return;
                }

                // Check the shared store (and sibling installed models) BEFORE fetching from the network.
                if (extDir != null) {
                    final int fileIdx1 = i + 1;
                    final long baseDone = completedBeforeCurrent;
                    final long[] verifiedLocal = {0L};
                    final long[] lastReuseReport = {0L};
                    SharedModelStore.ReuseOutcome reused = SharedModelStore.tryReuseForDownload(
                            extDir, destDir, f, SharedModelStore.defaultLinkMode(), cancelled,
                            delta -> {
                                verifiedLocal[0] += delta;
                                long now = System.currentTimeMillis();
                                if (now - lastReuseReport[0] >= 300) {
                                    lastReuseReport[0] = now;
                                    listener.onProgress(baseDone + Math.min(verifiedLocal[0], f.size),
                                            manifest.totalBytes, fileIdx1, totalFiles, f.path, 0.0,
                                            "Verifying shared copy");
                                }
                            });
                    if (reused == SharedModelStore.ReuseOutcome.CANCELLED) {
                        listener.onPaused(currentDownloadedBytes(), manifest.totalBytes);
                        return;
                    }
                    if (reused == SharedModelStore.ReuseOutcome.REUSED_SHARED
                            || reused == SharedModelStore.ReuseOutcome.PROMOTED_SIBLING) {
                        File part = new File(destDir, f.path + ".part");
                        File partMeta = new File(destDir, f.path + ".part.meta");
                        if (part.isFile()) part.delete();
                        if (partMeta.isFile()) partMeta.delete();
                        if (catalogEntry != null && f.path.equals(catalogEntry.packFile)) {
                            ModelCatalog.writeVerifiedPackSha(destDir, target, f.sha256);
                        }
                        completedBeforeCurrent += f.size;
                        listener.onProgress(completedBeforeCurrent, manifest.totalBytes,
                                fileIdx1, totalFiles, f.path, 0.0, "Reused shared file");
                        continue;
                    }
                }

                File part = new File(destDir, f.path + ".part");
                File partMeta = new File(destDir, f.path + ".part.meta");
                String expectedUrl = resolveUrlForDownload(f);
                String expectedMeta = f.sha256 + "\n" + expectedUrl;
                if (part.isFile()) {
                    boolean stale = part.length() > f.size;
                    if (!stale && partMeta.isFile()) {
                        try {
                            String got = new String(java.nio.file.Files.readAllBytes(partMeta.toPath()), StandardCharsets.UTF_8);
                            if (!expectedMeta.equals(got)) stale = true;
                        } catch (IOException ignored) {
                            stale = true;
                        }
                    } else if (!stale) {
                        stale = true;
                    }
                    if (stale) {
                        part.delete();
                        partMeta.delete();
                    }
                }
                try {
                    java.nio.file.Files.write(partMeta.toPath(), expectedMeta.getBytes(StandardCharsets.UTF_8));
                } catch (IOException ignored) {}

                boolean verified = false;
                int mismatches = 0;
                for (int attempt = 0; !verified; attempt++) {
                    try {
                        String net = appContext == null ? null : networkProblem(appContext);
                        if (net != null) throw new IOException(net);
                        String streamedSha = downloadSingleFile(f, part, completedBeforeCurrent, i + 1, totalFiles, listener);
                        if (cancelled.get()) {
                            listener.onPaused(currentDownloadedBytes(), manifest.totalBytes);
                            return;
                        }
                        String actualSha;
                        if (streamedSha != null && !streamedSha.isEmpty()) {
                            actualSha = streamedSha;
                        } else {
                            listener.onProgress(completedBeforeCurrent + f.size, manifest.totalBytes,
                                    i + 1, totalFiles, f.path, 0.0, "Verifying SHA-256");
                            actualSha = sha256File(part);
                        }
                        if (cancelled.get()) {
                            listener.onPaused(currentDownloadedBytes(), manifest.totalBytes);
                            return;
                        }
                        if (!f.sha256.equals(actualSha)) {
                            part.delete();
                            // The whole file comes again, so only once: a second mismatch means the source or the
                            // storage is at fault, and another multi-GB download would not help.
                            if (++mismatches >= 2) {
                                throw new ChecksumException("Checksum mismatch for " + f.path
                                        + " twice in a row. Check free space and storage, then try again.");
                            }
                            throw new IOException("Checksum mismatch for " + f.path);
                        }
                        verified = true;
                    } catch (IOException e) {
                        if (cancelled.get()) {
                            listener.onPaused(currentDownloadedBytes(), manifest.totalBytes);
                            return;
                        }
                        if (e instanceof ChecksumException || attempt >= RETRY_WAIT_S.length) throw e;
                        int wait = RETRY_WAIT_S[attempt];
                        for (int t = wait; t > 0; t--) {
                            String why = e.getMessage() == null ? e.getClass().getSimpleName() : e.getMessage();
                            listener.onProgress(currentDownloadedBytes(), manifest.totalBytes, i + 1, totalFiles,
                                    f.path, 0.0, String.format(Locale.US, "%s Retrying in %d s (%d of %d)",
                                            why, t, attempt + 1, RETRY_WAIT_S.length));
                            try {
                                Thread.sleep(1000);
                            } catch (InterruptedException ie) {
                                // pause() interrupts; the cancelled check below handles it
                            }
                            if (cancelled.get()) {
                                listener.onPaused(currentDownloadedBytes(), manifest.totalBytes);
                                return;
                            }
                        }
                    }
                }

                if (extDir != null) {
                    SharedModelStore.storeVerifiedFile(extDir, part, f.sha256, f.size, target,
                            SharedModelStore.defaultLinkMode());
                } else {
                    if (target.exists()) target.delete();
                    if (!part.renameTo(target)) {
                        listener.onError("Could not finalize file: " + f.path);
                        return;
                    }
                }
                if (catalogEntry != null && f.path.equals(catalogEntry.packFile)) {
                    ModelCatalog.writeVerifiedPackSha(destDir, target, f.sha256);
                }
                partMeta.delete();
                completedBeforeCurrent += f.size;
            }

            // Materialize manifest copies (e.g. tokenizer-compat/tokenizer.json -> tokenizer.json)
            for (ManifestCopy c : manifest.copies) {
                File src = new File(destDir, c.from);
                File dst = new File(destDir, c.path);
                File resolvedSrc = SharedModelStore.resolveFile(src);
                if (resolvedSrc != null && resolvedSrc.isFile()
                        && SharedModelStore.resolvedLength(dst) != resolvedSrc.length()) {
                    String srcSha = extDir != null ? SharedModelStore.sharedShaForFile(extDir, src, null) : null;
                    if (srcSha != null) {
                        SharedModelStore.linkOrRedirect(extDir, dst, srcSha, resolvedSrc.length(),
                                SharedModelStore.defaultLinkMode());
                    } else {
                        copyFile(resolvedSrc, dst);
                    }
                }
            }

            // The draft head (two tokens per pass) is built once from safetensors shards when present.
            if (expectsSafetensorsDraft && SharedModelStore.isPresent(new File(destDir, "model.safetensors.index.json"))
                    && !DraftHeadBuilder.present(destDir)) {
                String src = manifest.repo.substring(manifest.repo.lastIndexOf('/') + 1);
                boolean built;
                try {
                    built = DraftHeadBuilder.build(destDir, src, (d, t) -> {
                    listener.onProgress(manifest.totalBytes, manifest.totalBytes, totalFiles, totalFiles,
                            DraftHeadBuilder.FILE_NAME, 0.0,
                            String.format(Locale.US, "Preparing draft head %d%%", (100 * d) / t));
                    return !cancelled.get();
                    });
                } catch (Exception e) {
                    throw new IOException("Preparing the draft head failed: " + e.getMessage(), e);
                }
                if (!built) {
                    listener.onPaused(currentDownloadedBytes(), manifest.totalBytes);
                    return;
                }
            }

            listener.onProgress(manifest.totalBytes, manifest.totalBytes,
                    totalFiles, totalFiles, "Complete", 0.0, "Ready");
            listener.onComplete();
        } catch (Throwable t) {
            if (cancelled.get()) {
                listener.onPaused(currentDownloadedBytes(), manifest.totalBytes);
            } else {
                String msg = t.getMessage();
                listener.onError((msg == null || msg.isEmpty()) ? t.getClass().getSimpleName() : msg);
            }
        }
    }

    /**
     * Downloads one file (resuming from {@code part} if present). When downloaded fresh from offset 0,
     * computes SHA-256 inline while streaming and returns the lowercase hex digest to skip a second full-disk
     * read pass; returns {@code null} when resumed or already at target size (caller hashes the file).
     */
    private String downloadSingleFile(ManifestFile f, File part, long baseCompleted,
                                      int fileIdx, int fileCount, Listener listener) throws IOException {
        long existing = part.isFile() ? part.length() : 0L;
        if (existing == f.size) return null;

        boolean isCustom = isCustomSourceForDownload();
        String fileUrl = resolveUrlForDownload(f);
        HttpURLConnection conn = openFollowingRedirects(fileUrl, existing, isCustom);
        activeConn = conn;
        if (cancelled.get()) conn.disconnect();
        try {
            int code = conn.getResponseCode();
            boolean append;
            if (code == HttpURLConnection.HTTP_PARTIAL && existing > 0) {
                append = true;
            } else if (code == HttpURLConnection.HTTP_OK) {
                append = false;
                existing = 0;
            } else if (code == 416) { // Range Not Satisfiable
                part.delete();
                conn.disconnect();
                conn = openFollowingRedirects(fileUrl, 0, isCustom);
                activeConn = conn;
                code = conn.getResponseCode();
                if (code != HttpURLConnection.HTTP_OK) {
                    throw new IOException("HTTP " + code + " for " + f.path);
                }
                append = false;
                existing = 0;
            } else {
                throw new IOException("HTTP " + code + " for " + f.path);
            }

            long contentLen = conn.getContentLengthLong();
            if (contentLen > 0) {
                long expectedTransfer = append ? (f.size - existing) : f.size;
                if (contentLen != expectedTransfer) {
                    throw new IOException("Unexpected Content-Length for " + f.path
                            + " (" + formatBytes(contentLen) + ", expected " + formatBytes(expectedTransfer) + ")");
                }
            }

            MessageDigest streamMd = null;
            if (!append && existing == 0L) {
                try {
                    streamMd = MessageDigest.getInstance("SHA-256");
                } catch (Exception ignored) {
                    streamMd = null;
                }
            }

            long written = existing;
            long lastReportMs = System.currentTimeMillis();
            long lastReportBytes = written;
            byte[] buf = new byte[256 * 1024];

            try (InputStream in = new BufferedInputStream(conn.getInputStream(), 256 * 1024);
                 OutputStream out = new FileOutputStream(part, append)) {
                int n;
                while ((n = in.read(buf)) != -1) {
                    if (cancelled.get()) return null;
                    if (written + n > f.size) {
                        throw new IOException("Download exceeded expected size for " + f.path
                                + " (expected " + formatBytes(f.size) + ")");
                    }
                    out.write(buf, 0, n);
                    if (streamMd != null) streamMd.update(buf, 0, n);
                    written += n;
                    long now = System.currentTimeMillis();
                    long dt = now - lastReportMs;
                    if (dt >= 400) {
                        double mbps = ((written - lastReportBytes) / 1048576.0) / (dt / 1000.0);
                        listener.onProgress(baseCompleted + written, manifest.totalBytes,
                                fileIdx, fileCount, f.path, mbps, "Downloading");
                        lastReportMs = now;
                        lastReportBytes = written;
                    }
                }
                out.flush();
            }

            if (!cancelled.get() && written != f.size) {
                throw new IOException("Truncated download for " + f.path
                        + " (" + formatBytes(written) + " / " + formatBytes(f.size) + ")");
            }
            if (!cancelled.get() && streamMd != null) {
                return ModelCheck.hex(streamMd.digest());
            }
            return null;
        } finally {
            activeConn = null;
            conn.disconnect();
        }
    }

    static int effectivePort(URL u) {
        int p = u.getPort();
        if (p != -1) return p;
        return "https".equalsIgnoreCase(u.getProtocol()) ? 443 : 80;
    }

    /**
     * Validates a redirect hop for ModelDownloader:
     *  - Always requires http/https scheme and no embedded userinfo.
     *  - Default Hugging Face downloads require https on every hop.
     *  - Custom LAN/mirror downloads forbid HTTPS->HTTP downgrade and cross-host or cross-port pivots.
     */
    static String validateRedirectHop(URL initial, URL current, int hop, boolean isCustomSource) {
        String proto = current.getProtocol() == null ? "" : current.getProtocol().toLowerCase(Locale.ROOT);
        if (!"http".equals(proto) && !"https".equals(proto)) {
            return "Refused non-HTTP redirect scheme: " + proto;
        }
        if (current.getUserInfo() != null) {
            return "Refused redirect with embedded credentials";
        }
        if (!isCustomSource && !"https".equals(proto)) {
            return "Refused non-HTTPS redirect during Hugging Face download";
        }
        if (isCustomSource && "http".equals(proto) && !ModelCatalog.isPrivateLanHost(current.getHost())) {
            return "Refused cleartext HTTP to non-LAN host: " + current.getHost();
        }
        if (isCustomSource && hop > 0) {
            boolean initialHttps = "https".equalsIgnoreCase(initial.getProtocol());
            if (initialHttps && !"https".equals(proto)) {
                return "Refused HTTPS-to-HTTP downgrade redirect on custom source";
            }
            String initialHost = initial.getHost() == null ? "" : initial.getHost().toLowerCase(Locale.ROOT);
            String curHost = current.getHost() == null ? "" : current.getHost().toLowerCase(Locale.ROOT);
            if (!initialHost.equals(curHost) || effectivePort(initial) != effectivePort(current)) {
                return "Refused cross-origin redirect on custom download source (" + curHost + ":" + effectivePort(current) + ")";
            }
        }
        return null;
    }

    private HttpURLConnection openFollowingRedirects(String urlStr, long rangeStart, boolean isCustomSource) throws IOException {
        String current = urlStr;
        URL initial = new URL(urlStr);
        for (int hops = 0; hops < MAX_REDIRECTS; hops++) {
            URL curUrl = new URL(current);
            String hopErr = validateRedirectHop(initial, curUrl, hops, isCustomSource);
            if (hopErr != null) throw new IOException(hopErr);
            if ("http".equalsIgnoreCase(curUrl.getProtocol())) {
                ModelCatalog.verifyResolvedPrivateLanHost(curUrl.getHost());
            }
            HttpURLConnection conn = (HttpURLConnection) curUrl.openConnection();
            conn.setInstanceFollowRedirects(false);
            conn.setConnectTimeout(CONNECT_TIMEOUT_MS);
            conn.setReadTimeout(READ_TIMEOUT_MS);
            conn.setRequestProperty("User-Agent", AppInfo.USER_AGENT);
            if (rangeStart > 0) {
                conn.setRequestProperty("Range", "bytes=" + rangeStart + "-");
            }
            // Registered before the first network wait, so pause() can also close a connection that hangs on the
            // response headers.
            activeConn = conn;
            if (cancelled.get()) {
                conn.disconnect();
                throw new IOException("paused");
            }
            int code = conn.getResponseCode();
            if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                String loc = conn.getHeaderField("Location");
                conn.disconnect();
                if (loc == null || loc.isEmpty()) throw new IOException("Redirect without Location");
                current = new URL(curUrl, loc).toString();
                continue;
            }
            return conn;
        }
        throw new IOException("Too many redirects");
    }

    private String sha256File(File file) throws Exception {
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        byte[] buf = new byte[1024 * 1024];
        try (InputStream in = new FileInputStream(file)) {
            int n;
            while ((n = in.read(buf)) != -1) {
                if (cancelled.get()) return "";
                md.update(buf, 0, n);
            }
        }
        byte[] digest = md.digest();
        StringBuilder sb = new StringBuilder(64);
        for (byte b : digest) {
            sb.append(Character.forDigit((b >> 4) & 0xF, 16));
            sb.append(Character.forDigit(b & 0xF, 16));
        }
        return sb.toString();
    }

    private static void copyFile(File src, File dst) throws IOException {
        File tmp = new File(dst.getParentFile(), dst.getName() + ".part");
        byte[] buf = new byte[256 * 1024];
        try (InputStream in = new FileInputStream(src);
             OutputStream out = new FileOutputStream(tmp)) {
            int n;
            while ((n = in.read(buf)) != -1) out.write(buf, 0, n);
        }
        if (dst.exists()) dst.delete();
        if (!tmp.renameTo(dst)) throw new IOException("Could not copy " + src.getName());
    }

    static String formatBytes(long bytes) {
        if (bytes < 0) return "unknown";
        if (bytes >= 1024L * 1024L * 1024L) {
            return String.format(Locale.US, "%.2f GB", bytes / (1024.0 * 1024.0 * 1024.0));
        }
        if (bytes >= 1024L * 1024L) {
            return String.format(Locale.US, "%.1f MB", bytes / (1024.0 * 1024.0));
        }
        return String.format(Locale.US, "%.0f KB", bytes / 1024.0);
    }

    /** A file that failed its checksum twice: not retried again. */
    static final class ChecksumException extends IOException {
        ChecksumException(String msg) {
            super(msg);
        }
    }
}
