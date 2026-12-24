package com.thinkoff.tensorfold;

import com.sun.net.httpserver.HttpServer;

import java.io.File;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

/**
 * JVM tests for the content-addressed {@link SharedModelStore}:
 *  - Runtime hard-link detection and redirect fallback (Android FUSE / sdcardfs path)
 *  - Reuse on download (shared store hit, pre-migration sibling promotion, corrupt blob recovery)
 *  - Import dedupe & Rescan disk (plus single-model migration untouched invariant)
 *  - Hash mismatch NEVER dedupes (same size, different bytes)
 *  - Reference-counted delete from installed manifests (delete 1 of 2 keeps shared; delete last removes them)
 *  - Verify hashes shared blobs once across models and reports per-model shared files
 *  - Space accounting & "Shared with <Model>" formatting for Model Manager UI
 *  - EngineSetup pack/Heretic resolution through redirect files
 */
public final class SharedModelStoreTest {
    private static void check(boolean cond, String msg) {
        if (!cond) throw new AssertionError(msg);
    }

    private static String sha256(byte[] data) throws Exception {
        return ModelCheck.hex(MessageDigest.getInstance("SHA-256").digest(data));
    }

    private static byte[] pattern(int len, int seed) {
        byte[] b = new byte[len];
        for (int i = 0; i < len; i++) b[i] = (byte) ((i * 31 + seed) & 0xFF);
        return b;
    }

    private static void deleteTree(File f) {
        if (f == null || !f.exists()) return;
        File[] kids = f.listFiles();
        if (kids != null) {
            for (File k : kids) deleteTree(k);
        }
        f.delete();
    }

    public static void main(String[] args) throws Exception {
        try {
            testFolderReservationAndRedirectValidation();
            testReuseOnDownload(SharedModelStore.LinkMode.AUTO);
            testReuseOnDownload(SharedModelStore.LinkMode.REDIRECT_ONLY);
            testPreMigrationSiblingPromotionOnDownload(SharedModelStore.LinkMode.AUTO);
            testPreMigrationSiblingPromotionOnDownload(SharedModelStore.LinkMode.REDIRECT_ONLY);
            testCorruptSharedBlobRefusedAndRedownloaded();
            testImportDedupeAndRescan(SharedModelStore.LinkMode.AUTO);
            testImportDedupeAndRescan(SharedModelStore.LinkMode.REDIRECT_ONLY);
            testHashMismatchNeverDedupes();
            testReferenceCountedDelete(SharedModelStore.LinkMode.AUTO);
            testReferenceCountedDelete(SharedModelStore.LinkMode.REDIRECT_ONLY);
            testVerifyHashesSharedOnceAndReportsSharedFiles(SharedModelStore.LinkMode.AUTO);
            testVerifyHashesSharedOnceAndReportsSharedFiles(SharedModelStore.LinkMode.REDIRECT_ONLY);
            testEngineSetupAndPackHashThroughRedirects();
            System.out.println("SharedModelStoreTest ok");
        } finally {
            SharedModelStore.setDefaultLinkMode(SharedModelStore.LinkMode.AUTO);
        }
    }

    private static void testFolderReservationAndRedirectValidation() throws Exception {
        boolean rejected = false;
        try {
            ModelDownloader.validateFolder("shared");
        } catch (Exception expected) {
            rejected = true;
        }
        check(rejected, "validateFolder must reject reserved 'shared' folder");

        File ext = Files.createTempDirectory("tf-shared-redir-val").toFile();
        try {
            // Runtime hard-link probe works on host Linux filesystem
            check(SharedModelStore.supportsHardLinks(ext), "host temp dir supports hard links");

            String sha = "a".repeat(64);
            File modelDir = new File(ext, "ModelA");
            File subDir = new File(modelDir, "tokenizer-compat");
            subDir.mkdirs();

            // Traversal / malformed redirects are rejected cleanly
            File badAbs = new File(modelDir, "bad_abs.json");
            Files.write(badAbs.toPath(), ("TF_SHARED_REF_V1\nsha256=" + sha + "\nsize=10\ntarget=/etc/passwd\n")
                    .getBytes(StandardCharsets.UTF_8));
            check(SharedModelStore.readRedirect(badAbs) == null, "absolute target rejected");
            check(SharedModelStore.isMalformedRedirect(badAbs), "malformed redirect detected");
            check(!SharedModelStore.isPresent(badAbs), "malformed redirect not present");

            File badPrefix = new File(modelDir, "bad_prefix.json");
            Files.write(badPrefix.toPath(), ("TF_SHARED_REF_V1\nsha256=" + sha + "\nsize=10\ntarget=../shared/sha256/bb/" + sha + "\n")
                    .getBytes(StandardCharsets.UTF_8));
            check(SharedModelStore.readRedirect(badPrefix) == null, "mismatched hash prefix rejected");

            // Nested relative target computation
            File nested = new File(subDir, "tokenizer.json");
            String rel = SharedModelStore.computeRelativeTarget(ext, nested, sha);
            check(("../../shared/sha256/aa/" + sha).equals(rel), "nested rel target: " + rel);
        } finally {
            deleteTree(ext);
        }
    }

    private static void testReuseOnDownload(SharedModelStore.LinkMode mode) throws Exception {
        SharedModelStore.setDefaultLinkMode(mode);
        File ext = Files.createTempDirectory("tf-shared-dl-" + mode).toFile();
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        try {
            byte[] cfgBytes = "{\"model_type\":\"qwen4\"}".getBytes(StandardCharsets.UTF_8);
            byte[] tokBytes = "{\"version\":\"1.0\"}".getBytes(StandardCharsets.UTF_8);
            byte[] shardBytes = pattern(128 * 1024 + 7, 11);
            byte[] twinPack = pattern(64 * 1024 + 3, 22);
            byte[] onePack = pattern(32 * 1024 + 5, 33);

            Map<String, byte[]> payloads = new HashMap<>();
            payloads.put("/" + ModelCatalog.FOLDER_TWINPLANE + "/config.json", cfgBytes);
            payloads.put("/" + ModelCatalog.FOLDER_TWINPLANE + "/tokenizer-compat/tokenizer.json", tokBytes);
            payloads.put("/" + ModelCatalog.FOLDER_TWINPLANE + "/model-00001-of-00011.safetensors", shardBytes);
            payloads.put("/" + ModelCatalog.FOLDER_TWINPLANE + "/experts_ts.bin", twinPack);

            payloads.put("/" + ModelCatalog.FOLDER_ONEPLANE + "/config.json", cfgBytes);
            payloads.put("/" + ModelCatalog.FOLDER_ONEPLANE + "/tokenizer-compat/tokenizer.json", tokBytes);
            payloads.put("/" + ModelCatalog.FOLDER_ONEPLANE + "/model-00001-of-00011.safetensors", shardBytes);
            payloads.put("/" + ModelCatalog.FOLDER_ONEPLANE + "/experts_oneplane.bin", onePack);

            Map<String, AtomicInteger> hits = new ConcurrentHashMap<>();
            server.createContext("/", ex -> {
                String path = ex.getRequestURI().getPath();
                hits.computeIfAbsent(path, k -> new AtomicInteger()).incrementAndGet();
                byte[] body = payloads.get(path);
                if (body == null) {
                    ex.sendResponseHeaders(404, -1);
                } else {
                    ex.sendResponseHeaders(200, body.length);
                    try (OutputStream os = ex.getResponseBody()) {
                        os.write(body);
                    }
                }
                ex.close();
            });
            server.start();
            String baseUrl = "http://127.0.0.1:" + server.getAddress().getPort();

            ModelCatalog.ModelEntry twin = makeEntry(
                    ModelCatalog.ID_TWINPLANE, "Twinplane", ModelCatalog.FOLDER_TWINPLANE,
                    ModelCatalog.PackKind.TWINPLANE, "experts_ts.bin",
                    Arrays.asList(
                            mf("config.json", cfgBytes),
                            mf("tokenizer-compat/tokenizer.json", tokBytes),
                            mf("model-00001-of-00011.safetensors", shardBytes),
                            mf("experts_ts.bin", twinPack)
                    ),
                    Collections.singletonList(new ModelDownloader.ManifestCopy("tokenizer.json", "tokenizer-compat/tokenizer.json")));

            ModelCatalog.ModelEntry one = makeEntry(
                    ModelCatalog.ID_ONEPLANE, "One-Plane", ModelCatalog.FOLDER_ONEPLANE,
                    ModelCatalog.PackKind.ONEPLANE, "experts_oneplane.bin",
                    Arrays.asList(
                            mf("config.json", cfgBytes),
                            mf("tokenizer-compat/tokenizer.json", tokBytes),
                            mf("model-00001-of-00011.safetensors", shardBytes),
                            mf("experts_oneplane.bin", onePack)
                    ),
                    Collections.singletonList(new ModelDownloader.ManifestCopy("tokenizer.json", "tokenizer-compat/tokenizer.json")));

            // 1. Download Twinplane -> fetches all 4 files once
            runSyncDownload(ext, twin, baseUrl);
            check(ModelCatalog.isInstalled(ext, twin), "twinplane installed in " + mode);
            check(hitCount(hits, "/" + ModelCatalog.FOLDER_TWINPLANE + "/model-00001-of-00011.safetensors") == 1,
                    "twinplane shard fetched once");

            // 2. Download One-Plane -> reuses ALL 3 shared files with ZERO HTTP requests for them!
            runSyncDownload(ext, one, baseUrl);
            check(ModelCatalog.isInstalled(ext, one), "one-plane installed in " + mode);
            check(hitCount(hits, "/" + ModelCatalog.FOLDER_ONEPLANE + "/config.json") == 0,
                    "shared config.json must NOT be downloaded twice (" + mode + ")");
            check(hitCount(hits, "/" + ModelCatalog.FOLDER_ONEPLANE + "/tokenizer-compat/tokenizer.json") == 0,
                    "shared tokenizer.json must NOT be downloaded twice (" + mode + ")");
            check(hitCount(hits, "/" + ModelCatalog.FOLDER_ONEPLANE + "/model-00001-of-00011.safetensors") == 0,
                    "shared shard must NOT be downloaded twice (" + mode + ")");
            check(hitCount(hits, "/" + ModelCatalog.FOLDER_ONEPLANE + "/experts_oneplane.bin") == 1,
                    "unique experts_oneplane.bin fetched once");

            // Check redirect vs hard link layout
            File oneShard = new File(ModelCatalog.modelDir(ext, one), "model-00001-of-00011.safetensors");
            File blobShard = SharedModelStore.blobFile(ext, sha256(shardBytes));
            check(blobShard.isFile() && blobShard.length() == shardBytes.length, "shared shard blob exists");
            if (mode == SharedModelStore.LinkMode.REDIRECT_ONLY) {
                SharedModelStore.RedirectRef rr = SharedModelStore.readRedirect(oneShard);
                check(rr != null && rr.targetFile.getCanonicalFile().equals(blobShard.getCanonicalFile()),
                        "redirect points at shared shard blob");
                check(oneShard.length() <= SharedModelStore.MAX_REDIRECT_BYTES, "redirect file is tiny");
                // Nested copy tokenizer.json also redirected to the same shared blob
                File oneTok = new File(ModelCatalog.modelDir(ext, one), "tokenizer.json");
                check(SharedModelStore.readRedirect(oneTok) != null, "manifest copy tokenizer.json uses redirect");
            } else {
                check(Files.isSameFile(oneShard.toPath(), blobShard.toPath()), "hard link shares same inode");
            }

            // Check storage summary numbers & "Shared with Twinplane" label
            List<ModelCatalog.ModelEntry> entries = Arrays.asList(twin, one);
            SharedModelStore.StorageSummary summary = SharedModelStore.summarizeStorage(ext, entries);
            long expectedShared = cfgBytes.length + tokBytes.length + shardBytes.length;
            SharedModelStore.ModelDiskUsage oneUsage = summary.forModel(one.id);
            SharedModelStore.ModelDiskUsage twinUsage = summary.forModel(twin.id);
            check(oneUsage != null && twinUsage != null, "usage entries present");
            check(oneUsage.sharedBytes == expectedShared,
                    "one-plane sharedBytes=" + oneUsage.sharedBytes + " expected=" + expectedShared);
            check(oneUsage.uniqueOnDiskBytes == onePack.length,
                    "one-plane uniqueBytes=" + oneUsage.uniqueOnDiskBytes + " expected=" + onePack.length);
            check(twinUsage.uniqueOnDiskBytes == twinPack.length,
                    "twinplane uniqueBytes=" + twinUsage.uniqueOnDiskBytes + " expected=" + twinPack.length);
            check(summary.totalSavedBytes == expectedShared,
                    "totalSavedBytes=" + summary.totalSavedBytes + " expected=" + expectedShared);
            check(oneUsage.formatSharedLine().startsWith("Shared with Twinplane: "),
                    "shared line: " + oneUsage.formatSharedLine());
            check(twinUsage.formatSharedLine().startsWith("Shared with One-Plane: "),
                    "shared line: " + twinUsage.formatSharedLine());
        } finally {
            server.stop(0);
            deleteTree(ext);
        }
    }

    private static void testPreMigrationSiblingPromotionOnDownload(SharedModelStore.LinkMode mode) throws Exception {
        SharedModelStore.setDefaultLinkMode(mode);
        File ext = Files.createTempDirectory("tf-shared-premig-" + mode).toFile();
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        try {
            byte[] cfgBytes = "{\"pre\":true}".getBytes(StandardCharsets.UTF_8);
            byte[] tokBytes = "{\"tok\":1}".getBytes(StandardCharsets.UTF_8);
            byte[] shardBytes = pattern(96 * 1024, 44);
            byte[] twinPack = pattern(40 * 1024, 55);
            byte[] onePack = pattern(20 * 1024, 66);

            // Simulate an existing pre-migration single-model Twinplane install (plain files, NO shared/ directory!)
            File twinDir = new File(ext, ModelCatalog.FOLDER_TWINPLANE);
            twinDir.mkdirs();
            Files.write(new File(twinDir, "config.json").toPath(), cfgBytes);
            Files.write(new File(twinDir, "tokenizer.json").toPath(), tokBytes);
            Files.write(new File(twinDir, "model-00001-of-00011.safetensors").toPath(), shardBytes);
            Files.write(new File(twinDir, "experts_ts.bin").toPath(), twinPack);
            check(!new File(ext, SharedModelStore.SHARED_DIR).exists(), "no shared/ dir before second model");

            Map<String, AtomicInteger> hits = new ConcurrentHashMap<>();
            server.createContext("/", ex -> {
                String path = ex.getRequestURI().getPath();
                hits.computeIfAbsent(path, k -> new AtomicInteger()).incrementAndGet();
                if (path.endsWith("/experts_oneplane.bin")) {
                    ex.sendResponseHeaders(200, onePack.length);
                    try (OutputStream os = ex.getResponseBody()) { os.write(onePack); }
                } else {
                    ex.sendResponseHeaders(500, -1); // shared files must NEVER be requested over network!
                }
                ex.close();
            });
            server.start();
            String baseUrl = "http://127.0.0.1:" + server.getAddress().getPort();

            ModelCatalog.ModelEntry one = makeEntry(
                    ModelCatalog.ID_ONEPLANE, "One-Plane", ModelCatalog.FOLDER_ONEPLANE,
                    ModelCatalog.PackKind.ONEPLANE, "experts_oneplane.bin",
                    Arrays.asList(
                            mf("config.json", cfgBytes),
                            mf("tokenizer.json", tokBytes),
                            mf("model-00001-of-00011.safetensors", shardBytes),
                            mf("experts_oneplane.bin", onePack)
                    ),
                    Collections.emptyList());

            runSyncDownload(ext, one, baseUrl);
            check(ModelCatalog.isInstalled(ext, one), "one-plane installed by promoting pre-migration twinplane files");
            check(hits.size() == 1 && hitCount(hits, "/" + ModelCatalog.FOLDER_ONEPLANE + "/experts_oneplane.bin") == 1,
                    "only experts_oneplane.bin fetched over HTTP, got hits=" + hits);

            // Twinplane's own install must remain completely valid after promotion!
            ModelCatalog.ModelEntry twin = makeEntry(
                    ModelCatalog.ID_TWINPLANE, "Twinplane", ModelCatalog.FOLDER_TWINPLANE,
                    ModelCatalog.PackKind.TWINPLANE, "experts_ts.bin",
                    Arrays.asList(
                            mf("config.json", cfgBytes),
                            mf("tokenizer.json", tokBytes),
                            mf("model-00001-of-00011.safetensors", shardBytes),
                            mf("experts_ts.bin", twinPack)
                    ),
                    Collections.emptyList());
            check(ModelCatalog.isInstalled(ext, twin), "pre-migration twinplane still valid after promotion");
            ModelCheck.Report r = ModelCheck.run(twinDir, twin.files, new AtomicBoolean(false), (d, t, i, n, f) -> {});
            check(r.intact(), "twinplane passes full SHA-256 check after promotion: " + r.summary());
        } finally {
            server.stop(0);
            deleteTree(ext);
        }
    }

    private static void testCorruptSharedBlobRefusedAndRedownloaded() throws Exception {
        SharedModelStore.setDefaultLinkMode(SharedModelStore.LinkMode.REDIRECT_ONLY);
        File ext = Files.createTempDirectory("tf-shared-corrupt").toFile();
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        try {
            byte[] goodShard = pattern(32 * 1024, 77);
            byte[] corruptShard = goodShard.clone();
            corruptShard[100] ^= 0x55; // exact same size, corrupted byte!
            String goodSha = sha256(goodShard);

            // Plant corrupt blob directly in shared/sha256/<first2>/<goodSha>
            File blob = SharedModelStore.blobFile(ext, goodSha);
            blob.getParentFile().mkdirs();
            Files.write(blob.toPath(), corruptShard);

            AtomicInteger shardHits = new AtomicInteger();
            server.createContext("/", ex -> {
                shardHits.incrementAndGet();
                ex.sendResponseHeaders(200, goodShard.length);
                try (OutputStream os = ex.getResponseBody()) { os.write(goodShard); }
                ex.close();
            });
            server.start();
            String baseUrl = "http://127.0.0.1:" + server.getAddress().getPort();

            ModelCatalog.ModelEntry one = makeEntry(
                    ModelCatalog.ID_ONEPLANE, "One-Plane", ModelCatalog.FOLDER_ONEPLANE,
                    ModelCatalog.PackKind.ONEPLANE, "experts_oneplane.bin",
                    Collections.singletonList(mf("experts_oneplane.bin", goodShard)),
                    Collections.emptyList());

            runSyncDownload(ext, one, baseUrl);
            check(shardHits.get() == 1, "corrupt shared blob must be rejected and re-downloaded from network");
            check(goodSha.equals(SharedModelStore.sha256File(blob, null, null)),
                    "shared blob replaced with verified good bytes");
        } finally {
            server.stop(0);
            deleteTree(ext);
        }
    }

    private static void testImportDedupeAndRescan(SharedModelStore.LinkMode mode) throws Exception {
        SharedModelStore.setDefaultLinkMode(mode);
        File ext = Files.createTempDirectory("tf-shared-import-" + mode).toFile();
        try {
            byte[] cfg = "{\"arch\":\"qwen4\"}".getBytes(StandardCharsets.UTF_8);
            byte[] tok = "{\"vocab\":1}".getBytes(StandardCharsets.UTF_8);
            byte[] shard = pattern(80 * 1024, 91);
            byte[] packA = pattern(24 * 1024, 92);
            byte[] packB = pattern(16 * 1024, 93);

            // 1. Single-model install: rescan must leave it untouched (migration invariant)
            File dirA = new File(ext, ModelCatalog.FOLDER_TWINPLANE);
            dirA.mkdirs();
            Files.write(new File(dirA, "config.json").toPath(), cfg);
            Files.write(new File(dirA, "tokenizer.json").toPath(), tok);
            Files.write(new File(dirA, "model-00001-of-00011.safetensors").toPath(), shard);
            Files.write(new File(dirA, "experts_ts.bin").toPath(), packA);

            SharedModelStore.DedupeResult singleRes = SharedModelStore.rescanAndDedupe(ext, Collections.emptyList(), mode, null);
            check(singleRes.filesDeduped == 0 && !new File(ext, SharedModelStore.SHARED_DIR).exists(),
                    "single model untouched by rescan");

            // 2. Import second model (staged import + dedupeModelDirectory) -> dedupes identical base files!
            File dirB = new File(ext, ModelCatalog.FOLDER_ONEPLANE);
            dirB.mkdirs();
            Files.write(new File(dirB, "config.json").toPath(), cfg);
            Files.write(new File(dirB, "tokenizer.json").toPath(), tok);
            Files.write(new File(dirB, "model-00001-of-00011.safetensors").toPath(), shard);
            Files.write(new File(dirB, "experts_oneplane.bin").toPath(), packB);

            SharedModelStore.DedupeResult importRes = SharedModelStore.dedupeModelDirectory(ext, dirB, mode, null);
            long expectedSaved = cfg.length + tok.length + shard.length;
            check(importRes.filesDeduped == 3 && importRes.bytesSaved == expectedSaved,
                    "import dedupe saved " + importRes.bytesSaved + " (expected " + expectedSaved + "), count=" + importRes.filesDeduped);

            // Unique packs remain private (not in shared store)
            check(SharedModelStore.sharedShaForFile(ext, new File(dirA, "experts_ts.bin"), null) == null,
                    "unique packA stays private");
            check(SharedModelStore.sharedShaForFile(ext, new File(dirB, "experts_oneplane.bin"), null) == null,
                    "unique packB stays private");

            // 3. Re-add duplicate files into a 3rd folder (simulating adb push) and run rescanAndDedupe
            File dirC = new File(ext, "Qwen4-35B-A3B-Sinkguard");
            dirC.mkdirs();
            Files.write(new File(dirC, "config.json").toPath(), cfg);
            Files.write(new File(dirC, "tokenizer.json").toPath(), tok);
            Files.write(new File(dirC, "model-00001-of-00011.safetensors").toPath(), shard);
            SharedModelStore.DedupeResult rescanRes = SharedModelStore.rescanAndDedupe(ext, Collections.emptyList(), mode, null);
            check(rescanRes.filesDeduped == 3 && rescanRes.bytesSaved == expectedSaved,
                    "rescan deduped 3 files from 3rd folder, got " + rescanRes.filesDeduped);
            // Running rescan a second time is idempotent
            SharedModelStore.DedupeResult rescanAgain = SharedModelStore.rescanAndDedupe(ext, Collections.emptyList(), mode, null);
            check(rescanAgain.filesDeduped == 0 && rescanAgain.bytesSaved == 0L,
                    "repeated rescan must be idempotent");
        } finally {
            deleteTree(ext);
        }
    }

    private static void testHashMismatchNeverDedupes() throws Exception {
        SharedModelStore.setDefaultLinkMode(SharedModelStore.LinkMode.REDIRECT_ONLY);
        File ext = Files.createTempDirectory("tf-shared-mismatch").toFile();
        try {
            byte[] dataA = pattern(65536, 1);
            byte[] dataB = dataA.clone();
            dataB[32768] ^= 0x01; // EXACT same size, 1 bit different!
            String shaA = sha256(dataA);
            String shaB = sha256(dataB);
            check(!shaA.equals(shaB), "distinct hashes");

            File dirA = new File(ext, ModelCatalog.FOLDER_TWINPLANE);
            File dirB = new File(ext, ModelCatalog.FOLDER_ONEPLANE);
            dirA.mkdirs();
            dirB.mkdirs();
            File fA = new File(dirA, "shard.safetensors");
            File fB = new File(dirB, "shard.safetensors");
            Files.write(fA.toPath(), dataA);
            Files.write(fB.toPath(), dataB);

            // 1. Rescan across two same-size, different-hash folders must NOT dedupe!
            SharedModelStore.DedupeResult res = SharedModelStore.rescanAndDedupe(
                    ext, Collections.emptyList(), SharedModelStore.LinkMode.REDIRECT_ONLY, null);
            check(res.filesDeduped == 0 && res.bytesSaved == 0L, "same-size hash mismatch must NEVER dedupe on rescan");
            check(SharedModelStore.readRedirect(fA) == null && SharedModelStore.readRedirect(fB) == null,
                    "neither file turned into redirect");
            check(Arrays.equals(Files.readAllBytes(fA.toPath()), dataA), "fA bytes intact");
            check(Arrays.equals(Files.readAllBytes(fB.toPath()), dataB), "fB bytes intact");

            // 2. Download reuse for shaB must NOT reuse fA (same size, wrong hash)!
            fB.delete();
            File dirC = new File(ext, "ModelC");
            dirC.mkdirs();
            SharedModelStore.ReuseOutcome outcome = SharedModelStore.tryReuseForDownload(
                    ext, dirC, new ModelDownloader.ManifestFile("shard.safetensors", dataB.length, shaB),
                    SharedModelStore.LinkMode.REDIRECT_ONLY, null, null);
            check(outcome == SharedModelStore.ReuseOutcome.NOT_FOUND,
                    "tryReuseForDownload must NOT reuse same-size sibling with different sha256");

            // 3. Import dedupe against an existing shared blob of same size, different hash must NOT dedupe!
            File blobA = SharedModelStore.blobFile(ext, shaA);
            blobA.getParentFile().mkdirs();
            Files.write(blobA.toPath(), dataA);
            Files.write(fB.toPath(), dataB);
            SharedModelStore.DedupeResult imp = SharedModelStore.dedupeModelDirectory(
                    ext, dirB, SharedModelStore.LinkMode.REDIRECT_ONLY, null);
            check(imp.filesDeduped == 0, "import dedupe must NOT dedupe same-size hash mismatch");
            check(Arrays.equals(Files.readAllBytes(fB.toPath()), dataB), "fB bytes preserved");
        } finally {
            deleteTree(ext);
        }
    }

    private static void testReferenceCountedDelete(SharedModelStore.LinkMode mode) throws Exception {
        SharedModelStore.setDefaultLinkMode(mode);
        File ext = Files.createTempDirectory("tf-shared-del-" + mode).toFile();
        try {
            byte[] cfg = "{\"arch\":\"qwen4\"}".getBytes(StandardCharsets.UTF_8);
            byte[] tok = "{\"tok\":true}".getBytes(StandardCharsets.UTF_8);
            byte[] shard = pattern(100 * 1024, 101);
            byte[] twinPack = pattern(50 * 1024, 102);
            byte[] onePack = pattern(25 * 1024, 103);

            ModelCatalog.ModelEntry twin = makeEntry(
                    ModelCatalog.ID_TWINPLANE, "Twinplane", ModelCatalog.FOLDER_TWINPLANE,
                    ModelCatalog.PackKind.TWINPLANE, "experts_ts.bin",
                    Arrays.asList(mf("config.json", cfg), mf("tokenizer.json", tok),
                            mf("model-00001-of-00011.safetensors", shard), mf("experts_ts.bin", twinPack)),
                    Collections.emptyList());
            ModelCatalog.ModelEntry one = makeEntry(
                    ModelCatalog.ID_ONEPLANE, "One-Plane", ModelCatalog.FOLDER_ONEPLANE,
                    ModelCatalog.PackKind.ONEPLANE, "experts_oneplane.bin",
                    Arrays.asList(mf("config.json", cfg), mf("tokenizer.json", tok),
                            mf("model-00001-of-00011.safetensors", shard), mf("experts_oneplane.bin", onePack)),
                    Collections.emptyList());
            List<ModelCatalog.ModelEntry> allEntries = Arrays.asList(twin, one);

            // Store all files through the shared store for both models
            installViaStore(ext, twin, new Object[][]{
                    {"config.json", cfg}, {"tokenizer.json", tok},
                    {"model-00001-of-00011.safetensors", shard}, {"experts_ts.bin", twinPack}
            }, mode);
            installViaStore(ext, one, new Object[][]{
                    {"config.json", cfg}, {"tokenizer.json", tok},
                    {"model-00001-of-00011.safetensors", shard}, {"experts_oneplane.bin", onePack}
            }, mode);

            File sharedShardBlob = SharedModelStore.blobFile(ext, sha256(shard));
            File onePackBlob = SharedModelStore.blobFile(ext, sha256(onePack));
            File twinPackBlob = SharedModelStore.blobFile(ext, sha256(twinPack));
            check(sharedShardBlob.isFile() && onePackBlob.isFile() && twinPackBlob.isFile(), "all blobs present");

            // 1. Delete One-Plane (1 of 2): removes One-Plane's unique pack, KEEPS all shared base blobs!
            long freedOne = ModelCatalog.deleteModelFiles(ext, one, allEntries);
            check(!ModelCatalog.isInstalled(ext, one), "one-plane removed");
            check(!onePackBlob.exists(), "one-plane unique blob removed");
            check(sharedShardBlob.isFile(), "shared shard MUST stay while Twinplane references it (" + mode + ")");
            check(twinPackBlob.isFile(), "twinplane pack stays");
            check(freedOne == onePack.length, "freedOne=" + freedOne + " expected=" + onePack.length);
            check(ModelCatalog.isInstalled(ext, twin), "twinplane still installed");
            ModelCheck.Report rTwin = ModelCheck.run(ModelCatalog.modelDir(ext, twin), twin.files,
                    new AtomicBoolean(false), (d, t, i, n, f) -> {});
            check(rTwin.intact(), "twinplane intact after deleting one-plane: " + rTwin.summary());

            // 2. Delete Twinplane (last model): removes Twinplane's pack AND all remaining shared base blobs!
            long freedTwin = ModelCatalog.deleteModelFiles(ext, twin, allEntries);
            long expectedTwinFreed = twinPack.length + cfg.length + tok.length + shard.length;
            check(!ModelCatalog.isInstalled(ext, twin), "twinplane removed");
            check(!sharedShardBlob.exists(), "shared shard MUST be deleted when last referencing model is deleted (" + mode + ")");
            check(!twinPackBlob.exists(), "twinplane pack blob deleted");
            check(SharedModelStore.indexSharedBlobs(ext).isEmpty(), "shared store completely empty after deleting last model");
            check(freedTwin == expectedTwinFreed, "freedTwin=" + freedTwin + " expected=" + expectedTwinFreed);
        } finally {
            deleteTree(ext);
        }
    }

    private static void testVerifyHashesSharedOnceAndReportsSharedFiles(SharedModelStore.LinkMode mode) throws Exception {
        SharedModelStore.setDefaultLinkMode(mode);
        File ext = Files.createTempDirectory("tf-shared-verify-" + mode).toFile();
        try {
            byte[] cfg = "{\"arch\":\"qwen4\"}".getBytes(StandardCharsets.UTF_8);
            byte[] tok = "{\"tok\":true}".getBytes(StandardCharsets.UTF_8);
            byte[] shard = pattern(120 * 1024, 201);
            byte[] twinPack = pattern(40 * 1024, 202);
            byte[] onePack = pattern(30 * 1024, 203);

            ModelCatalog.ModelEntry twin = makeEntry(
                    ModelCatalog.ID_TWINPLANE, "Twinplane", ModelCatalog.FOLDER_TWINPLANE,
                    ModelCatalog.PackKind.TWINPLANE, "experts_ts.bin",
                    Arrays.asList(mf("config.json", cfg), mf("tokenizer.json", tok),
                            mf("model-00001-of-00011.safetensors", shard), mf("experts_ts.bin", twinPack)),
                    Collections.emptyList());
            ModelCatalog.ModelEntry one = makeEntry(
                    ModelCatalog.ID_ONEPLANE, "One-Plane", ModelCatalog.FOLDER_ONEPLANE,
                    ModelCatalog.PackKind.ONEPLANE, "experts_oneplane.bin",
                    Arrays.asList(mf("config.json", cfg), mf("tokenizer.json", tok),
                            mf("model-00001-of-00011.safetensors", shard), mf("experts_oneplane.bin", onePack)),
                    Collections.emptyList());
            List<ModelCatalog.ModelEntry> allEntries = Arrays.asList(twin, one);

            installViaStore(ext, twin, new Object[][]{
                    {"config.json", cfg}, {"tokenizer.json", tok},
                    {"model-00001-of-00011.safetensors", shard}, {"experts_ts.bin", twinPack}
            }, mode);
            installViaStore(ext, one, new Object[][]{
                    {"config.json", cfg}, {"tokenizer.json", tok},
                    {"model-00001-of-00011.safetensors", shard}, {"experts_oneplane.bin", onePack}
            }, mode);

            Map<String, String> cache = new HashMap<>();
            ModelCheck.Report r1 = ModelCheck.run(ext, ModelCatalog.modelDir(ext, twin), twin.files,
                    twin, allEntries, cache, new AtomicBoolean(false), (d, t, i, n, f) -> {});
            ModelCheck.Report r2 = ModelCheck.run(ext, ModelCatalog.modelDir(ext, one), one.files,
                    one, allEntries, cache, new AtomicBoolean(false), (d, t, i, n, f) -> {});

            check(r1.intact() && r1.diskHashedCount == 4, "twinplane hashed 4 files, got " + r1.diskHashedCount);
            check(r2.intact() && r2.diskHashedCount == 1,
                    "one-plane must hash ONLY its 1 unique file (3 shared reused from session cache), got " + r2.diskHashedCount);
            check(r1.sharedCount() == 3 && r2.sharedCount() == 3,
                    "exactly 3 files shared between models (unique packs excluded), got r1=" + r1.sharedCount() + " r2=" + r2.sharedCount());
            check(r1.summary().contains("shared with One-Plane"), "r1 summary names One-Plane: " + r1.summary());
            check(r2.summary().contains("shared with Twinplane"), "r2 summary names Twinplane: " + r2.summary());
            check(r2.summary().contains("model-00001-of-00011.safetensors"), "r2 summary lists shared shard");
            check(!r2.summary().contains("experts_oneplane.bin"), "unique pack must not be listed as shared");

            // Corrupt the shared shard and verify ModelCheck detects it and deleteDamagedFiles removes the bad blob
            File blob = SharedModelStore.blobFile(ext, sha256(shard));
            byte[] bad = shard.clone();
            bad[50] ^= 0xFF;
            Files.write(blob.toPath(), bad);

            ModelCheck.Report rBad = ModelCheck.run(ext, ModelCatalog.modelDir(ext, one), one.files,
                    one, allEntries, new HashMap<>(), new AtomicBoolean(false), (d, t, i, n, f) -> {});
            check(!rBad.intact() && rBad.count(ModelCheck.State.DAMAGED) == 1, "damaged shared blob detected");
            int deleted = ModelCheck.deleteDamagedFiles(ext, ModelCatalog.modelDir(ext, one), rBad.toFetchAgain());
            check(deleted == 1 && !blob.exists(), "deleteDamagedFiles removes corrupt shared blob too");
        } finally {
            deleteTree(ext);
        }
    }

    private static void testEngineSetupAndPackHashThroughRedirects() throws Exception {
        SharedModelStore.setDefaultLinkMode(SharedModelStore.LinkMode.REDIRECT_ONLY);
        File ext = Files.createTempDirectory("tf-shared-engine").toFile();
        try {
            byte[] packBytes = pattern(2048, 301);
            byte[] hereticBytes = pattern(1024, 302);
            String packSha = sha256(packBytes);
            String hereticSha = sha256(hereticBytes);

            File modelDir = new File(ext, ModelCatalog.FOLDER_ONEPLANE);
            modelDir.mkdirs();

            File packBlob = SharedModelStore.blobFile(ext, packSha);
            packBlob.getParentFile().mkdirs();
            Files.write(packBlob.toPath(), packBytes);
            SharedModelStore.linkOrRedirect(ext, new File(modelDir, ModelCatalog.PACK_ONEPLANE),
                    packSha, packBytes.length, SharedModelStore.LinkMode.REDIRECT_ONLY);

            File hereticBlob = SharedModelStore.blobFile(ext, hereticSha);
            hereticBlob.getParentFile().mkdirs();
            Files.write(hereticBlob.toPath(), hereticBytes);
            SharedModelStore.linkOrRedirect(ext, new File(modelDir, EngineSetup.HERETIC_EXPERTS_PACK_NAME),
                    hereticSha, hereticBytes.length, SharedModelStore.LinkMode.REDIRECT_ONLY);

            ModelCatalog.ModelEntry one = ModelCatalog.findById(ModelCatalog.defaultEntries(), ModelCatalog.ID_ONEPLANE);
            File resolvedPack = EngineSetup.resolveModelPack(one, modelDir, null);
            check(resolvedPack != null && resolvedPack.getCanonicalFile().equals(packBlob.getCanonicalFile()),
                    "EngineSetup.resolveModelPack resolves redirect to real shared blob");

            File resolvedHeretic = EngineSetup.resolveHereticExpertsPack(modelDir, null);
            check(resolvedHeretic != null && resolvedHeretic.getCanonicalFile().equals(hereticBlob.getCanonicalFile()),
                    "EngineSetup.resolveHereticExpertsPack resolves redirect to real shared blob");

            // Verified pack sha + computePackHash work seamlessly through redirects
            ModelCatalog.writeVerifiedPackSha(modelDir, new File(modelDir, ModelCatalog.PACK_ONEPLANE), packSha);
            String h = ModelCatalog.computePackHash(modelDir, one);
            check(packSha.substring(0, 16).equals(h), "computePackHash uses verified sha through redirect: " + h);
        } finally {
            deleteTree(ext);
        }
    }

    // ---------- Helpers ----------

    private static int hitCount(Map<String, AtomicInteger> hits, String path) {
        AtomicInteger c = hits.get(path);
        return c == null ? 0 : c.get();
    }

    private static ModelDownloader.ManifestFile mf(String path, byte[] data) throws Exception {
        return new ModelDownloader.ManifestFile(path, data.length, sha256(data));
    }

    private static ModelCatalog.ModelEntry makeEntry(
            String id, String shortName, String folder, ModelCatalog.PackKind kind, String packFile,
            List<ModelDownloader.ManifestFile> files, List<ModelDownloader.ManifestCopy> copies) {
        long total = 0L;
        for (ModelDownloader.ManifestFile f : files) total += f.size;
        return new ModelCatalog.ModelEntry(
                id, "Qwen4 " + shortName, shortName, "", folder, kind, packFile,
                kind == ModelCatalog.PackKind.TWINPLANE, 0, total, total,
                "local/" + id, "main", "", "Apache-2.0", files, copies);
    }

    private static void installViaStore(File ext, ModelCatalog.ModelEntry entry, Object[][] items,
                                        SharedModelStore.LinkMode mode) throws Exception {
        File dir = ModelCatalog.modelDir(ext, entry);
        dir.mkdirs();
        for (Object[] it : items) {
            String rel = (String) it[0];
            byte[] data = (byte[]) it[1];
            String sha = sha256(data);
            File blob = SharedModelStore.blobFile(ext, sha);
            if (!blob.isFile()) {
                blob.getParentFile().mkdirs();
                Files.write(blob.toPath(), data);
            }
            SharedModelStore.linkOrRedirect(ext, new File(dir, rel), sha, data.length, mode);
        }
    }

    private static void runSyncDownload(File ext, ModelCatalog.ModelEntry entry, String baseUrl) throws Exception {
        File destDir = ModelCatalog.modelDir(ext, entry);
        ModelDownloader dl = new ModelDownloader(null, entry.toDownloaderManifest(), entry, destDir, baseUrl);
        AtomicReference<String> error = new AtomicReference<>();
        AtomicBoolean done = new AtomicBoolean(false);
        dl.runDownloadSync(new ModelDownloader.Listener() {
            @Override public void onProgress(long d, long tot, int idx, int cnt, String file, double mbps, String phase) {}
            @Override public void onComplete() { done.set(true); }
            @Override public void onPaused(long d, long tot) { error.set("unexpectedly paused"); }
            @Override public void onError(String message) { error.set(message); }
        });
        if (error.get() != null) throw new AssertionError("Download failed for " + entry.id + ": " + error.get());
        check(done.get(), "download did not complete for " + entry.id);
    }
}
