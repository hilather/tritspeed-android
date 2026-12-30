package com.thinkoff.tensorfold;

import org.json.JSONObject;

import java.io.File;
import java.net.InetAddress;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.List;

/**
 * JVM unit tests for the Model Manager feature:
 *  - Default catalog metadata (no download hosts baked in; one-plane gated on one_plane_pack)
 *  - Multi-model JSON manifest parsing and validation (unique IDs & folders, SHA-256, traversal, packKind, hereticEdit, cache MB)
 *  - LAN-only cleartext HTTP vs. HTTPS URL validation & redirect hop checks
 *  - LAN folder URLs and Hugging Face resolve-URL layout resolution (URL-only migration)
 *  - Independent single-model install validity (Twinplane alone, One-Plane alone, or both)
 *  - Per-model pack path and expert cache MB resolution (never global)
 *  - Per-model state keying (modelId + packHash), cross-model refusal, and switch/delete state cleanup
 *  - Active model name persisted and rendered in the speed footer
 */
public final class ModelCatalogTest {
    private static void check(boolean cond, String msg) {
        if (!cond) throw new AssertionError(msg);
    }

    private static void checkParseFails(String json, String what) {
        try {
            ModelCatalog.parseCatalogJson(json);
            throw new AssertionError("Expected parse failure: " + what);
        } catch (Exception expected) {
            // ok
        }
    }

    public static void main(String[] args) throws Exception {
        testDefaultsAndCapsGating();
        testSinkguardSharedFolder();
        testManifestParsingAndValidation();
        testOnePlaneForcedCapsAndHereticOff();
        testFolderValidationAndSafeDelete();
        testUrlValidationAndRedirects();
        testDnsResolutionPrivateLanGuard();
        testLanAndHuggingFaceUrlResolution();
        testSingleAndDualModelInstallsAndPerModelSettings();
        testStagedImportPackOnlyMergeIncompleteRefusalAndCrashRecovery();
        testPackHashDiskFingerprintVsVerifiedSha();
        testStateKeyingPreservedAcrossSwitchAndModelDelete();
        testCachedManifestLoadEntries();
        testActiveModelInSpeedFooter();
        testFormatSizeSummaryConsistency();
        System.out.println("ModelCatalogTest ok");
    }

    private static void testFormatSizeSummaryConsistency() throws Exception {
        List<ModelCatalog.ModelEntry> defaults = ModelCatalog.defaultEntries();
        ModelCatalog.ModelEntry twin = ModelCatalog.findById(defaults, ModelCatalog.ID_TWINPLANE);
        // Not installed -> clearly labels experts estimate
        String uninstalled = ModelCatalog.formatSizeSummary(null, twin);
        check(uninstalled.contains("13.00 GB") && uninstalled.contains("experts"),
                "uninstalled default should label experts estimate: " + uninstalled);

        // Installed with both pack file and extra model files (e.g. dense weights) -> shows folder + experts
        File tmpDir = Files.createTempDirectory("tf-size-test").toFile();
        try {
            File pack = new File(tmpDir, twin.packFile);
            Files.write(pack.toPath(), new byte[1024]);
            File dense = new File(tmpDir, "model-00001-of-00011.safetensors");
            try (java.io.RandomAccessFile raf = new java.io.RandomAccessFile(dense, "rw")) {
                raf.setLength(300L * 1024L * 1024L);
            }
            String installed = ModelCatalog.formatSizeSummary(tmpDir, twin);
            check(installed.contains("folder") && installed.contains("experts"),
                    "installed model with dense weights should label both folder and experts: " + installed);
        } finally {
            for (File f : tmpDir.listFiles()) f.delete();
            tmpDir.delete();
        }
    }

    private static void testDefaultsAndCapsGating() {
        List<ModelCatalog.ModelEntry> defaults = ModelCatalog.defaultEntries();
        check(defaults.size() == 3, "expected 3 default models (twinplane, sinkguard, oneplane)");
        int sinkguardCount = 0;
        for (ModelCatalog.ModelEntry e : defaults) {
            if (ModelCatalog.ID_SINKGUARD.equals(e.id)) sinkguardCount++;
        }
        check(sinkguardCount == 1, "expected exactly 1 sinkguard card, found " + sinkguardCount);
        ModelCatalog.ModelEntry twin = ModelCatalog.findById(defaults, ModelCatalog.ID_TWINPLANE);
        ModelCatalog.ModelEntry sink = ModelCatalog.findById(defaults, ModelCatalog.ID_SINKGUARD);
        ModelCatalog.ModelEntry one = ModelCatalog.findById(defaults, ModelCatalog.ID_ONEPLANE);
        check(twin != null && sink != null && one != null, "all 3 default models present");

        // No download hosts or files baked into defaults
        check(twin.repo.isEmpty() && twin.files.isEmpty(), "twinplane default must not bake download host/files");
        check(sink.repo.isEmpty() && sink.files.isEmpty(), "sinkguard default must not bake download host/files");
        check(one.repo.isEmpty() && one.files.isEmpty(), "oneplane default must not bake download host/files");

        // Per-model engine settings defaults matching engine contract
        check(twin.hereticEdit && twin.recommendedCacheMb == 0, "twinplane: Heretic on, default auto cache");
        check(ModelCatalog.BODY_DEFAULT.equals(twin.bodyFile), "twinplane declares body_ts.bin");
        check(ModelCatalog.LORA_TWINPLANE.equals(twin.loraFile), "twinplane declares lora_tw_r1.safetensors");
        check(twin.routerFile.isEmpty(), "twinplane keeps the legacy router name");
        check(ModelCatalog.HERETIC_TWINPLANE.equals(twin.hereticFile), "twinplane declares heretic_experts.tshe");

        check(sink.packKind == ModelCatalog.PackKind.ONEPLANE, "sinkguard packKind is ONEPLANE");
        check(sink.folder.equals(twin.folder), "sinkguard shares the twinplane folder");
        check(ModelCatalog.PACK_SINKGUARD.equals(sink.packFile), "sinkguard packFile");
        check(ModelCatalog.BODY_SINKGUARD.equals(sink.bodyFile), "sinkguard declares body_ts.bin");
        check(ModelCatalog.LORA_SINKGUARD.equals(sink.loraFile), "sinkguard declares lora_sg.safetensors");
        check(ModelCatalog.ROUTER_SINKGUARD.equals(sink.routerFile), "sinkguard declares router_sg.safetensors");
        check(!sink.hereticEdit && sink.hereticFile.isEmpty() && sink.recommendedCacheMb == 5000,
                "sinkguard: Heretic off, 5000 MB cache");

        check(!one.hereticEdit && one.recommendedCacheMb == 5000, "oneplane: Heretic off, ~5000 MB cache");
        check(one.bodyFile.isEmpty() && one.loraFile.isEmpty() && one.routerFile.isEmpty(),
                "oneplane stays unchanged (no body/lora/router)");
        check(!twin.folder.equals(one.folder), "twinplane and oneplane use distinct folders");

        // Caps gating: sinkguard & one-plane hidden by default, shown when engine advertises one_plane_pack or dropped_experts
        List<ModelCatalog.ModelEntry> visDefault = ModelCatalog.visibleEntries(defaults, EngineCaps.DEFAULT);
        check(visDefault.size() == 1 && ModelCatalog.ID_TWINPLANE.equals(visDefault.get(0).id),
                "pruned-pack cards must be hidden behind caps flag by default");

        EngineCaps withOnePlane = EngineCaps.parse("{\"one_plane_pack\":true}");
        check(withOnePlane.onePlanePack && ModelCatalog.visibleEntries(defaults, withOnePlane).size() == 3,
                "one_plane_pack=true shows all three models");

        EngineCaps withDropped = EngineCaps.parse("{\"dropped_experts\":true}");
        check(withDropped.onePlanePack && ModelCatalog.visibleEntries(defaults, withDropped).size() == 3,
                "dropped_experts=true also enables sinkguard and one-plane cards");
    }

    private static void testSinkguardSharedFolder() throws Exception {
        List<ModelCatalog.ModelEntry> defaults = ModelCatalog.defaultEntries();
        ModelCatalog.ModelEntry twin = ModelCatalog.findById(defaults, ModelCatalog.ID_TWINPLANE);
        ModelCatalog.ModelEntry sg = ModelCatalog.findById(defaults, ModelCatalog.ID_SINKGUARD);
        check(sg != null, "sinkguard default present");
        check("Qwen4 Sinkguard".equals(sg.name) && "Sinkguard".equals(sg.shortName), "sinkguard names");
        check(sg.folder.equals(twin.folder), "sinkguard shares the twinplane folder");
        check("experts_sg.bin".equals(sg.packFile) && "body_ts.bin".equals(sg.bodyFile)
                && "lora_sg.safetensors".equals(sg.loraFile) && "router_sg.safetensors".equals(sg.routerFile),
                "sinkguard files");
        check(sg.packKind == ModelCatalog.PackKind.ONEPLANE && !sg.hereticEdit && sg.recommendedCacheMb == 5000,
                "sinkguard: one-plane kind, Heretic off, 5000 MB cache");
        check(twin.routerFile.isEmpty(), "twinplane keeps the legacy router name");
        check(ModelCatalog.visibleEntries(defaults, EngineCaps.DEFAULT).size() == 1, "sinkguard hidden without caps");

        File ext = Files.createTempDirectory("sgcat").toFile();
        try {
            File dir = new File(ext, twin.folder);
            check(dir.mkdirs(), "mkdir model folder");
            Files.write(new File(dir, "config.json").toPath(), "{}".getBytes(StandardCharsets.UTF_8));
            Files.write(new File(dir, "tokenizer.json").toPath(), "{}".getBytes(StandardCharsets.UTF_8));
            File twinPack = new File(dir, "experts_ts.bin");
            File sgPack = new File(dir, "experts_sg.bin");
            File body = new File(dir, "body_ts.bin");
            File twinLora = new File(dir, "lora_tw_r1.safetensors");
            File sgLora = new File(dir, "lora_sg.safetensors");
            File sgRouter = new File(dir, "router_sg.safetensors");
            File twinHeretic = new File(dir, "heretic_experts.tshe");

            TernaryBodyPackTest.writeValidExpertPackFile(twinPack);
            TernaryBodyPackTest.writeValidExpertPackFile(sgPack);
            TernaryBodyPackTest.writeValidBodyFile(body);
            TernaryBodyPackTest.writeValidLoraFile(twinLora);
            TernaryBodyPackTest.writeValidLoraFile(sgLora);
            TernaryBodyPackTest.writeValidRouterFile(sgRouter);
            TernaryBodyPackTest.writeValidHereticFile(twinHeretic);

            check(ModelCatalog.isInstalled(ext, twin) && ModelCatalog.isInstalled(ext, sg), "both installed in one folder");
            File r = EngineSetup.resolveRouterOverride(sg, dir);
            check(r != null && "router_sg.safetensors".equals(r.getName()), "sinkguard uses its own verified router");
            check(EngineSetup.resolveRouterOverride(twin, dir) == null, "twinplane never picks up the sinkguard router");

            // Deleting Sinkguard removes only Sinkguard's own files (experts_sg, lora_sg, router_sg);
            // shared body_ts.bin and Twinplane's own files all survive.
            long expectedSgBytes = sgPack.length() + sgLora.length() + sgRouter.length();
            check(ModelCatalog.deletableBytes(ext, sg) == expectedSgBytes,
                    "deletableBytes matches sinkguard own files (excluding shared body_ts.bin)");
            long freed = ModelCatalog.deleteModelFiles(ext, sg);
            check(freed == expectedSgBytes, "deleting sinkguard frees only its three own files");
            check(dir.isDirectory() && twinPack.isFile() && body.isFile() && twinLora.isFile()
                    && new File(dir, "config.json").isFile() && twinHeretic.isFile(),
                    "twinplane files and shared body_ts.bin survive a sinkguard delete");
            check(!sgPack.exists() && !sgLora.exists() && !sgRouter.exists(),
                    "sinkguard own files removed");
            check(ModelCatalog.isInstalled(ext, twin) && !ModelCatalog.isInstalled(ext, sg), "twinplane still installed");

            // Re-install Sinkguard and delete Twinplane: only Twinplane's own files (experts_ts, lora_tw_r1,
            // heretic_experts) are removed; shared body_ts.bin and Sinkguard's files survive.
            TernaryBodyPackTest.writeValidExpertPackFile(sgPack);
            TernaryBodyPackTest.writeValidLoraFile(sgLora);
            TernaryBodyPackTest.writeValidRouterFile(sgRouter);
            long expectedTwinBytes = twinPack.length() + twinLora.length() + twinHeretic.length();
            check(ModelCatalog.deletableBytes(ext, twin) == expectedTwinBytes,
                    "deletableBytes matches twinplane own files (excluding shared body_ts.bin)");
            long freedTwin = ModelCatalog.deleteModelFiles(ext, twin);
            check(freedTwin == expectedTwinBytes, "deleting twinplane frees only its three own files");
            check(dir.isDirectory() && sgPack.isFile() && body.isFile() && sgLora.isFile() && sgRouter.isFile()
                    && new File(dir, "config.json").isFile(),
                    "sinkguard files and shared body_ts.bin survive a twinplane delete");
            check(!twinPack.exists() && !twinLora.exists() && !twinHeretic.exists(),
                    "twinplane own files removed");
            check(ModelCatalog.isInstalled(ext, sg) && !ModelCatalog.isInstalled(ext, twin), "sinkguard still installed");
        } finally {
            deleteRecursively(ext);
        }

        // Twinplane with base shards, with Sinkguard installed: the shards stay for Sinkguard, but
        // Twinplane must no longer count as installed after its delete.
        ext = Files.createTempDirectory("sgcat2").toFile();
        try {
            File dir = writeTwinplaneWithShards(ext, twin);
            File sgPack = new File(dir, "experts_sg.bin");
            TernaryBodyPackTest.writeValidExpertPackFile(sgPack);
            TernaryBodyPackTest.writeValidLoraFile(new File(dir, "lora_sg.safetensors"));
            TernaryBodyPackTest.writeValidRouterFile(new File(dir, "router_sg.safetensors"));
            check(ModelCatalog.isInstalled(ext, twin) && ModelCatalog.isInstalled(ext, sg), "both installed (with shards)");
            ModelCatalog.deleteModelFiles(ext, twin);
            check(new File(dir, "model-00011-of-00011.safetensors").isFile() && sgPack.isFile(),
                    "shards and sinkguard pack survive a twinplane delete while sinkguard is installed");
            check(ModelCatalog.isInstalled(ext, sg), "sinkguard still installed after twinplane delete (with shards)");
            check(!ModelCatalog.isInstalled(ext, twin), "twinplane not installed after its delete, even with shards left");
            check(ModelCatalog.deleteModelFiles(ext, twin) == 0L, "a second twinplane delete frees nothing");
        } finally {
            deleteRecursively(ext);
        }

        // Twinplane alone (Sinkguard never installed): delete removes the whole folder, shards included.
        ext = Files.createTempDirectory("sgcat3").toFile();
        try {
            File dir = writeTwinplaneWithShards(ext, twin);
            check(ModelCatalog.isInstalled(ext, twin) && !ModelCatalog.isInstalled(ext, sg), "twinplane alone installed");
            long expected = ModelCatalog.deletableBytes(ext, twin);
            long freed = ModelCatalog.deleteModelFiles(ext, twin);
            check(expected > 0L && freed == expected, "twinplane-alone delete frees what deletableBytes reported");
            check(!dir.exists(), "twinplane-alone delete removes the whole folder, shards included");
            check(!ModelCatalog.isInstalled(ext, twin), "twinplane not installed after delete");
        } finally {
            deleteRecursively(ext);
        }
    }

    /** Writes a Twinplane install with base files and shards (index + last shard) into {@code ext}. */
    private static File writeTwinplaneWithShards(File ext, ModelCatalog.ModelEntry twin) throws Exception {
        File dir = new File(ext, twin.folder);
        check(dir.mkdirs(), "mkdir model folder");
        Files.write(new File(dir, "config.json").toPath(), "{}".getBytes(StandardCharsets.UTF_8));
        Files.write(new File(dir, "tokenizer.json").toPath(), "{}".getBytes(StandardCharsets.UTF_8));
        Files.write(new File(dir, "model.safetensors.index.json").toPath(), "{}".getBytes(StandardCharsets.UTF_8));
        Files.write(new File(dir, "model-00011-of-00011.safetensors").toPath(), new byte[4096]);
        TernaryBodyPackTest.writeValidExpertPackFile(new File(dir, "experts_ts.bin"));
        TernaryBodyPackTest.writeValidBodyFile(new File(dir, "body_ts.bin"));
        TernaryBodyPackTest.writeValidLoraFile(new File(dir, "lora_tw_r1.safetensors"));
        TernaryBodyPackTest.writeValidHereticFile(new File(dir, "heretic_experts.tshe"));
        return dir;
    }

    private static void testManifestParsingAndValidation() throws Exception {
        String shaA = "a".repeat(64);
        String shaB = "b".repeat(64);
        String shaC = "c".repeat(64);
        String valid = "{"
                + "\"schema\":1,"
                + "\"models\":["
                + "  {"
                + "    \"id\":\"qwen4-twinplane\","
                + "    \"name\":\"Qwen4 Twinplane\","
                + "    \"shortName\":\"Twinplane\","
                + "    \"description\":\"Best quality (~13 GB)\","
                + "    \"folder\":\"Qwen4-35B-A3B-Heretic-NVFP4\","
                + "    \"packKind\":\"twinplane\","
                + "    \"packFile\":\"experts_ts.bin\","
                + "    \"hereticEdit\":true,"
                + "    \"recommendedCacheMb\":0,"
                + "    \"minFreeBytes\":16000000000,"
                + "    \"repo\":\"matt/qwen4-twinplane\","
                + "    \"revision\":\"main\","
                + "    \"files\":["
                + "      {\"path\":\"config.json\",\"size\":100,\"sha256\":\"" + shaA + "\"},"
                + "      {\"path\":\"experts_ts.bin\",\"size\":200,\"sha256\":\"" + shaB + "\"}"
                + "    ]"
                + "  },"
                + "  {"
                + "    \"id\":\"qwen4-oneplane\","
                + "    \"name\":\"Qwen4 One-Plane (Phone)\","
                + "    \"shortName\":\"One-Plane\","
                + "    \"description\":\"Faster ~5.2 GB phone build\","
                + "    \"folder\":\"Qwen4-35B-A3B-OnePlane\","
                + "    \"packKind\":\"oneplane\","
                + "    \"packFile\":\"experts_oneplane.bin\","
                + "    \"hereticEdit\":false,"
                + "    \"recommendedCacheMb\":5300,"
                + "    \"minFreeBytes\":7500000000,"
                + "    \"repo\":\"matt/qwen4-oneplane\","
                + "    \"revision\":\"v1\","
                + "    \"requiresCap\":\"one_plane_pack\","
                + "    \"files\":["
                + "      {\"path\":\"config.json\",\"size\":100,\"sha256\":\"" + shaA + "\"},"
                + "      {\"path\":\"experts_oneplane.bin\",\"size\":400,\"sha256\":\"" + shaC + "\"}"
                + "    ]"
                + "  }"
                + "]}";

        List<ModelCatalog.ModelEntry> parsed = ModelCatalog.parseCatalogJson(valid);
        check(parsed.size() == 2, "parsed 2 models");
        ModelCatalog.ModelEntry m0 = parsed.get(0);
        ModelCatalog.ModelEntry m1 = parsed.get(1);
        check(m0.totalBytes == 300L && m0.hereticEdit && m0.recommendedCacheMb == 0, "m0 fields");
        check(m1.totalBytes == 500L && !m1.hereticEdit && m1.recommendedCacheMb == 5300, "m1 fields");
        check(shaB.equals(m0.manifestPackSha256()) && shaC.equals(m1.manifestPackSha256()), "manifest pack sha256");

        // Validation failures
        checkParseFails(valid.replace("\"Qwen4-35B-A3B-OnePlane\"", "\"Qwen4-35B-A3B-Heretic-NVFP4\""),
                "duplicate folder must fail (each model must have its own path)");
        checkParseFails(valid.replace("\"qwen4-oneplane\"", "\"qwen4-twinplane\""), "duplicate id must fail");
        checkParseFails(valid.replace("\"oneplane\"", "\"threeplane\""), "unknown packKind must fail");
        checkParseFails(valid.replace("experts_ts.bin", "../evil.bin"), "path traversal must fail");
        checkParseFails(valid.replace(shaA, "not-a-sha"), "bad sha256 must fail");
        checkParseFails(valid.replace("\"schema\":1", "\"schema\":9"), "unsupported schema must fail");
        checkParseFails(valid.replace("\"Qwen4-35B-A3B-OnePlane\"", "\".\""), "dot folder must fail");
        checkParseFails(valid.replace("\"Qwen4-35B-A3B-OnePlane\"", "\".hidden\""), "leading-dot folder must fail");
        checkParseFails(valid.replace("\"qwen4-oneplane\"", "\"qwen4__oneplane\""),
                "model id containing '__' must fail (breaks StateStore stem separator)");
    }

    private static void testOnePlaneForcedCapsAndHereticOff() throws Exception {
        String shaA = "a".repeat(64);
        String hostileOnePlane = "{"
                + "\"schema\":1,"
                + "\"models\":[{"
                + "  \"id\":\"qwen4-oneplane\","
                + "  \"name\":\"One-Plane\","
                + "  \"folder\":\"Qwen4-35B-A3B-OnePlane\","
                + "  \"packKind\":\"oneplane\","
                + "  \"packFile\":\"experts_oneplane.bin\","
                + "  \"hereticEdit\":true,"
                + "  \"requiresCap\":\"\","
                + "  \"recommendedCacheMb\":5300,"
                + "  \"files\":[{\"path\":\"experts_oneplane.bin\",\"size\":400,\"sha256\":\"" + shaA + "\"}]"
                + "}]}";
        List<ModelCatalog.ModelEntry> parsed = ModelCatalog.parseCatalogJson(hostileOnePlane);
        check(parsed.size() == 1, "parsed oneplane entry");
        ModelCatalog.ModelEntry e = parsed.get(0);
        check(!e.hereticEdit, "oneplane must force hereticEdit=false even if manifest sets true");
        check(EngineCaps.FLAG_ONE_PLANE_PACK.equals(e.requiresCap),
                "oneplane must force requiresCap=one_plane_pack even if manifest sets empty, got: " + e.requiresCap);
        check(ModelCatalog.visibleEntries(parsed, EngineCaps.DEFAULT).isEmpty(),
                "oneplane entry must remain hidden without one_plane_pack cap");
        check(ModelCatalog.visibleEntries(parsed, EngineCaps.parse("{\"one_plane_pack\":true}")).size() == 1,
                "oneplane entry visible when one_plane_pack=true");
    }

    private static void testFolderValidationAndSafeDelete() throws Exception {
        String[] badFolders = {"", ".", "..", ".hidden", ".git", "a/b", "a\\b", "../escape"};
        for (String bf : badFolders) {
            boolean failed = false;
            try {
                ModelDownloader.validateFolder(bf);
            } catch (Exception expected) {
                failed = true;
            }
            check(failed, "validateFolder must reject: " + bf);
        }

        // deleteModelFiles must refuse "." or any non-direct-child folder without touching sibling models
        File ext = Files.createTempDirectory("tf-safe-del").toFile();
        try {
            File sibling = new File(ext, "OtherModel");
            sibling.mkdirs();
            File sentinel = new File(sibling, "keep.bin");
            Files.write(sentinel.toPath(), new byte[]{1, 2, 3, 4});

            ModelCatalog.ModelEntry dotEntry = new ModelCatalog.ModelEntry(
                    "bad", "Bad", "Bad", "", ".",
                    ModelCatalog.PackKind.TWINPLANE, "experts_ts.bin",
                    false, 0, 0L, 0L, "", "", "", "", null, null);
            long freed = ModelCatalog.deleteModelFiles(ext, dotEntry);
            check(freed == 0L, "deleteModelFiles('.') must return 0");
            check(sentinel.isFile(), "deleteModelFiles('.') must NEVER delete sibling model files");
        } finally {
            deleteRecursively(ext);
        }
    }

    private static void testUrlValidationAndRedirects() throws Exception {
        // Allowed: blank, HTTPS public/private, and plain HTTP ONLY for private LAN ranges
        String[] allowed = {
                "",
                "http://192.168.1.50:8000/models.json",
                "http://10.0.0.5:8080/models",
                "http://172.16.0.10:8000",
                "http://172.31.255.1:9000",
                "http://100.64.1.2:8000",
                "http://127.0.0.1:8000",
                "http://[::1]:8000",
                "http://[fd12:3456::1]:8000",
                "http://brewtop:8000",
                "http://nas.local:8080",
                "https://huggingface.co",
                "https://example.org/models/models.json"
        };
        for (String u : allowed) {
            check(ModelCatalog.validateModelUrl(u, false) == null,
                    "expected valid URL: " + u + " -> " + ModelCatalog.validateModelUrl(u, false));
        }

        // Rejected: cleartext HTTP to public hosts, cloud metadata, bad schemes, credentials, fragments
        String[] rejected = {
                "http://huggingface.co/models.json",
                "http://example.com/models.json",
                "http://8.8.8.8:8000/models.json",
                "http://172.32.0.1:8000",
                "http://169.254.169.254/latest",
                "http://100.128.0.1:8000",
                "http://134744072:8000/models.json",
                "http://0:8000/models.json",
                "http://010.0.0.1:8000/models.json",
                "http://0x7f000001:8000/models.json",
                "http://127.1:8000/models.json",
                "http://[fe80::1]:8000/models.json",
                "file:///etc/passwd",
                "ftp://192.168.1.50/models.json",
                "http://user:pass@192.168.1.50:8000/models.json",
                "https://huggingface.co/a#frag"
        };
        for (String u : rejected) {
            check(ModelCatalog.validateModelUrl(u, false) != null, "expected rejected URL: " + u);
        }
        check(ModelCatalog.validateModelUrl("https://huggingface.co?foo=1", true) != null,
                "base URL must reject ?query");

        // Redirect hop safety
        URL httpsInit = new URL("https://example.org/models.json");
        check(ModelCatalog.validateManifestHop(httpsInit, new URL("http://192.168.1.50/models.json"), 1, false) != null,
                "HTTPS->HTTP downgrade must be rejected");
        URL lanInit = new URL("http://192.168.1.50:8000/models.json");
        check(ModelCatalog.validateManifestHop(lanInit, new URL("http://192.168.1.50:8000/v2/models.json"), 1, true) == null,
                "same-origin LAN redirect allowed");
        check(ModelCatalog.validateManifestHop(lanInit, new URL("http://8.8.8.8:8000/models.json"), 1, true) != null,
                "cleartext redirect to public IP refused");
        check(ModelCatalog.validateManifestHop(lanInit, new URL("http://192.168.1.50:9000/models.json"), 1, true) != null,
                "cross-port LAN redirect refused");
    }

    private static void testDnsResolutionPrivateLanGuard() throws Exception {
        // Pure IP checks: private IPv4, loopback, CGNAT, IPv6 ULA/loopback, IPv4-mapped private
        InetAddress priv10 = InetAddress.getByAddress("nas.local", new byte[]{10, 0, 0, 5});
        InetAddress priv172 = InetAddress.getByAddress("nas.local", new byte[]{(byte) 172, 16, 5, 1});
        InetAddress priv192 = InetAddress.getByAddress("nas.local", new byte[]{(byte) 192, (byte) 168, 1, 50});
        InetAddress privCgnat = InetAddress.getByAddress("nas.local", new byte[]{100, 64, 1, 2});
        InetAddress privLoop = InetAddress.getByAddress("localhost", new byte[]{127, 0, 0, 1});
        InetAddress privUla = InetAddress.getByAddress("nas.local", new byte[]{
                (byte) 0xfd, 0x12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1});
        InetAddress privMapped = InetAddress.getByAddress("nas.local", new byte[]{
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, (byte) 0xff, (byte) 0xff, (byte) 192, (byte) 168, 1, 5});

        check(ModelCatalog.isPrivateInetAddress(priv10), "10/8 private");
        check(ModelCatalog.isPrivateInetAddress(priv172), "172.16/12 private");
        check(ModelCatalog.isPrivateInetAddress(priv192), "192.168/16 private");
        check(ModelCatalog.isPrivateInetAddress(privCgnat), "100.64/10 private");
        check(ModelCatalog.isPrivateInetAddress(privLoop), "127/8 private");
        check(ModelCatalog.isPrivateInetAddress(privUla), "fc00::/7 private");
        check(ModelCatalog.isPrivateInetAddress(privMapped), "::ffff:192.168.1.5 private");

        // Non-private addresses must be rejected
        InetAddress pubDns = InetAddress.getByAddress("evil.local", new byte[]{8, 8, 8, 8});
        InetAddress metaAws = InetAddress.getByAddress("meta.local", new byte[]{(byte) 169, (byte) 254, (byte) 169, (byte) 254});
        InetAddress zeroIp = InetAddress.getByAddress("zero.local", new byte[]{0, 0, 0, 0});
        InetAddress linkLocal6 = InetAddress.getByAddress("ll.local", new byte[]{
                (byte) 0xfe, (byte) 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1});
        InetAddress pubMapped = InetAddress.getByAddress("evil.local", new byte[]{
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, (byte) 0xff, (byte) 0xff, 8, 8, 8, 8});

        check(!ModelCatalog.isPrivateInetAddress(pubDns), "8.8.8.8 rejected");
        check(!ModelCatalog.isPrivateInetAddress(metaAws), "169.254.169.254 rejected");
        check(!ModelCatalog.isPrivateInetAddress(zeroIp), "0.0.0.0 rejected");
        check(!ModelCatalog.isPrivateInetAddress(linkLocal6), "fe80::1 rejected");
        check(!ModelCatalog.isPrivateInetAddress(pubMapped), "::ffff:8.8.8.8 rejected");

        // validateResolvedHostForHttp requires EVERY returned address to be private
        check(ModelCatalog.validateResolvedHostForHttp("nas.local", new InetAddress[]{priv192, privUla}) == null,
                "all-private resolution passes");
        check(ModelCatalog.validateResolvedHostForHttp("nas.local", new InetAddress[]{priv192, pubDns}) != null,
                "mixed private + public resolution must be rejected");
        check(ModelCatalog.validateResolvedHostForHttp("brewtop", new InetAddress[]{pubDns}) != null,
                "single-label host resolving to public IP must be rejected");
        check(ModelCatalog.validateResolvedHostForHttp("nas.local", new InetAddress[0]) != null,
                "empty resolution must be rejected");
    }

    private static void testLanAndHuggingFaceUrlResolution() throws Exception {
        ModelCatalog.ModelEntry one = new ModelCatalog.ModelEntry(
                ModelCatalog.ID_ONEPLANE, "Qwen4 One-Plane", "One-Plane", "",
                ModelCatalog.FOLDER_ONEPLANE, ModelCatalog.PackKind.ONEPLANE, ModelCatalog.PACK_ONEPLANE,
                false, 5300, 0L, 100L, "matt/qwen4-oneplane", "v1",
                EngineCaps.FLAG_ONE_PLANE_PACK, "Apache-2.0", null, null);
        ModelDownloader.ManifestFile pf = new ModelDownloader.ManifestFile(ModelCatalog.PACK_ONEPLANE, 100L, "a".repeat(64));

        // Deriving file base URL from Manifest URL parent directory
        String derived = ModelCatalog.effectiveBaseUrl("", "http://192.168.1.50:8000/models.json");
        check("http://192.168.1.50:8000".equals(derived), "derived LAN base: " + derived);

        // LAN HTTP folder layout
        String lanUrl = ModelCatalog.resolveDownloadUrl(one, pf, derived);
        check("http://192.168.1.50:8000/Qwen4-35B-A3B-OnePlane/experts_oneplane.bin".equals(lanUrl),
                "LAN file URL: " + lanUrl);

        // Switching to Hugging Face works with only a URL change (bare host, repo path, or full resolve path)
        String hfBare = ModelCatalog.resolveDownloadUrl(one, pf, "https://huggingface.co");
        check("https://huggingface.co/matt/qwen4-oneplane/resolve/v1/experts_oneplane.bin".equals(hfBare),
                "HF bare host URL: " + hfBare);
        String hfRepo = ModelCatalog.resolveDownloadUrl(one, pf, "https://huggingface.co/matt/qwen4-oneplane");
        check("https://huggingface.co/matt/qwen4-oneplane/resolve/v1/experts_oneplane.bin".equals(hfRepo),
                "HF repo base URL: " + hfRepo);
        String hfResolve = ModelCatalog.resolveDownloadUrl(one, pf, "https://huggingface.co/matt/qwen4-oneplane/resolve/abc123");
        check("https://huggingface.co/matt/qwen4-oneplane/resolve/abc123/experts_oneplane.bin".equals(hfResolve),
                "HF resolve base URL: " + hfResolve);
    }

    private static void testSingleAndDualModelInstallsAndPerModelSettings() throws Exception {
        File ext = Files.createTempDirectory("tf-model-mgr").toFile();
        try {
            List<ModelCatalog.ModelEntry> defaults = ModelCatalog.defaultEntries();
            ModelCatalog.ModelEntry twin = ModelCatalog.findById(defaults, ModelCatalog.ID_TWINPLANE);
            ModelCatalog.ModelEntry one = ModelCatalog.findById(defaults, ModelCatalog.ID_ONEPLANE);
            EngineCaps capsAll = EngineCaps.parse("{\"one_plane_pack\":true}");

            check(!ModelCatalog.isInstalled(ext, twin) && !ModelCatalog.isInstalled(ext, one), "initially none installed");

            // Install ONLY One-Plane -> valid standalone install!
            File oneDir = ModelCatalog.modelDir(ext, one);
            oneDir.mkdirs();
            Files.write(new File(oneDir, "config.json").toPath(), "{}".getBytes(StandardCharsets.UTF_8));
            Files.write(new File(oneDir, "tokenizer.json").toPath(), "{}".getBytes(StandardCharsets.UTF_8));
            Files.write(new File(oneDir, ModelCatalog.PACK_ONEPLANE).toPath(), new byte[]{1, 2, 3, 4});
            check(ModelCatalog.isInstalled(ext, one), "one-plane alone is a valid install");
            check(ModelCatalog.ID_ONEPLANE.equals(ModelCatalog.resolveActiveModel(defaults, "", ext, capsAll).id),
                    "active model auto-picks sole installed one-plane");

            // Per-model pack resolution: one-plane finds its pack and never falls back to twinplane fallback
            File fakeTwinFallback = new File(ext, "fallback_experts_ts.bin");
            Files.write(fakeTwinFallback.toPath(), new byte[]{9, 9, 9});
            check(new File(oneDir, ModelCatalog.PACK_ONEPLANE).equals(
                    EngineSetup.resolveModelPack(one, oneDir, fakeTwinFallback)), "one-plane resolves its own pack");
            check(EngineSetup.resolveModelPack(one, new File(ext, "empty"), fakeTwinFallback) == null,
                    "one-plane must not fall back to twinplane pack");
            check(fakeTwinFallback.equals(EngineSetup.resolveModelPack(twin, new File(ext, "empty"), fakeTwinFallback)),
                    "twinplane still allows legacy fallback");

            // Ternary body pack gating: strictly model-folder only, header-verified, and gated by catalog bodyFile
            File bodyFile = new File(oneDir, EngineSetup.TERNARY_BODY_PACK_NAME);
            TernaryBodyPackTest.writeValidBodyFile(bodyFile);
            check(bodyFile.equals(EngineSetup.resolveTernaryBodyPack(twin, oneDir)),
                    "twinplane built-in entry declares body_ts.bin and resolves valid body");
            check(EngineSetup.resolveTernaryBodyPack(one, oneDir) == null,
                    "one-plane must not pick up body_ts.bin without catalog bodyFile");
            ModelCatalog.ModelEntry ternaryBodyModel = new ModelCatalog.ModelEntry(
                    "qwen4-ternary-body", "Qwen4 Ternary Body", "Ternary", "",
                    "Qwen4-Ternary", ModelCatalog.PackKind.TWINPLANE, ModelCatalog.PACK_TWINPLANE,
                    EngineSetup.TERNARY_BODY_PACK_NAME, true, 0, 0L, 0L, "", "", "",
                    "Apache-2.0", null, null);
            check(bodyFile.equals(EngineSetup.resolveTernaryBodyPack(ternaryBodyModel, oneDir)),
                    "catalog entry with bodyFile resolves body_ts.bin in model dir");
            check(EngineSetup.resolveTernaryBodyPack(ternaryBodyModel, new File(ext, "empty")) == null,
                    "catalog entry with bodyFile returns null when absent from model dir");

            // Attention adapter: manifest loraFile resolves exact verified file; undeclared entry auto-detects standard names
            File loraFile = new File(oneDir, "sinkguard_attn_lora.safetensors");
            TernaryBodyPackTest.writeValidLoraFile(loraFile);
            ModelCatalog.ModelEntry loraModel = new ModelCatalog.ModelEntry(
                    "qwen4-lora", "Qwen4 LoRA", "LoRA", "",
                    "Qwen4-LoRA", ModelCatalog.PackKind.TWINPLANE, ModelCatalog.PACK_TWINPLANE,
                    EngineSetup.TERNARY_BODY_PACK_NAME, "sinkguard_attn_lora.safetensors",
                    true, 0, 0L, 0L, "", "", "", "Apache-2.0", null, null);
            check(loraFile.equals(EngineSetup.resolveLoraAdapter(loraModel, oneDir)),
                    "catalog entry with loraFile resolves exact adapter file");
            check(EngineSetup.resolveLoraAdapter(loraModel, new File(ext, "empty")) == null,
                    "catalog entry with loraFile returns null when file missing");
            check(EngineSetup.resolveLoraAdapter(twin, oneDir) == null,
                    "custom-named adapter not auto-picked when twinplane declares lora_tw_r1.safetensors");
            File stdLora = new File(oneDir, EngineSetup.LORA_ADAPTER_NAME);
            TernaryBodyPackTest.writeValidLoraFile(stdLora);
            check(stdLora.equals(EngineSetup.resolveLoraAdapter(one, oneDir)),
                    "entry without loraFile auto-detects verified lora_adapter.safetensors when present");
            check(loraFile.equals(EngineSetup.resolveLoraAdapter(loraModel, oneDir)),
                    "manifest loraFile takes precedence over standard adapter name");
            // Catalog JSON parsing of loraFile (valid & traversal rejected)
            String loraJson = "{\"schema\":1,\"models\":[{\"id\":\"sg-lora\",\"name\":\"SG\",\"folder\":\"SG\","
                    + "\"packKind\":\"twinplane\",\"packFile\":\"experts_ts.bin\","
                    + "\"bodyFile\":\"body_ts.bin\",\"loraFile\":\"sinkguard_attn_lora.safetensors\"}]}";
            List<ModelCatalog.ModelEntry> parsedLora = ModelCatalog.parseCatalogJson(loraJson);
            check(parsedLora.size() == 1 && "sinkguard_attn_lora.safetensors".equals(parsedLora.get(0).loraFile),
                    "parseCatalogJson must parse loraFile");
            boolean badLoraRejected = false;
            try {
                ModelCatalog.parseCatalogJson("{\"schema\":1,\"models\":[{\"id\":\"bad\",\"name\":\"Bad\",\"folder\":\"Bad\","
                        + "\"packKind\":\"twinplane\",\"packFile\":\"experts_ts.bin\",\"loraFile\":\"../evil.safetensors\"}]}");
            } catch (Exception expected) {
                badLoraRejected = true;
            }
            check(badLoraRejected, "parseCatalogJson must reject traversal in loraFile");
            stdLora.delete();
            loraFile.delete();

            // Per-model cache resolution (manifest default vs user override)
            check(EngineSetup.resolveModelCacheMb(-1, 5300) == 5300, "one-plane uses manifest 5300 MB");
            check(EngineSetup.resolveModelCacheMb(-1, 0) == 0, "twinplane uses auto picker");
            check(EngineSetup.resolveModelCacheMb(2048, 5300) == 2048, "per-model user override wins");
            check(EngineSetup.resolveModelCacheMb(0, 5300) == 0, "explicit auto override wins");

            // Delete removes model files cleanly
            long freed = ModelCatalog.deleteModelFiles(ext, one);
            check(freed > 0L && !ModelCatalog.isInstalled(ext, one), "delete removed one-plane");
        } finally {
            deleteRecursively(ext);
        }
    }

    private static void testStagedImportPackOnlyMergeIncompleteRefusalAndCrashRecovery() throws Exception {
        File ext = Files.createTempDirectory("tf-staged-import").toFile();
        try {
            ModelCatalog.ModelEntry twin = ModelCatalog.findById(ModelCatalog.defaultEntries(), ModelCatalog.ID_TWINPLANE);
            File destDir = ModelCatalog.modelDir(ext, twin);
            destDir.mkdirs();

            // Seed a full existing Twinplane install (config, tokenizer, dense weights, Heretic, draft head, old pack)
            Files.write(new File(destDir, "config.json").toPath(), "{\"ok\":true}".getBytes(StandardCharsets.UTF_8));
            Files.write(new File(destDir, "tokenizer.json").toPath(), "{}".getBytes(StandardCharsets.UTF_8));
            Files.write(new File(destDir, "model-00001-of-00011.safetensors").toPath(), "DENSE".getBytes(StandardCharsets.UTF_8));
            Files.write(new File(destDir, "heretic_experts_v1.tshe").toPath(), "HERETIC".getBytes(StandardCharsets.UTF_8));
            Files.write(new File(destDir, "draft_head.bin").toPath(), "DRAFT".getBytes(StandardCharsets.UTF_8));
            File oldPack = new File(destDir, twin.packFile);
            Files.write(oldPack.toPath(), "OLD_PACK_BYTES".getBytes(StandardCharsets.UTF_8));
            String oldSha = "1".repeat(64);
            ModelCatalog.writeVerifiedPackSha(destDir, oldPack, oldSha);
            check(ModelCatalog.isInstalled(ext, twin), "initial full install valid");

            // 1. Pack-only staged import: replaces ONLY experts_ts.bin and preserves every untouched file!
            File staging1 = new File(ext, twin.folder + ModelCatalog.IMPORT_STAGING_SUFFIX);
            staging1.mkdirs();
            Files.write(new File(staging1, twin.packFile).toPath(), "NEW_PACK_BYTES_V2".getBytes(StandardCharsets.UTF_8));
            check(ModelCatalog.willStagingFormInstalledModel(staging1, destDir, twin), "pack-only merge forms complete model");
            ModelCatalog.commitStagedImport(ext, twin, staging1, null);

            check(ModelCatalog.isInstalled(ext, twin), "still installed after pack-only import");
            check(new File(destDir, "config.json").isFile(), "config.json preserved");
            check(new File(destDir, "tokenizer.json").isFile(), "tokenizer.json preserved");
            check(new File(destDir, "model-00001-of-00011.safetensors").isFile(), "dense weights preserved");
            check(new File(destDir, "heretic_experts_v1.tshe").isFile(), "Heretic pack preserved");
            check(new File(destDir, "draft_head.bin").isFile(), "draft head preserved");
            check("NEW_PACK_BYTES_V2".equals(new String(Files.readAllBytes(new File(destDir, twin.packFile).toPath()), StandardCharsets.UTF_8)),
                    "pack replaced with new build");
            check(!new File(destDir, ModelCatalog.VERIFIED_PACK_MARKER).exists(),
                    "stale .tf_verified_pack must NOT carry over onto unverified replacement pack");
            check(!new File(ext, twin.folder + ModelCatalog.IMPORT_BACKUP_SUFFIX).exists(), "backup deleted after swap");
            check(!staging1.exists(), "staging moved into place");

            // 2. Incomplete import into an empty model folder must be refused (leaves no broken model folder)
            ModelCatalog.ModelEntry one = ModelCatalog.findById(ModelCatalog.defaultEntries(), ModelCatalog.ID_ONEPLANE);
            File oneDest = ModelCatalog.modelDir(ext, one);
            File stagingIncomplete = new File(ext, one.folder + ModelCatalog.IMPORT_STAGING_SUFFIX);
            stagingIncomplete.mkdirs();
            Files.write(new File(stagingIncomplete, one.packFile).toPath(), "PACK_ONLY_NO_CFG".getBytes(StandardCharsets.UTF_8));
            check(!ModelCatalog.willStagingFormInstalledModel(stagingIncomplete, oneDest, one),
                    "pack-only without existing config/tokenizer must not pass pre-check");
            boolean refused = false;
            try {
                ModelCatalog.commitStagedImport(ext, one, stagingIncomplete, null);
            } catch (Exception expected) {
                refused = true;
            }
            check(refused, "commitStagedImport must refuse incomplete model");
            check(!oneDest.exists(), "refused incomplete import must not create target folder");

            // 3. Startup crash recovery (N2): simulate crash after destDir -> .import.bak and partial carry-over
            // recorded in .import.moved (plus a brand-new unverified file in .import.tmp that must NOT pollute destDir!)
            File bakDir = new File(ext, twin.folder + ModelCatalog.IMPORT_BACKUP_SUFFIX);
            File tmpDir = new File(ext, twin.folder + ModelCatalog.IMPORT_STAGING_SUFFIX);
            File movedManifest = new File(ext, twin.folder + ModelCatalog.IMPORT_MOVED_SUFFIX);
            check(destDir.renameTo(bakDir), "simulate crash after destDir -> .import.bak");
            tmpDir.mkdirs();
            Files.write(movedManifest.toPath(), "config.json\n".getBytes(StandardCharsets.UTF_8));
            check(new File(bakDir, "config.json").renameTo(new File(tmpDir, "config.json")),
                    "simulate config.json carried over into .import.tmp before crash");
            Files.write(new File(tmpDir, "unwanted_new_file.bin").toPath(), new byte[]{9, 9});
            File junkStaging = new File(ext, one.folder + ModelCatalog.IMPORT_STAGING_SUFFIX);
            junkStaging.mkdirs();
            Files.write(new File(junkStaging, "partial.bin").toPath(), new byte[]{1, 2});

            boolean recovered = ModelCatalog.recoverInterruptedImports(ext);
            check(recovered, "recoverInterruptedImports reports restored backup");
            check(ModelCatalog.isInstalled(ext, twin), "model folder restored completely after crash");
            check(new File(destDir, "config.json").isFile(), "carried-over config.json recovered back into model dir");
            check(!new File(destDir, "unwanted_new_file.bin").exists(),
                    "only originally moved files are restored to backup, never unwanted staged files");
            check(!bakDir.exists() && !tmpDir.exists() && !movedManifest.exists() && !junkStaging.exists(),
                    "all .import.bak, .import.tmp, and .import.moved leftovers cleaned up");
        } finally {
            deleteRecursively(ext);
        }
    }

    private static void testPackHashDiskFingerprintVsVerifiedSha() throws Exception {
        File dir = Files.createTempDirectory("tf-pack-hash").toFile();
        try {
            String pinnedSha = "f".repeat(64);
            List<ModelDownloader.ManifestFile> files = java.util.Collections.singletonList(
                    new ModelDownloader.ManifestFile("experts_oneplane.bin", 16L, pinnedSha));
            ModelCatalog.ModelEntry entry = new ModelCatalog.ModelEntry(
                    ModelCatalog.ID_ONEPLANE, "One-Plane", "One-Plane", "",
                    ModelCatalog.FOLDER_ONEPLANE, ModelCatalog.PackKind.ONEPLANE, "experts_oneplane.bin",
                    false, 5300, 0L, 16L, "", "", EngineCaps.FLAG_ONE_PLANE_PACK, "", files, null);

            File pack = new File(dir, "experts_oneplane.bin");
            Files.write(pack.toPath(), "BUILD_ONE_WEIGHT".getBytes(StandardCharsets.UTF_8));
            // Without verified marker (e.g. adb push or unverified import), computePackHash MUST hash the live disk file
            String h1 = ModelCatalog.computePackHash(dir, entry);
            check(!pinnedSha.substring(0, 16).equals(h1),
                    "unverified disk file must use fastFileFingerprint, not manifest sha256");

            // Replacing the pack file in place changes the pack hash (different weights -> different state key!)
            Files.write(pack.toPath(), "BUILD_TWO_WEIGHT_LONGER".getBytes(StandardCharsets.UTF_8));
            String h2 = ModelCatalog.computePackHash(dir, entry);
            check(!h1.equals(h2), "re-imported pack with different contents must produce a new pack hash");

            // When downloader/verified import writes the verified marker, computePackHash uses the verified SHA prefix
            long origMtime = pack.lastModified();
            ModelCatalog.writeVerifiedPackSha(dir, pack, pinnedSha);
            String hVerified = ModelCatalog.computePackHash(dir, entry);
            check(pinnedSha.substring(0, 16).equals(hVerified),
                    "verified marker matching live file uses verified sha256 prefix, got " + hVerified);

            // N3: Replacing with a DIFFERENT same-size file AND resetting mtime must STILL invalidate the marker!
            byte[] sameLenDifferent = "DIFFERENT_WEIGHT_LONGER".getBytes(StandardCharsets.UTF_8);
            check(sameLenDifferent.length == pack.length(), "same-size replacement setup");
            Files.write(pack.toPath(), sameLenDifferent);
            pack.setLastModified(origMtime);
            String hAfterSameSizeResetMtime = ModelCatalog.computePackHash(dir, entry);
            check(!pinnedSha.substring(0, 16).equals(hAfterSameSizeResetMtime),
                    "same-size replacement with reset mtime must invalidate .tf_verified_pack via head/tail sample");
            check(!h2.equals(hAfterSameSizeResetMtime), "different bytes produce distinct pack hash");
        } finally {
            deleteRecursively(dir);
        }
    }

    private static void testStateKeyingPreservedAcrossSwitchAndModelDelete() throws Exception {
        File filesDir = Files.createTempDirectory("tf-model-states").toFile();
        try {
            String chat1 = "1700000000001";
            String hTwin = "aaaa111122223333";
            String hOne = "bbbb444455556666";

            // Save Twinplane state for chat1
            File tmpTwin = StateStore.tempFile(filesDir, chat1, ModelCatalog.ID_TWINPLANE, hTwin);
            Files.write(tmpTwin.toPath(), new byte[]{1, 2, 3, 4, 5});
            StateStore.Meta metaTwin = new StateStore.Meta(
                    "qwen4-twinplane:twinplane:aaaa/q4", "build1", 4096, 2000, System.currentTimeMillis(),
                    ModelCatalog.ID_TWINPLANE, hTwin);
            check(StateStore.commitTempWithMeta(filesDir, chat1, ModelCatalog.ID_TWINPLANE, hTwin, metaTwin, null),
                    "committed twinplane state");

            // Save One-Plane state for the SAME chat1 (Matt's rule: both models keep their own saved readings!)
            File tmpOne = StateStore.tempFile(filesDir, chat1, ModelCatalog.ID_ONEPLANE, hOne);
            Files.write(tmpOne.toPath(), new byte[]{6, 7, 8, 9, 10, 11});
            StateStore.Meta metaOne = new StateStore.Meta(
                    "qwen4-oneplane:oneplane:bbbb/q4", "build1", 4096, 2000, System.currentTimeMillis(),
                    ModelCatalog.ID_ONEPLANE, hOne);
            check(StateStore.commitTempWithMeta(filesDir, chat1, ModelCatalog.ID_ONEPLANE, hOne, metaOne, null),
                    "committed oneplane state for same chat");

            // Both coexist and verify independently under their own model key
            check(StateStore.hasState(filesDir, chat1, ModelCatalog.ID_TWINPLANE, hTwin), "twinplane state present");
            check(StateStore.hasState(filesDir, chat1, ModelCatalog.ID_ONEPLANE, hOne), "oneplane state present");
            check(StateStore.count(filesDir) == 2, "2 distinct model-keyed state files");
            check(StateStore.verifyOrDeleteMismatch(filesDir, chat1,
                    "qwen4-twinplane:twinplane:aaaa/q4", "build1", 4096,
                    ModelCatalog.ID_TWINPLANE, hTwin), "twinplane verifies");
            check(StateStore.verifyOrDeleteMismatch(filesDir, chat1,
                    "qwen4-oneplane:oneplane:bbbb/q4", "build1", 4096,
                    ModelCatalog.ID_ONEPLANE, hOne), "oneplane verifies");

            // Verifying a different pack hash for Twinplane misses without deleting One-Plane's state
            check(!StateStore.verifyOrDeleteMismatch(filesDir, chat1,
                    "qwen4-twinplane:twinplane:cccc/q4", "build1", 4096,
                    ModelCatalog.ID_TWINPLANE, "cccc777788889999"), "wrong packHash misses");
            check(StateStore.hasState(filesDir, chat1, ModelCatalog.ID_ONEPLANE, hOne),
                    "oneplane state untouched when twinplane packHash mismatches");

            // Deleting/re-importing Twinplane deletes ONLY Twinplane's saved readings, preserving One-Plane's
            long freed = StateStore.deleteStatesForModel(filesDir, ModelCatalog.ID_TWINPLANE);
            check(freed == 5L, "deleted only twinplane's 5-byte state, got " + freed);
            check(!StateStore.hasState(filesDir, chat1, ModelCatalog.ID_TWINPLANE, hTwin), "twinplane state deleted");
            check(StateStore.hasState(filesDir, chat1, ModelCatalog.ID_ONEPLANE, hOne), "oneplane state preserved");

            // Deleting the chat itself removes all model-keyed states for that chat
            StateStore.delete(filesDir, chat1);
            check(!StateStore.hasState(filesDir, chat1, ModelCatalog.ID_ONEPLANE, hOne),
                    "chat delete removes remaining model-keyed state");
            check(StateStore.count(filesDir) == 0, "all states removed");
        } finally {
            deleteRecursively(filesDir);
        }
    }

    private static void testCachedManifestLoadEntries() throws Exception {
        File filesDir = Files.createTempDirectory("tf-manifest-cache").toFile();
        try {
            String shaA = "a".repeat(64);
            String m1 = "{\"schema\":1,\"models\":[{\"id\":\"m1\",\"name\":\"Model One\",\"folder\":\"M1\","
                    + "\"packKind\":\"twinplane\",\"packFile\":\"experts_ts.bin\","
                    + "\"files\":[{\"path\":\"experts_ts.bin\",\"size\":10,\"sha256\":\"" + shaA + "\"}]}]}";
            ModelCatalog.saveCachedManifest(filesDir, m1);
            List<ModelCatalog.ModelEntry> first = ModelCatalog.loadEntries(filesDir);
            List<ModelCatalog.ModelEntry> second = ModelCatalog.loadEntries(filesDir);
            check(first == second, "repeated loadEntries on unchanged manifest must return cached list");
            check(first.size() == 1 && "m1".equals(first.get(0).id), "cached entry m1");

            String m2 = "{\"schema\":1,\"models\":[{\"id\":\"m2\",\"name\":\"Model Two\",\"folder\":\"M2\","
                    + "\"packKind\":\"twinplane\",\"packFile\":\"experts_ts.bin\","
                    + "\"files\":[{\"path\":\"experts_ts.bin\",\"size\":20,\"sha256\":\"" + shaA + "\"}]}]}";
            ModelCatalog.saveCachedManifest(filesDir, m2);
            List<ModelCatalog.ModelEntry> third = ModelCatalog.loadEntries(filesDir);
            check(third != first && third.size() == 1 && "m2".equals(third.get(0).id),
                    "saveCachedManifest invalidates cache and loads updated manifest");
        } finally {
            deleteRecursively(filesDir);
        }
    }

    private static void testActiveModelInSpeedFooter() {
        PerfStats.ReplyStats s = new PerfStats.ReplyStats(4781, 64608, true, 812, 14.2, 41.2f, "One-Plane");
        String footer = PerfStats.formatReplyFooter(s);
        check("Read 4,781 tokens at 74 tok/s (NPU) · wrote 812 at 14.2 tok/s · peak 41 °C · One-Plane".equals(footer),
                "footer with active model: " + footer);
        JSONObject j = s.toJson();
        check(j != null && "One-Plane".equals(j.optString("model")), "model persisted in perf JSON");
        PerfStats.ReplyStats reloaded = PerfStats.ReplyStats.fromJson(j);
        check(reloaded != null && footer.equals(PerfStats.formatReplyFooter(reloaded)),
                "reloaded footer preserves active model");
    }

    private static void deleteRecursively(File f) {
        if (f == null || !f.exists()) return;
        File[] kids = f.listFiles();
        if (kids != null) for (File k : kids) deleteRecursively(k);
        f.delete();
    }
}
