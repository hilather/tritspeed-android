package com.thinkoff.tensorfold;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;

/**
 * Unit tests for manifest schema 1 and schema 2 (mixed-repo overrides, validation, and shipped manifest).
 */
public final class ManifestSchemaTest {
    private static void check(boolean ok, String what) {
        if (!ok) throw new AssertionError(what);
    }

    private static void checkFails(String json, String what) {
        try {
            ModelDownloader.parseManifest(json);
            throw new AssertionError("Expected failure: " + what);
        } catch (Exception expected) {
            // ok
        }
    }

    public static void main(String[] args) throws Exception {
        String s1 = "{"
                + "\"schema\":1,"
                + "\"name\":\"Stock Model\","
                + "\"folder\":\"Qwen4-Stock\","
                + "\"repo\":\"RadixArk/Qwen4-35B-A3B-NVFP4\","
                + "\"revision\":\"7d83fac3c8f038eebf69d6373e332853fb5001a7\","
                + "\"totalBytes\":100,"
                + "\"files\":["
                + "{\"path\":\"config.json\",\"size\":100,\"sha256\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"}"
                + "]}";
        ModelDownloader.Manifest m1 = ModelDownloader.parseManifest(s1);
        check(m1.schema == 1, "schema 1");
        check("Qwen4-Stock".equals(m1.folder), "folder");
        check(m1.fileUrl(m1.files.get(0)).equals(
                "https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/resolve/7d83fac3c8f038eebf69d6373e332853fb5001a7/config.json"),
                "schema 1 url: " + m1.fileUrl(m1.files.get(0)));

        String s2 = "{"
                + "\"schema\":2,"
                + "\"name\":\"Heretic Mixed\","
                + "\"folder\":\"Qwen4-35B-A3B-Heretic-NVFP4\","
                + "\"repo\":\"yanauto/Qwen4-35B-A3B-Heretic-NVFP4\","
                + "\"revision\":\"839340506dfd6c3dbfe0c9fdee2cc3704e011528\","
                + "\"totalBytes\":300,"
                + "\"files\":["
                + "{\"path\":\"config.json\",\"size\":100,\"sha256\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"},"
                + "{\"path\":\"model-00001-of-00011.safetensors\",\"size\":200,\"sha256\":\"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\","
                + "\"repo\":\"matt/qwen4-ple4\",\"revision\":\"deadbeef1234\"}"
                + "]}";
        ModelDownloader.Manifest m2 = ModelDownloader.parseManifest(s2);
        check(m2.schema == 2, "schema 2");
        check(m2.fileUrl(m2.files.get(0)).equals(
                "https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic-NVFP4/resolve/839340506dfd6c3dbfe0c9fdee2cc3704e011528/config.json"),
                "plain file url");
        check(m2.fileUrl(m2.files.get(1)).equals(
                "https://huggingface.co/matt/qwen4-ple4/resolve/deadbeef1234/model-00001-of-00011.safetensors"),
                "overridden file url: " + m2.fileUrl(m2.files.get(1)));

        // Validation failures
        checkFails(s2.replace("matt/qwen4-ple4", "../evil/repo"), "traversal repo");
        checkFails(s2.replace("matt/qwen4-ple4", "onlyone"), "repo without slash");
        checkFails(s2.replace("matt/qwen4-ple4", "a/b/c"), "repo with extra slash");
        checkFails(s2.replace("deadbeef1234", "../../main"), "traversal revision");
        checkFails(s2.replace("config.json", "../secret.json"), "traversal path");
        checkFails(s2.replace("Qwen4-35B-A3B-Heretic-NVFP4", "../outside"), "traversal folder");
        checkFails(s2.replace("Qwen4-35B-A3B-Heretic-NVFP4", "."), "dot folder must fail");
        checkFails(s2.replace("Qwen4-35B-A3B-Heretic-NVFP4", ".hidden"), "leading-dot folder must fail");
        checkFails(s2.replace("\"schema\":2", "\"schema\":3"), "unsupported schema 3");
        checkFails(s2.replace("\"schema\":2", "\"schema\":1"), "override in schema 1 rejected");

        // Verify shipped manifest asset
        String shippedPath = args.length > 0 ? args[0] : "app/src/main/assets/qwen4.manifest.json";
        String shippedJson = new String(Files.readAllBytes(Paths.get(shippedPath)), StandardCharsets.UTF_8);
        ModelDownloader.Manifest shipped = ModelDownloader.parseManifest(shippedJson);
        check(shipped.schema == 2, "shipped schema 2");
        check("yanauto/Qwen4-35B-A3B-Heretic-NVFP4".equals(shipped.repo), "shipped repo");
        check("839340506dfd6c3dbfe0c9fdee2cc3704e011528".equals(shipped.revision), "shipped rev");
        check("Qwen4-35B-A3B-Heretic-NVFP4".equals(shipped.folder), "shipped folder");
        check(shipped.files.size() == 26, "shipped 26 files");
        long sum = 0;
        for (ModelDownloader.ManifestFile f : shipped.files) {
            check(f.sha256.matches("[0-9a-f]{64}"), "valid sha256 for " + f.path);
            sum += f.size;
        }
        check(sum == shipped.totalBytes, "totalBytes matches sum");

        // 5. Custom local-network / LAN download URL validation and resolution
        String[] allowedCustom = {
                "",
                "http://192.168.1.50:8000",
                "http://192.168.1.50:8000/Qwen4-35B-A3B-Heretic-NVFP4/",
                "http://10.0.0.5:8080/models",
                "http://172.16.0.10/qwen4",
                "http://100.64.1.2:9000/qwen4",
                "http://127.0.0.1:8000",
                "http://[::1]:8000/model",
                "https://nas.local/models/heretic"
        };
        for (String u : allowedCustom) {
            check(ModelDownloader.validateCustomBaseUrl(u) == null,
                    "Expected valid custom base URL: " + u + " got " + ModelDownloader.validateCustomBaseUrl(u));
        }
        String[] badCustom = {
                "file:///etc/passwd",
                "ftp://192.168.1.50/model",
                "http://user:pass@192.168.1.50:8000/model",
                "http://192.168.1.50:8000/model?token=1",
                "http://192.168.1.50:8000/model#frag",
                "http://192.168.1.50:8000/bad path"
        };
        for (String u : badCustom) {
            check(ModelDownloader.validateCustomBaseUrl(u) != null, "Expected invalid custom base URL: " + u);
        }

        ModelDownloader.ManifestFile nested = new ModelDownloader.ManifestFile("tokenizer-compat/tokenizer.json", 10, "a".repeat(64));
        check("http://192.168.1.50:8000/qwen4/tokenizer-compat/tokenizer.json".equals(
                ModelDownloader.resolveFileUrl(shipped, nested, "http://192.168.1.50:8000/qwen4///")),
                "custom URL resolution failed");
        check(shipped.fileUrl(nested).equals(ModelDownloader.resolveFileUrl(shipped, nested, "")),
                "blank custom URL must fall back to Hugging Face");

        // 6. Redirect-hop security checks for both custom LAN sources and Hugging Face
        java.net.URL lanInit = new java.net.URL("http://192.168.1.50:8000/qwen4/config.json");
        check(ModelDownloader.validateRedirectHop(lanInit, new java.net.URL("http://192.168.1.50:8000/v2/config.json"), 1, true) == null,
                "same-origin LAN redirect should pass");
        check(ModelDownloader.validateRedirectHop(lanInit, new java.net.URL("http://192.168.1.50:8765/admin"), 1, true) != null,
                "cross-port LAN redirect must be refused");
        check(ModelDownloader.validateRedirectHop(lanInit, new java.net.URL("http://169.254.169.254/latest"), 1, true) != null,
                "cross-host LAN redirect must be refused");
        check(ModelDownloader.validateRedirectHop(lanInit, new java.net.URL("file:///etc/passwd"), 1, true) != null,
                "file:// redirect must be refused");
        check(ModelDownloader.validateRedirectHop(lanInit, new java.net.URL("http://u:p@192.168.1.50:8000/a"), 1, true) != null,
                "credentialed redirect must be refused");
        java.net.URL httpsMirror = new java.net.URL("https://nas.local/qwen4/config.json");
        check(ModelDownloader.validateRedirectHop(httpsMirror, new java.net.URL("http://nas.local/qwen4/config.json"), 1, true) != null,
                "HTTPS->HTTP downgrade on custom source must be refused");
        java.net.URL hfInit = new java.net.URL("https://huggingface.co/yanauto/Qwen4/resolve/abc/config.json");
        check(ModelDownloader.validateRedirectHop(hfInit, new java.net.URL("https://cdn-lfs.hf.co/blob"), 1, false) == null,
                "HF HTTPS CDN redirect should pass");
        check(ModelDownloader.validateRedirectHop(hfInit, new java.net.URL("http://cdn-lfs.hf.co/blob"), 1, false) != null,
                "HF non-HTTPS redirect must be refused");

        System.out.println("ManifestSchemaTest: ok (schema 1, schema 2, validation, custom LAN URL & redirects, and shipped Heretic manifest verified)");
    }
}
