package com.thinkoff.tensorfold;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * JVM unit tests for default-on P953 ternary body, LoRA, router, and Heretic pack resolution
 * across Twinplane, Sinkguard, and One-Plane:
 *  - Built-in Twinplane & Sinkguard defaults (and One-Plane unchanged)
 *  - Presence/absence matrix for every declared file + clear one-line status strings
 *  - Never falls back to /data/local/tmp
 *  - PR 72 Advanced off switches (body, LoRA, router, Heretic edit, experts-only)
 *  - Manifest overrides (bodyFile, loraFile, routerFile, hereticFile, hereticEdit)
 *  - Strict pre-load verification (TFVTSBD1 v2 body header, PEFT LoRA tensor names/shapes/scale,
 *    router override shapes/dtypes, Heretic .tshe header) refusing mismatches cleanly
 *  - Exact TF_PACK startup log line formatting
 *  - Optional on-demand SHA-256 verification via ModelCheck.verifyAndHashModelFiles
 */
public final class TernaryBodyPackTest {
    private static void check(boolean cond, String msg) {
        if (!cond) throw new AssertionError(msg);
    }

    public static void main(String[] args) throws Exception {
        testTwinplaneFullAndMissingMatrix();
        testSinkguardFullAndMissingMatrix();
        testOnePlaneUnchanged();
        testAdvancedOffSwitchesAndOverrides();
        testManifestOverridesAndValidation();
        testNoTmpFallback();
        testBadBodyHeadersRefused();
        testBadLoraHeadersAndShapesRefused();
        testValidLoraAlphaAndConfigGeometry();
        testBadRouterAndHereticRefused();
        testOnDemandLocalPackHashVerification();
        System.out.println("TernaryBodyPackTest ok");
    }

    // ---------- Synthetic valid fixture writers (shared with ModelCatalogTest) ----------

    static void writeValidBodyFile(File dst) throws IOException {
        writeSyntheticBodyFile(dst, "TFVTSBD1", 2, 4096, 1, 1,
                4096L, 4096L + 24L, 4096L + 24L + 80L, 16L, 8192L, 8192L + 4096L, 8192L + 4096L);
    }

    static void writeSyntheticBodyFile(File dst, String magic, int version, int alignment,
                                       int nSigns, int nMatrices,
                                       long signsOff, long indexOff, long namesOff, long namesBytes,
                                       long dataOff, long declaredFileBytes, long actualFileBytes) throws IOException {
        byte[] buf = new byte[(int) actualFileBytes];
        ByteBuffer bb = ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN);
        byte[] mag = magic.getBytes(StandardCharsets.US_ASCII);
        System.arraycopy(mag, 0, buf, 0, Math.min(8, mag.length));
        bb.putInt(8, version);
        bb.putInt(12, alignment);
        bb.putInt(16, nSigns);
        bb.putInt(20, nMatrices);
        bb.putLong(24, signsOff);
        bb.putLong(32, indexOff);
        bb.putLong(40, namesOff);
        bb.putLong(48, namesBytes);
        bb.putLong(56, dataOff);
        bb.putLong(64, declaredFileBytes);
        Files.write(dst.toPath(), buf);
    }

    static void writeValidExpertPackFile(File dst) throws IOException {
        int totalBytes = 8192;
        byte[] buf = new byte[totalBytes];
        ByteBuffer bb = ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN);
        byte[] mag = "TFVTSPK1".getBytes(StandardCharsets.US_ASCII);
        System.arraycopy(mag, 0, buf, 0, 8);
        bb.putInt(8, 1);     // version
        bb.putInt(12, 41);   // n_layers
        bb.putInt(16, 256);  // n_experts
        bb.putInt(20, 2048); // d_model
        bb.putInt(24, 512);  // d_ff
        bb.putInt(28, 4096); // align
        bb.putLong(32, 4096L);
        bb.putLong(40, 24L);
        bb.putLong(48, 8192L);
        bb.putLong(56, totalBytes);
        Files.write(dst.toPath(), buf);
    }

    static void writeValidLoraFile(File dst) throws IOException {
        // Layer 0 (linear_attention): shared_expert.gate_proj + linear_attn.out_proj + linear_attn.in_proj_z
        // Layer 3 (full_attention): self_attn.o_proj
        // Rank 1 BF16 keeps fixture compact while checking real Qwen4 dimensions (2048/512/4096).
        long off = 0L;
        StringBuilder hdr = new StringBuilder();
        hdr.append("{\"__metadata__\":{\"effective_scale\":\"1.0\"}");
        off = appendTensor(hdr, "model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_A", "BF16", 1, 2048, off, 2);
        off = appendTensor(hdr, "model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_B", "BF16", 512, 1, off, 2);
        off = appendTensor(hdr, "model.language_model.layers.0.linear_attn.out_proj.lora_A", "BF16", 1, 4096, off, 2);
        off = appendTensor(hdr, "model.language_model.layers.0.linear_attn.out_proj.lora_B", "BF16", 2048, 1, off, 2);
        off = appendTensor(hdr, "model.language_model.layers.0.linear_attn.in_proj_z.lora_A", "BF16", 1, 2048, off, 2);
        off = appendTensor(hdr, "model.language_model.layers.0.linear_attn.in_proj_z.lora_B", "BF16", 4096, 1, off, 2);
        off = appendTensor(hdr, "model.language_model.layers.3.self_attn.o_proj.lora_A", "BF16", 1, 4096, off, 2);
        off = appendTensor(hdr, "model.language_model.layers.3.self_attn.o_proj.lora_B", "BF16", 2048, 1, off, 2);
        hdr.append("}");
        writeSafetensors(dst, hdr.toString(), (int) off);
    }

    static void writeValidRouterFile(File dst) throws IOException {
        long bytes = 256L * 2048L * 2L; // 1 layer BF16 [256, 2048]
        String hdr = "{\"model.language_model.layers.0.mlp.gate.weight\":"
                + "{\"dtype\":\"BF16\",\"shape\":[256,2048],\"data_offsets\":[0," + bytes + "]}}";
        writeSafetensors(dst, hdr, (int) bytes);
    }

    static void writeValidHereticFile(File dst) throws IOException {
        byte[] buf = new byte[64];
        ByteBuffer bb = ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN);
        byte[] mag = "TSHE".getBytes(StandardCharsets.US_ASCII);
        System.arraycopy(mag, 0, buf, 0, 4);
        bb.putInt(4, 1);    // version
        bb.putInt(8, 8);    // start_layer
        bb.putInt(12, 34);  // end_layer
        bb.putInt(16, 2048);// n_embd
        bb.putInt(20, 3);   // rank
        bb.putInt(24, 256); // n_expert
        bb.putInt(28, 0);   // flags
        Files.write(dst.toPath(), buf);
    }

    private static long appendTensor(StringBuilder sb, String name, String dtype, int s0, int s1, long off, int elemBytes) {
        long next = off + (long) s0 * (long) s1 * elemBytes;
        sb.append(",\"").append(name).append("\":{\"dtype\":\"").append(dtype)
                .append("\",\"shape\":[").append(s0).append(",").append(s1)
                .append("],\"data_offsets\":[").append(off).append(",").append(next).append("]}");
        return next;
    }

    private static void writeSafetensors(File dst, String headerJson, int payloadBytes) throws IOException {
        byte[] hb = headerJson.getBytes(StandardCharsets.UTF_8);
        ByteArrayOutputStream bos = new ByteArrayOutputStream(8 + hb.length + payloadBytes);
        byte[] lb = new byte[8];
        ByteBuffer.wrap(lb).order(ByteOrder.LITTLE_ENDIAN).putLong(hb.length);
        bos.write(lb);
        bos.write(hb);
        bos.write(new byte[payloadBytes]);
        Files.write(dst.toPath(), bos.toByteArray());
    }

    private static void deleteRecursively(File f) {
        if (f == null || !f.exists()) return;
        File[] kids = f.listFiles();
        if (kids != null) for (File k : kids) deleteRecursively(k);
        f.delete();
    }

    // ---------- Tests ----------

    private static void testTwinplaneFullAndMissingMatrix() throws Exception {
        File dir = Files.createTempDirectory("tf-twin-matrix").toFile();
        try {
            ModelCatalog.ModelEntry twin = ModelCatalog.findById(ModelCatalog.defaultEntries(), ModelCatalog.ID_TWINPLANE);
            check(twin != null, "twinplane built-in entry exists");

            File pack = new File(dir, ModelCatalog.PACK_TWINPLANE);
            File body = new File(dir, ModelCatalog.BODY_DEFAULT);
            File lora = new File(dir, ModelCatalog.LORA_TWINPLANE);
            File heretic = new File(dir, ModelCatalog.HERETIC_TWINPLANE);
            // Co-located Sinkguard files in the shared folder must never be picked up by Twinplane!
            File sgPack = new File(dir, ModelCatalog.PACK_SINKGUARD);
            File sgLora = new File(dir, ModelCatalog.LORA_SINKGUARD);
            File sgRouter = new File(dir, ModelCatalog.ROUTER_SINKGUARD);

            writeValidExpertPackFile(pack);
            writeValidBodyFile(body);
            writeValidLoraFile(lora);
            writeValidHereticFile(heretic);
            writeValidExpertPackFile(sgPack);
            writeValidLoraFile(sgLora);
            writeValidRouterFile(sgRouter);

            EngineSetup.PackResolution full = EngineSetup.resolvePack(twin, dir, false, true, Collections.emptyMap());
            check(full.expertPack != null && pack.equals(full.expertPack), "twinplane expert pack active");
            check(full.body.isOn() && full.body.fileBytes == body.length(), "twinplane body ON by default");
            check(full.lora.isOn() && lora.equals(full.lora.file), "twinplane LoRA ON by default");
            check(!full.router.isOn(), "twinplane must NOT pick up sinkguard router_sg.safetensors");
            check(full.edit.isOn() && full.editExpertsOnly, "twinplane Heretic edit ON with experts_only=1");

            String expectedLine = "TF_PACK model=qwen4-twinplane body=on body_bytes=" + body.length()
                    + " lora=lora_tw_r1.safetensors router=off edit=on experts_only=1";
            check(expectedLine.equals(full.formatLogLine()),
                    "unexpected twinplane TF_PACK line: " + full.formatLogLine());

            // Legacy router_override.safetensors (when explicitly placed) is verified & loaded on models with empty routerFile
            File legacyRouter = new File(dir, EngineSetup.ROUTER_OVERRIDE_FILE);
            writeValidRouterFile(legacyRouter);
            EngineSetup.PackResolution withLegacyRouter = EngineSetup.resolvePack(twin, dir, false, true, Collections.emptyMap());
            check(withLegacyRouter.router.isOn() && legacyRouter.equals(withLegacyRouter.router.file),
                    "twinplane with empty routerFile loads verified legacy router_override.safetensors when placed");
            legacyRouter.delete();

            // Missing body_ts.bin -> body off with exact required one-line status; other parts stay on
            body.delete();
            EngineSetup.PackResolution noBody = EngineSetup.resolvePack(twin, dir, false, true, Collections.emptyMap());
            check(!noBody.body.isOn() && noBody.body.status == EngineSetup.PartStatus.NOT_FOUND, "missing body -> NOT_FOUND");
            check("Ternary body: not found (body_ts.bin)".equals(noBody.body.oneLineStatus()),
                    "missing body status line: " + noBody.body.oneLineStatus());
            check(noBody.lora.isOn() && noBody.edit.isOn(), "other parts stay on when body missing");
            check(noBody.formatLogLine().contains("body=off body_bytes=0 lora=lora_tw_r1.safetensors router=off edit=on experts_only=1"),
                    "noBody TF_PACK line: " + noBody.formatLogLine());
            writeValidBodyFile(body);

            // Missing LoRA -> LoRA off with clear status; body and edit stay on
            lora.delete();
            EngineSetup.PackResolution noLora = EngineSetup.resolvePack(twin, dir, false, true, Collections.emptyMap());
            check(!noLora.lora.isOn() && noLora.lora.status == EngineSetup.PartStatus.NOT_FOUND, "missing LoRA -> NOT_FOUND");
            check("Attention adapter: not found (lora_tw_r1.safetensors)".equals(noLora.lora.oneLineStatus()),
                    "missing LoRA status: " + noLora.lora.oneLineStatus());
            check(noLora.body.isOn() && noLora.edit.isOn(), "body & edit stay on when LoRA missing");
            check(noLora.formatLogLine().contains("lora=off"), "noLora TF_PACK: " + noLora.formatLogLine());
            writeValidLoraFile(lora);

            // Missing Heretic edit -> edit off, experts_only=0; body and LoRA stay on
            heretic.delete();
            EngineSetup.PackResolution noEdit = EngineSetup.resolvePack(twin, dir, false, true, Collections.emptyMap());
            check(!noEdit.edit.isOn() && !noEdit.editExpertsOnly && noEdit.edit.status == EngineSetup.PartStatus.NOT_FOUND,
                    "missing Heretic -> NOT_FOUND");
            check("Heretic edit: not found (heretic_experts.tshe)".equals(noEdit.edit.oneLineStatus()),
                    "missing Heretic status: " + noEdit.edit.oneLineStatus());
            check(noEdit.formatLogLine().endsWith("edit=off experts_only=0"), "noEdit TF_PACK: " + noEdit.formatLogLine());
        } finally {
            deleteRecursively(dir);
        }
    }

    private static void testSinkguardFullAndMissingMatrix() throws Exception {
        File dir = Files.createTempDirectory("tf-sg-matrix").toFile();
        try {
            ModelCatalog.ModelEntry sg = ModelCatalog.findById(ModelCatalog.defaultEntries(), ModelCatalog.ID_SINKGUARD);
            check(sg != null, "sinkguard built-in entry exists");

            File pack = new File(dir, ModelCatalog.PACK_SINKGUARD);
            File body = new File(dir, ModelCatalog.BODY_SINKGUARD);
            File lora = new File(dir, ModelCatalog.LORA_SINKGUARD);
            File router = new File(dir, ModelCatalog.ROUTER_SINKGUARD);
            // Co-located Twinplane files & legacy router_override.safetensors must NOT interfere with Sinkguard
            File twinPack = new File(dir, ModelCatalog.PACK_TWINPLANE);
            File twinLora = new File(dir, ModelCatalog.LORA_TWINPLANE);
            File strayHeretic = new File(dir, ModelCatalog.HERETIC_TWINPLANE);
            File legacyRouter = new File(dir, EngineSetup.ROUTER_OVERRIDE_FILE);

            writeValidExpertPackFile(pack);
            writeValidBodyFile(body);
            writeValidLoraFile(lora);
            writeValidRouterFile(router);
            writeValidExpertPackFile(twinPack);
            writeValidLoraFile(twinLora);
            writeValidHereticFile(strayHeretic); // Even if present, Sinkguard must NOT load Heretic edit!
            writeValidRouterFile(legacyRouter);  // Sinkguard declares routerFile=router_sg.safetensors

            EngineSetup.PackResolution full = EngineSetup.resolvePack(sg, dir, false, true, Collections.emptyMap());
            check(full.expertPack != null && pack.equals(full.expertPack), "sinkguard expert pack active (experts_sg.bin)");
            check(full.body.isOn() && full.body.fileBytes == body.length(), "sinkguard body ON");
            check(full.lora.isOn() && lora.equals(full.lora.file), "sinkguard LoRA ON (lora_sg.safetensors)");
            check(full.router.isOn() && router.equals(full.router.file), "sinkguard router override ON (router_sg.safetensors)");
            check(!full.edit.isOn() && !full.editExpertsOnly, "sinkguard has no Heretic edit");

            String expectedLine = "TF_PACK model=qwen4-sinkguard body=on body_bytes=" + body.length()
                    + " lora=lora_sg.safetensors router=router_sg.safetensors edit=off experts_only=0";
            check(expectedLine.equals(full.formatLogLine()),
                    "unexpected sinkguard TF_PACK line: " + full.formatLogLine());

            // Missing router_sg.safetensors -> router off with clear status (must NOT fall back to router_override.safetensors!)
            router.delete();
            EngineSetup.PackResolution noRouter = EngineSetup.resolvePack(sg, dir, false, true, Collections.emptyMap());
            check(!noRouter.router.isOn() && noRouter.router.status == EngineSetup.PartStatus.NOT_FOUND,
                    "missing router_sg.safetensors -> NOT_FOUND (never falls back to legacy router_override.safetensors)");
            check("Router replacement: not found (router_sg.safetensors)".equals(noRouter.router.oneLineStatus()),
                    "missing router status: " + noRouter.router.oneLineStatus());
            check(noRouter.body.isOn() && noRouter.lora.isOn(), "body & LoRA stay on when router missing");
            check(noRouter.formatLogLine().contains("router=off"), "noRouter TF_PACK: " + noRouter.formatLogLine());
            writeValidRouterFile(router);

            // Missing lora_sg.safetensors -> NOT_FOUND (never picks up Twinplane's lora_tw_r1.safetensors)
            lora.delete();
            EngineSetup.PackResolution noLora = EngineSetup.resolvePack(sg, dir, false, true, Collections.emptyMap());
            check(!noLora.lora.isOn() && noLora.lora.status == EngineSetup.PartStatus.NOT_FOUND,
                    "missing lora_sg.safetensors -> NOT_FOUND");
            check("Attention adapter: not found (lora_sg.safetensors)".equals(noLora.lora.oneLineStatus()),
                    "missing sinkguard LoRA status: " + noLora.lora.oneLineStatus());
            check(noLora.body.isOn() && noLora.router.isOn(), "body & router stay on when sinkguard LoRA missing");
        } finally {
            deleteRecursively(dir);
        }
    }

    private static void testOnePlaneUnchanged() throws Exception {
        File dir = Files.createTempDirectory("tf-oneplane-unchanged").toFile();
        try {
            ModelCatalog.ModelEntry one = ModelCatalog.findById(ModelCatalog.defaultEntries(), ModelCatalog.ID_ONEPLANE);
            check(one != null, "one-plane built-in entry exists");
            writeValidExpertPackFile(new File(dir, ModelCatalog.PACK_ONEPLANE));
            writeValidBodyFile(new File(dir, ModelCatalog.BODY_DEFAULT));
            writeValidRouterFile(new File(dir, ModelCatalog.ROUTER_SINKGUARD));
            writeValidHereticFile(new File(dir, ModelCatalog.HERETIC_TWINPLANE));

            EngineSetup.PackResolution res = EngineSetup.resolvePack(one, dir, false, true, Collections.emptyMap());
            check(!res.body.isOn(), "one-plane must keep body off by default");
            check(!res.lora.isOn(), "one-plane without lora file keeps LoRA off");
            check(!res.router.isOn(), "one-plane keeps router off");
            check(!res.edit.isOn(), "one-plane keeps Heretic off");
            check("TF_PACK model=qwen4-oneplane body=off body_bytes=0 lora=off router=off edit=off experts_only=0"
                    .equals(res.formatLogLine()), "one-plane TF_PACK: " + res.formatLogLine());
        } finally {
            deleteRecursively(dir);
        }
    }

    private static void testAdvancedOffSwitchesAndOverrides() throws Exception {
        File dir = Files.createTempDirectory("tf-adv-switches").toFile();
        try {
            ModelCatalog.ModelEntry twin = ModelCatalog.findById(ModelCatalog.defaultEntries(), ModelCatalog.ID_TWINPLANE);
            ModelCatalog.ModelEntry sg = ModelCatalog.findById(ModelCatalog.defaultEntries(), ModelCatalog.ID_SINKGUARD);

            writeValidExpertPackFile(new File(dir, ModelCatalog.PACK_TWINPLANE));
            writeValidExpertPackFile(new File(dir, ModelCatalog.PACK_SINKGUARD));
            writeValidBodyFile(new File(dir, ModelCatalog.BODY_DEFAULT));
            writeValidLoraFile(new File(dir, ModelCatalog.LORA_TWINPLANE));
            writeValidLoraFile(new File(dir, ModelCatalog.LORA_SINKGUARD));
            writeValidRouterFile(new File(dir, ModelCatalog.ROUTER_SINKGUARD));
            writeValidHereticFile(new File(dir, ModelCatalog.HERETIC_TWINPLANE));

            // Turn off body, LoRA, and Heretic on Twinplane via Advanced / Settings switches
            Map<String, String> advOff = new LinkedHashMap<>();
            advOff.put("TF_VK_TERNARY_BODY", AdvancedOptions.OFF_SENTINEL);
            advOff.put("TF_VK_LORA", AdvancedOptions.OFF_SENTINEL);
            EngineSetup.PackResolution twinOff = EngineSetup.resolvePack(twin, dir, false, false, advOff);
            check(!twinOff.body.isOn() && twinOff.body.status == EngineSetup.PartStatus.OFF, "body switched off");
            check(!twinOff.lora.isOn() && twinOff.lora.status == EngineSetup.PartStatus.OFF, "LoRA switched off");
            check(!twinOff.edit.isOn() && twinOff.edit.status == EngineSetup.PartStatus.OFF, "Heretic switched off");
            check("TF_PACK model=qwen4-twinplane body=off body_bytes=0 lora=off router=off edit=off experts_only=0"
                    .equals(twinOff.formatLogLine()), "twinOff TF_PACK: " + twinOff.formatLogLine());

            // Turn off router on Sinkguard via Advanced OFF_SENTINEL
            Map<String, String> sgOff = new LinkedHashMap<>();
            sgOff.put("TF_VK_ROUTER_OVERRIDE", AdvancedOptions.OFF_SENTINEL);
            EngineSetup.PackResolution sgRes = EngineSetup.resolvePack(sg, dir, false, true, sgOff);
            check(sgRes.body.isOn() && sgRes.lora.isOn() && !sgRes.router.isOn(),
                    "Sinkguard router off via Advanced while body & LoRA remain on");
            check(sgRes.router.oneLineStatus().contains("disabled in Advanced"),
                    "router disabled status: " + sgRes.router.oneLineStatus());

            // Turn off experts-only via Advanced while Heretic stays on
            Map<String, String> expOnlyOff = new LinkedHashMap<>();
            expOnlyOff.put("TF_VK_HERETIC_EXPERTS_ONLY", "0");
            EngineSetup.PackResolution eoOff = EngineSetup.resolvePack(twin, dir, false, true, expOnlyOff);
            check(eoOff.edit.isOn() && !eoOff.editExpertsOnly, "experts_only=0 honored");
            check(eoOff.formatLogLine().endsWith("edit=on experts_only=0"), "experts_only=0 log: " + eoOff.formatLogLine());

            // Advanced custom file override pointing to a bad file MUST be refused!
            File badBody = new File(dir, "bad_body.bin");
            Files.write(badBody.toPath(), new byte[8192]);
            Map<String, String> badOv = new LinkedHashMap<>();
            badOv.put("TF_VK_TERNARY_BODY", "bad_body.bin");
            EngineSetup.PackResolution refusedOv = EngineSetup.resolvePack(twin, dir, false, true, badOv);
            check(!refusedOv.body.isOn() && refusedOv.body.status == EngineSetup.PartStatus.REFUSED,
                    "Advanced override with bad header must be refused");
            check(refusedOv.body.oneLineStatus().contains("refused") && refusedOv.body.oneLineStatus().contains("bad_body.bin"),
                    "refused override status: " + refusedOv.body.oneLineStatus());
        } finally {
            deleteRecursively(dir);
        }
    }

    private static void testManifestOverridesAndValidation() throws Exception {
        File dir = Files.createTempDirectory("tf-manifest-ov").toFile();
        try {
            String json = "{"
                    + "\"schema\":1,"
                    + "\"models\":["
                    + "  {"
                    + "    \"id\":\"qwen4-twinplane\","
                    + "    \"name\":\"Custom Twinplane\","
                    + "    \"folder\":\"CustomTwin\","
                    + "    \"packKind\":\"twinplane\","
                    + "    \"packFile\":\"experts_ts.bin\","
                    + "    \"bodyFile\":\"body_custom.bin\","
                    + "    \"loraFile\":\"lora_custom.safetensors\","
                    + "    \"hereticEdit\":true,"
                    + "    \"hereticFile\":\"heretic_custom.tshe\""
                    + "  },"
                    + "  {"
                    + "    \"id\":\"qwen4-sinkguard\","
                    + "    \"name\":\"Custom Sinkguard\","
                    + "    \"folder\":\"CustomSG\","
                    + "    \"packKind\":\"oneplane\","
                    + "    \"packFile\":\"experts_sg.bin\","
                    + "    \"bodyFile\":\"body_ts.bin\","
                    + "    \"loraFile\":\"lora_sg_r32.safetensors\","
                    + "    \"routerFile\":\"router_unif45k_sg2p53_raw_fp32.safetensors\""
                    + "  }"
                    + "]}";
            List<ModelCatalog.ModelEntry> parsed = ModelCatalog.parseCatalogJson(json);
            check(parsed.size() == 2, "parsed 2 overridden models");
            ModelCatalog.ModelEntry tw = parsed.get(0);
            ModelCatalog.ModelEntry sg = parsed.get(1);

            check("body_custom.bin".equals(tw.bodyFile)
                    && "lora_custom.safetensors".equals(tw.loraFile)
                    && "heretic_custom.tshe".equals(tw.hereticFile)
                    && tw.routerFile.isEmpty(), "manifest twinplane overrides");
            check(sg.packKind == ModelCatalog.PackKind.ONEPLANE
                    && "experts_sg.bin".equals(sg.packFile)
                    && "body_ts.bin".equals(sg.bodyFile)
                    && "lora_sg_r32.safetensors".equals(sg.loraFile)
                    && "router_unif45k_sg2p53_raw_fp32.safetensors".equals(sg.routerFile)
                    && !sg.hereticEdit, "manifest sinkguard overrides");

            writeValidExpertPackFile(new File(dir, "experts_sg.bin"));
            writeValidBodyFile(new File(dir, "body_ts.bin"));
            writeValidLoraFile(new File(dir, "lora_sg_r32.safetensors"));
            writeValidRouterFile(new File(dir, "router_unif45k_sg2p53_raw_fp32.safetensors"));
            EngineSetup.PackResolution sgRes = EngineSetup.resolvePack(sg, dir, false, true, Collections.emptyMap());
            check(sgRes.body.isOn() && sgRes.lora.isOn() && sgRes.router.isOn() && !sgRes.edit.isOn(),
                    "manifest-overridden sinkguard resolves all custom files");
            check(sgRes.formatLogLine().contains("lora=lora_sg_r32.safetensors router=router_unif45k_sg2p53_raw_fp32.safetensors"),
                    "manifest sinkguard TF_PACK: " + sgRes.formatLogLine());

            // Traversal in routerFile or hereticFile must be rejected
            boolean badRouter = false;
            try {
                ModelCatalog.parseCatalogJson("{\"schema\":1,\"models\":[{\"id\":\"s\",\"name\":\"S\",\"folder\":\"S\","
                        + "\"packKind\":\"oneplane\",\"routerFile\":\"../evil.safetensors\"}]}");
            } catch (Exception expected) {
                badRouter = true;
            }
            check(badRouter, "path traversal in routerFile must be rejected");

            boolean badHeretic = false;
            try {
                ModelCatalog.parseCatalogJson("{\"schema\":1,\"models\":[{\"id\":\"t\",\"name\":\"T\",\"folder\":\"T\","
                        + "\"packKind\":\"twinplane\",\"hereticFile\":\"../evil.tshe\"}]}");
            } catch (Exception expected) {
                badHeretic = true;
            }
            check(badHeretic, "path traversal in hereticFile must be rejected");
        } finally {
            deleteRecursively(dir);
        }
    }

    private static void testNoTmpFallback() throws Exception {
        File emptyDir = Files.createTempDirectory("tf-empty-notmp").toFile();
        try {
            ModelCatalog.ModelEntry twin = ModelCatalog.findById(ModelCatalog.defaultEntries(), ModelCatalog.ID_TWINPLANE);
            File disallowedPack = new File("/data/local/tmp/experts_ts.bin");
            File disallowedHeretic = new File("/data/local/tmp/heretic_experts.tshe");
            check(EngineSetup.resolveModelPack(twin, emptyDir, disallowedPack) == null,
                    "resolveModelPack must never fall back to /data/local/tmp");
            check(EngineSetup.resolveHereticExpertsPack(emptyDir, disallowedHeretic) == null,
                    "resolveHereticExpertsPack must never fall back to /data/local/tmp");

            EngineSetup.PackResolution res = EngineSetup.resolvePack(twin, emptyDir, false, true, Collections.emptyMap());
            check(res.expertPack == null && !res.body.isOn() && !res.lora.isOn() && !res.router.isOn() && !res.edit.isOn(),
                    "empty model dir resolves nothing from /data/local/tmp");
        } finally {
            deleteRecursively(emptyDir);
        }
    }

    private static void testBadBodyHeadersRefused() throws Exception {
        File dir = Files.createTempDirectory("tf-bad-body").toFile();
        try {
            ModelCatalog.ModelEntry twin = ModelCatalog.findById(ModelCatalog.defaultEntries(), ModelCatalog.ID_TWINPLANE);
            writeValidExpertPackFile(new File(dir, ModelCatalog.PACK_TWINPLANE));
            writeValidLoraFile(new File(dir, ModelCatalog.LORA_TWINPLANE));
            writeValidHereticFile(new File(dir, ModelCatalog.HERETIC_TWINPLANE));
            File body = new File(dir, ModelCatalog.BODY_DEFAULT);

            // 1. Bad magic
            writeSyntheticBodyFile(body, "BADMAGIC", 2, 4096, 1, 1,
                    4096L, 4120L, 4200L, 16L, 8192L, 12288L, 12288L);
            PackVerifier.Result rMagic = PackVerifier.verifyTernaryBody(body);
            check(!rMagic.ok && rMagic.error.contains("magic"), "bad magic rejected: " + rMagic.error);

            // 2. Wrong version (v1 instead of v2)
            writeSyntheticBodyFile(body, "TFVTSBD1", 1, 4096, 1, 1,
                    4096L, 4120L, 4200L, 16L, 8192L, 12288L, 12288L);
            PackVerifier.Result rVer = PackVerifier.verifyTernaryBody(body);
            check(!rVer.ok && rVer.error.contains("version"), "bad version rejected: " + rVer.error);

            // 3. Size mismatch (truncated file)
            writeSyntheticBodyFile(body, "TFVTSBD1", 2, 4096, 1, 1,
                    4096L, 4120L, 4200L, 16L, 8192L, 16384L, 12288L);
            PackVerifier.Result rSize = PackVerifier.verifyTernaryBody(body);
            check(!rSize.ok && rSize.error.contains("size mismatch"), "size mismatch rejected: " + rSize.error);

            // 4. Through resolvePack: refused body stays OFF while LoRA and Heretic stay ON!
            EngineSetup.PackResolution res = EngineSetup.resolvePack(twin, dir, false, true, Collections.emptyMap());
            check(!res.body.isOn() && res.body.status == EngineSetup.PartStatus.REFUSED, "bad body -> REFUSED");
            check(res.body.oneLineStatus().startsWith("Ternary body: refused (body_ts.bin:"),
                    "bad body status: " + res.body.oneLineStatus());
            check(res.lora.isOn() && res.edit.isOn(), "bad body must not break LoRA or Heretic");
            check(res.formatLogLine().contains("body=off body_bytes=0 lora=lora_tw_r1.safetensors"),
                    "refused body TF_PACK: " + res.formatLogLine());

            // 5. File smaller than 4096 bytes
            Files.write(body.toPath(), "TFVTSBD1".getBytes(StandardCharsets.US_ASCII));
            check(!PackVerifier.verifyTernaryBody(body).ok, "tiny file rejected");
        } finally {
            deleteRecursively(dir);
        }
    }

    private static void testBadLoraHeadersAndShapesRefused() throws Exception {
        File dir = Files.createTempDirectory("tf-bad-lora").toFile();
        try {
            File f = new File(dir, "lora.safetensors");

            // 1. Unrecognized tensor name
            StringBuilder h1 = new StringBuilder("{\"__metadata__\":{\"effective_scale\":\"1.0\"}");
            long o1 = appendTensor(h1, "mtp.layers.0.self_attn.o_proj.lora_A", "BF16", 1, 4096, 0, 2);
            h1.append("}");
            writeSafetensors(f, h1.toString(), (int) o1);
            check(!PackVerifier.verifyLora(f, dir).ok, "unrecognized tensor name rejected");

            // 2. Layer kind mismatch: self_attn.o_proj on linear_attn layer 0
            StringBuilder h2 = new StringBuilder("{\"__metadata__\":{\"effective_scale\":\"1.0\"}");
            long o2 = appendTensor(h2, "model.language_model.layers.0.self_attn.o_proj.lora_A", "BF16", 1, 4096, 0, 2);
            o2 = appendTensor(h2, "model.language_model.layers.0.self_attn.o_proj.lora_B", "BF16", 2048, 1, o2, 2);
            h2.append("}");
            writeSafetensors(f, h2.toString(), (int) o2);
            PackVerifier.Result r2 = PackVerifier.verifyLora(f, dir);
            check(!r2.ok && r2.error.contains("linear_attn"), "layer kind mismatch rejected: " + r2.error);

            // 3. Wrong shape on shared_expert.gate_proj (in_dim 1024 instead of 2048)
            StringBuilder h3 = new StringBuilder("{\"__metadata__\":{\"effective_scale\":\"1.0\"}");
            long o3 = appendTensor(h3, "model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_A", "BF16", 1, 1024, 0, 2);
            o3 = appendTensor(h3, "model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_B", "BF16", 512, 1, o3, 2);
            h3.append("}");
            writeSafetensors(f, h3.toString(), (int) o3);
            PackVerifier.Result r3 = PackVerifier.verifyLora(f, dir);
            check(!r3.ok && r3.error.contains("shape mismatch"), "wrong shape rejected: " + r3.error);

            // 4. Unpaired lora_A without lora_B
            StringBuilder h4 = new StringBuilder("{\"__metadata__\":{\"effective_scale\":\"1.0\"}");
            long o4 = appendTensor(h4, "model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_A", "BF16", 1, 2048, 0, 2);
            h4.append("}");
            writeSafetensors(f, h4.toString(), (int) o4);
            PackVerifier.Result r4 = PackVerifier.verifyLora(f, dir);
            check(!r4.ok && r4.error.contains("unpaired"), "unpaired lora_A rejected: " + r4.error);

            // 5. Rank mismatch between A and B
            StringBuilder h5 = new StringBuilder("{\"__metadata__\":{\"effective_scale\":\"1.0\"}");
            long o5 = appendTensor(h5, "model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_A", "BF16", 2, 2048, 0, 2);
            o5 = appendTensor(h5, "model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_B", "BF16", 512, 1, o5, 2);
            h5.append("}");
            writeSafetensors(f, h5.toString(), (int) o5);
            PackVerifier.Result r5 = PackVerifier.verifyLora(f, dir);
            check(!r5.ok && r5.error.contains("rank mismatch"), "rank mismatch rejected: " + r5.error);

            // 6. Missing __metadata__ scale
            StringBuilder h6 = new StringBuilder("{");
            long bA = 2048L * 2L;
            long bB = 512L * 2L;
            h6.append("\"model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_A\":{\"dtype\":\"BF16\",\"shape\":[1,2048],\"data_offsets\":[0,").append(bA).append("]},");
            h6.append("\"model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_B\":{\"dtype\":\"BF16\",\"shape\":[512,1],\"data_offsets\":[").append(bA).append(",").append(bA + bB).append("]}");
            h6.append("}");
            writeSafetensors(f, h6.toString(), (int) (bA + bB));
            PackVerifier.Result r6 = PackVerifier.verifyLora(f, dir);
            check(!r6.ok && r6.error.contains("__metadata__"), "missing metadata rejected: " + r6.error);

            // 7. Truncated payload (data_offsets exceed file size)
            StringBuilder h7 = new StringBuilder("{\"__metadata__\":{\"effective_scale\":\"1.0\"}");
            long o7 = appendTensor(h7, "model.language_model.layers.3.self_attn.o_proj.lora_A", "BF16", 1, 4096, 0, 2);
            appendTensor(h7, "model.language_model.layers.3.self_attn.o_proj.lora_B", "BF16", 2048, 1, o7, 2);
            h7.append("}");
            writeSafetensors(f, h7.toString(), 16);
            PackVerifier.Result r7 = PackVerifier.verifyLora(f, dir);
            check(!r7.ok && r7.error.contains("data_offsets"), "truncated payload rejected: " + r7.error);

            // 8. Unsupported dtype (I8)
            StringBuilder h8 = new StringBuilder("{\"__metadata__\":{\"effective_scale\":\"1.0\"}");
            long o8 = appendTensor(h8, "model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_A", "I8", 1, 2048, 0, 1);
            o8 = appendTensor(h8, "model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_B", "I8", 512, 1, o8, 1);
            h8.append("}");
            writeSafetensors(f, h8.toString(), (int) o8);
            check(!PackVerifier.verifyLora(f, dir).ok, "unsupported dtype rejected");
        } finally {
            deleteRecursively(dir);
        }
    }

    private static void testValidLoraAlphaAndConfigGeometry() throws Exception {
        File dir = Files.createTempDirectory("tf-lora-alpha").toFile();
        try {
            // Custom 2-layer config.json: layer 0 = full_attention, layer 1 = linear_attention
            String cfg = "{\"text_config\":{"
                    + "\"num_hidden_layers\":2,\"hidden_size\":64,\"shared_expert_intermediate_size\":32,"
                    + "\"num_attention_heads\":4,\"head_dim\":16,\"linear_num_value_heads\":4,"
                    + "\"linear_value_head_dim\":16,\"num_experts\":8,"
                    + "\"layer_types\":[\"full_attention\",\"linear_attention\"]}}";
            Files.write(new File(dir, "config.json").toPath(), cfg.getBytes(StandardCharsets.UTF_8));

            File f = new File(dir, "lora_alpha.safetensors");
            StringBuilder hdr = new StringBuilder("{\"__metadata__\":{\"lora_alpha\":\"32\",\"r\":\"4\",\"use_rslora\":\"true\"}");
            long off = 0L;
            off = appendTensor(hdr, "model.language_model.layers.0.self_attn.o_proj.lora_A", "F32", 4, 64, off, 4);
            off = appendTensor(hdr, "model.language_model.layers.0.self_attn.o_proj.lora_B", "F32", 64, 4, off, 4);
            off = appendTensor(hdr, "model.language_model.layers.1.linear_attn.out_proj.lora_A", "F16", 4, 64, off, 2);
            off = appendTensor(hdr, "model.language_model.layers.1.linear_attn.out_proj.lora_B", "F16", 64, 4, off, 2);
            hdr.append("}");
            writeSafetensors(f, hdr.toString(), (int) off);

            PackVerifier.Result ok = PackVerifier.verifyLora(f, dir);
            check(ok.ok, "valid lora_alpha + config.json geometry should pass: " + ok.error);
        } finally {
            deleteRecursively(dir);
        }
    }

    private static void testBadRouterAndHereticRefused() throws Exception {
        File dir = Files.createTempDirectory("tf-bad-rh").toFile();
        try {
            File badRouter = new File(dir, ModelCatalog.ROUTER_SINKGUARD);
            // Wrong router shape [128, 2048] instead of [256, 2048]
            long badBytes = 128L * 2048L * 2L;
            writeSafetensors(badRouter,
                    "{\"model.language_model.layers.0.mlp.gate.weight\":{\"dtype\":\"BF16\",\"shape\":[128,2048],\"data_offsets\":[0," + badBytes + "]}}",
                    (int) badBytes);
            PackVerifier.Result rr = PackVerifier.verifyRouterOverride(badRouter, dir);
            check(!rr.ok && rr.error.contains("shape mismatch"), "bad router shape rejected: " + rr.error);

            // Empty router safetensors (no mlp.gate.weight)
            writeSafetensors(badRouter, "{\"__metadata__\":{\"note\":\"empty\"}}", 0);
            check(!PackVerifier.verifyRouterOverride(badRouter, dir).ok, "empty router rejected");

            // Bad Heretic magic
            File badHeretic = new File(dir, ModelCatalog.HERETIC_TWINPLANE);
            Files.write(badHeretic.toPath(), new byte[64]);
            PackVerifier.Result rh = PackVerifier.verifyHereticEdit(badHeretic);
            check(!rh.ok && rh.error.contains("magic"), "bad Heretic magic rejected: " + rh.error);
        } finally {
            deleteRecursively(dir);
        }
    }

    private static void testOnDemandLocalPackHashVerification() throws Exception {
        File dir = Files.createTempDirectory("tf-local-hash").toFile();
        try {
            ModelCatalog.ModelEntry twin = ModelCatalog.findById(ModelCatalog.defaultEntries(), ModelCatalog.ID_TWINPLANE);
            ModelCatalog.ModelEntry sg = ModelCatalog.findById(ModelCatalog.defaultEntries(), ModelCatalog.ID_SINKGUARD);
            Files.write(new File(dir, "config.json").toPath(), "{}".getBytes(StandardCharsets.UTF_8));
            Files.write(new File(dir, "tokenizer.json").toPath(), "{}".getBytes(StandardCharsets.UTF_8));
            writeValidExpertPackFile(new File(dir, ModelCatalog.PACK_TWINPLANE));
            writeValidExpertPackFile(new File(dir, ModelCatalog.PACK_SINKGUARD));
            writeValidBodyFile(new File(dir, ModelCatalog.BODY_DEFAULT));
            writeValidLoraFile(new File(dir, ModelCatalog.LORA_TWINPLANE));
            writeValidLoraFile(new File(dir, ModelCatalog.LORA_SINKGUARD));
            writeValidRouterFile(new File(dir, ModelCatalog.ROUTER_SINKGUARD));
            writeValidHereticFile(new File(dir, ModelCatalog.HERETIC_TWINPLANE));

            AtomicBoolean stop = new AtomicBoolean(false);
            ModelCheck.LocalPackReport rep = ModelCheck.verifyAndHashModelFiles(dir, twin, stop, null);
            check(!rep.stopped && rep.headerFailures() == 0 && rep.hashedCount == 6,
                    "all 6 twinplane files verified & hashed: " + rep.summary());
            String summary = rep.summary();
            check(summary.contains("body_ts.bin") && summary.contains("TFVTSBD1 v2") && summary.contains("sha256:"),
                    "summary includes header check + sha256: " + summary);

            ModelCheck.LocalPackReport sgRep = ModelCheck.verifyAndHashModelFiles(dir, sg, stop, null);
            check(!sgRep.stopped && sgRep.headerFailures() == 0 && sgRep.hashedCount == 6,
                    "all 6 sinkguard files verified & hashed: " + sgRep.summary());
            String sgSummary = sgRep.summary();
            check(sgSummary.contains("experts_sg.bin") && sgSummary.contains("lora_sg.safetensors")
                    && sgSummary.contains("router_sg.safetensors") && sgSummary.contains("sha256:"),
                    "sinkguard summary includes PR 87 file names + sha256: " + sgSummary);
        } finally {
            deleteRecursively(dir);
        }
    }
}
