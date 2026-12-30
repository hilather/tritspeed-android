package com.thinkoff.tensorfold;

import java.io.File;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.List;

/**
 * JVM unit tests for Round 3 (declared resident expert set vs safe cache clamp):
 *  1. Fits: Sinkguard (7,051 kept experts / 4,992-5,000 MB) and One-Plane (7,503 experts) win over
 *     the 1,536 MB clamp when MemAvailable covers the resident set + 1,024 MB minimal safety margin
 *     (+ HMX / KV / vision reserves), including exact boundary checks.
 *  2. Doesn't fit: falls back to today's safe clamp under low free RAM, on 8 GB phones, with large
 *     KV/vision reserves on 12 GB phones, under 12 GB HMX cap, or when /proc/meminfo is unavailable.
 *  3. User override: explicit manual cache MB disables the resident-set clamp override and uses
 *     today's clamp (user_override / user_override_clamped); TF_VK_CACHE_SAFE_CLAMP=0 honors unclamped.
 *  4. Auto: streaming models (Twinplane) and explicit Auto user override on Sinkguard stay Auto.
 *  5. Determinism per turn: buildCacheEnvPlan never depends on live /proc/meminfo across turns.
 *  6. Declaration sources: built-in cards, JSON manifest (residentExpertSlots / residentExpertBytes /
 *     legacy oneplane), TFVTSPK1 pack header kept_entries, and companion <pack_stem>.json without
 *     cross-reading sibling packs in a shared folder.
 *  7. TF_CACHE startup log formatting.
 */
public final class ResidentSetCacheTest {
    private static void check(boolean cond, String msg) {
        if (!cond) throw new AssertionError(msg);
    }

    public static void main(String[] args) throws Exception {
        testBuiltInCardDefaults();
        testManifestParsingResidentFields();
        testPackHeaderAndCompanionJsonResolution();
        testDecisionFits();
        testDecisionDoesNotFit();
        testDecisionUserOverride();
        testDecisionAuto();
        testPerTurnDeterminismAndLogLine();
        System.out.println("ResidentSetCacheTest ok");
    }

    private static ModelCatalog.ModelEntry findBuiltIn(String id) {
        for (ModelCatalog.ModelEntry e : ModelCatalog.defaultEntries()) {
            if (id.equals(e.id)) return e;
        }
        throw new AssertionError("Missing built-in model: " + id);
    }

    private static void testBuiltInCardDefaults() {
        ModelCatalog.ModelEntry tw = findBuiltIn(ModelCatalog.ID_TWINPLANE);
        ModelCatalog.ModelEntry sg = findBuiltIn(ModelCatalog.ID_SINKGUARD);
        ModelCatalog.ModelEntry op = findBuiltIn(ModelCatalog.ID_ONEPLANE);

        check(tw.residentExpertSlots == 0 && tw.residentExpertBytes == 0L,
                "Twinplane must not declare a resident set");
        check(sg.residentExpertSlots == ModelCatalog.RESIDENT_SLOTS_SINKGUARD && sg.recommendedCacheMb == 5000,
                "Sinkguard must declare 7051 resident slots / 5000 MB");
        check(op.residentExpertSlots == ModelCatalog.RESIDENT_SLOTS_ONEPLANE && op.recommendedCacheMb == 5000,
                "One-Plane must declare 7503 resident slots / 5000 MB");
    }

    private static void testManifestParsingResidentFields() throws Exception {
        String json = "{"
                + "\"schema\":1,"
                + "\"models\":["
                + "  {\"id\":\"m-slots\",\"name\":\"Slots Model\",\"folder\":\"M1\",\"packKind\":\"oneplane\","
                + "   \"packFile\":\"experts_sg.bin\",\"recommendedCacheMb\":5000,\"residentExpertSlots\":7051},"
                + "  {\"id\":\"m-bytes\",\"name\":\"Bytes Model\",\"folder\":\"M2\",\"packKind\":\"twinplane\","
                + "   \"packFile\":\"experts_ts.bin\",\"recommendedCacheMb\":0,\"residentExpertBytes\":5100000000},"
                + "  {\"id\":\"m-legacy\",\"name\":\"Legacy OnePlane\",\"folder\":\"M3\",\"packKind\":\"oneplane\","
                + "   \"packFile\":\"experts_op.bin\",\"recommendedCacheMb\":5000}"
                + "]}";
        List<ModelCatalog.ModelEntry> entries = ModelCatalog.parseCatalogJson(json);
        check(entries.size() == 3, "expected 3 parsed entries");
        check(entries.get(0).residentExpertSlots == 7051 && entries.get(0).residentExpertBytes == 0L,
                "residentExpertSlots parsed");
        check(entries.get(1).residentExpertSlots == 0 && entries.get(1).residentExpertBytes == 5_100_000_000L,
                "residentExpertBytes parsed");
        check(entries.get(2).residentExpertSlots == 0 && entries.get(2).residentExpertBytes == 0L,
                "legacy entry defaults resident fields to 0");

        // Bytes-only manifest entry resolves to ceil(5,100,000,000 / 1 MiB) = 4864 MB
        EngineSetup.ResidentSet rsBytes = EngineSetup.resolveResidentSet(entries.get(1), null);
        check(rsBytes.isDeclared() && rsBytes.declaredSlots == 0 && rsBytes.declaredMb == 4864,
                "bytes-only resident set: " + rsBytes.declaredMb);

        // Legacy oneplane manifest without explicit resident fields still resolves via recommendedCacheMb
        EngineSetup.ResidentSet rsLegacy = EngineSetup.resolveResidentSet(entries.get(2), null);
        check(rsLegacy.isDeclared() && rsLegacy.declaredMb == 5000,
                "legacy oneplane resident set: " + rsLegacy.declaredMb);

        // Invalid negative residentExpertSlots rejected
        boolean badRejected = false;
        try {
            ModelCatalog.parseCatalogJson("{\"schema\":1,\"models\":[{\"id\":\"bad\",\"name\":\"Bad\",\"folder\":\"B\","
                    + "\"packKind\":\"oneplane\",\"residentExpertSlots\":-5}]}");
        } catch (Exception expected) {
            badRejected = true;
        }
        check(badRejected, "negative residentExpertSlots must be rejected");
    }

    private static void testPackHeaderAndCompanionJsonResolution() throws Exception {
        File dir = Files.createTempDirectory("tf_resident_pack_test").toFile();
        try {
            ModelCatalog.ModelEntry sg = findBuiltIn(ModelCatalog.ID_SINKGUARD);
            ModelCatalog.ModelEntry tw = findBuiltIn(ModelCatalog.ID_TWINPLANE);

            // 1. Pruned TFVTSPK1 pack header with kept_entries=7123 overrides card's 7051 default
            File sgPack = new File(dir, ModelCatalog.PACK_SINKGUARD);
            writePackHeader(sgPack, 41, 256, 2048, 512,
                    PackVerifier.PACK_FLAG_HAS_ABSENT | PackVerifier.PACK_FLAG_HAS_SIDECARS, 7123);
            PackVerifier.ExpertPackInfo info = PackVerifier.inspectExpertPackHeader(sgPack);
            check(info.ok && info.hasAbsent() && info.hasSidecars() && info.keptEntries == 7123,
                    "inspectExpertPackHeader keptEntries=" + info.keptEntries + " err=" + info.error);

            EngineSetup.ResidentSet fromHdr = EngineSetup.resolveResidentSet(sg, sgPack);
            check(fromHdr.isDeclared() && fromHdr.declaredSlots == 7123 && fromHdr.declaredMb == 5000
                    && "pack_header".equals(fromHdr.source),
                    "pack header kept_entries should win: slots=" + fromHdr.declaredSlots + " src=" + fromHdr.source);

            // 2. Companion experts_sg.json supplies exact resident bytes (4992 MB for 6998 1p+sc + 53 2p)
            File sgJson = new File(dir, "experts_sg.json");
            String metaJson = "{"
                    + "\"format\":\"TFVTSPK1\","
                    + "\"flags\":3,"
                    + "\"bitcos\":false,"
                    + "\"kept_total\":7051,"
                    + "\"two_plane_sinks\":53,"
                    + "\"one_plane_max_aligned_kb\":720"
                    + "}";
            Files.write(sgJson.toPath(), metaJson.getBytes(StandardCharsets.UTF_8));
            PackVerifier.ExpertPackMeta meta = PackVerifier.readExpertPackMetaJson(sgPack);
            check(meta.ok && meta.keptTotal == 7051 && meta.residentBytes == 5_234_373_084L,
                    "companion JSON exact bytes: kept=" + meta.keptTotal + " bytes=" + meta.residentBytes);

            // When pack .bin is missing, companion experts_sg.json still supplies residentBytes (4992 MB)
            sgPack.delete();
            EngineSetup.ResidentSet fromJson = EngineSetup.resolveResidentSet(sg, sgPack);
            check(fromJson.isDeclared() && fromJson.declaredSlots == 7051 && fromJson.declaredMb == 4992,
                    "companion JSON fallback: slots=" + fromJson.declaredSlots + " mb=" + fromJson.declaredMb);

            // 3. Shared folder isolation: Twinplane never picks up experts_sg.json or becomes resident
            File twPack = new File(dir, ModelCatalog.PACK_TWINPLANE);
            writePackHeader(twPack, 41, 256, 2048, 512, 0, 0);
            check(!PackVerifier.readExpertPackMetaJson(twPack).ok,
                    "experts_ts.bin must not read experts_sg.json");
            EngineSetup.ResidentSet twRes = EngineSetup.resolveResidentSet(tw, twPack);
            check(!twRes.isDeclared() && twRes.declaredSlots == 0,
                    "Twinplane must remain non-resident streaming even with valid pack header");
        } finally {
            deleteRecursively(dir);
        }
    }

    private static void testDecisionFits() {
        ModelCatalog.ModelEntry sg = findBuiltIn(ModelCatalog.ID_SINKGUARD);
        EngineSetup.CacheEnvPlan plan = EngineSetup.buildCacheEnvPlan(sg, null, -1, 0);
        check("5000".equals(plan.cacheMb) && "7051".equals(plan.residentSlots)
                && "5000".equals(plan.residentMb) && "1".equals(plan.safeClamp) && plan.reserveMb == null,
                "Sinkguard default CacheEnvPlan");

        // Phone scenario: 12 GB S26 (total=11085, avail=6310) -> old clamp cut to 4774 MB / 6741 slots;
        // declared resident set (exactPackMb=4992) wins with 1318 MB headroom >= 1024 MB minimal margin!
        EngineSetup.CacheDecision phoneFit = EngineSetup.decideCache(
                plan, true, true, false, 0, 11085, 6310, 4992, 742_359);
        check(phoneFit.mb == 4992 && phoneFit.grantedSlots == 7051 && phoneFit.declaredSlots == 7051
                && "resident_fit".equals(phoneFit.reason),
                "Phone Sinkguard must fit full 7051 slots: " + phoneFit.formatLogLine());

        // Without exactPackMb (using card's 5000 MB directly): still fits at 6310 MB (5000 + 1024 = 6024 <= 6310)
        EngineSetup.CacheDecision cardFit = EngineSetup.decideCache(
                plan, true, true, false, 0, 11085, 6310);
        check(cardFit.mb == 5000 && cardFit.grantedSlots == 7051 && "resident_fit".equals(cardFit.reason),
                "Card 5000 MB must fit at 6310 MB avail: " + cardFit.formatLogLine());

        // Exact boundary: avail == target + 1024 fits; avail == target + 1023 falls back to clamp
        EngineSetup.CacheDecision edgeFit = EngineSetup.decideCache(
                plan, true, true, false, 0, 11085, 4992 + EngineSetup.RESIDENT_MIN_MARGIN_MB, 4992, 0);
        check(edgeFit.mb == 4992 && "resident_fit".equals(edgeFit.reason),
                "Exact boundary must fit: " + edgeFit.formatLogLine());

        // 16 GB phone with 32K context (extraReserveMb=616) still fits full resident set
        EngineSetup.CacheEnvPlan plan32k = EngineSetup.buildCacheEnvPlan(sg, null, -1, 616);
        check("616".equals(plan32k.reserveMb), "32K reserve env set");
        EngineSetup.CacheDecision fit16gb32k = EngineSetup.decideCache(
                plan32k, true, true, false, 616, 15500, 9500, 4992, 0);
        check(fit16gb32k.mb == 4992 && fit16gb32k.grantedSlots == 7051 && "resident_fit".equals(fit16gb32k.reason),
                "16 GB phone + 32K ctx must fit: " + fit16gb32k.formatLogLine());

        // One-Plane (7503 slots, exactPackMb=4961) fits on 12 GB phone at 6310 MB
        ModelCatalog.ModelEntry op = findBuiltIn(ModelCatalog.ID_ONEPLANE);
        EngineSetup.CacheEnvPlan opPlan = EngineSetup.buildCacheEnvPlan(op, null, -1, 0);
        EngineSetup.CacheDecision opFit = EngineSetup.decideCache(
                opPlan, true, true, false, 0, 11085, 6310, 4961, 0);
        check(opFit.mb == 4961 && opFit.grantedSlots == 7503 && "resident_fit".equals(opFit.reason),
                "One-Plane must fit full 7503 slots: " + opFit.formatLogLine());
    }

    private static void testDecisionDoesNotFit() {
        ModelCatalog.ModelEntry sg = findBuiltIn(ModelCatalog.ID_SINKGUARD);
        EngineSetup.CacheEnvPlan plan = EngineSetup.buildCacheEnvPlan(sg, null, -1, 0);

        // 1 MB below exact boundary -> falls back to today's 1536 MB clamp
        int belowEdge = 4992 + EngineSetup.RESIDENT_MIN_MARGIN_MB - 1;
        EngineSetup.CacheDecision edgeMiss = EngineSetup.decideCache(
                plan, true, true, false, 0, 11085, belowEdge, 4992, 0);
        check(edgeMiss.mb == belowEdge - EngineSetup.BASE_CLAMP_RESERVE_MB
                && "resident_no_fit_clamped".equals(edgeMiss.reason),
                "1 MB below boundary must fall back to clamp: " + edgeMiss.formatLogLine());

        // Memory pressure on 12 GB phone (avail=5700) -> 5700 - 1536 = 4164 MB
        EngineSetup.CacheDecision lowMem = EngineSetup.decideCache(
                plan, true, true, false, 0, 11085, 5700, 4992, 0);
        check(lowMem.mb == 4164 && lowMem.grantedSlots < 7051
                && "resident_no_fit_clamped".equals(lowMem.reason),
                "Low RAM must clamp to 4164 MB: " + lowMem.formatLogLine());

        // 8 GB phone (total=7600) never bypasses clamp even if avail is artificially high
        EngineSetup.CacheDecision phone8gb = EngineSetup.decideCache(
                plan, true, true, false, 0, 7600, 6500, 4992, 0);
        check(phone8gb.mb == 4964 && "resident_no_fit_clamped".equals(phone8gb.reason),
                "8 GB phone must fall back to clamp: " + phone8gb.formatLogLine());

        // 12 GB phone with 32K context (extraReserveMb=616) -> 4992 + 1024 + 616 = 6632 > 6310 -> clamped
        EngineSetup.CacheEnvPlan plan32k = EngineSetup.buildCacheEnvPlan(sg, null, -1, 616);
        EngineSetup.CacheDecision ctx32k = EngineSetup.decideCache(
                plan32k, true, true, false, 616, 11085, 6310, 4992, 0);
        check(ctx32k.mb == 6310 - 1536 - 616 && "resident_no_fit_clamped".equals(ctx32k.reason),
                "12 GB + 32K ctx must clamp: " + ctx32k.formatLogLine());

        // 12 GB phone with vision reserve (852 MB) -> clamped
        EngineSetup.CacheEnvPlan planVis = EngineSetup.buildCacheEnvPlan(sg, null, -1, 852);
        EngineSetup.CacheDecision vis = EngineSetup.decideCache(
                planVis, true, true, false, 852, 11085, 6310, 4992, 0);
        check(vis.mb == 6310 - 1536 - 852 && "resident_no_fit_clamped".equals(vis.reason),
                "12 GB + vision must clamp: " + vis.formatLogLine());

        // 12 GB phone with NPU/HMX on -> never bypasses 3584 MB HMX cap
        EngineSetup.CacheDecision hmx = EngineSetup.decideCache(
                plan, true, true, true, 0, 11085, 9000, 4992, 0);
        check(hmx.mb == EngineSetup.MAX_CACHE_12GB_NPU_MB && "resident_no_fit_clamped".equals(hmx.reason),
                "12 GB + HMX must respect 3584 MB cap: " + hmx.formatLogLine());

        // 5300 MB request at 6310 MB avail (known 12 GB LMK kill threshold) is refused
        EngineSetup.CacheDecision lmk5300 = EngineSetup.decideCache(
                plan, true, true, false, 0, 11085, 6310, 5300, 0);
        check(lmk5300.mb == 4774 && "resident_no_fit_clamped".equals(lmk5300.reason),
                "5300 MB at 6310 MB avail must not fit: " + lmk5300.formatLogLine());

        // /proc/meminfo unavailable (avail=0) -> safe 2048 MB fallback
        EngineSetup.CacheDecision noMem = EngineSetup.decideCache(
                plan, true, true, false, 0, 0, 0, 4992, 0);
        check(noMem.mb == 2048 && "meminfo_unavailable".equals(noMem.reason),
                "Missing meminfo must fall back to 2048 MB: " + noMem.formatLogLine());
    }

    private static void testDecisionUserOverride() {
        ModelCatalog.ModelEntry sg = findBuiltIn(ModelCatalog.ID_SINKGUARD);

        // Manual override below safeMax (3072 MB): clears resident set override and honors 3072 MB
        EngineSetup.CacheEnvPlan lowOv = EngineSetup.buildCacheEnvPlan(sg, null, 3072, 0);
        check("3072".equals(lowOv.cacheMb) && lowOv.residentSlots == null && lowOv.residentMb == null
                && lowOv.userOverridden,
                "Manual override must unset TF_VK_CACHE_RESIDENT_*");
        EngineSetup.CacheDecision dLow = EngineSetup.decideCache(lowOv, true, true, false, 0, 11085, 6310);
        check(dLow.mb == 3072 && dLow.declaredSlots == 0 && "user_override".equals(dLow.reason),
                "Manual 3072 MB override: " + dLow.formatLogLine());

        // Manual override above safeMax (5458 MB at 6310 MB avail): clamped by today's 1536 MB clamp to 4774 MB
        EngineSetup.CacheEnvPlan highOv = EngineSetup.buildCacheEnvPlan(sg, null, 5458, 0);
        check("5458".equals(highOv.cacheMb) && highOv.residentSlots == null && highOv.residentMb == null,
                "Manual high override must not activate resident clamp bypass");
        EngineSetup.CacheDecision dHigh = EngineSetup.decideCache(highOv, true, true, false, 0, 11085, 6310);
        check(dHigh.mb == 4774 && "user_override_clamped".equals(dHigh.reason),
                "Manual 5458 MB override must clamp to 4774 MB: " + dHigh.formatLogLine());

        // Safe clamp turned off in Advanced (TF_VK_CACHE_SAFE_CLAMP=0): honors explicit MB unclamped
        EngineSetup.CacheDecision dUnclamped = EngineSetup.decideCache(highOv, false, true, false, 0, 11085, 3000);
        check(dUnclamped.mb == 5458 && "safe_clamp_off".equals(dUnclamped.reason),
                "safe_clamp=0 must honor explicit MB: " + dUnclamped.formatLogLine());
    }

    private static void testDecisionAuto() {
        // 1. Streaming model (Twinplane) with no user override -> Auto (4810 MB at 6310 MB avail)
        ModelCatalog.ModelEntry tw = findBuiltIn(ModelCatalog.ID_TWINPLANE);
        EngineSetup.CacheEnvPlan twPlan = EngineSetup.buildCacheEnvPlan(tw, null, -1, 0);
        check(twPlan.cacheMb == null && twPlan.residentSlots == null && twPlan.residentMb == null
                && "1".equals(twPlan.safeClamp),
                "Twinplane must stay Auto");
        EngineSetup.CacheDecision twDec = EngineSetup.decideCache(twPlan, true, true, false, 0, 11085, 6310);
        check(twDec.mb == 4810 && twDec.declaredSlots == 0 && "auto".equals(twDec.reason),
                "Twinplane Auto at 6310 MB avail must be 4810 MB: " + twDec.formatLogLine());

        // 2. User explicitly chose Auto (userOverrideMb == 0) on Sinkguard -> Auto wins over declared resident set
        ModelCatalog.ModelEntry sg = findBuiltIn(ModelCatalog.ID_SINKGUARD);
        EngineSetup.CacheEnvPlan sgAuto = EngineSetup.buildCacheEnvPlan(sg, null, 0, 0);
        check(sgAuto.cacheMb == null && sgAuto.residentSlots == null && sgAuto.residentMb == null
                && sgAuto.userOverridden,
                "Explicit Auto on Sinkguard must unset cache MB and resident set");
        EngineSetup.CacheDecision sgAutoDec = EngineSetup.decideCache(sgAuto, true, true, false, 0, 11085, 6310);
        check(sgAutoDec.mb == 4810 && sgAutoDec.declaredSlots == 0 && "auto".equals(sgAutoDec.reason),
                "Explicit Auto on Sinkguard must use Auto clamp: " + sgAutoDec.formatLogLine());
    }

    private static void testPerTurnDeterminismAndLogLine() {
        ModelCatalog.ModelEntry sg = findBuiltIn(ModelCatalog.ID_SINKGUARD);
        EngineSetup.CacheEnvPlan turn1 = EngineSetup.buildCacheEnvPlan(sg, null, -1, 0);
        EngineSetup.CacheEnvPlan turn2 = EngineSetup.buildCacheEnvPlan(sg, null, -1, 0);
        check(turn1.modelId.equals(turn2.modelId)
                && turn1.cacheMb.equals(turn2.cacheMb)
                && turn1.safeClamp.equals(turn2.safeClamp)
                && turn1.residentSlots.equals(turn2.residentSlots)
                && turn1.residentMb.equals(turn2.residentMb),
                "CacheEnvPlan must be strictly deterministic across turns");

        EngineSetup.CacheDecision dec = EngineSetup.decideCache(turn1, true, true, false, 0, 11085, 6310, 4992, 0);
        String line = dec.formatLogLine();
        check("TF_CACHE model=qwen4-sinkguard declared_slots=7051 granted_slots=7051 mb=4992 reason=resident_fit"
                .equals(line),
                "Unexpected TF_CACHE line: " + line);
    }

    private static void writePackHeader(File file, int nLayers, int nExperts, int dModel, int dFf,
                                        int flags, int keptEntries) throws Exception {
        byte[] hdr = new byte[PackVerifier.PACK_HEADER_BYTES];
        System.arraycopy(PackVerifier.PACK_MAGIC, 0, hdr, 0, 8);
        putU32Le(hdr, 8, PackVerifier.PACK_VERSION);
        putU32Le(hdr, 12, nLayers);
        putU32Le(hdr, 16, nExperts);
        putU32Le(hdr, 20, dModel);
        putU32Le(hdr, 24, dFf);
        putU32Le(hdr, 28, 4096);
        putI64Le(hdr, 32, PackVerifier.PACK_HEADER_BYTES);
        putI64Le(hdr, 40, 0L);
        putI64Le(hdr, 48, PackVerifier.PACK_HEADER_BYTES);
        putI64Le(hdr, 56, hdr.length);
        putU32Le(hdr, 220, flags);
        putU32Le(hdr, 224, keptEntries);
        try (FileOutputStream out = new FileOutputStream(file)) {
            out.write(hdr);
        }
    }

    private static void putU32Le(byte[] b, int off, int v) {
        b[off] = (byte) (v & 0xFF);
        b[off + 1] = (byte) ((v >>> 8) & 0xFF);
        b[off + 2] = (byte) ((v >>> 16) & 0xFF);
        b[off + 3] = (byte) ((v >>> 24) & 0xFF);
    }

    private static void putI64Le(byte[] b, int off, long v) {
        for (int i = 0; i < 8; i++) {
            b[off + i] = (byte) ((v >>> (8 * i)) & 0xFF);
        }
    }

    private static void deleteRecursively(File f) {
        if (f == null || !f.exists()) return;
        File[] kids = f.listFiles();
        if (kids != null) for (File k : kids) deleteRecursively(k);
        f.delete();
    }
}
