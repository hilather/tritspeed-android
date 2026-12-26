package com.thinkoff.tensorfold;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.Iterator;
import java.util.Locale;

/**
 * Lightweight, header-only pre-load validator for ternary dense body packs ({@code TFVTSBD1}),
 * runtime HF PEFT LoRA adapters ({@code .safetensors}), router overrides ({@code .safetensors}),
 * Heretic edit packs ({@code .tshe}), and ternary expert packs ({@code TFVTSPK1}).
 *
 * Reads only binary/JSON headers (typically 32 B – a few KiB) and checks exact file sizes,
 * magic/version fields, tensor names, layer types, dtypes, shapes, data offset bounds, and
 * metadata scales matching {@code engine/vulkan_m1/{ts_body,lora_adapter,router_override,heretic_edit}.zig}.
 * Never hashes multi-GB weight payloads on open.
 */
final class PackVerifier {
    private PackVerifier() {}

    // body_ts.bin (engine/vulkan_m1/ts_body.zig)
    static final byte[] BODY_MAGIC = "TFVTSBD1".getBytes(StandardCharsets.US_ASCII);
    static final int BODY_VERSION = 2;
    static final int BODY_HEADER_BYTES = 4096;
    static final int BODY_SIGN_ENTRY_BYTES = 24;
    static final int BODY_MATRIX_ENTRY_BYTES = 80;

    // experts_ts.bin (engine/vulkan_m1/ts_pack.zig)
    static final byte[] PACK_MAGIC = "TFVTSPK1".getBytes(StandardCharsets.US_ASCII);
    static final int PACK_VERSION = 1;
    static final int PACK_HEADER_BYTES = 4096;
    static final int PACK_FLAG_HAS_ABSENT = 1;
    static final int PACK_FLAG_HAS_SIDECARS = 2;
    static final int PACK_FLAG_HAS_BITCOS = 4;
    static final int PACK_KNOWN_FLAGS = PACK_FLAG_HAS_ABSENT | PACK_FLAG_HAS_SIDECARS | PACK_FLAG_HAS_BITCOS;
    private static final long MAX_PACK_META_JSON_BYTES = 2L * 1024L * 1024L;

    // heretic_experts.tshe (engine/vulkan_m1/heretic_edit.zig)
    static final byte[] HERETIC_MAGIC = "TSHE".getBytes(StandardCharsets.US_ASCII);
    static final int HERETIC_VERSION = 1;
    static final int HERETIC_HEADER_BYTES = 32;
    static final int HERETIC_MAX_RANK = 8;
    static final long HERETIC_MAX_BYTES = 256L << 20;

    // safetensors (engine/vulkan_m1/{lora_adapter,router_override}.zig)
    static final long MAX_SAFETENSORS_HEADER_BYTES = 64L * 1024L * 1024L;
    static final int LORA_MAX_RANK = 64;
    private static final int LORA_NUM_KINDS = 6;

    private static final int KIND_SH_GATE = 0;
    private static final int KIND_SH_UP = 1;
    private static final int KIND_SH_DOWN = 2;
    private static final int KIND_SELF_O_PROJ = 3;
    private static final int KIND_LIN_OUT_PROJ = 4;
    private static final int KIND_LIN_IN_PROJ_Z = 5;

    static final class Result {
        final boolean ok;
        final String error;
        final long fileBytes;
        final String summary;

        private Result(boolean ok, String error, long fileBytes, String summary) {
            this.ok = ok;
            this.error = error == null ? "" : error;
            this.fileBytes = Math.max(0L, fileBytes);
            this.summary = summary == null ? "" : summary;
        }

        static Result pass(long fileBytes, String summary) {
            return new Result(true, "", fileBytes, summary);
        }

        static Result fail(long fileBytes, String error) {
            return new Result(false, error, fileBytes, "");
        }
    }

    /**
     * Model geometry expected by {@code engine/vulkan_m1/lora_adapter.zig} and
     * {@code engine/vulkan_m1/router_override.zig}. Parsed from {@code modelDir/config.json}
     * when available, falling back to Qwen4-35B-A3B defaults when {@code config.json} is absent.
     */
    static final class ModelGeometry {
        final int nLayers;
        final int dModel;
        final int dFf;
        final int attnOutDim;
        final int valueWidth;
        final int numExperts;
        final boolean[] isLinear;

        ModelGeometry(int nLayers, int dModel, int dFf, int attnOutDim,
                      int valueWidth, int numExperts, boolean[] isLinear) {
            this.nLayers = nLayers;
            this.dModel = dModel;
            this.dFf = dFf;
            this.attnOutDim = attnOutDim;
            this.valueWidth = valueWidth;
            this.numExperts = numExperts;
            this.isLinear = isLinear;
        }

        static ModelGeometry qwen4Default() {
            int n = 40;
            boolean[] lin = new boolean[n];
            for (int l = 0; l < n; l++) {
                // Full attention on layers 3, 7, ..., 39 (10 layers); DeltaNet on remaining 30 layers.
                lin[l] = (l % 4 != 3);
            }
            return new ModelGeometry(n, 2048, 512, 4096, 4096, 256, lin);
        }

        static ModelGeometry fromModelDir(File modelDir) {
            if (modelDir == null || !modelDir.isDirectory()) return qwen4Default();
            File cfg = new File(modelDir, "config.json");
            if (!cfg.isFile() || !cfg.canRead() || cfg.length() <= 0L || cfg.length() > 4L * 1024L * 1024L) {
                return qwen4Default();
            }
            try {
                String raw = new String(Files.readAllBytes(cfg.toPath()), StandardCharsets.UTF_8);
                JSONObject root = new JSONObject(raw);
                JSONObject text = root.optJSONObject("text_config");
                if (text == null) text = root;

                int nLayers = text.optInt("num_hidden_layers", -1);
                int dModel = text.optInt("hidden_size", -1);
                int dFf = text.optInt("shared_expert_intermediate_size",
                        text.optInt("moe_intermediate_size", -1));
                int nHeads = text.optInt("num_attention_heads", -1);
                int headDim = text.optInt("head_dim", -1);
                int vHeads = text.optInt("linear_num_value_heads", -1);
                int vDim = text.optInt("linear_value_head_dim", -1);
                int nExperts = text.optInt("num_experts", 256);

                if (nLayers <= 0 || nLayers > 512 || dModel <= 0 || dFf <= 0
                        || nHeads <= 0 || headDim <= 0 || vHeads <= 0 || vDim <= 0) {
                    return qwen4Default();
                }
                int attnOutDim = nHeads * headDim;
                int valueWidth = vHeads * vDim;

                boolean[] isLinear = new boolean[nLayers];
                JSONArray layerTypes = text.optJSONArray("layer_types");
                if (layerTypes != null && layerTypes.length() == nLayers) {
                    for (int i = 0; i < nLayers; i++) {
                        String lt = layerTypes.optString(i, "");
                        if ("linear_attention".equals(lt)) {
                            isLinear[i] = true;
                        } else if ("full_attention".equals(lt) || "indexed_attention".equals(lt)) {
                            isLinear[i] = false;
                        } else {
                            return qwen4Default();
                        }
                    }
                } else {
                    int interval = text.optInt("full_attention_interval", 4);
                    if (interval <= 0) interval = 4;
                    for (int i = 0; i < nLayers; i++) {
                        isLinear[i] = ((i + 1) % interval != 0);
                    }
                }
                return new ModelGeometry(nLayers, dModel, dFf, attnOutDim, valueWidth,
                        nExperts > 0 ? nExperts : 256, isLinear);
            } catch (Exception ignored) {
                return qwen4Default();
            }
        }

        int inDim(int kind) {
            switch (kind) {
                case KIND_SH_GATE:
                case KIND_SH_UP:
                case KIND_LIN_IN_PROJ_Z:
                    return dModel;
                case KIND_SH_DOWN:
                    return dFf;
                case KIND_SELF_O_PROJ:
                    return attnOutDim;
                case KIND_LIN_OUT_PROJ:
                    return valueWidth;
                default:
                    return -1;
            }
        }

        int outDim(int kind) {
            switch (kind) {
                case KIND_SH_GATE:
                case KIND_SH_UP:
                    return dFf;
                case KIND_SH_DOWN:
                case KIND_SELF_O_PROJ:
                case KIND_LIN_OUT_PROJ:
                    return dModel;
                case KIND_LIN_IN_PROJ_Z:
                    return valueWidth;
                default:
                    return -1;
            }
        }
    }

    /**
     * Verifies a ternary dense body file ({@code body_ts.bin}) by reading ONLY its 4096-byte header
     * and checking magic ({@code TFVTSBD1}), version (2), alignment, table offsets, and exact file size
     * match against {@code file.length()}.
     */
    static Result verifyTernaryBody(File file) {
        if (file == null || !file.isFile()) return Result.fail(0L, "file not found");
        if (!file.canRead()) return Result.fail(0L, "file unreadable");
        long actualLen = file.length();
        if (actualLen < BODY_HEADER_BYTES) {
            return Result.fail(actualLen, "file too small (" + actualLen + " B, need >= " + BODY_HEADER_BYTES + " B)");
        }
        byte[] hdr = new byte[BODY_HEADER_BYTES];
        try {
            if (!readFully(file, hdr, BODY_HEADER_BYTES)) {
                return Result.fail(actualLen, "short header read");
            }
        } catch (IOException e) {
            return Result.fail(actualLen, "read error: " + e.getMessage());
        }

        if (!bytesEqual(hdr, 0, BODY_MAGIC)) {
            return Result.fail(actualLen, "bad header magic (expected TFVTSBD1)");
        }
        long ver = u32le(hdr, 8);
        if (ver != BODY_VERSION) {
            return Result.fail(actualLen, "unsupported body version " + ver + " (expected " + BODY_VERSION + ")");
        }
        long alignment = u32le(hdr, 12);
        long nSigns = u32le(hdr, 16);
        long nMatrices = u32le(hdr, 20);
        long signsOff = i64le(hdr, 24);
        long indexOff = i64le(hdr, 32);
        long namesOff = i64le(hdr, 40);
        long namesBytes = i64le(hdr, 48);
        long dataOff = i64le(hdr, 56);
        long fileBytes = i64le(hdr, 64);

        if (alignment == 0L || (alignment % 4096L) != 0L) {
            return Result.fail(actualLen, "invalid alignment " + alignment);
        }
        if (nMatrices == 0L) {
            return Result.fail(actualLen, "body header declares 0 matrices");
        }
        if (fileBytes != actualLen) {
            return Result.fail(actualLen, "size mismatch (header " + fileBytes + " B, file " + actualLen + " B)");
        }
        if (dataOff < BODY_HEADER_BYTES || dataOff > fileBytes || (dataOff % alignment) != 0L) {
            return Result.fail(actualLen, "invalid data offset " + dataOff);
        }
        long signsBytes = safeMulNonNeg(nSigns, BODY_SIGN_ENTRY_BYTES);
        long indexBytes = safeMulNonNeg(nMatrices, BODY_MATRIX_ENTRY_BYTES);
        if (signsBytes < 0L || indexBytes < 0L) {
            return Result.fail(actualLen, "table size overflow");
        }
        if (signsOff < BODY_HEADER_BYTES || !inRange(signsOff, signsBytes, dataOff)) {
            return Result.fail(actualLen, "invalid sign table range");
        }
        if (indexOff < BODY_HEADER_BYTES || !inRange(indexOff, indexBytes, dataOff)) {
            return Result.fail(actualLen, "invalid matrix index range");
        }
        if (namesOff < BODY_HEADER_BYTES || namesBytes < 0L || !inRange(namesOff, namesBytes, dataOff)) {
            return Result.fail(actualLen, "invalid tensor names range");
        }

        return Result.pass(actualLen, "TFVTSBD1 v" + ver + ", " + nMatrices + " matrices, " + nSigns + " signs");
    }

    /**
     * Verifies a runtime HF PEFT LoRA {@code .safetensors} file against the engine's exact contract
     * ({@code engine/vulkan_m1/lora_adapter.zig}) by reading ONLY the safetensors JSON header.
     */
    static Result verifyLora(File file, File modelDir) {
        return verifyLora(file, ModelGeometry.fromModelDir(modelDir));
    }

    static Result verifyLora(File file, ModelGeometry geom) {
        if (file == null || !file.isFile()) return Result.fail(0L, "file not found");
        if (!file.canRead()) return Result.fail(0L, "file unreadable");
        long fileSize = file.length();
        if (fileSize < 8L) {
            return Result.fail(fileSize, "file too small (" + fileSize + " B)");
        }
        ModelGeometry g = geom != null ? geom : ModelGeometry.qwen4Default();

        SafetensorsHeader st = readSafetensorsHeader(file, fileSize);
        if (st.error != null) {
            return Result.fail(fileSize, st.error);
        }
        JSONObject root = st.json;
        long payloadBytes = fileSize - st.dataOff;

        int nSlots = g.nLayers * LORA_NUM_KINDS;
        int[] aRank = new int[nSlots];
        int[] bRank = new int[nSlots];

        Iterator<String> keys = root.keys();
        while (keys.hasNext()) {
            String key = keys.next();
            if ("__metadata__".equals(key)) continue;

            ParsedLoraName pn = parseLoraTensorName(key);
            if (pn == null) {
                return Result.fail(fileSize, "unrecognized LoRA tensor '" + key + "'");
            }
            if (pn.layer < 0 || pn.layer >= g.nLayers) {
                return Result.fail(fileSize, "layer " + pn.layer + " out of range (model has " + g.nLayers + ") on '" + key + "'");
            }
            boolean isLin = g.isLinear[pn.layer];
            if (pn.kind == KIND_SELF_O_PROJ && isLin) {
                return Result.fail(fileSize, "self_attn.o_proj on linear_attn layer " + pn.layer);
            }
            if ((pn.kind == KIND_LIN_OUT_PROJ || pn.kind == KIND_LIN_IN_PROJ_Z) && !isLin) {
                return Result.fail(fileSize, moduleName(pn.kind) + " on self_attn layer " + pn.layer);
            }

            JSONObject ent = root.optJSONObject(key);
            if (ent == null) {
                return Result.fail(fileSize, "malformed tensor entry '" + key + "'");
            }
            String dtype = ent.optString("dtype", "");
            int elemBytes;
            if ("F32".equals(dtype)) elemBytes = 4;
            else if ("BF16".equals(dtype) || "F16".equals(dtype)) elemBytes = 2;
            else {
                return Result.fail(fileSize, "unsupported dtype '" + dtype + "' on '" + key + "'");
            }

            JSONArray sh = ent.optJSONArray("shape");
            if (sh == null || sh.length() != 2) {
                return Result.fail(fileSize, "tensor '" + key + "' must be 2D");
            }
            long s0 = parseStrictPositiveLong(sh, 0);
            long s1 = parseStrictPositiveLong(sh, 1);
            if (s0 <= 0L || s1 <= 0L || s0 > Integer.MAX_VALUE || s1 > Integer.MAX_VALUE) {
                return Result.fail(fileSize, "invalid shape on '" + key + "'");
            }

            int inDim = g.inDim(pn.kind);
            int outDim = g.outDim(pn.kind);
            int rank;
            if (!pn.isB) {
                if (s0 > LORA_MAX_RANK || s1 != inDim) {
                    return Result.fail(fileSize, "shape mismatch on '" + key + "': got ["
                            + s0 + "," + s1 + "], expected [1.." + LORA_MAX_RANK + "," + inDim + "]");
                }
                rank = (int) s0;
            } else {
                if (s0 != outDim || s1 > LORA_MAX_RANK) {
                    return Result.fail(fileSize, "shape mismatch on '" + key + "': got ["
                            + s0 + "," + s1 + "], expected [" + outDim + ",1.." + LORA_MAX_RANK + "]");
                }
                rank = (int) s1;
            }

            JSONArray offs = ent.optJSONArray("data_offsets");
            if (offs == null || offs.length() != 2) {
                return Result.fail(fileSize, "missing data_offsets on '" + key + "'");
            }
            long o0 = parseNonNegLong(offs, 0);
            long o1 = parseNonNegLong(offs, 1);
            long expectBytes = safeMulNonNeg(safeMulNonNeg(s0, s1), elemBytes);
            if (o0 < 0L || o1 < o0 || expectBytes < 0L || (o1 - o0) != expectBytes || o1 > payloadBytes) {
                return Result.fail(fileSize, "bad data_offsets on '" + key + "' (expected " + expectBytes + " B)");
            }

            int slot = pn.layer * LORA_NUM_KINDS + pn.kind;
            if (pn.isB) bRank[slot] = rank;
            else aRank[slot] = rank;
        }

        int nModules = 0;
        int maxRank = 0;
        for (int l = 0; l < g.nLayers; l++) {
            for (int k = 0; k < LORA_NUM_KINDS; k++) {
                int slot = l * LORA_NUM_KINDS + k;
                int ra = aRank[slot];
                int rb = bRank[slot];
                if (ra == 0 && rb == 0) continue;
                if (ra == 0 || rb == 0) {
                    return Result.fail(fileSize, "unpaired lora_A/lora_B at layer " + l + " " + moduleName(k));
                }
                if (ra != rb) {
                    return Result.fail(fileSize, "rank mismatch at layer " + l + " " + moduleName(k)
                            + " (A=" + ra + ", B=" + rb + ")");
                }
                nModules++;
                if (ra > maxRank) maxRank = ra;
            }
        }
        if (nModules == 0) {
            return Result.fail(fileSize, "adapter contains 0 modules");
        }

        String metaErr = validateLoraMetadataScale(root, maxRank);
        if (metaErr != null) {
            return Result.fail(fileSize, metaErr);
        }

        return Result.pass(fileSize, nModules + " modules, max rank " + maxRank);
    }

    /**
     * Verifies a router override {@code .safetensors} file against {@code engine/vulkan_m1/router_override.zig}
     * by reading ONLY its JSON header.
     */
    static Result verifyRouterOverride(File file, File modelDir) {
        return verifyRouterOverride(file, ModelGeometry.fromModelDir(modelDir));
    }

    static Result verifyRouterOverride(File file, ModelGeometry geom) {
        if (file == null || !file.isFile()) return Result.fail(0L, "file not found");
        if (!file.canRead()) return Result.fail(0L, "file unreadable");
        long fileSize = file.length();
        if (fileSize < 8L) {
            return Result.fail(fileSize, "file too small (" + fileSize + " B)");
        }
        ModelGeometry g = geom != null ? geom : ModelGeometry.qwen4Default();

        SafetensorsHeader st = readSafetensorsHeader(file, fileSize);
        if (st.error != null) {
            return Result.fail(fileSize, st.error);
        }
        JSONObject root = st.json;
        long payloadBytes = fileSize - st.dataOff;
        int matchedLayers = 0;

        Iterator<String> keys = root.keys();
        while (keys.hasNext()) {
            String key = keys.next();
            if ("__metadata__".equals(key)) continue;
            int layer = parseRouterLayer(key);
            if (layer < 0) continue;
            if (layer >= g.nLayers) {
                return Result.fail(fileSize, "router layer " + layer + " out of range (model has " + g.nLayers + ")");
            }
            JSONObject ent = root.optJSONObject(key);
            if (ent == null) return Result.fail(fileSize, "malformed router tensor '" + key + "'");
            String dtype = ent.optString("dtype", "");
            int elemBytes;
            if ("F32".equals(dtype)) elemBytes = 4;
            else if ("BF16".equals(dtype)) elemBytes = 2;
            else {
                return Result.fail(fileSize, "unsupported router dtype '" + dtype + "' on '" + key + "'");
            }
            JSONArray sh = ent.optJSONArray("shape");
            if (sh == null || sh.length() != 2) {
                return Result.fail(fileSize, "router tensor '" + key + "' must be 2D");
            }
            long s0 = parseStrictPositiveLong(sh, 0);
            long s1 = parseStrictPositiveLong(sh, 1);
            if (s0 != g.numExperts || s1 != g.dModel) {
                return Result.fail(fileSize, "router shape mismatch on '" + key + "': got ["
                        + s0 + "," + s1 + "], expected [" + g.numExperts + "," + g.dModel + "]");
            }
            JSONArray offs = ent.optJSONArray("data_offsets");
            if (offs == null || offs.length() != 2) {
                return Result.fail(fileSize, "missing data_offsets on '" + key + "'");
            }
            long o0 = parseNonNegLong(offs, 0);
            long o1 = parseNonNegLong(offs, 1);
            long expectBytes = safeMulNonNeg(safeMulNonNeg(s0, s1), elemBytes);
            if (o0 < 0L || o1 < o0 || expectBytes < 0L || (o1 - o0) != expectBytes || o1 > payloadBytes) {
                return Result.fail(fileSize, "bad data_offsets on '" + key + "'");
            }
            matchedLayers++;
        }
        if (matchedLayers == 0) {
            return Result.fail(fileSize, "no mlp.gate.weight router layers found");
        }
        return Result.pass(fileSize, matchedLayers + " router layers");
    }

    /**
     * Verifies a Heretic edit {@code .tshe} file against {@code engine/vulkan_m1/heretic_edit.zig}
     * by reading ONLY its 32-byte header.
     */
    static Result verifyHereticEdit(File file) {
        if (file == null || !file.isFile()) return Result.fail(0L, "file not found");
        if (!file.canRead()) return Result.fail(0L, "file unreadable");
        long actualLen = file.length();
        if (actualLen <= HERETIC_HEADER_BYTES) {
            return Result.fail(actualLen, "file too small (" + actualLen + " B)");
        }
        if (actualLen > HERETIC_MAX_BYTES) {
            return Result.fail(actualLen, "file exceeds 256 MiB limit");
        }
        byte[] hdr = new byte[HERETIC_HEADER_BYTES];
        try {
            if (!readFully(file, hdr, HERETIC_HEADER_BYTES)) {
                return Result.fail(actualLen, "short header read");
            }
        } catch (IOException e) {
            return Result.fail(actualLen, "read error: " + e.getMessage());
        }
        if (!bytesEqual(hdr, 0, HERETIC_MAGIC)) {
            return Result.fail(actualLen, "bad header magic (expected TSHE)");
        }
        long ver = u32le(hdr, 4);
        if (ver != HERETIC_VERSION) {
            return Result.fail(actualLen, "unsupported TSHE version " + ver + " (expected " + HERETIC_VERSION + ")");
        }
        long startLayer = u32le(hdr, 8);
        long endLayer = u32le(hdr, 12);
        long nEmbd = u32le(hdr, 16);
        long rank = u32le(hdr, 20);
        long nExpert = u32le(hdr, 24);
        long flags = u32le(hdr, 28);
        if (endLayer <= startLayer) {
            return Result.fail(actualLen, "invalid layer range " + startLayer + ".." + endLayer);
        }
        if (nEmbd == 0L || rank == 0L || rank > HERETIC_MAX_RANK || nExpert == 0L) {
            return Result.fail(actualLen, "invalid TSHE dimensions (embd=" + nEmbd + ", rank=" + rank + ", experts=" + nExpert + ")");
        }
        if ((flags & ~3L) != 0L) {
            return Result.fail(actualLen, "unsupported TSHE flags 0x" + Long.toHexString(flags));
        }
        return Result.pass(actualLen, "TSHE v" + ver + ", layers " + startLayer + ".." + endLayer + ", rank " + rank);
    }

    /** Parsed header fields from a ternary expert pack ({@code TFVTSPK1}). */
    static final class ExpertPackInfo {
        final boolean ok;
        final int nLayers;
        final int nExperts;
        final int dModel;
        final int dFf;
        final int flags;
        final int keptEntries;
        final long dataOff;
        final long dataBytes;
        final long fileBytes;
        final String error;

        private ExpertPackInfo(boolean ok, int nLayers, int nExperts, int dModel, int dFf,
                               int flags, int keptEntries, long dataOff, long dataBytes,
                               long fileBytes, String error) {
            this.ok = ok;
            this.nLayers = nLayers;
            this.nExperts = nExperts;
            this.dModel = dModel;
            this.dFf = dFf;
            this.flags = flags;
            this.keptEntries = keptEntries;
            this.dataOff = dataOff;
            this.dataBytes = Math.max(0L, dataBytes);
            this.fileBytes = Math.max(0L, fileBytes);
            this.error = error == null ? "" : error;
        }

        static ExpertPackInfo fail(long fileBytes, String error) {
            return new ExpertPackInfo(false, 0, 0, 0, 0, 0, 0, 0L, 0L, fileBytes, error);
        }

        boolean hasAbsent() {
            return (flags & PACK_FLAG_HAS_ABSENT) != 0;
        }

        boolean hasSidecars() {
            return (flags & PACK_FLAG_HAS_SIDECARS) != 0;
        }

        boolean hasBitcos() {
            return (flags & PACK_FLAG_HAS_BITCOS) != 0;
        }
    }

    /** Optional companion metadata from {@code <pack_stem>.json} (e.g. {@code experts_sg.json} or {@code experts_ts.json}). */
    static final class ExpertPackMeta {
        final boolean ok;
        final int keptTotal;
        final long residentBytes;
        final File jsonFile;

        private ExpertPackMeta(boolean ok, int keptTotal, long residentBytes, File jsonFile) {
            this.ok = ok;
            this.keptTotal = Math.max(0, keptTotal);
            this.residentBytes = Math.max(0L, residentBytes);
            this.jsonFile = jsonFile;
        }

        static ExpertPackMeta absent() {
            return new ExpertPackMeta(false, 0, 0L, null);
        }
    }

    /**
     * Reads only the first 256 bytes of a {@code TFVTSPK1} expert pack header and returns geometry,
     * flags, exact kept-expert count ({@code kept_entries} at offset 224 when pruned, else {@code nLayers * nExperts}),
     * and on-disk aligned data byte size ({@code file_bytes - data_off}).
     */
    static ExpertPackInfo inspectExpertPackHeader(File file) {
        if (file == null || !file.isFile()) return ExpertPackInfo.fail(0L, "file not found");
        if (!file.canRead()) return ExpertPackInfo.fail(0L, "file unreadable");
        long actualLen = file.length();
        if (actualLen < PACK_HEADER_BYTES) {
            return ExpertPackInfo.fail(actualLen, "file too small (" + actualLen + " B)");
        }
        byte[] hdr = new byte[256];
        try {
            if (!readFully(file, hdr, hdr.length)) {
                return ExpertPackInfo.fail(actualLen, "short header read");
            }
        } catch (IOException e) {
            return ExpertPackInfo.fail(actualLen, "read error: " + e.getMessage());
        }
        if (!bytesEqual(hdr, 0, PACK_MAGIC)) {
            return ExpertPackInfo.fail(actualLen, "bad header magic (expected TFVTSPK1)");
        }
        long ver = u32le(hdr, 8);
        if (ver != PACK_VERSION) {
            return ExpertPackInfo.fail(actualLen, "unsupported pack version " + ver + " (expected " + PACK_VERSION + ")");
        }
        long nLayers = u32le(hdr, 12);
        long nExperts = u32le(hdr, 16);
        long dModel = u32le(hdr, 20);
        long dFf = u32le(hdr, 24);
        long dataOff = i64le(hdr, 48);
        long fileBytes = i64le(hdr, 56);
        long flags = u32le(hdr, 220);
        long keptRaw = u32le(hdr, 224);
        if (fileBytes != actualLen) {
            return ExpertPackInfo.fail(actualLen, "size mismatch (header " + fileBytes + " B, file " + actualLen + " B)");
        }
        if (nLayers <= 0L || nLayers > 1024L || nExperts <= 0L || nExperts > 4096L) {
            return ExpertPackInfo.fail(actualLen, "invalid pack shape (" + nLayers + "x" + nExperts + ")");
        }
        if ((flags & ~((long) PACK_KNOWN_FLAGS)) != 0L) {
            return ExpertPackInfo.fail(actualLen, "unsupported pack flags 0x" + Long.toHexString(flags));
        }
        boolean hasAbsent = (flags & PACK_FLAG_HAS_ABSENT) != 0L;
        if (hasAbsent != (keptRaw != 0L)) {
            return ExpertPackInfo.fail(actualLen, "inconsistent pack kept_entries (" + keptRaw + ") for flags 0x" + Long.toHexString(flags));
        }
        long totalEntries = nLayers * nExperts;
        if (totalEntries > 65536L) {
            return ExpertPackInfo.fail(actualLen, "pack entry count out of range (" + totalEntries + ")");
        }
        long kept = hasAbsent ? keptRaw : totalEntries;
        if (kept <= 0L || kept > totalEntries) {
            return ExpertPackInfo.fail(actualLen, "invalid kept_entries (" + kept + " > " + totalEntries + ")");
        }
        long dataBytes = (dataOff >= PACK_HEADER_BYTES && dataOff <= fileBytes) ? (fileBytes - dataOff) : 0L;
        return new ExpertPackInfo(true, (int) nLayers, (int) nExperts, (int) dModel, (int) dFf,
                (int) flags, (int) kept, dataOff, dataBytes, actualLen, "");
    }

    /**
     * Reads optional companion pack JSON ({@code <pack_stem>.json} next to {@code packFile}, e.g.
     * {@code experts_sg.json} or {@code experts_ts.json}) written by {@code build_sinkguard_pack.py}.
     * Never probes another model's JSON in a shared folder.
     */
    static ExpertPackMeta readExpertPackMetaJson(File packFile) {
        if (packFile == null) return ExpertPackMeta.absent();
        File dir = packFile.getParentFile();
        String name = packFile.getName();
        if (dir == null || name == null || name.isEmpty()) return ExpertPackMeta.absent();
        int dot = name.lastIndexOf('.');
        String stem = dot > 0 ? name.substring(0, dot) : name;
        File metaFile = new File(dir, stem + ".json");
        if (!metaFile.isFile() || !metaFile.canRead()) return ExpertPackMeta.absent();
        long len = metaFile.length();
        if (len <= 0L || len > MAX_PACK_META_JSON_BYTES) return ExpertPackMeta.absent();
        try {
            String raw = new String(Files.readAllBytes(metaFile.toPath()), StandardCharsets.UTF_8);
            JSONObject obj = new JSONObject(raw);
            int keptTotal = obj.optInt("kept_total", obj.optInt("kept_entries", 0));
            if (keptTotal < 0 || keptTotal > 65536) keptTotal = 0;

            long residentBytes = 0L;
            long explicitBytes = obj.optLong("resident_bytes", 0L);
            if (explicitBytes > 0L) {
                residentBytes = explicitBytes;
            } else {
                int flags = obj.optInt("flags", 0);
                boolean hasSidecars = (flags & PACK_FLAG_HAS_SIDECARS) != 0;
                boolean bitcos = obj.optBoolean("bitcos", (flags & PACK_FLAG_HAS_BITCOS) != 0);
                long metaPerSlot = 256L + 12L + (hasSidecars ? 8L : 0L);
                int nTwo = Math.max(0, obj.optInt("two_plane_sinks", 0));
                int nOne = keptTotal > nTwo ? (keptTotal - nTwo) : 0;
                if (bitcos && obj.has("one_plane_aligned_mib")) {
                    double oneMib = obj.optDouble("one_plane_aligned_mib", 0.0);
                    if (Double.isFinite(oneMib) && oneMib > 0.0 && keptTotal > 0) {
                        long oneB = Math.round(oneMib * 1024.0 * 1024.0);
                        long twoB = safeMulNonNeg(nTwo, 1_376_256L);
                        long metaB = safeMulNonNeg(keptTotal, metaPerSlot);
                        if (twoB >= 0L && metaB >= 0L) {
                            residentBytes = oneB + 8192L + twoB + metaB;
                        }
                    }
                } else if (!bitcos && keptTotal > 0 && obj.optInt("one_plane_max_aligned_kb", 0) > 0) {
                    long wOne = obj.optInt("one_plane_max_aligned_kb", 0) * 1024L;
                    long wTwo = 1_376_256L;
                    long oneB = safeMulNonNeg(nOne, wOne + metaPerSlot);
                    long twoB = safeMulNonNeg(nTwo, wTwo + metaPerSlot);
                    long auxFloor = safeMulNonNeg(twoB, 8L);
                    if (oneB >= 0L && twoB >= 0L && auxFloor >= 0L) {
                        residentBytes = Math.max(oneB + twoB, auxFloor);
                    }
                }
                if (residentBytes <= 0L) {
                    long totalB = obj.optLong("total_bytes", 0L);
                    if (totalB > 0L) residentBytes = totalB;
                }
            }
            if (keptTotal <= 0 && residentBytes <= 0L) return ExpertPackMeta.absent();
            return new ExpertPackMeta(true, keptTotal, residentBytes, metaFile);
        } catch (Exception ignored) {
            return ExpertPackMeta.absent();
        }
    }

    /**
     * Lightweight header check for ternary expert packs ({@code experts_ts.bin}, {@code TFVTSPK1}),
     * used by the optional Verify files action.
     */
    static Result verifyExpertPackHeader(File file) {
        ExpertPackInfo info = inspectExpertPackHeader(file);
        if (!info.ok) return Result.fail(info.fileBytes, info.error);
        String keptPart = info.hasAbsent() ? (", " + info.keptEntries + " kept") : "";
        return Result.pass(info.fileBytes,
                "TFVTSPK1 v" + PACK_VERSION + ", " + info.nLayers + "x" + info.nExperts + " experts" + keptPart);
    }

    // ---------- Helpers ----------

    private static final class SafetensorsHeader {
        final JSONObject json;
        final long dataOff;
        final String error;

        SafetensorsHeader(JSONObject json, long dataOff, String error) {
            this.json = json;
            this.dataOff = dataOff;
            this.error = error;
        }
    }

    private static SafetensorsHeader readSafetensorsHeader(File file, long fileSize) {
        try (InputStream in = new FileInputStream(file)) {
            byte[] lb = new byte[8];
            if (!readFully(in, lb, 8)) {
                return new SafetensorsHeader(null, 0L, "short safetensors header length");
            }
            long hlen = i64le(lb, 0);
            if (hlen <= 0L || hlen > MAX_SAFETENSORS_HEADER_BYTES || 8L + hlen > fileSize) {
                return new SafetensorsHeader(null, 0L, "invalid safetensors header length " + hlen);
            }
            byte[] hb = new byte[(int) hlen];
            if (!readFully(in, hb, (int) hlen)) {
                return new SafetensorsHeader(null, 0L, "short safetensors header read");
            }
            String jsonText = new String(hb, StandardCharsets.UTF_8);
            JSONObject obj = new JSONObject(jsonText);
            return new SafetensorsHeader(obj, 8L + hlen, null);
        } catch (Exception e) {
            return new SafetensorsHeader(null, 0L, "malformed safetensors header");
        }
    }

    private static final class ParsedLoraName {
        final int layer;
        final int kind;
        final boolean isB;

        ParsedLoraName(int layer, int kind, boolean isB) {
            this.layer = layer;
            this.kind = kind;
            this.isB = isB;
        }
    }

    private static ParsedLoraName parseLoraTensorName(String name) {
        final String prefix = "model.language_model.layers.";
        if (name == null || !name.startsWith(prefix)) return null;
        String rest = name.substring(prefix.length());
        int dot = rest.indexOf('.');
        if (dot <= 0) return null;
        int layer = parseUnsignedInt(rest.substring(0, dot));
        if (layer < 0) return null;
        String tail = rest.substring(dot + 1);
        String mod;
        boolean isB;
        if (tail.endsWith(".lora_A")) {
            mod = tail.substring(0, tail.length() - ".lora_A".length());
            isB = false;
        } else if (tail.endsWith(".lora_B")) {
            mod = tail.substring(0, tail.length() - ".lora_B".length());
            isB = true;
        } else {
            return null;
        }
        int kind;
        if ("mlp.shared_expert.gate_proj".equals(mod)) kind = KIND_SH_GATE;
        else if ("mlp.shared_expert.up_proj".equals(mod)) kind = KIND_SH_UP;
        else if ("mlp.shared_expert.down_proj".equals(mod)) kind = KIND_SH_DOWN;
        else if ("self_attn.o_proj".equals(mod)) kind = KIND_SELF_O_PROJ;
        else if ("linear_attn.out_proj".equals(mod)) kind = KIND_LIN_OUT_PROJ;
        else if ("linear_attn.in_proj_z".equals(mod)) kind = KIND_LIN_IN_PROJ_Z;
        else return null;
        return new ParsedLoraName(layer, kind, isB);
    }

    private static String moduleName(int kind) {
        switch (kind) {
            case KIND_SH_GATE: return "mlp.shared_expert.gate_proj";
            case KIND_SH_UP: return "mlp.shared_expert.up_proj";
            case KIND_SH_DOWN: return "mlp.shared_expert.down_proj";
            case KIND_SELF_O_PROJ: return "self_attn.o_proj";
            case KIND_LIN_OUT_PROJ: return "linear_attn.out_proj";
            case KIND_LIN_IN_PROJ_Z: return "linear_attn.in_proj_z";
            default: return "unknown";
        }
    }

    private static int parseRouterLayer(String name) {
        final String prefix = "model.language_model.layers.";
        final String suffix = ".mlp.gate.weight";
        if (name == null || !name.startsWith(prefix) || !name.endsWith(suffix)) return -1;
        String num = name.substring(prefix.length(), name.length() - suffix.length());
        return parseUnsignedInt(num);
    }

    private static int parseUnsignedInt(String s) {
        if (s == null || s.isEmpty() || s.length() > 9) return -1;
        int v = 0;
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c < '0' || c > '9') return -1;
            v = v * 10 + (c - '0');
        }
        return v;
    }

    private static String validateLoraMetadataScale(JSONObject root, int fallbackRank) {
        JSONObject meta = root.optJSONObject("__metadata__");
        if (meta == null) {
            return "missing __metadata__ (cannot determine effective_scale)";
        }
        if (meta.has("effective_scale")) {
            Double f = parseJsonDouble(meta.opt("effective_scale"));
            if (f == null || !Double.isFinite(f)) {
                return "invalid __metadata__.effective_scale";
            }
            return null;
        }
        Object alphaObj = meta.has("lora_alpha") ? meta.opt("lora_alpha") : meta.opt("alpha");
        if (alphaObj == null) {
            return "__metadata__ has neither effective_scale nor lora_alpha";
        }
        Double alpha = parseJsonDouble(alphaObj);
        if (alpha == null || !Double.isFinite(alpha)) {
            return "invalid lora_alpha in __metadata__";
        }
        double rVal = fallbackRank;
        if (meta.has("r")) {
            Double parsedR = parseJsonDouble(meta.opt("r"));
            if (parsedR != null) rVal = parsedR;
        }
        if (!Double.isFinite(rVal) || rVal <= 0.0) {
            return "invalid rank in __metadata__";
        }
        boolean rslora = parseJsonBool(meta.opt("use_rslora"));
        double denom = rslora ? Math.sqrt(rVal) : rVal;
        double sc = alpha / denom;
        if (!Double.isFinite(sc)) {
            return "non-finite scale in __metadata__";
        }
        return null;
    }

    private static Double parseJsonDouble(Object v) {
        if (v instanceof Number) return ((Number) v).doubleValue();
        if (v instanceof String) {
            try {
                return Double.parseDouble(((String) v).trim());
            } catch (NumberFormatException e) {
                return null;
            }
        }
        return null;
    }

    private static boolean parseJsonBool(Object v) {
        if (v instanceof Boolean) return (Boolean) v;
        if (v instanceof Number) return ((Number) v).intValue() != 0;
        if (v instanceof String) {
            String s = ((String) v).trim().toLowerCase(Locale.ROOT);
            return "true".equals(s) || "1".equals(s);
        }
        return false;
    }

    private static long parseStrictPositiveLong(JSONArray arr, int idx) {
        Object o = arr.opt(idx);
        if (!(o instanceof Number)) return -1L;
        if (o instanceof Double || o instanceof Float) {
            double d = ((Number) o).doubleValue();
            if (!Double.isFinite(d) || Math.floor(d) != d) return -1L;
            return (long) d;
        }
        return ((Number) o).longValue();
    }

    private static long parseNonNegLong(JSONArray arr, int idx) {
        Object o = arr.opt(idx);
        if (!(o instanceof Number)) return -1L;
        if (o instanceof Double || o instanceof Float) {
            double d = ((Number) o).doubleValue();
            if (!Double.isFinite(d) || Math.floor(d) != d || d < 0.0) return -1L;
            return (long) d;
        }
        long v = ((Number) o).longValue();
        return v < 0L ? -1L : v;
    }

    private static boolean readFully(File f, byte[] dst, int len) throws IOException {
        try (InputStream in = new FileInputStream(f)) {
            return readFully(in, dst, len);
        }
    }

    private static boolean readFully(InputStream in, byte[] dst, int len) throws IOException {
        int off = 0;
        while (off < len) {
            int n = in.read(dst, off, len - off);
            if (n < 0) return false;
            off += n;
        }
        return true;
    }

    private static boolean bytesEqual(byte[] buf, int off, byte[] want) {
        if (buf.length < off + want.length) return false;
        for (int i = 0; i < want.length; i++) {
            if (buf[off + i] != want[i]) return false;
        }
        return true;
    }

    private static long u32le(byte[] b, int off) {
        return ((long) (b[off] & 0xFF))
                | (((long) (b[off + 1] & 0xFF)) << 8)
                | (((long) (b[off + 2] & 0xFF)) << 16)
                | (((long) (b[off + 3] & 0xFF)) << 24);
    }

    private static long i64le(byte[] b, int off) {
        return ((long) (b[off] & 0xFF))
                | (((long) (b[off + 1] & 0xFF)) << 8)
                | (((long) (b[off + 2] & 0xFF)) << 16)
                | (((long) (b[off + 3] & 0xFF)) << 24)
                | (((long) (b[off + 4] & 0xFF)) << 32)
                | (((long) (b[off + 5] & 0xFF)) << 40)
                | (((long) (b[off + 6] & 0xFF)) << 48)
                | (((long) (b[off + 7] & 0xFF)) << 56);
    }

    private static long safeMulNonNeg(long a, long b) {
        if (a < 0L || b < 0L) return -1L;
        if (a == 0L || b == 0L) return 0L;
        if (a > Long.MAX_VALUE / b) return -1L;
        return a * b;
    }

    private static boolean inRange(long off, long len, long limit) {
        return off >= 0L && len >= 0L && off <= limit && len <= limit - off;
    }
}
