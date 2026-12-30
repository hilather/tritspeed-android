package com.thinkoff.tensorfold;

import android.content.Context;
import android.content.SharedPreferences;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.RandomAccessFile;
import java.net.HttpURLConnection;
import java.net.InetAddress;
import java.net.URI;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/**
 * Multi-model catalog, manifest parser, LAN-only cleartext / HTTPS URL validator,
 * Hugging Face resolve-URL mapper, local install/import detector, and model+pack state keyer.
 *
 * No model weights or download host URLs are baked into the app: Manifest URL and File base URL
 * are user-configured settings (blank by default), and local folders can also be imported or
 * pushed via adb for offline testing before anything is hosted.
 */
final class ModelCatalog {
    private ModelCatalog() {}

    static final String PREFS = "tf.models";
    static final String PREF_MANIFEST_URL = "manifest_url";
    static final String PREF_FILE_BASE_URL = "file_base_url";
    static final String PREF_ACTIVE_MODEL_ID = "active_model_id";
    static final String CACHED_MANIFEST_FILE = "models_manifest.json";
    static final String VERIFIED_PACK_MARKER = ".tf_verified_pack";
    static final String IMPORT_STAGING_SUFFIX = ".import.tmp";
    static final String IMPORT_BACKUP_SUFFIX = ".import.bak";
    static final String IMPORT_MOVED_SUFFIX = ".import.moved";

    static final String ID_TWINPLANE = "qwen4-twinplane";
    static final String ID_ONEPLANE = "qwen4-oneplane";
    static final String ID_SINKGUARD = "qwen4-sinkguard";
    static final String FOLDER_TWINPLANE = "Qwen4-35B-A3B-Heretic-NVFP4";
    static final String FOLDER_ONEPLANE = "Qwen4-35B-A3B-OnePlane";
    static final String PACK_TWINPLANE = "experts_ts.bin";
    static final String PACK_ONEPLANE = "experts_oneplane.bin";
    static final String BODY_DEFAULT = "body_ts.bin";
    static final String LORA_TWINPLANE = "lora_tw_r1.safetensors";
    static final String HERETIC_TWINPLANE = "heretic_experts.tshe";
    /** Sinkguard lives in the Twinplane folder and shares its base model files (and body_ts.bin). */
    static final String PACK_SINKGUARD = "experts_sg.bin";
    static final String BODY_SINKGUARD = "body_ts.bin";
    static final String LORA_SINKGUARD = "lora_sg.safetensors";
    static final String ROUTER_SINKGUARD = "router_sg.safetensors";
    /** Declared kept-expert resident sets for built-in full-residency phone packs (overridden by pack header when present). */
    static final int RESIDENT_SLOTS_SINKGUARD = 7051;
    static final int RESIDENT_SLOTS_ONEPLANE = 7503;

    private static final int MAX_URL_LEN = 512;
    private static final int MAX_MANIFEST_BYTES = 2 * 1024 * 1024;
    private static final int MAX_REDIRECTS = 5;
    private static final int CONNECT_TIMEOUT_MS = 15_000;
    private static final int READ_TIMEOUT_MS = 30_000;
    private static final long ONE_GIB = 1024L * 1024L * 1024L;
    private static final int HASH_SAMPLE_BYTES = 64 * 1024;

    enum PackKind {
        TWINPLANE("twinplane", "Twinplane"),
        ONEPLANE("oneplane", "One-Plane");

        final String wire;
        final String label;

        PackKind(String wire, String label) {
            this.wire = wire;
            this.label = label;
        }

        static PackKind parse(String raw) throws IOException {
            if (raw == null) throw new IOException("Missing packKind");
            String k = raw.trim().toLowerCase(Locale.ROOT);
            if ("twinplane".equals(k) || "twin-plane".equals(k) || "twin_plane".equals(k)) return TWINPLANE;
            if ("oneplane".equals(k) || "one-plane".equals(k) || "one_plane".equals(k)) return ONEPLANE;
            throw new IOException("Unsupported packKind: " + raw);
        }
    }

    static final class ModelEntry {
        final String id;
        final String name;
        final String shortName;
        final String description;
        final String folder;
        final PackKind packKind;
        final String packFile;
        final String bodyFile;
        final String loraFile;
        /** Router replacement file in the model folder for this model only; empty = legacy router_override.safetensors. */
        final String routerFile;
        final boolean hereticEdit;
        final String hereticFile;
        final int recommendedCacheMb;
        /** Declared resident expert slot count (0 = streaming / undeclared). */
        final int residentExpertSlots;
        /** Declared resident expert cache size in bytes (0 = derive from pack or recommendedCacheMb). */
        final long residentExpertBytes;
        final long minFreeBytes;
        final long totalBytes;
        final String repo;
        final String revision;
        final String requiresCap;
        final String licenseName;
        final List<ModelDownloader.ManifestFile> files;
        final List<ModelDownloader.ManifestCopy> copies;

        ModelEntry(String id, String name, String shortName, String description, String folder,
                   PackKind packKind, String packFile, boolean hereticEdit, int recommendedCacheMb,
                   long minFreeBytes, long totalBytes, String repo, String revision, String requiresCap,
                   String licenseName, List<ModelDownloader.ManifestFile> files,
                   List<ModelDownloader.ManifestCopy> copies) {
            this(id, name, shortName, description, folder, packKind, packFile, "", "", "", hereticEdit, "",
                    recommendedCacheMb, minFreeBytes, totalBytes, repo, revision, requiresCap,
                    licenseName, files, copies);
        }

        ModelEntry(String id, String name, String shortName, String description, String folder,
                   PackKind packKind, String packFile, String bodyFile, boolean hereticEdit,
                   int recommendedCacheMb, long minFreeBytes, long totalBytes, String repo,
                   String revision, String requiresCap, String licenseName,
                   List<ModelDownloader.ManifestFile> files,
                   List<ModelDownloader.ManifestCopy> copies) {
            this(id, name, shortName, description, folder, packKind, packFile, bodyFile, "", "", hereticEdit, "",
                    recommendedCacheMb, minFreeBytes, totalBytes, repo, revision, requiresCap,
                    licenseName, files, copies);
        }

        ModelEntry(String id, String name, String shortName, String description, String folder,
                   PackKind packKind, String packFile, String bodyFile, String loraFile, boolean hereticEdit,
                   int recommendedCacheMb, long minFreeBytes, long totalBytes, String repo,
                   String revision, String requiresCap, String licenseName,
                   List<ModelDownloader.ManifestFile> files,
                   List<ModelDownloader.ManifestCopy> copies) {
            this(id, name, shortName, description, folder, packKind, packFile, bodyFile, loraFile, "",
                    hereticEdit, "", recommendedCacheMb, minFreeBytes, totalBytes, repo, revision,
                    requiresCap, licenseName, files, copies);
        }

        ModelEntry(String id, String name, String shortName, String description, String folder,
                   PackKind packKind, String packFile, String bodyFile, String loraFile, String routerFile,
                   boolean hereticEdit, int recommendedCacheMb, long minFreeBytes, long totalBytes, String repo,
                   String revision, String requiresCap, String licenseName,
                   List<ModelDownloader.ManifestFile> files,
                   List<ModelDownloader.ManifestCopy> copies) {
            this(id, name, shortName, description, folder, packKind, packFile, bodyFile, loraFile, routerFile,
                    hereticEdit, "", recommendedCacheMb, minFreeBytes, totalBytes, repo, revision,
                    requiresCap, licenseName, files, copies);
        }

        ModelEntry(String id, String name, String shortName, String description, String folder,
                   PackKind packKind, String packFile, String bodyFile, String loraFile, String routerFile,
                   boolean hereticEdit, String hereticFile,
                   int recommendedCacheMb, long minFreeBytes, long totalBytes, String repo,
                   String revision, String requiresCap, String licenseName,
                   List<ModelDownloader.ManifestFile> files,
                   List<ModelDownloader.ManifestCopy> copies) {
            this(id, name, shortName, description, folder, packKind, packFile, bodyFile, loraFile, routerFile,
                    hereticEdit, hereticFile, recommendedCacheMb, 0, 0L, minFreeBytes, totalBytes, repo,
                    revision, requiresCap, licenseName, files, copies);
        }

        ModelEntry(String id, String name, String shortName, String description, String folder,
                   PackKind packKind, String packFile, String bodyFile, String loraFile, String routerFile,
                   boolean hereticEdit, String hereticFile,
                   int recommendedCacheMb, int residentExpertSlots, long residentExpertBytes,
                   long minFreeBytes, long totalBytes, String repo,
                   String revision, String requiresCap, String licenseName,
                   List<ModelDownloader.ManifestFile> files,
                   List<ModelDownloader.ManifestCopy> copies) {
            this.id = id;
            this.name = name;
            this.shortName = (shortName == null || shortName.trim().isEmpty()) ? name : shortName.trim();
            this.description = description == null ? "" : description.trim();
            this.folder = folder;
            this.packKind = packKind;
            this.packFile = packFile;
            this.bodyFile = bodyFile == null ? "" : bodyFile.trim();
            this.loraFile = loraFile == null ? "" : loraFile.trim();
            this.routerFile = routerFile == null ? "" : routerFile.trim();
            // Enforce one-plane invariants regardless of manifest claims: always gated and Heretic off.
            this.hereticEdit = packKind != PackKind.ONEPLANE && hereticEdit;
            this.hereticFile = !this.hereticEdit ? "" : (hereticFile == null ? "" : hereticFile.trim());
            this.recommendedCacheMb = Math.max(0, recommendedCacheMb);
            this.residentExpertSlots = Math.max(0, residentExpertSlots);
            this.residentExpertBytes = Math.max(0L, residentExpertBytes);
            this.totalBytes = Math.max(0L, totalBytes);
            this.minFreeBytes = minFreeBytes > 0L ? minFreeBytes : (this.totalBytes > 0L ? this.totalBytes + ONE_GIB : 0L);
            this.repo = repo == null ? "" : repo.trim();
            this.revision = revision == null ? "" : revision.trim();
            this.requiresCap = packKind == PackKind.ONEPLANE
                    ? EngineCaps.FLAG_ONE_PLANE_PACK
                    : (requiresCap == null ? "" : requiresCap.trim().toLowerCase(Locale.ROOT));
            this.licenseName = (licenseName == null || licenseName.trim().isEmpty())
                    ? "Apache License 2.0" : licenseName.trim();
            this.files = files == null ? Collections.emptyList() : Collections.unmodifiableList(new ArrayList<>(files));
            this.copies = copies == null ? Collections.emptyList() : Collections.unmodifiableList(new ArrayList<>(copies));
        }

        boolean isVisible(EngineCaps caps) {
            if (requiresCap.isEmpty()) return true;
            return caps != null && caps.hasFlag(requiresCap);
        }

        boolean hasDownloadFiles() {
            return !files.isEmpty();
        }

        /** Returns the pinned SHA-256 of {@link #packFile} from the manifest if present, else empty. */
        String manifestPackSha256() {
            if (packFile == null || packFile.isEmpty()) return "";
            for (ModelDownloader.ManifestFile f : files) {
                if (packFile.equals(f.path)) return f.sha256;
            }
            return "";
        }

        /** Converts this catalog entry to a {@link ModelDownloader.Manifest} for downloading/checking. */
        ModelDownloader.Manifest toDownloaderManifest() {
            String effectiveRepo = !repo.isEmpty() ? repo : "local/" + id;
            String effectiveRev = !revision.isEmpty() ? revision : "main";
            return new ModelDownloader.Manifest(
                    2, name, folder, effectiveRepo, effectiveRev,
                    licenseName, "", totalBytes, files, copies);
        }
    }

    /**
     * Built-in model cards shown before any remote manifest is fetched. Contains metadata only:
     * zero download host URLs and zero weight files are baked into the app.
     */
    static List<ModelEntry> defaultEntries() {
        ModelEntry twinplane = new ModelEntry(
                ID_TWINPLANE,
                "Qwen4 Twinplane",
                "Twinplane",
                "Best quality (~13 GB expert pack + P953 ternary body + attention LoRA + Heretic experts-only edit). Streams experts through the default expert cache.",
                FOLDER_TWINPLANE,
                PackKind.TWINPLANE,
                PACK_TWINPLANE,
                BODY_DEFAULT,
                LORA_TWINPLANE,
                "",                     // No router override on Twinplane
                true,                   // Heretic expert edit enabled (experts-only)
                HERETIC_TWINPLANE,
                0,                      // 0 = default auto cache picker (~5.4 GB on 12-16 GB phones)
                15L * ONE_GIB,
                13L * ONE_GIB,
                "",
                "",
                "",
                "Apache License 2.0",
                Collections.emptyList(),
                Collections.emptyList());

        ModelEntry oneplane = new ModelEntry(
                ID_ONEPLANE,
                "Qwen4 One-Plane (Phone)",
                "One-Plane",
                "Faster phone build (~5.2 GB, all experts resident in memory). Lower storage and higher decode speed.",
                FOLDER_ONEPLANE,
                PackKind.ONEPLANE,
                PACK_ONEPLANE,
                "",
                "",
                "",
                false,  // Heretic edit unset for one-plane phone pack
                "",
                5000,   // 5,000 MB holds all 7,503 experts; 5,300 MB was killed for low memory on a 12 GB phone
                RESIDENT_SLOTS_ONEPLANE,
                0L,
                7L * ONE_GIB,
                Math.round(5.2 * ONE_GIB),
                "",
                "",
                EngineCaps.FLAG_ONE_PLANE_PACK,
                "Apache License 2.0",
                Collections.emptyList(),
                Collections.emptyList());

        ModelEntry sinkguard = new ModelEntry(
                ID_SINKGUARD,
                "Qwen4 Sinkguard",
                "Sinkguard",
                "Fast phone build (~5.2 GB expert pack, all experts resident). Shares the Twinplane folder's base files and adds its own adapter, body and router.",
                FOLDER_TWINPLANE,
                PackKind.ONEPLANE,
                PACK_SINKGUARD,
                BODY_SINKGUARD,
                LORA_SINKGUARD,
                ROUTER_SINKGUARD,
                false,  // Heretic edit off: Sinkguard carries its own adapter and router
                "",
                5000,   // all 7,051 kept experts resident, as on the One-Plane pack
                RESIDENT_SLOTS_SINKGUARD,
                0L,
                7L * ONE_GIB,
                Math.round(6.8 * ONE_GIB),
                "",
                "",
                EngineCaps.FLAG_ONE_PLANE_PACK,
                "Apache License 2.0",
                Collections.emptyList(),
                Collections.emptyList());

        return Collections.unmodifiableList(Arrays.asList(twinplane, sinkguard, oneplane));
    }

    /** Parses a multi-model JSON manifest (schema 1) into validated {@link ModelEntry} cards. */
    static List<ModelEntry> parseCatalogJson(String jsonText) throws Exception {
        if (jsonText == null || jsonText.trim().isEmpty()) {
            throw new IOException("Empty model catalog manifest");
        }
        JSONObject root = new JSONObject(jsonText);
        int schema = root.optInt("schema", 1);
        if (schema != 1) {
            throw new IOException("Unsupported model catalog schema: " + schema);
        }
        JSONArray arr = root.getJSONArray("models");
        if (arr.length() == 0) {
            throw new IOException("Model catalog contains no models");
        }
        List<ModelEntry> out = new ArrayList<>(arr.length());
        Set<String> seenIds = new HashSet<>();
        Set<String> seenFolders = new HashSet<>();
        for (int i = 0; i < arr.length(); i++) {
            JSONObject mo = arr.getJSONObject(i);
            String id = mo.getString("id").trim();
            validateModelId(id);
            if (!seenIds.add(id)) {
                throw new IOException("Duplicate model id in catalog: " + id);
            }
            String name = mo.getString("name").trim();
            if (name.isEmpty()) throw new IOException("Empty model name for " + id);
            String shortName = mo.optString("shortName", "").trim();
            String description = mo.optString("description", "").trim();
            String folder = mo.optString("folder", id).trim();
            ModelDownloader.validateFolder(folder);
            if (!seenFolders.add(folder)) {
                throw new IOException("Duplicate model folder in catalog (each model must live at its own path): " + folder);
            }

            PackKind packKind = PackKind.parse(mo.getString("packKind"));
            String defaultPackFile = packKind == PackKind.ONEPLANE ? PACK_ONEPLANE : PACK_TWINPLANE;
            String packFile = mo.optString("packFile", defaultPackFile).trim();
            ModelDownloader.validateRelativePath(packFile);
            String bodyFile = mo.optString("bodyFile", "").trim();
            if (!bodyFile.isEmpty()) ModelDownloader.validateRelativePath(bodyFile);
            String loraFile = mo.optString("loraFile", "").trim();
            if (!loraFile.isEmpty()) ModelDownloader.validateRelativePath(loraFile);
            String routerFile = mo.optString("routerFile", "").trim();
            if (!routerFile.isEmpty()) ModelDownloader.validateRelativePath(routerFile);

            boolean hereticEdit = packKind == PackKind.ONEPLANE
                    ? false
                    : mo.optBoolean("hereticEdit", true);
            String hereticFile = mo.optString("hereticFile", "").trim();
            if (!hereticFile.isEmpty()) ModelDownloader.validateRelativePath(hereticFile);
            int recCacheMb = mo.optInt("recommendedCacheMb",
                    packKind == PackKind.ONEPLANE ? 5000 : 0);
            if (recCacheMb < 0 || recCacheMb > EngineSetup.MAX_CACHE_MB) {
                throw new IOException("Invalid recommendedCacheMb for " + id + ": " + recCacheMb);
            }
            int resSlots = mo.optInt("residentExpertSlots", 0);
            if (resSlots < 0 || resSlots > 65536) {
                throw new IOException("Invalid residentExpertSlots for " + id + ": " + resSlots);
            }
            long resBytes = mo.optLong("residentExpertBytes", 0L);
            if (resBytes < 0L || resBytes > 16L * ONE_GIB) {
                throw new IOException("Invalid residentExpertBytes for " + id + ": " + resBytes);
            }

            String repo = mo.optString("repo", "").trim();
            if (!repo.isEmpty()) ModelDownloader.validateRepo(repo);
            String revision = mo.optString("revision", "").trim();
            if (!revision.isEmpty()) ModelDownloader.validateRevision(revision);
            String requiresCap = packKind == PackKind.ONEPLANE
                    ? EngineCaps.FLAG_ONE_PLANE_PACK
                    : mo.optString("requiresCap", "").trim();
            String licenseName = mo.optString("licenseName", "Apache License 2.0").trim();

            JSONArray filesArr = mo.optJSONArray("files");
            List<ModelDownloader.ManifestFile> files = new ArrayList<>();
            long summedSize = 0L;
            if (filesArr != null) {
                for (int fi = 0; fi < filesArr.length(); fi++) {
                    JSONObject fo = filesArr.getJSONObject(fi);
                    String p = fo.getString("path");
                    ModelDownloader.validateRelativePath(p);
                    long sz = fo.getLong("size");
                    if (sz <= 0L) throw new IOException("Non-positive file size for " + p);
                    String sha = fo.getString("sha256").trim().toLowerCase(Locale.US);
                    if (!sha.matches("[0-9a-f]{64}")) {
                        throw new IOException("Invalid sha256 for " + p);
                    }
                    String fRepo = fo.has("repo") && !fo.isNull("repo") ? fo.getString("repo").trim() : null;
                    String fRev = fo.has("revision") && !fo.isNull("revision") ? fo.getString("revision").trim() : null;
                    if (fRepo != null && !fRepo.isEmpty()) ModelDownloader.validateRepo(fRepo);
                    if (fRev != null && !fRev.isEmpty()) ModelDownloader.validateRevision(fRev);
                    files.add(new ModelDownloader.ManifestFile(p, sz, sha, fRepo, fRev));
                    summedSize += sz;
                }
            }
            long totalBytes = mo.has("totalBytes") ? mo.getLong("totalBytes") : summedSize;
            if (!files.isEmpty() && totalBytes != summedSize) {
                throw new IOException("totalBytes mismatch for " + id + " (declared " + totalBytes + ", sum " + summedSize + ")");
            }
            long minFreeBytes = mo.optLong("minFreeBytes", totalBytes > 0L ? totalBytes + ONE_GIB : 0L);
            if (minFreeBytes < 0L) throw new IOException("Negative minFreeBytes for " + id);

            List<ModelDownloader.ManifestCopy> copies = new ArrayList<>();
            JSONArray copiesArr = mo.optJSONArray("copies");
            if (copiesArr != null) {
                for (int ci = 0; ci < copiesArr.length(); ci++) {
                    JSONObject co = copiesArr.getJSONObject(ci);
                    String p = co.getString("path");
                    String from = co.getString("from");
                    ModelDownloader.validateRelativePath(p);
                    ModelDownloader.validateRelativePath(from);
                    copies.add(new ModelDownloader.ManifestCopy(p, from));
                }
            }

            out.add(new ModelEntry(id, name, shortName, description, folder, packKind, packFile,
                    bodyFile, loraFile, routerFile, hereticEdit, hereticFile,
                    recCacheMb, resSlots, resBytes, minFreeBytes, totalBytes, repo, revision, requiresCap,
                    licenseName, files, copies));
        }
        return Collections.unmodifiableList(out);
    }

    static void validateModelId(String id) throws IOException {
        if (id == null || id.isEmpty() || id.length() > 64
                || id.contains("__") || !id.matches("[a-zA-Z0-9._-]+")) {
            throw new IOException("Unsafe model id: " + id);
        }
    }

    // ---------- URL validation (cleartext allowed ONLY for private LAN ranges) ----------

    /**
     * Checks whether a resolved {@link InetAddress} belongs strictly to an allowed private LAN range:
     * loopback (127/8, ::1), RFC 1918 (10/8, 172.16/12, 192.168/16), CGNAT/Tailscale (100.64/10),
     * or IPv6 ULA (fc00::/7), including IPv4-mapped IPv6 addresses. Rejects public IPs, 0/8,
     * link-local/cloud metadata (169.254/16, fe80::/10), and multicast.
     */
    static boolean isPrivateInetAddress(InetAddress addr) {
        if (addr == null) return false;
        byte[] raw = addr.getAddress();
        if (raw == null) return false;
        if (raw.length == 4) {
            return isPrivateIpv4Bytes(raw[0] & 0xFF, raw[1] & 0xFF);
        }
        if (raw.length == 16) {
            if (addr.isLoopbackAddress()) return true;
            // IPv4-mapped IPv6: ::ffff:a.b.c.d
            boolean v4Mapped = true;
            for (int i = 0; i < 10; i++) if (raw[i] != 0) { v4Mapped = false; break; }
            if (v4Mapped && (raw[10] & 0xFF) == 0xFF && (raw[11] & 0xFF) == 0xFF) {
                return isPrivateIpv4Bytes(raw[12] & 0xFF, raw[13] & 0xFF);
            }
            // IPv6 ULA: fc00::/7
            return (raw[0] & 0xFE) == 0xFC;
        }
        return false;
    }

    private static boolean isPrivateIpv4Bytes(int a, int b) {
        if (a == 10) return true;                         // 10.0.0.0/8
        if (a == 172 && b >= 16 && b <= 31) return true;  // 172.16.0.0/12
        if (a == 192 && b == 168) return true;            // 192.168.0.0/16
        if (a == 127) return true;                        // 127.0.0.0/8 loopback
        if (a == 100 && b >= 64 && b <= 127) return true; // 100.64.0.0/10 CGNAT / Tailscale
        return false;
    }

    /**
     * Syntactic pre-check for local-network hostnames/IPs before connecting.
     * Rejects all-digit labels (such as decimal-encoded public IPs like "134744072" or "0"),
     * octal/hex IP forms, cloud metadata, and public domains. Before every cleartext HTTP
     * connection, {@link #verifyResolvedPrivateLanHost(String)} ALSO resolves DNS and requires
     * every returned {@link InetAddress} to satisfy {@link #isPrivateInetAddress}.
     */
    static boolean isPrivateLanHost(String rawHost) {
        if (rawHost == null) return false;
        String h = rawHost.trim().toLowerCase(Locale.ROOT);
        if (h.isEmpty()) return false;
        if (h.startsWith("[") && h.endsWith("]")) {
            h = h.substring(1, h.length() - 1);
        }
        if (h.isEmpty()) return false;
        if ("localhost".equals(h) || "::1".equals(h)) return true;

        // Reject all-digit labels (decimal IPv4 tricks like "134744072" or "0") and hex-literal labels
        if (h.matches("[0-9]+") || h.startsWith("0x")) return false;

        // IPv6 literal check
        if (h.indexOf(':') >= 0) {
            if ("0:0:0:0:0:0:0:1".equals(h)) return true;
            if (h.length() >= 2 && (h.startsWith("fc") || h.startsWith("fd"))) {
                char c2 = h.length() >= 3 ? h.charAt(2) : ':';
                if (c2 == ':' || isHex(c2)) return true;
            }
            return false;
        }

        // Strict dotted-quad IPv4 check (rejects leading-zero octal forms like 010.0.0.1)
        String[] parts = h.split("\\.", -1);
        if (parts.length == 4) {
            boolean numericQuad = true;
            int[] oct = new int[4];
            for (int i = 0; i < 4; i++) {
                String p = parts[i];
                if (p.isEmpty() || p.length() > 3 || !p.matches("[0-9]+")) {
                    numericQuad = false;
                    break;
                }
                if (p.length() > 1 && p.charAt(0) == '0') return false; // reject octal ambiguity
                int v = Integer.parseInt(p);
                if (v < 0 || v > 255) return false;
                oct[i] = v;
            }
            if (numericQuad) {
                return isPrivateIpv4Bytes(oct[0], oct[1]);
            }
        }
        // Reject partial numeric dotted forms (e.g. "127.1", "10.0.1") or all-digit final label
        if (parts.length >= 2) {
            boolean allLabelsNumeric = true;
            for (String p : parts) {
                if (p.isEmpty() || (!p.matches("[0-9]+") && !p.matches("0x[0-9a-f]+"))) {
                    allLabelsNumeric = false;
                    break;
                }
            }
            if (allLabelsNumeric) return false;
            String last = parts[parts.length - 1];
            if (last.matches("[0-9]+")) return false;
        }

        // Local hostnames (resolved and verified against private IP ranges before any HTTP connect)
        if (h.endsWith(".local") || h.endsWith(".lan") || h.endsWith(".home.arpa") || h.endsWith(".internal")) {
            return h.length() > 6 && !h.startsWith(".");
        }
        return !h.contains(".") && h.matches("[a-z0-9][a-z0-9-]{0,62}") && h.matches(".*[a-z-].*");
    }

    /** Pure-Java validator for a resolved host's address list before cleartext HTTP. */
    static String validateResolvedHostForHttp(String host, InetAddress[] addrs) {
        if (!isPrivateLanHost(host)) {
            return "Refused cleartext HTTP to non-LAN host: " + host;
        }
        if (addrs == null || addrs.length == 0) {
            return "Could not resolve local-network host: " + host;
        }
        for (InetAddress a : addrs) {
            if (!isPrivateInetAddress(a)) {
                return "Refused cleartext HTTP: " + host + " resolved to non-private address ("
                        + (a == null ? "null" : a.getHostAddress()) + ")";
            }
        }
        return null;
    }

    /** Resolves {@code host} via DNS and requires every returned address to be in a private LAN range. */
    static void verifyResolvedPrivateLanHost(String host) throws IOException {
        if (!isPrivateLanHost(host)) {
            throw new IOException("Refused cleartext HTTP to non-LAN host: " + host);
        }
        String clean = host.trim();
        if (clean.startsWith("[") && clean.endsWith("]")) {
            clean = clean.substring(1, clean.length() - 1);
        }
        InetAddress[] addrs = InetAddress.getAllByName(clean);
        String err = validateResolvedHostForHttp(host, addrs);
        if (err != null) throw new IOException(err);
    }

    private static boolean isHex(char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    }

    /**
     * Validates a Manifest URL or File base URL.
     * Blank is valid (returns null). Public hosts require {@code https://}; plain {@code http://}
     * is permitted ONLY for private local-network addresses ({@link #isPrivateLanHost}).
     */
    static String validateModelUrl(String raw, boolean isBaseUrl) {
        if (raw == null || raw.trim().isEmpty()) return null;
        String s = raw.trim();
        if (s.length() > MAX_URL_LEN) return "URL is too long (max " + MAX_URL_LEN + " chars)";
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c <= 0x20 || c == 0x7F) return "URL contains spaces or control characters";
        }
        try {
            URI u = new URI(s);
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
            if ("http".equalsIgnoreCase(scheme) && !isPrivateLanHost(host)) {
                return "Plain http:// is only allowed for private local-network addresses; use https:// for public hosts";
            }
            if (u.getRawFragment() != null) {
                return "URL must not include a #fragment";
            }
            if (isBaseUrl && u.getRawQuery() != null) {
                return "File base URL must not include a ?query";
            }
            new URL(s);
            return null;
        } catch (Exception e) {
            return isBaseUrl
                    ? "Malformed URL (example: http://192.168.1.50:8000 or https://huggingface.co)"
                    : "Malformed URL (example: http://192.168.1.50:8000/models.json)";
        }
    }

    static boolean isHuggingFaceHost(String urlStr) {
        if (urlStr == null || urlStr.trim().isEmpty()) return false;
        try {
            String host = new URI(urlStr.trim()).getHost();
            if (host == null) return false;
            String h = host.toLowerCase(Locale.ROOT);
            return "huggingface.co".equals(h) || "www.huggingface.co".equals(h) || "hf.co".equals(h);
        } catch (Exception e) {
            return false;
        }
    }

    /**
     * Resolves the effective File base URL: uses {@code fileBaseUrl} when configured, otherwise
     * derives the parent directory of {@code manifestUrl} (e.g. {@code http://192.168.1.50:8000/models.json}
     * becomes {@code http://192.168.1.50:8000}). Returns empty string when neither is configured.
     */
    static String effectiveBaseUrl(String fileBaseUrl, String manifestUrl) {
        if (fileBaseUrl != null && !fileBaseUrl.trim().isEmpty() && validateModelUrl(fileBaseUrl, true) == null) {
            return ModelDownloader.normalizeBaseUrl(fileBaseUrl);
        }
        if (manifestUrl != null && !manifestUrl.trim().isEmpty() && validateModelUrl(manifestUrl, false) == null) {
            try {
                URI u = new URI(manifestUrl.trim());
                String path = u.getRawPath();
                String parentPath = "";
                if (path != null && !path.isEmpty()) {
                    int slash = path.lastIndexOf('/');
                    if (slash > 0) parentPath = path.substring(0, slash);
                }
                StringBuilder sb = new StringBuilder();
                sb.append(u.getScheme().toLowerCase(Locale.ROOT)).append("://");
                String host = u.getHost();
                if (host.indexOf(':') >= 0 && !host.startsWith("[")) sb.append('[').append(host).append(']');
                else sb.append(host);
                if (u.getPort() != -1) sb.append(':').append(u.getPort());
                sb.append(parentPath);
                String derived = ModelDownloader.normalizeBaseUrl(sb.toString());
                if (validateModelUrl(derived, true) == null) return derived;
            } catch (Exception ignored) {}
        }
        return "";
    }

    /**
     * Resolves the full download URL for one file in a model entry.
     * Supports both:
     *  - Local-network HTTP folders (e.g. {@code http://192.168.1.50:8000/<folder>/<path>})
     *  - Hugging Face resolve-URL layout ({@code https://huggingface.co/<repo>/resolve/<rev>/<path>},
     *    or {@code https://huggingface.co/<repo>} + {@code /resolve/<rev>/<path>},
     *    or {@code https://huggingface.co/<repo>/resolve/<rev>} + {@code /<path>})
     * so moving from LAN to Hugging Face later requires only changing the base URL.
     */
    static String resolveDownloadUrl(ModelEntry entry, ModelDownloader.ManifestFile file, String effectiveBase) throws IOException {
        if (entry == null || file == null) throw new IOException("Missing model or file entry");
        String base = effectiveBase == null ? "" : ModelDownloader.normalizeBaseUrl(effectiveBase);
        if (base.isEmpty()) {
            throw new IOException("No download URL configured. Set Manifest URL or File base URL in Settings → Models.");
        }
        String urlErr = validateModelUrl(base, true);
        if (urlErr != null) throw new IOException(urlErr);

        if (isHuggingFaceHost(base)) {
            try {
                URI u = new URI(base);
                String path = u.getRawPath();
                if (path == null) path = "";
                while (path.endsWith("/")) path = path.substring(0, path.length() - 1);
                String effRepo = (file.repo != null && !file.repo.isEmpty()) ? file.repo : entry.repo;
                String effRev = (file.revision != null && !file.revision.isEmpty()) ? file.revision : entry.revision;
                if (effRev.isEmpty()) effRev = "main";

                if (path.contains("/resolve/")) {
                    return base + "/" + file.path;
                }
                if (path.isEmpty()) {
                    if (effRepo.isEmpty()) {
                        throw new IOException("Hugging Face base URL needs a repo path (e.g. https://huggingface.co/owner/repo) or manifest repo field.");
                    }
                    return base + "/" + effRepo + "/resolve/" + effRev + "/" + file.path;
                }
                // Base URL already includes /owner/repo -> append /resolve/<rev>/<file.path>
                return base + "/resolve/" + effRev + "/" + file.path;
            } catch (IOException ioe) {
                throw ioe;
            } catch (Exception e) {
                throw new IOException("Invalid Hugging Face base URL: " + base, e);
            }
        }

        // Static LAN HTTP or HTTPS mirror: append /<folder>/<file.path> unless base already ends with /<folder>
        if (entry.folder != null && !entry.folder.isEmpty() && !base.endsWith("/" + entry.folder)) {
            return base + "/" + entry.folder + "/" + file.path;
        }
        return base + "/" + file.path;
    }

    /** Fetches and validates a remote catalog manifest JSON (HTTPS or private-LAN HTTP only). */
    static String fetchManifestJson(String manifestUrl) throws Exception {
        String err = validateModelUrl(manifestUrl, false);
        if (err != null) throw new IOException(err);
        String current = manifestUrl.trim();
        URL initial = new URL(current);
        boolean isLan = isPrivateLanHost(initial.getHost());

        for (int hop = 0; hop < MAX_REDIRECTS; hop++) {
            URL curUrl = new URL(current);
            String hopErr = validateManifestHop(initial, curUrl, hop, isLan);
            if (hopErr != null) throw new IOException(hopErr);
            if ("http".equalsIgnoreCase(curUrl.getProtocol())) {
                verifyResolvedPrivateLanHost(curUrl.getHost());
            }

            HttpURLConnection conn = (HttpURLConnection) curUrl.openConnection();
            conn.setInstanceFollowRedirects(false);
            conn.setConnectTimeout(CONNECT_TIMEOUT_MS);
            conn.setReadTimeout(READ_TIMEOUT_MS);
            conn.setRequestProperty("User-Agent", AppInfo.USER_AGENT);
            try {
                int code = conn.getResponseCode();
                if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                    String loc = conn.getHeaderField("Location");
                    if (loc == null || loc.isEmpty()) throw new IOException("Redirect without Location");
                    current = new URL(curUrl, loc).toString();
                    continue;
                }
                if (code != HttpURLConnection.HTTP_OK) {
                    throw new IOException("HTTP " + code + " fetching manifest");
                }
                ByteArrayOutputStream bos = new ByteArrayOutputStream();
                byte[] buf = new byte[16 * 1024];
                int total = 0;
                try (InputStream in = conn.getInputStream()) {
                    int n;
                    while ((n = in.read(buf)) != -1) {
                        total += n;
                        if (total > MAX_MANIFEST_BYTES) {
                            throw new IOException("Manifest exceeds " + (MAX_MANIFEST_BYTES / 1024) + " KB limit");
                        }
                        bos.write(buf, 0, n);
                    }
                }
                String text = new String(bos.toByteArray(), StandardCharsets.UTF_8);
                parseCatalogJson(text); // Validate before returning/caching
                return text;
            } finally {
                conn.disconnect();
            }
        }
        throw new IOException("Too many redirects fetching manifest");
    }

    static String validateManifestHop(URL initial, URL current, int hop, boolean initialIsLan) {
        String proto = current.getProtocol() == null ? "" : current.getProtocol().toLowerCase(Locale.ROOT);
        if (!"http".equals(proto) && !"https".equals(proto)) {
            return "Refused non-HTTP redirect scheme: " + proto;
        }
        if (current.getUserInfo() != null) {
            return "Refused redirect with embedded credentials";
        }
        if ("http".equals(proto) && !isPrivateLanHost(current.getHost())) {
            return "Refused cleartext redirect to public host: " + current.getHost();
        }
        if (hop > 0) {
            if ("https".equalsIgnoreCase(initial.getProtocol()) && !"https".equals(proto)) {
                return "Refused HTTPS-to-HTTP downgrade redirect";
            }
            if (initialIsLan) {
                String h0 = initial.getHost() == null ? "" : initial.getHost().toLowerCase(Locale.ROOT);
                String h1 = current.getHost() == null ? "" : current.getHost().toLowerCase(Locale.ROOT);
                if (!h0.equals(h1) || ModelDownloader.effectivePort(initial) != ModelDownloader.effectivePort(current)) {
                    return "Refused cross-origin LAN redirect";
                }
            }
        }
        return null;
    }

    // ---------- Local install detection, pack hashing, and state keying ----------

    static File modelDir(File extFilesDir, ModelEntry entry) {
        if (extFilesDir == null || entry == null) return null;
        return new File(extFilesDir, entry.folder);
    }

    /**
     * Checks whether {@code entry} is validly installed in {@code extFilesDir/<folder>}.
     * Either model alone is a valid install:
     *  - Requires readable directory with {@code config.json} and {@code tokenizer.json}.
     *  - When the manifest defines a file list, every file must exist at its exact expected size.
     *  - When imported locally / pushed via adb without a remote manifest, requires the model's
     *    pack file ({@code entry.packFile}) or (for twinplane) {@code model.safetensors.index.json}.
     */
    static boolean isInstalled(File extFilesDir, ModelEntry entry) {
        return isInstalledDir(modelDir(extFilesDir, entry), entry);
    }

    static boolean isInstalledDir(File dir, ModelEntry entry) {
        if (entry == null || dir == null || !dir.isDirectory() || !dir.canRead() || !dir.canExecute()) return false;
        File cfg = new File(dir, "config.json");
        File tok = new File(dir, "tokenizer.json");
        if (!cfg.isFile() || cfg.length() <= 0L || !tok.isFile() || tok.length() <= 0L) return false;

        if (entry.hasDownloadFiles()) {
            ModelCheck.Report sizes = ModelCheck.sizes(dir, entry.files);
            return sizes.count(ModelCheck.State.MISSING) == 0 && sizes.count(ModelCheck.State.WRONG_SIZE) == 0;
        }
        File pack = new File(dir, entry.packFile);
        if (pack.isFile() && pack.length() > 0L) return true;
        if (entry.packKind == PackKind.TWINPLANE) {
            // The shard fallback only covers a folder that holds no other built-in model's pack:
            // after Twinplane is deleted from a folder that still holds Sinkguard, the shared shards
            // stay behind for Sinkguard and must not make Twinplane look installed.
            for (ModelEntry o : folderSharers(entry)) {
                File op = new File(dir, o.packFile);
                if (op.isFile() && op.length() > 0L) return false;
            }
            File idx = new File(dir, "model.safetensors.index.json");
            File last = new File(dir, "model-00011-of-00011.safetensors");
            return idx.isFile() && idx.length() > 0L && last.isFile() && last.length() > 0L;
        }
        return false;
    }

    /** Records a SHA-256 verified pack file's identity (name, size, mtime, and 64 KiB head/tail sample). */
    static void writeVerifiedPackSha(File modelDir, File packFile, String sha256) {
        if (modelDir == null || packFile == null || !packFile.isFile() || sha256 == null || sha256.isEmpty()) return;
        try {
            File marker = new File(modelDir, VERIFIED_PACK_MARKER);
            String sample = fastFileFingerprint(packFile);
            String body = packFile.getName() + "\n" + packFile.length() + "\n"
                    + packFile.lastModified() + "\n" + sha256.trim().toLowerCase(Locale.US)
                    + "\n" + sample;
            Files.write(marker.toPath(), body.getBytes(StandardCharsets.UTF_8));
        } catch (Exception ignored) {}
    }

    /** Returns the verified SHA-256 only if the on-disk packFile matches name, size, mtime, and 64 KiB head/tail sample. */
    static String readVerifiedPackSha(File modelDir, File packFile) {
        if (modelDir == null || packFile == null || !packFile.isFile()) return "";
        File marker = new File(modelDir, VERIFIED_PACK_MARKER);
        if (!marker.isFile()) return "";
        try {
            String raw = new String(Files.readAllBytes(marker.toPath()), StandardCharsets.UTF_8);
            String[] lines = raw.split("\n", -1);
            if (lines.length < 5) return "";
            if (!packFile.getName().equals(lines[0])) return "";
            if (packFile.length() != Long.parseLong(lines[1])) return "";
            if (packFile.lastModified() != Long.parseLong(lines[2])) return "";
            String sha = lines[3].trim().toLowerCase(Locale.US);
            if (!sha.matches("[0-9a-f]{64}")) return "";
            String recordedSample = lines[4].trim();
            if (recordedSample.isEmpty() || !recordedSample.equals(fastFileFingerprint(packFile))) return "";
            return sha;
        } catch (Exception ignored) {
            return "";
        }
    }

    /**
     * Computes a stable 16-hex-char pack hash for keying saved reading state files to
     * {@code modelId + packHash} so a state made by one model or pack is never loaded by another.
     * Uses the recorded verified SHA-256 only when the on-disk file was SHA-checked and untouched;
     * otherwise fingerprints the actual file on disk so re-imported or adb-pushed builds get a new key.
     */
    static String computePackHash(File modelDir, ModelEntry entry) {
        if (entry == null) return "none";
        if (modelDir != null && modelDir.isDirectory()) {
            File pack = new File(modelDir, entry.packFile);
            if (pack.isFile() && pack.length() > 0L) {
                String verifiedSha = readVerifiedPackSha(modelDir, pack);
                if (!verifiedSha.isEmpty()) {
                    return verifiedSha.substring(0, 16);
                }
                return fastFileFingerprint(pack);
            }
            File idx = new File(modelDir, "model.safetensors.index.json");
            if (idx.isFile() && idx.length() > 0L) return fastFileFingerprint(idx);
            File cfg = new File(modelDir, "config.json");
            if (cfg.isFile() && cfg.length() > 0L) return fastFileFingerprint(cfg);
        }
        String manifestSha = entry.manifestPackSha256();
        if (!manifestSha.isEmpty()) {
            return manifestSha.length() > 16 ? manifestSha.substring(0, 16) : manifestSha;
        }
        return "absent";
    }

    private static String fastFileFingerprint(File f) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            long len = f.length();
            md.update((f.getName() + ":" + len + ":").getBytes(StandardCharsets.UTF_8));
            byte[] buf = new byte[HASH_SAMPLE_BYTES];
            try (RandomAccessFile raf = new RandomAccessFile(f, "r")) {
                int head = raf.read(buf, 0, (int) Math.min(len, HASH_SAMPLE_BYTES));
                if (head > 0) md.update(buf, 0, head);
                if (len > HASH_SAMPLE_BYTES) {
                    long tailOff = Math.max(HASH_SAMPLE_BYTES, len - HASH_SAMPLE_BYTES);
                    raf.seek(tailOff);
                    int tail = raf.read(buf, 0, (int) Math.min(len - tailOff, HASH_SAMPLE_BYTES));
                    if (tail > 0) md.update(buf, 0, tail);
                }
            }
            return ModelCheck.hex(md.digest()).substring(0, 16);
        } catch (Exception e) {
            return "len" + f.length();
        }
    }

    /** Stable state-key combining model ID, pack kind, and pack hash. */
    static String stateKey(ModelEntry entry, File modelDir) {
        if (entry == null) return "";
        return entry.id + ":" + entry.packKind.wire + ":" + computePackHash(modelDir, entry);
    }

    static List<ModelEntry> visibleEntries(List<ModelEntry> all, EngineCaps caps) {
        List<ModelEntry> out = new ArrayList<>();
        if (all == null) return out;
        for (ModelEntry e : all) {
            if (e != null && e.isVisible(caps)) out.add(e);
        }
        return out;
    }

    /**
     * Resolves the active model:
     *  1. The saved active model if it is visible and installed.
     *  2. Any visible installed model (so either Twinplane or One-Plane alone is a valid install).
     *  3. The saved active model if visible (e.g. chosen during first-run before download completes).
     *  4. First visible model (Twinplane).
     */
    static ModelEntry resolveActiveModel(List<ModelEntry> all, String savedActiveId,
                                         File extFilesDir, EngineCaps caps) {
        List<ModelEntry> vis = visibleEntries(all, caps);
        if (vis.isEmpty()) vis = defaultEntries();
        if (savedActiveId != null && !savedActiveId.isEmpty()) {
            for (ModelEntry e : vis) {
                if (savedActiveId.equals(e.id) && isInstalled(extFilesDir, e)) return e;
            }
        }
        for (ModelEntry e : vis) {
            if (isInstalled(extFilesDir, e)) return e;
        }
        if (savedActiveId != null && !savedActiveId.isEmpty()) {
            for (ModelEntry e : vis) {
                if (savedActiveId.equals(e.id)) return e;
            }
        }
        return vis.get(0);
    }

    static ModelEntry findById(List<ModelEntry> entries, String id) {
        if (entries == null || id == null || id.isEmpty()) return null;
        for (ModelEntry e : entries) {
            if (id.equals(e.id)) return e;
        }
        return null;
    }

    static long installedSizeBytes(File dir) {
        if (dir == null || !dir.exists()) return 0L;
        if (dir.isFile()) return dir.length();
        long sum = 0L;
        File[] kids = dir.listFiles();
        if (kids != null) {
            for (File k : kids) sum += installedSizeBytes(k);
        }
        return sum;
    }

    /** Size in bytes of the model's ternary expert pack file in {@code modelDir}, or 0 if absent. */
    static long packFileSizeBytes(File modelDir, ModelEntry entry) {
        if (modelDir == null || entry == null || entry.packFile == null || entry.packFile.isEmpty()) return 0L;
        File pack = new File(modelDir, entry.packFile);
        return (pack.isFile() && pack.length() > 0L) ? pack.length() : 0L;
    }

    /**
     * Single-source size label shared by Model Manager, quick model picker, and welcome install cards.
     * Always states whether a size is the whole model folder on disk or the expert pack size so both
     * screens stay consistent and transparent.
     */
    static String formatSizeSummary(File modelDir, ModelEntry entry) {
        long folderBytes = installedSizeBytes(modelDir);
        long packBytes = packFileSizeBytes(modelDir, entry);
        if (folderBytes > 0L) {
            if (packBytes > 0L && folderBytes > packBytes + (256L * 1024L * 1024L)) {
                return ModelDownloader.formatBytes(folderBytes) + " folder ("
                        + ModelDownloader.formatBytes(packBytes) + " experts)";
            }
            if (packBytes > 0L) {
                return ModelDownloader.formatBytes(folderBytes) + " folder";
            }
            return ModelDownloader.formatBytes(folderBytes) + " folder";
        }
        if (entry != null && entry.totalBytes > 0L) {
            return entry.hasDownloadFiles()
                    ? (ModelDownloader.formatBytes(entry.totalBytes) + " download")
                    : ("~" + ModelDownloader.formatBytes(entry.totalBytes) + " experts");
        }
        return "size from manifest";
    }

    static long deleteModelFiles(File extFilesDir, ModelEntry entry) {
        if (extFilesDir == null || entry == null) return 0L;
        try {
            ModelDownloader.validateFolder(entry.folder);
            File dir = modelDir(extFilesDir, entry);
            if (dir == null || !dir.exists()) return 0L;
            File canonExt = extFilesDir.getCanonicalFile();
            File canonDir = dir.getCanonicalFile();
            if (canonExt.equals(canonDir) || !canonExt.equals(canonDir.getParentFile())) {
                return 0L;
            }
            List<ModelEntry> sharers = installedSharers(canonDir, entry);
            if (!sharers.isEmpty()) {
                // The folder also holds another built-in model: remove only this model's own files.
                long freed = 0L;
                for (String rel : ownFiles(entry, sharers)) {
                    File f = new File(canonDir, rel);
                    if (f.isFile()) {
                        long len = f.length();
                        if (f.delete()) freed += len;
                    }
                }
                return freed;
            }
            long bytes = installedSizeBytes(canonDir);
            deleteRecursively(canonDir);
            return bytes;
        } catch (IOException e) {
            return 0L;
        }
    }

    /** Bytes that {@link #deleteModelFiles(File, ModelEntry)} will remove for {@code entry}. */
    static long deletableBytes(File extFilesDir, ModelEntry entry) {
        if (extFilesDir == null || entry == null) return 0L;
        try {
            ModelDownloader.validateFolder(entry.folder);
            File dir = modelDir(extFilesDir, entry);
            if (dir == null || !dir.exists()) return 0L;
            File canonExt = extFilesDir.getCanonicalFile();
            File canonDir = dir.getCanonicalFile();
            if (canonExt.equals(canonDir) || !canonExt.equals(canonDir.getParentFile())) {
                return 0L;
            }
            List<ModelEntry> sharers = installedSharers(canonDir, entry);
            if (!sharers.isEmpty()) {
                long sum = 0L;
                for (String rel : ownFiles(entry, sharers)) {
                    File f = new File(canonDir, rel);
                    if (f.isFile()) sum += f.length();
                }
                return sum;
            }
            return installedSizeBytes(canonDir);
        } catch (IOException e) {
            return 0L;
        }
    }

    /**
     * Other built-in models in {@code entry}'s folder that are actually installed in {@code dir}.
     * Only these keep shared files alive on delete; when none is installed the whole folder goes.
     */
    static List<ModelEntry> installedSharers(File dir, ModelEntry entry) {
        List<ModelEntry> out = new ArrayList<>();
        for (ModelEntry o : folderSharers(entry)) {
            if (isInstalledDir(dir, o)) out.add(o);
        }
        return out;
    }

    /** Other built-in models stored in the same folder as {@code entry}. */
    static List<ModelEntry> folderSharers(ModelEntry entry) {
        List<ModelEntry> out = new ArrayList<>();
        if (entry == null) return out;
        for (ModelEntry e : defaultEntries()) {
            if (!e.id.equals(entry.id) && e.folder.equals(entry.folder)) out.add(e);
        }
        return out;
    }

    /** The files that belong to {@code entry} alone: its pack, body, adapter, router and Heretic edit, unless another model names them. */
    static List<String> ownFiles(ModelEntry entry, List<ModelEntry> sharers) {
        List<String> out = new ArrayList<>();
        for (String rel : new String[]{entry.packFile, entry.bodyFile, entry.loraFile, entry.routerFile, entry.hereticFile}) {
            if (rel == null || rel.isEmpty() || out.contains(rel)) continue;
            boolean shared = false;
            for (ModelEntry o : sharers) {
                if (rel.equals(o.packFile) || rel.equals(o.bodyFile) || rel.equals(o.loraFile)
                        || rel.equals(o.routerFile) || rel.equals(o.hereticFile)) {
                    shared = true;
                    break;
                }
            }
            if (!shared) out.add(rel);
        }
        return out;
    }

    private static boolean hasNonEmptyInEither(File primary, File fallback, String relPath) {
        if (primary != null) {
            File f = new File(primary, relPath);
            if (f.isFile() && f.length() > 0L) return true;
        }
        if (fallback != null) {
            File f = new File(fallback, relPath);
            if (f.isFile() && f.length() > 0L) return true;
        }
        return false;
    }

    /**
     * Checks whether merging untouched files from {@code existingDir} into {@code stagingDir}
     * will satisfy {@link #isInstalledDir(File, ModelEntry)} without modifying either directory.
     */
    static boolean willStagingFormInstalledModel(File stagingDir, File existingDir, ModelEntry entry) {
        if (stagingDir == null || entry == null) return false;
        if (!hasNonEmptyInEither(stagingDir, existingDir, "config.json")) return false;
        if (!hasNonEmptyInEither(stagingDir, existingDir, "tokenizer.json")) return false;
        if (entry.hasDownloadFiles()) {
            for (ModelDownloader.ManifestFile mf : entry.files) {
                File f = new File(stagingDir, mf.path);
                if (!f.exists() && existingDir != null) f = new File(existingDir, mf.path);
                if (!f.isFile() || f.length() != mf.size) return false;
            }
            return true;
        }
        if (hasNonEmptyInEither(stagingDir, existingDir, entry.packFile)) return true;
        if (entry.packKind == PackKind.TWINPLANE) {
            return hasNonEmptyInEither(stagingDir, existingDir, "model.safetensors.index.json")
                    && hasNonEmptyInEither(stagingDir, existingDir, "model-00011-of-00011.safetensors");
        }
        return false;
    }

    /**
     * Commits a staged local folder import with crash-safe backup-first ordering:
     *  1. Pre-checks {@link #willStagingFormInstalledModel} before touching {@code destDir}.
     *  2. Atomically renames {@code destDir -> <folder>.import.bak} FIRST so any crash from this point
     *     forward is unambiguously recoverable by {@link #recoverInterruptedImports}.
     *  3. Records every relative path to be carried over in {@code <folder>.import.moved} (fsynced), then
     *     moves each untouched file from {@code backupDir} into {@code stagingDir} via same-disk rename
     *     (preserving config, tokenizer, dense weights, Heretic pack, and draft head on pack-only imports,
     *     while skipping stale {@link #VERIFIED_PACK_MARKER} if the pack file itself was replaced).
     *  4. Refuses the swap (rolling back every moved file into {@code backupDir} and renaming
     *     {@code backupDir -> destDir}) unless {@code stagingDir} passes {@link #isInstalledDir}.
     *  5. Swaps {@code stagingDir -> destDir}, writes {@link #VERIFIED_PACK_MARKER} if verified,
     *     and deletes {@code backupDir} and {@code .import.moved} ONLY AFTER the swap succeeds.
     */
    static void commitStagedImport(File extFilesDir, ModelEntry entry, File stagingDir,
                                   String verifiedPackSha) throws IOException {
        if (extFilesDir == null || entry == null || stagingDir == null || !stagingDir.isDirectory()) {
            throw new IOException("Invalid staging directory for import.");
        }
        ModelDownloader.validateFolder(entry.folder);
        File destDir = modelDir(extFilesDir, entry);
        if (destDir == null) throw new IOException("External storage unavailable.");
        if (!willStagingFormInstalledModel(stagingDir, destDir, entry)) {
            throw new IOException("Imported folder is incomplete for " + entry.name
                    + " (requires config.json, tokenizer.json, and " + entry.packFile + ").");
        }

        File backupDir = new File(extFilesDir, entry.folder + IMPORT_BACKUP_SUFFIX);
        File movedManifest = new File(extFilesDir, entry.folder + IMPORT_MOVED_SUFFIX);
        boolean stagingReplacedPack = new File(stagingDir, entry.packFile).isFile();

        deleteRecursively(backupDir);
        if (movedManifest.exists()) movedManifest.delete();

        boolean hadExisting = destDir.exists();
        if (hadExisting && !destDir.renameTo(backupDir)) {
            throw new IOException("Could not prepare existing folder for replacement.");
        }

        List<File[]> movedFromBackup = new ArrayList<>();
        try {
            // Carry over every file from backupDir that stagingDir lacks (same-disk rename),
            // persisting the exact relative-path list first for crash recovery.
            if (hadExisting && backupDir.isDirectory()) {
                List<String> relPaths = new ArrayList<>();
                collectMissingRelativePaths(backupDir, stagingDir, "", stagingReplacedPack, relPaths);
                if (!relPaths.isEmpty()) {
                    writeMovedManifest(movedManifest, relPaths);
                    for (String rel : relPaths) {
                        File src = new File(backupDir, rel);
                        File dst = new File(stagingDir, rel);
                        File parent = dst.getParentFile();
                        if (parent != null && !parent.exists()) parent.mkdirs();
                        if (!src.renameTo(dst)) {
                            throw new IOException("Could not preserve existing file during import: " + rel);
                        }
                        movedFromBackup.add(new File[]{src, dst});
                    }
                }
            }

            // Refuse the swap unless stagingDir passes ModelCatalog.isInstalledDir.
            if (!isInstalledDir(stagingDir, entry)) {
                throw new IOException("Imported folder is incomplete for " + entry.name
                        + " (requires config.json, tokenizer.json, and " + entry.packFile + ").");
            }

            if (!stagingDir.renameTo(destDir)) {
                throw new IOException("Could not finalize imported folder: " + entry.folder);
            }

            // Swap succeeded — clear rollback list and delete backup only now.
            movedFromBackup.clear();
            if (verifiedPackSha != null && !verifiedPackSha.isEmpty()) {
                writeVerifiedPackSha(destDir, new File(destDir, entry.packFile), verifiedPackSha);
            }
            if (movedManifest.exists()) movedManifest.delete();
            deleteRecursively(backupDir);
        } catch (Throwable t) {
            boolean rolledBackAll = rollbackMovedFiles(movedFromBackup);
            if (hadExisting && !destDir.exists() && backupDir.exists()) {
                if (rolledBackAll && backupDir.renameTo(destDir)) {
                    if (movedManifest.exists()) movedManifest.delete();
                }
            }
            if (t instanceof IOException) throw (IOException) t;
            if (t instanceof RuntimeException) throw (RuntimeException) t;
            if (t instanceof Error) throw (Error) t;
            throw new IOException("Import failed: " + t.getMessage(), t);
        }
    }

    private static void collectMissingRelativePaths(File srcRoot, File dstRoot, String relPrefix,
                                                    boolean skipVerifiedMarker, List<String> out) {
        File srcDir = relPrefix.isEmpty() ? srcRoot : new File(srcRoot, relPrefix);
        File[] kids = srcDir.listFiles();
        if (kids == null) return;
        for (File child : kids) {
            String name = child.getName();
            if (skipVerifiedMarker && relPrefix.isEmpty() && VERIFIED_PACK_MARKER.equals(name)) {
                continue;
            }
            String rel = relPrefix.isEmpty() ? name : (relPrefix + "/" + name);
            File dst = new File(dstRoot, rel);
            if (child.isDirectory()) {
                collectMissingRelativePaths(srcRoot, dstRoot, rel, skipVerifiedMarker, out);
            } else if (child.isFile() && !dst.exists()) {
                out.add(rel);
            }
        }
    }

    private static void writeMovedManifest(File manifest, List<String> relPaths) throws IOException {
        StringBuilder sb = new StringBuilder();
        for (String rel : relPaths) sb.append(rel).append('\n');
        try (FileOutputStream out = new FileOutputStream(manifest)) {
            out.write(sb.toString().getBytes(StandardCharsets.UTF_8));
            out.getFD().sync();
        }
    }

    private static boolean rollbackMovedFiles(List<File[]> movedRecord) {
        if (movedRecord == null) return true;
        boolean allOk = true;
        for (int i = movedRecord.size() - 1; i >= 0; i--) {
            File orig = movedRecord.get(i)[0];
            File moved = movedRecord.get(i)[1];
            if (moved.exists() && !orig.exists()) {
                File parent = orig.getParentFile();
                if (parent != null && !parent.exists()) parent.mkdirs();
                if (!moved.renameTo(orig)) allOk = false;
            }
        }
        return allOk;
    }

    /**
     * Startup crash recovery for interrupted folder imports:
     *  - If a model folder is missing and {@code <folder>.import.bak} exists (crash during move or between
     *    the two swap renames), restores every path recorded in {@code <folder>.import.moved} from
     *    {@code <folder>.import.tmp} back into {@code <folder>.import.bak}, then renames the backup back.
     *  - If both the model folder and {@code <folder>.import.bak} exist (crash right after swap), deletes the backup.
     *  - Deletes leftover {@code <folder>.import.tmp} and {@code <folder>.import.moved} files.
     * Returns {@code true} if any backup folder was restored.
     */
    static boolean recoverInterruptedImports(File extFilesDir) {
        if (extFilesDir == null || !extFilesDir.isDirectory()) return false;
        File[] children = extFilesDir.listFiles();
        if (children == null) return false;
        boolean restoredAny = false;
        for (File f : children) {
            String name = f.getName();
            if (!name.endsWith(IMPORT_BACKUP_SUFFIX)) continue;
            String folder = name.substring(0, name.length() - IMPORT_BACKUP_SUFFIX.length());
            try {
                ModelDownloader.validateFolder(folder);
            } catch (IOException ignored) {
                continue;
            }
            File modelDir = new File(extFilesDir, folder);
            File stagingDir = new File(extFilesDir, folder + IMPORT_STAGING_SUFFIX);
            File movedManifest = new File(extFilesDir, folder + IMPORT_MOVED_SUFFIX);
            if (!modelDir.exists()) {
                if (stagingDir.isDirectory() && f.isDirectory() && movedManifest.isFile()) {
                    try {
                        String raw = new String(Files.readAllBytes(movedManifest.toPath()), StandardCharsets.UTF_8);
                        for (String line : raw.split("\n")) {
                            String rel = line.trim();
                            if (rel.isEmpty()) continue;
                            try {
                                ModelDownloader.validateRelativePath(rel);
                            } catch (IOException ignored) {
                                continue;
                            }
                            File inStaging = new File(stagingDir, rel);
                            File inBackup = new File(f, rel);
                            if (inStaging.isFile() && !inBackup.exists()) {
                                File parent = inBackup.getParentFile();
                                if (parent != null && !parent.exists()) parent.mkdirs();
                                inStaging.renameTo(inBackup);
                            }
                        }
                    } catch (IOException ignored) {}
                }
                if (f.renameTo(modelDir)) {
                    restoredAny = true;
                }
            } else {
                deleteRecursively(f);
            }
            if (movedManifest.exists()) movedManifest.delete();
        }
        File[] after = extFilesDir.listFiles();
        if (after != null) {
            for (File f : after) {
                String name = f.getName();
                boolean isTmp = name.endsWith(IMPORT_STAGING_SUFFIX);
                boolean isMoved = name.endsWith(IMPORT_MOVED_SUFFIX);
                if (!isTmp && !isMoved) continue;
                String suffix = isTmp ? IMPORT_STAGING_SUFFIX : IMPORT_MOVED_SUFFIX;
                String folder = name.substring(0, name.length() - suffix.length());
                try {
                    ModelDownloader.validateFolder(folder);
                } catch (IOException ignored) {
                    continue;
                }
                if (isTmp && new File(extFilesDir, folder + IMPORT_BACKUP_SUFFIX).exists()) {
                    continue; // preserve staging if backup could not be renamed back yet
                }
                deleteRecursively(f);
            }
        }
        return restoredAny;
    }

    private static void deleteRecursively(File f) {
        if (f == null || !f.exists()) return;
        File[] kids = f.listFiles();
        if (kids != null) {
            for (File k : kids) deleteRecursively(k);
        }
        f.delete();
    }

    // ---------- Android Context persistence helpers ----------

    private static SharedPreferences prefs(Context ctx) {
        return ctx.getApplicationContext().getSharedPreferences(PREFS, Context.MODE_PRIVATE);
    }

    static String manifestUrl(Context ctx) {
        String raw = prefs(ctx).getString(PREF_MANIFEST_URL, "");
        if (raw == null || raw.trim().isEmpty()) return "";
        return validateModelUrl(raw, false) == null ? raw.trim() : "";
    }

    static void setManifestUrl(Context ctx, String raw) {
        SharedPreferences.Editor ed = prefs(ctx).edit();
        if (raw == null || raw.trim().isEmpty()) ed.remove(PREF_MANIFEST_URL).apply();
        else ed.putString(PREF_MANIFEST_URL, raw.trim()).apply();
    }

    static String fileBaseUrl(Context ctx) {
        String raw = prefs(ctx).getString(PREF_FILE_BASE_URL, "");
        if (raw == null || raw.trim().isEmpty()) return "";
        return validateModelUrl(raw, true) == null ? ModelDownloader.normalizeBaseUrl(raw) : "";
    }

    static void setFileBaseUrl(Context ctx, String raw) {
        SharedPreferences.Editor ed = prefs(ctx).edit();
        if (raw == null || raw.trim().isEmpty()) ed.remove(PREF_FILE_BASE_URL).apply();
        else ed.putString(PREF_FILE_BASE_URL, ModelDownloader.normalizeBaseUrl(raw)).apply();
    }

    static String savedActiveModelId(Context ctx) {
        return prefs(ctx).getString(PREF_ACTIVE_MODEL_ID, "");
    }

    static void setActiveModelId(Context ctx, String modelId) {
        SharedPreferences.Editor ed = prefs(ctx).edit();
        if (modelId == null || modelId.trim().isEmpty()) ed.remove(PREF_ACTIVE_MODEL_ID).apply();
        else ed.putString(PREF_ACTIVE_MODEL_ID, modelId.trim()).apply();
    }

    private static final Object CACHE_LOCK = new Object();
    private static String cachedManifestKey;
    private static List<ModelEntry> cachedManifestEntries;

    static void saveCachedManifest(File filesDir, String rawJson) throws IOException {
        if (filesDir == null || rawJson == null) return;
        File dst = new File(filesDir, CACHED_MANIFEST_FILE);
        File tmp = new File(filesDir, CACHED_MANIFEST_FILE + ".tmp");
        try (FileOutputStream out = new FileOutputStream(tmp)) {
            out.write(rawJson.getBytes(StandardCharsets.UTF_8));
            out.getFD().sync();
        }
        if (dst.exists()) dst.delete();
        if (!tmp.renameTo(dst)) {
            tmp.delete();
            throw new IOException("Could not save cached models manifest");
        }
        synchronized (CACHE_LOCK) {
            cachedManifestKey = null;
            cachedManifestEntries = null;
        }
    }

    static List<ModelEntry> loadEntries(File filesDir) {
        if (filesDir != null) {
            File f = new File(filesDir, CACHED_MANIFEST_FILE);
            if (f.isFile() && f.length() > 0L) {
                String key = f.getAbsolutePath() + ":" + f.length() + ":" + f.lastModified();
                synchronized (CACHE_LOCK) {
                    if (key.equals(cachedManifestKey) && cachedManifestEntries != null) {
                        return cachedManifestEntries;
                    }
                }
                try {
                    String raw = new String(Files.readAllBytes(f.toPath()), StandardCharsets.UTF_8);
                    List<ModelEntry> parsed = parseCatalogJson(raw);
                    synchronized (CACHE_LOCK) {
                        cachedManifestKey = key;
                        cachedManifestEntries = parsed;
                    }
                    return parsed;
                } catch (Exception ignored) {
                    // Fall back to built-in default metadata entries
                }
            }
        }
        return defaultEntries();
    }

    static List<ModelEntry> loadEntries(Context ctx) {
        return loadEntries(ctx.getApplicationContext().getFilesDir());
    }

    static List<ModelEntry> visibleEntries(Context ctx, EngineCaps caps) {
        return visibleEntries(loadEntries(ctx), caps);
    }

    static ModelEntry activeModel(Context ctx) {
        return activeModel(ctx, EngineCaps.DEFAULT);
    }

    static ModelEntry activeModel(Context ctx, EngineCaps caps) {
        Context app = ctx.getApplicationContext();
        return resolveActiveModel(loadEntries(app), savedActiveModelId(app), app.getExternalFilesDir(null), caps);
    }

    static boolean anyInstalled(Context ctx, EngineCaps caps) {
        Context app = ctx.getApplicationContext();
        File ext = app.getExternalFilesDir(null);
        for (ModelEntry e : visibleEntries(app, caps)) {
            if (isInstalled(ext, e)) return true;
        }
        return false;
    }

    static List<ModelEntry> installedEntries(Context ctx, EngineCaps caps) {
        Context app = ctx.getApplicationContext();
        File ext = app.getExternalFilesDir(null);
        List<ModelEntry> out = new ArrayList<>();
        for (ModelEntry e : visibleEntries(app, caps)) {
            if (isInstalled(ext, e)) out.add(e);
        }
        return out;
    }

    /** Effective download base URL for this install (File base URL, else Manifest URL's directory, else legacy custom URL). */
    static String effectiveBaseUrl(Context ctx) {
        String eff = effectiveBaseUrl(fileBaseUrl(ctx), manifestUrl(ctx));
        if (!eff.isEmpty()) return eff;
        return ModelDownloader.customBaseUrl(ctx);
    }
}
