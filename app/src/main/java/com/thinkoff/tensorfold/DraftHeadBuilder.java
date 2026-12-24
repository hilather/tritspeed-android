package com.thinkoff.tensorfold;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;

/**
 * Builds the draft head file (mtp_experts_nvfp4.safetensors) on the phone from the downloaded
 * checkpoint, so the in-app download gets the same two-tokens-per-pass decode as a copied model.
 *
 * Java port of vulkan_m1/requant_mtp_nvfp4.py in the engine repo. It requantizes the 256 BF16
 * draft-head experts to NVFP4 (E2M1 nibbles, E4M3 group-16 scales, F32 global scale) with the
 * same float32 arithmetic, so given the same source name the output file is byte-identical to the
 * Python tool's (checked against it on the full checkpoint).
 */
final class DraftHeadBuilder {

    static final String FILE_NAME = "mtp_experts_nvfp4.safetensors";
    private static final String K_GU = "mtp.layers.0.mlp.experts.gate_up_proj";
    private static final String K_DN = "mtp.layers.0.mlp.experts.down_proj";

    interface Progress {
        /** done experts out of total; return false to stop. */
        boolean onExperts(int done, int total);
    }

    // FP8 E4M3 positive finite values, codes 0..126 (127 is NaN), strictly increasing.
    private static final float[] FP8_LUT = new float[127];
    private static final float[] FP8_MIDS = new float[126];
    private static final float[] FP4_MIDS = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};

    static {
        for (int code = 0; code < 127; code++) {
            int e = (code >> 3) & 15;
            int m = code & 7;
            // Same values numpy computes in float64 then stores as float32; all are exact in float32.
            double v = (e == 0) ? m / 512.0 : (1.0 + m / 8.0) * Math.pow(2.0, e - 7);
            FP8_LUT[code] = (float) v;
        }
        for (int i = 0; i < 126; i++) FP8_MIDS[i] = 0.5f * (FP8_LUT[i] + FP8_LUT[i + 1]);
    }

    /** Payload bytes for Qwen4-35B-A3B (E=256, D=2048, MI=512), excluding the safetensors header. */
    static final long EXPECTED_DATA_BYTES = 452987904L;
    private static final long MAX_HEADER_BYTES = 1L << 20;

    /**
     * True when the draft head is already there with a valid safetensors header length and the
     * exact quantized payload size, regardless of the checkpoint name recorded in __metadata__.
     */
    static boolean present(File modelDir) {
        File f = SharedModelStore.resolveFile(new File(modelDir, FILE_NAME));
        if (f == null || !f.isFile()) return false;
        long len = f.length();
        if (len <= 8L + EXPECTED_DATA_BYTES) return false;
        try (RandomAccessFile raf = new RandomAccessFile(f, "r")) {
            byte[] lb = new byte[9];
            raf.readFully(lb);
            long hlen = ByteBuffer.wrap(lb, 0, 8).order(ByteOrder.LITTLE_ENDIAN).getLong();
            return lb[8] == '{' && hlen > 0 && hlen <= MAX_HEADER_BYTES && (hlen % 8L) == 0L
                    && len == 8L + hlen + EXPECTED_DATA_BYTES;
        } catch (IOException e) {
            return false;
        }
    }

    /** Size of the file for Qwen4-35B-A3B-Heretic-NVFP4 (E=256, D=2048, MI=512), header included. */
    static long expectedSize() {
        return 453267000L;
    }

    /**
     * Writes modelDir/mtp_experts_nvfp4.safetensors. sourceName goes into the file's metadata
     * (the Python tool writes the checkpoint folder's name there). Returns false if stopped.
     */
    static boolean build(File modelDir, String sourceName, Progress progress) throws Exception {
        return build(modelDir, modelDir, sourceName, progress);
    }

    static boolean build(File modelDir, File outDir, String sourceName, Progress progress) throws Exception {
        JSONObject idx = readJson(SharedModelStore.resolveFile(new File(modelDir, "model.safetensors.index.json"))).getJSONObject("weight_map");
        File shGu = SharedModelStore.resolveFile(new File(modelDir, idx.getString(K_GU)));
        File shDn = SharedModelStore.resolveFile(new File(modelDir, idx.getString(K_DN)));
        Header hGu = readHeader(shGu);
        Header hDn = readHeader(shDn);
        JSONObject iGu = hGu.json.getJSONObject(K_GU);
        JSONObject iDn = hDn.json.getJSONObject(K_DN);
        if (!"BF16".equals(iGu.getString("dtype")) || !"BF16".equals(iDn.getString("dtype"))) {
            throw new IOException("Draft head experts are not BF16 in this checkpoint");
        }
        JSONArray sGu = iGu.getJSONArray("shape");
        JSONArray sDn = iDn.getJSONArray("shape");
        final int E = sGu.getInt(0), GU_N = sGu.getInt(1), D = sGu.getInt(2);
        final int MI = sDn.getInt(2);
        if (sDn.getInt(0) != E || sDn.getInt(1) != D || GU_N != 2 * MI || D % 32 != 0 || MI % 32 != 0) {
            throw new IOException("Unexpected draft head shapes");
        }

        // Header, byte for byte as json.dumps(..., separators=(",", ":")) writes it.
        StringBuilder hb = new StringBuilder(1 << 20);
        hb.append("{\"__metadata__\":{\"format\":\"pt\",\"source_checkpoint\":")
                .append(JSONObject.quote(sourceName))
                .append(",\"quant\":\"nvfp4_e2m1_g16_e4m3_f32\"}");
        long off = 0;
        String[] pnames = {"gate_proj", "up_proj", "down_proj"};
        for (int e = 0; e < E; e++) {
            for (String p : pnames) {
                int rows = p.equals("down_proj") ? D : MI;
                int cols = p.equals("down_proj") ? MI : D;
                String stem = "mtp.layers.0.mlp.experts." + e + "." + p;
                long w = (long) rows * (cols / 2), s = (long) rows * (cols / 16);
                hb.append(",\"").append(stem).append(".weight\":{\"dtype\":\"U8\",\"shape\":[")
                        .append(rows).append(',').append(cols / 2).append("],\"data_offsets\":[")
                        .append(off).append(',').append(off + w).append("]}");
                off += w;
                hb.append(",\"").append(stem).append(".weight_scale\":{\"dtype\":\"F8_E4M3\",\"shape\":[")
                        .append(rows).append(',').append(cols / 16).append("],\"data_offsets\":[")
                        .append(off).append(',').append(off + s).append("]}");
                off += s;
                hb.append(",\"").append(stem).append(".weight_scale_2\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[")
                        .append(off).append(',').append(off + 4).append("]}");
                off += 4;
            }
        }
        hb.append('}');
        byte[] hdr = hb.toString().getBytes(StandardCharsets.UTF_8);
        int pad = (8 - (hdr.length % 8)) % 8;
        final long expectedTotal = 8L + hdr.length + pad + off;

        File out = new File(outDir, FILE_NAME);
        File part = new File(outDir, FILE_NAME + ".part");
        long guOff0 = hGu.dataStart + iGu.getJSONArray("data_offsets").getLong(0);
        long dnOff0 = hDn.dataStart + iDn.getJSONArray("data_offsets").getLong(0);
        int guBytes = GU_N * D * 2, dnBytes = D * MI * 2;

        float[] gate = new float[MI * D], up = new float[MI * D], down = new float[D * MI];
        byte[] rawGu = new byte[guBytes], rawDn = new byte[dnBytes];
        try (RandomAccessFile fgu = new RandomAccessFile(shGu, "r");
             RandomAccessFile fdn = new RandomAccessFile(shDn, "r");
             OutputStream os = new java.io.BufferedOutputStream(new FileOutputStream(part), 4 << 20)) {
            ByteBuffer lb = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
            lb.putLong(hdr.length + pad);
            os.write(lb.array());
            os.write(hdr);
            for (int i = 0; i < pad; i++) os.write(' ');
            for (int e = 0; e < E; e++) {
                fgu.seek(guOff0 + (long) e * guBytes);
                fgu.readFully(rawGu);
                fdn.seek(dnOff0 + (long) e * dnBytes);
                fdn.readFully(rawDn);
                bf16ToF32(rawGu, 0, gate, MI * D);
                bf16ToF32(rawGu, MI * D * 2, up, MI * D);
                bf16ToF32(rawDn, 0, down, D * MI);
                quantizeAndWrite(gate, MI, D, os);
                quantizeAndWrite(up, MI, D, os);
                quantizeAndWrite(down, D, MI, os);
                if (progress != null && !progress.onExperts(e + 1, E)) {
                    os.close();
                    part.delete();
                    return false;
                }
            }
        }
        if (part.length() != expectedTotal) {
            long got = part.length();
            part.delete();
            throw new IOException("Draft head came out " + got + " bytes, expected " + expectedTotal);
        }
        if (out.exists()) out.delete();
        if (!part.renameTo(out)) throw new IOException("Could not finalize " + FILE_NAME);
        return true;
    }

    private static void bf16ToF32(byte[] src, int byteOff, float[] dst, int n) {
        for (int i = 0; i < n; i++) {
            int lo = src[byteOff + 2 * i] & 0xFF, hi = src[byteOff + 2 * i + 1] & 0xFF;
            dst[i] = Float.intBitsToFloat(((hi << 8) | lo) << 16);
        }
    }

    /** numpy searchsorted(mids, x, side="right"): how many mids are <= x. */
    private static int searchRight(float[] mids, float x) {
        int lo = 0, hi = mids.length;
        while (lo < hi) {
            int mid = (lo + hi) >>> 1;
            if (mids[mid] <= x) lo = mid + 1; else hi = mid;
        }
        return lo;
    }

    /** One [N, K] matrix: writes w_u8 [N, K/2], then scale codes [N, K/16], then the F32 global scale. */
    private static void quantizeAndWrite(float[] m, int N, int K, OutputStream os) throws IOException {
        float absMax = 0f;
        for (float v : m) { float a = Math.abs(v); if (a > absMax) absMax = a; }
        // Python: np.float32(abs_max / (6.0 * 448.0)) with abs_max a Python float (float64 division).
        float gs = absMax > 0f ? (float) ((double) absMax / (6.0 * 448.0)) : 1.0f;
        float sixGs = 6.0f * gs; // NEP 50: python float * float32 scalar stays float32
        int G = K / 16;
        byte[] w = new byte[N * (K / 2)];
        byte[] sc = new byte[N * G];
        for (int r = 0; r < N; r++) {
            for (int g = 0; g < G; g++) {
                int base = r * K + g * 16;
                float bmax = 0f;
                for (int j = 0; j < 16; j++) { float a = Math.abs(m[base + j]); if (a > bmax) bmax = a; }
                float sIdeal = bmax / sixGs;
                int sCode = searchRight(FP8_MIDS, sIdeal);
                sc[r * G + g] = (byte) sCode;
                float denom = FP8_LUT[sCode] * gs;
                float inv = denom > 0f ? 1.0f / denom : 0f;
                for (int j = 0; j < 16; j += 2) {
                    int n0 = nibble(m[base + j] * inv);
                    int n1 = nibble(m[base + j + 1] * inv);
                    w[r * (K / 2) + g * 8 + j / 2] = (byte) (n0 | (n1 << 4));
                }
            }
        }
        os.write(w);
        os.write(sc);
        ByteBuffer b = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN);
        b.putFloat(gs);
        os.write(b.array());
    }

    private static int nibble(float scaled) {
        int sign = scaled < 0f ? 8 : 0;
        return sign | searchRight(FP4_MIDS, Math.abs(scaled));
    }

    private static final class Header {
        final long dataStart;
        final JSONObject json;
        Header(long dataStart, JSONObject json) { this.dataStart = dataStart; this.json = json; }
    }

    private static Header readHeader(File f) throws Exception {
        try (RandomAccessFile raf = new RandomAccessFile(f, "r")) {
            byte[] lb = new byte[8];
            raf.readFully(lb);
            long hlen = ByteBuffer.wrap(lb).order(ByteOrder.LITTLE_ENDIAN).getLong();
            if (hlen <= 0 || hlen > (64L << 20)) throw new IOException("Bad safetensors header in " + f.getName());
            byte[] h = new byte[(int) hlen];
            raf.readFully(h);
            return new Header(8 + hlen, new JSONObject(new String(h, StandardCharsets.UTF_8)));
        }
    }

    private static JSONObject readJson(File f) throws Exception {
        try (InputStream in = new FileInputStream(f)) {
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] buf = new byte[65536];
            int n;
            while ((n = in.read(buf)) > 0) bos.write(buf, 0, n);
            return new JSONObject(bos.toString(StandardCharsets.UTF_8.name()));
        }
    }

    /** Mac-side check: java DraftHeadBuilder <checkpoint_dir> <out_dir> <source_name> */
    public static void main(String[] args) throws Exception {
        long t0 = System.currentTimeMillis();
        boolean ok = build(new File(args[0]), new File(args[1]), args[2], (d, t) -> {
            if (d % 64 == 0) System.out.println("experts " + d + "/" + t + " " + (System.currentTimeMillis() - t0) / 1000 + " s");
            return true;
        });
        System.out.println("done=" + ok + " in " + (System.currentTimeMillis() - t0) / 1000 + " s");
    }
}
