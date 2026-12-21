package com.thinkoff.tensorfold;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;

/**
 * Unit tests for Section 6 of HANDOFF-APP-FILES-AND-SCREENSHOTS-2026-12-20.md:
 * - Image resize rule (multiples of 32, pixel budget, minimum side 64) and image token count
 * - ARGB -> tightly packed RGB conversion and multimodal message JSON + saved-history sanitization
 * - EngineCaps parsing and PerfStats prompt-progress compatibility
 * - Context window selection, KV memory math, wait estimate text, PromptSpeedTracker median
 * - Document trim-to-fit at page and paragraph boundaries
 * - Text extraction: UTF-8 with BOM, ISO-8859-1 fallback, binary rejection, 20 MB cap, CSV 2,000-char row cap
 */
public class FilesAndScreenshotsTest {

    private static void check(boolean cond, String msg) {
        if (!cond) throw new AssertionError("FAIL: " + msg);
    }

    private static void checkEq(long got, long want, String msg) {
        if (got != want) throw new AssertionError("FAIL: " + msg + " (got " + got + ", want " + want + ")");
    }

    private static void checkEq(String got, String want, String msg) {
        if (want == null ? got != null : !want.equals(got)) {
            throw new AssertionError("FAIL: " + msg + " (got [" + got + "], want [" + want + "])");
        }
    }

    public static void main(String[] args) throws Exception {
        testImageResizeAndTokens();
        testArgbToRgbAndMessageJson();
        testEngineCapsAndPerfStats();
        testContextWindowAndWait();
        testTrimToFit();
        testTextExtraction();
        System.out.println("FilesAndScreenshotsTest: OK");
    }

    private static void testImageResizeAndTokens() {
        // 1080x2340 phone screenshot at default 1,003,520 pixel budget
        int[] s1 = ImageAttachment.computeTargetSize(1080, 2340, 1_003_520, 32);
        check(s1[0] % 32 == 0 && s1[1] % 32 == 0, "1080x2340 multiples of 32");
        check(s1[0] >= 64 && s1[1] >= 64, "1080x2340 min side 64");
        check((long) s1[0] * s1[1] <= 1_003_520L, "1080x2340 within pixel budget");
        checkEq(s1[0], 672, "1080x2340 target width");
        check(s1[1] == 1440 || s1[1] == 1472, "1080x2340 target height near 1440/1472: " + s1[1]);

        // Image token count formula: (w/32)*(h/32)
        checkEq(ImageAttachment.imageTokenCount(896, 1920, 32), 1680, "896x1920 = 28*60 = 1680 tokens");
        checkEq(ImageAttachment.imageTokenCount(672, 1440, 32), 945, "672x1440 = 21*45 = 945 tokens");

        // Exact fit below budget keeps dimensions (rounded to 32)
        int[] s2 = ImageAttachment.computeTargetSize(896, 1920, 2_000_000, 32);
        checkEq(s2[0], 896, "896x1920 under 2MP keeps width");
        checkEq(s2[1], 1920, "896x1920 under 2MP keeps height");

        // Minimum side 64 enforced on tiny images
        int[] s3 = ImageAttachment.computeTargetSize(20, 30, 1_003_520, 32);
        checkEq(s3[0], 64, "tiny image width clamped to 64");
        checkEq(s3[1], 64, "tiny image height clamped to 64");
        checkEq(ImageAttachment.imageTokenCount(s3[0], s3[1], 32), 4, "64x64 = 4 tokens");

        // Rounding-up overflow guard: 1020x990 would round to 1024x992 = 1,015,808 > 1,003,520 without step-down
        int[] s4 = ImageAttachment.computeTargetSize(1020, 990, 1_003_520, 32);
        check(s4[0] % 32 == 0 && s4[1] % 32 == 0, "1020x990 multiples of 32");
        check((long) s4[0] * s4[1] <= 1_003_520L, "1020x990 stepped down within pixel budget: " + s4[0] + "x" + s4[1]);

        // Extreme panorama respects minSide and pixel budget
        int[] s5 = ImageAttachment.computeTargetSize(10000, 100, 1_003_520, 32);
        check(s5[0] % 32 == 0 && s5[1] % 32 == 0, "panorama multiples of 32");
        check(s5[0] >= 64 && s5[1] >= 64, "panorama min side 64");
        check((long) s5[0] * s5[1] <= 1_003_520L, "panorama within pixel budget");
    }

    private static void testArgbToRgbAndMessageJson() throws Exception {
        // 2x1 pixels: opaque magenta (FF FF 00 FF), 50% transparent black over white (~128,128,128)
        int[] argb = {0xFFFF00FF, 0x80000000};
        byte[] rgb = ImageAttachment.argbToRgbBytes(argb, 2, 1);
        checkEq(rgb.length, 6, "2x1 rgb length = 6");
        checkEq(rgb[0] & 0xFF, 255, "px0 R");
        checkEq(rgb[1] & 0xFF, 0, "px0 G");
        checkEq(rgb[2] & 0xFF, 255, "px0 B");
        check((rgb[3] & 0xFF) >= 126 && (rgb[3] & 0xFF) <= 128, "px1 alpha-composited gray R");

        // Section 4.1 OpenAI-style multimodal message JSON
        String rgbPath = "/data/user/0/io.hilather.tritspeed/cache/img/1797.rgb";
        JSONObject msg = ImageAttachment.buildUserMessageJson(rgbPath, 896, 1920, "What does this error mean?");
        checkEq(msg.getString("role"), "user", "role=user");
        JSONArray parts = msg.getJSONArray("content");
        checkEq(parts.length(), 2, "two content parts");
        JSONObject imgPart = parts.getJSONObject(0);
        checkEq(imgPart.getString("type"), "image", "part 0 type=image");
        checkEq(imgPart.getString("rgb_path"), rgbPath, "part 0 rgb_path");
        checkEq(imgPart.getInt("width"), 896, "part 0 width");
        checkEq(imgPart.getInt("height"), 1920, "part 0 height");
        JSONObject txtPart = parts.getJSONObject(1);
        checkEq(txtPart.getString("type"), "text", "part 1 type=text");
        checkEq(txtPart.getString("text"), "What does this error mean?", "part 1 text");

        // ChatContext.estimate accounts for image tokens (1680) + text tokens
        int est = ChatContext.estimate(msg);
        check(est >= 1680 && est < 1750, "ChatContext.estimate counts image tokens accurately: " + est);

        // prependNotesToUserMessage keeps JSONArray intact
        JSONObject withNotes = ImageAttachment.prependNotesToUserMessage(msg, "[Notes]\nfoo\n\n");
        check(withNotes.get("content") instanceof JSONArray, "notes prepend preserves JSONArray");
        checkEq(withNotes.getJSONArray("content").getJSONObject(0).getString("type"), "image", "image part preserved");
        check(withNotes.getJSONArray("content").getJSONObject(1).getString("text").startsWith("[Notes]\nfoo"),
                "notes prepended to text part");

        // sanitizeImageMessageForSavedHistory strips rgb_path and leaves "[image]"
        JSONObject saved = ImageAttachment.sanitizeImageMessageForSavedHistory(msg);
        check(saved.get("content") instanceof String, "saved history image message is String");
        checkEq(saved.getString("content"), "[image]\nWhat does this error mean?", "saved history content");
        check(!saved.toString().contains("1797.rgb"), "rgb_path removed from saved history");
    }

    private static void testEngineCapsAndPerfStats() {
        check(!EngineCaps.DEFAULT.vision, "default caps vision=false");
        checkEq(EngineCaps.DEFAULT.imageMaxPixels, 1_003_520, "default imageMaxPixels");
        checkEq(EngineCaps.DEFAULT.imageMultiple, 32, "default imageMultiple");
        checkEq(EngineCaps.DEFAULT.maxCtxLimit, 32_768, "default maxCtxLimit");

        EngineCaps parsed = EngineCaps.parse(
                "{\"vision\":true,\"image_max_pixels\":1003520,\"image_multiple\":32,"
                        + "\"max_ctx_limit\":32768,\"kv_bytes_per_token\":23040,\"vision_weight_bytes\":893000000}");
        check(parsed.vision && parsed.fromEngine, "parsed vision=true fromEngine=true");
        checkEq(parsed.visionWeightMb(), 852, "893MB vision weights = 852 MiB");
        check(!EngineCaps.parse("not json").vision, "malformed caps falls back to DEFAULT");

        // PerfStats backward compatibility (13-element) and prompt progress (15-element)
        PerfStats.Snapshot s13 = PerfStats.Snapshot.fromRaw(new long[]{10, 1000, 100, 5000, 4, 5, 80, 20, 9000, 8500, 0, 10, 100});
        checkEq(s13.promptTokensDone, 0, "13-field promptTokensDone=0");
        checkEq(s13.promptTokensTotal, 0, "13-field promptTokensTotal=0");

        PerfStats.Snapshot s15 = PerfStats.Snapshot.fromRaw(new long[]{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3200, 9800});
        checkEq(s15.promptTokensDone, 3200, "15-field promptTokensDone=3200");
        checkEq(s15.promptTokensTotal, 9800, "15-field promptTokensTotal=9800");
    }

    private static void testContextWindowAndWait() {
        // Exact MiB KV table (22,528 B/tok = 11 layers * 2 KV heads * 256 * 2 * f16 -> 88 / 176 / 352 / 704 MiB)
        checkEq(EngineCaps.DEFAULT_KV_BYTES_PER_TOKEN, 22_528, "default kvBytesPerToken = 22,528");
        checkEq(ContextWindow.kvCacheMb(4096, 22528), 88, "4096 -> 88 MiB");
        checkEq(ContextWindow.kvCacheMb(8192, 22528), 176, "8192 -> 176 MiB");
        checkEq(ContextWindow.kvCacheMb(16384, 22528), 352, "16384 -> 352 MiB");
        checkEq(ContextWindow.kvCacheMb(32768, 22528), 704, "32768 -> 704 MiB");
        checkEq(ContextWindow.extraKvMb(4096, 22528), 0, "4096 extra KV = 0");
        checkEq(ContextWindow.extraKvMb(32768, 22528), 616, "32768 extra KV = 616 MiB");

        // Cache cap shrinks by extra KV MiB
        int baseSafe = EngineSetup.safeMaxCacheMb(6000, 12000, 0, false, 0);
        int bigWinSafe = EngineSetup.safeMaxCacheMb(6000, 12000, 0, false, 616);
        checkEq(baseSafe - bigWinSafe, 616, "safeMaxCacheMb reduced by exact extraKvMb");
        checkEq(EngineSetup.memWantMb(32768, 22528) - EngineSetup.memWantMb(4096, 22528), 616,
                "memWantMb reflects window KV delta");

        // Window selection (normal min reply 512, thinking min reply 1500)
        checkEq(ContextWindow.chooseWindow(3500, false, 32768), 4096, "3500 normal fits 4096");
        checkEq(ContextWindow.chooseWindow(3600, false, 32768), 8192, "3600+512 > 4096 -> 8192");
        checkEq(ContextWindow.chooseWindow(3500, true, 32768), 8192, "3500+1500 thinking -> 8192");
        checkEq(ContextWindow.chooseWindow(9800, false, 32768), 16384, "9800 -> 16384");
        checkEq(ContextWindow.chooseWindow(20000, false, 32768), 32768, "20000 -> 32768");
        checkEq(ContextWindow.chooseWindow(32500, false, 32768), -1, "32500+512 > 32768 -> -1");
        checkEq(ContextWindow.chooseWindow(31500, true, 32768), -1, "31500+1500 > 32768 -> -1");

        // PromptSpeedTracker median over last 5 replies
        ContextWindow.PromptSpeedTracker tr = new ContextWindow.PromptSpeedTracker();
        check(Math.abs(tr.medianTps() - 20.0) < 0.01, "empty tracker defaults to 20 tok/s");
        tr.record(10.0); tr.record(30.0); tr.record(20.0); tr.record(22.0); tr.record(18.0);
        check(Math.abs(tr.medianTps() - 20.0) < 0.01, "median of [10,18,20,22,30] = 20");
        tr.record(50.0); // drops 10.0 -> [18,20,22,30,50], median = 22
        check(Math.abs(tr.medianTps() - 22.0) < 0.01, "rolling 5-sample median = 22");
        ContextWindow.PromptSpeedTracker restored = ContextWindow.PromptSpeedTracker.deserialize(tr.serialize());
        check(Math.abs(restored.medianTps() - 22.0) < 0.01, "PromptSpeedTracker round-trip");

        // Wait estimate text
        checkEq(ContextWindow.formatWait(45), "about 45 seconds", "45s formatted in seconds");
        checkEq(ContextWindow.formatWait(90), "about 90 seconds", "90s still in seconds");
        checkEq(ContextWindow.formatWait(91), "about 2 minutes", ">90s rounded to minutes");
        long wait9800 = ContextWindow.estimateWaitSeconds(9800, 21.0, true); // 466.7 + 20 = 487s -> 8 min
        checkEq(ContextWindow.formatWait(wait9800), "about 8 minutes", "9800 tok @ 21 tok/s + 20s -> about 8 minutes");
    }

    private static void testTrimToFit() {
        // Paragraph boundary trim
        StringBuilder doc = new StringBuilder();
        for (int i = 1; i <= 20; i++) {
            if (i > 1) doc.append("\n\n");
            doc.append("Paragraph ").append(i).append(": ");
            for (int w = 0; w < 25; w++) doc.append("word").append(w).append(' ');
        }
        String trimmed = ContextWindow.trimDocumentToFit(doc.toString(), 220, false);
        check(ContextWindow.estimateTokensFallback(trimmed) <= 220, "trimmed text fits token budget");
        check(trimmed.endsWith("[trimmed to fit window]"), "trimmed text has marker");
        check(trimmed.contains("Paragraph 1:"), "keeps start of document");
        // Verify it cut cleanly at a paragraph boundary (no half-cut "Paragraph N:" word at the end)
        String beforeMarker = trimmed.substring(0, trimmed.indexOf("\n\n[trimmed to fit window]"));
        check(beforeMarker.endsWith("word24"), "cut cleanly at paragraph boundary: tail="
                + beforeMarker.substring(Math.max(0, beforeMarker.length() - 20)));

        // PDF page boundary trim
        StringBuilder pdf = new StringBuilder();
        for (int p = 1; p <= 10; p++) {
            if (p > 1) pdf.append("\n\n");
            pdf.append("--- page ").append(p).append(" ---\n");
            for (int w = 0; w < 40; w++) pdf.append("sentence").append(w).append(' ');
        }
        String trimmedPdf = ContextWindow.trimDocumentToFit(pdf.toString(), 260, true);
        check(ContextWindow.estimateTokensFallback(trimmedPdf) <= 260, "trimmed PDF fits token budget");
        check(trimmedPdf.contains("--- page 1 ---"), "trimmed PDF keeps page 1");
        check(!trimmedPdf.contains("--- page 10 ---"), "trimmed PDF drops tail pages");
        String pdfHead = trimmedPdf.substring(0, trimmedPdf.indexOf("\n\n[trimmed to fit window]"));
        check(pdfHead.endsWith("sentence39"), "PDF cut cleanly at page boundary");
    }

    private static void testTextExtraction() throws Exception {
        // 1. UTF-8 with BOM + CRLF normalization
        byte[] bomUtf8 = ("\uFEFFLine 1\r\nLine 2\rLine 3 — café").getBytes(StandardCharsets.UTF_8);
        DocumentAttachment.Extracted e1 = DocumentAttachment.extractTextBytes(bomUtf8, "notes.md", "text/markdown");
        checkEq(e1.text, "Line 1\nLine 2\nLine 3 — café", "BOM stripped and CRLF/CR normalized");

        // 2. ISO-8859-1 fallback on invalid UTF-8 bytes (0xE9 = 'é' in Latin-1)
        byte[] latin1 = new byte[]{'c', 'a', 'f', (byte) 0xE9, '\r', '\n', 'o', 'k'};
        DocumentAttachment.Extracted e2 = DocumentAttachment.extractTextBytes(latin1, "old.txt", "text/plain");
        checkEq(e2.text, "café\nok", "ISO-8859-1 fallback decodes 0xE9 as é");

        // 3. Binary file with NUL bytes rejected
        boolean rejectedBin = false;
        try {
            DocumentAttachment.extractTextBytes(new byte[]{0x7F, 'E', 'L', 'F', 0, 1, 2}, "bin.txt", "text/plain");
        } catch (IOException expected) {
            rejectedBin = true;
        }
        check(rejectedBin, "binary NUL bytes rejected");

        // 4. Bounded stream reader enforces size cap
        boolean rejectedBig = false;
        try {
            DocumentAttachment.readBounded(new ByteArrayInputStream(new byte[1025]), 1024);
        } catch (IOException expected) {
            rejectedBig = true;
        }
        check(rejectedBig, "readBounded refuses streams over limit");

        // 5. CSV width cap at 2,000 characters
        StringBuilder wideRow = new StringBuilder("id,payload\n1,");
        for (int i = 0; i < 2500; i++) wideRow.append('a');
        wideRow.append("\n2,short");
        DocumentAttachment.Extracted e3 = DocumentAttachment.extractTextBytes(
                wideRow.toString().getBytes(StandardCharsets.UTF_8), "table.csv", "text/csv");
        checkEq(e3.trimmedCsvRows, 1, "one wide CSV row trimmed");
        String[] csvLines = e3.text.split("\n", -1);
        checkEq(csvLines[0], "id,payload", "CSV header intact");
        checkEq(csvLines[1].length(), 2001, "wide CSV row capped at 2000 + ellipsis");
        check(csvLines[1].endsWith("…"), "capped CSV row ends with ellipsis");
        checkEq(csvLines[2], "2,short", "short CSV row intact");

        // 6. Model formatting + closing fence neutralization + chip label
        String formatted = DocumentAttachment.formatForModel("report.pdf", 4, "hello </file> world", "Summarize this");
        check(formatted.startsWith("Attached file: report.pdf (4 pages)\n\n<file>\n"), "header & open fence");
        check(formatted.contains("<\\/file>"), "inner </file> neutralized");
        check(formatted.endsWith("\n</file>\n\nSummarize this"), "close fence & user prompt");
        checkEq(DocumentAttachment.chipLabel("report.pdf", 4, 2300), "report.pdf · 4 pages · ~2,300 tokens", "chip label");

        // 7. Scanned PDF detection
        check(DocumentAttachment.isLikelyScannedPdf(3, "--- page 1 ---\n\n--- page 2 ---\n\n--- page 3 ---"),
                "empty 3-page PDF detected as scanned");
        check(!DocumentAttachment.isLikelyScannedPdf(2, "--- page 1 ---\nQuarterly financial report with plenty of text.\n\n--- page 2 ---\nMore detailed analysis here."),
                "text-rich PDF not flagged as scanned");
    }
}
