package com.thinkoff.tensorfold;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;

/**
 * JVM tests for Item 2 (Remembered documents): StateStore atomic commit & predicate guard,
 * oldest-first eviction & LRU touch, active-chat protection, orphan temp cleanup,
 * ChatStore windowOverride persistence & delete cascade, and EngineCaps state_save flag.
 */
public final class StateStoreTest {
    private static void check(boolean cond, String msg) {
        if (!cond) throw new AssertionError(msg);
    }

    public static void main(String[] args) throws Exception {
        testCapsFlag();
        testAtomicCommitOverwriteAndValidation();
        testOldestFirstEvictionTouchAndProtection();
        testMetaFingerprintMismatchAndGrowthPolicy();
        testChatWindowOverrideAndDeleteCascade();
        testFormatAndCapHelpers();
        System.out.println("StateStoreTest ok");
    }

    private static void testCapsFlag() {
        check(!EngineCaps.DEFAULT.stateSave, "default stateSave must be false");
        EngineCaps on = EngineCaps.parse("{\"vision\":false,\"state_save\":true}");
        check(on.stateSave, "state_save=true parsed");
        EngineCaps off = EngineCaps.parse("{\"vision\":true}");
        check(!off.stateSave, "missing state_save defaults false");
    }

    private static void testAtomicCommitOverwriteAndValidation() throws Exception {
        File dir = Files.createTempDirectory("tf-states-atomic").toFile();
        // Reading/deleting before any write must NOT create files/states/
        check(!StateStore.hasState(dir, "1700000000001"), "no state yet");
        StateStore.delete(dir, "1700000000001");
        check(!new File(dir, StateStore.DIR).exists(), "hasState/delete must not create states/ dir");

        check(StateStore.stateFile(dir, null) == null, "null id rejected");
        check(StateStore.stateFile(dir, "") == null, "empty id rejected");
        check(StateStore.stateFile(dir, "../evil") == null, "path traversal rejected");
        check(StateStore.stateFile(dir, "12/34") == null, "slash rejected");
        check(StateStore.stateFile(dir, "abc") == null, "non-numeric id rejected");
        check(StateStore.stateFile(dir, "12345678901234567890") == null, "20-digit id rejected");

        String id = "1700000000001";
        File tmp = StateStore.tempFile(dir, id);
        check(tmp != null, "temp file created");
        Files.write(tmp.toPath(), "VERSION_1_DATA".getBytes(StandardCharsets.UTF_8));
        check(!StateStore.hasState(dir, id), "temp file not yet visible as committed state");
        check(StateStore.commitTemp(dir, id), "commitTemp succeeds");
        check(StateStore.hasState(dir, id), "committed state present");
        check(!tmp.exists(), "temp file moved cleanly");

        // 0-byte temp file must fail commit AND leave existing committed file intact!
        Files.write(tmp.toPath(), new byte[0]);
        check(!StateStore.commitTemp(dir, id), "0-byte temp commit fails");
        check(!tmp.exists(), "0-byte temp cleaned up");
        String afterFail = new String(Files.readAllBytes(StateStore.stateFile(dir, id).toPath()), StandardCharsets.UTF_8);
        check("VERSION_1_DATA".equals(afterFail), "existing state intact after 0-byte commit failure");

        // Predicate-cancelled commitTempIf must delete temp and preserve existing state
        Files.write(tmp.toPath(), "CANCELLED_DATA".getBytes(StandardCharsets.UTF_8));
        check(!StateStore.commitTempIf(dir, id, () -> false), "cancelled commit returns false");
        check(!tmp.exists(), "cancelled temp deleted");
        String afterCancel = new String(Files.readAllBytes(StateStore.stateFile(dir, id).toPath()), StandardCharsets.UTF_8);
        check("VERSION_1_DATA".equals(afterCancel), "existing state intact after cancelled commit");

        // Atomic overwrite replaces VERSION_1_DATA with VERSION_2_DATA
        Files.write(tmp.toPath(), "VERSION_2_DATA_LONGER".getBytes(StandardCharsets.UTF_8));
        check(StateStore.commitTemp(dir, id), "overwrite commit succeeds");
        String afterOverwrite = new String(Files.readAllBytes(StateStore.stateFile(dir, id).toPath()), StandardCharsets.UTF_8);
        check("VERSION_2_DATA_LONGER".equals(afterOverwrite), "overwrite updated content");

        // Non-.tfs and invalid-name files in states/ are ignored by listStates
        File statesDir = new File(dir, StateStore.DIR);
        Files.write(new File(statesDir, "notes.txt").toPath(), new byte[10]);
        Files.write(new File(statesDir, "badname.tfs").toPath(), new byte[10]);
        check(StateStore.listStates(dir).size() == 1, "listStates ignores junk files");

        // Orphan temp sweep
        File orphan = StateStore.tempFile(dir, "1700000000002");
        Files.write(orphan.toPath(), new byte[128]);
        check(StateStore.sweepOrphanedTemps(dir) == 1 && !orphan.exists(), "orphan temp swept");
    }

    private static void testOldestFirstEvictionTouchAndProtection() throws Exception {
        File dir = Files.createTempDirectory("tf-states-evict").toFile();
        String id1 = "1700000000010";
        String id2 = "1700000000020";
        String id3 = "1700000000030";
        String id4 = "1700000000040";

        writeState(dir, id1, 1000, 10_000L); // oldest
        writeState(dir, id2, 1000, 20_000L);
        writeState(dir, id3, 1000, 30_000L);
        writeState(dir, id4, 1000, 40_000L); // newest
        check(StateStore.totalBytes(dir) == 4000L && StateStore.count(dir) == 4, "4 states = 4000B");

        // Touch id1 so it becomes newest -> now id2 and id3 are oldest!
        StateStore.touch(dir, id1);
        int evicted = StateStore.evictToCap(dir, 2500L, id4);
        check(evicted == 2, "expected 2 evicted, got " + evicted);
        check(StateStore.hasState(dir, id1), "touched id1 survived LRU eviction");
        check(!StateStore.hasState(dir, id2) && !StateStore.hasState(dir, id3), "oldest untouched id2 & id3 evicted");
        check(StateStore.hasState(dir, id4), "id4 kept");

        // Protected chat must NEVER be evicted even if it is the oldest and exceeds cap!
        StateStore.stateFile(dir, id4).setLastModified(5_000L); // make protected id4 oldest
        int evicted2 = StateStore.evictToCap(dir, 500L, id4);
        check(evicted2 == 1, "only unprotected id1 evicted");
        check(StateStore.hasState(dir, id4) && !StateStore.hasState(dir, id1), "protected chat survived");

        // Auto-save threshold and dynamic free-space guard (512 MB reserve + estimated KV+DeltaNet size)
        long twoGb = 2L * 1024L * 1024L * 1024L;
        check(StateStore.shouldAutoSave(1000, 1000, twoGb), "1000 tokens + 2GB free -> save");
        check(!StateStore.shouldAutoSave(999, 1000, twoGb), "<1000 tokens -> skip");
        check(!StateStore.shouldAutoSave(5000, 1000, 100L * 1024L * 1024L), "low disk space -> skip");
        // 32K tokens needs ~512 MB reserve + ~778 MB state = ~1.29 GB, so 600 MB free must skip!
        check(!StateStore.shouldAutoSave(32768, 1000, 600L * 1024L * 1024L), "32K state needs more than 600MB free");
    }

    private static void testMetaFingerprintMismatchAndGrowthPolicy() throws Exception {
        File dir = Files.createTempDirectory("tf-states-meta").toFile();
        String id = "1700000000200";
        File tmp = StateStore.tempFile(dir, id);
        Files.write(tmp.toPath(), "STATE_BYTES".getBytes(StandardCharsets.UTF_8));
        StateStore.Meta meta = new StateStore.Meta("Qwen4-35B-A3B-Heretic-NVFP4+heretic", "0.5/5/lib123", 16384, 4200, 123456L);
        check(StateStore.commitTempWithMeta(dir, id, meta, () -> true), "commitTempWithMeta succeeds");

        StateStore.Meta readBack = StateStore.readMeta(dir, id);
        check(readBack != null && readBack.promptTokens == 4200 && readBack.maxCtx == 16384
                && "Qwen4-35B-A3B-Heretic-NVFP4+heretic".equals(readBack.modelPack)
                && "0.5/5/lib123".equals(readBack.engineBuild), "meta round-trip");

        // Exact match succeeds and keeps files
        check(StateStore.verifyOrDeleteMismatch(dir, id, "Qwen4-35B-A3B-Heretic-NVFP4+heretic", "0.5/5/lib123", 16384),
                "matching fingerprint passes");
        check(StateStore.hasState(dir, id) && StateStore.metaFile(dir, id).isFile(), "matching state & meta kept");

        // Model pack mismatch deletes both .tfs and .tfs.meta without calling engine load
        check(!StateStore.verifyOrDeleteMismatch(dir, id, "DifferentModel", "0.5/5/lib123", 16384),
                "model mismatch rejected");
        check(!StateStore.hasState(dir, id) && !StateStore.metaFile(dir, id).exists(),
                "model mismatch deleted both .tfs and .tfs.meta");

        // Engine build mismatch deletes both .tfs and .tfs.meta
        Files.write(StateStore.tempFile(dir, id).toPath(), "STATE_BYTES_2".getBytes(StandardCharsets.UTF_8));
        check(StateStore.commitTempWithMeta(dir, id, meta, () -> true), "recommit with meta");
        check(!StateStore.verifyOrDeleteMismatch(dir, id, "Qwen4-35B-A3B-Heretic-NVFP4+heretic", "0.6/6/lib999", 16384),
                "engine build mismatch rejected");
        check(!StateStore.hasState(dir, id) && !StateStore.metaFile(dir, id).exists(),
                "engine build mismatch deleted both files");

        // Missing sidecar meta deletes legacy/untagged state cleanly
        writeState(dir, id, 256, 10_000L);
        check(!StateStore.verifyOrDeleteMismatch(dir, id, "Qwen4-35B-A3B-Heretic-NVFP4+heretic", "0.5/5/lib123", 16384),
                "missing meta rejected");
        check(!StateStore.hasState(dir, id), "untagged state deleted");

        // Eviction also removes .tfs.meta sidecars
        String evId = "1700000000201";
        Files.write(StateStore.tempFile(dir, evId).toPath(), new byte[2000]);
        StateStore.commitTempWithMeta(dir, evId, meta, () -> true);
        check(StateStore.evictToCap(dir, 100L, null) == 1, "evicted 1");
        check(!StateStore.metaFile(dir, evId).exists(), "eviction removed .tfs.meta sidecar");

        // Meaningful growth threshold prevents rewriting 400 MB after every small reply, while leave-save catches small deltas
        long twoGb = 2L * 1024L * 1024L * 1024L;
        int bpt = EngineCaps.DEFAULT_KV_BYTES_PER_TOKEN;
        // First save at 1,500 tokens -> true
        check(StateStore.shouldSaveAfterReply(1500, 0, false, 1000, twoGb, bpt), "first save >= 1000");
        // Small follow-up at 16,000 -> 16,250 (+250 tokens) -> do NOT rewrite after reply!
        check(!StateStore.shouldSaveAfterReply(16250, 16000, true, 1000, twoGb, bpt),
                "small follow-up at 16K must NOT rewrite state after reply");
        // Meaningful growth at 16,000 -> 20,100 (+4,100 >= 25%) -> rewrite after reply!
        check(StateStore.shouldSaveAfterReply(20100, 16000, true, 1000, twoGb, bpt),
                "meaningful >=25% growth triggers post-reply save");
        // On leaving chat, 16,000 -> 16,250 DOES save so progress is kept without stalling mid-chat
        check(StateStore.shouldSaveOnLeave(16250, 16000, true, 1000, twoGb, bpt),
                "leaving chat saves unsaved growth");
        // On leaving chat with zero new tokens (16,000 -> 16,000) -> no redundant write
        check(!StateStore.shouldSaveOnLeave(16000, 16000, true, 1000, twoGb, bpt),
                "leaving chat with no new tokens skips redundant write");

        // Size budget matches PR 27 S26 measurement (~243 MB at 4,800 tokens; ~877 MB at 32K)
        long est4800 = StateStore.estimatedStateBytes(4800, bpt);
        check(est4800 >= 230L * 1024L * 1024L && est4800 <= 270L * 1024L * 1024L,
                "4.8K state estimate should be near 243 MB, got " + est4800);
        // A 32K state (~877 MB) must NOT save when user cap is 512 MB, but fits 2 GB cap
        check(!StateStore.shouldSaveAfterReply(32768, 0, false, 1000, 4L * 1024L * 1024L * 1024L, bpt,
                StateStore.capBytesFromMb(512)), "32K state exceeds 512 MB cap -> skip");
        check(StateStore.shouldSaveAfterReply(32768, 0, false, 1000, 4L * 1024L * 1024L * 1024L, bpt,
                StateStore.capBytesFromMb(2048)), "32K state fits 2 GB cap -> allow");

        // Native .tfs.tmp.tmp orphan cleanup
        File nativeTmp = new File(new File(dir, StateStore.DIR), "1700000000299" + StateStore.NATIVE_TMP_EXT);
        Files.write(nativeTmp.toPath(), new byte[64]);
        check(StateStore.sweepOrphanedTemps(dir) >= 1 && !nativeTmp.exists(), "native .tfs.tmp.tmp orphan swept");

        // tf_vk_state_load_status classification (-1/-3 refused; -4 deferred; 0 none; >0 restored; INT64_MIN unsupported)
        check(EngineBridge.isStateLoadRefused(-1L), "-1 is refused");
        check(EngineBridge.isStateLoadRefused(-3L), "-3 is refused");
        check(!EngineBridge.isStateLoadRefused(0L), "0 is not refused");
        check(!EngineBridge.isStateLoadRefused(4825L), ">0 restored is not refused");
        check(!EngineBridge.isStateLoadRefused(EngineBridge.STATE_STATUS_DEFERRED), "-4 deferred is not refused");
        check(!EngineBridge.isStateLoadRefused(EngineBridge.ERR_UNSUPPORTED), "ERR_UNSUPPORTED is not refused");
    }

    private static void testChatWindowOverrideAndDeleteCascade() throws Exception {
        File dir = Files.createTempDirectory("tf-states-del").toFile();
        String id = "1700000000100";
        JSONArray bubbles = new JSONArray()
                .put(new JSONObject().put("role", "user").put("text", "Read doc"))
                .put(new JSONObject().put("role", "assistant").put("text", "Done"));
        ChatStore.save(dir, id, new JSONArray(), bubbles, false, null, "off", 16384);
        JSONObject loaded = ChatStore.load(dir, id);
        check(loaded != null && loaded.optInt("windowOverride", 0) == 16384,
                "ChatStore persists windowOverride for raised-window remembered documents");

        writeState(dir, id, 2048, 50_000L);
        check(StateStore.hasState(dir, id), "state exists before delete");

        ChatStore.delete(dir, id);
        check(!StateStore.hasState(dir, id), "ChatStore.delete must remove saved state file!");

        writeState(dir, "1700000000101", 512, 60_000L);
        writeState(dir, "1700000000102", 768, 70_000L);
        long freed = StateStore.clearAll(dir);
        check(freed == 1280L && StateStore.count(dir) == 0 && StateStore.totalBytes(dir) == 0L,
                "clearAll freed " + freed);
    }

    private static void testFormatAndCapHelpers() {
        check(StateStore.normalizeCapMb(512) == 512, "512 valid");
        check(StateStore.normalizeCapMb(4096) == 4096, "4096 valid");
        check(StateStore.normalizeCapMb(999) == StateStore.DEFAULT_CAP_MB, "unknown cap -> default");
        check("0 MB".equals(StateStore.formatSize(0L)), "0 MB");
        check("1 MB".equals(StateStore.formatSize(1024L)), "tiny -> 1 MB");
        check("2.00 GB".equals(StateStore.formatSize(2L * 1024L * 1024L * 1024L)), "2.00 GB");
        check(StateStore.capChoiceLabels().length == StateStore.CAP_MB_CHOICES.length, "cap labels match choices");
    }

    private static void writeState(File dir, String id, int size, long mtime) throws Exception {
        File tmp = StateStore.tempFile(dir, id);
        Files.write(tmp.toPath(), new byte[size]);
        check(StateStore.commitTemp(dir, id), "writeState commit");
        StateStore.stateFile(dir, id).setLastModified(mtime);
    }
}
