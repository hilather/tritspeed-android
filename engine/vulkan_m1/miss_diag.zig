//! Zero-overhead-when-off ExpertCache per-miss and prefetch timing diagnostics (`TF_VK_MISS_DIAG=1`).
//!
//! Salvaged standalone from PR 79 round 3 without any BITCOS code.
//!
//! Design invariants:
//!   - Default OFF (`TF_VK_MISS_DIAG` unset, empty, or starting with `'0'`).
//!   - When OFF, callers gate every timing read, atomic update, and counter write behind `ec.diag_on`,
//!     so the hot hit path executes zero atomics, zero clock reads, and zero per-expert branches.
//!   - `decode_ns` / `decode_ms` / `decode_per_load_ms` are kept at 0 with a `recordDecodeNs` hook so
//!     future CPU-decode/unpack PRs can populate them without changing the log schema.
//!   - Exact prefetch lifecycle accounting: every issued prefetch is classified into exactly one of
//!     `pf_landed` (completed before first poll/wait needed it) or `pf_late` (still running when
//!     checked/waited), preserving `pf_landed + pf_late == pf_issued` once in-flight prefetch drains.
//!   - `demand_block_ns` (demand-miss `runJobs` wall time) and `bg_wait_ns` (main-thread wait in
//!     `waitBgPrefetch`) are tracked separately with `total_block_ns = demand_block_ns + bg_wait_ns`.
//!   - `bg_work_ns` measures cumulative background-worker thread (`tid > 0`) execution time on expert
//!     loads (distinct from main-thread `bg_wait_ns`).
//!   - `io_ns` sums per-thread `pread()` wall time across concurrent I/O worker chunks, which includes
//!     kernel/UFS request-queue wait when multiple threads read concurrently (so `io_per_load_ms`
//!     reports aggregate thread-time per loaded expert, not single-thread wall latency).
const std = @import("std");

pub const MAX_TRACKED_PF_KEYS: usize = 8;

/// Parse a boolean env-var value using the repository's standard convention:
/// unset, empty, or starting with `'0'` => false; any other non-empty value => true.
pub fn parseEnvFlag(val: ?[]const u8) bool {
    const s = val orelse return false;
    return s.len > 0 and s[0] != '0';
}

/// Opt-in per-miss / prefetch timing diagnostics (`TF_VK_MISS_DIAG=1`, default OFF).
pub fn envMissDiag() bool {
    if (std.c.getenv("TF_VK_MISS_DIAG")) |ep| {
        return parseEnvFlag(std.mem.span(ep));
    }
    return false;
}

/// Immutable per-phase snapshot captured at the end of `prefill` and `decode`.
pub const PhaseSnapshot = struct {
    active: bool = false,
    hits: u64 = 0,
    misses: u64 = 0,
    loads: u64 = 0,
    io_ns: u64 = 0,
    /// Reserved for future CPU unpack/decode paths (always 0 in standalone PR without BITCOS).
    decode_ns: u64 = 0,
    stage_ns: u64 = 0,
    demand_block_ns: u64 = 0,
    bg_wait_ns: u64 = 0,
    bg_work_ns: u64 = 0,
    pf_issued: u64 = 0,
    pf_experts: u64 = 0,
    pf_landed: u64 = 0,
    pf_late: u64 = 0,
    pf_skipped_busy: u64 = 0,
    pf_hits: u64 = 0,

    pub fn ioMs(self: PhaseSnapshot) f64 {
        return @as(f64, @floatFromInt(self.io_ns)) / 1_000_000.0;
    }

    pub fn decodeMs(self: PhaseSnapshot) f64 {
        return @as(f64, @floatFromInt(self.decode_ns)) / 1_000_000.0;
    }

    pub fn stageMs(self: PhaseSnapshot) f64 {
        return @as(f64, @floatFromInt(self.stage_ns)) / 1_000_000.0;
    }

    pub fn demandBlockMs(self: PhaseSnapshot) f64 {
        return @as(f64, @floatFromInt(self.demand_block_ns)) / 1_000_000.0;
    }

    pub fn bgWaitMs(self: PhaseSnapshot) f64 {
        return @as(f64, @floatFromInt(self.bg_wait_ns)) / 1_000_000.0;
    }

    pub fn totalBlockMs(self: PhaseSnapshot) f64 {
        return @as(f64, @floatFromInt(self.demand_block_ns +| self.bg_wait_ns)) / 1_000_000.0;
    }

    pub fn bgWorkMs(self: PhaseSnapshot) f64 {
        return @as(f64, @floatFromInt(self.bg_work_ns)) / 1_000_000.0;
    }

    pub fn ioPerLoadMs(self: PhaseSnapshot) f64 {
        return if (self.loads > 0) self.ioMs() / @as(f64, @floatFromInt(self.loads)) else 0.0;
    }

    pub fn decodePerLoadMs(self: PhaseSnapshot) f64 {
        return if (self.loads > 0) self.decodeMs() / @as(f64, @floatFromInt(self.loads)) else 0.0;
    }

    pub fn stagePerLoadMs(self: PhaseSnapshot) f64 {
        return if (self.loads > 0) self.stageMs() / @as(f64, @floatFromInt(self.loads)) else 0.0;
    }

    pub fn blockPerMissMs(self: PhaseSnapshot) f64 {
        return if (self.misses > 0) self.totalBlockMs() / @as(f64, @floatFromInt(self.misses)) else 0.0;
    }

    /// Format the detailed per-phase `VK_MISS_DIAG` log line into `buf`.
    pub fn formatPhaseLine(self: PhaseSnapshot, phase: []const u8, buf: []u8) ![]const u8 {
        return std.fmt.bufPrint(
            buf,
            "VK_MISS_DIAG phase={s} hits={d} misses={d} loads={d} io_ms={d:.2} decode_ms={d:.2} stage_ms={d:.2} demand_block_ms={d:.2} bg_wait_ms={d:.2} total_block_ms={d:.2} bg_work_ms={d:.2} io_per_load_ms={d:.3} decode_per_load_ms={d:.3} stage_per_load_ms={d:.3} block_per_miss_ms={d:.3} pf_issued={d} pf_experts={d} pf_landed={d} pf_late={d} pf_skipped_busy={d} pf_hits={d}",
            .{
                phase,
                self.hits,
                self.misses,
                self.loads,
                self.ioMs(),
                self.decodeMs(),
                self.stageMs(),
                self.demandBlockMs(),
                self.bgWaitMs(),
                self.totalBlockMs(),
                self.bgWorkMs(),
                self.ioPerLoadMs(),
                self.decodePerLoadMs(),
                self.stagePerLoadMs(),
                self.blockPerMissMs(),
                self.pf_issued,
                self.pf_experts,
                self.pf_landed,
                self.pf_late,
                self.pf_skipped_busy,
                self.pf_hits,
            },
        );
    }
};

/// Format the compact end-of-run `MISS_DIAG` summary line covering both decode and prefill phases.
pub fn formatSummaryLine(prefill: PhaseSnapshot, decode: PhaseSnapshot, buf: []u8) ![]const u8 {
    return std.fmt.bufPrint(
        buf,
        "MISS_DIAG dec[io={d:.3} dec={d:.3} stg={d:.3} blk/m={d:.3}ms tot_blk={d:.1}ms bgw={d:.1}ms bg_work={d:.1}ms pf(land/late/skip/iss/hit)={d}/{d}/{d}/{d}/{d}] pre[io={d:.3} dec={d:.3} stg={d:.3} blk/m={d:.3}ms tot_blk={d:.1}ms bgw={d:.1}ms bg_work={d:.1}ms pf(land/late/skip/iss/hit)={d}/{d}/{d}/{d}/{d}]",
        .{
            decode.ioPerLoadMs(),
            decode.decodePerLoadMs(),
            decode.stagePerLoadMs(),
            decode.blockPerMissMs(),
            decode.totalBlockMs(),
            decode.bgWaitMs(),
            decode.bgWorkMs(),
            decode.pf_landed,
            decode.pf_late,
            decode.pf_skipped_busy,
            decode.pf_issued,
            decode.pf_hits,
            prefill.ioPerLoadMs(),
            prefill.decodePerLoadMs(),
            prefill.stagePerLoadMs(),
            prefill.blockPerMissMs(),
            prefill.totalBlockMs(),
            prefill.bgWaitMs(),
            prefill.bgWorkMs(),
            prefill.pf_landed,
            prefill.pf_late,
            prefill.pf_skipped_busy,
            prefill.pf_issued,
            prefill.pf_hits,
        },
    );
}

/// Mutable per-phase ExpertCache diagnostic counters.
/// All methods are safe to call only when `ec.diag_on` is true (and defensively check `enabled`
/// when called via helper entrypoints); atomic fields are only touched from worker threads when
/// `ec.diag_on` is true.
pub const MissDiag = struct {
    io_ns: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    /// Reserved for future CPU unpack/decode paths (stays 0 in standalone PR).
    decode_ns: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    stage_ns: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    bg_work_ns: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    demand_block_ns: u64 = 0,
    bg_wait_ns: u64 = 0,
    pf_issued: u64 = 0,
    pf_experts: u64 = 0,
    pf_landed: u64 = 0,
    pf_late: u64 = 0,
    pf_skipped_busy: u64 = 0,
    pf_hits: u64 = 0,
    /// Tracks whether the currently active in-flight background prefetch was already counted as late.
    bg_counted_late: bool = false,
    /// Target layer of the issued prefetch batch until that layer runs without it (then `maxInt`).
    inflight_pf_layer: usize = std.math.maxInt(usize),
    /// Keys published by the most recent completed prefetch batch and their target layer.
    last_pf_keys: [MAX_TRACKED_PF_KEYS]usize = @splat(0),
    last_pf_cnt: usize = 0,
    last_pf_layer: usize = std.math.maxInt(usize),
    phase_hits0: u64 = 0,
    phase_misses0: u64 = 0,
    phase_loads0: u64 = 0,

    pub inline fn recordIoNs(self: *MissDiag, dt_ns: u64) void {
        if (dt_ns > 0) _ = self.io_ns.fetchAdd(dt_ns, .monotonic);
    }

    /// Hook reserved for future CPU decode/unpack paths (unused in standalone PR; stays 0).
    pub inline fn recordDecodeNs(self: *MissDiag, dt_ns: u64) void {
        if (dt_ns > 0) _ = self.decode_ns.fetchAdd(dt_ns, .monotonic);
    }

    pub inline fn recordStageNs(self: *MissDiag, dt_ns: u64) void {
        if (dt_ns > 0) _ = self.stage_ns.fetchAdd(dt_ns, .monotonic);
    }

    pub inline fn recordBgWorkerNs(self: *MissDiag, dt_ns: u64) void {
        if (dt_ns > 0) _ = self.bg_work_ns.fetchAdd(dt_ns, .monotonic);
    }

    pub inline fn recordDemandBlockNs(self: *MissDiag, dt_ns: u64) void {
        self.demand_block_ns += dt_ns;
    }

    pub inline fn notePrefetchIssued(self: *MissDiag, layer: usize, n_experts: usize) void {
        self.inflight_pf_layer = layer;
        self.pf_issued += 1;
        self.pf_experts += n_experts;
        self.bg_counted_late = false;
    }

    /// Called when `pollBgPrefetch()` observes the active background prefetch already completed.
    pub inline fn notePrefetchPollDone(self: *MissDiag) void {
        if (!self.bg_counted_late) {
            self.pf_landed += 1;
        }
        self.bg_counted_late = false;
    }

    /// Called when `pollBgPrefetch()` observes the active background prefetch is still running.
    /// Counts `pf_late` at most once per issued prefetch even if polled across multiple layers.
    pub inline fn notePrefetchPollLate(self: *MissDiag) void {
        if (!self.bg_counted_late) {
            self.pf_late += 1;
            self.bg_counted_late = true;
        }
    }

    /// Called after `waitBgPrefetch()` drains an active background prefetch.
    /// `already_done` records whether `done_cnt >= bg_n_jobs` before the wait loop started.
    pub inline fn notePrefetchWaitDone(self: *MissDiag, already_done: bool, dt_ns: u64) void {
        self.bg_wait_ns += dt_ns;
        if (!self.bg_counted_late) {
            if (already_done) {
                self.pf_landed += 1;
            } else {
                self.pf_late += 1;
            }
        }
        self.bg_counted_late = false;
    }

    pub inline fn notePrefetchSkippedBusy(self: *MissDiag) void {
        self.pf_skipped_busy += 1;
    }

    /// Publish a completed prefetch batch so its target layer can credit `pf_hits`. A batch whose layer
    /// already ran while it was in flight is dropped: it served nothing on the step that issued it.
    pub fn setLastPrefetchKeys(self: *MissDiag, keys: []const usize) void {
        const n = @min(keys.len, MAX_TRACKED_PF_KEYS);
        if (n == 0 or keys[0] / 256 != self.inflight_pf_layer) {
            self.clearLastPrefetchKeys();
            return;
        }
        for (0..n) |i| self.last_pf_keys[i] = keys[i];
        self.last_pf_cnt = n;
        self.last_pf_layer = keys[0] / 256;
    }

    pub inline fn clearLastPrefetchKeys(self: *MissDiag) void {
        self.last_pf_cnt = 0;
        self.last_pf_layer = std.math.maxInt(usize);
    }

    /// `layer` has all its experts for this step: drop its published batch, or, if that batch is still in
    /// flight, make its later publication a no-op. Either way it cannot credit hits on a later step.
    pub inline fn noteLayerPassed(self: *MissDiag, layer: usize) void {
        if (self.last_pf_layer == layer) self.clearLastPrefetchKeys();
        if (self.inflight_pf_layer == layer) self.inflight_pf_layer = std.math.maxInt(usize);
    }

    pub inline fn hasPendingPrefetchForLayer(self: *const MissDiag, layer: usize) bool {
        return self.last_pf_cnt > 0 and self.last_pf_layer == layer;
    }

    /// Credit a single hit key for `layer` if it matches the pending prefetch batch for `layer`.
    pub inline fn noteSingleHit(self: *MissDiag, layer: usize, key: usize) void {
        if (self.last_pf_cnt == 0 or self.last_pf_layer != layer) return;
        for (0..self.last_pf_cnt) |pi| {
            if (self.last_pf_keys[pi] == key) {
                self.last_pf_keys[pi] = std.math.maxInt(usize);
                self.pf_hits += 1;
                return;
            }
        }
    }

    /// Per-layer prefetch-hit check (called ONCE per layer outside the per-expert hit loop).
    /// Checks all `eids[i]` with `protected[i] >= 0`. When `consume` is true, `layer` is done with its
    /// prefetch batch (published or still in flight), so unused keys never falsely match on a later step.
    pub fn noteLayerHits(self: *MissDiag, layer: usize, eids: []const u32, protected: []const i32, consume: bool) void {
        if (self.hasPendingPrefetchForLayer(layer)) {
            const n = @min(eids.len, protected.len);
            for (0..n) |i| {
                if (protected[i] >= 0) {
                    self.noteSingleHit(layer, layer * 256 + eids[i]);
                }
            }
        }
        if (consume) self.noteLayerPassed(layer);
    }

    /// Per-layer prefetch-hit check for `demandChunk` using `key_to_slot`.
    pub fn noteChunkHits(self: *MissDiag, layer: usize, eids: []const u32, key_to_slot: []const i32) void {
        if (self.last_pf_cnt == 0 or self.last_pf_layer != layer) return;
        for (eids) |eid| {
            const key = layer * 256 + eid;
            if (key < key_to_slot.len and key_to_slot[key] >= 0) {
                self.noteSingleHit(layer, key);
            }
        }
        self.clearLastPrefetchKeys();
    }

    pub fn resetPhase(self: *MissDiag, hits_now: u64, misses_now: u64, loads_now: u64) void {
        self.io_ns.store(0, .monotonic);
        self.decode_ns.store(0, .monotonic);
        self.stage_ns.store(0, .monotonic);
        self.bg_work_ns.store(0, .monotonic);
        self.demand_block_ns = 0;
        self.bg_wait_ns = 0;
        self.pf_issued = 0;
        self.pf_experts = 0;
        self.pf_landed = 0;
        self.pf_late = 0;
        self.pf_skipped_busy = 0;
        self.pf_hits = 0;
        self.bg_counted_late = false;
        self.clearLastPrefetchKeys();
        self.phase_hits0 = hits_now;
        self.phase_misses0 = misses_now;
        self.phase_loads0 = loads_now;
    }

    pub fn snapshot(self: *const MissDiag, hits_now: u64, misses_now: u64, loads_now: u64) PhaseSnapshot {
        return .{
            .active = true,
            .hits = hits_now -| self.phase_hits0,
            .misses = misses_now -| self.phase_misses0,
            .loads = loads_now -| self.phase_loads0,
            .io_ns = self.io_ns.load(.acquire),
            .decode_ns = self.decode_ns.load(.acquire),
            .stage_ns = self.stage_ns.load(.acquire),
            .demand_block_ns = self.demand_block_ns,
            .bg_wait_ns = self.bg_wait_ns,
            .bg_work_ns = self.bg_work_ns.load(.acquire),
            .pf_issued = self.pf_issued,
            .pf_experts = self.pf_experts,
            .pf_landed = self.pf_landed,
            .pf_late = self.pf_late,
            .pf_skipped_busy = self.pf_skipped_busy,
            .pf_hits = self.pf_hits,
        };
    }

    pub fn printPhase(snap: PhaseSnapshot, phase: []const u8) void {
        if (!snap.active) return;
        var buf: [1024]u8 = undefined;
        const line = snap.formatPhaseLine(phase, &buf) catch return;
        std.debug.print("{s}\n", .{line});
    }

    pub fn printSummary(prefill: PhaseSnapshot, decode: PhaseSnapshot) void {
        if (!prefill.active and !decode.active) return;
        var buf: [1024]u8 = undefined;
        const line = formatSummaryLine(prefill, decode, &buf) catch return;
        std.debug.print("{s}\n", .{line});
    }
};

// ---------------------------------------------------------------------------
// Host unit tests (`zig test -lc engine/vulkan_m1/miss_diag.zig`)
// ---------------------------------------------------------------------------

test "parseEnvFlag defaults OFF and parses truthy/falsy strings" {
    try std.testing.expect(!parseEnvFlag(null));
    try std.testing.expect(!parseEnvFlag(""));
    try std.testing.expect(!parseEnvFlag("0"));
    try std.testing.expect(!parseEnvFlag("01"));
    try std.testing.expect(parseEnvFlag("1"));
    try std.testing.expect(parseEnvFlag("true"));
    try std.testing.expect(parseEnvFlag("yes"));
}

test "synthetic prefill + decode miss and prefetch trace accounting" {
    var d: MissDiag = .{};
    var hits: u64 = 100;
    var misses: u64 = 20;
    var loads: u64 = 25;

    // --- Phase 1: Prefill ---
    // Start baseline cleanly (previous engine startup loads must not leak into prefill).
    d.resetPhase(hits, misses, loads);

    // 4 prefill hits + 3 prefill misses (each 1 load = 2 chunks).
    hits += 4;
    misses += 3;
    loads += 3;
    d.recordIoNs(1_500_000); // 1.5 ms total thread I/O
    d.recordIoNs(1_500_000); // +1.5 ms -> 3.0 ms total (1.000 ms/load)
    d.recordStageNs(300_000); // 0.3 ms total (0.100 ms/load)
    d.recordBgWorkerNs(1_200_000); // 1.2 ms bg worker execution
    d.recordDemandBlockNs(1_800_000); // 1.8 ms demand block (0.600 ms/miss)

    const pre = d.snapshot(hits, misses, loads);
    try std.testing.expect(pre.active);
    try std.testing.expectEqual(@as(u64, 4), pre.hits);
    try std.testing.expectEqual(@as(u64, 3), pre.misses);
    try std.testing.expectEqual(@as(u64, 3), pre.loads);
    try std.testing.expectEqual(@as(u64, 0), pre.decode_ns);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), pre.ioMs(), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.3), pre.stageMs(), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 1.8), pre.demandBlockMs(), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), pre.bgWaitMs(), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 1.8), pre.totalBlockMs(), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 1.2), pre.bgWorkMs(), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), pre.ioPerLoadMs(), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), pre.decodePerLoadMs(), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), pre.stagePerLoadMs(), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.6), pre.blockPerMissMs(), 1e-6);

    // --- Phase 2: Decode ---
    d.resetPhase(hits, misses, loads);

    // Prefetch #1: issued for layer 3 (2 experts: eids 10 and 11), lands on time.
    d.notePrefetchIssued(3, 2);
    loads += 2;
    d.recordIoNs(2_000_000);
    d.recordBgWorkerNs(2_000_000);
    d.notePrefetchPollDone();
    d.setLastPrefetchKeys(&[_]usize{ 3 * 256 + 10, 3 * 256 + 11 });

    // Layer 3 consumes eid 10 (hit -> pf_hit) and misses eid 12; eid 11 is NOT used at layer 3.
    hits += 1;
    misses += 1;
    loads += 1;
    d.noteLayerHits(3, &[_]u32{ 10, 12 }, &[_]i32{ 5, -1 }, true);
    try std.testing.expectEqual(@as(u64, 1), d.pf_hits);

    // Regression check (PR 79 stale-key bug): accessing eid 11 on a later step at layer 3
    // MUST NOT falsely credit another pf_hit because layer 3 already consumed that batch!
    d.noteLayerHits(3, &[_]u32{11}, &[_]i32{6}, true);
    try std.testing.expectEqual(@as(u64, 1), d.pf_hits);

    // Prefetch #2: issued for layer 4 (1 expert: eid 20), polled LATE at layer 4 (all hits, no wait),
    // skipped busy at layer 4, then polled AGAIN at layer 5 when finally done!
    // Regression check (PR 79 double-counting bug): must count late ONCE and landed ZERO times!
    d.notePrefetchIssued(4, 1);
    loads += 1;
    d.notePrefetchPollLate();
    d.notePrefetchSkippedBusy();
    d.notePrefetchPollLate(); // second late poll of the SAME prefetch -> no double count
    d.notePrefetchPollDone(); // completes later -> must NOT also increment pf_landed!

    // Prefetch #3: issued for layer 6 (1 expert), drained directly via waitBgPrefetch while still running.
    d.notePrefetchIssued(6, 1);
    loads += 1;
    d.notePrefetchWaitDone(false, 500_000); // 0.5 ms bg wait, counted late once

    // Prefetch #4: issued for layer 7 (1 expert), drained directly via waitBgPrefetch after already done.
    d.notePrefetchIssued(7, 1);
    loads += 1;
    d.notePrefetchWaitDone(true, 10_000); // 0.01 ms trivial drain, counted landed once

    // One more demand miss with 1.5 ms demand block + 0.5 ms I/O + 0.1 ms stage.
    misses += 1;
    loads += 1;
    d.recordIoNs(500_000);
    d.recordStageNs(100_000);
    d.recordDemandBlockNs(1_500_000);

    const dec = d.snapshot(hits, misses, loads);
    try std.testing.expectEqual(@as(u64, 1), dec.hits);
    try std.testing.expectEqual(@as(u64, 2), dec.misses);
    try std.testing.expectEqual(@as(u64, 7), dec.loads);
    try std.testing.expectEqual(@as(u64, 4), dec.pf_issued);
    try std.testing.expectEqual(@as(u64, 5), dec.pf_experts);
    try std.testing.expectEqual(@as(u64, 2), dec.pf_landed); // #1 and #4
    try std.testing.expectEqual(@as(u64, 2), dec.pf_late); // #2 and #3
    try std.testing.expectEqual(dec.pf_issued, dec.pf_landed + dec.pf_late);
    try std.testing.expectEqual(@as(u64, 1), dec.pf_skipped_busy);
    try std.testing.expectEqual(@as(u64, 1), dec.pf_hits);
    try std.testing.expectApproxEqAbs(@as(f64, 1.5), dec.demandBlockMs(), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.51), dec.bgWaitMs(), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 2.01), dec.totalBlockMs(), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 1.005), dec.blockPerMissMs(), 1e-6);

    // Verify formatting: `VK_MISS_DIAG` and end-of-run `MISS_DIAG`, zero BITCOS references.
    var line_buf: [512]u8 = undefined;
    const phase_line = try dec.formatPhaseLine("decode", &line_buf);
    try std.testing.expect(std.mem.startsWith(u8, phase_line, "VK_MISS_DIAG phase=decode "));
    try std.testing.expect(std.mem.indexOf(u8, phase_line, "pf_issued=4") != null);
    try std.testing.expect(std.mem.indexOf(u8, phase_line, "decode_ms=0.00") != null);
    try std.testing.expect(std.mem.indexOf(u8, phase_line, "BITCOS") == null);

    var sum_buf: [512]u8 = undefined;
    const sum_line = try formatSummaryLine(pre, dec, &sum_buf);
    try std.testing.expect(std.mem.startsWith(u8, sum_line, "MISS_DIAG dec["));
    try std.testing.expect(std.mem.indexOf(u8, sum_line, "pf(land/late/skip/iss/hit)=2/2/1/4/1") != null);
    try std.testing.expect(std.mem.indexOf(u8, sum_line, "] pre[") != null);
    try std.testing.expect(std.mem.indexOf(u8, sum_line, "BITCOS") == null);
}

test "prefetch batch published after its layer ran is never credited later" {
    const key = 3 * 256 + 10;
    var d: MissDiag = .{};

    // Batch for layer 3 is still running when layer 3 finds every pick resident (stepPair, n_rem == 0).
    d.notePrefetchIssued(3, 1);
    d.notePrefetchPollLate();
    d.noteLayerHits(3, &[_]u32{ 1, 2 }, &[_]i32{ 7, 8 }, true);
    // A later layer's poll publishes it; the next visit to layer 3 must not credit it.
    d.notePrefetchPollDone();
    d.setLastPrefetchKeys(&[_]usize{key});
    try std.testing.expect(!d.hasPendingPrefetchForLayer(3));
    d.noteLayerHits(3, &[_]u32{10}, &[_]i32{5}, true);
    try std.testing.expectEqual(@as(u64, 0), d.pf_hits);

    // Same when a GPU chain ran layer 3 (no noteLayerHits), and the end-of-step wait publishes.
    d.notePrefetchIssued(3, 1);
    d.noteLayerPassed(3);
    d.notePrefetchWaitDone(true, 0);
    d.setLastPrefetchKeys(&[_]usize{key});
    d.noteLayerHits(3, &[_]u32{10}, &[_]i32{5}, true);
    try std.testing.expectEqual(@as(u64, 0), d.pf_hits);

    // A layer that waits for its late batch (n_rem > 0, consume = false) still gets the credit, once.
    d.notePrefetchIssued(3, 1);
    d.notePrefetchPollLate();
    d.noteLayerHits(3, &[_]u32{ 1, 10 }, &[_]i32{ 7, -1 }, false);
    d.setLastPrefetchKeys(&[_]usize{key});
    d.noteLayerHits(3, &[_]u32{ 1, 10 }, &[_]i32{ 7, 5 }, true);
    try std.testing.expectEqual(@as(u64, 1), d.pf_hits);
    d.noteLayerHits(3, &[_]u32{10}, &[_]i32{5}, true);
    try std.testing.expectEqual(@as(u64, 1), d.pf_hits);

    // Passing another layer does not drop the batch in flight.
    d.notePrefetchIssued(4, 1);
    d.noteLayerPassed(3);
    d.setLastPrefetchKeys(&[_]usize{4 * 256 + 20});
    d.noteLayerHits(4, &[_]u32{20}, &[_]i32{9}, true);
    try std.testing.expectEqual(@as(u64, 2), d.pf_hits);
}

test "host bit-identical logits and cache state with MissDiag OFF vs ON" {
    // Deterministic miniature MoE ExpertCache + forward pass exercising prefill, decode,
    // hits, misses, LRU eviction, on-time prefetch, late prefetch, busy-skip, and BF16 logits SHA-256.
    // Runs identically with `diag_on = false` and `diag_on = true` and asserts:
    //   1. Bit-for-bit identical BF16 logits and SHA-256 digest across every step;
    //   2. Bit-for-bit identical cache slot state, hits, misses, and loads;
    //   3. Strictly zero diagnostic counter mutations when `diag_on = false`;
    //   4. Consistent non-zero accounting and `pf_landed + pf_late == pf_issued` when `diag_on = true`.
    const N_LAYERS: usize = 6;
    const N_EXP: usize = 32;
    const TOTAL_KEYS: usize = N_LAYERS * 256;
    const SLOTS: usize = 48;
    const TOPK: usize = 4;
    const HIDDEN: usize = 16;
    const VOCAB: usize = 32;
    const PREFILL_TOKS: usize = 8;
    const DECODE_STEPS: usize = 10;

    const SimResult = struct {
        logits: [(PREFILL_TOKS + DECODE_STEPS) * VOCAB]u16,
        sha: [32]u8,
        slot_key: [SLOTS]i32,
        hits: u64,
        misses: u64,
        loads: u64,
        pre_snap: PhaseSnapshot,
        dec_snap: PhaseSnapshot,
        diag_raw_io: u64,
        diag_raw_pf_issued: u64,
    };

    const runSim = struct {
        fn exec(diag_on: bool) SimResult {
            var key_to_slot: [TOTAL_KEYS]i32 = @splat(-1);
            var slot_key: [SLOTS]i32 = @splat(-1);
            var slot_age: [SLOTS]u64 = @splat(0);
            var slot_weights: [SLOTS][HIDDEN]f32 = undefined;
            for (0..SLOTS) |s| slot_weights[s] = @splat(0.0);

            var tick: u64 = 1;
            var hits: u64 = 0;
            var misses: u64 = 0;
            var loads: u64 = 0;
            var diag: MissDiag = .{};

            var bg_active: bool = false;
            var bg_done_at_step: usize = 0;
            var bg_keys: [8]usize = @splat(0);
            var bg_slots: [8]usize = @splat(0);
            var bg_cnt: usize = 0;

            const loadExpert = struct {
                fn fill(key: usize, dst: *[HIDDEN]f32, d_on: bool, md: *MissDiag, is_bg: bool) void {
                    for (0..HIDDEN) |j| {
                        const mix: u32 = @truncate((@as(u64, key) *% 2654435761 +% @as(u64, j) *% 40503) & 0xFFFF);
                        dst[j] = (@as(f32, @floatFromInt(mix)) / 32768.0) - 1.0;
                    }
                    if (d_on) {
                        md.recordIoNs(250_000 + @as(u64, @intCast(key % 7)) * 10_000);
                        md.recordStageNs(15_000);
                        if (is_bg) md.recordBgWorkerNs(265_000);
                    }
                }
            }.fill;

            const pickVictim = struct {
                fn find(sk: *const [SLOTS]i32, ages: *const [SLOTS]u64, prot: []const i32) usize {
                    var best: usize = 0;
                    var best_age: u64 = std.math.maxInt(u64);
                    for (0..SLOTS) |s| {
                        var is_p = false;
                        for (prot) |p| if (p == @as(i32, @intCast(s))) {
                            is_p = true;
                            break;
                        };
                        if (is_p) continue;
                        if (sk[s] < 0) return s;
                        if (ages[s] < best_age) {
                            best_age = ages[s];
                            best = s;
                        }
                    }
                    return best;
                }
            }.find;

            const finishBg = struct {
                fn done(
                    active: *bool,
                    cnt: *usize,
                    bkeys: *const [8]usize,
                    bslots: *const [8]usize,
                    sk: *[SLOTS]i32,
                    k2s: *[TOTAL_KEYS]i32,
                    ages: *[SLOTS]u64,
                    tk: *u64,
                    d_on: bool,
                    md: *MissDiag,
                ) void {
                    if (!active.*) return;
                    for (0..cnt.*) |bi| {
                        const k = bkeys[bi];
                        const sl = bslots[bi];
                        sk[sl] = @intCast(k);
                        k2s[k] = @intCast(sl);
                        tk.* += 1;
                        ages[sl] = tk.*;
                    }
                    if (d_on) md.setLastPrefetchKeys(bkeys[0..cnt.*]);
                    active.* = false;
                    cnt.* = 0;
                }
            }.done;

            var sha = std.crypto.hash.sha2.Sha256.init(.{});
            var logits_all: [(PREFILL_TOKS + DECODE_STEPS) * VOCAB]u16 = @splat(0);
            var h: [HIDDEN]f32 = undefined;
            for (0..HIDDEN) |j| h[j] = @as(f32, @floatFromInt(j + 1)) * 0.0625;

            if (diag_on) diag.resetPhase(hits, misses, loads);
            var pre_snap: PhaseSnapshot = .{};
            var dec_snap: PhaseSnapshot = .{};

            var global_step: usize = 0;
            for (0..(PREFILL_TOKS + DECODE_STEPS)) |t| {
                const is_decode = (t >= PREFILL_TOKS);
                if (t == PREFILL_TOKS) {
                    if (diag_on) {
                        pre_snap = diag.snapshot(hits, misses, loads);
                        diag.resetPhase(hits, misses, loads);
                    }
                }

                for (0..N_LAYERS) |L| {
                    global_step += 1;
                    // Poll active background prefetch at start of layer (mirrors stepPair).
                    var bg_late_now = false;
                    if (bg_active) {
                        if (global_step >= bg_done_at_step) {
                            if (diag_on) diag.notePrefetchPollDone();
                            finishBg(&bg_active, &bg_cnt, &bg_keys, &bg_slots, &slot_key, &key_to_slot, &slot_age, &tick, diag_on, &diag);
                        } else {
                            if (diag_on) diag.notePrefetchPollLate();
                            bg_late_now = true;
                        }
                    }

                    // Deterministic router picks from hidden state + (t, L).
                    var picks: [TOPK]u32 = undefined;
                    for (0..TOPK) |k| {
                        const raw: usize = (t * 7 + L * 11 + k * 5) % N_EXP;
                        picks[k] = @intCast(raw);
                    }

                    // Hit check (mirrors planUnionM2Split / demand8).
                    var prot: [TOPK]i32 = @splat(-1);
                    var n_miss: usize = 0;
                    for (picks, 0..) |eid, pi| {
                        const key = L * 256 + eid;
                        const s = key_to_slot[key];
                        if (s >= 0) {
                            prot[pi] = s;
                            tick += 1;
                            slot_age[@intCast(s)] = tick;
                            hits += 1;
                        } else {
                            n_miss += 1;
                        }
                    }
                    if (diag_on) diag.noteLayerHits(L, &picks, &prot, !bg_late_now or n_miss == 0);

                    // Wait for late bg prefetch if there are misses (mirrors waitBgPrefetch).
                    if (bg_late_now and n_miss > 0) {
                        const already = (global_step >= bg_done_at_step);
                        finishBg(&bg_active, &bg_cnt, &bg_keys, &bg_slots, &slot_key, &key_to_slot, &slot_age, &tick, diag_on, &diag);
                        if (diag_on) diag.notePrefetchWaitDone(already, 180_000);
                        // Re-check misses that just landed via bg prefetch.
                        n_miss = 0;
                        for (picks, 0..) |eid, pi| {
                            if (prot[pi] >= 0) continue;
                            const key = L * 256 + eid;
                            const s = key_to_slot[key];
                            if (s >= 0) {
                                prot[pi] = s;
                                tick += 1;
                                slot_age[@intCast(s)] = tick;
                                hits += 1;
                            } else {
                                n_miss += 1;
                            }
                        }
                        if (diag_on) diag.noteLayerHits(L, &picks, &prot, true);
                    }

                    // Demand-load remaining misses.
                    if (n_miss > 0) {
                        if (bg_active) {
                            const already = (global_step >= bg_done_at_step);
                            finishBg(&bg_active, &bg_cnt, &bg_keys, &bg_slots, &slot_key, &key_to_slot, &slot_age, &tick, diag_on, &diag);
                            if (diag_on) diag.notePrefetchWaitDone(already, 90_000);
                        }
                        for (picks, 0..) |eid, pi| {
                            if (prot[pi] >= 0) continue;
                            const key = L * 256 + eid;
                            const sl = pickVictim(&slot_key, &slot_age, &prot);
                            if (slot_key[sl] >= 0) key_to_slot[@intCast(slot_key[sl])] = -1;
                            loadExpert(key, &slot_weights[sl], diag_on, &diag, false);
                            slot_key[sl] = @intCast(key);
                            key_to_slot[key] = @intCast(sl);
                            tick += 1;
                            slot_age[sl] = tick;
                            prot[pi] = @intCast(sl);
                            misses += 1;
                            loads += 1;
                        }
                        if (diag_on) diag.recordDemandBlockNs(@as(u64, n_miss) * 320_000);
                    }

                    // Accumulate routed expert outputs into `h`.
                    for (0..TOPK) |pi| {
                        const sl: usize = @intCast(prot[pi]);
                        const w_gate: f32 = 1.0 / @as(f32, @floatFromInt(TOPK));
                        for (0..HIDDEN) |j| {
                            h[j] = h[j] * 0.95 + slot_weights[sl][j] * w_gate * 0.25;
                        }
                    }

                    // Decode-phase async prefetch for L+1 (with deterministic on-time, late, and busy-skip cases).
                    if (is_decode and L + 1 < N_LAYERS) {
                        if (bg_active) {
                            if (diag_on) diag.notePrefetchSkippedBusy();
                        } else {
                            const cand_eid: u32 = @intCast((t * 7 + (L + 1) * 11) % N_EXP);
                            const cand_key: usize = (L + 1) * 256 + cand_eid;
                            if (key_to_slot[cand_key] < 0) {
                                const sl = pickVictim(&slot_key, &slot_age, &prot);
                                if (slot_key[sl] >= 0) key_to_slot[@intCast(slot_key[sl])] = -1;
                                slot_key[sl] = -1;
                                loadExpert(cand_key, &slot_weights[sl], diag_on, &diag, true);
                                bg_keys[0] = cand_key;
                                bg_slots[0] = sl;
                                bg_cnt = 1;
                                bg_active = true;
                                // Alternate on-time (+1) and late (+2) completions deterministically.
                                bg_done_at_step = global_step + (if ((t + L) % 3 == 0) @as(usize, 2) else @as(usize, 1));
                                loads += 1;
                                if (diag_on) diag.notePrefetchIssued(L + 1, 1);
                            }
                        }
                    }
                }

                // End-of-step drain (mirrors stepPair line 11303).
                if (bg_active) {
                    const already = (global_step >= bg_done_at_step);
                    finishBg(&bg_active, &bg_cnt, &bg_keys, &bg_slots, &slot_key, &key_to_slot, &slot_age, &tick, diag_on, &diag);
                    if (diag_on) diag.notePrefetchWaitDone(already, 40_000);
                }

                // Project `h` -> BF16 logits and fold into SHA-256 (exact `TF_VK_LOGITS_SHA` convention).
                var step_logits: [VOCAB]u16 = undefined;
                for (0..VOCAB) |v| {
                    var acc: f32 = 0.0;
                    for (0..HIDDEN) |j| {
                        const coeff: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((v * 13 + j * 3) % 17)) - 8)) * 0.125;
                        acc += h[j] * coeff;
                    }
                    // Round-to-nearest-even F32 -> BF16
                    const bits: u32 = @bitCast(acc);
                    const rounded: u32 = bits +% 0x7FFF +% ((bits >> 16) & 1);
                    step_logits[v] = @truncate(rounded >> 16);
                }
                @memcpy(logits_all[t * VOCAB ..][0..VOCAB], &step_logits);
                sha.update(std.mem.sliceAsBytes(&step_logits));
            }

            if (diag_on) dec_snap = diag.snapshot(hits, misses, loads);
            var digest: [32]u8 = undefined;
            sha.final(&digest);
            return .{
                .logits = logits_all,
                .sha = digest,
                .slot_key = slot_key,
                .hits = hits,
                .misses = misses,
                .loads = loads,
                .pre_snap = pre_snap,
                .dec_snap = dec_snap,
                .diag_raw_io = diag.io_ns.load(.acquire),
                .diag_raw_pf_issued = diag.pf_issued,
            };
        }
    }.exec;

    const off = runSim(false);
    const on = runSim(true);

    // 1. Bit-for-bit identical BF16 logits and SHA-256 digest!
    try std.testing.expectEqualSlices(u16, &off.logits, &on.logits);
    try std.testing.expectEqualSlices(u8, &off.sha, &on.sha);

    // 2. Identical cache state and counters (zero behaviour perturbation)!
    try std.testing.expectEqualSlices(i32, &off.slot_key, &on.slot_key);
    try std.testing.expectEqual(off.hits, on.hits);
    try std.testing.expectEqual(off.misses, on.misses);
    try std.testing.expectEqual(off.loads, on.loads);

    // 3. When OFF, strictly zero diagnostic mutations!
    try std.testing.expect(!off.pre_snap.active);
    try std.testing.expect(!off.dec_snap.active);
    try std.testing.expectEqual(@as(u64, 0), off.diag_raw_io);
    try std.testing.expectEqual(@as(u64, 0), off.diag_raw_pf_issued);

    // 4. When ON, full phase split & prefetch accounting invariants hold!
    try std.testing.expect(on.pre_snap.active and on.dec_snap.active);
    try std.testing.expectEqual(on.hits, on.pre_snap.hits + on.dec_snap.hits);
    try std.testing.expectEqual(on.misses, on.pre_snap.misses + on.dec_snap.misses);
    try std.testing.expectEqual(on.loads, on.pre_snap.loads + on.dec_snap.loads);
    try std.testing.expect(on.pre_snap.io_ns > 0 and on.pre_snap.demand_block_ns > 0);
    try std.testing.expect(on.dec_snap.io_ns > 0 and on.dec_snap.pf_issued > 0);
    try std.testing.expectEqual(on.dec_snap.pf_issued, on.dec_snap.pf_landed + on.dec_snap.pf_late);
    try std.testing.expectEqual(@as(u64, 0), on.pre_snap.decode_ns);
    try std.testing.expectEqual(@as(u64, 0), on.dec_snap.decode_ns);
}
