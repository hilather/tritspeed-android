const std = @import("std");

/// Post-prefill NPU memory reclamation strategy:
/// - `off`: keep HMX ION weights allocated during decode (default; PR 28 slab-audit cap fix still applies).
/// - `release_repack` (Design A, PR 29): free 774.5 MiB HMX ION after prefill, allocate a dedicated Vulkan
///   `b_w3` decode slab, rebind ternary MoE descriptor sets, and re-pack from resident Vulkan Q4 on multi-turn.
/// - `shared_arena` (Design B, "share one buffer"): allocate one contiguous ION/DMA-BUF arena via rpcmem,
///   import it once into Vulkan as `b_w3` (zero descriptor rebinding, zero alloc/free on transitions, zero OOM
///   risk on multi-turn, and zero CPU re-pack when decode never dirties the reserved `b_w3` slots).
///   Falls back automatically to `release_repack` if the device lacks `VK_EXT_external_memory_dma_buf`.
pub const ReclaimMode = enum {
    off,
    release_repack,
    shared_arena,

    pub fn name(self: ReclaimMode) []const u8 {
        return switch (self) {
            .off => "off",
            .release_repack => "release",
            .shared_arena => "arena",
        };
    }
};

/// Slab-audit-derived NPU memory constants for Qwen4-35B-A3B on PR 60 + 64 MiB slabs + single-bank GDN:
/// - Exact HMX ION footprint: 762.50 MiB (130 Q4 weights) + 12.00 MiB (M=512 A/C scratch) = 774.50 MiB.
/// - Single-bank GDN (-57.1 MiB) + 64 MiB slabs / 32 MiB dedicated-min (-20.4 MiB net at ctx=4k, -77.5 MiB total
///   vs Dec 21 256 MiB slabs + 2-bank GDN) brings non-cache Vulkan from 1792.0 MiB down to 1714.5 MiB.
/// - Net NPU overhead vs Dec 21 GPU baseline: 774.5 + ~15 (FastRPC) - 77.5 = 712 MiB -> 720 MB safe reserve.
/// - On 12 GB S26 (5458 MB GPU cap): prefill cap = 5458 - 720 = 4738 MB; decode reclaims the full 720 MB
///   (<= 774 MiB freed ION) to match the GPU path's 5458 MB decode cache exactly.
pub const DEFAULT_HMX_RESERVE_MB: usize = 720;
pub const HMX_FREED_ION_MB: usize = 774;
pub const MAX_CACHE_MB: usize = 5458;

pub fn parseReclaimMode(release_env: ?[]const u8, arena_env: ?[]const u8) ReclaimMode {
    if (arena_env) |s| {
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return .shared_arena;
    }
    if (release_env) |s| {
        if (std.mem.eql(u8, s, "arena") or std.mem.eql(u8, s, "2")) return .shared_arena;
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true") or std.mem.eql(u8, s, "release")) return .release_repack;
    }
    return .off;
}

/// Pure mirror of `vk_engine.zig` `pickSafeCacheMb` (slab-audit re-derived).
pub fn computeSafeCacheMb(
    total_mb: usize,
    avail_mb: usize,
    req_mb: ?usize,
    q4_mode: bool,
    hmx_prefill: bool,
    extra_res: usize,
    hmx_res_override: ?usize,
    hmx_cap_override: ?usize,
) usize {
    if (avail_mb == 0) {
        return if (req_mb) |v| @min(v, 2048) else 1280;
    }
    const is_8gb = total_mb > 0 and total_mb < 9500;
    const hmx_res: usize = if (!hmx_prefill) 0 else (hmx_res_override orelse DEFAULT_HMX_RESERVE_MB);
    const hmx_cap_12g: usize = hmx_cap_override orelse (MAX_CACHE_MB -| hmx_res);
    const cap: usize = if (req_mb != null)
        (if (hmx_prefill and total_mb > 0 and total_mb < 13500) hmx_cap_12g else MAX_CACHE_MB)
    else if (is_8gb)
        (if (q4_mode) @as(usize, 1280) else 512)
    else if (total_mb >= 13500)
        MAX_CACHE_MB
    else if (hmx_prefill)
        hmx_cap_12g
    else if (q4_mode)
        MAX_CACHE_MB
    else
        2560;
    const base_res: usize = if (req_mb != null)
        1536
    else if (is_8gb)
        (if (q4_mode) @as(usize, 1600) else 2500)
    else
        (if (q4_mode) @as(usize, 1500) else 2500);
    const reserve: usize = base_res + hmx_res + extra_res;
    const floor_mb: usize = if (req_mb != null) 256 else if (is_8gb) 384 else 512;
    const safe_max: usize = if (avail_mb <= reserve + floor_mb) floor_mb else @min(cap, avail_mb - reserve);
    if (req_mb) |v| return @max(floor_mb, @min(v, safe_max));
    return safe_max;
}

/// Extra decode-time cache MiB to reserve in `b_w3`, bounded by the 774 MiB HMX ION budget.
pub fn computeExtraDecodeMb(read_cache_mb: usize, decode_cache_mb: usize, mode: ReclaimMode) usize {
    if (mode == .off or decode_cache_mb <= read_cache_mb) return 0;
    return @min(decode_cache_mb - read_cache_mb, HMX_FREED_ION_MB);
}

/// State machine coordinating post-prefill HMX ION reclamation, reserved `b_w3` decode slab activation,
/// multi-turn on-demand HMX restoration/re-pack, and a per-prompt OOM failure latch (for Design A) so a
/// failed re-pack on chunk 0 keeps all subsequent chunks of the same prompt on GPU without thrashing `b_w3`.
pub const RepackLifecycle = struct {
    released: bool = false,
    repack_failed_prompt: bool = false,

    pub fn onReset(self: *RepackLifecycle) void {
        self.repack_failed_prompt = false;
    }

    pub fn onPromptStart(self: *RepackLifecycle) void {
        self.repack_failed_prompt = false;
    }

    pub const ReleaseResult = struct {
        released_now: bool,
        w3_activated: bool,
    };

    /// Called after prompt prefill finishes (before decode). Always clears the per-prompt
    /// repack-failure latch so the next turn's prompt can try HMX again.
    pub fn releaseAfterPrefill(self: *RepackLifecycle, mode: ReclaimMode, ctx: anytype) ReleaseResult {
        self.repack_failed_prompt = false;
        if (mode == .off or self.released) return .{ .released_now = false, .w3_activated = false };
        switch (mode) {
            .off => return .{ .released_now = false, .w3_activated = false },
            .release_repack => {
                ctx.freeHmxWeights();
                self.released = true;
                const w3_ok = ctx.activateW3();
                return .{ .released_now = true, .w3_activated = w3_ok };
            },
            .shared_arena => {
                ctx.unbindHmxArena();
                self.released = true;
                const w3_ok = ctx.activateW3();
                return .{ .released_now = true, .w3_activated = w3_ok };
            },
        }
    }

    pub const EnsureOutcome = enum {
        already_packed,
        restored_clean_arena,
        repacked_ok,
        repack_failed_now,
        skipped_latched_fail,
    };

    /// Called at the start of each chunked prefill when HMX would be used (`n_units >= 8`).
    pub fn ensurePackedForChunk(self: *RepackLifecycle, mode: ReclaimMode, ctx: anytype) EnsureOutcome {
        if (!self.released) return .already_packed;
        if (self.repack_failed_prompt) return .skipped_latched_fail;

        switch (mode) {
            .off => return .already_packed,
            .shared_arena => {
                const dirty = ctx.isW3Dirty();
                const had_w3 = ctx.isW3Active();
                if (had_w3) ctx.deactivateW3();
                if (!dirty) {
                    if (ctx.restoreCleanArena()) {
                        self.released = false;
                        return .restored_clean_arena;
                    }
                }
                if (!ctx.repackAllWeights()) {
                    ctx.unbindHmxArena();
                    self.released = true;
                    self.repack_failed_prompt = true;
                    if (had_w3) _ = ctx.activateW3();
                    return .repack_failed_now;
                }
                self.released = false;
                return .repacked_ok;
            },
            .release_repack => {
                const had_w3 = ctx.isW3Active();
                if (had_w3) ctx.deactivateW3();

                if (!ctx.repackAllWeights()) {
                    ctx.freeHmxWeights();
                    self.released = true;
                    self.repack_failed_prompt = true;
                    if (had_w3) _ = ctx.activateW3();
                    return .repack_failed_now;
                }
                self.released = false;
                return .repacked_ok;
            },
        }
    }
};

test "slab-audit cache sizing recovers full 5458 MB decode cache on 12 GB and 16 GB phones" {
    // 12 GB S26 (total=11800, avail=7500): GPU gets 5458, NPU prefill gets 4738, extra_decode = 720 -> 5458 total!
    const gpu_12 = computeSafeCacheMb(11800, 7500, null, true, false, 0, null, null);
    const npu_12 = computeSafeCacheMb(11800, 7500, null, true, true, 0, null, null);
    try std.testing.expectEqual(@as(usize, 5458), gpu_12);
    try std.testing.expectEqual(@as(usize, 4738), npu_12);
    const extra_12 = computeExtraDecodeMb(npu_12, gpu_12, .release_repack);
    try std.testing.expectEqual(@as(usize, 720), extra_12);
    try std.testing.expectEqual(gpu_12, npu_12 + extra_12);

    // 16 GB phone with ample headroom (total=16000, avail=10000): both reading & decode get 5458 directly
    const gpu_16 = computeSafeCacheMb(16000, 10000, null, true, false, 0, null, null);
    const npu_16 = computeSafeCacheMb(16000, 10000, null, true, true, 0, null, null);
    try std.testing.expectEqual(@as(usize, 5458), gpu_16);
    try std.testing.expectEqual(@as(usize, 5458), npu_16);
    try std.testing.expectEqual(@as(usize, 0), computeExtraDecodeMb(npu_16, gpu_16, .shared_arena));

    // Busy 16 GB phone (total=16000, avail=7000): reading 4780, decode recovers +678 -> 5458 exact
    const gpu_16_busy = computeSafeCacheMb(16000, 7000, null, true, false, 0, null, null);
    const npu_16_busy = computeSafeCacheMb(16000, 7000, null, true, true, 0, null, null);
    try std.testing.expectEqual(@as(usize, 5458), gpu_16_busy);
    try std.testing.expectEqual(@as(usize, 4780), npu_16_busy);
    try std.testing.expectEqual(@as(usize, 678), computeExtraDecodeMb(npu_16_busy, gpu_16_busy, .shared_arena));
}

test "repack failure latches for remainder of prompt without thrashing b_w3" {
    const MockCtx = struct {
        w3_active: bool = false,
        w3_dirty: bool = false,
        fail_repack: bool = true,
        free_calls: usize = 0,
        unbind_calls: usize = 0,
        restore_calls: usize = 0,
        activate_calls: usize = 0,
        deactivate_calls: usize = 0,
        repack_calls: usize = 0,

        fn freeHmxWeights(self: *@This()) void {
            self.free_calls += 1;
        }
        fn unbindHmxArena(self: *@This()) void {
            self.unbind_calls += 1;
        }
        fn restoreCleanArena(self: *@This()) bool {
            self.restore_calls += 1;
            return true;
        }
        fn isW3Active(self: *const @This()) bool {
            return self.w3_active;
        }
        fn isW3Dirty(self: *const @This()) bool {
            return self.w3_dirty;
        }
        fn activateW3(self: *@This()) bool {
            self.activate_calls += 1;
            self.w3_active = true;
            self.w3_dirty = false;
            return true;
        }
        fn deactivateW3(self: *@This()) void {
            self.deactivate_calls += 1;
            self.w3_active = false;
        }
        fn repackAllWeights(self: *@This()) bool {
            self.repack_calls += 1;
            return !self.fail_repack;
        }
    };

    var lc: RepackLifecycle = .{};
    var ctx: MockCtx = .{};

    // Turn 1: initial prefill finishes -> release HMX ION and activate b_w3 for decode.
    const r1 = lc.releaseAfterPrefill(.release_repack, &ctx);
    try std.testing.expect(r1.released_now);
    try std.testing.expect(r1.w3_activated);
    try std.testing.expect(lc.released);
    try std.testing.expect(ctx.w3_active);

    // Turn 2: 5-chunk prompt where ION OOMs on chunk 0.
    try std.testing.expectEqual(RepackLifecycle.EnsureOutcome.repack_failed_now, lc.ensurePackedForChunk(.release_repack, &ctx));
    try std.testing.expect(lc.released);
    try std.testing.expect(lc.repack_failed_prompt);
    try std.testing.expect(ctx.w3_active);
    try std.testing.expectEqual(@as(usize, 1), ctx.repack_calls);

    // Chunks 1..4 skip repack without touching b_w3.
    for (0..4) |_| {
        try std.testing.expectEqual(RepackLifecycle.EnsureOutcome.skipped_latched_fail, lc.ensurePackedForChunk(.release_repack, &ctx));
    }
    try std.testing.expectEqual(@as(usize, 1), ctx.repack_calls);
    try std.testing.expectEqual(@as(usize, 1), ctx.deactivate_calls);

    // End of Turn 2 clears latch; Turn 3 succeeds once memory recovers.
    _ = lc.releaseAfterPrefill(.release_repack, &ctx);
    try std.testing.expect(!lc.repack_failed_prompt);
    ctx.fail_repack = false;
    try std.testing.expectEqual(RepackLifecycle.EnsureOutcome.repacked_ok, lc.ensurePackedForChunk(.release_repack, &ctx));
    try std.testing.expect(!lc.released);
    try std.testing.expect(!ctx.w3_active);
}

test "shared arena skips CPU repack when decode does not dirty b_w3 and repacks in-place when dirty" {
    const MockCtx = struct {
        w3_active: bool = false,
        w3_dirty: bool = false,
        unbind_calls: usize = 0,
        restore_calls: usize = 0,
        activate_calls: usize = 0,
        deactivate_calls: usize = 0,
        repack_calls: usize = 0,

        fn freeHmxWeights(_: *@This()) void {}
        fn unbindHmxArena(self: *@This()) void {
            self.unbind_calls += 1;
        }
        fn restoreCleanArena(self: *@This()) bool {
            self.restore_calls += 1;
            return true;
        }
        fn isW3Active(self: *const @This()) bool {
            return self.w3_active;
        }
        fn isW3Dirty(self: *const @This()) bool {
            return self.w3_dirty;
        }
        fn activateW3(self: *@This()) bool {
            self.activate_calls += 1;
            self.w3_active = true;
            self.w3_dirty = false;
            return true;
        }
        fn deactivateW3(self: *@This()) void {
            self.deactivate_calls += 1;
            self.w3_active = false;
        }
        fn repackAllWeights(self: *@This()) bool {
            self.repack_calls += 1;
            return true;
        }
    };

    var lc: RepackLifecycle = .{};
    var ctx: MockCtx = .{};

    // Turn 1 prefill -> decode: unbind scratch, activate b_w3 (clean).
    const r1 = lc.releaseAfterPrefill(.shared_arena, &ctx);
    try std.testing.expect(r1.released_now and r1.w3_activated);
    try std.testing.expectEqual(@as(usize, 1), ctx.unbind_calls);

    // Turn 2 prefill with clean b_w3 (0 writes into reserved b_w3): zero repack!
    try std.testing.expectEqual(RepackLifecycle.EnsureOutcome.restored_clean_arena, lc.ensurePackedForChunk(.shared_arena, &ctx));
    try std.testing.expectEqual(@as(usize, 1), ctx.restore_calls);
    try std.testing.expectEqual(@as(usize, 0), ctx.repack_calls);

    // Turn 2 decode dirties b_w3; Turn 3 prefill repacks in-place.
    _ = lc.releaseAfterPrefill(.shared_arena, &ctx);
    ctx.w3_dirty = true;
    try std.testing.expectEqual(RepackLifecycle.EnsureOutcome.repacked_ok, lc.ensurePackedForChunk(.shared_arena, &ctx));
    try std.testing.expectEqual(@as(usize, 1), ctx.repack_calls);
    try std.testing.expect(!lc.released);
}

test "cancelled mid-prefill turn clears repack failure latch on next prompt start" {
    const MockCtx = struct {
        w3_active: bool = false,
        fail_repack: bool = true,
        fn freeHmxWeights(_: *@This()) void {}
        fn unbindHmxArena(_: *@This()) void {}
        fn restoreCleanArena(_: *@This()) bool {
            return false;
        }
        fn isW3Active(self: *const @This()) bool {
            return self.w3_active;
        }
        fn isW3Dirty(_: *const @This()) bool {
            return false;
        }
        fn activateW3(self: *@This()) bool {
            self.w3_active = true;
            return true;
        }
        fn deactivateW3(self: *@This()) void {
            self.w3_active = false;
        }
        fn repackAllWeights(self: *@This()) bool {
            return !self.fail_repack;
        }
    };

    var lc: RepackLifecycle = .{};
    var ctx: MockCtx = .{};
    _ = lc.releaseAfterPrefill(.release_repack, &ctx);

    // Turn 2 fails on chunk 0, then user stops mid-prefill before releaseAfterPrefill() runs.
    lc.onPromptStart();
    try std.testing.expectEqual(RepackLifecycle.EnsureOutcome.repack_failed_now, lc.ensurePackedForChunk(.release_repack, &ctx));
    try std.testing.expect(lc.repack_failed_prompt);

    // Turn 3 starts without releaseAfterPrefill() or reset() having run; onPromptStart() clears the latch.
    ctx.fail_repack = false;
    lc.onPromptStart();
    try std.testing.expect(!lc.repack_failed_prompt);
    try std.testing.expectEqual(RepackLifecycle.EnsureOutcome.repacked_ok, lc.ensurePackedForChunk(.release_repack, &ctx));
    try std.testing.expect(!lc.released);
}
