const std = @import("std");

/// State machine coordinating post-prefill HMX ION release, reserved b_w3 slab activation,
/// multi-turn on-demand HMX re-pack, and a per-prompt OOM failure latch so a failed re-pack
/// on chunk 0 keeps all subsequent chunks of the same prompt on GPU without repeatedly
/// evicting/reallocating b_w3.
pub const RepackLifecycle = struct {
    released: bool = false,
    repack_failed_prompt: bool = false,

    pub fn onReset(self: *RepackLifecycle) void {
        self.repack_failed_prompt = false;
    }

    pub const ReleaseResult = struct {
        released_now: bool,
        w3_activated: bool,
    };

    /// Called after prompt prefill finishes (before decode). Always clears the per-prompt
    /// repack-failure latch so the next turn's prompt can try HMX again.
    pub fn releaseAfterPrefill(self: *RepackLifecycle, enabled: bool, ctx: anytype) ReleaseResult {
        self.repack_failed_prompt = false;
        if (!enabled or self.released) return .{ .released_now = false, .w3_activated = false };
        ctx.freeHmxWeights();
        self.released = true;
        const w3_ok = ctx.activateW3();
        return .{ .released_now = true, .w3_activated = w3_ok };
    }

    pub const EnsureOutcome = enum {
        already_packed,
        repacked_ok,
        repack_failed_now,
        skipped_latched_fail,
    };

    /// Called at the start of each chunked prefill when HMX would be used (`n_units >= 8`).
    /// Returns true if HMX weights are ready for this chunk, false to run this chunk on GPU.
    pub fn ensurePackedForChunk(self: *RepackLifecycle, ctx: anytype) EnsureOutcome {
        if (!self.released) return .already_packed;
        if (self.repack_failed_prompt) return .skipped_latched_fail;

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
    }
};

test "repack failure latches for remainder of prompt without thrashing b_w3" {
    const MockCtx = struct {
        w3_active: bool = false,
        fail_repack: bool = true,
        free_calls: usize = 0,
        activate_calls: usize = 0,
        deactivate_calls: usize = 0,
        repack_calls: usize = 0,

        fn freeHmxWeights(self: *@This()) void {
            self.free_calls += 1;
        }
        fn isW3Active(self: *const @This()) bool {
            return self.w3_active;
        }
        fn activateW3(self: *@This()) bool {
            self.activate_calls += 1;
            self.w3_active = true;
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
    const r1 = lc.releaseAfterPrefill(true, &ctx);
    try std.testing.expect(r1.released_now);
    try std.testing.expect(r1.w3_activated);
    try std.testing.expect(lc.released);
    try std.testing.expect(ctx.w3_active);
    try std.testing.expectEqual(@as(usize, 1), ctx.free_calls);
    try std.testing.expectEqual(@as(usize, 1), ctx.activate_calls);

    // Turn 2: 5-chunk prompt where ION OOMs on chunk 0.
    try std.testing.expectEqual(RepackLifecycle.EnsureOutcome.repack_failed_now, lc.ensurePackedForChunk(&ctx));
    try std.testing.expect(lc.released);
    try std.testing.expect(lc.repack_failed_prompt);
    try std.testing.expect(ctx.w3_active); // b_w3 restored after OOM rollback
    try std.testing.expectEqual(@as(usize, 1), ctx.deactivate_calls);
    try std.testing.expectEqual(@as(usize, 1), ctx.repack_calls);
    try std.testing.expectEqual(@as(usize, 2), ctx.free_calls); // initial release + partial rollback
    try std.testing.expectEqual(@as(usize, 2), ctx.activate_calls); // initial + rollback restore

    // Chunks 1..4 of the SAME prompt must stay latched on GPU with ZERO b_w3 churn or repack retries.
    for (1..5) |_| {
        try std.testing.expectEqual(RepackLifecycle.EnsureOutcome.skipped_latched_fail, lc.ensurePackedForChunk(&ctx));
    }
    try std.testing.expect(ctx.w3_active);
    try std.testing.expectEqual(@as(usize, 1), ctx.deactivate_calls);
    try std.testing.expectEqual(@as(usize, 1), ctx.repack_calls);
    try std.testing.expectEqual(@as(usize, 2), ctx.activate_calls);

    // Prompt ends -> releaseAfterPrefill clears the latch without double-freeing or churning b_w3.
    const r2 = lc.releaseAfterPrefill(true, &ctx);
    try std.testing.expect(!r2.released_now);
    try std.testing.expect(!lc.repack_failed_prompt);
    try std.testing.expect(lc.released);
    try std.testing.expect(ctx.w3_active);
    try std.testing.expectEqual(@as(usize, 2), ctx.free_calls);
    try std.testing.expectEqual(@as(usize, 2), ctx.activate_calls);

    // Turn 3: memory pressure clears -> chunk 0 repacks cleanly, chunks 1..3 stay packed.
    ctx.fail_repack = false;
    try std.testing.expectEqual(RepackLifecycle.EnsureOutcome.repacked_ok, lc.ensurePackedForChunk(&ctx));
    try std.testing.expect(!lc.released);
    try std.testing.expect(!ctx.w3_active);
    try std.testing.expectEqual(@as(usize, 2), ctx.deactivate_calls);
    try std.testing.expectEqual(@as(usize, 2), ctx.repack_calls);

    for (1..4) |_| {
        try std.testing.expectEqual(RepackLifecycle.EnsureOutcome.already_packed, lc.ensurePackedForChunk(&ctx));
    }
    try std.testing.expectEqual(@as(usize, 2), ctx.repack_calls);

    // End of turn 3 -> releases HMX and reactivates b_w3 for decode.
    const r3 = lc.releaseAfterPrefill(true, &ctx);
    try std.testing.expect(r3.released_now);
    try std.testing.expect(r3.w3_activated);
    try std.testing.expect(ctx.w3_active);
}

test "onReset clears repack_failed_prompt latch" {
    var lc: RepackLifecycle = .{ .released = true, .repack_failed_prompt = true };
    lc.onReset();
    try std.testing.expect(!lc.repack_failed_prompt);
    try std.testing.expect(lc.released);
}
