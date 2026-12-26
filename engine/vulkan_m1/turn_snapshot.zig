//! Cross-turn answer-start snapshot ring and prefix/rollback helpers.
//! Keeps at most MAX_SNAPSHOTS (2) snapshots of non-KV recurrent/conv/PLE/MTP state
//! so multi-turn Qwen4 chats (where past answers are re-rendered with preserve_thinking=false)
//! can roll back to the answer start instead of re-reading the entire chat from token 0.
const std = @import("std");

pub const MAX_SNAPSHOTS: usize = 2;

/// Fixed-size, padding-free disk header for each persisted snapshot inside TFSTATE1 v2 files.
pub const SnapDiskHeader = extern struct {
    pos: u32 = 0,
    mtp_pos: u32 = 0,
    cur_bank: u32 = 0,
    conv_bank: u32 = 0,
    gdn_pending: u32 = 0,
    gdn_pending_undo: u32 = 0,
    ple_tail0: u32 = 0,
    ple_tail1: u32 = 0,
    has_mtp: u32 = 0,
    _pad: u32 = 0,
    data_bytes: u64 = 0,
};

comptime {
    if (@sizeOf(SnapDiskHeader) != 48) @compileError("SnapDiskHeader must be 48 bytes with no implicit padding");
}

pub const SnapshotMeta = struct {
    pos: u32 = 0,
    mtp_pos: u32 = 0,
    cur_bank: u32 = 0,
    conv_bank: u32 = 0,
    gdn_pending: bool = false,
    gdn_pending_undo: u32 = 0,
    ple_tail_toks: [2]u32 = .{ 0, 0 },
    has_mtp: bool = false,

    pub fn toDiskHeader(self: SnapshotMeta, data_bytes: u64) SnapDiskHeader {
        return .{
            .pos = self.pos,
            .mtp_pos = self.mtp_pos,
            .cur_bank = self.cur_bank,
            .conv_bank = self.conv_bank,
            .gdn_pending = @intFromBool(self.gdn_pending),
            .gdn_pending_undo = self.gdn_pending_undo,
            .ple_tail0 = self.ple_tail_toks[0],
            .ple_tail1 = self.ple_tail_toks[1],
            .has_mtp = @intFromBool(self.has_mtp),
            ._pad = 0,
            .data_bytes = data_bytes,
        };
    }

    pub fn fromDiskHeader(h: SnapDiskHeader) SnapshotMeta {
        return .{
            .pos = h.pos,
            .mtp_pos = h.mtp_pos,
            .cur_bank = h.cur_bank,
            .conv_bank = h.conv_bank,
            .gdn_pending = h.gdn_pending != 0,
            .gdn_pending_undo = h.gdn_pending_undo,
            .ple_tail_toks = .{ h.ple_tail0, h.ple_tail1 },
            .has_mtp = h.has_mtp != 0,
        };
    }
};

pub const SnapshotSlot = struct {
    valid: bool = false,
    seq: u64 = 0, // monotonically increasing capture sequence for newest-first selection & oldest eviction
    meta: SnapshotMeta = .{},
    data_len: usize = 0,
    buf: []u8 = &.{},

    pub fn activeSlice(self: *const SnapshotSlot) []const u8 {
        return self.buf[0..self.data_len];
    }

    pub fn ensureCap(self: *SnapshotSlot, a: std.mem.Allocator, need: usize) ![]u8 {
        if (self.buf.len < need) {
            if (self.buf.len > 0) a.free(self.buf);
            self.buf = &.{};
            self.buf = try a.alloc(u8, need);
        }
        self.data_len = need;
        return self.buf[0..need];
    }

    pub fn deinit(self: *SnapshotSlot, a: std.mem.Allocator) void {
        if (self.buf.len > 0) {
            a.free(self.buf);
            self.buf = &.{};
        }
        self.valid = false;
        self.data_len = 0;
        self.seq = 0;
    }
};

/// Bounded ring of at most MAX_SNAPSHOTS (2) answer-start snapshots.
pub const SnapshotRing = struct {
    slots: [MAX_SNAPSHOTS]SnapshotSlot = .{ .{}, .{} },
    next_seq: u64 = 1,

    pub fn clear(self: *SnapshotRing) void {
        for (&self.slots) |*s| {
            s.valid = false;
            s.data_len = 0;
            s.seq = 0;
        }
    }

    pub fn deinit(self: *SnapshotRing, a: std.mem.Allocator) void {
        for (&self.slots) |*s| s.deinit(a);
        self.next_seq = 1;
    }

    pub fn count(self: *const SnapshotRing) u32 {
        var n: u32 = 0;
        for (self.slots) |s| {
            if (s.valid) n += 1;
        }
        return n;
    }

    /// Selects the slot to write a new snapshot at `pos`:
    /// 1. Reuse an existing slot at the exact same `pos` (overwrite in place).
    /// 2. Use an empty (invalid) slot.
    /// 3. Evict the oldest slot (smallest `seq`, breaking ties by smallest `pos`).
    pub fn pickWriteSlot(self: *const SnapshotRing, pos: u32) usize {
        for (self.slots, 0..) |s, i| {
            if (s.valid and s.meta.pos == pos) return i;
        }
        for (self.slots, 0..) |s, i| {
            if (!s.valid) return i;
        }
        var victim: usize = 0;
        for (1..MAX_SNAPSHOTS) |i| {
            const cur = self.slots[i];
            const best = self.slots[victim];
            if (cur.seq < best.seq or (cur.seq == best.seq and cur.meta.pos < best.meta.pos)) {
                victim = i;
            }
        }
        return victim;
    }

    /// Copies all `parts` into a snapshot slot (keeping at most MAX_SNAPSHOTS snapshots).
    pub fn capture(
        self: *SnapshotRing,
        a: std.mem.Allocator,
        meta: SnapshotMeta,
        parts: []const []const u8,
    ) !usize {
        if (meta.pos == 0) return error.InvalidSnapshotPos;
        var total: usize = 0;
        for (parts) |p| total += p.len;
        const idx = self.pickWriteSlot(meta.pos);
        // Mark invalid while resizing in case allocation fails; existing slot content is not trusted if OOM.
        self.slots[idx].valid = false;
        const dst = try self.slots[idx].ensureCap(a, total);
        var off: usize = 0;
        for (parts) |p| {
            @memcpy(dst[off..][0..p.len], p);
            off += p.len;
        }
        self.slots[idx].meta = meta;
        self.slots[idx].seq = self.next_seq;
        self.next_seq += 1;
        self.slots[idx].valid = true;
        return idx;
    }

    /// Finds the newest valid snapshot with `snap.pos <= lcp` and `snap.pos < prompt_len`,
    /// compatible with the engine's MTP state (`has_mtp`, and when MTP is active `mtp_pos + 1 == pos`).
    /// Prefers the highest `pos` (longest reuse), breaking ties by newest `seq`.
    pub fn findBestRollback(self: *const SnapshotRing, lcp: usize, prompt_len: usize, engine_has_mtp: bool) ?usize {
        if (lcp == 0 or prompt_len <= 1) return null;
        const max_pos: usize = @min(lcp, prompt_len - 1);
        var best: ?usize = null;
        for (self.slots, 0..) |s, i| {
            if (!s.valid) continue;
            if (s.meta.pos == 0 or s.meta.pos > max_pos) continue;
            if (s.meta.has_mtp != engine_has_mtp) continue;
            if (engine_has_mtp and s.meta.mtp_pos + 1 != s.meta.pos) continue;
            if (best) |bi| {
                const bs = self.slots[bi];
                if (s.meta.pos > bs.meta.pos or (s.meta.pos == bs.meta.pos and s.seq > bs.seq)) {
                    best = i;
                }
            } else {
                best = i;
            }
        }
        return best;
    }

    /// Restores the raw slices of `slot_idx` into `dst_parts` (which must sum to `slot.data_len`),
    /// and invalidates any other snapshot strictly past `slot.meta.pos` because subsequent prefill
    /// will overwrite the KV cache above `slot.meta.pos`.
    pub fn restore(self: *SnapshotRing, slot_idx: usize, dst_parts: []const []u8) !SnapshotMeta {
        if (slot_idx >= MAX_SNAPSHOTS or !self.slots[slot_idx].valid) return error.InvalidSnapshotSlot;
        const slot = &self.slots[slot_idx];
        var total: usize = 0;
        for (dst_parts) |p| total += p.len;
        if (total != slot.data_len) return error.SnapshotSizeMismatch;
        const src = slot.activeSlice();
        var off: usize = 0;
        for (dst_parts) |p| {
            @memcpy(p, src[off..][0..p.len]);
            off += p.len;
        }
        const meta = slot.meta;
        for (&self.slots, 0..) |*other, i| {
            if (i != slot_idx and other.valid and other.meta.pos > meta.pos) {
                other.valid = false;
                other.data_len = 0;
                other.seq = 0;
            }
        }
        return meta;
    }

    /// Returns valid slot indices ordered oldest-to-newest (by `seq`, then `pos`) for deterministic serialization.
    pub fn orderedValid(self: *const SnapshotRing, out: *[MAX_SNAPSHOTS]usize) usize {
        var n: usize = 0;
        for (self.slots, 0..) |s, i| {
            if (s.valid) {
                out[n] = i;
                n += 1;
            }
        }
        if (n == 2) {
            const a = self.slots[out[0]];
            const b = self.slots[out[1]];
            if (b.seq < a.seq or (b.seq == a.seq and b.meta.pos < a.meta.pos)) {
                const tmp = out[0];
                out[0] = out[1];
                out[1] = tmp;
            }
        }
        return n;
    }
};

/// Longest common prefix length between `a` and `b`.
pub fn longestCommonPrefix(a: []const u32, b: []const u32) usize {
    const lim = @min(a.len, b.len);
    var i: usize = 0;
    while (i < lim and a[i] == b[i]) : (i += 1) {}
    return i;
}

/// Finds the answer-start snapshot boundary in `prompt_ids`.
///
/// Qwen4's chat template (with `preserve_thinking=false` on past turns) appends a trailing think opener
/// after `<|im_start|>assistant\n` (`<think>\n` when thinking is on, `<think>\n\n</think>\n\n` when off).
/// On turn N+1, past answers are rendered right after `<|im_start|>assistant\n` WITHOUT that think block,
/// so the LCP with turn N stops right before `<think>`.
///
/// Scanning backwards within the last 16 tokens (stopping at `<|im_start|>` so user-authored `<think>`
/// tokens are never matched) finds that opener. When `align_even` is true (MTP 2-token pair prefill),
/// rounds down to an even token index so turn N+1's 2-token GDN pair parity matches a fresh full read
/// from token 0 (0-ULP bit-exact).
pub fn findAnswerStartPos(
    prompt_ids: []const u32,
    think_start_id: ?u32,
    im_start_id: ?u32,
    align_even: bool,
) usize {
    if (prompt_ids.len == 0) return 0;
    var target: usize = prompt_ids.len;
    if (think_start_id) |ts| {
        const floor = prompt_ids.len -| 16;
        var i: usize = prompt_ids.len;
        while (i > floor) {
            i -= 1;
            const tok = prompt_ids[i];
            if (im_start_id) |ims| {
                if (tok == ims) break;
            }
            if (tok == ts) {
                if (i > 0) target = i;
                break;
            }
        }
    }
    if (align_even) {
        target &= ~@as(usize, 1);
    }
    return target;
}

// ============================================================================
// Host unit tests (fake KV/GDN/conv/undo/PLE/MTP state, zero Vulkan required)
// ============================================================================

test "longestCommonPrefix handles empty, partial, and exact matches" {
    try std.testing.expectEqual(@as(usize, 0), longestCommonPrefix(&.{}, &.{ 1, 2 }));
    try std.testing.expectEqual(@as(usize, 0), longestCommonPrefix(&.{ 9, 2 }, &.{ 1, 2 }));
    try std.testing.expectEqual(@as(usize, 3), longestCommonPrefix(&.{ 1, 2, 3, 4 }, &.{ 1, 2, 3, 9, 10 }));
    try std.testing.expectEqual(@as(usize, 4), longestCommonPrefix(&.{ 1, 2, 3, 4 }, &.{ 1, 2, 3, 4 }));
}

test "findAnswerStartPos locates trailing <think> opener and aligns pair parity" {
    const IM_START: u32 = 151644;
    const THINK: u32 = 151667;
    const END_THINK: u32 = 151668;

    // Thinking OFF: ... <|im_start|> assistant \n <think> \n\n </think> \n\n (think at index 6, even)
    const p_off_even = [_]u32{ 10, 20, 30, IM_START, 77091, 198, THINK, 271, END_THINK, 271 };
    try std.testing.expectEqual(@as(usize, 6), findAnswerStartPos(&p_off_even, THINK, IM_START, true));
    try std.testing.expectEqual(@as(usize, 6), findAnswerStartPos(&p_off_even, THINK, IM_START, false));

    // Thinking OFF with <think> at odd index 7 -> align_even rounds down to 6
    const p_off_odd = [_]u32{ 10, 20, 30, 40, IM_START, 77091, 198, THINK, 271, END_THINK, 271 };
    try std.testing.expectEqual(@as(usize, 6), findAnswerStartPos(&p_off_odd, THINK, IM_START, true));
    try std.testing.expectEqual(@as(usize, 7), findAnswerStartPos(&p_off_odd, THINK, IM_START, false));

    // Thinking HIGH: ... <|im_start|> assistant \n <think> \n (think at index 6)
    const p_high = [_]u32{ 10, 20, 30, IM_START, 77091, 198, THINK, 198 };
    try std.testing.expectEqual(@as(usize, 6), findAnswerStartPos(&p_high, THINK, IM_START, true));

    // User message contains <think>, but assistant opener has no <think>: must stop at <|im_start|>!
    const p_user_think = [_]u32{ IM_START, 872, 198, THINK, 42, IM_START, 77091, 198 };
    try std.testing.expectEqual(@as(usize, 8), findAnswerStartPos(&p_user_think, THINK, IM_START, true));
    try std.testing.expectEqual(@as(usize, 8), findAnswerStartPos(&p_user_think, THINK, IM_START, false));

    // Raw prompt without <think> (odd length 5 -> align_even=4, align_even=false -> 5)
    const p_raw = [_]u32{ 1, 2, 3, 4, 5 };
    try std.testing.expectEqual(@as(usize, 4), findAnswerStartPos(&p_raw, THINK, IM_START, true));
    try std.testing.expectEqual(@as(usize, 5), findAnswerStartPos(&p_raw, THINK, IM_START, false));
}

test "SnapshotRing captures, evicts oldest past MAX_SNAPSHOTS=2, rolls back fake GDN/MTP state, and invalidates newer branches" {
    const a = std.testing.allocator;
    var ring: SnapshotRing = .{};
    defer ring.deinit(a);

    // Fake engine buffers: GDN conv, GDN recurrent state, GDN undo, PLE tail, hidden, MTP saved_h, KV cache
    var gdn_conv: [16]u8 = undefined;
    var gdn_state: [32]u8 = undefined;
    var gdn_undo: [16]u8 = undefined;
    var ple_tail: [8]u8 = undefined;
    var b_h: [8]u8 = undefined;
    var mtp_saved_h: [8]u8 = undefined;
    var kv_cache: [64]u32 = @splat(0);

    // Turn 1: prefill up to answer start pos=10 (mtp_pos=9)
    @memset(&gdn_conv, 0x11);
    @memset(&gdn_state, 0x22);
    @memset(&gdn_undo, 0x33);
    @memset(&ple_tail, 0x44);
    @memset(&b_h, 0x55);
    @memset(&mtp_saved_h, 0x66);
    for (0..10) |i| kv_cache[i] = @intCast(100 + i);

    const meta1: SnapshotMeta = .{
        .pos = 10,
        .mtp_pos = 9,
        .cur_bank = 1,
        .conv_bank = 1,
        .gdn_pending = true,
        .gdn_pending_undo = 1,
        .ple_tail_toks = .{ 7, 8 },
        .has_mtp = true,
    };
    _ = try ring.capture(a, meta1, &.{ &gdn_conv, &gdn_state, &gdn_undo, &ple_tail, &b_h, &mtp_saved_h });
    try std.testing.expectEqual(@as(u32, 1), ring.count());

    // Simulate Turn 1 generating tokens 10..20 (mutating all buffers and KV[10..20])
    @memset(&gdn_conv, 0xAA);
    @memset(&gdn_state, 0xBB);
    @memset(&gdn_undo, 0xCC);
    @memset(&ple_tail, 0xDD);
    @memset(&b_h, 0xEE);
    @memset(&mtp_saved_h, 0xFF);
    for (10..20) |i| kv_cache[i] = @intCast(900 + i);

    // Turn 2: LCP is 10, prompt_len is 26 -> should pick slot at pos=10
    const best2 = ring.findBestRollback(10, 26, true);
    try std.testing.expect(best2 != null);
    const restored1 = try ring.restore(best2.?, &.{ &gdn_conv, &gdn_state, &gdn_undo, &ple_tail, &b_h, &mtp_saved_h });
    try std.testing.expectEqual(@as(u32, 10), restored1.pos);
    try std.testing.expectEqual(@as(u32, 9), restored1.mtp_pos);
    try std.testing.expectEqual(@as(u32, 1), restored1.cur_bank);
    try std.testing.expect(restored1.gdn_pending);
    try std.testing.expectEqual(@as(u32, 7), restored1.ple_tail_toks[0]);
    try std.testing.expectEqual(@as(u8, 0x11), gdn_conv[0]);
    try std.testing.expectEqual(@as(u8, 0x22), gdn_state[31]);
    try std.testing.expectEqual(@as(u8, 0x33), gdn_undo[15]);
    try std.testing.expectEqual(@as(u8, 0x66), mtp_saved_h[7]);
    // KV[0..10] untouched by truncation
    for (0..10) |i| try std.testing.expectEqual(@as(u32, @intCast(100 + i)), kv_cache[i]);

    // Turn 2 captures snapshot at pos=24
    @memset(&gdn_state, 0x77);
    const meta2: SnapshotMeta = .{ .pos = 24, .mtp_pos = 23, .has_mtp = true };
    _ = try ring.capture(a, meta2, &.{ &gdn_conv, &gdn_state, &ple_tail, &b_h, &mtp_saved_h });
    try std.testing.expectEqual(@as(u32, 2), ring.count());

    // Turn 3 captures snapshot at pos=38 -> must evict oldest (pos=10), keeping {24, 38}
    @memset(&gdn_state, 0x88);
    const meta3: SnapshotMeta = .{ .pos = 38, .mtp_pos = 37, .has_mtp = true };
    _ = try ring.capture(a, meta3, &.{ &gdn_conv, &gdn_state, &ple_tail, &b_h, &mtp_saved_h });
    try std.testing.expectEqual(@as(u32, 2), ring.count());
    try std.testing.expect(ring.findBestRollback(10, 50, true) == null); // pos=10 was evicted
    const b24 = ring.findBestRollback(24, 50, true);
    try std.testing.expect(b24 != null);
    try std.testing.expectEqual(@as(u32, 24), ring.slots[b24.?].meta.pos);

    // Rolling back to pos=24 must invalidate pos=38 (KV[24..38] will be overwritten by new branch)
    _ = try ring.restore(b24.?, &.{ &gdn_conv, &gdn_state, &ple_tail, &b_h, &mtp_saved_h });
    try std.testing.expectEqual(@as(u32, 1), ring.count());
    try std.testing.expectEqual(@as(u8, 0x77), gdn_state[0]);
    try std.testing.expect(ring.findBestRollback(38, 60, true) != null);
    try std.testing.expectEqual(@as(u32, 24), ring.slots[ring.findBestRollback(38, 60, true).?].meta.pos);

    // prompt_len == snap.pos must NOT match (need at least 1 token to produce logits)
    try std.testing.expect(ring.findBestRollback(24, 24, true) == null);
    // MTP mismatch must NOT match
    try std.testing.expect(ring.findBestRollback(24, 30, false) == null);
}

test "SnapDiskHeader round-trip and orderedValid" {
    const a = std.testing.allocator;
    var ring: SnapshotRing = .{};
    defer ring.deinit(a);

    const b1 = [_]u8{ 1, 2, 3, 4 };
    const b2 = [_]u8{ 5, 6, 7, 8 };
    _ = try ring.capture(a, .{ .pos = 12, .mtp_pos = 11, .cur_bank = 1, .conv_bank = 1, .gdn_pending = true, .gdn_pending_undo = 1, .ple_tail_toks = .{ 9, 10 }, .has_mtp = true }, &.{&b1});
    _ = try ring.capture(a, .{ .pos = 28, .mtp_pos = 27, .has_mtp = true }, &.{&b2});

    var order: [MAX_SNAPSHOTS]usize = undefined;
    const n = ring.orderedValid(&order);
    try std.testing.expectEqual(@as(usize, 2), n);
    try std.testing.expectEqual(@as(u32, 12), ring.slots[order[0]].meta.pos);
    try std.testing.expectEqual(@as(u32, 28), ring.slots[order[1]].meta.pos);

    const dh = ring.slots[order[0]].meta.toDiskHeader(ring.slots[order[0]].data_len);
    const rt = SnapshotMeta.fromDiskHeader(dh);
    try std.testing.expectEqual(@as(u32, 12), rt.pos);
    try std.testing.expectEqual(@as(u32, 11), rt.mtp_pos);
    try std.testing.expectEqual(@as(u32, 1), rt.cur_bank);
    try std.testing.expect(rt.gdn_pending);
    try std.testing.expectEqual(@as(u32, 9), rt.ple_tail_toks[0]);
    try std.testing.expectEqual(@as(u32, 10), rt.ple_tail_toks[1]);
    try std.testing.expect(rt.has_mtp);
    try std.testing.expectEqual(@as(u64, 4), dh.data_bytes);
}
