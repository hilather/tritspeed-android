//! Cross-turn exact prefill snapshot ring and prefix/rollback helpers.
//! Keeps at most MAX_SNAPSHOTS (2) snapshots of non-KV recurrent/conv/PLE/MTP state at clean
//! even prefill-only boundaries (before `<think>` when thinking is enabled, or at the prefill
//! body end before any speculative decoded answer tokens when thinking is off) so later turns
//! roll back and re-read from an exact prefill boundary instead of re-reading from token 0 or
//! reusing non-exact decoded KV/GDN state.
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

    /// Total heap bytes currently allocated across all snapshot slot buffers.
    pub fn allocatedBytes(self: *const SnapshotRing) usize {
        var total: usize = 0;
        for (self.slots) |s| total += s.buf.len;
        return total;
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
    /// compatible with the engine's MTP state (`has_mtp`, and when MTP is active `mtp_pos + 1 == pos`),
    /// and aligned to `align_tokens` (e.g. 2 for M=2 GDN pair parity, or `chunk_max` in chunk-aligned mode).
    /// Prefers the highest `pos` (longest reuse), breaking ties by newest `seq`.
    pub fn findBestRollbackAligned(
        self: *const SnapshotRing,
        lcp: usize,
        prompt_len: usize,
        engine_has_mtp: bool,
        align_tokens: usize,
    ) ?usize {
        if (lcp == 0 or prompt_len <= 1) return null;
        const max_pos: usize = @min(lcp, prompt_len - 1);
        const step_align: usize = @max(@as(usize, 1), align_tokens);
        var best: ?usize = null;
        for (self.slots, 0..) |s, i| {
            if (!s.valid) continue;
            if (s.meta.pos == 0 or s.meta.pos > max_pos) continue;
            if (s.meta.pos % step_align != 0) continue;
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

    pub fn findBestRollback(self: *const SnapshotRing, lcp: usize, prompt_len: usize, engine_has_mtp: bool) ?usize {
        return self.findBestRollbackAligned(lcp, prompt_len, engine_has_mtp, if (engine_has_mtp) 2 else 1);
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

/// Finds the trailing open `<think>` opener boundary in `prompt_ids`.
///
/// With thinking off, Qwen4's prompt already reuses the full prefix via exact suffix reuse, so
/// snapshots are only needed for the open `<think>` opener when thinking is enabled (e.g.
/// `<|im_start|>assistant\n<think>\n`). On turn N+1, past answers are re-rendered with
/// `preserve_thinking=false` (stripping `<think>...</think>`), so the LCP with turn N stops
/// before `<think>`.
///
/// Scans backwards within the trailing 16 tokens:
/// - Stops and returns `null` if `<|im_start|>` is reached first (user-authored `<think>` is ignored).
/// - Stops and returns `null` if `</think>` is reached before `<think>` (closed empty think block).
/// - Returns `null` if no trailing `<think>` opener exists or if the aligned target would be 0.
/// - When `align_even` is true (MTP 2-token pair prefill), rounds down to an even token index so
///   turn N+1's 2-token GDN pair parity matches a fresh full read from token 0 (0-ULP bit-exact).
/// Always returns a position strictly `< prompt_ids.len` when non-null.
pub fn findThinkOpenerPos(
    prompt_ids: []const u32,
    think_start_id: ?u32,
    think_end_id: ?u32,
    im_start_id: ?u32,
    align_even: bool,
) ?usize {
    const ts = think_start_id orelse return null;
    if (prompt_ids.len <= 1) return null;
    const floor = prompt_ids.len -| 16;
    var i: usize = prompt_ids.len;
    while (i > floor) {
        i -= 1;
        const tok = prompt_ids[i];
        if (im_start_id) |ims| {
            if (tok == ims) return null;
        }
        if (think_end_id) |te| {
            if (tok == te) return null;
        }
        if (tok == ts) {
            if (i == 0) return null;
            const target: usize = if (align_even) (i & ~@as(usize, 1)) else i;
            return if (target > 0) target else null;
        }
    }
    return null;
}

/// Finds the start of the trailing chat generation prompt (the last `<|im_start|>` within
/// the trailing 16 tokens), or if no `<|im_start|>` appears there, one token before the
/// earliest trailing `<think>` token (covering both open `<think>[\n]` when thinking is ON
/// and closed `<think>\n\n</think>\n\n` stubs when thinking is OFF).
///
/// Stopping at the trailing `<|im_start|>` keeps the snapshot strictly before the entire
/// generation prompt (`<|im_start|>assistant\n` plus any `<think>` / `</think>` prefix), so:
/// - Tool follow-ups (where the re-rendered `assistant` message with `tool_calls` omits both
///   thinking and any closed `<think>\n\n</think>\n\n` stub) ALWAYS have `LCP >= snap_pos`
///   with thinking ON and OFF.
/// - Re-rendered replies whose first character BPE-merges with the `\n` after `assistant`
///   (e.g. `\n\n`, `\n-`, `\n#`) still have `LCP >= snap_pos`.
/// - Mode switches (thinking ON <-> OFF) between turns still reuse the snapshot cleanly.
pub fn findTrailingGenPromptPos(
    prompt_ids: []const u32,
    think_start_id: ?u32,
    im_start_id: ?u32,
) ?usize {
    if (prompt_ids.len <= 1) return null;
    const floor = prompt_ids.len -| 16;
    var earliest_think: ?usize = null;
    var i: usize = prompt_ids.len;
    while (i > floor) {
        i -= 1;
        const tok = prompt_ids[i];
        if (im_start_id) |ims| {
            if (tok == ims) return i;
        }
        if (think_start_id) |ts| {
            if (tok == ts) earliest_think = i;
        }
    }
    if (earliest_think) |tp| {
        return tp -| 1;
    }
    return null;
}

/// Computes the bit-exact snapshot capture boundary for a turn's prompt `prompt_ids`.
///
/// - For chat-templated prompts, targets the start of the trailing generation prompt via
///   `findTrailingGenPromptPos` (right before `<|im_start|>assistant\n...`, covering both open
///   `<think>[\n]` with thinking ON, closed `<think>\n\n</think>\n\n` stubs with thinking OFF,
///   plain `<|im_start|>assistant\n` headers, and any BPE `\n` merges when the next round
///   re-renders the assistant message with `tool_calls` or stripped thinking).
/// - For raw non-chat prompts without a trailing `<|im_start|>` or `<think>`, targets
///   `prompt_ids.len - 1` (the exact prefill body end, strictly before the final logits step
///   and before any speculative decoded answer tokens).
/// - Rounds down to a multiple of `align_tokens` (`>= 1`; 2 for M=2 GDN pair parity under exact
///   prefill kernels, or `chunk_max` e.g. 512 when chunk-aligned snapshots are required).
/// - Always returns `0 < target < prompt_ids.len` when non-null (or `null` if aligned target == 0).
pub fn findExactSnapshotPos(
    prompt_ids: []const u32,
    thinking_enabled: bool,
    think_start_id: ?u32,
    think_end_id: ?u32,
    im_start_id: ?u32,
    align_tokens: usize,
) ?usize {
    _ = thinking_enabled;
    _ = think_end_id;
    if (prompt_ids.len <= 1) return null;
    const raw_cap: usize = findTrailingGenPromptPos(prompt_ids, think_start_id, im_start_id) orelse (prompt_ids.len - 1);
    const step_align: usize = @max(@as(usize, 1), align_tokens);
    const aligned: usize = (raw_cap / step_align) * step_align;
    if (aligned == 0 or aligned >= prompt_ids.len) return null;
    return aligned;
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

test "findThinkOpenerPos matches open <think> opener only and aligns pair parity" {
    const IM_START: u32 = 151644;
    const THINK: u32 = 151667;
    const END_THINK: u32 = 151668;

    // Thinking HIGH: ... <|im_start|> assistant \n <think> \n (think at even index 6)
    const p_high_even = [_]u32{ 10, 20, 30, IM_START, 77091, 198, THINK, 198 };
    try std.testing.expectEqual(@as(?usize, 6), findThinkOpenerPos(&p_high_even, THINK, END_THINK, IM_START, true));
    try std.testing.expectEqual(@as(?usize, 6), findThinkOpenerPos(&p_high_even, THINK, END_THINK, IM_START, false));

    // Thinking HIGH with <think> at odd index 7 -> align_even rounds down to 6
    const p_high_odd = [_]u32{ 10, 20, 30, 40, IM_START, 77091, 198, THINK, 198 };
    try std.testing.expectEqual(@as(?usize, 6), findThinkOpenerPos(&p_high_odd, THINK, END_THINK, IM_START, true));
    try std.testing.expectEqual(@as(?usize, 7), findThinkOpenerPos(&p_high_odd, THINK, END_THINK, IM_START, false));

    // Thinking HIGH with <think> as very last token (no trailing newline) -> still < len
    const p_high_last = [_]u32{ 10, 20, 30, IM_START, 77091, 198, THINK };
    try std.testing.expectEqual(@as(?usize, 6), findThinkOpenerPos(&p_high_last, THINK, END_THINK, IM_START, true));

    // Thinking OFF: closed empty think block <think>\n\n</think>\n\n -> returns null (exact suffix reuse handles off mode)
    const p_off = [_]u32{ 10, 20, 30, IM_START, 77091, 198, THINK, 271, END_THINK, 271 };
    try std.testing.expectEqual(@as(?usize, null), findThinkOpenerPos(&p_off, THINK, END_THINK, IM_START, true));
    try std.testing.expectEqual(@as(?usize, null), findThinkOpenerPos(&p_off, THINK, END_THINK, IM_START, false));

    // User message contains <think>, but assistant opener has no <think>: must stop at <|im_start|> -> null
    const p_user_think = [_]u32{ IM_START, 872, 198, THINK, 42, IM_START, 77091, 198 };
    try std.testing.expectEqual(@as(?usize, null), findThinkOpenerPos(&p_user_think, THINK, END_THINK, IM_START, true));
    try std.testing.expectEqual(@as(?usize, null), findThinkOpenerPos(&p_user_think, THINK, END_THINK, IM_START, false));

    // Raw prompt without <think> -> null
    const p_raw = [_]u32{ 1, 2, 3, 4, 5 };
    try std.testing.expectEqual(@as(?usize, null), findThinkOpenerPos(&p_raw, THINK, END_THINK, IM_START, true));

    // <think> at index 0 or index 1 with align_even=true -> null (never snapshot at pos 0)
    const p_short0 = [_]u32{ THINK, 198 };
    const p_short1 = [_]u32{ 10, THINK, 198 };
    try std.testing.expectEqual(@as(?usize, null), findThinkOpenerPos(&p_short0, THINK, END_THINK, IM_START, true));
    try std.testing.expectEqual(@as(?usize, null), findThinkOpenerPos(&p_short1, THINK, END_THINK, IM_START, true));
    try std.testing.expectEqual(@as(?usize, 1), findThinkOpenerPos(&p_short1, THINK, END_THINK, IM_START, false));
}

test "findExactSnapshotPos handles thinking on/off, closed think stubs, tool prompts, pair parity, and chunk alignment" {
    const IM_START: u32 = 151644;
    const THINK: u32 = 151667;
    const END_THINK: u32 = 151668;

    // Thinking HIGH with <think> as last token (Qwen4 template): stops before <|im_start|> (index 3 -> 2, index 4 -> 4)
    const p_high_odd_ims = [_]u32{ 10, 20, 30, IM_START, 77091, 198, THINK }; // len=7, im_start at 3
    try std.testing.expectEqual(@as(?usize, 2), findExactSnapshotPos(&p_high_odd_ims, true, THINK, END_THINK, IM_START, 2));
    try std.testing.expectEqual(@as(?usize, 3), findExactSnapshotPos(&p_high_odd_ims, true, THINK, END_THINK, IM_START, 1));
    const p_high_even_ims = [_]u32{ 10, 20, 30, 40, IM_START, 77091, 198, THINK }; // len=8, im_start at 4
    try std.testing.expectEqual(@as(?usize, 4), findExactSnapshotPos(&p_high_even_ims, true, THINK, END_THINK, IM_START, 2));
    try std.testing.expectEqual(@as(?usize, 4), findExactSnapshotPos(&p_high_even_ims, true, THINK, END_THINK, IM_START, 1));

    // Thinking OFF with closed empty think block <think>\n\n</think>\n\n: MUST stop before <|im_start|>,
    // NOT inside/after the closed think stub, so tool follow-ups (which re-render assistant tool_calls
    // without <think>\n\n</think>\n\n) still have LCP >= snapshot_pos!
    const p_off_stub_odd = [_]u32{ 10, 20, 30, IM_START, 77091, 198, THINK, 271, END_THINK, 271 }; // im_start at 3
    try std.testing.expectEqual(@as(?usize, 2), findExactSnapshotPos(&p_off_stub_odd, false, THINK, END_THINK, IM_START, 2));
    const p_off_stub_even = [_]u32{ 10, 20, 30, 40, IM_START, 77091, 198, THINK, 271, END_THINK, 271 }; // im_start at 4
    try std.testing.expectEqual(@as(?usize, 4), findExactSnapshotPos(&p_off_stub_even, false, THINK, END_THINK, IM_START, 2));

    // Thinking OFF with plain <|im_start|>assistant\n (no think stub): stops before <|im_start|>
    const p_off_plain = [_]u32{ 10, 20, 30, 40, IM_START, 77091, 198 }; // im_start at 4
    try std.testing.expectEqual(@as(?usize, 4), findExactSnapshotPos(&p_off_plain, false, THINK, END_THINK, IM_START, 2));

    // Raw prompt without <|im_start|> or <think>: targets prefill body end (len - 1)
    const p_raw = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110 }; // len=11 -> raw_cap=10
    try std.testing.expectEqual(@as(?usize, 10), findExactSnapshotPos(&p_raw, false, THINK, END_THINK, IM_START, 2));
    try std.testing.expectEqual(@as(?usize, 8), findExactSnapshotPos(&p_raw, false, THINK, END_THINK, IM_START, 4));

    // Leading <|im_start|> at index 0 with no prior messages -> null (never falls back past <|im_start|>)
    const p_zero_ims = [_]u32{ IM_START, 77091, 198, THINK };
    try std.testing.expectEqual(@as(?usize, null), findExactSnapshotPos(&p_zero_ims, true, THINK, END_THINK, IM_START, 2));
    try std.testing.expectEqual(@as(?usize, null), findExactSnapshotPos(&p_zero_ims, false, THINK, END_THINK, IM_START, 1));

    // Chunk-aligned mode (align_tokens = 4): snaps to last full chunk boundary <= im_start
    try std.testing.expectEqual(@as(?usize, 4), findExactSnapshotPos(&p_high_even_ims, true, THINK, END_THINK, IM_START, 4));
    try std.testing.expectEqual(@as(?usize, 4), findExactSnapshotPos(&p_off_stub_even, false, THINK, END_THINK, IM_START, 4));
    // Prompt shorter than chunk_align -> null (falls back to clean full read)
    try std.testing.expectEqual(@as(?usize, null), findExactSnapshotPos(&p_high_even_ims, true, THINK, END_THINK, IM_START, 16));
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

    // Turn 1: prefill up to think opener pos=10 (mtp_pos=9)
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
    // Chunk alignment guard: pos=24 matches align=8, does NOT match align=16
    try std.testing.expect(ring.findBestRollbackAligned(24, 30, true, 8) != null);
    try std.testing.expect(ring.findBestRollbackAligned(24, 30, true, 16) == null);
}

test "multi-turn exact cross-turn reuse matches fresh read bit-for-bit across thinking ON/OFF, speculative decode rejects, and chunk alignment" {
    const IM_START: u32 = 151644;
    const IM_END: u32 = 151645;
    const THINK: u32 = 151667;
    const END_THINK: u32 = 151668;
    const ASST: u32 = 77091;
    const USER: u32 = 872;
    const NL: u32 = 198;
    const NL2: u32 = 271;

    const FakeEng = struct {
        ring: SnapshotRing = .{},
        pos: u32 = 0,
        mtp_pos: u32 = 0,
        cur_bank: u32 = 0,
        conv_bank: u32 = 0,
        gdn_pending: bool = false,
        gdn_pending_undo: u32 = 0,
        ple_tail_toks: [2]u32 = .{ 0, 0 },
        stepped_ids: [256]u32 = @splat(0),
        stepped_len: u32 = 0,
        gdn_conv: [16]u8 = @splat(0),
        gdn_state: [32]u8 = @splat(0),
        gdn_undo: [16]u8 = @splat(0),
        ple_tail: [8]u8 = @splat(0),
        b_h: [16]u8 = @splat(0), // 2 streams * 8 bytes
        mtp_saved_h: [8]u8 = @splat(0),
        kv_tok: [256]u32 = @splat(0),
        kv_val: [256]u32 = @splat(0),
        mtp_kv_tok: [256]u32 = @splat(0),
        mtp_kv_h: [256][8]u8 = @splat(@as([8]u8, @splat(0))),
        chunk_max: usize = 16,
        align_tokens: usize = 2,

        const TurnResult = struct {
            prefix_reused: usize,
            snapshot_pos: usize,
            snapshot_saved: usize,
            snap_gdn_pending: bool,
            digest: u32,
        };

        fn reset(self: *@This()) void {
            self.pos = 0;
            self.mtp_pos = 0;
            self.cur_bank = 0;
            self.conv_bank = 0;
            self.gdn_pending = false;
            self.gdn_pending_undo = 0;
            self.ple_tail_toks = .{ 0, 0 };
            self.stepped_len = 0;
            @memset(&self.gdn_conv, 0);
            @memset(&self.gdn_state, 0);
            @memset(&self.gdn_undo, 0);
            @memset(&self.ple_tail, 0);
            @memset(&self.b_h, 0);
            @memset(&self.mtp_saved_h, 0);
            self.ring.clear();
        }

        fn mix(buf: []u8, seed: u32) void {
            var crc = std.hash.Crc32.init();
            crc.update(buf);
            crc.update(std.mem.asBytes(&seed));
            const h = crc.final();
            for (buf, 0..) |*b, idx| {
                const shift: u5 = @intCast((idx % 4) * 8);
                b.* ^= @as(u8, @truncate(h >> shift)) ^ @as(u8, @truncate(seed));
            }
        }

        fn flushPending(self: *@This()) void {
            if (self.gdn_pending or self.gdn_pending_undo > 0) {
                for (&self.gdn_state, 0..) |*b, idx| {
                    b.* ^= self.gdn_undo[idx % self.gdn_undo.len];
                }
                self.gdn_pending = false;
                self.gdn_pending_undo = 0;
            }
        }

        // Token-pair step with distinct single-token (predicted0) vs pair-second-token (predicted1)
        // GDN recurrence semantics (matching gdn_recur_pair.glsl), AND distinct MoE kernel salt
        // between prefill (`commit_both == true`, moe_ptq_*_mb_exact) and decode/tail
        // (`commit_both == false`, PR 60 fast moe_ptq_*_m2). Proves Turn 2 stays bit-exact even
        // though decode uses unmodified PR 60 M2 kernels.
        fn stepPair(self: *@This(), tok0: u32, tok1: u32, accept: bool, commit_both: bool) void {
            self.flushPending();
            const kernel_salt: u32 = if (commit_both) 0 else 0x2D4E_6F81;
            const tok0_seed: u32 = tok0 *% 131 +% self.pos *% 7 +% 1 +% kernel_salt;
            mix(&self.gdn_conv, tok0);
            mix(&self.gdn_state, tok0_seed);
            mix(&self.ple_tail, tok0);
            self.ple_tail_toks = .{ self.ple_tail_toks[1], tok0 };
            self.kv_tok[self.pos] = tok0;
            self.kv_val[self.pos] = std.mem.readInt(u32, self.gdn_state[0..4], .little);
            @memcpy(self.b_h[0..8], self.gdn_state[0..8]);
            self.stepped_ids[self.pos] = tok0;
            self.pos += 1;
            self.stepped_len = self.pos;
            if (accept) {
                self.cur_bank ^= 1;
                self.conv_bank = self.cur_bank;
                mix(&self.gdn_conv, tok1);
                // Paired token 1 uses fused predicted1 (depends on tok0 + tok1), distinct from solo tok0!
                // Like GPU gdn_recur_m2.comp, gdn_undo is write-only scratch derived from current state + tok1.
                const pair1_seed: u32 = tok1 *% 37 +% tok0 *% 19 +% self.pos *% 11 +% 0x5A +% kernel_salt;
                @memcpy(&self.gdn_undo, self.gdn_state[0..16]);
                mix(&self.gdn_undo, pair1_seed);
                self.gdn_pending = true;
                self.gdn_pending_undo = 1;
                if (commit_both) self.flushPending();
                mix(&self.ple_tail, tok1);
                self.ple_tail_toks = .{ self.ple_tail_toks[1], tok1 };
                self.kv_tok[self.pos] = tok1;
                var st_eff = self.gdn_state;
                if (self.gdn_pending) {
                    for (&st_eff, 0..) |*b, idx| b.* ^= self.gdn_undo[idx % self.gdn_undo.len];
                }
                self.kv_val[self.pos] = std.mem.readInt(u32, st_eff[4..8], .little);
                @memcpy(self.b_h[8..16], st_eff[8..16]);
                self.stepped_ids[self.pos] = tok1;
                self.pos += 1;
                self.stepped_len = self.pos;
            }
        }

        fn mtpAbsorb(self: *@This(), stream_idx: u32, next_tok: u32) void {
            const off: usize = @as(usize, stream_idx) * 8;
            @memcpy(&self.mtp_kv_h[self.mtp_pos], self.b_h[off..][0..8]);
            self.mtp_kv_tok[self.mtp_pos] = next_tok;
            self.mtp_pos += 1;
        }

        fn mtpSave(self: *@This(), stream_idx: u32) void {
            const off: usize = @as(usize, stream_idx) * 8;
            @memcpy(&self.mtp_saved_h, self.b_h[off..][0..8]);
        }

        fn mtpAbsorbSaved(self: *@This(), next_tok: u32) void {
            @memcpy(&self.mtp_kv_h[self.mtp_pos], &self.mtp_saved_h);
            self.mtp_kv_tok[self.mtp_pos] = next_tok;
            self.mtp_pos += 1;
        }

        fn prefillChunk(self: *@This(), toks: []const u32, mtp_next: ?u32) void {
            self.flushPending();
            var i: usize = 0;
            while (i < toks.len) : (i += 2) {
                self.stepPair(toks[i], toks[i + 1], true, true);
                self.mtpAbsorb(0, toks[i + 1]);
                if (i + 2 < toks.len) {
                    self.mtpAbsorb(1, toks[i + 2]);
                } else if (mtp_next) |mn| {
                    self.mtpAbsorb(1, mn);
                }
            }
        }

        fn prefillSeg(self: *@This(), ids: []const u32, seg_start: usize, seg_end: usize, want_logits: bool, hold_last_mtp: bool) u32 {
            var ck_i: usize = seg_start;
            var last_stream: u32 = 0;
            if (self.chunk_max > 0 and seg_end > seg_start) {
                const n_new = seg_end - seg_start;
                const body = if (want_logits) 2 * ((n_new - 1) / 2) else 2 * (n_new / 2);
                const body_end = seg_start + body;
                while (ck_i < body_end) {
                    const n = @min(self.chunk_max, body_end - ck_i);
                    const mn: ?u32 = if (hold_last_mtp and ck_i + n == seg_end) null else ids[ck_i + n];
                    self.prefillChunk(ids[ck_i .. ck_i + n], mn);
                    ck_i += n;
                }
                if (body > 0 and ck_i == seg_end) last_stream = 1;
            }
            var i: usize = ck_i;
            while (i < seg_end) {
                if (i + 1 < seg_end) {
                    const is_last = (i + 2 == seg_end);
                    self.stepPair(ids[i], ids[i + 1], true, false);
                    self.mtpAbsorb(0, ids[i + 1]);
                    if (is_last) {
                        last_stream = 1;
                    } else {
                        self.mtpAbsorb(1, ids[i + 2]);
                    }
                    i += 2;
                } else {
                    self.stepPair(ids[i], ids[i], false, false);
                    last_stream = 0;
                    i += 1;
                }
            }
            return last_stream;
        }

        // Simulate speculative decode with alternating reject (1 tok) and accept (2 tok) steps,
        // matching real MTP decode where GDN pair boundaries diverge from fresh prefill.
        fn decodeGen(self: *@This(), gen: []const u32, first_stream: u32) void {
            if (gen.len == 0) {
                self.mtpSave(first_stream);
                return;
            }
            self.mtpAbsorb(first_stream, gen[0]);
            var i: usize = 0;
            var step_n: usize = 0;
            var last_s: u32 = 0;
            while (i < gen.len) : (step_n += 1) {
                const do_accept = (step_n % 2 == 1) and (i + 1 < gen.len);
                if (do_accept) {
                    self.stepPair(gen[i], gen[i + 1], true, false);
                    self.mtpAbsorb(0, gen[i + 1]);
                    if (i + 2 < gen.len) self.mtpAbsorb(1, gen[i + 2]);
                    last_s = 1;
                    i += 2;
                } else {
                    self.stepPair(gen[i], gen[i], false, false);
                    if (i + 1 < gen.len) self.mtpAbsorb(0, gen[i + 1]);
                    last_s = 0;
                    i += 1;
                }
            }
            self.mtpSave(last_s);
        }

        fn digest(self: *const @This()) u32 {
            var st = self.gdn_state;
            if (self.gdn_pending or self.gdn_pending_undo > 0) {
                for (&st, 0..) |*b, idx| b.* ^= self.gdn_undo[idx % self.gdn_undo.len];
            }
            var crc = std.hash.Crc32.init();
            crc.update(&st);
            crc.update(&self.gdn_conv);
            crc.update(&self.ple_tail);
            crc.update(&self.b_h);
            const hdr = [_]u32{ self.pos, self.mtp_pos, self.ple_tail_toks[0], self.ple_tail_toks[1] };
            crc.update(std.mem.asBytes(&hdr));
            crc.update(std.mem.sliceAsBytes(self.kv_tok[0..self.pos]));
            crc.update(std.mem.sliceAsBytes(self.kv_val[0..self.pos]));
            crc.update(std.mem.sliceAsBytes(self.mtp_kv_tok[0..self.mtp_pos]));
            for (0..self.mtp_pos) |mp| crc.update(&self.mtp_kv_h[mp]);
            return crc.final();
        }

        fn runTurn(
            self: *@This(),
            a: std.mem.Allocator,
            ids: []const u32,
            gen: []const u32,
            thinking_enabled: bool,
            cross_turn: bool,
            disable_reuse: bool,
        ) !TurnResult {
            var prefill_start: usize = 0;
            var snapshot_pos: usize = 0;
            var snapshot_saved: usize = 0;
            var snap_gdn_pending = false;
            const prev_len: usize = self.stepped_len;

            if (!disable_reuse and cross_turn) {
                const lcp = longestCommonPrefix(ids, self.stepped_ids[0..@min(@as(usize, self.stepped_len), @as(usize, self.pos))]);
                if (self.ring.findBestRollbackAligned(lcp, ids.len, true, self.align_tokens)) |sidx| {
                    const smeta = self.ring.slots[sidx].meta;
                    const pend = smeta.gdn_pending or smeta.gdn_pending_undo > 0;
                    const meta = if (pend)
                        try self.ring.restore(sidx, &.{ &self.gdn_conv, &self.gdn_state, &self.gdn_undo, &self.ple_tail, &self.b_h, &self.mtp_saved_h })
                    else
                        try self.ring.restore(sidx, &.{ &self.gdn_conv, &self.gdn_state, &self.ple_tail, &self.b_h, &self.mtp_saved_h });
                    self.pos = meta.pos;
                    self.stepped_len = meta.pos;
                    self.mtp_pos = meta.mtp_pos;
                    self.cur_bank = meta.cur_bank;
                    self.conv_bank = meta.conv_bank;
                    self.gdn_pending = meta.gdn_pending;
                    self.gdn_pending_undo = meta.gdn_pending_undo;
                    self.ple_tail_toks = meta.ple_tail_toks;
                    prefill_start = meta.pos;
                    snapshot_pos = meta.pos;
                    self.mtpAbsorbSaved(ids[prefill_start]);
                } else {
                    self.reset();
                }
            } else if (!disable_reuse and prev_len > 0 and ids.len > prev_len and self.pos == prev_len and
                std.mem.eql(u32, ids[0..prev_len], self.stepped_ids[0..prev_len]) and self.mtp_pos + 1 == prev_len)
            {
                prefill_start = prev_len;
                self.mtpAbsorbSaved(ids[prefill_start]);
            } else {
                self.reset();
            }

            const snap_target: usize = blk: {
                if (!disable_reuse and cross_turn) {
                    if (findExactSnapshotPos(ids, thinking_enabled, THINK, END_THINK, IM_START, self.align_tokens)) |st| {
                        if (st > prefill_start) break :blk st;
                    }
                }
                break :blk 0;
            };

            var last_stream: u32 = 0;
            if (snap_target > 0) {
                const s1 = self.prefillSeg(ids, prefill_start, snap_target, false, true);
                const pend = self.gdn_pending or self.gdn_pending_undo > 0;
                snap_gdn_pending = pend;
                const mh = self.b_h[@as(usize, s1) * 8 ..][0..8];
                const meta: SnapshotMeta = .{
                    .pos = self.pos,
                    .mtp_pos = self.mtp_pos,
                    .cur_bank = self.cur_bank,
                    .conv_bank = self.conv_bank,
                    .gdn_pending = self.gdn_pending,
                    .gdn_pending_undo = self.gdn_pending_undo,
                    .ple_tail_toks = self.ple_tail_toks,
                    .has_mtp = true,
                };
                if (pend) {
                    _ = try self.ring.capture(a, meta, &.{ &self.gdn_conv, &self.gdn_state, &self.gdn_undo, &self.ple_tail, &self.b_h, mh });
                } else {
                    _ = try self.ring.capture(a, meta, &.{ &self.gdn_conv, &self.gdn_state, &self.ple_tail, &self.b_h, mh });
                }
                snapshot_saved = self.pos;
                self.mtpAbsorb(s1, ids[snap_target]);
                last_stream = self.prefillSeg(ids, snap_target, ids.len, true, false);
            } else {
                last_stream = self.prefillSeg(ids, prefill_start, ids.len, true, false);
            }

            const d = self.digest();
            self.decodeGen(gen, last_stream);
            return .{
                .prefix_reused = prefill_start,
                .snapshot_pos = snapshot_pos,
                .snapshot_saved = snapshot_saved,
                .snap_gdn_pending = snap_gdn_pending,
                .digest = d,
            };
        }
    };

    const a = std.testing.allocator;

    // 1) Effort high (thinking ON), 3 turns, both EVEN and ODD prefix lengths before `<think>`:
    for ([_]usize{ 12, 13 }) |prefix_len| {
        var t1_buf: [64]u32 = undefined;
        var t2_buf: [128]u32 = undefined;
        var t3_buf: [192]u32 = undefined;

        var n1: usize = 0;
        for (0..prefix_len - 3) |k| {
            t1_buf[n1] = @intCast(100 + k);
            n1 += 1;
        }
        for ([_]u32{ IM_START, ASST, NL, THINK, NL }) |tok| {
            t1_buf[n1] = tok;
            n1 += 1;
        }
        const t1_ids = t1_buf[0..n1];
        const t1_gen = [_]u32{ 500, 501, 502, END_THINK, NL, 600, 601, 602 };

        @memcpy(t2_buf[0..prefix_len], t1_buf[0..prefix_len]);
        var n2: usize = prefix_len;
        for ([_]u32{ 600, 601, 602, IM_END, NL, IM_START, USER, NL, 700, 701, IM_END, NL, IM_START, ASST, NL, THINK, NL }) |tok| {
            t2_buf[n2] = tok;
            n2 += 1;
        }
        const t2_ids = t2_buf[0..n2];
        const t2_gen = [_]u32{ 510, 511, END_THINK, NL, 800, 801 };

        const t2_prefix_len = n2 - 2;
        @memcpy(t3_buf[0..t2_prefix_len], t2_buf[0..t2_prefix_len]);
        var n3: usize = t2_prefix_len;
        for ([_]u32{ 800, 801, IM_END, NL, IM_START, USER, NL, 900, 901, IM_END, NL, IM_START, ASST, NL, THINK, NL }) |tok| {
            t3_buf[n3] = tok;
            n3 += 1;
        }
        const t3_ids = t3_buf[0..n3];

        var ref: FakeEng = .{};
        defer ref.ring.deinit(a);
        const ref_t2 = try ref.runTurn(a, t2_ids, &.{}, true, false, true);
        const ref_t3 = try ref.runTurn(a, t3_ids, &.{}, true, false, true);

        var eng: FakeEng = .{};
        defer eng.ring.deinit(a);
        const expected_s1 = (prefix_len - 3) & ~@as(usize, 1);
        const r1 = try eng.runTurn(a, t1_ids, &t1_gen, true, true, false);
        try std.testing.expectEqual(@as(usize, 0), r1.prefix_reused);
        try std.testing.expectEqual(expected_s1, r1.snapshot_saved);
        try std.testing.expect(!r1.snap_gdn_pending); // Phase 1 ended cleanly on prefillChunk (no stepPair peel-off!)

        const r2 = try eng.runTurn(a, t2_ids, &t2_gen, true, true, false);
        try std.testing.expect(r2.prefix_reused > 0);
        try std.testing.expectEqual(expected_s1, r2.prefix_reused);
        try std.testing.expectEqual(r2.prefix_reused, r2.snapshot_pos);
        try std.testing.expect(r2.snapshot_saved > r2.snapshot_pos);
        try std.testing.expect(!r2.snap_gdn_pending);
        try std.testing.expectEqual(ref_t2.digest, r2.digest);

        const r3 = try eng.runTurn(a, t3_ids, &.{}, true, true, false);
        try std.testing.expect(r3.prefix_reused > r2.prefix_reused);
        try std.testing.expectEqual(r3.prefix_reused, r3.snapshot_pos);
        try std.testing.expectEqual(@as(u32, MAX_SNAPSHOTS), eng.ring.count());
        try std.testing.expectEqual(ref_t3.digest, r3.digest);

        // Switching thinking ON (Turn 1) -> thinking OFF (Turn 2) rolls back to Turn 1's snapshot
        // and captures Turn 2's clean pre-generation-prompt snapshot, staying 100% bit-exact.
        var sw: FakeEng = .{};
        defer sw.ring.deinit(a);
        _ = try sw.runTurn(a, t1_ids, &t1_gen, true, true, false);
        var t2_off_buf: [128]u32 = undefined;
        @memcpy(t2_off_buf[0..t2_prefix_len], t2_buf[0..t2_prefix_len]);
        var n2_off: usize = t2_prefix_len;
        for ([_]u32{ THINK, NL2, END_THINK, NL2 }) |tok| {
            t2_off_buf[n2_off] = tok;
            n2_off += 1;
        }
        const sw_r2 = try sw.runTurn(a, t2_off_buf[0..n2_off], &.{ 810, 811 }, false, true, false);
        const ref_sw = try ref.runTurn(a, t2_off_buf[0..n2_off], &.{}, false, false, true);
        try std.testing.expectEqual(expected_s1, sw_r2.prefix_reused);
        try std.testing.expectEqual(sw_r2.prefix_reused, sw_r2.snapshot_pos);
        try std.testing.expect(sw_r2.snapshot_saved > sw_r2.snapshot_pos);
        try std.testing.expectEqual(ref_sw.digest, sw_r2.digest);
    }

    // 2) Thinking OFF with speculative decode rejects:
    //    - Naive suffix reuse (cross_turn=false) reuses decoded tokens and DIVERGES from fresh read!
    //    - Exact snapshot reuse (cross_turn=true) rolls back to the pre-<|im_start|> snapshot and
    //      re-reads the generation prompt + decoded answer tokens, matching fresh read BIT-EXACTLY!
    {
        const t1_odd = [_]u32{ 10, 20, 30, 40, 50, 60, IM_START, ASST, NL, THINK, NL2, END_THINK, NL2 }; // len=13, im_start at 6
        const a1_off = [_]u32{ 600, 601, 602, 603 };
        const t2_off = t1_odd ++ a1_off ++ [_]u32{ IM_END, NL, IM_START, USER, NL, 700, 701, IM_END, NL, IM_START, ASST, NL, THINK, NL2, END_THINK, NL2 };
        const a2_off = [_]u32{ 800, 801, 802 };
        const t3_off = t2_off ++ a2_off ++ [_]u32{ IM_END, NL, IM_START, USER, NL, 900, 901, IM_END, NL, IM_START, ASST, NL, THINK, NL2, END_THINK, NL2 };

        var ref: FakeEng = .{};
        defer ref.ring.deinit(a);
        const ref_t2 = try ref.runTurn(a, &t2_off, &.{}, false, false, true);
        const ref_t3 = try ref.runTurn(a, &t3_off, &.{}, false, false, true);

        // Demonstrate that reusing decoded tokens (cross_turn=false) diverges from fresh read:
        var legacy: FakeEng = .{};
        defer legacy.ring.deinit(a);
        _ = try legacy.runTurn(a, &t1_odd, &a1_off, false, false, false);
        const leg_t2 = try legacy.runTurn(a, &t2_off, &a2_off, false, false, false);
        try std.testing.expectEqual(t1_odd.len + a1_off.len, leg_t2.prefix_reused);
        try std.testing.expect(leg_t2.digest != ref_t2.digest);

        // Exact cross_turn=true rolls back to pre-<|im_start|> even snapshot (6 on T1, 26 on T2) and matches 100%!
        var eng: FakeEng = .{};
        defer eng.ring.deinit(a);
        const r1 = try eng.runTurn(a, &t1_odd, &a1_off, false, true, false);
        try std.testing.expectEqual(@as(usize, 0), r1.prefix_reused);
        try std.testing.expectEqual(@as(usize, 6), r1.snapshot_saved);
        try std.testing.expect(!r1.snap_gdn_pending);

        const r2 = try eng.runTurn(a, &t2_off, &a2_off, false, true, false);
        try std.testing.expectEqual(@as(usize, 6), r2.prefix_reused);
        try std.testing.expectEqual(@as(usize, 6), r2.snapshot_pos);
        try std.testing.expectEqual((t2_off.len - 7) & ~@as(usize, 1), r2.snapshot_saved);
        try std.testing.expectEqual(ref_t2.digest, r2.digest);

        const r3 = try eng.runTurn(a, &t3_off, &.{}, false, true, false);
        try std.testing.expectEqual(r2.snapshot_saved, r3.prefix_reused);
        try std.testing.expectEqual(r3.prefix_reused, r3.snapshot_pos);
        try std.testing.expectEqual(ref_t3.digest, r3.digest);
    }

    // 4) 3-round tool conversation (Round 0 -> web_search -> fetch_page -> final answer),
    //    covering thinking ON, thinking OFF with closed <think>\n\n</think>\n\n stub,
    //    thinking OFF with plain <|im_start|>assistant\n, AND BPE newline merge (NL -> NL2).
    //    Structured tool_calls omit thinking and any closed empty think stub on re-render.
    {
        const TOOL_CALL: u32 = 151657;
        const TOOL_CALL_END: u32 = 151658;
        const TOOL_RESP: u32 = 151665;
        const TOOL_RESP_END: u32 = 151666;

        const GenMode = enum { think_on, think_off_stub, think_off_plain, think_on_bpe_nl2 };
        for ([_]GenMode{ .think_on, .think_off_stub, .think_off_plain, .think_on_bpe_nl2 }) |gm| {
            const is_think = (gm == .think_on or gm == .think_on_bpe_nl2);
            const gen_tail: []const u32 = switch (gm) {
                .think_on, .think_on_bpe_nl2 => &.{ IM_START, ASST, NL, THINK, NL },
                .think_off_stub => &.{ IM_START, ASST, NL, THINK, NL2, END_THINK, NL2 },
                .think_off_plain => &.{ IM_START, ASST, NL },
            };
            const asst_sep: u32 = if (gm == .think_on_bpe_nl2) NL2 else NL;

            for ([_]usize{ 14, 15 }) |sys_user_len| {
                var r0_buf: [64]u32 = undefined;
                var r1_buf: [128]u32 = undefined;
                var r2_buf: [192]u32 = undefined;

                // Round 0: system + user + generation prompt
                var n0: usize = 0;
                r0_buf[n0] = IM_START;
                n0 += 1;
                for (1..sys_user_len - 2) |k| {
                    r0_buf[n0] = @intCast(300 + k);
                    n0 += 1;
                }
                r0_buf[n0] = IM_END;
                n0 += 1;
                r0_buf[n0] = NL;
                n0 += 1;
                const r0_base_len = n0; // exact start of Round 0's trailing <|im_start|>
                @memcpy(r0_buf[n0..][0..gen_tail.len], gen_tail);
                n0 += gen_tail.len;
                const r0_ids = r0_buf[0..n0];
                // Model generates thinking (if ON) + raw tool call text (different tokens from re-rendered JSON tool_calls)
                const r0_gen = [_]u32{ 501, 502, END_THINK, NL, 901, 902, 903 };

                // Round 1 (tool follow-up 1): Round 0 base + re-rendered assistant(tool_calls) + tool_response + gen_tail
                @memcpy(r1_buf[0..r0_base_len], r0_buf[0..r0_base_len]);
                var n1: usize = r0_base_len;
                for ([_]u32{ IM_START, ASST, asst_sep, TOOL_CALL, 1101, 1102, TOOL_CALL_END, IM_END, NL, IM_START, USER, NL, TOOL_RESP, 1201, 1202, 1203, 1204, TOOL_RESP_END, IM_END, NL }) |tok| {
                    r1_buf[n1] = tok;
                    n1 += 1;
                }
                const r1_base_len = n1; // exact start of Round 1's trailing <|im_start|>
                @memcpy(r1_buf[n1..][0..gen_tail.len], gen_tail);
                n1 += gen_tail.len;
                const r1_ids = r1_buf[0..n1];
                const r1_gen = [_]u32{ 511, 512, 513, END_THINK, NL, 911, 912 };

                // Round 2 (tool follow-up 2 / final answer): append-only extension of Round 1
                @memcpy(r2_buf[0..r1_base_len], r1_buf[0..r1_base_len]);
                var n2: usize = r1_base_len;
                for ([_]u32{ IM_START, ASST, asst_sep, TOOL_CALL, 1301, 1302, 1303, TOOL_CALL_END, IM_END, NL, IM_START, USER, NL, TOOL_RESP, 1401, 1402, 1403, 1404, 1405, TOOL_RESP_END, IM_END, NL }) |tok| {
                    r2_buf[n2] = tok;
                    n2 += 1;
                }
                @memcpy(r2_buf[n2..][0..gen_tail.len], gen_tail);
                n2 += gen_tail.len;
                const r2_ids = r2_buf[0..n2];

                var ref: FakeEng = .{};
                defer ref.ring.deinit(a);
                const ref_r1 = try ref.runTurn(a, r1_ids, &.{}, is_think, false, true);
                const ref_r2 = try ref.runTurn(a, r2_ids, &.{}, is_think, false, true);

                var eng: FakeEng = .{};
                defer eng.ring.deinit(a);
                const t0 = try eng.runTurn(a, r0_ids, &r0_gen, is_think, true, false);
                try std.testing.expectEqual(@as(usize, 0), t0.prefix_reused);
                try std.testing.expectEqual(r0_base_len & ~@as(usize, 1), t0.snapshot_saved);
                try std.testing.expect(!t0.snap_gdn_pending);

                const t1 = try eng.runTurn(a, r1_ids, &r1_gen, is_think, true, false);
                try std.testing.expectEqual(t0.snapshot_saved, t1.prefix_reused);
                try std.testing.expectEqual(t1.prefix_reused, t1.snapshot_pos);
                try std.testing.expectEqual(r1_base_len & ~@as(usize, 1), t1.snapshot_saved);
                try std.testing.expect(!t1.snap_gdn_pending);
                try std.testing.expectEqual(ref_r1.digest, t1.digest);

                const t2 = try eng.runTurn(a, r2_ids, &.{}, is_think, true, false);
                try std.testing.expectEqual(t1.snapshot_saved, t2.prefix_reused);
                try std.testing.expectEqual(t2.prefix_reused, t2.snapshot_pos);
                try std.testing.expectEqual(@as(u32, MAX_SNAPSHOTS), eng.ring.count());
                try std.testing.expectEqual(ref_r2.digest, t2.digest);
            }
        }
    }

    // 3) Chunk-aligned mode (align_tokens = chunk_max = 16): snaps at multiples of 16 and stays bit-exact.
    {
        var t1_buf: [48]u32 = undefined;
        for (0..38) |k| t1_buf[k] = @intCast(200 + k);
        t1_buf[38] = IM_START;
        t1_buf[39] = ASST;
        t1_buf[40] = NL;
        t1_buf[41] = THINK; // len=42 -> snap at 32 (multiple of 16)
        const t1_ids = t1_buf[0..42];
        const t1_gen = [_]u32{ 500, END_THINK, NL, 600, 601 };

        var t2_buf: [80]u32 = undefined;
        @memcpy(t2_buf[0..41], t1_buf[0..41]);
        var n2: usize = 41;
        for ([_]u32{ 600, 601, IM_END, NL, IM_START, USER, NL, 700, 701, IM_END, NL, IM_START, ASST, NL, THINK }) |tok| {
            t2_buf[n2] = tok;
            n2 += 1;
        }
        const t2_ids = t2_buf[0..n2]; // len=56 -> snap at 48 (multiple of 16)

        var ref: FakeEng = .{ .chunk_max = 16, .align_tokens = 16 };
        defer ref.ring.deinit(a);
        const ref_t2 = try ref.runTurn(a, t2_ids, &.{}, true, false, true);

        var eng: FakeEng = .{ .chunk_max = 16, .align_tokens = 16 };
        defer eng.ring.deinit(a);
        const r1 = try eng.runTurn(a, t1_ids, &t1_gen, true, true, false);
        try std.testing.expectEqual(@as(usize, 32), r1.snapshot_saved);

        const r2 = try eng.runTurn(a, t2_ids, &.{}, true, true, false);
        try std.testing.expectEqual(@as(usize, 32), r2.prefix_reused);
        try std.testing.expectEqual(@as(usize, 32), r2.snapshot_pos);
        try std.testing.expectEqual(@as(usize, 48), r2.snapshot_saved);
        try std.testing.expectEqual(ref_t2.digest, r2.digest);
    }
}

test "SnapDiskHeader round-trip and orderedValid" {
    const a = std.testing.allocator;
    var ring: SnapshotRing = .{};
    defer ring.deinit(a);

    const b1 = [_]u8{ 1, 2, 3, 4 };
    const b2 = [_]u8{ 5, 6, 7, 8 };
    try std.testing.expectEqual(@as(usize, 0), ring.allocatedBytes());
    _ = try ring.capture(a, .{ .pos = 12, .mtp_pos = 11, .cur_bank = 1, .conv_bank = 1, .gdn_pending = true, .gdn_pending_undo = 1, .ple_tail_toks = .{ 9, 10 }, .has_mtp = true }, &.{&b1});
    try std.testing.expectEqual(@as(usize, 4), ring.allocatedBytes());
    _ = try ring.capture(a, .{ .pos = 28, .mtp_pos = 27, .has_mtp = true }, &.{&b2});
    try std.testing.expectEqual(@as(usize, 8), ring.allocatedBytes());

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
