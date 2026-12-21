const std = @import("std");

/// Balance active experts across `n_batches` overlap batches by pair count (`counts[e]`)
/// using deterministic Longest-Processing-Time-first (LPT) greedy assignment.
///
/// Reorders `order[0..n_u]` in place so each batch `bi` occupies the contiguous slice
/// `order[batch_bounds[bi] .. batch_bounds[bi + 1]]`. Calling this BEFORE computing `exp_off`
/// and `PAIRS[]` guarantees every batch's `PAIRS` slice stays contiguous (required by
/// pair-indexed `ts_rot_mid`) while keeping every `(tok_idx, out_row)` bit-identical.
pub fn balanceExpertBatches(
    order: []u32,
    counts: *const [256]u16,
    n_batches: usize,
    batch_bounds: []usize,
) void {
    std.debug.assert(n_batches >= 1 and n_batches <= 16);
    std.debug.assert(batch_bounds.len >= n_batches + 1);
    const n_u = order.len;
    if (n_u == 0) {
        for (0..n_batches + 1) |i| batch_bounds[i] = 0;
        return;
    }

    var sorted: [256]u32 = undefined;
    std.debug.assert(n_u <= 256);
    @memcpy(sorted[0..n_u], order);

    // Insertion sort by counts[e] descending (stable on equal counts -> deterministic).
    var i: usize = 1;
    while (i < n_u) : (i += 1) {
        const key = sorted[i];
        const key_c = counts[key];
        var j: usize = i;
        while (j > 0 and counts[sorted[j - 1]] < key_c) : (j -= 1) {
            sorted[j] = sorted[j - 1];
        }
        sorted[j] = key;
    }

    var batch_load: [16]u32 = @splat(0);
    var batch_cnt: [16]usize = @splat(0);
    var assign: [256]u8 = undefined;

    for (0..n_u) |idx| {
        const e = sorted[idx];
        var best_b: usize = 0;
        var best_load: u32 = batch_load[0];
        var best_cnt: usize = batch_cnt[0];
        for (1..n_batches) |b| {
            if (batch_load[b] < best_load or (batch_load[b] == best_load and batch_cnt[b] < best_cnt)) {
                best_b = b;
                best_load = batch_load[b];
                best_cnt = batch_cnt[b];
            }
        }
        assign[idx] = @intCast(best_b);
        batch_load[best_b] += counts[e];
        batch_cnt[best_b] += 1;
    }

    batch_bounds[0] = 0;
    var cursor: [16]usize = @splat(0);
    for (0..n_batches) |b| {
        cursor[b] = batch_bounds[b];
        batch_bounds[b + 1] = batch_bounds[b] + batch_cnt[b];
    }
    for (0..n_u) |idx| {
        const b = assign[idx];
        order[cursor[b]] = sorted[idx];
        cursor[b] += 1;
    }
}

pub const TileCounts = struct {
    n4: u32 = 0,
    n8: u32 = 0,
    n16: u32 = 0,
    n64: u32 = 0,

    pub fn total(self: TileCounts) u32 {
        return self.n4 + self.n8 + self.n16 + self.n64;
    }
};

pub const TierKind = enum { none, t1, t2 };

pub const MoeTileMode = struct {
    bm8: TierKind = .none,
    bm16: TierKind = .none,
    bm64: TierKind = .none,

    pub fn parse(t1_env: ?[]const u8, t2_env: ?[]const u8) MoeTileMode {
        var m: MoeTileMode = .{};
        if (t1_env) |s| {
            if (std.mem.eql(u8, s, "8")) {
                m.bm8 = .t1;
            } else if (std.mem.eql(u8, s, "16")) {
                m.bm16 = .t1;
            } else if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "auto")) {
                m.bm8 = .t1;
                m.bm16 = .t1;
            }
        }
        if (t2_env) |s| {
            if (std.mem.eql(u8, s, "8")) {
                m.bm8 = .t2;
            } else if (std.mem.eql(u8, s, "16")) {
                m.bm16 = .t2;
            } else if (std.mem.eql(u8, s, "64")) {
                m.bm64 = .t2;
            } else if (std.mem.eql(u8, s, "16_64") or std.mem.eql(u8, s, "64_16")) {
                m.bm16 = .t2;
                m.bm64 = .t2;
            } else if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "auto")) {
                m.bm8 = .t2;
                m.bm16 = .t2;
                m.bm64 = .t2;
            }
        }
        return m;
    }
};

/// Build tiered expert tiles packed contiguously into `tiles_u32` (4 u32s per tile):
///   [0 .. n4)                       : BM <= 4 tiles (for existing moe_ptq_*_mb, tile_off = 0)
///   [n4 .. n4 + n8)                 : full BM == 8 tiles
///   [n4 + n8 .. n4 + n8 + n16)      : full BM == 16 tiles
///   [n4 + n8 + n16 .. total)        : full BM == 64 tiles
///
/// Peeling exact full multiples of 64/16/8 keeps `rem % 4` invariant for every expert, so trailing
/// singletons (`cnt == 1`) always stay on the BM <= 4 plane-by-plane path (0 ULP vs baseline on 2-plane).
pub fn buildTieredTiles(
    experts: []const u32,
    k2s: []const i32,
    exp_off: *const [256]u32,
    counts: *const [256]u16,
    use_64: bool,
    use_16: bool,
    use_8: bool,
    tiles_u32: []u32,
) !TileCounts {
    var tc: TileCounts = .{};
    for (experts) |e| {
        if (k2s[e] < 0) return error.ExpertNotResident;
        var rem: u32 = counts[e];
        if (use_64) {
            tc.n64 += rem / 64;
            rem %= 64;
        }
        if (use_16) {
            tc.n16 += rem / 16;
            rem %= 16;
        }
        if (use_8) {
            tc.n8 += rem / 8;
            rem %= 8;
        }
        tc.n4 += (rem + 3) / 4;
    }

    var o4: u32 = 0;
    var o8: u32 = tc.n4;
    var o16: u32 = tc.n4 + tc.n8;
    var o64: u32 = tc.n4 + tc.n8 + tc.n16;

    for (experts) |e| {
        const sl: u32 = @intCast(k2s[e]);
        var pos_e: u32 = exp_off[e];
        var rem: u32 = counts[e];
        while (use_64 and rem >= 64) {
            tiles_u32[o64 * 4 + 0] = sl;
            tiles_u32[o64 * 4 + 1] = pos_e;
            tiles_u32[o64 * 4 + 2] = 64;
            tiles_u32[o64 * 4 + 3] = 0;
            o64 += 1;
            pos_e += 64;
            rem -= 64;
        }
        while (use_16 and rem >= 16) {
            tiles_u32[o16 * 4 + 0] = sl;
            tiles_u32[o16 * 4 + 1] = pos_e;
            tiles_u32[o16 * 4 + 2] = 16;
            tiles_u32[o16 * 4 + 3] = 0;
            o16 += 1;
            pos_e += 16;
            rem -= 16;
        }
        while (use_8 and rem >= 8) {
            tiles_u32[o8 * 4 + 0] = sl;
            tiles_u32[o8 * 4 + 1] = pos_e;
            tiles_u32[o8 * 4 + 2] = 8;
            tiles_u32[o8 * 4 + 3] = 0;
            o8 += 1;
            pos_e += 8;
            rem -= 8;
        }
        while (rem > 0) {
            const cnt: u32 = @min(rem, 4);
            tiles_u32[o4 * 4 + 0] = sl;
            tiles_u32[o4 * 4 + 1] = pos_e;
            tiles_u32[o4 * 4 + 2] = cnt;
            tiles_u32[o4 * 4 + 3] = 0;
            o4 += 1;
            pos_e += cnt;
            rem -= cnt;
        }
    }
    return tc;
}

test "balanceExpertBatches preserves exact expert set and reduces max batch skew" {
    // Realistic 512-token MoE chunk histogram (~130 experts: ~19 hot 64+, ~38 mid 16-63, ~73 cold 1-15),
    // initially ordered hot-first (worst-case first-occurrence skew where Batch 0 gets all hot experts).
    var counts: [256]u16 = @splat(0);
    var order: [130]u32 = undefined;
    var orig_seen: [256]bool = @splat(false);
    var total_pairs: u32 = 0;
    for (0..130) |i| {
        const e: u32 = @intCast((i * 7 + 3) % 256);
        order[i] = e;
        orig_seen[e] = true;
        const c: u16 = if (i < 19)
            @intCast(110 - i * 2) // 74..110 (hot 64+)
        else if (i < 57)
            @intCast(56 - (i - 19)) // 19..56 (mid 16-63)
        else
            @intCast(1 + ((i - 57) % 15)); // 1..15 (cold)
        counts[e] = c;
        total_pairs += c;
    }

    // Measure naive 4-batch skew before balancing.
    var naive_max: u32 = 0;
    for (0..4) |bi| {
        const b0 = (bi * 130) / 4;
        const b1 = ((bi + 1) * 130) / 4;
        var s: u32 = 0;
        for (order[b0..b1]) |e| s += counts[e];
        naive_max = @max(naive_max, s);
    }

    var bounds: [5]usize = undefined;
    balanceExpertBatches(&order, &counts, 4, &bounds);

    try std.testing.expectEqual(@as(usize, 0), bounds[0]);
    try std.testing.expectEqual(@as(usize, 130), bounds[4]);

    var seen: [256]bool = @splat(false);
    var bal_total: u32 = 0;
    var bal_max: u32 = 0;
    var bal_min: u32 = std.math.maxInt(u32);
    for (0..4) |bi| {
        try std.testing.expect(bounds[bi] <= bounds[bi + 1]);
        var s: u32 = 0;
        for (order[bounds[bi]..bounds[bi + 1]]) |e| {
            try std.testing.expect(orig_seen[e]);
            try std.testing.expect(!seen[e]);
            seen[e] = true;
            s += counts[e];
        }
        bal_total += s;
        bal_max = @max(bal_max, s);
        bal_min = @min(bal_min, s);
    }
    try std.testing.expectEqual(total_pairs, bal_total);
    // LPT must dramatically reduce max batch load vs naive hot-first split and keep spread <= 2 pairs.
    try std.testing.expect(bal_max < naive_max / 2);
    try std.testing.expect(bal_max - bal_min <= 2);
}

test "balanceExpertBatches handles edge cases (few experts, n_batches=2..8)" {
    var counts: [256]u16 = @splat(0);
    counts[5] = 100;
    counts[12] = 1;
    counts[99] = 50;
    var order = [_]u32{ 12, 5, 99 };
    var bounds: [5]usize = undefined;
    balanceExpertBatches(&order, &counts, 4, &bounds);
    try std.testing.expectEqual(@as(usize, 0), bounds[0]);
    try std.testing.expectEqual(@as(usize, 3), bounds[4]);
    // Expert 5 (100), 99 (50), 12 (1) land in batches 0, 1, 2; batch 3 is empty.
    try std.testing.expectEqual(@as(u32, 5), order[bounds[0]]);
    try std.testing.expectEqual(@as(u32, 99), order[bounds[1]]);
    try std.testing.expectEqual(@as(u32, 12), order[bounds[2]]);
    try std.testing.expectEqual(bounds[3], bounds[4]);
}

test "buildTieredTiles preserves full pair coverage and exact singleton remainder" {
    var counts: [256]u16 = @splat(0);
    var exp_off: [256]u32 = @splat(0);
    var k2s: [256]i32 = @splat(-1);
    // Test counts covering every bucket + % 4 == 1 singleton remainders (1, 5, 9, 17, 65, 89)
    const test_counts = [_]u16{ 1, 4, 5, 8, 9, 15, 16, 17, 31, 64, 65, 89 };
    var experts: [test_counts.len]u32 = undefined;
    var off: u32 = 0;
    for (test_counts, 0..) |c, i| {
        experts[i] = @intCast(i * 3);
        counts[experts[i]] = c;
        exp_off[experts[i]] = off;
        k2s[experts[i]] = @intCast(10 + i);
        off += c;
    }
    var tiles: [512 * 4]u32 = undefined;
    const tc = try buildTieredTiles(&experts, &k2s, &exp_off, &counts, true, true, true, &tiles);
    // Expected:
    // 64s: 64(1), 65(1), 89(1) => 3
    // 16s: 16(1), 17(1), 31(1), 89->25(1) => 4
    // 8s:  8(1), 9(1), 15(1), 31->15(1), 89->9(1) => 5
    try std.testing.expectEqual(@as(u32, 3), tc.n64);
    try std.testing.expectEqual(@as(u32, 4), tc.n16);
    try std.testing.expectEqual(@as(u32, 5), tc.n8);

    // Verify every pair [0..off) is covered exactly once, and every cnt==1 tile matches %4==1 experts.
    var covered: [512]u8 = @splat(0);
    var n_singletons: u32 = 0;
    for (0..tc.total()) |ti| {
        const p0 = tiles[ti * 4 + 1];
        const cnt = tiles[ti * 4 + 2];
        if (ti < tc.n4) {
            try std.testing.expect(cnt >= 1 and cnt <= 4);
            if (cnt == 1) n_singletons += 1;
        } else if (ti < tc.n4 + tc.n8) {
            try std.testing.expectEqual(@as(u32, 8), cnt);
        } else if (ti < tc.n4 + tc.n8 + tc.n16) {
            try std.testing.expectEqual(@as(u32, 16), cnt);
        } else {
            try std.testing.expectEqual(@as(u32, 64), cnt);
        }
        for (0..cnt) |d| covered[p0 + d] += 1;
    }
    for (0..off) |p| try std.testing.expectEqual(@as(u8, 1), covered[p]);
    // Experts with c % 4 == 1: 1, 5, 9, 17, 65, 89 => 6 singletons preserved identically!
    try std.testing.expectEqual(@as(u32, 6), n_singletons);
}

test "MoeTileMode.parse handles default off, individual widths, auto, and hybrids" {
    const off = MoeTileMode.parse(null, null);
    try std.testing.expectEqual(TierKind.none, off.bm8);
    try std.testing.expectEqual(TierKind.none, off.bm16);
    try std.testing.expectEqual(TierKind.none, off.bm64);

    const t1_8 = MoeTileMode.parse("8", null);
    try std.testing.expectEqual(TierKind.t1, t1_8.bm8);
    try std.testing.expectEqual(TierKind.none, t1_8.bm16);

    const t1_auto = MoeTileMode.parse("auto", null);
    try std.testing.expectEqual(TierKind.t1, t1_auto.bm8);
    try std.testing.expectEqual(TierKind.t1, t1_auto.bm16);
    try std.testing.expectEqual(TierKind.none, t1_auto.bm64);

    const t2_64 = MoeTileMode.parse(null, "64");
    try std.testing.expectEqual(TierKind.none, t2_64.bm8);
    try std.testing.expectEqual(TierKind.none, t2_64.bm16);
    try std.testing.expectEqual(TierKind.t2, t2_64.bm64);

    const t2_auto = MoeTileMode.parse(null, "auto");
    try std.testing.expectEqual(TierKind.t2, t2_auto.bm8);
    try std.testing.expectEqual(TierKind.t2, t2_auto.bm16);
    try std.testing.expectEqual(TierKind.t2, t2_auto.bm64);

    const hybrid = MoeTileMode.parse("8", "64");
    try std.testing.expectEqual(TierKind.t1, hybrid.bm8);
    try std.testing.expectEqual(TierKind.none, hybrid.bm16);
    try std.testing.expectEqual(TierKind.t2, hybrid.bm64);
}
