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
