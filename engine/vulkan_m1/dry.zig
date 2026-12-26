//! DRY (Don't Repeat Yourself) repetition penalty and presence penalty candidate finder (llama.cpp formulation).
//! Added for Cinder fork (2026-12-14); presence penalty + Dell/llama.cpp DRY default alignment (2026-12-26).
//!
//! Runs on the CPU before each decode/prefill-final logits step. Produces deduplicated, ascending-sorted
//! `(token_id, penalty)` entries uploaded to a small host-visible Vulkan buffer for `dry_penalty.comp`
//! (which subtracts `penalty` from `L[token_id]` in place).
//! When both DRY (`multiplier <= 0`) and presence (`penalty == 0` or `penalty_last_n == 0`) are off,
//! returns 0 candidates so zero GPU work is dispatched.
const std = @import("std");

pub const MAX_CANDIDATES: usize = 64;
pub const MAX_WINDOW: usize = 4096;
/// Maximum combined DRY + presence penalty entries in one Vulkan penalty slot.
/// 4096 (max distinct tokens in presence window) + 64 (max DRY candidates) = 4160 entries;
/// 4160 * 8 = 33,280 bytes per slot (exact multiple of 256 bytes for Vulkan SSBO offset alignment).
pub const MAX_PENALTY_CANDIDATES: usize = MAX_WINDOW + MAX_CANDIDATES;
/// Finite ceiling so `logit - penalty` never underflows BF16 to `-inf` (which trips NonfiniteLogit).
pub const MAX_PENALTY: f32 = 1.0e6;
/// llama.cpp default `penalty_last_n` (`common/common.h`: `int32_t penalty_last_n = 64`).
pub const DEFAULT_PRESENCE_LAST_N: u32 = 64;

pub const Candidate = extern struct {
    token_id: u32,
    penalty: f32,
};

pub const Config = struct {
    multiplier: f32 = 0.0,
    base: f32 = 1.75,
    allowed_length: u32 = 2,
    penalty_last_n: u32 = 4096,

    pub fn enabled(self: Config) bool {
        return self.multiplier > 0.0 and std.math.isFinite(self.multiplier) and self.base >= 1.0 and self.allowed_length >= 1;
    }

    pub fn fromEnv(max_ctx: u32) Config {
        var cfg: Config = .{};
        if (std.c.getenv("TF_VK_DRY_MULT")) |v| {
            const parsed = std.fmt.parseFloat(f32, std.mem.span(v)) catch 0.0;
            if (std.math.isFinite(parsed) and parsed > 0.0) {
                cfg.multiplier = @min(parsed, 10.0);
            }
        }
        if (std.c.getenv("TF_VK_DRY_BASE")) |v| {
            const parsed = std.fmt.parseFloat(f32, std.mem.span(v)) catch 1.75;
            if (std.math.isFinite(parsed) and parsed >= 1.0 and parsed <= 10.0) {
                cfg.base = parsed;
            }
        }
        if (std.c.getenv("TF_VK_DRY_ALLOWED")) |v| {
            const parsed = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 2;
            cfg.allowed_length = @max(@as(u32, 1), @min(@as(u32, 256), parsed));
        }
        if (std.c.getenv("TF_VK_DRY_LAST_N")) |v| {
            const parsed = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 4096;
            cfg.penalty_last_n = @min(max_ctx, parsed);
        } else {
            cfg.penalty_last_n = @min(max_ctx, cfg.penalty_last_n);
        }
        return cfg;
    }
};

/// Presence penalty configuration (llama.cpp `llama_sampler_penalties` semantics):
/// subtracts `penalty` ONCE from every distinct token seen at least once in the last `penalty_last_n` tokens.
/// Off (`penalty == 0.0`) by default.
pub const PresenceConfig = struct {
    penalty: f32 = 0.0,
    penalty_last_n: u32 = DEFAULT_PRESENCE_LAST_N,

    pub fn enabled(self: PresenceConfig) bool {
        return self.penalty != 0.0 and std.math.isFinite(self.penalty) and self.penalty_last_n > 0;
    }

    pub fn parseValue(raw: ?[]const u8) f32 {
        const s = raw orelse return 0.0;
        const trimmed = std.mem.trim(u8, s, " \t\r\n");
        if (trimmed.len == 0) return 0.0;
        const parsed = std.fmt.parseFloat(f32, trimmed) catch return 0.0;
        if (!std.math.isFinite(parsed) or parsed == 0.0) return 0.0;
        return @max(@as(f32, -2.0), @min(@as(f32, 2.0), parsed));
    }

    pub fn parseLastN(raw: ?[]const u8, max_ctx: u32) u32 {
        const cap: u32 = @min(max_ctx, @as(u32, MAX_WINDOW));
        const s = raw orelse return @min(cap, DEFAULT_PRESENCE_LAST_N);
        const trimmed = std.mem.trim(u8, s, " \t\r\n");
        if (trimmed.len == 0) return @min(cap, DEFAULT_PRESENCE_LAST_N);
        const parsed = std.fmt.parseInt(i64, trimmed, 10) catch return @min(cap, DEFAULT_PRESENCE_LAST_N);
        if (parsed == 0) return 0;
        if (parsed < 0) return cap; // llama.cpp convention: -1 = context size
        return @intCast(@min(parsed, @as(i64, cap)));
    }

    pub fn fromEnv(max_ctx: u32) PresenceConfig {
        var cfg: PresenceConfig = .{
            .penalty = 0.0,
            .penalty_last_n = @min(@min(max_ctx, @as(u32, MAX_WINDOW)), DEFAULT_PRESENCE_LAST_N),
        };
        if (std.c.getenv("TF_VK_PRESENCE")) |v| {
            cfg.penalty = parseValue(std.mem.span(v));
        }
        if (std.c.getenv("TF_VK_PRESENCE_LAST_N")) |v| {
            cfg.penalty_last_n = parseLastN(std.mem.span(v), max_ctx);
        }
        return cfg;
    }
};

/// Reusable heap-friendly scratch buffer for DRY and presence penalty candidate computation.
/// Eliminates per-token stack usage and deduplicates candidates in O(N) via a generation-stamped
/// open-addressed hash table (zero full-table clears per token).
pub const Scratch = struct {
    pub const HT_SIZE: usize = 8192; // power of 2, > 2 * MAX_WINDOW
    pub const HT_MASK: usize = HT_SIZE - 1;

    hist_buf: [MAX_WINDOW]u32 = undefined,
    rev: [MAX_WINDOW]u32 = undefined,
    z: [MAX_WINDOW]u32 = undefined,
    cand_ids: [MAX_WINDOW]u32 = undefined,
    cand_lens: [MAX_WINDOW]u32 = undefined,
    ht_gen: [HT_SIZE]u32 = @splat(0),
    ht_idx: [HT_SIZE]u16 = undefined,
    gen: u32 = 0,
    all: [MAX_WINDOW]Candidate = undefined,
    dry_tmp: [MAX_CANDIDATES]Candidate = undefined,
    combined_out: [MAX_PENALTY_CANDIDATES]Candidate = undefined,

    fn nextGen(self: *Scratch) u32 {
        self.gen +%= 1;
        if (self.gen == 0) {
            @memset(&self.ht_gen, 0);
            self.gen = 1;
        }
        return self.gen;
    }
};

fn isBreaker(tok: u32, breakers: []const u32) bool {
    for (breakers) |b| {
        if (b == tok) return true;
    }
    return false;
}

/// Convenience wrapper for tests/host callers without a persistent `Scratch`.
pub fn computeCandidates(
    history: []const u32,
    breakers: []const u32,
    cfg: Config,
    out: *[MAX_CANDIDATES]Candidate,
) []Candidate {
    var scratch: Scratch = .{};
    return computeCandidatesWithScratch(history, breakers, cfg, out, &scratch);
}

/// Compute DRY penalty candidates for the next token after `history` (using the last `cfg.penalty_last_n` tokens).
/// Uses the Z-algorithm on the reversed window, stopping matches at any sequence breaker token.
/// A token `cand` that would extend a repeated suffix of length `L >= cfg.allowed_length` receives
/// `penalty = min(MAX_PENALTY, cfg.multiplier * cfg.base^(L - cfg.allowed_length))` using the
/// longest matching suffix `L` for that `cand`.
/// Returns the slice of `out` populated (at most `MAX_CANDIDATES`), sorted by `token_id` ascending.
pub fn computeCandidatesWithScratch(
    history: []const u32,
    breakers: []const u32,
    cfg: Config,
    out: *[MAX_CANDIDATES]Candidate,
    scratch: *Scratch,
) []Candidate {
    if (!cfg.enabled() or cfg.penalty_last_n == 0) return out[0..0];
    if (history.len < cfg.allowed_length + 1) return out[0..0];

    const win_len = @min(history.len, @min(@as(usize, cfg.penalty_last_n), MAX_WINDOW));
    const win = history[history.len - win_len ..];
    if (win.len < cfg.allowed_length + 1) return out[0..0];

    // If the most recent token is a sequence breaker, no non-breaking suffix exists.
    if (isBreaker(win[win.len - 1], breakers)) return out[0..0];

    // Reversed window `rev[0] = win[win.len - 1]`, `rev[k] = win[win.len - 1 - k]`.
    // Find max suffix length without a breaker starting from rev[0].
    const rev = &scratch.rev;
    var max_pat: usize = win.len;
    for (0..win.len) |k| {
        const t = win[win.len - 1 - k];
        rev[k] = t;
        if (max_pat == win.len and isBreaker(t, breakers)) max_pat = k;
    }
    if (max_pat < cfg.allowed_length) return out[0..0];

    // Z-algorithm on `rev[0..win.len]`, bounded by `max_pat` so matches never cross a breaker.
    const z = &scratch.z;
    z[0] = 0;
    var l: usize = 0;
    var r: usize = 0;
    for (1..win.len) |i| {
        var k: usize = 0;
        if (i < r) {
            k = @min(r - i, @as(usize, z[i - l]));
        }
        while (k < max_pat and i + k < win.len and rev[k] == rev[i + k]) {
            k += 1;
        }
        z[i] = @intCast(k);
        if (i + k > r) {
            l = i;
            r = i + k;
        }
    }

    // Collect max match length per candidate following token in O(1) via generation-stamped hash table.
    const gen = scratch.nextGen();
    const cand_ids = &scratch.cand_ids;
    const cand_lens = &scratch.cand_lens;
    const ht_gen = &scratch.ht_gen;
    const ht_idx = &scratch.ht_idx;
    var n_cands: usize = 0;

    for (1..win.len) |i| {
        const match_len = z[i];
        if (match_len < cfg.allowed_length) continue;
        const cand = rev[i - 1];
        if (isBreaker(cand, breakers)) continue;
        var slot: usize = @as(usize, (cand *% 2654435761) >> 19) & Scratch.HT_MASK;
        while (true) {
            if (ht_gen[slot] != gen) {
                ht_gen[slot] = gen;
                ht_idx[slot] = @intCast(n_cands);
                cand_ids[n_cands] = cand;
                cand_lens[n_cands] = match_len;
                n_cands += 1;
                break;
            }
            const ci: usize = ht_idx[slot];
            if (cand_ids[ci] == cand) {
                if (match_len > cand_lens[ci]) cand_lens[ci] = match_len;
                break;
            }
            slot = (slot + 1) & Scratch.HT_MASK;
        }
    }

    if (n_cands == 0) return out[0..0];

    const all = &scratch.all;
    for (0..n_cands) |ci| {
        const exp_u: u32 = cand_lens[ci] - cfg.allowed_length;
        const raw_pen: f64 = @as(f64, cfg.multiplier) * std.math.pow(f64, @as(f64, cfg.base), @as(f64, @floatFromInt(exp_u)));
        const clamped: f32 = if (!std.math.isFinite(raw_pen) or raw_pen > MAX_PENALTY) MAX_PENALTY else @floatCast(raw_pen);
        all[ci] = .{ .token_id = cand_ids[ci], .penalty = clamped };
    }

    // If more than MAX_CANDIDATES, keep the top MAX_CANDIDATES by highest penalty (tie-break: smaller token_id).
    var take = n_cands;
    if (take > MAX_CANDIDATES) {
        std.mem.sort(Candidate, all[0..n_cands], {}, struct {
            fn lt(_: void, a: Candidate, b: Candidate) bool {
                if (a.penalty != b.penalty) return a.penalty > b.penalty;
                return a.token_id < b.token_id;
            }
        }.lt);
        take = MAX_CANDIDATES;
    }

    @memcpy(out[0..take], all[0..take]);
    // Canonical order: ascending token_id
    std.mem.sort(Candidate, out[0..take], {}, struct {
        fn lt(_: void, a: Candidate, b: Candidate) bool {
            return a.token_id < b.token_id;
        }
    }.lt);
    return out[0..take];
}

/// Convenience wrapper for tests/host callers without a persistent `Scratch`.
pub fn computePresenceCandidates(
    history: []const u32,
    cfg: PresenceConfig,
    out: *[MAX_WINDOW]Candidate,
) []Candidate {
    var scratch: Scratch = .{};
    return computePresenceCandidatesWithScratch(history, cfg, out, &scratch);
}

/// Compute llama.cpp presence penalty candidates over the last `cfg.penalty_last_n` tokens of `history`.
/// Each distinct token seen at least once in that window gets a single entry `(token_id, cfg.penalty)`.
/// Returns the populated slice of `out`, sorted by `token_id` ascending.
pub fn computePresenceCandidatesWithScratch(
    history: []const u32,
    cfg: PresenceConfig,
    out: *[MAX_WINDOW]Candidate,
    scratch: *Scratch,
) []Candidate {
    if (!cfg.enabled() or history.len == 0) return out[0..0];
    const win_len = @min(history.len, @min(@as(usize, cfg.penalty_last_n), MAX_WINDOW));
    if (win_len == 0) return out[0..0];
    const win = history[history.len - win_len ..];

    const gen = scratch.nextGen();
    const cand_ids = &scratch.cand_ids;
    const ht_gen = &scratch.ht_gen;
    const ht_idx = &scratch.ht_idx;
    var n_cands: usize = 0;

    for (win) |tok| {
        var slot: usize = @as(usize, (tok *% 2654435761) >> 19) & Scratch.HT_MASK;
        while (true) {
            if (ht_gen[slot] != gen) {
                ht_gen[slot] = gen;
                ht_idx[slot] = @intCast(n_cands);
                cand_ids[n_cands] = tok;
                out[n_cands] = .{ .token_id = tok, .penalty = cfg.penalty };
                n_cands += 1;
                break;
            }
            const ci: usize = ht_idx[slot];
            if (cand_ids[ci] == tok) break;
            slot = (slot + 1) & Scratch.HT_MASK;
        }
    }

    std.mem.sort(Candidate, out[0..n_cands], {}, struct {
        fn lt(_: void, a: Candidate, b: Candidate) bool {
            return a.token_id < b.token_id;
        }
    }.lt);
    return out[0..n_cands];
}

/// Compute merged DRY + presence penalty candidates for `dry_penalty.comp`.
/// Guarantees strictly unique `token_id`s (sorted ascending) so parallel GPU threads never race:
/// when a token receives both a DRY penalty and a presence penalty, their penalties are summed
/// into one entry (matching llama.cpp's sequential f32 subtraction `logit - dry - presence`).
pub fn computeCombinedPenaltiesWithScratch(
    history: []const u32,
    breakers: []const u32,
    dry_cfg: Config,
    pres_cfg: PresenceConfig,
    out: *[MAX_PENALTY_CANDIDATES]Candidate,
    scratch: *Scratch,
) []Candidate {
    const dry_on = dry_cfg.enabled();
    const pres_on = pres_cfg.enabled();
    if (!dry_on and !pres_on) return out[0..0];

    const dry_list: []Candidate = if (dry_on)
        computeCandidatesWithScratch(history, breakers, dry_cfg, &scratch.dry_tmp, scratch)
    else
        scratch.dry_tmp[0..0];
    const pres_list: []Candidate = if (pres_on)
        computePresenceCandidatesWithScratch(history, pres_cfg, &scratch.all, scratch)
    else
        scratch.all[0..0];

    if (dry_list.len == 0) {
        @memcpy(out[0..pres_list.len], pres_list);
        return out[0..pres_list.len];
    }
    if (pres_list.len == 0) {
        @memcpy(out[0..dry_list.len], dry_list);
        return out[0..dry_list.len];
    }

    // Two-pointer merge of two strictly increasing token_id slices.
    var di: usize = 0;
    var pi: usize = 0;
    var oi: usize = 0;
    while (di < dry_list.len and pi < pres_list.len) {
        const dc = dry_list[di];
        const pc = pres_list[pi];
        if (dc.token_id < pc.token_id) {
            out[oi] = dc;
            oi += 1;
            di += 1;
        } else if (pc.token_id < dc.token_id) {
            out[oi] = pc;
            oi += 1;
            pi += 1;
        } else {
            const sum_f64: f64 = @as(f64, dc.penalty) + @as(f64, pc.penalty);
            const clamped: f32 = if (!std.math.isFinite(sum_f64))
                MAX_PENALTY
            else if (sum_f64 > MAX_PENALTY)
                MAX_PENALTY
            else if (sum_f64 < -MAX_PENALTY)
                -MAX_PENALTY
            else
                @floatCast(sum_f64);
            if (clamped != 0.0) {
                out[oi] = .{ .token_id = dc.token_id, .penalty = clamped };
                oi += 1;
            }
            di += 1;
            pi += 1;
        }
    }
    while (di < dry_list.len) : (di += 1) {
        out[oi] = dry_list[di];
        oi += 1;
    }
    while (pi < pres_list.len) : (pi += 1) {
        out[oi] = pres_list[pi];
        oi += 1;
    }
    return out[0..oi];
}

pub fn computeCombinedPenalties(
    history: []const u32,
    breakers: []const u32,
    dry_cfg: Config,
    pres_cfg: PresenceConfig,
    out: *[MAX_PENALTY_CANDIDATES]Candidate,
) []Candidate {
    var scratch: Scratch = .{};
    return computeCombinedPenaltiesWithScratch(history, breakers, dry_cfg, pres_cfg, out, &scratch);
}

test "DRY defaults match Dell read / llama.cpp and disabled returns empty" {
    const def: Config = .{};
    try std.testing.expectEqual(@as(f32, 0.0), def.multiplier);
    try std.testing.expectApproxEqAbs(@as(f32, 1.75), def.base, 1e-6);
    try std.testing.expectEqual(@as(u32, 2), def.allowed_length);
    try std.testing.expectEqual(@as(u32, 4096), def.penalty_last_n);
    try std.testing.expect(!def.enabled());

    var out: [MAX_CANDIDATES]Candidate = undefined;
    const seq = [_]u32{ 1, 2, 3, 4, 1, 2, 3, 4 };
    const res = computeCandidates(&seq, &.{}, .{ .multiplier = 0.0, .allowed_length = 2 }, &out);
    try std.testing.expectEqual(@as(usize, 0), res.len);
}

test "DRY finds repeat and respects breakers" {
    var out: [MAX_CANDIDATES]Candidate = undefined;
    // Sequence: [10, 11, 12, 99, 10, 11, 12] -> match length 3, candidate 99
    const seq = [_]u32{ 10, 11, 12, 99, 10, 11, 12 };
    const res = computeCandidates(&seq, &.{500}, .{ .multiplier = 0.80, .base = 1.75, .allowed_length = 3 }, &out);
    try std.testing.expectEqual(@as(usize, 1), res.len);
    try std.testing.expectEqual(@as(u32, 99), res[0].token_id);
    try std.testing.expectApproxEqAbs(@as(f32, 0.80), res[0].penalty, 1e-5);

    // With breaker 11, suffix before breaker has length 1 (< 3), so no candidate
    const res_brk = computeCandidates(&seq, &.{11}, .{ .multiplier = 0.80, .base = 1.75, .allowed_length = 3 }, &out);
    try std.testing.expectEqual(@as(usize, 0), res_brk.len);
}

test "presence penalty matches llama.cpp reference (once per distinct token in window)" {
    const def_p: PresenceConfig = .{};
    try std.testing.expectEqual(@as(f32, 0.0), def_p.penalty);
    try std.testing.expectEqual(@as(u32, 64), def_p.penalty_last_n);
    try std.testing.expect(!def_p.enabled());

    // Build a 100-token history: tokens 0..35 are outside the 64-token window;
    // tokens in the last 64 include duplicates (e.g. 500 repeated 5 times, 700 twice).
    var hist: [100]u32 = undefined;
    for (0..36) |i| hist[i] = @intCast(i + 1); // outside last 64
    for (36..100) |i| {
        hist[i] = switch (i % 4) {
            0 => 500,
            1 => 700,
            2 => @intCast(1000 + i),
            else => 500,
        };
    }

    // Naive llama.cpp reference over vocab 0..1200
    var ref_logits: [1200]f32 = undefined;
    var got_logits: [1200]f32 = undefined;
    for (0..1200) |t| {
        const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(t)) - 600)) * 0.05;
        ref_logits[t] = v;
        got_logits[t] = v;
    }
    const pen: f32 = 0.15;
    var seen_ref: [1200]bool = @splat(false);
    for (hist[36..100]) |tok| seen_ref[tok] = true;
    for (0..1200) |t| {
        if (seen_ref[t]) ref_logits[t] -= pen;
    }

    var out: [MAX_WINDOW]Candidate = undefined;
    const cands = computePresenceCandidates(&hist, .{ .penalty = pen, .penalty_last_n = 64 }, &out);
    // Must be strictly increasing (unique) and never contain tokens 1..36 (outside window)
    for (cands, 0..) |cand, idx| {
        if (idx > 0) try std.testing.expect(cands[idx - 1].token_id < cand.token_id);
        try std.testing.expect(cand.token_id >= 500);
        got_logits[cand.token_id] -= cand.penalty;
    }
    for (0..1200) |t| {
        try std.testing.expectApproxEqAbs(ref_logits[t], got_logits[t], 1e-6);
    }
}

test "combined DRY + presence merges overlapping tokens without duplicates and flags-off returns empty" {
    const seq = [_]u32{ 10, 11, 99, 10, 11 };
    var out: [MAX_PENALTY_CANDIDATES]Candidate = undefined;

    // Flags off -> empty (0 GPU dispatch)
    const empty = computeCombinedPenalties(&seq, &.{}, .{}, .{}, &out);
    try std.testing.expectEqual(@as(usize, 0), empty.len);

    // Both active: token 99 gets DRY(0.80) + presence(0.15) = 0.95; tokens 10 and 11 get presence(0.15)
    const merged = computeCombinedPenalties(
        &seq,
        &.{},
        .{ .multiplier = 0.80, .base = 1.75, .allowed_length = 2, .penalty_last_n = 4096 },
        .{ .penalty = 0.15, .penalty_last_n = 64 },
        &out,
    );
    try std.testing.expectEqual(@as(usize, 3), merged.len);
    try std.testing.expectEqual(@as(u32, 10), merged[0].token_id);
    try std.testing.expectApproxEqAbs(@as(f32, 0.15), merged[0].penalty, 1e-6);
    try std.testing.expectEqual(@as(u32, 11), merged[1].token_id);
    try std.testing.expectApproxEqAbs(@as(f32, 0.15), merged[1].penalty, 1e-6);
    try std.testing.expectEqual(@as(u32, 99), merged[2].token_id);
    try std.testing.expectApproxEqAbs(@as(f32, 0.95), merged[2].penalty, 1e-6);
}

test "PresenceConfig parsers handle defaults, zero, negative, -1 window, and clamping" {
    try std.testing.expectEqual(@as(f32, 0.0), PresenceConfig.parseValue(null));
    try std.testing.expectEqual(@as(f32, 0.0), PresenceConfig.parseValue("0"));
    try std.testing.expectEqual(@as(f32, 0.0), PresenceConfig.parseValue("nan"));
    try std.testing.expectApproxEqAbs(@as(f32, 0.15), PresenceConfig.parseValue("0.15"), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), PresenceConfig.parseValue("5.0"), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -2.0), PresenceConfig.parseValue("-5.0"), 1e-6);

    try std.testing.expectEqual(@as(u32, 64), PresenceConfig.parseLastN(null, 4096));
    try std.testing.expectEqual(@as(u32, 0), PresenceConfig.parseLastN("0", 4096));
    try std.testing.expectEqual(@as(u32, 4096), PresenceConfig.parseLastN("-1", 8192));
    try std.testing.expectEqual(@as(u32, 2048), PresenceConfig.parseLastN("-1", 2048));
    try std.testing.expectEqual(@as(u32, 128), PresenceConfig.parseLastN("128", 4096));
}
