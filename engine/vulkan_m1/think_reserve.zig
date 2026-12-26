//! In-budget reasoning reserve and reasoning-state tracking (port of llama-server V2-51 / tritspeed PR 70).
//!
//! While inside `<think>`, once the tokens remaining in the finite request budget reach
//! `eff = min(N, max(1, budget / 4))`, forces the single `</think>` token so the answer is
//! written inside the same request budget. Off by default (`N == 0`, unlimited/0 budget, or
//! `budget <= 1`, or when the tokenizer lacks single-token `<think>`/`</think>`).
const std = @import("std");

pub const DEFAULT_RESERVE: u32 = 1024;
pub const MAX_RESERVE: u32 = 16384;

pub const Config = struct {
    /// Tokens of the request budget kept for the answer (0 = off).
    reserve_tokens: u32 = 0,

    pub fn enabled(self: Config) bool {
        return self.reserve_tokens > 0;
    }

    pub fn parse(raw: ?[]const u8) Config {
        const s = raw orelse return .{};
        const trimmed = std.mem.trim(u8, s, " \t\r\n");
        if (trimmed.len == 0) return .{};
        const parsed = std.fmt.parseInt(i64, trimmed, 10) catch return .{};
        if (parsed <= 0) return .{};
        return .{ .reserve_tokens = @intCast(@min(parsed, @as(i64, MAX_RESERVE))) };
    }

    pub fn fromEnv() Config {
        if (std.c.getenv("TF_VK_THINK_RESERVE")) |v| {
            return parse(std.mem.span(v));
        }
        return .{};
    }
};

/// Effective in-budget reserve for a request with finite `budget` tokens (`0` = unlimited/off).
/// Mirrors PR 70: `min(N, max(1, budget / 4))`, off when `N == 0` or `budget <= 1`.
pub fn effectiveReserve(reserve_tokens: u32, budget: usize) usize {
    if (reserve_tokens == 0 or budget <= 1) return 0;
    const quarter = @max(@as(usize, 1), budget / 4);
    return @min(@as(usize, reserve_tokens), quarter);
}

/// Scans `prompt_ids` backwards to determine whether the prompt leaves a `<think>` block open.
/// The last `<think>` opens reasoning; a `</think>` after it (or no `<think>` at all) keeps it closed.
pub fn promptOpensThink(prompt_ids: []const u32, think_open_id: ?u32, think_close_id: ?u32) bool {
    const t_open = think_open_id orelse return false;
    const t_close = think_close_id orelse return false;
    var i: usize = prompt_ids.len;
    while (i > 0) {
        i -= 1;
        const tok = prompt_ids[i];
        if (tok == t_open) return true;
        if (tok == t_close) return false;
    }
    return false;
}

/// Tracks open/closed reasoning state across prompt and generation, decides when to force
/// `</think>`, and caps speculative draft length right before the force point so `</think>`
/// lands at `budget - eff_reserve` without overshooting or committing stale drafts.
pub const Tracker = struct {
    think_open_id: ?u32,
    think_close_id: ?u32,
    budget: usize,
    eff_reserve: usize,
    in_think: bool,
    forced: bool = false,
    forced_at: ?usize = null,

    pub fn init(
        cfg: Config,
        budget: usize,
        prompt_ids: []const u32,
        think_open_id: ?u32,
        think_close_id: ?u32,
    ) Tracker {
        const has_tags = (think_open_id != null and think_close_id != null);
        const eff = if (has_tags) effectiveReserve(cfg.reserve_tokens, budget) else 0;
        const open_now = if (has_tags) promptOpensThink(prompt_ids, think_open_id, think_close_id) else false;
        return .{
            .think_open_id = think_open_id,
            .think_close_id = think_close_id,
            .budget = budget,
            .eff_reserve = eff,
            .in_think = open_now,
        };
    }

    /// True while the reserve is armed and could still fire on this request.
    pub fn armed(self: *const Tracker) bool {
        return self.eff_reserve > 0 and !self.forced and self.in_think;
    }

    /// 0-based generated-token index at which `</think>` will be forced if still thinking,
    /// or `null` when the reserve cannot fire (off, closed, or already forced).
    pub fn triggerIndex(self: *const Tracker) ?usize {
        if (!self.armed()) return null;
        return self.budget - self.eff_reserve;
    }

    /// Update open/closed reasoning state for each committed (sampled or forced) generated token.
    pub fn observe(self: *Tracker, tok: u32) void {
        if (self.think_close_id) |tc| {
            if (tok == tc) {
                self.in_think = false;
                return;
            }
        }
        if (self.think_open_id) |to| {
            if (tok == to) {
                self.in_think = true;
            }
        }
    }

    /// True after `generated_count` tokens have been committed when the next token
    /// (`generated[generated_count]`) must be forced to `</think>`.
    pub fn shouldForce(self: *const Tracker, generated_count: usize) bool {
        if (!self.armed()) return false;
        if (generated_count >= self.budget) return false;
        const remaining = self.budget - generated_count;
        return remaining <= self.eff_reserve;
    }

    /// Maximum number of speculative draft tokens (for `stepPair` / `stepSpecM`) that may be
    /// verified in the step immediately after `generated_count` tokens have been committed,
    /// without accepting any draft at or past the forced `</think>` position.
    /// Returns `std.math.maxInt(u32)` when the reserve is not armed (zero change when off).
    pub fn maxSpecDrafts(self: *const Tracker, generated_count: usize) u32 {
        const trig = self.triggerIndex() orelse return std.math.maxInt(u32);
        if (generated_count >= trig) return 0;
        const room = trig - generated_count;
        return @intCast(@min(room, @as(usize, std.math.maxInt(u32))));
    }

    /// Record that the reserve forced `</think>` at index `generated_count`, and return `</think>`.
    /// Note: `in_think` transitions to `false` when the forced token is subsequently committed
    /// via `observe(tok)` (and `forced = true` already prevents any second force).
    pub fn forceToken(self: *Tracker, generated_count: usize) u32 {
        std.debug.assert(self.think_close_id != null);
        self.forced = true;
        self.forced_at = generated_count;
        return self.think_close_id.?;
    }
};

// ---------------------------- Host Unit Tests ----------------------------

const QWEN4_THINK_OPEN: u32 = 248068;
const QWEN4_THINK_CLOSE: u32 = 248069;

test "PR 70 reserve rule table" {
    // 64 / 16 -> eff 16, trigger 48
    try std.testing.expectEqual(@as(usize, 16), effectiveReserve(16, 64));
    // reserve 0 -> off
    try std.testing.expectEqual(@as(usize, 0), effectiveReserve(0, 64));
    // reserve 100 on budget 64 -> capped to 64/4 = 16, trigger 48
    try std.testing.expectEqual(@as(usize, 16), effectiveReserve(100, 64));
    // Dell default: 8192 / 1024 -> eff 1024, trigger 7168
    try std.testing.expectEqual(@as(usize, 1024), effectiveReserve(1024, 8192));
    // Budget smaller than 4*N: 1000 / 1024 -> eff 250, trigger 750
    try std.testing.expectEqual(@as(usize, 250), effectiveReserve(1024, 1000));
    // Smallest active budget: 2 / 1024 -> eff 1, trigger 1
    try std.testing.expectEqual(@as(usize, 1), effectiveReserve(1024, 2));
    try std.testing.expectEqual(@as(usize, 1), effectiveReserve(1024, 3));
    try std.testing.expectEqual(@as(usize, 1), effectiveReserve(1024, 4));
    // Unlimited (0) or <= 1 -> off
    try std.testing.expectEqual(@as(usize, 0), effectiveReserve(1024, 1));
    try std.testing.expectEqual(@as(usize, 0), effectiveReserve(1024, 0));
}

test "prompt reasoning-state tracking" {
    // Prompt ending inside <think> opens reasoning
    const p_open = [_]u32{ 10, 20, QWEN4_THINK_OPEN, 198 };
    try std.testing.expect(promptOpensThink(&p_open, QWEN4_THINK_OPEN, QWEN4_THINK_CLOSE));

    // Thinking-off prompt (<think>\n</think>) is already closed
    const p_closed = [_]u32{ 10, QWEN4_THINK_OPEN, 198, QWEN4_THINK_CLOSE, 198 };
    try std.testing.expect(!promptOpensThink(&p_closed, QWEN4_THINK_OPEN, QWEN4_THINK_CLOSE));

    // Multi-turn: old closed block followed by new open block -> open
    const p_multi = [_]u32{ QWEN4_THINK_OPEN, 1, QWEN4_THINK_CLOSE, 2, QWEN4_THINK_OPEN, 3 };
    try std.testing.expect(promptOpensThink(&p_multi, QWEN4_THINK_OPEN, QWEN4_THINK_CLOSE));

    // No think tags -> closed
    const p_plain = [_]u32{ 10, 20, 30 };
    try std.testing.expect(!promptOpensThink(&p_plain, QWEN4_THINK_OPEN, QWEN4_THINK_CLOSE));

    // Missing special tokens -> closed & disabled
    try std.testing.expect(!promptOpensThink(&p_open, null, QWEN4_THINK_CLOSE));
    try std.testing.expect(!promptOpensThink(&p_open, QWEN4_THINK_OPEN, null));
}

test "tracker table cases: 64/16 -> 48, 64/0 -> none, 64/100 -> 48, already-closed -> none" {
    const p_open = [_]u32{ 100, QWEN4_THINK_OPEN, 198 };
    const p_closed = [_]u32{ 100, QWEN4_THINK_OPEN, 198, QWEN4_THINK_CLOSE, 198 };

    // Case 1: 64 / 16 -> forced at index 48
    {
        var tr = Tracker.init(.{ .reserve_tokens = 16 }, 64, &p_open, QWEN4_THINK_OPEN, QWEN4_THINK_CLOSE);
        try std.testing.expectEqual(@as(?usize, 48), tr.triggerIndex());
        var gen: usize = 0;
        var forced_idx: ?usize = null;
        while (gen < 64) : (gen += 1) {
            var tok: u32 = 42;
            if (tr.shouldForce(gen)) {
                tok = tr.forceToken(gen);
                forced_idx = gen;
            }
            tr.observe(tok);
        }
        try std.testing.expect(tr.forced);
        try std.testing.expectEqual(@as(?usize, 48), forced_idx);
        try std.testing.expectEqual(@as(?usize, 48), tr.forced_at);
        try std.testing.expect(!tr.in_think);
    }

    // Case 2: reserve 0 -> off
    {
        var tr = Tracker.init(.{ .reserve_tokens = 0 }, 64, &p_open, QWEN4_THINK_OPEN, QWEN4_THINK_CLOSE);
        try std.testing.expectEqual(@as(?usize, null), tr.triggerIndex());
        for (0..64) |gen| {
            try std.testing.expect(!tr.shouldForce(gen));
            try std.testing.expectEqual(std.math.maxInt(u32), tr.maxSpecDrafts(gen));
            tr.observe(42);
        }
        try std.testing.expect(!tr.forced);
    }

    // Case 3: reserve 100 on budget 64 -> capped to 16 -> forced at 48
    {
        var tr = Tracker.init(.{ .reserve_tokens = 100 }, 64, &p_open, QWEN4_THINK_OPEN, QWEN4_THINK_CLOSE);
        try std.testing.expectEqual(@as(usize, 16), tr.eff_reserve);
        try std.testing.expectEqual(@as(?usize, 48), tr.triggerIndex());
        var forced_idx: ?usize = null;
        for (0..64) |gen| {
            var tok: u32 = 42;
            if (tr.shouldForce(gen)) {
                tok = tr.forceToken(gen);
                forced_idx = gen;
            }
            tr.observe(tok);
        }
        try std.testing.expect(tr.forced);
        try std.testing.expectEqual(@as(?usize, 48), forced_idx);
    }

    // Case 4: already-closed prompt -> none
    {
        var tr = Tracker.init(.{ .reserve_tokens = 16 }, 64, &p_closed, QWEN4_THINK_OPEN, QWEN4_THINK_CLOSE);
        try std.testing.expectEqual(@as(?usize, null), tr.triggerIndex());
        for (0..64) |gen| {
            try std.testing.expect(!tr.shouldForce(gen));
            tr.observe(42);
        }
        try std.testing.expect(!tr.forced);
    }

    // Case 5: natural </think> before trigger -> does not force
    {
        var tr = Tracker.init(.{ .reserve_tokens = 16 }, 64, &p_open, QWEN4_THINK_OPEN, QWEN4_THINK_CLOSE);
        for (0..64) |gen| {
            const tok: u32 = if (gen == 30) QWEN4_THINK_CLOSE else 42;
            try std.testing.expect(!tr.shouldForce(gen));
            tr.observe(tok);
        }
        try std.testing.expect(!tr.forced);
        try std.testing.expect(!tr.in_think);
    }
}

test "MTP speculative draft capping lands </think> at exact budget - eff_reserve" {
    const p_open = [_]u32{ 100, QWEN4_THINK_OPEN };
    // Simulate M=4 speculative batches (accepting up to 1 + use_d tokens per step) on budget=64, reserve=16.
    var tr = Tracker.init(.{ .reserve_tokens = 16 }, 64, &p_open, QWEN4_THINK_OPEN, QWEN4_THINK_CLOSE);
    var gen: [64]u32 = undefined;
    var gen_len: usize = 0;
    var next_tok: u32 = 1000;
    var n_drafts: u32 = 3;

    while (gen_len < 64) {
        gen[gen_len] = next_tok;
        tr.observe(next_tok);
        gen_len += 1;
        if (gen_len >= 64) break;

        const rem_tok: u32 = @intCast(64 - gen_len);
        const use_d: u32 = @min(n_drafts, @min(@as(u32, 3), @min(rem_tok, tr.maxSpecDrafts(gen_len))));
        if (use_d == 0) {
            next_tok = 1000 + @as(u32, @intCast(gen_len));
            if (tr.shouldForce(gen_len)) {
                next_tok = tr.forceToken(gen_len);
            }
            n_drafts = 3;
            continue;
        }
        // Accept all `use_d` drafts
        for (0..use_d) |_| {
            const dtok: u32 = 1000 + @as(u32, @intCast(gen_len));
            gen[gen_len] = dtok;
            tr.observe(dtok);
            gen_len += 1;
        }
        next_tok = 1000 + @as(u32, @intCast(gen_len));
        if (tr.shouldForce(gen_len)) {
            next_tok = tr.forceToken(gen_len);
        }
        n_drafts = 3;
    }

    try std.testing.expect(tr.forced);
    try std.testing.expectEqual(@as(u32, QWEN4_THINK_CLOSE), gen[48]);
    // Every token before 48 is untouched
    for (0..48) |i| {
        try std.testing.expectEqual(@as(u32, 1000 + @as(u32, @intCast(i))), gen[i]);
    }
    // Every token after 48 is normal answer generation (not forced again)
    for (49..64) |i| {
        try std.testing.expectEqual(@as(u32, 1000 + @as(u32, @intCast(i))), gen[i]);
    }
}

test "Config.parse handles unset, zero, negative, valid, and clamped values" {
    try std.testing.expectEqual(@as(u32, 0), Config.parse(null).reserve_tokens);
    try std.testing.expectEqual(@as(u32, 0), Config.parse("").reserve_tokens);
    try std.testing.expectEqual(@as(u32, 0), Config.parse("0").reserve_tokens);
    try std.testing.expectEqual(@as(u32, 0), Config.parse("-10").reserve_tokens);
    try std.testing.expectEqual(@as(u32, 0), Config.parse("abc").reserve_tokens);
    try std.testing.expectEqual(@as(u32, 1024), Config.parse("1024").reserve_tokens);
    try std.testing.expectEqual(@as(u32, 16), Config.parse(" 16\n").reserve_tokens);
    try std.testing.expectEqual(MAX_RESERVE, Config.parse("999999").reserve_tokens);
}
