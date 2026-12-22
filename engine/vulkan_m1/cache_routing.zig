//! Opt-in run-time cache-friendly MoE routing (Stage 1) for TritSpeed Vulkan engine.
//!
//! Operates purely on CPU after `route_topk` / `route_topk_mb` readback and before
//! `demand8` / `demandUnionM2` / `planUnionM2Split` / `planUnionMbSplit`, so GPU routing
//! shaders (`route_topk.comp`, `route_topk_mb.comp`) stay untouched and default `mode = .off`
//! has zero overhead and bit-exact passthrough.
//!
//! Design constraints & research invariants:
//!   - Determinism (arXiv 2610.34721, PSR): caller commits/drains any async background
//!     prefetch before invoking this module and disables GPU multi-layer chaining when active,
//!     so routing inspects only the deterministic committed logical cache (`key_to_slot >= 0`).
//!   - Stability without TriviaQA (arXiv 2611.20119, CECAR): `bonus` mode scales resident
//!     logit bonus by `Δ = z[top1] - z[topk]` and a non-TriviaQA LFU heat + recency priority
//!     `δ_e in (0, 1]` derived solely from the engine's online cache state.
//!   - Shared expert (`picks[topk]`, `wts[topk]`) and MTP draft layer (`layer >= 40`) are
//!     strictly untouched.
//!   - Keep-mask / pruned experts (`!isFinite(z)` or `z <= ABSENT_LOGIT_FLOOR`) are never
//!     selected as swap targets or bonus candidates.
//!   - Counters include early-half vs late-half cache hit rates to expose cache-lock
//!     ("rich get richer") drift, and always flush cleanly even on 1-token runs.
const std = @import("std");

pub const MAX_EXPERTS: usize = 256;
pub const MAX_TOPK: usize = 16;
pub const MTP_LAYER_START: usize = 40;
/// Logits at or below this floor (e.g. -inf or -3.4e38 from keep-mask) denote absent experts.
pub const ABSENT_LOGIT_FLOOR: f32 = -1.0e30;

/// Per-layer router keep mask (matching PR #51 / `vk_engine.KeepMask`):
/// bit `e` of word `e >> 5` is set when expert `e` is present in the pack and may be routed to.
pub const KeepMask = [8]u32;
pub const keep_all: KeepMask = @splat(0xFFFF_FFFF);

pub inline fn isKept(keep: KeepMask, eid: usize) bool {
    if (eid >= MAX_EXPERTS) return false;
    return ((keep[eid >> 5] >> @intCast(eid & 31)) & 1) != 0;
}

pub const Mode = enum(u8) {
    off = 0,
    tie_break = 1,
    bonus = 2,
    drop = 3,

    pub fn name(self: Mode) []const u8 {
        return switch (self) {
            .off => "off",
            .tie_break => "tie_break",
            .bonus => "bonus",
            .drop => "drop",
        };
    }

    pub fn parse(raw: ?[]const u8) Mode {
        const s = raw orelse return .off;
        if (s.len == 0) return .off;
        if (std.ascii.eqlIgnoreCase(s, "tie_break") or std.ascii.eqlIgnoreCase(s, "tie-break") or std.ascii.eqlIgnoreCase(s, "tiebreak")) {
            return .tie_break;
        }
        if (std.ascii.eqlIgnoreCase(s, "bonus") or std.ascii.eqlIgnoreCase(s, "cecar")) {
            return .bonus;
        }
        if (std.ascii.eqlIgnoreCase(s, "drop")) {
            return .drop;
        }
        return .off;
    }
};

pub const Config = struct {
    mode: Mode = .off,
    /// Logit margin `m` for `tie_break` (default 0.1; typical sweep 0.05 / 0.1 / 0.2 / 0.4).
    margin: f32 = 0.1,
    /// CECAR bonus scale `b` for `bonus` (default 0.25; typical sweep 0.1 / 0.25 / 0.5).
    bonus: f32 = 0.25,
    /// Whether `bonus` mode weights resident bonus by online LFU heat + recency `δ_e in (0, 1]`.
    use_recency: bool = true,
    /// 0-indexed rank threshold for `drop` mode (default 6 => drop non-resident 7th/8th experts).
    /// Always clamped to >= 1 so `min_k = 1` is enforced.
    drop_rank: u32 = 6,
    /// Emit VK_CACHE_ROUTE counters even when `mode == .off` (useful for matched baseline runs).
    stats_on: bool = false,
    /// Synchronously drain in-flight background prefetch (`waitBgPrefetch`) before routing/demand.
    /// Controlled independently via `TF_VK_PF_DRAIN_SYNC=1|0` (alias `TF_VK_CACHE_ROUTE_DRAIN`);
    /// defaults to `false` when `mode == .off` and auto-enabled (`true`) when `mode != .off`,
    /// and can be explicitly set to `1` in `mode == .off` baseline runs for apples-to-apples pairs.
    pf_drain_sync: bool = false,

    pub fn isEnabled(self: Config) bool {
        return self.mode != .off;
    }

    pub fn shouldTrack(self: Config) bool {
        return self.mode != .off or self.stats_on or self.pf_drain_sync;
    }

    fn parseBool(s: []const u8) bool {
        return s.len > 0 and s[0] != '0' and !std.ascii.eqlIgnoreCase(s, "false") and !std.ascii.eqlIgnoreCase(s, "off");
    }

    pub fn parseValues(
        mode_str: ?[]const u8,
        margin_str: ?[]const u8,
        bonus_str: ?[]const u8,
        recency_str: ?[]const u8,
        drop_rank_str: ?[]const u8,
        stats_str: ?[]const u8,
        drain_sync_str: ?[]const u8,
    ) Config {
        var cfg = Config{};
        cfg.mode = Mode.parse(mode_str);
        if (margin_str) |s| {
            if (s.len > 0) {
                const v = std.fmt.parseFloat(f32, s) catch cfg.margin;
                if (std.math.isFinite(v) and v >= 0.0) cfg.margin = v;
            }
        }
        if (bonus_str) |s| {
            if (s.len > 0) {
                const v = std.fmt.parseFloat(f32, s) catch cfg.bonus;
                if (std.math.isFinite(v) and v >= 0.0) cfg.bonus = v;
            }
        }
        if (recency_str) |s| {
            if (s.len > 0) {
                cfg.use_recency = parseBool(s);
            }
        }
        if (drop_rank_str) |s| {
            if (s.len > 0) {
                const v = std.fmt.parseInt(u32, s, 10) catch cfg.drop_rank;
                cfg.drop_rank = @max(@as(u32, 1), v);
            }
        }
        if (stats_str) |s| {
            if (s.len > 0) {
                cfg.stats_on = parseBool(s);
            }
        }
        if (drain_sync_str) |s| {
            if (s.len > 0) {
                cfg.pf_drain_sync = parseBool(s);
            } else {
                cfg.pf_drain_sync = (cfg.mode != .off);
            }
        } else {
            cfg.pf_drain_sync = (cfg.mode != .off);
        }
        return cfg;
    }

    fn envSlice(name: [*:0]const u8) ?[]const u8 {
        const ptr = std.c.getenv(name) orelse return null;
        return std.mem.span(ptr);
    }

    pub fn fromEnv() Config {
        const drain_env = envSlice("TF_VK_PF_DRAIN_SYNC") orelse envSlice("TF_VK_CACHE_ROUTE_DRAIN");
        return parseValues(
            envSlice("TF_VK_CACHE_ROUTE_MODE"),
            envSlice("TF_VK_CACHE_ROUTE_MARGIN"),
            envSlice("TF_VK_CACHE_ROUTE_BONUS"),
            envSlice("TF_VK_CACHE_ROUTE_RECENCY"),
            envSlice("TF_VK_CACHE_ROUTE_DROP_RANK"),
            envSlice("TF_VK_CACHE_ROUTE_STATS"),
            drain_env,
        );
    }
};

pub const TokenRouteOutcome = struct {
    hits: u32 = 0,
    misses: u32 = 0,
    swaps: u32 = 0,
    drops: u32 = 0,
    eff_k: u32 = 0,
    modified: bool = false,
};

inline fn isValidLogit(z: f32) bool {
    return std.math.isFinite(z) and z > ABSENT_LOGIT_FLOOR;
}

inline fn isAllowedExpert(keep: KeepMask, logits: []const f32, eid: usize) bool {
    return eid < logits.len and isKept(keep, eid) and isValidLogit(logits[eid]);
}

inline fn isResident(layer_k2s: []const i32, eid: usize) bool {
    return eid < layer_k2s.len and layer_k2s[eid] >= 0;
}

/// Renormalised FP32 softmax over `picks[0..k]` using ORIGINAL `logits`, skipping slots where
/// `active[i] == false` (whose weights are set to `0.0`).
fn renormSoftmaxOriginal(
    keep_mask: KeepMask,
    logits: []const f32,
    picks: []const u32,
    wts: []f32,
    k: usize,
    active: *const [MAX_TOPK]bool,
) void {
    var max_z: f32 = -std.math.inf(f32);
    for (0..k) |i| {
        if (!active[i]) continue;
        const e: usize = picks[i];
        if (isAllowedExpert(keep_mask, logits, e)) {
            if (logits[e] > max_z) max_z = logits[e];
        }
    }
    if (!std.math.isFinite(max_z)) {
        // Defensive fallback: uniform over active slots.
        var cnt: f32 = 0.0;
        for (0..k) |i| if (active[i]) {
            cnt += 1.0;
        };
        const u: f32 = if (cnt > 0.0) 1.0 / cnt else 0.0;
        for (0..k) |i| wts[i] = if (active[i]) u else 0.0;
        return;
    }
    var ex: [MAX_TOPK]f32 = @splat(0.0);
    var sum: f32 = 0.0;
    for (0..k) |i| {
        if (!active[i]) {
            wts[i] = 0.0;
            continue;
        }
        const e: usize = picks[i];
        const z: f32 = if (isAllowedExpert(keep_mask, logits, e)) logits[e] else max_z;
        const v: f32 = @exp(z - max_z);
        ex[i] = v;
        sum += v;
    }
    if (!(sum > 0.0) or !std.math.isFinite(sum)) {
        var cnt: f32 = 0.0;
        for (0..k) |i| if (active[i]) {
            cnt += 1.0;
        };
        const u: f32 = if (cnt > 0.0) 1.0 / cnt else 0.0;
        for (0..k) |i| wts[i] = if (active[i]) u else 0.0;
        return;
    }
    const inv: f32 = 1.0 / sum;
    for (0..k) |i| {
        wts[i] = if (active[i]) ex[i] * inv else 0.0;
    }
}

/// Compute per-expert online priority `δ_e in (0, 1]` from LFU heat + recency clock (non-TriviaQA).
fn computeResidentDelta(
    n_experts: usize,
    keep_mask: KeepMask,
    logits: []const f32,
    layer_k2s: []const i32,
    layer_heat: ?[]const u32,
    layer_last_use: ?[]const u32,
    now_clock: u32,
    use_recency: bool,
    out_delta: *[MAX_EXPERTS]f32,
) void {
    if (!use_recency) {
        for (0..n_experts) |e| {
            out_delta[e] = if (isResident(layer_k2s, e) and isAllowedExpert(keep_mask, logits, e)) 1.0 else 0.0;
        }
        return;
    }

    var max_heat: u32 = 0;
    if (layer_heat) |lh| {
        for (0..n_experts) |e| {
            if (isResident(layer_k2s, e) and isAllowedExpert(keep_mask, logits, e) and e < lh.len) {
                if (lh[e] > max_heat) max_heat = lh[e];
            }
        }
    }

    const inv_max_heat: f32 = if (max_heat > 0) 1.0 / @as(f32, @floatFromInt(max_heat)) else 0.0;
    const has_heat = (layer_heat != null and max_heat > 0);
    const has_clock = (layer_last_use != null and now_clock > 0);
    const recency_tau: f32 = 32.0;

    for (0..n_experts) |e| {
        if (!isResident(layer_k2s, e) or !isAllowedExpert(keep_mask, logits, e)) {
            out_delta[e] = 0.0;
            continue;
        }
        const h_norm: f32 = if (has_heat and e < layer_heat.?.len)
            @as(f32, @floatFromInt(layer_heat.?[e])) * inv_max_heat
        else
            0.5;
        const r_norm: f32 = if (has_clock and e < layer_last_use.?.len and layer_last_use.?[e] > 0) blk: {
            const age: f32 = @floatFromInt(now_clock -| layer_last_use.?[e]);
            break :blk 1.0 / (1.0 + age / recency_tau);
        } else if (has_heat)
            h_norm
        else
            1.0;
        const raw: f32 = if (has_heat and has_clock)
            0.5 * h_norm + 0.5 * r_norm
        else if (has_clock)
            r_norm
        else if (has_heat)
            h_norm
        else
            1.0;
        // Keep a small positive floor (0.05) so any resident expert stays strictly > 0.
        out_delta[e] = @min(@as(f32, 1.0), @max(@as(f32, 0.05), raw));
    }
}

/// Apply Stage 1 cache-friendly routing in-place to one token's routed slots `picks[0..topk]` and
/// `wts[0..topk]`, leaving `picks[topk]` / `wts[topk]` (shared expert) and `layer >= 40` (MTP)
/// completely untouched.
///
/// Pruned/absent experts (bit `e == 0` in `keep_mask`, or `!isFinite(logits[e])`, or
/// `logits[e] <= ABSENT_LOGIT_FLOOR`) are strictly excluded in every mode.
///
/// When `cfg.mode == .off`, `picks` and `wts` are NEVER modified (bit-exact passthrough), and
/// the returned `TokenRouteOutcome` simply reports the exact baseline cache hits/misses.
pub fn rerouteToken(
    cfg: Config,
    layer: usize,
    n_experts_in: usize,
    topk_in: usize,
    keep_mask: KeepMask,
    logits: []const f32,
    picks: []u32,
    wts: []f32,
    layer_k2s: []const i32,
    layer_heat: ?[]const u32,
    layer_last_use: ?[]const u32,
    now_clock: u32,
) TokenRouteOutcome {
    const n_experts: usize = @min(n_experts_in, @min(MAX_EXPERTS, @min(logits.len, layer_k2s.len)));
    const k: usize = @min(topk_in, @min(MAX_TOPK, @min(picks.len, wts.len)));
    if (k == 0 or n_experts == 0) return .{};

    // Never touch MTP draft layer (>= 40); return baseline hit/miss counts only if called.
    if (layer >= MTP_LAYER_START or cfg.mode == .off) {
        var hits: u32 = 0;
        var misses: u32 = 0;
        for (0..k) |i| {
            if (isResident(layer_k2s, picks[i])) hits += 1 else misses += 1;
        }
        return .{ .hits = hits, .misses = misses, .swaps = 0, .drops = 0, .eff_k = @intCast(k), .modified = false };
    }

    var active: [MAX_TOPK]bool = @splat(false);
    for (0..k) |i| active[i] = true;

    switch (cfg.mode) {
        .off => unreachable,

        .tie_break => {
            // Canonicalize rank indices sorted descending by original logit so weakest non-resident
            // slots pair with the best resident experts outside top-k first (minimal logit drop).
            var order: [MAX_TOPK]usize = undefined;
            for (0..k) |i| order[i] = i;
            var ii: usize = 1;
            while (ii < k) : (ii += 1) {
                const idx = order[ii];
                const eid = picks[idx];
                const zv = if (eid < n_experts and isAllowedExpert(keep_mask, logits, eid)) logits[eid] else -std.math.inf(f32);
                var jj = ii;
                while (jj > 0) : (jj -= 1) {
                    const peid = picks[order[jj - 1]];
                    const pzv = if (peid < n_experts and isAllowedExpert(keep_mask, logits, peid)) logits[peid] else -std.math.inf(f32);
                    if (zv > pzv or (zv == pzv and eid < peid)) {
                        order[jj] = order[jj - 1];
                    } else break;
                }
                order[jj] = idx;
            }

            var in_topk: [MAX_EXPERTS]bool = @splat(false);
            for (0..k) |i| {
                if (picks[i] < n_experts) in_topk[picks[i]] = true;
            }

            var swaps: u32 = 0;
            var r_rev: usize = k;
            while (r_rev > 0) {
                r_rev -= 1;
                const slot = order[r_rev];
                const cur_e: usize = picks[slot];
                if (isResident(layer_k2s, cur_e)) continue;
                const z_slot: f32 = if (cur_e < n_experts and isAllowedExpert(keep_mask, logits, cur_e)) logits[cur_e] else -std.math.inf(f32);
                if (!std.math.isFinite(z_slot)) continue;
                const threshold: f32 = z_slot - cfg.margin;

                var best_e: ?usize = null;
                var best_z: f32 = -std.math.inf(f32);
                for (0..n_experts) |e| {
                    if (in_topk[e]) continue;
                    if (!isResident(layer_k2s, e)) continue;
                    if (!isAllowedExpert(keep_mask, logits, e)) continue;
                    const ze = logits[e];
                    if (ze >= threshold) {
                        if (best_e == null or ze > best_z or (ze == best_z and e < best_e.?)) {
                            best_e = e;
                            best_z = ze;
                        }
                    }
                }
                if (best_e) |be| {
                    picks[slot] = @intCast(be);
                    in_topk[be] = true;
                    swaps += 1;
                }
            }

            if (swaps > 0) {
                // Sort updated picks[0..k] descending by original logit (smaller index wins ties).
                var si: usize = 1;
                while (si < k) : (si += 1) {
                    const eid = picks[si];
                    const zv = if (eid < n_experts and isAllowedExpert(keep_mask, logits, eid)) logits[eid] else -std.math.inf(f32);
                    var sj = si;
                    while (sj > 0) : (sj -= 1) {
                        const peid = picks[sj - 1];
                        const pzv = if (peid < n_experts and isAllowedExpert(keep_mask, logits, peid)) logits[peid] else -std.math.inf(f32);
                        if (zv > pzv or (zv == pzv and eid < peid)) {
                            picks[sj] = peid;
                        } else break;
                    }
                    picks[sj] = eid;
                }
                renormSoftmaxOriginal(keep_mask, logits, picks, wts, k, &active);
            }

            var hits: u32 = 0;
            var misses: u32 = 0;
            for (0..k) |i| {
                if (isResident(layer_k2s, picks[i])) hits += 1 else misses += 1;
            }
            return .{
                .hits = hits,
                .misses = misses,
                .swaps = swaps,
                .drops = 0,
                .eff_k = @intCast(k),
                .modified = swaps > 0,
            };
        },

        .bonus => {
            var orig_in: [MAX_EXPERTS]bool = @splat(false);
            var max_orig: f32 = -std.math.inf(f32);
            var min_orig: f32 = std.math.inf(f32);
            for (0..k) |i| {
                const e: usize = picks[i];
                if (e < n_experts) {
                    orig_in[e] = true;
                    if (isAllowedExpert(keep_mask, logits, e)) {
                        const z = logits[e];
                        if (z > max_orig) max_orig = z;
                        if (z < min_orig) min_orig = z;
                    }
                }
            }
            const raw_gap: f32 = if (std.math.isFinite(max_orig) and std.math.isFinite(min_orig) and max_orig > min_orig)
                max_orig - min_orig
            else
                0.0;
            const delta_gap: f32 = if (std.math.isFinite(raw_gap)) raw_gap else 0.0;

            var delta_e: [MAX_EXPERTS]f32 = @splat(0.0);
            computeResidentDelta(n_experts, keep_mask, logits, layer_k2s, layer_heat, layer_last_use, now_clock, cfg.use_recency, &delta_e);

            var scores: [MAX_EXPERTS]f32 = undefined;
            for (0..n_experts) |e| {
                if (!isAllowedExpert(keep_mask, logits, e)) {
                    scores[e] = -std.math.inf(f32);
                } else if (delta_e[e] > 0.0) {
                    const z = logits[e];
                    const add_b: f32 = delta_gap * cfg.bonus * delta_e[e];
                    const cand: f32 = if (std.math.isFinite(add_b)) z + add_b else z;
                    scores[e] = if (std.math.isFinite(cand)) cand else std.math.floatMax(f32);
                } else {
                    scores[e] = logits[e];
                }
            }

            // Pick top-k on adjusted scores z' (descending; smaller index breaks ties).
            var used: [MAX_EXPERTS]bool = @splat(false);
            var new_picks: [MAX_TOPK]u32 = undefined;
            var picked_n: usize = 0;
            for (0..k) |_| {
                var best_e: ?usize = null;
                var best_s: f32 = -std.math.inf(f32);
                for (0..n_experts) |e| {
                    if (used[e]) continue;
                    const sc = scores[e];
                    if (!std.math.isFinite(sc)) continue;
                    if (best_e == null or sc > best_s or (sc == best_s and e < best_e.?)) {
                        best_e = e;
                        best_s = sc;
                    }
                }
                if (best_e) |be| {
                    used[be] = true;
                    new_picks[picked_n] = @intCast(be);
                    picked_n += 1;
                } else break;
            }

            if (picked_n < k) {
                // Defensive: fewer than k finite kept experts available; keep original picks untouched.
                var hits: u32 = 0;
                var misses: u32 = 0;
                for (0..k) |i| {
                    if (isResident(layer_k2s, picks[i])) hits += 1 else misses += 1;
                }
                return .{ .hits = hits, .misses = misses, .swaps = 0, .drops = 0, .eff_k = @intCast(k), .modified = false };
            }

            var swaps: u32 = 0;
            for (0..k) |i| {
                if (!orig_in[new_picks[i]]) swaps += 1;
            }
            if (swaps > 0) {
                for (0..k) |i| picks[i] = new_picks[i];
                // Mixing weights ALWAYS use ORIGINAL logits z!
                renormSoftmaxOriginal(keep_mask, logits, picks, wts, k, &active);
            }

            var hits: u32 = 0;
            var misses: u32 = 0;
            for (0..k) |i| {
                if (isResident(layer_k2s, picks[i])) hits += 1 else misses += 1;
            }
            return .{
                .hits = hits,
                .misses = misses,
                .swaps = swaps,
                .drops = 0,
                .eff_k = @intCast(k),
                .modified = swaps > 0,
            };
        },

        .drop => {
            // Rank top-k slots descending by original logit so drop_rank is always exact.
            var order: [MAX_TOPK]usize = undefined;
            for (0..k) |i| order[i] = i;
            var ii: usize = 1;
            while (ii < k) : (ii += 1) {
                const idx = order[ii];
                const eid = picks[idx];
                const zv = if (eid < n_experts and isAllowedExpert(keep_mask, logits, eid)) logits[eid] else -std.math.inf(f32);
                var jj = ii;
                while (jj > 0) : (jj -= 1) {
                    const peid = picks[order[jj - 1]];
                    const pzv = if (peid < n_experts and isAllowedExpert(keep_mask, logits, peid)) logits[peid] else -std.math.inf(f32);
                    if (zv > pzv or (zv == pzv and eid < peid)) {
                        order[jj] = order[jj - 1];
                    } else break;
                }
                order[jj] = idx;
            }

            // Enforce min_k = 1: rank 0 is never dropped.
            const drop_thr: usize = @max(@as(usize, 1), @as(usize, cfg.drop_rank));
            var in_picks: [MAX_EXPERTS]bool = @splat(false);
            for (0..k) |i| {
                if (picks[i] < n_experts) in_picks[picks[i]] = true;
            }

            var drops: u32 = 0;
            var rank: usize = drop_thr;
            while (rank < k) : (rank += 1) {
                const slot = order[rank];
                const cur_e: usize = picks[slot];
                if (isResident(layer_k2s, cur_e)) continue;

                // Substitute a distinct unused resident KEPT expert with weight 0.0 so GPU kernels
                // execute a valid resident slot with zero flash read and zero contribution,
                // while keeping all `picks[0..k]` distinct for demandUnionM2 / planUnionMbSplit.
                // Prefer highest-heat resident expert so we never artificially rescue cold victims.
                var fallback_e: ?usize = null;
                var best_heat: u32 = 0;
                for (0..n_experts) |e| {
                    if (in_picks[e]) continue;
                    if (!isResident(layer_k2s, e)) continue;
                    if (!isAllowedExpert(keep_mask, logits, e)) continue;
                    const h: u32 = if (layer_heat) |lh| (if (e < lh.len) lh[e] else 0) else 0;
                    if (fallback_e == null or h > best_heat or (h == best_heat and e < fallback_e.?)) {
                        fallback_e = e;
                        best_heat = h;
                    }
                }
                if (fallback_e) |fe| {
                    picks[slot] = @intCast(fe);
                    in_picks[fe] = true;
                    active[slot] = false;
                    drops += 1;
                }
            }

            if (drops > 0) {
                renormSoftmaxOriginal(keep_mask, logits, picks, wts, k, &active);
            }

            var hits: u32 = 0;
            var misses: u32 = 0;
            for (0..k) |i| {
                if (!active[i]) continue;
                if (isResident(layer_k2s, picks[i])) hits += 1 else misses += 1;
            }
            return .{
                .hits = hits,
                .misses = misses,
                .swaps = 0,
                .drops = drops,
                .eff_k = @intCast(k - drops),
                .modified = drops > 0,
            };
        },
    }
}

pub const HalfHitRates = struct {
    early_hits: u64 = 0,
    early_total: u64 = 0,
    late_hits: u64 = 0,
    late_total: u64 = 0,

    pub fn earlyPct(self: HalfHitRates) f64 {
        if (self.early_total == 0) return 0.0;
        return 100.0 * @as(f64, @floatFromInt(self.early_hits)) / @as(f64, @floatFromInt(self.early_total));
    }

    pub fn latePct(self: HalfHitRates) f64 {
        if (self.late_total == 0) return 0.0;
        return 100.0 * @as(f64, @floatFromInt(self.late_hits)) / @as(f64, @floatFromInt(self.late_total));
    }
};

/// Per-run counters with exact early-half vs late-half cache hit tracking (bounded O(1) memory)
/// and guaranteed short-run flushing.
pub const CacheRouteStats = struct {
    const HIST_CAP: usize = 4096;
    const Bucket = struct {
        hits: u64 = 0,
        total: u64 = 0,
    };

    tokens: u64 = 0,
    steps: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    flash_bytes: u64 = 0,
    flash_wait_ns: u64 = 0,
    /// Synchronous/asynchronous `waitBgPrefetch()` wall time, tracked strictly apart from `flash_wait_ns`.
    drain_wait_ns: u64 = 0,
    swaps: u64 = 0,
    drops: u64 = 0,
    eff_k_sum: u64 = 0,
    route_calls: u64 = 0,
    flushed: bool = false,

    hist: [HIST_CAP]Bucket = @splat(.{}),
    hist_len: usize = 0,
    bucket_stride: u32 = 1,
    cur_bucket_toks: u32 = 0,
    cur_bucket_hits: u64 = 0,
    cur_bucket_total: u64 = 0,

    pub fn reset(self: *CacheRouteStats) void {
        self.* = .{};
    }

    fn pushBucket(self: *CacheRouteStats, b_hits: u64, b_total: u64) void {
        self.hist[self.hist_len] = .{ .hits = b_hits, .total = b_total };
        self.hist_len += 1;
        if (self.hist_len == HIST_CAP) {
            // Coalesce adjacent equal-weight pairs immediately once full so every committed
            // bucket always represents exactly `bucket_stride` tokens (zero midpoint skew).
            for (0..HIST_CAP / 2) |i| {
                self.hist[i] = .{
                    .hits = self.hist[i * 2].hits +| self.hist[i * 2 + 1].hits,
                    .total = self.hist[i * 2].total +| self.hist[i * 2 + 1].total,
                };
            }
            self.hist_len = HIST_CAP / 2;
            self.bucket_stride *|= 2;
        }
    }

    /// Record one completed forward step (`n_tok` tokens routed across all main layers).
    /// `step_flash_wait_ns` is demand flash I/O wait ONLY; `step_drain_wait_ns` is `waitBgPrefetch()`
    /// duration ONLY (never folded into `step_flash_wait_ns`).
    pub fn recordStep(
        self: *CacheRouteStats,
        n_tok: u32,
        step_hits: u32,
        step_misses: u32,
        step_swaps: u32,
        step_drops: u32,
        step_eff_k_sum: u32,
        step_route_calls: u32,
        step_flash_bytes: u64,
        step_flash_wait_ns: u64,
        step_drain_wait_ns: u64,
    ) void {
        if (n_tok == 0) return;
        self.tokens += n_tok;
        self.steps += 1;
        self.hits += step_hits;
        self.misses += step_misses;
        self.swaps += step_swaps;
        self.drops += step_drops;
        self.eff_k_sum += step_eff_k_sum;
        self.route_calls += step_route_calls;
        self.flash_bytes += step_flash_bytes;
        self.flash_wait_ns += step_flash_wait_ns;
        self.drain_wait_ns += step_drain_wait_ns;
        self.flushed = false;

        // Distribute step hits/total across `n_tok` chronological entries in `hist`.
        const step_total: u32 = step_hits + step_misses;
        var rem_h: u32 = step_hits;
        var rem_t: u32 = step_total;
        var rem_n: u32 = n_tok;
        while (rem_n > 0) : (rem_n -= 1) {
            const take_h: u32 = rem_h / rem_n;
            const take_t: u32 = rem_t / rem_n;
            rem_h -= take_h;
            rem_t -= take_t;
            self.cur_bucket_hits +|= take_h;
            self.cur_bucket_total +|= take_t;
            self.cur_bucket_toks += 1;
            if (self.cur_bucket_toks >= self.bucket_stride) {
                self.pushBucket(self.cur_bucket_hits, self.cur_bucket_total);
                self.cur_bucket_hits = 0;
                self.cur_bucket_total = 0;
                self.cur_bucket_toks = 0;
            }
        }
    }

    pub fn halfHitRates(self: *const CacheRouteStats) HalfHitRates {
        var total_buckets: usize = self.hist_len;
        const has_tail = (self.cur_bucket_toks > 0);
        if (has_tail) total_buckets += 1;
        if (total_buckets == 0) return .{};

        var out: HalfHitRates = .{};
        if (total_buckets == 1) {
            const b = if (self.hist_len == 1) self.hist[0] else Bucket{ .hits = self.cur_bucket_hits, .total = self.cur_bucket_total };
            out.early_hits = b.hits;
            out.early_total = b.total;
            return out;
        }

        const mid: usize = total_buckets / 2;
        for (0..total_buckets) |i| {
            const b = if (i < self.hist_len) self.hist[i] else Bucket{ .hits = self.cur_bucket_hits, .total = self.cur_bucket_total };
            if (i < mid) {
                out.early_hits += b.hits;
                out.early_total += b.total;
            } else {
                out.late_hits += b.hits;
                out.late_total += b.total;
            }
        }
        return out;
    }

    pub fn avgEffK(self: *const CacheRouteStats) f64 {
        if (self.route_calls == 0) return 0.0;
        return @as(f64, @floatFromInt(self.eff_k_sum)) / @as(f64, @floatFromInt(self.route_calls));
    }

    pub fn formatSummary(self: *const CacheRouteStats, cfg: Config, buf: []u8) []const u8 {
        const tok_f: f64 = if (self.tokens > 0) @floatFromInt(self.tokens) else 1.0;
        const step_f: f64 = if (self.steps > 0) @floatFromInt(self.steps) else 1.0;
        const total_hm: u64 = self.hits + self.misses;
        const hit_pct: f64 = if (total_hm > 0)
            100.0 * @as(f64, @floatFromInt(self.hits)) / @as(f64, @floatFromInt(total_hm))
        else
            0.0;
        const halves = self.halfHitRates();
        const flash_kb_per_tok: f64 = @as(f64, @floatFromInt(self.flash_bytes)) / 1024.0 / tok_f;
        const flash_wait_ms: f64 = @as(f64, @floatFromInt(self.flash_wait_ns)) / 1e6;
        const flash_wait_ms_per_step: f64 = flash_wait_ms / step_f;
        const drain_wait_ms: f64 = @as(f64, @floatFromInt(self.drain_wait_ns)) / 1e6;
        const drain_wait_ms_per_step: f64 = drain_wait_ms / step_f;
        return std.fmt.bufPrint(
            buf,
            "VK_CACHE_ROUTE mode={s} pf_drain_sync={d} margin={d:.2} bonus={d:.2} recency={d} drop_rank={d} tokens={d} steps={d} hits_per_tok={d:.2} misses_per_tok={d:.2} hit_rate={d:.2}% early_hit_rate={d:.2}% ({d}/{d}) late_hit_rate={d:.2}% ({d}/{d}) flash_bytes_per_tok={d:.0} flash_kb_per_tok={d:.1} flash_wait_ms={d:.2} flash_wait_ms_per_step={d:.2} drain_wait_ms={d:.2} drain_wait_ms_per_step={d:.2} swaps_per_tok={d:.2} drops_per_tok={d:.2} avg_eff_k={d:.2}\n",
            .{
                cfg.mode.name(),
                @intFromBool(cfg.pf_drain_sync),
                cfg.margin,
                cfg.bonus,
                @intFromBool(cfg.use_recency),
                cfg.drop_rank,
                self.tokens,
                self.steps,
                @as(f64, @floatFromInt(self.hits)) / tok_f,
                @as(f64, @floatFromInt(self.misses)) / tok_f,
                hit_pct,
                halves.earlyPct(),
                halves.early_hits,
                halves.early_total,
                halves.latePct(),
                halves.late_hits,
                halves.late_total,
                @as(f64, @floatFromInt(self.flash_bytes)) / tok_f,
                flash_kb_per_tok,
                flash_wait_ms,
                flash_wait_ms_per_step,
                drain_wait_ms,
                drain_wait_ms_per_step,
                @as(f64, @floatFromInt(self.swaps)) / tok_f,
                @as(f64, @floatFromInt(self.drops)) / tok_f,
                self.avgEffK(),
            },
        ) catch "VK_CACHE_ROUTE format_overflow\n";
    }

    /// Print summary if any tokens were recorded and not yet flushed (always works on short runs too).
    pub fn flush(self: *CacheRouteStats, cfg: Config) bool {
        if (self.tokens == 0 or self.flushed) return false;
        var buf: [1024]u8 = undefined;
        const line = self.formatSummary(cfg, &buf);
        std.debug.print("{s}", .{line});
        self.flushed = true;
        return true;
    }

    /// Flush summary if pending, then reset counters for the next turn/run.
    pub fn flushAndReset(self: *CacheRouteStats, cfg: Config) bool {
        const did = self.flush(cfg);
        self.reset();
        return did;
    }
};

// ============================ Host Unit Tests ============================

fn makeTopKMasked(keep_mask: KeepMask, logits: []const f32, picks: []u32, wts: []f32, k: usize) void {
    var used: [MAX_EXPERTS]bool = @splat(false);
    var active: [MAX_TOPK]bool = @splat(false);
    for (0..k) |t| {
        var best_e: usize = 0;
        var best_z: f32 = -std.math.inf(f32);
        for (0..logits.len) |e| {
            if (used[e]) continue;
            if (!isKept(keep_mask, e)) continue;
            if (logits[e] > best_z or (logits[e] == best_z and e < best_e)) {
                best_z = logits[e];
                best_e = e;
            }
        }
        used[best_e] = true;
        picks[t] = @intCast(best_e);
        active[t] = true;
    }
    renormSoftmaxOriginal(keep_mask, logits, picks, wts, k, &active);
}

fn makeTopK(logits: []const f32, picks: []u32, wts: []f32, k: usize) void {
    makeTopKMasked(keep_all, logits, picks, wts, k);
}

test "off mode is bit-exact passthrough and preserves shared expert" {
    var logits: [16]f32 = .{ 4.0, 3.8, 3.5, 3.2, 3.1, 3.0, 2.9, 2.8, 2.75, 1.0, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0 };
    var picks: [9]u32 = undefined;
    var wts: [9]f32 = undefined;
    makeTopK(&logits, picks[0..8], wts[0..8], 8);
    picks[8] = 16; // shared expert sentinel
    wts[8] = 0.777; // shared expert weight

    const orig_picks = picks;
    const orig_wts = wts;

    var k2s: [16]i32 = @splat(-1);
    k2s[8] = 10; // resident just outside top-8
    k2s[0] = 0;

    const out = rerouteToken(.{ .mode = .off, .stats_on = true }, 5, 16, 8, keep_all, &logits, &picks, &wts, &k2s, null, null, 0);
    try std.testing.expect(!out.modified);
    try std.testing.expectEqual(@as(u32, 1), out.hits);
    try std.testing.expectEqual(@as(u32, 7), out.misses);
    try std.testing.expectEqual(@as(u32, 0), out.swaps);
    try std.testing.expectEqual(@as(u32, 8), out.eff_k);
    try std.testing.expectEqualSlices(u32, &orig_picks, &picks);
    try std.testing.expectEqualSlices(f32, &orig_wts, &wts);
}

test "tie_break respects margin boundary, no duplicates, keep-mask, and original-logit softmax renorm" {
    // Top-8 are experts 0..7 with logits 5.0..2.2; expert 8 (resident) has logit 2.12 (gap 0.08 from rank 7 = 2.20).
    // Expert 9 (resident) has logit 1.95 (gap 0.35 from rank 6 = 2.30).
    // Expert 10 (resident) is masked (-inf) -> must never be selected.
    var logits: [16]f32 = .{
        5.0, 4.0, 3.5, 3.0, 2.8, 2.5, 2.30, 2.20,
        2.12, 1.95, -std.math.inf(f32), 0.0, 0.0, 0.0, 0.0, 0.0,
    };
    var k2s: [16]i32 = @splat(-1);
    // Experts 0..5 resident; 6 and 7 non-resident; 8, 9, 10 resident outside top-8.
    for (0..6) |i| k2s[i] = @intCast(i);
    k2s[8] = 20;
    k2s[9] = 21;
    k2s[10] = 22;

    // Case 1: margin = 0.05 -> gap 0.08 > 0.05 -> NO swap!
    {
        var picks: [9]u32 = undefined;
        var wts: [9]f32 = undefined;
        makeTopK(&logits, picks[0..8], wts[0..8], 8);
        picks[8] = 256;
        wts[8] = 0.42;
        const orig_picks = picks;
        const orig_wts = wts;

        const out = rerouteToken(.{ .mode = .tie_break, .margin = 0.05 }, 3, 16, 8, keep_all, &logits, &picks, &wts, &k2s, null, null, 0);
        try std.testing.expect(!out.modified);
        try std.testing.expectEqual(@as(u32, 0), out.swaps);
        try std.testing.expectEqual(@as(u32, 6), out.hits);
        try std.testing.expectEqual(@as(u32, 2), out.misses);
        try std.testing.expectEqualSlices(u32, &orig_picks, &picks);
        try std.testing.expectEqualSlices(f32, &orig_wts, &wts);
    }

    // Case 2: margin = 0.10 -> gap 0.08 <= 0.10 -> swaps rank 7 (eid 7) with eid 8; rank 6 (2.30) vs eid 9 (1.95) gap 0.35 > 0.10 -> no swap.
    {
        var picks: [9]u32 = undefined;
        var wts: [9]f32 = undefined;
        makeTopK(&logits, picks[0..8], wts[0..8], 8);
        picks[8] = 256;
        wts[8] = 0.42;

        const out = rerouteToken(.{ .mode = .tie_break, .margin = 0.10 }, 3, 16, 8, keep_all, &logits, &picks, &wts, &k2s, null, null, 0);
        try std.testing.expect(out.modified);
        try std.testing.expectEqual(@as(u32, 1), out.swaps);
        try std.testing.expectEqual(@as(u32, 7), out.hits);
        try std.testing.expectEqual(@as(u32, 1), out.misses);
        try std.testing.expectEqual(@as(u32, 8), picks[7]);
        try std.testing.expectEqual(@as(u32, 6), picks[6]);
        // Shared expert untouched
        try std.testing.expectEqual(@as(u32, 256), picks[8]);
        try std.testing.expectApproxEqAbs(@as(f32, 0.42), wts[8], 1e-6);

        // Verify exact renormalised softmax over ORIGINAL logits of chosen 8 experts
        var sum_w: f32 = 0.0;
        var sum_e: f32 = 0.0;
        for (0..8) |i| {
            sum_w += wts[i];
            sum_e += @exp(logits[picks[i]] - logits[0]);
        }
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum_w, 1e-5);
        for (0..8) |i| {
            const expected_w = @exp(logits[picks[i]] - logits[0]) / sum_e;
            try std.testing.expectApproxEqAbs(expected_w, wts[i], 1e-5);
        }
    }
}

test "bonus mode follows CECAR formula z'=z+Delta*b*delta_e and renormalises on original logits" {
    // Top-4: experts 0..3 with logits 6.0, 4.0, 3.0, 2.0 -> Delta = 6.0 - 2.0 = 4.0.
    // Outside top-4: expert 4 (resident, hot & recent, logit 1.5) and expert 5 (resident, cold & stale, logit 1.6).
    var logits: [8]f32 = .{ 6.0, 4.0, 3.0, 2.0, 1.5, 1.6, 0.5, -std.math.inf(f32) };
    var k2s: [8]i32 = .{ 0, 1, 2, -1, 4, 5, -1, 7 }; // expert 3 is non-resident; 4,5,7 resident (7 masked!)
    var heat: [8]u32 = .{ 100 << 16, 100 << 16, 100 << 16, 0, 100 << 16, 1 << 16, 0, 100 << 16 };
    var last_use: [8]u32 = .{ 100, 100, 100, 0, 100, 1, 0, 100 };

    // With recency=true, b=0.25 -> Delta*b = 1.0.
    // Expert 4: h_norm=1.0, r_norm=1.0 -> delta_e=1.0 -> z'[4] = 1.5 + 1.0 = 2.5 > 2.0 (beats non-res expert 3!)
    // Expert 5: h_norm=0.01, r_norm=1/(1+99/32)=0.244 -> delta_e=0.127 -> z'[5] = 1.6 + 0.127 = 1.727 < 2.0!
    // Expert 7: -inf -> stays -inf despite high heat/recency!
    var picks: [5]u32 = undefined;
    var wts: [5]f32 = undefined;
    makeTopK(&logits, picks[0..4], wts[0..4], 4);
    picks[4] = 8;
    wts[4] = 0.61;

    const out = rerouteToken(
        .{ .mode = .bonus, .bonus = 0.25, .use_recency = true },
        10,
        8,
        4,
        keep_all,
        &logits,
        &picks,
        &wts,
        &k2s,
        &heat,
        &last_use,
        100,
    );
    try std.testing.expect(out.modified);
    try std.testing.expectEqual(@as(u32, 1), out.swaps);
    try std.testing.expectEqual(@as(u32, 4), out.hits);
    try std.testing.expectEqual(@as(u32, 0), out.misses);
    // Expert 4 entered top-4, expert 3 was replaced, expert 5 and masked 7 did not enter.
    var has_4 = false;
    var has_7 = false;
    for (0..4) |i| {
        if (picks[i] == 4) has_4 = true;
        if (picks[i] == 7) has_7 = true;
    }
    try std.testing.expect(has_4);
    try std.testing.expect(!has_7);
    // Shared expert untouched
    try std.testing.expectEqual(@as(u32, 8), picks[4]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.61), wts[4], 1e-6);

    // Mixing weights MUST use ORIGINAL logits (not z'!)
    var sum_e: f32 = 0.0;
    for (0..4) |i| sum_e += @exp(logits[picks[i]] - logits[0]);
    for (0..4) |i| {
        const expected = @exp(logits[picks[i]] - logits[0]) / sum_e;
        try std.testing.expectApproxEqAbs(expected, wts[i], 1e-5);
    }

    // With recency=false (uniform bonus), expert 5 (1.6 + 1.0 = 2.6) beats expert 4 (1.5 + 1.0 = 2.5)!
    makeTopK(&logits, picks[0..4], wts[0..4], 4);
    const out_u = rerouteToken(
        .{ .mode = .bonus, .bonus = 0.25, .use_recency = false },
        10,
        8,
        4,
        keep_all,
        &logits,
        &picks,
        &wts,
        &k2s,
        &heat,
        &last_use,
        100,
    );
    try std.testing.expect(out_u.modified);
    var has_5 = false;
    for (0..4) |i| if (picks[i] == 5) {
        has_5 = true;
    };
    try std.testing.expect(has_5);
}

test "drop mode drops non-resident ranks >= drop_rank with zero-miss distinct resident fallback and renorm" {
    var logits: [16]f32 = .{
        6.0, 5.0, 4.0, 3.0, 2.5, 2.0, 1.5, 1.0,
        0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2,
    };
    var k2s: [16]i32 = @splat(-1);
    // Top-6 (0..5) resident; ranks 6 & 7 (experts 6 & 7) non-resident; experts 10 & 12 resident unused.
    for (0..6) |i| k2s[i] = @intCast(i);
    k2s[10] = 30;
    k2s[12] = 31;
    var heat: [16]u32 = @splat(1 << 16);
    heat[12] = 50 << 16;
    heat[10] = 20 << 16;

    var picks: [9]u32 = undefined;
    var wts: [9]f32 = undefined;
    makeTopK(&logits, picks[0..8], wts[0..8], 8);
    picks[8] = 256;
    wts[8] = 0.88;

    const out = rerouteToken(.{ .mode = .drop, .drop_rank = 6 }, 12, 16, 8, keep_all, &logits, &picks, &wts, &k2s, &heat, null, 0);
    try std.testing.expect(out.modified);
    try std.testing.expectEqual(@as(u32, 2), out.drops);
    try std.testing.expectEqual(@as(u32, 6), out.eff_k);
    try std.testing.expectEqual(@as(u32, 6), out.hits);
    try std.testing.expectEqual(@as(u32, 0), out.misses);

    // Every single slot in picks[0..8] MUST be resident (zero flash misses!) and distinct!
    var seen: [16]bool = @splat(false);
    for (0..8) |i| {
        try std.testing.expect(k2s[picks[i]] >= 0);
        try std.testing.expect(!seen[picks[i]]);
        seen[picks[i]] = true;
    }
    // Dropped slots 6 & 7 MUST have weight 0.0, surviving 0..5 MUST sum to 1.0 on original logits!
    try std.testing.expectEqual(@as(f32, 0.0), wts[6]);
    try std.testing.expectEqual(@as(f32, 0.0), wts[7]);
    var sum_w: f32 = 0.0;
    var sum_e: f32 = 0.0;
    for (0..6) |i| {
        sum_w += wts[i];
        sum_e += @exp(logits[picks[i]] - logits[0]);
    }
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum_w, 1e-5);
    for (0..6) |i| {
        try std.testing.expectApproxEqAbs(@exp(logits[picks[i]] - logits[0]) / sum_e, wts[i], 1e-5);
    }
    // Shared expert untouched
    try std.testing.expectEqual(@as(u32, 256), picks[8]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.88), wts[8], 1e-6);

    // Verify min_k = 1: even if drop_rank=0 and rank 0 is non-resident, rank 0 is NEVER dropped!
    var k2s_none: [16]i32 = @splat(-1);
    for (8..16) |i| k2s_none[i] = @intCast(i);
    makeTopK(&logits, picks[0..8], wts[0..8], 8);
    const out_min = rerouteToken(.{ .mode = .drop, .drop_rank = 0 }, 12, 16, 8, keep_all, &logits, &picks, &wts, &k2s_none, null, null, 0);
    try std.testing.expectEqual(@as(u32, 1), out_min.eff_k);
    try std.testing.expectEqual(@as(u32, 7), out_min.drops);
    try std.testing.expectEqual(@as(u32, 0), picks[0]);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), wts[0], 1e-6);
}

test "pruned keep-mask excludes absent experts across all three modes (tie_break, bonus, drop)" {
    // Realistic 256-expert pruned layer using PR #51's exact bitmask layout (`keep: [8]u32`, bit e in word e/32).
    // Prune experts across all 8 words, including:
    //   - pruned experts with `-inf` logits (e.g. eids 40, 120)
    //   - pruned experts with VERY HIGH finite raw `b_rlog` logits AND marked resident with max heat/recency
    //     (e.g. eids 8, 33, 65, 97, 200) to guarantee `cache_routing` enforces `keep_mask` even when GPU
    //     `route_topk` only masked in registers and left `b_rlog` untouched!
    var keep: KeepMask = keep_all;
    const pruned_hi_finite = [_]usize{ 8, 33, 65, 97, 131, 200, 255 };
    const pruned_neg_inf = [_]usize{ 12, 40, 120, 180, 240 };
    for (pruned_hi_finite) |e| keep[e >> 5] &= ~(@as(u32, 1) << @intCast(e & 31));
    for (pruned_neg_inf) |e| keep[e >> 5] &= ~(@as(u32, 1) << @intCast(e & 31));

    var logits: [256]f32 = @splat(-2.0);
    // Kept top-8 experts: 0..5 (resident) and 6, 7 (non-resident misses with logits 2.30, 2.20).
    logits[0] = 5.5;
    logits[1] = 4.6;
    logits[2] = 4.0;
    logits[3] = 3.4;
    logits[4] = 3.0;
    logits[5] = 2.6;
    logits[6] = 2.30;
    logits[7] = 2.20;
    // Legitimate kept resident swap/fallback candidates outside top-8:
    logits[10] = 2.15; // gap 0.05 from rank 7 (2.20)
    logits[11] = 2.05; // gap 0.25 from rank 6 (2.30)
    logits[70] = 1.90;
    logits[150] = 1.80;

    // Adversarial pruned experts: huge finite logits (higher than top-1!) and -inf logits.
    for (pruned_hi_finite) |e| logits[e] = 9.9;
    for (pruned_neg_inf) |e| logits[e] = -std.math.inf(f32);

    var k2s: [256]i32 = @splat(-1);
    for (0..6) |i| k2s[i] = @intCast(i);
    k2s[10] = 100;
    k2s[11] = 101;
    k2s[70] = 102;
    k2s[150] = 103;
    // Even if pruned experts somehow had resident slots + max heat + freshest recency, keep_mask MUST block them!
    var heat: [256]u32 = @splat(1 << 16);
    var last_use: [256]u32 = @splat(10);
    for (pruned_hi_finite, 0..) |e, idx| {
        k2s[e] = @intCast(200 + idx);
        heat[e] = 999 << 16;
        last_use[e] = 500;
    }
    for (pruned_neg_inf, 0..) |e, idx| {
        k2s[e] = @intCast(220 + idx);
        heat[e] = 999 << 16;
        last_use[e] = 500;
    }
    heat[10] = 80 << 16;
    heat[11] = 60 << 16;
    heat[70] = 40 << 16;
    heat[150] = 20 << 16;
    last_use[10] = 500;
    last_use[11] = 500;
    last_use[70] = 490;
    last_use[150] = 480;

    // Test all three modes (including both bonus recency=true and recency=false).
    const configs = [_]Config{
        .{ .mode = .tie_break, .margin = 0.30 },
        .{ .mode = .bonus, .bonus = 0.35, .use_recency = true },
        .{ .mode = .bonus, .bonus = 0.35, .use_recency = false },
        .{ .mode = .drop, .drop_rank = 6 },
    };

    for (configs) |cfg| {
        var picks: [9]u32 = undefined;
        var wts: [9]f32 = undefined;
        makeTopKMasked(keep, &logits, picks[0..8], wts[0..8], 8);
        picks[8] = 256;
        wts[8] = 0.73;

        const out = rerouteToken(cfg, 7, 256, 8, keep, &logits, &picks, &wts, &k2s, &heat, &last_use, 500);
        try std.testing.expect(out.modified);
        if (cfg.mode == .drop) {
            try std.testing.expectEqual(@as(u32, 2), out.drops);
            try std.testing.expectEqual(@as(u32, 6), out.eff_k);
        } else {
            try std.testing.expect(out.swaps >= 1);
            try std.testing.expectEqual(@as(u32, 8), out.eff_k);
        }

        // Verify: NO pruned/unkept expert is ever picked, swapped in, or used as a zero-weight drop substitute;
        // all picks[0..8] are distinct; weights are finite and renormalise cleanly to 1.0.
        var seen: [256]bool = @splat(false);
        var sum_w: f32 = 0.0;
        for (0..8) |i| {
            const eid: usize = picks[i];
            try std.testing.expect(eid < 256);
            try std.testing.expect(isKept(keep, eid));
            try std.testing.expect(isValidLogit(logits[eid]));
            try std.testing.expect(!seen[eid]);
            seen[eid] = true;
            try std.testing.expect(std.math.isFinite(wts[i]));
            try std.testing.expect(wts[i] >= 0.0);
            sum_w += wts[i];
        }
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum_w, 1e-5);
        if (cfg.mode == .drop) {
            try std.testing.expectEqual(@as(f32, 0.0), wts[6]);
            try std.testing.expectEqual(@as(f32, 0.0), wts[7]);
            try std.testing.expect(k2s[picks[6]] >= 0);
            try std.testing.expect(k2s[picks[7]] >= 0);
        }
        // Shared expert untouched
        try std.testing.expectEqual(@as(u32, 256), picks[8]);
        try std.testing.expectApproxEqAbs(@as(f32, 0.73), wts[8], 1e-6);
    }
}

test "MTP layer 40 is strictly untouched in all modes" {
    var logits: [16]f32 = .{ 5.0, 4.0, 3.0, 2.0, 1.95, 1.0, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0, -0.1, -0.2, -0.3, -0.4 };
    var k2s: [16]i32 = @splat(0);
    k2s[3] = -1; // rank 3 non-resident

    inline for (.{ Mode.tie_break, Mode.bonus, Mode.drop }) |m| {
        var picks: [5]u32 = undefined;
        var wts: [5]f32 = undefined;
        makeTopK(&logits, picks[0..4], wts[0..4], 4);
        picks[4] = 256;
        wts[4] = 0.5;
        const orig_p = picks;
        const orig_w = wts;

        const out = rerouteToken(.{ .mode = m, .margin = 1.0, .bonus = 1.0, .drop_rank = 1 }, 40, 16, 4, keep_all, &logits, &picks, &wts, &k2s, null, null, 0);
        try std.testing.expect(!out.modified);
        try std.testing.expectEqual(@as(u32, 0), out.swaps);
        try std.testing.expectEqual(@as(u32, 0), out.drops);
        try std.testing.expectEqualSlices(u32, &orig_p, &picks);
        try std.testing.expectEqualSlices(f32, &orig_w, &wts);
    }
}

test "CacheRouteStats separates drain_wait_ms from flash_wait_ms, parses pf_drain_sync, and tracks coalescing" {
    // Independent TF_VK_PF_DRAIN_SYNC parsing:
    const cfg_default = Config.parseValues(null, null, null, null, null, null, null);
    try std.testing.expectEqual(Mode.off, cfg_default.mode);
    try std.testing.expect(!cfg_default.pf_drain_sync);
    try std.testing.expect(!cfg_default.shouldTrack());

    const cfg_base_drain = Config.parseValues("off", null, null, null, null, null, "1");
    try std.testing.expectEqual(Mode.off, cfg_base_drain.mode);
    try std.testing.expect(!cfg_base_drain.isEnabled());
    try std.testing.expect(cfg_base_drain.pf_drain_sync);
    try std.testing.expect(cfg_base_drain.shouldTrack());

    const cfg_auto_drain = Config.parseValues("tie_break", "0.2", "0.25", "1", "6", null, null);
    try std.testing.expectEqual(Mode.tie_break, cfg_auto_drain.mode);
    try std.testing.expect(cfg_auto_drain.pf_drain_sync);
    try std.testing.expectApproxEqAbs(@as(f32, 0.2), cfg_auto_drain.margin, 1e-6);

    const cfg_override_off = Config.parseValues("tie_break", "0.2", null, null, null, null, "0");
    try std.testing.expectEqual(Mode.tie_break, cfg_override_off.mode);
    try std.testing.expect(!cfg_override_off.pf_drain_sync);

    // 1-token short run MUST flush immediately and print drain_wait_ms apart from flash_wait_ms.
    var st = CacheRouteStats{};
    st.recordStep(1, 300, 20, 5, 0, 320, 40, 640 * 1024, 12_500_000, 3_250_000);
    var buf: [1024]u8 = undefined;
    const line1 = st.formatSummary(cfg_auto_drain, &buf);
    try std.testing.expect(std.mem.indexOf(u8, line1, "VK_CACHE_ROUTE mode=tie_break pf_drain_sync=1") != null);
    try std.testing.expect(std.mem.indexOf(u8, line1, "tokens=1 steps=1") != null);
    try std.testing.expect(std.mem.indexOf(u8, line1, "early_hit_rate=93.75%") != null);
    try std.testing.expect(std.mem.indexOf(u8, line1, "flash_wait_ms=12.50 flash_wait_ms_per_step=12.50") != null);
    try std.testing.expect(std.mem.indexOf(u8, line1, "drain_wait_ms=3.25 drain_wait_ms_per_step=3.25") != null);
    try std.testing.expect(st.flush(cfg_auto_drain));
    try std.testing.expect(!st.flush(cfg_auto_drain)); // idempotent once flushed

    // Baseline mode=off with pf_drain_sync=1 also formats separate drain_wait_ms and flash_wait_ms cleanly.
    st.reset();
    st.recordStep(2, 580, 60, 0, 0, 640, 80, 1200 * 1024, 20_000_000, 4_500_000);
    st.recordStep(2, 600, 40, 0, 0, 640, 80, 800 * 1024, 10_000_000, 1_500_000);
    const line_base = st.formatSummary(cfg_base_drain, &buf);
    try std.testing.expect(std.mem.indexOf(u8, line_base, "VK_CACHE_ROUTE mode=off pf_drain_sync=1") != null);
    try std.testing.expect(std.mem.indexOf(u8, line_base, "flash_wait_ms=30.00 flash_wait_ms_per_step=15.00") != null);
    try std.testing.expect(std.mem.indexOf(u8, line_base, "drain_wait_ms=6.00 drain_wait_ms_per_step=3.00") != null);

    // Reset and simulate cache-lock drift: early 10 tokens at 50% hit rate, late 10 tokens at 90% hit rate.
    st.reset();
    for (0..10) |_| st.recordStep(1, 160, 160, 2, 0, 320, 40, 512 * 1024, 10_000_000, 1_000_000);
    for (0..10) |_| st.recordStep(1, 288, 32, 1, 0, 320, 40, 128 * 1024, 2_000_000, 500_000);
    const halves = st.halfHitRates();
    try std.testing.expectApproxEqAbs(@as(f64, 50.0), halves.earlyPct(), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f64, 90.0), halves.latePct(), 1e-4);
    try std.testing.expectEqual(@as(u64, 1600), halves.early_hits);
    try std.testing.expectEqual(@as(u64, 2880), halves.late_hits);
    try std.testing.expectEqual(@as(u64, 120_000_000), st.flash_wait_ns);
    try std.testing.expectEqual(@as(u64, 15_000_000), st.drain_wait_ns);

    // Coalescing stress test (> 4096 tokens): first 2500 at 60%, last 2500 at 80%.
    st.reset();
    for (0..2500) |_| st.recordStep(1, 60, 40, 0, 0, 320, 40, 0, 0, 0);
    for (0..2500) |_| st.recordStep(1, 80, 20, 0, 0, 320, 40, 0, 0, 0);
    const h_long = st.halfHitRates();
    try std.testing.expectEqual(@as(u32, 2), st.bucket_stride);
    try std.testing.expectEqual(@as(usize, 2500), st.hist_len);
    try std.testing.expectApproxEqAbs(@as(f64, 60.0), h_long.earlyPct(), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 80.0), h_long.latePct(), 1e-6);
}

test "adversarial edge cases: all -inf logits, extreme delta_gap overflow, and drop with < k resident experts" {
    // 1) All -inf logits: zero NaN in any mode
    {
        var logits: [8]f32 = @splat(-std.math.inf(f32));
        var k2s: [8]i32 = .{ 0, 1, -1, -1, -1, -1, -1, -1 };
        inline for (.{ Mode.tie_break, Mode.bonus, Mode.drop }) |m| {
            var picks: [5]u32 = .{ 0, 1, 2, 3, 8 };
            var wts: [5]f32 = .{ 0.25, 0.25, 0.25, 0.25, 0.5 };
            const out = rerouteToken(.{ .mode = m, .margin = 0.5, .bonus = 0.5, .drop_rank = 1 }, 2, 8, 4, keep_all, &logits, &picks, &wts, &k2s, null, null, 1);
            try std.testing.expect(!out.modified);
            for (0..5) |i| try std.testing.expect(std.math.isFinite(wts[i]));
        }
    }

    // 2) Extreme finite logits where max_orig - min_orig overflows f32 -> bonus mode stays finite
    {
        var logits: [8]f32 = .{ 3.0e38, 1.0e38, 0.0, -3.0e38, -2.0e38, -2.5e38, -2.8e38, -2.9e38 };
        var k2s: [8]i32 = .{ 0, 1, 2, -1, 4, -1, -1, -1 };
        var picks: [5]u32 = undefined;
        var wts: [5]f32 = undefined;
        makeTopK(&logits, picks[0..4], wts[0..4], 4);
        picks[4] = 8;
        wts[4] = 0.5;
        const out = rerouteToken(.{ .mode = .bonus, .bonus = 0.5, .use_recency = false }, 2, 8, 4, keep_all, &logits, &picks, &wts, &k2s, null, null, 1);
        _ = out;
        for (0..5) |i| try std.testing.expect(std.math.isFinite(wts[i]));
    }

    // 3) Drop mode with fewer than k resident experts (only 2 resident total out of 8, k=4, drop_rank=1):
    // must never introduce duplicate eids or drop slots without a distinct unused resident fallback.
    {
        var logits: [8]f32 = .{ 5.0, 4.0, 3.0, 2.0, 1.5, 1.0, 0.5, 0.1 };
        var k2s: [8]i32 = .{ 0, -1, -1, -1, 4, -1, -1, -1 }; // only experts 0 and 4 are resident
        var picks: [5]u32 = undefined;
        var wts: [5]f32 = undefined;
        makeTopK(&logits, picks[0..4], wts[0..4], 4);
        picks[4] = 8;
        wts[4] = 0.7;
        const out = rerouteToken(.{ .mode = .drop, .drop_rank = 1 }, 2, 8, 4, keep_all, &logits, &picks, &wts, &k2s, null, null, 1);
        // Only 1 unused resident expert (eid 4) exists, so exactly 1 slot can be dropped cleanly.
        try std.testing.expectEqual(@as(u32, 1), out.drops);
        try std.testing.expectEqual(@as(u32, 3), out.eff_k);
        var seen: [8]bool = @splat(false);
        for (0..4) |i| {
            try std.testing.expect(!seen[picks[i]]);
            seen[picks[i]] = true;
            try std.testing.expect(std.math.isFinite(wts[i]));
        }
        try std.testing.expectEqual(@as(u32, 8), picks[4]);
        try std.testing.expectApproxEqAbs(@as(f32, 0.7), wts[4], 1e-6);
    }
}
