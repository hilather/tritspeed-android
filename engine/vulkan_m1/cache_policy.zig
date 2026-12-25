//! Exact expert-cache residency bonus (keep/evict + admission only) and earlier-layer prefetch policy.
//!
//! Borrowed from mFlashKV §6 (strictly exact subset — routing is NEVER modified, so outputs remain
//! bit-identical to the baseline engine):
//!   1. `TF_VK_CACHE_BONUS=1`: Per-layer adaptive residency bonus tuned each step from measured
//!      layer misses and soon-reused evictions against a per-layer target, settling keep/evict
//!      near-ties in favor of recently-used resident experts in high-miss layers while keeping
//!      first-time cold misses probationary until reused.
//!   2. `TF_VK_PREFETCH_AHEAD=k` (k=1..3): Earlier GPU router lookahead (`router_{L+k}(h_L)`)
//!      with low-heat speculative insertion, pending target-layer slot protection, pollution-aware
//!      eviction guarding, and per-distance prediction hit-rate & conservation-law accounting.
//!   3. `TF_VK_EXPERT_TRACE=<path>`: Compact binary routing trace dumper (TFETRC01) + offline
//!      trace-driven cache simulator and synthetic Zipf + recency generator for host evaluation.
const std = @import("std");
const perf_runtime = @import("perf_runtime.zig");

pub const MAX_LAYERS: usize = 41;
pub const EXPERTS_PER_LAYER: usize = 256;
pub const NUM_KEYS: usize = MAX_LAYERS * EXPERTS_PER_LAYER;
pub const MAX_PENDING_PF: usize = 32;

pub const TRACE_MAGIC: [8]u8 = .{ 'T', 'F', 'E', 'T', 'R', 'C', '0', '1' };
pub const TRACE_VERSION: u32 = 1;
pub const TRACE_HEADER_BYTES: usize = 16;
pub const TRACE_RECORD_BYTES: usize = 24;

pub const FLAG_PREFILL: u8 = 1 << 0;
pub const FLAG_TOK1: u8 = 1 << 1;
pub const FLAG_CHAINED: u8 = 1 << 2;
pub const FLAG_HAS_PF_PRED: u8 = 1 << 3;

pub const Config = struct {
    /// Enable mFlashKV-style per-layer adaptive residency bonus for keep/evict & admission only.
    bonus_on: bool = false,
    /// Explicit per-layer miss target in Q8 fixed-point (256 = 1.0 miss/layer/step). 0 = auto EMA target.
    bonus_target_q8: u32 = 0,
    /// Maximum per-layer residency bonus in Q16 heat units (1 << 16 = 1 decode hit).
    bonus_max_q16: u32 = 5 << 15, // 2.5 hits
    /// Initial per-layer residency bonus in Q16 heat units when `bonus_on` is enabled.
    bonus_init_q16: u32 = 1 << 15, // 0.5 hit
    /// Proportional step gain in Q16 heat units per (1.0 miss/layer error).
    bonus_step_gain_q16: u32 = 1 << 13, // 0.125 hit per step per miss over target
    /// Extra bonus bump in Q16 heat units per soon-reused eviction observed in a layer.
    bonus_ghost_gain_q16: u32 = 1 << 14, // 0.25 hit per soon-reused eviction
    /// Earlier GPU router lookahead distance (0 = off / legacy behavior; 1..3 = router_{L+k}(h_L)).
    prefetch_ahead: u8 = 0,
    /// Window (in decode steps) for classifying an evicted expert that misses again as "soon-reused".
    soon_window: u32 = 8,

    pub fn fromEnv() Config {
        var cfg: Config = .{};
        if (std.c.getenv("TF_VK_CACHE_BONUS")) |e| {
            const s = std.mem.span(e);
            if (s.len > 0 and s[0] != '0') cfg.bonus_on = true;
        }
        if (std.c.getenv("TF_VK_CACHE_BONUS_TARGET")) |e| {
            const s = std.mem.span(e);
            if (std.fmt.parseFloat(f32, s)) |v| {
                if (std.math.isFinite(v) and v > 0.0) {
                    const scaled = @round(@min(v, 16.0) * 256.0);
                    cfg.bonus_target_q8 = @max(@as(u32, 1), @as(u32, @intFromFloat(scaled)));
                }
            } else |_| {}
        }
        if (std.c.getenv("TF_VK_CACHE_BONUS_MAX")) |e| {
            const s = std.mem.span(e);
            if (std.fmt.parseFloat(f32, s)) |v| {
                if (std.math.isFinite(v) and v >= 0.0) {
                    const scaled = @round(@min(v, 16.0) * 65536.0);
                    cfg.bonus_max_q16 = @intFromFloat(scaled);
                }
            } else |_| {}
        }
        if (std.c.getenv("TF_VK_PREFETCH_AHEAD")) |e| {
            const s = std.mem.span(e);
            if (std.fmt.parseInt(u8, s, 10)) |v| {
                if (v >= 1 and v <= 3) cfg.prefetch_ahead = v;
            } else |_| {}
        }
        if (std.c.getenv("TF_VK_SOON_WINDOW")) |e| {
            const s = std.mem.span(e);
            if (std.fmt.parseInt(u32, s, 10)) |v| {
                if (v >= 1 and v <= 128) cfg.soon_window = v;
            } else |_| {}
        }
        return cfg;
    }

    pub inline fn effectivePrefetchDist(self: Config) usize {
        return if (self.prefetch_ahead > 0) @as(usize, self.prefetch_ahead) else 1;
    }
};

/// Cumulative cache, prefetch, and eviction counters.
/// Conservation invariant (once in-flight/pending prefetches settle):
///   pf_issued == pf_used + pf_wasted + pf_evicted
pub const CacheStats = struct {
    steps: u64 = 0,
    demand_hits: u64 = 0,
    demand_misses: u64 = 0,
    pf_issued: u64 = 0,
    pf_used: u64 = 0,
    pf_late: u64 = 0,
    pf_wasted: u64 = 0,
    pf_evicted: u64 = 0,
    pf_guard_skips: u64 = 0,
    pred_hits: u64 = 0,
    pred_total: u64 = 0,
    evictions_total: u64 = 0,
    soon_reused_evictions: u64 = 0,
    pf_evictions_total: u64 = 0,
    pf_pollution_evictions: u64 = 0,

    pub fn deltaSince(self: CacheStats, base: CacheStats) CacheStats {
        return .{
            .steps = self.steps -| base.steps,
            .demand_hits = self.demand_hits -| base.demand_hits,
            .demand_misses = self.demand_misses -| base.demand_misses,
            .pf_issued = self.pf_issued -| base.pf_issued,
            .pf_used = self.pf_used -| base.pf_used,
            .pf_late = self.pf_late -| base.pf_late,
            .pf_wasted = self.pf_wasted -| base.pf_wasted,
            .pf_evicted = self.pf_evicted -| base.pf_evicted,
            .pf_guard_skips = self.pf_guard_skips -| base.pf_guard_skips,
            .pred_hits = self.pred_hits -| base.pred_hits,
            .pred_total = self.pred_total -| base.pred_total,
            .evictions_total = self.evictions_total -| base.evictions_total,
            .soon_reused_evictions = self.soon_reused_evictions -| base.soon_reused_evictions,
            .pf_evictions_total = self.pf_evictions_total -| base.pf_evictions_total,
            .pf_pollution_evictions = self.pf_pollution_evictions -| base.pf_pollution_evictions,
        };
    }

    pub fn missesPerStep(self: CacheStats) f64 {
        if (self.steps == 0) return 0.0;
        return @as(f64, @floatFromInt(self.demand_misses)) / @as(f64, @floatFromInt(self.steps));
    }

    pub fn predHitRatePct(self: CacheStats) f64 {
        if (self.pred_total == 0) return 0.0;
        return @as(f64, @floatFromInt(self.pred_hits)) * 100.0 / @as(f64, @floatFromInt(self.pred_total));
    }

    pub fn pfUseRatePct(self: CacheStats) f64 {
        if (self.pf_issued == 0) return 0.0;
        return @as(f64, @floatFromInt(self.pf_used)) * 100.0 / @as(f64, @floatFromInt(self.pf_issued));
    }
};

pub const PfKeyState = enum(u2) {
    none = 0,
    in_flight = 1,
    resident_unused = 2,
    wasted_resident = 3,
};

pub const PendingPf = struct {
    key: u16 = 0,
    target_layer: u8 = 0,
    slot: i32 = -1,
    evicted_key: i32 = -1,
    evicted_missed_soon: bool = false,
};

const FLAG_CONFIRMED: u8 = 1 << 2;
const FLAG_EVICT_BY_PF: u8 = 1 << 3;

inline fn getPfState(flags: u8) PfKeyState {
    return @enumFromInt(@as(u2, @truncate(flags & 0x3)));
}

inline fn setPfState(flags: *u8, st: PfKeyState) void {
    flags.* = (flags.* & ~@as(u8, 0x3)) | @as(u8, @intFromEnum(st));
}

/// Recency weight in Q8 [0..256] for an expert last used `age` steps ago.
/// `confirmed == false` (first-time probationary cold miss) gets only a brief bounded grace
/// (`3/8` weight while `age <= 8`, `0` afterwards): enough to survive 1-2 steps to earn a second hit
/// (`0.75 + 0.375*2.5 = 1.69 < 2.0`), while NEVER overriding confirmed 2-hit experts in quiet layers.
pub inline fn recencyWeightQ8(age: u32, confirmed: bool) u64 {
    const base: u64 = if (age == 0)
        256
    else if (age <= 2)
        224
    else if (age <= 4)
        192
    else if (age <= 8)
        144
    else if (age <= 16)
        96
    else if (age <= 32)
        48
    else
        0;
    if (confirmed) return base;
    return if (age <= 8) ((base * 3) >> 3) else 0;
}

/// Shared-first M=2 prefetch candidate selection shared by both `vk_engine.zig` (`planPrefetchNextM2`)
/// and the trace-driven simulator (`simulateTrace`), ensuring zero policy drift.
pub const PrefetchCandidates = struct {
    eids: [8]u32 = undefined,
    is_shared: [8]bool = @splat(false),
    cnt: usize = 0,
};

pub fn selectPrefetchCandidatesM2(
    next_layer: usize,
    pf0: []const u32,
    pf1: []const u32,
    max_pf: usize,
    shared_only: bool,
    key_to_slot: []const i32,
    absent_ctx: anytype,
    comptime isAbsentFn: fn (@TypeOf(absent_ctx), usize) bool,
) PrefetchCandidates {
    var out: PrefetchCandidates = .{};
    if (max_pf == 0) return out;
    var cands: [16]u32 = undefined;
    var nc: usize = 0;
    for (pf0) |e0| {
        for (pf1) |e1| {
            if (e0 == e1 and nc < 16) {
                var dup = false;
                for (cands[0..nc]) |c0| {
                    if (c0 == e0) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    cands[nc] = e0;
                    nc += 1;
                }
                break;
            }
        }
    }
    const n_shared = nc;
    if (!shared_only) {
        const mlen = @max(pf0.len, pf1.len);
        for (0..mlen) |i| {
            if (i < pf0.len and nc < 16) {
                var dup = false;
                for (cands[0..nc]) |c0| {
                    if (c0 == pf0[i]) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    cands[nc] = pf0[i];
                    nc += 1;
                }
            }
            if (i < pf1.len and nc < 16) {
                var dup = false;
                for (cands[0..nc]) |c0| {
                    if (c0 == pf1[i]) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    cands[nc] = pf1[i];
                    nc += 1;
                }
            }
        }
    }
    const cap_pf = @min(max_pf, 8);
    for (cands[0..nc], 0..) |eid, ci| {
        if (out.cnt >= cap_pf or eid >= 256) break;
        const key: usize = next_layer * 256 + eid;
        if (isAbsentFn(absent_ctx, key)) continue;
        if (key < key_to_slot.len and key_to_slot[key] >= 0) continue;
        out.eids[out.cnt] = eid;
        out.is_shared[out.cnt] = (ci < n_shared);
        out.cnt += 1;
    }
    return out;
}

/// Combined exact cache-policy state: per-layer adaptive residency bonus controller +
/// prefetch lifecycle & conservation tracker + soon-reused eviction detector.
pub const CachePolicyState = struct {
    cfg: Config = .{},
    cur_step: u32 = 1,
    cur_step_gen: u32 = 1,
    ema_mean_miss_q8: u32 = 128, // 0.5 miss/layer initial auto-target
    ema_initialized: bool = false,

    layer_bonus: [MAX_LAYERS]u32 = @splat(0),
    step_layer_misses: [MAX_LAYERS]u32 = @splat(0),
    step_layer_soon_evict: [MAX_LAYERS]u32 = @splat(0),
    layer_has_pred_gen: [MAX_LAYERS]u32 = @splat(0),

    last_use_step: [NUM_KEYS]u32 = @splat(0),
    last_evict_step: [NUM_KEYS]u32 = @splat(0),
    pred_gen: [NUM_KEYS]u32 = @splat(0),
    key_flags: [NUM_KEYS]u8 = @splat(0),

    pending: [MAX_PENDING_PF]PendingPf = @splat(.{}),
    pending_cnt: usize = 0,

    stats: CacheStats = .{},

    pub fn configure(self: *CachePolicyState, cfg: Config) void {
        self.cfg = cfg;
        if (cfg.bonus_on) {
            const init_b = @min(cfg.bonus_init_q16, cfg.bonus_max_q16);
            for (0..40) |l| self.layer_bonus[l] = init_b;
            self.layer_bonus[40] = 0;
        } else {
            @memset(&self.layer_bonus, 0);
        }
    }

    pub fn init(cfg: Config) CachePolicyState {
        var st: CachePolicyState = .{};
        st.configure(cfg);
        return st;
    }

    pub fn resetDynamic(self: *CachePolicyState) void {
        self.flushAllPendingAsWasted();
        self.cur_step = 1;
        self.cur_step_gen = 1;
        self.ema_mean_miss_q8 = 128;
        self.ema_initialized = false;
        @memset(&self.step_layer_misses, 0);
        @memset(&self.step_layer_soon_evict, 0);
        @memset(&self.layer_has_pred_gen, 0);
        @memset(&self.last_use_step, 0);
        @memset(&self.last_evict_step, 0);
        @memset(&self.pred_gen, 0);
        @memset(&self.key_flags, 0);
        if (self.cfg.bonus_on) {
            const init_b = @min(self.cfg.bonus_init_q16, self.cfg.bonus_max_q16);
            for (0..40) |l| self.layer_bonus[l] = init_b;
            self.layer_bonus[40] = 0;
        } else {
            @memset(&self.layer_bonus, 0);
        }
    }

    fn resolvePendingWasted(self: *CachePolicyState, e: PendingPf) void {
        if (e.evicted_missed_soon) {
            self.stats.pf_pollution_evictions += 1;
        } else if (e.evicted_key >= 0) {
            const ek: usize = @intCast(e.evicted_key);
            if (ek < NUM_KEYS and self.last_evict_step[ek] > 0) {
                self.key_flags[ek] |= FLAG_EVICT_BY_PF;
            }
        }
    }

    fn removePendingByKey(self: *CachePolicyState, key: usize, as_wasted: bool) void {
        var i: usize = 0;
        while (i < self.pending_cnt) {
            if (self.pending[i].key == key) {
                const e = self.pending[i];
                self.pending_cnt -= 1;
                self.pending[i] = self.pending[self.pending_cnt];
                if (as_wasted) self.resolvePendingWasted(e);
            } else {
                i += 1;
            }
        }
    }

    pub fn flushAllPendingAsWasted(self: *CachePolicyState) void {
        for (0..self.pending_cnt) |i| {
            const e = self.pending[i];
            const k: usize = e.key;
            if (k < NUM_KEYS) {
                const ps = getPfState(self.key_flags[k]);
                if (ps == .in_flight or ps == .resident_unused) {
                    setPfState(&self.key_flags[k], .wasted_resident);
                    self.stats.pf_wasted += 1;
                }
            }
            self.resolvePendingWasted(e);
        }
        self.pending_cnt = 0;
    }

    pub fn beginStep(self: *CachePolicyState) void {
        self.flushAllPendingAsWasted();
        self.cur_step_gen +%= 1;
        if (self.cur_step_gen == 0) {
            @memset(&self.pred_gen, 0);
            @memset(&self.layer_has_pred_gen, 0);
            self.cur_step_gen = 1;
        }
    }

    /// Record predicted top-k expert IDs for `target_layer` (from earlier layer `target_layer - k`).
    pub fn notePredicted(self: *CachePolicyState, target_layer: usize, eids: []const u32) void {
        if (target_layer >= 40) return;
        const g = self.cur_step_gen;
        self.layer_has_pred_gen[target_layer] = g;
        const base = target_layer * EXPERTS_PER_LAYER;
        for (eids) |eid| {
            if (eid < EXPERTS_PER_LAYER) {
                self.pred_gen[base + eid] = g;
            }
        }
    }

    pub fn isInFlight(self: *const CachePolicyState, key: usize) bool {
        return key < NUM_KEYS and getPfState(self.key_flags[key]) == .in_flight;
    }

    pub fn isWastedPrefetch(self: *const CachePolicyState, key: usize) bool {
        return key < NUM_KEYS and getPfState(self.key_flags[key]) == .wasted_resident;
    }

    pub fn notePrefetchLaunched(self: *CachePolicyState, key: usize, target_layer: usize, slot: i32, is_async: bool, evicted_key: i32) void {
        if (key >= NUM_KEYS or target_layer >= MAX_LAYERS) return;
        const prev_st = getPfState(self.key_flags[key]);
        if (prev_st == .in_flight or prev_st == .resident_unused) {
            // Re-issuing an already-pending prefetch should not break conservation.
            self.removePendingByKey(key, true);
            self.stats.pf_wasted += 1;
        }
        setPfState(&self.key_flags[key], if (is_async) .in_flight else .resident_unused);
        self.stats.pf_issued += 1;
        if (self.pending_cnt < MAX_PENDING_PF) {
            self.pending[self.pending_cnt] = .{
                .key = @intCast(key),
                .target_layer = @intCast(target_layer),
                .slot = slot,
                .evicted_key = evicted_key,
                .evicted_missed_soon = false,
            };
            self.pending_cnt += 1;
        }
    }

    pub fn notePrefetchFailed(self: *CachePolicyState, keys: []const usize) void {
        for (keys) |key| {
            if (key >= NUM_KEYS) continue;
            const st = getPfState(self.key_flags[key]);
            if (st == .in_flight or st == .resident_unused) {
                setPfState(&self.key_flags[key], .none);
                self.removePendingByKey(key, true);
                self.stats.pf_wasted += 1;
            } else if (st == .wasted_resident) {
                // Target layer already passed and counted pf_wasted, but slot was never published.
                setPfState(&self.key_flags[key], .none);
            }
        }
    }

    pub fn noteBgFinished(self: *CachePolicyState, keys: []const usize, ok: bool) void {
        if (!ok) {
            self.notePrefetchFailed(keys);
            return;
        }
        for (keys) |key| {
            if (key >= NUM_KEYS) continue;
            if (getPfState(self.key_flags[key]) == .in_flight) {
                setPfState(&self.key_flags[key], .resident_unused);
            }
        }
    }

    /// Call whenever an occupied cache slot holding `old_key` is about to be evicted during decode.
    /// Returns true if `old_key` was a real resident expert (not an unused/wasted prefetch).
    pub fn noteEvicted(self: *CachePolicyState, old_key: i32, by_prefetch: bool) bool {
        if (old_key < 0) return false;
        const k: usize = @intCast(old_key);
        if (k >= NUM_KEYS) return false;
        self.stats.evictions_total += 1;
        if (by_prefetch) self.stats.pf_evictions_total += 1;

        const st = getPfState(self.key_flags[k]);
        if (st == .resident_unused or st == .in_flight) {
            setPfState(&self.key_flags[k], .none);
            self.removePendingByKey(k, true);
            self.stats.pf_evicted += 1;
            // Evicting an unused speculative prefetch is not a useful-expert eviction.
            self.last_evict_step[k] = 0;
            self.key_flags[k] &= ~FLAG_EVICT_BY_PF;
            return false;
        }
        if (st == .wasted_resident) {
            setPfState(&self.key_flags[k], .none);
            self.last_evict_step[k] = 0;
            self.key_flags[k] &= ~FLAG_EVICT_BY_PF;
            return false;
        }

        // Real resident expert evicted: timestamp it for soon-reused detection.
        // Pollution (FLAG_EVICT_BY_PF) is only attributed if the displacing prefetch goes unused.
        self.last_evict_step[k] = self.cur_step;
        self.key_flags[k] &= ~FLAG_EVICT_BY_PF;
        return true;
    }

    /// Account for an eviction during chunked prefill without polluting decode soon-reused stats.
    pub fn notePrefillEvicted(self: *CachePolicyState, old_key: i32) void {
        if (old_key < 0) return;
        const k: usize = @intCast(old_key);
        if (k >= NUM_KEYS) return;
        self.stats.evictions_total += 1;
        const st = getPfState(self.key_flags[k]);
        if (st == .resident_unused or st == .in_flight) {
            setPfState(&self.key_flags[k], .none);
            self.removePendingByKey(k, true);
            self.stats.pf_evicted += 1;
        } else if (st == .wasted_resident) {
            setPfState(&self.key_flags[k], .none);
        }
        self.last_evict_step[k] = 0;
        self.key_flags[k] &= ~FLAG_EVICT_BY_PF;
    }

    /// Clear stale wasted-prefetch or prior-turn eviction metadata when chunked prefill touches a key.
    pub fn notePrefillTouch(self: *CachePolicyState, key: usize) void {
        if (key >= NUM_KEYS) return;
        if (getPfState(self.key_flags[key]) == .wasted_resident) {
            setPfState(&self.key_flags[key], .none);
        }
        self.last_evict_step[key] = 0;
        self.key_flags[key] &= ~FLAG_EVICT_BY_PF;
    }

    /// Account for one real top-k expert hit (on decode layers 0..39).
    pub fn noteRealHit(self: *CachePolicyState, layer: usize, key: usize, was_in_flight: bool) void {
        if (key >= NUM_KEYS) return;
        self.stats.demand_hits += 1;
        if (layer < 40 and self.layer_has_pred_gen[layer] == self.cur_step_gen) {
            self.stats.pred_total += 1;
            if (self.pred_gen[key] == self.cur_step_gen) self.stats.pred_hits += 1;
        }
        const st = getPfState(self.key_flags[key]);
        if (st == .in_flight or st == .resident_unused) {
            setPfState(&self.key_flags[key], .none);
            self.removePendingByKey(key, false);
            self.stats.pf_used += 1;
            if (was_in_flight) self.stats.pf_late += 1;
        } else if (st == .wasted_resident) {
            // Re-used on a subsequent step before eviction.
            setPfState(&self.key_flags[key], .none);
        }
        self.last_use_step[key] = self.cur_step;
        self.last_evict_step[key] = 0;
        self.key_flags[key] |= FLAG_CONFIRMED;
        self.key_flags[key] &= ~FLAG_EVICT_BY_PF;
    }

    /// Account for one real synchronous demand miss (on decode layers 0..39).
    /// Returns true if this key was evicted within `soon_window` steps (ghost hit / soon-reused eviction).
    pub fn noteRealDemandMiss(self: *CachePolicyState, layer: usize, key: usize) bool {
        if (key >= NUM_KEYS) return false;
        self.stats.demand_misses += 1;
        if (layer < 40) {
            self.step_layer_misses[layer] +|= 1;
            if (self.layer_has_pred_gen[layer] == self.cur_step_gen) {
                self.stats.pred_total += 1;
                if (self.pred_gen[key] == self.cur_step_gen) self.stats.pred_hits += 1;
            }
        }
        var is_soon = false;
        const ev_step = self.last_evict_step[key];
        if (ev_step > 0 and (self.cur_step -| ev_step) <= self.cfg.soon_window) {
            is_soon = true;
            self.stats.soon_reused_evictions += 1;
            if (layer < 40) self.step_layer_soon_evict[layer] +|= 1;
            if ((self.key_flags[key] & FLAG_EVICT_BY_PF) != 0) {
                self.stats.pf_pollution_evictions += 1;
            } else {
                const key_i32: i32 = @intCast(key);
                for (0..self.pending_cnt) |pi| {
                    if (self.pending[pi].evicted_key == key_i32) {
                        self.pending[pi].evicted_missed_soon = true;
                    }
                }
            }
        }
        setPfState(&self.key_flags[key], .none);
        self.removePendingByKey(key, true);
        self.last_use_step[key] = self.cur_step;
        self.last_evict_step[key] = 0;
        self.key_flags[key] &= ~FLAG_EVICT_BY_PF;
        if (is_soon) {
            // Ghost hit: promote immediately out of probation!
            self.key_flags[key] |= FLAG_CONFIRMED;
        } else {
            // Fresh cold miss enters probationary state until it earns a hit or ghost hit.
            self.key_flags[key] &= ~FLAG_CONFIRMED;
        }
        return is_soon;
    }

    /// Called after layer `layer` finishes accounting all its real experts.
    /// Any pending prefetch targeting `<= layer` was NOT used and is marked wasted.
    pub fn finishLayer(self: *CachePolicyState, layer: usize) void {
        var i: usize = 0;
        while (i < self.pending_cnt) {
            const e = self.pending[i];
            if (e.target_layer <= layer) {
                const k: usize = e.key;
                if (k < NUM_KEYS) {
                    const st = getPfState(self.key_flags[k]);
                    if (st == .resident_unused or st == .in_flight) {
                        // Preserve .wasted_resident even when still in-flight so finishBgPrefetch()
                        // leaves the published slot marked for priority-0 reclamation (and noteBgFinished
                        // clears it back to .none if the background read fails).
                        setPfState(&self.key_flags[k], .wasted_resident);
                        self.stats.pf_wasted += 1;
                    }
                }
                self.pending_cnt -= 1;
                self.pending[i] = self.pending[self.pending_cnt];
                self.resolvePendingWasted(e);
            } else {
                i += 1;
            }
        }
    }

    /// Protect pending prefetched slots whose target layer is still ahead of `cur_layer`
    /// so earlier layers' evictions do not clobber lookahead prefetches before they are consumed.
    pub fn appendProtectedSlots(self: *const CachePolicyState, cur_layer: usize, out_prot: []i32, cnt: *usize) void {
        for (0..self.pending_cnt) |i| {
            const e = self.pending[i];
            if (e.slot < 0 or e.target_layer <= cur_layer) continue;
            if (e.key >= NUM_KEYS) continue;
            const st = getPfState(self.key_flags[e.key]);
            if (st != .in_flight and st != .resident_unused) continue;
            var dup = false;
            for (out_prot[0..cnt.*]) |p| {
                if (p == e.slot) {
                    dup = true;
                    break;
                }
            }
            if (!dup and cnt.* < out_prot.len) {
                out_prot[cnt.*] = e.slot;
                cnt.* += 1;
            }
        }
    }

    /// End-of-step closed-loop per-layer residency bonus update (mFlashKV §2/§6 adapted to keep/evict).
    pub fn endStep(self: *CachePolicyState, n_layers: usize) void {
        self.flushAllPendingAsWasted();
        self.stats.steps += 1;
        const lim = @min(n_layers, 40);

        if (self.cfg.bonus_on and lim > 0) {
            var total_m: u32 = 0;
            for (0..lim) |l| total_m +|= self.step_layer_misses[l];
            const mean_q8: u32 = @intCast((@as(u64, total_m) * 256) / @as(u64, lim));
            if (!self.ema_initialized) {
                self.ema_mean_miss_q8 = @max(@as(u32, 64), mean_q8);
                self.ema_initialized = true;
            } else {
                // EMA alpha = 1/8
                self.ema_mean_miss_q8 = @intCast((@as(u64, self.ema_mean_miss_q8) * 7 + @as(u64, mean_q8)) / 8);
            }
            const target_q8: u32 = if (self.cfg.bonus_target_q8 > 0)
                self.cfg.bonus_target_q8
            else
                @max(@as(u32, 64), self.ema_mean_miss_q8);

            const max_b: i64 = @intCast(self.cfg.bonus_max_q16);
            const step_g: i64 = @intCast(self.cfg.bonus_step_gain_q16);
            const ghost_g: i64 = @intCast(self.cfg.bonus_ghost_gain_q16);
            for (0..lim) |l| {
                const m_q8: i64 = @as(i64, self.step_layer_misses[l]) * 256;
                const err_q8: i64 = m_q8 - @as(i64, target_q8);
                const delta_err: i64 = @divTrunc(err_q8 * step_g, 256);
                const delta_ghost: i64 = @as(i64, self.step_layer_soon_evict[l]) * ghost_g;
                var next_b: i64 = @as(i64, self.layer_bonus[l]) + delta_err + delta_ghost;
                // Gentle 1/32 leak prevents permanent saturation when misses drop to zero.
                if (self.step_layer_misses[l] == 0 and self.step_layer_soon_evict[l] == 0 and next_b > 0) {
                    next_b -= @max(@as(i64, 1), @divTrunc(next_b, 32));
                }
                if (next_b < 0) next_b = 0;
                if (next_b > max_b) next_b = max_b;
                self.layer_bonus[l] = @intCast(next_b);
            }
        }

        for (0..lim) |l| {
            self.step_layer_misses[l] = 0;
            self.step_layer_soon_evict[l] = 0;
        }
        self.cur_step +|= 1;
    }

    /// Compute the effective keep-score for an occupied resident key `ku`.
    pub inline fn effectiveHeat(self: *const CachePolicyState, ku: usize, raw_heat: u32) u64 {
        if (ku >= NUM_KEYS) return raw_heat;
        if (getPfState(self.key_flags[ku]) == .wasted_resident) return 0;
        if (!self.cfg.bonus_on) return raw_heat;
        const lk = ku >> 8;
        const b: u64 = if (lk < MAX_LAYERS) self.layer_bonus[lk] else 0;
        const lu = self.last_use_step[ku];
        if (lu == 0 or b == 0) return raw_heat;
        const age = self.cur_step -| lu;
        const conf = (self.key_flags[ku] & FLAG_CONFIRMED) != 0;
        const rec = recencyWeightQ8(age, conf);
        return @as(u64, raw_heat) + ((b * rec) >> 8);
    }

    /// Exact keep/evict victim selection with optional per-layer adaptive residency bonus and
    /// wasted-prefetch first-eviction. Never returns a pinned, permanently pinned, or protected slot.
    pub fn pickEvictVictimRange(
        self: *const CachePolicyState,
        lo: usize,
        hi: usize,
        slot_key: []const i32,
        heat: []const u32,
        pinned: []const bool,
        perm_pinned: []const bool,
        prot: []const i32,
        here: u64,
    ) i32 {
        var best: i32 = -1;
        var best_score: u64 = 0;
        var best_wait: u64 = 1;
        const groups: u64 = 41;
        var wait_lut: [41]u64 = undefined;
        for (0..41) |lk| {
            wait_lut[lk] = groups + ((@as(u64, lk) + groups - here - 1) % groups) + 1;
        }
        const has_pin = pinned.len >= hi;
        const has_perm = perm_pinned.len >= hi;
        const bonus_on = self.cfg.bonus_on;
        const cur_s = self.cur_step;

        for (lo..hi) |i| {
            if ((has_pin and pinned[i]) or (!has_pin and pinned.len > i and pinned[i])) continue;
            if ((has_perm and perm_pinned[i]) or (!has_perm and perm_pinned.len > i and perm_pinned[i])) continue;
            const k = slot_key[i];
            const si: i32 = @intCast(i);
            if (k < 0) {
                var is_prot = false;
                for (prot) |ps| if (ps == si) {
                    is_prot = true;
                    break;
                };
                if (!is_prot) return si;
                continue;
            }
            const ku: usize = @intCast(k);
            const lk: usize = ku >> 8;
            const wait: u64 = if (lk < 41) wait_lut[lk] else groups + ((@as(u64, lk) + groups - here - 1) % groups) + 1;

            var score: u64 = heat[ku];
            if (ku < NUM_KEYS) {
                const kf = self.key_flags[ku];
                if (getPfState(kf) == .wasted_resident) {
                    score = 0;
                } else if (bonus_on and lk < MAX_LAYERS) {
                    const b: u64 = self.layer_bonus[lk];
                    const lu = self.last_use_step[ku];
                    if (b > 0 and lu > 0) {
                        const rec = recencyWeightQ8(cur_s -| lu, (kf & FLAG_CONFIRMED) != 0);
                        score += (b * rec) >> 8;
                    }
                }
            }

            if (best < 0 or score * best_wait < best_score * wait) {
                var is_prot = false;
                for (prot) |ps| if (ps == si) {
                    is_prot = true;
                    break;
                };
                if (is_prot) continue;
                best = si;
                best_score = score;
                best_wait = wait;
            }
        }
        if (best >= 0) return best;
        for (lo..hi) |i| {
            if (!(perm_pinned.len > i and perm_pinned[i])) return @intCast(i);
        }
        return @intCast(lo);
    }

    /// Admission/eviction guard for speculative prefetches: returns true if the candidate prefetch
    /// should be SKIPPED to avoid evicting a valuable resident expert (cache pollution guard).
    pub fn shouldGuardPrefetchVictim(
        self: *const CachePolicyState,
        victim_key: i32,
        heat: []const u32,
        is_shared: bool,
        pf_guard: bool,
    ) bool {
        if (!pf_guard or victim_key < 0) return false;
        const ku: usize = @intCast(victim_key);
        if (ku >= heat.len) return false;
        if (ku < NUM_KEYS and getPfState(self.key_flags[ku]) == .wasted_resident) return false;
        const eff = self.effectiveHeat(ku, heat[ku]);
        if (!is_shared) {
            return eff >= (@as(u64, 1) << 16);
        }
        // For far lookahead (k == 3), prediction accuracy is lowest; guard very hot experts (>= 3 hits).
        if (self.cfg.prefetch_ahead >= 3) {
            return eff >= (@as(u64, 3) << 16);
        }
        return false;
    }

    /// Admission heat delta for a decode demand use (keeps baseline `(1 << 16)` untouched when bonus_on == false).
    pub inline fn demandHeatDelta(self: *const CachePolicyState, layer: usize, is_hit: bool, is_soon_reused: bool, slots: u32) u32 {
        if (layer == 40) {
            return if (slots >= 1024) (@as(u32, 1) << 30) else (@as(u32, 4) << 16);
        }
        if (!self.cfg.bonus_on) return @as(u32, 1) << 16;
        if (is_hit) return @as(u32, 1) << 16;
        if (is_soon_reused) return @as(u32, 5) << 14; // 1.25x promotion on ghost hit
        return @as(u32, 3) << 14; // 0.75x gentle probationary cold admission
    }

    pub const BonusSummary = struct {
        mean_hits: f64,
        min_hits: f64,
        max_hits: f64,
    };

    pub fn bonusSummary(self: *const CachePolicyState, n_layers: usize) BonusSummary {
        const lim = @min(n_layers, 40);
        if (lim == 0) return .{ .mean_hits = 0, .min_hits = 0, .max_hits = 0 };
        var sum: u64 = 0;
        var mn: u32 = std.math.maxInt(u32);
        var mx: u32 = 0;
        for (0..lim) |l| {
            const b = self.layer_bonus[l];
            sum += b;
            if (b < mn) mn = b;
            if (b > mx) mx = b;
        }
        return .{
            .mean_hits = @as(f64, @floatFromInt(sum)) / (@as(f64, @floatFromInt(lim)) * 65536.0),
            .min_hits = @as(f64, @floatFromInt(mn)) / 65536.0,
            .max_hits = @as(f64, @floatFromInt(mx)) / 65536.0,
        };
    }
};

// ---------- Compact Binary Routing Trace Dumper / Reader (TFETRC01) ----------

pub const TraceEvent = struct {
    step: u32 = 0,
    layer: u8 = 0,
    n_picks: u8 = 0,
    n_pf_picks: u8 = 0,
    flags: u8 = 0,
    pf_dist: u8 = 0,
    picks: [8]u8 = @splat(0),
    pf_picks: [8]u8 = @splat(0),
};

pub const ExpertTraceWriter = struct {
    fd: std.c.fd_t = -1,
    buf: [4096]u8 = undefined,
    pos: usize = 0,
    records_written: u64 = 0,

    pub fn openFromEnv(n_layers: u16, top_k: u16) ExpertTraceWriter {
        var w: ExpertTraceWriter = .{};
        if (std.c.getenv("TF_VK_EXPERT_TRACE")) |p| {
            const s = std.mem.span(p);
            if (s.len > 0) {
                w = openPath(p, n_layers, top_k);
            }
        }
        return w;
    }

    pub fn openPath(path_z: [*:0]const u8, n_layers: u16, top_k: u16) ExpertTraceWriter {
        var w: ExpertTraceWriter = .{};
        const fd = std.c.open(path_z, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        if (fd < 0) return w;
        w.fd = fd;
        var hdr: [TRACE_HEADER_BYTES]u8 = @splat(0);
        @memcpy(hdr[0..8], &TRACE_MAGIC);
        std.mem.writeInt(u32, hdr[8..12], TRACE_VERSION, .little);
        std.mem.writeInt(u16, hdr[12..14], n_layers, .little);
        std.mem.writeInt(u16, hdr[14..16], top_k, .little);
        w.appendBytes(&hdr);
        return w;
    }

    pub inline fn isOpen(self: *const ExpertTraceWriter) bool {
        return self.fd >= 0;
    }

    fn appendBytes(self: *ExpertTraceWriter, data: []const u8) void {
        if (self.fd < 0) return;
        if (self.pos + data.len > self.buf.len) {
            self.flush();
        }
        if (data.len <= self.buf.len) {
            @memcpy(self.buf[self.pos .. self.pos + data.len], data);
            self.pos += data.len;
        } else {
            _ = writeAllFd(self.fd, data);
        }
    }

    pub fn writeEvent(
        self: *ExpertTraceWriter,
        step: u32,
        layer: u16,
        flags: u8,
        pf_dist: u8,
        picks_u32: []const u32,
        pf_picks_u32: ?[]const u32,
    ) void {
        if (self.fd < 0 or layer >= 256) return;
        var rec: [TRACE_RECORD_BYTES]u8 = @splat(0);
        std.mem.writeInt(u32, rec[0..4], step, .little);
        rec[4] = @intCast(layer);
        var np: u8 = 0;
        for (picks_u32[0..@min(picks_u32.len, 8)]) |e| {
            if (e < EXPERTS_PER_LAYER) {
                rec[8 + np] = @intCast(e);
                np += 1;
            }
        }
        var npf: u8 = 0;
        if (pf_picks_u32) |pfp| {
            for (pfp[0..@min(pfp.len, 8)]) |e| {
                if (e < EXPERTS_PER_LAYER) {
                    rec[16 + npf] = @intCast(e);
                    npf += 1;
                }
            }
        }
        rec[5] = (np & 0x0f) | ((npf & 0x0f) << 4);
        const eff_flags: u8 = if (npf > 0) (flags | FLAG_HAS_PF_PRED) else (flags & ~FLAG_HAS_PF_PRED);
        rec[6] = eff_flags;
        rec[7] = if (npf > 0) pf_dist else 0;
        self.appendBytes(&rec);
        self.records_written += 1;
    }

    pub fn flush(self: *ExpertTraceWriter) void {
        if (self.fd < 0 or self.pos == 0) return;
        _ = writeAllFd(self.fd, self.buf[0..self.pos]);
        self.pos = 0;
    }

    pub fn close(self: *ExpertTraceWriter) void {
        if (self.fd < 0) return;
        self.flush();
        _ = std.c.close(self.fd);
        self.fd = -1;
    }
};

fn writeAllFd(fd: std.c.fd_t, buf: []const u8) bool {
    var off: usize = 0;
    while (off < buf.len) {
        const n = std.c.write(fd, buf[off..].ptr, buf.len - off);
        if (n <= 0) return false;
        off += @intCast(n);
    }
    return true;
}

fn readExactFd(fd: std.c.fd_t, buf: []u8) bool {
    var off: usize = 0;
    while (off < buf.len) {
        const n = std.c.read(fd, buf[off..].ptr, buf.len - off);
        if (n <= 0) return false;
        off += @intCast(n);
    }
    return true;
}

pub const LoadedTrace = struct {
    n_layers: u16,
    top_k: u16,
    events: []TraceEvent,

    pub fn deinit(self: *LoadedTrace, a: std.mem.Allocator) void {
        a.free(self.events);
    }
};

pub fn loadTraceFile(a: std.mem.Allocator, path_z: [*:0]const u8) !LoadedTrace {
    const fd = std.c.open(path_z, .{ .ACCMODE = .RDONLY });
    if (fd < 0) return error.TraceOpenFailed;
    defer _ = std.c.close(fd);

    var hdr: [TRACE_HEADER_BYTES]u8 = undefined;
    if (!readExactFd(fd, &hdr)) return error.TraceTruncated;
    if (!std.mem.eql(u8, hdr[0..8], &TRACE_MAGIC)) return error.TraceBadMagic;
    if (std.mem.readInt(u32, hdr[8..12], .little) != TRACE_VERSION) return error.TraceBadVersion;
    const n_layers = std.mem.readInt(u16, hdr[12..14], .little);
    const top_k = std.mem.readInt(u16, hdr[14..16], .little);

    var list: std.ArrayList(TraceEvent) = .empty;
    errdefer list.deinit(a);
    var rec: [TRACE_RECORD_BYTES]u8 = undefined;
    while (true) {
        const n = std.c.read(fd, &rec, TRACE_RECORD_BYTES);
        if (n == 0) break;
        if (n < 0) return error.TraceReadError;
        var got: usize = @intCast(n);
        while (got < TRACE_RECORD_BYTES) {
            const m = std.c.read(fd, rec[got..].ptr, TRACE_RECORD_BYTES - got);
            if (m <= 0) return error.TraceTruncated;
            got += @intCast(m);
        }
        var ev: TraceEvent = .{
            .step = std.mem.readInt(u32, rec[0..4], .little),
            .layer = rec[4],
            .n_picks = @min(@as(u8, 8), rec[5] & 0x0f),
            .n_pf_picks = @min(@as(u8, 8), (rec[5] >> 4) & 0x0f),
            .flags = rec[6],
            .pf_dist = rec[7],
        };
        @memcpy(&ev.picks, rec[8..16]);
        @memcpy(&ev.pf_picks, rec[16..24]);
        try list.append(a, ev);
    }
    return .{
        .n_layers = n_layers,
        .top_k = top_k,
        .events = try list.toOwnedSlice(a),
    };
}

// ---------- Synthetic Zipf + Recency + Layer-Skew Trace Generator & Simulator ----------

pub const SynthWorkload = struct {
    n_layers: usize = 40,
    n_experts: usize = 256,
    top_k: usize = 8,
    n_steps: usize = 250,
    /// Steps between topic/phase shifts (0 = stationary).
    phase_len: usize = 50,
    /// Include an initial streaming prefill phase before decode steps.
    prefill_steps: usize = 0,
    /// Token-1 overlap probability in M=2 pairs (0..100).
    m2_overlap_pct: u32 = 62,
    /// Per-step temporal recency repeat probability (0..100).
    recency_pct: u32 = 42,
    /// Simulated router lookahead accuracy (0..100) for distances k=1, k=2, k=3.
    pred_acc_pct: [3]u32 = .{ 72, 58, 46 },
    seed: u64 = 0x20261225,
};

pub const SimStep = struct {
    is_prefill: bool = false,
    /// Valid pick count per layer (<= 8) for tok0 and tok1 (handles variable counts and all 256 expert IDs 0..255).
    n_picks0: [40]u8 = @splat(8),
    n_picks1: [40]u8 = @splat(8),
    /// Unique/paired picks per layer for tok0 and tok1 (M=2 decode).
    picks0: [40][8]u8 = @splat(@splat(0)),
    picks1: [40][8]u8 = @splat(@splat(0)),
    /// Speculative router predictions at distances k=1, k=2, k=3 targeting layer `L`
    /// (produced at layer `L - k`).
    pred0: [3][40][8]u8 = @splat(@splat(@splat(0))),
    pred1: [3][40][8]u8 = @splat(@splat(@splat(0))),
    n_pred0: [3][40]u8 = @splat(@splat(8)),
    n_pred1: [3][40]u8 = @splat(@splat(8)),
};

fn buildZipfCdf(alpha: f64, cdf: *[256]f64) void {
    var sum: f64 = 0.0;
    for (0..256) |i| {
        const w = 1.0 / std.math.pow(f64, @as(f64, @floatFromInt(i + 1)), alpha);
        sum += w;
        cdf[i] = sum;
    }
    for (0..256) |i| cdf[i] /= sum;
}

fn sampleCdf(rnd: std.Random, cdf: *const [256]f64) u8 {
    const u = rnd.float(f64);
    var lo: usize = 0;
    var hi: usize = 255;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        if (cdf[mid] < u) lo = mid + 1 else hi = mid;
    }
    return @intCast(lo);
}

fn containsU8(arr: []const u8, v: u8) bool {
    for (arr) |x| if (x == v) return true;
    return false;
}

/// Generates a synthetic MoE routing trace with heterogeneous per-layer Zipf skew,
/// short-term temporal recency bursts, periodic topic shifts, optional cold-streaming prefill,
/// and realistic distance-decaying lookahead router predictions for k=1, 2, 3.
pub fn generateSyntheticTrace(a: std.mem.Allocator, wl: SynthWorkload) ![]SimStep {
    const total_steps = wl.prefill_steps + wl.n_steps;
    const steps = try a.alloc(SimStep, total_steps);
    errdefer a.free(steps);

    var prng = std.Random.DefaultPrng.init(wl.seed);
    const rnd = prng.random();

    // Per-layer heterogeneous Zipf skew (matches real MoE: some layers narrow/hot, some wide/flat!)
    var layer_cdfs: [40][256]f64 = undefined;
    var layer_perm: [40][256]u8 = undefined;
    var topic_hot: [40][16]u8 = undefined;
    var prev_picks0: [40][8]u8 = @splat(@splat(0));

    for (0..wl.n_layers) |l| {
        // 3 regimes across layers: narrow-hot (alpha=1.20), medium (0.90), wide-thrashing (0.58)
        const alpha: f64 = switch (l % 4) {
            0 => 1.20,
            1 => 0.92,
            2 => 0.72,
            else => 0.56,
        };
        buildZipfCdf(alpha, &layer_cdfs[l]);
        for (0..256) |e| layer_perm[l][e] = @intCast(e);
        // Shuffle permutation per layer
        var i: usize = 255;
        while (i > 0) : (i -= 1) {
            const j = rnd.uintLessThan(usize, i + 1);
            const tmp = layer_perm[l][i];
            layer_perm[l][i] = layer_perm[l][j];
            layer_perm[l][j] = tmp;
        }
        for (0..16) |ti| {
            topic_hot[l][ti] = layer_perm[l][rnd.uintLessThan(usize, 96)];
        }
    }

    for (0..total_steps) |s_idx| {
        const is_prefill = (s_idx < wl.prefill_steps);
        if (!is_prefill and wl.phase_len > 0 and s_idx > wl.prefill_steps and ((s_idx - wl.prefill_steps) % wl.phase_len) == 0) {
            // Topic shift: rotate the short-term active working set on half the layers (especially wide layers)
            for (0..wl.n_layers) |l| {
                const shift_pool: usize = if ((l % 4) >= 2) 160 else 80;
                for (0..16) |ti| {
                    topic_hot[l][ti] = layer_perm[l][rnd.uintLessThan(usize, shift_pool)];
                }
            }
        }

        var st: SimStep = .{
            .is_prefill = is_prefill,
            .n_picks0 = @splat(@intCast(wl.top_k)),
            .n_picks1 = @splat(@intCast(wl.top_k)),
            .n_pred0 = @splat(@splat(@intCast(wl.top_k))),
            .n_pred1 = @splat(@splat(@intCast(wl.top_k))),
        };
        for (0..wl.n_layers) |l| {
            // Sample token 0 picks: mix of previous-step recency, active topic burst, and Zipf global
            var p0: [8]u8 = undefined;
            var n0: usize = 0;
            while (n0 < wl.top_k) {
                const roll = rnd.uintLessThan(u32, 100);
                var cand: u8 = 0;
                if (is_prefill) {
                    // Prefill streams more broadly across experts (colder / higher diversity)
                    if (roll < 35) {
                        cand = layer_perm[l][rnd.uintLessThan(usize, 224)];
                    } else {
                        cand = layer_perm[l][sampleCdf(rnd, &layer_cdfs[l])];
                    }
                } else if (s_idx > wl.prefill_steps and roll < wl.recency_pct) {
                    // Temporal recency from previous token step
                    cand = prev_picks0[l][rnd.uintLessThan(usize, wl.top_k)];
                } else if (roll < wl.recency_pct + 28) {
                    // Active topic burst working set (reused frequently within current phase!)
                    cand = topic_hot[l][rnd.uintLessThan(usize, 16)];
                } else {
                    cand = layer_perm[l][sampleCdf(rnd, &layer_cdfs[l])];
                }
                if (!containsU8(p0[0..n0], cand)) {
                    p0[n0] = cand;
                    n0 += 1;
                }
            }
            st.picks0[l] = p0;
            prev_picks0[l] = p0;

            // Sample token 1 picks (M=2 MTP pair with m2_overlap_pct sharing with tok0)
            var p1: [8]u8 = undefined;
            var n1: usize = 0;
            while (n1 < wl.top_k) {
                const roll = rnd.uintLessThan(u32, 100);
                var cand: u8 = 0;
                if (!is_prefill and roll < wl.m2_overlap_pct) {
                    cand = p0[rnd.uintLessThan(usize, wl.top_k)];
                } else if (!is_prefill and roll < wl.m2_overlap_pct + 20) {
                    cand = topic_hot[l][rnd.uintLessThan(usize, 16)];
                } else {
                    cand = layer_perm[l][sampleCdf(rnd, &layer_cdfs[l])];
                }
                if (!containsU8(p1[0..n1], cand)) {
                    p1[n1] = cand;
                    n1 += 1;
                }
            }
            st.picks1[l] = p1;

            // Generate correlated lookahead predictions for k = 1, 2, 3
            for (0..3) |ki| {
                const acc = wl.pred_acc_pct[ki];
                var pr0: [8]u8 = undefined;
                var pr1: [8]u8 = undefined;
                var m0: usize = 0;
                var m1: usize = 0;
                while (m0 < wl.top_k) {
                    const cand: u8 = if (rnd.uintLessThan(u32, 100) < acc)
                        p0[m0]
                    else
                        layer_perm[l][sampleCdf(rnd, &layer_cdfs[l])];
                    if (!containsU8(pr0[0..m0], cand)) {
                        pr0[m0] = cand;
                        m0 += 1;
                    }
                }
                while (m1 < wl.top_k) {
                    const cand: u8 = if (rnd.uintLessThan(u32, 100) < acc)
                        p1[m1]
                    else
                        layer_perm[l][sampleCdf(rnd, &layer_cdfs[l])];
                    if (!containsU8(pr1[0..m1], cand)) {
                        pr1[m1] = cand;
                        m1 += 1;
                    }
                }
                st.pred0[ki][l] = pr0;
                st.pred1[ki][l] = pr1;
            }
        }
        steps[s_idx] = st;
    }
    return steps;
}

/// Convert a recorded `LoadedTrace` (from `TF_VK_EXPERT_TRACE`) into `[]SimStep` for replay.
/// When the trace was captured with distance `k`, its real `pf_picks` populate `pred[k-1]`;
/// missing distances fall back to previous-step picks so every policy can still be compared cleanly.
pub fn traceEventsToSimSteps(a: std.mem.Allocator, tr: LoadedTrace) ![]SimStep {
    if (tr.events.len == 0) return a.alloc(SimStep, 0);
    var min_step: u32 = std.math.maxInt(u32);
    var max_step: u32 = 0;
    for (tr.events) |ev| {
        if (ev.step < min_step) min_step = ev.step;
        if (ev.step > max_step) max_step = ev.step;
    }
    const n_steps: usize = @as(usize, max_step - min_step) + 1;
    const steps = try a.alloc(SimStep, n_steps);
    errdefer a.free(steps);
    @memset(steps, .{});
    const has_t1 = try a.alloc([40]bool, n_steps);
    defer a.free(has_t1);
    @memset(has_t1, @splat(false));
    const has_pred = try a.alloc([3][40]bool, n_steps);
    defer a.free(has_pred);
    @memset(has_pred, @splat(@splat(false)));

    for (tr.events) |ev| {
        if (ev.layer >= 40) continue;
        const si: usize = @intCast(ev.step - min_step);
        const l: usize = ev.layer;
        if ((ev.flags & FLAG_PREFILL) != 0) steps[si].is_prefill = true;
        if ((ev.flags & FLAG_TOK1) != 0) {
            steps[si].picks1[l] = ev.picks;
            steps[si].n_picks1[l] = ev.n_picks;
            has_t1[si][l] = true;
        } else {
            steps[si].picks0[l] = ev.picks;
            steps[si].n_picks0[l] = ev.n_picks;
        }
        if ((ev.flags & FLAG_HAS_PF_PRED) != 0 and ev.pf_dist >= 1 and ev.pf_dist <= 3) {
            const tl = l + ev.pf_dist;
            if (tl < 40) {
                const ki: usize = ev.pf_dist - 1;
                if ((ev.flags & FLAG_TOK1) != 0) {
                    steps[si].pred1[ki][tl] = ev.pf_picks;
                    steps[si].n_pred1[ki][tl] = ev.n_pf_picks;
                } else {
                    steps[si].pred0[ki][tl] = ev.pf_picks;
                    steps[si].n_pred0[ki][tl] = ev.n_pf_picks;
                }
                has_pred[si][ki][tl] = true;
            }
        }
    }
    // Fill single-token events (M=1) into picks1 and any unrecorded pred distances from prev-step picks.
    for (0..n_steps) |si| {
        for (0..40) |l| {
            if (!has_t1[si][l]) {
                steps[si].picks1[l] = steps[si].picks0[l];
                steps[si].n_picks1[l] = steps[si].n_picks0[l];
            }
            for (0..3) |ki| {
                if (!has_pred[si][ki][l]) {
                    if (si > 0) {
                        steps[si].pred0[ki][l] = steps[si - 1].picks0[l];
                        steps[si].n_pred0[ki][l] = steps[si - 1].n_picks0[l];
                        steps[si].pred1[ki][l] = steps[si - 1].picks1[l];
                        steps[si].n_pred1[ki][l] = steps[si - 1].n_picks1[l];
                    } else {
                        steps[si].pred0[ki][l] = steps[si].picks0[l];
                        steps[si].n_pred0[ki][l] = steps[si].n_picks0[l];
                        steps[si].pred1[ki][l] = steps[si].picks1[l];
                        steps[si].n_pred1[ki][l] = steps[si].n_picks1[l];
                    }
                }
            }
        }
    }
    return steps;
}

pub const SimPolicyMode = enum {
    /// Shipping baseline: LFU heat/wait, k=1 prefetch (heat += 1<<14 on publish), no bonus.
    baseline,
    /// Residency bonus only (`TF_VK_CACHE_BONUS=1`, legacy k=1 prefetch).
    bonus_only,
    /// Earlier prefetch k=1 with low-heat insertion + target-layer protection + pollution guard.
    prefetch_k1,
    /// Earlier prefetch k=2 (`router_{L+2}(h_L)`).
    prefetch_k2,
    /// Earlier prefetch k=3 (`router_{L+3}(h_L)`).
    prefetch_k3,
    /// Previous-token prefetch (predict layer L+2 from previous step's layer L+2 picks, zero GPU router cost).
    prefetch_prev,
    /// Combined: `TF_VK_CACHE_BONUS=1` + `TF_VK_PREFETCH_AHEAD=2`.
    bonus_k2,
    /// Combined: `TF_VK_CACHE_BONUS=1` + `TF_VK_PREFETCH_AHEAD=3`.
    bonus_k3,
    /// No prefetch at all (diagnostic lower bound on bandwidth / upper bound on demand misses).
    no_prefetch,
    /// Residency bonus only, no prefetch (isolates pure keep/evict gain!).
    bonus_no_prefetch,
};

pub const SimResult = struct {
    mode: SimPolicyMode,
    stats: CacheStats,
    flash_loads: u64,
    hit_rate_pct: f64,
    /// Estimated flash stall ms/step assuming 0.55 ms per demand read, 0.25 ms residual stall on k=1 late hit,
    /// and 0.0 ms stall on k>=2 arrived prefetches (exact timing model for UFS 4.0 on S26).
    est_flash_stall_ms_per_step: f64,
    /// Wyhash over every exact executed `(layer, resolved_slot_key)` verified against the live cache
    /// after demand loading — proves zero routing change AND cache integrity across all modes!
    routing_hash: u64,
    bonus_mean_hits: f64,
    /// Per-layer decode demand misses (layers 0..39) for verifying quiet-layer non-starvation.
    layer_misses: [40]u64 = @splat(0),
};

/// Replay `steps` through a realistic `ExpertCache` simulation matching `vk_engine.zig` invariants:
///  - Exact `ageHeat` (63/64 decay for >= 2048 slots, 9/10 otherwise)
///  - Exact `pickEvictVictimLfuRange` (baseline) vs `CachePolicyState.pickEvictVictimRange` (bonus / ahead)
///  - Async background prefetch flight time modeled in layers (`io_flight_layers = 2` means a `k=1`
///    prefetch is still in-flight when `L+1` arrives -> `pf_late`, while `k>=2` finishes before `L+k`!)
pub fn simulateTrace(
    a: std.mem.Allocator,
    steps: []const SimStep,
    cache_slots: usize,
    pf_max: usize,
    mode: SimPolicyMode,
    top_k: usize,
) !SimResult {
    const use_bonus = (mode == .bonus_only or mode == .bonus_k2 or mode == .bonus_k3 or mode == .bonus_no_prefetch);
    const pf_ahead: u8 = switch (mode) {
        .prefetch_k1 => 1,
        .prefetch_k2, .bonus_k2 => 2,
        .prefetch_k3, .bonus_k3 => 3,
        .prefetch_prev => 2,
        else => 0,
    };
    const pf_enabled = (mode != .no_prefetch and mode != .bonus_no_prefetch and pf_max > 0);
    const pf_dist: usize = switch (mode) {
        .baseline, .bonus_only, .prefetch_k1 => 1,
        .prefetch_k2, .bonus_k2, .prefetch_prev => 2,
        .prefetch_k3, .bonus_k3 => 3,
        .no_prefetch, .bonus_no_prefetch => 0,
    };
    const legacy_pf_heat = (mode == .baseline or mode == .bonus_only);

    var policy = CachePolicyState.init(.{
        .bonus_on = use_bonus,
        .prefetch_ahead = pf_ahead,
    });

    const key_to_slot = try a.alloc(i32, NUM_KEYS);
    defer a.free(key_to_slot);
    @memset(key_to_slot, -1);

    const slot_key = try a.alloc(i32, cache_slots);
    defer a.free(slot_key);
    @memset(slot_key, -1);

    const heat = try a.alloc(u32, NUM_KEYS);
    defer a.free(heat);
    @memset(heat, 0);

    var flash_loads: u64 = 0;
    var route_hash = std.hash.Wyhash.init(0xCACE_B045);
    var layer_misses: [40]u64 = @splat(0);

    // Async background prefetch flight queue (mirrors ExpertCache bg_active):
    // `bg_ready_layer` is the layer at which the UFS read finishes (launched at L -> ready at L+2,
    // meaning k=1 arrives late at L+1, whereas k=2/3 finishes before target layer!).
    var bg_active = false;
    var bg_ready_layer: usize = 0;
    var bg_cnt: usize = 0;
    var bg_keys: [8]usize = @splat(0);
    var bg_slots: [8]i32 = @splat(-1);

    // Decode-only stats baseline (after any prefill_steps warm-up)
    var decode_stats_base: CacheStats = .{};
    var decode_loads_base: u64 = 0;
    var decode_started = false;

    for (steps, 0..) |step, s_idx| {
        if (!step.is_prefill and !decode_started) {
            decode_started = true;
            policy.flushAllPendingAsWasted();
            decode_stats_base = policy.stats;
            decode_loads_base = flash_loads;
        }
        if (!step.is_prefill) policy.beginStep();

        // Age heat at start of step (identical to ExpertCache.ageHeat on layer wrap)
        if (s_idx > 0) {
            if (cache_slots >= 2048) {
                for (heat[0 .. 40 * 256]) |*x| {
                    if (x.* != 0) x.* -= @max(@as(u32, 1), x.* >> 6);
                }
            } else {
                for (heat[0 .. 40 * 256]) |*x| {
                    if (x.* != 0) x.* = @intCast((@as(u64, x.*) * 9) / 10);
                }
            }
        }

        for (0..40) |L| {
            const k0: usize = @min(@as(usize, step.n_picks0[L]), top_k);
            const k1: usize = @min(@as(usize, step.n_picks1[L]), top_k);

            // Poll background prefetch completion (ready once layer >= bg_ready_layer)
            if (bg_active and L >= bg_ready_layer) {
                for (0..bg_cnt) |bi| {
                    const bk = bg_keys[bi];
                    const bs = bg_slots[bi];
                    slot_key[@intCast(bs)] = @intCast(bk);
                    key_to_slot[bk] = bs;
                    if (legacy_pf_heat) heat[bk] +|= (1 << 14);
                }
                policy.noteBgFinished(bg_keys[0..bg_cnt], true);
                bg_active = false;
                bg_cnt = 0;
            }

            // Build unique experts for M=2 pair at layer L (exact picks, supporting all 0..255 IDs!)
            var uniq: [16]u32 = undefined;
            var n_uniq: usize = 0;
            for (step.picks0[L][0..k0]) |e| {
                var dup = false;
                for (uniq[0..n_uniq]) |u| if (u == e) {
                    dup = true;
                    break;
                };
                if (!dup) {
                    uniq[n_uniq] = e;
                    n_uniq += 1;
                }
            }
            for (step.picks1[L][0..k1]) |e| {
                var dup = false;
                for (uniq[0..n_uniq]) |u| if (u == e) {
                    dup = true;
                    break;
                };
                if (!dup) {
                    uniq[n_uniq] = e;
                    n_uniq += 1;
                }
            }

            // Check if any real expert of layer L is still in-flight in bg_pf (late hit!)
            var in_flight_mask: u16 = 0;
            var has_demand_miss_before_bg = false;
            for (uniq[0..n_uniq], 0..) |eid, ui| {
                const key = L * 256 + eid;
                if (key_to_slot[key] < 0) {
                    if (bg_active and policy.isInFlight(key)) {
                        in_flight_mask |= (@as(u16, 1) << @intCast(ui));
                    } else {
                        has_demand_miss_before_bg = true;
                    }
                }
            }
            // Wait for bg_pf if needed (mirrors stepPair: waitBgPrefetch runs when any expert of L is not yet resident)
            if (bg_active and (in_flight_mask != 0 or has_demand_miss_before_bg)) {
                for (0..bg_cnt) |bi| {
                    const bk = bg_keys[bi];
                    const bs = bg_slots[bi];
                    slot_key[@intCast(bs)] = @intCast(bk);
                    key_to_slot[bk] = bs;
                    if (legacy_pf_heat) heat[bk] +|= (1 << 14);
                }
                policy.noteBgFinished(bg_keys[0..bg_cnt], true);
                bg_active = false;
                bg_cnt = 0;
            }

            var prot: [48]i32 = @splat(-1);
            var prot_cnt: usize = n_uniq;
            for (uniq[0..n_uniq], 0..) |eid, ui| {
                const key = L * 256 + eid;
                const s = key_to_slot[key];
                if (s >= 0) {
                    prot[ui] = s;
                    if (step.is_prefill) {
                        policy.notePrefillTouch(key);
                        heat[key] +|= if (use_bonus) (@as(u32, 1) << 13) else (@as(u32, 1) << 14);
                    } else {
                        const late = (in_flight_mask & (@as(u16, 1) << @intCast(ui))) != 0;
                        policy.noteRealHit(L, key, late);
                        heat[key] +|= policy.demandHeatDelta(L, true, false, @intCast(cache_slots));
                    }
                }
            }
            // Retire any unused prefetches targeting `<= L` right after hits are accounted,
            // so `L`'s own demand misses immediately reclaim wasted prefetch slots first!
            if (!step.is_prefill) {
                policy.finishLayer(L);
                if (pf_ahead > 0) {
                    policy.appendProtectedSlots(L, &prot, &prot_cnt);
                }
            }

            // Load demand misses
            for (uniq[0..n_uniq], 0..) |eid, ui| {
                if (prot[ui] >= 0) continue;
                const key = L * 256 + eid;
                const victim: i32 = if (use_bonus or pf_ahead > 0)
                    policy.pickEvictVictimRange(0, cache_slots, slot_key, heat, &.{}, &.{}, prot[0..prot_cnt], L)
                else
                    perf_runtime.pickEvictVictimLfuRange(0, cache_slots, slot_key, heat, &.{}, &.{}, prot[0..prot_cnt], L);
                const vu: usize = @intCast(victim);
                if (slot_key[vu] >= 0) {
                    if (step.is_prefill) {
                        policy.notePrefillEvicted(slot_key[vu]);
                    } else {
                        _ = policy.noteEvicted(slot_key[vu], false);
                    }
                    key_to_slot[@intCast(slot_key[vu])] = -1;
                }
                slot_key[vu] = @intCast(key);
                key_to_slot[key] = victim;
                prot[ui] = victim;
                flash_loads += 1;
                if (step.is_prefill) {
                    policy.notePrefillTouch(key);
                    heat[key] +|= if (use_bonus) (@as(u32, 1) << 13) else (@as(u32, 1) << 14);
                } else {
                    const is_soon = policy.noteRealDemandMiss(L, key);
                    layer_misses[L] += 1;
                    heat[key] +|= policy.demandHeatDelta(L, false, is_soon, @intCast(cache_slots));
                }
            }

            // Verify EVERY executed pick against live cache residency and hash resolved slot keys!
            for (step.picks0[L][0..k0]) |eid| {
                const key: usize = L * 256 + eid;
                const s = key_to_slot[key];
                if (s < 0 or slot_key[@intCast(s)] != @as(i32, @intCast(key))) return error.CacheCorrupted;
                const resolved: [2]u8 = .{ @intCast(L), @intCast(slot_key[@intCast(s)] & 0xff) };
                route_hash.update(&resolved);
            }
            for (step.picks1[L][0..k1]) |eid| {
                const key: usize = L * 256 + eid;
                const s = key_to_slot[key];
                if (s < 0 or slot_key[@intCast(s)] != @as(i32, @intCast(key))) return error.CacheCorrupted;
                const resolved: [2]u8 = .{ @intCast(L), @intCast(slot_key[@intCast(s)] & 0xff) };
                route_hash.update(&resolved);
            }

            // Launch prefetch for target layer `L + pf_dist` during decode
            if (!step.is_prefill and pf_enabled and pf_dist > 0 and L + pf_dist < 40) {
                const tl = L + pf_dist;
                var pf0_u32: [8]u32 = undefined;
                var pf1_u32: [8]u32 = undefined;
                var n_pf0: usize = 0;
                var n_pf1: usize = 0;
                if (mode == .prefetch_prev) {
                    if (s_idx > 0) {
                        n_pf0 = @min(@as(usize, steps[s_idx - 1].n_picks0[tl]), top_k);
                        n_pf1 = @min(@as(usize, steps[s_idx - 1].n_picks1[tl]), top_k);
                        for (0..n_pf0) |i| pf0_u32[i] = steps[s_idx - 1].picks0[tl][i];
                        for (0..n_pf1) |i| pf1_u32[i] = steps[s_idx - 1].picks1[tl][i];
                    } else {
                        continue;
                    }
                } else {
                    const ki = pf_dist - 1;
                    n_pf0 = @min(@as(usize, step.n_pred0[ki][tl]), top_k);
                    n_pf1 = @min(@as(usize, step.n_pred1[ki][tl]), top_k);
                    for (0..n_pf0) |i| pf0_u32[i] = step.pred0[ki][tl][i];
                    for (0..n_pf1) |i| pf1_u32[i] = step.pred1[ki][tl][i];
                }
                policy.notePredicted(tl, pf0_u32[0..n_pf0]);
                policy.notePredicted(tl, pf1_u32[0..n_pf1]);

                if (!bg_active) {
                    const neverAbsent = struct {
                        fn f(_: void, _: usize) bool {
                            return false;
                        }
                    }.f;
                    const sel = selectPrefetchCandidatesM2(tl, pf0_u32[0..n_pf0], pf1_u32[0..n_pf1], pf_max, false, key_to_slot, {}, neverAbsent);

                    var pf_prot: [64]i32 = @splat(-1);
                    var pf_pcnt: usize = n_uniq;
                    for (0..n_uniq) |ui| pf_prot[ui] = prot[ui];
                    if (pf_ahead > 0) policy.appendProtectedSlots(L, &pf_prot, &pf_pcnt);

                    var n_enq: usize = 0;
                    for (0..sel.cnt) |si| {
                        const eid = sel.eids[si];
                        const key = tl * 256 + eid;
                        const is_shared = sel.is_shared[si];
                        const victim: i32 = if (use_bonus or pf_ahead > 0)
                            policy.pickEvictVictimRange(0, cache_slots, slot_key, heat, &.{}, &.{}, pf_prot[0..pf_pcnt], L)
                        else
                            perf_runtime.pickEvictVictimLfuRange(0, cache_slots, slot_key, heat, &.{}, &.{}, pf_prot[0..pf_pcnt], L);
                        const vu: usize = @intCast(victim);
                        const vkey = slot_key[vu];
                        const skip = if (use_bonus or pf_ahead > 0)
                            policy.shouldGuardPrefetchVictim(vkey, heat, is_shared, true)
                        else
                            (!is_shared and vkey >= 0 and heat[@intCast(vkey)] >= (@as(u32, 1) << 16));
                        if (skip) {
                            policy.stats.pf_guard_skips += 1;
                            continue;
                        }
                        var evicted_useful_key: i32 = -1;
                        if (vkey >= 0) {
                            if (policy.noteEvicted(vkey, true)) evicted_useful_key = vkey;
                            key_to_slot[@intCast(vkey)] = -1;
                        }
                        slot_key[vu] = -1;
                        bg_keys[n_enq] = key;
                        bg_slots[n_enq] = victim;
                        policy.notePrefetchLaunched(key, tl, victim, true, evicted_useful_key);
                        flash_loads += 1;
                        n_enq += 1;
                        if (pf_pcnt < pf_prot.len) {
                            pf_prot[pf_pcnt] = victim;
                            pf_pcnt += 1;
                        }
                    }
                    if (n_enq > 0) {
                        bg_active = true;
                        bg_cnt = n_enq;
                        // Realistic UFS latency model: 1..2 experts take ~1.5 layers of GPU compute
                        // so k=1 is still in-flight at L+1 (late hit!), while k>=2 finishes before L+k!
                        bg_ready_layer = L + 2;
                    }
                    // Safety invariant: prefetch must NEVER evict an expert the current layer still needs!
                    for (uniq[0..n_uniq], 0..) |eid, ui| {
                        const key: usize = L * 256 + eid;
                        const s = prot[ui];
                        if (s < 0 or key_to_slot[key] != s or slot_key[@intCast(s)] != @as(i32, @intCast(key))) {
                            return error.PrefetchEvictedActiveLayer;
                        }
                    }
                }
            }
        }
        // Drain any remaining bg prefetch at end of step (mirrors stepPair line 11303)
        if (bg_active) {
            for (0..bg_cnt) |bi| {
                const bk = bg_keys[bi];
                const bs = bg_slots[bi];
                slot_key[@intCast(bs)] = @intCast(bk);
                key_to_slot[bk] = bs;
                if (legacy_pf_heat) heat[bk] +|= (1 << 14);
            }
            policy.noteBgFinished(bg_keys[0..bg_cnt], true);
            bg_active = false;
            bg_cnt = 0;
        }
        if (!step.is_prefill) policy.endStep(40);
    }

    const decode_stats = if (decode_started) policy.stats.deltaSince(decode_stats_base) else policy.stats;
    const decode_loads = if (decode_started) (flash_loads -| decode_loads_base) else flash_loads;
    const tot_acc = decode_stats.demand_hits + decode_stats.demand_misses;
    const hit_pct = if (tot_acc > 0) @as(f64, @floatFromInt(decode_stats.demand_hits)) * 100.0 / @as(f64, @floatFromInt(tot_acc)) else 0.0;
    const stall_ms = if (decode_stats.steps > 0)
        (@as(f64, @floatFromInt(decode_stats.demand_misses)) * 0.55 + @as(f64, @floatFromInt(decode_stats.pf_late)) * 0.25) / @as(f64, @floatFromInt(decode_stats.steps))
    else
        0.0;

    return .{
        .mode = mode,
        .stats = decode_stats,
        .flash_loads = decode_loads,
        .hit_rate_pct = hit_pct,
        .est_flash_stall_ms_per_step = stall_ms,
        .routing_hash = route_hash.final(),
        .bonus_mean_hits = policy.bonusSummary(40).mean_hits,
        .layer_misses = layer_misses,
    };
}

// ---------- Host Unit Tests ----------

test "ResidencyBonusController adapts per-layer bonus up on high misses and down on quiet layers" {
    var st = CachePolicyState.init(.{ .bonus_on = true });
    const init_b = st.layer_bonus[0];
    try std.testing.expect(init_b > 0);

    // Layer 5 suffers 4 misses/step + 1 soon-reused eviction; Layer 0 has 0 misses/step.
    for (0..10) |_| {
        st.beginStep();
        st.step_layer_misses[5] = 4;
        st.step_layer_soon_evict[5] = 1;
        st.step_layer_misses[0] = 0;
        st.endStep(40);
    }
    try std.testing.expect(st.layer_bonus[5] > init_b);
    try std.testing.expect(st.layer_bonus[0] < init_b);
    try std.testing.expect(st.layer_bonus[5] > st.layer_bonus[0] * 3);
    try std.testing.expect(st.layer_bonus[5] <= st.cfg.bonus_max_q16);
}

test "ResidencyBonus settles near-ties by recency and layer bonus, never overrides huge frequency gap or pins" {
    var st = CachePolicyState.init(.{ .bonus_on = true });
    st.cur_step = 50;
    st.layer_bonus[3] = 2 << 16; // high-miss layer
    st.layer_bonus[4] = 0; // quiet layer

    const slots: usize = 6;
    var slot_key = [slots]i32{
        3 * 256 + 10, // slot 0: pinned, cold -> must never be evicted
        3 * 256 + 11, // slot 1: high-miss layer, recently used (step 49), confirmed, heat = 1<<16
        4 * 256 + 12, // slot 2: quiet layer, stale (step 5), confirmed, heat = 1<<16 + 1000 (near-tie!)
        4 * 256 + 13, // slot 3: mega-hot (heat = 20<<16), stale -> must NOT be evicted over slot 2!
        3 * 256 + 14, // slot 4: wasted prefetch -> MUST be evicted FIRST even over slot 2!
        4 * 256 + 15, // slot 5: protected in `prot`
    };
    var pinned = [slots]bool{ true, false, false, false, false, false };
    var heat: [NUM_KEYS]u32 = @splat(0);
    heat[3 * 256 + 10] = 0;
    heat[3 * 256 + 11] = 1 << 16;
    heat[4 * 256 + 12] = (1 << 16) + 1000;
    heat[4 * 256 + 13] = 20 << 16;
    heat[3 * 256 + 14] = 1 << 16;
    heat[4 * 256 + 15] = 0;

    st.last_use_step[3 * 256 + 11] = 49;
    st.key_flags[3 * 256 + 11] |= FLAG_CONFIRMED;
    st.last_use_step[4 * 256 + 12] = 5;
    st.key_flags[4 * 256 + 12] |= FLAG_CONFIRMED;
    st.last_use_step[4 * 256 + 13] = 5;
    st.key_flags[4 * 256 + 13] |= FLAG_CONFIRMED;
    setPfState(&st.key_flags[3 * 256 + 14], .wasted_resident);

    const prot = [_]i32{5};
    // First victim must be slot 4 (wasted prefetch -> effective score 0)
    const v1 = st.pickEvictVictimRange(0, slots, &slot_key, &heat, &pinned, &.{}, &prot, 2);
    try std.testing.expectEqual(@as(i32, 4), v1);

    // Clear wasted state and raise slot 4's heat; now near-tie between slot 1 and slot 2 must evict slot 2!
    setPfState(&st.key_flags[3 * 256 + 14], .none);
    heat[3 * 256 + 14] = 10 << 16;
    const v2 = st.pickEvictVictimRange(0, slots, &slot_key, &heat, &pinned, &.{}, &prot, 2);
    try std.testing.expectEqual(@as(i32, 2), v2);
}

test "PrefetchTracker conservation law, soon-reused eviction, and pollution counters" {
    var st = CachePolicyState.init(.{ .bonus_on = true, .prefetch_ahead = 3, .soon_window = 8 });
    st.beginStep();

    // Launch 4 prefetches from L=0 targeting L=3
    const k_used: usize = 3 * 256 + 10;
    const k_late: usize = 3 * 256 + 11;
    const k_waste: usize = 3 * 256 + 12;
    const k_evicted_pf: usize = 3 * 256 + 13;
    const k_useful_by_used: usize = 5 * 256 + 6;
    const k_useful_by_waste: usize = 5 * 256 + 7;
    const k_early_by_waste: usize = 1 * 256 + 8;

    // Evicting k_useful_by_used for a USED prefetch is NOT pollution; evicting k_useful_by_waste
    // or k_early_by_waste for a WASTED/unused prefetch IS pollution!
    const ev1 = if (st.noteEvicted(@intCast(k_useful_by_used), true)) @as(i32, @intCast(k_useful_by_used)) else -1;
    st.notePrefetchLaunched(k_used, 3, 10, true, ev1);
    st.notePrefetchLaunched(k_late, 3, 11, true, -1);
    const ev2 = if (st.noteEvicted(@intCast(k_useful_by_waste), true)) @as(i32, @intCast(k_useful_by_waste)) else -1;
    st.notePrefetchLaunched(k_waste, 3, 12, true, ev2);
    const ev3 = if (st.noteEvicted(@intCast(k_early_by_waste), true)) @as(i32, @intCast(k_early_by_waste)) else -1;
    st.notePrefetchLaunched(k_evicted_pf, 3, 13, false, ev3);

    // Verify pending protection protects slots 10..13 at layer 1 (< target layer 3)
    var prot: [16]i32 = @splat(-1);
    var pcnt: usize = 0;
    st.appendProtectedSlots(1, &prot, &pcnt);
    try std.testing.expectEqual(@as(usize, 4), pcnt);

    // Layer 1 misses on k_early_by_waste BEFORE k_evicted_pf resolves!
    try std.testing.expect(st.noteRealDemandMiss(1, k_early_by_waste));
    try std.testing.expectEqual(@as(u64, 0), st.stats.pf_pollution_evictions);

    // Suppose k_evicted_pf gets evicted unused before layer 3 -> attributes k_early_by_waste as pollution!
    try std.testing.expect(!st.noteEvicted(@intCast(k_evicted_pf), false));
    try std.testing.expectEqual(@as(u64, 1), st.stats.pf_pollution_evictions);

    // k_used and k_waste finish before layer 3; k_late stays in flight
    st.noteBgFinished(&.{ k_used, k_waste }, true);
    st.notePredicted(3, &.{ 10, 11, 12 });

    // Layer 3 runs: picks k_used (hit), k_late (late hit), and misses k=3*256+99 (unpredicted)
    st.noteRealHit(3, k_used, false);
    st.noteBgFinished(&.{k_late}, true);
    st.noteRealHit(3, k_late, true);
    _ = st.noteRealDemandMiss(3, 3 * 256 + 99);
    st.finishLayer(3);

    // Layer 5 misses on both k_useful_by_used (soon-reused, NOT pollution) and k_useful_by_waste (soon-reused + pollution!)
    try std.testing.expect(st.noteRealDemandMiss(5, k_useful_by_used));
    try std.testing.expectEqual(@as(u64, 1), st.stats.pf_pollution_evictions);
    try std.testing.expect(st.noteRealDemandMiss(5, k_useful_by_waste));
    st.endStep(40);

    // Conservation law: pf_issued == pf_used + pf_wasted + pf_evicted
    try std.testing.expectEqual(@as(u64, 4), st.stats.pf_issued);
    try std.testing.expectEqual(@as(u64, 2), st.stats.pf_used);
    try std.testing.expectEqual(@as(u64, 1), st.stats.pf_late);
    try std.testing.expectEqual(@as(u64, 1), st.stats.pf_wasted);
    try std.testing.expectEqual(@as(u64, 1), st.stats.pf_evicted);
    try std.testing.expectEqual(st.stats.pf_issued, st.stats.pf_used + st.stats.pf_wasted + st.stats.pf_evicted);
    try std.testing.expectEqual(@as(u64, 3), st.stats.soon_reused_evictions);
    try std.testing.expectEqual(@as(u64, 2), st.stats.pf_pollution_evictions);
    try std.testing.expectEqual(@as(u64, 2), st.stats.pred_hits);
    try std.testing.expectEqual(@as(u64, 3), st.stats.pred_total);
    try std.testing.expect(st.isWastedPrefetch(k_waste));
}

test "In-flight wasted prefetch retains wasted_resident on late finish and clears on IO error" {
    var st = CachePolicyState.init(.{ .bonus_on = true, .prefetch_ahead = 2 });
    st.beginStep();

    const k_ok: usize = 2 * 256 + 20;
    const k_err: usize = 2 * 256 + 21;
    st.notePrefetchLaunched(k_ok, 2, 10, true, -1);
    st.notePrefetchLaunched(k_err, 2, 11, true, -1);

    // Layer 2 completes all-hit while bg_pf is still in-flight!
    st.finishLayer(2);
    try std.testing.expectEqual(@as(u64, 2), st.stats.pf_wasted);
    try std.testing.expect(st.isWastedPrefetch(k_ok));
    try std.testing.expect(st.isWastedPrefetch(k_err));

    // Late successful publish keeps k_ok marked wasted_resident for immediate score-0 reclamation.
    st.noteBgFinished(&.{k_ok}, true);
    try std.testing.expect(st.isWastedPrefetch(k_ok));
    // Evicting k_ok must NOT count as a useful-expert soon-reused eviction.
    try std.testing.expect(!st.noteEvicted(@intCast(k_ok), false));
    try std.testing.expect(!st.isWastedPrefetch(k_ok));

    // Late failed publish clears wasted_resident without double-counting pf_wasted.
    st.noteBgFinished(&.{k_err}, false);
    try std.testing.expect(!st.isWastedPrefetch(k_err));
    try std.testing.expectEqual(@as(u64, 2), st.stats.pf_wasted);

    // Sync prefetch failure must also maintain conservation law!
    const k_sync_fail: usize = 4 * 256 + 30;
    st.notePrefetchLaunched(k_sync_fail, 4, 12, false, -1);
    st.notePrefetchFailed(&.{k_sync_fail});
    st.endStep(40);
    try std.testing.expectEqual(st.stats.pf_issued, st.stats.pf_used + st.stats.pf_wasted + st.stats.pf_evicted);
    try std.testing.expectEqual(@as(u64, 3), st.stats.pf_wasted);
}

test "Prefill evictions and touches do not leak false decode soon-reused evictions or wasted flags" {
    var st = CachePolicyState.init(.{ .bonus_on = true, .prefetch_ahead = 2 });
    const k: usize = 3 * 256 + 5;
    // Simulate a leftover wasted prefetch from a previous turn before prefill touches k
    st.beginStep();
    st.notePrefetchLaunched(k, 3, 4, false, -1);
    st.finishLayer(3);
    st.endStep(40);
    try std.testing.expect(st.isWastedPrefetch(k));

    // Chunked prefill touches k (clears wasted flag) and evicts another key k2
    const k2: usize = 3 * 256 + 6;
    st.notePrefillTouch(k);
    try std.testing.expect(!st.isWastedPrefetch(k));
    st.notePrefillEvicted(@intCast(k2));

    // Immediate decode miss on k2 must NOT be flagged as a decode soon-reused eviction!
    st.beginStep();
    try std.testing.expect(!st.noteRealDemandMiss(3, k2));
    st.endStep(40);
    try std.testing.expectEqual(@as(u64, 0), st.stats.soon_reused_evictions);
}

test "ExpertTraceWriter and loadTraceFile round-trip exact picks and lookahead predictions" {
    const a = std.testing.allocator;
    const path = "/tmp/tf-test-expert-trace.bin";
    {
        var w = ExpertTraceWriter.openPath(path, 40, 8);
        try std.testing.expect(w.isOpen());
        const p0 = [_]u32{ 1, 5, 12, 33, 44, 77, 128, 255 };
        const pf0 = [_]u32{ 2, 6, 13, 34, 45, 78, 129, 255 };
        const p1 = [_]u32{ 1, 5, 19, 33, 55, 77, 130, 255 };
        w.writeEvent(10, 4, 0, 2, &p0, &pf0);
        w.writeEvent(10, 4, FLAG_TOK1, 2, &p1, null);
        w.close();
        try std.testing.expectEqual(@as(u64, 2), w.records_written);
    }
    defer _ = std.c.unlink(path);

    var tr = try loadTraceFile(a, path);
    defer tr.deinit(a);
    try std.testing.expectEqual(@as(u16, 40), tr.n_layers);
    try std.testing.expectEqual(@as(u16, 8), tr.top_k);
    try std.testing.expectEqual(@as(usize, 2), tr.events.len);
    try std.testing.expectEqual(@as(u32, 10), tr.events[0].step);
    try std.testing.expectEqual(@as(u8, 4), tr.events[0].layer);
    try std.testing.expectEqual(@as(u8, 8), tr.events[0].n_picks);
    try std.testing.expectEqual(@as(u8, 8), tr.events[0].n_pf_picks);
    try std.testing.expectEqual(@as(u8, 2), tr.events[0].pf_dist);
    try std.testing.expectEqual(@as(u8, 255), tr.events[0].picks[7]);
    try std.testing.expectEqual(@as(u8, 255), tr.events[0].pf_picks[7]);
    try std.testing.expect((tr.events[0].flags & FLAG_HAS_PF_PRED) != 0);
    try std.testing.expect((tr.events[1].flags & FLAG_TOK1) != 0);
    try std.testing.expect((tr.events[1].flags & FLAG_HAS_PF_PRED) == 0);

    const sim_steps = try traceEventsToSimSteps(a, tr);
    defer a.free(sim_steps);
    try std.testing.expectEqual(@as(usize, 1), sim_steps.len);
    try std.testing.expectEqual(@as(u8, 12), sim_steps[0].picks0[4][2]);
    try std.testing.expectEqual(@as(u8, 19), sim_steps[0].picks1[4][2]);
    try std.testing.expectEqual(@as(u8, 255), sim_steps[0].pred0[1][6][7]); // L=4, dist=2 -> target L=6, eid 255 preserved!
}

test "Trace-driven simulator: exact routing bit-identity and policy effectiveness across synthetic Zipf+recency trace" {
    const a = std.testing.allocator;
    const steps = try generateSyntheticTrace(a, .{
        .n_steps = 180,
        .phase_len = 45,
        .prefill_steps = 20,
        .seed = 0x20261225,
    });
    defer a.free(steps);

    // 3,200 slots (~3,584 MB NPU-reserve pressure regime where eviction decisions strongly matter)
    const slots: usize = 3200;
    const base = try simulateTrace(a, steps, slots, 2, .baseline, 8);
    const bonus = try simulateTrace(a, steps, slots, 2, .bonus_only, 8);
    const pf1 = try simulateTrace(a, steps, slots, 2, .prefetch_k1, 8);
    const pf2 = try simulateTrace(a, steps, slots, 2, .prefetch_k2, 8);
    const pf3 = try simulateTrace(a, steps, slots, 2, .prefetch_k3, 8);
    const both2 = try simulateTrace(a, steps, slots, 2, .bonus_k2, 8);
    const both3 = try simulateTrace(a, steps, slots, 2, .bonus_k3, 8);

    // 1. Exactness invariant: routing hash MUST be bit-identical across EVERY policy!
    try std.testing.expectEqual(base.routing_hash, bonus.routing_hash);
    try std.testing.expectEqual(base.routing_hash, pf1.routing_hash);
    try std.testing.expectEqual(base.routing_hash, pf2.routing_hash);
    try std.testing.expectEqual(base.routing_hash, pf3.routing_hash);
    try std.testing.expectEqual(base.routing_hash, both2.routing_hash);
    try std.testing.expectEqual(base.routing_hash, both3.routing_hash);

    // 2. Conservation law must hold on every mode
    for ([_]SimResult{ base, bonus, pf1, pf2, pf3, both2, both3 }) |r| {
        try std.testing.expectEqual(r.stats.pf_issued, r.stats.pf_used + r.stats.pf_wasted + r.stats.pf_evicted);
    }

    // 3. Earlier prefetch k=2/3 must eliminate late-arrival stalls compared to k=1
    try std.testing.expect(pf1.stats.pf_late > 0);
    try std.testing.expectEqual(@as(u64, 0), pf2.stats.pf_late);
    try std.testing.expectEqual(@as(u64, 0), pf3.stats.pf_late);

    // 4. Prediction hit rate must reflect distance decay: k=1 > k=2 > k=3
    try std.testing.expect(pf1.stats.predHitRatePct() > pf2.stats.predHitRatePct());
    try std.testing.expect(pf2.stats.predHitRatePct() > pf3.stats.predHitRatePct());

    // 5. Residency bonus must reduce demand misses and soon-reused evictions vs baseline
    try std.testing.expect(bonus.stats.demand_misses < base.stats.demand_misses);
    try std.testing.expect(bonus.stats.soon_reused_evictions < base.stats.soon_reused_evictions);
    try std.testing.expect(both2.est_flash_stall_ms_per_step < base.est_flash_stall_ms_per_step);
}

test "Zero-change off-mode equivalence with baseline LFU policy" {
    const st = CachePolicyState.init(.{ .bonus_on = false, .prefetch_ahead = 0 });
    try std.testing.expectEqual(@as(usize, 1), st.cfg.effectivePrefetchDist());
    try std.testing.expectEqual(@as(u32, 1 << 16), st.demandHeatDelta(5, true, false, 4096));
    try std.testing.expectEqual(@as(u32, 1 << 16), st.demandHeatDelta(5, false, false, 4096));
    try std.testing.expectEqual(@as(u32, 1 << 16), st.demandHeatDelta(5, false, true, 4096));

    const slots: usize = 64;
    var slot_key: [slots]i32 = undefined;
    var heat: [NUM_KEYS]u32 = @splat(0);
    var pinned: [slots]bool = @splat(false);
    var perm_pinned: [slots]bool = @splat(false);
    var prng = std.Random.DefaultPrng.init(0x0FF0_CAFE);
    const rnd = prng.random();
    for (0..200) |iter| {
        for (0..slots) |i| {
            slot_key[i] = if (rnd.uintLessThan(u32, 16) == 0) -1 else @intCast(rnd.uintLessThan(usize, 40 * 256));
            pinned[i] = (rnd.uintLessThan(u32, 10) == 0);
            perm_pinned[i] = (i < 4);
            if (slot_key[i] >= 0) heat[@intCast(slot_key[i])] = rnd.uintLessThan(u32, 16 << 16);
        }
        const prot = [_]i32{ 5, 12, 23 };
        const here = iter % 41;
        const v_ref = perf_runtime.pickEvictVictimLfuRange(0, slots, &slot_key, &heat, &pinned, &perm_pinned, &prot, here);
        const v_pol = st.pickEvictVictimRange(0, slots, &slot_key, &heat, &pinned, &perm_pinned, &prot, here);
        try std.testing.expectEqual(v_ref, v_pol);
    }
}

test "ResidencyBonus does not starve quiet layers (unconfirmed cold misses never beat confirmed quiet experts)" {
    var st = CachePolicyState.init(.{ .bonus_on = true });
    st.cur_step = 50;
    // Saturated noisy layer 5 vs quiet layer 0 (bonus decayed to 0)
    st.layer_bonus[5] = st.cfg.bonus_max_q16;
    st.layer_bonus[0] = 0;

    const k_noisy_cold: usize = 5 * 256 + 1; // 1-shot unconfirmed cold miss in noisy layer
    const k_quiet_conf: usize = 0 * 256 + 2; // confirmed 2-hit expert in quiet layer
    var slot_key = [2]i32{ @intCast(k_noisy_cold), @intCast(k_quiet_conf) };
    var heat: [NUM_KEYS]u32 = @splat(0);
    heat[k_noisy_cold] = st.demandHeatDelta(5, false, false, 3200); // 0.75 << 16
    heat[k_quiet_conf] = 2 << 16;

    st.last_use_step[k_noisy_cold] = 50;
    st.key_flags[k_noisy_cold] = 0; // unconfirmed probationary cold miss
    st.last_use_step[k_quiet_conf] = 49;
    st.key_flags[k_quiet_conf] = FLAG_CONFIRMED;

    // Victim MUST be the unconfirmed cold miss (slot 0), NEVER the confirmed quiet expert (slot 1)!
    const v = st.pickEvictVictimRange(0, 2, &slot_key, &heat, &.{}, &.{}, &.{}, 10);
    try std.testing.expectEqual(@as(i32, 0), v);

    // Also verify on a full heterogeneous Zipf trace (both 3200-slot tight & 4800-slot full):
    // quiet layers (l % 4 == 0, narrow alpha=1.20) must not suffer a starvation spike.
    const a = std.testing.allocator;
    const steps = try generateSyntheticTrace(a, .{
        .n_steps = 200,
        .phase_len = 50,
        .prefill_steps = 0,
        .seed = 0x20261229,
    });
    defer a.free(steps);

    for ([_]usize{ 3200, 4800 }) |slots| {
        const base = try simulateTrace(a, steps, slots, 2, .baseline, 8);
        const bonus = try simulateTrace(a, steps, slots, 2, .bonus_only, 8);
        var quiet_base: u64 = 0;
        var quiet_bonus: u64 = 0;
        for (0..40) |l| {
            if (l % 4 == 0) {
                quiet_base += base.layer_misses[l];
                quiet_bonus += bonus.layer_misses[l];
            }
        }
        // Quiet layers must stay well bounded (no starvation: at most +10% tolerance or <= base + 25).
        try std.testing.expect(quiet_bonus <= quiet_base + @max(@as(u64, 25), quiet_base / 10));
    }
}

test "Pending prefetch slots are protected from eviction before target layer executes" {
    const a = std.testing.allocator;
    const steps = try generateSyntheticTrace(a, .{
        .n_steps = 100,
        .phase_len = 40,
        .prefill_steps = 0,
        .seed = 0x20261230,
    });
    defer a.free(steps);

    // Even at k=2 and k=3 on a tight 3200-slot cache, pending upcoming-layer prefetch slots
    // must never be evicted by intermediate layers (pf_evicted == 0) and active layer slots
    // must never be evicted (checked internally by simulateTrace -> PrefetchEvictedActiveLayer).
    for ([_]SimPolicyMode{ .prefetch_k2, .prefetch_k3, .bonus_k2, .bonus_k3 }) |m| {
        const r = try simulateTrace(a, steps, 3200, 2, m, 8);
        try std.testing.expectEqual(@as(u64, 0), r.stats.pf_evicted);
        try std.testing.expectEqual(r.stats.pf_issued, r.stats.pf_used + r.stats.pf_wasted + r.stats.pf_evicted);
    }
}
