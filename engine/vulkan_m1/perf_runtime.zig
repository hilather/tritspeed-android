//! Performance & heat runtime helpers for Cinder fork (Section 5):
//!  - 5a: Mid-run token pace cap (`tf_vk_chat_set_pace`) with <=50ms stop-responsive sleep slices
//!  - 5b: Live per-reply stats snapshot (`TfStats` / `tf_vk_chat_stats`)
//!  - 5e: Persistent expert heat file (`expert_heat.bin`, atomic temp+rename, shard fingerprint check)
//!        and top-K expert selection for permanent cache pinning
const std = @import("std");

pub const HEAT_MAGIC: [8]u8 = .{ 'T', 'F', 'H', 'E', 'A', 'T', '0', '1' };
pub const HEAT_VERSION: u32 = 1;
pub const HEAT_LAYERS: usize = 41;
pub const HEAT_EXPERTS: usize = 256;
pub const HEAT_TOTAL_KEYS: usize = HEAT_LAYERS * HEAT_EXPERTS;
pub const HEAT_HEADER_BYTES: usize = 32;
pub const HEAT_FILE_BYTES: usize = HEAT_HEADER_BYTES + HEAT_TOTAL_KEYS * @sizeOf(u64);

/// Plain C ABI struct filled by `tf_vk_chat_stats(*TfStats)`.
pub const TfStats = extern struct {
    generated: u32 = 0,
    decode_ms: u32 = 0,
    prefill_tokens: u32 = 0,
    prefill_ms: u32 = 0,
    mtp_accepted: u32 = 0,
    mtp_drafted: u32 = 0,
    cache_hits: u64 = 0,
    cache_misses: u64 = 0,
    first256_tps: f32 = 0.0,
    last256_tps: f32 = 0.0,
    pace_tps: f32 = 0.0,
    pinned_slots: u32 = 0,
    cache_slots: u32 = 0,
    /// Prompt reading progress for the app's long-document wait line (appended; older apps ignore them).
    prompt_tokens_done: u32 = 0,
    prompt_tokens_total: u32 = 0,
    /// Actual prompt-reading backend active on the loaded engine: 1 = Hexagon NPU, 0 = Vulkan GPU.
    prefill_npu: u32 = 0,
};

/// Thread-safe stats snapshot for `tf_vk_chat_stats`, polled about once a second while the engine decodes.
/// A tiny spin lock (acquire/release) instead of the earlier seq-lock, whose plain data copy could tear on
/// ARM64 and whose fallback returned an unchecked copy. Writers store once per token or prefill chunk.
pub const LiveStats = struct {
    lock: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    data: TfStats = .{},

    fn acquire(self: *LiveStats) void {
        while (self.lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
    }

    pub fn store(self: *LiveStats, s: TfStats) void {
        self.acquire();
        self.data = s;
        self.lock.store(0, .release);
    }

    pub fn load(self: *LiveStats) TfStats {
        self.acquire();
        const copy = self.data;
        self.lock.store(0, .release);
        return copy;
    }
};

/// Global atomic pace target (tokens/sec; 0 = uncapped).
pub var global_pace_tps_bits = std.atomic.Value(u32).init(0);

pub fn setGlobalPace(tps: f32) void {
    const clean: f32 = if (std.math.isFinite(tps) and tps > 0.0) @min(tps, 1000.0) else 0.0;
    global_pace_tps_bits.store(@bitCast(clean), .release);
}

pub fn getGlobalPace() f32 {
    return @bitCast(global_pace_tps_bits.load(.acquire));
}

/// Token-rate pacer for decode only (never used during prompt prefill).
/// Accepts injectable clock/sleep callbacks so host tests can verify exact timing deterministically.
pub const Pacer = struct {
    active_tps: f32 = 0.0,
    origin_ns: u64 = 0,
    tokens_since_origin: u64 = 0,

    pub fn reset(self: *Pacer) void {
        self.active_tps = 0.0;
        self.origin_ns = 0;
        self.tokens_since_origin = 0;
    }

    /// Wait after emitting `emitted_now` tokens (1 for single token, 2 for accepted MTP pair).
    /// Sleeps in slices of at most 50 ms, checking `stopped` and dynamic pace changes after each slice.
    pub fn paceAfterEmit(
        self: *Pacer,
        emitted_now: u32,
        stopped: *const std.atomic.Value(bool),
        pace_bits: *const std.atomic.Value(u32),
        ctx: anytype,
        nowFn: fn (@TypeOf(ctx)) u64,
        sleepFn: fn (@TypeOf(ctx), u64) void,
    ) void {
        if (emitted_now == 0) return;
        const target_tps: f32 = @bitCast(pace_bits.load(.acquire));
        if (!(target_tps > 0.0) or !std.math.isFinite(target_tps)) {
            self.active_tps = 0.0;
            self.tokens_since_origin = 0;
            return;
        }

        const now0 = nowFn(ctx);
        if (self.active_tps != target_tps or self.origin_ns == 0) {
            self.active_tps = target_tps;
            self.origin_ns = now0;
            self.tokens_since_origin = emitted_now;
        } else {
            self.tokens_since_origin += emitted_now;
        }

        const ns_per_tok: f64 = 1_000_000_000.0 / @as(f64, target_tps);
        const target_elapsed: u64 = @intFromFloat(@round(@as(f64, @floatFromInt(self.tokens_since_origin)) * ns_per_tok));
        const deadline = self.origin_ns +| target_elapsed;

        const max_slice_ns: u64 = 50 * 1_000_000; // 50 ms slices so Stop returns well under 100 ms
        while (!stopped.load(.acquire)) {
            const cur_tps: f32 = @bitCast(pace_bits.load(.acquire));
            if (!(cur_tps > 0.0) or !std.math.isFinite(cur_tps)) {
                self.active_tps = 0.0;
                self.tokens_since_origin = 0;
                return;
            }
            if (cur_tps != self.active_tps) {
                // Pace changed mid-sleep: re-anchor cleanly at the new rate.
                self.active_tps = cur_tps;
                self.origin_ns = nowFn(ctx);
                self.tokens_since_origin = 0;
                return;
            }
            const cur = nowFn(ctx);
            if (cur >= deadline) return;
            const rem = deadline - cur;
            sleepFn(ctx, @min(rem, max_slice_ns));
        }
    }
};

pub fn monotonicNowNs(_: void) u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub fn posixSleepNs(_: void, ns: u64) void {
    var req: std.c.timespec = .{
        .sec = @intCast(ns / 1_000_000_000),
        .nsec = @intCast(ns % 1_000_000_000),
    };
    _ = std.c.nanosleep(&req, null);
}

// ---------- 5e: Persistent Expert Heat File & Top-K Pin Selection ----------

pub const HeatEntry = struct {
    key: u32, // layer * 256 + eid
    count: u64,
};

fn readExact(fd: std.c.fd_t, buf: []u8) bool {
    var off: usize = 0;
    while (off < buf.len) {
        const n = std.c.read(fd, buf[off..].ptr, buf.len - off);
        if (n <= 0) return false;
        off += @intCast(n);
    }
    return true;
}

fn writeExact(fd: std.c.fd_t, buf: []const u8) bool {
    var off: usize = 0;
    while (off < buf.len) {
        const n = std.c.write(fd, buf[off..].ptr, buf.len - off);
        if (n <= 0) return false;
        off += @intCast(n);
    }
    return true;
}

/// Load `expert_heat.bin` into `counts` if present, valid, and matching `expected_sig`.
/// Returns true if loaded cleanly, false if absent, corrupt, or fingerprint-mismatched (leaving `counts` untouched).
pub fn loadHeatFile(path_z: [*:0]const u8, expected_sig: u64, counts: *[HEAT_TOTAL_KEYS]u64) bool {
    const fd = std.c.open(path_z, .{ .ACCMODE = .RDONLY });
    if (fd < 0) return false;
    defer _ = std.c.close(fd);

    var hdr: [HEAT_HEADER_BYTES]u8 = undefined;
    if (!readExact(fd, &hdr)) return false;
    if (!std.mem.eql(u8, hdr[0..8], &HEAT_MAGIC)) return false;
    if (std.mem.readInt(u32, hdr[8..12], .little) != HEAT_VERSION) return false;
    if (std.mem.readInt(u32, hdr[12..16], .little) != HEAT_LAYERS) return false;
    if (std.mem.readInt(u32, hdr[16..20], .little) != HEAT_EXPERTS) return false;
    const sig = std.mem.readInt(u64, hdr[24..32], .little);
    if (sig != expected_sig) return false;

    var raw: [HEAT_TOTAL_KEYS * @sizeOf(u64)]u8 = undefined;
    if (!readExact(fd, &raw)) return false;
    for (0..HEAT_TOTAL_KEYS) |i| {
        counts[i] = std.mem.readInt(u64, raw[i * 8 ..][0..8], .little);
    }
    return true;
}

/// Atomically save `counts` and `sig` to `path` via `<path>.tmp` + fsync + rename.
pub fn saveHeatFileAtomic(a: std.mem.Allocator, path: []const u8, sig: u64, counts: *const [HEAT_TOTAL_KEYS]u64) bool {
    const tmp_path = std.fmt.allocPrintSentinel(a, "{s}.tmp", .{path}, 0) catch return false;
    defer a.free(tmp_path);
    const dst_path = std.fmt.allocPrintSentinel(a, "{s}", .{path}, 0) catch return false;
    defer a.free(dst_path);

    const fd = std.c.open(tmp_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
    if (fd < 0) return false;

    var hdr: [HEAT_HEADER_BYTES]u8 = @splat(0);
    @memcpy(hdr[0..8], &HEAT_MAGIC);
    std.mem.writeInt(u32, hdr[8..12], HEAT_VERSION, .little);
    std.mem.writeInt(u32, hdr[12..16], HEAT_LAYERS, .little);
    std.mem.writeInt(u32, hdr[16..20], HEAT_EXPERTS, .little);
    std.mem.writeInt(u64, hdr[24..32], sig, .little);

    const raw = a.alloc(u8, HEAT_TOTAL_KEYS * @sizeOf(u64)) catch {
        _ = std.c.close(fd);
        _ = std.c.unlink(tmp_path.ptr);
        return false;
    };
    defer a.free(raw);
    for (0..HEAT_TOTAL_KEYS) |i| {
        std.mem.writeInt(u64, raw[i * 8 ..][0..8], counts[i], .little);
    }

    const ok_w = writeExact(fd, &hdr) and writeExact(fd, raw);
    if (ok_w) {
        _ = std.c.fsync(fd);
    }
    _ = std.c.close(fd);
    if (!ok_w) {
        _ = std.c.unlink(tmp_path.ptr);
        return false;
    }
    if (std.c.rename(tmp_path.ptr, dst_path.ptr) != 0) {
        _ = std.c.unlink(tmp_path.ptr);
        return false;
    }
    return true;
}

/// Select up to `max_take` experts with non-zero heat (for layers `0..n_layers`), sorted descending by count.
pub fn selectTopHotExperts(
    a: std.mem.Allocator,
    counts: *const [HEAT_TOTAL_KEYS]u64,
    n_layers: usize,
    max_take: usize,
) ![]HeatEntry {
    if (max_take == 0) return a.alloc(HeatEntry, 0);
    const lim_layers = @min(n_layers, HEAT_LAYERS);
    var list: std.ArrayList(HeatEntry) = .empty;
    errdefer list.deinit(a);

    for (0..lim_layers) |l| {
        for (0..HEAT_EXPERTS) |e| {
            const key = l * HEAT_EXPERTS + e;
            if (counts[key] > 0) {
                try list.append(a, .{ .key = @intCast(key), .count = counts[key] });
            }
        }
    }
    std.mem.sort(HeatEntry, list.items, {}, struct {
        fn lt(_: void, x: HeatEntry, y: HeatEntry) bool {
            if (x.count != y.count) return x.count > y.count;
            return x.key < y.key;
        }
    }.lt);
    if (list.items.len > max_take) {
        list.shrinkRetainingCapacity(max_take);
    }
    return list.toOwnedSlice(a);
}

/// A pack counts as mostly one-plane when its two-plane experts need at most 1/8 of the bytes its one-plane ones
/// do (a two-plane record is twice as large). A pack with no two-plane expert has its own layout.
pub fn mostlyOnePlane(n_one: u32, n_two: u32) bool {
    return n_two > 0 and @as(u64, n_two) * 2 * 8 <= n_one;
}

pub const PoolSplit = struct { main: u32, aux: u32 };

/// Slots for a mostly-one-plane pack: every two-plane expert gets a slot (up to 1/8 of the cache), the rest goes to
/// one-plane slots, and neither pool is larger than the experts that can use it.
pub fn splitMostlyOnePlane(total_bytes: usize, per_one: usize, per_two: usize, n_one: u32, n_two: u32) PoolSplit {
    const aux: usize = @max(@as(usize, 16), @min(@as(usize, n_two), total_bytes / 8 / per_two));
    const rest = total_bytes -| aux * per_two;
    const main: usize = @max(@as(usize, 16), @min(@as(usize, n_one), rest / per_one));
    return .{ .main = @intCast(main), .aux = @intCast(aux) };
}

test "mostly-one-plane packs get slots for every expert when they fit" {
    try std.testing.expect(mostlyOnePlane(7450, 53));
    try std.testing.expect(!mostlyOnePlane(7503, 0));
    try std.testing.expect(!mostlyOnePlane(2099, 8397)); // twinplane keeps its split
    const one: usize = 688128 + 256 + 12;
    const two: usize = 1376256 + 256 + 12;
    const mb: usize = 1024 * 1024;
    const full = splitMostlyOnePlane(5300 * mb, one, two, 7450, 53);
    try std.testing.expectEqual(@as(u32, 7450), full.main);
    try std.testing.expectEqual(@as(u32, 53), full.aux);
    const small = splitMostlyOnePlane(3000 * mb, one, two, 7450, 53);
    try std.testing.expectEqual(@as(u32, 53), small.aux);
    try std.testing.expect(small.main < 7450 and small.main > 4000);
    try std.testing.expect(@as(usize, small.main) * one + @as(usize, small.aux) * two <= 3000 * mb);
}

/// Shared eviction victim selector used by both ExpertCache and host unit tests.
/// Never returns a slot marked `pinned[i]` or `perm_pinned[i]` or listed in `prot`.
pub fn pickEvictVictimLfuRange(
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
    var best_heat: u64 = 0;
    var best_wait: u64 = 1;
    const groups: u64 = 41;
    var wait_lut: [41]u64 = undefined;
    for (0..41) |lk| {
        wait_lut[lk] = groups + ((@as(u64, lk) + groups - here - 1) % groups) + 1;
    }
    const has_pin = pinned.len >= hi;
    const has_perm = perm_pinned.len >= hi;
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
        const h: u64 = heat[ku];
        const lk: usize = ku >> 8;
        const wait: u64 = if (lk < 41) wait_lut[lk] else groups + ((@as(u64, lk) + groups - here - 1) % groups) + 1;
        if (best < 0 or h * best_wait < best_heat * wait) {
            var is_prot = false;
            for (prot) |ps| if (ps == si) {
                is_prot = true;
                break;
            };
            if (is_prot) continue;
            best = si;
            best_heat = h;
            best_wait = wait;
        }
    }
    if (best >= 0) return best;
    for (lo..hi) |i| {
        if (!(perm_pinned.len > i and perm_pinned[i])) return @intCast(i);
    }
    return @intCast(lo);
}

pub fn pickEvictVictimLfu(
    slots: usize,
    slot_key: []const i32,
    heat: []const u32,
    pinned: []const bool,
    perm_pinned: []const bool,
    prot: []const i32,
    here: u64,
) i32 {
    return pickEvictVictimLfuRange(0, slots, slot_key, heat, pinned, perm_pinned, prot, here);
}

/// Adaptive flash-idle gate for the speculative prefetch router (`s_pf_router_logits`).
/// When enabled (`TF_VK_PF_AUTO=1` or `=N` consecutive zero-miss steps), pauses the next-layer
/// prefetch router once `idle_steps_req` consecutive decode steps incur zero demand flash misses,
/// saving ~39.2 MB/step of BF16 router reads when experts are resident in RAM. Re-enables immediately
/// on the first demand miss (zero lag on topic shifts).
pub const PrefetchGate = struct {
    enabled: bool = false,
    idle_steps_req: u32 = 2,
    zero_miss_streak: u32 = 0,
    active: bool = true,
    steps_skipped: u64 = 0,

    pub fn init(enabled: bool, idle_steps_req: u32) PrefetchGate {
        return .{
            .enabled = enabled,
            .idle_steps_req = @max(@as(u32, 1), idle_steps_req),
            .zero_miss_streak = 0,
            .active = true,
            .steps_skipped = 0,
        };
    }

    pub fn reset(self: *PrefetchGate) void {
        self.zero_miss_streak = 0;
        self.active = true;
    }

    pub fn observeStep(self: *PrefetchGate, step_misses: u64) void {
        if (!self.enabled) {
            self.active = true;
            return;
        }
        if (!self.active) self.steps_skipped +|= 1;
        if (step_misses == 0) {
            self.zero_miss_streak +|= 1;
            if (self.zero_miss_streak >= self.idle_steps_req) {
                self.active = false;
            }
        } else {
            self.zero_miss_streak = 0;
            self.active = true;
        }
    }

    pub fn shouldPrefetch(self: *const PrefetchGate, pf_max: usize) bool {
        if (pf_max == 0) return false;
        if (!self.enabled) return true;
        return self.active;
    }
};

// ---------- Expert prefetch diagnostics & CPU-side predictor (TF_VK_PF_CPU) ----------

/// Cumulative expert-prefetch accounting printed alongside VK_STEP_TIMING.
/// Conservation laws (once in-flight prefetches settle):
///   pf_issued == pf_used + pf_unused + pf_evicted
///   demand_misses == miss_pred + miss_unpred
/// `pf_late` is the subset of `pf_used` whose background read was still in flight when the
/// target layer started (so it triggered a waitBgPrefetch stall inside demand_ns).
pub const PrefetchStats = struct {
    pf_issued: u64 = 0,
    pf_used: u64 = 0,
    pf_unused: u64 = 0,
    pf_late: u64 = 0,
    miss_pred: u64 = 0,
    miss_unpred: u64 = 0,
    pf_evicted: u64 = 0,

    pub fn deltaSince(self: PrefetchStats, base: PrefetchStats) PrefetchStats {
        return .{
            .pf_issued = self.pf_issued -| base.pf_issued,
            .pf_used = self.pf_used -| base.pf_used,
            .pf_unused = self.pf_unused -| base.pf_unused,
            .pf_late = self.pf_late -| base.pf_late,
            .miss_pred = self.miss_pred -| base.miss_pred,
            .miss_unpred = self.miss_unpred -| base.miss_unpred,
            .pf_evicted = self.pf_evicted -| base.pf_evicted,
        };
    }

    pub fn add(self: *PrefetchStats, d: PrefetchStats) void {
        self.pf_issued += d.pf_issued;
        self.pf_used += d.pf_used;
        self.pf_unused += d.pf_unused;
        self.pf_late += d.pf_late;
        self.miss_pred += d.miss_pred;
        self.miss_unpred += d.miss_unpred;
        self.pf_evicted += d.pf_evicted;
    }
};

/// Tracks per-key prefetch lifecycle (in-flight -> resident_unused -> used / unused / evicted)
/// and per-step predicted sets so VK_STEP_TIMING can pinpoint why demand misses occur.
/// Also exposes pending prefetched slots for upcoming layers so L+1 / L+2 prefetches inserted
/// at low LFU heat are never prematurely evicted before their target layer runs.
pub const PrefetchTracker = struct {
    pub const MAX_LAYERS: usize = 41;
    pub const NUM_KEYS: usize = MAX_LAYERS * 256;
    pub const MAX_PENDING: usize = 32;

    pub const PfState = enum(u8) {
        none = 0,
        in_flight = 1,
        resident_unused = 2,
    };

    pub const PendingEntry = struct {
        key: u16 = 0,
        target_layer: u8 = 0,
        slot: i32 = -1,
    };

    stats: PrefetchStats = .{},
    pf_state: [NUM_KEYS]PfState = @splat(.none),
    pred_gen: [NUM_KEYS]u32 = @splat(0),
    cur_step_gen: u32 = 1,
    pending: [MAX_PENDING]PendingEntry = @splat(.{}),
    pending_cnt: usize = 0,

    pub fn beginStep(self: *PrefetchTracker) void {
        // Flush any stale pending entries left over from a previous step (e.g. early exit).
        for (0..self.pending_cnt) |i| {
            const k: usize = self.pending[i].key;
            if (k < NUM_KEYS and self.pf_state[k] != .none) {
                self.pf_state[k] = .none;
                self.stats.pf_unused += 1;
            }
        }
        self.pending_cnt = 0;
        self.cur_step_gen +%= 1;
        if (self.cur_step_gen == 0) {
            @memset(&self.pred_gen, 0);
            self.cur_step_gen = 1;
        }
    }

    pub fn notePredicted(self: *PrefetchTracker, layer: usize, eids: []const u32) void {
        if (layer >= MAX_LAYERS) return;
        const base = layer * 256;
        const g = self.cur_step_gen;
        for (eids) |eid| {
            if (eid < 256) self.pred_gen[base + eid] = g;
        }
    }

    pub fn notePredictedKey(self: *PrefetchTracker, key: usize) void {
        if (key < NUM_KEYS) self.pred_gen[key] = self.cur_step_gen;
    }

    pub fn isPredictedThisStep(self: *const PrefetchTracker, key: usize) bool {
        return key < NUM_KEYS and self.pred_gen[key] == self.cur_step_gen;
    }

    pub fn isInFlight(self: *const PrefetchTracker, key: usize) bool {
        return key < NUM_KEYS and self.pf_state[key] == .in_flight;
    }

    fn removePendingByKey(self: *PrefetchTracker, key: usize) void {
        var i: usize = 0;
        while (i < self.pending_cnt) {
            if (self.pending[i].key == key) {
                self.pending_cnt -= 1;
                self.pending[i] = self.pending[self.pending_cnt];
            } else {
                i += 1;
            }
        }
    }

    pub fn notePrefetchLaunched(self: *PrefetchTracker, key: usize, target_layer: usize, slot: i32, is_async: bool) void {
        if (key >= NUM_KEYS or target_layer >= MAX_LAYERS) return;
        // Mark as predicted too (e.g. CPU lookahead candidates that didn't come from GPU top-k).
        self.pred_gen[key] = self.cur_step_gen;
        self.pf_state[key] = if (is_async) .in_flight else .resident_unused;
        self.stats.pf_issued += 1;
        // Replace existing pending entry for the same key if present, else append.
        for (0..self.pending_cnt) |i| {
            if (self.pending[i].key == key) {
                self.pending[i] = .{ .key = @intCast(key), .target_layer = @intCast(target_layer), .slot = slot };
                return;
            }
        }
        if (self.pending_cnt < MAX_PENDING) {
            self.pending[self.pending_cnt] = .{
                .key = @intCast(key),
                .target_layer = @intCast(target_layer),
                .slot = slot,
            };
            self.pending_cnt += 1;
        }
    }

    pub fn noteBgFinished(self: *PrefetchTracker, keys: []const usize, ok: bool) void {
        for (keys) |key| {
            if (key >= NUM_KEYS) continue;
            if (self.pf_state[key] == .in_flight) {
                if (ok) {
                    self.pf_state[key] = .resident_unused;
                } else {
                    self.pf_state[key] = .none;
                    self.removePendingByKey(key);
                }
            }
        }
    }

    /// Called whenever a resident cache slot holding `old_key` is evicted before being overwritten.
    pub fn noteEvicted(self: *PrefetchTracker, old_key: i32) void {
        if (old_key < 0) return;
        const k: usize = @intCast(old_key);
        if (k >= NUM_KEYS) return;
        if (self.pf_state[k] == .resident_unused) {
            self.pf_state[k] = .none;
            self.removePendingByKey(k);
            self.stats.pf_evicted += 1;
        }
    }

    /// Appends slots of pending prefetched experts whose target layer is still ahead of `cur_layer`
    /// so low-heat prefetched entries are not prematurely evicted before their target layer runs.
    pub fn appendProtectedSlots(self: *const PrefetchTracker, cur_layer: usize, out_prot: []i32, cnt: *usize) void {
        for (0..self.pending_cnt) |i| {
            const e = self.pending[i];
            if (e.slot < 0 or e.target_layer <= cur_layer) continue;
            if (e.key >= NUM_KEYS or self.pf_state[e.key] == .none) continue;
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

    /// Account for one real top-k expert hit (already resident before any waitBgPrefetch).
    pub fn noteRealHit(self: *PrefetchTracker, key: usize) void {
        if (key >= NUM_KEYS) return;
        if (self.pf_state[key] == .resident_unused) {
            self.pf_state[key] = .none;
            self.removePendingByKey(key);
            self.stats.pf_used += 1;
        }
    }

    /// Account for one real top-k expert that was in-flight in bg_pf when its layer started
    /// and became a hit after waitBgPrefetch finished (avoided demand flash read, but stalled).
    pub fn noteRealLateHit(self: *PrefetchTracker, key: usize) void {
        if (key >= NUM_KEYS) return;
        if (self.pf_state[key] != .none) {
            self.pf_state[key] = .none;
            self.removePendingByKey(key);
            self.stats.pf_used += 1;
            self.stats.pf_late += 1;
        }
    }

    /// Account for one real synchronous demand miss (not in cache even after waitBgPrefetch).
    pub fn noteRealDemandMiss(self: *PrefetchTracker, key: usize) void {
        if (key >= NUM_KEYS) return;
        if (self.pf_state[key] != .none) {
            self.pf_state[key] = .none;
            self.removePendingByKey(key);
        }
        if (self.pred_gen[key] == self.cur_step_gen) {
            self.stats.miss_pred += 1;
        } else {
            self.stats.miss_unpred += 1;
        }
    }

    /// After all real unique experts of `layer` have been accounted for, any remaining pending
    /// prefetched entries targeting `layer` (or earlier) were not selected by `layer`'s real top-k.
    pub fn finishLayer(self: *PrefetchTracker, layer: usize) void {
        var i: usize = 0;
        while (i < self.pending_cnt) {
            const e = self.pending[i];
            if (e.target_layer <= layer) {
                const k: usize = e.key;
                if (k < NUM_KEYS and self.pf_state[k] != .none) {
                    self.pf_state[k] = .none;
                    self.stats.pf_unused += 1;
                }
                self.pending_cnt -= 1;
                self.pending[i] = self.pending[self.pending_cnt];
            } else {
                i += 1;
            }
        }
    }
};

/// Ranked candidate output from CpuPrefetchPredictor (supports mixed L+1 and L+2 lookahead).
pub const PrefetchCand = struct {
    layer: u16 = 0,
    eid: u16 = 0,
    score: f32 = 0.0,
    high_conf: bool = false,
};

/// Cheap online CPU-side predictor used under `TF_VK_PF_CPU=1` (~94 KB total, zero GPU cost).
/// Combines three signals to rank missing experts for L+1 and high-confidence 2-layer lookahead for L+2:
///  1. GPU speculative router weights (`b_pf_wts`) + near-boundary runner-ups from `b_pf_logs`.
///  2. Temporal reuse (`prev_real[L]` + consecutive-step repeat streak for the same layer).
///  3. Compact online cross-layer transition table (`L -> L+1` top-4 successors per expert).
pub const CpuPrefetchPredictor = struct {
    pub const MAX_LAYERS: usize = 41;
    pub const TRANS_SLOTS: usize = 4;

    prev_eids: [MAX_LAYERS][16]u16 = @splat(@splat(0)),
    prev_cnt: [MAX_LAYERS]u8 = @splat(0),
    prev_shared_mask: [MAX_LAYERS]u16 = @splat(0),
    // Consecutive-step repeat count for each (layer, eid), clamped to 255.
    streak: [MAX_LAYERS * 256]u8 = @splat(0),
    // Previous layer's real unique experts within the CURRENT step (for updating L-1 -> L transitions).
    cur_step_layer: usize = MAX_LAYERS,
    cur_step_eids: [16]u16 = @splat(0),
    cur_step_cnt: usize = 0,
    // Packed online transition table: trans[L * 256 + src][slot] = (count << 8) | dst_eid.
    trans: [MAX_LAYERS * 256][TRANS_SLOTS]u16 = @splat(@splat(0)),

    pub fn beginStep(self: *CpuPrefetchPredictor) void {
        self.cur_step_layer = MAX_LAYERS;
        self.cur_step_cnt = 0;
    }

    pub fn observeLayerM2(self: *CpuPrefetchPredictor, layer: usize, picks0: []const u32, picks1: []const u32) void {
        if (layer >= MAX_LAYERS) return;
        var uniq: [16]u16 = undefined;
        var n_uniq: usize = 0;
        var shared_mask: u16 = 0;
        for (picks0) |eid| {
            if (eid >= 256 or n_uniq >= 16) continue;
            var dup = false;
            for (uniq[0..n_uniq]) |u| if (u == eid) {
                dup = true;
                break;
            };
            if (!dup) {
                uniq[n_uniq] = @intCast(eid);
                n_uniq += 1;
            }
        }
        for (picks1) |eid| {
            if (eid >= 256) continue;
            var found: ?usize = null;
            for (uniq[0..n_uniq], 0..) |u, ui| {
                if (u == eid) {
                    found = ui;
                    break;
                }
            }
            if (found) |ui| {
                shared_mask |= (@as(u16, 1) << @intCast(ui));
            } else if (n_uniq < 16) {
                uniq[n_uniq] = @intCast(eid);
                n_uniq += 1;
            }
        }
        self.observeLayerUniq(layer, uniq[0..n_uniq], shared_mask);
    }

    pub fn observeLayerUniq(self: *CpuPrefetchPredictor, layer: usize, uniq_eids: []const u16, shared_mask: u16) void {
        if (layer >= MAX_LAYERS) return;
        const base = layer * 256;

        // 1. Decay streaks for previous step's experts that did NOT reappear on this step.
        const old_cnt: usize = self.prev_cnt[layer];
        for (0..old_cnt) |i| {
            const old_e = self.prev_eids[layer][i];
            var still_present = false;
            for (uniq_eids) |ue| {
                if (ue == old_e) {
                    still_present = true;
                    break;
                }
            }
            if (!still_present and old_e < 256) {
                self.streak[base + old_e] = 0;
            }
        }
        // 2. Increment streaks for current layer's real experts and store as prev_eids.
        const cap_n = @min(uniq_eids.len, 16);
        for (0..cap_n) |i| {
            const e = uniq_eids[i];
            self.prev_eids[layer][i] = e;
            if (e < 256) self.streak[base + e] +|= 1;
        }
        self.prev_cnt[layer] = @intCast(cap_n);
        self.prev_shared_mask[layer] = shared_mask;

        // 3. Update online L-1 -> L transition table using the top-4 experts of L-1 and L.
        if (layer > 0 and self.cur_step_layer == layer - 1 and self.cur_step_cnt > 0) {
            const prev_base = (layer - 1) * 256;
            const n_src = @min(self.cur_step_cnt, 4);
            const n_dst = @min(cap_n, 4);
            for (0..n_src) |si| {
                const src_e = self.cur_step_eids[si];
                if (src_e >= 256) continue;
                const row = &self.trans[prev_base + src_e];
                for (0..n_dst) |di| {
                    const dst_e: u8 = @intCast(uniq_eids[di]);
                    bumpTransitionRow(row, dst_e);
                }
            }
        }

        // 4. Save current layer's real picks as source for next layer's transition update.
        self.cur_step_layer = layer;
        for (0..cap_n) |i| self.cur_step_eids[i] = uniq_eids[i];
        self.cur_step_cnt = cap_n;
    }

    fn bumpTransitionRow(row: *[TRANS_SLOTS]u16, dst_e: u8) void {
        var min_idx: usize = 0;
        var min_cnt: u8 = 255;
        for (row.*, 0..) |entry, idx| {
            const c: u8 = @intCast(entry >> 8);
            const e: u8 = @truncate(entry);
            if (c > 0 and e == dst_e) {
                if (c >= 240) {
                    // Halve all counts in this row to preserve recency adaptation on topic shifts.
                    for (row) |*re| {
                        const rc: u8 = @intCast(re.* >> 8);
                        const reid: u8 = @truncate(re.*);
                        re.* = (@as(u16, rc >> 1) << 8) | reid;
                    }
                    const nc: u8 = @intCast((row[idx] >> 8) + 1);
                    row[idx] = (@as(u16, nc) << 8) | dst_e;
                } else {
                    row[idx] = (@as(u16, c + 1) << 8) | dst_e;
                }
                return;
            }
            if (c < min_cnt) {
                min_cnt = c;
                min_idx = idx;
            }
        }
        // Not present: insert into an empty slot, or decay minimum slot (Space-Saving replacement).
        if (min_cnt == 0) {
            row[min_idx] = (@as(u16, 1) << 8) | dst_e;
        } else if (min_cnt <= 1) {
            row[min_idx] = (@as(u16, 1) << 8) | dst_e;
        } else {
            const me: u8 = @truncate(row[min_idx]);
            row[min_idx] = (@as(u16, min_cnt - 1) << 8) | me;
        }
    }

    fn transitionSupport(self: *const CpuPrefetchPredictor, src_layer: usize, src_eids: []const u16, dst_eid: u16) f32 {
        if (src_layer >= MAX_LAYERS or dst_eid >= 256) return 0.0;
        const base = src_layer * 256;
        var acc: f32 = 0.0;
        const n_src = @min(src_eids.len, 6);
        for (0..n_src) |si| {
            const src_e = src_eids[si];
            if (src_e >= 256) continue;
            const row = self.trans[base + src_e];
            for (row) |entry| {
                const c: u8 = @intCast(entry >> 8);
                const e: u8 = @truncate(entry);
                if (c >= 3 and e == dst_eid) {
                    acc += @min(@as(f32, 0.25), @as(f32, @floatFromInt(c)) * 0.025);
                    break;
                }
            }
        }
        return @min(@as(f32, 0.45), acc);
    }

    fn insertCandidateIfAbsent(
        cands: []PrefetchCand,
        nc: *usize,
        layer: u16,
        eid: u16,
        score: f32,
        high_conf: bool,
    ) void {
        for (cands[0..nc.*]) |*c| {
            if (c.layer == layer and c.eid == eid) {
                if (score > c.score) c.score = score;
                c.high_conf = c.high_conf or high_conf;
                return;
            }
        }
        if (nc.* < cands.len) {
            cands[nc.*] = .{ .layer = layer, .eid = eid, .score = score, .high_conf = high_conf };
            nc.* += 1;
        } else {
            // Replace lowest-scoring candidate if this one is stronger.
            var min_i: usize = 0;
            for (1..cands.len) |i| {
                if (cands[i].score < cands[min_i].score) min_i = i;
            }
            if (score > cands[min_i].score) {
                cands[min_i] = .{ .layer = layer, .eid = eid, .score = score, .high_conf = high_conf };
            }
        }
    }

    /// Builds a score-sorted list of missing candidate experts for `cur_layer + 1` and (when
    /// `enable_lookahead2` is true) high-confidence 2-layer lookahead candidates for `cur_layer + 2`.
    pub fn rankCandidates(
        self: *const CpuPrefetchPredictor,
        cur_layer: usize,
        n_layers: usize,
        pf0: []const u32,
        pf1: []const u32,
        pw0: ?[]const f32,
        pw1: ?[]const f32,
        pf_logs0: ?[]const f32,
        pf_logs1: ?[]const f32,
        key_to_slot: []const i32,
        shared_only: bool,
        enable_lookahead2: bool,
        out_cands: []PrefetchCand,
    ) usize {
        var buf: [32]PrefetchCand = undefined;
        var nc: usize = 0;
        const next_layer = cur_layer + 1;
        if (next_layer >= n_layers or next_layer >= MAX_LAYERS) return 0;

        const next_base = next_layer * 256;
        const src_slice: []const u16 = if (self.cur_step_layer == cur_layer)
            self.cur_step_eids[0..self.cur_step_cnt]
        else
            &.{};

        // 1. Score GPU speculative router top-k candidates for next_layer (L+1).
        for (pf0, 0..) |eid, i| {
            if (eid >= 256) continue;
            var in_both = false;
            var j_match: usize = 0;
            for (pf1, 0..) |e1, j| {
                if (e1 == eid) {
                    in_both = true;
                    j_match = j;
                    break;
                }
            }
            if (shared_only and !in_both) continue;
            const key = next_base + eid;
            if (key >= key_to_slot.len or key_to_slot[key] >= 0) continue;

            // 1. Score GPU speculative router top-k candidates for next_layer (L+1).
            // Base tier >= 0.10 so live L+1 router picks always outrank L+2 2-layer lookahead.
            const w0: f32 = if (pw0) |w| (if (i < w.len and std.math.isFinite(w[i])) w[i] else 0.12) else (0.20 - 0.015 * @as(f32, @floatFromInt(i)));
            const w1: f32 = if (in_both)
                (if (pw1) |w| (if (j_match < w.len and std.math.isFinite(w[j_match])) w[j_match] else 0.12) else (0.20 - 0.015 * @as(f32, @floatFromInt(j_match))))
            else
                0.0;
            const shared_bonus: f32 = if (in_both) 0.55 else 0.0;
            const st: u8 = self.streak[key];
            const temp_bonus: f32 = if (st >= 2) 0.30 else if (st == 1) 0.15 else 0.0;
            const tr_bonus: f32 = self.transitionSupport(cur_layer, src_slice, @intCast(eid));
            const score = 0.10 + w0 + w1 + shared_bonus + temp_bonus + tr_bonus;
            const hc = in_both or (w0 >= 0.18) or (st >= 2) or (tr_bonus >= 0.15);
            insertCandidateIfAbsent(&buf, &nc, @intCast(next_layer), @intCast(eid), score, hc);
        }

        if (!shared_only) {
            for (pf1, 0..) |eid, j| {
                if (eid >= 256) continue;
                var in_pf0 = false;
                for (pf0) |e0| if (e0 == eid) {
                    in_pf0 = true;
                    break;
                };
                if (in_pf0) continue;
                const key = next_base + eid;
                if (key >= key_to_slot.len or key_to_slot[key] >= 0) continue;

                const w1: f32 = if (pw1) |w| (if (j < w.len and std.math.isFinite(w[j])) w[j] else 0.12) else (0.20 - 0.015 * @as(f32, @floatFromInt(j)));
                const st: u8 = self.streak[key];
                const temp_bonus: f32 = if (st >= 2) 0.30 else if (st == 1) 0.15 else 0.0;
                const tr_bonus: f32 = self.transitionSupport(cur_layer, src_slice, @intCast(eid));
                const score = 0.10 + w1 + temp_bonus + tr_bonus;
                const hc = (w1 >= 0.18) or (st >= 2) or (tr_bonus >= 0.15);
                insertCandidateIfAbsent(&buf, &nc, @intCast(next_layer), @intCast(eid), score, hc);
            }

            // 2. Near-boundary runner-up promotion from raw speculative logits (`b_pf_logs`),
            // catching experts ranked #9..#12 that sit within 0.35 logit of #8 and have temporal or
            // transition confirmation (so L's MoE + L+1's attention can easily promote them into top-8).
            if (pf_logs0 != null and pf_logs1 != null and pf0.len > 0 and pf1.len > 0) {
                const l0 = pf_logs0.?;
                const l1 = pf_logs1.?;
                const last0 = pf0[pf0.len - 1];
                const last1 = pf1[pf1.len - 1];
                if (l0.len >= 256 and l1.len >= 256 and last0 < 256 and last1 < 256) {
                    const thr0 = l0[last0] - 0.35;
                    const thr1 = l1[last1] - 0.35;
                    for (0..256) |eid| {
                        const key = next_base + eid;
                        if (key >= key_to_slot.len or key_to_slot[key] >= 0) continue;
                        const near0 = l0[eid] >= thr0 and l0[eid] < l0[last0];
                        const near1 = l1[eid] >= thr1 and l1[eid] < l1[last1];
                        if (!near0 and !near1) continue;
                        const st = self.streak[key];
                        const tr = self.transitionSupport(cur_layer, src_slice, @intCast(eid));
                        if ((near0 and near1) or st >= 1 or tr >= 0.10) {
                            const s: f32 = 0.08 + (if (near0 and near1) @as(f32, 0.22) else @as(f32, 0.06)) +
                                (if (st >= 2) @as(f32, 0.20) else if (st == 1) @as(f32, 0.10) else @as(f32, 0.0)) + tr;
                            insertCandidateIfAbsent(&buf, &nc, @intCast(next_layer), @intCast(eid), s, (near0 and near1) or st >= 2);
                        }
                    }
                }
            }

            // 3. Pure CPU fallback for L+1: strong temporal repeat (shared + streak >= 2, or streak >= 3)
            // or strong L->L+1 transition that the pre-MoE speculative router missed completely.
            const prev_n: usize = self.prev_cnt[next_layer];
            const prev_sh = self.prev_shared_mask[next_layer];
            for (0..prev_n) |pi| {
                const eid = self.prev_eids[next_layer][pi];
                if (eid >= 256) continue;
                const key = next_base + eid;
                if (key >= key_to_slot.len or key_to_slot[key] >= 0) continue;
                const st = self.streak[key];
                const was_shared = (prev_sh & (@as(u16, 1) << @intCast(pi))) != 0;
                const tr = self.transitionSupport(cur_layer, src_slice, eid);
                if ((was_shared and st >= 2) or st >= 3 or (st >= 1 and tr >= 0.15)) {
                    const s: f32 = 0.09 +
                        (if (st >= 3) @as(f32, 0.16) else if (st == 2) @as(f32, 0.10) else @as(f32, 0.05)) +
                        (if (was_shared) @as(f32, 0.10) else @as(f32, 0.0)) + tr;
                    insertCandidateIfAbsent(&buf, &nc, @intCast(next_layer), eid, s, st >= 2 and was_shared);
                }
            }

            // 4. Two-layer lookahead (L+2): pull high-confidence missing experts 2 layers early (~2.1 ms
            // ahead!) so they finish BEFORE L+1 submits ts_chain_plan_m2(L+2), enabling GPU chaining!
            // Strictly lower score tier (< 0.09) so L+1 misses ALWAYS get first priority and L+2 only
            // fills spare I/O bandwidth.
            const l2 = cur_layer + 2;
            if (enable_lookahead2 and l2 < n_layers and l2 < MAX_LAYERS) {
                const l2_base = l2 * 256;
                const prev_n2: usize = self.prev_cnt[l2];
                const prev_sh2 = self.prev_shared_mask[l2];
                for (0..prev_n2) |pi| {
                    const eid = self.prev_eids[l2][pi];
                    if (eid >= 256) continue;
                    const key = l2_base + eid;
                    if (key >= key_to_slot.len or key_to_slot[key] >= 0) continue;
                    const st = self.streak[key];
                    const was_shared = (prev_sh2 & (@as(u16, 1) << @intCast(pi))) != 0;
                    // Only look 2 layers ahead for high-confidence repeats (shared + streak >= 2, or streak >= 4).
                    if ((was_shared and st >= 2) or st >= 4) {
                        const s: f32 = 0.02 +
                            (if (st >= 4) @as(f32, 0.03) else @as(f32, 0.02)) +
                            (if (was_shared) @as(f32, 0.03) else @as(f32, 0.0));
                        insertCandidateIfAbsent(&buf, &nc, @intCast(l2), eid, s, false);
                    }
                }
            }
        }

        // Insertion sort descending by score (nc <= 32, deterministic tie-break by layer then eid).
        var i: usize = 1;
        while (i < nc) : (i += 1) {
            const cur = buf[i];
            var j: usize = i;
            while (j > 0) : (j -= 1) {
                const prev = buf[j - 1];
                const better = (cur.score > prev.score) or
                    (cur.score == prev.score and (cur.layer < prev.layer or (cur.layer == prev.layer and cur.eid < prev.eid)));
                if (!better) break;
                buf[j] = prev;
            }
            buf[j] = cur;
        }

        const out_n = @min(nc, out_cands.len);
        for (0..out_n) |k| out_cands[k] = buf[k];
        return out_n;
    }
};

// ---------- Host unit tests (5a, 5b, 5e) ----------

test "5a: Pacer fixed 5 tok/s over 100 tokens (singles and pairs) equals 20s +/- 2%" {
    const FakeClock = struct {
        now_ns: u64 = 1_000_000_000,
        fn now(self: *@This()) u64 {
            return self.now_ns;
        }
        fn sleep(self: *@This(), ns: u64) void {
            self.now_ns += ns;
        }
    };

    var clk = FakeClock{};
    var stopped = std.atomic.Value(bool).init(false);
    var pace_bits = std.atomic.Value(u32).init(@bitCast(@as(f32, 5.0)));
    var pacer = Pacer{};

    const t0 = clk.now_ns;
    // Emit 40 single tokens + 30 accepted pairs (2 tokens each) = 100 tokens total, simulating 30 ms compute per step
    for (0..40) |_| {
        clk.now_ns += 30_000_000;
        pacer.paceAfterEmit(1, &stopped, &pace_bits, &clk, FakeClock.now, FakeClock.sleep);
    }
    for (0..30) |_| {
        clk.now_ns += 30_000_000;
        pacer.paceAfterEmit(2, &stopped, &pace_bits, &clk, FakeClock.now, FakeClock.sleep);
    }
    const elapsed_s: f64 = @as(f64, @floatFromInt(clk.now_ns - t0)) / 1e9;
    // Target: 100 tokens / 5 tok/s = 20.0 s (allow +/- 2% per plan: 19.6..20.4)
    try std.testing.expect(elapsed_s >= 19.6 and elapsed_s <= 20.4);
}

test "5a: Pacer stop during long sleep returns within 100ms" {
    var stopped = std.atomic.Value(bool).init(false);
    var pace_bits = std.atomic.Value(u32).init(@bitCast(@as(f32, 0.1))); // 10 seconds per token!
    var pacer = Pacer{};

    const t_stop = try std.Thread.spawn(.{}, struct {
        fn run(flag: *std.atomic.Value(bool)) void {
            posixSleepNs({}, 15_000_000); // wait 15 ms then stop
            flag.store(true, .release);
        }
    }.run, .{&stopped});

    const t0 = monotonicNowNs({});
    pacer.paceAfterEmit(1, &stopped, &pace_bits, {}, monotonicNowNs, posixSleepNs);
    const dt_ms = (monotonicNowNs({}) - t0) / 1_000_000;
    t_stop.join();
    try std.testing.expect(dt_ms < 100);
}

test "5e: Heat file round-trips and fingerprint mismatch is ignored" {
    const a = std.testing.allocator;
    const path = "/tmp/tf-test-expert-heat.bin";
    var counts: [HEAT_TOTAL_KEYS]u64 = @splat(0);
    counts[0] = 42;
    counts[5 * 256 + 17] = 9999;
    counts[40 * 256 + 255] = 7;

    const sig_a: u64 = 0x1234_5678_9ABC_DEF0;
    const sig_b: u64 = 0xFEED_FACE_CAFE_BABE;
    try std.testing.expect(saveHeatFileAtomic(a, path, sig_a, &counts));
    defer _ = std.c.unlink(path);

    // Matching signature loads identically
    var loaded: [HEAT_TOTAL_KEYS]u64 = @splat(0);
    try std.testing.expect(loadHeatFile(path, sig_a, &loaded));
    try std.testing.expectEqual(@as(u64, 42), loaded[0]);
    try std.testing.expectEqual(@as(u64, 9999), loaded[5 * 256 + 17]);
    try std.testing.expectEqual(@as(u64, 7), loaded[40 * 256 + 255]);

    // Mismatched signature is ignored cleanly
    var loaded_bad: [HEAT_TOTAL_KEYS]u64 = @splat(0);
    try std.testing.expect(!loadHeatFile(path, sig_b, &loaded_bad));
    try std.testing.expectEqual(@as(u64, 0), loaded_bad[5 * 256 + 17]);

    // Top-K selection returns highest heat first
    const top = try selectTopHotExperts(a, &loaded, 41, 2);
    defer a.free(top);
    try std.testing.expectEqual(@as(usize, 2), top.len);
    try std.testing.expectEqual(@as(u32, 5 * 256 + 17), top[0].key);
    try std.testing.expectEqual(@as(u32, 0), top[1].key);
}

test "5e: Permanent pinned slots are never evicted under heavy synthetic expert stream" {
    const slots: usize = 64;
    var slot_key: [slots]i32 = @splat(-1);
    var pinned: [slots]bool = @splat(false);
    var perm_pinned: [slots]bool = @splat(false);
    var heat: [HEAT_TOTAL_KEYS]u32 = @splat(0);

    // Permanently pin 32 slots (0..31) with cold heat=0 so LFU would want to evict them if allowed!
    for (0..32) |i| {
        slot_key[i] = @intCast(i);
        perm_pinned[i] = true;
    }
    // Hammer 50,000 synthetic expert loads across all 40 layers
    var prng = std.Random.DefaultPrng.init(20261214);
    const rnd = prng.random();
    for (0..50_000) |step| {
        const key: i32 = @intCast(32 + rnd.uintLessThan(usize, 40 * 256 - 32));
        const victim = pickEvictVictimLfu(slots, &slot_key, &heat, &pinned, &perm_pinned, &.{}, step % 41);
        try std.testing.expect(victim >= 32);
        try std.testing.expect(!perm_pinned[@intCast(victim)]);
        slot_key[@intCast(victim)] = key;
        heat[@intCast(key)] +|= 1 << 16;
    }
    // Verify all 32 permanently pinned slots remain completely intact
    for (0..32) |i| {
        try std.testing.expectEqual(@as(i32, @intCast(i)), slot_key[i]);
    }
}

/// Pure normalized load-time signature inputs for `vk_android_chat.zig` cached-engine reuse.
/// Empty strings normalize to null (same as unset), and inactive sub-options (e.g. Heretic scale/experts-only
/// when Heretic is off, Q2 pack when not in 2-bit mode, heat file when pinning is off) are ignored so toggling
/// unrelated or no-op env values never triggers a spurious engine reload.
pub const LoadSigInput = struct {
    ts_pack: ?[]const u8 = null,
    heretic_edit: ?[]const u8 = null,
    heretic_experts_only: ?[]const u8 = null,
    heretic_scale: ?[]const u8 = null,
    exp_bits: u8 = 4,
    q2_pack: ?[]const u8 = null,
    pin_pct: u32 = 0,
    heat_file: ?[]const u8 = null,
};

fn nonEmpty(v: ?[]const u8) ?[]const u8 {
    if (v) |s| if (s.len > 0) return s;
    return null;
}

fn truthyEnv(v: ?[]const u8) bool {
    if (nonEmpty(v)) |s| return s[0] != '0';
    return false;
}

pub fn computeLoadSig(in: LoadSigInput) u64 {
    var h = std.hash.Wyhash.init(0x7f5c);
    if (nonEmpty(in.ts_pack)) |p| {
        h.update(&[_]u8{1});
        h.update(p);
    } else {
        h.update(&[_]u8{0});
    }
    h.update(&[_]u8{0xff});

    if (nonEmpty(in.heretic_edit)) |hp| {
        h.update(&[_]u8{1});
        h.update(hp);
        h.update(&[_]u8{0xff});
        h.update(&[_]u8{@intFromBool(truthyEnv(in.heretic_experts_only))});
        h.update(&[_]u8{0xff});
        const scale_raw: f32 = if (nonEmpty(in.heretic_scale)) |sv|
            std.fmt.parseFloat(f32, sv) catch 1.0
        else
            1.0;
        const scale_norm: f32 = if (scale_raw == 0.0) 0.0 else scale_raw;
        const bits: u32 = @bitCast(scale_norm);
        h.update(std.mem.asBytes(&bits));
    } else {
        h.update(&[_]u8{0});
    }
    h.update(&[_]u8{0xff});

    const q2_pack_active: bool = (in.exp_bits == 2) and truthyEnv(in.q2_pack);
    h.update(&[_]u8{@intFromBool(q2_pack_active)});
    h.update(&[_]u8{0xff});

    if (in.pin_pct > 0) {
        if (nonEmpty(in.heat_file)) |hf| {
            h.update(&[_]u8{1});
            h.update(hf);
        } else {
            h.update(&[_]u8{0});
        }
    } else {
        h.update(&[_]u8{0});
    }
    h.update(&[_]u8{0xff});

    return h.final();
}

/// Resolves effective (TK, TOPK_NORM_K) using the exact same rules as `VkQwen4Engine.open`, so
/// e.g. `TF_VK_TOPK=8` matches unset on an 8-expert model and `TF_VK_TOPK_NORM_K=8` with `TK=8` resolves to 0.
pub fn resolveTopK(default_tk: u32, n_experts: u32, topk_env: ?[]const u8, norm_k_env: ?[]const u8, alt_norm_k_env: ?[]const u8) struct { tk: u32, norm_k: u32 } {
    const tk: u32 = blk: {
        if (nonEmpty(topk_env)) |ep| {
            if (std.fmt.parseInt(u32, ep, 10)) |v| {
                if (v >= 1 and v <= default_tk and v <= 16) break :blk v;
            } else |_| {}
        }
        break :blk default_tk;
    };
    const norm_k: u32 = blk: {
        const raw = nonEmpty(norm_k_env) orelse nonEmpty(alt_norm_k_env);
        if (raw) |ep| {
            if (std.fmt.parseInt(u32, ep, 10)) |v| {
                if (v > tk and v <= n_experts) break :blk v;
            } else |_| {}
        }
        break :blk 0;
    };
    return .{ .tk = tk, .norm_k = norm_k };
}

test "loadSig normalizes empty/unset values and ignores inactive sub-options" {
    const base = computeLoadSig(.{});
    // Empty strings equal unset
    try std.testing.expectEqual(base, computeLoadSig(.{
        .ts_pack = "",
        .heretic_edit = "",
        .heretic_experts_only = "1",
        .heretic_scale = "0.5",
        .exp_bits = 4,
        .q2_pack = "1",
        .pin_pct = 0,
        .heat_file = "/tmp/heat.bin",
    }));

    // Active Heretic normalizes scale ("1" == "1.0" == unset) and experts_only ("0" == "" == unset)
    const h_unset = computeLoadSig(.{ .heretic_edit = "/m/h.tshe" });
    const h_equiv = computeLoadSig(.{
        .heretic_edit = "/m/h.tshe",
        .heretic_experts_only = "0",
        .heretic_scale = "1.000",
    });
    try std.testing.expectEqual(h_unset, h_equiv);
    try std.testing.expect(h_unset != base);

    // Changing active experts_only or scale changes signature
    const h_eo = computeLoadSig(.{ .heretic_edit = "/m/h.tshe", .heretic_experts_only = "1" });
    try std.testing.expect(h_eo != h_unset);
    const h_sc = computeLoadSig(.{ .heretic_edit = "/m/h.tshe", .heretic_scale = "0.8" });
    try std.testing.expect(h_sc != h_unset);

    // Q2 pack only affects 2-bit mode; heat_file only affects pin_pct > 0
    try std.testing.expect(computeLoadSig(.{ .exp_bits = 2, .q2_pack = "1" }) != computeLoadSig(.{ .exp_bits = 2, .q2_pack = "0" }));
    try std.testing.expect(computeLoadSig(.{ .pin_pct = 20, .heat_file = "/a" }) != computeLoadSig(.{ .pin_pct = 20, .heat_file = "/b" }));
}

test "resolveTopK normalizes defaults and redundant norm_k" {
    const def = resolveTopK(8, 256, null, null, null);
    try std.testing.expectEqual(@as(u32, 8), def.tk);
    try std.testing.expectEqual(@as(u32, 0), def.norm_k);

    // Explicit "8" + redundant norm_k "8" matches default
    const red = resolveTopK(8, 256, "8", "8", null);
    try std.testing.expectEqual(def, red);

    // Top-6 with top-8 denominator (either env var name)
    const t6a = resolveTopK(8, 256, "6", "8", null);
    const t6b = resolveTopK(8, 256, "6", "", "8");
    try std.testing.expectEqual(@as(u32, 6), t6a.tk);
    try std.testing.expectEqual(@as(u32, 8), t6a.norm_k);
    try std.testing.expectEqual(t6a, t6b);
}

test "PrefetchGate pauses after idle_steps_req zero-miss steps and wakes on first miss" {
    // Disabled gate always allows prefetch when pf_max > 0.
    var off = PrefetchGate.init(false, 2);
    try std.testing.expect(off.shouldPrefetch(2));
    try std.testing.expect(!off.shouldPrefetch(0));
    off.observeStep(0);
    off.observeStep(0);
    off.observeStep(0);
    try std.testing.expect(off.shouldPrefetch(2));

    // Enabled gate pauses after 2 zero-miss steps and wakes immediately on any miss.
    var g = PrefetchGate.init(true, 2);
    try std.testing.expect(g.shouldPrefetch(2));
    g.observeStep(3);
    try std.testing.expect(g.shouldPrefetch(2));
    g.observeStep(0);
    try std.testing.expect(g.shouldPrefetch(2));
    g.observeStep(0);
    try std.testing.expect(!g.shouldPrefetch(2)); // paused
    g.observeStep(0);
    try std.testing.expect(!g.shouldPrefetch(2));
    try std.testing.expectEqual(@as(u64, 1), g.steps_skipped);
    g.observeStep(1);
    try std.testing.expect(g.shouldPrefetch(2)); // immediately awake
    g.observeStep(0);
    try std.testing.expect(g.shouldPrefetch(2));
    g.observeStep(0);
    try std.testing.expect(!g.shouldPrefetch(2));
    g.reset();
    try std.testing.expect(g.shouldPrefetch(2));
}

test "PrefetchTracker counters satisfy conservation laws across hits, late hits, misses, unused, evicted, and L+2" {
    var tr = PrefetchTracker{};
    tr.beginStep();

    // At layer 0: router predicts {10, 11, 12, 13, 14} for layer 1.
    // We launch async prefetch for {10, 11, 12} (13 is dropped by cap -> will become miss_pred).
    // We also launch a 2-layer lookahead prefetch for (layer 2, eid 50) and (layer 2, eid 51).
    tr.notePredicted(1, &.{ 10, 11, 12, 13, 14 });
    tr.notePrefetchLaunched(1 * 256 + 10, 1, 100, true); // will finish in time & be used -> pf_used
    tr.notePrefetchLaunched(1 * 256 + 11, 1, 101, true); // will stay in flight & be used -> pf_used + pf_late
    tr.notePrefetchLaunched(1 * 256 + 12, 1, 102, true); // will finish in time & NOT be used -> pf_unused
    tr.notePrefetchLaunched(2 * 256 + 50, 2, 103, true); // L+2 lookahead: finishes, survives L=1, used at L=2 -> pf_used
    tr.notePrefetchLaunched(2 * 256 + 51, 2, 104, true); // L+2 lookahead: finishes, evicted before L=2 -> pf_evicted

    // Before L=1 starts, {10, 12, 50, 51} finished in background; {11} is still in flight.
    tr.noteBgFinished(&.{ 1 * 256 + 10, 1 * 256 + 12, 2 * 256 + 50, 2 * 256 + 51 }, true);
    try std.testing.expect(tr.isInFlight(1 * 256 + 11));
    try std.testing.expect(!tr.isInFlight(1 * 256 + 10));

    // Pending slots for layers > 0 must include all 5 upcoming slots.
    var prot: [16]i32 = undefined;
    var pcnt: usize = 0;
    tr.appendProtectedSlots(0, &prot, &pcnt);
    try std.testing.expectEqual(@as(usize, 5), pcnt);

    // Layer 1 arrives: real top-k needs {10 (hit), 11 (in-flight -> late hit), 13 (pred miss), 99 (unpred miss)}.
    tr.noteRealHit(1 * 256 + 10);
    // waitBgPrefetch completes 11:
    tr.noteBgFinished(&.{1 * 256 + 11}, true);
    tr.noteRealLateHit(1 * 256 + 11);
    tr.noteRealDemandMiss(1 * 256 + 13);
    tr.noteRealDemandMiss(1 * 256 + 99);
    tr.finishLayer(1);

    // Simulate (2, 51) getting evicted before layer 2 runs.
    tr.noteEvicted(@intCast(2 * 256 + 51));

    // Layer 2 runs (e.g. via GPU chain): uses (2, 50).
    tr.noteRealHit(2 * 256 + 50);
    tr.finishLayer(2);

    const s = tr.stats;
    try std.testing.expectEqual(@as(u64, 5), s.pf_issued);
    try std.testing.expectEqual(@as(u64, 3), s.pf_used); // (1,10), (1,11), (2,50)
    try std.testing.expectEqual(@as(u64, 1), s.pf_late); // (1,11)
    try std.testing.expectEqual(@as(u64, 1), s.pf_unused); // (1,12)
    try std.testing.expectEqual(@as(u64, 1), s.pf_evicted); // (2,51)
    try std.testing.expectEqual(@as(u64, 1), s.miss_pred); // (1,13)
    try std.testing.expectEqual(@as(u64, 1), s.miss_unpred); // (1,99)
    // Conservation law: pf_issued == pf_used + pf_unused + pf_evicted
    try std.testing.expectEqual(s.pf_issued, s.pf_used + s.pf_unused + s.pf_evicted);
}

test "CpuPrefetchPredictor ranks by router weights, shared bonus, transitions, temporal streak, and L+2 lookahead" {
    var pred = CpuPrefetchPredictor{};
    var k2s: [41 * 256]i32 = @splat(-1);

    // Train 3 steps where L=3 {1,2} strongly transition to L=4 {20} and L=5 {77} repeats on both tokens.
    for (0..3) |_| {
        pred.beginStep();
        pred.observeLayerM2(3, &.{ 1, 2, 3, 4 }, &.{ 1, 2, 5, 6 });
        pred.observeLayerM2(4, &.{ 20, 21, 22, 23 }, &.{ 20, 24, 25, 26 });
        pred.observeLayerM2(5, &.{ 77, 78, 79, 80 }, &.{ 77, 81, 82, 83 });
    }

    // Step 4 at L=3: {1, 2} active again. Mark (4, 30) already resident so it must be skipped.
    pred.beginStep();
    pred.observeLayerM2(3, &.{ 1, 2, 3, 4 }, &.{ 1, 2, 5, 6 });
    k2s[4 * 256 + 30] = 5;

    // Speculative router for L=4:
    //  - eid 30: resident (skip)
    //  - eid 31: single token, low weight 0.08
    //  - eid 32: single token, high weight 0.35
    //  - eid 33: shared by both tokens (0.20 + 0.25 + shared bonus) -> must rank #1!
    //  - eid 20: NOT in top-k router guess, but streak==3 + shared + L3->L4 transition -> CPU fallback!
    //  - L=5 eid 77: streak==3 + shared -> 2-layer lookahead!
    const pf0 = [_]u32{ 30, 31, 33, 34 };
    const pf1 = [_]u32{ 32, 33, 35, 36 };
    const pw0 = [_]f32{ 0.30, 0.08, 0.20, 0.05 };
    const pw1 = [_]f32{ 0.35, 0.25, 0.06, 0.04 };
    var out: [16]PrefetchCand = undefined;
    const n = pred.rankCandidates(3, 40, &pf0, &pf1, &pw0, &pw1, null, null, &k2s, false, true, &out);
    try std.testing.expect(n >= 5);

    // #1 must be shared (4, 33)
    try std.testing.expectEqual(@as(u16, 4), out[0].layer);
    try std.testing.expectEqual(@as(u16, 33), out[0].eid);
    try std.testing.expect(out[0].high_conf);

    // Resident (4, 30) must never appear; high-weight (4, 32) must outrank low-weight (4, 31);
    // CPU fallback (4, 20) and 2-layer lookahead (5, 77) must both be surfaced!
    var pos_31: ?usize = null;
    var pos_32: ?usize = null;
    var found_20 = false;
    var found_l2_77 = false;
    for (out[0..n], 0..) |c, idx| {
        try std.testing.expect(!(c.layer == 4 and c.eid == 30));
        if (c.layer == 4 and c.eid == 31) pos_31 = idx;
        if (c.layer == 4 and c.eid == 32) pos_32 = idx;
        if (c.layer == 4 and c.eid == 20) found_20 = true;
        if (c.layer == 5 and c.eid == 77) found_l2_77 = true;
    }
    try std.testing.expect(pos_32.? < pos_31.?);
    try std.testing.expect(found_20);
    try std.testing.expect(found_l2_77);

    // With enable_lookahead2=false, no layer-5 candidates are emitted.
    const n_no_l2 = pred.rankCandidates(3, 40, &pf0, &pf1, &pw0, &pw1, null, null, &k2s, false, false, &out);
    for (out[0..n_no_l2]) |c| {
        try std.testing.expectEqual(@as(u16, 4), c.layer);
    }
}

test "Low-heat prefetch insertion protects slot until target layer, then evicts wrong guess before hot experts" {
    // 4-slot cache: slots 0..2 hold hot active experts (heat = 2<<16); slot 3 holds a prefetched
    // expert for layer 2 inserted at heat = 0 (low heat, raised only on use).
    const slots: usize = 4;
    var slot_key = [_]i32{ 5 * 256 + 1, 5 * 256 + 2, 5 * 256 + 3, 2 * 256 + 9 };
    var heat: [41 * 256]u32 = @splat(0);
    heat[5 * 256 + 1] = 2 << 16;
    heat[5 * 256 + 2] = 3 << 16;
    heat[5 * 256 + 3] = 4 << 16;
    heat[2 * 256 + 9] = 0; // inserted at low heat!
    const pinned: [slots]bool = @splat(false);
    const perm: [slots]bool = @splat(false);

    var tr = PrefetchTracker{};
    tr.beginStep();
    tr.notePrefetchLaunched(2 * 256 + 9, 2, 3, false);

    // At layer 1 (before target layer 2): slot 3 is protected -> must NOT evict slot 3!
    var prot: [8]i32 = undefined;
    var pcnt: usize = 0;
    tr.appendProtectedSlots(1, &prot, &pcnt);
    const v_during_l1 = pickEvictVictimLfu(slots, &slot_key, &heat, &pinned, &perm, prot[0..pcnt], 1);
    try std.testing.expect(v_during_l1 != 3);

    // Layer 2 passes WITHOUT using (2, 9) -> wrong guess leaves pending protection at heat 0!
    tr.finishLayer(2);
    try std.testing.expectEqual(@as(u64, 1), tr.stats.pf_unused);
    pcnt = 0;
    tr.appendProtectedSlots(2, &prot, &pcnt);
    try std.testing.expectEqual(@as(usize, 0), pcnt);

    // Now on the next miss, wrong-guess slot 3 (heat=0) is evicted FIRST instead of pushing hot slots 0..2 out!
    const v_after_l2 = pickEvictVictimLfu(slots, &slot_key, &heat, &pinned, &perm, &.{}, 2);
    try std.testing.expectEqual(@as(i32, 3), v_after_l2);
}

test "PrefetchGate stays active under TF_VK_PF_CPU when pf_used > 0 hides all demand misses" {
    var g = PrefetchGate.init(true, 2);
    // Two steps where demand_misses==0 ONLY because prefetcher supplied 4 used experts each step:
    g.observeStep(0 + 4);
    g.observeStep(0 + 4);
    try std.testing.expect(g.shouldPrefetch(4)); // must stay active!
    // Once working set is truly resident (0 demand misses AND 0 pf_used for 2 steps), it still pauses:
    g.observeStep(0 + 0);
    g.observeStep(0 + 0);
    try std.testing.expect(!g.shouldPrefetch(4));
}
