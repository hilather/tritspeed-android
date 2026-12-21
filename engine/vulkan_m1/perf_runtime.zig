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
