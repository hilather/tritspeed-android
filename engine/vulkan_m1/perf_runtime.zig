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

pub const TsSlotLoc = struct {
    buf_id: u2,
    local_sl: usize,
    stride: usize,
    words: u32,
};

pub const TsSinfoDecoded = struct {
    words: u32,
    buf_id: u2,
    planes: u8,
};

/// Maps a global ternary cache slot `sl` to its backing SSBO (`0=W0, 1=W1, 2=W2, 3=W3`), local slot index,
/// byte stride, and 32-bit word offset inside that SSBO. Matches `loadOneProj` and all `moe_ptq_*` shaders.
pub fn tsSlotLocation(
    sl: usize,
    slots: u32,
    slots_p2: u32,
    p2_w0_end: u32,
    p2_w1_end: u32,
    w_stride: u32,
    w_stride_p1: u32,
) TsSlotLoc {
    const is_p1_pool = (slots_p2 < slots and sl >= slots_p2);
    const is_w3 = !is_p1_pool and (sl >= p2_w1_end);
    const is_w1 = !is_p1_pool and !is_w3 and (sl >= p2_w0_end);
    const local_sl: usize = if (is_p1_pool) sl - slots_p2 else if (is_w3) sl - p2_w1_end else if (is_w1) sl - p2_w0_end else sl;
    const stride_u: usize = if (is_p1_pool) w_stride_p1 else w_stride;
    const buf_id: u2 = if (is_p1_pool) 2 else if (is_w3) 3 else if (is_w1) 1 else 0;
    const words: u32 = @intCast((local_sl * stride_u) / 4);
    return .{ .buf_id = buf_id, .local_sl = local_sl, .stride = stride_u, .words = words };
}

/// Encodes `ts_sinfo[slot]`: bits 0..28 word offset | bit 30 two planes | buffer = (bit29 << 1) | bit31.
pub fn encodeTsSinfo(loc: TsSlotLoc, two_planes: bool) u32 {
    std.debug.assert(loc.words <= 0x1fff_ffff);
    const bit29: u32 = if ((loc.buf_id & 2) != 0) @as(u32, 1 << 29) else 0;
    const bit30: u32 = if (two_planes) @as(u32, 1 << 30) else 0;
    const bit31: u32 = if ((loc.buf_id & 1) != 0) @as(u32, 1 << 31) else 0;
    return loc.words | bit29 | bit30 | bit31;
}

/// Decodes `ts_sinfo[slot]` using the exact bit layout read by `moe_ptq_*_m2.comp` and `moe_ptq_*_mb.comp`.
pub fn decodeTsSinfo(info: u32) TsSinfoDecoded {
    const buf_id: u2 = @intCast((((info >> 29) & 1) << 1) | ((info >> 31) & 1));
    const planes: u8 = @intCast(((info >> 30) & 1) + 1);
    const words: u32 = info & 0x1fff_ffff;
    return .{ .words = words, .buf_id = buf_id, .planes = planes };
}

pub const TsVarPoolPlan = struct {
    locs: []TsSlotLoc,
    key_to_fixed_slot: []i32,
    w0_bytes: usize,
    w1_bytes: usize,
    w3_bytes: usize,
    total_one_bytes: usize,
    n_one: u32,

    pub fn deinit(self: *TsVarPoolPlan, a: std.mem.Allocator) void {
        a.free(self.locs);
        a.free(self.key_to_fixed_slot);
    }
};

/// Plans a packed, variable-length full-residency pool for one-plane BITCOS experts across W0/W1/W3
/// (buf_ids 0, 1, 3) when all 1-plane records + `aux_bytes` (2-plane W2 pool + per-slot metadata)
/// fit inside `total_budget_bytes` and each SSBO stays <= `max_ssbo_bytes` (<= 2040 MiB so 29-bit
/// word offsets in `ts_sinfo` never overflow).
///
/// `one_plane_rec_aligned[k]` is the 4096-byte aligned record length for 1-plane expert `k`, or `0`
/// for absent / 2-plane experts. Returns `null` if the records do not fit (caller falls back to
/// fixed-stride LRU eviction).
pub fn planVariableOnePlanePool(
    a: std.mem.Allocator,
    total_budget_bytes: usize,
    max_ssbo_bytes: usize,
    aux_bytes: usize,
    one_plane_rec_aligned: []const u32,
) !?TsVarPoolPlan {
    var total_one: usize = 0;
    var n_one: usize = 0;
    for (one_plane_rec_aligned) |sz| {
        if (sz == 0) continue;
        if ((sz & 4095) != 0) return null;
        total_one += sz;
        n_one += 1;
    }
    if (n_one == 0) return null;
    if (aux_bytes >= total_budget_bytes) return null;
    if (total_one > total_budget_bytes - aux_bytes) return null;
    const cap_ssbo: usize = @min(max_ssbo_bytes, (@as(usize, 0x1fff_ffff) * 4) & ~@as(usize, 4095));
    if (total_one > cap_ssbo * 3) return null;

    // Balance across 3 SSBOs (W0=0, W1=1, W3=3) using greedy fill into the currently least-full SSBO,
    // guaranteeing every offset is 4096-byte aligned and each SSBO stays tightly balanced <= cap_ssbo.
    const locs = try a.alloc(TsSlotLoc, n_one);
    errdefer a.free(locs);
    const key_to_fixed_slot = try a.alloc(i32, one_plane_rec_aligned.len);
    errdefer a.free(key_to_fixed_slot);
    @memset(key_to_fixed_slot, -1);

    const buf_ids = [3]u2{ 0, 1, 3 };
    var curs = [3]usize{ 0, 0, 0 };
    var sl: usize = 0;
    for (one_plane_rec_aligned, 0..) |sz_u32, key| {
        if (sz_u32 == 0) continue;
        const sz: usize = sz_u32;
        var pick: usize = 0;
        if (curs[1] < curs[pick]) pick = 1;
        if (curs[2] < curs[pick]) pick = 2;
        if (curs[pick] + sz > cap_ssbo) {
            a.free(locs);
            a.free(key_to_fixed_slot);
            return null;
        }
        const byte_off = curs[pick];
        curs[pick] += sz;
        locs[sl] = .{
            .buf_id = buf_ids[pick],
            .local_sl = sl,
            .stride = sz,
            .words = @intCast(byte_off / 4),
        };
        key_to_fixed_slot[key] = @intCast(sl);
        sl += 1;
    }
    std.debug.assert(sl == n_one);
    const w0_bytes = @max(@as(usize, 4096), curs[0]);
    const w1_bytes = @max(@as(usize, 4096), curs[1]);
    const w3_bytes = @max(@as(usize, 4096), curs[2]);
    if (w0_bytes + w1_bytes + w3_bytes > total_budget_bytes - aux_bytes) {
        a.free(locs);
        a.free(key_to_fixed_slot);
        return null;
    }
    return .{
        .locs = locs,
        .key_to_fixed_slot = key_to_fixed_slot,
        .w0_bytes = w0_bytes,
        .w1_bytes = w1_bytes,
        .w3_bytes = w3_bytes,
        .total_one_bytes = total_one,
        .n_one = @intCast(n_one),
    };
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
    const full5000 = splitMostlyOnePlane(5000 * mb, one, two, 7450, 53);
    try std.testing.expectEqual(@as(u32, 7450), full5000.main);
    try std.testing.expectEqual(@as(u32, 53), full5000.aux);
    const small = splitMostlyOnePlane(3000 * mb, one, two, 7450, 53);
    try std.testing.expectEqual(@as(u32, 53), small.aux);
    try std.testing.expect(small.main < 7450 and small.main > 4000);
    try std.testing.expect(@as(usize, small.main) * one + @as(usize, small.aux) * two <= 3000 * mb);
}

test "mostly-one-plane expert cache pool isolation, sinfo encoding, absent masking, and pending publish" {
    const a = std.testing.allocator;
    const n_layers: usize = 41;
    const n_exp: usize = 256;
    const total_keys: usize = n_layers * n_exp;
    const w_one: u32 = 688128;
    const w_two: u32 = 1376256;
    const s_stride: u32 = 256;
    const mb: usize = 1024 * 1024;

    // Build a synthetic index matching the pruned one-plane pack: 7,450 one-plane, 53 two-plane, 2,993 absent.
    const Ent = struct { two: bool = false, absent: bool = true };
    const ents = try a.alloc(Ent, total_keys);
    defer a.free(ents);
    @memset(ents, .{});

    var kept_keys: std.ArrayList(usize) = .empty;
    defer kept_keys.deinit(a);
    var n_one: u32 = 0;
    var n_two: u32 = 0;
    for (0..n_layers) |L| {
        const keep_l: usize = if (L == 40) 128 else 185;
        for (0..n_exp) |e| {
            const key = L * n_exp + e;
            if (e < keep_l and (n_one + n_two) < 7503) {
                const make_two = (n_two < 53) and (L >= 13) and (e % 37 == 0);
                ents[key] = .{ .two = make_two, .absent = false };
                if (make_two) n_two += 1 else n_one += 1;
                try kept_keys.append(a, key);
            }
        }
    }
    // Top up remaining two-plane experts up to 53 if needed.
    var ti: usize = kept_keys.items.len;
    while (n_two < 53 and ti > 0) {
        ti -= 1;
        const k = kept_keys.items[ti];
        if (!ents[k].two) {
            ents[k].two = true;
            n_two += 1;
            n_one -= 1;
        }
    }
    try std.testing.expectEqual(@as(u32, 7450), n_one);
    try std.testing.expectEqual(@as(u32, 53), n_two);
    try std.testing.expect(mostlyOnePlane(n_one, n_two));

    // Exercise both full-fit (5,000 MB) and evicting (2,500 MB) budgets.
    const budgets = [_]usize{ 5000, 2500 };
    for (budgets) |cache_mb| {
        const per_one: usize = @as(usize, w_one) + s_stride + 12;
        const per_two: usize = @as(usize, w_two) + s_stride + 12;
        const max_per_ssbo: u32 = @intCast((@as(usize, 2040) * mb) / w_one);
        const max_aux: u32 = @intCast((@as(usize, 2040) * mb) / w_two);
        const split = splitMostlyOnePlane(cache_mb * mb, per_one, per_two, n_one, n_two);
        const slots_p2: u32 = @min(split.main, max_per_ssbo * 3);
        const slots_p1: u32 = @min(split.aux, max_aux);
        const slots: u32 = slots_p2 + slots_p1;
        var p2_w0_end: u32 = (slots_p2 + 1) / 2;
        var p2_w1_end: u32 = slots_p2;
        if (slots_p2 > max_per_ssbo * 2) {
            const s0: u32 = (slots_p2 + 2) / 3;
            const s1: u32 = (slots_p2 - s0 + 1) / 2;
            p2_w0_end = s0;
            p2_w1_end = s0 + s1;
        }

        const key_to_slot = try a.alloc(i32, total_keys);
        defer a.free(key_to_slot);
        @memset(key_to_slot, -1);
        const slot_key = try a.alloc(i32, slots);
        defer a.free(slot_key);
        @memset(slot_key, -1);
        const ts_sinfo = try a.alloc(u32, slots);
        defer a.free(ts_sinfo);
        @memset(ts_sinfo, 0);
        const pending = try a.alloc(u32, slots);
        defer a.free(pending);
        @memset(pending, 0);
        var heat: [HEAT_TOTAL_KEYS]u32 = @splat(0);

        var prng = std.Random.DefaultPrng.init(0x20261221 ^ cache_mb);
        const rnd = prng.random();

        // Simulate 4,000 steps of M=2 hit-overlap + async prefetch (2..4 chunks per load).
        var bg_slots: [8]usize = undefined;
        var bg_keys: [8]usize = undefined;
        var bg_cnt: usize = 0;

        for (0..4000) |step| {
            const layer = step % n_layers;

            // Complete any pending async prefetch before publishing; verify never published while pending > 0.
            if (bg_cnt > 0 and (step & 1) == 0) {
                for (0..bg_cnt) |bi| {
                    const sl = bg_slots[bi];
                    const bk = bg_keys[bi];
                    try std.testing.expectEqual(@as(i32, -1), key_to_slot[bk]);
                    try std.testing.expect(pending[sl] > 0);
                    while (pending[sl] > 0) pending[sl] -= 1;
                    slot_key[sl] = @intCast(bk);
                    key_to_slot[bk] = @intCast(sl);
                }
                bg_cnt = 0;
            }

            // Pick 12 unique kept experts for this layer (biasing towards two-plane experts so W2 is heavily exercised).
            var picks: [12]usize = undefined;
            var n_picks: usize = 0;
            var prot: [16]i32 = @splat(-1);
            while (n_picks < picks.len) {
                const key = if (n_picks == 0) blk: {
                    // Pick a two-plane expert from any layer to stress the aux pool too.
                    const idx = rnd.uintLessThan(usize, kept_keys.items.len);
                    var k = kept_keys.items[idx];
                    for (0..kept_keys.items.len) |off| {
                        const cand = kept_keys.items[(idx + off) % kept_keys.items.len];
                        if (ents[cand].two) {
                            k = cand;
                            break;
                        }
                    }
                    break :blk k;
                } else blk: {
                    const idx = rnd.uintLessThan(usize, kept_keys.items.len);
                    break :blk kept_keys.items[idx];
                };
                if (ents[key].absent) continue;
                var dup = false;
                for (picks[0..n_picks]) |p| if (p == key) {
                    dup = true;
                    break;
                };
                if (dup) continue;
                picks[n_picks] = key;
                if (key_to_slot[key] >= 0) prot[n_picks] = key_to_slot[key];
                n_picks += 1;
            }

            // Finish pending bg prefetch before loading misses (mirrors stepPair waitBgPrefetch).
            if (bg_cnt > 0) {
                for (0..bg_cnt) |bi| {
                    const sl = bg_slots[bi];
                    const bk = bg_keys[bi];
                    try std.testing.expectEqual(@as(i32, -1), key_to_slot[bk]);
                    while (pending[sl] > 0) pending[sl] -= 1;
                    slot_key[sl] = @intCast(bk);
                    key_to_slot[bk] = @intCast(sl);
                }
                bg_cnt = 0;
            }

            for (picks[0..n_picks], 0..) |key, pi| {
                try std.testing.expect(!ents[key].absent);
                var sl_i = key_to_slot[key];
                if (sl_i < 0) {
                    const in_main = !ents[key].two; // aux_two == true
                    const lo: usize = if (in_main) 0 else slots_p2;
                    const hi: usize = if (in_main) slots_p2 else slots;
                    sl_i = pickEvictVictimLfuRange(lo, hi, slot_key, &heat, &.{}, &.{}, prot[0..n_picks], layer);
                    const sl: usize = @intCast(sl_i);
                    // Must never evict a protected slot or land in the wrong pool.
                    for (prot[0..n_picks]) |ps| try std.testing.expect(ps != sl_i);
                    if (ents[key].two) {
                        try std.testing.expect(sl >= slots_p2 and sl < slots);
                    } else {
                        try std.testing.expect(sl < slots_p2);
                    }
                    if (slot_key[sl] >= 0) key_to_slot[@intCast(slot_key[sl])] = -1;
                    // Simulate 2-chunk load completing before GPU submit.
                    pending[sl] = 2;
                    const loc = tsSlotLocation(sl, slots, slots_p2, p2_w0_end, p2_w1_end, w_one, w_two);
                    try std.testing.expect(loc.words <= 0x1fff_ffff);
                    ts_sinfo[sl] = encodeTsSinfo(loc, ents[key].two);
                    pending[sl] -= 1; // chunk 0
                    pending[sl] -= 1; // chunk 1
                    try std.testing.expectEqual(@as(u32, 0), pending[sl]);
                    slot_key[sl] = @intCast(key);
                    key_to_slot[key] = sl_i;
                    prot[pi] = sl_i;
                }
                // Verify GPU-visible sinfo & slot invariants at submit time.
                const sl: usize = @intCast(sl_i);
                try std.testing.expectEqual(@as(u32, 0), pending[sl]);
                try std.testing.expectEqual(@as(i32, @intCast(key)), slot_key[sl]);
                const dec = decodeTsSinfo(ts_sinfo[sl]);
                if (ents[key].two) {
                    try std.testing.expectEqual(@as(u8, 2), dec.planes);
                    try std.testing.expectEqual(@as(u2, 2), dec.buf_id); // two-plane experts live in W2!
                    try std.testing.expectEqual(@as(u32, @intCast(((sl - slots_p2) * w_two) / 4)), dec.words);
                } else {
                    try std.testing.expectEqual(@as(u8, 1), dec.planes);
                    try std.testing.expect(dec.buf_id == 0 or dec.buf_id == 1 or dec.buf_id == 3);
                }
                heat[key] +|= 1 << 16;
            }

            // Launch 1-2 async prefetches while protecting current layer's `prot` (deduplicating candidates like planPrefetchNextM2).
            for (0..2) |_| {
                const cand = kept_keys.items[rnd.uintLessThan(usize, kept_keys.items.len)];
                if (ents[cand].absent or key_to_slot[cand] >= 0) continue;
                var dup_bg = false;
                for (bg_keys[0..bg_cnt]) |bk| if (bk == cand) {
                    dup_bg = true;
                    break;
                };
                if (dup_bg) continue;
                var pf_prot: [24]i32 = @splat(-1);
                var pc: usize = n_picks;
                for (0..n_picks) |i| pf_prot[i] = prot[i];
                for (0..bg_cnt) |i| {
                    pf_prot[pc] = @intCast(bg_slots[i]);
                    pc += 1;
                }
                const in_main = !ents[cand].two;
                const lo: usize = if (in_main) 0 else slots_p2;
                const hi: usize = if (in_main) slots_p2 else slots;
                const v = pickEvictVictimLfuRange(lo, hi, slot_key, &heat, &.{}, &.{}, pf_prot[0..pc], (layer + 1) % n_layers);
                const vu: usize = @intCast(v);
                for (prot[0..n_picks]) |ps| try std.testing.expect(ps != v);
                if (slot_key[vu] >= 0) key_to_slot[@intCast(slot_key[vu])] = -1;
                slot_key[vu] = -1; // unpublished while async chunks are pending!
                pending[vu] = 2;
                const loc = tsSlotLocation(vu, slots, slots_p2, p2_w0_end, p2_w1_end, w_one, w_two);
                ts_sinfo[vu] = encodeTsSinfo(loc, ents[cand].two);
                bg_slots[bg_cnt] = vu;
                bg_keys[bg_cnt] = cand;
                bg_cnt += 1;
            }
        }

        // Verify no absent expert was ever published.
        for (0..total_keys) |k| {
            if (ents[k].absent) try std.testing.expectEqual(@as(i32, -1), key_to_slot[k]);
        }
    }
}

test "ts_sinfo encodes all 4 SSBOs cleanly for both twinplane and mostly-one-plane layouts" {
    const w_one: u32 = 688128;
    const w_two: u32 = 1376256;
    // Mostly-one-plane (7450 one-plane across W0/W1/W3, 53 two-plane in W2):
    const loc_w0 = tsSlotLocation(0, 7503, 7450, 2484, 4967, w_one, w_two);
    const loc_w1 = tsSlotLocation(2484, 7503, 7450, 2484, 4967, w_one, w_two);
    const loc_w3 = tsSlotLocation(4967, 7503, 7450, 2484, 4967, w_one, w_two);
    const loc_w3_last = tsSlotLocation(7449, 7503, 7450, 2484, 4967, w_one, w_two);
    const loc_w2 = tsSlotLocation(7450, 7503, 7450, 2484, 4967, w_one, w_two);
    const loc_w2_last = tsSlotLocation(7502, 7503, 7450, 2484, 4967, w_one, w_two);

    try std.testing.expectEqual(TsSinfoDecoded{ .words = 0, .buf_id = 0, .planes = 1 }, decodeTsSinfo(encodeTsSinfo(loc_w0, false)));
    try std.testing.expectEqual(TsSinfoDecoded{ .words = 0, .buf_id = 1, .planes = 1 }, decodeTsSinfo(encodeTsSinfo(loc_w1, false)));
    try std.testing.expectEqual(TsSinfoDecoded{ .words = 0, .buf_id = 3, .planes = 1 }, decodeTsSinfo(encodeTsSinfo(loc_w3, false)));
    try std.testing.expect(loc_w3_last.words <= 0x1fff_ffff);
    try std.testing.expectEqual(@as(u2, 3), decodeTsSinfo(encodeTsSinfo(loc_w3_last, false)).buf_id);
    try std.testing.expectEqual(TsSinfoDecoded{ .words = 0, .buf_id = 2, .planes = 2 }, decodeTsSinfo(encodeTsSinfo(loc_w2, true)));
    try std.testing.expectEqual(TsSinfoDecoded{ .words = @intCast((52 * @as(usize, w_two)) / 4), .buf_id = 2, .planes = 2 }, decodeTsSinfo(encodeTsSinfo(loc_w2_last, true)));

    // Twinplane (two-plane across W0/W1/W3, one-plane in W2):
    const tp_w0 = tsSlotLocation(0, 5000, 4000, 1334, 2667, w_two, w_one);
    const tp_w1 = tsSlotLocation(1334, 5000, 4000, 1334, 2667, w_two, w_one);
    const tp_w3 = tsSlotLocation(2667, 5000, 4000, 1334, 2667, w_two, w_one);
    const tp_w2 = tsSlotLocation(4000, 5000, 4000, 1334, 2667, w_two, w_one);
    try std.testing.expectEqual(TsSinfoDecoded{ .words = 0, .buf_id = 0, .planes = 2 }, decodeTsSinfo(encodeTsSinfo(tp_w0, true)));
    try std.testing.expectEqual(TsSinfoDecoded{ .words = 0, .buf_id = 1, .planes = 2 }, decodeTsSinfo(encodeTsSinfo(tp_w1, true)));
    try std.testing.expectEqual(TsSinfoDecoded{ .words = 0, .buf_id = 3, .planes = 2 }, decodeTsSinfo(encodeTsSinfo(tp_w3, true)));
    try std.testing.expectEqual(TsSinfoDecoded{ .words = 0, .buf_id = 2, .planes = 1 }, decodeTsSinfo(encodeTsSinfo(tp_w2, false)));
}

test "variable-length BITCOS full-residency pool packs Sinkguard under 5000 MiB with zero overlap" {
    const a = std.testing.allocator;
    const total_keys: usize = 41 * 256;
    const mb: usize = 1024 * 1024;
    const max_ssbo: usize = 2040 * mb;

    const sizes = try a.alloc(u32, total_keys);
    defer a.free(sizes);
    @memset(sizes, 0);

    // Simulate 7,180 variable-length BITCOS 1p+45k experts (668..720 KB, avg ~694 KB aligned) + 97 2p sinks.
    var prng = std.Random.DefaultPrng.init(0xB17C05);
    const rnd = prng.random();
    var placed: usize = 0;
    for (0..total_keys) |k| {
        if (placed < 7180 and (k % 10) < 7) {
            const pages: u32 = 167 + rnd.uintLessThan(u32, 14); // 668 KB .. 720 KB
            sizes[k] = pages * 4096;
            placed += 1;
        }
    }
    const aux_bytes: usize = 97 * 1376256 + (placed + 97) * (256 + 12 + 8);
    var plan = (try planVariableOnePlanePool(a, 5000 * mb, max_ssbo, aux_bytes, sizes)).?;
    defer plan.deinit(a);

    try std.testing.expectEqual(@as(u32, @intCast(placed)), plan.n_one);
    try std.testing.expect(plan.w0_bytes <= max_ssbo and plan.w1_bytes <= max_ssbo and plan.w3_bytes <= max_ssbo);
    try std.testing.expect(plan.w0_bytes + plan.w1_bytes + plan.w3_bytes + aux_bytes <= 5000 * mb);

    // Check every key's slot is valid, 4096-byte aligned, non-overlapping, and round-trips through sinfo.
    var seen_bytes = [4]usize{ 0, 0, 0, 0 };
    for (sizes, 0..) |sz, k| {
        const sl = plan.key_to_fixed_slot[k];
        if (sz == 0) {
            try std.testing.expectEqual(@as(i32, -1), sl);
        } else {
            try std.testing.expect(sl >= 0);
            const loc = plan.locs[@intCast(sl)];
            try std.testing.expect(loc.buf_id == 0 or loc.buf_id == 1 or loc.buf_id == 3);
            try std.testing.expectEqual(@as(usize, sz), loc.stride);
            const byte_off: usize = @as(usize, loc.words) * 4;
            try std.testing.expectEqual(@as(usize, 0), byte_off & 4095);
            try std.testing.expectEqual(seen_bytes[loc.buf_id], byte_off);
            seen_bytes[loc.buf_id] += sz;
            const dec = decodeTsSinfo(encodeTsSinfo(loc, false));
            try std.testing.expectEqual(loc.buf_id, dec.buf_id);
            try std.testing.expectEqual(loc.words, dec.words);
            try std.testing.expectEqual(@as(u8, 1), dec.planes);
        }
    }
    try std.testing.expectEqual(plan.w0_bytes, seen_bytes[0]);
    try std.testing.expectEqual(plan.w1_bytes, seen_bytes[1]);
    try std.testing.expectEqual(plan.w3_bytes, seen_bytes[3]);

    // Too-small budget must return null so caller falls back to LRU.
    const small = try planVariableOnePlanePool(a, 2500 * mb, max_ssbo, aux_bytes, sizes);
    try std.testing.expect(small == null);

    // Tiny 1-expert pack must respect the 4096-byte minimum per empty SSBO in budget checks.
    const tiny = [_]u32{ 65536, 0, 0, 0 };
    try std.testing.expect((try planVariableOnePlanePool(a, 65536 + 4096, max_ssbo, 0, &tiny)) == null);
    var tiny_ok = (try planVariableOnePlanePool(a, 65536 + 8192, max_ssbo, 0, &tiny)).?;
    defer tiny_ok.deinit(a);
    try std.testing.expectEqual(@as(usize, 65536), tiny_ok.w0_bytes);
    try std.testing.expectEqual(@as(usize, 4096), tiny_ok.w1_bytes);
    try std.testing.expectEqual(@as(usize, 4096), tiny_ok.w3_bytes);
}

/// Shared eviction victim selector used by both ExpertCache and host unit tests.
/// Never returns a slot marked `pinned[i]`, `perm_pinned[i]`, listed in `prot`, or
/// currently in flight (`is_inflight_fn(inflight_ctx, i) != 0`).
/// When `decode_prot` is non-empty, skips decode-protected slots on the first pass and
/// falls back to the coldest decode-protected slot only if no unprotected slot is available.
pub fn pickEvictVictimLfuRangeProtected(
    lo: usize,
    hi: usize,
    slot_key: []const i32,
    heat: []const u32,
    pinned: []const bool,
    perm_pinned: []const bool,
    decode_prot: []const bool,
    prot: []const i32,
    here: u64,
    inflight_ctx: ?*const anyopaque,
    is_inflight_fn: ?*const fn (?*const anyopaque, u32) callconv(.c) c_int,
) i32 {
    var best: i32 = -1;
    var best_heat: u64 = 0;
    var best_wait: u64 = 1;
    var best_dp: i32 = -1;
    var best_dp_heat: u64 = 0;
    var best_dp_wait: u64 = 1;
    const groups: u64 = 41;
    var wait_lut: [41]u64 = undefined;
    for (0..41) |lk| {
        wait_lut[lk] = groups + ((@as(u64, lk) + groups - here - 1) % groups) + 1;
    }
    const has_pin = pinned.len >= hi;
    const has_perm = perm_pinned.len >= hi;
    const has_dp = decode_prot.len > 0;
    for (lo..hi) |i| {
        if ((has_pin and pinned[i]) or (!has_pin and pinned.len > i and pinned[i])) continue;
        if ((has_perm and perm_pinned[i]) or (!has_perm and perm_pinned.len > i and perm_pinned[i])) continue;
        if (is_inflight_fn) |chk| {
            if (chk(inflight_ctx, @intCast(i)) != 0) continue;
        }
        const is_dp = has_dp and decode_prot.len > i and decode_prot[i];
        const k = slot_key[i];
        const si: i32 = @intCast(i);
        if (k < 0) {
            var is_prot = false;
            for (prot) |ps| if (ps == si) {
                is_prot = true;
                break;
            };
            if (!is_prot) {
                if (!is_dp) return si;
                if (best_dp < 0) {
                    best_dp = si;
                    best_dp_heat = 0;
                    best_dp_wait = 1;
                }
            }
            continue;
        }
        const ku: usize = @intCast(k);
        const h: u64 = heat[ku];
        const lk: usize = ku >> 8;
        const wait: u64 = if (lk < 41) wait_lut[lk] else groups + ((@as(u64, lk) + groups - here - 1) % groups) + 1;
        if (is_dp) {
            if (best_dp < 0 or h * best_dp_wait < best_dp_heat * wait) {
                var is_prot = false;
                for (prot) |ps| if (ps == si) {
                    is_prot = true;
                    break;
                };
                if (is_prot) continue;
                best_dp = si;
                best_dp_heat = h;
                best_dp_wait = wait;
            }
        } else if (best < 0 or h * best_wait < best_heat * wait) {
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
    if (best_dp >= 0) return best_dp;
    for (lo..hi) |i| {
        if (perm_pinned.len > i and perm_pinned[i]) continue;
        if (is_inflight_fn) |chk| {
            if (chk(inflight_ctx, @intCast(i)) != 0) continue;
        }
        return @intCast(i);
    }
    return @intCast(lo);
}

pub fn pickEvictVictimLfuRangeGuarded(
    lo: usize,
    hi: usize,
    slot_key: []const i32,
    heat: []const u32,
    pinned: []const bool,
    perm_pinned: []const bool,
    prot: []const i32,
    here: u64,
    inflight_ctx: ?*const anyopaque,
    is_inflight_fn: ?*const fn (?*const anyopaque, u32) callconv(.c) c_int,
) i32 {
    return pickEvictVictimLfuRangeProtected(lo, hi, slot_key, heat, pinned, perm_pinned, &.{}, prot, here, inflight_ctx, is_inflight_fn);
}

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
    return pickEvictVictimLfuRangeGuarded(lo, hi, slot_key, heat, pinned, perm_pinned, prot, here, null, null);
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
    lora_path: ?[]const u8 = null,
    lora_bf16: ?[]const u8 = null,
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

    if (nonEmpty(in.lora_path)) |lp| {
        h.update(&[_]u8{0xfe});
        h.update(lp);
        if (truthyEnv(in.lora_bf16)) h.update(&[_]u8{0xfd});
        h.update(&[_]u8{0xff});
    }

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

    // Empty lora_path equals unset; active lora_path changes signature; lora_bf16 only matters with active lora_path
    try std.testing.expectEqual(base, computeLoadSig(.{ .lora_path = "", .lora_bf16 = "1" }));
    const l_a = computeLoadSig(.{ .lora_path = "/m/lora_a.safetensors" });
    const l_a0 = computeLoadSig(.{ .lora_path = "/m/lora_a.safetensors", .lora_bf16 = "0" });
    const l_a1 = computeLoadSig(.{ .lora_path = "/m/lora_a.safetensors", .lora_bf16 = "1" });
    const l_b = computeLoadSig(.{ .lora_path = "/m/lora_b.safetensors" });
    try std.testing.expectEqual(l_a, l_a0);
    try std.testing.expect(l_a != base and l_b != base and l_a != l_b and l_a1 != l_a);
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

test "sinkguard champion (6998 1p+sidecar + 53 2p) fits completely inside 5000 MB cache" {
    const mb: usize = 1024 * 1024;
    const w_one: u32 = 737_280; // 688,128 planes + 45,248 sidecar, rounded up to 4096
    const w_two: u32 = 1_376_256; // two-plane sink, no sidecar
    const s_stride: usize = 256;
    const sc_extra: usize = 8; // uvec2 SCINFO per slot
    const per_one: usize = @as(usize, w_one) + s_stride + 12 + sc_extra;
    const per_two: usize = @as(usize, w_two) + s_stride + 12 + sc_extra;
    const n_one: u32 = 6998; // 6870 L0..39 1p+sc + 128 L40 1p
    const n_two: u32 = 53;

    try std.testing.expect(mostlyOnePlane(n_one, n_two));
    const max_per_ssbo: u32 = @intCast((@as(usize, 2040) * mb) / w_one);
    const max_aux: u32 = @intCast((@as(usize, 2040) * mb) / w_two);
    const split = splitMostlyOnePlane(5000 * mb, per_one, per_two, n_one, n_two);
    const slots_p2: u32 = @min(split.main, max_per_ssbo * 3);
    const slots_p1: u32 = @min(split.aux, max_aux);

    // Every single kept expert (6998 one-plane + 53 two-plane) must get its own resident slot!
    try std.testing.expect(slots_p2 >= n_one);
    try std.testing.expect(slots_p1 >= n_two);

    const slots: u32 = slots_p2 + slots_p1;
    const s0: u32 = (slots_p2 + 2) / 3;
    const s1: u32 = (slots_p2 - s0 + 1) / 2;
    const p2_w0_end: u32 = s0;
    const p2_w1_end: u32 = s0 + s1;

    // Verify worst-case slot in every SSBO fits in 29-bit word offset and encodes/decodes cleanly.
    for ([_]usize{ 0, p2_w0_end - 1, p2_w0_end, p2_w1_end - 1, p2_w1_end, slots_p2 - 1, slots_p2, slots - 1 }) |sl| {
        const loc = tsSlotLocation(sl, slots, slots_p2, p2_w0_end, p2_w1_end, w_one, w_two);
        try std.testing.expect(loc.words <= 0x1fff_ffff);
        const is_two = sl >= slots_p2;
        const enc = encodeTsSinfo(loc, is_two);
        const dec = decodeTsSinfo(enc);
        try std.testing.expectEqual(loc.words, dec.words);
        try std.testing.expectEqual(loc.buf_id, dec.buf_id);
        try std.testing.expectEqual(@as(u8, if (is_two) 2 else 1), dec.planes);
    }
}

// ---------- M2 Binary Route Trace (TFVRT2, Spec §4.1) & Cross-Step Router-0 CPU Helper (Spec §4.4) ----------

pub const M2_TRACE_MAGIC: [8]u8 = .{ 'T', 'F', 'V', 'R', 'T', '2', 0, 0 };
pub const M2_TRACE_VERSION: u32 = 1;
pub const M2_TRACE_HEADER_BYTES: usize = 32;
pub const M2_TRACE_RECORD_BYTES: usize = 208;
pub const M2_TRACE_FLAG_HAS_D1: u32 = 1 << 0;
pub const M2_TRACE_FLAG_HAS_D2: u32 = 1 << 1;
pub const M2_TRACE_FLAG_CHAINED: u32 = 1 << 2;
pub const M2_TRACE_PAD_EXPERT: u16 = 0xFFFF;

pub fn encodeM2RouteHeader(n_layers: u32, n_experts: u32, top_k: u32, header_flags: u32) [M2_TRACE_HEADER_BYTES]u8 {
    var buf: [M2_TRACE_HEADER_BYTES]u8 = @splat(0);
    @memcpy(buf[0..8], &M2_TRACE_MAGIC);
    std.mem.writeInt(u32, buf[8..12], M2_TRACE_VERSION, .little);
    std.mem.writeInt(u32, buf[12..16], n_layers, .little);
    std.mem.writeInt(u32, buf[16..20], n_experts, .little);
    std.mem.writeInt(u32, buf[20..24], top_k, .little);
    std.mem.writeInt(u32, buf[24..28], header_flags, .little);
    std.mem.writeInt(u32, buf[28..32], 0, .little);
    return buf;
}

fn writePicks16(dst: []u8, picks: ?[]const u32, tk: usize) void {
    const n = if (picks) |p| @min(@min(p.len, tk), 16) else 0;
    for (0..16) |i| {
        const val: u16 = if (i < n) @intCast(@min(picks.?[i], @as(u32, 0xFFFE))) else M2_TRACE_PAD_EXPERT;
        std.mem.writeInt(u16, dst[i * 2 ..][0..2], val, .little);
    }
}

pub fn encodeM2RouteRecord(
    pos0: u32,
    pos1: u32,
    layer: u32,
    flags: u32,
    tk: usize,
    true0: []const u32,
    true1: []const u32,
    pf1_0: ?[]const u32,
    pf1_1: ?[]const u32,
    pf2_0: ?[]const u32,
    pf2_1: ?[]const u32,
) [M2_TRACE_RECORD_BYTES]u8 {
    var buf: [M2_TRACE_RECORD_BYTES]u8 = @splat(0);
    std.mem.writeInt(u32, buf[0..4], pos0, .little);
    std.mem.writeInt(u32, buf[4..8], pos1, .little);
    std.mem.writeInt(u32, buf[8..12], layer, .little);
    std.mem.writeInt(u32, buf[12..16], flags, .little);
    writePicks16(buf[16..48], true0, tk);
    writePicks16(buf[48..80], true1, tk);
    writePicks16(buf[80..112], pf1_0, tk);
    writePicks16(buf[112..144], pf1_1, tk);
    writePicks16(buf[144..176], pf2_0, tk);
    writePicks16(buf[176..208], pf2_1, tk);
    return buf;
}

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// CPU BF16 router-0 top-k prediction on a token embedding `emb_bf16[0..d]` for cross-step prefetch (Spec §4.4).
/// `w_bf16` has shape `[n_experts * d]` row-major; `absent_mask` (optional, len `n_experts`) masks pruned experts.
/// Writes up to `top_k` expert IDs into `out_picks` (sorted descending by logit) and returns count written.
pub fn cpuRouter0TopK(
    w_bf16: []const u16,
    emb_bf16: []const u16,
    n_experts: usize,
    d: usize,
    top_k: usize,
    absent_mask: ?[]const bool,
    out_picks: []u32,
) usize {
    const k_out = @min(@min(top_k, out_picks.len), 16);
    if (k_out == 0 or n_experts == 0 or d == 0 or w_bf16.len < n_experts * d or emb_bf16.len < d) return 0;

    var emb_f32: [4096]f32 = undefined;
    if (d > emb_f32.len) return 0;
    for (0..d) |j| emb_f32[j] = bf16ToF32(emb_bf16[j]);

    var best_val: [16]f32 = @splat(-std.math.inf(f32));
    var best_id: [16]u32 = @splat(0xFFFF_FFFF);
    var filled: usize = 0;

    for (0..n_experts) |e| {
        if (absent_mask) |am| {
            if (e < am.len and am[e]) continue;
        }
        const row = w_bf16[e * d ..][0..d];
        var acc0: f32 = 0.0;
        var acc1: f32 = 0.0;
        var acc2: f32 = 0.0;
        var acc3: f32 = 0.0;
        var j: usize = 0;
        while (j + 4 <= d) : (j += 4) {
            acc0 = @mulAdd(f32, bf16ToF32(row[j + 0]), emb_f32[j + 0], acc0);
            acc1 = @mulAdd(f32, bf16ToF32(row[j + 1]), emb_f32[j + 1], acc1);
            acc2 = @mulAdd(f32, bf16ToF32(row[j + 2]), emb_f32[j + 2], acc2);
            acc3 = @mulAdd(f32, bf16ToF32(row[j + 3]), emb_f32[j + 3], acc3);
        }
        var sum = (acc0 + acc1) + (acc2 + acc3);
        while (j < d) : (j += 1) {
            sum = @mulAdd(f32, bf16ToF32(row[j]), emb_f32[j], sum);
        }

        if (filled < k_out or sum > best_val[k_out - 1]) {
            var pos: usize = if (filled < k_out) filled else k_out - 1;
            if (filled < k_out) filled += 1;
            while (pos > 0 and sum > best_val[pos - 1]) : (pos -= 1) {
                best_val[pos] = best_val[pos - 1];
                best_id[pos] = best_id[pos - 1];
            }
            best_val[pos] = sum;
            best_id[pos] = @intCast(e);
        }
    }
    for (0..filled) |i| out_picks[i] = best_id[i];
    return filled;
}

test "TFVRT2 M2 route trace encoding matches 32-byte header + 208-byte record spec" {
    const hdr = encodeM2RouteHeader(40, 256, 8, M2_TRACE_FLAG_HAS_D1 | M2_TRACE_FLAG_HAS_D2);
    try std.testing.expectEqualSlices(u8, &M2_TRACE_MAGIC, hdr[0..8]);
    try std.testing.expectEqual(@as(u32, 1), std.mem.readInt(u32, hdr[8..12], .little));
    try std.testing.expectEqual(@as(u32, 40), std.mem.readInt(u32, hdr[12..16], .little));
    try std.testing.expectEqual(@as(u32, 256), std.mem.readInt(u32, hdr[16..20], .little));
    try std.testing.expectEqual(@as(u32, 8), std.mem.readInt(u32, hdr[20..24], .little));

    const t0 = [_]u32{ 3, 7, 11, 19 };
    const t1 = [_]u32{ 3, 8, 12, 20 };
    const p1 = [_]u32{ 5, 9, 13, 21 };
    const rec = encodeM2RouteRecord(100, 101, 14, M2_TRACE_FLAG_HAS_D1, 4, &t0, &t1, &p1, &t1, null, null);
    try std.testing.expectEqual(@as(u32, 100), std.mem.readInt(u32, rec[0..4], .little));
    try std.testing.expectEqual(@as(u32, 101), std.mem.readInt(u32, rec[4..8], .little));
    try std.testing.expectEqual(@as(u32, 14), std.mem.readInt(u32, rec[8..12], .little));
    try std.testing.expectEqual(@as(u16, 3), std.mem.readInt(u16, rec[16..18], .little));
    try std.testing.expectEqual(M2_TRACE_PAD_EXPERT, std.mem.readInt(u16, rec[24..26], .little));
    try std.testing.expectEqual(@as(u16, 5), std.mem.readInt(u16, rec[80..82], .little));
    try std.testing.expectEqual(M2_TRACE_PAD_EXPERT, std.mem.readInt(u16, rec[144..146], .little));
}

test "cpuRouter0TopK selects highest kept experts and skips absent experts" {
    const f32ToBf16 = struct {
        fn f(v: f32) u16 {
            return @intCast(@as(u32, @bitCast(v)) >> 16);
        }
    }.f;
    var w: [6 * 4]u16 = undefined;
    // Expert e has weight vector [e+1, 0, 0, 0]; emb = [1, 0, 0, 0] -> scores = 1, 2, 3, 4, 5, 6
    for (0..6) |e| {
        w[e * 4 + 0] = f32ToBf16(@floatFromInt(e + 1));
        w[e * 4 + 1] = 0;
        w[e * 4 + 2] = 0;
        w[e * 4 + 3] = 0;
    }
    const emb = [_]u16{ f32ToBf16(1.0), 0, 0, 0 };
    const absent = [_]bool{ false, false, false, false, false, true }; // expert 5 pruned!
    var picks: [3]u32 = undefined;
    const n = cpuRouter0TopK(&w, &emb, 6, 4, 3, &absent, &picks);
    try std.testing.expectEqual(@as(usize, 3), n);
    try std.testing.expectEqual(@as(u32, 4), picks[0]);
    try std.testing.expectEqual(@as(u32, 3), picks[1]);
    try std.testing.expectEqual(@as(u32, 2), picks[2]);
}

test "pickEvictVictimLfuRangeGuarded never evicts in-flight slots" {
    const slots = 4;
    const slot_key = [_]i32{ 0, 1, 2, 3 };
    var heat: [HEAT_TOTAL_KEYS]u32 = @splat(10 << 16);
    heat[0] = 0; // Coldest, would be evicted first — but mark it in-flight!
    heat[1] = 1; // Second coldest — also mark it in-flight!
    const FakeInf = struct {
        fn chk(_: ?*const anyopaque, sl: u32) callconv(.c) c_int {
            return if (sl == 0 or sl == 1) 1 else 0;
        }
    };
    const v = pickEvictVictimLfuRangeGuarded(0, slots, &slot_key, &heat, &.{}, &.{}, &.{}, 0, null, &FakeInf.chk);
    try std.testing.expect(v == 2 or v == 3);
}

// ---------- Long-Read Decode-Hot Protection & Post-Prefill Cache Re-Warm (TF_VK_REWARM=1) ----------

/// Strictly below `pf_guard`'s `1 << 16` threshold so prefill-only experts never block decode prefetching
/// or outrank decode-hot experts (`>= 1 << 16`).
pub const PREFILL_HEAT_CAP: u32 = 0x7FFF;
pub const PREFILL_DEMOTED_HEAT: u32 = 1 << 12;

/// Tiered log2 frequency weight within the prefill heat band `[0 .. PREFILL_HEAT_CAP]`:
/// universal Zipf-head experts (33+ hits/chunk) outrank 1-2 hit document-tail experts.
pub fn prefillHeatBump(count: u16) u32 {
    if (count == 0) return 0;
    if (count <= 2) return 1 << 10;
    if (count <= 8) return 2 << 10;
    if (count <= 32) return 4 << 10;
    return 8 << 10;
}

/// Update LFU heat for an expert touched during chunked prefill when `TF_VK_REWARM=1`.
/// Experts with `decode_heat > 0` retain their decode-class heat untouched; prefill-only experts
/// stay capped at `PREFILL_HEAT_CAP` (`< 1 << 16`).
pub fn applyPrefillHeat(cur_heat: u32, decode_heat_val: u32, count: u16) u32 {
    if (decode_heat_val > 0) return cur_heat;
    return @min(PREFILL_HEAT_CAP, cur_heat +| prefillHeatBump(count));
}

/// Protect up to `protect_pct`% of resident slots in `[lo..hi)` with highest `decode_heat > 0`
/// from prefill eviction, leaving at least `min_unprot` slots evictable so prefill never starves.
pub fn markDecodeProtectedSlots(
    a: std.mem.Allocator,
    lo: usize,
    hi: usize,
    protect_pct: u32,
    min_unprot: usize,
    slot_key: []const i32,
    decode_heat: []const u32,
    perm_pinned: []const bool,
    decode_prot: []bool,
) !usize {
    if (hi <= lo or protect_pct == 0 or decode_prot.len < hi) return 0;
    const pool_sz = hi - lo;
    if (pool_sz <= min_unprot) return 0;
    const cap = @min((pool_sz * @min(protect_pct, 80)) / 100, pool_sz - min_unprot);
    if (cap == 0) return 0;

    const SlotScore = struct { slot: usize, score: u32 };
    var cands: std.ArrayList(SlotScore) = .empty;
    defer cands.deinit(a);

    for (lo..hi) |sl| {
        if (perm_pinned.len > sl and perm_pinned[sl]) continue;
        const k = slot_key[sl];
        if (k < 0) continue;
        const ku: usize = @intCast(k);
        if (ku >= decode_heat.len) continue;
        const dh = decode_heat[ku];
        if (dh == 0) continue;
        try cands.append(a, .{ .slot = sl, .score = dh });
    }
    if (cands.items.len == 0) return 0;

    std.mem.sort(SlotScore, cands.items, {}, struct {
        fn lt(_: void, x: SlotScore, y: SlotScore) bool {
            if (x.score != y.score) return x.score > y.score;
            return x.slot < y.slot;
        }
    }.lt);

    const take = @min(cap, cands.items.len);
    for (cands.items[0..take]) |c| {
        decode_prot[c.slot] = true;
    }
    return take;
}

/// At the end of a long prefill: release prefill-time `decode_prot` marks and demote prefill-only
/// resident slots (`decode_heat == 0`, layers `0..39`) to `<= PREFILL_DEMOTED_HEAT` (`< 1 << 16`)
/// so `pf_guard` immediately allows decode prefetching on step 1 while preserving relative Zipf rank.
pub fn demotePrefillOnlySlots(
    slot_key: []const i32,
    heat: []u32,
    decode_heat: []const u32,
    decode_prot: []bool,
) usize {
    if (decode_prot.len > 0) @memset(decode_prot, false);
    var demoted: usize = 0;
    for (slot_key) |k| {
        if (k < 0) continue;
        const ku: usize = @intCast(k);
        if (ku >= 40 * HEAT_EXPERTS or ku >= heat.len or ku >= decode_heat.len) continue;
        if (decode_heat[ku] == 0 and heat[ku] > PREFILL_DEMOTED_HEAT) {
            heat[ku] = PREFILL_DEMOTED_HEAT;
            demoted += 1;
        }
    }
    return demoted;
}

pub const RewarmSource = enum(u8) {
    none = 0,
    decode_heat = 1,
    heat_file = 2,
    prefill_zipf = 3,
};

pub const RewarmEntry = struct {
    key: u32,
    score: u64,
};

pub const RewarmPlanResult = struct {
    keys: []u32,
    source: RewarmSource,
};

/// Build an ordered post-prefill re-warm list of up to `max_take` missing (non-resident, non-absent)
/// experts. Priority order:
///   1. Live `decode_heat` + persistent `decode_heat_total` (from decode turns / `expert_heat.bin`),
///      prioritizing MTP layer 40 (`key >= 40*256`) so single-submit MTP chaining warms immediately.
///   2. Cold-start fallback (when no decode heat exists): `prefill_counts_sum` across chunks (`>= 4`
///      token hits), bringing back universally hot experts evicted by the final prefill chunk.
/// The selected top-`max_take` keys are returned sorted ascending by `key` (layer 0..40 order)
/// so `PfQueue` streams each layer's experts right ahead of the decode sweep.
pub fn buildRewarmPlan(
    a: std.mem.Allocator,
    n_layers: usize,
    max_take: usize,
    key_to_slot: []const i32,
    absent_mask: ?[]const bool,
    decode_heat: []const u32,
    decode_heat_total: []const u64,
    prefill_counts_sum: []const u32,
) !RewarmPlanResult {
    if (max_take == 0) return .{ .keys = try a.alloc(u32, 0), .source = .none };
    const lim_keys = @min(n_layers * HEAT_EXPERTS, key_to_slot.len);
    var list: std.ArrayList(RewarmEntry) = .empty;
    defer list.deinit(a);

    var src: RewarmSource = .none;
    var has_live_decode = false;
    var has_file_heat = false;
    for (0..lim_keys) |k| {
        if (key_to_slot[k] >= 0) continue;
        if (absent_mask) |am| {
            if (k < am.len and am[k]) continue;
        }
        const dh: u64 = if (k < decode_heat.len) decode_heat[k] else 0;
        const dt: u64 = if (k < decode_heat_total.len) decode_heat_total[k] else 0;
        if (dh == 0 and dt == 0) continue;
        if (dh > 0) has_live_decode = true;
        if (dt > 0) has_file_heat = true;
        var sc: u64 = (dh << 16) +| dt;
        if (k >= 40 * HEAT_EXPERTS) sc +|= (@as(u64, 1) << 48);
        try list.append(a, .{ .key = @intCast(k), .score = sc });
    }
    if (list.items.len > 0) {
        src = if (has_live_decode) .decode_heat else if (has_file_heat) .heat_file else .decode_heat;
    } else if (prefill_counts_sum.len > 0) {
        const p_lim = @min(lim_keys, prefill_counts_sum.len);
        for (0..p_lim) |k| {
            if (key_to_slot[k] >= 0) continue;
            if (absent_mask) |am| {
                if (k < am.len and am[k]) continue;
            }
            const pc = prefill_counts_sum[k];
            if (pc < 4) continue;
            try list.append(a, .{ .key = @intCast(k), .score = pc });
        }
        if (list.items.len > 0) src = .prefill_zipf;
    }

    if (list.items.len == 0) {
        return .{ .keys = try a.alloc(u32, 0), .source = .none };
    }

    std.mem.sort(RewarmEntry, list.items, {}, struct {
        fn lt(_: void, x: RewarmEntry, y: RewarmEntry) bool {
            if (x.score != y.score) return x.score > y.score;
            return x.key < y.key;
        }
    }.lt);
    const take = @min(max_take, list.items.len);
    const out = try a.alloc(u32, take);
    for (0..take) |i| out[i] = list.items[i].key;
    std.mem.sort(u32, out, {}, std.sort.asc(u32));
    return .{ .keys = out, .source = src };
}

test "prefill heat cap stays strictly below pf_guard threshold and ranks Zipf-hot over tail" {
    var h_tail: u32 = 0;
    var h_zipf: u32 = 0;
    for (0..8) |_| {
        h_tail = applyPrefillHeat(h_tail, 0, 1);
        h_zipf = applyPrefillHeat(h_zipf, 0, 64);
    }
    try std.testing.expect(h_tail < (@as(u32, 1) << 16));
    try std.testing.expect(h_zipf < (@as(u32, 1) << 16));
    try std.testing.expect(h_zipf > h_tail);
    try std.testing.expectEqual(PREFILL_HEAT_CAP, h_zipf);
    // Decode-hot expert keeps its decode heat untouched during prefill.
    try std.testing.expectEqual(@as(u32, 5 << 16), applyPrefillHeat(5 << 16, 1 << 16, 64));
}

test "decode-hot protection preserves top decode slots during prefill and gracefully falls back" {
    const a = std.testing.allocator;
    const slots = 10;
    const slot_key = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    var heat: [HEAT_TOTAL_KEYS]u32 = @splat(1 << 14);
    var decode_heat: [HEAT_TOTAL_KEYS]u32 = @splat(0);
    // Slots 0..3 are decode-hot (even if their transient heat decayed below prefill slots!).
    decode_heat[0] = 500;
    decode_heat[1] = 400;
    decode_heat[2] = 300;
    decode_heat[3] = 200;
    heat[0] = 1;
    heat[1] = 2;
    heat[2] = 3;
    heat[3] = 4;
    var decode_prot: [slots]bool = @splat(false);

    const n_prot = try markDecodeProtectedSlots(a, 0, slots, 40, 4, &slot_key, &decode_heat, &.{}, &decode_prot);
    try std.testing.expectEqual(@as(usize, 4), n_prot);
    try std.testing.expect(decode_prot[0] and decode_prot[1] and decode_prot[2] and decode_prot[3]);
    // Victim selector must evict from unprotected slots 4..9, NOT 0..3!
    const v1 = pickEvictVictimLfuRangeProtected(0, slots, &slot_key, &heat, &.{}, &.{}, &decode_prot, &.{}, 0, null, null);
    try std.testing.expect(v1 >= 4);

    // If all unprotected slots are pinned, fallback gracefully picks coldest decode_prot slot (0).
    const pinned = [_]bool{ false, false, false, false, true, true, true, true, true, true };
    const v2 = pickEvictVictimLfuRangeProtected(0, slots, &slot_key, &heat, &pinned, &.{}, &decode_prot, &.{}, 0, null, null);
    try std.testing.expectEqual(@as(i32, 0), v2);

    // End-of-prefill demotion clears decode_prot and caps prefill-only slots below pf_guard.
    heat[5] = 0x7FFF;
    heat[0] = 3 << 16;
    const dem = demotePrefillOnlySlots(&slot_key, &heat, &decode_heat, &decode_prot);
    try std.testing.expect(dem >= 1);
    try std.testing.expect(!decode_prot[0]);
    try std.testing.expectEqual(PREFILL_DEMOTED_HEAT, heat[5]);
    try std.testing.expectEqual(@as(u32, 3 << 16), heat[0]);
}

test "buildRewarmPlan prioritizes MTP and decode heat, skips resident/absent, falls back to prefill Zipf" {
    const a = std.testing.allocator;
    var k2s: [HEAT_TOTAL_KEYS]i32 = @splat(-1);
    var absent: [HEAT_TOTAL_KEYS]bool = @splat(false);
    var dheat: [HEAT_TOTAL_KEYS]u32 = @splat(0);
    var dtotal: [HEAT_TOTAL_KEYS]u64 = @splat(0);
    var psum: [HEAT_TOTAL_KEYS]u32 = @splat(0);

    k2s[0 * 256 + 1] = 0; // already resident -> skip
    absent[0 * 256 + 2] = true; // absent -> skip
    dheat[0 * 256 + 1] = 999;
    dheat[0 * 256 + 2] = 999;
    dheat[5 * 256 + 7] = 50;
    dheat[1 * 256 + 3] = 80;
    dheat[40 * 256 + 9] = 10; // MTP layer 40 -> top priority!

    const p1 = try buildRewarmPlan(a, 41, 2, &k2s, &absent, &dheat, &dtotal, &psum);
    defer a.free(p1.keys);
    try std.testing.expectEqual(RewarmSource.decode_heat, p1.source);
    try std.testing.expectEqual(@as(usize, 2), p1.keys.len);
    // Selected: 40*256+9 (MTP) and 1*256+3 (highest non-MTP), returned sorted ascending by key!
    try std.testing.expectEqual(@as(u32, 1 * 256 + 3), p1.keys[0]);
    try std.testing.expectEqual(@as(u32, 40 * 256 + 9), p1.keys[1]);

    // Persistent heat_file source when live decode_heat is empty.
    @memset(&dheat, 0);
    dtotal[4 * 256 + 1] = 120;
    dtotal[1 * 256 + 2] = 90;
    const pf = try buildRewarmPlan(a, 41, 4, &k2s, &absent, &dheat, &dtotal, &psum);
    defer a.free(pf.keys);
    try std.testing.expectEqual(RewarmSource.heat_file, pf.source);
    try std.testing.expectEqual(@as(usize, 2), pf.keys.len);
    try std.testing.expectEqual(@as(u32, 1 * 256 + 2), pf.keys[0]);
    try std.testing.expectEqual(@as(u32, 4 * 256 + 1), pf.keys[1]);

    // Cold-start fallback when no decode heat or heat file exists: uses prefill_counts_sum >= 4.
    @memset(&dtotal, 0);
    psum[3 * 256 + 4] = 2; // too rare (<4)
    psum[2 * 256 + 5] = 40;
    psum[0 * 256 + 6] = 20;
    const p2 = try buildRewarmPlan(a, 41, 4, &k2s, &absent, &dheat, &dtotal, &psum);
    defer a.free(p2.keys);
    try std.testing.expectEqual(RewarmSource.prefill_zipf, p2.source);
    try std.testing.expectEqual(@as(usize, 2), p2.keys.len);
    try std.testing.expectEqual(@as(u32, 0 * 256 + 6), p2.keys[0]);
    try std.testing.expectEqual(@as(u32, 2 * 256 + 5), p2.keys[1]);
}
