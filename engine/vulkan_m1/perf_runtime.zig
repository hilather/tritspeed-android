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

fn gcdUsize(a_in: usize, b_in: usize) usize {
    var a = a_in;
    var b = b_in;
    while (b != 0) {
        const t = a % b;
        a = b;
        b = t;
    }
    return a;
}

/// Fast O(1)-amortized free-slot cursor + bounded sampled LFU victim selector (`TF_VK_FAST_EVICT=1`).
/// Eliminates O(N^2) linear scans during cold fill and cuts warm-eviction scan work by ~64x
/// (scanning `sample_k` slots instead of all ~4,000 slots), while preserving strict pool isolation
/// and never evicting `pinned`, `perm_pinned`, or `prot` slots. Pure cache placement: 0-bit impact on logits.
pub fn pickEvictVictimLfuFast(
    lo: usize,
    hi: usize,
    slot_key: []const i32,
    heat: []const u32,
    pinned: []const bool,
    perm_pinned: []const bool,
    prot: []const i32,
    here: u64,
    free_cursor: *usize,
    sample_cursor: *usize,
    sample_k: usize,
    out_visited: ?*u64,
) i32 {
    const span = hi -| lo;
    if (span == 0) return @intCast(lo);
    const has_pin = pinned.len >= hi;
    const has_perm = perm_pinned.len >= hi;

    // 1. O(1)-amortized empty-slot fast path using monotonic free_cursor.
    if (free_cursor.* < lo) free_cursor.* = lo;
    while (free_cursor.* < hi) {
        const i = free_cursor.*;
        free_cursor.* = i + 1;
        if (out_visited) |vp| vp.* += 1;
        if ((has_pin and pinned[i]) or (!has_pin and pinned.len > i and pinned[i])) continue;
        if ((has_perm and perm_pinned[i]) or (!has_perm and perm_pinned.len > i and perm_pinned[i])) continue;
        if (slot_key[i] < 0) {
            const si: i32 = @intCast(i);
            var is_prot = false;
            for (prot) |ps| if (ps == si) {
                is_prot = true;
                break;
            };
            if (!is_prot) return si;
        }
    }

    // 2. Bounded sampled LFU across [lo, hi) with strictly coprime stride (gcd(stride, span) == 1)
    // so every slot in the pool is visited uniformly (prevents e.g. span=3633, stride=56 -> gcd=7 thrash!).
    const k_lim = @min(span, @max(@as(usize, 16), sample_k));
    if (k_lim >= span) {
        if (out_visited) |vp| vp.* += span;
        return pickEvictVictimLfuRange(lo, hi, slot_key, heat, pinned, perm_pinned, prot, here);
    }
    var stride: usize = if (span > k_lim) span / k_lim else 1;
    if (stride < 1 or stride >= span) stride = 1;
    while (stride < span and gcdUsize(stride, span) != 1) : (stride += 1) {}
    if (stride >= span) stride = 1;
    var pos: usize = if (sample_cursor.* >= lo and sample_cursor.* < hi) sample_cursor.* - lo else 0;

    var best: i32 = -1;
    var best_heat: u64 = 0;
    var best_wait: u64 = 1;
    const groups: u64 = 41;
    var wait_lut: [41]u64 = undefined;
    for (0..41) |lk| {
        wait_lut[lk] = groups + ((@as(u64, lk) + groups - here - 1) % groups) + 1;
    }

    var visited: usize = 0;
    while (visited < k_lim) : (visited += 1) {
        const i = lo + pos;
        pos += stride;
        if (pos >= span) pos -= span;
        if (out_visited) |vp| vp.* += 1;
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
            if (!is_prot) {
                sample_cursor.* = lo + pos;
                return si;
            }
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
    sample_cursor.* = lo + pos;
    if (best >= 0) return best;
    if (out_visited) |vp| vp.* += span;
    return pickEvictVictimLfuRange(lo, hi, slot_key, heat, pinned, perm_pinned, prot, here);
}

/// Maximum speculative chain slots supported (covers all 40 layers + final head in one submit).
pub const MAX_CHAIN_LAYERS: u32 = 40;

/// Adaptive speculative chain-depth controller (`TF_VK_ADAPTIVE_CHAIN=1`, `TF_VK_ONE_SUBMIT=1`).
/// Avoids wasting command-buffer recording on zero-grid indirect dispatches during cold miss
/// storms while ramping chain depth exponentially up to `max_depth` (up to 40 layers/submit) when warm.
/// When paired with `TF_VK_ONE_SUBMIT=1`, initialized with `min_depth=4` and `allow_cooldown=false`
/// so mid-step chaining never regresses below the fixed `chain_max=4` baseline.
pub const AdaptiveChainController = struct {
    enabled: bool = false,
    min_depth: u32 = 1,
    max_depth: u32 = 4,
    allow_cooldown: bool = true,
    cur_depth: u32 = 1,
    miss_streak: u32 = 0,
    cooldown: u32 = 0,
    total_recorded: u64 = 0,
    total_executed: u64 = 0,

    pub fn init(enabled: bool, max_depth: u32) AdaptiveChainController {
        return initWithFloor(enabled, 1, max_depth, true);
    }

    pub fn initWithFloor(enabled: bool, min_depth: u32, max_depth: u32, allow_cooldown: bool) AdaptiveChainController {
        const md = @min(MAX_CHAIN_LAYERS, max_depth);
        const floor = if (md > 0) @max(@as(u32, 1), @min(md, min_depth)) else 0;
        return .{
            .enabled = enabled,
            .min_depth = floor,
            .max_depth = md,
            .allow_cooldown = allow_cooldown,
            .cur_depth = floor,
        };
    }

    pub fn reset(self: *AdaptiveChainController) void {
        const floor = if (self.max_depth > 0) @max(@as(u32, 1), @min(self.max_depth, self.min_depth)) else 0;
        self.cur_depth = floor;
        self.miss_streak = 0;
        self.cooldown = 0;
    }

    pub fn nextDepth(self: *AdaptiveChainController, layer_had_miss: bool, pf_cap: u32) u32 {
        const cap = @min(self.max_depth, pf_cap);
        if (!self.enabled or cap == 0) return cap;
        if (self.allow_cooldown) {
            if (self.cooldown > 0) {
                self.cooldown -= 1;
                // Re-probe 1 chained layer early if the current layer was a clean all-hit.
                if (!layer_had_miss and self.cooldown == 0) return @min(@max(@as(u32, 1), self.min_depth), cap);
                return 0;
            }
            if (layer_had_miss and self.miss_streak >= 2) {
                return 0;
            }
        }
        return @min(@max(self.cur_depth, @min(self.min_depth, cap)), cap);
    }

    pub fn observe(self: *AdaptiveChainController, recorded: u32, executed: u32) void {
        self.total_recorded += recorded;
        self.total_executed += executed;
        if (!self.enabled or recorded == 0) return;
        const floor = if (self.max_depth > 0) @max(@as(u32, 1), @min(self.max_depth, self.min_depth)) else 0;
        if (executed >= recorded) {
            self.miss_streak = 0;
            self.cooldown = 0;
            const next_d = if (self.cur_depth == 0) floor else self.cur_depth * 2;
            self.cur_depth = @min(self.max_depth, @max(floor, next_d));
        } else if (executed == 0) {
            self.miss_streak +|= 1;
            self.cur_depth = floor;
            if (self.allow_cooldown and self.miss_streak >= 2) {
                self.cooldown = @min(@as(u32, 4), self.miss_streak - 1);
            }
        } else {
            self.miss_streak = 0;
            self.cooldown = 0;
            self.cur_depth = @max(floor, @min(self.max_depth, executed + 1));
        }
    }
};

/// Mutually-exclusive outcome / fallback reason for each Submit #1 `TF_VK_ONE_SUBMIT` decode step.
pub const OneSubmitReason = enum {
    disabled,
    hit,
    gate_no_ts_or_ovl,
    gate_body_mixed,
    gate_heretic_col,
    gate_prof_or_check,
    gate_no_logits_or_dry,
    depth_cap,
    rec_depth_cap,
    rec_dry,
    rec_heretic,
    rec_lora,
    rec_layer_set,
    miss_l0,
    miss_mid,
};

pub const OneSubmitPlanInput = struct {
    one_submit: bool,
    ts_on: bool,
    hit_overlap: bool,
    has_heretic_moe_col: bool,
    q4_mode: bool,
    body_on: bool,
    body_all_ts: bool,
    gp0: bool,
    lora_gp0: bool,
    ts_check_left: u32,
    s_chain_plan: i32,
    s_route_topk_m2: i32,
    want_logits: bool,
    dry_n0: u32,
    dry_n1: u32,
    n_layers: u32,
    chain_layers_max: u32,
    chain_slots_alloc: u32,
};

pub const OneSubmitPlan = struct {
    depth: u32 = 0,
    skip_reason: OneSubmitReason = .disabled,
};

/// Computes Submit #1 chain depth for `TF_VK_ONE_SUBMIT`.
/// Deliberately bypasses `AdaptiveChainController` throttling so warm 0-miss steps engage the full
/// 40-layer chain immediately on the very first resident step (even right after a cold-miss storm).
/// When DRY repetition penalty is active (`dry_n0 > 0 or dry_n1 > 0`) or `!want_logits`, chains
/// `0 .. n_layers - 2` (39 layers) and falls back cleanly on ONLY the final layer so DRY penalty
/// and no-logits writeback remain 100% bit-exact.
pub fn planOneSubmitDepth(in: OneSubmitPlanInput) OneSubmitPlan {
    if (!in.one_submit) return .{ .depth = 0, .skip_reason = .disabled };
    if (!in.ts_on or !in.hit_overlap or !in.q4_mode or in.s_chain_plan < 0 or in.s_route_topk_m2 < 0) {
        return .{ .depth = 0, .skip_reason = .gate_no_ts_or_ovl };
    }
    if (in.body_on and !in.body_all_ts) {
        return .{ .depth = 0, .skip_reason = .gate_body_mixed };
    }
    if (in.has_heretic_moe_col) {
        return .{ .depth = 0, .skip_reason = .gate_heretic_col };
    }
    if (in.gp0 or in.lora_gp0 or in.ts_check_left > 0) {
        return .{ .depth = 0, .skip_reason = .gate_prof_or_check };
    }
    const cap: u32 = @min(in.n_layers, @min(in.chain_layers_max, in.chain_slots_alloc));
    if (cap == 0) return .{ .depth = 0, .skip_reason = .depth_cap };
    if (!in.want_logits or in.dry_n0 > 0 or in.dry_n1 > 0) {
        const max_non_final: u32 = if (in.n_layers > 0) in.n_layers - 1 else 0;
        const partial: u32 = @min(cap, max_non_final);
        if (partial == 0) return .{ .depth = 0, .skip_reason = .gate_no_logits_or_dry };
        return .{ .depth = partial, .skip_reason = .rec_dry };
    }
    return .{ .depth = cap, .skip_reason = .hit };
}

/// Maximum number of split submits supported by `TF_VK_ONE_SUBMIT=split` / `TF_VK_ONE_SUBMIT=2..8`.
pub const MAX_ONE_SUBMIT_SPLITS: u32 = 8;
/// Default chunk count for `TF_VK_ONE_SUBMIT` (4 main chunks: 10+10+10+10 = 40 layers, <=300 dispatches/CB,
/// ~11.8 ms/chunk on Adreno 840 — stays cleanly inside KGSL's 16 ms DVFS window with zero OPP doubling).
pub const DEFAULT_ONE_SUBMIT_SPLITS: u32 = 4;

/// Parsed configuration for `TF_VK_ONE_SUBMIT`, `TF_VK_ONE_SUBMIT_SPLITS`, and `TF_VK_ONE_SUBMIT_PIPE`.
/// Defaults ON to 4-way pipelined split-submit (`splits=4, pipeline=true`); set `TF_VK_ONE_SUBMIT=0|off|false` to disable.
pub const OneSubmitModeConfig = struct {
    enabled: bool = true,
    splits: u32 = DEFAULT_ONE_SUBMIT_SPLITS,
    pipeline: bool = true,
};

fn parseSplitCount(s: []const u8) ?u32 {
    if (s.len == 0) return null;
    const v = std.fmt.parseInt(u32, s, 10) catch return null;
    if (v == 0) return null;
    return @min(MAX_ONE_SUBMIT_SPLITS, v);
}

/// Parses `TF_VK_ONE_SUBMIT` (and optional `TF_VK_ONE_SUBMIT_SPLITS` / `TF_VK_ONE_SUBMIT_PIPE`).
/// - unset / ""                         -> default ON: 4-way pipelined split (`splits=4, pipeline=true`)
/// - "0" / "off" / "false"              -> disabled (`enabled=false`, legacy `chain_max=4`)
/// - "1" / "on" / "true" / "full"       -> Round 2 monolithic 1-submit (`splits=1, pipeline=false`)
/// - "split"                            -> 4-way pipelined split (`splits=4, pipeline=true`)
/// - "split2".."split8" or "2".."8"     -> N-way pipelined split (`splits=N, pipeline=true`)
/// - "sync" / "sync2".."sync8"          -> N-way synchronous split (`pipeline=false`)
pub fn parseOneSubmitConfig(
    one_submit_env: ?[]const u8,
    splits_env: ?[]const u8,
    pipe_env: ?[]const u8,
) OneSubmitModeConfig {
    var cfg: OneSubmitModeConfig = .{
        .enabled = true,
        .splits = DEFAULT_ONE_SUBMIT_SPLITS,
        .pipeline = true,
    };
    var explicit_sync = false;

    if (nonEmpty(one_submit_env)) |raw| {
        if (std.mem.eql(u8, raw, "0") or std.mem.eql(u8, raw, "off") or std.mem.eql(u8, raw, "false")) {
            return .{ .enabled = false, .splits = 1, .pipeline = false };
        }
        if (std.mem.eql(u8, raw, "1") or std.mem.eql(u8, raw, "on") or std.mem.eql(u8, raw, "true") or std.mem.eql(u8, raw, "full")) {
            cfg.splits = 1;
            cfg.pipeline = false;
        } else if (std.mem.eql(u8, raw, "split")) {
            cfg.splits = DEFAULT_ONE_SUBMIT_SPLITS;
            cfg.pipeline = true;
        } else if (std.mem.eql(u8, raw, "sync")) {
            cfg.splits = DEFAULT_ONE_SUBMIT_SPLITS;
            cfg.pipeline = false;
            explicit_sync = true;
        } else if (std.mem.startsWith(u8, raw, "split") and raw.len > 5) {
            if (parseSplitCount(raw[5..])) |n| {
                cfg.splits = @max(@as(u32, 2), n);
                cfg.pipeline = true;
            } else {
                cfg.splits = DEFAULT_ONE_SUBMIT_SPLITS;
                cfg.pipeline = true;
            }
        } else if (std.mem.startsWith(u8, raw, "sync") and raw.len > 4) {
            if (parseSplitCount(raw[4..])) |n| {
                cfg.splits = @max(@as(u32, 2), n);
            } else {
                cfg.splits = DEFAULT_ONE_SUBMIT_SPLITS;
            }
            cfg.pipeline = false;
            explicit_sync = true;
        } else if (parseSplitCount(raw)) |n| {
            cfg.splits = n;
            cfg.pipeline = (n >= 2);
        }
    }

    if (nonEmpty(splits_env)) |se| {
        if (parseSplitCount(se)) |n| {
            cfg.splits = n;
            if (n <= 1) {
                cfg.pipeline = false;
            } else if (!explicit_sync) {
                cfg.pipeline = true;
            }
        }
    }
    if (cfg.splits <= 1) {
        cfg.pipeline = false;
    } else if (nonEmpty(pipe_env)) |pe| {
        cfg.pipeline = (pe[0] != '0');
    }
    return cfg;
}

pub const OneSubmitChunk = struct {
    start: u32 = 0,
    len: u32 = 0,
};

pub const OneSubmitSplitPlan = struct {
    count: u32 = 0,
    max_chunk_len: u32 = 0,
    is_cold_probe: bool = false,
    chunks: [MAX_ONE_SUBMIT_SPLITS]OneSubmitChunk = @splat(.{}),
};

/// Partitions `total_depth` chained layers across `req_splits` contiguous chunks (`1..MAX_ONE_SUBMIT_SPLITS`).
/// Remainder layers are placed in interior chunks first so Chunk 0 (which carries L=0 front + L=1 PLE)
/// and the final chunk (which carries final HC + lm_head + argmax) stay time-balanced on Adreno 840.
/// For 40 layers: 1->[40], 2->[20,20], 3->[13,14,13], 4->[10,10,10,10].
pub fn planOneSubmitSplits(total_depth: u32, req_splits: u32) OneSubmitSplitPlan {
    var plan: OneSubmitSplitPlan = .{};
    if (total_depth == 0) return plan;
    const k: u32 = @min(total_depth, @max(@as(u32, 1), @min(MAX_ONE_SUBMIT_SPLITS, req_splits)));
    const base: u32 = total_depth / k;
    var rem: u32 = total_depth % k;

    var lens: [MAX_ONE_SUBMIT_SPLITS]u32 = @splat(0);
    for (0..k) |i| lens[i] = base;

    // Distribute remainder to interior chunks (1 .. k-2) first, then chunk 0, then chunk k-1.
    if (k > 2) {
        var i: usize = 1;
        while (rem > 0 and i + 1 < @as(usize, k)) : (i += 1) {
            lens[i] += 1;
            rem -= 1;
        }
    }
    if (rem > 0) {
        lens[0] += 1;
        rem -= 1;
    }
    if (rem > 0 and k > 1) {
        lens[k - 1] += 1;
        rem -= 1;
    }

    var cursor: u32 = 0;
    var max_len: u32 = 0;
    for (0..k) |i| {
        plan.chunks[i] = .{ .start = cursor, .len = lens[i] };
        cursor += lens[i];
        if (lens[i] > max_len) max_len = lens[i];
    }
    plan.count = k;
    plan.max_chunk_len = max_len;
    return plan;
}

/// Per-step miss-aware split planner (`TF_VK_ONE_SUBMIT_COLD_PROBE=1`, default ON).
/// - When the previous step had zero demand misses (`prev_step_misses == 0`), returns the full warm
///   balanced plan (`[40]` for K=1, `[10,10,10,10]` for K=4) with zero warm-up delay.
/// - When the previous step incurred demand misses (`prev_step_misses > 0`, e.g. cold Turn 1 or evicting
///   Twinplane), emits a compact front probe chunk (`4..8` layers sized to `prev_os_exec + 2`) followed
///   by balanced continuation chunks covering all remaining layers up to `total_depth`.
///   Cold misses bail out after only 4-6 recorded layers (cutting wasted 0-WG dispatches by 60-88%),
///   while any step whose front probe hits all layers continues seamlessly through Layer 39 without CPU I/O.
pub fn planAdaptiveOneSubmitChunks(
    total_depth: u32,
    req_splits: u32,
    cold_probe_on: bool,
    prev_step_misses: u64,
    prev_os_exec: u32,
) OneSubmitSplitPlan {
    if (!cold_probe_on or prev_step_misses == 0 or total_depth <= 6) {
        return planOneSubmitSplits(total_depth, req_splits);
    }
    const probe_raw: u32 = @max(@as(u32, 4), @min(@as(u32, 8), prev_os_exec + 2));
    const probe_len: u32 = @min(total_depth, probe_raw);
    const rem: u32 = total_depth - probe_len;
    if (rem == 0) {
        return planOneSubmitSplits(total_depth, 1);
    }
    const base_rem_k: u32 = if (req_splits >= 2) req_splits - 1 else 3;
    const rem_k: u32 = @min(MAX_ONE_SUBMIT_SPLITS - 1, @max(@as(u32, 1), base_rem_k));
    const tail = planOneSubmitSplits(rem, rem_k);

    var plan: OneSubmitSplitPlan = .{
        .count = 1 + tail.count,
        .max_chunk_len = @max(probe_len, tail.max_chunk_len),
        .is_cold_probe = true,
    };
    plan.chunks[0] = .{ .start = 0, .len = probe_len };
    for (0..tail.count) |i| {
        plan.chunks[1 + i] = .{
            .start = probe_len + tail.chunks[i].start,
            .len = tail.chunks[i].len,
        };
    }
    return plan;
}

/// Per-reason eligibility, engagement, and fallback counters for `TF_VK_ONE_SUBMIT`, printed on `VK_HOST_GAP`.
/// - `tries` (`eligible`): steps that passed eligibility gates and entered Submit #1 one-submit/split chaining.
/// - `engaged`: eligible steps that actually executed >= 1 chained layer in Submit #1 (`os_exec > 0`).
/// - `hits` (`full`): eligible steps that completed ALL `n_layers` without any CPU demand-miss fallback.
pub const OneSubmitStats = struct {
    hits: u64 = 0,
    engaged: u64 = 0,
    tries: u64 = 0,
    rec_sum: u64 = 0,
    exec_sum: u64 = 0,
    chunks_submitted: u64 = 0,
    cold_probes: u64 = 0,
    fb_gate: u64 = 0,
    fb_depth: u64 = 0,
    fb_dry: u64 = 0,
    fb_heretic: u64 = 0,
    fb_lora: u64 = 0,
    fb_set: u64 = 0,
    fb_miss0: u64 = 0,
    fb_miss_mid: u64 = 0,

    pub fn reset(self: *OneSubmitStats) void {
        self.* = .{};
    }

    pub fn recordSkip(self: *OneSubmitStats, reason: OneSubmitReason) void {
        switch (reason) {
            .disabled, .hit => {},
            .gate_heretic_col => self.fb_heretic += 1,
            .depth_cap => self.fb_depth += 1,
            else => self.fb_gate += 1,
        }
    }

    pub fn recordTry(
        self: *OneSubmitStats,
        n_layers: u32,
        os_chained: u32,
        os_exec: u32,
        rec_stop: OneSubmitReason,
    ) OneSubmitReason {
        return self.recordTryChunks(n_layers, os_chained, os_exec, 1, rec_stop);
    }

    pub fn recordTryChunks(
        self: *OneSubmitStats,
        n_layers: u32,
        os_chained: u32,
        os_exec: u32,
        chunks_sub: u32,
        rec_stop: OneSubmitReason,
    ) OneSubmitReason {
        self.tries += 1;
        if (os_exec > 0) self.engaged += 1;
        self.rec_sum += os_chained;
        self.exec_sum += os_exec;
        self.chunks_submitted += chunks_sub;
        if (os_exec == n_layers) {
            self.hits += 1;
            return .hit;
        }
        if (os_exec < os_chained) {
            if (os_exec == 0) {
                self.fb_miss0 += 1;
                return .miss_l0;
            }
            self.fb_miss_mid += 1;
            return .miss_mid;
        }
        switch (rec_stop) {
            .rec_dry => {
                self.fb_dry += 1;
                return .rec_dry;
            },
            .rec_heretic => {
                self.fb_heretic += 1;
                return .rec_heretic;
            },
            .rec_lora => {
                self.fb_lora += 1;
                return .rec_lora;
            },
            .rec_layer_set => {
                self.fb_set += 1;
                return .rec_layer_set;
            },
            else => {
                self.fb_depth += 1;
                return .rec_depth_cap;
            },
        }
    }
};

/// Outcome returned by `GpuSlowdownGuard.observeStep` when an intermittent GPU doubling is detected.
pub const SlowdownEvent = struct {
    triggered: bool = false,
    old_splits: u32 = 0,
    new_splits: u32 = 0,
    base_ms: f64 = 0.0,
    step_ms: f64 = 0.0,
    ratio: f64 = 1.0,
};

/// Classifies the primary cause of a detected GPU slowdown from hardware/driver diagnostic counters.
pub fn classifySlowdownCause(late_pipes: u64, race_guards: u64, ts_anomalies: u64, thermal_st: i32) []const u8 {
    if (late_pipes > 0) return "late_pipe";
    if (race_guards > 0) return "slot_race";
    if (ts_anomalies > 0) return "ts_anomaly";
    if (thermal_st >= 2) return "thermal_opp";
    return "dvfs_opp";
}

/// Parses `TF_VK_FORCE_OS_SLOW` (0/off/false/unset = disabled, on/true = step 1, N >= 1 = force-trigger
/// `GpuSlowdownGuard` on decode step N of every turn so the mid-turn split escalation path is exercised).
pub fn parseForceOsSlow(raw_env: ?[]const u8) u32 {
    const raw = nonEmpty(raw_env) orelse return 0;
    if (std.mem.eql(u8, raw, "0") or std.mem.eql(u8, raw, "off") or std.mem.eql(u8, raw, "false")) return 0;
    if (std.mem.eql(u8, raw, "on") or std.mem.eql(u8, raw, "true")) return 1;
    return std.fmt.parseInt(u32, raw, 10) catch 0;
}

/// Guards against intermittent GPU/DDR DVFS OPP doubling on Adreno 840 (observed on K=1 in Round 2 and
/// K=3 in Round 3: main_gpu_ms jumped ~49 ms -> ~95-100 ms when submit cadence crossed KGSL's 16 ms window).
/// Anchors a healthy GPU-time floor across turns (seeded by Turn 1 main_gpu_ms or early warm steps) so even
/// a Turn 2 that starts throttled on Step 0 is caught within 2 steps, logged with full diagnostics, and
/// escalated to shorter submit chunks (`1/3 -> 4 -> 8 -> 0` base fallback) to wake KGSL/LPDDR5X OPP.
pub const GpuSlowdownGuard = struct {
    enabled: bool = true,
    configured_splits: u32 = DEFAULT_ONE_SUBMIT_SPLITS,
    eff_splits: u32 = DEFAULT_ONE_SUBMIT_SPLITS,
    base_ms: f64 = 0.0,
    base_samples: u32 = 0,
    consec_slow: u32 = 0,
    cooldown: u32 = 0,
    slowdown_events: u64 = 0,
    escalations: u64 = 0,
    ratio_thresh: f64 = 1.45,
    min_slow_ms: f64 = 30.0,
    force_step: u32 = 0,
    force_fired: bool = false,
    step_seq: u64 = 0,

    pub fn init(enabled: bool, configured_splits: u32) GpuSlowdownGuard {
        return initWithForce(enabled, configured_splits, 0);
    }

    pub fn initWithForce(enabled: bool, configured_splits: u32, force_step: u32) GpuSlowdownGuard {
        return .{
            .enabled = enabled or (force_step > 0),
            .configured_splits = configured_splits,
            .eff_splits = configured_splits,
            .force_step = force_step,
        };
    }

    /// Resets per-turn escalation/streak/force state while preserving `base_ms` across turns so Turn 2
    /// immediately recognizes a 2x slowdown relative to Turn 1's healthy GPU time.
    pub fn resetTurn(self: *GpuSlowdownGuard) void {
        self.eff_splits = self.configured_splits;
        self.consec_slow = 0;
        self.cooldown = 0;
        self.slowdown_events = 0;
        self.escalations = 0;
        self.force_fired = false;
        self.step_seq = 0;
    }

    pub fn nextStepIndex(self: *GpuSlowdownGuard) u64 {
        self.step_seq += 1;
        return self.step_seq;
    }

    pub fn nextEscalatedSplits(old_s: u32) u32 {
        return if (old_s == 0)
            0
        else if (old_s < 4)
            4
        else if (old_s < MAX_ONE_SUBMIT_SPLITS)
            MAX_ONE_SUBMIT_SPLITS
        else
            0; // fallback to base chain_max=4 for remainder of turn
    }

    /// Deterministically triggers one slowdown escalation on decode step >= `force_step` (for
    /// `TF_VK_FORCE_OS_SLOW=<N>` A/B testing & host verification of the mid-turn split switch path).
    pub fn forceTriggerStep(self: *GpuSlowdownGuard, step_idx: u64, obs_ms: f64) SlowdownEvent {
        if (!self.enabled or self.force_step == 0 or self.force_fired or step_idx < @as(u64, self.force_step)) {
            return .{};
        }
        self.force_fired = true;
        const old_s = self.eff_splits;
        const new_s = nextEscalatedSplits(old_s);
        self.eff_splits = new_s;
        self.consec_slow = 0;
        self.cooldown = 4;
        self.slowdown_events += 1;
        if (new_s != old_s) self.escalations += 1;
        const ratio = if (self.base_ms > 0.0 and obs_ms > 0.0) obs_ms / self.base_ms else 1.0;
        return .{
            .triggered = true,
            .old_splits = old_s,
            .new_splits = new_s,
            .base_ms = self.base_ms,
            .step_ms = obs_ms,
            .ratio = ratio,
        };
    }

    /// Feeds pure GPU busy time from any decode step (including cold Turn 1 steps) to establish the
    /// healthy hardware GPU-time floor without being polluted by CPU flash UFS I/O time.
    pub fn observeGpuFloor(self: *GpuSlowdownGuard, gpu_ms: f64) void {
        if (!self.enabled or !(gpu_ms >= 5.0 and gpu_ms < 500.0)) return;
        if (self.base_samples == 0) {
            self.base_ms = gpu_ms;
            self.base_samples = 1;
        } else if (gpu_ms < self.base_ms) {
            self.base_ms = gpu_ms;
            self.base_samples +|= 1;
        } else if (gpu_ms <= self.base_ms * 1.15) {
            self.base_ms = self.base_ms * 0.90 + gpu_ms * 0.10;
            self.base_samples +|= 1;
        }
    }

    /// Evaluates a zero-miss one-submit/split step's main GPU/wait time. Escalates `eff_splits`
    /// (`1..3 -> 4 -> 8 -> 0` base fallback) if 2 consecutive warm steps exceed `ratio_thresh * base_ms`.
    pub fn observeWarmStep(self: *GpuSlowdownGuard, step_ms: f64, step_misses: u64) SlowdownEvent {
        if (!self.enabled or step_misses > 0 or !(step_ms >= 5.0 and step_ms < 2000.0)) {
            self.consec_slow = 0;
            return .{};
        }
        if (self.base_samples < 2) {
            if (self.base_samples == 0 or step_ms < self.base_ms) {
                self.base_ms = step_ms;
            }
            self.base_samples += 1;
            return .{};
        }
        if (self.cooldown > 0) {
            self.cooldown -= 1;
            if (step_ms <= self.base_ms * 1.20) {
                self.consec_slow = 0;
            }
            return .{};
        }
        const ratio = if (self.base_ms > 0.0) step_ms / self.base_ms else 1.0;
        if (ratio >= self.ratio_thresh and step_ms >= self.min_slow_ms) {
            self.consec_slow +|= 1;
            if (self.consec_slow >= 2) {
                const old_s = self.eff_splits;
                const new_s = nextEscalatedSplits(old_s);
                self.eff_splits = new_s;
                self.consec_slow = 0;
                self.cooldown = 4;
                self.slowdown_events += 1;
                if (new_s != old_s) self.escalations += 1;
                return .{
                    .triggered = true,
                    .old_splits = old_s,
                    .new_splits = new_s,
                    .base_ms = self.base_ms,
                    .step_ms = step_ms,
                    .ratio = ratio,
                };
            }
        } else {
            self.consec_slow = 0;
            if (step_ms < self.base_ms) {
                self.base_ms = step_ms;
            } else if (ratio <= 1.15) {
                self.base_ms = self.base_ms * 0.95 + step_ms * 0.05;
            }
        }
        return .{};
    }
};

pub const ArgmaxBf16Result = struct {
    id: u32,
    nonfinite: bool,
};

/// Exact CPU mirror of `argmax_p1.comp` + `argmax_p2.comp` over BF16 logits
/// (strict smaller-index tie-break + IEEE-754 exponent-all-ones nonfinite detection).
/// Used by the `TOP1_SRC` gate when `TF_VK_LOGITS_SHA=1` to verify that every GPU-selected
/// token matches the exact `b_logits` slice hashed into `LOGITS_SHA`.
pub fn argmaxBf16(logits: []const u16) ArgmaxBf16Result {
    var bv: f32 = @bitCast(@as(u32, 0xff80_0000)); // -inf
    var bi: u32 = std.math.maxInt(u32);
    var nf: bool = false;
    for (logits, 0..) |bits, idx| {
        const fbits: u32 = @as(u32, bits) << 16;
        if ((fbits & 0x7f80_0000) == 0x7f80_0000) nf = true;
        const v: f32 = @bitCast(fbits);
        const i_u32: u32 = @intCast(idx);
        if (v > bv or (v == bv and i_u32 < bi)) {
            bv = v;
            bi = i_u32;
        }
    }
    return .{ .id = bi, .nonfinite = nf };
}

/// Computes SHA-256 over the canonical comma-separated decimal token ID sequence
/// (`"id0,id1,..."`, zero whitespace). Emitted directly by `vk_android_chat.zig` on
/// `VK_CHAT_DONE` so `top1_sha` is immune to stdout/stderr stream interleaving.
pub fn canonicalIdsSha256(ids: []const u32) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var num_buf: [16]u8 = undefined;
    for (ids, 0..) |tid, i| {
        if (i > 0) h.update(",");
        const s = std.fmt.bufPrint(&num_buf, "{d}", .{tid}) catch unreachable;
        h.update(s);
    }
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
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

test "pickEvictVictimLfuFast fills empty slots in O(1) and respects pins/pools under eviction" {
    const slots: usize = 512;
    var slot_key: [slots]i32 = @splat(-1);
    var pinned: [slots]bool = @splat(false);
    var perm_pinned: [slots]bool = @splat(false);
    var heat: [HEAT_TOTAL_KEYS]u32 = @splat(0);

    // Pin first 16 slots permanently and test pool [0, 384) vs [384, 512).
    for (0..16) |i| {
        slot_key[i] = @intCast(i);
        perm_pinned[i] = true;
    }
    var free_main: usize = 0;
    var samp_main: usize = 0;
    var visited: u64 = 0;
    // Cold fill remaining 368 slots in [0, 384): total visited must be O(N), not O(N^2)!
    for (16..384) |k| {
        const v = pickEvictVictimLfuFast(0, 384, &slot_key, &heat, &pinned, &perm_pinned, &.{}, k % 41, &free_main, &samp_main, 64, &visited);
        try std.testing.expect(v >= 16 and v < 384);
        slot_key[@intCast(v)] = @intCast(k);
        heat[k] = @intCast((k % 10 + 1) << 16);
    }
    try std.testing.expect(visited <= 400);

    // Warm evictions must visit <= 64 slots/call and never touch pinned/protected/aux slots.
    const prot = [_]i32{ 16, 17, 18, 19 };
    visited = 0;
    for (0..200) |step| {
        const v = pickEvictVictimLfuFast(0, 384, &slot_key, &heat, &pinned, &perm_pinned, &prot, step % 41, &free_main, &samp_main, 64, &visited);
        try std.testing.expect(v >= 20 and v < 384);
        try std.testing.expect(!perm_pinned[@intCast(v)]);
        slot_key[@intCast(v)] = @intCast(500 + step);
        heat[500 + step] = 1 << 16;
    }
    try std.testing.expectEqual(@as(u64, 200 * 64), visited);
}

test "AdaptiveChainController throttles on cold miss storms and ramps exponentially when warm" {
    var ac = AdaptiveChainController.init(true, 16);
    // Warm ramp: 1 -> 2 -> 4 -> 8 -> 16
    try std.testing.expectEqual(@as(u32, 1), ac.nextDepth(false, 16));
    ac.observe(1, 1);
    try std.testing.expectEqual(@as(u32, 2), ac.nextDepth(false, 16));
    ac.observe(2, 2);
    try std.testing.expectEqual(@as(u32, 4), ac.nextDepth(false, 16));
    ac.observe(4, 4);
    try std.testing.expectEqual(@as(u32, 8), ac.nextDepth(false, 16));
    ac.observe(8, 8);
    try std.testing.expectEqual(@as(u32, 16), ac.nextDepth(false, 16));
    ac.observe(16, 16);

    // Cold miss storm: consecutive 0-hit chains throttle to 0 (cooldown)
    ac.observe(16, 0);
    try std.testing.expectEqual(@as(u32, 1), ac.nextDepth(false, 16));
    ac.observe(1, 0);
    try std.testing.expectEqual(@as(u32, 0), ac.nextDepth(true, 16));

    // Partial hit (3/8) tracks executed+1 = 4
    ac.reset();
    ac.observe(8, 3);
    try std.testing.expectEqual(@as(u32, 4), ac.nextDepth(false, 16));
}

/// CPU mirror of `ts_chain_plan_m2.comp` + `stepPair`'s one-submit 40-layer chain and CPU miss fallback,
/// for host unit testing without a Vulkan GPU.
pub const ChainSimStepResult = struct {
    submits: u32 = 0,
    one_submit_hit: bool = false,
    layers_chained: u32 = 0,
    layers_cpu_fallback: u32 = 0,
    final_head_chained: bool = false,
    state_hash: u64 = 0,
};

pub fn simulateOneSubmitStep(
    n_layers: usize,
    topk: usize,
    picks0: []const [8]u32,
    picks1: []const [8]u32,
    k2s: []i32, // [n_layers * 256], >=0 resident, -1 miss
    one_submit: bool,
    chain_max: u32,
) ChainSimStepResult {
    var out: ChainSimStepResult = .{};
    var h: u64 = 0xcbf29ce484222325;
    const mixLayer = struct {
        fn step(acc: *u64, layer: usize, p0: [8]u32, p1: [8]u32, tk: usize) void {
            var v = acc.* ^ @as(u64, @intCast(layer + 1));
            for (0..tk) |i| {
                v = (v ^ p0[i]) *% 0x100000001b3;
                v = (v ^ (@as(u64, p1[i]) << 16)) *% 0x100000001b3;
            }
            acc.* = v;
        }
    }.step;
    const allHit = struct {
        fn check(k2s_tbl: []const i32, layer: usize, p0: [8]u32, p1: [8]u32, tk: usize) bool {
            const base = layer * 256;
            for (0..tk) |i| {
                if (k2s_tbl[base + p0[i]] < 0) return false;
                if (k2s_tbl[base + p1[i]] < 0) return false;
            }
            return true;
        }
    }.check;
    const loadMissing = struct {
        fn load(k2s_tbl: []i32, layer: usize, p0: [8]u32, p1: [8]u32, tk: usize) void {
            const base = layer * 256;
            for (0..tk) |i| {
                if (k2s_tbl[base + p0[i]] < 0) k2s_tbl[base + p0[i]] = @intCast(p0[i]);
                if (k2s_tbl[base + p1[i]] < 0) k2s_tbl[base + p1[i]] = @intCast(p1[i]);
            }
        }
    }.load;

    var L: usize = 0;
    // Submit #1: L=0 front (+ speculative chain 0..chain_max-1 when one_submit is enabled)
    out.submits += 1;
    if (one_submit and chain_max > 0) {
        const depth: usize = @min(n_layers, @as(usize, chain_max));
        var ci: usize = 0;
        while (ci < depth) : (ci += 1) {
            if (!allHit(k2s, ci, picks0[ci], picks1[ci], topk)) break;
            mixLayer(&h, ci, picks0[ci], picks1[ci], topk);
            out.layers_chained += 1;
            if (ci + 1 == n_layers) out.final_head_chained = true;
        }
        L = ci;
        if (L == n_layers) {
            out.one_submit_hit = true;
            out.state_hash = h;
            return out;
        }
    }

    // CPU fallback loop from first missing layer L
    while (L < n_layers) {
        loadMissing(k2s, L, picks0[L], picks1[L], topk);
        mixLayer(&h, L, picks0[L], picks1[L], topk);
        out.layers_cpu_fallback += 1;
        out.submits += 1;
        var adv: usize = 1;
        if (L + 1 < n_layers and chain_max > 0) {
            const depth: usize = @min(n_layers - (L + 1), @as(usize, chain_max));
            var ci: usize = 0;
            while (ci < depth) : (ci += 1) {
                const Lc = L + 1 + ci;
                if (!allHit(k2s, Lc, picks0[Lc], picks1[Lc], topk)) break;
                mixLayer(&h, Lc, picks0[Lc], picks1[Lc], topk);
                out.layers_chained += 1;
                if (Lc + 1 == n_layers) out.final_head_chained = true;
                adv += 1;
            }
        }
        L += adv;
    }
    out.state_hash = h;
    return out;
}

test "AdaptiveChainController ramps up to MAX_CHAIN_LAYERS=40 for one-submit decode" {
    var ac = AdaptiveChainController.init(true, MAX_CHAIN_LAYERS);
    try std.testing.expectEqual(@as(u32, 40), ac.max_depth);
    var d = ac.nextDepth(false, 40);
    try std.testing.expectEqual(@as(u32, 1), d);
    for ([_]u32{ 2, 4, 8, 16, 32, 40 }) |want| {
        ac.observe(d, d);
        d = ac.nextDepth(false, 40);
        try std.testing.expectEqual(want, d);
    }
}

test "simulateOneSubmitStep chains all 40 layers in 1 submit and falls back cleanly on any missing layer" {
    var picks0: [40][8]u32 = undefined;
    var picks1: [40][8]u32 = undefined;
    for (0..40) |L| {
        for (0..8) |i| {
            picks0[L][i] = @intCast((L * 5 + i) % 256);
            picks1[L][i] = @intCast((L * 5 + i + 3) % 256);
        }
    }

    // Reference: no chaining (41 submits: L=0 front + 40 layer submits)
    var k2s_ref: [40 * 256]i32 = @splat(1);
    const ref = simulateOneSubmitStep(40, 8, &picks0, &picks1, &k2s_ref, false, 0);
    try std.testing.expectEqual(@as(u32, 41), ref.submits);
    try std.testing.expectEqual(@as(u32, 40), ref.layers_cpu_fallback);

    // Case 1: All 40 layers resident (sinkguard / warm twinplane) -> exactly 1 submit!
    var k2s_all: [40 * 256]i32 = @splat(1);
    const res_all = simulateOneSubmitStep(40, 8, &picks0, &picks1, &k2s_all, true, 40);
    try std.testing.expectEqual(@as(u32, 1), res_all.submits);
    try std.testing.expect(res_all.one_submit_hit);
    try std.testing.expect(res_all.final_head_chained);
    try std.testing.expectEqual(@as(u32, 40), res_all.layers_chained);
    try std.testing.expectEqual(@as(u32, 0), res_all.layers_cpu_fallback);
    try std.testing.expectEqual(ref.state_hash, res_all.state_hash);

    // Case 2: Miss at layer 0 -> Submit #1 misses at slot 0, CPU loads layer 0 & chains 1..39 (2 submits total)
    var k2s_m0: [40 * 256]i32 = @splat(1);
    k2s_m0[0 * 256 + picks0[0][2]] = -1;
    const res_m0 = simulateOneSubmitStep(40, 8, &picks0, &picks1, &k2s_m0, true, 40);
    try std.testing.expectEqual(@as(u32, 2), res_m0.submits);
    try std.testing.expect(!res_m0.one_submit_hit);
    try std.testing.expectEqual(@as(u32, 1), res_m0.layers_cpu_fallback);
    try std.testing.expectEqual(@as(u32, 39), res_m0.layers_chained);
    try std.testing.expectEqual(ref.state_hash, res_m0.state_hash);

    // Case 3: Miss at mid-layer 17 -> chains 0..16, CPU resumes at 17, chains 18..39 (2 submits total)
    var k2s_m17: [40 * 256]i32 = @splat(1);
    k2s_m17[17 * 256 + picks1[17][5]] = -1;
    const res_m17 = simulateOneSubmitStep(40, 8, &picks0, &picks1, &k2s_m17, true, 40);
    try std.testing.expectEqual(@as(u32, 2), res_m17.submits);
    try std.testing.expectEqual(@as(u32, 1), res_m17.layers_cpu_fallback);
    try std.testing.expectEqual(@as(u32, 39), res_m17.layers_chained);
    try std.testing.expectEqual(ref.state_hash, res_m17.state_hash);

    // Case 4: Miss at final layer 39 -> chains 0..38, CPU resumes at 39 (2 submits total)
    var k2s_m39: [40 * 256]i32 = @splat(1);
    k2s_m39[39 * 256 + picks0[39][7]] = -1;
    const res_m39 = simulateOneSubmitStep(40, 8, &picks0, &picks1, &k2s_m39, true, 40);
    try std.testing.expectEqual(@as(u32, 2), res_m39.submits);
    try std.testing.expectEqual(@as(u32, 1), res_m39.layers_cpu_fallback);
    try std.testing.expectEqual(@as(u32, 39), res_m39.layers_chained);
    try std.testing.expectEqual(ref.state_hash, res_m39.state_hash);

    // Case 5: Multiple misses (layers 5, 19, 31) -> 4 submits, exact state hash match!
    var k2s_multi: [40 * 256]i32 = @splat(1);
    k2s_multi[5 * 256 + picks0[5][0]] = -1;
    k2s_multi[19 * 256 + picks1[19][4]] = -1;
    k2s_multi[31 * 256 + picks0[31][1]] = -1;
    const res_multi = simulateOneSubmitStep(40, 8, &picks0, &picks1, &k2s_multi, true, 40);
    try std.testing.expectEqual(@as(u32, 4), res_multi.submits);
    try std.testing.expectEqual(@as(u32, 3), res_multi.layers_cpu_fallback);
    try std.testing.expectEqual(@as(u32, 37), res_multi.layers_chained);
    try std.testing.expectEqual(ref.state_hash, res_multi.state_hash);
}

/// 2-Wave demand miss split decision for `TF_VK_WAVE_OVERLAP=1`.
/// Given `n_miss` miss entries (ordered with any 0-job bg-prefetched hits first) and cumulative
/// `miss_job_end[i]` (jobs needed to finish entries `0..=i`), returns Wave-1 count & job boundary.
pub const WaveSplit = struct {
    w1_n: usize = 0,
    w1_jobs: usize = 0,
};

pub fn chooseWaveSplit(n_miss: usize, miss_job_end: *const [16]u16, n_jobs: usize, wave_min_miss: usize) WaveSplit {
    if (n_miss < 2 or n_jobs == 0) return .{};
    const lim = @min(n_miss, 16);
    var n_ready: usize = 0;
    while (n_ready < lim and miss_job_end[n_ready] == 0) : (n_ready += 1) {}
    if (n_ready > 0 and n_ready < lim) {
        // Bg-prefetched experts are already in VRAM (0 I/O jobs): dispatch them on cmd_aux2 immediately
        // while CPU reads all remaining true misses!
        return .{ .w1_n = n_ready, .w1_jobs = 0 };
    }
    const min_m = @max(@as(usize, 2), wave_min_miss);
    if (lim < min_m or n_jobs < 2) return .{};
    const w1_n = lim / 2;
    const w1_jobs: usize = miss_job_end[w1_n - 1];
    if (w1_jobs == 0 or w1_jobs >= n_jobs) return .{};
    return .{ .w1_n = w1_n, .w1_jobs = w1_jobs };
}

test "chooseWaveSplit dispatches bg-ready hits immediately and halves multi-miss batches" {
    // 4 true misses, 2 chunks each -> split 2 + 2 (4 + 4 jobs)
    var je4: [16]u16 = @splat(0);
    je4[0] = 2;
    je4[1] = 4;
    je4[2] = 6;
    je4[3] = 8;
    const s4 = chooseWaveSplit(4, &je4, 8, 3);
    try std.testing.expectEqual(@as(usize, 2), s4.w1_n);
    try std.testing.expectEqual(@as(usize, 4), s4.w1_jobs);

    // Below wave_min_miss (2 misses, min=3) -> no split
    const s2 = chooseWaveSplit(2, &je4, 4, 3);
    try std.testing.expectEqual(@as(usize, 0), s2.w1_n);

    // 2 bg-prefetched ready hits (0 jobs) + 1 true miss (4 jobs) -> immediate 0-job Wave 1!
    var je_bg: [16]u16 = @splat(0);
    je_bg[0] = 0;
    je_bg[1] = 0;
    je_bg[2] = 4;
    const s_bg = chooseWaveSplit(3, &je_bg, 4, 3);
    try std.testing.expectEqual(@as(usize, 2), s_bg.w1_n);
    try std.testing.expectEqual(@as(usize, 0), s_bg.w1_jobs);
}

test "planOneSubmitDepth engages 40-layer 1-submit immediately after cold-miss storm with adaptive_chain=true" {
    var picks0: [40][8]u32 = undefined;
    var picks1: [40][8]u32 = undefined;
    for (0..40) |L| {
        for (0..8) |i| {
            picks0[L][i] = @intCast((L * 5 + i) % 256);
            picks1[L][i] = @intCast((L * 5 + i + 3) % 256);
        }
    }

    // Reproduces the S26 PR 75 failure mode: TF_VK_HOST_GAP_ALL=1 + TF_VK_ONE_SUBMIT=1
    // (adaptive_chain=true, chain_max=40, chain_slots=40) after a cold step with misses!
    var ctrl = AdaptiveChainController.initWithFloor(true, 4, MAX_CHAIN_LAYERS, false);
    var stats: OneSubmitStats = .{};

    // Step 0: cold misses across 10 layers (drives miss_streak on ctrl if not floored).
    ctrl.observe(4, 0);
    ctrl.observe(4, 0);
    ctrl.observe(4, 0);
    // Mid-step controller must NEVER drop below floor=4 or enter cooldown=0!
    try std.testing.expectEqual(@as(u32, 4), ctrl.nextDepth(true, 40));

    // Step 1: all 40 layers now resident (warm sinkguard / warm twinplane).
    const plan_ok = planOneSubmitDepth(.{
        .one_submit = true,
        .ts_on = true,
        .hit_overlap = true,
        .has_heretic_moe_col = false,
        .q4_mode = true,
        .body_on = false,
        .body_all_ts = false,
        .gp0 = false,
        .lora_gp0 = false,
        .ts_check_left = 0,
        .s_chain_plan = 1,
        .s_route_topk_m2 = 2,
        .want_logits = true,
        .dry_n0 = 0,
        .dry_n1 = 0,
        .n_layers = 40,
        .chain_layers_max = 40,
        .chain_slots_alloc = 40,
    });
    // MUST request full 40 layers (not throttled to 1 or 0 by AdaptiveChainController)!
    try std.testing.expectEqual(@as(u32, 40), plan_ok.depth);
    try std.testing.expectEqual(OneSubmitReason.hit, plan_ok.skip_reason);

    var k2s_warm: [40 * 256]i32 = @splat(1);
    const res = simulateOneSubmitStep(40, 8, &picks0, &picks1, &k2s_warm, true, plan_ok.depth);
    try std.testing.expect(res.one_submit_hit);
    try std.testing.expectEqual(@as(u32, 1), res.submits);
    try std.testing.expectEqual(@as(u32, 40), res.layers_chained);
    const out_reason = stats.recordTry(40, plan_ok.depth, res.layers_chained, .hit);
    try std.testing.expectEqual(OneSubmitReason.hit, out_reason);
    try std.testing.expectEqual(@as(u64, 1), stats.hits);
    try std.testing.expectEqual(@as(u64, 1), stats.tries);
    try std.testing.expectEqual(@as(u64, 0), stats.fb_depth);
}

test "OneSubmitStats classifies every pre-submit, recording, and planner-miss fallback reason" {
    var st: OneSubmitStats = .{};
    const base_in = OneSubmitPlanInput{
        .one_submit = true,
        .ts_on = true,
        .hit_overlap = true,
        .has_heretic_moe_col = false,
        .q4_mode = true,
        .body_on = false,
        .body_all_ts = false,
        .gp0 = false,
        .lora_gp0 = false,
        .ts_check_left = 0,
        .s_chain_plan = 1,
        .s_route_topk_m2 = 2,
        .want_logits = true,
        .dry_n0 = 0,
        .dry_n1 = 0,
        .n_layers = 40,
        .chain_layers_max = 40,
        .chain_slots_alloc = 40,
    };

    var p_dry = base_in;
    p_dry.dry_n0 = 4;
    const r_dry = planOneSubmitDepth(p_dry);
    try std.testing.expectEqual(@as(u32, 39), r_dry.depth);
    try std.testing.expectEqual(OneSubmitReason.rec_dry, r_dry.skip_reason);
    try std.testing.expectEqual(OneSubmitReason.rec_dry, st.recordTry(40, 39, 39, r_dry.skip_reason));

    var p_no_ts = base_in;
    p_no_ts.ts_on = false;
    const r_nots = planOneSubmitDepth(p_no_ts);
    try std.testing.expectEqual(@as(u32, 0), r_nots.depth);
    try std.testing.expectEqual(OneSubmitReason.gate_no_ts_or_ovl, r_nots.skip_reason);
    st.recordSkip(r_nots.skip_reason);

    var p_her = base_in;
    p_her.has_heretic_moe_col = true;
    const r_her = planOneSubmitDepth(p_her);
    try std.testing.expectEqual(OneSubmitReason.gate_heretic_col, r_her.skip_reason);
    st.recordSkip(r_her.skip_reason);

    var p_cap0 = base_in;
    p_cap0.chain_layers_max = 0;
    const r_cap0 = planOneSubmitDepth(p_cap0);
    try std.testing.expectEqual(OneSubmitReason.depth_cap, r_cap0.skip_reason);
    st.recordSkip(r_cap0.skip_reason);

    try std.testing.expectEqual(OneSubmitReason.hit, st.recordTry(40, 40, 40, .hit));
    try std.testing.expectEqual(OneSubmitReason.miss_l0, st.recordTry(40, 40, 0, .hit));
    try std.testing.expectEqual(OneSubmitReason.miss_mid, st.recordTry(40, 40, 12, .hit));
    try std.testing.expectEqual(OneSubmitReason.rec_depth_cap, st.recordTry(40, 4, 4, .rec_depth_cap));
    try std.testing.expectEqual(OneSubmitReason.rec_lora, st.recordTry(40, 5, 5, .rec_lora));
    try std.testing.expectEqual(OneSubmitReason.rec_layer_set, st.recordTry(40, 3, 3, .rec_layer_set));
    try std.testing.expectEqual(OneSubmitReason.rec_heretic, st.recordTry(40, 8, 8, .rec_heretic));

    try std.testing.expectEqual(@as(u64, 1), st.hits);
    try std.testing.expectEqual(@as(u64, 7), st.engaged);
    try std.testing.expectEqual(@as(u64, 8), st.tries);
    try std.testing.expectEqual(@as(u64, 1), st.fb_gate);
    try std.testing.expectEqual(@as(u64, 2), st.fb_depth);
    try std.testing.expectEqual(@as(u64, 1), st.fb_dry);
    try std.testing.expectEqual(@as(u64, 2), st.fb_heretic);
    try std.testing.expectEqual(@as(u64, 1), st.fb_lora);
    try std.testing.expectEqual(@as(u64, 1), st.fb_set);
    try std.testing.expectEqual(@as(u64, 1), st.fb_miss0);
    try std.testing.expectEqual(@as(u64, 1), st.fb_miss_mid);
}

/// CPU mirror of split-submit (`TF_VK_ONE_SUBMIT=split` / `2..8`) + early chunk bailout + capped fallback.
pub const SplitSimStepResult = struct {
    submits: u32 = 0,
    os_chunks_submitted: u32 = 0,
    os_layers_recorded: u32 = 0,
    os_layers_executed: u32 = 0,
    max_cb_chained: u32 = 0,
    one_submit_hit: bool = false,
    state_hash: u64 = 0,
};

pub fn simulateSplitSubmitStep(
    n_layers: usize,
    topk: usize,
    picks0: []const [8]u32,
    picks1: []const [8]u32,
    k2s: []i32,
    chain_max: u32,
    req_splits: u32,
) SplitSimStepResult {
    var out: SplitSimStepResult = .{};
    var h: u64 = 0xcbf29ce484222325;
    const mixLayer = struct {
        fn step(acc: *u64, layer: usize, p0: [8]u32, p1: [8]u32, tk: usize) void {
            var v = acc.* ^ @as(u64, @intCast(layer + 1));
            for (0..tk) |i| {
                v = (v ^ p0[i]) *% 0x100000001b3;
                v = (v ^ (@as(u64, p1[i]) << 16)) *% 0x100000001b3;
            }
            acc.* = v;
        }
    }.step;
    const allHit = struct {
        fn check(k2s_tbl: []const i32, layer: usize, p0: [8]u32, p1: [8]u32, tk: usize) bool {
            const base = layer * 256;
            for (0..tk) |i| {
                if (k2s_tbl[base + p0[i]] < 0) return false;
                if (k2s_tbl[base + p1[i]] < 0) return false;
            }
            return true;
        }
    }.check;
    const loadMissing = struct {
        fn load(k2s_tbl: []i32, layer: usize, p0: [8]u32, p1: [8]u32, tk: usize) void {
            const base = layer * 256;
            for (0..tk) |i| {
                if (k2s_tbl[base + p0[i]] < 0) k2s_tbl[base + p0[i]] = @intCast(p0[i]);
                if (k2s_tbl[base + p1[i]] < 0) k2s_tbl[base + p1[i]] = @intCast(p1[i]);
            }
        }
    }.load;

    const total_depth: u32 = @min(@as(u32, @intCast(n_layers)), chain_max);
    const plan = planOneSubmitSplits(total_depth, req_splits);
    var L: usize = 0;

    for (0..plan.count) |ci| {
        const ch = plan.chunks[ci];
        out.submits += 1;
        out.os_chunks_submitted += 1;
        out.os_layers_recorded += ch.len;
        if (ch.len > out.max_cb_chained) out.max_cb_chained = ch.len;
        var c_exec: u32 = 0;
        while (c_exec < ch.len) : (c_exec += 1) {
            const Lc: usize = @as(usize, ch.start) + @as(usize, c_exec);
            if (!allHit(k2s, Lc, picks0[Lc], picks1[Lc], topk)) break;
            mixLayer(&h, Lc, picks0[Lc], picks1[Lc], topk);
        }
        out.os_layers_executed += c_exec;
        L = @as(usize, ch.start) + @as(usize, c_exec);
        if (c_exec < ch.len) break; // early bailout: do not submit later chunks!
    }
    if (L == n_layers) {
        out.one_submit_hit = true;
        out.state_hash = h;
        return out;
    }

    const fb_cap: u32 = if (req_splits >= 2) plan.max_chunk_len else chain_max;
    while (L < n_layers) {
        loadMissing(k2s, L, picks0[L], picks1[L], topk);
        mixLayer(&h, L, picks0[L], picks1[L], topk);
        out.submits += 1;
        var adv: usize = 1;
        if (L + 1 < n_layers and fb_cap > 0) {
            const depth: usize = @min(n_layers - (L + 1), @as(usize, fb_cap));
            if (depth > out.max_cb_chained) out.max_cb_chained = @intCast(depth);
            var ci: usize = 0;
            while (ci < depth) : (ci += 1) {
                const Lc = L + 1 + ci;
                if (!allHit(k2s, Lc, picks0[Lc], picks1[Lc], topk)) break;
                mixLayer(&h, Lc, picks0[Lc], picks1[Lc], topk);
                adv += 1;
            }
        }
        L += adv;
    }
    out.state_hash = h;
    return out;
}

test "parseOneSubmitConfig defaults ON (split4) with env opt-out and parses monolithic, split, sync, overrides" {
    const def = parseOneSubmitConfig(null, null, null);
    try std.testing.expect(def.enabled);
    try std.testing.expectEqual(@as(u32, 4), def.splits);
    try std.testing.expect(def.pipeline);

    const def_empty = parseOneSubmitConfig("", null, null);
    try std.testing.expect(def_empty.enabled and def_empty.splits == 4 and def_empty.pipeline);

    // Explicit opt-out
    try std.testing.expect(!parseOneSubmitConfig("0", null, null).enabled);
    try std.testing.expect(!parseOneSubmitConfig("off", "4", "1").enabled);
    try std.testing.expect(!parseOneSubmitConfig("false", "3", "1").enabled);

    // Round 2 monolithic mode
    const r2 = parseOneSubmitConfig("1", null, null);
    try std.testing.expect(r2.enabled and r2.splits == 1 and !r2.pipeline);

    // Default split mode -> 4 chunks, pipelined
    const sp = parseOneSubmitConfig("split", null, null);
    try std.testing.expect(sp.enabled and sp.splits == 4 and sp.pipeline);

    // Explicit N-way split / sync
    const sp3 = parseOneSubmitConfig("split3", null, null);
    try std.testing.expect(sp3.enabled and sp3.splits == 3 and sp3.pipeline);
    const n4 = parseOneSubmitConfig("4", null, null);
    try std.testing.expect(n4.enabled and n4.splits == 4 and n4.pipeline);
    const sy = parseOneSubmitConfig("sync", null, null);
    try std.testing.expect(sy.enabled and sy.splits == 4 and !sy.pipeline);
    const sy3 = parseOneSubmitConfig("sync3", null, null);
    try std.testing.expect(sy3.enabled and sy3.splits == 3 and !sy3.pipeline);

    // Explicit overrides & clamping (including on default unset TF_VK_ONE_SUBMIT)
    const def_ov = parseOneSubmitConfig(null, "3", "0");
    try std.testing.expect(def_ov.enabled and def_ov.splits == 3 and !def_ov.pipeline);
    const ov = parseOneSubmitConfig("1", "4", null);
    try std.testing.expect(ov.enabled and ov.splits == 4 and ov.pipeline);
    const ov_nopipe = parseOneSubmitConfig("split", "4", "0");
    try std.testing.expect(ov_nopipe.enabled and ov_nopipe.splits == 4 and !ov_nopipe.pipeline);
    const ov_clamp = parseOneSubmitConfig("1", "99", "1");
    try std.testing.expect(ov_clamp.enabled and ov_clamp.splits == MAX_ONE_SUBMIT_SPLITS and ov_clamp.pipeline);
}

test "planAdaptiveOneSubmitChunks probes short on cold misses and runs full balanced splits when warm" {
    const w4 = planAdaptiveOneSubmitChunks(40, 4, true, 0, 0);
    try std.testing.expect(!w4.is_cold_probe);
    try std.testing.expectEqual(@as(u32, 4), w4.count);
    try std.testing.expectEqual(@as(u32, 10), w4.chunks[0].len);

    const w1 = planAdaptiveOneSubmitChunks(40, 1, true, 0, 0);
    try std.testing.expect(!w1.is_cold_probe);
    try std.testing.expectEqual(@as(u32, 1), w1.count);
    try std.testing.expectEqual(@as(u32, 40), w1.chunks[0].len);

    // Cold Twinplane (prev_os_exec=1): 4-layer probe + tail summing to 40!
    const c_tp = planAdaptiveOneSubmitChunks(40, 4, true, 50, 1);
    try std.testing.expect(c_tp.is_cold_probe);
    try std.testing.expectEqual(@as(u32, 4), c_tp.chunks[0].len);
    var sum: u32 = 0;
    for (0..c_tp.count) |i| {
        try std.testing.expectEqual(sum, c_tp.chunks[i].start);
        sum += c_tp.chunks[i].len;
    }
    try std.testing.expectEqual(@as(u32, 40), sum);

    // Cold Sinkguard Turn 1 (prev_os_exec=4 -> probe 6 + tail covering 34 layers)
    const c_sg = planAdaptiveOneSubmitChunks(40, 4, true, 40, 4);
    try std.testing.expect(c_sg.is_cold_probe);
    try std.testing.expectEqual(@as(u32, 6), c_sg.chunks[0].len);
    sum = 0;
    for (0..c_sg.count) |i| {
        try std.testing.expectEqual(sum, c_sg.chunks[i].start);
        sum += c_sg.chunks[i].len;
    }
    try std.testing.expectEqual(@as(u32, 40), sum);

    // Cold probe disabled -> returns normal warm split plan even with misses.
    const no_probe = planAdaptiveOneSubmitChunks(40, 4, false, 40, 0);
    try std.testing.expect(!no_probe.is_cold_probe);
    try std.testing.expectEqual(@as(u32, 10), no_probe.chunks[0].len);
}

test "GpuSlowdownGuard catches intermittent 2x doubling and escalates splits cleanly" {
    var g = GpuSlowdownGuard.init(true, 3);
    g.observeGpuFloor(47.0);
    g.observeGpuFloor(46.8);
    g.resetTurn();
    try std.testing.expectEqual(@as(u32, 3), g.eff_splits);

    // Cold steps with misses must NEVER trigger slowdown escalation.
    try std.testing.expect(!g.observeWarmStep(110.0, 12).triggered);
    try std.testing.expect(!g.observeWarmStep(120.0, 8).triggered);

    // Two consecutive 2x warm steps (95 ms vs ~47 ms base) trigger escalation 3 -> 4!
    try std.testing.expect(!g.observeWarmStep(94.5, 0).triggered);
    const ev1 = g.observeWarmStep(95.2, 0);
    try std.testing.expect(ev1.triggered);
    try std.testing.expectEqual(@as(u32, 3), ev1.old_splits);
    try std.testing.expectEqual(@as(u32, 4), ev1.new_splits);
    try std.testing.expectEqual(@as(u32, 4), g.eff_splits);
    try std.testing.expectEqual(@as(u64, 1), g.slowdown_events);

    // After 4 cooldown steps, if still doubled, escalates 4 -> 8 -> 0 (base fallback).
    for (0..4) |_| try std.testing.expect(!g.observeWarmStep(95.0, 0).triggered);
    try std.testing.expect(!g.observeWarmStep(95.0, 0).triggered);
    const ev2 = g.observeWarmStep(95.0, 0);
    try std.testing.expect(ev2.triggered and ev2.old_splits == 4 and ev2.new_splits == 8);

    for (0..4) |_| try std.testing.expect(!g.observeWarmStep(95.0, 0).triggered);
    try std.testing.expect(!g.observeWarmStep(95.0, 0).triggered);
    const ev3 = g.observeWarmStep(95.0, 0);
    try std.testing.expect(ev3.triggered and ev3.old_splits == 8 and ev3.new_splits == 0);

    try std.testing.expectEqualStrings("late_pipe", classifySlowdownCause(1, 0, 0, 0));
    try std.testing.expectEqualStrings("slot_race", classifySlowdownCause(0, 1, 0, 0));
    try std.testing.expectEqualStrings("ts_anomaly", classifySlowdownCause(0, 0, 1, 0));
    try std.testing.expectEqualStrings("thermal_opp", classifySlowdownCause(0, 0, 0, 2));
    try std.testing.expectEqualStrings("dvfs_opp", classifySlowdownCause(0, 0, 0, 0));
}

test "pickEvictVictimLfuFast coprime stride covers all 3633 slots (no gcd=7 cache thrash)" {
    const span: usize = 3633;
    const a = std.testing.allocator;
    const slot_key = try a.alloc(i32, span);
    defer a.free(slot_key);
    const heat = try a.alloc(u32, HEAT_TOTAL_KEYS);
    defer a.free(heat);
    @memset(heat, 100 << 16);
    for (0..span) |i| slot_key[i] = @intCast(i);
    // Place a single ultra-cold victim at an index NOT divisible by 7 (index 1, heat=1).
    heat[1] = 1 << 16;

    var free_cur: usize = span;
    var samp_cur: usize = 0;
    var found_idx1 = false;
    for (0..64) |_| {
        const v = pickEvictVictimLfuFast(0, span, slot_key, heat, &.{}, &.{}, &.{}, 0, &free_cur, &samp_cur, 64, null);
        if (v == 1) {
            found_idx1 = true;
            break;
        }
    }
    try std.testing.expect(found_idx1);
}

test "planOneSubmitSplits balances 40 layers across 1..8 chunks with interior remainder placement" {
    const p1 = planOneSubmitSplits(40, 1);
    try std.testing.expectEqual(@as(u32, 1), p1.count);
    try std.testing.expectEqual(@as(u32, 40), p1.chunks[0].len);

    const p2 = planOneSubmitSplits(40, 2);
    try std.testing.expectEqual(@as(u32, 2), p2.count);
    try std.testing.expectEqual(@as(u32, 20), p2.chunks[0].len);
    try std.testing.expectEqual(@as(u32, 20), p2.chunks[1].len);
    try std.testing.expectEqual(@as(u32, 20), p2.chunks[1].start);

    // 40 / 3 -> [13, 14, 13] so chunk 0 (L0 front + PLE) and chunk 2 (lm_head) stay balanced!
    const p3 = planOneSubmitSplits(40, 3);
    try std.testing.expectEqual(@as(u32, 3), p3.count);
    try std.testing.expectEqual(@as(u32, 14), p3.max_chunk_len);
    try std.testing.expectEqual(@as(u32, 0), p3.chunks[0].start);
    try std.testing.expectEqual(@as(u32, 13), p3.chunks[0].len);
    try std.testing.expectEqual(@as(u32, 13), p3.chunks[1].start);
    try std.testing.expectEqual(@as(u32, 14), p3.chunks[1].len);
    try std.testing.expectEqual(@as(u32, 27), p3.chunks[2].start);
    try std.testing.expectEqual(@as(u32, 13), p3.chunks[2].len);

    const p4 = planOneSubmitSplits(40, 4);
    try std.testing.expectEqual(@as(u32, 4), p4.count);
    try std.testing.expectEqual(@as(u32, 10), p4.max_chunk_len);
    for (0..4) |i| {
        try std.testing.expectEqual(@as(u32, @intCast(i * 10)), p4.chunks[i].start);
        try std.testing.expectEqual(@as(u32, 10), p4.chunks[i].len);
    }

    // Degenerate / small depths stay contiguous and sum exactly to total_depth.
    try std.testing.expectEqual(@as(u32, 0), planOneSubmitSplits(0, 3).count);
    for ([_]u32{ 1, 2, 3, 5, 17, 39, 40 }) |d| {
        for ([_]u32{ 1, 2, 3, 4, 6, 8 }) |k| {
            const p = planOneSubmitSplits(d, k);
            var sum: u32 = 0;
            for (0..p.count) |i| {
                try std.testing.expectEqual(sum, p.chunks[i].start);
                try std.testing.expect(p.chunks[i].len >= 1);
                try std.testing.expect(p.chunks[i].len <= p.max_chunk_len);
                sum += p.chunks[i].len;
            }
            try std.testing.expectEqual(d, sum);
        }
    }
}

test "simulateSplitSubmitStep preserves exactness, cuts CB size, and bails out early on misses" {
    var picks0: [40][8]u32 = undefined;
    var picks1: [40][8]u32 = undefined;
    for (0..40) |L| {
        for (0..8) |i| {
            picks0[L][i] = @intCast((L * 5 + i) % 256);
            picks1[L][i] = @intCast((L * 5 + i + 3) % 256);
        }
    }
    var k2s_ref: [40 * 256]i32 = @splat(1);
    const ref = simulateOneSubmitStep(40, 8, &picks0, &picks1, &k2s_ref, false, 0);

    // All-hit across K=1..4: exact state hash, exact submit counts, bounded max_cb_chained!
    for ([_]u32{ 1, 2, 3, 4 }) |k| {
        var k2s: [40 * 256]i32 = @splat(1);
        const r = simulateSplitSubmitStep(40, 8, &picks0, &picks1, &k2s, 40, k);
        try std.testing.expect(r.one_submit_hit);
        try std.testing.expectEqual(k, r.submits);
        try std.testing.expectEqual(k, r.os_chunks_submitted);
        try std.testing.expectEqual(@as(u32, 40), r.os_layers_recorded);
        try std.testing.expectEqual(@as(u32, 40), r.os_layers_executed);
        try std.testing.expectEqual(planOneSubmitSplits(40, k).max_chunk_len, r.max_cb_chained);
        try std.testing.expectEqual(ref.state_hash, r.state_hash);
    }

    // K=3 early bailout on Chunk-0 miss (L=5): submits ONLY Chunk 0 (13 layers, NOT 40!), exact hash!
    var k2s_m5: [40 * 256]i32 = @splat(1);
    k2s_m5[5 * 256 + picks0[5][2]] = -1;
    const r_m5 = simulateSplitSubmitStep(40, 8, &picks0, &picks1, &k2s_m5, 40, 3);
    try std.testing.expect(!r_m5.one_submit_hit);
    try std.testing.expectEqual(@as(u32, 1), r_m5.os_chunks_submitted);
    try std.testing.expectEqual(@as(u32, 13), r_m5.os_layers_recorded);
    try std.testing.expectEqual(@as(u32, 5), r_m5.os_layers_executed);
    try std.testing.expect(r_m5.max_cb_chained <= 14);
    try std.testing.expectEqual(ref.state_hash, r_m5.state_hash);

    // K=3 miss at Chunk-1 boundary (L=13): Chunk 0 hits all 13, Chunk 1 misses at L=13 -> 2 chunks (27 rec)
    var k2s_m13: [40 * 256]i32 = @splat(1);
    k2s_m13[13 * 256 + picks1[13][0]] = -1;
    const r_m13 = simulateSplitSubmitStep(40, 8, &picks0, &picks1, &k2s_m13, 40, 3);
    try std.testing.expectEqual(@as(u32, 2), r_m13.os_chunks_submitted);
    try std.testing.expectEqual(@as(u32, 27), r_m13.os_layers_recorded);
    try std.testing.expectEqual(@as(u32, 13), r_m13.os_layers_executed);
    try std.testing.expect(r_m13.max_cb_chained <= 14);
    try std.testing.expectEqual(ref.state_hash, r_m13.state_hash);

    // K=3 miss at final layer (L=39): all 3 chunks submitted (40 rec, 39 exec) + 1 fallback submit = 4 submits!
    var k2s_m39: [40 * 256]i32 = @splat(1);
    k2s_m39[39 * 256 + picks0[39][7]] = -1;
    const r_m39 = simulateSplitSubmitStep(40, 8, &picks0, &picks1, &k2s_m39, 40, 3);
    try std.testing.expectEqual(@as(u32, 3), r_m39.os_chunks_submitted);
    try std.testing.expectEqual(@as(u32, 4), r_m39.submits);
    try std.testing.expectEqual(@as(u32, 39), r_m39.os_layers_executed);
    try std.testing.expectEqual(ref.state_hash, r_m39.state_hash);
}

test "parseForceOsSlow and GpuSlowdownGuard forceTriggerStep switch splits mid-turn and re-arm on Turn 2" {
    try std.testing.expectEqual(@as(u32, 0), parseForceOsSlow(null));
    try std.testing.expectEqual(@as(u32, 0), parseForceOsSlow(""));
    try std.testing.expectEqual(@as(u32, 0), parseForceOsSlow("0"));
    try std.testing.expectEqual(@as(u32, 0), parseForceOsSlow("off"));
    try std.testing.expectEqual(@as(u32, 0), parseForceOsSlow("false"));
    try std.testing.expectEqual(@as(u32, 1), parseForceOsSlow("on"));
    try std.testing.expectEqual(@as(u32, 1), parseForceOsSlow("true"));
    try std.testing.expectEqual(@as(u32, 10), parseForceOsSlow("10"));
    try std.testing.expectEqual(@as(u32, 0), parseForceOsSlow("bogus"));

    var g = GpuSlowdownGuard.initWithForce(true, 1, 5);
    g.observeGpuFloor(46.0);
    g.observeGpuFloor(45.5);
    // Steps 1..4 do not trigger; step 5 deterministically escalates 1 -> 4!
    for (1..5) |_| {
        const s = g.nextStepIndex();
        try std.testing.expect(!g.forceTriggerStep(s, 48.0).triggered);
    }
    const ev = g.forceTriggerStep(g.nextStepIndex(), 48.0);
    try std.testing.expect(ev.triggered);
    try std.testing.expectEqual(@as(u32, 1), ev.old_splits);
    try std.testing.expectEqual(@as(u32, 4), ev.new_splits);
    try std.testing.expectEqual(@as(u32, 4), g.eff_splits);
    try std.testing.expectEqual(@as(u64, 1), g.slowdown_events);
    // Does not fire a second time in the same turn.
    try std.testing.expect(!g.forceTriggerStep(g.nextStepIndex(), 48.0).triggered);

    // Turn 2 resetTurn restores configured_splits and re-arms forceTriggerStep for Turn 2!
    g.resetTurn();
    try std.testing.expectEqual(@as(u32, 1), g.eff_splits);
    try std.testing.expectEqual(@as(u64, 0), g.slowdown_events);
    for (1..5) |_| {
        try std.testing.expect(!g.forceTriggerStep(g.nextStepIndex(), 50.0).triggered);
    }
    const ev2 = g.forceTriggerStep(g.nextStepIndex(), 50.0);
    try std.testing.expect(ev2.triggered and ev2.old_splits == 1 and ev2.new_splits == 4);
}

test "argmaxBf16 matches GPU tie-break/nonfinite rules and canonicalIdsSha256 matches canonical digest" {
    // BF16 bit patterns: -2.0=0xc000, -0.0=0x8000, +0.0=0x0000, 1.5=0x3fc0, 2.0=0x4000, +inf=0x7f80, NaN=0x7fc0
    const logits_tie = [_]u16{ 0xc000, 0x3fc0, 0x4000, 0x4000, 0x0000 };
    const r_tie = argmaxBf16(&logits_tie);
    try std.testing.expectEqual(@as(u32, 2), r_tie.id);
    try std.testing.expect(!r_tie.nonfinite);

    // -0.0 vs +0.0 tie breaks to smaller index (index 0)
    const logits_zero = [_]u16{ 0x8000, 0x0000 };
    const r_zero = argmaxBf16(&logits_zero);
    try std.testing.expectEqual(@as(u32, 0), r_zero.id);
    try std.testing.expect(!r_zero.nonfinite);

    // All -inf breaks to index 0 and flags nonfinite
    const logits_ninf = [_]u16{ 0xff80, 0xff80 };
    const r_ninf = argmaxBf16(&logits_ninf);
    try std.testing.expectEqual(@as(u32, 0), r_ninf.id);
    try std.testing.expect(r_ninf.nonfinite);

    // NaN flags nonfinite while preserving finite winner
    const logits_nan = [_]u16{ 0x3fc0, 0x7fc0, 0x4000 };
    const r_nan = argmaxBf16(&logits_nan);
    try std.testing.expectEqual(@as(u32, 2), r_nan.id);
    try std.testing.expect(r_nan.nonfinite);

    // Canonical SHA-256 vectors match Python hashlib.sha256("1,2,3") and hashlib.sha256("32354,15550,10880")
    const d_empty = canonicalIdsSha256(&.{});
    try std.testing.expectEqualSlices(u8, &[_]u8{ 227, 176, 196, 66, 152, 252, 28, 20 }, d_empty[0..8]);
    const d_123 = canonicalIdsSha256(&[_]u32{ 1, 2, 3 });
    try std.testing.expectEqualSlices(u8, &[_]u8{ 138, 106, 225, 81, 34, 0, 18, 41 }, d_123[0..8]);
    const d_tp = canonicalIdsSha256(&[_]u32{ 32354, 15550, 10880 });
    try std.testing.expectEqualSlices(u8, &[_]u8{ 246, 145, 170, 78, 40, 45, 221, 168 }, d_tp[0..8]);
}
