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

/// Minimal safety margin (MiB) required above a model's declared resident expert set so the declared set
/// can win over the general 1,536 MiB clamp without risking Android LMK kills (5,300 MiB on a 12 GB phone
/// with ~6,310 MiB available left 1,010 MiB and was killed; 5,000 MiB left 1,310 MiB and survived).
pub const RESIDENT_MIN_MARGIN_MB: usize = 1024;
pub const RESIDENT_MIN_MARGIN_Q8_MB: usize = 2048;

pub const CacheDecisionReason = enum {
    safe_clamp_off,
    resident_fit,
    resident_no_fit_clamped,
    user_override,
    user_override_clamped,
    auto,
    meminfo_unavailable,

    pub fn name(self: CacheDecisionReason) []const u8 {
        return @tagName(self);
    }
};

pub const CacheDecision = struct {
    mb: usize,
    reason: CacheDecisionReason,
};

/// Exact MiB budget required by `ExpertCache.init` to hold all kept experts (`n_one + n_two`) of a
/// ternary pack simultaneously without eviction, or `null` when the pack is a streaming (two-plane heavy)
/// layout or exceeds the 2040 MiB per-SSBO Vulkan cap.
pub fn residentPackCacheMb(
    ts_stride: u32,
    ts_stride_one: u32,
    ts_stride_two: u32,
    ts_has_sidecars: bool,
    ts_has_bitcos: bool,
    total_bitcos_aligned: usize,
    n_one: u32,
    n_two: u32,
) ?usize {
    if (ts_stride == 0) return null;
    const total_kept: usize = @as(usize, n_one) + @as(usize, n_two);
    if (total_kept == 0) return null;
    const all_one_plane = (n_two == 0);
    const custom_strides = ts_has_sidecars or ts_has_bitcos;
    const aux_two = if (custom_strides)
        ts_stride_one > 0 and ts_stride_two > 0 and mostlyOnePlane(n_one, n_two)
    else
        mostlyOnePlane(n_one, n_two) and (ts_stride / 2) % 4096 == 0;
    if (!aux_two and !all_one_plane) return null;

    const w_stride: u32 = if (custom_strides)
        ts_stride_one
    else if (aux_two)
        ts_stride / 2
    else
        ts_stride;
    if (w_stride == 0) return null;
    const w_stride_p1: u32 = if (custom_strides)
        (if (aux_two) ts_stride_two else 0)
    else if (aux_two)
        ts_stride
    else
        0;

    const s_stride: usize = 256;
    const sc_extra: usize = if (ts_has_sidecars) 8 else 0;
    const meta_per_slot: usize = s_stride + 12 + sc_extra;
    const max_ssbo_bytes: usize = @as(usize, 2040) * 1024 * 1024;
    const mib: usize = 1024 * 1024;

    if (ts_has_bitcos) {
        if (n_one == 0 or total_bitcos_aligned == 0) return null;
        const w2_need: usize = if (n_two > 0) std.math.mul(usize, @as(usize, n_two), @as(usize, w_stride_p1)) catch return null else 0;
        if (w2_need > max_ssbo_bytes) return null;
        const cap_ssbo: usize = @min(max_ssbo_bytes, (@as(usize, 0x1fff_ffff) * 4) & ~@as(usize, 4095));
        if (total_bitcos_aligned > cap_ssbo * 3) return null;
        const meta_bytes: usize = std.math.mul(usize, total_kept, meta_per_slot) catch return null;
        // Include up to 2 * 4096 bytes for minimum empty-SSBO allocations when n_one < 3.
        const exact_bytes: usize = total_bitcos_aligned + 8192 + w2_need + meta_bytes;
        return @max(@as(usize, 256), (exact_bytes + mib - 1) / mib);
    }

    const max_per_ssbo: u32 = @intCast(max_ssbo_bytes / w_stride);
    const max_slots_p2: u32 = max_per_ssbo * 3;
    if (n_one > max_slots_p2) return null;
    const per_one: usize = @as(usize, w_stride) + meta_per_slot;

    if (aux_two) {
        if (w_stride_p1 == 0) return null;
        const max_aux: u32 = @intCast(max_ssbo_bytes / w_stride_p1);
        if (n_two > max_aux) return null;
        const per_two: usize = @as(usize, w_stride_p1) + meta_per_slot;
        const one_bytes: usize = std.math.mul(usize, @as(usize, n_one), per_one) catch return null;
        const two_bytes: usize = std.math.mul(usize, @as(usize, n_two), per_two) catch return null;
        const sum_bytes: usize = std.math.add(usize, one_bytes, two_bytes) catch return null;
        // splitMostlyOnePlane caps aux at total_bytes / 8 / per_two, so require >= 8 * two_bytes as well.
        const aux_floor: usize = std.math.mul(usize, two_bytes, 8) catch return null;
        const exact_bytes: usize = @max(sum_bytes, aux_floor);
        return @max(@as(usize, 256), (exact_bytes + mib - 1) / mib);
    }

    const exact_bytes: usize = std.math.mul(usize, @as(usize, n_one), per_one) catch return null;
    return @max(@as(usize, 256), (exact_bytes + mib - 1) / mib);
}

/// Pure open-time cache sizing decision shared between `vk_engine.zig` (`pickSafeCacheMb`) and host tests.
/// - When `safe_clamp` is false and an explicit `req_mb` (or declared `resident_mb`) is given, honors it unclamped.
/// - When a model declares a resident expert set (`resident_slots > 0` or `resident_mb > 0`, active only when
///   the user has not overridden the cache size) and available memory covers `target_mb + min_margin + hmx + extra`
///   within the device cap (and not on an 8 GB device), the declared resident set wins over the general clamp.
/// - Otherwise falls back to today's safe clamp (1,536 MiB base reserve for explicit requests, 1,500/1,600/2,500 for Auto).
pub fn decideCacheMb(
    req_mb: ?usize,
    safe_clamp: bool,
    q4_mode: bool,
    hmx_prefill: bool,
    extra_res: usize,
    total_mb: usize,
    avail_mb: usize,
    resident_slots: usize,
    resident_mb: usize,
) CacheDecision {
    const has_resident = (resident_slots > 0 or resident_mb > 0) and (resident_mb > 0 or req_mb != null);
    if (!safe_clamp) {
        if (req_mb) |v| return .{ .mb = v, .reason = .safe_clamp_off };
        if (has_resident and resident_mb > 0) {
            return .{ .mb = @max(@as(usize, 256), @min(resident_mb, 5500)), .reason = .safe_clamp_off };
        }
    }
    if (avail_mb == 0) {
        return .{
            .mb = if (req_mb) |v| @min(v, 2048) else 1280,
            .reason = .meminfo_unavailable,
        };
    }

    const is_8gb = total_mb > 0 and total_mb < 9500;
    const has_explicit = (req_mb != null) or has_resident;
    const cap: usize = if (has_explicit)
        (if (hmx_prefill and total_mb > 0 and total_mb < 13500) @as(usize, 3584) else 5458)
    else if (is_8gb)
        (if (q4_mode) @as(usize, 1280) else 512)
    else if (total_mb >= 13500)
        5458
    else if (hmx_prefill)
        3584
    else if (q4_mode)
        5458
    else
        2560;
    // The NPU's ~860 MB of ION weights are there whenever HMX prefill is on, whatever the phone's size.
    const hmx_res: usize = if (hmx_prefill) 900 else 0;
    const base_res: usize = if (req_mb != null)
        1536
    else if (is_8gb)
        (if (q4_mode) @as(usize, 1600) else 2500)
    else
        (if (q4_mode) @as(usize, 1500) else 2500);
    const reserve: usize = base_res + hmx_res + extra_res;
    const floor_mb: usize = if (req_mb != null) 256 else if (is_8gb) 384 else 512;
    const safe_max: usize = if (avail_mb <= reserve + floor_mb) floor_mb else @min(cap, avail_mb - reserve);

    if (has_resident) {
        const target_raw: usize = if (resident_mb > 0) resident_mb else (req_mb orelse 0);
        if (target_raw > 0) {
            const target_mb: usize = @max(@as(usize, 256), target_raw);
            const min_margin: usize = (if (q4_mode) RESIDENT_MIN_MARGIN_MB else RESIDENT_MIN_MARGIN_Q8_MB) + hmx_res + extra_res;
            if (!is_8gb and target_mb <= cap and avail_mb >= min_margin and avail_mb - min_margin >= target_mb) {
                return .{ .mb = target_mb, .reason = .resident_fit };
            }
            const fallback_req = req_mb orelse target_mb;
            return .{
                .mb = @max(floor_mb, @min(fallback_req, safe_max)),
                .reason = .resident_no_fit_clamped,
            };
        }
    }

    if (req_mb) |v| {
        const granted = @max(floor_mb, @min(v, safe_max));
        return .{
            .mb = granted,
            .reason = if (granted < v) .user_override_clamped else .user_override,
        };
    }
    return .{ .mb = safe_max, .reason = .auto };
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
    app_load_sig: ?[]const u8 = null,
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

    if (nonEmpty(in.app_load_sig)) |asig| {
        h.update(&[_]u8{0xfc});
        h.update(asig);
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

    // Empty app_load_sig equals unset; non-empty app_load_sig triggers reload cleanly
    try std.testing.expectEqual(base, computeLoadSig(.{ .app_load_sig = "" }));
    const a1 = computeLoadSig(.{ .app_load_sig = "deadbeef01234567" });
    const a2 = computeLoadSig(.{ .app_load_sig = "cafebabe89abcdef" });
    try std.testing.expect(a1 != base and a2 != base and a1 != a2);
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

test "residentPackCacheMb matches exact full-residency budgets for Sinkguard, One-Plane, BITCOS, and streaming packs" {
    const mb: usize = 1024 * 1024;
    // Sinkguard champion: 6,998 1p+sidecar (737,280 B) + 53 2p (1,376,256 B) = 7,051 kept experts.
    const sg_mb = residentPackCacheMb(1_474_560, 737_280, 1_376_256, true, false, 0, 6998, 53).?;
    try std.testing.expectEqual(@as(usize, 4992), sg_mb);
    // Verify sg_mb actually yields all 7,051 slots via splitMostlyOnePlane.
    const sg_split = splitMostlyOnePlane(sg_mb * mb, 737_280 + 256 + 12 + 8, 1_376_256 + 256 + 12 + 8, 6998, 53);
    try std.testing.expectEqual(@as(u32, 6998), sg_split.main);
    try std.testing.expectEqual(@as(u32, 53), sg_split.aux);
    // Verify the old 4,774 MB phone clamp gave 6,741 slots (310 short of 7,051).
    const old_split = splitMostlyOnePlane(4774 * mb, 737_280 + 256 + 12 + 8, 1_376_256 + 256 + 12 + 8, 6998, 53);
    try std.testing.expectEqual(@as(u32, 6741), old_split.main + old_split.aux);

    // One-Plane: 7,450 1p (688,128 B) + 53 2p (1,376,256 B) = 7,503 kept experts.
    const op_mb = residentPackCacheMb(1_376_256, 688_128, 1_376_256, false, false, 0, 7450, 53).?;
    try std.testing.expectEqual(@as(usize, 4961), op_mb);
    const op_split = splitMostlyOnePlane(op_mb * mb, 688_128 + 256 + 12, 1_376_256 + 256 + 12, 7450, 53);
    try std.testing.expectEqual(@as(u32, 7450), op_split.main);
    try std.testing.expectEqual(@as(u32, 53), op_split.aux);

    // BITCOS variable-length 1p pool + 2p sinks.
    const bc_mb = residentPackCacheMb(1_376_256, 688_128, 1_376_256, false, true, 4000 * mb, 6998, 53).?;
    try std.testing.expect(bc_mb >= 4070 and bc_mb <= 4080);

    // Twinplane streaming pack (mostly 2p) has no resident-pool budget (returns null).
    try std.testing.expectEqual(@as(?usize, null), residentPackCacheMb(1_376_256, 688_128, 1_376_256, false, false, 0, 2099, 8397));
}

test "decideCacheMb lets declared resident set win when memory allows and falls back safely otherwise" {
    // 1. Phone scenario (12 GB S26, MemTotal=11085, MemAvailable=6310):
    //    Sinkguard declared resident set (7051 slots, 4992 MB exact) fits with 1318 MB headroom >= 1024 MB margin.
    const sg_fit = decideCacheMb(5000, true, true, false, 0, 11085, 6310, 7051, 4992);
    try std.testing.expectEqual(@as(usize, 4992), sg_fit.mb);
    try std.testing.expectEqual(CacheDecisionReason.resident_fit, sg_fit.reason);

    // Exact boundary: avail == target + 1024 fits; avail == target + 1023 falls back to today's clamp.
    const edge_fit = decideCacheMb(5000, true, true, false, 0, 11085, 4992 + 1024, 7051, 4992);
    try std.testing.expectEqual(@as(usize, 4992), edge_fit.mb);
    try std.testing.expectEqual(CacheDecisionReason.resident_fit, edge_fit.reason);
    const edge_miss = decideCacheMb(5000, true, true, false, 0, 11085, 4992 + 1023, 7051, 4992);
    try std.testing.expectEqual(@as(usize, 4992 + 1023 - 1536), edge_miss.mb);
    try std.testing.expectEqual(CacheDecisionReason.resident_no_fit_clamped, edge_miss.reason);

    // 2. Doesn't fit under memory pressure (12 GB phone, avail=5700) -> today's clamp (5700 - 1536 = 4164).
    const low_mem = decideCacheMb(5000, true, true, false, 0, 11085, 5700, 7051, 4992);
    try std.testing.expectEqual(@as(usize, 4164), low_mem.mb);
    try std.testing.expectEqual(CacheDecisionReason.resident_no_fit_clamped, low_mem.reason);

    // Doesn't fit on 8 GB phone (total < 9500) even if avail looks high.
    const phone_8gb = decideCacheMb(5000, true, true, false, 0, 7600, 6500, 7051, 4992);
    try std.testing.expectEqual(@as(usize, 4964), phone_8gb.mb);
    try std.testing.expectEqual(CacheDecisionReason.resident_no_fit_clamped, phone_8gb.reason);

    // Doesn't fit on 12 GB phone with 32K context reserve (extra_res=616): 4992 + 1024 + 616 = 6632 > 6310.
    const ctx_32k_12gb = decideCacheMb(5000, true, true, false, 616, 11085, 6310, 7051, 4992);
    try std.testing.expectEqual(@as(usize, 6310 - 1536 - 616), ctx_32k_12gb.mb);
    try std.testing.expectEqual(CacheDecisionReason.resident_no_fit_clamped, ctx_32k_12gb.reason);

    // Fits on 16 GB phone even with 32K context reserve (avail=9500 >= 6632).
    const ctx_32k_16gb = decideCacheMb(5000, true, true, false, 616, 15500, 9500, 7051, 4992);
    try std.testing.expectEqual(@as(usize, 4992), ctx_32k_16gb.mb);
    try std.testing.expectEqual(CacheDecisionReason.resident_fit, ctx_32k_16gb.reason);

    // Never bypasses 12 GB HMX cap (3584 MB).
    const hmx_12gb = decideCacheMb(5000, true, true, true, 0, 11085, 9000, 7051, 4992);
    try std.testing.expectEqual(@as(usize, 3584), hmx_12gb.mb);
    try std.testing.expectEqual(CacheDecisionReason.resident_no_fit_clamped, hmx_12gb.reason);

    // 5,300 MB request at 6,310 MB avail (known LMK kill threshold on 12 GB phone) is rejected!
    const lmk_5300 = decideCacheMb(5300, true, true, false, 0, 11085, 6310, 7503, 5300);
    try std.testing.expectEqual(@as(usize, 4774), lmk_5300.mb);
    try std.testing.expectEqual(CacheDecisionReason.resident_no_fit_clamped, lmk_5300.reason);

    // 3. User manual override (resident_slots=0, resident_mb=0):
    //    Fits below safe_max -> honored as user_override; exceeds safe_max -> clamped as user_override_clamped.
    const u_ok = decideCacheMb(3072, true, true, false, 0, 11085, 6310, 0, 0);
    try std.testing.expectEqual(@as(usize, 3072), u_ok.mb);
    try std.testing.expectEqual(CacheDecisionReason.user_override, u_ok.reason);

    const u_clamp = decideCacheMb(5458, true, true, false, 0, 11085, 6310, 0, 0);
    try std.testing.expectEqual(@as(usize, 4774), u_clamp.mb);
    try std.testing.expectEqual(CacheDecisionReason.user_override_clamped, u_clamp.reason);

    // 4. Auto (Twinplane or user explicitly chose Auto -> req_mb=null, resident=0):
    const auto_12gb = decideCacheMb(null, true, true, false, 0, 11085, 6310, 0, 0);
    try std.testing.expectEqual(@as(usize, 4810), auto_12gb.mb);
    try std.testing.expectEqual(CacheDecisionReason.auto, auto_12gb.reason);

    // 5. safe_clamp=false (CLI or Advanced override):
    const unclamped = decideCacheMb(5000, false, true, false, 0, 11085, 3000, 0, 0);
    try std.testing.expectEqual(@as(usize, 5000), unclamped.mb);
    try std.testing.expectEqual(CacheDecisionReason.safe_clamp_off, unclamped.reason);

    // 6. /proc/meminfo unavailable (avail=0):
    const no_mem = decideCacheMb(5000, true, true, false, 0, 0, 0, 7051, 4992);
    try std.testing.expectEqual(@as(usize, 2048), no_mem.mb);
    try std.testing.expectEqual(CacheDecisionReason.meminfo_unavailable, no_mem.reason);
}
