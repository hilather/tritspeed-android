// Compact `TFCORR01` v1 runtime loader and exact FP32 CPU reference for per-expert FP16 low-rank
// sink-expert corrections (Item 9: drop the 53 massive-activation sink experts from 2 ternary
// planes to 1 plane while restoring accuracy via `(x * A_f16) * B_f16`).
//
// CRITICAL MATH INVARIANT (Pre-SiLU Gate/Up Correction):
//   In tritspeed-android's ternary MoE kernels (`moe_ptq_gate_up_m2.comp`), `tf_silu(gate) * up`
//   is fused inline. Adding low-rank corrections AFTER SiLU would be mathematically wrong:
//     silu(g) * u + corr != silu(g + corr_g) * (u + corr_u).
//   Therefore:
//     - Gate & Up corrections MUST be added to the linear pre-activations BEFORE `silu(g) * u`:
//         g = W_gate_1p * x_rot + B_g * (A_g * x_rot)
//         u = W_up_1p   * x_rot + B_u * (A_u * x_rot)
//         h = silu(g) * u
//     - Down correction is added AFTER the ternary down matmul (on rotated `h_rot`) in FP32
//       before BF16 store:
//         y = W_down_1p * h_rot + B_d * (A_d * h_rot)
//
// Binary layout (`TFCORR01` v1, little-endian, matching `sink_expert_repair.py:export_tfcorr01`):
//   Header (40 bytes):
//     magic[8]   = "TFCORR01"
//     version    = 1 (u32)
//     n_layers   = u32
//     n_experts  = u32
//     d_model    = u32
//     d_ff       = u32
//     rank       = u32 (1..16)
//     n_corr     = u32 (number of flagged sink experts, e.g. 53)
//     flags      = u32 (bit 0: 1 = rotated basis)
//   Lookup table (`align4(n_layers * n_experts * 2)` bytes):
//     corr_slot[layer * n_experts + eid] : i16 (`-1` = no correction, else `0..n_corr-1`)
//   FP16 factor arrays (IEEE-754 f16 bits, each padded to 4-byte boundary):
//     gate_a : u16 [n_corr, rank, d_model]
//     gate_b : u16 [n_corr, d_ff, rank]
//     up_a   : u16 [n_corr, rank, d_model]
//     up_b   : u16 [n_corr, d_ff, rank]
//     down_a : u16 [n_corr, rank, d_ff]
//     down_b : u16 [n_corr, d_model, rank]

const std = @import("std");

pub const MAGIC = "TFCORR01";
pub const VERSION: u32 = 1;
pub const HEADER_BYTES: usize = 40;
pub const MAX_RANK: u32 = 16;
pub const FLAG_ROTATED: u32 = 1 << 0;

pub const Header = struct {
    n_layers: u32,
    n_experts: u32,
    d_model: u32,
    d_ff: u32,
    rank: u32,
    n_corr: u32,
    flags: u32,

    pub fn isRotated(self: Header) bool {
        return (self.flags & FLAG_ROTATED) != 0;
    }
};

pub const ExpertCorrPack = struct {
    hdr: Header,
    corr_slot: []i16, // [n_layers * n_experts], -1 if unflagged
    layer_has_corr: []bool, // [n_layers], fast O(1) layer skip
    gate_a: []u16, // [n_corr * rank * d_model]
    gate_b: []u16, // [n_corr * d_ff * rank]
    up_a: []u16, // [n_corr * rank * d_model]
    up_b: []u16, // [n_corr * d_ff * rank]
    down_a: []u16, // [n_corr * rank * d_ff]
    down_b: []u16, // [n_corr * d_model * rank]

    pub fn deinit(self: *ExpertCorrPack, a: std.mem.Allocator) void {
        a.free(self.corr_slot);
        a.free(self.layer_has_corr);
        if (self.gate_a.len > 0) a.free(self.gate_a);
        if (self.gate_b.len > 0) a.free(self.gate_b);
        if (self.up_a.len > 0) a.free(self.up_a);
        if (self.up_b.len > 0) a.free(self.up_b);
        if (self.down_a.len > 0) a.free(self.down_a);
        if (self.down_b.len > 0) a.free(self.down_b);
    }

    pub inline fn hasAnyInLayer(self: *const ExpertCorrPack, layer_idx: usize) bool {
        if (layer_idx >= self.layer_has_corr.len) return false;
        return self.layer_has_corr[layer_idx];
    }

    pub inline fn slotFor(self: *const ExpertCorrPack, layer_idx: usize, eid: usize) i16 {
        if (layer_idx >= self.hdr.n_layers or eid >= self.hdr.n_experts) return -1;
        return self.corr_slot[layer_idx * @as(usize, self.hdr.n_experts) + eid];
    }

    pub fn hasAnyActive(self: *const ExpertCorrPack, layer_idx: usize, picks0: []const u32, picks1: []const u32) bool {
        if (!self.hasAnyInLayer(layer_idx)) return false;
        for (picks0) |e| {
            if (self.slotFor(layer_idx, e) >= 0) return true;
        }
        for (picks1) |e| {
            if (self.slotFor(layer_idx, e) >= 0) return true;
        }
        return false;
    }

    pub fn gateASlice(self: *const ExpertCorrPack, slot: usize) []const u16 {
        const stride = @as(usize, self.hdr.rank) * @as(usize, self.hdr.d_model);
        return self.gate_a[slot * stride ..][0..stride];
    }
    pub fn gateBSlice(self: *const ExpertCorrPack, slot: usize) []const u16 {
        const stride = @as(usize, self.hdr.d_ff) * @as(usize, self.hdr.rank);
        return self.gate_b[slot * stride ..][0..stride];
    }
    pub fn upASlice(self: *const ExpertCorrPack, slot: usize) []const u16 {
        const stride = @as(usize, self.hdr.rank) * @as(usize, self.hdr.d_model);
        return self.up_a[slot * stride ..][0..stride];
    }
    pub fn upBSlice(self: *const ExpertCorrPack, slot: usize) []const u16 {
        const stride = @as(usize, self.hdr.d_ff) * @as(usize, self.hdr.rank);
        return self.up_b[slot * stride ..][0..stride];
    }
    pub fn downASlice(self: *const ExpertCorrPack, slot: usize) []const u16 {
        const stride = @as(usize, self.hdr.rank) * @as(usize, self.hdr.d_ff);
        return self.down_a[slot * stride ..][0..stride];
    }
    pub fn downBSlice(self: *const ExpertCorrPack, slot: usize) []const u16 {
        const stride = @as(usize, self.hdr.d_model) * @as(usize, self.hdr.rank);
        return self.down_b[slot * stride ..][0..stride];
    }
};

inline fn align4(n: usize) usize {
    return (n + 3) & ~@as(usize, 3);
}

fn readU32Le(bytes: []const u8, pos: *usize) !u32 {
    if (pos.* + 4 > bytes.len) return error.UnexpectedEof;
    const v = std.mem.readInt(u32, bytes[pos.*..][0..4], .little);
    pos.* += 4;
    return v;
}

pub fn parseHeader(bytes: []const u8) !Header {
    if (bytes.len < HEADER_BYTES) return error.InvalidHeader;
    if (!std.mem.eql(u8, bytes[0..8], MAGIC)) return error.InvalidMagic;
    var pos: usize = 8;
    const ver = try readU32Le(bytes, &pos);
    if (ver != VERSION) return error.UnsupportedVersion;
    const n_layers = try readU32Le(bytes, &pos);
    const n_experts = try readU32Le(bytes, &pos);
    const d_model = try readU32Le(bytes, &pos);
    const d_ff = try readU32Le(bytes, &pos);
    const rank = try readU32Le(bytes, &pos);
    const n_corr = try readU32Le(bytes, &pos);
    const flags = try readU32Le(bytes, &pos);

    if (n_layers == 0 or n_experts == 0 or d_model == 0 or d_ff == 0) return error.InvalidDimensions;
    if (rank == 0 or rank > MAX_RANK) return error.InvalidRank;
    if (n_corr > @as(u64, n_layers) * @as(u64, n_experts)) return error.InvalidCorrCount;
    if ((flags & ~FLAG_ROTATED) != 0) return error.UnsupportedFlags;

    return .{
        .n_layers = n_layers,
        .n_experts = n_experts,
        .d_model = d_model,
        .d_ff = d_ff,
        .rank = rank,
        .n_corr = n_corr,
        .flags = flags,
    };
}

fn readU16ArrayAligned(a: std.mem.Allocator, bytes: []const u8, pos: *usize, count: usize) ![]u16 {
    const raw_bytes = count * 2;
    const padded = align4(raw_bytes);
    if (pos.* + padded > bytes.len) return error.UnexpectedEof;
    const out = try a.alloc(u16, count);
    errdefer a.free(out);
    for (0..count) |i| {
        out[i] = std.mem.readInt(u16, bytes[pos.* + i * 2 ..][0..2], .little);
    }
    pos.* += padded;
    return out;
}

pub fn parseBytes(a: std.mem.Allocator, bytes: []const u8) !ExpertCorrPack {
    const hdr = try parseHeader(bytes);
    const total_exp: usize = @as(usize, hdr.n_layers) * @as(usize, hdr.n_experts);
    const map_raw = total_exp * 2;
    const map_padded = align4(map_raw);

    var pos: usize = HEADER_BYTES;
    if (pos + map_padded > bytes.len) return error.UnexpectedEof;

    const corr_slot = try a.alloc(i16, total_exp);
    errdefer a.free(corr_slot);
    const layer_has_corr = try a.alloc(bool, hdr.n_layers);
    errdefer a.free(layer_has_corr);
    @memset(layer_has_corr, false);

    for (0..hdr.n_layers) |li| {
        for (0..hdr.n_experts) |ei| {
            const idx = li * @as(usize, hdr.n_experts) + ei;
            const slot = std.mem.readInt(i16, bytes[pos + idx * 2 ..][0..2], .little);
            if (slot < -1 or (slot >= 0 and @as(u32, @intCast(slot)) >= hdr.n_corr)) {
                return error.InvalidCorrSlot;
            }
            corr_slot[idx] = slot;
            if (slot >= 0) layer_has_corr[li] = true;
        }
    }
    pos += map_padded;

    const nc: usize = hdr.n_corr;
    const r: usize = hdr.rank;
    const d: usize = hdr.d_model;
    const ff: usize = hdr.d_ff;

    const gate_a = try readU16ArrayAligned(a, bytes, &pos, nc * r * d);
    errdefer a.free(gate_a);
    const gate_b = try readU16ArrayAligned(a, bytes, &pos, nc * ff * r);
    errdefer a.free(gate_b);
    const up_a = try readU16ArrayAligned(a, bytes, &pos, nc * r * d);
    errdefer a.free(up_a);
    const up_b = try readU16ArrayAligned(a, bytes, &pos, nc * ff * r);
    errdefer a.free(up_b);
    const down_a = try readU16ArrayAligned(a, bytes, &pos, nc * r * ff);
    errdefer a.free(down_a);
    const down_b = try readU16ArrayAligned(a, bytes, &pos, nc * d * r);
    errdefer a.free(down_b);

    if (pos != bytes.len) return error.TrailingBytes;

    return .{
        .hdr = hdr,
        .corr_slot = corr_slot,
        .layer_has_corr = layer_has_corr,
        .gate_a = gate_a,
        .gate_b = gate_b,
        .up_a = up_a,
        .up_b = up_b,
        .down_a = down_a,
        .down_b = down_b,
    };
}

pub fn loadFile(a: std.mem.Allocator, path: []const u8) !ExpertCorrPack {
    const path_z = try std.fmt.allocPrintSentinel(a, "{s}", .{path}, 0);
    defer a.free(path_z);
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.OpenFailed;
    defer _ = std.c.close(fd);

    const end_off = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end_off <= 0 or end_off > (256 << 20)) return error.InvalidFileSize;
    _ = std.c.lseek(fd, 0, std.c.SEEK.SET);

    const n_bytes: usize = @intCast(end_off);
    const buf = try a.alloc(u8, n_bytes);
    defer a.free(buf);

    var off: usize = 0;
    while (off < n_bytes) {
        const got = std.c.read(fd, buf.ptr + off, n_bytes - off);
        if (got <= 0) return error.ReadFailed;
        off += @intCast(got);
    }
    return try parseBytes(a, buf);
}

// ---------------------------------------------------------------------------
// Exact FP32 CPU Reference (matches Vulkan shaders `moe_corr_proj.comp`,
// `moe_ptq_gate_up_m2_corr.comp`, and `moe_corr_down_add.comp`)
// ---------------------------------------------------------------------------
pub inline fn f16ToF32(bits: u16) f32 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

pub inline fn f32ToF16(x: f32) u16 {
    return @bitCast(@as(f16, @floatCast(x)));
}

pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub inline fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x40);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

/// Exact match to `common.glsl:tf_silu`.
pub inline fn siluF32(x: f32) f32 {
    const e = @exp(-@abs(x));
    return (if (x < 0.0) x * e else x) / (1.0 + e);
}

/// Step 1: `z[r] = sum_{k=0..in_dim-1} x[k] * f16(A[r, k])` in FP32.
pub fn projZ(
    x: []const f32,
    a_f16: []const u16,
    rank: usize,
    in_dim: usize,
    z_out: []f32,
) void {
    std.debug.assert(x.len >= in_dim);
    std.debug.assert(a_f16.len >= rank * in_dim);
    std.debug.assert(z_out.len >= rank);
    for (0..rank) |r| {
        const a_row = a_f16[r * in_dim ..][0..in_dim];
        var acc: f32 = 0.0;
        for (0..in_dim) |k| {
            acc = @mulAdd(f32, x[k], f16ToF32(a_row[k]), acc);
        }
        z_out[r] = acc;
    }
}

/// Step 2: `y[o] += sum_{r=0..rank-1} z[r] * f16(B[o, r])` in FP32.
pub fn addLowRank(
    y: []f32,
    z: []const f32,
    b_f16: []const u16,
    out_dim: usize,
    rank: usize,
) void {
    std.debug.assert(y.len >= out_dim);
    std.debug.assert(z.len >= rank);
    std.debug.assert(b_f16.len >= out_dim * rank);
    for (0..out_dim) |o| {
        const b_row = b_f16[o * rank ..][0..rank];
        var acc: f32 = y[o];
        for (0..rank) |r| {
            acc = @mulAdd(f32, z[r], f16ToF32(b_row[r]), acc);
        }
        y[o] = acc;
    }
}

/// Exact CPU reference for pre-SiLU gate/up + fused SiLU:
///   For flagged sink (`slot >= 0`):
///     g[o] = gate_1p[o] + ((x_rot * A_g^T) * B_g^T)[o]
///     u[o] = up_1p[o]   + ((x_rot * A_u^T) * B_u^T)[o]
///     h_out[o] = silu(g[o]) * u[o]
///   For unflagged expert (`slot < 0`):
///     h_out[o] = silu(gate_1p[o]) * up_1p[o]  (bit-exact unchanged!)
pub fn applyGateUpPreSiluRef(
    pack: ?*const ExpertCorrPack,
    layer_idx: usize,
    eid: usize,
    x_rot: []const f32,
    gate_1p: []const f32,
    up_1p: []const f32,
    h_out: []f32,
) void {
    const d_ff = h_out.len;
    std.debug.assert(gate_1p.len == d_ff and up_1p.len == d_ff);
    if (pack) |pk| {
        const slot_i = pk.slotFor(layer_idx, eid);
        if (slot_i >= 0) {
            const slot: usize = @intCast(slot_i);
            const r: usize = pk.hdr.rank;
            const d_model: usize = pk.hdr.d_model;
            var zg: [MAX_RANK]f32 = @splat(0.0);
            var zu: [MAX_RANK]f32 = @splat(0.0);
            projZ(x_rot, pk.gateASlice(slot), r, d_model, zg[0..r]);
            projZ(x_rot, pk.upASlice(slot), r, d_model, zu[0..r]);
            const bg = pk.gateBSlice(slot);
            const bu = pk.upBSlice(slot);
            for (0..d_ff) |o| {
                var g = gate_1p[o];
                var u = up_1p[o];
                const off = o * r;
                for (0..r) |k| {
                    g = @mulAdd(f32, zg[k], f16ToF32(bg[off + k]), g);
                    u = @mulAdd(f32, zu[k], f16ToF32(bu[off + k]), u);
                }
                h_out[o] = siluF32(g) * u;
            }
            return;
        }
    }
    for (0..d_ff) |o| {
        h_out[o] = siluF32(gate_1p[o]) * up_1p[o];
    }
}

/// Exact CPU reference for post-down low-rank correction in FP32 (before BF16 store):
///   For flagged sink (`slot >= 0`):
///     y_out[o] = y_1p[o] + ((h_rot * A_d^T) * B_d^T)[o]
///   For unflagged expert (`slot < 0`):
///     y_out[o] = y_1p[o]  (bit-exact unchanged!)
pub fn applyDownPostRef(
    pack: ?*const ExpertCorrPack,
    layer_idx: usize,
    eid: usize,
    h_rot: []const f32,
    y_1p: []const f32,
    y_out: []f32,
) void {
    const d_model = y_out.len;
    std.debug.assert(y_1p.len == d_model);
    @memcpy(y_out, y_1p);
    if (pack) |pk| {
        const slot_i = pk.slotFor(layer_idx, eid);
        if (slot_i >= 0) {
            const slot: usize = @intCast(slot_i);
            const r: usize = pk.hdr.rank;
            const d_ff: usize = pk.hdr.d_ff;
            var zd: [MAX_RANK]f32 = @splat(0.0);
            projZ(h_rot, pk.downASlice(slot), r, d_ff, zd[0..r]);
            addLowRank(y_out, zd[0..r], pk.downBSlice(slot), d_model, r);
        }
    }
}

/// Exact BF16 in-place reference matching `moe_corr_down_add.comp`.
pub fn applyDownPostBf16InPlaceRef(
    pack: ?*const ExpertCorrPack,
    layer_idx: usize,
    eid: usize,
    h_rot: []const f32,
    ys_bf16: []u16,
) void {
    if (pack) |pk| {
        const slot_i = pk.slotFor(layer_idx, eid);
        if (slot_i >= 0) {
            const slot: usize = @intCast(slot_i);
            const r: usize = pk.hdr.rank;
            const d_ff: usize = pk.hdr.d_ff;
            const d_model: usize = ys_bf16.len;
            var zd: [MAX_RANK]f32 = @splat(0.0);
            projZ(h_rot, pk.downASlice(slot), r, d_ff, zd[0..r]);
            const bd = pk.downBSlice(slot);
            for (0..d_model) |o| {
                var acc = bf16ToF32(ys_bf16[o]);
                const off = o * r;
                for (0..r) |k| {
                    acc = @mulAdd(f32, zd[k], f16ToF32(bd[off + k]), acc);
                }
                ys_bf16[o] = f32ToBf16(acc);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Test Helpers & Unit Tests
// ---------------------------------------------------------------------------
fn appendU32Le(list: *std.ArrayList(u8), a: std.mem.Allocator, v: u32) !void {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    try list.appendSlice(a, &b);
}

fn appendU16SliceAligned(list: *std.ArrayList(u8), a: std.mem.Allocator, vals: []const u16) !void {
    for (vals) |v| {
        var b: [2]u8 = undefined;
        std.mem.writeInt(u16, &b, v, .little);
        try list.appendSlice(a, &b);
    }
    const rem = (vals.len * 2) % 4;
    if (rem != 0) {
        try list.appendNTimes(a, 0, 4 - rem);
    }
}

fn buildTestPackBytes(
    a: std.mem.Allocator,
    n_layers: u32,
    n_experts: u32,
    d_model: u32,
    d_ff: u32,
    rank: u32,
    sink_layer: u32,
    sink_eid: u32,
    ga: []const u16,
    gb: []const u16,
    ua: []const u16,
    ub: []const u16,
    da: []const u16,
    db: []const u16,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, MAGIC);
    try appendU32Le(&out, a, VERSION);
    try appendU32Le(&out, a, n_layers);
    try appendU32Le(&out, a, n_experts);
    try appendU32Le(&out, a, d_model);
    try appendU32Le(&out, a, d_ff);
    try appendU32Le(&out, a, rank);
    try appendU32Le(&out, a, 1); // n_corr = 1
    try appendU32Le(&out, a, FLAG_ROTATED);

    const total_exp = @as(usize, n_layers) * @as(usize, n_experts);
    const map_u16 = try a.alloc(u16, total_exp);
    defer a.free(map_u16);
    @memset(map_u16, @bitCast(@as(i16, -1)));
    map_u16[@as(usize, sink_layer) * @as(usize, n_experts) + @as(usize, sink_eid)] = 0;
    try appendU16SliceAligned(&out, a, map_u16);

    try appendU16SliceAligned(&out, a, ga);
    try appendU16SliceAligned(&out, a, gb);
    try appendU16SliceAligned(&out, a, ua);
    try appendU16SliceAligned(&out, a, ub);
    try appendU16SliceAligned(&out, a, da);
    try appendU16SliceAligned(&out, a, db);
    return try out.toOwnedSlice(a);
}

test "TFCORR01 header and payload parse round-trip + error validation" {
    const a = std.testing.allocator;
    const d_model: u32 = 8;
    const d_ff: u32 = 6;
    const rank: u32 = 4;

    var ga: [rank * d_model]u16 = undefined;
    var gb: [d_ff * rank]u16 = undefined;
    var ua: [rank * d_model]u16 = undefined;
    var ub: [d_ff * rank]u16 = undefined;
    var da: [rank * d_ff]u16 = undefined;
    var db: [d_model * rank]u16 = undefined;
    for (&ga, 0..) |*v, i| v.* = f32ToF16(@as(f32, @floatFromInt(i + 1)) * 0.05);
    for (&gb, 0..) |*v, i| v.* = f32ToF16(@as(f32, @floatFromInt(i + 1)) * -0.03);
    for (&ua, 0..) |*v, i| v.* = f32ToF16(@as(f32, @floatFromInt(i + 1)) * 0.02);
    for (&ub, 0..) |*v, i| v.* = f32ToF16(@as(f32, @floatFromInt(i + 1)) * 0.04);
    for (&da, 0..) |*v, i| v.* = f32ToF16(@as(f32, @floatFromInt(i + 1)) * -0.02);
    for (&db, 0..) |*v, i| v.* = f32ToF16(@as(f32, @floatFromInt(i + 1)) * 0.06);

    const raw = try buildTestPackBytes(a, 3, 5, d_model, d_ff, rank, 2, 3, &ga, &gb, &ua, &ub, &da, &db);
    defer a.free(raw);

    var pk = try parseBytes(a, raw);
    defer pk.deinit(a);

    try std.testing.expectEqual(@as(u32, 3), pk.hdr.n_layers);
    try std.testing.expectEqual(@as(u32, 5), pk.hdr.n_experts);
    try std.testing.expectEqual(@as(u32, rank), pk.hdr.rank);
    try std.testing.expectEqual(@as(u32, 1), pk.hdr.n_corr);
    try std.testing.expect(pk.hdr.isRotated());
    try std.testing.expect(!pk.hasAnyInLayer(0));
    try std.testing.expect(!pk.hasAnyInLayer(1));
    try std.testing.expect(pk.hasAnyInLayer(2));
    try std.testing.expectEqual(@as(i16, -1), pk.slotFor(0, 0));
    try std.testing.expectEqual(@as(i16, 0), pk.slotFor(2, 3));
    try std.testing.expectEqualSlices(u16, &ga, pk.gateASlice(0));
    try std.testing.expectEqualSlices(u16, &db, pk.downBSlice(0));

    // Reject bad magic, truncated buffer, and trailing bytes
    var bad = try a.dupe(u8, raw);
    defer a.free(bad);
    bad[0] = 'X';
    try std.testing.expectError(error.InvalidMagic, parseBytes(a, bad));
    try std.testing.expectError(error.UnexpectedEof, parseBytes(a, raw[0 .. raw.len - 4]));
    var extra = try a.alloc(u8, raw.len + 4);
    defer a.free(extra);
    @memcpy(extra[0..raw.len], raw);
    @memset(extra[raw.len..], 0);
    try std.testing.expectError(error.TrailingBytes, parseBytes(a, extra));
}

test "pre-SiLU gate/up exactness vs post-SiLU bug + off-path bit-exact zero overhead" {
    const a = std.testing.allocator;
    const d_model: u32 = 8;
    const d_ff: u32 = 8;
    const rank: u32 = 4;

    var ga: [rank * d_model]u16 = undefined;
    var gb: [d_ff * rank]u16 = undefined;
    var ua: [rank * d_model]u16 = undefined;
    var ub: [d_ff * rank]u16 = undefined;
    var da: [rank * d_ff]u16 = undefined;
    var db: [d_model * rank]u16 = undefined;

    for (0..ga.len) |i| ga[i] = f32ToF16(if (i % 2 == 0) 0.55 else 0.25);
    for (0..gb.len) |i| gb[i] = f32ToF16(if (i % 3 == 0) 0.65 else 0.30);
    for (0..ua.len) |i| ua[i] = f32ToF16(if (i % 2 == 0) -0.45 else 0.50);
    for (0..ub.len) |i| ub[i] = f32ToF16(if (i % 3 == 0) 0.60 else -0.25);
    for (0..da.len) |i| da[i] = f32ToF16(0.10);
    for (0..db.len) |i| db[i] = f32ToF16(0.10);

    const raw = try buildTestPackBytes(a, 2, 4, d_model, d_ff, rank, 1, 2, &ga, &gb, &ua, &ub, &da, &db);
    defer a.free(raw);
    var pk = try parseBytes(a, raw);
    defer pk.deinit(a);

    const x_rot = [_]f32{ 1.2, -0.7, 0.5, 2.0, -1.1, 0.8, 0.3, -0.9 };
    const gate_1p = [_]f32{ -0.4, 0.9, -1.2, 0.5, 1.5, -0.8, 0.2, -0.1 };
    const up_1p = [_]f32{ 1.1, -0.6, 0.8, 1.4, -0.9, 0.7, -1.3, 0.4 };

    // 1. Flagged sink expert (layer 1, eid 2): compare against explicit dense R_hat = B_f16 * A_f16
    var h_got: [d_ff]f32 = undefined;
    applyGateUpPreSiluRef(&pk, 1, 2, &x_rot, &gate_1p, &up_1p, &h_got);

    var max_err_pre: f32 = 0.0;
    var max_err_post_bug: f32 = 0.0;
    for (0..d_ff) |o| {
        var dg: f32 = 0.0;
        var du: f32 = 0.0;
        for (0..d_model) |k| {
            var rg: f32 = 0.0;
            var ru: f32 = 0.0;
            for (0..rank) |r| {
                rg += f16ToF32(gb[o * rank + r]) * f16ToF32(ga[r * d_model + k]);
                ru += f16ToF32(ub[o * rank + r]) * f16ToF32(ua[r * d_model + k]);
            }
            dg += rg * x_rot[k];
            du += ru * x_rot[k];
        }
        const h_exact = siluF32(gate_1p[o] + dg) * (up_1p[o] + du);
        const h_wrong_post = siluF32(gate_1p[o]) * up_1p[o] + siluF32(dg) * du;
        max_err_pre = @max(max_err_pre, @abs(h_got[o] - h_exact));
        max_err_post_bug = @max(max_err_post_bug, @abs(h_wrong_post - h_exact));
    }
    try std.testing.expect(max_err_pre < 1e-5);
    // Verify post-SiLU would indeed have been substantially wrong!
    try std.testing.expect(max_err_post_bug > 0.1);

    // 2. Off-path (pack = null) and unflagged expert (layer 1, eid 0) must be bit-exact identical
    var h_off: [d_ff]f32 = undefined;
    var h_non_sink: [d_ff]f32 = undefined;
    applyGateUpPreSiluRef(null, 1, 2, &x_rot, &gate_1p, &up_1p, &h_off);
    applyGateUpPreSiluRef(&pk, 1, 0, &x_rot, &gate_1p, &up_1p, &h_non_sink);
    for (0..d_ff) |o| {
        try std.testing.expectEqual(@as(u32, @bitCast(h_off[o])), @as(u32, @bitCast(h_non_sink[o])));
    }
}

test "rank 4, 8, 16 parity for gate/up and down (FP32 and BF16 in-place)" {
    const a = std.testing.allocator;
    const ranks = [_]u32{ 4, 8, 16 };
    const d_model: u32 = 32;
    const d_ff: u32 = 24;

    var x_rot: [d_model]f32 = undefined;
    var h_rot: [d_ff]f32 = undefined;
    var y_1p: [d_model]f32 = undefined;
    for (0..d_model) |i| {
        x_rot[i] = @sin(@as(f32, @floatFromInt(i + 1)) * 0.37);
        y_1p[i] = @cos(@as(f32, @floatFromInt(i + 1)) * 0.23) * 0.5;
    }
    for (0..d_ff) |i| h_rot[i] = @cos(@as(f32, @floatFromInt(i + 1)) * 0.51);

    for (ranks) |rank| {
        const ga = try a.alloc(u16, rank * d_model);
        defer a.free(ga);
        const gb = try a.alloc(u16, d_ff * rank);
        defer a.free(gb);
        const ua = try a.alloc(u16, rank * d_model);
        defer a.free(ua);
        const ub = try a.alloc(u16, d_ff * rank);
        defer a.free(ub);
        const da = try a.alloc(u16, rank * d_ff);
        defer a.free(da);
        const db = try a.alloc(u16, d_model * rank);
        defer a.free(db);

        for (ga, 0..) |*v, i| v.* = f32ToF16(@sin(@as(f32, @floatFromInt(i + 3)) * 0.13) * 0.15);
        for (gb, 0..) |*v, i| v.* = f32ToF16(@cos(@as(f32, @floatFromInt(i + 5)) * 0.17) * 0.15);
        for (ua, 0..) |*v, i| v.* = f32ToF16(@sin(@as(f32, @floatFromInt(i + 7)) * 0.19) * 0.15);
        for (ub, 0..) |*v, i| v.* = f32ToF16(@cos(@as(f32, @floatFromInt(i + 11)) * 0.21) * 0.15);
        for (da, 0..) |*v, i| v.* = f32ToF16(@sin(@as(f32, @floatFromInt(i + 13)) * 0.29) * 0.15);
        for (db, 0..) |*v, i| v.* = f32ToF16(@cos(@as(f32, @floatFromInt(i + 17)) * 0.31) * 0.15);

        const raw = try buildTestPackBytes(a, 1, 4, d_model, d_ff, rank, 0, 1, ga, gb, ua, ub, da, db);
        defer a.free(raw);
        var pk = try parseBytes(a, raw);
        defer pk.deinit(a);

        // Down FP32 reference vs explicit dense B * A
        var y_got: [d_model]f32 = undefined;
        applyDownPostRef(&pk, 0, 1, &h_rot, &y_1p, &y_got);

        var ys_bf16: [d_model]u16 = undefined;
        for (0..d_model) |o| ys_bf16[o] = f32ToBf16(y_1p[o]);
        applyDownPostBf16InPlaceRef(&pk, 0, 1, &h_rot, &ys_bf16);

        for (0..d_model) |o| {
            var dy: f32 = 0.0;
            for (0..d_ff) |k| {
                var rd: f32 = 0.0;
                for (0..rank) |r| {
                    rd += f16ToF32(db[o * rank + r]) * f16ToF32(da[r * d_ff + k]);
                }
                dy += rd * h_rot[k];
            }
            const y_exp = y_1p[o] + dy;
            try std.testing.expect(@abs(y_got[o] - y_exp) < 1e-4);
            // BF16 in-place shader reference matches rounded FP32 within BF16 ULP (~1%)
            try std.testing.expect(@abs(bf16ToF32(ys_bf16[o]) - y_exp) < 2e-2);
        }

        // Unflagged expert (eid 3) is bit-exact unchanged in BF16 in-place path
        var ys_untouched: [d_model]u16 = undefined;
        for (0..d_model) |o| ys_untouched[o] = f32ToBf16(y_1p[o]);
        const ys_before = ys_untouched;
        applyDownPostBf16InPlaceRef(&pk, 0, 3, &h_rot, &ys_untouched);
        try std.testing.expectEqualSlices(u16, &ys_before, &ys_untouched);

        // Verify packed 32-bit 2xBF16 word view matches moe_corr_down_add.comp's packed RMW bit-for-bit
        var ys_packed: [d_model / 2]u32 = undefined;
        for (0..d_model / 2) |p| {
            ys_packed[p] = @as(u32, f32ToBf16(y_1p[2 * p])) | (@as(u32, f32ToBf16(y_1p[2 * p + 1])) << 16);
        }
        var zd_chk: [MAX_RANK]f32 = @splat(0.0);
        projZ(&h_rot, pk.downASlice(0), rank, d_ff, zd_chk[0..rank]);
        const bd_chk = pk.downBSlice(0);
        for (0..d_model / 2) |p| {
            const c0 = 2 * p;
            var acc0 = bf16ToF32(@truncate(ys_packed[p] & 0xffff));
            var acc1 = bf16ToF32(@truncate(ys_packed[p] >> 16));
            for (0..rank) |r| {
                acc0 = @mulAdd(f32, zd_chk[r], f16ToF32(bd_chk[c0 * rank + r]), acc0);
                acc1 = @mulAdd(f32, zd_chk[r], f16ToF32(bd_chk[(c0 + 1) * rank + r]), acc1);
            }
            ys_packed[p] = @as(u32, f32ToBf16(acc0)) | (@as(u32, f32ToBf16(acc1)) << 16);
            try std.testing.expectEqual(ys_bf16[c0], @as(u16, @truncate(ys_packed[p] & 0xffff)));
            try std.testing.expectEqual(ys_bf16[c0 + 1], @as(u16, @truncate(ys_packed[p] >> 16)));
        }
    }
}

test "optional load real TFCORR01 file from TF_EXPERT_CORR_TEST_FILE" {
    const ep = std.c.getenv("TF_EXPERT_CORR_TEST_FILE") orelse return error.SkipZigTest;
    const path = std.mem.span(ep);
    if (path.len == 0) return error.SkipZigTest;
    const a = std.testing.allocator;
    var pk = try loadFile(a, path);
    defer pk.deinit(a);
    try std.testing.expect(pk.hdr.n_corr > 0);
    try std.testing.expect(pk.hdr.rank >= 1 and pk.hdr.rank <= MAX_RANK);
}
