//! Packed per-expert sidecar unpacking and CPU reference math for sinkguard (`experts_ts.bin` HAS_SIDECARS).
//!
//! Layout inside an expert record starting at `sidecar_off` (all sections 4-byte aligned, contiguous):
//!   If `gu_rank > 0` (`gu_rank` in {32, 64, 128}):
//!     - `U`:  `[2 * d_ff, gu_rank / 8]` u8   (bit `8*j + k` = byte j, bit k; 1 -> +1.0, 0 -> -1.0; gate rows then up rows)
//!     - `V`:  `[d_model,  gu_rank / 8]` u8   (same bit layout)
//!     - `a`:  `[gu_rank]` bf16 (raw u16 LE)
//!   If `dn_rank > 0` (`dn_rank` in {8, 16, 32}):
//!     - `B`:  `[d_model,  dn_rank / 2]` u8   (low nibble = even idx, high = odd idx; value = nibble - 8)
//!     - `A`:  `[dn_rank,  d_ff / 2]`    u8   (same nibble layout)
//!     - `ad`: `[dn_rank]` f32 (LE)
//!
//! Rotated-space activation math (matching `assemble_plan_layer.py`):
//!   - Gate/up (applied BEFORE SiLU):
//!       z[r] = sum_k V[k, r] * x_rot[k]
//!       gu[row] += sum_r U[row, r] * (a[r] * z[r])     (rows 0..d_ff-1 gate, d_ff..2*d_ff-1 up)
//!   - Down:
//!       t[r] = sum_k A[r, k] * h_rot[k]
//!       y[row] += sum_r B[row, r] * (ad[r] * t[r])

const std = @import("std");
const ts_pack = @import("ts_pack.zig");
const gears = @import("ts_gears.zig");

pub const MAX_GU_RANK: usize = 128;
pub const MAX_DN_RANK: usize = 32;

pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fff_ffff) > 0x7f80_0000) return @truncate((u >> 16) | 0x0040); // qNaN
    const lsb: u32 = (u >> 16) & 1;
    return @truncate((u +% (0x7fff + lsb)) >> 16);
}

pub inline fn siluF64(x: f64) f64 {
    return x / (1.0 + @exp(-x));
}

/// Unpack `rank` ±1 values from `rank / 8` packed bytes (bit `8*j+k` = byte j, bit k; 1 -> +1, 0 -> -1).
pub fn unpackPm1(packed_bytes: []const u8, rank: usize, out: []f32) void {
    std.debug.assert(rank % 8 == 0);
    std.debug.assert(packed_bytes.len >= rank / 8);
    std.debug.assert(out.len >= rank);
    for (0..rank / 8) |j| {
        const b = packed_bytes[j];
        for (0..8) |k| {
            const bit = (b >> @intCast(k)) & 1;
            out[j * 8 + k] = if (bit != 0) 1.0 else -1.0;
        }
    }
}

/// Unpack `count` symmetric INT4 values from `count / 2` packed bytes (lo = even, hi = odd; val = nib - 8).
pub fn unpackInt4Sym(packed_bytes: []const u8, count: usize, out: []f32) void {
    std.debug.assert(count % 2 == 0);
    std.debug.assert(packed_bytes.len >= count / 2);
    std.debug.assert(out.len >= count);
    for (0..count / 2) |j| {
        const b = packed_bytes[j];
        const lo: i16 = @as(i16, b & 0x0F) - 8;
        const hi: i16 = @as(i16, (b >> 4) & 0x0F) - 8;
        out[j * 2 + 0] = @floatFromInt(lo);
        out[j * 2 + 1] = @floatFromInt(hi);
    }
}

/// Byte offsets of each section inside a sidecar slice (relative to `sidecar_off`).
pub const Offsets = struct {
    u_off: usize,
    v_off: usize,
    a_off: usize,
    b_off: usize,
    da_off: usize,
    ad_off: usize,
    total: usize,
};

pub fn offsets(d_model: usize, d_ff: usize, gu_rank: usize, dn_rank: usize) Offsets {
    var pos: usize = 0;
    const u_off = pos;
    if (gu_rank > 0) pos += 2 * d_ff * (gu_rank / 8);
    const v_off = pos;
    if (gu_rank > 0) pos += d_model * (gu_rank / 8);
    const a_off = pos;
    if (gu_rank > 0) pos += gu_rank * 2;
    const b_off = pos;
    if (dn_rank > 0) pos += d_model * (dn_rank / 2);
    const da_off = pos;
    if (dn_rank > 0) pos += dn_rank * (d_ff / 2);
    const ad_off = pos;
    if (dn_rank > 0) pos += dn_rank * 4;
    return .{
        .u_off = u_off,
        .v_off = v_off,
        .a_off = a_off,
        .b_off = b_off,
        .da_off = da_off,
        .ad_off = ad_off,
        .total = pos,
    };
}

/// Compute `z_gu[r] = a[r] * sum_k V[k, r] * x_rot[k]` in FP64 (length `gu_rank`).
pub fn projectGateUpF64(d_model: usize, d_ff: usize, gu_rank: usize, sc: []const u8, x_rot: []const f32, z_out: []f64) void {
    if (gu_rank == 0) return;
    const off = offsets(d_model, d_ff, gu_rank, 0);
    const row_b = gu_rank / 8;
    std.debug.assert(sc.len >= off.total);
    std.debug.assert(x_rot.len >= d_model and z_out.len >= gu_rank);
    @memset(z_out[0..gu_rank], 0.0);
    const v_bytes = sc[off.v_off .. off.v_off + d_model * row_b];
    const a_bytes = sc[off.a_off .. off.a_off + gu_rank * 2];
    for (0..d_model) |k| {
        const xk: f64 = x_rot[k];
        const row = v_bytes[k * row_b ..][0..row_b];
        for (0..row_b) |j| {
            const b = row[j];
            inline for (0..8) |bit| {
                const s: f64 = if (((b >> bit) & 1) != 0) 1.0 else -1.0;
                z_out[j * 8 + bit] += s * xk;
            }
        }
    }
    for (0..gu_rank) |r| {
        const a_bits = std.mem.readInt(u16, a_bytes[r * 2 ..][0..2], .little);
        z_out[r] *= @as(f64, bf16ToF32(a_bits));
    }
}

/// Add `U[row, :] · z_gu` to gate row `c` (row `c`) and up row `c` (row `d_ff + c`) in FP64.
pub fn gateUpDeltaRowF64(d_ff: usize, gu_rank: usize, sc: []const u8, z_gu: []const f64, c: usize) struct { g: f64, u: f64 } {
    if (gu_rank == 0) return .{ .g = 0.0, .u = 0.0 };
    const row_b = gu_rank / 8;
    const g_row = sc[c * row_b ..][0..row_b];
    const u_row = sc[(d_ff + c) * row_b ..][0..row_b];
    var dg: f64 = 0.0;
    var du: f64 = 0.0;
    for (0..row_b) |j| {
        const bg = g_row[j];
        const bu = u_row[j];
        inline for (0..8) |bit| {
            const zr = z_gu[j * 8 + bit];
            dg += (if (((bg >> bit) & 1) != 0) @as(f64, 1.0) else -1.0) * zr;
            du += (if (((bu >> bit) & 1) != 0) @as(f64, 1.0) else -1.0) * zr;
        }
    }
    return .{ .g = dg, .u = du };
}

/// Compute `z_dn[r] = ad[r] * sum_k A[r, k] * h_rot[k]` in FP64 (length `dn_rank`).
pub fn projectDownF64(d_model: usize, d_ff: usize, gu_rank: usize, dn_rank: usize, sc: []const u8, h_rot: []const f64, z_out: []f64) void {
    if (dn_rank == 0) return;
    const off = offsets(d_model, d_ff, gu_rank, dn_rank);
    const a_row_b = d_ff / 2;
    std.debug.assert(sc.len >= off.total);
    std.debug.assert(h_rot.len >= d_ff and z_out.len >= dn_rank);
    const da_bytes = sc[off.da_off .. off.da_off + dn_rank * a_row_b];
    const ad_bytes = sc[off.ad_off .. off.ad_off + dn_rank * 4];
    for (0..dn_rank) |r| {
        const row = da_bytes[r * a_row_b ..][0..a_row_b];
        var acc: f64 = 0.0;
        for (0..a_row_b) |j| {
            const b = row[j];
            const lo: f64 = @floatFromInt(@as(i16, b & 0x0F) - 8);
            const hi: f64 = @floatFromInt(@as(i16, (b >> 4) & 0x0F) - 8);
            acc += lo * h_rot[j * 2 + 0] + hi * h_rot[j * 2 + 1];
        }
        const ad_u32 = std.mem.readInt(u32, ad_bytes[r * 4 ..][0..4], .little);
        const ad_f32: f32 = @bitCast(ad_u32);
        z_out[r] = acc * @as(f64, ad_f32);
    }
}

/// Compute `B[row, :] · z_dn` for output row `c` in FP64.
pub fn downDeltaRowF64(d_model: usize, d_ff: usize, gu_rank: usize, dn_rank: usize, sc: []const u8, z_dn: []const f64, c: usize) f64 {
    if (dn_rank == 0) return 0.0;
    const off = offsets(d_model, d_ff, gu_rank, dn_rank);
    const b_row_b = dn_rank / 2;
    const row = sc[off.b_off + c * b_row_b ..][0..b_row_b];
    var dy: f64 = 0.0;
    for (0..b_row_b) |j| {
        const b = row[j];
        const lo: f64 = @floatFromInt(@as(i16, b & 0x0F) - 8);
        const hi: f64 = @floatFromInt(@as(i16, (b >> 4) & 0x0F) - 8);
        dy += lo * z_dn[j * 2 + 0] + hi * z_dn[j * 2 + 1];
    }
    return dy;
}

/// Apply `(U * a) @ V^T` and `(B * ad) @ A` explicitly onto FP32 weight matrices (matching `assemble_layer_bf16` in rotated space).
pub fn applyToWeightsF32(
    d_model: usize,
    d_ff: usize,
    gu_rank: usize,
    dn_rank: usize,
    sc: []const u8,
    gu_w: []f32,
    dn_w: []f32,
) void {
    const off = offsets(d_model, d_ff, gu_rank, dn_rank);
    std.debug.assert(sc.len >= off.total);
    if (gu_rank > 0) {
        const row_b = gu_rank / 8;
        const u_bytes = sc[off.u_off .. off.u_off + 2 * d_ff * row_b];
        const v_bytes = sc[off.v_off .. off.v_off + d_model * row_b];
        const a_bytes = sc[off.a_off .. off.a_off + gu_rank * 2];
        var a_vals: [MAX_GU_RANK]f32 = undefined;
        for (0..gu_rank) |r| {
            a_vals[r] = bf16ToF32(std.mem.readInt(u16, a_bytes[r * 2 ..][0..2], .little));
        }
        var u_row: [MAX_GU_RANK]f32 = undefined;
        var v_row: [MAX_GU_RANK]f32 = undefined;
        for (0..2 * d_ff) |row| {
            unpackPm1(u_bytes[row * row_b ..][0..row_b], gu_rank, u_row[0..gu_rank]);
            for (0..gu_rank) |r| u_row[r] *= a_vals[r];
            for (0..d_model) |col| {
                unpackPm1(v_bytes[col * row_b ..][0..row_b], gu_rank, v_row[0..gu_rank]);
                var acc: f32 = 0.0;
                for (0..gu_rank) |r| acc += u_row[r] * v_row[r];
                gu_w[row * d_model + col] += acc;
            }
        }
    }
    if (dn_rank > 0) {
        const b_row_b = dn_rank / 2;
        const a_row_b = d_ff / 2;
        const b_bytes = sc[off.b_off .. off.b_off + d_model * b_row_b];
        const da_bytes = sc[off.da_off .. off.da_off + dn_rank * a_row_b];
        const ad_bytes = sc[off.ad_off .. off.ad_off + dn_rank * 4];
        var ad_vals: [MAX_DN_RANK]f32 = undefined;
        for (0..dn_rank) |r| {
            ad_vals[r] = @bitCast(std.mem.readInt(u32, ad_bytes[r * 4 ..][0..4], .little));
        }
        var b_row: [MAX_DN_RANK]f32 = undefined;
        for (0..d_model) |row| {
            unpackInt4Sym(b_bytes[row * b_row_b ..][0..b_row_b], dn_rank, b_row[0..dn_rank]);
            for (0..dn_rank) |r| b_row[r] *= ad_vals[r];
            for (0..d_ff / 2) |j| {
                var acc0: f32 = 0.0;
                var acc1: f32 = 0.0;
                for (0..dn_rank) |r| {
                    const byte = da_bytes[r * a_row_b + j];
                    const lo: f32 = @floatFromInt(@as(i16, byte & 0x0F) - 8);
                    const hi: f32 = @floatFromInt(@as(i16, (byte >> 4) & 0x0F) - 8);
                    acc0 += b_row[r] * lo;
                    acc1 += b_row[r] * hi;
                }
                dn_w[row * d_ff + j * 2 + 0] += acc0;
                dn_w[row * d_ff + j * 2 + 1] += acc1;
            }
        }
    }
}

// ---------------------------------------------------------------- tests

test "unpackPm1 matches hand-made bit vectors and u32 shader word order" {
    const raw = [_]u8{ 0x00, 0xFF, 0xA5, 0x5A }; // 32 bits = 1 u32 word
    var out: [32]f32 = undefined;
    unpackPm1(&raw, 32, &out);

    // Byte 0 = 0x00 -> all -1
    for (0..8) |i| try std.testing.expectEqual(@as(f32, -1.0), out[i]);
    // Byte 1 = 0xFF -> all +1
    for (8..16) |i| try std.testing.expectEqual(@as(f32, 1.0), out[i]);
    // Byte 2 = 0xA5 = 0b1010_0101 -> bits 0,2,5,7 are +1
    const want_a5 = [8]f32{ 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0 };
    for (0..8) |k| try std.testing.expectEqual(want_a5[k], out[16 + k]);
    // Byte 3 = 0x5A = ~0xA5 -> opposite signs
    for (0..8) |k| try std.testing.expectEqual(-want_a5[k], out[24 + k]);

    // Verify GLSL little-endian u32 bit extraction matches unpackPm1 identically
    const w32 = std.mem.readInt(u32, &raw, .little);
    for (0..32) |lane| {
        const bit: f32 = @floatFromInt((w32 >> @intCast(lane)) & 1);
        const s = @mulAdd(f32, bit, 2.0, -1.0);
        try std.testing.expectEqual(out[lane], s);
    }
}

test "unpackInt4Sym matches hand-made nibble vectors and u32 shader word order" {
    const raw = [_]u8{ 0x00, 0x88, 0xF7, 0x7F }; // 8 INT4 values = 1 u32 word
    var out: [8]f32 = undefined;
    unpackInt4Sym(&raw, 8, &out);

    const want = [8]f32{
        -8.0, -8.0, // 0x00: lo=0 -> -8, hi=0 -> -8
        0.0,  0.0,  // 0x88: lo=8 -> 0,  hi=8 -> 0
        -1.0, 7.0,  // 0xF7: lo=7 -> -1, hi=15 -> +7
        7.0,  -1.0, // 0x7F: lo=15 -> +7, hi=7 -> -1
    };
    try std.testing.expectEqualSlices(f32, &want, &out);

    // Verify GLSL little-endian u32 nibble extraction matches unpackInt4Sym identically
    const w32 = std.mem.readInt(u32, &raw, .little);
    for (0..8) |j| {
        const nib = (w32 >> @intCast(j * 4)) & 0x0F;
        const v: f32 = @as(f32, @floatFromInt(nib)) - 8.0;
        try std.testing.expectEqual(out[j], v);
    }
}

test "factored activation sidecars match explicit dense weight addition across all rank tiers" {
    const a = std.testing.allocator;
    const d_model: usize = 32;
    const d_ff: usize = 16;
    const tiers = [_]struct { gu: usize, dn: usize }{
        .{ .gu = 32, .dn = 8 },
        .{ .gu = 64, .dn = 16 },
        .{ .gu = 128, .dn = 32 },
        .{ .gu = 64, .dn = 0 },
        .{ .gu = 0, .dn = 16 },
    };

    var prng = std.Random.DefaultPrng.init(0x51de_ca45);
    const rng = prng.random();

    var x_rot: [d_model]f32 = undefined;
    for (&x_rot) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 1.5;

    var base_gu: [2 * d_ff * d_model]f32 = undefined;
    for (&base_gu) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.2;
    var base_dn: [d_model * d_ff]f32 = undefined;
    for (&base_dn) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.2;

    for (tiers) |tier| {
        const off = offsets(d_model, d_ff, tier.gu, tier.dn);
        const sc = try a.alloc(u8, off.total);
        defer a.free(sc);
        rng.bytes(sc);

        // Write clean finite BF16 `a` and FP32 `ad` scales
        if (tier.gu > 0) {
            for (0..tier.gu) |r| {
                const sv = (rng.float(f32) * 2.0 - 1.0) * 0.05;
                std.mem.writeInt(u16, sc[off.a_off + r * 2 ..][0..2], f32ToBf16(sv), .little);
            }
        }
        if (tier.dn > 0) {
            for (0..tier.dn) |r| {
                const sv = (rng.float(f32) * 2.0 - 1.0) * 0.02;
                std.mem.writeInt(u32, sc[off.ad_off + r * 4 ..][0..4], @bitCast(sv), .little);
            }
        }

        // Method 1: explicit dense weight assembly (as assemble_layer_bf16 does in rotated space)
        var dense_gu = base_gu;
        var dense_dn = base_dn;
        applyToWeightsF32(d_model, d_ff, tier.gu, tier.dn, sc, &dense_gu, &dense_dn);

        var h_dense: [d_ff]f64 = undefined;
        for (0..d_ff) |c| {
            var g: f64 = 0.0;
            var u: f64 = 0.0;
            for (0..d_model) |k| {
                g += @as(f64, dense_gu[c * d_model + k]) * x_rot[k];
                u += @as(f64, dense_gu[(d_ff + c) * d_model + k]) * x_rot[k];
            }
            h_dense[c] = siluF64(g) * u;
        }
        var y_dense: [d_model]f64 = undefined;
        for (0..d_model) |c| {
            var y: f64 = 0.0;
            for (0..d_ff) |k| y += @as(f64, dense_dn[c * d_ff + k]) * h_dense[k];
            y_dense[c] = y;
        }

        // Method 2: factored activation sidecars (as the GPU kernels do: pre-SiLU gate/up + down add)
        var z_gu: [MAX_GU_RANK]f64 = @splat(0.0);
        projectGateUpF64(d_model, d_ff, tier.gu, sc, &x_rot, z_gu[0..tier.gu]);
        var h_fact: [d_ff]f64 = undefined;
        var max_post_silu_err: f64 = 0.0;
        for (0..d_ff) |c| {
            var g: f64 = 0.0;
            var u: f64 = 0.0;
            for (0..d_model) |k| {
                g += @as(f64, base_gu[c * d_model + k]) * x_rot[k];
                u += @as(f64, base_gu[(d_ff + c) * d_model + k]) * x_rot[k];
            }
            const dgu = gateUpDeltaRowF64(d_ff, tier.gu, sc, z_gu[0..tier.gu], c);
            h_fact[c] = siluF64(g + dgu.g) * (u + dgu.u);
            const h_wrong_post = siluF64(g) * u + siluF64(dgu.g) * dgu.u;
            max_post_silu_err = @max(max_post_silu_err, @abs(h_wrong_post - h_dense[c]));
            try std.testing.expect(@abs(h_fact[c] - h_dense[c]) < 1e-4);
        }
        if (tier.gu > 0) {
            // Confirm pre-SiLU fusion actually matters
            try std.testing.expect(max_post_silu_err > 1e-2);
        }

        var z_dn: [MAX_DN_RANK]f64 = @splat(0.0);
        projectDownF64(d_model, d_ff, tier.gu, tier.dn, sc, &h_fact, z_dn[0..tier.dn]);
        for (0..d_model) |c| {
            var y: f64 = 0.0;
            for (0..d_ff) |k| y += @as(f64, base_dn[c * d_ff + k]) * h_fact[k];
            y += downDeltaRowF64(d_model, d_ff, tier.gu, tier.dn, sc, z_dn[0..tier.dn], c);
            try std.testing.expect(@abs(y - y_dense[c]) < 1e-3);
        }
    }
}

// Cross-language file test: when TS_SIDECAR_TEST_DIR is set (generated by build_sinkguard_pack.py --self-test),
// read the Python-written experts_ts.bin (with HAS_SIDECARS + HAS_ABSENT) and verify every present expert's
// base + sidecar decoded in Zig matches Python's expected.f32 bit-for-bit (or within FP32 tol for rotated weights).
test "cross-language sidecar pack file matches Python reference" {
    const dir_c = std.c.getenv("TS_SIDECAR_TEST_DIR") orelse return error.SkipZigTest;
    const dir = std.mem.span(dir_c);
    if (dir.len == 0) return error.SkipZigTest;
    const a = std.testing.allocator;

    var pbuf: [4096]u8 = undefined;
    const pack_path = try std.fmt.bufPrintSentinel(&pbuf, "{s}/experts_ts.bin", .{dir}, 0);
    const data = try gears.readWholeFile(a, pack_path.ptr);
    defer a.free(data);

    var ebuf: [4096]u8 = undefined;
    const exp_path = try std.fmt.bufPrintSentinel(&ebuf, "{s}/expected_rot.f32", .{dir}, 0);
    const want_bytes = try gears.readWholeFile(a, exp_path.ptr);
    defer a.free(want_bytes);

    const h = try ts_pack.parseHeader(data, data.len);
    try std.testing.expect(h.hasSidecars());
    const index = data[h.index_off..][0..h.index_bytes];
    const summary = try ts_pack.validateIndex(&h, index);
    try std.testing.expect(summary.with_sidecar > 0);

    const D: usize = h.d_model;
    const MI: usize = h.d_ff;
    const gu = try a.alloc(f32, 2 * MI * D);
    defer a.free(gu);
    const dn = try a.alloc(f32, D * MI);
    defer a.free(dn);

    // Optional original PTQ1 pack (TS_SIDECAR_PTQ_DIR) to verify 0-bit byte equality of BITCOS unpack-on-load.
    var ptq_data_opt: ?[]u8 = null;
    defer if (ptq_data_opt) |pd| a.free(pd);
    var ptq_hdr_opt: ?ts_pack.Header = null;
    if (h.hasBitcos()) {
        if (std.c.getenv("TS_SIDECAR_PTQ_DIR")) |pdir_c| {
            const pdir = std.mem.span(pdir_c);
            if (pdir.len > 0) {
                var qbuf: [4096]u8 = undefined;
                const qpath = try std.fmt.bufPrintSentinel(&qbuf, "{s}/experts_ts.bin", .{pdir}, 0);
                const pd = try gears.readWholeFile(a, qpath.ptr);
                ptq_data_opt = pd;
                ptq_hdr_opt = try ts_pack.parseHeader(pd, pd.len);
            }
        }
    }
    const ptq_gu_b: usize = gears.Gear.ptq1_0.rowBytes(D) * (2 * MI);
    const ptq_dn_b: usize = gears.Gear.ptq1_0.rowBytes(MI) * D;
    const unpacked_vram = try a.alloc(u8, ptq_gu_b + ptq_dn_b + 256 * 1024);
    defer a.free(unpacked_vram);
    const unpacked_2ch = try a.alloc(u8, ptq_gu_b + ptq_dn_b + 256 * 1024);
    defer a.free(unpacked_2ch);
    const gu_rt = try a.alloc(f32, 2 * MI * D);
    defer a.free(gu_rt);
    const dn_rt = try a.alloc(f32, D * MI);
    defer a.free(dn_rt);

    var off: usize = 0;
    const want_f32 = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(want_bytes)));
    var max_diff: f32 = 0.0;
    var unpacked_checked: usize = 0;
    for (0..summary.total) |i| {
        const e = try ts_pack.parseEntry(&h, index, i);
        if (e.absent) continue;
        const rec = data[e.off..][0..e.recordBytes()];
        ts_pack.decodeRecord(&h, e, rec, gu, dn);

        // Verify BITCOS unpack-on-load (both 1-chunk and 2-chunk O_DIRECT split) reproduces 0-bit identical ptq1_0 + sidecar bytes!
        if (e.gate_up_gear == .bitcos1_0 and e.down_gear == .bitcos1_0) {
            const vram_len: usize = ptq_gu_b + ptq_dn_b + (if (e.hasSidecar()) @as(usize, e.sidecar_bytes) else 0);
            try std.testing.expect(ts_pack.unpackBitcosRecordToPtq1(&h, e, rec, unpacked_vram[0..vram_len]));

            // Also mirror ExpertCache.loadOneProj 2-chunk 4 KB-aligned O_DIRECT split (ci=0 gate_up, ci=1 down+sidecar):
            const tot_al: usize = (e.recordBytes() + 4095) & ~@as(usize, 4095);
            const disk_rec_al = data[e.off..][0..tot_al];
            const gu_read_len: usize = (@as(usize, e.gate_up_bytes) + 4095) & ~@as(usize, 4095);
            try std.testing.expect(gears.decodeBitcos1_0ToPtq1_0(disk_rec_al[0..gu_read_len][0..e.gate_up_bytes], 2 * MI, D, unpacked_2ch[0..ptq_gu_b]));
            const dn_pg_off: usize = @as(usize, e.gate_up_bytes) & ~@as(usize, 4095);
            const dn_chunk = disk_rec_al[dn_pg_off..tot_al];
            const rel_dn: usize = @as(usize, e.gate_up_bytes) - dn_pg_off;
            try std.testing.expect(gears.decodeBitcos1_0ToPtq1_0(dn_chunk[rel_dn..][0..e.down_bytes], D, MI, unpacked_2ch[ptq_gu_b..][0..ptq_dn_b]));
            if (e.hasSidecar()) {
                const rel_sc: usize = @as(usize, e.sidecar_off) - dn_pg_off;
                @memcpy(unpacked_2ch[ptq_gu_b + ptq_dn_b ..][0..e.sidecar_bytes], dn_chunk[rel_sc..][0..e.sidecar_bytes]);
            }
            try std.testing.expectEqualSlices(u8, unpacked_vram[0..vram_len], unpacked_2ch[0..vram_len]);

            // Also verify Round 3 SIMD row-stripe decode (4 stripes gate_up + 2 stripes down + sidecar) matches 0-bit identical!
            @memset(unpacked_2ch[0..vram_len], 0xDD);
            const gu_rb = gears.Gear.ptq1_0.rowBytes(D);
            const dn_rb = gears.Gear.ptq1_0.rowBytes(MI);
            for (0..4) |s| {
                const r0 = (2 * MI * s) / 4;
                const r1 = (2 * MI * (s + 1)) / 4;
                try std.testing.expect(gears.decodeBitcos1_0ToPtq1_0RowsSimd(
                    rec[0..e.gate_up_bytes],
                    2 * MI,
                    D,
                    r0,
                    r1,
                    unpacked_2ch[r0 * gu_rb .. r1 * gu_rb],
                    null,
                ));
            }
            for (0..2) |s| {
                const r0 = (D * s) / 2;
                const r1 = (D * (s + 1)) / 2;
                try std.testing.expect(gears.decodeBitcos1_0ToPtq1_0RowsSimd(
                    rec[e.gate_up_bytes..][0..e.down_bytes],
                    D,
                    MI,
                    r0,
                    r1,
                    unpacked_2ch[ptq_gu_b + r0 * dn_rb .. ptq_gu_b + r1 * dn_rb],
                    null,
                ));
            }
            if (e.hasSidecar()) {
                @memcpy(unpacked_2ch[ptq_gu_b + ptq_dn_b ..][0..e.sidecar_bytes], rec[e.sidecar_off..][0..e.sidecar_bytes]);
            }
            try std.testing.expectEqualSlices(u8, unpacked_vram[0..vram_len], unpacked_2ch[0..vram_len]);

            // Decoded weights from unpacked ptq1_0 must be 0-bit identical to BITCOS decodeRecord:
            const ent_plain: ts_pack.Entry = .{
                .off = 0,
                .gate_up_bytes = @intCast(ptq_gu_b),
                .down_bytes = @intCast(ptq_dn_b),
                .gate_up_gear = .ptq1_0,
                .down_gear = .ptq1_0,
                .gu_rank = e.gu_rank,
                .dn_rank = e.dn_rank,
                .sidecar_off = if (e.hasSidecar()) @intCast(ptq_gu_b + ptq_dn_b) else 0,
                .sidecar_bytes = e.sidecar_bytes,
            };
            ts_pack.decodeRecord(&h, ent_plain, unpacked_vram[0..vram_len], gu_rt, dn_rt);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(gu), std.mem.sliceAsBytes(gu_rt));
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(dn), std.mem.sliceAsBytes(dn_rt));

            // If original PTQ1 pack is supplied, assert 0-bit byte-for-byte equality of the entire record (weights + sidecar)!
            if (ptq_data_opt) |pd| {
                const ph = ptq_hdr_opt.?;
                const pidx = pd[ph.index_off..][0..ph.index_bytes];
                const pe = try ts_pack.parseEntry(&ph, pidx, i);
                try std.testing.expect(!pe.absent);
                try std.testing.expectEqual(vram_len, pe.recordBytes());
                try std.testing.expectEqualSlices(u8, pd[pe.off..][0..vram_len], unpacked_vram[0..vram_len]);
            }
            unpacked_checked += 1;
        }

        if (e.hasSidecar()) {
            const sc = rec[e.sidecar_off..][0..e.sidecar_bytes];
            applyToWeightsF32(D, MI, e.gu_rank, e.dn_rank, sc, gu, dn);
        }
        for (gu) |v| {
            max_diff = @max(max_diff, @abs(v - want_f32[off]));
            off += 1;
        }
        for (dn) |v| {
            max_diff = @max(max_diff, @abs(v - want_f32[off]));
            off += 1;
        }
    }
    if (h.hasBitcos()) try std.testing.expect(unpacked_checked > 0);
    try std.testing.expectEqual(want_f32.len, off);
    try std.testing.expect(max_diff < 1e-5);
}
