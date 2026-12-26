//! Pure-Zig CPU reference and invariants for 8-bit full-attention (QSA + MTP) KV cache (`TF_VK_KV8=1`).
//! Format: symmetric INT8, group size 32, FP16 amax scales (`272 B = 68 u32 = 17 uvec4` per `(pos, kvh)`).
const std = @import("std");

pub const KV8_STRIDE_U32: usize = 68;
pub const KV8_HEAD_BYTES: usize = 272;
pub const KV8_INV_127: f32 = 1.0 / 127.0;
pub const KV_LAYERS_QWEN4: usize = 11; // 10 QSA + 1 MTP
pub const KV8_BYTES_PER_TOKEN: usize = KV_LAYERS_QWEN4 * 2 * KV8_HEAD_BYTES * 2; // 11,968
pub const BF16_BYTES_PER_TOKEN: usize = KV_LAYERS_QWEN4 * 2 * 512 * 2; // 22,528

/// Exact match to `kv8_f32_to_f16_pos()` in `shaders/qsa_kv8_common.glsl`.
pub fn f32ToF16Pos(x: f32) u16 {
    if (!(x >= 6.103515625e-5)) return 0;
    if (x >= 65504.0) return 0x7bff;
    const u: u32 = @bitCast(x);
    var exp: u32 = ((u >> 23) & 0xff) - 112;
    const mant: u32 = u & 0x7fffff;
    var r: u32 = mant + 0xfff + ((mant >> 13) & 1);
    if ((r & 0x800000) != 0) {
        r = 0;
        exp += 1;
        if (exp >= 31) return 0x7bff;
    }
    return @intCast((exp << 10) | (r >> 13));
}

/// Exact match to `kv8_f16_pos_to_f32()` and hardware `unpackHalf2x16()` for normal non-negative FP16.
pub fn f16PosToF32(h: u16) f32 {
    if (h == 0) return 0.0;
    const u: u32 = ((@as(u32, h) & 0x7fff) + (112 << 10)) << 13;
    return @bitCast(u);
}

fn roundEvenClamp127(x_in: f32) i8 {
    if (!std.math.isFinite(x_in)) return if (x_in > 0.0) 127 else if (x_in < 0.0) -127 else 0;
    const x = std.math.clamp(x_in, -127.0, 127.0);
    const f = @floor(x);
    const frac = x - f;
    const r: f32 = if (frac > 0.5)
        f + 1.0
    else if (frac < 0.5)
        f
    else blk: {
        const fi: i32 = @intFromFloat(f);
        break :blk if (@mod(fi, 2) == 0) f else f + 1.0;
    };
    const ri: i32 = @intFromFloat(r);
    return @intCast(std.math.clamp(ri, -127, 127));
}

pub fn quantHead(x: *const [256]f32, out: *[KV8_STRIDE_U32]u32) void {
    var sc16: [8]u16 = undefined;
    for (0..8) |b| {
        var mx: f32 = 0.0;
        for (0..32) |i| {
            const a = @abs(x[b * 32 + i]);
            if (a > mx) mx = a;
        }
        const h = f32ToF16Pos(mx);
        sc16[b] = h;
        const s = f16PosToF32(h);
        const inv: f32 = if (s > 0.0) 127.0 / s else 0.0;
        for (0..8) |g| {
            const q0: u8 = @bitCast(roundEvenClamp127(x[b * 32 + g * 4 + 0] * inv));
            const q1: u8 = @bitCast(roundEvenClamp127(x[b * 32 + g * 4 + 1] * inv));
            const q2: u8 = @bitCast(roundEvenClamp127(x[b * 32 + g * 4 + 2] * inv));
            const q3: u8 = @bitCast(roundEvenClamp127(x[b * 32 + g * 4 + 3] * inv));
            out[b * 8 + g] = @as(u32, q0) | (@as(u32, q1) << 8) | (@as(u32, q2) << 16) | (@as(u32, q3) << 24);
        }
    }
    for (0..4) |p| {
        out[64 + p] = @as(u32, sc16[p * 2]) | (@as(u32, sc16[p * 2 + 1]) << 16);
    }
}

pub fn dequantHead(in: *const [KV8_STRIDE_U32]u32, out: *[256]f32) void {
    for (0..8) |b| {
        const sw = in[64 + (b >> 1)];
        const h: u16 = if ((b & 1) != 0) @truncate(sw >> 16) else @truncate(sw & 0xffff);
        const s = f16PosToF32(h) * KV8_INV_127;
        for (0..8) |g| {
            const w = in[b * 8 + g];
            const b0: i8 = @bitCast(@as(u8, @truncate(w)));
            const b1: i8 = @bitCast(@as(u8, @truncate(w >> 8)));
            const b2: i8 = @bitCast(@as(u8, @truncate(w >> 16)));
            const b3: i8 = @bitCast(@as(u8, @truncate(w >> 24)));
            out[b * 32 + g * 4 + 0] = @as(f32, @floatFromInt(b0)) * s;
            out[b * 32 + g * 4 + 1] = @as(f32, @floatFromInt(b1)) * s;
            out[b * 32 + g * 4 + 2] = @as(f32, @floatFromInt(b2)) * s;
            out[b * 32 + g * 4 + 3] = @as(f32, @floatFromInt(b3)) * s;
        }
    }
}

test "kv8 scale boundaries, quiet blocks, outliers, and TFSTATE1 byte math" {
    try std.testing.expectEqual(@as(u16, 0), f32ToF16Pos(0.0));
    try std.testing.expectEqual(@as(u16, 0), f32ToF16Pos(6.0e-5));
    try std.testing.expectEqual(@as(u16, 0x0400), f32ToF16Pos(6.103515625e-5));
    try std.testing.expectEqual(@as(f32, 6.103515625e-5), f16PosToF32(0x0400));
    try std.testing.expectEqual(@as(u16, 0x7bff), f32ToF16Pos(65504.0));
    try std.testing.expectEqual(@as(u16, 0x7bff), f32ToF16Pos(1.0e9));
    try std.testing.expectEqual(@as(u16, 0), f32ToF16Pos(std.math.nan(f32)));

    // 4K and 32K exact memory savings (11 full-attention layers: 10 QSA + 1 MTP)
    try std.testing.expectEqual(@as(usize, 22_528), BF16_BYTES_PER_TOKEN);
    try std.testing.expectEqual(@as(usize, 11_968), KV8_BYTES_PER_TOKEN);
    const saved_4k = (BF16_BYTES_PER_TOKEN - KV8_BYTES_PER_TOKEN) * 4096;
    const saved_32k = (BF16_BYTES_PER_TOKEN - KV8_BYTES_PER_TOKEN) * 32768;
    try std.testing.expectEqual(@as(usize, 43_253_760), saved_4k); // 41.25 MiB
    try std.testing.expectEqual(@as(usize, 346_030_080), saved_32k); // 330.00 MiB

    // Quant/dequant round-trip: zero block, quiet block (0.003), large block (1000.0)
    var x: [256]f32 = @splat(0.0);
    for (0..32) |i| {
        const fi: f32 = @floatFromInt(i);
        x[32 + i] = 0.003 * @sin(fi + 0.5);
        x[64 + i] = 1000.0 * @cos(fi * 0.3);
        x[96 + i] = (fi - 15.5) * 0.25;
    }
    var q: [KV8_STRIDE_U32]u32 = undefined;
    var y: [256]f32 = undefined;
    quantHead(&x, &q);
    dequantHead(&q, &y);

    for (0..32) |i| try std.testing.expectEqual(@as(f32, 0.0), y[i]);
    var e1: f64 = 0;
    var n1: f64 = 0;
    for (32..64) |i| {
        const d: f64 = y[i] - x[i];
        e1 += d * d;
        n1 += @as(f64, x[i]) * x[i];
    }
    try std.testing.expect(@sqrt(e1 / n1) < 0.01);
    var e2: f64 = 0;
    var n2: f64 = 0;
    for (64..96) |i| {
        const d: f64 = y[i] - x[i];
        e2 += d * d;
        n2 += @as(f64, x[i]) * x[i];
    }
    try std.testing.expect(@sqrt(e2 / n2) < 0.01);
}
