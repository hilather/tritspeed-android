//! Pure-Zig CPU reference, configuration, and invariants for 8-bit full-attention (QSA + MTP) KV cache
//! (`TF_VK_KV8=1|v` + quality-fix flags `TF_VK_KV8_K_ROT`, `TF_VK_KV8_K_G8`, `TF_VK_KV8_SINK_N`, `TF_VK_KV8_RECENT_W`).
//! Default format (`KV8_CFG == 0`): symmetric INT8, group size 32, FP16 amax scales (`272 B = 68 u32 = 17 uvec4`).
const std = @import("std");

pub const KV8_STRIDE_U32: usize = 68;
pub const KV8_G8_STRIDE_U32: usize = 80;
pub const KV8_FP_STRIDE_U32: usize = 128;
pub const KV8_HEAD_BYTES: usize = 272;
pub const KV8_G8_HEAD_BYTES: usize = 320;
pub const KV8_FP_HEAD_BYTES: usize = 512;
pub const KV8_INV_127: f32 = 1.0 / 127.0;
pub const KV_LAYERS_QWEN4: usize = 11; // 10 QSA + 1 MTP
pub const KV8_BYTES_PER_TOKEN: usize = KV_LAYERS_QWEN4 * 2 * KV8_HEAD_BYTES * 2; // 11,968
pub const BF16_BYTES_PER_TOKEN: usize = KV_LAYERS_QWEN4 * 2 * KV8_FP_HEAD_BYTES * 2; // 22,528

pub const FLAG_K_BF16: u32 = 1;
pub const FLAG_K_ROT: u32 = 2;
pub const FLAG_K_G8: u32 = 4;

pub const Kv8Config = struct {
    enabled: bool = false,
    k_bf16: bool = false,
    k_rot: bool = false,
    k_g8: bool = false,
    sink_n: u32 = 0, // 0..255
    recent_w: u32 = 0, // 0 or multiple of 4 (16..256)
    ring_pow: u32 = 0, // 0 or 8..9 (ring_w = 256..512 >= recent_w + 128)

    pub fn ringW(self: Kv8Config) u32 {
        if (self.ring_pow == 0) return 0;
        return @as(u32, 1) << @intCast(self.ring_pow);
    }

    pub fn fpSlots(self: Kv8Config) u32 {
        return self.sink_n + self.ringW();
    }

    pub fn specU32(self: Kv8Config) u32 {
        if (!self.enabled) return 0;
        var v: u32 = 0;
        if (self.k_bf16) v |= FLAG_K_BF16;
        if (!self.k_bf16 and self.k_rot) v |= FLAG_K_ROT;
        if (!self.k_bf16 and self.k_g8) v |= FLAG_K_G8;
        v |= (self.sink_n & 0xff) << 8;
        v |= ((self.recent_w >> 2) & 0xff) << 16;
        v |= (self.ring_pow & 0xf) << 24;
        return v;
    }

    pub fn kHeadBytes(self: Kv8Config) usize {
        if (!self.enabled or self.k_bf16) return KV8_FP_HEAD_BYTES;
        if (self.k_g8) return KV8_G8_HEAD_BYTES;
        return KV8_HEAD_BYTES;
    }

    pub fn vHeadBytes(self: Kv8Config) usize {
        if (!self.enabled) return KV8_FP_HEAD_BYTES;
        return KV8_HEAD_BYTES;
    }

    pub fn kFpPrefixBytes(self: Kv8Config, nkv: usize) usize {
        if (!self.enabled or self.k_bf16) return 0;
        return @as(usize, self.fpSlots()) * nkv * KV8_FP_HEAD_BYTES;
    }

    pub fn vFpPrefixBytes(self: Kv8Config, nkv: usize) usize {
        if (!self.enabled) return 0;
        return @as(usize, self.fpSlots()) * nkv * KV8_FP_HEAD_BYTES;
    }

    pub fn bytesPerToken(self: Kv8Config) u32 {
        return @intCast(KV_LAYERS_QWEN4 * 2 * (self.kHeadBytes() + self.vHeadBytes()));
    }

    pub fn parse(kv8_env: ?[]const u8, k_rot_env: ?[]const u8, k_g8_env: ?[]const u8, sink_env: ?[]const u8, rec_env: ?[]const u8) Kv8Config {
        var cfg: Kv8Config = .{};
        const kv = kv8_env orelse return cfg;
        if (std.mem.eql(u8, kv, "1") or std.mem.eql(u8, kv, "true") or std.mem.eql(u8, kv, "kv")) {
            cfg.enabled = true;
        } else if (std.mem.eql(u8, kv, "v") or std.mem.eql(u8, kv, "vonly") or std.mem.eql(u8, kv, "v_only")) {
            cfg.enabled = true;
            cfg.k_bf16 = true;
        } else {
            return cfg;
        }
        if (!cfg.k_bf16) {
            if (k_rot_env) |s| {
                if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) cfg.k_rot = true;
            }
            if (k_g8_env) |s| {
                if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) cfg.k_g8 = true;
            }
        }
        if (sink_env) |s| {
            if (std.fmt.parseInt(u32, s, 10)) |n| {
                cfg.sink_n = @min(n, 255);
            } else |_| {}
        }
        if (rec_env) |s| {
            if (std.fmt.parseInt(u32, s, 10)) |w| {
                if (w > 0) {
                    const clamped = @max(@as(u32, 16), @min(w, 256));
                    // Round up to multiple of 4 for compact spec encoding
                    cfg.recent_w = ((clamped + 3) / 4) * 4;
                    // Ring capacity >= recent_w + 128 (prefill sub-chunk) and power of 2
                    const need = cfg.recent_w + 128;
                    var p: u32 = 8; // 256
                    while ((@as(u32, 1) << @intCast(p)) < need and p < 10) : (p += 1) {}
                    cfg.ring_pow = p;
                }
            } else |_| {}
        }
        return cfg;
    }
};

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

/// Exact 0-ULP IEEE-754 RNE computation of `(h == 0) ? 0.0 : (127.0 / f16PosToF32(h))` in pure 32-bit integer math.
pub fn invScale(h: u16) f32 {
    if (h == 0) return 0.0;
    const hu: u32 = h;
    const e: u32 = (hu >> 10) & 0x1f;
    const m_sig: u32 = 1024 + (hu & 0x3ff);
    const hi_shift: u5 = if (m_sig <= 2032) 3 else 4;
    const num: u32 = 127 << 24;
    const q0: u32 = num / m_sig;
    const r0: u32 = num - q0 * m_sig;
    const r1: u32 = r0 << hi_shift;
    const q1: u32 = r1 / m_sig;
    const rem: u32 = r1 - q1 * m_sig;
    var sig: u32 = (q0 << hi_shift) + q1;
    const twice_rem: u32 = rem << 1;
    if (twice_rem > m_sig or (twice_rem == m_sig and (sig & 1) != 0)) {
        sig += 1;
    }
    const exp_f32: u32 = (151 - @as(u32, hi_shift)) - e;
    return @bitCast((exp_f32 << 23) | (sig & 0x7fffff));
}

pub fn quantI8(x: f32, inv: f32) i8 {
    return roundEvenClamp127(x * inv);
}

fn roundEvenClamp127(x_in: f32) i8 {
    if (std.math.isNan(x_in)) return 0;
    if (!std.math.isFinite(x_in)) return if (x_in > 0.0) 127 else -127;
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

/// Exact normalized Sylvester FWHT-256 matching `fwht256_vec4` in `qsa_prep_kv8.comp`.
pub fn fwht256(x: *const [256]f32, out: *[256]f32) void {
    var v: [256]f32 = x.*;
    // Order: stride 128, 64, 32, 16, 8, 4, 2, 1 (exact butterfly order as GPU shader)
    var s: usize = 128;
    while (s >= 1) : (s >>= 1) {
        var i: usize = 0;
        while (i < 256) : (i += s * 2) {
            for (0..s) |j| {
                const a = v[i + j];
                const b = v[i + j + s];
                v[i + j] = a + b;
                v[i + j + s] = a - b;
            }
        }
        if (s == 1) break;
    }
    for (0..256) |i| out[i] = v[i] * 0.0625;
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
        const inv: f32 = invScale(h);
        for (0..8) |g| {
            const q0: u8 = @bitCast(quantI8(x[b * 32 + g * 4 + 0], inv));
            const q1: u8 = @bitCast(quantI8(x[b * 32 + g * 4 + 1], inv));
            const q2: u8 = @bitCast(quantI8(x[b * 32 + g * 4 + 2], inv));
            const q3: u8 = @bitCast(quantI8(x[b * 32 + g * 4 + 3], inv));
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

pub fn quantHeadG8(x: *const [256]f32, out: *[KV8_G8_STRIDE_U32]u32) void {
    var sc16: [32]u16 = undefined;
    for (0..32) |b| {
        var mx: f32 = 0.0;
        for (0..8) |i| {
            const a = @abs(x[b * 8 + i]);
            if (a > mx) mx = a;
        }
        const h = f32ToF16Pos(mx);
        sc16[b] = h;
        const inv: f32 = invScale(h);
        for (0..2) |g| {
            const q0: u8 = @bitCast(quantI8(x[b * 8 + g * 4 + 0], inv));
            const q1: u8 = @bitCast(quantI8(x[b * 8 + g * 4 + 1], inv));
            const q2: u8 = @bitCast(quantI8(x[b * 8 + g * 4 + 2], inv));
            const q3: u8 = @bitCast(quantI8(x[b * 8 + g * 4 + 3], inv));
            out[b * 2 + g] = @as(u32, q0) | (@as(u32, q1) << 8) | (@as(u32, q2) << 16) | (@as(u32, q3) << 24);
        }
    }
    for (0..16) |p| {
        out[64 + p] = @as(u32, sc16[p * 2]) | (@as(u32, sc16[p * 2 + 1]) << 16);
    }
}

pub fn dequantHeadG8(in: *const [KV8_G8_STRIDE_U32]u32, out: *[256]f32) void {
    for (0..32) |b| {
        const sw = in[64 + (b >> 1)];
        const h: u16 = if ((b & 1) != 0) @truncate(sw >> 16) else @truncate(sw & 0xffff);
        const s = f16PosToF32(h) * KV8_INV_127;
        for (0..2) |g| {
            const w = in[b * 2 + g];
            const b0: i8 = @bitCast(@as(u8, @truncate(w)));
            const b1: i8 = @bitCast(@as(u8, @truncate(w >> 8)));
            const b2: i8 = @bitCast(@as(u8, @truncate(w >> 16)));
            const b3: i8 = @bitCast(@as(u8, @truncate(w >> 24)));
            out[b * 8 + g * 4 + 0] = @as(f32, @floatFromInt(b0)) * s;
            out[b * 8 + g * 4 + 1] = @as(f32, @floatFromInt(b1)) * s;
            out[b * 8 + g * 4 + 2] = @as(f32, @floatFromInt(b2)) * s;
            out[b * 8 + g * 4 + 3] = @as(f32, @floatFromInt(b3)) * s;
        }
    }
}

test "kv8 scale boundaries, quiet blocks, outliers, FWHT-256, g=8, and Kv8Config invariants" {
    try std.testing.expectEqual(@as(u16, 0), f32ToF16Pos(0.0));
    try std.testing.expectEqual(@as(u16, 0), f32ToF16Pos(6.0e-5));
    try std.testing.expectEqual(@as(u16, 0x0400), f32ToF16Pos(6.103515625e-5));
    try std.testing.expectEqual(@as(f32, 6.103515625e-5), f16PosToF32(0x0400));
    try std.testing.expectEqual(@as(u16, 0x7bff), f32ToF16Pos(65504.0));
    try std.testing.expectEqual(@as(u16, 0x7bff), f32ToF16Pos(1.0e9));
    try std.testing.expectEqual(@as(u16, 0), f32ToF16Pos(std.math.nan(f32)));

    // Exhaustive 0-ULP verification of pure-integer invScale(h) across all 30,721 valid KV8 FP16 scales
    try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(invScale(0))));
    var h_sc: u32 = 0x0400;
    while (h_sc <= 0x7bff) : (h_sc += 1) {
        const h16: u16 = @intCast(h_sc);
        const ref: f32 = 127.0 / f16PosToF32(h16);
        try std.testing.expectEqual(@as(u32, @bitCast(ref)), @as(u32, @bitCast(invScale(h16))));
    }
    const h_tie = f32ToF16Pos(3.1875);
    try std.testing.expectEqual(@as(i8, -63), quantI8(-1.59375, invScale(h_tie)));
    try std.testing.expectEqual(@as(i8, 64), quantI8(1.1640625, invScale(f32ToF16Pos(2.328125))));
    try std.testing.expectEqual(@as(i8, 0), quantI8(std.math.nan(f32), invScale(h_tie)));

    // Config parsing & specU32 invariants
    const c_off = Kv8Config.parse(null, "1", "1", "16", "128");
    try std.testing.expect(!c_off.enabled and c_off.specU32() == 0 and c_off.bytesPerToken() == BF16_BYTES_PER_TOKEN);
    const c_base = Kv8Config.parse("1", null, null, null, null);
    try std.testing.expect(c_base.enabled and c_base.specU32() == 0 and c_base.bytesPerToken() == KV8_BYTES_PER_TOKEN);
    const c_v = Kv8Config.parse("v", "1", "1", "16", "128");
    try std.testing.expect(c_v.enabled and c_v.k_bf16 and !c_v.k_rot and !c_v.k_g8);
    try std.testing.expectEqual(@as(u32, 11 * 2 * (512 + 272)), c_v.bytesPerToken()); // 17,248 B/tok (-23.4375%)
    try std.testing.expectEqual(@as(usize, 0), c_v.kFpPrefixBytes(2));
    try std.testing.expectEqual(@as(usize, (16 + 256) * 2 * 512), c_v.vFpPrefixBytes(2));
    const c_g8 = Kv8Config.parse("1", null, "1", null, null);
    try std.testing.expectEqual(@as(u32, 11 * 2 * (320 + 272)), c_g8.bytesPerToken()); // 13,024 B/tok (-42.1875%)
    const c_rot = Kv8Config.parse("1", "1", null, "16", "128");
    try std.testing.expect(c_rot.k_rot and c_rot.sink_n == 16 and c_rot.recent_w == 128 and c_rot.ringW() == 256);

    // FWHT-256 orthogonality (H^2 = I, L2 norm conservation) and exact spike dispersion:
    // 1. Pure impulse: a 50.0 spike at index 17 disperses uniformly to |H*spike[i]| == 50.0 / 16.0 == 3.125.
    var spike: [256]f32 = @splat(0.0);
    spike[17] = 50.0;
    var h_spike: [256]f32 = undefined;
    fwht256(&spike, &h_spike);
    for (0..256) |i| {
        try std.testing.expect(@abs(@abs(h_spike[i]) - 3.125) < 1e-6);
    }

    // 2. Composite vector: sin(i*0.37) (max |H*sin| = 6.712) + 50.0 spike (max 3.125) -> max |Hx| = 9.655 < 50.0 * 0.20.
    var x: [256]f32 = @splat(0.0);
    for (0..256) |i| x[i] = @sin(@as(f32, @floatFromInt(i)) * 0.37);
    x[17] = 50.0;
    var hx: [256]f32 = undefined;
    var hhx: [256]f32 = undefined;
    fwht256(&x, &hx);
    fwht256(&hx, &hhx);
    var max_inv_err: f32 = 0.0;
    var max_hx: f32 = 0.0;
    var norm2_x: f64 = 0.0;
    var norm2_hx: f64 = 0.0;
    for (0..256) |i| {
        max_inv_err = @max(max_inv_err, @abs(hhx[i] - x[i]));
        max_hx = @max(max_hx, @abs(hx[i]));
        norm2_x += @as(f64, x[i]) * @as(f64, x[i]);
        norm2_hx += @as(f64, hx[i]) * @as(f64, hx[i]);
    }
    try std.testing.expect(max_inv_err < 1e-4);
    try std.testing.expect(@abs(norm2_hx - norm2_x) / norm2_x < 1e-5);
    try std.testing.expect(max_hx < 50.0 * 0.20); // >5x peak reduction (actual 9.655 vs 50.0)

    // Both K_ROT (FWHT-256 + g=32) and K_G8 (g=8) cut quantization MSE dramatically vs baseline g=32
    var q32: [KV8_STRIDE_U32]u32 = undefined;
    var y32: [256]f32 = undefined;
    var qrot: [KV8_STRIDE_U32]u32 = undefined;
    var yrot: [256]f32 = undefined;
    var q8: [KV8_G8_STRIDE_U32]u32 = undefined;
    var y8: [256]f32 = undefined;
    quantHead(&x, &q32);
    dequantHead(&q32, &y32);
    quantHead(&hx, &qrot);
    dequantHead(&qrot, &yrot);
    quantHeadG8(&x, &q8);
    dequantHeadG8(&q8, &y8);
    var e32: f64 = 0;
    var erot: f64 = 0;
    var e8: f64 = 0;
    for (0..256) |i| {
        const d32: f64 = y32[i] - x[i];
        const drot: f64 = yrot[i] - hx[i];
        const d8: f64 = y8[i] - x[i];
        e32 += d32 * d32;
        erot += drot * drot;
        e8 += d8 * d8;
    }
    try std.testing.expect(erot < e32 * 0.15); // actual ratio ~0.0604 (>16x lower MSE)
    try std.testing.expect(e8 < e32 * 0.5); // actual ratio ~0.1638 (>6x lower MSE)
}
