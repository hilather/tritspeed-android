//! Optional router replacement: TF_VK_ROUTER_OVERRIDE=<file.safetensors> swaps the routed-expert router
//! (`model.language_model.layers.{L}.mlp.gate.weight`, [experts, hidden]) of any layer the file holds.
//! Layers missing from the file keep the model folder's router. F32 and BF16 tensors are accepted; F32 is
//! rounded to BF16 (nearest, ties to even), the precision the router kernels read.
const std = @import("std");

pub const Error = error{ OpenFailed, ReadFailed, BadHeader, BadShape, UnsupportedDtype };

pub const RouterOverride = struct {
    fd: std.c.fd_t,
    data_off: u64,
    parsed: std.json.Parsed(std.json.Value),
    n_layers_found: u32 = 0,

    pub fn open(a: std.mem.Allocator, path: [:0]const u8) !RouterOverride {
        const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY });
        if (fd < 0) return Error.OpenFailed;
        errdefer _ = std.c.close(fd);
        var lb: [8]u8 = undefined;
        if (!preadAll(fd, &lb, 0)) return Error.ReadFailed;
        const hlen = std.mem.readInt(u64, &lb, .little);
        if (hlen == 0 or hlen > 64 * 1024 * 1024) return Error.BadHeader;
        const hb = try a.alloc(u8, @intCast(hlen));
        defer a.free(hb);
        if (!preadAll(fd, hb, 8)) return Error.ReadFailed;
        const parsed = std.json.parseFromSlice(std.json.Value, a, hb, .{ .allocate = .alloc_always }) catch return Error.BadHeader;
        if (parsed.value != .object) {
            parsed.deinit();
            return Error.BadHeader;
        }
        return .{ .fd = fd, .data_off = 8 + hlen, .parsed = parsed };
    }

    pub fn deinit(self: *RouterOverride) void {
        self.parsed.deinit();
        _ = std.c.close(self.fd);
    }

    pub fn has(self: *const RouterOverride, L: usize) bool {
        var nb: [96]u8 = undefined;
        const name = std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.gate.weight", .{L}) catch return false;
        return self.parsed.value.object.get(name) != null;
    }

    /// Fills `out` (experts*hidden BF16 values) with layer L's router if the file has it. Returns false when absent.
    pub fn layerBf16(self: *RouterOverride, a: std.mem.Allocator, L: usize, experts: usize, hidden: usize, out: []u16) !bool {
        var nb: [96]u8 = undefined;
        const name = std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.gate.weight", .{L}) catch return Error.BadHeader;
        const ent = self.parsed.value.object.get(name) orelse return false;
        if (ent != .object) return Error.BadHeader;
        const dt = ent.object.get("dtype") orelse return Error.BadHeader;
        const shape = ent.object.get("shape") orelse return Error.BadHeader;
        const offs = ent.object.get("data_offsets") orelse return Error.BadHeader;
        if (dt != .string or shape != .array or offs != .array or offs.array.items.len != 2) return Error.BadHeader;
        if (shape.array.items.len != 2) return Error.BadShape;
        const s0 = shape.array.items[0];
        const s1 = shape.array.items[1];
        if (s0 != .integer or s1 != .integer) return Error.BadShape;
        if (@as(usize, @intCast(s0.integer)) != experts or @as(usize, @intCast(s1.integer)) != hidden) return Error.BadShape;
        const n = experts * hidden;
        if (out.len != n) return Error.BadShape;
        const o0: u64 = @intCast(offs.array.items[0].integer);
        const o1: u64 = @intCast(offs.array.items[1].integer);
        if (std.mem.eql(u8, dt.string, "F32")) {
            if (o1 - o0 != n * 4) return Error.BadShape;
            const buf = try a.alloc(u8, n * 4);
            defer a.free(buf);
            if (!preadAll(self.fd, buf, self.data_off + o0)) return Error.ReadFailed;
            for (0..n) |i| out[i] = f32ToBf16(@bitCast(std.mem.readInt(u32, buf[i * 4 ..][0..4], .little)));
        } else if (std.mem.eql(u8, dt.string, "BF16")) {
            if (o1 - o0 != n * 2) return Error.BadShape;
            if (!preadAll(self.fd, std.mem.sliceAsBytes(out), self.data_off + o0)) return Error.ReadFailed;
        } else return Error.UnsupportedDtype;
        self.n_layers_found += 1;
        return true;
    }
};

/// Round-to-nearest-even F32 -> BF16 (NaN kept quiet).
pub fn f32ToBf16(v: f32) u16 {
    const u: u32 = @bitCast(v);
    if ((u & 0x7f80_0000) == 0x7f80_0000 and (u & 0x007f_ffff) != 0) return @intCast((u >> 16) | 0x40);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% (0x7fff + lsb)) >> 16);
}

fn preadAll(fd: std.c.fd_t, dst: []u8, off: u64) bool {
    var done: usize = 0;
    while (done < dst.len) {
        const n = std.c.pread(fd, dst.ptr + done, dst.len - done, @intCast(off + done));
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return false;
        }
        if (n == 0) return false;
        done += @intCast(n);
    }
    return true;
}

test "f32 to bf16 rounds to nearest even" {
    try std.testing.expectEqual(@as(u16, 0x3f80), f32ToBf16(1.0));
    try std.testing.expectEqual(@as(u16, 0x3f80), f32ToBf16(@bitCast(@as(u32, 0x3f80_8000)))); // tie, even stays
    try std.testing.expectEqual(@as(u16, 0x3f82), f32ToBf16(@bitCast(@as(u32, 0x3f81_8000)))); // tie, odd rounds up
    try std.testing.expectEqual(@as(u16, 0x3f81), f32ToBf16(@bitCast(@as(u32, 0x3f80_8001))));
    try std.testing.expectEqual(@as(u16, 0xbf80), f32ToBf16(-1.0));
}

test "override file: F32 layer is read and converted, absent layer reported" {
    const a = std.testing.allocator;
    const hdr = "{\"model.language_model.layers.3.mlp.gate.weight\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]}}";
    var buf: [8 + hdr.len + 16]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
    @memcpy(buf[8..][0..hdr.len], hdr);
    const vals = [_]f32{ 1.0, -2.0, 0.5, 3.0 };
    for (vals, 0..) |v, i| std.mem.writeInt(u32, buf[8 + hdr.len + i * 4 ..][0..4], @bitCast(v), .little);
    const path = "/tmp/tf_router_override_test.safetensors";
    {
        const fd = std.c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        try std.testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        try std.testing.expectEqual(@as(isize, buf.len), std.c.write(fd, &buf, buf.len));
    }
    defer _ = std.c.unlink(path);
    var ro = try RouterOverride.open(a, path);
    defer ro.deinit();
    var out: [4]u16 = undefined;
    try std.testing.expect(try ro.layerBf16(a, 3, 2, 2, &out));
    try std.testing.expectEqualSlices(u16, &[_]u16{ 0x3f80, 0xc000, 0x3f00, 0x4040 }, &out);
    try std.testing.expect(!(try ro.layerBf16(a, 4, 2, 2, &out)));
    try std.testing.expect(ro.has(3) and !ro.has(4));
    try std.testing.expectError(Error.BadShape, ro.layerBf16(a, 3, 4, 1, &out));
}
