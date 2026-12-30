//! Optional pre-packed 4-bit body: TF_VK_Q4_PREPACK=<file.safetensors> gives, for any dense matrix the engine
//! would quantize to 4 bits at load, its codes, scales and mins directly, so the engine copies them instead of
//! re-deriving them from BF16. Matrices missing from the file are quantized at load as before.
//!
//! For a body tensor `N` of shape [n, k] (k a multiple of 64), the file holds three tensors:
//!   `N.q4`    U8   [n, k/2]   byte j of a row: column 2j in the low nibble, column 2j+1 in the high nibble
//!   `N.scale` BF16 [n, k/64]  per group of 64 consecutive columns of a row
//!   `N.min`   BF16 [n, k/64]
//! and the weight the phone computes with is min + code * scale (f32). Rows are in the body tensor's own order;
//! the engine applies its own reorderings (the stream interleave of input_mix_weight_up) after reading.
//! Every `.q4` tensor in the file must be used, or engine open fails: a misspelled name is never silently ignored.
const std = @import("std");

pub const Error = error{ OpenFailed, ReadFailed, BadHeader, BadShape, UnsupportedDtype, Incomplete, UnusedTensors };

const Ent = struct { off: u64, len: u64 };

pub const Q4Prepack = struct {
    fd: std.c.fd_t,
    data_off: u64,
    parsed: std.json.Parsed(std.json.Value),
    n_q4: u32 = 0,
    n_used: u32 = 0,

    pub fn open(a: std.mem.Allocator, path: [:0]const u8) !Q4Prepack {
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
        errdefer parsed.deinit();
        if (parsed.value != .object) return Error.BadHeader;
        var n_q4: u32 = 0;
        var it = parsed.value.object.iterator();
        while (it.next()) |kv| {
            if (std.mem.endsWith(u8, kv.key_ptr.*, ".q4")) n_q4 += 1;
        }
        return .{ .fd = fd, .data_off = 8 + hlen, .parsed = parsed, .n_q4 = n_q4 };
    }

    pub fn deinit(self: *Q4Prepack) void {
        self.parsed.deinit();
        _ = std.c.close(self.fd);
    }

    /// Fails unless every `.q4` tensor in the file was used by a load.
    pub fn checkAllUsed(self: *const Q4Prepack) !void {
        if (self.n_used != self.n_q4) return Error.UnusedTensors;
    }

    /// True when the file holds `name` (all three parts, right dtypes and shapes for [n, k]). A partial or
    /// mis-shaped entry is an error, not an absence.
    pub fn has(self: *const Q4Prepack, name: []const u8, n: u32, k: u32) !bool {
        var nb: [256]u8 = undefined;
        const q_name = std.fmt.bufPrint(&nb, "{s}.q4", .{name}) catch return Error.BadHeader;
        const have_q = self.parsed.value.object.get(q_name) != null;
        var nb2: [256]u8 = undefined;
        var nb3: [256]u8 = undefined;
        const s_name = std.fmt.bufPrint(&nb2, "{s}.scale", .{name}) catch return Error.BadHeader;
        const m_name = std.fmt.bufPrint(&nb3, "{s}.min", .{name}) catch return Error.BadHeader;
        const have_s = self.parsed.value.object.get(s_name) != null;
        const have_m = self.parsed.value.object.get(m_name) != null;
        if (!have_q and !have_s and !have_m) return false;
        if (!(have_q and have_s and have_m)) return Error.Incomplete;
        if (k % 64 != 0) return Error.BadShape;
        _ = try self.entry(q_name, "U8", n, k / 2, 1);
        _ = try self.entry(s_name, "BF16", n, k / 64, 2);
        _ = try self.entry(m_name, "BF16", n, k / 64, 2);
        return true;
    }

    /// Copy rows [row0, row0 + take) of `name` (shape [n, k]) into the given slices: w gets take*k/2 bytes,
    /// sc and mn get take*k/64 BF16 values each. Call `has` first.
    pub fn readRows(self: *Q4Prepack, name: []const u8, n: u32, k: u32, row0: usize, take: usize, w: []u8, sc: []u16, mn: []u16) !void {
        var nb: [256]u8 = undefined;
        const gpr: usize = k / 64;
        const rb: usize = k / 2;
        if (row0 + take > n or w.len != take * rb or sc.len != take * gpr or mn.len != take * gpr) return Error.BadShape;
        const eq = try self.entry(std.fmt.bufPrint(&nb, "{s}.q4", .{name}) catch return Error.BadHeader, "U8", n, k / 2, 1);
        if (!preadAll(self.fd, w, self.data_off + eq.off + row0 * rb)) return Error.ReadFailed;
        const es = try self.entry(std.fmt.bufPrint(&nb, "{s}.scale", .{name}) catch return Error.BadHeader, "BF16", n, k / 64, 2);
        if (!preadAll(self.fd, std.mem.sliceAsBytes(sc), self.data_off + es.off + row0 * gpr * 2)) return Error.ReadFailed;
        const em = try self.entry(std.fmt.bufPrint(&nb, "{s}.min", .{name}) catch return Error.BadHeader, "BF16", n, k / 64, 2);
        if (!preadAll(self.fd, std.mem.sliceAsBytes(mn), self.data_off + em.off + row0 * gpr * 2)) return Error.ReadFailed;
    }

    /// Count `name` as used (once per tensor, after its last readRows).
    pub fn markUsed(self: *Q4Prepack) void {
        self.n_used += 1;
    }

    fn entry(self: *const Q4Prepack, name: []const u8, dtype: []const u8, d0: usize, d1: usize, esz: usize) !Ent {
        const ent = self.parsed.value.object.get(name) orelse return Error.Incomplete;
        if (ent != .object) return Error.BadHeader;
        const dt = ent.object.get("dtype") orelse return Error.BadHeader;
        const shape = ent.object.get("shape") orelse return Error.BadHeader;
        const offs = ent.object.get("data_offsets") orelse return Error.BadHeader;
        if (dt != .string or shape != .array or offs != .array or offs.array.items.len != 2) return Error.BadHeader;
        if (!std.mem.eql(u8, dt.string, dtype)) return Error.UnsupportedDtype;
        if (shape.array.items.len != 2) return Error.BadShape;
        const s0 = shape.array.items[0];
        const s1 = shape.array.items[1];
        const o0v = offs.array.items[0];
        const o1v = offs.array.items[1];
        if (s0 != .integer or s1 != .integer or o0v != .integer or o1v != .integer) return Error.BadHeader;
        if (s0.integer < 0 or s1.integer < 0 or o0v.integer < 0 or o1v.integer < o0v.integer) return Error.BadHeader;
        if (@as(usize, @intCast(s0.integer)) != d0 or @as(usize, @intCast(s1.integer)) != d1) return Error.BadShape;
        const o0: u64 = @intCast(o0v.integer);
        const o1: u64 = @intCast(o1v.integer);
        if (o1 - o0 != d0 * d1 * esz) return Error.BadShape;
        return .{ .off = o0, .len = o1 - o0 };
    }
};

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

fn writeTestFile(path: [:0]const u8, hdr: []const u8, data: []const u8) !void {
    const fd = std.c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    try std.testing.expect(fd >= 0);
    defer _ = std.c.close(fd);
    var lb: [8]u8 = undefined;
    std.mem.writeInt(u64, &lb, hdr.len, .little);
    try std.testing.expectEqual(@as(isize, 8), std.c.write(fd, &lb, 8));
    try std.testing.expectEqual(@as(isize, @intCast(hdr.len)), std.c.write(fd, hdr.ptr, hdr.len));
    try std.testing.expectEqual(@as(isize, @intCast(data.len)), std.c.write(fd, data.ptr, data.len));
}

test "prepack: rows read back, absent name reported, unused tensors caught" {
    const a = std.testing.allocator;
    // One tensor "w" of shape [2, 64]: q4 [2, 32] (64 B), scale [2, 1] (4 B), min [2, 1] (4 B).
    const hdr = "{\"w.q4\":{\"dtype\":\"U8\",\"shape\":[2,32],\"data_offsets\":[0,64]}," ++
        "\"w.scale\":{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[64,68]}," ++
        "\"w.min\":{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[68,72]}}";
    var data: [72]u8 = undefined;
    for (0..64) |i| data[i] = @intCast(i);
    std.mem.writeInt(u16, data[64..66], 0x3f80, .little);
    std.mem.writeInt(u16, data[66..68], 0x4000, .little);
    std.mem.writeInt(u16, data[68..70], 0xbf80, .little);
    std.mem.writeInt(u16, data[70..72], 0xc000, .little);
    const path = "/tmp/tf_q4_prepack_test.safetensors";
    try writeTestFile(path, hdr, &data);
    defer _ = std.c.unlink(path);
    var pp = try Q4Prepack.open(a, path);
    defer pp.deinit();
    try std.testing.expect(try pp.has("w", 2, 64));
    try std.testing.expect(!(try pp.has("x", 2, 64)));
    try std.testing.expectError(Error.BadShape, pp.has("w", 3, 64));
    var w: [32]u8 = undefined;
    var sc: [1]u16 = undefined;
    var mn: [1]u16 = undefined;
    try pp.readRows("w", 2, 64, 1, 1, &w, &sc, &mn);
    try std.testing.expectEqual(@as(u8, 32), w[0]);
    try std.testing.expectEqual(@as(u8, 63), w[31]);
    try std.testing.expectEqual(@as(u16, 0x4000), sc[0]);
    try std.testing.expectEqual(@as(u16, 0xc000), mn[0]);
    try std.testing.expectError(Error.UnusedTensors, pp.checkAllUsed());
    pp.markUsed();
    try pp.checkAllUsed();
}

test "prepack: a partial entry is an error" {
    const a = std.testing.allocator;
    const hdr = "{\"w.q4\":{\"dtype\":\"U8\",\"shape\":[1,32],\"data_offsets\":[0,32]}}";
    var data: [32]u8 = @splat(0);
    const path = "/tmp/tf_q4_prepack_test2.safetensors";
    try writeTestFile(path, hdr, &data);
    defer _ = std.c.unlink(path);
    var pp = try Q4Prepack.open(a, path);
    defer pp.deinit();
    try std.testing.expectError(Error.Incomplete, pp.has("w", 1, 64));
}
