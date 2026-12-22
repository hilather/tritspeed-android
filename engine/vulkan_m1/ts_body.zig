//! body_ts.bin (TFVTSBD1): full-ternary dense body + head pack for the Vulkan phone engine.
//!
//! Packed by scripts/ts_body_pack.py from Stage 2 P953/P2731 planes (`pack_planes_g256`).
//! Layout, little-endian:
//!
//!   header, 4096 bytes:
//!     0    magic "TFVTSBD1"
//!     8    u32 version (1)
//!     12   u32 alignment (4096)
//!     16   u32 n_signs              (number of distinct rotation sign vectors, e.g. 3 for B=256/512/2048)
//!     20   u32 n_matrices           (number of dense matrices stored)
//!     24   u64 signs_off            (offset of sign table: n_signs * 24 bytes)
//!     32   u64 index_off            (offset of matrix index: n_matrices * 80 bytes)
//!     40   u64 names_off            (offset of UTF-8 tensor names blob)
//!     48   u64 names_bytes          (byte length of tensor names blob)
//!     56   u64 data_off             (alignment-rounded start of weight & special-row payload)
//!     64   u64 file_bytes           (exact total file size)
//!     72   u8  source_sha256[32]    (sha256 of source planes file, or zeros)
//!     104..4096 reserved zero
//!
//!   sign table at signs_off (n_signs * 24 bytes):
//!     0    u32 block_size           (power of 2 in [128, 2048]: 256, 512, or 2048)
//!     4    u32 seed                 (informational seed, e.g. 606/505/404)
//!     8    u64 data_off             (offset of block_size i8 bytes, each +1 or -1)
//!     16   u64 reserved             (0)
//!
//!   matrix index at index_off (n_matrices * 80 bytes):
//!     0    u32 name_off             (offset within names blob)
//!     4    u32 name_len             (UTF-8 byte length)
//!     8    u32 rows                 (output dimension Out)
//!     12   u32 cols                 (input dimension In, multiple of 128)
//!     16   u32 rot_block            (Hadamard block size B, 0 if unrotated)
//!     20   u32 rot_seed             (informational)
//!     24   u32 rot_sign_idx         (index into sign table, 0xFFFFFFFF if unrotated)
//!     28   u8  gear                 (0 = P953, 1 = P2731)
//!     29   u8  special_gear         (0xFF = none, 1 = P2731)
//!     30   u16 flags                (0 = standard row-major)
//!     32   u64 data_off             (aligned offset of primary matrix blocks)
//!     40   u64 data_bytes           (rows * (cols/128) * gear.blockBytes())
//!     48   u32 special_count        (number of mixed-gear override rows, e.g. 276 for lm_head)
//!     52   u32 reserved             (0)
//!     56   u64 special_ids_off      (offset of special_count u32 row indices, 0 if special_count == 0)
//!     64   u64 special_data_off     (offset of special_count rows in special_gear, 0 if special_count == 0)
//!     72   u64 special_data_bytes   (special_count * (cols/128) * special_gear.blockBytes())
//!
//!   Block layout (reuses routed-expert ptq 128-weight planes, 28 bytes = 7 u32 words per plane):
//!     - P953  (84 bytes / 128 weights): 3 planes back-to-back, weights 9/5/3, fp16 scale s in plane 0 bytes 26..27.
//!     - P2731 (112 bytes / 128 weights): 4 planes back-to-back, weights 27/9/3/1, fp16 scale s in plane 0 bytes 26..27.

const std = @import("std");

pub const magic = "TFVTSBD1".*;
pub const version: u32 = 1;
pub const header_bytes: usize = 4096;
pub const sign_entry_bytes: usize = 24;
pub const matrix_entry_bytes: usize = 80;
pub const no_special_gear: u8 = 0xFF;
pub const no_rot_sign: u32 = 0xFFFF_FFFF;

pub const Gear = enum(u8) {
    p953 = 0,
    p2731 = 1,

    pub fn planes(g: Gear) usize {
        return switch (g) {
            .p953 => 3,
            .p2731 => 4,
        };
    }

    pub fn blockBytes(g: Gear) usize {
        return g.planes() * 28;
    }

    pub fn rowBytes(g: Gear, cols: u32) usize {
        std.debug.assert(cols % 128 == 0);
        return (@as(usize, cols) / 128) * g.blockBytes();
    }
};

pub const Header = struct {
    alignment: u32,
    n_signs: u32,
    n_matrices: u32,
    signs_off: u64,
    index_off: u64,
    names_off: u64,
    names_bytes: u64,
    data_off: u64,
    file_bytes: u64,
    source_sha256: [32]u8,
};

pub const SignEntry = struct {
    block_size: u32,
    seed: u32,
    data_off: u64,
};

pub const MatrixEntry = struct {
    name_off: u32,
    name_len: u32,
    rows: u32,
    cols: u32,
    rot_block: u32,
    rot_seed: u32,
    rot_sign_idx: u32,
    gear: Gear,
    special_gear: ?Gear,
    flags: u16,
    data_off: u64,
    data_bytes: u64,
    special_count: u32,
    special_ids_off: u64,
    special_data_off: u64,
    special_data_bytes: u64,
};

pub const Error = error{
    BadMagic,
    BadVersion,
    BadHeader,
    BadSignTable,
    BadIndex,
    ShortRead,
    OpenFailed,
    ReadFailed,
    SeekFailed,
    OutOfMemory,
};

fn rd16(b: []const u8, at: usize) u16 {
    return std.mem.readInt(u16, b[at..][0..2], .little);
}
fn rd32(b: []const u8, at: usize) u32 {
    return std.mem.readInt(u32, b[at..][0..4], .little);
}
fn rd64(b: []const u8, at: usize) u64 {
    return std.mem.readInt(u64, b[at..][0..8], .little);
}

fn inRange(off: u64, len: u64, limit: u64) bool {
    return off <= limit and len <= limit - off;
}

pub fn parseHeader(b: []const u8, file_bytes: u64) Error!Header {
    if (b.len < header_bytes) return error.ShortRead;
    if (!std.mem.eql(u8, b[0..8], &magic)) return error.BadMagic;
    if (rd32(b, 8) != version) return error.BadVersion;
    const h: Header = .{
        .alignment = rd32(b, 12),
        .n_signs = rd32(b, 16),
        .n_matrices = rd32(b, 20),
        .signs_off = rd64(b, 24),
        .index_off = rd64(b, 32),
        .names_off = rd64(b, 40),
        .names_bytes = rd64(b, 48),
        .data_off = rd64(b, 56),
        .file_bytes = rd64(b, 64),
        .source_sha256 = b[72..104].*,
    };
    if (h.alignment == 0 or h.alignment % 4096 != 0) return error.BadHeader;
    if (h.n_matrices == 0) return error.BadHeader;
    if (h.file_bytes != file_bytes) return error.BadHeader;
    const signs_bytes = std.math.mul(u64, h.n_signs, sign_entry_bytes) catch return error.BadHeader;
    const index_bytes = std.math.mul(u64, h.n_matrices, matrix_entry_bytes) catch return error.BadHeader;
    if (h.signs_off < header_bytes or !inRange(h.signs_off, signs_bytes, h.data_off)) return error.BadHeader;
    if (h.index_off < header_bytes or !inRange(h.index_off, index_bytes, h.data_off)) return error.BadHeader;
    if (h.names_off < header_bytes or !inRange(h.names_off, h.names_bytes, h.data_off)) return error.BadHeader;
    if (h.data_off % h.alignment != 0 or h.data_off > h.file_bytes) return error.BadHeader;
    return h;
}

pub fn parseSignEntry(h: *const Header, buf: []const u8, i: usize) Error!SignEntry {
    const at = i * sign_entry_bytes;
    if (at + sign_entry_bytes > buf.len) return error.BadSignTable;
    const e: SignEntry = .{
        .block_size = rd32(buf, at),
        .seed = rd32(buf, at + 4),
        .data_off = rd64(buf, at + 8),
    };
    if (rd64(buf, at + 16) != 0) return error.BadSignTable;
    if (e.block_size < 128 or e.block_size > 2048 or (e.block_size & (e.block_size - 1)) != 0) return error.BadSignTable;
    if (e.data_off < header_bytes or !inRange(e.data_off, e.block_size, h.data_off)) return error.BadSignTable;
    return e;
}

pub fn parseMatrixEntry(h: *const Header, signs: []const SignEntry, buf: []const u8, i: usize) Error!MatrixEntry {
    const at = i * matrix_entry_bytes;
    if (at + matrix_entry_bytes > buf.len) return error.BadIndex;
    const gear = std.enums.fromInt(Gear, buf[at + 28]) orelse return error.BadIndex;
    const sp_raw = buf[at + 29];
    const sp_gear: ?Gear = if (sp_raw == no_special_gear) null else (std.enums.fromInt(Gear, sp_raw) orelse return error.BadIndex);
    const e: MatrixEntry = .{
        .name_off = rd32(buf, at),
        .name_len = rd32(buf, at + 4),
        .rows = rd32(buf, at + 8),
        .cols = rd32(buf, at + 12),
        .rot_block = rd32(buf, at + 16),
        .rot_seed = rd32(buf, at + 20),
        .rot_sign_idx = rd32(buf, at + 24),
        .gear = gear,
        .special_gear = sp_gear,
        .flags = rd16(buf, at + 30),
        .data_off = rd64(buf, at + 32),
        .data_bytes = rd64(buf, at + 40),
        .special_count = rd32(buf, at + 48),
        .special_ids_off = rd64(buf, at + 56),
        .special_data_off = rd64(buf, at + 64),
        .special_data_bytes = rd64(buf, at + 72),
    };
    if (rd32(buf, at + 52) != 0 or e.flags != 0) return error.BadIndex;
    if (e.name_len == 0 or !inRange(e.name_off, e.name_len, h.names_bytes)) return error.BadIndex;
    if (e.rows == 0 or e.cols == 0 or e.cols % 128 != 0) return error.BadIndex;
    if (e.rot_block == 0) {
        if (e.rot_sign_idx != no_rot_sign) return error.BadIndex;
    } else {
        if (e.rot_sign_idx >= signs.len) return error.BadIndex;
        if (signs[e.rot_sign_idx].block_size != e.rot_block) return error.BadIndex;
        if (e.cols % e.rot_block != 0) return error.BadIndex;
    }
    const want_bytes = std.math.mul(u64, e.rows, gear.rowBytes(e.cols)) catch return error.BadIndex;
    if (e.data_bytes != want_bytes) return error.BadIndex;
    if (e.data_off < h.data_off or !inRange(e.data_off, e.data_bytes, h.file_bytes)) return error.BadIndex;
    if (e.special_count == 0) {
        if (e.special_gear != null or e.special_ids_off != 0 or e.special_data_off != 0 or e.special_data_bytes != 0)
            return error.BadIndex;
    } else {
        const sg = e.special_gear orelse return error.BadIndex;
        if (e.special_count > e.rows) return error.BadIndex;
        const ids_bytes = std.math.mul(u64, e.special_count, 4) catch return error.BadIndex;
        const sp_bytes = std.math.mul(u64, e.special_count, sg.rowBytes(e.cols)) catch return error.BadIndex;
        if (e.special_data_bytes != sp_bytes) return error.BadIndex;
        if (e.special_ids_off < h.data_off or !inRange(e.special_ids_off, ids_bytes, h.file_bytes)) return error.BadIndex;
        if (e.special_data_off < h.data_off or !inRange(e.special_data_off, e.special_data_bytes, h.file_bytes)) return error.BadIndex;
    }
    return e;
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

pub const BodyPack = struct {
    a: std.mem.Allocator,
    fd: std.c.fd_t,
    hdr: Header,
    signs: []SignEntry,
    sign_data: [][]i8,
    matrices: []MatrixEntry,
    names: []u8,

    pub fn open(a: std.mem.Allocator, path: [*:0]const u8) Error!BodyPack {
        const fd = std.c.open(path, .{ .ACCMODE = .RDONLY });
        if (fd < 0) return error.OpenFailed;
        errdefer _ = std.c.close(fd);

        const end = std.c.lseek(fd, 0, std.c.SEEK.END);
        if (end < header_bytes) return error.ShortRead;
        const file_bytes: u64 = @intCast(end);

        var hbuf: [header_bytes]u8 = undefined;
        if (!preadAll(fd, &hbuf, 0)) return error.ReadFailed;
        const hdr = try parseHeader(&hbuf, file_bytes);

        const signs_raw = try a.alloc(u8, @as(usize, hdr.n_signs) * sign_entry_bytes);
        defer a.free(signs_raw);
        if (signs_raw.len > 0 and !preadAll(fd, signs_raw, hdr.signs_off)) return error.ReadFailed;

        const signs = try a.alloc(SignEntry, hdr.n_signs);
        errdefer a.free(signs);
        const sign_data = try a.alloc([]i8, hdr.n_signs);
        errdefer {
            for (sign_data) |s| if (s.len > 0) a.free(s);
            a.free(sign_data);
        }
        for (sign_data) |*s| s.* = &.{};

        for (0..hdr.n_signs) |i| {
            signs[i] = try parseSignEntry(&hdr, signs_raw, i);
            const sb = try a.alloc(i8, signs[i].block_size);
            sign_data[i] = sb;
            if (!preadAll(fd, std.mem.sliceAsBytes(sb), signs[i].data_off)) return error.ReadFailed;
            for (sb) |v| {
                if (v != 1 and v != -1) return error.BadSignTable;
            }
        }

        const idx_raw = try a.alloc(u8, @as(usize, hdr.n_matrices) * matrix_entry_bytes);
        defer a.free(idx_raw);
        if (!preadAll(fd, idx_raw, hdr.index_off)) return error.ReadFailed;

        const matrices = try a.alloc(MatrixEntry, hdr.n_matrices);
        errdefer a.free(matrices);
        for (0..hdr.n_matrices) |i| {
            matrices[i] = try parseMatrixEntry(&hdr, signs, idx_raw, i);
        }

        const names = try a.alloc(u8, @intCast(hdr.names_bytes));
        errdefer a.free(names);
        if (names.len > 0 and !preadAll(fd, names, hdr.names_off)) return error.ReadFailed;

        return .{
            .a = a,
            .fd = fd,
            .hdr = hdr,
            .signs = signs,
            .sign_data = sign_data,
            .matrices = matrices,
            .names = names,
        };
    }

    pub fn close(p: *BodyPack) void {
        if (p.fd >= 0) _ = std.c.close(p.fd);
        p.fd = -1;
        for (p.sign_data) |s| if (s.len > 0) p.a.free(s);
        p.a.free(p.sign_data);
        p.a.free(p.signs);
        p.a.free(p.matrices);
        p.a.free(p.names);
    }

    pub fn nameOf(p: *const BodyPack, e: *const MatrixEntry) []const u8 {
        return p.names[e.name_off..][0..e.name_len];
    }

    /// Look up matrix by HF safetensors name (`model.language_model.layers...` or `lm_head.weight`),
    /// also matching short `model.layers...` aliases if the pack used them.
    pub fn find(p: *const BodyPack, want: []const u8) ?*const MatrixEntry {
        for (p.matrices) |*m| {
            if (std.mem.eql(u8, p.nameOf(m), want)) return m;
        }
        const prefix = "model.language_model.";
        if (std.mem.startsWith(u8, want, prefix)) {
            var alt_buf: [256]u8 = undefined;
            const tail = want[prefix.len..];
            if ("model.".len + tail.len <= alt_buf.len) {
                @memcpy(alt_buf[0.."model.".len], "model.");
                @memcpy(alt_buf["model.".len..][0..tail.len], tail);
                const alt = alt_buf[0 .. "model.".len + tail.len];
                for (p.matrices) |*m| {
                    if (std.mem.eql(u8, p.nameOf(m), alt)) return m;
                }
            }
        }
        return null;
    }

    pub fn readRange(p: *const BodyPack, off: u64, dst: []u8) Error!void {
        if (!inRange(off, dst.len, p.hdr.file_bytes)) return error.ShortRead;
        if (!preadAll(p.fd, dst, off)) return error.ReadFailed;
    }
};

// ---------------------------------------------------------------- CPU decoders (for tests & TS_CHECK)

inline fn halfToF32(lo: u8, hi: u8) f32 {
    const bits: u16 = @as(u16, lo) | (@as(u16, hi) << 8);
    return @floatCast(@as(f16, @bitCast(bits)));
}

inline fn tritI32(q: u8, pow3: u8) i32 {
    const shifted: u8 = q *% pow3;
    const xi: i32 = @intCast((@as(u16, shifted) * 3) >> 8);
    return xi - 1;
}

/// Extract 128 trits in {-1, 0, +1} from one 28-byte ptq plane.
pub fn decodePtqPlaneTrits(blk28: []const u8, out: *[128]i32) void {
    std.debug.assert(blk28.len >= 28);
    const pow3 = [5]u8{ 1, 3, 9, 27, 81 };
    const Part = struct { first: usize, bytes: usize, digits: usize, base: usize };
    const parts = [3]Part{
        .{ .first = 0, .bytes = 16, .digits = 5, .base = 0 },
        .{ .first = 16, .bytes = 8, .digits = 5, .base = 80 },
        .{ .first = 24, .bytes = 2, .digits = 4, .base = 120 },
    };
    for (parts) |part| {
        for (0..part.digits) |n| {
            for (0..part.bytes) |m| {
                out[part.base + n * part.bytes + m] = tritI32(blk28[part.first + m], pow3[n]);
            }
        }
    }
}

/// Decode one 84-byte P953 block into 128 f32 weights: s * (9*t0 + 5*t1 + 3*t2).
pub fn decodeP953Block(blk84: []const u8, out: *[128]f32) void {
    std.debug.assert(blk84.len >= 84);
    const s = halfToF32(blk84[26], blk84[27]);
    var t0: [128]i32 = undefined;
    var t1: [128]i32 = undefined;
    var t2: [128]i32 = undefined;
    decodePtqPlaneTrits(blk84[0..28], &t0);
    decodePtqPlaneTrits(blk84[28..56], &t1);
    decodePtqPlaneTrits(blk84[56..84], &t2);
    for (0..128) |i| {
        const lv: f32 = @floatFromInt(9 * t0[i] + 5 * t1[i] + 3 * t2[i]);
        out[i] = lv * s;
    }
}

/// Decode one 112-byte P2731 block into 128 f32 weights: s * (27*t0 + 9*t1 + 3*t2 + t3).
pub fn decodeP2731Block(blk112: []const u8, out: *[128]f32) void {
    std.debug.assert(blk112.len >= 112);
    const s = halfToF32(blk112[26], blk112[27]);
    var t0: [128]i32 = undefined;
    var t1: [128]i32 = undefined;
    var t2: [128]i32 = undefined;
    var t3: [128]i32 = undefined;
    decodePtqPlaneTrits(blk112[0..28], &t0);
    decodePtqPlaneTrits(blk112[28..56], &t1);
    decodePtqPlaneTrits(blk112[56..84], &t2);
    decodePtqPlaneTrits(blk112[84..112], &t3);
    for (0..128) |i| {
        const lv: f32 = @floatFromInt(27 * t0[i] + 9 * t1[i] + 3 * t2[i] + t3[i]);
        out[i] = lv * s;
    }
}

/// CPU reference blockwise signed Walsh-Hadamard transform matching ts_rot_bf16.comp / ts_rot.comp.
pub fn fwhtRotateCpu(in_f32: []const f32, signs: []const i8, out_f32: []f32) void {
    const B = signs.len;
    std.debug.assert(in_f32.len == out_f32.len and B >= 128 and (B & (B - 1)) == 0 and in_f32.len % B == 0);
    const inv_sqrt_b: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(B)));
    var off: usize = 0;
    while (off < in_f32.len) : (off += B) {
        for (0..B) |i| out_f32[off + i] = in_f32[off + i] * @as(f32, @floatFromInt(signs[i]));
        var h: usize = 1;
        while (h < B) : (h <<= 1) {
            var i: usize = 0;
            while (i < B) : (i += h << 1) {
                for (0..h) |j| {
                    const a = out_f32[off + i + j];
                    const b = out_f32[off + i + j + h];
                    out_f32[off + i + j] = a + b;
                    out_f32[off + i + j + h] = a - b;
                }
            }
        }
        for (0..B) |i| out_f32[off + i] *= inv_sqrt_b;
    }
}

/// CPU dot product of one P953 or P2731 row against rotated f32 vector `x_rot` (in f64 accumulation).
pub fn dotRowCpu(gear: Gear, row_bytes: []const u8, x_rot: []const f32) f32 {
    const nb = x_rot.len / 128;
    const bs = gear.blockBytes();
    std.debug.assert(x_rot.len % 128 == 0 and row_bytes.len >= nb * bs);
    var acc: f64 = 0.0;
    var w: [128]f32 = undefined;
    for (0..nb) |b| {
        const blk = row_bytes[b * bs ..][0..bs];
        switch (gear) {
            .p953 => decodeP953Block(blk, &w),
            .p2731 => decodeP2731Block(blk, &w),
        }
        for (0..128) |i| {
            acc += @as(f64, w[i]) * @as(f64, x_rot[b * 128 + i]);
        }
    }
    return @floatCast(acc);
}

// ---------------------------------------------------------------- unit tests

fn packTrits5(t: [5]u8) u8 {
    var q: u16 = 0;
    for (t) |x| q = q * 3 + x;
    return @intCast((q * 256 + 242) / 243);
}
fn packTrits4(t: [4]u8) u8 {
    var q: u16 = 0;
    for (t) |x| q = q * 3 + x;
    q *= 3;
    return @intCast((q * 256 + 242) / 243);
}
fn encodePlane(trits: *const [128]u8, scale_f16: u16, out: *[28]u8) void {
    for (0..16) |m| {
        var t: [5]u8 = undefined;
        for (0..5) |n| t[n] = trits[n * 16 + m];
        out[m] = packTrits5(t);
    }
    for (0..8) |m| {
        var t: [5]u8 = undefined;
        for (0..5) |n| t[n] = trits[80 + n * 8 + m];
        out[16 + m] = packTrits5(t);
    }
    for (0..2) |m| {
        var t: [4]u8 = undefined;
        for (0..4) |n| t[n] = trits[120 + n * 2 + m];
        out[24 + m] = packTrits4(t);
    }
    out[26] = @truncate(scale_f16);
    out[27] = @truncate(scale_f16 >> 8);
}

test "P953 and P2731 decode every trit level exactly" {
    var t0: [128]u8 = undefined;
    var t1: [128]u8 = undefined;
    var t2: [128]u8 = undefined;
    var t3: [128]u8 = undefined;
    for (0..128) |i| {
        t0[i] = @intCast(i % 3);
        t1[i] = @intCast((i / 3) % 3);
        t2[i] = @intCast((i / 9) % 3);
        t3[i] = @intCast((i / 27) % 3);
    }
    const sf: f16 = 0.25;
    const sb: u16 = @bitCast(sf);

    var b953: [84]u8 = undefined;
    encodePlane(&t0, sb, b953[0..28]);
    encodePlane(&t1, 0, b953[28..56]);
    encodePlane(&t2, 0, b953[56..84]);
    var out953: [128]f32 = undefined;
    decodeP953Block(&b953, &out953);
    for (0..128) |i| {
        const want: f32 = @as(f32, @floatFromInt(9 * (@as(i32, t0[i]) - 1) + 5 * (@as(i32, t1[i]) - 1) + 3 * (@as(i32, t2[i]) - 1))) * 0.25;
        try std.testing.expectEqual(want, out953[i]);
    }

    var b2731: [112]u8 = undefined;
    encodePlane(&t0, sb, b2731[0..28]);
    encodePlane(&t1, 0, b2731[28..56]);
    encodePlane(&t2, 0, b2731[56..84]);
    encodePlane(&t3, 0, b2731[84..112]);
    var out2731: [128]f32 = undefined;
    decodeP2731Block(&b2731, &out2731);
    for (0..128) |i| {
        const want: f32 = @as(f32, @floatFromInt(27 * (@as(i32, t0[i]) - 1) + 9 * (@as(i32, t1[i]) - 1) + 3 * (@as(i32, t2[i]) - 1) + (@as(i32, t3[i]) - 1))) * 0.25;
        try std.testing.expectEqual(want, out2731[i]);
    }
}

test "header and matrix entry validation refuses malformed inputs" {
    var hbuf: [header_bytes]u8 = @splat(0);
    @memcpy(hbuf[0..8], &magic);
    std.mem.writeInt(u32, hbuf[8..12], version, .little);
    std.mem.writeInt(u32, hbuf[12..16], 4096, .little);
    std.mem.writeInt(u32, hbuf[16..20], 1, .little); // n_signs
    std.mem.writeInt(u32, hbuf[20..24], 1, .little); // n_matrices
    std.mem.writeInt(u64, hbuf[24..32], 4096, .little); // signs_off
    std.mem.writeInt(u64, hbuf[32..40], 4096 + 24, .little); // index_off
    std.mem.writeInt(u64, hbuf[40..48], 4096 + 24 + 80, .little); // names_off
    std.mem.writeInt(u64, hbuf[48..56], 16, .little); // names_bytes
    std.mem.writeInt(u64, hbuf[56..64], 8192, .little); // data_off
    std.mem.writeInt(u64, hbuf[64..72], 16384, .little); // file_bytes
    const h = try parseHeader(&hbuf, 16384);
    try std.testing.expectEqual(@as(u32, 1), h.n_matrices);
    try std.testing.expectError(error.BadHeader, parseHeader(&hbuf, 16385));
    hbuf[0] = 'X';
    try std.testing.expectError(error.BadMagic, parseHeader(&hbuf, 16384));
}

test "fwhtRotateCpu is orthogonal (R^T R = I)" {
    var signs: [256]i8 = undefined;
    for (0..256) |i| signs[i] = if (((i * 7 + 3) & 1) == 0) 1 else -1;
    var x: [512]f32 = undefined;
    for (0..512) |i| x[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 256)) * 0.01;
    var y: [512]f32 = undefined;
    fwhtRotateCpu(&x, &signs, &y);
    var nx: f64 = 0.0;
    var ny: f64 = 0.0;
    for (0..512) |i| {
        nx += @as(f64, x[i]) * @as(f64, x[i]);
        ny += @as(f64, y[i]) * @as(f64, y[i]);
    }
    try std.testing.expectApproxEqAbs(nx, ny, 1e-4);
}

test "optional cross-check against scripts/ts_body_pack.py --self-test output" {
    const dir_c = std.c.getenv("TS_BODY_SELFTEST_DIR") orelse return error.SkipZigTest;
    const dir = std.mem.span(dir_c);
    const a = std.testing.allocator;
    const bin_path = try std.fmt.allocPrintSentinel(a, "{s}/body_ts.bin", .{dir}, 0);
    defer a.free(bin_path);
    var bp = try BodyPack.open(a, bin_path.ptr);
    defer bp.close();

    try std.testing.expectEqual(@as(u32, 3), bp.hdr.n_signs);
    try std.testing.expectEqual(@as(u32, 5), bp.hdr.n_matrices);
    const qkv = bp.find("model.language_model.layers.0.linear_attn.in_proj_qkv.weight") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(Gear.p953, qkv.gear);
    try std.testing.expectEqual(@as(u32, 64), qkv.rows);
    try std.testing.expectEqual(@as(u32, 2048), qkv.cols);

    const lm = bp.find("lm_head.weight") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 16), lm.special_count);
    try std.testing.expectEqual(@as(?Gear, .p2731), lm.special_gear);

    const readF32File = struct {
        fn load(alloc: std.mem.Allocator, p: [:0]const u8, n: usize) ![]f32 {
            const fd = std.c.open(p.ptr, .{ .ACCMODE = .RDONLY });
            if (fd < 0) return error.OpenFailed;
            defer _ = std.c.close(fd);
            const buf = try alloc.alloc(f32, n);
            if (!preadAll(fd, std.mem.sliceAsBytes(buf), 0)) {
                alloc.free(buf);
                return error.ReadFailed;
            }
            return buf;
        }
    }.load;

    // Bit-exact check on P953 row 0
    const qkv_row_b = qkv.gear.rowBytes(qkv.cols);
    const qkv_raw = try a.alloc(u8, qkv_row_b);
    defer a.free(qkv_raw);
    try bp.readRange(qkv.data_off, qkv_raw);
    const qkv_ref_p = try std.fmt.allocPrintSentinel(a, "{s}/golden_qkv_row0.f32", .{dir}, 0);
    defer a.free(qkv_ref_p);
    const qkv_ref = try readF32File(a, qkv_ref_p, 2048);
    defer a.free(qkv_ref);
    var blk_out: [128]f32 = undefined;
    for (0..16) |b| {
        decodeP953Block(qkv_raw[b * 84 ..][0..84], &blk_out);
        for (0..128) |i| {
            try std.testing.expectEqual(qkv_ref[b * 128 + i], blk_out[i]);
        }
    }

    // Bit-exact check on P2731 special row 0
    const sp_row_b = Gear.p2731.rowBytes(lm.cols);
    const sp_raw = try a.alloc(u8, sp_row_b);
    defer a.free(sp_raw);
    try bp.readRange(lm.special_data_off, sp_raw);
    const sp_ref_p = try std.fmt.allocPrintSentinel(a, "{s}/golden_lm_spec0.f32", .{dir}, 0);
    defer a.free(sp_ref_p);
    const sp_ref = try readF32File(a, sp_ref_p, 2048);
    defer a.free(sp_ref);
    for (0..16) |b| {
        decodeP2731Block(sp_raw[b * 112 ..][0..112], &blk_out);
        for (0..128) |i| {
            try std.testing.expectEqual(sp_ref[b * 128 + i], blk_out[i]);
        }
    }
}
