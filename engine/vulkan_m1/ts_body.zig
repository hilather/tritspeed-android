//! body_ts.bin (TFVTSBD1 v2): full-ternary dense body + head pack for the Vulkan phone engine.
//!
//! Packed by scripts/ts_body_pack.py from Stage 2 P953/P2731 planes (`pack_planes_g256`).
//! Layout, little-endian:
//!
//!   header, 4096 bytes:
//!     0    magic "TFVTSBD1"
//!     8    u32 version (2: 5-bit packed P953 g=256 + 4-plane PTQ P2731)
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
//!     12   u32 cols                 (input dimension In, multiple of 256 for P953, 128 for P2731)
//!     16   u32 rot_block            (Hadamard block size B, 0 if unrotated)
//!     20   u32 rot_seed             (informational)
//!     24   u32 rot_sign_idx         (index into sign table, 0xFFFFFFFF if unrotated)
//!     28   u8  gear                 (0 = P953 5b, 1 = P2731 ptq, 2 = PTQ1 1-plane proxy)
//!     29   u8  special_gear         (0xFF = none or forced-IDs-only, 1 = P2731 ptq)
//!     30   u16 flags                (0 = standard row-major)
//!     32   u64 data_off             (aligned offset of primary matrix rows)
//!     40   u64 data_bytes           (rows * gear.rowBytes(cols))
//!     48   u32 special_count        (number of mixed-gear override or forced-shortlist rows, e.g. 276 for lm_head)
//!     52   u32 reserved             (0)
//!     56   u64 special_ids_off      (offset of special_count u32 row indices, 0 if special_count == 0)
//!     64   u64 special_data_off     (offset of special_count rows in special_gear, 0 if special_gear == 0xFF)
//!     72   u64 special_data_bytes   (special_count * special_gear.rowBytes(cols), 0 if special_gear == 0xFF)
//!
//!   Row layouts:
//!     - P953  (v2, 5-bit packed, g=256 fp16 scale, Adreno 840 winner `5b_u4_4r_alu`):
//!       row_bytes = align16(K/2 + K/8 + K/128) (5.0625 bpw = 1.125x of Q4):
//!         [0 .. K/2)              W_A : (K/32) uvec4s (words 0..3 per 32w chunk)
//!         [K/2 .. K/2 + K/8)      W_B : (K/32) uints  (word 4 per 32w chunk)
//!         [K/2 + K/8 .. + K/128)  SC  : (K/256) fp16 scales (exact Stage 2 g=256 grouping)
//!       Each weight v in {0, +-1..+-9, +-11, +-12, +-14, +-17} is stored as signed 5-bit two's
//!       complement with +17 -> +15 and -17 -> -15.
//!     - P2731 (special lm_head rows, 112 bytes / 128 weights):
//!       4 PTQ planes back-to-back (28 B/plane), weights 27/9/3/1, fp16 scale in plane 0 bytes 26..27.
//!     - PTQ1  (lm_head.proxy legacy 1-plane shortlist proxy, 28 bytes / 128 weights = 448 B/row at K=2048):
//!       1 PTQ plane (26 B trits + 2 B fp16 scale in bytes 26..27).
//!     - SIGN1 (lm_head.proxy 1-bit sign shortlist proxy, (K/8 + 2) B/row = 258 B/row at K=2048 -> 61.10 MiB):
//!       Planar layout inside data_bytes = rows * (K/8 + 2):
//!         [0 .. rows*(K/8))                W_bits : [rows, K/32] u32 bit-interleaved for idot4x8
//!                                                   (weight 4*c + b in 32w chunk -> bit b*8 + c; 1=+1, 0=-1)
//!         [rows*(K/8) .. rows*(K/8 + 2))   SC     : [rows] fp16 per-row absmean scale
//!       Every weight row is exactly K/8 bytes (256 B at K=2048 -> single 32-lane uvec2 coalesced burst).

const std = @import("std");

pub const magic = "TFVTSBD1".*;
pub const version: u32 = 2;
pub const header_bytes: usize = 4096;
pub const sign_entry_bytes: usize = 24;
pub const matrix_entry_bytes: usize = 80;
pub const no_special_gear: u8 = 0xFF;
pub const no_rot_sign: u32 = 0xFFFF_FFFF;

pub const Gear = enum(u8) {
    p953 = 0,
    p2731 = 1,
    ptq1 = 2,
    sign1 = 3,

    pub fn planes(g: Gear) usize {
        return switch (g) {
            .p953 => 3,
            .p2731 => 4,
            .ptq1 => 1,
            .sign1 => 1,
        };
    }

    pub fn rowBytes(g: Gear, cols: u32) usize {
        const k: usize = cols;
        return switch (g) {
            .p953 => blk: {
                std.debug.assert(cols % 256 == 0);
                const kb = (k / 2) + (k / 8) + (k / 128);
                break :blk (kb + 15) & ~@as(usize, 15);
            },
            .p2731 => blk: {
                std.debug.assert(cols % 128 == 0);
                break :blk (k / 128) * 112;
            },
            .ptq1 => blk: {
                std.debug.assert(cols % 128 == 0);
                break :blk (k / 128) * 28;
            },
            .sign1 => blk: {
                std.debug.assert(cols % 256 == 0);
                break :blk (k / 8) + 2;
            },
        };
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
    const min_col_mult: u32 = if (gear == .p953 or gear == .sign1) 256 else 128;
    if (e.rows == 0 or e.cols == 0 or e.cols % min_col_mult != 0) return error.BadIndex;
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
        if (e.special_count > e.rows) return error.BadIndex;
        const ids_bytes = std.math.mul(u64, e.special_count, 4) catch return error.BadIndex;
        if (e.special_ids_off < h.data_off or !inRange(e.special_ids_off, ids_bytes, h.file_bytes)) return error.BadIndex;
        if (e.special_gear) |sg| {
            if ((sg == .p953 or sg == .sign1) and e.cols % 256 != 0) return error.BadIndex;
            const sp_bytes = std.math.mul(u64, e.special_count, sg.rowBytes(e.cols)) catch return error.BadIndex;
            if (e.special_data_bytes != sp_bytes) return error.BadIndex;
            if (e.special_data_off < h.data_off or !inRange(e.special_data_off, e.special_data_bytes, h.file_bytes)) return error.BadIndex;
        } else {
            // Forced-row ID list without separate weight payload (used by lm_head.proxy).
            if (e.special_data_off != 0 or e.special_data_bytes != 0) return error.BadIndex;
        }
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

// ---------------------------------------------------------------- CPU codecs (for tests & TS_CHECK)

inline fn halfToF32(lo: u8, hi: u8) f32 {
    const bits: u16 = @as(u16, lo) | (@as(u16, hi) << 8);
    return @floatCast(@as(f16, @bitCast(bits)));
}

inline fn decode5bCode(q: u32) i32 {
    const s: i32 = if ((q & 16) != 0) @as(i32, @intCast(q & 31)) - 32 else @as(i32, @intCast(q & 31));
    return if (s == 15) 17 else if (s == -15) -17 else s;
}

pub fn encode5bCode(v: i8) u32 {
    const enc: i32 = if (v == 17) 15 else if (v == -17) -15 else @as(i32, v);
    return @as(u32, @bitCast(enc)) & 31;
}

/// Encode one P953 row of `vals` (each in {0, +-1..+-9, +-11, +-12, +-14, +-17}) + `scales_f16` (K/256)
/// into the v2 5-bit packed row layout (`rowBytes(.p953, K)` bytes).
pub fn encodeP953Row5b(vals: []const i8, scales_f16: []const u16, row_out: []u8) void {
    const k = vals.len;
    std.debug.assert(k % 256 == 0 and scales_f16.len == k / 256 and row_out.len >= Gear.p953.rowBytes(@intCast(k)));
    @memset(row_out[0..Gear.p953.rowBytes(@intCast(k))], 0);
    const chunks = k / 32;
    const wb_off = k / 2;
    const sc_off = wb_off + k / 8;
    for (0..chunks) |ci| {
        const base = ci * 32;
        const q30 = encode5bCode(vals[base + 30]);
        const q31 = encode5bCode(vals[base + 31]);
        const hi10: u32 = q30 | (q31 << 5);
        for (0..5) |j| {
            var w: u32 = 0;
            for (0..6) |p| {
                w |= encode5bCode(vals[base + j * 6 + p]) << @as(u5, @intCast(p * 5));
            }
            w |= ((hi10 >> @as(u5, @intCast(j * 2))) & 3) << 30;
            const at = if (j < 4) (ci * 16 + j * 4) else (wb_off + ci * 4);
            std.mem.writeInt(u32, row_out[at..][0..4], w, .little);
        }
    }
    for (scales_f16, 0..) |sb, g| {
        std.mem.writeInt(u16, row_out[sc_off + 2 * g ..][0..2], sb, .little);
    }
}

/// Decode one v2 5-bit packed P953 row (`rowBytes(.p953, cols)` bytes) into `out[0..cols]`.
pub fn decodeP953Row5b(row_bytes: []const u8, cols: usize, out: []f32) void {
    std.debug.assert(cols % 256 == 0 and out.len >= cols and row_bytes.len >= Gear.p953.rowBytes(@intCast(cols)));
    const chunks = cols / 32;
    const wb_off = cols / 2;
    const sc_off = wb_off + cols / 8;
    for (0..chunks) |ci| {
        const g = ci / 8;
        const s = halfToF32(row_bytes[sc_off + 2 * g], row_bytes[sc_off + 2 * g + 1]);
        const w0 = rd32(row_bytes, ci * 16 + 0);
        const w1 = rd32(row_bytes, ci * 16 + 4);
        const w2 = rd32(row_bytes, ci * 16 + 8);
        const w3 = rd32(row_bytes, ci * 16 + 12);
        const w4 = rd32(row_bytes, wb_off + ci * 4);
        const words = [5]u32{ w0, w1, w2, w3, w4 };
        const base = ci * 32;
        for (0..5) |j| {
            for (0..6) |p| {
                const q = (words[j] >> @as(u5, @intCast(p * 5))) & 31;
                out[base + j * 6 + p] = @as(f32, @floatFromInt(decode5bCode(q))) * s;
            }
        }
        const hi10 = (w0 >> 30) | ((w1 >> 28) & 12) | ((w2 >> 26) & 48) | ((w3 >> 24) & 192) | ((w4 >> 22) & 768);
        out[base + 30] = @as(f32, @floatFromInt(decode5bCode(hi10 & 31))) * s;
        out[base + 31] = @as(f32, @floatFromInt(decode5bCode((hi10 >> 5) & 31))) * s;
    }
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

/// Decode one 28-byte PTQ1 block into 128 f32 weights: s * t0.
pub fn decodePtq1Block(blk28: []const u8, out: *[128]f32) void {
    std.debug.assert(blk28.len >= 28);
    const s = halfToF32(blk28[26], blk28[27]);
    var t0: [128]i32 = undefined;
    decodePtqPlaneTrits(blk28[0..28], &t0);
    for (0..128) |i| {
        out[i] = @as(f32, @floatFromInt(t0[i])) * s;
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

/// CPU reference blockwise signed Walsh-Hadamard transform matching ts_rot_bf16.comp / hc_wb_norm_rot.comp.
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

/// Encode one SIGN1 row of float32 weights into bit-interleaved `w_bits_out` (K/8 bytes)
/// and return the per-row FP16 absmean scale. Weight (u*32 + 4*c + b) maps to bit (b*8 + c) of u32 word u.
pub fn encodeSign1Row(w_f32: []const f32, w_bits_out: []u8) u16 {
    const cols = w_f32.len;
    std.debug.assert(cols % 256 == 0 and w_bits_out.len >= cols / 8);
    var abs_sum: f64 = 0.0;
    for (w_f32) |v| abs_sum += @abs(@as(f64, v));
    const sc_f16: f16 = @floatCast(abs_sum / @as(f64, @floatFromInt(cols)));
    const chunks = cols / 32;
    for (0..chunks) |u| {
        const base = u * 32;
        var word: u32 = 0;
        for (0..8) |c| {
            for (0..4) |b| {
                if (w_f32[base + c * 4 + b] >= 0.0) {
                    word |= @as(u32, 1) << @as(u5, @intCast(b * 8 + c));
                }
            }
        }
        std.mem.writeInt(u32, w_bits_out[u * 4 ..][0..4], word, .little);
    }
    return @bitCast(sc_f16);
}

/// Decode one SIGN1 row (`w_bits` of K/8 bytes + per-row FP16 `scale_f16`) -> float32 `out[0..K]`.
pub fn decodeSign1Row(w_bits: []const u8, scale_f16: u16, out: []f32) void {
    const cols = out.len;
    std.debug.assert(cols % 256 == 0 and w_bits.len >= cols / 8);
    const sc: f32 = @floatCast(@as(f16, @bitCast(scale_f16)));
    const chunks = cols / 32;
    for (0..chunks) |u| {
        const word = rd32(w_bits, u * 4);
        const base = u * 32;
        for (0..8) |c| {
            const m = (word >> @as(u5, @intCast(c))) & 0x01010101;
            out[base + c * 4 + 0] = if ((m & 1) != 0) sc else -sc;
            out[base + c * 4 + 1] = if (((m >> 8) & 1) != 0) sc else -sc;
            out[base + c * 4 + 2] = if (((m >> 16) & 1) != 0) sc else -sc;
            out[base + c * 4 + 3] = if (((m >> 24) & 1) != 0) sc else -sc;
        }
    }
}

/// CPU dot product of one P953 (5b), P2731 (ptq), PTQ1, or SIGN1 row against rotated f32 vector `x_rot`.
/// For SIGN1, `row_bytes` holds `[0..K/8)` bit-interleaved signs followed by 2-byte little-endian FP16 scale.
pub fn dotRowCpu(gear: Gear, row_bytes: []const u8, x_rot: []const f32) f32 {
    const cols = x_rot.len;
    std.debug.assert(row_bytes.len >= gear.rowBytes(@intCast(cols)));
    var acc: f64 = 0.0;
    switch (gear) {
        .p953 => {
            const chunks = cols / 32;
            const wb_off = cols / 2;
            const sc_off = wb_off + cols / 8;
            for (0..chunks) |ci| {
                const g = ci / 8;
                const s: f64 = @floatCast(halfToF32(row_bytes[sc_off + 2 * g], row_bytes[sc_off + 2 * g + 1]));
                const w0 = rd32(row_bytes, ci * 16 + 0);
                const w1 = rd32(row_bytes, ci * 16 + 4);
                const w2 = rd32(row_bytes, ci * 16 + 8);
                const w3 = rd32(row_bytes, ci * 16 + 12);
                const w4 = rd32(row_bytes, wb_off + ci * 4);
                const words = [5]u32{ w0, w1, w2, w3, w4 };
                const base = ci * 32;
                for (0..5) |j| {
                    for (0..6) |p| {
                        const q = (words[j] >> @as(u5, @intCast(p * 5))) & 31;
                        acc += (@as(f64, @floatFromInt(decode5bCode(q))) * s) * @as(f64, x_rot[base + j * 6 + p]);
                    }
                }
                const hi10 = (w0 >> 30) | ((w1 >> 28) & 12) | ((w2 >> 26) & 48) | ((w3 >> 24) & 192) | ((w4 >> 22) & 768);
                acc += (@as(f64, @floatFromInt(decode5bCode(hi10 & 31))) * s) * @as(f64, x_rot[base + 30]);
                acc += (@as(f64, @floatFromInt(decode5bCode((hi10 >> 5) & 31))) * s) * @as(f64, x_rot[base + 31]);
            }
        },
        .p2731 => {
            const nb = cols / 128;
            var w: [128]f32 = undefined;
            for (0..nb) |b| {
                decodeP2731Block(row_bytes[b * 112 ..][0..112], &w);
                for (0..128) |i| {
                    acc += @as(f64, w[i]) * @as(f64, x_rot[b * 128 + i]);
                }
            }
        },
        .ptq1 => {
            const nb = cols / 128;
            var w: [128]f32 = undefined;
            for (0..nb) |b| {
                decodePtq1Block(row_bytes[b * 28 ..][0..28], &w);
                for (0..128) |i| {
                    acc += @as(f64, w[i]) * @as(f64, x_rot[b * 128 + i]);
                }
            }
        },
        .sign1 => {
            const w_bytes = cols / 8;
            const sc: f64 = @floatCast(halfToF32(row_bytes[w_bytes], row_bytes[w_bytes + 1]));
            const chunks = cols / 32;
            var s_pos: f64 = 0.0;
            var x_sum: f64 = 0.0;
            for (0..chunks) |u| {
                const word = rd32(row_bytes, u * 4);
                const base = u * 32;
                for (0..8) |c| {
                    const m = (word >> @as(u5, @intCast(c))) & 0x01010101;
                    const x0: f64 = x_rot[base + c * 4 + 0];
                    const x1: f64 = x_rot[base + c * 4 + 1];
                    const x2: f64 = x_rot[base + c * 4 + 2];
                    const x3: f64 = x_rot[base + c * 4 + 3];
                    x_sum += x0 + x1 + x2 + x3;
                    if ((m & 1) != 0) s_pos += x0;
                    if (((m >> 8) & 1) != 0) s_pos += x1;
                    if (((m >> 16) & 1) != 0) s_pos += x2;
                    if (((m >> 24) & 1) != 0) s_pos += x3;
                }
            }
            acc = (2.0 * s_pos - x_sum) * sc;
        },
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

test "P953 5-bit packed and P2731 decode every trit level exactly" {
    var vals: [256]i8 = undefined;
    for (0..256) |i| {
        const t0: i32 = @as(i32, @intCast(i % 3)) - 1;
        const t1: i32 = @as(i32, @intCast((i / 3) % 3)) - 1;
        const t2: i32 = @as(i32, @intCast((i / 9) % 3)) - 1;
        vals[i] = @intCast(9 * t0 + 5 * t1 + 3 * t2);
    }
    const sf: f16 = 0.25;
    const sb: u16 = @bitCast(sf);
    const scales = [1]u16{sb};
    var row5b: [176]u8 = undefined;
    encodeP953Row5b(&vals, &scales, &row5b);
    var out953: [256]f32 = undefined;
    decodeP953Row5b(&row5b, 256, &out953);
    for (0..256) |i| {
        const want: f32 = @as(f32, @floatFromInt(vals[i])) * 0.25;
        try std.testing.expectEqual(want, out953[i]);
    }

    var t0_a: [128]u8 = undefined;
    var t1_a: [128]u8 = undefined;
    var t2_a: [128]u8 = undefined;
    var t3_a: [128]u8 = undefined;
    for (0..128) |i| {
        t0_a[i] = @intCast(i % 3);
        t1_a[i] = @intCast((i / 3) % 3);
        t2_a[i] = @intCast((i / 9) % 3);
        t3_a[i] = @intCast((i / 27) % 3);
    }
    var b2731: [112]u8 = undefined;
    encodePlane(&t0_a, sb, b2731[0..28]);
    encodePlane(&t1_a, 0, b2731[28..56]);
    encodePlane(&t2_a, 0, b2731[56..84]);
    encodePlane(&t3_a, 0, b2731[84..112]);
    var out2731: [128]f32 = undefined;
    decodeP2731Block(&b2731, &out2731);
    for (0..128) |i| {
        const want: f32 = @as(f32, @floatFromInt(27 * (@as(i32, t0_a[i]) - 1) + 9 * (@as(i32, t1_a[i]) - 1) + 3 * (@as(i32, t2_a[i]) - 1) + (@as(i32, t3_a[i]) - 1))) * 0.25;
        try std.testing.expectEqual(want, out2731[i]);
    }
}

test "header and matrix entry validation refuses malformed inputs" {
    var hbuf: [header_bytes]u8 = @splat(0);
    @memcpy(hbuf[0..8], &magic);
    std.mem.writeInt(u32, hbuf[8..12], version, .little);
    std.mem.writeInt(u32, hbuf[12..16], 4096, .little);
    std.mem.writeInt(u32, hbuf[16..20], 1, .little);
    std.mem.writeInt(u32, hbuf[20..24], 1, .little);
    std.mem.writeInt(u64, hbuf[24..32], 4096, .little);
    std.mem.writeInt(u64, hbuf[32..40], 4096 + 24, .little);
    std.mem.writeInt(u64, hbuf[40..48], 4096 + 24 + 80, .little);
    std.mem.writeInt(u64, hbuf[48..56], 16, .little);
    std.mem.writeInt(u64, hbuf[56..64], 8192, .little);
    std.mem.writeInt(u64, hbuf[64..72], 16384, .little);
    const h = try parseHeader(&hbuf, 16384);
    try std.testing.expectEqual(@as(u32, 1), h.n_matrices);
    try std.testing.expectError(error.BadHeader, parseHeader(&hbuf, 16385));
    std.mem.writeInt(u32, hbuf[8..12], 1, .little);
    try std.testing.expectError(error.BadVersion, parseHeader(&hbuf, 16384));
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

test "PTQ1 decode, dotRowCpu, and forced-ID-only matrix entry validation" {
    const sf: f16 = 0.5;
    const sb: u16 = @bitCast(sf);
    var t0_a: [128]u8 = undefined;
    for (0..128) |i| t0_a[i] = @intCast((i * 5 + 1) % 3);
    var b_ptq1: [28]u8 = undefined;
    encodePlane(&t0_a, sb, &b_ptq1);
    var out_ptq1: [128]f32 = undefined;
    decodePtq1Block(&b_ptq1, &out_ptq1);
    var x: [128]f32 = undefined;
    var ref_dot: f64 = 0.0;
    for (0..128) |i| {
        const want: f32 = @as(f32, @floatFromInt(@as(i32, t0_a[i]) - 1)) * 0.5;
        try std.testing.expectEqual(want, out_ptq1[i]);
        x[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 64)) * 0.02;
        ref_dot += @as(f64, want) * @as(f64, x[i]);
    }
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref_dot)), dotRowCpu(.ptq1, &b_ptq1, &x), 1e-6);

    const h: Header = .{
        .alignment = 4096,
        .n_signs = 1,
        .n_matrices = 1,
        .signs_off = 4096,
        .index_off = 4096 + 24,
        .names_off = 4096 + 24 + 80,
        .names_bytes = 16,
        .data_off = 8192,
        .file_bytes = 16384,
        .source_sha256 = @splat(0),
    };
    const signs = [_]SignEntry{.{ .block_size = 128, .seed = 0, .data_off = 4096 + 24 + 80 + 16 }};
    var mbuf: [matrix_entry_bytes]u8 = @splat(0);
    std.mem.writeInt(u32, mbuf[0..4], 0, .little);
    std.mem.writeInt(u32, mbuf[4..8], 13, .little);
    std.mem.writeInt(u32, mbuf[8..12], 8, .little);
    std.mem.writeInt(u32, mbuf[12..16], 128, .little);
    std.mem.writeInt(u32, mbuf[16..20], 128, .little);
    std.mem.writeInt(u32, mbuf[20..24], 0, .little);
    std.mem.writeInt(u32, mbuf[24..28], 0, .little);
    mbuf[28] = @intFromEnum(Gear.ptq1);
    mbuf[29] = no_special_gear;
    std.mem.writeInt(u64, mbuf[32..40], 8192, .little);
    std.mem.writeInt(u64, mbuf[40..48], 8 * 28, .little);
    std.mem.writeInt(u32, mbuf[48..52], 4, .little);
    std.mem.writeInt(u64, mbuf[56..64], 8192 + 256, .little);
    const parsed = try parseMatrixEntry(&h, &signs, &mbuf, 0);
    try std.testing.expectEqual(Gear.ptq1, parsed.gear);
    try std.testing.expectEqual(@as(?Gear, null), parsed.special_gear);
    try std.testing.expectEqual(@as(u32, 4), parsed.special_count);

    mbuf[29] = @intFromEnum(Gear.p953);
    try std.testing.expectError(error.BadIndex, parseMatrixEntry(&h, &signs, &mbuf, 0));
}

test "SIGN1 bit-interleaved encode/decode, dotRowCpu, and matrix entry validation" {
    var w: [256]f32 = undefined;
    var x: [256]f32 = undefined;
    for (0..256) |i| {
        const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((i * 37 + 11) % 251)) - 125)) * 0.01;
        w[i] = v;
        x[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 19 + 5) % 199)) - 99)) * 0.02;
    }
    var row_s1: [34]u8 = undefined; // 256/8 + 2 = 34
    const sc_u16 = encodeSign1Row(&w, row_s1[0..32]);
    std.mem.writeInt(u16, row_s1[32..34], sc_u16, .little);
    var dec: [256]f32 = undefined;
    decodeSign1Row(row_s1[0..32], sc_u16, &dec);
    const sc_f32: f32 = @floatCast(@as(f16, @bitCast(sc_u16)));
    var ref_dot: f64 = 0.0;
    for (0..256) |i| {
        const want: f32 = if (w[i] >= 0.0) sc_f32 else -sc_f32;
        try std.testing.expectEqual(want, dec[i]);
        ref_dot += @as(f64, want) * @as(f64, x[i]);
    }
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref_dot)), dotRowCpu(.sign1, &row_s1, &x), 1e-5);

    const h: Header = .{
        .alignment = 4096,
        .n_signs = 1,
        .n_matrices = 1,
        .signs_off = 4096,
        .index_off = 4096 + 24,
        .names_off = 4096 + 24 + 80,
        .names_bytes = 16,
        .data_off = 8192,
        .file_bytes = 16384,
        .source_sha256 = @splat(0),
    };
    const signs = [_]SignEntry{.{ .block_size = 256, .seed = 606, .data_off = 4096 + 24 + 80 + 16 }};
    var mbuf: [matrix_entry_bytes]u8 = @splat(0);
    std.mem.writeInt(u32, mbuf[0..4], 0, .little);
    std.mem.writeInt(u32, mbuf[4..8], 13, .little);
    std.mem.writeInt(u32, mbuf[8..12], 8, .little);
    std.mem.writeInt(u32, mbuf[12..16], 256, .little);
    std.mem.writeInt(u32, mbuf[16..20], 256, .little);
    std.mem.writeInt(u32, mbuf[20..24], 606, .little);
    std.mem.writeInt(u32, mbuf[24..28], 0, .little);
    mbuf[28] = @intFromEnum(Gear.sign1);
    mbuf[29] = no_special_gear;
    std.mem.writeInt(u64, mbuf[32..40], 8192, .little);
    std.mem.writeInt(u64, mbuf[40..48], 8 * 34, .little);
    std.mem.writeInt(u32, mbuf[48..52], 4, .little);
    std.mem.writeInt(u64, mbuf[56..64], 8192 + 320, .little);
    const parsed = try parseMatrixEntry(&h, &signs, &mbuf, 0);
    try std.testing.expectEqual(Gear.sign1, parsed.gear);
    try std.testing.expectEqual(@as(?Gear, null), parsed.special_gear);
    // cols=128 must be rejected for SIGN1 (requires cols % 256 == 0)
    std.mem.writeInt(u32, mbuf[12..16], 128, .little);
    try std.testing.expectError(error.BadIndex, parseMatrixEntry(&h, &signs, &mbuf, 0));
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
    try std.testing.expectEqual(@as(u32, 6), bp.hdr.n_matrices);
    const qkv = bp.find("model.language_model.layers.0.linear_attn.in_proj_qkv.weight") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(Gear.p953, qkv.gear);
    try std.testing.expectEqual(@as(u32, 64), qkv.rows);
    try std.testing.expectEqual(@as(u32, 2048), qkv.cols);

    const lm = bp.find("lm_head.weight") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 16), lm.special_count);
    try std.testing.expectEqual(@as(?Gear, .p2731), lm.special_gear);

    const lm_proxy = bp.find("lm_head.proxy") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(Gear.ptq1, lm_proxy.gear);
    try std.testing.expectEqual(@as(u32, 64), lm_proxy.rows);
    try std.testing.expectEqual(@as(u32, 2048), lm_proxy.cols);
    try std.testing.expectEqual(@as(u32, 16), lm_proxy.special_count);
    try std.testing.expectEqual(@as(?Gear, null), lm_proxy.special_gear);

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

    // Bit-exact check on P953 5-bit packed row 0
    const qkv_row_b = qkv.gear.rowBytes(qkv.cols);
    const qkv_raw = try a.alloc(u8, qkv_row_b);
    defer a.free(qkv_raw);
    try bp.readRange(qkv.data_off, qkv_raw);
    const qkv_ref_p = try std.fmt.allocPrintSentinel(a, "{s}/golden_qkv_row0.f32", .{dir}, 0);
    defer a.free(qkv_ref_p);
    const qkv_ref = try readF32File(a, qkv_ref_p, 2048);
    defer a.free(qkv_ref);
    var qkv_out: [2048]f32 = undefined;
    decodeP953Row5b(qkv_raw, 2048, &qkv_out);
    for (0..2048) |i| {
        try std.testing.expectEqual(qkv_ref[i], qkv_out[i]);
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
    var blk_out: [128]f32 = undefined;
    for (0..16) |b| {
        decodeP2731Block(sp_raw[b * 112 ..][0..112], &blk_out);
        for (0..128) |i| {
            try std.testing.expectEqual(sp_ref[b * 128 + i], blk_out[i]);
        }
    }

    // Bit-exact check on PTQ1 lm_head.proxy row 0 and special row 48
    const pr_row_b = Gear.ptq1.rowBytes(lm_proxy.cols);
    const pr_raw = try a.alloc(u8, pr_row_b);
    defer a.free(pr_raw);
    try bp.readRange(lm_proxy.data_off, pr_raw);
    const pr0_ref_p = try std.fmt.allocPrintSentinel(a, "{s}/golden_lm_proxy0.f32", .{dir}, 0);
    defer a.free(pr0_ref_p);
    const pr0_ref = try readF32File(a, pr0_ref_p, 2048);
    defer a.free(pr0_ref);
    for (0..16) |b| {
        decodePtq1Block(pr_raw[b * 28 ..][0..28], &blk_out);
        for (0..128) |i| {
            try std.testing.expectEqual(pr0_ref[b * 128 + i], blk_out[i]);
        }
    }
    try bp.readRange(lm_proxy.data_off + 48 * pr_row_b, pr_raw);
    const prs0_ref_p = try std.fmt.allocPrintSentinel(a, "{s}/golden_lm_proxy_spec0.f32", .{dir}, 0);
    defer a.free(prs0_ref_p);
    const prs0_ref = try readF32File(a, prs0_ref_p, 2048);
    defer a.free(prs0_ref);
    for (0..16) |b| {
        decodePtq1Block(pr_raw[b * 28 ..][0..28], &blk_out);
        for (0..128) |i| {
            try std.testing.expectEqual(prs0_ref[b * 128 + i], blk_out[i]);
        }
    }

    // Cross-check standalone SIGN1 head_proxy_sign1.bin emitted by --self-test
    const s1_path = try std.fmt.allocPrintSentinel(a, "{s}/head_proxy_sign1.bin", .{dir}, 0);
    defer a.free(s1_path);
    var sp = try BodyPack.open(a, s1_path.ptr);
    defer sp.close();
    const s1_m = sp.find("lm_head.proxy") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(Gear.sign1, s1_m.gear);
    try std.testing.expectEqual(@as(u32, 256), s1_m.rows);
    try std.testing.expectEqual(@as(u32, 2048), s1_m.cols);
    try std.testing.expectEqual(@as(u32, 2048), s1_m.rot_block);
    try std.testing.expectEqual(@as(u32, 16), s1_m.special_count);
    var s1_w0: [256]u8 = undefined;
    var s1_sc0: [2]u8 = undefined;
    try sp.readRange(s1_m.data_off, &s1_w0);
    try sp.readRange(s1_m.data_off + @as(u64, s1_m.rows) * 256, &s1_sc0);
    var s1_out: [2048]f32 = undefined;
    decodeSign1Row(&s1_w0, std.mem.readInt(u16, &s1_sc0, .little), &s1_out);
    const sc0: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, &s1_sc0, .little))));
    try std.testing.expect(sc0 > 0.0);
    for (s1_out) |v| {
        try std.testing.expect(@abs(v) == sc0);
    }
}
