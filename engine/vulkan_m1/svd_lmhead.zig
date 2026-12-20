//! Exact Cauchy-Schwarz SVD lm_head sidecar reader (`TSSVDLH2`, ported from tritspeed PR 6 / V2-06).
//!
//! Binary layout (40-byte little-endian header + body):
//!   hdr_core (32 B): magic "TSSVDLH2" (8B), version=2 (u32), V (u32), D (u32), r (u32), u_type (u32), reserved=0 (u32)
//!   hdr_crc  (4 B) : Castagnoli CRC32C of bytes [0..32)
//!   body_crc (4 B) : Castagnoli CRC32C of bytes [40..file_len)
//! Body starting at byte 40:
//!   1. V_r      : f32[r * D]              (row-major [r, D], orthonormal rows)
//!   2. U_packed : quantized [V, r]        (u_type: 0=F32, 1=F16, 2=Q4_0, 8=Q8_0)
//!   3. rho_par  : u16[V]                  (IEEE FP16 rounded UP 1 ULP; bounds ||U_exact[v] - U_hat[v]||_2)
//!   4. rho_perp : u16[V]                  (IEEE FP16 rounded UP 1 ULP; bounds ||W[v] - U_exact[v] V_r||_2)
const std = @import("std");

pub const MAGIC: [8]u8 = .{ 'T', 'S', 'S', 'V', 'D', 'L', 'H', '2' };
pub const VERSION: u32 = 2;
pub const HEADER_BYTES: usize = 40;

pub const UType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q8_0 = 8,

    pub fn fromU32(v: u32) !UType {
        return switch (v) {
            0 => .f32,
            1 => .f16,
            2 => .q4_0,
            8 => .q8_0,
            else => error.UnsupportedUType,
        };
    }

    pub fn rowBytes(self: UType, rank: u32) usize {
        const r: usize = rank;
        return switch (self) {
            .f32 => r * 4,
            .f16 => r * 2,
            .q4_0 => (r / 32) * 18,
            .q8_0 => (r / 32) * 34,
        };
    }
};

pub const Header = struct {
    vocab: u32,
    hidden: u32,
    rank: u32,
    u_type: UType,
    hdr_crc: u32,
    body_crc: u32,

    pub fn vrBytes(self: Header) usize {
        return @as(usize, self.rank) * @as(usize, self.hidden) * 4;
    }

    pub fn uBytes(self: Header) usize {
        return @as(usize, self.vocab) * self.u_type.rowBytes(self.rank);
    }

    pub fn rhoBytes(self: Header) usize {
        return @as(usize, self.vocab) * 2;
    }

    pub fn expectedFileBytes(self: Header) usize {
        return HEADER_BYTES + self.vrBytes() + self.uBytes() + 2 * self.rhoBytes();
    }
};

pub const LoadedSidecar = struct {
    hdr: Header,
    raw: []u8,

    pub fn deinit(self: *LoadedSidecar, a: std.mem.Allocator) void {
        a.free(self.raw);
        self.raw = &.{};
    }

    pub fn vrBytesSlice(self: *const LoadedSidecar) []const u8 {
        const off: usize = HEADER_BYTES;
        return self.raw[off .. off + self.hdr.vrBytes()];
    }

    pub fn uPackedSlice(self: *const LoadedSidecar) []const u8 {
        const off: usize = HEADER_BYTES + self.hdr.vrBytes();
        return self.raw[off .. off + self.hdr.uBytes()];
    }

    pub fn rhoParU16Bytes(self: *const LoadedSidecar) []const u8 {
        const off: usize = HEADER_BYTES + self.hdr.vrBytes() + self.hdr.uBytes();
        return self.raw[off .. off + self.hdr.rhoBytes()];
    }

    pub fn rhoPerpU16Bytes(self: *const LoadedSidecar) []const u8 {
        const off: usize = HEADER_BYTES + self.hdr.vrBytes() + self.hdr.uBytes() + self.hdr.rhoBytes();
        return self.raw[off .. off + self.hdr.rhoBytes()];
    }
};

/// Castagnoli CRC32C matching `ts_svd_crc32c` in tritspeed `llama-ts-svd-lmhead.cpp`.
pub fn crc32c(data: []const u8) u32 {
    const tbl = comptime blk: {
        @setEvalBranchQuota(10000);
        var t: [256]u32 = undefined;
        for (0..256) |i| {
            var c: u32 = @intCast(i);
            for (0..8) |_| {
                c = if ((c & 1) != 0) ((c >> 1) ^ 0x82F63B78) else (c >> 1);
            }
            t[i] = c;
        }
        break :blk t;
    };
    var crc: u32 = 0xFFFFFFFF;
    for (data) |b| {
        crc = tbl[(crc ^ b) & 0xFF] ^ (crc >> 8);
    }
    return ~crc;
}

/// Lossless IEEE-754 binary16 -> binary32 conversion.
pub fn fp16ToF32(h: u16) f32 {
    const sign: u32 = @as(u32, h & 0x8000) << 16;
    const exp: u32 = (h >> 10) & 0x1F;
    const mant: u32 = h & 0x03FF;
    if (exp == 0) {
        if (mant == 0) return @bitCast(sign);
        // Subnormal: mant * 2^-24
        var m: u32 = mant;
        var e: u32 = 127 - 14;
        while ((m & 0x0400) == 0) {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return @bitCast(sign | (e << 23) | (m << 13));
    }
    if (exp == 31) {
        return @bitCast(sign | 0x7F800000 | (mant << 13));
    }
    return @bitCast(sign | ((exp + (127 - 15)) << 23) | (mant << 13));
}

pub fn convertRhoFp16ToF32(src_bytes: []const u8, dst: []f32) void {
    std.debug.assert(src_bytes.len == dst.len * 2);
    for (0..dst.len) |i| {
        const h = std.mem.readInt(u16, src_bytes[i * 2 ..][0..2], .little);
        dst[i] = fp16ToF32(h);
    }
}

pub fn parseAndVerify(raw: []const u8, expect_vocab: u32, expect_hidden: u32) !Header {
    if (raw.len < HEADER_BYTES) return error.TruncatedHeader;
    if (!std.mem.eql(u8, raw[0..8], &MAGIC)) return error.BadMagic;
    const ver = std.mem.readInt(u32, raw[8..12], .little);
    if (ver != VERSION) return error.BadVersion;
    const vocab = std.mem.readInt(u32, raw[12..16], .little);
    const hidden = std.mem.readInt(u32, raw[16..20], .little);
    const rank = std.mem.readInt(u32, raw[20..24], .little);
    const u_type_raw = std.mem.readInt(u32, raw[24..28], .little);
    const reserved = std.mem.readInt(u32, raw[28..32], .little);
    const hdr_crc = std.mem.readInt(u32, raw[32..36], .little);
    const body_crc = std.mem.readInt(u32, raw[36..40], .little);

    if (reserved != 0) return error.BadReserved;
    if (crc32c(raw[0..32]) != hdr_crc) return error.HeaderCrcMismatch;

    const u_type = try UType.fromU32(u_type_raw);
    if (vocab == 0 or hidden == 0 or rank == 0) return error.InvalidShape;
    if (rank > 512 or (rank % 32) != 0) return error.InvalidRank;
    if ((hidden % 512) != 0) return error.InvalidHidden;
    if (expect_vocab > 0 and vocab != expect_vocab) return error.VocabMismatch;
    if (expect_hidden > 0 and hidden != expect_hidden) return error.HiddenMismatch;

    const hdr: Header = .{
        .vocab = vocab,
        .hidden = hidden,
        .rank = rank,
        .u_type = u_type,
        .hdr_crc = hdr_crc,
        .body_crc = body_crc,
    };
    if (raw.len != hdr.expectedFileBytes()) return error.SizeMismatch;
    if (crc32c(raw[HEADER_BYTES..]) != body_crc) return error.BodyCrcMismatch;
    return hdr;
}

/// Scratch buffer layout (in 32-bit words) for `n_slots` tokens (1..4) in `svd_lmhead_body.glsl`.
pub const ScratchLayout = struct {
    slot_words: u32,
    off_z: u32,
    off_norms: u32,
    off_scnt: u32,
    off_sids: u32,
    off_ssc: u32,
    off_ub: u32,
    off_surv: u32,
    total_bytes: usize,

    pub fn compute(vocab: u32, rank: u32, dense_thresh: u32, n_slots: u32) ScratchLayout {
        const align16 = struct {
            fn f(x: u32) u32 {
                return (x + 15) & ~@as(u32, 15);
            }
        }.f;
        const off_z: u32 = 0;
        const off_norms: u32 = align16(off_z + rank);
        const off_scnt: u32 = align16(off_norms + 4);
        const off_sids: u32 = align16(off_scnt + 4);
        const off_ssc: u32 = align16(off_sids + 256);
        const off_ub: u32 = align16(off_ssc + 256);
        const off_surv: u32 = align16(off_ub + vocab);
        const slot_words: u32 = align16(off_surv + dense_thresh);
        return .{
            .slot_words = slot_words,
            .off_z = off_z,
            .off_norms = off_norms,
            .off_scnt = off_scnt,
            .off_sids = off_sids,
            .off_ssc = off_ssc,
            .off_ub = off_ub,
            .off_surv = off_surv,
            .total_bytes = @as(usize, slot_words) * @as(usize, n_slots) * 4,
        };
    }
};

pub fn loadFile(a: std.mem.Allocator, path_z: [*:0]const u8, expect_vocab: u32, expect_hidden: u32) !LoadedSidecar {
    const fd = std.c.open(path_z, .{ .ACCMODE = .RDONLY });
    if (fd < 0) return error.FileOpenFailed;
    defer _ = std.c.close(fd);

    const end_pos = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end_pos < @as(i64, HEADER_BYTES)) return error.TruncatedHeader;
    if (end_pos > @as(i64, 512 * 1024 * 1024)) return error.FileTooLarge;
    if (std.c.lseek(fd, 0, std.c.SEEK.SET) != 0) return error.SeekFailed;

    const fsz: usize = @intCast(end_pos);
    const raw = try a.alloc(u8, fsz);
    errdefer a.free(raw);

    var off: usize = 0;
    while (off < fsz) {
        const n = std.c.read(fd, raw[off..].ptr, fsz - off);
        if (n <= 0) return error.ReadFailed;
        off += @intCast(n);
    }
    const hdr = try parseAndVerify(raw, expect_vocab, expect_hidden);
    return .{ .hdr = hdr, .raw = raw };
}

// ---------- Host unit tests ----------

fn buildSyntheticSidecar(a: std.mem.Allocator, vocab: u32, hidden: u32, rank: u32, u_type: UType) ![]u8 {
    const hdr: Header = .{
        .vocab = vocab,
        .hidden = hidden,
        .rank = rank,
        .u_type = u_type,
        .hdr_crc = 0,
        .body_crc = 0,
    };
    const buf = try a.alloc(u8, hdr.expectedFileBytes());
    @memset(buf, 0);
    @memcpy(buf[0..8], &MAGIC);
    std.mem.writeInt(u32, buf[8..12], VERSION, .little);
    std.mem.writeInt(u32, buf[12..16], vocab, .little);
    std.mem.writeInt(u32, buf[16..20], hidden, .little);
    std.mem.writeInt(u32, buf[20..24], rank, .little);
    std.mem.writeInt(u32, buf[24..28], @intFromEnum(u_type), .little);
    std.mem.writeInt(u32, buf[28..32], 0, .little);
    // Fill body with deterministic pattern
    for (HEADER_BYTES..buf.len) |i| buf[i] = @intCast((i * 37 + 13) & 0xFF);
    const hcrc = crc32c(buf[0..32]);
    const bcrc = crc32c(buf[HEADER_BYTES..]);
    std.mem.writeInt(u32, buf[32..36], hcrc, .little);
    std.mem.writeInt(u32, buf[36..40], bcrc, .little);
    return buf;
}

test "TSSVDLH2 CRC32C matches standard test vector" {
    // IEEE / iSCSI CRC32C("123456789") == 0xE3069283
    try std.testing.expectEqual(@as(u32, 0xE3069283), crc32c("123456789"));
}

test "TSSVDLH2 parseAndVerify accepts valid sidecars and rejects corruption" {
    const a = std.testing.allocator;
    const q8 = try buildSyntheticSidecar(a, 64, 512, 32, .q8_0);
    defer a.free(q8);
    const h8 = try parseAndVerify(q8, 64, 512);
    try std.testing.expectEqual(@as(u32, 64), h8.vocab);
    try std.testing.expectEqual(@as(u32, 32), h8.rank);
    try std.testing.expectEqual(UType.q8_0, h8.u_type);
    try std.testing.expectEqual(@as(usize, 64 * 34), h8.uBytes());

    const q4 = try buildSyntheticSidecar(a, 128, 512, 64, .q4_0);
    defer a.free(q4);
    const h4 = try parseAndVerify(q4, 128, 512);
    try std.testing.expectEqual(@as(usize, 128 * 36), h4.uBytes());

    // Header CRC corruption
    q8[12] ^= 1;
    try std.testing.expectError(error.HeaderCrcMismatch, parseAndVerify(q8, 64, 512));
    q8[12] ^= 1;

    // Body CRC corruption
    q8[q8.len - 1] ^= 0x80;
    try std.testing.expectError(error.BodyCrcMismatch, parseAndVerify(q8, 64, 512));
    q8[q8.len - 1] ^= 0x80;

    // Shape mismatch
    try std.testing.expectError(error.VocabMismatch, parseAndVerify(q8, 128, 512));
    try std.testing.expectError(error.HiddenMismatch, parseAndVerify(q8, 64, 1024));
}

test "fp16ToF32 handles zero, normal, subnormal, negative" {
    try std.testing.expectEqual(@as(f32, 0.0), fp16ToF32(0x0000));
    try std.testing.expectEqual(@as(f32, 1.0), fp16ToF32(0x3C00));
    try std.testing.expectEqual(@as(f32, -2.5), fp16ToF32(0xC100));
    // Smallest positive subnormal = 2^-24
    try std.testing.expectApproxEqAbs(@as(f32, 5.9604645e-8), fp16ToF32(0x0001), 1e-12);
}
