//! tritspeed v2 expert gears: the fixed-size block types routed experts are stored in for the phone engine.
//!
//! Each block holds QK weights and raw fp16 scales. The ternary gears are true {-1, 0, +1} planes times a scale:
//!
//! | Gear       | ggml type id | QK  | Bytes | Bits per weight | Values                                        |
//! |------------|--------------|-----|-------|-----------------|-----------------------------------------------|
//! | `ptq1_0`   | 203          | 128 | 28    | 1.75            | one ternary plane, one scale per 128          |
//! | `ptq2_0`   | 204          | 128 | 56    | 3.5             | two ternary planes, t1*d1 + t2*d2             |
//! | `bitcos1_0`| 205          | 128 | var   | 2-z + 0.125+hdr | lossless BITCOS 1-plane (nz bitmap + signs)   |
//! | `tq1_0`    | 34 (stock)   | 256 | 54    | 1.6875          | one ternary plane, one scale per 256          |
//! | `ts_lm9`   | 200          | 256 | 106   | 3.3125          | 9-entry codebook (not ternary)                |
//! | `ts_lm16`  | 201          | 256 | 130   | 4.0625          | 16-entry codebook (not ternary)               |
//!
//! The decoders reproduce, value for value, llama.cpp's `dequantize_row_tq1_0` and tritspeed's
//! `dequantize_row_ts_{ptq1_0,ptq2_0,lm9,lm16}` (tritspeed patch 0010). `ts_gears_check.sh` compiles those C
//! references and compares every output bit with this file on random blocks.

const std = @import("std");

/// The largest block: decode buffers hold this many floats.
pub const QK: usize = 256;
/// Entries per per-layer-per-plane FP16 scale codebook (`ptq1_cb8`, `ptq2_cb8`, `bitcos1_cb8`).
pub const SCALE_CB_ENTRIES: usize = 256;
/// Number of planes per layer in the scale codebook table (plane 0 = 1p & 2p-p0, plane 1 = 2p-p1).
pub const SCALE_CB_PLANES: usize = 2;

pub const Gear = enum(u8) {
    tq1_0 = 0,
    lm9 = 1,
    lm16 = 2,
    ptq1_0 = 3,
    ptq2_0 = 4,
    bitcos1_0 = 5,
    ptq1_cb8 = 6,
    ptq2_cb8 = 7,
    bitcos1_cb8 = 8,

    /// Weights in one block.
    pub fn qk(g: Gear) usize {
        return switch (g) {
            .tq1_0, .lm9, .lm16 => 256,
            .ptq1_0, .ptq2_0, .bitcos1_0, .ptq1_cb8, .ptq2_cb8, .bitcos1_cb8 => 128,
        };
    }

    /// Bytes of one fixed-size block (0 for variable-length or row-SoA gears like `bitcos1_*` / `ptq*_cb8`).
    pub fn blockBytes(g: Gear) usize {
        return switch (g) {
            .tq1_0 => 54,
            .lm9 => 106,
            .lm16 => 130,
            .ptq1_0 => 28,
            .ptq2_0 => 56,
            .bitcos1_0, .ptq1_cb8, .ptq2_cb8, .bitcos1_cb8 => 0,
        };
    }

    /// True when the gear packs a whole matrix with variable byte length instead of fixed-stride rows.
    pub fn isVariableLength(g: Gear) bool {
        return g == .bitcos1_0 or g == .bitcos1_cb8;
    }

    /// True when the gear indexes a per-layer-per-plane 256-entry FP16 scale codebook with 8-bit indices.
    pub fn usesScaleCb8(g: Gear) bool {
        return g == .ptq1_cb8 or g == .ptq2_cb8 or g == .bitcos1_cb8;
    }

    /// The ggml type id the GGUF stores this gear's tensors as.
    pub fn ggmlType(g: Gear) u32 {
        return switch (g) {
            .tq1_0 => 34,
            .lm9 => 200,
            .lm16 => 201,
            .ptq1_0 => 203,
            .ptq2_0 => 204,
            .bitcos1_0 => 205,
            .ptq1_cb8 => 206,
            .ptq2_cb8 => 207,
            .bitcos1_cb8 => 208,
        };
    }

    pub fn fromGgmlType(t: u32) ?Gear {
        return switch (t) {
            34 => .tq1_0,
            200 => .lm9,
            201 => .lm16,
            203 => .ptq1_0,
            204 => .ptq2_0,
            205 => .bitcos1_0,
            206 => .ptq1_cb8,
            207 => .ptq2_cb8,
            208 => .bitcos1_cb8,
            else => null,
        };
    }

    /// True for the gears made only of {-1, 0, +1} planes and scales.
    pub fn isTernary(g: Gear) bool {
        return switch (g) {
            .tq1_0, .ptq1_0, .ptq2_0, .bitcos1_0, .ptq1_cb8, .ptq2_cb8, .bitcos1_cb8 => true,
            .lm9, .lm16 => false,
        };
    }

    /// Bytes of a row of `n` weights (n a multiple of the gear's block; multiple of 256 for cb8 gears).
    pub fn rowBytes(g: Gear, n: usize) usize {
        std.debug.assert(!g.isVariableLength());
        return switch (g) {
            .ptq1_cb8 => ptq1Cb8RowWords(n) * 4,
            .ptq2_cb8 => ptq1Cb8RowWords(n) * 8,
            else => blk: {
                std.debug.assert(n % g.qk() == 0);
                break :blk (n / g.qk()) * g.blockBytes();
            },
        };
    }
};

/// Number of little-endian u32 words in one plane of a `ptq1_cb8` / `ptq2_cb8` row (`cols % 256 == 0`).
/// Layout per plane: `nb * 6` body words (bytes 0..23/blk), `nb / 2` tail words (bytes 24..25/blk),
/// `(nb + 3) / 4` scale-index words (4 x u8 indices per u32, unused top bytes zero).
pub fn ptq1Cb8RowWords(cols: usize) usize {
    std.debug.assert(cols > 0 and cols % 256 == 0);
    const nb = cols / 128;
    return nb * 6 + (nb / 2) + ((nb + 3) / 4);
}

/// tritspeed's default codebooks (patch 0010, `TS_LM9_CB_DEFAULT` / `TS_LM16_CB_DEFAULT`). A GGUF may override them
/// with `tritspeed.codebook.lm9` / `tritspeed.codebook.lm16`; the pack carries whichever the GGUF used.
pub const lm9_default = [9]f32{ -2.2515, -1.4738, -0.9171, -0.4424, 0.0, 0.4424, 0.9171, 1.4738, 2.2515 };
pub const lm16_default = [16]f32{
    -2.7326, -2.0690, -1.6180, -1.2562, -0.9424, -0.6568, -0.3881, -0.1284,
    0.1284,  0.3881,  0.6568,  0.9424,  1.2562,  1.6180,  2.0690,  2.7326,
};

pub const Codebooks = struct {
    lm9: [9]f32 = lm9_default,
    lm16: [16]f32 = lm16_default,
};

fn halfToF32(lo: u8, hi: u8) f32 {
    const bits: u16 = @as(u16, lo) | (@as(u16, hi) << 8);
    return @floatCast(@as(f16, @bitCast(bits)));
}

/// One base-3 digit, as llama.cpp extracts it: `((uint8_t)(q * pow3[n]) * 3) >> 8`, minus one.
inline fn trit(q: u8, pow3: u8) f32 {
    const shifted: u8 = q *% pow3;
    const xi: i16 = @intCast((@as(u16, shifted) * 3) >> 8);
    return @floatFromInt(xi - 1);
}

/// Decode one `tq1_0` block (54 bytes) into 256 floats.
pub fn decodeTq1_0(blk: []const u8, out: *[QK]f32) void {
    std.debug.assert(blk.len >= 54);
    const qs = blk[0..48];
    const qh = blk[48..52];
    const d = halfToF32(blk[52], blk[53]);
    const pow3 = [6]u8{ 1, 3, 9, 27, 81, 243 };
    var o: usize = 0;
    // qs[0..32]: 5 trits each, digit-major (all of digit 0, then digit 1, ...).
    for (0..5) |n| {
        for (0..32) |m| {
            out[o] = trit(qs[m], pow3[n]) * d;
            o += 1;
        }
    }
    // qs[32..48]: 5 trits each, the same order over 16 bytes.
    for (0..5) |n| {
        for (0..16) |m| {
            out[o] = trit(qs[32 + m], pow3[n]) * d;
            o += 1;
        }
    }
    // qh[0..4]: 4 trits each.
    for (0..4) |n| {
        for (0..4) |j| {
            out[o] = trit(qh[j], pow3[n]) * d;
            o += 1;
        }
    }
    std.debug.assert(o == QK);
}

/// Decode one `ts_lm9` block (106 bytes) into 256 floats with codebook `cb`.
pub fn decodeLm9(blk: []const u8, cb: *const [9]f32, out: *[QK]f32) void {
    std.debug.assert(blk.len >= 106);
    const d = halfToF32(blk[104], blk[105]);
    // qs: 48 little-endian u16, each five base-9 digits read by repeated "multiply by 9, take the top 16 bits".
    for (0..32) |m| {
        var w: u32 = std.mem.readInt(u16, blk[2 * m ..][0..2], .little);
        for (0..5) |n| {
            const p = w * 9;
            const dig: u32 = p >> 16;
            w = p & 0xFFFF;
            out[n * 32 + m] = cb[if (dig < 9) dig else 4] * d;
        }
    }
    for (0..16) |m| {
        var w: u32 = std.mem.readInt(u16, blk[2 * (32 + m) ..][0..2], .little);
        for (0..5) |n| {
            const p = w * 9;
            const dig: u32 = p >> 16;
            w = p & 0xFFFF;
            out[160 + n * 16 + m] = cb[if (dig < 9) dig else 4] * d;
        }
    }
    const qh = blk[96..104];
    for (0..8) |j| {
        const lo: u8 = qh[j] & 0x0F;
        const hi: u8 = qh[j] >> 4;
        out[240 + j] = cb[if (lo < 9) lo else 4] * d;
        out[248 + j] = cb[if (hi < 9) hi else 4] * d;
    }
}

/// Decode one `ts_lm16` block (130 bytes) into 256 floats with codebook `cb`.
pub fn decodeLm16(blk: []const u8, cb: *const [16]f32, out: *[QK]f32) void {
    std.debug.assert(blk.len >= 130);
    const d = halfToF32(blk[128], blk[129]);
    for (0..8) |g| {
        for (0..16) |j| {
            const b = blk[16 * g + j];
            out[32 * g + j] = cb[b & 0x0F] * d;
            out[32 * g + 16 + j] = cb[b >> 4] * d;
        }
    }
}

/// One 128-weight ternary plane (28 bytes: 26 bytes of trits, fp16 scale), as tritspeed's
/// `ggml_ts_dequant_ptq1_0_block`: written into `out`, or added to it when `accumulate`.
fn ptqPlane(blk: []const u8, out: *[128]f32, accumulate: bool) void {
    std.debug.assert(blk.len >= 28);
    const d = halfToF32(blk[26], blk[27]);
    const pow3 = [5]u8{ 1, 3, 9, 27, 81 };
    const Part = struct { first: usize, bytes: usize, digits: usize, base: usize };
    const parts = [3]Part{
        .{ .first = 0, .bytes = 16, .digits = 5, .base = 0 },
        .{ .first = 16, .bytes = 8, .digits = 5, .base = 80 },
        .{ .first = 24, .bytes = 2, .digits = 4, .base = 120 },
    };
    for (parts) |p| {
        for (0..p.digits) |n| {
            for (0..p.bytes) |m| {
                const v = trit(blk[p.first + m], pow3[n]) * d;
                const i = p.base + n * p.bytes + m;
                if (accumulate) out[i] += v else out[i] = v;
            }
        }
    }
}

/// Decode one `ptq1_0` block (28 bytes) into 128 floats.
pub fn decodePtq1_0(blk: []const u8, out: *[128]f32) void {
    ptqPlane(blk, out, false);
}

/// Decode one `ptq2_0` block (two planes, 56 bytes) into 128 floats: plane 1, then plane 2 added.
pub fn decodePtq2_0(blk: []const u8, out: *[128]f32) void {
    std.debug.assert(blk.len >= 56);
    ptqPlane(blk[0..28], out, false);
    ptqPlane(blk[28..56], out, true);
}

/// Decode one block of gear `g` into `out[0 .. g.qk()]`.
pub fn decodeBlock(g: Gear, blk: []const u8, cbs: *const Codebooks, out: []f32) void {
    std.debug.assert(out.len >= g.qk());
    switch (g) {
        .tq1_0 => decodeTq1_0(blk, out[0..256]),
        .lm9 => decodeLm9(blk, &cbs.lm9, out[0..256]),
        .lm16 => decodeLm16(blk, &cbs.lm16, out[0..256]),
        .ptq1_0 => decodePtq1_0(blk, out[0..128]),
        .ptq2_0 => decodePtq2_0(blk, out[0..128]),
        .bitcos1_0, .ptq1_cb8, .ptq2_cb8, .bitcos1_cb8 => unreachable, // use matrix/cb8 decoders
    }
}

/// Decode a row of `out.len` weights (a multiple of the gear's block) stored as consecutive blocks of gear `g`.
pub fn decodeRow(g: Gear, row: []const u8, cbs: *const Codebooks, out: []f32) void {
    std.debug.assert(!g.isVariableLength());
    const qk = g.qk();
    std.debug.assert(out.len % qk == 0);
    const nb = out.len / qk;
    std.debug.assert(row.len >= nb * g.blockBytes());
    for (0..nb) |b| {
        decodeBlock(g, row[b * g.blockBytes() ..][0..g.blockBytes()], cbs, out[b * qk ..][0..qk]);
    }
}

// ---------------------------------------------------------------- BITCOS 1-plane matrix format
//
// Lossless bit-compacted one-plane ternary matrix (`rows` x `cols`, `cols % 128 == 0`, `nb = cols / 128`).
// Stored as a contiguous sequence of little-endian u32 words:
//   word[0]                    : proj_words (u32) = total u32 words in this matrix (byte_len / 4)
//   word[1 .. 1 + rows]        : row_sign_bit[0..rows] (u32) = starting bit index in `signs` for row r
//   word[nz_base .. sc_base]   : nonzero bitmaps, rows * nb * 4 u32 words (128 bits/block, bit (i&31) of word (i>>5))
//   word[sc_base .. sign_base] : packed fp16 scales, (rows * nb + 1) / 2 u32 words (row-major; lo=even idx, hi=odd idx)
//   word[sign_base .. end]     : compacted sign bitstream, (total_nnz >> 5) + 2 u32 words (1 => +1, 0 => -1;
//                                +2 trailing zero sentinel words so unbranched sw_idx+1 shader reads stay in-bounds).

/// Number of u32 words before the compacted sign bitstream for a `rows x cols` BITCOS matrix.
pub fn bitcosFixedWords(rows: u64, cols: u64) ?u64 {
    if (rows == 0 or cols == 0 or cols % 128 != 0) return null;
    const nb = cols / 128;
    const total_blks = std.math.mul(u64, rows, nb) catch return null;
    const nz_words = std.math.mul(u64, total_blks, 4) catch return null;
    const sc_words = (std.math.add(u64, total_blks, 1) catch return null) / 2;
    const hdr_words = std.math.add(u64, 1, rows) catch return null;
    const a = std.math.add(u64, hdr_words, nz_words) catch return null;
    return std.math.add(u64, a, sc_words) catch return null;
}

/// Minimum valid byte size of a `rows x cols` BITCOS matrix (all weights zero: 2 sentinel sign words).
pub fn minBitcosBytes(rows: u64, cols: u64) ?u64 {
    const fixed = bitcosFixedWords(rows, cols) orelse return null;
    const words = std.math.add(u64, fixed, 2) catch return null;
    return std.math.mul(u64, words, 4) catch return null;
}

/// Maximum valid byte size of a `rows x cols` BITCOS matrix (all weights nonzero: (rows*cols >> 5) + 2 sign words).
pub fn maxBitcosBytes(rows: u64, cols: u64) ?u64 {
    const fixed = bitcosFixedWords(rows, cols) orelse return null;
    const max_nnz = std.math.mul(u64, rows, cols) catch return null;
    const max_sign_words = std.math.add(u64, max_nnz >> 5, 2) catch return null;
    const words = std.math.add(u64, fixed, max_sign_words) catch return null;
    return std.math.mul(u64, words, 4) catch return null;
}

inline fn readU32Le(data: []const u8, word_idx: usize) u32 {
    return std.mem.readInt(u32, data[word_idx * 4 ..][0..4], .little);
}

inline fn writeU32Le(data: []u8, word_idx: usize, v: u32) void {
    std.mem.writeInt(u32, data[word_idx * 4 ..][0..4], v, .little);
}

/// Structural integrity check for a `rows x cols` BITCOS matrix buffer.
pub fn validateBitcos1_0Matrix(data: []const u8, rows: usize, cols: usize) bool {
    if (data.len % 4 != 0) return false;
    const min_b = minBitcosBytes(rows, cols) orelse return false;
    const max_b = maxBitcosBytes(rows, cols) orelse return false;
    if (data.len < min_b or data.len > max_b) return false;
    const total_words = data.len / 4;
    if (readU32Le(data, 0) != total_words) return false;

    const nb = cols / 128;
    const nz_base: usize = 1 + rows;
    const sc_base: usize = nz_base + rows * nb * 4;
    const sign_base: usize = sc_base + (rows * nb + 1) / 2;
    const sign_words = total_words - sign_base;

    var acc_nnz: u64 = 0;
    for (0..rows) |r| {
        const want_off = readU32Le(data, 1 + r);
        if (want_off != acc_nnz) return false;
        const nz_row = nz_base + r * nb * 4;
        for (0..nb * 4) |wi| {
            acc_nnz += @popCount(readU32Le(data, nz_row + wi));
        }
    }
    const want_sign_words: u64 = (acc_nnz >> 5) + 2;
    if (sign_words != want_sign_words) return false;
    // Last sentinel word must be zero; bits above acc_nnz in the partial word must be zero.
    if (readU32Le(data, total_words - 1) != 0) return false;
    const tail_bits: u5 = @intCast(acc_nnz & 31);
    const tail_word = readU32Le(data, sign_base + @as(usize, @intCast(acc_nnz >> 5)));
    if (tail_bits == 0) {
        if (tail_word != 0) return false;
    } else {
        if ((tail_word >> tail_bits) != 0) return false;
    }
    return true;
}

/// Decode a `rows x cols` BITCOS one-plane matrix into row-major `out[0 .. rows * cols]`.
/// Bit-exact with `decodePtq1_0` on the same ternary weights and fp16 block scales.
pub fn decodeBitcos1_0Matrix(data: []const u8, rows: usize, cols: usize, out: []f32) void {
    std.debug.assert(cols % 128 == 0);
    std.debug.assert(out.len == rows * cols);
    std.debug.assert(validateBitcos1_0Matrix(data, rows, cols));

    const nb = cols / 128;
    const nz_base: usize = 1 + rows;
    const sc_base: usize = nz_base + rows * nb * 4;
    const sign_base: usize = sc_base + (rows * nb + 1) / 2;

    for (0..rows) |r| {
        var sbit: usize = readU32Le(data, 1 + r);
        const nz_row = nz_base + r * nb * 4;
        const out_row = out[r * cols ..][0..cols];
        for (0..nb) |blk| {
            const sc_idx = r * nb + blk;
            const sc_w = readU32Le(data, sc_base + (sc_idx >> 1));
            const sc_u16: u16 = if ((sc_idx & 1) == 0) @truncate(sc_w) else @truncate(sc_w >> 16);
            const d: f32 = @floatCast(@as(f16, @bitCast(sc_u16)));
            const blk_out = out_row[blk * 128 ..][0..128];
            for (0..4) |wi| {
                const nz = readU32Le(data, nz_row + blk * 4 + wi);
                for (0..32) |bi| {
                    const out_i = wi * 32 + bi;
                    if (((nz >> @intCast(bi)) & 1) == 0) {
                        blk_out[out_i] = 0.0 * d;
                    } else {
                        const sw = readU32Le(data, sign_base + (sbit >> 5));
                        const sb = (sw >> @intCast(sbit & 31)) & 1;
                        const t: f32 = if (sb != 0) 1.0 else -1.0;
                        blk_out[out_i] = t * d;
                        sbit += 1;
                    }
                }
            }
        }
    }
}

/// Extract the 128 raw trits `{-1, 0, +1}` (as `i8`) and raw `u16` fp16 scale bits from one 28-byte `ptq1_0` block.
pub fn unpackPtq1_0Trits(blk: []const u8, trits_out: *[128]i8) u16 {
    std.debug.assert(blk.len >= 28);
    const pow3 = [5]u8{ 1, 3, 9, 27, 81 };
    const Part = struct { first: usize, bytes: usize, digits: usize, base: usize };
    const parts = [3]Part{
        .{ .first = 0, .bytes = 16, .digits = 5, .base = 0 },
        .{ .first = 16, .bytes = 8, .digits = 5, .base = 80 },
        .{ .first = 24, .bytes = 2, .digits = 4, .base = 120 },
    };
    for (parts) |p| {
        for (0..p.digits) |n| {
            for (0..p.bytes) |m| {
                const shifted: u8 = blk[p.first + m] *% pow3[n];
                const xi: i8 = @intCast((@as(u16, shifted) * 3) >> 8);
                trits_out[p.base + n * p.bytes + m] = xi - 1;
            }
        }
    }
    return std.mem.readInt(u16, blk[26..28], .little);
}

/// Losslessly transcode a `rows x cols` `ptq1_0` matrix into a BITCOS `bitcos1_0` matrix.
pub fn encodeBitcos1_0FromPtq1(a: std.mem.Allocator, ptq1: []const u8, rows: usize, cols: usize) ![]u8 {
    std.debug.assert(rows > 0 and cols > 0 and cols % 128 == 0);
    const nb = cols / 128;
    std.debug.assert(ptq1.len == rows * nb * 28);

    const row_offs = try a.alloc(u32, rows);
    defer a.free(row_offs);
    const nz_words = try a.alloc(u32, rows * nb * 4);
    defer a.free(nz_words);
    const sc_words = try a.alloc(u32, (rows * nb + 1) / 2);
    defer a.free(sc_words);
    @memset(sc_words, 0);

    var sign_words_list: std.ArrayList(u32) = .empty;
    defer sign_words_list.deinit(a);
    var cur_word: u32 = 0;
    var cur_bit: u5 = 0;
    var total_nnz: u32 = 0;

    var trits: [128]i8 = undefined;
    for (0..rows) |r| {
        row_offs[r] = total_nnz;
        for (0..nb) |blk| {
            const b_off = (r * nb + blk) * 28;
            const sc_u16 = unpackPtq1_0Trits(ptq1[b_off..][0..28], &trits);
            const sc_idx = r * nb + blk;
            if ((sc_idx & 1) == 0) {
                sc_words[sc_idx >> 1] |= @as(u32, sc_u16);
            } else {
                sc_words[sc_idx >> 1] |= (@as(u32, sc_u16) << 16);
            }
            for (0..4) |wi| {
                var nz: u32 = 0;
                for (0..32) |bi| {
                    const t = trits[wi * 32 + bi];
                    if (t != 0) {
                        nz |= (@as(u32, 1) << @intCast(bi));
                        if (t > 0) cur_word |= (@as(u32, 1) << cur_bit);
                        total_nnz += 1;
                        if (cur_bit == 31) {
                            try sign_words_list.append(a, cur_word);
                            cur_word = 0;
                            cur_bit = 0;
                        } else {
                            cur_bit += 1;
                        }
                    }
                }
                nz_words[(r * nb + blk) * 4 + wi] = nz;
            }
        }
    }
    // Always append the partial/zero word plus one extra zero sentinel word => (total_nnz >> 5) + 2 words.
    try sign_words_list.append(a, cur_word);
    try sign_words_list.append(a, 0);

    const fixed_words: usize = 1 + rows + nz_words.len + sc_words.len;
    const total_words: usize = fixed_words + sign_words_list.items.len;
    const out = try a.alloc(u8, total_words * 4);
    writeU32Le(out, 0, @intCast(total_words));
    for (row_offs, 0..) |ro, r| writeU32Le(out, 1 + r, ro);
    var pos: usize = 1 + rows;
    for (nz_words) |w| {
        writeU32Le(out, pos, w);
        pos += 1;
    }
    for (sc_words) |w| {
        writeU32Le(out, pos, w);
        pos += 1;
    }
    for (sign_words_list.items) |w| {
        writeU32Le(out, pos, w);
        pos += 1;
    }
    std.debug.assert(pos == total_words);
    return out;
}

// ---------------------------------------------------------------- 8-bit scale codebook gears (ptq1_cb8, ptq2_cb8, bitcos1_cb8)

/// Convert raw little-endian FP16 codebook bytes into f32 entries, returning false if any entry is non-finite.
pub fn decodeScaleCbF16(raw_f16: []const u8, out_f32: []f32) bool {
    if (raw_f16.len != out_f32.len * 2) return false;
    for (0..out_f32.len) |i| {
        const v = halfToF32(raw_f16[i * 2], raw_f16[i * 2 + 1]);
        if (!std.math.isFinite(v)) return false;
        out_f32[i] = v;
    }
    return true;
}

/// Convert raw little-endian FP16 codebook bytes into both raw u16 FP16 bits and f32 entries,
/// returning false if any entry is non-finite.
pub fn decodeScaleCbF16Raw(raw_f16: []const u8, out_f16: []u16, out_f32: []f32) bool {
    if (raw_f16.len != out_f32.len * 2 or out_f16.len != out_f32.len) return false;
    for (0..out_f32.len) |i| {
        const bits: u16 = std.mem.readInt(u16, raw_f16[i * 2 ..][0..2], .little);
        const v: f32 = @floatCast(@as(f16, @bitCast(bits)));
        if (!std.math.isFinite(v)) return false;
        out_f16[i] = bits;
        out_f32[i] = v;
    }
    return true;
}

/// Exact inverse LUTs for `trit(q, pow3[n])` packing 5 base-3 digits (0..242) or 4 base-3 digits (0..80)
/// into one byte, bit-identical to `packPtq1Block` and `build_sinkguard_pack.py`.
const base3_lut5: [243]u8 = blk: {
    @setEvalBranchQuota(20000);
    var lut: [243]u8 = @splat(0);
    var seen: [243]bool = @splat(false);
    const pow3 = [5]u8{ 1, 3, 9, 27, 81 };
    for (0..256) |q_u| {
        const q: u8 = @intCast(q_u);
        var idx: usize = 0;
        for (0..5) |n| {
            const shifted: u8 = q *% pow3[n];
            const dig: usize = (@as(usize, shifted) * 3) >> 8;
            idx = idx * 3 + dig;
        }
        if (!seen[idx]) {
            lut[idx] = q;
            seen[idx] = true;
        }
    }
    for (seen) |ok| if (!ok) @compileError("incomplete base3_lut5");
    break :blk lut;
};

const base3_lut4: [81]u8 = blk: {
    @setEvalBranchQuota(20000);
    var lut: [81]u8 = @splat(0);
    var seen: [81]bool = @splat(false);
    const pow3 = [4]u8{ 1, 3, 9, 27 };
    for (0..256) |q_u| {
        const q: u8 = @intCast(q_u);
        var idx: usize = 0;
        for (0..4) |n| {
            const shifted: u8 = q *% pow3[n];
            const dig: usize = (@as(usize, shifted) * 3) >> 8;
            idx = idx * 3 + dig;
        }
        if (!seen[idx]) {
            lut[idx] = q;
            seen[idx] = true;
        }
    }
    for (seen) |ok| if (!ok) @compileError("incomplete base3_lut4");
    break :blk lut;
};

/// Expand rows `[r0..r1)` of a `rows x cols` `ptq1_cb8` matrix directly into plain `ptq1_0` rows
/// (`(r1 - r0) * (cols/128) * 28` bytes), using 128-bit/64-bit SIMD vector copies (ARM64 NEON on aarch64)
/// and 4-block unrolling to read 4 scale indices (1 u32) and 4 tails (1 u64) per iteration.
/// Byte-for-byte identical to a `ptq1_0` reference pack holding the codebook-rounded scales.
pub fn expandPtq1Cb8RowsToPtq1(
    src: []const u8,
    cb0_f16: *const [SCALE_CB_ENTRIES]u16,
    rows: usize,
    cols: usize,
    r0: usize,
    r1: usize,
    dst_rows: []u8,
) void {
    std.debug.assert(rows > 0 and cols > 0 and cols % 256 == 0);
    std.debug.assert(r0 <= r1 and r1 <= rows);
    const n_rows = r1 - r0;
    if (n_rows == 0) return;
    const nb = cols / 128;
    const src_row_b = ptq1Cb8RowWords(cols) * 4;
    const dst_row_b = nb * 28;
    std.debug.assert(src.len >= rows * src_row_b and dst_rows.len >= n_rows * dst_row_b);
    const body_b = nb * 24;
    const sc_off = body_b + nb * 2;
    const V16 = @Vector(16, u8);
    const V8 = @Vector(8, u8);

    for (r0..r1) |r| {
        const srow = src[r * src_row_b ..][0..src_row_b];
        const drow = dst_rows[(r - r0) * dst_row_b ..][0..dst_row_b];
        const tails = srow[body_b..][0 .. nb * 2];
        const sc_idxs = srow[sc_off..][0..nb];

        var b: usize = 0;
        while (b + 4 <= nb) : (b += 4) {
            const sc4 = std.mem.readInt(u32, srow[sc_off + b ..][0..4], .little);
            const t4 = std.mem.readInt(u64, tails[b * 2 ..][0..8], .little);
            inline for (0..4) |k| {
                const sb = srow[(b + k) * 24 ..][0..24];
                const db = drow[(b + k) * 28 ..][0..28];
                const v16: V16 = sb[0..16].*;
                const v8: V8 = sb[16..24].*;
                db[0..16].* = @as([16]u8, v16);
                db[16..24].* = @as([8]u8, v8);
                const tail_u16: u16 = @truncate(t4 >> (k * 16));
                const sc_i: u8 = @truncate(sc4 >> (k * 8));
                const packed_ts: u32 = @as(u32, tail_u16) | (@as(u32, cb0_f16[sc_i]) << 16);
                std.mem.writeInt(u32, db[24..28], packed_ts, .little);
            }
        }
        while (b < nb) : (b += 1) {
            const sb = srow[b * 24 ..][0..24];
            const db = drow[b * 28 ..][0..28];
            const v16: V16 = sb[0..16].*;
            const v8: V8 = sb[16..24].*;
            db[0..16].* = @as([16]u8, v16);
            db[16..24].* = @as([8]u8, v8);
            const tail_u16 = std.mem.readInt(u16, tails[b * 2 ..][0..2], .little);
            const packed_ts: u32 = @as(u32, tail_u16) | (@as(u32, cb0_f16[sc_idxs[b]]) << 16);
            std.mem.writeInt(u32, db[24..28], packed_ts, .little);
        }
    }
}

/// Expand a `rows x cols` `ptq1_cb8` matrix directly into a plain `ptq1_0` matrix (`rows * (cols/128) * 28` bytes),
/// replacing 8-bit codebook indices with their raw FP16 scales from `cb0_f16`. Byte-for-byte identical to a
/// `ptq1_0` reference pack holding the codebook-rounded scales.
pub fn expandPtq1Cb8MatrixToPtq1(
    src: []const u8,
    cb0_f16: *const [SCALE_CB_ENTRIES]u16,
    rows: usize,
    cols: usize,
    dst: []u8,
) void {
    expandPtq1Cb8RowsToPtq1(src, cb0_f16, rows, cols, 0, rows, dst);
}

/// Expand rows `[r0..r1)` of a `rows x cols` `ptq2_cb8` matrix directly into plain `ptq2_0` rows
/// (`(r1 - r0) * (cols/128) * 56` bytes), interleaving plane 0 (`cb0_f16`) and plane 1 (`cb1_f16`)
/// using 128-bit/64-bit SIMD copies (NEON on aarch64) and 4-block unrolling.
pub fn expandPtq2Cb8RowsToPtq2(
    src: []const u8,
    cb0_f16: *const [SCALE_CB_ENTRIES]u16,
    cb1_f16: *const [SCALE_CB_ENTRIES]u16,
    rows: usize,
    cols: usize,
    r0: usize,
    r1: usize,
    dst_rows: []u8,
) void {
    std.debug.assert(rows > 0 and cols > 0 and cols % 256 == 0);
    std.debug.assert(r0 <= r1 and r1 <= rows);
    const n_rows = r1 - r0;
    if (n_rows == 0) return;
    const nb = cols / 128;
    const plane_b = ptq1Cb8RowWords(cols) * 4;
    const src_row_b = plane_b * 2;
    const dst_row_b = nb * 56;
    std.debug.assert(src.len >= rows * src_row_b and dst_rows.len >= n_rows * dst_row_b);
    const body_b = nb * 24;
    const sc_off = body_b + nb * 2;
    const V16 = @Vector(16, u8);
    const V8 = @Vector(8, u8);

    for (r0..r1) |r| {
        const s0 = src[r * src_row_b ..][0..plane_b];
        const s1 = src[r * src_row_b + plane_b ..][0..plane_b];
        const drow = dst_rows[(r - r0) * dst_row_b ..][0..dst_row_b];
        const tail0 = s0[body_b..][0 .. nb * 2];
        const idx0_row = s0[sc_off..][0..nb];
        const tail1 = s1[body_b..][0 .. nb * 2];
        const idx1_row = s1[sc_off..][0..nb];

        var b: usize = 0;
        while (b + 4 <= nb) : (b += 4) {
            const sc4_0 = std.mem.readInt(u32, s0[sc_off + b ..][0..4], .little);
            const t4_0 = std.mem.readInt(u64, tail0[b * 2 ..][0..8], .little);
            const sc4_1 = std.mem.readInt(u32, s1[sc_off + b ..][0..4], .little);
            const t4_1 = std.mem.readInt(u64, tail1[b * 2 ..][0..8], .little);
            inline for (0..4) |k| {
                const db = drow[(b + k) * 56 ..][0..56];
                const sb0 = s0[(b + k) * 24 ..][0..24];
                const v0_16: V16 = sb0[0..16].*;
                const v0_8: V8 = sb0[16..24].*;
                db[0..16].* = @as([16]u8, v0_16);
                db[16..24].* = @as([8]u8, v0_8);
                const tu0: u16 = @truncate(t4_0 >> (k * 16));
                const si0: u8 = @truncate(sc4_0 >> (k * 8));
                std.mem.writeInt(u32, db[24..28], @as(u32, tu0) | (@as(u32, cb0_f16[si0]) << 16), .little);

                const sb1 = s1[(b + k) * 24 ..][0..24];
                const v1_16: V16 = sb1[0..16].*;
                const v1_8: V8 = sb1[16..24].*;
                db[28..44].* = @as([16]u8, v1_16);
                db[44..52].* = @as([8]u8, v1_8);
                const tu1: u16 = @truncate(t4_1 >> (k * 16));
                const si1: u8 = @truncate(sc4_1 >> (k * 8));
                std.mem.writeInt(u32, db[52..56], @as(u32, tu1) | (@as(u32, cb1_f16[si1]) << 16), .little);
            }
        }
        while (b < nb) : (b += 1) {
            const db = drow[b * 56 ..][0..56];
            const sb0 = s0[b * 24 ..][0..24];
            const v0_16: V16 = sb0[0..16].*;
            const v0_8: V8 = sb0[16..24].*;
            db[0..16].* = @as([16]u8, v0_16);
            db[16..24].* = @as([8]u8, v0_8);
            const tu0 = std.mem.readInt(u16, tail0[b * 2 ..][0..2], .little);
            std.mem.writeInt(u32, db[24..28], @as(u32, tu0) | (@as(u32, cb0_f16[idx0_row[b]]) << 16), .little);

            const sb1 = s1[b * 24 ..][0..24];
            const v1_16: V16 = sb1[0..16].*;
            const v1_8: V8 = sb1[16..24].*;
            db[28..44].* = @as([16]u8, v1_16);
            db[44..52].* = @as([8]u8, v1_8);
            const tu1 = std.mem.readInt(u16, tail1[b * 2 ..][0..2], .little);
            std.mem.writeInt(u32, db[52..56], @as(u32, tu1) | (@as(u32, cb1_f16[idx1_row[b]]) << 16), .little);
        }
    }
}

/// Expand a `rows x cols` `ptq2_cb8` matrix directly into a plain `ptq2_0` matrix (`rows * (cols/128) * 56` bytes),
/// interleaving plane 0 (`cb0_f16`) and plane 1 (`cb1_f16`) into 56-byte `ptq2_0` blocks. Byte-for-byte identical
/// to a `ptq2_0` reference pack holding the codebook-rounded scales.
pub fn expandPtq2Cb8MatrixToPtq2(
    src: []const u8,
    cb0_f16: *const [SCALE_CB_ENTRIES]u16,
    cb1_f16: *const [SCALE_CB_ENTRIES]u16,
    rows: usize,
    cols: usize,
    dst: []u8,
) void {
    expandPtq2Cb8RowsToPtq2(src, cb0_f16, cb1_f16, rows, cols, 0, rows, dst);
}

/// Expand rows `[r0..r1)` of a `rows x cols` `bitcos1_cb8` variable-length matrix directly into plain
/// `ptq1_0` rows (`(r1 - r0) * (cols/128) * 28` bytes), using per-row `row_sign_bit[r]` offsets for
/// lock-free parallel row-range decoding across worker threads, sparse `@ctz` bit-iteration, and SIMD
/// (NEON `@Vector(16, u8)` / `@Vector(8, u8)`) base-3 index packing. Returns false on corrupt headers/bounds.
pub fn expandBitcos1Cb8RowsToPtq1(
    src: []const u8,
    cb0_f16: *const [SCALE_CB_ENTRIES]u16,
    rows: usize,
    cols: usize,
    r0: usize,
    r1: usize,
    dst_rows: []u8,
) bool {
    if (rows == 0 or cols == 0 or cols % 128 != 0) return false;
    if (r0 > r1 or r1 > rows) return false;
    if (src.len % 4 != 0) return false;
    const min_b = minBitcosCb8Bytes(rows, cols) orelse return false;
    const max_b = maxBitcosCb8Bytes(rows, cols) orelse return false;
    if (src.len < min_b or src.len > max_b) return false;
    const total_words = src.len / 4;
    if (readU32Le(src, 0) != total_words) return false;

    const n_rows = r1 - r0;
    const nb = cols / 128;
    const dst_need = n_rows * nb * 28;
    if (dst_rows.len < dst_need) return false;
    if (n_rows == 0) return true;

    const nz_base: usize = 1 + rows;
    const sc_base: usize = nz_base + rows * nb * 4;
    const sign_base: usize = sc_base + (rows * nb + 3) / 4;
    const sign_words = total_words - sign_base;
    if (sign_words < 2) return false;
    const max_sign_bits: usize = (sign_words - 1) * 32;

    const V16 = @Vector(16, u8);
    const V8 = @Vector(8, u8);
    const v16_81: V16 = @splat(81);
    const v16_27: V16 = @splat(27);
    const v16_9: V16 = @splat(9);
    const v16_3: V16 = @splat(3);
    const v8_81: V8 = @splat(81);
    const v8_27: V8 = @splat(27);
    const v8_9: V8 = @splat(9);
    const v8_3: V8 = @splat(3);

    var digits: [128]u8 = undefined;
    for (r0..r1) |r| {
        var sbit: usize = readU32Le(src, 1 + r);
        if (sbit > max_sign_bits) return false;
        var cur_w_idx: usize = sbit >> 5;
        var cur_sw: u32 = readU32Le(src, sign_base + cur_w_idx);
        const nz_row = nz_base + r * nb * 4;
        const drow = dst_rows[(r - r0) * nb * 28 ..][0 .. nb * 28];
        for (0..nb) |blk| {
            const sc_idx = r * nb + blk;
            const sc_w = readU32Le(src, sc_base + (sc_idx >> 2));
            const cb_idx: u8 = @truncate(sc_w >> @intCast((sc_idx & 3) * 8));
            const sc_u16: u16 = cb0_f16[cb_idx];

            @memset(&digits, 1);
            for (0..4) |wi| {
                const nz = readU32Le(src, nz_row + blk * 4 + wi);
                if (nz == 0) continue;
                const pop: usize = @popCount(nz);
                if (sbit + pop > max_sign_bits) return false;
                var m_nz = nz;
                while (m_nz != 0) {
                    const bi: usize = @ctz(m_nz);
                    m_nz &= m_nz - 1;
                    const w_idx = sbit >> 5;
                    if (w_idx != cur_w_idx) {
                        cur_w_idx = w_idx;
                        cur_sw = readU32Le(src, sign_base + cur_w_idx);
                    }
                    const sb: u8 = @truncate((cur_sw >> @intCast(sbit & 31)) & 1);
                    digits[wi * 32 + bi] = sb << 1; // 0 => -1, 2 => +1
                    sbit += 1;
                }
            }

            const out_blk = drow[blk * 28 ..][0..28];
            const d0_16: V16 = digits[0..16].*;
            const d1_16: V16 = digits[16..32].*;
            const d2_16: V16 = digits[32..48].*;
            const d3_16: V16 = digits[48..64].*;
            const d4_16: V16 = digits[64..80].*;
            const ix16: [16]u8 = @as([16]u8, d0_16 * v16_81 + d1_16 * v16_27 + d2_16 * v16_9 + d3_16 * v16_3 + d4_16);
            inline for (0..16) |m| out_blk[m] = base3_lut5[ix16[m]];

            const d0_8: V8 = digits[80..88].*;
            const d1_8: V8 = digits[88..96].*;
            const d2_8: V8 = digits[96..104].*;
            const d3_8: V8 = digits[104..112].*;
            const d4_8: V8 = digits[112..120].*;
            const ix8: [8]u8 = @as([8]u8, d0_8 * v8_81 + d1_8 * v8_27 + d2_8 * v8_9 + d3_8 * v8_3 + d4_8);
            inline for (0..8) |m| out_blk[16 + m] = base3_lut5[ix8[m]];

            inline for (0..2) |m| {
                const ix = @as(usize, digits[120 + m]) * 27 + @as(usize, digits[122 + m]) * 9 + @as(usize, digits[124 + m]) * 3 + digits[126 + m];
                out_blk[24 + m] = base3_lut4[ix];
            }
            std.mem.writeInt(u16, out_blk[26..28], sc_u16, .little);
        }
    }
    return true;
}

/// Expand a `rows x cols` `bitcos1_cb8` variable-length matrix directly into a plain `ptq1_0` matrix
/// (`rows * (cols/128) * 28` bytes), decoding BITCOS nonzero/sign bitstreams and looking up FP16 scales
/// from `cb0_f16` in a single pass. Returns false if `src` fails structural bounds checks.
pub fn expandBitcos1Cb8MatrixToPtq1(
    src: []const u8,
    cb0_f16: *const [SCALE_CB_ENTRIES]u16,
    rows: usize,
    cols: usize,
    dst: []u8,
) bool {
    return expandBitcos1Cb8RowsToPtq1(src, cb0_f16, rows, cols, 0, rows, dst);
}

/// Decode one plane of a `ptq1_cb8` / `ptq2_cb8` row (`ptq1Cb8RowWords(out.len) * 4` bytes) with codebook `cb`.
fn decodePtqCb8PlaneRow(plane_row: []const u8, cb: *const [SCALE_CB_ENTRIES]f32, out: []f32, accumulate: bool) void {
    const cols = out.len;
    std.debug.assert(cols > 0 and cols % 256 == 0);
    const nb = cols / 128;
    const body_bytes = nb * 24;
    const tail_bytes = nb * 2;
    const sc_off = body_bytes + tail_bytes;
    std.debug.assert(plane_row.len >= ptq1Cb8RowWords(cols) * 4);
    const pow3 = [5]u8{ 1, 3, 9, 27, 81 };
    const Part = struct { first: usize, bytes: usize, digits: usize, base: usize, in_tail: bool };
    const parts = [3]Part{
        .{ .first = 0, .bytes = 16, .digits = 5, .base = 0, .in_tail = false },
        .{ .first = 16, .bytes = 8, .digits = 5, .base = 80, .in_tail = false },
        .{ .first = 0, .bytes = 2, .digits = 4, .base = 120, .in_tail = true },
    };
    for (0..nb) |blk| {
        const d = cb[plane_row[sc_off + blk]];
        const blk_body = plane_row[blk * 24 ..][0..24];
        const blk_tail = plane_row[body_bytes + blk * 2 ..][0..2];
        const dst = out[blk * 128 ..][0..128];
        for (parts) |p| {
            const src = if (p.in_tail) blk_tail else blk_body;
            for (0..p.digits) |n| {
                for (0..p.bytes) |m| {
                    const v = trit(src[p.first + m], pow3[n]) * d;
                    const i = p.base + n * p.bytes + m;
                    if (accumulate) dst[i] += v else dst[i] = v;
                }
            }
        }
    }
}

/// Decode one `ptq1_cb8` row into `out[0..cols]` (bit-exact with `decodeRow(.ptq1_0)` using `cb[idx]`).
pub fn decodePtq1Cb8Row(row: []const u8, cb: *const [SCALE_CB_ENTRIES]f32, out: []f32) void {
    decodePtqCb8PlaneRow(row, cb, out, false);
}

/// Decode one `ptq2_cb8` row (plane 0 followed by plane 1) into `out[0..cols]`.
pub fn decodePtq2Cb8Row(
    row: []const u8,
    cb0: *const [SCALE_CB_ENTRIES]f32,
    cb1: *const [SCALE_CB_ENTRIES]f32,
    out: []f32,
) void {
    const plane_bytes = ptq1Cb8RowWords(out.len) * 4;
    std.debug.assert(row.len >= plane_bytes * 2);
    decodePtqCb8PlaneRow(row[0..plane_bytes], cb0, out, false);
    decodePtqCb8PlaneRow(row[plane_bytes..][0..plane_bytes], cb1, out, true);
}

/// Transcode a `rows x cols` `ptq1_0` matrix + u8 scale indices `[rows * (cols/128)]` into `ptq1_cb8`.
pub fn encodePtq1Cb8FromPtq1(
    a: std.mem.Allocator,
    ptq1: []const u8,
    idx_u8: []const u8,
    rows: usize,
    cols: usize,
) ![]u8 {
    std.debug.assert(rows > 0 and cols > 0 and cols % 256 == 0);
    const nb = cols / 128;
    std.debug.assert(ptq1.len == rows * nb * 28 and idx_u8.len == rows * nb);
    const row_b = ptq1Cb8RowWords(cols) * 4;
    const body_b = nb * 24;
    const tail_b = nb * 2;
    const out = try a.alloc(u8, rows * row_b);
    @memset(out, 0);
    for (0..rows) |r| {
        const dst = out[r * row_b ..][0..row_b];
        for (0..nb) |b| {
            const src = ptq1[(r * nb + b) * 28 ..][0..28];
            @memcpy(dst[b * 24 ..][0..24], src[0..24]);
            @memcpy(dst[body_b + b * 2 ..][0..2], src[24..26]);
            dst[body_b + tail_b + b] = idx_u8[r * nb + b];
        }
    }
    return out;
}

/// Transcode a `rows x cols` `ptq2_0` matrix + plane 0/1 u8 scale indices into `ptq2_cb8`.
pub fn encodePtq2Cb8FromPtq2(
    a: std.mem.Allocator,
    ptq2: []const u8,
    idx0_u8: []const u8,
    idx1_u8: []const u8,
    rows: usize,
    cols: usize,
) ![]u8 {
    std.debug.assert(rows > 0 and cols > 0 and cols % 256 == 0);
    const nb = cols / 128;
    std.debug.assert(ptq2.len == rows * nb * 56 and idx0_u8.len == rows * nb and idx1_u8.len == rows * nb);
    const plane_b = ptq1Cb8RowWords(cols) * 4;
    const body_b = nb * 24;
    const tail_b = nb * 2;
    const out = try a.alloc(u8, rows * plane_b * 2);
    @memset(out, 0);
    for (0..rows) |r| {
        const dst0 = out[r * plane_b * 2 ..][0..plane_b];
        const dst1 = out[r * plane_b * 2 + plane_b ..][0..plane_b];
        for (0..nb) |b| {
            const src = ptq2[(r * nb + b) * 56 ..][0..56];
            @memcpy(dst0[b * 24 ..][0..24], src[0..24]);
            @memcpy(dst0[body_b + b * 2 ..][0..2], src[24..26]);
            dst0[body_b + tail_b + b] = idx0_u8[r * nb + b];
            @memcpy(dst1[b * 24 ..][0..24], src[28..52]);
            @memcpy(dst1[body_b + b * 2 ..][0..2], src[52..54]);
            dst1[body_b + tail_b + b] = idx1_u8[r * nb + b];
        }
    }
    return out;
}

/// Number of u32 words before the compacted sign bitstream for a `rows x cols` BITCOS+CB8 matrix.
pub fn bitcosCb8FixedWords(rows: u64, cols: u64) ?u64 {
    if (rows == 0 or cols == 0 or cols % 128 != 0) return null;
    const nb = cols / 128;
    const total_blks = std.math.mul(u64, rows, nb) catch return null;
    const nz_words = std.math.mul(u64, total_blks, 4) catch return null;
    const sc_words = (std.math.add(u64, total_blks, 3) catch return null) / 4;
    const hdr_words = std.math.add(u64, 1, rows) catch return null;
    const a = std.math.add(u64, hdr_words, nz_words) catch return null;
    return std.math.add(u64, a, sc_words) catch return null;
}

pub fn minBitcosCb8Bytes(rows: u64, cols: u64) ?u64 {
    const fixed = bitcosCb8FixedWords(rows, cols) orelse return null;
    const words = std.math.add(u64, fixed, 2) catch return null;
    return std.math.mul(u64, words, 4) catch return null;
}

pub fn maxBitcosCb8Bytes(rows: u64, cols: u64) ?u64 {
    const fixed = bitcosCb8FixedWords(rows, cols) orelse return null;
    const max_nnz = std.math.mul(u64, rows, cols) catch return null;
    const max_sign_words = std.math.add(u64, max_nnz >> 5, 2) catch return null;
    const words = std.math.add(u64, fixed, max_sign_words) catch return null;
    return std.math.mul(u64, words, 4) catch return null;
}

/// Structural integrity check for a `rows x cols` `bitcos1_cb8` matrix buffer.
pub fn validateBitcos1Cb8Matrix(data: []const u8, rows: usize, cols: usize) bool {
    if (data.len % 4 != 0) return false;
    const min_b = minBitcosCb8Bytes(rows, cols) orelse return false;
    const max_b = maxBitcosCb8Bytes(rows, cols) orelse return false;
    if (data.len < min_b or data.len > max_b) return false;
    const total_words = data.len / 4;
    if (readU32Le(data, 0) != total_words) return false;

    const nb = cols / 128;
    const total_blks = rows * nb;
    const nz_base: usize = 1 + rows;
    const sc_base: usize = nz_base + total_blks * 4;
    const sc_words: usize = (total_blks + 3) / 4;
    const sign_base: usize = sc_base + sc_words;
    const sign_words = total_words - sign_base;

    // Trailing unused bytes in the last scale-index word (if total_blks % 4 != 0) must be zero.
    const sc_rem = total_blks & 3;
    if (sc_rem != 0) {
        const last_sc_w = readU32Le(data, sc_base + sc_words - 1);
        const shift: u5 = @intCast(sc_rem * 8);
        if ((last_sc_w >> shift) != 0) return false;
    }

    var acc_nnz: u64 = 0;
    for (0..rows) |r| {
        if (readU32Le(data, 1 + r) != acc_nnz) return false;
        const nz_row = nz_base + r * nb * 4;
        for (0..nb * 4) |wi| {
            acc_nnz += @popCount(readU32Le(data, nz_row + wi));
        }
    }
    const want_sign_words: u64 = (acc_nnz >> 5) + 2;
    if (sign_words != want_sign_words) return false;
    if (readU32Le(data, total_words - 1) != 0) return false;
    const tail_bits: u5 = @intCast(acc_nnz & 31);
    const tail_word = readU32Le(data, sign_base + @as(usize, @intCast(acc_nnz >> 5)));
    if (tail_bits == 0) {
        if (tail_word != 0) return false;
    } else {
        if ((tail_word >> tail_bits) != 0) return false;
    }
    return true;
}

/// Decode a `rows x cols` `bitcos1_cb8` matrix into row-major `out[0 .. rows * cols]`.
pub fn decodeBitcos1Cb8Matrix(
    data: []const u8,
    cb: *const [SCALE_CB_ENTRIES]f32,
    rows: usize,
    cols: usize,
    out: []f32,
) void {
    std.debug.assert(cols % 128 == 0);
    std.debug.assert(out.len == rows * cols);
    std.debug.assert(validateBitcos1Cb8Matrix(data, rows, cols));

    const nb = cols / 128;
    const nz_base: usize = 1 + rows;
    const sc_base: usize = nz_base + rows * nb * 4;
    const sign_base: usize = sc_base + (rows * nb + 3) / 4;

    for (0..rows) |r| {
        var sbit: usize = readU32Le(data, 1 + r);
        const nz_row = nz_base + r * nb * 4;
        const out_row = out[r * cols ..][0..cols];
        for (0..nb) |blk| {
            const sc_idx = r * nb + blk;
            const sc_w = readU32Le(data, sc_base + (sc_idx >> 2));
            const cb_i: u8 = @truncate(sc_w >> @intCast((sc_idx & 3) * 8));
            const d: f32 = cb[cb_i];
            const blk_out = out_row[blk * 128 ..][0..128];
            for (0..4) |wi| {
                const nz = readU32Le(data, nz_row + blk * 4 + wi);
                for (0..32) |bi| {
                    const out_i = wi * 32 + bi;
                    if (((nz >> @intCast(bi)) & 1) == 0) {
                        blk_out[out_i] = 0.0 * d;
                    } else {
                        const sw = readU32Le(data, sign_base + (sbit >> 5));
                        const sb = (sw >> @intCast(sbit & 31)) & 1;
                        const t: f32 = if (sb != 0) 1.0 else -1.0;
                        blk_out[out_i] = t * d;
                        sbit += 1;
                    }
                }
            }
        }
    }
}

/// Transcode a `rows x cols` `ptq1_0` matrix + u8 scale indices `[rows * (cols/128)]` into `bitcos1_cb8`.
pub fn encodeBitcos1Cb8FromPtq1(
    a: std.mem.Allocator,
    ptq1: []const u8,
    idx_u8: []const u8,
    rows: usize,
    cols: usize,
) ![]u8 {
    std.debug.assert(rows > 0 and cols > 0 and cols % 128 == 0);
    const nb = cols / 128;
    std.debug.assert(ptq1.len == rows * nb * 28 and idx_u8.len == rows * nb);

    const row_offs = try a.alloc(u32, rows);
    defer a.free(row_offs);
    const nz_words = try a.alloc(u32, rows * nb * 4);
    defer a.free(nz_words);
    const sc_words = try a.alloc(u32, (rows * nb + 3) / 4);
    defer a.free(sc_words);
    @memset(sc_words, 0);

    var sign_words_list: std.ArrayList(u32) = .empty;
    defer sign_words_list.deinit(a);
    var cur_word: u32 = 0;
    var cur_bit: u5 = 0;
    var total_nnz: u32 = 0;

    var trits: [128]i8 = undefined;
    for (0..rows) |r| {
        row_offs[r] = total_nnz;
        for (0..nb) |blk| {
            const b_off = (r * nb + blk) * 28;
            _ = unpackPtq1_0Trits(ptq1[b_off..][0..28], &trits);
            const sc_idx = r * nb + blk;
            sc_words[sc_idx >> 2] |= (@as(u32, idx_u8[sc_idx]) << @intCast((sc_idx & 3) * 8));
            for (0..4) |wi| {
                var nz: u32 = 0;
                for (0..32) |bi| {
                    const t = trits[wi * 32 + bi];
                    if (t != 0) {
                        nz |= (@as(u32, 1) << @intCast(bi));
                        if (t > 0) cur_word |= (@as(u32, 1) << cur_bit);
                        total_nnz += 1;
                        if (cur_bit == 31) {
                            try sign_words_list.append(a, cur_word);
                            cur_word = 0;
                            cur_bit = 0;
                        } else {
                            cur_bit += 1;
                        }
                    }
                }
                nz_words[(r * nb + blk) * 4 + wi] = nz;
            }
        }
    }
    try sign_words_list.append(a, cur_word);
    try sign_words_list.append(a, 0);

    const fixed_words: usize = 1 + rows + nz_words.len + sc_words.len;
    const total_words: usize = fixed_words + sign_words_list.items.len;
    const out = try a.alloc(u8, total_words * 4);
    writeU32Le(out, 0, @intCast(total_words));
    for (row_offs, 0..) |ro, r| writeU32Le(out, 1 + r, ro);
    var pos: usize = 1 + rows;
    for (nz_words) |w| {
        writeU32Le(out, pos, w);
        pos += 1;
    }
    for (sc_words) |w| {
        writeU32Le(out, pos, w);
        pos += 1;
    }
    for (sign_words_list.items) |w| {
        writeU32Le(out, pos, w);
        pos += 1;
    }
    std.debug.assert(pos == total_words);
    return out;
}

// ---------------------------------------------------------------- tests (no files needed)

test "block sizes match the C structs" {
    try std.testing.expectEqual(@as(usize, 54), Gear.tq1_0.blockBytes());
    try std.testing.expectEqual(@as(usize, 106), Gear.lm9.blockBytes());
    try std.testing.expectEqual(@as(usize, 130), Gear.lm16.blockBytes());
    try std.testing.expectEqual(@as(usize, 28), Gear.ptq1_0.blockBytes());
    try std.testing.expectEqual(@as(usize, 56), Gear.ptq2_0.blockBytes());
    try std.testing.expectEqual(@as(usize, 0), Gear.bitcos1_0.blockBytes());
    try std.testing.expectEqual(@as(usize, 108), Gear.ptq1_cb8.rowBytes(512));
    try std.testing.expectEqual(@as(usize, 432), Gear.ptq1_cb8.rowBytes(2048));
    try std.testing.expectEqual(@as(usize, 216), Gear.ptq2_cb8.rowBytes(512));
    try std.testing.expectEqual(@as(usize, 864), Gear.ptq2_cb8.rowBytes(2048));
    try std.testing.expectEqual(@as(usize, 56), Gear.ptq1_cb8.rowBytes(256));
    try std.testing.expect(Gear.bitcos1_0.isVariableLength() and Gear.bitcos1_cb8.isVariableLength() and !Gear.ptq1_cb8.isVariableLength());
    try std.testing.expect(Gear.ptq1_cb8.usesScaleCb8() and Gear.ptq2_cb8.usesScaleCb8() and Gear.bitcos1_cb8.usesScaleCb8() and !Gear.ptq1_0.usesScaleCb8());
    try std.testing.expect(Gear.ptq2_0.isTernary() and Gear.bitcos1_0.isTernary() and Gear.ptq1_cb8.isTernary() and !Gear.lm9.isTernary());
    try std.testing.expectEqual(Gear.lm9, Gear.fromGgmlType(200).?);
    try std.testing.expectEqual(Gear.bitcos1_0, Gear.fromGgmlType(205).?);
    try std.testing.expectEqual(Gear.ptq1_cb8, Gear.fromGgmlType(206).?);
    try std.testing.expectEqual(Gear.ptq2_cb8, Gear.fromGgmlType(207).?);
    try std.testing.expectEqual(Gear.bitcos1_cb8, Gear.fromGgmlType(208).?);
    try std.testing.expect(Gear.fromGgmlType(1) == null);
}

test "cb8 gears (ptq1_cb8, ptq2_cb8, bitcos1_cb8) are bit-exact against fp16 reference across widths" {
    const a = std.testing.allocator;
    var cb0_f16: [SCALE_CB_ENTRIES]f16 = undefined;
    var cb1_f16: [SCALE_CB_ENTRIES]f16 = undefined;
    var cb0_f32: [SCALE_CB_ENTRIES]f32 = undefined;
    var cb1_f32: [SCALE_CB_ENTRIES]f32 = undefined;
    for (0..SCALE_CB_ENTRIES) |i| {
        const s0: f16 = if (i == 0) 0.0 else @floatCast(0.002 + 0.001 * @as(f32, @floatFromInt(i)));
        const s1: f16 = if (i == 0) 0.0 else @floatCast(0.0005 + 0.0004 * @as(f32, @floatFromInt(i)));
        cb0_f16[i] = s0;
        cb1_f16[i] = s1;
        cb0_f32[i] = @floatCast(s0);
        cb1_f32[i] = @floatCast(s1);
    }

    var prng = std.Random.DefaultPrng.init(0xCB8_2026_1226);
    const rnd = prng.random();
    const widths = [_]usize{ 256, 512, 2048 };
    const rows: usize = 9;
    const cbs = Codebooks{};

    for (widths) |cols| {
        const nb = cols / 128;
        const ptq1 = try a.alloc(u8, rows * nb * 28);
        defer a.free(ptq1);
        const ptq2 = try a.alloc(u8, rows * nb * 56);
        defer a.free(ptq2);
        const idx0 = try a.alloc(u8, rows * nb);
        defer a.free(idx0);
        const idx1 = try a.alloc(u8, rows * nb);
        defer a.free(idx1);

        for (0..rows) |r| {
            for (0..nb) |b| {
                var t0: [128]i8 = undefined;
                var t1: [128]i8 = undefined;
                if (r == 0) {
                    @memset(&t0, 0);
                    @memset(&t1, 0);
                } else if (r == 1) {
                    for (&t0, 0..) |*t, i| t.* = if ((i & 1) == 0) 1 else -1;
                    for (&t1, 0..) |*t, i| t.* = if ((i & 1) == 0) -1 else 1;
                } else {
                    for (&t0) |*t| {
                        const u = rnd.uintLessThan(u32, 1000);
                        t.* = if (u < 507) 0 else if (u < 753) 1 else -1;
                    }
                    for (&t1) |*t| {
                        const u = rnd.uintLessThan(u32, 1000);
                        t.* = if (u < 355) 0 else if (u < 677) 1 else -1;
                    }
                }
                const ix0: u8 = @intCast(rnd.uintLessThan(u32, 256));
                const ix1: u8 = @intCast(rnd.uintLessThan(u32, 256));
                idx0[r * nb + b] = ix0;
                idx1[r * nb + b] = ix1;
                const blk0 = packPtq1Block(t0, cb0_f16[ix0]);
                const blk1 = packPtq1Block(t1, cb1_f16[ix1]);
                @memcpy(ptq1[(r * nb + b) * 28 ..][0..28], &blk0);
                @memcpy(ptq2[(r * nb + b) * 56 ..][0..28], &blk0);
                @memcpy(ptq2[(r * nb + b) * 56 + 28 ..][0..28], &blk1);
            }
        }

        const p1_cb8 = try encodePtq1Cb8FromPtq1(a, ptq1, idx0, rows, cols);
        defer a.free(p1_cb8);
        const p2_cb8 = try encodePtq2Cb8FromPtq2(a, ptq2, idx0, idx1, rows, cols);
        defer a.free(p2_cb8);
        const bc_cb8 = try encodeBitcos1Cb8FromPtq1(a, ptq1, idx0, rows, cols);
        defer a.free(bc_cb8);
        try std.testing.expect(validateBitcos1Cb8Matrix(bc_cb8, rows, cols));

        const ref1 = try a.alloc(f32, rows * cols);
        defer a.free(ref1);
        const got1 = try a.alloc(f32, rows * cols);
        defer a.free(got1);
        const got_bc = try a.alloc(f32, rows * cols);
        defer a.free(got_bc);
        const ref2 = try a.alloc(f32, rows * cols);
        defer a.free(ref2);
        const got2 = try a.alloc(f32, rows * cols);
        defer a.free(got2);

        const rb1 = Gear.ptq1_cb8.rowBytes(cols);
        const rb2 = Gear.ptq2_cb8.rowBytes(cols);
        for (0..rows) |r| {
            decodeRow(.ptq1_0, ptq1[r * nb * 28 ..][0 .. nb * 28], &cbs, ref1[r * cols ..][0..cols]);
            decodePtq1Cb8Row(p1_cb8[r * rb1 ..][0..rb1], &cb0_f32, got1[r * cols ..][0..cols]);
            decodeRow(.ptq2_0, ptq2[r * nb * 56 ..][0 .. nb * 56], &cbs, ref2[r * cols ..][0..cols]);
            decodePtq2Cb8Row(p2_cb8[r * rb2 ..][0..rb2], &cb0_f32, &cb1_f32, got2[r * cols ..][0..cols]);
        }
        decodeBitcos1Cb8Matrix(bc_cb8, &cb0_f32, rows, cols, got_bc);

        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ref1), std.mem.sliceAsBytes(got1));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ref1), std.mem.sliceAsBytes(got_bc));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ref2), std.mem.sliceAsBytes(got2));

        // Expand-on-load parity: expanded ptq1_0 / ptq2_0 must be 0-bit identical to the FP16 reference bytes!
        var cb0_u16: [SCALE_CB_ENTRIES]u16 = undefined;
        var cb1_u16: [SCALE_CB_ENTRIES]u16 = undefined;
        for (0..SCALE_CB_ENTRIES) |ci| {
            cb0_u16[ci] = @bitCast(cb0_f16[ci]);
            cb1_u16[ci] = @bitCast(cb1_f16[ci]);
        }
        const exp_ptq1 = try a.alloc(u8, rows * nb * 28);
        defer a.free(exp_ptq1);
        const exp_ptq2 = try a.alloc(u8, rows * nb * 56);
        defer a.free(exp_ptq2);
        const exp_bc_ptq1 = try a.alloc(u8, rows * nb * 28);
        defer a.free(exp_bc_ptq1);

        expandPtq1Cb8MatrixToPtq1(p1_cb8, &cb0_u16, rows, cols, exp_ptq1);
        expandPtq2Cb8MatrixToPtq2(p2_cb8, &cb0_u16, &cb1_u16, rows, cols, exp_ptq2);
        try std.testing.expect(expandBitcos1Cb8MatrixToPtq1(bc_cb8, &cb0_u16, rows, cols, exp_bc_ptq1));

        // Byte-for-byte 0-bit equality against reference FP16 pack bytes.
        try std.testing.expectEqualSlices(u8, ptq1, exp_ptq1);
        try std.testing.expectEqualSlices(u8, ptq2, exp_ptq2);
        // Decoded floats from BITCOS+CB8->PTQ1_0 expansion must match ref1 bit-for-bit (0 ULP).
        const got_bc_exp = try a.alloc(f32, rows * cols);
        defer a.free(got_bc_exp);
        for (0..rows) |r| {
            decodeRow(.ptq1_0, exp_bc_ptq1[r * nb * 28 ..][0 .. nb * 28], &cbs, got_bc_exp[r * cols ..][0..cols]);
        }
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ref1), std.mem.sliceAsBytes(got_bc_exp));

        // Corrupt BITCOS+CB8 header must fail expand cleanly.
        const bad_bc = try a.dupe(u8, bc_cb8);
        defer a.free(bad_bc);
        writeU32Le(bad_bc, 0, readU32Le(bad_bc, 0) + 1);
        try std.testing.expect(!expandBitcos1Cb8MatrixToPtq1(bad_bc, &cb0_u16, rows, cols, exp_bc_ptq1));

        // Row-range parallel split parity: arbitrary row splits (2-way, 4-way, uneven 1+2+3+3) must produce
        // 0-bit byte-for-byte identical output to full-matrix FP16 expand for ptq1_cb8, ptq2_cb8, and bitcos1_cb8!
        const split_exp_p1 = try a.alloc(u8, rows * nb * 28);
        defer a.free(split_exp_p1);
        const split_exp_p2 = try a.alloc(u8, rows * nb * 56);
        defer a.free(split_exp_p2);
        const split_exp_bc = try a.alloc(u8, rows * nb * 28);
        defer a.free(split_exp_bc);
        const ranges = [_][2]usize{ .{ 0, 1 }, .{ 1, 3 }, .{ 3, 6 }, .{ 6, rows } };
        for (ranges) |rg| {
            const r_start = rg[0];
            const r_end = rg[1];
            const n_r = r_end - r_start;
            expandPtq1Cb8RowsToPtq1(p1_cb8, &cb0_u16, rows, cols, r_start, r_end, split_exp_p1[r_start * nb * 28 ..][0 .. n_r * nb * 28]);
            expandPtq2Cb8RowsToPtq2(p2_cb8, &cb0_u16, &cb1_u16, rows, cols, r_start, r_end, split_exp_p2[r_start * nb * 56 ..][0 .. n_r * nb * 56]);
            try std.testing.expect(expandBitcos1Cb8RowsToPtq1(bc_cb8, &cb0_u16, rows, cols, r_start, r_end, split_exp_bc[r_start * nb * 28 ..][0 .. n_r * nb * 28]));
        }
        try std.testing.expectEqualSlices(u8, exp_ptq1, split_exp_p1);
        try std.testing.expectEqualSlices(u8, exp_ptq2, split_exp_p2);
        try std.testing.expectEqualSlices(u8, exp_bc_ptq1, split_exp_bc);
    }

    // Verify decodeScaleCbF16Raw rejects NaN/Inf and preserves raw u16 bits for finite values.
    var raw_cb: [8]u8 = undefined;
    std.mem.writeInt(u16, raw_cb[0..2], @bitCast(@as(f16, 0.25)), .little);
    std.mem.writeInt(u16, raw_cb[2..4], @bitCast(@as(f16, -1.5)), .little);
    std.mem.writeInt(u16, raw_cb[4..6], @bitCast(@as(f16, 0.0)), .little);
    std.mem.writeInt(u16, raw_cb[6..8], @bitCast(@as(f16, 3.0)), .little);
    var out_raw_u16: [4]u16 = undefined;
    var out_raw_f32: [4]f32 = undefined;
    try std.testing.expect(decodeScaleCbF16Raw(&raw_cb, &out_raw_u16, &out_raw_f32));
    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, -1.5))), out_raw_u16[1]);
    try std.testing.expectEqual(@as(f32, -1.5), out_raw_f32[1]);
    std.mem.writeInt(u16, raw_cb[4..6], 0x7E00, .little); // FP16 qNaN
    try std.testing.expect(!decodeScaleCbF16Raw(&raw_cb, &out_raw_u16, &out_raw_f32));
}

fn packPtq1Block(trits: [128]i8, scale: f16) [28]u8 {
    var blk: [28]u8 = @splat(0);
    const Part = struct { first: usize, bytes: usize, digits: usize, base: usize };
    const parts = [3]Part{
        .{ .first = 0, .bytes = 16, .digits = 5, .base = 0 },
        .{ .first = 16, .bytes = 8, .digits = 5, .base = 80 },
        .{ .first = 24, .bytes = 2, .digits = 4, .base = 120 },
    };
    for (parts) |p| {
        for (0..p.bytes) |m| {
            var q: u16 = 0;
            for (0..p.digits) |n| {
                const d: u8 = @intCast(trits[p.base + n * p.bytes + m] + 1);
                q = q * 3 + d;
            }
            if (p.digits == 4) q *= 3;
            blk[p.first + m] = @intCast((q * 256 + 242) / 243);
        }
    }
    std.mem.writeInt(u16, blk[26..28], @bitCast(scale), .little);
    return blk;
}

test "bitcos1_0 round-trip is bit-exact against ptq1_0 across edge cases" {
    const a = std.testing.allocator;
    const rows: usize = 17;
    const cols: usize = 512;
    const nb = cols / 128;
    const ptq1 = try a.alloc(u8, rows * nb * 28);
    defer a.free(ptq1);

    var prng = std.Random.DefaultPrng.init(0xB17C05_2026);
    const rnd = prng.random();
    for (0..rows) |r| {
        for (0..nb) |b| {
            var trits: [128]i8 = undefined;
            if (r == 0) {
                @memset(&trits, 0); // all-zero row
            } else if (r == 1) {
                for (&trits, 0..) |*t, i| t.* = if ((i & 1) == 0) 1 else -1; // all-nonzero row
            } else if (r == 2) {
                // Force sign-bit word boundary wraps at bit offsets 29, 30, 31
                @memset(&trits, 0);
                for (0..31) |i| trits[i] = if ((i % 3) == 0) 1 else -1;
                trits[31] = 1;
                trits[32] = -1;
                trits[33] = 1;
                trits[34] = -1;
            } else if (r == rows - 1) {
                @memset(&trits, 0); // trailing all-zero row tests sentinel words at end
            } else {
                // ~50.7% zeros (Sinkguard distribution)
                for (&trits) |*t| {
                    const u = rnd.uintLessThan(u32, 1000);
                    t.* = if (u < 507) 0 else if (u < 753) 1 else -1;
                }
            }
            const sc: f16 = @floatCast(0.01 * @as(f32, @floatFromInt(@as(i32, @intCast(r * nb + b)) - 30)));
            const blk = packPtq1Block(trits, sc);
            @memcpy(ptq1[(r * nb + b) * 28 ..][0..28], &blk);
        }
    }

    const bc = try encodeBitcos1_0FromPtq1(a, ptq1, rows, cols);
    defer a.free(bc);
    try std.testing.expect(validateBitcos1_0Matrix(bc, rows, cols));
    try std.testing.expect(bc.len >= minBitcosBytes(rows, cols).? and bc.len <= maxBitcosBytes(rows, cols).?);

    const out_ptq = try a.alloc(f32, rows * cols);
    defer a.free(out_ptq);
    const out_bc = try a.alloc(f32, rows * cols);
    defer a.free(out_bc);
    const cbs = Codebooks{};
    for (0..rows) |r| {
        decodeRow(.ptq1_0, ptq1[r * nb * 28 ..][0 .. nb * 28], &cbs, out_ptq[r * cols ..][0..cols]);
    }
    decodeBitcos1_0Matrix(bc, rows, cols, out_bc);
    // Bit-for-bit identical IEEE-754 floats (including signed zero on negative scales).
    for (out_ptq, out_bc) |want, got| {
        try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
    }

    // Corrupting header word, row offset, or sentinel must fail validation.
    const bad = try a.dupe(u8, bc);
    defer a.free(bad);
    writeU32Le(bad, 0, readU32Le(bad, 0) + 1);
    try std.testing.expect(!validateBitcos1_0Matrix(bad, rows, cols));
    @memcpy(bad, bc);
    writeU32Le(bad, 2, readU32Le(bad, 2) + 1);
    try std.testing.expect(!validateBitcos1_0Matrix(bad, rows, cols));
    @memcpy(bad, bc);
    writeU32Le(bad, bad.len / 4 - 1, 1);
    try std.testing.expect(!validateBitcos1_0Matrix(bad, rows, cols));
}

/// The packing llama.cpp's quantize_row_tq1_0_ref uses: 5 trits a byte as ceil(sum(t_k * 3^(4-k)) * 256 / 243).
fn packTrits5(t: [5]u8) u8 {
    var q: u16 = 0;
    for (t) |x| q = q * 3 + x;
    return @intCast((q * 256 + 242) / 243);
}

fn packTrits4(t: [4]u8) u8 {
    var q: u16 = 0;
    for (t) |x| q = q * 3 + x;
    q *= 3; // the fifth (unused) digit is zero
    return @intCast((q * 256 + 242) / 243);
}

test "tq1_0 decodes known trits in llama.cpp's order" {
    // Weight i gets trit (i % 3); pack as quantize_row_tq1_0_ref does.
    var want: [QK]u8 = undefined;
    for (&want, 0..) |*w, i| w.* = @intCast(i % 3);
    var blk: [54]u8 = undefined;
    for (0..32) |m| {
        var t: [5]u8 = undefined;
        for (0..5) |n| t[n] = want[n * 32 + m];
        blk[m] = packTrits5(t);
    }
    for (0..16) |m| {
        var t: [5]u8 = undefined;
        for (0..5) |n| t[n] = want[160 + n * 16 + m];
        blk[32 + m] = packTrits5(t);
    }
    for (0..4) |j| {
        var t: [4]u8 = undefined;
        for (0..4) |n| t[n] = want[240 + n * 4 + j];
        blk[48 + j] = packTrits4(t);
    }
    const d: f16 = 0.5;
    const db: u16 = @bitCast(d);
    blk[52] = @truncate(db);
    blk[53] = @truncate(db >> 8);
    var out: [QK]f32 = undefined;
    decodeTq1_0(&blk, &out);
    for (out, 0..) |v, i| {
        const t: f32 = @floatFromInt(@as(i32, want[i]) - 1);
        try std.testing.expectEqual(t * 0.5, v);
    }
}

fn packLm9u16(dg: [5]u8) u16 {
    // tritspeed's ggml_ts_lm9_pack5: ceil(v * 65536 / 59049) over the base-9 number v.
    const v: u32 = @as(u32, dg[0]) * 6561 + @as(u32, dg[1]) * 729 + @as(u32, dg[2]) * 81 + @as(u32, dg[3]) * 9 + dg[4];
    return @intCast((@as(u64, v) * 65536 + 59048) / 59049);
}

test "lm9 decodes every digit in every position" {
    var idx: [QK]u8 = undefined;
    for (&idx, 0..) |*w, i| w.* = @intCast((i * 7 + i / 9) % 9);
    var blk: [106]u8 = undefined;
    for (0..32) |m| {
        var dg: [5]u8 = undefined;
        for (0..5) |n| dg[n] = idx[n * 32 + m];
        std.mem.writeInt(u16, blk[2 * m ..][0..2], packLm9u16(dg), .little);
    }
    for (0..16) |m| {
        var dg: [5]u8 = undefined;
        for (0..5) |n| dg[n] = idx[160 + n * 16 + m];
        std.mem.writeInt(u16, blk[2 * (32 + m) ..][0..2], packLm9u16(dg), .little);
    }
    for (0..8) |j| blk[96 + j] = idx[240 + j] | (idx[248 + j] << 4);
    const d: f16 = 1.0;
    const db: u16 = @bitCast(d);
    blk[104] = @truncate(db);
    blk[105] = @truncate(db >> 8);
    var out: [QK]f32 = undefined;
    decodeLm9(&blk, &lm9_default, &out);
    for (out, 0..) |v, i| try std.testing.expectEqual(lm9_default[idx[i]], v);
}

test "lm16 split-half nibbles" {
    var blk: [130]u8 = undefined;
    for (0..128) |i| blk[i] = @intCast((i * 37) & 0xFF);
    const d: f16 = -2.0;
    const db: u16 = @bitCast(d);
    blk[128] = @truncate(db);
    blk[129] = @truncate(db >> 8);
    var out: [QK]f32 = undefined;
    decodeLm16(&blk, &lm16_default, &out);
    for (0..8) |g| for (0..16) |j| {
        const b = blk[16 * g + j];
        try std.testing.expectEqual(lm16_default[b & 15] * -2.0, out[32 * g + j]);
        try std.testing.expectEqual(lm16_default[b >> 4] * -2.0, out[32 * g + 16 + j]);
    };
}

// ---------------------------------------------------------------- C reference comparison (ts_gears_check.sh)

/// A whole file through libc, as the engine reads its files (tests link libc: `zig test -lc`).
pub fn readWholeFile(a: std.mem.Allocator, path: [*:0]const u8) ![]u8 {
    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY });
    if (fd < 0) return error.OpenFailed;
    defer _ = std.c.close(fd);
    const end = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end < 0) return error.SeekFailed;
    const buf = try a.alloc(u8, @intCast(end));
    errdefer a.free(buf);
    var done: usize = 0;
    while (done < buf.len) {
        const n = std.c.pread(fd, buf.ptr + done, buf.len - done, @intCast(done));
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return error.ReadFailed;
        }
        if (n == 0) return error.ShortRead;
        done += @intCast(n);
    }
    return buf;
}

// Reads the vectors file `ts_gears_ref` writes (TS_GEARS_REF=<path>): for each case a u8 gear, a u32 block count,
// the blocks, then the reference floats. Skipped when the variable is unset.
test "bit-identical to the C references" {
    const path = std.c.getenv("TS_GEARS_REF") orelse return error.SkipZigTest;
    const data = try readWholeFile(std.testing.allocator, path);
    defer std.testing.allocator.free(data);
    const cbs = Codebooks{};
    var off: usize = 0;
    var cases: usize = 0;
    var values: usize = 0;
    while (off < data.len) {
        const g: Gear = @enumFromInt(data[off]);
        const nb = std.mem.readInt(u32, data[off + 1 ..][0..4], .little);
        off += 5;
        const blocks = data[off..][0 .. nb * g.blockBytes()];
        off += blocks.len;
        const out = try std.testing.allocator.alloc(f32, nb * g.qk());
        defer std.testing.allocator.free(out);
        decodeRow(g, blocks, &cbs, out);
        for (out) |v| {
            const want: u32 = std.mem.readInt(u32, data[off..][0..4], .little);
            off += 4;
            try std.testing.expectEqual(want, @as(u32, @bitCast(v)));
        }
        cases += 1;
        values += out.len;
    }
    try std.testing.expect(cases >= 5);
    std.debug.print("ts_gears: {d} cases, {d} values bit-identical to the C references\n", .{ cases, values });
}
