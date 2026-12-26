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

pub const Gear = enum(u8) {
    tq1_0 = 0,
    lm9 = 1,
    lm16 = 2,
    ptq1_0 = 3,
    ptq2_0 = 4,
    bitcos1_0 = 5,

    /// Weights in one block.
    pub fn qk(g: Gear) usize {
        return switch (g) {
            .tq1_0, .lm9, .lm16 => 256,
            .ptq1_0, .ptq2_0, .bitcos1_0 => 128,
        };
    }

    /// Bytes of one fixed-size block (0 for variable-length matrix gears like `bitcos1_0`).
    pub fn blockBytes(g: Gear) usize {
        return switch (g) {
            .tq1_0 => 54,
            .lm9 => 106,
            .lm16 => 130,
            .ptq1_0 => 28,
            .ptq2_0 => 56,
            .bitcos1_0 => 0,
        };
    }

    /// True when the gear packs a whole matrix with variable byte length instead of fixed-size blocks.
    pub fn isVariableLength(g: Gear) bool {
        return g == .bitcos1_0;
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
            else => null,
        };
    }

    /// True for the gears made only of {-1, 0, +1} planes and scales.
    pub fn isTernary(g: Gear) bool {
        return switch (g) {
            .tq1_0, .ptq1_0, .ptq2_0, .bitcos1_0 => true,
            .lm9, .lm16 => false,
        };
    }

    /// Bytes of a row of `n` weights (n a multiple of the gear's block). Only for fixed-block gears.
    pub fn rowBytes(g: Gear, n: usize) usize {
        std.debug.assert(!g.isVariableLength());
        std.debug.assert(n % g.qk() == 0);
        return (n / g.qk()) * g.blockBytes();
    }
};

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
        .bitcos1_0 => unreachable, // variable-length matrix format; use decodeBitcos1_0Matrix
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

const bitcos_pop4: [16]u5 = .{ 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4 };

const bitcos_unpack4_lut: [256]u32 = blk_lut: {
    @setEvalBranchQuota(10000);
    var tbl: [256]u32 = undefined;
    for (0..16) |nz| {
        for (0..16) |s| {
            var t: [4]u8 = undefined;
            var p: u3 = 0;
            for (0..4) |i| {
                if (((nz >> @intCast(i)) & 1) != 0) {
                    t[i] = if (((s >> p) & 1) != 0) 2 else 0;
                    p += 1;
                } else {
                    t[i] = 1;
                }
            }
            tbl[(nz << 4) | s] = std.mem.readInt(u32, &t, .little);
        }
    }
    break :blk_lut tbl;
};

inline fn monoNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

noinline fn flushPtqStage(dst: []u8, src: []const u8, stage_ns_out: ?*u64) void {
    if (stage_ns_out) |p| {
        const t0 = monoNs();
        @memcpy(dst, src);
        p.* += monoNs() - t0;
    } else {
        @memcpy(dst, src);
    }
}

/// Fast, bit-exact transcode of a `rows x cols` BITCOS (`bitcos1_0`) matrix into plain `ptq1_0`
/// block bytes (`rows * (cols / 128) * 28` bytes). Round 2 baseline path.
///
/// Output bytes are 0-bit identical to canonical `ptq1_0` (`ceil(q * 256 / 243)` for 5-trit and
/// 4-trit bytes, exact raw fp16 block scales). Staging each row in an L1-cached stack buffer before
/// `@memcpy` into `dst` avoids slow byte-wise stores when `dst` resides in write-combining /
/// `HOST_COHERENT` Vulkan VRAM. Returns `false` if `bc` fails bounds or header checks.
pub fn decodeBitcos1_0ToPtq1_0(bc: []const u8, rows: usize, cols: usize, dst: []u8) bool {
    return decodeBitcos1_0ToPtq1_0Timed(bc, rows, cols, dst, null);
}

/// Same Round 2 baseline decoder as `decodeBitcos1_0ToPtq1_0`, optionally accumulating the
/// `row_stage -> dst` VRAM flush time into `stage_ns_out` for diagnostics.
pub fn decodeBitcos1_0ToPtq1_0Timed(bc: []const u8, rows: usize, cols: usize, dst: []u8, stage_ns_out: ?*u64) bool {
    if (rows == 0 or cols == 0 or (cols & 127) != 0) return false;
    const nb: usize = cols >> 7;
    const row_bytes: usize = nb * 28;
    const want_dst: usize = std.math.mul(usize, rows, row_bytes) catch return false;
    if (dst.len != want_dst) return false;
    if (bc.len < 12 or (bc.len & 3) != 0) return false;

    const total_words: usize = bc.len >> 2;
    if (readU32Le(bc, 0) != total_words) return false;
    const fixed_u64 = bitcosFixedWords(rows, cols) orelse return false;
    const sign_base: usize = std.math.cast(usize, fixed_u64) orelse return false;
    if (total_words < sign_base + 2) return false;
    const sign_words: usize = total_words - sign_base;

    const nz_base: usize = 1 + rows;
    const sc_base: usize = nz_base + rows * nb * 4;
    const signs = bc[sign_base * 4 ..];

    var row_stage: [2048]u8 align(16) = undefined;
    var trits: [128]u8 align(16) = undefined;

    for (0..rows) |r| {
        var sbit: usize = readU32Le(bc, 1 + r);
        const nz_row_off: usize = (nz_base + r * nb * 4) * 4;
        const dst_row = dst[r * row_bytes ..][0..row_bytes];
        var stage_off: usize = 0;
        var dst_flush_off: usize = 0;

        for (0..nb) |blk| {
            const nz_b = bc[nz_row_off + blk * 16 ..][0..16];
            inline for (0..4) |wi| {
                const nz: u32 = std.mem.readInt(u32, nz_b[wi * 4 ..][0..4], .little);
                const sw: usize = sbit >> 5;
                if (sw + 1 >= sign_words) return false;
                const so: u6 = @intCast(sbit & 31);
                const s64: u64 = std.mem.readInt(u64, signs[sw * 4 ..][0..8], .little) >> so;
                const pop_lo: u6 = @intCast(@popCount(nz & 0xFFFF));
                const pop_hi: u6 = @intCast(@popCount(nz >> 16));
                sbit += @as(usize, pop_lo) + @as(usize, pop_hi);

                var s_lo: u32 = @truncate(s64);
                var s_hi: u32 = @truncate(s64 >> pop_lo);

                const a0: usize = nz & 15;
                const a1: usize = (nz >> 4) & 15;
                const a2: usize = (nz >> 8) & 15;
                const a3: usize = (nz >> 12) & 15;
                const b0: usize = (nz >> 16) & 15;
                const b1: usize = (nz >> 20) & 15;
                const b2: usize = (nz >> 24) & 15;
                const b3: usize = (nz >> 28) & 15;

                const t_base: usize = wi * 32;
                std.mem.writeInt(u32, trits[t_base + 0 ..][0..4], bitcos_unpack4_lut[(a0 << 4) | @as(usize, s_lo & 15)], .little);
                s_lo >>= bitcos_pop4[a0];
                std.mem.writeInt(u32, trits[t_base + 16 ..][0..4], bitcos_unpack4_lut[(b0 << 4) | @as(usize, s_hi & 15)], .little);
                s_hi >>= bitcos_pop4[b0];
                std.mem.writeInt(u32, trits[t_base + 4 ..][0..4], bitcos_unpack4_lut[(a1 << 4) | @as(usize, s_lo & 15)], .little);
                s_lo >>= bitcos_pop4[a1];
                std.mem.writeInt(u32, trits[t_base + 20 ..][0..4], bitcos_unpack4_lut[(b1 << 4) | @as(usize, s_hi & 15)], .little);
                s_hi >>= bitcos_pop4[b1];
                std.mem.writeInt(u32, trits[t_base + 8 ..][0..4], bitcos_unpack4_lut[(a2 << 4) | @as(usize, s_lo & 15)], .little);
                s_lo >>= bitcos_pop4[a2];
                std.mem.writeInt(u32, trits[t_base + 24 ..][0..4], bitcos_unpack4_lut[(b2 << 4) | @as(usize, s_hi & 15)], .little);
                s_hi >>= bitcos_pop4[b2];
                std.mem.writeInt(u32, trits[t_base + 12 ..][0..4], bitcos_unpack4_lut[(a3 << 4) | @as(usize, s_lo & 15)], .little);
                std.mem.writeInt(u32, trits[t_base + 28 ..][0..4], bitcos_unpack4_lut[(b3 << 4) | @as(usize, s_hi & 15)], .little);
            }

            if (stage_off + 28 > row_stage.len) {
                flushPtqStage(dst_row[dst_flush_off..][0..stage_off], row_stage[0..stage_off], stage_ns_out);
                dst_flush_off += stage_off;
                stage_off = 0;
            }
            const out = row_stage[stage_off..][0..28];
            // Exact identity for all q in 0..242: (q * 256 + 242) / 243 == q + ((q * 439 + 8043) >> 13).
            for (0..16) |m| {
                const q: u32 = (((@as(u32, trits[m]) * 3 + trits[16 + m]) * 3 + trits[32 + m]) * 3 + trits[48 + m]) * 3 + trits[64 + m];
                out[m] = @intCast(q + ((q * 439 + 8043) >> 13));
            }
            for (0..8) |m| {
                const q: u32 = (((@as(u32, trits[80 + m]) * 3 + trits[88 + m]) * 3 + trits[96 + m]) * 3 + trits[104 + m]) * 3 + trits[112 + m];
                out[16 + m] = @intCast(q + ((q * 439 + 8043) >> 13));
            }
            for (0..2) |m| {
                const q: u32 = (((@as(u32, trits[120 + m]) * 3 + trits[122 + m]) * 3 + trits[124 + m]) * 3 + trits[126 + m]) * 3;
                out[24 + m] = @intCast(q + ((q * 439 + 8043) >> 13));
            }
            const sc_idx: usize = r * nb + blk;
            const sc_w: u32 = readU32Le(bc, sc_base + (sc_idx >> 1));
            const sc_u16: u16 = if ((sc_idx & 1) == 0) @truncate(sc_w) else @truncate(sc_w >> 16);
            std.mem.writeInt(u16, out[26..28], sc_u16, .little);
            stage_off += 28;
        }
        if (stage_off > 0) {
            flushPtqStage(dst_row[dst_flush_off..][0..stage_off], row_stage[0..stage_off], stage_ns_out);
        }
    }
    return true;
}

/// Round 3 SIMD/NEON row-range BITCOS -> `ptq1_0` decoder for rows `[row_begin, row_end)`.
///
/// Key optimizations over `decodeBitcos1_0ToPtq1_0`:
///   1. Row-stripe parallelism: any `[row_begin, row_end)` slice decodes independently using `row_sign_bit[r]`.
///   2. Zero ARM64 GPR<->NEON `fmov/cnt/addv` cross-domain stalls: reuses `bitcos_pop4` for both parallel
///      nibble shift offsets (breaking the 4-stage serial shift chain) and `sbit` advancement.
///   3. 16-wide `@Vector(16, u8)` + 8-wide `@Vector(8, u8)` Horner base-3 packing (no `u32` widening) and
///      exact pure-`u16` `ceil(q*256/243) == q + ((x + ((x*14)>>8))>>8)` where `x = q*13 + 242` (verified
///      0-bit-exact across all 243 states, max `x*14 = 47,432 <= 65,535`).
///   4. 4 KB cross-row L1 staging buffer flushed once per multi-row batch (e.g., 3,584 B = 56x64B aligned
///      write-combining bursts for both `gate_up` and `down`, cutting WC flushes 9x-36x).
pub fn decodeBitcos1_0ToPtq1_0RowsSimd(
    bc: []const u8,
    rows: usize,
    cols: usize,
    row_begin: usize,
    row_end: usize,
    dst_rows: []u8,
    stage_ns_out: ?*u64,
) bool {
    if (rows == 0 or cols == 0 or (cols & 127) != 0) return false;
    if (row_begin > row_end or row_end > rows) return false;
    const nb: usize = cols >> 7;
    const row_bytes: usize = nb * 28;
    const n_rows: usize = row_end - row_begin;
    const want_dst: usize = std.math.mul(usize, n_rows, row_bytes) catch return false;
    if (dst_rows.len != want_dst) return false;
    if (bc.len < 12 or (bc.len & 3) != 0) return false;

    const total_words: usize = bc.len >> 2;
    if (readU32Le(bc, 0) != total_words) return false;
    const fixed_u64 = bitcosFixedWords(rows, cols) orelse return false;
    const sign_base: usize = std.math.cast(usize, fixed_u64) orelse return false;
    if (total_words < sign_base + 2) return false;
    const sign_words: usize = total_words - sign_base;
    if (n_rows == 0) return true;

    const nz_base: usize = 1 + rows;
    const sc_base_bytes: usize = (nz_base + rows * nb * 4) * 4;
    const signs = bc[sign_base * 4 ..];
    const sign_limit_bits: usize = (sign_words - 1) * 32;
    const max_safe_row_sbit: usize = sign_limit_bits -| cols;

    var stage: [4096]u8 align(64) = undefined;
    var trits: [128]u8 align(16) = undefined;
    var stage_off: usize = 0;
    var dst_off: usize = 0;
    const fast_row_flush = (row_bytes <= stage.len);

    const V16u8 = @Vector(16, u8);
    const V16u16 = @Vector(16, u16);
    const V16sh = @Vector(16, u4);
    const V8u8 = @Vector(8, u8);
    const V8u16 = @Vector(8, u16);
    const V8sh = @Vector(8, u4);
    const c13_16: V16u16 = @splat(13);
    const c242_16: V16u16 = @splat(242);
    const c14_16: V16u16 = @splat(14);
    const sh8_16: V16sh = @splat(8);
    const c13_8: V8u16 = @splat(13);
    const c242_8: V8u16 = @splat(242);
    const c14_8: V8u16 = @splat(14);
    const sh8_8: V8sh = @splat(8);

    for (row_begin..row_end) |r| {
        if (fast_row_flush and stage_off + row_bytes > stage.len) {
            flushPtqStage(dst_rows[dst_off..][0..stage_off], stage[0..stage_off], stage_ns_out);
            dst_off += stage_off;
            stage_off = 0;
        }
        var sbit: usize = readU32Le(bc, 1 + r);
        const row_safe = (sbit < max_safe_row_sbit);
        const nz_row_off: usize = (nz_base + r * nb * 4) * 4;
        const sc_row_off: usize = sc_base_bytes + (r * nb) * 2;

        for (0..nb) |blk| {
            const nz_b = bc[nz_row_off + blk * 16 ..][0..16];
            inline for (0..4) |wi| {
                const nz: u32 = std.mem.readInt(u32, nz_b[wi * 4 ..][0..4], .little);
                const sw: usize = sbit >> 5;
                if (!row_safe and sw + 1 >= sign_words) return false;
                const so: u6 = @intCast(sbit & 31);
                const s64: u64 = std.mem.readInt(u64, signs[sw * 4 ..][0..8], .little) >> so;

                const a0: usize = nz & 15;
                const a1: usize = (nz >> 4) & 15;
                const a2: usize = (nz >> 8) & 15;
                const a3: usize = (nz >> 12) & 15;
                const b0: usize = (nz >> 16) & 15;
                const b1: usize = (nz >> 20) & 15;
                const b2: usize = (nz >> 24) & 15;
                const b3: usize = (nz >> 28) & 15;

                const pa0: u5 = bitcos_pop4[a0];
                const pa1: u5 = bitcos_pop4[a1];
                const pa2: u5 = bitcos_pop4[a2];
                const pa3: u5 = bitcos_pop4[a3];
                const oa2: u5 = pa0 + pa1;
                const oa3: u5 = oa2 + pa2;
                const pop_lo: u6 = @as(u6, oa3) + @as(u6, pa3);

                const pb0: u5 = bitcos_pop4[b0];
                const pb1: u5 = bitcos_pop4[b1];
                const pb2: u5 = bitcos_pop4[b2];
                const pb3: u5 = bitcos_pop4[b3];
                const ob2: u5 = pb0 + pb1;
                const ob3: u5 = ob2 + pb2;
                const pop_hi: u6 = @as(u6, ob3) + @as(u6, pb3);
                sbit += @as(usize, pop_lo) + @as(usize, pop_hi);

                const s_lo: u32 = @truncate(s64);
                const s_hi: u32 = @truncate(s64 >> pop_lo);

                const t_base: usize = wi * 32;
                const w0: u64 = @as(u64, bitcos_unpack4_lut[(a0 << 4) | @as(usize, s_lo & 15)]) |
                    (@as(u64, bitcos_unpack4_lut[(a1 << 4) | @as(usize, (s_lo >> pa0) & 15)]) << 32);
                const w1: u64 = @as(u64, bitcos_unpack4_lut[(a2 << 4) | @as(usize, (s_lo >> oa2) & 15)]) |
                    (@as(u64, bitcos_unpack4_lut[(a3 << 4) | @as(usize, (s_lo >> oa3) & 15)]) << 32);
                const w2: u64 = @as(u64, bitcos_unpack4_lut[(b0 << 4) | @as(usize, s_hi & 15)]) |
                    (@as(u64, bitcos_unpack4_lut[(b1 << 4) | @as(usize, (s_hi >> pb0) & 15)]) << 32);
                const w3: u64 = @as(u64, bitcos_unpack4_lut[(b2 << 4) | @as(usize, (s_hi >> ob2) & 15)]) |
                    (@as(u64, bitcos_unpack4_lut[(b3 << 4) | @as(usize, (s_hi >> ob3) & 15)]) << 32);
                std.mem.writeInt(u64, trits[t_base + 0 ..][0..8], w0, .little);
                std.mem.writeInt(u64, trits[t_base + 8 ..][0..8], w1, .little);
                std.mem.writeInt(u64, trits[t_base + 16 ..][0..8], w2, .little);
                std.mem.writeInt(u64, trits[t_base + 24 ..][0..8], w3, .little);
            }

            if (!fast_row_flush and stage_off + 28 > stage.len) {
                flushPtqStage(dst_rows[dst_off..][0..stage_off], stage[0..stage_off], stage_ns_out);
                dst_off += stage_off;
                stage_off = 0;
            }
            const out = stage[stage_off..][0..28];

            // Part 0: 16 bytes via 16-wide u8 Horner + exact pure-u16 ceil(q*256/243).
            const t0: V16u8 = trits[0..16].*;
            const t1: V16u8 = trits[16..32].*;
            const t2: V16u8 = trits[32..48].*;
            const t3: V16u8 = trits[48..64].*;
            const t4: V16u8 = trits[64..80].*;
            var q0: V16u8 = t0 +% t0 +% t0 +% t1;
            q0 = q0 +% q0 +% q0 +% t2;
            q0 = q0 +% q0 +% q0 +% t3;
            q0 = q0 +% q0 +% q0 +% t4;
            const q0_16: V16u16 = q0;
            const x0: V16u16 = q0_16 *% c13_16 +% c242_16;
            const d0: V16u16 = (x0 +% ((x0 *% c14_16) >> sh8_16)) >> sh8_16;
            out[0..16].* = q0 +% @as(V16u8, @truncate(d0));

            // Part 1: 8 bytes via 8-wide u8 Horner + exact pure-u16 ceil(q*256/243).
            const tu0: V8u8 = trits[80..88].*;
            const tu1: V8u8 = trits[88..96].*;
            const tu2: V8u8 = trits[96..104].*;
            const tu3: V8u8 = trits[104..112].*;
            const tu4: V8u8 = trits[112..120].*;
            var q1: V8u8 = tu0 +% tu0 +% tu0 +% tu1;
            q1 = q1 +% q1 +% q1 +% tu2;
            q1 = q1 +% q1 +% q1 +% tu3;
            q1 = q1 +% q1 +% q1 +% tu4;
            const q1_16: V8u16 = q1;
            const x1: V8u16 = q1_16 *% c13_8 +% c242_8;
            const d1: V8u16 = (x1 +% ((x1 *% c14_8) >> sh8_8)) >> sh8_8;
            out[16..24].* = q1 +% @as(V8u8, @truncate(d1));

            // Part 2: 2 bytes (4 trits each) + raw fp16 scale.
            const q2a: u32 = (((@as(u32, trits[120]) * 3 + trits[122]) * 3 + trits[124]) * 3 + trits[126]) * 3;
            const q2b: u32 = (((@as(u32, trits[121]) * 3 + trits[123]) * 3 + trits[125]) * 3 + trits[127]) * 3;
            out[24] = @intCast(q2a + ((q2a * 439 + 8043) >> 13));
            out[25] = @intCast(q2b + ((q2b * 439 + 8043) >> 13));
            @memcpy(out[26..28], bc[sc_row_off + blk * 2 ..][0..2]);
            stage_off += 28;
        }
    }
    if (stage_off > 0) {
        flushPtqStage(dst_rows[dst_off..][0..stage_off], stage[0..stage_off], stage_ns_out);
    }
    return true;
}

/// Whole-matrix convenience wrapper for `decodeBitcos1_0ToPtq1_0RowsSimd`.
pub fn decodeBitcos1_0ToPtq1_0Simd(bc: []const u8, rows: usize, cols: usize, dst: []u8) bool {
    return decodeBitcos1_0ToPtq1_0RowsSimd(bc, rows, cols, 0, rows, dst, null);
}

// ---------------------------------------------------------------- tests (no files needed)

test "block sizes match the C structs" {
    try std.testing.expectEqual(@as(usize, 54), Gear.tq1_0.blockBytes());
    try std.testing.expectEqual(@as(usize, 106), Gear.lm9.blockBytes());
    try std.testing.expectEqual(@as(usize, 130), Gear.lm16.blockBytes());
    try std.testing.expectEqual(@as(usize, 28), Gear.ptq1_0.blockBytes());
    try std.testing.expectEqual(@as(usize, 56), Gear.ptq2_0.blockBytes());
    try std.testing.expectEqual(@as(usize, 0), Gear.bitcos1_0.blockBytes());
    try std.testing.expect(Gear.bitcos1_0.isVariableLength() and !Gear.ptq1_0.isVariableLength());
    try std.testing.expect(Gear.ptq2_0.isTernary() and Gear.bitcos1_0.isTernary() and !Gear.lm9.isTernary());
    try std.testing.expectEqual(Gear.lm9, Gear.fromGgmlType(200).?);
    try std.testing.expectEqual(Gear.bitcos1_0, Gear.fromGgmlType(205).?);
    try std.testing.expect(Gear.fromGgmlType(1) == null);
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

    // Fast decodeBitcos1_0ToPtq1_0 and SIMD decodeBitcos1_0ToPtq1_0Simd must reproduce the original ptq1_0 bytes with 0 differing bits!
    const decoded_ptq1 = try a.alloc(u8, ptq1.len);
    defer a.free(decoded_ptq1);
    try std.testing.expect(decodeBitcos1_0ToPtq1_0(bc, rows, cols, decoded_ptq1));
    try std.testing.expectEqualSlices(u8, ptq1, decoded_ptq1);
    @memset(decoded_ptq1, 0x55);
    try std.testing.expect(decodeBitcos1_0ToPtq1_0Simd(bc, rows, cols, decoded_ptq1));
    try std.testing.expectEqualSlices(u8, ptq1, decoded_ptq1);

    // Reject bad header word, truncated buffer, wrong dst len, or out-of-bounds row_sign_bit.
    @memcpy(bad, bc);
    writeU32Le(bad, 0, readU32Le(bad, 0) + 1);
    try std.testing.expect(!decodeBitcos1_0ToPtq1_0(bad, rows, cols, decoded_ptq1));
    try std.testing.expect(!decodeBitcos1_0ToPtq1_0(bc[0 .. bc.len - 4], rows, cols, decoded_ptq1));
    try std.testing.expect(!decodeBitcos1_0ToPtq1_0(bc, rows, cols, decoded_ptq1[0 .. decoded_ptq1.len - 1]));
    @memcpy(bad, bc);
    writeU32Le(bad, 1, 0xFFFF_FFF0);
    try std.testing.expect(!decodeBitcos1_0ToPtq1_0(bad, rows, cols, decoded_ptq1));
}

test "decodeBitcos1_0ToPtq1_0 matches canonical ptq1_0 bytes on Sinkguard shapes and wide staging flush" {
    const a = std.testing.allocator;
    // Exercise both Sinkguard shapes (K=2048 -> 448 B/row, K=512 -> 112 B/row) and K=10240 (2240 B/row > 2048 B stage buf).
    const cases = [_]struct { rows: usize, cols: usize }{
        .{ .rows = 16, .cols = 2048 },
        .{ .rows = 32, .cols = 512 },
        .{ .rows = 3, .cols = 10240 },
    };
    var prng = std.Random.DefaultPrng.init(0x56_B17C05);
    const rnd = prng.random();
    for (cases) |tc| {
        const nb = tc.cols / 128;
        const ptq = try a.alloc(u8, tc.rows * nb * 28);
        defer a.free(ptq);
        for (0..tc.rows) |r| {
            for (0..nb) |b| {
                var trits: [128]i8 = undefined;
                for (&trits) |*t| {
                    const u = rnd.uintLessThan(u32, 1000);
                    t.* = if (u < 507) 0 else if (u < 753) 1 else -1;
                }
                const sc_bits: u16 = @as(u16, @intCast(rnd.uintLessThan(u32, 0x3C00))) | 0x0400;
                const blk = packPtq1Block(trits, @bitCast(sc_bits));
                @memcpy(ptq[(r * nb + b) * 28 ..][0..28], &blk);
            }
        }
        const bc = try encodeBitcos1_0FromPtq1(a, ptq, tc.rows, tc.cols);
        defer a.free(bc);
        const rt = try a.alloc(u8, ptq.len);
        defer a.free(rt);
        try std.testing.expect(decodeBitcos1_0ToPtq1_0(bc, tc.rows, tc.cols, rt));
        try std.testing.expectEqualSlices(u8, ptq, rt);

        // Round 3 SIMD whole-matrix and arbitrary row-stripe decode must match canonical ptq1_0 bytes with 0 differing bits!
        const rt_simd = try a.alloc(u8, ptq.len);
        defer a.free(rt_simd);
        try std.testing.expect(decodeBitcos1_0ToPtq1_0Simd(bc, tc.rows, tc.cols, rt_simd));
        try std.testing.expectEqualSlices(u8, ptq, rt_simd);

        const row_b = nb * 28;
        for ([_]usize{ 1, 2, 3, 4, 7 }) |n_stripes| {
            @memset(rt_simd, 0xAA);
            var stage_ns: u64 = 0;
            for (0..n_stripes) |si| {
                const r0 = (tc.rows * si) / n_stripes;
                const r1 = (tc.rows * (si + 1)) / n_stripes;
                try std.testing.expect(decodeBitcos1_0ToPtq1_0RowsSimd(
                    bc,
                    tc.rows,
                    tc.cols,
                    r0,
                    r1,
                    rt_simd[r0 * row_b .. r1 * row_b],
                    &stage_ns,
                ));
            }
            try std.testing.expectEqualSlices(u8, ptq, rt_simd);
        }
    }

    // Exercise wide K=20480 (row_bytes = 4480 > 4096 stage buf) to cover the !fast_row_flush path + invalid range rejection.
    {
        const rows_w: usize = 2;
        const cols_w: usize = 20480;
        const nb_w = cols_w / 128;
        const ptq_w = try a.alloc(u8, rows_w * nb_w * 28);
        defer a.free(ptq_w);
        for (0..rows_w) |r| {
            for (0..nb_w) |b| {
                var trits: [128]i8 = undefined;
                for (&trits) |*t| {
                    const u = rnd.uintLessThan(u32, 1000);
                    t.* = if (u < 507) 0 else if (u < 753) 1 else -1;
                }
                const sc_bits: u16 = @as(u16, @intCast(rnd.uintLessThan(u32, 0x3C00))) | 0x0400;
                const blk = packPtq1Block(trits, @bitCast(sc_bits));
                @memcpy(ptq_w[(r * nb_w + b) * 28 ..][0..28], &blk);
            }
        }
        const bc_w = try encodeBitcos1_0FromPtq1(a, ptq_w, rows_w, cols_w);
        defer a.free(bc_w);
        const rt_w = try a.alloc(u8, ptq_w.len);
        defer a.free(rt_w);
        try std.testing.expect(decodeBitcos1_0ToPtq1_0Simd(bc_w, rows_w, cols_w, rt_w));
        try std.testing.expectEqualSlices(u8, ptq_w, rt_w);
        // Reject invalid row range, wrong dst length, or corrupt row_sign_bit.
        try std.testing.expect(!decodeBitcos1_0ToPtq1_0RowsSimd(bc_w, rows_w, cols_w, 2, 1, rt_w[0..0], null));
        try std.testing.expect(!decodeBitcos1_0ToPtq1_0RowsSimd(bc_w, rows_w, cols_w, 0, 3, rt_w, null));
        try std.testing.expect(!decodeBitcos1_0ToPtq1_0RowsSimd(bc_w, rows_w, cols_w, 0, 1, rt_w[0 .. nb_w * 28 - 1], null));
        const bad_w = try a.dupe(u8, bc_w);
        defer a.free(bad_w);
        writeU32Le(bad_w, 2, 0xFFFF_FFF0);
        try std.testing.expect(!decodeBitcos1_0ToPtq1_0RowsSimd(bad_w, rows_w, cols_w, 1, 2, rt_w[0 .. nb_w * 28], null));
    }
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
