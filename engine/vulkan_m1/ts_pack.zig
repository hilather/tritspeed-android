//! experts_ts.bin: the routed experts of a tritspeed-format Qwen4, one aligned record per expert, as ts_pack.py
//! writes them (the layout is documented there). This file reads the header and the index and decodes a record;
//! the expert cache reads records with one direct read each.

const std = @import("std");
const gears = @import("ts_gears.zig");

pub const magic = "TFVTSPK1".*;
pub const version: u32 = 1;
pub const header_bytes: usize = 4096;
pub const index_entry_bytes: usize = 24;

pub const Header = struct {
    n_layers: u32,
    n_experts: u32,
    d_model: u32,
    d_ff: u32,
    alignment: u32,
    index_off: u64,
    index_bytes: u64,
    data_off: u64,
    file_bytes: u64,
    codebooks: gears.Codebooks,
    rot_in_dim: u32,
    rot_mid_dim: u32,
    rot_in_off: u64,
    rot_mid_off: u64,
    source_sig: [32]u8,
    /// Bit 0 (has_absent_flag): some experts are dropped (pruned) and stored as absent index entries.
    /// Bit 1 (has_sidecars_flag): some experts carry packed per-expert sidecars inside their records.
    /// Bit 2 (has_bitcos_flag): one-plane experts use variable-length BITCOS (`Gear.bitcos1_0` / `Gear.bitcos1_cb8`) matrices.
    /// Bit 3 (has_scale_cb8_flag): expert scales are 8-bit indices into a per-layer-per-plane 256-entry FP16 codebook.
    flags: u32 = 0,
    /// Present experts when `flags` has has_absent_flag; 0 otherwise.
    kept_entries: u32 = 0,
    /// Byte offset of `[n_layers][scale_cb_planes][256]` little-endian FP16 scale codebooks, or 0 when unset.
    scale_cb_off: u64 = 0,
    /// Number of codebook planes per layer (2 when `has_scale_cb8_flag` is set; 0 otherwise).
    scale_cb_planes: u32 = 0,

    pub fn hasSidecars(h: *const Header) bool {
        return (h.flags & has_sidecars_flag) != 0;
    }

    pub fn hasBitcos(h: *const Header) bool {
        return (h.flags & has_bitcos_flag) != 0;
    }

    pub fn hasScaleCb8(h: *const Header) bool {
        return (h.flags & has_scale_cb8_flag) != 0;
    }

    pub fn scaleCbBytes(h: *const Header) ?u64 {
        if (!h.hasScaleCb8()) return 0;
        const lp = std.math.mul(u64, h.n_layers, h.scale_cb_planes) catch return null;
        return std.math.mul(u64, lp, gears.SCALE_CB_ENTRIES * 2) catch return null;
    }
};

/// Header flag: the pack holds absent (dropped) experts.
pub const has_absent_flag: u32 = 1;
/// Header flag: index bytes 18..24 carry (gu_rank: u8, dn_rank: u8, sidecar_off: u32) for packed sidecars.
pub const has_sidecars_flag: u32 = 2;
/// Header flag: one-plane experts use variable-length BITCOS (`Gear.bitcos1_0` or `Gear.bitcos1_cb8`) records.
pub const has_bitcos_flag: u32 = 4;
/// Header flag: expert scales use 8-bit indices into a per-layer-per-plane 256-entry FP16 codebook.
pub const has_scale_cb8_flag: u32 = 8;
pub const known_flags: u32 = has_absent_flag | has_sidecars_flag | has_bitcos_flag | has_scale_cb8_flag;
/// Gear byte of an absent entry (both gears), with offset and byte counts 0.
pub const absent_gear_byte: u8 = 0xFF;

pub fn isValidGuRank(r: u8) bool {
    return r == 0 or r == 32 or r == 64 or r == 128;
}

pub fn isValidDnRank(r: u8) bool {
    return r == 0 or r == 8 or r == 16 or r == 32;
}

/// Exact packed byte size of an expert's sidecar section (U, V, a, B, A, ad).
/// Returns 0 when both ranks are 0, or null on invalid ranks or overflow.
pub fn sidecarBytes(d_model: u32, d_ff: u32, gu_rank: u8, dn_rank: u8) ?u64 {
    if (!isValidGuRank(gu_rank) or !isValidDnRank(dn_rank)) return null;
    if (gu_rank == 0 and dn_rank == 0) return 0;
    var total: u64 = 0;
    if (gu_rank > 0) {
        const rg_bytes: u64 = @as(u64, gu_rank) / 8;
        const u_bytes = std.math.mul(u64, 2 * @as(u64, d_ff), rg_bytes) catch return null;
        const v_bytes = std.math.mul(u64, @as(u64, d_model), rg_bytes) catch return null;
        const a_bytes: u64 = @as(u64, gu_rank) * 2;
        total = std.math.add(u64, total, u_bytes) catch return null;
        total = std.math.add(u64, total, v_bytes) catch return null;
        total = std.math.add(u64, total, a_bytes) catch return null;
    }
    if (dn_rank > 0) {
        const b_bytes = std.math.mul(u64, @as(u64, d_model), @as(u64, dn_rank) / 2) catch return null;
        const a_bytes = std.math.mul(u64, @as(u64, dn_rank), @as(u64, d_ff) / 2) catch return null;
        const ad_bytes: u64 = @as(u64, dn_rank) * 4;
        total = std.math.add(u64, total, b_bytes) catch return null;
        total = std.math.add(u64, total, a_bytes) catch return null;
        total = std.math.add(u64, total, ad_bytes) catch return null;
    }
    return total;
}

pub const Entry = struct {
    off: u64,
    gate_up_bytes: u32,
    down_bytes: u32,
    gate_up_gear: gears.Gear,
    down_gear: gears.Gear,
    /// A dropped expert: no record, never routed to (the engine masks it out of the router's top-k).
    absent: bool = false,
    /// Gate/up ±1 sidecar rank (0, 32, 64, 128).
    gu_rank: u8 = 0,
    /// Down symmetric-INT4 sidecar rank (0, 8, 16, 32).
    dn_rank: u8 = 0,
    /// Byte offset of sidecar within the expert's record (4-byte aligned, >= gate_up_bytes + down_bytes), or 0.
    sidecar_off: u32 = 0,
    /// Exact byte length of sidecar payload, or 0 when gu_rank == 0 and dn_rank == 0.
    sidecar_bytes: u32 = 0,

    pub fn hasSidecar(e: Entry) bool {
        return e.gu_rank != 0 or e.dn_rank != 0;
    }

    pub fn recordBytes(e: Entry) usize {
        if (e.absent) return 0;
        if (e.hasSidecar()) return @as(usize, e.sidecar_off) + @as(usize, e.sidecar_bytes);
        return @as(usize, e.gate_up_bytes) + @as(usize, e.down_bytes);
    }
};

pub const IndexSummary = struct {
    total: usize,
    kept: usize,
    with_sidecar: usize,
    with_bitcos: usize = 0,
    with_scale_cb8: usize = 0,
};

pub const Error = error{ BadMagic, BadVersion, BadHeader, BadIndex, ShortRead, OpenFailed };

fn rd32(b: []const u8, at: usize) u32 {
    return std.mem.readInt(u32, b[at..][0..4], .little);
}
fn rd64(b: []const u8, at: usize) u64 {
    return std.mem.readInt(u64, b[at..][0..8], .little);
}
fn rdf32(b: []const u8, at: usize) f32 {
    return @bitCast(rd32(b, at));
}

/// Parse and check the 4096-byte header. `file_bytes` is the file's real size.
pub fn parseHeader(b: []const u8, file_bytes: u64) Error!Header {
    if (b.len < header_bytes) return error.ShortRead;
    if (!std.mem.eql(u8, b[0..8], &magic)) return error.BadMagic;
    if (rd32(b, 8) != version) return error.BadVersion;
    var h: Header = .{
        .n_layers = rd32(b, 12),
        .n_experts = rd32(b, 16),
        .d_model = rd32(b, 20),
        .d_ff = rd32(b, 24),
        .alignment = rd32(b, 28),
        .index_off = rd64(b, 32),
        .index_bytes = rd64(b, 40),
        .data_off = rd64(b, 48),
        .file_bytes = rd64(b, 56),
        .codebooks = .{},
        .rot_in_dim = rd32(b, 164),
        .rot_mid_dim = rd32(b, 168),
        .rot_in_off = rd64(b, 172),
        .rot_mid_off = rd64(b, 180),
        .source_sig = b[188..220].*,
        .flags = rd32(b, 220),
        .kept_entries = rd32(b, 224),
        .scale_cb_off = rd64(b, 228),
        .scale_cb_planes = rd32(b, 236),
    };
    if (h.flags & ~known_flags != 0) return error.BadHeader;
    if ((h.flags & has_absent_flag == 0) != (h.kept_entries == 0)) return error.BadHeader;
    if (!h.hasScaleCb8()) {
        if (h.scale_cb_off != 0 or h.scale_cb_planes != 0) return error.BadHeader;
    } else {
        if (h.scale_cb_planes != gears.SCALE_CB_PLANES or h.scale_cb_off == 0 or (h.scale_cb_off & 1) != 0)
            return error.BadHeader;
    }
    for (0..9) |i| h.codebooks.lm9[i] = rdf32(b, 64 + 4 * i);
    for (0..16) |i| h.codebooks.lm16[i] = rdf32(b, 100 + 4 * i);
    for (h.codebooks.lm9) |v| if (!std.math.isFinite(v)) return error.BadHeader;
    for (h.codebooks.lm16) |v| if (!std.math.isFinite(v)) return error.BadHeader;
    const entries = @as(u64, h.n_layers) * h.n_experts;
    if (h.n_layers == 0 or h.n_experts == 0 or h.d_model == 0 or h.d_ff == 0) return error.BadHeader;
    if (h.d_model % gears.QK != 0 or h.d_ff % gears.QK != 0) return error.BadHeader;
    if (h.alignment == 0 or h.alignment % 4096 != 0) return error.BadHeader;
    if (h.file_bytes != file_bytes) return error.BadHeader;
    // Every range check below is written so it cannot overflow: end = off + len is never formed unchecked.
    const want_index = std.math.mul(u64, entries, index_entry_bytes) catch return error.BadHeader;
    if (h.index_off < header_bytes or h.index_bytes != want_index) return error.BadHeader;
    if (!inRange(h.index_off, h.index_bytes, h.file_bytes)) return error.BadHeader;
    const index_end = h.index_off + h.index_bytes;
    if (h.data_off % h.alignment != 0 or h.data_off < index_end or h.data_off > h.file_bytes) return error.BadHeader;
    // Signs: offset 0 means "none", and then the dimension must be 0 too; a dimension needs a real range.
    if ((h.rot_in_off == 0) != (h.rot_in_dim == 0)) return error.BadHeader;
    if ((h.rot_mid_off == 0) != (h.rot_mid_dim == 0)) return error.BadHeader;
    if (h.rot_in_off != 0 and (h.rot_in_off < index_end or !inRange(h.rot_in_off, h.rot_in_dim, h.data_off)))
        return error.BadHeader;
    if (h.rot_mid_off != 0 and (h.rot_mid_off < index_end or !inRange(h.rot_mid_off, h.rot_mid_dim, h.data_off)))
        return error.BadHeader;
    if (h.hasScaleCb8()) {
        const cb_bytes = h.scaleCbBytes() orelse return error.BadHeader;
        if (h.scale_cb_off < index_end or !inRange(h.scale_cb_off, cb_bytes, h.data_off))
            return error.BadHeader;
    }
    return h;
}

/// True when [off, off + len) lies inside [0, limit), without forming off + len.
fn inRange(off: u64, len: u64, limit: u64) bool {
    return off <= limit and len <= limit - off;
}

/// Parse and check index entry `i` (layer-major: i = layer * n_experts + expert).
pub fn parseEntry(h: *const Header, index: []const u8, i: usize) Error!Entry {
    const at = i * index_entry_bytes;
    if (at + index_entry_bytes > index.len) return error.BadIndex;
    if (index[at + 16] == absent_gear_byte or index[at + 17] == absent_gear_byte) {
        if (h.flags & has_absent_flag == 0) return error.BadIndex;
        if (index[at + 16] != absent_gear_byte or index[at + 17] != absent_gear_byte) return error.BadIndex;
        if (rd64(index, at) != 0 or rd32(index, at + 8) != 0 or rd32(index, at + 12) != 0) return error.BadIndex;
        for (index[at + 18 .. at + 24]) |z| if (z != 0) return error.BadIndex;
        return .{ .off = 0, .gate_up_bytes = 0, .down_bytes = 0, .gate_up_gear = .ptq1_0, .down_gear = .ptq1_0, .absent = true };
    }
    const gu_g = std.enums.fromInt(gears.Gear, index[at + 16]) orelse return error.BadIndex;
    const dn_g = std.enums.fromInt(gears.Gear, index[at + 17]) orelse return error.BadIndex;
    if ((gu_g == .bitcos1_0 or dn_g == .bitcos1_0 or gu_g == .bitcos1_cb8 or dn_g == .bitcos1_cb8) and (h.flags & has_bitcos_flag == 0))
        return error.BadIndex;
    if ((gu_g.usesScaleCb8() or dn_g.usesScaleCb8()) and (h.flags & has_scale_cb8_flag == 0))
        return error.BadIndex;
    var e: Entry = .{
        .off = rd64(index, at),
        .gate_up_bytes = rd32(index, at + 8),
        .down_bytes = rd32(index, at + 12),
        .gate_up_gear = gu_g,
        .down_gear = dn_g,
    };
    if (gu_g == .bitcos1_0) {
        if (e.gate_up_bytes % 4 != 0) return error.BadIndex;
        const min_gu = gears.minBitcosBytes(2 * @as(u64, h.d_ff), h.d_model) orelse return error.BadIndex;
        const max_gu = gears.maxBitcosBytes(2 * @as(u64, h.d_ff), h.d_model) orelse return error.BadIndex;
        if (e.gate_up_bytes < min_gu or e.gate_up_bytes > max_gu) return error.BadIndex;
    } else if (gu_g == .bitcos1_cb8) {
        if (e.gate_up_bytes % 4 != 0) return error.BadIndex;
        const min_gu = gears.minBitcosCb8Bytes(2 * @as(u64, h.d_ff), h.d_model) orelse return error.BadIndex;
        const max_gu = gears.maxBitcosCb8Bytes(2 * @as(u64, h.d_ff), h.d_model) orelse return error.BadIndex;
        if (e.gate_up_bytes < min_gu or e.gate_up_bytes > max_gu) return error.BadIndex;
    } else {
        const want_gu = std.math.mul(u64, @as(u64, gu_g.rowBytes(h.d_model)), 2 * @as(u64, h.d_ff)) catch return error.BadIndex;
        if (e.gate_up_bytes != want_gu) return error.BadIndex;
    }
    if (dn_g == .bitcos1_0) {
        if (e.down_bytes % 4 != 0) return error.BadIndex;
        const min_dn = gears.minBitcosBytes(h.d_model, h.d_ff) orelse return error.BadIndex;
        const max_dn = gears.maxBitcosBytes(h.d_model, h.d_ff) orelse return error.BadIndex;
        if (e.down_bytes < min_dn or e.down_bytes > max_dn) return error.BadIndex;
    } else if (dn_g == .bitcos1_cb8) {
        if (e.down_bytes % 4 != 0) return error.BadIndex;
        const min_dn = gears.minBitcosCb8Bytes(h.d_model, h.d_ff) orelse return error.BadIndex;
        const max_dn = gears.maxBitcosCb8Bytes(h.d_model, h.d_ff) orelse return error.BadIndex;
        if (e.down_bytes < min_dn or e.down_bytes > max_dn) return error.BadIndex;
    } else {
        const want_dn = std.math.mul(u64, @as(u64, dn_g.rowBytes(h.d_ff)), h.d_model) catch return error.BadIndex;
        if (e.down_bytes != want_dn) return error.BadIndex;
    }
    if (h.flags & has_sidecars_flag == 0) {
        for (index[at + 18 .. at + 24]) |z| if (z != 0) return error.BadIndex;
    } else {
        const gu_rank = index[at + 18];
        const dn_rank = index[at + 19];
        const sc_off = rd32(index, at + 20);
        if (!isValidGuRank(gu_rank) or !isValidDnRank(dn_rank)) return error.BadIndex;
        if (gu_rank == 0 and dn_rank == 0) {
            if (sc_off != 0) return error.BadIndex;
        } else {
            const base_bytes = @as(u64, e.gate_up_bytes) + @as(u64, e.down_bytes);
            if (sc_off % 4 != 0 or sc_off < base_bytes) return error.BadIndex;
            const sc_b = sidecarBytes(h.d_model, h.d_ff, gu_rank, dn_rank) orelse return error.BadIndex;
            if (sc_b == 0 or sc_b > std.math.maxInt(u32)) return error.BadIndex;
            const end_rel = std.math.add(u64, sc_off, sc_b) catch return error.BadIndex;
            if (end_rel > std.math.maxInt(u32)) return error.BadIndex;
            e.gu_rank = gu_rank;
            e.dn_rank = dn_rank;
            e.sidecar_off = sc_off;
            e.sidecar_bytes = @intCast(sc_b);
        }
    }
    if (e.off % h.alignment != 0 or e.off < h.data_off or !inRange(e.off, e.recordBytes(), h.file_bytes))
        return error.BadIndex;
    return e;
}

/// Validate every entry in `index` against `h`: checks absent count and enforces that `has_sidecars_flag`
/// requires at least one entry carrying a sidecar and `has_bitcos_flag` requires at least one BITCOS entry.
pub fn validateIndex(h: *const Header, index: []const u8) Error!IndexSummary {
    const total = std.math.mul(usize, @as(usize, h.n_layers), @as(usize, h.n_experts)) catch return error.BadIndex;
    if (index.len < total * index_entry_bytes) return error.BadIndex;
    var kept: usize = 0;
    var with_sidecar: usize = 0;
    var with_bitcos: usize = 0;
    var with_scale_cb8: usize = 0;
    for (0..total) |i| {
        const e = try parseEntry(h, index, i);
        if (!e.absent) {
            kept += 1;
            if (e.hasSidecar()) with_sidecar += 1;
            if (e.gate_up_gear == .bitcos1_0 or e.down_gear == .bitcos1_0 or e.gate_up_gear == .bitcos1_cb8 or e.down_gear == .bitcos1_cb8)
                with_bitcos += 1;
            if (e.gate_up_gear.usesScaleCb8() or e.down_gear.usesScaleCb8())
                with_scale_cb8 += 1;
        }
    }
    if ((h.flags & has_absent_flag) != 0 and kept != h.kept_entries) return error.BadIndex;
    if ((h.flags & has_sidecars_flag) != 0 and with_sidecar == 0) return error.BadIndex;
    if ((h.flags & has_bitcos_flag) != 0 and with_bitcos == 0) return error.BadIndex;
    if ((h.flags & has_scale_cb8_flag) != 0 and with_scale_cb8 == 0) return error.BadIndex;
    return .{ .total = total, .kept = kept, .with_sidecar = with_sidecar, .with_bitcos = with_bitcos, .with_scale_cb8 = with_scale_cb8 };
}

/// Parse raw FP16 scale codebook bytes `[n_layers * scale_cb_planes * 256 * 2]` into validated finite f32 entries.
pub fn loadScaleCodebooks(h: *const Header, raw_f16: []const u8, out_f32: []f32) Error!void {
    const want = h.scaleCbBytes() orelse return error.BadHeader;
    if (raw_f16.len != want or out_f32.len * 2 != want) return error.BadHeader;
    if (!gears.decodeScaleCbF16(raw_f16, out_f32)) return error.BadHeader;
}

/// Parse raw FP16 scale codebook bytes into both raw u16 FP16 bits (for expand-on-load) and finite f32 entries.
pub fn loadScaleCodebooksRaw(h: *const Header, raw_f16: []const u8, out_f16: []u16, out_f32: []f32) Error!void {
    const want = h.scaleCbBytes() orelse return error.BadHeader;
    if (raw_f16.len != want or out_f16.len * 2 != want or out_f32.len * 2 != want) return error.BadHeader;
    if (!gears.decodeScaleCbF16Raw(raw_f16, out_f16, out_f32)) return error.BadHeader;
}

/// Byte size of one expanded plain `ptq1_0` (28 B/block) or `ptq2_0` (56 B/block) matrix.
pub inline fn expandedPtqPartBytes(two_planes: bool, rows: usize, cols: usize) usize {
    const blk_b: usize = if (two_planes) 56 else 28;
    return rows * (cols / 128) * blk_b;
}

/// Total unaligned byte size of one expanded plain `ptq1_0`/`ptq2_0` expert record (including optional sidecar).
pub inline fn expandedPtqRecordBytes(d_model: u32, d_ff: u32, two_planes: bool, sidecar_bytes: u32) usize {
    const gu_b = expandedPtqPartBytes(two_planes, 2 * @as(usize, d_ff), @as(usize, d_model));
    const dn_b = expandedPtqPartBytes(two_planes, @as(usize, d_model), @as(usize, d_ff));
    return gu_b + dn_b + @as(usize, sidecar_bytes);
}

/// Expand one CB8 expert record (`ptq1_cb8`, `ptq2_cb8`, or `bitcos1_cb8`, with optional sidecar)
/// into a plain FP16-scale `ptq1_0` / `ptq2_0` record (sidecar copied verbatim to `dst[exp_gu + exp_dn..]`).
/// Returns false if a BITCOS+CB8 matrix fails bounds/header checks or `src`/`dst` is undersized.
pub fn expandRecordToPtq(
    d_model: u32,
    d_ff: u32,
    e: Entry,
    src: []const u8,
    cb0_f16: *const [gears.SCALE_CB_ENTRIES]u16,
    cb1_f16: *const [gears.SCALE_CB_ENTRIES]u16,
    dst: []u8,
) bool {
    if (e.absent) return true;
    const two = (e.gate_up_gear == .ptq2_cb8);
    if (two != (e.down_gear == .ptq2_cb8)) return false;
    const gu_rows: usize = 2 * @as(usize, d_ff);
    const dn_rows: usize = @as(usize, d_model);
    const exp_gu = expandedPtqPartBytes(two, gu_rows, @as(usize, d_model));
    const exp_dn = expandedPtqPartBytes(two, dn_rows, @as(usize, d_ff));
    if (src.len < e.recordBytes() or dst.len < exp_gu + exp_dn + @as(usize, e.sidecar_bytes)) return false;

    const src_gu = src[0..e.gate_up_bytes];
    const src_dn = src[e.gate_up_bytes..][0..e.down_bytes];
    switch (e.gate_up_gear) {
        .ptq1_cb8 => gears.expandPtq1Cb8MatrixToPtq1(src_gu, cb0_f16, gu_rows, @as(usize, d_model), dst[0..exp_gu]),
        .ptq2_cb8 => gears.expandPtq2Cb8MatrixToPtq2(src_gu, cb0_f16, cb1_f16, gu_rows, @as(usize, d_model), dst[0..exp_gu]),
        .bitcos1_cb8 => if (!gears.expandBitcos1Cb8MatrixToPtq1(src_gu, cb0_f16, gu_rows, @as(usize, d_model), dst[0..exp_gu])) return false,
        else => return false,
    }
    switch (e.down_gear) {
        .ptq1_cb8 => gears.expandPtq1Cb8MatrixToPtq1(src_dn, cb0_f16, dn_rows, @as(usize, d_ff), dst[exp_gu..][0..exp_dn]),
        .ptq2_cb8 => gears.expandPtq2Cb8MatrixToPtq2(src_dn, cb0_f16, cb1_f16, dn_rows, @as(usize, d_ff), dst[exp_gu..][0..exp_dn]),
        .bitcos1_cb8 => if (!gears.expandBitcos1Cb8MatrixToPtq1(src_dn, cb0_f16, dn_rows, @as(usize, d_ff), dst[exp_gu..][0..exp_dn])) return false,
        else => return false,
    }
    if (e.sidecar_bytes > 0) {
        @memcpy(dst[exp_gu + exp_dn ..][0..e.sidecar_bytes], src[e.sidecar_off..][0..e.sidecar_bytes]);
    }
    return true;
}

fn expandPartRowsToPtq(
    two: bool,
    bitcos: bool,
    src_part: []const u8,
    cb0_f16: *const [gears.SCALE_CB_ENTRIES]u16,
    cb1_f16: *const [gears.SCALE_CB_ENTRIES]u16,
    rows: usize,
    cols: usize,
    r0: usize,
    r1: usize,
    dst_part: []u8,
) bool {
    const nb = cols / 128;
    const row_b: usize = nb * (if (two) @as(usize, 56) else 28);
    const d_slice = dst_part[r0 * row_b ..][0 .. (r1 - r0) * row_b];
    if (bitcos) {
        if (two) return false;
        return gears.expandBitcos1Cb8RowsToPtq1(src_part, cb0_f16, rows, cols, r0, r1, d_slice);
    } else if (two) {
        gears.expandPtq2Cb8RowsToPtq2(src_part, cb0_f16, cb1_f16, rows, cols, r0, r1, d_slice);
        return true;
    } else {
        gears.expandPtq1Cb8RowsToPtq1(src_part, cb0_f16, rows, cols, r0, r1, d_slice);
        return true;
    }
}

/// Expand chunk `ci` of `nc` (`nc` in `{1, 2, 4}`, `ci < nc`) of an unpadded resident CB8 (or BITCOS+CB8)
/// expert record into its disjoint byte slice of an FP16 `ptq1_0`/`ptq2_0` (+ sidecar) GPU slot `dst`.
/// Safe for concurrent lock-free execution across worker threads for distinct `ci` values.
pub fn expandRecordChunkToPtq(
    d_model: u32,
    d_ff: u32,
    two: bool,
    bitcos: bool,
    gu_bytes: usize,
    dn_bytes: usize,
    sc_off: usize,
    sc_bytes: usize,
    src_rec: []const u8,
    cb0_f16: *const [gears.SCALE_CB_ENTRIES]u16,
    cb1_f16: *const [gears.SCALE_CB_ENTRIES]u16,
    ci: usize,
    nc: usize,
    dst: []u8,
) bool {
    if (ci >= nc or (nc != 1 and nc != 2 and nc != 4)) return false;
    const gu_rows: usize = 2 * @as(usize, d_ff);
    const dn_rows: usize = @as(usize, d_model);
    const exp_gu = expandedPtqPartBytes(two, gu_rows, @as(usize, d_model));
    const exp_dn = expandedPtqPartBytes(two, dn_rows, @as(usize, d_ff));
    const need_src = gu_bytes + dn_bytes + sc_bytes;
    if (src_rec.len < need_src or dst.len < exp_gu + exp_dn + sc_bytes) return false;
    if (sc_bytes > 0 and (sc_off + sc_bytes > src_rec.len)) return false;

    const src_gu = src_rec[0..gu_bytes];
    const src_dn = src_rec[gu_bytes..][0..dn_bytes];

    if (nc == 1) {
        if (!expandPartRowsToPtq(two, bitcos, src_gu, cb0_f16, cb1_f16, gu_rows, @as(usize, d_model), 0, gu_rows, dst[0..exp_gu])) return false;
        if (!expandPartRowsToPtq(two, bitcos, src_dn, cb0_f16, cb1_f16, dn_rows, @as(usize, d_ff), 0, dn_rows, dst[exp_gu..][0..exp_dn])) return false;
        if (sc_bytes > 0) @memcpy(dst[exp_gu + exp_dn ..][0..sc_bytes], src_rec[sc_off..][0..sc_bytes]);
        return true;
    }
    if (nc == 2) {
        if (ci == 0) {
            return expandPartRowsToPtq(two, bitcos, src_gu, cb0_f16, cb1_f16, gu_rows, @as(usize, d_model), 0, gu_rows, dst[0..exp_gu]);
        }
        if (!expandPartRowsToPtq(two, bitcos, src_dn, cb0_f16, cb1_f16, dn_rows, @as(usize, d_ff), 0, dn_rows, dst[exp_gu..][0..exp_dn])) return false;
        if (sc_bytes > 0) @memcpy(dst[exp_gu + exp_dn ..][0..sc_bytes], src_rec[sc_off..][0..sc_bytes]);
        return true;
    }
    // nc == 4: 2-way row split on gate_up (ci=0,1) + 2-way row split on down (ci=2,3) + sidecar copy on ci=3.
    const gu_mid = gu_rows / 2;
    const dn_mid = dn_rows / 2;
    return switch (ci) {
        0 => expandPartRowsToPtq(two, bitcos, src_gu, cb0_f16, cb1_f16, gu_rows, @as(usize, d_model), 0, gu_mid, dst[0..exp_gu]),
        1 => expandPartRowsToPtq(two, bitcos, src_gu, cb0_f16, cb1_f16, gu_rows, @as(usize, d_model), gu_mid, gu_rows, dst[0..exp_gu]),
        2 => expandPartRowsToPtq(two, bitcos, src_dn, cb0_f16, cb1_f16, dn_rows, @as(usize, d_ff), 0, dn_mid, dst[exp_gu..][0..exp_dn]),
        else => blk: {
            if (!expandPartRowsToPtq(two, bitcos, src_dn, cb0_f16, cb1_f16, dn_rows, @as(usize, d_ff), dn_mid, dn_rows, dst[exp_gu..][0..exp_dn])) break :blk false;
            if (sc_bytes > 0) @memcpy(dst[exp_gu + exp_dn ..][0..sc_bytes], src_rec[sc_off..][0..sc_bytes]);
            break :blk true;
        },
    };
}

/// Validate one expert's raw record bytes (including full BITCOS / BITCOS+CB8 matrix integrity when applicable).
/// Safe to call in ReleaseFast builds before `decodeRecord` / `decodeRecordWithCb`.
pub fn validateRecord(h: *const Header, e: Entry, rec: []const u8) bool {
    if (e.absent) return true;
    if (rec.len < e.recordBytes()) return false;
    if (e.gate_up_gear == .bitcos1_0) {
        if (!gears.validateBitcos1_0Matrix(rec[0..e.gate_up_bytes], 2 * @as(usize, h.d_ff), h.d_model)) return false;
    } else if (e.gate_up_gear == .bitcos1_cb8) {
        if (!gears.validateBitcos1Cb8Matrix(rec[0..e.gate_up_bytes], 2 * @as(usize, h.d_ff), h.d_model)) return false;
    }
    if (e.down_gear == .bitcos1_0) {
        if (!gears.validateBitcos1_0Matrix(rec[e.gate_up_bytes..][0..e.down_bytes], h.d_model, h.d_ff)) return false;
    } else if (e.down_gear == .bitcos1_cb8) {
        if (!gears.validateBitcos1Cb8Matrix(rec[e.gate_up_bytes..][0..e.down_bytes], h.d_model, h.d_ff)) return false;
    }
    return true;
}

fn decodePartWithCb(
    h: *const Header,
    g: gears.Gear,
    raw: []const u8,
    rows: usize,
    cols: usize,
    layer_cb: ?*const [gears.SCALE_CB_PLANES][gears.SCALE_CB_ENTRIES]f32,
    out: []f32,
) void {
    switch (g) {
        .bitcos1_0 => gears.decodeBitcos1_0Matrix(raw, rows, cols, out),
        .bitcos1_cb8 => gears.decodeBitcos1Cb8Matrix(raw, &layer_cb.?[0], rows, cols, out),
        .ptq1_cb8 => {
            const rb = g.rowBytes(cols);
            const cb0 = &layer_cb.?[0];
            for (0..rows) |r| {
                gears.decodePtq1Cb8Row(raw[r * rb ..][0..rb], cb0, out[r * cols ..][0..cols]);
            }
        },
        .ptq2_cb8 => {
            const rb = g.rowBytes(cols);
            const cb0 = &layer_cb.?[0];
            const cb1 = &layer_cb.?[1];
            for (0..rows) |r| {
                gears.decodePtq2Cb8Row(raw[r * rb ..][0..rb], cb0, cb1, out[r * cols ..][0..cols]);
            }
        },
        else => gears.decodeRow(g, raw, &h.codebooks, out),
    }
}

/// Decode one expert's record with an optional per-layer 2-plane scale codebook (required for `*_cb8` gears).
pub fn decodeRecordWithCb(
    h: *const Header,
    e: Entry,
    rec: []const u8,
    layer_cb: ?*const [gears.SCALE_CB_PLANES][gears.SCALE_CB_ENTRIES]f32,
    gate_up: []f32,
    down: []f32,
) void {
    std.debug.assert(rec.len >= e.recordBytes());
    std.debug.assert(gate_up.len == 2 * @as(usize, h.d_ff) * h.d_model and down.len == @as(usize, h.d_model) * h.d_ff);
    decodePartWithCb(h, e.gate_up_gear, rec[0..e.gate_up_bytes], 2 * @as(usize, h.d_ff), h.d_model, layer_cb, gate_up);
    decodePartWithCb(h, e.down_gear, rec[e.gate_up_bytes..][0..e.down_bytes], h.d_model, h.d_ff, layer_cb, down);
}

/// Decode one expert's record: gate_up into `gate_up` (2*d_ff rows of d_model), down into `down` (d_model rows of
/// d_ff), row-major, as the GGUF stores them.
pub fn decodeRecord(h: *const Header, e: Entry, rec: []const u8, gate_up: []f32, down: []f32) void {
    decodeRecordWithCb(h, e, rec, null, gate_up, down);
}

// ---------------------------------------------------------------- tests

fn synthHeader(buf: *[header_bytes]u8, file_bytes: u64) void {
    @memset(buf, 0);
    @memcpy(buf[0..8], &magic);
    std.mem.writeInt(u32, buf[8..12], version, .little);
    std.mem.writeInt(u32, buf[12..16], 2, .little); // layers
    std.mem.writeInt(u32, buf[16..20], 4, .little); // experts
    std.mem.writeInt(u32, buf[20..24], 512, .little);
    std.mem.writeInt(u32, buf[24..28], 256, .little);
    std.mem.writeInt(u32, buf[28..32], 4096, .little);
    std.mem.writeInt(u64, buf[32..40], 4096, .little);
    std.mem.writeInt(u64, buf[40..48], 8 * index_entry_bytes, .little);
    std.mem.writeInt(u64, buf[48..56], 8192, .little);
    std.mem.writeInt(u64, buf[56..64], file_bytes, .little);
    for (0..9) |i| std.mem.writeInt(u32, buf[64 + 4 * i ..][0..4], @bitCast(gears.lm9_default[i]), .little);
    for (0..16) |i| std.mem.writeInt(u32, buf[100 + 4 * i ..][0..4], @bitCast(gears.lm16_default[i]), .little);
}

test "header checks refuse what they should" {
    var b: [header_bytes]u8 = undefined;
    synthHeader(&b, 1 << 20);
    const h = try parseHeader(&b, 1 << 20);
    try std.testing.expectEqual(@as(u32, 512), h.d_model);
    try std.testing.expectError(error.BadHeader, parseHeader(&b, (1 << 20) + 1)); // size differs from the file
    b[0] = 'X';
    try std.testing.expectError(error.BadMagic, parseHeader(&b, 1 << 20));
    synthHeader(&b, 1 << 20);
    std.mem.writeInt(u64, b[40..48], 7 * index_entry_bytes, .little); // index too short for 2 x 4 experts
    try std.testing.expectError(error.BadHeader, parseHeader(&b, 1 << 20));
    synthHeader(&b, 1 << 20);
    std.mem.writeInt(u64, b[48..56], 8192 + 512, .little); // data not aligned
    try std.testing.expectError(error.BadHeader, parseHeader(&b, 1 << 20));
    synthHeader(&b, 1 << 20);
    std.mem.writeInt(u32, b[64..68], 0x7fc00000, .little); // NaN in a codebook
    try std.testing.expectError(error.BadHeader, parseHeader(&b, 1 << 20));
}

test "index entries are checked against the dims" {
    var b: [header_bytes]u8 = undefined;
    synthHeader(&b, 1 << 22);
    const h = try parseHeader(&b, 1 << 22);
    var idx: [8 * index_entry_bytes]u8 = @splat(0);
    const gu: u32 = @intCast(gears.Gear.ptq1_0.rowBytes(512) * 2 * 256);
    const dn: u32 = @intCast(gears.Gear.ptq2_0.rowBytes(256) * 512);
    std.mem.writeInt(u64, idx[0..8], 8192, .little);
    std.mem.writeInt(u32, idx[8..12], gu, .little);
    std.mem.writeInt(u32, idx[12..16], dn, .little);
    idx[16] = @intFromEnum(gears.Gear.ptq1_0);
    idx[17] = @intFromEnum(gears.Gear.ptq2_0);
    const e = try parseEntry(&h, &idx, 0);
    try std.testing.expectEqual(gears.Gear.ptq2_0, e.down_gear);
    idx[17] = 9; // no such gear
    try std.testing.expectError(error.BadIndex, parseEntry(&h, &idx, 0));
    idx[17] = @intFromEnum(gears.Gear.lm9); // the length no longer fits the gear
    try std.testing.expectError(error.BadIndex, parseEntry(&h, &idx, 0));
    idx[17] = @intFromEnum(gears.Gear.ptq2_0);
    std.mem.writeInt(u64, idx[0..8], 8192 + 4, .little); // unaligned record
    try std.testing.expectError(error.BadIndex, parseEntry(&h, &idx, 0));
}

test "absent (pruned) entries need the header flag and a clean all-zero entry" {
    var b: [header_bytes]u8 = undefined;
    synthHeader(&b, 1 << 22);
    var idx: [8 * index_entry_bytes]u8 = @splat(0);
    idx[16] = absent_gear_byte;
    idx[17] = absent_gear_byte;
    const plain = try parseHeader(&b, 1 << 22);
    try std.testing.expectError(error.BadIndex, parseEntry(&plain, &idx, 0)); // no HAS_ABSENT flag
    std.mem.writeInt(u32, b[220..224], has_absent_flag, .little);
    try std.testing.expectError(error.BadHeader, parseHeader(&b, 1 << 22)); // flag set but kept_entries 0
    std.mem.writeInt(u32, b[224..228], 7, .little);
    const h = try parseHeader(&b, 1 << 22);
    try std.testing.expectEqual(@as(u32, 7), h.kept_entries);
    const e = try parseEntry(&h, &idx, 0);
    try std.testing.expect(e.absent);
    try std.testing.expectEqual(@as(usize, 0), e.recordBytes());
    idx[17] = @intFromEnum(gears.Gear.ptq1_0); // half-absent
    try std.testing.expectError(error.BadIndex, parseEntry(&h, &idx, 0));
    idx[17] = absent_gear_byte;
    std.mem.writeInt(u32, idx[8..12], 4096, .little); // absent but with bytes
    try std.testing.expectError(error.BadIndex, parseEntry(&h, &idx, 0));
    std.mem.writeInt(u32, b[220..224], 16, .little); // unknown flag bit
    try std.testing.expectError(error.BadHeader, parseHeader(&b, 1 << 22));
}

test "scale_cb8 flag, header checks, and bit-exact record round-trip" {
    const a = std.testing.allocator;
    var b: [header_bytes]u8 = undefined;
    synthHeader(&b, 1 << 22);
    // Shift data_off to leave room for 2 layers * 2 planes * 256 * 2 = 2048 bytes of scale codebooks
    const cb_off: u64 = 4096 + 8 * index_entry_bytes;
    std.mem.writeInt(u64, b[48..56], 8192, .little);
    // Non-zero scale_cb fields without flag must fail
    std.mem.writeInt(u64, b[228..236], cb_off, .little);
    try std.testing.expectError(error.BadHeader, parseHeader(&b, 1 << 22));
    // Flag set without valid planes/offset must fail
    std.mem.writeInt(u32, b[220..224], has_scale_cb8_flag, .little);
    try std.testing.expectError(error.BadHeader, parseHeader(&b, 1 << 22));
    std.mem.writeInt(u32, b[236..240], 2, .little);
    const h = try parseHeader(&b, 1 << 22);
    try std.testing.expect(h.hasScaleCb8());
    try std.testing.expectEqual(@as(?u64, 2 * 2 * 256 * 2), h.scaleCbBytes());

    const gu_cb1: u32 = @intCast(gears.Gear.ptq1_cb8.rowBytes(h.d_model) * 2 * h.d_ff);
    const dn_cb1: u32 = @intCast(gears.Gear.ptq1_cb8.rowBytes(h.d_ff) * h.d_model);
    const gu_cb2: u32 = @intCast(gears.Gear.ptq2_cb8.rowBytes(h.d_model) * 2 * h.d_ff);
    const dn_cb2: u32 = @intCast(gears.Gear.ptq2_cb8.rowBytes(h.d_ff) * h.d_model);

    var idx: [8 * index_entry_bytes]u8 = @splat(0);
    for (0..8) |i| {
        const at = i * index_entry_bytes;
        std.mem.writeInt(u64, idx[at..][0..8], 8192 + @as(u64, i) * 524288, .little);
        if (i == 0) {
            std.mem.writeInt(u32, idx[at + 8 ..][0..4], gu_cb2, .little);
            std.mem.writeInt(u32, idx[at + 12 ..][0..4], dn_cb2, .little);
            idx[at + 16] = @intFromEnum(gears.Gear.ptq2_cb8);
            idx[at + 17] = @intFromEnum(gears.Gear.ptq2_cb8);
        } else {
            std.mem.writeInt(u32, idx[at + 8 ..][0..4], gu_cb1, .little);
            std.mem.writeInt(u32, idx[at + 12 ..][0..4], dn_cb1, .little);
            idx[at + 16] = @intFromEnum(gears.Gear.ptq1_cb8);
            idx[at + 17] = @intFromEnum(gears.Gear.ptq1_cb8);
        }
    }
    const sum = try validateIndex(&h, &idx);
    try std.testing.expectEqual(@as(usize, 8), sum.with_scale_cb8);

    // Build a synthetic codebook and verify decodeRecordWithCb matches ptq1_0 / ptq2_0 bit-for-bit
    var cb_f16: [2][256]f16 = undefined;
    var cb_f32: [2][256]f32 = undefined;
    for (0..256) |i| {
        cb_f16[0][i] = @floatCast(0.005 + 0.0005 * @as(f32, @floatFromInt(i)));
        cb_f16[1][i] = @floatCast(0.002 + 0.0002 * @as(f32, @floatFromInt(i)));
        cb_f32[0][i] = @floatCast(cb_f16[0][i]);
        cb_f32[1][i] = @floatCast(cb_f16[1][i]);
    }
    const nb_gu = h.d_model / 128;
    const nb_dn = h.d_ff / 128;
    const gu_ptq1 = try a.alloc(u8, 2 * h.d_ff * nb_gu * 28);
    defer a.free(gu_ptq1);
    const dn_ptq1 = try a.alloc(u8, h.d_model * nb_dn * 28);
    defer a.free(dn_ptq1);
    const gu_idx = try a.alloc(u8, 2 * h.d_ff * nb_gu);
    defer a.free(gu_idx);
    const dn_idx = try a.alloc(u8, h.d_model * nb_dn);
    defer a.free(dn_idx);

    var prng = std.Random.DefaultPrng.init(0xCB8_7E57);
    prng.random().bytes(gu_ptq1);
    prng.random().bytes(dn_ptq1);
    for (gu_idx, 0..) |*ix, bi| {
        ix.* = @intCast(bi & 255);
        std.mem.writeInt(u16, gu_ptq1[bi * 28 + 26 ..][0..2], @bitCast(cb_f16[0][ix.*]), .little);
    }
    for (dn_idx, 0..) |*ix, bi| {
        ix.* = @intCast((bi * 3) & 255);
        std.mem.writeInt(u16, dn_ptq1[bi * 28 + 26 ..][0..2], @bitCast(cb_f16[0][ix.*]), .little);
    }

    const gu_cb_raw = try gears.encodePtq1Cb8FromPtq1(a, gu_ptq1, gu_idx, 2 * h.d_ff, h.d_model);
    defer a.free(gu_cb_raw);
    const dn_cb_raw = try gears.encodePtq1Cb8FromPtq1(a, dn_ptq1, dn_idx, h.d_model, h.d_ff);
    defer a.free(dn_cb_raw);
    const rec_ref = try a.alloc(u8, gu_ptq1.len + dn_ptq1.len);
    defer a.free(rec_ref);
    @memcpy(rec_ref[0..gu_ptq1.len], gu_ptq1);
    @memcpy(rec_ref[gu_ptq1.len..], dn_ptq1);
    const rec_cb = try a.alloc(u8, gu_cb_raw.len + dn_cb_raw.len);
    defer a.free(rec_cb);
    @memcpy(rec_cb[0..gu_cb_raw.len], gu_cb_raw);
    @memcpy(rec_cb[gu_cb_raw.len..], dn_cb_raw);

    const ent_ref: Entry = .{ .off = 8192, .gate_up_bytes = @intCast(gu_ptq1.len), .down_bytes = @intCast(dn_ptq1.len), .gate_up_gear = .ptq1_0, .down_gear = .ptq1_0 };
    const ent_cb: Entry = .{ .off = 8192, .gate_up_bytes = @intCast(gu_cb_raw.len), .down_bytes = @intCast(dn_cb_raw.len), .gate_up_gear = .ptq1_cb8, .down_gear = .ptq1_cb8 };

    const gu_a = try a.alloc(f32, 2 * @as(usize, h.d_ff) * h.d_model);
    defer a.free(gu_a);
    const dn_a = try a.alloc(f32, @as(usize, h.d_model) * h.d_ff);
    defer a.free(dn_a);
    const gu_b = try a.alloc(f32, 2 * @as(usize, h.d_ff) * h.d_model);
    defer a.free(gu_b);
    const dn_b = try a.alloc(f32, @as(usize, h.d_model) * h.d_ff);
    defer a.free(dn_b);

    decodeRecord(&h, ent_ref, rec_ref, gu_a, dn_a);
    decodeRecordWithCb(&h, ent_cb, rec_cb, &cb_f32, gu_b, dn_b);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(gu_a), std.mem.sliceAsBytes(gu_b));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(dn_a), std.mem.sliceAsBytes(dn_b));

    // Verify expandRecordToPtq produces 0-byte identical ptq1_0 + sidecar record vs FP16 reference!
    var cb0_u16: [gears.SCALE_CB_ENTRIES]u16 = undefined;
    var cb1_u16: [gears.SCALE_CB_ENTRIES]u16 = undefined;
    for (0..gears.SCALE_CB_ENTRIES) |ci| {
        cb0_u16[ci] = @bitCast(cb_f16[0][ci]);
        cb1_u16[ci] = @bitCast(cb_f16[1][ci]);
    }
    const sc_len: usize = 64;
    var sc_payload: [sc_len]u8 = undefined;
    prng.random().bytes(&sc_payload);

    const rec_ref_sc = try a.alloc(u8, rec_ref.len + sc_len);
    defer a.free(rec_ref_sc);
    @memcpy(rec_ref_sc[0..rec_ref.len], rec_ref);
    @memcpy(rec_ref_sc[rec_ref.len..], &sc_payload);

    const rec_cb_sc = try a.alloc(u8, rec_cb.len + sc_len);
    defer a.free(rec_cb_sc);
    @memcpy(rec_cb_sc[0..rec_cb.len], rec_cb);
    @memcpy(rec_cb_sc[rec_cb.len..], &sc_payload);

    const ent_cb_sc: Entry = .{
        .off = 8192,
        .gate_up_bytes = @intCast(gu_cb_raw.len),
        .down_bytes = @intCast(dn_cb_raw.len),
        .gate_up_gear = .ptq1_cb8,
        .down_gear = .ptq1_cb8,
        .gu_rank = 32,
        .dn_rank = 8,
        .sidecar_off = @intCast(rec_cb.len),
        .sidecar_bytes = @intCast(sc_len),
    };
    const rec_exp = try a.alloc(u8, expandedPtqRecordBytes(h.d_model, h.d_ff, false, @intCast(sc_len)));
    defer a.free(rec_exp);
    try std.testing.expect(expandRecordToPtq(h.d_model, h.d_ff, ent_cb_sc, rec_cb_sc, &cb0_u16, &cb1_u16, rec_exp));
    try std.testing.expectEqualSlices(u8, rec_ref_sc, rec_exp);

    // Also verify bitcos1_cb8 + sidecar expansion decodes bit-exact to rec_ref and preserves sidecar bytes.
    const gu_bc_cb = try gears.encodeBitcos1Cb8FromPtq1(a, gu_ptq1, gu_idx, 2 * h.d_ff, h.d_model);
    defer a.free(gu_bc_cb);
    const dn_bc_cb = try gears.encodeBitcos1Cb8FromPtq1(a, dn_ptq1, dn_idx, h.d_model, h.d_ff);
    defer a.free(dn_bc_cb);
    const rec_bc_sc = try a.alloc(u8, gu_bc_cb.len + dn_bc_cb.len + sc_len);
    defer a.free(rec_bc_sc);
    @memcpy(rec_bc_sc[0..gu_bc_cb.len], gu_bc_cb);
    @memcpy(rec_bc_sc[gu_bc_cb.len..][0..dn_bc_cb.len], dn_bc_cb);
    @memcpy(rec_bc_sc[gu_bc_cb.len + dn_bc_cb.len ..], &sc_payload);
    const ent_bc_sc: Entry = .{
        .off = 8192,
        .gate_up_bytes = @intCast(gu_bc_cb.len),
        .down_bytes = @intCast(dn_bc_cb.len),
        .gate_up_gear = .bitcos1_cb8,
        .down_gear = .bitcos1_cb8,
        .gu_rank = 32,
        .dn_rank = 8,
        .sidecar_off = @intCast(gu_bc_cb.len + dn_bc_cb.len),
        .sidecar_bytes = @intCast(sc_len),
    };
    const rec_bc_exp = try a.alloc(u8, expandedPtqRecordBytes(h.d_model, h.d_ff, false, @intCast(sc_len)));
    defer a.free(rec_bc_exp);
    try std.testing.expect(expandRecordToPtq(h.d_model, h.d_ff, ent_bc_sc, rec_bc_sc, &cb0_u16, &cb1_u16, rec_bc_exp));
    try std.testing.expectEqualSlices(u8, &sc_payload, rec_bc_exp[rec_ref.len..][0..sc_len]);
    decodeRecord(&h, ent_ref, rec_bc_exp[0..rec_ref.len], gu_b, dn_b);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(gu_a), std.mem.sliceAsBytes(gu_b));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(dn_a), std.mem.sliceAsBytes(dn_b));

    // Also verify ptq2_cb8 record expansion produces 0-byte identical ptq2_0 reference bytes!
    const gu_ptq2 = try a.alloc(u8, 2 * h.d_ff * nb_gu * 56);
    defer a.free(gu_ptq2);
    const dn_ptq2 = try a.alloc(u8, h.d_model * nb_dn * 56);
    defer a.free(dn_ptq2);
    const gu_idx1 = try a.alloc(u8, 2 * h.d_ff * nb_gu);
    defer a.free(gu_idx1);
    const dn_idx1 = try a.alloc(u8, h.d_model * nb_dn);
    defer a.free(dn_idx1);
    prng.random().bytes(gu_ptq2);
    prng.random().bytes(dn_ptq2);
    for (0..gu_idx.len) |bi| {
        gu_idx1[bi] = @intCast((bi * 7 + 5) & 255);
        std.mem.writeInt(u16, gu_ptq2[bi * 56 + 26 ..][0..2], cb0_u16[gu_idx[bi]], .little);
        std.mem.writeInt(u16, gu_ptq2[bi * 56 + 54 ..][0..2], cb1_u16[gu_idx1[bi]], .little);
    }
    for (0..dn_idx.len) |bi| {
        dn_idx1[bi] = @intCast((bi * 11 + 3) & 255);
        std.mem.writeInt(u16, dn_ptq2[bi * 56 + 26 ..][0..2], cb0_u16[dn_idx[bi]], .little);
        std.mem.writeInt(u16, dn_ptq2[bi * 56 + 54 ..][0..2], cb1_u16[dn_idx1[bi]], .little);
    }
    const gu_cb2_raw = try gears.encodePtq2Cb8FromPtq2(a, gu_ptq2, gu_idx, gu_idx1, 2 * h.d_ff, h.d_model);
    defer a.free(gu_cb2_raw);
    const dn_cb2_raw = try gears.encodePtq2Cb8FromPtq2(a, dn_ptq2, dn_idx, dn_idx1, h.d_model, h.d_ff);
    defer a.free(dn_cb2_raw);
    const rec2_ref = try a.alloc(u8, gu_ptq2.len + dn_ptq2.len);
    defer a.free(rec2_ref);
    @memcpy(rec2_ref[0..gu_ptq2.len], gu_ptq2);
    @memcpy(rec2_ref[gu_ptq2.len..], dn_ptq2);
    const rec2_cb = try a.alloc(u8, gu_cb2_raw.len + dn_cb2_raw.len);
    defer a.free(rec2_cb);
    @memcpy(rec2_cb[0..gu_cb2_raw.len], gu_cb2_raw);
    @memcpy(rec2_cb[gu_cb2_raw.len..], dn_cb2_raw);
    const ent2_cb: Entry = .{
        .off = 8192,
        .gate_up_bytes = @intCast(gu_cb2_raw.len),
        .down_bytes = @intCast(dn_cb2_raw.len),
        .gate_up_gear = .ptq2_cb8,
        .down_gear = .ptq2_cb8,
    };
    const rec2_exp = try a.alloc(u8, expandedPtqRecordBytes(h.d_model, h.d_ff, true, 0));
    defer a.free(rec2_exp);
    try std.testing.expect(expandRecordToPtq(h.d_model, h.d_ff, ent2_cb, rec2_cb, &cb0_u16, &cb1_u16, rec2_exp));
    try std.testing.expectEqualSlices(u8, rec2_ref, rec2_exp);

    // Verify 4-chunk parallel row-range resident decode matches full FP16 expand 0-bit byte-for-byte
    // for ptq1_cb8 + sidecar, ptq2_cb8, and bitcos1_cb8 + sidecar!
    const rec1_chunk4 = try a.alloc(u8, rec_exp.len);
    defer a.free(rec1_chunk4);
    @memset(rec1_chunk4, 0xA5);
    for (0..4) |ci| {
        try std.testing.expect(expandRecordChunkToPtq(
            h.d_model,
            h.d_ff,
            false,
            false,
            ent_cb_sc.gate_up_bytes,
            ent_cb_sc.down_bytes,
            ent_cb_sc.sidecar_off,
            ent_cb_sc.sidecar_bytes,
            rec_cb_sc,
            &cb0_u16,
            &cb1_u16,
            ci,
            4,
            rec1_chunk4,
        ));
    }
    try std.testing.expectEqualSlices(u8, rec_exp, rec1_chunk4);

    const rec2_chunk4 = try a.alloc(u8, rec2_exp.len);
    defer a.free(rec2_chunk4);
    @memset(rec2_chunk4, 0x5A);
    for (0..4) |ci| {
        try std.testing.expect(expandRecordChunkToPtq(
            h.d_model,
            h.d_ff,
            true,
            false,
            ent2_cb.gate_up_bytes,
            ent2_cb.down_bytes,
            0,
            0,
            rec2_cb,
            &cb0_u16,
            &cb1_u16,
            ci,
            4,
            rec2_chunk4,
        ));
    }
    try std.testing.expectEqualSlices(u8, rec2_exp, rec2_chunk4);

    // Also check bitcos1_cb8 + sidecar 4-chunk parallel decode == full expandRecordToPtq (0-bit identical!)
    const gu_bc_cb_c4 = try gears.encodeBitcos1Cb8FromPtq1(a, gu_ptq1, gu_idx, 2 * h.d_ff, h.d_model);
    defer a.free(gu_bc_cb_c4);
    const dn_bc_cb_c4 = try gears.encodeBitcos1Cb8FromPtq1(a, dn_ptq1, dn_idx, h.d_model, h.d_ff);
    defer a.free(dn_bc_cb_c4);
    const rec_bc_sc_c4 = try a.alloc(u8, gu_bc_cb_c4.len + dn_bc_cb_c4.len + sc_len);
    defer a.free(rec_bc_sc_c4);
    @memcpy(rec_bc_sc_c4[0..gu_bc_cb_c4.len], gu_bc_cb_c4);
    @memcpy(rec_bc_sc_c4[gu_bc_cb_c4.len..][0..dn_bc_cb_c4.len], dn_bc_cb_c4);
    @memcpy(rec_bc_sc_c4[gu_bc_cb_c4.len + dn_bc_cb_c4.len ..], &sc_payload);
    const ent_bc_sc_c4: Entry = .{
        .off = 8192,
        .gate_up_bytes = @intCast(gu_bc_cb_c4.len),
        .down_bytes = @intCast(dn_bc_cb_c4.len),
        .gate_up_gear = .bitcos1_cb8,
        .down_gear = .bitcos1_cb8,
        .gu_rank = 64,
        .dn_rank = 16,
        .sidecar_off = @intCast(gu_bc_cb_c4.len + dn_bc_cb_c4.len),
        .sidecar_bytes = @intCast(sc_len),
    };
    const rec_bc_full = try a.alloc(u8, rec_exp.len);
    defer a.free(rec_bc_full);
    const rec_bc_chunk4 = try a.alloc(u8, rec_exp.len);
    defer a.free(rec_bc_chunk4);
    @memset(rec_bc_chunk4, 0xCC);
    try std.testing.expect(expandRecordToPtq(h.d_model, h.d_ff, ent_bc_sc_c4, rec_bc_sc_c4, &cb0_u16, &cb1_u16, rec_bc_full));
    for (0..4) |ci| {
        try std.testing.expect(expandRecordChunkToPtq(
            h.d_model,
            h.d_ff,
            false,
            true,
            ent_bc_sc_c4.gate_up_bytes,
            ent_bc_sc_c4.down_bytes,
            ent_bc_sc_c4.sidecar_off,
            ent_bc_sc_c4.sidecar_bytes,
            rec_bc_sc_c4,
            &cb0_u16,
            &cb1_u16,
            ci,
            4,
            rec_bc_chunk4,
        ));
    }
    try std.testing.expectEqualSlices(u8, rec_bc_full, rec_bc_chunk4);
}

test "bitcos flag, variable-length bounds, and bit-exact record round-trip vs ptq1_0" {
    const a = std.testing.allocator;
    var b: [header_bytes]u8 = undefined;
    synthHeader(&b, 1 << 22);
    const plain = try parseHeader(&b, 1 << 22);
    try std.testing.expect(!plain.hasBitcos());

    const min_gu: u32 = @intCast(gears.minBitcosBytes(2 * 256, 512).?);
    const max_gu: u32 = @intCast(gears.maxBitcosBytes(2 * 256, 512).?);
    const min_dn: u32 = @intCast(gears.minBitcosBytes(512, 256).?);
    const max_dn: u32 = @intCast(gears.maxBitcosBytes(512, 256).?);

    var idx: [8 * index_entry_bytes]u8 = @splat(0);
    const gu_ptq: u32 = @intCast(gears.Gear.ptq2_0.rowBytes(512) * 2 * 256);
    const dn_ptq: u32 = @intCast(gears.Gear.ptq2_0.rowBytes(256) * 512);
    for (0..8) |i| {
        const at = i * index_entry_bytes;
        std.mem.writeInt(u64, idx[at..][0..8], 8192 + @as(u64, i) * 262144, .little);
        if (i == 0) {
            std.mem.writeInt(u32, idx[at + 8 ..][0..4], min_gu + 64, .little);
            std.mem.writeInt(u32, idx[at + 12 ..][0..4], min_dn + 32, .little);
            idx[at + 16] = @intFromEnum(gears.Gear.bitcos1_0);
            idx[at + 17] = @intFromEnum(gears.Gear.bitcos1_0);
        } else {
            std.mem.writeInt(u32, idx[at + 8 ..][0..4], gu_ptq, .little);
            std.mem.writeInt(u32, idx[at + 12 ..][0..4], dn_ptq, .little);
            idx[at + 16] = @intFromEnum(gears.Gear.ptq2_0);
            idx[at + 17] = @intFromEnum(gears.Gear.ptq2_0);
        }
    }

    // Without has_bitcos_flag, bitcos1_0 entry must be refused.
    try std.testing.expectError(error.BadIndex, parseEntry(&plain, &idx, 0));

    // With has_bitcos_flag set, variable-length entry parses and validates.
    std.mem.writeInt(u32, b[220..224], has_bitcos_flag, .little);
    const h = try parseHeader(&b, 1 << 22);
    try std.testing.expect(h.hasBitcos());
    const e0 = try parseEntry(&h, &idx, 0);
    try std.testing.expectEqual(gears.Gear.bitcos1_0, e0.gate_up_gear);
    try std.testing.expectEqual(@as(usize, min_gu + 64 + min_dn + 32), e0.recordBytes());
    const sum = try validateIndex(&h, &idx);
    try std.testing.expectEqual(@as(usize, 1), sum.with_bitcos);

    // Unaligned or out-of-range sizes refused.
    std.mem.writeInt(u32, idx[8..12], min_gu + 2, .little);
    try std.testing.expectError(error.BadIndex, parseEntry(&h, &idx, 0));
    std.mem.writeInt(u32, idx[8..12], min_gu - 4, .little);
    try std.testing.expectError(error.BadIndex, parseEntry(&h, &idx, 0));
    std.mem.writeInt(u32, idx[8..12], max_gu + 4, .little);
    try std.testing.expectError(error.BadIndex, parseEntry(&h, &idx, 0));
    std.mem.writeInt(u32, idx[8..12], min_gu + 64, .little);
    std.mem.writeInt(u32, idx[12..16], max_dn + 4, .little);
    try std.testing.expectError(error.BadIndex, parseEntry(&h, &idx, 0));

    // has_bitcos_flag with 0 bitcos entries must be refused by validateIndex.
    std.mem.writeInt(u32, idx[8..12], gu_ptq, .little);
    std.mem.writeInt(u32, idx[12..16], dn_ptq, .little);
    idx[16] = @intFromEnum(gears.Gear.ptq2_0);
    idx[17] = @intFromEnum(gears.Gear.ptq2_0);
    try std.testing.expectError(error.BadIndex, validateIndex(&h, &idx));

    // Full decodeRecord bit-exact parity: ptq1_0 vs transcoded bitcos1_0.
    const gu_ptq1_bytes = gears.Gear.ptq1_0.rowBytes(h.d_model) * 2 * h.d_ff;
    const dn_ptq1_bytes = gears.Gear.ptq1_0.rowBytes(h.d_ff) * h.d_model;
    const ptq_rec = try a.alloc(u8, gu_ptq1_bytes + dn_ptq1_bytes);
    defer a.free(ptq_rec);
    var prng = std.Random.DefaultPrng.init(0x51C0DE);
    prng.random().bytes(ptq_rec);
    // Avoid NaN fp16 scales so exact bit equality holds cleanly.
    var off_s: usize = 26;
    while (off_s < ptq_rec.len) : (off_s += 28) {
        ptq_rec[off_s + 1] &= 0x3F;
    }
    const bc_gu = try gears.encodeBitcos1_0FromPtq1(a, ptq_rec[0..gu_ptq1_bytes], 2 * h.d_ff, h.d_model);
    defer a.free(bc_gu);
    const bc_dn = try gears.encodeBitcos1_0FromPtq1(a, ptq_rec[gu_ptq1_bytes..][0..dn_ptq1_bytes], h.d_model, h.d_ff);
    defer a.free(bc_dn);
    const bc_rec = try a.alloc(u8, bc_gu.len + bc_dn.len);
    defer a.free(bc_rec);
    @memcpy(bc_rec[0..bc_gu.len], bc_gu);
    @memcpy(bc_rec[bc_gu.len..], bc_dn);

    const ent_ptq: Entry = .{
        .off = 8192,
        .gate_up_bytes = @intCast(gu_ptq1_bytes),
        .down_bytes = @intCast(dn_ptq1_bytes),
        .gate_up_gear = .ptq1_0,
        .down_gear = .ptq1_0,
    };
    const ent_bc: Entry = .{
        .off = 8192,
        .gate_up_bytes = @intCast(bc_gu.len),
        .down_bytes = @intCast(bc_dn.len),
        .gate_up_gear = .bitcos1_0,
        .down_gear = .bitcos1_0,
    };
    const gu_a = try a.alloc(f32, 2 * @as(usize, h.d_ff) * h.d_model);
    defer a.free(gu_a);
    const dn_a = try a.alloc(f32, @as(usize, h.d_model) * h.d_ff);
    defer a.free(dn_a);
    const gu_b = try a.alloc(f32, 2 * @as(usize, h.d_ff) * h.d_model);
    defer a.free(gu_b);
    const dn_b = try a.alloc(f32, @as(usize, h.d_model) * h.d_ff);
    defer a.free(dn_b);
    try std.testing.expect(validateRecord(&h, ent_bc, bc_rec));
    decodeRecord(&h, ent_ptq, ptq_rec, gu_a, dn_a);
    decodeRecord(&h, ent_bc, bc_rec, gu_b, dn_b);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(gu_a), std.mem.sliceAsBytes(gu_b));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(dn_a), std.mem.sliceAsBytes(dn_b));
    // Corrupting BITCOS header word must fail validateRecord.
    bc_rec[0] ^= 1;
    try std.testing.expect(!validateRecord(&h, ent_bc, bc_rec));
}

test "sidecar flag, ranks, bounds, and non-empty sidecar check" {
    // Champion dimensions sanity: rg=64, rd=16 -> 45,248 bytes
    try std.testing.expectEqual(@as(?u64, 45248), sidecarBytes(2048, 512, 64, 16));
    try std.testing.expectEqual(@as(?u64, 0), sidecarBytes(2048, 512, 0, 0));
    try std.testing.expectEqual(@as(?u64, null), sidecarBytes(2048, 512, 48, 16));
    try std.testing.expectEqual(@as(?u64, null), sidecarBytes(2048, 512, 64, 12));

    var b: [header_bytes]u8 = undefined;
    synthHeader(&b, 1 << 22);
    const gu: u32 = @intCast(gears.Gear.ptq1_0.rowBytes(512) * 2 * 256);
    const dn: u32 = @intCast(gears.Gear.ptq1_0.rowBytes(256) * 512);
    const base_rec: u32 = gu + dn;

    var idx: [8 * index_entry_bytes]u8 = @splat(0);
    for (0..8) |i| {
        const at = i * index_entry_bytes;
        std.mem.writeInt(u64, idx[at..][0..8], 8192 + @as(u64, i) * 262144, .little);
        std.mem.writeInt(u32, idx[at + 8 ..][0..4], gu, .little);
        std.mem.writeInt(u32, idx[at + 12 ..][0..4], dn, .little);
        idx[at + 16] = @intFromEnum(gears.Gear.ptq1_0);
        idx[at + 17] = @intFromEnum(gears.Gear.ptq1_0);
    }

    // Without HAS_SIDECARS, non-zero rank/off bytes 18..24 must be refused
    const plain = try parseHeader(&b, 1 << 22);
    idx[18] = 64;
    idx[19] = 16;
    std.mem.writeInt(u32, idx[20..24], base_rec, .little);
    try std.testing.expectError(error.BadIndex, parseEntry(&plain, &idx, 0));

    // With HAS_SIDECARS set, valid ranks parse and recordBytes covers planes + sidecar
    std.mem.writeInt(u32, b[220..224], has_sidecars_flag, .little);
    const h = try parseHeader(&b, 1 << 22);
    try std.testing.expect(h.hasSidecars());
    const e0 = try parseEntry(&h, &idx, 0);
    try std.testing.expect(e0.hasSidecar());
    try std.testing.expectEqual(@as(u8, 64), e0.gu_rank);
    try std.testing.expectEqual(@as(u8, 16), e0.dn_rank);
    try std.testing.expectEqual(base_rec, e0.sidecar_off);
    try std.testing.expectEqual(@as(u32, @intCast(sidecarBytes(512, 256, 64, 16).?)), e0.sidecar_bytes);
    try std.testing.expectEqual(@as(usize, base_rec) + e0.sidecar_bytes, e0.recordBytes());

    // validateIndex succeeds when >= 1 entry has a sidecar
    const sum = try validateIndex(&h, &idx);
    try std.testing.expectEqual(@as(usize, 8), sum.kept);
    try std.testing.expectEqual(@as(usize, 1), sum.with_sidecar);

    // Every invalid rank is refused
    for ([_]u8{ 1, 16, 48, 96, 255 }) |bad_gu| {
        idx[18] = bad_gu;
        try std.testing.expectError(error.BadIndex, parseEntry(&h, &idx, 0));
    }
    idx[18] = 64;
    for ([_]u8{ 1, 4, 12, 24, 64, 255 }) |bad_dn| {
        idx[19] = bad_dn;
        try std.testing.expectError(error.BadIndex, parseEntry(&h, &idx, 0));
    }
    idx[19] = 16;

    // Unaligned sidecar_off or overlapping planes refused
    std.mem.writeInt(u32, idx[20..24], base_rec + 2, .little);
    try std.testing.expectError(error.BadIndex, parseEntry(&h, &idx, 0));
    std.mem.writeInt(u32, idx[20..24], base_rec - 4, .little);
    try std.testing.expectError(error.BadIndex, parseEntry(&h, &idx, 0));

    // Zero ranks with non-zero sidecar_off refused
    idx[18] = 0;
    idx[19] = 0;
    std.mem.writeInt(u32, idx[20..24], base_rec, .little);
    try std.testing.expectError(error.BadIndex, parseEntry(&h, &idx, 0));

    // HAS_SIDECARS set with 0 sidecar entries must be refused by validateIndex
    std.mem.writeInt(u32, idx[20..24], 0, .little);
    try std.testing.expectError(error.BadIndex, validateIndex(&h, &idx));
}

test "optional validate real pack header and index (TS_PACK_REAL)" {
    const path_c = std.c.getenv("TS_PACK_REAL") orelse return error.SkipZigTest;
    const fd = std.c.open(path_c, .{ .ACCMODE = .RDONLY });
    try std.testing.expect(fd >= 0);
    defer _ = std.c.close(fd);
    const fsz = std.c.lseek(fd, 0, std.c.SEEK.END);
    try std.testing.expect(fsz > header_bytes);
    var hb: [header_bytes]u8 = undefined;
    try std.testing.expectEqual(@as(isize, header_bytes), std.c.pread(fd, &hb, header_bytes, 0));
    const h = try parseHeader(&hb, @intCast(fsz));
    const a = std.testing.allocator;
    const idx = try a.alloc(u8, @intCast(h.index_bytes));
    defer a.free(idx);
    var got: usize = 0;
    while (got < idx.len) {
        const n = std.c.pread(fd, idx[got..].ptr, idx.len - got, @intCast(h.index_off + got));
        try std.testing.expect(n > 0);
        got += @intCast(n);
    }
    const sum = try validateIndex(&h, idx);
    std.debug.print("ts_pack real: layers={d} kept={d}/{d} with_sidecar={d} flags={d}\n", .{
        h.n_layers, sum.kept, sum.total, sum.with_sidecar, h.flags,
    });
}

test "wrapping offsets and sizes are refused" {
    const big: u64 = std.math.maxInt(u64);
    var b: [header_bytes]u8 = undefined;
    // index range that wraps past 2^64
    synthHeader(&b, 1 << 20);
    std.mem.writeInt(u64, b[32..40], big - 15, .little);
    try std.testing.expectError(error.BadHeader, parseHeader(&b, 1 << 20));
    // entries * 24 that wraps: 2^32-1 layers and experts
    synthHeader(&b, 1 << 20);
    std.mem.writeInt(u32, b[12..16], 0xffff_ffff, .little);
    std.mem.writeInt(u32, b[16..20], 0xffff_ffff, .little);
    const wrapped = (@as(u64, 0xffff_ffff) * 0xffff_ffff) *% index_entry_bytes;
    std.mem.writeInt(u64, b[40..48], wrapped, .little);
    std.mem.writeInt(u64, b[32..40], 8192 -% wrapped, .little);
    try std.testing.expectError(error.BadHeader, parseHeader(&b, 1 << 20));
    // sign range that wraps
    synthHeader(&b, 1 << 20);
    std.mem.writeInt(u32, b[164..168], 768, .little);
    std.mem.writeInt(u64, b[172..180], big - 511, .little);
    try std.testing.expectError(error.BadHeader, parseHeader(&b, 1 << 20));
    // a sign dimension with offset 0, and an offset with dimension 0
    synthHeader(&b, 1 << 20);
    std.mem.writeInt(u32, b[168..172], 512, .little);
    try std.testing.expectError(error.BadHeader, parseHeader(&b, 1 << 20));
    synthHeader(&b, 1 << 20);
    std.mem.writeInt(u64, b[180..188], 4096 + 8 * index_entry_bytes, .little);
    try std.testing.expectError(error.BadHeader, parseHeader(&b, 1 << 20));
    // a record whose end wraps
    synthHeader(&b, 1 << 22);
    const h = try parseHeader(&b, 1 << 22);
    var idx: [8 * index_entry_bytes]u8 = @splat(0);
    const gu: u32 = @intCast(gears.Gear.tq1_0.rowBytes(512) * 2 * 256);
    const dn: u32 = @intCast(gears.Gear.tq1_0.rowBytes(256) * 512);
    const rec: u64 = @as(u64, gu) + dn;
    std.mem.writeInt(u64, idx[0..8], (0 -% rec) & ~@as(u64, 4095), .little);
    std.mem.writeInt(u32, idx[8..12], gu, .little);
    std.mem.writeInt(u32, idx[12..16], dn, .little);
    try std.testing.expectError(error.BadIndex, parseEntry(&h, &idx, 0));
    // gate_up size whose product overflows u64 (lm16, dims near 2^32)
    var h2 = h;
    h2.d_model = 4294967040;
    h2.d_ff = 4294967040;
    idx[16] = @intFromEnum(gears.Gear.lm16);
    try std.testing.expectError(error.BadIndex, parseEntry(&h2, &idx, 0));
}

// The pack ts_pack.py --self-test writes (TS_PACK_SYNTH=<dir>): every record must decode to exactly the floats
// the Python decoder wrote to expected.f32 from the GGUF.
test "synthetic pack decodes like the GGUF" {
    const dir = std.c.getenv("TS_PACK_SYNTH") orelse return error.SkipZigTest;
    const a = std.testing.allocator;
    var pbuf: [4096]u8 = undefined;
    const pack_path = try std.fmt.bufPrintSentinel(&pbuf, "{s}/experts_ts.bin", .{std.mem.span(dir)}, 0);
    const data = try gears.readWholeFile(a, pack_path.ptr);
    defer a.free(data);
    var ebuf: [4096]u8 = undefined;
    const exp_path = try std.fmt.bufPrintSentinel(&ebuf, "{s}/expected.f32", .{std.mem.span(dir)}, 0);
    const want = try gears.readWholeFile(a, exp_path.ptr);
    defer a.free(want);

    const h = try parseHeader(data, data.len);
    const index = data[h.index_off..][0..h.index_bytes];
    const gu = try a.alloc(f32, 2 * @as(usize, h.d_ff) * h.d_model);
    defer a.free(gu);
    const dn = try a.alloc(f32, @as(usize, h.d_model) * h.d_ff);
    defer a.free(dn);
    var off: usize = 0;
    var seen: [5]usize = @splat(0);
    for (0..@as(usize, h.n_layers) * h.n_experts) |i| {
        const e = try parseEntry(&h, index, i);
        seen[@intFromEnum(e.gate_up_gear)] += 1;
        seen[@intFromEnum(e.down_gear)] += 1;
        decodeRecord(&h, e, data[e.off..][0..e.recordBytes()], gu, dn);
        for ([2][]f32{ gu, dn }) |part| {
            try std.testing.expectEqualSlices(u8, want[off..][0 .. part.len * 4], std.mem.sliceAsBytes(part));
            off += part.len * 4;
        }
    }
    try std.testing.expectEqual(want.len, off);
    for (seen) |n| try std.testing.expect(n > 0); // every gear was exercised
    if (h.rot_in_off != 0) for (data[h.rot_in_off..][0..h.rot_in_dim]) |s| {
        try std.testing.expect(s == 1 or s == 0xFF);
    };
    std.debug.print("ts_pack: {d} experts decode identically to the GGUF\n", .{@as(usize, h.n_layers) * h.n_experts});
}
