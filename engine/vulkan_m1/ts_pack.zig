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
    /// Bit 2 (has_bitcos_flag): one-plane experts use variable-length BITCOS (`Gear.bitcos1_0`) matrices.
    flags: u32 = 0,
    /// Present experts when `flags` has has_absent_flag; 0 otherwise.
    kept_entries: u32 = 0,

    pub fn hasSidecars(h: *const Header) bool {
        return (h.flags & has_sidecars_flag) != 0;
    }

    pub fn hasBitcos(h: *const Header) bool {
        return (h.flags & has_bitcos_flag) != 0;
    }
};

/// Header flag: the pack holds absent (dropped) experts.
pub const has_absent_flag: u32 = 1;
/// Header flag: index bytes 18..24 carry (gu_rank: u8, dn_rank: u8, sidecar_off: u32) for packed sidecars.
pub const has_sidecars_flag: u32 = 2;
/// Header flag: one-plane experts use variable-length BITCOS (`Gear.bitcos1_0`) records.
pub const has_bitcos_flag: u32 = 4;
pub const known_flags: u32 = has_absent_flag | has_sidecars_flag | has_bitcos_flag;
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
    };
    if (h.flags & ~known_flags != 0) return error.BadHeader;
    if ((h.flags & has_absent_flag == 0) != (h.kept_entries == 0)) return error.BadHeader;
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
    if ((gu_g == .bitcos1_0 or dn_g == .bitcos1_0) and (h.flags & has_bitcos_flag == 0)) return error.BadIndex;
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
    } else {
        const want_gu = std.math.mul(u64, @as(u64, gu_g.rowBytes(h.d_model)), 2 * @as(u64, h.d_ff)) catch return error.BadIndex;
        if (e.gate_up_bytes != want_gu) return error.BadIndex;
    }
    if (dn_g == .bitcos1_0) {
        if (e.down_bytes % 4 != 0) return error.BadIndex;
        const min_dn = gears.minBitcosBytes(h.d_model, h.d_ff) orelse return error.BadIndex;
        const max_dn = gears.maxBitcosBytes(h.d_model, h.d_ff) orelse return error.BadIndex;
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
    for (0..total) |i| {
        const e = try parseEntry(h, index, i);
        if (!e.absent) {
            kept += 1;
            if (e.hasSidecar()) with_sidecar += 1;
            if (e.gate_up_gear == .bitcos1_0 or e.down_gear == .bitcos1_0) with_bitcos += 1;
        }
    }
    if ((h.flags & has_absent_flag) != 0 and kept != h.kept_entries) return error.BadIndex;
    if ((h.flags & has_sidecars_flag) != 0 and with_sidecar == 0) return error.BadIndex;
    if ((h.flags & has_bitcos_flag) != 0 and with_bitcos == 0) return error.BadIndex;
    return .{ .total = total, .kept = kept, .with_sidecar = with_sidecar, .with_bitcos = with_bitcos };
}

/// Validate one expert's raw record bytes (including full BITCOS matrix integrity when applicable).
/// Safe to call in ReleaseFast builds before `decodeRecord`.
pub fn validateRecord(h: *const Header, e: Entry, rec: []const u8) bool {
    if (e.absent) return true;
    if (rec.len < e.recordBytes()) return false;
    if (e.gate_up_gear == .bitcos1_0) {
        if (!gears.validateBitcos1_0Matrix(rec[0..e.gate_up_bytes], 2 * @as(usize, h.d_ff), h.d_model)) return false;
    }
    if (e.down_gear == .bitcos1_0) {
        if (!gears.validateBitcos1_0Matrix(rec[e.gate_up_bytes..][0..e.down_bytes], h.d_model, h.d_ff)) return false;
    }
    return true;
}

/// Decode one expert's record: gate_up into `gate_up` (2*d_ff rows of d_model), down into `down` (d_model rows of
/// d_ff), row-major, as the GGUF stores them.
pub fn decodeRecord(h: *const Header, e: Entry, rec: []const u8, gate_up: []f32, down: []f32) void {
    std.debug.assert(rec.len >= e.recordBytes());
    std.debug.assert(gate_up.len == 2 * @as(usize, h.d_ff) * h.d_model and down.len == @as(usize, h.d_model) * h.d_ff);
    if (e.gate_up_gear == .bitcos1_0) {
        gears.decodeBitcos1_0Matrix(rec[0..e.gate_up_bytes], 2 * @as(usize, h.d_ff), h.d_model, gate_up);
    } else {
        gears.decodeRow(e.gate_up_gear, rec[0..e.gate_up_bytes], &h.codebooks, gate_up);
    }
    if (e.down_gear == .bitcos1_0) {
        gears.decodeBitcos1_0Matrix(rec[e.gate_up_bytes..][0..e.down_bytes], h.d_model, h.d_ff, down);
    } else {
        gears.decodeRow(e.down_gear, rec[e.gate_up_bytes..][0..e.down_bytes], &h.codebooks, down);
    }
}

/// Unpack a BITCOS one-plane expert record (plus optional packed sidecar) into the plain `ptq1_0`
/// VRAM record layout: `[ptq1 gate_up][ptq1 down][optional sidecar at ptq_gu + ptq_dn]`.
/// Returns `false` if the entry is not a BITCOS one-plane record or fails bounds/header checks.
pub fn unpackBitcosRecordToPtq1(h: *const Header, e: Entry, rec_disk: []const u8, dst_vram: []u8) bool {
    if (e.absent or e.gate_up_gear != .bitcos1_0 or e.down_gear != .bitcos1_0) return false;
    if (rec_disk.len < e.recordBytes()) return false;
    const ptq_gu: usize = gears.Gear.ptq1_0.rowBytes(h.d_model) * (2 * @as(usize, h.d_ff));
    const ptq_dn: usize = gears.Gear.ptq1_0.rowBytes(h.d_ff) * @as(usize, h.d_model);
    const ptq_sc_off: usize = ptq_gu + ptq_dn;
    const need_dst: usize = ptq_sc_off + (if (e.hasSidecar()) @as(usize, e.sidecar_bytes) else 0);
    if (dst_vram.len < need_dst) return false;
    if (!gears.decodeBitcos1_0ToPtq1_0(rec_disk[0..e.gate_up_bytes], 2 * @as(usize, h.d_ff), h.d_model, dst_vram[0..ptq_gu])) {
        return false;
    }
    if (!gears.decodeBitcos1_0ToPtq1_0(rec_disk[e.gate_up_bytes..][0..e.down_bytes], h.d_model, h.d_ff, dst_vram[ptq_gu..][0..ptq_dn])) {
        return false;
    }
    if (e.hasSidecar()) {
        @memcpy(dst_vram[ptq_sc_off..][0..e.sidecar_bytes], rec_disk[e.sidecar_off..][0..e.sidecar_bytes]);
    }
    return true;
}

inline fn pipeNowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn pipePreadAll(fd: std.c.fd_t, dst: []u8, off: u64) bool {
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

/// Lock-free pipelined multi-core I/O + parallel row-stripe SIMD BITCOS->`ptq1_0` unpacker.
///
/// Designed for `TF_VK_BITCOS_UNPACK=2` inside `ExpertCache` and directly unit-tested under
/// `zig test -lc engine/vulkan_m1/ts_pack.zig`:
/// - For small batches (`M <= 2`, decode demand & prefetch): splits each BITCOS record into up to
///   4 parallel 4 KB-aligned `O_DIRECT` chunks (matching `std`'s QD=4/QD=8) and fans out decoding
///   into 6 parallel SIMD row stripes (`4` for `gate_up` + `2` for `down` + sidecar) directly into
///   the mapped GPU VRAM slot via 4 KB aligned write-combining bursts.
/// - For large batches (`M >= 5`, prefill `demandChunk`): issues single contiguous `O_DIRECT` reads
///   with I/O-priority scheduling (`io_cap`) so UFS stays saturated while idle cores decode already-read
///   records concurrently; tail experts (`i >= M - 2`) fan out to 6 stripes to hide batch-tail latency.
/// - Acquire-release ordering (`rem_io` -> `dec_jobs.ready` -> `rem_dec` -> `sinfo/sc_info` ->
///   `slot_pending` -> `done_experts`) guarantees zero races between slot decode and GPU submission.
pub const BitcosPipe = struct {
    pub const MAX_EXPERTS: usize = 64;
    pub const MAX_IO_JOBS: usize = 64;
    pub const MAX_DEC_JOBS: usize = 256;
    pub const MAX_BUFS: usize = 24;

    pub const ExpertTask = struct {
        file_off: u64 = 0,
        disk_aligned: usize = 0,
        gu_bytes: u32 = 0,
        dn_bytes: u32 = 0,
        sc_off: u32 = 0,
        sc_bytes: u32 = 0,
        d_model: u32 = 0,
        d_ff: u32 = 0,
        ptq_gu_bytes: usize = 0,
        ptq_dn_bytes: usize = 0,
        dst_ptr: ?[*]u8 = null,
        slot_idx: usize = 0,
        is_bitcos: bool = true,
        is_stage: bool = false,
        sinfo_val: u32 = 0,
        sc_off_words: u32 = 0,
        sc_ranks: u32 = 0,
        n_io_chunks: u8 = 1,
        n_gu_stripes: u8 = 4,
        n_dn_stripes: u8 = 2,
        buf_idx: i16 = -1,
        io_failed: std.atomic.Value(u8) = std.atomic.Value(u8).init(0),
        rem_io: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        rem_dec: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    };

    pub const IoJob = struct {
        exp_idx: u16 = 0,
        chunk_idx: u8 = 0,
        n_chunks: u8 = 1,
    };

    pub const DecJob = struct {
        exp_idx: u16 = 0,
        is_down: u8 = 0,
        copy_sc: u8 = 0,
        row_begin: u32 = 0,
        row_end: u32 = 0,
        ready: std.atomic.Value(u8) = std.atomic.Value(u8).init(0),
    };

    pub const RunCtx = struct {
        dir_fd: std.c.fd_t,
        buf_fd: std.c.fd_t,
        pipe_bufs: []const []align(4096) u8,
        pack_scratch_tid: []align(4096) u8,
        sinfo_out: ?[]u32 = null,
        sc_info_out: ?[]u32 = null,
        has_sidecars: bool = false,
        slot_pending: []std.atomic.Value(u32) = &.{},
        diag_on: bool = false,
    };

    pub const DiagDelta = struct {
        io_ns: u64 = 0,
        decode_ns: u64 = 0,
        stage_ns: u64 = 0,
    };

    experts: [MAX_EXPERTS]ExpertTask = @splat(.{}),
    io_jobs: [MAX_IO_JOBS]IoJob = @splat(.{}),
    dec_jobs: [MAX_DEC_JOBS]DecJob = @splat(.{}),
    n_experts: usize = 0,
    n_io_jobs: usize = 0,
    dynamic_bufs: bool = false,
    io_cap: u32 = 8,
    free_bufs: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    io_next: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    io_inflight: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    dec_reserve: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    dec_published: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    dec_head: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    done_experts: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    io_err: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

    pub fn reset(self: *BitcosPipe) void {
        self.n_experts = 0;
        self.n_io_jobs = 0;
        self.dynamic_bufs = false;
    }

    pub fn addExpert(self: *BitcosPipe, task: ExpertTask) void {
        std.debug.assert(self.n_experts < MAX_EXPERTS);
        self.experts[self.n_experts] = task;
        self.n_experts += 1;
    }

    /// Finalize chunking, striping, buffer assignment, and atomic counters before publishing a generation.
    pub fn prepare(self: *BitcosPipe, n_bufs: usize, total_workers: usize) void {
        const m = self.n_experts;
        var n_bc: usize = 0;
        for (self.experts[0..m]) |*e| {
            if (e.is_bitcos) n_bc += 1;
        }
        const capped_bufs: usize = @min(n_bufs, MAX_BUFS);
        self.dynamic_bufs = (n_bc > capped_bufs);
        const init_mask: u32 = if (capped_bufs == 0)
            0
        else if (capped_bufs >= 32)
            0xFFFF_FFFF
        else
            (@as(u32, 1) << @intCast(capped_bufs)) - 1;
        self.free_bufs.store(init_mask, .monotonic);
        self.n_io_jobs = 0;

        var bc_cursor: usize = 0;
        var total_dec_slots: usize = 0;
        for (self.experts[0..m], 0..) |*e, ei| {
            const tot_pages: usize = @max(@as(usize, 1), e.disk_aligned >> 12);
            e.io_failed.store(0, .monotonic);
            if (e.is_bitcos) {
                var n_io: u8 = 1;
                if (self.dynamic_bufs) {
                    e.buf_idx = -1;
                    n_io = 1;
                } else {
                    e.buf_idx = @intCast(bc_cursor);
                    bc_cursor += 1;
                    const want_io: usize = if (m <= 2) 4 else if (m <= 4) 2 else 1;
                    n_io = @intCast(@max(@as(usize, 1), @min(want_io, tot_pages)));
                }
                const is_tail_or_small = (m <= 2) or (ei + 2 >= m);
                const want_gu: usize = if (is_tail_or_small) 4 else 2;
                const want_dn: usize = if (is_tail_or_small) 2 else 1;
                const gu_rows: usize = 2 * @as(usize, e.d_ff);
                const dn_rows: usize = @as(usize, e.d_model);
                const n_gu: u8 = @intCast(@max(@as(usize, 1), @min(want_gu, gu_rows)));
                const n_dn: u8 = @intCast(@max(@as(usize, 1), @min(want_dn, dn_rows)));
                e.n_io_chunks = n_io;
                e.n_gu_stripes = n_gu;
                e.n_dn_stripes = n_dn;
                e.rem_io.store(n_io, .monotonic);
                e.rem_dec.store(@as(u32, n_gu) + @as(u32, n_dn), .monotonic);
                total_dec_slots += @as(usize, n_gu) + @as(usize, n_dn);
            } else {
                const want_io: usize = if (m == 1) 4 else if (m <= 4) 2 else 1;
                const n_io: u8 = @intCast(@max(@as(usize, 1), @min(want_io, tot_pages)));
                e.buf_idx = -1;
                e.n_io_chunks = n_io;
                e.n_gu_stripes = 0;
                e.n_dn_stripes = 0;
                e.rem_io.store(n_io, .monotonic);
                e.rem_dec.store(0, .monotonic);
            }
            for (0..e.n_io_chunks) |ci| {
                std.debug.assert(self.n_io_jobs < MAX_IO_JOBS);
                self.io_jobs[self.n_io_jobs] = .{
                    .exp_idx = @intCast(ei),
                    .chunk_idx = @intCast(ci),
                    .n_chunks = e.n_io_chunks,
                };
                self.n_io_jobs += 1;
            }
        }
        std.debug.assert(total_dec_slots <= MAX_DEC_JOBS);
        for (0..total_dec_slots) |di| {
            self.dec_jobs[di].ready.store(0, .monotonic);
        }
        self.io_next.store(0, .monotonic);
        self.io_inflight.store(0, .monotonic);
        self.dec_reserve.store(0, .monotonic);
        self.dec_published.store(0, .monotonic);
        self.dec_head.store(0, .monotonic);
        self.done_experts.store(0, .monotonic);
        self.io_err.store(0, .monotonic);
        self.io_cap = if (total_workers >= 4 and m >= 4)
            @intCast(total_workers - 2)
        else
            @intCast(@max(@as(usize, 1), total_workers));
    }

    pub inline fn isDone(self: *const BitcosPipe) bool {
        return self.done_experts.load(.acquire) >= self.n_experts;
    }

    fn tryPopBuf(self: *BitcosPipe) ?u16 {
        while (true) {
            const m = self.free_bufs.load(.acquire);
            if (m == 0) return null;
            const bit: u5 = @intCast(@ctz(m));
            const next = m & ~(@as(u32, 1) << bit);
            if (self.free_bufs.cmpxchgWeak(m, next, .acq_rel, .acquire) == null) {
                return @intCast(bit);
            }
        }
    }

    fn releaseBuf(self: *BitcosPipe, b: i16) void {
        if (b < 0) return;
        const bit: u5 = @intCast(b);
        _ = self.free_bufs.fetchOr(@as(u32, 1) << bit, .release);
    }

    fn tryClaimIo(self: *BitcosPipe) ?usize {
        while (true) {
            const idx = self.io_next.load(.acquire);
            if (idx >= self.n_io_jobs) return null;
            if (self.io_next.cmpxchgWeak(idx, idx + 1, .acq_rel, .acquire) == null) {
                return idx;
            }
        }
    }

    fn tryClaimDec(self: *BitcosPipe) ?usize {
        while (true) {
            const idx = self.dec_head.load(.acquire);
            const res = self.dec_reserve.load(.acquire);
            if (idx >= res) return null;
            if (self.dec_jobs[idx].ready.load(.acquire) == 0) return null;
            if (self.dec_head.cmpxchgWeak(idx, idx + 1, .acq_rel, .acquire) == null) {
                return idx;
            }
        }
    }

    fn spawnDecodeJobs(self: *BitcosPipe, exp_idx: u16) void {
        const exp = &self.experts[exp_idx];
        const n_gu: usize = exp.n_gu_stripes;
        const n_dn: usize = exp.n_dn_stripes;
        const total_s: u32 = @intCast(n_gu + n_dn);
        const base: usize = self.dec_reserve.fetchAdd(total_s, .acq_rel);
        const gu_rows: usize = 2 * @as(usize, exp.d_ff);
        const dn_rows: usize = @as(usize, exp.d_model);
        for (0..n_gu) |s| {
            const dj = &self.dec_jobs[base + s];
            dj.exp_idx = exp_idx;
            dj.is_down = 0;
            dj.copy_sc = 0;
            dj.row_begin = @intCast((gu_rows * s) / n_gu);
            dj.row_end = @intCast((gu_rows * (s + 1)) / n_gu);
            dj.ready.store(1, .release);
        }
        for (0..n_dn) |s| {
            const dj = &self.dec_jobs[base + n_gu + s];
            dj.exp_idx = exp_idx;
            dj.is_down = 1;
            dj.copy_sc = if (s + 1 == n_dn and exp.sc_bytes > 0) 1 else 0;
            dj.row_begin = @intCast((dn_rows * s) / n_dn);
            dj.row_end = @intCast((dn_rows * (s + 1)) / n_dn);
            dj.ready.store(1, .release);
        }
        _ = self.dec_published.fetchAdd(total_s, .release);
    }

    fn finishExpert(self: *BitcosPipe, ctx: RunCtx, exp: *const ExpertTask) void {
        if (!exp.is_stage and exp.io_failed.load(.acquire) == 0) {
            if (ctx.sinfo_out) |si| si[exp.slot_idx] = exp.sinfo_val;
            if (ctx.has_sidecars) {
                if (ctx.sc_info_out) |sci| {
                    sci[exp.slot_idx * 2 + 0] = exp.sc_off_words;
                    sci[exp.slot_idx * 2 + 1] = exp.sc_ranks;
                }
            }
        }
        if (!exp.is_stage and exp.slot_idx < ctx.slot_pending.len) {
            _ = ctx.slot_pending[exp.slot_idx].fetchSub(1, .acq_rel);
        }
        if (self.dynamic_bufs and exp.is_bitcos and exp.buf_idx >= 0) {
            self.releaseBuf(exp.buf_idx);
        }
        _ = self.done_experts.fetchAdd(1, .release);
    }

    fn runOneIo(self: *BitcosPipe, ctx: RunCtx, io_idx: usize, dyn_buf: i16, delta: *DiagDelta) void {
        const ij = self.io_jobs[io_idx];
        const exp = &self.experts[ij.exp_idx];
        if (!exp.is_bitcos and dyn_buf >= 0) {
            self.releaseBuf(dyn_buf);
        } else if (exp.is_bitcos and self.dynamic_bufs) {
            exp.buf_idx = dyn_buf;
        }
        const tot_pages: usize = exp.disk_aligned >> 12;
        const p0: usize = (tot_pages * ij.chunk_idx) / ij.n_chunks;
        const p1: usize = (tot_pages * (ij.chunk_idx + 1)) / ij.n_chunks;
        const part_off: usize = p0 << 12;
        const part_len: usize = (p1 - p0) << 12;

        _ = self.io_inflight.fetchAdd(1, .acq_rel);
        var ok = true;
        if (part_len > 0) {
            if (exp.is_bitcos) {
                const dst_read = ctx.pipe_bufs[@intCast(exp.buf_idx)][part_off..][0..part_len];
                const t0: u64 = if (ctx.diag_on) pipeNowNs() else 0;
                ok = pipePreadAll(ctx.dir_fd, dst_read, exp.file_off + part_off);
                if (!ok and ctx.dir_fd != ctx.buf_fd) {
                    ok = pipePreadAll(ctx.buf_fd, dst_read, exp.file_off + part_off);
                }
                if (ctx.diag_on) delta.io_ns += pipeNowNs() - t0;
            } else {
                const pbuf = ctx.pack_scratch_tid[0..part_len];
                const t0: u64 = if (ctx.diag_on) pipeNowNs() else 0;
                ok = pipePreadAll(ctx.dir_fd, pbuf, exp.file_off + part_off);
                if (!ok and ctx.dir_fd != ctx.buf_fd) {
                    ok = pipePreadAll(ctx.buf_fd, pbuf, exp.file_off + part_off);
                }
                const t1: u64 = if (ctx.diag_on) pipeNowNs() else 0;
                if (ctx.diag_on) delta.io_ns += t1 - t0;
                if (ok) {
                    @memcpy(exp.dst_ptr.?[part_off..][0..part_len], pbuf);
                    if (ctx.diag_on) delta.stage_ns += pipeNowNs() - t1;
                }
            }
        }
        _ = self.io_inflight.fetchSub(1, .acq_rel);

        if (!ok) {
            exp.io_failed.store(1, .release);
            self.io_err.store(1, .release);
        }
        if (exp.rem_io.fetchSub(1, .acq_rel) == 1) {
            if (exp.is_bitcos and exp.io_failed.load(.acquire) == 0) {
                self.spawnDecodeJobs(ij.exp_idx);
            } else {
                self.finishExpert(ctx, exp);
            }
        }
    }

    fn runOneDec(self: *BitcosPipe, ctx: RunCtx, dec_idx: usize, delta: *DiagDelta) void {
        const dj = self.dec_jobs[dec_idx];
        const exp = &self.experts[dj.exp_idx];
        const pbuf = ctx.pipe_bufs[@intCast(exp.buf_idx)];
        const dst_base = exp.dst_ptr.?;
        var stage_local: u64 = 0;
        const stage_ptr: ?*u64 = if (ctx.diag_on) &stage_local else null;
        const t0: u64 = if (ctx.diag_on) pipeNowNs() else 0;
        var ok = true;
        if (dj.is_down == 0) {
            const row_b = gears.Gear.ptq1_0.rowBytes(exp.d_model);
            const dst_slice = dst_base[@as(usize, dj.row_begin) * row_b .. @as(usize, dj.row_end) * row_b];
            ok = gears.decodeBitcos1_0ToPtq1_0RowsSimd(
                pbuf[0..exp.gu_bytes],
                2 * @as(usize, exp.d_ff),
                exp.d_model,
                dj.row_begin,
                dj.row_end,
                dst_slice,
                stage_ptr,
            );
        } else {
            const row_b = gears.Gear.ptq1_0.rowBytes(exp.d_ff);
            const dst_slice = dst_base[exp.ptq_gu_bytes + @as(usize, dj.row_begin) * row_b .. exp.ptq_gu_bytes + @as(usize, dj.row_end) * row_b];
            ok = gears.decodeBitcos1_0ToPtq1_0RowsSimd(
                pbuf[exp.gu_bytes..][0..exp.dn_bytes],
                exp.d_model,
                exp.d_ff,
                dj.row_begin,
                dj.row_end,
                dst_slice,
                stage_ptr,
            );
            if (ok and dj.copy_sc != 0 and exp.sc_bytes > 0) {
                const ts0: u64 = if (ctx.diag_on) pipeNowNs() else 0;
                @memcpy(
                    dst_base[exp.ptq_gu_bytes + exp.ptq_dn_bytes ..][0..exp.sc_bytes],
                    pbuf[exp.sc_off..][0..exp.sc_bytes],
                );
                if (ctx.diag_on) stage_local += pipeNowNs() - ts0;
            }
        }
        if (ctx.diag_on) {
            const elapsed = pipeNowNs() - t0;
            delta.stage_ns += stage_local;
            delta.decode_ns += elapsed -| stage_local;
        }
        if (!ok) {
            exp.io_failed.store(1, .release);
            self.io_err.store(1, .release);
        }
        if (exp.rem_dec.fetchSub(1, .acq_rel) == 1) {
            self.finishExpert(ctx, exp);
        }
    }

    fn tryDoOneIo(self: *BitcosPipe, ctx: RunCtx, delta: *DiagDelta) bool {
        var dyn_buf: i16 = -1;
        if (self.dynamic_bufs) {
            const b = self.tryPopBuf() orelse return false;
            dyn_buf = @intCast(b);
        }
        const io_idx = self.tryClaimIo() orelse {
            if (dyn_buf >= 0) self.releaseBuf(dyn_buf);
            return false;
        };
        self.runOneIo(ctx, io_idx, dyn_buf, delta);
        return true;
    }

    /// Worker loop: runs until all `n_experts` in the current batch complete.
    /// Prioritizes keeping up to `io_cap` UFS reads in flight while draining ready SIMD decode stripes.
    pub fn runWorker(self: *BitcosPipe, ctx: RunCtx) DiagDelta {
        var delta: DiagDelta = .{};
        while (self.done_experts.load(.acquire) < self.n_experts) {
            const has_io = self.io_next.load(.acquire) < self.n_io_jobs;
            const has_dec = self.dec_head.load(.acquire) < self.dec_published.load(.acquire);
            const want_io = has_io and (!has_dec or self.io_inflight.load(.acquire) < self.io_cap);

            if (want_io) {
                if (self.tryDoOneIo(ctx, &delta)) continue;
            }
            if (has_dec) {
                if (self.tryClaimDec()) |dec_idx| {
                    self.runOneDec(ctx, dec_idx, &delta);
                    continue;
                }
            }
            if (has_io) {
                if (self.tryDoOneIo(ctx, &delta)) continue;
            }
            std.atomic.spinLoopHint();
        }
        return delta;
    }
};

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
    std.mem.writeInt(u32, b[220..224], 8, .little); // unknown flag bit
    try std.testing.expectError(error.BadHeader, parseHeader(&b, 1 << 22));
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

    // unpackBitcosRecordToPtq1 must reproduce the exact ptq1_0 record + sidecar bytes with 0 differing bits!
    const sc_b: usize = @intCast(sidecarBytes(h.d_model, h.d_ff, 64, 16).?);
    const sc_payload = try a.alloc(u8, sc_b);
    defer a.free(sc_payload);
    prng.random().bytes(sc_payload);
    const bc_sc_rec = try a.alloc(u8, bc_gu.len + bc_dn.len + sc_b);
    defer a.free(bc_sc_rec);
    @memcpy(bc_sc_rec[0..bc_gu.len], bc_gu);
    @memcpy(bc_sc_rec[bc_gu.len..][0..bc_dn.len], bc_dn);
    @memcpy(bc_sc_rec[bc_gu.len + bc_dn.len ..][0..sc_b], sc_payload);
    const ent_bc_sc: Entry = .{
        .off = 8192,
        .gate_up_bytes = @intCast(bc_gu.len),
        .down_bytes = @intCast(bc_dn.len),
        .gate_up_gear = .bitcos1_0,
        .down_gear = .bitcos1_0,
        .gu_rank = 64,
        .dn_rank = 16,
        .sidecar_off = @intCast(bc_gu.len + bc_dn.len),
        .sidecar_bytes = @intCast(sc_b),
    };
    const unpacked_vram = try a.alloc(u8, gu_ptq1_bytes + dn_ptq1_bytes + sc_b);
    defer a.free(unpacked_vram);
    try std.testing.expect(unpackBitcosRecordToPtq1(&h, ent_bc_sc, bc_sc_rec, unpacked_vram));
    // Verify 0-bit-diff against original canonical ptq1_0 weights and verbatim sidecar at ptq_gu + ptq_dn:
    // (Note: random ptq_rec bytes can use non-canonical base-3 representations that map to the same trits,
    // so check decoded floats are 0-bit identical AND a canonical re-pack is byte-for-byte identical!)
    decodeRecord(&h, ent_ptq, unpacked_vram[0 .. gu_ptq1_bytes + dn_ptq1_bytes], gu_b, dn_b);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(gu_a), std.mem.sliceAsBytes(gu_b));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(dn_a), std.mem.sliceAsBytes(dn_b));
    try std.testing.expectEqualSlices(u8, sc_payload, unpacked_vram[gu_ptq1_bytes + dn_ptq1_bytes ..][0..sc_b]);
    // Re-encoding unpacked_vram (canonical ptq1_0) -> BITCOS -> unpack must be 100% byte-identical!
    const bc_gu2 = try gears.encodeBitcos1_0FromPtq1(a, unpacked_vram[0..gu_ptq1_bytes], 2 * h.d_ff, h.d_model);
    defer a.free(bc_gu2);
    const bc_dn2 = try gears.encodeBitcos1_0FromPtq1(a, unpacked_vram[gu_ptq1_bytes..][0..dn_ptq1_bytes], h.d_model, h.d_ff);
    defer a.free(bc_dn2);
    try std.testing.expectEqualSlices(u8, bc_gu, bc_gu2);
    try std.testing.expectEqualSlices(u8, bc_dn, bc_dn2);
    const unpacked_vram2 = try a.alloc(u8, unpacked_vram.len);
    defer a.free(unpacked_vram2);
    try std.testing.expect(unpackBitcosRecordToPtq1(&h, ent_bc_sc, bc_sc_rec, unpacked_vram2));
    try std.testing.expectEqualSlices(u8, unpacked_vram, unpacked_vram2);

    // Corrupting BITCOS header word must fail validateRecord and unpackBitcosRecordToPtq1.
    bc_rec[0] ^= 1;
    try std.testing.expect(!validateRecord(&h, ent_bc, bc_rec));
    try std.testing.expect(!unpackBitcosRecordToPtq1(&h, ent_bc, bc_rec, unpacked_vram));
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

test "BitcosPipe multi-threaded 0-bit equality across M=1,2,4,20 (dynamic buffer recycling + mixed 2p)" {
    const a = std.testing.allocator;
    const d_model: u32 = 512;
    const d_ff: u32 = 256;
    const ptq_gu_b: usize = gears.Gear.ptq1_0.rowBytes(d_model) * (2 * @as(usize, d_ff));
    const ptq_dn_b: usize = gears.Gear.ptq1_0.rowBytes(d_ff) * @as(usize, d_model);
    const sc_b: usize = @intCast(sidecarBytes(d_model, d_ff, 64, 16).?);
    const vram_rec_al: usize = ((ptq_gu_b + ptq_dn_b + sc_b) + 4095) & ~@as(usize, 4095);
    const two_gu_b: usize = gears.Gear.ptq2_0.rowBytes(d_model) * (2 * @as(usize, d_ff));
    const two_dn_b: usize = gears.Gear.ptq2_0.rowBytes(d_ff) * @as(usize, d_model);
    const two_rec_al: usize = (two_gu_b + two_dn_b + 4095) & ~@as(usize, 4095);
    const slot_stride: usize = @max(vram_rec_al, two_rec_al);

    const n_total: usize = 20;
    const want_slots = try a.alloc(u8, n_total * slot_stride);
    defer a.free(want_slots);
    @memset(want_slots, 0);

    var prng = std.Random.DefaultPrng.init(0xB17C05_3333);
    const rnd = prng.random();

    // Build a temp file holding 18 BITCOS+sidecar records and 2 two-plane records at 4 KB-aligned offsets.
    const tmp_path: [*:0]const u8 = "/tmp/tf-bitcos-pipe-test.bin";
    const wfd = std.c.open(tmp_path, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
    try std.testing.expect(wfd >= 0);
    defer {
        _ = std.c.close(wfd);
        _ = std.c.unlink(tmp_path);
    }

    var tasks: [n_total]BitcosPipe.ExpertTask = @splat(.{});
    var file_cur: u64 = 0;
    var max_bc_disk: usize = 0;
    const gu_tmp = try a.alloc(u8, ptq_gu_b);
    defer a.free(gu_tmp);
    const dn_tmp = try a.alloc(u8, ptq_dn_b);
    defer a.free(dn_tmp);

    for (0..n_total) |i| {
        const is_two = (i == 3 or i == 15);
        if (is_two) {
            const raw = want_slots[i * slot_stride ..][0..two_rec_al];
            rnd.bytes(raw[0 .. two_gu_b + two_dn_b]);
            var off_w: usize = 0;
            while (off_w < two_rec_al) {
                const nw = std.c.pwrite(wfd, raw.ptr + off_w, two_rec_al - off_w, @intCast(file_cur + off_w));
                try std.testing.expect(nw > 0);
                off_w += @intCast(nw);
            }
            tasks[i] = .{
                .file_off = file_cur,
                .disk_aligned = two_rec_al,
                .gu_bytes = @intCast(two_gu_b),
                .dn_bytes = @intCast(two_dn_b),
                .d_model = d_model,
                .d_ff = d_ff,
                .ptq_gu_bytes = ptq_gu_b,
                .ptq_dn_bytes = ptq_dn_b,
                .slot_idx = i,
                .is_bitcos = false,
                .sinfo_val = @intCast(0x4000_0000 | (i * 100)),
                .sc_off_words = 0,
                .sc_ranks = 0,
            };
            file_cur += two_rec_al;
        } else {
            // Generate canonical ptq1_0 via encode -> decode round-trip so want_slots has canonical bytes.
            rnd.bytes(gu_tmp);
            rnd.bytes(dn_tmp);
            const bc_gu = try gears.encodeBitcos1_0FromPtq1(a, gu_tmp, 2 * @as(usize, d_ff), d_model);
            defer a.free(bc_gu);
            const bc_dn = try gears.encodeBitcos1_0FromPtq1(a, dn_tmp, d_model, d_ff);
            defer a.free(bc_dn);
            const dst_want = want_slots[i * slot_stride ..][0..vram_rec_al];
            try std.testing.expect(gears.decodeBitcos1_0ToPtq1_0(bc_gu, 2 * @as(usize, d_ff), d_model, dst_want[0..ptq_gu_b]));
            try std.testing.expect(gears.decodeBitcos1_0ToPtq1_0(bc_dn, d_model, d_ff, dst_want[ptq_gu_b..][0..ptq_dn_b]));
            rnd.bytes(dst_want[ptq_gu_b + ptq_dn_b ..][0..sc_b]);

            const rec_b = bc_gu.len + bc_dn.len + sc_b;
            const rec_al = (rec_b + 4095) & ~@as(usize, 4095);
            max_bc_disk = @max(max_bc_disk, rec_al);
            const disk_buf = try a.alloc(u8, rec_al);
            defer a.free(disk_buf);
            @memset(disk_buf, 0);
            @memcpy(disk_buf[0..bc_gu.len], bc_gu);
            @memcpy(disk_buf[bc_gu.len..][0..bc_dn.len], bc_dn);
            @memcpy(disk_buf[bc_gu.len + bc_dn.len ..][0..sc_b], dst_want[ptq_gu_b + ptq_dn_b ..][0..sc_b]);
            var off_w: usize = 0;
            while (off_w < rec_al) {
                const nw = std.c.pwrite(wfd, disk_buf.ptr + off_w, rec_al - off_w, @intCast(file_cur + off_w));
                try std.testing.expect(nw > 0);
                off_w += @intCast(nw);
            }
            tasks[i] = .{
                .file_off = file_cur,
                .disk_aligned = rec_al,
                .gu_bytes = @intCast(bc_gu.len),
                .dn_bytes = @intCast(bc_dn.len),
                .sc_off = @intCast(bc_gu.len + bc_dn.len),
                .sc_bytes = @intCast(sc_b),
                .d_model = d_model,
                .d_ff = d_ff,
                .ptq_gu_bytes = ptq_gu_b,
                .ptq_dn_bytes = ptq_dn_b,
                .slot_idx = i,
                .is_bitcos = true,
                .sinfo_val = @intCast(i * 100 + 7),
                .sc_off_words = @intCast((ptq_gu_b + ptq_dn_b) >> 2),
                .sc_ranks = 64 | (16 << 16),
            };
            file_cur += rec_al;
        }
    }

    // Use only 6 pipe_bufs across 8 threads -> forces dynamic buffer recycling on M=20!
    const n_threads: usize = 8;
    const n_bufs: usize = 10; // > n_threads to guarantee deadlock freedom!
    var pipe_bufs: [n_bufs][]align(4096) u8 = undefined;
    for (&pipe_bufs) |*b| b.* = try a.alignedAlloc(u8, .fromByteUnits(4096), max_bc_disk);
    defer for (pipe_bufs) |b| a.free(b);
    var pack_scratch: [n_threads][]align(4096) u8 = undefined;
    for (&pack_scratch) |*s| s.* = try a.alignedAlloc(u8, .fromByteUnits(4096), slot_stride);
    defer for (pack_scratch) |s| a.free(s);

    const got_slots = try a.alloc(u8, n_total * slot_stride);
    defer a.free(got_slots);
    var sinfo: [n_total]u32 = @splat(0);
    var sc_info: [n_total * 2]u32 = @splat(0);
    var slot_pending: [n_total]std.atomic.Value(u32) = undefined;
    for (&slot_pending) |*p| p.* = std.atomic.Value(u32).init(0);

    var pipe: BitcosPipe = .{};
    for ([_]usize{ 1, 2, 4, n_total }) |batch_m| {
        @memset(got_slots, 0xCC);
        @memset(&sinfo, 0);
        @memset(&sc_info, 0);
        pipe.reset();
        for (0..batch_m) |i| {
            var t = tasks[i];
            t.dst_ptr = got_slots.ptr + i * slot_stride;
            slot_pending[i].store(1, .release);
            pipe.addExpert(t);
        }
        pipe.prepare(n_bufs, n_threads);

        const WorkerArgs = struct {
            pipe: *BitcosPipe,
            ctx: BitcosPipe.RunCtx,
            delta: BitcosPipe.DiagDelta = .{},
            fn run(self: *@This()) void {
                self.delta = self.pipe.runWorker(self.ctx);
            }
        };
        var wargs: [n_threads]WorkerArgs = undefined;
        var threads: [n_threads - 1]std.Thread = undefined;
        for (0..n_threads) |ti| {
            wargs[ti] = .{
                .pipe = &pipe,
                .ctx = .{
                    .dir_fd = wfd,
                    .buf_fd = wfd,
                    .pipe_bufs = &pipe_bufs,
                    .pack_scratch_tid = pack_scratch[ti],
                    .sinfo_out = &sinfo,
                    .sc_info_out = &sc_info,
                    .has_sidecars = true,
                    .slot_pending = &slot_pending,
                    .diag_on = true,
                },
            };
        }
        for (1..n_threads) |ti| {
            threads[ti - 1] = try std.Thread.spawn(.{}, WorkerArgs.run, .{&wargs[ti]});
        }
        wargs[0].run();
        for (&threads) |*th| th.join();

        try std.testing.expectEqual(@as(u32, 0), pipe.io_err.load(.acquire));
        try std.testing.expect(pipe.isDone());
        var sum_io: u64 = 0;
        var sum_dec: u64 = 0;
        var sum_st: u64 = 0;
        for (wargs) |wa| {
            sum_io += wa.delta.io_ns;
            sum_dec += wa.delta.decode_ns;
            sum_st += wa.delta.stage_ns;
        }
        try std.testing.expect(sum_io > 0 and sum_dec > 0 and sum_st > 0);
        for (0..batch_m) |i| {
            try std.testing.expectEqual(@as(u32, 0), slot_pending[i].load(.acquire));
            try std.testing.expectEqual(tasks[i].sinfo_val, sinfo[i]);
            try std.testing.expectEqual(tasks[i].sc_off_words, sc_info[i * 2 + 0]);
            try std.testing.expectEqual(tasks[i].sc_ranks, sc_info[i * 2 + 1]);
            const cmp_len: usize = if (tasks[i].is_bitcos) ptq_gu_b + ptq_dn_b + sc_b else two_gu_b + two_dn_b;
            try std.testing.expectEqualSlices(
                u8,
                want_slots[i * slot_stride ..][0..cmp_len],
                got_slots[i * slot_stride ..][0..cmp_len],
            );
        }
    }
}

test "BitcosPipe async ordering and slot-load vs GPU-reader race freedom" {
    const a = std.testing.allocator;
    const d_model: u32 = 256;
    const d_ff: u32 = 256;
    const ptq_gu_b: usize = gears.Gear.ptq1_0.rowBytes(d_model) * (2 * @as(usize, d_ff));
    const ptq_dn_b: usize = gears.Gear.ptq1_0.rowBytes(d_ff) * @as(usize, d_model);
    const sc_b: usize = @intCast(sidecarBytes(d_model, d_ff, 32, 8).?);
    const rec_vram: usize = ptq_gu_b + ptq_dn_b + sc_b;
    const slot_stride: usize = (rec_vram + 4095) & ~@as(usize, 4095);

    const n_keys: usize = 8;
    const n_slots: usize = 4; // Force continuous eviction + reuse across async prefetch generations!
    const want_keys = try a.alloc(u8, n_keys * slot_stride);
    defer a.free(want_keys);
    @memset(want_keys, 0);

    var prng = std.Random.DefaultPrng.init(0xACED_CAFE);
    const rnd = prng.random();

    const tmp_path: [*:0]const u8 = "/tmp/tf-bitcos-race-test.bin";
    const wfd = std.c.open(tmp_path, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
    try std.testing.expect(wfd >= 0);
    defer {
        _ = std.c.close(wfd);
        _ = std.c.unlink(tmp_path);
    }

    var key_tasks: [n_keys]BitcosPipe.ExpertTask = @splat(.{});
    var file_cur: u64 = 0;
    var max_disk: usize = 0;
    const gu_tmp = try a.alloc(u8, ptq_gu_b);
    defer a.free(gu_tmp);
    const dn_tmp = try a.alloc(u8, ptq_dn_b);
    defer a.free(dn_tmp);

    for (0..n_keys) |k| {
        rnd.bytes(gu_tmp);
        rnd.bytes(dn_tmp);
        const bc_gu = try gears.encodeBitcos1_0FromPtq1(a, gu_tmp, 2 * @as(usize, d_ff), d_model);
        defer a.free(bc_gu);
        const bc_dn = try gears.encodeBitcos1_0FromPtq1(a, dn_tmp, d_model, d_ff);
        defer a.free(bc_dn);
        const wk = want_keys[k * slot_stride ..][0..slot_stride];
        try std.testing.expect(gears.decodeBitcos1_0ToPtq1_0Simd(bc_gu, 2 * @as(usize, d_ff), d_model, wk[0..ptq_gu_b]));
        try std.testing.expect(gears.decodeBitcos1_0ToPtq1_0Simd(bc_dn, d_model, d_ff, wk[ptq_gu_b..][0..ptq_dn_b]));
        rnd.bytes(wk[ptq_gu_b + ptq_dn_b ..][0..sc_b]);

        const rec_b = bc_gu.len + bc_dn.len + sc_b;
        const rec_al = (rec_b + 4095) & ~@as(usize, 4095);
        max_disk = @max(max_disk, rec_al);
        const dbuf = try a.alloc(u8, rec_al);
        defer a.free(dbuf);
        @memset(dbuf, 0);
        @memcpy(dbuf[0..bc_gu.len], bc_gu);
        @memcpy(dbuf[bc_gu.len..][0..bc_dn.len], bc_dn);
        @memcpy(dbuf[bc_gu.len + bc_dn.len ..][0..sc_b], wk[ptq_gu_b + ptq_dn_b ..][0..sc_b]);
        var off_w: usize = 0;
        while (off_w < rec_al) {
            const nw = std.c.pwrite(wfd, dbuf.ptr + off_w, rec_al - off_w, @intCast(file_cur + off_w));
            try std.testing.expect(nw > 0);
            off_w += @intCast(nw);
        }
        key_tasks[k] = .{
            .file_off = file_cur,
            .disk_aligned = rec_al,
            .gu_bytes = @intCast(bc_gu.len),
            .dn_bytes = @intCast(bc_dn.len),
            .sc_off = @intCast(bc_gu.len + bc_dn.len),
            .sc_bytes = @intCast(sc_b),
            .d_model = d_model,
            .d_ff = d_ff,
            .ptq_gu_bytes = ptq_gu_b,
            .ptq_dn_bytes = ptq_dn_b,
            .is_bitcos = true,
            .sc_off_words = @intCast((ptq_gu_b + ptq_dn_b) >> 2),
            .sc_ranks = 32 | (8 << 16),
        };
        file_cur += rec_al;
    }

    // Persistent worker pool using the exact `pipe_gate` enter / close-and-drain protocol as ExpertCache,
    // plus a concurrent simulated GPU reader verifying zero torn reads and zero pending-slot visibility!
    const n_bg: usize = 4;
    const n_bufs: usize = 8;
    var pipe_bufs: [n_bufs][]align(4096) u8 = undefined;
    for (&pipe_bufs) |*b| b.* = try a.alignedAlloc(u8, .fromByteUnits(4096), max_disk);
    defer for (pipe_bufs) |b| a.free(b);
    var scratch: [n_bg + 1][]align(4096) u8 = undefined;
    for (&scratch) |*s| s.* = try a.alignedAlloc(u8, .fromByteUnits(4096), slot_stride);
    defer for (scratch) |s| a.free(s);

    const vram_slots = try a.alloc(u8, n_slots * slot_stride);
    defer a.free(vram_slots);
    @memset(vram_slots, 0);
    var sinfo: [n_slots]u32 = @splat(0);
    var sc_info: [n_slots * 2]u32 = @splat(0);
    var slot_pending: [n_slots]std.atomic.Value(u32) = undefined;
    for (&slot_pending) |*p| p.* = std.atomic.Value(u32).init(0);

    // Simulated GPU submit/reader synchronization:
    // - While a victim slot is being prefetched/decoded, its key is unpublished (`slot_key == -1`)
    //   and the GPU is ONLY submitted slots that are published and NOT targeted by any active load.
    const Shared = struct {
        pipe: BitcosPipe = .{},
        pipe_gate: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
        gen: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        gpu_cmd_seq: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        gpu_done_seq: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        gpu_read_slot: usize = 0,
        gpu_expect_key: usize = 0,
        gpu_mismatches: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        fd: std.c.fd_t,
        pipe_bufs: []const []align(4096) u8,
        scratch: []const []align(4096) u8,
        vram_slots: []u8,
        want_keys: []const u8,
        slot_stride: usize,
        rec_vram: usize,
        sinfo: []u32,
        sc_info: []u32,
        slot_pending: []std.atomic.Value(u32),

        fn enterGate(self: *@This(), g: u32) bool {
            while (true) {
                const v = self.pipe_gate.load(.acquire);
                if (@as(u32, @intCast(v >> 32)) != g or (v & 1) == 0) return false;
                if (self.pipe_gate.cmpxchgWeak(v, v + 2, .acq_rel, .acquire) == null) return true;
            }
        }
        fn leaveGate(self: *@This()) void {
            _ = self.pipe_gate.fetchSub(2, .acq_rel);
        }
        fn closeAndDrainGate(self: *@This()) void {
            _ = self.pipe_gate.fetchAnd(~@as(u64, 1), .acq_rel);
            while (((self.pipe_gate.load(.acquire) >> 1) & 0x7FFF_FFFF) != 0) {
                std.atomic.spinLoopHint();
            }
        }
        fn bgWorker(self: *@This(), tid: usize) void {
            var last_g: u32 = 0;
            while (!self.stop.load(.acquire)) {
                const g = self.gen.load(.acquire);
                if (g == last_g) {
                    std.atomic.spinLoopHint();
                    continue;
                }
                last_g = g;
                if (!self.enterGate(g)) continue;
                defer self.leaveGate();
                _ = self.pipe.runWorker(.{
                    .dir_fd = self.fd,
                    .buf_fd = self.fd,
                    .pipe_bufs = self.pipe_bufs,
                    .pack_scratch_tid = self.scratch[tid],
                    .sinfo_out = self.sinfo,
                    .sc_info_out = self.sc_info,
                    .has_sidecars = true,
                    .slot_pending = self.slot_pending,
                    .diag_on = false,
                });
            }
        }
        fn gpuReader(self: *@This()) void {
            var seen_seq: u32 = 0;
            while (!self.stop.load(.acquire)) {
                const seq = self.gpu_cmd_seq.load(.acquire);
                if (seq == seen_seq) {
                    std.atomic.spinLoopHint();
                    continue;
                }
                seen_seq = seq;
                const sl = self.gpu_read_slot;
                const k = self.gpu_expect_key;
                var bad = (self.slot_pending[sl].load(.acquire) != 0);
                if (self.sinfo[sl] != @as(u32, @intCast(k * 1000 + sl))) bad = true;
                if (!bad) {
                    const got = self.vram_slots[sl * self.slot_stride ..][0..self.rec_vram];
                    const want = self.want_keys[k * self.slot_stride ..][0..self.rec_vram];
                    if (!std.mem.eql(u8, got, want)) bad = true;
                }
                if (bad) _ = self.gpu_mismatches.fetchAdd(1, .release);
                self.gpu_done_seq.store(seq, .release);
            }
        }
    };

    var sh: Shared = .{
        .fd = wfd,
        .pipe_bufs = &pipe_bufs,
        .scratch = &scratch,
        .vram_slots = vram_slots,
        .want_keys = want_keys,
        .slot_stride = slot_stride,
        .rec_vram = rec_vram,
        .sinfo = &sinfo,
        .sc_info = &sc_info,
        .slot_pending = &slot_pending,
    };
    var bg_threads: [n_bg]std.Thread = undefined;
    for (0..n_bg) |i| {
        bg_threads[i] = try std.Thread.spawn(.{}, Shared.bgWorker, .{ &sh, i + 1 });
    }
    const gpu_th = try std.Thread.spawn(.{}, Shared.gpuReader, .{&sh});
    defer {
        sh.stop.store(true, .release);
        for (&bg_threads) |*th| th.join();
        gpu_th.join();
    }

    // Run 64 rapid overlapped async prefetch + GPU-read cycles:
    // While the GPU reads `cur_slot` (just published), background workers simultaneously overwrite
    // the disjoint `next_slot` with a new BITCOS expert! Verify 0 torn reads & 0 races.
    var slot_key: [n_slots]i32 = @splat(-1);
    var gen_cur: u32 = 0;
    var cmd_seq: u32 = 0;
    var cur_slot: usize = 0;
    var cur_key: usize = 0;

    // Seed initial slot 0 with key 0 synchronously.
    sh.pipe.reset();
    var t0 = key_tasks[0];
    t0.slot_idx = 0;
    t0.dst_ptr = vram_slots.ptr;
    t0.sinfo_val = 0;
    slot_pending[0].store(1, .release);
    sh.pipe.addExpert(t0);
    sh.pipe.prepare(n_bufs, n_bg + 1);
    gen_cur += 1;
    sh.pipe_gate.store((@as(u64, gen_cur) << 32) | 1, .release);
    sh.gen.store(gen_cur, .release);
    if (sh.enterGate(gen_cur)) {
        _ = sh.pipe.runWorker(.{
            .dir_fd = wfd,
            .buf_fd = wfd,
            .pipe_bufs = &pipe_bufs,
            .pack_scratch_tid = scratch[0],
            .sinfo_out = &sinfo,
            .sc_info_out = &sc_info,
            .has_sidecars = true,
            .slot_pending = &slot_pending,
            .diag_on = false,
        });
        sh.leaveGate();
    }
    while (!sh.pipe.isDone()) std.atomic.spinLoopHint();
    sh.closeAndDrainGate();
    slot_key[0] = 0;

    for (1..65) |step| {
        const next_slot: usize = step % n_slots;
        const next_key: usize = step % n_keys;
        // 1) Unpublish victim slot BEFORE starting async prefetch (so GPU can never see it while loading).
        slot_key[next_slot] = -1;
        @memset(vram_slots[next_slot * slot_stride ..][0..rec_vram], 0xEE); // poison before decode
        slot_pending[next_slot].store(1, .release);

        sh.pipe.reset();
        var tn = key_tasks[next_key];
        tn.slot_idx = next_slot;
        tn.dst_ptr = vram_slots.ptr + next_slot * slot_stride;
        tn.sinfo_val = @intCast(next_key * 1000 + next_slot);
        sh.pipe.addExpert(tn);
        sh.pipe.prepare(n_bufs, n_bg + 1);
        gen_cur += 1;
        sh.pipe_gate.store((@as(u64, gen_cur) << 32) | 1, .release);
        sh.gen.store(gen_cur, .release);

        // 2) Concurrently submit `cur_slot` (published & disjoint from unpublished `next_slot`!) to simulated GPU reader!
        try std.testing.expectEqual(@as(i32, @intCast(cur_key)), slot_key[cur_slot]);
        try std.testing.expectEqual(@as(i32, -1), slot_key[next_slot]);
        sh.gpu_read_slot = cur_slot;
        sh.gpu_expect_key = cur_key;
        cmd_seq += 1;
        sh.gpu_cmd_seq.store(cmd_seq, .release);

        // 3) Wait for GPU read of `cur_slot` AND finish async prefetch of `next_slot`.
        while (sh.gpu_done_seq.load(.acquire) < cmd_seq) std.atomic.spinLoopHint();
        if (sh.enterGate(gen_cur)) {
            _ = sh.pipe.runWorker(.{
                .dir_fd = wfd,
                .buf_fd = wfd,
                .pipe_bufs = &pipe_bufs,
                .pack_scratch_tid = scratch[0],
                .sinfo_out = &sinfo,
                .sc_info_out = &sc_info,
                .has_sidecars = true,
                .slot_pending = &slot_pending,
                .diag_on = false,
            });
            sh.leaveGate();
        }
        while (!sh.pipe.isDone()) std.atomic.spinLoopHint();
        sh.closeAndDrainGate();
        try std.testing.expectEqual(@as(u32, 0), sh.pipe.io_err.load(.acquire));
        try std.testing.expectEqual(@as(u32, 0), slot_pending[next_slot].load(.acquire));

        // 4) Publish `next_slot` only after closeAndDrainGate()!
        slot_key[next_slot] = @intCast(next_key);
        cur_slot = next_slot;
        cur_key = next_key;
    }

    // Final GPU read of the last published slot.
    sh.gpu_read_slot = cur_slot;
    sh.gpu_expect_key = cur_key;
    cmd_seq += 1;
    sh.gpu_cmd_seq.store(cmd_seq, .release);
    while (sh.gpu_done_seq.load(.acquire) < cmd_seq) std.atomic.spinLoopHint();
    try std.testing.expectEqual(@as(u32, 0), sh.gpu_mismatches.load(.acquire));
}
