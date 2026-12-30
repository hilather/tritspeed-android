//! Pure-logic scheduler and memory/pool-capacity invariants for layer-major (depth-first)
//! super-chunk prefill (`TF_VK_PREFILL_LAYER_MAJOR=T`, default off).
//!
//! Design:
//!   - Finish layer L across a super-chunk of up to T tokens (e.g. 2048 or 4096) before starting L+1.
//!   - Attention/GDN (Phase A) and MoE (Phase C) still tile internally in sub-chunks of S = ck.max_tok
//!     (default 512) tokens, reusing the existing ChunkPrefill scratch buffers and exact tile groupings.
//!   - Phase B pins each distinct expert in layer L's union at most once per layer per super-chunk,
//!     overlapping sub-chunk sc+1's newly needed flash reads with sub-chunk sc's GPU routed MoE work.
//!   - Because every sub-chunk runs identical Phase A (same pos0, bank0, GDN/QSA/PLE order) and
//!     identical Phase C (same per-512-token expert grouping and BM<=4 tiles), outputs are 100%
//!     bit-identical to chunk = 512 across both GPU and NPU paths and both 1-plane and 2-plane packs.
const std = @import("std");

pub const MAX_LAYER_MAJOR_TOKENS: u32 = 16384;
pub const DEFAULT_BOOL_TOKENS: u32 = 2048;

/// Parse `TF_VK_PREFILL_LAYER_MAJOR`.
/// - null / "" / "0" / "off" / "false" -> 0 (disabled, default)
/// - "1" / "true" -> 2048
/// - integer N >= 2 -> min(N, MAX_LAYER_MAJOR_TOKENS)
/// - invalid text -> 0
pub fn parseEnvLimit(raw: ?[]const u8) u32 {
    const s_raw = raw orelse return 0;
    const s = std.mem.trim(u8, s_raw, " \t\r\n");
    if (s.len == 0) return 0;
    if (std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false") or std.mem.eql(u8, s, "0")) {
        return 0;
    }
    if (std.ascii.eqlIgnoreCase(s, "true") or std.mem.eql(u8, s, "1")) {
        return DEFAULT_BOOL_TOKENS;
    }
    const v = std.fmt.parseInt(u32, s, 10) catch return 0;
    if (v == 0) return 0;
    return @min(v, MAX_LAYER_MAJOR_TOKENS);
}

/// Resolve the active super-chunk token capacity given requested T, sub-chunk size S, unit size (1 or 2),
/// and context window MAX_CTX. Returns 0 when layer-major super-chunking is inactive (T <= S).
pub fn resolveSuperChunkTokens(lm_req: u32, sub_tok: u32, unit_tok: u32, max_ctx: u32) u32 {
    if (lm_req == 0 or sub_tok == 0 or unit_tok == 0 or max_ctx == 0) return 0;
    const capped = @min(lm_req, max_ctx);
    const aligned = (capped / unit_tok) * unit_tok;
    if (aligned <= sub_tok) return 0;
    return aligned;
}

/// True when `TF_VK_PREFILL_LAYER_MAJOR=lm_req` will actually activate a super-chunk strictly larger
/// than `default_sub` (typically 512) under `max_ctx`, so `open()` should implicitly enable the
/// `default_sub`-token `ChunkPrefill` (and HMX reserve when requested) if `TF_VK_PREFILL_CHUNK` is unset.
pub fn needsImplicitSubChunk(lm_req: u32, default_sub: u32, max_ctx: u32) bool {
    return resolveSuperChunkTokens(lm_req, default_sub, 2, max_ctx) > 0;
}

/// Number of internal sub-chunks of size `sub_max` needed to cover `total_tok` tokens.
pub fn subChunkCount(total_tok: usize, sub_max: usize) usize {
    if (total_tok == 0 or sub_max == 0) return 0;
    return (total_tok + sub_max - 1) / sub_max;
}

/// Metadata for one internal sub-chunk within a layer-major super-chunk.
pub const SubChunk = struct {
    tok0: usize,
    n_tok: usize,
    u0: usize,
    n_units: usize,
    pos0: u32,
    bank0: u32,
    gdn_pending: bool,
};

/// Compute exact token/unit bounds, starting position, GDN/PLE bank parity, and pending-undo flag
/// for sub-chunk `sc` inside a super-chunk starting at `(pos0, bank0, saved_pending)`.
pub fn subChunkAt(
    total_tok: usize,
    sub_max: usize,
    unit_tok: usize,
    sc: usize,
    pos0: u32,
    bank0: u32,
    saved_pending: bool,
) SubChunk {
    const tok0 = sc * sub_max;
    const n_tok = @min(sub_max, total_tok - tok0);
    const unit0 = tok0 / unit_tok;
    const n_units = n_tok / unit_tok;
    return .{
        .tok0 = tok0,
        .n_tok = n_tok,
        .u0 = unit0,
        .n_units = n_units,
        .pos0 = pos0 + @as(u32, @intCast(tok0)),
        .bank0 = bank0 ^ @as(u32, @intCast(unit0 & 1)),
        .gdn_pending = (sc == 0 and saved_pending),
    };
}

/// Filter `sub_order` down to experts not yet pinned for this layer, marking newly accepted experts
/// in `pinned_eid`. Guarantees every distinct expert is passed to `demandChunk` at most once per
/// layer per super-chunk and keeps `total_pin <= 256`.
pub fn filterUnpinnedExperts(
    sub_order: []const u32,
    pinned_eid: *[256]bool,
    out_new: *[256]u32,
) usize {
    var n_new: usize = 0;
    for (sub_order) |eid| {
        if (eid < 256 and !pinned_eid[eid]) {
            pinned_eid[eid] = true;
            out_new[n_new] = eid;
            n_new += 1;
        }
    }
    return n_new;
}

/// Check whether all distinct experts needed by a layer fit simultaneously in the unpinned slots
/// of the ExpertCache's main and auxiliary pools.
pub fn canPinLayerUnion(need_main: usize, need_aux: usize, avail_main: usize, avail_aux: usize) bool {
    return need_main <= avail_main and need_aux <= avail_aux;
}

/// Exact byte breakdown for the super-chunk staging buffers (allocated via dedicated Vulkan buffers
/// so they never trigger 256 MiB slab rounding).
pub const MemoryEstimate = struct {
    h_bytes: usize,
    mixed_bytes: usize,
    picks_bytes: usize,
    wts_bytes: usize,
    inj_bytes: usize,
    total_bytes: usize,
};

pub fn estimateBytes(
    lm_tok: usize,
    unit_tok: usize,
    w_dim: usize,
    d_dim: usize,
    sz_picks: usize,
    sz_inj: usize,
) MemoryEstimate {
    const lm_units = lm_tok / unit_tok;
    const h_b = lm_tok * w_dim * 2;
    const m_b = lm_tok * d_dim * 2;
    const p_b = lm_units * sz_picks;
    const w_b = lm_units * sz_picks;
    const i_b = lm_units * sz_inj;
    return .{
        .h_bytes = h_b,
        .mixed_bytes = m_b,
        .picks_bytes = p_b,
        .wts_bytes = w_b,
        .inj_bytes = i_b,
        .total_bytes = h_b + m_b + p_b + w_b + i_b,
    };
}

test "parseEnvLimit handles default off, booleans, integers, and caps" {
    try std.testing.expectEqual(@as(u32, 0), parseEnvLimit(null));
    try std.testing.expectEqual(@as(u32, 0), parseEnvLimit(""));
    try std.testing.expectEqual(@as(u32, 0), parseEnvLimit("0"));
    try std.testing.expectEqual(@as(u32, 0), parseEnvLimit("off"));
    try std.testing.expectEqual(@as(u32, 0), parseEnvLimit("OFF"));
    try std.testing.expectEqual(@as(u32, 0), parseEnvLimit("false"));
    try std.testing.expectEqual(@as(u32, 0), parseEnvLimit("bogus"));
    try std.testing.expectEqual(@as(u32, 2048), parseEnvLimit("1"));
    try std.testing.expectEqual(@as(u32, 2048), parseEnvLimit("true"));
    try std.testing.expectEqual(@as(u32, 2048), parseEnvLimit("2048"));
    try std.testing.expectEqual(@as(u32, 4096), parseEnvLimit(" 4096\n"));
    try std.testing.expectEqual(@as(u32, MAX_LAYER_MAJOR_TOKENS), parseEnvLimit("99999"));
}

test "resolveSuperChunkTokens aligns to unit_tok and disables when <= sub_tok" {
    try std.testing.expectEqual(@as(u32, 0), resolveSuperChunkTokens(0, 512, 2, 8192));
    try std.testing.expectEqual(@as(u32, 0), resolveSuperChunkTokens(512, 512, 2, 8192));
    try std.testing.expectEqual(@as(u32, 2048), resolveSuperChunkTokens(2048, 512, 2, 8192));
    try std.testing.expectEqual(@as(u32, 4096), resolveSuperChunkTokens(4096, 512, 2, 8192));
    try std.testing.expectEqual(@as(u32, 2048), resolveSuperChunkTokens(4096, 512, 2, 2048));
    try std.testing.expectEqual(@as(u32, 2046), resolveSuperChunkTokens(2047, 512, 2, 8192));
    try std.testing.expectEqual(@as(u32, 2047), resolveSuperChunkTokens(2047, 512, 1, 8192));

    try std.testing.expect(!needsImplicitSubChunk(0, 512, 8192));
    try std.testing.expect(!needsImplicitSubChunk(256, 512, 8192));
    try std.testing.expect(!needsImplicitSubChunk(512, 512, 8192));
    try std.testing.expect(!needsImplicitSubChunk(513, 512, 8192));
    try std.testing.expect(!needsImplicitSubChunk(2048, 512, 512));
    try std.testing.expect(needsImplicitSubChunk(514, 512, 8192));
    try std.testing.expect(needsImplicitSubChunk(2048, 512, 8192));
    try std.testing.expect(needsImplicitSubChunk(4096, 512, 8192));
}

test "subChunkAt preserves exact pos, bank parity, and gdn_pending across tails" {
    // 1026 tokens with sub_max=512, unit_tok=2 -> 3 sub-chunks: 512 (256 u), 512 (256 u), 2 (1 u)
    try std.testing.expectEqual(@as(usize, 3), subChunkCount(1026, 512));
    const s0 = subChunkAt(1026, 512, 2, 0, 10, 1, true);
    try std.testing.expectEqual(@as(usize, 0), s0.tok0);
    try std.testing.expectEqual(@as(usize, 512), s0.n_tok);
    try std.testing.expectEqual(@as(u32, 10), s0.pos0);
    try std.testing.expectEqual(@as(u32, 1), s0.bank0);
    try std.testing.expect(s0.gdn_pending);

    const s1 = subChunkAt(1026, 512, 2, 1, 10, 1, true);
    try std.testing.expectEqual(@as(usize, 512), s1.tok0);
    try std.testing.expectEqual(@as(usize, 512), s1.n_tok);
    try std.testing.expectEqual(@as(u32, 522), s1.pos0);
    try std.testing.expectEqual(@as(u32, 1), s1.bank0); // 256 is even -> bank unchanged
    try std.testing.expect(!s1.gdn_pending);

    const s2 = subChunkAt(1026, 512, 2, 2, 10, 1, true);
    try std.testing.expectEqual(@as(usize, 1024), s2.tok0);
    try std.testing.expectEqual(@as(usize, 2), s2.n_tok);
    try std.testing.expectEqual(@as(usize, 1), s2.n_units);
    try std.testing.expectEqual(@as(u32, 1034), s2.pos0);
    try std.testing.expectEqual(@as(u32, 1), s2.bank0);
    try std.testing.expect(!s2.gdn_pending);

    // Odd-unit sub-chunk stride (e.g. sub_max=6 -> 3 units): bank flips every sub-chunk
    const o0 = subChunkAt(12, 6, 2, 0, 0, 0, false);
    const o1 = subChunkAt(12, 6, 2, 1, 0, 0, false);
    try std.testing.expectEqual(@as(u32, 0), o0.bank0);
    try std.testing.expectEqual(@as(u32, 1), o1.bank0);
}

test "filterUnpinnedExperts loads each expert at most once across sub-chunks" {
    var pinned: [256]bool = @splat(false);
    var out_new: [256]u32 = undefined;

    const sc0 = [_]u32{ 3, 7, 12, 7 };
    const n0 = filterUnpinnedExperts(&sc0, &pinned, &out_new);
    try std.testing.expectEqual(@as(usize, 3), n0);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 3, 7, 12 }, out_new[0..n0]);

    const sc1 = [_]u32{ 7, 12, 42, 99 };
    const n1 = filterUnpinnedExperts(&sc1, &pinned, &out_new);
    try std.testing.expectEqual(@as(usize, 2), n1);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 42, 99 }, out_new[0..n1]);

    const sc2 = [_]u32{ 3, 42, 99 };
    const n2 = filterUnpinnedExperts(&sc2, &pinned, &out_new);
    try std.testing.expectEqual(@as(usize, 0), n2);
}

test "estimateBytes matches Qwen4 64 MiB residual + 16 MiB mixed + 3 MiB meta at T=4096" {
    const e2k = estimateBytes(2048, 2, 8192, 2048, 512, 512);
    try std.testing.expectEqual(@as(usize, 32 * 1024 * 1024), e2k.h_bytes);
    try std.testing.expectEqual(@as(usize, 8 * 1024 * 1024), e2k.mixed_bytes);
    try std.testing.expectEqual(@as(usize, 43_515_904), e2k.total_bytes); // 41.5 MiB

    const e4k = estimateBytes(4096, 2, 8192, 2048, 512, 512);
    try std.testing.expectEqual(@as(usize, 64 * 1024 * 1024), e4k.h_bytes);
    try std.testing.expectEqual(@as(usize, 16 * 1024 * 1024), e4k.mixed_bytes);
    try std.testing.expectEqual(@as(usize, 87_031_808), e4k.total_bytes); // 83.0 MiB
}

test "canPinLayerUnion respects both main and aux pool capacities" {
    try std.testing.expect(canPinLayerUnion(200, 56, 2400, 588));
    try std.testing.expect(!canPinLayerUnion(200, 80, 2400, 64));
    try std.testing.expect(!canPinLayerUnion(200, 0, 180, 0));
}
