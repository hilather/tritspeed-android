//! Pure-logic aliased layout calculator and liveness verifier for ChunkPrefill's
//! freeable Vulkan arena (TF_VK_PREFILL_ARENA=1).
//!
//! Lifetime structure per prefillChunk() call:
//!   Region 0 (Persistent across all 40 layers + MTP absorb):
//!     - b_h, b_ple, b_mtp_emb_ck (optional)
//!   Region 1 (Cross-phase handoff between Attention A1..A5 and MoE B..C):
//!     - b_snap (without redundant h_bytes: ck.b_h is updated in-place per unit)
//!     - When hmx_on && hc_mb_on: b_mlp_mixed_mb, b_mlp_inj_mb, b_picks_mb, b_wts_mb
//!   Region 2 (Disjoint phase overlay):
//!     When hmx_on:
//!       - Epoch 1 (Attention A1..A5, dead after A5 submit_wait/wait):
//!           Carry [A1..A5]: b_hmx_inj, b_hmx_attn_out
//!           Mid   [A1..A3] vs [A4..A5]: b_hmx_mixed aliases b_hmx_branch
//!           Tail  [A1/A5 HC] vs [A2/A3 GDN] vs [A2/A3 QSA]:
//!             (b_hc_normed + b_hc_low + b_rlog_mb)
//!             aliases (b_hmx_gdn_in + b_gdn_front_mb)
//!             aliases (b_hmx_qsa_in + b_qsa_q_mb)
//!       - Epoch 2 (MoE B..C, starts strictly after A5 wait):
//!           b_umap (only when !moe_mb_on) aliases b_moe_ys_mb
//!           b_moe_ys_mb + b_moe_act_mb (in-place ts_rot_mid -> eliminates b_ts_hr_mb!)
//!           + b_ts_xr_mb + b_moe_x_mb + b_moe_tiles + b_moe_tiles_alt + b_moe_pairs
//!           + b_sh_act_mb + b_sh_out_mb
//!     When !hmx_on and !can_overlap (4-batch overlap loop cannot run):
//!       - b_umap (only when !moe_mb_on) aliases b_moe_tiles
//!       - b_moe_tiles_alt aliases b_moe_tiles (never used without overlap)
//!       - b_moe_act_mb (in-place ts_rot_mid -> eliminates b_ts_hr_mb!)
//!       - b_moe_ys_mb aliases (b_moe_x_mb + b_ts_xr_mb), because b_moe_x_mb and
//!         b_ts_xr_mb are both dead before TS_DOWN_MB / MOE_DOWN_MB writes b_moe_ys_mb.
//!     When can_overlap (4-batch ping-pong overlap loop may run):
//!       - b_moe_x_mb, b_ts_xr_mb, b_moe_act_mb, b_moe_ys_mb, b_moe_tiles, and
//!         b_moe_tiles_alt are ALL strictly disjoint (batch 0's DOWN writes b_moe_ys_mb
//!         while batches 1..3 still read b_ts_xr_mb / b_moe_x_mb).

const std = @import("std");

pub const Span = struct {
    off: usize = 0,
    len: usize = 0,
};

pub const Params = struct {
    max_tok: usize,
    units: usize,
    h_bytes: usize,
    ple_bytes: usize,
    sz_mixed: usize,
    sz_picks: usize,
    sz_inj: usize,
    D: usize,
    W: usize,
    LR: usize,
    CH: usize,
    VW: usize,
    NQ: usize,
    HD: usize,
    PW_STRIDE: usize,
    QSA_PW: usize,
    MI: usize,
    TK: usize,
    rlog_stride_b: usize,
    picks_stride_b: usize,
    inj_stride_b: usize,
    align_bytes: usize = 4096,
    has_mtp: bool,
    hmx_on: bool,
    qsa_mb_on: bool,
    gdn_mb_on: bool,
    hc_mb_on: bool,
    moe_mb_on: bool,
    ts_on: bool,
    has_sh_mb: bool,
    can_overlap: bool = false,
};

pub const Layout = struct {
    align_bytes: usize = 4096,
    snap_stride: usize = 0,
    off_mixed: usize = 0,
    off_picks: usize = 0,
    off_wts: usize = 0,
    off_inj: usize = 0,

    // Persistent
    b_h: Span = .{},
    b_ple: Span = .{},
    b_mtp_emb_ck: Span = .{},

    // Handoff
    b_snap: Span = .{},
    b_mlp_mixed_mb: Span = .{},
    b_mlp_inj_mb: Span = .{},
    b_picks_mb: Span = .{},
    b_wts_mb: Span = .{},

    // Epoch 1 (HMX attention)
    b_hmx_inj: Span = .{},
    b_hmx_attn_out: Span = .{},
    b_hmx_mixed: Span = .{},
    b_hmx_branch: Span = .{},
    b_hc_normed: Span = .{},
    b_hc_low: Span = .{},
    b_rlog_mb: Span = .{},
    b_hmx_gdn_in: Span = .{},
    b_gdn_front_mb: Span = .{},
    b_hmx_qsa_in: Span = .{},
    b_qsa_q_mb: Span = .{},

    // Epoch 2 (MoE / non-MB fallback)
    b_umap: Span = .{},
    b_moe_x_mb: Span = .{},
    b_ts_xr_mb: Span = .{},
    b_moe_act_mb: Span = .{},
    b_moe_ys_mb: Span = .{},
    b_moe_tiles: Span = .{},
    b_moe_tiles_alt: Span = .{},
    b_moe_pairs: Span = .{},
    b_sh_act_mb: Span = .{},
    b_sh_out_mb: Span = .{},

    // Summary
    ys_aliases_inputs: bool = false,
    persist_end: usize = 0,
    handoff_end: usize = 0,
    epoch1_end: usize = 0,
    epoch2_end: usize = 0,
    total_bytes: usize = 0,
    naive_total_bytes: usize = 0,
};

fn alignUp(v: usize, a: usize) usize {
    const mask = a - 1;
    return (v + mask) & ~mask;
}

fn push(cur: *usize, len: usize, a: usize) Span {
    if (len == 0) return .{};
    const off = alignUp(cur.*, a);
    cur.* = alignUp(off + len, a);
    return .{ .off = off, .len = len };
}

pub fn compute(p: Params) Layout {
    const a = @max(@as(usize, 4096), p.align_bytes);
    std.debug.assert(std.math.isPowerOfTwo(a));

    var l: Layout = .{ .align_bytes = a };
    l.off_mixed = 0;
    l.off_picks = l.off_mixed + p.sz_mixed;
    l.off_wts = l.off_picks + p.sz_picks;
    l.off_inj = l.off_wts + p.sz_picks;
    l.snap_stride = alignUp(l.off_inj + p.sz_inj, 256);

    // Naive total (matching main 7ccc5196 without aliasing, with h inside b_snap and separate b_ts_hr_mb).
    const naive_snap_stride = alignUp(p.h_bytes + p.sz_mixed + 2 * p.sz_picks + p.sz_inj, 256);
    var naive: usize = p.units * p.h_bytes + p.units * naive_snap_stride + p.units * p.ple_bytes + p.units * 256;
    if (p.has_mtp) naive += p.max_tok * p.D * 2;
    if (p.hmx_on) {
        const attn_dim = @max(p.VW, p.NQ * p.HD);
        naive += p.max_tok * p.D * 2; // b_hmx_mixed
        naive += p.max_tok * p.PW_STRIDE * 2; // b_hmx_gdn_in
        naive += p.max_tok * p.QSA_PW * 2; // b_hmx_qsa_in
        naive += p.max_tok * attn_dim * 2; // b_hmx_attn_out
        naive += p.max_tok * p.D * 2; // b_hmx_branch
        naive += p.units * p.sz_inj; // b_hmx_inj
        if (p.qsa_mb_on) naive += p.max_tok * p.NQ * p.HD * 2;
        if (p.gdn_mb_on) naive += p.max_tok * p.CH * 4;
        if (p.hc_mb_on) {
            naive += p.max_tok * p.W * 2;
            naive += p.max_tok * p.LR * 2;
            naive += p.max_tok * p.D * 2;
            naive += p.max_tok * p.inj_stride_b;
            naive += p.max_tok * p.rlog_stride_b;
            naive += p.max_tok * p.picks_stride_b;
            naive += p.max_tok * p.picks_stride_b;
        }
    }
    if (p.moe_mb_on) {
        naive += p.max_tok * p.D * 2; // b_moe_x_mb
        naive += p.max_tok * p.TK * p.D * 2; // b_moe_ys_mb
        naive += p.max_tok * p.TK * 16; // b_moe_tiles
        naive += p.max_tok * p.TK * 16; // b_moe_tiles_alt
        naive += p.max_tok * p.TK * 8; // b_moe_pairs
        if (p.ts_on) {
            naive += p.max_tok * p.D * 4; // b_ts_xr_mb
            naive += p.max_tok * p.TK * p.MI * 4; // b_ts_h_mb
            naive += p.max_tok * p.TK * p.MI * 4; // b_ts_hr_mb
        } else {
            naive += p.max_tok * p.TK * p.MI * 2; // b_ma
        }
        if (p.has_sh_mb) {
            naive += p.max_tok * p.MI * 2;
            naive += p.max_tok * p.D * 2;
        }
    }
    l.naive_total_bytes = naive;

    // Region 0: Persistent across all layers and MTP absorb.
    var cur: usize = 0;
    l.b_h = push(&cur, p.units * p.h_bytes, a);
    l.b_ple = push(&cur, p.units * p.ple_bytes, a);
    if (p.has_mtp) l.b_mtp_emb_ck = push(&cur, p.max_tok * p.D * 2, a);
    l.persist_end = cur;

    // Region 1: Cross-phase handoff (Attention A5 -> MoE B/C).
    l.b_snap = push(&cur, p.units * l.snap_stride, a);
    if (p.hmx_on and p.hc_mb_on) {
        l.b_mlp_mixed_mb = push(&cur, p.max_tok * p.D * 2, a);
        l.b_mlp_inj_mb = push(&cur, p.max_tok * p.inj_stride_b, a);
        l.b_picks_mb = push(&cur, p.max_tok * p.picks_stride_b, a);
        l.b_wts_mb = push(&cur, p.max_tok * p.picks_stride_b, a);
    }
    l.handoff_end = cur;

    const base = l.handoff_end;
    if (p.hmx_on) {
        // Epoch 1: Attention A1..A5.
        var e1 = base;
        const attn_dim = @max(p.VW, p.NQ * p.HD);
        l.b_hmx_inj = push(&e1, p.units * p.sz_inj, a);
        l.b_hmx_attn_out = push(&e1, p.max_tok * attn_dim * 2, a);

        // b_hmx_mixed [A1..A3] aliases b_hmx_branch [A4..A5].
        var e1_mix = e1;
        l.b_hmx_mixed = push(&e1_mix, p.max_tok * p.D * 2, a);
        var e1_br = e1;
        l.b_hmx_branch = push(&e1_br, p.max_tok * p.D * 2, a);
        const e1_tail = @max(e1_mix, e1_br);

        // Three mutually exclusive sub-branches after e1_tail:
        //   (1) HC A1/A5: b_hc_normed + b_hc_low + b_rlog_mb
        //   (2) GDN A2/A3: b_hmx_gdn_in + b_gdn_front_mb
        //   (3) QSA A2/A3: b_hmx_qsa_in + b_qsa_q_mb
        var hc_cur = e1_tail;
        if (p.hc_mb_on) {
            l.b_hc_normed = push(&hc_cur, p.max_tok * p.W * 2, a);
            l.b_hc_low = push(&hc_cur, p.max_tok * p.LR * 2, a);
            l.b_rlog_mb = push(&hc_cur, p.max_tok * p.rlog_stride_b, a);
        }

        var gdn_cur = e1_tail;
        l.b_hmx_gdn_in = push(&gdn_cur, p.max_tok * p.PW_STRIDE * 2, a);
        if (p.gdn_mb_on) {
            l.b_gdn_front_mb = push(&gdn_cur, p.max_tok * p.CH * 4, a);
        }

        var qsa_cur = e1_tail;
        l.b_hmx_qsa_in = push(&qsa_cur, p.max_tok * p.QSA_PW * 2, a);
        if (p.qsa_mb_on) {
            l.b_qsa_q_mb = push(&qsa_cur, p.max_tok * p.NQ * p.HD * 2, a);
        }
        l.epoch1_end = @max(hc_cur, @max(gdn_cur, qsa_cur));

        // Epoch 2: MoE Phase B..C (strictly after A5 finishes).
        var umap_cur = base;
        l.b_umap = push(&umap_cur, p.units * 256, a);

        var e2 = base;
        if (p.moe_mb_on) {
            l.b_moe_ys_mb = push(&e2, p.max_tok * p.TK * p.D * 2, a);
            const act_elem: usize = if (p.ts_on) 4 else 2;
            l.b_moe_act_mb = push(&e2, p.max_tok * p.TK * p.MI * act_elem, a);
            if (p.ts_on) {
                l.b_ts_xr_mb = push(&e2, p.max_tok * p.D * 4, a);
            }
            l.b_moe_x_mb = push(&e2, p.max_tok * p.D * 2, a);
            l.b_moe_tiles = push(&e2, p.max_tok * p.TK * 16, a);
            l.b_moe_tiles_alt = push(&e2, p.max_tok * p.TK * 16, a);
            l.b_moe_pairs = push(&e2, p.max_tok * p.TK * 8, a);
            if (p.has_sh_mb) {
                l.b_sh_act_mb = push(&e2, p.max_tok * p.MI * 2, a);
                l.b_sh_out_mb = push(&e2, p.max_tok * p.D * 2, a);
            }
        }
        l.epoch2_end = @max(umap_cur, e2);
        l.total_bytes = @max(l.epoch1_end, l.epoch2_end);
    } else {
        l.epoch1_end = base;
        var umap_cur = base;
        l.b_umap = push(&umap_cur, p.units * 256, a);

        var e2 = base;
        if (p.moe_mb_on) {
            if (p.can_overlap) {
                // Overlap-safe layout: keep b_moe_x_mb, b_ts_xr_mb, b_moe_act_mb, b_moe_ys_mb,
                // b_moe_tiles, and b_moe_tiles_alt strictly disjoint across batches 0..3.
                l.ys_aliases_inputs = false;
                l.b_moe_ys_mb = push(&e2, p.max_tok * p.TK * p.D * 2, a);
                const act_elem: usize = if (p.ts_on) 4 else 2;
                l.b_moe_act_mb = push(&e2, p.max_tok * p.TK * p.MI * act_elem, a);
                if (p.ts_on) {
                    l.b_ts_xr_mb = push(&e2, p.max_tok * p.D * 4, a);
                }
                l.b_moe_x_mb = push(&e2, p.max_tok * p.D * 2, a);
                l.b_moe_tiles = push(&e2, p.max_tok * p.TK * 16, a);
                l.b_moe_tiles_alt = push(&e2, p.max_tok * p.TK * 16, a);
                l.b_moe_pairs = push(&e2, p.max_tok * p.TK * 8, a);
            } else {
                // Non-overlap sequential MoE:
                //   Phase B -> (TS_ROT_BF16 ->) GATE_UP -> (TS_ROT_F32 in-place ->) DOWN -> Phase C rest.
                // b_moe_x_mb and b_ts_xr_mb are both dead before DOWN writes b_moe_ys_mb.
                l.ys_aliases_inputs = true;
                l.b_moe_tiles = push(&e2, p.max_tok * p.TK * 16, a);
                l.b_moe_tiles_alt = l.b_moe_tiles; // unused without overlap
                l.b_moe_pairs = push(&e2, p.max_tok * p.TK * 8, a);
                const act_elem: usize = if (p.ts_on) 4 else 2;
                l.b_moe_act_mb = push(&e2, p.max_tok * p.TK * p.MI * act_elem, a);

                const ys_base = e2;
                var ys_cur = ys_base;
                l.b_moe_ys_mb = push(&ys_cur, p.max_tok * p.TK * p.D * 2, a);

                var pre_down = ys_base;
                l.b_moe_x_mb = push(&pre_down, p.max_tok * p.D * 2, a);
                if (p.ts_on) {
                    l.b_ts_xr_mb = push(&pre_down, p.max_tok * p.D * 4, a);
                }
                e2 = @max(ys_cur, pre_down);
            }
        }
        l.epoch2_end = @max(umap_cur, e2);
        l.total_bytes = l.epoch2_end;
    }
    return l;
}

fn spansOverlap(a: Span, b: Span) bool {
    if (a.len == 0 or b.len == 0) return false;
    return a.off < b.off + b.len and b.off < a.off + a.len;
}

fn checkPhaseDisjoint(l: Layout, spans: []const Span) !void {
    for (spans, 0..) |s, i| {
        if (s.len == 0) continue;
        try std.testing.expectEqual(@as(usize, 0), s.off % l.align_bytes);
        try std.testing.expect(s.off + s.len <= l.total_bytes);
        for (spans[i + 1 ..]) |t| {
            try std.testing.expect(!spansOverlap(s, t));
        }
    }
}

fn verifyAllPhases(p: Params) !Layout {
    const l = compute(p);
    try std.testing.expect(l.total_bytes > 0);
    try std.testing.expect(l.total_bytes <= l.naive_total_bytes);

    // 1. Persistent + Handoff + A1 (HC)
    try checkPhaseDisjoint(l, &.{
        l.b_h, l.b_ple, l.b_mtp_emb_ck, l.b_snap,
        l.b_hmx_inj, l.b_hmx_mixed, l.b_hc_normed, l.b_hc_low,
    });
    // 2. Persistent + A2/A3 GDN (pipelined)
    try checkPhaseDisjoint(l, &.{
        l.b_h, l.b_ple, l.b_mtp_emb_ck, l.b_snap,
        l.b_hmx_inj, l.b_hmx_attn_out, l.b_hmx_mixed, l.b_hmx_gdn_in, l.b_gdn_front_mb,
    });
    // 3. Persistent + A2/A3 QSA (pipelined)
    try checkPhaseDisjoint(l, &.{
        l.b_h, l.b_ple, l.b_mtp_emb_ck, l.b_snap,
        l.b_hmx_inj, l.b_hmx_attn_out, l.b_hmx_mixed, l.b_hmx_qsa_in, l.b_qsa_q_mb,
    });
    // 4. Persistent + A4/A5 (pipelined, writes handoff)
    try checkPhaseDisjoint(l, &.{
        l.b_h, l.b_ple, l.b_mtp_emb_ck, l.b_snap,
        l.b_mlp_mixed_mb, l.b_mlp_inj_mb, l.b_picks_mb, l.b_wts_mb,
        l.b_hmx_inj, l.b_hmx_attn_out, l.b_hmx_branch, l.b_hc_normed, l.b_hc_low, l.b_rlog_mb,
    });
    // 5. Phase B/C when !moe_mb_on (or heretic fallback): uses b_umap + b_snap
    try checkPhaseDisjoint(l, &.{
        l.b_h, l.b_ple, l.b_mtp_emb_ck, l.b_snap,
        l.b_mlp_mixed_mb, l.b_mlp_inj_mb, l.b_picks_mb, l.b_wts_mb,
        l.b_umap,
    });
    if (p.moe_mb_on) {
        if (p.hmx_on or p.can_overlap) {
            // 6a. Overlapped 4-batch MoE: all MoE + shared + handoff live together
            try std.testing.expect(!l.ys_aliases_inputs);
            try checkPhaseDisjoint(l, &.{
                l.b_h, l.b_ple, l.b_mtp_emb_ck, l.b_snap,
                l.b_mlp_mixed_mb, l.b_mlp_inj_mb, l.b_picks_mb, l.b_wts_mb,
                l.b_moe_x_mb, l.b_ts_xr_mb, l.b_moe_act_mb, l.b_moe_ys_mb,
                l.b_moe_tiles, l.b_moe_tiles_alt, l.b_moe_pairs,
                l.b_sh_act_mb, l.b_sh_out_mb,
            });
        } else {
            // 6b. Non-HMX sequential MoE sub-phases:
            //   (i) Phase B + TS_ROT_BF16: b_moe_x_mb -> b_ts_xr_mb
            try checkPhaseDisjoint(l, &.{
                l.b_h, l.b_ple, l.b_mtp_emb_ck, l.b_snap,
                l.b_moe_tiles, l.b_moe_pairs, l.b_moe_x_mb, l.b_ts_xr_mb,
            });
            //   (ii) TS_GATE_UP_MB / MOE_GATE_UP_SILU_MB: (b_ts_xr_mb or b_moe_x_mb) -> b_moe_act_mb
            try checkPhaseDisjoint(l, &.{
                l.b_h, l.b_ple, l.b_mtp_emb_ck, l.b_snap,
                l.b_moe_tiles, l.b_moe_pairs, l.b_moe_x_mb, l.b_ts_xr_mb, l.b_moe_act_mb,
            });
            //   (iii) TS_DOWN_MB / MOE_DOWN_MB + Phase C rest: b_moe_act_mb -> b_moe_ys_mb
            try checkPhaseDisjoint(l, &.{
                l.b_h, l.b_ple, l.b_mtp_emb_ck, l.b_snap,
                l.b_moe_tiles, l.b_moe_pairs, l.b_moe_act_mb, l.b_moe_ys_mb,
            });
        }
    }
    return l;
}

fn defaultParams(max_tok: usize, hmx_on: bool, ts_on: bool) Params {
    const ut: usize = 2;
    const units = max_tok / ut;
    return .{
        .max_tok = max_tok,
        .units = units,
        .h_bytes = ut * 8192 * 2,
        .ple_bytes = ut * 2048 * 2,
        .sz_mixed = ut * 2048 * 2,
        .sz_picks = 2 * 64,
        .sz_inj = 2 * 16,
        .D = 2048,
        .W = 8192,
        .LR = 256,
        .CH = 8192,
        .VW = 4096,
        .NQ = 16,
        .HD = 256,
        .PW_STRIDE = 12416,
        .QSA_PW = 9216,
        .MI = 512,
        .TK = 8,
        .rlog_stride_b = 1056,
        .picks_stride_b = 64,
        .inj_stride_b = 16,
        .align_bytes = 4096,
        .has_mtp = true,
        .hmx_on = hmx_on,
        .qsa_mb_on = hmx_on,
        .gdn_mb_on = hmx_on,
        .hc_mb_on = hmx_on,
        .moe_mb_on = true,
        .ts_on = ts_on,
        .has_sh_mb = hmx_on,
        .can_overlap = hmx_on,
    };
}

test "prefill arena liveness and savings across all configs" {
    // 1. Default main path (non-HMX, non-overlap): hmx=0, ts_on=1, ck=512 (60.3 MiB -> 38.3 MiB)
    const l_main = try verifyAllPhases(defaultParams(512, false, true));
    try std.testing.expect(l_main.naive_total_bytes >= 60 * 1024 * 1024);
    try std.testing.expect(l_main.total_bytes <= 39 * 1024 * 1024);

    // 1b. Non-HMX with overlap enabled: inputs MUST NOT alias ys!
    var p_nohmx_ov = defaultParams(512, false, true);
    p_nohmx_ov.can_overlap = true;
    const l_nohmx_ov = try verifyAllPhases(p_nohmx_ov);
    try std.testing.expect(!l_nohmx_ov.ys_aliases_inputs);
    try std.testing.expect(l_nohmx_ov.total_bytes <= 45 * 1024 * 1024);

    // 2. HMX path (overlapped 4-batch MoE): hmx=1, ts_on=1, ck=512 (122.8 MiB -> 50.4 MiB)
    const l_hmx = try verifyAllPhases(defaultParams(512, true, true));
    try std.testing.expect(!l_hmx.ys_aliases_inputs);
    try std.testing.expect(l_hmx.naive_total_bytes >= 122 * 1024 * 1024);
    try std.testing.expect(l_hmx.total_bytes <= 51 * 1024 * 1024);

    // 3. ck=1024 both hmx=0 and hmx=1
    const l_main_1k = try verifyAllPhases(defaultParams(1024, false, true));
    try std.testing.expect(l_main_1k.total_bytes <= 77 * 1024 * 1024);
    const l_hmx_1k = try verifyAllPhases(defaultParams(1024, true, true));
    try std.testing.expect(!l_hmx_1k.ys_aliases_inputs);
    try std.testing.expect(l_hmx_1k.total_bytes <= 102 * 1024 * 1024);

    // 4. Q2 mode (ts_on=false), both hmx=0 and hmx=1
    _ = try verifyAllPhases(defaultParams(512, false, false));
    _ = try verifyAllPhases(defaultParams(512, true, false));

    // 5. Partial flag matrices (hc_mb=0, gdn_mb=0, qsa_mb=0, moe_mb=0, has_mtp=0, align=65536)
    var p = defaultParams(512, true, true);
    p.hc_mb_on = false;
    p.has_sh_mb = false;
    p.can_overlap = false;
    _ = try verifyAllPhases(p);

    p = defaultParams(512, true, true);
    p.gdn_mb_on = false;
    p.qsa_mb_on = false;
    _ = try verifyAllPhases(p);

    p = defaultParams(512, false, true);
    p.moe_mb_on = false;
    _ = try verifyAllPhases(p);

    p = defaultParams(512, false, true);
    p.has_mtp = false;
    p.align_bytes = 65536;
    _ = try verifyAllPhases(p);
}

fn runSimulated4BatchOverlap(a: std.mem.Allocator, hmx_on: bool) !void {
    // Compact dimensions keeping exact layout structure (multiple of 128, TK=8, 32 experts across 4 batches).
    const max_tok: usize = 32;
    const ut: usize = 2;
    const units: usize = max_tok / ut;
    const D: usize = 128;
    const MI: usize = 128;
    const TK: usize = 8;
    const n_exp: usize = 32;
    const p: Params = .{
        .max_tok = max_tok,
        .units = units,
        .h_bytes = ut * 4 * D * 2,
        .ple_bytes = ut * D * 2,
        .sz_mixed = ut * D * 2,
        .sz_picks = 2 * 64,
        .sz_inj = 2 * 16,
        .D = D,
        .W = 4 * D,
        .LR = 32,
        .CH = 4 * D,
        .VW = 2 * D,
        .NQ = 4,
        .HD = 64,
        .PW_STRIDE = 6 * D,
        .QSA_PW = 5 * D,
        .MI = MI,
        .TK = TK,
        .rlog_stride_b = 1056,
        .picks_stride_b = 64,
        .inj_stride_b = 16,
        .align_bytes = 4096,
        .has_mtp = true,
        .hmx_on = hmx_on,
        .qsa_mb_on = hmx_on,
        .gdn_mb_on = hmx_on,
        .hc_mb_on = hmx_on,
        .moe_mb_on = true,
        .ts_on = true,
        .has_sh_mb = hmx_on,
        .can_overlap = true,
    };
    const l = compute(p);
    try std.testing.expect(!l.ys_aliases_inputs);

    const arena = try a.alloc(u8, l.total_bytes);
    defer a.free(arena);
    // Poison arena to catch any uninitialized read or clobber.
    @memset(arena, 0xCC);

    // Deterministic synthetic token inputs x[max_tok][D] and expert picks (every token picks 8 distinct experts).
    const x_ref = try a.alloc(f32, max_tok * D);
    defer a.free(x_ref);
    for (0..max_tok) |t| {
        for (0..D) |d| {
            const val: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((t * 17 + d * 31) % 251)) - 125)) * 0.015625;
            x_ref[t * D + d] = val;
        }
    }

    // Write persistent b_h sentinel to prove Epoch 1 & Epoch 2 never touch Region 0.
    const bh_slice = arena[l.b_h.off .. l.b_h.off + l.b_h.len];
    for (bh_slice, 0..) |*byte, idx| byte.* = @truncate((idx * 13 + 7) & 0xFF);
    const bh_expect = try a.dupe(u8, bh_slice);
    defer a.free(bh_expect);

    // Stage b_moe_x_mb (BF16 upper 16 bits of x_ref) and simulate Epoch 1 clobbering Attention buffers first!
    if (hmx_on) {
        @memset(arena[l.b_hmx_gdn_in.off .. l.b_hmx_gdn_in.off + l.b_hmx_gdn_in.len], 0x55);
        @memset(arena[l.b_gdn_front_mb.off .. l.b_gdn_front_mb.off + l.b_gdn_front_mb.len], 0x66);
        @memset(arena[l.b_hc_normed.off .. l.b_hc_normed.off + l.b_hc_normed.len], 0x77);
    }

    const moe_x_u16 = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(arena[l.b_moe_x_mb.off .. l.b_moe_x_mb.off + l.b_moe_x_mb.len])));
    for (0..max_tok * D) |i| {
        const bits: u32 = @bitCast(x_ref[i]);
        moe_x_u16[i] = @intCast(bits >> 16);
    }

    // Step 0: TS_ROT_BF16(b_moe_x_mb -> b_ts_xr_mb) (modeled as sign-flip + scale into FP32).
    const xr_f32 = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(arena[l.b_ts_xr_mb.off .. l.b_ts_xr_mb.off + l.b_ts_xr_mb.len])));
    for (0..max_tok * D) |i| {
        const u: u32 = @as(u32, moe_x_u16[i]) << 16;
        const f: f32 = @bitCast(u);
        const sgn: f32 = if ((i & 1) == 0) 1.0 else -1.0;
        xr_f32[i] = f * sgn * 0.5;
    }

    // Build expert->(tok, out_row) pairs partitioned across 4 overlap batches.
    const pairs_u32 = std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(arena[l.b_moe_pairs.off .. l.b_moe_pairs.off + l.b_moe_pairs.len])));
    var exp_counts: [n_exp]u32 = @splat(0);
    var picks: [max_tok][TK]u32 = undefined;
    for (0..max_tok) |t| {
        for (0..TK) |s| {
            const e: u32 = @intCast((t * 3 + s * 4) % n_exp);
            picks[t][s] = e;
            exp_counts[e] += 1;
        }
    }
    var exp_off: [n_exp]u32 = @splat(0);
    var exp_cur: [n_exp]u32 = @splat(0);
    var run: u32 = 0;
    for (0..n_exp) |e| {
        exp_off[e] = run;
        exp_cur[e] = run;
        run += exp_counts[e];
    }
    for (0..max_tok) |t| {
        for (0..TK) |s| {
            const e = picks[t][s];
            const idx = exp_cur[e];
            exp_cur[e] = idx + 1;
            pairs_u32[idx * 2 + 0] = @intCast(t);
            pairs_u32[idx * 2 + 1] = @intCast(t * TK + s);
        }
    }

    const act_f32 = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(arena[l.b_moe_act_mb.off .. l.b_moe_act_mb.off + l.b_moe_act_mb.len])));
    const ys_u16 = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(arena[l.b_moe_ys_mb.off .. l.b_moe_ys_mb.off + l.b_moe_ys_mb.len])));
    const tiles0 = std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(arena[l.b_moe_tiles.off .. l.b_moe_tiles.off + l.b_moe_tiles.len])));
    const tiles1 = std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(arena[l.b_moe_tiles_alt.off .. l.b_moe_tiles_alt.off + l.b_moe_tiles_alt.len])));

    // Overlapped 4-batch ping-pong loop: batch bi writes early-token b_moe_ys_mb while batches bi+1..3 STILL read b_ts_xr_mb!
    for (0..4) |bi| {
        const e0 = (bi * n_exp) / 4;
        const e1 = ((bi + 1) * n_exp) / 4;
        const tiles = if ((bi & 1) == 1) tiles1 else tiles0;
        var nb_tiles: usize = 0;
        for (e0..e1) |e| {
            var pos_e = exp_off[e];
            var rem_e = exp_counts[e];
            while (rem_e > 0) {
                const cnt: u32 = @min(rem_e, 4);
                tiles[nb_tiles * 4 + 0] = @intCast(e);
                tiles[nb_tiles * 4 + 1] = pos_e;
                tiles[nb_tiles * 4 + 2] = cnt;
                tiles[nb_tiles * 4 + 3] = 0;
                nb_tiles += 1;
                pos_e += cnt;
                rem_e -= cnt;
            }
        }
        // 1. GATE_UP: read b_ts_xr_mb[tok] -> write b_ts_h_mb[out_row]
        for (0..nb_tiles) |ti| {
            const eid = tiles[ti * 4 + 0];
            const pos_e = tiles[ti * 4 + 1];
            const cnt = tiles[ti * 4 + 2];
            for (0..cnt) |ci| {
                const tok = pairs_u32[(pos_e + ci) * 2 + 0];
                const out_row = pairs_u32[(pos_e + ci) * 2 + 1];
                for (0..MI) |m| {
                    act_f32[out_row * MI + m] = xr_f32[tok * D + m] + @as(f32, @floatFromInt(eid + 1));
                }
            }
        }
        // 2. IN-PLACE TS_ROT_F32 across ALL max_tok * TK rows (matching vk_engine.zig line 7931!)
        for (0..max_tok * TK) |row| {
            var k: usize = 0;
            while (k < MI) : (k += 2) {
                const a0 = act_f32[row * MI + k];
                const a1 = act_f32[row * MI + k + 1];
                act_f32[row * MI + k] = (a0 + a1) * 0.5;
                act_f32[row * MI + k + 1] = (a0 - a1) * 0.5;
            }
        }
        // 3. DOWN: read b_ts_h_mb[out_row] -> write b_moe_ys_mb[out_row]
        for (0..nb_tiles) |ti| {
            const pos_e = tiles[ti * 4 + 1];
            const cnt = tiles[ti * 4 + 2];
            for (0..cnt) |ci| {
                const out_row = pairs_u32[(pos_e + ci) * 2 + 1];
                for (0..D) |d| {
                    const bits: u32 = @bitCast(act_f32[out_row * MI + d]);
                    ys_u16[out_row * D + d] = @intCast(bits >> 16);
                }
            }
        }
    }

    // Verify EVERY (tok, slot) output row in b_moe_ys_mb is 0-ULP bit-exact to independent unaliased computation!
    for (0..max_tok) |t| {
        for (0..TK) |s| {
            const eid = picks[t][s];
            const out_row = t * TK + s;
            var k: usize = 0;
            while (k < D) : (k += 2) {
                const b0: u32 = (@as(u32, @bitCast(x_ref[t * D + k])) & 0xFFFF0000);
                const b1: u32 = (@as(u32, @bitCast(x_ref[t * D + k + 1])) & 0xFFFF0000);
                const x0: f32 = @as(f32, @bitCast(b0)) * 1.0 * 0.5 + @as(f32, @floatFromInt(eid + 1));
                const x1: f32 = @as(f32, @bitCast(b1)) * -1.0 * 0.5 + @as(f32, @floatFromInt(eid + 1));
                const w0: u16 = @intCast(@as(u32, @bitCast((x0 + x1) * 0.5)) >> 16);
                const w1: u16 = @intCast(@as(u32, @bitCast((x0 - x1) * 0.5)) >> 16);
                try std.testing.expectEqual(w0, ys_u16[out_row * D + k]);
                try std.testing.expectEqual(w1, ys_u16[out_row * D + k + 1]);
            }
        }
    }
    // Verify persistent b_h was untouched.
    try std.testing.expectEqualSlices(u8, bh_expect, bh_slice);
}

test "overlapped 4-batch MoE execution inside aliased arena is bit-exact" {
    try runSimulated4BatchOverlap(std.testing.allocator, true);
    try runSimulated4BatchOverlap(std.testing.allocator, false);
}
