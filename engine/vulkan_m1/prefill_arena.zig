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
//!     When !hmx_on (use_overlap never runs):
//!       - b_umap (only when !moe_mb_on) aliases b_moe_tiles
//!       - b_moe_tiles_alt aliases b_moe_tiles (never used when !hmx_on)
//!       - b_moe_act_mb (in-place ts_rot_mid -> eliminates b_ts_hr_mb!)
//!       - b_moe_ys_mb aliases (b_moe_x_mb + b_ts_xr_mb), because b_moe_x_mb and
//!         b_ts_xr_mb are both dead before TS_DOWN_MB / MOE_DOWN_MB writes b_moe_ys_mb.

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
        // !hmx_on: use_overlap never runs, so MoE runs sequentially:
        //   Phase B -> (TS_ROT_BF16 ->) GATE_UP -> (TS_ROT_F32 in-place ->) DOWN -> Phase C rest.
        // b_moe_x_mb and b_ts_xr_mb are both dead before DOWN writes b_moe_ys_mb.
        l.epoch1_end = base;
        var umap_cur = base;
        l.b_umap = push(&umap_cur, p.units * 256, a);

        var e2 = base;
        if (p.moe_mb_on) {
            l.b_moe_tiles = push(&e2, p.max_tok * p.TK * 16, a);
            l.b_moe_tiles_alt = l.b_moe_tiles; // unused when !hmx_on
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
        if (p.hmx_on) {
            // 6a. HMX overlapped 4-batch MoE: all MoE + shared + handoff live together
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
    };
}

test "prefill arena liveness and savings across all configs" {
    // 1. Default main path: hmx=0, ts_on=1, ck=512 (60.3 MiB -> 38.3 MiB, -22.1 MiB reading, -60.3 MiB idle)
    const l_main = try verifyAllPhases(defaultParams(512, false, true));
    try std.testing.expect(l_main.naive_total_bytes >= 60 * 1024 * 1024);
    try std.testing.expect(l_main.total_bytes <= 39 * 1024 * 1024);

    // 2. HMX path: hmx=1, ts_on=1, ck=512 (122.8 MiB -> 50.4 MiB, -72.4 MiB reading, -122.8 MiB idle)
    const l_hmx = try verifyAllPhases(defaultParams(512, true, true));
    try std.testing.expect(l_hmx.naive_total_bytes >= 122 * 1024 * 1024);
    try std.testing.expect(l_hmx.total_bytes <= 51 * 1024 * 1024);

    // 3. ck=1024 both hmx=0 and hmx=1
    const l_main_1k = try verifyAllPhases(defaultParams(1024, false, true));
    try std.testing.expect(l_main_1k.total_bytes <= 77 * 1024 * 1024);
    const l_hmx_1k = try verifyAllPhases(defaultParams(1024, true, true));
    try std.testing.expect(l_hmx_1k.total_bytes <= 102 * 1024 * 1024);

    // 4. Q2 mode (ts_on=false), both hmx=0 and hmx=1
    _ = try verifyAllPhases(defaultParams(512, false, false));
    _ = try verifyAllPhases(defaultParams(512, true, false));

    // 5. Partial flag matrices (hc_mb=0, gdn_mb=0, qsa_mb=0, moe_mb=0, has_mtp=0, align=65536)
    var p = defaultParams(512, true, true);
    p.hc_mb_on = false;
    p.has_sh_mb = false;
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
