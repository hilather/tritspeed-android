//! BITCOS vs ptq1_0 MoE 1-plane expert decode-speed & 0-ULP bit-exactness microbenchmark.
//! Uses real Qwen4-35B-A3B expert shapes (gate_up: 1024x2048, down: 2048x512, topk=8) and
//! real Sinkguard Plane-1 sparsity (z = 50.678%), packing the exact same 64 experts (ring=8
//! sets of 8 experts = ~42 MiB DRAM-streaming) in both ptq1_0 and bitcos1_0 via ts_gears.zig.
//! Verifies 0 differing bits on both gate_up and down, then benchmarks M=1 (8 unique experts)
//! and M=2 (12 unique experts, 4 shared + 8 unshared) in L2-warm and DRAM-streaming modes.

const std = @import("std");
const ts_gears = @import("ts_gears.zig");

const c = struct {
    pub const TfVkSpv = extern struct {
        words: [*]const u32,
        byte_len: usize,
        binding_count: u32,
        pc_bytes: u32,
    };
    pub extern fn tf_vk_l0_open(pipes: [*]const TfVkSpv, pipe_count: u32) ?*anyopaque;
    pub extern fn tf_vk_l0_close(ctx: *anyopaque) void;
    pub extern fn tf_vk_l0_alloc(ctx: *anyopaque, bytes: usize, out_mapped: *?*anyopaque) i32;
    pub extern fn tf_vk_l0_make_set(ctx: *anyopaque, pipe_id: u32, buf_ids: [*]const i32, count: u32) i32;
    pub extern fn tf_vk_l0_begin(ctx: *anyopaque) i32;
    pub extern fn tf_vk_l0_dispatch(ctx: *anyopaque, pipe_id: u32, set_id: i32, pc: *const anyopaque, pc_bytes: u32, gx: u32, gy: u32, gz: u32) void;
    pub extern fn tf_vk_l0_submit_wait(ctx: *anyopaque) i32;
    pub extern fn tf_vk_l0_ts_reset(ctx: *anyopaque, count: u32) void;
    pub extern fn tf_vk_l0_ts(ctx: *anyopaque, idx: u32) void;
    pub extern fn tf_vk_l0_ts_read(ctx: *anyopaque, count: u32, out_ms: [*]f64) i32;
};

const spv_gu_ptq align(4) = @embedFile("shaders/spv/moe_ptq_gate_up_m2.spv").*;
const spv_dn_ptq align(4) = @embedFile("shaders/spv/moe_ptq_down_m2.spv").*;
const spv_gu_bc align(4) = @embedFile("shaders/spv/moe_ptq_gate_up_m2_bc.spv").*;
const spv_dn_bc align(4) = @embedFile("shaders/spv/moe_ptq_down_m2_bc.spv").*;

const PcTsM2 = extern struct { n_uniq: u32, topk: u32, n: u32, k: u32 };

fn makeSpv(bytes: anytype, bindings: u32, pc_bytes: u32) c.TfVkSpv {
    return .{ .words = @ptrCast(@alignCast(bytes)), .byte_len = bytes.len, .binding_count = bindings, .pc_bytes = pc_bytes };
}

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

fn encodePtq1Matrix(rng: std.Random, rows: usize, cols: usize, out: []u8) void {
    const nb = cols / 128;
    var tr: [128]u8 = undefined;
    for (0..rows) |r| {
        for (0..nb) |b| {
            for (0..128) |i| {
                // Real Sinkguard Plane-1 sparsity: z = 50.678%, +-1 split equally (24.661% each).
                const u = rng.float(f32);
                tr[i] = if (u < 0.24661) 0 else if (u < 0.75339) 1 else 2;
            }
            const sf_f16: f16 = @floatCast(0.004 + rng.float(f32) * 0.024);
            const sb: u16 = @bitCast(sf_f16);
            const dst = out[(r * nb + b) * 28 ..][0..28];
            for (0..16) |m| {
                var t: [5]u8 = undefined;
                for (0..5) |n| t[n] = tr[n * 16 + m];
                dst[m] = packTrits5(t);
            }
            for (0..8) |m| {
                var t: [5]u8 = undefined;
                for (0..5) |n| t[n] = tr[80 + n * 8 + m];
                dst[16 + m] = packTrits5(t);
            }
            for (0..2) |m| {
                var t: [4]u8 = undefined;
                for (0..4) |n| t[n] = tr[120 + n * 2 + m];
                dst[24 + m] = packTrits4(t);
            }
            dst[26] = @truncate(sb);
            dst[27] = @truncate(sb >> 8);
        }
    }
}

const Buf = struct {
    id: i32,
    ptr: [*]u8,
    bytes: usize,
    fn alloc(vk: *anyopaque, bytes: usize) !Buf {
        var p: ?*anyopaque = null;
        const id = c.tf_vk_l0_alloc(vk, bytes, &p);
        if (id < 0 or p == null) return error.VkAllocFailed;
        return .{ .id = id, .ptr = @ptrCast(p.?), .bytes = bytes };
    }
    fn asU32(b: Buf) []u32 {
        return std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(b.ptr[0..b.bytes])));
    }
    fn asF32(b: Buf) []f32 {
        return std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(b.ptr[0..b.bytes])));
    }
    fn asU16(b: Buf) []u16 {
        return std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(b.ptr[0..b.bytes])));
    }
};

fn runBench(vk: *anyopaque, pipe: u32, sets: []const i32, pc: *const PcTsM2, gx: u32, gy: u32, warmup: usize, iters: usize) !f64 {
    if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
    for (0..warmup) |i| {
        c.tf_vk_l0_dispatch(vk, pipe, sets[i % sets.len], pc, @sizeOf(PcTsM2), gx, gy, 1);
    }
    if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;

    const chunk: usize = 50;
    var gpu_ms_total: f64 = 0.0;
    var done: usize = 0;
    while (done < iters) {
        const take = @min(chunk, iters - done);
        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
        c.tf_vk_l0_ts_reset(vk, 2);
        c.tf_vk_l0_ts(vk, 0);
        for (0..take) |j| {
            c.tf_vk_l0_dispatch(vk, pipe, sets[(done + j) % sets.len], pc, @sizeOf(PcTsM2), gx, gy, 1);
        }
        c.tf_vk_l0_ts(vk, 1);
        if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
        var ms: [2]f64 = .{ 0.0, 0.0 };
        if (c.tf_vk_l0_ts_read(vk, 2, &ms) != 0) return error.VkTsFailed;
        gpu_ms_total += ms[1];
        done += take;
    }
    return (gpu_ms_total * 1000.0) / @as(f64, @floatFromInt(iters));
}

pub fn main() !void {
    const D: u32 = 2048;
    const MI: u32 = 512;
    const TK: u32 = 8;
    const N_EXP: usize = 64; // 64 experts (~42 MiB DRAM-streaming ring)
    const RING_M1: usize = 8; // 8 x 8 = 64 experts
    const RING_M2: usize = 5; // 5 x 12 = 60 experts
    const WARMUP: usize = 40;
    const ITERS: usize = 400;

    const pipes = [_]c.TfVkSpv{
        makeSpv(&spv_gu_ptq, 8, @sizeOf(PcTsM2)), // 0
        makeSpv(&spv_dn_ptq, 8, @sizeOf(PcTsM2)), // 1
        makeSpv(&spv_gu_bc, 8, @sizeOf(PcTsM2)),  // 2
        makeSpv(&spv_dn_bc, 8, @sizeOf(PcTsM2)),  // 3
    };
    const vk = c.tf_vk_l0_open(&pipes, pipes.len) orelse return error.VkOpenFailed;
    defer c.tf_vk_l0_close(vk);

    const a = std.heap.c_allocator;
    const ptq_gu_b: usize = (2 * MI) * (D / 128) * 28; // 458,752 B (448 KB)
    const ptq_dn_b: usize = D * (MI / 128) * 28;       // 229,376 B (224 KB)
    const ptq_rec_b: usize = ptq_gu_b + ptq_dn_b;      // 688,128 B (672 KB, already 4KB-aligned)

    var prng = std.Random.DefaultPrng.init(0x2026_B17C_0500);
    const rng = prng.random();

    // Generate 64 realistic Sinkguard experts in both ptq1_0 and bitcos1_0
    const ptq_gu_tmp = try a.alloc(u8, ptq_gu_b);
    defer a.free(ptq_gu_tmp);
    const ptq_dn_tmp = try a.alloc(u8, ptq_dn_b);
    defer a.free(ptq_dn_tmp);

    const b_w_ptq = try Buf.alloc(vk, N_EXP * ptq_rec_b);
    const b_sinfo_ptq = try Buf.alloc(vk, N_EXP * 4);

    // First encode BITCOS to host to compute exact variable-length packed size
    var bc_gu_list: [N_EXP][]u8 = undefined;
    var bc_dn_list: [N_EXP][]u8 = undefined;
    var bc_offs: [N_EXP]usize = undefined;
    var bc_total_payload: usize = 0;
    var bc_total_aligned: usize = 0;
    for (0..N_EXP) |e| {
        encodePtq1Matrix(rng, 2 * MI, D, ptq_gu_tmp);
        encodePtq1Matrix(rng, D, MI, ptq_dn_tmp);
        const dst_ptq = b_w_ptq.ptr[e * ptq_rec_b ..];
        @memcpy(dst_ptq[0..ptq_gu_b], ptq_gu_tmp);
        @memcpy(dst_ptq[ptq_gu_b..][0..ptq_dn_b], ptq_dn_tmp);
        b_sinfo_ptq.asU32()[e] = @intCast((e * ptq_rec_b) / 4);

        bc_gu_list[e] = try ts_gears.encodeBitcos1_0FromPtq1(a, ptq_gu_tmp, 2 * MI, D);
        bc_dn_list[e] = try ts_gears.encodeBitcos1_0FromPtq1(a, ptq_dn_tmp, D, MI);
        const rec_b = bc_gu_list[e].len + bc_dn_list[e].len;
        const rec_al = (rec_b + 4095) & ~@as(usize, 4095);
        bc_offs[e] = bc_total_aligned;
        bc_total_payload += rec_b;
        bc_total_aligned += rec_al;
    }
    defer {
        for (0..N_EXP) |e| {
            a.free(bc_gu_list[e]);
            a.free(bc_dn_list[e]);
        }
    }

    const b_w_bc = try Buf.alloc(vk, bc_total_aligned);
    @memset(b_w_bc.ptr[0..bc_total_aligned], 0);
    const b_sinfo_bc = try Buf.alloc(vk, N_EXP * 4);
    for (0..N_EXP) |e| {
        const off = bc_offs[e];
        @memcpy(b_w_bc.ptr[off..][0..bc_gu_list[e].len], bc_gu_list[e]);
        @memcpy(b_w_bc.ptr[off + bc_gu_list[e].len ..][0..bc_dn_list[e].len], bc_dn_list[e]);
        b_sinfo_bc.asU32()[e] = @intCast(off / 4);
    }
    const b_dummy = try Buf.alloc(vk, 4096);

    const b_x = try Buf.alloc(vk, 2 * D * 4);
    const b_h_ptq = try Buf.alloc(vk, 2 * TK * MI * 4);
    const b_h_bc = try Buf.alloc(vk, 2 * TK * MI * 4);
    const b_ys_ptq = try Buf.alloc(vk, 2 * TK * D * 2);
    const b_ys_bc = try Buf.alloc(vk, 2 * TK * D * 2);
    for (b_x.asF32()) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 1.2;

    // Build union tables for M=1 (8 rings x 8 unique experts) and M=2 (5 rings x 12 unique: 4 shared + 4 tok0 + 4 tok1)
    var u_m1: [RING_M1]Buf = undefined;
    var s_gu_ptq_m1: [RING_M1]i32 = undefined;
    var s_dn_ptq_m1: [RING_M1]i32 = undefined;
    var s_gu_bc_m1: [RING_M1]i32 = undefined;
    var s_dn_bc_m1: [RING_M1]i32 = undefined;
    for (0..RING_M1) |r| {
        u_m1[r] = try Buf.alloc(vk, 16 * 16);
        const up = u_m1[r].asU32();
        @memset(up, 0xffffffff);
        for (0..TK) |i| {
            up[i * 4 + 0] = @intCast(r * TK + i); // slot
            up[i * 4 + 1] = @intCast(i);          // pos0
            up[i * 4 + 2] = 0xffffffff;           // no pos1
            up[i * 4 + 3] = 0;
        }
        s_gu_ptq_m1[r] = c.tf_vk_l0_make_set(vk, 0, &[_]i32{ b_x.id, b_w_ptq.id, b_dummy.id, u_m1[r].id, b_sinfo_ptq.id, b_h_ptq.id, b_dummy.id, b_dummy.id }, 8);
        s_dn_ptq_m1[r] = c.tf_vk_l0_make_set(vk, 1, &[_]i32{ b_h_ptq.id, b_w_ptq.id, b_dummy.id, u_m1[r].id, b_sinfo_ptq.id, b_ys_ptq.id, b_dummy.id, b_dummy.id }, 8);
        s_gu_bc_m1[r] = c.tf_vk_l0_make_set(vk, 2, &[_]i32{ b_x.id, b_w_bc.id, b_dummy.id, u_m1[r].id, b_sinfo_bc.id, b_h_bc.id, b_dummy.id, b_dummy.id }, 8);
        s_dn_bc_m1[r] = c.tf_vk_l0_make_set(vk, 3, &[_]i32{ b_h_bc.id, b_w_bc.id, b_dummy.id, u_m1[r].id, b_sinfo_bc.id, b_ys_bc.id, b_dummy.id, b_dummy.id }, 8);
    }

    var u_m2: [RING_M2]Buf = undefined;
    var s_gu_ptq_m2: [RING_M2]i32 = undefined;
    var s_dn_ptq_m2: [RING_M2]i32 = undefined;
    var s_gu_bc_m2: [RING_M2]i32 = undefined;
    var s_dn_bc_m2: [RING_M2]i32 = undefined;
    for (0..RING_M2) |r| {
        u_m2[r] = try Buf.alloc(vk, 16 * 16);
        const up = u_m2[r].asU32();
        @memset(up, 0xffffffff);
        // 4 shared experts (pos0=0..3, pos1=0..3), 4 tok0-only (pos0=4..7), 4 tok1-only (pos1=4..7) -> 12 unique experts
        for (0..4) |i| {
            up[i * 4 + 0] = @intCast(r * 12 + i);
            up[i * 4 + 1] = @intCast(i);
            up[i * 4 + 2] = @intCast(i);
            up[i * 4 + 3] = 0;
        }
        for (0..4) |i| {
            const idx = 4 + i;
            up[idx * 4 + 0] = @intCast(r * 12 + idx);
            up[idx * 4 + 1] = @intCast(4 + i);
            up[idx * 4 + 2] = 0xffffffff;
            up[idx * 4 + 3] = 0;
        }
        for (0..4) |i| {
            const idx = 8 + i;
            up[idx * 4 + 0] = @intCast(r * 12 + idx);
            up[idx * 4 + 1] = 0xffffffff;
            up[idx * 4 + 2] = @intCast(4 + i);
            up[idx * 4 + 3] = 0;
        }
        s_gu_ptq_m2[r] = c.tf_vk_l0_make_set(vk, 0, &[_]i32{ b_x.id, b_w_ptq.id, b_dummy.id, u_m2[r].id, b_sinfo_ptq.id, b_h_ptq.id, b_dummy.id, b_dummy.id }, 8);
        s_dn_ptq_m2[r] = c.tf_vk_l0_make_set(vk, 1, &[_]i32{ b_h_ptq.id, b_w_ptq.id, b_dummy.id, u_m2[r].id, b_sinfo_ptq.id, b_ys_ptq.id, b_dummy.id, b_dummy.id }, 8);
        s_gu_bc_m2[r] = c.tf_vk_l0_make_set(vk, 2, &[_]i32{ b_x.id, b_w_bc.id, b_dummy.id, u_m2[r].id, b_sinfo_bc.id, b_h_bc.id, b_dummy.id, b_dummy.id }, 8);
        s_dn_bc_m2[r] = c.tf_vk_l0_make_set(vk, 3, &[_]i32{ b_h_bc.id, b_w_bc.id, b_dummy.id, u_m2[r].id, b_sinfo_bc.id, b_ys_bc.id, b_dummy.id, b_dummy.id }, 8);
    }

    // 0-bit-diff exactness check on M=2 (covers shared, tok0-only, tok1-only, gate_up + down!)
    const pc_gu_m2: PcTsM2 = .{ .n_uniq = 12, .topk = TK, .n = MI, .k = D };
    const pc_dn_m2: PcTsM2 = .{ .n_uniq = 12, .topk = TK, .n = D, .k = MI };
    @memset(b_h_ptq.ptr[0..b_h_ptq.bytes], 0);
    @memset(b_h_bc.ptr[0..b_h_bc.bytes], 0);
    @memset(b_ys_ptq.ptr[0..b_ys_ptq.bytes], 0);
    @memset(b_ys_bc.ptr[0..b_ys_bc.bytes], 0);
    if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
    c.tf_vk_l0_dispatch(vk, 0, s_gu_ptq_m2[0], &pc_gu_m2, @sizeOf(PcTsM2), MI / 4, 12, 1);
    c.tf_vk_l0_dispatch(vk, 2, s_gu_bc_m2[0], &pc_gu_m2, @sizeOf(PcTsM2), MI / 4, 12, 1);
    c.tf_vk_l0_dispatch(vk, 1, s_dn_ptq_m2[0], &pc_dn_m2, @sizeOf(PcTsM2), D / 8, 12, 1);
    c.tf_vk_l0_dispatch(vk, 3, s_dn_bc_m2[0], &pc_dn_m2, @sizeOf(PcTsM2), D / 8, 12, 1);
    if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;

    var gu_diffs: usize = 0;
    for (b_h_ptq.asU32(), b_h_bc.asU32()) |p, q| {
        if (p != q) gu_diffs += 1;
    }
    var dn_diffs: usize = 0;
    for (b_ys_ptq.asU16(), b_ys_bc.asU16()) |p, q| {
        if (p != q) dn_diffs += 1;
    }

    const avg_bc_pay: f64 = @as(f64, @floatFromInt(bc_total_payload)) / @as(f64, N_EXP);
    const avg_bc_al: f64 = @as(f64, @floatFromInt(bc_total_aligned)) / @as(f64, N_EXP);
    const saved_per_exp_al: f64 = @as(f64, @floatFromInt(ptq_rec_b)) - avg_bc_al;
    const saved_6998_mib: f64 = (saved_per_exp_al * 6998.0) / (1024.0 * 1024.0);

    std.debug.print(
        \\=== BITCOS vs ptq1_0 1-Plane Expert Decode Bench (D={d}, MI={d}, TK={d}, z=50.678%, N_EXP={d}) ===
        \\Size/expert: ptq1_0={d} B ({d:.1} KB) | bitcos1_0={d:.0} B payload, {d:.0} B 4KB-aligned (-{d:.1} KB/exp, -{d:.1} MiB / 6998 1p)
        \\Bit-Exact Check (M=2, 12 unique experts): gate_up diffs={d}/{d} | down diffs={d}/{d} -> {s}
        \\
    , .{
        D, MI, TK, N_EXP,
        ptq_rec_b, @as(f64, @floatFromInt(ptq_rec_b)) / 1024.0,
        avg_bc_pay, avg_bc_al, saved_per_exp_al / 1024.0, saved_6998_mib,
        gu_diffs, b_h_ptq.asU32().len, dn_diffs, b_ys_ptq.asU16().len,
        if (gu_diffs == 0 and dn_diffs == 0) "PASS (0-ULP)" else "FAIL",
    });
    if (gu_diffs != 0 or dn_diffs != 0) return error.BitExactFailed;

    const pc_gu_m1: PcTsM2 = .{ .n_uniq = 8, .topk = TK, .n = MI, .k = D };
    const pc_dn_m1: PcTsM2 = .{ .n_uniq = 8, .topk = TK, .n = D, .k = MI };

    // Ramp GPU boost clocks before first timed pass
    _ = try runBench(vk, 0, &s_gu_ptq_m2, &pc_gu_m2, MI / 4, 12, 20, 40);

    // L2-warm (single set of 8 or 12 experts)
    const w_gu_p1 = try runBench(vk, 0, s_gu_ptq_m1[0..1], &pc_gu_m1, MI / 4, 8, WARMUP, ITERS);
    const w_dn_p1 = try runBench(vk, 1, s_dn_ptq_m1[0..1], &pc_dn_m1, D / 8, 8, WARMUP, ITERS);
    const w_gu_b1 = try runBench(vk, 2, s_gu_bc_m1[0..1], &pc_gu_m1, MI / 4, 8, WARMUP, ITERS);
    const w_dn_b1 = try runBench(vk, 3, s_dn_bc_m1[0..1], &pc_dn_m1, D / 8, 8, WARMUP, ITERS);

    const w_gu_p2 = try runBench(vk, 0, s_gu_ptq_m2[0..1], &pc_gu_m2, MI / 4, 12, WARMUP, ITERS);
    const w_dn_p2 = try runBench(vk, 1, s_dn_ptq_m2[0..1], &pc_dn_m2, D / 8, 12, WARMUP, ITERS);
    const w_gu_b2 = try runBench(vk, 2, s_gu_bc_m2[0..1], &pc_gu_m2, MI / 4, 12, WARMUP, ITERS);
    const w_dn_b2 = try runBench(vk, 3, s_dn_bc_m2[0..1], &pc_dn_m2, D / 8, 12, WARMUP, ITERS);

    // DRAM-streaming (cycling all 64 experts)
    const d_gu_p1 = try runBench(vk, 0, &s_gu_ptq_m1, &pc_gu_m1, MI / 4, 8, WARMUP, ITERS);
    const d_dn_p1 = try runBench(vk, 1, &s_dn_ptq_m1, &pc_dn_m1, D / 8, 8, WARMUP, ITERS);
    const d_gu_b1 = try runBench(vk, 2, &s_gu_bc_m1, &pc_gu_m1, MI / 4, 8, WARMUP, ITERS);
    const d_dn_b1 = try runBench(vk, 3, &s_dn_bc_m1, &pc_dn_m1, D / 8, 8, WARMUP, ITERS);

    const d_gu_p2 = try runBench(vk, 0, &s_gu_ptq_m2, &pc_gu_m2, MI / 4, 12, WARMUP, ITERS);
    const d_dn_p2 = try runBench(vk, 1, &s_dn_ptq_m2, &pc_dn_m2, D / 8, 12, WARMUP, ITERS);
    const d_gu_b2 = try runBench(vk, 2, &s_gu_bc_m2, &pc_gu_m2, MI / 4, 12, WARMUP, ITERS);
    const d_dn_b2 = try runBench(vk, 3, &s_dn_bc_m2, &pc_dn_m2, D / 8, 12, WARMUP, ITERS);

    const ptq_m1_b: f64 = 8.0 * @as(f64, @floatFromInt(ptq_rec_b));
    const bc_m1_b: f64 = 8.0 * avg_bc_pay;
    const ptq_m2_b: f64 = 12.0 * @as(f64, @floatFromInt(ptq_rec_b));
    const bc_m2_b: f64 = 12.0 * avg_bc_pay;

    std.debug.print(
        \\[L2-warm]
        \\  M=1 (8 exp)  ptq1_0:   gu={d:6.1} us  dn={d:6.1} us  tot={d:6.1} us ({d:5.1} GB/s)
        \\  M=1 (8 exp)  bitcos:   gu={d:6.1} us  dn={d:6.1} us  tot={d:6.1} us ({d:5.1} GB/s, {d:.2}x ptq1_0)
        \\  M=2 (12 exp) ptq1_0:   gu={d:6.1} us  dn={d:6.1} us  tot={d:6.1} us ({d:5.1} GB/s)
        \\  M=2 (12 exp) bitcos:   gu={d:6.1} us  dn={d:6.1} us  tot={d:6.1} us ({d:5.1} GB/s, {d:.2}x ptq1_0)
        \\
    , .{
        w_gu_p1, w_dn_p1, w_gu_p1 + w_dn_p1, ptq_m1_b / ((w_gu_p1 + w_dn_p1) * 1e3),
        w_gu_b1, w_dn_b1, w_gu_b1 + w_dn_b1, bc_m1_b / ((w_gu_b1 + w_dn_b1) * 1e3), (w_gu_b1 + w_dn_b1) / (w_gu_p1 + w_dn_p1),
        w_gu_p2, w_dn_p2, w_gu_p2 + w_dn_p2, ptq_m2_b / ((w_gu_p2 + w_dn_p2) * 1e3),
        w_gu_b2, w_dn_b2, w_gu_b2 + w_dn_b2, bc_m2_b / ((w_gu_b2 + w_dn_b2) * 1e3), (w_gu_b2 + w_dn_b2) / (w_gu_p2 + w_dn_p2),
    });
    std.debug.print(
        \\[DRAM-streaming, 64 experts (~42 MiB)]
        \\  M=1 (8 exp)  ptq1_0:   gu={d:6.1} us  dn={d:6.1} us  tot={d:6.1} us ({d:5.1} GB/s)
        \\  M=1 (8 exp)  bitcos:   gu={d:6.1} us  dn={d:6.1} us  tot={d:6.1} us ({d:5.1} GB/s, {d:.2}x ptq1_0)
        \\  M=2 (12 exp) ptq1_0:   gu={d:6.1} us  dn={d:6.1} us  tot={d:6.1} us ({d:5.1} GB/s)
        \\  M=2 (12 exp) bitcos:   gu={d:6.1} us  dn={d:6.1} us  tot={d:6.1} us ({d:5.1} GB/s, {d:.2}x ptq1_0)
        \\
    , .{
        d_gu_p1, d_dn_p1, d_gu_p1 + d_dn_p1, ptq_m1_b / ((d_gu_p1 + d_dn_p1) * 1e3),
        d_gu_b1, d_dn_b1, d_gu_b1 + d_dn_b1, bc_m1_b / ((d_gu_b1 + d_dn_b1) * 1e3), (d_gu_b1 + d_dn_b1) / (d_gu_p1 + d_dn_p1),
        d_gu_p2, d_dn_p2, d_gu_p2 + d_dn_p2, ptq_m2_b / ((d_gu_p2 + d_dn_p2) * 1e3),
        d_gu_b2, d_dn_b2, d_gu_b2 + d_dn_b2, bc_m2_b / ((d_gu_b2 + d_dn_b2) * 1e3), (d_gu_b2 + d_dn_b2) / (d_gu_p2 + d_dn_p2),
    });
}
