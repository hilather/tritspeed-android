//! Piece 0 microbenchmark: P953 dense GEMV candidates (M=1 and M=2) vs Q4 GEMV on a 2048x4096 matrix.
//!
//! Compares:
//!   - q4_gemv / q4_gemv_m2            : baseline 4-bit group=64 GEMV (4.50 bpw)
//!   - p953_ptq                        : original 3-plane PTQ SWAR (5.25 bpw, 4w/lane)
//!   - p953_4p1_u2_{alu,lut}           : 4+1 sign-mag (5.0625 bpw, 16w/lane uvec2, 8r/WG)
//!   - p953_5b_u4_4r_{alu,clut,slut}   : 5-bit packed (5.0625 bpw, 32w/lane uvec4+u32, 4r/WG)
//!   - p953_5b_u4_8r_{clut,slut}       : 5-bit packed (5.0625 bpw, 32w/lane uvec4+u32, 8r/WG)
//!
//! Every candidate is checked against an fp64 CPU reference on the exact same random P953 weights,
//! then benchmarked for 1,000 calls (single-matrix L2-warm and ring=8 DRAM-streaming).

const std = @import("std");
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

const spv_q4_gemv align(4) = @embedFile("shaders/spv/q4_gemv.spv").*;
const spv_q4_gemv_m2 align(4) = @embedFile("shaders/spv/q4_gemv_m2.spv").*;
const spv_p953_ptq align(4) = @embedFile("shaders/spv/p953_gemv.spv").*;
const spv_p953_ptq_m2 align(4) = @embedFile("shaders/spv/p953_gemv_m2.spv").*;

const spv_4p1_u2_alu align(4) = @embedFile("shaders/spv/bench_4p1_u2_alu.spv").*;
const spv_4p1_u2_alu_m2 align(4) = @embedFile("shaders/spv/bench_4p1_u2_alu_m2.spv").*;

const spv_5b_u4_4r_alu align(4) = @embedFile("shaders/spv/bench_5b_u4_4r_alu.spv").*;
const spv_5b_u4_4r_alu_m2 align(4) = @embedFile("shaders/spv/bench_5b_u4_4r_alu_m2.spv").*;
const spv_5b_u4_4r_slut align(4) = @embedFile("shaders/spv/bench_5b_u4_4r_slut.spv").*;
const spv_5b_u4_4r_slut_m2 align(4) = @embedFile("shaders/spv/bench_5b_u4_4r_slut_m2.spv").*;
const spv_5b_u4_8r_alu align(4) = @embedFile("shaders/spv/bench_5b_u4_8r_alu.spv").*;
const spv_5b_u4_8r_alu_m2 align(4) = @embedFile("shaders/spv/bench_5b_u4_8r_alu_m2.spv").*;
const spv_5b_u4_8r_slut align(4) = @embedFile("shaders/spv/bench_5b_u4_8r_slut.spv").*;
const spv_5b_u4_8r_slut_m2 align(4) = @embedFile("shaders/spv/bench_5b_u4_8r_slut_m2.spv").*;
const spv_5b_u4_8r_clut align(4) = @embedFile("shaders/spv/bench_5b_u4_8r_clut.spv").*;
const spv_5b_u4_8r_clut_m2 align(4) = @embedFile("shaders/spv/bench_5b_u4_8r_clut_m2.spv").*;

const PcGemv = extern struct {
    n: u32,
    k: u32,
    out_offset: u32,
    act_mode: u32,
    streams: u32,
};

const PcGemvM2 = extern struct {
    n: u32,
    k: u32,
    out_offset: u32,
    act_mode: u32,
    streams: u32,
    y_stride: u32,
};

fn makeSpv(bytes: anytype, bindings: u32, pc_bytes: u32) c.TfVkSpv {
    return .{
        .words = @ptrCast(@alignCast(bytes)),
        .byte_len = bytes.len,
        .binding_count = bindings,
        .pc_bytes = pc_bytes,
    };
}

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x40);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn bf16UlpDiff(a_u16: u16, b_u16: u16) i32 {
    const a: i32 = if ((a_u16 & 0x8000) != 0) -@as(i32, a_u16 & 0x7fff) else @as(i32, a_u16 & 0x7fff);
    const b: i32 = if ((b_u16 & 0x8000) != 0) -@as(i32, b_u16 & 0x7fff) else @as(i32, b_u16 & 0x7fff);
    return @intCast(@abs(a - b));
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

fn encodePtqPlane128(trits_u8: *const [128]u8, scale_f16_bits: u16, out28: *[28]u8) void {
    for (0..16) |m| {
        var t: [5]u8 = undefined;
        for (0..5) |n| t[n] = trits_u8[n * 16 + m];
        out28[m] = packTrits5(t);
    }
    for (0..8) |m| {
        var t: [5]u8 = undefined;
        for (0..5) |n| t[n] = trits_u8[80 + n * 8 + m];
        out28[16 + m] = packTrits5(t);
    }
    for (0..2) |m| {
        var t: [4]u8 = undefined;
        for (0..4) |n| t[n] = trits_u8[120 + n * 2 + m];
        out28[24 + m] = packTrits4(t);
    }
    out28[26] = @truncate(scale_f16_bits);
    out28[27] = @truncate(scale_f16_bits >> 8);
}

fn pack4p1Row(vals: []const i8, scales_f16: []const u16, row_out: []u8) void {
    const K = vals.len;
    const lo_bytes = K / 2;
    const hi_bytes = K / 8;
    @memset(row_out, 0);
    // LO4: 2 nibbles/byte (abs(v), with 17 -> 15)
    for (0..K) |i| {
        const v: i32 = vals[i];
        const mag_i: u32 = @intCast(@abs(v));
        const mag4: u8 = @intCast(if (mag_i == 17) 15 else mag_i);
        const shift: u3 = if ((i & 1) == 0) 0 else 4;
        row_out[i >> 1] |= mag4 << shift;
        if (v < 0) {
            row_out[lo_bytes + (i >> 3)] |= @as(u8, 1) << @as(u3, @intCast(i & 7));
        }
    }
    const sc_off = lo_bytes + hi_bytes;
    for (scales_f16, 0..) |sb, g| {
        row_out[sc_off + 2 * g] = @truncate(sb);
        row_out[sc_off + 2 * g + 1] = @truncate(sb >> 8);
    }
}

fn encode5bCode(v: i8) u32 {
    const enc: i32 = if (v == 17) 15 else if (v == -17) -15 else @as(i32, v);
    return @as(u32, @bitCast(enc)) & 31;
}

fn pack5bRow(vals: []const i8, scales_f16: []const u16, row_out: []u8) void {
    const K = vals.len;
    const chunks = K / 32;
    const wa_u32 = std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(row_out[0 .. K / 2])));
    const wb_u32 = std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(row_out[K / 2 .. K / 2 + K / 8])));
    for (0..chunks) |ci| {
        const base = ci * 32;
        const q30 = encode5bCode(vals[base + 30]);
        const q31 = encode5bCode(vals[base + 31]);
        const hi10: u32 = q30 | (q31 << 5);
        var words: [5]u32 = undefined;
        for (0..5) |j| {
            var w: u32 = 0;
            for (0..6) |p| {
                w |= encode5bCode(vals[base + j * 6 + p]) << @as(u5, @intCast(p * 5));
            }
            w |= ((hi10 >> @as(u5, @intCast(j * 2))) & 3) << 30;
            words[j] = w;
        }
        wa_u32[ci * 4 + 0] = words[0];
        wa_u32[ci * 4 + 1] = words[1];
        wa_u32[ci * 4 + 2] = words[2];
        wa_u32[ci * 4 + 3] = words[3];
        wb_u32[ci] = words[4];
    }
    const sc_off = K / 2 + K / 8;
    for (scales_f16, 0..) |sb, g| {
        row_out[sc_off + 2 * g] = @truncate(sb);
        row_out[sc_off + 2 * g + 1] = @truncate(sb >> 8);
    }
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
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
    fn asF32(b: Buf) []f32 {
        return std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(b.ptr[0..b.bytes])));
    }
    fn asU16(b: Buf) []u16 {
        return std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(b.ptr[0..b.bytes])));
    }
};

fn runBench(
    vk: *anyopaque,
    pipe: u32,
    sets: []const i32,
    pc_ptr: *const anyopaque,
    pc_bytes: u32,
    gx: u32,
    warmup: usize,
    iters: usize,
) !struct { gpu_us: f64, wall_us: f64 } {
    if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
    for (0..warmup) |i| {
        c.tf_vk_l0_dispatch(vk, pipe, sets[i % sets.len], pc_ptr, pc_bytes, gx, 1, 1);
    }
    if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;

    const chunk: usize = 100;
    var gpu_ms_total: f64 = 0.0;
    var ts_ok = true;
    const t0 = nowNs();
    var done: usize = 0;
    while (done < iters) {
        const take = @min(chunk, iters - done);
        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
        c.tf_vk_l0_ts_reset(vk, 2);
        c.tf_vk_l0_ts(vk, 0);
        for (0..take) |j| {
            c.tf_vk_l0_dispatch(vk, pipe, sets[(done + j) % sets.len], pc_ptr, pc_bytes, gx, 1, 1);
        }
        c.tf_vk_l0_ts(vk, 1);
        if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
        var ms: [2]f64 = .{ 0.0, 0.0 };
        if (c.tf_vk_l0_ts_read(vk, 2, &ms) == 0 and ms[1] > 0.0) {
            gpu_ms_total += ms[1];
        } else {
            ts_ok = false;
        }
        done += take;
    }
    const wall_ns = nowNs() - t0;
    const wall_us = (@as(f64, @floatFromInt(wall_ns)) / 1000.0) / @as(f64, @floatFromInt(iters));
    const gpu_us = if (ts_ok) (gpu_ms_total * 1000.0) / @as(f64, @floatFromInt(iters)) else wall_us;
    return .{ .gpu_us = gpu_us, .wall_us = wall_us };
}

const LayoutKind = enum { ptq, p4p1, p5b };

const Cand = struct {
    name: []const u8,
    pipe_m1: u32,
    pipe_m2: u32,
    rows_per_wg: u32,
    layout: LayoutKind,
    w_bytes: usize,
};

fn checkOne(
    vk: *anyopaque,
    pipe: u32,
    set_id: i32,
    pc_ptr: *const anyopaque,
    pc_bytes: u32,
    gx: u32,
    y_buf: Buf,
    ref_bf16: []const u16,
    count: usize,
) !struct { diffs: usize, max_ulp: i32 } {
    @memset(y_buf.ptr[0..y_buf.bytes], 0);
    if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
    c.tf_vk_l0_dispatch(vk, pipe, set_id, pc_ptr, pc_bytes, gx, 1, 1);
    if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;

    const yp = y_buf.asU16();
    var diffs: usize = 0;
    var max_ulp: i32 = 0;
    for (0..count) |i| {
        if (yp[i] != ref_bf16[i]) diffs += 1;
        const d = bf16UlpDiff(yp[i], ref_bf16[i]);
        if (d > max_ulp) max_ulp = d;
    }
    return .{ .diffs = diffs, .max_ulp = max_ulp };
}

pub fn main() !void {
    const N: u32 = 2048;
    const K: u32 = 4096;
    const NB: usize = K / 128; // 32 blocks per row
    const NG: usize = K / 256; // 16 groups per row
    const MAX_RING: usize = 8;
    const WARMUP: usize = 100;
    const ITERS: usize = 1000;
    const want_ring: usize = blk: {
        if (std.c.getenv("P953_BENCH_RING")) |v| {
            const parsed = std.fmt.parseInt(usize, std.mem.span(v), 10) catch MAX_RING;
            break :blk @max(@as(usize, 1), @min(MAX_RING, parsed));
        }
        break :blk MAX_RING;
    };

    const pipes = [_]c.TfVkSpv{
        makeSpv(&spv_q4_gemv, 5, @sizeOf(PcGemv)),          // 0
        makeSpv(&spv_q4_gemv_m2, 5, @sizeOf(PcGemvM2)),     // 1
        makeSpv(&spv_p953_ptq, 3, @sizeOf(PcGemv)),         // 2
        makeSpv(&spv_p953_ptq_m2, 3, @sizeOf(PcGemvM2)),    // 3
        makeSpv(&spv_4p1_u2_alu, 4, @sizeOf(PcGemv)),       // 4
        makeSpv(&spv_4p1_u2_alu_m2, 4, @sizeOf(PcGemvM2)),  // 5
        makeSpv(&spv_5b_u4_4r_alu, 4, @sizeOf(PcGemv)),     // 6
        makeSpv(&spv_5b_u4_4r_alu_m2, 4, @sizeOf(PcGemvM2)),// 7
        makeSpv(&spv_5b_u4_4r_slut, 4, @sizeOf(PcGemv)),    // 8
        makeSpv(&spv_5b_u4_4r_slut_m2, 4, @sizeOf(PcGemvM2)),// 9
        makeSpv(&spv_5b_u4_8r_alu, 4, @sizeOf(PcGemv)),     // 10
        makeSpv(&spv_5b_u4_8r_alu_m2, 4, @sizeOf(PcGemvM2)),// 11
        makeSpv(&spv_5b_u4_8r_slut, 4, @sizeOf(PcGemv)),    // 12
        makeSpv(&spv_5b_u4_8r_slut_m2, 4, @sizeOf(PcGemvM2)),// 13
        makeSpv(&spv_5b_u4_8r_clut, 4, @sizeOf(PcGemv)),    // 14
        makeSpv(&spv_5b_u4_8r_clut_m2, 4, @sizeOf(PcGemvM2)),// 15
    };

    const vk = c.tf_vk_l0_open(&pipes, pipes.len) orelse {
        std.debug.print("p953_bench: tf_vk_l0_open failed\n", .{});
        return error.VkOpenFailed;
    };
    defer c.tf_vk_l0_close(vk);

    const ptq_w_bytes: usize = @as(usize, N) * NB * 84;
    const row5_bytes: usize = ((@as(usize, K) / 2 + @as(usize, K) / 8 + @as(usize, K) / 128) + 15) & ~@as(usize, 15);
    const p5_w_bytes: usize = @as(usize, N) * row5_bytes;
    const q4_w_bytes: usize = (@as(usize, N) * K) / 2;
    const q4_g_bytes: usize = ((@as(usize, N) * K) / 64) * 2;

    const cands = [_]Cand{
        .{ .name = "p953_ptq",         .pipe_m1 = 2,  .pipe_m2 = 3,  .rows_per_wg = 8, .layout = .ptq,  .w_bytes = ptq_w_bytes },
        .{ .name = "4p1_u2_8r_alu",    .pipe_m1 = 4,  .pipe_m2 = 5,  .rows_per_wg = 8, .layout = .p4p1, .w_bytes = p5_w_bytes },
        .{ .name = "5b_u4_4r_alu",     .pipe_m1 = 6,  .pipe_m2 = 7,  .rows_per_wg = 4, .layout = .p5b,  .w_bytes = p5_w_bytes },
        .{ .name = "5b_u4_4r_slut",    .pipe_m1 = 8,  .pipe_m2 = 9,  .rows_per_wg = 4, .layout = .p5b,  .w_bytes = p5_w_bytes },
        .{ .name = "5b_u4_8r_alu",     .pipe_m1 = 10, .pipe_m2 = 11, .rows_per_wg = 8, .layout = .p5b,  .w_bytes = p5_w_bytes },
        .{ .name = "5b_u4_8r_slut",    .pipe_m1 = 12, .pipe_m2 = 13, .rows_per_wg = 8, .layout = .p5b,  .w_bytes = p5_w_bytes },
        .{ .name = "5b_u4_8r_clut",    .pipe_m1 = 14, .pipe_m2 = 15, .rows_per_wg = 8, .layout = .p5b,  .w_bytes = p5_w_bytes },
    };

    const b_x_f32 = try Buf.alloc(vk, 2 * @as(usize, K) * 4);
    const b_x_bf16 = try Buf.alloc(vk, 2 * @as(usize, K) * 2);
    const b_y_p953 = try Buf.alloc(vk, 2 * @as(usize, N) * 2);
    const b_y_q4 = try Buf.alloc(vk, 2 * @as(usize, N) * 2);

    var ptq_w: [MAX_RING]Buf = undefined;
    var p4p1_w: [MAX_RING]Buf = undefined;
    var p5b_w: [MAX_RING]Buf = undefined;
    var q4_w: [MAX_RING]Buf = undefined;
    var q4_s: [MAX_RING]Buf = undefined;
    var q4_b: [MAX_RING]Buf = undefined;
    var ring: usize = 0;
    for (0..want_ring) |r| {
        ptq_w[r] = Buf.alloc(vk, ptq_w_bytes) catch break;
        p4p1_w[r] = Buf.alloc(vk, p5_w_bytes) catch break;
        p5b_w[r] = Buf.alloc(vk, p5_w_bytes) catch break;
        q4_w[r] = Buf.alloc(vk, q4_w_bytes) catch break;
        q4_s[r] = Buf.alloc(vk, q4_g_bytes) catch break;
        q4_b[r] = Buf.alloc(vk, q4_g_bytes) catch break;
        ring = r + 1;
    }
    if (ring == 0) return error.VkAllocFailed;

    var prng = std.Random.DefaultPrng.init(0x9530_2026_1222);
    const rand = prng.random();

    const xf = b_x_f32.asF32();
    const xb = b_x_bf16.asU16();
    for (0..2 * K) |i| {
        const v: f32 = (rand.float(f32) * 2.0 - 1.0) * 1.5;
        xf[i] = v;
        xb[i] = f32ToBf16(v);
    }

    const cpu_f64_bf16 = try std.heap.c_allocator.alloc(u16, 2 * N);
    defer std.heap.c_allocator.free(cpu_f64_bf16);

    const ptq0_bytes = ptq_w[0].ptr[0..ptq_w_bytes];
    const p4p10_bytes = p4p1_w[0].ptr[0..p5_w_bytes];
    const p5b0_bytes = p5b_w[0].ptr[0..p5_w_bytes];
    var row_vals: [K]i8 = undefined;
    var row_scales: [NG]u16 = undefined;
    var t0_arr: [128]u8 = undefined;
    var t1_arr: [128]u8 = undefined;
    var t2_arr: [128]u8 = undefined;

    for (0..N) |row| {
        var sum0_f64: f64 = 0.0;
        var sum1_f64: f64 = 0.0;

        for (0..NB) |blk| {
            var s_bits: u16 = undefined;
            if ((blk & 1) == 0) {
                const sf: f16 = @floatCast(0.005 + rand.float(f32) * 0.035);
                s_bits = @bitCast(sf);
                row_scales[blk >> 1] = s_bits;
            } else {
                s_bits = row_scales[blk >> 1];
            }
            const s_f32: f32 = @floatCast(@as(f16, @bitCast(s_bits)));

            for (0..128) |i| {
                t0_arr[i] = rand.uintLessThan(u8, 3);
                t1_arr[i] = rand.uintLessThan(u8, 3);
                t2_arr[i] = rand.uintLessThan(u8, 3);
                const wi_i: i32 = 9 * (@as(i32, t0_arr[i]) - 1) +
                    5 * (@as(i32, t1_arr[i]) - 1) +
                    3 * (@as(i32, t2_arr[i]) - 1);
                row_vals[blk * 128 + i] = @intCast(wi_i);
                const x0v = xf[blk * 128 + i];
                const x1v = xf[K + blk * 128 + i];
                sum0_f64 += (@as(f64, @floatFromInt(wi_i)) * @as(f64, s_f32)) * @as(f64, x0v);
                sum1_f64 += (@as(f64, @floatFromInt(wi_i)) * @as(f64, s_f32)) * @as(f64, x1v);
            }
            const blk_off = (row * NB + blk) * 84;
            encodePtqPlane128(&t0_arr, s_bits, ptq0_bytes[blk_off..][0..28]);
            encodePtqPlane128(&t1_arr, 0, ptq0_bytes[blk_off + 28 ..][0..28]);
            encodePtqPlane128(&t2_arr, 0, ptq0_bytes[blk_off + 56 ..][0..28]);
        }
        pack4p1Row(&row_vals, &row_scales, p4p10_bytes[row * row5_bytes ..][0..row5_bytes]);
        pack5bRow(&row_vals, &row_scales, p5b0_bytes[row * row5_bytes ..][0..row5_bytes]);
        cpu_f64_bf16[row] = f32ToBf16(@floatCast(sum0_f64));
        cpu_f64_bf16[N + row] = f32ToBf16(@floatCast(sum1_f64));
    }

    rand.bytes(q4_w[0].ptr[0..q4_w_bytes]);
    const q4s0 = q4_s[0].asU16();
    const q4b0 = q4_b[0].asU16();
    for (0..q4s0.len) |i| {
        q4s0[i] = f32ToBf16(0.01);
        q4b0[i] = f32ToBf16(-0.07);
    }
    for (1..ring) |r| {
        @memcpy(ptq_w[r].ptr[0..ptq_w_bytes], ptq0_bytes);
        @memcpy(p4p1_w[r].ptr[0..p5_w_bytes], p4p10_bytes);
        @memcpy(p5b_w[r].ptr[0..p5_w_bytes], p5b0_bytes);
        @memcpy(q4_w[r].ptr[0..q4_w_bytes], q4_w[0].ptr[0..q4_w_bytes]);
        @memcpy(q4_s[r].ptr[0..q4_g_bytes], q4_s[0].ptr[0..q4_g_bytes]);
        @memcpy(q4_b[r].ptr[0..q4_g_bytes], q4_b[0].ptr[0..q4_g_bytes]);
    }

    var s_q4_m1: [MAX_RING]i32 = undefined;
    var s_q4_m2: [MAX_RING]i32 = undefined;
    var s_cand_m1: [cands.len][MAX_RING]i32 = undefined;
    var s_cand_m2: [cands.len][MAX_RING]i32 = undefined;
    for (0..ring) |r| {
        s_q4_m1[r] = c.tf_vk_l0_make_set(vk, 0, &[_]i32{ b_x_bf16.id, q4_w[r].id, q4_s[r].id, q4_b[r].id, b_y_q4.id }, 5);
        s_q4_m2[r] = c.tf_vk_l0_make_set(vk, 1, &[_]i32{ b_x_bf16.id, q4_w[r].id, q4_s[r].id, q4_b[r].id, b_y_q4.id }, 5);
        for (cands, 0..) |cand, ci| {
            switch (cand.layout) {
                .ptq => {
                    s_cand_m1[ci][r] = c.tf_vk_l0_make_set(vk, cand.pipe_m1, &[_]i32{ b_x_f32.id, ptq_w[r].id, b_y_p953.id }, 3);
                    s_cand_m2[ci][r] = c.tf_vk_l0_make_set(vk, cand.pipe_m2, &[_]i32{ b_x_f32.id, ptq_w[r].id, b_y_p953.id }, 3);
                },
                .p4p1 => {
                    s_cand_m1[ci][r] = c.tf_vk_l0_make_set(vk, cand.pipe_m1, &[_]i32{ b_x_f32.id, p4p1_w[r].id, p4p1_w[r].id, b_y_p953.id }, 4);
                    s_cand_m2[ci][r] = c.tf_vk_l0_make_set(vk, cand.pipe_m2, &[_]i32{ b_x_f32.id, p4p1_w[r].id, p4p1_w[r].id, b_y_p953.id }, 4);
                },
                .p5b => {
                    s_cand_m1[ci][r] = c.tf_vk_l0_make_set(vk, cand.pipe_m1, &[_]i32{ b_x_f32.id, p5b_w[r].id, p5b_w[r].id, b_y_p953.id }, 4);
                    s_cand_m2[ci][r] = c.tf_vk_l0_make_set(vk, cand.pipe_m2, &[_]i32{ b_x_f32.id, p5b_w[r].id, p5b_w[r].id, b_y_p953.id }, 4);
                },
            }
        }
    }

    const pc_m1: PcGemv = .{ .n = N, .k = K, .out_offset = 0, .act_mode = 0, .streams = 4 };
    const pc_m2: PcGemvM2 = .{ .n = N, .k = K, .out_offset = 0, .act_mode = 0, .streams = 4, .y_stride = N };
    const gx_q4: u32 = (N + 7) / 8;

    std.debug.print("P953 Tuned Microbenchmark (N={d}, K={d}, warmup={d}, iters={d}, ring={d})\n", .{ N, K, WARMUP, ITERS, ring });
    for (cands, 0..) |cand, ci| {
        const gx = (N + cand.rows_per_wg - 1) / cand.rows_per_wg;
        const c1 = try checkOne(vk, cand.pipe_m1, s_cand_m1[ci][0], &pc_m1, @sizeOf(PcGemv), gx, b_y_p953, cpu_f64_bf16, N);
        const c2 = try checkOne(vk, cand.pipe_m2, s_cand_m2[ci][0], &pc_m2, @sizeOf(PcGemvM2), gx, b_y_p953, cpu_f64_bf16, 2 * N);
        std.debug.print("CHECK {s:<15}: M1 diffs={d:4}/{d} max_ulp={d} | M2 diffs={d:4}/{d} max_ulp={d}\n", .{
            cand.name, c1.diffs, N, c1.max_ulp, c2.diffs, 2 * N, c2.max_ulp,
        });
        if (c1.max_ulp > 1 or c2.max_ulp > 1) {
            std.debug.print("FAIL: {s} exceeded 1 BF16 ULP!\n", .{cand.name});
            return error.CheckFailed;
        }
    }

    const bytes_q4_m1: f64 = @floatFromInt(q4_w_bytes + 2 * q4_g_bytes + K * 2 + N * 2);
    const bytes_q4_m2: f64 = @floatFromInt(q4_w_bytes + 2 * q4_g_bytes + 2 * K * 2 + 2 * N * 2);

    const modes = [_]struct { label: []const u8, r: usize }{
        .{ .label = "Single-matrix (L2/SLC-warm)", .r = 1 },
        .{ .label = "DRAM-streaming ring", .r = ring },
    };

    for (modes) |mode| {
        if (mode.r == 1 and ring == 1 and std.mem.eql(u8, mode.label, "DRAM-streaming ring")) continue;
        std.debug.print("\n=== {s} (ring={d}, {d} calls) ===\n", .{ mode.label, mode.r, ITERS });
        const q4_m1 = try runBench(vk, 0, s_q4_m1[0..mode.r], &pc_m1, @sizeOf(PcGemv), gx_q4, WARMUP, ITERS);
        const q4_m2 = try runBench(vk, 1, s_q4_m2[0..mode.r], &pc_m2, @sizeOf(PcGemvM2), gx_q4, WARMUP, ITERS);

        std.debug.print("M=1 | {s:<15} | {d:7.2} us | {d:6.2} GB/s | {d:.3} MB | 1.000x (bytes 1.000x)\n", .{
            "q4_gemv", q4_m1.gpu_us, (bytes_q4_m1 / 1e3) / q4_m1.gpu_us, bytes_q4_m1 / 1e6,
        });
        for (cands, 0..) |cand, ci| {
            const gx = (N + cand.rows_per_wg - 1) / cand.rows_per_wg;
            const bm = try runBench(vk, cand.pipe_m1, s_cand_m1[ci][0..mode.r], &pc_m1, @sizeOf(PcGemv), gx, WARMUP, ITERS);
            const b_m1: f64 = @floatFromInt(cand.w_bytes + K * 4 + N * 2);
            std.debug.print("M=1 | {s:<15} | {d:7.2} us | {d:6.2} GB/s | {d:.3} MB | {d:.3}x (bytes {d:.3}x)\n", .{
                cand.name, bm.gpu_us, (b_m1 / 1e3) / bm.gpu_us, b_m1 / 1e6, bm.gpu_us / q4_m1.gpu_us, b_m1 / bytes_q4_m1,
            });
        }

        std.debug.print("M=2 | {s:<15} | {d:7.2} us | {d:6.2} GB/s | {d:.3} MB | 1.000x (bytes 1.000x)\n", .{
            "q4_gemv_m2", q4_m2.gpu_us, (bytes_q4_m2 / 1e3) / q4_m2.gpu_us, bytes_q4_m2 / 1e6,
        });
        for (cands, 0..) |cand, ci| {
            const gx = (N + cand.rows_per_wg - 1) / cand.rows_per_wg;
            const bm = try runBench(vk, cand.pipe_m2, s_cand_m2[ci][0..mode.r], &pc_m2, @sizeOf(PcGemvM2), gx, WARMUP, ITERS);
            const b_m2: f64 = @floatFromInt(cand.w_bytes + 2 * K * 4 + 2 * N * 2);
            std.debug.print("M=2 | {s:<15} | {d:7.2} us | {d:6.2} GB/s | {d:.3} MB | {d:.3}x (bytes {d:.3}x)\n", .{
                cand.name, bm.gpu_us, (b_m2 / 1e3) / bm.gpu_us, b_m2 / 1e6, bm.gpu_us / q4_m2.gpu_us, b_m2 / bytes_q4_m2,
            });
        }
    }
}
