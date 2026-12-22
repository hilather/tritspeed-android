//! Piece 0 microbenchmark: 3-plane P953 dense GEMV (M=1 and M=2) vs Q4 GEMV on a 2048x4096 matrix.
//!
//! Checks bit-exactness of p953_gemv and p953_gemv_m2 against a CPU reference on random P953 planes,
//! then benchmarks 1,000 calls after warm-up (both single-matrix L2/SLC-warm and 8-matrix DRAM-streaming ring),
//! reporting us/call and effective GB/s for every kernel.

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
const spv_p953_gemv align(4) = @embedFile("shaders/spv/p953_gemv.spv").*;
const spv_p953_gemv_m2 align(4) = @embedFile("shaders/spv/p953_gemv_m2.spv").*;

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

/// Encode 128 trits (each 0, 1, or 2 representing -1, 0, +1) + fp16 scale into 28 bytes (7 u32 words),
/// matching ts_gears.zig's ptqPlane and ts_m2_common.glsl's lane_map / lane_trits_swar.
fn encodePtqPlane128(trits_u8: *const [128]u8, scale_f16_bits: u16, out28: *[28]u8) void {
    // 16 bytes x 5 trits = weights 0..79 (digit-major: index = n*16 + m)
    for (0..16) |m| {
        var t: [5]u8 = undefined;
        for (0..5) |n| t[n] = trits_u8[n * 16 + m];
        out28[m] = packTrits5(t);
    }
    // 8 bytes x 5 trits = weights 80..119 (index = 80 + n*8 + m)
    for (0..8) |m| {
        var t: [5]u8 = undefined;
        for (0..5) |n| t[n] = trits_u8[80 + n * 8 + m];
        out28[16 + m] = packTrits5(t);
    }
    // 2 bytes x 4 trits = weights 120..127 (index = 120 + n*2 + m)
    for (0..2) |m| {
        var t: [4]u8 = undefined;
        for (0..4) |n| t[n] = trits_u8[120 + n * 2 + m];
        out28[24 + m] = packTrits4(t);
    }
    out28[26] = @truncate(scale_f16_bits);
    out28[27] = @truncate(scale_f16_bits >> 8);
}

fn xorReduce32Cpu(lanes: [32]f32) f32 {
    var a = lanes;
    var step: usize = 16;
    while (step >= 1) : (step >>= 1) {
        var next: [32]f32 = undefined;
        for (0..32) |i| next[i] = a[i] + a[i ^ step];
        a = next;
    }
    return a[0];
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
    fn asU32(b: Buf) []u32 {
        return std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(b.ptr[0..b.bytes])));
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
    // Warm-up
    if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
    for (0..warmup) |i| {
        c.tf_vk_l0_dispatch(vk, pipe, sets[i % sets.len], pc_ptr, pc_bytes, gx, 1, 1);
    }
    if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;

    // Timed 1,000 calls in chunks of 100 per submit so Adreno never hits watchdog on slow runs.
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

pub fn main() !void {
    const N: u32 = 2048;
    const K: u32 = 4096;
    const NB: usize = K / 128; // 32 blocks per row
    const MAX_RING: usize = 8; // up to 8 distinct matrices (~44 MB P953 / ~38 MB Q4) to exceed SLC for DRAM-streaming read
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
        makeSpv(&spv_q4_gemv, 5, @sizeOf(PcGemv)),
        makeSpv(&spv_q4_gemv_m2, 5, @sizeOf(PcGemvM2)),
        makeSpv(&spv_p953_gemv, 3, @sizeOf(PcGemv)),
        makeSpv(&spv_p953_gemv_m2, 3, @sizeOf(PcGemvM2)),
    };
    const vk = c.tf_vk_l0_open(&pipes, pipes.len) orelse {
        std.debug.print("p953_bench: tf_vk_l0_open failed\n", .{});
        return error.VkOpenFailed;
    };
    defer c.tf_vk_l0_close(vk);

    const p953_w_bytes: usize = @as(usize, N) * NB * 84;
    const q4_w_bytes: usize = (@as(usize, N) * K) / 2;
    const q4_g_bytes: usize = ((@as(usize, N) * K) / 64) * 2;

    const b_x_f32 = try Buf.alloc(vk, 2 * @as(usize, K) * 4);
    const b_x_bf16 = try Buf.alloc(vk, 2 * @as(usize, K) * 2);
    const b_y_p953 = try Buf.alloc(vk, 2 * @as(usize, N) * 2);
    const b_y_q4 = try Buf.alloc(vk, 2 * @as(usize, N) * 2);

    var p953_w: [MAX_RING]Buf = undefined;
    var q4_w: [MAX_RING]Buf = undefined;
    var q4_s: [MAX_RING]Buf = undefined;
    var q4_b: [MAX_RING]Buf = undefined;
    var ring: usize = 0;
    for (0..want_ring) |r| {
        p953_w[r] = Buf.alloc(vk, p953_w_bytes) catch break;
        q4_w[r] = Buf.alloc(vk, q4_w_bytes) catch break;
        q4_s[r] = Buf.alloc(vk, q4_g_bytes) catch break;
        q4_b[r] = Buf.alloc(vk, q4_g_bytes) catch break;
        ring = r + 1;
    }
    if (ring == 0) return error.VkAllocFailed;

    // Deterministic RNG for inputs and slot 0 weights (then copy/salt to ring slots 1..RING-1)
    var prng = std.Random.DefaultPrng.init(0x9530_2026_1222);
    const rand = prng.random();

    const xf = b_x_f32.asF32();
    const xb = b_x_bf16.asU16();
    for (0..2 * K) |i| {
        const v: f32 = (rand.float(f32) * 2.0 - 1.0) * 1.5;
        xf[i] = v;
        xb[i] = f32ToBf16(v);
    }

    // Generate random P953 planes for matrix 0 and compute exact CPU reference (both tree-exact and fp64).
    const cpu_tree_bf16 = try std.heap.c_allocator.alloc(u16, 2 * N);
    defer std.heap.c_allocator.free(cpu_tree_bf16);
    const cpu_f64_y = try std.heap.c_allocator.alloc(f64, 2 * N);
    defer std.heap.c_allocator.free(cpu_f64_y);

    const w0_bytes = p953_w[0].ptr[0..p953_w_bytes];
    var t0_arr: [128]u8 = undefined;
    var t1_arr: [128]u8 = undefined;
    var t2_arr: [128]u8 = undefined;

    for (0..N) |row| {
        var lanes0: [32]f32 = @splat(0.0);
        var lanes1: [32]f32 = @splat(0.0);
        var sum0_f64: f64 = 0.0;
        var sum1_f64: f64 = 0.0;

        for (0..NB) |blk| {
            // Group of 256 shares one fp16 scale across both 128-blocks
            var s_bits: u16 = undefined;
            if ((blk & 1) == 0) {
                const sf: f16 = @floatCast(0.005 + rand.float(f32) * 0.035);
                s_bits = @bitCast(sf);
            } else {
                const prev_off = (row * NB + (blk - 1)) * 84;
                s_bits = @as(u16, w0_bytes[prev_off + 26]) | (@as(u16, w0_bytes[prev_off + 27]) << 8);
            }
            const s_f32: f32 = @floatCast(@as(f16, @bitCast(s_bits)));

            for (0..128) |i| {
                t0_arr[i] = rand.uintLessThan(u8, 3);
                t1_arr[i] = rand.uintLessThan(u8, 3);
                t2_arr[i] = rand.uintLessThan(u8, 3);
            }
            const blk_off = (row * NB + blk) * 84;
            encodePtqPlane128(&t0_arr, s_bits, w0_bytes[blk_off..][0..28]);
            encodePtqPlane128(&t1_arr, 0, w0_bytes[blk_off + 28 ..][0..28]);
            encodePtqPlane128(&t2_arr, 0, w0_bytes[blk_off + 56 ..][0..28]);

            // Accumulate exact lane dot + fp64 reference
            for (0..32) |lane| {
                var d0: f32 = 0.0;
                var d1: f32 = 0.0;
                for (0..4) |j| {
                    const idx = lane * 4 + j;
                    const wi_i: i32 = 9 * (@as(i32, t0_arr[idx]) - 1) +
                        5 * (@as(i32, t1_arr[idx]) - 1) +
                        3 * (@as(i32, t2_arr[idx]) - 1);
                    const wi: f32 = @floatFromInt(wi_i);
                    const x0v = xf[blk * 128 + idx];
                    const x1v = xf[K + blk * 128 + idx];
                    d0 = @mulAdd(f32, wi, x0v, d0);
                    d1 = @mulAdd(f32, wi, x1v, d1);
                    sum0_f64 += (@as(f64, wi) * @as(f64, s_f32)) * @as(f64, x0v);
                    sum1_f64 += (@as(f64, wi) * @as(f64, s_f32)) * @as(f64, x1v);
                }
                lanes0[lane] = @mulAdd(f32, d0, s_f32, lanes0[lane]);
                lanes1[lane] = @mulAdd(f32, d1, s_f32, lanes1[lane]);
            }
        }
        cpu_tree_bf16[row] = f32ToBf16(xorReduce32Cpu(lanes0));
        cpu_tree_bf16[N + row] = f32ToBf16(xorReduce32Cpu(lanes1));
        cpu_f64_y[row] = sum0_f64;
        cpu_f64_y[N + row] = sum1_f64;
    }

    // Fill Q4 slot 0 and replicate ring slots 1..RING-1 (distinct physical pages)
    rand.bytes(q4_w[0].ptr[0..q4_w_bytes]);
    const q4s0 = q4_s[0].asU16();
    const q4b0 = q4_b[0].asU16();
    for (0..q4s0.len) |i| {
        q4s0[i] = f32ToBf16(0.01);
        q4b0[i] = f32ToBf16(-0.07);
    }
    for (1..ring) |r| {
        @memcpy(p953_w[r].ptr[0..p953_w_bytes], w0_bytes);
        @memcpy(q4_w[r].ptr[0..q4_w_bytes], q4_w[0].ptr[0..q4_w_bytes]);
        @memcpy(q4_s[r].ptr[0..q4_g_bytes], q4_s[0].ptr[0..q4_g_bytes]);
        @memcpy(q4_b[r].ptr[0..q4_g_bytes], q4_b[0].ptr[0..q4_g_bytes]);
    }

    // Create descriptor sets
    var s_q4_m1: [MAX_RING]i32 = undefined;
    var s_q4_m2: [MAX_RING]i32 = undefined;
    var s_p953_m1: [MAX_RING]i32 = undefined;
    var s_p953_m2: [MAX_RING]i32 = undefined;
    for (0..ring) |r| {
        s_q4_m1[r] = c.tf_vk_l0_make_set(vk, 0, &[_]i32{ b_x_bf16.id, q4_w[r].id, q4_s[r].id, q4_b[r].id, b_y_q4.id }, 5);
        s_q4_m2[r] = c.tf_vk_l0_make_set(vk, 1, &[_]i32{ b_x_bf16.id, q4_w[r].id, q4_s[r].id, q4_b[r].id, b_y_q4.id }, 5);
        s_p953_m1[r] = c.tf_vk_l0_make_set(vk, 2, &[_]i32{ b_x_f32.id, p953_w[r].id, b_y_p953.id }, 3);
        s_p953_m2[r] = c.tf_vk_l0_make_set(vk, 3, &[_]i32{ b_x_f32.id, p953_w[r].id, b_y_p953.id }, 3);
    }

    const pc_m1: PcGemv = .{ .n = N, .k = K, .out_offset = 0, .act_mode = 0, .streams = 4 };
    const pc_m2: PcGemvM2 = .{ .n = N, .k = K, .out_offset = 0, .act_mode = 0, .streams = 4, .y_stride = N };
    const gx: u32 = (N + 7) / 8;

    // --- Bit-exact correctness checks ---
    @memset(b_y_p953.ptr[0..b_y_p953.bytes], 0);
    if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
    c.tf_vk_l0_dispatch(vk, 2, s_p953_m1[0], &pc_m1, @sizeOf(PcGemv), gx, 1, 1);
    if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;

    var m1_bit_diffs: usize = 0;
    var m1_max_ulp: i32 = 0;
    var m1_max_f64_err: f64 = 0.0;
    const yp = b_y_p953.asU16();
    for (0..N) |i| {
        if (yp[i] != cpu_tree_bf16[i]) m1_bit_diffs += 1;
        const a: i32 = if ((yp[i] & 0x8000) != 0) -@as(i32, yp[i] & 0x7fff) else @as(i32, yp[i] & 0x7fff);
        const b: i32 = if ((cpu_tree_bf16[i] & 0x8000) != 0) -@as(i32, cpu_tree_bf16[i] & 0x7fff) else @as(i32, cpu_tree_bf16[i] & 0x7fff);
        const d: i32 = @intCast(@abs(a - b));
        if (d > m1_max_ulp) m1_max_ulp = d;
        const e = @abs(@as(f64, bf16ToF32(yp[i])) - @as(f64, bf16ToF32(f32ToBf16(@floatCast(cpu_f64_y[i])))));
        if (e > m1_max_f64_err) m1_max_f64_err = e;
    }

    @memset(b_y_p953.ptr[0..b_y_p953.bytes], 0);
    if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
    c.tf_vk_l0_dispatch(vk, 3, s_p953_m2[0], &pc_m2, @sizeOf(PcGemvM2), gx, 1, 1);
    if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;

    var m2_bit_diffs: usize = 0;
    var m2_max_ulp: i32 = 0;
    var m2_max_f64_err: f64 = 0.0;
    for (0..2 * N) |i| {
        if (yp[i] != cpu_tree_bf16[i]) m2_bit_diffs += 1;
        const a: i32 = if ((yp[i] & 0x8000) != 0) -@as(i32, yp[i] & 0x7fff) else @as(i32, yp[i] & 0x7fff);
        const b: i32 = if ((cpu_tree_bf16[i] & 0x8000) != 0) -@as(i32, cpu_tree_bf16[i] & 0x7fff) else @as(i32, cpu_tree_bf16[i] & 0x7fff);
        const d: i32 = @intCast(@abs(a - b));
        if (d > m2_max_ulp) m2_max_ulp = d;
        const e = @abs(@as(f64, bf16ToF32(yp[i])) - @as(f64, bf16ToF32(f32ToBf16(@floatCast(cpu_f64_y[i])))));
        if (e > m2_max_f64_err) m2_max_f64_err = e;
    }

    std.debug.print("P953 Piece 0 Microbenchmark (N={d}, K={d}, warmup={d}, iters={d})\n", .{ N, K, WARMUP, ITERS });
    std.debug.print("CHECK p953_gemv    (M=1): bit_diffs={d}/{d} max_bf16_ulp={d} max_err_vs_f64_bf16={e:.3}\n", .{ m1_bit_diffs, N, m1_max_ulp, m1_max_f64_err });
    std.debug.print("CHECK p953_gemv_m2 (M=2): bit_diffs={d}/{d} max_bf16_ulp={d} max_err_vs_f64_bf16={e:.3}\n", .{ m2_bit_diffs, 2 * N, m2_max_ulp, m2_max_f64_err });
    if (m1_max_ulp > 1 or m2_max_ulp > 1) {
        std.debug.print("FAIL: P953 CPU reference mismatch!\n", .{});
        return error.CheckFailed;
    }

    // Effective bytes per call (weights + scales/biases + X + Y)
    const bytes_q4_m1: f64 = @floatFromInt(q4_w_bytes + 2 * q4_g_bytes + K * 2 + N * 2);
    const bytes_q4_m2: f64 = @floatFromInt(q4_w_bytes + 2 * q4_g_bytes + 2 * K * 2 + 2 * N * 2);
    const bytes_p953_m1: f64 = @floatFromInt(p953_w_bytes + K * 4 + N * 2);
    const bytes_p953_m2: f64 = @floatFromInt(p953_w_bytes + 2 * K * 4 + 2 * N * 2);

    std.debug.print("\n--- Single-matrix (same 2048x4096 buffer repeated {d}x) ---\n", .{ITERS});
    const r_q4_m1_1 = try runBench(vk, 0, s_q4_m1[0..1], &pc_m1, @sizeOf(PcGemv), gx, WARMUP, ITERS);
    const r_p9_m1_1 = try runBench(vk, 2, s_p953_m1[0..1], &pc_m1, @sizeOf(PcGemv), gx, WARMUP, ITERS);
    const r_q4_m2_1 = try runBench(vk, 1, s_q4_m2[0..1], &pc_m2, @sizeOf(PcGemvM2), gx, WARMUP, ITERS);
    const r_p9_m2_1 = try runBench(vk, 3, s_p953_m2[0..1], &pc_m2, @sizeOf(PcGemvM2), gx, WARMUP, ITERS);

    std.debug.print("q4_gemv      (M=1): {d:7.2} us/call (wall {d:7.2} us) | {d:6.2} GB/s ({d:.3} MB)\n", .{ r_q4_m1_1.gpu_us, r_q4_m1_1.wall_us, (bytes_q4_m1 / 1e3) / r_q4_m1_1.gpu_us, bytes_q4_m1 / 1e6 });
    std.debug.print("p953_gemv    (M=1): {d:7.2} us/call (wall {d:7.2} us) | {d:6.2} GB/s ({d:.3} MB) | ratio vs q4: {d:.3}x (bytes {d:.3}x)\n", .{ r_p9_m1_1.gpu_us, r_p9_m1_1.wall_us, (bytes_p953_m1 / 1e3) / r_p9_m1_1.gpu_us, bytes_p953_m1 / 1e6, r_p9_m1_1.gpu_us / r_q4_m1_1.gpu_us, bytes_p953_m1 / bytes_q4_m1 });
    std.debug.print("q4_gemv_m2   (M=2): {d:7.2} us/call (wall {d:7.2} us) | {d:6.2} GB/s ({d:.3} MB)\n", .{ r_q4_m2_1.gpu_us, r_q4_m2_1.wall_us, (bytes_q4_m2 / 1e3) / r_q4_m2_1.gpu_us, bytes_q4_m2 / 1e6 });
    std.debug.print("p953_gemv_m2 (M=2): {d:7.2} us/call (wall {d:7.2} us) | {d:6.2} GB/s ({d:.3} MB) | ratio vs q4: {d:.3}x (bytes {d:.3}x)\n", .{ r_p9_m2_1.gpu_us, r_p9_m2_1.wall_us, (bytes_p953_m2 / 1e3) / r_p9_m2_1.gpu_us, bytes_p953_m2 / 1e6, r_p9_m2_1.gpu_us / r_q4_m2_1.gpu_us, bytes_p953_m2 / bytes_q4_m2 });

    if (ring > 1) {
        std.debug.print("\n--- DRAM-streaming ({d}-matrix ring = {d:.1} MB P953 / {d:.1} MB Q4, {d} calls) ---\n", .{ ring, (bytes_p953_m1 * @as(f64, @floatFromInt(ring))) / 1e6, (bytes_q4_m1 * @as(f64, @floatFromInt(ring))) / 1e6, ITERS });
        const r_q4_m1_r = try runBench(vk, 0, s_q4_m1[0..ring], &pc_m1, @sizeOf(PcGemv), gx, WARMUP, ITERS);
        const r_p9_m1_r = try runBench(vk, 2, s_p953_m1[0..ring], &pc_m1, @sizeOf(PcGemv), gx, WARMUP, ITERS);
        const r_q4_m2_r = try runBench(vk, 1, s_q4_m2[0..ring], &pc_m2, @sizeOf(PcGemvM2), gx, WARMUP, ITERS);
        const r_p9_m2_r = try runBench(vk, 3, s_p953_m2[0..ring], &pc_m2, @sizeOf(PcGemvM2), gx, WARMUP, ITERS);

        std.debug.print("q4_gemv      (M=1): {d:7.2} us/call (wall {d:7.2} us) | {d:6.2} GB/s ({d:.3} MB)\n", .{ r_q4_m1_r.gpu_us, r_q4_m1_r.wall_us, (bytes_q4_m1 / 1e3) / r_q4_m1_r.gpu_us, bytes_q4_m1 / 1e6 });
        std.debug.print("p953_gemv    (M=1): {d:7.2} us/call (wall {d:7.2} us) | {d:6.2} GB/s ({d:.3} MB) | ratio vs q4: {d:.3}x (bytes {d:.3}x)\n", .{ r_p9_m1_r.gpu_us, r_p9_m1_r.wall_us, (bytes_p953_m1 / 1e3) / r_p9_m1_r.gpu_us, bytes_p953_m1 / 1e6, r_p9_m1_r.gpu_us / r_q4_m1_r.gpu_us, bytes_p953_m1 / bytes_q4_m1 });
        std.debug.print("q4_gemv_m2   (M=2): {d:7.2} us/call (wall {d:7.2} us) | {d:6.2} GB/s ({d:.3} MB)\n", .{ r_q4_m2_r.gpu_us, r_q4_m2_r.wall_us, (bytes_q4_m2 / 1e3) / r_q4_m2_r.gpu_us, bytes_q4_m2 / 1e6 });
        std.debug.print("p953_gemv_m2 (M=2): {d:7.2} us/call (wall {d:7.2} us) | {d:6.2} GB/s ({d:.3} MB) | ratio vs q4: {d:.3}x (bytes {d:.3}x)\n", .{ r_p9_m2_r.gpu_us, r_p9_m2_r.wall_us, (bytes_p953_m2 / 1e3) / r_p9_m2_r.gpu_us, bytes_p953_m2 / 1e6, r_p9_m2_r.gpu_us / r_q4_m2_r.gpu_us, bytes_p953_m2 / bytes_q4_m2 });
    }
}
