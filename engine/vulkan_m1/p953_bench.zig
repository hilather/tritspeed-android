//! Piece 0 + Memory/Speed microbenchmark:
//!   - q4_gemv (4.50 bpw baseline, M=1 and M=2)
//!   - p953_5b (production 5b_u4_4r_alu, 5.0625 bpw, M=1 and M=2)
//!   - p953_5b_m2_fast (low-VGPR 2r/WG streamed-X int17 M=2)
//!   - p953_5b_m2_stream (low-VGPR 4r/WG streamed-X int17 M=2)
//!   - p953_gguf_b256 (base-3 3x52B+2B=158B/256w, 4.9375 bpw, -46.6 MB, M=1 and M=2)
//!
//! Checks GPU output against an fp64 CPU reference, then benchmarks 1,000 calls both L2-warm
//! (single matrix) and DRAM-streaming (ring=8) on 2048x4096.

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
const spv_p953_5b_m2_fast align(4) = @embedFile("shaders/spv/p953_5b_m2_fast.spv").*;
const spv_p953_5b_m2_stream align(4) = @embedFile("shaders/spv/p953_5b_m2_stream.spv").*;
const spv_p953_gguf_b256 align(4) = @embedFile("shaders/spv/p953_gguf_b256.spv").*;
const spv_p953_gguf_b256_m2 align(4) = @embedFile("shaders/spv/p953_gguf_b256_m2.spv").*;

const PcGemv = extern struct { n: u32, k: u32, out_offset: u32, act_mode: u32, streams: u32 };
const PcGemvM2 = extern struct { n: u32, k: u32, out_offset: u32, act_mode: u32, streams: u32, y_stride: u32 };

fn makeSpv(bytes: anytype, bindings: u32, pc_bytes: u32) c.TfVkSpv {
    return .{ .words = @ptrCast(@alignCast(bytes)), .byte_len = bytes.len, .binding_count = bindings, .pc_bytes = pc_bytes };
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

fn encode5bCode(v: i8) u32 {
    const enc: i32 = if (v == 17) 15 else if (v == -17) -15 else @as(i32, v);
    return @as(u32, @bitCast(enc)) & 31;
}

fn p953RowBytes(k: usize) usize {
    return (k / 2 + k / 8 + k / 128 + 15) & ~@as(usize, 15);
}

fn ggufB256RowBytes(k: usize) usize {
    return ((k / 256) * 158 + 15) & ~@as(usize, 15);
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

fn encodePlane256(trits_u8: *const [256]u8, out52: *[52]u8) void {
    // Half 0 (0..119) -> bytes 0..23; Half 1 (128..247) -> bytes 24..47; Tails -> bytes 48..51.
    for (0..2) |half| {
        const src = trits_u8[half * 128 ..][0..128];
        const dst_off = half * 24;
        for (0..16) |m| {
            var t: [5]u8 = undefined;
            for (0..5) |n| t[n] = src[n * 16 + m];
            out52[dst_off + m] = packTrits5(t);
        }
        for (0..8) |m| {
            var t: [5]u8 = undefined;
            for (0..5) |n| t[n] = src[80 + n * 8 + m];
            out52[dst_off + 16 + m] = packTrits5(t);
        }
        for (0..2) |m| {
            var t: [4]u8 = undefined;
            for (0..4) |n| t[n] = src[120 + n * 2 + m];
            out52[48 + half * 2 + m] = packTrits4(t);
        }
    }
}

fn packGgufB256Row(t0: []const u8, t1: []const u8, t2: []const u8, scales_f16: []const u16, row_out: []u8) void {
    const nb = t0.len / 256;
    for (0..nb) |blk| {
        const dst = row_out[blk * 156 ..][0..156];
        encodePlane256(t0[blk * 256 ..][0..256], dst[0..52]);
        encodePlane256(t1[blk * 256 ..][0..256], dst[52..104]);
        encodePlane256(t2[blk * 256 ..][0..256], dst[104..156]);
    }
    const sc_off = nb * 156;
    for (scales_f16, 0..) |sb, g| {
        row_out[sc_off + 2 * g] = @truncate(sb);
        row_out[sc_off + 2 * g + 1] = @truncate(sb >> 8);
    }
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
    const NG: usize = K / 256;
    const MAX_RING: usize = 8;
    const WARMUP: usize = 100;
    const ITERS: usize = 1000;

    const pipes = [_]c.TfVkSpv{
        makeSpv(&spv_q4_gemv, 5, @sizeOf(PcGemv)),               // 0
        makeSpv(&spv_q4_gemv_m2, 5, @sizeOf(PcGemvM2)),          // 1
        makeSpv(&spv_p953_gemv, 4, @sizeOf(PcGemv)),             // 2
        makeSpv(&spv_p953_gemv_m2, 4, @sizeOf(PcGemvM2)),        // 3
        makeSpv(&spv_p953_5b_m2_fast, 4, @sizeOf(PcGemvM2)),     // 4 (2r/WG streamed)
        makeSpv(&spv_p953_5b_m2_stream, 4, @sizeOf(PcGemvM2)),   // 5 (4r/WG streamed)
        makeSpv(&spv_p953_gguf_b256, 3, @sizeOf(PcGemv)),        // 6 (base-3 M=1)
        makeSpv(&spv_p953_gguf_b256_m2, 3, @sizeOf(PcGemvM2)),   // 7 (base-3 M=2)
    };
    const vk = c.tf_vk_l0_open(&pipes, pipes.len) orelse return error.VkOpenFailed;
    defer c.tf_vk_l0_close(vk);

    const a = std.heap.c_allocator;
    const q4_w_bytes: usize = @as(usize, N) * @as(usize, K) / 2;
    const q4_sb_bytes: usize = @as(usize, N) * (@as(usize, K) / 64) * 2;
    const q4_total_bytes: usize = q4_w_bytes + 2 * q4_sb_bytes;
    const p953_row_b: usize = p953RowBytes(K);
    const p953_bytes: usize = @as(usize, N) * p953_row_b;
    const gguf_row_b: usize = ggufB256RowBytes(K);
    const gguf_bytes: usize = @as(usize, N) * gguf_row_b;

    const b_x_bf16 = try Buf.alloc(vk, 2 * K * 2);
    const b_x_f32 = try Buf.alloc(vk, 2 * K * 4);
    const b_y = try Buf.alloc(vk, 2 * N * 2);

    var prng = std.Random.DefaultPrng.init(0x2026_0953_5000);
    const rng = prng.random();
    const x_bf = b_x_bf16.asU16();
    const x_f32 = b_x_f32.asF32();
    for (0..2 * K) |i| {
        const v: f32 = (rng.float(f32) * 2.0 - 1.0) * 1.5;
        const h = f32ToBf16(v);
        x_bf[i] = h;
        x_f32[i] = bf16ToF32(h);
    }

    const b_q4_w0 = try Buf.alloc(vk, q4_w_bytes);
    const b_q4_s0 = try Buf.alloc(vk, q4_sb_bytes);
    const b_q4_b0 = try Buf.alloc(vk, q4_sb_bytes);
    rng.bytes(b_q4_w0.ptr[0..q4_w_bytes]);
    for (b_q4_s0.asU16()) |*s| s.* = f32ToBf16(0.01 + rng.float(f32) * 0.04);
    for (b_q4_b0.asU16()) |*b| b.* = f32ToBf16(-0.15 + rng.float(f32) * 0.30);

    const b_p953_w0 = try Buf.alloc(vk, p953_bytes);
    const b_gguf_w0 = try Buf.alloc(vk, gguf_bytes);
    @memset(b_p953_w0.ptr[0..p953_bytes], 0);
    @memset(b_gguf_w0.ptr[0..gguf_bytes], 0);

    const ref_m1 = try a.alloc(u16, N);
    defer a.free(ref_m1);
    const ref_m2 = try a.alloc(u16, 2 * N);
    defer a.free(ref_m2);

    var row_vals: [K]i8 = undefined;
    var row_t0: [K]u8 = undefined;
    var row_t1: [K]u8 = undefined;
    var row_t2: [K]u8 = undefined;
    var row_scales: [NG]u16 = undefined;
    for (0..N) |row| {
        var acc0: f64 = 0.0;
        var acc1: f64 = 0.0;
        for (0..NG) |g| {
            const sf_f16: f16 = @floatCast(0.005 + rng.float(f32) * 0.035);
            row_scales[g] = @bitCast(sf_f16);
            const sf: f64 = @floatCast(sf_f16);
            for (0..256) |i| {
                const tr0: u8 = rng.uintLessThan(u8, 3);
                const tr1: u8 = rng.uintLessThan(u8, 3);
                const tr2: u8 = rng.uintLessThan(u8, 3);
                const t0: i32 = @as(i32, tr0) - 1;
                const t1: i32 = @as(i32, tr1) - 1;
                const t2: i32 = @as(i32, tr2) - 1;
                const v: i32 = 9 * t0 + 5 * t1 + 3 * t2;
                const col = g * 256 + i;
                row_vals[col] = @intCast(v);
                row_t0[col] = tr0;
                row_t1[col] = tr1;
                row_t2[col] = tr2;
                const w: f64 = @as(f64, @floatFromInt(v)) * sf;
                acc0 += w * @as(f64, x_f32[col]);
                acc1 += w * @as(f64, x_f32[K + col]);
            }
        }
        pack5bRow(&row_vals, &row_scales, b_p953_w0.ptr[row * p953_row_b ..][0..p953_row_b]);
        packGgufB256Row(&row_t0, &row_t1, &row_t2, &row_scales, b_gguf_w0.ptr[row * gguf_row_b ..][0..gguf_row_b]);
        ref_m1[row] = f32ToBf16(@floatCast(acc0));
        ref_m2[row] = f32ToBf16(@floatCast(acc0));
        ref_m2[N + row] = f32ToBf16(@floatCast(acc1));
    }

    const pc1: PcGemv = .{ .n = N, .k = K, .out_offset = 0, .act_mode = 0, .streams = 4 };
    const pc2: PcGemvM2 = .{ .n = N, .k = K, .out_offset = 0, .act_mode = 0, .streams = 4, .y_stride = N };

    const s_q4_m1 = c.tf_vk_l0_make_set(vk, 0, &[_]i32{ b_x_bf16.id, b_q4_w0.id, b_q4_s0.id, b_q4_b0.id, b_y.id }, 5);
    const s_q4_m2 = c.tf_vk_l0_make_set(vk, 1, &[_]i32{ b_x_bf16.id, b_q4_w0.id, b_q4_s0.id, b_q4_b0.id, b_y.id }, 5);
    const s_p9_m1 = c.tf_vk_l0_make_set(vk, 2, &[_]i32{ b_x_f32.id, b_p953_w0.id, b_p953_w0.id, b_y.id }, 4);
    const s_p9_m2 = c.tf_vk_l0_make_set(vk, 3, &[_]i32{ b_x_f32.id, b_p953_w0.id, b_p953_w0.id, b_y.id }, 4);
    const s_p9_m2f = c.tf_vk_l0_make_set(vk, 4, &[_]i32{ b_x_f32.id, b_p953_w0.id, b_p953_w0.id, b_y.id }, 4);
    const s_p9_m2s = c.tf_vk_l0_make_set(vk, 5, &[_]i32{ b_x_f32.id, b_p953_w0.id, b_p953_w0.id, b_y.id }, 4);
    const s_gg_m1 = c.tf_vk_l0_make_set(vk, 6, &[_]i32{ b_x_f32.id, b_gguf_w0.id, b_y.id }, 3);
    const s_gg_m2 = c.tf_vk_l0_make_set(vk, 7, &[_]i32{ b_x_f32.id, b_gguf_w0.id, b_y.id }, 3);

    const chk_p1 = try checkOne(vk, 2, s_p9_m1, &pc1, @sizeOf(PcGemv), N / 4, b_y, ref_m1, N);
    const chk_p2 = try checkOne(vk, 3, s_p9_m2, &pc2, @sizeOf(PcGemvM2), N / 4, b_y, ref_m2, 2 * N);
    const chk_p2f = try checkOne(vk, 4, s_p9_m2f, &pc2, @sizeOf(PcGemvM2), N / 2, b_y, ref_m2, 2 * N);
    const chk_p2s = try checkOne(vk, 5, s_p9_m2s, &pc2, @sizeOf(PcGemvM2), N / 4, b_y, ref_m2, 2 * N);
    const chk_g1 = try checkOne(vk, 6, s_gg_m1, &pc1, @sizeOf(PcGemv), N / 8, b_y, ref_m1, N);
    const chk_g2 = try checkOne(vk, 7, s_gg_m2, &pc2, @sizeOf(PcGemvM2), N / 8, b_y, ref_m2, 2 * N);

    std.debug.print(
        \\=== P953 5-bit vs Base-3 gguf_block256 vs Q4 Microbenchmark (N={d}, K={d}, {d} iters) ===
        \\Weights: q4={d} B ({d:.4} bpw), p953_5b={d} B ({d:.4} bpw, {d:.3}x q4), gguf_b256={d} B ({d:.4} bpw, {d:.3}x q4)
        \\CPU Checks (vs fp64 ref):
        \\  p953_5b    M=1: diffs={d}/{d} max_ulp={d} | M=2: diffs={d}/{d} max_ulp={d}
        \\  p953_5b_m2 fast(2r): diffs={d}/{d} max_ulp={d} | stream(4r): diffs={d}/{d} max_ulp={d}
        \\  gguf_b256  M=1: diffs={d}/{d} max_ulp={d} | M=2: diffs={d}/{d} max_ulp={d}
        \\
    , .{
        N, K, ITERS,
        q4_total_bytes, @as(f64, @floatFromInt(q4_total_bytes * 8)) / @as(f64, @floatFromInt(N * K)),
        p953_bytes, @as(f64, @floatFromInt(p953_bytes * 8)) / @as(f64, @floatFromInt(N * K)),
        @as(f64, @floatFromInt(p953_bytes)) / @as(f64, @floatFromInt(q4_total_bytes)),
        gguf_bytes, @as(f64, @floatFromInt(gguf_bytes * 8)) / @as(f64, @floatFromInt(N * K)),
        @as(f64, @floatFromInt(gguf_bytes)) / @as(f64, @floatFromInt(q4_total_bytes)),
        chk_p1.diffs, N, chk_p1.max_ulp, chk_p2.diffs, 2 * N, chk_p2.max_ulp,
        chk_p2f.diffs, 2 * N, chk_p2f.max_ulp, chk_p2s.diffs, 2 * N, chk_p2s.max_ulp,
        chk_g1.diffs, N, chk_g1.max_ulp, chk_g2.diffs, 2 * N, chk_g2.max_ulp,
    });
    if (chk_p1.max_ulp > 1 or chk_p2.max_ulp > 1 or chk_p2f.max_ulp > 1 or chk_p2s.max_ulp > 1 or chk_g1.max_ulp > 1 or chk_g2.max_ulp > 1)
        return error.CpuCheckFailed;

    const r_q4_m1 = try runBench(vk, 0, &.{s_q4_m1}, &pc1, @sizeOf(PcGemv), N / 8, WARMUP, ITERS);
    const r_q4_m2 = try runBench(vk, 1, &.{s_q4_m2}, &pc2, @sizeOf(PcGemvM2), N / 8, WARMUP, ITERS);
    const r_p9_m1 = try runBench(vk, 2, &.{s_p9_m1}, &pc1, @sizeOf(PcGemv), N / 4, WARMUP, ITERS);
    const r_p9_m2 = try runBench(vk, 3, &.{s_p9_m2}, &pc2, @sizeOf(PcGemvM2), N / 4, WARMUP, ITERS);
    const r_p9_m2f = try runBench(vk, 4, &.{s_p9_m2f}, &pc2, @sizeOf(PcGemvM2), N / 2, WARMUP, ITERS);
    const r_p9_m2s = try runBench(vk, 5, &.{s_p9_m2s}, &pc2, @sizeOf(PcGemvM2), N / 4, WARMUP, ITERS);
    const r_gg_m1 = try runBench(vk, 6, &.{s_gg_m1}, &pc1, @sizeOf(PcGemv), N / 8, WARMUP, ITERS);
    const r_gg_m2 = try runBench(vk, 7, &.{s_gg_m2}, &pc2, @sizeOf(PcGemvM2), N / 8, WARMUP, ITERS);

    std.debug.print(
        \\[L2-warm, 1 matrix]
        \\  q4_gemv          M=1: {d:6.1} us ({d:5.1} GB/s)            | M=2: {d:6.1} us ({d:5.1} GB/s)
        \\  p953_5b (prod)   M=1: {d:6.1} us ({d:5.1} GB/s, {d:.2}x q4) | M=2: {d:6.1} us ({d:5.1} GB/s, {d:.2}x q4)
        \\  p953_5b_m2_fast  (2r/WG stream+i17)                       | M=2: {d:6.1} us ({d:5.1} GB/s, {d:.2}x q4)
        \\  p953_5b_m2_strm  (4r/WG stream+i17)                       | M=2: {d:6.1} us ({d:5.1} GB/s, {d:.2}x q4)
        \\  p953_gguf_b256   M=1: {d:6.1} us ({d:5.1} GB/s, {d:.2}x q4) | M=2: {d:6.1} us ({d:5.1} GB/s, {d:.2}x q4)
        \\
    , .{
        r_q4_m1.gpu_us, @as(f64, @floatFromInt(q4_total_bytes)) / (r_q4_m1.gpu_us * 1e3),
        r_q4_m2.gpu_us, @as(f64, @floatFromInt(q4_total_bytes)) / (r_q4_m2.gpu_us * 1e3),
        r_p9_m1.gpu_us, @as(f64, @floatFromInt(p953_bytes)) / (r_p9_m1.gpu_us * 1e3), r_p9_m1.gpu_us / r_q4_m1.gpu_us,
        r_p9_m2.gpu_us, @as(f64, @floatFromInt(p953_bytes)) / (r_p9_m2.gpu_us * 1e3), r_p9_m2.gpu_us / r_q4_m2.gpu_us,
        r_p9_m2f.gpu_us, @as(f64, @floatFromInt(p953_bytes)) / (r_p9_m2f.gpu_us * 1e3), r_p9_m2f.gpu_us / r_q4_m2.gpu_us,
        r_p9_m2s.gpu_us, @as(f64, @floatFromInt(p953_bytes)) / (r_p9_m2s.gpu_us * 1e3), r_p9_m2s.gpu_us / r_q4_m2.gpu_us,
        r_gg_m1.gpu_us, @as(f64, @floatFromInt(gguf_bytes)) / (r_gg_m1.gpu_us * 1e3), r_gg_m1.gpu_us / r_q4_m1.gpu_us,
        r_gg_m2.gpu_us, @as(f64, @floatFromInt(gguf_bytes)) / (r_gg_m2.gpu_us * 1e3), r_gg_m2.gpu_us / r_q4_m2.gpu_us,
    });

    var q4_sets_m1: [MAX_RING]i32 = undefined;
    var q4_sets_m2: [MAX_RING]i32 = undefined;
    var p9_sets_m1: [MAX_RING]i32 = undefined;
    var p9_sets_m2: [MAX_RING]i32 = undefined;
    var p9_sets_m2f: [MAX_RING]i32 = undefined;
    var p9_sets_m2s: [MAX_RING]i32 = undefined;
    var gg_sets_m1: [MAX_RING]i32 = undefined;
    var gg_sets_m2: [MAX_RING]i32 = undefined;
    q4_sets_m1[0] = s_q4_m1; q4_sets_m2[0] = s_q4_m2;
    p9_sets_m1[0] = s_p9_m1; p9_sets_m2[0] = s_p9_m2;
    p9_sets_m2f[0] = s_p9_m2f; p9_sets_m2s[0] = s_p9_m2s;
    gg_sets_m1[0] = s_gg_m1; gg_sets_m2[0] = s_gg_m2;

    var ring: usize = 1;
    while (ring < MAX_RING) : (ring += 1) {
        const qw = Buf.alloc(vk, q4_w_bytes) catch break;
        const qs = Buf.alloc(vk, q4_sb_bytes) catch break;
        const qb = Buf.alloc(vk, q4_sb_bytes) catch break;
        const pw = Buf.alloc(vk, p953_bytes) catch break;
        const gw = Buf.alloc(vk, gguf_bytes) catch break;
        @memcpy(qw.ptr[0..q4_w_bytes], b_q4_w0.ptr[0..q4_w_bytes]);
        @memcpy(qs.ptr[0..q4_sb_bytes], b_q4_s0.ptr[0..q4_sb_bytes]);
        @memcpy(qb.ptr[0..q4_sb_bytes], b_q4_b0.ptr[0..q4_sb_bytes]);
        @memcpy(pw.ptr[0..p953_bytes], b_p953_w0.ptr[0..p953_bytes]);
        @memcpy(gw.ptr[0..gguf_bytes], b_gguf_w0.ptr[0..gguf_bytes]);
        q4_sets_m1[ring] = c.tf_vk_l0_make_set(vk, 0, &[_]i32{ b_x_bf16.id, qw.id, qs.id, qb.id, b_y.id }, 5);
        q4_sets_m2[ring] = c.tf_vk_l0_make_set(vk, 1, &[_]i32{ b_x_bf16.id, qw.id, qs.id, qb.id, b_y.id }, 5);
        p9_sets_m1[ring] = c.tf_vk_l0_make_set(vk, 2, &[_]i32{ b_x_f32.id, pw.id, pw.id, b_y.id }, 4);
        p9_sets_m2[ring] = c.tf_vk_l0_make_set(vk, 3, &[_]i32{ b_x_f32.id, pw.id, pw.id, b_y.id }, 4);
        p9_sets_m2f[ring] = c.tf_vk_l0_make_set(vk, 4, &[_]i32{ b_x_f32.id, pw.id, pw.id, b_y.id }, 4);
        p9_sets_m2s[ring] = c.tf_vk_l0_make_set(vk, 5, &[_]i32{ b_x_f32.id, pw.id, pw.id, b_y.id }, 4);
        gg_sets_m1[ring] = c.tf_vk_l0_make_set(vk, 6, &[_]i32{ b_x_f32.id, gw.id, b_y.id }, 3);
        gg_sets_m2[ring] = c.tf_vk_l0_make_set(vk, 7, &[_]i32{ b_x_f32.id, gw.id, b_y.id }, 3);
    }
    if (ring > 1) {
        const d_q4_m1 = try runBench(vk, 0, q4_sets_m1[0..ring], &pc1, @sizeOf(PcGemv), N / 8, WARMUP, ITERS);
        const d_q4_m2 = try runBench(vk, 1, q4_sets_m2[0..ring], &pc2, @sizeOf(PcGemvM2), N / 8, WARMUP, ITERS);
        const d_p9_m1 = try runBench(vk, 2, p9_sets_m1[0..ring], &pc1, @sizeOf(PcGemv), N / 4, WARMUP, ITERS);
        const d_p9_m2 = try runBench(vk, 3, p9_sets_m2[0..ring], &pc2, @sizeOf(PcGemvM2), N / 4, WARMUP, ITERS);
        const d_p9_m2f = try runBench(vk, 4, p9_sets_m2f[0..ring], &pc2, @sizeOf(PcGemvM2), N / 2, WARMUP, ITERS);
        const d_p9_m2s = try runBench(vk, 5, p9_sets_m2s[0..ring], &pc2, @sizeOf(PcGemvM2), N / 4, WARMUP, ITERS);
        const d_gg_m1 = try runBench(vk, 6, gg_sets_m1[0..ring], &pc1, @sizeOf(PcGemv), N / 8, WARMUP, ITERS);
        const d_gg_m2 = try runBench(vk, 7, gg_sets_m2[0..ring], &pc2, @sizeOf(PcGemvM2), N / 8, WARMUP, ITERS);
        std.debug.print(
            \\[DRAM-streaming, ring={d}]
            \\  q4_gemv          M=1: {d:6.1} us ({d:5.1} GB/s)            | M=2: {d:6.1} us ({d:5.1} GB/s)
            \\  p953_5b (prod)   M=1: {d:6.1} us ({d:5.1} GB/s, {d:.2}x q4) | M=2: {d:6.1} us ({d:5.1} GB/s, {d:.2}x q4)
            \\  p953_5b_m2_fast  (2r/WG stream+i17)                       | M=2: {d:6.1} us ({d:5.1} GB/s, {d:.2}x q4)
            \\  p953_5b_m2_strm  (4r/WG stream+i17)                       | M=2: {d:6.1} us ({d:5.1} GB/s, {d:.2}x q4)
            \\  p953_gguf_b256   M=1: {d:6.1} us ({d:5.1} GB/s, {d:.2}x q4) | M=2: {d:6.1} us ({d:5.1} GB/s, {d:.2}x q4)
            \\
        , .{
            ring,
            d_q4_m1.gpu_us, @as(f64, @floatFromInt(q4_total_bytes)) / (d_q4_m1.gpu_us * 1e3),
            d_q4_m2.gpu_us, @as(f64, @floatFromInt(q4_total_bytes)) / (d_q4_m2.gpu_us * 1e3),
            d_p9_m1.gpu_us, @as(f64, @floatFromInt(p953_bytes)) / (d_p9_m1.gpu_us * 1e3), d_p9_m1.gpu_us / d_q4_m1.gpu_us,
            d_p9_m2.gpu_us, @as(f64, @floatFromInt(p953_bytes)) / (d_p9_m2.gpu_us * 1e3), d_p9_m2.gpu_us / d_q4_m2.gpu_us,
            d_p9_m2f.gpu_us, @as(f64, @floatFromInt(p953_bytes)) / (d_p9_m2f.gpu_us * 1e3), d_p9_m2f.gpu_us / d_q4_m2.gpu_us,
            d_p9_m2s.gpu_us, @as(f64, @floatFromInt(p953_bytes)) / (d_p9_m2s.gpu_us * 1e3), d_p9_m2s.gpu_us / d_q4_m2.gpu_us,
            d_gg_m1.gpu_us, @as(f64, @floatFromInt(gguf_bytes)) / (d_gg_m1.gpu_us * 1e3), d_gg_m1.gpu_us / d_q4_m1.gpu_us,
            d_gg_m2.gpu_us, @as(f64, @floatFromInt(gguf_bytes)) / (d_gg_m2.gpu_us * 1e3), d_gg_m2.gpu_us / d_q4_m2.gpu_us,
        });
    }
}
