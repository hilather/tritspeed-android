//! Standalone Vulkan 1.3 Ternary GPU Math Benchmark for Adreno 840 (Samsung S26)
//!
//! Measures:
//!   Step 0: Device features + Read Roofline (4.7 MB warm / 44 MB DRAM) + Arithmetic Ceilings
//!           (FP32 FMA, FP16 f16vec2 FMA, dotPacked4x8AccSatEXT, coopMat f16, coopMat s8)
//!   Part 1: 1-plane & 2-plane PTQ Experts (gate_up (2x512)x2048 fused SiLU, down 2048x512)
//!           at M = 1, 2, 4, 16, 64, 256 (L2-warm + DRAM ring at M=1,2):
//!           Base FP32 vs PR45 idot vs Arm A (f16vec2 0x6400) vs Arm B (idot + sum(x))
//!           vs P1 (coopMat f16 K16 0x6400) vs P2/Arm C (coopMat s8 K32)
//!   Part 2: 5-bit P953 Body (2048x4096 DRAM+warm, 4096x2048, 2048x2048, 256x8192)
//!           at M = 1, 2, 4, 64, 256:
//!           Base 5b_u4_4r_alu vs Arm A (f16vec2 0x6400) vs Arm B (idot + 1-DP4A +-17)
//!           vs P1 (coopMat f16 K16) vs P2/Arm C (coopMat s8 K32)

const std = @import("std");

const c = struct {
    pub const MbCaps = extern struct {
        subgroup_size: u32,
        max_shm_bytes: u32,
        has_f16: u32,
        has_i8: u32,
        has_i16: u32,
        has_s8: u32,
        has_s16: u32,
        has_idot: u32,
        has_idot_signed: u32,
        has_idot_mixed: u32,
        has_idot_scalar8: u32,
        has_vk_mem_model: u32,
        coop_stages: u32,
        has_coop_s8_64x16x32: u32,
        has_coop_s8_64x32x32: u32,
        has_coop_s8_64x64x32: u32,
        has_coop_f16_64x16x16: u32,
        has_coop_f16_64x32x16: u32,
    };
    pub extern fn mb_l0_open(caps_out: *MbCaps) ?*anyopaque;
    pub extern fn mb_l0_close(ctx: *anyopaque) void;
    pub extern fn mb_l0_create_pipe(ctx: *anyopaque, words: [*]const u32, byte_len: usize, binding_count: u32, pc_bytes: u32) i32;
    pub extern fn mb_l0_create_pipe_sg(ctx: *anyopaque, words: [*]const u32, byte_len: usize, binding_count: u32, pc_bytes: u32, req_sg_size: u32) i32;
    pub extern fn mb_l0_alloc(ctx: *anyopaque, bytes: usize, out_mapped: *?*anyopaque) i32;
    pub extern fn mb_l0_make_set(ctx: *anyopaque, pipe_id: i32, buf_ids: [*]const i32, count: u32) i32;
    pub extern fn mb_l0_begin(ctx: *anyopaque) i32;
    pub extern fn mb_l0_dispatch(ctx: *anyopaque, pipe_id: i32, set_id: i32, pc: *const anyopaque, pc_bytes: u32, gx: u32, gy: u32, gz: u32) void;
    pub extern fn mb_l0_dispatch_nb(ctx: *anyopaque, pipe_id: i32, set_id: i32, pc: *const anyopaque, pc_bytes: u32, gx: u32, gy: u32, gz: u32) void;
    pub extern fn mb_l0_submit_wait(ctx: *anyopaque) i32;
    pub extern fn mb_l0_ts_reset(ctx: *anyopaque, count: u32) void;
    pub extern fn mb_l0_ts(ctx: *anyopaque, idx: u32) void;
    pub extern fn mb_l0_ts_read(ctx: *anyopaque, count: u32, out_ms: [*]f64) i32;
};

// Embedded SPIR-V shaders (all compiled with --target-env=vulkan1.3 -O)
const spv_read_roofline align(4) = @embedFile("shaders/spv_mb/mb_read_roofline.spv").*;
const spv_arith_f32 align(4) = @embedFile("shaders/spv_mb/mb_arith_f32.spv").*;
const spv_arith_f16 align(4) = @embedFile("shaders/spv_mb/mb_arith_f16.spv").*;
const spv_arith_idot align(4) = @embedFile("shaders/spv_mb/mb_arith_idot.spv").*;
const spv_coop_test_f16 align(4) = @embedFile("shaders/spv_mb/mb_coop_test_f16.spv").*;
const spv_coop_test_s8 align(4) = @embedFile("shaders/spv_mb/mb_coop_test_s8.spv").*;
const spv_arith_coop_s8 align(4) = @embedFile("shaders/spv_mb/mb_arith_coop_s8.spv").*;
const spv_arith_coop_f16 align(4) = @embedFile("shaders/spv_mb/mb_arith_coop_f16.spv").*;

const spv_p953_gemv align(4) = @embedFile("shaders/spv_mb/p953_gemv.spv").*;
const spv_p953_gemv_m2 align(4) = @embedFile("shaders/spv_mb/p953_gemv_m2.spv").*;
const spv_p953_gemv_mb align(4) = @embedFile("shaders/spv_mb/p953_gemv_mb.spv").*;

const spv_exp_base_m2 align(4) = @embedFile("shaders/spv_mb/mb_exp_base_m2.spv").*;
const spv_exp_base_mb align(4) = @embedFile("shaders/spv_mb/mb_exp_base_mb.spv").*;

const spv_exp_arma_m1 align(4) = @embedFile("shaders/spv_mb/mb_exp_arma_f16_m1.spv").*;
const spv_exp_arma_m2 align(4) = @embedFile("shaders/spv_mb/mb_exp_arma_f16_m2.spv").*;
const spv_exp_arma_m4 align(4) = @embedFile("shaders/spv_mb/mb_exp_arma_f16_m4.spv").*;

const spv_p953_arma_m1 align(4) = @embedFile("shaders/spv_mb/mb_p953_arma_f16_m1.spv").*;
const spv_p953_arma_m2 align(4) = @embedFile("shaders/spv_mb/mb_p953_arma_f16_m2.spv").*;
const spv_p953_arma_m4 align(4) = @embedFile("shaders/spv_mb/mb_p953_arma_f16_m4.spv").*;

const spv_exp_pr45_m1 align(4) = @embedFile("shaders/spv_mb/mb_exp_pr45_m1.spv").*;
const spv_exp_pr45_m2 align(4) = @embedFile("shaders/spv_mb/mb_exp_pr45_m2.spv").*;
const spv_exp_pr45_m4 align(4) = @embedFile("shaders/spv_mb/mb_exp_pr45_m4.spv").*;
const spv_exp_pr45_slm_m4 align(4) = @embedFile("shaders/spv_mb/mb_exp_pr45_slm_m4.spv").*;

const spv_exp_armb_m1 align(4) = @embedFile("shaders/spv_mb/mb_exp_armb_m1.spv").*;
const spv_exp_armb_m2 align(4) = @embedFile("shaders/spv_mb/mb_exp_armb_m2.spv").*;
const spv_exp_armb_m4 align(4) = @embedFile("shaders/spv_mb/mb_exp_armb_m4.spv").*;

const spv_exp_k64_m1 align(4) = @embedFile("shaders/spv_mb/mb_exp_k64_fp32_m1.spv").*;
const spv_exp_k64_m2 align(4) = @embedFile("shaders/spv_mb/mb_exp_k64_fp32_m2.spv").*;
const spv_exp_k64_m4 align(4) = @embedFile("shaders/spv_mb/mb_exp_k64_fp32_m4.spv").*;
const spv_exp_k64_idot_m1 align(4) = @embedFile("shaders/spv_mb/mb_exp_k64_idot_m1.spv").*;
const spv_exp_k64_idot_m2 align(4) = @embedFile("shaders/spv_mb/mb_exp_k64_idot_m2.spv").*;
const spv_exp_k64_idot_m4 align(4) = @embedFile("shaders/spv_mb/mb_exp_k64_idot_m4.spv").*;
const spv_exp_k64_slm_m4 align(4) = @embedFile("shaders/spv_mb/mb_exp_k64_slm_m4.spv").*;
const spv_exp_k64_slm_m8 align(4) = @embedFile("shaders/spv_mb/mb_exp_k64_slm_m8.spv").*;

const spv_p953_armb_m1 align(4) = @embedFile("shaders/spv_mb/mb_p953_armb_m1.spv").*;
const spv_p953_armb_m2 align(4) = @embedFile("shaders/spv_mb/mb_p953_armb_m2.spv").*;
const spv_p953_armb_m4 align(4) = @embedFile("shaders/spv_mb/mb_p953_armb_m4.spv").*;

const spv_p953_decode_s8 align(4) = @embedFile("shaders/spv_mb/mb_p953_decode_s8.spv").*;
const spv_p953_gemm_s8_n32 align(4) = @embedFile("shaders/spv_mb/mb_p953_gemm_s8_n32.spv").*;
const spv_p953_gemm_s8_n32_row align(4) = @embedFile("shaders/spv_mb/mb_p953_gemm_s8_n32_row.spv").*;
const spv_p953_gemm_s8_n16 align(4) = @embedFile("shaders/spv_mb/mb_p953_gemm_s8_n16.spv").*;
const spv_p953_gemm_s8_m2 align(4) = @embedFile("shaders/spv_mb/mb_p953_gemm_s8_m2.spv").*;
const spv_p953_gemm_slm_m2 align(4) = @embedFile("shaders/spv_mb/mb_p953_gemm_slm_m2.spv").*;
const spv_p953_gemm_slm_m4 align(4) = @embedFile("shaders/spv_mb/mb_p953_gemm_slm_m4.spv").*;

const spv_p953_armc align(4) = @embedFile("shaders/spv_mb/mb_p953_armc.spv").*;
const spv_p953_armc_n16 align(4) = @embedFile("shaders/spv_mb/mb_p953_armc_n16.spv").*;
const spv_p953_armc_m2 align(4) = @embedFile("shaders/spv_mb/mb_p953_armc_m2.spv").*;
const spv_p953_armc_m4 align(4) = @embedFile("shaders/spv_mb/mb_p953_armc_m4.spv").*;

const spv_p953_p1 align(4) = @embedFile("shaders/spv_mb/mb_p953_p1.spv").*;
const spv_p953_p1_n16 align(4) = @embedFile("shaders/spv_mb/mb_p953_p1_n16.spv").*;
const spv_p953_p1_m2 align(4) = @embedFile("shaders/spv_mb/mb_p953_p1_m2.spv").*;
const spv_p953_p1_m4 align(4) = @embedFile("shaders/spv_mb/mb_p953_p1_m4.spv").*;

// Push constant structs
const PcRoof = extern struct { n_vec4: u32, stride: u32 };
const PcArith = extern struct { iters: u32 };
const PcExp = extern struct { n: u32, k: u32, planes: u32, mode: u32, m_tok: u32 };
const PcP953New = extern struct { n: u32, k: u32, m_tok: u32, _pad: u32 };
const PcP953Gemv = extern struct { n: u32, k: u32, out_offset: u32, act_mode: u32, streams: u32 };
const PcP953GemvM2 = extern struct { n: u32, k: u32, out_offset: u32, act_mode: u32, streams: u32, y_stride: u32 };
const PcP953GemvMb = extern struct { n: u32, k: u32, out_offset: u32, act_mode: u32, streams: u32, y_stride: u32, n_tok: u32, tok_off: u32 };

fn createPipeSg(vk: *anyopaque, name: []const u8, bytes: anytype, bindings: u32, pc_bytes: u32, req_sg: u32, trace: bool) i32 {
    if (trace) {
        std.debug.print("[pipe] creating {s} ({d} B, bindings={d}, pc={d}, req_sg={d})...\n", .{ name, bytes.len, bindings, pc_bytes, req_sg });
    }
    const id = c.mb_l0_create_pipe_sg(vk, @ptrCast(@alignCast(bytes)), bytes.len, bindings, pc_bytes, req_sg);
    if (trace) {
        std.debug.print("[pipe] created  {s} -> id={d}\n", .{ name, id });
    }
    return id;
}

fn createPipe(vk: *anyopaque, name: []const u8, bytes: anytype, bindings: u32, pc_bytes: u32, trace: bool) i32 {
    return createPipeSg(vk, name, bytes, bindings, pc_bytes, 0, trace);
}

const ArmConfig = struct {
    roof: bool = true,
    arith: bool = true,
    coop_f16_arith: bool = true,
    coop_s8_arith: bool = true,
    base: bool = true,
    pr45: bool = true,
    arma: bool = true,
    armb: bool = true,
    k64: bool = true,
    p1: bool = true,
    p2: bool = true,
    part1: bool = true,
    part2: bool = true,
    trace: bool = false,

    fn setToken(self: *ArmConfig, tok: []const u8, val: bool) void {
        if (tok.len == 0) return;
        if (std.mem.eql(u8, tok, "all")) {
            self.roof = val;
            self.arith = val;
            self.coop_f16_arith = val;
            self.coop_s8_arith = val;
            self.base = val;
            self.pr45 = val;
            self.arma = val;
            self.armb = val;
            self.k64 = val;
            self.p1 = val;
            self.p2 = val;
        } else if (std.mem.eql(u8, tok, "roof")) {
            self.roof = val;
        } else if (std.mem.eql(u8, tok, "arith")) {
            self.arith = val;
        } else if (std.mem.eql(u8, tok, "coop_f16_arith")) {
            self.coop_f16_arith = val;
        } else if (std.mem.eql(u8, tok, "coop_s8_arith")) {
            self.coop_s8_arith = val;
        } else if (std.mem.eql(u8, tok, "base")) {
            self.base = val;
        } else if (std.mem.eql(u8, tok, "pr45")) {
            self.pr45 = val;
        } else if (std.mem.eql(u8, tok, "arma") or std.mem.eql(u8, tok, "armA") or std.mem.eql(u8, tok, "f16")) {
            self.arma = val;
        } else if (std.mem.eql(u8, tok, "armb") or std.mem.eql(u8, tok, "armB") or std.mem.eql(u8, tok, "idot")) {
            self.armb = val;
        } else if (std.mem.eql(u8, tok, "k64") or std.mem.eql(u8, tok, "K64")) {
            self.k64 = val;
        } else if (std.mem.eql(u8, tok, "p1") or std.mem.eql(u8, tok, "P1") or std.mem.eql(u8, tok, "coop_f16")) {
            self.p1 = val;
            self.coop_f16_arith = val;
        } else if (std.mem.eql(u8, tok, "p2") or std.mem.eql(u8, tok, "P2") or std.mem.eql(u8, tok, "armc") or std.mem.eql(u8, tok, "armC") or std.mem.eql(u8, tok, "coop_s8")) {
            self.p2 = val;
            self.coop_s8_arith = val;
        } else if (std.mem.eql(u8, tok, "coop")) {
            self.p1 = val;
            self.p2 = val;
            self.coop_f16_arith = val;
            self.coop_s8_arith = val;
        } else if (std.mem.eql(u8, tok, "part1")) {
            self.part1 = val;
        } else if (std.mem.eql(u8, tok, "part2")) {
            self.part2 = val;
        } else {
            std.debug.print("WARN: unknown arm token '{s}' (valid: all, roof, arith, coop_f16_arith, coop_s8_arith, base, pr45, armA, armB, k64, p1, p2, coop, part1, part2)\n", .{tok});
        }
    }

    fn applyList(self: *ArmConfig, raw: []const u8, val: bool) void {
        var it = std.mem.tokenizeAny(u8, raw, ",; ");
        while (it.next()) |tok| {
            self.setToken(tok, val);
        }
    }

    fn envOverride(name: [*:0]const u8) ?bool {
        const ptr = std.c.getenv(name) orelse return null;
        const s = std.mem.span(ptr);
        if (s.len == 0) return null;
        return !(s[0] == '0' or s[0] == 'n' or s[0] == 'N' or s[0] == 'f' or s[0] == 'F');
    }

    fn fromEnv() ArmConfig {
        var cfg = ArmConfig{};
        if (envOverride("MB_TRACE")) |v| cfg.trace = v;
        if (std.c.getenv("MB_ONLY")) |p| {
            const s = std.mem.span(p);
            if (s.len > 0) {
                cfg.setToken("all", false);
                var has_part_tok = false;
                var scan = std.mem.tokenizeAny(u8, s, ",; ");
                while (scan.next()) |tok| {
                    if (std.mem.eql(u8, tok, "part1") or std.mem.eql(u8, tok, "part2")) has_part_tok = true;
                }
                if (has_part_tok) {
                    cfg.part1 = false;
                    cfg.part2 = false;
                }
                cfg.applyList(s, true);
            }
        }
        if (std.c.getenv("MB_SKIP")) |p| {
            const s = std.mem.span(p);
            if (s.len > 0) cfg.applyList(s, false);
        }
        if (envOverride("MB_ARM_ROOF")) |v| cfg.roof = v;
        if (envOverride("MB_ARM_ARITH")) |v| cfg.arith = v;
        if (envOverride("MB_ARM_BASE")) |v| cfg.base = v;
        if (envOverride("MB_ARM_PR45")) |v| cfg.pr45 = v;
        if (envOverride("MB_ARM_ARMA")) |v| cfg.arma = v;
        if (envOverride("MB_ARM_ARMB")) |v| cfg.armb = v;
        if (envOverride("MB_ARM_K64")) |v| cfg.k64 = v;
        if (envOverride("MB_ARM_P1")) |v| {
            cfg.p1 = v;
            cfg.coop_f16_arith = v;
        }
        if (envOverride("MB_ARM_P2")) |v| {
            cfg.p2 = v;
            cfg.coop_s8_arith = v;
        }
        if (envOverride("MB_ARM_COOP_F16_ARITH")) |v| cfg.coop_f16_arith = v;
        if (envOverride("MB_ARM_COOP_S8_ARITH")) |v| cfg.coop_s8_arith = v;
        if (envOverride("MB_PART1")) |v| cfg.part1 = v;
        if (envOverride("MB_PART2")) |v| cfg.part2 = v;
        return cfg;
    }
};

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn f32ToF16(x: f32) u16 {
    return @bitCast(@as(f16, @floatCast(x)));
}

fn f16ToF32(h: u16) f32 {
    return @floatCast(@as(f16, @bitCast(h)));
}

fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x40);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn siluF64(x: f64) f64 {
    return x / (1.0 + @exp(-x));
}

fn encode5bCode(v: i8) u32 {
    const enc: i32 = if (v == 17) 15 else if (v == -17) -15 else @as(i32, v);
    return @as(u32, @bitCast(enc)) & 31;
}

fn p953RowBytes(k: usize) usize {
    return (k / 2 + k / 8 + k / 128 + 15) & ~@as(usize, 15);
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

/// Encode 5 trits t[0..5] in {0, 1, 2} (representing {-1, 0, +1}) into 1 PTQ byte b in [0..242]
/// matching the exact SWAR base-3 decoder: floor((b * 3^k mod 256) * 3 / 256) == t[k].
fn encode5TritsByte(t: [5]u8) u8 {
    var acc: u32 = 0;
    // q = t[0]*81 + t[1]*27 + t[2]*9 + t[3]*3 + t[4] in [0..242]
    // Exact inverse of iterative *3/256: b = ceil(q * 256 / 243) = (q * 256 + 242) / 243!
    acc = @as(u32, t[0]) * 81 + @as(u32, t[1]) * 27 + @as(u32, t[2]) * 9 + @as(u32, t[3]) * 3 + @as(u32, t[4]);
    return @intCast((acc * 256 + 242) / 243);
}

fn decode5TritsSwar(b_in: u8) [5]u8 {
    var out: [5]u8 = undefined;
    var b: u32 = b_in;
    for (0..5) |k| {
        const b3 = b * 3;
        out[k] = @intCast((b3 >> 8) & 3);
        b = b3 & 0xFF;
    }
    return out;
}

/// Pack 128 trits (each in {0, 1, 2} for {-1, 0, +1}) + fp16 scale into 7 u32 words (28 bytes)
/// using the exact lane_map layout of TritSpeed's PTQ shaders (ts_m2_common.glsl).
fn packPtqPlane128(trits: []const u8, d_f16: u16, out7: []u32) void {
    var bytes: [26]u8 = undefined;
    // Bytes 0..15 (words 0..3): byte (4*wd + sub), sub in 0..3, owns step s=0..4 at L = wd + 4*s, elem 4*L + sub
    for (0..4) |wd| {
        for (0..4) |sub| {
            var t5: [5]u8 = undefined;
            for (0..5) |s| {
                const L = wd + 4 * s;
                t5[s] = trits[4 * L + sub];
            }
            bytes[4 * wd + sub] = encode5TritsByte(t5);
        }
    }
    // Bytes 16..23 (words 4..5): byte (16 + 4*wd + sub), owns step s=0..4 at L = 20 + wd + 2*s, elem 4*L + sub
    for (0..2) |wd| {
        for (0..4) |sub| {
            var t5: [5]u8 = undefined;
            for (0..5) |s| {
                const L = 20 + wd + 2 * s;
                t5[s] = trits[4 * L + sub];
            }
            bytes[16 + 4 * wd + sub] = encode5TritsByte(t5);
        }
    }
    // Bytes 24..25 (low 16 bits of word 6): byte 24 holds even elems (0,2), byte 25 holds odd elems (1,3)
    // for L=30 (steps 0,1) and L=31 (steps 2,3)! Step 4 unused (0).
    const t_even = [5]u8{ trits[4 * 30 + 0], trits[4 * 30 + 2], trits[4 * 31 + 0], trits[4 * 31 + 2], 0 };
    const t_odd = [5]u8{ trits[4 * 30 + 1], trits[4 * 30 + 3], trits[4 * 31 + 1], trits[4 * 31 + 3], 0 };
    bytes[24] = encode5TritsByte(t_even);
    bytes[25] = encode5TritsByte(t_odd);

    for (0..6) |w| {
        out7[w] = @as(u32, bytes[4 * w + 0]) |
            (@as(u32, bytes[4 * w + 1]) << 8) |
            (@as(u32, bytes[4 * w + 2]) << 16) |
            (@as(u32, bytes[4 * w + 3]) << 24);
    }
    out7[6] = @as(u32, bytes[24]) | (@as(u32, bytes[25]) << 8) | (@as(u32, d_f16) << 16);
}

/// Pack a 128-trit block with EXACTLY 64 nonzeros (trits in {0, 1, 2} for {-1, 0, +1}) into
/// 6 u32 words (24 B): [nz0, nz1, nz2, nz3, sign0, sign1].
fn packK64Plane128(trits: []const u8, out6: []u32) void {
    var nz: [4]u32 = .{ 0, 0, 0, 0 };
    var sg: [2]u32 = .{ 0, 0 };
    var sbit: u32 = 0;
    for (0..128) |j| {
        const t = trits[j];
        if (t != 1) {
            nz[j >> 5] |= @as(u32, 1) << @as(u5, @intCast(j & 31));
            if (t == 2) {
                sg[sbit >> 5] |= @as(u32, 1) << @as(u5, @intCast(sbit & 31));
            }
            sbit += 1;
        }
    }
    std.debug.assert(sbit == 64);
    out6[0] = nz[0];
    out6[1] = nz[1];
    out6[2] = nz[2];
    out6[3] = nz[3];
    out6[4] = sg[0];
    out6[5] = sg[1];
}

/// CPU bit-identity self-tests for every new math trick (0x6400 FP16 decode, SWAR +-17 fix,
/// pack4_p953_s8, and 5-trit/byte SWAR roundtrip) so zero bit bugs can reach the phone!
fn runCpuBitSelfTests() !void {
    // 1. Exhaustive 5-trit/byte SWAR roundtrip (all 243 combinations)
    for (0..3) |a0| for (0..3) |a1| for (0..3) |a2| for (0..3) |a3| for (0..3) |a4| {
        const inp = [5]u8{ @intCast(a0), @intCast(a1), @intCast(a2), @intCast(a3), @intCast(a4) };
        const b = encode5TritsByte(inp);
        const dec = decode5TritsSwar(b);
        if (!std.mem.eql(u8, &inp, &dec)) return error.TritSwarRoundtripFailed;
    };

    // 2. 0x6400 FP16 magic-number decode for {-1, 0, +1}
    for (0..3) |t| {
        const h_bits: u16 = @intCast(0x6400 | t);
        const val: f32 = f16ToF32(h_bits) - 1025.0;
        const want: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(t)) - 1));
        if (val != want) return error.MagicF16TritFailed;
    }

    // 3. 5-bit P953: 0x6400 FP16 decode, pack4_p953_s8, and dot4_p953_i8 SWAR +-17 fix
    const valid_vals = [_]i8{
        -17, -14, -13, -12, -11, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1,
        0,   1,   2,   3,   4,   5,   6,  7,  8,  9,  10, 11, 12, 13, 14, 17,
    };
    for (valid_vals) |v| {
        const code: u32 = encode5bCode(v);
        // 3a. 0x6400 FP16 decode
        const h_raw: f32 = f16ToF32(@intCast((code ^ 0x10) | 0x6400)) - 1040.0;
        const h_fix: f32 = if (@abs(h_raw) == 15.0) (h_raw + (if (h_raw > 0.0) @as(f32, 2.0) else @as(f32, -2.0))) else h_raw;
        if (h_fix != @as(f32, @floatFromInt(v))) return error.MagicF16P953Failed;

        // 3b. pack4_p953_s8
        const u: u32 = (code ^ 0x10) * 0x01010101;
        const m31: u32 = ((u +% 0x01010101) >> 5) & 0x01010101;
        const m01: u32 = ((0x21212121 -% u) >> 5) & 0x01010101;
        const packed_s8: u32 = ((u +% 0x70707070 +% (m31 << 1)) -% (m01 << 1)) ^ 0x80808080;
        const byte0: i8 = @bitCast(@as(u8, @truncate(packed_s8)));
        if (byte0 != v) return error.Pack4P953S8Failed;

        // 3c. dot4_p953_i8 SWAR +-17 correction
        const corr_u: u32 = (((m31 << 1) +% 0x80808080) -% (m01 << 1)) ^ 0x80808080;
        const corr0: i8 = @bitCast(@as(u8, @truncate(corr_u)));
        const u_byte0: i32 = @intCast(u & 0xFF);
        if ((u_byte0 - 16) + @as(i32, corr0) != @as(i32, v)) return error.Dot4P953FixFailed;
    }
    std.debug.print("CPU bit self-tests: PASS (243/243 trit SWAR, 0x6400 f16 trit+P953, pack4_p953_s8, SWAR +-17 fix)\n", .{});
}

const Buf = struct {
    id: i32,
    ptr: [*]u8,
    bytes: usize,
    fn alloc(vk: *anyopaque, bytes: usize) !Buf {
        var p: ?*anyopaque = null;
        const id = c.mb_l0_alloc(vk, bytes, &p);
        if (id < 0 or p == null) return error.VkAllocFailed;
        return .{ .id = id, .ptr = @ptrCast(p.?), .bytes = bytes };
    }
    fn tryAlloc(vk: *anyopaque, bytes: usize) ?Buf {
        var p: ?*anyopaque = null;
        const id = c.mb_l0_alloc(vk, bytes, &p);
        if (id < 0 or p == null) return null;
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
    fn asI32(b: Buf) []i32 {
        return std.mem.bytesAsSlice(i32, @as([]align(4) u8, @alignCast(b.ptr[0..b.bytes])));
    }
    fn asI8(b: Buf) []i8 {
        return @ptrCast(b.ptr[0..b.bytes]);
    }
};

fn submitWaitOrErr(vk: *anyopaque) !void {
    const rc = c.mb_l0_submit_wait(vk);
    if (rc == 0) return;
    if (rc == -2) return error.VkTimeout;
    return error.VkSubmitFailed;
}

fn benchDispatch(
    vk: *anyopaque,
    pipe: i32,
    sets: []const i32,
    pc_ptr: *const anyopaque,
    pc_bytes: u32,
    gx: u32,
    gy: u32,
    warmup: usize,
    iters: usize,
) !f64 {
    // 1-dispatch probe to size per-submit chunks safely (<=120 ms per vkQueueSubmit -> never trips Adreno watchdog!)
    const tp0 = nowNs();
    if (c.mb_l0_begin(vk) != 0) return error.VkBeginFailed;
    c.mb_l0_dispatch(vk, pipe, sets[0], pc_ptr, pc_bytes, gx, gy, 1);
    try submitWaitOrErr(vk);
    const probe_ms: f64 = @max(0.1, @as(f64, @floatFromInt(nowNs() - tp0)) / 1e6);

    // Hard per-dispatch work cap: if a single dispatch already takes >500 ms, report probe directly without looping.
    if (probe_ms > 500.0) return probe_ms * 1000.0;

    // Cap per-submit dispatches so each vkQueueSubmit stays <= 120 ms, and cap total iters for slow kernels.
    const chunk: usize = @max(@as(usize, 1), @min(@as(usize, 50), @as(usize, @intFromFloat(120.0 / probe_ms))));
    const eff_warmup: usize = if (probe_ms > 150.0) 1 else if (probe_ms > 50.0) @min(warmup, 2) else warmup;
    const eff_iters: usize = if (probe_ms > 150.0) 2 else if (probe_ms > 50.0) @min(iters, 4) else @min(iters, @max(@as(usize, 5), @as(usize, @intFromFloat(600.0 / probe_ms))));

    var wdone: usize = 0;
    while (wdone < eff_warmup) {
        const wtake = @min(chunk, eff_warmup - wdone);
        if (c.mb_l0_begin(vk) != 0) return error.VkBeginFailed;
        for (0..wtake) |i| {
            c.mb_l0_dispatch(vk, pipe, sets[(wdone + i) % sets.len], pc_ptr, pc_bytes, gx, gy, 1);
        }
        try submitWaitOrErr(vk);
        wdone += wtake;
    }

    var gpu_ms_total: f64 = 0.0;
    var ts_ok = true;
    const t0 = nowNs();
    var done: usize = 0;
    while (done < eff_iters) {
        const take = @min(chunk, eff_iters - done);
        if (c.mb_l0_begin(vk) != 0) return error.VkBeginFailed;
        c.mb_l0_ts_reset(vk, 2);
        c.mb_l0_ts(vk, 0);
        for (0..take) |j| {
            c.mb_l0_dispatch(vk, pipe, sets[(done + j) % sets.len], pc_ptr, pc_bytes, gx, gy, 1);
        }
        c.mb_l0_ts(vk, 1);
        try submitWaitOrErr(vk);
        var ms: [2]f64 = .{ 0.0, 0.0 };
        if (c.mb_l0_ts_read(vk, 2, &ms) == 0 and ms[1] > 0.0) {
            gpu_ms_total += ms[1];
        } else {
            ts_ok = false;
        }
        done += take;
    }
    const wall_us = (@as(f64, @floatFromInt(nowNs() - t0)) / 1000.0) / @as(f64, @floatFromInt(eff_iters));
    return if (ts_ok) (gpu_ms_total * 1000.0) / @as(f64, @floatFromInt(eff_iters)) else wall_us;
}

const ErrStats = struct { max_rel: f64, rms_rel: f64, worst_idx: usize = 0, worst_got: f64 = 0.0, worst_ref: f64 = 0.0 };

fn checkErrF32(got: []const f32, ref: []const f64, count: usize) ErrStats {
    var max_abs_err: f64 = -1.0;
    var max_abs_ref: f64 = 1e-12;
    var sum_sq_err: f64 = 0.0;
    var sum_sq_ref: f64 = 0.0;
    var worst_idx: usize = 0;
    var worst_got: f64 = 0.0;
    var worst_ref: f64 = 0.0;
    for (0..count) |i| {
        const g: f64 = got[i];
        const r: f64 = ref[i];
        const diff = @abs(g - r);
        if (!(diff <= max_abs_err)) {
            max_abs_err = diff;
            worst_idx = i;
            worst_got = g;
            worst_ref = r;
        }
        if (@abs(r) > max_abs_ref) max_abs_ref = @abs(r);
        sum_sq_err += diff * diff;
        sum_sq_ref += r * r;
    }
    const rms_rel = if (sum_sq_ref > 0.0) @sqrt(sum_sq_err / sum_sq_ref) else 0.0;
    return .{
        .max_rel = if (max_abs_err < 0.0) 0.0 else max_abs_err / max_abs_ref,
        .rms_rel = rms_rel,
        .worst_idx = worst_idx,
        .worst_got = worst_got,
        .worst_ref = worst_ref,
    };
}

fn checkErrBf16(got: []const u16, ref: []const f64, count: usize) ErrStats {
    var max_abs_err: f64 = -1.0;
    var max_abs_ref: f64 = 1e-12;
    var sum_sq_err: f64 = 0.0;
    var sum_sq_ref: f64 = 0.0;
    var worst_idx: usize = 0;
    var worst_got: f64 = 0.0;
    var worst_ref: f64 = 0.0;
    for (0..count) |i| {
        const g: f64 = bf16ToF32(got[i]);
        const r: f64 = ref[i];
        const diff = @abs(g - r);
        if (!(diff <= max_abs_err)) {
            max_abs_err = diff;
            worst_idx = i;
            worst_got = g;
            worst_ref = r;
        }
        if (@abs(r) > max_abs_ref) max_abs_ref = @abs(r);
        sum_sq_err += diff * diff;
        sum_sq_ref += r * r;
    }
    const rms_rel = if (sum_sq_ref > 0.0) @sqrt(sum_sq_err / sum_sq_ref) else 0.0;
    return .{
        .max_rel = if (max_abs_err < 0.0) 0.0 else max_abs_err / max_abs_ref,
        .rms_rel = rms_rel,
        .worst_idx = worst_idx,
        .worst_got = worst_got,
        .worst_ref = worst_ref,
    };
}

/// Quantize X_f32 [M, K] into symmetric INT8 per `gsize` group, writing XQ_i8 [M, K], XSC [M, K/gsize], XSUM [M, K/gsize].
fn quantizeXInt8(x_f32: []const f32, m_tok: usize, k: usize, gsize: usize, xq_i8: []i8, xsc: []f32, xsum: []i32) void {
    const ng = k / gsize;
    for (0..m_tok) |m| {
        for (0..ng) |g| {
            const base = m * k + g * gsize;
            var amax: f32 = 0.0;
            for (0..gsize) |j| {
                const a = @abs(x_f32[base + j]);
                if (a > amax) amax = a;
            }
            const sc: f32 = if (amax > 0.0) amax / 127.0 else 1.0;
            const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
            var s: i32 = 0;
            for (0..gsize) |j| {
                const qf = @round(x_f32[base + j] * inv);
                const qi: i32 = @intFromFloat(@max(-127.0, @min(127.0, qf)));
                xq_i8[base + j] = @intCast(qi);
                s += qi;
            }
            xsc[m * ng + g] = sc;
            xsum[m * ng + g] = s;
        }
    }
}

pub fn main() !u8 {
    try runCpuBitSelfTests();

    const cfg = ArmConfig.fromEnv();
    const quick = (std.c.getenv("MB_QUICK") != null);
    const warmup_sm: usize = if (quick) 5 else 40;
    const iters_sm: usize = if (quick) 40 else 400;
    const warmup_lg: usize = if (quick) 3 else 15;
    const iters_lg: usize = if (quick) 15 else 100;

    var caps: c.MbCaps = undefined;
    const vk = c.mb_l0_open(&caps) orelse return error.VkOpenFailed;
    defer c.mb_l0_close(vk);

    var acc_fails: usize = 0;

    std.debug.print("arms: roof={} arith={} coop_f16_arith={} coop_s8_arith={} base={} pr45={} armA={} armB={} k64={} P1_cf16={} P2_cs8={} (part1={} part2={})\n", .{
        @intFromBool(cfg.roof),
        @intFromBool(cfg.arith),
        @intFromBool(cfg.coop_f16_arith),
        @intFromBool(cfg.coop_s8_arith),
        @intFromBool(cfg.base),
        @intFromBool(cfg.pr45),
        @intFromBool(cfg.arma),
        @intFromBool(cfg.armb),
        @intFromBool(cfg.k64),
        @intFromBool(cfg.p1),
        @intFromBool(cfg.p2),
        @intFromBool(cfg.part1),
        @intFromBool(cfg.part2),
    });

    // =========================================================================
    // STEP 0: Read Roofline & Arithmetic Ceilings (phased pipeline creation so
    //         any bad coopMat pipeline cannot kill earlier measurements)
    // =========================================================================
    std.debug.print("\n=== Step 0: Read Roofline & Arithmetic Ceilings ===\n", .{});
    const b_sink = try Buf.alloc(vk, 65536 * 4);
    var roof_warm_gbs: f64 = 0.0;
    var roof_dram_gbs: f64 = 0.0;
    var ceil_coop_s8_tops: f64 = 12.0;
    if (cfg.roof) {
        const p_roof = createPipe(vk, "mb_read_roofline", &spv_read_roofline, 2, @sizeOf(PcRoof), cfg.trace);
        if (p_roof >= 0) {
            const warm_bytes: usize = 4700 * 1024; // ~4.7 MB (L2-warm)
            const dram_bytes: usize = if (quick) 16 * 1024 * 1024 else 44 * 1024 * 1024; // 44 MB DRAM
            const b_dram = Buf.tryAlloc(vk, dram_bytes) orelse try Buf.alloc(vk, 16 * 1024 * 1024);
            const actual_dram = b_dram.bytes;
            @memset(b_dram.ptr[0..actual_dram], 0x5A);
            const set_r = c.mb_l0_make_set(vk, p_roof, &[_]i32{ b_dram.id, b_sink.id }, 2);
            if (set_r < 0) return error.VkSetFailed;
            const wg_r: u32 = 256;
            // Warm (4.7 MB prefix)
            const pc_w = PcRoof{ .n_vec4 = @intCast(warm_bytes / 16), .stride = wg_r * 256 };
            const us_w = try benchDispatch(vk, p_roof, &[_]i32{set_r}, &pc_w, @sizeOf(PcRoof), wg_r, 1, warmup_sm, iters_sm);
            roof_warm_gbs = (@as(f64, @floatFromInt(warm_bytes)) / (us_w * 1e-6)) / 1e9;
            // DRAM (44 MB full buffer)
            const pc_d = PcRoof{ .n_vec4 = @intCast(actual_dram / 16), .stride = wg_r * 256 };
            const us_d = try benchDispatch(vk, p_roof, &[_]i32{set_r}, &pc_d, @sizeOf(PcRoof), wg_r, 1, warmup_lg, iters_lg);
            roof_dram_gbs = (@as(f64, @floatFromInt(actual_dram)) / (us_d * 1e-6)) / 1e9;
            std.debug.print("  read_roofline  warm ({d:.1} MB): {d:7.1} us  -> {d:6.2} GB/s\n", .{ @as(f64, @floatFromInt(warm_bytes)) / (1024.0 * 1024.0), us_w, roof_warm_gbs });
            std.debug.print("  read_roofline  DRAM ({d:.1} MB): {d:7.1} us  -> {d:6.2} GB/s\n", .{ @as(f64, @floatFromInt(actual_dram)) / (1024.0 * 1024.0), us_d, roof_dram_gbs });
        }
    } else {
        std.debug.print("  read_roofline  : SKIPPED\n", .{});
    }
    {
        const wg_a: u32 = 256;
        const pc_a = PcArith{ .iters = if (quick) 512 else 4096 };
        const ops_per_dispatch_vec: f64 = @as(f64, @floatFromInt(wg_a)) * 256.0 * 64.0 * @as(f64, @floatFromInt(pc_a.iters));

        if (cfg.arith) {
            const p_af32 = createPipe(vk, "mb_arith_f32", &spv_arith_f32, 1, @sizeOf(PcArith), cfg.trace);
            if (p_af32 >= 0) {
                const s_f32 = c.mb_l0_make_set(vk, p_af32, &[_]i32{b_sink.id}, 1);
                if (s_f32 < 0) return error.VkSetFailed;
                const us_f32 = try benchDispatch(vk, p_af32, &[_]i32{s_f32}, &pc_a, @sizeOf(PcArith), wg_a, 1, warmup_lg, iters_lg);
                std.debug.print("  arith_fp32     (vec4 fma):      {d:7.1} us  -> {d:6.3} TFLOPS\n", .{ us_f32, ops_per_dispatch_vec / (us_f32 * 1e-6) / 1e12 });
            }

            const p_af16 = if (caps.has_f16 != 0) createPipe(vk, "mb_arith_f16", &spv_arith_f16, 1, @sizeOf(PcArith), cfg.trace) else -1;
            if (p_af16 >= 0) {
                const s_f16 = c.mb_l0_make_set(vk, p_af16, &[_]i32{b_sink.id}, 1);
                if (s_f16 < 0) return error.VkSetFailed;
                const us_f16 = try benchDispatch(vk, p_af16, &[_]i32{s_f16}, &pc_a, @sizeOf(PcArith), wg_a, 1, warmup_lg, iters_lg);
                std.debug.print("  arith_fp16     (f16vec2 fma):   {d:7.1} us  -> {d:6.3} TFLOPS\n", .{ us_f16, ops_per_dispatch_vec / (us_f16 * 1e-6) / 1e12 });
            } else std.debug.print("  arith_fp16     : UNSUPPORTED on this GPU\n", .{});

            const p_aidot = if (caps.has_idot != 0) createPipe(vk, "mb_arith_idot", &spv_arith_idot, 1, @sizeOf(PcArith), cfg.trace) else -1;
            if (p_aidot >= 0) {
                const s_id = c.mb_l0_make_set(vk, p_aidot, &[_]i32{b_sink.id}, 1);
                if (s_id < 0) return error.VkSetFailed;
                const us_id = try benchDispatch(vk, p_aidot, &[_]i32{s_id}, &pc_a, @sizeOf(PcArith), wg_a, 1, warmup_lg, iters_lg);
                std.debug.print("  arith_idot     (dotPacked4x8):  {d:7.1} us  -> {d:6.3} TOPS\n", .{ us_id, ops_per_dispatch_vec / (us_id * 1e-6) / 1e12 });
            } else std.debug.print("  arith_idot     : UNSUPPORTED on this GPU\n", .{});
        } else {
            std.debug.print("  arith_fp32/16/idot : SKIPPED\n", .{});
        }

        if (!cfg.coop_f16_arith) {
            std.debug.print("  arith_coop_f16 : SKIPPED\n", .{});
        } else {
            const p_acoop_f16 = if (caps.has_coop_f16_64x32x16 != 0) createPipeSg(vk, "mb_arith_coop_f16", &spv_arith_coop_f16, 1, @sizeOf(PcArith), 64, cfg.trace) else -1;
            if (p_acoop_f16 >= 0) {
                const pc_c = PcArith{ .iters = if (quick) 64 else 512 };
                // 2 independent accumulators x 2 (FMA) x 64 x 32 x 16 x iters
                const ops_c: f64 = @as(f64, @floatFromInt(wg_a)) * 2.0 * 2.0 * 64.0 * 32.0 * 16.0 * @as(f64, @floatFromInt(pc_c.iters));
                const s_cf = c.mb_l0_make_set(vk, p_acoop_f16, &[_]i32{b_sink.id}, 1);
                if (s_cf < 0) return error.VkSetFailed;
                const us_cf = try benchDispatch(vk, p_acoop_f16, &[_]i32{s_cf}, &pc_c, @sizeOf(PcArith), wg_a, 1, warmup_lg, iters_lg);
                std.debug.print("  arith_coop_f16 (64x32x16):      {d:7.1} us  -> {d:6.3} TFLOPS\n", .{ us_cf, ops_c / (us_cf * 1e-6) / 1e12 });
            } else std.debug.print("  arith_coop_f16 : UNSUPPORTED on this GPU\n", .{});
        }

        if (!cfg.coop_s8_arith) {
            std.debug.print("  arith_coop_s8  : SKIPPED\n", .{});
        } else {
            const p_acoop_s8 = if (caps.has_coop_s8_64x32x32 != 0) createPipeSg(vk, "mb_arith_coop_s8", &spv_arith_coop_s8, 1, @sizeOf(PcArith), 64, cfg.trace) else -1;
            if (p_acoop_s8 >= 0) {
                const pc_c = PcArith{ .iters = if (quick) 64 else 512 };
                // 2 independent accumulators x 2 (MAC) x 64 x 32 x 32 x iters
                const ops_c: f64 = @as(f64, @floatFromInt(wg_a)) * 2.0 * 2.0 * 64.0 * 32.0 * 32.0 * @as(f64, @floatFromInt(pc_c.iters));
                const s_cs = c.mb_l0_make_set(vk, p_acoop_s8, &[_]i32{b_sink.id}, 1);
                if (s_cs < 0) return error.VkSetFailed;
                const us_cs = try benchDispatch(vk, p_acoop_s8, &[_]i32{s_cs}, &pc_c, @sizeOf(PcArith), wg_a, 1, warmup_lg, iters_lg);
                ceil_coop_s8_tops = ops_c / (us_cs * 1e-6) / 1e12;
                std.debug.print("  arith_coop_s8  (64x32x32):      {d:7.1} us  -> {d:6.3} TOPS\n", .{ us_cs, ceil_coop_s8_tops });
            } else std.debug.print("  arith_coop_s8  : UNSUPPORTED on this GPU\n", .{});
        }

        // Deterministic Step 0 coopMat layout/stride self-tests (StorageBuffer mA + Workgroup mB, C[m,n] = 32*m + n + 1)
        const b_ct_a = try Buf.alloc(vk, 64 * 64 * 2);
        if (cfg.p1 and caps.has_coop_f16_64x32x16 != 0 and caps.has_s16 != 0) {
            const p_tf16 = createPipeSg(vk, "mb_coop_test_f16", &spv_coop_test_f16, 2, 0, 64, cfg.trace);
            if (p_tf16 >= 0) {
                const ga_h = b_ct_a.asU16();
                @memset(ga_h[0 .. 64 * 32], 0);
                for (0..64) |m| {
                    ga_h[m * 32 + 0] = f32ToF16(1.0);
                    ga_h[m * 32 + 1] = f32ToF16(@floatFromInt(m));
                    ga_h[m * 32 + 31] = f32ToF16(1.0);
                }
                const s_tf = c.mb_l0_make_set(vk, p_tf16, &[_]i32{ b_ct_a.id, b_sink.id }, 2);
                if (s_tf < 0) return error.VkSetFailed;
                @memset(b_sink.ptr[0 .. 64 * 32 * 4], 0);
                if (c.mb_l0_begin(vk) != 0) return error.VkBeginFailed;
                c.mb_l0_dispatch(vk, p_tf16, s_tf, @ptrCast(&caps), 0, 1, 1, 1);
                if (c.mb_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                const out_f = b_sink.asF32();
                var n_bad: usize = 0;
                for (0..64) |m| {
                    for (0..32) |n| {
                        const want: f32 = @floatFromInt(32 * m + n + 1);
                        const got = out_f[m * 32 + n];
                        if (got != want) {
                            if (n_bad < 6) {
                                std.debug.print("  coop_test_f16 mismatch [{d},{d}]: got={d:.1} want={d:.1}\n", .{ m, n, got, want });
                            }
                            n_bad += 1;
                        }
                    }
                }
                if (n_bad == 0) {
                    std.debug.print("  coop_test_f16  (64x32x16 gA):   PASS (2048/2048 exact)\n", .{});
                } else {
                    acc_fails += 1;
                    std.debug.print("ACCURACY FAIL coop_test_f16: {d}/2048 mismatches (continuing)\n", .{n_bad});
                }
            }
        }
        if (cfg.p2 and caps.has_coop_s8_64x32x32 != 0 and caps.has_s8 != 0) {
            const p_ts8 = createPipeSg(vk, "mb_coop_test_s8", &spv_coop_test_s8, 2, 0, 64, cfg.trace);
            if (p_ts8 >= 0) {
                const ga_i = b_ct_a.asI8();
                @memset(ga_i[0 .. 64 * 64], 0);
                for (0..64) |m| {
                    ga_i[m * 64 + 0] = 1;
                    ga_i[m * 64 + 1] = @intCast(m);
                    ga_i[m * 64 + 63] = 1;
                }
                const s_ts = c.mb_l0_make_set(vk, p_ts8, &[_]i32{ b_ct_a.id, b_sink.id }, 2);
                if (s_ts < 0) return error.VkSetFailed;
                @memset(b_sink.ptr[0 .. 64 * 32 * 4], 0);
                if (c.mb_l0_begin(vk) != 0) return error.VkBeginFailed;
                c.mb_l0_dispatch(vk, p_ts8, s_ts, @ptrCast(&caps), 0, 1, 1, 1);
                if (c.mb_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                const out_i = b_sink.asI32();
                var n_bad: usize = 0;
                for (0..64) |m| {
                    for (0..32) |n| {
                        const want: i32 = @intCast(32 * m + n + 1);
                        const got = out_i[m * 32 + n];
                        if (got != want) {
                            if (n_bad < 6) {
                                std.debug.print("  coop_test_s8  mismatch [{d},{d}]: got={d} want={d}\n", .{ m, n, got, want });
                            }
                            n_bad += 1;
                        }
                    }
                }
                if (n_bad == 0) {
                    std.debug.print("  coop_test_s8   (64x32x32 gA):   PASS (2048/2048 exact)\n", .{});
                } else {
                    acc_fails += 1;
                    std.debug.print("ACCURACY FAIL coop_test_s8: {d}/2048 mismatches (continuing)\n", .{n_bad});
                }
            }
        }
    }

    if (!cfg.part1 and !cfg.part2) {
        if (acc_fails == 0) {
            std.debug.print("\nDONE (Step 0 only, all accuracy checks passed).\n", .{});
            return 0;
        } else {
            std.debug.print("\nDONE (FAILED: {d} accuracy check failure(s) in Step 0).\n", .{acc_fails});
            return 1;
        }
    }

    // Shared activation & output buffers (sized for max M=512, max K=8192, max N=4096)
    const MAX_M: usize = 512;
    const EXP_MAX_M: usize = 256;
    const MAX_K: usize = 8192;
    const MAX_N: usize = 4096;
    const b_x_f32 = try Buf.alloc(vk, MAX_M * MAX_K * 4);
    const b_x_f16 = try Buf.alloc(vk, MAX_M * MAX_K * 2);
    const b_x_i8 = try Buf.alloc(vk, MAX_M * MAX_K);
    const b_x_sc = try Buf.alloc(vk, MAX_M * (MAX_K / 128) * 4);
    const b_x_sum = try Buf.alloc(vk, MAX_M * (MAX_K / 128) * 4);
    const b_y_f32 = try Buf.alloc(vk, EXP_MAX_M * 2048 * 4);
    const b_y_bf16 = try Buf.alloc(vk, MAX_M * MAX_N * 2);

    var prng = std.Random.DefaultPrng.init(0x2026_1222_ABCD);
    const rng = prng.random();
    const alloc = std.heap.c_allocator;

    const ref_buf = try alloc.alloc(f64, MAX_M * MAX_N);
    defer alloc.free(ref_buf);
    const x_host = try alloc.alloc(f32, MAX_M * MAX_K);
    defer alloc.free(x_host);
    const x_f16_host = try alloc.alloc(u16, MAX_M * MAX_K);
    defer alloc.free(x_f16_host);
    const x_i8_host = try alloc.alloc(i8, MAX_M * MAX_K);
    defer alloc.free(x_i8_host);
    const x_sc_host = try alloc.alloc(f32, MAX_M * (MAX_K / 128));
    defer alloc.free(x_sc_host);
    const x_sum_host = try alloc.alloc(i32, MAX_M * (MAX_K / 128));
    defer alloc.free(x_sum_host);

    // =========================================================================
    // PART 1: PTQ Expert Benchmarks (1-plane & 2-plane: gate_up & down)
    // =========================================================================
    if (cfg.part1) {
        const p_exp_m2 = if (cfg.base) createPipe(vk, "mb_exp_base_m2", &spv_exp_base_m2, 3, @sizeOf(PcExp), cfg.trace) else -1;
        const p_exp_mb = if (cfg.base) createPipe(vk, "mb_exp_base_mb", &spv_exp_base_mb, 3, @sizeOf(PcExp), cfg.trace) else -1;
        const p_exp_pr45 = [4]i32{
            if (cfg.pr45 and caps.has_idot != 0) createPipe(vk, "mb_exp_pr45_m1", &spv_exp_pr45_m1, 4, @sizeOf(PcExp), cfg.trace) else -1,
            if (cfg.pr45 and caps.has_idot != 0) createPipe(vk, "mb_exp_pr45_m2", &spv_exp_pr45_m2, 4, @sizeOf(PcExp), cfg.trace) else -1,
            if (cfg.pr45 and caps.has_idot != 0) createPipe(vk, "mb_exp_pr45_m4", &spv_exp_pr45_m4, 4, @sizeOf(PcExp), cfg.trace) else -1,
            if (cfg.pr45 and caps.has_idot != 0) createPipe(vk, "mb_exp_pr45_slm_m4", &spv_exp_pr45_slm_m4, 4, @sizeOf(PcExp), cfg.trace) else -1,
        };
        const p_exp_arma = [3]i32{
            if (cfg.arma and caps.has_f16 != 0 and caps.has_s16 != 0) createPipe(vk, "mb_exp_arma_f16_m1", &spv_exp_arma_m1, 3, @sizeOf(PcExp), cfg.trace) else -1,
            if (cfg.arma and caps.has_f16 != 0 and caps.has_s16 != 0) createPipe(vk, "mb_exp_arma_f16_m2", &spv_exp_arma_m2, 3, @sizeOf(PcExp), cfg.trace) else -1,
            if (cfg.arma and caps.has_f16 != 0 and caps.has_s16 != 0) createPipe(vk, "mb_exp_arma_f16_m4", &spv_exp_arma_m4, 3, @sizeOf(PcExp), cfg.trace) else -1,
        };
        const p_exp_armb = [3]i32{
            if (cfg.armb and caps.has_idot != 0) createPipe(vk, "mb_exp_armb_m1", &spv_exp_armb_m1, 5, @sizeOf(PcExp), cfg.trace) else -1,
            if (cfg.armb and caps.has_idot != 0) createPipe(vk, "mb_exp_armb_m2", &spv_exp_armb_m2, 5, @sizeOf(PcExp), cfg.trace) else -1,
            if (cfg.armb and caps.has_idot != 0) createPipe(vk, "mb_exp_armb_m4", &spv_exp_armb_m4, 5, @sizeOf(PcExp), cfg.trace) else -1,
        };
        const p_exp_k64 = [8]i32{
            if (cfg.k64) createPipe(vk, "mb_exp_k64_fp32_m1", &spv_exp_k64_m1, 4, @sizeOf(PcExp), cfg.trace) else -1,
            if (cfg.k64) createPipe(vk, "mb_exp_k64_fp32_m2", &spv_exp_k64_m2, 4, @sizeOf(PcExp), cfg.trace) else -1,
            if (cfg.k64) createPipe(vk, "mb_exp_k64_fp32_m4", &spv_exp_k64_m4, 4, @sizeOf(PcExp), cfg.trace) else -1,
            if (cfg.k64 and caps.has_idot != 0) createPipe(vk, "mb_exp_k64_slm_m4", &spv_exp_k64_slm_m4, 5, @sizeOf(PcExp), cfg.trace) else -1,
            if (cfg.k64 and caps.has_idot != 0) createPipe(vk, "mb_exp_k64_slm_m8", &spv_exp_k64_slm_m8, 5, @sizeOf(PcExp), cfg.trace) else -1,
            if (cfg.k64 and caps.has_idot != 0) createPipe(vk, "mb_exp_k64_idot_m1", &spv_exp_k64_idot_m1, 5, @sizeOf(PcExp), cfg.trace) else -1,
            if (cfg.k64 and caps.has_idot != 0) createPipe(vk, "mb_exp_k64_idot_m2", &spv_exp_k64_idot_m2, 5, @sizeOf(PcExp), cfg.trace) else -1,
            if (cfg.k64 and caps.has_idot != 0) createPipe(vk, "mb_exp_k64_idot_m4", &spv_exp_k64_idot_m4, 5, @sizeOf(PcExp), cfg.trace) else -1,
        };

        const ExpCase = struct {
            name: []const u8,
            n: u32,
            k: u32,
            planes: u32,
            mode: u32, // 0=plain down, 1=fused gate_up
        };
        const exp_cases = [_]ExpCase{
            .{ .name = "exp1p_gate_up", .n = 512, .k = 2048, .planes = 1, .mode = 1 },
            .{ .name = "exp1p_down", .n = 2048, .k = 512, .planes = 1, .mode = 0 },
            .{ .name = "exp2p_gate_up", .n = 512, .k = 2048, .planes = 2, .mode = 1 },
            .{ .name = "exp2p_down", .n = 2048, .k = 512, .planes = 2, .mode = 0 },
        };
        const exp_ms = [_]u32{ 1, 2, 4, 16, 64, 256 };

        std.debug.print("\n=== Part 1: Expert Kernels (1P & 2P PTQ, L2-warm + DRAM ring at M=1,2) ===\n", .{});
        std.debug.print("part1_pipes: base={} pr45={} armA={} armB={} k64={}\n", .{
            @intFromBool(p_exp_m2 >= 0 and p_exp_mb >= 0),
            @intFromBool(p_exp_pr45[0] >= 0),
            @intFromBool(p_exp_arma[0] >= 0),
            @intFromBool(p_exp_armb[0] >= 0),
            @intFromBool(p_exp_k64[0] >= 0),
        });
        std.debug.print("{s:<14} {s:>4} {s:>5} | {s:<14} | {s:>8} | {s:>7} | {s:>6} | {s:>7} | {s:>7} | {s:>8} | {s:>8}\n", .{
            "shape", "M", "ring", "arm", "us", "GB/s", "%roof", "vsBase", "vsPR45", "maxRel", "rmsRel",
        });

        for (exp_cases) |ec| {
        const rows_total: usize = @as(usize, ec.n) * (if (ec.mode != 0) @as(usize, 2) else @as(usize, 1));
        const nb: usize = ec.k / 128;
        const row_words: usize = nb * 7 * ec.planes;
        const w_bytes: usize = rows_total * row_words * 4;

        // Allocate ring for DRAM streaming (~44 MB target for M=1,2 on 1P; cap gracefully if tight)
        const want_ring: usize = if (quick) 4 else @min(@as(usize, 32), @max(@as(usize, 2), (44 * 1024 * 1024 + w_bytes - 1) / w_bytes));
        var w_ring: [32]Buf = undefined;
        w_ring[0] = try Buf.alloc(vk, w_bytes);
        var ring_len: usize = 1;

        const w_k64_words: usize = rows_total * nb * 6;
        const w_k64_bytes: usize = w_k64_words * 4;
        const w_k64_sc_words: usize = rows_total * (nb / 2);
        const w_k64_sc_bytes: usize = w_k64_sc_words * 4;
        var w_k64_ring: [32]Buf = undefined;
        var w_k64_sc_ring: [32]Buf = undefined;
        var k64_ring_len: usize = 0;

        // Generate synthetic X [EXP_MAX_M, ec.k] in cached host RAM, then copy once to GPU
        const n_x = EXP_MAX_M * ec.k;
        for (0..n_x) |i| {
            const v: f32 = (rng.float(f32) * 2.0 - 1.0) * 1.25;
            const h = f32ToF16(v);
            x_f16_host[i] = h;
            x_host[i] = f16ToF32(h); // exact fp16 inputs so Arm A & P1 compare cleanly
        }
        quantizeXInt8(x_host[0..n_x], EXP_MAX_M, ec.k, 128, x_i8_host[0..n_x], x_sc_host[0 .. EXP_MAX_M * nb], x_sum_host[0 .. EXP_MAX_M * nb]);
        @memcpy(b_x_f32.asF32()[0..n_x], x_host[0..n_x]);
        @memcpy(b_x_f16.asU16()[0..n_x], x_f16_host[0..n_x]);
        @memcpy(b_x_i8.asI8()[0..n_x], x_i8_host[0..n_x]);
        @memcpy(b_x_sc.asF32()[0 .. EXP_MAX_M * nb], x_sc_host[0 .. EXP_MAX_M * nb]);
        @memcpy(b_x_sum.asI32()[0 .. EXP_MAX_M * nb], x_sum_host[0 .. EXP_MAX_M * nb]);

        const w_fp32 = try alloc.alloc(f32, rows_total * ec.k);
        defer alloc.free(w_fp32);
        const w_packed_host = try alloc.alloc(u32, rows_total * row_words);
        defer alloc.free(w_packed_host);
        const w_k64_host: []u32 = if (ec.planes == 1 and cfg.k64) try alloc.alloc(u32, w_k64_words) else &.{};
        defer if (ec.planes == 1 and cfg.k64) alloc.free(w_k64_host);
        const w_k64_sc_host: []u32 = if (ec.planes == 1 and cfg.k64) try alloc.alloc(u32, w_k64_sc_words) else &.{};
        defer if (ec.planes == 1 and cfg.k64) alloc.free(w_k64_sc_host);
        if (ec.planes == 1 and cfg.k64) @memset(w_k64_sc_host, 0);
        var trits128: [128]u8 = undefined;
        for (0..rows_total) |r| {
            for (0..nb) |blk| {
                @memset(w_fp32[r * ec.k + blk * 128 .. r * ec.k + (blk + 1) * 128], 0.0);
                for (0..ec.planes) |pl| {
                    const d_raw: f32 = (if (pl == 0) @as(f32, 0.03) else @as(f32, 0.01)) + rng.float(f32) * 0.02;
                    const d_h = f32ToF16(d_raw);
                    const d_f = f16ToF32(d_h);
                    if (ec.planes == 1) {
                        // Exact K=64 nonzeros/128 (shuffled) so K=64 and PTQ1_0 share identical weights & reference!
                        for (0..64) |j| trits128[j] = if (rng.uintLessThan(u32, 2) == 0) 0 else 2;
                        for (64..128) |j| trits128[j] = 1;
                        var sh_i: usize = 127;
                        while (sh_i > 0) : (sh_i -= 1) {
                            const sw = rng.uintLessThan(usize, sh_i + 1);
                            const tmp = trits128[sh_i];
                            trits128[sh_i] = trits128[sw];
                            trits128[sw] = tmp;
                        }
                        for (0..128) |j| {
                            w_fp32[r * ec.k + blk * 128 + j] = (@as(f32, @floatFromInt(@as(i32, trits128[j]) - 1))) * d_f;
                        }
                        if (cfg.k64) {
                            const koff = (r * nb + blk) * 6;
                            packK64Plane128(&trits128, w_k64_host[koff .. koff + 6]);
                            const sc_idx = r * (nb / 2) + (blk >> 1);
                            if ((blk & 1) == 0) {
                                w_k64_sc_host[sc_idx] |= @as(u32, d_h);
                            } else {
                                w_k64_sc_host[sc_idx] |= @as(u32, d_h) << 16;
                            }
                        }
                    } else {
                        for (0..128) |j| {
                            // ~50% zeros like Sinkguard
                            const rv = rng.uintLessThan(u32, 4);
                            const t: u8 = if (rv == 0) 0 else if (rv == 1) 2 else 1;
                            trits128[j] = t;
                            w_fp32[r * ec.k + blk * 128 + j] += (@as(f32, @floatFromInt(@as(i32, t) - 1))) * d_f;
                        }
                    }
                    const off = r * row_words + (blk * ec.planes + pl) * 7;
                    packPtqPlane128(&trits128, d_h, w_packed_host[off .. off + 7]);
                }
            }
        }
        const w_host_bytes = std.mem.sliceAsBytes(w_packed_host);
        @memcpy(w_ring[0].ptr[0..w_bytes], w_host_bytes);
        // Populate ring copies for DRAM streaming (only on 1P to stay well within host BAR1)
        if (ec.planes == 1) {
            while (ring_len < want_ring) : (ring_len += 1) {
                if (Buf.tryAlloc(vk, w_bytes)) |rb| {
                    @memcpy(rb.ptr[0..w_bytes], w_host_bytes);
                    w_ring[ring_len] = rb;
                } else break;
            }
            if (cfg.k64) {
                const k64_bytes_slice = std.mem.sliceAsBytes(w_k64_host);
                const k64_sc_slice = std.mem.sliceAsBytes(w_k64_sc_host);
                while (k64_ring_len < ring_len) : (k64_ring_len += 1) {
                    const bw = Buf.tryAlloc(vk, w_k64_bytes) orelse break;
                    const bs = Buf.tryAlloc(vk, w_k64_sc_bytes) orelse break;
                    @memcpy(bw.ptr[0..w_k64_bytes], k64_bytes_slice);
                    @memcpy(bs.ptr[0..w_k64_sc_bytes], k64_sc_slice);
                    w_k64_ring[k64_ring_len] = bw;
                    w_k64_sc_ring[k64_ring_len] = bs;
                }
            }
        }

        // Compute FP64 CPU reference for all EXP_MAX_M tokens (in cached host RAM!)
        for (0..EXP_MAX_M) |m| {
            const xm = x_host[m * ec.k .. (m + 1) * ec.k];
            for (0..ec.n) |col| {
                var g: f64 = 0.0;
                const wg = w_fp32[col * ec.k .. (col + 1) * ec.k];
                for (0..ec.k) |j| g += @as(f64, wg[j]) * @as(f64, xm[j]);
                if (ec.mode == 0) {
                    ref_buf[m * ec.n + col] = g;
                } else {
                    var u: f64 = 0.0;
                    const wu = w_fp32[(ec.n + col) * ec.k .. (ec.n + col + 1) * ec.k];
                    for (0..ec.k) |j| u += @as(f64, wu[j]) * @as(f64, xm[j]);
                    ref_buf[m * ec.n + col] = siluF64(g) * u;
                }
            }
        }

        // Run both L2-warm (ring=1) for all M, and DRAM-ring for M=1,2 on 1P
        const ring_modes = [_]usize{ 1, if (ring_len > 1) ring_len else 0 };
        for (ring_modes) |use_ring| {
            if (use_ring == 0) continue;
            const roof = if (use_ring > 1) roof_dram_gbs else roof_warm_gbs;
            for (exp_ms) |m_tok| {
                if (use_ring > 1 and m_tok > 2) continue;
                const wu = if (m_tok <= 4) warmup_sm else warmup_lg;
                const it = if (m_tok <= 4) iters_sm else iters_lg;
                const pc = PcExp{ .n = ec.n, .k = ec.k, .planes = ec.planes, .mode = ec.mode, .m_tok = m_tok };
                const bytes_moved: f64 = @as(f64, @floatFromInt(w_bytes + m_tok * ec.k * 2 + m_tok * ec.n * 4));

                const evalExp = struct {
                    fn run(
                        _vk: *anyopaque,
                        _pipe: i32,
                        _tpl: []const i32,
                        _w_slot: usize,
                        _w_ring: []const Buf,
                        _pc: PcExp,
                        _gx: u32,
                        _gy: u32,
                        _y_buf: Buf,
                        _ref: []const f64,
                        _wu: usize,
                        _it: usize,
                        _max_rms: f64,
                        _shape: []const u8,
                        _name: []const u8,
                        _acc_fails: *usize,
                    ) !struct { us: f64, err: ErrStats, ok: bool } {
                        var sets: [32]i32 = undefined;
                        var ids: [8]i32 = undefined;
                        for (0.._w_ring.len) |ri| {
                            @memcpy(ids[0.._tpl.len], _tpl);
                            ids[_w_slot] = _w_ring[ri].id;
                            sets[ri] = c.mb_l0_make_set(_vk, _pipe, &ids, @intCast(_tpl.len));
                            if (sets[ri] < 0) return error.VkSetFailed;
                        }
                        @memset(_y_buf.ptr[0 .. _pc.m_tok * _pc.n * 4], 0);
                        if (c.mb_l0_begin(_vk) != 0) return error.VkBeginFailed;
                        c.mb_l0_dispatch(_vk, _pipe, sets[0], &_pc, @sizeOf(PcExp), _gx, _gy, 1);
                        submitWaitOrErr(_vk) catch |e| {
                            if (e == error.VkTimeout) {
                                _acc_fails.* += 1;
                                std.debug.print("TIMEOUT {s} M={} ring={} {s} (skipping)\n", .{ _shape, _pc.m_tok, _w_ring.len, _name });
                                return .{ .us = -1.0, .err = .{ .max_rel = 0.0, .rms_rel = 0.0 }, .ok = false };
                            }
                            return e;
                        };
                        const err = checkErrF32(_y_buf.asF32(), _ref, _pc.m_tok * _pc.n);
                        if (!(err.rms_rel <= _max_rms)) {
                            _acc_fails.* += 1;
                            std.debug.print("ACCURACY FAIL {s} M={} ring={} {s} max_rel={e:.2} rms_rel={e:.2} > {d:.4} worst[{d}]={e:.3} vs {e:.3} (continuing)\n", .{ _shape, _pc.m_tok, _w_ring.len, _name, err.max_rel, err.rms_rel, _max_rms, err.worst_idx, err.worst_got, err.worst_ref });
                            return .{ .us = 0.0, .err = err, .ok = false };
                        }
                        const us = benchDispatch(_vk, _pipe, sets[0.._w_ring.len], &_pc, @sizeOf(PcExp), _gx, _gy, _wu, _it) catch |e| {
                            if (e == error.VkTimeout) {
                                _acc_fails.* += 1;
                                std.debug.print("TIMEOUT {s} M={} ring={} {s} during timing (skipping)\n", .{ _shape, _pc.m_tok, _w_ring.len, _name });
                                return .{ .us = -1.0, .err = err, .ok = false };
                            }
                            return e;
                        };
                        return .{ .us = us, .err = err, .ok = true };
                    }
                    fn runPair(
                        _vk: *anyopaque,
                        _pipe: i32,
                        _tpl: []const i32,
                        _w_slot: usize,
                        _sc_slot: usize,
                        _w_ring: []const Buf,
                        _sc_ring: []const Buf,
                        _pc: PcExp,
                        _gx: u32,
                        _gy: u32,
                        _y_buf: Buf,
                        _ref: []const f64,
                        _wu: usize,
                        _it: usize,
                        _max_rms: f64,
                        _shape: []const u8,
                        _name: []const u8,
                        _acc_fails: *usize,
                    ) !struct { us: f64, err: ErrStats, ok: bool } {
                        var sets: [32]i32 = undefined;
                        var ids: [8]i32 = undefined;
                        for (0.._w_ring.len) |ri| {
                            @memcpy(ids[0.._tpl.len], _tpl);
                            ids[_w_slot] = _w_ring[ri].id;
                            ids[_sc_slot] = _sc_ring[ri].id;
                            sets[ri] = c.mb_l0_make_set(_vk, _pipe, &ids, @intCast(_tpl.len));
                            if (sets[ri] < 0) return error.VkSetFailed;
                        }
                        @memset(_y_buf.ptr[0 .. _pc.m_tok * _pc.n * 4], 0);
                        if (c.mb_l0_begin(_vk) != 0) return error.VkBeginFailed;
                        c.mb_l0_dispatch(_vk, _pipe, sets[0], &_pc, @sizeOf(PcExp), _gx, _gy, 1);
                        submitWaitOrErr(_vk) catch |e| {
                            if (e == error.VkTimeout) {
                                _acc_fails.* += 1;
                                std.debug.print("TIMEOUT {s} M={} ring={} {s} (skipping)\n", .{ _shape, _pc.m_tok, _w_ring.len, _name });
                                return .{ .us = -1.0, .err = .{ .max_rel = 0.0, .rms_rel = 0.0 }, .ok = false };
                            }
                            return e;
                        };
                        const err = checkErrF32(_y_buf.asF32(), _ref, _pc.m_tok * _pc.n);
                        if (!(err.rms_rel <= _max_rms)) {
                            _acc_fails.* += 1;
                            std.debug.print("ACCURACY FAIL {s} M={} ring={} {s} max_rel={e:.2} rms_rel={e:.2} > {d:.4} worst[{d}]={e:.3} vs {e:.3} (continuing)\n", .{ _shape, _pc.m_tok, _w_ring.len, _name, err.max_rel, err.rms_rel, _max_rms, err.worst_idx, err.worst_got, err.worst_ref });
                            return .{ .us = 0.0, .err = err, .ok = false };
                        }
                        const us = benchDispatch(_vk, _pipe, sets[0.._w_ring.len], &_pc, @sizeOf(PcExp), _gx, _gy, _wu, _it) catch |e| {
                            if (e == error.VkTimeout) {
                                _acc_fails.* += 1;
                                std.debug.print("TIMEOUT {s} M={} ring={} {s} during timing (skipping)\n", .{ _shape, _pc.m_tok, _w_ring.len, _name });
                                return .{ .us = -1.0, .err = err, .ok = false };
                            }
                            return e;
                        };
                        return .{ .us = us, .err = err, .ok = true };
                    }
                    fn fmtErr(buf: *[16]u8, v: f64) []const u8 {
                        if (v >= 0.0 and v < 100.0) {
                            return std.fmt.bufPrint(buf, "{d:8.5}", .{v}) catch "err";
                        }
                        return std.fmt.bufPrint(buf, "{e:8.1}", .{v}) catch "nan";
                    }
                    fn printRow(
                        shape_name: []const u8,
                        m: u32,
                        ring: usize,
                        arm_name: []const u8,
                        us: f64,
                        ok: bool,
                        bytes_f: f64,
                        roof_gbs: f64,
                        base_us: f64,
                        pr45_us: f64,
                        err: ErrStats,
                    ) void {
                        var b_max: [16]u8 = undefined;
                        var b_rms: [16]u8 = undefined;
                        const s_max = fmtErr(&b_max, err.max_rel);
                        const s_rms = fmtErr(&b_rms, err.rms_rel);
                        if (!ok) {
                            const tag = if (us < 0.0) "TIMEOUT" else "ACCFAIL";
                            std.debug.print("{s:<14} {d:>4} {d:>5} | {s:<14} | {s:>8} | {s:>7} | {s:>6} | {s:>7} | {s:>7} | {s:>8} | {s:>8}\n", .{
                                shape_name, m, ring, arm_name, tag, "-", "-", "-", "-", s_max, s_rms,
                            });
                            return;
                        }
                        const gbs = (bytes_f / (us * 1e-6)) / 1e9;
                        var b_roof: [16]u8 = undefined;
                        var b_base: [16]u8 = undefined;
                        var b_pr45: [16]u8 = undefined;
                        const s_roof = if (roof_gbs > 0.0) (std.fmt.bufPrint(&b_roof, "{d:5.1}%", .{100.0 * gbs / roof_gbs}) catch "-") else "-";
                        const s_base = if (base_us > 0.0) (std.fmt.bufPrint(&b_base, "{d:6.2}x", .{base_us / us}) catch "-") else "-";
                        const s_pr45 = if (pr45_us > 0.0) (std.fmt.bufPrint(&b_pr45, "{d:6.2}x", .{pr45_us / us}) catch "-") else "-";
                        std.debug.print("{s:<14} {d:>4} {d:>5} | {s:<14} | {d:8.1} | {d:7.2} | {s:>6} | {s:>7} | {s:>7} | {s:>8} | {s:>8}\n", .{
                            shape_name, m, ring, arm_name, us, gbs, s_roof, s_base, s_pr45, s_max, s_rms,
                        });
                    }
                };

                // 1. Base FP32
                var base_us: f64 = 0.0;
                var base_ok = false;
                var base_ran = false;
                var base_err: ErrStats = .{ .max_rel = 0.0, .rms_rel = 0.0 };
                const base_pipe = if (m_tok <= 2) p_exp_m2 else p_exp_mb;
                if (base_pipe >= 0) {
                    const base_gx: u32 = if (m_tok <= 2)
                        (if (ec.mode == 0) (ec.n + 7) / 8 else (ec.n + 3) / 4)
                    else
                        (if (ec.mode == 0) (ec.n + 3) / 4 else (ec.n + 1) / 2);
                    const base_gy: u32 = if (m_tok <= 2) 1 else m_tok / 4;
                    const base_res = try evalExp.run(vk, base_pipe, &[_]i32{ b_x_f32.id, 0, b_y_f32.id }, 1, w_ring[0..use_ring], pc, base_gx, base_gy, b_y_f32, ref_buf, wu, it, 1e-3, ec.name, "exp_base", &acc_fails);
                    base_ran = true;
                    base_ok = base_res.ok;
                    base_us = if (base_res.ok) base_res.us else 0.0;
                    base_err = base_res.err;
                }

                // 2. PR45 (signed dotPacked4x8EXT)
                var pr45_us: f64 = 0.0;
                const pr45_pipe: i32 = if (m_tok == 1) p_exp_pr45[0] else if (m_tok == 2) p_exp_pr45[1] else if (m_tok == 4) p_exp_pr45[2] else p_exp_pr45[3];
                if (pr45_pipe >= 0) {
                    const pr45_gx: u32 = if (m_tok <= 4) (ec.n + 15) / 16 else (ec.n + 63) / 64;
                    const pr45_gy: u32 = if (m_tok <= 4) 1 else m_tok / 4;
                    const r = try evalExp.run(vk, pr45_pipe, &[_]i32{ b_x_i8.id, b_x_sc.id, 0, b_y_f32.id }, 2, w_ring[0..use_ring], pc, pr45_gx, pr45_gy, b_y_f32, ref_buf, wu, it, 5e-2, ec.name, "pr45_idot", &acc_fails);
                    pr45_us = if (r.ok) r.us else 0.0;
                    if (base_ran) evalExp.printRow(ec.name, m_tok, use_ring, "base_fp32", base_us, base_ok, bytes_moved, roof, base_us, pr45_us, base_err);
                    evalExp.printRow(ec.name, m_tok, use_ring, "pr45_idot", r.us, r.ok, bytes_moved, roof, base_us, pr45_us, r.err);
                } else if (base_ran) {
                    evalExp.printRow(ec.name, m_tok, use_ring, "base_fp32", base_us, base_ok, bytes_moved, roof, base_us, 0.0, base_err);
                }

                // 3. Arm A (f16vec2 0x6400, exact format; 4-lane 16c/WG, uvec2 SLM M_TILE=4 at M>=4)
                const arma_pipe: i32 = if (m_tok == 1) p_exp_arma[0] else if (m_tok == 2) p_exp_arma[1] else p_exp_arma[2];
                if (arma_pipe >= 0) {
                    const arma_gx: u32 = (ec.n + 15) / 16;
                    const arma_gy: u32 = if (m_tok <= 4) 1 else m_tok / 4;
                    const r = try evalExp.run(vk, arma_pipe, &[_]i32{ b_x_f16.id, 0, b_y_f32.id }, 1, w_ring[0..use_ring], pc, arma_gx, arma_gy, b_y_f32, ref_buf, wu, it, 1e-2, ec.name, "armA_f16", &acc_fails);
                    evalExp.printRow(ec.name, m_tok, use_ring, "armA_f16", r.us, r.ok, bytes_moved, roof, base_us, pr45_us, r.err);
                }

                // 4. Arm B (mixed dotPacked4x8AccSatEXT + sum(x); M<=4 only, slm4/slm8 dropped as PR45 covers batched int8)
                if (m_tok <= 4) {
                    const armb_pipe: i32 = if (m_tok == 1) p_exp_armb[0] else if (m_tok == 2) p_exp_armb[1] else p_exp_armb[2];
                    if (armb_pipe >= 0) {
                        const r = try evalExp.run(vk, armb_pipe, &[_]i32{ b_x_i8.id, b_x_sc.id, b_x_sum.id, 0, b_y_f32.id }, 3, w_ring[0..use_ring], pc, (ec.n + 15) / 16, 1, b_y_f32, ref_buf, wu, it, 5e-2, ec.name, "armB_idot", &acc_fails);
                        evalExp.printRow(ec.name, m_tok, use_ring, "armB_idot", r.us, r.ok, bytes_moved, roof, base_us, pr45_us, r.err);
                    }
                }

                // 4b. Fixed-K=64 one-plane expert arm (24 B [16 B nz, 8 B signs] paired as 3 uvec4 + packed u16 scales = 26 B/blk)
                if (ec.planes == 1 and k64_ring_len > 0) {
                    const use_k64_ring = @min(use_ring, k64_ring_len);
                    const k64_bytes_fp32: f64 = @as(f64, @floatFromInt(w_k64_bytes + w_k64_sc_bytes + m_tok * ec.k * 4 + m_tok * ec.n * 4));
                    const k64_bytes_i8: f64 = @as(f64, @floatFromInt(w_k64_bytes + w_k64_sc_bytes + m_tok * ec.k + m_tok * ec.n * 4));
                    if (m_tok <= 4) {
                        const k64_pipe: i32 = if (m_tok == 1) p_exp_k64[0] else if (m_tok == 2) p_exp_k64[1] else p_exp_k64[2];
                        if (k64_pipe >= 0) {
                            const k64_gx: u32 = if (ec.mode == 0) (ec.n + 7) / 8 else (ec.n + 3) / 4;
                            const r = try evalExp.runPair(vk, k64_pipe, &[_]i32{ b_x_f32.id, 0, 0, b_y_f32.id }, 1, 2, w_k64_ring[0..use_k64_ring], w_k64_sc_ring[0..use_k64_ring], pc, k64_gx, 1, b_y_f32, ref_buf, wu, it, 1e-3, ec.name, "k64_fp32", &acc_fails);
                            evalExp.printRow(ec.name, m_tok, use_k64_ring, "k64_fp32", r.us, r.ok, k64_bytes_fp32, roof, base_us, pr45_us, r.err);
                        }
                        const k64i_pipe: i32 = if (m_tok == 1) p_exp_k64[5] else if (m_tok == 2) p_exp_k64[6] else p_exp_k64[7];
                        if (k64i_pipe >= 0) {
                            const r = try evalExp.runPair(vk, k64i_pipe, &[_]i32{ b_x_i8.id, b_x_sc.id, 0, 0, b_y_f32.id }, 2, 3, w_k64_ring[0..use_k64_ring], w_k64_sc_ring[0..use_k64_ring], pc, (ec.n + 15) / 16, 1, b_y_f32, ref_buf, wu, it, 5e-2, ec.name, "k64_idot", &acc_fails);
                            evalExp.printRow(ec.name, m_tok, use_k64_ring, "k64_idot", r.us, r.ok, k64_bytes_i8, roof, base_us, pr45_us, r.err);
                        }
                    } else {
                        if (p_exp_k64[3] >= 0) {
                            const r = try evalExp.runPair(vk, p_exp_k64[3], &[_]i32{ b_x_i8.id, b_x_sc.id, 0, 0, b_y_f32.id }, 2, 3, w_k64_ring[0..use_k64_ring], w_k64_sc_ring[0..use_k64_ring], pc, (ec.n + 63) / 64, m_tok / 4, b_y_f32, ref_buf, wu, it, 5e-2, ec.name, "k64_slm4", &acc_fails);
                            evalExp.printRow(ec.name, m_tok, use_k64_ring, "k64_slm4", r.us, r.ok, k64_bytes_i8, roof, base_us, pr45_us, r.err);
                        }
                        if (p_exp_k64[4] >= 0 and (m_tok % 8 == 0)) {
                            const r = try evalExp.runPair(vk, p_exp_k64[4], &[_]i32{ b_x_i8.id, b_x_sc.id, 0, 0, b_y_f32.id }, 2, 3, w_k64_ring[0..use_k64_ring], w_k64_sc_ring[0..use_k64_ring], pc, (ec.n + 63) / 64, m_tok / 8, b_y_f32, ref_buf, wu, it, 5e-2, ec.name, "k64_slm8", &acc_fails);
                            evalExp.printRow(ec.name, m_tok, use_k64_ring, "k64_slm8", r.us, r.ok, k64_bytes_i8, roof, base_us, pr45_us, r.err);
                        }
                    }
                }
            }
        }
    }
    }

    // =========================================================================
    // PART 2: 5-bit P953 Body Benchmarks (2048x4096, 4096x2048, 2048x2048, 256x8192)
    // =========================================================================
    if (cfg.part2) {
        const p_p953_m1 = if (cfg.base) createPipe(vk, "p953_gemv", &spv_p953_gemv, 4, @sizeOf(PcP953Gemv), cfg.trace) else -1;
        const p_p953_m2 = if (cfg.base) createPipe(vk, "p953_gemv_m2", &spv_p953_gemv_m2, 4, @sizeOf(PcP953GemvM2), cfg.trace) else -1;
        const p_p953_mb = if (cfg.base) createPipe(vk, "p953_gemv_mb", &spv_p953_gemv_mb, 4, @sizeOf(PcP953GemvMb), cfg.trace) else -1;
        const p_p953_arma = [3]i32{
            if (cfg.arma and caps.has_f16 != 0 and caps.has_s16 != 0) createPipe(vk, "mb_p953_arma_f16_m1", &spv_p953_arma_m1, 4, @sizeOf(PcP953New), cfg.trace) else -1,
            if (cfg.arma and caps.has_f16 != 0 and caps.has_s16 != 0) createPipe(vk, "mb_p953_arma_f16_m2", &spv_p953_arma_m2, 4, @sizeOf(PcP953New), cfg.trace) else -1,
            if (cfg.arma and caps.has_f16 != 0 and caps.has_s16 != 0) createPipe(vk, "mb_p953_arma_f16_m4", &spv_p953_arma_m4, 4, @sizeOf(PcP953New), cfg.trace) else -1,
        };
        const p_p953_armb = [3]i32{
            if (cfg.armb and caps.has_idot != 0) createPipe(vk, "mb_p953_armb_m1", &spv_p953_armb_m1, 6, @sizeOf(PcP953New), cfg.trace) else -1,
            if (cfg.armb and caps.has_idot != 0) createPipe(vk, "mb_p953_armb_m2", &spv_p953_armb_m2, 6, @sizeOf(PcP953New), cfg.trace) else -1,
            if (cfg.armb and caps.has_idot != 0) createPipe(vk, "mb_p953_armb_m4", &spv_p953_armb_m4, 6, @sizeOf(PcP953New), cfg.trace) else -1,
        };
        const p_p953_p1 = if (cfg.p1 and caps.has_coop_f16_64x32x16 != 0 and caps.has_s16 != 0) createPipeSg(vk, "mb_p953_p1", &spv_p953_p1, 4, @sizeOf(PcP953New), 64, cfg.trace) else -1;
        const p_p953_p1_n16 = if (cfg.p1 and caps.has_coop_f16_64x16x16 != 0 and caps.has_s16 != 0) createPipeSg(vk, "mb_p953_p1_n16", &spv_p953_p1_n16, 4, @sizeOf(PcP953New), 64, cfg.trace) else -1;
        const p_p953_p1_m2 = if (cfg.p1 and caps.has_coop_f16_64x16x16 != 0 and caps.has_s16 != 0) createPipeSg(vk, "mb_p953_p1_m2", &spv_p953_p1_m2, 4, @sizeOf(PcP953New), 64, cfg.trace) else -1;
        const p_p953_p1_m4 = if (cfg.p1 and caps.has_coop_f16_64x16x16 != 0 and caps.has_s16 != 0) createPipeSg(vk, "mb_p953_p1_m4", &spv_p953_p1_m4, 4, @sizeOf(PcP953New), 64, cfg.trace) else -1;
        const p_p953_armc = if (cfg.p2 and caps.has_coop_s8_64x32x32 != 0 and caps.has_s8 != 0) createPipeSg(vk, "mb_p953_armc", &spv_p953_armc, 5, @sizeOf(PcP953New), 64, cfg.trace) else -1;
        const p_p953_armc_n16 = if (cfg.p2 and caps.has_coop_s8_64x16x32 != 0 and caps.has_s8 != 0) createPipeSg(vk, "mb_p953_armc_n16", &spv_p953_armc_n16, 5, @sizeOf(PcP953New), 64, cfg.trace) else -1;
        const p_p953_armc_m2 = if (cfg.p2 and caps.has_coop_s8_64x16x32 != 0 and caps.has_s8 != 0) createPipeSg(vk, "mb_p953_armc_m2", &spv_p953_armc_m2, 5, @sizeOf(PcP953New), 64, cfg.trace) else -1;
        const p_p953_armc_m4 = if (cfg.p2 and caps.has_coop_s8_64x16x32 != 0 and caps.has_s8 != 0) createPipeSg(vk, "mb_p953_armc_m4", &spv_p953_armc_m4, 5, @sizeOf(PcP953New), 64, cfg.trace) else -1;
        const p_p953_dec_s8 = if (cfg.p2) createPipe(vk, "mb_p953_decode_s8", &spv_p953_decode_s8, 4, @sizeOf(PcP953New), cfg.trace) else -1;
        const p_p953_gemm_n32 = if (cfg.p2 and caps.has_coop_s8_64x32x32 != 0 and caps.has_s8 != 0) createPipeSg(vk, "mb_p953_gemm_s8_n32", &spv_p953_gemm_s8_n32, 5, @sizeOf(PcP953New), 64, cfg.trace) else -1;
        const p_p953_gemm_n32_row = if (cfg.p2 and caps.has_coop_s8_64x32x32 != 0 and caps.has_s8 != 0) createPipeSg(vk, "mb_p953_gemm_s8_n32_row", &spv_p953_gemm_s8_n32_row, 5, @sizeOf(PcP953New), 64, cfg.trace) else -1;
        const p_p953_gemm_n16 = if (cfg.p2 and caps.has_coop_s8_64x16x32 != 0 and caps.has_s8 != 0) createPipeSg(vk, "mb_p953_gemm_s8_n16", &spv_p953_gemm_s8_n16, 5, @sizeOf(PcP953New), 64, cfg.trace) else -1;
        const p_p953_gemm_m2 = if (cfg.p2 and caps.has_coop_s8_64x16x32 != 0 and caps.has_s8 != 0) createPipeSg(vk, "mb_p953_gemm_s8_m2", &spv_p953_gemm_s8_m2, 5, @sizeOf(PcP953New), 64, cfg.trace) else -1;
        const p_p953_gemm_slm_m2 = if (cfg.p2 and caps.has_coop_s8_64x32x32 != 0 and caps.has_s8 != 0) createPipeSg(vk, "mb_p953_gemm_slm_m2", &spv_p953_gemm_slm_m2, 5, @sizeOf(PcP953New), 64, cfg.trace) else -1;
        const p_p953_gemm_slm_m4 = if (cfg.p2 and caps.has_coop_s8_64x16x32 != 0 and caps.has_s8 != 0) createPipeSg(vk, "mb_p953_gemm_slm_m4", &spv_p953_gemm_slm_m4, 5, @sizeOf(PcP953New), 64, cfg.trace) else -1;

        // Reusable transient decode-once scratch buffers (8.0 MiB W_KN int8 + 512 KiB W_SC fp32, shared across all layers/shapes)
        const b_w_kn = try Buf.alloc(vk, 4096 * 2048);
        const b_w_sc = try Buf.alloc(vk, 4096 * 32 * 4);

        const BodyCase = struct { name: []const u8, n: u32, k: u32, do_dram: bool };
        const body_cases = [_]BodyCase{
            .{ .name = "p953_2048x4096", .n = 2048, .k = 4096, .do_dram = true },
            .{ .name = "p953_4096x2048", .n = 4096, .k = 2048, .do_dram = false },
            .{ .name = "p953_2048x2048", .n = 2048, .k = 2048, .do_dram = false },
            .{ .name = "p953_256x8192", .n = 256, .k = 8192, .do_dram = false },
        };
        const body_ms = [_]u32{ 1, 2, 4, 64, 256, 512 };

        std.debug.print("\n=== Part 2: 5-bit P953 Body Kernels (g=256 fp16 scale, coop_s8_ceil={d:.2} TOPS) ===\n", .{ceil_coop_s8_tops});
        std.debug.print("part2_pipes: base={} armA={} armB={} P1_cf16={} P2_dec={} P2_gemm_n32={} P2_gemm_m2={} P2_fused={}\n", .{
            @intFromBool(p_p953_m1 >= 0 and p_p953_m2 >= 0 and p_p953_mb >= 0),
            @intFromBool(p_p953_arma[0] >= 0),
            @intFromBool(p_p953_armb[0] >= 0),
            @intFromBool(p_p953_p1 >= 0),
            @intFromBool(p_p953_dec_s8 >= 0),
            @intFromBool(p_p953_gemm_n32 >= 0),
            @intFromBool(p_p953_gemm_m2 >= 0),
            @intFromBool(p_p953_armc >= 0),
        });
        std.debug.print("{s:<14} {s:>4} {s:>5} | {s:<14} | {s:>8} | {s:>7} | {s:>6} | {s:>6} | {s:>6} | {s:>7} | {s:>8} | {s:>8}\n", .{
            "shape", "M", "ring", "arm", "us", "GB/s", "%roof", "TOPS", "%12T", "vsBase", "maxRel", "rmsRel",
        });

        const p953_levels = [_]i8{
            -17, -14, -13, -12, -11, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1,
            0,   1,   2,   3,   4,   5,   6,  7,  8,  9,  10, 11, 12, 13, 14, 17,
        };

        for (body_cases) |bc| {
        const rb = p953RowBytes(bc.k);
        const w_bytes = @as(usize, bc.n) * rb;
        const ng = bc.k / 256;

        var w_ring: [8]Buf = undefined;
        w_ring[0] = try Buf.alloc(vk, w_bytes);
        @memset(w_ring[0].ptr[0..w_bytes], 0);
        var ring_len: usize = 1;

        const n_x = MAX_M * bc.k;
        for (0..n_x) |i| {
            const v: f32 = (rng.float(f32) * 2.0 - 1.0) * 1.25;
            const h = f32ToF16(v);
            x_f16_host[i] = h;
            x_host[i] = f16ToF32(h);
        }
        quantizeXInt8(x_host[0..n_x], MAX_M, bc.k, 256, x_i8_host[0..n_x], x_sc_host[0 .. MAX_M * ng], x_sum_host[0 .. MAX_M * ng]);
        @memcpy(b_x_f32.asF32()[0..n_x], x_host[0..n_x]);
        @memcpy(b_x_f16.asU16()[0..n_x], x_f16_host[0..n_x]);
        @memcpy(b_x_i8.asI8()[0..n_x], x_i8_host[0..n_x]);
        @memcpy(b_x_sc.asF32()[0 .. MAX_M * ng], x_sc_host[0 .. MAX_M * ng]);
        @memcpy(b_x_sum.asI32()[0 .. MAX_M * ng], x_sum_host[0 .. MAX_M * ng]);

        const row_vals = try alloc.alloc(i8, bc.k);
        defer alloc.free(row_vals);
        const row_scales = try alloc.alloc(u16, ng);
        defer alloc.free(row_scales);
        const w_vals_all = try alloc.alloc(i8, @as(usize, bc.n) * bc.k);
        defer alloc.free(w_vals_all);
        const w_scales_all = try alloc.alloc(f32, @as(usize, bc.n) * ng);
        defer alloc.free(w_scales_all);
        const w_fp32 = try alloc.alloc(f32, @as(usize, bc.n) * bc.k);
        defer alloc.free(w_fp32);
        const w_packed_host = try alloc.alloc(u8, w_bytes);
        defer alloc.free(w_packed_host);
        @memset(w_packed_host, 0);

        for (0..bc.n) |r| {
            for (0..ng) |g| {
                const sh = f32ToF16(0.008 + rng.float(f32) * 0.02);
                const sf = f16ToF32(sh);
                row_scales[g] = sh;
                w_scales_all[r * ng + g] = sf;
                for (0..256) |j| {
                    const v = p953_levels[rng.uintLessThan(usize, p953_levels.len)];
                    row_vals[g * 256 + j] = v;
                    w_vals_all[r * bc.k + g * 256 + j] = v;
                    w_fp32[r * bc.k + g * 256 + j] = @as(f32, @floatFromInt(v)) * sf;
                }
            }
            pack5bRow(row_vals, row_scales, w_packed_host[r * rb .. (r + 1) * rb]);
        }
        @memcpy(w_ring[0].ptr[0..w_bytes], w_packed_host);

        if (bc.do_dram) {
            const want_r: usize = if (quick) 4 else 8;
            while (ring_len < want_r) : (ring_len += 1) {
                if (Buf.tryAlloc(vk, w_bytes)) |b| {
                    @memcpy(b.ptr[0..w_bytes], w_packed_host);
                    w_ring[ring_len] = b;
                } else break;
            }
        }

        // Compute FP64 reference for all MAX_M=512 tokens (vectorized f64x4 in cached host RAM!)
        for (0..MAX_M) |m| {
            const xm = x_host[m * bc.k .. (m + 1) * bc.k];
            for (0..bc.n) |r| {
                var vacc: @Vector(4, f64) = @splat(0.0);
                const wr = w_fp32[r * bc.k .. (r + 1) * bc.k];
                var j: usize = 0;
                while (j < bc.k) : (j += 4) {
                    const vw = @Vector(4, f64){ wr[j], wr[j + 1], wr[j + 2], wr[j + 3] };
                    const vx = @Vector(4, f64){ xm[j], xm[j + 1], xm[j + 2], xm[j + 3] };
                    vacc += vw * vx;
                }
                ref_buf[m * bc.n + r] = @reduce(.Add, vacc);
            }
        }

        // Pass 1 (Decode-Once Scratch): decode P953 [N, K] -> W_KN int8 [K, N] + W_SC fp32 [K/256, N], verify 100% bit-exact, & time separately
        var dec_us: f64 = 0.0;
        var dec_ok = false;
        if (p_p953_dec_s8 >= 0) {
            const pc_dec = PcP953New{ .n = bc.n, .k = bc.k, .m_tok = 0, ._pad = 0 };
            const gx_dec: u32 = bc.n / 64;
            const gy_dec: u32 = bc.k / 64;
            var dec_sets: [8]i32 = undefined;
            for (0..ring_len) |ri| {
                const ids = [_]i32{ w_ring[ri].id, w_ring[ri].id, b_w_kn.id, b_w_sc.id };
                dec_sets[ri] = c.mb_l0_make_set(vk, p_p953_dec_s8, &ids, 4);
                if (dec_sets[ri] < 0) return error.VkSetFailed;
            }
            @memset(b_w_kn.ptr[0 .. @as(usize, bc.n) * bc.k], 0x7F);
            @memset(b_w_sc.ptr[0 .. @as(usize, bc.n) * ng * 4], 0);
            if (c.mb_l0_begin(vk) != 0) return error.VkBeginFailed;
            c.mb_l0_dispatch(vk, p_p953_dec_s8, dec_sets[0], &pc_dec, @sizeOf(PcP953New), gx_dec, gy_dec, 1);
            try submitWaitOrErr(vk);

            // Bit-exact verification of every decoded int8 byte and every fp32 scale!
            const got_kn = b_w_kn.asI8();
            const got_sc = b_w_sc.asF32();
            var bad_w: usize = 0;
            var bad_s: usize = 0;
            var first_w_idx: usize = 0;
            var first_w_got: i8 = 0;
            var first_w_exp: i8 = 0;
            for (0..bc.k) |kk| {
                const row_off = kk * bc.n;
                for (0..bc.n) |r| {
                    const gval = got_kn[row_off + r];
                    const eval = w_vals_all[r * bc.k + kk];
                    if (gval != eval) {
                        if (bad_w == 0) {
                            first_w_idx = row_off + r;
                            first_w_got = gval;
                            first_w_exp = eval;
                        }
                        bad_w += 1;
                    }
                }
            }
            for (0..ng) |g| {
                for (0..bc.n) |r| {
                    const gs = got_sc[g * bc.n + r];
                    const es = w_scales_all[r * ng + g];
                    if (gs != es) bad_s += 1;
                }
            }
            const dec_bytes: f64 = @as(f64, @floatFromInt(w_bytes + @as(usize, bc.n) * bc.k + @as(usize, bc.n) * ng * 4));
            if (bad_w == 0 and bad_s == 0) {
                dec_ok = true;
                dec_us = try benchDispatch(vk, p_p953_dec_s8, dec_sets[0..1], &pc_dec, @sizeOf(PcP953New), gx_dec, gy_dec, warmup_lg, iters_lg);
                const gbs_w = (dec_bytes / (dec_us * 1e-6)) / 1e9;
                var b_rw: [16]u8 = undefined;
                const s_rw = if (roof_warm_gbs > 0.0) (std.fmt.bufPrint(&b_rw, "{d:5.1}%", .{100.0 * gbs_w / roof_warm_gbs}) catch "-") else "-";
                std.debug.print("{s:<14} {s:>4} {d:>5} | {s:<14} | {d:8.1} | {d:7.2} | {s:>6} | {s:>6} | {s:>6} | {s:>7} | {d:8.5} | {d:8.5}\n", .{
                    bc.name, "dec", @as(usize, 1), "P2_dec_s8", dec_us, gbs_w, s_rw, "-", "-", "-", @as(f64, 0.0), @as(f64, 0.0),
                });
                if (ring_len > 1) {
                    const dec_dram_us = try benchDispatch(vk, p_p953_dec_s8, dec_sets[0..ring_len], &pc_dec, @sizeOf(PcP953New), gx_dec, gy_dec, warmup_lg, iters_lg);
                    const gbs_d = (dec_bytes / (dec_dram_us * 1e-6)) / 1e9;
                    var b_rd: [16]u8 = undefined;
                    const s_rd = if (roof_dram_gbs > 0.0) (std.fmt.bufPrint(&b_rd, "{d:5.1}%", .{100.0 * gbs_d / roof_dram_gbs}) catch "-") else "-";
                    std.debug.print("{s:<14} {s:>4} {d:>5} | {s:<14} | {d:8.1} | {d:7.2} | {s:>6} | {s:>6} | {s:>6} | {s:>7} | {d:8.5} | {d:8.5}\n", .{
                        bc.name, "dec", ring_len, "P2_dec_s8", dec_dram_us, gbs_d, s_rd, "-", "-", "-", @as(f64, 0.0), @as(f64, 0.0),
                    });
                    // Restore ring[0] decoded data into b_w_kn/b_w_sc (all ring copies have identical weights anyway)
                }
            } else {
                acc_fails += 1;
                std.debug.print("ACCURACY FAIL {s} P2_dec_s8 bad_w={d} bad_s={d} first_w[{d}]={d} vs {d} (continuing)\n", .{
                    bc.name, bad_w, bad_s, first_w_idx, first_w_got, first_w_exp,
                });
            }
        }

        const ring_modes = [_]usize{ 1, if (ring_len > 1) ring_len else 0 };
        for (ring_modes) |use_ring| {
            if (use_ring == 0) continue;
            const roof = if (use_ring > 1) roof_dram_gbs else roof_warm_gbs;
            for (body_ms) |m_tok| {
                if (use_ring > 1 and m_tok > 2) continue;
                const wu = if (m_tok <= 4) warmup_sm else warmup_lg;
                const it = if (m_tok <= 4) iters_sm else iters_lg;
                const bytes_moved: f64 = @as(f64, @floatFromInt(w_bytes + m_tok * bc.k * 2 + m_tok * bc.n * 2));
                const gemm_ops: f64 = 2.0 * @as(f64, @floatFromInt(m_tok)) * @as(f64, @floatFromInt(bc.n)) * @as(f64, @floatFromInt(bc.k));

                const evalBody = struct {
                    fn run(
                        _vk: *anyopaque,
                        _pipe: i32,
                        _tpl: []const i32,
                        _wa_slot: usize,
                        _wb_slot: usize,
                        _w_ring: []const Buf,
                        _pc_ptr: *const anyopaque,
                        _pc_bytes: u32,
                        _gx: u32,
                        _gy: u32,
                        _y_buf: Buf,
                        _ref: []const f64,
                        _count: usize,
                        _wu: usize,
                        _it: usize,
                        _max_rms: f64,
                        _shape: []const u8,
                        _m_tok: u32,
                        _name: []const u8,
                        _acc_fails: *usize,
                    ) !struct { us: f64, err: ErrStats, ok: bool } {
                        var sets: [8]i32 = undefined;
                        var ids: [8]i32 = undefined;
                        for (0.._w_ring.len) |ri| {
                            @memcpy(ids[0.._tpl.len], _tpl);
                            ids[_wa_slot] = _w_ring[ri].id;
                            ids[_wb_slot] = _w_ring[ri].id;
                            sets[ri] = c.mb_l0_make_set(_vk, _pipe, &ids, @intCast(_tpl.len));
                            if (sets[ri] < 0) return error.VkSetFailed;
                        }
                        @memset(_y_buf.ptr[0 .. _count * 2], 0);
                        if (c.mb_l0_begin(_vk) != 0) return error.VkBeginFailed;
                        c.mb_l0_dispatch(_vk, _pipe, sets[0], _pc_ptr, _pc_bytes, _gx, _gy, 1);
                        submitWaitOrErr(_vk) catch |e| {
                            if (e == error.VkTimeout) {
                                _acc_fails.* += 1;
                                std.debug.print("TIMEOUT {s} M={} ring={} {s} (skipping)\n", .{ _shape, _m_tok, _w_ring.len, _name });
                                return .{ .us = -1.0, .err = .{ .max_rel = 0.0, .rms_rel = 0.0 }, .ok = false };
                            }
                            return e;
                        };
                        const err = checkErrBf16(_y_buf.asU16(), _ref, _count);
                        if (!(err.rms_rel <= _max_rms)) {
                            _acc_fails.* += 1;
                            std.debug.print("ACCURACY FAIL {s} M={} ring={} {s} max_rel={e:.2} rms_rel={e:.2} > {d:.4} worst[{d}]={e:.3} vs {e:.3} (continuing)\n", .{ _shape, _m_tok, _w_ring.len, _name, err.max_rel, err.rms_rel, _max_rms, err.worst_idx, err.worst_got, err.worst_ref });
                            return .{ .us = 0.0, .err = err, .ok = false };
                        }
                        const us = benchDispatch(_vk, _pipe, sets[0.._w_ring.len], _pc_ptr, _pc_bytes, _gx, _gy, _wu, _it) catch |e| {
                            if (e == error.VkTimeout) {
                                _acc_fails.* += 1;
                                std.debug.print("TIMEOUT {s} M={} ring={} {s} during timing (skipping)\n", .{ _shape, _m_tok, _w_ring.len, _name });
                                return .{ .us = -1.0, .err = err, .ok = false };
                            }
                            return e;
                        };
                        return .{ .us = us, .err = err, .ok = true };
                    }
                    fn runFixed(
                        _vk: *anyopaque,
                        _pipe: i32,
                        _ids: []const i32,
                        _pc_ptr: *const anyopaque,
                        _pc_bytes: u32,
                        _gx: u32,
                        _gy: u32,
                        _y_buf: Buf,
                        _ref: []const f64,
                        _count: usize,
                        _wu: usize,
                        _it: usize,
                        _max_rms: f64,
                        _shape: []const u8,
                        _m_tok: u32,
                        _name: []const u8,
                        _acc_fails: *usize,
                    ) !struct { us: f64, err: ErrStats, ok: bool } {
                        const set_id = c.mb_l0_make_set(_vk, _pipe, _ids.ptr, @intCast(_ids.len));
                        if (set_id < 0) return error.VkSetFailed;
                        @memset(_y_buf.ptr[0 .. _count * 2], 0);
                        if (c.mb_l0_begin(_vk) != 0) return error.VkBeginFailed;
                        c.mb_l0_dispatch(_vk, _pipe, set_id, _pc_ptr, _pc_bytes, _gx, _gy, 1);
                        submitWaitOrErr(_vk) catch |e| {
                            if (e == error.VkTimeout) {
                                _acc_fails.* += 1;
                                std.debug.print("TIMEOUT {s} M={} ring=1 {s} (skipping)\n", .{ _shape, _m_tok, _name });
                                return .{ .us = -1.0, .err = .{ .max_rel = 0.0, .rms_rel = 0.0 }, .ok = false };
                            }
                            return e;
                        };
                        const err = checkErrBf16(_y_buf.asU16(), _ref, _count);
                        if (!(err.rms_rel <= _max_rms)) {
                            _acc_fails.* += 1;
                            std.debug.print("ACCURACY FAIL {s} M={} ring=1 {s} max_rel={e:.2} rms_rel={e:.2} > {d:.4} worst[{d}]={e:.3} vs {e:.3} (continuing)\n", .{ _shape, _m_tok, _name, err.max_rel, err.rms_rel, _max_rms, err.worst_idx, err.worst_got, err.worst_ref });
                            return .{ .us = 0.0, .err = err, .ok = false };
                        }
                        const us = benchDispatch(_vk, _pipe, &[_]i32{set_id}, _pc_ptr, _pc_bytes, _gx, _gy, _wu, _it) catch |e| {
                            if (e == error.VkTimeout) {
                                _acc_fails.* += 1;
                                std.debug.print("TIMEOUT {s} M={} ring=1 {s} during timing (skipping)\n", .{ _shape, _m_tok, _name });
                                return .{ .us = -1.0, .err = err, .ok = false };
                            }
                            return e;
                        };
                        return .{ .us = us, .err = err, .ok = true };
                    }
                    fn fmtErr(buf: *[16]u8, v: f64) []const u8 {
                        if (v >= 0.0 and v < 100.0) {
                            return std.fmt.bufPrint(buf, "{d:8.5}", .{v}) catch "err";
                        }
                        return std.fmt.bufPrint(buf, "{e:8.1}", .{v}) catch "nan";
                    }
                    fn printRow(
                        shape_name: []const u8,
                        m: u32,
                        ring: usize,
                        arm_name: []const u8,
                        us: f64,
                        ok: bool,
                        bytes_f: f64,
                        roof_gbs: f64,
                        ops_f: f64,
                        ceil_tops: f64,
                        base_us: f64,
                        err: ErrStats,
                    ) void {
                        var b_max: [16]u8 = undefined;
                        var b_rms: [16]u8 = undefined;
                        const s_max = fmtErr(&b_max, err.max_rel);
                        const s_rms = fmtErr(&b_rms, err.rms_rel);
                        if (!ok) {
                            const tag = if (us < 0.0) "TIMEOUT" else "ACCFAIL";
                            std.debug.print("{s:<14} {d:>4} {d:>5} | {s:<14} | {s:>8} | {s:>7} | {s:>6} | {s:>6} | {s:>6} | {s:>7} | {s:>8} | {s:>8}\n", .{
                                shape_name, m, ring, arm_name, tag, "-", "-", "-", "-", "-", s_max, s_rms,
                            });
                            return;
                        }
                        const gbs = (bytes_f / (us * 1e-6)) / 1e9;
                        const tops = (ops_f / (us * 1e-6)) / 1e12;
                        var b_roof: [16]u8 = undefined;
                        var b_pct: [16]u8 = undefined;
                        var b_base: [16]u8 = undefined;
                        const s_roof = if (roof_gbs > 0.0) (std.fmt.bufPrint(&b_roof, "{d:5.1}%", .{100.0 * gbs / roof_gbs}) catch "-") else "-";
                        const s_pct = if (ceil_tops > 0.0) (std.fmt.bufPrint(&b_pct, "{d:5.1}%", .{100.0 * tops / ceil_tops}) catch "-") else "-";
                        const s_base = if (base_us > 0.0) (std.fmt.bufPrint(&b_base, "{d:6.2}x", .{base_us / us}) catch "-") else "-";
                        std.debug.print("{s:<14} {d:>4} {d:>5} | {s:<14} | {d:8.1} | {d:7.2} | {s:>6} | {d:6.2} | {s:>6} | {s:>7} | {s:>8} | {s:>8}\n", .{
                            shape_name, m, ring, arm_name, us, gbs, s_roof, tops, s_pct, s_base, s_max, s_rms,
                        });
                    }
                };

                // 1. Base P953 (5b_u4_4r_alu)
                var base_us: f64 = 0.0;
                if (m_tok == 1 and p_p953_m1 >= 0) {
                    const pc1 = PcP953Gemv{ .n = bc.n, .k = bc.k, .out_offset = 0, .act_mode = 0, .streams = 1 };
                    const r = try evalBody.run(vk, p_p953_m1, &[_]i32{ b_x_f32.id, 0, 0, b_y_bf16.id }, 1, 2, w_ring[0..use_ring], &pc1, @sizeOf(PcP953Gemv), (bc.n + 3) / 4, 1, b_y_bf16, ref_buf, bc.n, wu, it, 1e-2, bc.name, m_tok, "p953_base_m1", &acc_fails);
                    base_us = if (r.ok) r.us else 0.0;
                    evalBody.printRow(bc.name, m_tok, use_ring, "base_5b_4r", r.us, r.ok, bytes_moved, roof, gemm_ops, ceil_coop_s8_tops, base_us, r.err);
                } else if (m_tok == 2 and p_p953_m2 >= 0) {
                    const pc2 = PcP953GemvM2{ .n = bc.n, .k = bc.k, .out_offset = 0, .act_mode = 0, .streams = 1, .y_stride = bc.n };
                    const r = try evalBody.run(vk, p_p953_m2, &[_]i32{ b_x_f32.id, 0, 0, b_y_bf16.id }, 1, 2, w_ring[0..use_ring], &pc2, @sizeOf(PcP953GemvM2), (bc.n + 3) / 4, 1, b_y_bf16, ref_buf, 2 * bc.n, wu, it, 1e-2, bc.name, m_tok, "p953_base_m2", &acc_fails);
                    base_us = if (r.ok) r.us else 0.0;
                    evalBody.printRow(bc.name, m_tok, use_ring, "base_5b_4r", r.us, r.ok, bytes_moved, roof, gemm_ops, ceil_coop_s8_tops, base_us, r.err);
                } else if (m_tok > 2 and p_p953_mb >= 0) {
                    const pcmb = PcP953GemvMb{ .n = bc.n, .k = bc.k, .out_offset = 0, .act_mode = 0, .streams = 1, .y_stride = bc.n, .n_tok = m_tok, .tok_off = 0 };
                    const r = try evalBody.run(vk, p_p953_mb, &[_]i32{ b_x_f32.id, 0, 0, b_y_bf16.id }, 1, 2, w_ring[0..use_ring], &pcmb, @sizeOf(PcP953GemvMb), (bc.n + 3) / 4, (m_tok + 3) / 4, b_y_bf16, ref_buf, m_tok * bc.n, wu, it, 1e-2, bc.name, m_tok, "p953_base_mb", &acc_fails);
                    base_us = if (r.ok) r.us else 0.0;
                    evalBody.printRow(bc.name, m_tok, use_ring, "base_5b_4r", r.us, r.ok, bytes_moved, roof, gemm_ops, ceil_coop_s8_tops, base_us, r.err);
                }

                const pcn = PcP953New{ .n = bc.n, .k = bc.k, .m_tok = m_tok, ._pad = 0 };

                // 2. Arm A (f16vec2 0x6400)
                const arma_p: i32 = if (m_tok == 1) p_p953_arma[0] else if (m_tok == 2) p_p953_arma[1] else p_p953_arma[2];
                if (arma_p >= 0) {
                    const gy: u32 = if (m_tok <= 2) 1 else m_tok / 4;
                    const r = try evalBody.run(vk, arma_p, &[_]i32{ b_x_f16.id, 0, 0, b_y_bf16.id }, 1, 2, w_ring[0..use_ring], &pcn, @sizeOf(PcP953New), (bc.n + 3) / 4, gy, b_y_bf16, ref_buf, m_tok * bc.n, wu, it, 1.5e-2, bc.name, m_tok, "p953_armA_f16", &acc_fails);
                    evalBody.printRow(bc.name, m_tok, use_ring, "armA_f16", r.us, r.ok, bytes_moved, roof, gemm_ops, ceil_coop_s8_tops, base_us, r.err);
                }

                // 3. Arm B (dotPacked4x8AccSatEXT + 1-DP4A +-17 fix + sum(x))
                const armb_p: i32 = if (m_tok == 1) p_p953_armb[0] else if (m_tok == 2) p_p953_armb[1] else p_p953_armb[2];
                if (armb_p >= 0) {
                    const gy: u32 = if (m_tok <= 2) 1 else m_tok / 4;
                    const r = try evalBody.run(vk, armb_p, &[_]i32{ b_x_i8.id, b_x_sc.id, b_x_sum.id, 0, 0, b_y_bf16.id }, 3, 4, w_ring[0..use_ring], &pcn, @sizeOf(PcP953New), (bc.n + 3) / 4, gy, b_y_bf16, ref_buf, m_tok * bc.n, wu, it, 5e-2, bc.name, m_tok, "p953_armB_idot", &acc_fails);
                    evalBody.printRow(bc.name, m_tok, use_ring, "armB_idot", r.us, r.ok, bytes_moved, roof, gemm_ops, ceil_coop_s8_tops, base_us, r.err);
                }

                // 4. P1 (coopMat f16 K16) at M >= 64
                if (m_tok >= 64) {
                    if (m_tok >= 256) {
                        if (p_p953_p1_m2 >= 0) {
                            const r = try evalBody.run(vk, p_p953_p1_m2, &[_]i32{ b_x_f16.id, 0, 0, b_y_bf16.id }, 1, 2, w_ring[0..use_ring], &pcn, @sizeOf(PcP953New), (bc.n + 15) / 16, (m_tok + 127) / 128, b_y_bf16, ref_buf, m_tok * bc.n, wu, it, 1.5e-2, bc.name, m_tok, "p953_P1_cf16_m2", &acc_fails);
                            evalBody.printRow(bc.name, m_tok, use_ring, "P1_cf16_m2", r.us, r.ok, bytes_moved, roof, gemm_ops, ceil_coop_s8_tops, base_us, r.err);
                        }
                        if (p_p953_p1_m4 >= 0) {
                            const r = try evalBody.run(vk, p_p953_p1_m4, &[_]i32{ b_x_f16.id, 0, 0, b_y_bf16.id }, 1, 2, w_ring[0..use_ring], &pcn, @sizeOf(PcP953New), (bc.n + 15) / 16, (m_tok + 255) / 256, b_y_bf16, ref_buf, m_tok * bc.n, wu, it, 1.5e-2, bc.name, m_tok, "p953_P1_cf16_m4", &acc_fails);
                            evalBody.printRow(bc.name, m_tok, use_ring, "P1_cf16_m4", r.us, r.ok, bytes_moved, roof, gemm_ops, ceil_coop_s8_tops, base_us, r.err);
                        }
                    } else {
                        const use_n16 = (bc.n <= 512 and p_p953_p1_n16 >= 0);
                        const pipe_p1: i32 = if (use_n16) p_p953_p1_n16 else p_p953_p1;
                        const nt_p1: u32 = if (use_n16) 16 else 32;
                        if (pipe_p1 >= 0) {
                            const r = try evalBody.run(vk, pipe_p1, &[_]i32{ b_x_f16.id, 0, 0, b_y_bf16.id }, 1, 2, w_ring[0..use_ring], &pcn, @sizeOf(PcP953New), (bc.n + nt_p1 - 1) / nt_p1, (m_tok + 63) / 64, b_y_bf16, ref_buf, m_tok * bc.n, wu, it, 1.5e-2, bc.name, m_tok, "p953_P1_cf16", &acc_fails);
                            evalBody.printRow(bc.name, m_tok, use_ring, "P1_coop_f16", r.us, r.ok, bytes_moved, roof, gemm_ops, ceil_coop_s8_tops, base_us, r.err);
                        }
                    }
                }

                // 5. P2 Decode-Once Scratch (Pass 2: unrolled 8-MMA, M-major L2 swizzle + 1-mC SLM larger tiles)
                if (m_tok >= 64 and dec_ok) {
                    const gemm_ids = [_]i32{ b_x_i8.id, b_x_sc.id, b_w_kn.id, b_w_sc.id, b_y_bf16.id };
                    const gemm_bytes: f64 = @as(f64, @floatFromInt(@as(usize, bc.n) * bc.k + m_tok * bc.k + m_tok * bc.n * 2));
                    const use_n16 = (bc.n <= 512 and m_tok == 64 and p_p953_gemm_n16 >= 0);
                    const pipe_g1: i32 = if (use_n16) p_p953_gemm_n16 else p_p953_gemm_n32;
                    const nt_g1: u32 = if (use_n16) 16 else 32;
                    if (pipe_g1 >= 0) {
                        // M-major L2-swizzled: gx = M_tiles, gy = N_tiles
                        const r = try evalBody.runFixed(vk, pipe_g1, &gemm_ids, &pcn, @sizeOf(PcP953New), (m_tok + 63) / 64, (bc.n + nt_g1 - 1) / nt_g1, b_y_bf16, ref_buf, m_tok * bc.n, wu, it, 5e-2, bc.name, m_tok, "P2_gemm_swiz", &acc_fails);
                        evalBody.printRow(bc.name, m_tok, use_ring, if (use_n16) "P2_gemm_n16" else "P2_gemm_n32", r.us, r.ok, gemm_bytes, roof, gemm_ops, ceil_coop_s8_tops, base_us, r.err);
                        if (r.ok) {
                            evalBody.printRow(bc.name, m_tok, use_ring, if (use_n16) "P2_tot_n16" else "P2_tot_n32", dec_us + r.us, true, bytes_moved, roof, gemm_ops, ceil_coop_s8_tops, base_us, r.err);
                        }
                    }
                    // N-major control at M=256/512 to isolate L2 swizzle impact on the M=512 cliff
                    if (m_tok >= 256 and p_p953_gemm_n32_row >= 0) {
                        const r = try evalBody.runFixed(vk, p_p953_gemm_n32_row, &gemm_ids, &pcn, @sizeOf(PcP953New), (bc.n + 31) / 32, (m_tok + 63) / 64, b_y_bf16, ref_buf, m_tok * bc.n, wu, it, 5e-2, bc.name, m_tok, "P2_gemm_row", &acc_fails);
                        evalBody.printRow(bc.name, m_tok, use_ring, "P2_gemm_row", r.us, r.ok, gemm_bytes, roof, gemm_ops, ceil_coop_s8_tops, base_us, r.err);
                    }
                    // Guaranteed-safe 1-mC SLM 128x32 (2x W_KN reuse)
                    if (m_tok >= 128 and p_p953_gemm_slm_m2 >= 0) {
                        const r = try evalBody.runFixed(vk, p_p953_gemm_slm_m2, &gemm_ids, &pcn, @sizeOf(PcP953New), (m_tok + 127) / 128, (bc.n + 31) / 32, b_y_bf16, ref_buf, m_tok * bc.n, wu, it, 5e-2, bc.name, m_tok, "P2_slm_m2", &acc_fails);
                        evalBody.printRow(bc.name, m_tok, use_ring, "P2_slm_m2", r.us, r.ok, gemm_bytes, roof, gemm_ops, ceil_coop_s8_tops, base_us, r.err);
                        if (r.ok) {
                            evalBody.printRow(bc.name, m_tok, use_ring, "P2_tot_sm2", dec_us + r.us, true, bytes_moved, roof, gemm_ops, ceil_coop_s8_tops, base_us, r.err);
                        }
                    }
                    // Guaranteed-safe 1-mC SLM 256x16 (4x W_KN reuse)
                    if (m_tok >= 256 and p_p953_gemm_slm_m4 >= 0) {
                        const r = try evalBody.runFixed(vk, p_p953_gemm_slm_m4, &gemm_ids, &pcn, @sizeOf(PcP953New), (m_tok + 255) / 256, (bc.n + 15) / 16, b_y_bf16, ref_buf, m_tok * bc.n, wu, it, 5e-2, bc.name, m_tok, "P2_slm_m4", &acc_fails);
                        evalBody.printRow(bc.name, m_tok, use_ring, "P2_slm_m4", r.us, r.ok, gemm_bytes, roof, gemm_ops, ceil_coop_s8_tops, base_us, r.err);
                        if (r.ok) {
                            evalBody.printRow(bc.name, m_tok, use_ring, "P2_tot_sm4", dec_us + r.us, true, bytes_moved, roof, gemm_ops, ceil_coop_s8_tops, base_us, r.err);
                        }
                    }
                    // Pure-SSA unrolled 128x16 2x mC (diagnostic: tests if removing OpVariable/loop fixes Adreno dual-mC)
                    if (m_tok >= 128 and p_p953_gemm_m2 >= 0) {
                        const r = try evalBody.runFixed(vk, p_p953_gemm_m2, &gemm_ids, &pcn, @sizeOf(PcP953New), (m_tok + 127) / 128, (bc.n + 15) / 16, b_y_bf16, ref_buf, m_tok * bc.n, wu, it, 5e-2, bc.name, m_tok, "P2_m2_ssa", &acc_fails);
                        evalBody.printRow(bc.name, m_tok, use_ring, "P2_m2_ssa", r.us, r.ok, gemm_bytes, roof, gemm_ops, ceil_coop_s8_tops, base_us, r.err);
                        if (r.ok) {
                            evalBody.printRow(bc.name, m_tok, use_ring, "P2_tot_m2s", dec_us + r.us, true, bytes_moved, roof, gemm_ops, ceil_coop_s8_tops, base_us, r.err);
                        }
                    }
                }

                // 6. P2 Fused baseline (inline decode into shB, kept for direct comparison with decode-once scratch)
                if (m_tok >= 64) {
                    if (m_tok >= 256) {
                        if (p_p953_armc_m2 >= 0) {
                            const r = try evalBody.run(vk, p_p953_armc_m2, &[_]i32{ b_x_i8.id, b_x_sc.id, 0, 0, b_y_bf16.id }, 2, 3, w_ring[0..use_ring], &pcn, @sizeOf(PcP953New), (bc.n + 15) / 16, (m_tok + 127) / 128, b_y_bf16, ref_buf, m_tok * bc.n, wu, it, 5e-2, bc.name, m_tok, "p953_P2_fused_m2", &acc_fails);
                            evalBody.printRow(bc.name, m_tok, use_ring, "P2_fused_m2", r.us, r.ok, bytes_moved, roof, gemm_ops, ceil_coop_s8_tops, base_us, r.err);
                        }
                        if (p_p953_armc_m4 >= 0 and m_tok == 256) {
                            const r = try evalBody.run(vk, p_p953_armc_m4, &[_]i32{ b_x_i8.id, b_x_sc.id, 0, 0, b_y_bf16.id }, 2, 3, w_ring[0..use_ring], &pcn, @sizeOf(PcP953New), (bc.n + 15) / 16, (m_tok + 255) / 256, b_y_bf16, ref_buf, m_tok * bc.n, wu, it, 5e-2, bc.name, m_tok, "p953_P2_fused_m4", &acc_fails);
                            evalBody.printRow(bc.name, m_tok, use_ring, "P2_fused_m4", r.us, r.ok, bytes_moved, roof, gemm_ops, ceil_coop_s8_tops, base_us, r.err);
                        }
                    } else {
                        const use_n16 = (bc.n <= 512 and p_p953_armc_n16 >= 0);
                        const pipe_ac: i32 = if (use_n16) p_p953_armc_n16 else p_p953_armc;
                        const nt_ac: u32 = if (use_n16) 16 else 32;
                        if (pipe_ac >= 0) {
                            const r = try evalBody.run(vk, pipe_ac, &[_]i32{ b_x_i8.id, b_x_sc.id, 0, 0, b_y_bf16.id }, 2, 3, w_ring[0..use_ring], &pcn, @sizeOf(PcP953New), (bc.n + nt_ac - 1) / nt_ac, (m_tok + 63) / 64, b_y_bf16, ref_buf, m_tok * bc.n, wu, it, 5e-2, bc.name, m_tok, "p953_P2_fused", &acc_fails);
                            evalBody.printRow(bc.name, m_tok, use_ring, "P2_fused_s8", r.us, r.ok, bytes_moved, roof, gemm_ops, ceil_coop_s8_tops, base_us, r.err);
                        }
                    }
                }
            }
        }
    }
    }

    if (acc_fails == 0) {
        std.debug.print("\nDONE (all accuracy checks passed).\n", .{});
        return 0;
    } else {
        std.debug.print("\nDONE (FAILED: {d} accuracy check failure(s) logged above).\n", .{acc_fails});
        return 1;
    }
}
