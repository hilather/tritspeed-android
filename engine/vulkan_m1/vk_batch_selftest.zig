//! On-device Vulkan batched-kernel bit-exactness self-test harness and runtime probe.
//!
//! Usage at engine open (continues normally after printing results):
//!   - `TF_VK_GDN_SELFTEST=1`              runs the `gdn_recur` (gdn_recur_mb vs gdn_recur_m2) suite
//!   - `TF_VK_BATCH_SELFTEST=<list|all>`   runs one or more registered batched-vs-baseline kernel pairs
//!                                         (comma-separated; e.g. `gdn_recur` or `all`).
//!
//! Adding any future batched kernel pair only requires registering a new `KernelPairSpec` entry in
//! `REGISTERED_PAIRS` and implementing its runner using the shared `Rng`, `DiffStats`, and
//! `tf_vk_l0_open_ephemeral` helpers below.
const std = @import("std");

pub const VK_PIPE_GDN_RECUR_M2: u32 = 25;
pub const VK_PIPE_GDN_RECUR_MB: u32 = 55;
pub const VK_PIPE_GDN_RECUR_M2_DYN: u32 = 103;

pub const TfVkSpv = extern struct {
    words: ?[*]const u32,
    byte_len: usize,
    binding_count: u32,
    pc_bytes: u32,
};

const PcGdnRecurM2 = extern struct {
    keys: u32,
    values: u32,
    gate_sig: u32,
    norm_mid: u32,
    eps: f32,
    cur_bank: u32,
    x_stride: u32,
    has_pending: u32 = 0,
};

const PcGdnRecurMb = extern struct {
    keys: u32,
    values: u32,
    gate_sig: u32,
    norm_mid: u32,
    eps: f32,
    cur_bank: u32,
    x_stride: u32,
    n_tok: u32,
    tok_off: u32 = 0,
};

const c = struct {
    pub extern "c" fn tf_vk_l0_open_ephemeral(pipes: [*]const TfVkSpv, pipe_count: u32) ?*anyopaque;
    pub extern "c" fn tf_vk_l0_close(ctx: *anyopaque) void;
    pub extern "c" fn tf_vk_l0_has_dyn_ssbo(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_min_ssbo_align(ctx: *anyopaque) u64;
    pub extern "c" fn tf_vk_l0_compile_pipe(ctx: *anyopaque, pipe_id: u32) c_int;
    pub extern "c" fn tf_vk_l0_alloc(ctx: *anyopaque, bytes: usize, out_mapped: *?*anyopaque) i32;
    pub extern "c" fn tf_vk_l0_make_set(ctx: *anyopaque, pipe_id: u32, buf_ids: [*]const i32, count: u32) i32;
    pub extern "c" fn tf_vk_l0_make_set_ranged(ctx: *anyopaque, pipe_id: u32, buf_ids: [*]const i32, offsets: [*]const u64, ranges: [*]const u64, count: u32) i32;
    pub extern "c" fn tf_vk_l0_begin(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_dispatch(ctx: *anyopaque, pipe_id: u32, set_id: i32, pc: *const anyopaque, pc_bytes: u32, gx: u32, gy: u32, gz: u32) void;
    pub extern "c" fn tf_vk_l0_dispatch_dyn(ctx: *anyopaque, pipe_id: u32, set_id: i32, dyn_offsets: [*]const u32, dyn_count: u32, pc: *const anyopaque, pc_bytes: u32, gx: u32, gy: u32, gz: u32) void;
    pub extern "c" fn tf_vk_l0_submit_wait(ctx: *anyopaque) c_int;
};

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub const GdnRecurMode = enum {
    /// Single-dispatch batched `gdn_recur_mb` (fastest; used whenever verified 0-bit-diff vs m2).
    mb,
    /// Per-pair `gdn_recur_m2.spv` with dynamic SSBO offsets (zero copy_u32, 1 descriptor set/layer).
    m2_dyn,
    /// Per-pair literal `VK_PIPE_GDN_RECUR_M2` with copy_u32 staging (identical to BATCH_FALLBACK=gdn_recur).
    m2_copy,

    pub fn name(self: GdnRecurMode) []const u8 {
        return switch (self) {
            .mb => "mb",
            .m2_dyn => "m2_dyn",
            .m2_copy => "m2_copy",
        };
    }
};

pub const ModeOverride = enum {
    auto,
    mb,
    m2_dyn,
    m2_copy,
};

pub fn parseModeOverride(raw: ?[]const u8) ModeOverride {
    const s = std.mem.trim(u8, raw orelse return .auto, " \t\r\n");
    if (s.len == 0 or std.mem.eql(u8, s, "auto")) return .auto;
    if (std.mem.eql(u8, s, "mb")) return .mb;
    if (std.mem.eql(u8, s, "m2_dyn") or std.mem.eql(u8, s, "dyn")) return .m2_dyn;
    if (std.mem.eql(u8, s, "m2_copy") or std.mem.eql(u8, s, "m2")) return .m2_copy;
    return .auto;
}

pub fn envModeOverride() ModeOverride {
    if (std.c.getenv("TF_VK_GDN_RECUR_MODE")) |ep| {
        return parseModeOverride(std.mem.span(ep));
    }
    return .auto;
}

/// Parse `TF_VK_P953_SN64_MB` mode for small-N P953 batched GEMV (`hc_attn_down`, `hc_mlp_down`,
/// and unfused QSA K/V projections). Defaults to `2` (Round 2 fast 4r x 4m bit-exact 64-lane
/// kernel); raw 32-lane non-exact batching (`0`) is strictly opt-in only.
///   0 / false / off / raw : opt-in raw 32-lane `P953_GEMV_MB` (non-exact)
///   1 / r1                : Round 1 1r x 4m 64-lane exact (`p953_gemv_sn64_mb`)
///   2 / r2 / true / on / unset / unknown : Round 2 4r x 4m 64-lane exact (`p953_gemv_sn64_mb_r2[_sg64]`)
pub fn parseP953Sn64MbMode(raw: ?[]const u8) u8 {
    const s = std.mem.trim(u8, raw orelse return 2, " \t\r\n");
    if (s.len == 0) return 2;
    if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false") or
        std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "raw")) return 0;
    if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "r1")) return 1;
    return 2;
}

pub fn envP953Sn64MbMode() u8 {
    if (std.c.getenv("TF_VK_P953_SN64_MB")) |ep| {
        return parseP953Sn64MbMode(std.mem.span(ep));
    }
    return parseP953Sn64MbMode(null);
}

/// Bit-exact prefill acceleration flag (`TF_VK_PREFILL_EXACT_M16`, default OFF):
///   0 / false / off / unset : disabled (default)
///   1 / true / on / all     : enable both exact dense body AND exact BM<=8 256t SLM-X MoE
///   body / 2                : exact dense body only (p953_gemv_mb_m16 2r x 8m + p953_gemv_mb_r2 4r x 4m / q4_gemv_sn_mb_m16)
///   moe / 3                 : exact BM<=8 256t SLM-X ternary MoE only (moe_ptq_*_mb_m16[_sc] + baseline moe_sc_proj_mb)
pub const ExactM16Mode = struct {
    body: bool = false,
    moe: bool = false,

    pub fn any(self: ExactM16Mode) bool {
        return self.body or self.moe;
    }
};

pub fn parsePrefillExactM16(raw: ?[]const u8) ExactM16Mode {
    const s = std.mem.trim(u8, raw orelse return .{}, " \t\r\n");
    if (s.len == 0) return .{};
    if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true") or
        std.mem.eql(u8, s, "on") or std.mem.eql(u8, s, "all"))
    {
        return .{ .body = true, .moe = true };
    }
    if (std.mem.eql(u8, s, "body") or std.mem.eql(u8, s, "2")) {
        return .{ .body = true, .moe = false };
    }
    if (std.mem.eql(u8, s, "moe") or std.mem.eql(u8, s, "3")) {
        return .{ .body = false, .moe = true };
    }
    return .{};
}

pub fn envPrefillExactM16() ExactM16Mode {
    if (std.c.getenv("TF_VK_PREFILL_EXACT_M16")) |ep| {
        return parsePrefillExactM16(std.mem.span(ep));
    }
    return .{};
}

/// Emit grouped-by-expert MoE tiles for one expert slot.
/// When `preserve_p2_mod4_singleton` is true (2-plane expert with `tile_cap > 4`), splits off the
/// final single token whenever `count % 4 == 1` so every token executes the exact same
/// `(planes == 2 && cnt >= 2)` vs `(cnt == 1)` FP32 formula as baseline `tile_cap == 4`.
pub fn emitExactMoETiles(
    tiles_u32: []u32,
    tile_idx: *u32,
    sl: u32,
    pos_start: u32,
    count: u32,
    tile_cap: u32,
    preserve_p2_mod4_singleton: bool,
) void {
    var pos_e = pos_start;
    const split_last_one = preserve_p2_mod4_singleton and tile_cap > 4 and (count % 4 == 1);
    var rem_e: u32 = if (split_last_one) count - 1 else count;
    while (rem_e > 0) {
        const cnt: u32 = @min(rem_e, tile_cap);
        const ti = tile_idx.*;
        tiles_u32[ti * 4 + 0] = sl;
        tiles_u32[ti * 4 + 1] = pos_e;
        tiles_u32[ti * 4 + 2] = cnt;
        tiles_u32[ti * 4 + 3] = 0;
        tile_idx.* = ti + 1;
        pos_e += cnt;
        rem_e -= cnt;
    }
    if (split_last_one) {
        const ti = tile_idx.*;
        tiles_u32[ti * 4 + 0] = sl;
        tiles_u32[ti * 4 + 1] = pos_e;
        tiles_u32[ti * 4 + 2] = 1;
        tiles_u32[ti * 4 + 3] = 0;
        tile_idx.* = ti + 1;
    }
}

/// Deterministic Xorshift32 PRNG for reproducible on-device inputs.
pub const Rng = struct {
    state: u32 = 0x20261223,

    pub fn nextU32(self: *Rng) u32 {
        var x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        return x;
    }

    pub fn nextF32(self: *Rng, lo: f32, hi: f32) f32 {
        const u: f32 = @as(f32, @floatFromInt(self.nextU32() & 0xFFFFFF)) / @as(f32, 0x1000000);
        return lo + (hi - lo) * u;
    }

    pub fn fillBf16(self: *Rng, dst: []u16, lo: f32, hi: f32) void {
        for (dst) |*v| v.* = f32ToBf16(self.nextF32(lo, hi));
    }

    pub fn fillF32(self: *Rng, dst: []f32, lo: f32, hi: f32) void {
        for (dst) |*v| v.* = self.nextF32(lo, hi);
    }
};

pub fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

pub fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub const DiffStats = struct {
    bit_diffs: usize = 0,
    total: usize = 0,
    max_abs_diff: f32 = 0.0,
    max_ulp: u32 = 0,
    first_idx: usize = 0,
    first_a_bits: u32 = 0,
    first_b_bits: u32 = 0,
    first_a: f32 = 0.0,
    first_b: f32 = 0.0,
};

pub fn compareBf16(a: []const u16, b: []const u16) DiffStats {
    const n = @min(a.len, b.len);
    var st: DiffStats = .{ .total = n };
    for (0..n) |i| {
        const ua = a[i];
        const ub = b[i];
        if (ua != ub) {
            const fa = bf16ToF32(ua);
            const fb = bf16ToF32(ub);
            if (st.bit_diffs == 0) {
                st.first_idx = i;
                st.first_a_bits = ua;
                st.first_b_bits = ub;
                st.first_a = fa;
                st.first_b = fb;
            }
            st.bit_diffs += 1;
            const ad: f32 = if (std.math.isNan(fa) or std.math.isNan(fb)) std.math.inf(f32) else @abs(fa - fb);
            if (ad > st.max_abs_diff) st.max_abs_diff = ad;
            const ulp: u32 = if (ua > ub) @as(u32, ua - ub) else @as(u32, ub - ua);
            if (ulp > st.max_ulp) st.max_ulp = ulp;
        }
    }
    return st;
}

pub fn compareF32(a: []const f32, b: []const f32) DiffStats {
    const n = @min(a.len, b.len);
    var st: DiffStats = .{ .total = n };
    for (0..n) |i| {
        const ua: u32 = @bitCast(a[i]);
        const ub: u32 = @bitCast(b[i]);
        if (ua != ub) {
            if (st.bit_diffs == 0) {
                st.first_idx = i;
                st.first_a_bits = ua;
                st.first_b_bits = ub;
                st.first_a = a[i];
                st.first_b = b[i];
            }
            st.bit_diffs += 1;
            const ad: f32 = if (std.math.isNan(a[i]) or std.math.isNan(b[i])) std.math.inf(f32) else @abs(a[i] - b[i]);
            if (ad > st.max_abs_diff) st.max_abs_diff = ad;
            const ulp: u32 = if (ua > ub) (ua - ub) else (ub - ua);
            if (ulp > st.max_ulp) st.max_ulp = ulp;
        }
    }
    return st;
}

pub const PairSummary = struct {
    cases_run: u32 = 0,
    cases_passed: u32 = 0,
    total_out_diffs: usize = 0,
    total_state_diffs: usize = 0,

    pub fn passed(self: PairSummary) bool {
        return self.cases_run > 0 and self.cases_passed == self.cases_run and
            self.total_out_diffs == 0 and self.total_state_diffs == 0;
    }
};

/// Extensible registry entry for any batched-vs-baseline kernel pair self-test.
pub const KernelPairSpec = struct {
    name: []const u8,
    run: *const fn (a: std.mem.Allocator, all_pipes: []const TfVkSpv) PairSummary,
};

pub const REGISTERED_PAIRS = [_]KernelPairSpec{
    .{ .name = "gdn_recur", .run = runGdnRecurSelftest },
};

pub fn isPairRequested(pair_name: []const u8, gdn_env: ?[]const u8, batch_env: ?[]const u8) bool {
    if (std.mem.eql(u8, pair_name, "gdn_recur")) {
        if (gdn_env) |g| {
            const gt = std.mem.trim(u8, g, " \t\r\n");
            if (std.mem.eql(u8, gt, "1") or std.mem.eql(u8, gt, "true")) return true;
        }
    }
    if (batch_env) |b| {
        var it = std.mem.splitScalar(u8, b, ',');
        while (it.next()) |tok_raw| {
            const tok = std.mem.trim(u8, tok_raw, " \t\r\n");
            if (tok.len == 0) continue;
            if (std.mem.eql(u8, tok, "all") or std.mem.eql(u8, tok, "1") or std.mem.eql(u8, tok, pair_name)) {
                return true;
            }
        }
    }
    return false;
}

pub fn anyRequested() bool {
    const gdn_env: ?[]const u8 = if (std.c.getenv("TF_VK_GDN_SELFTEST")) |p| std.mem.span(p) else null;
    const batch_env: ?[]const u8 = if (std.c.getenv("TF_VK_BATCH_SELFTEST")) |p| std.mem.span(p) else null;
    for (REGISTERED_PAIRS) |spec| {
        if (isPairRequested(spec.name, gdn_env, batch_env)) return true;
    }
    return false;
}

/// Run all requested kernel-pair self-tests at engine open. Never aborts engine startup.
pub fn runRequestedAtOpen(a: std.mem.Allocator, all_pipes: []const TfVkSpv) void {
    const gdn_env: ?[]const u8 = if (std.c.getenv("TF_VK_GDN_SELFTEST")) |p| std.mem.span(p) else null;
    const batch_env: ?[]const u8 = if (std.c.getenv("TF_VK_BATCH_SELFTEST")) |p| std.mem.span(p) else null;
    for (REGISTERED_PAIRS) |spec| {
        if (isPairRequested(spec.name, gdn_env, batch_env)) {
            _ = spec.run(a, all_pipes);
        }
    }
}

const GdnCase = struct {
    name: []const u8,
    keys: u32 = 16,
    values: u32 = 32,
    x_stride: u32 = 12352,
    n_tok: u32,
    tok_off: u32,
    zero_init_state: bool,
    bank0: u32,
    gate_sig: u32,
    norm_mid: u32,
    eps: f32 = 1e-6,
};

const GDN_SELFTEST_CASES = [_]GdnCase{
    .{ .name = "n2_off0_zero_b0_silu",   .n_tok = 2,   .tok_off = 0, .zero_init_state = true,  .bank0 = 0, .gate_sig = 0, .norm_mid = 1 },
    .{ .name = "n2_off4_nz_b1_sig",      .n_tok = 2,   .tok_off = 4, .zero_init_state = false, .bank0 = 1, .gate_sig = 1, .norm_mid = 1 },
    .{ .name = "n16_off0_zero_b0_silu",  .n_tok = 16,  .tok_off = 0, .zero_init_state = true,  .bank0 = 0, .gate_sig = 0, .norm_mid = 1 },
    .{ .name = "n16_off4_nz_b1_nbf0",    .n_tok = 16,  .tok_off = 4, .zero_init_state = false, .bank0 = 1, .gate_sig = 0, .norm_mid = 0 },
    .{ .name = "n512_off0_zero_b0_silu", .n_tok = 512, .tok_off = 0, .zero_init_state = true,  .bank0 = 0, .gate_sig = 0, .norm_mid = 1 },
    .{ .name = "n512_off4_nz_b1_sig",    .n_tok = 512, .tok_off = 4, .zero_init_state = false, .bank0 = 1, .gate_sig = 1, .norm_mid = 1 },
    .{ .name = "n512_off0_nz_b0_silu",   .n_tok = 512, .tok_off = 0, .zero_init_state = false, .bank0 = 0, .gate_sig = 0, .norm_mid = 1 },
};

const GdnHarness = struct {
    vk: *anyopaque,
    keys: u32,
    values: u32,
    ch: u32,
    x_stride: u32,
    out_stride: u32,
    max_tot_tok: u32,
    state_n: usize,
    bank_elems: usize,
    // Mapped host pointers
    x_mb: []u16,
    x_m2: []u16,
    fr_mb: []f32,
    fr_m2: []f32,
    st_mb: []f32,
    st_m2: []f32,
    alog: []f32,
    dt: []f32,
    norm: []f32,
    out_mb: []u16,
    out_m2: []u16,
    undo: []f32,
    // Descriptor sets
    s_rm2: i32,
    s_rmb: i32,
    s_rm2_dyn: i32,
    has_dyn: bool,

    fn allocSlice(comptime T: type, vk: *anyopaque, count: usize, out_id: *i32) ?[]T {
        var raw: ?*anyopaque = null;
        const id = c.tf_vk_l0_alloc(vk, count * @sizeOf(T), &raw);
        if (id < 0 or raw == null) return null;
        out_id.* = id;
        const ptr: [*]T = @ptrCast(@alignCast(raw.?));
        return ptr[0..count];
    }

    fn init(all_pipes: []const TfVkSpv, keys: u32, values: u32, x_stride: u32, max_tot_tok: u32, want_dyn: bool) ?GdnHarness {
        if (all_pipes.len <= VK_PIPE_GDN_RECUR_M2_DYN) return null;
        var subset: [160]TfVkSpv = @splat(.{ .words = null, .byte_len = 0, .binding_count = 0, .pc_bytes = 0 });
        subset[VK_PIPE_GDN_RECUR_M2] = all_pipes[VK_PIPE_GDN_RECUR_M2];
        subset[VK_PIPE_GDN_RECUR_MB] = all_pipes[VK_PIPE_GDN_RECUR_MB];
        if (want_dyn) {
            subset[VK_PIPE_GDN_RECUR_M2_DYN] = all_pipes[VK_PIPE_GDN_RECUR_M2_DYN];
        }
        const vk = c.tf_vk_l0_open_ephemeral(&subset, @intCast(@min(all_pipes.len, subset.len))) orelse return null;

        const ch: u32 = keys * 256 + values * 128;
        const out_stride: u32 = values * 128;
        const bank_elems: usize = @as(usize, values) * 128 * 128;
        const state_n: usize = bank_elems;

        var bx_mb: i32 = -1;
        var bx_m2: i32 = -1;
        var bfr_mb: i32 = -1;
        var bfr_m2: i32 = -1;
        var bst_mb: i32 = -1;
        var bst_m2: i32 = -1;
        var balog: i32 = -1;
        var bdt: i32 = -1;
        var bnorm: i32 = -1;
        var bout_mb: i32 = -1;
        var bout_m2: i32 = -1;
        var bundo: i32 = -1;

        const x_mb = allocSlice(u16, vk, @as(usize, max_tot_tok) * x_stride, &bx_mb) orelse { c.tf_vk_l0_close(vk); return null; };
        const x_m2 = allocSlice(u16, vk, @as(usize, 2) * x_stride, &bx_m2) orelse { c.tf_vk_l0_close(vk); return null; };
        const fr_mb = allocSlice(f32, vk, @as(usize, max_tot_tok) * ch, &bfr_mb) orelse { c.tf_vk_l0_close(vk); return null; };
        const fr_m2 = allocSlice(f32, vk, @as(usize, 2) * ch, &bfr_m2) orelse { c.tf_vk_l0_close(vk); return null; };
        const st_mb = allocSlice(f32, vk, state_n, &bst_mb) orelse { c.tf_vk_l0_close(vk); return null; };
        const st_m2 = allocSlice(f32, vk, state_n, &bst_m2) orelse { c.tf_vk_l0_close(vk); return null; };
        const alog = allocSlice(f32, vk, values, &balog) orelse { c.tf_vk_l0_close(vk); return null; };
        const dt = allocSlice(f32, vk, values, &bdt) orelse { c.tf_vk_l0_close(vk); return null; };
        const norm = allocSlice(f32, vk, 128, &bnorm) orelse { c.tf_vk_l0_close(vk); return null; };
        const out_mb = allocSlice(u16, vk, @as(usize, max_tot_tok) * out_stride, &bout_mb) orelse { c.tf_vk_l0_close(vk); return null; };
        const out_m2 = allocSlice(u16, vk, @as(usize, 2) * out_stride, &bout_m2) orelse { c.tf_vk_l0_close(vk); return null; };
        const undo = allocSlice(f32, vk, @as(usize, values) * 260, &bundo) orelse { c.tf_vk_l0_close(vk); return null; };

        const bufs_m2 = [_]i32{ bx_m2, bfr_m2, bst_m2, balog, bdt, bnorm, bout_m2, bundo };
        const bufs_mb = [_]i32{ bx_mb, bfr_mb, bst_mb, balog, bdt, bnorm, bout_mb };
        const s_rm2 = c.tf_vk_l0_make_set(vk, VK_PIPE_GDN_RECUR_M2, &bufs_m2, 8);
        const s_rmb = c.tf_vk_l0_make_set(vk, VK_PIPE_GDN_RECUR_MB, &bufs_mb, 7);
        if (s_rm2 < 0 or s_rmb < 0) {
            c.tf_vk_l0_close(vk);
            return null;
        }

        var s_rm2_dyn: i32 = -1;
        var has_dyn = false;
        if (want_dyn and c.tf_vk_l0_has_dyn_ssbo(vk) != 0) {
            const align_b = c.tf_vk_l0_min_ssbo_align(vk);
            const x_pair_b: u64 = @as(u64, 2) * x_stride * 2;
            const fr_pair_b: u64 = @as(u64, 2) * ch * 4;
            const out_pair_b: u64 = @as(u64, 2) * out_stride * 2;
            const aligned = (align_b > 0) and (x_pair_b % align_b == 0) and (fr_pair_b % align_b == 0) and (out_pair_b % align_b == 0);
            if (aligned and c.tf_vk_l0_compile_pipe(vk, VK_PIPE_GDN_RECUR_M2_DYN) == 0) {
                const bufs_dyn = [_]i32{ bx_mb, bfr_mb, bst_mb, balog, bdt, bnorm, bout_mb, bundo };
                const offs_dyn = [_]u64{ 0, 0, 0, 0, 0, 0, 0, 0 };
                const rngs_dyn = [_]u64{ x_pair_b, fr_pair_b, 0, 0, 0, 0, out_pair_b, 0 };
                s_rm2_dyn = c.tf_vk_l0_make_set_ranged(vk, VK_PIPE_GDN_RECUR_M2_DYN, &bufs_dyn, &offs_dyn, &rngs_dyn, 8);
                if (s_rm2_dyn >= 0) has_dyn = true;
            }
        }

        return .{
            .vk = vk,
            .keys = keys,
            .values = values,
            .ch = ch,
            .x_stride = x_stride,
            .out_stride = out_stride,
            .max_tot_tok = max_tot_tok,
            .state_n = state_n,
            .bank_elems = bank_elems,
            .x_mb = x_mb,
            .x_m2 = x_m2,
            .fr_mb = fr_mb,
            .fr_m2 = fr_m2,
            .st_mb = st_mb,
            .st_m2 = st_m2,
            .alog = alog,
            .dt = dt,
            .norm = norm,
            .out_mb = out_mb,
            .out_m2 = out_m2,
            .undo = undo,
            .s_rm2 = s_rm2,
            .s_rmb = s_rmb,
            .s_rm2_dyn = s_rm2_dyn,
            .has_dyn = has_dyn,
        };
    }

    fn deinit(self: *GdnHarness) void {
        c.tf_vk_l0_close(self.vk);
    }

    fn populateInputs(self: *GdnHarness, rng: *Rng, tc: GdnCase) void {
        const tot_tok: usize = @as(usize, tc.tok_off) + tc.n_tok;
        rng.fillBf16(self.x_mb[0 .. tot_tok * self.x_stride], -2.5, 2.5);
        // Exercise the ap > 20.0 linear branch of softplus on select tokens/heads.
        var t: u32 = tc.tok_off;
        while (t < tc.tok_off + tc.n_tok) : (t += 7) {
            const x_row = self.x_mb[@as(usize, t) * self.x_stride ..];
            x_row[self.ch + self.values * 129 + (t % self.values)] = f32ToBf16(24.0);
        }
        // Populate realistic FRONT values (normalized-scale q/k and values).
        rng.fillF32(self.fr_mb[0 .. tot_tok * self.ch], -0.25, 0.25);
        if (tc.zero_init_state) {
            @memset(self.st_mb, 0.0);
        } else {
            rng.fillF32(self.st_mb, -0.25, 0.25);
        }
        @memcpy(self.st_m2, self.st_mb);
        rng.fillF32(self.alog, -3.0, 0.5);
        rng.fillF32(self.dt, -1.0, 1.0);
        rng.fillF32(self.norm, 0.5, 1.5);
        @memset(self.undo, 0.0);
        @memset(self.out_mb[0 .. tot_tok * self.out_stride], 0xA5A5);
    }

    const CaseResult = struct {
        ok: bool,
        out_diff: DiffStats,
        state_diff: DiffStats,
        oob_write: bool,
        cand_ms: f64,
        ref_ms: f64,
    };

    fn runBaselineM2(self: *GdnHarness, tc: GdnCase, ref_out: []u16) ?f64 {
        const n_units: u32 = tc.n_tok >> 1;
        const t0 = nowNs();
        for (0..n_units) |u_sz| {
            const u: u32 = @intCast(u_sz);
            const tok0: usize = tc.tok_off + 2 * u;
            @memcpy(self.x_m2, self.x_mb[tok0 * self.x_stride ..][0 .. 2 * @as(usize, self.x_stride)]);
            @memcpy(self.fr_m2, self.fr_mb[tok0 * self.ch ..][0 .. 2 * @as(usize, self.ch)]);
            const pc_m2: PcGdnRecurM2 = .{
                .keys = tc.keys,
                .values = tc.values,
                .gate_sig = tc.gate_sig,
                .norm_mid = tc.norm_mid,
                .eps = tc.eps,
                .cur_bank = 1,
                .x_stride = tc.x_stride,
                .has_pending = 0,
            };
            if (c.tf_vk_l0_begin(self.vk) != 0) return null;
            c.tf_vk_l0_dispatch(self.vk, VK_PIPE_GDN_RECUR_M2, self.s_rm2, &pc_m2, @sizeOf(PcGdnRecurM2), tc.values, 1, 1);
            if (c.tf_vk_l0_submit_wait(self.vk) != 0) return null;
            @memcpy(ref_out[2 * u_sz * self.out_stride ..][0 .. 2 * @as(usize, self.out_stride)], self.out_m2);
        }
        return @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
    }

    fn runCandidate(self: *GdnHarness, tc: GdnCase, use_dyn: bool, ref_out: []const u16) ?CaseResult {
        const n_units: u32 = tc.n_tok >> 1;
        const t0 = nowNs();
        if (c.tf_vk_l0_begin(self.vk) != 0) return null;
        if (!use_dyn) {
            const pc_mb: PcGdnRecurMb = .{
                .keys = tc.keys,
                .values = tc.values,
                .gate_sig = tc.gate_sig,
                .norm_mid = tc.norm_mid,
                .eps = tc.eps,
                .cur_bank = tc.bank0,
                .x_stride = tc.x_stride,
                .n_tok = tc.n_tok,
                .tok_off = tc.tok_off,
            };
            c.tf_vk_l0_dispatch(self.vk, VK_PIPE_GDN_RECUR_MB, self.s_rmb, &pc_mb, @sizeOf(PcGdnRecurMb), tc.values, 1, 1);
        } else {
            const x_tok_b: u64 = @as(u64, tc.x_stride) * 2;
            const fr_tok_b: u64 = @as(u64, self.ch) * 4;
            const out_tok_b: u64 = @as(u64, self.out_stride) * 2;
            for (0..n_units) |u_sz| {
                const u: u32 = @intCast(u_sz);
                const tok0: u64 = @as(u64, tc.tok_off) + 2 * @as(u64, u);
                const dyn_offs = [3]u32{
                    @intCast(tok0 * x_tok_b),
                    @intCast(tok0 * fr_tok_b),
                    @intCast(tok0 * out_tok_b),
                };
                const pc_m2: PcGdnRecurM2 = .{
                    .keys = tc.keys,
                    .values = tc.values,
                    .gate_sig = tc.gate_sig,
                    .norm_mid = tc.norm_mid,
                    .eps = tc.eps,
                    .cur_bank = 1,
                    .x_stride = tc.x_stride,
                    .has_pending = 0,
                };
                c.tf_vk_l0_dispatch_dyn(self.vk, VK_PIPE_GDN_RECUR_M2_DYN, self.s_rm2_dyn, &dyn_offs, 3, &pc_m2, @sizeOf(PcGdnRecurM2), tc.values, 1, 1);
            }
        }
        if (c.tf_vk_l0_submit_wait(self.vk) != 0) return null;
        const cand_ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;

        var oob = false;
        if (tc.tok_off > 0) {
            for (self.out_mb[0 .. @as(usize, tc.tok_off) * self.out_stride]) |v| {
                if (v != 0xA5A5) {
                    oob = true;
                    break;
                }
            }
        }
        const cand_out = self.out_mb[@as(usize, tc.tok_off) * self.out_stride ..][0 .. @as(usize, tc.n_tok) * self.out_stride];
        const out_diff = compareBf16(cand_out, ref_out);
        const state_diff = compareF32(
            self.st_mb[0..self.bank_elems],
            self.st_m2[0..self.bank_elems],
        );
        return .{
            .ok = (!oob) and out_diff.bit_diffs == 0 and state_diff.bit_diffs == 0,
            .out_diff = out_diff,
            .state_diff = state_diff,
            .oob_write = oob,
            .cand_ms = cand_ms,
            .ref_ms = 0.0,
        };
    }
};

pub fn runGdnRecurSelftest(a: std.mem.Allocator, all_pipes: []const TfVkSpv) PairSummary {
    var summary: PairSummary = .{};
    const max_tot_tok: u32 = 516;
    const keys: u32 = 16;
    const values: u32 = 32;
    const x_stride: u32 = 12352;
    var h = GdnHarness.init(all_pipes, keys, values, x_stride, max_tot_tok, true) orelse {
        std.debug.print("VK_SELFTEST gdn_recur ERROR: failed to initialize ephemeral Vulkan harness\n", .{});
        return summary;
    };
    defer h.deinit();

    const ref_out = a.alloc(u16, 512 * @as(usize, h.out_stride)) catch {
        std.debug.print("VK_SELFTEST gdn_recur ERROR: out of host memory\n", .{});
        return summary;
    };
    defer a.free(ref_out);
    const saved_st = a.alloc(f32, h.state_n) catch {
        std.debug.print("VK_SELFTEST gdn_recur ERROR: out of host memory\n", .{});
        return summary;
    };
    defer a.free(saved_st);

    std.debug.print("VK_SELFTEST gdn_recur START (keys={d} values={d} ch={d} x_stride={d} cases={d} dyn_ssbo={d})\n", .{
        keys, values, h.ch, x_stride, GDN_SELFTEST_CASES.len, @intFromBool(h.has_dyn),
    });

    var rng: Rng = .{};
    for (GDN_SELFTEST_CASES) |tc| {
        h.populateInputs(&rng, tc);
        @memcpy(saved_st, h.st_mb);
        const ref_slice = ref_out[0 .. @as(usize, tc.n_tok) * h.out_stride];
        const ref_ms = h.runBaselineM2(tc, ref_slice) orelse {
            std.debug.print("VK_SELFTEST gdn_recur case={s} ERROR: baseline gdn_recur_m2 failed\n", .{tc.name});
            summary.cases_run += 1;
            continue;
        };
        const res = h.runCandidate(tc, false, ref_slice) orelse {
            std.debug.print("VK_SELFTEST gdn_recur case={s} ERROR: gdn_recur_mb failed\n", .{tc.name});
            summary.cases_run += 1;
            continue;
        };
        summary.cases_run += 1;
        summary.total_out_diffs += res.out_diff.bit_diffs;
        summary.total_state_diffs += res.state_diff.bit_diffs;
        if (res.ok) summary.cases_passed += 1;

        std.debug.print(
            "VK_SELFTEST gdn_recur case={s} n_tok={d} tok_off={d} init={s} bank0={d} sig={d} nbf={d} " ++
                "out_diffs={d}/{d} out_max_abs={e:.3} state_diffs={d}/{d} state_max_abs={e:.3} oob={d} mb_ms={d:.2} m2_ms={d:.2} {s}\n",
            .{
                tc.name,
                tc.n_tok,
                tc.tok_off,
                if (tc.zero_init_state) "zero" else "nonzero",
                tc.bank0,
                tc.gate_sig,
                tc.norm_mid,
                res.out_diff.bit_diffs,
                res.out_diff.total,
                res.out_diff.max_abs_diff,
                res.state_diff.bit_diffs,
                res.state_diff.total,
                res.state_diff.max_abs_diff,
                @intFromBool(res.oob_write),
                res.cand_ms,
                ref_ms,
                if (res.ok) "PASS" else "FAIL",
            },
        );
        if (res.out_diff.bit_diffs > 0) {
            std.debug.print(
                "VK_SELFTEST gdn_recur   first_out idx={d} mb=0x{x:0>4}({e:.6}) m2=0x{x:0>4}({e:.6}) max_ulp={d}\n",
                .{ res.out_diff.first_idx, res.out_diff.first_a_bits, res.out_diff.first_a, res.out_diff.first_b_bits, res.out_diff.first_b, res.out_diff.max_ulp },
            );
        }
        if (res.state_diff.bit_diffs > 0) {
            std.debug.print(
                "VK_SELFTEST gdn_recur   first_state idx={d} mb=0x{x:0>8}({e:.7}) m2=0x{x:0>8}({e:.7}) max_ulp={d}\n",
                .{ res.state_diff.first_idx, res.state_diff.first_a_bits, res.state_diff.first_a, res.state_diff.first_b_bits, res.state_diff.first_b, res.state_diff.max_ulp },
            );
        }

        // Also benchmark and check zero-copy dynamic-offset gdn_recur_m2 on the full 512-tok tok_off=4 case.
        if (h.has_dyn and tc.n_tok == 512 and tc.tok_off == 4) {
            @memcpy(h.st_mb, saved_st);
            const tot_tok: usize = @as(usize, tc.tok_off) + tc.n_tok;
            @memset(h.out_mb[0 .. tot_tok * h.out_stride], 0xA5A5);
            if (h.runCandidate(tc, true, ref_slice)) |dres| {
                std.debug.print(
                    "VK_SELFTEST gdn_recur_m2_dyn case={s} out_diffs={d}/{d} out_max_abs={e:.3} state_diffs={d}/{d} state_max_abs={e:.3} oob={d} dyn_ms={d:.2} {s}\n",
                    .{
                        tc.name,
                        dres.out_diff.bit_diffs,
                        dres.out_diff.total,
                        dres.out_diff.max_abs_diff,
                        dres.state_diff.bit_diffs,
                        dres.state_diff.total,
                        dres.state_diff.max_abs_diff,
                        @intFromBool(dres.oob_write),
                        dres.cand_ms,
                        if (dres.ok) "PASS" else "FAIL",
                    },
                );
            }
        }
    }

    const fails = summary.cases_run - summary.cases_passed;
    std.debug.print(
        "VK_SELFTEST gdn_recur SUMMARY: {d}/{d} PASS ({d} FAIL) total_out_diffs={d} total_state_diffs={d} -> {s}\n",
        .{
            summary.cases_passed,
            summary.cases_run,
            fails,
            summary.total_out_diffs,
            summary.total_state_diffs,
            if (summary.passed()) "PASS" else "FAIL",
        },
    );
    return summary;
}

/// Fast (~2-5 ms) zero-allocation runtime bit-exactness verification probe at engine open for
/// `TF_VK_GPU_PREFILL_BATCH=1`. Reuses the engine's already-open `vk` context, compiled pipelines,
/// and scratch buffers (zero extra Vulkan device creation, zero extra VRAM), and zeroes `state`
/// and `undo` back to 0 before returning.
pub const LiveProbeCtx = struct {
    vk: *anyopaque,
    keys: u32,
    values: u32,
    x_stride: u32,
    max_tok: u32,
    gate_sig: u32,
    norm_mid: u32,
    eps: f32,
    // Existing engine scratch buffers (host-mapped slices)
    x_mb: []u16,
    x_m2: []u16,
    fr_mb: []f32,
    fr_m2: []f32,
    state: []f32,
    out_mb: []u16,
    out_m2: []u16,
    undo: []f32,
    // Existing descriptor sets on `vk`
    s_rm2: i32,
    s_rmb: i32,
    // Buffer IDs needed only if `mb` fails and we test lazy `VK_PIPE_GDN_RECUR_M2_DYN`
    bx_mb_id: i32,
    bfr_mb_id: i32,
    bst_id: i32,
    balog_id: i32,
    bdt_id: i32,
    bnorm_id: i32,
    bout_mb_id: i32,
    bundo_id: i32,
};

pub fn probeGdnRecurLive(a: std.mem.Allocator, ctx: LiveProbeCtx) GdnRecurMode {
    const ov = envModeOverride();
    if (ov == .mb) {
        std.debug.print("VK_GDN_RECUR_PROBE: mode=mb (forced via TF_VK_GDN_RECUR_MODE)\n", .{});
        return .mb;
    }
    if (ov == .m2_dyn) {
        std.debug.print("VK_GDN_RECUR_PROBE: mode=m2_dyn (forced via TF_VK_GDN_RECUR_MODE)\n", .{});
        return .m2_dyn;
    }
    if (ov == .m2_copy) {
        std.debug.print("VK_GDN_RECUR_PROBE: mode=m2_copy (forced via TF_VK_GDN_RECUR_MODE)\n", .{});
        return .m2_copy;
    }

    if (ctx.max_tok < 2 or ctx.s_rm2 < 0 or ctx.s_rmb < 0) return .m2_copy;
    const t0 = nowNs();
    const ch: u32 = ctx.keys * 256 + ctx.values * 128;
    const out_stride: u32 = ctx.values * 128;
    const bank_elems: usize = @as(usize, ctx.values) * 128 * 128;
    const state_n: usize = bank_elems;

    // Cleanly restore STATE and UNDO to zero before returning to engine startup.
    defer {
        @memset(ctx.state[0..state_n], 0.0);
        @memset(ctx.undo, 0.0);
    }

    const tok_off_nz: u32 = if (ctx.max_tok >= 20) 4 else if (ctx.max_tok >= 8) 4 else 0;
    const n_tok_nz: u32 = (@min(@as(u32, 16), ctx.max_tok - tok_off_nz) / 2) * 2;
    const n_tok_z: u32 = (@min(@as(u32, 4), ctx.max_tok) / 2) * 2;
    const probe_cases = [2]GdnCase{
        .{
            .name = "probe_nz",
            .keys = ctx.keys,
            .values = ctx.values,
            .x_stride = ctx.x_stride,
            .n_tok = n_tok_nz,
            .tok_off = tok_off_nz,
            .zero_init_state = false,
            .bank0 = 1,
            .gate_sig = ctx.gate_sig,
            .norm_mid = ctx.norm_mid,
            .eps = ctx.eps,
        },
        .{
            .name = "probe_zero",
            .keys = ctx.keys,
            .values = ctx.values,
            .x_stride = ctx.x_stride,
            .n_tok = n_tok_z,
            .tok_off = 0,
            .zero_init_state = true,
            .bank0 = 0,
            .gate_sig = 1 - (ctx.gate_sig & 1),
            .norm_mid = ctx.norm_mid,
            .eps = ctx.eps,
        },
    };

    const max_n: usize = @max(n_tok_nz, n_tok_z);
    const init_st = a.alloc(f32, state_n) catch return .m2_copy;
    defer a.free(init_st);
    const ref_st = a.alloc(f32, state_n) catch return .m2_copy;
    defer a.free(ref_st);
    const ref_out = a.alloc(u16, max_n * @as(usize, out_stride)) catch return .m2_copy;
    defer a.free(ref_out);

    var rng: Rng = .{ .state = 0x51A7F00D };
    var mb_ok = true;
    var mb_out_diffs: usize = 0;
    var mb_state_diffs: usize = 0;

    for (probe_cases) |tc| {
        const tot_tok: usize = @as(usize, tc.tok_off) + tc.n_tok;
        const n_units: u32 = tc.n_tok >> 1;
        rng.fillBf16(ctx.x_mb[0 .. tot_tok * ctx.x_stride], -2.5, 2.5);
        var t: u32 = tc.tok_off;
        while (t < tc.tok_off + tc.n_tok) : (t += 7) {
            ctx.x_mb[@as(usize, t) * ctx.x_stride + ch + ctx.values * 129 + (t % ctx.values)] = f32ToBf16(24.0);
        }
        rng.fillF32(ctx.fr_mb[0 .. tot_tok * ch], -0.25, 0.25);
        if (tc.zero_init_state) {
            @memset(init_st, 0.0);
        } else {
            rng.fillF32(init_st, -0.25, 0.25);
        }

        // 1. Run baseline gdn_recur_m2 per pair
        @memcpy(ctx.state[0..state_n], init_st);
        @memset(ctx.undo, 0.0);
        const ref_slice = ref_out[0 .. @as(usize, tc.n_tok) * out_stride];
        for (0..n_units) |u_sz| {
            const u: u32 = @intCast(u_sz);
            const tok0: usize = tc.tok_off + 2 * u;
            @memcpy(ctx.x_m2[0 .. 2 * @as(usize, ctx.x_stride)], ctx.x_mb[tok0 * ctx.x_stride ..][0 .. 2 * @as(usize, ctx.x_stride)]);
            @memcpy(ctx.fr_m2[0 .. 2 * @as(usize, ch)], ctx.fr_mb[tok0 * ch ..][0 .. 2 * @as(usize, ch)]);
            const pc_m2: PcGdnRecurM2 = .{
                .keys = tc.keys,
                .values = tc.values,
                .gate_sig = tc.gate_sig,
                .norm_mid = tc.norm_mid,
                .eps = tc.eps,
                .cur_bank = 1,
                .x_stride = tc.x_stride,
                .has_pending = 0,
            };
            if (c.tf_vk_l0_begin(ctx.vk) != 0) return .m2_copy;
            c.tf_vk_l0_dispatch(ctx.vk, VK_PIPE_GDN_RECUR_M2, ctx.s_rm2, &pc_m2, @sizeOf(PcGdnRecurM2), tc.values, 1, 1);
            if (c.tf_vk_l0_submit_wait(ctx.vk) != 0) return .m2_copy;
            @memcpy(ref_slice[2 * u_sz * out_stride ..][0 .. 2 * @as(usize, out_stride)], ctx.out_m2[0 .. 2 * @as(usize, out_stride)]);
        }
        @memcpy(ref_st, ctx.state[0..state_n]);

        // 2. Run candidate gdn_recur_mb
        @memcpy(ctx.state[0..state_n], init_st);
        @memset(ctx.out_mb[0 .. tot_tok * out_stride], 0xA5A5);
        const pc_mb: PcGdnRecurMb = .{
            .keys = tc.keys,
            .values = tc.values,
            .gate_sig = tc.gate_sig,
            .norm_mid = tc.norm_mid,
            .eps = tc.eps,
            .cur_bank = tc.bank0,
            .x_stride = tc.x_stride,
            .n_tok = tc.n_tok,
            .tok_off = tc.tok_off,
        };
        if (c.tf_vk_l0_begin(ctx.vk) != 0) return .m2_copy;
        c.tf_vk_l0_dispatch(ctx.vk, VK_PIPE_GDN_RECUR_MB, ctx.s_rmb, &pc_mb, @sizeOf(PcGdnRecurMb), tc.values, 1, 1);
        if (c.tf_vk_l0_submit_wait(ctx.vk) != 0) return .m2_copy;

        const out_d = compareBf16(ctx.out_mb[@as(usize, tc.tok_off) * out_stride ..][0 .. @as(usize, tc.n_tok) * out_stride], ref_slice);
        const st_d = compareF32(ctx.state[0..bank_elems], ref_st[0..bank_elems]);
        mb_out_diffs += out_d.bit_diffs;
        mb_state_diffs += st_d.bit_diffs;
        if (out_d.bit_diffs != 0 or st_d.bit_diffs != 0) mb_ok = false;
    }

    if (mb_ok) {
        const elapsed_ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
        std.debug.print("VK_GDN_RECUR_PROBE: mode=mb (0 bit diffs vs m2, probe_ms={d:.2})\n", .{elapsed_ms});
        return .mb;
    }

    // mb differed on this driver: verify zero-copy dynamic-offset gdn_recur_m2 on `ctx.vk`.
    var dyn_ok = false;
    const align_b = c.tf_vk_l0_min_ssbo_align(ctx.vk);
    const x_pair_b: u64 = 2 * @as(u64, ctx.x_stride) * 2;
    const fr_pair_b: u64 = 2 * @as(u64, ch) * 4;
    const out_pair_b: u64 = 2 * @as(u64, out_stride) * 2;
    const aligned = (align_b > 0) and (x_pair_b % align_b == 0) and (fr_pair_b % align_b == 0) and (out_pair_b % align_b == 0);
    if (c.tf_vk_l0_has_dyn_ssbo(ctx.vk) != 0 and aligned and c.tf_vk_l0_compile_pipe(ctx.vk, VK_PIPE_GDN_RECUR_M2_DYN) == 0) {
        const bufs_dyn = [_]i32{ ctx.bx_mb_id, ctx.bfr_mb_id, ctx.bst_id, ctx.balog_id, ctx.bdt_id, ctx.bnorm_id, ctx.bout_mb_id, ctx.bundo_id };
        const offs_dyn = [_]u64{ 0, 0, 0, 0, 0, 0, 0, 0 };
        const rngs_dyn = [_]u64{ x_pair_b, fr_pair_b, 0, 0, 0, 0, out_pair_b, 0 };
        const s_dyn = c.tf_vk_l0_make_set_ranged(ctx.vk, VK_PIPE_GDN_RECUR_M2_DYN, &bufs_dyn, &offs_dyn, &rngs_dyn, 8);
        if (s_dyn >= 0) {
            dyn_ok = true;
            var rng2: Rng = .{ .state = 0x51A7F00D };
            for (probe_cases) |tc| {
                const tot_tok: usize = @as(usize, tc.tok_off) + tc.n_tok;
                const n_units: u32 = tc.n_tok >> 1;
                rng2.fillBf16(ctx.x_mb[0 .. tot_tok * ctx.x_stride], -2.5, 2.5);
                rng2.fillF32(ctx.fr_mb[0 .. tot_tok * ch], -0.25, 0.25);
                if (tc.zero_init_state) @memset(init_st, 0.0) else rng2.fillF32(init_st, -0.25, 0.25);

                @memcpy(ctx.state[0..state_n], init_st);
                @memset(ctx.undo, 0.0);
                const ref_slice = ref_out[0 .. @as(usize, tc.n_tok) * out_stride];
                for (0..n_units) |u_sz| {
                    const u: u32 = @intCast(u_sz);
                    const tok0: usize = tc.tok_off + 2 * u;
                    @memcpy(ctx.x_m2[0 .. 2 * @as(usize, ctx.x_stride)], ctx.x_mb[tok0 * ctx.x_stride ..][0 .. 2 * @as(usize, ctx.x_stride)]);
                    @memcpy(ctx.fr_m2[0 .. 2 * @as(usize, ch)], ctx.fr_mb[tok0 * ch ..][0 .. 2 * @as(usize, ch)]);
                    const pc_m2: PcGdnRecurM2 = .{
                        .keys = tc.keys, .values = tc.values, .gate_sig = tc.gate_sig, .norm_mid = tc.norm_mid,
                        .eps = tc.eps, .cur_bank = 1, .x_stride = tc.x_stride, .has_pending = 0,
                    };
                    if (c.tf_vk_l0_begin(ctx.vk) != 0) { dyn_ok = false; break; }
                    c.tf_vk_l0_dispatch(ctx.vk, VK_PIPE_GDN_RECUR_M2, ctx.s_rm2, &pc_m2, @sizeOf(PcGdnRecurM2), tc.values, 1, 1);
                    if (c.tf_vk_l0_submit_wait(ctx.vk) != 0) { dyn_ok = false; break; }
                    @memcpy(ref_slice[2 * u_sz * out_stride ..][0 .. 2 * @as(usize, out_stride)], ctx.out_m2[0 .. 2 * @as(usize, out_stride)]);
                }
                if (!dyn_ok) break;
                @memcpy(ref_st, ctx.state[0..state_n]);

                @memcpy(ctx.state[0..state_n], init_st);
                @memset(ctx.undo, 0.0);
                @memset(ctx.out_mb[0 .. tot_tok * out_stride], 0xA5A5);
                if (c.tf_vk_l0_begin(ctx.vk) != 0) { dyn_ok = false; break; }
                for (0..n_units) |u_sz| {
                    const u: u32 = @intCast(u_sz);
                    const tok0: u64 = @as(u64, tc.tok_off) + 2 * @as(u64, u);
                    const dyn_offs = [3]u32{
                        @intCast(tok0 * @as(u64, ctx.x_stride) * 2),
                        @intCast(tok0 * @as(u64, ch) * 4),
                        @intCast(tok0 * @as(u64, out_stride) * 2),
                    };
                    const pc_m2: PcGdnRecurM2 = .{
                        .keys = tc.keys, .values = tc.values, .gate_sig = tc.gate_sig, .norm_mid = tc.norm_mid,
                        .eps = tc.eps, .cur_bank = 1, .x_stride = tc.x_stride, .has_pending = 0,
                    };
                    c.tf_vk_l0_dispatch_dyn(ctx.vk, VK_PIPE_GDN_RECUR_M2_DYN, s_dyn, &dyn_offs, 3, &pc_m2, @sizeOf(PcGdnRecurM2), tc.values, 1, 1);
                }
                if (c.tf_vk_l0_submit_wait(ctx.vk) != 0) { dyn_ok = false; break; }
                const out_d = compareBf16(ctx.out_mb[@as(usize, tc.tok_off) * out_stride ..][0 .. @as(usize, tc.n_tok) * out_stride], ref_slice);
                const st_d = compareF32(ctx.state[0..bank_elems], ref_st[0..bank_elems]);
                if (out_d.bit_diffs != 0 or st_d.bit_diffs != 0) { dyn_ok = false; break; }
            }
        }
    }

    const elapsed_ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
    const chosen: GdnRecurMode = if (dyn_ok) .m2_dyn else .m2_copy;
    std.debug.print(
        "VK_GDN_RECUR_PROBE: mb diffs (out={d} state={d}) -> fallback mode={s} (exact m2, probe_ms={d:.2})\n",
        .{ mb_out_diffs, mb_state_diffs, chosen.name(), elapsed_ms },
    );
    return chosen;
}

/// Ephemeral standalone probe (used when no pre-allocated engine scratch buffers exist).
pub fn probeGdnRecurMode(
    a: std.mem.Allocator,
    all_pipes: []const TfVkSpv,
    keys: u32,
    values: u32,
    x_stride: u32,
    gate_sig: u32,
    norm_mid: u32,
    eps: f32,
) GdnRecurMode {
    const ov = envModeOverride();
    if (ov == .mb) {
        std.debug.print("VK_GDN_RECUR_PROBE: mode=mb (forced via TF_VK_GDN_RECUR_MODE)\n", .{});
        return .mb;
    }
    if (ov == .m2_dyn) {
        std.debug.print("VK_GDN_RECUR_PROBE: mode=m2_dyn (forced via TF_VK_GDN_RECUR_MODE)\n", .{});
        return .m2_dyn;
    }
    if (ov == .m2_copy) {
        std.debug.print("VK_GDN_RECUR_PROBE: mode=m2_copy (forced via TF_VK_GDN_RECUR_MODE)\n", .{});
        return .m2_copy;
    }

    const t0 = nowNs();
    const probe_cases = [2]GdnCase{
        .{
            .name = "probe_nz",
            .keys = keys,
            .values = values,
            .x_stride = x_stride,
            .n_tok = 16,
            .tok_off = 4,
            .zero_init_state = false,
            .bank0 = 1,
            .gate_sig = gate_sig,
            .norm_mid = norm_mid,
            .eps = eps,
        },
        .{
            .name = "probe_zero",
            .keys = keys,
            .values = values,
            .x_stride = x_stride,
            .n_tok = 4,
            .tok_off = 0,
            .zero_init_state = true,
            .bank0 = 0,
            .gate_sig = 1 - (gate_sig & 1),
            .norm_mid = norm_mid,
            .eps = eps,
        },
    };

    var h = GdnHarness.init(all_pipes, keys, values, x_stride, 20, false) orelse {
        std.debug.print("VK_GDN_RECUR_PROBE: harness init failed -> fallback mode=m2_copy\n", .{});
        return .m2_copy;
    };
    defer h.deinit();

    const ref_out = a.alloc(u16, 16 * @as(usize, h.out_stride)) catch return .m2_copy;
    defer a.free(ref_out);

    var rng: Rng = .{ .state = 0x51A7F00D };
    var mb_ok = true;
    var mb_out_diffs: usize = 0;
    var mb_state_diffs: usize = 0;

    for (probe_cases) |tc| {
        h.populateInputs(&rng, tc);
        const ref_slice = ref_out[0 .. @as(usize, tc.n_tok) * h.out_stride];
        if (h.runBaselineM2(tc, ref_slice) == null) return .m2_copy;
        if (h.runCandidate(tc, false, ref_slice)) |res| {
            mb_out_diffs += res.out_diff.bit_diffs;
            mb_state_diffs += res.state_diff.bit_diffs;
            if (!res.ok) mb_ok = false;
        } else {
            mb_ok = false;
        }
    }

    if (mb_ok) {
        const elapsed_ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
        std.debug.print("VK_GDN_RECUR_PROBE: mode=mb (0 bit diffs vs m2, probe_ms={d:.2})\n", .{elapsed_ms});
        return .mb;
    }

    // mb differed on this driver: verify zero-copy dynamic-offset gdn_recur_m2 across all probe cases.
    var dyn_ok = false;
    if (GdnHarness.init(all_pipes, keys, values, x_stride, 20, true)) |hd_val| {
        var hd = hd_val;
        defer hd.deinit();
        if (hd.has_dyn) {
            dyn_ok = true;
            var rng2: Rng = .{ .state = 0x51A7F00D };
            for (probe_cases) |tc| {
                hd.populateInputs(&rng2, tc);
                const ref_slice = ref_out[0 .. @as(usize, tc.n_tok) * hd.out_stride];
                if (hd.runBaselineM2(tc, ref_slice) == null) {
                    dyn_ok = false;
                    break;
                }
                if (hd.runCandidate(tc, true, ref_slice)) |dres| {
                    if (!dres.ok) {
                        dyn_ok = false;
                        break;
                    }
                } else {
                    dyn_ok = false;
                    break;
                }
            }
        }
    }

    const elapsed_ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
    const chosen: GdnRecurMode = if (dyn_ok) .m2_dyn else .m2_copy;
    std.debug.print(
        "VK_GDN_RECUR_PROBE: mb diffs (out={d} state={d}) -> fallback mode={s} (exact m2, probe_ms={d:.2})\n",
        .{ mb_out_diffs, mb_state_diffs, chosen.name(), elapsed_ms },
    );
    return chosen;
}

test "selftest request parsing supports TF_VK_GDN_SELFTEST and TF_VK_BATCH_SELFTEST" {
    try std.testing.expect(!isPairRequested("gdn_recur", null, null));
    try std.testing.expect(!isPairRequested("gdn_recur", "0", null));
    try std.testing.expect(isPairRequested("gdn_recur", "1", null));
    try std.testing.expect(isPairRequested("gdn_recur", "true", null));
    try std.testing.expect(isPairRequested("gdn_recur", null, "gdn_recur"));
    try std.testing.expect(isPairRequested("gdn_recur", null, "qsa_attn, gdn_recur ,q4_gemv"));
    try std.testing.expect(isPairRequested("gdn_recur", null, "all"));
    try std.testing.expect(!isPairRequested("qsa_attn", "1", null));
    try std.testing.expect(isPairRequested("qsa_attn", null, "all"));
}

test "mode override parsing" {
    try std.testing.expectEqual(ModeOverride.auto, parseModeOverride(null));
    try std.testing.expectEqual(ModeOverride.auto, parseModeOverride(""));
    try std.testing.expectEqual(ModeOverride.auto, parseModeOverride("auto"));
    try std.testing.expectEqual(ModeOverride.mb, parseModeOverride("mb"));
    try std.testing.expectEqual(ModeOverride.m2_dyn, parseModeOverride("m2_dyn"));
    try std.testing.expectEqual(ModeOverride.m2_dyn, parseModeOverride("dyn"));
    try std.testing.expectEqual(ModeOverride.m2_copy, parseModeOverride("m2_copy"));
    try std.testing.expectEqual(ModeOverride.m2_copy, parseModeOverride("m2"));
}

test "p953 sn64 mb mode defaults to 2 (r2 exact) and keeps raw opt-in only" {
    try std.testing.expectEqual(@as(u8, 2), parseP953Sn64MbMode(null));
    try std.testing.expectEqual(@as(u8, 2), parseP953Sn64MbMode(""));
    try std.testing.expectEqual(@as(u8, 2), parseP953Sn64MbMode("   "));
    try std.testing.expectEqual(@as(u8, 2), parseP953Sn64MbMode("2"));
    try std.testing.expectEqual(@as(u8, 2), parseP953Sn64MbMode("r2"));
    try std.testing.expectEqual(@as(u8, 2), parseP953Sn64MbMode("true"));
    try std.testing.expectEqual(@as(u8, 2), parseP953Sn64MbMode("on"));
    try std.testing.expectEqual(@as(u8, 2), parseP953Sn64MbMode("unknown"));
    try std.testing.expectEqual(@as(u8, 1), parseP953Sn64MbMode("1"));
    try std.testing.expectEqual(@as(u8, 1), parseP953Sn64MbMode("r1"));
    try std.testing.expectEqual(@as(u8, 0), parseP953Sn64MbMode("0"));
    try std.testing.expectEqual(@as(u8, 0), parseP953Sn64MbMode("false"));
    try std.testing.expectEqual(@as(u8, 0), parseP953Sn64MbMode("off"));
    try std.testing.expectEqual(@as(u8, 0), parseP953Sn64MbMode("raw"));
    if (std.c.getenv("TF_VK_P953_SN64_MB") == null) {
        try std.testing.expectEqual(@as(u8, 2), envP953Sn64MbMode());
    }
}

test "TF_VK_PREFILL_EXACT_M16 defaults off and parses all modes" {
    const off = ExactM16Mode{};
    const all = ExactM16Mode{ .body = true, .moe = true };
    const body = ExactM16Mode{ .body = true, .moe = false };
    const moe = ExactM16Mode{ .body = false, .moe = true };
    try std.testing.expectEqual(off, parsePrefillExactM16(null));
    try std.testing.expectEqual(off, parsePrefillExactM16(""));
    try std.testing.expectEqual(off, parsePrefillExactM16("0"));
    try std.testing.expectEqual(off, parsePrefillExactM16("false"));
    try std.testing.expectEqual(off, parsePrefillExactM16("off"));
    try std.testing.expectEqual(off, parsePrefillExactM16("unknown"));
    try std.testing.expectEqual(all, parsePrefillExactM16("1"));
    try std.testing.expectEqual(all, parsePrefillExactM16("true"));
    try std.testing.expectEqual(all, parsePrefillExactM16("on"));
    try std.testing.expectEqual(all, parsePrefillExactM16("all"));
    try std.testing.expectEqual(body, parsePrefillExactM16("body"));
    try std.testing.expectEqual(body, parsePrefillExactM16("2"));
    try std.testing.expectEqual(moe, parsePrefillExactM16("moe"));
    try std.testing.expectEqual(moe, parsePrefillExactM16("3"));
    if (std.c.getenv("TF_VK_PREFILL_EXACT_M16") == null) {
        try std.testing.expectEqual(off, envPrefillExactM16());
    }
}

test "emitExactMoETiles preserves baseline cap=4 (cnt>=2 vs cnt==1) parity for cap=8 and cap=16 across counts 1..64" {
    var base_tiles: [64 * 4]u32 = undefined;
    var cand_tiles: [64 * 4]u32 = undefined;
    var base_ge2: [64]bool = undefined;
    var cand_ge2: [64]bool = undefined;

    for ([_]u32{ 8, 16 }) |tile_cap| {
        for (1..65) |cnt_us| {
            const count: u32 = @intCast(cnt_us);
            var n_base: u32 = 0;
            var n_cand: u32 = 0;
            emitExactMoETiles(&base_tiles, &n_base, 7, 100, count, 4, false);
            emitExactMoETiles(&cand_tiles, &n_cand, 7, 100, count, tile_cap, true);

            try std.testing.expect(n_cand <= n_base);
            var covered_base: u32 = 0;
            for (0..n_base) |ti| {
                const off = base_tiles[ti * 4 + 1] - 100;
                const tc = base_tiles[ti * 4 + 2];
                try std.testing.expectEqual(@as(u32, 7), base_tiles[ti * 4 + 0]);
                try std.testing.expectEqual(covered_base, off);
                try std.testing.expect(tc >= 1 and tc <= 4);
                for (0..tc) |k| base_ge2[off + k] = (tc >= 2);
                covered_base += tc;
            }
            try std.testing.expectEqual(count, covered_base);

            var covered_cand: u32 = 0;
            for (0..n_cand) |ti| {
                const off = cand_tiles[ti * 4 + 1] - 100;
                const tc = cand_tiles[ti * 4 + 2];
                try std.testing.expectEqual(@as(u32, 7), cand_tiles[ti * 4 + 0]);
                try std.testing.expectEqual(covered_cand, off);
                try std.testing.expect(tc >= 1 and tc <= tile_cap);
                for (0..tc) |k| cand_ge2[off + k] = (tc >= 2);
                covered_cand += tc;
            }
            try std.testing.expectEqual(count, covered_cand);

            for (0..count) |k| {
                try std.testing.expectEqual(base_ge2[k], cand_ge2[k]);
            }
        }
    }
}

test "compareBf16 and compareF32 report exact bit diffs and max abs diff" {
    const a16 = [_]u16{ f32ToBf16(1.0), f32ToBf16(2.0), f32ToBf16(-0.5), 0x0000 };
    const b16 = [_]u16{ f32ToBf16(1.0), f32ToBf16(2.25), f32ToBf16(-0.5), 0x8000 }; // +0.0 vs -0.0
    const d16 = compareBf16(&a16, &b16);
    try std.testing.expectEqual(@as(usize, 2), d16.bit_diffs);
    try std.testing.expectEqual(@as(usize, 4), d16.total);
    try std.testing.expectEqual(@as(usize, 1), d16.first_idx);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), d16.max_abs_diff, 1e-6);

    const a32 = [_]f32{ 1.0, 2.0, -3.5 };
    const b32 = [_]f32{ 1.0, 2.0, -3.0 };
    const d32 = compareF32(&a32, &b32);
    try std.testing.expectEqual(@as(usize, 1), d32.bit_diffs);
    try std.testing.expectEqual(@as(usize, 2), d32.first_idx);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), d32.max_abs_diff, 1e-6);
}
