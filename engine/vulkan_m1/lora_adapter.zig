//! Runtime LoRA adapter loader, strict model validator, layout packer, and CPU reference.
//! Enabled by `TF_VK_LORA=<path.safetensors>` (off by default).
//!
//! Supported HF PEFT-style safetensors format:
//!   - Tensor names: `model.language_model.layers.<L>.<module>.lora_A` [rank, in]
//!                   `model.language_model.layers.<L>.<module>.lora_B` [out, rank]
//!   - Modules:
//!       * `mlp.shared_expert.gate_proj`  (all layers, in=D, out=MI)
//!       * `mlp.shared_expert.up_proj`    (all layers, in=D, out=MI)
//!       * `mlp.shared_expert.down_proj`  (all layers, in=MI, out=D)
//!       * `self_attn.o_proj`             (full-attention layers, in=NQ*HD, out=D)
//!       * `linear_attn.out_proj`         (DeltaNet layers, in=VW, out=D)
//!       * `linear_attn.in_proj_z`        (DeltaNet layers, in=D, out=VW)
//!   - Metadata: `__metadata__.effective_scale` (or fallback `lora_alpha`/`alpha` + `use_rslora`).
//!   - V-head order: the TritSpeed phone engine loads HF safetensors directly in native HF grouped
//!     V-head order (`kh = head / (VH / KH)` in `gdn_recur*.comp`), matching unpermuted HF PEFT
//!     adapters with no V-head permutation (`VHeadLayout.hf_grouped`).
const std = @import("std");

pub const Error = error{
    OpenFailed,
    ReadFailed,
    BadHeader,
    BadMetadata,
    BadTensorName,
    BadLayer,
    LayerKindMismatch,
    BadShape,
    UnsupportedDtype,
    DuplicateTensor,
    UnpairedTensor,
    EmptyAdapter,
    OutOfMemory,
};

pub const ModuleKind = enum(u8) {
    sh_gate = 0,
    sh_up = 1,
    sh_down = 2,
    self_o_proj = 3,
    lin_out_proj = 4,
    lin_in_proj_z = 5,

    pub fn name(self: ModuleKind) []const u8 {
        return switch (self) {
            .sh_gate => "mlp.shared_expert.gate_proj",
            .sh_up => "mlp.shared_expert.up_proj",
            .sh_down => "mlp.shared_expert.down_proj",
            .self_o_proj => "self_attn.o_proj",
            .lin_out_proj => "linear_attn.out_proj",
            .lin_in_proj_z => "linear_attn.in_proj_z",
        };
    }

    pub fn shortName(self: ModuleKind) []const u8 {
        return switch (self) {
            .sh_gate => "sh_gate",
            .sh_up => "sh_up",
            .sh_down => "sh_down",
            .self_o_proj => "o_proj",
            .lin_out_proj => "out_proj",
            .lin_in_proj_z => "in_proj_z",
        };
    }

    /// `lora_b_add.comp` reads B transposed [rank, out_dim] for 256B coalesced access across threads;
    /// `shared_gate_up_act_*_lora.comp` reads B row-major [out_dim, rank] across 16/32-lane sub-warps.
    pub fn storeBTransposed(self: ModuleKind) bool {
        return switch (self) {
            .sh_gate, .sh_up => false,
            .sh_down, .self_o_proj, .lin_out_proj, .lin_in_proj_z => true,
        };
    }
};

pub const NUM_KINDS: usize = 6;
pub const MAX_RANK: u32 = 64;
pub const ABSENT_OFF: u32 = 0xFFFF_FFFF;

pub const VHeadLayout = enum {
    /// Native HF grouped order: head = kh * (VH / KH) + g (used by TritSpeed phone engine).
    hf_grouped,
    /// Interleaved/strided order: head = g * KH + kh (llama.cpp GGUF ssm_out layout).
    llama_interleaved,
};

pub const ModelSpec = struct {
    n_layers: u32,
    d_model: u32,
    d_ff: u32,
    attn_out_dim: u32,
    value_width: u32,
    key_heads: u32,
    value_heads: u32,
    is_linear: []const bool,

    pub fn dimsFor(self: ModelSpec, kind: ModuleKind) struct { in_dim: u32, out_dim: u32 } {
        return switch (kind) {
            .sh_gate, .sh_up => .{ .in_dim = self.d_model, .out_dim = self.d_ff },
            .sh_down => .{ .in_dim = self.d_ff, .out_dim = self.d_model },
            .self_o_proj => .{ .in_dim = self.attn_out_dim, .out_dim = self.d_model },
            .lin_out_proj => .{ .in_dim = self.value_width, .out_dim = self.d_model },
            .lin_in_proj_z => .{ .in_dim = self.d_model, .out_dim = self.value_width },
        };
    }
};

pub const ModuleSlot = struct {
    present: bool = false,
    rank: u32 = 0,
    in_dim: u32 = 0,
    out_dim: u32 = 0,
    a_off: u32 = ABSENT_OFF,
    b_off: u32 = ABSENT_OFF,
    b_transposed: bool = false,
};

pub const LayerModules = struct {
    mods: [NUM_KINDS]ModuleSlot = @splat(.{}),

    pub fn get(self: *const LayerModules, kind: ModuleKind) ?ModuleSlot {
        const s = self.mods[@intFromEnum(kind)];
        return if (s.present) s else null;
    }

    pub fn hasSharedGateOrUp(self: *const LayerModules) bool {
        return self.mods[@intFromEnum(ModuleKind.sh_gate)].present or
            self.mods[@intFromEnum(ModuleKind.sh_up)].present;
    }
};

pub const LoraAdapter = struct {
    scale: f32,
    max_rank: u32,
    total_floats: usize,
    n_modules: u32,
    counts: [NUM_KINDS]u32,
    layers_touched: u32,
    vhead_layout: VHeadLayout,
    vhead_permuted: bool,
    layers: []LayerModules,
    weights: []f32,

    pub fn deinit(self: *LoraAdapter, a: std.mem.Allocator) void {
        if (self.weights.len > 0) a.free(self.weights);
        if (self.layers.len > 0) a.free(self.layers);
        self.weights = &.{};
        self.layers = &.{};
    }

    /// Release the temporary host weight array after copying it into the persistently mapped VkBuf.
    pub fn releaseHostWeights(self: *LoraAdapter, a: std.mem.Allocator) void {
        if (self.weights.len > 0) {
            a.free(self.weights);
            self.weights = &.{};
        }
    }

    pub fn residentBytes(self: *const LoraAdapter) usize {
        return self.total_floats * @sizeOf(f32);
    }

    pub fn residentBytesFor(self: *const LoraAdapter, bf16: bool) usize {
        return self.total_floats * (if (bf16) @as(usize, @sizeOf(u16)) else @sizeOf(f32));
    }

    /// Quantize packed F32 adapter weights into BF16 (used only when TF_VK_LORA_BF16=1, off by default).
    pub fn copyWeightsAsBf16(self: *const LoraAdapter, dst: []u16) void {
        std.debug.assert(dst.len >= self.total_floats);
        for (self.weights, 0..) |v, i| {
            dst[i] = f32ToBf16(v);
        }
    }

    pub fn layer(self: *const LoraAdapter, L: usize) *const LayerModules {
        return &self.layers[L];
    }
};

/// Map an HF grouped V-head index (`kh * group + g`) to llama.cpp interleaved V-head index (`g * KH + kh`).
pub fn hfGroupedToInterleaved(head: usize, key_heads: usize, value_heads: usize) usize {
    const group = value_heads / key_heads;
    const kh = head / group;
    const g = head % group;
    return g * key_heads + kh;
}

/// Inverse mapping: llama.cpp interleaved V-head index (`g * KH + kh`) -> HF grouped (`kh * group + g`).
pub fn interleavedToHfGrouped(head: usize, key_heads: usize, value_heads: usize) usize {
    const group = value_heads / key_heads;
    const g = head / key_heads;
    const kh = head % key_heads;
    return kh * group + g;
}

const TensorDtype = enum { f32, bf16, f16 };

const ParsedTensor = struct {
    present: bool = false,
    dtype: TensorDtype = .f32,
    s0: u32 = 0,
    s1: u32 = 0,
    o0: u64 = 0,
    o1: u64 = 0,
};

const ParsedName = struct {
    layer: u32,
    kind: ModuleKind,
    is_b: bool,
};

fn parseTensorName(name: []const u8) ?ParsedName {
    const prefix = "model.language_model.layers.";
    if (!std.mem.startsWith(u8, name, prefix)) return null;
    const rest = name[prefix.len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    if (dot == 0) return null;
    const layer = std.fmt.parseInt(u32, rest[0..dot], 10) catch return null;
    const tail = rest[dot + 1 ..];

    var mod_str: []const u8 = undefined;
    var is_b: bool = false;
    if (std.mem.endsWith(u8, tail, ".lora_A")) {
        mod_str = tail[0 .. tail.len - ".lora_A".len];
        is_b = false;
    } else if (std.mem.endsWith(u8, tail, ".lora_B")) {
        mod_str = tail[0 .. tail.len - ".lora_B".len];
        is_b = true;
    } else {
        return null;
    }

    const kind: ModuleKind = if (std.mem.eql(u8, mod_str, "mlp.shared_expert.gate_proj"))
        .sh_gate
    else if (std.mem.eql(u8, mod_str, "mlp.shared_expert.up_proj"))
        .sh_up
    else if (std.mem.eql(u8, mod_str, "mlp.shared_expert.down_proj"))
        .sh_down
    else if (std.mem.eql(u8, mod_str, "self_attn.o_proj"))
        .self_o_proj
    else if (std.mem.eql(u8, mod_str, "linear_attn.out_proj"))
        .lin_out_proj
    else if (std.mem.eql(u8, mod_str, "linear_attn.in_proj_z"))
        .lin_in_proj_z
    else
        return null;

    return .{ .layer = layer, .kind = kind, .is_b = is_b };
}

fn parseJsonFloat(val: std.json.Value) ?f64 {
    return switch (val) {
        .string => |s| std.fmt.parseFloat(f64, std.mem.trim(u8, s, " \t\r\n")) catch null,
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn parseJsonBool(val: std.json.Value) bool {
    return switch (val) {
        .bool => |b| b,
        .integer => |i| i != 0,
        .string => |s| blk: {
            const t = std.mem.trim(u8, s, " \t\r\n");
            break :blk std.ascii.eqlIgnoreCase(t, "true") or std.mem.eql(u8, t, "1");
        },
        else => false,
    };
}

fn parseScaleFromMetadata(root: std.json.ObjectMap, fallback_rank: u32) Error!f32 {
    const meta_val = root.get("__metadata__") orelse {
        std.debug.print("VK_LORA error: missing __metadata__ (cannot determine effective_scale)\n", .{});
        return Error.BadMetadata;
    };
    if (meta_val != .object) {
        std.debug.print("VK_LORA error: __metadata__ is not a JSON object\n", .{});
        return Error.BadMetadata;
    }
    const meta = meta_val.object;
    if (meta.get("effective_scale")) |es| {
        const f = parseJsonFloat(es) orelse {
            std.debug.print("VK_LORA error: invalid __metadata__.effective_scale\n", .{});
            return Error.BadMetadata;
        };
        if (!std.math.isFinite(f)) {
            std.debug.print("VK_LORA error: non-finite __metadata__.effective_scale\n", .{});
            return Error.BadMetadata;
        }
        return @floatCast(f);
    }
    const alpha_v = meta.get("lora_alpha") orelse meta.get("alpha") orelse {
        std.debug.print("VK_LORA error: __metadata__ has neither effective_scale nor lora_alpha\n", .{});
        return Error.BadMetadata;
    };
    const alpha = parseJsonFloat(alpha_v) orelse {
        std.debug.print("VK_LORA error: invalid lora_alpha in __metadata__\n", .{});
        return Error.BadMetadata;
    };
    const r_f: f64 = if (meta.get("r")) |rv|
        (parseJsonFloat(rv) orelse @as(f64, @floatFromInt(fallback_rank)))
    else
        @floatFromInt(fallback_rank);
    if (!std.math.isFinite(alpha) or !std.math.isFinite(r_f) or r_f <= 0.0) {
        std.debug.print("VK_LORA error: invalid alpha/rank in __metadata__\n", .{});
        return Error.BadMetadata;
    }
    const rslora = if (meta.get("use_rslora")) |rs| parseJsonBool(rs) else false;
    const denom: f64 = if (rslora) @sqrt(r_f) else r_f;
    const sc: f64 = alpha / denom;
    if (!std.math.isFinite(sc)) return Error.BadMetadata;
    return @floatCast(sc);
}

fn preadAll(fd: std.c.fd_t, dst: []u8, off: u64) bool {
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

pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub inline fn f16ToF32(bits: u16) f32 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

pub inline fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x40);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn readTensorAsF32(fd: std.c.fd_t, data_off: u64, t: ParsedTensor, raw_scratch: []u8, dst: []f32) Error!void {
    const n: usize = @as(usize, t.s0) * @as(usize, t.s1);
    const elem_b: usize = if (t.dtype == .f32) 4 else 2;
    const n_bytes = n * elem_b;
    if (raw_scratch.len < n_bytes or dst.len < n) return Error.BadShape;
    if (!preadAll(fd, raw_scratch[0..n_bytes], data_off + t.o0)) return Error.ReadFailed;
    switch (t.dtype) {
        .f32 => {
            for (0..n) |i| {
                dst[i] = @bitCast(std.mem.readInt(u32, raw_scratch[i * 4 ..][0..4], .little));
            }
        },
        .bf16 => {
            for (0..n) |i| {
                dst[i] = bf16ToF32(std.mem.readInt(u16, raw_scratch[i * 2 ..][0..2], .little));
            }
        },
        .f16 => {
            for (0..n) |i| {
                dst[i] = f16ToF32(std.mem.readInt(u16, raw_scratch[i * 2 ..][0..2], .little));
            }
        },
    }
}

/// Load, validate, and pack a PEFT LoRA `.safetensors` file against `spec`.
pub fn loadFile(a: std.mem.Allocator, path: [:0]const u8, spec: ModelSpec, vhead_layout: VHeadLayout) Error!LoraAdapter {
    if (spec.n_layers == 0 or spec.is_linear.len != spec.n_layers) return Error.BadShape;
    if (spec.key_heads == 0 or spec.value_heads == 0 or spec.value_heads % spec.key_heads != 0) return Error.BadShape;
    if (spec.value_width % spec.value_heads != 0) return Error.BadShape;

    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) {
        std.debug.print("VK_LORA error: cannot open '{s}'\n", .{path});
        return Error.OpenFailed;
    }
    defer _ = std.c.close(fd);

    const end_off = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end_off < 8) {
        std.debug.print("VK_LORA error: file too small ({d} bytes): '{s}'\n", .{ end_off, path });
        return Error.BadHeader;
    }
    const file_size: u64 = @intCast(end_off);

    var lb: [8]u8 = undefined;
    if (!preadAll(fd, &lb, 0)) return Error.ReadFailed;
    const hlen = std.mem.readInt(u64, &lb, .little);
    if (hlen == 0 or hlen > 64 * 1024 * 1024 or 8 + hlen > file_size) {
        std.debug.print("VK_LORA error: invalid safetensors header length {d}\n", .{hlen});
        return Error.BadHeader;
    }
    const data_off: u64 = 8 + hlen;

    const hb = a.alloc(u8, @intCast(hlen)) catch return Error.OutOfMemory;
    defer a.free(hb);
    if (!preadAll(fd, hb, 8)) return Error.ReadFailed;

    const parsed = std.json.parseFromSlice(std.json.Value, a, hb, .{ .allocate = .alloc_always }) catch {
        std.debug.print("VK_LORA error: malformed safetensors JSON header\n", .{});
        return Error.BadHeader;
    };
    defer parsed.deinit();
    if (parsed.value != .object) return Error.BadHeader;

    const n_slots: usize = @as(usize, spec.n_layers) * NUM_KINDS;
    const a_tbl = a.alloc(ParsedTensor, n_slots) catch return Error.OutOfMemory;
    defer a.free(a_tbl);
    const b_tbl = a.alloc(ParsedTensor, n_slots) catch return Error.OutOfMemory;
    defer a.free(b_tbl);
    @memset(a_tbl, .{});
    @memset(b_tbl, .{});

    var it = parsed.value.object.iterator();
    while (it.next()) |kv| {
        const key = kv.key_ptr.*;
        if (std.mem.eql(u8, key, "__metadata__")) continue;
        const pn = parseTensorName(key) orelse {
            std.debug.print("VK_LORA error: unsupported or unrecognized tensor name '{s}'\n", .{key});
            return Error.BadTensorName;
        };
        if (pn.layer >= spec.n_layers) {
            std.debug.print("VK_LORA error: layer {d} out of range (model has {d} layers) on '{s}'\n", .{ pn.layer, spec.n_layers, key });
            return Error.BadLayer;
        }
        const is_lin = spec.is_linear[pn.layer];
        if (pn.kind == .self_o_proj and is_lin) {
            std.debug.print("VK_LORA error: self_attn.o_proj on linear_attn layer {d} ('{s}')\n", .{ pn.layer, key });
            return Error.LayerKindMismatch;
        }
        if ((pn.kind == .lin_out_proj or pn.kind == .lin_in_proj_z) and !is_lin) {
            std.debug.print("VK_LORA error: {s} on self_attn layer {d} ('{s}')\n", .{ pn.kind.name(), pn.layer, key });
            return Error.LayerKindMismatch;
        }

        const ent = kv.value_ptr.*;
        if (ent != .object) return Error.BadHeader;
        const dt_v = ent.object.get("dtype") orelse return Error.BadHeader;
        const sh_v = ent.object.get("shape") orelse return Error.BadHeader;
        const of_v = ent.object.get("data_offsets") orelse return Error.BadHeader;
        if (dt_v != .string or sh_v != .array or of_v != .array or of_v.array.items.len != 2) return Error.BadHeader;

        const dtype: TensorDtype = if (std.mem.eql(u8, dt_v.string, "F32"))
            .f32
        else if (std.mem.eql(u8, dt_v.string, "BF16"))
            .bf16
        else if (std.mem.eql(u8, dt_v.string, "F16"))
            .f16
        else {
            std.debug.print("VK_LORA error: unsupported dtype '{s}' on '{s}'\n", .{ dt_v.string, key });
            return Error.UnsupportedDtype;
        };

        if (sh_v.array.items.len != 2 or sh_v.array.items[0] != .integer or sh_v.array.items[1] != .integer) {
            std.debug.print("VK_LORA error: tensor '{s}' must be 2D\n", .{key});
            return Error.BadShape;
        }
        const raw_s0 = sh_v.array.items[0].integer;
        const raw_s1 = sh_v.array.items[1].integer;
        if (raw_s0 <= 0 or raw_s1 <= 0 or raw_s0 > std.math.maxInt(u32) or raw_s1 > std.math.maxInt(u32)) {
            std.debug.print("VK_LORA error: invalid shape [{d},{d}] on '{s}'\n", .{ raw_s0, raw_s1, key });
            return Error.BadShape;
        }
        const s0: u32 = @intCast(raw_s0);
        const s1: u32 = @intCast(raw_s1);

        const dims = spec.dimsFor(pn.kind);
        if (!pn.is_b) {
            if (s0 == 0 or s0 > MAX_RANK or s1 != dims.in_dim) {
                std.debug.print("VK_LORA error: shape mismatch on '{s}': got [{d},{d}], expected [1..{d},{d}]\n", .{ key, s0, s1, MAX_RANK, dims.in_dim });
                return Error.BadShape;
            }
        } else {
            if (s0 != dims.out_dim or s1 == 0 or s1 > MAX_RANK) {
                std.debug.print("VK_LORA error: shape mismatch on '{s}': got [{d},{d}], expected [{d},1..{d}]\n", .{ key, s0, s1, dims.out_dim, MAX_RANK });
                return Error.BadShape;
            }
        }

        if (of_v.array.items[0] != .integer or of_v.array.items[1] != .integer) return Error.BadHeader;
        const raw_o0 = of_v.array.items[0].integer;
        const raw_o1 = of_v.array.items[1].integer;
        if (raw_o0 < 0 or raw_o1 < raw_o0) return Error.BadHeader;
        const o0: u64 = @intCast(raw_o0);
        const o1: u64 = @intCast(raw_o1);
        const elem_b: u64 = if (dtype == .f32) 4 else 2;
        const expect_b: u64 = @as(u64, s0) * @as(u64, s1) * elem_b;
        if (o1 - o0 != expect_b or o1 > file_size - data_off) {
            std.debug.print("VK_LORA error: bad data_offsets [{d},{d}] on '{s}' (expected {d} bytes)\n", .{ o0, o1, key, expect_b });
            return Error.BadShape;
        }

        const idx = @as(usize, pn.layer) * NUM_KINDS + @intFromEnum(pn.kind);
        const dst_t = if (pn.is_b) &b_tbl[idx] else &a_tbl[idx];
        if (dst_t.present) {
            std.debug.print("VK_LORA error: duplicate tensor '{s}'\n", .{key});
            return Error.DuplicateTensor;
        }
        dst_t.* = .{ .present = true, .dtype = dtype, .s0 = s0, .s1 = s1, .o0 = o0, .o1 = o1 };
    }

    const layers = a.alloc(LayerModules, spec.n_layers) catch return Error.OutOfMemory;
    errdefer a.free(layers);
    @memset(layers, .{});

    var total_floats: usize = 0;
    var max_rank: u32 = 0;
    var max_tensor_elems: usize = 0;
    var n_modules: u32 = 0;
    var counts: [NUM_KINDS]u32 = @splat(0);
    var layers_touched: u32 = 0;

    for (0..spec.n_layers) |L| {
        var any_l = false;
        for (0..NUM_KINDS) |ki| {
            const kind: ModuleKind = @enumFromInt(ki);
            const idx = L * NUM_KINDS + ki;
            const ta = a_tbl[idx];
            const tb = b_tbl[idx];
            if (!ta.present and !tb.present) continue;
            if (ta.present != tb.present) {
                std.debug.print("VK_LORA error: unpaired lora_A/lora_B at layer {d} {s}\n", .{ L, kind.name() });
                return Error.UnpairedTensor;
            }
            if (ta.s0 != tb.s1) {
                std.debug.print("VK_LORA error: rank mismatch at layer {d} {s}: A rank={d} != B rank={d}\n", .{ L, kind.name(), ta.s0, tb.s1 });
                return Error.BadShape;
            }
            const r = ta.s0;
            const in_dim = ta.s1;
            const out_dim = tb.s0;
            const a_elems: usize = @as(usize, r) * @as(usize, in_dim);
            const b_elems: usize = @as(usize, out_dim) * @as(usize, r);
            const a_pad: usize = (a_elems + 7) & ~@as(usize, 7);
            const b_pad: usize = (b_elems + 7) & ~@as(usize, 7);
            if (total_floats + a_pad + b_pad > std.math.maxInt(u32)) return Error.BadShape;

            const a_off: u32 = @intCast(total_floats);
            total_floats += a_pad;
            const b_off: u32 = @intCast(total_floats);
            total_floats += b_pad;

            layers[L].mods[ki] = .{
                .present = true,
                .rank = r,
                .in_dim = in_dim,
                .out_dim = out_dim,
                .a_off = a_off,
                .b_off = b_off,
                .b_transposed = kind.storeBTransposed(),
            };
            max_rank = @max(max_rank, r);
            max_tensor_elems = @max(max_tensor_elems, @max(a_elems, b_elems));
            n_modules += 1;
            counts[ki] += 1;
            any_l = true;
        }
        if (any_l) layers_touched += 1;
    }

    if (n_modules == 0) {
        std.debug.print("VK_LORA error: adapter contains 0 modules\n", .{});
        return Error.EmptyAdapter;
    }

    const scale = try parseScaleFromMetadata(parsed.value.object, max_rank);

    const weights = a.alloc(f32, total_floats) catch return Error.OutOfMemory;
    errdefer a.free(weights);
    @memset(weights, 0.0);
    const raw_scratch = a.alloc(u8, max_tensor_elems * 4) catch return Error.OutOfMemory;
    defer a.free(raw_scratch);
    const tmp_f32 = a.alloc(f32, max_tensor_elems) catch return Error.OutOfMemory;
    defer a.free(tmp_f32);

    const do_perm = (vhead_layout == .llama_interleaved) and (spec.value_heads > spec.key_heads);
    const v_hd: usize = spec.value_width / spec.value_heads;
    const kh: usize = spec.key_heads;
    const vh: usize = spec.value_heads;

    for (0..spec.n_layers) |L| {
        for (0..NUM_KINDS) |ki| {
            const slot = layers[L].mods[ki];
            if (!slot.present) continue;
            const kind: ModuleKind = @enumFromInt(ki);
            const idx = L * NUM_KINDS + ki;
            const r: usize = slot.rank;
            const in_d: usize = slot.in_dim;
            const out_d: usize = slot.out_dim;

            // Load A [r, in_d]
            const a_dst = weights[slot.a_off..][0 .. r * in_d];
            if (do_perm and kind == .lin_out_proj) {
                try readTensorAsF32(fd, data_off, a_tbl[idx], raw_scratch, tmp_f32[0 .. r * in_d]);
                for (0..r) |ri| {
                    for (0..vh) |hf_h| {
                        const eng_h = hfGroupedToInterleaved(hf_h, kh, vh);
                        @memcpy(
                            a_dst[ri * in_d + eng_h * v_hd ..][0..v_hd],
                            tmp_f32[ri * in_d + hf_h * v_hd ..][0..v_hd],
                        );
                    }
                }
            } else {
                try readTensorAsF32(fd, data_off, a_tbl[idx], raw_scratch, a_dst);
            }

            // Load B [out_d, r], optionally permuting V-head rows (in_proj_z) and/or transposing to [r, out_d]
            const b_dst = weights[slot.b_off..][0 .. out_d * r];
            if (slot.b_transposed) {
                try readTensorAsF32(fd, data_off, b_tbl[idx], raw_scratch, tmp_f32[0 .. out_d * r]);
                if (do_perm and kind == .lin_in_proj_z) {
                    for (0..vh) |hf_h| {
                        const eng_h = hfGroupedToInterleaved(hf_h, kh, vh);
                        for (0..v_hd) |d| {
                            const src_j = hf_h * v_hd + d;
                            const dst_j = eng_h * v_hd + d;
                            for (0..r) |ri| {
                                b_dst[ri * out_d + dst_j] = tmp_f32[src_j * r + ri];
                            }
                        }
                    }
                } else {
                    for (0..out_d) |j| {
                        for (0..r) |ri| {
                            b_dst[ri * out_d + j] = tmp_f32[j * r + ri];
                        }
                    }
                }
            } else {
                try readTensorAsF32(fd, data_off, b_tbl[idx], raw_scratch, b_dst);
            }
        }
    }

    return .{
        .scale = scale,
        .max_rank = max_rank,
        .total_floats = total_floats,
        .n_modules = n_modules,
        .counts = counts,
        .layers_touched = layers_touched,
        .vhead_layout = vhead_layout,
        .vhead_permuted = do_perm,
        .layers = layers,
        .weights = weights,
    };
}

// ---------- Double-precision CPU reference (used by TF_VK_TS_CHECK & unit tests) ----------

/// Compute exact FP64 LoRA delta `out[j] = scale * sum_r B[j, r] * (sum_k A[r, k] * bf(x[k]))`
/// reading directly from the packed GPU weight layout (`weights`, `slot`).
pub fn computeDeltaF64(weights: []const f32, slot: ModuleSlot, scale: f32, x_bf16: []const u16, out_f64: []f64) void {
    const r: usize = slot.rank;
    const in_d: usize = slot.in_dim;
    const out_d: usize = slot.out_dim;
    var h: [MAX_RANK]f64 = @splat(0.0);
    const a_mat = weights[slot.a_off..][0 .. r * in_d];
    const sc: f64 = scale;
    for (0..r) |ri| {
        var acc: f64 = 0.0;
        const a_row = a_mat[ri * in_d ..][0..in_d];
        for (0..in_d) |k| {
            acc += @as(f64, a_row[k]) * @as(f64, bf16ToF32(x_bf16[k]));
        }
        h[ri] = acc * sc;
    }
    const b_mat = weights[slot.b_off..][0 .. out_d * r];
    if (slot.b_transposed) {
        @memset(out_f64[0..out_d], 0.0);
        for (0..r) |ri| {
            const hr = h[ri];
            const b_row = b_mat[ri * out_d ..][0..out_d];
            for (0..out_d) |j| {
                out_f64[j] += @as(f64, b_row[j]) * hr;
            }
        }
    } else {
        for (0..out_d) |j| {
            var acc: f64 = 0.0;
            const b_row = b_mat[j * r ..][0..r];
            for (0..r) |ri| {
                acc += @as(f64, b_row[ri]) * h[ri];
            }
            out_f64[j] = acc;
        }
    }
}

/// Apply in-place BF16 residual LoRA delta to `y_bf16`:
///   `y[t, y_off + j] = to_bf16(bf(y[t, y_off + j]) + scale * (B @ (A @ x[t]))[j])`
pub fn applyLinearResidualRefF64(
    a: std.mem.Allocator,
    weights: []const f32,
    slot: ModuleSlot,
    scale: f32,
    x_bf16: []const u16,
    y_bf16: []u16,
    x_stride: usize,
    y_off: usize,
    y_stride: usize,
    n_tok: usize,
) !void {
    const delta = try a.alloc(f64, slot.out_dim);
    defer a.free(delta);
    for (0..n_tok) |t| {
        const x_row = x_bf16[t * x_stride ..][0..slot.in_dim];
        computeDeltaF64(weights, slot, scale, x_row, delta);
        const y_row = y_bf16[t * y_stride + y_off ..][0..slot.out_dim];
        for (0..slot.out_dim) |j| {
            const sum_f32: f32 = @floatCast(@as(f64, bf16ToF32(y_row[j])) + delta[j]);
            y_row[j] = f32ToBf16(sum_f32);
        }
    }
}

/// Apply fused shared-expert gate+up+SwiGLU with optional gate/up LoRA in FP64 reference precision.
pub fn applySharedGuaRefF64(
    weights: []const f32,
    gate_slot: ?ModuleSlot,
    up_slot: ?ModuleSlot,
    scale: f32,
    x_bf16: []const u16,
    base_gate_f32: []const f32,
    base_up_f32: []const f32,
    out_bf16: []u16,
) void {
    const n = base_gate_f32.len;
    var dg: [2048]f64 = @splat(0.0);
    var du: [2048]f64 = @splat(0.0);
    std.debug.assert(n <= dg.len);
    if (gate_slot) |gs| computeDeltaF64(weights, gs, scale, x_bf16, dg[0..n]);
    if (up_slot) |us| computeDeltaF64(weights, us, scale, x_bf16, du[0..n]);
    for (0..n) |i| {
        const g_f: f32 = @floatCast(@as(f64, base_gate_f32[i]) + dg[i]);
        const u_f: f32 = @floatCast(@as(f64, base_up_f32[i]) + du[i]);
        const g_bf: f32 = bf16ToF32(f32ToBf16(g_f));
        const u_bf: f32 = bf16ToF32(f32ToBf16(u_f));
        const silu_g: f32 = g_bf / (1.0 + @exp(-g_bf));
        const silu_bf: f32 = bf16ToF32(f32ToBf16(silu_g));
        out_bf16[i] = f32ToBf16(silu_bf * u_bf);
    }
}

// ---------- Unit tests ----------

fn writeSyntheticSafetensors(
    a: std.mem.Allocator,
    path: [:0]const u8,
    meta_json: []const u8,
    entries: []const struct { name: []const u8, dtype: []const u8, s0: usize, s1: usize, data: []const u8 },
) !void {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    try hdr.append(a, '{');
    var first = true;
    if (meta_json.len > 0) {
        try hdr.appendSlice(a, "\"__metadata__\":");
        try hdr.appendSlice(a, meta_json);
        first = false;
    }
    var off: usize = 0;
    var nb: [256]u8 = undefined;
    for (entries) |e| {
        if (!first) try hdr.append(a, ',');
        first = false;
        const o0 = off;
        const o1 = off + e.data.len;
        off = o1;
        const s = try std.fmt.bufPrint(&nb, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{
            e.name, e.dtype, e.s0, e.s1, o0, o1,
        });
        try hdr.appendSlice(a, s);
    }
    try hdr.append(a, '}');

    const fd = std.c.open(path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.OpenFailed;
    defer _ = std.c.close(fd);
    var lb: [8]u8 = undefined;
    std.mem.writeInt(u64, &lb, hdr.items.len, .little);
    try std.testing.expectEqual(@as(isize, 8), std.c.write(fd, &lb, 8));
    try std.testing.expectEqual(@as(isize, @intCast(hdr.items.len)), std.c.write(fd, hdr.items.ptr, hdr.items.len));
    for (entries) |e| {
        if (e.data.len > 0) {
            try std.testing.expectEqual(@as(isize, @intCast(e.data.len)), std.c.write(fd, e.data.ptr, e.data.len));
        }
    }
}

test "vhead permutation round-trip and HF grouped vs llama interleaved alignment" {
    const kh: usize = 16;
    const vh: usize = 32;
    for (0..vh) |h| {
        const il = hfGroupedToInterleaved(h, kh, vh);
        try std.testing.expectEqual(h, interleavedToHfGrouped(il, kh, vh));
    }
    // HF head 1 = (kh=0, g=1) -> llama interleaved index 16!
    try std.testing.expectEqual(@as(usize, 0), hfGroupedToInterleaved(0, kh, vh));
    try std.testing.expectEqual(@as(usize, 16), hfGroupedToInterleaved(1, kh, vh));
    try std.testing.expectEqual(@as(usize, 1), hfGroupedToInterleaved(2, kh, vh));
    try std.testing.expectEqual(@as(usize, 17), hfGroupedToInterleaved(3, kh, vh));
}

test "load valid synthetic adapter with all 6 module types, verify scale, layout, and FP64 reference" {
    const a = std.testing.allocator;
    const is_lin = [_]bool{ true, false }; // L0 = DeltaNet, L1 = full-attn
    const spec: ModelSpec = .{
        .n_layers = 2,
        .d_model = 16,
        .d_ff = 8,
        .attn_out_dim = 32,
        .value_width = 32,
        .key_heads = 2,
        .value_heads = 4, // v_hd = 8
        .is_linear = &is_lin,
    };
    const r: usize = 4;
    const scale_val: f32 = 5.6568542495;

    var prng = std.Random.DefaultPrng.init(20261223);
    const rng = prng.random();

    const makeF32Bytes = struct {
        fn f(alloc: std.mem.Allocator, rnd: std.Random, n: usize) ![]u8 {
            const b = try alloc.alloc(u8, n * 4);
            for (0..n) |i| {
                const v: f32 = (rnd.float(f32) * 2.0 - 1.0) * 0.1;
                std.mem.writeInt(u32, b[i * 4 ..][0..4], @bitCast(v), .little);
            }
            return b;
        }
    }.f;

    const a_sg = try makeF32Bytes(a, rng, r * 16);
    defer a.free(a_sg);
    const b_sg = try makeF32Bytes(a, rng, 8 * r);
    defer a.free(b_sg);
    const a_su = try makeF32Bytes(a, rng, r * 16);
    defer a.free(a_su);
    const b_su = try makeF32Bytes(a, rng, 8 * r);
    defer a.free(b_su);
    const a_sd = try makeF32Bytes(a, rng, r * 8);
    defer a.free(a_sd);
    const b_sd = try makeF32Bytes(a, rng, 16 * r);
    defer a.free(b_sd);
    const a_iz = try makeF32Bytes(a, rng, r * 16);
    defer a.free(a_iz);
    const b_iz = try makeF32Bytes(a, rng, 32 * r);
    defer a.free(b_iz);
    const a_lo = try makeF32Bytes(a, rng, r * 32);
    defer a.free(a_lo);
    const b_lo = try makeF32Bytes(a, rng, 16 * r);
    defer a.free(b_lo);
    const a_so = try makeF32Bytes(a, rng, r * 32);
    defer a.free(a_so);
    const b_so = try makeF32Bytes(a, rng, 16 * r);
    defer a.free(b_so);

    const path = "/tmp/tf_lora_adapter_test_ok.safetensors";
    try writeSyntheticSafetensors(a, path, "{\"effective_scale\":\"5.6568542495\"}", &.{
        .{ .name = "model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_A", .dtype = "F32", .s0 = r, .s1 = 16, .data = a_sg },
        .{ .name = "model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_B", .dtype = "F32", .s0 = 8, .s1 = r, .data = b_sg },
        .{ .name = "model.language_model.layers.0.mlp.shared_expert.up_proj.lora_A", .dtype = "F32", .s0 = r, .s1 = 16, .data = a_su },
        .{ .name = "model.language_model.layers.0.mlp.shared_expert.up_proj.lora_B", .dtype = "F32", .s0 = 8, .s1 = r, .data = b_su },
        .{ .name = "model.language_model.layers.0.mlp.shared_expert.down_proj.lora_A", .dtype = "F32", .s0 = r, .s1 = 8, .data = a_sd },
        .{ .name = "model.language_model.layers.0.mlp.shared_expert.down_proj.lora_B", .dtype = "F32", .s0 = 16, .s1 = r, .data = b_sd },
        .{ .name = "model.language_model.layers.0.linear_attn.in_proj_z.lora_A", .dtype = "F32", .s0 = r, .s1 = 16, .data = a_iz },
        .{ .name = "model.language_model.layers.0.linear_attn.in_proj_z.lora_B", .dtype = "F32", .s0 = 32, .s1 = r, .data = b_iz },
        .{ .name = "model.language_model.layers.0.linear_attn.out_proj.lora_A", .dtype = "F32", .s0 = r, .s1 = 32, .data = a_lo },
        .{ .name = "model.language_model.layers.0.linear_attn.out_proj.lora_B", .dtype = "F32", .s0 = 16, .s1 = r, .data = b_lo },
        .{ .name = "model.language_model.layers.1.self_attn.o_proj.lora_A", .dtype = "F32", .s0 = r, .s1 = 32, .data = a_so },
        .{ .name = "model.language_model.layers.1.self_attn.o_proj.lora_B", .dtype = "F32", .s0 = 16, .s1 = r, .data = b_so },
    });
    defer _ = std.c.unlink(path);

    // 1. Native HF grouped layout (no permutation)
    var ad = try loadFile(a, path, spec, .hf_grouped);
    defer ad.deinit(a);
    try std.testing.expectEqual(@as(u32, 6), ad.n_modules);
    try std.testing.expectEqual(@as(u32, 2), ad.layers_touched);
    try std.testing.expectEqual(@as(u32, 4), ad.max_rank);
    try std.testing.expect(!ad.vhead_permuted);
    try std.testing.expectApproxEqAbs(scale_val, ad.scale, 1e-6);

    // Verify in_proj_z delta matches explicit dense (scale * B @ A) @ x
    var x_bf: [16]u16 = undefined;
    for (&x_bf) |*v| v.* = f32ToBf16(rng.float(f32) * 2.0 - 1.0);
    const slot_iz = ad.layer(0).get(.lin_in_proj_z).?;
    var got_delta: [32]f64 = undefined;
    computeDeltaF64(ad.weights, slot_iz, ad.scale, &x_bf, &got_delta);

    const a_raw = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(a_iz)));
    const b_raw = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(b_iz)));
    var max_err: f64 = 0.0;
    for (0..32) |j| {
        var exp_j: f64 = 0.0;
        for (0..16) |k| {
            var wjk: f64 = 0.0;
            for (0..r) |ri| wjk += @as(f64, b_raw[j * r + ri]) * @as(f64, a_raw[ri * 16 + k]);
            exp_j += @as(f64, ad.scale) * wjk * @as(f64, bf16ToF32(x_bf[k]));
        }
        max_err = @max(max_err, @abs(got_delta[j] - exp_j));
    }
    try std.testing.expect(max_err < 1e-6);

    // 2. Interleaved layout check: head 1 (elements 8..15) in HF lands on head 2 (elements 16..23) in interleaved
    var ad_il = try loadFile(a, path, spec, .llama_interleaved);
    defer ad_il.deinit(a);
    try std.testing.expect(ad_il.vhead_permuted);
    var got_il: [32]f64 = undefined;
    computeDeltaF64(ad_il.weights, ad_il.layer(0).get(.lin_in_proj_z).?, ad_il.scale, &x_bf, &got_il);
    for (0..4) |hf_h| {
        const il_h = hfGroupedToInterleaved(hf_h, 2, 4);
        for (0..8) |d| {
            try std.testing.expect(@abs(got_il[il_h * 8 + d] - got_delta[hf_h * 8 + d]) < 1e-6);
        }
    }
}

test "refuse invalid tensor names, wrong layer types, bad shapes, unpaired tensors" {
    const a = std.testing.allocator;
    const is_lin = [_]bool{ true, false };
    const spec: ModelSpec = .{
        .n_layers = 2,
        .d_model = 16,
        .d_ff = 8,
        .attn_out_dim = 32,
        .value_width = 32,
        .key_heads = 2,
        .value_heads = 4,
        .is_linear = &is_lin,
    };
    const zeros_64: [4 * 16 * 4]u8 = @splat(0);
    const zeros_32: [8 * 4 * 4]u8 = @splat(0);
    const zeros_128: [4 * 32 * 4]u8 = @splat(0);

    // 1. Unknown / MTP tensor name refused
    const p1 = "/tmp/tf_lora_bad_name.safetensors";
    try writeSyntheticSafetensors(a, p1, "{\"effective_scale\":\"1.0\"}", &.{
        .{ .name = "mtp.layers.0.self_attn.o_proj.lora_A", .dtype = "F32", .s0 = 4, .s1 = 32, .data = &zeros_128 },
    });
    defer _ = std.c.unlink(p1);
    try std.testing.expectError(Error.BadTensorName, loadFile(a, p1, spec, .hf_grouped));

    // 2. self_attn.o_proj on DeltaNet layer 0 refused
    const p2 = "/tmp/tf_lora_bad_kind.safetensors";
    try writeSyntheticSafetensors(a, p2, "{\"effective_scale\":\"1.0\"}", &.{
        .{ .name = "model.language_model.layers.0.self_attn.o_proj.lora_A", .dtype = "F32", .s0 = 4, .s1 = 32, .data = &zeros_128 },
    });
    defer _ = std.c.unlink(p2);
    try std.testing.expectError(Error.LayerKindMismatch, loadFile(a, p2, spec, .hf_grouped));

    // 3. Shape mismatch refused
    const p3 = "/tmp/tf_lora_bad_shape.safetensors";
    try writeSyntheticSafetensors(a, p3, "{\"effective_scale\":\"1.0\"}", &.{
        .{ .name = "model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_A", .dtype = "F32", .s0 = 4, .s1 = 32, .data = &zeros_128 },
    });
    defer _ = std.c.unlink(p3);
    try std.testing.expectError(Error.BadShape, loadFile(a, p3, spec, .hf_grouped));

    // 4. Unpaired lora_A without lora_B refused
    const p4 = "/tmp/tf_lora_unpaired.safetensors";
    try writeSyntheticSafetensors(a, p4, "{\"effective_scale\":\"1.0\"}", &.{
        .{ .name = "model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_A", .dtype = "F32", .s0 = 4, .s1 = 16, .data = &zeros_64 },
    });
    defer _ = std.c.unlink(p4);
    try std.testing.expectError(Error.UnpairedTensor, loadFile(a, p4, spec, .hf_grouped));

    // 5. Missing metadata scale refused
    const p5 = "/tmp/tf_lora_no_scale.safetensors";
    try writeSyntheticSafetensors(a, p5, "", &.{
        .{ .name = "model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_A", .dtype = "F32", .s0 = 4, .s1 = 16, .data = &zeros_64 },
        .{ .name = "model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_B", .dtype = "F32", .s0 = 8, .s1 = 4, .data = &zeros_32 },
    });
    defer _ = std.c.unlink(p5);
    try std.testing.expectError(Error.BadMetadata, loadFile(a, p5, spec, .hf_grouped));
}

test "full production 40-layer 190-module 380-tensor rank-32 synthetic safetensors load and memory check" {
    const a = std.testing.allocator;
    var is_lin: [40]bool = undefined;
    for (0..40) |L| is_lin[L] = (L % 4 != 3); // full-attn on layers 3,7,...,39 (10 layers), DeltaNet on 30 layers
    const spec: ModelSpec = .{
        .n_layers = 40,
        .d_model = 2048,
        .d_ff = 512,
        .attn_out_dim = 4096,
        .value_width = 4096,
        .key_heads = 16,
        .value_heads = 32,
        .is_linear = &is_lin,
    };
    const r: usize = 32;

    // Build header for all 380 F32 tensors + stream synthetic bytes directly to file (no 90 MB duplicate JSON data).
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    try hdr.appendSlice(a, "{\"__metadata__\":{\"effective_scale\":\"5.6568542495\",\"note\":\"Unpermuted HF grouped V-head order; delta_W = effective_scale * (lora_B @ lora_A)\"}");
    var off: u64 = 0;
    var nb: [256]u8 = undefined;
    const appendEnt = struct {
        fn f(alloc: std.mem.Allocator, out: *std.ArrayList(u8), cur_off: *u64, buf: []u8, layer_i: usize, mod_name: []const u8, suf: []const u8, s0: usize, s1: usize) !void {
            const bytes: u64 = @as(u64, s0) * @as(u64, s1) * 4;
            const o0 = cur_off.*;
            const o1 = o0 + bytes;
            cur_off.* = o1;
            const s = try std.fmt.bufPrint(buf, ",\"model.language_model.layers.{d}.{s}.{s}\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{
                layer_i, mod_name, suf, s0, s1, o0, o1,
            });
            try out.appendSlice(alloc, s);
        }
    }.f;

    for (0..40) |L| {
        try appendEnt(a, &hdr, &off, &nb, L, "mlp.shared_expert.gate_proj", "lora_A", r, 2048);
        try appendEnt(a, &hdr, &off, &nb, L, "mlp.shared_expert.gate_proj", "lora_B", 512, r);
        try appendEnt(a, &hdr, &off, &nb, L, "mlp.shared_expert.up_proj", "lora_A", r, 2048);
        try appendEnt(a, &hdr, &off, &nb, L, "mlp.shared_expert.up_proj", "lora_B", 512, r);
        try appendEnt(a, &hdr, &off, &nb, L, "mlp.shared_expert.down_proj", "lora_A", r, 512);
        try appendEnt(a, &hdr, &off, &nb, L, "mlp.shared_expert.down_proj", "lora_B", 2048, r);
        if (is_lin[L]) {
            try appendEnt(a, &hdr, &off, &nb, L, "linear_attn.out_proj", "lora_A", r, 4096);
            try appendEnt(a, &hdr, &off, &nb, L, "linear_attn.out_proj", "lora_B", 2048, r);
            try appendEnt(a, &hdr, &off, &nb, L, "linear_attn.in_proj_z", "lora_A", r, 2048);
            try appendEnt(a, &hdr, &off, &nb, L, "linear_attn.in_proj_z", "lora_B", 4096, r);
        } else {
            try appendEnt(a, &hdr, &off, &nb, L, "self_attn.o_proj", "lora_A", r, 4096);
            try appendEnt(a, &hdr, &off, &nb, L, "self_attn.o_proj", "lora_B", 2048, r);
        }
    }
    try hdr.append(a, '}');
    try std.testing.expectEqual(@as(u64, 94_371_840), off); // exact 90.00 MiB

    const path = "/tmp/tf_lora_full190_test.safetensors";
    {
        const fd = std.c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        try std.testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        var lb: [8]u8 = undefined;
        std.mem.writeInt(u64, &lb, hdr.items.len, .little);
        try std.testing.expectEqual(@as(isize, 8), std.c.write(fd, &lb, 8));
        try std.testing.expectEqual(@as(isize, @intCast(hdr.items.len)), std.c.write(fd, hdr.items.ptr, hdr.items.len));
        // Sparse-extend to exact file size via pwrite of 1 byte at the end (instant, zero-filled, exact size!).
        const z1 = [_]u8{0};
        try std.testing.expectEqual(@as(isize, 1), std.c.pwrite(fd, &z1, 1, @intCast(8 + hdr.items.len + off - 1)));
    }
    defer _ = std.c.unlink(path);

    var ad = try loadFile(a, path, spec, .hf_grouped);
    defer ad.deinit(a);
    try std.testing.expectEqual(@as(u32, 190), ad.n_modules);
    try std.testing.expectEqual(@as(u32, 40), ad.layers_touched);
    try std.testing.expectEqual(@as(u32, 32), ad.max_rank);
    try std.testing.expectEqual(@as(usize, 94_371_840), ad.residentBytes());
    try std.testing.expect(!ad.vhead_permuted);
    try std.testing.expectApproxEqAbs(@as(f32, 5.6568542495), ad.scale, 1e-6);
    try std.testing.expectEqual(@as(u32, 40), ad.counts[@intFromEnum(ModuleKind.sh_gate)]);
    try std.testing.expectEqual(@as(u32, 40), ad.counts[@intFromEnum(ModuleKind.sh_up)]);
    try std.testing.expectEqual(@as(u32, 40), ad.counts[@intFromEnum(ModuleKind.sh_down)]);
    try std.testing.expectEqual(@as(u32, 10), ad.counts[@intFromEnum(ModuleKind.self_o_proj)]);
    try std.testing.expectEqual(@as(u32, 30), ad.counts[@intFromEnum(ModuleKind.lin_out_proj)]);
    try std.testing.expectEqual(@as(u32, 30), ad.counts[@intFromEnum(ModuleKind.lin_in_proj_z)]);
}
