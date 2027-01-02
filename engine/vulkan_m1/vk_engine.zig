const std = @import("std");
const builtin = @import("builtin");
const qwen4 = @import("qwen4");
const cfg = qwen4.config;
const reader_mod = qwen4.reader;
const tensor_bytes = @import("tensor_bytes.zig");
const ngram = @import("hybrid_ngram");
const ple_decode = @import("ple_decode.zig");
const ts_pack = @import("ts_pack.zig");
const ts_sidecar = @import("ts_sidecar.zig");
const router_override = @import("router_override.zig");
const ts_body = @import("ts_body.zig");
const heretic = @import("heretic_edit.zig");
const lora = @import("lora_adapter.zig");
const batch_selftest = @import("vk_batch_selftest.zig");
pub const dry = @import("dry.zig");
pub const perf_runtime = @import("perf_runtime.zig");

const c = struct {
    pub const VK_PIPE_HC_WB_NORM: u32 = 0;
    pub const VK_PIPE_Q8_GEMV: u32 = 1;
    pub const VK_PIPE_BF16_GEMV: u32 = 2;
    pub const VK_PIPE_HC_UP_MIX: u32 = 3;
    pub const VK_PIPE_GDN_FRONT: u32 = 4;
    pub const VK_PIPE_GDN_RECUR: u32 = 5;
    pub const VK_PIPE_WRITEBACK: u32 = 6;
    pub const VK_PIPE_ROUTER_ROUTE: u32 = 7;
    pub const VK_PIPE_MOE_NVFP4: u32 = 8;
    pub const VK_PIPE_SWIGLU: u32 = 9;
    pub const VK_PIPE_SHARED_GUA: u32 = 10;
    pub const VK_PIPE_MOE_COMBINE: u32 = 11;
    pub const VK_PIPE_QSA_PREP: u32 = 12;
    pub const VK_PIPE_QSA_ATTN: u32 = 13;
    pub const VK_PIPE_PLE_GATE: u32 = 14;
    pub const VK_PIPE_PLE_CONV: u32 = 15;
    pub const VK_PIPE_ROUTER_LOGITS: u32 = 16;
    pub const VK_PIPE_ROUTE_TOPK: u32 = 17;
    pub const VK_PIPE_MOE_GATE_UP_SILU: u32 = 18;
    pub const VK_PIPE_ARGMAX_P1: u32 = 19;
    pub const VK_PIPE_ARGMAX_P2: u32 = 20;
    pub const VK_PIPE_Q8_GEMV_SN: u32 = 21;
    pub const VK_PIPE_Q8_GEMV_M2: u32 = 22;
    pub const VK_PIPE_Q8_GEMV_SN_M2: u32 = 23;
    pub const VK_PIPE_GDN_FRONT_M2: u32 = 24;
    pub const VK_PIPE_GDN_RECUR_M2: u32 = 25;
    pub const VK_PIPE_PLE_CONV_M2: u32 = 26;
    pub const VK_PIPE_MTP_PRE_NORM: u32 = 27;
    pub const VK_PIPE_MTP_ADD_FE: u32 = 28;
    pub const VK_PIPE_Q4_GEMV: u32 = 29;
    pub const VK_PIPE_Q4_GEMV_SN: u32 = 30;
    pub const VK_PIPE_Q4_GEMV_M2: u32 = 31;
    pub const VK_PIPE_Q4_GEMV_SN_M2: u32 = 32;
    pub const VK_PIPE_MOE_GATE_UP_SILU_M2: u32 = 33;
    pub const VK_PIPE_MOE_NVFP4_M2: u32 = 34;
    pub const VK_PIPE_SHARED_GUA_Q4: u32 = 35;
    pub const VK_PIPE_SHARED_GUA_Q4_M2: u32 = 36;
    pub const VK_PIPE_HC_UP_MIX_Q4: u32 = 37;
    pub const VK_PIPE_HC_UP_MIX_Q4_M2: u32 = 38;
    pub const VK_PIPE_ROUTER_LOGITS_M2: u32 = 39;
    pub const VK_PIPE_HC_WB_NORM_M2: u32 = 40;
    pub const VK_PIPE_BF16_GEMV_M2: u32 = 41;
    pub const VK_PIPE_MOE_COMBINE_M2: u32 = 42;
    pub const VK_PIPE_WRITEBACK_M2: u32 = 43;
    pub const VK_PIPE_COPY_U32: u32 = 44;
    pub const VK_PIPE_MOE_GATE_UP_SILU_MB: u32 = 45;
    pub const VK_PIPE_MOE_DOWN_MB: u32 = 46;
    pub const VK_PIPE_QSA_PREP_MB: u32 = 47;
    pub const VK_PIPE_QSA_ATTN_MB: u32 = 48;
    pub const VK_PIPE_Q4_GEMV_SN_MB: u32 = 49;
    pub const VK_PIPE_BF16_GEMV_MB: u32 = 50;
    pub const VK_PIPE_HC_UP_MIX_Q4_MB: u32 = 51;
    pub const VK_PIPE_ROUTER_LOGITS_MB: u32 = 52;
    pub const VK_PIPE_ROUTE_TOPK_MB: u32 = 53;
    pub const VK_PIPE_GDN_FRONT_MB: u32 = 54;
    pub const VK_PIPE_GDN_RECUR_MB: u32 = 55;
    pub const VK_PIPE_SHARED_GUA_Q4_MB: u32 = 56;
    pub const VK_PIPE_DRY_PENALTY: u32 = 57;
    pub const VK_PIPE_TS_ROT_BF16: u32 = 58;
    pub const VK_PIPE_TS_ROT_F32: u32 = 59;
    pub const VK_PIPE_TS_GATE_UP_M2: u32 = 60;
    pub const VK_PIPE_TS_DOWN_M2: u32 = 61;
    pub const VK_PIPE_TS_GATE_UP_MB: u32 = 62;
    pub const VK_PIPE_TS_DOWN_MB: u32 = 63;
    pub const VK_PIPE_GDN_FRONT_SPEC: u32 = 64;
    pub const VK_PIPE_GDN_RECUR_SPEC: u32 = 65;
    pub const VK_PIPE_PLE_CONV_SPEC: u32 = 66;
    pub const VK_PIPE_TS_CHAIN_PLAN_M2: u32 = 67;
    pub const VK_PIPE_HERETIC_ATTN_PROJ: u32 = 68;
    pub const VK_PIPE_HERETIC_MOE_COMBINE: u32 = 69;
    pub const VK_PIPE_HERETIC_COL_SCALE: u32 = 70;
    pub const VK_PIPE_GDN_RECUR_CHUNK16: u32 = 71;
    pub const VK_PIPE_GDN_RECUR_CHUNK32: u32 = 72;
    pub const VK_PIPE_TS_SC_PROJ_M2: u32 = 73;
    pub const VK_PIPE_TS_GATE_UP_M2_SC: u32 = 74;
    pub const VK_PIPE_TS_DOWN_M2_SC: u32 = 75;
    pub const VK_PIPE_TS_SC_PROJ_MB: u32 = 76;
    pub const VK_PIPE_TS_GATE_UP_MB_SC: u32 = 77;
    pub const VK_PIPE_TS_DOWN_MB_SC: u32 = 78;
    pub const VK_PIPE_TS_QUANT_I8: u32 = 79;
    pub const VK_PIPE_TS_ROT_BF16_Q8: u32 = 80;
    pub const VK_PIPE_TS_ROT_F32_Q8: u32 = 81;
    pub const VK_PIPE_TS_ROT_F32_PAIRS_Q8: u32 = 82;
    pub const VK_PIPE_TS_GATE_UP_IDOT_V2_MB: u32 = 83;
    pub const VK_PIPE_TS_DOWN_IDOT_V2_MB: u32 = 84;
    pub const VK_PIPE_TS_GATE_UP_IDOT_V2_MB_SC: u32 = 85;
    pub const VK_PIPE_TS_DOWN_IDOT_V2_MB_SC: u32 = 86;
    pub const VK_PIPE_QSA_ATTN_CHUNK_MB: u32 = 87;
    pub const VK_PIPE_Q4_QUANT_BF16_I8: u32 = 88;
    pub const VK_PIPE_Q4_DECODE_S8: u32 = 89;
    pub const VK_PIPE_Q4_COOP_S8_GEMM: u32 = 90;
    pub const VK_PIPE_TS_ROT_F32_PAIRS: u32 = 91;
    pub const VK_PIPE_TS_ROT_F32_PAIRS_F32_Q8: u32 = 92;
    pub const VK_PIPE_TS_QUANT_I8_PAIRS: u32 = 93;
    pub const VK_PIPE_QSA_ATTN_CHUNK_MB_SG64: u32 = 94;
    pub const VK_PIPE_Q4_GEMV_SN64_MB: u32 = 95;
    pub const VK_PIPE_QSA_PACK_Q_F16: u32 = 96;
    pub const VK_PIPE_QSA_PACK_KV_F16: u32 = 97;
    pub const VK_PIPE_QSA_ATTN_COOP_F16: u32 = 98;
    pub const VK_PIPE_LORA_A: u32 = 99;
    pub const VK_PIPE_LORA_B_ADD: u32 = 100;
    pub const VK_PIPE_SHARED_GUA_Q4_LORA: u32 = 101;
    pub const VK_PIPE_SHARED_GUA_LORA: u32 = 102;
    pub const VK_PIPE_GDN_RECUR_M2_DYN: u32 = 103;
    pub const VK_PIPE_LORA_A_PAIR: u32 = 104;
    pub const VK_PIPE_SHARED_GUA_Q4_M2_LORA: u32 = 105;
    pub const VK_PIPE_Q4_GEMV_M2_LORA: u32 = 106;
    pub const VK_PIPE_HC_WB_NORM_M2_LORA: u32 = 107;
    pub const VK_PIPE_GDN_RECUR_M2_LORA: u32 = 108;
    pub const VK_PIPE_P953_GEMV: u32 = 109;
    pub const VK_PIPE_P953_GEMV_SN: u32 = 110;
    pub const VK_PIPE_P953_GEMV_M2: u32 = 111;
    pub const VK_PIPE_P953_GEMV_SN_M2: u32 = 112;
    pub const VK_PIPE_P953_GEMV_MB: u32 = 113;
    pub const VK_PIPE_HC_UP_MIX_P953: u32 = 114;
    pub const VK_PIPE_HC_UP_MIX_P953_M2: u32 = 115;
    pub const VK_PIPE_HC_UP_MIX_P953_MB: u32 = 116;
    pub const VK_PIPE_SHARED_GUA_P953: u32 = 117;
    pub const VK_PIPE_SHARED_GUA_P953_M2: u32 = 118;
    pub const VK_PIPE_SHARED_GUA_P953_MB: u32 = 119;
    pub const VK_PIPE_P2731_ROWS: u32 = 120;
    pub const VK_PIPE_HC_WB_NORM_ROT: u32 = 121;
    pub const VK_PIPE_P953_GEMV_ROT512: u32 = 122;
    pub const VK_PIPE_P953_GEMV_ROT512_M2: u32 = 123;
    pub const VK_PIPE_P953_GEMV_ROT512_MB: u32 = 124;
    pub const VK_PIPE_P953_DECODE_S8: u32 = 125;
    pub const VK_PIPE_P953_QUANT_F32_I8: u32 = 126;
    pub const VK_PIPE_SHARED_GUA_P953_LORA: u32 = 127;
    pub const VK_PIPE_TS_GATE_UP_M2_BC: u32 = 128;
    pub const VK_PIPE_TS_DOWN_M2_BC: u32 = 129;
    pub const VK_PIPE_TS_GATE_UP_MB_BC: u32 = 130;
    pub const VK_PIPE_TS_DOWN_MB_BC: u32 = 131;
    pub const VK_PIPE_TS_GATE_UP_M2_SC_BC: u32 = 132;
    pub const VK_PIPE_TS_DOWN_M2_SC_BC: u32 = 133;
    pub const VK_PIPE_TS_GATE_UP_MB_SC_BC: u32 = 134;
    pub const VK_PIPE_TS_DOWN_MB_SC_BC: u32 = 135;
    pub const VK_PIPE_HC_WB_NORM_ROT_LORA: u32 = 136;
    pub const VK_PIPE_P953_GEMV_M2_LORA: u32 = 137;
    pub const VK_PIPE_SHARED_GUA_P953_M2_LORA: u32 = 138;
    pub const VK_PIPE_P953_GEMV_V2: u32 = 139;
    pub const VK_PIPE_P953_GEMV_M2_V2: u32 = 140;
    pub const VK_PIPE_P953_GEMV_SN_M2_V2: u32 = 141;
    pub const VK_PIPE_HC_UP_MIX_P953_M2_V2: u32 = 142;
    pub const VK_PIPE_HC_UP_MIX_P953_ROT_M2: u32 = 143;
    pub const VK_PIPE_SHARED_GUA_P953_M2_V2: u32 = 144;
    pub const VK_PIPE_SHARED_GUA_P953_M2_LORA_V2: u32 = 145;
    pub const VK_PIPE_P953_GEMV_M2_LORA_V2: u32 = 146;
    pub const VK_PIPE_TS_ROT_BF16_2048: u32 = 147;
    pub const VK_PIPE_P953_GEMV_M2_4R: u32 = 148;
    pub const VK_PIPE_P953_GEMV_SN_M2_1R: u32 = 149;
    pub const VK_PIPE_P953_GEMV_ESC4: u32 = 150;
    pub const VK_PIPE_P953_GEMV_ESC4_M2: u32 = 151;
    pub const VK_PIPE_P953_GEMV_SN64_MB_R2: u32 = 152;
    pub const VK_PIPE_P953_GEMV_SN64_MB_R2_SG64: u32 = 153;
    pub const VK_PIPE_HC_UP_MIX_P953_M2_FAST: u32 = 154;
    pub const VK_PIPE_TS_ROT_SC_DN_M2: u32 = 155;
    pub const VK_PIPE_HC_WB_NORM_ROT_COMBINE: u32 = 156;
    pub const VK_PIPE_P953_GEMV_ROT512_M2_LORA: u32 = 157;
    pub const VK_PIPE_ROUTER_LOGITS_M2_DUAL: u32 = 158;
    pub const VK_PIPE_ROUTE_TOPK_M2_DUAL: u32 = 159;
    pub const VK_PIPE_P953_GEMV_SN_INJ_M2: u32 = 160;
    pub const VK_PIPE_P953_GEMV_M2_V3: u32 = 161;
    pub const VK_PIPE_P953_GEMV_SN_M2_V3: u32 = 162;
    pub const VK_PIPE_HC_UP_MIX_P953_M2_V3: u32 = 163;

    pub const TfVkSpv = batch_selftest.TfVkSpv;

    pub extern "c" fn tf_vk_l0_open(pipes: [*]const TfVkSpv, pipe_count: u32) ?*anyopaque;
    pub extern "c" fn tf_vk_l0_close(ctx: *anyopaque) void;
    pub extern "c" fn tf_vk_l0_has_idot4x8(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_has_coop_s8_body(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_has_sg64(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_has_coop_f16_attn(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_has_dyn_ssbo(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_min_ssbo_align(ctx: *anyopaque) u64;
    pub extern "c" fn tf_vk_l0_compile_pipe(ctx: *anyopaque, pipe_id: u32) c_int;
    pub extern "c" fn tf_vk_l0_compile_pipe_spec_u32(ctx: *anyopaque, pipe_id: u32, spec_u32: u32) c_int;
    pub extern "c" fn tf_vk_l0_flush_pipe_cache(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_alloc(ctx: *anyopaque, bytes: usize, out_mapped: *?*anyopaque) i32;
    pub extern "c" fn tf_vk_l0_make_set(ctx: *anyopaque, pipe_id: u32, buf_ids: [*]const i32, count: u32) i32;
    pub extern "c" fn tf_vk_l0_make_set_ranged(ctx: *anyopaque, pipe_id: u32, buf_ids: [*]const i32, offsets: [*]const u64, ranges: [*]const u64, count: u32) i32;
    pub extern "c" fn tf_vk_l0_begin(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_begin_aux(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_submit_aux(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_dispatch(ctx: *anyopaque, pipe_id: u32, set_id: i32, pc: *const anyopaque, pc_bytes: u32, gx: u32, gy: u32, gz: u32) void;
    pub extern "c" fn tf_vk_l0_dispatch_nb(ctx: *anyopaque, pipe_id: u32, set_id: i32, pc: *const anyopaque, pc_bytes: u32, gx: u32, gy: u32, gz: u32) void;
    pub extern "c" fn tf_vk_l0_dispatch_dyn(ctx: *anyopaque, pipe_id: u32, set_id: i32, dyn_offsets: [*]const u32, dyn_count: u32, pc: *const anyopaque, pc_bytes: u32, gx: u32, gy: u32, gz: u32) void;
    pub extern "c" fn tf_vk_l0_dispatch_ind(ctx: *anyopaque, pipe_id: u32, set_id: i32, pc: *const anyopaque, pc_bytes: u32, ind_buf_id: i32, ind_off: u64) void;
    pub extern "c" fn tf_vk_l0_dispatch_ind_nb(ctx: *anyopaque, pipe_id: u32, set_id: i32, pc: *const anyopaque, pc_bytes: u32, ind_buf_id: i32, ind_off: u64) void;
    pub extern "c" fn tf_vk_l0_barrier(ctx: *anyopaque) void;
    pub extern "c" fn tf_vk_l0_barrier_ind(ctx: *anyopaque) void;
    pub extern "c" fn tf_vk_l0_submit_wait(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_submit_async(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_wait(ctx: *anyopaque) c_int;
    pub extern "c" fn tf_vk_l0_ts_reset(ctx: *anyopaque, count: u32) void;
    pub extern "c" fn tf_vk_l0_ts(ctx: *anyopaque, idx: u32) void;
    pub extern "c" fn tf_vk_l0_ts_read(ctx: *anyopaque, count: u32, out_ms: [*]f64) c_int;
    pub extern "c" fn tf_vk_l0_kprof_set_names(ctx: *anyopaque, names: [*]const [*:0]const u8, count: u32) void;
    pub extern "c" fn tf_vk_l0_kprof_reset(ctx: *anyopaque) void;
    pub extern "c" fn tf_vk_l0_kprof_dump(ctx: *anyopaque, label: [*:0]const u8, steps: u64) void;
    pub extern "c" fn tf_vk_l0_get_counts(ctx: *anyopaque, dispatches: ?*u64, barriers: ?*u64, submits: ?*u64) void;
    pub extern "c" fn tf_vk_thermal_status() c_int;
    pub extern "c" fn tf_hmx_init() c_int;
    pub extern "c" fn tf_hmx_ready() c_int;
    pub extern "c" fn tf_hmx_shutdown() void;
    pub extern "c" fn tf_hmx_pack_q4_from_vk(w_q4: [*]const u8, sc_bf16: [*]const u16, bi_bf16: [*]const u16, n_out: u32, k_in: u32) ?*anyopaque;
    pub extern "c" fn tf_hmx_free_weight(ptr: ?*anyopaque) void;
    pub extern "c" fn tf_hmx_gemm_q4_bf16(a_bf16: [*]const u16, a_stride: u32, b_q4: ?*const anyopaque, c_bf16: [*]u16, c_stride: u32, c_col_off: u32, m: u32, k: u32, n: u32) c_int;
};

const spv_hc_wb_norm align(4) = @embedFile("shaders/spv/hc_wb_norm.spv").*;
const spv_q8_gemv align(4) = @embedFile("shaders/spv/q8_gemv.spv").*;
const spv_bf16_gemv align(4) = @embedFile("shaders/spv/bf16_gemv.spv").*;
const spv_hc_up_mix align(4) = @embedFile("shaders/spv/hc_up_mix.spv").*;
const spv_gdn_front align(4) = @embedFile("shaders/spv/gdn_front.spv").*;
const spv_gdn_recur align(4) = @embedFile("shaders/spv/gdn_recur.spv").*;
const spv_writeback align(4) = @embedFile("shaders/spv/writeback.spv").*;
const spv_router_route align(4) = @embedFile("shaders/spv/router_route.spv").*;
const spv_moe_nvfp4 align(4) = @embedFile("shaders/spv/moe_nvfp4_tg32.spv").*;
const spv_moe_q2 align(4) = @embedFile("shaders/spv/moe_q2_tg32.spv").*;
const spv_moe_q3 align(4) = @embedFile("shaders/spv/moe_q3_tg32.spv").*;
const spv_swiglu align(4) = @embedFile("shaders/spv/swiglu.spv").*;
const spv_shared_gua align(4) = @embedFile("shaders/spv/shared_gate_up_act.spv").*;
const spv_moe_combine align(4) = @embedFile("shaders/spv/moe_combine_shared.spv").*;
const spv_qsa_prep align(4) = @embedFile("shaders/spv/qsa_prep.spv").*;
const spv_qsa_attn align(4) = @embedFile("shaders/spv/qsa_attn.spv").*;
const spv_ple_gate align(4) = @embedFile("shaders/spv/ple_gate.spv").*;
const spv_ple_conv align(4) = @embedFile("shaders/spv/ple_conv.spv").*;
const spv_router_logits align(4) = @embedFile("shaders/spv/router_logits.spv").*;
const spv_route_topk align(4) = @embedFile("shaders/spv/route_topk.spv").*;
const spv_moe_gate_up_silu align(4) = @embedFile("shaders/spv/moe_gate_up_silu.spv").*;
const spv_moe_gate_up_silu_q2 align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q2.spv").*;
const spv_moe_gate_up_silu_q3 align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q3.spv").*;
const spv_argmax_p1 align(4) = @embedFile("shaders/spv/argmax_p1.spv").*;
const spv_argmax_p2 align(4) = @embedFile("shaders/spv/argmax_p2.spv").*;
const spv_q8_gemv_sn align(4) = @embedFile("shaders/spv/q8_gemv_sn.spv").*;
const spv_q8_gemv_m2 align(4) = @embedFile("shaders/spv/q8_gemv_m2.spv").*;
const spv_q8_gemv_sn_m2 align(4) = @embedFile("shaders/spv/q8_gemv_sn_m2.spv").*;
const spv_gdn_front_m2 align(4) = @embedFile("shaders/spv/gdn_front_m2.spv").*;
const spv_gdn_recur_m2 align(4) = @embedFile("shaders/spv/gdn_recur_m2.spv").*;
const spv_ple_conv_m2 align(4) = @embedFile("shaders/spv/ple_conv_m2.spv").*;
const spv_mtp_pre_norm align(4) = @embedFile("shaders/spv/mtp_pre_norm.spv").*;
const spv_mtp_add_fe align(4) = @embedFile("shaders/spv/mtp_add_fe.spv").*;
const spv_q4_gemv align(4) = @embedFile("shaders/spv/q4_gemv.spv").*;
const spv_q4_gemv_sn align(4) = @embedFile("shaders/spv/q4_gemv_sn.spv").*;
const spv_q4_gemv_m2 align(4) = @embedFile("shaders/spv/q4_gemv_m2.spv").*;
const spv_q4_gemv_sn_m2 align(4) = @embedFile("shaders/spv/q4_gemv_sn_m2.spv").*;
const spv_moe_gate_up_silu_m2 align(4) = @embedFile("shaders/spv/moe_gate_up_silu_m2.spv").*;
const spv_moe_gate_up_silu_q2_m2 align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q2_m2.spv").*;
const spv_moe_gate_up_silu_q3_m2 align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q3_m2.spv").*;
const spv_moe_nvfp4_m2 align(4) = @embedFile("shaders/spv/moe_nvfp4_tg32_m2.spv").*;
const spv_moe_q2_m2 align(4) = @embedFile("shaders/spv/moe_q2_tg32_m2.spv").*;
const spv_moe_q3_m2 align(4) = @embedFile("shaders/spv/moe_q3_tg32_m2.spv").*;
const spv_shared_gua_q4 align(4) = @embedFile("shaders/spv/shared_gate_up_act_q4.spv").*;
const spv_shared_gua_q4_m2 align(4) = @embedFile("shaders/spv/shared_gate_up_act_q4_m2.spv").*;
const spv_hc_up_mix_q4 align(4) = @embedFile("shaders/spv/hc_up_mix_q4.spv").*;
const spv_hc_up_mix_q4_m2 align(4) = @embedFile("shaders/spv/hc_up_mix_q4_m2.spv").*;
const spv_router_logits_m2 align(4) = @embedFile("shaders/spv/router_logits_m2.spv").*;
const spv_hc_wb_norm_m2 align(4) = @embedFile("shaders/spv/hc_wb_norm_m2.spv").*;
const spv_bf16_gemv_m2 align(4) = @embedFile("shaders/spv/bf16_gemv_m2.spv").*;
const spv_moe_combine_m2 align(4) = @embedFile("shaders/spv/moe_combine_shared_m2.spv").*;
const spv_writeback_m2 align(4) = @embedFile("shaders/spv/writeback_m2.spv").*;
const spv_copy_u32 align(4) = @embedFile("shaders/spv/copy_u32.spv").*;
const spv_moe_gate_up_silu_q2_mb align(4) = @embedFile("shaders/spv/moe_gate_up_silu_q2_mb.spv").*;
const spv_moe_q2_down_mb align(4) = @embedFile("shaders/spv/moe_q2_down_mb.spv").*;
const spv_qsa_prep_mb align(4) = @embedFile("shaders/spv/qsa_prep_mb.spv").*;
const spv_qsa_attn_mb align(4) = @embedFile("shaders/spv/qsa_attn_mb.spv").*;
const spv_q4_gemv_sn_mb align(4) = @embedFile("shaders/spv/q4_gemv_sn_mb.spv").*;
const spv_bf16_gemv_mb align(4) = @embedFile("shaders/spv/bf16_gemv_mb.spv").*;
const spv_hc_up_mix_q4_mb align(4) = @embedFile("shaders/spv/hc_up_mix_q4_mb.spv").*;
const spv_router_logits_mb align(4) = @embedFile("shaders/spv/router_logits_mb.spv").*;
const spv_route_topk_mb align(4) = @embedFile("shaders/spv/route_topk_mb.spv").*;
const spv_gdn_front_mb align(4) = @embedFile("shaders/spv/gdn_front_mb.spv").*;
const spv_gdn_recur_mb align(4) = @embedFile("shaders/spv/gdn_recur_mb.spv").*;
const spv_shared_gua_q4_mb align(4) = @embedFile("shaders/spv/shared_gate_up_act_q4_mb.spv").*;
const spv_dry_penalty align(4) = @embedFile("shaders/spv/dry_penalty.spv").*;
const spv_ts_rot_bf16 align(4) = @embedFile("shaders/spv/ts_rot_bf16.spv").*;
const spv_ts_rot_f32 align(4) = @embedFile("shaders/spv/ts_rot.spv").*;
const spv_ts_gate_up_m2 align(4) = @embedFile("shaders/spv/moe_ptq_gate_up_m2.spv").*;
const spv_ts_down_m2 align(4) = @embedFile("shaders/spv/moe_ptq_down_m2.spv").*;
const spv_ts_gate_up_mb align(4) = @embedFile("shaders/spv/moe_ptq_gate_up_mb.spv").*;
const spv_ts_down_mb align(4) = @embedFile("shaders/spv/moe_ptq_down_mb.spv").*;
const spv_gdn_front_spec align(4) = @embedFile("shaders/spv/gdn_front_spec.spv").*;
const spv_gdn_recur_spec align(4) = @embedFile("shaders/spv/gdn_recur_spec.spv").*;
const spv_ple_conv_spec align(4) = @embedFile("shaders/spv/ple_conv_spec.spv").*;
const spv_ts_chain_plan_m2 align(4) = @embedFile("shaders/spv/ts_chain_plan_m2.spv").*;
const spv_heretic_attn_proj align(4) = @embedFile("shaders/spv/heretic_attn_proj.spv").*;
const spv_heretic_moe_combine align(4) = @embedFile("shaders/spv/heretic_moe_combine.spv").*;
const spv_heretic_col_scale align(4) = @embedFile("shaders/spv/heretic_col_scale.spv").*;
const spv_gdn_recur_chunk16 align(4) = @embedFile("shaders/spv/gdn_recur_chunk16.spv").*;
const spv_gdn_recur_chunk32 align(4) = @embedFile("shaders/spv/gdn_recur_chunk32.spv").*;
const spv_ts_sc_proj_m2 align(4) = @embedFile("shaders/spv/moe_sc_proj_m2.spv").*;
const spv_ts_gate_up_m2_sc align(4) = @embedFile("shaders/spv/moe_ptq_gate_up_m2_sc.spv").*;
const spv_ts_down_m2_sc align(4) = @embedFile("shaders/spv/moe_ptq_down_m2_sc.spv").*;
const spv_ts_sc_proj_mb align(4) = @embedFile("shaders/spv/moe_sc_proj_mb.spv").*;
const spv_ts_gate_up_mb_sc align(4) = @embedFile("shaders/spv/moe_ptq_gate_up_mb_sc.spv").*;
const spv_ts_down_mb_sc align(4) = @embedFile("shaders/spv/moe_ptq_down_mb_sc.spv").*;
const spv_ts_gate_up_m2_bc align(4) = @embedFile("shaders/spv/moe_ptq_gate_up_m2_bc.spv").*;
const spv_ts_down_m2_bc align(4) = @embedFile("shaders/spv/moe_ptq_down_m2_bc.spv").*;
const spv_ts_gate_up_mb_bc align(4) = @embedFile("shaders/spv/moe_ptq_gate_up_mb_bc.spv").*;
const spv_ts_down_mb_bc align(4) = @embedFile("shaders/spv/moe_ptq_down_mb_bc.spv").*;
const spv_ts_gate_up_m2_sc_bc align(4) = @embedFile("shaders/spv/moe_ptq_gate_up_m2_sc_bc.spv").*;
const spv_ts_down_m2_sc_bc align(4) = @embedFile("shaders/spv/moe_ptq_down_m2_sc_bc.spv").*;
const spv_ts_gate_up_mb_sc_bc align(4) = @embedFile("shaders/spv/moe_ptq_gate_up_mb_sc_bc.spv").*;
const spv_ts_down_mb_sc_bc align(4) = @embedFile("shaders/spv/moe_ptq_down_mb_sc_bc.spv").*;
const spv_ts_quant_i8 align(4) = @embedFile("shaders/spv/ts_quant_i8.spv").*;
const spv_ts_rot_bf16_q8 align(4) = @embedFile("shaders/spv/ts_rot_bf16_q8.spv").*;
const spv_ts_rot_f32_q8 align(4) = @embedFile("shaders/spv/ts_rot_f32_q8.spv").*;
const spv_ts_rot_f32_pairs_q8 align(4) = @embedFile("shaders/spv/ts_rot_f32_pairs_q8.spv").*;
const spv_ts_gate_up_idot_v2_mb align(4) = @embedFile("shaders/spv/moe_ptq_gate_up_idot_v2_mb.spv").*;
const spv_ts_down_idot_v2_mb align(4) = @embedFile("shaders/spv/moe_ptq_down_idot_v2_mb.spv").*;
const spv_ts_gate_up_idot_v2_mb_sc align(4) = @embedFile("shaders/spv/moe_ptq_gate_up_idot_v2_mb_sc.spv").*;
const spv_ts_down_idot_v2_mb_sc align(4) = @embedFile("shaders/spv/moe_ptq_down_idot_v2_mb_sc.spv").*;
const spv_qsa_attn_chunk_mb align(4) = @embedFile("shaders/spv/qsa_attn_chunk_mb.spv").*;
const spv_q4_quant_bf16_i8 align(4) = @embedFile("shaders/spv/q4_quant_bf16_i8.spv").*;
const spv_q4_decode_s8 align(4) = @embedFile("shaders/spv/q4_decode_s8.spv").*;
const spv_q4_coop_s8_gemm align(4) = @embedFile("shaders/spv/q4_coop_s8_gemm.spv").*;
const spv_ts_rot_f32_pairs align(4) = @embedFile("shaders/spv/ts_rot_f32_pairs.spv").*;
const spv_ts_rot_f32_pairs_f32_q8 align(4) = @embedFile("shaders/spv/ts_rot_f32_pairs_f32_q8.spv").*;
const spv_ts_quant_i8_pairs align(4) = @embedFile("shaders/spv/ts_quant_i8_pairs.spv").*;
const spv_qsa_attn_chunk_mb_sg64 align(4) = @embedFile("shaders/spv/qsa_attn_chunk_mb_sg64.spv").*;
const spv_q4_gemv_sn64_mb align(4) = @embedFile("shaders/spv/q4_gemv_sn64_mb.spv").*;
const spv_qsa_pack_q_f16 align(4) = @embedFile("shaders/spv/qsa_pack_q_f16.spv").*;
const spv_qsa_pack_kv_f16 align(4) = @embedFile("shaders/spv/qsa_pack_kv_f16.spv").*;
const spv_qsa_attn_coop_f16 align(4) = @embedFile("shaders/spv/qsa_attn_coop_f16.spv").*;
const spv_lora_a align(4) = @embedFile("shaders/spv/lora_a.spv").*;
const spv_lora_b_add align(4) = @embedFile("shaders/spv/lora_b_add.spv").*;
const spv_shared_gua_q4_lora align(4) = @embedFile("shaders/spv/shared_gate_up_act_q4_lora.spv").*;
const spv_shared_gua_lora align(4) = @embedFile("shaders/spv/shared_gate_up_act_lora.spv").*;
const spv_lora_a_pair align(4) = @embedFile("shaders/spv/lora_a_pair.spv").*;
const spv_shared_gua_q4_m2_lora align(4) = @embedFile("shaders/spv/shared_gate_up_act_q4_m2_lora.spv").*;
const spv_q4_gemv_m2_lora align(4) = @embedFile("shaders/spv/q4_gemv_m2_lora.spv").*;
const spv_hc_wb_norm_m2_lora align(4) = @embedFile("shaders/spv/hc_wb_norm_m2_lora.spv").*;
const spv_gdn_recur_m2_lora align(4) = @embedFile("shaders/spv/gdn_recur_m2_lora.spv").*;
const spv_p953_gemv align(4) = @embedFile("shaders/spv/p953_gemv.spv").*;
const spv_p953_gemv_sn align(4) = @embedFile("shaders/spv/p953_gemv_sn.spv").*;
const spv_p953_gemv_m2 align(4) = @embedFile("shaders/spv/p953_gemv_m2.spv").*;
const spv_p953_gemv_sn_m2 align(4) = @embedFile("shaders/spv/p953_gemv_sn_m2.spv").*;
const spv_p953_gemv_mb align(4) = @embedFile("shaders/spv/p953_gemv_mb.spv").*;
const spv_hc_up_mix_p953 align(4) = @embedFile("shaders/spv/hc_up_mix_p953.spv").*;
const spv_hc_up_mix_p953_m2 align(4) = @embedFile("shaders/spv/hc_up_mix_p953_m2.spv").*;
const spv_hc_up_mix_p953_mb align(4) = @embedFile("shaders/spv/hc_up_mix_p953_mb.spv").*;
const spv_shared_gua_p953 align(4) = @embedFile("shaders/spv/shared_gate_up_act_p953.spv").*;
const spv_shared_gua_p953_m2 align(4) = @embedFile("shaders/spv/shared_gate_up_act_p953_m2.spv").*;
const spv_shared_gua_p953_mb align(4) = @embedFile("shaders/spv/shared_gate_up_act_p953_mb.spv").*;
const spv_p2731_rows align(4) = @embedFile("shaders/spv/p2731_rows.spv").*;
const spv_hc_wb_norm_rot align(4) = @embedFile("shaders/spv/hc_wb_norm_rot.spv").*;
const spv_p953_gemv_rot512 align(4) = @embedFile("shaders/spv/p953_gemv_rot512.spv").*;
const spv_p953_gemv_rot512_m2 align(4) = @embedFile("shaders/spv/p953_gemv_rot512_m2.spv").*;
const spv_p953_gemv_rot512_mb align(4) = @embedFile("shaders/spv/p953_gemv_rot512_mb.spv").*;
const spv_p953_decode_s8 align(4) = @embedFile("shaders/spv/p953_decode_s8.spv").*;
const spv_p953_quant_f32_i8 align(4) = @embedFile("shaders/spv/p953_quant_f32_i8.spv").*;
const spv_shared_gua_p953_lora align(4) = @embedFile("shaders/spv/shared_gate_up_act_p953_lora.spv").*;
const spv_hc_wb_norm_rot_lora align(4) = @embedFile("shaders/spv/hc_wb_norm_rot_lora.spv").*;
const spv_p953_gemv_m2_lora align(4) = @embedFile("shaders/spv/p953_gemv_m2_lora.spv").*;
const spv_shared_gua_p953_m2_lora align(4) = @embedFile("shaders/spv/shared_gate_up_act_p953_m2_lora.spv").*;
const spv_p953_gemv_v2 align(4) = @embedFile("shaders/spv/p953_gemv_v2.spv").*;
const spv_p953_gemv_m2_v2 align(4) = @embedFile("shaders/spv/p953_gemv_m2_v2.spv").*;
const spv_p953_gemv_sn_m2_v2 align(4) = @embedFile("shaders/spv/p953_gemv_sn_m2_v2.spv").*;
const spv_hc_up_mix_p953_m2_v2 align(4) = @embedFile("shaders/spv/hc_up_mix_p953_m2_v2.spv").*;
const spv_hc_up_mix_p953_rot_m2 align(4) = @embedFile("shaders/spv/hc_up_mix_p953_rot_m2.spv").*;
const spv_shared_gua_p953_m2_v2 align(4) = @embedFile("shaders/spv/shared_gate_up_act_p953_m2_v2.spv").*;
const spv_shared_gua_p953_m2_lora_v2 align(4) = @embedFile("shaders/spv/shared_gate_up_act_p953_m2_lora_v2.spv").*;
const spv_p953_gemv_m2_lora_v2 align(4) = @embedFile("shaders/spv/p953_gemv_m2_lora_v2.spv").*;
const spv_ts_rot_bf16_2048 align(4) = @embedFile("shaders/spv/ts_rot_bf16_2048.spv").*;
const spv_p953_gemv_m2_4r align(4) = @embedFile("shaders/spv/p953_gemv_m2_4r.spv").*;
const spv_p953_gemv_sn_m2_1r align(4) = @embedFile("shaders/spv/p953_gemv_sn_m2_1r.spv").*;
const spv_p953_gemv_esc4 align(4) = @embedFile("shaders/spv/p953_gemv_esc4.spv").*;
const spv_p953_gemv_esc4_m2 align(4) = @embedFile("shaders/spv/p953_gemv_esc4_m2.spv").*;
const spv_p953_gemv_sn64_mb_r2 align(4) = @embedFile("shaders/spv/p953_gemv_sn64_mb_r2.spv").*;
const spv_p953_gemv_sn64_mb_r2_sg64 align(4) = @embedFile("shaders/spv/p953_gemv_sn64_mb_r2_sg64.spv").*;
const spv_hc_up_mix_p953_m2_fast align(4) = @embedFile("shaders/spv/hc_up_mix_p953_m2_fast.spv").*;
const spv_moe_rot_sc_dn_m2 align(4) = @embedFile("shaders/spv/moe_rot_sc_dn_m2.spv").*;
const spv_hc_wb_norm_rot_combine align(4) = @embedFile("shaders/spv/hc_wb_norm_rot_combine.spv").*;
const spv_p953_gemv_rot512_m2_lora align(4) = @embedFile("shaders/spv/p953_gemv_rot512_m2_lora.spv").*;
const spv_router_logits_m2_dual align(4) = @embedFile("shaders/spv/router_logits_m2_dual.spv").*;
const spv_route_topk_m2_dual align(4) = @embedFile("shaders/spv/route_topk_m2_dual.spv").*;
const spv_p953_gemv_sn_inj_m2 align(4) = @embedFile("shaders/spv/p953_gemv_sn_inj_m2.spv").*;
const spv_p953_gemv_m2_v3 align(4) = @embedFile("shaders/spv/p953_gemv_m2_v3.spv").*;
const spv_p953_gemv_sn_m2_v3 align(4) = @embedFile("shaders/spv/p953_gemv_sn_m2_v3.spv").*;
const spv_hc_up_mix_p953_m2_v3 align(4) = @embedFile("shaders/spv/hc_up_mix_p953_m2_v3.spv").*;

fn spv(bytes: anytype, bindings: u32, pc_bytes: u32) c.TfVkSpv {
    return .{ .words = @ptrCast(@alignCast(bytes)), .byte_len = bytes.len, .binding_count = bindings, .pc_bytes = pc_bytes };
}

fn spvReserved() c.TfVkSpv {
    return .{ .words = null, .byte_len = 0, .binding_count = 0, .pc_bytes = 0 };
}

inline fn bf(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

inline fn roundBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @intCast((bits >> 16) | 0x40);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

inline fn cutBf16(x: f32) f32 {
    return bf(roundBf16(x));
}

inline fn tfSigmoid(x: f32) f32 {
    const e = @exp(-@abs(x));
    return (if (x < 0.0) e else @as(f32, 1.0)) / (1.0 + e);
}

inline fn tfSilu(x: f32) f32 {
    const e = @exp(-@abs(x));
    return (if (x < 0.0) x * e else x) / (1.0 + e);
}

inline fn tsBodyCheckRef(
    cat: u8,
    act_mode: u32,
    w_ptr: [*]const u8,
    mate_w_ptr: [*]const u8,
    row_b: usize,
    x_rot: []const f32,
    nrm_f32: []const f32,
    r_idx: usize,
    s_cnt: usize,
    d_hid: usize,
) f32 {
    if (cat == 2) {
        // Matches cpu_ops.hcMix and hc_up_mix{_q4,_p953}*.comp:
        // sum_s cut(cut(sigmoid(cut(dot(w[j*S+s], x)))) * normed[s*D+j]) / S
        var sum: f32 = 0.0;
        for (0..s_cnt) |s_i| {
            const w_row = r_idx * s_cnt + s_i;
            const d = ts_body.dotRowCpu(.p953, w_ptr[w_row * row_b ..][0..row_b], x_rot);
            const gate = cutBf16(tfSigmoid(cutBf16(d)));
            sum += cutBf16(gate * nrm_f32[s_i * d_hid + r_idx]);
        }
        return sum / @as(f32, @floatFromInt(s_cnt));
    } else if (cat == 7) {
        // Matches shared_gate_up_act_{q4,p953}*.comp: cut(silu(cut(g))) * cut(u)
        const g = ts_body.dotRowCpu(.p953, w_ptr[r_idx * row_b ..][0..row_b], x_rot);
        const u = ts_body.dotRowCpu(.p953, mate_w_ptr[r_idx * row_b ..][0..row_b], x_rot);
        return cutBf16(tfSilu(cutBf16(g))) * cutBf16(u);
    } else {
        // Matches cpu_ops.hcActivate and {q4,p953}_gemv*.comp:
        // act_mode == 1 -> silu(cut(cut(dot) / S))
        var d = ts_body.dotRowCpu(.p953, w_ptr[r_idx * row_b ..][0..row_b], x_rot);
        if (act_mode == 1) {
            const h = cutBf16(cutBf16(d) / @as(f32, @floatFromInt(s_cnt)));
            d = tfSilu(h);
        }
        return d;
    }
}

inline fn bf16UlpDiff(a_u16: u16, b_u16: u16) u32 {
    const a: i32 = if ((a_u16 & 0x8000) != 0) -@as(i32, a_u16 & 0x7fff) else @as(i32, a_u16 & 0x7fff);
    const b: i32 = if ((b_u16 & 0x8000) != 0) -@as(i32, b_u16 & 0x7fff) else @as(i32, b_u16 & 0x7fff);
    return @intCast(@abs(a - b));
}

const BodyCheckMetric = struct {
    eff_ulp: u32,
    raw_ulp: u32,
    diff: f64,
    rel: f64,
};

inline fn tsBodyCheckEval(got_u: u16, ref_f32: f32) BodyCheckMetric {
    const got_f32 = bf(got_u);
    if (std.math.isNan(got_f32) or std.math.isNan(ref_f32)) {
        return .{ .eff_ulp = 0xffff, .raw_ulp = 0xffff, .diff = std.math.inf(f64), .rel = std.math.inf(f64) };
    }
    const ref_u = roundBf16(ref_f32);
    const raw_ulp: u32 = bf16UlpDiff(got_u, ref_u);
    const diff: f64 = @abs(@as(f64, got_f32) - @as(f64, ref_f32));
    const rel: f64 = diff / @max(@abs(@as(f64, ref_f32)), 1e-4);
    // Catastrophic near-zero cancellation guard: an 8,192-term FP32 dot product with L1 ~ O(100)
    // has an irreducible FP32 rounding floor of ~1e-7. When the exact sum cancels down to ~1e-6
    // (e.g. L26 attn_hc_down row 9: L1=84.3, d=-8.36e-6 -> 1e7x cancellation), 1 BF16 ULP is
    // 7.45e-9 so a 1.5e-8..3e-8 rounding delta spans 2..4 raw BF16 ULPs. A 1e-6 absolute floor
    // guarantees rel <= 1e-2 at the 1e-4 denominator floor and is < 1 BF16 ULP for every |ref| >= 2e-4,
    // so it never masks errors on normal-magnitude outputs while preventing false ULP blowups near zero.
    const eff_ulp: u32 = if (diff <= 1e-6) 0 else raw_ulp;
    return .{ .eff_ulp = eff_ulp, .raw_ulp = raw_ulp, .diff = diff, .rel = rel };
}

const BodyCheckStats = struct {
    cnt: [11]u32 = @splat(0),
    worst_rel: [11]f64 = @splat(0.0),
    max_ulp: [11]u32 = @splat(0),
    raw_max_ulp: [11]u32 = @splat(0),
    raw_worst_abs: [11]f64 = @splat(0.0),
    fail_ri: [11]u32 = @splat(0),
    fail_row: [11]u32 = @splat(0),
    fail_got: [11]u16 = @splat(0),
    fail_ref: [11]f32 = @splat(0.0),

    fn record(self: *BodyCheckStats, cat: usize, ri: usize, row: usize, got_u: u16, ref_f32: f32) void {
        const m = tsBodyCheckEval(got_u, ref_f32);
        const better_rel = m.rel > self.worst_rel[cat];
        if (better_rel) self.worst_rel[cat] = m.rel;
        if (m.raw_ulp > self.raw_max_ulp[cat] or (m.raw_ulp == self.raw_max_ulp[cat] and m.diff > self.raw_worst_abs[cat])) {
            self.raw_max_ulp[cat] = m.raw_ulp;
            self.raw_worst_abs[cat] = m.diff;
        }
        if (m.eff_ulp > self.max_ulp[cat] or (m.eff_ulp == self.max_ulp[cat] and better_rel)) {
            self.max_ulp[cat] = m.eff_ulp;
            self.fail_ri[cat] = @intCast(ri);
            self.fail_row[cat] = @intCast(row);
            self.fail_got[cat] = got_u;
            self.fail_ref[cat] = ref_f32;
        }
    }

    fn printAll(self: *const BodyCheckStats, tag: []const u8, show_matrices: bool, cat_names: [11][]const u8) void {
        for (0..11) |ci| {
            if (self.cnt[ci] == 0) continue;
            const ok = (self.max_ulp[ci] <= 1 and self.worst_rel[ci] <= 1.5e-2);
            if (show_matrices) {
                std.debug.print("{s} category={s} matrices={d} worst_rel={e:.3} max_bf16_ulp={d}", .{
                    tag, cat_names[ci], self.cnt[ci], self.worst_rel[ci], self.max_ulp[ci],
                });
            } else {
                std.debug.print("{s} category={s} worst_rel={e:.3} max_bf16_ulp={d}", .{
                    tag, cat_names[ci], self.worst_rel[ci], self.max_ulp[ci],
                });
            }
            if (self.raw_max_ulp[ci] > self.max_ulp[ci]) {
                std.debug.print(" raw_ulp={d} near_zero_abs={e:.3}", .{ self.raw_max_ulp[ci], self.raw_worst_abs[ci] });
            }
            if (!ok) {
                std.debug.print(" worst_ri={d} worst_row={d} got=0x{x:0>4} ref={e:.6}", .{
                    self.fail_ri[ci], self.fail_row[ci], self.fail_got[ci], self.fail_ref[ci],
                });
            }
            std.debug.print(" {s}\n", .{if (ok) "OK" else "FAIL"});
        }
    }
};

inline fn fp8E4M3(code: u8) f32 {
    const e: u32 = (code >> 3) & 15;
    const m: u32 = code & 7;
    if (e == 15 and m == 7) return @bitCast(@as(u32, 0x7fc0_0000));
    const sign: u32 = @as(u32, code & 128) << 24;
    if (e == 0) {
        const v: f32 = @as(f32, @floatFromInt(m)) * (1.0 / 512.0);
        return @bitCast(@as(u32, @bitCast(v)) | sign);
    }
    return @bitCast(sign | ((e + 120) << 23) | (m << 20));
}

fn quantizeQ8Rows(src_bf16: []const u8, w_out: []u8, sc_out: []u16, bi_out: []u16, rows: usize, k: usize) void {
    const groups_per_row = k / 64;
    const total_groups = rows * groups_per_row;
    for (0..total_groups) |g| {
        const base = g * 64;
        var lo: f32 = std.math.inf(f32);
        var hi: f32 = -std.math.inf(f32);
        var vals: [64]f32 = undefined;
        for (0..64) |i| {
            const v = bf(std.mem.readInt(u16, src_bf16[(base + i) * 2 ..][0..2], .little));
            vals[i] = v;
            lo = @min(lo, v);
            hi = @max(hi, v);
        }
        const span = hi - lo;
        const scale = if (span > 0) span / 255.0 else 0.0;
        const sc_bf = roundBf16(scale);
        const bi_bf = roundBf16(lo);
        sc_out[g] = sc_bf;
        bi_out[g] = bi_bf;
        const sc_f = bf(sc_bf);
        const bi_f = bf(bi_bf);
        const inv = if (sc_f > 0) 1.0 / sc_f else 0.0;
        for (0..64) |i| {
            const qf = @round((vals[i] - bi_f) * inv);
            const clamped = @min(@max(qf, 0.0), 255.0);
            w_out[base + i] = @intFromFloat(clamped);
        }
    }
}

const VkBuf = struct {
    id: i32,
    ptr: [*]u8,
    len: usize,

    fn alloc(vk: *anyopaque, bytes: usize) !VkBuf {
        var mapped: ?*anyopaque = null;
        const id = c.tf_vk_l0_alloc(vk, bytes, &mapped);
        if (id < 0 or mapped == null) return error.VkAllocFailed;
        return .{ .id = id, .ptr = @ptrCast(mapped.?), .len = bytes };
    }
    pub fn asU16(b: VkBuf) []u16 {
        return std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(b.ptr[0..b.len])));
    }
    fn asF32(b: VkBuf) []f32 {
        return std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(b.ptr[0..b.len])));
    }
    fn asU32(b: VkBuf) []u32 {
        return std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(b.ptr[0..b.len])));
    }
    fn asI32(b: VkBuf) []i32 {
        return std.mem.bytesAsSlice(i32, @as([]align(4) u8, @alignCast(b.ptr[0..b.len])));
    }
};

const Q8Mat = struct {
    n: u32,
    k: u32,
    w: VkBuf,
    s: VkBuf,
    b: VkBuf,
    is_ts: bool = false,
    rot_block: u32 = 0,
    rot_sign_idx: u32 = ts_body.no_rot_sign,
    spec_w: ?VkBuf = null,
    spec_ids: ?VkBuf = null,
    spec_count: u32 = 0,
    esc4_q4: ?VkBuf = null,
    esc4_meta: ?VkBuf = null,
};

const Esc4Stats = struct {
    hist: [35]u64 = @splat(0), // indexed by level + 17 in [0..34]
    total_weights: u64 = 0,
    total_esc: u64 = 0,
    total_5b_bytes: u64 = 0,
    total_esc4_bytes: u64 = 0,
    n_matrices: u32 = 0,

    fn printSummary(self: *const Esc4Stats, repack_ms: f64) void {
        if (self.total_weights == 0) return;
        const tw: f64 = @floatFromInt(self.total_weights);
        const p_esc: f64 = @as(f64, @floatFromInt(self.total_esc)) / tw;
        var h27: f64 = 0.0;
        var nz0: u64 = 0;
        var nz1: u64 = 0;
        var nz2: u64 = 0;
        // Exact unique (t0, t1, t2) in {-1, 0, +1}^3 decomposition for 9*t0 + 5*t1 + 3*t2:
        for (0..3) |d0| {
            const t0: i32 = @as(i32, @intCast(d0)) - 1;
            for (0..3) |d1| {
                const t1: i32 = @as(i32, @intCast(d1)) - 1;
                for (0..3) |d2| {
                    const t2: i32 = @as(i32, @intCast(d2)) - 1;
                    const v: i32 = 9 * t0 + 5 * t1 + 3 * t2;
                    const cnt = self.hist[@intCast(v + 17)];
                    if (cnt == 0) continue;
                    const pr = @as(f64, @floatFromInt(cnt)) / tw;
                    h27 -= pr * @log2(pr);
                    if (t0 != 0) nz0 += cnt;
                    if (t1 != 0) nz1 += cnt;
                    if (t2 != 0) nz2 += cnt;
                }
            }
        }
        const bpw_5b = @as(f64, @floatFromInt(self.total_5b_bytes)) * 8.0 / tw;
        const bpw_esc4 = @as(f64, @floatFromInt(self.total_esc4_bytes)) * 8.0 / tw;
        const mb_5b = @as(f64, @floatFromInt(self.total_5b_bytes)) / (1024.0 * 1024.0);
        const mb_esc4 = @as(f64, @floatFromInt(self.total_esc4_bytes)) / (1024.0 * 1024.0);
        std.debug.print(
            "VK_P953_ESC4 mats={d} weights={d} p_esc={d:.4} H27={d:.4} p0={d:.3} p1={d:.3} p2={d:.3} bpw_5b={d:.4} bpw_esc4={d:.4} mb_5b={d:.1} mb_esc4={d:.1} repack_ms={d:.1}\n",
            .{
                self.n_matrices,
                self.total_weights,
                p_esc,
                h27,
                @as(f64, @floatFromInt(nz0)) / tw,
                @as(f64, @floatFromInt(nz1)) / tw,
                @as(f64, @floatFromInt(nz2)) / tw,
                bpw_5b,
                bpw_esc4,
                mb_5b,
                mb_esc4,
                repack_ms,
            },
        );
    }
};

inline fn decode5bVal(q: u32) i32 {
    const s: i32 = if ((q & 16) != 0) @as(i32, @intCast(q & 31)) - 32 else @as(i32, @intCast(q & 31));
    return if (s == 15) 17 else if (s == -15) -17 else s;
}

inline fn esc4Code(v: i32) u32 {
    const neg: u32 = if (v < 0) 8 else 0;
    const av: u32 = @intCast(if (v < 0) -v else v);
    const idx: u32 = switch (av) {
        8 => 0,
        9 => 1,
        11 => 2,
        12 => 3,
        14 => 4,
        17 => 5,
        else => 0,
    };
    return neg | idx;
}

/// Bit-exact load-time repack of a 5-bit P953 matrix into BITCOS-style 4-bit + sparse 4-bit escape
/// (`p953_gemv_esc4` / `p953_gemv_esc4_m2`). Keeps `mat.w` intact for prefill/coop/TS_CHECK.
fn repackP953ToEsc4(a: std.mem.Allocator, vk: *anyopaque, mat: *Q8Mat, stats: *Esc4Stats) !void {
    if (!mat.is_ts or mat.k % 256 != 0) return;
    const n: usize = mat.n;
    const k: usize = mat.k;
    const chunks: usize = k / 32;
    const row_b: usize = ts_body.Gear.p953.rowBytes(mat.k);
    const wb_off: usize = k / 2;
    const sc_off: usize = wb_off + k / 8;
    const sc_stride: usize = (k + 511) / 512;
    const n_groups: usize = k / 256;

    const q4_bytes: usize = n * (k / 2);
    const b_q4 = try VkBuf.alloc(vk, q4_bytes);
    const q4_u32 = b_q4.asU32();
    const row_offs = try a.alloc(u32, n);
    defer a.free(row_offs);
    var esc_words: std.ArrayList(u32) = .empty;
    defer esc_words.deinit(a);

    var total_esc: u32 = 0;
    var cur_esc_w: u32 = 0;
    const src = mat.w.ptr;

    for (0..n) |r| {
        row_offs[r] = total_esc;
        const rbase = r * row_b;
        const qbase = r * (k / 8);
        for (0..chunks) |ci| {
            const wa_at = rbase + ci * 16;
            const w0 = std.mem.readInt(u32, src[wa_at + 0 ..][0..4], .little);
            const w1 = std.mem.readInt(u32, src[wa_at + 4 ..][0..4], .little);
            const w2 = std.mem.readInt(u32, src[wa_at + 8 ..][0..4], .little);
            const w3 = std.mem.readInt(u32, src[wa_at + 12 ..][0..4], .little);
            const w4 = std.mem.readInt(u32, src[rbase + wb_off + ci * 4 ..][0..4], .little);
            const hi10: u32 = (w0 >> 30) | ((w1 >> 28) & 12) | ((w2 >> 26) & 48) | ((w3 >> 24) & 192) | ((w4 >> 22) & 768);
            var vals: [32]i32 = undefined;
            const ws = [5]u32{ w0, w1, w2, w3, w4 };
            for (0..5) |j| {
                const wj = ws[j];
                for (0..6) |p| {
                    vals[j * 6 + p] = decode5bVal((wj >> @as(u5, @intCast(p * 5))) & 31);
                }
            }
            vals[30] = decode5bVal(hi10 & 31);
            vals[31] = decode5bVal((hi10 >> 5) & 31);

            for (0..4) |jw| {
                var qw: u32 = 0;
                for (0..8) |p| {
                    const v = vals[jw * 8 + p];
                    stats.hist[@intCast(v + 17)] += 1;
                    const nib: u32 = if (v >= -7 and v <= 7)
                        @as(u32, @bitCast(v)) & 0xF
                    else blk_e: {
                        const ec = esc4Code(v);
                        const sh: u5 = @intCast((total_esc & 7) << 2);
                        cur_esc_w |= ec << sh;
                        total_esc += 1;
                        if ((total_esc & 7) == 0) {
                            try esc_words.append(a, cur_esc_w);
                            cur_esc_w = 0;
                        }
                        break :blk_e 0x8;
                    };
                    qw |= nib << @as(u5, @intCast(p * 4));
                }
                q4_u32[qbase + ci * 4 + jw] = qw;
            }
        }
    }
    if ((total_esc & 7) != 0) try esc_words.append(a, cur_esc_w);

    const sc_base: usize = 2;
    const row_off_base: usize = sc_base + n * sc_stride;
    const esc_base: usize = row_off_base + n;
    const meta_words: usize = esc_base + esc_words.items.len + 2;
    const b_meta = try VkBuf.alloc(vk, meta_words * 4);
    const meta_u32 = b_meta.asU32();
    meta_u32[0] = @intCast(row_off_base);
    meta_u32[1] = @intCast(esc_base);
    for (0..n) |r| {
        const rbase = r * row_b;
        for (0..sc_stride) |si| {
            const g0 = si * 2;
            const lo: u32 = std.mem.readInt(u16, src[rbase + sc_off + g0 * 2 ..][0..2], .little);
            const hi: u32 = if (g0 + 1 < n_groups) std.mem.readInt(u16, src[rbase + sc_off + (g0 + 1) * 2 ..][0..2], .little) else 0;
            meta_u32[sc_base + r * sc_stride + si] = lo | (hi << 16);
        }
    }
    @memcpy(meta_u32[row_off_base..][0..n], row_offs);
    if (esc_words.items.len > 0) @memcpy(meta_u32[esc_base..][0..esc_words.items.len], esc_words.items);
    meta_u32[esc_base + esc_words.items.len] = 0;
    meta_u32[esc_base + esc_words.items.len + 1] = 0;

    mat.esc4_q4 = b_q4;
    mat.esc4_meta = b_meta;
    stats.total_weights += @as(u64, n) * @as(u64, k);
    stats.total_esc += total_esc;
    stats.total_5b_bytes += @as(u64, n) * @as(u64, row_b);
    stats.total_esc4_bytes += @as(u64, q4_bytes) + @as(u64, meta_words) * 4;
    stats.n_matrices += 1;
}

const empty_vk_buf: VkBuf = .{ .id = -1, .ptr = undefined, .len = 0 };

fn loadTernaryMat(vk: *anyopaque, bp: *const ts_body.BodyPack, e: *const ts_body.MatrixEntry, n: u32, k: u32) !Q8Mat {
    if (e.gear != .p953 or e.rows != n or e.cols != k) return error.TernaryBodyShapeMismatch;
    const wb = try VkBuf.alloc(vk, @intCast(e.data_bytes));
    try bp.readRange(e.data_off, wb.ptr[0..@intCast(e.data_bytes)]);
    var sw: ?VkBuf = null;
    var sids: ?VkBuf = null;
    if (e.special_count > 0) {
        if (e.special_gear != .p2731) return error.TernaryBodyBadGear;
        const b_sw = try VkBuf.alloc(vk, @intCast(e.special_data_bytes));
        try bp.readRange(e.special_data_off, b_sw.ptr[0..@intCast(e.special_data_bytes)]);
        const b_si = try VkBuf.alloc(vk, @as(usize, e.special_count) * 4);
        try bp.readRange(e.special_ids_off, b_si.ptr[0 .. @as(usize, e.special_count) * 4]);
        sw = b_sw;
        sids = b_si;
    }
    return .{
        .n = n,
        .k = k,
        .w = wb,
        .s = empty_vk_buf,
        .b = empty_vk_buf,
        .is_ts = true,
        .rot_block = e.rot_block,
        .rot_sign_idx = e.rot_sign_idx,
        .spec_w = sw,
        .spec_ids = sids,
        .spec_count = e.special_count,
    };
}

fn loadTernaryHcUp(vk: *anyopaque, bp: *const ts_body.BodyPack, e: *const ts_body.MatrixEntry, s_cnt: u32, d_hid: u32, k: u32, scratch: []u8) !Q8Mat {
    const n: u32 = s_cnt * d_hid;
    if (e.gear != .p953 or e.rows != n or e.cols != k or e.special_count != 0) return error.TernaryBodyShapeMismatch;
    const wb = try VkBuf.alloc(vk, @intCast(e.data_bytes));
    const row_b: usize = ts_body.Gear.p953.rowBytes(k);
    const max_rows = @max(@as(usize, 1), scratch.len / row_b);
    var row: usize = 0;
    while (row < n) {
        const take = @min(max_rows, n - row);
        const chunk_b = take * row_b;
        try bp.readRange(e.data_off + @as(u64, row) * row_b, scratch[0..chunk_b]);
        for (0..take) |ri| {
            const src_row = row + ri;
            const s_idx = src_row / d_hid;
            const j_idx = src_row % d_hid;
            const dst_row = j_idx * s_cnt + s_idx;
            @memcpy(wb.ptr[dst_row * row_b ..][0..row_b], scratch[ri * row_b ..][0..row_b]);
        }
        row += take;
    }
    return .{
        .n = n,
        .k = k,
        .w = wb,
        .s = empty_vk_buf,
        .b = empty_vk_buf,
        .is_ts = true,
        .rot_block = e.rot_block,
        .rot_sign_idx = e.rot_sign_idx,
    };
}

fn loadTernaryConcat(vk: *anyopaque, bp: *const ts_body.BodyPack, names: []const []const u8, ns: []const u32, k: u32) !?Q8Mat {
    var total_n: u32 = 0;
    var entries: [4]*const ts_body.MatrixEntry = undefined;
    if (names.len > entries.len) return null;
    for (names, ns, 0..) |name, n, i| {
        const e = bp.find(name) orelse return null;
        if (e.gear != .p953 or e.rows != n or e.cols != k or e.special_count != 0) return error.TernaryBodyShapeMismatch;
        if (i > 0 and (e.rot_block != entries[0].rot_block or e.rot_sign_idx != entries[0].rot_sign_idx)) return null;
        entries[i] = e;
        total_n += n;
    }
    const row_b: usize = ts_body.Gear.p953.rowBytes(k);
    const total_bytes: usize = @as(usize, total_n) * row_b;
    const wb = try VkBuf.alloc(vk, total_bytes);
    var dst_off: usize = 0;
    for (0..names.len) |i| {
        const len_b: usize = @intCast(entries[i].data_bytes);
        try bp.readRange(entries[i].data_off, wb.ptr[dst_off..][0..len_b]);
        dst_off += len_b;
    }
    return .{
        .n = total_n,
        .k = k,
        .w = wb,
        .s = empty_vk_buf,
        .b = empty_vk_buf,
        .is_ts = true,
        .rot_block = entries[0].rot_block,
        .rot_sign_idx = entries[0].rot_sign_idx,
    };
}

fn loadQ8Chunked(vk: *anyopaque, r: *reader_mod.Reader, name: []const u8, n: u32, k: u32, scratch: []u8) !Q8Mat {
    const elems: usize = @as(usize, n) * @as(usize, k);
    const groups = elems / 64;
    const wb = try VkBuf.alloc(vk, elems);
    const sb = try VkBuf.alloc(vk, groups * 2);
    const bb = try VkBuf.alloc(vk, groups * 2);
    const row_bytes: usize = @as(usize, k) * 2;
    const max_rows = @max(@as(usize, 1), scratch.len / row_bytes);
    const gpr = k / 64;
    var row: usize = 0;
    while (row < n) {
        const take = @min(max_rows, n - row);
        const bytes = take * row_bytes;
        const raw = try tensor_bytes.slice(r, name, row * row_bytes, bytes, scratch[0..bytes]);
        quantizeQ8Rows(raw, wb.ptr[row * k ..][0 .. take * k], sb.asU16()[row * gpr ..][0 .. take * gpr], bb.asU16()[row * gpr ..][0 .. take * gpr], take, k);
        row += take;
    }
    return .{ .n = n, .k = k, .w = wb, .s = sb, .b = bb };
}

fn loadBf16(vk: *anyopaque, r: *reader_mod.Reader, name: []const u8, elems: usize, scratch: []u8) !VkBuf {
    const bytes = elems * 2;
    const b = try VkBuf.alloc(vk, bytes);
    const raw = try tensor_bytes.slice(r, name, 0, bytes, scratch[0..bytes]);
    @memcpy(b.ptr[0..bytes], raw);
    return b;
}

fn loadQ4Chunked(vk: *anyopaque, r: *reader_mod.Reader, name: []const u8, n: u32, k: u32, scratch: []u8) !Q8Mat {
    const elems: usize = @as(usize, n) * @as(usize, k);
    const groups = elems / 64;
    const wb = try VkBuf.alloc(vk, elems / 2);
    const sb = try VkBuf.alloc(vk, groups * 2);
    const bb = try VkBuf.alloc(vk, groups * 2);
    const row_bytes: usize = @as(usize, k) * 2;
    const max_rows = @max(@as(usize, 1), scratch.len / row_bytes);
    const gpr = k / 64;
    var row: usize = 0;
    while (row < n) {
        const take = @min(max_rows, n - row);
        const bytes = take * row_bytes;
        const raw = try tensor_bytes.slice(r, name, row * row_bytes, bytes, scratch[0..bytes]);
        const ng = take * gpr;
        const w_out = wb.ptr[row * (k / 2) ..][0 .. take * (k / 2)];
        const sc_out = sb.asU16()[row * gpr ..][0..ng];
        const bi_out = bb.asU16()[row * gpr ..][0..ng];
        for (0..ng) |g| {
            const base = g * 64;
            var lo: f32 = std.math.inf(f32);
            var hi: f32 = -std.math.inf(f32);
            var vals: [64]f32 = undefined;
            for (0..64) |i| {
                const v = bf(std.mem.readInt(u16, raw[(base + i) * 2 ..][0..2], .little));
                vals[i] = v;
                lo = @min(lo, v);
                hi = @max(hi, v);
            }
            const span = hi - lo;
            const scale = if (span > 0) span / 15.0 else 0.0;
            const sc_bf = roundBf16(scale);
            const bi_bf = roundBf16(lo);
            sc_out[g] = sc_bf;
            bi_out[g] = bi_bf;
            const sc_f = bf(sc_bf);
            const bi_f = bf(bi_bf);
            const inv = if (sc_f > 0) 1.0 / sc_f else 0.0;
            const wbase = base / 2;
            var i: usize = 0;
            while (i < 64) : (i += 2) {
                const q0: u8 = @intFromFloat(@min(@max(@round((vals[i] - bi_f) * inv), 0.0), 15.0));
                const q1: u8 = @intFromFloat(@min(@max(@round((vals[i + 1] - bi_f) * inv), 0.0), 15.0));
                w_out[wbase + (i / 2)] = q0 | (q1 << 4);
            }
        }
        row += take;
    }
    return .{ .n = n, .k = k, .w = wb, .s = sb, .b = bb };
}

fn loadDenseChunked(vk: *anyopaque, r: *reader_mod.Reader, name: []const u8, n: u32, k: u32, scratch: []u8, use_q4: bool) !Q8Mat {
    if (use_q4) return loadQ4Chunked(vk, r, name, n, k, scratch);
    return loadQ8Chunked(vk, r, name, n, k, scratch);
}

fn loadDenseChunkedOpt(vk: *anyopaque, r: *reader_mod.Reader, tb: ?*const ts_body.BodyPack, name: []const u8, n: u32, k: u32, scratch: []u8, use_q4: bool) !Q8Mat {
    if (tb) |bp| {
        if (bp.find(name)) |e| return loadTernaryMat(vk, bp, e, n, k);
    }
    return loadDenseChunked(vk, r, name, n, k, scratch, use_q4);
}

fn loadDenseHcUpOpt(vk: *anyopaque, r: *reader_mod.Reader, tb: ?*const ts_body.BodyPack, name: []const u8, s_cnt: u32, d_hid: u32, k: u32, scratch: []u8, use_q4: bool) !Q8Mat {
    if (tb) |bp| {
        if (bp.find(name)) |e| return loadTernaryHcUp(vk, bp, e, s_cnt, d_hid, k, scratch);
    }
    return loadDenseHcUp(vk, r, name, s_cnt, d_hid, k, scratch, use_q4);
}

fn makeDenseSet(vk: *anyopaque, pipe_q: u32, pipe_ts: u32, raw_x_id: i32, rot_x_id: i32, mat: Q8Mat, y_id: i32) i32 {
    if (mat.is_ts) {
        if (mat.esc4_q4 != null and mat.esc4_meta != null) {
            return c.tf_vk_l0_make_set(vk, pipe_ts, &[_]i32{ rot_x_id, mat.esc4_q4.?.id, mat.esc4_meta.?.id, y_id }, 4);
        }
        return c.tf_vk_l0_make_set(vk, pipe_ts, &[_]i32{ rot_x_id, mat.w.id, mat.w.id, y_id }, 4);
    }
    return c.tf_vk_l0_make_set(vk, pipe_q, &[_]i32{ raw_x_id, mat.w.id, mat.s.id, mat.b.id, y_id }, 5);
}

fn makeHcUpSet(vk: *anyopaque, pipe_q: u32, pipe_ts: u32, raw_low_id: i32, rot_low_id: i32, sign_256_id: i32, mat: Q8Mat, normed_id: i32, mixed_id: i32) i32 {
    if (mat.is_ts) {
        if (pipe_ts == c.VK_PIPE_HC_UP_MIX_P953_M2 or pipe_ts == c.VK_PIPE_HC_UP_MIX_P953_MB) {
            return c.tf_vk_l0_make_set(vk, pipe_ts, &[_]i32{ rot_low_id, mat.w.id, mat.w.id, normed_id, mixed_id }, 5);
        }
        return c.tf_vk_l0_make_set(vk, pipe_ts, &[_]i32{ raw_low_id, mat.w.id, mat.w.id, normed_id, sign_256_id, mixed_id }, 6);
    }
    return c.tf_vk_l0_make_set(vk, pipe_q, &[_]i32{ raw_low_id, mat.w.id, mat.s.id, mat.b.id, normed_id, mixed_id }, 6);
}

fn makeShGuaSet(vk: *anyopaque, pipe_q: u32, pipe_ts: u32, raw_x_id: i32, rot_x_id: i32, sg: Q8Mat, su: Q8Mat, y_id: i32) i32 {
    if (sg.is_ts and su.is_ts) {
        return c.tf_vk_l0_make_set(vk, pipe_ts, &[_]i32{ rot_x_id, sg.w.id, sg.w.id, su.w.id, su.w.id, y_id }, 6);
    }
    return c.tf_vk_l0_make_set(vk, pipe_q, &[_]i32{ raw_x_id, sg.w.id, sg.s.id, sg.b.id, su.w.id, su.s.id, su.b.id, y_id }, 8);
}

fn makeShDownSet(vk: *anyopaque, pipe_q: u32, pipe_ts: u32, raw_x_id: i32, sign_512_id: i32, mat: Q8Mat, y_id: i32) i32 {
    if (mat.is_ts) {
        return c.tf_vk_l0_make_set(vk, pipe_ts, &[_]i32{ raw_x_id, mat.w.id, mat.w.id, sign_512_id, y_id }, 5);
    }
    return c.tf_vk_l0_make_set(vk, pipe_q, &[_]i32{ raw_x_id, mat.w.id, mat.s.id, mat.b.id, y_id }, 5);
}

fn makeHcWbNormSet(vk: *anyopaque, want_mtp: bool, is_rot: bool, h_id: i32, br_id: i32, inj_id: i32, nw_id: i32, out_id: i32, sign_2048_id: i32, rot_out_id: i32) i32 {
    if (is_rot) {
        return c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_WB_NORM_ROT, &[_]i32{ h_id, br_id, inj_id, nw_id, out_id, sign_2048_id, rot_out_id }, 7);
    }
    return c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_HC_WB_NORM_M2 else c.VK_PIPE_HC_WB_NORM, &[_]i32{ h_id, br_id, inj_id, nw_id, out_id }, 5);
}

/// Load hc_up [S*D, K] in stream-interleaved Q4 row order [j*S + s] so all 4 streams for hidden dim j
/// are contiguous in memory (eliminates 4x 256 KB-strided DRAM page thrashing in hc_up_mix_q4_*).
fn loadDenseHcUp(vk: *anyopaque, r: *reader_mod.Reader, name: []const u8, s_cnt: u32, d_hid: u32, k: u32, scratch: []u8, use_q4: bool) !Q8Mat {
    const n: u32 = s_cnt * d_hid;
    if (!use_q4) return loadQ8Chunked(vk, r, name, n, k, scratch);
    const elems: usize = @as(usize, n) * @as(usize, k);
    const groups = elems / 64;
    const wb = try VkBuf.alloc(vk, elems / 2);
    const sb = try VkBuf.alloc(vk, groups * 2);
    const bb = try VkBuf.alloc(vk, groups * 2);
    const row_bytes: usize = @as(usize, k) * 2;
    const max_rows = @max(@as(usize, 1), scratch.len / row_bytes);
    const gpr: usize = k / 64;
    const row_q4: usize = k / 2;
    const sc_all = sb.asU16();
    const bi_all = bb.asU16();
    var row: usize = 0;
    while (row < n) {
        const take = @min(max_rows, n - row);
        const bytes = take * row_bytes;
        const raw = try tensor_bytes.slice(r, name, row * row_bytes, bytes, scratch[0..bytes]);
        for (0..take) |ri| {
            const src_row = row + ri;
            const s_idx = src_row / d_hid;
            const j_idx = src_row % d_hid;
            const dst_row = j_idx * s_cnt + s_idx;
            const w_out = wb.ptr[dst_row * row_q4 ..][0..row_q4];
            const sc_out = sc_all[dst_row * gpr ..][0..gpr];
            const bi_out = bi_all[dst_row * gpr ..][0..gpr];
            const raw_row = raw[ri * row_bytes ..][0..row_bytes];
            for (0..gpr) |g| {
                const base = g * 64;
                var lo: f32 = std.math.inf(f32);
                var hi: f32 = -std.math.inf(f32);
                var vals: [64]f32 = undefined;
                for (0..64) |i| {
                    const v = bf(std.mem.readInt(u16, raw_row[(base + i) * 2 ..][0..2], .little));
                    vals[i] = v;
                    lo = @min(lo, v);
                    hi = @max(hi, v);
                }
                const span = hi - lo;
                const scale = if (span > 0) span / 15.0 else 0.0;
                const sc_bf = roundBf16(scale);
                const bi_bf = roundBf16(lo);
                sc_out[g] = sc_bf;
                bi_out[g] = bi_bf;
                const sc_f = bf(sc_bf);
                const bi_f = bf(bi_bf);
                const inv = if (sc_f > 0) 1.0 / sc_f else 0.0;
                const wbase = base / 2;
                var i: usize = 0;
                while (i < 64) : (i += 2) {
                    const q0: u8 = @intFromFloat(@min(@max(@round((vals[i] - bi_f) * inv), 0.0), 15.0));
                    const q1: u8 = @intFromFloat(@min(@max(@round((vals[i + 1] - bi_f) * inv), 0.0), 15.0));
                    w_out[wbase + (i / 2)] = q0 | (q1 << 4);
                }
            }
        }
        row += take;
    }
    return .{ .n = n, .k = k, .w = wb, .s = sb, .b = bb };
}

fn loadDenseConcat(vk: *anyopaque, r: *reader_mod.Reader, names: []const []const u8, ns: []const u32, k: u32, scratch: []u8, use_q4: bool) !Q8Mat {
    var total_n: u32 = 0;
    for (ns) |ni| total_n += ni;
    const elems: usize = @as(usize, total_n) * @as(usize, k);
    const groups = elems / 64;
    const wb = try VkBuf.alloc(vk, if (use_q4) elems / 2 else elems);
    const sb = try VkBuf.alloc(vk, groups * 2);
    const bb = try VkBuf.alloc(vk, groups * 2);
    const row_bytes: usize = @as(usize, k) * 2;
    const max_rows = @max(@as(usize, 1), scratch.len / row_bytes);
    const gpr = k / 64;
    var row_base: usize = 0;
    for (names, ns) |name, n| {
        var row: usize = 0;
        while (row < n) {
            const take = @min(max_rows, n - row);
            const bytes = take * row_bytes;
            const raw = try tensor_bytes.slice(r, name, row * row_bytes, bytes, scratch[0..bytes]);
            const dst_row = row_base + row;
            const ng = take * gpr;
            const sc_out = sb.asU16()[dst_row * gpr ..][0..ng];
            const bi_out = bb.asU16()[dst_row * gpr ..][0..ng];
            if (use_q4) {
                const w_out = wb.ptr[dst_row * (k / 2) ..][0 .. take * (k / 2)];
                for (0..ng) |g| {
                    const base = g * 64;
                    var lo: f32 = std.math.inf(f32);
                    var hi: f32 = -std.math.inf(f32);
                    var vals: [64]f32 = undefined;
                    for (0..64) |i| {
                        const v = bf(std.mem.readInt(u16, raw[(base + i) * 2 ..][0..2], .little));
                        vals[i] = v;
                        lo = @min(lo, v);
                        hi = @max(hi, v);
                    }
                    const span = hi - lo;
                    const scale = if (span > 0) span / 15.0 else 0.0;
                    const sc_bf = roundBf16(scale);
                    const bi_bf = roundBf16(lo);
                    sc_out[g] = sc_bf;
                    bi_out[g] = bi_bf;
                    const sc_f = bf(sc_bf);
                    const bi_f = bf(bi_bf);
                    const inv = if (sc_f > 0) 1.0 / sc_f else 0.0;
                    const wbase = base / 2;
                    var i: usize = 0;
                    while (i < 64) : (i += 2) {
                        const q0: u8 = @intFromFloat(@min(@max(@round((vals[i] - bi_f) * inv), 0.0), 15.0));
                        const q1: u8 = @intFromFloat(@min(@max(@round((vals[i + 1] - bi_f) * inv), 0.0), 15.0));
                        w_out[wbase + (i / 2)] = q0 | (q1 << 4);
                    }
                }
            } else {
                quantizeQ8Rows(raw, wb.ptr[dst_row * k ..][0 .. take * k], sc_out, bi_out, take, k);
            }
            row += take;
        }
        row_base += n;
    }
    return .{ .n = total_n, .k = k, .w = wb, .s = sb, .b = bb };
}

fn loadF32Vec(vk: *anyopaque, r: *reader_mod.Reader, name: []const u8, elems: usize, add_one: bool, scratch: []u8) !VkBuf {
    const entry = r.header.get(name) orelse return error.MissingTensor;
    const b = try VkBuf.alloc(vk, elems * 4);
    const dst = b.asF32();
    if (entry.dtype == .f32) {
        const raw = try tensor_bytes.slice(r, name, 0, elems * 4, scratch[0 .. elems * 4]);
        for (0..elems) |i| {
            const v: f32 = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
            dst[i] = if (add_one) v + 1.0 else v;
        }
    } else if (entry.dtype == .bf16) {
        const raw = try tensor_bytes.slice(r, name, 0, elems * 2, scratch[0 .. elems * 2]);
        for (0..elems) |i| {
            const v = bf(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
            dst[i] = if (add_one) v + 1.0 else v;
        }
    } else return error.UnsupportedDtype;
    return b;
}

fn lookupPleRow(r: *reader_mod.Reader, stem: []const u8, row_in: usize, out: []u16, info: ple_decode.PleInfo) !void {
    return ple_decode.lookupPleRow(r, stem, row_in, out, info);
}

const ProjLoc = struct {
    file_idx: u16 = 0xffff,
    w_off: u64 = 0,
    s_off: u64 = 0,
    g_off: u64 = 0,
    gs_val: f32 = 0.0,
    has_gs: bool = false,
};

const TsEnt = struct {
    off: u64,
    gu: u32,
    dn: u32,
    two: bool,
    bitcos: bool = false,
    absent: bool = false,
    gu_rank: u8 = 0,
    dn_rank: u8 = 0,
    sc_off: u32 = 0,
    sc_bytes: u32 = 0,

    inline fn hasSidecar(e: TsEnt) bool {
        return e.gu_rank != 0 or e.dn_rank != 0;
    }

    inline fn recBytes(e: TsEnt) usize {
        if (e.absent) return 0;
        if (e.hasSidecar()) return @as(usize, e.sc_off) + @as(usize, e.sc_bytes);
        return @as(usize, e.gu) + @as(usize, e.dn);
    }
};

/// Router keep mask for one layer: bit e of word e/32 set when expert e may be routed to. All ones unless the pack
/// drops experts (absent entries), in which case the router's top-k never picks a dropped expert.
pub const KeepMask = [8]u32;
pub const keep_all: KeepMask = @splat(0xFFFF_FFFF);

/// The experts_ts.bin pack named by TF_VK_TS_PACK, read and checked: index entries and the slot stride it needs.
const TsPackInfo = struct {
    fd: std.c.fd_t,
    dir_fd: std.c.fd_t,
    ents: []TsEnt,
    stride: u32,
    stride_one: u32 = 0,
    stride_two: u32 = 0,
    part_max: usize,
    rot_in: u32,
    rot_mid: u32,
    signs_in: []i8,
    signs_mid: []i8,
    source_sig: [32]u8,
    /// No two-plane record: the whole expert cache can go to the one-plane pool.
    all_one_plane: bool = false,
    /// Present experts with a one-plane / two-plane slot: they decide how the cache is split between the two.
    n_one: u32 = 0,
    n_two: u32 = 0,
    /// Per-layer router keep masks (41 layers incl. MTP); null when every expert is present.
    keep: ?[]KeepMask = null,
    kept_entries: usize = 0,
    /// Packed per-expert sidecars inside expert records (`ts_pack.has_sidecars_flag`).
    has_sidecars: bool = false,
    /// One-plane experts use variable-length BITCOS (`Gear.bitcos1_0`) records (`ts_pack.has_bitcos_flag`).
    has_bitcos: bool = false,
    layer_has_sc: [41]bool = @splat(false),
    max_gu_rank: u32 = 0,
    max_dn_rank: u32 = 0,
};

fn openTsPack(a: std.mem.Allocator, d_model: u32, d_ff: u32, n_exp: u32) !?TsPackInfo {
    const ep = std.c.getenv("TF_VK_TS_PACK") orelse return null;
    if (std.mem.span(ep).len == 0) return null;
    const fd = std.c.open(ep, .{ .ACCMODE = .RDONLY });
    if (fd < 0) {
        std.debug.print("VK_TS_PACK open failed: {s}\n", .{std.mem.span(ep)});
        return error.TsPackOpen;
    }
    errdefer _ = std.c.close(fd);
    const fsz_raw = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (fsz_raw <= 0) return error.TsPackOpen;
    var hb: [ts_pack.header_bytes]u8 = undefined;
    if (!preadAll(fd, &hb, 0)) return error.TsPackOpen;
    const h = try ts_pack.parseHeader(&hb, @intCast(fsz_raw));
    if (h.d_model != d_model or h.d_ff != d_ff or h.n_experts != n_exp or h.n_layers != 41) {
        // 41 layers: the 40 body layers and the draft head's layer 40, which the ternary path always runs.
        std.debug.print("VK_TS_PACK shape mismatch: {d}x{d}x{d} layers {d} (want 41 incl. the draft head)\n", .{ h.d_model, h.d_ff, h.n_experts, h.n_layers });
        return error.TsPackShape;
    }
    const idx = try a.alloc(u8, @intCast(h.index_bytes));
    defer a.free(idx);
    if (!preadAll(fd, idx, h.index_off)) return error.TsPackOpen;
    const n: usize = @as(usize, h.n_layers) * h.n_experts;
    const ents = try a.alloc(TsEnt, 41 * 256);
    errdefer a.free(ents);
    @memset(ents, .{ .off = 0, .gu = 0, .dn = 0, .two = false });
    var rec_max: usize = 0;
    var rec_max_one: usize = 0;
    var rec_max_two: usize = 0;
    var n_two: usize = 0;
    var n_ptq1: usize = 0;
    var n_bitcos: usize = 0;
    var total_bitcos_aligned: usize = 0;
    var part_max: usize = 0;
    var n_absent: usize = 0;
    var n_sidecar: usize = 0;
    var layer_has_sc: [41]bool = @splat(false);
    var max_gu_rank: u32 = 0;
    var max_dn_rank: u32 = 0;
    for (0..n) |i| {
        const e = try ts_pack.parseEntry(&h, idx, i);
        if (e.absent) {
            ents[i] = .{ .off = 0, .gu = 0, .dn = 0, .two = false, .absent = true };
            n_absent += 1;
            continue;
        }
        const one_ptq = e.gate_up_gear == .ptq1_0 and e.down_gear == .ptq1_0;
        const one_bc = e.gate_up_gear == .bitcos1_0 and e.down_gear == .bitcos1_0;
        const one = one_ptq or one_bc;
        const two = e.gate_up_gear == .ptq2_0 and e.down_gear == .ptq2_0;
        if (!one and !two) {
            std.debug.print("VK_TS_PACK entry {d}: gears {s}/{s} not supported on the GPU (ts_ptq1_0, ts_bitcos1_0, or ts_ptq2_0 only)\n", .{ i, @tagName(e.gate_up_gear), @tagName(e.down_gear) });
            return error.TsPackGear;
        }
        if (one_bc) {
            if (e.gate_up_bytes % 4 != 0 or e.down_bytes % 4 != 0) return error.TsPackAlign;
            n_bitcos += 1;
        } else {
            if (e.gate_up_bytes % 4096 != 0 or e.down_bytes % 4096 != 0) return error.TsPackAlign;
            if (one_ptq) n_ptq1 += 1;
        }
        const rec_b = e.recordBytes();
        const rec_aligned: usize = (rec_b + 4095) & ~@as(usize, 4095);
        if (e.off > h.file_bytes or h.file_bytes - e.off < @as(u64, rec_aligned)) return error.TsPackAlign;
        if (one_bc) total_bitcos_aligned += rec_aligned;
        ents[i] = .{
            .off = e.off,
            .gu = e.gate_up_bytes,
            .dn = e.down_bytes,
            .two = two,
            .bitcos = one_bc,
            .gu_rank = e.gu_rank,
            .dn_rank = e.dn_rank,
            .sc_off = e.sidecar_off,
            .sc_bytes = e.sidecar_bytes,
        };
        if (e.hasSidecar()) {
            n_sidecar += 1;
            layer_has_sc[i / h.n_experts] = true;
            max_gu_rank = @max(max_gu_rank, e.gu_rank);
            max_dn_rank = @max(max_dn_rank, e.dn_rank);
        }
        rec_max = @max(rec_max, rec_b);
        if (one) rec_max_one = @max(rec_max_one, rec_b);
        if (two) {
            rec_max_two = @max(rec_max_two, rec_b);
            n_two += 1;
        }
        part_max = @max(part_max, @max(e.gate_up_bytes, e.down_bytes));
    }
    if (n_bitcos > 0 and n_ptq1 > 0) {
        std.debug.print("VK_TS_PACK mixes ptq1_0 ({d}) and bitcos1_0 ({d}) one-plane records\n", .{ n_ptq1, n_bitcos });
        return error.TsPackGear;
    }
    if (h.hasBitcos() != (n_bitcos > 0)) {
        std.debug.print("VK_TS_PACK has_bitcos flag mismatch (flag={}, entries={d})\n", .{ h.hasBitcos(), n_bitcos });
        return error.TsPackIndex;
    }
    if (h.hasSidecars() and n_sidecar == 0) {
        std.debug.print("VK_TS_PACK has_sidecars flag set but 0 entries carry a sidecar\n", .{});
        return error.TsPackIndex;
    }
    const signs_in = try a.alloc(i8, d_model);
    errdefer a.free(signs_in);
    const signs_mid = try a.alloc(i8, d_ff);
    errdefer a.free(signs_mid);
    @memset(signs_in, 1);
    @memset(signs_mid, 1);
    const rin: u32 = if (h.rot_in_dim == 0) 0 else h.rot_in_dim;
    const rmid: u32 = if (h.rot_mid_dim == 0) 0 else h.rot_mid_dim;
    if (rin == 0 or rmid == 0 or rin > 2048 or rmid > 2048 or !std.math.isPowerOfTwo(rin) or !std.math.isPowerOfTwo(rmid) or d_model % rin != 0 or d_ff % rmid != 0) return error.TsPackRotation;
    if (h.rot_in_off != 0 and !preadAll(fd, @ptrCast(signs_in[0..rin]), h.rot_in_off)) return error.TsPackOpen;
    if (h.rot_mid_off != 0 and !preadAll(fd, @ptrCast(signs_mid[0..rmid]), h.rot_mid_off)) return error.TsPackOpen;
    const dfd = openDirect(ep);
    // Dropped experts: a router keep mask per layer, so top-k never routes to an absent record.
    var keep: ?[]KeepMask = null;
    if (n_absent > 0) {
        if (h.n_experts > 256) return error.TsPackIndex;
        if (h.kept_entries != n - n_absent) return error.TsPackIndex;
        const km = try a.alloc(KeepMask, h.n_layers);
        for (km, 0..) |*m, L| {
            m.* = @splat(0);
            var kept_l: u32 = 0;
            for (0..h.n_experts) |e| {
                if (!ents[L * h.n_experts + e].absent) {
                    m[e / 32] |= @as(u32, 1) << @intCast(e % 32);
                    kept_l += 1;
                }
            }
            // top-8 must always find kept experts; a layer with fewer than 16 left is refused as a bad pack.
            if (kept_l < 16) return error.TsPackIndex;
        }
        keep = km;
        std.debug.print("VK_TS_PACK pruned: kept {d} of {d} experts (router keep masks on)\n", .{ n - n_absent, n });
    }
    if (h.hasSidecars()) {
        std.debug.print("VK_TS_PACK sidecars: {d} experts (max gu_rank={d}, dn_rank={d}, slot1={d} KB, slot2={d} KB)\n", .{
            n_sidecar,
            max_gu_rank,
            max_dn_rank,
            ((rec_max_one + 4095) & ~@as(usize, 4095)) / 1024,
            ((rec_max_two + 4095) & ~@as(usize, 4095)) / 1024,
        });
    }
    if (h.hasBitcos()) {
        std.debug.print("VK_TS_PACK bitcos: {d} 1p experts ({d} MiB packed, avg {d} KB, max {d} KB)\n", .{
            n_bitcos,
            total_bitcos_aligned / (1024 * 1024),
            (total_bitcos_aligned / n_bitcos) / 1024,
            ((rec_max_one + 4095) & ~@as(usize, 4095)) / 1024,
        });
    }
    std.debug.print("VK_TS_PACK {s}: {d} layers, slot {d} KB, rot {d}/{d}, odirect={}\n", .{ std.mem.span(ep), h.n_layers, (rec_max + 4095) / 4096 * 4, rin, rmid, dfd >= 0 });
    return .{
        .fd = fd,
        .dir_fd = if (dfd >= 0) dfd else fd,
        .ents = ents,
        // The 1-plane pool's slot stride is half of this (ExpertCache.init), so it must hold the largest 1-plane
        // record: an all-ptq1_0 pack has rec_max = one 1-plane record, and stride/2 would overlap slots.
        // A pack with no two-plane records uses one-plane records as full slots (see ExpertCache.init).
        .stride = @intCast(((if (n_two == 0) rec_max else @max(rec_max, 2 * rec_max_one)) + 4095) & ~@as(usize, 4095)),
        .stride_one = @intCast((rec_max_one + 4095) & ~@as(usize, 4095)),
        .stride_two = @intCast((rec_max_two + 4095) & ~@as(usize, 4095)),
        .part_max = part_max,
        .rot_in = rin,
        .rot_mid = rmid,
        .signs_in = signs_in,
        .signs_mid = signs_mid,
        .source_sig = h.source_sig,
        .all_one_plane = n_two == 0,
        .n_one = @intCast(n - n_absent - n_two),
        .n_two = @intCast(n_two),
        .keep = keep,
        .kept_entries = n - n_absent,
        .has_sidecars = h.hasSidecars(),
        .has_bitcos = h.hasBitcos(),
        .layer_has_sc = layer_has_sc,
        .max_gu_rank = max_gu_rank,
        .max_dn_rank = max_dn_rank,
    };
}

const MissProj = struct { layer: usize, eid: u32, pslot: usize, proj_idx: u8, chunk_idx: u8 = 0, is_stage: bool = false };

fn futexWait(ptr: *const std.atomic.Value(u32), expected: u32) void {
    if (comptime builtin.os.tag.isDarwin()) {
        // Host test builds (MoltenVK); the phone build takes the Linux branch.
        _ = std.c.__ulock_wait(.{ .op = .COMPARE_AND_WAIT, .NO_ERRNO = true }, &ptr.raw, expected, 0);
        return;
    }
    const linux = std.os.linux;
    _ = linux.syscall4(.futex, @intFromPtr(&ptr.raw), 128, expected, 0); // FUTEX_WAIT_PRIVATE
}

fn futexWakeAll(ptr: *std.atomic.Value(u32)) void {
    if (comptime builtin.os.tag.isDarwin()) {
        _ = std.c.__ulock_wake(.{ .op = .COMPARE_AND_WAIT, .WAKE_ALL = true, .NO_ERRNO = true }, &ptr.raw, 0);
        return;
    }
    const linux = std.os.linux;
    _ = linux.syscall3(.futex, @intFromPtr(&ptr.raw), 129, 0x7fffffff); // FUTEX_WAKE_PRIVATE
}

// O_DIRECT open; -1 where the platform has no O_DIRECT (macOS host builds), which falls back to pread.
fn openDirect(path: [*:0]const u8) std.c.fd_t {
    if (comptime @hasField(std.c.O, "DIRECT")) {
        var flags: std.c.O = .{ .ACCMODE = .RDONLY };
        @field(flags, "DIRECT") = true;
        return std.c.open(path, flags);
    } else return -1;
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

fn pwriteAll(fd: std.c.fd_t, src: []const u8, off: u64) bool {
    var done: usize = 0;
    while (done < src.len) {
        const n = std.c.pwrite(fd, src.ptr + done, src.len - done, @intCast(off + done));
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return false;
        }
        if (n == 0) return false;
        done += @intCast(n);
    }
    return true;
}

const Q2_PACK_MAGIC = "TFVQ2PK1".*;
const Q2_PACK_VERSION: u32 = 1;
const Q2_PACK_HEADER_BYTES: usize = 4096;

fn envBoolQ2Pack() bool {
    if (std.c.getenv("TF_VK_Q2_PACK")) |ep| {
        const sv = std.mem.span(ep);
        return sv.len > 0 and sv[0] != '0';
    }
    return false;
}

fn preadAligned(fd: std.c.fd_t, dst: []u8, off: u64, scratch: []align(4096) u8) bool {
    const lo = off & ~@as(u64, 4095);
    const lead: usize = @intCast(off - lo);
    const need = lead + dst.len;
    const total = (need + 4095) & ~@as(usize, 4095);
    if (total > scratch.len) return false;
    var done: usize = 0;
    while (done < total) {
        const n = std.c.pread(fd, scratch.ptr + done, total - done, @intCast(lo + done));
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return false;
        }
        if (n == 0) {
            if (done >= need) break;
            return false;
        }
        done += @intCast(n);
    }
    @memcpy(dst, scratch[lead..][0..dst.len]);
    return true;
}

const FP4_BYTE_TO_Q2_NIB: [256]u8 = blk: {
    @setEvalBranchQuota(4000);
    var t: [256]u8 = undefined;
    for (0..256) |b| {
        const lo: u8 = @intCast(b & 0xF);
        const hi: u8 = @intCast((b >> 4) & 0xF);
        const q_lo: u8 = if (lo < 8) (if (lo < 5) 0 else 1) else (if (lo < 13) 2 else 3);
        const q_hi: u8 = if (hi < 8) (if (hi < 5) 0 else 1) else (if (hi < 13) 2 else 3);
        t[b] = q_lo | (q_hi << 2);
    }
    break :blk t;
};

const FP4_NIB_TO_Q3 = [16]u32{ 0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 4, 5, 5, 6, 6, 7 };

fn transcodeFp4ToQ3(dst: []u8, src: []const u8) void {
    const groups = dst.len / 3;
    for (0..groups) |g| {
        const s = src[g * 4 ..];
        const v: u32 = FP4_NIB_TO_Q3[s[0] & 0xF] |
            (FP4_NIB_TO_Q3[s[0] >> 4] << 3) |
            (FP4_NIB_TO_Q3[s[1] & 0xF] << 6) |
            (FP4_NIB_TO_Q3[s[1] >> 4] << 9) |
            (FP4_NIB_TO_Q3[s[2] & 0xF] << 12) |
            (FP4_NIB_TO_Q3[s[2] >> 4] << 15) |
            (FP4_NIB_TO_Q3[s[3] & 0xF] << 18) |
            (FP4_NIB_TO_Q3[s[3] >> 4] << 21);
        dst[g * 3] = @truncate(v);
        dst[g * 3 + 1] = @truncate(v >> 8);
        dst[g * 3 + 2] = @truncate(v >> 16);
    }
}

pub fn envExpBits() u8 {
    if (std.c.getenv("TF_VK_EXP_BITS")) |ep| {
        const sv = std.mem.span(ep);
        if (sv.len > 0) {
            if (sv[0] == '2') return 2;
            if (sv[0] == '3') return 3;
            return 4;
        }
    }
    if (std.c.getenv("TF_VK_EXP_Q3")) |ep| {
        const sv = std.mem.span(ep);
        if (sv.len > 0 and sv[0] != '0') return 3;
    }
    if (std.c.getenv("TF_VK_EXP_Q2")) |ep| {
        const sv = std.mem.span(ep);
        if (sv.len > 0 and sv[0] != '0') return 2;
    }
    return 4;
}

fn transcodeFp4ToQ2(dst: []u8, src: []const u8) void {
    for (0..dst.len) |i| {
        dst[i] = FP4_BYTE_TO_Q2_NIB[src[i * 2]] | (FP4_BYTE_TO_Q2_NIB[src[i * 2 + 1]] << 4);
    }
}

fn preadAlignedIntoScratch(fd: std.c.fd_t, len: usize, off: u64, scratch: []align(4096) u8) ?[]const u8 {
    const lo = off & ~@as(u64, 4095);
    const lead: usize = @intCast(off - lo);
    const need = lead + len;
    const total = (need + 4095) & ~@as(usize, 4095);
    if (total > scratch.len) return null;
    var done: usize = 0;
    while (done < total) {
        const n = std.c.pread(fd, scratch.ptr + done, total - done, @intCast(lo + done));
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return null;
        }
        if (n == 0) {
            if (done >= need) break;
            return null;
        }
        done += @intCast(n);
    }
    return scratch[lead..][0..len];
}

const ExpertCache = struct {
    const max_bg_workers: usize = 15;
    const max_shards: usize = 64;
    const max_stage_slots: usize = 4;
    const scratch_bytes: usize = 540 * 1024;
    const PleJob = struct {
        pid: usize,
        dst: [*]u16,
        head_w: usize,
        cache_idx: usize,
        info: ple_decode.PleInfo,
    };
    const PLE_CACHE_SIZE: usize = 16384;
    const EMB_CACHE_SIZE: usize = 1024;

    slots: u32,
    half_slots: u32,
    p2_w0_end: u32 = 0,
    p2_w1_end: u32 = 0,
    slots_p2: u32 = 0,
    exp_bits: u8 = 4,
    w_stride: u32,
    w_stride_p1: u32 = 0,
    /// Mostly-one-plane pack: the pools swap roles. Slots 0..slots_p2-1 (b_w0 / b_w1 / b_w3) hold one-plane records
    /// at w_stride, and b_w2 holds the few two-plane records at w_stride_p1 = 2 * w_stride.
    aux_two: bool = false,
    s_stride: u32,
    gate_w: u32,
    up_w: u32,
    down_w: u32,
    gate_s: u32,
    up_s: u32,
    down_s: u32,
    b_w0: VkBuf,
    b_w1: VkBuf,
    b_w2: VkBuf = undefined,
    b_w3: VkBuf = undefined,
    b_s: VkBuf,
    b_gs_gate: VkBuf,
    b_gs_up: VkBuf,
    b_gs_down: VkBuf,
    b_slot_map: VkBuf,
    b_union: VkBuf,
    b_union_hit: VkBuf = undefined,
    b_k2s: VkBuf = undefined,
    last_protected_m2: [16]i32 = @splat(-1),
    last_protected_m2_cnt: usize = 0,
    key_to_slot: []i32,
    heat: [41 * 256]u32 = @splat(0),
    heat_here: usize = 0,
    evict_lfu: bool = true,
    mtp_sidecar_fd: std.c.fd_t = -1,
    has_mtp_sidecar: bool = false,
    // Ternary experts from an experts_ts.bin pack (TF_VK_TS_PACK):
    // Mixed packs: full slots (stride w_stride) in b_w0 / b_w1 / b_w3 (slots 0..slots_p2-1); 1-plane experts
    // in b_w2 (slots slots_p2..slots-1, half-stride w_stride_p1). All-one-plane packs: every slot is full-stride
    // in b_w0 / b_w1 / b_w3 and holds a 1-plane record (w_stride_p1 = 0).
    // ts_sinfo[slot]: bits 0..28 word offset | 1<<30 two planes | buffer (bit29 << 1) | bit31: 0 W0, 1 W1, 2 W2, 3 W3.
    ts_on: bool = false,
    ts_has_sidecars: bool = false,
    ts_has_bitcos: bool = false,
    /// Non-empty when BITCOS 1-plane experts fit 100% resident in variable-length packed W0/W1/W3 slots.
    ts_var_locs: []perf_runtime.TsSlotLoc = &.{},
    /// Maps each 1-plane expert key (layer*256 + eid) to its permanent variable-length slot (-1 otherwise).
    ts_fixed_slot: []i32 = &.{},
    ts_fd: std.c.fd_t = -1,
    ts_dir_fd: std.c.fd_t = -1,
    ts_direct_vram_ok: std.atomic.Value(u8) = std.atomic.Value(u8).init(1),
    ts_ents: []TsEnt = &.{},
    ts_part_max: usize = 0,
    ts_source_sig: [32]u8 = @splat(0),
    b_ts_sinfo: VkBuf = undefined,
    b_ts_sc_info: VkBuf = undefined,
    slot_key: []i32,
    lru_prev: []i32,
    lru_next: []i32,
    lru_head: i32,
    lru_tail: i32,
    hits: u64 = 0,
    misses: u64 = 0,
    // Experts read from flash by any path (demand, union, prefetch, staging, chunk).
    loads: u64 = 0,
    stage_w: []u8 = &.{},
    stage_s: []u8 = &.{},
    stage_gs: [max_stage_slots][3]f32 = @splat(.{ 0, 0, 0 }),
    stage_key: [max_stage_slots]i32 = @splat(-1),
    stage_count: usize = 0,
    r_ptr: ?*reader_mod.Reader = null,
    n_shards: usize = 0,
    buf_fds: [max_shards]std.c.fd_t = @splat(-1),
    dir_fds: [max_shards]std.c.fd_t = @splat(-1),
    use_odirect: [max_shards]bool = @splat(false),
    q2_pack_buf_fd: std.c.fd_t = -1,
    q2_pack_dir_fd: std.c.fd_t = -1,
    q2_pack_odirect: bool = false,
    q2_pack_rec_stride: u32 = 0,
    q2_pack_layers: u32 = 0,
    proj_locs: []ProjLoc = &.{},
    worker_scratch: [max_bg_workers + 1]?[]align(4096) u8 = @splat(null),
    pack_scratch: [max_bg_workers + 1]?[]align(4096) u8 = @splat(null),
    miss_jobs: [256]MissProj = undefined,
    io_chunks: usize = 2,
    n_jobs: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    job_state: std.atomic.Value(u64) = std.atomic.Value(u64).init(0xFFFF_FFFF),
    cur_gen: u32 = 0,
    done_cnt: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    io_err: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    gen: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    n_bg: usize = 7,
    // Slots the chunked prefill holds for the current layer; eviction skips them. Empty when chunking is off.
    pinned: []bool = &.{},
    // Permanent pinned slots loaded from expert_heat.bin (Section 5e); separate from per-chunk `pinned`.
    perm_pinned: []bool = &.{},
    perm_pinned_count: usize = 0,
    heat_total: [perf_runtime.HEAT_TOTAL_KEYS]u64 = @splat(0),
    heat_sig: u64 = 0,
    heat_sig_valid: bool = false,
    workers: [max_bg_workers]?std.Thread = @splat(null),
    // Non-blocking background prefetch state: slots stay unpublished (slot_key=-1, key_to_slot=-1)
    // until all background pread jobs finish, so GPU / chaining can never observe partial writes.
    bg_active: bool = false,
    bg_gen: u32 = 0,
    bg_n_jobs: usize = 0,
    bg_pf_cnt: usize = 0,
    bg_pf_keys: [8]usize = @splat(0),
    // 8-thread parallel PLE lookup + 4 MB PLE row cache (16384 x 256B) + 4 MB embed_tokens cache (1024 x 4KB):
    // eliminates 64 sequential pread() syscalls per step (~8.5 ms cold / ~3.6 ms warm -> ~0.3 ms!).
    ple_mode: std.atomic.Value(u8) = std.atomic.Value(u8).init(0),
    ple_jobs: [32]PleJob = undefined,
    ple_cache_keys: []u64 = &.{},
    ple_cache_vals: []u16 = &.{},
    emb_cache_keys: [EMB_CACHE_SIZE]u32 = @splat(0xffff_ffff),
    emb_cache_vals: []u8 = &.{},
    bg_pf_slots: [8]i32 = @splat(-1),
    // Opt-in cache race/invariant audit (TF_VK_CACHE_AUDIT=1; zero overhead when off).
    audit_on: bool = false,
    slot_pending: []std.atomic.Value(u32) = &.{},
    audit_checks: u64 = 0,
    audit_pending_hits: u64 = 0,
    audit_sinfo_changes: u64 = 0,
    audit_pool_mismatches: u64 = 0,
    audit_overlap_hits: u64 = 0,
    audit_logged: u32 = 0,

    fn startWorkers(ec: *ExpertCache, a: std.mem.Allocator, dir: []const u8, r: *reader_mod.Reader) !void {
        ec.r_ptr = r;
        var total_th: usize = 8;
        if (std.c.getenv("TF_VK_IO_THREADS")) |e| {
            total_th = @max(@as(usize, 1), @min(@as(usize, 16), std.fmt.parseInt(usize, std.mem.span(e), 10) catch 8));
        }
        var want_odirect = true;
        if (std.c.getenv("TF_VK_IO_MODE")) |e| {
            if (std.mem.eql(u8, std.mem.span(e), "pread")) want_odirect = false;
        }
        if (std.c.getenv("TF_VK_EVICT")) |e| {
            if (std.mem.eql(u8, std.mem.span(e), "lru")) ec.evict_lfu = false;
        }
        if (std.c.getenv("TF_VK_IO_CHUNKS")) |e| {
            ec.io_chunks = @max(@as(usize, 1), @min(@as(usize, 2), std.fmt.parseInt(usize, std.mem.span(e), 10) catch 2));
        }
        const files = r.checkpoint.files.items;
        ec.n_shards = @min(files.len, max_shards);
        var any_odirect = false;
        for (0..ec.n_shards) |i| {
            ec.buf_fds[i] = files[i].file.handle;
            if (want_odirect) {
                const fd = openDirect(files[i].path.ptr);
                if (fd >= 0) {
                    ec.dir_fds[i] = fd;
                    ec.use_odirect[i] = true;
                    any_odirect = true;
                } else {
                    ec.dir_fds[i] = ec.buf_fds[i];
                }
            }
        }
        ec.proj_locs = try a.alloc(ProjLoc, 41 * 256 * 3);
        @memset(ec.proj_locs, .{});
        var name_buf: [160]u8 = undefined;
        const pnames = [_][]const u8{ "gate_proj", "up_proj", "down_proj" };
        for (0..40) |L| {
            for (0..256) |eid| {
                for (0..3) |pidx| {
                    const wn = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.{d}.{s}.weight", .{ L, eid, pnames[pidx] }) catch continue;
                    var loc: ProjLoc = .{};
                    for (0..ec.n_shards) |fi| {
                        if (files[fi].names.get(wn)) |ew| {
                            loc.file_idx = @intCast(fi);
                            loc.w_off = files[fi].data + ew.begin;
                            const sn = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.{d}.{s}.weight_scale", .{ L, eid, pnames[pidx] }) catch break;
                            if (files[fi].names.get(sn)) |es| loc.s_off = files[fi].data + es.begin;
                            const gn = std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.mlp.experts.{d}.{s}.weight_scale_2", .{ L, eid, pnames[pidx] }) catch break;
                            if (files[fi].names.get(gn)) |eg| loc.g_off = files[fi].data + eg.begin;
                            break;
                        }
                    }
                    ec.proj_locs[(L * 256 + eid) * 3 + pidx] = loc;
                }
            }
        }
        // Optional layer 40: mtp_experts_nvfp4.safetensors sidecar
        if (ec.n_shards < max_shards) {
            const sc_path = std.fmt.allocPrintSentinel(a, "{s}/mtp_experts_nvfp4.safetensors", .{dir}, 0) catch null;
            defer if (sc_path) |p| a.free(p);
            if (sc_path) |p| {
                const bfd = std.c.open(p.ptr, .{ .ACCMODE = .RDONLY });
                if (bfd >= 0) {
                    var hdr_len_buf: [8]u8 = undefined;
                    if (preadAll(bfd, &hdr_len_buf, 0)) {
                        const hlen = std.mem.readInt(u64, &hdr_len_buf, .little);
                        const base_off: u64 = 8 + hlen;
                        const fi = ec.n_shards;
                        ec.n_shards += 1;
                        ec.buf_fds[fi] = bfd;
                        ec.mtp_sidecar_fd = bfd;
                        if (want_odirect) {
                            const dfd = openDirect(p.ptr);
                            if (dfd >= 0) {
                                ec.dir_fds[fi] = dfd;
                                ec.use_odirect[fi] = true;
                                any_odirect = true;
                            } else {
                                ec.dir_fds[fi] = bfd;
                            }
                        }
                        const w_sz: u64 = (@as(u64, ec.gate_w) * 4) / @as(u64, ec.exp_bits);
                        const s_sz: u64 = ec.gate_s;
                        const p_stride: u64 = w_sz + s_sz + 4;
                        const e_stride: u64 = 3 * p_stride;
                        for (0..256) |eid| {
                            for (0..3) |pidx| {
                                const poff = base_off + @as(u64, eid) * e_stride + @as(u64, pidx) * p_stride;
                                ec.proj_locs[(40 * 256 + eid) * 3 + pidx] = .{
                                    .file_idx = @intCast(fi),
                                    .w_off = poff,
                                    .s_off = poff + w_sz,
                                    .g_off = poff + w_sz + s_sz,
                                };
                            }
                        }
                        ec.has_mtp_sidecar = true;
                    } else {
                        _ = std.c.close(bfd);
                    }
                }
            }
        }
        if (any_odirect or ec.exp_bits != 4) {
            for (0..total_th) |ti| {
                ec.worker_scratch[ti] = try a.alignedAlloc(u8, .fromByteUnits(4096), scratch_bytes);
            }
        }
        if (ec.exp_bits == 2 and envBoolQ2Pack() and !ec.ts_on) {
            ec.tryOpenOrBuildQ2Pack(a, dir, total_th, want_odirect);
        }
        if (ec.ts_on) {
            const pscratch_sz = @max(ec.ts_part_max, ec.maxStride());
            for (0..total_th) |ti| {
                ec.pack_scratch[ti] = try a.alignedAlloc(u8, .fromByteUnits(4096), pscratch_sz);
            }
        }
        ec.stage_w = try a.alloc(u8, max_stage_slots * ec.maxStride());
        ec.stage_s = try a.alloc(u8, max_stage_slots * ec.s_stride);
        ec.n_bg = total_th - 1;
        for (0..ec.n_bg) |i| {
            ec.workers[i] = try std.Thread.spawn(.{}, workerMain, .{ ec, i + 1 });
        }
    }

    fn computeQ2PackSourceSig(ec: *const ExpertCache) u64 {
        var h: u64 = 0xcbf29ce484222325;
        const mix = struct {
            fn f(state: *u64, bytes: []const u8) void {
                for (bytes) |b| {
                    state.* ^= b;
                    state.* *%= 0x100000001b3;
                }
            }
        }.f;
        var meta: [24]u8 = undefined;
        std.mem.writeInt(u32, meta[0..4], @intCast(ec.n_shards), .little);
        std.mem.writeInt(u32, meta[4..8], if (ec.has_mtp_sidecar) 1 else 0, .little);
        std.mem.writeInt(u32, meta[8..12], ec.gate_w, .little);
        std.mem.writeInt(u32, meta[12..16], ec.down_w, .little);
        std.mem.writeInt(u32, meta[16..20], ec.gate_s, .little);
        std.mem.writeInt(u32, meta[20..24], ec.down_s, .little);
        mix(&h, &meta);
        if (ec.ts_on) {
            mix(&h, "TSPK1");
            mix(&h, &ec.ts_source_sig);
        }
        var sample_buf: [4096]u8 = undefined;
        var sz_buf: [8]u8 = undefined;
        for (0..ec.n_shards) |i| {
            const fd = ec.buf_fds[i];
            const sz_raw = std.c.lseek(fd, 0, std.c.SEEK.END);
            const sz: u64 = if (sz_raw > 0) @intCast(sz_raw) else 0;
            std.mem.writeInt(u64, &sz_buf, sz, .little);
            mix(&h, &sz_buf);
            // Sample 16 evenly-spaced 4 KB slices across the full shard (header, interior weights, tail)
            // so same-size shard replacements (e.g. abliterated weights) always invalidate stale packs.
            if (sz > 0) {
                const n_samples: u64 = 16;
                for (0..n_samples) |si| {
                    const max_off: u64 = if (sz > sample_buf.len) sz - sample_buf.len else 0;
                    const off: u64 = if (n_samples > 1) (max_off * si) / (n_samples - 1) else 0;
                    const want: usize = @intCast(@min(@as(u64, sample_buf.len), sz - off));
                    if (preadAll(fd, sample_buf[0..want], off)) mix(&h, sample_buf[0..want]);
                }
            }
        }
        return h;
    }

    fn tryOpenOrBuildQ2Pack(ec: *ExpertCache, a: std.mem.Allocator, dir: []const u8, total_th: usize, want_odirect: bool) void {
        const n_layers: u32 = if (ec.has_mtp_sidecar) 41 else 40;
        const rec_stride: u32 = (ec.w_stride + ec.s_stride + 12 + 4095) & ~@as(u32, 4095);
        const expected_size: u64 = Q2_PACK_HEADER_BYTES + @as(u64, n_layers) * 256 * @as(u64, rec_stride);
        const sig = ec.computeQ2PackSourceSig();

        const pack_path = std.fmt.allocPrintSentinel(a, "{s}/experts_q2.bin", .{dir}, 0) catch return;
        defer a.free(pack_path);

        var need_build = true;
        var bfd = std.c.open(pack_path.ptr, .{ .ACCMODE = .RDONLY });
        if (bfd >= 0) {
            var hdr: [40]u8 = undefined;
            const fsz_raw = std.c.lseek(bfd, 0, std.c.SEEK.END);
            const fsz: u64 = if (fsz_raw > 0) @intCast(fsz_raw) else 0;
            if (fsz == expected_size and preadAll(bfd, &hdr, 0)) {
                const ok = std.mem.eql(u8, hdr[0..8], &Q2_PACK_MAGIC) and
                    std.mem.readInt(u32, hdr[8..12], .little) == Q2_PACK_VERSION and
                    std.mem.readInt(u32, hdr[12..16], .little) == n_layers and
                    std.mem.readInt(u32, hdr[16..20], .little) == 256 and
                    std.mem.readInt(u32, hdr[20..24], .little) == ec.w_stride and
                    std.mem.readInt(u32, hdr[24..28], .little) == ec.s_stride and
                    std.mem.readInt(u32, hdr[28..32], .little) == rec_stride and
                    std.mem.readInt(u64, hdr[32..40], .little) == sig;
                if (ok) {
                    need_build = false;
                } else {
                    std.debug.print("[vk_q2_pack] existing experts_q2.bin header/sig mismatch, rebuilding...\n", .{});
                }
            } else {
                std.debug.print("[vk_q2_pack] existing experts_q2.bin size mismatch ({d} vs {d}), rebuilding...\n", .{ fsz, expected_size });
            }
            if (need_build) {
                _ = std.c.close(bfd);
                bfd = -1;
            }
        }

        if (need_build) {
            if (!ec.buildQ2Pack(a, dir, pack_path, n_layers, rec_stride, sig, total_th)) {
                return;
            }
            bfd = std.c.open(pack_path.ptr, .{ .ACCMODE = .RDONLY });
            if (bfd < 0) return;
        }

        for (0..total_th) |ti| {
            ec.pack_scratch[ti] = a.alignedAlloc(u8, .fromByteUnits(4096), rec_stride) catch {
                for (0..ti) |j| {
                    if (ec.pack_scratch[j]) |s| a.free(s);
                    ec.pack_scratch[j] = null;
                }
                _ = std.c.close(bfd);
                return;
            };
        }

        ec.q2_pack_buf_fd = bfd;
        ec.q2_pack_rec_stride = rec_stride;
        ec.q2_pack_layers = n_layers;
        if (want_odirect) {
            const dfd = openDirect(pack_path.ptr);
            if (dfd >= 0) {
                ec.q2_pack_dir_fd = dfd;
                ec.q2_pack_odirect = true;
            }
        }
        std.debug.print("[vk_q2_pack] active: {s} ({d} layers, rec={d}B, odirect={})\n", .{
            pack_path, n_layers, rec_stride, ec.q2_pack_odirect,
        });
    }

    fn buildQ2Pack(
        ec: *ExpertCache,
        a: std.mem.Allocator,
        dir: []const u8,
        pack_path: [:0]const u8,
        n_layers: u32,
        rec_stride: u32,
        sig: u64,
        total_th: usize,
    ) bool {
        const tmp_path = std.fmt.allocPrintSentinel(a, "{s}/experts_q2.bin.tmp", .{dir}, 0) catch return false;
        defer a.free(tmp_path);

        const t0 = nowNs();
        const tmp_fd = std.c.open(tmp_path.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        if (tmp_fd < 0) {
            std.debug.print("[vk_q2_pack] cannot create {s} (errno={d}), falling back to safetensors\n", .{ tmp_path, std.c._errno().* });
            return false;
        }

        const total_experts: u32 = n_layers * 256;
        const n_workers: usize = @max(@as(usize, 1), @min(total_th, @as(usize, 8)));

        const PackCtx = struct {
            ec: *ExpertCache,
            tmp_fd: std.c.fd_t,
            rec_stride: u32,
            total_experts: u32,
            next_idx: std.atomic.Value(u32),
            err_flag: std.atomic.Value(u32),
            alloc: std.mem.Allocator,

            fn run(ctx: *@This()) void {
                const max_w: usize = @max(ctx.ec.gate_w, ctx.ec.down_w);
                const raw_buf = ctx.alloc.alloc(u8, max_w * 2) catch {
                    ctx.err_flag.store(1, .release);
                    return;
                };
                defer ctx.alloc.free(raw_buf);
                const rec_buf = ctx.alloc.alloc(u8, ctx.rec_stride) catch {
                    ctx.err_flag.store(1, .release);
                    return;
                };
                defer ctx.alloc.free(rec_buf);
                @memset(rec_buf, 0);

                while (true) {
                    if (ctx.err_flag.load(.acquire) != 0) return;
                    const idx = ctx.next_idx.fetchAdd(1, .acq_rel);
                    if (idx >= ctx.total_experts) return;
                    const layer: usize = idx / 256;
                    const eid: usize = idx % 256;
                    const w_offs = [3]usize{ 0, ctx.ec.gate_w, ctx.ec.gate_w + ctx.ec.up_w };
                    const w_lens = [3]usize{ ctx.ec.gate_w, ctx.ec.up_w, ctx.ec.down_w };
                    const s_offs = [3]usize{ 0, ctx.ec.gate_s, ctx.ec.gate_s + ctx.ec.up_s };
                    const s_lens = [3]usize{ ctx.ec.gate_s, ctx.ec.up_s, ctx.ec.down_s };
                    for (0..3) |pidx| {
                        const loc = &ctx.ec.proj_locs[(layer * 256 + eid) * 3 + pidx];
                        if (loc.file_idx >= ctx.ec.n_shards) {
                            ctx.err_flag.store(2, .release);
                            return;
                        }
                        const bfd = ctx.ec.buf_fds[loc.file_idx];
                        const src_len = w_lens[pidx] * 2;
                        if (!preadAll(bfd, raw_buf[0..src_len], loc.w_off)) {
                            ctx.err_flag.store(3, .release);
                            return;
                        }
                        transcodeFp4ToQ2(rec_buf[w_offs[pidx]..][0..w_lens[pidx]], raw_buf[0..src_len]);
                        if (!preadAll(bfd, rec_buf[ctx.ec.w_stride + s_offs[pidx] ..][0..s_lens[pidx]], loc.s_off)) {
                            ctx.err_flag.store(4, .release);
                            return;
                        }
                        if (!preadAll(bfd, rec_buf[ctx.ec.w_stride + ctx.ec.s_stride + pidx * 4 ..][0..4], loc.g_off)) {
                            ctx.err_flag.store(5, .release);
                            return;
                        }
                    }
                    const file_off: u64 = Q2_PACK_HEADER_BYTES + @as(u64, idx) * @as(u64, ctx.rec_stride);
                    if (!pwriteAll(ctx.tmp_fd, rec_buf, file_off)) {
                        ctx.err_flag.store(6, .release);
                        return;
                    }
                }
            }
        };

        var ctx = PackCtx{
            .ec = ec,
            .tmp_fd = tmp_fd,
            .rec_stride = rec_stride,
            .total_experts = total_experts,
            .next_idx = std.atomic.Value(u32).init(0),
            .err_flag = std.atomic.Value(u32).init(0),
            .alloc = a,
        };

        var threads: [8]?std.Thread = @splat(null);
        for (1..n_workers) |i| {
            threads[i] = std.Thread.spawn(.{}, PackCtx.run, .{&ctx}) catch null;
        }
        ctx.run();
        for (1..n_workers) |i| {
            if (threads[i]) |th| th.join();
        }

        if (ctx.err_flag.load(.acquire) != 0) {
            std.debug.print("[vk_q2_pack] build failed (code={d}, errno={d}), removing tmp and falling back\n", .{
                ctx.err_flag.load(.acquire), std.c._errno().*,
            });
            _ = std.c.close(tmp_fd);
            _ = std.c.unlink(tmp_path.ptr);
            return false;
        }

        var hdr: [Q2_PACK_HEADER_BYTES]u8 = @splat(0);
        @memcpy(hdr[0..8], &Q2_PACK_MAGIC);
        std.mem.writeInt(u32, hdr[8..12], Q2_PACK_VERSION, .little);
        std.mem.writeInt(u32, hdr[12..16], n_layers, .little);
        std.mem.writeInt(u32, hdr[16..20], 256, .little);
        std.mem.writeInt(u32, hdr[20..24], ec.w_stride, .little);
        std.mem.writeInt(u32, hdr[24..28], ec.s_stride, .little);
        std.mem.writeInt(u32, hdr[28..32], rec_stride, .little);
        std.mem.writeInt(u64, hdr[32..40], sig, .little);
        if (!pwriteAll(tmp_fd, &hdr, 0) or std.c.fsync(tmp_fd) != 0) {
            _ = std.c.close(tmp_fd);
            _ = std.c.unlink(tmp_path.ptr);
            return false;
        }
        _ = std.c.close(tmp_fd);
        if (std.c.rename(tmp_path.ptr, pack_path.ptr) != 0) {
            _ = std.c.unlink(tmp_path.ptr);
            return false;
        }
        const elapsed_ms: f64 = @as(f64, @floatFromInt(nowNs() - t0)) / 1e6;
        const mb: f64 = @as(f64, @floatFromInt(Q2_PACK_HEADER_BYTES + @as(u64, total_experts) * @as(u64, rec_stride))) / (1024.0 * 1024.0);
        std.debug.print("[vk_q2_pack] built {s} ({d:.0} MB, {d} layers) in {d:.2} s\n", .{
            pack_path, mb, n_layers, elapsed_ms / 1000.0,
        });
        return true;
    }

    fn stopWorkers(ec: *ExpertCache, a: std.mem.Allocator) void {
        if (ec.bg_active) {
            while (ec.done_cnt.load(.acquire) < ec.bg_n_jobs) {
                std.atomic.spinLoopHint();
            }
            ec.job_state.store((@as(u64, ec.bg_gen) << 32) | 0xFFFF_FFFF, .release);
            ec.bg_active = false;
            ec.bg_pf_cnt = 0;
        }
        ec.stop.store(true, .release);
        _ = ec.gen.fetchAdd(1, .release);
        futexWakeAll(&ec.gen);
        for (0..ec.n_bg) |i| {
            if (ec.workers[i]) |th| {
                th.join();
                ec.workers[i] = null;
            }
        }
        for (0..ec.n_shards) |i| {
            if (ec.use_odirect[i] and ec.dir_fds[i] >= 0) {
                _ = std.c.close(ec.dir_fds[i]);
                ec.dir_fds[i] = -1;
                ec.use_odirect[i] = false;
            }
        }
        if (ec.mtp_sidecar_fd >= 0) {
            _ = std.c.close(ec.mtp_sidecar_fd);
            ec.mtp_sidecar_fd = -1;
        }
        if (ec.q2_pack_dir_fd >= 0) {
            _ = std.c.close(ec.q2_pack_dir_fd);
            ec.q2_pack_dir_fd = -1;
            ec.q2_pack_odirect = false;
        }
        if (ec.q2_pack_buf_fd >= 0) {
            _ = std.c.close(ec.q2_pack_buf_fd);
            ec.q2_pack_buf_fd = -1;
        }
        for (0..max_bg_workers + 1) |ti| {
            if (ec.worker_scratch[ti]) |s| {
                a.free(s);
                ec.worker_scratch[ti] = null;
            }
            if (ec.pack_scratch[ti]) |s| {
                a.free(s);
                ec.pack_scratch[ti] = null;
            }
        }
        if (ec.proj_locs.len > 0) {
            a.free(ec.proj_locs);
            ec.proj_locs = &.{};
        }
        if (ec.stage_w.len > 0) {
            a.free(ec.stage_w);
            ec.stage_w = &.{};
        }
        if (ec.stage_s.len > 0) {
            a.free(ec.stage_s);
            ec.stage_s = &.{};
        }
    }

    /// Largest record any slot can hold (the two pools have different strides).
    inline fn maxStride(ec: *const ExpertCache) usize {
        return @max(ec.w_stride, ec.w_stride_p1);
    }

    /// True when experts with `two` planes go to slots 0..slots_p2-1, false when they go to the b_w2 pool.
    inline fn inMainPool(ec: *const ExpertCache, two: bool) bool {
        return two != ec.aux_two;
    }

    /// Location of ternary cache slot `sl` (handles both variable-length packed BITCOS and fixed-stride pools).
    inline fn slotLocation(ec: *const ExpertCache, sl: usize) perf_runtime.TsSlotLoc {
        if (ec.ts_var_locs.len > 0 and sl < ec.ts_var_locs.len) return ec.ts_var_locs[sl];
        return perf_runtime.tsSlotLocation(sl, ec.slots, ec.slots_p2, ec.p2_w0_end, ec.p2_w1_end, ec.w_stride, ec.w_stride_p1);
    }

    fn loadOneProj(ec: *ExpertCache, r: *reader_mod.Reader, m: MissProj, tid: usize) void {
        const sl = m.pslot;
        if (m.chunk_idx == 253) {
            defer if (ec.audit_on and !m.is_stage and sl < ec.slot_pending.len) {
                _ = ec.slot_pending[sl].fetchSub(1, .acq_rel);
            };
            const e = ec.ts_ents[m.layer * 256 + m.eid];
            const tot: usize = (e.recBytes() + 4095) & ~@as(usize, 4095);
            if (tot == 0) {
                std.debug.print("FATAL: ternary pack has no record for layer={d} eid={d}\n", .{ m.layer, m.eid });
                ec.io_err.store(1, .release);
                return;
            }
            // Even 4 KB-aligned split across n_chunks (proj_idx = ci | (n_chunks << 4)).
            const ci: usize = m.proj_idx & 0x0F;
            const nc: usize = @max(@as(usize, 1), @as(usize, m.proj_idx >> 4));
            const tot_pages = tot >> 12;
            const p0 = (tot_pages * ci) / nc;
            const p1 = (tot_pages * (ci + 1)) / nc;
            const part_off: usize = p0 << 12;
            const part_len: usize = (p1 - p0) << 12;
            if (part_len == 0) return;

            const loc = ec.slotLocation(sl);
            const wbuf = switch (loc.buf_id) {
                0 => ec.b_w0,
                1 => ec.b_w1,
                2 => ec.b_w2,
                3 => ec.b_w3,
            };
            const dst: []u8 = if (m.is_stage)
                ec.stage_w[sl * ec.maxStride() + part_off ..][0..part_len]
            else
                wbuf.ptr[@as(usize, loc.words) * 4 + part_off ..][0..part_len];

            // True O_DIRECT flash read: try direct-to-VRAM once; on Android/Adreno KGSL VM_PFNMAP memory
            // O_DIRECT into VkDeviceMemory returns EFAULT, so immediately switch to aligned O_DIRECT into
            // pack_scratch[tid] + fast Oryon memcpy (2.3-3.1x faster than silent buffered pread fallback!).
            var ok = false;
            if (!m.is_stage and ec.ts_direct_vram_ok.load(.monotonic) != 0 and (@intFromPtr(dst.ptr) & 4095) == 0 and (part_len & 4095) == 0) {
                ok = preadAll(ec.ts_dir_fd, dst, e.off + part_off);
                if (!ok and ec.ts_dir_fd != ec.ts_fd) {
                    if (ec.ts_direct_vram_ok.swap(0, .acq_rel) != 0) {
                        std.debug.print("VK_TS_ODIRECT direct_vram=0 -> aligned O_DIRECT scratch+memcpy\n", .{});
                    }
                }
            }
            if (!ok) {
                const pbuf = ec.pack_scratch[tid].?[0..part_len];
                if ((part_len & 4095) == 0) {
                    ok = preadAll(ec.ts_dir_fd, pbuf, e.off + part_off);
                }
                if (!ok and ec.ts_dir_fd != ec.ts_fd) ok = preadAll(ec.ts_fd, pbuf, e.off + part_off);
                if (ok) @memcpy(dst, pbuf);
            }
            if (!ok) {
                std.debug.print("FATAL: ternary pack read failed layer={d} eid={d}\n", .{ m.layer, m.eid });
                ec.io_err.store(1, .release);
                return;
            }
            if (ci == 0 and !m.is_stage) {
                ec.b_ts_sinfo.asU32()[sl] = perf_runtime.encodeTsSinfo(loc, e.two);
                if (ec.ts_has_sidecars) {
                    const sci = ec.b_ts_sc_info.asU32();
                    sci[sl * 2 + 0] = e.sc_off >> 2;
                    sci[sl * 2 + 1] = @as(u32, e.gu_rank) | (@as(u32, e.dn_rank) << 16);
                }
            }
            return;
        }
        if (m.chunk_idx == 254) {
            const pbuf = ec.pack_scratch[tid].?;
            const off: u64 = Q2_PACK_HEADER_BYTES + (@as(u64, m.layer) * 256 + m.eid) * @as(u64, ec.q2_pack_rec_stride);
            var ok = false;
            if (ec.q2_pack_odirect) {
                ok = preadAll(ec.q2_pack_dir_fd, pbuf, off);
            }
            if (!ok) ok = preadAll(ec.q2_pack_buf_fd, pbuf, off);
            if (!ok) {
                std.debug.print("FATAL: packed q2 expert pread failed layer={d} eid={d}\n", .{ m.layer, m.eid });
                ec.io_err.store(1, .release);
                return;
            }
            const wdst: []u8 = if (m.is_stage)
                ec.stage_w[sl * ec.w_stride ..][0..ec.w_stride]
            else blk: {
                const wbuf = if (sl >= ec.half_slots) ec.b_w1 else ec.b_w0;
                const local_sl: usize = if (sl >= ec.half_slots) sl - ec.half_slots else sl;
                break :blk wbuf.ptr[local_sl * ec.w_stride ..][0..ec.w_stride];
            };
            const sdst: []u8 = if (m.is_stage)
                ec.stage_s[sl * ec.s_stride ..][0..ec.s_stride]
            else
                ec.b_s.ptr[sl * ec.s_stride ..][0..ec.s_stride];
            @memcpy(wdst, pbuf[0..ec.w_stride]);
            @memcpy(sdst, pbuf[ec.w_stride..][0..ec.s_stride]);
            const gs_bytes = pbuf[ec.w_stride + ec.s_stride ..][0..12];
            const g0: f32 = @bitCast(std.mem.readInt(u32, gs_bytes[0..4], .little));
            const g1: f32 = @bitCast(std.mem.readInt(u32, gs_bytes[4..8], .little));
            const g2: f32 = @bitCast(std.mem.readInt(u32, gs_bytes[8..12], .little));
            if (m.is_stage) {
                ec.stage_gs[sl] = .{ g0, g1, g2 };
            } else {
                ec.b_gs_gate.asF32()[sl] = g0;
                ec.b_gs_up.asF32()[sl] = g1;
                ec.b_gs_down.asF32()[sl] = g2;
            }
            return;
        }
        const w_off: u32 = switch (m.proj_idx) {
            0 => 0,
            1 => ec.gate_w,
            else => ec.gate_w + ec.up_w,
        };
        const w_len: u32 = switch (m.proj_idx) {
            0 => ec.gate_w,
            1 => ec.up_w,
            else => ec.down_w,
        };
        const s_off: u32 = switch (m.proj_idx) {
            0 => 0,
            1 => ec.gate_s,
            else => ec.gate_s + ec.up_s,
        };
        const s_len: u32 = switch (m.proj_idx) {
            0 => ec.gate_s,
            1 => ec.up_s,
            else => ec.down_s,
        };
        const gs_buf_vk = switch (m.proj_idx) {
            0 => ec.b_gs_gate,
            1 => ec.b_gs_up,
            else => ec.b_gs_down,
        };
        const wdst: []u8 = if (m.is_stage)
            ec.stage_w[sl * ec.w_stride + w_off ..][0..w_len]
        else blk: {
            const wbuf = if (sl >= ec.half_slots) ec.b_w1 else ec.b_w0;
            const local_sl: usize = if (sl >= ec.half_slots) sl - ec.half_slots else sl;
            break :blk wbuf.ptr[local_sl * ec.w_stride + w_off ..][0..w_len];
        };
        const sdst: []u8 = if (m.is_stage)
            ec.stage_s[sl * ec.s_stride + s_off ..][0..s_len]
        else
            ec.b_s.ptr[sl * ec.s_stride + s_off ..][0..s_len];
        const gs_ptr: *f32 = if (m.is_stage) &ec.stage_gs[sl][m.proj_idx] else &gs_buf_vk.asF32()[sl];

        const loc = &ec.proj_locs[(m.layer * 256 + m.eid) * 3 + m.proj_idx];
        if (loc.file_idx < ec.n_shards) {
            const bfd = ec.buf_fds[loc.file_idx];
            if (m.chunk_idx == 255) {
                var ok_s = false;
                if (ec.use_odirect[loc.file_idx]) {
                    ok_s = preadAligned(ec.dir_fds[loc.file_idx], sdst, loc.s_off, ec.worker_scratch[tid].?);
                }
                if (!ok_s) ok_s = preadAll(bfd, sdst, loc.s_off);
                var ok_g = loc.has_gs;
                if (!ok_g) {
                    var gbuf: [4]u8 = undefined;
                    ok_g = preadAll(bfd, &gbuf, loc.g_off);
                    if (ok_g) {
                        loc.gs_val = @bitCast(std.mem.readInt(u32, &gbuf, .little));
                        loc.has_gs = true;
                    }
                }
                if (ok_s and ok_g) {
                    gs_ptr.* = loc.gs_val;
                    return;
                }
                std.debug.print("FATAL: expert scale pread failed layer={d} eid={d} proj={d} ok=({},{})\n", .{ m.layer, m.eid, m.proj_idx, ok_s, ok_g });
                ec.io_err.store(1, .release);
                return;
            }
            const c_len = w_len / ec.io_chunks;
            const c_off = c_len * @as(usize, m.chunk_idx);
            const w_slice = wdst[c_off .. c_off + c_len];
            if (ec.exp_bits != 4) {
                const src_len = (c_len * 4) / @as(usize, ec.exp_bits);
                const w_file_off = loc.w_off + (c_off * 4) / @as(usize, ec.exp_bits);
                const scratch = ec.worker_scratch[tid].?;
                var ok_w = false;
                if (ec.use_odirect[loc.file_idx]) {
                    if (preadAlignedIntoScratch(ec.dir_fds[loc.file_idx], src_len, w_file_off, scratch)) |raw| {
                        if (ec.exp_bits == 2) transcodeFp4ToQ2(w_slice, raw) else transcodeFp4ToQ3(w_slice, raw);
                        ok_w = true;
                    }
                }
                if (!ok_w) {
                    const raw = scratch[0..src_len];
                    if (preadAll(bfd, raw, w_file_off)) {
                        if (ec.exp_bits == 2) transcodeFp4ToQ2(w_slice, raw) else transcodeFp4ToQ3(w_slice, raw);
                        ok_w = true;
                    }
                }
                if (ok_w) return;
                std.debug.print("FATAL: expert q{d} weight pread failed layer={d} eid={d} proj={d} chunk={d}\n", .{ ec.exp_bits, m.layer, m.eid, m.proj_idx, m.chunk_idx });
                ec.io_err.store(1, .release);
                return;
            }
            const w_file_off = loc.w_off + c_off;
            var ok_w = false;
            if (ec.use_odirect[loc.file_idx]) {
                ok_w = preadAligned(ec.dir_fds[loc.file_idx], w_slice, w_file_off, ec.worker_scratch[tid].?);
            }
            if (!ok_w) ok_w = preadAll(bfd, w_slice, w_file_off);
            if (ok_w) return;
            std.debug.print("FATAL: expert weight pread failed layer={d} eid={d} proj={d} chunk={d}\n", .{ m.layer, m.eid, m.proj_idx, m.chunk_idx });
            ec.io_err.store(1, .release);
            return;
        }
        std.debug.print("FATAL: missing expert shard index layer={d} eid={d} proj={d}\n", .{ m.layer, m.eid, m.proj_idx });
        ec.io_err.store(1, .release);
        _ = r;
    }

    fn workerMain(ec: *ExpertCache, tid: usize) void {
        var last_gen: u32 = 0;
        while (true) {
            var cur = ec.gen.load(.acquire);
            var spins: u32 = 0;
            while (cur == last_gen) {
                if (ec.stop.load(.acquire)) return;
                spins += 1;
                if (spins > 400) {
                    futexWait(&ec.gen, last_gen);
                    spins = 0;
                } else {
                    std.atomic.spinLoopHint();
                }
                cur = ec.gen.load(.acquire);
            }
            if (ec.stop.load(.acquire)) return;
            last_gen = cur;
            const r = ec.r_ptr.?;
            while (true) {
                const s = ec.job_state.load(.acquire);
                const g: u32 = @intCast(s >> 32);
                const idx: u32 = @truncate(s);
                if (g != cur or idx == 0xFFFF_FFFF) break;
                const nj = ec.n_jobs.load(.acquire);
                if (idx >= nj) break;
                if (ec.job_state.cmpxchgWeak(s, s + 1, .acq_rel, .acquire) == null) {
                    if (ec.ple_mode.load(.acquire) != 0) {
                        ec.loadOnePle(r, ec.ple_jobs[idx]);
                    } else {
                        ec.loadOneProj(r, ec.miss_jobs[idx], tid);
                    }
                    _ = ec.done_cnt.fetchAdd(1, .release);
                }
            }
        }
    }

    fn init(a: std.mem.Allocator, vk: *anyopaque, cache_mb: usize, mi: u32, d: u32, exp_bits: u8, ts_stride: u32, ts_stride_one: u32, ts_stride_two: u32, ts_has_sidecars: bool, ts_has_bitcos: bool, ts_ents: []const TsEnt, n_one: u32, n_two: u32) !ExpertCache {
        const all_one_plane = ts_stride > 0 and n_two == 0;
        const gate_w: u32 = (mi * (d / 8)) * @as(u32, exp_bits);
        const up_w: u32 = gate_w;
        const down_w: u32 = (d * (mi / 8)) * @as(u32, exp_bits);
        const custom_strides = ts_has_sidecars or ts_has_bitcos;
        const aux_two = if (custom_strides)
            ts_stride_one > 0 and ts_stride_two > 0 and perf_runtime.mostlyOnePlane(n_one, n_two)
        else
            ts_stride > 0 and perf_runtime.mostlyOnePlane(n_one, n_two) and (ts_stride / 2) % 4096 == 0;
        const w_stride: u32 = if (custom_strides)
            (if (aux_two or all_one_plane) ts_stride_one else ts_stride_two)
        else if (aux_two)
            ts_stride / 2
        else if (ts_stride > 0)
            ts_stride
        else
            gate_w + up_w + down_w;
        // All-one-plane pack: every slot is a one-plane record at full stride, spread over W0/W1/W3 like the
        // two-plane pool (three ~2 GB buffers instead of the single ~2 GB W2), and no half-stride pool.
        // Sidecar/BITCOS packs pass exact 1-plane and 2-plane strides so 2-plane sinks do not pay 1-plane padding.
        const w_stride_p1: u32 = if (custom_strides)
            (if (aux_two) ts_stride_two else if (!all_one_plane) ts_stride_one else 0)
        else if (aux_two)
            ts_stride
        else if (ts_stride > 0 and !all_one_plane)
            ts_stride / 2
        else
            0;
        const gate_s: u32 = mi * (d / 16);
        const up_s: u32 = gate_s;
        const down_s: u32 = d * (mi / 16);
        // Ternary slots keep their scales inside the record; b_s stays a token size.
        const s_stride: u32 = if (ts_stride > 0) 256 else gate_s + up_s + down_s;
        const sc_extra: usize = if (ts_has_sidecars) 8 else 0;
        const per_slot: usize = @as(usize, w_stride) + @as(usize, s_stride) + 12 + sc_extra;
        const max_ssbo_bytes: usize = @as(usize, 2040) * 1024 * 1024;
        const max_per_ssbo: u32 = @intCast(max_ssbo_bytes / w_stride);
        const max_slots_p2: u32 = if (ts_stride > 0) max_per_ssbo * 3 else max_per_ssbo * 2;

        // Variable-length full-residency packed pool for BITCOS 1-plane experts:
        // packs every 1-plane expert tightly (4096-byte aligned) across W0/W1/W3 when all 1p + 2p fit in cache_mb.
        var var_plan: ?perf_runtime.TsVarPoolPlan = null;
        if (ts_has_bitcos and (aux_two or all_one_plane) and ts_ents.len > 0) {
            const w2_need: usize = if (n_two > 0) @as(usize, n_two) * @as(usize, w_stride_p1) else 0;
            if (w2_need <= max_ssbo_bytes) {
                const one_sizes = try a.alloc(u32, ts_ents.len);
                defer a.free(one_sizes);
                for (ts_ents, 0..) |te, k| {
                    if (!te.absent and !te.two) {
                        one_sizes[k] = @intCast((te.recBytes() + 4095) & ~@as(usize, 4095));
                    } else {
                        one_sizes[k] = 0;
                    }
                }
                const meta_bytes: usize = (@as(usize, n_one) + @as(usize, n_two)) * (@as(usize, s_stride) + 12 + sc_extra);
                var_plan = try perf_runtime.planVariableOnePlanePool(a, cache_mb * 1024 * 1024, max_ssbo_bytes, w2_need + meta_bytes, one_sizes);
            }
        }
        errdefer if (var_plan) |*vp| vp.deinit(a);

        var slots_p2: u32 = 0;
        var slots_p1: u32 = 0;
        var p2_w0_end: u32 = 0;
        var p2_w1_end: u32 = 0;
        var b_w0: VkBuf = undefined;
        var b_w1: VkBuf = undefined;
        var b_w2: VkBuf = undefined;
        var b_w3: VkBuf = undefined;
        if (var_plan) |vp| {
            slots_p2 = vp.n_one;
            slots_p1 = n_two;
            p2_w0_end = slots_p2;
            p2_w1_end = slots_p2;
            b_w0 = try VkBuf.alloc(vk, vp.w0_bytes);
            b_w1 = try VkBuf.alloc(vk, vp.w1_bytes);
            b_w2 = if (slots_p1 > 0) try VkBuf.alloc(vk, @as(usize, slots_p1) * w_stride_p1) else try VkBuf.alloc(vk, 4096);
            b_w3 = try VkBuf.alloc(vk, vp.w3_bytes);
            std.debug.print("VK_TS_BITCOS full-residency packed pool: {d} 1p ({d} MiB across W0/W1/W3) + {d} 2p ({d} MiB in W2) <= {d} MiB\n", .{
                slots_p2,
                vp.total_one_bytes / (1024 * 1024),
                slots_p1,
                (@as(usize, slots_p1) * @as(usize, w_stride_p1)) / (1024 * 1024),
                cache_mb,
            });
        } else {
            if (aux_two) {
                const max_aux: u32 = @intCast(max_ssbo_bytes / w_stride_p1);
                const pools = perf_runtime.splitMostlyOnePlane(cache_mb * 1024 * 1024, per_slot, @as(usize, w_stride_p1) + s_stride + 12 + sc_extra, n_one, n_two);
                slots_p2 = @min(pools.main, max_slots_p2);
                slots_p1 = @min(pools.aux, max_aux);
            } else if (ts_stride > 0 and w_stride_p1 > 0 and (w_stride_p1 % 4096) == 0) {
                // Split cache_mb into 89% 2-plane full slots (b_w0 + b_w1 + b_w3, hot experts) and
                // 11% 1-plane half slots (b_w2, matching the model's exact 80/20 slot ratio!).
                const total_bytes: usize = cache_mb * 1024 * 1024;
                const p2_target: usize = (total_bytes * 89) / 100;
                const want_p2: u32 = @intCast(@max(@as(usize, 16), p2_target / per_slot));
                slots_p2 = @min(want_p2, max_slots_p2);
                const used_p2: usize = @as(usize, slots_p2) * per_slot;
                const rem_bytes: usize = if (total_bytes > used_p2) total_bytes - used_p2 else 0;
                const max_p1_ssbo: u32 = @min(@as(u32, 2200), @as(u32, @intCast(max_ssbo_bytes / w_stride_p1)));
                const per_slot_p1: usize = @as(usize, w_stride_p1) + @as(usize, s_stride) + 12 + sc_extra;
                const want_p1: u32 = @intCast(@max(@as(usize, 16), rem_bytes / per_slot_p1));
                slots_p1 = @min(want_p1, max_p1_ssbo);
            } else {
                const want_slots: u32 = @intCast(@max(@as(usize, 16), (cache_mb * 1024 * 1024) / per_slot));
                slots_p2 = @min(want_slots, max_slots_p2);
                slots_p1 = 0;
            }
            p2_w0_end = (slots_p2 + 1) / 2;
            p2_w1_end = slots_p2;
            var w3_slots: u32 = 0;
            if (ts_stride > 0 and slots_p2 > max_per_ssbo * 2) {
                const s0: u32 = (slots_p2 + 2) / 3;
                const s1: u32 = (slots_p2 - s0 + 1) / 2;
                p2_w0_end = s0;
                p2_w1_end = s0 + s1;
                w3_slots = slots_p2 - p2_w1_end;
            }
            const w1_slots: u32 = @max(@as(u32, 1), p2_w1_end - p2_w0_end);
            b_w0 = try VkBuf.alloc(vk, @as(usize, p2_w0_end) * w_stride);
            b_w1 = try VkBuf.alloc(vk, @as(usize, w1_slots) * w_stride);
            b_w2 = if (slots_p1 > 0) try VkBuf.alloc(vk, @as(usize, slots_p1) * w_stride_p1) else try VkBuf.alloc(vk, 4096);
            b_w3 = if (w3_slots > 0) try VkBuf.alloc(vk, @as(usize, w3_slots) * w_stride) else try VkBuf.alloc(vk, 4096);
        }
        const slots: u32 = slots_p2 + slots_p1;
        const half_slots: u32 = p2_w0_end;
        const b_s = try VkBuf.alloc(vk, @as(usize, slots) * s_stride);
        const b_gs_gate = try VkBuf.alloc(vk, @as(usize, slots) * 4);
        const b_gs_up = try VkBuf.alloc(vk, @as(usize, slots) * 4);
        const b_gs_down = try VkBuf.alloc(vk, @as(usize, slots) * 4);
        const b_slot_map = try VkBuf.alloc(vk, 257 * 4);
        const b_union = try VkBuf.alloc(vk, 16 * 16);
        const b_union_hit = try VkBuf.alloc(vk, 16 * 16);
        const b_ts_sinfo = try VkBuf.alloc(vk, @as(usize, slots) * 4);
        @memset(b_ts_sinfo.asU32(), 0);
        const b_ts_sc_info = try VkBuf.alloc(vk, if (ts_has_sidecars) @as(usize, slots) * 8 else 16);
        @memset(b_ts_sc_info.asU32(), 0);
        const b_k2s = try VkBuf.alloc(vk, 41 * 256 * 4);
        const k2s_slice = b_k2s.asI32();
        @memset(k2s_slice, -1);
        const slot_key = try a.alloc(i32, slots);
        const lru_prev = try a.alloc(i32, slots);
        const lru_next = try a.alloc(i32, slots);
        @memset(slot_key, -1);
        for (0..slots) |i| {
            lru_prev[i] = if (i == 0) -1 else @intCast(i - 1);
            lru_next[i] = if (i + 1 == slots) -1 else @intCast(i + 1);
        }
        const ple_cache_keys = try a.alloc(u64, PLE_CACHE_SIZE);
        @memset(ple_cache_keys, std.math.maxInt(u64));
        const ple_cache_vals = try a.alloc(u16, PLE_CACHE_SIZE * 128);
        const emb_cache_vals = try a.alloc(u8, EMB_CACHE_SIZE * @as(usize, d) * 2);
        const audit_on: bool = blk_aud: {
            if (std.c.getenv("TF_VK_CACHE_AUDIT")) |ea| {
                const s = std.mem.span(ea);
                if (s.len > 0 and s[0] != '0') break :blk_aud true;
            }
            break :blk_aud false;
        };
        const slot_pending: []std.atomic.Value(u32) = if (audit_on) blk_sp: {
            const sp_arr = try a.alloc(std.atomic.Value(u32), slots);
            for (sp_arr) |*v| v.* = std.atomic.Value(u32).init(0);
            break :blk_sp sp_arr;
        } else &.{};
        return .{
            .slots = slots,
            .half_slots = half_slots,
            .p2_w0_end = p2_w0_end,
            .p2_w1_end = p2_w1_end,
            .slots_p2 = slots_p2,
            .exp_bits = exp_bits,
            .w_stride = w_stride,
            .w_stride_p1 = w_stride_p1,
            .aux_two = aux_two,
            .s_stride = s_stride,
            .gate_w = gate_w,
            .up_w = up_w,
            .down_w = down_w,
            .gate_s = gate_s,
            .up_s = up_s,
            .down_s = down_s,
            .b_w0 = b_w0,
            .b_w1 = b_w1,
            .b_w2 = b_w2,
            .b_w3 = b_w3,
            .b_s = b_s,
            .b_gs_gate = b_gs_gate,
            .b_gs_up = b_gs_up,
            .b_gs_down = b_gs_down,
            .b_slot_map = b_slot_map,
            .b_union = b_union,
            .b_union_hit = b_union_hit,
            .b_k2s = b_k2s,
            .b_ts_sinfo = b_ts_sinfo,
            .b_ts_sc_info = b_ts_sc_info,
            .ts_has_sidecars = ts_has_sidecars,
            .ts_has_bitcos = ts_has_bitcos,
            .ts_var_locs = if (var_plan) |vp| vp.locs else &.{},
            .ts_fixed_slot = if (var_plan) |vp| vp.key_to_fixed_slot else &.{},
            .key_to_slot = k2s_slice,
            .slot_key = slot_key,
            .lru_prev = lru_prev,
            .lru_next = lru_next,
            .lru_head = 0,
            .lru_tail = @intCast(slots - 1),
            .ple_cache_keys = ple_cache_keys,
            .ple_cache_vals = ple_cache_vals,
            .emb_cache_vals = emb_cache_vals,
            .audit_on = audit_on,
            .slot_pending = slot_pending,
        };
    }

    fn deinit(ec: *ExpertCache, a: std.mem.Allocator) void {
        ec.stopWorkers(a);
        ec.printAuditSummary();
        if (ec.ts_var_locs.len > 0) a.free(ec.ts_var_locs);
        if (ec.ts_fixed_slot.len > 0) a.free(ec.ts_fixed_slot);
        if (ec.slot_pending.len > 0) a.free(ec.slot_pending);
        if (ec.ple_cache_keys.len > 0) a.free(ec.ple_cache_keys);
        if (ec.ple_cache_vals.len > 0) a.free(ec.ple_cache_vals);
        if (ec.emb_cache_vals.len > 0) a.free(ec.emb_cache_vals);
        if (ec.ts_dir_fd >= 0 and ec.ts_dir_fd != ec.ts_fd) _ = std.c.close(ec.ts_dir_fd);
        if (ec.ts_fd >= 0) _ = std.c.close(ec.ts_fd);
        ec.ts_fd = -1;
        ec.ts_dir_fd = -1;
        if (ec.ts_ents.len > 0) a.free(ec.ts_ents);
        if (ec.pinned.len > 0) a.free(ec.pinned);
        if (ec.perm_pinned.len > 0) a.free(ec.perm_pinned);
        a.free(ec.slot_key);
        a.free(ec.lru_prev);
        a.free(ec.lru_next);
    }

    inline fn touchLru(ec: *ExpertCache, s: i32) void {
        if (s == ec.lru_head) return;
        const su: usize = @intCast(s);
        const pr = ec.lru_prev[su];
        const nx = ec.lru_next[su];
        if (pr >= 0) ec.lru_next[@intCast(pr)] = nx;
        if (nx >= 0) ec.lru_prev[@intCast(nx)] = pr else ec.lru_tail = pr;
        ec.lru_prev[su] = -1;
        ec.lru_next[su] = ec.lru_head;
        if (ec.lru_head >= 0) ec.lru_prev[@intCast(ec.lru_head)] = s;
        ec.lru_head = s;
    }

    fn evictLru(ec: *ExpertCache, prot: []const i32) i32 {
        var cur = ec.lru_tail;
        while (cur >= 0) {
            const cu: usize = @intCast(cur);
            var is_prot = (ec.pinned.len > 0 and ec.pinned[cu]) or (ec.perm_pinned.len > 0 and ec.perm_pinned[cu]);
            for (prot) |ps| if (ps == cur) {
                is_prot = true;
                break;
            };
            if (!is_prot) {
                ec.touchLru(cur);
                return cur;
            }
            cur = ec.lru_prev[cu];
        }
        for (0..ec.slots) |i| {
            if (!(ec.perm_pinned.len > 0 and ec.perm_pinned[i])) return @intCast(i);
        }
        return 0;
    }

    fn ageHeat(ec: *ExpertCache, layer: usize) void {
        if (!ec.evict_lfu) return;
        if (layer < ec.heat_here) {
            // Keep MTP layer 40 (~150-256 experts, <5.5% of cache) resident on large caches so
            // single-submit GPU-chained MTP hits ~99%+ without flash stalls or second submits.
            const decay_end: usize = if (ec.slots >= 1024) 40 * 256 else ec.heat.len;
            if (ec.slots >= 2048) {
                // Large cache (45%+ of all experts): 63/64 decay (half-life ~44 steps) preserves
                // true Zipf-hot decode experts across long replies and turns without thrashing.
                for (ec.heat[0..decay_end]) |*x| {
                    if (x.* != 0) x.* -= @max(@as(u32, 1), x.* >> 6);
                }
            } else {
                for (ec.heat[0..decay_end]) |*x| {
                    if (x.* != 0) x.* = @intCast((@as(u64, x.*) * 9) / 10);
                }
            }
        }
        ec.heat_here = layer;
    }

    inline fn bumpHeat(ec: *ExpertCache, layer: usize, key: usize) void {
        if (!ec.evict_lfu) return;
        if (layer == 40) {
            if (ec.slots >= 1024) {
                ec.heat[key] = @as(u32, 1) << 30;
            } else {
                ec.heat[key] +|= (4 << 16);
            }
        } else {
            ec.heat[key] +|= (1 << 16);
        }
    }

    fn evictVictim(ec: *ExpertCache, prot: []const i32) i32 {
        if (!ec.evict_lfu) return ec.evictLru(prot);
        return perf_runtime.pickEvictVictimLfu(ec.slots, ec.slot_key, &ec.heat, ec.pinned, ec.perm_pinned, prot, ec.heat_here);
    }

    fn evictVictimForKey(ec: *ExpertCache, key: usize, prot: []const i32) i32 {
        if (ec.ts_fixed_slot.len > 0 and key < ec.ts_fixed_slot.len) {
            const fsl = ec.ts_fixed_slot[key];
            if (fsl >= 0) return fsl;
        }
        if (ec.ts_on and ec.slots_p2 < ec.slots) {
            const is_two = ec.ts_ents[key].two;
            const main_pool = ec.inMainPool(is_two);
            const lo: usize = if (main_pool) 0 else ec.slots_p2;
            const hi: usize = if (main_pool) ec.slots_p2 else ec.slots;
            if (ec.evict_lfu) {
                return perf_runtime.pickEvictVictimLfuRange(lo, hi, ec.slot_key, &ec.heat, ec.pinned, ec.perm_pinned, prot, ec.heat_here);
            }
            var cur = ec.lru_tail;
            while (cur >= 0) {
                const cu: usize = @intCast(cur);
                if (cu >= lo and cu < hi) {
                    var is_prot = (ec.pinned.len > 0 and ec.pinned[cu]) or (ec.perm_pinned.len > 0 and ec.perm_pinned[cu]);
                    for (prot) |ps| if (ps == cur) {
                        is_prot = true;
                        break;
                    };
                    if (!is_prot) {
                        ec.touchLru(cur);
                        return cur;
                    }
                }
                cur = ec.lru_prev[cu];
            }
            return @intCast(lo);
        }
        return ec.evictVictim(prot);
    }

    inline fn enqueueExpertChunks(ec: *ExpertCache, layer: usize, eid: u32, pslot: usize, is_stage: bool, ts_chunks: u8, n_jobs: *usize) void {
        if (ec.ts_on) {
            const nc: u8 = @max(@as(u8, 1), @min(@as(u8, 4), ts_chunks));
            if (ec.audit_on and !is_stage and pslot < ec.slot_pending.len) {
                _ = ec.slot_pending[pslot].fetchAdd(nc, .acq_rel);
            }
            for (0..nc) |ci| {
                ec.miss_jobs[n_jobs.*] = .{
                    .layer = layer,
                    .eid = eid,
                    .pslot = pslot,
                    .proj_idx = @intCast(ci | (@as(usize, nc) << 4)),
                    .chunk_idx = 253,
                    .is_stage = is_stage,
                };
                n_jobs.* += 1;
            }
            return;
        }
        if (ec.q2_pack_buf_fd >= 0 and layer < ec.q2_pack_layers) {
            ec.miss_jobs[n_jobs.*] = .{ .layer = layer, .eid = eid, .pslot = pslot, .proj_idx = 0, .chunk_idx = 254, .is_stage = is_stage };
            n_jobs.* += 1;
            return;
        }
        inline for (0..3) |pidx| {
            for (0..ec.io_chunks) |cidx| {
                ec.miss_jobs[n_jobs.*] = .{ .layer = layer, .eid = eid, .pslot = pslot, .proj_idx = pidx, .chunk_idx = @intCast(cidx), .is_stage = is_stage };
                n_jobs.* += 1;
            }
            ec.miss_jobs[n_jobs.*] = .{ .layer = layer, .eid = eid, .pslot = pslot, .proj_idx = pidx, .chunk_idx = 255, .is_stage = is_stage };
            n_jobs.* += 1;
        }
    }

    inline fn enqueueExpert(ec: *ExpertCache, layer: usize, eid: u32, pslot: usize, is_stage: bool, n_jobs: *usize) void {
        ec.enqueueExpertChunks(layer, eid, pslot, is_stage, 2, n_jobs);
    }

    fn demand8(ec: *ExpertCache, r: *reader_mod.Reader, layer: usize, picks: []const u32) !void {
        if (ec.bg_active) ec.waitBgPrefetch(r);
        ec.ageHeat(layer);
        var protected: [16]i32 = @splat(-1);
        for (picks, 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            const s = ec.key_to_slot[key];
            if (s >= 0) {
                protected[i] = s;
                ec.touchLru(s);
                ec.hits += 1;
            }
        }
        const smap = ec.b_slot_map.asU32();
        var n_jobs: usize = 0;
        for (picks, 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            var pslot = protected[i];
            if (pslot < 0) {
                var st_idx: ?usize = null;
                for (0..ec.stage_count) |si| {
                    if (ec.stage_key[si] == @as(i32, @intCast(key))) {
                        st_idx = si;
                        break;
                    }
                }
                pslot = ec.evictVictimForKey(key, protected[0..picks.len]);
                const psu: usize = @intCast(pslot);
                if (ec.slot_key[psu] >= 0) {
                    ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
                }
                ec.slot_key[psu] = @intCast(key);
                ec.key_to_slot[key] = pslot;
                protected[i] = pslot;
                if (st_idx) |si| {
                    const loc_st = ec.slotLocation(psu);
                    const wbuf = switch (loc_st.buf_id) {
                        0 => ec.b_w0,
                        1 => ec.b_w1,
                        2 => ec.b_w2,
                        3 => ec.b_w3,
                    };
                    const copy_len: usize = if (ec.ts_on) ((ec.ts_ents[key].recBytes() + 4095) & ~@as(usize, 4095)) else loc_st.stride;
                    @memcpy(wbuf.ptr[@as(usize, loc_st.words) * 4 ..][0..copy_len], ec.stage_w[si * ec.maxStride() ..][0..copy_len]);
                    if (ec.ts_on) {
                        const ent_st = ec.ts_ents[key];
                        ec.b_ts_sinfo.asU32()[psu] = perf_runtime.encodeTsSinfo(loc_st, ent_st.two);
                        if (ec.ts_has_sidecars) {
                            const sci = ec.b_ts_sc_info.asU32();
                            sci[psu * 2 + 0] = ent_st.sc_off >> 2;
                            sci[psu * 2 + 1] = @as(u32, ent_st.gu_rank) | (@as(u32, ent_st.dn_rank) << 16);
                        }
                    }
                    @memcpy(ec.b_s.ptr[psu * ec.s_stride ..][0..ec.s_stride], ec.stage_s[si * ec.s_stride ..][0..ec.s_stride]);
                    ec.b_gs_gate.asF32()[psu] = ec.stage_gs[si][0];
                    ec.b_gs_up.asF32()[psu] = ec.stage_gs[si][1];
                    ec.b_gs_down.asF32()[psu] = ec.stage_gs[si][2];
                    ec.stage_key[si] = -1;
                    ec.hits += 1;
                } else {
                    ec.misses += 1;
                    ec.loads += 1;
                    ec.enqueueExpert(layer, eid, psu, false, &n_jobs);
                }
            }
            smap[eid] = @intCast(pslot);
            ec.bumpHeat(layer, key);
            ec.heat_total[key] +|= 1;
        }
        ec.stage_count = 0;
        try ec.runJobs(r, n_jobs);
    }

    fn demandUnionM2(ec: *ExpertCache, r: *reader_mod.Reader, layer: usize, picks0: []const u32, picks1: []const u32) !usize {
        if (ec.bg_active) ec.waitBgPrefetch(r);
        ec.ageHeat(layer);
        var uniq_eids: [16]u32 = undefined;
        var uniq_s0: [16]u32 = @splat(0xffffffff);
        var uniq_s1: [16]u32 = @splat(0xffffffff);
        var n_uniq: usize = 0;
        for (picks0, 0..) |eid, si| {
            uniq_eids[n_uniq] = eid;
            uniq_s0[n_uniq] = @intCast(si);
            n_uniq += 1;
        }
        for (picks1, 0..) |eid, si| {
            var found = false;
            for (uniq_eids[0..n_uniq], 0..) |u, ui| {
                if (u == eid) {
                    uniq_s1[ui] = @intCast(si);
                    found = true;
                    break;
                }
            }
            if (!found) {
                uniq_eids[n_uniq] = eid;
                uniq_s1[n_uniq] = @intCast(si);
                n_uniq += 1;
            }
        }
        var protected: [16]i32 = @splat(-1);
        for (uniq_eids[0..n_uniq], 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            const s = ec.key_to_slot[key];
            if (s >= 0) {
                protected[i] = s;
                ec.touchLru(s);
                ec.hits += 1;
            }
        }
        const smap = ec.b_slot_map.asU32();
        const umap = ec.b_union.asU32();
        var n_jobs: usize = 0;
        var n_miss_est: usize = 0;
        for (0..n_uniq) |i| if (protected[i] < 0) {
            n_miss_est += 1;
        };
        const ts_chunks: u8 = if (n_miss_est == 1) 3 else 2;
        for (uniq_eids[0..n_uniq], 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            var pslot = protected[i];
            if (pslot < 0) {
                pslot = ec.evictVictimForKey(key, protected[0..n_uniq]);
                const psu: usize = @intCast(pslot);
                if (ec.slot_key[psu] >= 0) {
                    ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
                }
                ec.slot_key[psu] = @intCast(key);
                ec.key_to_slot[key] = pslot;
                protected[i] = pslot;
                ec.misses += 1;
                ec.loads += 1;
                ec.enqueueExpertChunks(layer, eid, psu, false, ts_chunks, &n_jobs);
            }
            smap[eid] = @intCast(pslot);
            umap[i * 4 + 0] = @intCast(pslot);
            umap[i * 4 + 1] = uniq_s0[i];
            umap[i * 4 + 2] = uniq_s1[i];
            umap[i * 4 + 3] = 0;
            ec.bumpHeat(layer, key);
            ec.heat_total[key] +|= 1;
        }
        for (0..n_uniq) |i| ec.last_protected_m2[i] = protected[i];
        ec.last_protected_m2_cnt = n_uniq;
        ec.stage_count = 0;
        try ec.runJobs(r, n_jobs);
        return n_uniq;
    }

    const SplitPlan = struct { n_hit: usize, n_miss: usize, n_jobs: usize };

    /// Partition layer's unique experts into hits (b_union_hit) and misses (b_union) without issuing I/O yet,
    /// so the GPU can execute all hit experts + shared expert while CPU threads read misses from flash!
    fn planUnionM2Split(ec: *ExpertCache, layer: usize, picks0: []const u32, picks1: []const u32) SplitPlan {
        ec.ageHeat(layer);
        var uniq_eids: [16]u32 = undefined;
        var uniq_s0: [16]u32 = @splat(0xffffffff);
        var uniq_s1: [16]u32 = @splat(0xffffffff);
        var n_uniq: usize = 0;
        for (picks0, 0..) |eid, si| {
            uniq_eids[n_uniq] = eid;
            uniq_s0[n_uniq] = @intCast(si);
            n_uniq += 1;
        }
        for (picks1, 0..) |eid, si| {
            var found = false;
            for (uniq_eids[0..n_uniq], 0..) |u, ui| {
                if (u == eid) {
                    uniq_s1[ui] = @intCast(si);
                    found = true;
                    break;
                }
            }
            if (!found) {
                uniq_eids[n_uniq] = eid;
                uniq_s1[n_uniq] = @intCast(si);
                n_uniq += 1;
            }
        }
        var protected: [16]i32 = @splat(-1);
        var n_hit: usize = 0;
        var n_miss: usize = 0;
        for (uniq_eids[0..n_uniq], 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            const s = ec.key_to_slot[key];
            if (s >= 0) {
                protected[i] = s;
                ec.touchLru(s);
                ec.hits += 1;
                n_hit += 1;
            } else {
                n_miss += 1;
            }
        }
        const smap = ec.b_slot_map.asU32();
        const u_hit = ec.b_union_hit.asU32();
        const u_miss = ec.b_union.asU32();
        const ts_chunks: u8 = if (n_miss == 1) 4 else 2;
        var n_jobs: usize = 0;
        var hi_i: usize = 0;
        var mi_i: usize = 0;
        for (uniq_eids[0..n_uniq], 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            var pslot = protected[i];
            if (pslot >= 0) {
                smap[eid] = @intCast(pslot);
                u_hit[hi_i * 4 + 0] = @intCast(pslot);
                u_hit[hi_i * 4 + 1] = uniq_s0[i];
                u_hit[hi_i * 4 + 2] = uniq_s1[i];
                u_hit[hi_i * 4 + 3] = 0;
                hi_i += 1;
            } else {
                pslot = ec.evictVictimForKey(key, protected[0..n_uniq]);
                const psu: usize = @intCast(pslot);
                if (ec.slot_key[psu] >= 0) {
                    ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
                }
                ec.slot_key[psu] = @intCast(key);
                ec.key_to_slot[key] = pslot;
                protected[i] = pslot;
                ec.misses += 1;
                ec.loads += 1;
                ec.enqueueExpertChunks(layer, eid, psu, false, ts_chunks, &n_jobs);
                smap[eid] = @intCast(pslot);
                u_miss[mi_i * 4 + 0] = @intCast(pslot);
                u_miss[mi_i * 4 + 1] = uniq_s0[i];
                u_miss[mi_i * 4 + 2] = uniq_s1[i];
                u_miss[mi_i * 4 + 3] = 0;
                mi_i += 1;
            }
            ec.bumpHeat(layer, key);
            ec.heat_total[key] +|= 1;
        }
        for (0..n_uniq) |i| ec.last_protected_m2[i] = protected[i];
        ec.last_protected_m2_cnt = n_uniq;
        ec.stage_count = 0;
        return .{ .n_hit = hi_i, .n_miss = mi_i, .n_jobs = n_jobs };
    }

    const BgOverlapState = struct {
        uniq_eids: [16]u32 = undefined,
        uniq_s0: [16]u32 = @splat(0xffffffff),
        uniq_s1: [16]u32 = @splat(0xffffffff),
        protected: [16]i32 = @splat(-1),
        phase1_mask: u16 = 0,
        n_uniq: usize = 0,
        n_hit: usize = 0,
        n_rem: usize = 0,
    };

    /// Phase 1 when background prefetch is still running: gather already-resident hits into b_union_hit
    /// so cmd_aux can start on the GPU immediately while waitBgPrefetch finishes on the host!
    fn planUnionM2HitsOnly(ec: *ExpertCache, layer: usize, picks0: []const u32, picks1: []const u32) BgOverlapState {
        ec.ageHeat(layer);
        var st: BgOverlapState = .{};
        for (picks0, 0..) |eid, si| {
            st.uniq_eids[st.n_uniq] = eid;
            st.uniq_s0[st.n_uniq] = @intCast(si);
            st.n_uniq += 1;
        }
        for (picks1, 0..) |eid, si| {
            var found = false;
            for (st.uniq_eids[0..st.n_uniq], 0..) |u, ui| {
                if (u == eid) {
                    st.uniq_s1[ui] = @intCast(si);
                    found = true;
                    break;
                }
            }
            if (!found) {
                st.uniq_eids[st.n_uniq] = eid;
                st.uniq_s1[st.n_uniq] = @intCast(si);
                st.n_uniq += 1;
            }
        }
        const smap = ec.b_slot_map.asU32();
        const u_hit = ec.b_union_hit.asU32();
        for (st.uniq_eids[0..st.n_uniq], 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            const s = ec.key_to_slot[key];
            if (s >= 0) {
                st.protected[i] = s;
                st.phase1_mask |= (@as(u16, 1) << @intCast(i));
                ec.touchLru(s);
                ec.hits += 1;
                smap[eid] = @intCast(s);
                u_hit[st.n_hit * 4 + 0] = @intCast(s);
                u_hit[st.n_hit * 4 + 1] = st.uniq_s0[i];
                u_hit[st.n_hit * 4 + 2] = st.uniq_s1[i];
                u_hit[st.n_hit * 4 + 3] = 0;
                st.n_hit += 1;
                if (ec.evict_lfu) ec.heat[key] +|= (if (layer == 40) @as(u32, 4 << 16) else @as(u32, 1 << 16));
                ec.heat_total[key] +|= 1;
            } else {
                st.n_rem += 1;
            }
        }
        if (st.n_rem == 0) {
            for (0..st.n_uniq) |i| ec.last_protected_m2[i] = st.protected[i];
            ec.last_protected_m2_cnt = st.n_uniq;
            ec.stage_count = 0;
        }
        return st;
    }

    /// Phase 2 after waitBgPrefetch completes: any experts just loaded by background prefetch become hits
    /// (zero UFS I/O!) and only true misses enqueue runJobs, all emitted into b_union for the main cmd!
    fn planUnionM2FinishMisses(ec: *ExpertCache, layer: usize, st: *BgOverlapState) SplitPlan {
        var n_true_miss: usize = 0;
        for (st.uniq_eids[0..st.n_uniq], 0..) |eid, i| {
            if ((st.phase1_mask & (@as(u16, 1) << @intCast(i))) != 0) continue;
            const key: usize = layer * 256 + eid;
            const s = ec.key_to_slot[key];
            if (s >= 0) {
                st.protected[i] = s;
                ec.touchLru(s);
                ec.hits += 1;
            } else {
                n_true_miss += 1;
            }
        }
        const smap = ec.b_slot_map.asU32();
        const u_miss = ec.b_union.asU32();
        const ts_chunks: u8 = if (n_true_miss == 1) 4 else 2;
        var n_jobs: usize = 0;
        var mi_i: usize = 0;
        for (st.uniq_eids[0..st.n_uniq], 0..) |eid, i| {
            if ((st.phase1_mask & (@as(u16, 1) << @intCast(i))) != 0) continue;
            const key: usize = layer * 256 + eid;
            var pslot = st.protected[i];
            if (pslot < 0) {
                pslot = ec.evictVictimForKey(key, st.protected[0..st.n_uniq]);
                const psu: usize = @intCast(pslot);
                if (ec.slot_key[psu] >= 0) {
                    ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
                }
                ec.slot_key[psu] = @intCast(key);
                ec.key_to_slot[key] = pslot;
                st.protected[i] = pslot;
                ec.misses += 1;
                ec.loads += 1;
                ec.enqueueExpertChunks(layer, eid, psu, false, ts_chunks, &n_jobs);
            }
            smap[eid] = @intCast(pslot);
            u_miss[mi_i * 4 + 0] = @intCast(pslot);
            u_miss[mi_i * 4 + 1] = st.uniq_s0[i];
            u_miss[mi_i * 4 + 2] = st.uniq_s1[i];
            u_miss[mi_i * 4 + 3] = 0;
            mi_i += 1;
            ec.bumpHeat(layer, key);
            ec.heat_total[key] +|= 1;
        }
        for (0..st.n_uniq) |i| ec.last_protected_m2[i] = st.protected[i];
        ec.last_protected_m2_cnt = st.n_uniq;
        ec.stage_count = 0;
        return .{ .n_hit = st.n_hit, .n_miss = mi_i, .n_jobs = n_jobs };
    }

    /// Partition M <= 4 tokens' unique experts into hit tiles (b_tiles_hit, b_pairs_hit) and miss tiles
    /// (b_tiles_miss, b_pairs_miss) for batched ternary MoE (moe_ptq_*_mb) with Hit-First Async Overlap!
    fn planUnionMbSplit(
        ec: *ExpertCache,
        layer: usize,
        picks_all: []const u32,
        n_tok: u32,
        tk: u32,
        pick_stride_u32: usize,
        b_tiles_hit: VkBuf,
        b_pairs_hit: VkBuf,
        b_tiles_miss: VkBuf,
        b_pairs_miss: VkBuf,
    ) SplitPlan {
        ec.ageHeat(layer);
        var uniq_eids: [32]u32 = undefined;
        var uniq_cnt: [32]u8 = @splat(0);
        var uniq_tok: [32][4]u32 = undefined;
        var uniq_row: [32][4]u32 = undefined;
        var n_uniq: usize = 0;

        for (0..n_tok) |t| {
            const pb = t * pick_stride_u32;
            for (0..tk) |si| {
                const eid = picks_all[pb + si];
                const out_row: u32 = @intCast(t * tk + si);
                var found: ?usize = null;
                for (0..n_uniq) |ui| {
                    if (uniq_eids[ui] == eid) {
                        found = ui;
                        break;
                    }
                }
                const ui = found orelse blk: {
                    const idx = n_uniq;
                    uniq_eids[idx] = eid;
                    uniq_cnt[idx] = 0;
                    n_uniq += 1;
                    break :blk idx;
                };
                const c_idx = uniq_cnt[ui];
                if (c_idx < 4) {
                    uniq_tok[ui][c_idx] = @intCast(t);
                    uniq_row[ui][c_idx] = out_row;
                    uniq_cnt[ui] = c_idx + 1;
                }
            }
        }

        var protected: [32]i32 = @splat(-1);
        var n_miss: usize = 0;
        for (uniq_eids[0..n_uniq], 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            const s = ec.key_to_slot[key];
            if (s >= 0) {
                protected[i] = s;
                ec.touchLru(s);
                ec.hits += 1;
            } else {
                n_miss += 1;
            }
        }

        const smap = ec.b_slot_map.asU32();
        const th = b_tiles_hit.asU32();
        const ph = b_pairs_hit.asU32();
        const tm = b_tiles_miss.asU32();
        const pm = b_pairs_miss.asU32();
        const ts_chunks: u8 = if (n_miss == 1) 4 else 2;
        var n_jobs: usize = 0;
        var h_tiles: usize = 0;
        var h_pairs: usize = 0;
        var m_tiles: usize = 0;
        var m_pairs: usize = 0;

        for (uniq_eids[0..n_uniq], 0..) |eid, i| {
            const key: usize = layer * 256 + eid;
            var pslot = protected[i];
            const cnt: usize = uniq_cnt[i];
            if (pslot >= 0) {
                smap[eid] = @intCast(pslot);
                th[h_tiles * 4 + 0] = @intCast(pslot);
                th[h_tiles * 4 + 1] = @intCast(h_pairs);
                th[h_tiles * 4 + 2] = @intCast(cnt);
                th[h_tiles * 4 + 3] = 0;
                for (0..cnt) |ci| {
                    ph[(h_pairs + ci) * 2 + 0] = uniq_tok[i][ci];
                    ph[(h_pairs + ci) * 2 + 1] = uniq_row[i][ci];
                }
                h_tiles += 1;
                h_pairs += cnt;
            } else {
                pslot = ec.evictVictimForKey(key, protected[0..n_uniq]);
                const psu: usize = @intCast(pslot);
                if (ec.slot_key[psu] >= 0) {
                    ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
                }
                ec.slot_key[psu] = @intCast(key);
                ec.key_to_slot[key] = pslot;
                protected[i] = pslot;
                ec.misses += 1;
                ec.loads += 1;
                ec.enqueueExpertChunks(layer, eid, psu, false, ts_chunks, &n_jobs);
                smap[eid] = @intCast(pslot);
                tm[m_tiles * 4 + 0] = @intCast(pslot);
                tm[m_tiles * 4 + 1] = @intCast(m_pairs);
                tm[m_tiles * 4 + 2] = @intCast(cnt);
                tm[m_tiles * 4 + 3] = 0;
                for (0..cnt) |ci| {
                    pm[(m_pairs + ci) * 2 + 0] = uniq_tok[i][ci];
                    pm[(m_pairs + ci) * 2 + 1] = uniq_row[i][ci];
                }
                m_tiles += 1;
                m_pairs += cnt;
            }
            if (ec.evict_lfu) ec.heat[key] +|= @as(u32, @intCast(cnt)) << 16;
            ec.heat_total[key] +|= cnt;
        }
        ec.last_protected_m2_cnt = 0;
        ec.stage_count = 0;
        return .{ .n_hit = h_tiles, .n_miss = m_tiles, .n_jobs = n_jobs };
    }

    // Chunked prefill: makes every expert in `eids` (one layer, unique ids) resident at the same time and
    // pins its slot until unpin(). `counts[eid]` is how many tokens of the chunk picked it (heat only).
    // Reads go out in batches that fit miss_jobs, so one call can load the whole layer union.
    fn demandChunk(ec: *ExpertCache, r: *reader_mod.Reader, layer: usize, eids: []const u32, counts: []const u16, pin_list: []i32) !usize {
        if (ec.bg_active) ec.waitBgPrefetch(r);
        ec.ageHeat(layer);
        ec.stage_count = 0;
        var n_pin: usize = 0;
        errdefer ec.unpin(pin_list[0..n_pin]);
        for (eids) |eid| {
            const key: usize = layer * 256 + eid;
            const s = ec.key_to_slot[key];
            if (s >= 0) {
                ec.pinned[@intCast(s)] = true;
                pin_list[n_pin] = s;
                n_pin += 1;
                ec.touchLru(s);
                ec.hits += 1;
            }
        }
        const per_exp: usize = if (ec.ts_on) 2 else if (ec.q2_pack_buf_fd >= 0 and layer < ec.q2_pack_layers) 1 else 3 * (ec.io_chunks + 1);
        const max_batch: usize = ec.miss_jobs.len / per_exp;
        var n_jobs: usize = 0;
        var in_batch: usize = 0;
        for (eids) |eid| {
            const key: usize = layer * 256 + eid;
            // Cap prefill heat boost so prompt-only experts don't evict hot decode working set on multi-turn chats.
            if (ec.evict_lfu) ec.heat[key] +|= @as(u32, @min(counts[eid], @as(u16, 2))) << 14;
            ec.heat_total[key] +|= counts[eid];
            if (ec.key_to_slot[key] >= 0) continue;
            const pslot = ec.evictVictimForKey(key, &.{});
            const psu: usize = @intCast(pslot);
            if (ec.pinned[psu] or (ec.perm_pinned.len > 0 and ec.perm_pinned[psu])) return error.ExpertCacheTooSmall;
            if (ec.slot_key[psu] >= 0) {
                ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
            }
            ec.slot_key[psu] = @intCast(key);
            ec.key_to_slot[key] = pslot;
            ec.pinned[psu] = true;
            pin_list[n_pin] = pslot;
            n_pin += 1;
            ec.misses += 1;
            ec.loads += 1;
            ec.enqueueExpert(layer, eid, psu, false, &n_jobs);
            in_batch += 1;
            if (in_batch == max_batch) {
                try ec.runJobs(r, n_jobs);
                n_jobs = 0;
                in_batch = 0;
            }
        }
        try ec.runJobs(r, n_jobs);
        return n_pin;
    }

    fn unpin(ec: *ExpertCache, pin_list: []const i32) void {
        for (pin_list) |s| ec.pinned[@intCast(s)] = false;
    }

    fn finishBgPrefetch(ec: *ExpertCache) void {
        if (!ec.bg_active) return;
        ec.job_state.store((@as(u64, ec.bg_gen) << 32) | 0xFFFF_FFFF, .release);
        const ok = (ec.io_err.load(.acquire) == 0);
        if (ok) {
            for (0..ec.bg_pf_cnt) |i| {
                const key = ec.bg_pf_keys[i];
                const pslot = ec.bg_pf_slots[i];
                const psu: usize = @intCast(pslot);
                ec.slot_key[psu] = @intCast(key);
                ec.key_to_slot[key] = pslot;
                ec.touchLru(pslot);
                if (ec.evict_lfu) ec.heat[key] +|= (1 << 14);
            }
        }
        ec.bg_active = false;
        ec.bg_pf_cnt = 0;
        ec.bg_n_jobs = 0;
    }

    fn waitBgPrefetch(ec: *ExpertCache, r: *reader_mod.Reader) void {
        if (!ec.bg_active) return;
        const g = ec.bg_gen;
        const nj32: u32 = @intCast(ec.bg_n_jobs);
        while (true) {
            const s = ec.job_state.load(.acquire);
            const sg: u32 = @intCast(s >> 32);
            const idx: u32 = @truncate(s);
            if (sg != g or idx >= nj32) break;
            if (ec.job_state.cmpxchgWeak(s, s + 1, .acq_rel, .acquire) == null) {
                ec.loadOneProj(r, ec.miss_jobs[idx], 0);
                _ = ec.done_cnt.fetchAdd(1, .release);
            }
        }
        while (ec.done_cnt.load(.acquire) < ec.bg_n_jobs) {
            std.atomic.spinLoopHint();
        }
        ec.finishBgPrefetch();
    }

    fn pollBgPrefetch(ec: *ExpertCache) bool {
        if (!ec.bg_active) return false;
        if (ec.done_cnt.load(.acquire) >= ec.bg_n_jobs) {
            ec.finishBgPrefetch();
            return false;
        }
        return true;
    }

    const PrefetchPlan = struct {
        pf_eids: [8]u32 = undefined,
        pf_slots: [8]i32 = undefined,
        n_enq: usize = 0,
        has_shared: bool = false,
    };

    /// Pure read-only prefetch planner: selects up to max_pf missing experts for `next_layer`
    /// that pass `pf_guard`, returning exact count + whether any shared-token pick missed.
    fn planPrefetchNextM2(ec: *ExpertCache, next_layer: usize, pf0: []const u32, pf1: []const u32, max_pf: usize, pf_guard: bool, shared_only: bool) PrefetchPlan {
        var out: PrefetchPlan = .{};
        if (max_pf == 0) return out;
        if (ec.bg_active) {
            if (ec.pollBgPrefetch()) return out;
        }
        var pf_prot: [32]i32 = @splat(-1);
        var pcnt: usize = ec.last_protected_m2_cnt;
        for (0..pcnt) |i| pf_prot[i] = ec.last_protected_m2[i];
        var cands: [16]u32 = undefined;
        var nc: usize = 0;
        for (pf0) |e0| {
            for (pf1) |e1| {
                if (e0 == e1 and nc < 16) {
                    var dup = false;
                    for (cands[0..nc]) |c0| {
                        if (c0 == e0) { dup = true; break; }
                    }
                    if (!dup) {
                        cands[nc] = e0;
                        nc += 1;
                    }
                    break;
                }
            }
        }
        const n_shared = nc;
        if (!shared_only) {
            const mlen = @max(pf0.len, pf1.len);
            for (0..mlen) |i| {
                if (i < pf0.len and nc < 16) {
                    var dup = false;
                    for (cands[0..nc]) |c0| {
                        if (c0 == pf0[i]) { dup = true; break; }
                    }
                    if (!dup) {
                        cands[nc] = pf0[i];
                        nc += 1;
                    }
                }
                if (i < pf1.len and nc < 16) {
                    var dup = false;
                    for (cands[0..nc]) |c0| {
                        if (c0 == pf1[i]) { dup = true; break; }
                    }
                    if (!dup) {
                        cands[nc] = pf1[i];
                        nc += 1;
                    }
                }
            }
        }
        var sel_eids: [8]u32 = undefined;
        var sel_shared: [8]bool = @splat(false);
        var n_sel: usize = 0;
        const cap_pf = @min(max_pf, 8);
        for (cands[0..nc], 0..) |eid, ci| {
            if (n_sel >= cap_pf or eid >= 256) break;
            const key: usize = next_layer * 256 + eid;
            if (ec.ts_on and ec.ts_ents[key].absent) continue;
            if (ec.key_to_slot[key] >= 0) continue;
            sel_eids[n_sel] = eid;
            sel_shared[n_sel] = (ci < n_shared);
            n_sel += 1;
        }
        if (n_sel == 0) return out;

        // Pick victims first; when pf_guard is on, never evict a hot active expert (heat >= 1<<16)
        // for a low-confidence single-token prefetch guess (<45% accurate), preventing warm-cache thrashing!
        for (sel_eids[0..n_sel], 0..) |eid, si| {
            const key: usize = next_layer * 256 + eid;
            const pslot = ec.evictVictimForKey(key, pf_prot[0..pcnt]);
            const psu: usize = @intCast(pslot);
            if (pf_guard and !sel_shared[si] and ec.evict_lfu and ec.slot_key[psu] >= 0) {
                const vheat = ec.heat[@intCast(ec.slot_key[psu])];
                if (vheat >= (@as(u32, 1) << 16)) continue;
            }
            out.pf_eids[out.n_enq] = eid;
            out.pf_slots[out.n_enq] = pslot;
            if (sel_shared[si]) out.has_shared = true;
            out.n_enq += 1;
            if (pcnt < 32) {
                pf_prot[pcnt] = pslot;
                pcnt += 1;
            }
        }
        return out;
    }

    /// Launch non-blocking background flash reads for a pre-validated PrefetchPlan.
    /// Returns immediately (~2 us) without blocking the main thread or GPU wait!
    fn launchPrefetchPlan(ec: *ExpertCache, r: *reader_mod.Reader, next_layer: usize, plan: *const PrefetchPlan, async_bg: bool) void {
        if (plan.n_enq == 0) return;
        const n_enq = plan.n_enq;
        const ts_chunks: u8 = if (n_enq == 1) 3 else 2;
        var n_jobs: usize = 0;
        const use_async = async_bg and ec.n_bg > 0;
        for (0..n_enq) |si| {
            const eid = plan.pf_eids[si];
            const pslot = plan.pf_slots[si];
            const key: usize = next_layer * 256 + eid;
            const psu: usize = @intCast(pslot);
            if (ec.slot_key[psu] >= 0) {
                ec.key_to_slot[@intCast(ec.slot_key[psu])] = -1;
            }
            // Keep slot unpublished until all pread chunks finish so GPU/chaining can never observe partial data.
            ec.slot_key[psu] = -1;
            if (use_async) {
                ec.bg_pf_keys[si] = key;
                ec.bg_pf_slots[si] = pslot;
            }
            ec.enqueueExpertChunks(next_layer, eid, psu, false, ts_chunks, &n_jobs);
            ec.loads += 1;
        }
        if (use_async) {
            ec.io_err.store(0, .release);
            ec.cur_gen +%= 1;
            if (ec.cur_gen == 0) ec.cur_gen = 1;
            const g = ec.cur_gen;
            ec.bg_gen = g;
            ec.bg_n_jobs = n_jobs;
            ec.bg_pf_cnt = n_enq;
            ec.bg_active = true;
            ec.n_jobs.store(@intCast(n_jobs), .release);
            ec.done_cnt.store(0, .release);
            ec.job_state.store((@as(u64, g) << 32) | 0, .release);
            ec.gen.store(g, .release);
            futexWakeAll(&ec.gen);
        } else {
            if (ec.runJobs(r, n_jobs)) |_| {
                for (0..n_enq) |si| {
                    const eid = plan.pf_eids[si];
                    const pslot = plan.pf_slots[si];
                    const key: usize = next_layer * 256 + eid;
                    const psu: usize = @intCast(pslot);
                    ec.slot_key[psu] = @intCast(key);
                    ec.key_to_slot[key] = pslot;
                    ec.touchLru(pslot);
                    if (ec.evict_lfu) ec.heat[key] +|= (1 << 14);
                }
            } else |_| {}
        }
    }

    const AuditSnap = struct {
        slots: [16]u32 = @splat(0),
        sinfos: [16]u32 = @splat(0),
        n: usize = 0,
    };

    fn auditValidateSlot(ec: *ExpertCache, layer: usize, slot: u32, info: u32, tag: []const u8) void {
        ec.audit_checks += 1;
        if (slot >= ec.slots) {
            ec.audit_pool_mismatches += 1;
            if (ec.audit_logged < 64) {
                ec.audit_logged += 1;
                std.debug.print("VK_CACHE_AUDIT OOB_SLOT tag={s} layer={d} slot={d}/{d}\n", .{ tag, layer, slot, ec.slots });
            }
            return;
        }
        const pend = if (slot < ec.slot_pending.len) ec.slot_pending[slot].load(.acquire) else 0;
        if (pend != 0) {
            ec.audit_pending_hits += 1;
            if (ec.audit_logged < 64) {
                ec.audit_logged += 1;
                std.debug.print("VK_CACHE_AUDIT PENDING_AT_SUBMIT tag={s} layer={d} slot={d} pending={d} sinfo=0x{x}\n", .{ tag, layer, slot, pend, info });
            }
        }
        if (ec.bg_active) {
            for (0..ec.bg_pf_cnt) |bi| {
                if (ec.bg_pf_slots[bi] == @as(i32, @intCast(slot))) {
                    ec.audit_overlap_hits += 1;
                    if (ec.audit_logged < 64) {
                        ec.audit_logged += 1;
                        std.debug.print("VK_CACHE_AUDIT BG_OVERLAP tag={s} layer={d} slot={d} bg_key={d}\n", .{ tag, layer, slot, ec.bg_pf_keys[bi] });
                    }
                    break;
                }
            }
        }
        if (ec.ts_on) {
            const sk = ec.slot_key[slot];
            if (sk < 0) {
                ec.audit_pool_mismatches += 1;
                if (ec.audit_logged < 64) {
                    ec.audit_logged += 1;
                    std.debug.print("VK_CACHE_AUDIT UNPUBLISHED_SLOT tag={s} layer={d} slot={d} sinfo=0x{x}\n", .{ tag, layer, slot, info });
                }
                return;
            }
            const ku: usize = @intCast(sk);
            const ent = ec.ts_ents[ku];
            const loc = ec.slotLocation(slot);
            const want_info = perf_runtime.encodeTsSinfo(loc, ent.two);
            const want_main = ec.inMainPool(ent.two);
            const in_main = (ec.slots_p2 == ec.slots) or (slot < ec.slots_p2);
            const sc_bad = if (ec.ts_has_sidecars) blk_sc: {
                const sci = ec.b_ts_sc_info.asU32();
                const want_off: u32 = ent.sc_off >> 2;
                const want_ranks: u32 = @as(u32, ent.gu_rank) | (@as(u32, ent.dn_rank) << 16);
                break :blk_sc sci[slot * 2 + 0] != want_off or sci[slot * 2 + 1] != want_ranks;
            } else false;
            if (ent.absent or info != want_info or want_main != in_main or sc_bad) {
                ec.audit_pool_mismatches += 1;
                if (ec.audit_logged < 64) {
                    ec.audit_logged += 1;
                    std.debug.print("VK_CACHE_AUDIT SINFO_OR_POOL_MISMATCH tag={s} layer={d} slot={d} key={d} absent={} two={} sc_bad={} got=0x{x} want=0x{x}\n", .{
                        tag, layer, slot, ku, ent.absent, ent.two, sc_bad, info, want_info,
                    });
                }
            }
        }
    }

    fn auditSnapshotUnion(ec: *ExpertCache, layer: usize, um: []const u32, n: usize, tag: []const u8) AuditSnap {
        var snap: AuditSnap = .{ .n = @min(n, 16) };
        const sinfo_all = ec.b_ts_sinfo.asU32();
        for (0..snap.n) |i| {
            const slot = um[i * 4];
            const info = if (slot < ec.slots) sinfo_all[slot] else 0;
            snap.slots[i] = slot;
            snap.sinfos[i] = info;
            ec.auditValidateSlot(layer, slot, info, tag);
        }
        return snap;
    }

    fn auditCheckDisjoint(ec: *ExpertCache, layer: usize, hit_um: []const u32, n_hit: usize, miss_um: []const u32, n_miss: usize) void {
        const nh = @min(n_hit, 16);
        const nm = @min(n_miss, 16);
        for (0..nh) |hi| {
            const hs = hit_um[hi * 4];
            for (0..nm) |mi| {
                if (hs == miss_um[mi * 4]) {
                    ec.audit_overlap_hits += 1;
                    if (ec.audit_logged < 64) {
                        ec.audit_logged += 1;
                        std.debug.print("VK_CACHE_AUDIT HIT_MISS_OVERLAP layer={d} slot={d}\n", .{ layer, hs });
                    }
                }
            }
        }
    }

    fn auditVerifySnapshot(ec: *ExpertCache, layer: usize, snap: *const AuditSnap, tag: []const u8) void {
        const sinfo_all = ec.b_ts_sinfo.asU32();
        for (0..snap.n) |i| {
            const slot = snap.slots[i];
            if (slot >= ec.slots) continue;
            const now_info = sinfo_all[slot];
            if (now_info != snap.sinfos[i]) {
                ec.audit_sinfo_changes += 1;
                if (ec.audit_logged < 64) {
                    ec.audit_logged += 1;
                    std.debug.print("VK_CACHE_AUDIT SINFO_CHANGED tag={s} layer={d} slot={d} before=0x{x} after=0x{x}\n", .{
                        tag, layer, slot, snap.sinfos[i], now_info,
                    });
                }
            }
            const pend = if (slot < ec.slot_pending.len) ec.slot_pending[slot].load(.acquire) else 0;
            if (pend != 0) {
                ec.audit_pending_hits += 1;
                if (ec.audit_logged < 64) {
                    ec.audit_logged += 1;
                    std.debug.print("VK_CACHE_AUDIT PENDING_AFTER_WAIT tag={s} layer={d} slot={d} pending={d}\n", .{ tag, layer, slot, pend });
                }
            }
        }
    }

    fn printAuditSummary(ec: *const ExpertCache) void {
        if (!ec.audit_on) return;
        std.debug.print("VK_CACHE_AUDIT summary checks={d} pending={d} sinfo_changed={d} pool_mismatch={d} overlap={d}\n", .{
            ec.audit_checks,
            ec.audit_pending_hits,
            ec.audit_sinfo_changes,
            ec.audit_pool_mismatches,
            ec.audit_overlap_hits,
        });
    }

    fn auditCheckChained(ec: *ExpertCache, base_layer: usize, n_chained: u32, ind: []const u32, uchain: []const u32) void {
        const sinfo_all = ec.b_ts_sinfo.asU32();
        for (0..n_chained) |ci| {
            const ok_u = ind[ci * 160 + 76];
            if (ok_u == 0) break;
            const Lc = base_layer + 1 + ci;
            const ubase = ci * 16 * 4;
            for (0..@min(ok_u, 16)) |ui| {
                const slot = uchain[ubase + ui * 4];
                const info = if (slot < ec.slots) sinfo_all[slot] else 0;
                ec.auditValidateSlot(Lc, slot, info, "chain");
            }
        }
    }

    fn runJobs(ec: *ExpertCache, r: *reader_mod.Reader, n_jobs: usize) !void {
        if (ec.bg_active) ec.waitBgPrefetch(r);
        if (n_jobs == 0) return;
        ec.io_err.store(0, .release);
        if (ec.n_bg == 0 or n_jobs == 1) {
            for (0..n_jobs) |i| ec.loadOneProj(r, ec.miss_jobs[i], 0);
            if (ec.io_err.load(.acquire) != 0) return error.ExpertReadFailed;
            return;
        }
        const nj32: u32 = @intCast(n_jobs);
        ec.cur_gen +%= 1;
        if (ec.cur_gen == 0) ec.cur_gen = 1;
        const g = ec.cur_gen;
        ec.n_jobs.store(nj32, .release);
        ec.done_cnt.store(0, .release);
        ec.job_state.store((@as(u64, g) << 32) | 0, .release);
        ec.gen.store(g, .release);
        futexWakeAll(&ec.gen);
        while (true) {
            const s = ec.job_state.load(.acquire);
            const sg: u32 = @intCast(s >> 32);
            const idx: u32 = @truncate(s);
            if (sg != g or idx >= nj32) break;
            if (ec.job_state.cmpxchgWeak(s, s + 1, .acq_rel, .acquire) == null) {
                ec.loadOneProj(r, ec.miss_jobs[idx], 0);
                _ = ec.done_cnt.fetchAdd(1, .release);
            }
        }
        while (ec.done_cnt.load(.acquire) < n_jobs) {
            std.atomic.spinLoopHint();
        }
        ec.job_state.store((@as(u64, g) << 32) | 0xFFFF_FFFF, .release);
        if (ec.io_err.load(.acquire) != 0) return error.ExpertReadFailed;
    }

    inline fn pleCacheSlot(pid: usize) usize {
        return (@as(u64, pid) *% 0x9e3779b97f4a7c15) >> (64 - 14);
    }

    fn loadOnePle(ec: *ExpertCache, r: *reader_mod.Reader, j: PleJob) void {
        const dst = j.dst[0..j.head_w];
        lookupPleRow(r, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding", j.pid, dst, j.info) catch {
            ec.io_err.store(1, .release);
            return;
        };
        if (j.cache_idx < PLE_CACHE_SIZE and ec.ple_cache_vals.len >= PLE_CACHE_SIZE * 128 and j.head_w <= 128) {
            @memcpy(ec.ple_cache_vals[j.cache_idx * 128 ..][0..j.head_w], dst);
            ec.ple_cache_keys[j.cache_idx] = j.pid;
        }
    }

    /// Cached + 8-thread parallel Layer-1 PLE lookup for a token pair (32 rows).
    /// Hits copy from 4 MB in-process cache in ~50 ns; cold misses run at UFS queue depth 8 across worker threads!
    fn lookupPlePairCached(
        ec: *ExpertCache,
        r: *reader_mod.Reader,
        ple_ids0: []const usize,
        ple_ids1: []const usize,
        ple_dst0: []u16,
        ple_dst1: []u16,
        head_w: usize,
        info: ple_decode.PleInfo,
    ) !void {
        var n_miss: usize = 0;
        const can_cache = (ec.ple_cache_keys.len == PLE_CACHE_SIZE and ec.ple_cache_vals.len >= PLE_CACHE_SIZE * 128 and head_w <= 128);
        const addRow = struct {
            fn f(cache: *ExpertCache, pid: usize, dst: []u16, hw: usize, pinfo: ple_decode.PleInfo, cc: bool, nm: *usize) void {
                if (cc) {
                    const ci = pleCacheSlot(pid);
                    if (cache.ple_cache_keys[ci] == pid) {
                        @memcpy(dst, cache.ple_cache_vals[ci * 128 ..][0..hw]);
                        return;
                    }
                    // Deduplicate cache_idx within the same batch so two threads never write the same slot.
                    var write_ci: usize = ci;
                    for (0..nm.*) |prev| {
                        if (cache.ple_jobs[prev].cache_idx == ci) {
                            write_ci = std.math.maxInt(usize);
                            break;
                        }
                    }
                    cache.ple_jobs[nm.*] = .{ .pid = pid, .dst = dst.ptr, .head_w = hw, .cache_idx = write_ci, .info = pinfo };
                    nm.* += 1;
                } else {
                    cache.ple_jobs[nm.*] = .{ .pid = pid, .dst = dst.ptr, .head_w = hw, .cache_idx = std.math.maxInt(usize), .info = pinfo };
                    nm.* += 1;
                }
            }
        }.f;
        for (ple_ids0, 0..) |pid, j| addRow(ec, pid, ple_dst0[j * head_w ..][0..head_w], head_w, info, can_cache, &n_miss);
        for (ple_ids1, 0..) |pid, j| addRow(ec, pid, ple_dst1[j * head_w ..][0..head_w], head_w, info, can_cache, &n_miss);
        if (n_miss == 0) return;

        if (ec.bg_active) ec.waitBgPrefetch(r);
        ec.io_err.store(0, .release);
        if (ec.n_bg == 0 or n_miss == 1) {
            for (0..n_miss) |i| ec.loadOnePle(r, ec.ple_jobs[i]);
            if (ec.io_err.load(.acquire) != 0) return error.ExpertReadFailed;
            return;
        }
        const nj32: u32 = @intCast(n_miss);
        ec.cur_gen +%= 1;
        if (ec.cur_gen == 0) ec.cur_gen = 1;
        const g = ec.cur_gen;
        ec.ple_mode.store(1, .release);
        ec.n_jobs.store(nj32, .release);
        ec.done_cnt.store(0, .release);
        ec.job_state.store((@as(u64, g) << 32) | 0, .release);
        ec.gen.store(g, .release);
        futexWakeAll(&ec.gen);
        while (true) {
            const s = ec.job_state.load(.acquire);
            const sg: u32 = @intCast(s >> 32);
            const idx: u32 = @truncate(s);
            if (sg != g or idx >= nj32) break;
            if (ec.job_state.cmpxchgWeak(s, s + 1, .acq_rel, .acquire) == null) {
                ec.loadOnePle(r, ec.ple_jobs[idx]);
                _ = ec.done_cnt.fetchAdd(1, .release);
            }
        }
        while (ec.done_cnt.load(.acquire) < n_miss) {
            std.atomic.spinLoopHint();
        }
        ec.job_state.store((@as(u64, g) << 32) | 0xFFFF_FFFF, .release);
        ec.ple_mode.store(0, .release);
        if (ec.io_err.load(.acquire) != 0) return error.ExpertReadFailed;
    }

    fn lookupEmbCached(ec: *ExpertCache, r: *reader_mod.Reader, tok: u32, d_bytes: usize, fallback_buf: []u8) ![]const u8 {
        if (ec.emb_cache_vals.len >= EMB_CACHE_SIZE * d_bytes) {
            const idx: usize = (@as(u64, tok) *% 0x9e3779b97f4a7c15) >> (64 - 10);
            const slot = ec.emb_cache_vals[idx * d_bytes ..][0..d_bytes];
            if (ec.emb_cache_keys[idx] == tok) return slot;
            const raw = try tensor_bytes.slice(r, "model.language_model.embed_tokens.weight", @as(usize, tok) * d_bytes, d_bytes, slot);
            if (raw.ptr != slot.ptr) @memcpy(slot, raw);
            ec.emb_cache_keys[idx] = tok;
            return slot;
        }
        return try tensor_bytes.slice(r, "model.language_model.embed_tokens.weight", @as(usize, tok) * d_bytes, d_bytes, fallback_buf);
    }

    fn prefetchStaging(ec: *ExpertCache, r: *reader_mod.Reader, next_layer: usize, pred_picks: []const u32, max_st: usize) void {
        ec.stage_count = 0;
        if (max_st == 0) return;
        const cap = @min(max_st, max_stage_slots);
        var n_jobs: usize = 0;
        for (pred_picks) |eid| {
            if (ec.stage_count >= cap) break;
            if (eid >= 256) continue;
            const key: usize = next_layer * 256 + eid;
            if (ec.key_to_slot[key] >= 0) continue;
            var dup = false;
            for (0..ec.stage_count) |si| if (ec.stage_key[si] == @as(i32, @intCast(key))) {
                dup = true;
                break;
            };
            if (dup) continue;
            const si = ec.stage_count;
            ec.stage_key[si] = @intCast(key);
            ec.stage_count += 1;
            ec.loads += 1;
            ec.enqueueExpert(next_layer, eid, si, true, &n_jobs);
        }
        ec.runJobs(r, n_jobs) catch {
            ec.stage_count = 0;
        };
    }
};

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

const LayerSets = struct {
    layer_idx: u32 = 0,
    is_linear: bool,
    has_ple: bool,
    s_ple_key: i32 = -1,
    s_ple_val: i32 = -1,
    s_ple_gate: i32 = -1,
    s_ple_conv: i32 = -1,
    s_attn_norm: i32 = -1,
    s_attn_norm_comb: i32 = -1,
    s_attn_down: i32 = -1,
    s_attn_down_inj: i32 = -1,
    s_attn_inj: i32 = -1,
    s_attn_up: i32 = -1,
    s_attn_up_v2: i32 = -1,
    s_qkv: i32 = -1,
    s_z: i32 = -1,
    s_b: i32 = -1,
    s_a: i32 = -1,
    s_gdn_proj: i32 = -1,
    s_gdn_front: i32 = -1,
    s_gdn_recur: i32 = -1,
    s_q: i32 = -1,
    s_k: i32 = -1,
    s_v: i32 = -1,
    s_qsa_qkv: i32 = -1,
    s_qsa_prep: i32 = -1,
    s_qsa_attn: i32 = -1,
    s_qsa_prep_m2: i32 = -1,
    s_qsa_attn_m2: i32 = -1,
    s_wout: i32 = -1,
    s_mlp_wbnorm: i32 = -1,
    s_mlp_down: i32 = -1,
    s_mlp_down_inj: i32 = -1,
    s_mlp_inj: i32 = -1,
    s_mlp_up: i32 = -1,
    s_mlp_up_v2: i32 = -1,
    s_mlp_up_rot: i32 = -1,
    s_router_logits: i32 = -1,
    s_pf_router_logits: i32 = -1,
    s_router_logits_dual: i32 = -1,
    s_sh_gua: i32 = -1,
    s_sh_down: i32 = -1,
    s_ple_gate_t1: i32 = -1,
    s_ple_gate_t2: i32 = -1,
    s_ple_gate_t3: i32 = -1,
    s_attn_norm_t1: i32 = -1,
    s_attn_inj_t1: i32 = -1,
    s_attn_up_t1: i32 = -1,
    s_qsa_prep_t1: i32 = -1,
    s_qsa_attn_t1: i32 = -1,
    s_mlp_wbnorm_t1: i32 = -1,
    s_mlp_inj_t1: i32 = -1,
    s_mlp_up_t1: i32 = -1,
    s_router_logits_t1: i32 = -1,
    s_sh_gua_t1: i32 = -1,
    b_conv: ?VkBuf = null,
    b_state: ?VkBuf = null,
    b_undo: ?VkBuf = null,
    hmx_qkv: ?*anyopaque = null,
    hmx_z: ?*anyopaque = null,
    hmx_wout: ?*anyopaque = null,
    hmx_q: ?*anyopaque = null,
    hmx_k: ?*anyopaque = null,
    hmx_v: ?*anyopaque = null,
    b_kc_id: i32 = -1,
    b_vc_id: i32 = -1,
    /// Host views of this layer's attention K/V cache (saved and restored by saveState/loadState).
    b_kc_buf: ?VkBuf = null,
    b_vc_buf: ?VkBuf = null,
    b_qn_id: i32 = -1,
    b_kn_id: i32 = -1,
    s_qsa_prep_mb: i32 = -1,
    s_qsa_attn_mb: i32 = -1,
    s_attn_norm_mb: i32 = -1,
    s_attn_down_mb: i32 = -1,
    s_attn_inj_mb: i32 = -1,
    s_attn_up_mb: i32 = -1,
    s_mlp_wbnorm_mb: i32 = -1,
    s_mlp_down_mb: i32 = -1,
    s_mlp_inj_mb: i32 = -1,
    s_mlp_up_mb: i32 = -1,
    s_router_logits_mb: i32 = -1,
    wb_w_id: i32 = -1,
    wb_s_id: i32 = -1,
    wb_b_id: i32 = -1,
    wa_w_id: i32 = -1,
    wa_s_id: i32 = -1,
    wa_b_id: i32 = -1,
    cw_id: i32 = -1,
    alog_id: i32 = -1,
    dt_id: i32 = -1,
    gnorm_id: i32 = -1,
    s_b_mb: i32 = -1,
    s_a_mb: i32 = -1,
    s_gdn_front_mb: i32 = -1,
    s_gdn_recur_mb: i32 = -1,
    s_gdn_recur_m2_dyn: i32 = -1,
    sg_w_id: i32 = -1,
    sg_s_id: i32 = -1,
    sg_b_id: i32 = -1,
    su_w_id: i32 = -1,
    su_s_id: i32 = -1,
    su_b_id: i32 = -1,
    sd_w_id: i32 = -1,
    sd_s_id: i32 = -1,
    sd_b_id: i32 = -1,
    s_sh_gua_mb: i32 = -1,
    s_sh_down_mb: i32 = -1,
    s_sh_gua_lora: i32 = -1,
    s_sh_gua_m2_lora: i32 = -1,
    s_sh_gua_lora_mb: i32 = -1,
    s_sh_down_m2_lora: i32 = -1,
    s_sh_down_p953_pre: i32 = -1,
    s_sh_down_rot512_pre: i32 = -1,
    s_sh_down_rot512_lora: i32 = -1,
    s_mlp_wbnorm_m2_lora: i32 = -1,
    s_gdn_recur_m2_lora: i32 = -1,
    // Dense body weight IDs + GPU-batched / decode-once coop s8 descriptor sets (Job 1 + coop body)
    proj_w_id: i32 = -1,
    proj_s_id: i32 = -1,
    proj_b_id: i32 = -1,
    wout_w_id: i32 = -1,
    wout_s_id: i32 = -1,
    wout_b_id: i32 = -1,
    s_proj_mb: i32 = -1,
    s_wout_mb: i32 = -1,
    s_qsa_attn_chunk_mb: i32 = -1,
    s_qsa_pack_kv_f16: i32 = -1,
    s_coop_dec_proj: i32 = -1,
    s_coop_dec_wout: i32 = -1,
    // Per-matrix ternary (P953) flags and non-concat weight IDs (when TF_VK_TERNARY_BODY is set).
    ts_ple_key: bool = false,
    ts_ple_val: bool = false,
    ts_attn_down: bool = false,
    ts_attn_up: bool = false,
    ts_gdn_proj: bool = false,
    ts_qkv: bool = false,
    ts_z: bool = false,
    ts_b: bool = false,
    ts_a: bool = false,
    ts_qsa_qkv: bool = false,
    ts_q: bool = false,
    ts_k: bool = false,
    ts_v: bool = false,
    ts_wout: bool = false,
    ts_mlp_down: bool = false,
    ts_mlp_up: bool = false,
    ts_sh_gua: bool = false,
    ts_sh_down: bool = false,
    gdn_proj_w_id: i32 = -1,
    gdn_proj_s_id: i32 = -1,
    gdn_proj_b_id: i32 = -1,
    qkv_w_id: i32 = -1,
    qkv_s_id: i32 = -1,
    qkv_b_id: i32 = -1,
    z_w_id: i32 = -1,
    z_s_id: i32 = -1,
    z_b_id: i32 = -1,
    qsa_qkv_w_id: i32 = -1,
    qsa_qkv_s_id: i32 = -1,
    qsa_qkv_b_id: i32 = -1,
    q_w_id: i32 = -1,
    q_s_id: i32 = -1,
    q_b_id: i32 = -1,
    k_w_id: i32 = -1,
    k_s_id: i32 = -1,
    k_b_id: i32 = -1,
    v_w_id: i32 = -1,
    v_s_id: i32 = -1,
    v_b_id: i32 = -1,
    s_gdn_proj_mb: i32 = -1,
    s_qkv_mb: i32 = -1,
    s_z_mb: i32 = -1,
    s_qsa_qkv_mb: i32 = -1,
    s_q_mb: i32 = -1,
    s_k_mb: i32 = -1,
    s_v_mb: i32 = -1,
};

const MtpSets = struct {
    b_emb: VkBuf,
    b_saved_h: VkBuf,
    b_kc: ?VkBuf = null,
    b_vc: ?VkBuf = null,
    s_pre_norm0: i32,
    s_pre_norm1: i32,
    s_pre_norm1_t1: i32,
    s_pre_norm2: i32,
    s_pre_norm2_t1: i32,
    s_pre_norm3: i32,
    s_pre_norm3_t1: i32,
    s_pre_norm_saved: i32,
    s_pre_norm_self0: i32,
    s_pre_norm_self1: i32,
    s_fc_emb: i32,
    s_fc_emb_m2: i32,
    s_fc_hid: [4]i32,
    s_fc_hid_mb: i32,
    s_add_fe: i32,
    s_add_fe_t1: i32,
    s_attn_norm: i32,
    s_attn_down: i32,
    s_attn_down_m2: i32,
    s_attn_inj: i32,
    s_attn_up: i32,
    s_attn_up_m2: i32,
    s_qkv: i32,
    s_qkv_m2: i32,
    s_qsa_prep: i32,
    s_qsa_prep_m2: i32,
    s_qsa_attn: i32,
    s_qsa_attn_t1: i32,
    s_wout: i32,
    s_mlp_wbnorm: i32,
    s_mlp_wbnorm_t1: i32,
    s_mlp_down: i32,
    s_mlp_inj: i32,
    s_mlp_up: i32,
    s_router_logits: i32,
    s_sh_gua: i32,
    s_sh_down: i32,
    s_wb: i32,
    s_wb_t1: i32,
    s_final_norm: i32,
    s_final_norm_t1: i32,
    s_final_down: i32,
    s_final_up: i32,
    s_lm_head: i32,
    // Weight / cache buffer IDs retained for batched MTP absorb (mtpAbsorbChunk).
    ne_w_id: i32 = -1,
    nh_w_id: i32 = -1,
    fc_emb_w_id: i32 = -1,
    fc_emb_s_id: i32 = -1,
    fc_emb_b_id: i32 = -1,
    fc_hid_w_id: i32 = -1,
    fc_hid_s_id: i32 = -1,
    fc_hid_b_id: i32 = -1,
    an_id: i32 = -1,
    ad_w_id: i32 = -1,
    ad_s_id: i32 = -1,
    ad_b_id: i32 = -1,
    au_w_id: i32 = -1,
    au_s_id: i32 = -1,
    au_b_id: i32 = -1,
    qkv_w_id: i32 = -1,
    qkv_s_id: i32 = -1,
    qkv_b_id: i32 = -1,
    qn_id: i32 = -1,
    kn_id: i32 = -1,
    kc_id: i32 = -1,
    vc_id: i32 = -1,
};

const PcWbNorm = extern struct { hidden: u32, streams: u32, do_wb: u32, round_hf: u32, eps: f32 };
const PcQ8 = extern struct { n: u32, k: u32, out_off: u32, act: u32, streams: u32 };
const PcBf16 = extern struct { n: u32, k: u32, act: u32, streams: u32 };
const PcUpMix = extern struct { hidden: u32, streams: u32, k: u32 };
const PcUpMixRot = extern struct { hidden: u32, streams: u32, k: u32, inv_sqrt_128: f32 };
const PcGdnFront = extern struct { keys: u32, values: u32, conv_bf16: u32 };
const PcGdnRecur = extern struct { keys: u32, values: u32, gate_sig: u32, norm_mid: u32, eps: f32 };
const PcRouterLogits = extern struct { k: u32, experts: u32 };
const PcRouteTopk = extern struct { experts: u32, topk: u32, norm_k: u32 = 0, keep: KeepMask = keep_all };
const PcMoe = extern struct { slots: u32, n: u32, k: u32, repeat: u32, w_stride: u32, s_stride: u32, w_off: u32, s_off: u32, half_slots: u32 };
const PcMoeGus = extern struct { slots: u32, n: u32, k: u32, w_stride: u32, s_stride: u32, up_w_off: u32, up_s_off: u32, half_slots: u32 };
const PcArgmax = extern struct { vocab: u32 };
const PcDry = extern struct { count: u32, vocab: u32 };
const PcShGua = extern struct { n: u32, k: u32 };
const PcComb = extern struct { hidden: u32, topk: u32 };
const PcWb = extern struct { hidden: u32, streams: u32, round_hf: u32 };
const PcQsaPrep = extern struct { nq: u32, nkv: u32, hd: u32, rd: u32, pos: u32, eps: f32, log2base: f32 };
const PcQsaAttn = extern struct { nq: u32, nkv: u32, hd: u32, ntok: u32, scale: f32 };
const PcPleGate = extern struct { hidden: u32, streams: u32, eps: f32 };
const PcPleConv = extern struct { wide: u32, taps: u32, dil: u32 };
const PcQ8M2 = extern struct { n: u32, k: u32, out_off: u32, act: u32, streams: u32, y_stride: u32 };
const PcGdnFrontM2 = extern struct { keys: u32, values: u32, conv_bf16: u32, cur_bank: u32, x_stride: u32 };
const PcGdnRecurM2 = extern struct { keys: u32, values: u32, gate_sig: u32, norm_mid: u32, eps: f32, cur_bank: u32, x_stride: u32, has_pending: u32 = 0 };
const PcPleConvM2 = extern struct { wide: u32, taps: u32, dil: u32, cur_bank: u32 };
const PcMtpPreNorm = extern struct { hidden: u32, wide: u32, eps: f32, tok_off: u32 = 0 };
const PcMtpAddFe = extern struct { hidden: u32 };
const PcMoeGusM2 = extern struct { n_uniq: u32, topk: u32, n: u32, k: u32, w_stride: u32, s_stride: u32, up_w_off: u32, up_s_off: u32, half_slots: u32 };
const PcMoeM2 = extern struct { n_uniq: u32, topk: u32, n: u32, k: u32, w_stride: u32, s_stride: u32, w_off: u32, s_off: u32, half_slots: u32 };
const PcMoeGusMb = extern struct { n_tiles: u32, n: u32, k: u32, w_stride: u32, s_stride: u32, up_w_off: u32, up_s_off: u32, half_slots: u32 };
const PcMoeDownMb = extern struct { n_tiles: u32, n: u32, k: u32, w_stride: u32, s_stride: u32, w_off: u32, s_off: u32, half_slots: u32 };
const PcQsaPrepMb = extern struct { nq: u32, nkv: u32, hd: u32, rd: u32, pos0: u32, n_tok: u32, qsa_pw: u32, eps: f32, log2base: f32, tok_off: u32 = 0 };
const PcQsaAttnMb = extern struct { nq: u32, nkv: u32, hd: u32, pos0: u32, n_tok: u32, qsa_pw: u32, scale: f32, tok_off: u32 = 0 };
const PcQsaPackQF16 = extern struct { nq: u32, kvh: u32, g_size: u32, g_shift: u32, g_mask: u32, n_tok: u32, tok_off: u32, scale: f32 };
const PcQsaPackKvF16 = extern struct { nkv: u32, kvh: u32, ntok_all: u32, k_scale: f32 };
const PcQsaAttnCoopF16 = extern struct { nq: u32, kvh: u32, g_size: u32, g_shift: u32, g_mask: u32, pos0: u32, n_tok: u32, qsa_pw: u32, tok_off: u32 };
const PcQ4QuantI8 = extern struct { k: u32, n_tok: u32, n_tok_pad: u32, _pad: u32 = 0 };
const PcQ4DecS8 = extern struct { n: u32, k: u32, _p0: u32 = 0, _p1: u32 = 0 };
const PcQ4CoopS8Gemm = extern struct { n: u32, k: u32, out_off: u32, y_stride: u32, n_tok: u32, pass_tok_off: u32, pass_n_tok: u32, _pad: u32 = 0 };
const PcQ4SnMb = extern struct { n: u32, k: u32, out_off: u32, act: u32, streams: u32, y_stride: u32, n_tok: u32, tok_off: u32 = 0 };
const PcBf16Mb = extern struct { n: u32, k: u32, act: u32, streams: u32, y_stride: u32, n_tok: u32, tok_off: u32 = 0 };
const PcUpMixMb = extern struct { hidden: u32, streams: u32, k: u32, n_tok: u32, tok_off: u32 = 0 };
const PcRouterLogitsMb = extern struct { k: u32, experts: u32, out_stride: u32, n_tok: u32, tok_off: u32 = 0 };
const PcRouteTopkMb = extern struct { experts: u32, topk: u32, log_stride: u32, pick_stride: u32, n_tok: u32, tok_off: u32 = 0, norm_k: u32 = 0, keep: KeepMask = keep_all };
const PcGdnFrontMb = extern struct { keys: u32, values: u32, conv_bf16: u32, cur_bank: u32, x_stride: u32, n_tok: u32, tok_off: u32 = 0 };
const PcGdnRecurMb = extern struct { keys: u32, values: u32, gate_sig: u32, norm_mid: u32, eps: f32, cur_bank: u32, x_stride: u32, n_tok: u32, tok_off: u32 = 0 };
const PcGdnFrontSpec = extern struct { keys: u32, values: u32, conv_bf16: u32, conv_bank: u32, x_stride: u32, n_tok: u32 };
const PcGdnRecurSpec = extern struct { keys: u32, values: u32, gate_sig: u32, norm_mid: u32, eps: f32, cur_bank: u32, x_stride: u32, pending_undo: u32, n_tok: u32 };
const PcPleConvSpec = extern struct { wide: u32, taps: u32, dil: u32, conv_bank: u32, n_tok: u32 };
const PcChainPlanM2 = extern struct {
    layer: u32,
    slot: u32,
    topk: u32,
    pick_stride: u32,
    D: u32,
    MI: u32,
    S: u32,
    LR: u32,
    CH: u32,
    VH: u32,
    NQ: u32,
    NKV: u32,
    NE: u32,
    gdn_proj_gx: u32,
    qsa_qkv_gx: u32,
    rot_in: u32,
    rot_mid: u32,
    sc_gu_gx: u32 = 0,
    sc_dn_gx: u32 = 0,
    lora_rank: u32 = 0,
    body_flags: u32 = 0,
    lm_spec_gx: u32 = 0,
    attn_rot_gx: u32 = 0,
};
const PcP2731 = extern struct { n_spec: u32, k: u32, y_stride: u32, n_tok: u32, max_row: u32 };
const PcShGuaMb = extern struct { n: u32, k: u32, n_tok: u32 };
const PcRouterLogitsM2 = extern struct { k: u32, experts: u32, out_stride: u32 };
const PcRouteTopkDual = extern struct {
    experts: u32,
    topk: u32,
    log_stride: u32,
    pick_stride: u32,
    norm_k: u32 = 0,
    keep_cur: KeepMask = keep_all,
    keep_pf: KeepMask = keep_all,
};
const PcWbNormM2 = extern struct { hidden: u32, streams: u32, do_wb: u32, round_hf: u32, eps: f32, inj_stride: u32, tok_off: u32 = 0 };
const PcWbNormComb = extern struct {
    hidden: u32,
    streams: u32,
    topk: u32,
    wt_stride: u32,
    round_hf: u32,
    eps: f32,
    inj_stride: u32,
    tok_off: u32 = 0,
};
const PcP953SnInjM2 = extern struct {
    n: u32,
    k: u32,
    out_off: u32,
    act: u32,
    streams: u32,
    y_stride: u32,
    inj_stride: u32,
};
const PcRotScDnM2 = extern struct {
    n_uniq: u32,
    topk: u32,
    k: u32,
    other_dim: u32,
    inv_sqrt_128: f32,
    _pad: u32 = 0,
};
const PcBf16M2 = extern struct { n: u32, k: u32, act: u32, streams: u32, y_stride: u32 };
const PcCombM2 = extern struct { hidden: u32, topk: u32, wt_stride: u32 };
const PcWbM2 = extern struct { hidden: u32, streams: u32, round_hf: u32, inj_stride: u32 };

const PcCopy = extern struct { src_off: u32, dst_off: u32, n: u32 };

const INJ_STRIDE_B: usize = 256;
const RLOG_STRIDE_B: usize = 1280;

// TF_VK_STEP_TIMING=1: host-side wall-clock split of two-position steps, printed every 32 steps. front = embedding
// and layer 0 attention; demand = waiting for this layer's experts (flash reads, uploads); record = building the
// layer's command buffer; gpu = submit to fence (minus nothing: prefetch issue time is inside it and also shown).
const StepTiming = struct {
    steps: u64 = 0,
    submits: u64 = 0,
    total_ns: u64 = 0,
    front_ns: u64 = 0,
    demand_ns: u64 = 0,
    record_ns: u64 = 0,
    gpu_ns: u64 = 0,
    prefetch_ns: u64 = 0,
    mtp_ns: u64 = 0,
    mtp_calls: u64 = 0,
    mtp_chain_hits: u64 = 0,
    loads: u64 = 0,
    misses: u64 = 0,
    // TF_VK_GPU_PROF=1: GPU timestamps per layer command buffer (ms summed over the layers of a step).
    gp_up: f64 = 0,
    gp_moe: f64 = 0,
    gp_front: f64 = 0,
    gp_pre: f64 = 0,
    gp_attn: f64 = 0,
    gp_mlpmix: f64 = 0,
    gp_router: f64 = 0,
    gp_steps: u64 = 0,
    fn report(t: *StepTiming) void {
        const n: f64 = @floatFromInt(t.steps);
        const ms = struct {
            fn f(v: u64, k: f64) f64 {
                return @as(f64, @floatFromInt(v)) / 1e6 / k;
            }
        }.f;
        const mtp_ms: f64 = if (t.mtp_calls > 0) @as(f64, @floatFromInt(t.mtp_ns)) / 1e6 / @as(f64, @floatFromInt(t.mtp_calls)) else 0.0;
        std.debug.print("VK_STEP_TIMING steps={d} per_step_ms total={d:.1} front={d:.1} demand={d:.1} record={d:.1} gpu_wait={d:.1} (prefetch_issue={d:.1}) mtp={d:.1} (chain={d}/{d}) submits_per_step={d:.1} demand_misses_per_step={d:.1} prefetch_loads_per_step={d:.1}\n", .{
            t.steps,                       ms(t.total_ns, n),  ms(t.front_ns, n), ms(t.demand_ns, n), ms(t.record_ns, n),
            ms(t.gpu_ns, n),               ms(t.prefetch_ns, n), mtp_ms, t.mtp_chain_hits, t.mtp_calls,
            @as(f64, @floatFromInt(t.submits)) / n,
            @as(f64, @floatFromInt(t.misses)) / n,
            @as(f64, @floatFromInt(t.loads -| t.misses)) / n,
        });
        if (t.gp_steps > 0) {
            const g: f64 = @floatFromInt(t.gp_steps);
            std.debug.print("VK_GPU_PROF steps={d} per_step_ms gpu_busy={d:.1} moe_up={d:.1} moe_down_combine={d:.1} front_attn_router={d:.1}\n", .{
                t.gp_steps, (t.gp_moe + t.gp_front) / g, t.gp_up / g, (t.gp_moe - t.gp_up) / g, t.gp_front / g,
            });
            std.debug.print("VK_GPU_PROF_FRONT per_step_ms pre_mix={d:.1} attention={d:.1} mlp_mix={d:.1} router_topk={d:.1}\n", .{ t.gp_pre / g, t.gp_attn / g, t.gp_mlpmix / g, t.gp_router / g });
        }
        if (lora_timing.steps > 0) lora_timing.report();
    }
};
const LoraTiming = struct {
    steps: u64 = 0,
    disp_a: u64 = 0,
    disp_b: u64 = 0,
    fused_b: u64 = 0,
    extra_barriers: u64 = 0,
    aux_ovl_layers: u64 = 0,
    chain_layers: u64 = 0,
    gpu_steps: u64 = 0,
    ms_proj_a: f64 = 0,
    ms_recur_b: f64 = 0,
    ms_wout_a: f64 = 0,
    ms_wbnorm_b: f64 = 0,
    ms_moe_up: f64 = 0,
    ms_moe_dn: f64 = 0,
    ms_standalone: f64 = 0,
    weight_mib: f64 = 0,
    bf16: bool = false,
    path_tag: []const u8 = "m2",

    fn report(lt: *const LoraTiming) void {
        if (lt.steps == 0) return;
        const n: f64 = @floatFromInt(lt.steps);
        std.debug.print(
            "VK_LORA_TIMING steps={d} path={s} storage={s} weight_mib={d:.2} per_step_disp(a={d:.1} b={d:.1} fused_b={d:.1}) extra_barriers={d:.1} aux_ovl={d:.1} chain_layers={d:.1}\n",
            .{
                lt.steps,
                lt.path_tag,
                if (lt.bf16) "bf16" else "f32",
                lt.weight_mib,
                @as(f64, @floatFromInt(lt.disp_a)) / n,
                @as(f64, @floatFromInt(lt.disp_b)) / n,
                @as(f64, @floatFromInt(lt.fused_b)) / n,
                @as(f64, @floatFromInt(lt.extra_barriers)) / n,
                @as(f64, @floatFromInt(lt.aux_ovl_layers)) / n,
                @as(f64, @floatFromInt(lt.chain_layers)) / n,
            },
        );
        if (lt.gpu_steps > 0) {
            const g: f64 = @floatFromInt(lt.gpu_steps);
            std.debug.print(
                "VK_LORA_GPU_MS steps={d} per_step_ms proj_a={d:.2} recur_b={d:.2} wout_a={d:.2} wbnorm_b={d:.2} moe_up={d:.2} moe_dn={d:.2} standalone={d:.2}\n",
                .{
                    lt.gpu_steps,
                    lt.ms_proj_a / g,
                    lt.ms_recur_b / g,
                    lt.ms_wout_a / g,
                    lt.ms_wbnorm_b / g,
                    lt.ms_moe_up / g,
                    lt.ms_moe_dn / g,
                    lt.ms_standalone / g,
                },
            );
        }
    }
};
var lora_timing: LoraTiming = .{};
var step_timing: StepTiming = .{};
var step_timing_on: i8 = -1;
var gpu_prof_on: i8 = -1;
var profile_on: i8 = -1;
fn gpuProfOn() bool {
    if (gpu_prof_on < 0) {
        const v = std.c.getenv("TF_VK_GPU_PROF");
        gpu_prof_on = if (v != null and v.?[0] == '1') 1 else 0;
    }
    return gpu_prof_on == 1;
}
fn profileOn() bool {
    if (profile_on < 0) {
        if (std.c.getenv("TF_VK_PROFILE")) |ep| {
            const s = std.mem.span(ep);
            profile_on = if (s.len > 0 and s[0] != '0') 1 else 0;
        } else {
            profile_on = 0;
        }
    }
    return profile_on == 1;
}
fn stepTimingOn() bool {
    if (step_timing_on < 0) {
        const st_env = std.c.getenv("TF_VK_STEP_TIMING");
        const kp_env = std.c.getenv("TF_VK_KERNEL_PROF");
        const st_on = (st_env != null and std.mem.span(st_env.?).len > 0 and std.mem.span(st_env.?)[0] != '0');
        const kp_on = (kp_env != null and std.mem.span(kp_env.?).len > 0 and std.mem.span(kp_env.?)[0] != '0');
        step_timing_on = if (st_on or kp_on) 1 else 0;
    }
    return step_timing_on == 1;
}
inline fn loraTimingOn(eng: *const VkQwen4Engine) bool {
    return eng.lora_state != null and (stepTimingOn() or profileOn());
}
inline fn loraGpuProfOn(eng: *const VkQwen4Engine) bool {
    return eng.lora_state != null and (gpuProfOn() or profileOn());
}

// TF_VK_ROUTE_TRACE=<path>: append each single-step layer's router logits (u32 pos, u32 layer, then the
// NE + 1 FP32 logits as the GPU wrote them) for offline routing studies. Off unless set.
var route_trace_fd: std.c.fd_t = -2;
fn traceRoute(pos: u32, layer: usize, logits: []const u8) void {
    if (route_trace_fd == -2) {
        route_trace_fd = -1;
        if (std.c.getenv("TF_VK_ROUTE_TRACE")) |p| {
            route_trace_fd = std.c.open(p, .{ .ACCMODE = .WRONLY, .CREAT = true, .APPEND = true }, @as(std.c.mode_t, 0o644));
        }
    }
    if (route_trace_fd < 0) return;
    var hdr: [8]u8 = undefined;
    std.mem.writeInt(u32, hdr[0..4], pos, .little);
    std.mem.writeInt(u32, hdr[4..8], @intCast(layer), .little);
    _ = std.c.write(route_trace_fd, &hdr, 8);
    _ = std.c.write(route_trace_fd, logits.ptr, logits.len);
}
const PICKS_STRIDE_B: usize = 256;

/// Units (token pairs) per GPU submit in chunked prefill's per-unit MoE stage. TF_VK_CK_SUBMIT_UNITS overrides.
var ck_submit_units: usize = 64;

/// TF_VK_PREFILL_CHUNK=N: prefill N prompt tokens per layer pass (layer-major), so each layer's routed
/// experts are read once per chunk instead of once per token pair. 0 or unset = off (token-major path).
pub fn envPrefillChunk() u32 {
    const ep = std.c.getenv("TF_VK_PREFILL_CHUNK") orelse return 0;
    const v = std.fmt.parseInt(u32, std.mem.span(ep), 10) catch return 0;
    if (v == 0) return 0;
    return @max(@as(u32, 2), @min(v, 1024));
}

pub fn envHmxPrefill() bool {
    const ep = std.c.getenv("TF_VK_HMX_PREFILL") orelse return false;
    const s = std.mem.span(ep);
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

/// Enable grouped-by-expert batched 2-bit MoE GEMM in chunked prefill.
/// Controlled by TF_VK_PREFILL_MOE_MB=1 (or TF_VK_PREFILL_MB=1 unless TF_VK_PREFILL_MOE_MB=0).
pub fn envPrefillMoeMb() bool {
    if (std.c.getenv("TF_VK_PREFILL_MOE_MB")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    if (std.c.getenv("TF_VK_PREFILL_MB")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    return false;
}

/// Enable batched QSA prep+attn (4 query tokens/WG, 4x KV reuse, subgroupAdd) in HMX chunked prefill.
/// Controlled by TF_VK_PREFILL_QSA_MB=1 (or TF_VK_PREFILL_MB=1 unless TF_VK_PREFILL_QSA_MB=0).
pub fn envPrefillQsaMb() bool {
    if (std.c.getenv("TF_VK_PREFILL_QSA_MB")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    if (std.c.getenv("TF_VK_PREFILL_MB")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    return false;
}

/// Enable batched A1/A5 HC + router kernels in HMX chunked prefill.
/// Controlled by TF_VK_PREFILL_HC_MB=1 (or TF_VK_PREFILL_MB=1 unless TF_VK_PREFILL_HC_MB=0).
pub fn envPrefillHcMb() bool {
    if (std.c.getenv("TF_VK_PREFILL_HC_MB")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    if (std.c.getenv("TF_VK_PREFILL_MB")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    return false;
}

/// Enable batched GDN conv1d + L2-hot recurrence in HMX chunked prefill.
/// Controlled by TF_VK_PREFILL_GDN_MB=1 (or TF_VK_PREFILL_MB=1 unless TF_VK_PREFILL_GDN_MB=0).
pub fn envPrefillGdnMb() bool {
    if (std.c.getenv("TF_VK_PREFILL_GDN_MB")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    if (std.c.getenv("TF_VK_PREFILL_MB")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    return false;
}

/// Opt-in chunkwise parallel WY DeltaNet recurrence block size for batched GDN prefill.
/// Controlled by TF_VK_GDN_CHUNK=16 or 32 (default 0 = off, uses bit-exact sequential gdn_recur_mb).
pub fn envGdnChunk() u32 {
    if (std.c.getenv("TF_VK_GDN_CHUNK")) |ep| {
        const s = std.mem.span(ep);
        if (std.mem.eql(u8, s, "16")) return 16;
        if (std.mem.eql(u8, s, "32")) return 32;
    }
    return 0;
}

fn gdnRecurPipe() u32 {
    return switch (envGdnChunk()) {
        16 => c.VK_PIPE_GDN_RECUR_CHUNK16,
        32 => c.VK_PIPE_GDN_RECUR_CHUNK32,
        else => c.VK_PIPE_GDN_RECUR_MB,
    };
}

/// Pipeline selection for batched GDN recurrence.
/// Under GPU prefill batching (TF_VK_GPU_PREFILL_BATCH=1), the non-batched baseline dispatches
/// sequential 2-token gdn_recur_m2 (ignoring TF_VK_GDN_CHUNK). Always use bit-exact sequential
/// gdn_recur_mb here so GPU batching stays bit-exact even when TF_VK_GDN_CHUNK=16/32 is set.
fn gdnRecurPipeFor(gpu_batch: bool) u32 {
    if (gpu_batch) return c.VK_PIPE_GDN_RECUR_MB;
    return gdnRecurPipe();
}

/// Opt-in batched INT8 dotPacked4x8EXT ternary expert prefill path (PR 45 v2 SLM BM<=8 + fused H128 rot+quant).
/// Controlled by TF_VK_PREFILL_MOE_IDOT=1 (or alias TF_VK_GPU_INT8_V2=1), default OFF.
pub fn envPrefillMoeIdot() bool {
    if (std.c.getenv("TF_VK_PREFILL_MOE_IDOT")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    if (std.c.getenv("TF_VK_GPU_INT8_V2")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    return false;
}

/// Enable Job 1 GPU chunk-wide Phase A prefill batching (batched HC + Q4_GEMV_SN_MB + chunk-wide GQA QSA + batched GDN).
/// Default OFF; implied ON when TF_VK_COOP_BODY=1.
pub fn envPrefillGpuBatch() bool {
    if (std.c.getenv("TF_VK_GPU_PREFILL_BATCH")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    return envCoopBody();
}

/// Bit-exact 64-lane/row small-N P953 batched prefill GEMM (PR 82 R2: 4r x 4m, 0-bit vs p953_gemv_sn_m2).
/// Default 2 (on) unless TF_VK_P953_LEGACY=1; override via TF_VK_P953_SN64_MB=0|2 (or off/raw/r2).
pub fn envP953Sn64MbMode(p953_legacy: bool) u8 {
    if (std.c.getenv("TF_VK_P953_SN64_MB")) |ep| {
        const s = std.mem.span(ep);
        if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "raw")) return 0;
        if (std.mem.eql(u8, s, "2") or std.mem.eql(u8, s, "r2") or std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return 2;
    }
    return if (p953_legacy) 0 else 2;
}

fn envP953Bool(name: [*:0]const u8, default_val: bool) bool {
    if (std.c.getenv(name)) |ep| {
        const s = std.mem.span(ep);
        if (s.len > 0) return s[0] != '0';
    }
    return default_val;
}

fn envP953U8(name: [*:0]const u8, default_val: u8, max_val: u8) u8 {
    if (std.c.getenv(name)) |ep| {
        const parsed = std.fmt.parseInt(u8, std.mem.span(ep), 10) catch return default_val;
        return @min(max_val, parsed);
    }
    return default_val;
}

const MAX_CHAIN_SLOTS: usize = 38;

/// Per-kernel fallback switches under TF_VK_GPU_PREFILL_BATCH=1 for surgical bisection on device.
/// Set TF_VK_BATCH_FALLBACK=<comma-separated list> from:
///   a2 (or proj), a4 (or wout), q4_mb (a2+a4), gdn (gdn_front+gdn_recur), gdn_front, gdn_recur,
///   qsa (or qsa_m2: exact recordFrontM2 cnt=2 path), qsa_1tok, qsa_chunk,
///   hc (or hc_mb: hc_a1+hc_a5), hc_a1, hc_a5, overlap, sh_mlp, all.
/// Default all false (zero overhead / zero extra descriptor sets when unset).
pub const BatchFallback = packed struct {
    a2: bool = false,
    a4: bool = false,
    gdn_front: bool = false,
    gdn_recur: bool = false,
    qsa_m2: bool = false,
    qsa_1tok: bool = false,
    qsa_chunk: bool = false,
    hc_a1: bool = false,
    hc_a5: bool = false,
    overlap: bool = false,
    sh_mlp: bool = false,

    pub fn any(self: BatchFallback) bool {
        return @as(u11, @bitCast(self)) != 0;
    }
};

pub fn parseBatchFallback(raw: []const u8) BatchFallback {
    var fb: BatchFallback = .{};
    var it = std.mem.splitScalar(u8, raw, ',');
    while (it.next()) |tok_raw| {
        const tok = std.mem.trim(u8, tok_raw, " \t\r\n");
        if (tok.len == 0) continue;
        if (std.mem.eql(u8, tok, "a2") or std.mem.eql(u8, tok, "proj")) {
            fb.a2 = true;
        } else if (std.mem.eql(u8, tok, "a4") or std.mem.eql(u8, tok, "wout")) {
            fb.a4 = true;
        } else if (std.mem.eql(u8, tok, "q4_mb")) {
            fb.a2 = true;
            fb.a4 = true;
        } else if (std.mem.eql(u8, tok, "gdn")) {
            fb.gdn_front = true;
            fb.gdn_recur = true;
        } else if (std.mem.eql(u8, tok, "gdn_front")) {
            fb.gdn_front = true;
        } else if (std.mem.eql(u8, tok, "gdn_recur")) {
            fb.gdn_recur = true;
        } else if (std.mem.eql(u8, tok, "qsa") or std.mem.eql(u8, tok, "qsa_m2")) {
            fb.qsa_m2 = true;
        } else if (std.mem.eql(u8, tok, "qsa_1tok")) {
            fb.qsa_1tok = true;
        } else if (std.mem.eql(u8, tok, "qsa_chunk")) {
            fb.qsa_chunk = true;
        } else if (std.mem.eql(u8, tok, "hc_a1")) {
            fb.hc_a1 = true;
        } else if (std.mem.eql(u8, tok, "hc_a5")) {
            fb.hc_a5 = true;
        } else if (std.mem.eql(u8, tok, "hc") or std.mem.eql(u8, tok, "hc_mb")) {
            fb.hc_a1 = true;
            fb.hc_a5 = true;
        } else if (std.mem.eql(u8, tok, "overlap")) {
            fb.overlap = true;
        } else if (std.mem.eql(u8, tok, "sh_mlp")) {
            fb.sh_mlp = true;
            fb.overlap = true;
        } else if (std.mem.eql(u8, tok, "all")) {
            fb.a2 = true;
            fb.a4 = true;
            fb.gdn_front = true;
            fb.gdn_recur = true;
            fb.qsa_m2 = true;
            fb.qsa_chunk = true;
            fb.hc_a1 = true;
            fb.hc_a5 = true;
            fb.overlap = true;
            fb.sh_mlp = true;
        } else {
            std.debug.print("VK_BATCH_FALLBACK warn: unknown token '{s}'\n", .{tok});
        }
    }
    return fb;
}

pub fn envBatchFallback() BatchFallback {
    if (std.c.getenv("TF_VK_BATCH_FALLBACK")) |ep| {
        return parseBatchFallback(std.mem.span(ep));
    }
    return .{};
}

/// Enable decode-once VK_KHR_cooperative_matrix s8x8->s32 GEMM for Q4 dense body projections at chunk sizes >= 256.
/// Default OFF (not bit-exact with FP32/BF16 Q4_GEMV due to per-64-group int8 activation quantization).
pub fn envCoopBody() bool {
    if (std.c.getenv("TF_VK_COOP_BODY")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    return false;
}

/// Minimum chunk token count to engage decode-once coop s8 dense body (default 256; falls back to Q4_GEMV_SN_MB below).
pub fn envCoopBodyMinTok() u32 {
    if (std.c.getenv("TF_VK_COOP_BODY_MIN_TOK")) |ep| {
        if (std.fmt.parseInt(u32, std.mem.span(ep), 10)) |v| {
            return @max(@as(u32, 64), @min(v, 1024));
        } else |_| {}
    }
    return 256;
}

/// Split 512-token chunks into two 256-token coop s8 GEMM passes on K >= 4096 (2048x4096 wout/wo) sharing one Pass 1 decode.
pub fn envCoopBodySplit512() bool {
    if (std.c.getenv("TF_VK_COOP_BODY_SPLIT_2048X4096")) |ep| {
        const s = std.mem.span(ep);
        return !(s.len > 0 and s[0] == '0');
    }
    return true;
}

/// Enable chunk-wide 4-GQA-head x 4-token (16x KV-reuse) QSA attention kernel.
/// Default ON inside TF_VK_GPU_PREFILL_BATCH=1 (unless TF_VK_QSA_CHUNK_ATTN=0); opt-in otherwise.
pub fn envQsaChunkAttn(default_on: bool) bool {
    if (std.c.getenv("TF_VK_QSA_CHUNK_ATTN")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    return default_on;
}

/// Minimum ending context length (pos0 + n_tok) at which QSA switches from the 64-thread
/// L2-hot kernel (qsa_attn_mb) to the 4-GQA-head x 4-tok SLM kernel (qsa_attn_chunk_mb).
/// Default: 2049 in auto mode (2k KV <= 4 MB fits in Adreno L2; >2k spills L2), or 0 when
/// TF_VK_QSA_CHUNK_ATTN=1 is explicitly forced. Override with TF_VK_QSA_CHUNK_MIN_CTX.
pub fn envQsaChunkMinCtx() u32 {
    if (std.c.getenv("TF_VK_QSA_CHUNK_MIN_CTX")) |ep| {
        if (std.fmt.parseInt(u32, std.mem.span(ep), 10)) |v| {
            return @min(v, 131072);
        } else |_| {}
    }
    if (std.c.getenv("TF_VK_QSA_CHUNK_ATTN")) |ep| {
        const s = std.mem.span(ep);
        if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true")) return 0;
    }
    return 2049;
}

/// Enable VK_KHR_cooperative_matrix f16 (64x32x16) GQA-packed FlashAttention (64 query rows x 128 KV cols,
/// per-KV-head L2-resident scratch pack). Default OFF; implied ON when TF_VK_COOP_BODY=1 (unless TF_VK_QSA_COOP_ATTN=0).
pub fn envQsaCoopAttn() bool {
    if (std.c.getenv("TF_VK_QSA_COOP_ATTN")) |ep| {
        const s = std.mem.span(ep);
        return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
    }
    return envCoopBody();
}

/// INT8 activation quantization granularity for TF_VK_PREFILL_MOE_IDOT=1:
/// 0 = per_token, 1 = per_128 (default), 2 = per_32.
pub fn envInt8Grain() u32 {
    if (std.c.getenv("TF_VK_INT8_GRAIN")) |ep| {
        const s = std.mem.span(ep);
        if (std.mem.eql(u8, s, "per_token") or std.mem.eql(u8, s, "0")) return 0;
        if (std.mem.eql(u8, s, "per_128") or std.mem.eql(u8, s, "1")) return 1;
        if (std.mem.eql(u8, s, "per_32") or std.mem.eql(u8, s, "2")) return 2;
    }
    return 1;
}

fn int8GrainName(grain: u32) []const u8 {
    return switch (grain) {
        0 => "per_token",
        2 => "per_32",
        else => "per_128",
    };
}

/// Layer-major prefill state. A "unit" is what one decode pass carries: a token pair when the draft head
/// is loaded (M2 kernels), one token otherwise. Each unit's activations live here between layers and are
/// copied in and out of the fixed scratch buffers, so every unit runs the exact decode kernels.
const ChunkPrefill = struct {
    max_tok: u32,
    unit_tok: u32,
    max_units: u32,
    h_bytes: u32, // b_h per unit
    ple_bytes: u32, // b_ple_emb per unit
    snap_stride: u32,
    off_mixed: u32,
    off_picks: u32,
    off_wts: u32,
    off_inj: u32,
    sz_mixed: u32,
    sz_picks: u32,
    sz_inj: u32,
    b_h: VkBuf,
    b_snap: VkBuf,
    b_ple: VkBuf,
    b_umap: VkBuf,
    s_h_in: i32,
    s_h_out: i32,
    s_ple_in: i32,
    s_snap_h: i32,
    s_snap_mixed: i32,
    s_snap_picks: i32,
    s_snap_wts: i32,
    s_snap_inj: i32,
    s_rest_h: i32,
    s_rest_mixed: i32,
    s_rest_picks: i32,
    s_rest_wts: i32,
    s_rest_inj: i32,
    s_umap_in: i32,
    pin_list: []i32,
    n_uniq: []u32,
    flash_loads: u64 = 0,
    // Optional Hexagon v81 HMX dense-prefill staging (allocated only when TF_VK_HMX_PREFILL=1).
    hmx_on: bool = false,
    b_hmx_mixed: VkBuf = undefined,
    b_hmx_gdn_in: VkBuf = undefined,
    b_hmx_qsa_in: VkBuf = undefined,
    b_hmx_attn_out: VkBuf = undefined,
    b_hmx_branch: VkBuf = undefined,
    b_hmx_inj: VkBuf = undefined,
    s_hmx_mixed_out: i32 = -1,
    s_hmx_mixed_in: i32 = -1,
    s_hmx_gdn_in: i32 = -1,
    s_hmx_qsa_in: i32 = -1,
    s_hmx_gdn_out: i32 = -1,
    s_hmx_qsa_out: i32 = -1,
    s_hmx_branch_in: i32 = -1,
    s_hmx_inj_out: i32 = -1,
    s_hmx_inj_in: i32 = -1,
    // Optional grouped-by-expert batched 2-bit MoE prefill buffers (TF_VK_PREFILL_MOE_MB=1 / TF_VK_PREFILL_MB=1).
    moe_mb_on: bool = false,
    b_moe_x_mb: VkBuf = undefined,
    b_moe_act_mb: VkBuf = undefined,
    b_moe_ys_mb: VkBuf = undefined,
    b_moe_tiles: VkBuf = undefined,
    b_moe_tiles_alt: VkBuf = undefined,
    b_moe_pairs: VkBuf = undefined,
    s_moe_gus_mb: i32 = -1,
    s_moe_gus_mb_alt: i32 = -1,
    s_moe_down_mb: i32 = -1,
    s_moe_down_mb_alt: i32 = -1,
    s_moe_ys_in: i32 = -1,
    s_ts_rot_in_mb: i32 = -1,
    s_ts_rot_mid_mb: i32 = -1,
    s_ts_rot_mid_pairs_mb: i32 = -1,
    s_sc_proj_gu_mb: i32 = -1,
    s_sc_proj_gu_mb_alt: i32 = -1,
    s_sc_proj_dn_mb: i32 = -1,
    s_sc_proj_dn_mb_alt: i32 = -1,
    s_moe_gus_mb_sc: i32 = -1,
    s_moe_gus_mb_sc_alt: i32 = -1,
    s_moe_down_mb_sc: i32 = -1,
    s_moe_down_mb_sc_alt: i32 = -1,
    // Optional PR 45 v2 batched INT8 expert prefill (TF_VK_PREFILL_MOE_IDOT=1, default off).
    moe_idot_on: bool = false,
    moe_idot_grain: u32 = 1,
    s_ts_rot_in_q8_mb: i32 = -1,
    s_ts_rot_mid_q8_mb: i32 = -1,
    s_ts_rot_mid_pairs_q8_mb: i32 = -1,
    s_ts_rot_mid_pairs_f32_q8_mb: i32 = -1,
    s_ts_quant_x_mb: i32 = -1,
    s_ts_quant_h_mb: i32 = -1,
    s_ts_quant_h_pairs_mb: i32 = -1,
    s_moe_gus_idot_mb: i32 = -1,
    s_moe_gus_idot_mb_alt: i32 = -1,
    s_moe_down_idot_mb: i32 = -1,
    s_moe_down_idot_mb_alt: i32 = -1,
    s_moe_gus_idot_mb_sc: i32 = -1,
    s_moe_gus_idot_mb_sc_alt: i32 = -1,
    s_moe_down_idot_mb_sc: i32 = -1,
    s_moe_down_idot_mb_sc_alt: i32 = -1,
    // Optional batched QSA prefill (TF_VK_PREFILL_QSA_MB=1 / TF_VK_PREFILL_MB=1).
    qsa_mb_on: bool = false,
    b_qsa_q_mb: VkBuf = undefined,
    // Optional batched GDN prefill (TF_VK_PREFILL_GDN_MB=1 / TF_VK_PREFILL_MB=1).
    gdn_mb_on: bool = false,
    gdn_recur_mode: batch_selftest.GdnRecurMode = .mb,
    b_gdn_front_mb: VkBuf = undefined,
    // Single-submit MTP absorb staging (allocated when mtp != null).
    b_mtp_emb_ck: VkBuf = undefined,
    s_mtp_emb_in: i32 = -1,
    // Optional batched A1/A5 HC + router prefill (TF_VK_PREFILL_HC_MB=1 / TF_VK_PREFILL_MB=1).
    hc_mb_on: bool = false,
    b_hc_normed: VkBuf = undefined,
    b_hc_low: VkBuf = undefined,
    b_mlp_mixed_mb: VkBuf = undefined,
    b_mlp_inj_mb: VkBuf = undefined,
    b_rlog_mb: VkBuf = undefined,
    b_picks_mb: VkBuf = undefined,
    b_wts_mb: VkBuf = undefined,
    s_route_topk_mb: i32 = -1,
    // Batched c_moe rest (shared MLP + combine + writeback) when hc_mb_on & moe_mb_on.
    b_sh_act_mb: VkBuf = undefined,
    b_sh_out_mb: VkBuf = undefined,
    s_combine_mb: i32 = -1,
    s_wb_mb: i32 = -1,
    // Optional batched GPU dense prefill for ternary body (reuses b_hmx_*, b_hc_*, b_sh_* with one shared F32 rot scratch).
    gpu_body_mb: bool = false,
    b_body_rot_mb: VkBuf = undefined,
    s_body_rot_mixed_mb: i32 = -1,
    s_body_rot_attn_out_mb: i32 = -1,
    s_body_rot_mlp_mixed_mb: i32 = -1,
    s_body_rot_hc_low_mb: i32 = -1,
    s_body_rot_sh_act_mb: i32 = -1,
    // Batched MTP absorb staging (64-token L2-hot stripes, KV-only; allocated when q4_mode & mtp != null).
    mtp_abs_on: bool = false,
    mtp_abs_stripe: u32 = 0,
    s_mtp_abs_pre: i32 = -1,
    s_mtp_abs_fce: i32 = -1,
    s_mtp_abs_fch: i32 = -1,
    s_mtp_abs_add: i32 = -1,
    s_mtp_abs_an: i32 = -1,
    s_mtp_abs_ad: i32 = -1,
    s_mtp_abs_au: i32 = -1,
    s_mtp_abs_kv: i32 = -1,
    s_mtp_abs_prep: i32 = -1,
    // Job 1 GPU chunk-wide Phase A batching + decode-once coop s8 dense body (default off).
    gpu_batch_on: bool = false,
    p953_sn64_mb_mode: u8 = 0, // 0=off (32-lane P953_GEMV_MB), 2=PR 82 R2 (4r x 4m 64-lane exact)
    p953_sn64_mb_pipe: u32 = c.VK_PIPE_P953_GEMV_MB,
    batch_fb: BatchFallback = .{},
    s_fb_gdn_in_out: i32 = -1,
    s_fb_qsa_in_out: i32 = -1,
    s_fb_gdn_out_in: i32 = -1,
    s_fb_qsa_out_in: i32 = -1,
    s_fb_branch_out: i32 = -1,
    s_fb_gdn_front_out: i32 = -1,
    s_fb_gdn_front_in: i32 = -1,
    qsa_chunk_on: bool = false,
    qsa_chunk_pipe: u32 = c.VK_PIPE_QSA_ATTN_CHUNK_MB,
    qsa_chunk_min_ctx: u32 = 2049,
    qsa_coop_on: bool = false,
    s_qsa_pack_q_f16: i32 = -1,
    s_qsa_attn_coop_f16: i32 = -1,
    coop_body_on: bool = false,
    coop_min_tok: u32 = 256,
    coop_split_2048x4096: bool = true,
    s_coop_quant_mixed: i32 = -1,
    s_coop_quant_attn: i32 = -1,
    s_coop_quant_rot: i32 = -1,
    s_coop_gemm_gdn: i32 = -1,
    s_coop_gemm_qsa: i32 = -1,
    s_coop_gemm_wout: i32 = -1,
    b_coop_xq: VkBuf = empty_vk_buf,
    b_coop_xsc: VkBuf = empty_vk_buf,
    b_coop_xsum: VkBuf = empty_vk_buf,
    b_coop_wkn: VkBuf = empty_vk_buf,
    b_coop_wsc: VkBuf = empty_vk_buf,
    b_coop_wbi8: VkBuf = empty_vk_buf,
};

const HereticState = struct {
    pack: heretic.HereticPack,
    scale: f32 = 1.0,
    s_attn_proj: i32 = -1,
    s_hmx_attn_proj: i32 = -1,
    s_moe_combine: i32 = -1,
    s_moe_combine_mb: i32 = -1,
    s_gdn_col: i32 = -1,
    s_qsa_col: i32 = -1,
    s_moe_ts_col: i32 = -1,
    s_moe_act_col: i32 = -1,
};

const LoraState = struct {
    adapter: lora.LoraAdapter,
    bf16: bool = false,
    b_w: VkBuf,
    b_h: VkBuf,
    h_half_stride: u32, // float offset for second rank-R scratch slot (shared_expert.up_proj)
    // Decode / M2 / specM / unbatched prefill descriptor sets
    s_a_mixed: i32 = -1,
    s_a_pair_mixed: i32 = -1,
    s_a_gdn_out: i32 = -1,
    s_a_qsa_out: i32 = -1,
    s_a_sh_act: i32 = -1,
    s_b_gdn_in: i32 = -1,
    s_b_branch: i32 = -1,
    s_b_mlp_out: i32 = -1,
    // Chunked prefill (batched GPU / HMX) descriptor sets
    s_a_hmx_mixed: i32 = -1,
    s_a_hmx_attn_out: i32 = -1,
    s_b_hmx_gdn_in: i32 = -1,
    s_b_hmx_branch: i32 = -1,
    s_a_mlp_mixed_mb: i32 = -1,
    s_a_pair_mlp_mixed_mb: i32 = -1,
    s_a_sh_act_mb: i32 = -1,
    s_b_sh_out_mb: i32 = -1,
    // Debug CPU-vs-GPU verification scratch (allocated only when TF_VK_TS_CHECK is active)
    b_chk_x: ?VkBuf = null,
    b_chk_y: ?VkBuf = null,
    b_chk_h: ?VkBuf = null,
    s_chk_a: i32 = -1,
    s_chk_a_pair: i32 = -1,
    s_chk_b: i32 = -1,
    s_chk_sh_gua: i32 = -1,
    s_chk_sh_gua_m2: i32 = -1,
};

pub fn envCacheMb() ?usize {
    if (std.c.getenv("TF_VK_CACHE_MB")) |env| {
        if (std.fmt.parseInt(usize, std.mem.span(env), 10)) |v| return @max(@as(usize, 256), @min(v, 5500)) else |_| {}
    }
    return null;
}

/// Extra memory (MiB) to hold back when sizing the expert cache at engine open time (e.g. KV delta above
/// 4,096 context or vision encoder weights). Reading this once at open time avoids recomputing TF_VK_CACHE_MB
/// from live MemAvailable on every turn while the engine is already loaded.
pub fn envCacheReserveMb() usize {
    if (std.c.getenv("TF_VK_CACHE_RESERVE_MB")) |env| {
        if (std.fmt.parseInt(usize, std.mem.span(env), 10)) |v| return @min(v, 4096) else |_| {}
    }
    return 0;
}

/// When set (e.g. by the Android app), clamp an explicit TF_VK_CACHE_MB against live /proc/meminfo at open time
/// (after any prior engine has been freed). Unset/0 leaves explicit TF_VK_CACHE_MB untouched for CLI runs.
pub fn envCacheSafeClamp() bool {
    if (std.c.getenv("TF_VK_CACHE_SAFE_CLAMP")) |env| {
        const s = std.mem.span(env);
        return s.len > 0 and s[0] != '0';
    }
    return false;
}

pub fn envMtpAllowed() bool {
    if (std.c.getenv("TF_VK_MTP")) |ep| {
        const s = std.mem.span(ep);
        if (s.len > 0 and s[0] == '0') return false;
    }
    return true;
}

pub fn envPinPct() u32 {
    if (std.c.getenv("TF_VK_PIN_PCT")) |ep| {
        if (std.fmt.parseInt(u32, std.mem.span(ep), 10)) |v| return @min(v, 80) else |_| {}
    }
    return 0;
}

pub fn envHeatFile() ?[]const u8 {
    if (std.c.getenv("TF_VK_HEAT_FILE")) |ep| {
        const s = std.mem.span(ep);
        if (s.len > 0) return s;
    }
    return null;
}

fn pickSafeCacheMb(_: std.Io, _: std.mem.Allocator, q4_mode: bool, hmx_prefill: bool) usize {
    const req_mb = envCacheMb();
    const safe_clamp = envCacheSafeClamp();
    if (req_mb) |v| {
        if (!safe_clamp) return v;
    }
    const extra_res: usize = envCacheReserveMb();
    const fd = std.c.open("/proc/meminfo", .{ .ACCMODE = .RDONLY });
    if (fd < 0) return if (req_mb) |v| @min(v, 2048) else 1280;
    defer _ = std.c.close(fd);
    var buf: [4096]u8 = undefined;
    var used: usize = 0;
    while (used < buf.len) {
        const n = std.c.read(fd, buf[used..].ptr, buf.len - used);
        if (n <= 0) break;
        used += @intCast(n);
    }
    var total_mb: usize = 0;
    var avail_mb: usize = 0;
    var it = std.mem.splitScalar(u8, buf[0..used], '\n');
    while (it.next()) |line| {
        if (std.mem.startsWith(u8, line, "MemTotal:")) {
            var tok_it = std.mem.tokenizeScalar(u8, line["MemTotal:".len..], ' ');
            if (tok_it.next()) |kb_s| total_mb = (std.fmt.parseInt(usize, kb_s, 10) catch 0) / 1024;
        } else if (std.mem.startsWith(u8, line, "MemAvailable:")) {
            var tok_it = std.mem.tokenizeScalar(u8, line["MemAvailable:".len..], ' ');
            if (tok_it.next()) |kb_s| avail_mb = (std.fmt.parseInt(usize, kb_s, 10) catch 0) / 1024;
        }
    }
    if (avail_mb > 0) {
        // With Q4_ALL dense (~1.1 GB) + 4096-ctx KV (~88 MiB) + tokenizer (~80 MB), 16 GB phones fit 5458 MB cleanly.
        // On 12 GB phones (total_mb < 13500) with HMX (+860 MB ION weights), cap expert cache at 3584 MB
        // so Android kswapd/zram never evicts engine RSS into swap and causes thermal spikes.
        // On 8 GB phones (total_mb < 9500, e.g. Galaxy S24), cap expert cache at 1280 MB and leave a larger reserve
        // so Android's LMK does not kill the process under memory pressure.
        const is_8gb = total_mb > 0 and total_mb < 9500;
        const cap: usize = if (req_mb != null)
            (if (hmx_prefill and total_mb > 0 and total_mb < 13500) @as(usize, 3584) else 5458)
        else if (is_8gb)
            (if (q4_mode) @as(usize, 1280) else 512)
        else if (total_mb >= 13500)
            5458
        else if (hmx_prefill)
            3584
        else if (q4_mode)
            5458
        else
            2560;
        // The NPU's ~860 MB of ION weights are there whenever HMX prefill is on, whatever the phone's size.
        const hmx_res: usize = if (hmx_prefill) 900 else 0;
        const base_res: usize = if (req_mb != null)
            1536
        else if (is_8gb)
            (if (q4_mode) @as(usize, 1600) else 2500)
        else
            (if (q4_mode) @as(usize, 1500) else 2500);
        const reserve: usize = base_res + hmx_res + extra_res;
        const floor_mb: usize = if (req_mb != null) 256 else if (is_8gb) 384 else 512;
        const safe_max: usize = if (avail_mb <= reserve + floor_mb) floor_mb else @min(cap, avail_mb - reserve);
        if (req_mb) |v| return @max(floor_mb, @min(v, safe_max));
        return safe_max;
    }
    return if (req_mb) |v| @min(v, 2048) else 1280;
}

pub const VkQwen4Engine = struct {
    /// Router keep masks per layer (from a pruned pack); null routes over every expert.
    keep_masks: ?[]KeepMask = null,

    a: std.mem.Allocator,
    model_dir: []u8,
    vk: *anyopaque,
    mc: cfg.Config,
    r: reader_mod.Reader,
    ec: ExpertCache,
    ple_policy: ngram.Policy,
    ple_info: ple_decode.PleInfo,
    ple_tail_toks: [2]u32,
    layers: [40]LayerSets,

    D: u32,
    S: u32,
    W: u32,
    LR: u32,
    CH: u32,
    VW: u32,
    VH: u32,
    NQ: u32,
    NKV: u32,
    HD: u32,
    RD: u32,
    MI: u32,
    NE: u32,
    TK: u32,
    TOPK_NORM_K: u32,
    VOCAB: u32,
    MAX_CTX: u32,
    PW_STRIDE: u32,
    QSA_PW: u32,
    conv_bf16: bool,
    norm_mid_bf16: bool,
    log2_theta: f32,

    has_mtp: bool = false,
    q4_mode: bool = true,
    q4_lm: bool = true,
    p_gemv: u32 = c.VK_PIPE_Q4_GEMV,
    p_gemv_sn: u32 = c.VK_PIPE_Q4_GEMV_SN,
    p_gemv_m2: u32 = c.VK_PIPE_Q4_GEMV_M2,
    p_gemv_sn_m2: u32 = c.VK_PIPE_Q4_GEMV_SN_M2,
    p_lm: u32 = c.VK_PIPE_Q8_GEMV,
    p_lm_m2: u32 = c.VK_PIPE_Q8_GEMV_M2,
    p_sh_gua: u32 = c.VK_PIPE_SHARED_GUA_Q4,
    p_sh_gua_m2: u32 = c.VK_PIPE_SHARED_GUA_Q4_M2,
    p_hc_up: u32 = c.VK_PIPE_HC_UP_MIX_Q4,
    p_hc_up_m2: u32 = c.VK_PIPE_HC_UP_MIX_Q4_M2,
    pf_max: usize = 2,
    async_pf: bool = true,
    pf_guard: bool = true,
    pf_shared_only: bool = false,
    pf_gate: perf_runtime.PrefetchGate = .{},
    mtp: ?MtpSets = null,
    ck: ?ChunkPrefill = null,
    cur_bank: u32 = 0,
    conv_bank: u32 = 0,
    gdn_pending_undo: u32 = 0,
    mtp_pos: u32 = 0,
    mtp_accepted: u64 = 0,
    mtp_rejected: u64 = 0,
    mtp_shortlist_rej: u64 = 0,
    mtp_in_vocab_rej: u64 = 0,
    mtp_shortlist_drafts: u64 = 0,
    mtp_full_vocab_drafts: u64 = 0,
    mtp_chain_hits_cnt: u64 = 0,
    mtp_chain_calls_cnt: u64 = 0,
    mtp_last_draft_vocab: u32 = 0,

    b_h: VkBuf,
    b_picks: VkBuf,
    b_rlog: VkBuf,
    b_ple_emb: VkBuf,
    b_ple_tail: VkBuf,
    b_logits: VkBuf,
    b_am_out: VkBuf,
    b_dry: VkBuf,
    b_pf_logs: VkBuf,
    b_pf_picks: VkBuf,

    s_route_topk: i32,
    s_route_topk_m2: i32 = -1,
    s_route_topk_m2_dual: i32 = -1,
    s_pf_topk: i32 = -1,
    s_pf_topk_t1: i32 = -1,
    s_pf_topk_m2: i32 = -1,
    s_moe_gus: i32,
    s_moe_down: i32,
    s_moe_gus_m2: i32 = -1,
    s_moe_down_m2: i32 = -1,
    ts_on: bool = false,
    hit_overlap: bool = false,
    gdn_pending: bool = false,
    mtp_vocab_cfg: u32 = 65536,
    mtp_hi_misses: u32 = 0,
    last_draft_margin: f32 = 0.0,
    ts_rot_in: u32 = 0,
    ts_rot_mid: u32 = 0,
    s_ts_rot_in: i32 = -1,
    s_ts_gu: i32 = -1,
    s_ts_gu_hit: i32 = -1,
    s_ts_rot_mid: i32 = -1,
    s_ts_dn: i32 = -1,
    s_ts_dn_hit: i32 = -1,
    s_ts_gu_spec_hit: i32 = -1,
    s_ts_dn_spec_hit: i32 = -1,
    s_ts_gu_spec_miss: i32 = -1,
    s_ts_dn_spec_miss: i32 = -1,
    ts_has_sidecars: bool = false,
    ts_has_bitcos: bool = false,
    ts_layer_has_sc: [41]bool = @splat(false),
    ts_max_gu_rank: u32 = 0,
    ts_max_dn_rank: u32 = 0,
    s_ts_sc_proj_gu: i32 = -1,
    s_ts_sc_proj_dn: i32 = -1,
    s_ts_rot_sc_dn: i32 = -1,
    s_ts_gu_sc: i32 = -1,
    s_ts_dn_sc: i32 = -1,
    s_ts_sc_proj_gu_hit: i32 = -1,
    s_ts_sc_proj_dn_hit: i32 = -1,
    s_ts_rot_sc_dn_hit: i32 = -1,
    s_ts_gu_hit_sc: i32 = -1,
    s_ts_dn_hit_sc: i32 = -1,
    s_ts_sc_proj_gu_spec_hit: i32 = -1,
    s_ts_sc_proj_dn_spec_hit: i32 = -1,
    s_ts_gu_spec_hit_sc: i32 = -1,
    s_ts_dn_spec_hit_sc: i32 = -1,
    s_ts_sc_proj_gu_spec_miss: i32 = -1,
    s_ts_sc_proj_dn_spec_miss: i32 = -1,
    s_ts_gu_spec_miss_sc: i32 = -1,
    s_ts_dn_spec_miss_sc: i32 = -1,
    chain_layers_max: u32 = 4,
    b_union_chain: VkBuf = undefined,
    b_ind_chain: VkBuf = undefined,
    s_chain_plan: i32 = -1,
    s_ts_gu_chain: [MAX_CHAIN_SLOTS]i32 = @splat(-1),
    s_ts_dn_chain: [MAX_CHAIN_SLOTS]i32 = @splat(-1),
    s_ts_sc_proj_gu_chain: [MAX_CHAIN_SLOTS]i32 = @splat(-1),
    s_ts_sc_proj_dn_chain: [MAX_CHAIN_SLOTS]i32 = @splat(-1),
    s_ts_rot_sc_dn_chain: [MAX_CHAIN_SLOTS]i32 = @splat(-1),
    s_ts_gu_chain_sc: [MAX_CHAIN_SLOTS]i32 = @splat(-1),
    s_ts_dn_chain_sc: [MAX_CHAIN_SLOTS]i32 = @splat(-1),
    b_spec_tiles_hit: VkBuf = undefined,
    b_spec_pairs_hit: VkBuf = undefined,
    b_spec_tiles_miss: VkBuf = undefined,
    b_spec_pairs_miss: VkBuf = undefined,
    b_ts_xr: VkBuf = undefined,
    b_ts_moe_ys: VkBuf = undefined,
    ts_check_left: u32 = 0,
    gp_front_armed: bool = false,
    lora_gp_armed: bool = false,
    lora_ts_base: u32 = 7,
    ts_signs_in: []i8 = &.{},
    ts_signs_mid: []i8 = &.{},
    // Ternary dense body state (TF_VK_TERNARY_BODY=<body_ts.bin>; all off/unused when unset).
    body_on: bool = false,
    body_all_ts: bool = false,
    p953_legacy: bool = false,
    p953_v3: bool = false,
    p953_gemv_v2: u8 = 1,
    p953_sn_v2: u8 = 2,
    p953_fuse_hc_up: bool = false,
    p953_fuse_mlp_rot: bool = true,
    p953_fuse_v2: bool = false,
    p953_sh_v2: bool = true,
    p953_rot2048_v2: bool = true,
    p953_lora_ovl: bool = true,
    p953_esc4: bool = false,
    p953_deep_chain: bool = false,
    ts_final_down: bool = false,
    ts_final_up: bool = false,
    ts_lm_head: bool = false,
    lm_spec_count: u32 = 0,
    s_lm_head_spec: i32 = -1,
    s_final_up_v2: i32 = -1,
    s_body_rot_ple: i32 = -1,
    s_body_rot_mixed: i32 = -1,
    s_body_rot_gdn_out: i32 = -1,
    s_body_rot_qsa_out: i32 = -1,
    s_body_rot_sh_act: i32 = -1,
    s_body_rot_low: i32 = -1,
    heretic_state: ?HereticState = null,
    lora_state: ?LoraState = null,
    s_combine: i32,
    s_wb: i32,
    s_final_norm: i32,
    s_final_norm_comb: i32 = -1,
    s_final_down: i32,
    s_final_up: i32,
    s_lm_head: i32,
    s_argmax_p1: i32,
    s_argmax_p2: i32,
    s_dry_p0: i32 = -1,
    s_dry_p1: i32 = -1,
    s_dry_p2: i32 = -1,
    s_dry_p3: i32 = -1,

    dry_cfg: dry.Config = .{},
    dry_breakers: [16]u32 = @splat(0),
    dry_n_breakers: usize = 0,
    dry_scratch: ?*dry.Scratch = null,

    s_route_topk_t1: i32 = -1,
    s_moe_gus_t1: i32 = -1,
    s_moe_down_t1: i32 = -1,
    s_combine_t1: i32 = -1,
    s_wb_t1: i32 = -1,
    s_combine_m2: i32 = -1,
    s_wb_m2: i32 = -1,
    s_final_norm_t1: i32 = -1,
    s_final_up_t1: i32 = -1,
    s_argmax_p1_t1: i32 = -1,
    s_argmax_p2_t1: i32 = -1,
    s_argmax_p1_t2: i32 = -1,
    s_argmax_p2_t2: i32 = -1,
    s_argmax_p1_t3: i32 = -1,
    s_argmax_p2_t3: i32 = -1,

    spec_topk: usize = 8,
    spec_max: usize = 2,
    spec_margin: f32 = 0.10,
    hmx_prefill: bool = false,
    want_hmx_prefill: bool = false,
    want_prefill_chunk: u32 = 0,
    want_cache_mb: ?usize = null,
    want_cache_reserve_mb: usize = 0,
    want_cache_safe_clamp: bool = false,
    want_mtp_allowed: bool = true,
    want_pin_pct: u32 = 0,
    thermal_st: c_int = 0,
    step_count: u64 = 0,
    pos: u32 = 0,
    // Every fed token, for prefix reuse and DRY. Sized for the largest window (MAX_CTX_LIMIT in vk_android_chat.zig).
    stepped_ids: [32768]u32 = undefined,
    stepped_len: u32 = 0,

    fn keepOf(eng: *const VkQwen4Engine, L: usize) KeepMask {
        const km = eng.keep_masks orelse return keep_all;
        return if (L < km.len) km[L] else keep_all;
    }

    pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, max_ctx_in: u32) !*VkQwen4Engine {
        // Re-read cached diagnostic env switches on every engine reopen so toggles take effect without app restart.
        step_timing_on = -1;
        gpu_prof_on = -1;
        profile_on = -1;
        if (route_trace_fd >= 0) _ = std.c.close(route_trace_fd);
        route_trace_fd = -2;
        const prof_open = blk_po: {
            if (std.c.getenv("TF_VK_PROFILE")) |ep| {
                const s = std.mem.span(ep);
                break :blk_po s.len > 0 and s[0] != '0';
            }
            break :blk_po false;
        };
        const t_open0: u64 = if (prof_open) nowNs() else 0;
        const exp_bits: u8 = envExpBits();
        const pipes = [_]c.TfVkSpv{
            spv(&spv_hc_wb_norm, 5, 20),
            spv(&spv_q8_gemv, 5, 20),
            spv(&spv_bf16_gemv, 3, 16),
            spv(&spv_hc_up_mix, 6, 12),
            spv(&spv_gdn_front, 4, 12),
            spv(&spv_gdn_recur, 7, 20),
            spv(&spv_writeback, 3, 12),
            spv(&spv_router_route, 5, 12),
            if (exp_bits == 2) spv(&spv_moe_q2, 8, 36) else if (exp_bits == 3) spv(&spv_moe_q3, 8, 36) else spv(&spv_moe_nvfp4, 8, 36),
            spv(&spv_swiglu, 3, 4),
            spv(&spv_shared_gua, 8, 8),
            spv(&spv_moe_combine, 3, 8),
            spv(&spv_qsa_prep, 6, 28),
            spv(&spv_qsa_attn, 5, 20),
            spv(&spv_ple_gate, 7, 12),
            spv(&spv_ple_conv, 5, 12),
            spv(&spv_router_logits, 4, 8),
            spv(&spv_route_topk, 3, 44),
            if (exp_bits == 2) spv(&spv_moe_gate_up_silu_q2, 9, 32) else if (exp_bits == 3) spv(&spv_moe_gate_up_silu_q3, 9, 32) else spv(&spv_moe_gate_up_silu, 9, 32),
            spv(&spv_argmax_p1, 4, 4),
            spv(&spv_argmax_p2, 4, 0),
            spv(&spv_q8_gemv_sn, 5, 20),
            spv(&spv_q8_gemv_m2, 5, 24),
            spv(&spv_q8_gemv_sn_m2, 5, 24),
            spv(&spv_gdn_front_m2, 4, 20),
            spv(&spv_gdn_recur_m2, 8, 32),
            spv(&spv_ple_conv_m2, 5, 16),
            spv(&spv_mtp_pre_norm, 6, 16),
            spv(&spv_mtp_add_fe, 2, 4),
            spv(&spv_q4_gemv, 5, 20),
            spv(&spv_q4_gemv_sn, 5, 20),
            spv(&spv_q4_gemv_m2, 5, 24),
            spv(&spv_q4_gemv_sn_m2, 5, 24),
            if (exp_bits == 2) spv(&spv_moe_gate_up_silu_q2_m2, 8, 36) else if (exp_bits == 3) spv(&spv_moe_gate_up_silu_q3_m2, 8, 36) else spv(&spv_moe_gate_up_silu_m2, 8, 36),
            if (exp_bits == 2) spv(&spv_moe_q2_m2, 7, 36) else if (exp_bits == 3) spv(&spv_moe_q3_m2, 7, 36) else spv(&spv_moe_nvfp4_m2, 7, 36),
            spv(&spv_shared_gua_q4, 8, 8),
            spv(&spv_shared_gua_q4_m2, 8, 8),
            spv(&spv_hc_up_mix_q4, 6, 12),
            spv(&spv_hc_up_mix_q4_m2, 6, 12),
            spv(&spv_router_logits_m2, 4, 12),
            spv(&spv_hc_wb_norm_m2, 5, 28),
            spv(&spv_bf16_gemv_m2, 3, 20),
            spv(&spv_moe_combine_m2, 3, 12),
            spv(&spv_writeback_m2, 3, 16),
            spv(&spv_copy_u32, 2, 12),
            spv(&spv_moe_gate_up_silu_q2_mb, 9, 32),
            spv(&spv_moe_q2_down_mb, 8, 32),
            spv(&spv_qsa_prep_mb, 6, 40),
            spv(&spv_qsa_attn_mb, 5, 32),
            spv(&spv_q4_gemv_sn_mb, 5, 32),
            spv(&spv_bf16_gemv_mb, 3, 28),
            spv(&spv_hc_up_mix_q4_mb, 6, 20),
            spv(&spv_router_logits_mb, 4, 20),
            spv(&spv_route_topk_mb, 3, 60),
            spv(&spv_gdn_front_mb, 4, 28),
            spv(&spv_gdn_recur_mb, 7, 36),
            spv(&spv_shared_gua_q4_mb, 8, 12),
            spv(&spv_dry_penalty, 2, 8),
            spv(&spv_ts_rot_bf16, 3, 12),
            spv(&spv_ts_rot_f32, 3, 12),
            spv(&spv_ts_gate_up_m2, 8, 16),
            spv(&spv_ts_down_m2, 8, 16),
            spv(&spv_ts_gate_up_mb, 9, 16),
            spv(&spv_ts_down_mb, 9, 16),
            spv(&spv_gdn_front_spec, 4, 24),
            spv(&spv_gdn_recur_spec, 8, 36),
            spv(&spv_ple_conv_spec, 5, 20),
            spv(&spv_ts_chain_plan_m2, 4, 92),
            spv(&spv_heretic_attn_proj, 2, 20),
            spv(&spv_heretic_moe_combine, 6, 32),
            spv(&spv_heretic_col_scale, 3, 20),
            spv(&spv_gdn_recur_chunk16, 7, 36),
            spv(&spv_gdn_recur_chunk32, 7, 36),
            spv(&spv_ts_sc_proj_m2, 9, 20),
            spv(&spv_ts_gate_up_m2_sc, 10, 16),
            spv(&spv_ts_down_m2_sc, 10, 16),
            spv(&spv_ts_sc_proj_mb, 10, 20),
            spv(&spv_ts_gate_up_mb_sc, 11, 16),
            spv(&spv_ts_down_mb_sc, 11, 16),
            spv(&spv_ts_quant_i8, 3, 16),
            spv(&spv_ts_rot_bf16_q8, 4, 12),
            spv(&spv_ts_rot_f32_q8, 4, 12),
            spv(&spv_ts_rot_f32_pairs_q8, 5, 20),
            spv(&spv_ts_gate_up_idot_v2_mb, 10, 12),
            spv(&spv_ts_down_idot_v2_mb, 10, 12),
            spv(&spv_ts_gate_up_idot_v2_mb_sc, 12, 12),
            spv(&spv_ts_down_idot_v2_mb_sc, 12, 12),
            spv(&spv_qsa_attn_chunk_mb, 5, 32),
            spv(&spv_q4_quant_bf16_i8, 4, 16),
            spv(&spv_q4_decode_s8, 6, 16),
            spv(&spv_q4_coop_s8_gemm, 7, 32),
            spv(&spv_ts_rot_f32_pairs, 4, 20),
            spv(&spv_ts_rot_f32_pairs_f32_q8, 6, 20),
            spv(&spv_ts_quant_i8_pairs, 4, 24),
            spv(&spv_qsa_attn_chunk_mb_sg64, 5, 32),
            spv(&spv_q4_gemv_sn64_mb, 5, 32),
            spv(&spv_qsa_pack_q_f16, 2, 32),
            spv(&spv_qsa_pack_kv_f16, 4, 16),
            spv(&spv_qsa_attn_coop_f16, 5, 36),
            spv(&spv_lora_a, 3, 32),
            spv(&spv_lora_b_add, 3, 32),
            spv(&spv_shared_gua_q4_lora, 10, 32),
            spv(&spv_shared_gua_lora, 10, 32),
            spv(&spv_gdn_recur_m2, 8, 32),
            spv(&spv_lora_a_pair, 3, 44),
            spv(&spv_shared_gua_q4_m2_lora, 10, 32),
            spv(&spv_q4_gemv_m2_lora, 7, 44),
            spv(&spv_hc_wb_norm_m2_lora, 7, 40),
            spv(&spv_gdn_recur_m2_lora, 10, 44),
            spv(&spv_p953_gemv, 4, 20),
            spv(&spv_p953_gemv_sn, 4, 20),
            spv(&spv_p953_gemv_m2, 4, 24),
            spv(&spv_p953_gemv_sn_m2, 4, 24),
            spv(&spv_p953_gemv_mb, 4, 32),
            spv(&spv_hc_up_mix_p953, 6, 12),
            spv(&spv_hc_up_mix_p953_m2, 5, 12),
            spv(&spv_hc_up_mix_p953_mb, 5, 20),
            spv(&spv_shared_gua_p953, 6, 8),
            spv(&spv_shared_gua_p953_m2, 6, 8),
            spv(&spv_shared_gua_p953_mb, 6, 12),
            spv(&spv_p2731_rows, 4, 20),
            spv(&spv_hc_wb_norm_rot, 7, 28),
            spv(&spv_p953_gemv_rot512, 5, 20),
            spv(&spv_p953_gemv_rot512_m2, 5, 24),
            spv(&spv_p953_gemv_rot512_mb, 5, 32),
            spv(&spv_p953_decode_s8, 5, 16),
            spv(&spv_p953_quant_f32_i8, 4, 16),
            spv(&spv_shared_gua_p953_lora, 8, 32),
            spv(&spv_ts_gate_up_m2_bc, 8, 16),
            spv(&spv_ts_down_m2_bc, 8, 16),
            spv(&spv_ts_gate_up_mb_bc, 9, 16),
            spv(&spv_ts_down_mb_bc, 9, 16),
            spv(&spv_ts_gate_up_m2_sc_bc, 10, 16),
            spv(&spv_ts_down_m2_sc_bc, 10, 16),
            spv(&spv_ts_gate_up_mb_sc_bc, 11, 16),
            spv(&spv_ts_down_mb_sc_bc, 11, 16),
            spv(&spv_hc_wb_norm_rot_lora, 9, 40),
            spv(&spv_p953_gemv_m2_lora, 6, 44),
            spv(&spv_shared_gua_p953_m2_lora, 8, 32),
            spv(&spv_p953_gemv_v2, 4, 20),
            spv(&spv_p953_gemv_m2_v2, 4, 24),
            spv(&spv_p953_gemv_sn_m2_v2, 4, 24),
            spv(&spv_hc_up_mix_p953_m2_v2, 6, 12),
            spv(&spv_hc_up_mix_p953_rot_m2, 8, 16),
            spv(&spv_shared_gua_p953_m2_v2, 6, 8),
            spv(&spv_shared_gua_p953_m2_lora_v2, 8, 32),
            spv(&spv_p953_gemv_m2_lora_v2, 6, 44),
            spv(&spv_ts_rot_bf16_2048, 3, 12),
            spv(&spv_p953_gemv_m2_4r, 4, 24),
            spv(&spv_p953_gemv_sn_m2_1r, 4, 24),
            spv(&spv_p953_gemv_esc4, 4, 20),
            spv(&spv_p953_gemv_esc4_m2, 4, 24),
            spv(&spv_p953_gemv_sn64_mb_r2, 4, 32),
            spv(&spv_p953_gemv_sn64_mb_r2_sg64, 4, 32),
            spv(&spv_hc_up_mix_p953_m2_fast, 5, 12),
            spv(&spv_moe_rot_sc_dn_m2, 11, 24),
            spv(&spv_hc_wb_norm_rot_combine, 9, 32),
            spv(&spv_p953_gemv_rot512_m2_lora, 7, 44),
            spv(&spv_router_logits_m2_dual, 7, 12),
            spv(&spv_route_topk_m2_dual, 6, 84),
            spv(&spv_p953_gemv_sn_inj_m2, 7, 28),
            spv(&spv_p953_gemv_m2_v3, 4, 24),
            spv(&spv_p953_gemv_sn_m2_v3, 4, 24),
            spv(&spv_hc_up_mix_p953_m2_v3, 5, 12),
        };
        const pipe_names = [_][*:0]const u8{
            "hc_wb_norm", "q8_gemv", "bf16_gemv", "hc_up_mix", "gdn_front", "gdn_recur",
            "writeback", "router_route", "moe_down", "swiglu", "shared_gua", "moe_combine",
            "qsa_prep", "qsa_attn", "ple_gate", "ple_conv", "router_logits", "route_topk",
            "moe_gus", "argmax_p1", "argmax_p2", "q8_gemv_sn", "q8_gemv_m2", "q8_gemv_sn_m2",
            "gdn_front_m2", "gdn_recur_m2", "ple_conv_m2", "mtp_pre_norm", "mtp_add_fe",
            "q4_gemv", "q4_gemv_sn", "q4_gemv_m2", "q4_gemv_sn_m2", "moe_gus_m2", "moe_down_m2",
            "shared_gua_q4", "shared_gua_q4_m2", "hc_up_mix_q4", "hc_up_mix_q4_m2",
            "router_logits_m2", "hc_wb_norm_m2", "bf16_gemv_m2", "moe_combine_m2", "writeback_m2",
            "copy_u32", "moe_gus_mb", "moe_down_mb", "qsa_prep_mb", "qsa_attn_mb",
            "q4_gemv_sn_mb", "bf16_gemv_mb", "hc_up_mix_q4_mb", "router_logits_mb",
            "route_topk_mb", "gdn_front_mb", "gdn_recur_mb", "shared_gua_q4_mb", "dry_penalty",
            "ts_rot_bf16", "ts_rot_f32", "ts_gate_up_m2", "ts_down_m2", "ts_gate_up_mb",
            "ts_down_mb", "gdn_front_spec", "gdn_recur_spec", "ple_conv_spec", "ts_chain_plan_m2",
            "heretic_attn_proj", "heretic_moe_combine", "heretic_col_scale", "gdn_recur_chunk16",
            "gdn_recur_chunk32", "ts_sc_proj_m2", "ts_gate_up_m2_sc", "ts_down_m2_sc",
            "ts_sc_proj_mb", "ts_gate_up_mb_sc", "ts_down_mb_sc", "ts_quant_i8",
            "ts_rot_bf16_q8", "ts_rot_f32_q8", "ts_rot_f32_pairs_q8", "ts_gate_up_idot_v2_mb",
            "ts_down_idot_v2_mb", "ts_gate_up_idot_v2_mb_sc", "ts_down_idot_v2_mb_sc",
            "qsa_attn_chunk_mb", "q4_quant_bf16_i8", "q4_decode_s8", "q4_coop_s8_gemm",
            "ts_rot_f32_pairs", "ts_rot_f32_pairs_f32_q8", "ts_quant_i8_pairs",
            "qsa_attn_chunk_mb_sg64", "q4_gemv_sn64_mb", "qsa_pack_q_f16", "qsa_pack_kv_f16",
            "qsa_attn_coop_f16", "lora_a", "lora_b_add", "shared_gua_q4_lora", "shared_gua_lora",
            "gdn_recur_m2_dyn", "lora_a_pair", "shared_gua_q4_m2_lora", "q4_gemv_m2_lora",
            "hc_wb_norm_m2_lora", "gdn_recur_m2_lora", "p953_gemv", "p953_gemv_sn",
            "p953_gemv_m2", "p953_gemv_sn_m2", "p953_gemv_mb", "hc_up_mix_p953",
            "hc_up_mix_p953_m2", "hc_up_mix_p953_mb", "shared_gua_p953", "shared_gua_p953_m2",
            "shared_gua_p953_mb", "p2731_rows", "hc_wb_norm_rot", "p953_gemv_rot512",
            "p953_gemv_rot512_m2", "p953_gemv_rot512_mb", "p953_decode_s8", "p953_quant_f32_i8",
            "shared_gua_p953_lora", "ts_gate_up_m2_bc", "ts_down_m2_bc", "ts_gate_up_mb_bc",
            "ts_down_mb_bc", "ts_gate_up_m2_sc_bc", "ts_down_m2_sc_bc", "ts_gate_up_mb_sc_bc",
            "ts_down_mb_sc_bc", "hc_wb_norm_rot_lora", "p953_gemv_m2_lora",
            "shared_gua_p953_m2_lora", "p953_gemv_v2", "p953_gemv_m2_v2", "p953_gemv_sn_m2_v2",
            "hc_up_mix_p953_m2_v2", "hc_up_mix_p953_rot_m2", "shared_gua_p953_m2_v2",
            "shared_gua_p953_m2_lora_v2", "p953_gemv_m2_lora_v2", "ts_rot_bf16_2048",
            "p953_gemv_m2_4r", "p953_gemv_sn_m2_1r", "p953_gemv_esc4", "p953_gemv_esc4_m2",
            "p953_gemv_sn64_mb_r2", "p953_gemv_sn64_mb_r2_sg64", "hc_up_mix_p953_m2_fast",
            "moe_rot_sc_dn_m2", "hc_wb_norm_rot_combine", "p953_gemv_rot512_m2_lora",
            "router_logits_m2_dual", "route_topk_m2_dual", "p953_gemv_sn_inj_m2",
            "p953_gemv_m2_v3", "p953_gemv_sn_m2_v3", "hc_up_mix_p953_m2_v3",
        };
        comptime {
            std.debug.assert(pipe_names.len == pipes.len);
        }
        const vk = c.tf_vk_l0_open(&pipes, pipes.len) orelse return error.VkOpenFailed;
        errdefer c.tf_vk_l0_close(vk);
        c.tf_vk_l0_kprof_set_names(vk, &pipe_names, pipe_names.len);
        batch_selftest.runRequestedAtOpen(a, &pipes);
        const t_after_vk_open: u64 = if (prof_open) nowNs() else 0;

        var p: cfg.Problem = .{};
        const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
        defer a.free(cfg_path);
        const cfg_txt = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(1 << 24));
        defer a.free(cfg_txt);
        var mc = try cfg.parse(a, cfg_txt, &p);
        errdefer mc.deinit();

        var r = try reader_mod.Reader.open(a, io, dir, &mc, &p);
        errdefer r.close();

        const q4_mode: bool = blk: {
            if (std.c.getenv("TF_VK_Q4")) |ep| {
                if (std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '0') break :blk false;
            }
            break :blk true;
        };
        const q4_lm: bool = blk: {
            if (std.c.getenv("TF_VK_Q4_LM")) |ep| {
                if (std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '0') break :blk false;
                if (std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '1') break :blk true;
            }
            break :blk q4_mode;
        };
        const p_gemv: u32 = if (q4_mode) c.VK_PIPE_Q4_GEMV else c.VK_PIPE_Q8_GEMV;
        const p_gemv_sn: u32 = if (q4_mode) c.VK_PIPE_Q4_GEMV_SN else c.VK_PIPE_Q8_GEMV_SN;
        const p_gemv_m2: u32 = if (q4_mode) c.VK_PIPE_Q4_GEMV_M2 else c.VK_PIPE_Q8_GEMV_M2;
        const p_gemv_sn_m2: u32 = if (q4_mode) c.VK_PIPE_Q4_GEMV_SN_M2 else c.VK_PIPE_Q8_GEMV_SN_M2;
        const p_lm: u32 = if (q4_lm) c.VK_PIPE_Q4_GEMV else c.VK_PIPE_Q8_GEMV;
        const p_lm_m2: u32 = if (q4_lm) c.VK_PIPE_Q4_GEMV_M2 else c.VK_PIPE_Q8_GEMV_M2;
        const p_sh_gua: u32 = if (q4_mode) c.VK_PIPE_SHARED_GUA_Q4 else c.VK_PIPE_SHARED_GUA;
        const p_sh_gua_m2: u32 = if (q4_mode) c.VK_PIPE_SHARED_GUA_Q4_M2 else c.VK_PIPE_SHARED_GUA;
        const p_hc_up: u32 = if (q4_mode) c.VK_PIPE_HC_UP_MIX_Q4 else c.VK_PIPE_HC_UP_MIX;
        const p_hc_up_m2: u32 = if (q4_mode) c.VK_PIPE_HC_UP_MIX_Q4_M2 else c.VK_PIPE_HC_UP_MIX;
        var pf_max: usize = 2;
        if (std.c.getenv("TF_VK_PF_MAX")) |ep| pf_max = @min(@as(usize, 8), std.fmt.parseInt(usize, std.mem.span(ep), 10) catch 2);
        var async_pf: bool = true;
        if (std.c.getenv("TF_VK_ASYNC_PF")) |ea| {
            if (std.mem.eql(u8, std.mem.span(ea), "0")) async_pf = false;
        }
        var pf_guard: bool = true;
        if (std.c.getenv("TF_VK_PF_GUARD")) |eg| {
            if (std.mem.eql(u8, std.mem.span(eg), "0")) pf_guard = false;
        }
        var pf_shared_only: bool = false;
        if (std.c.getenv("TF_VK_PF_SHARED_ONLY")) |es| {
            if (std.mem.span(es).len > 0 and std.mem.span(es)[0] != '0') pf_shared_only = true;
        }
        var pf_auto: bool = false;
        var pf_auto_steps: u32 = 2;
        if (std.c.getenv("TF_VK_PF_AUTO")) |ea| {
            const s = std.mem.span(ea);
            if (s.len > 0 and s[0] != '0') {
                pf_auto = true;
                const parsed = std.fmt.parseInt(u32, s, 10) catch 2;
                pf_auto_steps = if (parsed <= 1) 2 else @min(parsed, 16);
            }
        }

        const cache_mb = pickSafeCacheMb(io, a, q4_mode, envHmxPrefill() and envPrefillChunk() > 0);
        const D: u32 = @intCast(mc.hidden);
        const S: u32 = @intCast(mc.streams);
        const W: u32 = D * S;
        const LR: u32 = @intCast(mc.lowrank);
        const CH: u32 = @intCast(mc.convWidth());
        const VW: u32 = @intCast(mc.valueWidth());
        const VH: u32 = @intCast(mc.value_heads);
        const PW: u32 = CH + VW + 2 * VH;
        const NQ: u32 = @intCast(mc.heads);
        const NKV: u32 = @intCast(mc.kv_heads);
        const HD: u32 = @intCast(mc.head_dim);
        const RD: u32 = @intCast(mc.rotary);
        const QSA_PW: u32 = NQ * 2 * HD + 2 * NKV * HD;
        const MI: u32 = @intCast(mc.intermediate);
        const NE: u32 = @intCast(mc.experts);
        const default_tk: u32 = @intCast(mc.top_k);
        const TK: u32 = blk_tk: {
            if (std.c.getenv("TF_VK_TOPK")) |ep| {
                if (std.fmt.parseInt(u32, std.mem.span(ep), 10)) |v| {
                    if (v >= 1 and v <= default_tk and v <= 16) break :blk_tk v;
                } else |_| {}
            }
            break :blk_tk default_tk;
        };
        // Optional wider denominator for top-k softmax weights (matches tritspeed PR 55 / TRITSPEED_TOPK_NORM_K):
        // e.g. TF_VK_TOPK=6 + TF_VK_TOPK_NORM_K=8 (or TRITSPEED_TOPK_NORM_K=8) divides kept top-6 weights by the top-8 sum.
        const TOPK_NORM_K: u32 = blk_nk: {
            const raw = std.c.getenv("TF_VK_TOPK_NORM_K") orelse std.c.getenv("TRITSPEED_TOPK_NORM_K");
            if (raw) |ep| {
                if (std.fmt.parseInt(u32, std.mem.span(ep), 10)) |v| {
                    if (v > TK and v <= NE) break :blk_nk v;
                } else |_| {}
            }
            break :blk_nk 0;
        };
        const VOCAB: u32 = @intCast(mc.vocab);
        const MAX_CTX: u32 = @max(@as(u32, 256), max_ctx_in);
        const centered = mc.norm_weights == .hf_gamma;
        const conv_bf16 = (r.header.get("model.language_model.layers.0.linear_attn.conv1d.weight") orelse return error.MissingTensor).dtype == .bf16;
        const norm_mid_bf16 = (r.header.get("model.language_model.layers.0.linear_attn.norm.weight") orelse return error.MissingTensor).dtype == .bf16;
        const log2_theta: f32 = @floatCast(@log2(mc.theta));

        const PW_STRIDE: u32 = ((PW + 127) / 128) * 128;
        const want_mtp: bool = blk: {
            if (std.c.getenv("TF_VK_MTP")) |ep| {
                if (std.mem.span(ep).len > 0 and std.mem.span(ep)[0] == '0') break :blk false;
            }
            const sc_path = std.fmt.allocPrintSentinel(a, "{s}/mtp_experts_nvfp4.safetensors", .{dir}, 0) catch break :blk false;
            defer a.free(sc_path);
            const fd = std.c.open(sc_path.ptr, .{ .ACCMODE = .RDONLY });
            if (fd >= 0) {
                _ = std.c.close(fd);
                break :blk true;
            }
            break :blk false;
        };
        const m4_mult: usize = if (want_mtp) 4 else 1;

        const ck_tok_pre = envPrefillChunk();
        const req_hmx_prefill: bool = envHmxPrefill();

        // Optional full-ternary dense body (TF_VK_TERNARY_BODY=<body_ts.bin>).
        // Without it, every path stays 100% identical to baseline.
        // With it, NPU prefill (TF_VK_HMX_PREFILL=1) is refused at engine open because HMX packs 4-bit only.
        const p953_legacy: bool = envP953Bool("TF_VK_P953_LEGACY", false);
        const p953_fast_def: bool = !p953_legacy;
        const p953_fuse_v2_req: bool = !p953_legacy and envP953Bool("TF_VK_P953_FUSE_V2", false);
        const p953_v3: bool = !p953_legacy and envP953Bool("TF_VK_P953_V3", false);
        const p953_gemv_v2: u8 = envP953U8("TF_VK_P953_GEMV_V2", if (p953_v3) 3 else if (p953_fast_def) 1 else 0, 3);
        const p953_sn_v2: u8 = envP953U8("TF_VK_P953_SN_V2", if (p953_v3 and !p953_fuse_v2_req) 3 else if (p953_fast_def) 2 else 0, 3);
        const p953_fuse_hc_up: bool = envP953Bool("TF_VK_P953_FUSE_HC_UP", p953_fuse_v2_req);
        const p953_fuse_mlp_rot: bool = envP953Bool("TF_VK_P953_FUSE_MLP_ROT", p953_fast_def);
        const p953_sh_v2: bool = envP953Bool("TF_VK_P953_SH_V2", p953_fast_def);
        const p953_rot2048_v2: bool = envP953Bool("TF_VK_P953_ROT2048_V2", p953_fast_def);
        const p953_lora_ovl: bool = envP953Bool("TF_VK_P953_LORA_OVL", p953_fast_def);
        const p953_esc4: bool = envP953Bool("TF_VK_P953_ESC4", false);
        const p953_deep_chain: bool = envP953Bool("TF_VK_P953_DEEP_CHAIN", false);
        const p953_sn64_mb_req: u8 = envP953Sn64MbMode(p953_legacy);
        var body_pack_opt: ?ts_body.BodyPack = null;
        defer if (body_pack_opt) |*bp| bp.close();
        if (std.c.getenv("TF_VK_TERNARY_BODY")) |tb_env| {
            const tb_s = std.mem.span(tb_env);
            if (tb_s.len > 0) {
                if (req_hmx_prefill) {
                    std.debug.print("VK_TERNARY_BODY REFUSE: TF_VK_HMX_PREFILL=1 is unsupported with TF_VK_TERNARY_BODY (disable NPU prefill to use GPU batched prefill)\n", .{});
                    return error.TernaryBodyHmxUnsupported;
                }
                body_pack_opt = try ts_body.BodyPack.open(a, tb_env);
                var p_id: u32 = c.VK_PIPE_P953_GEMV;
                while (p_id <= c.VK_PIPE_P953_GEMV_ROT512_MB) : (p_id += 1) {
                    if (c.tf_vk_l0_compile_pipe(vk, p_id) != 0) return error.VkPipeCompileFailed;
                }
                if (p953_esc4) {
                    if (c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_P953_GEMV_ESC4) != 0 or
                        c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_P953_GEMV_ESC4_M2) != 0) return error.VkPipeCompileFailed;
                } else if (p953_gemv_v2 == 3) {
                    if (c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_P953_GEMV_V2) != 0 or
                        c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_P953_GEMV_M2_V3) != 0) return error.VkPipeCompileFailed;
                } else if (p953_gemv_v2 == 2) {
                    if (c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_P953_GEMV_V2) != 0 or
                        c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_P953_GEMV_M2_V2) != 0) return error.VkPipeCompileFailed;
                } else if (p953_gemv_v2 == 1) {
                    if (c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_P953_GEMV_V2) != 0 or
                        c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_P953_GEMV_M2_4R) != 0) return error.VkPipeCompileFailed;
                }
                if (p953_sn_v2 == 3) {
                    if (c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_P953_GEMV_SN_M2_V3) != 0) return error.VkPipeCompileFailed;
                } else if (p953_sn_v2 == 2) {
                    if (c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_P953_GEMV_SN_M2_V2) != 0) return error.VkPipeCompileFailed;
                } else if (p953_sn_v2 == 1) {
                    if (c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_P953_GEMV_SN_M2_1R) != 0) return error.VkPipeCompileFailed;
                }
                if (p953_fuse_hc_up) {
                    if (c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_HC_UP_MIX_P953_M2_V2) != 0) return error.VkPipeCompileFailed;
                } else if (p953_v3) {
                    if (c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_HC_UP_MIX_P953_M2_V3) != 0) return error.VkPipeCompileFailed;
                } else if (p953_fast_def) {
                    if (c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_HC_UP_MIX_P953_M2_FAST) != 0) return error.VkPipeCompileFailed;
                }
                if (p953_sh_v2) {
                    if (c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_SHARED_GUA_P953_M2_V2) != 0) return error.VkPipeCompileFailed;
                }
                if (p953_rot2048_v2) {
                    if (c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_TS_ROT_BF16_2048) != 0) return error.VkPipeCompileFailed;
                }
                if (p953_fuse_v2_req) {
                    if (c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_HC_UP_MIX_P953_ROT_M2) != 0 or
                        c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_TS_ROT_SC_DN_M2) != 0 or
                        c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_HC_WB_NORM_ROT_COMBINE) != 0 or
                        c.tf_vk_l0_compile_pipe_spec_u32(vk, c.VK_PIPE_P953_GEMV_ROT512_M2_LORA, 0) != 0 or
                        c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_ROUTER_LOGITS_M2_DUAL) != 0 or
                        c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_ROUTE_TOPK_M2_DUAL) != 0 or
                        c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_P953_GEMV_SN_INJ_M2) != 0)
                    {
                        return error.VkPipeCompileFailed;
                    }
                }
                std.debug.print(
                    "VK_TERNARY_BODY loaded: {s} ({d} matrices, {d} sign vectors, legacy={d} v3={d} gemv_v2={d} sn_v2={d} fuse_hc_up={d} fuse_mlp_rot={d} fuse_v2={d} sh_v2={d} rot2048_v2={d} lora_ovl={d} sn64_mb={d} deep_chain={d} esc4={d})\n",
                    .{
                        tb_s,
                        body_pack_opt.?.hdr.n_matrices,
                        body_pack_opt.?.hdr.n_signs,
                        @intFromBool(p953_legacy),
                        @intFromBool(p953_v3),
                        p953_gemv_v2,
                        p953_sn_v2,
                        @intFromBool(p953_fuse_hc_up),
                        @intFromBool(p953_fuse_mlp_rot),
                        @intFromBool(p953_fuse_v2_req),
                        @intFromBool(p953_sh_v2),
                        @intFromBool(p953_rot2048_v2),
                        @intFromBool(p953_lora_ovl),
                        p953_sn64_mb_req,
                        @intFromBool(p953_deep_chain),
                        @intFromBool(p953_esc4),
                    },
                );
            }
        }
        const body_pack_ptr: ?*const ts_body.BodyPack = if (body_pack_opt) |*bp| bp else null;
        const body_on: bool = (body_pack_ptr != null);
        const p953_fuse_v2: bool = body_on and p953_fuse_v2_req;

        var want_hmx_prefill: bool = (!body_on and ck_tok_pre > 0 and q4_mode and req_hmx_prefill and c.tf_hmx_init() == 0);

        const b_h = try VkBuf.alloc(vk, m4_mult * W * 2);
        const b_normed = try VkBuf.alloc(vk, m4_mult * W * 2);
        const b_low = try VkBuf.alloc(vk, m4_mult * LR * 2);
        const b_inj = try VkBuf.alloc(vk, if (want_mtp) 4 * INJ_STRIDE_B else S * 2);
        const b_mixed = try VkBuf.alloc(vk, m4_mult * D * 2);
        const b_gdn_in = try VkBuf.alloc(vk, if (want_mtp) 4 * PW_STRIDE * 2 else PW * 2);
        const b_gdn_front = try VkBuf.alloc(vk, m4_mult * CH * 4);
        const b_gdn_out = try VkBuf.alloc(vk, m4_mult * VW * 2);
        const b_qsa_in = try VkBuf.alloc(vk, m4_mult * QSA_PW * 2);
        const b_qsa_q = try VkBuf.alloc(vk, m4_mult * NQ * HD * 2);
        const b_qsa_out = try VkBuf.alloc(vk, m4_mult * NQ * HD * 2);
        const b_branch = try VkBuf.alloc(vk, m4_mult * D * 2);
        const b_rlog = try VkBuf.alloc(vk, if (want_mtp) 4 * RLOG_STRIDE_B else (NE + 1) * 4);
        const b_picks = try VkBuf.alloc(vk, if (want_mtp) 4 * PICKS_STRIDE_B else (TK + 1) * 4);
        const b_wts = try VkBuf.alloc(vk, if (want_mtp) 4 * PICKS_STRIDE_B else (TK + 1) * 4);
        const b_am_pv = try VkBuf.alloc(vk, m4_mult * 256 * 4);
        const b_am_pi = try VkBuf.alloc(vk, m4_mult * 256 * 4);
        const b_am_pnf = try VkBuf.alloc(vk, m4_mult * 256 * 4);
        const b_am_out = try VkBuf.alloc(vk, if (want_mtp) 1024 else 16);
        const b_pf_logs = try VkBuf.alloc(vk, if (want_mtp) 2 * RLOG_STRIDE_B else (NE + 1) * 4);
        const b_pf_picks = try VkBuf.alloc(vk, if (want_mtp) 2 * PICKS_STRIDE_B else (TK + 1) * 4);
        const b_pf_wts = try VkBuf.alloc(vk, if (want_mtp) 2 * PICKS_STRIDE_B else (TK + 1) * 4);
        var wr_ids: [40]i32 = @splat(-1);
        var wg_ids: [40]i32 = @splat(-1);
        var an_ids: [40]i32 = @splat(-1);
        var ad_w_ids: [40]i32 = @splat(-1);
        var ad_s_ids: [40]i32 = @splat(-1);
        var ad_b_ids: [40]i32 = @splat(-1);
        var ai_ids: [40]i32 = @splat(-1);
        var au_w_ids: [40]i32 = @splat(-1);
        var au_s_ids: [40]i32 = @splat(-1);
        var au_b_ids: [40]i32 = @splat(-1);
        var mn_ids: [40]i32 = @splat(-1);
        var md_w_ids: [40]i32 = @splat(-1);
        var md_s_ids: [40]i32 = @splat(-1);
        var md_b_ids: [40]i32 = @splat(-1);
        var mi_ids: [40]i32 = @splat(-1);
        var mu_w_ids: [40]i32 = @splat(-1);
        var mu_s_ids: [40]i32 = @splat(-1);
        var mu_b_ids: [40]i32 = @splat(-1);
        const b_moe_act = try VkBuf.alloc(vk, m4_mult * TK * MI * 2);
        const b_moe_ys = try VkBuf.alloc(vk, m4_mult * TK * D * 2);
        const b_sh_act = try VkBuf.alloc(vk, m4_mult * MI * 2);
        const b_mlp_out = try VkBuf.alloc(vk, m4_mult * D * 2);
        const b_ple_emb = try VkBuf.alloc(vk, m4_mult * mc.ple_dim * 2);
        const b_ple_kv = try VkBuf.alloc(vk, m4_mult * (W + D) * 2);
        const b_ple_gated = try VkBuf.alloc(vk, m4_mult * W * 2);
        const b_ple_normed = try VkBuf.alloc(vk, m4_mult * W * 2);
        const b_ple_tail = try VkBuf.alloc(vk, (if (want_mtp) @as(usize, 5) else 1) * (mc.ple_conv - 1) * mc.ngram * W * 2);
        @memset(b_ple_tail.asU16(), 0);
        const b_logits = try VkBuf.alloc(vk, m4_mult * VOCAB * 2);
        // 4 slots * 64 entries * 8 bytes = 2048 bytes (each slot 512-byte aligned)
        const b_dry = try VkBuf.alloc(vk, 4 * dry.MAX_CANDIDATES * @sizeOf(dry.Candidate));

        const ts_info = try openTsPack(a, D, MI, NE);
        if (ts_info != null and exp_bits != 4) return error.TsPackNeedsDefaultBits;
        var ec = try ExpertCache.init(
            a,
            vk,
            cache_mb,
            MI,
            D,
            exp_bits,
            if (ts_info) |t| t.stride else 0,
            if (ts_info) |t| t.stride_one else 0,
            if (ts_info) |t| t.stride_two else 0,
            if (ts_info) |t| t.has_sidecars else false,
            if (ts_info) |t| t.has_bitcos else false,
            if (ts_info) |t| t.ents else &.{},
            if (ts_info) |t| t.n_one else 0,
            if (ts_info) |t| t.n_two else 0,
        );
        var ts_sets: [10]i32 = @splat(-1);
        var ts_sc_sets: [16]i32 = @splat(-1);
        var ts_bufs: [2]VkBuf = undefined;
        var spec_tile_bufs: [4]VkBuf = undefined;
        var chain_bufs: [2]VkBuf = undefined;
        var s_chain_plan: i32 = -1;
        var s_ts_gu_chain: [MAX_CHAIN_SLOTS]i32 = @splat(-1);
        var s_ts_dn_chain: [MAX_CHAIN_SLOTS]i32 = @splat(-1);
        var s_ts_sc_proj_gu_chain: [MAX_CHAIN_SLOTS]i32 = @splat(-1);
        var s_ts_sc_proj_dn_chain: [MAX_CHAIN_SLOTS]i32 = @splat(-1);
        var s_ts_rot_sc_dn: i32 = -1;
        var s_ts_rot_sc_dn_hit: i32 = -1;
        var s_ts_rot_sc_dn_chain: [MAX_CHAIN_SLOTS]i32 = @splat(-1);
        var s_ts_gu_chain_sc: [MAX_CHAIN_SLOTS]i32 = @splat(-1);
        var s_ts_dn_chain_sc: [MAX_CHAIN_SLOTS]i32 = @splat(-1);
        var ts_sin_id: i32 = -1;
        var ts_smid_id: i32 = -1;
        var b_ts_h_id: i32 = -1;
        if (ts_info) |t| {
            ec.ts_on = true;
            ec.ts_fd = t.fd;
            ec.ts_dir_fd = t.dir_fd;
            ec.ts_ents = t.ents;
            ec.ts_part_max = t.part_max;
            ec.ts_source_sig = t.source_sig;
            const b_ts_xr = try VkBuf.alloc(vk, 4 * D * 4);
            const b_ts_h = try VkBuf.alloc(vk, 4 * TK * MI * 4);
            b_ts_h_id = b_ts_h.id;
            const b_ts_hr = try VkBuf.alloc(vk, 4 * TK * MI * 4);
            const b_ts_sin = try VkBuf.alloc(vk, D);
            const b_ts_smid = try VkBuf.alloc(vk, MI);
            const b_st_hit = try VkBuf.alloc(vk, 32 * 16);
            const b_sp_hit = try VkBuf.alloc(vk, 32 * 8);
            const b_st_miss = try VkBuf.alloc(vk, 32 * 16);
            const b_sp_miss = try VkBuf.alloc(vk, 32 * 8);
            const b_union_chain = try VkBuf.alloc(vk, MAX_CHAIN_SLOTS * 16 * 16);
            const b_ind_chain = try VkBuf.alloc(vk, MAX_CHAIN_SLOTS * 160 * 4);
            @memset(b_ind_chain.asU32(), 0);
            chain_bufs = .{ b_union_chain, b_ind_chain };
            spec_tile_bufs = .{ b_st_hit, b_sp_hit, b_st_miss, b_sp_miss };
            ts_sin_id = b_ts_sin.id;
            ts_smid_id = b_ts_smid.id;
            @memcpy(b_ts_sin.ptr[0..D], @as([]const u8, @ptrCast(t.signs_in)));
            @memcpy(b_ts_smid.ptr[0..MI], @as([]const u8, @ptrCast(t.signs_mid)));
            ts_bufs = .{ b_ts_xr, b_moe_ys };
            if (t.has_bitcos) {
                var bc_id: u32 = c.VK_PIPE_TS_GATE_UP_M2_BC;
                while (bc_id <= c.VK_PIPE_TS_DOWN_MB_SC_BC) : (bc_id += 1) {
                    if (c.tf_vk_l0_compile_pipe(vk, bc_id) != 0) return error.VkPipeCompileFailed;
                }
            }
            const p_ts_gu_m2: u32 = if (t.has_bitcos) c.VK_PIPE_TS_GATE_UP_M2_BC else c.VK_PIPE_TS_GATE_UP_M2;
            const p_ts_dn_m2: u32 = if (t.has_bitcos) c.VK_PIPE_TS_DOWN_M2_BC else c.VK_PIPE_TS_DOWN_M2;
            const p_ts_gu_mb: u32 = if (t.has_bitcos) c.VK_PIPE_TS_GATE_UP_MB_BC else c.VK_PIPE_TS_GATE_UP_MB;
            const p_ts_dn_mb: u32 = if (t.has_bitcos) c.VK_PIPE_TS_DOWN_MB_BC else c.VK_PIPE_TS_DOWN_MB;
            const p_ts_gu_m2_sc: u32 = if (t.has_bitcos) c.VK_PIPE_TS_GATE_UP_M2_SC_BC else c.VK_PIPE_TS_GATE_UP_M2_SC;
            const p_ts_dn_m2_sc: u32 = if (t.has_bitcos) c.VK_PIPE_TS_DOWN_M2_SC_BC else c.VK_PIPE_TS_DOWN_M2_SC;
            const p_ts_gu_mb_sc: u32 = if (t.has_bitcos) c.VK_PIPE_TS_GATE_UP_MB_SC_BC else c.VK_PIPE_TS_GATE_UP_MB_SC;
            const p_ts_dn_mb_sc: u32 = if (t.has_bitcos) c.VK_PIPE_TS_DOWN_MB_SC_BC else c.VK_PIPE_TS_DOWN_MB_SC;
            ts_sets[0] = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_BF16, &[_]i32{ b_mixed.id, b_ts_sin.id, b_ts_xr.id }, 3);
            ts_sets[1] = c.tf_vk_l0_make_set(vk, p_ts_gu_m2, &[_]i32{ b_ts_xr.id, ec.b_w0.id, ec.b_w1.id, ec.b_union.id, ec.b_ts_sinfo.id, b_ts_h.id, ec.b_w2.id, ec.b_w3.id }, 8);
            ts_sets[2] = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_F32, &[_]i32{ b_ts_h.id, b_ts_smid.id, b_ts_hr.id }, 3);
            ts_sets[3] = c.tf_vk_l0_make_set(vk, p_ts_dn_m2, &[_]i32{ b_ts_hr.id, ec.b_w0.id, ec.b_w1.id, ec.b_union.id, ec.b_ts_sinfo.id, b_moe_ys.id, ec.b_w2.id, ec.b_w3.id }, 8);
            ts_sets[4] = c.tf_vk_l0_make_set(vk, p_ts_gu_m2, &[_]i32{ b_ts_xr.id, ec.b_w0.id, ec.b_w1.id, ec.b_union_hit.id, ec.b_ts_sinfo.id, b_ts_h.id, ec.b_w2.id, ec.b_w3.id }, 8);
            ts_sets[5] = c.tf_vk_l0_make_set(vk, p_ts_dn_m2, &[_]i32{ b_ts_hr.id, ec.b_w0.id, ec.b_w1.id, ec.b_union_hit.id, ec.b_ts_sinfo.id, b_moe_ys.id, ec.b_w2.id, ec.b_w3.id }, 8);
            ts_sets[6] = c.tf_vk_l0_make_set(vk, p_ts_gu_mb, &[_]i32{ b_ts_xr.id, ec.b_w0.id, ec.b_w1.id, b_st_hit.id, b_sp_hit.id, ec.b_ts_sinfo.id, b_ts_h.id, ec.b_w2.id, ec.b_w3.id }, 9);
            ts_sets[7] = c.tf_vk_l0_make_set(vk, p_ts_dn_mb, &[_]i32{ b_ts_hr.id, ec.b_w0.id, ec.b_w1.id, b_st_hit.id, b_sp_hit.id, ec.b_ts_sinfo.id, b_moe_ys.id, ec.b_w2.id, ec.b_w3.id }, 9);
            ts_sets[8] = c.tf_vk_l0_make_set(vk, p_ts_gu_mb, &[_]i32{ b_ts_xr.id, ec.b_w0.id, ec.b_w1.id, b_st_miss.id, b_sp_miss.id, ec.b_ts_sinfo.id, b_ts_h.id, ec.b_w2.id, ec.b_w3.id }, 9);
            ts_sets[9] = c.tf_vk_l0_make_set(vk, p_ts_dn_mb, &[_]i32{ b_ts_hr.id, ec.b_w0.id, ec.b_w1.id, b_st_miss.id, b_sp_miss.id, ec.b_ts_sinfo.id, b_moe_ys.id, ec.b_w2.id, ec.b_w3.id }, 9);
            s_chain_plan = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_CHAIN_PLAN_M2, &[_]i32{ b_picks.id, ec.b_k2s.id, b_union_chain.id, b_ind_chain.id }, 4);
            for (0..MAX_CHAIN_SLOTS) |ci| {
                const u_off: u64 = @as(u64, ci) * 256;
                const o_c = [_]u64{ 0, 0, 0, u_off, 0, 0, 0, 0 };
                const r_c = [_]u64{ 0, 0, 0, 256, 0, 0, 0, 0 };
                s_ts_gu_chain[ci] = c.tf_vk_l0_make_set_ranged(vk, p_ts_gu_m2, &[_]i32{ b_ts_xr.id, ec.b_w0.id, ec.b_w1.id, b_union_chain.id, ec.b_ts_sinfo.id, b_ts_h.id, ec.b_w2.id, ec.b_w3.id }, &o_c, &r_c, 8);
                s_ts_dn_chain[ci] = c.tf_vk_l0_make_set_ranged(vk, p_ts_dn_m2, &[_]i32{ b_ts_hr.id, ec.b_w0.id, ec.b_w1.id, b_union_chain.id, ec.b_ts_sinfo.id, b_moe_ys.id, ec.b_w2.id, ec.b_w3.id }, &o_c, &r_c, 8);
            }
            if (t.has_sidecars) {
                const b_ts_z_m2 = try VkBuf.alloc(vk, 16 * 2 * ts_sidecar.MAX_GU_RANK * 4);
                const b_ts_z_hit = try VkBuf.alloc(vk, 16 * 2 * ts_sidecar.MAX_GU_RANK * 4);
                const b_ts_z_spec_hit = try VkBuf.alloc(vk, 32 * ts_sidecar.MAX_GU_RANK * 4);
                const b_ts_z_spec_miss = try VkBuf.alloc(vk, 32 * ts_sidecar.MAX_GU_RANK * 4);
                ts_sc_sets[0] = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_SC_PROJ_M2, &[_]i32{ b_ts_xr.id, ec.b_w0.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id, ec.b_union.id, ec.b_ts_sinfo.id, ec.b_ts_sc_info.id, b_ts_z_m2.id }, 9);
                ts_sc_sets[1] = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_SC_PROJ_M2, &[_]i32{ b_ts_hr.id, ec.b_w0.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id, ec.b_union.id, ec.b_ts_sinfo.id, ec.b_ts_sc_info.id, b_ts_z_m2.id }, 9);
                ts_sc_sets[2] = c.tf_vk_l0_make_set(vk, p_ts_gu_m2_sc, &[_]i32{ b_ts_xr.id, ec.b_w0.id, ec.b_w1.id, ec.b_union.id, ec.b_ts_sinfo.id, b_ts_h.id, ec.b_w2.id, ec.b_w3.id, ec.b_ts_sc_info.id, b_ts_z_m2.id }, 10);
                ts_sc_sets[3] = c.tf_vk_l0_make_set(vk, p_ts_dn_m2_sc, &[_]i32{ b_ts_hr.id, ec.b_w0.id, ec.b_w1.id, ec.b_union.id, ec.b_ts_sinfo.id, b_moe_ys.id, ec.b_w2.id, ec.b_w3.id, ec.b_ts_sc_info.id, b_ts_z_m2.id }, 10);
                ts_sc_sets[4] = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_SC_PROJ_M2, &[_]i32{ b_ts_xr.id, ec.b_w0.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id, ec.b_union_hit.id, ec.b_ts_sinfo.id, ec.b_ts_sc_info.id, b_ts_z_hit.id }, 9);
                ts_sc_sets[5] = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_SC_PROJ_M2, &[_]i32{ b_ts_hr.id, ec.b_w0.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id, ec.b_union_hit.id, ec.b_ts_sinfo.id, ec.b_ts_sc_info.id, b_ts_z_hit.id }, 9);
                ts_sc_sets[6] = c.tf_vk_l0_make_set(vk, p_ts_gu_m2_sc, &[_]i32{ b_ts_xr.id, ec.b_w0.id, ec.b_w1.id, ec.b_union_hit.id, ec.b_ts_sinfo.id, b_ts_h.id, ec.b_w2.id, ec.b_w3.id, ec.b_ts_sc_info.id, b_ts_z_hit.id }, 10);
                ts_sc_sets[7] = c.tf_vk_l0_make_set(vk, p_ts_dn_m2_sc, &[_]i32{ b_ts_hr.id, ec.b_w0.id, ec.b_w1.id, ec.b_union_hit.id, ec.b_ts_sinfo.id, b_moe_ys.id, ec.b_w2.id, ec.b_w3.id, ec.b_ts_sc_info.id, b_ts_z_hit.id }, 10);
                ts_sc_sets[8] = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_SC_PROJ_MB, &[_]i32{ b_ts_xr.id, ec.b_w0.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id, b_st_hit.id, b_sp_hit.id, ec.b_ts_sinfo.id, ec.b_ts_sc_info.id, b_ts_z_spec_hit.id }, 10);
                ts_sc_sets[9] = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_SC_PROJ_MB, &[_]i32{ b_ts_hr.id, ec.b_w0.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id, b_st_hit.id, b_sp_hit.id, ec.b_ts_sinfo.id, ec.b_ts_sc_info.id, b_ts_z_spec_hit.id }, 10);
                ts_sc_sets[10] = c.tf_vk_l0_make_set(vk, p_ts_gu_mb_sc, &[_]i32{ b_ts_xr.id, ec.b_w0.id, ec.b_w1.id, b_st_hit.id, b_sp_hit.id, ec.b_ts_sinfo.id, b_ts_h.id, ec.b_w2.id, ec.b_w3.id, ec.b_ts_sc_info.id, b_ts_z_spec_hit.id }, 11);
                ts_sc_sets[11] = c.tf_vk_l0_make_set(vk, p_ts_dn_mb_sc, &[_]i32{ b_ts_hr.id, ec.b_w0.id, ec.b_w1.id, b_st_hit.id, b_sp_hit.id, ec.b_ts_sinfo.id, b_moe_ys.id, ec.b_w2.id, ec.b_w3.id, ec.b_ts_sc_info.id, b_ts_z_spec_hit.id }, 11);
                ts_sc_sets[12] = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_SC_PROJ_MB, &[_]i32{ b_ts_xr.id, ec.b_w0.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id, b_st_miss.id, b_sp_miss.id, ec.b_ts_sinfo.id, ec.b_ts_sc_info.id, b_ts_z_spec_miss.id }, 10);
                ts_sc_sets[13] = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_SC_PROJ_MB, &[_]i32{ b_ts_hr.id, ec.b_w0.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id, b_st_miss.id, b_sp_miss.id, ec.b_ts_sinfo.id, ec.b_ts_sc_info.id, b_ts_z_spec_miss.id }, 10);
                ts_sc_sets[14] = c.tf_vk_l0_make_set(vk, p_ts_gu_mb_sc, &[_]i32{ b_ts_xr.id, ec.b_w0.id, ec.b_w1.id, b_st_miss.id, b_sp_miss.id, ec.b_ts_sinfo.id, b_ts_h.id, ec.b_w2.id, ec.b_w3.id, ec.b_ts_sc_info.id, b_ts_z_spec_miss.id }, 11);
                ts_sc_sets[15] = c.tf_vk_l0_make_set(vk, p_ts_dn_mb_sc, &[_]i32{ b_ts_hr.id, ec.b_w0.id, ec.b_w1.id, b_st_miss.id, b_sp_miss.id, ec.b_ts_sinfo.id, b_moe_ys.id, ec.b_w2.id, ec.b_w3.id, ec.b_ts_sc_info.id, b_ts_z_spec_miss.id }, 11);
                for (0..MAX_CHAIN_SLOTS) |ci| {
                    const u_off: u64 = @as(u64, ci) * 256;
                    const o_p = [_]u64{ 0, 0, 0, 0, 0, u_off, 0, 0, 0 };
                    const r_p = [_]u64{ 0, 0, 0, 0, 0, 256, 0, 0, 0 };
                    const o_sc = [_]u64{ 0, 0, 0, u_off, 0, 0, 0, 0, 0, 0 };
                    const r_sc = [_]u64{ 0, 0, 0, 256, 0, 0, 0, 0, 0, 0 };
                    s_ts_sc_proj_gu_chain[ci] = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_TS_SC_PROJ_M2, &[_]i32{ b_ts_xr.id, ec.b_w0.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id, b_union_chain.id, ec.b_ts_sinfo.id, ec.b_ts_sc_info.id, b_ts_z_m2.id }, &o_p, &r_p, 9);
                    s_ts_sc_proj_dn_chain[ci] = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_TS_SC_PROJ_M2, &[_]i32{ b_ts_hr.id, ec.b_w0.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id, b_union_chain.id, ec.b_ts_sinfo.id, ec.b_ts_sc_info.id, b_ts_z_m2.id }, &o_p, &r_p, 9);
                    s_ts_gu_chain_sc[ci] = c.tf_vk_l0_make_set_ranged(vk, p_ts_gu_m2_sc, &[_]i32{ b_ts_xr.id, ec.b_w0.id, ec.b_w1.id, b_union_chain.id, ec.b_ts_sinfo.id, b_ts_h.id, ec.b_w2.id, ec.b_w3.id, ec.b_ts_sc_info.id, b_ts_z_m2.id }, &o_sc, &r_sc, 10);
                    s_ts_dn_chain_sc[ci] = c.tf_vk_l0_make_set_ranged(vk, p_ts_dn_m2_sc, &[_]i32{ b_ts_hr.id, ec.b_w0.id, ec.b_w1.id, b_union_chain.id, ec.b_ts_sinfo.id, b_moe_ys.id, ec.b_w2.id, ec.b_w3.id, ec.b_ts_sc_info.id, b_ts_z_m2.id }, &o_sc, &r_sc, 10);
                }
                if (p953_fuse_v2 and MI == 512 and t.rot_mid == 128) {
                    s_ts_rot_sc_dn = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_SC_DN_M2, &[_]i32{ b_ts_h.id, b_ts_smid.id, b_ts_hr.id, ec.b_w0.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id, ec.b_union.id, ec.b_ts_sinfo.id, ec.b_ts_sc_info.id, b_ts_z_m2.id }, 11);
                    s_ts_rot_sc_dn_hit = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_SC_DN_M2, &[_]i32{ b_ts_h.id, b_ts_smid.id, b_ts_hr.id, ec.b_w0.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id, ec.b_union_hit.id, ec.b_ts_sinfo.id, ec.b_ts_sc_info.id, b_ts_z_hit.id }, 11);
                    for (0..MAX_CHAIN_SLOTS) |ci| {
                        const u_off: u64 = @as(u64, ci) * 256;
                        const o_rs = [_]u64{ 0, 0, 0, 0, 0, 0, 0, u_off, 0, 0, 0 };
                        const r_rs = [_]u64{ 0, 0, 0, 0, 0, 0, 0, 256, 0, 0, 0 };
                        s_ts_rot_sc_dn_chain[ci] = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_TS_ROT_SC_DN_M2, &[_]i32{ b_ts_h.id, b_ts_smid.id, b_ts_hr.id, ec.b_w0.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id, b_union_chain.id, ec.b_ts_sinfo.id, ec.b_ts_sc_info.id, b_ts_z_m2.id }, &o_rs, &r_rs, 11);
                    }
                }
            }
        }

        // Ternary dense body rotation sign buffers and decode-time F32 rotation scratch buffers (~324 KB total).
        // B=2048 on normed is fused into hc_wb_norm_rot; B=256 on low into hc_up_mix_p953*; B=512 on sh_act into p953_gemv_rot512*.
        var body_sign_2048_id: i32 = -1;
        var body_sign_512_id: i32 = -1;
        var body_sign_256_id: i32 = -1;
        var b_body_rot_ple: VkBuf = empty_vk_buf;
        var b_body_rot_normed: VkBuf = empty_vk_buf;
        var b_body_rot_mixed: VkBuf = empty_vk_buf;
        var b_body_rot_gdn_out: VkBuf = empty_vk_buf;
        var b_body_rot_qsa_out: VkBuf = empty_vk_buf;
        var b_body_rot_sh_act: VkBuf = empty_vk_buf;
        var b_body_rot_low: VkBuf = empty_vk_buf;
        var s_body_rot_ple: i32 = -1;
        var s_body_rot_mixed: i32 = -1;
        var s_body_rot_gdn_out: i32 = -1;
        var s_body_rot_qsa_out: i32 = -1;
        var s_body_rot_sh_act: i32 = -1;
        var s_body_rot_low: i32 = -1;
        if (body_pack_ptr) |bp| {
            for (bp.signs, 0..) |se, si| {
                const sb = try VkBuf.alloc(vk, se.block_size);
                @memcpy(sb.ptr[0..se.block_size], std.mem.sliceAsBytes(bp.sign_data[si]));
                if (se.block_size == 2048 and body_sign_2048_id < 0) body_sign_2048_id = sb.id;
                if (se.block_size == 512 and body_sign_512_id < 0) body_sign_512_id = sb.id;
                if (se.block_size == 256 and body_sign_256_id < 0) body_sign_256_id = sb.id;
            }
            if (body_sign_2048_id < 0 or body_sign_512_id < 0 or body_sign_256_id < 0) return error.TernaryBodyMissingSign;
            b_body_rot_ple = try VkBuf.alloc(vk, m4_mult * mc.ple_dim * 4);
            b_body_rot_normed = try VkBuf.alloc(vk, m4_mult * W * 4);
            b_body_rot_mixed = try VkBuf.alloc(vk, m4_mult * D * 4);
            b_body_rot_gdn_out = try VkBuf.alloc(vk, m4_mult * VW * 4);
            b_body_rot_qsa_out = try VkBuf.alloc(vk, m4_mult * NQ * HD * 4);
            b_body_rot_sh_act = try VkBuf.alloc(vk, m4_mult * MI * 4);
            b_body_rot_low = try VkBuf.alloc(vk, m4_mult * LR * 4);
            s_body_rot_ple = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_BF16, &[_]i32{ b_ple_emb.id, body_sign_2048_id, b_body_rot_ple.id }, 3);
            s_body_rot_mixed = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_BF16, &[_]i32{ b_mixed.id, body_sign_2048_id, b_body_rot_mixed.id }, 3);
            s_body_rot_gdn_out = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_BF16, &[_]i32{ b_gdn_out.id, body_sign_2048_id, b_body_rot_gdn_out.id }, 3);
            s_body_rot_qsa_out = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_BF16, &[_]i32{ b_qsa_out.id, body_sign_2048_id, b_body_rot_qsa_out.id }, 3);
            s_body_rot_sh_act = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_BF16, &[_]i32{ b_sh_act.id, body_sign_512_id, b_body_rot_sh_act.id }, 3);
            s_body_rot_low = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_BF16, &[_]i32{ b_low.id, body_sign_256_id, b_body_rot_low.id }, 3);
        }

        const want_body_check: bool = blk_bc: {
            if (!body_on) break :blk_bc false;
            const ev = std.c.getenv("TF_VK_TS_CHECK") orelse std.c.getenv("TS_CHECK") orelse std.c.getenv("TF_VK_TS_BODY_CHECK") orelse break :blk_bc false;
            const s = std.mem.span(ev);
            break :blk_bc (s.len > 0 and s[0] != '0');
        };
        const BodyCheckRec = struct {
            cat: u8, // 0=ple, 1=hc_down, 2=hc_up, 3=gdn_in, 4=gdn_out, 5=attn_qkv, 6=attn_o, 7=sh_gua, 8=sh_down, 9=lm_head
            w_buf: VkBuf,
            mate_w_buf: VkBuf = empty_vk_buf,
            esc4_q4_buf: ?VkBuf = null,
            esc4_meta_buf: ?VkBuf = null,
            spec_w_buf: ?VkBuf = null,
            spec_ids_buf: ?VkBuf = null,
            spec_count: u32 = 0,
            rows: u32,
            cols: u32,
            rot_block: u32,
            rot_sign_idx: u32,
            act_mode: u32 = 0,
        };
        var body_check_recs: std.ArrayList(BodyCheckRec) = .empty;
        defer body_check_recs.deinit(a);
        var esc4_stats: Esc4Stats = .{};
        var esc4_repack_ns: u64 = 0;
        var body_all_ts: bool = body_on;
        const load_scratch = try a.alloc(u8, 34 * 1024 * 1024);
        defer a.free(load_scratch);

        var ple_policy = try ngram.Policy.init(a, mc.ngram, mc.ngram_heads, mc.vocab, mc.ple_eos, mc.ngram_vocab, mc.seed, 0);
        errdefer ple_policy.deinit();
        const ple_heads = (mc.ngram - 1) * mc.ngram_heads;
        const ple_info = try ple_decode.detectFormatAndScale(&r, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding", mc.ple_dim / ple_heads);

        // Optional router replacement (e.g. a router retrained for a pruned pack); a set but unreadable file fails the open.
        var router_ov: ?router_override.RouterOverride = null;
        if (std.c.getenv("TF_VK_ROUTER_OVERRIDE")) |rp| {
            router_ov = router_override.RouterOverride.open(a, std.mem.span(rp)) catch |err| {
                std.debug.print("VK_ROUTER_OVERRIDE open failed: {s} ({s})\n", .{ std.mem.span(rp), @errorName(err) });
                return err;
            };
        }
        defer if (router_ov) |*ro| {
            std.debug.print("VK_ROUTER_OVERRIDE layers_replaced={d}\n", .{ro.n_layers_found});
            ro.deinit();
        };

        var layers: [40]LayerSets = undefined;
        var nb: [200]u8 = undefined;
        for (0..mc.layers) |L| {
            const is_lin = mc.kinds[L] == .linear_attention;
            const has_ple = mc.ple[L];
            var ls: LayerSets = .{ .layer_idx = @intCast(L), .is_linear = is_lin, .has_ple = has_ple };

            if (has_ple) {
                var pk = try loadDenseChunkedOpt(vk, &r, body_pack_ptr, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.key_proj.weight", .{L}), W, @intCast(mc.ple_dim), load_scratch, q4_mode);
                var pv = try loadDenseChunkedOpt(vk, &r, body_pack_ptr, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.value_proj.weight", .{L}), D, @intCast(mc.ple_dim), load_scratch, q4_mode);
                if (p953_esc4) {
                    const te0 = nowNs();
                    try repackP953ToEsc4(a, vk, &pk, &esc4_stats);
                    try repackP953ToEsc4(a, vk, &pv, &esc4_stats);
                    esc4_repack_ns += nowNs() - te0;
                }
                const pks = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.norm_key.weight", .{L}), W, centered, load_scratch);
                const pqs = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.norm_query.weight", .{L}), W, centered, load_scratch);
                const pcs = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.norm_conv.weight", .{L}), W, centered, load_scratch);
                const pcw = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.ple.conv1d.weight", .{L}), W * mc.ple_conv, false, load_scratch);
                ls.ts_ple_key = pk.is_ts;
                ls.ts_ple_val = pv.is_ts;
                if (want_body_check and pk.is_ts) try body_check_recs.append(a, .{ .cat = 0, .w_buf = pk.w, .esc4_q4_buf = pk.esc4_q4, .esc4_meta_buf = pk.esc4_meta, .rows = pk.n, .cols = pk.k, .rot_block = pk.rot_block, .rot_sign_idx = pk.rot_sign_idx });
                if (want_body_check and pv.is_ts) try body_check_recs.append(a, .{ .cat = 0, .w_buf = pv.w, .esc4_q4_buf = pv.esc4_q4, .esc4_meta_buf = pv.esc4_meta, .rows = pv.n, .cols = pv.k, .rot_block = pv.rot_block, .rot_sign_idx = pv.rot_sign_idx });
                ls.s_ple_key = makeDenseSet(vk, if (want_mtp) p_gemv_m2 else p_gemv, if (want_mtp) c.VK_PIPE_P953_GEMV_M2 else c.VK_PIPE_P953_GEMV, b_ple_emb.id, b_body_rot_ple.id, pk, b_ple_kv.id);
                ls.s_ple_val = makeDenseSet(vk, if (want_mtp) p_gemv_m2 else p_gemv, if (want_mtp) c.VK_PIPE_P953_GEMV_M2 else c.VK_PIPE_P953_GEMV, b_ple_emb.id, b_body_rot_ple.id, pv, b_ple_kv.id);
                ls.s_ple_gate = c.tf_vk_l0_make_set(vk, c.VK_PIPE_PLE_GATE, &[_]i32{ b_ple_kv.id, b_h.id, pks.id, pqs.id, pcs.id, b_ple_gated.id, b_ple_normed.id }, 7);
                ls.s_ple_conv = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_PLE_CONV_M2 else c.VK_PIPE_PLE_CONV, &[_]i32{ b_ple_tail.id, b_ple_normed.id, pcw.id, b_ple_gated.id, b_h.id }, 5);
                if (want_mtp) {
                    const r_pg = [_]u64{ (W + D) * 2, W * 2, 0, 0, 0, W * 2, W * 2 };
                    const o_pg1 = [_]u64{ (W + D) * 2, W * 2, 0, 0, 0, W * 2, W * 2 };
                    ls.s_ple_gate_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_PLE_GATE, &[_]i32{ b_ple_kv.id, b_h.id, pks.id, pqs.id, pcs.id, b_ple_gated.id, b_ple_normed.id }, &o_pg1, &r_pg, 7);
                    const o_pg2 = [_]u64{ 2 * (W + D) * 2, 2 * W * 2, 0, 0, 0, 2 * W * 2, 2 * W * 2 };
                    ls.s_ple_gate_t2 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_PLE_GATE, &[_]i32{ b_ple_kv.id, b_h.id, pks.id, pqs.id, pcs.id, b_ple_gated.id, b_ple_normed.id }, &o_pg2, &r_pg, 7);
                    const o_pg3 = [_]u64{ 3 * (W + D) * 2, 3 * W * 2, 0, 0, 0, 3 * W * 2, 3 * W * 2 };
                    ls.s_ple_gate_t3 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_PLE_GATE, &[_]i32{ b_ple_kv.id, b_h.id, pks.id, pqs.id, pcs.id, b_ple_gated.id, b_ple_normed.id }, &o_pg3, &r_pg, 7);
                }
            }

            const an = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.attn_hyper_connection.hc_norm.weight", .{L}), W, centered, load_scratch);
            const ad = try loadDenseChunkedOpt(vk, &r, body_pack_ptr, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_down.weight", .{L}), LR, W, load_scratch, q4_mode);
            const au = try loadDenseHcUpOpt(vk, &r, body_pack_ptr, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_up.weight", .{L}), S, D, LR, load_scratch, q4_mode);
            const ai = try loadBf16(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.attn_hyper_connection.block_inject_weight.weight", .{L}), S * W, load_scratch);
            ls.ts_attn_down = ad.is_ts;
            ls.ts_attn_up = au.is_ts;
            if (!ad.is_ts or !au.is_ts) body_all_ts = false;
            if (want_body_check and ad.is_ts) try body_check_recs.append(a, .{ .cat = 1, .w_buf = ad.w, .rows = ad.n, .cols = ad.k, .rot_block = ad.rot_block, .rot_sign_idx = ad.rot_sign_idx, .act_mode = 1 });
            if (want_body_check and au.is_ts) try body_check_recs.append(a, .{ .cat = 2, .w_buf = au.w, .rows = au.n, .cols = au.k, .rot_block = au.rot_block, .rot_sign_idx = au.rot_sign_idx });
            an_ids[L] = an.id;
            ad_w_ids[L] = ad.w.id; ad_s_ids[L] = ad.s.id; ad_b_ids[L] = ad.b.id;
            ai_ids[L] = ai.id;
            au_w_ids[L] = au.w.id; au_s_ids[L] = au.s.id; au_b_ids[L] = au.b.id;
            // Bind b_mlp_out on L>=1 (unused when do_wb=0; enables fused MLP writeback+attn_norm when do_wb=1!).
            const an_br_id = if (want_mtp and !has_ple and L > 0) b_mlp_out.id else b_branch.id;
            ls.s_attn_norm = makeHcWbNormSet(vk, want_mtp, ad.is_ts, b_h.id, an_br_id, b_inj.id, an.id, b_normed.id, body_sign_2048_id, b_body_rot_normed.id);
            if (p953_fuse_v2 and want_mtp and !has_ple and L > 0 and ad.is_ts and D == 2048) {
                ls.s_attn_norm_comb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_WB_NORM_ROT_COMBINE, &[_]i32{ b_h.id, b_moe_ys.id, b_wts.id, b_mlp_out.id, b_inj.id, an.id, b_normed.id, body_sign_2048_id, b_body_rot_normed.id }, 9);
            }
            ls.s_attn_down = makeDenseSet(vk, if (want_mtp) p_gemv_sn_m2 else p_gemv_sn, if (want_mtp) c.VK_PIPE_P953_GEMV_SN_M2 else c.VK_PIPE_P953_GEMV_SN, b_normed.id, b_body_rot_normed.id, ad, b_low.id);
            if (p953_fuse_v2 and want_mtp and ad.is_ts) {
                ls.s_attn_down_inj = c.tf_vk_l0_make_set(vk, c.VK_PIPE_P953_GEMV_SN_INJ_M2, &[_]i32{ b_body_rot_normed.id, ad.w.id, ad.w.id, b_low.id, b_normed.id, ai.id, b_inj.id }, 7);
            }
            ls.s_attn_inj = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_BF16_GEMV_M2 else c.VK_PIPE_BF16_GEMV, &[_]i32{ b_normed.id, ai.id, b_inj.id }, 3);
            ls.s_attn_up = makeHcUpSet(vk, if (want_mtp) p_hc_up_m2 else p_hc_up, if (want_mtp) c.VK_PIPE_HC_UP_MIX_P953_M2 else c.VK_PIPE_HC_UP_MIX_P953, b_low.id, b_body_rot_low.id, body_sign_256_id, au, b_normed.id, b_mixed.id);
            if (want_mtp and p953_fuse_hc_up and au.is_ts) {
                ls.s_attn_up_v2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX_P953_M2_V2, &[_]i32{ b_low.id, au.w.id, au.w.id, b_normed.id, body_sign_256_id, b_mixed.id }, 6);
            }
            if (want_mtp) {
                const o_an = [_]u64{ W * 2, D * 2, INJ_STRIDE_B, 0, W * 2 };
                const r_an = [_]u64{ W * 2, D * 2, INJ_STRIDE_B, 0, W * 2 };
                ls.s_attn_norm_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_h.id, b_branch.id, b_inj.id, an.id, b_normed.id }, &o_an, &r_an, 5);
                const o_ai = [_]u64{ W * 2, 0, INJ_STRIDE_B };
                const r_ai = [_]u64{ W * 2, 0, INJ_STRIDE_B };
                ls.s_attn_inj_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_BF16_GEMV, &[_]i32{ b_normed.id, ai.id, b_inj.id }, &o_ai, &r_ai, 3);
                if (!au.is_ts) {
                    const o_au = [_]u64{ LR * 2, 0, 0, 0, W * 2, D * 2 };
                    const r_au = [_]u64{ LR * 2, 0, 0, 0, W * 2, D * 2 };
                    ls.s_attn_up_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_HC_UP_MIX, &[_]i32{ b_low.id, au.w.id, au.s.id, au.b.id, b_normed.id, b_mixed.id }, &o_au, &r_au, 6);
                }
            }

            if (is_lin) {
                const q8p = if (want_mtp) p_gemv_m2 else p_gemv;
                const p9p = if (want_mtp) c.VK_PIPE_P953_GEMV_M2 else c.VK_PIPE_P953_GEMV;
                var nb0: [200]u8 = undefined;
                var nb1: [200]u8 = undefined;
                var nb2: [200]u8 = undefined;
                var nb3: [200]u8 = undefined;
                const names = [_][]const u8{
                    try std.fmt.bufPrint(&nb0, "model.language_model.layers.{d}.linear_attn.in_proj_qkv.weight", .{L}),
                    try std.fmt.bufPrint(&nb1, "model.language_model.layers.{d}.linear_attn.in_proj_z.weight", .{L}),
                    try std.fmt.bufPrint(&nb2, "model.language_model.layers.{d}.linear_attn.in_proj_b.weight", .{L}),
                    try std.fmt.bufPrint(&nb3, "model.language_model.layers.{d}.linear_attn.in_proj_a.weight", .{L}),
                };
                const ns = [_]u32{ CH, VW, VH, VH };
                const ts_concat_gdn: ?Q8Mat = if (want_mtp and body_pack_ptr != null)
                    try loadTernaryConcat(vk, body_pack_ptr.?, &names, &ns, D)
                else
                    null;
                if (ts_concat_gdn) |wproj_in| {
                    var wproj = wproj_in;
                    if (p953_esc4) {
                        const te0 = nowNs();
                        try repackP953ToEsc4(a, vk, &wproj, &esc4_stats);
                        esc4_repack_ns += nowNs() - te0;
                    }
                    ls.ts_gdn_proj = true;
                    ls.proj_w_id = wproj.w.id;
                    ls.gdn_proj_w_id = wproj.w.id;
                    ls.s_gdn_proj = makeDenseSet(vk, q8p, p9p, b_mixed.id, b_body_rot_mixed.id, wproj, b_gdn_in.id);
                    if (want_body_check) try body_check_recs.append(a, .{ .cat = 3, .w_buf = wproj.w, .esc4_q4_buf = wproj.esc4_q4, .esc4_meta_buf = wproj.esc4_meta, .rows = wproj.n, .cols = wproj.k, .rot_block = wproj.rot_block, .rot_sign_idx = wproj.rot_sign_idx });
                } else if (want_mtp and body_pack_ptr == null) {
                    const wproj = try loadDenseConcat(vk, &r, &names, &ns, D, load_scratch, q4_mode);
                    ls.proj_w_id = wproj.w.id;
                    ls.proj_s_id = wproj.s.id;
                    ls.proj_b_id = wproj.b.id;
                    ls.gdn_proj_w_id = wproj.w.id;
                    ls.gdn_proj_s_id = wproj.s.id;
                    ls.gdn_proj_b_id = wproj.b.id;
                    ls.s_gdn_proj = c.tf_vk_l0_make_set(vk, q8p, &[_]i32{ b_mixed.id, wproj.w.id, wproj.s.id, wproj.b.id, b_gdn_in.id }, 5);
                    if (want_hmx_prefill) {
                        const row_b: usize = @as(usize, D) / 2;
                        const gpr: usize = @as(usize, D) / 64;
                        ls.hmx_qkv = c.tf_hmx_pack_q4_from_vk(wproj.w.ptr, wproj.s.asU16().ptr, wproj.b.asU16().ptr, CH, D);
                        ls.hmx_z = c.tf_hmx_pack_q4_from_vk(wproj.w.ptr + @as(usize, CH) * row_b, wproj.s.asU16().ptr + @as(usize, CH) * gpr, wproj.b.asU16().ptr + @as(usize, CH) * gpr, VW, D);
                        // Tiny b/a projections (VH=32/48, ~32-48 KB each) needed separately for HMX prefill's GPU a/b pass.
                        const wb = try loadDenseChunked(vk, &r, names[2], VH, D, load_scratch, q4_mode);
                        const wa = try loadDenseChunked(vk, &r, names[3], VH, D, load_scratch, q4_mode);
                        ls.wb_w_id = wb.w.id;
                        ls.wb_s_id = wb.s.id;
                        ls.wb_b_id = wb.b.id;
                        ls.wa_w_id = wa.w.id;
                        ls.wa_s_id = wa.s.id;
                        ls.wa_b_id = wa.b.id;
                        ls.s_b = c.tf_vk_l0_make_set(vk, q8p, &[_]i32{ b_mixed.id, wb.w.id, wb.s.id, wb.b.id, b_gdn_in.id }, 5);
                        ls.s_a = c.tf_vk_l0_make_set(vk, q8p, &[_]i32{ b_mixed.id, wa.w.id, wa.s.id, wa.b.id, b_gdn_in.id }, 5);
                    }
                } else {
                    var wqkv = try loadDenseChunkedOpt(vk, &r, body_pack_ptr, names[0], CH, D, load_scratch, q4_mode);
                    var wz = try loadDenseChunkedOpt(vk, &r, body_pack_ptr, names[1], VW, D, load_scratch, q4_mode);
                    var wb = try loadDenseChunkedOpt(vk, &r, body_pack_ptr, names[2], VH, D, load_scratch, q4_mode);
                    var wa = try loadDenseChunkedOpt(vk, &r, body_pack_ptr, names[3], VH, D, load_scratch, q4_mode);
                    if (p953_esc4) {
                        const te0 = nowNs();
                        try repackP953ToEsc4(a, vk, &wqkv, &esc4_stats);
                        try repackP953ToEsc4(a, vk, &wz, &esc4_stats);
                        try repackP953ToEsc4(a, vk, &wb, &esc4_stats);
                        try repackP953ToEsc4(a, vk, &wa, &esc4_stats);
                        esc4_repack_ns += nowNs() - te0;
                    }
                    ls.ts_qkv = wqkv.is_ts;
                    ls.ts_z = wz.is_ts;
                    ls.ts_b = wb.is_ts;
                    ls.ts_a = wa.is_ts;
                    if (!wqkv.is_ts or !wz.is_ts or !wb.is_ts or !wa.is_ts) body_all_ts = false;
                    if (want_body_check and wqkv.is_ts) try body_check_recs.append(a, .{ .cat = 3, .w_buf = wqkv.w, .rows = wqkv.n, .cols = wqkv.k, .rot_block = wqkv.rot_block, .rot_sign_idx = wqkv.rot_sign_idx });
                    if (want_body_check and wz.is_ts) try body_check_recs.append(a, .{ .cat = 3, .w_buf = wz.w, .rows = wz.n, .cols = wz.k, .rot_block = wz.rot_block, .rot_sign_idx = wz.rot_sign_idx });
                    if (want_body_check and wb.is_ts) try body_check_recs.append(a, .{ .cat = 3, .w_buf = wb.w, .rows = wb.n, .cols = wb.k, .rot_block = wb.rot_block, .rot_sign_idx = wb.rot_sign_idx });
                    if (want_body_check and wa.is_ts) try body_check_recs.append(a, .{ .cat = 3, .w_buf = wa.w, .rows = wa.n, .cols = wa.k, .rot_block = wa.rot_block, .rot_sign_idx = wa.rot_sign_idx });
                    ls.qkv_w_id = wqkv.w.id; ls.qkv_s_id = wqkv.s.id; ls.qkv_b_id = wqkv.b.id;
                    ls.z_w_id = wz.w.id; ls.z_s_id = wz.s.id; ls.z_b_id = wz.b.id;
                    ls.wb_w_id = wb.w.id; ls.wb_s_id = wb.s.id; ls.wb_b_id = wb.b.id;
                    ls.wa_w_id = wa.w.id; ls.wa_s_id = wa.s.id; ls.wa_b_id = wa.b.id;
                    ls.s_qkv = makeDenseSet(vk, q8p, p9p, b_mixed.id, b_body_rot_mixed.id, wqkv, b_gdn_in.id);
                    ls.s_z = makeDenseSet(vk, q8p, p9p, b_mixed.id, b_body_rot_mixed.id, wz, b_gdn_in.id);
                    ls.s_b = makeDenseSet(vk, q8p, p9p, b_mixed.id, b_body_rot_mixed.id, wb, b_gdn_in.id);
                    ls.s_a = makeDenseSet(vk, q8p, p9p, b_mixed.id, b_body_rot_mixed.id, wa, b_gdn_in.id);
                    if (want_hmx_prefill) {
                        ls.hmx_qkv = c.tf_hmx_pack_q4_from_vk(wqkv.w.ptr, wqkv.s.asU16().ptr, wqkv.b.asU16().ptr, wqkv.n, wqkv.k);
                        ls.hmx_z = c.tf_hmx_pack_q4_from_vk(wz.w.ptr, wz.s.asU16().ptr, wz.b.asU16().ptr, wz.n, wz.k);
                    }
                }
                var wout = try loadDenseChunkedOpt(vk, &r, body_pack_ptr, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.out_proj.weight", .{L}), D, VW, load_scratch, q4_mode);
                if (p953_esc4) {
                    const te0 = nowNs();
                    try repackP953ToEsc4(a, vk, &wout, &esc4_stats);
                    esc4_repack_ns += nowNs() - te0;
                }
                ls.ts_wout = wout.is_ts;
                if (!wout.is_ts) body_all_ts = false;
                if (want_body_check and wout.is_ts) try body_check_recs.append(a, .{ .cat = 4, .w_buf = wout.w, .esc4_q4_buf = wout.esc4_q4, .esc4_meta_buf = wout.esc4_meta, .rows = wout.n, .cols = wout.k, .rot_block = wout.rot_block, .rot_sign_idx = wout.rot_sign_idx });
                ls.wout_w_id = wout.w.id;
                ls.wout_s_id = wout.s.id;
                ls.wout_b_id = wout.b.id;
                const cw = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{L}), CH * 4, false, load_scratch);
                const alog = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.A_log", .{L}), VH, false, load_scratch);
                const dt = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.dt_bias", .{L}), VH, false, load_scratch);
                const gnorm = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.linear_attn.norm.weight", .{L}), 128, false, load_scratch);
                const b_conv = try VkBuf.alloc(vk, (if (want_mtp) @as(usize, 5) else 1) * 3 * CH * 2);
                const b_state = try VkBuf.alloc(vk, VH * 128 * 128 * 4);
                const b_undo = try VkBuf.alloc(vk, (if (want_mtp) @as(usize, 3) else 1) * VH * 260 * 4);
                @memset(b_conv.asU16(), 0);
                @memset(b_state.asF32(), 0);
                @memset(b_undo.asF32(), 0);
                ls.b_conv = b_conv;
                ls.b_state = b_state;
                ls.b_undo = b_undo;
                ls.cw_id = cw.id;
                ls.alog_id = alog.id;
                ls.dt_id = dt.id;
                ls.gnorm_id = gnorm.id;
                ls.s_gdn_front = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_GDN_FRONT_M2 else c.VK_PIPE_GDN_FRONT, &[_]i32{ b_gdn_in.id, b_conv.id, cw.id, b_gdn_front.id }, 4);
                ls.s_gdn_recur = if (want_mtp)
                    c.tf_vk_l0_make_set(vk, c.VK_PIPE_GDN_RECUR_M2, &[_]i32{ b_gdn_in.id, b_gdn_front.id, b_state.id, alog.id, dt.id, gnorm.id, b_gdn_out.id, b_undo.id }, 8)
                else
                    c.tf_vk_l0_make_set(vk, c.VK_PIPE_GDN_RECUR, &[_]i32{ b_gdn_in.id, b_gdn_front.id, b_state.id, alog.id, dt.id, gnorm.id, b_gdn_out.id }, 7);
                ls.s_wout = makeDenseSet(vk, if (want_mtp) p_gemv_sn_m2 else p_gemv_sn, if (want_mtp) c.VK_PIPE_P953_GEMV_M2 else c.VK_PIPE_P953_GEMV, b_gdn_out.id, b_body_rot_gdn_out.id, wout, b_branch.id);
                if (want_hmx_prefill) {
                    ls.hmx_wout = c.tf_hmx_pack_q4_from_vk(wout.w.ptr, wout.s.asU16().ptr, wout.b.asU16().ptr, wout.n, wout.k);
                }
            } else {
                const q8p = if (want_mtp) p_gemv_m2 else p_gemv;
                const q8s = if (want_mtp) p_gemv_sn_m2 else p_gemv_sn;
                const p9p = if (want_mtp) c.VK_PIPE_P953_GEMV_M2 else c.VK_PIPE_P953_GEMV;
                const p9s = if (want_mtp) c.VK_PIPE_P953_GEMV_SN_M2 else c.VK_PIPE_P953_GEMV_SN;
                var nb0: [200]u8 = undefined;
                var nb1: [200]u8 = undefined;
                var nb2: [200]u8 = undefined;
                const names = [_][]const u8{
                    try std.fmt.bufPrint(&nb0, "model.language_model.layers.{d}.self_attn.q_proj.weight", .{L}),
                    try std.fmt.bufPrint(&nb1, "model.language_model.layers.{d}.self_attn.k_proj.weight", .{L}),
                    try std.fmt.bufPrint(&nb2, "model.language_model.layers.{d}.self_attn.v_proj.weight", .{L}),
                };
                const nq2: u32 = NQ * 2 * HD;
                const nkv: u32 = NKV * HD;
                const ns = [_]u32{ nq2, nkv, nkv };
                const ts_concat_qsa: ?Q8Mat = if (want_mtp and body_pack_ptr != null)
                    try loadTernaryConcat(vk, body_pack_ptr.?, &names, &ns, D)
                else
                    null;
                if (ts_concat_qsa) |wqkv_in| {
                    var wqkv = wqkv_in;
                    if (p953_esc4) {
                        const te0 = nowNs();
                        try repackP953ToEsc4(a, vk, &wqkv, &esc4_stats);
                        esc4_repack_ns += nowNs() - te0;
                    }
                    ls.ts_qsa_qkv = true;
                    ls.proj_w_id = wqkv.w.id;
                    ls.qsa_qkv_w_id = wqkv.w.id;
                    ls.s_qsa_qkv = makeDenseSet(vk, q8p, p9p, b_mixed.id, b_body_rot_mixed.id, wqkv, b_qsa_in.id);
                    if (want_body_check) try body_check_recs.append(a, .{ .cat = 5, .w_buf = wqkv.w, .esc4_q4_buf = wqkv.esc4_q4, .esc4_meta_buf = wqkv.esc4_meta, .rows = wqkv.n, .cols = wqkv.k, .rot_block = wqkv.rot_block, .rot_sign_idx = wqkv.rot_sign_idx });
                } else if (want_mtp and body_pack_ptr == null) {
                    const wqkv = try loadDenseConcat(vk, &r, &names, &ns, D, load_scratch, q4_mode);
                    ls.proj_w_id = wqkv.w.id;
                    ls.proj_s_id = wqkv.s.id;
                    ls.proj_b_id = wqkv.b.id;
                    ls.qsa_qkv_w_id = wqkv.w.id;
                    ls.qsa_qkv_s_id = wqkv.s.id;
                    ls.qsa_qkv_b_id = wqkv.b.id;
                    ls.s_qsa_qkv = c.tf_vk_l0_make_set(vk, q8p, &[_]i32{ b_mixed.id, wqkv.w.id, wqkv.s.id, wqkv.b.id, b_qsa_in.id }, 5);
                    if (want_hmx_prefill) {
                        const row_b: usize = @as(usize, D) / 2;
                        const gpr: usize = @as(usize, D) / 64;
                        ls.hmx_q = c.tf_hmx_pack_q4_from_vk(wqkv.w.ptr, wqkv.s.asU16().ptr, wqkv.b.asU16().ptr, nq2, D);
                        ls.hmx_k = c.tf_hmx_pack_q4_from_vk(wqkv.w.ptr + @as(usize, nq2) * row_b, wqkv.s.asU16().ptr + @as(usize, nq2) * gpr, wqkv.b.asU16().ptr + @as(usize, nq2) * gpr, nkv, D);
                        ls.hmx_v = c.tf_hmx_pack_q4_from_vk(wqkv.w.ptr + @as(usize, nq2 + nkv) * row_b, wqkv.s.asU16().ptr + @as(usize, nq2 + nkv) * gpr, wqkv.b.asU16().ptr + @as(usize, nq2 + nkv) * gpr, nkv, D);
                    }
                } else {
                    var wq = try loadDenseChunkedOpt(vk, &r, body_pack_ptr, names[0], nq2, D, load_scratch, q4_mode);
                    const wk = try loadDenseChunkedOpt(vk, &r, body_pack_ptr, names[1], nkv, D, load_scratch, q4_mode);
                    const wv = try loadDenseChunkedOpt(vk, &r, body_pack_ptr, names[2], nkv, D, load_scratch, q4_mode);
                    if (p953_esc4) {
                        const te0 = nowNs();
                        try repackP953ToEsc4(a, vk, &wq, &esc4_stats);
                        esc4_repack_ns += nowNs() - te0;
                    }
                    ls.ts_q = wq.is_ts;
                    ls.ts_k = wk.is_ts;
                    ls.ts_v = wv.is_ts;
                    if (!wq.is_ts or !wk.is_ts or !wv.is_ts) body_all_ts = false;
                    if (want_body_check and wq.is_ts) try body_check_recs.append(a, .{ .cat = 5, .w_buf = wq.w, .rows = wq.n, .cols = wq.k, .rot_block = wq.rot_block, .rot_sign_idx = wq.rot_sign_idx });
                    if (want_body_check and wk.is_ts) try body_check_recs.append(a, .{ .cat = 5, .w_buf = wk.w, .rows = wk.n, .cols = wk.k, .rot_block = wk.rot_block, .rot_sign_idx = wk.rot_sign_idx });
                    if (want_body_check and wv.is_ts) try body_check_recs.append(a, .{ .cat = 5, .w_buf = wv.w, .rows = wv.n, .cols = wv.k, .rot_block = wv.rot_block, .rot_sign_idx = wv.rot_sign_idx });
                    ls.q_w_id = wq.w.id; ls.q_s_id = wq.s.id; ls.q_b_id = wq.b.id;
                    ls.k_w_id = wk.w.id; ls.k_s_id = wk.s.id; ls.k_b_id = wk.b.id;
                    ls.v_w_id = wv.w.id; ls.v_s_id = wv.s.id; ls.v_b_id = wv.b.id;
                    ls.s_q = makeDenseSet(vk, q8p, p9p, b_mixed.id, b_body_rot_mixed.id, wq, b_qsa_in.id);
                    ls.s_k = makeDenseSet(vk, q8s, p9s, b_mixed.id, b_body_rot_mixed.id, wk, b_qsa_in.id);
                    ls.s_v = makeDenseSet(vk, q8s, p9s, b_mixed.id, b_body_rot_mixed.id, wv, b_qsa_in.id);
                    if (want_hmx_prefill) {
                        ls.hmx_q = c.tf_hmx_pack_q4_from_vk(wq.w.ptr, wq.s.asU16().ptr, wq.b.asU16().ptr, wq.n, wq.k);
                        ls.hmx_k = c.tf_hmx_pack_q4_from_vk(wk.w.ptr, wk.s.asU16().ptr, wk.b.asU16().ptr, wk.n, wk.k);
                        ls.hmx_v = c.tf_hmx_pack_q4_from_vk(wv.w.ptr, wv.s.asU16().ptr, wv.b.asU16().ptr, wv.n, wv.k);
                    }
                }
                var wo = try loadDenseChunkedOpt(vk, &r, body_pack_ptr, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.o_proj.weight", .{L}), D, NQ * HD, load_scratch, q4_mode);
                if (p953_esc4) {
                    const te0 = nowNs();
                    try repackP953ToEsc4(a, vk, &wo, &esc4_stats);
                    esc4_repack_ns += nowNs() - te0;
                }
                ls.ts_wout = wo.is_ts;
                if (!wo.is_ts) body_all_ts = false;
                if (want_body_check and wo.is_ts) try body_check_recs.append(a, .{ .cat = 6, .w_buf = wo.w, .esc4_q4_buf = wo.esc4_q4, .esc4_meta_buf = wo.esc4_meta, .rows = wo.n, .cols = wo.k, .rot_block = wo.rot_block, .rot_sign_idx = wo.rot_sign_idx });
                ls.wout_w_id = wo.w.id;
                ls.wout_s_id = wo.s.id;
                ls.wout_b_id = wo.b.id;
                const qn = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.q_norm.weight", .{L}), HD, centered, load_scratch);
                const kn = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.self_attn.k_norm.weight", .{L}), HD, centered, load_scratch);
                const b_kc = try VkBuf.alloc(vk, MAX_CTX * NKV * HD * 2);
                const b_vc = try VkBuf.alloc(vk, MAX_CTX * NKV * HD * 2);
                ls.b_kc_id = b_kc.id;
                ls.b_vc_id = b_vc.id;
                ls.b_kc_buf = b_kc;
                ls.b_vc_buf = b_vc;
                ls.b_qn_id = qn.id;
                ls.b_kn_id = kn.id;
                ls.s_qsa_prep = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_PREP, &[_]i32{ b_qsa_in.id, qn.id, kn.id, b_qsa_q.id, b_kc.id, b_vc.id }, 6);
                ls.s_qsa_attn = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_ATTN, &[_]i32{ b_qsa_q.id, b_qsa_in.id, b_kc.id, b_vc.id, b_qsa_out.id }, 5);
                ls.s_wout = makeDenseSet(vk, q8s, if (want_mtp) c.VK_PIPE_P953_GEMV_M2 else c.VK_PIPE_P953_GEMV, b_qsa_out.id, b_body_rot_qsa_out.id, wo, b_branch.id);
                if (want_hmx_prefill) {
                    ls.hmx_wout = c.tf_hmx_pack_q4_from_vk(wo.w.ptr, wo.s.asU16().ptr, wo.b.asU16().ptr, wo.n, wo.k);
                }
                if (want_mtp) {
                    ls.s_qsa_prep_m2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_PREP_MB, &[_]i32{ b_qsa_in.id, qn.id, kn.id, b_qsa_q.id, b_kc.id, b_vc.id }, 6);
                    ls.s_qsa_attn_m2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_ATTN_MB, &[_]i32{ b_qsa_q.id, b_qsa_in.id, b_kc.id, b_vc.id, b_qsa_out.id }, 5);
                    const o_qp = [_]u64{ QSA_PW * 2, 0, 0, NQ * HD * 2, 0, 0 };
                    const r_qp = [_]u64{ QSA_PW * 2, 0, 0, NQ * HD * 2, 0, 0 };
                    ls.s_qsa_prep_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_QSA_PREP, &[_]i32{ b_qsa_in.id, qn.id, kn.id, b_qsa_q.id, b_kc.id, b_vc.id }, &o_qp, &r_qp, 6);
                    const o_qa = [_]u64{ NQ * HD * 2, QSA_PW * 2, 0, 0, NQ * HD * 2 };
                    const r_qa = [_]u64{ NQ * HD * 2, QSA_PW * 2, 0, 0, NQ * HD * 2 };
                    ls.s_qsa_attn_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_QSA_ATTN, &[_]i32{ b_qsa_q.id, b_qsa_in.id, b_kc.id, b_vc.id, b_qsa_out.id }, &o_qa, &r_qa, 5);
                }
            }

            const mn = try loadF32Vec(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp_hyper_connection.hc_norm.weight", .{L}), W, centered, load_scratch);
            const md = try loadDenseChunkedOpt(vk, &r, body_pack_ptr, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_down.weight", .{L}), LR, W, load_scratch, q4_mode);
            const mu = try loadDenseHcUpOpt(vk, &r, body_pack_ptr, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_up.weight", .{L}), S, D, LR, load_scratch, q4_mode);
            const mi = try loadBf16(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp_hyper_connection.block_inject_weight.weight", .{L}), S * W, load_scratch);
            const wr = blk_wr: {
                if (router_ov) |*ro| {
                    if (ro.has(L)) {
                        const b = try VkBuf.alloc(vk, NE * D * 2);
                        _ = try ro.layerBf16(a, L, NE, D, b.asU16()[0 .. NE * D]);
                        break :blk_wr b;
                    }
                }
                break :blk_wr try loadBf16(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.gate.weight", .{L}), NE * D, load_scratch);
            };
            const wg = try loadBf16(vk, &r, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.shared_expert_gate.weight", .{L}), D, load_scratch);
            const sg = try loadDenseChunkedOpt(vk, &r, body_pack_ptr, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.shared_expert.gate_proj.weight", .{L}), MI, D, load_scratch, q4_mode);
            const su = try loadDenseChunkedOpt(vk, &r, body_pack_ptr, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.shared_expert.up_proj.weight", .{L}), MI, D, load_scratch, q4_mode);
            const sd = try loadDenseChunkedOpt(vk, &r, body_pack_ptr, try std.fmt.bufPrint(&nb, "model.language_model.layers.{d}.mlp.shared_expert.down_proj.weight", .{L}), D, MI, load_scratch, q4_mode);
            if (sg.is_ts != su.is_ts) return error.TernaryBodyMixedSharedGua;
            ls.ts_mlp_down = md.is_ts;
            ls.ts_mlp_up = mu.is_ts;
            ls.ts_sh_gua = sg.is_ts;
            ls.ts_sh_down = sd.is_ts;
            if (!md.is_ts or !mu.is_ts or !sg.is_ts or !sd.is_ts) body_all_ts = false;
            if (want_body_check and md.is_ts) try body_check_recs.append(a, .{ .cat = 1, .w_buf = md.w, .rows = md.n, .cols = md.k, .rot_block = md.rot_block, .rot_sign_idx = md.rot_sign_idx, .act_mode = 1 });
            if (want_body_check and mu.is_ts) try body_check_recs.append(a, .{ .cat = 2, .w_buf = mu.w, .rows = mu.n, .cols = mu.k, .rot_block = mu.rot_block, .rot_sign_idx = mu.rot_sign_idx });
            if (want_body_check and sg.is_ts) try body_check_recs.append(a, .{ .cat = 7, .w_buf = sg.w, .mate_w_buf = su.w, .rows = sg.n, .cols = sg.k, .rot_block = sg.rot_block, .rot_sign_idx = sg.rot_sign_idx });
            if (want_body_check and sd.is_ts) try body_check_recs.append(a, .{ .cat = 8, .w_buf = sd.w, .rows = sd.n, .cols = sd.k, .rot_block = sd.rot_block, .rot_sign_idx = sd.rot_sign_idx });

            ls.s_mlp_wbnorm = makeHcWbNormSet(vk, want_mtp, md.is_ts, b_h.id, b_branch.id, b_inj.id, mn.id, b_normed.id, body_sign_2048_id, b_body_rot_normed.id);
            ls.s_mlp_down = makeDenseSet(vk, if (want_mtp) p_gemv_sn_m2 else p_gemv_sn, if (want_mtp) c.VK_PIPE_P953_GEMV_SN_M2 else c.VK_PIPE_P953_GEMV_SN, b_normed.id, b_body_rot_normed.id, md, b_low.id);
            if (p953_fuse_v2 and want_mtp and md.is_ts) {
                ls.s_mlp_down_inj = c.tf_vk_l0_make_set(vk, c.VK_PIPE_P953_GEMV_SN_INJ_M2, &[_]i32{ b_body_rot_normed.id, md.w.id, md.w.id, b_low.id, b_normed.id, mi.id, b_inj.id }, 7);
            }
            ls.s_mlp_inj = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_BF16_GEMV_M2 else c.VK_PIPE_BF16_GEMV, &[_]i32{ b_normed.id, mi.id, b_inj.id }, 3);
            ls.s_mlp_up = makeHcUpSet(vk, if (want_mtp) p_hc_up_m2 else p_hc_up, if (want_mtp) c.VK_PIPE_HC_UP_MIX_P953_M2 else c.VK_PIPE_HC_UP_MIX_P953, b_low.id, b_body_rot_low.id, body_sign_256_id, mu, b_normed.id, b_mixed.id);
            if (want_mtp and mu.is_ts) {
                if (p953_fuse_hc_up) {
                    ls.s_mlp_up_v2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX_P953_M2_V2, &[_]i32{ b_low.id, mu.w.id, mu.w.id, b_normed.id, body_sign_256_id, b_mixed.id }, 6);
                }
                if (p953_fuse_v2 and ts_info != null and ts_info.?.rot_in == 128 and ts_sin_id >= 0) {
                    ls.s_mlp_up_rot = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX_P953_ROT_M2, &[_]i32{ b_low.id, mu.w.id, mu.w.id, b_normed.id, body_sign_256_id, b_mixed.id, ts_sin_id, ts_bufs[0].id }, 8);
                }
            }
            ls.s_router_logits = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_ROUTER_LOGITS_M2 else c.VK_PIPE_ROUTER_LOGITS, &[_]i32{ b_mixed.id, wr.id, wg.id, b_rlog.id }, 4);
            wr_ids[L] = wr.id;
            wg_ids[L] = wg.id;
            mn_ids[L] = mn.id;
            md_w_ids[L] = md.w.id; md_s_ids[L] = md.s.id; md_b_ids[L] = md.b.id;
            mi_ids[L] = mi.id;
            mu_w_ids[L] = mu.w.id; mu_s_ids[L] = mu.s.id; mu_b_ids[L] = mu.b.id;
            ls.s_sh_gua = makeShGuaSet(vk, if (want_mtp) p_sh_gua_m2 else p_sh_gua, if (want_mtp) c.VK_PIPE_SHARED_GUA_P953_M2 else c.VK_PIPE_SHARED_GUA_P953, b_mixed.id, b_body_rot_mixed.id, sg, su, b_sh_act.id);
            ls.s_sh_down = makeShDownSet(vk, if (want_mtp) p_gemv_sn_m2 else p_gemv_sn, if (want_mtp) c.VK_PIPE_P953_GEMV_ROT512_M2 else c.VK_PIPE_P953_GEMV_ROT512, b_sh_act.id, body_sign_512_id, sd, b_mlp_out.id);
            if (want_mtp and sd.is_ts and s_body_rot_sh_act >= 0) {
                ls.s_sh_down_p953_pre = c.tf_vk_l0_make_set(vk, c.VK_PIPE_P953_GEMV_M2_LORA, &[_]i32{
                    b_body_rot_sh_act.id, sd.w.id, sd.w.id, b_mlp_out.id, sd.w.id, b_body_rot_sh_act.id,
                }, 6);
            }
            if (p953_fuse_v2 and want_mtp and sd.is_ts and MI == 512 and body_sign_512_id >= 0) {
                ls.s_sh_down_rot512_pre = c.tf_vk_l0_make_set(vk, c.VK_PIPE_P953_GEMV_ROT512_M2_LORA, &[_]i32{
                    b_sh_act.id, sd.w.id, sd.w.id, body_sign_512_id, b_mlp_out.id, sd.w.id, b_sh_act.id,
                }, 7);
            }
            ls.sg_w_id = sg.w.id;
            ls.sg_s_id = sg.s.id;
            ls.sg_b_id = sg.b.id;
            ls.su_w_id = su.w.id;
            ls.su_s_id = su.s.id;
            ls.su_b_id = su.b.id;
            ls.sd_w_id = sd.w.id;
            ls.sd_s_id = sd.s.id;
            ls.sd_b_id = sd.b.id;
            if (want_mtp) {
                const o_mn = [_]u64{ W * 2, D * 2, INJ_STRIDE_B, 0, W * 2 };
                const r_mn = [_]u64{ W * 2, D * 2, INJ_STRIDE_B, 0, W * 2 };
                ls.s_mlp_wbnorm_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_h.id, b_branch.id, b_inj.id, mn.id, b_normed.id }, &o_mn, &r_mn, 5);
                const o_mi = [_]u64{ W * 2, 0, INJ_STRIDE_B };
                const r_mi = [_]u64{ W * 2, 0, INJ_STRIDE_B };
                ls.s_mlp_inj_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_BF16_GEMV, &[_]i32{ b_normed.id, mi.id, b_inj.id }, &o_mi, &r_mi, 3);
                if (!mu.is_ts) {
                    const o_mu = [_]u64{ LR * 2, 0, 0, 0, W * 2, D * 2 };
                    const r_mu = [_]u64{ LR * 2, 0, 0, 0, W * 2, D * 2 };
                    ls.s_mlp_up_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_HC_UP_MIX, &[_]i32{ b_low.id, mu.w.id, mu.s.id, mu.b.id, b_normed.id, b_mixed.id }, &o_mu, &r_mu, 6);
                }
                const o_rl = [_]u64{ D * 2, 0, 0, RLOG_STRIDE_B };
                const r_rl = [_]u64{ D * 2, 0, 0, RLOG_STRIDE_B };
                ls.s_router_logits_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ROUTER_LOGITS, &[_]i32{ b_mixed.id, wr.id, wg.id, b_rlog.id }, &o_rl, &r_rl, 4);
                if (!sg.is_ts) {
                    const o_sg = [_]u64{ D * 2, 0, 0, 0, 0, 0, 0, MI * 2 };
                    const r_sg = [_]u64{ D * 2, 0, 0, 0, 0, 0, 0, MI * 2 };
                    ls.s_sh_gua_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_SHARED_GUA, &[_]i32{ b_mixed.id, sg.w.id, sg.s.id, sg.b.id, su.w.id, su.s.id, su.b.id, b_sh_act.id }, &o_sg, &r_sg, 8);
                }
            }
            layers[L] = ls;
        }
        if (want_hmx_prefill) {
            var hmx_ok = true;
            for (0..mc.layers) |L| {
                const l = layers[L];
                const ok = if (l.is_linear)
                    (l.hmx_qkv != null and l.hmx_z != null and l.hmx_wout != null)
                else
                    (l.hmx_q != null and l.hmx_k != null and l.hmx_v != null and l.hmx_wout != null);
                if (!ok) {
                    hmx_ok = false;
                    break;
                }
            }
            if (!hmx_ok) {
                std.debug.print("VK_HMX: weight pack failed (ION OOM or unsupported shape); falling back to GPU\n", .{});
                for (0..mc.layers) |L| {
                    c.tf_hmx_free_weight(layers[L].hmx_qkv);
                    c.tf_hmx_free_weight(layers[L].hmx_z);
                    c.tf_hmx_free_weight(layers[L].hmx_wout);
                    c.tf_hmx_free_weight(layers[L].hmx_q);
                    c.tf_hmx_free_weight(layers[L].hmx_k);
                    c.tf_hmx_free_weight(layers[L].hmx_v);
                    layers[L].hmx_qkv = null;
                    layers[L].hmx_z = null;
                    layers[L].hmx_wout = null;
                    layers[L].hmx_q = null;
                    layers[L].hmx_k = null;
                    layers[L].hmx_v = null;
                }
                c.tf_hmx_shutdown();
                want_hmx_prefill = false;
            }
        }
        for (0..mc.layers - 1) |L| {
            layers[L].s_pf_router_logits = c.tf_vk_l0_make_set(vk, if (want_mtp) c.VK_PIPE_ROUTER_LOGITS_M2 else c.VK_PIPE_ROUTER_LOGITS, &[_]i32{ b_mixed.id, wr_ids[L + 1], wg_ids[L + 1], b_pf_logs.id }, 4);
            if (p953_fuse_v2 and want_mtp) {
                layers[L].s_router_logits_dual = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTER_LOGITS_M2_DUAL, &[_]i32{ b_mixed.id, wr_ids[L], wg_ids[L], b_rlog.id, wr_ids[L + 1], wg_ids[L + 1], b_pf_logs.id }, 7);
            }
        }

        const fn_norm = try loadF32Vec(vk, &r, "model.language_model.hyper_connection_mixer.hc_norm.weight", W, centered, load_scratch);
        const fn_down = try loadDenseChunkedOpt(vk, &r, body_pack_ptr, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", LR, W, load_scratch, q4_mode);
        const fn_up = try loadDenseHcUpOpt(vk, &r, body_pack_ptr, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", S, D, LR, load_scratch, q4_mode);
        var w_lm = try loadDenseChunkedOpt(vk, &r, body_pack_ptr, "lm_head.weight", VOCAB, D, load_scratch, q4_lm);
        if (p953_esc4) {
            const te0 = nowNs();
            try repackP953ToEsc4(a, vk, &w_lm, &esc4_stats);
            esc4_repack_ns += nowNs() - te0;
            esc4_stats.printSummary(@as(f64, @floatFromInt(esc4_repack_ns)) / 1e6);
        }
        if (!fn_down.is_ts or !fn_up.is_ts) body_all_ts = false;
        if (want_body_check and fn_down.is_ts) try body_check_recs.append(a, .{ .cat = 1, .w_buf = fn_down.w, .rows = fn_down.n, .cols = fn_down.k, .rot_block = fn_down.rot_block, .rot_sign_idx = fn_down.rot_sign_idx, .act_mode = 1 });
        if (want_body_check and fn_up.is_ts) try body_check_recs.append(a, .{ .cat = 2, .w_buf = fn_up.w, .rows = fn_up.n, .cols = fn_up.k, .rot_block = fn_up.rot_block, .rot_sign_idx = fn_up.rot_sign_idx });
        if (want_body_check and w_lm.is_ts) try body_check_recs.append(a, .{ .cat = 9, .w_buf = w_lm.w, .esc4_q4_buf = w_lm.esc4_q4, .esc4_meta_buf = w_lm.esc4_meta, .spec_w_buf = w_lm.spec_w, .spec_ids_buf = w_lm.spec_ids, .spec_count = w_lm.spec_count, .rows = w_lm.n, .cols = w_lm.k, .rot_block = w_lm.rot_block, .rot_sign_idx = w_lm.rot_sign_idx });
        const s_lm_head_spec: i32 = if (w_lm.is_ts and w_lm.spec_count > 0)
            c.tf_vk_l0_make_set(vk, c.VK_PIPE_P2731_ROWS, &[_]i32{ b_body_rot_mixed.id, w_lm.spec_w.?.id, w_lm.spec_ids.?.id, b_logits.id }, 4)
        else
            -1;
        const t_after_weights: u64 = if (prof_open) nowNs() else 0;

        var s_final_norm_t1: i32 = -1;
        var s_final_up_t1: i32 = -1;
        var s_argmax_p1_t1: i32 = -1;
        var s_argmax_p2_t1: i32 = -1;
        var s_argmax_p1_t2: i32 = -1;
        var s_argmax_p2_t2: i32 = -1;
        var s_argmax_p1_t3: i32 = -1;
        var s_argmax_p2_t3: i32 = -1;
        var s_dry_p1: i32 = -1;
        var s_dry_p2: i32 = -1;
        var s_dry_p3: i32 = -1;
        const dry_slot_bytes: u64 = dry.MAX_CANDIDATES * @sizeOf(dry.Candidate);
        const o_dry0 = [_]u64{ 0, 0 };
        const r_dry0 = [_]u64{ VOCAB * 2, dry_slot_bytes };
        const s_dry_p0 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_DRY_PENALTY, &[_]i32{ b_logits.id, b_dry.id }, &o_dry0, &r_dry0, 2);
        var s_route_topk_t1: i32 = -1;
        var s_pf_topk_t1: i32 = -1;
        var s_moe_gus_t1: i32 = -1;
        var s_moe_down_t1: i32 = -1;
        var s_moe_gus_m2: i32 = -1;
        var s_moe_down_m2: i32 = -1;
        var s_combine_t1: i32 = -1;
        var s_wb_t1: i32 = -1;
        var s_combine_m2: i32 = -1;
        var s_wb_m2: i32 = -1;
        var mtp_sets: ?MtpSets = null;

        if (want_mtp) {
            const o_fn = [_]u64{ W * 2, D * 2, INJ_STRIDE_B, 0, W * 2 };
            const r_fn = [_]u64{ W * 2, D * 2, INJ_STRIDE_B, 0, W * 2 };
            s_final_norm_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_HC_WB_NORM, &[_]i32{ b_h.id, b_branch.id, b_inj.id, fn_norm.id, b_normed.id }, &o_fn, &r_fn, 5);
            if (!fn_up.is_ts) {
                const o_fu = [_]u64{ LR * 2, 0, 0, 0, W * 2, D * 2 };
                const r_fu = [_]u64{ LR * 2, 0, 0, 0, W * 2, D * 2 };
                s_final_up_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_HC_UP_MIX, &[_]i32{ b_low.id, fn_up.w.id, fn_up.s.id, fn_up.b.id, b_normed.id, b_mixed.id }, &o_fu, &r_fu, 6);
            }
            const o_a1 = [_]u64{ VOCAB * 2, 256 * 4, 256 * 4, 256 * 4 };
            const r_a1 = [_]u64{ VOCAB * 2, 256 * 4, 256 * 4, 256 * 4 };
            s_argmax_p1_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ARGMAX_P1, &[_]i32{ b_logits.id, b_am_pv.id, b_am_pi.id, b_am_pnf.id }, &o_a1, &r_a1, 4);
            const o_a2 = [_]u64{ 256 * 4, 256 * 4, 256 * 4, 256 };
            const r_a2 = [_]u64{ 256 * 4, 256 * 4, 256 * 4, 256 };
            s_argmax_p2_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ARGMAX_P2, &[_]i32{ b_am_pv.id, b_am_pi.id, b_am_pnf.id, b_am_out.id }, &o_a2, &r_a2, 4);
            const o_a1_2 = [_]u64{ 2 * VOCAB * 2, 2 * 256 * 4, 2 * 256 * 4, 2 * 256 * 4 };
            s_argmax_p1_t2 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ARGMAX_P1, &[_]i32{ b_logits.id, b_am_pv.id, b_am_pi.id, b_am_pnf.id }, &o_a1_2, &r_a1, 4);
            const o_a2_2 = [_]u64{ 2 * 256 * 4, 2 * 256 * 4, 2 * 256 * 4, 512 };
            s_argmax_p2_t2 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ARGMAX_P2, &[_]i32{ b_am_pv.id, b_am_pi.id, b_am_pnf.id, b_am_out.id }, &o_a2_2, &r_a2, 4);
            const o_a1_3 = [_]u64{ 3 * VOCAB * 2, 3 * 256 * 4, 3 * 256 * 4, 3 * 256 * 4 };
            s_argmax_p1_t3 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ARGMAX_P1, &[_]i32{ b_logits.id, b_am_pv.id, b_am_pi.id, b_am_pnf.id }, &o_a1_3, &r_a1, 4);
            const o_a2_3 = [_]u64{ 3 * 256 * 4, 3 * 256 * 4, 3 * 256 * 4, 768 };
            s_argmax_p2_t3 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ARGMAX_P2, &[_]i32{ b_am_pv.id, b_am_pi.id, b_am_pnf.id, b_am_out.id }, &o_a2_3, &r_a2, 4);
            const o_dry1 = [_]u64{ VOCAB * 2, dry_slot_bytes };
            const r_dry1 = [_]u64{ VOCAB * 2, dry_slot_bytes };
            s_dry_p1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_DRY_PENALTY, &[_]i32{ b_logits.id, b_dry.id }, &o_dry1, &r_dry1, 2);
            const o_dry2 = [_]u64{ 2 * VOCAB * 2, 2 * dry_slot_bytes };
            s_dry_p2 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_DRY_PENALTY, &[_]i32{ b_logits.id, b_dry.id }, &o_dry2, &r_dry1, 2);
            const o_dry3 = [_]u64{ 3 * VOCAB * 2, 3 * dry_slot_bytes };
            s_dry_p3 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_DRY_PENALTY, &[_]i32{ b_logits.id, b_dry.id }, &o_dry3, &r_dry1, 2);
            const o_rt = [_]u64{ RLOG_STRIDE_B, PICKS_STRIDE_B, PICKS_STRIDE_B };
            const r_rt = [_]u64{ RLOG_STRIDE_B, PICKS_STRIDE_B, PICKS_STRIDE_B };
            s_route_topk_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ROUTE_TOPK, &[_]i32{ b_rlog.id, b_picks.id, b_wts.id }, &o_rt, &r_rt, 3);
            s_pf_topk_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_ROUTE_TOPK, &[_]i32{ b_pf_logs.id, b_pf_picks.id, b_pf_wts.id }, &o_rt, &r_rt, 3);
            const o_mg = [_]u64{ D * 2, 0, 0, 0, 0, PICKS_STRIDE_B, 0, TK * MI * 2, 0 };
            const r_mg = [_]u64{ D * 2, 0, 0, 0, 0, PICKS_STRIDE_B, 0, TK * MI * 2, 0 };
            s_moe_gus_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MOE_GATE_UP_SILU, &[_]i32{ b_mixed.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_gate.id, ec.b_gs_up.id, b_picks.id, ec.b_slot_map.id, b_moe_act.id, ec.b_w1.id }, &o_mg, &r_mg, 9);
            const o_md = [_]u64{ TK * MI * 2, 0, 0, 0, PICKS_STRIDE_B, 0, TK * D * 2, 0 };
            const r_md = [_]u64{ TK * MI * 2, 0, 0, 0, PICKS_STRIDE_B, 0, TK * D * 2, 0 };
            s_moe_down_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MOE_NVFP4, &[_]i32{ b_moe_act.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_down.id, b_picks.id, ec.b_slot_map.id, b_moe_ys.id, ec.b_w1.id }, &o_md, &r_md, 8);
            s_moe_gus_m2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_GATE_UP_SILU_M2, &[_]i32{ b_mixed.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_gate.id, ec.b_gs_up.id, ec.b_union.id, b_moe_act.id, ec.b_w1.id }, 8);
            s_moe_down_m2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_NVFP4_M2, &[_]i32{ b_moe_act.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_down.id, ec.b_union.id, b_moe_ys.id, ec.b_w1.id }, 7);
            const o_cb = [_]u64{ TK * D * 2, PICKS_STRIDE_B, D * 2 };
            const r_cb = [_]u64{ TK * D * 2, PICKS_STRIDE_B, D * 2 };
            s_combine_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MOE_COMBINE, &[_]i32{ b_moe_ys.id, b_wts.id, b_mlp_out.id }, &o_cb, &r_cb, 3);
            const o_wb = [_]u64{ W * 2, D * 2, INJ_STRIDE_B };
            const r_wb = [_]u64{ W * 2, D * 2, INJ_STRIDE_B };
            s_wb_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_WRITEBACK, &[_]i32{ b_h.id, b_mlp_out.id, b_inj.id }, &o_wb, &r_wb, 3);
            s_combine_m2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_COMBINE_M2, &[_]i32{ b_moe_ys.id, b_wts.id, b_mlp_out.id }, 3);
            s_wb_m2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_WRITEBACK_M2, &[_]i32{ b_h.id, b_mlp_out.id, b_inj.id }, 3);

            // Load MTP-1 head dense weights + KV cache (2-slot buffers for fused mtpAbsorbAndDraft!)
            const b_mtp_emb = try VkBuf.alloc(vk, 2 * D * 2);
            const b_mtp_saved_h = try VkBuf.alloc(vk, W * 2);
            const b_mtp_enorm = try VkBuf.alloc(vk, 2 * D * 2);
            const b_mtp_hnorm = try VkBuf.alloc(vk, 2 * W * 2);
            const b_mtp_fe = try VkBuf.alloc(vk, 2 * D * 2);
            const b_mtp_h = try VkBuf.alloc(vk, 2 * W * 2);
            const b_mtp_kc = try VkBuf.alloc(vk, MAX_CTX * NKV * HD * 2);
            const b_mtp_vc = try VkBuf.alloc(vk, MAX_CTX * NKV * HD * 2);

            const ne_w = try loadF32Vec(vk, &r, "mtp.pre_fc_norm_embedding.weight", D, centered, load_scratch);
            const nh_w = try loadF32Vec(vk, &r, "mtp.pre_fc_norm_hidden.weight", W, centered, load_scratch);
            const fc_emb = try loadDenseChunked(vk, &r, "mtp.fc_embedding.weight", D, D, load_scratch, q4_mode);
            const fc_hid = try loadDenseChunked(vk, &r, "mtp.fc_hidden.weight", D, D, load_scratch, q4_mode);
            const m_an = try loadF32Vec(vk, &r, "mtp.layers.0.attn_hyper_connection.hc_norm.weight", W, centered, load_scratch);
            const m_ad = try loadDenseChunked(vk, &r, "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", LR, W, load_scratch, q4_mode);
            const m_au = try loadDenseHcUp(vk, &r, "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", S, D, LR, load_scratch, q4_mode);
            const m_ai = try loadBf16(vk, &r, "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", S * W, load_scratch);
            const m_qkv_names = [_][]const u8{
                "mtp.layers.0.self_attn.q_proj.weight",
                "mtp.layers.0.self_attn.k_proj.weight",
                "mtp.layers.0.self_attn.v_proj.weight",
            };
            const m_qkv_ns = [_]u32{ NQ * 2 * HD, NKV * HD, NKV * HD };
            const m_wqkv = try loadDenseConcat(vk, &r, &m_qkv_names, &m_qkv_ns, D, load_scratch, q4_mode);
            const m_wo = try loadDenseChunked(vk, &r, "mtp.layers.0.self_attn.o_proj.weight", D, NQ * HD, load_scratch, q4_mode);
            const m_qn = try loadF32Vec(vk, &r, "mtp.layers.0.self_attn.q_norm.weight", HD, centered, load_scratch);
            const m_kn = try loadF32Vec(vk, &r, "mtp.layers.0.self_attn.k_norm.weight", HD, centered, load_scratch);
            const m_mn = try loadF32Vec(vk, &r, "mtp.layers.0.mlp_hyper_connection.hc_norm.weight", W, centered, load_scratch);
            const m_md = try loadDenseChunked(vk, &r, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", LR, W, load_scratch, q4_mode);
            const m_mu = try loadDenseHcUp(vk, &r, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", S, D, LR, load_scratch, q4_mode);
            const m_mi = try loadBf16(vk, &r, "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", S * W, load_scratch);
            const m_wr = try loadBf16(vk, &r, "mtp.layers.0.mlp.gate.weight", NE * D, load_scratch);
            const m_wg = try loadBf16(vk, &r, "mtp.layers.0.mlp.shared_expert_gate.weight", D, load_scratch);
            const m_sg = try loadDenseChunked(vk, &r, "mtp.layers.0.mlp.shared_expert.gate_proj.weight", MI, D, load_scratch, q4_mode);
            const m_su = try loadDenseChunked(vk, &r, "mtp.layers.0.mlp.shared_expert.up_proj.weight", MI, D, load_scratch, q4_mode);
            const m_sd = try loadDenseChunked(vk, &r, "mtp.layers.0.mlp.shared_expert.down_proj.weight", D, MI, load_scratch, q4_mode);
            const m_fn = try loadF32Vec(vk, &r, "mtp.hyper_connection_mixer.hc_norm.weight", W, centered, load_scratch);
            const m_fd = try loadDenseChunked(vk, &r, "mtp.hyper_connection_mixer.input_mix_weight_down.weight", LR, W, load_scratch, q4_mode);
            const m_fu = try loadDenseHcUp(vk, &r, "mtp.hyper_connection_mixer.input_mix_weight_up.weight", S, D, LR, load_scratch, q4_mode);

            const o_pn1 = [_]u64{ 0, W * 2, 0, 0, 0, 0 };
            const r_pn1 = [_]u64{ D * 2, W * 2, 0, 0, D * 2, W * 2 };
            const o_pn1_t1 = [_]u64{ D * 2, W * 2, 0, 0, D * 2, W * 2 };
            const r_pn1_t1 = [_]u64{ D * 2, W * 2, 0, 0, D * 2, W * 2 };
            const o_pn2 = [_]u64{ 0, 2 * W * 2, 0, 0, 0, 0 };
            const o_pn2_t1 = [_]u64{ D * 2, 2 * W * 2, 0, 0, D * 2, W * 2 };
            const o_pn3 = [_]u64{ 0, 3 * W * 2, 0, 0, 0, 0 };
            const o_pn3_t1 = [_]u64{ D * 2, 3 * W * 2, 0, 0, D * 2, W * 2 };
            const o_af_t1 = [_]u64{ D * 2, W * 2 };
            const r_af_t1 = [_]u64{ D * 2, W * 2 };
            const o_mqa_t1 = [_]u64{ NQ * HD * 2, QSA_PW * 2, 0, 0, 0 };
            const r_mqa_t1 = [_]u64{ NQ * HD * 2, QSA_PW * 2, 0, 0, NQ * HD * 2 };
            const o_mmn_t1 = [_]u64{ W * 2, 0, INJ_STRIDE_B, 0, 0 };
            const r_mmn_t1 = [_]u64{ W * 2, D * 2, INJ_STRIDE_B, 0, W * 2 };
            const o_mwb_t1 = [_]u64{ W * 2, 0, 0 };
            const r_mwb_t1 = [_]u64{ W * 2, D * 2, INJ_STRIDE_B };
            const o_mfn_t1 = [_]u64{ W * 2, 0, 0, 0, 0 };
            const r_mfn_t1 = [_]u64{ W * 2, D * 2, INJ_STRIDE_B, 0, W * 2 };
            var fc_hid_sets: [4]i32 = undefined;
            for (0..4) |s_idx| {
                const off_b: u64 = @as(u64, s_idx) * D * 2;
                const o_fh = [_]u64{ off_b, 0, 0, 0, off_b };
                const r_fh = [_]u64{ D * 2, 0, 0, 0, D * 2 };
                fc_hid_sets[s_idx] = c.tf_vk_l0_make_set_ranged(vk, p_gemv, &[_]i32{ b_mtp_hnorm.id, fc_hid.w.id, fc_hid.s.id, fc_hid.b.id, b_mtp_h.id }, &o_fh, &r_fh, 5);
            }
            mtp_sets = .{
                .b_emb = b_mtp_emb,
                .b_saved_h = b_mtp_saved_h,
                .b_kc = b_mtp_kc,
                .b_vc = b_mtp_vc,
                .s_pre_norm0 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, 6),
                .s_pre_norm1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, &o_pn1, &r_pn1, 6),
                .s_pre_norm1_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, &o_pn1_t1, &r_pn1_t1, 6),
                .s_pre_norm2 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, &o_pn2, &r_pn1, 6),
                .s_pre_norm2_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, &o_pn2_t1, &r_pn1_t1, 6),
                .s_pre_norm3 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, &o_pn3, &r_pn1, 6),
                .s_pre_norm3_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, &o_pn3_t1, &r_pn1_t1, 6),
                .s_pre_norm_saved = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_mtp_saved_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, 6),
                .s_pre_norm_self0 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_mtp_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, 6),
                .s_pre_norm_self1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ b_mtp_emb.id, b_mtp_h.id, ne_w.id, nh_w.id, b_mtp_enorm.id, b_mtp_hnorm.id }, &o_pn1, &r_pn1, 6),
                .s_fc_emb = c.tf_vk_l0_make_set(vk, p_gemv, &[_]i32{ b_mtp_enorm.id, fc_emb.w.id, fc_emb.s.id, fc_emb.b.id, b_mtp_fe.id }, 5),
                .s_fc_emb_m2 = c.tf_vk_l0_make_set(vk, p_gemv_m2, &[_]i32{ b_mtp_enorm.id, fc_emb.w.id, fc_emb.s.id, fc_emb.b.id, b_mtp_fe.id }, 5),
                .s_fc_hid = fc_hid_sets,
                .s_fc_hid_mb = if (q4_mode) c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_mtp_hnorm.id, fc_hid.w.id, fc_hid.s.id, fc_hid.b.id, b_mtp_h.id }, 5) else -1,
                .s_add_fe = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MTP_ADD_FE, &[_]i32{ b_mtp_fe.id, b_mtp_h.id }, 2),
                .s_add_fe_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_MTP_ADD_FE, &[_]i32{ b_mtp_fe.id, b_mtp_h.id }, &o_af_t1, &r_af_t1, 2),
                .s_attn_norm = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_WB_NORM_M2, &[_]i32{ b_mtp_h.id, b_branch.id, b_inj.id, m_an.id, b_normed.id }, 5),
                .s_attn_down = c.tf_vk_l0_make_set(vk, p_gemv_sn, &[_]i32{ b_normed.id, m_ad.w.id, m_ad.s.id, m_ad.b.id, b_low.id }, 5),
                .s_attn_down_m2 = c.tf_vk_l0_make_set(vk, p_gemv_sn_m2, &[_]i32{ b_normed.id, m_ad.w.id, m_ad.s.id, m_ad.b.id, b_low.id }, 5),
                .s_attn_inj = c.tf_vk_l0_make_set(vk, c.VK_PIPE_BF16_GEMV_M2, &[_]i32{ b_normed.id, m_ai.id, b_inj.id }, 3),
                .s_attn_up = c.tf_vk_l0_make_set(vk, p_hc_up, &[_]i32{ b_low.id, m_au.w.id, m_au.s.id, m_au.b.id, b_normed.id, b_mixed.id }, 6),
                .s_attn_up_m2 = c.tf_vk_l0_make_set(vk, p_hc_up_m2, &[_]i32{ b_low.id, m_au.w.id, m_au.s.id, m_au.b.id, b_normed.id, b_mixed.id }, 6),
                .s_qkv = c.tf_vk_l0_make_set(vk, p_gemv, &[_]i32{ b_mixed.id, m_wqkv.w.id, m_wqkv.s.id, m_wqkv.b.id, b_qsa_in.id }, 5),
                .s_qkv_m2 = c.tf_vk_l0_make_set(vk, p_gemv_m2, &[_]i32{ b_mixed.id, m_wqkv.w.id, m_wqkv.s.id, m_wqkv.b.id, b_qsa_in.id }, 5),
                .s_qsa_prep = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_PREP, &[_]i32{ b_qsa_in.id, m_qn.id, m_kn.id, b_qsa_q.id, b_mtp_kc.id, b_mtp_vc.id }, 6),
                .s_qsa_prep_m2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_PREP_MB, &[_]i32{ b_qsa_in.id, m_qn.id, m_kn.id, b_qsa_q.id, b_mtp_kc.id, b_mtp_vc.id }, 6),
                .s_qsa_attn = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_ATTN, &[_]i32{ b_qsa_q.id, b_qsa_in.id, b_mtp_kc.id, b_mtp_vc.id, b_qsa_out.id }, 5),
                .s_qsa_attn_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_QSA_ATTN, &[_]i32{ b_qsa_q.id, b_qsa_in.id, b_mtp_kc.id, b_mtp_vc.id, b_qsa_out.id }, &o_mqa_t1, &r_mqa_t1, 5),
                .s_wout = c.tf_vk_l0_make_set(vk, p_gemv, &[_]i32{ b_qsa_out.id, m_wo.w.id, m_wo.s.id, m_wo.b.id, b_branch.id }, 5),
                .s_mlp_wbnorm = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_WB_NORM_M2, &[_]i32{ b_mtp_h.id, b_branch.id, b_inj.id, m_mn.id, b_normed.id }, 5),
                .s_mlp_wbnorm_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_HC_WB_NORM_M2, &[_]i32{ b_mtp_h.id, b_branch.id, b_inj.id, m_mn.id, b_normed.id }, &o_mmn_t1, &r_mmn_t1, 5),
                .s_mlp_down = c.tf_vk_l0_make_set(vk, p_gemv_sn, &[_]i32{ b_normed.id, m_md.w.id, m_md.s.id, m_md.b.id, b_low.id }, 5),
                .s_mlp_inj = c.tf_vk_l0_make_set(vk, c.VK_PIPE_BF16_GEMV_M2, &[_]i32{ b_normed.id, m_mi.id, b_inj.id }, 3),
                .s_mlp_up = c.tf_vk_l0_make_set(vk, p_hc_up, &[_]i32{ b_low.id, m_mu.w.id, m_mu.s.id, m_mu.b.id, b_normed.id, b_mixed.id }, 6),
                .s_router_logits = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTER_LOGITS, &[_]i32{ b_mixed.id, m_wr.id, m_wg.id, b_rlog.id }, 4),
                .s_sh_gua = c.tf_vk_l0_make_set(vk, p_sh_gua, &[_]i32{ b_mixed.id, m_sg.w.id, m_sg.s.id, m_sg.b.id, m_su.w.id, m_su.s.id, m_su.b.id, b_sh_act.id }, 8),
                .s_sh_down = c.tf_vk_l0_make_set(vk, p_gemv, &[_]i32{ b_sh_act.id, m_sd.w.id, m_sd.s.id, m_sd.b.id, b_mlp_out.id }, 5),
                .s_wb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_WRITEBACK, &[_]i32{ b_mtp_h.id, b_mlp_out.id, b_inj.id }, 3),
                .s_wb_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_WRITEBACK, &[_]i32{ b_mtp_h.id, b_mlp_out.id, b_inj.id }, &o_mwb_t1, &r_mwb_t1, 3),
                .s_final_norm = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_WB_NORM_M2, &[_]i32{ b_mtp_h.id, b_mlp_out.id, b_inj.id, m_fn.id, b_normed.id }, 5),
                .s_final_norm_t1 = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_HC_WB_NORM_M2, &[_]i32{ b_mtp_h.id, b_mlp_out.id, b_inj.id, m_fn.id, b_normed.id }, &o_mfn_t1, &r_mfn_t1, 5),
                .s_final_down = c.tf_vk_l0_make_set(vk, p_gemv_sn, &[_]i32{ b_normed.id, m_fd.w.id, m_fd.s.id, m_fd.b.id, b_low.id }, 5),
                .s_final_up = c.tf_vk_l0_make_set(vk, p_hc_up, &[_]i32{ b_low.id, m_fu.w.id, m_fu.s.id, m_fu.b.id, b_normed.id, b_mixed.id }, 6),
                .s_lm_head = makeDenseSet(vk, p_lm, c.VK_PIPE_P953_GEMV, b_mixed.id, b_body_rot_mixed.id, w_lm, b_logits.id),
                .ne_w_id = ne_w.id,
                .nh_w_id = nh_w.id,
                .fc_emb_w_id = fc_emb.w.id,
                .fc_emb_s_id = fc_emb.s.id,
                .fc_emb_b_id = fc_emb.b.id,
                .fc_hid_w_id = fc_hid.w.id,
                .fc_hid_s_id = fc_hid.s.id,
                .fc_hid_b_id = fc_hid.b.id,
                .an_id = m_an.id,
                .ad_w_id = m_ad.w.id,
                .ad_s_id = m_ad.s.id,
                .ad_b_id = m_ad.b.id,
                .au_w_id = m_au.w.id,
                .au_s_id = m_au.s.id,
                .au_b_id = m_au.b.id,
                .qkv_w_id = m_wqkv.w.id,
                .qkv_s_id = m_wqkv.s.id,
                .qkv_b_id = m_wqkv.b.id,
                .qn_id = m_qn.id,
                .kn_id = m_kn.id,
                .kc_id = b_mtp_kc.id,
                .vc_id = b_mtp_vc.id,
            };
        }

        const t_after_mtp: u64 = if (prof_open) nowNs() else 0;
        var ck_qsa_ns: u64 = 0;
        var ck_coop_body_ns: u64 = 0;
        var ck_moe_idot_ns: u64 = 0;
        var ck: ?ChunkPrefill = null;
        var ck_pinned: []bool = &.{};
        const ck_env = envPrefillChunk();
        const ck_tok: u32 = if (ck_env > 0) ck_env else if ((ts_info != null or body_on or envPrefillGpuBatch()) and std.c.getenv("TF_VK_PREFILL_CHUNK") == null) 512 else 0;
        if (ck_tok > 0 and ec.slots < 256 + 64) {
            std.debug.print("VK_PREFILL_CHUNK off: expert cache has {d} slots, needs >= 320\n", .{ec.slots});
        } else if (ck_tok > 0) {
            const ut: u32 = if (want_mtp) 2 else 1;
            const units: u32 = @max(@as(u32, 1), ck_tok / ut);
            const h_bytes: u32 = ut * W * 2;
            const sz_mixed: u32 = ut * D * 2;
            const sz_picks: u32 = if (want_mtp) 2 * PICKS_STRIDE_B else (TK + 1) * 4;
            const sz_inj: u32 = if (want_mtp) 2 * INJ_STRIDE_B else S * 2;
            const off_mixed: u32 = h_bytes;
            const off_picks: u32 = off_mixed + sz_mixed;
            const off_wts: u32 = off_picks + sz_picks;
            const off_inj: u32 = off_wts + sz_picks;
            const snap_stride: u32 = ((off_inj + sz_inj + 255) / 256) * 256;
            const ple_bytes: u32 = ut * @as(u32, @intCast(mc.ple_dim)) * 2;
            const ck_h = try VkBuf.alloc(vk, @as(usize, units) * h_bytes);
            const ck_snap = try VkBuf.alloc(vk, @as(usize, units) * snap_stride);
            const ck_ple = try VkBuf.alloc(vk, @as(usize, units) * ple_bytes);
            const ck_umap = try VkBuf.alloc(vk, @as(usize, units) * 256);
            const P = c.VK_PIPE_COPY_U32;
            ck = .{
                .max_tok = units * ut,
                .unit_tok = ut,
                .max_units = units,
                .h_bytes = h_bytes,
                .ple_bytes = ple_bytes,
                .snap_stride = snap_stride,
                .off_mixed = off_mixed,
                .off_picks = off_picks,
                .off_wts = off_wts,
                .off_inj = off_inj,
                .sz_mixed = sz_mixed,
                .sz_picks = sz_picks,
                .sz_inj = sz_inj,
                .b_h = ck_h,
                .b_snap = ck_snap,
                .b_ple = ck_ple,
                .b_umap = ck_umap,
                .s_h_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ ck_h.id, b_h.id }, 2),
                .s_h_out = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_h.id, ck_h.id }, 2),
                .s_ple_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ ck_ple.id, b_ple_emb.id }, 2),
                .s_snap_h = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_h.id, ck_snap.id }, 2),
                .s_snap_mixed = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_mixed.id, ck_snap.id }, 2),
                .s_snap_picks = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_picks.id, ck_snap.id }, 2),
                .s_snap_wts = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_wts.id, ck_snap.id }, 2),
                .s_snap_inj = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_inj.id, ck_snap.id }, 2),
                .s_rest_h = c.tf_vk_l0_make_set(vk, P, &[_]i32{ ck_snap.id, b_h.id }, 2),
                .s_rest_mixed = c.tf_vk_l0_make_set(vk, P, &[_]i32{ ck_snap.id, b_mixed.id }, 2),
                .s_rest_picks = c.tf_vk_l0_make_set(vk, P, &[_]i32{ ck_snap.id, b_picks.id }, 2),
                .s_rest_wts = c.tf_vk_l0_make_set(vk, P, &[_]i32{ ck_snap.id, b_wts.id }, 2),
                .s_rest_inj = c.tf_vk_l0_make_set(vk, P, &[_]i32{ ck_snap.id, b_inj.id }, 2),
                .s_umap_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ ck_umap.id, ec.b_union.id }, 2),
                .pin_list = try a.alloc(i32, 256),
                .n_uniq = try a.alloc(u32, units),
            };
            if (mtp_sets) |ms_ck| {
                const max_t_mtp: usize = @as(usize, units) * ut;
                const b_mec = try VkBuf.alloc(vk, max_t_mtp * D * 2);
                ck.?.b_mtp_emb_ck = b_mec;
                ck.?.s_mtp_emb_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_mec.id, ms_ck.b_emb.id }, 2);
            }
            const gpu_batch_shapes_ok = q4_mode and want_mtp and (D % 512 == 0) and (VW % 512 == 0) and ((NQ * HD) % 512 == 0) and (W % 512 == 0);
            const body_mb_default = body_on and (std.c.getenv("TF_VK_PREFILL_MB") == null);
            const want_gpu_batch = !want_hmx_prefill and (envPrefillGpuBatch() or body_mb_default) and gpu_batch_shapes_ok and (units * ut <= 1024);
            if ((want_hmx_prefill or want_gpu_batch) and units * ut <= 1024) {
                const max_t: usize = @as(usize, units) * ut;
                const gdn_stride: usize = if (want_mtp) PW_STRIDE else PW;
                const attn_dim: usize = @max(@as(usize, VW), @as(usize, NQ * HD));
                const b_hm = try VkBuf.alloc(vk, max_t * D * 2);
                const b_hg = try VkBuf.alloc(vk, max_t * gdn_stride * 2);
                const b_hq = try VkBuf.alloc(vk, max_t * QSA_PW * 2);
                const b_ha = try VkBuf.alloc(vk, max_t * attn_dim * 2);
                const b_hb = try VkBuf.alloc(vk, max_t * D * 2);
                const b_hi = try VkBuf.alloc(vk, @as(usize, units) * sz_inj);
                ck.?.hmx_on = want_hmx_prefill;
                ck.?.gpu_batch_on = want_gpu_batch;
                ck.?.gpu_body_mb = body_on and want_gpu_batch;
                ck.?.b_hmx_mixed = b_hm;
                ck.?.b_hmx_gdn_in = b_hg;
                ck.?.b_hmx_qsa_in = b_hq;
                ck.?.b_hmx_attn_out = b_ha;
                ck.?.b_hmx_branch = b_hb;
                ck.?.b_hmx_inj = b_hi;
                ck.?.s_hmx_mixed_out = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_mixed.id, b_hm.id }, 2);
                ck.?.s_hmx_mixed_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_hm.id, b_mixed.id }, 2);
                ck.?.s_hmx_gdn_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_hg.id, b_gdn_in.id }, 2);
                ck.?.s_hmx_qsa_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_hq.id, b_qsa_in.id }, 2);
                ck.?.s_hmx_gdn_out = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_gdn_out.id, b_ha.id }, 2);
                ck.?.s_hmx_qsa_out = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_qsa_out.id, b_ha.id }, 2);
                ck.?.s_hmx_branch_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_hb.id, b_branch.id }, 2);
                ck.?.s_hmx_inj_out = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_inj.id, b_hi.id }, 2);
                ck.?.s_hmx_inj_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_hi.id, b_inj.id }, 2);
                var b_rot_mb_id: i32 = -1;
                if (body_on and want_gpu_batch) {
                    const b_rmb = try VkBuf.alloc(vk, max_t * W * 4);
                    b_rot_mb_id = b_rmb.id;
                    ck.?.b_body_rot_mb = b_rmb;
                    ck.?.s_body_rot_mixed_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_BF16, &[_]i32{ b_hm.id, body_sign_2048_id, b_rmb.id }, 3);
                    ck.?.s_body_rot_attn_out_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_BF16, &[_]i32{ b_ha.id, body_sign_2048_id, b_rmb.id }, 3);
                }
                var batch_fb = if (want_gpu_batch) envBatchFallback() else BatchFallback{};
                if (want_gpu_batch and body_on) {
                    if (p953_sn64_mb_req == 2) {
                        const want_sg64 = c.tf_vk_l0_has_sg64(vk) != 0;
                        if (want_sg64 and c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_P953_GEMV_SN64_MB_R2_SG64) == 0) {
                            ck.?.p953_sn64_mb_mode = 2;
                            ck.?.p953_sn64_mb_pipe = c.VK_PIPE_P953_GEMV_SN64_MB_R2_SG64;
                            std.debug.print("VK_P953_SN64_MB on: mode=r2 (4r x 4m 64-lane exact P953 small-N batched GEMM, sg64=1)\n", .{});
                        } else if (c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_P953_GEMV_SN64_MB_R2) == 0) {
                            ck.?.p953_sn64_mb_mode = 2;
                            ck.?.p953_sn64_mb_pipe = c.VK_PIPE_P953_GEMV_SN64_MB_R2;
                            std.debug.print("VK_P953_SN64_MB on: mode=r2 (4r x 4m 64-lane exact P953 small-N batched GEMM, sg64=0)\n", .{});
                        } else {
                            batch_fb.hc_a1 = true;
                            batch_fb.hc_a5 = true;
                            batch_fb.a2 = true;
                            std.debug.print("VK_P953_SN64_MB warn: R2 compile failed; falling back to exact M2 for HC/A2\n", .{});
                        }
                    } else {
                        std.debug.print("VK_P953_SN64_MB off: mode=raw (32-lane P953_GEMV_MB)\n", .{});
                    }
                }
                ck.?.batch_fb = batch_fb;
                const p953_sn_mb_pipe: u32 = ck.?.p953_sn64_mb_pipe;
                if (want_gpu_batch) {
                    for (&layers) |*ls_b| {
                        const out_proj_dst = if (ls_b.is_linear) b_hg.id else b_hq.id;
                        const proj_is_ts = if (ls_b.is_linear) ls_b.ts_gdn_proj else ls_b.ts_qsa_qkv;
                        if (ls_b.proj_w_id >= 0) {
                            ls_b.s_proj_mb = if (proj_is_ts)
                                c.tf_vk_l0_make_set(vk, c.VK_PIPE_P953_GEMV_MB, &[_]i32{ b_rot_mb_id, ls_b.proj_w_id, ls_b.proj_w_id, out_proj_dst }, 4)
                            else
                                c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_hm.id, ls_b.proj_w_id, ls_b.proj_s_id, ls_b.proj_b_id, out_proj_dst }, 5);
                        }
                        if (ls_b.is_linear and ls_b.s_gdn_proj < 0) {
                            ls_b.s_qkv_mb = if (ls_b.ts_qkv)
                                c.tf_vk_l0_make_set(vk, c.VK_PIPE_P953_GEMV_MB, &[_]i32{ b_rot_mb_id, ls_b.qkv_w_id, ls_b.qkv_w_id, b_hg.id }, 4)
                            else
                                c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_hm.id, ls_b.qkv_w_id, ls_b.qkv_s_id, ls_b.qkv_b_id, b_hg.id }, 5);
                            ls_b.s_z_mb = if (ls_b.ts_z)
                                c.tf_vk_l0_make_set(vk, c.VK_PIPE_P953_GEMV_MB, &[_]i32{ b_rot_mb_id, ls_b.z_w_id, ls_b.z_w_id, b_hg.id }, 4)
                            else
                                c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_hm.id, ls_b.z_w_id, ls_b.z_s_id, ls_b.z_b_id, b_hg.id }, 5);
                        } else if (!ls_b.is_linear and ls_b.s_qsa_qkv < 0) {
                            ls_b.s_q_mb = if (ls_b.ts_q)
                                c.tf_vk_l0_make_set(vk, c.VK_PIPE_P953_GEMV_MB, &[_]i32{ b_rot_mb_id, ls_b.q_w_id, ls_b.q_w_id, b_hq.id }, 4)
                            else
                                c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_hm.id, ls_b.q_w_id, ls_b.q_s_id, ls_b.q_b_id, b_hq.id }, 5);
                            ls_b.s_k_mb = if (ls_b.ts_k)
                                c.tf_vk_l0_make_set(vk, p953_sn_mb_pipe, &[_]i32{ b_rot_mb_id, ls_b.k_w_id, ls_b.k_w_id, b_hq.id }, 4)
                            else
                                c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_hm.id, ls_b.k_w_id, ls_b.k_s_id, ls_b.k_b_id, b_hq.id }, 5);
                            ls_b.s_v_mb = if (ls_b.ts_v)
                                c.tf_vk_l0_make_set(vk, p953_sn_mb_pipe, &[_]i32{ b_rot_mb_id, ls_b.v_w_id, ls_b.v_w_id, b_hq.id }, 4)
                            else
                                c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_hm.id, ls_b.v_w_id, ls_b.v_s_id, ls_b.v_b_id, b_hq.id }, 5);
                        }
                        ls_b.s_wout_mb = if (ls_b.ts_wout)
                            c.tf_vk_l0_make_set(vk, c.VK_PIPE_P953_GEMV_MB, &[_]i32{ b_rot_mb_id, ls_b.wout_w_id, ls_b.wout_w_id, b_hb.id }, 4)
                        else
                            c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_ha.id, ls_b.wout_w_id, ls_b.wout_s_id, ls_b.wout_b_id, b_hb.id }, 5);
                    }
                    if (batch_fb.a2) {
                        ck.?.s_fb_gdn_in_out = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_gdn_in.id, b_hg.id }, 2);
                        ck.?.s_fb_qsa_in_out = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_qsa_in.id, b_hq.id }, 2);
                    }
                    if (batch_fb.a4) {
                        ck.?.s_fb_gdn_out_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_ha.id, b_gdn_out.id }, 2);
                        ck.?.s_fb_qsa_out_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_ha.id, b_qsa_out.id }, 2);
                        ck.?.s_fb_branch_out = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_branch.id, b_hb.id }, 2);
                    }
                    std.debug.print("VK_GPU_PREFILL_BATCH on: max_tok={d} (Job 1 chunk-wide Phase A batching, body={s})\n", .{ max_t, if (body_on) "P953" else "Q4" });
                    if (batch_fb.any()) {
                        std.debug.print("VK_BATCH_FALLBACK active: a2={d} a4={d} gdn_front={d} gdn_recur={d} qsa_m2={d} qsa_1tok={d} qsa_chunk={d} hc_a1={d} hc_a5={d} overlap={d} sh_mlp={d}\n", .{
                            @intFromBool(batch_fb.a2),
                            @intFromBool(batch_fb.a4),
                            @intFromBool(batch_fb.gdn_front),
                            @intFromBool(batch_fb.gdn_recur),
                            @intFromBool(batch_fb.qsa_m2),
                            @intFromBool(batch_fb.qsa_1tok),
                            @intFromBool(batch_fb.qsa_chunk),
                            @intFromBool(batch_fb.hc_a1),
                            @intFromBool(batch_fb.hc_a5),
                            @intFromBool(batch_fb.overlap),
                            @intFromBool(batch_fb.sh_mlp),
                        });
                    }
                }
                const want_qsa_mb = envPrefillQsaMb() or (want_gpu_batch and std.c.getenv("TF_VK_PREFILL_QSA_MB") == null);
                if (want_qsa_mb) {
                    const t_qsa0: u64 = if (prof_open) nowNs() else 0;
                    const b_qm = try VkBuf.alloc(vk, max_t * NQ * HD * 2);
                    ck.?.qsa_mb_on = true;
                    ck.?.b_qsa_q_mb = b_qm;
                    for (&layers) |*ls_q| {
                        if (!ls_q.is_linear) {
                            ls_q.s_qsa_prep_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_PREP_MB, &[_]i32{ b_hq.id, ls_q.b_qn_id, ls_q.b_kn_id, b_qm.id, ls_q.b_kc_id, ls_q.b_vc_id }, 6);
                            ls_q.s_qsa_attn_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_ATTN_MB, &[_]i32{ b_qm.id, b_hq.id, ls_q.b_kc_id, ls_q.b_vc_id, b_ha.id }, 5);
                        }
                    }
                    if (envQsaCoopAttn()) {
                        const g_size: u32 = if (NKV > 0 and NQ % NKV == 0) (NQ / NKV) else 0;
                        const g_pow2 = (g_size > 0) and ((g_size & (g_size - 1)) == 0) and (g_size <= 64);
                        if (HD != 256 or !g_pow2) {
                            std.debug.print("VK_QSA_COOP_ATTN warn: incompatible QSA shapes (NQ={d} NKV={d} HD={d}); falling back\n", .{ NQ, NKV, HD });
                        } else if (c.tf_vk_l0_has_coop_f16_attn(vk) == 0) {
                            std.debug.print("VK_QSA_COOP_ATTN warn: GPU lacks VK_KHR_cooperative_matrix f16 (64x32x16 + sg64); falling back\n", .{});
                        } else {
                            const ok_qsa_coop = c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_QSA_PACK_Q_F16) == 0 and
                                c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_QSA_PACK_KV_F16) == 0 and
                                c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_QSA_ATTN_COOP_F16) == 0;
                            if (ok_qsa_coop) {
                                const max_q_rows_pad: usize = ((max_t * @as(usize, g_size) + 63) / 64) * 64;
                                const max_kv_pad: usize = ((@as(usize, MAX_CTX) + 127) / 128) * 128;
                                const sz_qp: usize = max_q_rows_pad * 256 * 2;
                                const sz_kt: usize = max_kv_pad * 256 * 2;
                                const sz_vp: usize = max_kv_pad * 256 * 2;
                                const b_qp = try VkBuf.alloc(vk, sz_qp);
                                const b_kt = try VkBuf.alloc(vk, sz_kt);
                                const b_vp = try VkBuf.alloc(vk, sz_vp);
                                ck.?.qsa_coop_on = true;
                                ck.?.s_qsa_pack_q_f16 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_PACK_Q_F16, &[_]i32{ b_qm.id, b_qp.id }, 2);
                                ck.?.s_qsa_attn_coop_f16 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_ATTN_COOP_F16, &[_]i32{ b_qp.id, b_hq.id, b_kt.id, b_vp.id, b_ha.id }, 5);
                                for (&layers) |*ls_q| {
                                    if (!ls_q.is_linear) {
                                        ls_q.s_qsa_pack_kv_f16 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_PACK_KV_F16, &[_]i32{ ls_q.b_kc_id, ls_q.b_vc_id, b_kt.id, b_vp.id }, 4);
                                    }
                                }
                                const scratch_mb = @as(f64, @floatFromInt(sz_qp + sz_kt + sz_vp)) / (1024.0 * 1024.0);
                                std.debug.print("VK_QSA_COOP_ATTN on: max_tok={d} max_ctx_pad={d} g={d} scratch_mb={d:.2} (f16 64x32x16 GQA-64x128 per-kvh L2)\n", .{ max_t, max_kv_pad, g_size, scratch_mb });
                            } else {
                                std.debug.print("VK_QSA_COOP_ATTN warn: lazy coop f16 pipeline compile failed; falling back\n", .{});
                            }
                        }
                    }
                    var use_qsa_chunk = false;
                    var qsa_chunk_sg64 = false;
                    const qsa_chunk_min_ctx: u32 = envQsaChunkMinCtx();
                    if (!ck.?.qsa_coop_on) {
                        const qsa_chunk_ok = (HD == 256) and (NKV > 0) and (NQ % 4 == 0) and ((NQ / NKV) % 4 == 0);
                        const want_qsa_chunk = qsa_chunk_ok and !batch_fb.qsa_chunk and envQsaChunkAttn(want_gpu_batch);
                        if (want_qsa_chunk) {
                            qsa_chunk_sg64 = c.tf_vk_l0_has_sg64(vk) != 0 and
                                c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_QSA_ATTN_CHUNK_MB_SG64) == 0;
                            const qsa_chunk_pipe: u32 = if (qsa_chunk_sg64) c.VK_PIPE_QSA_ATTN_CHUNK_MB_SG64 else c.VK_PIPE_QSA_ATTN_CHUNK_MB;
                            if (qsa_chunk_sg64 or c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_QSA_ATTN_CHUNK_MB) == 0) {
                                use_qsa_chunk = true;
                                ck.?.qsa_chunk_on = true;
                                ck.?.qsa_chunk_pipe = qsa_chunk_pipe;
                                ck.?.qsa_chunk_min_ctx = qsa_chunk_min_ctx;
                                for (&layers) |*ls_q| {
                                    if (!ls_q.is_linear) {
                                        ls_q.s_qsa_attn_chunk_mb = c.tf_vk_l0_make_set(vk, qsa_chunk_pipe, &[_]i32{ b_qm.id, b_hq.id, ls_q.b_kc_id, ls_q.b_vc_id, b_ha.id }, 5);
                                    }
                                }
                            }
                        }
                    }
                    if (ck.?.qsa_coop_on) {
                        std.debug.print("VK_PREFILL_QSA_MB on: max_tok={d} (coopMat f16 64x32x16 FlashAttn, 64x KV-reuse)\n", .{max_t});
                    } else if (use_qsa_chunk) {
                        std.debug.print("VK_PREFILL_QSA_MB on: max_tok={d} (chunk-wide 1D 4-GQA-head x 4-tok {s} min_ctx={d})\n", .{ max_t, if (qsa_chunk_sg64) "sg64-0sh_half" else "sg32-fallback", qsa_chunk_min_ctx });
                    } else {
                        std.debug.print("VK_PREFILL_QSA_MB on: max_tok={d} (4-tok KV-reuse + subgroupAdd)\n", .{max_t});
                    }
                    if (prof_open) ck_qsa_ns = nowNs() - t_qsa0;
                }
                const want_gdn_mb = envPrefillGdnMb() or (want_gpu_batch and std.c.getenv("TF_VK_PREFILL_GDN_MB") == null);
                if (q4_mode and want_gdn_mb) {
                    const b_gfm = try VkBuf.alloc(vk, max_t * CH * 4);
                    ck.?.gdn_mb_on = true;
                    ck.?.b_gdn_front_mb = b_gfm;
                    if (batch_fb.gdn_front) {
                        ck.?.s_fb_gdn_front_out = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_gdn_front.id, b_gfm.id }, 2);
                    }
                    const recur_pipe = gdnRecurPipeFor(want_gpu_batch);
                    var first_lin: ?*LayerSets = null;
                    for (&layers) |*ls_g| {
                        if (ls_g.is_linear) {
                            if (first_lin == null) first_lin = ls_g;
                            if (ls_g.wb_w_id >= 0) {
                                ls_g.s_b_mb = if (ls_g.ts_b)
                                    c.tf_vk_l0_make_set(vk, c.VK_PIPE_P953_GEMV_MB, &[_]i32{ b_rot_mb_id, ls_g.wb_w_id, ls_g.wb_w_id, b_hg.id }, 4)
                                else
                                    c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_hm.id, ls_g.wb_w_id, ls_g.wb_s_id, ls_g.wb_b_id, b_hg.id }, 5);
                            }
                            if (ls_g.wa_w_id >= 0) {
                                ls_g.s_a_mb = if (ls_g.ts_a)
                                    c.tf_vk_l0_make_set(vk, c.VK_PIPE_P953_GEMV_MB, &[_]i32{ b_rot_mb_id, ls_g.wa_w_id, ls_g.wa_w_id, b_hg.id }, 4)
                                else
                                    c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_hm.id, ls_g.wa_w_id, ls_g.wa_s_id, ls_g.wa_b_id, b_hg.id }, 5);
                            }
                            ls_g.s_gdn_front_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_GDN_FRONT_MB, &[_]i32{ b_hg.id, ls_g.b_conv.?.id, ls_g.cw_id, b_gfm.id }, 4);
                            ls_g.s_gdn_recur_mb = c.tf_vk_l0_make_set(vk, recur_pipe, &[_]i32{ b_hg.id, b_gfm.id, ls_g.b_state.?.id, ls_g.alog_id, ls_g.dt_id, ls_g.gnorm_id, b_ha.id }, 7);
                        }
                    }
                    var gdn_mode: batch_selftest.GdnRecurMode = .mb;
                    if (want_gpu_batch and !batch_fb.gdn_recur) {
                        if (first_lin) |fl| {
                            gdn_mode = batch_selftest.probeGdnRecurLive(a, .{
                                .vk = vk,
                                .keys = @intCast(mc.key_heads),
                                .values = VH,
                                .x_stride = PW_STRIDE,
                                .max_tok = @intCast(max_t),
                                .gate_sig = @intFromBool(mc.gate == .sigmoid),
                                .norm_mid = @intFromBool(norm_mid_bf16),
                                .eps = mc.eps,
                                .x_mb = b_hg.asU16(),
                                .x_m2 = b_gdn_in.asU16(),
                                .fr_mb = b_gfm.asF32(),
                                .fr_m2 = b_gdn_front.asF32(),
                                .state = fl.b_state.?.asF32(),
                                .out_mb = b_ha.asU16(),
                                .out_m2 = b_gdn_out.asU16(),
                                .undo = fl.b_undo.?.asF32(),
                                .s_rm2 = fl.s_gdn_recur,
                                .s_rmb = fl.s_gdn_recur_mb,
                                .bx_mb_id = b_hg.id,
                                .bfr_mb_id = b_gfm.id,
                                .bst_id = fl.b_state.?.id,
                                .balog_id = fl.alog_id,
                                .bdt_id = fl.dt_id,
                                .bnorm_id = fl.gnorm_id,
                                .bout_mb_id = b_ha.id,
                                .bundo_id = fl.b_undo.?.id,
                            });
                        }
                        if (gdn_mode == .m2_dyn) {
                            const align_b = c.tf_vk_l0_min_ssbo_align(vk);
                            const x_pair_b: u64 = 2 * @as(u64, PW_STRIDE) * 2;
                            const fr_pair_b: u64 = 2 * @as(u64, CH) * 4;
                            const out_pair_b: u64 = 2 * @as(u64, VW) * 2;
                            const max_u32: u64 = std.math.maxInt(u32);
                            const fits_u32 = (@as(u64, max_t) * @as(u64, PW_STRIDE) * 2 <= max_u32) and
                                (@as(u64, max_t) * @as(u64, CH) * 4 <= max_u32) and
                                (@as(u64, max_t) * @as(u64, VW) * 2 <= max_u32);
                            const aligned = (align_b > 0) and (x_pair_b % align_b == 0) and (fr_pair_b % align_b == 0) and (out_pair_b % align_b == 0);
                            if (c.tf_vk_l0_has_dyn_ssbo(vk) != 0 and fits_u32 and aligned and
                                c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_GDN_RECUR_M2_DYN) == 0)
                            {
                                const offs_dyn = [_]u64{ 0, 0, 0, 0, 0, 0, 0, 0 };
                                const rngs_dyn = [_]u64{ x_pair_b, fr_pair_b, 0, 0, 0, 0, out_pair_b, 0 };
                                var all_dyn_ok = true;
                                for (&layers) |*ls_g| {
                                    if (ls_g.is_linear) {
                                        const bufs_dyn = [_]i32{ b_hg.id, b_gfm.id, ls_g.b_state.?.id, ls_g.alog_id, ls_g.dt_id, ls_g.gnorm_id, b_ha.id, ls_g.b_undo.?.id };
                                        ls_g.s_gdn_recur_m2_dyn = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_GDN_RECUR_M2_DYN, &bufs_dyn, &offs_dyn, &rngs_dyn, 8);
                                        if (ls_g.s_gdn_recur_m2_dyn < 0) all_dyn_ok = false;
                                    }
                                }
                                if (!all_dyn_ok) gdn_mode = .m2_copy;
                            } else {
                                gdn_mode = .m2_copy;
                            }
                        }
                    }
                    ck.?.gdn_recur_mode = gdn_mode;
                    if (batch_fb.gdn_recur or gdn_mode == .m2_copy) {
                        ck.?.s_fb_gdn_front_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_gfm.id, b_gdn_front.id }, 2);
                    }
                    std.debug.print("VK_PREFILL_GDN_MB on: max_tok={d} (batched GDN conv + {s}, mode={s})\n", .{
                        max_t,
                        if (recur_pipe == c.VK_PIPE_GDN_RECUR_CHUNK16)
                            "chunk16 WY recurrence"
                        else if (recur_pipe == c.VK_PIPE_GDN_RECUR_CHUNK32)
                            "chunk32 WY recurrence"
                        else if (want_gpu_batch and envGdnChunk() != 0)
                            "shared-source bit-exact recurrence (WY chunk skipped for GPU batch exactness)"
                        else
                            "shared-source bit-exact recurrence",
                        gdn_mode.name(),
                    });
                }
                const want_hc_mb = envPrefillHcMb() or (want_gpu_batch and std.c.getenv("TF_VK_PREFILL_HC_MB") == null);
                if (q4_mode and want_hc_mb) {
                    const b_hcn = try VkBuf.alloc(vk, max_t * W * 2);
                    const b_hcl = try VkBuf.alloc(vk, max_t * LR * 2);
                    const b_mmx = try VkBuf.alloc(vk, max_t * D * 2);
                    const b_minj = try VkBuf.alloc(vk, max_t * INJ_STRIDE_B);
                    const b_mrl = try VkBuf.alloc(vk, max_t * RLOG_STRIDE_B);
                    const b_mpk = try VkBuf.alloc(vk, max_t * PICKS_STRIDE_B);
                    const b_mwt = try VkBuf.alloc(vk, max_t * PICKS_STRIDE_B);
                    ck.?.hc_mb_on = true;
                    ck.?.b_hc_normed = b_hcn;
                    ck.?.b_hc_low = b_hcl;
                    ck.?.b_mlp_mixed_mb = b_mmx;
                    ck.?.b_mlp_inj_mb = b_minj;
                    ck.?.b_rlog_mb = b_mrl;
                    ck.?.b_picks_mb = b_mpk;
                    ck.?.b_wts_mb = b_mwt;
                    ck.?.s_route_topk_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTE_TOPK_MB, &[_]i32{ b_mrl.id, b_mpk.id, b_mwt.id }, 3);
                    if (body_on and b_rot_mb_id >= 0) {
                        ck.?.s_body_rot_mlp_mixed_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_BF16, &[_]i32{ b_mmx.id, body_sign_2048_id, b_rot_mb_id }, 3);
                        ck.?.s_body_rot_hc_low_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_BF16, &[_]i32{ b_hcl.id, body_sign_256_id, b_rot_mb_id }, 3);
                    }
                    for (0..mc.layers) |Li| {
                        layers[Li].s_attn_norm_mb = makeHcWbNormSet(vk, true, layers[Li].ts_attn_down, ck_h.id, b_hb.id, b_hi.id, an_ids[Li], b_hcn.id, body_sign_2048_id, b_rot_mb_id);
                        layers[Li].s_attn_down_mb = if (layers[Li].ts_attn_down)
                            c.tf_vk_l0_make_set(vk, p953_sn_mb_pipe, &[_]i32{ b_rot_mb_id, ad_w_ids[Li], ad_w_ids[Li], b_hcl.id }, 4)
                        else
                            c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN64_MB, &[_]i32{ b_hcn.id, ad_w_ids[Li], ad_s_ids[Li], ad_b_ids[Li], b_hcl.id }, 5);
                        layers[Li].s_attn_inj_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_BF16_GEMV_MB, &[_]i32{ b_hcn.id, ai_ids[Li], b_hi.id }, 3);
                        layers[Li].s_attn_up_mb = if (layers[Li].ts_attn_up)
                            c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX_P953_MB, &[_]i32{ b_rot_mb_id, au_w_ids[Li], au_w_ids[Li], b_hcn.id, b_hm.id }, 5)
                        else
                            c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, &[_]i32{ b_hcl.id, au_w_ids[Li], au_s_ids[Li], au_b_ids[Li], b_hcn.id, b_hm.id }, 6);
                        layers[Li].s_mlp_wbnorm_mb = makeHcWbNormSet(vk, true, layers[Li].ts_mlp_down, ck_h.id, b_hb.id, b_hi.id, mn_ids[Li], b_hcn.id, body_sign_2048_id, b_rot_mb_id);
                        layers[Li].s_mlp_down_mb = if (layers[Li].ts_mlp_down)
                            c.tf_vk_l0_make_set(vk, p953_sn_mb_pipe, &[_]i32{ b_rot_mb_id, md_w_ids[Li], md_w_ids[Li], b_hcl.id }, 4)
                        else
                            c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN64_MB, &[_]i32{ b_hcn.id, md_w_ids[Li], md_s_ids[Li], md_b_ids[Li], b_hcl.id }, 5);
                        layers[Li].s_mlp_inj_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_BF16_GEMV_MB, &[_]i32{ b_hcn.id, mi_ids[Li], b_minj.id }, 3);
                        layers[Li].s_mlp_up_mb = if (layers[Li].ts_mlp_up)
                            c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX_P953_MB, &[_]i32{ b_rot_mb_id, mu_w_ids[Li], mu_w_ids[Li], b_hcn.id, b_mmx.id }, 5)
                        else
                            c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, &[_]i32{ b_hcl.id, mu_w_ids[Li], mu_s_ids[Li], mu_b_ids[Li], b_hcn.id, b_mmx.id }, 6);
                        layers[Li].s_router_logits_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTER_LOGITS_MB, &[_]i32{ b_mmx.id, wr_ids[Li], wg_ids[Li], b_mrl.id }, 4);
                    }
                    std.debug.print("VK_PREFILL_HC_MB on: max_tok={d} (batched A1/A5 HC + router)\n", .{max_t});
                }
                if (want_gpu_batch and envCoopBody()) {
                    const t_cb0: u64 = if (prof_open) nowNs() else 0;
                    const coop_shapes_ok = (PW % 32 == 0) and (QSA_PW % 32 == 0) and (D % 256 == 0) and (VW % 256 == 0) and ((NQ * HD) % 256 == 0);
                    if (!coop_shapes_ok) {
                        std.debug.print("VK_COOP_BODY warn: incompatible dense shapes; falling back to MB GEMV\n", .{});
                    } else if (c.tf_vk_l0_has_coop_s8_body(vk) == 0) {
                        std.debug.print("VK_COOP_BODY warn: GPU lacks VK_KHR_cooperative_matrix s8 (64x32x32 + sg64); falling back to MB GEMV\n", .{});
                    } else {
                        const ok_p953_coop = !body_on or (c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_P953_DECODE_S8) == 0 and
                            c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_P953_QUANT_F32_I8) == 0);
                        const ok_coop = ok_p953_coop and
                            c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_Q4_QUANT_BF16_I8) == 0 and
                            c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_Q4_DECODE_S8) == 0 and
                            c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_Q4_COOP_S8_GEMM) == 0;
                        if (ok_coop) {
                            const max_t_pad: usize = ((max_t + 63) / 64) * 64;
                            const max_k: usize = @max(@as(usize, D), attn_dim);
                            const max_w_elems: usize = @max(@as(usize, PW) * D, @max(@as(usize, QSA_PW) * D, @as(usize, D) * attn_dim));
                            const sz_xq: usize = max_t_pad * max_k;
                            const sz_xsc: usize = max_t_pad * (max_k / 64) * 4;
                            const sz_xsum: usize = sz_xsc;
                            const sz_wkn: usize = max_w_elems;
                            const sz_wsc: usize = (max_w_elems / 64) * 4;
                            const sz_wbi8: usize = sz_wsc;
                            const b_cxq = try VkBuf.alloc(vk, sz_xq);
                            const b_cxsc = try VkBuf.alloc(vk, sz_xsc);
                            const b_cxsum = try VkBuf.alloc(vk, sz_xsum);
                            const b_cwkn = try VkBuf.alloc(vk, sz_wkn);
                            const b_cwsc = try VkBuf.alloc(vk, sz_wsc);
                            const b_cwbi8 = try VkBuf.alloc(vk, sz_wbi8);
                            ck.?.coop_body_on = true;
                            ck.?.coop_min_tok = envCoopBodyMinTok();
                            ck.?.coop_split_2048x4096 = envCoopBodySplit512();
                            ck.?.b_coop_xq = b_cxq;
                            ck.?.b_coop_xsc = b_cxsc;
                            ck.?.b_coop_xsum = b_cxsum;
                            ck.?.b_coop_wkn = b_cwkn;
                            ck.?.b_coop_wsc = b_cwsc;
                            ck.?.b_coop_wbi8 = b_cwbi8;
                            ck.?.s_coop_quant_mixed = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_QUANT_BF16_I8, &[_]i32{ b_hm.id, b_cxq.id, b_cxsc.id, b_cxsum.id }, 4);
                            ck.?.s_coop_quant_attn = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_QUANT_BF16_I8, &[_]i32{ b_ha.id, b_cxq.id, b_cxsc.id, b_cxsum.id }, 4);
                            if (body_on and b_rot_mb_id >= 0) {
                                ck.?.s_coop_quant_rot = c.tf_vk_l0_make_set(vk, c.VK_PIPE_P953_QUANT_F32_I8, &[_]i32{ b_rot_mb_id, b_cxq.id, b_cxsc.id, b_cxsum.id }, 4);
                            }
                            ck.?.s_coop_gemm_gdn = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_COOP_S8_GEMM, &[_]i32{ b_cxq.id, b_cxsc.id, b_cxsum.id, b_cwkn.id, b_cwsc.id, b_cwbi8.id, b_hg.id }, 7);
                            ck.?.s_coop_gemm_qsa = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_COOP_S8_GEMM, &[_]i32{ b_cxq.id, b_cxsc.id, b_cxsum.id, b_cwkn.id, b_cwsc.id, b_cwbi8.id, b_hq.id }, 7);
                            ck.?.s_coop_gemm_wout = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_COOP_S8_GEMM, &[_]i32{ b_cxq.id, b_cxsc.id, b_cxsum.id, b_cwkn.id, b_cwsc.id, b_cwbi8.id, b_hb.id }, 7);
                            for (&layers) |*ls_c| {
                                const proj_is_ts = if (ls_c.is_linear) ls_c.ts_gdn_proj else ls_c.ts_qsa_qkv;
                                if (ls_c.proj_w_id >= 0) {
                                    ls_c.s_coop_dec_proj = if (proj_is_ts)
                                        c.tf_vk_l0_make_set(vk, c.VK_PIPE_P953_DECODE_S8, &[_]i32{ ls_c.proj_w_id, ls_c.proj_w_id, b_cwkn.id, b_cwsc.id, b_cwbi8.id }, 5)
                                    else
                                        c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_DECODE_S8, &[_]i32{ ls_c.proj_w_id, ls_c.proj_s_id, ls_c.proj_b_id, b_cwkn.id, b_cwsc.id, b_cwbi8.id }, 6);
                                }
                                ls_c.s_coop_dec_wout = if (ls_c.ts_wout)
                                    c.tf_vk_l0_make_set(vk, c.VK_PIPE_P953_DECODE_S8, &[_]i32{ ls_c.wout_w_id, ls_c.wout_w_id, b_cwkn.id, b_cwsc.id, b_cwbi8.id }, 5)
                                else
                                    c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_DECODE_S8, &[_]i32{ ls_c.wout_w_id, ls_c.wout_s_id, ls_c.wout_b_id, b_cwkn.id, b_cwsc.id, b_cwbi8.id }, 6);
                            }
                            const scratch_mb = @as(f64, @floatFromInt(sz_xq + sz_xsc + sz_xsum + sz_wkn + sz_wsc + sz_wbi8)) / (1024.0 * 1024.0);
                            std.debug.print("VK_COOP_BODY on: max_tok={d} min_tok={d} split_2048x4096={d} body={s} scratch_mb={d:.2}\n", .{ max_t, ck.?.coop_min_tok, @intFromBool(ck.?.coop_split_2048x4096), if (body_on) "P953" else "Q4", scratch_mb });
                        } else {
                            std.debug.print("VK_COOP_BODY warn: lazy coop pipeline compile failed; falling back to MB GEMV\n", .{});
                        }
                    }
                    if (prof_open) ck_coop_body_ns = nowNs() - t_cb0;
                }
            }
            const ts_moe_mb_default = ((ts_info != null or want_gpu_batch) and std.c.getenv("TF_VK_PREFILL_MOE_MB") == null);
            if ((exp_bits == 2 or ts_info != null) and (envPrefillMoeMb() or ts_moe_mb_default)) {
                const max_t: usize = @as(usize, units) * ut;
                const b_mx = try VkBuf.alloc(vk, max_t * D * 2);
                const b_my = try VkBuf.alloc(vk, max_t * TK * D * 2);
                const b_mt = try VkBuf.alloc(vk, max_t * TK * 16);
                const b_mt_alt = try VkBuf.alloc(vk, max_t * TK * 16);
                const b_mp = try VkBuf.alloc(vk, max_t * TK * 8);
                ck.?.moe_mb_on = true;
                ck.?.b_moe_x_mb = b_mx;
                ck.?.b_moe_ys_mb = b_my;
                ck.?.b_moe_tiles = b_mt;
                ck.?.b_moe_tiles_alt = b_mt_alt;
                ck.?.b_moe_pairs = b_mp;
                if (ts_info) |ti| {
                    const b_ts_xr_mb = try VkBuf.alloc(vk, max_t * D * 4);
                    const b_ts_h_mb = try VkBuf.alloc(vk, max_t * TK * MI * 4);
                    const b_ts_hr_mb = try VkBuf.alloc(vk, max_t * TK * MI * 4);
                    ck.?.b_moe_act_mb = b_ts_h_mb;
                    ck.?.s_ts_rot_in_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_BF16, &[_]i32{ b_mx.id, ts_sin_id, b_ts_xr_mb.id }, 3);
                    ck.?.s_ts_rot_mid_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_F32, &[_]i32{ b_ts_h_mb.id, ts_smid_id, b_ts_hr_mb.id }, 3);
                    ck.?.s_ts_rot_mid_pairs_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_F32_PAIRS, &[_]i32{ b_ts_h_mb.id, ts_smid_id, b_ts_hr_mb.id, b_mp.id }, 4);
                    const p_mb_gu: u32 = if (ti.has_bitcos) c.VK_PIPE_TS_GATE_UP_MB_BC else c.VK_PIPE_TS_GATE_UP_MB;
                    const p_mb_dn: u32 = if (ti.has_bitcos) c.VK_PIPE_TS_DOWN_MB_BC else c.VK_PIPE_TS_DOWN_MB;
                    const p_mb_gu_sc: u32 = if (ti.has_bitcos) c.VK_PIPE_TS_GATE_UP_MB_SC_BC else c.VK_PIPE_TS_GATE_UP_MB_SC;
                    const p_mb_dn_sc: u32 = if (ti.has_bitcos) c.VK_PIPE_TS_DOWN_MB_SC_BC else c.VK_PIPE_TS_DOWN_MB_SC;
                    ck.?.s_moe_gus_mb = c.tf_vk_l0_make_set(vk, p_mb_gu, &[_]i32{ b_ts_xr_mb.id, ec.b_w0.id, ec.b_w1.id, b_mt.id, b_mp.id, ec.b_ts_sinfo.id, b_ts_h_mb.id, ec.b_w2.id, ec.b_w3.id }, 9);
                    ck.?.s_moe_gus_mb_alt = c.tf_vk_l0_make_set(vk, p_mb_gu, &[_]i32{ b_ts_xr_mb.id, ec.b_w0.id, ec.b_w1.id, b_mt_alt.id, b_mp.id, ec.b_ts_sinfo.id, b_ts_h_mb.id, ec.b_w2.id, ec.b_w3.id }, 9);
                    ck.?.s_moe_down_mb = c.tf_vk_l0_make_set(vk, p_mb_dn, &[_]i32{ b_ts_hr_mb.id, ec.b_w0.id, ec.b_w1.id, b_mt.id, b_mp.id, ec.b_ts_sinfo.id, b_my.id, ec.b_w2.id, ec.b_w3.id }, 9);
                    ck.?.s_moe_down_mb_alt = c.tf_vk_l0_make_set(vk, p_mb_dn, &[_]i32{ b_ts_hr_mb.id, ec.b_w0.id, ec.b_w1.id, b_mt_alt.id, b_mp.id, ec.b_ts_sinfo.id, b_my.id, ec.b_w2.id, ec.b_w3.id }, 9);
                    var b_ts_z_mb_id: i32 = -1;
                    if (ti.has_sidecars) {
                        const b_ts_z_mb = try VkBuf.alloc(vk, max_t * TK * ts_sidecar.MAX_GU_RANK * 4);
                        b_ts_z_mb_id = b_ts_z_mb.id;
                        ck.?.s_sc_proj_gu_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_SC_PROJ_MB, &[_]i32{ b_ts_xr_mb.id, ec.b_w0.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id, b_mt.id, b_mp.id, ec.b_ts_sinfo.id, ec.b_ts_sc_info.id, b_ts_z_mb.id }, 10);
                        ck.?.s_sc_proj_gu_mb_alt = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_SC_PROJ_MB, &[_]i32{ b_ts_xr_mb.id, ec.b_w0.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id, b_mt_alt.id, b_mp.id, ec.b_ts_sinfo.id, ec.b_ts_sc_info.id, b_ts_z_mb.id }, 10);
                        ck.?.s_sc_proj_dn_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_SC_PROJ_MB, &[_]i32{ b_ts_hr_mb.id, ec.b_w0.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id, b_mt.id, b_mp.id, ec.b_ts_sinfo.id, ec.b_ts_sc_info.id, b_ts_z_mb.id }, 10);
                        ck.?.s_sc_proj_dn_mb_alt = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_SC_PROJ_MB, &[_]i32{ b_ts_hr_mb.id, ec.b_w0.id, ec.b_w1.id, ec.b_w2.id, ec.b_w3.id, b_mt_alt.id, b_mp.id, ec.b_ts_sinfo.id, ec.b_ts_sc_info.id, b_ts_z_mb.id }, 10);
                        ck.?.s_moe_gus_mb_sc = c.tf_vk_l0_make_set(vk, p_mb_gu_sc, &[_]i32{ b_ts_xr_mb.id, ec.b_w0.id, ec.b_w1.id, b_mt.id, b_mp.id, ec.b_ts_sinfo.id, b_ts_h_mb.id, ec.b_w2.id, ec.b_w3.id, ec.b_ts_sc_info.id, b_ts_z_mb.id }, 11);
                        ck.?.s_moe_gus_mb_sc_alt = c.tf_vk_l0_make_set(vk, p_mb_gu_sc, &[_]i32{ b_ts_xr_mb.id, ec.b_w0.id, ec.b_w1.id, b_mt_alt.id, b_mp.id, ec.b_ts_sinfo.id, b_ts_h_mb.id, ec.b_w2.id, ec.b_w3.id, ec.b_ts_sc_info.id, b_ts_z_mb.id }, 11);
                        ck.?.s_moe_down_mb_sc = c.tf_vk_l0_make_set(vk, p_mb_dn_sc, &[_]i32{ b_ts_hr_mb.id, ec.b_w0.id, ec.b_w1.id, b_mt.id, b_mp.id, ec.b_ts_sinfo.id, b_my.id, ec.b_w2.id, ec.b_w3.id, ec.b_ts_sc_info.id, b_ts_z_mb.id }, 11);
                        ck.?.s_moe_down_mb_sc_alt = c.tf_vk_l0_make_set(vk, p_mb_dn_sc, &[_]i32{ b_ts_hr_mb.id, ec.b_w0.id, ec.b_w1.id, b_mt_alt.id, b_mp.id, ec.b_ts_sinfo.id, b_my.id, ec.b_w2.id, ec.b_w3.id, ec.b_ts_sc_info.id, b_ts_z_mb.id }, 11);
                    }

                    if (envPrefillMoeIdot() and !ti.has_bitcos) {
                        const t_id0: u64 = if (prof_open) nowNs() else 0;
                        if (c.tf_vk_l0_has_idot4x8(vk) != 0) {
                            const grain = envInt8Grain();
                            const ok_sc = !ti.has_sidecars or (
                                c.tf_vk_l0_compile_pipe_spec_u32(vk, c.VK_PIPE_TS_ROT_F32_PAIRS_F32_Q8, grain) == 0 and
                                c.tf_vk_l0_compile_pipe_spec_u32(vk, c.VK_PIPE_TS_GATE_UP_IDOT_V2_MB_SC, grain) == 0 and
                                c.tf_vk_l0_compile_pipe_spec_u32(vk, c.VK_PIPE_TS_DOWN_IDOT_V2_MB_SC, grain) == 0);
                            const ok_p = ok_sc and
                                c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_TS_QUANT_I8) == 0 and
                                c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_TS_QUANT_I8_PAIRS) == 0 and
                                c.tf_vk_l0_compile_pipe_spec_u32(vk, c.VK_PIPE_TS_ROT_BF16_Q8, grain) == 0 and
                                c.tf_vk_l0_compile_pipe_spec_u32(vk, c.VK_PIPE_TS_ROT_F32_Q8, grain) == 0 and
                                c.tf_vk_l0_compile_pipe_spec_u32(vk, c.VK_PIPE_TS_ROT_F32_PAIRS_Q8, grain) == 0 and
                                c.tf_vk_l0_compile_pipe_spec_u32(vk, c.VK_PIPE_TS_GATE_UP_IDOT_V2_MB, grain) == 0 and
                                c.tf_vk_l0_compile_pipe_spec_u32(vk, c.VK_PIPE_TS_DOWN_IDOT_V2_MB, grain) == 0;
                            if (ok_p) {
                                const sz_xq = max_t * D;
                                const sz_xsc = max_t * (D / 32) * 4;
                                const sz_hq = max_t * TK * MI;
                                const sz_hsc = max_t * TK * (MI / 32) * 4;
                                const b_ts_xq_mb = try VkBuf.alloc(vk, sz_xq);
                                const b_ts_xsc_mb = try VkBuf.alloc(vk, sz_xsc);
                                const b_ts_hq_mb = try VkBuf.alloc(vk, sz_hq);
                                const b_ts_hsc_mb = try VkBuf.alloc(vk, sz_hsc);
                                ck.?.moe_idot_on = true;
                                ck.?.moe_idot_grain = grain;
                                ck.?.s_ts_rot_in_q8_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_BF16_Q8, &[_]i32{ b_mx.id, ts_sin_id, b_ts_xq_mb.id, b_ts_xsc_mb.id }, 4);
                                ck.?.s_ts_rot_mid_q8_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_F32_Q8, &[_]i32{ b_ts_h_mb.id, ts_smid_id, b_ts_hq_mb.id, b_ts_hsc_mb.id }, 4);
                                ck.?.s_ts_rot_mid_pairs_q8_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_F32_PAIRS_Q8, &[_]i32{ b_ts_h_mb.id, ts_smid_id, b_ts_hq_mb.id, b_ts_hsc_mb.id, b_mp.id }, 5);
                                ck.?.s_ts_quant_x_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_QUANT_I8, &[_]i32{ b_ts_xr_mb.id, b_ts_xq_mb.id, b_ts_xsc_mb.id }, 3);
                                ck.?.s_ts_quant_h_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_QUANT_I8, &[_]i32{ b_ts_hr_mb.id, b_ts_hq_mb.id, b_ts_hsc_mb.id }, 3);
                                ck.?.s_ts_quant_h_pairs_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_QUANT_I8_PAIRS, &[_]i32{ b_ts_hr_mb.id, b_ts_hq_mb.id, b_ts_hsc_mb.id, b_mp.id }, 4);
                                ck.?.s_moe_gus_idot_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_GATE_UP_IDOT_V2_MB, &[_]i32{ b_ts_xq_mb.id, ec.b_w0.id, ec.b_w1.id, b_mt.id, b_mp.id, ec.b_ts_sinfo.id, b_ts_h_mb.id, ec.b_w2.id, ec.b_w3.id, b_ts_xsc_mb.id }, 10);
                                ck.?.s_moe_gus_idot_mb_alt = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_GATE_UP_IDOT_V2_MB, &[_]i32{ b_ts_xq_mb.id, ec.b_w0.id, ec.b_w1.id, b_mt_alt.id, b_mp.id, ec.b_ts_sinfo.id, b_ts_h_mb.id, ec.b_w2.id, ec.b_w3.id, b_ts_xsc_mb.id }, 10);
                                ck.?.s_moe_down_idot_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_DOWN_IDOT_V2_MB, &[_]i32{ b_ts_hq_mb.id, ec.b_w0.id, ec.b_w1.id, b_mt.id, b_mp.id, ec.b_ts_sinfo.id, b_my.id, ec.b_w2.id, ec.b_w3.id, b_ts_hsc_mb.id }, 10);
                                ck.?.s_moe_down_idot_mb_alt = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_DOWN_IDOT_V2_MB, &[_]i32{ b_ts_hq_mb.id, ec.b_w0.id, ec.b_w1.id, b_mt_alt.id, b_mp.id, ec.b_ts_sinfo.id, b_my.id, ec.b_w2.id, ec.b_w3.id, b_ts_hsc_mb.id }, 10);
                                if (ti.has_sidecars) {
                                    ck.?.s_ts_rot_mid_pairs_f32_q8_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_F32_PAIRS_F32_Q8, &[_]i32{ b_ts_h_mb.id, ts_smid_id, b_ts_hq_mb.id, b_ts_hsc_mb.id, b_mp.id, b_ts_hr_mb.id }, 6);
                                    ck.?.s_moe_gus_idot_mb_sc = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_GATE_UP_IDOT_V2_MB_SC, &[_]i32{ b_ts_xq_mb.id, ec.b_w0.id, ec.b_w1.id, b_mt.id, b_mp.id, ec.b_ts_sinfo.id, b_ts_h_mb.id, ec.b_w2.id, ec.b_w3.id, b_ts_xsc_mb.id, ec.b_ts_sc_info.id, b_ts_z_mb_id }, 12);
                                    ck.?.s_moe_gus_idot_mb_sc_alt = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_GATE_UP_IDOT_V2_MB_SC, &[_]i32{ b_ts_xq_mb.id, ec.b_w0.id, ec.b_w1.id, b_mt_alt.id, b_mp.id, ec.b_ts_sinfo.id, b_ts_h_mb.id, ec.b_w2.id, ec.b_w3.id, b_ts_xsc_mb.id, ec.b_ts_sc_info.id, b_ts_z_mb_id }, 12);
                                    ck.?.s_moe_down_idot_mb_sc = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_DOWN_IDOT_V2_MB_SC, &[_]i32{ b_ts_hq_mb.id, ec.b_w0.id, ec.b_w1.id, b_mt.id, b_mp.id, ec.b_ts_sinfo.id, b_my.id, ec.b_w2.id, ec.b_w3.id, b_ts_hsc_mb.id, ec.b_ts_sc_info.id, b_ts_z_mb_id }, 12);
                                    ck.?.s_moe_down_idot_mb_sc_alt = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_DOWN_IDOT_V2_MB_SC, &[_]i32{ b_ts_hq_mb.id, ec.b_w0.id, ec.b_w1.id, b_mt_alt.id, b_mp.id, ec.b_ts_sinfo.id, b_my.id, ec.b_w2.id, ec.b_w3.id, b_ts_hsc_mb.id, ec.b_ts_sc_info.id, b_ts_z_mb_id }, 12);
                                }
                                const extra_mb = @as(f64, @floatFromInt(sz_xq + sz_xsc + sz_hq + sz_hsc)) / (1024.0 * 1024.0);
                                std.debug.print("VK_PREFILL_MOE_IDOT on: max_tok={d} grain={s} BM<=8 sidecars={s} extra_vram={d:.2} MB\n", .{ max_t, int8GrainName(grain), if (ti.has_sidecars) "on" else "off", extra_mb });
                            } else {
                                std.debug.print("VK_PREFILL_MOE_IDOT warn: lazy pipeline compile failed; falling back to FP32 MB\n", .{});
                            }
                        } else {
                            std.debug.print("VK_PREFILL_MOE_IDOT warn: GPU lacks accelerated dot4x8; falling back to FP32 MB\n", .{});
                        }
                        if (prof_open) ck_moe_idot_ns = nowNs() - t_id0;
                    }
                } else {
                    const b_ma = try VkBuf.alloc(vk, max_t * TK * MI * 2);
                    ck.?.b_moe_act_mb = b_ma;
                    ck.?.s_moe_gus_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB, &[_]i32{ b_mx.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_gate.id, ec.b_gs_up.id, b_mt.id, b_mp.id, b_ma.id, ec.b_w1.id }, 9);
                    ck.?.s_moe_gus_mb_alt = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB, &[_]i32{ b_mx.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_gate.id, ec.b_gs_up.id, b_mt_alt.id, b_mp.id, b_ma.id, ec.b_w1.id }, 9);
                    ck.?.s_moe_down_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_DOWN_MB, &[_]i32{ b_ma.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_down.id, b_mt.id, b_mp.id, b_my.id, ec.b_w1.id }, 8);
                    ck.?.s_moe_down_mb_alt = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_DOWN_MB, &[_]i32{ b_ma.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_down.id, b_mt_alt.id, b_mp.id, b_my.id, ec.b_w1.id }, 8);
                }
                ck.?.s_moe_ys_in = c.tf_vk_l0_make_set(vk, P, &[_]i32{ b_my.id, b_moe_ys.id }, 2);
                if (ck.?.hc_mb_on and q4_mode) {
                    const b_sact = try VkBuf.alloc(vk, max_t * MI * 2);
                    const b_sout = try VkBuf.alloc(vk, max_t * D * 2);
                    ck.?.b_sh_act_mb = b_sact;
                    ck.?.b_sh_out_mb = b_sout;
                    if (body_on and ck.?.gpu_body_mb) {
                        ck.?.s_body_rot_sh_act_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_BF16, &[_]i32{ b_sact.id, body_sign_512_id, ck.?.b_body_rot_mb.id }, 3);
                    }
                    ck.?.s_combine_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_COMBINE_M2, &[_]i32{ b_my.id, ck.?.b_wts_mb.id, b_sout.id }, 3);
                    ck.?.s_wb_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_WRITEBACK_M2, &[_]i32{ ck_h.id, b_sout.id, ck.?.b_mlp_inj_mb.id }, 3);
                    for (0..mc.layers) |Li| {
                        layers[Li].s_sh_gua_mb = if (layers[Li].ts_sh_gua)
                            c.tf_vk_l0_make_set(vk, c.VK_PIPE_SHARED_GUA_P953_MB, &[_]i32{ ck.?.b_body_rot_mb.id, layers[Li].sg_w_id, layers[Li].sg_w_id, layers[Li].su_w_id, layers[Li].su_w_id, b_sact.id }, 6)
                        else
                            c.tf_vk_l0_make_set(vk, c.VK_PIPE_SHARED_GUA_Q4_MB, &[_]i32{ ck.?.b_mlp_mixed_mb.id, layers[Li].sg_w_id, layers[Li].sg_s_id, layers[Li].sg_b_id, layers[Li].su_w_id, layers[Li].su_s_id, layers[Li].su_b_id, b_sact.id }, 8);
                        layers[Li].s_sh_down_mb = if (layers[Li].ts_sh_down)
                            c.tf_vk_l0_make_set(vk, c.VK_PIPE_P953_GEMV_MB, &[_]i32{ ck.?.b_body_rot_mb.id, layers[Li].sd_w_id, layers[Li].sd_w_id, b_sout.id }, 4)
                        else
                            c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_sact.id, layers[Li].sd_w_id, layers[Li].sd_s_id, layers[Li].sd_b_id, b_sout.id }, 5);
                    }
                }
                std.debug.print("VK_PREFILL_MOE_MB on: max_tok={d} (grouped-by-expert {s} BM<=4)\n", .{ max_t, if (ts_info != null) "TS" else "Q2" });
            }
            ck_pinned = try a.alloc(bool, ec.slots);
            @memset(ck_pinned, false);
            if (q4_mode and mtp_sets != null) {
                const ms_abs = mtp_sets.?;
                const stripe: u32 = @min(@as(u32, 64), units * ut);
                const kv_rows: u32 = 2 * NKV * HD;
                const q_rows: u64 = @as(u64, NQ) * 2 * HD;
                const kv_w_off: u64 = q_rows * (@as(u64, D) / 2);
                const kv_s_off: u64 = q_rows * (@as(u64, D) / 64) * 2;
                const kv_w_rng: u64 = @as(u64, kv_rows) * (@as(u64, D) / 2);
                const kv_s_rng: u64 = @as(u64, kv_rows) * (@as(u64, D) / 64) * 2;
                if (stripe > 0 and (kv_w_off % 256 == 0) and (kv_s_off % 256 == 0)) {
                    const b_ae = try VkBuf.alloc(vk, @as(usize, stripe) * D * 2);
                    const b_ah = try VkBuf.alloc(vk, @as(usize, stripe) * W * 2);
                    const b_afe = try VkBuf.alloc(vk, @as(usize, stripe) * D * 2);
                    const b_ax = try VkBuf.alloc(vk, @as(usize, stripe) * W * 2);
                    const b_anrm = try VkBuf.alloc(vk, @as(usize, stripe) * W * 2);
                    const b_alow = try VkBuf.alloc(vk, @as(usize, stripe) * LR * 2);
                    const b_amix = try VkBuf.alloc(vk, @as(usize, stripe) * D * 2);
                    const b_akv = try VkBuf.alloc(vk, @as(usize, stripe) * kv_rows * 2);
                    const o_kv = [_]u64{ 0, kv_w_off, kv_s_off, kv_s_off, 0 };
                    const r_kv = [_]u64{ 0, kv_w_rng, kv_s_rng, kv_s_rng, 0 };
                    ck.?.mtp_abs_on = true;
                    ck.?.mtp_abs_stripe = stripe;
                    ck.?.s_mtp_abs_pre = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MTP_PRE_NORM, &[_]i32{ ck.?.b_mtp_emb_ck.id, ck_h.id, ms_abs.ne_w_id, ms_abs.nh_w_id, b_ae.id, b_ah.id }, 6);
                    ck.?.s_mtp_abs_fce = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_ae.id, ms_abs.fc_emb_w_id, ms_abs.fc_emb_s_id, ms_abs.fc_emb_b_id, b_afe.id }, 5);
                    ck.?.s_mtp_abs_fch = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_ah.id, ms_abs.fc_hid_w_id, ms_abs.fc_hid_s_id, ms_abs.fc_hid_b_id, b_ax.id }, 5);
                    ck.?.s_mtp_abs_add = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MTP_ADD_FE, &[_]i32{ b_afe.id, b_ax.id }, 2);
                    ck.?.s_mtp_abs_an = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_WB_NORM_M2, &[_]i32{ b_ax.id, b_branch.id, b_inj.id, ms_abs.an_id, b_anrm.id }, 5);
                    ck.?.s_mtp_abs_ad = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_SN64_MB, &[_]i32{ b_anrm.id, ms_abs.ad_w_id, ms_abs.ad_s_id, ms_abs.ad_b_id, b_alow.id }, 5);
                    ck.?.s_mtp_abs_au = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, &[_]i32{ b_alow.id, ms_abs.au_w_id, ms_abs.au_s_id, ms_abs.au_b_id, b_anrm.id, b_amix.id }, 6);
                    ck.?.s_mtp_abs_kv = c.tf_vk_l0_make_set_ranged(vk, c.VK_PIPE_Q4_GEMV_SN_MB, &[_]i32{ b_amix.id, ms_abs.qkv_w_id, ms_abs.qkv_s_id, ms_abs.qkv_b_id, b_akv.id }, &o_kv, &r_kv, 5);
                    ck.?.s_mtp_abs_prep = c.tf_vk_l0_make_set(vk, c.VK_PIPE_QSA_PREP_MB, &[_]i32{ b_akv.id, ms_abs.qn_id, ms_abs.kn_id, b_qsa_q.id, ms_abs.kc_id, ms_abs.vc_id }, 6);
                }
            }
        }
        const t_flush0: u64 = if (prof_open) nowNs() else 0;
        _ = c.tf_vk_l0_flush_pipe_cache(vk);
        const t_after_flush: u64 = if (prof_open) nowNs() else 0;

        var spec_topk: usize = 8;
        if (std.c.getenv("TF_VK_SPEC_TOPK")) |ep| spec_topk = @min(@as(usize, 12), std.fmt.parseInt(usize, std.mem.span(ep), 10) catch 8);
        var spec_max: usize = 2;
        if (std.c.getenv("TF_VK_SPEC_MAX")) |ep| spec_max = @min(@as(usize, 4), std.fmt.parseInt(usize, std.mem.span(ep), 10) catch 2);
        var spec_margin: f32 = 0.10;
        if (std.c.getenv("TF_VK_SPEC_MARGIN")) |ep| spec_margin = std.fmt.parseFloat(f32, std.mem.span(ep)) catch 0.10;

        const eng = try a.create(VkQwen4Engine);
        eng.* = .{
            .a = a,
            .model_dir = try a.dupe(u8, dir),
            .vk = vk,
            .mc = mc,
            .r = r,
            .ec = ec,
            .ple_policy = ple_policy,
            .ple_info = ple_info,
            .ple_tail_toks = .{ @intCast(mc.ple_eos), @intCast(mc.ple_eos) },
            .layers = layers,
            .D = D,
            .S = S,
            .W = W,
            .LR = LR,
            .CH = CH,
            .VW = VW,
            .VH = VH,
            .NQ = NQ,
            .NKV = NKV,
            .HD = HD,
            .RD = RD,
            .MI = MI,
            .NE = NE,
            .TK = TK,
            .TOPK_NORM_K = TOPK_NORM_K,
            .VOCAB = VOCAB,
            .MAX_CTX = MAX_CTX,
            .PW_STRIDE = PW_STRIDE,
            .QSA_PW = QSA_PW,
            .conv_bf16 = conv_bf16,
            .norm_mid_bf16 = norm_mid_bf16,
            .log2_theta = log2_theta,
            .has_mtp = want_mtp,
            .q4_mode = q4_mode,
            .q4_lm = q4_lm,
            .p_gemv = p_gemv,
            .p_gemv_sn = p_gemv_sn,
            .p_gemv_m2 = p_gemv_m2,
            .p_gemv_sn_m2 = p_gemv_sn_m2,
            .p_lm = p_lm,
            .p_lm_m2 = p_lm_m2,
            .p_sh_gua = p_sh_gua,
            .p_sh_gua_m2 = p_sh_gua_m2,
            .p_hc_up = p_hc_up,
            .p_hc_up_m2 = p_hc_up_m2,
            .pf_max = pf_max,
            .async_pf = async_pf,
            .pf_guard = pf_guard,
            .pf_shared_only = pf_shared_only,
            .pf_gate = perf_runtime.PrefetchGate.init(pf_auto, pf_auto_steps),
            .mtp = mtp_sets,
            .ck = ck,
            .b_h = b_h,
            .b_picks = b_picks,
            .b_rlog = b_rlog,
            .b_ple_emb = b_ple_emb,
            .b_ple_tail = b_ple_tail,
            .b_logits = b_logits,
            .b_am_out = b_am_out,
            .b_dry = b_dry,
            .b_pf_logs = b_pf_logs,
            .b_pf_picks = b_pf_picks,
            .s_route_topk = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTE_TOPK, &[_]i32{ b_rlog.id, b_picks.id, b_wts.id }, 3),
            .s_route_topk_m2 = if (want_mtp) c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTE_TOPK_MB, &[_]i32{ b_rlog.id, b_picks.id, b_wts.id }, 3) else -1,
            .s_route_topk_m2_dual = if (p953_fuse_v2 and want_mtp) c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTE_TOPK_M2_DUAL, &[_]i32{ b_rlog.id, b_picks.id, b_wts.id, b_pf_logs.id, b_pf_picks.id, b_pf_wts.id }, 6) else -1,
            .s_pf_topk = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTE_TOPK, &[_]i32{ b_pf_logs.id, b_pf_picks.id, b_pf_wts.id }, 3),
            .s_pf_topk_t1 = s_pf_topk_t1,
            .s_pf_topk_m2 = if (want_mtp) c.tf_vk_l0_make_set(vk, c.VK_PIPE_ROUTE_TOPK_MB, &[_]i32{ b_pf_logs.id, b_pf_picks.id, b_pf_wts.id }, 3) else -1,
            .s_moe_gus = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_GATE_UP_SILU, &[_]i32{ b_mixed.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_gate.id, ec.b_gs_up.id, b_picks.id, ec.b_slot_map.id, b_moe_act.id, ec.b_w1.id }, 9),
            .s_moe_down = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_NVFP4, &[_]i32{ b_moe_act.id, ec.b_w0.id, ec.b_s.id, ec.b_gs_down.id, b_picks.id, ec.b_slot_map.id, b_moe_ys.id, ec.b_w1.id }, 8),
            .s_moe_gus_m2 = s_moe_gus_m2,
            .s_moe_down_m2 = s_moe_down_m2,
            .s_combine = c.tf_vk_l0_make_set(vk, c.VK_PIPE_MOE_COMBINE, &[_]i32{ b_moe_ys.id, b_wts.id, b_mlp_out.id }, 3),
            .s_wb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_WRITEBACK, &[_]i32{ b_h.id, b_mlp_out.id, b_inj.id }, 3),
            .s_final_norm = makeHcWbNormSet(vk, want_mtp, fn_down.is_ts, b_h.id, if (want_mtp) b_mlp_out.id else b_branch.id, b_inj.id, fn_norm.id, b_normed.id, body_sign_2048_id, b_body_rot_normed.id),
            .s_final_norm_comb = if (p953_fuse_v2 and want_mtp and fn_down.is_ts and D == 2048)
                c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_WB_NORM_ROT_COMBINE, &[_]i32{ b_h.id, b_moe_ys.id, b_wts.id, b_mlp_out.id, b_inj.id, fn_norm.id, b_normed.id, body_sign_2048_id, b_body_rot_normed.id }, 9)
            else
                -1,
            .s_final_down = makeDenseSet(vk, if (want_mtp) p_gemv_m2 else p_gemv, if (want_mtp) c.VK_PIPE_P953_GEMV_SN_M2 else c.VK_PIPE_P953_GEMV_SN, b_normed.id, b_body_rot_normed.id, fn_down, b_low.id),
            .s_final_up = makeHcUpSet(vk, if (want_mtp) p_hc_up_m2 else p_hc_up, if (want_mtp) c.VK_PIPE_HC_UP_MIX_P953_M2 else c.VK_PIPE_HC_UP_MIX_P953, b_low.id, b_body_rot_low.id, body_sign_256_id, fn_up, b_normed.id, b_mixed.id),
            .s_final_up_v2 = if (want_mtp and p953_fuse_hc_up and fn_up.is_ts)
                c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX_P953_M2_V2, &[_]i32{ b_low.id, fn_up.w.id, fn_up.w.id, b_normed.id, body_sign_256_id, b_mixed.id }, 6)
            else
                -1,
            .s_lm_head = makeDenseSet(vk, if (want_mtp) p_lm_m2 else p_lm, if (want_mtp) c.VK_PIPE_P953_GEMV_M2 else c.VK_PIPE_P953_GEMV, b_mixed.id, b_body_rot_mixed.id, w_lm, b_logits.id),
            .body_on = body_on,
            .body_all_ts = body_all_ts,
            .p953_legacy = p953_legacy,
            .p953_v3 = p953_v3,
            .p953_gemv_v2 = p953_gemv_v2,
            .p953_sn_v2 = p953_sn_v2,
            .p953_fuse_hc_up = p953_fuse_hc_up,
            .p953_fuse_mlp_rot = p953_fuse_mlp_rot,
            .p953_fuse_v2 = p953_fuse_v2,
            .p953_sh_v2 = p953_sh_v2,
            .p953_rot2048_v2 = p953_rot2048_v2,
            .p953_lora_ovl = p953_lora_ovl,
            .p953_esc4 = p953_esc4,
            .p953_deep_chain = p953_deep_chain,
            .ts_final_down = fn_down.is_ts,
            .ts_final_up = fn_up.is_ts,
            .ts_lm_head = w_lm.is_ts,
            .lm_spec_count = w_lm.spec_count,
            .s_lm_head_spec = s_lm_head_spec,
            .s_body_rot_ple = s_body_rot_ple,
            .s_body_rot_mixed = s_body_rot_mixed,
            .s_body_rot_gdn_out = s_body_rot_gdn_out,
            .s_body_rot_qsa_out = s_body_rot_qsa_out,
            .s_body_rot_sh_act = s_body_rot_sh_act,
            .s_body_rot_low = s_body_rot_low,
            .s_argmax_p1 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ARGMAX_P1, &[_]i32{ b_logits.id, b_am_pv.id, b_am_pi.id, b_am_pnf.id }, 4),
            .s_argmax_p2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_ARGMAX_P2, &[_]i32{ b_am_pv.id, b_am_pi.id, b_am_pnf.id, b_am_out.id }, 4),
            .s_dry_p0 = s_dry_p0,
            .s_dry_p1 = s_dry_p1,
            .s_dry_p2 = s_dry_p2,
            .s_dry_p3 = s_dry_p3,
            .s_route_topk_t1 = s_route_topk_t1,
            .s_moe_gus_t1 = s_moe_gus_t1,
            .s_moe_down_t1 = s_moe_down_t1,
            .s_combine_t1 = s_combine_t1,
            .s_wb_t1 = s_wb_t1,
            .s_combine_m2 = s_combine_m2,
            .s_wb_m2 = s_wb_m2,
            .s_final_norm_t1 = s_final_norm_t1,
            .s_final_up_t1 = s_final_up_t1,
            .s_argmax_p1_t1 = s_argmax_p1_t1,
            .s_argmax_p2_t1 = s_argmax_p2_t1,
            .s_argmax_p1_t2 = s_argmax_p1_t2,
            .s_argmax_p2_t2 = s_argmax_p2_t2,
            .s_argmax_p1_t3 = s_argmax_p1_t3,
            .s_argmax_p2_t3 = s_argmax_p2_t3,
            .spec_topk = spec_topk,
            .spec_max = spec_max,
            .spec_margin = spec_margin,
            .hmx_prefill = want_hmx_prefill and (ck != null) and ck.?.hmx_on,
            .want_hmx_prefill = req_hmx_prefill,
            .want_prefill_chunk = ck_tok_pre,
            .want_cache_mb = envCacheMb(),
            .want_cache_reserve_mb = envCacheReserveMb(),
            .want_cache_safe_clamp = envCacheSafeClamp(),
            .want_mtp_allowed = envMtpAllowed(),
            .want_pin_pct = envPinPct(),
        };
        eng.ec.pinned = ck_pinned;
        if (ts_info) |t| {
            if (!want_mtp) return error.TsPackNeedsDraftHead;
            eng.ts_on = true;
            eng.keep_masks = t.keep;
            eng.hit_overlap = blk: {
                if (std.c.getenv("TF_VK_HIT_OVERLAP")) |v| {
                    const s = std.mem.span(v);
                    if (s.len > 0 and s[0] == '0') break :blk false;
                }
                break :blk true;
            };
            // Non-blocking async background prefetch + anti-thrash pf_guard pairs cleanly with hit_overlap;
            // keep default pf_max=2 (override via TF_VK_PF_MAX=0..8).
            eng.ts_rot_in = t.rot_in;
            eng.ts_rot_mid = t.rot_mid;
            eng.s_ts_rot_in = ts_sets[0];
            eng.s_ts_gu = ts_sets[1];
            eng.s_ts_rot_mid = ts_sets[2];
            eng.s_ts_dn = ts_sets[3];
            eng.s_ts_gu_hit = ts_sets[4];
            eng.s_ts_dn_hit = ts_sets[5];
            eng.s_ts_gu_spec_hit = ts_sets[6];
            eng.s_ts_dn_spec_hit = ts_sets[7];
            eng.s_ts_gu_spec_miss = ts_sets[8];
            eng.s_ts_dn_spec_miss = ts_sets[9];
            eng.ts_has_sidecars = t.has_sidecars;
            eng.ts_has_bitcos = t.has_bitcos;
            eng.ts_layer_has_sc = t.layer_has_sc;
            eng.ts_max_gu_rank = t.max_gu_rank;
            eng.ts_max_dn_rank = t.max_dn_rank;
            eng.s_ts_sc_proj_gu = ts_sc_sets[0];
            eng.s_ts_sc_proj_dn = ts_sc_sets[1];
            eng.s_ts_rot_sc_dn = s_ts_rot_sc_dn;
            eng.s_ts_gu_sc = ts_sc_sets[2];
            eng.s_ts_dn_sc = ts_sc_sets[3];
            eng.s_ts_sc_proj_gu_hit = ts_sc_sets[4];
            eng.s_ts_sc_proj_dn_hit = ts_sc_sets[5];
            eng.s_ts_rot_sc_dn_hit = s_ts_rot_sc_dn_hit;
            eng.s_ts_gu_hit_sc = ts_sc_sets[6];
            eng.s_ts_dn_hit_sc = ts_sc_sets[7];
            eng.s_ts_sc_proj_gu_spec_hit = ts_sc_sets[8];
            eng.s_ts_sc_proj_dn_spec_hit = ts_sc_sets[9];
            eng.s_ts_gu_spec_hit_sc = ts_sc_sets[10];
            eng.s_ts_dn_spec_hit_sc = ts_sc_sets[11];
            eng.s_ts_sc_proj_gu_spec_miss = ts_sc_sets[12];
            eng.s_ts_sc_proj_dn_spec_miss = ts_sc_sets[13];
            eng.s_ts_gu_spec_miss_sc = ts_sc_sets[14];
            eng.s_ts_dn_spec_miss_sc = ts_sc_sets[15];
            eng.b_union_chain = chain_bufs[0];
            eng.b_ind_chain = chain_bufs[1];
            eng.s_chain_plan = s_chain_plan;
            eng.s_ts_gu_chain = s_ts_gu_chain;
            eng.s_ts_dn_chain = s_ts_dn_chain;
            eng.s_ts_sc_proj_gu_chain = s_ts_sc_proj_gu_chain;
            eng.s_ts_sc_proj_dn_chain = s_ts_sc_proj_dn_chain;
            eng.s_ts_rot_sc_dn_chain = s_ts_rot_sc_dn_chain;
            eng.s_ts_gu_chain_sc = s_ts_gu_chain_sc;
            eng.s_ts_dn_chain_sc = s_ts_dn_chain_sc;
            eng.chain_layers_max = blk_cl: {
                if (std.c.getenv("TF_VK_CHAIN_LAYERS")) |v| {
                    const parsed = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 4;
                    break :blk_cl @min(@as(u32, MAX_CHAIN_SLOTS), parsed);
                }
                break :blk_cl if (p953_deep_chain) 12 else 4;
            };
            eng.b_spec_tiles_hit = spec_tile_bufs[0];
            eng.b_spec_pairs_hit = spec_tile_bufs[1];
            eng.b_spec_tiles_miss = spec_tile_bufs[2];
            eng.b_spec_pairs_miss = spec_tile_bufs[3];
            eng.b_ts_xr = ts_bufs[0];
            eng.b_ts_moe_ys = ts_bufs[1];
            eng.ts_signs_in = t.signs_in;
            eng.ts_signs_mid = t.signs_mid;
            if (std.c.getenv("TF_VK_TS_CHECK") orelse std.c.getenv("TS_CHECK")) |v| eng.ts_check_left = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 3;
            eng.spec_max = 0; // staged speculative loads copy NVFP4 records; not used with ternary slots
        }
        eng.mtp_vocab_cfg = blk: {
            if (std.c.getenv("TF_VK_MTP_VOCAB")) |v| {
                break :blk std.fmt.parseInt(u32, std.mem.span(v), 10) catch 49152;
            }
            break :blk 49152;
        };
        if (std.c.getenv("TF_VK_HERETIC_EDIT")) |hp| {
            const hpath = std.mem.span(hp);
            if (hpath.len > 0) {
                var hpack = try heretic.loadFile(a, hpath);
                errdefer hpack.deinit(a);
                if (hpack.hdr.n_embd != D or hpack.hdr.n_expert != NE) return error.HereticShapeMismatch;
                if (std.c.getenv("TF_VK_HERETIC_EXPERTS_ONLY")) |ev| {
                    const es = std.mem.span(ev);
                    if (es.len > 0 and es[0] != '0') hpack.zeroAttention();
                }
                const hscale: f32 = if (std.c.getenv("TF_VK_HERETIC_SCALE")) |sv|
                    std.fmt.parseFloat(f32, std.mem.span(sv)) catch 1.0
                else
                    1.0;
                const b_hu = try VkBuf.alloc(vk, hpack.basis_u.len * 4);
                @memcpy(b_hu.asF32()[0..hpack.basis_u.len], hpack.basis_u);
                const b_hra = try VkBuf.alloc(vk, hpack.routed_alpha.len * 4);
                @memcpy(b_hra.asF32()[0..hpack.routed_alpha.len], hpack.routed_alpha);

                var hs: HereticState = .{
                    .pack = hpack,
                    .scale = hscale,
                    .s_attn_proj = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HERETIC_ATTN_PROJ, &[_]i32{ b_branch.id, b_hu.id }, 2),
                    .s_moe_combine = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HERETIC_MOE_COMBINE, &[_]i32{ b_moe_ys.id, b_wts.id, b_picks.id, b_hu.id, b_hra.id, b_mlp_out.id }, 6),
                };
                if (eng.ck) |k| {
                    if (k.hmx_on or k.gpu_batch_on or k.gpu_body_mb) {
                        hs.s_hmx_attn_proj = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HERETIC_ATTN_PROJ, &[_]i32{ k.b_hmx_branch.id, b_hu.id }, 2);
                    }
                    if (k.s_combine_mb >= 0) {
                        hs.s_moe_combine_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HERETIC_MOE_COMBINE, &[_]i32{ k.b_moe_ys_mb.id, k.b_wts_mb.id, k.b_picks_mb.id, b_hu.id, b_hra.id, k.b_sh_out_mb.id }, 6);
                    }
                }
                if (hpack.hdr.hasAttnColScale() and hpack.attn_col_scales.len > 0) {
                    const b_hac = try VkBuf.alloc(vk, hpack.attn_col_scales.len * 2);
                    @memcpy(b_hac.asU16()[0..hpack.attn_col_scales.len], hpack.attn_col_scales);
                    hs.s_gdn_col = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HERETIC_COL_SCALE, &[_]i32{ b_gdn_out.id, b_hac.id, b_picks.id }, 3);
                    hs.s_qsa_col = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HERETIC_COL_SCALE, &[_]i32{ b_qsa_out.id, b_hac.id, b_picks.id }, 3);
                }
                if (hpack.hdr.hasMoeColScale() and hpack.moe_col_scales.len > 0) {
                    const b_hmc = try VkBuf.alloc(vk, hpack.moe_col_scales.len * 2);
                    @memcpy(b_hmc.asU16()[0..hpack.moe_col_scales.len], hpack.moe_col_scales);
                    if (b_ts_h_id >= 0) {
                        hs.s_moe_ts_col = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HERETIC_COL_SCALE, &[_]i32{ b_ts_h_id, b_hmc.id, b_picks.id }, 3);
                    }
                    hs.s_moe_act_col = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HERETIC_COL_SCALE, &[_]i32{ b_moe_act.id, b_hmc.id, b_picks.id }, 3);
                    if (eng.ck) |*k| k.moe_mb_on = false;
                }
                std.debug.print("VK_HERETIC_READY layers={d}..{d} rank={d} scale={d:.3} experts_only={d} attn_col={d} moe_col={d}\n", .{
                    hpack.hdr.start_layer,
                    hpack.hdr.end_layer,
                    hpack.hdr.rank,
                    hscale,
                    @intFromBool(hpack.isExpertsOnly()),
                    @intFromBool(hpack.hdr.hasAttnColScale()),
                    @intFromBool(hpack.hdr.hasMoeColScale()),
                });
                eng.heretic_state = hs;
            }
        }
        if (std.c.getenv("TF_VK_LORA")) |lp| {
            const lpath = std.mem.span(lp);
            if (lpath.len > 0) {
                const lora_bf16: bool = blk_lb: {
                    if (std.c.getenv("TF_VK_LORA_BF16")) |eb| {
                        const s = std.mem.span(eb);
                        break :blk_lb s.len > 0 and s[0] != '0';
                    }
                    break :blk_lb false;
                };
                const spec_bf16: u32 = if (lora_bf16) 1 else 0;
                var is_lin_arr: [40]bool = @splat(false);
                for (0..mc.layers) |Li| is_lin_arr[Li] = (mc.kinds[Li] == .linear_attention);
                const lspec: lora.ModelSpec = .{
                    .n_layers = @intCast(mc.layers),
                    .d_model = D,
                    .d_ff = MI,
                    .attn_out_dim = NQ * HD,
                    .value_width = VW,
                    .key_heads = @intCast(mc.key_heads),
                    .value_heads = VH,
                    .is_linear = is_lin_arr[0..mc.layers],
                };
                var adapter = try lora.loadFile(a, lpath, lspec, .hf_grouped);
                errdefer adapter.deinit(a);

                const p_sh_gua_lora: u32 = if (q4_mode) c.VK_PIPE_SHARED_GUA_Q4_LORA else c.VK_PIPE_SHARED_GUA_LORA;
                if (c.tf_vk_l0_compile_pipe_spec_u32(vk, c.VK_PIPE_LORA_A, spec_bf16) != 0 or
                    c.tf_vk_l0_compile_pipe_spec_u32(vk, c.VK_PIPE_LORA_B_ADD, spec_bf16) != 0 or
                    c.tf_vk_l0_compile_pipe_spec_u32(vk, c.VK_PIPE_LORA_A_PAIR, spec_bf16) != 0 or
                    c.tf_vk_l0_compile_pipe_spec_u32(vk, p_sh_gua_lora, spec_bf16) != 0)
                {
                    return error.VkPipeCompileFailed;
                }
                if (body_on) {
                    if (c.tf_vk_l0_compile_pipe_spec_u32(vk, c.VK_PIPE_SHARED_GUA_P953_LORA, spec_bf16) != 0) {
                        return error.VkPipeCompileFailed;
                    }
                    if (want_mtp) {
                        const p_sd_m2_l: u32 = if (p953_sh_v2) c.VK_PIPE_P953_GEMV_M2_LORA_V2 else c.VK_PIPE_P953_GEMV_M2_LORA;
                        const p_sg_m2_l: u32 = if (p953_sh_v2) c.VK_PIPE_SHARED_GUA_P953_M2_LORA_V2 else c.VK_PIPE_SHARED_GUA_P953_M2_LORA;
                        if (c.tf_vk_l0_compile_pipe_spec_u32(vk, c.VK_PIPE_HC_WB_NORM_ROT_LORA, spec_bf16) != 0 or
                            c.tf_vk_l0_compile_pipe_spec_u32(vk, p_sd_m2_l, spec_bf16) != 0 or
                            c.tf_vk_l0_compile_pipe_spec_u32(vk, p_sg_m2_l, spec_bf16) != 0)
                        {
                            return error.VkPipeCompileFailed;
                        }
                        if (p953_fuse_v2) {
                            if (c.tf_vk_l0_compile_pipe_spec_u32(vk, c.VK_PIPE_P953_GEMV_ROT512_M2_LORA, spec_bf16) != 0) {
                                return error.VkPipeCompileFailed;
                            }
                        }
                    }
                }
                if (want_mtp) {
                    if (c.tf_vk_l0_compile_pipe_spec_u32(vk, c.VK_PIPE_HC_WB_NORM_M2_LORA, spec_bf16) != 0 or
                        c.tf_vk_l0_compile_pipe_spec_u32(vk, c.VK_PIPE_GDN_RECUR_M2_LORA, spec_bf16) != 0)
                    {
                        return error.VkPipeCompileFailed;
                    }
                    if (q4_mode) {
                        if (c.tf_vk_l0_compile_pipe_spec_u32(vk, c.VK_PIPE_SHARED_GUA_Q4_M2_LORA, spec_bf16) != 0 or
                            c.tf_vk_l0_compile_pipe_spec_u32(vk, c.VK_PIPE_Q4_GEMV_M2_LORA, spec_bf16) != 0)
                        {
                            return error.VkPipeCompileFailed;
                        }
                    }
                }
                _ = c.tf_vk_l0_flush_pipe_cache(vk);

                if (eng.ts_check_left == 0) {
                    if (std.c.getenv("TF_VK_TS_CHECK") orelse std.c.getenv("TS_CHECK")) |v| eng.ts_check_left = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 3;
                }

                const w_bytes = adapter.residentBytesFor(lora_bf16);
                const b_lw = try VkBuf.alloc(vk, w_bytes);
                if (lora_bf16) {
                    adapter.copyWeightsAsBf16(b_lw.asU16()[0..adapter.total_floats]);
                } else {
                    @memcpy(b_lw.asF32()[0..adapter.total_floats], adapter.weights);
                }
                // Release duplicate host F32 weights immediately unless BF16 TS_CHECK needs exact F32 ref.
                if (!(lora_bf16 and eng.ts_check_left > 0)) {
                    adapter.releaseHostWeights(a);
                }

                const max_tok_lora: usize = @max(@as(usize, 4), if (eng.ck) |k| @as(usize, k.max_tok) else 4);
                const h_half_floats: usize = max_tok_lora * @as(usize, adapter.max_rank);
                const h_bytes: usize = 2 * h_half_floats * @sizeOf(f32);
                const b_lh = try VkBuf.alloc(vk, h_bytes);

                var lst: LoraState = .{
                    .adapter = adapter,
                    .bf16 = lora_bf16,
                    .b_w = b_lw,
                    .b_h = b_lh,
                    .h_half_stride = @intCast(h_half_floats),
                    .s_a_mixed = c.tf_vk_l0_make_set(vk, c.VK_PIPE_LORA_A, &[_]i32{ b_mixed.id, b_lw.id, b_lh.id }, 3),
                    .s_a_pair_mixed = c.tf_vk_l0_make_set(vk, c.VK_PIPE_LORA_A_PAIR, &[_]i32{ b_mixed.id, b_lw.id, b_lh.id }, 3),
                    .s_a_gdn_out = c.tf_vk_l0_make_set(vk, c.VK_PIPE_LORA_A, &[_]i32{ b_gdn_out.id, b_lw.id, b_lh.id }, 3),
                    .s_a_qsa_out = c.tf_vk_l0_make_set(vk, c.VK_PIPE_LORA_A, &[_]i32{ b_qsa_out.id, b_lw.id, b_lh.id }, 3),
                    .s_a_sh_act = c.tf_vk_l0_make_set(vk, c.VK_PIPE_LORA_A, &[_]i32{ b_sh_act.id, b_lw.id, b_lh.id }, 3),
                    .s_b_gdn_in = c.tf_vk_l0_make_set(vk, c.VK_PIPE_LORA_B_ADD, &[_]i32{ b_lh.id, b_lw.id, b_gdn_in.id }, 3),
                    .s_b_branch = c.tf_vk_l0_make_set(vk, c.VK_PIPE_LORA_B_ADD, &[_]i32{ b_lh.id, b_lw.id, b_branch.id }, 3),
                    .s_b_mlp_out = c.tf_vk_l0_make_set(vk, c.VK_PIPE_LORA_B_ADD, &[_]i32{ b_lh.id, b_lw.id, b_mlp_out.id }, 3),
                };
                if (eng.ck) |k| {
                    if (k.hmx_on or k.gpu_batch_on) {
                        lst.s_a_hmx_mixed = c.tf_vk_l0_make_set(vk, c.VK_PIPE_LORA_A, &[_]i32{ k.b_hmx_mixed.id, b_lw.id, b_lh.id }, 3);
                        lst.s_a_hmx_attn_out = c.tf_vk_l0_make_set(vk, c.VK_PIPE_LORA_A, &[_]i32{ k.b_hmx_attn_out.id, b_lw.id, b_lh.id }, 3);
                        lst.s_b_hmx_gdn_in = c.tf_vk_l0_make_set(vk, c.VK_PIPE_LORA_B_ADD, &[_]i32{ b_lh.id, b_lw.id, k.b_hmx_gdn_in.id }, 3);
                        lst.s_b_hmx_branch = c.tf_vk_l0_make_set(vk, c.VK_PIPE_LORA_B_ADD, &[_]i32{ b_lh.id, b_lw.id, k.b_hmx_branch.id }, 3);
                    }
                    if (k.hc_mb_on and q4_mode and k.s_combine_mb >= 0) {
                        lst.s_a_mlp_mixed_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_LORA_A, &[_]i32{ k.b_mlp_mixed_mb.id, b_lw.id, b_lh.id }, 3);
                        lst.s_a_pair_mlp_mixed_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_LORA_A_PAIR, &[_]i32{ k.b_mlp_mixed_mb.id, b_lw.id, b_lh.id }, 3);
                        lst.s_a_sh_act_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_LORA_A, &[_]i32{ k.b_sh_act_mb.id, b_lw.id, b_lh.id }, 3);
                        lst.s_b_sh_out_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_LORA_B_ADD, &[_]i32{ b_lh.id, b_lw.id, k.b_sh_out_mb.id }, 3);
                    }
                }
                for (0..mc.layers) |Li| {
                    const lm = lst.adapter.layer(Li);
                    const lyr = &eng.layers[Li];
                    if (lm.hasSharedGateOrUp()) {
                        if (lyr.ts_sh_gua) {
                            lyr.s_sh_gua_lora = c.tf_vk_l0_make_set(vk, c.VK_PIPE_SHARED_GUA_P953_LORA, &[_]i32{
                                b_body_rot_mixed.id, lyr.sg_w_id, lyr.sg_w_id,
                                lyr.su_w_id, lyr.su_w_id, b_sh_act.id,
                                b_lw.id, b_lh.id,
                            }, 8);
                            if (want_mtp) {
                                lyr.s_sh_gua_m2_lora = c.tf_vk_l0_make_set(vk, c.VK_PIPE_SHARED_GUA_P953_M2_LORA, &[_]i32{
                                    b_body_rot_mixed.id, lyr.sg_w_id, lyr.sg_w_id,
                                    lyr.su_w_id, lyr.su_w_id, b_sh_act.id,
                                    b_lw.id, b_lh.id,
                                }, 8);
                            }
                            if (eng.ck) |k| {
                                if (k.hc_mb_on and q4_mode and k.s_combine_mb >= 0) {
                                    lyr.s_sh_gua_lora_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_SHARED_GUA_P953_LORA, &[_]i32{
                                        k.b_body_rot_mb.id, lyr.sg_w_id, lyr.sg_w_id,
                                        lyr.su_w_id, lyr.su_w_id, k.b_sh_act_mb.id,
                                        b_lw.id, b_lh.id,
                                    }, 8);
                                }
                            }
                        } else {
                            lyr.s_sh_gua_lora = c.tf_vk_l0_make_set(vk, p_sh_gua_lora, &[_]i32{
                                b_mixed.id, lyr.sg_w_id, lyr.sg_s_id, lyr.sg_b_id,
                                lyr.su_w_id, lyr.su_s_id, lyr.su_b_id, b_sh_act.id,
                                b_lw.id, b_lh.id,
                            }, 10);
                            if (want_mtp and q4_mode) {
                                lyr.s_sh_gua_m2_lora = c.tf_vk_l0_make_set(vk, c.VK_PIPE_SHARED_GUA_Q4_M2_LORA, &[_]i32{
                                    b_mixed.id, lyr.sg_w_id, lyr.sg_s_id, lyr.sg_b_id,
                                    lyr.su_w_id, lyr.su_s_id, lyr.su_b_id, b_sh_act.id,
                                    b_lw.id, b_lh.id,
                                }, 10);
                            }
                            if (eng.ck) |k| {
                                if (k.hc_mb_on and q4_mode and k.s_combine_mb >= 0) {
                                    lyr.s_sh_gua_lora_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_SHARED_GUA_Q4_LORA, &[_]i32{
                                        k.b_mlp_mixed_mb.id, lyr.sg_w_id, lyr.sg_s_id, lyr.sg_b_id,
                                        lyr.su_w_id, lyr.su_s_id, lyr.su_b_id, k.b_sh_act_mb.id,
                                        b_lw.id, b_lh.id,
                                    }, 10);
                                }
                            }
                        }
                    }
                    if (want_mtp and lm.get(.sh_down) != null) {
                        if (lyr.ts_sh_down and s_body_rot_sh_act >= 0) {
                            lyr.s_sh_down_m2_lora = c.tf_vk_l0_make_set(vk, c.VK_PIPE_P953_GEMV_M2_LORA, &[_]i32{
                                b_body_rot_sh_act.id, lyr.sd_w_id, lyr.sd_w_id,
                                b_mlp_out.id, b_lw.id, b_lh.id,
                            }, 6);
                            if (p953_fuse_v2 and MI == 512 and body_sign_512_id >= 0) {
                                lyr.s_sh_down_rot512_lora = c.tf_vk_l0_make_set(vk, c.VK_PIPE_P953_GEMV_ROT512_M2_LORA, &[_]i32{
                                    b_sh_act.id, lyr.sd_w_id, lyr.sd_w_id,
                                    body_sign_512_id, b_mlp_out.id, b_lw.id, b_lh.id,
                                }, 7);
                            }
                        } else if (!lyr.ts_sh_down and q4_mode) {
                            lyr.s_sh_down_m2_lora = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_GEMV_M2_LORA, &[_]i32{
                                b_sh_act.id, lyr.sd_w_id, lyr.sd_s_id, lyr.sd_b_id,
                                b_mlp_out.id, b_lw.id, b_lh.id,
                            }, 7);
                        }
                    }
                    if (want_mtp and ((lyr.is_linear and lm.get(.lin_out_proj) != null) or (!lyr.is_linear and lm.get(.self_o_proj) != null))) {
                        if (lyr.ts_mlp_down) {
                            lyr.s_mlp_wbnorm_m2_lora = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_WB_NORM_ROT_LORA, &[_]i32{
                                b_h.id, b_branch.id, b_inj.id, mn_ids[Li],
                                b_normed.id, body_sign_2048_id, b_body_rot_normed.id, b_lw.id, b_lh.id,
                            }, 9);
                        } else {
                            lyr.s_mlp_wbnorm_m2_lora = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_WB_NORM_M2_LORA, &[_]i32{
                                b_h.id, b_branch.id, b_inj.id, mn_ids[Li],
                                b_normed.id, b_lw.id, b_lh.id,
                            }, 7);
                        }
                    }
                    if (want_mtp and lyr.is_linear and lm.get(.lin_in_proj_z) != null) {
                        if (lyr.b_state) |bs| {
                            if (lyr.b_undo) |bu| {
                                lyr.s_gdn_recur_m2_lora = c.tf_vk_l0_make_set(vk, c.VK_PIPE_GDN_RECUR_M2_LORA, &[_]i32{
                                    b_gdn_in.id, b_gdn_front.id, bs.id, lyr.alog_id,
                                    lyr.dt_id, lyr.gnorm_id, b_gdn_out.id, bu.id,
                                    b_lw.id, b_lh.id,
                                }, 10);
                            }
                        }
                    }
                }
                if (eng.ts_check_left > 0) {
                    const chk_dim: usize = @max(@as(usize, D), @max(@as(usize, VW), @as(usize, NQ * HD)));
                    const b_cx = try VkBuf.alloc(vk, 2 * chk_dim * 2);
                    const b_cy = try VkBuf.alloc(vk, 2 * @as(usize, PW_STRIDE) * 2);
                    const b_ch = try VkBuf.alloc(vk, 2 * 2 * @as(usize, adapter.max_rank) * @sizeOf(f32));
                    const z_bytes: usize = @as(usize, MI) * @as(usize, D) * (if (q4_mode) @as(usize, 1) else 2) / 2;
                    const b_cz = try VkBuf.alloc(vk, @max(z_bytes, 4096));
                    @memset(b_cz.ptr[0..b_cz.len], 0);
                    lst.b_chk_x = b_cx;
                    lst.b_chk_y = b_cy;
                    lst.b_chk_h = b_ch;
                    lst.s_chk_a = c.tf_vk_l0_make_set(vk, c.VK_PIPE_LORA_A, &[_]i32{ b_cx.id, b_lw.id, b_ch.id }, 3);
                    lst.s_chk_a_pair = c.tf_vk_l0_make_set(vk, c.VK_PIPE_LORA_A_PAIR, &[_]i32{ b_cx.id, b_lw.id, b_ch.id }, 3);
                    lst.s_chk_b = c.tf_vk_l0_make_set(vk, c.VK_PIPE_LORA_B_ADD, &[_]i32{ b_ch.id, b_lw.id, b_cy.id }, 3);
                    lst.s_chk_sh_gua = c.tf_vk_l0_make_set(vk, p_sh_gua_lora, &[_]i32{
                        b_cx.id, b_cz.id, b_cz.id, b_cz.id,
                        b_cz.id, b_cz.id, b_cz.id, b_cy.id,
                        b_lw.id, b_ch.id,
                    }, 10);
                    if (want_mtp and q4_mode) {
                        lst.s_chk_sh_gua_m2 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_SHARED_GUA_Q4_M2_LORA, &[_]i32{
                            b_cx.id, b_cz.id, b_cz.id, b_cz.id,
                            b_cz.id, b_cz.id, b_cz.id, b_cy.id,
                            b_lw.id, b_ch.id,
                        }, 10);
                    }
                }
                const total_res_bytes = w_bytes + h_bytes;
                const total_res_mib = @as(f64, @floatFromInt(total_res_bytes)) / (1024.0 * 1024.0);
                lora_timing.weight_mib = total_res_mib;
                lora_timing.bf16 = lora_bf16;
                std.debug.print(
                    "VK_LORA_READY modules={d} (sh_gate={d} sh_up={d} sh_down={d} o_proj={d} out_proj={d} in_proj_z={d}) layers={d}/{d} max_rank={d} scale={d:.10} storage={s} bytes={d} ({d:.2} MiB) vhead_perm={s}\n",
                    .{
                        lst.adapter.n_modules,
                        lst.adapter.counts[@intFromEnum(lora.ModuleKind.sh_gate)],
                        lst.adapter.counts[@intFromEnum(lora.ModuleKind.sh_up)],
                        lst.adapter.counts[@intFromEnum(lora.ModuleKind.sh_down)],
                        lst.adapter.counts[@intFromEnum(lora.ModuleKind.self_o_proj)],
                        lst.adapter.counts[@intFromEnum(lora.ModuleKind.lin_out_proj)],
                        lst.adapter.counts[@intFromEnum(lora.ModuleKind.lin_in_proj_z)],
                        lst.adapter.layers_touched,
                        mc.layers,
                        lst.adapter.max_rank,
                        lst.adapter.scale,
                        if (lora_bf16) "bf16" else "f32",
                        total_res_bytes,
                        total_res_mib,
                        if (lst.adapter.vhead_permuted) "applied (engine=llama_interleaved)" else "none (engine=hf_grouped)",
                    },
                );
                eng.lora_state = lst;
            }
        }
        if (body_on and want_mtp and eng.lora_state == null and s_body_rot_sh_act >= 0) {
            const p_sd_pre: u32 = if (p953_sh_v2) c.VK_PIPE_P953_GEMV_M2_LORA_V2 else c.VK_PIPE_P953_GEMV_M2_LORA;
            if (c.tf_vk_l0_compile_pipe_spec_u32(vk, p_sd_pre, 0) != 0) return error.VkPipeCompileFailed;
            _ = c.tf_vk_l0_flush_pipe_cache(vk);
        }
        const t_wp0: u64 = if (prof_open) nowNs() else 0;
        try eng.ec.startWorkers(a, dir, &eng.r);
        eng.initHeatAndPin(a, dir);
        const t_wp1: u64 = if (prof_open) nowNs() else 0;
        if (prof_open) {
            std.debug.print(
                "VK_OPEN_PROFILE total_ms={d:.1} vk_open_ms={d:.1} weights_ms={d:.1} mtp_ms={d:.1} ck_qsa_ms={d:.1} ck_coop_body_ms={d:.1} ck_moe_idot_ms={d:.1} pipe_flush_ms={d:.1} workers_pin_ms={d:.1}\n",
                .{
                    @as(f64, @floatFromInt(t_wp1 - t_open0)) / 1e6,
                    @as(f64, @floatFromInt(t_after_vk_open - t_open0)) / 1e6,
                    @as(f64, @floatFromInt(t_after_weights - t_after_vk_open)) / 1e6,
                    @as(f64, @floatFromInt(t_after_mtp - t_after_weights)) / 1e6,
                    @as(f64, @floatFromInt(ck_qsa_ns)) / 1e6,
                    @as(f64, @floatFromInt(ck_coop_body_ns)) / 1e6,
                    @as(f64, @floatFromInt(ck_moe_idot_ns)) / 1e6,
                    @as(f64, @floatFromInt(t_after_flush - t_flush0)) / 1e6,
                    @as(f64, @floatFromInt(t_wp1 - t_wp0)) / 1e6,
                },
            );
        }
        var rss_mb: usize = 0;
        var swap_mb: usize = 0;
        {
            const sfd = std.c.open("/proc/self/status", .{ .ACCMODE = .RDONLY });
            if (sfd >= 0) {
                defer _ = std.c.close(sfd);
                var sbuf: [4096]u8 = undefined;
                var sused: usize = 0;
                while (sused < sbuf.len) {
                    const sn = std.c.read(sfd, sbuf[sused..].ptr, sbuf.len - sused);
                    if (sn <= 0) break;
                    sused += @intCast(sn);
                }
                var sit = std.mem.splitScalar(u8, sbuf[0..sused], '\n');
                while (sit.next()) |line| {
                    if (std.mem.startsWith(u8, line, "VmRSS:")) {
                        var ti = std.mem.tokenizeAny(u8, line["VmRSS:".len..], " \t");
                        if (ti.next()) |kb| rss_mb = (std.fmt.parseInt(usize, kb, 10) catch 0) / 1024;
                    } else if (std.mem.startsWith(u8, line, "VmSwap:")) {
                        var ti = std.mem.tokenizeAny(u8, line["VmSwap:".len..], " \t");
                        if (ti.next()) |kb| swap_mb = (std.fmt.parseInt(usize, kb, 10) catch 0) / 1024;
                    }
                }
            }
        }
        if (want_body_check and body_pack_ptr != null and body_check_recs.items.len > 0) {
            const bp = body_pack_ptr.?;
            const cat_names = [11][]const u8{
                "ple", "hc_down", "hc_up", "gdn_in", "gdn_out", "attn_qkv", "attn_o", "sh_gua", "sh_down", "lm_head_p953", "lm_head_p2731",
            };
            var m1_stats: BodyCheckStats = .{};
            const s_rot_2048 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_BF16, &[_]i32{ b_normed.id, body_sign_2048_id, b_body_rot_normed.id }, 3);
            var x_f32: [8192]f32 = undefined;
            var x_rot: [8192]f32 = undefined;
            var nrm_f32: [8192]f32 = undefined;
            const x_bf = b_normed.asU16();
            const nrm_bf = b_h.asU16();
            const y_bf = b_logits.asU16();
            for (body_check_recs.items, 0..) |rec, ri| {
                const cols: usize = rec.cols;
                const rows: usize = rec.rows;
                for (0..cols) |i| {
                    const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((i * 37 + ri * 13 + rec.cat * 7) % 23)) - 11)) * 0.05;
                    const u = roundBf16(v);
                    x_bf[i] = u;
                    x_f32[i] = bf(u);
                }
                if (rec.cat == 2) {
                    for (0..W) |i| {
                        const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((i * 19 + ri * 5) % 19)) - 9)) * 0.04;
                        const u = roundBf16(v);
                        nrm_bf[i] = u;
                        nrm_f32[i] = bf(u);
                    }
                }
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                if (rec.cat == 2) {
                    const s_chk = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX_P953, &[_]i32{ b_normed.id, rec.w_buf.id, rec.w_buf.id, b_h.id, body_sign_256_id, b_logits.id }, 6);
                    const pc_u: PcUpMix = .{ .hidden = D, .streams = S, .k = rec.cols };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_P953, s_chk, &pc_u, @sizeOf(PcUpMix), (D + 1) / 2, 1, 1);
                } else if (rec.cat == 7) {
                    const pr: PcTsRot = .{ .len = rec.cols, .n = 2048, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 2048.0)) };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_BF16, s_rot_2048, &pr, @sizeOf(PcTsRot), rec.cols / 2048, 1, 1);
                    const s_chk = c.tf_vk_l0_make_set(vk, c.VK_PIPE_SHARED_GUA_P953, &[_]i32{ b_body_rot_normed.id, rec.w_buf.id, rec.w_buf.id, rec.mate_w_buf.id, rec.mate_w_buf.id, b_logits.id }, 6);
                    const pc_g: PcShGua = .{ .n = rec.rows, .k = rec.cols };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_SHARED_GUA_P953, s_chk, &pc_g, @sizeOf(PcShGua), (rec.rows + 3) / 4, 1, 1);
                } else if (rec.cat == 8) {
                    const s_chk = c.tf_vk_l0_make_set(vk, c.VK_PIPE_P953_GEMV_ROT512, &[_]i32{ b_normed.id, rec.w_buf.id, rec.w_buf.id, body_sign_512_id, b_logits.id }, 5);
                    const pc_q: PcQ8 = .{ .n = rec.rows, .k = rec.cols, .out_off = 0, .act = rec.act_mode, .streams = S };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_P953_GEMV_ROT512, s_chk, &pc_q, @sizeOf(PcQ8), (rec.rows + 3) / 4, 1, 1);
                } else {
                    const pr: PcTsRot = .{ .len = rec.cols, .n = 2048, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 2048.0)) };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_BF16, s_rot_2048, &pr, @sizeOf(PcTsRot), rec.cols / 2048, 1, 1);
                    const p_m1: u32 = if (rec.cat == 1) c.VK_PIPE_P953_GEMV_SN else c.VK_PIPE_P953_GEMV;
                    const gx_m1: u32 = if (rec.cat == 1) rec.rows else (rec.rows + 3) / 4;
                    const s_chk = c.tf_vk_l0_make_set(vk, p_m1, &[_]i32{ b_body_rot_normed.id, rec.w_buf.id, rec.w_buf.id, b_logits.id }, 4);
                    const pc_q: PcQ8 = .{ .n = rec.rows, .k = rec.cols, .out_off = 0, .act = rec.act_mode, .streams = S };
                    c.tf_vk_l0_dispatch(vk, p_m1, s_chk, &pc_q, @sizeOf(PcQ8), gx_m1, 1, 1);
                    if (rec.cat == 9 and rec.spec_count > 0) {
                        const s_sp = c.tf_vk_l0_make_set(vk, c.VK_PIPE_P2731_ROWS, &[_]i32{ b_body_rot_normed.id, rec.spec_w_buf.?.id, rec.spec_ids_buf.?.id, b_logits.id }, 4);
                        const pc_sp: PcP2731 = .{ .n_spec = rec.spec_count, .k = rec.cols, .y_stride = rec.rows, .n_tok = 1, .max_row = rec.rows };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_P2731_ROWS, s_sp, &pc_sp, @sizeOf(PcP2731), (rec.spec_count + 1) / 2, 1, 1);
                    }
                }
                if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;

                ts_body.fwhtRotateCpu(x_f32[0..cols], bp.sign_data[rec.rot_sign_idx], x_rot[0..cols]);
                const row_b: usize = ts_body.Gear.p953.rowBytes(rec.cols);
                const out_n: usize = if (rec.cat == 2) D else rows;
                const check_n: usize = @min(out_n, 32);
                m1_stats.cnt[rec.cat] += 1;
                for (0..check_n) |ci| {
                    const r_idx: usize = if (ci < 16) ci else out_n - (check_n - ci);
                    if (rec.cat == 9 and rec.spec_count > 0 and r_idx >= out_n - rec.spec_count) continue;
                    const ref_f32 = tsBodyCheckRef(rec.cat, rec.act_mode, rec.w_buf.ptr, rec.mate_w_buf.ptr, row_b, x_rot[0..cols], nrm_f32[0..W], r_idx, S, D);
                    m1_stats.record(rec.cat, ri, r_idx, y_bf[r_idx], ref_f32);
                }
                if (rec.cat == 9 and rec.spec_count > 0) {
                    const row_b4: usize = ts_body.Gear.p2731.rowBytes(rec.cols);
                    const spec_ids = rec.spec_ids_buf.?.asU32()[0..rec.spec_count];
                    m1_stats.cnt[10] += 1;
                    for (spec_ids, 0..) |rid, si| {
                        const ref_f32 = ts_body.dotRowCpu(.p2731, rec.spec_w_buf.?.ptr[si * row_b4 ..][0..row_b4], x_rot[0..cols]);
                        m1_stats.record(10, ri, rid, y_bf[rid], ref_f32);
                    }
                }
            }
            @memset(b_h.asU16(), 0);
            m1_stats.printAll("VK_TS_BODY_CHECK", true, cat_names);

            // Batched read (_mb, n_tok=5) + coop-body (p953_decode_s8 + p953_quant_f32_i8 [+ live q4_coop_s8_gemm])
            // bit-check against ts_body CPU reference when TS_CHECK is enabled.
            {
                const MB_T: usize = 5;
                const b_mb_x = try VkBuf.alloc(vk, MB_T * W * 2);
                const b_mb_rot = try VkBuf.alloc(vk, MB_T * W * 4);
                const b_mb_nrm = try VkBuf.alloc(vk, MB_T * W * 2);
                const b_mb_y = try VkBuf.alloc(vk, MB_T * 16384 * 2);
                const s_rot_mb = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_BF16, &[_]i32{ b_mb_x.id, body_sign_2048_id, b_mb_rot.id }, 3);
                const s_rot_mb_512 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_BF16, &[_]i32{ b_mb_x.id, body_sign_512_id, b_mb_rot.id }, 3);
                const s_rot_mb_256 = c.tf_vk_l0_make_set(vk, c.VK_PIPE_TS_ROT_BF16, &[_]i32{ b_mb_x.id, body_sign_256_id, b_mb_rot.id }, 3);
                const mb_x_bf = b_mb_x.asU16();
                const mb_nrm_bf = b_mb_nrm.asU16();
                const mb_y_bf = b_mb_y.asU16();
                var mb_stats: BodyCheckStats = .{};
                var mb_x_f32: [MB_T][8192]f32 = undefined;
                var mb_x_rot: [MB_T][8192]f32 = undefined;
                var mb_nrm_f32: [MB_T][8192]f32 = undefined;
                var coop_checked = false;

                for (body_check_recs.items, 0..) |rec, ri| {
                    if (mb_stats.cnt[rec.cat] != 0) continue;
                    // Skip lm_head in 5-tok scratch buffer (248k rows checked with n_tok=2 in b_logits below).
                    const is_lm = (rec.cat == 9);
                    const nt: usize = if (is_lm) (if (want_mtp) 2 else 1) else MB_T;
                    const out_n: usize = if (rec.cat == 2) D else rec.rows;
                    if (!is_lm and out_n > 16384) continue;
                    mb_stats.cnt[rec.cat] = 1;

                    const cols: usize = rec.cols;
                    for (0..nt) |t| {
                        for (0..cols) |i| {
                            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((i * 41 + t * 53 + ri * 17 + rec.cat * 7) % 23)) - 11)) * 0.05;
                            const u = roundBf16(v);
                            mb_x_bf[t * cols + i] = u;
                            mb_x_f32[t][i] = bf(u);
                        }
                        if (rec.cat == 2) {
                            for (0..W) |i| {
                                const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((i * 29 + t * 31 + ri * 5) % 19)) - 9)) * 0.04;
                                const u = roundBf16(v);
                                mb_nrm_bf[t * W + i] = u;
                                mb_nrm_f32[t][i] = bf(u);
                            }
                        }
                    }

                    const y_dst_id: i32 = if (is_lm) b_logits.id else b_mb_y.id;
                    const y_dst_bf: []u16 = if (is_lm) y_bf else mb_y_bf;
                    if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                    if (rec.cat == 2) {
                        const pr: PcTsRot = .{ .len = rec.cols, .n = 256, .inv_sqrt_n = 1.0 / 16.0 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_BF16, s_rot_mb_256, &pr, @sizeOf(PcTsRot), rec.cols / 256, @intCast(nt), 1);
                        const s_chk = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX_P953_MB, &[_]i32{ b_mb_rot.id, rec.w_buf.id, rec.w_buf.id, b_mb_nrm.id, y_dst_id }, 5);
                        const pc_u: PcUpMixMb = .{ .hidden = D, .streams = S, .k = rec.cols, .n_tok = @intCast(nt) };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_P953_MB, s_chk, &pc_u, @sizeOf(PcUpMixMb), (D + 7) / 8, (@as(u32, @intCast(nt)) + 3) / 4, 1);
                    } else if (rec.cat == 7) {
                        const pr: PcTsRot = .{ .len = rec.cols, .n = 2048, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 2048.0)) };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_BF16, s_rot_mb, &pr, @sizeOf(PcTsRot), rec.cols / 2048, @intCast(nt), 1);
                        const s_chk = c.tf_vk_l0_make_set(vk, c.VK_PIPE_SHARED_GUA_P953_MB, &[_]i32{ b_mb_rot.id, rec.w_buf.id, rec.w_buf.id, rec.mate_w_buf.id, rec.mate_w_buf.id, y_dst_id }, 6);
                        const pc_g: PcShGuaMb = .{ .n = rec.rows, .k = rec.cols, .n_tok = @intCast(nt) };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_SHARED_GUA_P953_MB, s_chk, &pc_g, @sizeOf(PcShGuaMb), (rec.rows + 1) / 2, (@as(u32, @intCast(nt)) + 3) / 4, 1);
                    } else if (rec.cat == 8) {
                        const pr: PcTsRot = .{ .len = rec.cols, .n = 512, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 512.0)) };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_BF16, s_rot_mb_512, &pr, @sizeOf(PcTsRot), rec.cols / 512, @intCast(nt), 1);
                        const s_chk = c.tf_vk_l0_make_set(vk, c.VK_PIPE_P953_GEMV_MB, &[_]i32{ b_mb_rot.id, rec.w_buf.id, rec.w_buf.id, y_dst_id }, 4);
                        const pc_q: PcQ4SnMb = .{ .n = rec.rows, .k = rec.cols, .out_off = 0, .act = rec.act_mode, .streams = S, .y_stride = rec.rows, .n_tok = @intCast(nt) };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_P953_GEMV_MB, s_chk, &pc_q, @sizeOf(PcQ4SnMb), (rec.rows + 3) / 4, (@as(u32, @intCast(nt)) + 3) / 4, 1);
                    } else {
                        const pr: PcTsRot = .{ .len = rec.cols, .n = 2048, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 2048.0)) };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_BF16, s_rot_mb, &pr, @sizeOf(PcTsRot), rec.cols / 2048, @intCast(nt), 1);
                        const s_chk = c.tf_vk_l0_make_set(vk, c.VK_PIPE_P953_GEMV_MB, &[_]i32{ b_mb_rot.id, rec.w_buf.id, rec.w_buf.id, y_dst_id }, 4);
                        const pc_q: PcQ4SnMb = .{ .n = rec.rows, .k = rec.cols, .out_off = 0, .act = rec.act_mode, .streams = S, .y_stride = rec.rows, .n_tok = @intCast(nt) };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_P953_GEMV_MB, s_chk, &pc_q, @sizeOf(PcQ4SnMb), (rec.rows + 3) / 4, (@as(u32, @intCast(nt)) + 3) / 4, 1);
                        if (is_lm and rec.spec_count > 0) {
                            const s_sp = c.tf_vk_l0_make_set(vk, c.VK_PIPE_P2731_ROWS, &[_]i32{ b_mb_rot.id, rec.spec_w_buf.?.id, rec.spec_ids_buf.?.id, y_dst_id }, 4);
                            const pc_sp: PcP2731 = .{ .n_spec = rec.spec_count, .k = rec.cols, .y_stride = rec.rows, .n_tok = @intCast(nt), .max_row = rec.rows };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_P2731_ROWS, s_sp, &pc_sp, @sizeOf(PcP2731), (rec.spec_count + 1) / 2, 1, 1);
                        }
                    }
                    if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;

                    const row_b: usize = ts_body.Gear.p953.rowBytes(rec.cols);
                    const check_n: usize = @min(out_n, 16);
                    for (0..nt) |t| {
                        ts_body.fwhtRotateCpu(mb_x_f32[t][0..cols], bp.sign_data[rec.rot_sign_idx], mb_x_rot[t][0..cols]);
                        for (0..check_n) |ci| {
                            const r_idx: usize = if (ci < 8) ci else out_n - (check_n - ci);
                            if (is_lm and rec.spec_count > 0 and r_idx >= out_n - rec.spec_count) continue;
                            const ref_f32 = tsBodyCheckRef(rec.cat, rec.act_mode, rec.w_buf.ptr, rec.mate_w_buf.ptr, row_b, mb_x_rot[t][0..cols], mb_nrm_f32[t][0..W], r_idx, S, D);
                            mb_stats.record(rec.cat, ri, r_idx, y_dst_bf[t * out_n + r_idx], ref_f32);
                        }
                        if (is_lm and rec.spec_count > 0) {
                            mb_stats.cnt[10] = 1;
                            const row_b4: usize = ts_body.Gear.p2731.rowBytes(rec.cols);
                            const spec_ids = rec.spec_ids_buf.?.asU32()[0..rec.spec_count];
                            for (spec_ids, 0..) |rid, si| {
                                const ref_f32 = ts_body.dotRowCpu(.p2731, rec.spec_w_buf.?.ptr[si * row_b4 ..][0..row_b4], mb_x_rot[t][0..cols]);
                                mb_stats.record(10, ri, rid, y_dst_bf[t * out_n + rid], ref_f32);
                            }
                        }
                    }

                    // Coop-body bit-check on first suitable projection matrix (cat 3/4/5/6, N%32==0, K%256==0).
                    // Reuses ChunkPrefill's coop scratch buffers when coop_body_on to avoid extra VRAM allocation.
                    const live_coop_avail = (ck != null and ck.?.coop_body_on);
                    if (!coop_checked and (rec.cat == 4 or rec.cat == 6 or (live_coop_avail and (rec.cat == 3 or rec.cat == 5))) and (rec.rows % 32 == 0) and (rec.cols % 256 == 0) and rec.rows <= 16384) {
                        coop_checked = true;
                        if (c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_P953_DECODE_S8) == 0 and
                            c.tf_vk_l0_compile_pipe(vk, c.VK_PIPE_P953_QUANT_F32_I8) == 0)
                        {
                            const cn: usize = rec.rows;
                            const ck_cols: usize = rec.cols;
                            const ng64: usize = ck_cols / 64;
                            const nt_pad: usize = 64;
                            const b_cwkn = if (live_coop_avail) ck.?.b_coop_wkn else try VkBuf.alloc(vk, ck_cols * cn);
                            const b_cwsc = if (live_coop_avail) ck.?.b_coop_wsc else try VkBuf.alloc(vk, ng64 * cn * 4);
                            const b_cwbi = if (live_coop_avail) ck.?.b_coop_wbi8 else try VkBuf.alloc(vk, ng64 * cn * 4);
                            const b_cxq = if (live_coop_avail) ck.?.b_coop_xq else try VkBuf.alloc(vk, nt_pad * ck_cols);
                            const b_cxsc = if (live_coop_avail) ck.?.b_coop_xsc else try VkBuf.alloc(vk, nt_pad * ng64 * 4);
                            const b_cxsum = if (live_coop_avail) ck.?.b_coop_xsum else try VkBuf.alloc(vk, nt_pad * ng64 * 4);
                            const s_dec = c.tf_vk_l0_make_set(vk, c.VK_PIPE_P953_DECODE_S8, &[_]i32{ rec.w_buf.id, rec.w_buf.id, b_cwkn.id, b_cwsc.id, b_cwbi.id }, 5);
                            const s_qnt = c.tf_vk_l0_make_set(vk, c.VK_PIPE_P953_QUANT_F32_I8, &[_]i32{ b_mb_rot.id, b_cxq.id, b_cxsc.id, b_cxsum.id }, 4);
                            const pc_d: PcQ4DecS8 = .{ .n = rec.rows, .k = rec.cols };
                            const pc_q: PcQ4QuantI8 = .{ .k = rec.cols, .n_tok = @intCast(nt), .n_tok_pad = @intCast(nt_pad) };
                            const live_coop = live_coop_avail;
                            if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_P953_DECODE_S8, s_dec, &pc_d, @sizeOf(PcQ4DecS8), (rec.rows + 127) / 128, rec.cols / 32, 1);
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_P953_QUANT_F32_I8, s_qnt, &pc_q, @sizeOf(PcQ4QuantI8), rec.cols / 64, @intCast(nt_pad), 1);
                            if (live_coop) {
                                c.tf_vk_l0_barrier(vk);
                                const s_gm = c.tf_vk_l0_make_set(vk, c.VK_PIPE_Q4_COOP_S8_GEMM, &[_]i32{ b_cxq.id, b_cxsc.id, b_cxsum.id, b_cwkn.id, b_cwsc.id, b_cwbi.id, b_mb_y.id }, 7);
                                const pc_g: PcQ4CoopS8Gemm = .{ .n = rec.rows, .k = rec.cols, .out_off = 0, .y_stride = rec.rows, .n_tok = @intCast(nt), .pass_tok_off = 0, .pass_n_tok = @intCast(nt) };
                                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_Q4_COOP_S8_GEMM, s_gm, &pc_g, @sizeOf(PcQ4CoopS8Gemm), (@as(u32, @intCast(nt)) + 63) / 64, (rec.rows + 31) / 32, 1);
                            }
                            if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;

                            const wkn_i8: [*]const i8 = @ptrCast(b_cwkn.ptr);
                            const wsc_f = b_cwsc.asF32();
                            const wbi_f = b_cwbi.asF32();
                            const xq_i8: [*]const i8 = @ptrCast(b_cxq.ptr);
                            const xsc_f = b_cxsc.asF32();
                            const xsum_f = b_cxsum.asF32();
                            var bad_dec: usize = 0;
                            var row_dec_f: [8192]f32 = undefined;
                            for (0..check_n) |ci| {
                                const r_idx: usize = if (ci < 8) ci else cn - (check_n - ci);
                                ts_body.decodeP953Row5b(rec.w_buf.ptr[r_idx * row_b ..][0..row_b], ck_cols, row_dec_f[0..ck_cols]);
                                for (0..ck_cols) |k_i| {
                                    const g64 = k_i >> 6;
                                    const gpu_w = @as(f32, @floatFromInt(wkn_i8[k_i * cn + r_idx])) * wsc_f[g64 * cn + r_idx];
                                    if (@abs(gpu_w - row_dec_f[k_i]) > 1e-6 or wbi_f[g64 * cn + r_idx] != 0.0) bad_dec += 1;
                                }
                            }
                            var err_sq: f64 = 0.0;
                            var ref_sq: f64 = 0.0;
                            for (0..nt) |t| {
                                for (0..check_n) |ci| {
                                    const r_idx: usize = if (ci < 8) ci else cn - (check_n - ci);
                                    const ref_v: f64 = ts_body.dotRowCpu(.p953, rec.w_buf.ptr[r_idx * row_b ..][0..row_b], mb_x_rot[t][0..ck_cols]);
                                    var got_v: f64 = 0.0;
                                    if (live_coop) {
                                        got_v = bf(mb_y_bf[t * cn + r_idx]);
                                    } else {
                                        var acc: f32 = 0.0;
                                        for (0..ng64) |g64| {
                                            var idot: i32 = 0;
                                            for (0..64) |jj| {
                                                const k_i = g64 * 64 + jj;
                                                idot += @as(i32, xq_i8[t * ck_cols + k_i]) * @as(i32, wkn_i8[k_i * cn + r_idx]);
                                            }
                                            acc += @as(f32, @floatFromInt(idot)) * (wsc_f[g64 * cn + r_idx] * xsc_f[t * ng64 + g64]) + wbi_f[g64 * cn + r_idx] * xsum_f[t * ng64 + g64];
                                        }
                                        got_v = acc;
                                    }
                                    const d = got_v - ref_v;
                                    err_sq += d * d;
                                    ref_sq += ref_v * ref_v;
                                }
                            }
                            const rel_l2 = @sqrt(err_sq / @max(ref_sq, 1e-12));
                            std.debug.print("VK_TS_BODY_COOP_CHECK category={s} shape={d}x{d} live_coop={d} bad_dec={d} rel_l2={e:.3} {s}\n", .{
                                cat_names[rec.cat],
                                cn,
                                ck_cols,
                                @intFromBool(live_coop),
                                bad_dec,
                                rel_l2,
                                if (bad_dec == 0 and rel_l2 < 1.5e-2) "OK" else "FAIL",
                            });
                        }
                    }
                }
                mb_stats.printAll("VK_TS_BODY_MB_CHECK", false, cat_names);

                // Live M=2 decode kernel bit-check (hc_up_mix_p953_m2, p953_gemv_sn_m2, p953_gemv_m2,
                // shared_gua_p953_m2, p953_gemv_m2_lora no-LoRA sh_down, p2731_rows) reusing scratch bufs.
                if (want_mtp) {
                    var m2_stats: BodyCheckStats = .{};
                    for (body_check_recs.items, 0..) |rec, ri| {
                        if (m2_stats.cnt[rec.cat] != 0) continue;
                        const is_lm = (rec.cat == 9);
                        const out_n: usize = if (rec.cat == 2) D else rec.rows;
                        if (!is_lm and out_n > 16384) continue;
                        m2_stats.cnt[rec.cat] = 1;

                        const cols: usize = rec.cols;
                        for (0..2) |t| {
                            for (0..cols) |i| {
                                const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((i * 43 + t * 59 + ri * 19 + rec.cat * 11) % 23)) - 11)) * 0.05;
                                const u = roundBf16(v);
                                mb_x_bf[t * cols + i] = u;
                                mb_x_f32[t][i] = bf(u);
                            }
                            if (rec.cat == 2) {
                                for (0..W) |i| {
                                    const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((i * 31 + t * 37 + ri * 7) % 19)) - 9)) * 0.04;
                                    const u = roundBf16(v);
                                    mb_nrm_bf[t * W + i] = u;
                                    mb_nrm_f32[t][i] = bf(u);
                                }
                            }
                        }

                        const y_dst_id: i32 = if (is_lm) b_logits.id else b_mb_y.id;
                        const y_dst_bf: []u16 = if (is_lm) y_bf else mb_y_bf;
                        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                        const p_rot2048_chk: u32 = if (p953_rot2048_v2) c.VK_PIPE_TS_ROT_BF16_2048 else c.VK_PIPE_TS_ROT_BF16;
                        if (rec.cat == 2) {
                            const pc_u: PcUpMix = .{ .hidden = D, .streams = S, .k = rec.cols };
                            if (p953_fuse_hc_up) {
                                const s_chk = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX_P953_M2_V2, &[_]i32{ b_mb_x.id, rec.w_buf.id, rec.w_buf.id, b_mb_nrm.id, body_sign_256_id, y_dst_id }, 6);
                                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_P953_M2_V2, s_chk, &pc_u, @sizeOf(PcUpMix), (D + 7) / 8, 1, 1);
                            } else {
                                const pr: PcTsRot = .{ .len = rec.cols, .n = 256, .inv_sqrt_n = 1.0 / 16.0 };
                                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_BF16, s_rot_mb_256, &pr, @sizeOf(PcTsRot), rec.cols / 256, 2, 1);
                                const s_chk = c.tf_vk_l0_make_set(vk, c.VK_PIPE_HC_UP_MIX_P953_M2, &[_]i32{ b_mb_rot.id, rec.w_buf.id, rec.w_buf.id, b_mb_nrm.id, y_dst_id }, 5);
                                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_P953_M2, s_chk, &pc_u, @sizeOf(PcUpMix), (D + 7) / 8, 1, 1);
                            }
                        } else if (rec.cat == 7) {
                            const pr: PcTsRot = .{ .len = rec.cols, .n = 2048, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 2048.0)) };
                            c.tf_vk_l0_dispatch(vk, p_rot2048_chk, s_rot_mb, &pr, @sizeOf(PcTsRot), rec.cols / 2048, 2, 1);
                            const p_sg_chk: u32 = if (p953_sh_v2) c.VK_PIPE_SHARED_GUA_P953_M2_V2 else c.VK_PIPE_SHARED_GUA_P953_M2;
                            const s_chk = c.tf_vk_l0_make_set(vk, p_sg_chk, &[_]i32{ b_mb_rot.id, rec.w_buf.id, rec.w_buf.id, rec.mate_w_buf.id, rec.mate_w_buf.id, y_dst_id }, 6);
                            const pc_g: PcShGua = .{ .n = rec.rows, .k = rec.cols };
                            c.tf_vk_l0_dispatch(vk, p_sg_chk, s_chk, &pc_g, @sizeOf(PcShGua), (rec.rows + 3) / 4, 1, 1);
                        } else if (rec.cat == 8) {
                            const pr: PcTsRot = .{ .len = rec.cols, .n = 512, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 512.0)) };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_BF16, s_rot_mb_512, &pr, @sizeOf(PcTsRot), rec.cols / 512, 2, 1);
                            const p_sd_chk: u32 = if (p953_sh_v2) c.VK_PIPE_P953_GEMV_M2_LORA_V2 else c.VK_PIPE_P953_GEMV_M2_LORA;
                            const gx_sd: u32 = if (p953_sh_v2) (rec.rows + 7) / 8 else (rec.rows + 3) / 4;
                            const s_chk = c.tf_vk_l0_make_set(vk, p_sd_chk, &[_]i32{ b_mb_rot.id, rec.w_buf.id, rec.w_buf.id, y_dst_id, rec.w_buf.id, b_mb_rot.id }, 6);
                            const pc_sd: PcQ4M2Lora = .{ .n = rec.rows, .k = rec.cols, .out_off = 0, .act = 0, .streams = S, .y_stride = rec.rows, .rank = 0, .b_off = lora.ABSENT_OFF, .h_off = 0, .lora_y0 = 0, .lora_y1 = 0 };
                            c.tf_vk_l0_dispatch(vk, p_sd_chk, s_chk, &pc_sd, @sizeOf(PcQ4M2Lora), gx_sd, 1, 1);
                        } else {
                            const pr: PcTsRot = .{ .len = rec.cols, .n = 2048, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 2048.0)) };
                            c.tf_vk_l0_dispatch(vk, p_rot2048_chk, s_rot_mb, &pr, @sizeOf(PcTsRot), rec.cols / 2048, 2, 1);
                            const use_esc4_chk = (rec.cat != 1) and p953_esc4 and (rec.esc4_q4_buf != null) and (rec.esc4_meta_buf != null);
                            const p_m2: u32 = if (rec.cat == 1)
                                eng.p953GemvSnM2Pipe()
                            else if (use_esc4_chk)
                                c.VK_PIPE_P953_GEMV_ESC4_M2
                            else
                                eng.p953GemvM2Pipe();
                            const gx_m2: u32 = if (rec.cat == 1)
                                eng.p953GemvSnM2Grid(rec.rows)
                            else if (use_esc4_chk)
                                (rec.rows + 3) / 4
                            else
                                eng.p953GemvM2Grid(rec.rows);
                            const w1_id: i32 = if (use_esc4_chk) rec.esc4_q4_buf.?.id else rec.w_buf.id;
                            const w2_id: i32 = if (use_esc4_chk) rec.esc4_meta_buf.?.id else rec.w_buf.id;
                            const s_chk = c.tf_vk_l0_make_set(vk, p_m2, &[_]i32{ b_mb_rot.id, w1_id, w2_id, y_dst_id }, 4);
                            const pc_q: PcQ8M2 = .{ .n = rec.rows, .k = rec.cols, .out_off = 0, .act = rec.act_mode, .streams = S, .y_stride = rec.rows };
                            c.tf_vk_l0_dispatch(vk, p_m2, s_chk, &pc_q, @sizeOf(PcQ8M2), gx_m2, 1, 1);
                            if (is_lm and rec.spec_count > 0) {
                                const s_sp = c.tf_vk_l0_make_set(vk, c.VK_PIPE_P2731_ROWS, &[_]i32{ b_mb_rot.id, rec.spec_w_buf.?.id, rec.spec_ids_buf.?.id, y_dst_id }, 4);
                                const pc_sp: PcP2731 = .{ .n_spec = rec.spec_count, .k = rec.cols, .y_stride = rec.rows, .n_tok = 2, .max_row = rec.rows };
                                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_P2731_ROWS, s_sp, &pc_sp, @sizeOf(PcP2731), (rec.spec_count + 1) / 2, 1, 1);
                            }
                        }
                        if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;

                        const row_b: usize = ts_body.Gear.p953.rowBytes(rec.cols);
                        const check_n: usize = @min(out_n, 16);
                        for (0..2) |t| {
                            ts_body.fwhtRotateCpu(mb_x_f32[t][0..cols], bp.sign_data[rec.rot_sign_idx], mb_x_rot[t][0..cols]);
                            for (0..check_n) |ci| {
                                const r_idx: usize = if (ci < 8) ci else out_n - (check_n - ci);
                                if (is_lm and rec.spec_count > 0 and r_idx >= out_n - rec.spec_count) continue;
                                const ref_f32 = tsBodyCheckRef(rec.cat, rec.act_mode, rec.w_buf.ptr, rec.mate_w_buf.ptr, row_b, mb_x_rot[t][0..cols], mb_nrm_f32[t][0..W], r_idx, S, D);
                                m2_stats.record(rec.cat, ri, r_idx, y_dst_bf[t * out_n + r_idx], ref_f32);
                            }
                            if (is_lm and rec.spec_count > 0) {
                                m2_stats.cnt[10] = 1;
                                const row_b4: usize = ts_body.Gear.p2731.rowBytes(rec.cols);
                                const spec_ids = rec.spec_ids_buf.?.asU32()[0..rec.spec_count];
                                for (spec_ids, 0..) |rid, si| {
                                    const ref_f32 = ts_body.dotRowCpu(.p2731, rec.spec_w_buf.?.ptr[si * row_b4 ..][0..row_b4], mb_x_rot[t][0..cols]);
                                    m2_stats.record(10, ri, rid, y_dst_bf[t * out_n + rid], ref_f32);
                                }
                            }
                        }
                    }
                    m2_stats.printAll("VK_TS_BODY_M2_CHECK", false, cat_names);
                }
            }
        }
        std.debug.print("VK_ENGINE_READY layers={d} cache_slots={d} (p2={d} p1={d}) cache_mb={d} rss_mb={d} swap_mb={d} max_ctx={d} mtp={d} q4={d} exp_bits={d} topk={d} topk_norm_k={d} pf={d} pf_auto={d} overlap={d} chunks={d} evict={s} prefill_chunk={d} hmx_prefill={d} ternary_body={d}\n", .{ eng.mc.layers, eng.ec.slots, if (eng.ec.aux_two) eng.ec.slots - eng.ec.slots_p2 else eng.ec.slots_p2, if (eng.ec.aux_two) eng.ec.slots_p2 else eng.ec.slots - eng.ec.slots_p2, cache_mb, rss_mb, swap_mb, MAX_CTX, @intFromBool(want_mtp), @intFromBool(q4_mode), exp_bits, eng.TK, if (eng.TOPK_NORM_K > eng.TK) eng.TOPK_NORM_K else eng.TK, eng.pf_max, @intFromBool(eng.pf_gate.enabled), @intFromBool(eng.hit_overlap), eng.ec.io_chunks, if (eng.ec.evict_lfu) "lfu" else "lru", if (eng.ck) |k| k.max_tok else 0, @intFromBool(eng.hmx_prefill), @intFromBool(eng.body_on) });
        return eng;
    }

    pub fn deinit(eng: *VkQwen4Engine) void {
        if (eng.hmx_prefill) {
            for (eng.layers) |ls| {
                c.tf_hmx_free_weight(ls.hmx_qkv);
                c.tf_hmx_free_weight(ls.hmx_z);
                c.tf_hmx_free_weight(ls.hmx_wout);
                c.tf_hmx_free_weight(ls.hmx_q);
                c.tf_hmx_free_weight(ls.hmx_k);
                c.tf_hmx_free_weight(ls.hmx_v);
            }
            c.tf_hmx_shutdown();
        }
        if (eng.ck) |k| {
            eng.a.free(k.pin_list);
            eng.a.free(k.n_uniq);
        }
        if (eng.heretic_state) |*hs| hs.pack.deinit(eng.a);
        if (eng.lora_state) |*ls_lora| ls_lora.adapter.deinit(eng.a);
        if (eng.keep_masks) |km| eng.a.free(km);
        if (eng.ts_signs_in.len > 0) eng.a.free(eng.ts_signs_in);
        if (eng.ts_signs_mid.len > 0) eng.a.free(eng.ts_signs_mid);
        if (eng.dry_scratch) |ds| eng.a.destroy(ds);
        eng.ec.deinit(eng.a);
        eng.ple_policy.deinit();
        eng.r.close();
        eng.mc.deinit();
        c.tf_vk_l0_close(eng.vk);
        eng.a.free(eng.model_dir);
        eng.a.destroy(eng);
    }

    /// Saved reading state ("remembered documents"). Format TFSTATE1: a fixed header, the token history, then every
    /// buffer the next turn reads: each DeltaNet layer's conv and recurrent state (and its undo copy when a guess is
    /// pending), each attention layer's K/V rows 0..pos, the MTP layer's K/V rows 0..pos and saved hidden, the
    /// hidden streams and the PLE tail. Restoring it and then sending a prompt that extends the saved history takes
    /// the same prefix-reuse path as a second turn in one session, so the output is bit-identical to never stopping.
    const stdio = struct {
        extern "c" fn fflush(f: *std.c.FILE) c_int;
        extern "c" fn fileno(f: *std.c.FILE) c_int;
        extern "c" fn fsync(fd: c_int) c_int;
    };
    pub const STATE_MAGIC = "TFSTATE1".*;
    pub const STATE_VERSION: u32 = 1;

    const StateHeader = extern struct {
        magic: [8]u8,
        version: u32,
        hdr_bytes: u32,
        sig: u64, // caller's fingerprint of model + load settings
        shape: u64, // this engine's layer/width/cache shape
        payload_bytes: u64,
        pos: u32,
        stepped_len: u32,
        mtp_pos: u32,
        cur_bank: u32,
        conv_bank: u32,
        gdn_pending: u32,
        gdn_pending_undo: u32,
        ple_tail0: u32,
        ple_tail1: u32,
        has_mtp: u32,
        crc: u32, // CRC32 of the payload
        _pad: u32 = 0,
    };

    pub fn stateShape(eng: *const VkQwen4Engine) u64 {
        var h = std.hash.Wyhash.init(0x7f5c_57a7);
        const vals = [_]u64{ eng.mc.layers, eng.D, eng.W, eng.S, eng.NKV, eng.HD, eng.MAX_CTX, @intFromBool(eng.has_mtp), @intFromBool(eng.q4_mode) };
        h.update(std.mem.asBytes(&vals));
        for (0..eng.mc.layers) |L| {
            const l = eng.layers[L];
            const lens = [_]u64{ if (l.b_conv) |b| b.len else 0, if (l.b_state) |b| b.len else 0, if (l.b_kc_buf) |b| b.len else 0 };
            h.update(std.mem.asBytes(&lens));
        }
        return h.final();
    }

    fn stateParts(eng: *const VkQwen4Engine, out: *std.ArrayListUnmanaged([]u8), a: std.mem.Allocator, pos: u32, pending: bool) !void {
        const row: usize = @as(usize, eng.NKV) * eng.HD * 2;
        for (0..eng.mc.layers) |L| {
            const l = eng.layers[L];
            if (l.b_conv) |b| try out.append(a, b.ptr[0..b.len]);
            if (l.b_state) |b| try out.append(a, b.ptr[0..b.len]);
            if (pending) if (l.b_undo) |b| try out.append(a, b.ptr[0..b.len]);
            if (l.b_kc_buf) |b| try out.append(a, b.ptr[0 .. row * pos]);
            if (l.b_vc_buf) |b| try out.append(a, b.ptr[0 .. row * pos]);
        }
        if (eng.mtp) |ms| {
            if (ms.b_kc) |b| try out.append(a, b.ptr[0 .. row * pos]);
            if (ms.b_vc) |b| try out.append(a, b.ptr[0 .. row * pos]);
            try out.append(a, ms.b_saved_h.ptr[0..ms.b_saved_h.len]);
        }
        try out.append(a, eng.b_h.ptr[0..eng.b_h.len]);
        try out.append(a, eng.b_ple_tail.ptr[0..eng.b_ple_tail.len]);
    }

    /// Writes the state to `path` (via path.tmp and a rename). Returns the bytes written. Call only while no generation runs.
    pub fn saveState(eng: *VkQwen4Engine, a: std.mem.Allocator, path: [:0]const u8, sig: u64) !u64 {
        if (eng.stepped_len == 0 or eng.pos != eng.stepped_len) return error.NothingToSave;
        var parts: std.ArrayListUnmanaged([]u8) = .empty;
        defer parts.deinit(a);
        try eng.stateParts(&parts, a, eng.pos, eng.gdn_pending or eng.gdn_pending_undo > 0);
        var crc = std.hash.Crc32.init();
        const ids_bytes = std.mem.sliceAsBytes(eng.stepped_ids[0..eng.stepped_len]);
        crc.update(ids_bytes);
        var payload: u64 = ids_bytes.len;
        for (parts.items) |p| {
            crc.update(p);
            payload += p.len;
        }
        const hdr: StateHeader = .{
            .magic = STATE_MAGIC, .version = STATE_VERSION, .hdr_bytes = @sizeOf(StateHeader), .sig = sig,
            .shape = eng.stateShape(), .payload_bytes = payload, .pos = eng.pos, .stepped_len = eng.stepped_len,
            .mtp_pos = eng.mtp_pos, .cur_bank = eng.cur_bank, .conv_bank = eng.conv_bank,
            .gdn_pending = @intFromBool(eng.gdn_pending), .gdn_pending_undo = eng.gdn_pending_undo,
            .ple_tail0 = eng.ple_tail_toks[0], .ple_tail1 = eng.ple_tail_toks[1], .has_mtp = @intFromBool(eng.mtp != null),
            .crc = crc.final(),
        };
        var tmp_buf: [4096]u8 = undefined;
        const tmp_s = try std.fmt.bufPrint(tmp_buf[0 .. tmp_buf.len - 1], "{s}.tmp", .{path});
        tmp_buf[tmp_s.len] = 0;
        const tmp: [:0]const u8 = tmp_buf[0..tmp_s.len :0];
        const f = std.c.fopen(tmp.ptr, "wb") orelse return error.StateOpenFailed;
        var ok = true;
        if (std.c.fwrite(std.mem.asBytes(&hdr).ptr, 1, @sizeOf(StateHeader), f) != @sizeOf(StateHeader)) ok = false;
        if (ok and std.c.fwrite(ids_bytes.ptr, 1, ids_bytes.len, f) != ids_bytes.len) ok = false;
        for (parts.items) |p| {
            if (!ok) break;
            if (std.c.fwrite(p.ptr, 1, p.len, f) != p.len) ok = false;
        }
        if (stdio.fflush(f) != 0) ok = false;
        if (stdio.fsync(stdio.fileno(f)) != 0) ok = false;
        if (std.c.fclose(f) != 0) ok = false;
        if (!ok or std.c.rename(tmp.ptr, path.ptr) != 0) {
            _ = std.c.unlink(tmp.ptr);
            return error.StateWriteFailed;
        }
        return @sizeOf(StateHeader) + payload;
    }

    /// Reads only the header of a state file. Returns its token count, or an error if it is not a state file.
    pub fn peekState(path: [:0]const u8) !u32 {
        const f = std.c.fopen(path.ptr, "rb") orelse return error.StateOpenFailed;
        defer _ = std.c.fclose(f);
        var hdr: StateHeader = undefined;
        if (std.c.fread(std.mem.asBytes(&hdr).ptr, 1, @sizeOf(StateHeader), f) != @sizeOf(StateHeader)) return error.StateTruncated;
        if (!std.mem.eql(u8, &hdr.magic, &STATE_MAGIC) or hdr.version != STATE_VERSION or hdr.hdr_bytes != @sizeOf(StateHeader)) return error.StateFormat;
        return hdr.stepped_len;
    }

    /// Restores a state saved by saveState with the same `sig` and engine shape. On any mismatch or read error the
    /// engine is reset (a normal full read follows) and the error is returned. Returns the restored token count.
    pub fn loadState(eng: *VkQwen4Engine, a: std.mem.Allocator, path: [:0]const u8, sig: u64) !u32 {
        const f = std.c.fopen(path.ptr, "rb") orelse return error.StateOpenFailed;
        defer _ = std.c.fclose(f);
        var hdr: StateHeader = undefined;
        if (std.c.fread(std.mem.asBytes(&hdr).ptr, 1, @sizeOf(StateHeader), f) != @sizeOf(StateHeader)) return error.StateTruncated;
        if (!std.mem.eql(u8, &hdr.magic, &STATE_MAGIC) or hdr.version != STATE_VERSION or hdr.hdr_bytes != @sizeOf(StateHeader)) return error.StateFormat;
        if (hdr.sig != sig or hdr.shape != eng.stateShape()) return error.StateMismatch;
        if (hdr.stepped_len == 0 or hdr.pos != hdr.stepped_len or hdr.pos > eng.MAX_CTX or hdr.stepped_len > eng.stepped_ids.len or hdr.mtp_pos > eng.MAX_CTX) return error.StateFormat;
        const max_undo: u32 = if (eng.has_mtp) 3 else 1;
        if (hdr.gdn_pending_undo > max_undo) return error.StateFormat;
        if ((hdr.has_mtp != 0) != (eng.mtp != null) or hdr.mtp_pos > hdr.pos) return error.StateMismatch;
        // From here on the engine's own state is overwritten: any failure leaves it reset (a normal full read follows).
        eng.stepped_len = 0;
        eng.reset();
        errdefer {
            eng.stepped_len = 0;
            eng.reset();
        }
        var parts: std.ArrayListUnmanaged([]u8) = .empty;
        defer parts.deinit(a);
        try eng.stateParts(&parts, a, hdr.pos, hdr.gdn_pending != 0 or hdr.gdn_pending_undo != 0);
        const ids_bytes = std.mem.sliceAsBytes(eng.stepped_ids[0..hdr.stepped_len]);
        var payload: u64 = ids_bytes.len;
        for (parts.items) |p| payload += p.len;
        if (payload != hdr.payload_bytes) return error.StateMismatch;
        var crc = std.hash.Crc32.init();
        if (std.c.fread(ids_bytes.ptr, 1, ids_bytes.len, f) != ids_bytes.len) return error.StateTruncated;
        crc.update(ids_bytes);
        for (parts.items) |p| {
            if (std.c.fread(p.ptr, 1, p.len, f) != p.len) return error.StateTruncated;
            crc.update(p);
        }
        if (crc.final() != hdr.crc) return error.StateCorrupt;
        eng.pos = hdr.pos;
        eng.stepped_len = hdr.stepped_len;
        eng.mtp_pos = hdr.mtp_pos;
        eng.cur_bank = hdr.cur_bank;
        eng.conv_bank = hdr.conv_bank;
        eng.gdn_pending = hdr.gdn_pending != 0;
        eng.gdn_pending_undo = hdr.gdn_pending_undo;
        eng.ple_tail_toks = .{ hdr.ple_tail0, hdr.ple_tail1 };
        return hdr.stepped_len;
    }

    pub fn reset(eng: *VkQwen4Engine) void {
        for (0..eng.mc.layers) |L| {
            if (eng.layers[L].b_conv) |b| @memset(b.asU16(), 0);
            if (eng.layers[L].b_state) |b| @memset(b.asF32(), 0);
            if (eng.layers[L].b_undo) |b| @memset(b.asF32(), 0);
        }
        @memset(eng.b_ple_tail.asU16(), 0);
        eng.ple_tail_toks = .{ @intCast(eng.mc.ple_eos), @intCast(eng.mc.ple_eos) };
        eng.ec.stage_count = 0;
        eng.pos = 0;
        eng.cur_bank = 0;
        eng.conv_bank = 0;
        eng.gdn_pending = false;
        eng.gdn_pending_undo = 0;
        eng.mtp_pos = 0;
        eng.mtp_hi_misses = 0;
        eng.mtp_last_draft_vocab = 0;
        eng.stepped_len = 0;
        eng.pf_gate.reset();
    }

    inline fn pfActive(eng: *const VkQwen4Engine) bool {
        return eng.pf_gate.shouldPrefetch(eng.pf_max);
    }

    inline fn snM2Grid(eng: *const VkQwen4Engine, n: u32) u32 {
        return if (eng.q4_mode) n else (n + 3) / 4;
    }

    pub fn kprofReset(eng: *VkQwen4Engine) void {
        c.tf_vk_l0_kprof_reset(eng.vk);
        if (stepTimingOn()) {
            step_timing = .{};
            lora_timing = .{};
        }
    }

    pub fn kprofDump(eng: *VkQwen4Engine, label: [*:0]const u8, steps: u64) void {
        c.tf_vk_l0_kprof_dump(eng.vk, label, steps);
        if (stepTimingOn() and step_timing.steps > 0) {
            step_timing.report();
            step_timing = .{};
            lora_timing = .{};
        }
    }

    pub fn getVkCounts(eng: *const VkQwen4Engine) struct { dispatches: u64, barriers: u64, submits: u64 } {
        var d: u64 = 0;
        var b: u64 = 0;
        var s: u64 = 0;
        c.tf_vk_l0_get_counts(eng.vk, &d, &b, &s);
        return .{ .dispatches = d, .barriers = b, .submits = s };
    }

    inline fn p953GemvPipe(eng: *const VkQwen4Engine) u32 {
        if (eng.p953_esc4) return c.VK_PIPE_P953_GEMV_ESC4;
        return if (eng.p953_gemv_v2 > 0) c.VK_PIPE_P953_GEMV_V2 else c.VK_PIPE_P953_GEMV;
    }

    inline fn p953GemvM1Is8r(eng: *const VkQwen4Engine) bool {
        return !eng.p953_esc4 and eng.p953_gemv_v2 > 0;
    }

    inline fn p953GemvM1Grid(eng: *const VkQwen4Engine, n: u32) u32 {
        return if (eng.p953GemvM1Is8r()) (n + 7) / 8 else (n + 3) / 4;
    }

    inline fn p953GemvM2Pipe(eng: *const VkQwen4Engine) u32 {
        if (eng.p953_esc4) return c.VK_PIPE_P953_GEMV_ESC4_M2;
        return switch (eng.p953_gemv_v2) {
            3 => c.VK_PIPE_P953_GEMV_M2_V3,
            2 => c.VK_PIPE_P953_GEMV_M2_V2,
            1 => c.VK_PIPE_P953_GEMV_M2_4R,
            else => c.VK_PIPE_P953_GEMV_M2,
        };
    }

    inline fn p953GemvM2Is8r(eng: *const VkQwen4Engine) bool {
        return !eng.p953_esc4 and (eng.p953_gemv_v2 == 2 or eng.p953_gemv_v2 == 3);
    }

    inline fn p953GemvM2Grid(eng: *const VkQwen4Engine, n: u32) u32 {
        return if (eng.p953GemvM2Is8r()) (n + 7) / 8 else (n + 3) / 4;
    }

    inline fn p953GemvSnM2Pipe(eng: *const VkQwen4Engine) u32 {
        return switch (eng.p953_sn_v2) {
            3 => c.VK_PIPE_P953_GEMV_SN_M2_V3,
            2 => c.VK_PIPE_P953_GEMV_SN_M2_V2,
            1 => c.VK_PIPE_P953_GEMV_SN_M2_1R,
            else => c.VK_PIPE_P953_GEMV_SN_M2,
        };
    }

    inline fn p953GemvSnM2Grid(eng: *const VkQwen4Engine, n: u32) u32 {
        return switch (eng.p953_sn_v2) {
            3 => (n + 3) / 4,
            2 => (n + 1) / 2,
            else => n,
        };
    }

    inline fn p953ShGuaM2Pipe(eng: *const VkQwen4Engine) u32 {
        return if (eng.p953_sh_v2) c.VK_PIPE_SHARED_GUA_P953_M2_V2 else c.VK_PIPE_SHARED_GUA_P953_M2;
    }

    inline fn p953ShGuaM2LoraPipe(eng: *const VkQwen4Engine) u32 {
        return if (eng.p953_sh_v2) c.VK_PIPE_SHARED_GUA_P953_M2_LORA_V2 else c.VK_PIPE_SHARED_GUA_P953_M2_LORA;
    }

    inline fn p953GemvM2LoraPipe(eng: *const VkQwen4Engine) u32 {
        return if (eng.p953_sh_v2) c.VK_PIPE_P953_GEMV_M2_LORA_V2 else c.VK_PIPE_P953_GEMV_M2_LORA;
    }

    inline fn p953Rot2048Pipe(eng: *const VkQwen4Engine) u32 {
        return if (eng.p953_rot2048_v2) c.VK_PIPE_TS_ROT_BF16_2048 else c.VK_PIPE_TS_ROT_BF16;
    }

    inline fn p953HcUpUnfusedM2Pipe(eng: *const VkQwen4Engine) u32 {
        if (eng.p953_v3) return c.VK_PIPE_HC_UP_MIX_P953_M2_V3;
        return if (!eng.p953_legacy) c.VK_PIPE_HC_UP_MIX_P953_M2_FAST else c.VK_PIPE_HC_UP_MIX_P953_M2;
    }

    inline fn canFuseP953MlpRot(eng: *const VkQwen4Engine, ls: LayerSets) bool {
        return eng.p953_fuse_mlp_rot and eng.ts_on and eng.S == 4 and
            eng.ts_check_left == 0 and ls.ts_mlp_up and ls.ts_sh_gua and
            eng.s_ts_rot_in >= 0 and eng.s_body_rot_mixed >= 0;
    }

    inline fn canFuseHcUpRotM2(eng: *const VkQwen4Engine, ls: LayerSets) bool {
        return eng.p953_fuse_v2 and eng.ts_on and eng.S == 4 and eng.D % 128 == 0 and eng.LR % 256 == 0 and
            eng.ts_rot_in == 128 and ls.ts_mlp_up and ls.s_mlp_up_rot >= 0;
    }

    inline fn canFuseMoeRotScDn(eng: *const VkQwen4Engine, layer_idx: usize) bool {
        return eng.p953_fuse_v2 and eng.ts_on and eng.MI == 512 and eng.ts_rot_mid == 128 and
            eng.hasSidecarsForLayer(layer_idx) and eng.ts_max_dn_rank > 0 and eng.s_ts_rot_sc_dn >= 0;
    }

    inline fn canFuseShDownRot512(eng: *const VkQwen4Engine, ls: LayerSets) bool {
        return eng.p953_fuse_v2 and ls.ts_sh_down and eng.MI == 512 and
            (ls.s_sh_down_rot512_pre >= 0 or ls.s_sh_down_rot512_lora >= 0);
    }

    inline fn canFuseSnInj(eng: *const VkQwen4Engine, is_ts: bool, set_id: i32) bool {
        return eng.p953_fuse_v2 and eng.p953_sn_v2 == 2 and is_ts and set_id >= 0 and (eng.W % 256 == 0);
    }

    inline fn hasHereticMoeCombineForLayer(eng: *const VkQwen4Engine, layer_idx: usize) bool {
        const hs = eng.heretic_state orelse return false;
        return hs.scale != 0.0 and hs.pack.layerFor(layer_idx) != null and hs.s_moe_combine >= 0;
    }

    inline fn canFuseCombineWbNorm(eng: *const VkQwen4Engine, L: usize, want_logits: bool) bool {
        if (!eng.p953_fuse_v2 or eng.D != 2048 or eng.hasHereticMoeCombineForLayer(L)) return false;
        if (L + 1 < eng.mc.layers) {
            return !eng.layers[L + 1].has_ple and eng.layers[L + 1].s_attn_norm_comb >= 0;
        }
        return want_logits and eng.s_final_norm_comb >= 0;
    }

    inline fn gemvGrid(eng: *const VkQwen4Engine, n: u32) u32 {
        return if (eng.q4_mode) (n + 7) / 8 else (n + 15) / 16;
    }

    inline fn lmGridM1(eng: *const VkQwen4Engine, n: u32) u32 {
        return if (eng.ts_lm_head) eng.p953GemvM1Grid(n) else if (eng.q4_lm) (n + 7) / 8 else (n + 15) / 16;
    }

    inline fn lmGridM2(eng: *const VkQwen4Engine, n: u32) u32 {
        return if (eng.ts_lm_head) eng.p953GemvM2Grid(n) else if (eng.q4_lm) (n + 7) / 8 else (n + 15) / 16;
    }

    inline fn bodyRot(eng: *VkQwen4Engine, set_id: i32, len: u32, blk: u32, vectors: u32) void {
        const pr: PcTsRot = .{ .len = len, .n = blk, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(blk))) };
        const pipe: u32 = if (eng.p953_rot2048_v2 and blk == 2048) c.VK_PIPE_TS_ROT_BF16_2048 else c.VK_PIPE_TS_ROT_BF16;
        c.tf_vk_l0_dispatch(eng.vk, pipe, set_id, &pr, @sizeOf(PcTsRot), len / blk, vectors, 1);
    }

    inline fn bodyRotNb(eng: *VkQwen4Engine, set_id: i32, len: u32, blk: u32, vectors: u32) void {
        const pr: PcTsRot = .{ .len = len, .n = blk, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(blk))) };
        const pipe: u32 = if (eng.p953_rot2048_v2 and blk == 2048) c.VK_PIPE_TS_ROT_BF16_2048 else c.VK_PIPE_TS_ROT_BF16;
        c.tf_vk_l0_dispatch_nb(eng.vk, pipe, set_id, &pr, @sizeOf(PcTsRot), len / blk, vectors, 1);
    }

    inline fn dispatchHcWbNormM1(eng: *VkQwen4Engine, is_rot: bool, set_id: i32, do_wb: u32) void {
        if (is_rot) {
            const pc: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = do_wb, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
            c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HC_WB_NORM_ROT, set_id, &pc, @sizeOf(PcWbNormM2), eng.S, 1, 1);
        } else {
            const pc: PcWbNorm = .{ .hidden = eng.D, .streams = eng.S, .do_wb = do_wb, .round_hf = 1, .eps = eng.mc.eps };
            c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HC_WB_NORM, set_id, &pc, @sizeOf(PcWbNorm), 1, 1, 1);
        }
    }

    inline fn dispatchHcWbNormM2(eng: *VkQwen4Engine, is_rot: bool, set_id: i32, do_wb: u32, n_tok: u32) void {
        const pc: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = do_wb, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        const pipe: u32 = if (is_rot) c.VK_PIPE_HC_WB_NORM_ROT else c.VK_PIPE_HC_WB_NORM_M2;
        c.tf_vk_l0_dispatch(eng.vk, pipe, set_id, &pc, @sizeOf(PcWbNormM2), eng.S, n_tok, 1);
    }

    inline fn dispatchDenseM1Nb(eng: *VkQwen4Engine, is_ts: bool, is_sn: bool, set_id: i32, n: u32, k: u32, out_off: u32, act: u32) void {
        const pc: PcQ8 = .{ .n = n, .k = k, .out_off = out_off, .act = act, .streams = eng.S };
        if (is_ts) {
            if (is_sn and (k % 256 == 0)) {
                c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_P953_GEMV_SN, set_id, &pc, @sizeOf(PcQ8), n, 1, 1);
            } else {
                c.tf_vk_l0_dispatch_nb(eng.vk, eng.p953GemvPipe(), set_id, &pc, @sizeOf(PcQ8), eng.p953GemvM1Grid(n), 1, 1);
            }
        } else {
            if (is_sn) {
                c.tf_vk_l0_dispatch_nb(eng.vk, eng.p_gemv_sn, set_id, &pc, @sizeOf(PcQ8), (n + 3) / 4, 1, 1);
            } else {
                c.tf_vk_l0_dispatch_nb(eng.vk, eng.p_gemv, set_id, &pc, @sizeOf(PcQ8), eng.gemvGrid(n), 1, 1);
            }
        }
    }

    inline fn dispatchDenseM1(eng: *VkQwen4Engine, is_ts: bool, is_sn: bool, set_id: i32, n: u32, k: u32, out_off: u32, act: u32) void {
        eng.dispatchDenseM1Nb(is_ts, is_sn, set_id, n, k, out_off, act);
        c.tf_vk_l0_barrier(eng.vk);
    }

    inline fn dispatchDenseM2Nb(eng: *VkQwen4Engine, is_ts: bool, is_sn: bool, set_id: i32, n: u32, k: u32, out_off: u32, act: u32, y_stride: u32) void {
        const pc: PcQ8M2 = .{ .n = n, .k = k, .out_off = out_off, .act = act, .streams = eng.S, .y_stride = y_stride };
        if (is_ts) {
            if (is_sn and (k % 256 == 0)) {
                c.tf_vk_l0_dispatch_nb(eng.vk, eng.p953GemvSnM2Pipe(), set_id, &pc, @sizeOf(PcQ8M2), eng.p953GemvSnM2Grid(n), 1, 1);
            } else {
                c.tf_vk_l0_dispatch_nb(eng.vk, eng.p953GemvM2Pipe(), set_id, &pc, @sizeOf(PcQ8M2), eng.p953GemvM2Grid(n), 1, 1);
            }
        } else {
            if (is_sn) {
                c.tf_vk_l0_dispatch_nb(eng.vk, eng.p_gemv_sn_m2, set_id, &pc, @sizeOf(PcQ8M2), eng.snM2Grid(n), 1, 1);
            } else {
                c.tf_vk_l0_dispatch_nb(eng.vk, eng.p_gemv_m2, set_id, &pc, @sizeOf(PcQ8M2), eng.gemvGrid(n), 1, 1);
            }
        }
    }

    inline fn dispatchDenseM2(eng: *VkQwen4Engine, is_ts: bool, is_sn: bool, set_id: i32, n: u32, k: u32, out_off: u32, act: u32, y_stride: u32) void {
        eng.dispatchDenseM2Nb(is_ts, is_sn, set_id, n, k, out_off, act, y_stride);
        c.tf_vk_l0_barrier(eng.vk);
    }

    inline fn dispatchDenseMbNb(eng: *VkQwen4Engine, is_ts: bool, set_id: i32, n: u32, k: u32, out_off: u32, act: u32, y_stride: u32, n_tok: u32) void {
        const pc: PcQ4SnMb = .{ .n = n, .k = k, .out_off = out_off, .act = act, .streams = eng.S, .y_stride = y_stride, .n_tok = n_tok };
        const pipe: u32 = if (is_ts) c.VK_PIPE_P953_GEMV_MB else c.VK_PIPE_Q4_GEMV_SN_MB;
        c.tf_vk_l0_dispatch_nb(eng.vk, pipe, set_id, &pc, @sizeOf(PcQ4SnMb), (n + 3) / 4, (n_tok + 3) / 4, 1);
    }

    inline fn dispatchDenseMb(eng: *VkQwen4Engine, is_ts: bool, set_id: i32, n: u32, k: u32, out_off: u32, act: u32, y_stride: u32, n_tok: u32) void {
        eng.dispatchDenseMbNb(is_ts, set_id, n, k, out_off, act, y_stride, n_tok);
        c.tf_vk_l0_barrier(eng.vk);
    }

    inline fn dispatchShDownM1Nb(eng: *VkQwen4Engine, is_ts: bool, set_id: i32) void {
        const pc: PcQ8 = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S };
        if (is_ts) {
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_P953_GEMV_ROT512, set_id, &pc, @sizeOf(PcQ8), (eng.D + 3) / 4, 1, 1);
        } else {
            c.tf_vk_l0_dispatch_nb(eng.vk, eng.p_gemv_sn, set_id, &pc, @sizeOf(PcQ8), (eng.D + 3) / 4, 1, 1);
        }
    }

    inline fn dispatchShDownM1(eng: *VkQwen4Engine, is_ts: bool, set_id: i32) void {
        eng.dispatchShDownM1Nb(is_ts, set_id);
        c.tf_vk_l0_barrier(eng.vk);
    }

    inline fn dispatchShDownM2RawNb(eng: *VkQwen4Engine, is_ts: bool, set_id: i32) void {
        const pc: PcQ8M2 = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D };
        if (is_ts) {
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_P953_GEMV_ROT512_M2, set_id, &pc, @sizeOf(PcQ8M2), (eng.D + 3) / 4, 1, 1);
        } else {
            c.tf_vk_l0_dispatch_nb(eng.vk, eng.p_gemv_m2, set_id, &pc, @sizeOf(PcQ8M2), eng.gemvGrid(eng.D), 1, 1);
        }
    }

    inline fn dispatchShDownM2(eng: *VkQwen4Engine, is_ts: bool, set_id: i32) void {
        eng.dispatchShDownM2RawNb(is_ts, set_id);
        c.tf_vk_l0_barrier(eng.vk);
    }

    inline fn dispatchShDownMbNb(eng: *VkQwen4Engine, is_ts: bool, set_id: i32, n_tok: u32) void {
        const pc: PcQ4SnMb = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D, .n_tok = n_tok };
        const pipe: u32 = if (is_ts) c.VK_PIPE_P953_GEMV_ROT512_MB else c.VK_PIPE_Q4_GEMV_SN_MB;
        c.tf_vk_l0_dispatch_nb(eng.vk, pipe, set_id, &pc, @sizeOf(PcQ4SnMb), (eng.D + 3) / 4, (n_tok + 3) / 4, 1);
    }

    inline fn dispatchShDownMb(eng: *VkQwen4Engine, is_ts: bool, set_id: i32, n_tok: u32) void {
        eng.dispatchShDownMbNb(is_ts, set_id, n_tok);
        c.tf_vk_l0_barrier(eng.vk);
    }

    inline fn dispatchShDownPrefillMb(eng: *VkQwen4Engine, ls: LayerSets, ck: *const ChunkPrefill, n_tok: u32) void {
        if (ls.ts_sh_down) {
            eng.bodyRot(ck.s_body_rot_sh_act_mb, eng.MI, 512, n_tok);
        }
        eng.dispatchDenseMb(ls.ts_sh_down, ls.s_sh_down_mb, eng.D, eng.MI, 0, 0, eng.D, n_tok);
    }

    inline fn dispatchHcUpM1(eng: *VkQwen4Engine, is_ts: bool, set_id: i32) void {
        const pc: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        if (is_ts) {
            c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HC_UP_MIX_P953, set_id, &pc, @sizeOf(PcUpMix), (eng.D + 1) / 2, 1, 1);
        } else {
            c.tf_vk_l0_dispatch(eng.vk, eng.p_hc_up, set_id, &pc, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
        }
    }

    inline fn dispatchHcUpM2(eng: *VkQwen4Engine, is_ts: bool, set_id: i32, set_v2: i32, set_t1: i32) void {
        const pc: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        if (is_ts) {
            if (eng.p953_fuse_hc_up and set_v2 >= 0) {
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HC_UP_MIX_P953_M2_V2, set_v2, &pc, @sizeOf(PcUpMix), (eng.D + 7) / 8, 1, 1);
            } else {
                eng.bodyRot(eng.s_body_rot_low, eng.LR, 256, 2);
                c.tf_vk_l0_dispatch(eng.vk, eng.p953HcUpUnfusedM2Pipe(), set_id, &pc, @sizeOf(PcUpMix), (eng.D + 7) / 8, 1, 1);
            }
        } else if (eng.q4_mode) {
            c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HC_UP_MIX_Q4_M2, set_id, &pc, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
        } else {
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_HC_UP_MIX, set_id, &pc, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_HC_UP_MIX, set_t1, &pc, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
            c.tf_vk_l0_barrier(eng.vk);
        }
    }

    inline fn dispatchHcUpMb(eng: *VkQwen4Engine, is_ts: bool, rot_set: i32, set_id: i32, n_tok: u32) void {
        const pc: PcUpMixMb = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR, .n_tok = n_tok };
        if (is_ts) {
            eng.bodyRot(rot_set, eng.LR, 256, n_tok);
            c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HC_UP_MIX_P953_MB, set_id, &pc, @sizeOf(PcUpMixMb), (eng.D + 7) / 8, (n_tok + 3) / 4, 1);
        } else {
            c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, set_id, &pc, @sizeOf(PcUpMixMb), (eng.D + 3) / 4, (n_tok + 3) / 4, 1);
        }
    }

    inline fn dispatchShGuaM1Nb(eng: *VkQwen4Engine, ls: LayerSets) void {
        const pc: PcShGua = .{ .n = eng.MI, .k = eng.D };
        if (ls.ts_sh_gua) {
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA_P953, ls.s_sh_gua, &pc, @sizeOf(PcShGua), (eng.MI + 3) / 4, 1, 1);
        } else {
            c.tf_vk_l0_dispatch_nb(eng.vk, eng.p_sh_gua, ls.s_sh_gua, &pc, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
        }
    }

    inline fn dispatchShGuaM2Nb(eng: *VkQwen4Engine, ls: LayerSets) void {
        const pc: PcShGua = .{ .n = eng.MI, .k = eng.D };
        if (ls.ts_sh_gua) {
            c.tf_vk_l0_dispatch_nb(eng.vk, eng.p953ShGuaM2Pipe(), ls.s_sh_gua, &pc, @sizeOf(PcShGua), (eng.MI + 3) / 4, 1, 1);
        } else if (eng.q4_mode) {
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA_Q4_M2, ls.s_sh_gua, &pc, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
        } else {
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA, ls.s_sh_gua, &pc, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA, ls.s_sh_gua_t1, &pc, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
        }
    }

    inline fn dispatchShGuaMbNb(eng: *VkQwen4Engine, is_ts: bool, set_id: i32, n_tok: u32) void {
        const pc: PcShGuaMb = .{ .n = eng.MI, .k = eng.D, .n_tok = n_tok };
        if (is_ts) {
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA_P953_MB, set_id, &pc, @sizeOf(PcShGuaMb), (eng.MI + 1) / 2, (n_tok + 3) / 4, 1);
        } else {
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_SHARED_GUA_Q4_MB, set_id, &pc, @sizeOf(PcShGuaMb), (eng.MI + 3) / 4, (n_tok + 3) / 4, 1);
        }
    }

    inline fn dispatchSharedMlpMb(eng: *VkQwen4Engine, ls: LayerSets, ck: *const ChunkPrefill, n_tok: u32) void {
        if (ls.ts_sh_gua) {
            eng.bodyRot(ck.s_body_rot_mlp_mixed_mb, eng.D, 2048, n_tok);
        }
        eng.dispatchShGuaMbNb(ls.ts_sh_gua, ls.s_sh_gua_mb, n_tok);
        c.tf_vk_l0_barrier(eng.vk);
        eng.dispatchShDownPrefillMb(ls, ck, n_tok);
    }

    inline fn dispatchLmHeadM1(eng: *VkQwen4Engine, set_id: i32, vocab_n: u32) void {
        if (eng.ts_lm_head) {
            eng.bodyRot(eng.s_body_rot_mixed, eng.D, 2048, 1);
            const pc_lm: PcQ8 = .{ .n = vocab_n, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch(eng.vk, eng.p953GemvPipe(), set_id, &pc_lm, @sizeOf(PcQ8), eng.lmGridM1(vocab_n), 1, 1);
            if (eng.lm_spec_count > 0 and eng.s_lm_head_spec >= 0) {
                const pc_sp: PcP2731 = .{ .n_spec = eng.lm_spec_count, .k = eng.D, .y_stride = vocab_n, .n_tok = 1, .max_row = vocab_n };
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_P2731_ROWS, eng.s_lm_head_spec, &pc_sp, @sizeOf(PcP2731), (eng.lm_spec_count + 1) / 2, 1, 1);
            }
        } else {
            const pc_lm: PcQ8 = .{ .n = vocab_n, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S };
            c.tf_vk_l0_dispatch(eng.vk, eng.p_lm, set_id, &pc_lm, @sizeOf(PcQ8), eng.lmGridM1(vocab_n), 1, 1);
        }
    }

    inline fn dispatchLmHeadM2(eng: *VkQwen4Engine) void {
        if (eng.ts_lm_head) {
            eng.bodyRot(eng.s_body_rot_mixed, eng.D, 2048, 2);
            const pc_lm: PcQ8M2 = .{ .n = eng.VOCAB, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.VOCAB };
            c.tf_vk_l0_dispatch(eng.vk, eng.p953GemvM2Pipe(), eng.s_lm_head, &pc_lm, @sizeOf(PcQ8M2), eng.lmGridM2(eng.VOCAB), 1, 1);
            if (eng.lm_spec_count > 0 and eng.s_lm_head_spec >= 0) {
                const pc_sp: PcP2731 = .{ .n_spec = eng.lm_spec_count, .k = eng.D, .y_stride = eng.VOCAB, .n_tok = 2, .max_row = eng.VOCAB };
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_P2731_ROWS, eng.s_lm_head_spec, &pc_sp, @sizeOf(PcP2731), (eng.lm_spec_count + 1) / 2, 1, 1);
            }
        } else {
            const pc_lm: PcQ8M2 = .{ .n = eng.VOCAB, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.VOCAB };
            c.tf_vk_l0_dispatch(eng.vk, eng.p_lm_m2, eng.s_lm_head, &pc_lm, @sizeOf(PcQ8M2), eng.lmGridM2(eng.VOCAB), 1, 1);
        }
    }

    inline fn dispatchLmHeadMb(eng: *VkQwen4Engine, n_tok: u32) void {
        if (eng.ts_lm_head) {
            eng.bodyRot(eng.s_body_rot_mixed, eng.D, 2048, n_tok);
            eng.dispatchDenseMb(true, eng.s_lm_head, eng.VOCAB, eng.D, 0, 0, eng.VOCAB, n_tok);
            if (eng.lm_spec_count > 0 and eng.s_lm_head_spec >= 0) {
                const pc_sp: PcP2731 = .{ .n_spec = eng.lm_spec_count, .k = eng.D, .y_stride = eng.VOCAB, .n_tok = n_tok, .max_row = eng.VOCAB };
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_P2731_ROWS, eng.s_lm_head_spec, &pc_sp, @sizeOf(PcP2731), (eng.lm_spec_count + 1) / 2, 1, 1);
            }
        } else {
            const pc_lm: PcQ4SnMb = .{ .n = eng.VOCAB, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.VOCAB, .n_tok = n_tok };
            c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_Q4_GEMV_SN_MB, eng.s_lm_head, &pc_lm, @sizeOf(PcQ4SnMb), (eng.VOCAB + 3) / 4, 1, 1);
        }
    }

    fn recordFront(eng: *VkQwen4Engine, ls: LayerSets, do_spec: bool) void {
        const vk = eng.vk;
        if (ls.has_ple) {
            if (ls.ts_ple_key or ls.ts_ple_val) {
                eng.bodyRot(eng.s_body_rot_ple, @intCast(eng.mc.ple_dim), 2048, 1);
            }
            eng.dispatchDenseM1Nb(ls.ts_ple_key, false, ls.s_ple_key, eng.W, @intCast(eng.mc.ple_dim), 0, 0);
            eng.dispatchDenseM1Nb(ls.ts_ple_val, false, ls.s_ple_val, eng.D, @intCast(eng.mc.ple_dim), eng.W, 0);
            c.tf_vk_l0_barrier(vk);
            const pc_pg: PcPleGate = .{ .hidden = eng.D, .streams = eng.S, .eps = eng.mc.eps };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_PLE_GATE, ls.s_ple_gate, &pc_pg, @sizeOf(PcPleGate), eng.S, 1, 1);
            const pc_pc: PcPleConv = .{ .wide = eng.W, .taps = @intCast(eng.mc.ple_conv), .dil = @intCast(eng.mc.ngram) };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_PLE_CONV, ls.s_ple_conv, &pc_pc, @sizeOf(PcPleConv), eng.W / 256, 1, 1);
        }

        eng.dispatchHcWbNormM1(ls.ts_attn_down, ls.s_attn_norm, 0);
        eng.dispatchDenseM1Nb(ls.ts_attn_down, true, ls.s_attn_down, eng.LR, eng.W, 0, 1);
        const pc_ai: PcBf16 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV, ls.s_attn_inj, &pc_ai, @sizeOf(PcBf16), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        eng.dispatchHcUpM1(ls.ts_attn_up, ls.s_attn_up);

        const lgp = eng.lora_gp_armed;
        const tb = eng.lora_ts_base;
        if (ls.is_linear) {
            if (lgp) c.tf_vk_l0_ts(vk, tb + 0);
            if (ls.ts_qkv or ls.ts_z or ls.ts_b or ls.ts_a) eng.bodyRot(eng.s_body_rot_mixed, eng.D, 2048, 1);
            eng.dispatchDenseM1Nb(ls.ts_qkv, false, ls.s_qkv, eng.CH, eng.D, 0, 0);
            eng.dispatchDenseM1Nb(ls.ts_z, false, ls.s_z, eng.VW, eng.D, eng.CH, 0);
            eng.dispatchDenseM1Nb(ls.ts_b, false, ls.s_b, eng.VH, eng.D, eng.CH + eng.VW, 0);
            eng.dispatchDenseM1Nb(ls.ts_a, false, ls.s_a, eng.VH, eng.D, eng.CH + eng.VW + eng.VH, 0);
            const has_in_z = eng.dispatchLoraInProjZANb(ls, 1, 0, false);
            c.tf_vk_l0_barrier(vk);
            if (lgp) c.tf_vk_l0_ts(vk, tb + 1);
            const pc_gf: PcGdnFront = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .conv_bf16 = @intFromBool(eng.conv_bf16) };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_GDN_FRONT, ls.s_gdn_front, &pc_gf, @sizeOf(PcGdnFront), eng.CH / 128, 1, 1);
            if (has_in_z) _ = eng.dispatchLoraInProjZBNb(ls, 1, 0, false);
            c.tf_vk_l0_barrier(vk);
            if (lgp) c.tf_vk_l0_ts(vk, tb + 2);
            const pc_gr: PcGdnRecur = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .gate_sig = @intFromBool(eng.mc.gate == .sigmoid), .norm_mid = @intFromBool(eng.norm_mid_bf16), .eps = eng.mc.eps };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_RECUR, ls.s_gdn_recur, &pc_gr, @sizeOf(PcGdnRecur), eng.VH, 1, 1);
            if (lgp) c.tf_vk_l0_ts(vk, tb + 3);
            eng.dispatchHereticAttnCol(ls, 1);
            if (lgp) c.tf_vk_l0_ts(vk, tb + 4);
            if (ls.ts_wout) eng.bodyRot(eng.s_body_rot_gdn_out, eng.VW, 2048, 1);
            eng.dispatchDenseM1Nb(ls.ts_wout, !ls.ts_wout, ls.s_wout, eng.D, eng.VW, 0, 0);
            const has_out = eng.dispatchLoraAttnOutANb(ls, 1, 0, false);
            c.tf_vk_l0_barrier(vk);
            if (lgp) c.tf_vk_l0_ts(vk, tb + 5);
            if (lgp) c.tf_vk_l0_ts(vk, tb + 6);
            if (has_out) eng.dispatchLoraAttnOutB(ls, 1, 0, false);
            if (lgp) c.tf_vk_l0_ts(vk, tb + 7);
            eng.dispatchHereticAttnProj(ls, 1, 0, false);
        } else {
            if (lgp) {
                c.tf_vk_l0_ts(vk, tb + 0);
                c.tf_vk_l0_ts(vk, tb + 1);
                c.tf_vk_l0_ts(vk, tb + 2);
                c.tf_vk_l0_ts(vk, tb + 3);
            }
            if (ls.ts_q or ls.ts_k or ls.ts_v) eng.bodyRot(eng.s_body_rot_mixed, eng.D, 2048, 1);
            eng.dispatchDenseM1Nb(ls.ts_q, false, ls.s_q, eng.NQ * 2 * eng.HD, eng.D, 0, 0);
            eng.dispatchDenseM1Nb(ls.ts_k, true, ls.s_k, eng.NKV * eng.HD, eng.D, eng.NQ * 2 * eng.HD, 0);
            eng.dispatchDenseM1Nb(ls.ts_v, true, ls.s_v, eng.NKV * eng.HD, eng.D, eng.NQ * 2 * eng.HD + eng.NKV * eng.HD, 0);
            c.tf_vk_l0_barrier(vk);
            const pc_qp: PcQsaPrep = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos = eng.pos, .eps = eng.mc.eps, .log2base = eng.log2_theta };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_PREP, ls.s_qsa_prep, &pc_qp, @sizeOf(PcQsaPrep), eng.NQ + eng.NKV, 1, 1);
            const pc_qa: PcQsaAttn = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .ntok = eng.pos + 1, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD))) };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_ATTN, ls.s_qsa_attn, &pc_qa, @sizeOf(PcQsaAttn), eng.NQ, 1, 1);
            eng.dispatchHereticAttnCol(ls, 1);
            if (lgp) c.tf_vk_l0_ts(vk, tb + 4);
            if (ls.ts_wout) eng.bodyRot(eng.s_body_rot_qsa_out, eng.NQ * eng.HD, 2048, 1);
            eng.dispatchDenseM1Nb(ls.ts_wout, !ls.ts_wout, ls.s_wout, eng.D, eng.NQ * eng.HD, 0, 0);
            const has_out = eng.dispatchLoraAttnOutANb(ls, 1, 0, false);
            c.tf_vk_l0_barrier(vk);
            if (lgp) c.tf_vk_l0_ts(vk, tb + 5);
            if (lgp) c.tf_vk_l0_ts(vk, tb + 6);
            if (has_out) eng.dispatchLoraAttnOutB(ls, 1, 0, false);
            if (lgp) c.tf_vk_l0_ts(vk, tb + 7);
            eng.dispatchHereticAttnProj(ls, 1, 0, false);
        }

        if (lgp) c.tf_vk_l0_ts(vk, tb + 8);
        eng.dispatchHcWbNormM1(ls.ts_mlp_down, ls.s_mlp_wbnorm, 1);
        if (lgp) c.tf_vk_l0_ts(vk, tb + 9);
        eng.dispatchDenseM1Nb(ls.ts_mlp_down, true, ls.s_mlp_down, eng.LR, eng.W, 0, 1);
        const pc_mi: PcBf16 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV, ls.s_mlp_inj, &pc_mi, @sizeOf(PcBf16), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        eng.dispatchHcUpM1(ls.ts_mlp_up, ls.s_mlp_up);

        const pc_rl: PcRouterLogits = .{ .k = eng.D, .experts = eng.NE };
        const r_wg: u32 = (eng.NE + 2) / 2;
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTER_LOGITS, ls.s_router_logits, &pc_rl, @sizeOf(PcRouterLogits), r_wg, 1, 1);
        if (do_spec and ls.s_pf_router_logits >= 0) {
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTER_LOGITS, ls.s_pf_router_logits, &pc_rl, @sizeOf(PcRouterLogits), r_wg, 1, 1);
        }
        c.tf_vk_l0_barrier(vk);
        const pc_tk: PcRouteTopk = .{ .experts = eng.NE, .topk = eng.TK, .norm_k = eng.TOPK_NORM_K, .keep = eng.keepOf(ls.layer_idx) };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_route_topk, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
    }

    // Routed + shared expert MLP and the hidden writeback for one token (s_moe_* read b_picks/b_slot_map).
    fn recordMoe(eng: *VkQwen4Engine, ls: LayerSets) void {
        if (ls.ts_sh_gua) eng.bodyRot(eng.s_body_rot_mixed, eng.D, 2048, 1);
        if (eng.ts_on) {
            eng.tsFillUnionSingle();
            eng.tsRecordUpSet(ls.layer_idx, false, eng.TK, 1, true, true);
            eng.dispatchSharedGuaBody(ls, 1, .m1, false);
        } else {
            if (eng.dispatchLoraShGuaANb(ls, 1, false)) {
                c.tf_vk_l0_barrier(eng.vk);
                if (loraTimingOn(eng)) lora_timing.extra_barriers += 1;
            }
            const pc_gus: PcMoeGus = .{ .slots = eng.TK, .n = eng.MI, .k = eng.D, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .up_w_off = eng.ec.gate_w, .up_s_off = eng.ec.gate_s, .half_slots = eng.ec.half_slots };
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_MOE_GATE_UP_SILU, eng.s_moe_gus, &pc_gus, @sizeOf(PcMoeGus), (eng.MI + 1) / 2, eng.TK, 1);
            eng.dispatchSharedGuaBody(ls, 1, .m1, false);
        }
        c.tf_vk_l0_barrier(eng.vk);
        if (eng.lora_gp_armed) c.tf_vk_l0_ts(eng.vk, 1);
        if (eng.ts_on) {
            eng.tsRecordDown(ls.layer_idx, eng.TK, 1);
        } else {
            eng.dispatchHereticMoeCol(ls.layer_idx, 1, false);
            const pc_md2: PcMoe = .{ .slots = eng.TK, .n = eng.D, .k = eng.MI, .repeat = 1, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .w_off = eng.ec.gate_w + eng.ec.up_w, .s_off = eng.ec.gate_s + eng.ec.up_s, .half_slots = eng.ec.half_slots };
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_MOE_NVFP4, eng.s_moe_down, &pc_md2, @sizeOf(PcMoe), (eng.D + 3) / 4, eng.TK, 1);
            eng.dispatchLoraShDownANb(ls, 1, false);
        }
        eng.dispatchShDownM1Nb(ls.ts_sh_down, ls.s_sh_down);
        c.tf_vk_l0_barrier(eng.vk);
        if (eng.lora_gp_armed) c.tf_vk_l0_ts(eng.vk, 2);
        eng.dispatchLoraShDownB(ls, 1, false, true);
        if (eng.lora_gp_armed) c.tf_vk_l0_ts(eng.vk, 3);
        eng.dispatchMoeCombine(ls.layer_idx, 1, false);
        const pc_wb: PcWb = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1 };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_WRITEBACK, eng.s_wb, &pc_wb, @sizeOf(PcWb), eng.D / 128, eng.S, 1);
        if (eng.lora_gp_armed) c.tf_vk_l0_ts(eng.vk, 4);
    }

    const PcHereticAttn = extern struct { hidden: u32, rank: u32, u_off: u32, tok_off: u32, alpha: f32 };
    const PcHereticMoeComb = extern struct { hidden: u32, topk: u32, rank: u32, wt_stride: u32, pick_stride: u32, u_off: u32, ra_off: u32, scale: f32 };
    const PcHereticCol = extern struct { dim: u32, topk: u32, pick_stride: u32, scale_off: u32, mode: u32 };

    inline fn hasHereticMoeCol(eng: *const VkQwen4Engine) bool {
        const hs = eng.heretic_state orelse return false;
        return hs.pack.hdr.hasMoeColScale();
    }

    inline fn hasHereticMoeColForLayer(eng: *const VkQwen4Engine, layer_idx: usize) bool {
        const hs = eng.heretic_state orelse return false;
        return hs.pack.hdr.hasMoeColScale() and hs.pack.layerFor(layer_idx) != null;
    }

    inline fn hasHereticAttnColForLayer(eng: *const VkQwen4Engine, layer_idx: usize) bool {
        const hs = eng.heretic_state orelse return false;
        return hs.pack.hdr.hasAttnColScale() and hs.pack.layerFor(layer_idx) != null;
    }

    inline fn hasHereticAttnProjForLayer(eng: *const VkQwen4Engine, layer_idx: usize) bool {
        const hs = eng.heretic_state orelse return false;
        const lo = hs.pack.layerFor(layer_idx) orelse return false;
        return (lo.alpha_attn * hs.scale != 0.0) and hs.s_attn_proj >= 0;
    }

    fn dispatchHereticAttnCol(eng: *VkQwen4Engine, ls: LayerSets, n_tok: u32) void {
        const hs = &(eng.heretic_state orelse return);
        if (!hs.pack.hdr.hasAttnColScale()) return;
        const lo = hs.pack.layerFor(ls.layer_idx) orelse return;
        const dim: u32 = if (ls.is_linear) eng.VW else eng.NQ * eng.HD;
        const set_id: i32 = if (ls.is_linear) hs.s_gdn_col else hs.s_qsa_col;
        if (set_id < 0 or lo.attn_in_dim != dim) return;
        const pc: PcHereticCol = .{ .dim = dim, .topk = 1, .pick_stride = 0, .scale_off = lo.attn_col_off, .mode = 0 };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HERETIC_COL_SCALE, set_id, &pc, @sizeOf(PcHereticCol), ((dim >> 1) + 127) / 128, n_tok, 1);
    }

    fn applyHereticHmxAttnColCpu(eng: *VkQwen4Engine, ls: LayerSets, a_ptr: [*]u16, m: u32, out_k: u32) void {
        const hs = &(eng.heretic_state orelse return);
        if (!hs.pack.hdr.hasAttnColScale()) return;
        const lo = hs.pack.layerFor(ls.layer_idx) orelse return;
        if (lo.attn_in_dim != out_k) return;
        const sc = hs.pack.attn_col_scales[lo.attn_col_off..][0..out_k];
        for (0..m) |t| {
            const row = a_ptr[t * out_k ..][0..out_k];
            for (0..out_k) |d| {
                row[d] = heretic.f32ToBf16(heretic.bf16ToF32(row[d]) * heretic.f16ToF32(sc[d]));
            }
        }
    }

    fn dispatchHereticAttnProj(eng: *VkQwen4Engine, ls: LayerSets, n_tok: u32, tok_off: u32, use_hmx: bool) void {
        const hs = &(eng.heretic_state orelse return);
        const lo = hs.pack.layerFor(ls.layer_idx) orelse return;
        const alpha = lo.alpha_attn * hs.scale;
        if (alpha == 0.0) return;
        const set_id = if (use_hmx) hs.s_hmx_attn_proj else hs.s_attn_proj;
        if (set_id < 0) return;
        const pc: PcHereticAttn = .{
            .hidden = eng.D,
            .rank = hs.pack.hdr.rank,
            .u_off = lo.u_off,
            .tok_off = tok_off,
            .alpha = alpha,
        };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HERETIC_ATTN_PROJ, set_id, &pc, @sizeOf(PcHereticAttn), n_tok, 1, 1);
    }

    fn dispatchHereticAttnProjInd(eng: *VkQwen4Engine, ls: LayerSets, ibuf: i32, ind_off: u64) void {
        const hs = &(eng.heretic_state orelse return);
        const lo = hs.pack.layerFor(ls.layer_idx) orelse return;
        const alpha = lo.alpha_attn * hs.scale;
        if (alpha == 0.0) return;
        if (hs.s_attn_proj < 0) return;
        const pc: PcHereticAttn = .{
            .hidden = eng.D,
            .rank = hs.pack.hdr.rank,
            .u_off = lo.u_off,
            .tok_off = 0,
            .alpha = alpha,
        };
        c.tf_vk_l0_dispatch_ind(eng.vk, c.VK_PIPE_HERETIC_ATTN_PROJ, hs.s_attn_proj, &pc, @sizeOf(PcHereticAttn), ibuf, ind_off);
    }

    fn dispatchHereticMoeCol(eng: *VkQwen4Engine, layer_idx: u32, n_tok: u32, is_ts_f32: bool) void {
        const hs = &(eng.heretic_state orelse return);
        if (!hs.pack.hdr.hasMoeColScale()) return;
        const lo = hs.pack.layerFor(layer_idx) orelse return;
        if (lo.moe_ff_dim != eng.MI) return;
        const set_id = if (is_ts_f32) hs.s_moe_ts_col else hs.s_moe_act_col;
        if (set_id < 0) return;
        const pstride: u32 = if (n_tok > 1) PICKS_STRIDE_B / 4 else 0;
        const pc: PcHereticCol = .{
            .dim = eng.MI,
            .topk = eng.TK,
            .pick_stride = pstride,
            .scale_off = lo.moe_col_off,
            .mode = if (is_ts_f32) 1 else 2,
        };
        const gx: u32 = if (is_ts_f32) (eng.MI + 127) / 128 else ((eng.MI >> 1) + 127) / 128;
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HERETIC_COL_SCALE, set_id, &pc, @sizeOf(PcHereticCol), gx, n_tok * eng.TK, 1);
    }

    const PcLoraA = extern struct {
        k: u32,
        rank: u32,
        a_off: u32,
        h_off: u32,
        x_stride: u32,
        n_tok: u32,
        tok_off: u32,
        scale: f32,
    };
    const PcLoraAPair = extern struct {
        k: u32,
        rank0: u32,
        rank1: u32,
        a_off0: u32,
        a_off1: u32,
        h_off0: u32,
        h_off1: u32,
        x_stride: u32,
        n_tok: u32,
        tok_off: u32,
        scale: f32,
    };
    const PcLoraBAdd = extern struct {
        out_dim: u32,
        rank: u32,
        b_off: u32,
        h_off: u32,
        y_off: u32,
        y_stride: u32,
        n_tok: u32,
        tok_off: u32,
    };
    const PcShGuaLora = extern struct {
        n: u32,
        k: u32,
        n_tok: u32,
        ranks: u32,
        bg_off: u32,
        bu_off: u32,
        hg_off: u32,
        hu_off: u32,
    };
    const PcQ4M2Lora = extern struct {
        n: u32,
        k: u32,
        out_off: u32,
        act: u32,
        streams: u32,
        y_stride: u32,
        rank: u32,
        b_off: u32,
        h_off: u32,
        lora_y0: u32,
        lora_y1: u32,
    };
    const PcWbNormM2Lora = extern struct {
        hidden: u32,
        streams: u32,
        do_wb: u32,
        round_hf: u32,
        eps: f32,
        inj_stride: u32,
        tok_off: u32 = 0,
        rank: u32,
        b_off: u32,
        h_off: u32,
    };
    const PcGdnRecurM2Lora = extern struct {
        keys: u32,
        values: u32,
        gate_sig: u32,
        norm_mid: u32,
        eps: f32,
        cur_bank: u32,
        x_stride: u32,
        has_pending: u32,
        lora_rank: u32,
        lora_b_off: u32,
        lora_h_off: u32,
    };
    const ShGuaMode = enum { m1, m2, spec, mb };

    inline fn hasLoraShDown(eng: *const VkQwen4Engine, layer_idx: usize) bool {
        if (layer_idx >= eng.mc.layers) return false;
        const lst = &(eng.lora_state orelse return false);
        return lst.adapter.layer(layer_idx).get(.sh_down) != null;
    }

    inline fn hasLoraShGua(eng: *const VkQwen4Engine, layer_idx: usize) bool {
        if (layer_idx >= eng.mc.layers) return false;
        const lst = &(eng.lora_state orelse return false);
        return lst.adapter.layer(layer_idx).hasSharedGateOrUp();
    }

    inline fn hasLoraInProjZ(eng: *const VkQwen4Engine, ls: LayerSets) bool {
        if (!ls.is_linear) return false;
        const lst = &(eng.lora_state orelse return false);
        return lst.adapter.layer(ls.layer_idx).get(.lin_in_proj_z) != null;
    }

    inline fn getLoraAttnOutSlot(eng: *const VkQwen4Engine, ls: LayerSets) ?lora.ModuleSlot {
        const lst = &(eng.lora_state orelse return null);
        const kind: lora.ModuleKind = if (ls.is_linear) .lin_out_proj else .self_o_proj;
        return lst.adapter.layer(ls.layer_idx).get(kind);
    }

    inline fn canFuseLoraWbnormM2(eng: *const VkQwen4Engine, ls: LayerSets) bool {
        return eng.getLoraAttnOutSlot(ls) != null and ls.s_mlp_wbnorm_m2_lora >= 0 and !eng.hasHereticAttnProjForLayer(ls.layer_idx);
    }

    fn dispatchLoraInProjZANb(eng: *VkQwen4Engine, ls: LayerSets, n_tok: u32, tok_off: u32, use_mb: bool) bool {
        const lst = &(eng.lora_state orelse return false);
        if (!ls.is_linear) return false;
        const slot = lst.adapter.layer(ls.layer_idx).get(.lin_in_proj_z) orelse return false;
        const set_a = if (use_mb) lst.s_a_hmx_mixed else lst.s_a_mixed;
        if (set_a < 0) return false;
        const gy: u32 = (n_tok + 3) / 4;
        const pc_a: PcLoraA = .{
            .k = eng.D,
            .rank = slot.rank,
            .a_off = slot.a_off,
            .h_off = 0,
            .x_stride = eng.D,
            .n_tok = n_tok,
            .tok_off = tok_off,
            .scale = lst.adapter.scale,
        };
        c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_LORA_A, set_a, &pc_a, @sizeOf(PcLoraA), slot.rank, gy, 1);
        if (loraTimingOn(eng) and !use_mb) lora_timing.disp_a += 1;
        return true;
    }

    fn dispatchLoraInProjZBNb(eng: *VkQwen4Engine, ls: LayerSets, n_tok: u32, tok_off: u32, use_mb: bool) bool {
        const lst = &(eng.lora_state orelse return false);
        if (!ls.is_linear) return false;
        const slot = lst.adapter.layer(ls.layer_idx).get(.lin_in_proj_z) orelse return false;
        const set_b = if (use_mb) lst.s_b_hmx_gdn_in else lst.s_b_gdn_in;
        if (set_b < 0) return false;
        const gy: u32 = (n_tok + 3) / 4;
        const pc_b: PcLoraBAdd = .{
            .out_dim = eng.VW,
            .rank = slot.rank,
            .b_off = slot.b_off,
            .h_off = 0,
            .y_off = eng.CH,
            .y_stride = eng.PW_STRIDE,
            .n_tok = n_tok,
            .tok_off = tok_off,
        };
        c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_LORA_B_ADD, set_b, &pc_b, @sizeOf(PcLoraBAdd), (eng.VW + 63) / 64, gy, 1);
        if (loraTimingOn(eng) and !use_mb) lora_timing.disp_b += 1;
        return true;
    }

    fn dispatchLoraInProjZ(eng: *VkQwen4Engine, ls: LayerSets, n_tok: u32, tok_off: u32, use_mb: bool) void {
        if (!eng.dispatchLoraInProjZANb(ls, n_tok, tok_off, use_mb)) return;
        c.tf_vk_l0_barrier(eng.vk);
        _ = eng.dispatchLoraInProjZBNb(ls, n_tok, tok_off, use_mb);
        c.tf_vk_l0_barrier(eng.vk);
        if (loraTimingOn(eng) and !use_mb) lora_timing.extra_barriers += 2;
    }

    fn dispatchLoraInProjZAIndNb(eng: *VkQwen4Engine, ls: LayerSets, ibuf: i32, sb: u64) void {
        const lst = &(eng.lora_state orelse return);
        if (!ls.is_linear) return;
        const slot = lst.adapter.layer(ls.layer_idx).get(.lin_in_proj_z) orelse return;
        if (lst.s_a_mixed < 0) return;
        const pc_a: PcLoraA = .{
            .k = eng.D,
            .rank = slot.rank,
            .a_off = slot.a_off,
            .h_off = 0,
            .x_stride = eng.D,
            .n_tok = 2,
            .tok_off = 0,
            .scale = lst.adapter.scale,
        };
        c.tf_vk_l0_dispatch_ind_nb(eng.vk, c.VK_PIPE_LORA_A, lst.s_a_mixed, &pc_a, @sizeOf(PcLoraA), ibuf, sb + 26 * 16);
    }

    fn dispatchGdnRecurM2(eng: *VkQwen4Engine, ls: LayerSets, commit_both: bool) void {
        const vk = eng.vk;
        if (eng.lora_state) |*lst| {
            if (ls.s_gdn_recur_m2_lora >= 0) {
                if (lst.adapter.layer(ls.layer_idx).get(.lin_in_proj_z)) |slot| {
                    const pc_grl: PcGdnRecurM2Lora = .{
                        .keys = @intCast(eng.mc.key_heads),
                        .values = eng.VH,
                        .gate_sig = @intFromBool(eng.mc.gate == .sigmoid),
                        .norm_mid = @intFromBool(eng.norm_mid_bf16),
                        .eps = eng.mc.eps,
                        .cur_bank = @intFromBool(commit_both),
                        .x_stride = eng.PW_STRIDE,
                        .has_pending = @intFromBool(eng.gdn_pending),
                        .lora_rank = slot.rank,
                        .lora_b_off = slot.b_off,
                        .lora_h_off = 0,
                    };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_RECUR_M2_LORA, ls.s_gdn_recur_m2_lora, &pc_grl, @sizeOf(PcGdnRecurM2Lora), eng.VH, 1, 1);
                    if (loraTimingOn(eng)) lora_timing.fused_b += 1;
                    return;
                }
            }
        }
        const pc_gr: PcGdnRecurM2 = .{
            .keys = @intCast(eng.mc.key_heads),
            .values = eng.VH,
            .gate_sig = @intFromBool(eng.mc.gate == .sigmoid),
            .norm_mid = @intFromBool(eng.norm_mid_bf16),
            .eps = eng.mc.eps,
            .cur_bank = @intFromBool(commit_both),
            .x_stride = eng.PW_STRIDE,
            .has_pending = @intFromBool(eng.gdn_pending),
        };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_RECUR_M2, ls.s_gdn_recur, &pc_gr, @sizeOf(PcGdnRecurM2), eng.VH, 1, 1);
    }

    fn dispatchGdnRecurM2Ind(eng: *VkQwen4Engine, ls: LayerSets, ibuf: i32, sb: u64) void {
        const vk = eng.vk;
        if (eng.lora_state) |*lst| {
            if (ls.s_gdn_recur_m2_lora >= 0) {
                if (lst.adapter.layer(ls.layer_idx).get(.lin_in_proj_z)) |slot| {
                    const pc_grl: PcGdnRecurM2Lora = .{
                        .keys = @intCast(eng.mc.key_heads),
                        .values = eng.VH,
                        .gate_sig = @intFromBool(eng.mc.gate == .sigmoid),
                        .norm_mid = @intFromBool(eng.norm_mid_bf16),
                        .eps = eng.mc.eps,
                        .cur_bank = 0,
                        .x_stride = eng.PW_STRIDE,
                        .has_pending = @intFromBool(eng.gdn_pending),
                        .lora_rank = slot.rank,
                        .lora_b_off = slot.b_off,
                        .lora_h_off = 0,
                    };
                    c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_GDN_RECUR_M2_LORA, ls.s_gdn_recur_m2_lora, &pc_grl, @sizeOf(PcGdnRecurM2Lora), ibuf, sb + 13 * 16);
                    return;
                }
            }
        }
        const pc_gr: PcGdnRecurM2 = .{
            .keys = @intCast(eng.mc.key_heads),
            .values = eng.VH,
            .gate_sig = @intFromBool(eng.mc.gate == .sigmoid),
            .norm_mid = @intFromBool(eng.norm_mid_bf16),
            .eps = eng.mc.eps,
            .cur_bank = 0,
            .x_stride = eng.PW_STRIDE,
            .has_pending = @intFromBool(eng.gdn_pending),
        };
        c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_GDN_RECUR_M2, ls.s_gdn_recur, &pc_gr, @sizeOf(PcGdnRecurM2), ibuf, sb + 13 * 16);
    }

    fn dispatchLoraAttnOutANb(eng: *VkQwen4Engine, ls: LayerSets, n_tok: u32, tok_off: u32, use_mb: bool) bool {
        const lst = &(eng.lora_state orelse return false);
        const kind: lora.ModuleKind = if (ls.is_linear) .lin_out_proj else .self_o_proj;
        const slot = lst.adapter.layer(ls.layer_idx).get(kind) orelse return false;
        const in_dim: u32 = if (ls.is_linear) eng.VW else eng.NQ * eng.HD;
        const set_a = if (use_mb) lst.s_a_hmx_attn_out else (if (ls.is_linear) lst.s_a_gdn_out else lst.s_a_qsa_out);
        if (set_a < 0) return false;
        const gy: u32 = (n_tok + 3) / 4;
        const pc_a: PcLoraA = .{
            .k = in_dim,
            .rank = slot.rank,
            .a_off = slot.a_off,
            .h_off = 0,
            .x_stride = in_dim,
            .n_tok = n_tok,
            .tok_off = tok_off,
            .scale = lst.adapter.scale,
        };
        c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_LORA_A, set_a, &pc_a, @sizeOf(PcLoraA), slot.rank, gy, 1);
        if (loraTimingOn(eng) and !use_mb) lora_timing.disp_a += 1;
        return true;
    }

    fn dispatchLoraAttnOutB(eng: *VkQwen4Engine, ls: LayerSets, n_tok: u32, tok_off: u32, use_mb: bool) void {
        const lst = &(eng.lora_state orelse return);
        const kind: lora.ModuleKind = if (ls.is_linear) .lin_out_proj else .self_o_proj;
        const slot = lst.adapter.layer(ls.layer_idx).get(kind) orelse return;
        const set_b = if (use_mb) lst.s_b_hmx_branch else lst.s_b_branch;
        if (set_b < 0) return;
        const gy: u32 = (n_tok + 3) / 4;
        const pc_b: PcLoraBAdd = .{
            .out_dim = eng.D,
            .rank = slot.rank,
            .b_off = slot.b_off,
            .h_off = 0,
            .y_off = 0,
            .y_stride = eng.D,
            .n_tok = n_tok,
            .tok_off = tok_off,
        };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_LORA_B_ADD, set_b, &pc_b, @sizeOf(PcLoraBAdd), (eng.D + 63) / 64, gy, 1);
        if (loraTimingOn(eng) and !use_mb) {
            lora_timing.disp_b += 1;
            lora_timing.extra_barriers += 1;
        }
    }

    fn dispatchLoraAttnOut(eng: *VkQwen4Engine, ls: LayerSets, n_tok: u32, tok_off: u32, use_mb: bool) void {
        if (!eng.dispatchLoraAttnOutANb(ls, n_tok, tok_off, use_mb)) return;
        c.tf_vk_l0_barrier(eng.vk);
        if (loraTimingOn(eng) and !use_mb) lora_timing.extra_barriers += 1;
        eng.dispatchLoraAttnOutB(ls, n_tok, tok_off, use_mb);
    }

    fn dispatchLoraAttnOutAIndNb(eng: *VkQwen4Engine, ls: LayerSets, ibuf: i32, sb: u64) void {
        const lst = &(eng.lora_state orelse return);
        const kind: lora.ModuleKind = if (ls.is_linear) .lin_out_proj else .self_o_proj;
        const slot = lst.adapter.layer(ls.layer_idx).get(kind) orelse return;
        const in_dim: u32 = if (ls.is_linear) eng.VW else eng.NQ * eng.HD;
        const set_a = if (ls.is_linear) lst.s_a_gdn_out else lst.s_a_qsa_out;
        if (set_a < 0) return;
        const pc_a: PcLoraA = .{
            .k = in_dim,
            .rank = slot.rank,
            .a_off = slot.a_off,
            .h_off = 0,
            .x_stride = in_dim,
            .n_tok = 2,
            .tok_off = 0,
            .scale = lst.adapter.scale,
        };
        c.tf_vk_l0_dispatch_ind_nb(eng.vk, c.VK_PIPE_LORA_A, set_a, &pc_a, @sizeOf(PcLoraA), ibuf, sb + 26 * 16);
    }

    fn dispatchLoraAttnOutBInd(eng: *VkQwen4Engine, ls: LayerSets, ibuf: i32, sb: u64) void {
        const lst = &(eng.lora_state orelse return);
        const kind: lora.ModuleKind = if (ls.is_linear) .lin_out_proj else .self_o_proj;
        const slot = lst.adapter.layer(ls.layer_idx).get(kind) orelse return;
        if (lst.s_b_branch < 0) return;
        const pc_b: PcLoraBAdd = .{
            .out_dim = eng.D,
            .rank = slot.rank,
            .b_off = slot.b_off,
            .h_off = 0,
            .y_off = 0,
            .y_stride = eng.D,
            .n_tok = 2,
            .tok_off = 0,
        };
        c.tf_vk_l0_dispatch_ind(eng.vk, c.VK_PIPE_LORA_B_ADD, lst.s_b_branch, &pc_b, @sizeOf(PcLoraBAdd), ibuf, sb + 28 * 16);
    }

    fn dispatchMlpWbNormM2(eng: *VkQwen4Engine, ls: LayerSets, n_tok: u32, fuse_lora: bool) void {
        const vk = eng.vk;
        if (fuse_lora) {
            if (eng.getLoraAttnOutSlot(ls)) |slot| {
                if (ls.s_mlp_wbnorm_m2_lora >= 0) {
                    const pc_mnl: PcWbNormM2Lora = .{
                        .hidden = eng.D,
                        .streams = eng.S,
                        .do_wb = 1,
                        .round_hf = 1,
                        .eps = eng.mc.eps,
                        .inj_stride = INJ_STRIDE_B / 2,
                        .tok_off = 0,
                        .rank = slot.rank,
                        .b_off = slot.b_off,
                        .h_off = 0,
                    };
                    const p_wbnl: u32 = if (ls.ts_mlp_down) c.VK_PIPE_HC_WB_NORM_ROT_LORA else c.VK_PIPE_HC_WB_NORM_M2_LORA;
                    c.tf_vk_l0_dispatch(vk, p_wbnl, ls.s_mlp_wbnorm_m2_lora, &pc_mnl, @sizeOf(PcWbNormM2Lora), eng.S, n_tok, 1);
                    if (loraTimingOn(eng)) lora_timing.fused_b += 1;
                    return;
                }
            }
        }
        const pc_mn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(vk, if (ls.ts_mlp_down) c.VK_PIPE_HC_WB_NORM_ROT else c.VK_PIPE_HC_WB_NORM_M2, ls.s_mlp_wbnorm, &pc_mn, @sizeOf(PcWbNormM2), eng.S, n_tok, 1);
    }

    fn dispatchMlpWbNormM2Ind(eng: *VkQwen4Engine, ls: LayerSets, ibuf: i32, sb: u64, fuse_lora: bool) void {
        const vk = eng.vk;
        if (fuse_lora) {
            if (eng.getLoraAttnOutSlot(ls)) |slot| {
                if (ls.s_mlp_wbnorm_m2_lora >= 0) {
                    const pc_mnl: PcWbNormM2Lora = .{
                        .hidden = eng.D,
                        .streams = eng.S,
                        .do_wb = 1,
                        .round_hf = 1,
                        .eps = eng.mc.eps,
                        .inj_stride = INJ_STRIDE_B / 2,
                        .tok_off = 0,
                        .rank = slot.rank,
                        .b_off = slot.b_off,
                        .h_off = 0,
                    };
                    const p_wbnl: u32 = if (ls.ts_mlp_down) c.VK_PIPE_HC_WB_NORM_ROT_LORA else c.VK_PIPE_HC_WB_NORM_M2_LORA;
                    c.tf_vk_l0_dispatch_ind(vk, p_wbnl, ls.s_mlp_wbnorm_m2_lora, &pc_mnl, @sizeOf(PcWbNormM2Lora), ibuf, sb + 7 * 16);
                    return;
                }
            }
        }
        const pc_mn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch_ind(vk, if (ls.ts_mlp_down) c.VK_PIPE_HC_WB_NORM_ROT else c.VK_PIPE_HC_WB_NORM_M2, ls.s_mlp_wbnorm, &pc_mn, @sizeOf(PcWbNormM2), ibuf, sb + 7 * 16);
    }

    /// Dispatch batched LoRA A for shared_expert gate_proj + up_proj in 1 dispatch (`lora_a_pair`), NO barrier.
    fn dispatchLoraShGuaANb(eng: *VkQwen4Engine, ls: LayerSets, n_tok: u32, use_mb: bool) bool {
        const lst = &(eng.lora_state orelse return false);
        const lm = lst.adapter.layer(ls.layer_idx);
        if (!lm.hasSharedGateOrUp()) return false;
        const g_slot = lm.get(.sh_gate);
        const u_slot = lm.get(.sh_up);
        const gy: u32 = (n_tok + 3) / 4;
        const set_pair = if (use_mb) lst.s_a_pair_mlp_mixed_mb else lst.s_a_pair_mixed;
        if (g_slot != null and u_slot != null and set_pair >= 0) {
            const gs = g_slot.?;
            const us = u_slot.?;
            const pc_ap: PcLoraAPair = .{
                .k = eng.D,
                .rank0 = gs.rank,
                .rank1 = us.rank,
                .a_off0 = gs.a_off,
                .a_off1 = us.a_off,
                .h_off0 = 0,
                .h_off1 = lst.h_half_stride,
                .x_stride = eng.D,
                .n_tok = n_tok,
                .tok_off = 0,
                .scale = lst.adapter.scale,
            };
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_LORA_A_PAIR, set_pair, &pc_ap, @sizeOf(PcLoraAPair), @max(gs.rank, us.rank), gy, 2);
            if (loraTimingOn(eng) and !use_mb) lora_timing.disp_a += 1;
            return true;
        }
        const set_a = if (use_mb) lst.s_a_mlp_mixed_mb else lst.s_a_mixed;
        if (set_a < 0) return false;
        if (g_slot) |gs| {
            const pc_ag: PcLoraA = .{ .k = eng.D, .rank = gs.rank, .a_off = gs.a_off, .h_off = 0, .x_stride = eng.D, .n_tok = n_tok, .tok_off = 0, .scale = lst.adapter.scale };
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_LORA_A, set_a, &pc_ag, @sizeOf(PcLoraA), gs.rank, gy, 1);
            if (loraTimingOn(eng) and !use_mb) lora_timing.disp_a += 1;
        }
        if (u_slot) |us| {
            const pc_au: PcLoraA = .{ .k = eng.D, .rank = us.rank, .a_off = us.a_off, .h_off = lst.h_half_stride, .x_stride = eng.D, .n_tok = n_tok, .tok_off = 0, .scale = lst.adapter.scale };
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_LORA_A, set_a, &pc_au, @sizeOf(PcLoraA), us.rank, gy, 1);
            if (loraTimingOn(eng) and !use_mb) lora_timing.disp_a += 1;
        }
        return true;
    }

    /// Dispatch shared_expert gate+up+SwiGLU kernel (assumes `dispatchLoraShGuaANb` + barrier already ran when LoRA is present!).
    fn dispatchSharedGuaBody(eng: *VkQwen4Engine, ls: LayerSets, n_tok: u32, mode: ShGuaMode, barrier_after: bool) void {
        const vk = eng.vk;
        if (eng.lora_state) |*lst| {
            const lm = lst.adapter.layer(ls.layer_idx);
            if (lm.hasSharedGateOrUp()) {
                const use_mb = (mode == .mb);
                const g_slot = lm.get(.sh_gate);
                const u_slot = lm.get(.sh_up);
                const rg: u32 = if (g_slot) |gs| gs.rank else 0;
                const ru: u32 = if (u_slot) |us| us.rank else 0;
                const pc_sgl: PcShGuaLora = .{
                    .n = eng.MI,
                    .k = eng.D,
                    .n_tok = n_tok,
                    .ranks = rg | (ru << 16),
                    .bg_off = if (g_slot) |gs| gs.b_off else lora.ABSENT_OFF,
                    .bu_off = if (u_slot) |us| us.b_off else lora.ABSENT_OFF,
                    .hg_off = 0,
                    .hu_off = lst.h_half_stride,
                };
                if (!use_mb and n_tok == 2 and ls.s_sh_gua_m2_lora >= 0) {
                    if (ls.ts_sh_gua) {
                        const gx: u32 = (eng.MI + 3) / 4;
                        const p_sgl: u32 = eng.p953ShGuaM2LoraPipe();
                        if (barrier_after)
                            c.tf_vk_l0_dispatch(vk, p_sgl, ls.s_sh_gua_m2_lora, &pc_sgl, @sizeOf(PcShGuaLora), gx, 1, 1)
                        else
                            c.tf_vk_l0_dispatch_nb(vk, p_sgl, ls.s_sh_gua_m2_lora, &pc_sgl, @sizeOf(PcShGuaLora), gx, 1, 1);
                        if (loraTimingOn(eng)) lora_timing.fused_b += 1;
                        return;
                    } else if (eng.q4_mode) {
                        const gx: u32 = (eng.MI + 7) / 8;
                        if (barrier_after)
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_SHARED_GUA_Q4_M2_LORA, ls.s_sh_gua_m2_lora, &pc_sgl, @sizeOf(PcShGuaLora), gx, 1, 1)
                        else
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_SHARED_GUA_Q4_M2_LORA, ls.s_sh_gua_m2_lora, &pc_sgl, @sizeOf(PcShGuaLora), gx, 1, 1);
                        if (loraTimingOn(eng)) lora_timing.fused_b += 1;
                        return;
                    }
                }
                const set_gua = if (use_mb) ls.s_sh_gua_lora_mb else ls.s_sh_gua_lora;
                const pipe = if (ls.ts_sh_gua)
                    c.VK_PIPE_SHARED_GUA_P953_LORA
                else if (eng.q4_mode)
                    c.VK_PIPE_SHARED_GUA_Q4_LORA
                else
                    c.VK_PIPE_SHARED_GUA_LORA;
                const gx: u32 = if (ls.ts_sh_gua)
                    (eng.MI + 1) / 2
                else if (eng.q4_mode)
                    (eng.MI + 3) / 4
                else
                    (eng.MI + 7) / 8;
                const g_y: u32 = if (ls.ts_sh_gua or eng.q4_mode) (n_tok + 3) / 4 else n_tok;
                if (barrier_after)
                    c.tf_vk_l0_dispatch(vk, pipe, set_gua, &pc_sgl, @sizeOf(PcShGuaLora), gx, g_y, 1)
                else
                    c.tf_vk_l0_dispatch_nb(vk, pipe, set_gua, &pc_sgl, @sizeOf(PcShGuaLora), gx, g_y, 1);
                if (loraTimingOn(eng) and !use_mb) lora_timing.fused_b += 1;
                return;
            }
        }
        switch (mode) {
            .m1 => {
                eng.dispatchShGuaM1Nb(ls);
                if (barrier_after) c.tf_vk_l0_barrier(vk);
            },
            .m2 => {
                eng.dispatchShGuaM2Nb(ls);
                if (barrier_after) c.tf_vk_l0_barrier(vk);
            },
            .spec => {
                eng.dispatchShGuaMbNb(ls.ts_sh_gua, ls.s_sh_gua, n_tok);
                if (barrier_after) c.tf_vk_l0_barrier(vk);
            },
            .mb => {
                eng.dispatchShGuaMbNb(ls.ts_sh_gua, ls.s_sh_gua_mb, n_tok);
                if (barrier_after) c.tf_vk_l0_barrier(vk);
            },
        }
    }

    fn dispatchSharedGua(eng: *VkQwen4Engine, ls: LayerSets, n_tok: u32, mode: ShGuaMode, barrier_after: bool) void {
        const use_mb = (mode == .mb);
        if (eng.dispatchLoraShGuaANb(ls, n_tok, use_mb)) {
            c.tf_vk_l0_barrier(eng.vk);
            if (loraTimingOn(eng) and !use_mb) lora_timing.extra_barriers += 1;
        }
        eng.dispatchSharedGuaBody(ls, n_tok, mode, barrier_after);
    }

    fn dispatchLoraShGuaAIndNb(eng: *VkQwen4Engine, ls: LayerSets, ibuf: i32, sb: u64) void {
        const lst = &(eng.lora_state orelse return);
        const lm = lst.adapter.layer(ls.layer_idx);
        if (!lm.hasSharedGateOrUp()) return;
        const g_slot = lm.get(.sh_gate);
        const u_slot = lm.get(.sh_up);
        if (g_slot != null and u_slot != null and lst.s_a_pair_mixed >= 0) {
            const gs = g_slot.?;
            const us = u_slot.?;
            const pc_ap: PcLoraAPair = .{
                .k = eng.D,
                .rank0 = gs.rank,
                .rank1 = us.rank,
                .a_off0 = gs.a_off,
                .a_off1 = us.a_off,
                .h_off0 = 0,
                .h_off1 = lst.h_half_stride,
                .x_stride = eng.D,
                .n_tok = 2,
                .tok_off = 0,
                .scale = lst.adapter.scale,
            };
            c.tf_vk_l0_dispatch_ind_nb(eng.vk, c.VK_PIPE_LORA_A_PAIR, lst.s_a_pair_mixed, &pc_ap, @sizeOf(PcLoraAPair), ibuf, sb + 30 * 16);
            return;
        }
        if (g_slot) |gs| {
            const pc_ag: PcLoraA = .{ .k = eng.D, .rank = gs.rank, .a_off = gs.a_off, .h_off = 0, .x_stride = eng.D, .n_tok = 2, .tok_off = 0, .scale = lst.adapter.scale };
            c.tf_vk_l0_dispatch_ind_nb(eng.vk, c.VK_PIPE_LORA_A, lst.s_a_mixed, &pc_ag, @sizeOf(PcLoraA), ibuf, sb + 26 * 16);
        }
        if (u_slot) |us| {
            const pc_au: PcLoraA = .{ .k = eng.D, .rank = us.rank, .a_off = us.a_off, .h_off = lst.h_half_stride, .x_stride = eng.D, .n_tok = 2, .tok_off = 0, .scale = lst.adapter.scale };
            c.tf_vk_l0_dispatch_ind_nb(eng.vk, c.VK_PIPE_LORA_A, lst.s_a_mixed, &pc_au, @sizeOf(PcLoraA), ibuf, sb + 26 * 16);
        }
    }

    fn dispatchSharedGuaIndNb(eng: *VkQwen4Engine, ls: LayerSets, ibuf: i32, sb: u64) void {
        if (eng.lora_state) |*lst| {
            const lm = lst.adapter.layer(ls.layer_idx);
            if (lm.hasSharedGateOrUp()) {
                const g_slot = lm.get(.sh_gate);
                const u_slot = lm.get(.sh_up);
                const rg: u32 = if (g_slot) |gs| gs.rank else 0;
                const ru: u32 = if (u_slot) |us| us.rank else 0;
                const pc_sgl: PcShGuaLora = .{
                    .n = eng.MI,
                    .k = eng.D,
                    .n_tok = 2,
                    .ranks = rg | (ru << 16),
                    .bg_off = if (g_slot) |gs| gs.b_off else lora.ABSENT_OFF,
                    .bu_off = if (u_slot) |us| us.b_off else lora.ABSENT_OFF,
                    .hg_off = 0,
                    .hu_off = lst.h_half_stride,
                };
                if (ls.ts_sh_gua) {
                    c.tf_vk_l0_dispatch_ind_nb(eng.vk, eng.p953ShGuaM2LoraPipe(), ls.s_sh_gua_m2_lora, &pc_sgl, @sizeOf(PcShGuaLora), ibuf, sb + 27 * 16);
                    return;
                }
                if (ls.s_sh_gua_m2_lora >= 0) {
                    c.tf_vk_l0_dispatch_ind_nb(eng.vk, c.VK_PIPE_SHARED_GUA_Q4_M2_LORA, ls.s_sh_gua_m2_lora, &pc_sgl, @sizeOf(PcShGuaLora), ibuf, sb + 27 * 16);
                    return;
                }
                c.tf_vk_l0_dispatch_ind_nb(eng.vk, c.VK_PIPE_SHARED_GUA_Q4_LORA, ls.s_sh_gua_lora, &pc_sgl, @sizeOf(PcShGuaLora), ibuf, sb + 27 * 16);
                return;
            }
        }
        const pc_sg: PcShGua = .{ .n = eng.MI, .k = eng.D };
        const p_gua: u32 = if (ls.ts_sh_gua) eng.p953ShGuaM2Pipe() else c.VK_PIPE_SHARED_GUA_Q4_M2;
        c.tf_vk_l0_dispatch_ind_nb(eng.vk, p_gua, ls.s_sh_gua, &pc_sg, @sizeOf(PcShGua), ibuf, sb + 2 * 16);
    }

    fn dispatchLoraShDownANb(eng: *VkQwen4Engine, ls: LayerSets, n_tok: u32, use_mb: bool) void {
        const lst = &(eng.lora_state orelse return);
        const slot = lst.adapter.layer(ls.layer_idx).get(.sh_down) orelse return;
        const set_a = if (use_mb) lst.s_a_sh_act_mb else lst.s_a_sh_act;
        if (set_a < 0) return;
        const pc_a: PcLoraA = .{
            .k = eng.MI,
            .rank = slot.rank,
            .a_off = slot.a_off,
            .h_off = 0,
            .x_stride = eng.MI,
            .n_tok = n_tok,
            .tok_off = 0,
            .scale = lst.adapter.scale,
        };
        c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_LORA_A, set_a, &pc_a, @sizeOf(PcLoraA), slot.rank, (n_tok + 3) / 4, 1);
        if (loraTimingOn(eng) and !use_mb) lora_timing.disp_a += 1;
    }

    fn dispatchLoraShDownB(eng: *VkQwen4Engine, ls: LayerSets, n_tok: u32, use_mb: bool, barrier_after: bool) void {
        const lst = &(eng.lora_state orelse return);
        const slot = lst.adapter.layer(ls.layer_idx).get(.sh_down) orelse return;
        const set_b = if (use_mb) lst.s_b_sh_out_mb else lst.s_b_mlp_out;
        if (set_b < 0) return;
        const pc_b: PcLoraBAdd = .{
            .out_dim = eng.D,
            .rank = slot.rank,
            .b_off = slot.b_off,
            .h_off = 0,
            .y_off = 0,
            .y_stride = eng.D,
            .n_tok = n_tok,
            .tok_off = 0,
        };
        const gx: u32 = (eng.D + 63) / 64;
        const gy: u32 = (n_tok + 3) / 4;
        if (barrier_after)
            c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_LORA_B_ADD, set_b, &pc_b, @sizeOf(PcLoraBAdd), gx, gy, 1)
        else
            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_LORA_B_ADD, set_b, &pc_b, @sizeOf(PcLoraBAdd), gx, gy, 1);
        if (loraTimingOn(eng) and !use_mb) {
            lora_timing.disp_b += 1;
            if (barrier_after) lora_timing.extra_barriers += 1;
        }
    }

    /// Dispatch M=2 shared_expert.down_proj with fused LoRA B epilogue (`p953_gemv_m2_lora` / `q4_gemv_m2_lora`, NO barrier).
    /// Returns true if LoRA B was fused (caller does NOT need separate `lora_b_add`).
    fn dispatchShDownM2Nb(eng: *VkQwen4Engine, ls: LayerSets) bool {
        if (ls.ts_sh_down) {
            if (eng.canFuseShDownRot512(ls)) {
                if (ls.s_sh_down_rot512_lora >= 0) {
                    if (eng.lora_state) |*lst| {
                        if (lst.adapter.layer(ls.layer_idx).get(.sh_down)) |slot| {
                            const pc_sdl: PcQ4M2Lora = .{
                                .n = eng.D,
                                .k = eng.MI,
                                .out_off = 0,
                                .act = 0,
                                .streams = eng.S,
                                .y_stride = eng.D,
                                .rank = slot.rank,
                                .b_off = slot.b_off,
                                .h_off = 0,
                                .lora_y0 = 0,
                                .lora_y1 = eng.D,
                            };
                            c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_P953_GEMV_ROT512_M2_LORA, ls.s_sh_down_rot512_lora, &pc_sdl, @sizeOf(PcQ4M2Lora), (eng.D + 7) / 8, 1, 1);
                            if (loraTimingOn(eng)) lora_timing.fused_b += 1;
                            return true;
                        }
                    }
                }
                if (ls.s_sh_down_rot512_pre >= 0) {
                    const pc_sdl: PcQ4M2Lora = .{
                        .n = eng.D,
                        .k = eng.MI,
                        .out_off = 0,
                        .act = 0,
                        .streams = eng.S,
                        .y_stride = eng.D,
                        .rank = 0,
                        .b_off = lora.ABSENT_OFF,
                        .h_off = 0,
                        .lora_y0 = 0,
                        .lora_y1 = eng.D,
                    };
                    c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_P953_GEMV_ROT512_M2_LORA, ls.s_sh_down_rot512_pre, &pc_sdl, @sizeOf(PcQ4M2Lora), (eng.D + 7) / 8, 1, 1);
                    return false;
                }
            }
            if (ls.s_sh_down_m2_lora >= 0) {
                if (eng.lora_state) |*lst| {
                    if (lst.adapter.layer(ls.layer_idx).get(.sh_down)) |slot| {
                        const pc_sdl: PcQ4M2Lora = .{
                            .n = eng.D,
                            .k = eng.MI,
                            .out_off = 0,
                            .act = 0,
                            .streams = eng.S,
                            .y_stride = eng.D,
                            .rank = slot.rank,
                            .b_off = slot.b_off,
                            .h_off = 0,
                            .lora_y0 = 0,
                            .lora_y1 = eng.D,
                        };
                        const gx_sd: u32 = if (eng.p953_sh_v2) (eng.D + 7) / 8 else (eng.D + 3) / 4;
                        c.tf_vk_l0_dispatch_nb(eng.vk, eng.p953GemvM2LoraPipe(), ls.s_sh_down_m2_lora, &pc_sdl, @sizeOf(PcQ4M2Lora), gx_sd, 1, 1);
                        if (loraTimingOn(eng)) lora_timing.fused_b += 1;
                        return true;
                    }
                }
            }
            if (ls.s_sh_down_p953_pre >= 0 and eng.s_body_rot_sh_act >= 0) {
                const pc_sdl: PcQ4M2Lora = .{
                    .n = eng.D,
                    .k = eng.MI,
                    .out_off = 0,
                    .act = 0,
                    .streams = eng.S,
                    .y_stride = eng.D,
                    .rank = 0,
                    .b_off = lora.ABSENT_OFF,
                    .h_off = 0,
                    .lora_y0 = 0,
                    .lora_y1 = eng.D,
                };
                const gx_sd: u32 = if (eng.p953_sh_v2) (eng.D + 7) / 8 else (eng.D + 3) / 4;
                c.tf_vk_l0_dispatch_nb(eng.vk, eng.p953GemvM2LoraPipe(), ls.s_sh_down_p953_pre, &pc_sdl, @sizeOf(PcQ4M2Lora), gx_sd, 1, 1);
                return false;
            }
        }
        if (!ls.ts_sh_down and eng.q4_mode and ls.s_sh_down_m2_lora >= 0) {
            if (eng.lora_state) |*lst| {
                if (lst.adapter.layer(ls.layer_idx).get(.sh_down)) |slot| {
                    const pc_sdl: PcQ4M2Lora = .{
                        .n = eng.D,
                        .k = eng.MI,
                        .out_off = 0,
                        .act = 0,
                        .streams = eng.S,
                        .y_stride = eng.D,
                        .rank = slot.rank,
                        .b_off = slot.b_off,
                        .h_off = 0,
                        .lora_y0 = 0,
                        .lora_y1 = eng.D,
                    };
                    c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_Q4_GEMV_M2_LORA, ls.s_sh_down_m2_lora, &pc_sdl, @sizeOf(PcQ4M2Lora), eng.gemvGrid(eng.D), 1, 1);
                    if (loraTimingOn(eng)) lora_timing.fused_b += 1;
                    return true;
                }
            }
        }
        eng.dispatchShDownM2RawNb(ls.ts_sh_down, ls.s_sh_down);
        return false;
    }

    /// Indirect chained M=2 shared_expert.down_proj with fused LoRA B epilogue (slot 37, NO barrier).
    fn dispatchShDownM2IndNb(eng: *VkQwen4Engine, ls: LayerSets, ibuf: i32, sb: u64) bool {
        if (ls.ts_sh_down) {
            if (eng.canFuseShDownRot512(ls)) {
                if (ls.s_sh_down_rot512_lora >= 0) {
                    if (eng.lora_state) |*lst| {
                        if (lst.adapter.layer(ls.layer_idx).get(.sh_down)) |slot| {
                            const pc_sdl: PcQ4M2Lora = .{
                                .n = eng.D,
                                .k = eng.MI,
                                .out_off = 0,
                                .act = 0,
                                .streams = eng.S,
                                .y_stride = eng.D,
                                .rank = slot.rank,
                                .b_off = slot.b_off,
                                .h_off = 0,
                                .lora_y0 = 0,
                                .lora_y1 = eng.D,
                            };
                            c.tf_vk_l0_dispatch_ind_nb(eng.vk, c.VK_PIPE_P953_GEMV_ROT512_M2_LORA, ls.s_sh_down_rot512_lora, &pc_sdl, @sizeOf(PcQ4M2Lora), ibuf, sb + 37 * 16);
                            return true;
                        }
                    }
                }
                if (ls.s_sh_down_rot512_pre >= 0) {
                    const pc_sdl: PcQ4M2Lora = .{
                        .n = eng.D,
                        .k = eng.MI,
                        .out_off = 0,
                        .act = 0,
                        .streams = eng.S,
                        .y_stride = eng.D,
                        .rank = 0,
                        .b_off = lora.ABSENT_OFF,
                        .h_off = 0,
                        .lora_y0 = 0,
                        .lora_y1 = eng.D,
                    };
                    c.tf_vk_l0_dispatch_ind_nb(eng.vk, c.VK_PIPE_P953_GEMV_ROT512_M2_LORA, ls.s_sh_down_rot512_pre, &pc_sdl, @sizeOf(PcQ4M2Lora), ibuf, sb + 37 * 16);
                    return false;
                }
            }
            if (ls.s_sh_down_m2_lora >= 0) {
                if (eng.lora_state) |*lst| {
                    if (lst.adapter.layer(ls.layer_idx).get(.sh_down)) |slot| {
                        const pc_sdl: PcQ4M2Lora = .{
                            .n = eng.D,
                            .k = eng.MI,
                            .out_off = 0,
                            .act = 0,
                            .streams = eng.S,
                            .y_stride = eng.D,
                            .rank = slot.rank,
                            .b_off = slot.b_off,
                            .h_off = 0,
                            .lora_y0 = 0,
                            .lora_y1 = eng.D,
                        };
                        c.tf_vk_l0_dispatch_ind_nb(eng.vk, eng.p953GemvM2LoraPipe(), ls.s_sh_down_m2_lora, &pc_sdl, @sizeOf(PcQ4M2Lora), ibuf, sb + 37 * 16);
                        return true;
                    }
                }
            }
            if (ls.s_sh_down_p953_pre >= 0 and eng.s_body_rot_sh_act >= 0) {
                const pc_sdl: PcQ4M2Lora = .{
                    .n = eng.D,
                    .k = eng.MI,
                    .out_off = 0,
                    .act = 0,
                    .streams = eng.S,
                    .y_stride = eng.D,
                    .rank = 0,
                    .b_off = lora.ABSENT_OFF,
                    .h_off = 0,
                    .lora_y0 = 0,
                    .lora_y1 = eng.D,
                };
                c.tf_vk_l0_dispatch_ind_nb(eng.vk, eng.p953GemvM2LoraPipe(), ls.s_sh_down_p953_pre, &pc_sdl, @sizeOf(PcQ4M2Lora), ibuf, sb + 37 * 16);
                return false;
            }
        }
        if (!ls.ts_sh_down and eng.q4_mode and ls.s_sh_down_m2_lora >= 0) {
            if (eng.lora_state) |*lst| {
                if (lst.adapter.layer(ls.layer_idx).get(.sh_down)) |slot| {
                    const pc_sdl: PcQ4M2Lora = .{
                        .n = eng.D,
                        .k = eng.MI,
                        .out_off = 0,
                        .act = 0,
                        .streams = eng.S,
                        .y_stride = eng.D,
                        .rank = slot.rank,
                        .b_off = slot.b_off,
                        .h_off = 0,
                        .lora_y0 = 0,
                        .lora_y1 = eng.D,
                    };
                    c.tf_vk_l0_dispatch_ind_nb(eng.vk, c.VK_PIPE_Q4_GEMV_M2_LORA, ls.s_sh_down_m2_lora, &pc_sdl, @sizeOf(PcQ4M2Lora), ibuf, sb + 37 * 16);
                    return true;
                }
            }
        }
        const pc_sd: PcQ8M2 = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D };
        const p_sd: u32 = if (ls.ts_sh_down) c.VK_PIPE_P953_GEMV_ROT512_M2 else eng.p_gemv_m2;
        c.tf_vk_l0_dispatch_ind_nb(eng.vk, p_sd, ls.s_sh_down, &pc_sd, @sizeOf(PcQ8M2), ibuf, sb + 37 * 16);
        return false;
    }

    fn dispatchLoraShDown(eng: *VkQwen4Engine, ls: LayerSets, n_tok: u32, use_mb: bool) void {
        if (!eng.hasLoraShDown(ls.layer_idx)) return;
        eng.dispatchLoraShDownANb(ls, n_tok, use_mb);
        c.tf_vk_l0_barrier(eng.vk);
        if (loraTimingOn(eng) and !use_mb) lora_timing.extra_barriers += 1;
        eng.dispatchLoraShDownB(ls, n_tok, use_mb, true);
    }

    fn dispatchLoraShDownAIndNb(eng: *VkQwen4Engine, ls: LayerSets, ibuf: i32, sb: u64) void {
        const lst = &(eng.lora_state orelse return);
        const slot = lst.adapter.layer(ls.layer_idx).get(.sh_down) orelse return;
        const pc_a: PcLoraA = .{ .k = eng.MI, .rank = slot.rank, .a_off = slot.a_off, .h_off = 0, .x_stride = eng.MI, .n_tok = 2, .tok_off = 0, .scale = lst.adapter.scale };
        c.tf_vk_l0_dispatch_ind_nb(eng.vk, c.VK_PIPE_LORA_A, lst.s_a_sh_act, &pc_a, @sizeOf(PcLoraA), ibuf, sb + 26 * 16);
    }

    fn dispatchLoraShDownBInd(eng: *VkQwen4Engine, ls: LayerSets, ibuf: i32, sb: u64) void {
        const lst = &(eng.lora_state orelse return);
        const slot = lst.adapter.layer(ls.layer_idx).get(.sh_down) orelse return;
        const pc_b: PcLoraBAdd = .{ .out_dim = eng.D, .rank = slot.rank, .b_off = slot.b_off, .h_off = 0, .y_off = 0, .y_stride = eng.D, .n_tok = 2, .tok_off = 0 };
        c.tf_vk_l0_dispatch_ind(eng.vk, c.VK_PIPE_LORA_B_ADD, lst.s_b_mlp_out, &pc_b, @sizeOf(PcLoraBAdd), ibuf, sb + 28 * 16);
    }

    /// Account committed chained-layer LoRA dispatches/fused-ops into `lora_timing` (when timing is enabled).
    fn accountChainedLoraLayer(eng: *const VkQwen4Engine, Lc: usize, has_next_front: bool) void {
        const lst = &(eng.lora_state orelse return);
        const lm = lst.adapter.layer(Lc);
        lora_timing.chain_layers += 1;
        if (lm.hasSharedGateOrUp()) {
            const both = (lm.get(.sh_gate) != null and lm.get(.sh_up) != null and lst.s_a_pair_mixed >= 0);
            lora_timing.disp_a += if (both) 1 else (@as(u64, @intFromBool(lm.get(.sh_gate) != null)) + @as(u64, @intFromBool(lm.get(.sh_up) != null)));
            lora_timing.fused_b += 1;
        }
        if (lm.get(.sh_down) != null) {
            lora_timing.disp_a += 1;
            if ((eng.layers[Lc].ts_sh_down or eng.q4_mode) and (eng.layers[Lc].s_sh_down_m2_lora >= 0 or eng.layers[Lc].s_sh_down_rot512_lora >= 0)) {
                lora_timing.fused_b += 1;
            } else {
                lora_timing.disp_b += 1;
                lora_timing.extra_barriers += 1;
            }
        }
        if (has_next_front and Lc + 1 < eng.mc.layers) {
            const ls_next = eng.layers[Lc + 1];
            const lm_n = lst.adapter.layer(Lc + 1);
            if (ls_next.is_linear and lm_n.get(.lin_in_proj_z) != null) {
                lora_timing.disp_a += 1;
                if (ls_next.s_gdn_recur_m2_lora >= 0) {
                    lora_timing.fused_b += 1;
                } else {
                    lora_timing.disp_b += 1;
                }
            }
            if (eng.getLoraAttnOutSlot(ls_next) != null) {
                lora_timing.disp_a += 1;
                if (eng.canFuseLoraWbnormM2(ls_next)) {
                    lora_timing.fused_b += 1;
                } else {
                    lora_timing.disp_b += 1;
                    lora_timing.extra_barriers += 1;
                }
            }
        }
    }

    /// TF_VK_TS_CHECK=N with TF_VK_LORA: verify GPU LoRA kernels on layer L's real resident weights
    /// against FP64 CPU reference for every module present on layer L (without disturbing live state).
    fn loraCheckLayer(eng: *VkQwen4Engine, L: usize) void {
        const lst = &(eng.lora_state orelse return);
        const b_cx = lst.b_chk_x orelse return;
        const b_cy = lst.b_chk_y orelse return;
        if (lst.s_chk_a < 0 or lst.s_chk_b < 0 or lst.s_chk_sh_gua < 0) return;

        const a = std.heap.page_allocator;
        const lm = lst.adapter.layer(L);
        // Use exact F32 host weights when BF16 storage is active (so rel_l2 measures true BF16 quantization error),
        // or persistently mapped F32 VkBuf directly in default F32 mode.
        const weights: []const f32 = if (lst.bf16 and lst.adapter.weights.len >= lst.adapter.total_floats)
            lst.adapter.weights[0..lst.adapter.total_floats]
        else
            lst.b_w.asF32()[0..lst.adapter.total_floats];
        const x_u16 = b_cx.asU16();
        const y_u16 = b_cy.asU16();
        const n_tok: usize = 2;
        const chk_h_half: u32 = @intCast(n_tok * @as(usize, lst.adapter.max_rank));

        // Deterministic BF16 test activations derived from layer L.
        var st: u32 = 0x9e37_79b9 +% @as(u32, @intCast(L)) *% 0x85eb_ca6b;
        const nextRand = struct {
            fn f(s: *u32) f32 {
                var x = s.*;
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                s.* = x;
                return (@as(f32, @floatFromInt(x & 0xFFFF)) / 32768.0) - 1.0;
            }
        }.f;

        var worst_rel: f64 = 0.0;
        var outside_diffs: usize = 0;
        var checked_mods: u32 = 0;

        // 1. Residual linear modules (sh_down, self_o_proj, lin_out_proj, lin_in_proj_z)
        const res_kinds = [_]lora.ModuleKind{ .sh_down, .self_o_proj, .lin_out_proj, .lin_in_proj_z };
        for (res_kinds) |kind| {
            const slot = lm.get(kind) orelse continue;
            const in_d: usize = slot.in_dim;
            const out_d: usize = slot.out_dim;
            const y_off: usize = if (kind == .lin_in_proj_z) eng.CH else 0;
            const y_stride: usize = if (kind == .lin_in_proj_z) eng.PW_STRIDE else out_d;
            for (0..n_tok * in_d) |i| x_u16[i] = lora.f32ToBf16(nextRand(&st) * 0.5);
            for (0..n_tok * y_stride) |i| y_u16[i] = lora.f32ToBf16(nextRand(&st) * 0.25);

            const y_ref = a.alloc(u16, n_tok * y_stride) catch return;
            defer a.free(y_ref);
            @memcpy(y_ref, y_u16[0 .. n_tok * y_stride]);
            lora.applyLinearResidualRefF64(a, weights, slot, lst.adapter.scale, x_u16[0 .. n_tok * in_d], y_ref, in_d, y_off, y_stride, n_tok) catch return;

            if (c.tf_vk_l0_begin(eng.vk) != 0) return;
            const pc_a: PcLoraA = .{ .k = slot.in_dim, .rank = slot.rank, .a_off = slot.a_off, .h_off = 0, .x_stride = slot.in_dim, .n_tok = @intCast(n_tok), .tok_off = 0, .scale = lst.adapter.scale };
            c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_LORA_A, lst.s_chk_a, &pc_a, @sizeOf(PcLoraA), slot.rank, 1, 1);
            const pc_b: PcLoraBAdd = .{ .out_dim = slot.out_dim, .rank = slot.rank, .b_off = slot.b_off, .h_off = 0, .y_off = @intCast(y_off), .y_stride = @intCast(y_stride), .n_tok = @intCast(n_tok), .tok_off = 0 };
            c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_LORA_B_ADD, lst.s_chk_b, &pc_b, @sizeOf(PcLoraBAdd), (slot.out_dim + 63) / 64, 1, 1);
            if (c.tf_vk_l0_submit_wait(eng.vk) != 0) return;

            var num: f64 = 0.0;
            var den: f64 = 0.0;
            for (0..n_tok) |t| {
                for (0..y_stride) |j| {
                    const idx = t * y_stride + j;
                    if (j >= y_off and j < y_off + out_d) {
                        const got: f64 = bf(y_u16[idx]);
                        const ref: f64 = bf(y_ref[idx]);
                        num += (got - ref) * (got - ref);
                        den += ref * ref;
                    } else if (y_u16[idx] != y_ref[idx]) {
                        outside_diffs += 1;
                    }
                }
            }
            worst_rel = @max(worst_rel, @sqrt(num / @max(den, 1e-30)));
            checked_mods += 1;
        }

        // 2. Fused shared_expert gate_proj + up_proj + SwiGLU (tests lora_a_pair + shared_gate_up_act_q4_m2_lora)
        if (lm.hasSharedGateOrUp()) {
            const g_slot = lm.get(.sh_gate);
            const u_slot = lm.get(.sh_up);
            const in_d: usize = eng.D;
            const out_d: usize = eng.MI;
            for (0..n_tok * in_d) |i| x_u16[i] = lora.f32ToBf16(nextRand(&st) * 0.5);
            @memset(y_u16[0 .. n_tok * out_d], 0);

            var base_zero: [512]f32 = @splat(0.0);
            var y_ref_sh: [2 * 512]u16 = undefined;
            for (0..n_tok) |t| {
                lora.applySharedGuaRefF64(weights, g_slot, u_slot, lst.adapter.scale, x_u16[t * in_d ..][0..in_d], base_zero[0..out_d], base_zero[0..out_d], y_ref_sh[t * out_d ..][0..out_d]);
            }

            if (c.tf_vk_l0_begin(eng.vk) != 0) return;
            if (g_slot != null and u_slot != null and lst.s_chk_a_pair >= 0) {
                const gs = g_slot.?;
                const us = u_slot.?;
                const pc_ap: PcLoraAPair = .{
                    .k = eng.D,
                    .rank0 = gs.rank,
                    .rank1 = us.rank,
                    .a_off0 = gs.a_off,
                    .a_off1 = us.a_off,
                    .h_off0 = 0,
                    .h_off1 = chk_h_half,
                    .x_stride = eng.D,
                    .n_tok = @intCast(n_tok),
                    .tok_off = 0,
                    .scale = lst.adapter.scale,
                };
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_LORA_A_PAIR, lst.s_chk_a_pair, &pc_ap, @sizeOf(PcLoraAPair), @max(gs.rank, us.rank), 1, 2);
            } else {
                if (g_slot) |gs| {
                    const pc_ag: PcLoraA = .{ .k = eng.D, .rank = gs.rank, .a_off = gs.a_off, .h_off = 0, .x_stride = eng.D, .n_tok = @intCast(n_tok), .tok_off = 0, .scale = lst.adapter.scale };
                    c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_LORA_A, lst.s_chk_a, &pc_ag, @sizeOf(PcLoraA), gs.rank, 1, 1);
                }
                if (u_slot) |us| {
                    const pc_au: PcLoraA = .{ .k = eng.D, .rank = us.rank, .a_off = us.a_off, .h_off = chk_h_half, .x_stride = eng.D, .n_tok = @intCast(n_tok), .tok_off = 0, .scale = lst.adapter.scale };
                    c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_LORA_A, lst.s_chk_a, &pc_au, @sizeOf(PcLoraA), us.rank, 1, 1);
                }
                c.tf_vk_l0_barrier(eng.vk);
            }
            const rg: u32 = if (g_slot) |gs| gs.rank else 0;
            const ru: u32 = if (u_slot) |us| us.rank else 0;
            const pc_sgl: PcShGuaLora = .{
                .n = eng.MI,
                .k = eng.D,
                .n_tok = @intCast(n_tok),
                .ranks = rg | (ru << 16),
                .bg_off = if (g_slot) |gs| gs.b_off else lora.ABSENT_OFF,
                .bu_off = if (u_slot) |us| us.b_off else lora.ABSENT_OFF,
                .hg_off = 0,
                .hu_off = chk_h_half,
            };
            if (eng.q4_mode and lst.s_chk_sh_gua_m2 >= 0) {
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_SHARED_GUA_Q4_M2_LORA, lst.s_chk_sh_gua_m2, &pc_sgl, @sizeOf(PcShGuaLora), (eng.MI + 7) / 8, 1, 1);
            } else {
                const pipe = if (eng.q4_mode) c.VK_PIPE_SHARED_GUA_Q4_LORA else c.VK_PIPE_SHARED_GUA_LORA;
                const gx: u32 = if (eng.q4_mode) (eng.MI + 3) / 4 else (eng.MI + 7) / 8;
                const gy: u32 = if (eng.q4_mode) 1 else @intCast(n_tok);
                c.tf_vk_l0_dispatch(eng.vk, pipe, lst.s_chk_sh_gua, &pc_sgl, @sizeOf(PcShGuaLora), gx, gy, 1);
            }
            if (c.tf_vk_l0_submit_wait(eng.vk) != 0) return;

            var num: f64 = 0.0;
            var den: f64 = 0.0;
            for (0..n_tok * out_d) |i| {
                const got: f64 = bf(y_u16[i]);
                const ref: f64 = bf(y_ref_sh[i]);
                num += (got - ref) * (got - ref);
                den += ref * ref;
            }
            worst_rel = @max(worst_rel, @sqrt(num / @max(den, 1e-30)));
            checked_mods += @as(u32, @intFromBool(g_slot != null)) + @as(u32, @intFromBool(u_slot != null));
        }

        const tol: f64 = if (lst.bf16) 2e-2 else 1e-2;
        std.debug.print("VK_LORA_CHECK layer={d} storage={s} mods={d} worst_rel_l2={e:.3} outside_diffs={d} {s}\n", .{ L, if (lst.bf16) "bf16" else "f32", checked_mods, worst_rel, outside_diffs, if (worst_rel < tol and outside_diffs == 0) "OK" else "FAIL" });
    }

    fn dispatchMoeCombine(eng: *VkQwen4Engine, layer_idx: u32, n_tok: u32, use_mb: bool) void {
        if (eng.heretic_state) |*hs| {
            if (hs.scale != 0.0) {
                if (hs.pack.layerFor(layer_idx)) |lo| {
                    const set_id = if (use_mb) hs.s_moe_combine_mb else hs.s_moe_combine;
                    if (set_id >= 0) {
                        const stride: u32 = if (use_mb or n_tok > 1) PICKS_STRIDE_B / 4 else 0;
                        const pc: PcHereticMoeComb = .{
                            .hidden = eng.D,
                            .topk = eng.TK,
                            .rank = hs.pack.hdr.rank,
                            .wt_stride = stride,
                            .pick_stride = stride,
                            .u_off = lo.u_off,
                            .ra_off = lo.ra_off,
                            .scale = hs.scale,
                        };
                        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HERETIC_MOE_COMBINE, set_id, &pc, @sizeOf(PcHereticMoeComb), n_tok, 1, 1);
                        return;
                    }
                }
            }
        }
        if (use_mb) {
            const pc_cb_mb: PcCombM2 = .{ .hidden = eng.D, .topk = eng.TK, .wt_stride = PICKS_STRIDE_B / 4 };
            c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_MOE_COMBINE_M2, eng.ck.?.s_combine_mb, &pc_cb_mb, @sizeOf(PcCombM2), eng.D / 128, n_tok, 1);
        } else if (n_tok > 1) {
            const pc_cb: PcCombM2 = .{ .hidden = eng.D, .topk = eng.TK, .wt_stride = PICKS_STRIDE_B / 4 };
            c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_MOE_COMBINE_M2, eng.s_combine_m2, &pc_cb, @sizeOf(PcCombM2), eng.D / 128, n_tok, 1);
        } else {
            const pc_cb: PcComb = .{ .hidden = eng.D, .topk = eng.TK };
            c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_MOE_COMBINE, eng.s_combine, &pc_cb, @sizeOf(PcComb), eng.D / 128, 1, 1);
        }
    }

    fn dispatchMoeCombineInd(eng: *VkQwen4Engine, layer_idx: usize, ibuf: i32, sb: u64) void {
        if (eng.heretic_state) |*hs| {
            if (hs.scale != 0.0) {
                if (hs.pack.layerFor(layer_idx)) |lo| {
                    if (hs.s_moe_combine >= 0) {
                        const stride: u32 = PICKS_STRIDE_B / 4;
                        const pc: PcHereticMoeComb = .{
                            .hidden = eng.D,
                            .topk = eng.TK,
                            .rank = hs.pack.hdr.rank,
                            .wt_stride = stride,
                            .pick_stride = stride,
                            .u_off = lo.u_off,
                            .ra_off = lo.ra_off,
                            .scale = hs.scale,
                        };
                        // Indirect entry 18 is (2, 1, 1) when chained and (0, 0, 0) when aborted.
                        c.tf_vk_l0_dispatch_ind(eng.vk, c.VK_PIPE_HERETIC_MOE_COMBINE, hs.s_moe_combine, &pc, @sizeOf(PcHereticMoeComb), ibuf, sb + 18 * 16);
                        return;
                    }
                }
            }
        }
        const pc_cb: PcCombM2 = .{ .hidden = eng.D, .topk = eng.TK, .wt_stride = PICKS_STRIDE_B / 4 };
        c.tf_vk_l0_dispatch_ind(eng.vk, c.VK_PIPE_MOE_COMBINE_M2, eng.s_combine_m2, &pc_cb, @sizeOf(PcCombM2), ibuf, sb + 6 * 16);
    }

    // Ternary experts: rotation of the expert input, gate/up + SiLU, rotation of the SiLU product, down, for
    // `vectors` positions (1, or 2 for a token pair) over the union in ec.b_union. Output: b_moe_ys rows as the
    // NVFP4 kernels write them. Call tsRecordUp, then the shared-expert work, then tsRecordDown.
    const PcTsRot = extern struct { len: u32, n: u32, inv_sqrt_n: f32 };
    const PcTsRotPairs = extern struct { len: u32, n: u32, inv_sqrt_n: f32, pair_off: u32, pair_cnt: u32 };
    const PcTsQuant = extern struct { M: u32, K: u32, grain: u32, _pad: u32 = 0 };
    const PcTsQuantPairs = extern struct { M: u32, K: u32, grain: u32, pair_off: u32, pair_cnt: u32, _pad: u32 = 0 };
    const PcTsM2 = extern struct { n_uniq: u32, topk: u32, n: u32, k: u32 };
    const PcScProjM2 = extern struct { n_uniq: u32, topk: u32, k: u32, other_dim: u32, mode: u32 };
    const PcTsMb = extern struct { n_tiles: u32, n: u32, k: u32, _pad: u32 = 0 };
    const PcScProjMb = extern struct { n_tiles: u32, k: u32, other_dim: u32, mode: u32, _pad: u32 = 0 };
    const PcTsMbV2 = extern struct { n_tiles: u32, n: u32, k: u32 };

    inline fn hasSidecarsForLayer(eng: *const VkQwen4Engine, layer_idx: usize) bool {
        return eng.ts_has_sidecars and layer_idx < eng.ts_layer_has_sc.len and eng.ts_layer_has_sc[layer_idx];
    }

    inline fn tsPipeGuM2(eng: *const VkQwen4Engine) u32 {
        return if (eng.ts_has_bitcos) c.VK_PIPE_TS_GATE_UP_M2_BC else c.VK_PIPE_TS_GATE_UP_M2;
    }
    inline fn tsPipeDnM2(eng: *const VkQwen4Engine) u32 {
        return if (eng.ts_has_bitcos) c.VK_PIPE_TS_DOWN_M2_BC else c.VK_PIPE_TS_DOWN_M2;
    }
    inline fn tsPipeGuMb(eng: *const VkQwen4Engine) u32 {
        return if (eng.ts_has_bitcos) c.VK_PIPE_TS_GATE_UP_MB_BC else c.VK_PIPE_TS_GATE_UP_MB;
    }
    inline fn tsPipeDnMb(eng: *const VkQwen4Engine) u32 {
        return if (eng.ts_has_bitcos) c.VK_PIPE_TS_DOWN_MB_BC else c.VK_PIPE_TS_DOWN_MB;
    }
    inline fn tsPipeGuM2Sc(eng: *const VkQwen4Engine) u32 {
        return if (eng.ts_has_bitcos) c.VK_PIPE_TS_GATE_UP_M2_SC_BC else c.VK_PIPE_TS_GATE_UP_M2_SC;
    }
    inline fn tsPipeDnM2Sc(eng: *const VkQwen4Engine) u32 {
        return if (eng.ts_has_bitcos) c.VK_PIPE_TS_DOWN_M2_SC_BC else c.VK_PIPE_TS_DOWN_M2_SC;
    }
    inline fn tsPipeGuMbSc(eng: *const VkQwen4Engine) u32 {
        return if (eng.ts_has_bitcos) c.VK_PIPE_TS_GATE_UP_MB_SC_BC else c.VK_PIPE_TS_GATE_UP_MB_SC;
    }
    inline fn tsPipeDnMbSc(eng: *const VkQwen4Engine) u32 {
        return if (eng.ts_has_bitcos) c.VK_PIPE_TS_DOWN_MB_SC_BC else c.VK_PIPE_TS_DOWN_MB_SC;
    }

    fn canFusePrefillRotQ8(ck: *const ChunkPrefill, rot_n: u32) bool {
        return ck.moe_idot_on and rot_n == 128 and (ck.moe_idot_grain == 1 or ck.moe_idot_grain == 2);
    }

    fn dispatchPrefillTsQuant(eng: *VkQwen4Engine, set_q: i32, m: u32, k: u32, grain: u32) void {
        const pc_q: PcTsQuant = .{ .M = m, .K = k, .grain = grain };
        const gx: u32 = if (grain == 0) 1 else k / 128;
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_TS_QUANT_I8, set_q, &pc_q, @sizeOf(PcTsQuant), gx, m, 1);
    }

    fn dispatchPrefillTsQuantPairs(eng: *VkQwen4Engine, set_q: i32, m: u32, k: u32, grain: u32, pair_off: u32, pair_cnt: u32) void {
        if (pair_cnt == 0) return;
        const pc_q: PcTsQuantPairs = .{ .M = m, .K = k, .grain = grain, .pair_off = pair_off, .pair_cnt = pair_cnt };
        const gx: u32 = if (grain == 0) 1 else k / 128;
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_TS_QUANT_I8_PAIRS, set_q, &pc_q, @sizeOf(PcTsQuantPairs), gx, pair_cnt, 1);
    }

    fn tsRecordUpSet(eng: *VkQwen4Engine, layer_idx: usize, is_hit: bool, n_uniq: usize, vectors: u32, do_rot: bool, with_sh_lora: bool) void {
        const vk = eng.vk;
        const has_sc_gu = n_uniq > 0 and eng.hasSidecarsForLayer(layer_idx) and eng.ts_max_gu_rank > 0;
        const do_sh_a = with_sh_lora and eng.hasLoraShGua(layer_idx);
        if (do_rot) {
            // Overlap batched lora_a_pair(sh_gate, sh_up) with ts_rot_bf16 when there is no sidecar gu stage;
            // otherwise overlap it with the heavier ts_sc_proj_m2(gu) stage right below!
            if (do_sh_a and !has_sc_gu) _ = eng.dispatchLoraShGuaANb(eng.layers[layer_idx], vectors, false);
            const pr: PcTsRot = .{ .len = eng.D, .n = eng.ts_rot_in, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_in))) };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_BF16, eng.s_ts_rot_in, &pr, @sizeOf(PcTsRot), eng.D / eng.ts_rot_in, vectors, 1);
        } else if (do_sh_a and !has_sc_gu) {
            _ = eng.dispatchLoraShGuaANb(eng.layers[layer_idx], vectors, false);
            c.tf_vk_l0_barrier(vk);
            if (loraTimingOn(eng)) lora_timing.extra_barriers += 1;
        }
        if (n_uniq > 0) {
            const pg: PcTsM2 = .{ .n_uniq = @intCast(n_uniq), .topk = eng.TK, .n = eng.MI, .k = eng.D };
            if (eng.hasSidecarsForLayer(layer_idx)) {
                if (eng.ts_max_gu_rank > 0) {
                    const pp: PcScProjM2 = .{ .n_uniq = @intCast(n_uniq), .topk = eng.TK, .k = eng.D, .other_dim = eng.MI, .mode = 0 };
                    const s_proj = if (is_hit) eng.s_ts_sc_proj_gu_hit else eng.s_ts_sc_proj_gu;
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_TS_SC_PROJ_M2, s_proj, &pp, @sizeOf(PcScProjM2), eng.ts_max_gu_rank >> 5, @intCast(n_uniq), 1);
                    if (do_sh_a) _ = eng.dispatchLoraShGuaANb(eng.layers[layer_idx], vectors, false);
                    c.tf_vk_l0_barrier(vk);
                }
                const s_gu = if (is_hit) eng.s_ts_gu_hit_sc else eng.s_ts_gu_sc;
                c.tf_vk_l0_dispatch_nb(vk, eng.tsPipeGuM2Sc(), s_gu, &pg, @sizeOf(PcTsM2), (eng.MI + 3) / 4, @intCast(n_uniq), 1);
            } else {
                const set_gu = if (is_hit) eng.s_ts_gu_hit else eng.s_ts_gu;
                c.tf_vk_l0_dispatch_nb(vk, eng.tsPipeGuM2(), set_gu, &pg, @sizeOf(PcTsM2), (eng.MI + 3) / 4, @intCast(n_uniq), 1);
            }
        }
    }
    fn tsRecordDownSet(eng: *VkQwen4Engine, layer_idx: usize, is_hit: bool, n_uniq: usize, vectors: u32, with_sh_lora: bool) void {
        const vk = eng.vk;
        const do_sh_a = with_sh_lora and eng.hasLoraShDown(layer_idx);
        const fuse_sh_rot = (vectors == 2 and layer_idx < eng.mc.layers and eng.canFuseShDownRot512(eng.layers[layer_idx]));
        const do_sh_rot = with_sh_lora and vectors == 2 and layer_idx < eng.mc.layers and eng.layers[layer_idx].ts_sh_down and eng.s_body_rot_sh_act >= 0 and !fuse_sh_rot;
        if (n_uniq == 0) {
            if (do_sh_rot) eng.bodyRotNb(eng.s_body_rot_sh_act, eng.MI, 512, 2);
            if (do_sh_a) eng.dispatchLoraShDownANb(eng.layers[layer_idx], vectors, false);
            if (do_sh_rot or do_sh_a) {
                c.tf_vk_l0_barrier(vk);
                if (do_sh_a and loraTimingOn(eng)) lora_timing.extra_barriers += 1;
            }
            return;
        }
        const pd: PcTsM2 = .{ .n_uniq = @intCast(n_uniq), .topk = eng.TK, .n = eng.D, .k = eng.MI };
        if (eng.canFuseMoeRotScDn(layer_idx)) {
            if (do_sh_rot) eng.bodyRotNb(eng.s_body_rot_sh_act, eng.MI, 512, 2);
            if (do_sh_a) eng.dispatchLoraShDownANb(eng.layers[layer_idx], vectors, false);
            const pr_sc: PcRotScDnM2 = .{
                .n_uniq = @intCast(n_uniq),
                .topk = eng.TK,
                .k = eng.MI,
                .other_dim = eng.D,
                .inv_sqrt_128 = 1.0 / @sqrt(@as(f32, 128.0)),
            };
            const s_rs = if (is_hit) eng.s_ts_rot_sc_dn_hit else eng.s_ts_rot_sc_dn;
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_SC_DN_M2, s_rs, &pr_sc, @sizeOf(PcRotScDnM2), 1, @intCast(n_uniq), 1);
            const s_dn = if (is_hit) eng.s_ts_dn_hit_sc else eng.s_ts_dn_sc;
            c.tf_vk_l0_dispatch_nb(vk, eng.tsPipeDnM2Sc(), s_dn, &pd, @sizeOf(PcTsM2), (eng.D + 7) / 8, @intCast(n_uniq), 1);
            return;
        }
        const has_sc_dn = eng.hasSidecarsForLayer(layer_idx) and eng.ts_max_dn_rank > 0;
        if (do_sh_rot) eng.bodyRotNb(eng.s_body_rot_sh_act, eng.MI, 512, 2);
        if (do_sh_a and !has_sc_dn) eng.dispatchLoraShDownANb(eng.layers[layer_idx], vectors, false);
        const pr: PcTsRot = .{ .len = eng.MI, .n = eng.ts_rot_mid, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_mid))) };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_F32, eng.s_ts_rot_mid, &pr, @sizeOf(PcTsRot), eng.MI / eng.ts_rot_mid, vectors * eng.TK, 1);
        if (eng.hasSidecarsForLayer(layer_idx)) {
            if (eng.ts_max_dn_rank > 0) {
                const pp: PcScProjM2 = .{ .n_uniq = @intCast(n_uniq), .topk = eng.TK, .k = eng.MI, .other_dim = eng.D, .mode = 1 };
                const s_proj = if (is_hit) eng.s_ts_sc_proj_dn_hit else eng.s_ts_sc_proj_dn;
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_TS_SC_PROJ_M2, s_proj, &pp, @sizeOf(PcScProjM2), eng.ts_max_dn_rank >> 1, @intCast(n_uniq), 1);
                if (do_sh_a) eng.dispatchLoraShDownANb(eng.layers[layer_idx], vectors, false);
                c.tf_vk_l0_barrier(vk);
            }
            const s_dn = if (is_hit) eng.s_ts_dn_hit_sc else eng.s_ts_dn_sc;
            c.tf_vk_l0_dispatch_nb(vk, eng.tsPipeDnM2Sc(), s_dn, &pd, @sizeOf(PcTsM2), (eng.D + 7) / 8, @intCast(n_uniq), 1);
        } else {
            const set_dn = if (is_hit) eng.s_ts_dn_hit else eng.s_ts_dn;
            c.tf_vk_l0_dispatch_nb(vk, eng.tsPipeDnM2(), set_dn, &pd, @sizeOf(PcTsM2), (eng.D + 7) / 8, @intCast(n_uniq), 1);
        }
    }
    fn tsRecordUp(eng: *VkQwen4Engine, layer_idx: u32, n_uniq: usize, vectors: u32) void {
        eng.tsRecordUpSet(layer_idx, false, n_uniq, vectors, true, true);
    }
    fn tsRecordDown(eng: *VkQwen4Engine, layer_idx: u32, n_uniq: usize, vectors: u32) void {
        // Optional Heretic column-norm restoration scales h_e BEFORE rot_mid!
        eng.dispatchHereticMoeCol(layer_idx, vectors, true);
        eng.tsRecordDownSet(layer_idx, false, n_uniq, vectors, true);
    }
    fn tsRecordSpecMbUp(eng: *VkQwen4Engine, layer_idx: usize, is_hit: bool, n_tiles: u32, barrier_after: bool) void {
        const vk = eng.vk;
        const pc_gu: PcTsMb = .{ .n_tiles = n_tiles, .n = eng.MI, .k = eng.D };
        if (eng.hasSidecarsForLayer(layer_idx)) {
            if (eng.ts_max_gu_rank > 0) {
                const pp: PcScProjMb = .{ .n_tiles = n_tiles, .k = eng.D, .other_dim = eng.MI, .mode = 0 };
                const s_proj = if (is_hit) eng.s_ts_sc_proj_gu_spec_hit else eng.s_ts_sc_proj_gu_spec_miss;
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_SC_PROJ_MB, s_proj, &pp, @sizeOf(PcScProjMb), eng.ts_max_gu_rank >> 5, n_tiles, 1);
            }
            const s_gu = if (is_hit) eng.s_ts_gu_spec_hit_sc else eng.s_ts_gu_spec_miss_sc;
            if (barrier_after)
                c.tf_vk_l0_dispatch(vk, eng.tsPipeGuMbSc(), s_gu, &pc_gu, @sizeOf(PcTsMb), (eng.MI + 1) / 2, n_tiles, 1)
            else
                c.tf_vk_l0_dispatch_nb(vk, eng.tsPipeGuMbSc(), s_gu, &pc_gu, @sizeOf(PcTsMb), (eng.MI + 1) / 2, n_tiles, 1);
        } else {
            const s_gu = if (is_hit) eng.s_ts_gu_spec_hit else eng.s_ts_gu_spec_miss;
            if (barrier_after)
                c.tf_vk_l0_dispatch(vk, eng.tsPipeGuMb(), s_gu, &pc_gu, @sizeOf(PcTsMb), (eng.MI + 1) / 2, n_tiles, 1)
            else
                c.tf_vk_l0_dispatch_nb(vk, eng.tsPipeGuMb(), s_gu, &pc_gu, @sizeOf(PcTsMb), (eng.MI + 1) / 2, n_tiles, 1);
        }
    }
    fn tsRecordSpecMbDown(eng: *VkQwen4Engine, layer_idx: usize, is_hit: bool, n_tiles: u32, barrier_after: bool) void {
        const vk = eng.vk;
        const pc_dn: PcTsMb = .{ .n_tiles = n_tiles, .n = eng.D, .k = eng.MI };
        if (eng.hasSidecarsForLayer(layer_idx)) {
            if (eng.ts_max_dn_rank > 0) {
                const pp: PcScProjMb = .{ .n_tiles = n_tiles, .k = eng.MI, .other_dim = eng.D, .mode = 1 };
                const s_proj = if (is_hit) eng.s_ts_sc_proj_dn_spec_hit else eng.s_ts_sc_proj_dn_spec_miss;
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_SC_PROJ_MB, s_proj, &pp, @sizeOf(PcScProjMb), eng.ts_max_dn_rank >> 1, n_tiles, 1);
            }
            const s_dn = if (is_hit) eng.s_ts_dn_spec_hit_sc else eng.s_ts_dn_spec_miss_sc;
            if (barrier_after)
                c.tf_vk_l0_dispatch(vk, eng.tsPipeDnMbSc(), s_dn, &pc_dn, @sizeOf(PcTsMb), (eng.D + 3) / 4, n_tiles, 1)
            else
                c.tf_vk_l0_dispatch_nb(vk, eng.tsPipeDnMbSc(), s_dn, &pc_dn, @sizeOf(PcTsMb), (eng.D + 3) / 4, n_tiles, 1);
        } else {
            const s_dn = if (is_hit) eng.s_ts_dn_spec_hit else eng.s_ts_dn_spec_miss;
            if (barrier_after)
                c.tf_vk_l0_dispatch(vk, eng.tsPipeDnMb(), s_dn, &pc_dn, @sizeOf(PcTsMb), (eng.D + 3) / 4, n_tiles, 1)
            else
                c.tf_vk_l0_dispatch_nb(vk, eng.tsPipeDnMb(), s_dn, &pc_dn, @sizeOf(PcTsMb), (eng.D + 3) / 4, n_tiles, 1);
        }
    }
    // Single position: the union is the token's own picks (slot from b_slot_map, position slot i), written by the
    // host, so only call this where the picks are on the host already (after demand8).
    fn tsFillUnionSingle(eng: *VkQwen4Engine) void {
        const picks = eng.b_picks.asU32()[0..eng.TK];
        const smap = eng.ec.b_slot_map.asU32();
        const um = eng.ec.b_union.asU32();
        for (picks, 0..) |e, i| {
            um[i * 4 + 0] = smap[e];
            um[i * 4 + 1] = @intCast(i);
            um[i * 4 + 2] = 0xffff_ffff;
            um[i * 4 + 3] = 0;
        }
    }

    // TF_VK_TS_CHECK=N: for the first N token-pair steps, after layers 0, 20 and 39, recompute every routed
    // expert output of the pair on the CPU from the pack (double precision, from the GPU's rotated input) and
    // compare with the GPU's b_moe_ys rows. Checks the slot, union and record wiring end to end.
    fn tsCheckLayer(eng: *VkQwen4Engine, L: usize, um: []const u32, n_uniq: usize) void {
        if (n_uniq == 0) return;
        const a = std.heap.page_allocator;
        const D: usize = eng.D;
        const MI: usize = eng.MI;
        const gu = a.alloc(f32, 2 * MI * D) catch return;
        defer a.free(gu);
        const dn = a.alloc(f32, D * MI) catch return;
        defer a.free(dn);
        const rec = a.alloc(u8, eng.ec.maxStride()) catch return;
        defer a.free(rec);
        var hb: [ts_pack.header_bytes]u8 = undefined;
        const fsz = std.c.lseek(eng.ec.ts_fd, 0, std.c.SEEK.END);
        if (!preadAll(eng.ec.ts_fd, &hb, 0)) return;
        const h = ts_pack.parseHeader(&hb, @intCast(fsz)) catch return;
        const xr = eng.b_ts_xr.asF32();
        const ys = eng.b_ts_moe_ys.asU16();
        var worst: f64 = 0;
        var n_rows: usize = 0;
        for (0..n_uniq) |u| {
            const slot: usize = um[u * 4];
            const key = eng.ec.slot_key[slot];
            if (key < 0) continue;
            const eid: usize = @as(usize, @intCast(key)) % 256;
            const e = eng.ec.ts_ents[L * 256 + eid];
            if (e.absent) continue;
            const ent: ts_pack.Entry = .{
                .off = e.off,
                .gate_up_bytes = e.gu,
                .down_bytes = e.dn,
                .gate_up_gear = if (e.two) .ptq2_0 else if (e.bitcos) .bitcos1_0 else .ptq1_0,
                .down_gear = if (e.two) .ptq2_0 else if (e.bitcos) .bitcos1_0 else .ptq1_0,
                .gu_rank = e.gu_rank,
                .dn_rank = e.dn_rank,
                .sidecar_off = e.sc_off,
                .sidecar_bytes = e.sc_bytes,
            };
            const rec_b = e.recBytes();
            if (!preadAll(eng.ec.ts_fd, rec[0..rec_b], e.off)) return;
            if (!ts_pack.validateRecord(&h, ent, rec[0..rec_b])) {
                std.debug.print("VK_TS_CHECK CORRUPT_RECORD L={d} eid={d} bitcos={}\n", .{ L, eid, e.bitcos });
                return;
            }
            ts_pack.decodeRecord(&h, ent, rec[0..rec_b], gu, dn);
            const sc_slice: []const u8 = if (e.hasSidecar()) rec[e.sc_off..][0..e.sc_bytes] else &.{};
            for (0..2) |p| {
                const sl = um[u * 4 + 1 + p];
                if (sl == 0xffff_ffff) continue;
                const row: usize = if (p == 0) sl else eng.TK + sl;
                var z_gu: [ts_sidecar.MAX_GU_RANK]f64 = @splat(0.0);
                if (e.gu_rank > 0) {
                    ts_sidecar.projectGateUpF64(D, MI, e.gu_rank, sc_slice, xr[p * D ..][0..D], z_gu[0..e.gu_rank]);
                }
                var hv: [512]f64 = undefined;
                for (0..MI) |cc| {
                    var g: f64 = 0;
                    var v: f64 = 0;
                    for (0..D) |i| {
                        g += @as(f64, gu[cc * D + i]) * xr[p * D + i];
                        v += @as(f64, gu[(MI + cc) * D + i]) * xr[p * D + i];
                    }
                    if (e.gu_rank > 0) {
                        const dgu = ts_sidecar.gateUpDeltaRowF64(MI, e.gu_rank, sc_slice, z_gu[0..e.gu_rank], cc);
                        g += dgu.g;
                        v += dgu.u;
                    }
                    hv[cc] = g / (1.0 + @exp(-g)) * v;
                }
                // rot_mid: blockwise signed Hadamard, one sign vector of length n shared by every block.
                const n: usize = eng.ts_rot_mid;
                var b: usize = 0;
                while (b < MI) : (b += n) {
                    for (0..n) |i| hv[b + i] *= @floatFromInt(eng.ts_signs_mid[i]);
                    var hh: usize = 1;
                    while (hh < n) : (hh <<= 1) {
                        var i: usize = 0;
                        while (i < n) : (i += 1) {
                            if ((i & hh) == 0) {
                                const x0 = hv[b + i];
                                const x1 = hv[b + i + hh];
                                hv[b + i] = x0 + x1;
                                hv[b + i + hh] = x0 - x1;
                            }
                        }
                    }
                    for (0..n) |i| hv[b + i] /= @sqrt(@as(f64, @floatFromInt(n)));
                }
                var z_dn: [ts_sidecar.MAX_DN_RANK]f64 = @splat(0.0);
                if (e.dn_rank > 0) {
                    ts_sidecar.projectDownF64(D, MI, e.gu_rank, e.dn_rank, sc_slice, &hv, z_dn[0..e.dn_rank]);
                }
                var num: f64 = 0;
                var den: f64 = 0;
                for (0..D) |cc| {
                    var y: f64 = 0;
                    for (0..MI) |i| y += @as(f64, dn[cc * MI + i]) * hv[i];
                    if (e.dn_rank > 0) {
                        y += ts_sidecar.downDeltaRowF64(D, MI, e.gu_rank, e.dn_rank, sc_slice, z_dn[0..e.dn_rank], cc);
                    }
                    const got: f64 = bf(ys[row * D + cc]);
                    num += (got - y) * (got - y);
                    den += y * y;
                }
                const rel = @sqrt(num / @max(den, 1e-30));
                worst = @max(worst, rel);
                n_rows += 1;
            }
        }
        std.debug.print("VK_TS_CHECK layer={d} rows={d} worst_rel_l2={e:.3} {s}\n", .{ L, n_rows, worst, if (worst < 1e-2) "OK" else "FAIL" });
    }

    /// Overlapped M=2 routed+shared MoE for pre-rotated P953 layers with GU sidecars:
    ///   Stage 1: ts_sc_proj_m2(gu) (~24 WGs) || shared_gua (128 WGs) -> hides shared_gua in idle SPs
    ///   Stage 2: ts_gate_up_m2_sc || s_body_rot_sh_act || lora_sh_down_a -> prepares sh_down early
    ///   Stage 3: ts_rot_mid (+ barrier)
    ///   Stage 4: ts_sc_proj_m2(dn) || sh_down -> hides sh_down in ts_sc_proj_m2(dn) instead of ts_down_m2_sc
    ///   Stage 5: ts_down_m2_sc (+ optional end_barrier)
    fn recordTsMoeM2Overlapped(eng: *VkQwen4Engine, ls: LayerSets, is_hit: bool, n_uniq: usize, do_gp_ts: bool, end_barrier: bool) bool {
        const vk = eng.vk;
        const L = ls.layer_idx;
        const pg: PcTsM2 = .{ .n_uniq = @intCast(n_uniq), .topk = eng.TK, .n = eng.MI, .k = eng.D };
        const pp_gu: PcScProjM2 = .{ .n_uniq = @intCast(n_uniq), .topk = eng.TK, .k = eng.D, .other_dim = eng.MI, .mode = 0 };
        const s_proj_gu = if (is_hit) eng.s_ts_sc_proj_gu_hit else eng.s_ts_sc_proj_gu;
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_TS_SC_PROJ_M2, s_proj_gu, &pp_gu, @sizeOf(PcScProjM2), eng.ts_max_gu_rank >> 5, @intCast(n_uniq), 1);
        eng.dispatchSharedGuaBody(ls, 2, .m2, false);
        c.tf_vk_l0_barrier(vk);

        const s_gu = if (is_hit) eng.s_ts_gu_hit_sc else eng.s_ts_gu_sc;
        const fuse_sh_rot = eng.canFuseShDownRot512(ls);
        c.tf_vk_l0_dispatch_nb(vk, eng.tsPipeGuM2Sc(), s_gu, &pg, @sizeOf(PcTsM2), (eng.MI + 3) / 4, @intCast(n_uniq), 1);
        if (!fuse_sh_rot and ls.ts_sh_down and eng.s_body_rot_sh_act >= 0) eng.bodyRotNb(eng.s_body_rot_sh_act, eng.MI, 512, 2);
        if (eng.hasLoraShDown(L)) eng.dispatchLoraShDownANb(ls, 2, false);
        c.tf_vk_l0_barrier(vk);
        if (do_gp_ts) c.tf_vk_l0_ts(vk, 1);

        const pr: PcTsRot = .{ .len = eng.MI, .n = eng.ts_rot_mid, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_mid))) };
        const pd: PcTsM2 = .{ .n_uniq = @intCast(n_uniq), .topk = eng.TK, .n = eng.D, .k = eng.MI };
        var sh_dn_fused = false;
        if (eng.canFuseMoeRotScDn(L)) {
            const pr_sc: PcRotScDnM2 = .{
                .n_uniq = @intCast(n_uniq),
                .topk = eng.TK,
                .k = eng.MI,
                .other_dim = eng.D,
                .inv_sqrt_128 = 1.0 / @sqrt(@as(f32, 128.0)),
            };
            const s_rs = if (is_hit) eng.s_ts_rot_sc_dn_hit else eng.s_ts_rot_sc_dn;
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_TS_ROT_SC_DN_M2, s_rs, &pr_sc, @sizeOf(PcRotScDnM2), 1, @intCast(n_uniq), 1);
            sh_dn_fused = eng.dispatchShDownM2Nb(ls);
            c.tf_vk_l0_barrier(vk);
        } else if (eng.ts_max_dn_rank > 0) {
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_F32, eng.s_ts_rot_mid, &pr, @sizeOf(PcTsRot), eng.MI / eng.ts_rot_mid, 2 * eng.TK, 1);
            const pp_dn: PcScProjM2 = .{ .n_uniq = @intCast(n_uniq), .topk = eng.TK, .k = eng.MI, .other_dim = eng.D, .mode = 1 };
            const s_proj_dn = if (is_hit) eng.s_ts_sc_proj_dn_hit else eng.s_ts_sc_proj_dn;
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_TS_SC_PROJ_M2, s_proj_dn, &pp_dn, @sizeOf(PcScProjM2), eng.ts_max_dn_rank >> 1, @intCast(n_uniq), 1);
            sh_dn_fused = eng.dispatchShDownM2Nb(ls);
            c.tf_vk_l0_barrier(vk);
        } else {
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_TS_ROT_F32, eng.s_ts_rot_mid, &pr, @sizeOf(PcTsRot), eng.MI / eng.ts_rot_mid, 2 * eng.TK, 1);
            sh_dn_fused = eng.dispatchShDownM2Nb(ls);
            c.tf_vk_l0_barrier(vk);
        }
        const s_dn = if (is_hit) eng.s_ts_dn_hit_sc else eng.s_ts_dn_sc;
        c.tf_vk_l0_dispatch_nb(vk, eng.tsPipeDnM2Sc(), s_dn, &pd, @sizeOf(PcTsM2), (eng.D + 7) / 8, @intCast(n_uniq), 1);
        if (end_barrier) c.tf_vk_l0_barrier(vk);
        return sh_dn_fused;
    }

    // Same for a token pair (M2 kernels, expert union in ec.b_union).
    fn recordMoeM2(eng: *VkQwen4Engine, ls: LayerSets, n_uniq: usize, pre_rot_moe: bool) void {
        var sh_dn_fused = false;
        if (eng.ts_on and pre_rot_moe and n_uniq > 0 and !eng.hasHereticMoeCol() and eng.hasSidecarsForLayer(ls.layer_idx) and eng.ts_max_gu_rank > 0) {
            sh_dn_fused = eng.recordTsMoeM2Overlapped(ls, false, n_uniq, gpuProfOn() or eng.lora_gp_armed, true);
        } else {
            if (eng.ts_on) {
                if (!pre_rot_moe and ls.ts_sh_gua) eng.bodyRotNb(eng.s_body_rot_mixed, eng.D, 2048, 2);
                eng.tsRecordUpSet(ls.layer_idx, false, n_uniq, 2, !pre_rot_moe, !pre_rot_moe);
                eng.dispatchSharedGuaBody(ls, 2, .m2, false);
            } else {
                if (ls.ts_sh_gua) eng.bodyRot(eng.s_body_rot_mixed, eng.D, 2048, 2);
                if (eng.dispatchLoraShGuaANb(ls, 2, false)) {
                    c.tf_vk_l0_barrier(eng.vk);
                    if (loraTimingOn(eng)) lora_timing.extra_barriers += 1;
                }
                const pc_gus_m2: PcMoeGusM2 = .{ .n_uniq = @intCast(n_uniq), .topk = eng.TK, .n = eng.MI, .k = eng.D, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .up_w_off = eng.ec.gate_w, .up_s_off = eng.ec.gate_s, .half_slots = eng.ec.half_slots };
                c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_MOE_GATE_UP_SILU_M2, eng.s_moe_gus_m2, &pc_gus_m2, @sizeOf(PcMoeGusM2), (eng.MI + 7) / 8, @intCast(n_uniq), 1);
                eng.dispatchSharedGuaBody(ls, 2, .m2, false);
            }
            c.tf_vk_l0_barrier(eng.vk);
            if (gpuProfOn() or eng.lora_gp_armed) c.tf_vk_l0_ts(eng.vk, 1);
            if (eng.ts_on) {
                eng.tsRecordDown(ls.layer_idx, n_uniq, 2);
                sh_dn_fused = eng.dispatchShDownM2Nb(ls);
            } else {
                eng.dispatchHereticMoeCol(ls.layer_idx, 2, false);
                const pc_md_m2: PcMoeM2 = .{ .n_uniq = @intCast(n_uniq), .topk = eng.TK, .n = eng.D, .k = eng.MI, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .w_off = eng.ec.gate_w + eng.ec.up_w, .s_off = eng.ec.gate_s + eng.ec.up_s, .half_slots = eng.ec.half_slots };
                c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_MOE_NVFP4_M2, eng.s_moe_down_m2, &pc_md_m2, @sizeOf(PcMoeM2), (eng.D + 15) / 16, @intCast(n_uniq), 1);
                eng.dispatchShDownM2RawNb(ls.ts_sh_down, ls.s_sh_down);
                eng.dispatchLoraShDownANb(ls, 2, false);
            }
            c.tf_vk_l0_barrier(eng.vk);
        }
        if (!sh_dn_fused) eng.dispatchLoraShDownB(ls, 2, false, true);
        eng.dispatchMoeCombine(ls.layer_idx, 2, false);
        const pc_wb: PcWbM2 = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_WRITEBACK_M2, eng.s_wb_m2, &pc_wb, @sizeOf(PcWbM2), eng.D / 128, eng.S, 2);
    }

    // Shared expert MLP + combine + writeback only (when routed expert outputs are precomputed in b_moe_ys).
    fn recordSharedCombineWb(eng: *VkQwen4Engine, ls: LayerSets) void {
        if (ls.ts_sh_gua) eng.bodyRot(eng.s_body_rot_mixed, eng.D, 2048, 1);
        eng.dispatchSharedGua(ls, 1, .m1, true);
        eng.dispatchShDownM1Nb(ls.ts_sh_down, ls.s_sh_down);
        eng.dispatchLoraShDownANb(ls, 1, false);
        c.tf_vk_l0_barrier(eng.vk);
        eng.dispatchLoraShDownB(ls, 1, false, true);
        eng.dispatchMoeCombine(ls.layer_idx, 1, false);
        const pc_wb: PcWb = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1 };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_WRITEBACK, eng.s_wb, &pc_wb, @sizeOf(PcWb), eng.D / 128, eng.S, 1);
    }

    fn recordSharedCombineWbM2(eng: *VkQwen4Engine, ls: LayerSets) void {
        if (ls.ts_sh_gua) eng.bodyRot(eng.s_body_rot_mixed, eng.D, 2048, 2);
        eng.dispatchSharedGua(ls, 2, .m2, true);
        if (!eng.p953_legacy and ls.ts_sh_down and (eng.canFuseShDownRot512(ls) or (ls.s_sh_down_p953_pre >= 0 and eng.s_body_rot_sh_act >= 0))) {
            const fuse_sh_rot = eng.canFuseShDownRot512(ls);
            if (!fuse_sh_rot) eng.bodyRotNb(eng.s_body_rot_sh_act, eng.MI, 512, 2);
            const has_la = eng.hasLoraShDown(ls.layer_idx);
            if (has_la) eng.dispatchLoraShDownANb(ls, 2, false);
            if (!fuse_sh_rot or has_la) c.tf_vk_l0_barrier(eng.vk);
            const sh_dn_fused = eng.dispatchShDownM2Nb(ls);
            c.tf_vk_l0_barrier(eng.vk);
            if (!sh_dn_fused) eng.dispatchLoraShDownB(ls, 2, false, true);
        } else {
            eng.dispatchShDownM2RawNb(ls.ts_sh_down, ls.s_sh_down);
            eng.dispatchLoraShDownANb(ls, 2, false);
            c.tf_vk_l0_barrier(eng.vk);
            eng.dispatchLoraShDownB(ls, 2, false, true);
        }
        eng.dispatchMoeCombine(ls.layer_idx, 2, false);
        const pc_wb: PcWbM2 = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_WRITEBACK_M2, eng.s_wb_m2, &pc_wb, @sizeOf(PcWbM2), eng.D / 128, eng.S, 2);
    }

    pub fn initHeatAndPin(eng: *VkQwen4Engine, a: std.mem.Allocator, dir: []const u8) void {
        const sig = eng.ec.computeQ2PackSourceSig();
        eng.ec.heat_sig = sig;
        eng.ec.heat_sig_valid = true;
        const heat_path = envHeatFile() orelse blk: {
            break :blk std.fmt.allocPrint(a, "{s}/expert_heat.bin", .{dir}) catch return;
        };
        const owned_path = envHeatFile() == null;
        defer if (owned_path) a.free(heat_path);

        const path_z = std.fmt.allocPrintSentinel(a, "{s}", .{heat_path}, 0) catch return;
        defer a.free(path_z);

        const loaded = perf_runtime.loadHeatFile(path_z.ptr, sig, &eng.ec.heat_total);
        const pin_pct = eng.want_pin_pct;
        if (!loaded or pin_pct == 0) return;

        // Reserve enough unpinned slots so chunked prefill or top-k demand never starves.
        const min_free: usize = if (eng.ck != null) 256 else 32;
        if (eng.ec.slots <= min_free) return;
        const max_pin = @min((@as(usize, eng.ec.slots) * pin_pct) / 100, @as(usize, eng.ec.slots) - min_free);
        if (max_pin == 0) return;

        const n_layers: usize = if (eng.ec.has_mtp_sidecar or (eng.ec.ts_on and eng.ec.ts_ents.len >= 41 * 256)) 41 else 40;
        var pin_scores = eng.ec.heat_total;
        if (n_layers >= 41 and eng.ec.slots >= 1024) {
            // Prioritize active MTP layer-40 experts (~150-256 slots, <5.5% of cache) so single-submit
            // GPU-chained MTP hits ~100% from token 1 on warm-pinned runs.
            for (pin_scores[40 * 256 .. 41 * 256]) |*v| {
                if (v.* > 0) v.* +|= (@as(u64, 1) << 40);
            }
        }
        const hot = perf_runtime.selectTopHotExperts(a, &pin_scores, n_layers, max_pin) catch return;
        defer a.free(hot);
        if (hot.len == 0) return;

        const perm = a.alloc(bool, eng.ec.slots) catch return;
        @memset(perm, false);
        eng.ec.perm_pinned = perm;

        // Conservative worst-case jobs per expert (covers non-packed layers including MTP layer 40).
        const max_jobs_per_exp: usize = 3 * @max(@as(usize, 1), eng.ec.io_chunks);
        var n_jobs: usize = 0;
        var pinned_n: usize = 0;
        var io_failed = false;

        const rollbackList = struct {
            fn run(ec: *ExpertCache, slots_list: []const usize) void {
                for (slots_list) |sl| {
                    const k = ec.slot_key[sl];
                    if (k >= 0) ec.key_to_slot[@intCast(k)] = -1;
                    ec.slot_key[sl] = -1;
                    ec.perm_pinned[sl] = false;
                }
            }
        }.run;

        const split_pools = eng.ec.ts_on and eng.ec.slots_p2 < eng.ec.slots;
        const fixed_var = eng.ec.ts_fixed_slot.len > 0;
        var next_p2: usize = 0;
        var next_p1: usize = eng.ec.slots_p2;
        var batch_slots: std.ArrayList(usize) = .empty;
        defer batch_slots.deinit(a);
        var batch_start: usize = 0;
        const lim_p2: usize = if (split_pools)
            (eng.ec.slots_p2 -| @min(min_free, eng.ec.slots_p2))
        else
            eng.ec.slots - min_free;
        const lim_p1: usize = eng.ec.slots -| @min(32, eng.ec.slots - eng.ec.slots_p2);

        for (hot) |entry| {
            const layer: usize = entry.key / 256;
            const eid: u32 = entry.key % 256;
            if (layer >= n_layers or eng.ec.key_to_slot[entry.key] >= 0) continue;
            if (eng.ec.ts_on and eng.ec.ts_ents[entry.key].absent) continue; // a dropped expert has no record
            var slot: usize = 0;
            if (fixed_var and entry.key < eng.ec.ts_fixed_slot.len and eng.ec.ts_fixed_slot[entry.key] >= 0) {
                slot = @intCast(eng.ec.ts_fixed_slot[entry.key]);
            } else if (split_pools) {
                if (eng.ec.inMainPool(eng.ec.ts_ents[entry.key].two)) {
                    if (next_p2 >= lim_p2) continue;
                    slot = next_p2;
                    next_p2 += 1;
                } else {
                    if (next_p1 >= lim_p1) continue;
                    slot = next_p1;
                    next_p1 += 1;
                }
            } else {
                slot = pinned_n;
                if (slot >= eng.ec.slots - min_free) break;
            }
            if (n_jobs + max_jobs_per_exp > eng.ec.miss_jobs.len) {
                eng.ec.runJobs(&eng.r, n_jobs) catch {
                    rollbackList(&eng.ec, batch_slots.items);
                    pinned_n = batch_start;
                    io_failed = true;
                    break;
                };
                n_jobs = 0;
                batch_start = pinned_n;
                batch_slots.clearRetainingCapacity();
            }
            batch_slots.append(a, slot) catch {
                rollbackList(&eng.ec, batch_slots.items);
                pinned_n = batch_start;
                io_failed = true;
                break;
            };
            eng.ec.slot_key[slot] = @intCast(entry.key);
            eng.ec.key_to_slot[entry.key] = @intCast(slot);
            eng.ec.perm_pinned[slot] = true;
            eng.ec.enqueueExpert(layer, eid, slot, false, &n_jobs);
            pinned_n += 1;
        }
        if (!io_failed and n_jobs > 0) {
            eng.ec.runJobs(&eng.r, n_jobs) catch {
                rollbackList(&eng.ec, batch_slots.items);
                pinned_n = batch_start;
            };
        }
        eng.ec.perm_pinned_count = pinned_n;
        std.debug.print("[vk_pin] pinned {d}/{d} slots ({d}% cap) from {s}\n", .{ pinned_n, eng.ec.slots, pin_pct, heat_path });
    }

    pub fn printCacheAuditSummary(eng: *const VkQwen4Engine) void {
        eng.ec.printAuditSummary();
    }

    pub fn saveHeatFile(eng: *VkQwen4Engine, a: std.mem.Allocator) void {
        if (!eng.ec.heat_sig_valid) return;
        const heat_path = envHeatFile() orelse blk: {
            break :blk std.fmt.allocPrint(a, "{s}/expert_heat.bin", .{eng.model_dir}) catch return;
        };
        const owned_path = envHeatFile() == null;
        defer if (owned_path) a.free(heat_path);
        _ = perf_runtime.saveHeatFileAtomic(a, heat_path, eng.ec.heat_sig, &eng.ec.heat_total);
    }

    pub fn setDryConfig(eng: *VkQwen4Engine, dcfg: dry.Config, breakers: []const u32) void {
        eng.dry_cfg = dcfg;
        const n = @min(breakers.len, eng.dry_breakers.len);
        if (n > 0) @memcpy(eng.dry_breakers[0..n], breakers[0..n]);
        eng.dry_n_breakers = n;
    }

    fn prepareDrySlot(eng: *VkQwen4Engine, slot: usize, extra: []const u32) u32 {
        if (!eng.dry_cfg.enabled()) return 0;
        const base_len: usize = @min(@as(usize, eng.pos), eng.stepped_ids.len);
        const need_total = base_len + extra.len;
        const win_cap = @min(@as(usize, eng.dry_cfg.penalty_last_n), dry.MAX_WINDOW);
        if (win_cap == 0 or need_total < eng.dry_cfg.allowed_length + 1) return 0;

        const scratch = eng.dry_scratch orelse blk: {
            const s = eng.a.create(dry.Scratch) catch return 0;
            s.* = .{};
            eng.dry_scratch = s;
            break :blk s;
        };
        const hist_buf = &scratch.hist_buf;
        const take_total = @min(need_total, win_cap);
        const start_total = need_total - take_total;
        var out_i: usize = 0;
        if (start_total < base_len) {
            const copy_base = base_len - start_total;
            @memcpy(hist_buf[0..copy_base], eng.stepped_ids[start_total..base_len]);
            out_i = copy_base;
        }
        const extra_start = if (start_total > base_len) start_total - base_len else 0;
        if (extra_start < extra.len) {
            const copy_extra = extra.len - extra_start;
            @memcpy(hist_buf[out_i .. out_i + copy_extra], extra[extra_start..]);
            out_i += copy_extra;
        }

        var cands: [dry.MAX_CANDIDATES]dry.Candidate = undefined;
        const list = dry.computeCandidatesWithScratch(hist_buf[0..out_i], eng.dry_breakers[0..eng.dry_n_breakers], eng.dry_cfg, &cands, scratch);
        if (list.len == 0) return 0;
        const slot_bytes = dry.MAX_CANDIDATES * @sizeOf(dry.Candidate);
        const dst_bytes = eng.b_dry.ptr[slot * slot_bytes ..][0 .. list.len * @sizeOf(dry.Candidate)];
        @memcpy(dst_bytes, std.mem.sliceAsBytes(list));
        return @intCast(list.len);
    }

    pub fn step(eng: *VkQwen4Engine, tok: u32, want_logits: bool) !u32 {
        if (eng.has_mtp) {
            const res = try eng.stepPair(tok, tok, false, want_logits);
            return res.id0;
        }
        eng.flushGdnPending();
        if (eng.pos >= eng.MAX_CTX) return error.ContextOverflow;
        if (eng.step_count % 24 == 0) {
            eng.thermal_st = c.tf_vk_thermal_status();
        }
        eng.step_count += 1;
        const step_miss0 = eng.ec.misses;
        const step_spec = (eng.spec_topk > 0 and eng.thermal_st == 0 and eng.pf_gate.shouldPrefetch(eng.spec_topk));
        const dry_n0: u32 = if (want_logits) eng.prepareDrySlot(0, &.{tok}) else 0;
        var emb_row: [4096]u8 = undefined;
        const raw_emb = try tensor_bytes.slice(&eng.r, "model.language_model.embed_tokens.weight", @as(usize, tok) * eng.D * 2, eng.D * 2, emb_row[0 .. eng.D * 2]);
        for (0..eng.S) |s_idx| {
            @memcpy(eng.b_h.ptr[s_idx * eng.D * 2 ..][0 .. eng.D * 2], raw_emb);
        }
        if (eng.mc.ple[1]) {
            var ple_ids: [16]usize = undefined;
            try eng.ple_policy.step(&eng.ple_tail_toks, tok, &ple_ids);
            const head_w = eng.mc.ple_dim / ple_ids.len;
            const ple_dst = eng.b_ple_emb.asU16();
            for (ple_ids, 0..) |pid, j| {
                try lookupPleRow(&eng.r, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding", pid, ple_dst[j * head_w ..][0..head_w], eng.ple_info);
            }
        }

        const lora_gp_m1 = loraGpuProfOn(eng);
        if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
        if (lora_gp_m1) {
            c.tf_vk_l0_ts_reset(eng.vk, 10);
            eng.lora_ts_base = 0;
            eng.lora_gp_armed = true;
        }
        eng.recordFront(eng.layers[0], step_spec);
        eng.lora_gp_armed = false;
        if (c.tf_vk_l0_submit_wait(eng.vk) != 0) {
                return error.VkSubmitFailed;
            }
        if (lora_gp_m1) {
            var tms0: [10]f64 = undefined;
            if (c.tf_vk_l0_ts_read(eng.vk, 10, &tms0) == 0) {
                lora_timing.ms_proj_a += tms0[1] - tms0[0];
                lora_timing.ms_recur_b += tms0[3] - tms0[2];
                lora_timing.ms_wout_a += tms0[5] - tms0[4];
                lora_timing.ms_standalone += tms0[7] - tms0[6];
                lora_timing.ms_wbnorm_b += tms0[9] - tms0[8];
            }
            lora_timing.gpu_steps += 1;
        }

        for (0..eng.mc.layers) |L| {
            const ls = eng.layers[L];
            traceRoute(eng.pos, L, eng.b_rlog.ptr[0 .. (eng.NE + 1) * 4]);
            try eng.ec.demand8(&eng.r, L, eng.b_picks.asU32()[0..eng.TK]);

            var spec_ids: [12]u32 = undefined;
            var spec_n: usize = 0;
            const do_spec = (step_spec and L + 1 < eng.mc.layers);
            if (do_spec) {
                const logs = eng.b_pf_logs.asF32()[0..eng.NE];
                const need = @max(eng.spec_topk, eng.TK + 1);
                var used: [256]bool = @splat(false);
                var top_id: [17]u32 = undefined;
                var top_val: [17]f32 = undefined;
                for (0..need) |k| {
                    var bv: f32 = -std.math.inf(f32);
                    var bi: u32 = 0;
                    for (0..eng.NE) |e| {
                        if (!used[e] and logs[e] > bv) {
                            bv = logs[e];
                            bi = @intCast(e);
                        }
                    }
                    used[bi] = true;
                    top_id[k] = bi;
                    top_val[k] = bv;
                }
                const s9 = top_val[eng.TK];
                for (0..eng.spec_topk) |k| {
                    if (top_val[k] - s9 >= eng.spec_margin) {
                        spec_ids[spec_n] = top_id[k];
                        spec_n += 1;
                    }
                }
            }

            if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
            const nq_m1: u32 = if (L + 1 < eng.mc.layers) 15 else 5;
            if (lora_gp_m1) {
                c.tf_vk_l0_ts_reset(eng.vk, nq_m1);
                c.tf_vk_l0_ts(eng.vk, 0);
                eng.lora_ts_base = 5;
                eng.lora_gp_armed = true;
            }
            eng.recordMoe(ls);

            if (L + 1 < eng.mc.layers) {
                eng.recordFront(eng.layers[L + 1], step_spec);
            } else if (want_logits) {
                eng.lora_gp_armed = false;
                eng.dispatchHcWbNormM1(eng.ts_final_down, eng.s_final_norm, 0);
                eng.dispatchDenseM1(eng.ts_final_down, eng.ts_final_down, eng.s_final_down, eng.LR, eng.W, 0, 1);
                eng.dispatchHcUpM1(eng.ts_final_up, eng.s_final_up);
                eng.dispatchLmHeadM1(eng.s_lm_head, eng.VOCAB);
                if (dry_n0 > 0) {
                    const pc_dry: PcDry = .{ .count = dry_n0, .vocab = eng.VOCAB };
                    c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_DRY_PENALTY, eng.s_dry_p0, &pc_dry, @sizeOf(PcDry), (dry_n0 + 63) / 64, 1, 1);
                }
                const pc_am: PcArgmax = .{ .vocab = eng.VOCAB };
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_ARGMAX_P1, eng.s_argmax_p1, &pc_am, @sizeOf(PcArgmax), 256, 1, 1);
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_ARGMAX_P2, eng.s_argmax_p2, &pc_am, 0, 1, 1, 1);
            }
            eng.lora_gp_armed = false;

            if (c.tf_vk_l0_submit_async(eng.vk) != 0) {
                return error.VkSubmitFailed;
            }
            if (do_spec and spec_n > 0) {
                eng.ec.prefetchStaging(&eng.r, L + 1, spec_ids[0..spec_n], eng.spec_max);
            }
            if (c.tf_vk_l0_wait(eng.vk) != 0) {
                return error.VkSubmitFailed;
            }
            if (lora_gp_m1) {
                var tms_m1: [15]f64 = undefined;
                if (c.tf_vk_l0_ts_read(eng.vk, nq_m1, &tms_m1) == 0) {
                    lora_timing.ms_moe_up += tms_m1[1];
                    lora_timing.ms_moe_dn += tms_m1[4] - tms_m1[1];
                    lora_timing.ms_standalone += tms_m1[3] - tms_m1[2];
                    if (nq_m1 == 15) {
                        lora_timing.ms_proj_a += tms_m1[6] - tms_m1[5];
                        lora_timing.ms_recur_b += tms_m1[8] - tms_m1[7];
                        lora_timing.ms_wout_a += tms_m1[10] - tms_m1[9];
                        lora_timing.ms_standalone += tms_m1[12] - tms_m1[11];
                        lora_timing.ms_wbnorm_b += tms_m1[14] - tms_m1[13];
                    }
                }
            }
            if (eng.ts_check_left > 0 and eng.lora_state != null and (L == 0 or L == 20 or L == 39)) {
                eng.loraCheckLayer(L);
            }
        }
        if (eng.ts_check_left > 0) eng.ts_check_left -= 1;
        if (eng.pos < eng.stepped_ids.len) {
            eng.stepped_ids[eng.pos] = tok;
            eng.stepped_len = eng.pos + 1;
        }
        eng.pos += 1;
        eng.pf_gate.observeStep(eng.ec.misses -| step_miss0);
        if (loraTimingOn(eng)) {
            lora_timing.path_tag = "m1";
            lora_timing.steps += 1;
            if (lora_timing.steps % 32 == 0) lora_timing.report();
        }

        if (!want_logits) return 0;
        const am_out = eng.b_am_out.asU32();
        if (am_out[1] != 0) return error.NonfiniteLogit;
        eng.last_draft_margin = @bitCast(am_out[2]);
        return am_out[0];
    }

    fn recordFrontM2(eng: *VkQwen4Engine, ls: LayerSets, do_wb: u32, comb_wb: bool, commit_both: bool, pre_rot_moe: bool) void {
        const vk = eng.vk;
        if (ls.has_ple) {
            if (ls.ts_ple_key or ls.ts_ple_val) {
                eng.bodyRot(eng.s_body_rot_ple, @intCast(eng.mc.ple_dim), 2048, 2);
            }
            eng.dispatchDenseM2Nb(ls.ts_ple_key, false, ls.s_ple_key, eng.W, @intCast(eng.mc.ple_dim), 0, 0, eng.W + eng.D);
            eng.dispatchDenseM2Nb(ls.ts_ple_val, false, ls.s_ple_val, eng.D, @intCast(eng.mc.ple_dim), eng.W, 0, eng.W + eng.D);
            c.tf_vk_l0_barrier(vk);
            const pc_pg: PcPleGate = .{ .hidden = eng.D, .streams = eng.S, .eps = eng.mc.eps };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_PLE_GATE, ls.s_ple_gate, &pc_pg, @sizeOf(PcPleGate), eng.S, 1, 1);
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_PLE_GATE, ls.s_ple_gate_t1, &pc_pg, @sizeOf(PcPleGate), eng.S, 1, 1);
            c.tf_vk_l0_barrier(vk);
            const pc_pc: PcPleConvM2 = .{ .wide = eng.W, .taps = @intCast(eng.mc.ple_conv), .dil = @intCast(eng.mc.ngram), .cur_bank = eng.cur_bank };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_PLE_CONV_M2, ls.s_ple_conv, &pc_pc, @sizeOf(PcPleConvM2), (eng.W + 255) / 256, 1, 1);
        }
        if (comb_wb and ls.s_attn_norm_comb >= 0) {
            const pc_wbc: PcWbNormComb = .{
                .hidden = eng.D,
                .streams = eng.S,
                .topk = eng.TK,
                .wt_stride = PICKS_STRIDE_B / 4,
                .round_hf = 1,
                .eps = eng.mc.eps,
                .inj_stride = INJ_STRIDE_B / 2,
            };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_ROT_COMBINE, ls.s_attn_norm_comb, &pc_wbc, @sizeOf(PcWbNormComb), eng.S, 2, 1);
        } else {
            eng.dispatchHcWbNormM2(ls.ts_attn_down, ls.s_attn_norm, do_wb, 2);
        }
        if (eng.canFuseSnInj(ls.ts_attn_down, ls.s_attn_down_inj)) {
            const pc_di: PcP953SnInjM2 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR, .inj_stride = INJ_STRIDE_B / 2 };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_P953_GEMV_SN_INJ_M2, ls.s_attn_down_inj, &pc_di, @sizeOf(PcP953SnInjM2), (eng.LR + 1) / 2 + eng.S, 1, 1);
        } else {
            eng.dispatchDenseM2Nb(ls.ts_attn_down, true, ls.s_attn_down, eng.LR, eng.W, 0, 1, eng.LR);
            const pc_ai: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ls.s_attn_inj, &pc_ai, @sizeOf(PcBf16M2), eng.S, 1, 1);
            c.tf_vk_l0_barrier(vk);
        }
        eng.dispatchHcUpM2(ls.ts_attn_up, ls.s_attn_up, ls.s_attn_up_v2, ls.s_attn_up_t1);

        // Only inside stepPair's per-layer buffers, whose pool was reset in the same buffer (gp_front_armed).
        const gp = eng.gp_front_armed;
        const lgp = eng.lora_gp_armed;
        const tb = eng.lora_ts_base;
        if (gp) c.tf_vk_l0_ts(vk, 4);
        const fuse_wbn = eng.canFuseLoraWbnormM2(ls);
        if (ls.is_linear) {
            if (lgp) c.tf_vk_l0_ts(vk, tb + 0);
            const proj_has_rot = if (ls.s_gdn_proj >= 0) ls.ts_gdn_proj else (ls.ts_qkv or ls.ts_z or ls.ts_b or ls.ts_a);
            const overlap_in_z = eng.p953_lora_ovl and proj_has_rot;
            var has_in_z: bool = false;
            if (!overlap_in_z) has_in_z = eng.dispatchLoraInProjZANb(ls, 2, 0, false);
            if (ls.s_gdn_proj >= 0) {
                const n_proj = eng.CH + eng.VW + 2 * eng.VH;
                if (ls.ts_gdn_proj) eng.bodyRot(eng.s_body_rot_mixed, eng.D, 2048, 2);
                if (overlap_in_z) has_in_z = eng.dispatchLoraInProjZANb(ls, 2, 0, false);
                eng.dispatchDenseM2Nb(ls.ts_gdn_proj, false, ls.s_gdn_proj, n_proj, eng.D, 0, 0, eng.PW_STRIDE);
            } else {
                if (ls.ts_qkv or ls.ts_z or ls.ts_b or ls.ts_a) eng.bodyRot(eng.s_body_rot_mixed, eng.D, 2048, 2);
                if (overlap_in_z) has_in_z = eng.dispatchLoraInProjZANb(ls, 2, 0, false);
                eng.dispatchDenseM2Nb(ls.ts_qkv, false, ls.s_qkv, eng.CH, eng.D, 0, 0, eng.PW_STRIDE);
                eng.dispatchDenseM2Nb(ls.ts_z, false, ls.s_z, eng.VW, eng.D, eng.CH, 0, eng.PW_STRIDE);
                eng.dispatchDenseM2Nb(ls.ts_b, false, ls.s_b, eng.VH, eng.D, eng.CH + eng.VW, 0, eng.PW_STRIDE);
                eng.dispatchDenseM2Nb(ls.ts_a, false, ls.s_a, eng.VH, eng.D, eng.CH + eng.VW + eng.VH, 0, eng.PW_STRIDE);
            }
            c.tf_vk_l0_barrier(vk);
            if (lgp) c.tf_vk_l0_ts(vk, tb + 1);
            const fuse_in_z = has_in_z and (ls.s_gdn_recur_m2_lora >= 0);
            const pc_gf: PcGdnFrontM2 = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .conv_bf16 = @intFromBool(eng.conv_bf16), .cur_bank = eng.cur_bank, .x_stride = eng.PW_STRIDE };
            if (has_in_z and !fuse_in_z) {
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_GDN_FRONT_M2, ls.s_gdn_front, &pc_gf, @sizeOf(PcGdnFrontM2), eng.CH / 128, 1, 1);
                _ = eng.dispatchLoraInProjZBNb(ls, 2, 0, false);
                c.tf_vk_l0_barrier(vk);
            } else {
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_FRONT_M2, ls.s_gdn_front, &pc_gf, @sizeOf(PcGdnFrontM2), eng.CH / 128, 1, 1);
            }
            if (lgp) c.tf_vk_l0_ts(vk, tb + 2);
            eng.dispatchGdnRecurM2(ls, commit_both);
            if (lgp) c.tf_vk_l0_ts(vk, tb + 3);
            eng.dispatchHereticAttnCol(ls, 2);
            if (lgp) c.tf_vk_l0_ts(vk, tb + 4);
            const overlap_out = eng.p953_lora_ovl and ls.ts_wout;
            var has_out: bool = false;
            if (!overlap_out) has_out = eng.dispatchLoraAttnOutANb(ls, 2, 0, false);
            if (ls.ts_wout) eng.bodyRot(eng.s_body_rot_gdn_out, eng.VW, 2048, 2);
            if (overlap_out) has_out = eng.dispatchLoraAttnOutANb(ls, 2, 0, false);
            eng.dispatchDenseM2Nb(ls.ts_wout, false, ls.s_wout, eng.D, eng.VW, 0, 0, eng.D);
            c.tf_vk_l0_barrier(vk);
            if (lgp) c.tf_vk_l0_ts(vk, tb + 5);
            if (lgp) c.tf_vk_l0_ts(vk, tb + 6);
            if (has_out and !fuse_wbn) eng.dispatchLoraAttnOutB(ls, 2, 0, false);
            if (lgp) c.tf_vk_l0_ts(vk, tb + 7);
            eng.dispatchHereticAttnProj(ls, 2, 0, false);
        } else {
            if (lgp) {
                c.tf_vk_l0_ts(vk, tb + 0);
                c.tf_vk_l0_ts(vk, tb + 1);
                c.tf_vk_l0_ts(vk, tb + 2);
                c.tf_vk_l0_ts(vk, tb + 3);
            }
            if (ls.s_qsa_qkv >= 0) {
                if (ls.ts_qsa_qkv) eng.bodyRot(eng.s_body_rot_mixed, eng.D, 2048, 2);
                eng.dispatchDenseM2(ls.ts_qsa_qkv, false, ls.s_qsa_qkv, eng.QSA_PW, eng.D, 0, 0, eng.QSA_PW);
            } else {
                if (ls.ts_q or ls.ts_k or ls.ts_v) eng.bodyRot(eng.s_body_rot_mixed, eng.D, 2048, 2);
                eng.dispatchDenseM2Nb(ls.ts_q, false, ls.s_q, eng.NQ * 2 * eng.HD, eng.D, 0, 0, eng.QSA_PW);
                eng.dispatchDenseM2Nb(ls.ts_k, true, ls.s_k, eng.NKV * eng.HD, eng.D, eng.NQ * 2 * eng.HD, 0, eng.QSA_PW);
                eng.dispatchDenseM2Nb(ls.ts_v, true, ls.s_v, eng.NKV * eng.HD, eng.D, eng.NQ * 2 * eng.HD + eng.NKV * eng.HD, 0, eng.QSA_PW);
                c.tf_vk_l0_barrier(vk);
            }
            const sc = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD)));
            if (ls.s_qsa_prep_m2 >= 0 and ls.s_qsa_attn_m2 >= 0) {
                const pc_qp: PcQsaPrepMb = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos0 = eng.pos, .n_tok = 2, .qsa_pw = eng.QSA_PW, .eps = eng.mc.eps, .log2base = eng.log2_theta, .tok_off = 0 };
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_PREP_MB, ls.s_qsa_prep_m2, &pc_qp, @sizeOf(PcQsaPrepMb), eng.NQ + eng.NKV, 2, 1);
                const pc_qa: PcQsaAttnMb = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .pos0 = eng.pos, .n_tok = 2, .qsa_pw = eng.QSA_PW, .scale = sc, .tok_off = 0 };
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_ATTN_MB, ls.s_qsa_attn_m2, &pc_qa, @sizeOf(PcQsaAttnMb), eng.NQ, 1, 1);
            } else {
                const pc_qp0: PcQsaPrep = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos = eng.pos, .eps = eng.mc.eps, .log2base = eng.log2_theta };
                const pc_qp1: PcQsaPrep = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos = eng.pos + 1, .eps = eng.mc.eps, .log2base = eng.log2_theta };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_PREP, ls.s_qsa_prep, &pc_qp0, @sizeOf(PcQsaPrep), eng.NQ + eng.NKV, 1, 1);
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_PREP, ls.s_qsa_prep_t1, &pc_qp1, @sizeOf(PcQsaPrep), eng.NQ + eng.NKV, 1, 1);
                c.tf_vk_l0_barrier(vk);
                const pc_qa0: PcQsaAttn = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .ntok = eng.pos + 1, .scale = sc };
                const pc_qa1: PcQsaAttn = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .ntok = eng.pos + 2, .scale = sc };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_ATTN, ls.s_qsa_attn, &pc_qa0, @sizeOf(PcQsaAttn), eng.NQ, 1, 1);
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_ATTN, ls.s_qsa_attn_t1, &pc_qa1, @sizeOf(PcQsaAttn), eng.NQ, 1, 1);
                c.tf_vk_l0_barrier(vk);
            }
            eng.dispatchHereticAttnCol(ls, 2);
            if (lgp) c.tf_vk_l0_ts(vk, tb + 4);
            const overlap_out = eng.p953_lora_ovl and ls.ts_wout;
            var has_out: bool = false;
            if (!overlap_out) has_out = eng.dispatchLoraAttnOutANb(ls, 2, 0, false);
            if (ls.ts_wout) eng.bodyRot(eng.s_body_rot_qsa_out, eng.NQ * eng.HD, 2048, 2);
            if (overlap_out) has_out = eng.dispatchLoraAttnOutANb(ls, 2, 0, false);
            eng.dispatchDenseM2Nb(ls.ts_wout, false, ls.s_wout, eng.D, eng.NQ * eng.HD, 0, 0, eng.D);
            c.tf_vk_l0_barrier(vk);
            if (lgp) c.tf_vk_l0_ts(vk, tb + 5);
            if (lgp) c.tf_vk_l0_ts(vk, tb + 6);
            if (has_out and !fuse_wbn) eng.dispatchLoraAttnOutB(ls, 2, 0, false);
            if (lgp) c.tf_vk_l0_ts(vk, tb + 7);
            eng.dispatchHereticAttnProj(ls, 2, 0, false);
        }

        if (gp) c.tf_vk_l0_ts(vk, 5);
        if (lgp) c.tf_vk_l0_ts(vk, tb + 8);
        eng.dispatchMlpWbNormM2(ls, 2, fuse_wbn);
        if (lgp) c.tf_vk_l0_ts(vk, tb + 9);
        if (eng.canFuseSnInj(ls.ts_mlp_down, ls.s_mlp_down_inj)) {
            const pc_di: PcP953SnInjM2 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR, .inj_stride = INJ_STRIDE_B / 2 };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_P953_GEMV_SN_INJ_M2, ls.s_mlp_down_inj, &pc_di, @sizeOf(PcP953SnInjM2), (eng.LR + 1) / 2 + eng.S, 1, 1);
        } else {
            eng.dispatchDenseM2Nb(ls.ts_mlp_down, true, ls.s_mlp_down, eng.LR, eng.W, 0, 1, eng.LR);
            const pc_mi: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ls.s_mlp_inj, &pc_mi, @sizeOf(PcBf16M2), eng.S, 1, 1);
            c.tf_vk_l0_barrier(vk);
        }
        const did_up_rot = pre_rot_moe and eng.canFuseHcUpRotM2(ls);
        if (did_up_rot) {
            const pc_ur: PcUpMixRot = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR, .inv_sqrt_128 = 1.0 / @sqrt(@as(f32, 128.0)) };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_P953_ROT_M2, ls.s_mlp_up_rot, &pc_ur, @sizeOf(PcUpMixRot), eng.D / 128, 1, 1);
        } else {
            eng.dispatchHcUpM2(ls.ts_mlp_up, ls.s_mlp_up, ls.s_mlp_up_v2, ls.s_mlp_up_t1);
        }
        if (gp) c.tf_vk_l0_ts(vk, 6);
        const pc_rl_m2: PcRouterLogitsM2 = .{ .k = eng.D, .experts = eng.NE, .out_stride = RLOG_STRIDE_B / 4 };
        const r_wg: u32 = (eng.NE + 2) / 2;
        const pf_this = (eng.pfActive() and ls.s_pf_router_logits >= 0);
        const use_dual_router = eng.p953_fuse_v2 and pf_this and ls.s_router_logits_dual >= 0 and eng.s_route_topk_m2_dual >= 0;
        if (use_dual_router) {
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTER_LOGITS_M2_DUAL, ls.s_router_logits_dual, &pc_rl_m2, @sizeOf(PcRouterLogitsM2), r_wg, 1, 1);
        } else {
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTER_LOGITS_M2, ls.s_router_logits, &pc_rl_m2, @sizeOf(PcRouterLogitsM2), r_wg, 1, 1);
            if (pf_this) {
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTER_LOGITS_M2, ls.s_pf_router_logits, &pc_rl_m2, @sizeOf(PcRouterLogitsM2), r_wg, 1, 1);
            }
        }
        if (pre_rot_moe) {
            if (!did_up_rot) {
                const pc_ri: PcTsRot = .{ .len = eng.D, .n = eng.ts_rot_in, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_in))) };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_TS_ROT_BF16, eng.s_ts_rot_in, &pc_ri, @sizeOf(PcTsRot), eng.D / eng.ts_rot_in, 2, 1);
            }
            eng.bodyRotNb(eng.s_body_rot_mixed, eng.D, 2048, 2);
            _ = eng.dispatchLoraShGuaANb(ls, 2, false);
        }
        c.tf_vk_l0_barrier(vk);
        if (use_dual_router) {
            const pc_tk_dual: PcRouteTopkDual = .{
                .experts = eng.NE,
                .topk = eng.TK,
                .log_stride = RLOG_STRIDE_B / 4,
                .pick_stride = PICKS_STRIDE_B / 4,
                .norm_k = eng.TOPK_NORM_K,
                .keep_cur = eng.keepOf(ls.layer_idx),
                .keep_pf = eng.keepOf(ls.layer_idx + 1),
            };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK_M2_DUAL, eng.s_route_topk_m2_dual, &pc_tk_dual, @sizeOf(PcRouteTopkDual), 2, 2, 1);
        } else if (eng.s_route_topk_m2 >= 0) {
            const pc_tk_m2: PcRouteTopkMb = .{ .experts = eng.NE, .topk = eng.TK, .log_stride = RLOG_STRIDE_B / 4, .pick_stride = PICKS_STRIDE_B / 4, .n_tok = 2, .tok_off = 0, .norm_k = eng.TOPK_NORM_K, .keep = eng.keepOf(ls.layer_idx) };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK_MB, eng.s_route_topk_m2, &pc_tk_m2, @sizeOf(PcRouteTopkMb), 2, 1, 1);
            if (pf_this) {
                const pc_pf_m2: PcRouteTopkMb = .{ .experts = eng.NE, .topk = eng.TK, .log_stride = RLOG_STRIDE_B / 4, .pick_stride = PICKS_STRIDE_B / 4, .n_tok = 2, .tok_off = 0, .norm_k = 0, .keep = eng.keepOf(ls.layer_idx + 1) };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK_MB, eng.s_pf_topk_m2, &pc_pf_m2, @sizeOf(PcRouteTopkMb), 2, 1, 1);
            }
        } else {
            const pc_tk: PcRouteTopk = .{ .experts = eng.NE, .topk = eng.TK, .norm_k = eng.TOPK_NORM_K, .keep = eng.keepOf(ls.layer_idx) };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_route_topk, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_route_topk_t1, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
            if (pf_this) {
                const pc_pf: PcRouteTopk = .{ .experts = eng.NE, .topk = eng.TK, .norm_k = 0, .keep = eng.keepOf(ls.layer_idx + 1) };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_pf_topk, &pc_pf, @sizeOf(PcRouteTopk), 1, 1, 1);
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_pf_topk_t1, &pc_pf, @sizeOf(PcRouteTopk), 1, 1, 1);
            }
        }
    }

    /// Speculatively chains one full zero-miss layer (moe[Lc] + front[Lc+1]) inside the current command buffer
    /// using vkCmdDispatchIndirect. If ANY expert of Lc misses in K2S, ts_chain_plan_m2 zeroes all indirect grids
    /// so every dispatch below executes 0 workgroups (100% hardware no-op, zero state mutation!).
    fn recordChainLayerM2(eng: *VkQwen4Engine, Lc: usize, slot: u32) void {
        const vk = eng.vk;
        const ls = eng.layers[Lc];
        const ls_next = eng.layers[Lc + 1];
        const ibuf = eng.b_ind_chain.id;
        const sb: u64 = @as(u64, slot) * 640;
        const body_ts = eng.body_all_ts;
        const body_fuse_hc_up = body_ts and eng.p953_fuse_hc_up;
        const body_lora_ovl = body_ts and eng.p953_lora_ovl;
        const body_gemv_8r = body_ts and eng.p953GemvM2Is8r();
        const body_sn_2r = body_ts and (eng.p953_sn_v2 == 2);
        const body_sn_4r = body_ts and (eng.p953_sn_v2 == 3);
        const body_fuse_v2 = body_ts and eng.p953_fuse_v2 and body_sn_2r and eng.S == 4 and eng.D == 2048 and eng.MI == 512 and eng.LR == 256 and eng.ts_rot_in == 128 and eng.ts_rot_mid == 128;
        const body_sh_dn_8r = body_ts and ((eng.p953_sh_v2 and eng.s_body_rot_sh_act >= 0) or body_fuse_v2);
        const body_mlp_rot = body_ts and eng.canFuseP953MlpRot(ls) and eng.canFuseP953MlpRot(ls_next);
        const fuse_sh_rot = eng.canFuseShDownRot512(ls);
        const p_dense_m2: u32 = if (body_ts) eng.p953GemvM2Pipe() else eng.p_gemv_m2;
        const p_dense_sn_m2: u32 = if (body_ts) eng.p953GemvSnM2Pipe() else eng.p_gemv_sn_m2;
        const p_norm_m2: u32 = if (body_ts) c.VK_PIPE_HC_WB_NORM_ROT else c.VK_PIPE_HC_WB_NORM_M2;
        const p_hc_up_m2: u32 = if (body_fuse_hc_up) c.VK_PIPE_HC_UP_MIX_P953_M2_V2 else if (body_ts) eng.p953HcUpUnfusedM2Pipe() else c.VK_PIPE_HC_UP_MIX_Q4_M2;
        const p_rot_2048: u32 = eng.p953Rot2048Pipe();
        const attn_out_dim: u32 = if (ls_next.is_linear) eng.VW else eng.NQ * eng.HD;

        // Ensure route_topk_m2 of Lc finished writing b_picks before ts_chain_plan_m2 reads it.
        c.tf_vk_l0_barrier(vk);
        const sc_l = eng.hasSidecarsForLayer(Lc);
        const pc_cp: PcChainPlanM2 = .{
            .layer = @intCast(Lc),
            .slot = slot,
            .topk = eng.TK,
            .pick_stride = PICKS_STRIDE_B / 4,
            .D = eng.D,
            .MI = eng.MI,
            .S = eng.S,
            .LR = eng.LR,
            .CH = eng.CH,
            .VH = eng.VH,
            .NQ = eng.NQ,
            .NKV = eng.NKV,
            .NE = eng.NE,
            .gdn_proj_gx = if (body_ts) eng.p953GemvM2Grid(eng.CH + eng.VW + 2 * eng.VH) else eng.gemvGrid(eng.CH + eng.VW + 2 * eng.VH),
            .qsa_qkv_gx = if (body_ts) eng.p953GemvM2Grid(eng.QSA_PW) else eng.gemvGrid(eng.QSA_PW),
            .rot_in = eng.ts_rot_in,
            .rot_mid = eng.ts_rot_mid,
            .sc_gu_gx = if (sc_l) eng.ts_max_gu_rank >> 5 else 0,
            .sc_dn_gx = if (sc_l) eng.ts_max_dn_rank >> 1 else 0,
            .lora_rank = if (eng.lora_state) |*lst| lst.adapter.max_rank else 0,
            .body_flags = (if (body_ts) @as(u32, 1) else 0) |
                (if (body_gemv_8r) @as(u32, 4) else 0) |
                (if (body_mlp_rot) @as(u32, 8) else 0) |
                (if (body_sn_2r) @as(u32, 16) else 0) |
                (if (body_fuse_hc_up) @as(u32, 32) else 0) |
                (if (body_sh_dn_8r) @as(u32, 64) else 0) |
                (if (body_fuse_v2) @as(u32, 128) else 0) |
                (if (body_sn_4r) @as(u32, 256) else 0),
            .lm_spec_gx = 0,
            .attn_rot_gx = attn_out_dim / 2048,
        };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_TS_CHAIN_PLAN_M2, eng.s_chain_plan, &pc_cp, @sizeOf(PcChainPlanM2), 1, 1, 1);
        c.tf_vk_l0_barrier_ind(vk);

        // MoE of Lc (all indirect, 0 extra LoRA barriers; fuses MLP writeback into front[Lc+1]'s hc_wb_norm_m2/rot!)
        const pc_ri: PcTsRot = .{ .len = eng.D, .n = eng.ts_rot_in, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_in))) };
        const pc_gu: PcTsM2 = .{ .n_uniq = 16, .topk = eng.TK, .n = eng.MI, .k = eng.D };
        const sh_ovl_sc = body_mlp_rot and sc_l and eng.ts_max_gu_rank > 0;
        if (sh_ovl_sc) {
            // Stage 1: overlap shared_gua (128 WGs) with low-occupancy ts_sc_proj_m2(gu) (~24 WGs)!
            const pp_gu: PcScProjM2 = .{ .n_uniq = 16, .topk = eng.TK, .k = eng.D, .other_dim = eng.MI, .mode = 0 };
            c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_SC_PROJ_M2, eng.s_ts_sc_proj_gu_chain[slot], &pp_gu, @sizeOf(PcScProjM2), ibuf, sb + 24 * 16);
            eng.dispatchSharedGuaIndNb(ls, ibuf, sb);
            c.tf_vk_l0_barrier(vk);
            // Stage 2: b_sh_act is ready & b_lora_h is free -> overlap s_body_rot_sh_act + lora_sh_down_a with ts_gate_up_m2_sc!
            c.tf_vk_l0_dispatch_ind_nb(vk, eng.tsPipeGuM2Sc(), eng.s_ts_gu_chain_sc[slot], &pc_gu, @sizeOf(PcTsM2), ibuf, sb + 1 * 16);
            if (!fuse_sh_rot and body_ts and eng.s_body_rot_sh_act >= 0) {
                const pr_sh: PcTsRot = .{ .len = eng.MI, .n = 512, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 512.0)) };
                c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_ROT_BF16, eng.s_body_rot_sh_act, &pr_sh, @sizeOf(PcTsRot), ibuf, sb + 34 * 16);
            }
            eng.dispatchLoraShDownAIndNb(ls, ibuf, sb);
            c.tf_vk_l0_barrier(vk);
        } else if (body_mlp_rot) {
            if (sc_l) {
                c.tf_vk_l0_dispatch_ind_nb(vk, eng.tsPipeGuM2Sc(), eng.s_ts_gu_chain_sc[slot], &pc_gu, @sizeOf(PcTsM2), ibuf, sb + 1 * 16);
            } else {
                c.tf_vk_l0_dispatch_ind_nb(vk, eng.tsPipeGuM2(), eng.s_ts_gu_chain[slot], &pc_gu, @sizeOf(PcTsM2), ibuf, sb + 1 * 16);
            }
            eng.dispatchSharedGuaIndNb(ls, ibuf, sb);
            c.tf_vk_l0_barrier(vk);
        } else if (sc_l and eng.ts_max_gu_rank > 0) {
            c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_ROT_BF16, eng.s_ts_rot_in, &pc_ri, @sizeOf(PcTsRot), ibuf, sb + 0 * 16);
            if (body_ts) {
                const pr_m: PcTsRot = .{ .len = eng.D, .n = 2048, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 2048.0)) };
                c.tf_vk_l0_dispatch_ind_nb(vk, p_rot_2048, eng.s_body_rot_mixed, &pr_m, @sizeOf(PcTsRot), ibuf, sb + 31 * 16);
            }
            c.tf_vk_l0_barrier(vk);
            const pp_gu: PcScProjM2 = .{ .n_uniq = 16, .topk = eng.TK, .k = eng.D, .other_dim = eng.MI, .mode = 0 };
            c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_SC_PROJ_M2, eng.s_ts_sc_proj_gu_chain[slot], &pp_gu, @sizeOf(PcScProjM2), ibuf, sb + 24 * 16);
            eng.dispatchLoraShGuaAIndNb(ls, ibuf, sb);
            c.tf_vk_l0_barrier(vk);
            c.tf_vk_l0_dispatch_ind_nb(vk, eng.tsPipeGuM2Sc(), eng.s_ts_gu_chain_sc[slot], &pc_gu, @sizeOf(PcTsM2), ibuf, sb + 1 * 16);
            eng.dispatchSharedGuaIndNb(ls, ibuf, sb);
            c.tf_vk_l0_barrier(vk);
        } else {
            eng.dispatchLoraShGuaAIndNb(ls, ibuf, sb);
            c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_ROT_BF16, eng.s_ts_rot_in, &pc_ri, @sizeOf(PcTsRot), ibuf, sb + 0 * 16);
            if (body_ts) {
                const pr_m: PcTsRot = .{ .len = eng.D, .n = 2048, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 2048.0)) };
                c.tf_vk_l0_dispatch_ind_nb(vk, p_rot_2048, eng.s_body_rot_mixed, &pr_m, @sizeOf(PcTsRot), ibuf, sb + 31 * 16);
            }
            c.tf_vk_l0_barrier(vk);
            if (sc_l) {
                c.tf_vk_l0_dispatch_ind_nb(vk, eng.tsPipeGuM2Sc(), eng.s_ts_gu_chain_sc[slot], &pc_gu, @sizeOf(PcTsM2), ibuf, sb + 1 * 16);
            } else {
                c.tf_vk_l0_dispatch_ind_nb(vk, eng.tsPipeGuM2(), eng.s_ts_gu_chain[slot], &pc_gu, @sizeOf(PcTsM2), ibuf, sb + 1 * 16);
            }
            eng.dispatchSharedGuaIndNb(ls, ibuf, sb);
            c.tf_vk_l0_barrier(vk);
        }
        const pc_rm: PcTsRot = .{ .len = eng.MI, .n = eng.ts_rot_mid, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_mid))) };
        const pc_dn: PcTsM2 = .{ .n_uniq = 16, .topk = eng.TK, .n = eng.D, .k = eng.MI };
        var sh_dn_fused = false;
        const fuse_rot_sc_dn = body_fuse_v2 and sc_l and eng.ts_max_dn_rank > 0 and eng.s_ts_rot_sc_dn_chain[slot] >= 0;
        if (sh_ovl_sc) {
            if (fuse_rot_sc_dn) {
                const pr_sc: PcRotScDnM2 = .{ .n_uniq = 16, .topk = eng.TK, .k = eng.MI, .other_dim = eng.D, .inv_sqrt_128 = 1.0 / @sqrt(@as(f32, 128.0)) };
                c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_ROT_SC_DN_M2, eng.s_ts_rot_sc_dn_chain[slot], &pr_sc, @sizeOf(PcRotScDnM2), ibuf, sb + 38 * 16);
                sh_dn_fused = eng.dispatchShDownM2IndNb(ls, ibuf, sb);
                c.tf_vk_l0_barrier(vk);
            } else if (eng.ts_max_dn_rank > 0) {
                c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_TS_ROT_F32, eng.s_ts_rot_mid, &pc_rm, @sizeOf(PcTsRot), ibuf, sb + 3 * 16);
                const pp_dn: PcScProjM2 = .{ .n_uniq = 16, .topk = eng.TK, .k = eng.MI, .other_dim = eng.D, .mode = 1 };
                c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_SC_PROJ_M2, eng.s_ts_sc_proj_dn_chain[slot], &pp_dn, @sizeOf(PcScProjM2), ibuf, sb + 25 * 16);
                sh_dn_fused = eng.dispatchShDownM2IndNb(ls, ibuf, sb);
                c.tf_vk_l0_barrier(vk);
            } else {
                c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_ROT_F32, eng.s_ts_rot_mid, &pc_rm, @sizeOf(PcTsRot), ibuf, sb + 3 * 16);
                sh_dn_fused = eng.dispatchShDownM2IndNb(ls, ibuf, sb);
                c.tf_vk_l0_barrier(vk);
            }
            c.tf_vk_l0_dispatch_ind(vk, eng.tsPipeDnM2Sc(), eng.s_ts_dn_chain_sc[slot], &pc_dn, @sizeOf(PcTsM2), ibuf, sb + 4 * 16);
        } else if (sc_l and eng.ts_max_dn_rank > 0) {
            if (!fuse_sh_rot and body_ts and eng.s_body_rot_sh_act >= 0) {
                const pr_sh: PcTsRot = .{ .len = eng.MI, .n = 512, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 512.0)) };
                c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_ROT_BF16, eng.s_body_rot_sh_act, &pr_sh, @sizeOf(PcTsRot), ibuf, sb + 34 * 16);
            }
            if (fuse_rot_sc_dn) {
                eng.dispatchLoraShDownAIndNb(ls, ibuf, sb);
                const pr_sc: PcRotScDnM2 = .{ .n_uniq = 16, .topk = eng.TK, .k = eng.MI, .other_dim = eng.D, .inv_sqrt_128 = 1.0 / @sqrt(@as(f32, 128.0)) };
                c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_TS_ROT_SC_DN_M2, eng.s_ts_rot_sc_dn_chain[slot], &pr_sc, @sizeOf(PcRotScDnM2), ibuf, sb + 38 * 16);
            } else {
                c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_TS_ROT_F32, eng.s_ts_rot_mid, &pc_rm, @sizeOf(PcTsRot), ibuf, sb + 3 * 16);
                const pp_dn: PcScProjM2 = .{ .n_uniq = 16, .topk = eng.TK, .k = eng.MI, .other_dim = eng.D, .mode = 1 };
                c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_SC_PROJ_M2, eng.s_ts_sc_proj_dn_chain[slot], &pp_dn, @sizeOf(PcScProjM2), ibuf, sb + 25 * 16);
                eng.dispatchLoraShDownAIndNb(ls, ibuf, sb);
                c.tf_vk_l0_barrier(vk);
            }
            c.tf_vk_l0_dispatch_ind_nb(vk, eng.tsPipeDnM2Sc(), eng.s_ts_dn_chain_sc[slot], &pc_dn, @sizeOf(PcTsM2), ibuf, sb + 4 * 16);
            sh_dn_fused = eng.dispatchShDownM2IndNb(ls, ibuf, sb);
            c.tf_vk_l0_barrier(vk);
        } else {
            if (!fuse_sh_rot and body_ts and eng.s_body_rot_sh_act >= 0) {
                const pr_sh: PcTsRot = .{ .len = eng.MI, .n = 512, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 512.0)) };
                c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_ROT_BF16, eng.s_body_rot_sh_act, &pr_sh, @sizeOf(PcTsRot), ibuf, sb + 34 * 16);
            }
            eng.dispatchLoraShDownAIndNb(ls, ibuf, sb);
            c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_TS_ROT_F32, eng.s_ts_rot_mid, &pc_rm, @sizeOf(PcTsRot), ibuf, sb + 3 * 16);
            if (sc_l) {
                c.tf_vk_l0_dispatch_ind_nb(vk, eng.tsPipeDnM2Sc(), eng.s_ts_dn_chain_sc[slot], &pc_dn, @sizeOf(PcTsM2), ibuf, sb + 4 * 16);
            } else {
                c.tf_vk_l0_dispatch_ind_nb(vk, eng.tsPipeDnM2(), eng.s_ts_dn_chain[slot], &pc_dn, @sizeOf(PcTsM2), ibuf, sb + 4 * 16);
            }
            sh_dn_fused = eng.dispatchShDownM2IndNb(ls, ibuf, sb);
            c.tf_vk_l0_barrier(vk);
        }
        if (!sh_dn_fused) eng.dispatchLoraShDownBInd(ls, ibuf, sb);
        const body_comb_wb = body_fuse_v2 and !eng.hasHereticMoeCombineForLayer(Lc) and ls_next.s_attn_norm_comb >= 0;
        if (!body_comb_wb) eng.dispatchMoeCombineInd(Lc, ibuf, sb);

        // Front of Lc+1 (all indirect, 0 extra LoRA barriers, starting with fused writeback+attn_norm do_wb=1!)
        if (body_comb_wb) {
            const pc_wbc: PcWbNormComb = .{ .hidden = eng.D, .streams = eng.S, .topk = eng.TK, .wt_stride = PICKS_STRIDE_B / 4, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
            c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_HC_WB_NORM_ROT_COMBINE, ls_next.s_attn_norm_comb, &pc_wbc, @sizeOf(PcWbNormComb), ibuf, sb + 7 * 16);
        } else {
            const pc_an: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
            c.tf_vk_l0_dispatch_ind(vk, p_norm_m2, ls_next.s_attn_norm, &pc_an, @sizeOf(PcWbNormM2), ibuf, sb + 7 * 16);
        }
        if (body_fuse_v2 and ls_next.s_attn_down_inj >= 0) {
            const pc_di: PcP953SnInjM2 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR, .inj_stride = INJ_STRIDE_B / 2 };
            c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_P953_GEMV_SN_INJ_M2, ls_next.s_attn_down_inj, &pc_di, @sizeOf(PcP953SnInjM2), ibuf, sb + 8 * 16);
        } else {
            const pc_ad: PcQ8M2 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR };
            c.tf_vk_l0_dispatch_ind_nb(vk, p_dense_sn_m2, ls_next.s_attn_down, &pc_ad, @sizeOf(PcQ8M2), ibuf, sb + 8 * 16);
            const pc_ai: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
            c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ls_next.s_attn_inj, &pc_ai, @sizeOf(PcBf16M2), ibuf, sb + 9 * 16);
            c.tf_vk_l0_barrier(vk);
        }
        if (body_ts and !body_fuse_hc_up) {
            const pr_l: PcTsRot = .{ .len = eng.LR, .n = 256, .inv_sqrt_n = 1.0 / 16.0 };
            c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_TS_ROT_BF16, eng.s_body_rot_low, &pr_l, @sizeOf(PcTsRot), ibuf, sb + 35 * 16);
        }
        const pc_au: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch_ind(vk, p_hc_up_m2, if (body_fuse_hc_up) ls_next.s_attn_up_v2 else ls_next.s_attn_up, &pc_au, @sizeOf(PcUpMix), ibuf, sb + 10 * 16);

        const fuse_wbn_next = eng.canFuseLoraWbnormM2(ls_next);
        if (ls_next.is_linear) {
            if (!body_lora_ovl) eng.dispatchLoraInProjZAIndNb(ls_next, ibuf, sb);
            if (body_ts) {
                const pr_m: PcTsRot = .{ .len = eng.D, .n = 2048, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 2048.0)) };
                c.tf_vk_l0_dispatch_ind(vk, p_rot_2048, eng.s_body_rot_mixed, &pr_m, @sizeOf(PcTsRot), ibuf, sb + 31 * 16);
            }
            if (body_lora_ovl) eng.dispatchLoraInProjZAIndNb(ls_next, ibuf, sb);
            const n_proj = eng.CH + eng.VW + 2 * eng.VH;
            const pc_proj: PcQ8M2 = .{ .n = n_proj, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE };
            c.tf_vk_l0_dispatch_ind_nb(vk, p_dense_m2, ls_next.s_gdn_proj, &pc_proj, @sizeOf(PcQ8M2), ibuf, sb + 11 * 16);
            c.tf_vk_l0_barrier(vk);
            const pc_gf: PcGdnFrontM2 = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .conv_bf16 = @intFromBool(eng.conv_bf16), .cur_bank = eng.cur_bank, .x_stride = eng.PW_STRIDE };
            c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_GDN_FRONT_M2, ls_next.s_gdn_front, &pc_gf, @sizeOf(PcGdnFrontM2), ibuf, sb + 12 * 16);
            eng.dispatchGdnRecurM2Ind(ls_next, ibuf, sb);
            if (!body_lora_ovl) eng.dispatchLoraAttnOutAIndNb(ls_next, ibuf, sb);
            if (body_ts) {
                const pr_a: PcTsRot = .{ .len = eng.VW, .n = 2048, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 2048.0)) };
                c.tf_vk_l0_dispatch_ind(vk, p_rot_2048, eng.s_body_rot_gdn_out, &pr_a, @sizeOf(PcTsRot), ibuf, sb + 32 * 16);
            }
            if (body_lora_ovl) eng.dispatchLoraAttnOutAIndNb(ls_next, ibuf, sb);
            const pc_wo: PcQ8M2 = .{ .n = eng.D, .k = eng.VW, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D };
            c.tf_vk_l0_dispatch_ind_nb(vk, p_dense_m2, ls_next.s_wout, &pc_wo, @sizeOf(PcQ8M2), ibuf, sb + 5 * 16);
            c.tf_vk_l0_barrier(vk);
            if (!fuse_wbn_next) eng.dispatchLoraAttnOutBInd(ls_next, ibuf, sb);
            eng.dispatchHereticAttnProjInd(ls_next, ibuf, sb + 18 * 16);
        } else {
            if (body_ts) {
                const pr_m: PcTsRot = .{ .len = eng.D, .n = 2048, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 2048.0)) };
                c.tf_vk_l0_dispatch_ind(vk, p_rot_2048, eng.s_body_rot_mixed, &pr_m, @sizeOf(PcTsRot), ibuf, sb + 31 * 16);
            }
            const pc_qkv: PcQ8M2 = .{ .n = eng.QSA_PW, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.QSA_PW };
            c.tf_vk_l0_dispatch_ind(vk, p_dense_m2, ls_next.s_qsa_qkv, &pc_qkv, @sizeOf(PcQ8M2), ibuf, sb + 14 * 16);
            const sc = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD)));
            const pc_qp: PcQsaPrepMb = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos0 = eng.pos, .n_tok = 2, .qsa_pw = eng.QSA_PW, .eps = eng.mc.eps, .log2base = eng.log2_theta, .tok_off = 0 };
            c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_QSA_PREP_MB, ls_next.s_qsa_prep_m2, &pc_qp, @sizeOf(PcQsaPrepMb), ibuf, sb + 15 * 16);
            const pc_qa: PcQsaAttnMb = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .pos0 = eng.pos, .n_tok = 2, .qsa_pw = eng.QSA_PW, .scale = sc, .tok_off = 0 };
            c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_QSA_ATTN_MB, ls_next.s_qsa_attn_m2, &pc_qa, @sizeOf(PcQsaAttnMb), ibuf, sb + 16 * 16);
            if (!body_lora_ovl) eng.dispatchLoraAttnOutAIndNb(ls_next, ibuf, sb);
            if (body_ts) {
                const pr_a: PcTsRot = .{ .len = eng.NQ * eng.HD, .n = 2048, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 2048.0)) };
                c.tf_vk_l0_dispatch_ind(vk, p_rot_2048, eng.s_body_rot_qsa_out, &pr_a, @sizeOf(PcTsRot), ibuf, sb + 32 * 16);
            }
            if (body_lora_ovl) eng.dispatchLoraAttnOutAIndNb(ls_next, ibuf, sb);
            const pc_wo: PcQ8M2 = .{ .n = eng.D, .k = eng.NQ * eng.HD, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D };
            c.tf_vk_l0_dispatch_ind_nb(vk, p_dense_m2, ls_next.s_wout, &pc_wo, @sizeOf(PcQ8M2), ibuf, sb + 5 * 16);
            c.tf_vk_l0_barrier(vk);
            if (!fuse_wbn_next) eng.dispatchLoraAttnOutBInd(ls_next, ibuf, sb);
            eng.dispatchHereticAttnProjInd(ls_next, ibuf, sb + 18 * 16);
        }

        eng.dispatchMlpWbNormM2Ind(ls_next, ibuf, sb, fuse_wbn_next);
        if (body_fuse_v2 and ls_next.s_mlp_down_inj >= 0) {
            const pc_di: PcP953SnInjM2 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR, .inj_stride = INJ_STRIDE_B / 2 };
            c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_P953_GEMV_SN_INJ_M2, ls_next.s_mlp_down_inj, &pc_di, @sizeOf(PcP953SnInjM2), ibuf, sb + 8 * 16);
        } else {
            const pc_md: PcQ8M2 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR };
            c.tf_vk_l0_dispatch_ind_nb(vk, p_dense_sn_m2, ls_next.s_mlp_down, &pc_md, @sizeOf(PcQ8M2), ibuf, sb + 8 * 16);
            const pc_mi: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
            c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ls_next.s_mlp_inj, &pc_mi, @sizeOf(PcBf16M2), ibuf, sb + 9 * 16);
            c.tf_vk_l0_barrier(vk);
        }
        const did_up_rot_next = body_fuse_v2 and body_mlp_rot and ls_next.s_mlp_up_rot >= 0;
        if (did_up_rot_next) {
            const pc_ur: PcUpMixRot = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR, .inv_sqrt_128 = 1.0 / @sqrt(@as(f32, 128.0)) };
            c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_HC_UP_MIX_P953_ROT_M2, ls_next.s_mlp_up_rot, &pc_ur, @sizeOf(PcUpMixRot), ibuf, sb + 36 * 16);
        } else {
            if (body_ts and !body_fuse_hc_up) {
                const pr_l: PcTsRot = .{ .len = eng.LR, .n = 256, .inv_sqrt_n = 1.0 / 16.0 };
                c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_TS_ROT_BF16, eng.s_body_rot_low, &pr_l, @sizeOf(PcTsRot), ibuf, sb + 35 * 16);
            }
            const pc_mu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
            c.tf_vk_l0_dispatch_ind(vk, p_hc_up_m2, if (body_fuse_hc_up) ls_next.s_mlp_up_v2 else ls_next.s_mlp_up, &pc_mu, @sizeOf(PcUpMix), ibuf, sb + 10 * 16);
        }

        const pc_rl_m2: PcRouterLogitsM2 = .{ .k = eng.D, .experts = eng.NE, .out_stride = RLOG_STRIDE_B / 4 };
        const pf_this = (eng.pfActive() and ls_next.s_pf_router_logits >= 0 and eng.s_pf_topk_m2 >= 0);
        const use_dual_router = body_fuse_v2 and pf_this and ls_next.s_router_logits_dual >= 0 and eng.s_route_topk_m2_dual >= 0;
        if (use_dual_router) {
            c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_ROUTER_LOGITS_M2_DUAL, ls_next.s_router_logits_dual, &pc_rl_m2, @sizeOf(PcRouterLogitsM2), ibuf, sb + 17 * 16);
        } else {
            c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_ROUTER_LOGITS_M2, ls_next.s_router_logits, &pc_rl_m2, @sizeOf(PcRouterLogitsM2), ibuf, sb + 17 * 16);
            if (pf_this) {
                c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_ROUTER_LOGITS_M2, ls_next.s_pf_router_logits, &pc_rl_m2, @sizeOf(PcRouterLogitsM2), ibuf, sb + 17 * 16);
            }
        }
        if (body_mlp_rot) {
            if (!did_up_rot_next) {
                c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_ROT_BF16, eng.s_ts_rot_in, &pc_ri, @sizeOf(PcTsRot), ibuf, sb + 0 * 16);
            }
            const pr_m: PcTsRot = .{ .len = eng.D, .n = 2048, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 2048.0)) };
            c.tf_vk_l0_dispatch_ind_nb(vk, p_rot_2048, eng.s_body_rot_mixed, &pr_m, @sizeOf(PcTsRot), ibuf, sb + 31 * 16);
            eng.dispatchLoraShGuaAIndNb(ls_next, ibuf, sb);
        }
        c.tf_vk_l0_barrier(vk);
        if (use_dual_router) {
            const pc_tk_dual: PcRouteTopkDual = .{
                .experts = eng.NE,
                .topk = eng.TK,
                .log_stride = RLOG_STRIDE_B / 4,
                .pick_stride = PICKS_STRIDE_B / 4,
                .norm_k = eng.TOPK_NORM_K,
                .keep_cur = eng.keepOf(Lc + 1),
                .keep_pf = eng.keepOf(Lc + 2),
            };
            c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_ROUTE_TOPK_M2_DUAL, eng.s_route_topk_m2_dual, &pc_tk_dual, @sizeOf(PcRouteTopkDual), ibuf, sb + 39 * 16);
        } else {
            const pc_tk_m2: PcRouteTopkMb = .{ .experts = eng.NE, .topk = eng.TK, .log_stride = RLOG_STRIDE_B / 4, .pick_stride = PICKS_STRIDE_B / 4, .n_tok = 2, .tok_off = 0, .norm_k = eng.TOPK_NORM_K, .keep = eng.keepOf(Lc + 1) };
            c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_ROUTE_TOPK_MB, eng.s_route_topk_m2, &pc_tk_m2, @sizeOf(PcRouteTopkMb), ibuf, sb + 18 * 16);
            if (pf_this) {
                const pc_pf_m2: PcRouteTopkMb = .{ .experts = eng.NE, .topk = eng.TK, .log_stride = RLOG_STRIDE_B / 4, .pick_stride = PICKS_STRIDE_B / 4, .n_tok = 2, .tok_off = 0, .norm_k = 0, .keep = eng.keepOf(Lc + 2) };
                c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_ROUTE_TOPK_MB, eng.s_pf_topk_m2, &pc_pf_m2, @sizeOf(PcRouteTopkMb), ibuf, sb + 18 * 16);
            }
        }
    }

    /// Speculatively chains Layer 39 MoE + final HC + lm_head + argmax inside the current submit
    /// when all Layer 39 experts are hits and DRY penalties are inactive. Saves 1 full submit+wait!
    fn recordChainFinalM2(eng: *VkQwen4Engine, slot: u32) void {
        const vk = eng.vk;
        const ls = eng.layers[eng.mc.layers - 1];
        const ibuf = eng.b_ind_chain.id;
        const sb: u64 = @as(u64, slot) * 640;
        const body_ts = eng.body_all_ts;
        const head_ts = eng.ts_lm_head;
        const body_fuse_hc_up = body_ts and eng.p953_fuse_hc_up;
        const body_gemv_8r = body_ts and eng.p953GemvM2Is8r();
        const body_sn_2r = body_ts and (eng.p953_sn_v2 == 2);
        const body_sn_4r = body_ts and (eng.p953_sn_v2 == 3);
        const body_fuse_v2 = body_ts and eng.p953_fuse_v2 and body_sn_2r and eng.S == 4 and eng.D == 2048 and eng.MI == 512 and eng.LR == 256 and eng.ts_rot_in == 128 and eng.ts_rot_mid == 128;
        const body_sh_dn_8r = body_ts and ((eng.p953_sh_v2 and eng.s_body_rot_sh_act >= 0) or body_fuse_v2);
        const body_mlp_rot = body_ts and eng.canFuseP953MlpRot(ls);
        const fuse_sh_rot = eng.canFuseShDownRot512(ls);
        const p_dense_sn_m2: u32 = if (body_ts) eng.p953GemvSnM2Pipe() else eng.p_gemv_sn_m2;
        const p_norm_m2: u32 = if (body_ts) c.VK_PIPE_HC_WB_NORM_ROT else c.VK_PIPE_HC_WB_NORM_M2;
        const p_hc_up_m2: u32 = if (body_fuse_hc_up) c.VK_PIPE_HC_UP_MIX_P953_M2_V2 else if (body_ts) eng.p953HcUpUnfusedM2Pipe() else c.VK_PIPE_HC_UP_MIX_Q4_M2;
        const p_lm_m2: u32 = if (head_ts) eng.p953GemvM2Pipe() else eng.p_lm_m2;
        const p_rot_2048: u32 = eng.p953Rot2048Pipe();

        c.tf_vk_l0_barrier(vk);
        const Lf: usize = eng.mc.layers - 1;
        const sc_l = eng.hasSidecarsForLayer(Lf);
        const pc_cp: PcChainPlanM2 = .{
            .layer = @intCast(Lf),
            .slot = slot,
            .topk = eng.TK,
            .pick_stride = PICKS_STRIDE_B / 4,
            .D = eng.D,
            .MI = eng.MI,
            .S = eng.S,
            .LR = eng.LR,
            .CH = eng.CH,
            .VH = eng.VH,
            .NQ = eng.NQ,
            .NKV = eng.NKV,
            .NE = eng.NE,
            .gdn_proj_gx = if (body_ts) eng.p953GemvM2Grid(eng.CH + eng.VW + 2 * eng.VH) else eng.gemvGrid(eng.CH + eng.VW + 2 * eng.VH),
            .qsa_qkv_gx = eng.lmGridM2(eng.VOCAB),
            .rot_in = eng.ts_rot_in,
            .rot_mid = eng.ts_rot_mid,
            .sc_gu_gx = if (sc_l) eng.ts_max_gu_rank >> 5 else 0,
            .sc_dn_gx = if (sc_l) eng.ts_max_dn_rank >> 1 else 0,
            .lora_rank = if (eng.lora_state) |*lst| lst.adapter.max_rank else 0,
            .body_flags = (if (body_ts) @as(u32, 1) else 0) |
                (if (head_ts) @as(u32, 2) else 0) |
                (if (body_gemv_8r) @as(u32, 4) else 0) |
                (if (body_mlp_rot) @as(u32, 8) else 0) |
                (if (body_sn_2r) @as(u32, 16) else 0) |
                (if (body_fuse_hc_up) @as(u32, 32) else 0) |
                (if (body_sh_dn_8r) @as(u32, 64) else 0) |
                (if (body_fuse_v2) @as(u32, 128) else 0) |
                (if (body_sn_4r) @as(u32, 256) else 0),
            .lm_spec_gx = (eng.lm_spec_count + 1) / 2,
            .attn_rot_gx = 0,
        };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_TS_CHAIN_PLAN_M2, eng.s_chain_plan, &pc_cp, @sizeOf(PcChainPlanM2), 1, 1, 1);
        c.tf_vk_l0_barrier_ind(vk);

        const pc_ri: PcTsRot = .{ .len = eng.D, .n = eng.ts_rot_in, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_in))) };
        const pc_gu: PcTsM2 = .{ .n_uniq = 16, .topk = eng.TK, .n = eng.MI, .k = eng.D };
        const sh_ovl_sc = body_mlp_rot and sc_l and eng.ts_max_gu_rank > 0;
        if (sh_ovl_sc) {
            // Stage 1: overlap shared_gua (128 WGs) with low-occupancy ts_sc_proj_m2(gu) (~24 WGs)!
            const pp_gu: PcScProjM2 = .{ .n_uniq = 16, .topk = eng.TK, .k = eng.D, .other_dim = eng.MI, .mode = 0 };
            c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_SC_PROJ_M2, eng.s_ts_sc_proj_gu_chain[slot], &pp_gu, @sizeOf(PcScProjM2), ibuf, sb + 24 * 16);
            eng.dispatchSharedGuaIndNb(ls, ibuf, sb);
            c.tf_vk_l0_barrier(vk);
            // Stage 2: b_sh_act is ready & b_lora_h is free -> overlap s_body_rot_sh_act + lora_sh_down_a with ts_gate_up_m2_sc!
            c.tf_vk_l0_dispatch_ind_nb(vk, eng.tsPipeGuM2Sc(), eng.s_ts_gu_chain_sc[slot], &pc_gu, @sizeOf(PcTsM2), ibuf, sb + 1 * 16);
            if (!fuse_sh_rot and body_ts and eng.s_body_rot_sh_act >= 0) {
                const pr_sh: PcTsRot = .{ .len = eng.MI, .n = 512, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 512.0)) };
                c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_ROT_BF16, eng.s_body_rot_sh_act, &pr_sh, @sizeOf(PcTsRot), ibuf, sb + 34 * 16);
            }
            eng.dispatchLoraShDownAIndNb(ls, ibuf, sb);
            c.tf_vk_l0_barrier(vk);
        } else if (body_mlp_rot) {
            if (sc_l) {
                c.tf_vk_l0_dispatch_ind_nb(vk, eng.tsPipeGuM2Sc(), eng.s_ts_gu_chain_sc[slot], &pc_gu, @sizeOf(PcTsM2), ibuf, sb + 1 * 16);
            } else {
                c.tf_vk_l0_dispatch_ind_nb(vk, eng.tsPipeGuM2(), eng.s_ts_gu_chain[slot], &pc_gu, @sizeOf(PcTsM2), ibuf, sb + 1 * 16);
            }
            eng.dispatchSharedGuaIndNb(ls, ibuf, sb);
            c.tf_vk_l0_barrier(vk);
        } else if (sc_l and eng.ts_max_gu_rank > 0) {
            c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_ROT_BF16, eng.s_ts_rot_in, &pc_ri, @sizeOf(PcTsRot), ibuf, sb + 0 * 16);
            if (body_ts) {
                const pr_m: PcTsRot = .{ .len = eng.D, .n = 2048, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 2048.0)) };
                c.tf_vk_l0_dispatch_ind_nb(vk, p_rot_2048, eng.s_body_rot_mixed, &pr_m, @sizeOf(PcTsRot), ibuf, sb + 31 * 16);
            }
            c.tf_vk_l0_barrier(vk);
            const pp_gu: PcScProjM2 = .{ .n_uniq = 16, .topk = eng.TK, .k = eng.D, .other_dim = eng.MI, .mode = 0 };
            c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_SC_PROJ_M2, eng.s_ts_sc_proj_gu_chain[slot], &pp_gu, @sizeOf(PcScProjM2), ibuf, sb + 24 * 16);
            eng.dispatchLoraShGuaAIndNb(ls, ibuf, sb);
            c.tf_vk_l0_barrier(vk);
            c.tf_vk_l0_dispatch_ind_nb(vk, eng.tsPipeGuM2Sc(), eng.s_ts_gu_chain_sc[slot], &pc_gu, @sizeOf(PcTsM2), ibuf, sb + 1 * 16);
            eng.dispatchSharedGuaIndNb(ls, ibuf, sb);
            c.tf_vk_l0_barrier(vk);
        } else {
            eng.dispatchLoraShGuaAIndNb(ls, ibuf, sb);
            c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_ROT_BF16, eng.s_ts_rot_in, &pc_ri, @sizeOf(PcTsRot), ibuf, sb + 0 * 16);
            if (body_ts) {
                const pr_m: PcTsRot = .{ .len = eng.D, .n = 2048, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 2048.0)) };
                c.tf_vk_l0_dispatch_ind_nb(vk, p_rot_2048, eng.s_body_rot_mixed, &pr_m, @sizeOf(PcTsRot), ibuf, sb + 31 * 16);
            }
            c.tf_vk_l0_barrier(vk);
            if (sc_l) {
                c.tf_vk_l0_dispatch_ind_nb(vk, eng.tsPipeGuM2Sc(), eng.s_ts_gu_chain_sc[slot], &pc_gu, @sizeOf(PcTsM2), ibuf, sb + 1 * 16);
            } else {
                c.tf_vk_l0_dispatch_ind_nb(vk, eng.tsPipeGuM2(), eng.s_ts_gu_chain[slot], &pc_gu, @sizeOf(PcTsM2), ibuf, sb + 1 * 16);
            }
            eng.dispatchSharedGuaIndNb(ls, ibuf, sb);
            c.tf_vk_l0_barrier(vk);
        }
        const pc_rm: PcTsRot = .{ .len = eng.MI, .n = eng.ts_rot_mid, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_mid))) };
        const pc_dn: PcTsM2 = .{ .n_uniq = 16, .topk = eng.TK, .n = eng.D, .k = eng.MI };
        var sh_dn_fused = false;
        const fuse_rot_sc_dn = body_fuse_v2 and sc_l and eng.ts_max_dn_rank > 0 and eng.s_ts_rot_sc_dn_chain[slot] >= 0;
        if (sh_ovl_sc) {
            if (fuse_rot_sc_dn) {
                const pr_sc: PcRotScDnM2 = .{ .n_uniq = 16, .topk = eng.TK, .k = eng.MI, .other_dim = eng.D, .inv_sqrt_128 = 1.0 / @sqrt(@as(f32, 128.0)) };
                c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_ROT_SC_DN_M2, eng.s_ts_rot_sc_dn_chain[slot], &pr_sc, @sizeOf(PcRotScDnM2), ibuf, sb + 38 * 16);
                sh_dn_fused = eng.dispatchShDownM2IndNb(ls, ibuf, sb);
                c.tf_vk_l0_barrier(vk);
            } else if (eng.ts_max_dn_rank > 0) {
                c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_TS_ROT_F32, eng.s_ts_rot_mid, &pc_rm, @sizeOf(PcTsRot), ibuf, sb + 3 * 16);
                const pp_dn: PcScProjM2 = .{ .n_uniq = 16, .topk = eng.TK, .k = eng.MI, .other_dim = eng.D, .mode = 1 };
                c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_SC_PROJ_M2, eng.s_ts_sc_proj_dn_chain[slot], &pp_dn, @sizeOf(PcScProjM2), ibuf, sb + 25 * 16);
                sh_dn_fused = eng.dispatchShDownM2IndNb(ls, ibuf, sb);
                c.tf_vk_l0_barrier(vk);
            } else {
                c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_ROT_F32, eng.s_ts_rot_mid, &pc_rm, @sizeOf(PcTsRot), ibuf, sb + 3 * 16);
                sh_dn_fused = eng.dispatchShDownM2IndNb(ls, ibuf, sb);
                c.tf_vk_l0_barrier(vk);
            }
            c.tf_vk_l0_dispatch_ind(vk, eng.tsPipeDnM2Sc(), eng.s_ts_dn_chain_sc[slot], &pc_dn, @sizeOf(PcTsM2), ibuf, sb + 4 * 16);
        } else if (sc_l and eng.ts_max_dn_rank > 0) {
            if (!fuse_sh_rot and body_ts and eng.s_body_rot_sh_act >= 0) {
                const pr_sh: PcTsRot = .{ .len = eng.MI, .n = 512, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 512.0)) };
                c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_ROT_BF16, eng.s_body_rot_sh_act, &pr_sh, @sizeOf(PcTsRot), ibuf, sb + 34 * 16);
            }
            if (fuse_rot_sc_dn) {
                eng.dispatchLoraShDownAIndNb(ls, ibuf, sb);
                const pr_sc: PcRotScDnM2 = .{ .n_uniq = 16, .topk = eng.TK, .k = eng.MI, .other_dim = eng.D, .inv_sqrt_128 = 1.0 / @sqrt(@as(f32, 128.0)) };
                c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_TS_ROT_SC_DN_M2, eng.s_ts_rot_sc_dn_chain[slot], &pr_sc, @sizeOf(PcRotScDnM2), ibuf, sb + 38 * 16);
            } else {
                c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_TS_ROT_F32, eng.s_ts_rot_mid, &pc_rm, @sizeOf(PcTsRot), ibuf, sb + 3 * 16);
                const pp_dn: PcScProjM2 = .{ .n_uniq = 16, .topk = eng.TK, .k = eng.MI, .other_dim = eng.D, .mode = 1 };
                c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_SC_PROJ_M2, eng.s_ts_sc_proj_dn_chain[slot], &pp_dn, @sizeOf(PcScProjM2), ibuf, sb + 25 * 16);
                eng.dispatchLoraShDownAIndNb(ls, ibuf, sb);
                c.tf_vk_l0_barrier(vk);
            }
            c.tf_vk_l0_dispatch_ind_nb(vk, eng.tsPipeDnM2Sc(), eng.s_ts_dn_chain_sc[slot], &pc_dn, @sizeOf(PcTsM2), ibuf, sb + 4 * 16);
            sh_dn_fused = eng.dispatchShDownM2IndNb(ls, ibuf, sb);
            c.tf_vk_l0_barrier(vk);
        } else {
            if (!fuse_sh_rot and body_ts and eng.s_body_rot_sh_act >= 0) {
                const pr_sh: PcTsRot = .{ .len = eng.MI, .n = 512, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 512.0)) };
                c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_ROT_BF16, eng.s_body_rot_sh_act, &pr_sh, @sizeOf(PcTsRot), ibuf, sb + 34 * 16);
            }
            eng.dispatchLoraShDownAIndNb(ls, ibuf, sb);
            c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_TS_ROT_F32, eng.s_ts_rot_mid, &pc_rm, @sizeOf(PcTsRot), ibuf, sb + 3 * 16);
            if (sc_l) {
                c.tf_vk_l0_dispatch_ind_nb(vk, eng.tsPipeDnM2Sc(), eng.s_ts_dn_chain_sc[slot], &pc_dn, @sizeOf(PcTsM2), ibuf, sb + 4 * 16);
            } else {
                c.tf_vk_l0_dispatch_ind_nb(vk, eng.tsPipeDnM2(), eng.s_ts_dn_chain[slot], &pc_dn, @sizeOf(PcTsM2), ibuf, sb + 4 * 16);
            }
            sh_dn_fused = eng.dispatchShDownM2IndNb(ls, ibuf, sb);
            c.tf_vk_l0_barrier(vk);
        }
        if (!sh_dn_fused) eng.dispatchLoraShDownBInd(ls, ibuf, sb);
        const body_comb_wb = body_fuse_v2 and !eng.hasHereticMoeCombineForLayer(Lf) and eng.s_final_norm_comb >= 0;
        if (!body_comb_wb) eng.dispatchMoeCombineInd(eng.mc.layers - 1, ibuf, sb);

        // Final HC norm (fused writeback do_wb=1 + B=2048 rot, and fused combine when body_comb_wb!) + down + up + lm_head + argmax
        if (body_comb_wb) {
            const pc_wbc: PcWbNormComb = .{ .hidden = eng.D, .streams = eng.S, .topk = eng.TK, .wt_stride = PICKS_STRIDE_B / 4, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
            c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_HC_WB_NORM_ROT_COMBINE, eng.s_final_norm_comb, &pc_wbc, @sizeOf(PcWbNormComb), ibuf, sb + 7 * 16);
        } else {
            const pc_fn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
            c.tf_vk_l0_dispatch_ind(vk, p_norm_m2, eng.s_final_norm, &pc_fn, @sizeOf(PcWbNormM2), ibuf, sb + 7 * 16);
        }
        const pc_fd: PcQ8M2 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR };
        c.tf_vk_l0_dispatch_ind(vk, p_dense_sn_m2, eng.s_final_down, &pc_fd, @sizeOf(PcQ8M2), ibuf, sb + 8 * 16);
        if (body_ts and !body_fuse_hc_up) {
            const pr_l: PcTsRot = .{ .len = eng.LR, .n = 256, .inv_sqrt_n = 1.0 / 16.0 };
            c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_TS_ROT_BF16, eng.s_body_rot_low, &pr_l, @sizeOf(PcTsRot), ibuf, sb + 35 * 16);
        }
        const pc_fu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch_ind(vk, p_hc_up_m2, if (body_fuse_hc_up) eng.s_final_up_v2 else eng.s_final_up, &pc_fu, @sizeOf(PcUpMix), ibuf, sb + 10 * 16);
        if (head_ts) {
            const pr_m: PcTsRot = .{ .len = eng.D, .n = 2048, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 2048.0)) };
            c.tf_vk_l0_dispatch_ind(vk, p_rot_2048, eng.s_body_rot_mixed, &pr_m, @sizeOf(PcTsRot), ibuf, sb + 31 * 16);
        }
        const pc_lm: PcQ8M2 = .{ .n = eng.VOCAB, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.VOCAB };
        c.tf_vk_l0_dispatch_ind(vk, p_lm_m2, eng.s_lm_head, &pc_lm, @sizeOf(PcQ8M2), ibuf, sb + 14 * 16);
        if (head_ts and eng.lm_spec_count > 0 and eng.s_lm_head_spec >= 0) {
            const pc_sp: PcP2731 = .{ .n_spec = eng.lm_spec_count, .k = eng.D, .y_stride = eng.VOCAB, .n_tok = 2, .max_row = eng.VOCAB };
            c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_P2731_ROWS, eng.s_lm_head_spec, &pc_sp, @sizeOf(PcP2731), ibuf, sb + 33 * 16);
        }
        const pc_am: PcArgmax = .{ .vocab = eng.VOCAB };
        c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_ARGMAX_P1, eng.s_argmax_p1, &pc_am, @sizeOf(PcArgmax), ibuf, sb + 15 * 16);
        c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_ARGMAX_P1, eng.s_argmax_p1_t1, &pc_am, @sizeOf(PcArgmax), ibuf, sb + 15 * 16);
        c.tf_vk_l0_barrier(vk);
        c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_ARGMAX_P2, eng.s_argmax_p2, &pc_am, 0, ibuf, sb + 16 * 16);
        c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_ARGMAX_P2, eng.s_argmax_p2_t1, &pc_am, 0, ibuf, sb + 16 * 16);
    }

    /// Replay any pending accepted-draft rank-1 updates from UNDO onto the single-bank GDN STATE.
    fn flushGdnPending(eng: *VkQwen4Engine) void {
        if (eng.gdn_pending_undo == 0 and !eng.gdn_pending) return;
        const n_steps: usize = if (eng.gdn_pending_undo > 0) eng.gdn_pending_undo else 1;
        const bank_elems: usize = @as(usize, eng.VH) * 128 * 128;
        const undo_step_stride: usize = @as(usize, eng.VH) * 260;
        for (0..eng.mc.layers) |L| {
            if (eng.layers[L].b_state) |bs| {
                if (eng.layers[L].b_undo) |bu| {
                    const st = bs.asF32()[0..bank_elems];
                    const un = bu.asF32();
                    for (0..n_steps) |u| {
                        const ubase = u * undo_step_stride;
                        for (0..eng.VH) |h| {
                            const h_off = h * 128 * 128;
                            const uh = ubase + h * 260;
                            const dec = un[uh];
                            const ks = un[uh + 1 ..][0..128];
                            const cs = un[uh + 129 ..][0..128];
                            for (0..128) |j| {
                                const kj = ks[j];
                                const row = st[h_off + j * 128 ..][0..128];
                                for (0..128) |d| {
                                    row[d] = @mulAdd(f32, row[d], dec, kj * cs[d]);
                                }
                            }
                        }
                    }
                }
            }
        }
        eng.gdn_pending_undo = 0;
        eng.gdn_pending = false;
    }

    /// Sync speculative 5-bank conv_bank and multi-step gdn_pending_undo back to 2-bank conv / 1-bank state
    /// before entering stepPair or prefillChunk (e.g. on Turn 2 of multi-turn chat). Zero cost during decode.
    fn syncSpecToM2(eng: *VkQwen4Engine) void {
        if (eng.conv_bank != eng.cur_bank) {
            const bank_bytes: usize = 3 * @as(usize, eng.CH) * 2;
            const src_off = @as(usize, eng.conv_bank) * bank_bytes;
            const dst_off = @as(usize, eng.cur_bank) * bank_bytes;
            for (0..eng.mc.layers) |L| {
                if (eng.layers[L].b_conv) |b| {
                    @memcpy(b.ptr[dst_off..][0..bank_bytes], b.ptr[src_off..][0..bank_bytes]);
                }
            }
            if (eng.mc.ple[1]) {
                const ple_bank_bytes: usize = (eng.mc.ple_conv - 1) * eng.mc.ngram * @as(usize, eng.W) * 2;
                const p_src = @as(usize, eng.conv_bank) * ple_bank_bytes;
                const p_dst = @as(usize, eng.cur_bank) * ple_bank_bytes;
                @memcpy(eng.b_ple_tail.ptr[p_dst..][0..ple_bank_bytes], eng.b_ple_tail.ptr[p_src..][0..ple_bank_bytes]);
            }
            eng.conv_bank = eng.cur_bank;
        }
        if (eng.gdn_pending_undo > 1) {
            eng.flushGdnPending();
        }
    }

    pub fn stepPair(eng: *VkQwen4Engine, tok0: u32, tok1: u32, force_accept: ?bool, want_logits: bool) !struct { id0: u32, id1: u32, accepted: bool } {
        eng.syncSpecToM2();
        if (eng.pos + 1 >= eng.MAX_CTX) return error.ContextOverflow;
        const dry_n0: u32 = if (want_logits) eng.prepareDrySlot(0, &.{tok0}) else 0;
        const need_slot1_dry = want_logits and (force_accept == null or force_accept.?);
        const dry_n1: u32 = if (need_slot1_dry) eng.prepareDrySlot(1, &.{ tok0, tok1 }) else 0;
        var emb0: [4096]u8 = undefined;
        var emb1: [4096]u8 = undefined;
        const raw0 = try eng.ec.lookupEmbCached(&eng.r, tok0, eng.D * 2, emb0[0 .. eng.D * 2]);
        const raw1 = try eng.ec.lookupEmbCached(&eng.r, tok1, eng.D * 2, emb1[0 .. eng.D * 2]);
        for (0..eng.S) |s_idx| {
            @memcpy(eng.b_h.ptr[s_idx * eng.D * 2 ..][0 .. eng.D * 2], raw0);
            @memcpy(eng.b_h.ptr[eng.W * 2 + s_idx * eng.D * 2 ..][0 .. eng.D * 2], raw1);
        }
        const st_on = stepTimingOn();
        const st_t0: u64 = if (st_on) nowNs() else 0;
        const st_loads0 = eng.ec.loads;
        const st_miss0 = eng.ec.misses;
        const lora_gp0 = loraGpuProfOn(eng);
        if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
        if (lora_gp0) {
            c.tf_vk_l0_ts_reset(eng.vk, 10);
            eng.lora_ts_base = 0;
            eng.lora_gp_armed = true;
        }
        eng.recordFrontM2(eng.layers[0], 0, false, false, eng.canFuseP953MlpRot(eng.layers[0]));
        eng.lora_gp_armed = false;
        // Submit L=0 front asynchronously and overlap cached/8-thread-parallel Layer-1 PLE lookups with L=0 GPU execution!
        var saved_ple_tail = eng.ple_tail_toks;
        if (eng.mc.ple[1]) {
            if (c.tf_vk_l0_submit_async(eng.vk) != 0) return error.VkSubmitFailed;
            var ple_ids0: [16]usize = undefined;
            var ple_ids1: [16]usize = undefined;
            try eng.ple_policy.step(&eng.ple_tail_toks, tok0, &ple_ids0);
            saved_ple_tail = eng.ple_tail_toks;
            try eng.ple_policy.step(&eng.ple_tail_toks, tok1, &ple_ids1);
            const head_w = eng.mc.ple_dim / ple_ids0.len;
            const ple_dst0 = eng.b_ple_emb.asU16()[0..eng.mc.ple_dim];
            const ple_dst1 = eng.b_ple_emb.asU16()[eng.mc.ple_dim .. 2 * eng.mc.ple_dim];
            try eng.ec.lookupPlePairCached(&eng.r, &ple_ids0, &ple_ids1, ple_dst0, ple_dst1, head_w, eng.ple_info);
            if (c.tf_vk_l0_wait(eng.vk) != 0) return error.VkSubmitFailed;
        } else {
            if (c.tf_vk_l0_submit_wait(eng.vk) != 0) return error.VkSubmitFailed;
        }
        if (lora_gp0) {
            var tms0: [10]f64 = undefined;
            if (c.tf_vk_l0_ts_read(eng.vk, 10, &tms0) == 0) {
                lora_timing.ms_proj_a += tms0[1] - tms0[0];
                lora_timing.ms_recur_b += tms0[3] - tms0[2];
                lora_timing.ms_wout_a += tms0[5] - tms0[4];
                lora_timing.ms_standalone += tms0[7] - tms0[6];
                lora_timing.ms_wbnorm_b += tms0[9] - tms0[8];
            }
        }
        if (st_on) {
            step_timing.front_ns += nowNs() - st_t0;
            step_timing.submits += 1;
        }

        const picks_u32 = eng.b_picks.asU32();
        const picks1_u32 = picks_u32[PICKS_STRIDE_B / 4 ..];
        const pf_picks_u32 = eng.b_pf_picks.asU32();
        const pf_picks1_u32 = pf_picks_u32[PICKS_STRIDE_B / 4 ..];
        var saved_pf0: [16]u32 = undefined;
        var saved_pf1: [16]u32 = undefined;
        var L: usize = 0;
        while (L < eng.mc.layers) {
            const ls = eng.layers[L];
            var bg_still_running = false;
            if (eng.ec.bg_active) {
                bg_still_running = eng.ec.pollBgPrefetch();
            }
            const has_pf_cand = (eng.pfActive() and L + 1 < eng.mc.layers);
            if (has_pf_cand) {
                @memcpy(saved_pf0[0..eng.TK], pf_picks_u32[0..eng.TK]);
                @memcpy(saved_pf1[0..eng.TK], pf_picks1_u32[0..eng.TK]);
            }
            const gp = st_on and gpuProfOn();
            const lora_gp = loraGpuProfOn(eng);
            const gp_any = gp or lora_gp;
            const ts_reset_n: u32 = if (L + 1 < eng.mc.layers) (if (lora_gp) @as(u32, 17) else 7) else 4;
            const use_hit_overlap = eng.ts_on and eng.hit_overlap and !eng.hasHereticMoeCol();
            const pre_rot_moe = eng.canFuseP953MlpRot(ls);
            const fuse_wb = use_hit_overlap and ((L + 1 < eng.mc.layers and !eng.layers[L + 1].has_ple) or (L + 1 == eng.mc.layers and want_logits));
            const comb_wb = fuse_wb and eng.canFuseCombineWbNorm(L, want_logits);
            var check_hit_n: usize = 0;
            var check_miss_n: usize = 0;
            var audit_hit_snap: ExpertCache.AuditSnap = .{};
            var audit_miss_snap: ExpertCache.AuditSnap = .{};
            var st_d1: u64 = 0;

            if (use_hit_overlap) {
                const st_d0: u64 = if (st_on) nowNs() else 0;
                var sp: ExpertCache.SplitPlan = undefined;
                var aux_submitted = false;
                if (bg_still_running) {
                    // Overlap GPU execution of already-resident hit experts + shared expert WITH waitBgPrefetch!
                    var bg_st = eng.ec.planUnionM2HitsOnly(L, picks_u32[0..eng.TK], picks1_u32[0..eng.TK]);
                    if (bg_st.n_rem == 0) {
                        // All layer-L experts are already hits: zero wait needed!
                        sp = .{ .n_hit = bg_st.n_hit, .n_miss = 0, .n_jobs = 0 };
                    } else if (bg_st.n_hit > 0) {
                        // Submit cmd_aux immediately so GPU runs hits + shared expert while waitBgPrefetch finishes!
                        if (eng.ec.audit_on) {
                            audit_hit_snap = eng.ec.auditSnapshotUnion(L, eng.ec.b_union_hit.asU32(), bg_st.n_hit, "aux_bg");
                        }
                        if (c.tf_vk_l0_begin_aux(eng.vk) != 0) return error.VkBeginFailed;
                        var sh_dn_fused = false;
                        if (pre_rot_moe and eng.hasSidecarsForLayer(L) and eng.ts_max_gu_rank > 0) {
                            sh_dn_fused = eng.recordTsMoeM2Overlapped(ls, true, bg_st.n_hit, false, false);
                        } else {
                            if (!pre_rot_moe and ls.ts_sh_gua) eng.bodyRotNb(eng.s_body_rot_mixed, eng.D, 2048, 2);
                            eng.tsRecordUpSet(L, true, bg_st.n_hit, 2, !pre_rot_moe, !pre_rot_moe);
                            eng.dispatchSharedGuaBody(ls, 2, .m2, false);
                            c.tf_vk_l0_barrier(eng.vk);
                            eng.tsRecordDownSet(L, true, bg_st.n_hit, 2, true);
                            sh_dn_fused = eng.dispatchShDownM2Nb(ls);
                        }
                        if (!sh_dn_fused and eng.hasLoraShDown(L)) {
                            c.tf_vk_l0_barrier(eng.vk);
                            eng.dispatchLoraShDownB(ls, 2, false, false);
                        }
                        if (loraTimingOn(eng)) lora_timing.aux_ovl_layers += 1;
                        if (c.tf_vk_l0_submit_aux(eng.vk) != 0) return error.VkSubmitFailed;
                        aux_submitted = true;

                        eng.ec.waitBgPrefetch(&eng.r);
                        sp = eng.ec.planUnionM2FinishMisses(L, &bg_st);
                    } else {
                        eng.ec.waitBgPrefetch(&eng.r);
                        sp = eng.ec.planUnionM2Split(L, picks_u32[0..eng.TK], picks1_u32[0..eng.TK]);
                    }
                } else {
                    sp = eng.ec.planUnionM2Split(L, picks_u32[0..eng.TK], picks1_u32[0..eng.TK]);
                }
                check_hit_n = sp.n_hit;
                check_miss_n = sp.n_miss;

                if (sp.n_miss > 0 and sp.n_hit > 0) {
                    if (eng.ec.audit_on) {
                        eng.ec.auditCheckDisjoint(L, eng.ec.b_union_hit.asU32(), sp.n_hit, eng.ec.b_union.asU32(), sp.n_miss);
                    }
                    if (!aux_submitted) {
                        if (eng.ec.audit_on) {
                            audit_hit_snap = eng.ec.auditSnapshotUnion(L, eng.ec.b_union_hit.asU32(), sp.n_hit, "aux");
                        }
                        // Exact Hit-First Async Overlap: GPU runs hit experts + shared expert on cmd_aux
                        // WHILE CPU threads read the exact miss experts via O_DIRECT into disjoint VRAM slots!
                        if (c.tf_vk_l0_begin_aux(eng.vk) != 0) return error.VkBeginFailed;
                        var sh_dn_fused = false;
                        if (pre_rot_moe and eng.hasSidecarsForLayer(L) and eng.ts_max_gu_rank > 0) {
                            sh_dn_fused = eng.recordTsMoeM2Overlapped(ls, true, sp.n_hit, false, false);
                        } else {
                            if (!pre_rot_moe and ls.ts_sh_gua) eng.bodyRotNb(eng.s_body_rot_mixed, eng.D, 2048, 2);
                            eng.tsRecordUpSet(L, true, sp.n_hit, 2, !pre_rot_moe, !pre_rot_moe);
                            eng.dispatchSharedGuaBody(ls, 2, .m2, false);
                            c.tf_vk_l0_barrier(eng.vk);
                            eng.tsRecordDownSet(L, true, sp.n_hit, 2, true);
                            sh_dn_fused = eng.dispatchShDownM2Nb(ls);
                        }
                        if (!sh_dn_fused and eng.hasLoraShDown(L)) {
                            c.tf_vk_l0_barrier(eng.vk);
                            eng.dispatchLoraShDownB(ls, 2, false, false);
                        }
                        if (loraTimingOn(eng)) lora_timing.aux_ovl_layers += 1;
                        if (c.tf_vk_l0_submit_aux(eng.vk) != 0) return error.VkSubmitFailed;
                    }

                    if (sp.n_jobs > 0) try eng.ec.runJobs(&eng.r, sp.n_jobs);
                    if (eng.ec.audit_on) {
                        audit_miss_snap = eng.ec.auditSnapshotUnion(L, eng.ec.b_union.asU32(), sp.n_miss, "miss");
                    }
                    st_d1 = if (st_on) nowNs() else 0;
                    if (st_on) step_timing.demand_ns += st_d1 - st_d0;

                    if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
                    if (gp_any) {
                        c.tf_vk_l0_ts_reset(eng.vk, ts_reset_n);
                        c.tf_vk_l0_ts(eng.vk, 0);
                    }
                    eng.tsRecordUpSet(L, false, sp.n_miss, 2, false, false);
                    c.tf_vk_l0_barrier(eng.vk);
                    if (gp_any) c.tf_vk_l0_ts(eng.vk, 1);
                    eng.tsRecordDownSet(L, false, sp.n_miss, 2, false);
                    c.tf_vk_l0_barrier(eng.vk);
                    if (!comb_wb) eng.dispatchMoeCombine(@intCast(L), 2, false);
                    if (!fuse_wb) {
                        const pc_wb: PcWbM2 = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1, .inj_stride = INJ_STRIDE_B / 2 };
                        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_WRITEBACK_M2, eng.s_wb_m2, &pc_wb, @sizeOf(PcWbM2), eng.D / 128, eng.S, 2);
                    }
                    if (gp_any) c.tf_vk_l0_ts(eng.vk, 2);
                } else {
                    if (sp.n_miss > 0) try eng.ec.runJobs(&eng.r, sp.n_jobs);
                    if (eng.ec.audit_on) {
                        if (sp.n_hit > 0) {
                            audit_hit_snap = eng.ec.auditSnapshotUnion(L, eng.ec.b_union_hit.asU32(), sp.n_hit, "all_hit");
                        } else if (sp.n_miss > 0) {
                            audit_miss_snap = eng.ec.auditSnapshotUnion(L, eng.ec.b_union.asU32(), sp.n_miss, "all_miss");
                        }
                    }
                    st_d1 = if (st_on) nowNs() else 0;
                    if (st_on) step_timing.demand_ns += st_d1 - st_d0;

                    if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
                    if (gp_any) {
                        c.tf_vk_l0_ts_reset(eng.vk, ts_reset_n);
                        c.tf_vk_l0_ts(eng.vk, 0);
                    }
                    const use_hit = sp.n_hit > 0;
                    const use_n = if (use_hit) sp.n_hit else sp.n_miss;
                    var sh_dn_fused = false;
                    if (pre_rot_moe and use_n > 0 and eng.hasSidecarsForLayer(L) and eng.ts_max_gu_rank > 0) {
                        sh_dn_fused = eng.recordTsMoeM2Overlapped(ls, use_hit, use_n, gp_any, true);
                    } else {
                        if (!pre_rot_moe and ls.ts_sh_gua) eng.bodyRotNb(eng.s_body_rot_mixed, eng.D, 2048, 2);
                        eng.tsRecordUpSet(L, use_hit, use_n, 2, !pre_rot_moe, !pre_rot_moe);
                        eng.dispatchSharedGuaBody(ls, 2, .m2, false);
                        c.tf_vk_l0_barrier(eng.vk);
                        if (gp_any) c.tf_vk_l0_ts(eng.vk, 1);
                        eng.tsRecordDownSet(L, use_hit, use_n, 2, true);
                        sh_dn_fused = eng.dispatchShDownM2Nb(ls);
                        c.tf_vk_l0_barrier(eng.vk);
                    }
                    if (!sh_dn_fused) eng.dispatchLoraShDownB(ls, 2, false, true);
                    if (!comb_wb) eng.dispatchMoeCombine(@intCast(L), 2, false);
                    if (!fuse_wb) {
                        const pc_wb: PcWbM2 = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1, .inj_stride = INJ_STRIDE_B / 2 };
                        c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_WRITEBACK_M2, eng.s_wb_m2, &pc_wb, @sizeOf(PcWbM2), eng.D / 128, eng.S, 2);
                    }
                    if (gp_any) c.tf_vk_l0_ts(eng.vk, 2);
                }
            } else {
                if (bg_still_running) eng.ec.waitBgPrefetch(&eng.r);
                const st_d0: u64 = if (st_on) nowNs() else 0;
                const n_uniq = try eng.ec.demandUnionM2(&eng.r, L, picks_u32[0..eng.TK], picks1_u32[0..eng.TK]);
                if (eng.ec.audit_on) {
                    audit_miss_snap = eng.ec.auditSnapshotUnion(L, eng.ec.b_union.asU32(), n_uniq, "m2");
                }
                check_miss_n = n_uniq;
                st_d1 = if (st_on) nowNs() else 0;
                if (st_on) step_timing.demand_ns += st_d1 - st_d0;

                if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
                if (gp_any) {
                    c.tf_vk_l0_ts_reset(eng.vk, ts_reset_n);
                    c.tf_vk_l0_ts(eng.vk, 0);
                }
                eng.lora_gp_armed = lora_gp;
                eng.recordMoeM2(ls, n_uniq, pre_rot_moe);
                eng.lora_gp_armed = false;
                if (gp_any) c.tf_vk_l0_ts(eng.vk, 2);
            }

            const pf_plan = if (has_pf_cand and !eng.ec.bg_active)
                eng.ec.planPrefetchNextM2(L + 1, saved_pf0[0..eng.TK], saved_pf1[0..eng.TK], eng.pf_max, eng.pf_guard, eng.pf_shared_only)
            else
                ExpertCache.PrefetchPlan{};
            const do_pf_l = (pf_plan.n_enq > 0);
            var n_chained: u32 = 0;
            if (L + 1 < eng.mc.layers) {
                eng.gp_front_armed = gp_any;
                eng.lora_ts_base = 7;
                eng.lora_gp_armed = lora_gp;
                eng.recordFrontM2(eng.layers[L + 1], if (fuse_wb) 1 else 0, comb_wb, false, eng.canFuseP953MlpRot(eng.layers[L + 1]));
                eng.gp_front_armed = false;
                eng.lora_gp_armed = false;

                // Adaptive Zero-Miss Multi-Layer GPU Chaining (vkCmdDispatchIndirect):
                // - Only cap chain depth when pf_plan actually enqueues prefetches (after pf_guard filtering!).
                // - High-confidence shared miss -> chain 1 layer; low-confidence single-token -> chain 2;
                //   zero prefetches -> full chain_layers_max (6) layers!
                const can_chain_pf = (!do_pf_l) or (eng.async_pf and eng.ec.n_bg > 0);
                const max_chain_here: u32 = if (!do_pf_l)
                    eng.chain_layers_max
                else if (pf_plan.has_shared)
                    @min(eng.chain_layers_max, @as(u32, 1))
                else
                    @min(eng.chain_layers_max, @as(u32, 2));
                if (use_hit_overlap and eng.q4_mode and (!eng.body_on or eng.body_all_ts) and can_chain_pf and !gp_any and eng.ts_check_left == 0 and max_chain_here > 0 and eng.s_chain_plan >= 0 and eng.s_route_topk_m2 >= 0) {
                    while (n_chained < max_chain_here) {
                        const Lc = L + 1 + n_chained;
                        if (Lc < 2 or Lc >= eng.mc.layers) break;
                        if (eng.hasHereticMoeColForLayer(Lc)) break;
                        if (eng.hasLoraShGua(Lc) and eng.layers[Lc].s_sh_gua_m2_lora < 0) break;
                        if (Lc + 1 == eng.mc.layers) {
                            if (want_logits and dry_n0 == 0 and dry_n1 == 0 and !eng.layers[Lc].has_ple) {
                                eng.recordChainFinalM2(n_chained);
                                n_chained += 1;
                            }
                            break;
                        }
                        if (eng.layers[Lc].has_ple or eng.layers[Lc + 1].has_ple) break;
                        if (eng.hasHereticAttnColForLayer(Lc + 1)) break;
                        const lsn = eng.layers[Lc + 1];
                        if (lsn.is_linear and lsn.s_gdn_proj < 0) break;
                        if (lsn.is_linear and eng.hasLoraInProjZ(lsn) and lsn.s_gdn_recur_m2_lora < 0) break;
                        if (!lsn.is_linear and (lsn.s_qsa_qkv < 0 or lsn.s_qsa_prep_m2 < 0 or lsn.s_qsa_attn_m2 < 0)) break;
                        eng.recordChainLayerM2(Lc, n_chained);
                        n_chained += 1;
                    }
                }
            } else if (want_logits) {
                if (comb_wb and eng.s_final_norm_comb >= 0) {
                    const pc_wbc: PcWbNormComb = .{ .hidden = eng.D, .streams = eng.S, .topk = eng.TK, .wt_stride = PICKS_STRIDE_B / 4, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
                    c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_HC_WB_NORM_ROT_COMBINE, eng.s_final_norm_comb, &pc_wbc, @sizeOf(PcWbNormComb), eng.S, 2, 1);
                } else {
                    eng.dispatchHcWbNormM2(eng.ts_final_down, eng.s_final_norm, if (fuse_wb) 1 else 0, 2);
                }
                eng.dispatchDenseM2(eng.ts_final_down, true, eng.s_final_down, eng.LR, eng.W, 0, 1, eng.LR);
                eng.dispatchHcUpM2(eng.ts_final_up, eng.s_final_up, eng.s_final_up_v2, eng.s_final_up_t1);
                eng.dispatchLmHeadM2();
                if (dry_n0 > 0 or dry_n1 > 0) {
                    if (dry_n0 > 0) {
                        const pc_d0: PcDry = .{ .count = dry_n0, .vocab = eng.VOCAB };
                        c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_DRY_PENALTY, eng.s_dry_p0, &pc_d0, @sizeOf(PcDry), (dry_n0 + 63) / 64, 1, 1);
                    }
                    if (dry_n1 > 0 and eng.s_dry_p1 >= 0) {
                        const pc_d1: PcDry = .{ .count = dry_n1, .vocab = eng.VOCAB };
                        c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_DRY_PENALTY, eng.s_dry_p1, &pc_d1, @sizeOf(PcDry), (dry_n1 + 63) / 64, 1, 1);
                    }
                    c.tf_vk_l0_barrier(eng.vk);
                }
                const pc_am: PcArgmax = .{ .vocab = eng.VOCAB };
                c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_ARGMAX_P1, eng.s_argmax_p1, &pc_am, @sizeOf(PcArgmax), 256, 1, 1);
                c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_ARGMAX_P1, eng.s_argmax_p1_t1, &pc_am, @sizeOf(PcArgmax), 256, 1, 1);
                c.tf_vk_l0_barrier(eng.vk);
                c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_ARGMAX_P2, eng.s_argmax_p2, &pc_am, 0, 1, 1, 1);
                c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_ARGMAX_P2, eng.s_argmax_p2_t1, &pc_am, 0, 1, 1, 1);
            }
            if (gp_any) c.tf_vk_l0_ts(eng.vk, 3);
            const st_s0: u64 = if (st_on) nowNs() else 0;
            if (st_on) step_timing.record_ns += st_s0 - st_d1;
            if (do_pf_l and eng.async_pf and eng.ec.n_bg > 0) {
                // Start background prefetch BEFORE submit_async so K2S[old_key]=-1 is visible to ts_chain_plan_m2!
                const st_p0: u64 = if (st_on) nowNs() else 0;
                eng.ec.launchPrefetchPlan(&eng.r, L + 1, &pf_plan, true);
                if (st_on) step_timing.prefetch_ns += nowNs() - st_p0;
                if (c.tf_vk_l0_submit_wait(eng.vk) != 0) return error.VkSubmitFailed;
            } else if (do_pf_l) {
                if (c.tf_vk_l0_submit_async(eng.vk) != 0) return error.VkSubmitFailed;
                const st_p0: u64 = if (st_on) nowNs() else 0;
                eng.ec.launchPrefetchPlan(&eng.r, L + 1, &pf_plan, false);
                if (st_on) step_timing.prefetch_ns += nowNs() - st_p0;
                if (c.tf_vk_l0_wait(eng.vk) != 0) return error.VkSubmitFailed;
            } else {
                if (c.tf_vk_l0_submit_wait(eng.vk) != 0) return error.VkSubmitFailed;
            }
            if (st_on) {
                step_timing.gpu_ns += nowNs() - st_s0;
                step_timing.submits += 1;
            }
            if (gp_any) {
                var tms: [17]f64 = undefined;
                const nq: u32 = ts_reset_n;
                if (c.tf_vk_l0_ts_read(eng.vk, nq, &tms) == 0) {
                    if (gp) {
                        step_timing.gp_up += tms[1];
                        step_timing.gp_moe += tms[2];
                        step_timing.gp_front += tms[3] - tms[2];
                        if (nq >= 7) {
                            step_timing.gp_pre += tms[4] - tms[2];
                            step_timing.gp_attn += tms[5] - tms[4];
                            step_timing.gp_mlpmix += tms[6] - tms[5];
                            step_timing.gp_router += tms[3] - tms[6];
                        }
                        if (L == 0) step_timing.gp_steps += 1;
                    }
                    if (lora_gp) {
                        lora_timing.ms_moe_up += tms[1];
                        lora_timing.ms_moe_dn += tms[2] - tms[1];
                        if (nq == 17) {
                            lora_timing.ms_proj_a += tms[8] - tms[7];
                            lora_timing.ms_recur_b += tms[10] - tms[9];
                            lora_timing.ms_wout_a += tms[12] - tms[11];
                            lora_timing.ms_standalone += tms[14] - tms[13];
                            lora_timing.ms_wbnorm_b += tms[16] - tms[15];
                        }
                        if (L == 0) lora_timing.gpu_steps += 1;
                    }
                }
            }
            if (eng.ec.audit_on) {
                if (audit_hit_snap.n > 0) eng.ec.auditVerifySnapshot(L, &audit_hit_snap, "hit");
                if (audit_miss_snap.n > 0) eng.ec.auditVerifySnapshot(L, &audit_miss_snap, "miss");
                if (n_chained > 0) {
                    eng.ec.auditCheckChained(L, n_chained, eng.b_ind_chain.asU32(), eng.b_union_chain.asU32());
                }
            }
            if (eng.ts_check_left > 0 and (L == 0 or L == 20 or L == 39)) {
                if (eng.ts_on and check_hit_n > 0) eng.tsCheckLayer(L, eng.ec.b_union_hit.asU32(), check_hit_n);
                if (eng.ts_on and check_miss_n > 0) eng.tsCheckLayer(L, eng.ec.b_union.asU32(), check_miss_n);
                if (eng.lora_state != null) eng.loraCheckLayer(L);
            }
            var advance: usize = 1;
            if (n_chained > 0) {
                const ind = eng.b_ind_chain.asU32();
                for (0..n_chained) |ci| {
                    const ok_u = ind[ci * 160 + 76];
                    if (ok_u == 0) break;
                    const Lc = L + 1 + ci;
                    if (loraTimingOn(eng)) eng.accountChainedLoraLayer(Lc, Lc + 1 < eng.mc.layers);
                    eng.ec.ageHeat(Lc);
                    for (0..ok_u) |ui| {
                        const packed_e = ind[ci * 160 + 80 + ui];
                        const eid = packed_e & 0xffff;
                        const cnt = packed_e >> 16;
                        const key = Lc * 256 + eid;
                        const pslot = eng.ec.key_to_slot[key];
                        if (pslot >= 0) eng.ec.touchLru(pslot);
                        if (eng.ec.evict_lfu) eng.ec.heat[key] +|= cnt << 16;
                        eng.ec.heat_total[key] +|= cnt;
                        eng.ec.hits += 1;
                    }
                    advance += 1;
                }
            }
            L += advance;
        }
        if (eng.ec.bg_active) eng.ec.waitBgPrefetch(&eng.r);

        const am_out0 = eng.b_am_out.asU32();
        const am_out1 = am_out0[256 / 4 ..];
        var id0: u32 = 0;
        var id1: u32 = 0;
        if (want_logits) {
            if (am_out0[1] != 0 or am_out1[1] != 0) return error.NonfiniteLogit;
            id0 = am_out0[0];
            id1 = am_out1[0];
        }

        if (eng.pos < eng.stepped_ids.len) {
            eng.stepped_ids[eng.pos] = tok0;
            eng.stepped_len = eng.pos + 1;
        }
        eng.pos += 1;

        const is_accept = if (force_accept) |fa| fa else (tok1 == id0);
        if (is_accept) {
            eng.cur_bank ^= 1;
            eng.conv_bank = eng.cur_bank;
            eng.gdn_pending = true;
            eng.gdn_pending_undo = 1;
            if (eng.pos < eng.stepped_ids.len) {
                eng.stepped_ids[eng.pos] = tok1;
                eng.stepped_len = eng.pos + 1;
            }
            eng.pos += 1;
            if (force_accept == null) {
                eng.mtp_accepted += 1;
                if (eng.mtp_hi_misses > 0) eng.mtp_hi_misses -= 1;
            }
        } else {
            eng.conv_bank = eng.cur_bank;
            eng.gdn_pending = false;
            eng.gdn_pending_undo = 0;
            eng.ple_tail_toks = saved_ple_tail;
            if (force_accept == null) {
                eng.mtp_rejected += 1;
                const dv = if (eng.mtp_last_draft_vocab > 0) eng.mtp_last_draft_vocab else eng.VOCAB;
                if (id0 >= dv) {
                    eng.mtp_shortlist_rej += 1;
                } else {
                    eng.mtp_in_vocab_rej += 1;
                }
                if (eng.mtp_vocab_cfg > 0 and id0 >= eng.mtp_vocab_cfg) {
                    eng.mtp_hi_misses +|= 2;
                } else if (eng.mtp_hi_misses > 0) {
                    eng.mtp_hi_misses -= 1;
                }
            }
        }
        if (eng.ts_check_left > 0) eng.ts_check_left -= 1;
        eng.pf_gate.observeStep(eng.ec.misses -| st_miss0);
        if (loraTimingOn(eng)) {
            lora_timing.path_tag = "m2";
            lora_timing.steps += 1;
        }
        if (st_on) {
            step_timing.total_ns += nowNs() - st_t0;
            step_timing.loads += eng.ec.loads - st_loads0;
            step_timing.misses += eng.ec.misses - st_miss0;
            step_timing.steps += 1;
            if (step_timing.steps % 32 == 0) step_timing.report();
        } else if (loraTimingOn(eng) and lora_timing.steps % 32 == 0) {
            lora_timing.report();
        }
        return .{ .id0 = id0, .id1 = id1, .accepted = is_accept };
    }

    fn recordFrontSpec(eng: *VkQwen4Engine, ls: LayerSets, n_tok: u32) void {
        const vk = eng.vk;
        const gp = eng.gp_front_armed;

        if (ls.has_ple) {
            if (ls.ts_ple_key or ls.ts_ple_val) eng.bodyRot(eng.s_body_rot_ple, @intCast(eng.mc.ple_dim), 2048, n_tok);
            eng.dispatchDenseMbNb(ls.ts_ple_key, ls.s_ple_key, eng.W, @intCast(eng.mc.ple_dim), 0, 0, eng.W + eng.D, n_tok);
            eng.dispatchDenseMbNb(ls.ts_ple_val, ls.s_ple_val, eng.D, @intCast(eng.mc.ple_dim), eng.W, 0, eng.W + eng.D, n_tok);
            c.tf_vk_l0_barrier(vk);
            const pc_pg: PcPleGate = .{ .hidden = eng.D, .streams = eng.S, .eps = eng.mc.eps };
            const pg_sets = [4]i32{ ls.s_ple_gate, ls.s_ple_gate_t1, ls.s_ple_gate_t2, ls.s_ple_gate_t3 };
            for (0..n_tok) |t| {
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_PLE_GATE, pg_sets[t], &pc_pg, @sizeOf(PcPleGate), eng.S, 1, 1);
            }
            c.tf_vk_l0_barrier(vk);
            const pc_pc: PcPleConvSpec = .{ .wide = eng.W, .taps = @intCast(eng.mc.ple_conv), .dil = @intCast(eng.mc.ngram), .conv_bank = eng.conv_bank, .n_tok = n_tok };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_PLE_CONV_SPEC, ls.s_ple_conv, &pc_pc, @sizeOf(PcPleConvSpec), (eng.W + 255) / 256, 1, 1);
        }

        eng.dispatchHcWbNormM2(ls.ts_attn_down, ls.s_attn_norm, 0, n_tok);
        eng.dispatchDenseMbNb(ls.ts_attn_down, ls.s_attn_down, eng.LR, eng.W, 0, 1, eng.LR, n_tok);
        const pc_ai: PcBf16Mb = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2, .n_tok = n_tok };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_MB, ls.s_attn_inj, &pc_ai, @sizeOf(PcBf16Mb), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        eng.dispatchHcUpMb(ls.ts_attn_up, eng.s_body_rot_low, ls.s_attn_up, n_tok);
        if (gp) c.tf_vk_l0_ts(vk, 4);

        const fuse_wbn = eng.canFuseLoraWbnormM2(ls);
        if (ls.is_linear) {
            if (ls.s_gdn_proj >= 0) {
                const n_proj = eng.CH + eng.VW + 2 * eng.VH;
                if (ls.ts_gdn_proj) eng.bodyRot(eng.s_body_rot_mixed, eng.D, 2048, n_tok);
                if (n_tok == 2) {
                    eng.dispatchDenseM2Nb(ls.ts_gdn_proj, false, ls.s_gdn_proj, n_proj, eng.D, 0, 0, eng.PW_STRIDE);
                } else {
                    eng.dispatchDenseMbNb(ls.ts_gdn_proj, ls.s_gdn_proj, n_proj, eng.D, 0, 0, eng.PW_STRIDE, n_tok);
                }
            } else {
                if (ls.ts_qkv or ls.ts_z or ls.ts_b or ls.ts_a) eng.bodyRot(eng.s_body_rot_mixed, eng.D, 2048, n_tok);
                eng.dispatchDenseMbNb(ls.ts_qkv, ls.s_qkv, eng.CH, eng.D, 0, 0, eng.PW_STRIDE, n_tok);
                eng.dispatchDenseMbNb(ls.ts_z, ls.s_z, eng.VW, eng.D, eng.CH, 0, eng.PW_STRIDE, n_tok);
                eng.dispatchDenseMbNb(ls.ts_b, ls.s_b, eng.VH, eng.D, eng.CH + eng.VW, 0, eng.PW_STRIDE, n_tok);
                eng.dispatchDenseMbNb(ls.ts_a, ls.s_a, eng.VH, eng.D, eng.CH + eng.VW + eng.VH, 0, eng.PW_STRIDE, n_tok);
            }
            const has_in_z = eng.dispatchLoraInProjZANb(ls, n_tok, 0, false);
            c.tf_vk_l0_barrier(vk);
            const pc_gf: PcGdnFrontSpec = .{
                .keys = @intCast(eng.mc.key_heads),
                .values = eng.VH,
                .conv_bf16 = @intFromBool(eng.conv_bf16),
                .conv_bank = eng.conv_bank,
                .x_stride = eng.PW_STRIDE,
                .n_tok = n_tok,
            };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_GDN_FRONT_SPEC, ls.s_gdn_front, &pc_gf, @sizeOf(PcGdnFrontSpec), eng.CH / 128, 1, 1);
            if (has_in_z) _ = eng.dispatchLoraInProjZBNb(ls, n_tok, 0, false);
            c.tf_vk_l0_barrier(vk);
            const pc_gr: PcGdnRecurSpec = .{
                .keys = @intCast(eng.mc.key_heads),
                .values = eng.VH,
                .gate_sig = @intFromBool(eng.mc.gate == .sigmoid),
                .norm_mid = @intFromBool(eng.norm_mid_bf16),
                .eps = eng.mc.eps,
                .cur_bank = eng.cur_bank,
                .x_stride = eng.PW_STRIDE,
                .pending_undo = eng.gdn_pending_undo,
                .n_tok = n_tok,
            };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_RECUR_SPEC, ls.s_gdn_recur, &pc_gr, @sizeOf(PcGdnRecurSpec), eng.VH, 1, 1);
            eng.dispatchHereticAttnCol(ls, n_tok);
            if (ls.ts_wout) eng.bodyRot(eng.s_body_rot_gdn_out, eng.VW, 2048, n_tok);
            if (n_tok == 2) {
                eng.dispatchDenseM2Nb(ls.ts_wout, !ls.ts_wout, ls.s_wout, eng.D, eng.VW, 0, 0, eng.D);
            } else {
                eng.dispatchDenseMbNb(ls.ts_wout, ls.s_wout, eng.D, eng.VW, 0, 0, eng.D, n_tok);
            }
            const has_out = eng.dispatchLoraAttnOutANb(ls, n_tok, 0, false);
            c.tf_vk_l0_barrier(vk);
            if (has_out and !fuse_wbn) eng.dispatchLoraAttnOutB(ls, n_tok, 0, false);
            eng.dispatchHereticAttnProj(ls, n_tok, 0, false);
        } else {
            if (ls.s_qsa_qkv >= 0) {
                if (ls.ts_qsa_qkv) eng.bodyRot(eng.s_body_rot_mixed, eng.D, 2048, n_tok);
                if (n_tok == 2) {
                    eng.dispatchDenseM2(ls.ts_qsa_qkv, false, ls.s_qsa_qkv, eng.QSA_PW, eng.D, 0, 0, eng.QSA_PW);
                } else {
                    eng.dispatchDenseMb(ls.ts_qsa_qkv, ls.s_qsa_qkv, eng.QSA_PW, eng.D, 0, 0, eng.QSA_PW, n_tok);
                }
            } else {
                if (ls.ts_q or ls.ts_k or ls.ts_v) eng.bodyRot(eng.s_body_rot_mixed, eng.D, 2048, n_tok);
                eng.dispatchDenseMbNb(ls.ts_q, ls.s_q, eng.NQ * 2 * eng.HD, eng.D, 0, 0, eng.QSA_PW, n_tok);
                eng.dispatchDenseMbNb(ls.ts_k, ls.s_k, eng.NKV * eng.HD, eng.D, eng.NQ * 2 * eng.HD, 0, eng.QSA_PW, n_tok);
                eng.dispatchDenseMbNb(ls.ts_v, ls.s_v, eng.NKV * eng.HD, eng.D, eng.NQ * 2 * eng.HD + eng.NKV * eng.HD, 0, eng.QSA_PW, n_tok);
                c.tf_vk_l0_barrier(vk);
            }
            const sc = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD)));
            const pc_qp: PcQsaPrepMb = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos0 = eng.pos, .n_tok = n_tok, .qsa_pw = eng.QSA_PW, .eps = eng.mc.eps, .log2base = eng.log2_theta, .tok_off = 0 };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_PREP_MB, ls.s_qsa_prep_m2, &pc_qp, @sizeOf(PcQsaPrepMb), eng.NQ + eng.NKV, n_tok, 1);
            const pc_qa: PcQsaAttnMb = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .pos0 = eng.pos, .n_tok = n_tok, .qsa_pw = eng.QSA_PW, .scale = sc, .tok_off = 0 };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_ATTN_MB, ls.s_qsa_attn_m2, &pc_qa, @sizeOf(PcQsaAttnMb), eng.NQ, 1, 1);
            eng.dispatchHereticAttnCol(ls, n_tok);
            if (ls.ts_wout) eng.bodyRot(eng.s_body_rot_qsa_out, eng.NQ * eng.HD, 2048, n_tok);
            if (n_tok == 2) {
                eng.dispatchDenseM2Nb(ls.ts_wout, !ls.ts_wout, ls.s_wout, eng.D, eng.NQ * eng.HD, 0, 0, eng.D);
            } else {
                eng.dispatchDenseMbNb(ls.ts_wout, ls.s_wout, eng.D, eng.NQ * eng.HD, 0, 0, eng.D, n_tok);
            }
            const has_out = eng.dispatchLoraAttnOutANb(ls, n_tok, 0, false);
            c.tf_vk_l0_barrier(vk);
            if (has_out and !fuse_wbn) eng.dispatchLoraAttnOutB(ls, n_tok, 0, false);
            eng.dispatchHereticAttnProj(ls, n_tok, 0, false);
        }

        if (gp) c.tf_vk_l0_ts(vk, 5);
        eng.dispatchMlpWbNormM2(ls, n_tok, fuse_wbn);
        eng.dispatchDenseMbNb(ls.ts_mlp_down, ls.s_mlp_down, eng.LR, eng.W, 0, 1, eng.LR, n_tok);
        const pc_mi: PcBf16Mb = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2, .n_tok = n_tok };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_MB, ls.s_mlp_inj, &pc_mi, @sizeOf(PcBf16Mb), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        eng.dispatchHcUpMb(ls.ts_mlp_up, eng.s_body_rot_low, ls.s_mlp_up, n_tok);
        if (gp) c.tf_vk_l0_ts(vk, 6);

        const pc_rl: PcRouterLogitsMb = .{ .k = eng.D, .experts = eng.NE, .out_stride = RLOG_STRIDE_B / 4, .n_tok = n_tok };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTER_LOGITS_MB, ls.s_router_logits, &pc_rl, @sizeOf(PcRouterLogitsMb), (eng.NE + 2) / 2, 1, 1);
        const pc_tk: PcRouteTopkMb = .{ .experts = eng.NE, .topk = eng.TK, .log_stride = RLOG_STRIDE_B / 4, .pick_stride = PICKS_STRIDE_B / 4, .n_tok = n_tok, .norm_k = eng.TOPK_NORM_K, .keep = eng.keepOf(ls.layer_idx) };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTE_TOPK_MB, eng.s_route_topk_m2, &pc_tk, @sizeOf(PcRouteTopkMb), n_tok, 1, 1);
    }

    pub const SpecResult = struct {
        ids: [4]u32,
        accepted: u32, // 1..n_tok (number of confirmed tokens advanced: 1 = only toks[0], k = toks[0..k-1])
    };

    /// Multi-token (M = 2..4) speculative verification step for twinplane ternary + Q4 dense model!
    /// Reads all dense weights (~1.48 GB), GDN state, shared experts, and lm_head ONCE for M tokens,
    /// batches shared ternary experts via moe_ptq_*_mb with Hit-First Async Overlap, and uses 5-bank conv
    /// + 3-step lazy GDN undo for exact partial-accept rollback (accepted in 1..n_tok).
    pub fn stepSpecM(eng: *VkQwen4Engine, toks: [4]u32, n_tok: u32, max_accept: u32, eos0: u32, eos1: u32) !SpecResult {
        std.debug.assert(n_tok >= 2 and n_tok <= 4);
        if (eng.pos + n_tok >= eng.MAX_CTX) return error.ContextOverflow;
        if (!eng.ts_on or !eng.q4_mode or !eng.q4_lm) return error.SpecMUnsupported;

        var dry_n: [4]u32 = .{ 0, 0, 0, 0 };
        for (0..n_tok) |t| {
            dry_n[t] = eng.prepareDrySlot(t, toks[0 .. t + 1]);
        }

        var emb: [4096]u8 = undefined;
        for (0..n_tok) |t| {
            const raw = try tensor_bytes.slice(&eng.r, "model.language_model.embed_tokens.weight", @as(usize, toks[t]) * eng.D * 2, eng.D * 2, emb[0 .. eng.D * 2]);
            const t_off = t * eng.W * 2;
            for (0..eng.S) |s_idx| {
                @memcpy(eng.b_h.ptr[t_off + s_idx * eng.D * 2 ..][0 .. eng.D * 2], raw);
            }
        }
        var saved_ple_tails: [4][2]u32 = .{ eng.ple_tail_toks, eng.ple_tail_toks, eng.ple_tail_toks, eng.ple_tail_toks };
        if (eng.mc.ple[1]) {
            const head_w = eng.mc.ple_dim / 16;
            const ple_all = eng.b_ple_emb.asU16();
            for (0..n_tok) |t| {
                var ple_ids: [16]usize = undefined;
                try eng.ple_policy.step(&eng.ple_tail_toks, toks[t], &ple_ids);
                saved_ple_tails[t] = eng.ple_tail_toks;
                const ple_dst = ple_all[t * eng.mc.ple_dim ..][0..eng.mc.ple_dim];
                for (ple_ids, 0..) |pid, j| {
                    try lookupPleRow(&eng.r, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding", pid, ple_dst[j * head_w ..][0..head_w], eng.ple_info);
                }
            }
        }

        const st_on = stepTimingOn();
        const gp = st_on and gpuProfOn();
        const st_t0: u64 = if (st_on) nowNs() else 0;
        const st_loads0 = eng.ec.loads;
        const st_miss0 = eng.ec.misses;

        if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
        eng.recordFrontSpec(eng.layers[0], n_tok);
        if (c.tf_vk_l0_submit_wait(eng.vk) != 0) return error.VkSubmitFailed;
        if (st_on) {
            step_timing.front_ns += nowNs() - st_t0;
            step_timing.submits += 1;
        }

        const picks_all = eng.b_picks.asU32();
        const pick_stride_u32: usize = PICKS_STRIDE_B / 4;
        const pc_ri: PcTsRot = .{ .len = eng.D, .n = eng.ts_rot_in, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_in))) };
        const pc_rm: PcTsRot = .{ .len = eng.MI, .n = eng.ts_rot_mid, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_mid))) };
        const pc_wb: PcWbM2 = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1, .inj_stride = INJ_STRIDE_B / 2 };

        for (0..eng.mc.layers) |L| {
            const ls = eng.layers[L];
            const st_d0: u64 = if (st_on) nowNs() else 0;
            const sp = eng.ec.planUnionMbSplit(L, picks_all, n_tok, eng.TK, pick_stride_u32, eng.b_spec_tiles_hit, eng.b_spec_pairs_hit, eng.b_spec_tiles_miss, eng.b_spec_pairs_miss);
            var st_d1: u64 = 0;

            if (eng.hit_overlap and !eng.hasHereticMoeCol() and sp.n_hit > 0 and sp.n_miss > 0) {
                if (c.tf_vk_l0_begin_aux(eng.vk) != 0) return error.VkBeginFailed;
                if (ls.ts_sh_gua) eng.bodyRotNb(eng.s_body_rot_mixed, eng.D, 2048, n_tok);
                _ = eng.dispatchLoraShGuaANb(ls, n_tok, false);
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_TS_ROT_BF16, eng.s_ts_rot_in, &pc_ri, @sizeOf(PcTsRot), eng.D / eng.ts_rot_in, n_tok, 1);
                eng.tsRecordSpecMbUp(L, true, @intCast(sp.n_hit), false);
                eng.dispatchSharedGuaBody(ls, n_tok, .spec, false);
                c.tf_vk_l0_barrier(eng.vk);
                if (n_tok == 2 and ls.ts_sh_down and eng.s_body_rot_sh_act >= 0 and !eng.canFuseShDownRot512(ls)) eng.bodyRotNb(eng.s_body_rot_sh_act, eng.MI, 512, 2);
                eng.dispatchLoraShDownANb(ls, n_tok, false);
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_TS_ROT_F32, eng.s_ts_rot_mid, &pc_rm, @sizeOf(PcTsRot), eng.MI / eng.ts_rot_mid, n_tok * eng.TK, 1);
                eng.tsRecordSpecMbDown(L, true, @intCast(sp.n_hit), false);
                if (n_tok == 2 and (eng.hasLoraShDown(L) or (ls.ts_sh_down and (eng.canFuseShDownRot512(ls) or (ls.s_sh_down_p953_pre >= 0 and eng.s_body_rot_sh_act >= 0))))) {
                    const sh_dn_fused = eng.dispatchShDownM2Nb(ls);
                    if (!sh_dn_fused and eng.hasLoraShDown(L)) {
                        c.tf_vk_l0_barrier(eng.vk);
                        eng.dispatchLoraShDownB(ls, n_tok, false, false);
                    }
                } else {
                    eng.dispatchShDownMbNb(ls.ts_sh_down, ls.s_sh_down, n_tok);
                    if (eng.hasLoraShDown(L)) {
                        c.tf_vk_l0_barrier(eng.vk);
                        eng.dispatchLoraShDownB(ls, n_tok, false, false);
                    }
                }
                if (loraTimingOn(eng)) lora_timing.aux_ovl_layers += 1;
                if (c.tf_vk_l0_submit_aux(eng.vk) != 0) return error.VkSubmitFailed;

                try eng.ec.runJobs(&eng.r, sp.n_jobs);
                st_d1 = if (st_on) nowNs() else 0;
                if (st_on) step_timing.demand_ns += st_d1 - st_d0;

                if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
                if (gp) {
                    c.tf_vk_l0_ts_reset(eng.vk, 8);
                    c.tf_vk_l0_ts(eng.vk, 0);
                }
                eng.tsRecordSpecMbUp(L, false, @intCast(sp.n_miss), true);
                if (gp) c.tf_vk_l0_ts(eng.vk, 1);
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_TS_ROT_F32, eng.s_ts_rot_mid, &pc_rm, @sizeOf(PcTsRot), eng.MI / eng.ts_rot_mid, n_tok * eng.TK, 1);
                eng.tsRecordSpecMbDown(L, false, @intCast(sp.n_miss), true);
                eng.dispatchMoeCombine(@intCast(L), n_tok, false);
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_WRITEBACK_M2, eng.s_wb_m2, &pc_wb, @sizeOf(PcWbM2), eng.D / 128, eng.S, n_tok);
                if (gp) c.tf_vk_l0_ts(eng.vk, 2);
            } else {
                if (sp.n_miss > 0) try eng.ec.runJobs(&eng.r, sp.n_jobs);
                st_d1 = if (st_on) nowNs() else 0;
                if (st_on) step_timing.demand_ns += st_d1 - st_d0;

                if (c.tf_vk_l0_begin(eng.vk) != 0) return error.VkBeginFailed;
                if (gp) {
                    c.tf_vk_l0_ts_reset(eng.vk, 8);
                    c.tf_vk_l0_ts(eng.vk, 0);
                }
                const use_hit = sp.n_hit > 0;
                const use_n: u32 = @intCast(if (use_hit) sp.n_hit else sp.n_miss);
                if (ls.ts_sh_gua) eng.bodyRotNb(eng.s_body_rot_mixed, eng.D, 2048, n_tok);
                _ = eng.dispatchLoraShGuaANb(ls, n_tok, false);
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_TS_ROT_BF16, eng.s_ts_rot_in, &pc_ri, @sizeOf(PcTsRot), eng.D / eng.ts_rot_in, n_tok, 1);
                eng.tsRecordSpecMbUp(L, use_hit, use_n, false);
                eng.dispatchSharedGuaBody(ls, n_tok, .spec, false);
                c.tf_vk_l0_barrier(eng.vk);
                if (gp) c.tf_vk_l0_ts(eng.vk, 1);
                eng.dispatchHereticMoeCol(@intCast(L), n_tok, true);
                if (n_tok == 2 and ls.ts_sh_down and eng.s_body_rot_sh_act >= 0 and !eng.canFuseShDownRot512(ls)) eng.bodyRotNb(eng.s_body_rot_sh_act, eng.MI, 512, 2);
                eng.dispatchLoraShDownANb(ls, n_tok, false);
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_TS_ROT_F32, eng.s_ts_rot_mid, &pc_rm, @sizeOf(PcTsRot), eng.MI / eng.ts_rot_mid, n_tok * eng.TK, 1);
                eng.tsRecordSpecMbDown(L, use_hit, use_n, false);
                if (n_tok == 2 and (eng.hasLoraShDown(L) or (ls.ts_sh_down and (eng.canFuseShDownRot512(ls) or (ls.s_sh_down_p953_pre >= 0 and eng.s_body_rot_sh_act >= 0))))) {
                    const sh_dn_fused = eng.dispatchShDownM2Nb(ls);
                    c.tf_vk_l0_barrier(eng.vk);
                    if (!sh_dn_fused) eng.dispatchLoraShDownB(ls, n_tok, false, true);
                } else {
                    eng.dispatchShDownMbNb(ls.ts_sh_down, ls.s_sh_down, n_tok);
                    c.tf_vk_l0_barrier(eng.vk);
                    eng.dispatchLoraShDownB(ls, n_tok, false, true);
                }
                eng.dispatchMoeCombine(@intCast(L), n_tok, false);
                c.tf_vk_l0_dispatch(eng.vk, c.VK_PIPE_WRITEBACK_M2, eng.s_wb_m2, &pc_wb, @sizeOf(PcWbM2), eng.D / 128, eng.S, n_tok);
                if (gp) c.tf_vk_l0_ts(eng.vk, 2);
            }

            if (L + 1 < eng.mc.layers) {
                eng.gp_front_armed = gp;
                eng.recordFrontSpec(eng.layers[L + 1], n_tok);
                eng.gp_front_armed = false;
            } else {
                eng.dispatchHcWbNormM2(eng.ts_final_down, eng.s_final_norm, 0, n_tok);
                eng.dispatchDenseMb(eng.ts_final_down, eng.s_final_down, eng.LR, eng.W, 0, 1, eng.LR, n_tok);
                eng.dispatchHcUpMb(eng.ts_final_up, eng.s_body_rot_low, eng.s_final_up, n_tok);
                eng.dispatchLmHeadMb(n_tok);

                const dry_sets = [4]i32{ eng.s_dry_p0, eng.s_dry_p1, eng.s_dry_p2, eng.s_dry_p3 };
                var any_dry = false;
                for (0..n_tok) |t| {
                    if (dry_n[t] > 0 and dry_sets[t] >= 0) {
                        const pc_d: PcDry = .{ .count = dry_n[t], .vocab = eng.VOCAB };
                        c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_DRY_PENALTY, dry_sets[t], &pc_d, @sizeOf(PcDry), (dry_n[t] + 63) / 64, 1, 1);
                        any_dry = true;
                    }
                }
                if (any_dry) c.tf_vk_l0_barrier(eng.vk);

                const am1_sets = [4]i32{ eng.s_argmax_p1, eng.s_argmax_p1_t1, eng.s_argmax_p1_t2, eng.s_argmax_p1_t3 };
                const am2_sets = [4]i32{ eng.s_argmax_p2, eng.s_argmax_p2_t1, eng.s_argmax_p2_t2, eng.s_argmax_p2_t3 };
                const pc_am: PcArgmax = .{ .vocab = eng.VOCAB };
                for (0..n_tok) |t| {
                    c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_ARGMAX_P1, am1_sets[t], &pc_am, @sizeOf(PcArgmax), 256, 1, 1);
                }
                c.tf_vk_l0_barrier(eng.vk);
                for (0..n_tok) |t| {
                    c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_ARGMAX_P2, am2_sets[t], &pc_am, 0, 1, 1, 1);
                }
            }

            if (gp) c.tf_vk_l0_ts(eng.vk, 3);
            const st_s0: u64 = if (st_on) nowNs() else 0;
            if (st_on) step_timing.record_ns += st_s0 - st_d1;
            if (c.tf_vk_l0_submit_wait(eng.vk) != 0) return error.VkSubmitFailed;
            if (st_on) {
                step_timing.gpu_ns += nowNs() - st_s0;
                step_timing.submits += 1;
            }
            if (gp) {
                var tms: [8]f64 = undefined;
                const nq: u32 = if (L + 1 < eng.mc.layers) 7 else 4;
                if (c.tf_vk_l0_ts_read(eng.vk, nq, &tms) == 0) {
                    step_timing.gp_up += tms[1];
                    step_timing.gp_moe += tms[2];
                    step_timing.gp_front += tms[3] - tms[2];
                    if (nq == 7) {
                        step_timing.gp_pre += tms[4] - tms[2];
                        step_timing.gp_attn += tms[5] - tms[4];
                        step_timing.gp_mlpmix += tms[6] - tms[5];
                        step_timing.gp_router += tms[3] - tms[6];
                    }
                    if (L == 0) step_timing.gp_steps += 1;
                }
            }
        }

        const am_all = eng.b_am_out.asU32();
        var ids: [4]u32 = .{ 0, 0, 0, 0 };
        for (0..n_tok) |t| {
            const ao = am_all[t * (256 / 4) ..];
            if (ao[1] != 0) return error.NonfiniteLogit;
            ids[t] = ao[0];
        }

        // Exact sequential greedy verification: accept toks[1..k-1] while toks[k] == ids[k-1] and non-EOS!
        var acc: u32 = 1;
        const lim: u32 = @min(n_tok, max_accept);
        while (acc < lim) : (acc += 1) {
            if (toks[acc] != ids[acc - 1]) break;
            if (toks[acc] == eos0 or toks[acc] == eos1) break;
        }
        for (0..acc) |t| {
            if (eng.pos + t < eng.stepped_ids.len) {
                eng.stepped_ids[eng.pos + t] = toks[t];
                eng.stepped_len = eng.pos + @as(u32, @intCast(t)) + 1;
            }
        }
        eng.pos += acc;
        eng.conv_bank = (eng.conv_bank + acc) % 5;
        if (eng.mc.ple[1]) eng.ple_tail_toks = saved_ple_tails[acc - 1];
        if (acc == n_tok) {
            eng.cur_bank ^= 1;
        } else {
            if (eng.mtp_vocab_cfg > 0 and ids[acc - 1] >= eng.mtp_vocab_cfg) eng.mtp_hi_misses += 1;
        }
        eng.gdn_pending_undo = acc - 1;
        eng.gdn_pending = (acc > 1);
        eng.mtp_accepted += acc - 1;
        if (acc < n_tok) eng.mtp_rejected += 1;

        if (loraTimingOn(eng)) {
            lora_timing.path_tag = "spec";
            lora_timing.steps += 1;
        }
        if (st_on) {
            step_timing.total_ns += nowNs() - st_t0;
            step_timing.loads += eng.ec.loads - st_loads0;
            step_timing.misses += eng.ec.misses - st_miss0;
            step_timing.steps += 1;
            if (step_timing.steps % 32 == 0) step_timing.report();
        } else if (loraTimingOn(eng) and lora_timing.steps % 32 == 0) {
            lora_timing.report();
        }
        return .{ .ids = ids, .accepted = acc };
    }

    fn copyBytes(eng: *VkQwen4Engine, set: i32, src_off: usize, dst_off: usize, bytes: usize) void {
        const pc: PcCopy = .{ .src_off = @intCast(src_off / 4), .dst_off = @intCast(dst_off / 4), .n = @intCast(bytes / 4) };
        c.tf_vk_l0_dispatch_nb(eng.vk, c.VK_PIPE_COPY_U32, set, &pc, @sizeOf(PcCopy), (pc.n + 255) / 256, 1, 1);
    }

    pub fn prefillChunkTokens(eng: *VkQwen4Engine) u32 {
        return if (eng.ck) |k| k.max_tok else 0;
    }

    fn dispatchGdnRecurGpuBatch(eng: *VkQwen4Engine, ck: *const ChunkPrefill, ls: LayerSets, pos0: usize, bank0: u32, n_tok: u32) !void {
        const vk = eng.vk;
        const n_units: usize = n_tok / 2;
        switch (ck.gdn_recur_mode) {
            .mb => {
                const pc_gr_mb: PcGdnRecurMb = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .gate_sig = @intFromBool(eng.mc.gate == .sigmoid), .norm_mid = @intFromBool(eng.norm_mid_bf16), .eps = eng.mc.eps, .cur_bank = bank0, .x_stride = eng.PW_STRIDE, .n_tok = n_tok };
                c.tf_vk_l0_dispatch(vk, gdnRecurPipeFor(true), ls.s_gdn_recur_mb, &pc_gr_mb, @sizeOf(PcGdnRecurMb), eng.VH, 1, 1);
                eng.pos = @intCast(pos0 + (n_units - 1) * 2);
                eng.cur_bank = bank0 ^ @as(u32, @intCast((n_units - 1) & 1));
            },
            .m2_dyn => {
                const gdn_in_b: usize = 2 * @as(usize, eng.PW_STRIDE) * 2;
                const gdn_fr_b: usize = 2 * @as(usize, eng.CH) * 4;
                const gdn_out_b: usize = 2 * @as(usize, eng.VW) * 2;
                for (0..n_units) |u| {
                    eng.pos = @intCast(pos0 + u * 2);
                    eng.cur_bank = bank0 ^ @as(u32, @intCast(u & 1));
                    const dyn_offs = [3]u32{
                        @intCast(u * gdn_in_b),
                        @intCast(u * gdn_fr_b),
                        @intCast(u * gdn_out_b),
                    };
                    const pc_gr: PcGdnRecurM2 = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .gate_sig = @intFromBool(eng.mc.gate == .sigmoid), .norm_mid = @intFromBool(eng.norm_mid_bf16), .eps = eng.mc.eps, .cur_bank = 1, .x_stride = eng.PW_STRIDE, .has_pending = 0 };
                    c.tf_vk_l0_dispatch_dyn(vk, c.VK_PIPE_GDN_RECUR_M2_DYN, ls.s_gdn_recur_m2_dyn, &dyn_offs, 3, &pc_gr, @sizeOf(PcGdnRecurM2), eng.VH, 1, 1);
                }
            },
            .m2_copy => {
                const gdn_in_b: usize = 2 * @as(usize, eng.PW_STRIDE) * 2;
                const gdn_fr_b: usize = 2 * @as(usize, eng.CH) * 4;
                const gdn_out_b: usize = 2 * @as(usize, eng.VW) * 2;
                for (0..n_units) |u| {
                    eng.pos = @intCast(pos0 + u * 2);
                    eng.cur_bank = bank0 ^ @as(u32, @intCast(u & 1));
                    eng.copyBytes(ck.s_hmx_gdn_in, u * gdn_in_b, 0, gdn_in_b);
                    eng.copyBytes(ck.s_fb_gdn_front_in, u * gdn_fr_b, 0, gdn_fr_b);
                    c.tf_vk_l0_barrier(vk);
                    const pc_gr: PcGdnRecurM2 = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .gate_sig = @intFromBool(eng.mc.gate == .sigmoid), .norm_mid = @intFromBool(eng.norm_mid_bf16), .eps = eng.mc.eps, .cur_bank = 1, .x_stride = eng.PW_STRIDE, .has_pending = 0 };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_RECUR_M2, ls.s_gdn_recur, &pc_gr, @sizeOf(PcGdnRecurM2), eng.VH, 1, 1);
                    eng.copyBytes(ck.s_hmx_gdn_out, 0, u * gdn_out_b, gdn_out_b);
                    c.tf_vk_l0_barrier(vk);
                    if ((u + 1) % ck_submit_units == 0 and u + 1 < n_units) {
                        if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                    }
                }
            },
        }
    }

    fn dispatchQsaAttnMb(eng: *VkQwen4Engine, ck: *const ChunkPrefill, ls: LayerSets, pos0: u32, n_tok: u32, tok_off: u32) void {
        const vk = eng.vk;
        const sc: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD)));
        if (ck.qsa_coop_on and ls.s_qsa_pack_kv_f16 >= 0 and ck.s_qsa_pack_q_f16 >= 0 and ck.s_qsa_attn_coop_f16 >= 0) {
            const g_size: u32 = eng.NQ / eng.NKV;
            const g_shift: u32 = @ctz(g_size);
            const g_mask: u32 = g_size - 1;
            const n_q_rows_pad: u32 = ((n_tok * g_size + 63) / 64) * 64;
            const n_m_tiles: u32 = n_q_rows_pad / 64;
            const ntok_all: u32 = pos0 + n_tok;
            const n_blk32: u32 = (((ntok_all + 127) / 128) * 128) / 32;
            const half_sc: f32 = @sqrt(sc);
            for (0..eng.NKV) |kvh_us| {
                const kvh: u32 = @intCast(kvh_us);
                const pc_pq: PcQsaPackQF16 = .{
                    .nq = eng.NQ,
                    .kvh = kvh,
                    .g_size = g_size,
                    .g_shift = g_shift,
                    .g_mask = g_mask,
                    .n_tok = n_tok,
                    .tok_off = tok_off,
                    .scale = half_sc,
                };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_PACK_Q_F16, ck.s_qsa_pack_q_f16, &pc_pq, @sizeOf(PcQsaPackQF16), n_q_rows_pad, 1, 1);
                const pc_pkv: PcQsaPackKvF16 = .{
                    .nkv = eng.NKV,
                    .kvh = kvh,
                    .ntok_all = ntok_all,
                    .k_scale = half_sc,
                };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_PACK_KV_F16, ls.s_qsa_pack_kv_f16, &pc_pkv, @sizeOf(PcQsaPackKvF16), n_blk32, 8, 1);
                c.tf_vk_l0_barrier(vk);
                const pc_ac: PcQsaAttnCoopF16 = .{
                    .nq = eng.NQ,
                    .kvh = kvh,
                    .g_size = g_size,
                    .g_shift = g_shift,
                    .g_mask = g_mask,
                    .pos0 = pos0,
                    .n_tok = n_tok,
                    .qsa_pw = eng.QSA_PW,
                    .tok_off = tok_off,
                };
                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_ATTN_COOP_F16, ck.s_qsa_attn_coop_f16, &pc_ac, @sizeOf(PcQsaAttnCoopF16), n_m_tiles, 1, 1);
            }
            return;
        }
        const pc_qa_mb: PcQsaAttnMb = .{
            .nq = eng.NQ,
            .nkv = eng.NKV,
            .hd = eng.HD,
            .pos0 = pos0,
            .n_tok = n_tok,
            .qsa_pw = eng.QSA_PW,
            .scale = sc,
            .tok_off = tok_off,
        };
        if (ck.qsa_chunk_on and ls.s_qsa_attn_chunk_mb >= 0 and (pos0 + n_tok >= ck.qsa_chunk_min_ctx)) {
            c.tf_vk_l0_dispatch(vk, ck.qsa_chunk_pipe, ls.s_qsa_attn_chunk_mb, &pc_qa_mb, @sizeOf(PcQsaAttnMb), eng.NQ / 4, (n_tok + 3) / 4, 1);
        } else {
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_ATTN_MB, ls.s_qsa_attn_mb, &pc_qa_mb, @sizeOf(PcQsaAttnMb), eng.NQ, (n_tok + 3) / 4, 1);
        }
    }

    /// Layer-major prefill of `toks` (no logits). Leaves the engine exactly where the token-major loop
    /// would: same KV / GDN / PLE state, pos, cur_bank and stepped ids; with the draft head loaded it also
    /// runs the same mtpAbsorb calls (stream 0 with the pair's second token, stream 1 with the token after
    /// the pair, `mtp_next` for the last pair). Every unit (pair with the draft head, token without) runs
    /// the identical decode kernels with identical inputs, so results are bit-identical to stepPair/step;
    /// only the expert reads change: per layer, the union of the chunk's picks is loaded once.
    /// toks.len must be a multiple of the unit size and <= prefillChunkTokens().
    pub fn prefillChunk(eng: *VkQwen4Engine, toks: []const u32, mtp_next: u32) !void {
        eng.syncSpecToM2();
        eng.flushGdnPending();
        if (std.c.getenv("TF_VK_CK_SUBMIT_UNITS")) |v| ck_submit_units = @max(@as(usize, 1), std.fmt.parseInt(usize, std.mem.span(v), 10) catch 64);
        const ck: *ChunkPrefill = if (eng.ck) |*k| k else return error.PrefillChunkOff;
        if (toks.len == 0) return;
        const ut: usize = ck.unit_tok;
        if (toks.len % ut != 0 or toks.len > ck.max_tok) return error.BadPrefillChunk;
        if (eng.pos + toks.len >= eng.MAX_CTX) return error.ContextOverflow;
        const n_units = toks.len / ut;
        const pos0 = eng.pos;
        const bank0 = eng.cur_bank;
        const D2: usize = @as(usize, eng.D) * 2;
        const W2: usize = @as(usize, eng.W) * 2;
        const ple_dim: usize = eng.mc.ple_dim;

        const do_prof = (std.c.getenv("TF_VK_PROFILE") != null);
        const t_ple0: u64 = if (do_prof) nowNs() else 0;
        var t_ple_io_ns: u64 = 0;

        // Host side: compute sequential PLE n-gram IDs first, then load all embeddings + PLE rows in parallel.
        const n_tok_all: usize = toks.len;
        const max_ple_shards = 256;
        const want_ple_odirect: bool = blk: {
            if (std.c.getenv("TF_VK_PLE_ODIRECT")) |v| {
                const s = std.mem.span(v);
                if (s.len > 0 and s[0] == '0') break :blk false;
                if (s.len > 0 and s[0] == '1') break :blk true;
            }
            break :blk true;
        };
        const ple_threads_req: usize = blk: {
            if (std.c.getenv("TF_VK_PLE_THREADS")) |v| {
                const n = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 16;
                break :blk @max(@as(usize, 1), @min(@as(usize, 16), n));
            }
            break :blk if (want_ple_odirect) 16 else 1;
        };
        const ShardLoc = struct {
            fd: std.c.fd_t = -1,
            dir_fd: std.c.fd_t = -1,
            use_odirect: bool = false,
            base: u64 = 0,
            rows: usize = 0,
            s_fd: std.c.fd_t = -1,
            s_dir_fd: std.c.fd_t = -1,
            s_use_odirect: bool = false,
            s_base: u64 = 0,
        };
        var emb_loc: ShardLoc = .{};
        var ple_locs: [max_ple_shards]ShardLoc = @splat(.{});
        var n_ple_shards: usize = 0;
        var ple_uniq_dbg: usize = 0;
        var ple_nth_dbg: usize = 0;
        var can_fast_pread = true;
        if (can_fast_pread) {
            const files = eng.r.checkpoint.files.items;
            for (files, 0..) |*f, fi| {
                if (f.names.get("model.language_model.embed_tokens.weight")) |ew| {
                    const use_od = want_ple_odirect and fi < eng.ec.n_shards and eng.ec.use_odirect[fi];
                    const dfd = if (use_od) eng.ec.dir_fds[fi] else f.file.handle;
                    emb_loc = .{ .fd = f.file.handle, .dir_fd = dfd, .use_odirect = use_od, .base = f.data + ew.begin, .rows = 0 };
                    break;
                }
            }
            if (emb_loc.fd < 0) can_fast_pread = false;
            if (can_fast_pread and eng.mc.ple[1]) {
                var nb_ple: [200]u8 = undefined;
                var nb_sc: [200]u8 = undefined;
                for (0..max_ple_shards) |si| {
                    const wn = std.fmt.bufPrint(&nb_ple, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{si}) catch break;
                    const t_hdr = eng.r.header.get(wn) orelse break;
                    var found_fd: std.c.fd_t = -1;
                    var found_dfd: std.c.fd_t = -1;
                    var found_od: bool = false;
                    var found_base: u64 = 0;
                    for (files, 0..) |*f, fi| {
                        if (f.names.get(wn)) |ew| {
                            found_fd = f.file.handle;
                            found_od = want_ple_odirect and fi < eng.ec.n_shards and eng.ec.use_odirect[fi];
                            found_dfd = if (found_od) eng.ec.dir_fds[fi] else f.file.handle;
                            found_base = f.data + ew.begin;
                            break;
                        }
                    }
                    if (found_fd < 0) {
                        can_fast_pread = false;
                        break;
                    }
                    var loc: ShardLoc = .{ .fd = found_fd, .dir_fd = found_dfd, .use_odirect = found_od, .base = found_base, .rows = t_hdr.shape[0] };
                    if (eng.ple_info.format == .nvfp4) {
                        const sn = std.fmt.bufPrint(&nb_sc, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{d}.weight_scale", .{si}) catch {
                            can_fast_pread = false;
                            break;
                        };
                        var s_found = false;
                        for (files, 0..) |*f, fi| {
                            if (f.names.get(sn)) |ew| {
                                loc.s_fd = f.file.handle;
                                loc.s_use_odirect = want_ple_odirect and fi < eng.ec.n_shards and eng.ec.use_odirect[fi];
                                loc.s_dir_fd = if (loc.s_use_odirect) eng.ec.dir_fds[fi] else f.file.handle;
                                loc.s_base = f.data + ew.begin;
                                s_found = true;
                                break;
                            }
                        }
                        if (!s_found) {
                            can_fast_pread = false;
                            break;
                        }
                    }
                    ple_locs[si] = loc;
                    n_ple_shards += 1;
                }
                if (n_ple_shards == 0) can_fast_pread = false;
            }
        }

        if (can_fast_pread) {
            const has_mtp_stage = (ut == 2 and eng.mtp != null and ck.s_mtp_emb_in >= 0);

            // 1. Embeddings: sort unique token IDs? Even simpler, read each tok once and reuse for mtp_emb[ti - 1].
            const EmbReq = struct { tok: u32, ti: u16, is_mtp_tail: bool };
            var emb_reqs: [1025]EmbReq = undefined;
            var n_emb_reqs: usize = 0;
            for (0..n_tok_all) |ti| {
                emb_reqs[n_emb_reqs] = .{ .tok = toks[ti], .ti = @intCast(ti), .is_mtp_tail = false };
                n_emb_reqs += 1;
            }
            if (has_mtp_stage) {
                emb_reqs[n_emb_reqs] = .{ .tok = mtp_next, .ti = @intCast(n_tok_all - 1), .is_mtp_tail = true };
                n_emb_reqs += 1;
            }
            std.mem.sortUnstable(EmbReq, emb_reqs[0..n_emb_reqs], {}, struct {
                fn lt(_: void, a: EmbReq, b: EmbReq) bool {
                    return a.tok < b.tok;
                }
            }.lt);
            var emb: [4096]u8 = undefined;
            var last_tok: u32 = 0xFFFF_FFFF;
            for (emb_reqs[0..n_emb_reqs]) |er| {
                if (er.tok != last_tok) {
                    const tio0: u64 = if (do_prof) nowNs() else 0;
                    if (!preadAll(emb_loc.fd, emb[0..D2], emb_loc.base + @as(u64, er.tok) * D2)) return error.ShortRead;
                    if (do_prof) t_ple_io_ns += nowNs() - tio0;
                    last_tok = er.tok;
                }
                if (er.is_mtp_tail) {
                    @memcpy(ck.b_mtp_emb_ck.ptr[@as(usize, er.ti) * D2 ..][0..D2], emb[0..D2]);
                } else {
                    const ti: usize = er.ti;
                    const u = ti / ut;
                    const j = ti % ut;
                    const dst = ck.b_h.ptr[u * ck.h_bytes + j * W2 ..][0..W2];
                    for (0..eng.S) |s_idx| @memcpy(dst[s_idx * D2 ..][0..D2], emb[0..D2]);
                    if (has_mtp_stage and ti > 0) {
                        @memcpy(ck.b_mtp_emb_ck.ptr[(ti - 1) * D2 ..][0..D2], emb[0..D2]);
                    }
                }
            }

            // 2. PLE n-gram rows: compute sequential IDs, deduplicate + sort by pid, and load via
            // O_DIRECT + multi-thread QD=8 (bypasses Android /sdcard FUSE page-cache lock) with a
            // 512-byte FP8->BF16 LUT (100% bit-exact).
            if (eng.mc.ple[1]) {
                const PleReq = struct { pid: usize, ti: u16, jj: u8 };
                const ple_reqs = try eng.a.alloc(PleReq, n_tok_all * 16);
                defer eng.a.free(ple_reqs);
                var n_ple_reqs: usize = 0;
                for (0..n_tok_all) |ti| {
                    var ple_ids: [16]usize = undefined;
                    try eng.ple_policy.step(&eng.ple_tail_toks, toks[ti], &ple_ids);
                    for (ple_ids, 0..) |pid, jj| {
                        ple_reqs[n_ple_reqs] = .{ .pid = pid, .ti = @intCast(ti), .jj = @intCast(jj) };
                        n_ple_reqs += 1;
                    }
                }
                std.mem.sortUnstable(PleReq, ple_reqs[0..n_ple_reqs], {}, struct {
                    fn lt(_: void, a: PleReq, b: PleReq) bool {
                        return a.pid < b.pid;
                    }
                }.lt);
                const uniq_off = try eng.a.alloc(u16, n_ple_reqs + 1);
                defer eng.a.free(uniq_off);
                var n_uniq: usize = 0;
                for (0..n_ple_reqs) |i| {
                    if (i == 0 or ple_reqs[i].pid != ple_reqs[i - 1].pid) {
                        uniq_off[n_uniq] = @intCast(i);
                        n_uniq += 1;
                    }
                }
                uniq_off[n_uniq] = @intCast(n_ple_reqs);

                var ple_lut: [256]u16 = undefined;
                for (0..256) |b| {
                    ple_lut[b] = roundBf16(fp8E4M3(@intCast(b)) * eng.ple_info.scale);
                }
                const head_w = ple_dim / 16;
                const rows0 = ple_locs[0].rows;

                const PleCtx = struct {
                    ple_reqs: []const PleReq,
                    uniq_off: []const u16,
                    ple_locs: []const ShardLoc,
                    ple_lut: *const [256]u16,
                    ple_info: ple_decode.PleInfo,
                    b_ple_ptr: [*]u8,
                    ple_bytes: usize,
                    ple_dim: usize,
                    head_w: usize,
                    rows0: usize,
                    ut: usize,
                    do_prof: bool,
                    io_ns: std.atomic.Value(u64),
                    err_flag: std.atomic.Value(u32),

                    fn run(self: *@This(), lo: usize, hi: usize) void {
                        var conv_row: [512]u16 = undefined;
                        var page_buf: [8192]u8 align(4096) = undefined;
                        var page_fd: std.c.fd_t = -1;
                        var page_off: u64 = std.math.maxInt(u64);
                        var page_valid: usize = 0;
                        var sc_page_buf: [4096]u8 = undefined;
                        var sc_page_fd: std.c.fd_t = -1;
                        var sc_page_off: u64 = std.math.maxInt(u64);
                        var sc_page_valid: usize = 0;
                        var tmp_raw: [512]u8 = undefined;
                        var tmp_sc: [64]u8 = undefined;
                        const row_bytes: usize = if (self.ple_info.format == .nvfp4) self.head_w / 2 else self.head_w;
                        const sc_bytes: usize = self.head_w / 16;
                        for (lo..hi) |ui| {
                            const r0: usize = self.uniq_off[ui];
                            const r1: usize = self.uniq_off[ui + 1];
                            const pid = self.ple_reqs[r0].pid;
                            var shard = pid / self.rows0;
                            var row = pid - shard * self.rows0;
                            while (shard < self.ple_locs.len and row >= self.ple_locs[shard].rows) {
                                row -= self.ple_locs[shard].rows;
                                shard += 1;
                            }
                            if (shard >= self.ple_locs.len) {
                                self.err_flag.store(1, .release);
                                return;
                            }
                            const sloc = self.ple_locs[shard];
                            const byte_off: u64 = sloc.base + @as(u64, row) * row_bytes;
                            const pg_off: u64 = byte_off & ~@as(u64, 4095);
                            const in_pg: usize = @intCast(byte_off - pg_off);
                            const need_len: usize = if (in_pg + row_bytes <= 4096) 4096 else 8192;
                            const rfd = if (sloc.use_odirect) sloc.dir_fd else sloc.fd;
                            var raw_slice: []const u8 = undefined;
                            if (rfd == page_fd and pg_off == page_off and need_len <= page_valid) {
                                raw_slice = page_buf[in_pg..][0..row_bytes];
                            } else if (rfd == page_fd and page_valid == 8192 and pg_off == page_off + 4096 and need_len == 4096) {
                                raw_slice = page_buf[4096 + in_pg ..][0..row_bytes];
                            } else {
                                const tio0: u64 = if (self.do_prof) nowNs() else 0;
                                if (preadAll(rfd, page_buf[0..need_len], pg_off)) {
                                    if (self.do_prof) _ = self.io_ns.fetchAdd(nowNs() - tio0, .monotonic);
                                    page_fd = rfd;
                                    page_off = pg_off;
                                    page_valid = need_len;
                                    raw_slice = page_buf[in_pg..][0..row_bytes];
                                } else {
                                    if (!preadAll(sloc.fd, tmp_raw[0..row_bytes], byte_off)) {
                                        self.err_flag.store(2, .release);
                                        return;
                                    }
                                    if (self.do_prof) _ = self.io_ns.fetchAdd(nowNs() - tio0, .monotonic);
                                    raw_slice = tmp_raw[0..row_bytes];
                                }
                            }
                            if (self.ple_info.format == .nvfp4) {
                                const sc_off: u64 = sloc.s_base + @as(u64, row) * sc_bytes;
                                const spg_off: u64 = sc_off & ~@as(u64, 4095);
                                const sc_in_pg: usize = @intCast(sc_off - spg_off);
                                var sc_slice: []const u8 = undefined;
                                if (sc_in_pg + sc_bytes <= 4096 and sloc.s_fd == sc_page_fd and spg_off == sc_page_off and sc_in_pg + sc_bytes <= sc_page_valid) {
                                    sc_slice = sc_page_buf[sc_in_pg..][0..sc_bytes];
                                } else if (sc_in_pg + sc_bytes <= 4096) {
                                    const tio1: u64 = if (self.do_prof) nowNs() else 0;
                                    if (preadAll(sloc.s_fd, &sc_page_buf, spg_off)) {
                                        if (self.do_prof) _ = self.io_ns.fetchAdd(nowNs() - tio1, .monotonic);
                                        sc_page_fd = sloc.s_fd;
                                        sc_page_off = spg_off;
                                        sc_page_valid = sc_page_buf.len;
                                        sc_slice = sc_page_buf[sc_in_pg..][0..sc_bytes];
                                    } else {
                                        if (!preadAll(sloc.s_fd, tmp_sc[0..sc_bytes], sc_off)) {
                                            self.err_flag.store(2, .release);
                                            return;
                                        }
                                        if (self.do_prof) _ = self.io_ns.fetchAdd(nowNs() - tio1, .monotonic);
                                        sc_slice = tmp_sc[0..sc_bytes];
                                    }
                                } else {
                                    const tio1: u64 = if (self.do_prof) nowNs() else 0;
                                    if (!preadAll(sloc.s_fd, tmp_sc[0..sc_bytes], sc_off)) {
                                        self.err_flag.store(2, .release);
                                        return;
                                    }
                                    if (self.do_prof) _ = self.io_ns.fetchAdd(nowNs() - tio1, .monotonic);
                                    sc_slice = tmp_sc[0..sc_bytes];
                                }
                                ple_decode.decodeNvfp4Row(raw_slice, sc_slice, self.ple_info.scale, conv_row[0..self.head_w]);
                            } else {
                                for (0..self.head_w) |k| {
                                    conv_row[k] = self.ple_lut[raw_slice[k]];
                                }
                            }
                            for (self.ple_reqs[r0..r1]) |pr| {
                                const ti: usize = pr.ti;
                                const u = ti / self.ut;
                                const j = ti % self.ut;
                                const pbytes: []align(2) u8 = @alignCast(self.b_ple_ptr[u * self.ple_bytes + j * self.ple_dim * 2 ..][0 .. self.ple_dim * 2]);
                                const pd = std.mem.bytesAsSlice(u16, pbytes);
                                @memcpy(pd[@as(usize, pr.jj) * self.head_w ..][0..self.head_w], conv_row[0..self.head_w]);
                            }
                        }
                    }
                };

                var pctx: PleCtx = .{
                    .ple_reqs = ple_reqs[0..n_ple_reqs],
                    .uniq_off = uniq_off[0 .. n_uniq + 1],
                    .ple_locs = ple_locs[0..n_ple_shards],
                    .ple_lut = &ple_lut,
                    .ple_info = eng.ple_info,
                    .b_ple_ptr = ck.b_ple.ptr,
                    .ple_bytes = ck.ple_bytes,
                    .ple_dim = ple_dim,
                    .head_w = head_w,
                    .rows0 = rows0,
                    .ut = ut,
                    .do_prof = do_prof,
                    .io_ns = std.atomic.Value(u64).init(0),
                    .err_flag = std.atomic.Value(u32).init(0),
                };
                const n_th: usize = if (n_uniq >= 32) @min(ple_threads_req, n_uniq) else 1;
                ple_uniq_dbg = n_uniq;
                ple_nth_dbg = n_th;
                if (n_th <= 1) {
                    pctx.run(0, n_uniq);
                } else {
                    var threads: [16]?std.Thread = @splat(null);
                    for (1..n_th) |t| {
                        const lo = (t * n_uniq) / n_th;
                        const hi = ((t + 1) * n_uniq) / n_th;
                        threads[t] = std.Thread.spawn(.{}, PleCtx.run, .{ &pctx, lo, hi }) catch null;
                        if (threads[t] == null) pctx.run(lo, hi);
                    }
                    pctx.run(0, n_uniq / n_th);
                    for (1..n_th) |t| {
                        if (threads[t]) |th| th.join();
                    }
                }
                const ef = pctx.err_flag.load(.acquire);
                if (ef == 1) return error.TokenOutOfRange;
                if (ef == 2) return error.ShortRead;
                if (do_prof) t_ple_io_ns += pctx.io_ns.load(.monotonic);
            }
        } else {
            for (0..n_units) |u| {
                for (0..ut) |j| {
                    const ti = u * ut + j;
                    const tok = toks[ti];
                    const dst = ck.b_h.ptr[u * ck.h_bytes + j * W2 ..][0..W2];
                    var emb: [4096]u8 = undefined;
                    const raw = try tensor_bytes.slice(&eng.r, "model.language_model.embed_tokens.weight", @as(usize, tok) * D2, D2, emb[0..D2]);
                    for (0..eng.S) |s_idx| @memcpy(dst[s_idx * D2 ..][0..D2], raw);
                    if (ut == 2 and eng.mtp != null and ck.s_mtp_emb_in >= 0) {
                        const next_t = if (ti + 1 < toks.len) toks[ti + 1] else mtp_next;
                        const mdst = ck.b_mtp_emb_ck.ptr[ti * D2 ..][0..D2];
                        const mraw = try tensor_bytes.slice(&eng.r, "model.language_model.embed_tokens.weight", @as(usize, next_t) * D2, D2, mdst);
                        if (mraw.ptr != mdst.ptr) @memcpy(mdst, mraw);
                    }
                    if (eng.mc.ple[1]) {
                        var ple_ids: [16]usize = undefined;
                        try eng.ple_policy.step(&eng.ple_tail_toks, tok, &ple_ids);
                        const head_w = ple_dim / ple_ids.len;
                        const pbytes: []align(2) u8 = @alignCast(ck.b_ple.ptr[u * ck.ple_bytes + j * ple_dim * 2 ..][0 .. ple_dim * 2]);
                        const pd = std.mem.bytesAsSlice(u16, pbytes);
                        try eng.ec.lookupPlePairCached(&eng.r, &ple_ids, &.{}, pd, &.{}, head_w, eng.ple_info);
                    }
                }
            }
        }
        const t_ple_ns: u64 = if (do_prof) nowNs() - t_ple0 else 0;

        const saved_pf = eng.pf_max;
        eng.pf_max = 0; // no next-layer prefetch inside a chunk (it only warms the cache)
        defer eng.pf_max = saved_pf;
        const vk = eng.vk;
        const tk: usize = eng.TK;
        const picks_tok_stride: usize = if (ut == 2) PICKS_STRIDE_B else 0;

        var t_a1_ns: u64 = 0;
        var t_a2_ns: u64 = 0;
        var t_a3_ns: u64 = 0;
        var t_a3_gdn_ns: u64 = 0;
        var t_a3_qsa_ns: u64 = 0;
        var t_a4_ns: u64 = 0;
        var t_a5_ns: u64 = 0;
        var t_b_ns: u64 = 0;
        var t_b_load_ns: u64 = 0;
        var t_b_gpu_wait_ns: u64 = 0;
        var t_c_ns: u64 = 0;
        var t_c_routed_ns: u64 = 0;

        for (0..eng.mc.layers) |L| {
            const ls = eng.layers[L];
            const tp0: u64 = if (do_prof) nowNs() else 0;

            // Phase A: attention / GDN half of layer L for every unit, in order (the recurrent state, the
            // KV cache and the conv banks advance unit by unit), then snapshot what the MLP half reads.
            if (eng.hmx_prefill and ck.hmx_on and ut == 2 and n_units >= 8) {
                const n_tok: u32 = @intCast(n_units * 2);
                // A1 (GPU): PLE + Attn HC mix -> b_hmx_mixed[n_tok, D]
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                if (!ls.has_ple and ck.hc_mb_on) {
                    const pc_an: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 0, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ls.s_attn_norm_mb, &pc_an, @sizeOf(PcWbNormM2), eng.S, n_tok, 1);
                    const pc_ad: PcQ4SnMb = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN64_MB, ls.s_attn_down_mb, &pc_ad, @sizeOf(PcQ4SnMb), eng.LR, (n_tok + 3) / 4, 1);
                    const pc_ai: PcBf16Mb = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_MB, ls.s_attn_inj_mb, &pc_ai, @sizeOf(PcBf16Mb), eng.S, (n_tok + 3) / 4, 1);
                    c.tf_vk_l0_barrier(vk);
                    const pc_au: PcUpMixMb = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, ls.s_attn_up_mb, &pc_au, @sizeOf(PcUpMixMb), (eng.D + 3) / 4, (n_tok + 3) / 4, 1);
                } else {
                    for (0..n_units) |u| {
                        eng.copyBytes(ck.s_h_in, u * ck.h_bytes, 0, ck.h_bytes);
                        if (ls.has_ple) eng.copyBytes(ck.s_ple_in, u * ck.ple_bytes, 0, ck.ple_bytes);
                        c.tf_vk_l0_barrier(vk);
                        eng.cur_bank = bank0 ^ @as(u32, @intCast(u & 1));
                        if (ls.has_ple) {
                            const pc_pk: PcQ8M2 = .{ .n = eng.W, .k = @intCast(eng.mc.ple_dim), .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.W + eng.D };
                            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_m2, ls.s_ple_key, &pc_pk, @sizeOf(PcQ8M2), eng.gemvGrid(eng.W), 1, 1);
                            const pc_pv: PcQ8M2 = .{ .n = eng.D, .k = @intCast(eng.mc.ple_dim), .out_off = eng.W, .act = 0, .streams = eng.S, .y_stride = eng.W + eng.D };
                            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_m2, ls.s_ple_val, &pc_pv, @sizeOf(PcQ8M2), eng.gemvGrid(eng.D), 1, 1);
                            c.tf_vk_l0_barrier(vk);
                            const pc_pg: PcPleGate = .{ .hidden = eng.D, .streams = eng.S, .eps = eng.mc.eps };
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_PLE_GATE, ls.s_ple_gate, &pc_pg, @sizeOf(PcPleGate), eng.S, 1, 1);
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_PLE_GATE, ls.s_ple_gate_t1, &pc_pg, @sizeOf(PcPleGate), eng.S, 1, 1);
                            c.tf_vk_l0_barrier(vk);
                            const pc_pc: PcPleConvM2 = .{ .wide = eng.W, .taps = @intCast(eng.mc.ple_conv), .dil = @intCast(eng.mc.ngram), .cur_bank = eng.cur_bank };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_PLE_CONV_M2, ls.s_ple_conv, &pc_pc, @sizeOf(PcPleConvM2), (eng.W + 255) / 256, 1, 1);
                        }
                        const pc_an: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 0, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ls.s_attn_norm, &pc_an, @sizeOf(PcWbNormM2), eng.S, 2, 1);
                        const pc_ad: PcQ8M2 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR };
                        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn_m2, ls.s_attn_down, &pc_ad, @sizeOf(PcQ8M2), eng.snM2Grid(eng.LR), 1, 1);
                        const pc_ai: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ls.s_attn_inj, &pc_ai, @sizeOf(PcBf16M2), eng.S, 1, 1);
                        c.tf_vk_l0_barrier(vk);
                        const pc_au: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_M2, ls.s_attn_up, &pc_au, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
                        c.tf_vk_l0_barrier(vk);
                        eng.copyBytes(ck.s_snap_h, 0, u * ck.snap_stride, ck.h_bytes);
                        eng.copyBytes(ck.s_hmx_inj_out, 0, u * ck.sz_inj, ck.sz_inj);
                        eng.copyBytes(ck.s_hmx_mixed_out, 0, u * ck.sz_mixed, ck.sz_mixed);
                        c.tf_vk_l0_barrier(vk);
                    }
                }
                if (c.tf_vk_l0_submit_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
                const tp1: u64 = if (do_prof) nowNs() else 0;
                t_a1_ns += tp1 - tp0;

                // A2 (Hexagon v81 HMX) + A3 (Adreno GPU): pipeline in 128-token stripes so CDSP A2(s+1)
                // runs concurrently with GPU A3(s) (100% bit-exact, zero extra VRAM).
                const want_a23_pipe: bool = blk: {
                    if (std.c.getenv("TF_VK_A23_PIPE")) |v| {
                        if (std.mem.span(v).len > 0 and std.mem.span(v)[0] == '0') break :blk false;
                    }
                    break :blk true;
                };
                const can_a23_pipe = want_a23_pipe and n_tok > 128 and ((ls.is_linear and ck.gdn_mb_on and !eng.gdn_pending) or (!ls.is_linear and ck.qsa_mb_on));
                if (can_a23_pipe) {
                    var gpu_in_flight = false;
                    errdefer if (gpu_in_flight) {
                        _ = c.tf_vk_l0_wait(vk);
                    };
                    const TestFailA23 = struct {
                        var fired: bool = false;
                    };
                    const test_hmx_fail: bool = blk_tf: {
                        if (!TestFailA23.fired) {
                            if (std.c.getenv("TF_VK_TEST_HMX_FAIL")) |v| {
                                if (std.mem.span(v).len > 0 and std.mem.span(v)[0] == '1') break :blk_tf true;
                            }
                        }
                        break :blk_tf false;
                    };
                    var stripe_bank: u32 = bank0;
                    if (ls.is_linear) {
                        // Launch a/b projections for all n_tok tokens on GPU in parallel with CDSP stripe 0.
                        const ta3_0: u64 = if (do_prof) nowNs() else 0;
                        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                        const pc_b_mb: PcQ4SnMb = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE, .n_tok = n_tok };
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_b_mb, &pc_b_mb, @sizeOf(PcQ4SnMb), (eng.VH + 3) / 4, (n_tok + 3) / 4, 1);
                        const pc_a_mb: PcQ4SnMb = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW + eng.VH, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE, .n_tok = n_tok };
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_a_mb, &pc_a_mb, @sizeOf(PcQ4SnMb), (eng.VH + 3) / 4, (n_tok + 3) / 4, 1);
                        if (c.tf_vk_l0_submit_async(vk) != 0) {
                return error.VkSubmitFailed;
            }
                        if (do_prof) t_a3_ns += nowNs() - ta3_0;
                        gpu_in_flight = true;
                    }
                    var r0: u32 = 0;
                    while (r0 < n_tok) : (r0 += 128) {
                        const m: u32 = @min(@as(u32, 128), n_tok - r0);
                        if (test_hmx_fail and r0 == 128 and gpu_in_flight) {
                            TestFailA23.fired = true;
                            std.debug.print("VK_HMX_TEST_INJECT_FAIL stage=a23 L={d} r0={d} gpu_in_flight=1\n", .{ L, r0 });
                            return error.HmxGemmFailed;
                        }
                        const ta2_0: u64 = if (do_prof) nowNs() else 0;
                        const a_ptr = ck.b_hmx_mixed.asU16().ptr + @as(usize, r0) * eng.D;
                        if (ls.is_linear) {
                            const c_ptr = ck.b_hmx_gdn_in.asU16().ptr + @as(usize, r0) * eng.PW_STRIDE;
                            if (c.tf_hmx_gemm_q4_bf16(a_ptr, eng.D, ls.hmx_qkv, c_ptr, eng.PW_STRIDE, 0, m, eng.D, eng.CH) != 0) return error.HmxGemmFailed;
                            if (c.tf_hmx_gemm_q4_bf16(a_ptr, eng.D, ls.hmx_z, c_ptr, eng.PW_STRIDE, eng.CH, m, eng.D, eng.VW) != 0) return error.HmxGemmFailed;
                        } else {
                            const c_ptr = ck.b_hmx_qsa_in.asU16().ptr + @as(usize, r0) * eng.QSA_PW;
                            if (c.tf_hmx_gemm_q4_bf16(a_ptr, eng.D, ls.hmx_q, c_ptr, eng.QSA_PW, 0, m, eng.D, eng.NQ * 2 * eng.HD) != 0) return error.HmxGemmFailed;
                            if (c.tf_hmx_gemm_q4_bf16(a_ptr, eng.D, ls.hmx_k, c_ptr, eng.QSA_PW, eng.NQ * 2 * eng.HD, m, eng.D, eng.NKV * eng.HD) != 0) return error.HmxGemmFailed;
                            if (c.tf_hmx_gemm_q4_bf16(a_ptr, eng.D, ls.hmx_v, c_ptr, eng.QSA_PW, eng.NQ * 2 * eng.HD + eng.NKV * eng.HD, m, eng.D, eng.NKV * eng.HD) != 0) return error.HmxGemmFailed;
                        }
                        const ta3_1: u64 = if (do_prof) nowNs() else 0;
                        if (do_prof) t_a2_ns += ta3_1 - ta2_0;

                        if (gpu_in_flight) {
                            if (c.tf_vk_l0_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
                            gpu_in_flight = false;
                        }
                        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                        if (ls.is_linear) {
                            eng.dispatchLoraInProjZ(ls, m, r0, true);
                            const pc_gf_mb: PcGdnFrontMb = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .conv_bf16 = @intFromBool(eng.conv_bf16), .cur_bank = stripe_bank, .x_stride = eng.PW_STRIDE, .n_tok = m, .tok_off = r0 };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_FRONT_MB, ls.s_gdn_front_mb, &pc_gf_mb, @sizeOf(PcGdnFrontMb), eng.CH / 128, (m + 7) / 8, 1);
                            const pc_gr_mb: PcGdnRecurMb = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .gate_sig = @intFromBool(eng.mc.gate == .sigmoid), .norm_mid = @intFromBool(eng.norm_mid_bf16), .eps = eng.mc.eps, .cur_bank = stripe_bank, .x_stride = eng.PW_STRIDE, .n_tok = m, .tok_off = r0 };
                            c.tf_vk_l0_dispatch(vk, gdnRecurPipe(), ls.s_gdn_recur_mb, &pc_gr_mb, @sizeOf(PcGdnRecurMb), eng.VH, 1, 1);
                            stripe_bank ^= @as(u32, @intCast((m / 2) & 1));
                        } else {
                            const pc_qp_mb: PcQsaPrepMb = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos0 = pos0 + r0, .n_tok = m, .qsa_pw = eng.QSA_PW, .eps = eng.mc.eps, .log2base = eng.log2_theta, .tok_off = r0 };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_PREP_MB, ls.s_qsa_prep_mb, &pc_qp_mb, @sizeOf(PcQsaPrepMb), eng.NQ + eng.NKV, m, 1);
                            eng.dispatchQsaAttnMb(ck, ls, pos0 + r0, m, r0);
                        }
                        if (c.tf_vk_l0_submit_async(vk) != 0) {
                return error.VkSubmitFailed;
            }
                        gpu_in_flight = true;
                        if (do_prof) t_a3_ns += nowNs() - ta3_1;
                    }
                    const ta3_end0: u64 = if (do_prof) nowNs() else 0;
                    if (gpu_in_flight) {
                        if (c.tf_vk_l0_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
                    }
                    if (ls.is_linear) {
                        eng.pos = @intCast(pos0 + (n_units - 1) * 2);
                        eng.cur_bank = bank0 ^ @as(u32, @intCast((n_units - 1) & 1));
                    }
                    if (do_prof) t_a3_ns += nowNs() - ta3_end0;
                } else {
                // A2 (Hexagon v81 HMX Q4->FP16): batched qkv/z (GDN) or q/k/v (QSA)
                if (ls.is_linear) {
                    if (c.tf_hmx_gemm_q4_bf16(ck.b_hmx_mixed.asU16().ptr, eng.D, ls.hmx_qkv, ck.b_hmx_gdn_in.asU16().ptr, eng.PW_STRIDE, 0, n_tok, eng.D, eng.CH) != 0) return error.HmxGemmFailed;
                    if (c.tf_hmx_gemm_q4_bf16(ck.b_hmx_mixed.asU16().ptr, eng.D, ls.hmx_z, ck.b_hmx_gdn_in.asU16().ptr, eng.PW_STRIDE, eng.CH, n_tok, eng.D, eng.VW) != 0) return error.HmxGemmFailed;
                } else {
                    if (c.tf_hmx_gemm_q4_bf16(ck.b_hmx_mixed.asU16().ptr, eng.D, ls.hmx_q, ck.b_hmx_qsa_in.asU16().ptr, eng.QSA_PW, 0, n_tok, eng.D, eng.NQ * 2 * eng.HD) != 0) return error.HmxGemmFailed;
                    if (c.tf_hmx_gemm_q4_bf16(ck.b_hmx_mixed.asU16().ptr, eng.D, ls.hmx_k, ck.b_hmx_qsa_in.asU16().ptr, eng.QSA_PW, eng.NQ * 2 * eng.HD, n_tok, eng.D, eng.NKV * eng.HD) != 0) return error.HmxGemmFailed;
                    if (c.tf_hmx_gemm_q4_bf16(ck.b_hmx_mixed.asU16().ptr, eng.D, ls.hmx_v, ck.b_hmx_qsa_in.asU16().ptr, eng.QSA_PW, eng.NQ * 2 * eng.HD + eng.NKV * eng.HD, n_tok, eng.D, eng.NKV * eng.HD) != 0) return error.HmxGemmFailed;
                }

                // A3 (GPU): sequential Conv1D + GDN recurrence or QSA prep + attn -> b_hmx_attn_out
                const tp2: u64 = if (do_prof) nowNs() else 0;
                t_a2_ns += tp2 - tp1;
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                if (ls.is_linear) eng.dispatchLoraInProjZ(ls, n_tok, 0, true);
                if (ls.is_linear and ck.gdn_mb_on and !eng.gdn_pending) {
                    const pc_b_mb: PcQ4SnMb = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_b_mb, &pc_b_mb, @sizeOf(PcQ4SnMb), (eng.VH + 3) / 4, (n_tok + 3) / 4, 1);
                    const pc_a_mb: PcQ4SnMb = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW + eng.VH, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ls.s_a_mb, &pc_a_mb, @sizeOf(PcQ4SnMb), (eng.VH + 3) / 4, (n_tok + 3) / 4, 1);
                    c.tf_vk_l0_barrier(vk);
                    const pc_gf_mb: PcGdnFrontMb = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .conv_bf16 = @intFromBool(eng.conv_bf16), .cur_bank = bank0, .x_stride = eng.PW_STRIDE, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_FRONT_MB, ls.s_gdn_front_mb, &pc_gf_mb, @sizeOf(PcGdnFrontMb), eng.CH / 128, (n_tok + 7) / 8, 1);
                    const pc_gr_mb: PcGdnRecurMb = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .gate_sig = @intFromBool(eng.mc.gate == .sigmoid), .norm_mid = @intFromBool(eng.norm_mid_bf16), .eps = eng.mc.eps, .cur_bank = bank0, .x_stride = eng.PW_STRIDE, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch(vk, gdnRecurPipe(), ls.s_gdn_recur_mb, &pc_gr_mb, @sizeOf(PcGdnRecurMb), eng.VH, 1, 1);
                    eng.pos = @intCast(pos0 + (n_units - 1) * 2);
                    eng.cur_bank = bank0 ^ @as(u32, @intCast((n_units - 1) & 1));
                } else if (!ls.is_linear and ck.qsa_mb_on) {
                    const pc_qp_mb: PcQsaPrepMb = .{
                        .nq = eng.NQ,
                        .nkv = eng.NKV,
                        .hd = eng.HD,
                        .rd = eng.RD,
                        .pos0 = pos0,
                        .n_tok = n_tok,
                        .qsa_pw = eng.QSA_PW,
                        .eps = eng.mc.eps,
                        .log2base = eng.log2_theta,
                    };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_PREP_MB, ls.s_qsa_prep_mb, &pc_qp_mb, @sizeOf(PcQsaPrepMb), eng.NQ + eng.NKV, n_tok, 1);
                    eng.dispatchQsaAttnMb(ck, ls, pos0, n_tok, 0);
                } else {
                    for (0..n_units) |u| {
                        eng.pos = @intCast(pos0 + u * 2);
                        eng.cur_bank = bank0 ^ @as(u32, @intCast(u & 1));
                        if (ls.is_linear) {
                            const gdn_in_b: usize = 2 * @as(usize, eng.PW_STRIDE) * 2;
                            const gdn_out_b: usize = 2 * @as(usize, eng.VW) * 2;
                            eng.copyBytes(ck.s_hmx_gdn_in, u * gdn_in_b, 0, gdn_in_b);
                            eng.copyBytes(ck.s_hmx_mixed_in, u * ck.sz_mixed, 0, ck.sz_mixed);
                            c.tf_vk_l0_barrier(vk);
                            const pc_b: PcQ8M2 = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE };
                            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_m2, ls.s_b, &pc_b, @sizeOf(PcQ8M2), eng.gemvGrid(eng.VH), 1, 1);
                            const pc_a: PcQ8M2 = .{ .n = eng.VH, .k = eng.D, .out_off = eng.CH + eng.VW + eng.VH, .act = 0, .streams = eng.S, .y_stride = eng.PW_STRIDE };
                            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_m2, ls.s_a, &pc_a, @sizeOf(PcQ8M2), eng.gemvGrid(eng.VH), 1, 1);
                            c.tf_vk_l0_barrier(vk);
                            const pc_gf: PcGdnFrontM2 = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .conv_bf16 = @intFromBool(eng.conv_bf16), .cur_bank = eng.cur_bank, .x_stride = eng.PW_STRIDE };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_FRONT_M2, ls.s_gdn_front, &pc_gf, @sizeOf(PcGdnFrontM2), eng.CH / 128, 1, 1);
                            const pc_gr: PcGdnRecurM2 = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .gate_sig = @intFromBool(eng.mc.gate == .sigmoid), .norm_mid = @intFromBool(eng.norm_mid_bf16), .eps = eng.mc.eps, .cur_bank = 1, .x_stride = eng.PW_STRIDE, .has_pending = 0 };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_RECUR_M2, ls.s_gdn_recur, &pc_gr, @sizeOf(PcGdnRecurM2), eng.VH, 1, 1);
                            c.tf_vk_l0_barrier(vk);
                            eng.copyBytes(ck.s_hmx_gdn_out, 0, u * gdn_out_b, gdn_out_b);
                        } else {
                            const qsa_in_b: usize = 2 * @as(usize, eng.QSA_PW) * 2;
                            const qsa_out_b: usize = 2 * @as(usize, eng.NQ * eng.HD) * 2;
                            eng.copyBytes(ck.s_hmx_qsa_in, u * qsa_in_b, 0, qsa_in_b);
                            c.tf_vk_l0_barrier(vk);
                            const pc_qp0: PcQsaPrep = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos = eng.pos, .eps = eng.mc.eps, .log2base = eng.log2_theta };
                            const pc_qp1: PcQsaPrep = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos = eng.pos + 1, .eps = eng.mc.eps, .log2base = eng.log2_theta };
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_PREP, ls.s_qsa_prep, &pc_qp0, @sizeOf(PcQsaPrep), eng.NQ + eng.NKV, 1, 1);
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_PREP, ls.s_qsa_prep_t1, &pc_qp1, @sizeOf(PcQsaPrep), eng.NQ + eng.NKV, 1, 1);
                            c.tf_vk_l0_barrier(vk);
                            const sc = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD)));
                            const pc_qa0: PcQsaAttn = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .ntok = eng.pos + 1, .scale = sc };
                            const pc_qa1: PcQsaAttn = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .ntok = eng.pos + 2, .scale = sc };
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_ATTN, ls.s_qsa_attn, &pc_qa0, @sizeOf(PcQsaAttn), eng.NQ, 1, 1);
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_ATTN, ls.s_qsa_attn_t1, &pc_qa1, @sizeOf(PcQsaAttn), eng.NQ, 1, 1);
                            c.tf_vk_l0_barrier(vk);
                            eng.copyBytes(ck.s_hmx_qsa_out, 0, u * qsa_out_b, qsa_out_b);
                        }
                        c.tf_vk_l0_barrier(vk);
                    }
                }
                if (c.tf_vk_l0_submit_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
                const tp3: u64 = if (do_prof) nowNs() else 0;
                t_a3_ns += tp3 - tp2;
                }
                const tp3: u64 = if (do_prof) nowNs() else 0;

                // A4 (Hexagon v81 HMX) + A5 (Adreno GPU): pipeline in 128-token stripes so CDSP A4(s+1)
                // runs concurrently with GPU A5(s) (100% bit-exact, zero extra VRAM).
                const out_k: u32 = if (ls.is_linear) eng.VW else eng.NQ * eng.HD;
                const want_a45_pipe: bool = blk: {
                    if (std.c.getenv("TF_VK_A45_PIPE")) |v| {
                        if (std.mem.span(v).len > 0 and std.mem.span(v)[0] == '0') break :blk false;
                    }
                    break :blk true;
                };
                const can_a45_pipe = want_a45_pipe and n_tok > 128 and !ls.has_ple and ck.hc_mb_on;
                if (can_a45_pipe) {
                    const r_wg: u32 = (eng.NE + 2) / 2;
                    var gpu_in_flight = false;
                    errdefer if (gpu_in_flight) {
                        _ = c.tf_vk_l0_wait(vk);
                    };
                    const TestFailA45 = struct {
                        var fired: bool = false;
                    };
                    const test_hmx_fail_a45: bool = blk_tf2: {
                        if (!TestFailA45.fired) {
                            if (std.c.getenv("TF_VK_TEST_HMX_FAIL")) |v| {
                                if (std.mem.span(v).len > 0 and std.mem.span(v)[0] == '2') break :blk_tf2 true;
                            }
                        }
                        break :blk_tf2 false;
                    };
                    var r0: u32 = 0;
                    while (r0 < n_tok) : (r0 += 128) {
                        const m: u32 = @min(@as(u32, 128), n_tok - r0);
                        if (test_hmx_fail_a45 and r0 == 128 and gpu_in_flight) {
                            TestFailA45.fired = true;
                            std.debug.print("VK_HMX_TEST_INJECT_FAIL stage=a45 L={d} r0={d} gpu_in_flight=1\n", .{ L, r0 });
                            return error.HmxGemmFailed;
                        }
                        const ta4_0: u64 = if (do_prof) nowNs() else 0;
                        const a_ptr = ck.b_hmx_attn_out.asU16().ptr + @as(usize, r0) * out_k;
                        const c_ptr = ck.b_hmx_branch.asU16().ptr + @as(usize, r0) * eng.D;
                        eng.applyHereticHmxAttnColCpu(ls, a_ptr, m, out_k);
                        if (c.tf_hmx_gemm_q4_bf16(a_ptr, out_k, ls.hmx_wout, c_ptr, eng.D, 0, m, out_k, eng.D) != 0) return error.HmxGemmFailed;
                        const ta5_0: u64 = if (do_prof) nowNs() else 0;
                        if (do_prof) t_a4_ns += ta5_0 - ta4_0;

                        if (gpu_in_flight) {
                            if (c.tf_vk_l0_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
                            gpu_in_flight = false;
                        }
                        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                        eng.dispatchLoraAttnOut(ls, m, r0, true);
                        eng.dispatchHereticAttnProj(ls, m, r0, true);
                        const pc_mn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2, .tok_off = r0 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ls.s_mlp_wbnorm_mb, &pc_mn, @sizeOf(PcWbNormM2), eng.S, m, 1);
                        const pc_md: PcQ4SnMb = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR, .n_tok = m, .tok_off = r0 };
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN64_MB, ls.s_mlp_down_mb, &pc_md, @sizeOf(PcQ4SnMb), eng.LR, (m + 3) / 4, 1);
                        const pc_mi: PcBf16Mb = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2, .n_tok = m, .tok_off = r0 };
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_MB, ls.s_mlp_inj_mb, &pc_mi, @sizeOf(PcBf16Mb), eng.S, (m + 3) / 4, 1);
                        c.tf_vk_l0_barrier(vk);
                        const pc_mu: PcUpMixMb = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR, .n_tok = m, .tok_off = r0 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, ls.s_mlp_up_mb, &pc_mu, @sizeOf(PcUpMixMb), (eng.D + 3) / 4, (m + 3) / 4, 1);
                        const pc_rl_mb: PcRouterLogitsMb = .{ .k = eng.D, .experts = eng.NE, .out_stride = RLOG_STRIDE_B / 4, .n_tok = m, .tok_off = r0 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTER_LOGITS_MB, ls.s_router_logits_mb, &pc_rl_mb, @sizeOf(PcRouterLogitsMb), r_wg, (m + 15) / 16, 1);
                        const pc_tk_mb: PcRouteTopkMb = .{ .experts = eng.NE, .topk = eng.TK, .log_stride = RLOG_STRIDE_B / 4, .pick_stride = PICKS_STRIDE_B / 4, .n_tok = m, .tok_off = r0, .norm_k = eng.TOPK_NORM_K, .keep = eng.keepOf(L) };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTE_TOPK_MB, ck.s_route_topk_mb, &pc_tk_mb, @sizeOf(PcRouteTopkMb), m, 1, 1);
                        if (c.tf_vk_l0_submit_async(vk) != 0) {
                return error.VkSubmitFailed;
            }
                        gpu_in_flight = true;
                        if (do_prof) t_a5_ns += nowNs() - ta5_0;
                    }
                    const ta5_end0: u64 = if (do_prof) nowNs() else 0;
                    if (gpu_in_flight) {
                        if (c.tf_vk_l0_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
                    }
                    if (do_prof) t_a5_ns += nowNs() - ta5_end0;
                } else {
                // A4 (Hexagon v81 HMX Q4->FP16): batched out_proj -> b_hmx_branch[n_tok, D]
                eng.applyHereticHmxAttnColCpu(ls, ck.b_hmx_attn_out.asU16().ptr, n_tok, out_k);
                if (c.tf_hmx_gemm_q4_bf16(ck.b_hmx_attn_out.asU16().ptr, out_k, ls.hmx_wout, ck.b_hmx_branch.asU16().ptr, eng.D, 0, n_tok, out_k, eng.D) != 0) return error.HmxGemmFailed;

                // A5 (GPU): Attn writeback + MLP HC mix + Router -> snapshot
                const tp4: u64 = if (do_prof) nowNs() else 0;
                t_a4_ns += tp4 - tp3;
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                eng.dispatchLoraAttnOut(ls, n_tok, 0, true);
                eng.dispatchHereticAttnProj(ls, n_tok, 0, true);
                if (!ls.has_ple and ck.hc_mb_on) {
                    const pc_mn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ls.s_mlp_wbnorm_mb, &pc_mn, @sizeOf(PcWbNormM2), eng.S, n_tok, 1);
                    const pc_md: PcQ4SnMb = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN64_MB, ls.s_mlp_down_mb, &pc_md, @sizeOf(PcQ4SnMb), eng.LR, (n_tok + 3) / 4, 1);
                    const pc_mi: PcBf16Mb = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_MB, ls.s_mlp_inj_mb, &pc_mi, @sizeOf(PcBf16Mb), eng.S, (n_tok + 3) / 4, 1);
                    c.tf_vk_l0_barrier(vk);
                    const pc_mu: PcUpMixMb = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, ls.s_mlp_up_mb, &pc_mu, @sizeOf(PcUpMixMb), (eng.D + 3) / 4, (n_tok + 3) / 4, 1);
                    const pc_rl_mb: PcRouterLogitsMb = .{ .k = eng.D, .experts = eng.NE, .out_stride = RLOG_STRIDE_B / 4, .n_tok = n_tok };
                    const r_wg: u32 = (eng.NE + 2) / 2;
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTER_LOGITS_MB, ls.s_router_logits_mb, &pc_rl_mb, @sizeOf(PcRouterLogitsMb), r_wg, (n_tok + 15) / 16, 1);
                    const pc_tk_mb: PcRouteTopkMb = .{ .experts = eng.NE, .topk = eng.TK, .log_stride = RLOG_STRIDE_B / 4, .pick_stride = PICKS_STRIDE_B / 4, .n_tok = n_tok, .norm_k = eng.TOPK_NORM_K, .keep = eng.keepOf(L) };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTE_TOPK_MB, ck.s_route_topk_mb, &pc_tk_mb, @sizeOf(PcRouteTopkMb), n_tok, 1, 1);
                } else {
                    for (0..n_units) |u| {
                        const sb = u * ck.snap_stride;
                        eng.copyBytes(ck.s_rest_h, sb, 0, ck.h_bytes);
                        eng.copyBytes(ck.s_hmx_inj_in, u * ck.sz_inj, 0, ck.sz_inj);
                        eng.copyBytes(ck.s_hmx_branch_in, u * ck.sz_mixed, 0, ck.sz_mixed);
                        c.tf_vk_l0_barrier(vk);
                        const pc_mn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ls.s_mlp_wbnorm, &pc_mn, @sizeOf(PcWbNormM2), eng.S, 2, 1);
                        const pc_md: PcQ8M2 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR };
                        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn_m2, ls.s_mlp_down, &pc_md, @sizeOf(PcQ8M2), eng.snM2Grid(eng.LR), 1, 1);
                        const pc_mi: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ls.s_mlp_inj, &pc_mi, @sizeOf(PcBf16M2), eng.S, 1, 1);
                        c.tf_vk_l0_barrier(vk);
                        const pc_mu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_M2, ls.s_mlp_up, &pc_mu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
                        const pc_rl_m2: PcRouterLogitsM2 = .{ .k = eng.D, .experts = eng.NE, .out_stride = RLOG_STRIDE_B / 4 };
                        const r_wg: u32 = (eng.NE + 2) / 2;
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTER_LOGITS_M2, ls.s_router_logits, &pc_rl_m2, @sizeOf(PcRouterLogitsM2), r_wg, 1, 1);
                        c.tf_vk_l0_barrier(vk);
                        const pc_tk: PcRouteTopk = .{ .experts = eng.NE, .topk = eng.TK, .norm_k = eng.TOPK_NORM_K, .keep = eng.keepOf(L) };
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_route_topk, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_route_topk_t1, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
                        c.tf_vk_l0_barrier(vk);
                        eng.copyBytes(ck.s_snap_h, 0, sb, ck.h_bytes);
                        eng.copyBytes(ck.s_snap_mixed, 0, sb + ck.off_mixed, ck.sz_mixed);
                        eng.copyBytes(ck.s_snap_picks, 0, sb + ck.off_picks, ck.sz_picks);
                        eng.copyBytes(ck.s_snap_wts, 0, sb + ck.off_wts, ck.sz_picks);
                        eng.copyBytes(ck.s_snap_inj, 0, sb + ck.off_inj, ck.sz_inj);
                        c.tf_vk_l0_barrier(vk);
                    }
                }
                if (c.tf_vk_l0_submit_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
                if (do_prof) t_a5_ns += nowNs() - tp4;
                }
            } else if (ck.gpu_batch_on and ut == 2 and n_units >= 8) {
                // Job 1 GPU chunk-wide Phase A batching (+ optional decode-once coop s8 dense body at n_tok >= coop_min_tok).
                // Unified across BOTH Q4 and P953 dense bodies, including Stage 9 LoRA and Heretic hooks.
                const n_tok: u32 = @intCast(n_units * 2);
                const n_tok_pad: u32 = ((n_tok + 63) / 64) * 64;
                const use_coop = ck.coop_body_on and n_tok >= ck.coop_min_tok;
                const out_k: u32 = if (ls.is_linear) eng.VW else eng.NQ * eng.HD;
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;

                // A1: Attn HC mix -> b_hmx_mixed[n_tok, D]
                const use_hc_a1 = !ls.has_ple and ck.hc_mb_on and !ck.batch_fb.hc_a1;
                if (use_hc_a1) {
                    eng.dispatchHcWbNormM2(ls.ts_attn_down, ls.s_attn_norm_mb, 0, n_tok);
                    const pc_ad: PcQ4SnMb = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR, .n_tok = n_tok };
                    if (ls.ts_attn_down) {
                        c.tf_vk_l0_dispatch_nb(vk, ck.p953_sn64_mb_pipe, ls.s_attn_down_mb, &pc_ad, @sizeOf(PcQ4SnMb), (eng.LR + 3) / 4, (n_tok + 3) / 4, 1);
                    } else {
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN64_MB, ls.s_attn_down_mb, &pc_ad, @sizeOf(PcQ4SnMb), eng.LR, (n_tok + 3) / 4, 1);
                    }
                    const pc_ai: PcBf16Mb = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_MB, ls.s_attn_inj_mb, &pc_ai, @sizeOf(PcBf16Mb), eng.S, (n_tok + 3) / 4, 1);
                    c.tf_vk_l0_barrier(vk);
                    eng.dispatchHcUpMb(ls.ts_attn_up, ck.s_body_rot_hc_low_mb, ls.s_attn_up_mb, n_tok);
                } else {
                    for (0..n_units) |u| {
                        eng.copyBytes(ck.s_h_in, u * ck.h_bytes, 0, ck.h_bytes);
                        if (ls.has_ple) eng.copyBytes(ck.s_ple_in, u * ck.ple_bytes, 0, ck.ple_bytes);
                        c.tf_vk_l0_barrier(vk);
                        eng.cur_bank = bank0 ^ @as(u32, @intCast(u & 1));
                        if (ls.has_ple) {
                            if (ls.ts_ple_key or ls.ts_ple_val) eng.bodyRot(eng.s_body_rot_ple, @intCast(eng.mc.ple_dim), 2048, 2);
                            eng.dispatchDenseM2Nb(ls.ts_ple_key, false, ls.s_ple_key, eng.W, @intCast(eng.mc.ple_dim), 0, 0, eng.W + eng.D);
                            eng.dispatchDenseM2Nb(ls.ts_ple_val, false, ls.s_ple_val, eng.D, @intCast(eng.mc.ple_dim), eng.W, 0, eng.W + eng.D);
                            c.tf_vk_l0_barrier(vk);
                            const pc_pg: PcPleGate = .{ .hidden = eng.D, .streams = eng.S, .eps = eng.mc.eps };
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_PLE_GATE, ls.s_ple_gate, &pc_pg, @sizeOf(PcPleGate), eng.S, 1, 1);
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_PLE_GATE, ls.s_ple_gate_t1, &pc_pg, @sizeOf(PcPleGate), eng.S, 1, 1);
                            c.tf_vk_l0_barrier(vk);
                            const pc_pc: PcPleConvM2 = .{ .wide = eng.W, .taps = @intCast(eng.mc.ple_conv), .dil = @intCast(eng.mc.ngram), .cur_bank = eng.cur_bank };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_PLE_CONV_M2, ls.s_ple_conv, &pc_pc, @sizeOf(PcPleConvM2), (eng.W + 255) / 256, 1, 1);
                        }
                        eng.dispatchHcWbNormM2(ls.ts_attn_down, ls.s_attn_norm, 0, 2);
                        eng.dispatchDenseM2Nb(ls.ts_attn_down, true, ls.s_attn_down, eng.LR, eng.W, 0, 1, eng.LR);
                        const pc_ai: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ls.s_attn_inj, &pc_ai, @sizeOf(PcBf16M2), eng.S, 1, 1);
                        c.tf_vk_l0_barrier(vk);
                        eng.dispatchHcUpM2(ls.ts_attn_up, ls.s_attn_up, ls.s_attn_up_v2, ls.s_attn_up_t1);
                        eng.copyBytes(ck.s_snap_h, 0, u * ck.snap_stride, ck.h_bytes);
                        eng.copyBytes(ck.s_hmx_inj_out, 0, u * ck.sz_inj, ck.sz_inj);
                        eng.copyBytes(ck.s_hmx_mixed_out, 0, u * ck.sz_mixed, ck.sz_mixed);
                        c.tf_vk_l0_barrier(vk);
                        if ((u + 1) % ck_submit_units == 0 and u + 1 < n_units) {
                            if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                            if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                        }
                    }
                }
                var tp_stage: u64 = tp0;
                if (do_prof) {
                    if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                    const now1 = nowNs();
                    t_a1_ns += now1 - tp_stage;
                    tp_stage = now1;
                    if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                }

                // A2: Front dense projection (GDN wproj [PW, D] -> b_hmx_gdn_in, QSA wqkv [QSA_PW, D] -> b_hmx_qsa_in)
                const n_proj: u32 = if (ls.is_linear) (eng.CH + eng.VW + 2 * eng.VH) else eng.QSA_PW;
                const y_stride_proj: u32 = if (ls.is_linear) eng.PW_STRIDE else eng.QSA_PW;
                const proj_is_ts = if (ls.is_linear) ls.ts_gdn_proj else ls.ts_qsa_qkv;
                if (use_coop and ls.s_coop_dec_proj >= 0) {
                    const pc_q: PcQ4QuantI8 = .{ .k = eng.D, .n_tok = n_tok, .n_tok_pad = n_tok_pad };
                    const pc_d: PcQ4DecS8 = .{ .n = n_proj, .k = eng.D };
                    if (proj_is_ts) {
                        eng.bodyRot(ck.s_body_rot_mixed_mb, eng.D, 2048, n_tok);
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_P953_QUANT_F32_I8, ck.s_coop_quant_rot, &pc_q, @sizeOf(PcQ4QuantI8), eng.D / 64, n_tok_pad, 1);
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_P953_DECODE_S8, ls.s_coop_dec_proj, &pc_d, @sizeOf(PcQ4DecS8), (n_proj + 127) / 128, eng.D / 32, 1);
                    } else {
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_QUANT_BF16_I8, ck.s_coop_quant_mixed, &pc_q, @sizeOf(PcQ4QuantI8), eng.D / 64, n_tok_pad, 1);
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_DECODE_S8, ls.s_coop_dec_proj, &pc_d, @sizeOf(PcQ4DecS8), (n_proj + 127) / 128, eng.D / 32, 1);
                    }
                    c.tf_vk_l0_barrier(vk);
                    const pc_g: PcQ4CoopS8Gemm = .{
                        .n = n_proj,
                        .k = eng.D,
                        .out_off = 0,
                        .y_stride = y_stride_proj,
                        .n_tok = n_tok,
                        .pass_tok_off = 0,
                        .pass_n_tok = n_tok,
                    };
                    const gemm_set = if (ls.is_linear) ck.s_coop_gemm_gdn else ck.s_coop_gemm_qsa;
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_Q4_COOP_S8_GEMM, gemm_set, &pc_g, @sizeOf(PcQ4CoopS8Gemm), (n_tok + 63) / 64, (n_proj + 31) / 32, 1);
                } else if (ck.batch_fb.a2) {
                    const proj_u_b: usize = 2 * @as(usize, y_stride_proj) * 2;
                    for (0..n_units) |u| {
                        eng.copyBytes(ck.s_hmx_mixed_in, u * ck.sz_mixed, 0, ck.sz_mixed);
                        c.tf_vk_l0_barrier(vk);
                        if (ls.is_linear) {
                            if (ls.s_gdn_proj >= 0) {
                                if (ls.ts_gdn_proj) eng.bodyRot(eng.s_body_rot_mixed, eng.D, 2048, 2);
                                eng.dispatchDenseM2(ls.ts_gdn_proj, false, ls.s_gdn_proj, n_proj, eng.D, 0, 0, eng.PW_STRIDE);
                            } else {
                                if (ls.ts_qkv or ls.ts_z or ls.ts_b or ls.ts_a) eng.bodyRot(eng.s_body_rot_mixed, eng.D, 2048, 2);
                                eng.dispatchDenseM2Nb(ls.ts_qkv, false, ls.s_qkv, eng.CH, eng.D, 0, 0, eng.PW_STRIDE);
                                eng.dispatchDenseM2Nb(ls.ts_z, false, ls.s_z, eng.VW, eng.D, eng.CH, 0, eng.PW_STRIDE);
                                eng.dispatchDenseM2Nb(ls.ts_b, false, ls.s_b, eng.VH, eng.D, eng.CH + eng.VW, 0, eng.PW_STRIDE);
                                eng.dispatchDenseM2Nb(ls.ts_a, false, ls.s_a, eng.VH, eng.D, eng.CH + eng.VW + eng.VH, 0, eng.PW_STRIDE);
                                c.tf_vk_l0_barrier(vk);
                            }
                            eng.copyBytes(ck.s_fb_gdn_in_out, 0, u * proj_u_b, proj_u_b);
                        } else {
                            if (ls.s_qsa_qkv >= 0) {
                                if (ls.ts_qsa_qkv) eng.bodyRot(eng.s_body_rot_mixed, eng.D, 2048, 2);
                                eng.dispatchDenseM2(ls.ts_qsa_qkv, false, ls.s_qsa_qkv, eng.QSA_PW, eng.D, 0, 0, eng.QSA_PW);
                            } else {
                                if (ls.ts_q or ls.ts_k or ls.ts_v) eng.bodyRot(eng.s_body_rot_mixed, eng.D, 2048, 2);
                                eng.dispatchDenseM2Nb(ls.ts_q, false, ls.s_q, eng.NQ * 2 * eng.HD, eng.D, 0, 0, eng.QSA_PW);
                                eng.dispatchDenseM2Nb(ls.ts_k, true, ls.s_k, eng.NKV * eng.HD, eng.D, eng.NQ * 2 * eng.HD, 0, eng.QSA_PW);
                                eng.dispatchDenseM2Nb(ls.ts_v, true, ls.s_v, eng.NKV * eng.HD, eng.D, eng.NQ * 2 * eng.HD + eng.NKV * eng.HD, 0, eng.QSA_PW);
                                c.tf_vk_l0_barrier(vk);
                            }
                            eng.copyBytes(ck.s_fb_qsa_in_out, 0, u * proj_u_b, proj_u_b);
                        }
                        c.tf_vk_l0_barrier(vk);
                        if ((u + 1) % ck_submit_units == 0 and u + 1 < n_units) {
                            if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                            if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                        }
                    }
                } else if (ls.s_proj_mb >= 0) {
                    if (proj_is_ts) eng.bodyRot(ck.s_body_rot_mixed_mb, eng.D, 2048, n_tok);
                    eng.dispatchDenseMb(proj_is_ts, ls.s_proj_mb, n_proj, eng.D, 0, 0, y_stride_proj, n_tok);
                } else if (ls.is_linear) {
                    if (ls.ts_qkv or ls.ts_z or ls.ts_b or ls.ts_a) eng.bodyRot(ck.s_body_rot_mixed_mb, eng.D, 2048, n_tok);
                    eng.dispatchDenseMbNb(ls.ts_qkv, ls.s_qkv_mb, eng.CH, eng.D, 0, 0, eng.PW_STRIDE, n_tok);
                    eng.dispatchDenseMbNb(ls.ts_z, ls.s_z_mb, eng.VW, eng.D, eng.CH, 0, eng.PW_STRIDE, n_tok);
                    eng.dispatchDenseMbNb(ls.ts_b, ls.s_b_mb, eng.VH, eng.D, eng.CH + eng.VW, 0, eng.PW_STRIDE, n_tok);
                    eng.dispatchDenseMbNb(ls.ts_a, ls.s_a_mb, eng.VH, eng.D, eng.CH + eng.VW + eng.VH, 0, eng.PW_STRIDE, n_tok);
                    c.tf_vk_l0_barrier(vk);
                } else {
                    if (ls.ts_q or ls.ts_k or ls.ts_v) eng.bodyRot(ck.s_body_rot_mixed_mb, eng.D, 2048, n_tok);
                    eng.dispatchDenseMbNb(ls.ts_q, ls.s_q_mb, eng.NQ * 2 * eng.HD, eng.D, 0, 0, eng.QSA_PW, n_tok);
                    if (ls.ts_k) {
                        const pc_k: PcQ4SnMb = .{ .n = eng.NKV * eng.HD, .k = eng.D, .out_off = eng.NQ * 2 * eng.HD, .act = 0, .streams = eng.S, .y_stride = eng.QSA_PW, .n_tok = n_tok };
                        c.tf_vk_l0_dispatch_nb(vk, ck.p953_sn64_mb_pipe, ls.s_k_mb, &pc_k, @sizeOf(PcQ4SnMb), (eng.NKV * eng.HD + 3) / 4, (n_tok + 3) / 4, 1);
                    } else {
                        eng.dispatchDenseMbNb(false, ls.s_k_mb, eng.NKV * eng.HD, eng.D, eng.NQ * 2 * eng.HD, 0, eng.QSA_PW, n_tok);
                    }
                    if (ls.ts_v) {
                        const pc_v: PcQ4SnMb = .{ .n = eng.NKV * eng.HD, .k = eng.D, .out_off = eng.NQ * 2 * eng.HD + eng.NKV * eng.HD, .act = 0, .streams = eng.S, .y_stride = eng.QSA_PW, .n_tok = n_tok };
                        c.tf_vk_l0_dispatch_nb(vk, ck.p953_sn64_mb_pipe, ls.s_v_mb, &pc_v, @sizeOf(PcQ4SnMb), (eng.NKV * eng.HD + 3) / 4, (n_tok + 3) / 4, 1);
                    } else {
                        eng.dispatchDenseMbNb(false, ls.s_v_mb, eng.NKV * eng.HD, eng.D, eng.NQ * 2 * eng.HD + eng.NKV * eng.HD, 0, eng.QSA_PW, n_tok);
                    }
                    c.tf_vk_l0_barrier(vk);
                }
                if (ls.is_linear) eng.dispatchLoraInProjZ(ls, n_tok, 0, true);
                if (do_prof) {
                    if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                    const now2 = nowNs();
                    t_a2_ns += now2 - tp_stage;
                    tp_stage = now2;
                    if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                }

                // A3: Batched GDN conv + recurrence OR QSA prep + chunk-wide 4-GQA-head x 4-tok attention -> b_hmx_attn_out
                if (ls.is_linear and ck.gdn_mb_on and !eng.gdn_pending and !ck.batch_fb.gdn_front and !ck.batch_fb.gdn_recur) {
                    const pc_gf_mb: PcGdnFrontMb = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .conv_bf16 = @intFromBool(eng.conv_bf16), .cur_bank = bank0, .x_stride = eng.PW_STRIDE, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_FRONT_MB, ls.s_gdn_front_mb, &pc_gf_mb, @sizeOf(PcGdnFrontMb), eng.CH / 128, (n_tok + 7) / 8, 1);
                    try eng.dispatchGdnRecurGpuBatch(ck, ls, pos0, bank0, n_tok);
                } else if (ls.is_linear and ck.gdn_mb_on and !eng.gdn_pending and ck.batch_fb.gdn_front and !ck.batch_fb.gdn_recur) {
                    const gdn_in_b: usize = 2 * @as(usize, eng.PW_STRIDE) * 2;
                    const gdn_fr_b: usize = 2 * @as(usize, eng.CH) * 4;
                    for (0..n_units) |u| {
                        eng.cur_bank = bank0 ^ @as(u32, @intCast(u & 1));
                        eng.copyBytes(ck.s_hmx_gdn_in, u * gdn_in_b, 0, gdn_in_b);
                        c.tf_vk_l0_barrier(vk);
                        const pc_gf: PcGdnFrontM2 = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .conv_bf16 = @intFromBool(eng.conv_bf16), .cur_bank = eng.cur_bank, .x_stride = eng.PW_STRIDE };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_FRONT_M2, ls.s_gdn_front, &pc_gf, @sizeOf(PcGdnFrontM2), eng.CH / 128, 1, 1);
                        eng.copyBytes(ck.s_fb_gdn_front_out, 0, u * gdn_fr_b, gdn_fr_b);
                        c.tf_vk_l0_barrier(vk);
                        if ((u + 1) % ck_submit_units == 0 and u + 1 < n_units) {
                            if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                            if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                        }
                    }
                    try eng.dispatchGdnRecurGpuBatch(ck, ls, pos0, bank0, n_tok);
                } else if (ls.is_linear and ck.gdn_mb_on and !eng.gdn_pending and !ck.batch_fb.gdn_front and ck.batch_fb.gdn_recur) {
                    const pc_gf_mb: PcGdnFrontMb = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .conv_bf16 = @intFromBool(eng.conv_bf16), .cur_bank = bank0, .x_stride = eng.PW_STRIDE, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_FRONT_MB, ls.s_gdn_front_mb, &pc_gf_mb, @sizeOf(PcGdnFrontMb), eng.CH / 128, (n_tok + 7) / 8, 1);
                    const gdn_in_b: usize = 2 * @as(usize, eng.PW_STRIDE) * 2;
                    const gdn_fr_b: usize = 2 * @as(usize, eng.CH) * 4;
                    const gdn_out_b: usize = 2 * @as(usize, eng.VW) * 2;
                    for (0..n_units) |u| {
                        eng.pos = @intCast(pos0 + u * 2);
                        eng.cur_bank = bank0 ^ @as(u32, @intCast(u & 1));
                        eng.copyBytes(ck.s_hmx_gdn_in, u * gdn_in_b, 0, gdn_in_b);
                        eng.copyBytes(ck.s_fb_gdn_front_in, u * gdn_fr_b, 0, gdn_fr_b);
                        c.tf_vk_l0_barrier(vk);
                        const pc_gr: PcGdnRecurM2 = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .gate_sig = @intFromBool(eng.mc.gate == .sigmoid), .norm_mid = @intFromBool(eng.norm_mid_bf16), .eps = eng.mc.eps, .cur_bank = 1, .x_stride = eng.PW_STRIDE, .has_pending = 0 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_RECUR_M2, ls.s_gdn_recur, &pc_gr, @sizeOf(PcGdnRecurM2), eng.VH, 1, 1);
                        eng.copyBytes(ck.s_hmx_gdn_out, 0, u * gdn_out_b, gdn_out_b);
                        c.tf_vk_l0_barrier(vk);
                        if ((u + 1) % ck_submit_units == 0 and u + 1 < n_units) {
                            if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                            if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                        }
                    }
                } else if (!ls.is_linear and ck.qsa_mb_on and !ck.batch_fb.qsa_m2 and !ck.batch_fb.qsa_1tok) {
                    const pc_qp_mb: PcQsaPrepMb = .{
                        .nq = eng.NQ,
                        .nkv = eng.NKV,
                        .hd = eng.HD,
                        .rd = eng.RD,
                        .pos0 = pos0,
                        .n_tok = n_tok,
                        .qsa_pw = eng.QSA_PW,
                        .eps = eng.mc.eps,
                        .log2base = eng.log2_theta,
                    };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_PREP_MB, ls.s_qsa_prep_mb, &pc_qp_mb, @sizeOf(PcQsaPrepMb), eng.NQ + eng.NKV, n_tok, 1);
                    eng.dispatchQsaAttnMb(ck, ls, pos0, n_tok, 0);
                } else {
                    for (0..n_units) |u| {
                        eng.pos = @intCast(pos0 + u * 2);
                        eng.cur_bank = bank0 ^ @as(u32, @intCast(u & 1));
                        if (ls.is_linear) {
                            const gdn_in_b: usize = 2 * @as(usize, eng.PW_STRIDE) * 2;
                            const gdn_out_b: usize = 2 * @as(usize, eng.VW) * 2;
                            eng.copyBytes(ck.s_hmx_gdn_in, u * gdn_in_b, 0, gdn_in_b);
                            c.tf_vk_l0_barrier(vk);
                            const pc_gf: PcGdnFrontM2 = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .conv_bf16 = @intFromBool(eng.conv_bf16), .cur_bank = eng.cur_bank, .x_stride = eng.PW_STRIDE };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_FRONT_M2, ls.s_gdn_front, &pc_gf, @sizeOf(PcGdnFrontM2), eng.CH / 128, 1, 1);
                            const pc_gr: PcGdnRecurM2 = .{ .keys = @intCast(eng.mc.key_heads), .values = eng.VH, .gate_sig = @intFromBool(eng.mc.gate == .sigmoid), .norm_mid = @intFromBool(eng.norm_mid_bf16), .eps = eng.mc.eps, .cur_bank = 1, .x_stride = eng.PW_STRIDE, .has_pending = 0 };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_GDN_RECUR_M2, ls.s_gdn_recur, &pc_gr, @sizeOf(PcGdnRecurM2), eng.VH, 1, 1);
                            c.tf_vk_l0_barrier(vk);
                            eng.copyBytes(ck.s_hmx_gdn_out, 0, u * gdn_out_b, gdn_out_b);
                        } else {
                            const qsa_in_b: usize = 2 * @as(usize, eng.QSA_PW) * 2;
                            const qsa_out_b: usize = 2 * @as(usize, eng.NQ * eng.HD) * 2;
                            eng.copyBytes(ck.s_hmx_qsa_in, u * qsa_in_b, 0, qsa_in_b);
                            c.tf_vk_l0_barrier(vk);
                            const sc = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD)));
                            if (ck.batch_fb.qsa_m2 and !ck.batch_fb.qsa_1tok and ls.s_qsa_prep_m2 >= 0 and ls.s_qsa_attn_m2 >= 0) {
                                const pc_qp: PcQsaPrepMb = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos0 = eng.pos, .n_tok = 2, .qsa_pw = eng.QSA_PW, .eps = eng.mc.eps, .log2base = eng.log2_theta, .tok_off = 0 };
                                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_PREP_MB, ls.s_qsa_prep_m2, &pc_qp, @sizeOf(PcQsaPrepMb), eng.NQ + eng.NKV, 2, 1);
                                const pc_qa: PcQsaAttnMb = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .pos0 = eng.pos, .n_tok = 2, .qsa_pw = eng.QSA_PW, .scale = sc, .tok_off = 0 };
                                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_ATTN_MB, ls.s_qsa_attn_m2, &pc_qa, @sizeOf(PcQsaAttnMb), eng.NQ, 1, 1);
                            } else {
                                const pc_qp0: PcQsaPrep = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos = eng.pos, .eps = eng.mc.eps, .log2base = eng.log2_theta };
                                const pc_qp1: PcQsaPrep = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos = eng.pos + 1, .eps = eng.mc.eps, .log2base = eng.log2_theta };
                                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_PREP, ls.s_qsa_prep, &pc_qp0, @sizeOf(PcQsaPrep), eng.NQ + eng.NKV, 1, 1);
                                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_PREP, ls.s_qsa_prep_t1, &pc_qp1, @sizeOf(PcQsaPrep), eng.NQ + eng.NKV, 1, 1);
                                c.tf_vk_l0_barrier(vk);
                                const pc_qa0: PcQsaAttn = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .ntok = eng.pos + 1, .scale = sc };
                                const pc_qa1: PcQsaAttn = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .ntok = eng.pos + 2, .scale = sc };
                                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_ATTN, ls.s_qsa_attn, &pc_qa0, @sizeOf(PcQsaAttn), eng.NQ, 1, 1);
                                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_QSA_ATTN, ls.s_qsa_attn_t1, &pc_qa1, @sizeOf(PcQsaAttn), eng.NQ, 1, 1);
                                c.tf_vk_l0_barrier(vk);
                            }
                            eng.copyBytes(ck.s_hmx_qsa_out, 0, u * qsa_out_b, qsa_out_b);
                        }
                        c.tf_vk_l0_barrier(vk);
                        if ((u + 1) % ck_submit_units == 0 and u + 1 < n_units) {
                            if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                            if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                        }
                    }
                }
                const need_heretic_col = if (eng.heretic_state) |hs| hs.pack.hdr.hasAttnColScale() else false;
                if (do_prof or need_heretic_col) {
                    if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                    if (do_prof) {
                        const now3 = nowNs();
                        const dt_a3 = now3 - tp_stage;
                        t_a3_ns += dt_a3;
                        if (ls.is_linear) t_a3_gdn_ns += dt_a3 else t_a3_qsa_ns += dt_a3;
                        tp_stage = now3;
                    }
                    if (need_heretic_col) {
                        eng.applyHereticHmxAttnColCpu(ls, ck.b_hmx_attn_out.asU16().ptr, n_tok, out_k);
                    }
                    if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                }

                // A4: Output projection (wout/wo [D, out_k] -> b_hmx_branch[n_tok, D]).
                // For coop s8 on 2048x4096 (out_k >= 4096), decode ONCE and split 512 -> two 256-token GEMM passes.
                if (use_coop and ls.s_coop_dec_wout >= 0) {
                    const pc_q: PcQ4QuantI8 = .{ .k = out_k, .n_tok = n_tok, .n_tok_pad = n_tok_pad };
                    const pc_d: PcQ4DecS8 = .{ .n = eng.D, .k = out_k };
                    if (ls.ts_wout) {
                        eng.bodyRot(ck.s_body_rot_attn_out_mb, out_k, 2048, n_tok);
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_P953_QUANT_F32_I8, ck.s_coop_quant_rot, &pc_q, @sizeOf(PcQ4QuantI8), out_k / 64, n_tok_pad, 1);
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_P953_DECODE_S8, ls.s_coop_dec_wout, &pc_d, @sizeOf(PcQ4DecS8), (eng.D + 127) / 128, out_k / 32, 1);
                    } else {
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_QUANT_BF16_I8, ck.s_coop_quant_attn, &pc_q, @sizeOf(PcQ4QuantI8), out_k / 64, n_tok_pad, 1);
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_DECODE_S8, ls.s_coop_dec_wout, &pc_d, @sizeOf(PcQ4DecS8), (eng.D + 127) / 128, out_k / 32, 1);
                    }
                    c.tf_vk_l0_barrier(vk);
                    const pass_step: u32 = if (out_k >= 4096 and ck.coop_split_2048x4096) 256 else n_tok;
                    var pass_off: u32 = 0;
                    while (pass_off < n_tok) : (pass_off += pass_step) {
                        const pass_m: u32 = @min(pass_step, n_tok - pass_off);
                        const pc_g: PcQ4CoopS8Gemm = .{
                            .n = eng.D,
                            .k = out_k,
                            .out_off = 0,
                            .y_stride = eng.D,
                            .n_tok = n_tok,
                            .pass_tok_off = pass_off,
                            .pass_n_tok = pass_m,
                        };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_Q4_COOP_S8_GEMM, ck.s_coop_gemm_wout, &pc_g, @sizeOf(PcQ4CoopS8Gemm), (pass_m + 63) / 64, (eng.D + 31) / 32, 1);
                    }
                } else if (ck.batch_fb.a4) {
                    const attn_u_b: usize = 2 * @as(usize, out_k) * 2;
                    for (0..n_units) |u| {
                        eng.copyBytes(if (ls.is_linear) ck.s_fb_gdn_out_in else ck.s_fb_qsa_out_in, u * attn_u_b, 0, attn_u_b);
                        c.tf_vk_l0_barrier(vk);
                        if (ls.ts_wout) eng.bodyRot(if (ls.is_linear) eng.s_body_rot_gdn_out else eng.s_body_rot_qsa_out, out_k, 2048, 2);
                        eng.dispatchDenseM2(ls.ts_wout, false, ls.s_wout, eng.D, out_k, 0, 0, eng.D);
                        eng.copyBytes(ck.s_fb_branch_out, 0, u * ck.sz_mixed, ck.sz_mixed);
                        c.tf_vk_l0_barrier(vk);
                        if ((u + 1) % ck_submit_units == 0 and u + 1 < n_units) {
                            if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                            if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                        }
                    }
                } else {
                    if (ls.ts_wout) eng.bodyRot(ck.s_body_rot_attn_out_mb, out_k, 2048, n_tok);
                    eng.dispatchDenseMb(ls.ts_wout, ls.s_wout_mb, eng.D, out_k, 0, 0, eng.D, n_tok);
                }
                eng.dispatchLoraAttnOut(ls, n_tok, 0, true);
                if (do_prof) {
                    if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                    const now4 = nowNs();
                    t_a4_ns += now4 - tp_stage;
                    tp_stage = now4;
                    if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                }

                // A5: Attn writeback + MLP HC mix + Router
                eng.dispatchHereticAttnProj(ls, n_tok, 0, true);
                const use_hc_a5 = !ls.has_ple and ck.hc_mb_on and !ck.batch_fb.hc_a5;
                if (use_hc_a5) {
                    eng.dispatchHcWbNormM2(ls.ts_mlp_down, ls.s_mlp_wbnorm_mb, 1, n_tok);
                    const pc_md: PcQ4SnMb = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR, .n_tok = n_tok };
                    if (ls.ts_mlp_down) {
                        c.tf_vk_l0_dispatch_nb(vk, ck.p953_sn64_mb_pipe, ls.s_mlp_down_mb, &pc_md, @sizeOf(PcQ4SnMb), (eng.LR + 3) / 4, (n_tok + 3) / 4, 1);
                    } else {
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN64_MB, ls.s_mlp_down_mb, &pc_md, @sizeOf(PcQ4SnMb), eng.LR, (n_tok + 3) / 4, 1);
                    }
                    const pc_mi: PcBf16Mb = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2, .n_tok = n_tok };
                    c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_MB, ls.s_mlp_inj_mb, &pc_mi, @sizeOf(PcBf16Mb), eng.S, (n_tok + 3) / 4, 1);
                    c.tf_vk_l0_barrier(vk);
                    eng.dispatchHcUpMb(ls.ts_mlp_up, ck.s_body_rot_hc_low_mb, ls.s_mlp_up_mb, n_tok);
                    const pc_rl_mb: PcRouterLogitsMb = .{ .k = eng.D, .experts = eng.NE, .out_stride = RLOG_STRIDE_B / 4, .n_tok = n_tok };
                    const r_wg: u32 = (eng.NE + 2) / 2;
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTER_LOGITS_MB, ls.s_router_logits_mb, &pc_rl_mb, @sizeOf(PcRouterLogitsMb), r_wg, (n_tok + 15) / 16, 1);
                    const pc_tk_mb: PcRouteTopkMb = .{ .experts = eng.NE, .topk = eng.TK, .log_stride = RLOG_STRIDE_B / 4, .pick_stride = PICKS_STRIDE_B / 4, .n_tok = n_tok, .norm_k = eng.TOPK_NORM_K, .keep = eng.keepOf(L) };
                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTE_TOPK_MB, ck.s_route_topk_mb, &pc_tk_mb, @sizeOf(PcRouteTopkMb), n_tok, 1, 1);
                } else {
                    for (0..n_units) |u| {
                        const sb = u * ck.snap_stride;
                        if (use_hc_a1) {
                            eng.copyBytes(ck.s_h_in, u * ck.h_bytes, 0, ck.h_bytes);
                        } else {
                            eng.copyBytes(ck.s_rest_h, sb, 0, ck.h_bytes);
                        }
                        eng.copyBytes(ck.s_hmx_inj_in, u * ck.sz_inj, 0, ck.sz_inj);
                        eng.copyBytes(ck.s_hmx_branch_in, u * ck.sz_mixed, 0, ck.sz_mixed);
                        c.tf_vk_l0_barrier(vk);
                        eng.dispatchHcWbNormM2(ls.ts_mlp_down, ls.s_mlp_wbnorm, 1, 2);
                        eng.dispatchDenseM2Nb(ls.ts_mlp_down, true, ls.s_mlp_down, eng.LR, eng.W, 0, 1, eng.LR);
                        const pc_mi: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ls.s_mlp_inj, &pc_mi, @sizeOf(PcBf16M2), eng.S, 1, 1);
                        c.tf_vk_l0_barrier(vk);
                        eng.dispatchHcUpM2(ls.ts_mlp_up, ls.s_mlp_up, ls.s_mlp_up_v2, ls.s_mlp_up_t1);
                        const pc_rl_m2: PcRouterLogitsM2 = .{ .k = eng.D, .experts = eng.NE, .out_stride = RLOG_STRIDE_B / 4 };
                        const r_wg: u32 = (eng.NE + 2) / 2;
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTER_LOGITS_M2, ls.s_router_logits, &pc_rl_m2, @sizeOf(PcRouterLogitsM2), r_wg, 1, 1);
                        c.tf_vk_l0_barrier(vk);
                        if (eng.s_route_topk_m2 >= 0) {
                            const pc_tk_m2: PcRouteTopkMb = .{ .experts = eng.NE, .topk = eng.TK, .log_stride = RLOG_STRIDE_B / 4, .pick_stride = PICKS_STRIDE_B / 4, .n_tok = 2, .tok_off = 0, .norm_k = eng.TOPK_NORM_K, .keep = eng.keepOf(L) };
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK_MB, eng.s_route_topk_m2, &pc_tk_m2, @sizeOf(PcRouteTopkMb), 2, 1, 1);
                        } else {
                            const pc_tk: PcRouteTopk = .{ .experts = eng.NE, .topk = eng.TK, .norm_k = eng.TOPK_NORM_K, .keep = eng.keepOf(L) };
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_route_topk, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
                            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_route_topk_t1, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);
                        }
                        c.tf_vk_l0_barrier(vk);
                        eng.copyBytes(ck.s_snap_h, 0, sb, ck.h_bytes);
                        eng.copyBytes(ck.s_snap_mixed, 0, sb + ck.off_mixed, ck.sz_mixed);
                        eng.copyBytes(ck.s_snap_picks, 0, sb + ck.off_picks, ck.sz_picks);
                        eng.copyBytes(ck.s_snap_wts, 0, sb + ck.off_wts, ck.sz_picks);
                        eng.copyBytes(ck.s_snap_inj, 0, sb + ck.off_inj, ck.sz_inj);
                        c.tf_vk_l0_barrier(vk);
                        if ((u + 1) % ck_submit_units == 0 and u + 1 < n_units) {
                            if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                            if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                        }
                    }
                }
                if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                if (do_prof) t_a5_ns += nowNs() - tp_stage;
            } else {
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                const saved_pending = eng.gdn_pending;
                for (0..n_units) |u| {
                    eng.copyBytes(ck.s_h_in, u * ck.h_bytes, 0, ck.h_bytes);
                    if (ls.has_ple) eng.copyBytes(ck.s_ple_in, u * ck.ple_bytes, 0, ck.ple_bytes);
                    c.tf_vk_l0_barrier(vk);
                    eng.pos = @intCast(pos0 + u * ut);
                    if (ut == 2) {
                        eng.cur_bank = bank0 ^ @as(u32, @intCast(u & 1));
                        eng.gdn_pending = false;
                        eng.recordFrontM2(ls, 0, false, true, false);
                    } else {
                        eng.recordFront(ls, false);
                    }
                    c.tf_vk_l0_barrier(vk);
                    const sb = u * ck.snap_stride;
                    eng.copyBytes(ck.s_snap_h, 0, sb, ck.h_bytes);
                    eng.copyBytes(ck.s_snap_mixed, 0, sb + ck.off_mixed, ck.sz_mixed);
                    eng.copyBytes(ck.s_snap_picks, 0, sb + ck.off_picks, ck.sz_picks);
                    eng.copyBytes(ck.s_snap_wts, 0, sb + ck.off_wts, ck.sz_picks);
                    eng.copyBytes(ck.s_snap_inj, 0, sb + ck.off_inj, ck.sz_inj);
                    c.tf_vk_l0_barrier(vk);
                }
                eng.gdn_pending = saved_pending;
                if (c.tf_vk_l0_submit_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
            }

            // Phase B: union of the chunk's routed experts for layer L, loaded once and pinned.
            const tpb0: u64 = if (do_prof) nowNs() else 0;
            const fast_a5 = ((eng.hmx_prefill and ck.hmx_on) or ck.gpu_batch_on) and ut == 2 and n_units >= 8 and !ls.has_ple and ck.hc_mb_on and !ck.batch_fb.hc_a5;
            var counts: [256]u16 = @splat(0);
            var order: [256]u32 = undefined;
            var n_u: usize = 0;
            for (0..n_units) |u| {
                for (0..ut) |j| {
                    const pb: []align(4) u8 = if (fast_a5)
                        @alignCast(ck.b_picks_mb.ptr[u * ck.sz_picks + j * picks_tok_stride ..][0 .. tk * 4])
                    else
                        @alignCast(ck.b_snap.ptr[u * ck.snap_stride + ck.off_picks + j * picks_tok_stride ..][0 .. tk * 4]);
                    for (std.mem.bytesAsSlice(u32, pb)) |e| {
                        if (e >= 256) return error.BadExpertPick;
                        if (counts[e] == 0) {
                            order[n_u] = e;
                            n_u += 1;
                        }
                        counts[e] += 1;
                    }
                }
            }
            const use_overlap = ck.moe_mb_on and fast_a5 and ck.s_combine_mb >= 0 and n_u >= 16 and !ck.batch_fb.overlap and !ck.batch_fb.sh_mlp;
            if (fast_a5 and !use_overlap) {
                for (0..n_units) |u| {
                    const sb = u * ck.snap_stride;
                    @memcpy(ck.b_snap.ptr[sb..][0..ck.h_bytes], ck.b_h.ptr[u * ck.h_bytes ..][0..ck.h_bytes]);
                    @memcpy(ck.b_snap.ptr[sb + ck.off_mixed ..][0..ck.sz_mixed], ck.b_mlp_mixed_mb.ptr[u * ck.sz_mixed ..][0..ck.sz_mixed]);
                    @memcpy(ck.b_snap.ptr[sb + ck.off_picks ..][0..ck.sz_picks], ck.b_picks_mb.ptr[u * ck.sz_picks ..][0..ck.sz_picks]);
                    @memcpy(ck.b_snap.ptr[sb + ck.off_wts ..][0..ck.sz_picks], ck.b_wts_mb.ptr[u * ck.sz_picks ..][0..ck.sz_picks]);
                    @memcpy(ck.b_snap.ptr[sb + ck.off_inj ..][0..ck.sz_inj], ck.b_mlp_inj_mb.ptr[u * ck.sz_inj ..][0..ck.sz_inj]);
                }
            }
            const misses0 = eng.ec.misses;
            const k2s = eng.ec.key_to_slot[L * 256 ..][0..256];
            if (use_overlap) {
                // Overlapped 4-batch ping-pong Phase B + Phase C (100% bit-exact):
                // Step 0: Launch shared MLP async on GPU while CPU+UFS loads Batch 0 experts.
                // Step b (0..3): Wait previous GPU batch, launch Batch b routed MoE async while loading Batch b+1.
                // Final batch appends combine_mb + wb_mb and waits.
                const n_tok_c: u32 = @intCast(n_units * 2);
                var exp_off: [256]u32 = @splat(0);
                var exp_cur: [256]u32 = @splat(0);
                var running: u32 = 0;
                for (order[0..n_u]) |e| {
                    exp_off[e] = running;
                    exp_cur[e] = running;
                    running += counts[e];
                }
                const pairs_u32 = ck.b_moe_pairs.asU32();
                @memcpy(ck.b_moe_x_mb.ptr[0 .. n_units * ck.sz_mixed], ck.b_mlp_mixed_mb.ptr[0 .. n_units * ck.sz_mixed]);
                for (0..n_units) |u| {
                    for (0..ut) |j| {
                        const tok_idx: u32 = @intCast(u * ut + j);
                        const pb: []align(4) u8 = @alignCast(ck.b_picks_mb.ptr[u * ck.sz_picks + j * picks_tok_stride ..][0 .. tk * 4]);
                        for (std.mem.bytesAsSlice(u32, pb), 0..) |e, si| {
                            const idx = exp_cur[e];
                            exp_cur[e] = idx + 1;
                            pairs_u32[idx * 2 + 0] = tok_idx;
                            pairs_u32[idx * 2 + 1] = tok_idx * @as(u32, @intCast(tk)) + @as(u32, @intCast(si));
                        }
                    }
                }

                // Launch shared MLP (+ ternary input rotation if ts_on) async before Batch 0 b_io starts!
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                if (eng.ts_on) {
                    const pr_in: PcTsRot = .{ .len = eng.D, .n = eng.ts_rot_in, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_in))) };
                    if (canFusePrefillRotQ8(ck, eng.ts_rot_in) and !eng.hasSidecarsForLayer(L)) {
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_TS_ROT_BF16_Q8, ck.s_ts_rot_in_q8_mb, &pr_in, @sizeOf(PcTsRot), eng.D / 128, n_tok_c, 1);
                    } else {
                        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_TS_ROT_BF16, ck.s_ts_rot_in_mb, &pr_in, @sizeOf(PcTsRot), eng.D / eng.ts_rot_in, n_tok_c, 1);
                    }
                }
                if (ls.ts_sh_gua) eng.bodyRot(ck.s_body_rot_mlp_mixed_mb, eng.D, 2048, n_tok_c);
                eng.dispatchSharedGua(ls, n_tok_c, .mb, true);
                if (eng.ts_on and ck.moe_idot_on and (!canFusePrefillRotQ8(ck, eng.ts_rot_in) or eng.hasSidecarsForLayer(L))) {
                    eng.dispatchPrefillTsQuant(ck.s_ts_quant_x_mb, n_tok_c, eng.D, ck.moe_idot_grain);
                }
                eng.dispatchShDownPrefillMb(ls, ck, n_tok_c);
                eng.dispatchLoraShDown(ls, n_tok_c, true);
                if (c.tf_vk_l0_submit_async(vk) != 0) {
                return error.VkSubmitFailed;
            }

                var total_pin: usize = 0;
                defer eng.ec.unpin(ck.pin_list[0..total_pin]);
                var gpu_in_flight = true;
                errdefer if (gpu_in_flight) {
                    _ = c.tf_vk_l0_wait(vk);
                };

                const n_batches: usize = blk: {
                    if (std.c.getenv("TF_VK_OVERLAP_BATCHES")) |v| {
                        const nb = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 4;
                        break :blk @max(@as(usize, 2), @min(@as(usize, 16), nb));
                    }
                    break :blk 4;
                };
                const moe_tile_cap: u32 = if (eng.ts_on and ck.moe_idot_on) 8 else 4;
                for (0..n_batches) |bi| {
                    const b0 = (bi * n_u) / n_batches;
                    const b1 = ((bi + 1) * n_u) / n_batches;
                    const tbl0: u64 = if (do_prof) nowNs() else 0;
                    const np = try eng.ec.demandChunk(&eng.r, L, order[b0..b1], &counts, ck.pin_list[total_pin..]);
                    if (do_prof) t_b_load_ns += nowNs() - tbl0;
                    total_pin += np;

                    const use_alt = (bi & 1) == 1;
                    const tiles_u32 = if (use_alt) ck.b_moe_tiles_alt.asU32() else ck.b_moe_tiles.asU32();
                    const s_gus = if (use_alt) ck.s_moe_gus_mb_alt else ck.s_moe_gus_mb;
                    const s_down = if (use_alt) ck.s_moe_down_mb_alt else ck.s_moe_down_mb;
                    const batch_pair_off: u32 = if (b0 < b1) exp_off[order[b0]] else 0;
                    var batch_pair_cnt: u32 = 0;
                    var nb_tiles: u32 = 0;
                    for (order[b0..b1]) |e| {
                        const sl = k2s[e];
                        if (sl < 0) return error.ExpertNotResident;
                        var pos_e: u32 = exp_off[e];
                        var rem_e: u32 = counts[e];
                        batch_pair_cnt += rem_e;
                        while (rem_e > 0) {
                            const cnt: u32 = @min(rem_e, moe_tile_cap);
                            tiles_u32[nb_tiles * 4 + 0] = @intCast(sl);
                            tiles_u32[nb_tiles * 4 + 1] = pos_e;
                            tiles_u32[nb_tiles * 4 + 2] = cnt;
                            tiles_u32[nb_tiles * 4 + 3] = 0;
                            nb_tiles += 1;
                            pos_e += cnt;
                            rem_e -= cnt;
                        }
                    }

                    if (gpu_in_flight) {
                        const tgw0: u64 = if (do_prof) nowNs() else 0;
                        if (c.tf_vk_l0_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
                        if (do_prof) t_b_gpu_wait_ns += nowNs() - tgw0;
                        gpu_in_flight = false;
                    }
                    if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                    if (nb_tiles > 0) {
                        if (eng.ec.audit_on and eng.ts_on) {
                            const sinfo_all = eng.ec.b_ts_sinfo.asU32();
                            for (0..nb_tiles) |ti| {
                                const sl = tiles_u32[ti * 4];
                                const info = if (sl < eng.ec.slots) sinfo_all[sl] else 0;
                                eng.ec.auditValidateSlot(L, sl, info, "prefill_ov");
                            }
                        }
                        if (eng.ts_on) {
                            const pr_mid_p: PcTsRotPairs = .{
                                .len = eng.MI,
                                .n = eng.ts_rot_mid,
                                .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_mid))),
                                .pair_off = batch_pair_off,
                                .pair_cnt = batch_pair_cnt,
                            };
                            if (ck.moe_idot_on) {
                                const pc_gu: PcTsMbV2 = .{ .n_tiles = nb_tiles, .n = eng.MI, .k = eng.D };
                                const pc_dn: PcTsMbV2 = .{ .n_tiles = nb_tiles, .n = eng.D, .k = eng.MI };
                                if (eng.hasSidecarsForLayer(L)) {
                                    if (eng.ts_max_gu_rank > 0) {
                                        const pp_gu: PcScProjMb = .{ .n_tiles = nb_tiles, .k = eng.D, .other_dim = eng.MI, .mode = 0 };
                                        const s_pgu = if (use_alt) ck.s_sc_proj_gu_mb_alt else ck.s_sc_proj_gu_mb;
                                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_SC_PROJ_MB, s_pgu, &pp_gu, @sizeOf(PcScProjMb), eng.ts_max_gu_rank >> 5, nb_tiles, 1);
                                    }
                                    const s_gu_sc = if (use_alt) ck.s_moe_gus_idot_mb_sc_alt else ck.s_moe_gus_idot_mb_sc;
                                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_GATE_UP_IDOT_V2_MB_SC, s_gu_sc, &pc_gu, @sizeOf(PcTsMbV2), (eng.MI + 63) / 64, nb_tiles, 1);
                                    if (batch_pair_cnt > 0) {
                                        if (canFusePrefillRotQ8(ck, eng.ts_rot_mid) and ck.s_ts_rot_mid_pairs_f32_q8_mb >= 0) {
                                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_F32_PAIRS_F32_Q8, ck.s_ts_rot_mid_pairs_f32_q8_mb, &pr_mid_p, @sizeOf(PcTsRotPairs), eng.MI / 128, batch_pair_cnt, 1);
                                        } else {
                                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_F32_PAIRS, ck.s_ts_rot_mid_pairs_mb, &pr_mid_p, @sizeOf(PcTsRotPairs), eng.MI / eng.ts_rot_mid, batch_pair_cnt, 1);
                                            eng.dispatchPrefillTsQuantPairs(ck.s_ts_quant_h_pairs_mb, n_tok_c * eng.TK, eng.MI, ck.moe_idot_grain, batch_pair_off, batch_pair_cnt);
                                        }
                                    }
                                    if (eng.ts_max_dn_rank > 0) {
                                        const pp_dn: PcScProjMb = .{ .n_tiles = nb_tiles, .k = eng.MI, .other_dim = eng.D, .mode = 1 };
                                        const s_pdn = if (use_alt) ck.s_sc_proj_dn_mb_alt else ck.s_sc_proj_dn_mb;
                                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_SC_PROJ_MB, s_pdn, &pp_dn, @sizeOf(PcScProjMb), eng.ts_max_dn_rank >> 1, nb_tiles, 1);
                                    }
                                    const s_dn_sc = if (use_alt) ck.s_moe_down_idot_mb_sc_alt else ck.s_moe_down_idot_mb_sc;
                                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_DOWN_IDOT_V2_MB_SC, s_dn_sc, &pc_dn, @sizeOf(PcTsMbV2), (eng.D + 63) / 64, nb_tiles, 1);
                                } else {
                                    const s_gus_id = if (use_alt) ck.s_moe_gus_idot_mb_alt else ck.s_moe_gus_idot_mb;
                                    const s_dn_id = if (use_alt) ck.s_moe_down_idot_mb_alt else ck.s_moe_down_idot_mb;
                                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_GATE_UP_IDOT_V2_MB, s_gus_id, &pc_gu, @sizeOf(PcTsMbV2), (eng.MI + 63) / 64, nb_tiles, 1);
                                    if (batch_pair_cnt > 0) {
                                        if (canFusePrefillRotQ8(ck, eng.ts_rot_mid)) {
                                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_F32_PAIRS_Q8, ck.s_ts_rot_mid_pairs_q8_mb, &pr_mid_p, @sizeOf(PcTsRotPairs), eng.MI / 128, batch_pair_cnt, 1);
                                        } else {
                                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_F32_PAIRS, ck.s_ts_rot_mid_pairs_mb, &pr_mid_p, @sizeOf(PcTsRotPairs), eng.MI / eng.ts_rot_mid, batch_pair_cnt, 1);
                                            eng.dispatchPrefillTsQuantPairs(ck.s_ts_quant_h_pairs_mb, n_tok_c * eng.TK, eng.MI, ck.moe_idot_grain, batch_pair_off, batch_pair_cnt);
                                        }
                                    }
                                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_DOWN_IDOT_V2_MB, s_dn_id, &pc_dn, @sizeOf(PcTsMbV2), (eng.D + 63) / 64, nb_tiles, 1);
                                }
                            } else {
                                const pc_gu: PcTsMb = .{ .n_tiles = nb_tiles, .n = eng.MI, .k = eng.D };
                                const pc_dn: PcTsMb = .{ .n_tiles = nb_tiles, .n = eng.D, .k = eng.MI };
                                if (eng.hasSidecarsForLayer(L)) {
                                    if (eng.ts_max_gu_rank > 0) {
                                        const pp_gu: PcScProjMb = .{ .n_tiles = nb_tiles, .k = eng.D, .other_dim = eng.MI, .mode = 0 };
                                        const s_pgu = if (use_alt) ck.s_sc_proj_gu_mb_alt else ck.s_sc_proj_gu_mb;
                                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_SC_PROJ_MB, s_pgu, &pp_gu, @sizeOf(PcScProjMb), eng.ts_max_gu_rank >> 5, nb_tiles, 1);
                                    }
                                    const s_gu_sc = if (use_alt) ck.s_moe_gus_mb_sc_alt else ck.s_moe_gus_mb_sc;
                                    c.tf_vk_l0_dispatch(vk, eng.tsPipeGuMbSc(), s_gu_sc, &pc_gu, @sizeOf(PcTsMb), (eng.MI + 1) / 2, nb_tiles, 1);
                                    if (batch_pair_cnt > 0) {
                                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_F32_PAIRS, ck.s_ts_rot_mid_pairs_mb, &pr_mid_p, @sizeOf(PcTsRotPairs), eng.MI / eng.ts_rot_mid, batch_pair_cnt, 1);
                                    }
                                    if (eng.ts_max_dn_rank > 0) {
                                        const pp_dn: PcScProjMb = .{ .n_tiles = nb_tiles, .k = eng.MI, .other_dim = eng.D, .mode = 1 };
                                        const s_pdn = if (use_alt) ck.s_sc_proj_dn_mb_alt else ck.s_sc_proj_dn_mb;
                                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_SC_PROJ_MB, s_pdn, &pp_dn, @sizeOf(PcScProjMb), eng.ts_max_dn_rank >> 1, nb_tiles, 1);
                                    }
                                    const s_dn_sc = if (use_alt) ck.s_moe_down_mb_sc_alt else ck.s_moe_down_mb_sc;
                                    c.tf_vk_l0_dispatch(vk, eng.tsPipeDnMbSc(), s_dn_sc, &pc_dn, @sizeOf(PcTsMb), (eng.D + 3) / 4, nb_tiles, 1);
                                } else {
                                    c.tf_vk_l0_dispatch(vk, eng.tsPipeGuMb(), s_gus, &pc_gu, @sizeOf(PcTsMb), (eng.MI + 1) / 2, nb_tiles, 1);
                                    if (batch_pair_cnt > 0) {
                                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_F32_PAIRS, ck.s_ts_rot_mid_pairs_mb, &pr_mid_p, @sizeOf(PcTsRotPairs), eng.MI / eng.ts_rot_mid, batch_pair_cnt, 1);
                                    }
                                    c.tf_vk_l0_dispatch(vk, eng.tsPipeDnMb(), s_down, &pc_dn, @sizeOf(PcTsMb), (eng.D + 3) / 4, nb_tiles, 1);
                                }
                            }
                        } else {
                            const pc_gus_mb: PcMoeGusMb = .{
                                .n_tiles = nb_tiles,
                                .n = eng.MI,
                                .k = eng.D,
                                .w_stride = eng.ec.w_stride,
                                .s_stride = eng.ec.s_stride,
                                .up_w_off = eng.ec.gate_w,
                                .up_s_off = eng.ec.gate_s,
                                .half_slots = eng.ec.half_slots,
                            };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB, s_gus, &pc_gus_mb, @sizeOf(PcMoeGusMb), (eng.MI + 3) / 4, nb_tiles, 1);
                            const pc_md_mb: PcMoeDownMb = .{
                                .n_tiles = nb_tiles,
                                .n = eng.D,
                                .k = eng.MI,
                                .w_stride = eng.ec.w_stride,
                                .s_stride = eng.ec.s_stride,
                                .w_off = eng.ec.gate_w + eng.ec.up_w,
                                .s_off = eng.ec.gate_s + eng.ec.up_s,
                                .half_slots = eng.ec.half_slots,
                            };
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_DOWN_MB, s_down, &pc_md_mb, @sizeOf(PcMoeDownMb), (eng.D + 3) / 4, nb_tiles, 1);
                        }
                    }
                    if (bi + 1 < n_batches) {
                        if (c.tf_vk_l0_submit_async(vk) != 0) {
                return error.VkSubmitFailed;
            }
                        gpu_in_flight = true;
                    } else {
                        eng.dispatchMoeCombine(ls.layer_idx, n_tok_c, true);
                        const pc_wb_mb: PcWbM2 = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1, .inj_stride = INJ_STRIDE_B / 2 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_WRITEBACK_M2, ck.s_wb_mb, &pc_wb_mb, @sizeOf(PcWbM2), eng.D / 128, eng.S, n_tok_c);
                        const tgw1: u64 = if (do_prof) nowNs() else 0;
                        if (c.tf_vk_l0_submit_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
                        if (do_prof) t_b_gpu_wait_ns += nowNs() - tgw1;
                    }
                }
                ck.flash_loads += eng.ec.misses - misses0;
                if (do_prof) t_b_ns += nowNs() - tpb0;
            } else {
                const n_pin = try eng.ec.demandChunk(&eng.r, L, order[0..n_u], &counts, ck.pin_list);
                defer eng.ec.unpin(ck.pin_list[0..n_pin]);
                ck.flash_loads += eng.ec.misses - misses0;
                var n_moe_tiles: u32 = 0;
                if (ck.moe_mb_on) {
                    // Group all (tok_idx, out_row = tok_idx * tk + slot) pairs across the chunk by expert id,
                    // then split each expert's list into tiles of <= 8 tokens so weights are read once per tile.
                    var exp_off: [256]u32 = @splat(0);
                    var exp_cur: [256]u32 = @splat(0);
                    var running: u32 = 0;
                    for (order[0..n_u]) |e| {
                        exp_off[e] = running;
                        exp_cur[e] = running;
                        running += counts[e];
                    }
                    const pairs_u32 = ck.b_moe_pairs.asU32();
                    for (0..n_units) |u| {
                        @memcpy(ck.b_moe_x_mb.ptr[u * ck.sz_mixed ..][0..ck.sz_mixed], ck.b_snap.ptr[u * ck.snap_stride + ck.off_mixed ..][0..ck.sz_mixed]);
                        for (0..ut) |j| {
                            const tok_idx: u32 = @intCast(u * ut + j);
                            const pb: []align(4) u8 = @alignCast(ck.b_snap.ptr[u * ck.snap_stride + ck.off_picks + j * picks_tok_stride ..][0 .. tk * 4]);
                            for (std.mem.bytesAsSlice(u32, pb), 0..) |e, si| {
                                const idx = exp_cur[e];
                                exp_cur[e] = idx + 1;
                                pairs_u32[idx * 2 + 0] = tok_idx;
                                pairs_u32[idx * 2 + 1] = tok_idx * @as(u32, @intCast(tk)) + @as(u32, @intCast(si));
                            }
                        }
                    }
                    const tiles_u32 = ck.b_moe_tiles.asU32();
                    const moe_tile_cap: u32 = if (eng.ts_on and ck.moe_idot_on) 8 else 4;
                    for (order[0..n_u]) |e| {
                        const sl = k2s[e];
                        if (sl < 0) return error.ExpertNotResident;
                        var pos_e: u32 = exp_off[e];
                        var rem_e: u32 = counts[e];
                        while (rem_e > 0) {
                            const cnt: u32 = @min(rem_e, moe_tile_cap);
                            tiles_u32[n_moe_tiles * 4 + 0] = @intCast(sl);
                            tiles_u32[n_moe_tiles * 4 + 1] = pos_e;
                            tiles_u32[n_moe_tiles * 4 + 2] = cnt;
                            tiles_u32[n_moe_tiles * 4 + 3] = 0;
                            n_moe_tiles += 1;
                            pos_e += cnt;
                            rem_e -= cnt;
                        }
                    }
                } else if (ut == 2) {
                    // Per pair: the same unique-expert table demandUnionM2 builds (tok0 picks in order, then
                    // tok1's new ones), staged per unit and copied into ec.b_union before its MoE.
                    for (0..n_units) |u| {
                        const base = ck.b_snap.ptr[u * ck.snap_stride + ck.off_picks ..];
                        const p0 = std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(base[0 .. tk * 4])));
                        const p1 = std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(base[PICKS_STRIDE_B..][0 .. tk * 4])));
                        var ue: [16]u32 = undefined;
                        var us0: [16]u32 = @splat(0xffffffff);
                        var us1: [16]u32 = @splat(0xffffffff);
                        var nu: usize = 0;
                        for (p0, 0..) |eid, si| {
                            ue[nu] = eid;
                            us0[nu] = @intCast(si);
                            nu += 1;
                        }
                        for (p1, 0..) |eid, si| {
                            var found = false;
                            for (ue[0..nu], 0..) |x, ui| {
                                if (x == eid) {
                                    us1[ui] = @intCast(si);
                                    found = true;
                                    break;
                                }
                            }
                            if (!found) {
                                ue[nu] = eid;
                                us1[nu] = @intCast(si);
                                nu += 1;
                            }
                        }
                        const um = std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(ck.b_umap.ptr[u * 256 ..][0..256])));
                        for (0..nu) |i| {
                            const sl = k2s[ue[i]];
                            if (sl < 0) return error.ExpertNotResident;
                            um[i * 4 + 0] = @intCast(sl);
                            um[i * 4 + 1] = us0[i];
                            um[i * 4 + 2] = us1[i];
                            um[i * 4 + 3] = 0;
                        }
                        ck.n_uniq[u] = @intCast(nu);
                    }
                } else {
                    // Single-token kernels look experts up by id, so one map covers the whole chunk.
                    const smap = eng.ec.b_slot_map.asU32();
                    for (order[0..n_u]) |e| {
                        const sl = k2s[e];
                        if (sl < 0) return error.ExpertNotResident;
                        smap[e] = @intCast(sl);
                    }
                }

                // Phase C: MLP half of layer L for every unit from its snapshot; the new hidden goes back.
                const tpc0: u64 = if (do_prof) nowNs() else 0;
                t_b_ns += tpc0 - tpb0;
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                if (ck.moe_mb_on) {
                    if (eng.ts_on) {
                        const n_tok_ts: u32 = @intCast(n_units * ut);
                        const pr_in: PcTsRot = .{ .len = eng.D, .n = eng.ts_rot_in, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_in))) };
                        if (ck.moe_idot_on) {
                            const pc_gu: PcTsMbV2 = .{ .n_tiles = n_moe_tiles, .n = eng.MI, .k = eng.D };
                            const pr_mid: PcTsRot = .{ .len = eng.MI, .n = eng.ts_rot_mid, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_mid))) };
                            const pc_dn: PcTsMbV2 = .{ .n_tiles = n_moe_tiles, .n = eng.D, .k = eng.MI };
                            if (eng.hasSidecarsForLayer(L)) {
                                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_BF16, ck.s_ts_rot_in_mb, &pr_in, @sizeOf(PcTsRot), eng.D / eng.ts_rot_in, n_tok_ts, 1);
                                eng.dispatchPrefillTsQuant(ck.s_ts_quant_x_mb, n_tok_ts, eng.D, ck.moe_idot_grain);
                                if (eng.ts_max_gu_rank > 0) {
                                    const pp_gu: PcScProjMb = .{ .n_tiles = n_moe_tiles, .k = eng.D, .other_dim = eng.MI, .mode = 0 };
                                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_SC_PROJ_MB, ck.s_sc_proj_gu_mb, &pp_gu, @sizeOf(PcScProjMb), eng.ts_max_gu_rank >> 5, n_moe_tiles, 1);
                                }
                                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_GATE_UP_IDOT_V2_MB_SC, ck.s_moe_gus_idot_mb_sc, &pc_gu, @sizeOf(PcTsMbV2), (eng.MI + 63) / 64, n_moe_tiles, 1);
                                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_F32, ck.s_ts_rot_mid_mb, &pr_mid, @sizeOf(PcTsRot), eng.MI / eng.ts_rot_mid, n_tok_ts * eng.TK, 1);
                                eng.dispatchPrefillTsQuant(ck.s_ts_quant_h_mb, n_tok_ts * eng.TK, eng.MI, ck.moe_idot_grain);
                                if (eng.ts_max_dn_rank > 0) {
                                    const pp_dn: PcScProjMb = .{ .n_tiles = n_moe_tiles, .k = eng.MI, .other_dim = eng.D, .mode = 1 };
                                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_SC_PROJ_MB, ck.s_sc_proj_dn_mb, &pp_dn, @sizeOf(PcScProjMb), eng.ts_max_dn_rank >> 1, n_moe_tiles, 1);
                                }
                                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_DOWN_IDOT_V2_MB_SC, ck.s_moe_down_idot_mb_sc, &pc_dn, @sizeOf(PcTsMbV2), (eng.D + 63) / 64, n_moe_tiles, 1);
                            } else {
                                if (canFusePrefillRotQ8(ck, eng.ts_rot_in)) {
                                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_BF16_Q8, ck.s_ts_rot_in_q8_mb, &pr_in, @sizeOf(PcTsRot), eng.D / 128, n_tok_ts, 1);
                                } else {
                                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_BF16, ck.s_ts_rot_in_mb, &pr_in, @sizeOf(PcTsRot), eng.D / eng.ts_rot_in, n_tok_ts, 1);
                                    eng.dispatchPrefillTsQuant(ck.s_ts_quant_x_mb, n_tok_ts, eng.D, ck.moe_idot_grain);
                                }
                                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_GATE_UP_IDOT_V2_MB, ck.s_moe_gus_idot_mb, &pc_gu, @sizeOf(PcTsMbV2), (eng.MI + 63) / 64, n_moe_tiles, 1);
                                if (canFusePrefillRotQ8(ck, eng.ts_rot_mid)) {
                                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_F32_Q8, ck.s_ts_rot_mid_q8_mb, &pr_mid, @sizeOf(PcTsRot), eng.MI / 128, n_tok_ts * eng.TK, 1);
                                } else {
                                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_F32, ck.s_ts_rot_mid_mb, &pr_mid, @sizeOf(PcTsRot), eng.MI / eng.ts_rot_mid, n_tok_ts * eng.TK, 1);
                                    eng.dispatchPrefillTsQuant(ck.s_ts_quant_h_mb, n_tok_ts * eng.TK, eng.MI, ck.moe_idot_grain);
                                }
                                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_DOWN_IDOT_V2_MB, ck.s_moe_down_idot_mb, &pc_dn, @sizeOf(PcTsMbV2), (eng.D + 63) / 64, n_moe_tiles, 1);
                            }
                        } else {
                            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_BF16, ck.s_ts_rot_in_mb, &pr_in, @sizeOf(PcTsRot), eng.D / eng.ts_rot_in, n_tok_ts, 1);
                            const pc_gu: PcTsMb = .{ .n_tiles = n_moe_tiles, .n = eng.MI, .k = eng.D };
                            const pr_mid: PcTsRot = .{ .len = eng.MI, .n = eng.ts_rot_mid, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_mid))) };
                            const pc_dn: PcTsMb = .{ .n_tiles = n_moe_tiles, .n = eng.D, .k = eng.MI };
                            if (eng.hasSidecarsForLayer(L)) {
                                if (eng.ts_max_gu_rank > 0) {
                                    const pp_gu: PcScProjMb = .{ .n_tiles = n_moe_tiles, .k = eng.D, .other_dim = eng.MI, .mode = 0 };
                                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_SC_PROJ_MB, ck.s_sc_proj_gu_mb, &pp_gu, @sizeOf(PcScProjMb), eng.ts_max_gu_rank >> 5, n_moe_tiles, 1);
                                }
                                c.tf_vk_l0_dispatch(vk, eng.tsPipeGuMbSc(), ck.s_moe_gus_mb_sc, &pc_gu, @sizeOf(PcTsMb), (eng.MI + 1) / 2, n_moe_tiles, 1);
                                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_F32, ck.s_ts_rot_mid_mb, &pr_mid, @sizeOf(PcTsRot), eng.MI / eng.ts_rot_mid, n_tok_ts * eng.TK, 1);
                                if (eng.ts_max_dn_rank > 0) {
                                    const pp_dn: PcScProjMb = .{ .n_tiles = n_moe_tiles, .k = eng.MI, .other_dim = eng.D, .mode = 1 };
                                    c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_SC_PROJ_MB, ck.s_sc_proj_dn_mb, &pp_dn, @sizeOf(PcScProjMb), eng.ts_max_dn_rank >> 1, n_moe_tiles, 1);
                                }
                                c.tf_vk_l0_dispatch(vk, eng.tsPipeDnMbSc(), ck.s_moe_down_mb_sc, &pc_dn, @sizeOf(PcTsMb), (eng.D + 3) / 4, n_moe_tiles, 1);
                            } else {
                                c.tf_vk_l0_dispatch(vk, eng.tsPipeGuMb(), ck.s_moe_gus_mb, &pc_gu, @sizeOf(PcTsMb), (eng.MI + 1) / 2, n_moe_tiles, 1);
                                c.tf_vk_l0_dispatch(vk, c.VK_PIPE_TS_ROT_F32, ck.s_ts_rot_mid_mb, &pr_mid, @sizeOf(PcTsRot), eng.MI / eng.ts_rot_mid, n_tok_ts * eng.TK, 1);
                                c.tf_vk_l0_dispatch(vk, eng.tsPipeDnMb(), ck.s_moe_down_mb, &pc_dn, @sizeOf(PcTsMb), (eng.D + 3) / 4, n_moe_tiles, 1);
                            }
                        }
                    } else {
                        const pc_gus_mb: PcMoeGusMb = .{
                            .n_tiles = n_moe_tiles,
                            .n = eng.MI,
                            .k = eng.D,
                            .w_stride = eng.ec.w_stride,
                            .s_stride = eng.ec.s_stride,
                            .up_w_off = eng.ec.gate_w,
                            .up_s_off = eng.ec.gate_s,
                            .half_slots = eng.ec.half_slots,
                        };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_GATE_UP_SILU_MB, ck.s_moe_gus_mb, &pc_gus_mb, @sizeOf(PcMoeGusMb), (eng.MI + 3) / 4, n_moe_tiles, 1);
                        const pc_md_mb: PcMoeDownMb = .{
                            .n_tiles = n_moe_tiles,
                            .n = eng.D,
                            .k = eng.MI,
                            .w_stride = eng.ec.w_stride,
                            .s_stride = eng.ec.s_stride,
                            .w_off = eng.ec.gate_w + eng.ec.up_w,
                            .s_off = eng.ec.gate_s + eng.ec.up_s,
                            .half_slots = eng.ec.half_slots,
                        };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_DOWN_MB, ck.s_moe_down_mb, &pc_md_mb, @sizeOf(PcMoeDownMb), (eng.D + 3) / 4, n_moe_tiles, 1);
                    }
                    if (do_prof) {
                        if (c.tf_vk_l0_submit_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
                        t_c_routed_ns += nowNs() - tpc0;
                        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                    }
                    if (fast_a5 and !ck.batch_fb.sh_mlp and ck.s_combine_mb >= 0) {
                        const n_tok_c: u32 = @intCast(n_units * 2);
                        if (ls.ts_sh_gua) eng.bodyRot(ck.s_body_rot_mlp_mixed_mb, eng.D, 2048, n_tok_c);
                        eng.dispatchSharedGua(ls, n_tok_c, .mb, true);
                        eng.dispatchShDownPrefillMb(ls, ck, n_tok_c);
                        eng.dispatchLoraShDown(ls, n_tok_c, true);
                        eng.dispatchMoeCombine(ls.layer_idx, n_tok_c, true);
                        const pc_wb_mb: PcWbM2 = .{ .hidden = eng.D, .streams = eng.S, .round_hf = 1, .inj_stride = INJ_STRIDE_B / 2 };
                        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_WRITEBACK_M2, ck.s_wb_mb, &pc_wb_mb, @sizeOf(PcWbM2), eng.D / 128, eng.S, n_tok_c);
                    } else {
                        const unit_ys_bytes: usize = ut * @as(usize, eng.TK) * @as(usize, eng.D) * 2;
                        for (0..n_units) |u| {
                            const sb = u * ck.snap_stride;
                            eng.copyBytes(ck.s_rest_h, sb, 0, ck.h_bytes);
                            eng.copyBytes(ck.s_rest_mixed, sb + ck.off_mixed, 0, ck.sz_mixed);
                            if (eng.heretic_state != null) eng.copyBytes(ck.s_rest_picks, sb + ck.off_picks, 0, ck.sz_picks);
                            eng.copyBytes(ck.s_rest_wts, sb + ck.off_wts, 0, ck.sz_picks);
                            eng.copyBytes(ck.s_rest_inj, sb + ck.off_inj, 0, ck.sz_inj);
                            eng.copyBytes(ck.s_moe_ys_in, u * unit_ys_bytes, 0, unit_ys_bytes);
                            c.tf_vk_l0_barrier(vk);
                            if (ut == 2) eng.recordSharedCombineWbM2(ls) else eng.recordSharedCombineWb(ls);
                            eng.copyBytes(ck.s_h_out, 0, u * ck.h_bytes, ck.h_bytes);
                            c.tf_vk_l0_barrier(vk);
                            // Keep each GPU submit short: very long per-unit command buffers lose the device
                            // on Adreno (VK_ERROR_DEVICE_LOST at 512+ token chunks).
                            if ((u + 1) % ck_submit_units == 0 and u + 1 < n_units) {
                                if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                            }
                        }
                    }
                } else {
                    for (0..n_units) |u| {
                        const sb = u * ck.snap_stride;
                        eng.copyBytes(ck.s_rest_h, sb, 0, ck.h_bytes);
                        eng.copyBytes(ck.s_rest_mixed, sb + ck.off_mixed, 0, ck.sz_mixed);
                        eng.copyBytes(ck.s_rest_wts, sb + ck.off_wts, 0, ck.sz_picks);
                        eng.copyBytes(ck.s_rest_inj, sb + ck.off_inj, 0, ck.sz_inj);
                        if (ut == 2) {
                            eng.copyBytes(ck.s_umap_in, u * 256, 0, 256);
                            if (eng.heretic_state != null) eng.copyBytes(ck.s_rest_picks, sb + ck.off_picks, 0, ck.sz_picks);
                        } else {
                            eng.copyBytes(ck.s_rest_picks, sb + ck.off_picks, 0, ck.sz_picks);
                        }
                        c.tf_vk_l0_barrier(vk);
                        if (ut == 2) eng.recordMoeM2(ls, ck.n_uniq[u], false) else eng.recordMoe(ls);
                        eng.copyBytes(ck.s_h_out, 0, u * ck.h_bytes, ck.h_bytes);
                        c.tf_vk_l0_barrier(vk);
                            // Keep each GPU submit short: very long per-unit command buffers lose the device
                            // on Adreno (VK_ERROR_DEVICE_LOST at 512+ token chunks).
                            if ((u + 1) % ck_submit_units == 0 and u + 1 < n_units) {
                                if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
                                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                            }
                    }
                }
                if (c.tf_vk_l0_submit_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
                if (do_prof) t_c_ns += nowNs() - tpc0;
            }
        }
        eng.pos = @intCast(pos0 + toks.len);
        if (ut == 2) eng.cur_bank = bank0 ^ @as(u32, @intCast(n_units & 1));
        eng.conv_bank = eng.cur_bank;
        eng.gdn_pending = false;
        eng.gdn_pending_undo = 0;
        for (toks, 0..) |t, k| {
            const p = pos0 + k;
            if (p < eng.stepped_ids.len) {
                eng.stepped_ids[p] = t;
                eng.stepped_len = @intCast(p + 1);
            }
        }

        const t_mtp0: u64 = if (do_prof) nowNs() else 0;
        if (ut == 2 and eng.mtp != null) {
            if (ck.s_mtp_emb_in >= 0) {
                const ms = eng.mtp.?;
                if (eng.mtp_pos + toks.len > eng.MAX_CTX) return error.ContextOverflow;
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                for (0..n_units) |u| {
                    eng.copyBytes(ck.s_h_in, u * ck.h_bytes, 0, ck.h_bytes);
                    eng.copyBytes(ck.s_mtp_emb_in, (2 * u) * D2, 0, D2);
                    c.tf_vk_l0_barrier(vk);
                    eng.recordMtpAbsorb(ms.s_pre_norm0);
                    eng.mtp_pos += 1;
                    c.tf_vk_l0_barrier(vk);
                    eng.copyBytes(ck.s_mtp_emb_in, (2 * u + 1) * D2, 0, D2);
                    c.tf_vk_l0_barrier(vk);
                    eng.recordMtpAbsorb(ms.s_pre_norm1);
                    eng.mtp_pos += 1;
                    c.tf_vk_l0_barrier(vk);
                }
                if (c.tf_vk_l0_submit_wait(vk) != 0) {
                return error.VkSubmitFailed;
            }
            } else {
                for (0..n_units) |u| {
                    @memcpy(eng.b_h.ptr[0..ck.h_bytes], ck.b_h.ptr[u * ck.h_bytes ..][0..ck.h_bytes]);
                    try eng.mtpAbsorb(0, toks[2 * u + 1]);
                    try eng.mtpAbsorb(1, if (2 * u + 2 < toks.len) toks[2 * u + 2] else mtp_next);
                }
            }
        } else if (ut == 1) {
            @memcpy(eng.b_h.ptr[0..ck.h_bytes], ck.b_h.ptr[(n_units - 1) * ck.h_bytes ..][0..ck.h_bytes]);
        }
        if (do_prof) {
            const t_mtp_ns: u64 = nowNs() - t_mtp0;
            std.debug.print("VK_PREFILL_PROF tok={d} ple={d}ms (fast={d} shards={d} uniq={d} th={d} od={d} io_sum={d}ms) a1_gpu={d}ms a2_hmx={d}ms a3_gpu={d}ms (gdn={d}ms qsa={d}ms) a4_hmx={d}ms a5_gpu={d}ms b_io={d}ms (b_load={d}ms b_gpu_wait={d}ms) c_moe={d}ms (routed={d}ms rest={d}ms) mtp={d}ms\n", .{
                toks.len,
                t_ple_ns / 1_000_000,
                @as(u32, if (can_fast_pread) 1 else 0),
                n_ple_shards,
                ple_uniq_dbg,
                ple_nth_dbg,
                @as(u32, if (want_ple_odirect) 1 else 0),
                t_ple_io_ns / 1_000_000,
                t_a1_ns / 1_000_000,
                t_a2_ns / 1_000_000,
                t_a3_ns / 1_000_000,
                t_a3_gdn_ns / 1_000_000,
                t_a3_qsa_ns / 1_000_000,
                t_a4_ns / 1_000_000,
                t_a5_ns / 1_000_000,
                t_b_ns / 1_000_000,
                t_b_load_ns / 1_000_000,
                t_b_gpu_wait_ns / 1_000_000,
                t_c_ns / 1_000_000,
                t_c_routed_ns / 1_000_000,
                (t_c_ns -| t_c_routed_ns) / 1_000_000,
                t_mtp_ns / 1_000_000,
            });
        }
    }

    pub fn mtpSaveLastStreams(eng: *VkQwen4Engine, stream_idx: u32) void {
        const ms = eng.mtp orelse return;
        const off: usize = @as(usize, stream_idx) * eng.W * 2;
        @memcpy(ms.b_saved_h.ptr[0 .. eng.W * 2], eng.b_h.ptr[off..][0 .. eng.W * 2]);
    }

    inline fn mtpPreSet(ms: MtpSets, slot: u32, is_t1: bool) i32 {
        return switch (slot) {
            0 => ms.s_pre_norm0,
            1 => if (is_t1) ms.s_pre_norm1_t1 else ms.s_pre_norm1,
            2 => if (is_t1) ms.s_pre_norm2_t1 else ms.s_pre_norm2,
            else => if (is_t1) ms.s_pre_norm3_t1 else ms.s_pre_norm3,
        };
    }

    fn recordMtpAbsorb(eng: *VkQwen4Engine, pre_set: i32) void {
        const ms = eng.mtp orelse return;
        const vk = eng.vk;
        const pc_pn: PcMtpPreNorm = .{ .hidden = eng.D, .wide = eng.W, .eps = eng.mc.eps };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MTP_PRE_NORM, pre_set, &pc_pn, @sizeOf(PcMtpPreNorm), 2, 1, 1);
        const pc_fc: PcQ8 = .{ .n = eng.D, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ms.s_fc_emb, &pc_fc, @sizeOf(PcQ8), eng.gemvGrid(eng.D), 1, 1);
        if (ms.s_fc_hid_mb >= 0) {
            const pc_fh: PcQ4SnMb = .{ .n = eng.D, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D, .n_tok = 4 };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ms.s_fc_hid_mb, &pc_fh, @sizeOf(PcQ4SnMb), (eng.D + 3) / 4, 1, 1);
        } else {
            for (0..4) |si| {
                c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ms.s_fc_hid[si], &pc_fc, @sizeOf(PcQ8), eng.gemvGrid(eng.D), 1, 1);
            }
        }
        c.tf_vk_l0_barrier(vk);
        const pc_af: PcMtpAddFe = .{ .hidden = eng.D };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MTP_ADD_FE, ms.s_add_fe, &pc_af, @sizeOf(PcMtpAddFe), eng.D / 128, eng.S, 1);

        const pc_an: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 0, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ms.s_attn_norm, &pc_an, @sizeOf(PcWbNormM2), eng.S, 1, 1);
        const pc_ad: PcQ8 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ms.s_attn_down, &pc_ad, @sizeOf(PcQ8), (eng.LR + 3) / 4, 1, 1);
        const pc_ai: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ms.s_attn_inj, &pc_ai, @sizeOf(PcBf16M2), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_au: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch(vk, eng.p_hc_up, ms.s_attn_up, &pc_au, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);

        const pc_qkv: PcQ8 = .{ .n = eng.QSA_PW, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S };
        c.tf_vk_l0_dispatch(vk, eng.p_gemv, ms.s_qkv, &pc_qkv, @sizeOf(PcQ8), eng.gemvGrid(eng.QSA_PW), 1, 1);
        const pc_qp: PcQsaPrep = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos = eng.mtp_pos, .eps = eng.mc.eps, .log2base = eng.log2_theta };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_PREP, ms.s_qsa_prep, &pc_qp, @sizeOf(PcQsaPrep), eng.NQ + eng.NKV, 1, 1);
    }

    /// Batched MTP absorb for `n_tok` chunk tokens already staged in `ck.b_h` ([n_tok, W]) and
    /// `ck.b_mtp_emb_ck` ([n_tok, D]). Writes MTP K/V cache positions `eng.mtp_pos .. eng.mtp_pos + n_tok - 1`
    /// in L2-hot 64-token stripes in one GPU submit, bit-identical to running `recordMtpAbsorb` `n_tok` times:
    ///   - Skips unused `attn_inj` and Q projections (ranged KV-only QKV + `qsa_prep_mb` with `nq = 0`: 9x less work).
    ///   - Copies the final unit of `ck.b_h` into `eng.b_h` to preserve the exact post-state of the per-unit loop.
    /// Returns true if batched absorb ran, or false when unavailable (e.g. non-Q4 mode or chunking off).
    pub fn mtpAbsorbChunk(eng: *VkQwen4Engine, n_tok: u32) !bool {
        const ck: *ChunkPrefill = if (eng.ck) |*k| k else return false;
        if (!ck.mtp_abs_on or eng.mtp == null or ck.s_mtp_emb_in < 0 or ck.unit_tok != 2) return false;
        if (n_tok == 0) return true;
        if (n_tok > ck.max_tok or (n_tok % ck.unit_tok) != 0) return error.BadPrefillChunk;
        if (eng.mtp_pos + n_tok > eng.MAX_CTX) return error.ContextOverflow;

        const vk = eng.vk;
        const stripe = ck.mtp_abs_stripe;
        const kv_rows: u32 = 2 * eng.NKV * eng.HD;
        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;

        var r0: u32 = 0;
        while (r0 < n_tok) : (r0 += stripe) {
            const m: u32 = @min(stripe, n_tok - r0);
            const pc_pn: PcMtpPreNorm = .{ .hidden = eng.D, .wide = eng.W, .eps = eng.mc.eps, .tok_off = r0 };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MTP_PRE_NORM, ck.s_mtp_abs_pre, &pc_pn, @sizeOf(PcMtpPreNorm), 2, m, 1);

            const pc_fce: PcQ4SnMb = .{ .n = eng.D, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D, .n_tok = m };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ck.s_mtp_abs_fce, &pc_fce, @sizeOf(PcQ4SnMb), (eng.D + 3) / 4, (m + 3) / 4, 1);
            const ms_tok: u32 = m * eng.S;
            const pc_fch: PcQ4SnMb = .{ .n = eng.D, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D, .n_tok = ms_tok };
            c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ck.s_mtp_abs_fch, &pc_fch, @sizeOf(PcQ4SnMb), (eng.D + 3) / 4, (ms_tok + 3) / 4, 1);
            c.tf_vk_l0_barrier(vk);

            const pc_af: PcMtpAddFe = .{ .hidden = eng.D };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MTP_ADD_FE, ck.s_mtp_abs_add, &pc_af, @sizeOf(PcMtpAddFe), eng.D / 128, eng.S, m);

            const pc_an: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 0, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ck.s_mtp_abs_an, &pc_an, @sizeOf(PcWbNormM2), eng.S, m, 1);

            const pc_ad: PcQ4SnMb = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR, .n_tok = m };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_Q4_GEMV_SN64_MB, ck.s_mtp_abs_ad, &pc_ad, @sizeOf(PcQ4SnMb), eng.LR, (m + 3) / 4, 1);

            const pc_au: PcUpMixMb = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR, .n_tok = m };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_UP_MIX_Q4_MB, ck.s_mtp_abs_au, &pc_au, @sizeOf(PcUpMixMb), (eng.D + 3) / 4, (m + 3) / 4, 1);

            const pc_kv: PcQ4SnMb = .{ .n = kv_rows, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = kv_rows, .n_tok = m };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ck.s_mtp_abs_kv, &pc_kv, @sizeOf(PcQ4SnMb), (kv_rows + 3) / 4, (m + 3) / 4, 1);

            const pc_qp: PcQsaPrepMb = .{
                .nq = 0,
                .nkv = eng.NKV,
                .hd = eng.HD,
                .rd = eng.RD,
                .pos0 = eng.mtp_pos + r0,
                .n_tok = m,
                .qsa_pw = kv_rows,
                .eps = eng.mc.eps,
                .log2base = eng.log2_theta,
            };
            c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_PREP_MB, ck.s_mtp_abs_prep, &pc_qp, @sizeOf(PcQsaPrepMb), eng.NKV, m, 1);
        }

        // Preserve eng.b_h containing the last unit's streams (matching the per-unit absorb loop).
        const last_unit: usize = @as(usize, n_tok / ck.unit_tok) - 1;
        eng.copyBytes(ck.s_h_in, last_unit * ck.h_bytes, 0, ck.h_bytes);
        if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
        eng.mtp_pos += n_tok;
        return true;
    }

    /// Execute layer-40 MoE (with optional hit-first async overlap) + final HC + adaptive-shortlist lm_head + argmax.
    fn mtpFinishDraft(eng: *VkQwen4Engine, ms: MtpSets, is_t1: bool) !u32 {
        const vk = eng.vk;
        const wb_set = if (is_t1) ms.s_wb_t1 else ms.s_wb;
        const fn_set = if (is_t1) ms.s_final_norm_t1 else ms.s_final_norm;
        const pc_sg: PcShGua = .{ .n = eng.MI, .k = eng.D };
        const pc_sd: PcQ8 = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S };

        var audit_hit_snap: ExpertCache.AuditSnap = .{};
        var audit_miss_snap: ExpertCache.AuditSnap = .{};
        if (eng.ts_on and eng.hit_overlap) {
            const sp = eng.ec.planUnionM2Split(40, eng.b_picks.asU32()[0..eng.TK], &.{});
            if (sp.n_miss > 0 and sp.n_hit > 0) {
                if (eng.ec.audit_on) {
                    eng.ec.auditCheckDisjoint(40, eng.ec.b_union_hit.asU32(), sp.n_hit, eng.ec.b_union.asU32(), sp.n_miss);
                    audit_hit_snap = eng.ec.auditSnapshotUnion(40, eng.ec.b_union_hit.asU32(), sp.n_hit, "mtp_aux");
                }
                if (c.tf_vk_l0_begin_aux(vk) != 0) return error.VkBeginFailed;
                eng.tsRecordUpSet(40, true, sp.n_hit, 1, true, false);
                c.tf_vk_l0_dispatch_nb(vk, eng.p_sh_gua, ms.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
                c.tf_vk_l0_barrier(vk);
                eng.tsRecordDownSet(40, true, sp.n_hit, 1, false);
                c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ms.s_sh_down, &pc_sd, @sizeOf(PcQ8), eng.gemvGrid(eng.D), 1, 1);
                if (c.tf_vk_l0_submit_aux(vk) != 0) return error.VkSubmitFailed;

                try eng.ec.runJobs(&eng.r, sp.n_jobs);
                if (eng.ec.audit_on) {
                    audit_miss_snap = eng.ec.auditSnapshotUnion(40, eng.ec.b_union.asU32(), sp.n_miss, "mtp_miss");
                }

                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                eng.tsRecordUpSet(40, false, sp.n_miss, 1, false, false);
                c.tf_vk_l0_barrier(vk);
                eng.tsRecordDownSet(40, false, sp.n_miss, 1, false);
                c.tf_vk_l0_barrier(vk);
            } else {
                if (sp.n_miss > 0) try eng.ec.runJobs(&eng.r, sp.n_jobs);
                if (eng.ec.audit_on) {
                    if (sp.n_hit > 0) {
                        audit_hit_snap = eng.ec.auditSnapshotUnion(40, eng.ec.b_union_hit.asU32(), sp.n_hit, "mtp_hit");
                    } else if (sp.n_miss > 0) {
                        audit_miss_snap = eng.ec.auditSnapshotUnion(40, eng.ec.b_union.asU32(), sp.n_miss, "mtp_miss");
                    }
                }
                if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
                const use_hit = sp.n_hit > 0;
                const use_n = if (use_hit) sp.n_hit else sp.n_miss;
                eng.tsRecordUpSet(40, use_hit, use_n, 1, true, false);
                c.tf_vk_l0_dispatch_nb(vk, eng.p_sh_gua, ms.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
                c.tf_vk_l0_barrier(vk);
                eng.tsRecordDownSet(40, use_hit, use_n, 1, false);
                c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ms.s_sh_down, &pc_sd, @sizeOf(PcQ8), eng.gemvGrid(eng.D), 1, 1);
                c.tf_vk_l0_barrier(vk);
            }
        } else {
            try eng.ec.demand8(&eng.r, 40, eng.b_picks.asU32()[0..eng.TK]);
            if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
            if (eng.ts_on) {
                eng.tsFillUnionSingle();
                eng.tsRecordUp(@intCast(eng.mc.layers), eng.TK, 1);
            } else {
                const pc_gus: PcMoeGus = .{ .slots = eng.TK, .n = eng.MI, .k = eng.D, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .up_w_off = eng.ec.gate_w, .up_s_off = eng.ec.gate_s, .half_slots = eng.ec.half_slots };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MOE_GATE_UP_SILU, eng.s_moe_gus, &pc_gus, @sizeOf(PcMoeGus), (eng.MI + 1) / 2, eng.TK, 1);
            }
            c.tf_vk_l0_dispatch_nb(vk, eng.p_sh_gua, ms.s_sh_gua, &pc_sg, @sizeOf(PcShGua), (eng.MI + 7) / 8, 1, 1);
            c.tf_vk_l0_barrier(vk);
            if (eng.ts_on) {
                eng.tsRecordDown(@intCast(eng.mc.layers), eng.TK, 1);
            } else {
                const pc_md2: PcMoe = .{ .slots = eng.TK, .n = eng.D, .k = eng.MI, .repeat = 1, .w_stride = eng.ec.w_stride, .s_stride = eng.ec.s_stride, .w_off = eng.ec.gate_w + eng.ec.up_w, .s_off = eng.ec.gate_s + eng.ec.up_s, .half_slots = eng.ec.half_slots };
                c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MOE_NVFP4, eng.s_moe_down, &pc_md2, @sizeOf(PcMoe), (eng.D + 3) / 4, eng.TK, 1);
            }
            c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv, ms.s_sh_down, &pc_sd, @sizeOf(PcQ8), eng.gemvGrid(eng.D), 1, 1);
            c.tf_vk_l0_barrier(vk);
        }

        const pc_cb: PcComb = .{ .hidden = eng.D, .topk = eng.TK };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_MOE_COMBINE, eng.s_combine, &pc_cb, @sizeOf(PcComb), eng.D / 128, 1, 1);
        // Fused MTP MLP writeback + final HC norm (eliminates VK_PIPE_WRITEBACK + barrier + b_mtp_h round-trip!).
        const pc_fn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, fn_set, &pc_fn, @sizeOf(PcWbNormM2), eng.S, 1, 1);
        _ = wb_set;
        const pc_fd: PcQ8 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S };
        c.tf_vk_l0_dispatch(vk, eng.p_gemv_sn, ms.s_final_down, &pc_fd, @sizeOf(PcQ8), (eng.LR + 3) / 4, 1, 1);
        const pc_fu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch(vk, eng.p_hc_up, ms.s_final_up, &pc_fu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);

        // Adaptive vocab-shortlist for speculative draft ONLY: 100% exact final output (stepPair always verifies
        // with full VOCAB), auto-expands to full VOCAB if >= 3 rejected tokens had id >= mtp_vocab_cfg (e.g. CJK).
        const draft_v: u32 = if (eng.mtp_vocab_cfg > 0 and eng.mtp_vocab_cfg < eng.VOCAB and eng.mtp_hi_misses < 6)
            eng.mtp_vocab_cfg
        else
            eng.VOCAB;
        eng.dispatchLmHeadM1(ms.s_lm_head, draft_v);
        const pc_am: PcArgmax = .{ .vocab = draft_v };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ARGMAX_P1, eng.s_argmax_p1, &pc_am, @sizeOf(PcArgmax), 256, 1, 1);
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ARGMAX_P2, eng.s_argmax_p2, &pc_am, 0, 1, 1, 1);
        if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
        if (eng.ec.audit_on) {
            if (audit_hit_snap.n > 0) eng.ec.auditVerifySnapshot(40, &audit_hit_snap, "mtp_hit");
            if (audit_miss_snap.n > 0) eng.ec.auditVerifySnapshot(40, &audit_miss_snap, "mtp_miss");
        }
        const am_out = eng.b_am_out.asU32();
        if (am_out[1] != 0) return error.NonfiniteLogit;
        eng.last_draft_margin = @bitCast(am_out[2]);
        return am_out[0];
    }

    /// Speculatively chains Layer-40 MTP MoE + final HC + shortlist lm_head + argmax inside the same submit!
    /// Eliminates the second submit+wait and host sync whenever all 8 Layer-40 experts are resident (~98% of steps).
    fn recordChainMtp40(eng: *VkQwen4Engine, ms: MtpSets, is_t1: bool) void {
        const vk = eng.vk;
        const ibuf = eng.b_ind_chain.id;
        const draft_v: u32 = if (eng.mtp_vocab_cfg > 0 and eng.mtp_vocab_cfg < eng.VOCAB and eng.mtp_hi_misses < 6)
            eng.mtp_vocab_cfg
        else
            eng.VOCAB;
        const fn_set = if (is_t1) ms.s_final_norm_t1 else ms.s_final_norm;

        const sc_l = eng.hasSidecarsForLayer(40);
        const head_ts = eng.ts_lm_head;
        const fuse_rot_sc_dn = eng.canFuseMoeRotScDn(40) and eng.s_ts_rot_sc_dn_chain[0] >= 0;
        const pc_cp: PcChainPlanM2 = .{
            .layer = 40,
            .slot = 0,
            .topk = eng.TK,
            .pick_stride = PICKS_STRIDE_B / 4,
            .D = eng.D,
            .MI = eng.MI,
            .S = eng.S,
            .LR = eng.LR,
            .CH = eng.CH,
            .VH = eng.VH,
            .NQ = eng.NQ,
            .NKV = eng.NKV,
            .NE = eng.NE,
            .gdn_proj_gx = eng.gemvGrid(eng.D),
            .qsa_qkv_gx = eng.lmGridM1(draft_v),
            .rot_in = eng.ts_rot_in,
            .rot_mid = eng.ts_rot_mid,
            .sc_gu_gx = if (sc_l) eng.ts_max_gu_rank >> 5 else 0,
            .sc_dn_gx = if (sc_l) eng.ts_max_dn_rank >> 1 else 0,
            .body_flags = (if (head_ts) @as(u32, 2) else 0) | (if (fuse_rot_sc_dn) @as(u32, 128) else 0),
            .lm_spec_gx = (eng.lm_spec_count + 1) / 2,
            .attn_rot_gx = 0,
        };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_TS_CHAIN_PLAN_M2, eng.s_chain_plan, &pc_cp, @sizeOf(PcChainPlanM2), 1, 1, 1);
        c.tf_vk_l0_barrier_ind(vk);

        const pc_ri: PcTsRot = .{ .len = eng.D, .n = eng.ts_rot_in, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_in))) };
        c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_TS_ROT_BF16, eng.s_ts_rot_in, &pc_ri, @sizeOf(PcTsRot), ibuf, 0 * 16);
        const pc_gu: PcTsM2 = .{ .n_uniq = 16, .topk = eng.TK, .n = eng.MI, .k = eng.D };
        const pc_sg: PcShGua = .{ .n = eng.MI, .k = eng.D };
        if (sc_l) {
            if (eng.ts_max_gu_rank > 0) {
                const pp_gu: PcScProjM2 = .{ .n_uniq = 16, .topk = eng.TK, .k = eng.D, .other_dim = eng.MI, .mode = 0 };
                c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_SC_PROJ_M2, eng.s_ts_sc_proj_gu_chain[0], &pp_gu, @sizeOf(PcScProjM2), ibuf, 24 * 16);
                c.tf_vk_l0_dispatch_ind_nb(vk, eng.p_sh_gua, ms.s_sh_gua, &pc_sg, @sizeOf(PcShGua), ibuf, 2 * 16);
                c.tf_vk_l0_barrier(vk);
                c.tf_vk_l0_dispatch_ind(vk, eng.tsPipeGuM2Sc(), eng.s_ts_gu_chain_sc[0], &pc_gu, @sizeOf(PcTsM2), ibuf, 1 * 16);
            } else {
                c.tf_vk_l0_dispatch_ind_nb(vk, eng.tsPipeGuM2Sc(), eng.s_ts_gu_chain_sc[0], &pc_gu, @sizeOf(PcTsM2), ibuf, 1 * 16);
                c.tf_vk_l0_dispatch_ind_nb(vk, eng.p_sh_gua, ms.s_sh_gua, &pc_sg, @sizeOf(PcShGua), ibuf, 2 * 16);
                c.tf_vk_l0_barrier(vk);
            }
        } else {
            c.tf_vk_l0_dispatch_ind_nb(vk, eng.tsPipeGuM2(), eng.s_ts_gu_chain[0], &pc_gu, @sizeOf(PcTsM2), ibuf, 1 * 16);
            c.tf_vk_l0_dispatch_ind_nb(vk, eng.p_sh_gua, ms.s_sh_gua, &pc_sg, @sizeOf(PcShGua), ibuf, 2 * 16);
            c.tf_vk_l0_barrier(vk);
        }
        const pc_rm: PcTsRot = .{ .len = eng.MI, .n = eng.ts_rot_mid, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.ts_rot_mid))) };
        const pc_dn: PcTsM2 = .{ .n_uniq = 16, .topk = eng.TK, .n = eng.D, .k = eng.MI };
        const pc_sd: PcQ8 = .{ .n = eng.D, .k = eng.MI, .out_off = 0, .act = 0, .streams = eng.S };
        if (fuse_rot_sc_dn) {
            const pr_sc: PcRotScDnM2 = .{ .n_uniq = 16, .topk = eng.TK, .k = eng.MI, .other_dim = eng.D, .inv_sqrt_128 = 1.0 / @sqrt(@as(f32, 128.0)) };
            c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_ROT_SC_DN_M2, eng.s_ts_rot_sc_dn_chain[0], &pr_sc, @sizeOf(PcRotScDnM2), ibuf, 38 * 16);
            c.tf_vk_l0_dispatch_ind_nb(vk, eng.p_gemv, ms.s_sh_down, &pc_sd, @sizeOf(PcQ8), ibuf, 5 * 16);
            c.tf_vk_l0_barrier(vk);
            c.tf_vk_l0_dispatch_ind(vk, eng.tsPipeDnM2Sc(), eng.s_ts_dn_chain_sc[0], &pc_dn, @sizeOf(PcTsM2), ibuf, 4 * 16);
        } else {
            c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_TS_ROT_F32, eng.s_ts_rot_mid, &pc_rm, @sizeOf(PcTsRot), ibuf, 3 * 16);
            if (sc_l) {
                if (eng.ts_max_dn_rank > 0) {
                    const pp_dn: PcScProjM2 = .{ .n_uniq = 16, .topk = eng.TK, .k = eng.MI, .other_dim = eng.D, .mode = 1 };
                    c.tf_vk_l0_dispatch_ind_nb(vk, c.VK_PIPE_TS_SC_PROJ_M2, eng.s_ts_sc_proj_dn_chain[0], &pp_dn, @sizeOf(PcScProjM2), ibuf, 25 * 16);
                    c.tf_vk_l0_dispatch_ind_nb(vk, eng.p_gemv, ms.s_sh_down, &pc_sd, @sizeOf(PcQ8), ibuf, 5 * 16);
                    c.tf_vk_l0_barrier(vk);
                    c.tf_vk_l0_dispatch_ind(vk, eng.tsPipeDnM2Sc(), eng.s_ts_dn_chain_sc[0], &pc_dn, @sizeOf(PcTsM2), ibuf, 4 * 16);
                } else {
                    c.tf_vk_l0_dispatch_ind_nb(vk, eng.tsPipeDnM2Sc(), eng.s_ts_dn_chain_sc[0], &pc_dn, @sizeOf(PcTsM2), ibuf, 4 * 16);
                    c.tf_vk_l0_dispatch_ind_nb(vk, eng.p_gemv, ms.s_sh_down, &pc_sd, @sizeOf(PcQ8), ibuf, 5 * 16);
                    c.tf_vk_l0_barrier(vk);
                }
            } else {
                c.tf_vk_l0_dispatch_ind_nb(vk, eng.tsPipeDnM2(), eng.s_ts_dn_chain[0], &pc_dn, @sizeOf(PcTsM2), ibuf, 4 * 16);
                c.tf_vk_l0_dispatch_ind_nb(vk, eng.p_gemv, ms.s_sh_down, &pc_sd, @sizeOf(PcQ8), ibuf, 5 * 16);
                c.tf_vk_l0_barrier(vk);
            }
        }
        const pc_cb: PcComb = .{ .hidden = eng.D, .topk = eng.TK };
        c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_MOE_COMBINE, eng.s_combine, &pc_cb, @sizeOf(PcComb), ibuf, 6 * 16);
        const pc_fn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_HC_WB_NORM_M2, fn_set, &pc_fn, @sizeOf(PcWbNormM2), ibuf, 7 * 16);
        const pc_fd: PcQ8 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S };
        c.tf_vk_l0_dispatch_ind(vk, eng.p_gemv_sn, ms.s_final_down, &pc_fd, @sizeOf(PcQ8), ibuf, 8 * 16);
        const pc_fu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch_ind(vk, eng.p_hc_up, ms.s_final_up, &pc_fu, @sizeOf(PcUpMix), ibuf, 9 * 16);
        if (head_ts) {
            const pr_m: PcTsRot = .{ .len = eng.D, .n = 2048, .inv_sqrt_n = 1.0 / @sqrt(@as(f32, 2048.0)) };
            c.tf_vk_l0_dispatch_ind(vk, eng.p953Rot2048Pipe(), eng.s_body_rot_mixed, &pr_m, @sizeOf(PcTsRot), ibuf, 31 * 16);
        }
        const pc_lm: PcQ8 = .{ .n = draft_v, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S };
        c.tf_vk_l0_dispatch_ind(vk, if (head_ts) eng.p953GemvPipe() else eng.p_lm, ms.s_lm_head, &pc_lm, @sizeOf(PcQ8), ibuf, 10 * 16);
        if (head_ts and eng.lm_spec_count > 0 and eng.s_lm_head_spec >= 0) {
            const pc_sp: PcP2731 = .{ .n_spec = eng.lm_spec_count, .k = eng.D, .y_stride = draft_v, .n_tok = 1, .max_row = draft_v };
            c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_P2731_ROWS, eng.s_lm_head_spec, &pc_sp, @sizeOf(PcP2731), ibuf, 33 * 16);
        }
        const pc_am: PcArgmax = .{ .vocab = draft_v };
        c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_ARGMAX_P1, eng.s_argmax_p1, &pc_am, @sizeOf(PcArgmax), ibuf, 11 * 16);
        c.tf_vk_l0_dispatch_ind(vk, c.VK_PIPE_ARGMAX_P2, eng.s_argmax_p2, &pc_am, 0, ibuf, 12 * 16);
    }

    fn checkChainMtp40(eng: *VkQwen4Engine) !?u32 {
        const ind = eng.b_ind_chain.asU32();
        const ok_u = ind[76];
        if (ok_u == 0) return null;
        if (eng.ec.audit_on) {
            eng.ec.auditCheckChained(39, 1, ind, eng.b_union_chain.asU32());
        }
        eng.ec.ageHeat(40);
        for (0..ok_u) |ui| {
            const packed_e = ind[80 + ui];
            const eid = packed_e & 0xffff;
            const key = 40 * 256 + eid;
            const pslot = eng.ec.key_to_slot[key];
            if (pslot >= 0) eng.ec.touchLru(pslot);
            eng.ec.bumpHeat(40, key);
            eng.ec.heat_total[key] +|= 1;
            eng.ec.hits += 1;
        }
        const am_out = eng.b_am_out.asU32();
        if (am_out[1] != 0) return error.NonfiniteLogit;
        eng.last_draft_margin = @bitCast(am_out[2]);
        return am_out[0];
    }

    /// Fused M=2 MTP run on arbitrary main-model hidden slots (slot0 -> absorb, slot1 -> absorb or draft):
    /// reads fc_emb, fc_hid, attn_hc, qkv ONCE for both tokens and removes 1 full submit+wait!
    pub fn mtpRunPairSlots(eng: *VkQwen4Engine, slot0: u32, tok0: u32, slot1: u32, tok1: u32, do_draft: bool) !u32 {
        const ms = eng.mtp orelse return 0;
        if (ms.s_fc_hid_mb < 0) {
            try eng.mtpAbsorb(slot0, tok0);
            if (do_draft) return try eng.mtpDraft(slot1, tok1);
            try eng.mtpAbsorb(slot1, tok1);
            return 0;
        }
        if (eng.mtp_pos + 1 >= eng.MAX_CTX) return error.ContextOverflow;
        const st_on = stepTimingOn();
        const mt_t0: u64 = if (st_on and do_draft) nowNs() else 0;
        const D2: usize = @as(usize, eng.D) * 2;
        const raw0 = try eng.ec.lookupEmbCached(&eng.r, tok0, D2, ms.b_emb.ptr[0..D2]);
        if (raw0.ptr != ms.b_emb.ptr) @memcpy(ms.b_emb.ptr[0..D2], raw0);
        const raw1 = try eng.ec.lookupEmbCached(&eng.r, tok1, D2, ms.b_emb.ptr[D2..][0..D2]);
        if (raw1.ptr != ms.b_emb.ptr + D2) @memcpy(ms.b_emb.ptr[D2..][0..D2], raw1);

        const vk = eng.vk;
        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
        const pc_pn: PcMtpPreNorm = .{ .hidden = eng.D, .wide = eng.W, .eps = eng.mc.eps };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MTP_PRE_NORM, mtpPreSet(ms, slot0, false), &pc_pn, @sizeOf(PcMtpPreNorm), 2, 1, 1);
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MTP_PRE_NORM, mtpPreSet(ms, slot1, true), &pc_pn, @sizeOf(PcMtpPreNorm), 2, 1, 1);
        c.tf_vk_l0_barrier(vk);

        const pc_fce: PcQ8M2 = .{ .n = eng.D, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_m2, ms.s_fc_emb_m2, &pc_fce, @sizeOf(PcQ8M2), eng.gemvGrid(eng.D), 1, 1);
        const pc_fh: PcQ4SnMb = .{ .n = eng.D, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.D, .n_tok = 8 };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_Q4_GEMV_SN_MB, ms.s_fc_hid_mb, &pc_fh, @sizeOf(PcQ4SnMb), (eng.D + 3) / 4, 2, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_af: PcMtpAddFe = .{ .hidden = eng.D };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MTP_ADD_FE, ms.s_add_fe, &pc_af, @sizeOf(PcMtpAddFe), eng.D / 128, eng.S, 1);
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_MTP_ADD_FE, ms.s_add_fe_t1, &pc_af, @sizeOf(PcMtpAddFe), eng.D / 128, eng.S, 1);
        c.tf_vk_l0_barrier(vk);

        const pc_an: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 0, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ms.s_attn_norm, &pc_an, @sizeOf(PcWbNormM2), eng.S, 2, 1);
        const pc_ad: PcQ8M2 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S, .y_stride = eng.LR };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn_m2, ms.s_attn_down_m2, &pc_ad, @sizeOf(PcQ8M2), eng.snM2Grid(eng.LR), 1, 1);
        const pc_ai: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ms.s_attn_inj, &pc_ai, @sizeOf(PcBf16M2), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_au: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch(vk, eng.p_hc_up_m2, ms.s_attn_up_m2, &pc_au, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);

        const pc_qkv: PcQ8M2 = .{ .n = eng.QSA_PW, .k = eng.D, .out_off = 0, .act = 0, .streams = eng.S, .y_stride = eng.QSA_PW };
        c.tf_vk_l0_dispatch(vk, eng.p_gemv_m2, ms.s_qkv_m2, &pc_qkv, @sizeOf(PcQ8M2), eng.gemvGrid(eng.QSA_PW), 1, 1);
        const pc_qp: PcQsaPrepMb = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .rd = eng.RD, .pos0 = eng.mtp_pos, .n_tok = 2, .qsa_pw = eng.QSA_PW, .eps = eng.mc.eps, .log2base = eng.log2_theta, .tok_off = 0 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_PREP_MB, ms.s_qsa_prep_m2, &pc_qp, @sizeOf(PcQsaPrepMb), eng.NQ + eng.NKV, 2, 1);

        if (!do_draft) {
            if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
            eng.mtp_pos += 2;
            return 0;
        }

        // Only tok1 needs attention, MLP, router, and LM head to produce the next draft token!
        const pc_qa: PcQsaAttn = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .ntok = eng.mtp_pos + 2, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD))) };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_ATTN, ms.s_qsa_attn_t1, &pc_qa, @sizeOf(PcQsaAttn), eng.NQ, 1, 1);
        const pc_wo: PcQ8 = .{ .n = eng.D, .k = eng.NQ * eng.HD, .out_off = 0, .act = 0, .streams = eng.S };
        c.tf_vk_l0_dispatch(vk, eng.p_gemv, ms.s_wout, &pc_wo, @sizeOf(PcQ8), eng.gemvGrid(eng.D), 1, 1);
        const pc_mn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ms.s_mlp_wbnorm_t1, &pc_mn, @sizeOf(PcWbNormM2), eng.S, 1, 1);
        const pc_md: PcQ8 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ms.s_mlp_down, &pc_md, @sizeOf(PcQ8), (eng.LR + 3) / 4, 1, 1);
        const pc_mi: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ms.s_mlp_inj, &pc_mi, @sizeOf(PcBf16M2), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_mu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch(vk, eng.p_hc_up, ms.s_mlp_up, &pc_mu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
        const pc_rl: PcRouterLogits = .{ .k = eng.D, .experts = eng.NE };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTER_LOGITS, ms.s_router_logits, &pc_rl, @sizeOf(PcRouterLogits), (eng.NE + 2) / 2, 1, 1);
        const pc_tk: PcRouteTopk = .{ .experts = eng.NE, .topk = eng.TK, .norm_k = eng.TOPK_NORM_K, .keep = eng.keepOf(eng.mc.layers) };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_route_topk, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);

        const can_chain_mtp = eng.ts_on and eng.q4_mode and eng.s_chain_plan >= 0;
        if (can_chain_mtp) eng.recordChainMtp40(ms, true);
        if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;

        const draft_v_used: u32 = if (eng.mtp_vocab_cfg > 0 and eng.mtp_vocab_cfg < eng.VOCAB and eng.mtp_hi_misses < 6)
            eng.mtp_vocab_cfg
        else
            eng.VOCAB;
        eng.mtp_last_draft_vocab = draft_v_used;
        if (draft_v_used < eng.VOCAB) eng.mtp_shortlist_drafts += 1 else eng.mtp_full_vocab_drafts += 1;
        var draft_id: u32 = 0;
        if (can_chain_mtp) {
            eng.mtp_chain_calls_cnt += 1;
            if (try eng.checkChainMtp40()) |cid| {
                draft_id = cid;
                eng.mtp_chain_hits_cnt += 1;
                if (st_on) step_timing.mtp_chain_hits += 1;
            } else {
                draft_id = try eng.mtpFinishDraft(ms, true);
            }
        } else {
            draft_id = try eng.mtpFinishDraft(ms, true);
        }
        eng.mtp_pos += 2;
        if (st_on) {
            step_timing.mtp_ns += nowNs() - mt_t0;
            step_timing.mtp_calls += 1;
        }
        return draft_id;
    }

    pub fn mtpAbsorbAndDraft(eng: *VkQwen4Engine, tok0: u32, tok1: u32) !u32 {
        return try eng.mtpRunPairSlots(0, tok0, 1, tok1, true);
    }

    fn mtpRun(eng: *VkQwen4Engine, pre_set: i32, next_tok: u32, do_draft: bool) !u32 {
        const ms = eng.mtp orelse return 0;
        if (eng.mtp_pos >= eng.MAX_CTX) return error.ContextOverflow;
        const st_on = stepTimingOn();
        const mt_t0: u64 = if (st_on and do_draft) nowNs() else 0;
        const raw_e = try eng.ec.lookupEmbCached(&eng.r, next_tok, eng.D * 2, ms.b_emb.ptr[0 .. eng.D * 2]);
        if (raw_e.ptr != ms.b_emb.ptr) @memcpy(ms.b_emb.ptr[0 .. eng.D * 2], raw_e);

        const vk = eng.vk;
        if (c.tf_vk_l0_begin(vk) != 0) return error.VkBeginFailed;
        eng.recordMtpAbsorb(pre_set);

        if (!do_draft) {
            if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;
            eng.mtp_pos += 1;
            return 0;
        }

        const pc_qa: PcQsaAttn = .{ .nq = eng.NQ, .nkv = eng.NKV, .hd = eng.HD, .ntok = eng.mtp_pos + 1, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(eng.HD))) };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_QSA_ATTN, ms.s_qsa_attn, &pc_qa, @sizeOf(PcQsaAttn), eng.NQ, 1, 1);
        const pc_wo: PcQ8 = .{ .n = eng.D, .k = eng.NQ * eng.HD, .out_off = 0, .act = 0, .streams = eng.S };
        c.tf_vk_l0_dispatch(vk, eng.p_gemv, ms.s_wout, &pc_wo, @sizeOf(PcQ8), eng.gemvGrid(eng.D), 1, 1);
        const pc_mn: PcWbNormM2 = .{ .hidden = eng.D, .streams = eng.S, .do_wb = 1, .round_hf = 1, .eps = eng.mc.eps, .inj_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_HC_WB_NORM_M2, ms.s_mlp_wbnorm, &pc_mn, @sizeOf(PcWbNormM2), eng.S, 1, 1);
        const pc_md: PcQ8 = .{ .n = eng.LR, .k = eng.W, .out_off = 0, .act = 1, .streams = eng.S };
        c.tf_vk_l0_dispatch_nb(vk, eng.p_gemv_sn, ms.s_mlp_down, &pc_md, @sizeOf(PcQ8), (eng.LR + 3) / 4, 1, 1);
        const pc_mi: PcBf16M2 = .{ .n = eng.S, .k = eng.W, .act = 2, .streams = eng.S, .y_stride = INJ_STRIDE_B / 2 };
        c.tf_vk_l0_dispatch_nb(vk, c.VK_PIPE_BF16_GEMV_M2, ms.s_mlp_inj, &pc_mi, @sizeOf(PcBf16M2), eng.S, 1, 1);
        c.tf_vk_l0_barrier(vk);
        const pc_mu: PcUpMix = .{ .hidden = eng.D, .streams = eng.S, .k = eng.LR };
        c.tf_vk_l0_dispatch(vk, eng.p_hc_up, ms.s_mlp_up, &pc_mu, @sizeOf(PcUpMix), (eng.D + 3) / 4, 1, 1);
        const pc_rl: PcRouterLogits = .{ .k = eng.D, .experts = eng.NE };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTER_LOGITS, ms.s_router_logits, &pc_rl, @sizeOf(PcRouterLogits), (eng.NE + 2) / 2, 1, 1);
        const pc_tk: PcRouteTopk = .{ .experts = eng.NE, .topk = eng.TK, .norm_k = eng.TOPK_NORM_K, .keep = eng.keepOf(eng.mc.layers) };
        c.tf_vk_l0_dispatch(vk, c.VK_PIPE_ROUTE_TOPK, eng.s_route_topk, &pc_tk, @sizeOf(PcRouteTopk), 1, 1, 1);

        const can_chain_mtp = eng.ts_on and eng.q4_mode and eng.s_chain_plan >= 0;
        if (can_chain_mtp) eng.recordChainMtp40(ms, false);
        if (c.tf_vk_l0_submit_wait(vk) != 0) return error.VkSubmitFailed;

        const draft_v_used: u32 = if (eng.mtp_vocab_cfg > 0 and eng.mtp_vocab_cfg < eng.VOCAB and eng.mtp_hi_misses < 6)
            eng.mtp_vocab_cfg
        else
            eng.VOCAB;
        eng.mtp_last_draft_vocab = draft_v_used;
        if (draft_v_used < eng.VOCAB) eng.mtp_shortlist_drafts += 1 else eng.mtp_full_vocab_drafts += 1;
        var draft_id: u32 = 0;
        if (can_chain_mtp) {
            eng.mtp_chain_calls_cnt += 1;
            if (try eng.checkChainMtp40()) |cid| {
                draft_id = cid;
                eng.mtp_chain_hits_cnt += 1;
                if (st_on) step_timing.mtp_chain_hits += 1;
            } else {
                draft_id = try eng.mtpFinishDraft(ms, false);
            }
        } else {
            draft_id = try eng.mtpFinishDraft(ms, false);
        }
        eng.mtp_pos += 1;
        if (st_on) {
            step_timing.mtp_ns += nowNs() - mt_t0;
            step_timing.mtp_calls += 1;
        }
        return draft_id;
    }

    pub fn mtpAbsorb(eng: *VkQwen4Engine, stream_idx: u32, next_tok: u32) !void {
        const ms = eng.mtp orelse return;
        _ = try eng.mtpRun(mtpPreSet(ms, stream_idx, false), next_tok, false);
    }

    pub fn mtpAbsorbSaved(eng: *VkQwen4Engine, next_tok: u32) !void {
        const ms = eng.mtp orelse return;
        _ = try eng.mtpRun(ms.s_pre_norm_saved, next_tok, false);
    }

    pub fn mtpDraft(eng: *VkQwen4Engine, stream_idx: u32, next_tok: u32) !u32 {
        const ms = eng.mtp orelse return 0;
        return try eng.mtpRun(mtpPreSet(ms, stream_idx, false), next_tok, true);
    }

    /// Chained autoregressive MTP draft from the previous MTP output hidden state (for measuring/running M=3/M=4!).
    /// Restores mtp_pos after drafting if restore_pos is true (non-destructive probe mode).
    pub fn mtpDraftSelf(eng: *VkQwen4Engine, from_t1: bool, next_tok: u32, restore_pos: bool) !u32 {
        const ms = eng.mtp orelse return 0;
        const saved_pos = eng.mtp_pos;
        const tok = try eng.mtpRun(if (from_t1) ms.s_pre_norm_self1 else ms.s_pre_norm_self0, next_tok, true);
        if (restore_pos) eng.mtp_pos = saved_pos;
        return tok;
    }
};
