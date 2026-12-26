#pragma once
#include <stddef.h>
#include <stdint.h>

enum {
    VK_PIPE_HC_WB_NORM = 0,
    VK_PIPE_Q8_GEMV = 1,
    VK_PIPE_BF16_GEMV = 2,
    VK_PIPE_HC_UP_MIX = 3,
    VK_PIPE_GDN_FRONT = 4,
    VK_PIPE_GDN_RECUR = 5,
    VK_PIPE_WRITEBACK = 6,
    VK_PIPE_ROUTER_ROUTE = 7,
    VK_PIPE_MOE_NVFP4 = 8,
    VK_PIPE_SWIGLU = 9,
    VK_PIPE_SHARED_GUA = 10,
    VK_PIPE_MOE_COMBINE = 11,
    VK_PIPE_QSA_PREP = 12,
    VK_PIPE_QSA_ATTN = 13,
    VK_PIPE_PLE_GATE = 14,
    VK_PIPE_PLE_CONV = 15,
    VK_PIPE_ROUTER_LOGITS = 16,
    VK_PIPE_ROUTE_TOPK = 17,
    VK_PIPE_MOE_GATE_UP_SILU = 18,
    VK_PIPE_ARGMAX_P1 = 19,
    VK_PIPE_ARGMAX_P2 = 20,
    VK_PIPE_Q8_GEMV_SN = 21,
    VK_PIPE_Q8_GEMV_M2 = 22,
    VK_PIPE_Q8_GEMV_SN_M2 = 23,
    VK_PIPE_GDN_FRONT_M2 = 24,
    VK_PIPE_GDN_RECUR_M2 = 25,
    VK_PIPE_PLE_CONV_M2 = 26,
    VK_PIPE_MTP_PRE_NORM = 27,
    VK_PIPE_MTP_ADD_FE = 28,
    VK_PIPE_Q4_GEMV = 29,
    VK_PIPE_Q4_GEMV_SN = 30,
    VK_PIPE_Q4_GEMV_M2 = 31,
    VK_PIPE_Q4_GEMV_SN_M2 = 32,
    VK_PIPE_MOE_GATE_UP_SILU_M2 = 33,
    VK_PIPE_MOE_NVFP4_M2 = 34,
    VK_PIPE_SHARED_GUA_Q4 = 35,
    VK_PIPE_SHARED_GUA_Q4_M2 = 36,
    VK_PIPE_HC_UP_MIX_Q4 = 37,
    VK_PIPE_HC_UP_MIX_Q4_M2 = 38,
    VK_PIPE_ROUTER_LOGITS_M2 = 39,
    VK_PIPE_HC_WB_NORM_M2 = 40,
    VK_PIPE_BF16_GEMV_M2 = 41,
    VK_PIPE_MOE_COMBINE_M2 = 42,
    VK_PIPE_WRITEBACK_M2 = 43,
    VK_PIPE_COPY_U32 = 44,
    VK_PIPE_MOE_GATE_UP_SILU_MB = 45,
    VK_PIPE_MOE_DOWN_MB = 46,
    VK_PIPE_QSA_PREP_MB = 47,
    VK_PIPE_QSA_ATTN_MB = 48,
    VK_PIPE_Q4_GEMV_SN_MB = 49,
    VK_PIPE_BF16_GEMV_MB = 50,
    VK_PIPE_HC_UP_MIX_Q4_MB = 51,
    VK_PIPE_ROUTER_LOGITS_MB = 52,
    VK_PIPE_ROUTE_TOPK_MB = 53,
    VK_PIPE_GDN_FRONT_MB = 54,
    VK_PIPE_GDN_RECUR_MB = 55,
    VK_PIPE_SHARED_GUA_Q4_MB = 56,
    VK_PIPE_DRY_PENALTY = 57,
    VK_PIPE_TS_ROT_BF16 = 58,
    VK_PIPE_TS_ROT_F32 = 59,
    VK_PIPE_TS_GATE_UP_M2 = 60,
    VK_PIPE_TS_DOWN_M2 = 61,
    VK_PIPE_TS_GATE_UP_MB = 62,
    VK_PIPE_TS_DOWN_MB = 63,
    VK_PIPE_GDN_FRONT_SPEC = 64,
    VK_PIPE_GDN_RECUR_SPEC = 65,
    VK_PIPE_PLE_CONV_SPEC = 66,
    VK_PIPE_TS_CHAIN_PLAN_M2 = 67,
    VK_PIPE_HERETIC_ATTN_PROJ = 68,
    VK_PIPE_HERETIC_MOE_COMBINE = 69,
    VK_PIPE_HERETIC_COL_SCALE = 70,
    VK_PIPE_GDN_RECUR_CHUNK16 = 71,
    VK_PIPE_GDN_RECUR_CHUNK32 = 72,
    VK_PIPE_TS_SC_PROJ_M2 = 73,
    VK_PIPE_TS_GATE_UP_M2_SC = 74,
    VK_PIPE_TS_DOWN_M2_SC = 75,
    VK_PIPE_TS_SC_PROJ_MB = 76,
    VK_PIPE_TS_GATE_UP_MB_SC = 77,
    VK_PIPE_TS_DOWN_MB_SC = 78,
    VK_PIPE_TS_QUANT_I8 = 79,
    VK_PIPE_TS_ROT_BF16_Q8 = 80,
    VK_PIPE_TS_ROT_F32_Q8 = 81,
    VK_PIPE_TS_ROT_F32_PAIRS_Q8 = 82,
    VK_PIPE_TS_GATE_UP_IDOT_V2_MB = 83,
    VK_PIPE_TS_DOWN_IDOT_V2_MB = 84,
    VK_PIPE_TS_GATE_UP_IDOT_V2_MB_SC = 85,
    VK_PIPE_TS_DOWN_IDOT_V2_MB_SC = 86,
    VK_PIPE_QSA_ATTN_CHUNK_MB = 87,
    VK_PIPE_Q4_QUANT_BF16_I8 = 88,
    VK_PIPE_Q4_DECODE_S8 = 89,
    VK_PIPE_Q4_COOP_S8_GEMM = 90,
    VK_PIPE_TS_ROT_F32_PAIRS = 91,
    VK_PIPE_TS_ROT_F32_PAIRS_F32_Q8 = 92,
    VK_PIPE_TS_QUANT_I8_PAIRS = 93,
    VK_PIPE_QSA_ATTN_CHUNK_MB_SG64 = 94,
    VK_PIPE_Q4_GEMV_SN64_MB = 95,
    VK_PIPE_QSA_PACK_Q_F16 = 96,
    VK_PIPE_QSA_PACK_KV_F16 = 97,
    VK_PIPE_QSA_ATTN_COOP_F16 = 98,
    VK_PIPE_LORA_A = 99,
    VK_PIPE_LORA_B_ADD = 100,
    VK_PIPE_SHARED_GUA_Q4_LORA = 101,
    VK_PIPE_SHARED_GUA_LORA = 102,
    VK_PIPE_GDN_RECUR_M2_DYN = 103,
    VK_PIPE_LORA_A_PAIR = 104,
    VK_PIPE_SHARED_GUA_Q4_M2_LORA = 105,
    VK_PIPE_Q4_GEMV_M2_LORA = 106,
    VK_PIPE_HC_WB_NORM_M2_LORA = 107,
    VK_PIPE_GDN_RECUR_M2_LORA = 108,
    VK_PIPE_P953_GEMV = 109,
    VK_PIPE_P953_GEMV_SN = 110,
    VK_PIPE_P953_GEMV_M2 = 111,
    VK_PIPE_P953_GEMV_SN_M2 = 112,
    VK_PIPE_P953_GEMV_MB = 113,
    VK_PIPE_HC_UP_MIX_P953 = 114,
    VK_PIPE_HC_UP_MIX_P953_M2 = 115,
    VK_PIPE_HC_UP_MIX_P953_MB = 116,
    VK_PIPE_SHARED_GUA_P953 = 117,
    VK_PIPE_SHARED_GUA_P953_M2 = 118,
    VK_PIPE_SHARED_GUA_P953_MB = 119,
    VK_PIPE_P2731_ROWS = 120,
    VK_PIPE_HC_WB_NORM_ROT = 121,
    VK_PIPE_P953_GEMV_ROT512 = 122,
    VK_PIPE_P953_GEMV_ROT512_M2 = 123,
    VK_PIPE_P953_GEMV_ROT512_MB = 124,
    VK_PIPE_P953_DECODE_S8 = 125,
    VK_PIPE_P953_QUANT_F32_I8 = 126,
    VK_PIPE_SHARED_GUA_P953_LORA = 127,
    VK_PIPE_TS_GATE_UP_M2_BC = 128,
    VK_PIPE_TS_DOWN_M2_BC = 129,
    VK_PIPE_TS_GATE_UP_MB_BC = 130,
    VK_PIPE_TS_DOWN_MB_BC = 131,
    VK_PIPE_TS_GATE_UP_M2_SC_BC = 132,
    VK_PIPE_TS_DOWN_M2_SC_BC = 133,
    VK_PIPE_TS_GATE_UP_MB_SC_BC = 134,
    VK_PIPE_TS_DOWN_MB_SC_BC = 135,
    VK_PIPE_HC_WB_NORM_ROT_LORA = 136,
    VK_PIPE_P953_GEMV_M2_LORA = 137,
    VK_PIPE_SHARED_GUA_P953_M2_LORA = 138,
    VK_PIPE_COUNT = 139
};

typedef struct TfVkSpv {
    const uint32_t *words;
    size_t byte_len;
    uint32_t binding_count;
    uint32_t pc_bytes;
} TfVkSpv;

void *tf_vk_l0_open(const TfVkSpv *pipes, uint32_t pipe_count);
/* Open an ephemeral Vulkan context for self-tests / probes: skips NULL-word pipe slots,
 * skips persistent pipeline cache I/O, and uses smaller 16 MB slabs. */
void *tf_vk_l0_open_ephemeral(const TfVkSpv *pipes, uint32_t pipe_count);
void tf_vk_l0_close(void *ctx);
int tf_vk_l0_has_idot4x8(void *ctx);
int tf_vk_l0_has_coop_s8_body(void *ctx);
int tf_vk_l0_has_sg64(void *ctx);
int tf_vk_l0_has_coop_f16_attn(void *ctx);
int tf_vk_l0_has_dyn_ssbo(void *ctx);
uint64_t tf_vk_l0_min_ssbo_align(void *ctx);
/* Compile a lazy compute pipeline without specialization constants. Returns 0 on success. */
int tf_vk_l0_compile_pipe(void *ctx, uint32_t pipe_id);
/* Compile (or recompile) a lazy compute pipeline with specialization constant_id=0 set to spec_u32. */
int tf_vk_l0_compile_pipe_spec_u32(void *ctx, uint32_t pipe_id, uint32_t spec_u32);
/* Persist any newly compiled (lazy) pipelines into TF_VK_PIPELINE_CACHE_DIR and emit VK_PIPE_LAZY_TIMING.
 * Returns 1 if an updated cache file was written, 0 otherwise. */
int tf_vk_l0_flush_pipe_cache(void *ctx);

/* Allocate a persistently mapped HOST_VISIBLE|HOST_COHERENT storage buffer. Returns handle >= 0 or -1. */
int32_t tf_vk_l0_alloc(void *ctx, size_t bytes, void **out_mapped);
/* Allocate a storage buffer preferring HOST_CACHED memory for fast CPU readback (e.g. b_logits SHA-256).
 * Falls back to tf_vk_l0_alloc if no HOST_CACHED type is exposed. */
int32_t tf_vk_l0_alloc_cached(void *ctx, size_t bytes, void **out_mapped, int *out_cached, int *out_coherent);
/* Invalidate CPU cache lines for a non-coherent HOST_CACHED buffer before host reads (no-op if coherent). */
void tf_vk_l0_invalidate_buf(void *ctx, int32_t buf_id);

/* Allocate and write a descriptor set once at init. Returns set_id >= 0 or -1. */
int32_t tf_vk_l0_make_set(void *ctx, uint32_t pipe_id, const int32_t *buf_ids, uint32_t count);
int32_t tf_vk_l0_make_set_ranged(void *ctx, uint32_t pipe_id, const int32_t *buf_ids,
                                 const uint64_t *offsets, const uint64_t *ranges, uint32_t count);

int tf_vk_l0_begin(void *ctx);
int tf_vk_l0_begin_aux(void *ctx);
int tf_vk_l0_submit_aux(void *ctx);
int tf_vk_l0_begin_aux2(void *ctx);
int tf_vk_l0_submit_aux2(void *ctx);
void tf_vk_l0_dispatch(void *ctx, uint32_t pipe_id, int32_t set_id,
                       const void *pc, uint32_t pc_bytes,
                       uint32_t gx, uint32_t gy, uint32_t gz);
void tf_vk_l0_dispatch_nb(void *ctx, uint32_t pipe_id, int32_t set_id,
                          const void *pc, uint32_t pc_bytes,
                          uint32_t gx, uint32_t gy, uint32_t gz);
void tf_vk_l0_dispatch_dyn(void *ctx, uint32_t pipe_id, int32_t set_id,
                           const uint32_t *dyn_offsets, uint32_t dyn_count,
                           const void *pc, uint32_t pc_bytes,
                           uint32_t gx, uint32_t gy, uint32_t gz);
void tf_vk_l0_dispatch_dyn_nb(void *ctx, uint32_t pipe_id, int32_t set_id,
                              const uint32_t *dyn_offsets, uint32_t dyn_count,
                              const void *pc, uint32_t pc_bytes,
                              uint32_t gx, uint32_t gy, uint32_t gz);
void tf_vk_l0_dispatch_ind_nb(void *ctx, uint32_t pipe_id, int32_t set_id,
                              const void *pc, uint32_t pc_bytes,
                              int32_t ind_buf_id, uint64_t ind_off);
void tf_vk_l0_dispatch_ind(void *ctx, uint32_t pipe_id, int32_t set_id,
                           const void *pc, uint32_t pc_bytes,
                           int32_t ind_buf_id, uint64_t ind_off);
void tf_vk_l0_barrier(void *ctx);
void tf_vk_l0_barrier_ind(void *ctx);
int tf_vk_l0_submit_wait(void *ctx);
int tf_vk_l0_submit_async(void *ctx);
int tf_vk_l0_wait(void *ctx);
/* Double-buffered explicit ring-slot command buffer API (slot 0 or 1) for pipelined split-submit:
 * allows pre-recording chunk k+1 into slot (1-s) while chunk k executes on the GPU in slot s. */
int tf_vk_l0_begin_slot(void *ctx, uint32_t slot);
int tf_vk_l0_end_slot(void *ctx, uint32_t slot);
int tf_vk_l0_submit_slot_async(void *ctx, uint32_t slot);
int tf_vk_l0_wait_slot(void *ctx, uint32_t slot);
/* Deferred-harvest wait/harvest split: lets pipelined split-submit submit slot (1-s) immediately
 * after fence completion, hiding vkGetQueryPoolResults behind the next chunk's GPU execution. */
int tf_vk_l0_wait_slot_no_harvest(void *ctx, uint32_t slot);
void tf_vk_l0_harvest_slot(void *ctx, uint32_t slot);
void tf_vk_l0_discard_slot(void *ctx, uint32_t slot);
int tf_vk_l0_rec_begin(void *ctx, uint32_t slot);
int tf_vk_l0_rec_end(void *ctx);
int tf_vk_l0_submit_static_wait(void *ctx, uint32_t slot);
void tf_vk_l0_ts_reset(void *ctx, uint32_t count);
void tf_vk_l0_ts(void *ctx, uint32_t idx);
int tf_vk_l0_ts_read(void *ctx, uint32_t count, double *out_ms);
typedef struct TfVkHostTiming {
    uint64_t begin_ns;
    uint64_t rec_ns;
    uint64_t end_ns;
    uint64_t submit_ns;
    uint64_t wait_ns;
    uint64_t aux_ns;
    uint64_t submits;
    uint64_t aux_submits;
    uint64_t set_binds_skipped;
    /* GPU hardware timestamp split (populated when TF_VK_GPU_TIMING=1 or TF_VK_KERNEL_PROF=1|2). */
    uint64_t gpu_busy_ns;
    uint64_t gpu_idle_step_ns;
    uint64_t gpu_idle_all_ns;
    uint64_t gpu_wait_oh_ns;
    uint64_t gpu_submits_timed;
    uint64_t aux2_submits;
    uint64_t gpu_aux_busy_ns;
    uint64_t gpu_aux2_busy_ns;
    uint64_t gpu_main_busy_ns;
} TfVkHostTiming;

typedef struct TfVkDiag {
    uint64_t late_pipe_compiles;
    uint64_t slot_race_guards;
    uint64_t ts_anomalies;
    uint64_t step_main_gpu_ns;
} TfVkDiag;

int tf_vk_l0_host_timing_enabled(void *ctx);
void tf_vk_l0_host_timing_reset(void *ctx);
void tf_vk_l0_host_timing_get(void *ctx, TfVkHostTiming *out);
void tf_vk_l0_diag_get(void *ctx, TfVkDiag *out);
void tf_vk_l0_diag_mark_decode(void *ctx);
int tf_vk_l0_gpu_timing_enabled(void *ctx);
void tf_vk_l0_gpu_timing_step_mark(void *ctx);
int tf_vk_l0_kprof_enabled(void *ctx);
void tf_vk_l0_kprof_set_names(void *ctx, const char *const *names, uint32_t count);
void tf_vk_l0_kprof_reset(void *ctx);
void tf_vk_l0_kprof_dump(void *ctx, const char *tag, uint64_t units);
int tf_vk_pin_big_core(int role);
int tf_vk_cpu_tier_sample(int *out_cpu, int *out_is_prime);
int tf_vk_thermal_status(void);
uint32_t tf_vk_gpu_cur_khz(void);
void tf_vk_install_sigusr1_noop(void);
uint32_t tf_vk_sigusr1_count(void);
