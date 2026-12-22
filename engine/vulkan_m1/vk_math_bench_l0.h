#ifndef VK_MATH_BENCH_L0_H
#define VK_MATH_BENCH_L0_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t subgroup_size;
    uint32_t max_shm_bytes;
    uint32_t has_f16;
    uint32_t has_i8;
    uint32_t has_i16;
    uint32_t has_s8;
    uint32_t has_s16;
    uint32_t has_idot;
    uint32_t has_idot_signed;
    uint32_t has_idot_mixed;
    uint32_t has_idot_scalar8;
    uint32_t has_vk_mem_model;
    uint32_t coop_stages;
    uint32_t has_coop_s8_64x16x32;
    uint32_t has_coop_s8_64x32x32;
    uint32_t has_coop_s8_64x64x32;
    uint32_t has_coop_f16_64x16x16;
    uint32_t has_coop_f16_64x32x16;
} MbCaps;

void *mb_l0_open(MbCaps *caps_out);
void mb_l0_close(void *ctx);
int32_t mb_l0_create_pipe(void *ctx, const uint32_t *words, size_t byte_len, uint32_t binding_count, uint32_t pc_bytes);
int32_t mb_l0_create_pipe_sg(void *ctx, const uint32_t *words, size_t byte_len, uint32_t binding_count, uint32_t pc_bytes, uint32_t req_sg_size);
int32_t mb_l0_alloc(void *ctx, size_t bytes, void **out_mapped);
int32_t mb_l0_make_set(void *ctx, int32_t pipe_id, const int32_t *buf_ids, uint32_t count);
int mb_l0_begin(void *ctx);
void mb_l0_dispatch(void *ctx, int32_t pipe_id, int32_t set_id, const void *pc, uint32_t pc_bytes, uint32_t gx, uint32_t gy, uint32_t gz);
void mb_l0_dispatch_nb(void *ctx, int32_t pipe_id, int32_t set_id, const void *pc, uint32_t pc_bytes, uint32_t gx, uint32_t gy, uint32_t gz);
void mb_l0_barrier(void *ctx);
int mb_l0_submit_wait(void *ctx);
void mb_l0_ts_reset(void *ctx, uint32_t count);
void mb_l0_ts(void *ctx, uint32_t idx);
int mb_l0_ts_read(void *ctx, uint32_t count, double *out_ms);

#endif
