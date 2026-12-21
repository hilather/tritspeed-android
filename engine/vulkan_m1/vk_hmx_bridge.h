#ifndef TF_VK_HMX_BRIDGE_H
#define TF_VK_HMX_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Initialize Hexagon v81 CDSP HMX session via dlopen("libcdsprpc.so").
 * Returns 0 on success (HMX ready), non-zero if unavailable (safe fallback to Vulkan).
 */
int tf_hmx_init(void);

/* Returns 1 if HMX session is active, 0 otherwise. */
int tf_hmx_ready(void);

/* Close HMX session and free internal scratch ION buffers. */
void tf_hmx_shutdown(void);

/* Byte size required for a Q4 HMX weight matrix of shape [N_out x K_in] (K%512==0, N%64==0). */
size_t tf_hmx_q4_bytes(uint32_t n_out, uint32_t k_in);

/*
 * Allocate ION rpcmem buffer and repack vk_engine loadQ4Chunked weights:
 *   w_q4: [n_out, k_in/2] packed uint4 (lo nibble = even k, hi nibble = odd k)
 *   sc_bf16: [n_out, k_in/64] bf16 group-64 scales
 *   bi_bf16: [n_out, k_in/64] bf16 group-64 biases
 * Returns rpcmem pointer (free with tf_hmx_free_weight), or NULL on error.
 */
void *tf_hmx_pack_q4_from_vk(
    const uint8_t *w_q4,
    const uint16_t *sc_bf16,
    const uint16_t *bi_bf16,
    uint32_t n_out,
    uint32_t k_in
);

void tf_hmx_free_weight(void *ptr);

/*
 * Compute C_bf16[M x N_out] = A_bf16[M x K_in] @ W_q4^T on Hexagon v81 HMX.
 * Supports any 1 <= M <= 128, K_in % 512 == 0, N_out % 64 == 0.
 * out_stride_elems: row stride of C_bf16 in uint16 elements (>= N_out).
 * out_col_offset: column offset inside each row of C_bf16 (e.g. for packing Q/K/V or QKV/Z).
 * Returns 0 on success, non-zero on error.
 */
int tf_hmx_gemm_q4_bf16(
    const uint16_t *A_bf16,
    uint32_t a_row_stride_elems,
    const void *B_q4_rpcmem,
    uint16_t *C_bf16,
    uint32_t c_row_stride_elems,
    uint32_t c_col_offset,
    uint32_t M,
    uint32_t K,
    uint32_t N
);

/* Piece 2: reusable ION staging buffers + Hexagon v81 CDSP method 3 (gemm_ts_int8). */
void *tf_hmx_alloc_staging(size_t bytes, int *out_is_rpcmem);
void tf_hmx_free_staging(void *ptr, int is_rpcmem);
int tf_hmx_gemm_ts_int8(
    const int8_t *A_i8_rpcmem,
    const float *A_sc_rpcmem,
    uint32_t n_scales,
    const uint8_t *B_ptq_rpcmem,
    size_t b_ptq_bytes,
    float *C_f32_rpcmem,
    uint32_t M,
    uint32_t K,
    uint32_t N,
    uint32_t planes,
    uint32_t grain,
    uint32_t pass_mode
);

/* PR D: Method 6 single-call batched fused-expert NPU INT8 execution. */
int tf_hmx_gemm_ts_int8_batch(
    const uint16_t *X_bf16_rpcmem,
    uint32_t n_tok,
    const uint8_t *signs_in_mid_rpcmem,
    uint32_t signs_bytes,
    const int32_t *tok_idx_rpcmem,
    uint32_t total_rows,
    const int32_t *desc_rpcmem,
    uint32_t n_experts,
    const uint8_t *B_ptq_all_rpcmem,
    size_t b_ptq_all_bytes,
    uint16_t *Y_bf16_rpcmem,
    int32_t *out_stats_rpcmem,
    uint32_t D,
    uint32_t MI,
    uint32_t rot_in,
    uint32_t rot_mid,
    uint32_t grain,
    uint32_t flags
);

#ifdef __cplusplus
}
#endif

#endif
