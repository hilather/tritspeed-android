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

/* Total ION weight bytes currently packed via tf_hmx_pack_q4_* (excludes freed weights). */
size_t tf_hmx_packed_bytes(void);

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

/*
 * Pack `count` vertically stacked Q4 matrices (each with ns[i] % 64 == 0 and shared k_in % 512 == 0)
 * into a single contiguous HMX weight buffer of shape [sum(ns) x k_in].
 */
void *tf_hmx_pack_q4_concat_from_vk(
    const uint8_t *const *w_q4s,
    const uint16_t *const *sc_bf16s,
    const uint16_t *const *bi_bf16s,
    const uint32_t *ns,
    uint32_t count,
    uint32_t k_in
);

void tf_hmx_free_weight(void *ptr);

/*
 * Allocate a page-aligned rpcmem ION buffer suitable for zero-copy sharing with Vulkan via DMA-BUF.
 * On success returns mapped pointer and writes DMA-BUF fd into *out_fd (>= 0).
 * Free with tf_hmx_free_shared_buf() AFTER destroying any Vulkan buffer that imported the fd.
 */
void *tf_hmx_alloc_shared_buf(size_t bytes, int *out_fd);
void tf_hmx_free_shared_buf(void *ptr);

/* Profiling counters for HMX bridge (reset per chunk, read at end of chunk). */
void tf_hmx_prof_reset(void);
void tf_hmx_prof_read(
    uint64_t *cvt_in_ns,
    uint64_t *rpc_ns,
    uint64_t *cvt_out_ns,
    uint32_t *calls,
    uint32_t *zc_calls
);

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

/*
 * Execute 1..3 BF16 Q4 GEMMs sharing the same A_bf16 and C_bf16 in one FastRPC call
 * (single hmx_lock4 + single VTCM A interleave across all ops). Falls back cleanly to
 * sequential tf_hmx_gemm_q4_bf16 calls if op-list RPC or zero-copy is unavailable.
 */
int tf_hmx_gemm_q4_bf16_list(
    const uint16_t *A_bf16,
    uint32_t a_row_stride_elems,
    const void *const *B_q4_rpcmems,
    const uint32_t *Ns,
    const uint32_t *c_col_offsets,
    uint32_t n_ops,
    uint16_t *C_bf16,
    uint32_t c_row_stride_elems,
    uint32_t M,
    uint32_t K
);

#ifdef __cplusplus
}
#endif

#endif
