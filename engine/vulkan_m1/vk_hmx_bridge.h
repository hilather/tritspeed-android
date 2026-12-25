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

/* Close HMX session and free internal scratch ION buffers and shared arena (if any). */
void tf_hmx_shutdown(void);

/* Free internal A/C scratch ION buffers while keeping the CDSP session handle open.
 * Scratch buffers are lazily re-allocated on the next tf_hmx_gemm_q4_bf16 call. */
void tf_hmx_free_scratch(void);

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

/* Multi-threaded variant (n_threads >= 1, bit-identical output to tf_hmx_pack_q4_from_vk). */
void *tf_hmx_pack_q4_from_vk_mt(
    const uint8_t *w_q4,
    const uint16_t *sc_bf16,
    const uint16_t *bi_bf16,
    uint32_t n_out,
    uint32_t k_in,
    uint32_t n_threads
);

/*
 * Pack Q4 HMX weights directly into a caller-provided 4 KB-aligned sub-slice of the shared
 * ION/DMA-BUF arena (zero per-weight rpcmem_alloc; bit-identical to tf_hmx_pack_q4_from_vk).
 * Returns dst_buf on success, or NULL if dst_cap < tf_hmx_q4_bytes(n_out, k_in) or HMX not ready.
 */
void *tf_hmx_pack_q4_into_buf_mt(
    void *dst_buf,
    size_t dst_cap,
    const uint8_t *w_q4,
    const uint16_t *sc_bf16,
    const uint16_t *bi_bf16,
    uint32_t n_out,
    uint32_t k_in,
    uint32_t n_threads
);

/*
 * Shared ION/DMA-BUF arena for Design B ("share one buffer" with Vulkan b_w3):
 * Allocates one contiguous rpcmem DMA-BUF of `total_bytes` (must be 4 KB-aligned and <= 2 GiB - 4 KB)
 * and returns its CPU mapping and DMA-BUF fd (via rpcmem_to_fd). Returns 0 on success.
 */
int tf_hmx_arena_init(size_t total_bytes, void **out_base, int *out_dmabuf_fd);
/* Bind A_fp16 and C_fp16 scratch into sub-slices of the shared arena (frees any separate scratch first). */
int tf_hmx_arena_bind_scratch(void *a_ptr, size_t a_bytes, void *c_ptr, size_t c_bytes);
/* Detach arena-backed A/C scratch before handing the arena to Vulkan b_w3 (does not free the arena). */
void tf_hmx_arena_unbind_scratch(void);
/* Drop diagnostic weight records pointing inside the shared arena (does not free the arena). */
void tf_hmx_arena_clear_weights(void);
/* Issue DMA_BUF_IOCTL_SYNC (start=1 before CPU access, start=0 after CPU access). */
void tf_hmx_arena_sync_cpu(int start);
/* Destroy the shared arena (caller must have freed any imported Vulkan buffer first). */
void tf_hmx_arena_destroy(void);

void tf_hmx_free_weight(void *ptr);

#if defined(TF_HMX_HOST_TEST)
/* Host-test hooks: fail tf_hmx_pack_q4_from_vk_mt() after `limit` successful calls (-1 disables). */
void tf_hmx_test_set_pack_fail_after(int limit);
int tf_hmx_test_active_wrecs(void);
#endif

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

#ifdef __cplusplus
}
#endif

#endif
