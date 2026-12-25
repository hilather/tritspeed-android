/*
 * Standalone Hexagon v81 CDSP microbenchmark for ternary HVX vlut32 vs Q4-HMX.
 *
 * Compares 4 methods on real MoE expert shapes (gate_up 1024x2048, down 2048x512,
 * ptq1_0 plane-1 trits) across M in {1, 2, 16, 64, 256}:
 *   (a)  bench_q4_hmx           : today's NPU path (Q4 crouton -> FP16 -> HMX FP16)
 *   (b)  bench_vlut32_fp16_hmx  : vlut32 3-trit -> exact bitwise FP16 VTCM -> HMX FP16
 *   (b2) bench_vlut32_int8_vrmpy: vlut32 3-trit -> INT8 VTCM -> HVX vrmpy (int32 acc)
 *   (c)  bench_hvx_lut_gemv     : HVX-only T-MAN-style vlut32 LUT GEMV (int16 acc, |x|<=127, K_blk=128<=256)
 *
 * Clean-room compatible (NPU_CLEANROOM_KIT=1): uses only the exact HAP/QuRT headers
 * and symbols proven in hmx_prefill_dsp.c, plus Hexagon architectural upcycle (c15:14)
 * for zero-dependency cycle timing and zero __hexagon_* runtime helper symbols.
 *
 * Prior art credited:
 *   - MIT HMX FP16 tile matmul & HVX interleave/deinterleave kernels from llama.cpp
 *     ggml-hexagon (hmx_mit_kernels.h).
 *   - Table-lookup 1.58-bit HVX GEMV pattern (precomputed activation LUT in VTCM +
 *     HVX vector LUT + int16 accumulation) inspired by Microsoft T-MAN (T-MAC, MIT).
 */

#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>

#ifdef NPU_CLEANROOM_KIT
#include "AEEStdDef.h"
#include "AEEStdErr.h"
#include "tf_hap.h"
#include "tf_qurt.h"
#else
#include "AEEStdDef.h"
#include "HAP_power.h"
#include "HAP_compute_res.h"
#include "qurt_thread.h"
#include "qurt_futex.h"
#include "qurt_hvx.h"
#endif

#include <hexagon_types.h>
#include <hexagon_protos.h>
#include "hvx_hexagon_protos.h"
#include "hmx_mit_kernels.h"

#define HVX_LUT_BENCH_DSP_ONLY 1
#include "hvx_lut_bench_common.h"

/* ---- Prototypes matching hvx_lut_bench.idl / hvx_lut_bench_skel.c ---- */
int hvx_lut_bench_open_session(int *lock_api_used, int *vtcm_bytes, int *n_workers, int *selftest_mask);
int hvx_lut_bench_bench_q4_hmx(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_q4, int B_q4Len,
    unsigned short *C_fp16, int C_fp16Len,
    int M, int K, int N, int iters,
    int *pcyc_lo, int *pcyc_hi
);
int hvx_lut_bench_bench_vlut32_fp16_hmx(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_t3_fp16, int B_t3_fp16Len,
    unsigned short *C_fp16, int C_fp16Len,
    int M, int K, int N, int iters,
    int *pcyc_lo, int *pcyc_hi
);
int hvx_lut_bench_bench_vlut32_int8_vrmpy(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_t3_int8, int B_t3_int8Len,
    unsigned short *C_fp16, int C_fp16Len,
    int M, int K, int N, int iters,
    int *pcyc_lo, int *pcyc_hi
);
int hvx_lut_bench_bench_hvx_lut_gemv(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_lut, int B_lutLen,
    unsigned short *C_fp16, int C_fp16Len,
    int M, int K, int N, int iters,
    int *pcyc_lo, int *pcyc_hi
);
int hvx_lut_bench_close_session(void);

#define VTCM_6MB   (6U * 1024U * 1024U)
#define VTCM_4MB   (4U * 1024U * 1024U)
#define VTCM_2MB   (2U * 1024U * 1024U)
#define N_WORKERS  3U
#define WORKER_STACK_BYTES (16U * 1024U)
#define SPIN_ITERS 6000U
#define MAX_BENCH_M 256U
#define MAX_BENCH_K 2048U
#define MAX_BENCH_KBLK (MAX_BENCH_K / HLB_PTQ1_QK) /* 16 */

typedef enum {
    LOCK_NONE   = 0,
    LOCK_LEGACY = 1,
    LOCK_3      = 2,
    LOCK_4      = 3
} lock_kind_t;

static int g_pstate = 0;
static uint32_t g_ctx_id = 0;
static uint8_t *g_vtcm = NULL;
static uint32_t g_vtcm_size = 0;
static lock_kind_t g_lkind = LOCK_NONE;
static int g_selftest_mask = 0;

/* Persistent weight-slot cursor so consecutive calls/iters stream L2+SLC-cold weight banks. */
static const void *g_slot_last_ptr = NULL;
static uint32_t g_slot_last_cnt = 0U;
static uint32_t g_slot_cursor = 0U;

static inline uint32_t count_slots_divfree(size_t total_bytes, size_t slot_bytes) {
    uint32_t n = 1U;
    size_t acc = slot_bytes;
    while (total_bytes - acc >= slot_bytes && n < 1024U) {
        acc += slot_bytes;
        n++;
    }
    return n;
}

static inline uint32_t next_slot_index(const void *b_ptr, uint32_t n_slots) {
    if (n_slots <= 1U) return 0U;
    if (b_ptr != g_slot_last_ptr || n_slots != g_slot_last_cnt) {
        g_slot_last_ptr = b_ptr;
        g_slot_last_cnt = n_slots;
        g_slot_cursor = 0U;
    }
    uint32_t cur = g_slot_cursor;
    g_slot_cursor++;
    if (g_slot_cursor >= n_slots) g_slot_cursor = 0U;
    return cur;
}

/* Static 128-byte aligned vlut32 3-trit decode tables (replicated 4x per 32-bit word). */
static uint8_t g_lut_t0[128] __attribute__((aligned(128)));
static uint8_t g_lut_t1[128] __attribute__((aligned(128)));
static uint8_t g_lut_t2[128] __attribute__((aligned(128)));

/* Architectural 64-bit user processor cycle counter (c15:14, zero external symbols). */
static inline uint64_t read_upcycle(void) {
    uint64_t cyc;
    asm volatile("%0 = upcycle" : "=r"(cyc) :: "memory");
    return cyc;
}

static inline void hex_l2fetch_block(const void *p, uint32_t width, uint32_t height) {
    const uint64_t ctrl = Q6_P_combine_RR(width, Q6_R_combine_RlRl(width, height));
    Q6_l2fetch_AP((void *)p, ctrl);
}

static inline void hex_l2fetch_rows(const void *p, uint32_t row_bytes, uint32_t nrows) {
    const uint8_t *cur = (const uint8_t *)p;
    while (nrows > 0U) {
        uint32_t h = nrows > 255U ? 255U : nrows;
        hex_l2fetch_block(cur, row_bytes, h);
        cur += (size_t)h * row_bytes;
        nrows -= h;
    }
}

/* Convert two contiguous 32-lane FP32 vectors (rows 0..31, rows 32..63) -> 64 contiguous FP16s. */
static inline HVX_Vector hvx_sf_pair_to_hf(HVX_Vector v_lo_sf, HVX_Vector v_hi_sf) {
#if defined(__HVX_ARCH__) && __HVX_ARCH__ >= 81
    HVX_Vector q_lo = Q6_Vqf32_equals_Vsf(v_lo_sf);
    HVX_Vector q_hi = Q6_Vqf32_equals_Vsf(v_hi_sf);
#else
    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector q_lo = Q6_Vqf32_vadd_VsfVsf(v_lo_sf, v_zero);
    HVX_Vector q_hi = Q6_Vqf32_vadd_VsfVsf(v_hi_sf, v_zero);
#endif
    HVX_VectorPair d = Q6_W_vdeal_VVR(q_hi, q_lo, -4);
    return Q6_Vhf_equals_Wqf32(d);
}

/* ---- Method (a): Today's Q4 -> FP16 dequant (identical to hmx_prefill_dsp.c) ---- */
static inline void hvx_dequant_q4_tile_split(
    uint8_t * restrict vtcm_b0,
    uint8_t * restrict vtcm_b1,
    const uint8_t * restrict src_q4
) {
    const HVX_Vector * restrict src = (const HVX_Vector *)src_q4;
    const HVX_Vector v_mask0f = Q6_V_vsplat_R(0x0F0F0F0F);
    for (int h = 0; h < 2; h++) {
        HVX_Vector * restrict dst = (HVX_Vector *)(h == 0 ? vtcm_b0 : vtcm_b1);
        for (int g = 0; g < 8; g++) {
            HVX_Vector v_sc = *src++;
            HVX_Vector v_bi = *src++;
            for (int q = 0; q < 8; q += 2) {
                HVX_Vector vp0 = src[0];
                HVX_Vector vp1 = src[1];
                src += 2;
                HVX_VectorPair w01_a = Q6_Wuh_vunpack_Vub(Q6_V_vand_VV(vp0, v_mask0f));
                HVX_VectorPair w23_a = Q6_Wuh_vunpack_Vub(Q6_Vub_vlsr_VubR(vp0, 4));
                HVX_VectorPair w01_b = Q6_Wuh_vunpack_Vub(Q6_V_vand_VV(vp1, v_mask0f));
                HVX_VectorPair w23_b = Q6_Wuh_vunpack_Vub(Q6_Vub_vlsr_VubR(vp1, 4));
                HVX_Vector f0 = Q6_Vhf_equals_Vh(Q6_V_lo_W(w01_a));
                HVX_Vector f1 = Q6_Vhf_equals_Vh(Q6_V_hi_W(w01_a));
                HVX_Vector f2 = Q6_Vhf_equals_Vh(Q6_V_lo_W(w23_a));
                HVX_Vector f3 = Q6_Vhf_equals_Vh(Q6_V_hi_W(w23_a));
                HVX_Vector f4 = Q6_Vhf_equals_Vh(Q6_V_lo_W(w01_b));
                HVX_Vector f5 = Q6_Vhf_equals_Vh(Q6_V_hi_W(w01_b));
                HVX_Vector f6 = Q6_Vhf_equals_Vh(Q6_V_lo_W(w23_b));
                HVX_Vector f7 = Q6_Vhf_equals_Vh(Q6_V_hi_W(w23_b));
                dst[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f0, v_sc), v_bi));
                dst[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f1, v_sc), v_bi));
                dst[2] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f2, v_sc), v_bi));
                dst[3] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f3, v_sc), v_bi));
                dst[4] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f4, v_sc), v_bi));
                dst[5] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f5, v_sc), v_bi));
                dst[6] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f6, v_sc), v_bi));
                dst[7] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f7, v_sc), v_bi));
                dst += 8;
            }
        }
    }
}

/*
 * ---- Method (b): Exact bitwise vlut32 3-trit -> FP16 HMX VTCM tile dequant ----
 * Zero FP/QFloat multiplier ops: uses 1-cycle CVI_VA vcmp + vmux to select {+sc, 0, -sc}
 * bit-identically (exact even for subnormal FP16 scales) in ~2.0 VLIW packets/output vec.
 */
static inline HVX_Vector hvx_trit_h_to_fp16_vmux(
    HVX_Vector v_th,
    HVX_Vector v_sc_pos,
    HVX_Vector v_sc_neg,
    HVX_Vector v_zero
) {
    HVX_VectorPred q_pos = Q6_Q_vcmp_gt_VhVh(v_th, v_zero);
    HVX_VectorPred q_neg = Q6_Q_vcmp_gt_VhVh(v_zero, v_th);
    HVX_Vector out = Q6_V_vmux_QVV(q_pos, v_sc_pos, v_zero);
    return Q6_V_vmux_QVV(q_neg, v_sc_neg, out);
}

static inline void hvx_dequant_t3_fp16_tile_split(
    uint8_t * restrict vtcm_b0,
    uint8_t * restrict vtcm_b1,
    const uint8_t * restrict src_t3
) {
    const HVX_Vector * restrict src = (const HVX_Vector *)src_t3;
    const HVX_Vector v_lut0 = *(const HVX_Vector *)g_lut_t0;
    const HVX_Vector v_lut1 = *(const HVX_Vector *)g_lut_t1;
    const HVX_Vector v_lut2 = *(const HVX_Vector *)g_lut_t2;
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_sign = Q6_V_vsplat_R(0x80008000U);

    for (int h = 0; h < 2; h++) {
        HVX_Vector * restrict dst = (HVX_Vector *)(h == 0 ? vtcm_b0 : vtcm_b1);
        for (int g = 0; g < 4; g++) {
            HVX_Vector v_sc_pos = *src++;
            HVX_Vector v_sc_neg = Q6_V_vxor_VV(v_sc_pos, v_sign);

            /* 10 full 3-trit code vectors -> 60 FP16 output vectors */
            for (int s = 0; s < 10; s++) {
                HVX_Vector vc = *src++;
                HVX_Vector t0 = Q6_Vb_vlut32_VbVbI(vc, v_lut0, 0);
                HVX_Vector t1 = Q6_Vb_vlut32_VbVbI(vc, v_lut1, 0);
                HVX_Vector t2 = Q6_Vb_vlut32_VbVbI(vc, v_lut2, 0);
                HVX_VectorPair w0 = Q6_Wh_vunpack_Vb(t0);
                HVX_VectorPair w1 = Q6_Wh_vunpack_Vb(t1);
                HVX_VectorPair w2 = Q6_Wh_vunpack_Vb(t2);
                dst[0] = hvx_trit_h_to_fp16_vmux(Q6_V_lo_W(w0), v_sc_pos, v_sc_neg, v_zero);
                dst[1] = hvx_trit_h_to_fp16_vmux(Q6_V_hi_W(w0), v_sc_pos, v_sc_neg, v_zero);
                dst[2] = hvx_trit_h_to_fp16_vmux(Q6_V_lo_W(w1), v_sc_pos, v_sc_neg, v_zero);
                dst[3] = hvx_trit_h_to_fp16_vmux(Q6_V_hi_W(w1), v_sc_pos, v_sc_neg, v_zero);
                dst[4] = hvx_trit_h_to_fp16_vmux(Q6_V_lo_W(w2), v_sc_pos, v_sc_neg, v_zero);
                dst[5] = hvx_trit_h_to_fp16_vmux(Q6_V_hi_W(w2), v_sc_pos, v_sc_neg, v_zero);
                dst += 6;
            }
            /* Final 2-trit tail vector -> 4 FP16 output vectors (64 total per 128-K group) */
            {
                HVX_Vector vc = *src++;
                HVX_Vector t0 = Q6_Vb_vlut32_VbVbI(vc, v_lut0, 0);
                HVX_Vector t1 = Q6_Vb_vlut32_VbVbI(vc, v_lut1, 0);
                HVX_VectorPair w0 = Q6_Wh_vunpack_Vb(t0);
                HVX_VectorPair w1 = Q6_Wh_vunpack_Vb(t1);
                dst[0] = hvx_trit_h_to_fp16_vmux(Q6_V_lo_W(w0), v_sc_pos, v_sc_neg, v_zero);
                dst[1] = hvx_trit_h_to_fp16_vmux(Q6_V_hi_W(w0), v_sc_pos, v_sc_neg, v_zero);
                dst[2] = hvx_trit_h_to_fp16_vmux(Q6_V_lo_W(w1), v_sc_pos, v_sc_neg, v_zero);
                dst[3] = hvx_trit_h_to_fp16_vmux(Q6_V_hi_W(w1), v_sc_pos, v_sc_neg, v_zero);
                dst += 4;
            }
        }
    }
}

/* ---- Lock-free persistent 3-worker HVX pool (main thread exclusively owns HMX) ---- */
typedef enum {
    JOB_NONE             = 0,
    JOB_PACK_A           = 1,
    JOB_DEQUANT_Q4_3     = 2,
    JOB_DEQUANT_Q4_4     = 3,
    JOB_DEQUANT_T3_3     = 4,
    JOB_DEQUANT_T3_4     = 5,
    JOB_QUANT_ACT_I8     = 6,
    JOB_VRMPY_INT8       = 7,
    JOB_BUILD_ACT_LUT    = 8,
    JOB_LUT_GEMV_M1      = 9,
    JOB_LUT_GEMV_M2      = 10,
    JOB_QUIT             = 11
} job_kind_t;

typedef struct {
    _Atomic uint32_t seq __attribute__((aligned(128)));
    _Atomic uint32_t done_cnt __attribute__((aligned(128)));
    _Atomic uint32_t sleeping __attribute__((aligned(128)));
    uint32_t kind;
    uint32_t n_workers_active;

    /* Common dims */
    uint32_t M, K, N;
    uint32_t n_mtiles, n_ktiles, n_kblk;

    /* JOB_PACK_A */
    uint8_t *vtcm_a_all;
    const __fp16 *a_in;

    /* JOB_DEQUANT_Q4 / JOB_DEQUANT_T3 */
    uint8_t *vtcm_b0;
    uint8_t *vtcm_b1;
    const uint8_t *b_stripe;

    /* JOB_QUANT_ACT_I8 / JOB_VRMPY_INT8 */
    const uint16_t *a_u16;
    const uint8_t *b_t3_i8;
    uint16_t *c_u16;
    int8_t *vtcm_q_act;     /* [M][K] packed 128B per K-block */
    float *vtcm_s_act;      /* [M][n_kblk] */
    uint8_t *vtcm_i8_tiles; /* 4 threads x 4 KB */
    uint8_t *vtcm_facc;     /* 4 threads x (2 * M * 128 B) */

    /* JOB_BUILD_ACT_LUT / JOB_LUT_GEMV */
    const uint8_t *b_lut;
    uint32_t m_base;
    uint32_t m_pair_cnt;    /* 1 or 2 */
    uint8_t *vtcm_lut_lo;   /* [2][n_kblk][43][128] */
    uint8_t *vtcm_lut_hi;   /* [2][n_kblk][43][128] */
    float *vtcm_lut_s;      /* [2][n_kblk] */
} pool_state_t;

static pool_state_t g_pool __attribute__((aligned(128)));
static uint8_t g_worker_stacks[N_WORKERS][WORKER_STACK_BYTES] __attribute__((aligned(128)));
static qurt_thread_t g_workers[N_WORKERS];
static uint32_t g_n_workers = 0;

static inline void pack_a_slice(uint32_t tid, uint32_t n_threads) {
    uint32_t nm = g_pool.n_mtiles;
    uint32_t nk = g_pool.n_ktiles;
    uint32_t idx = 0;
    uint32_t next_mine = tid;
    const size_t a_tile_bytes = (size_t)HLB_HMX_TILE_M * HLB_K_TILE * sizeof(__fp16);
    for (uint32_t mi = 0; mi < nm; mi++) {
        uint32_t row0 = mi * HLB_HMX_TILE_M;
        for (uint32_t kti = 0; kti < nk; kti++, idx++) {
            if (idx == next_mine) {
                uint8_t *dst_a = g_pool.vtcm_a_all + (size_t)idx * a_tile_bytes;
                hmx_mit_interleave_act_32x512_direct(dst_a, g_pool.a_in, g_pool.M, g_pool.K, row0, kti * HLB_K_TILE);
                next_mine += n_threads;
            }
        }
    }
}

static inline void dequant_q4_slice(uint32_t tid, uint32_t n_threads) {
    uint32_t nk = g_pool.n_ktiles;
    for (uint32_t kti = tid; kti < nk; kti += n_threads) {
        if (kti + n_threads < nk) {
            hex_l2fetch_block(g_pool.b_stripe + (size_t)(kti + n_threads) * HLB_Q4_TILE_BYTES, 2560U, 8U);
        }
        hvx_dequant_q4_tile_split(
            g_pool.vtcm_b0 + (size_t)kti * 32768U,
            g_pool.vtcm_b1 + (size_t)kti * 32768U,
            g_pool.b_stripe + (size_t)kti * HLB_Q4_TILE_BYTES
        );
    }
}

static inline void dequant_t3_slice(uint32_t tid, uint32_t n_threads) {
    uint32_t nk = g_pool.n_ktiles;
    for (uint32_t kti = tid; kti < nk; kti += n_threads) {
        if (kti + n_threads < nk) {
            hex_l2fetch_block(g_pool.b_stripe + (size_t)(kti + n_threads) * HLB_T3_FP16_TILE_BYTES, 1536U, 8U);
        }
        hvx_dequant_t3_fp16_tile_split(
            g_pool.vtcm_b0 + (size_t)kti * 32768U,
            g_pool.vtcm_b1 + (size_t)kti * 32768U,
            g_pool.b_stripe + (size_t)kti * HLB_T3_FP16_TILE_BYTES
        );
    }
}

/* Parallel activation quantization for Method (b2): |q_x| <= 127 strictly. */
static inline void quant_act_i8_slice(uint32_t tid, uint32_t n_threads) {
    uint32_t M = g_pool.M;
    uint32_t K = g_pool.K;
    uint32_t n_kblk = g_pool.n_kblk;
    uint32_t total = M * n_kblk;
    uint32_t m = 0U, kb = 0U;
    uint32_t idx = 0U;
    uint32_t next_mine = tid;
    for (m = 0U; m < M; m++) {
        for (kb = 0U; kb < n_kblk; kb++, idx++) {
            if (idx == next_mine) {
                int8_t qtmp[129];
                float sx = hlb_quant_act128_sym127(
                    g_pool.a_u16 + (size_t)m * K + (size_t)kb * HLB_PTQ1_QK,
                    qtmp
                );
                memcpy(g_pool.vtcm_q_act + ((size_t)m * n_kblk + kb) * HLB_PTQ1_QK, qtmp, HLB_PTQ1_QK);
                g_pool.vtcm_s_act[(size_t)m * n_kblk + kb] = sx;
                next_mine += n_threads;
                if (next_mine >= total) return;
            }
        }
    }
}

/*
 * Method (b2) worker: vlut32 3-trit -> 4 KB INT8 VTCM tile -> HVX vrmpy across all M tokens.
 * Processes pairs of 32-row tiles (64 output rows) so every C_fp16 store is 128B aligned.
 */
static inline void vrmpy_int8_slice(uint32_t tid, uint32_t n_threads) {
    const uint32_t M = g_pool.M;
    const uint32_t N = g_pool.N;
    const uint32_t n_kblk = g_pool.n_kblk;
    const uint32_t n_npairs = N >> 6; /* N / 64 */
    const uint32_t n_vec_stride = N >> 6; /* 64 fp16 elems = 1 HVX vector per row */

    const HVX_Vector v_lut0 = *(const HVX_Vector *)g_lut_t0;
    const HVX_Vector v_lut1 = *(const HVX_Vector *)g_lut_t1;
    const HVX_Vector v_lut2 = *(const HVX_Vector *)g_lut_t2;
    const HVX_Vector v_zero = Q6_V_vzero();

    HVX_Vector * restrict vtcm_w = (HVX_Vector *)(g_pool.vtcm_i8_tiles + (size_t)tid * 4096U);
    /* Each thread holds 2 * M FP32 vectors (even 32 rows + odd 32 rows) in VTCM. */
    HVX_Vector * restrict facc_even = (HVX_Vector *)(g_pool.vtcm_facc + (size_t)tid * (2U * MAX_BENCH_M * 128U));
    HVX_Vector * restrict facc_odd  = facc_even + MAX_BENCH_M;

    for (uint32_t np = tid; np < n_npairs; np += n_threads) {
        for (uint32_t m = 0U; m < M; m++) {
            facc_even[m] = v_zero;
            facc_odd[m]  = v_zero;
        }

        for (uint32_t half = 0U; half < 2U; half++) {
            uint32_t nt = 2U * np + half;
            HVX_Vector * restrict facc = (half == 0U) ? facc_even : facc_odd;

            for (uint32_t kb = 0U; kb < n_kblk; kb++) {
                const uint8_t *blk = g_pool.b_t3_i8 + ((size_t)nt * n_kblk + kb) * HLB_T3_INT8_BLK_BYTES;
                if (kb + 1U < n_kblk) {
                    hex_l2fetch_block(blk + HLB_T3_INT8_BLK_BYTES, HLB_T3_INT8_BLK_BYTES, 1U);
                }
                const HVX_Vector * restrict src = (const HVX_Vector *)blk;
                HVX_Vector v_d_sf = *src++; /* 32 FP32 weight scales */

                /* Step 1: vlut32 dequant 11 code vectors straight into 32 INT8 VTCM vectors (4 KB) */
                for (int s = 0; s < 10; s++) {
                    HVX_Vector vc = *src++;
                    vtcm_w[3 * s + 0] = Q6_Vb_vlut32_VbVbI(vc, v_lut0, 0);
                    vtcm_w[3 * s + 1] = Q6_Vb_vlut32_VbVbI(vc, v_lut1, 0);
                    vtcm_w[3 * s + 2] = Q6_Vb_vlut32_VbVbI(vc, v_lut2, 0);
                }
                {
                    HVX_Vector vc = *src++;
                    vtcm_w[30] = Q6_Vb_vlut32_VbVbI(vc, v_lut0, 0);
                    vtcm_w[31] = Q6_Vb_vlut32_VbVbI(vc, v_lut1, 0);
                }

                /* Step 2: HVX vrmpy across all M tokens (4-way token tiling reuses vtcm_w 4x!) */
                uint32_t m = 0U;
                for (; m + 4U <= M; m += 4U) {
                    const uint32_t *x0 = (const uint32_t *)(g_pool.vtcm_q_act + ((size_t)(m + 0U) * n_kblk + kb) * HLB_PTQ1_QK);
                    const uint32_t *x1 = (const uint32_t *)(g_pool.vtcm_q_act + ((size_t)(m + 1U) * n_kblk + kb) * HLB_PTQ1_QK);
                    const uint32_t *x2 = (const uint32_t *)(g_pool.vtcm_q_act + ((size_t)(m + 2U) * n_kblk + kb) * HLB_PTQ1_QK);
                    const uint32_t *x3 = (const uint32_t *)(g_pool.vtcm_q_act + ((size_t)(m + 3U) * n_kblk + kb) * HLB_PTQ1_QK);

                    HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
                    for (uint32_t k4 = 0U; k4 < 32U; k4++) {
                        HVX_Vector vw = vtcm_w[k4];
                        a0 = Q6_Vw_vrmpyacc_VwVbVb(a0, vw, Q6_V_vsplat_R((int32_t)x0[k4]));
                        a1 = Q6_Vw_vrmpyacc_VwVbVb(a1, vw, Q6_V_vsplat_R((int32_t)x1[k4]));
                        a2 = Q6_Vw_vrmpyacc_VwVbVb(a2, vw, Q6_V_vsplat_R((int32_t)x2[k4]));
                        a3 = Q6_Vw_vrmpyacc_VwVbVb(a3, vw, Q6_V_vsplat_R((int32_t)x3[k4]));
                    }
                    HVX_Vector accs[4] = { a0, a1, a2, a3 };
                    for (uint32_t t = 0U; t < 4U; t++) {
                        union { float f; int32_t i; } sx;
                        sx.f = g_pool.vtcm_s_act[(size_t)(m + t) * n_kblk + kb];
                        HVX_Vector v_sc_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_d_sf, Q6_V_vsplat_R(sx.i)));
                        HVX_Vector prod_qf = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(accs[t]), v_sc_sf);
                        facc[m + t] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(prod_qf, facc[m + t]));
                    }
                }
                for (; m < M; m++) {
                    const uint32_t *xm = (const uint32_t *)(g_pool.vtcm_q_act + ((size_t)m * n_kblk + kb) * HLB_PTQ1_QK);
                    HVX_Vector a0 = v_zero;
                    for (uint32_t k4 = 0U; k4 < 32U; k4++) {
                        a0 = Q6_Vw_vrmpyacc_VwVbVb(a0, vtcm_w[k4], Q6_V_vsplat_R((int32_t)xm[k4]));
                    }
                    union { float f; int32_t i; } sx;
                    sx.f = g_pool.vtcm_s_act[(size_t)m * n_kblk + kb];
                    HVX_Vector v_sc_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_d_sf, Q6_V_vsplat_R(sx.i)));
                    HVX_Vector prod_qf = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a0), v_sc_sf);
                    facc[m] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(prod_qf, facc[m]));
                }
            }
        }

        /* Store 64 contiguous FP16 outputs (128B aligned) for every token m */
        HVX_Vector * restrict c_base = (HVX_Vector *)g_pool.c_u16;
        for (uint32_t m = 0U; m < M; m++) {
            c_base[(size_t)m * n_vec_stride + np] = hvx_sf_pair_to_hf(facc_even[m], facc_odd[m]);
        }
    }
}

/* Parallel activation LUT construction for Method (c) (up to 2 tokens at a time). */
static inline void build_act_lut_slice(uint32_t tid, uint32_t n_threads) {
    const uint32_t K = g_pool.K;
    const uint32_t n_kblk = g_pool.n_kblk;
    const uint32_t m_base = g_pool.m_base;
    const uint32_t n_tok = g_pool.m_pair_cnt;
    const size_t tok_lut_bytes = (size_t)n_kblk * HLB_LUT_GROUPS_PER_128 * 128U;

    uint32_t idx = 0U;
    uint32_t next_mine = tid;
    for (uint32_t ti = 0U; ti < n_tok; ti++) {
        uint32_t m = m_base + ti;
        for (uint32_t kb = 0U; kb < n_kblk; kb++, idx++) {
            if (idx == next_mine) {
                int8_t q[129];
                float sx = hlb_quant_act128_sym127(
                    g_pool.a_u16 + (size_t)m * K + (size_t)kb * HLB_PTQ1_QK,
                    q
                );
                g_pool.vtcm_lut_s[ti * MAX_BENCH_KBLK + kb] = sx;
                uint8_t *dst_lo = g_pool.vtcm_lut_lo + (size_t)ti * tok_lut_bytes + (size_t)kb * HLB_LUT_GROUPS_PER_128 * 128U;
                uint8_t *dst_hi = g_pool.vtcm_lut_hi + (size_t)ti * tok_lut_bytes + (size_t)kb * HLB_LUT_GROUPS_PER_128 * 128U;
                for (uint32_t g = 0U; g < HLB_LUT_GROUPS_PER_128; g++) {
                    hlb_build_act3_lut(q[3U * g + 0U], q[3U * g + 1U], q[3U * g + 2U], dst_lo + g * 128U, dst_hi + g * 128U);
                }
                next_mine += n_threads;
            }
        }
    }
}

/*
 * Method (c) single-token worker (M=1 or odd tail):
 * HVX-only vlut32 LO+HI + vshuff(-1) + int16 accumulation across 128 output rows in parallel.
 * Guaranteed overflow-free: |q_x| <= 127 and K_blk = 128 <= 256 -> |acc_i16| <= 16,256 <= 32,767.
 */
static inline void lut_gemv_m1_slice(uint32_t tid, uint32_t n_threads) {
    const uint32_t N = g_pool.N;
    const uint32_t n_kblk = g_pool.n_kblk;
    const uint32_t n_ntiles = N >> 7; /* N / 128 */
    const uint32_t m0 = g_pool.m_base;
    const uint32_t n_vec_stride = N >> 6;
    const HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t nt = tid; nt < n_ntiles; nt += n_threads) {
        HVX_Vector f0 = v_zero, f1 = v_zero, f2 = v_zero, f3 = v_zero;

        for (uint32_t kb = 0U; kb < n_kblk; kb++) {
            const uint8_t *blk = g_pool.b_lut + ((size_t)nt * n_kblk + kb) * HLB_LUT_BLK_BYTES;
            if (kb + 1U < n_kblk) {
                hex_l2fetch_block(blk + HLB_LUT_BLK_BYTES, 128U, HLB_LUT_BLK_VECS);
            }
            const HVX_Vector * restrict scales = (const HVX_Vector *)blk;
            const HVX_Vector * restrict codes  = (const HVX_Vector *)(blk + 512U);
            const HVX_Vector * restrict llo    = (const HVX_Vector *)(g_pool.vtcm_lut_lo + (size_t)kb * HLB_LUT_GROUPS_PER_128 * 128U);
            const HVX_Vector * restrict lhi    = (const HVX_Vector *)(g_pool.vtcm_lut_hi + (size_t)kb * HLB_LUT_GROUPS_PER_128 * 128U);

            HVX_Vector acc0 = v_zero; /* 64 x int16 (rows 0..63) */
            HVX_Vector acc1 = v_zero; /* 64 x int16 (rows 64..127) */
            for (uint32_t g = 0U; g < HLB_LUT_GROUPS_PER_128; g++) {
                HVX_Vector vc = codes[g];
                HVX_Vector vlo = Q6_Vb_vlut32_VbVbI(vc, llo[g], 0);
                HVX_Vector vhi = Q6_Vb_vlut32_VbVbI(vc, lhi[g], 0);
                HVX_VectorPair vp = Q6_W_vshuff_VVR(vhi, vlo, -1);
                acc0 = Q6_Vh_vadd_VhVh(acc0, Q6_V_lo_W(vp));
                acc1 = Q6_Vh_vadd_VhVh(acc1, Q6_V_hi_W(vp));
            }

            union { float f; int32_t i; } sx;
            sx.f = g_pool.vtcm_lut_s[kb];
            HVX_Vector v_sx = Q6_V_vsplat_R(sx.i);

            HVX_VectorPair w01 = Q6_Ww_vunpack_Vh(acc0);
            HVX_VectorPair w23 = Q6_Ww_vunpack_Vh(acc1);

            HVX_Vector sc0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(scales[0], v_sx));
            HVX_Vector sc1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(scales[1], v_sx));
            HVX_Vector sc2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(scales[2], v_sx));
            HVX_Vector sc3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(scales[3], v_sx));

            f0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(w01)), sc0), f0));
            f1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(w01)), sc1), f1));
            f2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(w23)), sc2), f2));
            f3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(w23)), sc3), f3));
        }

        HVX_Vector * restrict c_row = (HVX_Vector *)g_pool.c_u16 + (size_t)m0 * n_vec_stride + (size_t)nt * 2U;
        c_row[0] = hvx_sf_pair_to_hf(f0, f1);
        c_row[1] = hvx_sf_pair_to_hf(f2, f3);
    }
}

/*
 * Method (c) token-pair worker (M >= 2, e.g. MTP decode M=2 or prefill M=16,64,256):
 * Shares every 128-byte weight code vector across 2 tokens simultaneously (2x less weight DRAM).
 */
static inline void lut_gemv_m2_slice(uint32_t tid, uint32_t n_threads) {
    const uint32_t N = g_pool.N;
    const uint32_t n_kblk = g_pool.n_kblk;
    const uint32_t n_ntiles = N >> 7;
    const uint32_t m0 = g_pool.m_base;
    const uint32_t n_vec_stride = N >> 6;
    const size_t tok_lut_bytes = (size_t)n_kblk * HLB_LUT_GROUPS_PER_128 * 128U;
    const HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t nt = tid; nt < n_ntiles; nt += n_threads) {
        HVX_Vector fa0 = v_zero, fa1 = v_zero, fa2 = v_zero, fa3 = v_zero;
        HVX_Vector fb0 = v_zero, fb1 = v_zero, fb2 = v_zero, fb3 = v_zero;

        for (uint32_t kb = 0U; kb < n_kblk; kb++) {
            const uint8_t *blk = g_pool.b_lut + ((size_t)nt * n_kblk + kb) * HLB_LUT_BLK_BYTES;
            if (kb + 1U < n_kblk) {
                hex_l2fetch_block(blk + HLB_LUT_BLK_BYTES, 128U, HLB_LUT_BLK_VECS);
            }
            const HVX_Vector * restrict scales = (const HVX_Vector *)blk;
            const HVX_Vector * restrict codes  = (const HVX_Vector *)(blk + 512U);
            const size_t kb_off = (size_t)kb * HLB_LUT_GROUPS_PER_128 * 128U;
            const HVX_Vector * restrict llo_a  = (const HVX_Vector *)(g_pool.vtcm_lut_lo + kb_off);
            const HVX_Vector * restrict lhi_a  = (const HVX_Vector *)(g_pool.vtcm_lut_hi + kb_off);
            const HVX_Vector * restrict llo_b  = (const HVX_Vector *)(g_pool.vtcm_lut_lo + tok_lut_bytes + kb_off);
            const HVX_Vector * restrict lhi_b  = (const HVX_Vector *)(g_pool.vtcm_lut_hi + tok_lut_bytes + kb_off);

            HVX_Vector a0 = v_zero, a1 = v_zero;
            HVX_Vector b0 = v_zero, b1 = v_zero;
            for (uint32_t g = 0U; g < HLB_LUT_GROUPS_PER_128; g++) {
                HVX_Vector vc = codes[g];

                HVX_Vector vlo_a = Q6_Vb_vlut32_VbVbI(vc, llo_a[g], 0);
                HVX_Vector vhi_a = Q6_Vb_vlut32_VbVbI(vc, lhi_a[g], 0);
                HVX_VectorPair vpa = Q6_W_vshuff_VVR(vhi_a, vlo_a, -1);
                a0 = Q6_Vh_vadd_VhVh(a0, Q6_V_lo_W(vpa));
                a1 = Q6_Vh_vadd_VhVh(a1, Q6_V_hi_W(vpa));

                HVX_Vector vlo_b = Q6_Vb_vlut32_VbVbI(vc, llo_b[g], 0);
                HVX_Vector vhi_b = Q6_Vb_vlut32_VbVbI(vc, lhi_b[g], 0);
                HVX_VectorPair vpb = Q6_W_vshuff_VVR(vhi_b, vlo_b, -1);
                b0 = Q6_Vh_vadd_VhVh(b0, Q6_V_lo_W(vpb));
                b1 = Q6_Vh_vadd_VhVh(b1, Q6_V_hi_W(vpb));
            }

            HVX_Vector d0 = scales[0], d1 = scales[1], d2 = scales[2], d3 = scales[3];
            {
                union { float f; int32_t i; } sxa;
                sxa.f = g_pool.vtcm_lut_s[kb];
                HVX_Vector vsx = Q6_V_vsplat_R(sxa.i);
                HVX_VectorPair w01 = Q6_Ww_vunpack_Vh(a0);
                HVX_VectorPair w23 = Q6_Ww_vunpack_Vh(a1);
                fa0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(w01)), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(d0, vsx))), fa0));
                fa1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(w01)), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(d1, vsx))), fa1));
                fa2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(w23)), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(d2, vsx))), fa2));
                fa3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(w23)), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(d3, vsx))), fa3));
            }
            {
                union { float f; int32_t i; } sxb;
                sxb.f = g_pool.vtcm_lut_s[MAX_BENCH_KBLK + kb];
                HVX_Vector vsx = Q6_V_vsplat_R(sxb.i);
                HVX_VectorPair w01 = Q6_Ww_vunpack_Vh(b0);
                HVX_VectorPair w23 = Q6_Ww_vunpack_Vh(b1);
                fb0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(w01)), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(d0, vsx))), fb0));
                fb1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(w01)), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(d1, vsx))), fb1));
                fb2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(w23)), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(d2, vsx))), fb2));
                fb3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(w23)), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(d3, vsx))), fb3));
            }
        }

        HVX_Vector * restrict ca = (HVX_Vector *)g_pool.c_u16 + (size_t)(m0 + 0U) * n_vec_stride + (size_t)nt * 2U;
        HVX_Vector * restrict cb = (HVX_Vector *)g_pool.c_u16 + (size_t)(m0 + 1U) * n_vec_stride + (size_t)nt * 2U;
        ca[0] = hvx_sf_pair_to_hf(fa0, fa1);
        ca[1] = hvx_sf_pair_to_hf(fa2, fa3);
        cb[0] = hvx_sf_pair_to_hf(fb0, fb1);
        cb[1] = hvx_sf_pair_to_hf(fb2, fb3);
    }
}

static void hvx_worker_entry(void *arg) {
    uint32_t wid = (uint32_t)(uintptr_t)arg;
    uint32_t last_seq = 0;
    for (;;) {
        uint32_t cur = atomic_load_explicit(&g_pool.seq, memory_order_acquire);
        if (cur == last_seq) {
            uint32_t spins = SPIN_ITERS;
            while (spins--) {
                cur = atomic_load_explicit(&g_pool.seq, memory_order_acquire);
                if (cur != last_seq) break;
                asm volatile("pause(#16)" ::: "memory");
            }
            if (cur == last_seq) {
                qurt_hvx_unlock();
                atomic_fetch_add_explicit(&g_pool.sleeping, 1U, memory_order_seq_cst);
                cur = atomic_load_explicit(&g_pool.seq, memory_order_seq_cst);
                if (cur == last_seq) {
                    qurt_futex_wait((void *)&g_pool.seq, (int)last_seq);
                }
                atomic_fetch_sub_explicit(&g_pool.sleeping, 1U, memory_order_seq_cst);
                continue;
            }
        }
        last_seq = cur;
        uint32_t kind = g_pool.kind;
        if (kind == JOB_QUIT) break;
        switch (kind) {
            case JOB_PACK_A:        pack_a_slice(wid + 1U, g_pool.n_workers_active + 1U); break;
            case JOB_DEQUANT_Q4_3:  dequant_q4_slice(wid, g_pool.n_workers_active); break;
            case JOB_DEQUANT_Q4_4:  dequant_q4_slice(wid + 1U, g_pool.n_workers_active + 1U); break;
            case JOB_DEQUANT_T3_3:  dequant_t3_slice(wid, g_pool.n_workers_active); break;
            case JOB_DEQUANT_T3_4:  dequant_t3_slice(wid + 1U, g_pool.n_workers_active + 1U); break;
            case JOB_QUANT_ACT_I8:  quant_act_i8_slice(wid + 1U, g_pool.n_workers_active + 1U); break;
            case JOB_VRMPY_INT8:    vrmpy_int8_slice(wid + 1U, g_pool.n_workers_active + 1U); break;
            case JOB_BUILD_ACT_LUT: build_act_lut_slice(wid + 1U, g_pool.n_workers_active + 1U); break;
            case JOB_LUT_GEMV_M1:   lut_gemv_m1_slice(wid + 1U, g_pool.n_workers_active + 1U); break;
            case JOB_LUT_GEMV_M2:   lut_gemv_m2_slice(wid + 1U, g_pool.n_workers_active + 1U); break;
            default: break;
        }
        atomic_fetch_add_explicit(&g_pool.done_cnt, 1U, memory_order_release);
    }
    qurt_hvx_unlock();
}

static void pool_start(void) {
    if (g_n_workers > 0) return;
    memset(&g_pool, 0, sizeof(g_pool));
    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    if (prio < 1) prio = 1;
    if (prio > 254) prio = 254;
    for (uint32_t i = 0; i < N_WORKERS; i++) {
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_stack_addr(&attr, g_worker_stacks[i]);
        qurt_thread_attr_set_stack_size(&attr, WORKER_STACK_BYTES);
        qurt_thread_attr_set_priority(&attr, prio);
        if (qurt_thread_create(&g_workers[i], &attr, hvx_worker_entry, (void *)(uintptr_t)i) != 0) {
            break;
        }
        g_n_workers++;
    }
}

static void pool_stop(void) {
    if (g_n_workers == 0) return;
    g_pool.kind = JOB_QUIT;
    atomic_fetch_add_explicit(&g_pool.seq, 1U, memory_order_seq_cst);
    qurt_futex_wake((void *)&g_pool.seq, (int)g_n_workers);
    for (uint32_t i = 0; i < g_n_workers; i++) {
        int st = 0;
        qurt_thread_join(g_workers[i], &st);
    }
    g_n_workers = 0;
}

static inline void pool_kick(uint32_t kind) {
    g_pool.kind = kind;
    g_pool.n_workers_active = g_n_workers;
    atomic_store_explicit(&g_pool.done_cnt, 0U, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_pool.seq, 1U, memory_order_seq_cst);
    if (atomic_load_explicit(&g_pool.sleeping, memory_order_seq_cst) > 0U) {
        qurt_futex_wake((void *)&g_pool.seq, (int)g_n_workers);
    }
}

static inline void pool_wait(void) {
    uint32_t expect = g_pool.n_workers_active;
    while (atomic_load_explicit(&g_pool.done_cnt, memory_order_acquire) < expect) {
        asm volatile("pause(#16)" ::: "memory");
    }
}

static void init_static_3trit_tables(void) {
    /* Division-free build of g_lut_t0/t1/t2 at even byte offsets 2*idx (HVX 128B vlut32 Iu3=0). */
    uint16_t *h0 = (uint16_t *)g_lut_t0;
    uint16_t *h1 = (uint16_t *)g_lut_t1;
    uint16_t *h2 = (uint16_t *)g_lut_t2;
    uint32_t idx = 0U;
    for (int t2 = -1; t2 <= 1; t2++) {
        for (int t1 = -1; t1 <= 1; t1++) {
            for (int t0 = -1; t0 <= 1; t0++) {
                h0[idx] = (uint16_t)(uint8_t)(int8_t)t0;
                h1[idx] = (uint16_t)(uint8_t)(int8_t)t1;
                h2[idx] = (uint16_t)(uint8_t)(int8_t)t2;
                idx++;
            }
        }
    }
    for (; idx < 64U; idx++) {
        h0[idx] = 0U;
        h1[idx] = 0U;
        h2[idx] = 0U;
    }
}

/*
 * On-silicon hardware self-test run once inside open_session (takes < 5 us).
 * Verifies every HVX instruction assumption on the target Hexagon DSP.
 */
static int run_dsp_selftest(uint8_t *vtcm_scratch) {
    int mask = 0;
    uint8_t *buf_idx = vtcm_scratch;
    uint8_t *buf_out = vtcm_scratch + 128U;
    uint8_t *buf_lo  = vtcm_scratch + 256U;
    uint8_t *buf_hi  = vtcm_scratch + 384U;
    uint8_t *buf_aux = vtcm_scratch + 512U;

    /* Independent division-free ground-truth (t0, t1, t2) for codes 0..26. */
    int8_t ref_t0[27], ref_t1[27], ref_t2[27];
    {
        uint32_t idx = 0U;
        for (int t2 = -1; t2 <= 1; t2++) {
            for (int t1 = -1; t1 <= 1; t1++) {
                for (int t0 = -1; t0 <= 1; t0++) {
                    ref_t0[idx] = (int8_t)t0;
                    ref_t1[idx] = (int8_t)t1;
                    ref_t2[idx] = (int8_t)t2;
                    idx++;
                }
            }
        }
    }

    /* 1. vlut32 across all 128 lanes and all 27 3-trit codes */
    {
        uint32_t c = 0U;
        for (uint32_t i = 0U; i < 128U; i++) {
            buf_idx[i] = (uint8_t)c;
            c++;
            if (c == 27U) c = 0U;
        }
        HVX_Vector vi = *(const HVX_Vector *)buf_idx;
        HVX_Vector o0 = Q6_Vb_vlut32_VbVbI(vi, *(const HVX_Vector *)g_lut_t0, 0);
        HVX_Vector o1 = Q6_Vb_vlut32_VbVbI(vi, *(const HVX_Vector *)g_lut_t1, 0);
        HVX_Vector o2 = Q6_Vb_vlut32_VbVbI(vi, *(const HVX_Vector *)g_lut_t2, 0);
        *(HVX_Vector *)buf_out = o0;
        *(HVX_Vector *)buf_lo  = o1;
        *(HVX_Vector *)buf_hi  = o2;
        bool ok = true;
        for (uint32_t i = 0U; i < 128U; i++) {
            uint32_t code = buf_idx[i];
            if ((int8_t)buf_out[i] != ref_t0[code] ||
                (int8_t)buf_lo[i]  != ref_t1[code] ||
                (int8_t)buf_hi[i]  != ref_t2[code]) {
                ok = false;
                break;
            }
        }
        if (ok) mask |= (int)HLB_SELFTEST_VLUT32;
    }

    /* 2. Split-byte vlut32 + vshuff(-1) -> exact int16 partial sums [-381..+381] */
    {
        hlb_build_act3_lut(127, -127, 127, buf_lo, buf_hi);
        HVX_Vector vi = *(const HVX_Vector *)buf_idx;
        HVX_Vector vlo = Q6_Vb_vlut32_VbVbI(vi, *(const HVX_Vector *)buf_lo, 0);
        HVX_Vector vhi = Q6_Vb_vlut32_VbVbI(vi, *(const HVX_Vector *)buf_hi, 0);
        HVX_VectorPair vp = Q6_W_vshuff_VVR(vhi, vlo, -1);
        *(HVX_Vector *)buf_out = Q6_V_lo_W(vp);
        *(HVX_Vector *)buf_aux = Q6_V_hi_W(vp);
        const int16_t *r_lo = (const int16_t *)buf_out;
        const int16_t *r_hi = (const int16_t *)buf_aux;
        bool ok = true;
        for (uint32_t i = 0U; i < 128U; i++) {
            uint32_t code = buf_idx[i];
            int16_t want = (int16_t)((int32_t)ref_t0[code] * 127 +
                                     (int32_t)ref_t1[code] * (-127) +
                                     (int32_t)ref_t2[code] * 127);
            int16_t got = (i < 64U) ? r_lo[i] : r_hi[i - 64U];
            if (got != want) {
                ok = false;
                break;
            }
        }
        if (ok) mask |= (int)HLB_SELFTEST_VSHUFF_I16;
    }

    /* 3. Bitwise FP16 vmux dequant exactness (including subnormal scale 0x0001 and negative scale) */
    {
        uint16_t *sc = (uint16_t *)buf_lo;
        for (uint32_t i = 0U; i < 64U; i++) {
            sc[i] = (i == 0U) ? 0x0001U : ((i & 1U) ? 0xBC00U : 0x3C00U); /* subnormal, -1.0, +1.0 */
        }
        HVX_Vector v_sc_pos = *(const HVX_Vector *)buf_lo;
        HVX_Vector v_sc_neg = Q6_V_vxor_VV(v_sc_pos, Q6_V_vsplat_R(0x80008000U));
        HVX_Vector v_t = Q6_Vb_vlut32_VbVbI(*(const HVX_Vector *)buf_idx, *(const HVX_Vector *)g_lut_t0, 0);
        HVX_VectorPair w = Q6_Wh_vunpack_Vb(v_t);
        HVX_Vector out0 = hvx_trit_h_to_fp16_vmux(Q6_V_lo_W(w), v_sc_pos, v_sc_neg, Q6_V_vzero());
        *(HVX_Vector *)buf_out = out0;
        const uint16_t *got = (const uint16_t *)buf_out;
        bool ok = true;
        for (uint32_t i = 0U; i < 64U; i++) {
            int8_t t = ref_t0[buf_idx[i]];
            uint16_t want = (t > 0) ? sc[i] : ((t < 0) ? (uint16_t)(sc[i] ^ 0x8000U) : 0U);
            if (got[i] != want) {
                ok = false;
                break;
            }
        }
        if (ok) mask |= (int)HLB_SELFTEST_FP16_VMUX;
    }

    /* 4. Contiguous 64-lane FP32 -> FP16 conversion (vdeal -4 + Q6_Vhf_equals_Wqf32) */
    {
        float *f_lo = (float *)buf_lo;
        float *f_hi = (float *)buf_hi;
        for (uint32_t i = 0U; i < 32U; i++) {
            f_lo[i] = (float)(int)(i) - 16.0f;
            f_hi[i] = (float)(int)(i + 32U) - 16.0f;
        }
        HVX_Vector vh = hvx_sf_pair_to_hf(*(const HVX_Vector *)buf_lo, *(const HVX_Vector *)buf_hi);
        *(HVX_Vector *)buf_out = vh;
        const uint16_t *got = (const uint16_t *)buf_out;
        bool ok = true;
        for (uint32_t i = 0U; i < 64U; i++) {
            uint16_t want = hlb_f32_to_fp16((float)(int)i - 16.0f);
            if (got[i] != want) {
                ok = false;
                break;
            }
        }
        if (ok) mask |= (int)HLB_SELFTEST_SF_TO_HF;
    }

    /* 5. Signed HVX vrmpy (int8 x int8 -> int32) */
    {
        int8_t *w = (int8_t *)buf_lo;
        for (uint32_t r = 0U; r < 32U; r++) {
            w[4U * r + 0U] = (r & 1U) ? 1 : -1;
            w[4U * r + 1U] = 0;
            w[4U * r + 2U] = 1;
            w[4U * r + 3U] = -1;
        }
        int8_t x4[4] = { 10, 20, -30, 40 };
        int32_t xw;
        memcpy(&xw, x4, 4U);
        HVX_Vector acc = Q6_Vw_vrmpyacc_VwVbVb(Q6_V_vzero(), *(const HVX_Vector *)buf_lo, Q6_V_vsplat_R(xw));
        *(HVX_Vector *)buf_out = acc;
        const int32_t *got = (const int32_t *)buf_out;
        bool ok = true;
        for (uint32_t r = 0U; r < 32U; r++) {
            int32_t want = ((r & 1U) ? 10 : -10) + 0 + (-30) + (-40);
            if (got[r] != want) {
                ok = false;
                break;
            }
        }
        if (ok) mask |= (int)HLB_SELFTEST_VRMPY;
    }

    /* 6. Architectural upcycle monotonic tick check */
    {
        uint64_t t0 = read_upcycle();
        asm volatile("pause(#16)" ::: "memory");
        uint64_t t1 = read_upcycle();
        if (t1 > t0) mask |= (int)HLB_SELFTEST_UPCYCLE;
    }

    return mask;
}

static lock_kind_t pick_lock_api(void) {
    unsigned int cap = 0;
    if (HAP_compute_res_query_capability(HAP_COMPUTE_RES_PREEMPTION_CAPABILITY, &cap) != AEE_SUCCESS)
        return LOCK_LEGACY;
    if (cap & HAP_COMPUTE_RES_HMX_LOCK4) return LOCK_4;
    if (cap & HAP_COMPUTE_RES_AUTONOMOUS_PREEMPTION) return LOCK_3;
    return LOCK_LEGACY;
}

static void power_up_turbo(void) {
    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable = TRUE;
    req.dcvs_v3.dcvs_enable = TRUE;
    req.dcvs_v3.dcvs_option = HAP_DCVS_V2_PERFORMANCE_MODE;
    req.dcvs_v3.set_bus_params = TRUE;
    req.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_DISABLE;
    req.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_core_params = TRUE;
    req.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_DISABLE;
    req.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_sleep_disable = FALSE;
    req.dcvs_v3.sleep_disable = FALSE;
    req.dcvs_v3.set_latency = TRUE;
    req.dcvs_v3.latency = 100;
    HAP_power_set((void *)&g_pstate, &req);

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HVX;
    req.hvx.power_up = TRUE;
    HAP_power_set((void *)&g_pstate, &req);

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HMX;
    req.hmx.power_up = TRUE;
    HAP_power_set((void *)&g_pstate, &req);
}

int hvx_lut_bench_open_session(int *lock_api_used, int *vtcm_bytes, int *n_workers, int *selftest_mask) {
    if (!lock_api_used || !vtcm_bytes || !n_workers || !selftest_mask) return AEE_EBADPARM;
    *lock_api_used = 0;
    *vtcm_bytes = 0;
    *n_workers = 0;
    *selftest_mask = 0;
    if (g_ctx_id != 0 && g_vtcm != NULL) {
        *lock_api_used = (int)g_lkind;
        *vtcm_bytes = (int)g_vtcm_size;
        *n_workers = (int)g_n_workers;
        *selftest_mask = g_selftest_mask;
        return AEE_SUCCESS;
    }

    init_static_3trit_tables();
    power_up_turbo();
    g_lkind = pick_lock_api();

    static const struct { uint32_t bytes; unsigned char single_page; } reqs[5] = {
        { VTCM_6MB, 1 },
        { VTCM_6MB, 0 },
        { VTCM_4MB, 1 },
        { VTCM_4MB, 0 },
        { VTCM_2MB, 1 },
    };
    for (int i = 0; i < 5; i++) {
        compute_res_attr_t res_info;
        int rc = HAP_compute_res_attr_init(&res_info);
        if (rc != AEE_SUCCESS) return rc;
        rc = HAP_compute_res_attr_set_vtcm_param(&res_info, reqs[i].bytes, reqs[i].single_page);
        if (rc != AEE_SUCCESS) continue;
        if (g_lkind == LOCK_LEGACY) {
            rc = HAP_compute_res_attr_set_hmx_param(&res_info, 1);
            if (rc != AEE_SUCCESS) return rc;
        }
        g_ctx_id = HAP_compute_res_acquire(&res_info, 100000);
        if (g_ctx_id != 0) {
            g_vtcm = (uint8_t *)HAP_compute_res_attr_get_vtcm_ptr(&res_info);
            if (g_vtcm) {
                g_vtcm_size = reqs[i].bytes;
                break;
            }
            HAP_compute_res_release(g_ctx_id);
            g_ctx_id = 0;
        }
    }
    if (g_ctx_id == 0 || !g_vtcm) return AEE_ERESOURCENOTFOUND;

    g_selftest_mask = run_dsp_selftest(g_vtcm);
    pool_start();

    *lock_api_used = (int)g_lkind;
    *vtcm_bytes = (int)g_vtcm_size;
    *n_workers = (int)g_n_workers;
    *selftest_mask = g_selftest_mask;
    return AEE_SUCCESS;
}

int hvx_lut_bench_close_session(void) {
    pool_stop();
    g_slot_last_ptr = NULL;
    g_slot_last_cnt = 0U;
    g_slot_cursor = 0U;
    if (g_ctx_id != 0) {
        HAP_compute_res_release(g_ctx_id);
        g_ctx_id = 0;
        g_vtcm = NULL;
        g_vtcm_size = 0;
    }
    return AEE_SUCCESS;
}

/* Helper to acquire/release HMX lock around Methods (a) and (b). */
typedef struct {
    unsigned int *hmx_busy;
    compute_res_hmx_mutex_t hmx_mutex;
    bool locked;
} hmx_guard_t;

static int hmx_acquire(hmx_guard_t *g) {
    memset(g, 0, sizeof(*g));
    int rc = AEE_SUCCESS;
    if (g_lkind == LOCK_4) {
        rc = HAP_compute_res_hmx_lock4(g_ctx_id, &g->hmx_busy, 100000);
        if (rc == AEE_SUCCESS && g->hmx_busy) {
            *(volatile unsigned int *)g->hmx_busy = 1U;
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            g->locked = true;
        }
    } else if (g_lkind == LOCK_3) {
        rc = HAP_compute_res_hmx_lock3(g_ctx_id, HAP_COMPUTE_RES_HMX_NON_SHARED, &g->hmx_mutex, 100000);
        if (rc == AEE_SUCCESS && g->hmx_mutex.lock) {
            g->hmx_mutex.lock(g->hmx_mutex.mutex);
            g->locked = true;
        }
    } else {
        rc = HAP_compute_res_hmx_lock(g_ctx_id);
        if (rc == AEE_SUCCESS) g->locked = true;
    }
    return g->locked ? AEE_SUCCESS : (rc != AEE_SUCCESS ? rc : AEE_EFAILED);
}

static void hmx_release(hmx_guard_t *g) {
    if (!g->locked) return;
    if (g_lkind == LOCK_4) {
        if (g->hmx_busy) {
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            *(volatile unsigned int *)g->hmx_busy = 0U;
        }
        HAP_compute_res_hmx_unlock4(g_ctx_id, g->hmx_busy);
    } else if (g_lkind == LOCK_3) {
        if (g->hmx_mutex.unlock) g->hmx_mutex.unlock(g->hmx_mutex.mutex);
        HAP_compute_res_hmx_unlock3(g_ctx_id, HAP_COMPUTE_RES_HMX_NON_SHARED, &g->hmx_mutex);
    } else {
        HAP_compute_res_hmx_unlock(g_ctx_id);
    }
    g->locked = false;
}

/* Shared HMX FP16 driver for Method (a) (is_vlut32=false) and Method (b) (is_vlut32=true). */
static int run_hmx_fp16_bench(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_data, int B_dataLen,
    unsigned short *C_fp16, int C_fp16Len,
    int M, int K, int N, int iters,
    bool is_vlut32,
    int *pcyc_lo, int *pcyc_hi
) {
    if (!pcyc_lo || !pcyc_hi) return AEE_EBADPARM;
    *pcyc_lo = 0;
    *pcyc_hi = 0;
    if (g_ctx_id == 0 || !g_vtcm) return AEE_ERESOURCENOTFOUND;
    if (!A_fp16 || !B_data || !C_fp16 ||
        (((uintptr_t)A_fp16 | (uintptr_t)B_data | (uintptr_t)C_fp16) & 127U) != 0U ||
        A_fp16Len < 0 || B_dataLen < 0 || C_fp16Len < 0 ||
        M <= 0 || M > (int)MAX_BENCH_M || K <= 0 || K > (int)MAX_BENCH_K || N <= 0 ||
        (K & 511) != 0 || (N & 63) != 0 || iters <= 0) {
        return AEE_EBADPARM;
    }

    uint32_t n_ktiles = (uint32_t)K >> 9;
    uint32_t n_ntiles = (uint32_t)N >> 6;
    const size_t tile_bytes = is_vlut32 ? HLB_T3_FP16_TILE_BYTES : HLB_Q4_TILE_BYTES;
    size_t need_b = (size_t)n_ntiles * (size_t)n_ktiles * tile_bytes;
    if ((size_t)A_fp16Len < (size_t)M * (size_t)K ||
        (size_t)B_dataLen < need_b ||
        (size_t)C_fp16Len < (size_t)M * (size_t)N) {
        return AEE_EBADPARM;
    }

    const uint32_t n_mtiles = ((uint32_t)M + HLB_HMX_TILE_M - 1U) >> 5;
    const size_t a_tile_bytes  = (size_t)HLB_HMX_TILE_M * HLB_K_TILE * sizeof(__fp16); /* 32 KB */
    const size_t a_mtile_bytes = (size_t)n_ktiles * a_tile_bytes;
    const size_t b_fullk_bytes = (size_t)n_ktiles * 65536U; /* 64 KB per 512x64 tile */
    const size_t a_all_bytes   = (size_t)n_mtiles * a_mtile_bytes;
    const size_t off_b0        = (a_all_bytes + 4095U) & ~4095U;
    const bool use_dbl_buf     = (g_n_workers > 0U && off_b0 + 2U * b_fullk_bytes + 8192U <= g_vtcm_size);
    const size_t b_region      = use_dbl_buf ? (2U * b_fullk_bytes) : b_fullk_bytes;
    const size_t off_scales    = off_b0 + b_region;
    const size_t off_c_hmx     = off_scales + 4096U;
    if (off_c_hmx + 4096U > g_vtcm_size) return AEE_ENOMEMORY;

    hmx_guard_t guard;
    int rc = hmx_acquire(&guard);
    if (rc != AEE_SUCCESS) return rc;

    uint8_t *vtcm_a_all   = g_vtcm;
    uint8_t *vtcm_b_buf[2] = { g_vtcm + off_b0, g_vtcm + off_b0 + (use_dbl_buf ? b_fullk_bytes : 0U) };
    uint8_t *vtcm_scales  = g_vtcm + off_scales;
    uint8_t *vtcm_c_hmx   = g_vtcm + off_c_hmx;

    const uint32_t n_slots    = count_slots_divfree((size_t)B_dataLen, need_b);
    const uint32_t full_k_sub = n_ktiles * (HLB_K_TILE / HMX_FP16_TILE_N_COLS);
    const size_t half_k_bytes = (size_t)n_ktiles * 32768U;
    const size_t stripe_bytes = (size_t)n_ktiles * tile_bytes;
    const uint32_t job_dq3    = is_vlut32 ? JOB_DEQUANT_T3_3 : JOB_DEQUANT_Q4_3;
    const uint32_t job_dq4    = is_vlut32 ? JOB_DEQUANT_T3_4 : JOB_DEQUANT_Q4_4;

    hmx_mit_init_unit_scales(vtcm_scales);
    hmx_mit_set_bias(vtcm_scales);

    uint64_t t0 = read_upcycle();
    for (int it = 0; it < iters; it++) {
        const uint8_t *b_iter = B_data + (size_t)next_slot_index(B_data, n_slots) * need_b;
        hex_l2fetch_rows(A_fp16, (uint32_t)K * sizeof(__fp16), (uint32_t)M);

        g_pool.vtcm_a_all = vtcm_a_all;
        g_pool.a_in = (const __fp16 *)A_fp16;
        g_pool.M = (uint32_t)M;
        g_pool.K = (uint32_t)K;
        g_pool.n_mtiles = n_mtiles;
        g_pool.n_ktiles = n_ktiles;
        if (g_n_workers > 0U && n_mtiles * n_ktiles >= 2U) {
            pool_kick(JOB_PACK_A);
            pack_a_slice(0U, g_n_workers + 1U);
            pool_wait();
        } else {
            pack_a_slice(0U, 1U);
        }

        if (use_dbl_buf) {
            g_pool.vtcm_b0 = vtcm_b_buf[0];
            g_pool.vtcm_b1 = vtcm_b_buf[0] + half_k_bytes;
            g_pool.b_stripe = b_iter;
            pool_kick(job_dq4);
            if (is_vlut32) dequant_t3_slice(0U, g_n_workers + 1U);
            else           dequant_q4_slice(0U, g_n_workers + 1U);
            pool_wait();

            for (uint32_t ni = 0U; ni < n_ntiles; ni++) {
                uint32_t cur = ni & 1U;
                uint32_t nxt = cur ^ 1U;
                bool has_next = (ni + 1U < n_ntiles);

                if (has_next) {
                    g_pool.vtcm_b0 = vtcm_b_buf[nxt];
                    g_pool.vtcm_b1 = vtcm_b_buf[nxt] + half_k_bytes;
                    g_pool.b_stripe = b_iter + (size_t)(ni + 1U) * stripe_bytes;
                    pool_kick(job_dq3);
                }

                uint8_t *b0 = vtcm_b_buf[cur];
                uint8_t *b1 = b0 + half_k_bytes;
                for (uint32_t mi = 0U; mi < n_mtiles; mi++) {
                    uint8_t *a_row = vtcm_a_all + (size_t)mi * a_mtile_bytes;
                    hmx_mit_mpy_deep_32x32(a_row, b0, vtcm_c_hmx,         full_k_sub);
                    hmx_mit_mpy_deep_32x32(a_row, b1, vtcm_c_hmx + 2048U, full_k_sub);

                    uint32_t row0 = mi * HLB_HMX_TILE_M;
                    uint32_t nrows = (uint32_t)M - row0;
                    if (nrows > HLB_HMX_TILE_M) nrows = HLB_HMX_TILE_M;
                    hmx_mit_deinterleave_store_32x64_strided(
                        (__fp16 *)C_fp16 + (size_t)row0 * (size_t)N + (size_t)ni * HLB_HMX_TILE_N,
                        vtcm_c_hmx, vtcm_c_hmx + 2048U, (uint32_t)N, nrows
                    );
                }

                if (has_next) pool_wait();
            }
        } else {
            uint8_t *b0 = vtcm_b_buf[0];
            uint8_t *b1 = b0 + half_k_bytes;
            for (uint32_t ni = 0U; ni < n_ntiles; ni++) {
                g_pool.vtcm_b0 = b0;
                g_pool.vtcm_b1 = b1;
                g_pool.b_stripe = b_iter + (size_t)ni * stripe_bytes;
                if (g_n_workers > 0U) {
                    pool_kick(job_dq4);
                    if (is_vlut32) dequant_t3_slice(0U, g_n_workers + 1U);
                    else           dequant_q4_slice(0U, g_n_workers + 1U);
                    pool_wait();
                } else {
                    if (is_vlut32) dequant_t3_slice(0U, 1U);
                    else           dequant_q4_slice(0U, 1U);
                }
                for (uint32_t mi = 0U; mi < n_mtiles; mi++) {
                    uint8_t *a_row = vtcm_a_all + (size_t)mi * a_mtile_bytes;
                    hmx_mit_mpy_deep_32x32(a_row, b0, vtcm_c_hmx,         full_k_sub);
                    hmx_mit_mpy_deep_32x32(a_row, b1, vtcm_c_hmx + 2048U, full_k_sub);

                    uint32_t row0 = mi * HLB_HMX_TILE_M;
                    uint32_t nrows = (uint32_t)M - row0;
                    if (nrows > HLB_HMX_TILE_M) nrows = HLB_HMX_TILE_M;
                    hmx_mit_deinterleave_store_32x64_strided(
                        (__fp16 *)C_fp16 + (size_t)row0 * (size_t)N + (size_t)ni * HLB_HMX_TILE_N,
                        vtcm_c_hmx, vtcm_c_hmx + 2048U, (uint32_t)N, nrows
                    );
                }
            }
        }
    }
    uint64_t dt = read_upcycle() - t0;
    hmx_release(&guard);

    *pcyc_lo = (int)(uint32_t)(dt & 0xFFFFFFFFULL);
    *pcyc_hi = (int)(uint32_t)(dt >> 32);
    return AEE_SUCCESS;
}

int hvx_lut_bench_bench_q4_hmx(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_q4, int B_q4Len,
    unsigned short *C_fp16, int C_fp16Len,
    int M, int K, int N, int iters,
    int *pcyc_lo, int *pcyc_hi
) {
    return run_hmx_fp16_bench(A_fp16, A_fp16Len, B_q4, B_q4Len, C_fp16, C_fp16Len, M, K, N, iters, false, pcyc_lo, pcyc_hi);
}

int hvx_lut_bench_bench_vlut32_fp16_hmx(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_t3_fp16, int B_t3_fp16Len,
    unsigned short *C_fp16, int C_fp16Len,
    int M, int K, int N, int iters,
    int *pcyc_lo, int *pcyc_hi
) {
    return run_hmx_fp16_bench(A_fp16, A_fp16Len, B_t3_fp16, B_t3_fp16Len, C_fp16, C_fp16Len, M, K, N, iters, true, pcyc_lo, pcyc_hi);
}

int hvx_lut_bench_bench_vlut32_int8_vrmpy(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_t3_int8, int B_t3_int8Len,
    unsigned short *C_fp16, int C_fp16Len,
    int M, int K, int N, int iters,
    int *pcyc_lo, int *pcyc_hi
) {
    if (!pcyc_lo || !pcyc_hi) return AEE_EBADPARM;
    *pcyc_lo = 0;
    *pcyc_hi = 0;
    if (g_ctx_id == 0 || !g_vtcm) return AEE_ERESOURCENOTFOUND;
    if (!A_fp16 || !B_t3_int8 || !C_fp16 ||
        (((uintptr_t)A_fp16 | (uintptr_t)B_t3_int8 | (uintptr_t)C_fp16) & 127U) != 0U ||
        A_fp16Len < 0 || B_t3_int8Len < 0 || C_fp16Len < 0 ||
        M <= 0 || M > (int)MAX_BENCH_M || K <= 0 || K > (int)MAX_BENCH_K || N <= 0 ||
        (K & 127) != 0 || (N & 63) != 0 || iters <= 0) {
        return AEE_EBADPARM;
    }
    size_t need_b = hlb_t3_int8_bytes((uint32_t)N, (uint32_t)K);
    if ((size_t)A_fp16Len < (size_t)M * (size_t)K ||
        (size_t)B_t3_int8Len < need_b ||
        (size_t)C_fp16Len < (size_t)M * (size_t)N) {
        return AEE_EBADPARM;
    }

    /* VTCM layout: q_act (<=512 KB) | s_act (<=16 KB) | i8_tiles (16 KB) | facc (256 KB) = 800 KB */
    const size_t q_bytes    = (size_t)MAX_BENCH_M * MAX_BENCH_K;
    const size_t s_bytes    = (size_t)MAX_BENCH_M * MAX_BENCH_KBLK * sizeof(float);
    const size_t tile_bytes = (size_t)(N_WORKERS + 1U) * 4096U;
    const size_t facc_bytes = (size_t)(N_WORKERS + 1U) * 2U * MAX_BENCH_M * 128U;
    const size_t off_s      = (q_bytes + 127U) & ~127U;
    const size_t off_tiles  = (off_s + s_bytes + 127U) & ~127U;
    const size_t off_facc   = (off_tiles + tile_bytes + 127U) & ~127U;
    if (off_facc + facc_bytes > g_vtcm_size) return AEE_ENOMEMORY;

    const uint32_t n_slots = count_slots_divfree((size_t)B_t3_int8Len, need_b);

    g_pool.M = (uint32_t)M;
    g_pool.K = (uint32_t)K;
    g_pool.N = (uint32_t)N;
    g_pool.n_kblk = (uint32_t)K >> 7;
    g_pool.a_u16 = A_fp16;
    g_pool.b_t3_i8 = B_t3_int8;
    g_pool.c_u16 = C_fp16;
    g_pool.vtcm_q_act = (int8_t *)g_vtcm;
    g_pool.vtcm_s_act = (float *)(g_vtcm + off_s);
    g_pool.vtcm_i8_tiles = g_vtcm + off_tiles;
    g_pool.vtcm_facc = g_vtcm + off_facc;

    uint64_t t0 = read_upcycle();
    for (int it = 0; it < iters; it++) {
        g_pool.b_t3_i8 = B_t3_int8 + (size_t)next_slot_index(B_t3_int8, n_slots) * need_b;
        if (g_n_workers > 0U) {
            pool_kick(JOB_QUANT_ACT_I8);
            quant_act_i8_slice(0U, g_n_workers + 1U);
            pool_wait();

            pool_kick(JOB_VRMPY_INT8);
            vrmpy_int8_slice(0U, g_n_workers + 1U);
            pool_wait();
        } else {
            quant_act_i8_slice(0U, 1U);
            vrmpy_int8_slice(0U, 1U);
        }
    }
    uint64_t dt = read_upcycle() - t0;

    *pcyc_lo = (int)(uint32_t)(dt & 0xFFFFFFFFULL);
    *pcyc_hi = (int)(uint32_t)(dt >> 32);
    return AEE_SUCCESS;
}

int hvx_lut_bench_bench_hvx_lut_gemv(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_lut, int B_lutLen,
    unsigned short *C_fp16, int C_fp16Len,
    int M, int K, int N, int iters,
    int *pcyc_lo, int *pcyc_hi
) {
    if (!pcyc_lo || !pcyc_hi) return AEE_EBADPARM;
    *pcyc_lo = 0;
    *pcyc_hi = 0;
    if (g_ctx_id == 0 || !g_vtcm) return AEE_ERESOURCENOTFOUND;
    if (!A_fp16 || !B_lut || !C_fp16 ||
        (((uintptr_t)A_fp16 | (uintptr_t)B_lut | (uintptr_t)C_fp16) & 127U) != 0U ||
        A_fp16Len < 0 || B_lutLen < 0 || C_fp16Len < 0 ||
        M <= 0 || M > (int)MAX_BENCH_M || K <= 0 || K > (int)MAX_BENCH_K || N <= 0 ||
        (K & 127) != 0 || (N & 127) != 0 || iters <= 0) {
        return AEE_EBADPARM;
    }
    size_t need_b = hlb_lut_gemv_bytes((uint32_t)N, (uint32_t)K);
    if ((size_t)A_fp16Len < (size_t)M * (size_t)K ||
        (size_t)B_lutLen < need_b ||
        (size_t)C_fp16Len < (size_t)M * (size_t)N) {
        return AEE_EBADPARM;
    }

    /* VTCM layout: 2 tokens x (lut_lo + lut_hi) <= 344 KB + s_act (128 B) */
    const uint32_t n_kblk = (uint32_t)K >> 7;
    const size_t lut_half_bytes = 2U * (size_t)n_kblk * HLB_LUT_GROUPS_PER_128 * 128U;
    const size_t off_hi = (lut_half_bytes + 127U) & ~127U;
    const size_t off_s  = (off_hi + lut_half_bytes + 127U) & ~127U;
    if (off_s + 2U * MAX_BENCH_KBLK * sizeof(float) > g_vtcm_size) return AEE_ENOMEMORY;

    const uint32_t n_slots = count_slots_divfree((size_t)B_lutLen, need_b);

    g_pool.M = (uint32_t)M;
    g_pool.K = (uint32_t)K;
    g_pool.N = (uint32_t)N;
    g_pool.n_kblk = n_kblk;
    g_pool.a_u16 = A_fp16;
    g_pool.b_lut = B_lut;
    g_pool.c_u16 = C_fp16;
    g_pool.vtcm_lut_lo = g_vtcm;
    g_pool.vtcm_lut_hi = g_vtcm + off_hi;
    g_pool.vtcm_lut_s  = (float *)(g_vtcm + off_s);

    uint64_t t0 = read_upcycle();
    for (int it = 0; it < iters; it++) {
        g_pool.b_lut = B_lut + (size_t)next_slot_index(B_lut, n_slots) * need_b;
        uint32_t m = 0U;
        while (m < (uint32_t)M) {
            uint32_t cnt = ((uint32_t)M - m >= 2U) ? 2U : 1U;
            g_pool.m_base = m;
            g_pool.m_pair_cnt = cnt;
            if (g_n_workers > 0U) {
                pool_kick(JOB_BUILD_ACT_LUT);
                build_act_lut_slice(0U, g_n_workers + 1U);
                pool_wait();

                if (cnt == 2U) {
                    pool_kick(JOB_LUT_GEMV_M2);
                    lut_gemv_m2_slice(0U, g_n_workers + 1U);
                } else {
                    pool_kick(JOB_LUT_GEMV_M1);
                    lut_gemv_m1_slice(0U, g_n_workers + 1U);
                }
                pool_wait();
            } else {
                build_act_lut_slice(0U, 1U);
                if (cnt == 2U) lut_gemv_m2_slice(0U, 1U);
                else           lut_gemv_m1_slice(0U, 1U);
            }
            m += cnt;
        }
    }
    uint64_t dt = read_upcycle() - t0;

    *pcyc_lo = (int)(uint32_t)(dt & 0xFFFFFFFFULL);
    *pcyc_hi = (int)(uint32_t)(dt >> 32);
    return AEE_SUCCESS;
}
