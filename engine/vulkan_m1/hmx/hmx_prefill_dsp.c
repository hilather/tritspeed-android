#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
extern void *malloc(size_t);
extern void free(void *);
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
#include "hmx_int8_kernels.h"
#include "dsp_exact_math.h"
#include "hmx_prefill.h"

static inline uint64_t dsp_read_upcycle(void) {
    uint64_t cyc;
    asm volatile("%0 = upcycle" : "=r"(cyc) :: "memory");
    return cyc;
}

#define HMX_TILE_M 32U
#define HMX_TILE_N 64U
#define K_TILE     512U
#define VTCM_6MB   (6U * 1024U * 1024U)
#define VTCM_4MB   (4U * 1024U * 1024U)
#define VTCM_2MB   (2U * 1024U * 1024U)
#define N_WORKERS  3U
#define WORKER_STACK_BYTES (16U * 1024U)
#define SPIN_ITERS 6000U

typedef enum {
    LOCK_NONE = 0,
    LOCK_LEGACY = 1,
    LOCK_3 = 2,
    LOCK_4 = 3
} lock_kind_t;

static int g_pstate = 0;
static uint32_t g_ctx_id = 0;
static uint8_t *g_vtcm = NULL;
static uint32_t g_vtcm_size = 0;
static lock_kind_t g_lkind = LOCK_NONE;

static inline void hex_l2fetch_q4_tile(const uint8_t *p) {
    const uint64_t ctrl = Q6_P_combine_RR(2560U, Q6_R_combine_RlRl(2560U, 8U));
    Q6_l2fetch_AP((void *)p, ctrl);
}

static inline void hex_l2fetch_rows(const void *p, uint32_t row_bytes, uint32_t nrows) {
    const uint8_t *cur = (const uint8_t *)p;
    while (nrows > 0U) {
        uint32_t h = nrows > 255U ? 255U : nrows;
        Q6_l2fetch_AP((void *)cur, Q6_P_combine_RR(row_bytes, Q6_R_combine_RlRl(row_bytes, h)));
        cur += (size_t)h * row_bytes;
        nrows -= h;
    }
}

static inline void hvx_dequant_q4_tile_split(uint8_t * restrict vtcm_b0, uint8_t * restrict vtcm_b1, const uint8_t * restrict src_q4) {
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

/* ---- Lock-free persistent 3-worker HVX pool (main thread exclusively owns HMX) ---- */
typedef enum {
    JOB_NONE = 0,
    JOB_PACK_A = 1,
    JOB_DEQUANT_B_3 = 2,
    JOB_DEQUANT_B_4 = 3,
    JOB_QUIT = 4,
    JOB_TS_INT8_HVX = 5,
    JOB_TS_INT8_UNPACK3 = 6,
    JOB_TS_INT8_PREP_IN = 7,
    JOB_TS_INT8_PREP_MID = 8,
    JOB_TS_INT8_F32_BF16 = 9,
    JOB_TS_INT8_UNPACK4 = 10
} job_kind_t;

typedef struct {
    _Atomic uint32_t seq __attribute__((aligned(128)));
    _Atomic uint32_t done_cnt __attribute__((aligned(128)));
    _Atomic uint32_t sleeping __attribute__((aligned(128)));
    uint32_t kind;
    uint32_t n_workers_active;
    /* JOB_PACK_A */
    uint8_t *vtcm_a_all;
    const __fp16 *a_in;
    uint32_t M_cur, K, n_mtiles, n_ktiles;
    /* JOB_DEQUANT_B */
    uint8_t *vtcm_b0;
    uint8_t *vtcm_b1;
    const uint8_t *b_stripe;
    uint32_t b_n_ktiles;
    /* JOB_TS_INT8_HVX (4-thread HVX fallback) */
    const int8_t *ts_a_s8;
    const float *ts_a_sc;
    const uint8_t *ts_b_ptq;
    float *ts_c_f32;
    uint32_t ts_M, ts_K, ts_N, ts_planes, ts_grain, ts_merge64;
    /* JOB_TS_INT8_UNPACK3 (3-worker pipelined HVX weight unpack into VTCM N-tile slot) */
    const uint8_t *unp_b_ptq;
    uint8_t *unp_vtcm_wgt;
    uint8_t *unp_vtcm_bhi;
    uint8_t *unp_vtcm_blo;
    float *unp_d_out;
    uint32_t unp_n0, unp_nb, unp_planes, unp_eff_planes, unp_merge64;
    int32_t unp_hi_adj;
    size_t unp_row_bytes;
    /* JOB_TS_INT8_PREP_IN / PREP_MID / F32_BF16 (4-thread DSP prep & output conversion) */
    const uint16_t *prep_x_bf16;
    const float *prep_gu_f32;
    const int8_t *prep_signs;
    int8_t *prep_out_i8;
    float *prep_out_sc;
    uint16_t *prep_out_bf16;
    uint32_t prep_n_rows, prep_dim, prep_rot, prep_grain;
} pool_state_t;

static void ts_int8_hvx_slice(uint32_t tid, uint32_t n_threads);
static void ts_int8_unpack_ntile_slice(uint32_t tid, uint32_t n_threads);
static void ts_int8_prep_in_slice(uint32_t tid, uint32_t n_threads);
static void ts_int8_prep_mid_slice(uint32_t tid, uint32_t n_threads);
static void ts_int8_f32_bf16_slice(uint32_t tid, uint32_t n_threads);
static void ts_batch_free_scratch(void);

static pool_state_t g_pool __attribute__((aligned(128)));
static uint8_t g_worker_stacks[N_WORKERS][WORKER_STACK_BYTES] __attribute__((aligned(128)));
static qurt_thread_t g_workers[N_WORKERS];
static uint32_t g_n_workers = 0;

static inline void pack_a_slice(uint32_t tid, uint32_t n_threads) {
    uint32_t nm = g_pool.n_mtiles;
    uint32_t nk = g_pool.n_ktiles;
    uint32_t idx = 0;
    uint32_t next_mine = tid;
    const size_t a_tile_bytes = (size_t)HMX_TILE_M * K_TILE * sizeof(__fp16);
    for (uint32_t mi = 0; mi < nm; mi++) {
        uint32_t row0 = mi * HMX_TILE_M;
        for (uint32_t kti = 0; kti < nk; kti++, idx++) {
            if (idx == next_mine) {
                uint8_t *dst_a = g_pool.vtcm_a_all + (size_t)idx * a_tile_bytes;
                hmx_mit_interleave_act_32x512_direct(dst_a, g_pool.a_in, g_pool.M_cur, g_pool.K, row0, kti * K_TILE);
                next_mine += n_threads;
            }
        }
    }
}

static inline void dequant_b_slice(uint32_t tid, uint32_t n_threads) {
    uint32_t nk = g_pool.b_n_ktiles;
    for (uint32_t kti = tid; kti < nk; kti += n_threads) {
        if (kti + n_threads < nk) {
            hex_l2fetch_q4_tile(g_pool.b_stripe + (size_t)(kti + n_threads) * 20480U);
        }
        hvx_dequant_q4_tile_split(
            g_pool.vtcm_b0 + (size_t)kti * 32768U,
            g_pool.vtcm_b1 + (size_t)kti * 32768U,
            g_pool.b_stripe + (size_t)kti * 20480U
        );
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
        if (kind == JOB_PACK_A) {
            pack_a_slice(wid + 1U, g_pool.n_workers_active + 1U);
        } else if (kind == JOB_DEQUANT_B_3) {
            dequant_b_slice(wid, g_pool.n_workers_active);
        } else if (kind == JOB_DEQUANT_B_4) {
            dequant_b_slice(wid + 1U, g_pool.n_workers_active + 1U);
        } else if (kind == JOB_TS_INT8_HVX) {
            ts_int8_hvx_slice(wid + 1U, g_pool.n_workers_active + 1U);
        } else if (kind == JOB_TS_INT8_UNPACK3) {
            ts_int8_unpack_ntile_slice(wid, g_pool.n_workers_active);
        } else if (kind == JOB_TS_INT8_UNPACK4) {
            ts_int8_unpack_ntile_slice(wid + 1U, g_pool.n_workers_active + 1U);
        } else if (kind == JOB_TS_INT8_PREP_IN) {
            ts_int8_prep_in_slice(wid + 1U, g_pool.n_workers_active + 1U);
        } else if (kind == JOB_TS_INT8_PREP_MID) {
            ts_int8_prep_mid_slice(wid + 1U, g_pool.n_workers_active + 1U);
        } else if (kind == JOB_TS_INT8_F32_BF16) {
            ts_int8_f32_bf16_slice(wid + 1U, g_pool.n_workers_active + 1U);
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

int hmx_prefill_open_session(int *lock_api_used) {
    *lock_api_used = 0;
    if (g_ctx_id != 0 && g_vtcm != NULL) {
        *lock_api_used = (int)g_lkind;
        return AEE_SUCCESS;
    }

    power_up_turbo();
    g_lkind = pick_lock_api();
    *lock_api_used = (int)g_lkind;

    /* Acquire 6 MB VTCM on Hexagon v81 (8 MB total) so M=512 x K=4096 + double-buffered B fits in one pass;
     * fall back to 4 MB and 2 MB on devices with smaller VTCM. */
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

    pool_start();
    return AEE_SUCCESS;
}

int hmx_prefill_close_session(void) {
    pool_stop();
    ts_batch_free_scratch();
    if (g_ctx_id != 0) {
        HAP_compute_res_release(g_ctx_id);
        g_ctx_id = 0;
        g_vtcm = NULL;
        g_vtcm_size = 0;
    }
    return AEE_SUCCESS;
}

int hmx_prefill_gemm_q4(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_q4, int B_q4Len,
    unsigned short *C_fp16, int C_fp16Len,
    int M, int K, int N
) {
    if (g_ctx_id == 0 || !g_vtcm) {
        int dummy = 0;
        int orc = hmx_prefill_open_session(&dummy);
        if (orc != AEE_SUCCESS) return orc;
    }
    if (M <= 0 || M > 1024 || K <= 0 || N <= 0 || (K % (int)K_TILE) != 0 || (N & 63)) return AEE_EBADPARM;

    uint32_t n_ktiles = (uint32_t)K / K_TILE;
    uint32_t n_ntiles = (uint32_t)N / HMX_TILE_N;
    const size_t q4_tile_bytes = 20480U;
    size_t need_q4 = (size_t)n_ntiles * (size_t)n_ktiles * q4_tile_bytes;
    if ((size_t)A_fp16Len < (size_t)M * (size_t)K ||
        (size_t)B_q4Len < need_q4 ||
        (size_t)C_fp16Len < (size_t)M * (size_t)N) return AEE_EBADPARM;

    const size_t a_tile_bytes  = (size_t)HMX_TILE_M * K_TILE * sizeof(__fp16); /* 32 KB */
    const size_t a_mtile_bytes = (size_t)n_ktiles * a_tile_bytes;             /* 128 KB (K=2048) or 256 KB (K=4096) */
    const size_t b_tile_bytes  = (size_t)K_TILE * HMX_TILE_N * sizeof(__fp16); /* 64 KB */
    const size_t c_tile_bytes  = (size_t)HMX_TILE_M * HMX_TILE_N * sizeof(__fp16); /* 4 KB */
    const size_t b_fullk_bytes = (size_t)n_ktiles * b_tile_bytes;             /* 256 KB or 512 KB */
    const size_t meta_bytes    = 4096U + 4096U + c_tile_bytes;                /* alignment pad + scales + c_hmx */

    uint32_t total_mtiles = ((uint32_t)M + HMX_TILE_M - 1U) / HMX_TILE_M;
    bool use_dbl_buf = false;
    uint32_t blk_mtiles = 0;

    /* Prefer fitting ALL M tiles with double-buffered B (1 pass over weights for full M=512 chunk!). */
    if (g_n_workers > 0 && (size_t)total_mtiles * a_mtile_bytes + 2U * b_fullk_bytes + meta_bytes <= g_vtcm_size) {
        use_dbl_buf = true;
        blk_mtiles = total_mtiles;
    } else if ((size_t)total_mtiles * a_mtile_bytes + b_fullk_bytes + meta_bytes <= g_vtcm_size) {
        use_dbl_buf = false;
        blk_mtiles = total_mtiles;
    } else {
        /* Fallback when VTCM < full-chunk requirement: maximize m_blk inside VTCM (division-free, no __hexagon_udivsi3) */
        size_t dbl_fixed = 2U * b_fullk_bytes + meta_bytes;
        size_t sgl_fixed = b_fullk_bytes + meta_bytes;
        if (g_n_workers > 0 && g_vtcm_size > dbl_fixed) {
            uint32_t fit = 0;
            size_t rem = g_vtcm_size - dbl_fixed;
            while (rem >= a_mtile_bytes && fit < total_mtiles) {
                rem -= a_mtile_bytes;
                fit++;
            }
            if (fit >= 4U) {
                use_dbl_buf = true;
                blk_mtiles = fit;
            }
        }
        if (blk_mtiles == 0 && g_vtcm_size > sgl_fixed) {
            size_t rem = g_vtcm_size - sgl_fixed;
            while (rem >= a_mtile_bytes && blk_mtiles < total_mtiles) {
                rem -= a_mtile_bytes;
                blk_mtiles++;
            }
        }
        if (blk_mtiles == 0) return AEE_ENOMEMORY;
    }
    if (blk_mtiles > total_mtiles) blk_mtiles = total_mtiles;

    unsigned int *hmx_busy = NULL;
    compute_res_hmx_mutex_t hmx_mutex;
    memset(&hmx_mutex, 0, sizeof(hmx_mutex));
    bool locked = false;
    int rc = AEE_SUCCESS;

    if (g_lkind == LOCK_4) {
        rc = HAP_compute_res_hmx_lock4(g_ctx_id, &hmx_busy, 100000);
        if (rc == AEE_SUCCESS && hmx_busy) {
            *(volatile unsigned int *)hmx_busy = 1U;
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            locked = true;
        }
    } else if (g_lkind == LOCK_3) {
        rc = HAP_compute_res_hmx_lock3(g_ctx_id, HAP_COMPUTE_RES_HMX_NON_SHARED, &hmx_mutex, 100000);
        if (rc == AEE_SUCCESS && hmx_mutex.lock) { hmx_mutex.lock(hmx_mutex.mutex); locked = true; }
    } else {
        rc = HAP_compute_res_hmx_lock(g_ctx_id);
        if (rc == AEE_SUCCESS) locked = true;
    }
    if (!locked) return rc != AEE_SUCCESS ? rc : AEE_EFAILED;

    const uint8_t *b_base = (const uint8_t *)B_q4;
    const __fp16  *a_base = (const __fp16 *)A_fp16;
    __fp16        *c_base = (__fp16 *)C_fp16;
    const uint32_t full_k_sub = n_ktiles * (K_TILE / HMX_FP16_TILE_N_COLS);
    const size_t half_k_bytes = (size_t)n_ktiles * 32768U;
    const size_t stripe_q4_bytes = (size_t)n_ktiles * q4_tile_bytes;
    const uint32_t m_blk_rows = blk_mtiles * HMX_TILE_M;

    size_t a_all_bytes = (size_t)blk_mtiles * a_mtile_bytes;
    size_t off_b0      = (a_all_bytes + 4095U) & ~4095U;
    size_t b_region    = use_dbl_buf ? (2U * b_fullk_bytes) : b_fullk_bytes;
    size_t off_scales  = off_b0 + b_region;
    size_t off_c_hmx   = off_scales + 4096U;

    uint8_t *vtcm_a_all     = g_vtcm;
    uint8_t *vtcm_b_buf[2]  = { g_vtcm + off_b0, g_vtcm + off_b0 + (use_dbl_buf ? b_fullk_bytes : 0U) };
    uint8_t *vtcm_scales    = g_vtcm + off_scales;
    uint8_t *vtcm_c_hmx     = g_vtcm + off_c_hmx;

    hmx_mit_init_unit_scales(vtcm_scales);
    hmx_mit_set_bias(vtcm_scales);

    for (uint32_t m0 = 0; m0 < (uint32_t)M; m0 += m_blk_rows) {
        uint32_t m_cur = (uint32_t)M - m0;
        if (m_cur > m_blk_rows) m_cur = m_blk_rows;
        uint32_t n_mtiles = (m_cur + HMX_TILE_M - 1U) / HMX_TILE_M;
        const __fp16 *a_in  = a_base + (size_t)m0 * (size_t)K;
        __fp16       *c_out = c_base + (size_t)m0 * (size_t)N;

        hex_l2fetch_rows(a_in, (uint32_t)K * sizeof(__fp16), m_cur);

        /* 1. 4-way parallel zero-copy A interleave */
        g_pool.vtcm_a_all = vtcm_a_all;
        g_pool.a_in = a_in;
        g_pool.M_cur = m_cur;
        g_pool.K = (uint32_t)K;
        g_pool.n_mtiles = n_mtiles;
        g_pool.n_ktiles = n_ktiles;
        if (g_n_workers > 0 && n_mtiles * n_ktiles >= 2U) {
            pool_kick(JOB_PACK_A);
            pack_a_slice(0U, g_n_workers + 1U);
            pool_wait();
        } else {
            pack_a_slice(0U, 1U);
        }

        /* 2. Pipelined double-buffered B dequant (3 HVX workers) || HMX compute (main thread) */
        if (use_dbl_buf) {
            g_pool.vtcm_b0 = vtcm_b_buf[0];
            g_pool.vtcm_b1 = vtcm_b_buf[0] + half_k_bytes;
            g_pool.b_stripe = b_base;
            g_pool.b_n_ktiles = n_ktiles;
            pool_kick(JOB_DEQUANT_B_4);
            dequant_b_slice(0U, g_n_workers + 1U);
            pool_wait();

            for (uint32_t ni = 0; ni < n_ntiles; ni++) {
                uint32_t cur = ni & 1U;
                uint32_t nxt = cur ^ 1U;
                bool has_next = (ni + 1U < n_ntiles);

                if (has_next) {
                    g_pool.vtcm_b0 = vtcm_b_buf[nxt];
                    g_pool.vtcm_b1 = vtcm_b_buf[nxt] + half_k_bytes;
                    g_pool.b_stripe = b_base + (size_t)(ni + 1U) * stripe_q4_bytes;
                    g_pool.b_n_ktiles = n_ktiles;
                    pool_kick(JOB_DEQUANT_B_3);
                }

                uint8_t *b0 = vtcm_b_buf[cur];
                uint8_t *b1 = b0 + half_k_bytes;
                for (uint32_t mi = 0; mi < n_mtiles; mi++) {
                    uint8_t *a_row = vtcm_a_all + (size_t)mi * a_mtile_bytes;
                    hmx_mit_mpy_deep_32x32(a_row, b0, vtcm_c_hmx,         full_k_sub);
                    hmx_mit_mpy_deep_32x32(a_row, b1, vtcm_c_hmx + 2048U, full_k_sub);

                    uint32_t row0 = mi * HMX_TILE_M;
                    uint32_t nrows = m_cur - row0;
                    if (nrows > HMX_TILE_M) nrows = HMX_TILE_M;
                    hmx_mit_deinterleave_store_32x64_strided(
                        c_out + (size_t)row0 * (size_t)N + (size_t)ni * HMX_TILE_N,
                        vtcm_c_hmx, vtcm_c_hmx + 2048U, (uint32_t)N, nrows
                    );
                }

                if (has_next) {
                    pool_wait();
                }
            }
        } else {
            uint8_t *b0 = vtcm_b_buf[0];
            uint8_t *b1 = b0 + half_k_bytes;
            for (uint32_t ni = 0; ni < n_ntiles; ni++) {
                g_pool.vtcm_b0 = b0;
                g_pool.vtcm_b1 = b1;
                g_pool.b_stripe = b_base + (size_t)ni * stripe_q4_bytes;
                g_pool.b_n_ktiles = n_ktiles;
                if (g_n_workers > 0) {
                    pool_kick(JOB_DEQUANT_B_4);
                    dequant_b_slice(0U, g_n_workers + 1U);
                    pool_wait();
                } else {
                    dequant_b_slice(0U, 1U);
                }
                for (uint32_t mi = 0; mi < n_mtiles; mi++) {
                    uint8_t *a_row = vtcm_a_all + (size_t)mi * a_mtile_bytes;
                    hmx_mit_mpy_deep_32x32(a_row, b0, vtcm_c_hmx,         full_k_sub);
                    hmx_mit_mpy_deep_32x32(a_row, b1, vtcm_c_hmx + 2048U, full_k_sub);
                    uint32_t row0 = mi * HMX_TILE_M;
                    uint32_t nrows = m_cur - row0;
                    if (nrows > HMX_TILE_M) nrows = HMX_TILE_M;
                    hmx_mit_deinterleave_store_32x64_strided(
                        c_out + (size_t)row0 * (size_t)N + (size_t)ni * HMX_TILE_N,
                        vtcm_c_hmx, vtcm_c_hmx + 2048U, (uint32_t)N, nrows
                    );
                }
            }
        }
    }

    if (locked) {
        if (g_lkind == LOCK_4) {
            if (hmx_busy) {
                __atomic_thread_fence(__ATOMIC_SEQ_CST);
                *(volatile unsigned int *)hmx_busy = 0U;
            }
            HAP_compute_res_hmx_unlock4(g_ctx_id, hmx_busy);
        } else if (g_lkind == LOCK_3) {
            if (hmx_mutex.unlock) hmx_mutex.unlock(hmx_mutex.mutex);
            HAP_compute_res_hmx_unlock3(g_ctx_id, HAP_COMPUTE_RES_HMX_NON_SHARED, &hmx_mutex);
        } else {
            HAP_compute_res_hmx_unlock(g_ctx_id);
        }
    }
    return rc;
}

/* Methods 3-4 reserved for NPU exact-opts PR #25 so gemm_ts_int8 stays at FastRPC method 5. */
int hmx_prefill_gemm_q4_bf16(
    const unsigned short *A_bf16, int A_bf16Len,
    const unsigned char *B_q4, int B_q4Len,
    unsigned short *C_bf16, int C_bf16Len,
    int M, int K, int N,
    int a_stride, int c_stride, int c_col_off
) {
    (void)A_bf16; (void)A_bf16Len; (void)B_q4; (void)B_q4Len;
    (void)C_bf16; (void)C_bf16Len; (void)M; (void)K; (void)N;
    (void)a_stride; (void)c_stride; (void)c_col_off;
    return AEE_EUNSUPPORTED;
}

int hmx_prefill_gemm_q4_bf16_list(
    const unsigned short *A_bf16, int A_bf16Len,
    const unsigned char *B0_q4, int B0_q4Len,
    const unsigned char *B1_q4, int B1_q4Len,
    const unsigned char *B2_q4, int B2_q4Len,
    unsigned short *C_bf16, int C_bf16Len,
    const int *ops, int opsLen
) {
    (void)A_bf16; (void)A_bf16Len; (void)B0_q4; (void)B0_q4Len;
    (void)B1_q4; (void)B1_q4Len; (void)B2_q4; (void)B2_q4Len;
    (void)C_bf16; (void)C_bf16Len; (void)ops; (void)opsLen;
    return AEE_EUNSUPPORTED;
}

/* ======================== Piece 2 (methods 5 & 6): INT8 twinplane experts on Hexagon v81 ======================== */

static inline float dsp_fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15U) << 31U;
    uint32_t exp  = (uint32_t)(h >> 10U) & 0x1FU;
    uint32_t frac = (uint32_t)h & 0x03FFU;
    uint32_t bits;
    if (exp == 0U) {
        if (frac == 0U) {
            bits = sign;
        } else {
            int32_t e = -14;
            while ((frac & 0x0400U) == 0U) { frac <<= 1U; e--; }
            frac &= 0x03FFU;
            bits = sign | ((uint32_t)(e + 127) << 23U) | (frac << 13U);
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (frac << 13U);
    } else {
        bits = sign | ((exp + 112U) << 23U) | (frac << 13U);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static inline float dsp_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16U;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t dsp_f32_to_bf16_rne(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) return (uint16_t)((u >> 16U) | 0x0040U);
    uint32_t lsb = (u >> 16U) & 1U;
    uint32_t rounded = u + 0x7FFFU + lsb;
    return (uint16_t)(rounded >> 16U);
}

#if defined(__clang__)
#pragma clang fp contract(off)
#endif
static inline float dsp_fabsf(float x) {
    return tf_dsp_fabsf(x);
}

/* Zero-libcall, zero-double exact expf(-ax) & SiLU matching Piece 0 at 0 ULP (from dsp_exact_math.h). */
static inline float dsp_expf_neg(float ax) {
    return tf_dsp_expf_neg_exact(ax);
}

static inline float dsp_silu_f32(float x) {
    return tf_dsp_silu_f32_exact(x);
}

static inline float dsp_inv_sqrt_pow2(uint32_t n) {
    switch (n) {
        case 128U:  return 0.08838834764831844f;
        case 256U:  return 0.0625f;
        case 512U:  return 0.04419417382415922f;
        case 1024U: return 0.03125f;
        case 2048U: return 0.02209708691207961f;
        default:    return 0.08838834764831844f;
    }
}

/* Exact Piece 0 round-to-nearest-even clamped to [-127, +127]. */
static inline int8_t dsp_quant_rne_clamp127(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t sign = u >> 31U;
    uint32_t abs_u = u & 0x7FFFFFFFU;
    if (abs_u > 0x7F800000U) return 0;
    if (abs_u >= 0x42FE0000U) return sign ? (int8_t)-127 : (int8_t)127;
    if (abs_u <= 0x3F000000U) return 0;
    float ax = dsp_fabsf(x);
    int32_t fl = (int32_t)ax;
    float frac = ax - (float)fl;
    int32_t q = fl;
    if (frac > 0.5f || (frac == 0.5f && (fl & 1))) q = fl + 1;
    if (q > 127) q = 127;
    return sign ? (int8_t)(-q) : (int8_t)q;
}

static inline int32_t dsp_round_f32_i32(float x) {
    return (x >= 0.0f) ? (int32_t)(x + 0.5f) : (int32_t)(x - 0.5f);
}

/* Lossless merge64 fusion of two 128-trit planes: w = clamp(64*t0 + round(64*d1/d0)*t1, -127, 127), scale = d0. */
static inline float dsp_merge64_128(
    const int8_t t0[128], float d0,
    const int8_t t1[128], float d1,
    int8_t w_out[128]
) {
    const int8_t *p0 = t0;
    const int8_t *p1 = t1;
    float s0 = d0, s1 = d1;
    if (dsp_fabsf(s1) > dsp_fabsf(s0)) {
        p0 = t1; p1 = t0;
        s0 = d1; s1 = d0;
    }
    if (s0 == 0.0f) {
        for (uint32_t k = 0; k < 128U; ++k) w_out[k] = 0;
        return 0.0f;
    }
    int32_t r = dsp_round_f32_i32(64.0f * (s1 / s0));
    if (r > 63) r = 63;
    if (r < -63) r = -63;
    for (uint32_t k = 0; k < 128U; ++k) {
        int32_t v = ((int32_t)p0[k] << 6) + r * (int32_t)p1[k];
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        w_out[k] = (int8_t)v;
    }
    return s0;
}

#if defined(__clang__)
#pragma clang fp contract(off)
#endif
static __attribute__((noinline)) void dsp_rot_block_f32(float *buf, uint32_t n, const int8_t *signs, float inv_sqrt_n) {
    if (signs) {
        for (uint32_t i = 0; i < n; ++i) {
            if (signs[i] < 0) buf[i] = -buf[i];
        }
    }
    for (uint32_t h = 1U; h < n; h <<= 1U) {
        uint32_t step = h << 1U;
        for (uint32_t i = 0; i < n; i += step) {
            for (uint32_t j = 0; j < h; ++j) {
                float a = buf[i + j];
                float b = buf[i + j + h];
                buf[i + j] = a + b;
                buf[i + j + h] = a - b;
            }
        }
    }
    for (uint32_t i = 0; i < n; ++i) buf[i] = buf[i] * inv_sqrt_n;
}

#if defined(__clang__)
#pragma clang fp contract(off)
#endif
static __attribute__((noinline)) void dsp_quant_row_f32(
    const float *xr, uint32_t dim, uint32_t grain,
    int8_t *out_q, float *out_sc
) {
    uint32_t nb = dim >> 7U;
    if (grain == 0U) {
        float amax = 0.0f;
        for (uint32_t i = 0; i < dim; ++i) {
            float a = dsp_fabsf(xr[i]);
            if (a > amax) amax = a;
        }
        uint32_t au; memcpy(&au, &amax, 4);
        int z = (amax == 0.0f || (au & 0x7FFFFFFFU) >= 0x7F800000U);
        float sc = z ? 0.0f : (amax / 127.0f);
        float inv = z ? 0.0f : (127.0f / amax);
        out_sc[0] = sc;
        for (uint32_t i = 0; i < dim; ++i) out_q[i] = z ? 0 : dsp_quant_rne_clamp127(xr[i] * inv);
    } else if (grain == 1U) {
        for (uint32_t b = 0; b < nb; ++b) {
            const float *src = xr + (b << 7U);
            int8_t *dst = out_q + (b << 7U);
            float amax = 0.0f;
            for (uint32_t i = 0; i < 128U; ++i) {
                float a = dsp_fabsf(src[i]);
                if (a > amax) amax = a;
            }
            uint32_t au; memcpy(&au, &amax, 4);
            int z = (amax == 0.0f || (au & 0x7FFFFFFFU) >= 0x7F800000U);
            float sc = z ? 0.0f : (amax / 127.0f);
            float inv = z ? 0.0f : (127.0f / amax);
            out_sc[b] = sc;
            for (uint32_t i = 0; i < 128U; ++i) dst[i] = z ? 0 : dsp_quant_rne_clamp127(src[i] * inv);
        }
    } else {
        uint32_t n32 = dim >> 5U;
        for (uint32_t g = 0; g < n32; ++g) {
            const float *src = xr + (g << 5U);
            int8_t *dst = out_q + (g << 5U);
            float amax = 0.0f;
            for (uint32_t i = 0; i < 32U; ++i) {
                float a = dsp_fabsf(src[i]);
                if (a > amax) amax = a;
            }
            uint32_t au; memcpy(&au, &amax, 4);
            int z = (amax == 0.0f || (au & 0x7FFFFFFFU) >= 0x7F800000U);
            float sc = z ? 0.0f : (amax / 127.0f);
            float inv = z ? 0.0f : (127.0f / amax);
            out_sc[g] = sc;
            for (uint32_t i = 0; i < 32U; ++i) dst[i] = z ? 0 : dsp_quant_rne_clamp127(src[i] * inv);
        }
    }
}

static __attribute__((noinline)) float dsp_unpack_ptq128_trits(const uint8_t *blk, int8_t trits_128[128]) {
    static const uint8_t pow3[5] = { 1U, 3U, 9U, 27U, 81U };
    for (uint32_t m = 0; m < 16U; ++m) {
        uint8_t b = blk[m];
        for (uint32_t n = 0; n < 5U; ++n) {
            uint8_t s = (uint8_t)(b * pow3[n]);
            trits_128[n * 16U + m] = (int8_t)((int32_t)(((uint32_t)s * 3U) >> 8U) - 1);
        }
    }
    for (uint32_t m = 0; m < 8U; ++m) {
        uint8_t b = blk[16U + m];
        for (uint32_t n = 0; n < 5U; ++n) {
            uint8_t s = (uint8_t)(b * pow3[n]);
            trits_128[80U + n * 8U + m] = (int8_t)((int32_t)(((uint32_t)s * 3U) >> 8U) - 1);
        }
    }
    for (uint32_t m = 0; m < 2U; ++m) {
        uint8_t b = blk[24U + m];
        for (uint32_t n = 0; n < 4U; ++n) {
            uint8_t s = (uint8_t)(b * pow3[n]);
            trits_128[120U + n * 2U + m] = (int8_t)((int32_t)(((uint32_t)s * 3U) >> 8U) - 1);
        }
    }
    uint16_t db = (uint16_t)((uint16_t)blk[26] | ((uint16_t)blk[27] << 8U));
    return dsp_fp16_to_f32(db);
}

/* 3-worker (or 1-worker) HVX vectorized unpack + VTCM packing for one 32-col N-tile across all nb x eff_planes. */
static void ts_int8_unpack_ntile_slice(uint32_t tid, uint32_t n_threads) {
    const uint8_t *B_ptq = g_pool.unp_b_ptq;
    uint32_t n0 = g_pool.unp_n0;
    uint32_t nb = g_pool.unp_nb;
    uint32_t uP = g_pool.unp_planes;
    uint32_t eff_p = g_pool.unp_eff_planes;
    uint32_t merge64 = g_pool.unp_merge64;
    int32_t hi_adj = g_pool.unp_hi_adj;
    size_t row_bytes = g_pool.unp_row_bytes;
    uint32_t total_groups = nb * eff_p;

    int8_t trits_tile[32][128] __attribute__((aligned(128)));
    int8_t trits_p1[8][128]    __attribute__((aligned(128)));
    const uint8_t *ptrs0[8];
    const uint8_t *ptrs1[8];

    for (uint32_t gi = tid; gi < total_groups; gi += n_threads) {
        uint32_t b = (eff_p == 2U) ? (gi >> 1U) : gi;
        uint32_t p = (eff_p == 2U) ? (gi & 1U) : 0U;
        float *d_out = g_pool.unp_d_out + (size_t)gi * 32U;

        if (merge64 && uP == 2U) {
            for (uint32_t cg = 0U; cg < 32U; cg += 8U) {
                for (uint32_t j = 0U; j < 8U; ++j) {
                    const uint8_t *base_pl = B_ptq + (size_t)(n0 + cg + j) * row_bytes + (size_t)b * 56U;
                    ptrs0[j] = base_pl;
                    ptrs1[j] = base_pl + 28U;
                }
                hvx_unpack_ptq128_8cols(ptrs0, &trits_tile[cg]);
                hvx_unpack_ptq128_8cols(ptrs1, trits_p1);
                for (uint32_t j = 0U; j < 8U; ++j) {
                    uint16_t d0b = (uint16_t)((uint16_t)ptrs0[j][26] | ((uint16_t)ptrs0[j][27] << 8U));
                    uint16_t d1b = (uint16_t)((uint16_t)ptrs1[j][26] | ((uint16_t)ptrs1[j][27] << 8U));
                    d_out[cg + j] = dsp_merge64_128(trits_tile[cg + j], dsp_fp16_to_f32(d0b),
                                                    trits_p1[j], dsp_fp16_to_f32(d1b),
                                                    trits_tile[cg + j]);
                }
            }
        } else {
            for (uint32_t cg = 0U; cg < 32U; cg += 8U) {
                for (uint32_t j = 0U; j < 8U; ++j) {
                    const uint8_t *pl = B_ptq + (size_t)(n0 + cg + j) * row_bytes + ((size_t)b * (size_t)uP + (size_t)p) * 28U;
                    ptrs0[j] = pl;
                    uint16_t db = (uint16_t)((uint16_t)pl[26] | ((uint16_t)pl[27] << 8U));
                    d_out[cg + j] = dsp_fp16_to_f32(db);
                }
                hvx_unpack_ptq128_8cols(ptrs0, &trits_tile[cg]);
            }
        }

        hmx_int8_pack_wgt_128x32_s8_ex(
            g_pool.unp_vtcm_wgt + (size_t)gi * HMX_I8_GROUP_WGT_BYTES,
            g_pool.unp_vtcm_bhi + (size_t)gi * HMX_I8_BIAS_BANK_BYTES,
            g_pool.unp_vtcm_blo + (size_t)gi * HMX_I8_BIAS_BANK_BYTES,
            (const int8_t (*)[128])trits_tile,
            hi_adj,
            (merge64 && uP == 2U) ? 1 : 0
        );
    }
}

static void ts_int8_prep_in_slice(uint32_t tid, uint32_t n_threads) {
    uint32_t n_rows = g_pool.prep_n_rows;
    uint32_t dim = g_pool.prep_dim;
    uint32_t rot = g_pool.prep_rot;
    uint32_t grain = g_pool.prep_grain;
    uint32_t sc_stride = (grain == 0U) ? 1U : (grain == 1U) ? (dim >> 7U) : (dim >> 5U);
    float inv_sq = dsp_inv_sqrt_pow2(rot);
    float row_buf[2048];
    if (dim > 2048U) return;

    for (uint32_t r = tid; r < n_rows; r += n_threads) {
        const uint16_t *src = g_pool.prep_x_bf16 + (size_t)r * dim;
        for (uint32_t i = 0; i < dim; ++i) row_buf[i] = dsp_bf16_to_f32(src[i]);
        if (rot > 0U) {
            for (uint32_t off = 0; off < dim; off += rot) {
                dsp_rot_block_f32(row_buf + off, rot, g_pool.prep_signs, inv_sq);
            }
        }
        dsp_quant_row_f32(row_buf, dim, grain,
                          g_pool.prep_out_i8 + (size_t)r * dim,
                          g_pool.prep_out_sc + (size_t)r * sc_stride);
    }
}

static void ts_int8_prep_mid_slice(uint32_t tid, uint32_t n_threads) {
    uint32_t n_rows = g_pool.prep_n_rows;
    uint32_t mi = g_pool.prep_dim;
    uint32_t rot = g_pool.prep_rot;
    uint32_t grain = g_pool.prep_grain;
    uint32_t sc_stride = (grain == 0U) ? 1U : (grain == 1U) ? (mi >> 7U) : (mi >> 5U);
    float inv_sq = dsp_inv_sqrt_pow2(rot);
    float row_buf[2048];
    if (mi > 2048U) return;

    for (uint32_t r = tid; r < n_rows; r += n_threads) {
        const float *gu = g_pool.prep_gu_f32 + (size_t)r * (mi << 1U);
        for (uint32_t c = 0; c < mi; ++c) {
            row_buf[c] = dsp_silu_f32(gu[c]) * gu[mi + c];
        }
        if (rot > 0U) {
            for (uint32_t off = 0; off < mi; off += rot) {
                dsp_rot_block_f32(row_buf + off, rot, g_pool.prep_signs, inv_sq);
            }
        }
        dsp_quant_row_f32(row_buf, mi, grain,
                          g_pool.prep_out_i8 + (size_t)r * mi,
                          g_pool.prep_out_sc + (size_t)r * sc_stride);
    }
}

static void ts_int8_f32_bf16_slice(uint32_t tid, uint32_t n_threads) {
    uint32_t n_rows = g_pool.prep_n_rows;
    uint32_t dim = g_pool.prep_dim;
    for (uint32_t r = tid; r < n_rows; r += n_threads) {
        const float *src = g_pool.prep_gu_f32 + (size_t)r * dim;
        uint16_t *dst = g_pool.prep_out_bf16 + (size_t)r * dim;
        for (uint32_t c = 0; c < dim; ++c) dst[c] = dsp_f32_to_bf16_rne(src[c]);
    }
}

/* Silicon self-test state (runs once per session in <50 us under HMX lock). */
static int g_hmx_i8_selftest = 0;   /* 0=untested, 1=HMX exact adj=0, 2=HMX exact adj=-128, 3=HMX fail->HVX */
static int32_t g_hmx_i8_hi_adj = 0;

/*
 * 1-tile HMX-vs-HVX silicon self-test: checks cvt.ub truncation vs rounding and :cm tile layout
 * across edge remainders lo in {0, 1, 127, 128, 129, 255}, positive/negative sums, and non-uniform
 * rows & columns. Must be called with HMX locked and >= 20 KB VTCM available at base_v.
 */
static int hmx_i8_selftest_once(uint8_t *base_v) {
    if (g_hmx_i8_selftest != 0) return g_hmx_i8_selftest;

    uint8_t *vtcm_act = base_v;
    uint8_t *vtcm_wgt = vtcm_act + HMX_I8_GROUP_ACT_BYTES;
    uint8_t *vtcm_bhi = vtcm_wgt + HMX_I8_GROUP_WGT_BYTES;
    uint8_t *vtcm_blo = vtcm_bhi + HMX_I8_BIAS_BANK_BYTES;
    uint8_t *vtcm_ohi = vtcm_bhi + 2048U;
    uint8_t *vtcm_olo = vtcm_ohi + HMX_I8_OUT_TILE_BYTES;

    static int8_t a_test[16][128] __attribute__((aligned(128)));
    static int8_t w_test[32][128] __attribute__((aligned(128)));
    int32_t ref[16][32];
    int32_t got[4][32] __attribute__((aligned(128)));

    /* Construct deterministic test patterns hitting lo in {0, 1, 127, 128, 129, 255} and +/-16256 */
    for (uint32_t r = 0U; r < 16U; ++r) {
        for (uint32_t k = 0U; k < 128U; ++k) {
            if (r == 0U) a_test[r][k] = 127;
            else if (r == 1U) a_test[r][k] = -127;
            else if (r == 2U) a_test[r][k] = (k == 0U) ? 127 : 0;
            else if (r == 3U) a_test[r][k] = (k < 2U) ? 64 : 0; /* sum = 128 -> lo=128 */
            else if (r == 4U) a_test[r][k] = (k == 0U) ? 127 : (k == 1U) ? 2 : 0; /* 129 */
            else if (r == 5U) a_test[r][k] = (k < 3U) ? 85 : 0; /* 255 */
            else if (r == 6U) a_test[r][k] = (k < 3U) ? -85 : 0; /* -255 */
            else a_test[r][k] = (int8_t)(((int32_t)((r * 37U + k * 13U) & 0xFFU)) - 127);
            if (a_test[r][k] == -128) a_test[r][k] = -127;
        }
    }
    for (uint32_t c = 0U; c < 32U; ++c) {
        for (uint32_t k = 0U; k < 128U; ++k) {
            if (c == 0U) w_test[c][k] = 1;
            else if (c == 1U) w_test[c][k] = -1;
            else {
                uint32_t v = (c * 7U + k * 5U) & 3U;
                w_test[c][k] = (v == 0U) ? -1 : (v == 1U) ? 0 : 1;
            }
        }
    }
    for (uint32_t r = 0U; r < 16U; ++r) {
        for (uint32_t c = 0U; c < 32U; ++c) {
            ref[r][c] = hvx_dot128_s8s8(w_test[c], a_test[r]);
        }
    }

    hmx_int8_pack_act_64x128_u8(vtcm_act, &a_test[0][0], 16U, 128U, 0U, 0U);
    const HVX_Vector v_sign80 = Q6_Vb_vsplat_R(0x80);

    static const int32_t try_adj[2] = { 0, -128 };
    for (int ai = 0; ai < 2; ++ai) {
        hmx_int8_pack_wgt_128x32_s8_ex(vtcm_wgt, vtcm_bhi, vtcm_blo, (const int8_t (*)[128])w_test, try_adj[ai], 0);
        hmx_int8_mpy_128k_group(vtcm_act, vtcm_wgt, vtcm_bhi, vtcm_blo, vtcm_ohi, vtcm_olo);
        (void)*(volatile uint8_t *)vtcm_olo;
        const HVX_Vector *v_hi_tiles = (const HVX_Vector *)vtcm_ohi;
        const HVX_Vector *v_lo_tiles = (const HVX_Vector *)vtcm_olo;
        int ok = 1;
        for (uint32_t rg = 0U; rg < 4U && ok; ++rg) {
            HVX_Vector v_hi_s8 = Q6_V_vxor_VV(v_hi_tiles[rg], v_sign80);
            HVX_Vector v_lo_u8 = v_lo_tiles[rg];
            HVX_VectorPair vp_i16 = Q6_W_vshuff_VVR(v_hi_s8, v_lo_u8, -1);
            HVX_VectorPair vp_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));
            HVX_VectorPair vp_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));
            *(HVX_Vector *)got[0] = Q6_V_lo_W(vp_01);
            *(HVX_Vector *)got[1] = Q6_V_hi_W(vp_01);
            *(HVX_Vector *)got[2] = Q6_V_lo_W(vp_23);
            *(HVX_Vector *)got[3] = Q6_V_hi_W(vp_23);
            for (uint32_t qr = 0U; qr < 4U && ok; ++qr) {
                uint32_t r = (rg << 2U) + qr;
                for (uint32_t c = 0U; c < 32U; ++c) {
                    if (got[qr][c] != ref[r][c]) { ok = 0; break; }
                }
            }
        }
        if (ok) {
            g_hmx_i8_hi_adj = try_adj[ai];
            g_hmx_i8_selftest = (ai == 0) ? 1 : 2;
            return g_hmx_i8_selftest;
        }
    }
    g_hmx_i8_selftest = 3;
    return g_hmx_i8_selftest;
}

static bool hmx_lock_acquire(unsigned int **out_busy, compute_res_hmx_mutex_t *out_mutex) {
    *out_busy = NULL;
    memset(out_mutex, 0, sizeof(*out_mutex));
    if (g_lkind == LOCK_4) {
        if (HAP_compute_res_hmx_lock4(g_ctx_id, out_busy, 100000) == AEE_SUCCESS && *out_busy) {
            *(volatile unsigned int *)(*out_busy) = 1U;
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            return true;
        }
        return false;
    } else if (g_lkind == LOCK_3) {
        if (HAP_compute_res_hmx_lock3(g_ctx_id, HAP_COMPUTE_RES_HMX_NON_SHARED, out_mutex, 100000) == AEE_SUCCESS && out_mutex->lock) {
            out_mutex->lock(out_mutex->mutex);
            return true;
        }
        return false;
    } else {
        return (HAP_compute_res_hmx_lock(g_ctx_id) == AEE_SUCCESS);
    }
}

static void hmx_lock_release(unsigned int *hmx_busy, compute_res_hmx_mutex_t *hmx_mutex) {
    if (g_lkind == LOCK_4) {
        if (hmx_busy) {
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            *(volatile unsigned int *)hmx_busy = 0U;
        }
        HAP_compute_res_hmx_unlock4(g_ctx_id, hmx_busy);
    } else if (g_lkind == LOCK_3) {
        if (hmx_mutex->unlock) hmx_mutex->unlock(hmx_mutex->mutex);
        HAP_compute_res_hmx_unlock3(g_ctx_id, HAP_COMPUTE_RES_HMX_NON_SHARED, hmx_mutex);
    } else {
        HAP_compute_res_hmx_unlock(g_ctx_id);
    }
}

/*
 * Pipelined Hexagon v81 HMX INT8 GEMM (caller holds HMX lock!).
 * Uses 3 persistent HVX workers to unpack the next 32-col N-tile into double-buffered VTCM
 * concurrently while the main thread blasts HMX packets on the current N-tile.
 */
typedef struct {
    uint64_t unpack_cyc;
    uint64_t hmx_cyc;
    uint64_t readout_cyc;
} HmxI8CycleStats;

/*
 * Real Hexagon V79/V81 W8A8 HMX GEMM with:
 *   - 4-thread prologue weight unpack + 3-worker double-buffered HVX weight unpack pipelined with HMX;
 *   - VTCM-resident 32-wide HVX Vsf non-FMA exact FP32 accumulation (0 ULP vs Piece 0, 1x write-only DDR flush
 *     instead of 32x scalar DDR read-modify-writes);
 *   - Hardware upcycle per-phase telemetry.
 */
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
static int run_ts_int8_hmx_locked(
    const int8_t *a_s8,
    const float *A_sc,
    const uint8_t *B_ptq,
    float *C_f32,
    uint32_t uM,
    uint32_t uK,
    uint32_t uN,
    uint32_t uP,
    uint32_t grain,
    uint32_t merge64,
    uint32_t *out_tiles,
    HmxI8CycleStats *cstats
) {
    uint32_t nb = uK >> 7U;
    uint32_t eff_p = (merge64 && uP == 2U) ? 1U : uP;
    uint32_t n_groups = nb * eff_p;
    size_t row_bytes = (size_t)nb * (size_t)uP * 28U;
    size_t a_mtile_bytes = (size_t)nb * HMX_I8_GROUP_ACT_BYTES;
    size_t c_mtile_bytes = 64U * 32U * sizeof(float); /* 8192 B per 64-row x 32-col VTCM accumulator tile */
    size_t mtile_total_bytes = a_mtile_bytes + c_mtile_bytes;

    /* Per double-buffer N-tile slot in VTCM: wgt (n_groups*4096) + bias_hi (n_groups*256) + bias_lo (n_groups*256) */
    size_t slot_wgt_bytes = (size_t)n_groups * HMX_I8_GROUP_WGT_BYTES;
    size_t slot_bias_bytes = (size_t)n_groups * HMX_I8_BIAS_BANK_BYTES;
    size_t slot_total_bytes = (slot_wgt_bytes + 2U * slot_bias_bytes + 2047U) & ~(size_t)2047U;
    /* Two N-tile slots + out_hi/out_lo (4096 B) + alignment slack (4096 B) */
    size_t fixed_bytes = 2U * slot_total_bytes + 8192U;
    if (g_vtcm_size < mtile_total_bytes + fixed_bytes) return AEE_ENOMEMORY;

    uint32_t total_mtiles = (uM + 63U) >> 6U;
    uint32_t blk_mtiles = 0U;
    size_t rem_vtcm = g_vtcm_size - fixed_bytes;
    while (rem_vtcm >= mtile_total_bytes && blk_mtiles < total_mtiles) {
        rem_vtcm -= mtile_total_bytes;
        blk_mtiles++;
    }
    if (blk_mtiles == 0U) return AEE_ENOMEMORY;

    uintptr_t base_v = ((uintptr_t)g_vtcm + 2047U) & ~(uintptr_t)2047U;
    uint8_t *vtcm_act_all = (uint8_t *)base_v;
    size_t a_all_bytes = (size_t)blk_mtiles * a_mtile_bytes;
    uint8_t *vtcm_slot[2];
    vtcm_slot[0] = (uint8_t *)(((uintptr_t)(vtcm_act_all + a_all_bytes) + 2047U) & ~(uintptr_t)2047U);
    vtcm_slot[1] = vtcm_slot[0] + slot_total_bytes;
    uint8_t *vtcm_out_hi = vtcm_slot[1] + slot_total_bytes;
    uint8_t *vtcm_out_lo = vtcm_out_hi + HMX_I8_OUT_TILE_BYTES;
    HVX_Vector *vtcm_c_vec = (HVX_Vector *)(vtcm_out_lo + HMX_I8_OUT_TILE_BYTES);

    static float d_slots[2][32 * 32] __attribute__((aligned(128))); /* up to 32 groups x 32 cols = 1024 floats */
    if (n_groups > 32U) return AEE_EBADPARM;

    const HVX_Vector v_sign80 = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_zero = Q6_V_vzero();
    uint32_t n_ntiles = uN >> 5U;
    uint32_t m_blk_rows = blk_mtiles << 6U;

    for (uint32_t m0 = 0U; m0 < uM; m0 += m_blk_rows) {
        uint32_t m_cur = uM - m0;
        if (m_cur > m_blk_rows) m_cur = m_blk_rows;
        uint32_t n_mtiles = (m_cur + 63U) >> 6U;

        /* Pack 64-row activation.ub SM tiles (q_u8 = q_i8 ^ 0x80) once for all N tiles */
        uint64_t tu0 = cstats ? dsp_read_upcycle() : 0U;
        for (uint32_t mi = 0U; mi < n_mtiles; ++mi) {
            uint32_t row0 = m0 + (mi << 6U);
            for (uint32_t b = 0U; b < nb; ++b) {
                uint8_t *dst_a = vtcm_act_all + (size_t)mi * a_mtile_bytes + (size_t)b * HMX_I8_GROUP_ACT_BYTES;
                hmx_int8_pack_act_64x128_u8(dst_a, a_s8, uM, uK, row0, b);
            }
        }

        /* Prologue: unpack N-tile 0 into VTCM slot 0 using all 4 HVX threads (main + 3 workers)! */
        g_pool.unp_b_ptq = B_ptq;
        g_pool.unp_n0 = 0U;
        g_pool.unp_nb = nb;
        g_pool.unp_planes = uP;
        g_pool.unp_eff_planes = eff_p;
        g_pool.unp_merge64 = merge64;
        g_pool.unp_hi_adj = g_hmx_i8_hi_adj;
        g_pool.unp_row_bytes = row_bytes;
        g_pool.unp_vtcm_wgt = vtcm_slot[0];
        g_pool.unp_vtcm_bhi = vtcm_slot[0] + slot_wgt_bytes;
        g_pool.unp_vtcm_blo = vtcm_slot[0] + slot_wgt_bytes + slot_bias_bytes;
        g_pool.unp_d_out = d_slots[0];
        if (g_n_workers > 0U) {
            pool_kick(JOB_TS_INT8_UNPACK4);
            ts_int8_unpack_ntile_slice(0U, g_n_workers + 1U);
            pool_wait();
        } else {
            ts_int8_unpack_ntile_slice(0U, 1U);
        }
        if (cstats) cstats->unpack_cyc += (dsp_read_upcycle() - tu0);

        for (uint32_t nt = 0U; nt < n_ntiles; ++nt) {
            uint32_t cur_slot = nt & 1U;
            uint32_t nxt_slot = cur_slot ^ 1U;
            uint32_t n0 = nt << 5U;

            /* Overlap: kick 3 persistent HVX workers to unpack N-tile nt+1 into nxt_slot while main thread runs HMX! */
            bool kicked_next = false;
            if (nt + 1U < n_ntiles) {
                uint32_t next_n0 = (nt + 1U) << 5U;
                hex_l2fetch_rows(B_ptq + (size_t)next_n0 * row_bytes, (uint32_t)row_bytes, 32U);
                g_pool.unp_n0 = next_n0;
                g_pool.unp_vtcm_wgt = vtcm_slot[nxt_slot];
                g_pool.unp_vtcm_bhi = vtcm_slot[nxt_slot] + slot_wgt_bytes;
                g_pool.unp_vtcm_blo = vtcm_slot[nxt_slot] + slot_wgt_bytes + slot_bias_bytes;
                g_pool.unp_d_out = d_slots[nxt_slot];
                if (g_n_workers > 0U) {
                    pool_kick(JOB_TS_INT8_UNPACK3);
                    kicked_next = true;
                }
            }

            /* Zero VTCM-resident 32-col FP32 accumulators (m_cur HVX vectors, 0 DDR traffic). */
            for (uint32_t r = 0U; r < m_cur; ++r) {
                vtcm_c_vec[r] = v_zero;
            }

            const uint8_t *slot_wgt = vtcm_slot[cur_slot];
            const uint8_t *slot_bhi = slot_wgt + slot_wgt_bytes;
            const uint8_t *slot_blo = slot_bhi + slot_bias_bytes;
            const float *slot_d = d_slots[cur_slot];

            for (uint32_t gi = 0U; gi < n_groups; ++gi) {
                uint32_t b = (eff_p == 2U) ? (gi >> 1U) : gi;
                const uint8_t *wgt_g = slot_wgt + (size_t)gi * HMX_I8_GROUP_WGT_BYTES;
                const uint8_t *bhi_g = slot_bhi + (size_t)gi * HMX_I8_BIAS_BANK_BYTES;
                const uint8_t *blo_g = slot_blo + (size_t)gi * HMX_I8_BIAS_BANK_BYTES;
                const HVX_Vector v_d_sf = *(const HVX_Vector *)(slot_d + (size_t)gi * 32U);

                for (uint32_t mi = 0U; mi < n_mtiles; ++mi) {
                    const uint8_t *act_b = vtcm_act_all + (size_t)mi * a_mtile_bytes + (size_t)b * HMX_I8_GROUP_ACT_BYTES;
                    uint64_t tm0 = cstats ? dsp_read_upcycle() : 0U;
                    hmx_int8_mpy_128k_group(act_b, wgt_g, bhi_g, blo_g, vtcm_out_hi, vtcm_out_lo);
                    if (out_tiles) (*out_tiles)++;

                    (void)*(volatile uint8_t *)vtcm_out_lo;
                    uint64_t tm1 = cstats ? dsp_read_upcycle() : 0U;
                    const HVX_Vector *v_hi_tiles = (const HVX_Vector *)vtcm_out_hi;
                    const HVX_Vector *v_lo_tiles = (const HVX_Vector *)vtcm_out_lo;
                    uint32_t row0 = m0 + (mi << 6U);
                    uint32_t nrows = uM - row0;
                    if (nrows > 64U) nrows = 64U;
                    uint32_t n_quads = (nrows + 3U) >> 2U;

                    for (uint32_t rg = 0U; rg < n_quads; ++rg) {
                        HVX_Vector v_hi_s8 = Q6_V_vxor_VV(v_hi_tiles[rg], v_sign80);
                        HVX_Vector v_lo_u8 = v_lo_tiles[rg];
                        HVX_VectorPair vp_i16 = Q6_W_vshuff_VVR(v_hi_s8, v_lo_u8, -1);
                        HVX_VectorPair vp_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));
                        HVX_VectorPair vp_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));
                        HVX_Vector v_s[4] = {
                            Q6_V_lo_W(vp_01), Q6_V_hi_W(vp_01),
                            Q6_V_lo_W(vp_23), Q6_V_hi_W(vp_23)
                        };

                        uint32_t rbase = row0 + (rg << 2U);
                        uint32_t qrows = nrows - (rg << 2U);
                        if (qrows > 4U) qrows = 4U;
                        for (uint32_t qr = 0U; qr < qrows; ++qr) {
                            uint32_t m = rbase + qr;
                            uint32_t row_in_blk = m - m0;
                            float sa = (grain == 0U) ? A_sc[m]
                                     : (grain == 1U) ? A_sc[(size_t)m * (size_t)nb + (size_t)b]
                                     : A_sc[0];
                            uint32_t sa_bits;
                            memcpy(&sa_bits, &sa, 4);
                            /* Exact non-FMA IEEE-754 order matching Piece 0: acc + ((float)sum * (d * sa)). */
                            HVX_Vector v_sc_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_d_sf, Q6_V_vsplat_R(sa_bits)));
                            HVX_Vector v_prod_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_s[qr]), v_sc_sf));
                            vtcm_c_vec[row_in_blk] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vtcm_c_vec[row_in_blk], v_prod_sf));
                        }
                    }
                    if (cstats) {
                        uint64_t tm2 = dsp_read_upcycle();
                        cstats->hmx_cyc += (tm1 - tm0);
                        cstats->readout_cyc += (tm2 - tm1);
                    }
                }
            }

            /* Flush accumulated VTCM FP32 vectors to DDR ONCE per (m_blk, nt) (write-only, 32x less DDR traffic). */
            uint64_t tf0 = cstats ? dsp_read_upcycle() : 0U;
            for (uint32_t r = 0U; r < m_cur; ++r) {
                *(HVX_UVector *)(C_f32 + (size_t)(m0 + r) * (size_t)uN + (size_t)n0) = vtcm_c_vec[r];
            }
            if (cstats) cstats->readout_cyc += (dsp_read_upcycle() - tf0);

            uint64_t tw0 = cstats ? dsp_read_upcycle() : 0U;
            if (kicked_next) {
                pool_wait();
            } else if (nt + 1U < n_ntiles) {
                ts_int8_unpack_ntile_slice(0U, 1U);
            }
            if (cstats) cstats->unpack_cyc += (dsp_read_upcycle() - tw0);
        }
    }
    return AEE_SUCCESS;
}

/*
 * 4-thread HVX parallel fallback (supports both exact 2-pass and lossless 1-pass merge64!).
 */
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
static void ts_int8_hvx_slice(uint32_t tid, uint32_t n_threads) {
    const int8_t *a_s8 = g_pool.ts_a_s8;
    const float *A_sc = g_pool.ts_a_sc;
    const uint8_t *B_ptq = g_pool.ts_b_ptq;
    float *C_f32 = g_pool.ts_c_f32;
    uint32_t uM = g_pool.ts_M;
    uint32_t uK = g_pool.ts_K;
    uint32_t uN = g_pool.ts_N;
    uint32_t uP = g_pool.ts_planes;
    uint32_t grain = g_pool.ts_grain;
    uint32_t merge64 = g_pool.ts_merge64;
    uint32_t nb = uK >> 7U;
    size_t row_bytes = (size_t)nb * (size_t)uP * 28U;

    uint32_t n0 = 0U, n1 = uN;
    if (n_threads == 4U) {
        uint32_t q = uN >> 2U;
        n0 = tid * q;
        n1 = (tid == 3U) ? uN : (n0 + q);
    } else if (n_threads == 2U) {
        uint32_t q = uN >> 1U;
        n0 = (tid == 0U) ? 0U : q;
        n1 = (tid == 0U) ? q : uN;
    } else if (n_threads == 3U) {
        uint32_t q = (uint32_t)(((uint64_t)uN * 0x55555556ULL) >> 32U);
        n0 = tid * q;
        n1 = (tid == 2U) ? uN : (n0 + q);
    }
    if (n0 >= n1) return;

    int8_t trits_128[128] __attribute__((aligned(128)));
    int8_t trits_p1[128]  __attribute__((aligned(128)));
    uint32_t eff_p = (merge64 && uP == 2U) ? 1U : uP;

    for (uint32_t n = n0; n < n1; ++n) {
        const uint8_t *w_row = B_ptq + (size_t)n * row_bytes;
        if (n + 1U < n1) {
            hex_l2fetch_rows(w_row + row_bytes, (uint32_t)row_bytes, 1U);
        }
        for (uint32_t b = 0U; b < nb; ++b) {
            size_t k_off = (size_t)b << 7U;
            for (uint32_t p = 0U; p < eff_p; ++p) {
                float d;
                if (merge64 && uP == 2U) {
                    const uint8_t *pl0 = w_row + (size_t)b * 56U;
                    float d0 = dsp_unpack_ptq128_trits(pl0, trits_128);
                    float d1 = dsp_unpack_ptq128_trits(pl0 + 28U, trits_p1);
                    d = dsp_merge64_128(trits_128, d0, trits_p1, d1, trits_128) * 0.015625f; /* / 64.0f */
                } else {
                    const uint8_t *pl = w_row + ((size_t)b * (size_t)uP + (size_t)p) * 28U;
                    d = dsp_unpack_ptq128_trits(pl, trits_128);
                }
                if (grain != 2U) {
                    HVX_Vector vt = *(const HVX_Vector *)trits_128;
                    uint32_t m = 0U;
                    for (; m + 4U <= uM; m += 4U) {
                        const int8_t *p0 = a_s8 + (size_t)(m + 0U) * (size_t)uK + k_off;
                        const int8_t *p1 = a_s8 + (size_t)(m + 1U) * (size_t)uK + k_off;
                        const int8_t *p2 = a_s8 + (size_t)(m + 2U) * (size_t)uK + k_off;
                        const int8_t *p3 = a_s8 + (size_t)(m + 3U) * (size_t)uK + k_off;
                        HVX_Vector va0 = Q6_Vw_vrmpy_VbVb(vt, *(const HVX_UVector *)p0);
                        HVX_Vector va1 = Q6_Vw_vrmpy_VbVb(vt, *(const HVX_UVector *)p1);
                        HVX_Vector va2 = Q6_Vw_vrmpy_VbVb(vt, *(const HVX_UVector *)p2);
                        HVX_Vector va3 = Q6_Vw_vrmpy_VbVb(vt, *(const HVX_UVector *)p3);
                        va0 = Q6_Vw_vadd_VwVw(va0, Q6_V_vror_VR(va0, 64));
                        va1 = Q6_Vw_vadd_VwVw(va1, Q6_V_vror_VR(va1, 64));
                        va2 = Q6_Vw_vadd_VwVw(va2, Q6_V_vror_VR(va2, 64));
                        va3 = Q6_Vw_vadd_VwVw(va3, Q6_V_vror_VR(va3, 64));
                        va0 = Q6_Vw_vadd_VwVw(va0, Q6_V_vror_VR(va0, 32));
                        va1 = Q6_Vw_vadd_VwVw(va1, Q6_V_vror_VR(va1, 32));
                        va2 = Q6_Vw_vadd_VwVw(va2, Q6_V_vror_VR(va2, 32));
                        va3 = Q6_Vw_vadd_VwVw(va3, Q6_V_vror_VR(va3, 32));
                        va0 = Q6_Vw_vadd_VwVw(va0, Q6_V_vror_VR(va0, 16));
                        va1 = Q6_Vw_vadd_VwVw(va1, Q6_V_vror_VR(va1, 16));
                        va2 = Q6_Vw_vadd_VwVw(va2, Q6_V_vror_VR(va2, 16));
                        va3 = Q6_Vw_vadd_VwVw(va3, Q6_V_vror_VR(va3, 16));
                        va0 = Q6_Vw_vadd_VwVw(va0, Q6_V_vror_VR(va0, 8));
                        va1 = Q6_Vw_vadd_VwVw(va1, Q6_V_vror_VR(va1, 8));
                        va2 = Q6_Vw_vadd_VwVw(va2, Q6_V_vror_VR(va2, 8));
                        va3 = Q6_Vw_vadd_VwVw(va3, Q6_V_vror_VR(va3, 8));
                        va0 = Q6_Vw_vadd_VwVw(va0, Q6_V_vror_VR(va0, 4));
                        va1 = Q6_Vw_vadd_VwVw(va1, Q6_V_vror_VR(va1, 4));
                        va2 = Q6_Vw_vadd_VwVw(va2, Q6_V_vror_VR(va2, 4));
                        va3 = Q6_Vw_vadd_VwVw(va3, Q6_V_vror_VR(va3, 4));
                        int32_t s[4] = {
                            Q6_R_vextract_VR(va0, 0), Q6_R_vextract_VR(va1, 0),
                            Q6_R_vextract_VR(va2, 0), Q6_R_vextract_VR(va3, 0)
                        };
                        for (uint32_t k = 0U; k < 4U; ++k) {
                            uint32_t mk = m + k;
                            float sa = (grain == 0U) ? A_sc[mk]
                                     : (grain == 1U) ? A_sc[(size_t)mk * (size_t)nb + (size_t)b]
                                     : A_sc[0];
                            float term = (float)s[k] * (d * sa);
                            C_f32[(size_t)mk * (size_t)uN + (size_t)n] =
                                C_f32[(size_t)mk * (size_t)uN + (size_t)n] + term;
                        }
                    }
                    for (; m < uM; ++m) {
                        const int8_t *qb = a_s8 + (size_t)m * (size_t)uK + k_off;
                        HVX_Vector vacc = Q6_Vw_vrmpy_VbVb(vt, *(const HVX_UVector *)qb);
                        vacc = Q6_Vw_vadd_VwVw(vacc, Q6_V_vror_VR(vacc, 64));
                        vacc = Q6_Vw_vadd_VwVw(vacc, Q6_V_vror_VR(vacc, 32));
                        vacc = Q6_Vw_vadd_VwVw(vacc, Q6_V_vror_VR(vacc, 16));
                        vacc = Q6_Vw_vadd_VwVw(vacc, Q6_V_vror_VR(vacc, 8));
                        vacc = Q6_Vw_vadd_VwVw(vacc, Q6_V_vror_VR(vacc, 4));
                        int32_t sum128 = Q6_R_vextract_VR(vacc, 0);
                        float sa = (grain == 0U) ? A_sc[m]
                                 : (grain == 1U) ? A_sc[(size_t)m * (size_t)nb + (size_t)b]
                                 : A_sc[0];
                        float term = (float)sum128 * (d * sa);
                        C_f32[(size_t)m * (size_t)uN + (size_t)n] =
                            C_f32[(size_t)m * (size_t)uN + (size_t)n] + term;
                    }
                } else {
                    for (uint32_t m = 0U; m < uM; ++m) {
                        const int8_t *qb = a_s8 + (size_t)m * (size_t)uK + k_off;
                        float acc = C_f32[(size_t)m * (size_t)uN + (size_t)n];
                        const float *scm = A_sc + ((size_t)m * (size_t)nb + (size_t)b) * 4U;
                        for (uint32_t sb = 0U; sb < 4U; ++sb) {
                            uint32_t k0 = sb << 5U;
                            int32_t s32 = 0;
                            for (uint32_t j = 0U; j < 32U; ++j) {
                                s32 += (int32_t)trits_128[k0 + j] * (int32_t)qb[k0 + j];
                            }
                            float term = (float)s32 * (d * scm[sb]);
                            acc = acc + term;
                        }
                        C_f32[(size_t)m * (size_t)uN + (size_t)n] = acc;
                    }
                }
            }
        }
    }
}

static void run_ts_int8_hvx_4thr(
    const int8_t *a_s8, const float *A_sc, const uint8_t *B_ptq, float *C_f32,
    uint32_t uM, uint32_t uK, uint32_t uN, uint32_t uP, uint32_t grain, uint32_t merge64
) {
    if (g_n_workers == 0U) pool_start();
    g_pool.ts_a_s8 = a_s8;
    g_pool.ts_a_sc = A_sc;
    g_pool.ts_b_ptq = B_ptq;
    g_pool.ts_c_f32 = C_f32;
    g_pool.ts_M = uM;
    g_pool.ts_K = uK;
    g_pool.ts_N = uN;
    g_pool.ts_planes = uP;
    g_pool.ts_grain = grain;
    g_pool.ts_merge64 = merge64;
    if (g_n_workers > 0U && uN >= 16U) {
        pool_kick(JOB_TS_INT8_HVX);
        ts_int8_hvx_slice(0U, g_n_workers + 1U);
        pool_wait();
    } else {
        ts_int8_hvx_slice(0U, 1U);
    }
}

int hmx_prefill_gemm_ts_int8(
    const unsigned char *A_i8, int A_i8Len,
    const float *A_sc, int A_scLen,
    const unsigned char *B_ptq, int B_ptqLen,
    float *C_f32, int C_f32Len,
    int M, int K, int N, int planes, int grain, int pass_mode
) {
    if (M <= 0 || K <= 0 || N <= 0 || (K & 127) != 0 || (planes != 1 && planes != 2)) return AEE_EBADPARM;
    if (grain < 0 || grain > 3) return AEE_EBADPARM;

    uint32_t uM = (uint32_t)M;
    uint32_t uK = (uint32_t)K;
    uint32_t uN = (uint32_t)N;
    uint32_t uP = (uint32_t)planes;
    uint32_t nb = uK >> 7U;
    size_t row_bytes = (size_t)nb * (size_t)uP * 28U;
    size_t need_a = (size_t)uM * (size_t)uK;
    size_t need_b = (size_t)uN * row_bytes;
    size_t need_c = (size_t)uM * (size_t)uN;
    size_t need_sc = (grain == 0) ? (size_t)uM
                   : (grain == 1) ? ((size_t)uM * (size_t)nb)
                   : (grain == 2) ? ((size_t)uM * (size_t)(nb << 2U))
                   : 1U;
    if ((size_t)A_i8Len < need_a || (size_t)A_scLen < need_sc ||
        (size_t)B_ptqLen < need_b || (size_t)C_f32Len < need_c) {
        return AEE_EBADPARM;
    }

    const int8_t *a_s8 = (const int8_t *)A_i8;
    for (size_t i = 0; i < need_c; ++i) C_f32[i] = 0.0f;

    uint32_t merge64 = ((pass_mode & 4) != 0) ? 1U : 0U;
    if ((pass_mode & 2) == 0 && grain != 2 && (uN & 31U) == 0U) {
        if (g_ctx_id == 0 || !g_vtcm) {
            int dummy = 0;
            (void)hmx_prefill_open_session(&dummy);
        }
        if (g_ctx_id != 0 && g_vtcm && g_vtcm_size >= 32768U) {
            unsigned int *hmx_busy = NULL;
            compute_res_hmx_mutex_t hmx_mutex;
            if (hmx_lock_acquire(&hmx_busy, &hmx_mutex)) {
                uintptr_t base_v = ((uintptr_t)g_vtcm + 2047U) & ~(uintptr_t)2047U;
                int st = ((pass_mode & 8) != 0) ? 1 : hmx_i8_selftest_once((uint8_t *)base_v);
                int hrc = AEE_EFAILED;
                if (st == 1 || st == 2) {
                    hrc = run_ts_int8_hmx_locked(a_s8, A_sc, B_ptq, C_f32, uM, uK, uN, uP, (uint32_t)grain, merge64, NULL, NULL);
                }
                hmx_lock_release(hmx_busy, &hmx_mutex);
                if (hrc == AEE_SUCCESS) return AEE_SUCCESS;
                for (size_t i = 0; i < need_c; ++i) C_f32[i] = 0.0f;
            }
        }
    }

    run_ts_int8_hvx_4thr(a_s8, A_sc, B_ptq, C_f32, uM, uK, uN, uP, (uint32_t)grain, merge64);
    return AEE_SUCCESS;
}

/* ---- Method 6: Batched fused-expert NPU INT8 (1 FastRPC call per batch/layer) ---- */

static int8_t *g_tb_a_all = NULL;
static float  *g_tb_a_sc  = NULL;
static size_t  g_tb_ntok_cap = 0;
static int8_t *g_tb_exp_a = NULL;
static float  *g_tb_exp_sc = NULL;
static float  *g_tb_gu_f32 = NULL;
static int8_t *g_tb_h_i8  = NULL;
static float  *g_tb_h_sc  = NULL;
static float  *g_tb_dn_f32 = NULL;
static size_t  g_tb_maxm_cap = 0;
static uint32_t g_tb_dim_d = 0, g_tb_dim_mi = 0;

static void ts_batch_free_scratch(void) {
    free(g_tb_a_all); g_tb_a_all = NULL;
    free(g_tb_a_sc);  g_tb_a_sc = NULL;
    free(g_tb_exp_a); g_tb_exp_a = NULL;
    free(g_tb_exp_sc); g_tb_exp_sc = NULL;
    free(g_tb_gu_f32); g_tb_gu_f32 = NULL;
    free(g_tb_h_i8);  g_tb_h_i8 = NULL;
    free(g_tb_h_sc);  g_tb_h_sc = NULL;
    free(g_tb_dn_f32); g_tb_dn_f32 = NULL;
    g_tb_ntok_cap = 0;
    g_tb_maxm_cap = 0;
    g_tb_dim_d = 0;
    g_tb_dim_mi = 0;
}

static int ts_batch_ensure_scratch(uint32_t n_tok, uint32_t max_m, uint32_t D, uint32_t MI) {
    if (D != g_tb_dim_d || MI != g_tb_dim_mi) {
        ts_batch_free_scratch();
        g_tb_dim_d = D;
        g_tb_dim_mi = MI;
    }
    if (n_tok > g_tb_ntok_cap) {
        free(g_tb_a_all); free(g_tb_a_sc);
        g_tb_a_all = (int8_t *)malloc((size_t)n_tok * D);
        g_tb_a_sc  = (float *)malloc((size_t)n_tok * (D >> 5U) * sizeof(float));
        if (!g_tb_a_all || !g_tb_a_sc) { ts_batch_free_scratch(); return AEE_ENOMEMORY; }
        g_tb_ntok_cap = n_tok;
    }
    if (max_m > g_tb_maxm_cap) {
        free(g_tb_exp_a); free(g_tb_exp_sc); free(g_tb_gu_f32);
        free(g_tb_h_i8); free(g_tb_h_sc); free(g_tb_dn_f32);
        g_tb_exp_a  = (int8_t *)malloc((size_t)max_m * D);
        g_tb_exp_sc = (float *)malloc((size_t)max_m * (D >> 5U) * sizeof(float));
        g_tb_gu_f32 = (float *)malloc((size_t)max_m * (MI << 1U) * sizeof(float));
        g_tb_h_i8   = (int8_t *)malloc((size_t)max_m * MI);
        g_tb_h_sc   = (float *)malloc((size_t)max_m * (MI >> 5U) * sizeof(float));
        g_tb_dn_f32 = (float *)malloc((size_t)max_m * D * sizeof(float));
        if (!g_tb_exp_a || !g_tb_exp_sc || !g_tb_gu_f32 || !g_tb_h_i8 || !g_tb_h_sc || !g_tb_dn_f32) {
            ts_batch_free_scratch();
            return AEE_ENOMEMORY;
        }
        g_tb_maxm_cap = max_m;
    }
    return AEE_SUCCESS;
}

int hmx_prefill_gemm_ts_int8_batch(
    const unsigned short *X_bf16, int X_bf16Len,
    const unsigned char *signs_in_mid, int signs_in_midLen,
    const int *tok_idx, int tok_idxLen,
    const int *desc, int descLen,
    const unsigned char *B_ptq_all, int B_ptq_allLen,
    unsigned short *Y_bf16, int Y_bf16Len,
    int *out_stats, int out_statsLen,
    int n_tok, int n_experts, int D, int MI, int rot_in, int rot_mid, int grain, int flags
) {
    if (n_tok <= 0 || n_experts <= 0 || D <= 0 || MI <= 0 || (D & 127) != 0 || (MI & 127) != 0) return AEE_EBADPARM;
    if (grain < 0 || grain > 3) return AEE_EBADPARM;
    if (descLen < n_experts * 4 || out_statsLen < 4) return AEE_EBADPARM;
    if ((size_t)X_bf16Len < (size_t)n_tok * (size_t)D) return AEE_EBADPARM;
    if ((size_t)signs_in_midLen < (size_t)D + (size_t)MI) return AEE_EBADPARM;

    uint32_t uNtok = (uint32_t)n_tok;
    uint32_t uNexp = (uint32_t)n_experts;
    uint32_t uD = (uint32_t)D;
    uint32_t uMI = (uint32_t)MI;
    uint32_t uGrain = (uint32_t)grain;
    uint32_t max_m = 1U;
    for (uint32_t e = 0U; e < uNexp; ++e) {
        int m_e = desc[e * 4U + 3U];
        if (m_e <= 0) return AEE_EBADPARM;
        if ((uint32_t)m_e > max_m) max_m = (uint32_t)m_e;
    }
    int src_rc = ts_batch_ensure_scratch(uNtok, max_m, uD, uMI);
    if (src_rc != AEE_SUCCESS) return src_rc;

    if (g_ctx_id == 0 || !g_vtcm) {
        int dummy = 0;
        (void)hmx_prefill_open_session(&dummy);
    }
    if (g_n_workers == 0U) pool_start();

    const int8_t *signs_in = (const int8_t *)signs_in_mid;
    const int8_t *signs_mid = (const int8_t *)(signs_in_mid + uD);
    uint32_t sc_in_stride = (uGrain == 0U) ? 1U : (uGrain == 1U) ? (uD >> 7U) : (uD >> 5U);
    uint64_t cyc_prep_in = 0U;
    uint64_t cyc_prep_mid = 0U;
    HmxI8CycleStats cstats = { 0U, 0U, 0U };

    /* Step 1: 4-thread parallel DSP input rotation + INT8 quant ONCE across all n_tok tokens (for grain 0/1/2)! */
    if (uGrain != 3U) {
        uint64_t tpi0 = dsp_read_upcycle();
        g_pool.prep_x_bf16 = (const uint16_t *)X_bf16;
        g_pool.prep_signs = signs_in;
        g_pool.prep_out_i8 = g_tb_a_all;
        g_pool.prep_out_sc = g_tb_a_sc;
        g_pool.prep_n_rows = uNtok;
        g_pool.prep_dim = uD;
        g_pool.prep_rot = (uint32_t)rot_in;
        g_pool.prep_grain = uGrain;
        if (g_n_workers > 0U && uNtok >= 4U) {
            pool_kick(JOB_TS_INT8_PREP_IN);
            ts_int8_prep_in_slice(0U, g_n_workers + 1U);
            pool_wait();
        } else {
            ts_int8_prep_in_slice(0U, 1U);
        }
        cyc_prep_in += (dsp_read_upcycle() - tpi0);
    }

    uint32_t force_hvx = ((flags & 2) != 0) ? 1U : 0U;
    uint32_t merge64 = ((flags & 4) != 0) ? 1U : 0U;
    uint32_t skip_st = ((flags & 8) != 0) ? 1U : 0U;
    uint32_t hmx_tiles_run = 0U;
    uint32_t hvx_fb_exp = 0U;
    int selftest_status = force_hvx ? 4 : 0;

    unsigned int *hmx_busy = NULL;
    compute_res_hmx_mutex_t hmx_mutex;
    bool hmx_active = false;
    if (!force_hvx && uGrain != 2U && g_ctx_id != 0 && g_vtcm && g_vtcm_size >= 32768U) {
        if (hmx_lock_acquire(&hmx_busy, &hmx_mutex)) {
            uintptr_t base_v = ((uintptr_t)g_vtcm + 2047U) & ~(uintptr_t)2047U;
            selftest_status = skip_st ? 1 : hmx_i8_selftest_once((uint8_t *)base_v);
            if (selftest_status == 1 || selftest_status == 2) {
                hmx_active = true;
            } else {
                hmx_lock_release(hmx_busy, &hmx_mutex);
            }
        }
    }

    /* Step 2: Execute every expert in the batch (gate_up -> SiLU+rot_mid+quant -> down -> BF16) inside 1 RPC! */
    for (uint32_t e = 0U; e < uNexp; ++e) {
        uint32_t rec_off  = (uint32_t)desc[e * 4U + 0U];
        uint32_t planes   = (uint32_t)desc[e * 4U + 1U];
        uint32_t pair_off = (uint32_t)desc[e * 4U + 2U];
        uint32_t M        = (uint32_t)desc[e * 4U + 3U];
        if ((planes != 1U && planes != 2U) || (int)(pair_off + M) > tok_idxLen) {
            if (hmx_active) hmx_lock_release(hmx_busy, &hmx_mutex);
            return AEE_EBADPARM;
        }
        size_t gu_bytes = (size_t)(uMI << 1U) * (size_t)(uD >> 7U) * (size_t)planes * 28U;
        size_t dn_bytes = (size_t)uD * (size_t)(uMI >> 7U) * (size_t)planes * 28U;
        if ((size_t)rec_off + gu_bytes + dn_bytes > (size_t)B_ptq_allLen ||
            (size_t)(pair_off + M) * (size_t)uD > (size_t)Y_bf16Len) {
            if (hmx_active) hmx_lock_release(hmx_busy, &hmx_mutex);
            return AEE_EBADPARM;
        }
        const uint8_t *w_gu = B_ptq_all + rec_off;
        const uint8_t *w_dn = w_gu + gu_bytes;

        /* Gather quantized input rows for this expert */
        if (uGrain != 3U) {
            for (uint32_t m = 0U; m < M; ++m) {
                uint32_t tk = (uint32_t)tok_idx[pair_off + m];
                if (tk >= uNtok) {
                    if (hmx_active) hmx_lock_release(hmx_busy, &hmx_mutex);
                    return AEE_EBADPARM;
                }
                const uint32_t *src_q = (const uint32_t *)(g_tb_a_all + (size_t)tk * uD);
                uint32_t *dst_q = (uint32_t *)(g_tb_exp_a + (size_t)m * uD);
                for (uint32_t i = 0U; i < (uD >> 2U); ++i) dst_q[i] = src_q[i];
                const float *src_s = g_tb_a_sc + (size_t)tk * sc_in_stride;
                float *dst_s = g_tb_exp_sc + (size_t)m * sc_in_stride;
                for (uint32_t i = 0U; i < sc_in_stride; ++i) dst_s[i] = src_s[i];
            }
        } else {
            /* per_expert_call: rotate + compute global amax across this expert's M rows */
            float inv_sq_in = dsp_inv_sqrt_pow2((uint32_t)rot_in);
            float amax = 0.0f;
            for (uint32_t m = 0U; m < M; ++m) {
                uint32_t tk = (uint32_t)tok_idx[pair_off + m];
                const uint16_t *src = (const uint16_t *)X_bf16 + (size_t)tk * uD;
                float *xr = g_tb_dn_f32 + (size_t)m * uD;
                for (uint32_t i = 0U; i < uD; ++i) xr[i] = dsp_bf16_to_f32(src[i]);
                if (rot_in > 0) {
                    for (uint32_t off = 0U; off < uD; off += (uint32_t)rot_in) {
                        dsp_rot_block_f32(xr + off, (uint32_t)rot_in, signs_in, inv_sq_in);
                    }
                }
                for (uint32_t i = 0U; i < uD; ++i) {
                    float a = dsp_fabsf(xr[i]);
                    if (a > amax) amax = a;
                }
            }
            uint32_t au; memcpy(&au, &amax, 4);
            int z = (amax == 0.0f || (au & 0x7FFFFFFFU) >= 0x7F800000U);
            g_tb_exp_sc[0] = z ? 0.0f : (amax / 127.0f);
            float inv = z ? 0.0f : (127.0f / amax);
            for (size_t i = 0U; i < (size_t)M * uD; ++i) {
                g_tb_exp_a[i] = z ? 0 : dsp_quant_rne_clamp127(g_tb_dn_f32[i] * inv);
            }
        }

        /* 2a: gate_up [M x D] -> [M x 2*MI] (HMX overwrites g_tb_gu_f32 directly, skipping DDR zeroing!) */
        size_t gu_elems = (size_t)M * (uMI << 1U);
        int gu_ok = 0;
        if (hmx_active) {
            if (run_ts_int8_hmx_locked(g_tb_exp_a, g_tb_exp_sc, w_gu, g_tb_gu_f32, M, uD, uMI << 1U, planes, uGrain, merge64, &hmx_tiles_run, &cstats) == AEE_SUCCESS) {
                gu_ok = 1;
            }
        }
        if (!gu_ok) {
            for (size_t i = 0U; i < gu_elems; ++i) g_tb_gu_f32[i] = 0.0f;
            hvx_fb_exp++;
            uint64_t th0 = dsp_read_upcycle();
            run_ts_int8_hvx_4thr(g_tb_exp_a, g_tb_exp_sc, w_gu, g_tb_gu_f32, M, uD, uMI << 1U, planes, uGrain, merge64);
            cstats.hmx_cyc += (dsp_read_upcycle() - th0);
        }

        /* 2b: exact 0-ULP SiLU(gate)*up -> H128 rot_mid -> INT8 quant on 4 DSP threads */
        uint64_t tpm0 = dsp_read_upcycle();
        if (uGrain != 3U) {
            g_pool.prep_gu_f32 = g_tb_gu_f32;
            g_pool.prep_signs = signs_mid;
            g_pool.prep_out_i8 = g_tb_h_i8;
            g_pool.prep_out_sc = g_tb_h_sc;
            g_pool.prep_n_rows = M;
            g_pool.prep_dim = uMI;
            g_pool.prep_rot = (uint32_t)rot_mid;
            g_pool.prep_grain = uGrain;
            if (g_n_workers > 0U && M >= 4U) {
                pool_kick(JOB_TS_INT8_PREP_MID);
                ts_int8_prep_mid_slice(0U, g_n_workers + 1U);
                pool_wait();
            } else {
                ts_int8_prep_mid_slice(0U, 1U);
            }
        } else {
            float inv_sq_mid = dsp_inv_sqrt_pow2((uint32_t)rot_mid);
            float amax = 0.0f;
            for (uint32_t m = 0U; m < M; ++m) {
                const float *gu = g_tb_gu_f32 + (size_t)m * (uMI << 1U);
                float *hr = g_tb_dn_f32 + (size_t)m * uMI;
                for (uint32_t c = 0U; c < uMI; ++c) hr[c] = dsp_silu_f32(gu[c]) * gu[uMI + c];
                if (rot_mid > 0) {
                    for (uint32_t off = 0U; off < uMI; off += (uint32_t)rot_mid) {
                        dsp_rot_block_f32(hr + off, (uint32_t)rot_mid, signs_mid, inv_sq_mid);
                    }
                }
                for (uint32_t c = 0U; c < uMI; ++c) {
                    float a = dsp_fabsf(hr[c]);
                    if (a > amax) amax = a;
                }
            }
            uint32_t au; memcpy(&au, &amax, 4);
            int z = (amax == 0.0f || (au & 0x7FFFFFFFU) >= 0x7F800000U);
            g_tb_h_sc[0] = z ? 0.0f : (amax / 127.0f);
            float inv = z ? 0.0f : (127.0f / amax);
            for (size_t i = 0U; i < (size_t)M * uMI; ++i) {
                g_tb_h_i8[i] = z ? 0 : dsp_quant_rne_clamp127(g_tb_dn_f32[i] * inv);
            }
        }
        cyc_prep_mid += (dsp_read_upcycle() - tpm0);

        /* 2c: down [M x MI] -> [M x D] */
        size_t dn_elems = (size_t)M * uD;
        int dn_ok = 0;
        if (hmx_active) {
            if (run_ts_int8_hmx_locked(g_tb_h_i8, g_tb_h_sc, w_dn, g_tb_dn_f32, M, uMI, uD, planes, uGrain, merge64, &hmx_tiles_run, &cstats) == AEE_SUCCESS) {
                dn_ok = 1;
            }
        }
        if (!dn_ok) {
            for (size_t i = 0U; i < dn_elems; ++i) g_tb_dn_f32[i] = 0.0f;
            if (gu_ok) hvx_fb_exp++;
            uint64_t th0 = dsp_read_upcycle();
            run_ts_int8_hvx_4thr(g_tb_h_i8, g_tb_h_sc, w_dn, g_tb_dn_f32, M, uMI, uD, planes, uGrain, merge64);
            cstats.hmx_cyc += (dsp_read_upcycle() - th0);
        }

        /* 2d: Convert f32 -> BF16 RNE directly into Y_bf16[pair_off .. pair_off + M - 1] */
        uint64_t tbf0 = dsp_read_upcycle();
        g_pool.prep_gu_f32 = g_tb_dn_f32;
        g_pool.prep_out_bf16 = (uint16_t *)Y_bf16 + (size_t)pair_off * uD;
        g_pool.prep_n_rows = M;
        g_pool.prep_dim = uD;
        if (g_n_workers > 0U && M >= 4U) {
            pool_kick(JOB_TS_INT8_F32_BF16);
            ts_int8_f32_bf16_slice(0U, g_n_workers + 1U);
            pool_wait();
        } else {
            ts_int8_f32_bf16_slice(0U, 1U);
        }
        cyc_prep_mid += (dsp_read_upcycle() - tbf0);
    }

    if (hmx_active) hmx_lock_release(hmx_busy, &hmx_mutex);

    out_stats[0] = selftest_status;
    out_stats[1] = (int)hmx_tiles_run;
    out_stats[2] = (int)hvx_fb_exp;
    out_stats[3] = (int)(cyc_prep_in >> 10U);
    if (out_statsLen >= 8) {
        out_stats[4] = (int)(cstats.unpack_cyc >> 10U);
        out_stats[5] = (int)(cstats.hmx_cyc >> 10U);
        out_stats[6] = (int)(cstats.readout_cyc >> 10U);
        out_stats[7] = (int)(cyc_prep_mid >> 10U);
    }
    return AEE_SUCCESS;
}
