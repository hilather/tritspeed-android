#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdatomic.h>
#include "AEEStdDef.h"
#include "HAP_power.h"
#include "HAP_compute_res.h"
#include "qurt_thread.h"
#include "qurt_futex.h"
#include "qurt_hvx.h"
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include "hvx_hexagon_protos.h"
#include "hmx_mit_kernels.h"
#include "hmx_int8_kernels.h"
#include "hmx_prefill.h"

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
    JOB_TS_UNPACK_WGT_3 = 6,
    JOB_TS_UNPACK_WGT_4 = 7,
    JOB_TS_PREP_IN = 8,
    JOB_TS_PREP_MID = 9,
    JOB_TS_STORE_BF16 = 10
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
    /* JOB_TS_INT8_HVX (4-thread HVX fallback for method 5/6) */
    const int8_t *ts_a_s8;
    const float *ts_a_sc;
    const uint8_t *ts_b_ptq;
    float *ts_c_f32;
    uint32_t ts_M, ts_K, ts_N, ts_planes, ts_grain;
    /* JOB_TS_UNPACK_WGT_3/4 (3-worker HVX weight unpack pipelined with HMX) */
    uint8_t *ts_vtcm_wgt_buf;
    float *ts_d_buf;
    const uint8_t *ts_w_nbase;
    size_t ts_w_row_bytes;
    uint32_t ts_w_ngroups;
    /* JOB_TS_PREP_IN / JOB_TS_PREP_MID / JOB_TS_STORE_BF16 (4-thread DSP prep for method 6) */
    const uint16_t *ts_prep_x_bf16;
    const float *ts_prep_gu_f32;
    const float *ts_prep_y_f32;
    uint16_t *ts_prep_y_bf16;
    const int8_t *ts_prep_signs;
    int8_t *ts_prep_q_out;
    float *ts_prep_sc_out;
    uint32_t ts_prep_M;
    uint32_t ts_prep_dim;
    uint32_t ts_prep_rot_dim;
    uint32_t ts_prep_grain;
    float ts_prep_inv_sqrt;
} pool_state_t;

static void ts_int8_hvx_slice(uint32_t tid, uint32_t n_threads);
static void ts_int8_unpack_wgt_slice(uint32_t tid, uint32_t n_threads);
static void ts_int8_prep_in_slice(uint32_t tid, uint32_t n_threads);
static void ts_int8_prep_mid_slice(uint32_t tid, uint32_t n_threads);
static void ts_int8_store_bf16_slice(uint32_t tid, uint32_t n_threads);
static void ts_exp_scratch_free(void);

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
        } else if (kind == JOB_TS_UNPACK_WGT_3) {
            ts_int8_unpack_wgt_slice(wid, g_pool.n_workers_active);
        } else if (kind == JOB_TS_UNPACK_WGT_4) {
            ts_int8_unpack_wgt_slice(wid + 1U, g_pool.n_workers_active + 1U);
        } else if (kind == JOB_TS_PREP_IN) {
            ts_int8_prep_in_slice(wid + 1U, g_pool.n_workers_active + 1U);
        } else if (kind == JOB_TS_PREP_MID) {
            ts_int8_prep_mid_slice(wid + 1U, g_pool.n_workers_active + 1U);
        } else if (kind == JOB_TS_STORE_BF16) {
            ts_int8_store_bf16_slice(wid + 1U, g_pool.n_workers_active + 1U);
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
    ts_exp_scratch_free();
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

/* ======================== Piece 2 (method 5): INT8 twinplane expert GEMM on Hexagon v81 ======================== */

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

#define HMX_I8_GROUP_SLOT_BYTES (HMX_I8_GROUP_WGT_BYTES + 2U * HMX_I8_BIAS_BANK_BYTES) /* 4608 B */
#define HMX_I8_MAX_PIPE_GROUPS  64U

static int8_t g_ts_trits_tile[4][32][128] __attribute__((aligned(128)));
static float  g_ts_d_buf[2][HMX_I8_MAX_PIPE_GROUPS][32] __attribute__((aligned(128)));
static float  g_ts_rot_buf[4][2048] __attribute__((aligned(128)));

/*
 * Unpack & pack a subset of 128-K x 32-N weight groups for one 32-col N-tile using HVX 4-row unpack.
 * Called by 3 workers (overlapped with HMX on the other ping-pong buffer) or 4 threads (for tile 0).
 */
static __attribute__((noinline)) void ts_int8_unpack_wgt_slice(uint32_t tid, uint32_t n_threads) {
    uint8_t *vtcm_buf = g_pool.ts_vtcm_wgt_buf;
    float *d_buf = g_pool.ts_d_buf;
    const uint8_t *w_nbase = g_pool.ts_w_nbase;
    size_t row_bytes = g_pool.ts_w_row_bytes;
    uint32_t ngroups = g_pool.ts_w_ngroups;
    int8_t (*trits_tile)[128] = g_ts_trits_tile[tid & 3U];

#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (uint32_t g = tid; g < ngroups; g += n_threads) {
        size_t g_off = (size_t)g * 28U;
        float *d_dst = d_buf + (size_t)g * 32U;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (uint32_t c = 0U; c < 32U; c += 4U) {
            const uint8_t *p0 = w_nbase + (size_t)(c + 0U) * row_bytes + g_off;
            const uint8_t *p1 = w_nbase + (size_t)(c + 1U) * row_bytes + g_off;
            const uint8_t *p2 = w_nbase + (size_t)(c + 2U) * row_bytes + g_off;
            const uint8_t *p3 = w_nbase + (size_t)(c + 3U) * row_bytes + g_off;
            hvx_unpack_ptq128_4rows(p0, p1, p2, p3, &trits_tile[c], &d_dst[c]);
        }
        uint8_t *slot = vtcm_buf + (size_t)g * HMX_I8_GROUP_SLOT_BYTES;
        hmx_int8_pack_wgt_128x32_s8(
            slot,
            slot + HMX_I8_GROUP_WGT_BYTES,
            slot + HMX_I8_GROUP_WGT_BYTES + HMX_I8_BIAS_BANK_BYTES,
            (const int8_t (*)[128])trits_tile
        );
    }
}

#if defined(__clang__)
#pragma clang fp contract(off)
#endif
static int run_ts_int8_hmx_v81(
    const int8_t *a_s8,
    const float *A_sc,
    const uint8_t *B_ptq,
    float *C_f32,
    uint32_t uM,
    uint32_t uK,
    uint32_t uN,
    uint32_t uP,
    uint32_t grain,
    uint32_t verify_hmx
) {
    if (g_ctx_id == 0 || !g_vtcm) {
        int dummy = 0;
        int orc = hmx_prefill_open_session(&dummy);
        if (orc != AEE_SUCCESS || !g_vtcm) return AEE_EFAILED;
    }
    if (g_n_workers == 0U) {
        pool_start();
    }

    uint32_t nb = uK >> 7U;
    uint32_t ngroups = nb * uP;
    size_t row_bytes = (size_t)ngroups * 28U;
    size_t a_mtile_bytes = (size_t)nb * HMX_I8_GROUP_ACT_BYTES; /* nb * 8192 B per 64-row M-tile */

    size_t pipe_buf_bytes = (((size_t)ngroups * HMX_I8_GROUP_SLOT_BYTES) + 2047U) & ~(size_t)2047U;
    size_t fixed_pipe_bytes = 2U * pipe_buf_bytes + 8192U;
    bool use_pipe = (ngroups <= HMX_I8_MAX_PIPE_GROUPS) && (g_vtcm_size >= a_mtile_bytes + fixed_pipe_bytes);
    size_t fixed_bytes = use_pipe ? fixed_pipe_bytes : 14336U;
    if (g_vtcm_size < a_mtile_bytes + fixed_bytes) return AEE_ENOMEMORY;

    uint32_t total_mtiles = (uM + 63U) >> 6U;
    uint32_t blk_mtiles = 0U;
    size_t rem_vtcm = g_vtcm_size - fixed_bytes;
    while (rem_vtcm >= a_mtile_bytes && blk_mtiles < total_mtiles) {
        rem_vtcm -= a_mtile_bytes;
        blk_mtiles++;
    }
    if (blk_mtiles == 0U) return AEE_ENOMEMORY;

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

    size_t a_all_bytes = (size_t)blk_mtiles * a_mtile_bytes;
    uintptr_t base_v = ((uintptr_t)g_vtcm + 2047U) & ~(uintptr_t)2047U;
    uint8_t *vtcm_act_all = (uint8_t *)base_v;
    uint8_t *vtcm_wgt_buf[2];
    uint8_t *vtcm_out_hi;
    uint8_t *vtcm_out_lo;
    if (use_pipe) {
        vtcm_wgt_buf[0] = vtcm_act_all + a_all_bytes;
        vtcm_wgt_buf[1] = vtcm_wgt_buf[0] + pipe_buf_bytes;
        vtcm_out_hi     = vtcm_wgt_buf[1] + pipe_buf_bytes;
        vtcm_out_lo     = vtcm_out_hi + HMX_I8_OUT_TILE_BYTES;
    } else {
        vtcm_wgt_buf[0] = vtcm_act_all + a_all_bytes;
        vtcm_wgt_buf[1] = vtcm_wgt_buf[0];
        vtcm_out_hi     = vtcm_wgt_buf[0] + 6144U;
        vtcm_out_lo     = vtcm_out_hi + HMX_I8_OUT_TILE_BYTES;
    }

    int32_t sums_quad[4][32] __attribute__((aligned(128)));
    const HVX_Vector v_sign80 = Q6_Vb_vsplat_R(0x80);
    int verify_err = 0;

    uint32_t m_blk_rows = blk_mtiles << 6U;
    for (uint32_t m0 = 0U; m0 < uM && !verify_err; m0 += m_blk_rows) {
        uint32_t m_cur = uM - m0;
        if (m_cur > m_blk_rows) m_cur = m_blk_rows;
        uint32_t n_mtiles = (m_cur + 63U) >> 6U;

        /* Pack 64-row activation.ub SM tiles (q_u8 = q_i8 ^ 0x80) once for all N tiles */
        for (uint32_t mi = 0U; mi < n_mtiles; ++mi) {
            uint32_t row0 = m0 + (mi << 6U);
            for (uint32_t b = 0U; b < nb; ++b) {
                uint8_t *dst_a = vtcm_act_all + (size_t)mi * a_mtile_bytes + (size_t)b * HMX_I8_GROUP_ACT_BYTES;
                hmx_int8_pack_act_64x128_u8(dst_a, a_s8, uM, uK, row0, b);
            }
        }

        if (use_pipe) {
            /* Prime N-tile 0 into ping-pong buffer 0 using all 4 HVX threads */
            g_pool.ts_vtcm_wgt_buf = vtcm_wgt_buf[0];
            g_pool.ts_d_buf = &g_ts_d_buf[0][0][0];
            g_pool.ts_w_nbase = B_ptq;
            g_pool.ts_w_row_bytes = row_bytes;
            g_pool.ts_w_ngroups = ngroups;
            if (g_n_workers > 0U && ngroups >= 4U) {
                pool_kick(JOB_TS_UNPACK_WGT_4);
                ts_int8_unpack_wgt_slice(0U, g_n_workers + 1U);
                pool_wait();
            } else {
                ts_int8_unpack_wgt_slice(0U, 1U);
            }

            /* Stream 32-col N tiles through HMX while 3 HVX workers unpack N-tile n0+32 in parallel! */
            for (uint32_t n0 = 0U; n0 < uN; n0 += 32U) {
                uint32_t cur = (n0 >> 5U) & 1U;
                uint32_t nxt = cur ^ 1U;
                bool has_next = (n0 + 32U < uN);
                bool kicked_next = false;

                if (has_next) {
                    g_pool.ts_vtcm_wgt_buf = vtcm_wgt_buf[nxt];
                    g_pool.ts_d_buf = &g_ts_d_buf[nxt][0][0];
                    g_pool.ts_w_nbase = B_ptq + (size_t)(n0 + 32U) * row_bytes;
                    g_pool.ts_w_row_bytes = row_bytes;
                    g_pool.ts_w_ngroups = ngroups;
                    if (g_n_workers > 0U) {
                        pool_kick(JOB_TS_UNPACK_WGT_3);
                        kicked_next = true;
                    }
                }

                for (uint32_t b = 0U; b < nb && !verify_err; ++b) {
                    for (uint32_t p = 0U; p < uP && !verify_err; ++p) {
                        uint32_t g = b * uP + p;
                        const uint8_t *slot = vtcm_wgt_buf[cur] + (size_t)g * HMX_I8_GROUP_SLOT_BYTES;
                        const uint8_t *wgt_g = slot;
                        const uint8_t *bhi_g = slot + HMX_I8_GROUP_WGT_BYTES;
                        const uint8_t *blo_g = bhi_g + HMX_I8_BIAS_BANK_BYTES;
                        const float *d_tile = g_ts_d_buf[cur][g];

                        for (uint32_t mi = 0U; mi < n_mtiles && !verify_err; ++mi) {
                            const uint8_t *act_b = vtcm_act_all + (size_t)mi * a_mtile_bytes + (size_t)b * HMX_I8_GROUP_ACT_BYTES;
                            hmx_int8_mpy_128k_group(act_b, wgt_g, bhi_g, blo_g, vtcm_out_hi, vtcm_out_lo);

                            (void)*(volatile uint8_t *)vtcm_out_lo;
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
                                *(HVX_Vector *)sums_quad[0] = Q6_V_lo_W(vp_01);
                                *(HVX_Vector *)sums_quad[1] = Q6_V_hi_W(vp_01);
                                *(HVX_Vector *)sums_quad[2] = Q6_V_lo_W(vp_23);
                                *(HVX_Vector *)sums_quad[3] = Q6_V_hi_W(vp_23);

                                /* Optional 1-tile HMX-vs-HVX silicon bit-exactness self-check (pass_mode bit 2) */
                                if (verify_hmx && m0 == 0U && n0 == 0U && b == 0U && p == 0U && mi == 0U && rg == 0U) {
                                    int8_t ref_t[128] __attribute__((aligned(128)));
                                    uint32_t qcheck = nrows < 4U ? nrows : 4U;
                                    for (uint32_t c = 0U; c < 32U && !verify_err; ++c) {
                                        (void)dsp_unpack_ptq128_trits(B_ptq + (size_t)c * row_bytes, ref_t);
                                        for (uint32_t qr = 0U; qr < qcheck; ++qr) {
                                            int32_t want = hvx_dot128_s8s8(ref_t, a_s8 + (size_t)qr * (size_t)uK);
                                            if (sums_quad[qr][c] != want) {
                                                verify_err = 1;
                                                break;
                                            }
                                        }
                                    }
                                    if (verify_err) break;
                                }

                                uint32_t rbase = row0 + (rg << 2U);
                                uint32_t qrows = nrows - (rg << 2U);
                                if (qrows > 4U) qrows = 4U;
                                for (uint32_t qr = 0U; qr < qrows; ++qr) {
                                    uint32_t m = rbase + qr;
                                    float sa = (grain == 0U) ? A_sc[m]
                                             : (grain == 1U) ? A_sc[(size_t)m * (size_t)nb + (size_t)b]
                                             : A_sc[0];
                                    float *dst_c = C_f32 + (size_t)m * (size_t)uN + (size_t)n0;
                                    const int32_t *sq = sums_quad[qr];
#if defined(__clang__)
#pragma clang loop unroll_count(4)
#endif
                                    for (uint32_t c = 0U; c < 32U; ++c) {
                                        float term = (float)sq[c] * (d_tile[c] * sa);
                                        dst_c[c] = dst_c[c] + term;
                                    }
                                }
                            }
                        }
                    }
                }

                if (kicked_next) {
                    pool_wait();
                } else if (has_next && !verify_err) {
                    ts_int8_unpack_wgt_slice(0U, 1U);
                }
                if (verify_err) break;
            }
        } else {
            /* Single-group fallback for huge K > 4096 or tiny VTCM (still uses HVX 4-row unpack!) */
            int8_t (*trits_tile)[128] = g_ts_trits_tile[0];
            float d_tile[32];
            uint8_t *vtcm_wgt = vtcm_wgt_buf[0];
            uint8_t *vtcm_bhi = vtcm_wgt + HMX_I8_GROUP_WGT_BYTES;
            uint8_t *vtcm_blo = vtcm_bhi + HMX_I8_BIAS_BANK_BYTES;
            for (uint32_t n0 = 0U; n0 < uN; n0 += 32U) {
                for (uint32_t b = 0U; b < nb; ++b) {
                    for (uint32_t p = 0U; p < uP; ++p) {
                        size_t g_off = ((size_t)b * (size_t)uP + (size_t)p) * 28U;
                        for (uint32_t c = 0U; c < 32U; c += 4U) {
                            const uint8_t *p0 = B_ptq + (size_t)(n0 + c + 0U) * row_bytes + g_off;
                            const uint8_t *p1 = B_ptq + (size_t)(n0 + c + 1U) * row_bytes + g_off;
                            const uint8_t *p2 = B_ptq + (size_t)(n0 + c + 2U) * row_bytes + g_off;
                            const uint8_t *p3 = B_ptq + (size_t)(n0 + c + 3U) * row_bytes + g_off;
                            hvx_unpack_ptq128_4rows(p0, p1, p2, p3, &trits_tile[c], &d_tile[c]);
                        }
                        hmx_int8_pack_wgt_128x32_s8(vtcm_wgt, vtcm_bhi, vtcm_blo, (const int8_t (*)[128])trits_tile);

                        for (uint32_t mi = 0U; mi < n_mtiles; ++mi) {
                            const uint8_t *act_b = vtcm_act_all + (size_t)mi * a_mtile_bytes + (size_t)b * HMX_I8_GROUP_ACT_BYTES;
                            hmx_int8_mpy_128k_group(act_b, vtcm_wgt, vtcm_bhi, vtcm_blo, vtcm_out_hi, vtcm_out_lo);
                            (void)*(volatile uint8_t *)vtcm_out_lo;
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
                                *(HVX_Vector *)sums_quad[0] = Q6_V_lo_W(vp_01);
                                *(HVX_Vector *)sums_quad[1] = Q6_V_hi_W(vp_01);
                                *(HVX_Vector *)sums_quad[2] = Q6_V_lo_W(vp_23);
                                *(HVX_Vector *)sums_quad[3] = Q6_V_hi_W(vp_23);
                                uint32_t rbase = row0 + (rg << 2U);
                                uint32_t qrows = nrows - (rg << 2U);
                                if (qrows > 4U) qrows = 4U;
                                for (uint32_t qr = 0U; qr < qrows; ++qr) {
                                    uint32_t m = rbase + qr;
                                    float sa = (grain == 0U) ? A_sc[m]
                                             : (grain == 1U) ? A_sc[(size_t)m * (size_t)nb + (size_t)b]
                                             : A_sc[0];
                                    float *dst_c = C_f32 + (size_t)m * (size_t)uN + (size_t)n0;
                                    const int32_t *sq = sums_quad[qr];
                                    for (uint32_t c = 0U; c < 32U; ++c) {
                                        float term = (float)sq[c] * (d_tile[c] * sa);
                                        dst_c[c] = dst_c[c] + term;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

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
    return verify_err ? AEE_EBADSTATE : AEE_SUCCESS;
}

/*
 * 4-thread HVX parallel fallback for method 5/6 (main thread + 3 g_pool workers).
 * Uses HVX 4-row vectorized base-3 trit unpack + 4-token-unrolled Q6_Vw_vrmpy_VbVb.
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

    int8_t trits_4[4][128] __attribute__((aligned(128)));
    float d_4[4];

    for (uint32_t n = n0; n < n1; ) {
        uint32_t n_step = (n + 4U <= n1) ? 4U : (n1 - n);
        const uint8_t *w_base = B_ptq + (size_t)n * row_bytes;
        if (n + n_step < n1) {
            hex_l2fetch_rows(w_base + (size_t)n_step * row_bytes, (uint32_t)row_bytes, n_step);
        }
        for (uint32_t b = 0U; b < nb; ++b) {
            size_t k_off = (size_t)b << 7U;
            for (uint32_t p = 0U; p < uP; ++p) {
                size_t g_off = ((size_t)b * (size_t)uP + (size_t)p) * 28U;
                if (n_step == 4U) {
                    hvx_unpack_ptq128_4rows(
                        w_base + 0U * row_bytes + g_off,
                        w_base + 1U * row_bytes + g_off,
                        w_base + 2U * row_bytes + g_off,
                        w_base + 3U * row_bytes + g_off,
                        trits_4, d_4
                    );
                } else {
                    for (uint32_t r = 0U; r < n_step; ++r) {
                        d_4[r] = dsp_unpack_ptq128_trits(w_base + (size_t)r * row_bytes + g_off, trits_4[r]);
                    }
                }
                for (uint32_t r = 0U; r < n_step; ++r) {
                    uint32_t nr = n + r;
                    float d = d_4[r];
                    if (grain != 2U) {
                        HVX_Vector vt = *(const HVX_Vector *)trits_4[r];
                        uint32_t m = 0U;
                        for (; m + 4U <= uM; m += 4U) {
                            HVX_Vector vq0 = *(const HVX_UVector *)(a_s8 + (size_t)(m + 0U) * (size_t)uK + k_off);
                            HVX_Vector vq1 = *(const HVX_UVector *)(a_s8 + (size_t)(m + 1U) * (size_t)uK + k_off);
                            HVX_Vector vq2 = *(const HVX_UVector *)(a_s8 + (size_t)(m + 2U) * (size_t)uK + k_off);
                            HVX_Vector vq3 = *(const HVX_UVector *)(a_s8 + (size_t)(m + 3U) * (size_t)uK + k_off);
                            HVX_Vector va0 = Q6_Vw_vrmpy_VbVb(vt, vq0);
                            HVX_Vector va1 = Q6_Vw_vrmpy_VbVb(vt, vq1);
                            HVX_Vector va2 = Q6_Vw_vrmpy_VbVb(vt, vq2);
                            HVX_Vector va3 = Q6_Vw_vrmpy_VbVb(vt, vq3);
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
                                C_f32[(size_t)mk * (size_t)uN + (size_t)nr] =
                                    C_f32[(size_t)mk * (size_t)uN + (size_t)nr] + term;
                            }
                        }
                        for (; m < uM; ++m) {
                            HVX_Vector vq = *(const HVX_UVector *)(a_s8 + (size_t)m * (size_t)uK + k_off);
                            HVX_Vector vacc = Q6_Vw_vrmpy_VbVb(vt, vq);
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
                            C_f32[(size_t)m * (size_t)uN + (size_t)nr] =
                                C_f32[(size_t)m * (size_t)uN + (size_t)nr] + term;
                        }
                    } else {
                        for (uint32_t m = 0U; m < uM; ++m) {
                            const int8_t *qb = a_s8 + (size_t)m * (size_t)uK + k_off;
                            float acc = C_f32[(size_t)m * (size_t)uN + (size_t)nr];
                            const float *scm = A_sc + ((size_t)m * (size_t)nb + (size_t)b) * 4U;
                            for (uint32_t sb = 0U; sb < 4U; ++sb) {
                                uint32_t k0 = sb << 5U;
                                int32_t s32 = 0;
                                for (uint32_t j = 0U; j < 32U; ++j) {
                                    s32 += (int32_t)trits_4[r][k0 + j] * (int32_t)qb[k0 + j];
                                }
                                float term = (float)s32 * (d * scm[sb]);
                                acc = acc + term;
                            }
                            C_f32[(size_t)m * (size_t)uN + (size_t)nr] = acc;
                        }
                    }
                }
            }
        }
        n += n_step;
    }
}

static int run_ts_int8_gemm_internal(
    const int8_t *a_s8,
    const float *A_sc,
    const uint8_t *B_ptq,
    float *C_f32,
    uint32_t uM,
    uint32_t uK,
    uint32_t uN,
    uint32_t uP,
    uint32_t grain,
    uint32_t pass_mode
) {
    size_t need_c = (size_t)uM * (size_t)uN;
    for (size_t i = 0; i < need_c; ++i) C_f32[i] = 0.0f;

    if ((pass_mode & 2U) == 0U && grain != 2U && (uN & 31U) == 0U) {
        int hrc = run_ts_int8_hmx_v81(a_s8, A_sc, B_ptq, C_f32, uM, uK, uN, uP, grain, (pass_mode & 4U) ? 1U : 0U);
        if (hrc == AEE_SUCCESS) return AEE_SUCCESS;
        for (size_t i = 0; i < need_c; ++i) C_f32[i] = 0.0f;
    }

    if (g_n_workers == 0U) {
        pool_start();
    }
    g_pool.ts_a_s8 = a_s8;
    g_pool.ts_a_sc = A_sc;
    g_pool.ts_b_ptq = B_ptq;
    g_pool.ts_c_f32 = C_f32;
    g_pool.ts_M = uM;
    g_pool.ts_K = uK;
    g_pool.ts_N = uN;
    g_pool.ts_planes = uP;
    g_pool.ts_grain = grain;

    if (g_n_workers > 0U && uN >= 16U) {
        pool_kick(JOB_TS_INT8_HVX);
        ts_int8_hvx_slice(0U, g_n_workers + 1U);
        pool_wait();
    } else {
        ts_int8_hvx_slice(0U, 1U);
    }
    return AEE_SUCCESS;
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

    return run_ts_int8_gemm_internal((const int8_t *)A_i8, A_sc, B_ptq, C_f32, uM, uK, uN, uP, (uint32_t)grain, (uint32_t)pass_mode);
}

/* ======================== Method 6 (PR 4): Single-RPC Fused INT8 Expert on Hexagon v81 ======================== */

static inline float dsp_bf16_to_f32(uint16_t h) {
    uint32_t bits = (uint32_t)h << 16U;
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static inline uint16_t dsp_f32_to_bf16_rne(float v) {
    uint32_t bits;
    memcpy(&bits, &v, 4);
    if ((bits & 0x7FFFFFFFU) > 0x7F800000U) {
        return (uint16_t)((bits >> 16U) | 0x0040U);
    }
    uint32_t rounding = 0x7FFFU + ((bits >> 16U) & 1U);
    return (uint16_t)((bits + rounding) >> 16U);
}

/* Pure-bit IEEE-754 RNE clamp to [-127, 127], 0 ULP identical to Piece 0 ts_quant_rne_clamp127. */
static inline int8_t dsp_quant_rne_clamp127(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t sign = u >> 31U;
    uint32_t abs_u = u & 0x7FFFFFFFU;
    if (abs_u > 0x7F800000U) return 0;
    if (abs_u >= 0x42FE0000U) return sign ? (int8_t)-127 : (int8_t)127;
    if (abs_u <= 0x3F000000U) return 0;
    int32_t exp = (int32_t)((abs_u >> 23U) & 0xFFU) - 127;
    uint32_t mant = (abs_u & 0x007FFFFFU) | 0x00800000U;
    uint32_t shift = (uint32_t)(23 - exp);
    uint32_t ipart = mant >> shift;
    uint32_t rem = mant & ((1U << shift) - 1U);
    uint32_t half = 1U << (shift - 1U);
    if (rem > half || (rem == half && (ipart & 1U))) ipart++;
    if (ipart > 127U) ipart = 127U;
    return sign ? (int8_t)(-(int32_t)ipart) : (int8_t)ipart;
}

#if defined(__clang__)
#pragma clang fp contract(off)
#endif
static __attribute__((noinline)) void dsp_fwht_blocks(
    float *v,
    uint32_t dim,
    uint32_t rot_dim,
    const int8_t *signs,
    float inv_sqrt_n
) {
    if (rot_dim < 2U || (rot_dim & (rot_dim - 1U)) != 0U) return;
    for (uint32_t b = 0U; b < dim; b += rot_dim) {
        float *xb = v + b;
        if (signs) {
            for (uint32_t i = 0U; i < rot_dim; ++i) {
                if (signs[i] < 0) xb[i] = -xb[i];
            }
        }
        for (uint32_t h = 1U; h < rot_dim; h <<= 1U) {
            uint32_t step = h << 1U;
            for (uint32_t i = 0U; i < rot_dim; i += step) {
                for (uint32_t j = 0U; j < h; ++j) {
                    float a = xb[i + j];
                    float c = xb[i + j + h];
                    xb[i + j] = a + c;
                    xb[i + j + h] = a - c;
                }
            }
        }
        for (uint32_t i = 0U; i < rot_dim; ++i) {
            xb[i] = xb[i] * inv_sqrt_n;
        }
    }
}

#if defined(__clang__)
#pragma clang fp contract(off)
#endif
static __attribute__((noinline)) void dsp_quant_row(
    const float *x,
    uint32_t dim,
    uint32_t grain,
    int8_t *q_out,
    float *sc_out
) {
    uint32_t nb = dim >> 7U;
    if (grain == 0U) {
        float amax = 0.0f;
        for (uint32_t i = 0U; i < dim; ++i) {
            float a = x[i] < 0.0f ? -x[i] : x[i];
            if (a > amax) amax = a;
        }
        float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        sc_out[0] = sc;
        for (uint32_t i = 0U; i < dim; ++i) {
            q_out[i] = (amax > 0.0f) ? dsp_quant_rne_clamp127(x[i] * inv) : 0;
        }
    } else if (grain == 1U) {
        for (uint32_t b = 0U; b < nb; ++b) {
            const float *xb = x + (b << 7U);
            int8_t *qb = q_out + (b << 7U);
            float amax = 0.0f;
            for (uint32_t i = 0U; i < 128U; ++i) {
                float a = xb[i] < 0.0f ? -xb[i] : xb[i];
                if (a > amax) amax = a;
            }
            float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            sc_out[b] = sc;
            for (uint32_t i = 0U; i < 128U; ++i) {
                qb[i] = (amax > 0.0f) ? dsp_quant_rne_clamp127(xb[i] * inv) : 0;
            }
        }
    } else {
        /* grain == 2 (per_32) */
        uint32_t nsb = dim >> 5U;
        for (uint32_t s = 0U; s < nsb; ++s) {
            const float *xs = x + (s << 5U);
            int8_t *qs = q_out + (s << 5U);
            float amax = 0.0f;
            for (uint32_t i = 0U; i < 32U; ++i) {
                float a = xs[i] < 0.0f ? -xs[i] : xs[i];
                if (a > amax) amax = a;
            }
            float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            sc_out[s] = sc;
            for (uint32_t i = 0U; i < 32U; ++i) {
                qs[i] = (amax > 0.0f) ? dsp_quant_rne_clamp127(xs[i] * inv) : 0;
            }
        }
    }
}

#if defined(__clang__)
#pragma clang fp contract(off)
#endif
static void ts_int8_prep_in_slice(uint32_t tid, uint32_t n_threads) {
    const uint16_t *x_bf16 = g_pool.ts_prep_x_bf16;
    const int8_t *signs = g_pool.ts_prep_signs;
    int8_t *q_out = g_pool.ts_prep_q_out;
    float *sc_out = g_pool.ts_prep_sc_out;
    uint32_t M = g_pool.ts_prep_M;
    uint32_t D = g_pool.ts_prep_dim;
    uint32_t rot = g_pool.ts_prep_rot_dim;
    uint32_t grain = g_pool.ts_prep_grain;
    float inv_sq = g_pool.ts_prep_inv_sqrt;
    uint32_t sc_stride = (grain == 0U) ? 1U : (grain == 1U) ? (D >> 7U) : (D >> 5U);
    float *buf = g_ts_rot_buf[tid & 3U];

    for (uint32_t m = tid; m < M; m += n_threads) {
        const uint16_t *src = x_bf16 + (size_t)m * (size_t)D;
        for (uint32_t i = 0U; i < D; ++i) buf[i] = dsp_bf16_to_f32(src[i]);
        dsp_fwht_blocks(buf, D, rot, signs, inv_sq);
        dsp_quant_row(buf, D, grain, q_out + (size_t)m * (size_t)D, sc_out + (size_t)m * (size_t)sc_stride);
    }
}

#if defined(__clang__)
#pragma clang fp contract(off)
#endif
static void ts_int8_prep_mid_slice(uint32_t tid, uint32_t n_threads) {
    const float *gu_f32 = g_pool.ts_prep_gu_f32;
    const int8_t *signs = g_pool.ts_prep_signs;
    int8_t *q_out = g_pool.ts_prep_q_out;
    float *sc_out = g_pool.ts_prep_sc_out;
    uint32_t M = g_pool.ts_prep_M;
    uint32_t MI = g_pool.ts_prep_dim;
    uint32_t rot = g_pool.ts_prep_rot_dim;
    uint32_t grain = g_pool.ts_prep_grain;
    float inv_sq = g_pool.ts_prep_inv_sqrt;
    uint32_t sc_stride = (grain == 0U) ? 1U : (grain == 1U) ? (MI >> 7U) : (MI >> 5U);
    float *buf = g_ts_rot_buf[tid & 3U];

    for (uint32_t m = tid; m < M; m += n_threads) {
        const float *row = gu_f32 + (size_t)m * (size_t)(MI << 1U);
        for (uint32_t c = 0U; c < MI; ++c) {
            float g = row[c];
            float sig = 1.0f / (1.0f + expf(-g));
            buf[c] = (g * sig) * row[MI + c];
        }
        dsp_fwht_blocks(buf, MI, rot, signs, inv_sq);
        dsp_quant_row(buf, MI, grain, q_out + (size_t)m * (size_t)MI, sc_out + (size_t)m * (size_t)sc_stride);
    }
}

static void ts_int8_store_bf16_slice(uint32_t tid, uint32_t n_threads) {
    const float *y_f32 = g_pool.ts_prep_y_f32;
    uint16_t *y_bf16 = g_pool.ts_prep_y_bf16;
    uint32_t M = g_pool.ts_prep_M;
    uint32_t D = g_pool.ts_prep_dim;

    for (uint32_t m = tid; m < M; m += n_threads) {
        const float *src = y_f32 + (size_t)m * (size_t)D;
        uint16_t *dst = y_bf16 + (size_t)m * (size_t)D;
        for (uint32_t c = 0U; c < D; ++c) {
            dst[c] = dsp_f32_to_bf16_rne(src[c]);
        }
    }
}

/* Persistent DSP heap scratch for Method 6 (zero per-expert malloc/free!). */
static int8_t *g_ts_exp_a_i8 = NULL;
static float  *g_ts_exp_a_sc = NULL;
static float  *g_ts_exp_gu_f32 = NULL;
static int8_t *g_ts_exp_h_i8 = NULL;
static float  *g_ts_exp_h_sc = NULL;
static float  *g_ts_exp_y_f32 = NULL;
static uint32_t g_ts_exp_cap_m = 0U;
static uint32_t g_ts_exp_cap_d = 0U;
static uint32_t g_ts_exp_cap_mi = 0U;

static void ts_exp_scratch_free(void) {
    free(g_ts_exp_a_i8);   g_ts_exp_a_i8 = NULL;
    free(g_ts_exp_a_sc);   g_ts_exp_a_sc = NULL;
    free(g_ts_exp_gu_f32); g_ts_exp_gu_f32 = NULL;
    free(g_ts_exp_h_i8);   g_ts_exp_h_i8 = NULL;
    free(g_ts_exp_h_sc);   g_ts_exp_h_sc = NULL;
    free(g_ts_exp_y_f32);  g_ts_exp_y_f32 = NULL;
    g_ts_exp_cap_m = 0U;
    g_ts_exp_cap_d = 0U;
    g_ts_exp_cap_mi = 0U;
}

static int ts_exp_scratch_ensure(uint32_t M, uint32_t D, uint32_t MI) {
    if (M <= g_ts_exp_cap_m && D <= g_ts_exp_cap_d && MI <= g_ts_exp_cap_mi) return AEE_SUCCESS;
    ts_exp_scratch_free();
    uint32_t cm = M < 64U ? 64U : M;
    g_ts_exp_a_i8   = (int8_t *)malloc((size_t)cm * (size_t)D);
    g_ts_exp_a_sc   = (float *)malloc((size_t)cm * (size_t)(D >> 5U) * sizeof(float));
    g_ts_exp_gu_f32 = (float *)malloc((size_t)cm * (size_t)(MI << 1U) * sizeof(float));
    g_ts_exp_h_i8   = (int8_t *)malloc((size_t)cm * (size_t)MI);
    g_ts_exp_h_sc   = (float *)malloc((size_t)cm * (size_t)(MI >> 5U) * sizeof(float));
    g_ts_exp_y_f32  = (float *)malloc((size_t)cm * (size_t)D * sizeof(float));
    if (!g_ts_exp_a_i8 || !g_ts_exp_a_sc || !g_ts_exp_gu_f32 ||
        !g_ts_exp_h_i8 || !g_ts_exp_h_sc || !g_ts_exp_y_f32) {
        ts_exp_scratch_free();
        return AEE_ENOMEMORY;
    }
    g_ts_exp_cap_m = cm;
    g_ts_exp_cap_d = D;
    g_ts_exp_cap_mi = MI;
    return AEE_SUCCESS;
}

#if defined(__clang__)
#pragma clang fp contract(off)
#endif
int hmx_prefill_expert_ts_int8(
    const unsigned short *X_bf16, int X_bf16Len,
    const unsigned char *signs_in, int signs_inLen,
    const unsigned char *signs_mid, int signs_midLen,
    const unsigned char *Rec_ptq, int Rec_ptqLen,
    unsigned short *Y_bf16, int Y_bf16Len,
    int M, int D, int MI, int planes,
    int rot_in_dim, int rot_mid_dim, int grain, int pass_mode
) {
    if (M <= 0 || D <= 0 || MI <= 0 || (D & 127) != 0 || (MI & 127) != 0) return AEE_EBADPARM;
    if (D > 2048 || MI > 2048 || (planes != 1 && planes != 2)) return AEE_EBADPARM;
    if (grain < 0 || grain > 3) return AEE_EBADPARM;

    uint32_t uM = (uint32_t)M;
    uint32_t uD = (uint32_t)D;
    uint32_t uMI = (uint32_t)MI;
    uint32_t uP = (uint32_t)planes;
    uint32_t uRotIn = rot_in_dim > 0 ? (uint32_t)rot_in_dim : 0U;
    uint32_t uRotMid = rot_mid_dim > 0 ? (uint32_t)rot_mid_dim : 0U;
    size_t gu_bytes = (size_t)(uMI << 1U) * (size_t)(uD >> 7U) * (size_t)uP * 28U;
    size_t dn_bytes = (size_t)uD * (size_t)(uMI >> 7U) * (size_t)uP * 28U;
    if ((size_t)X_bf16Len < (size_t)uM * (size_t)uD ||
        (size_t)Y_bf16Len < (size_t)uM * (size_t)uD ||
        (size_t)Rec_ptqLen < gu_bytes + dn_bytes) {
        return AEE_EBADPARM;
    }

    int src = ts_exp_scratch_ensure(uM, uD, uMI);
    if (src != AEE_SUCCESS) return src;
    if (g_n_workers == 0U) pool_start();

    const int8_t *sin_ptr = (uRotIn > 0U && signs_inLen >= (int)uRotIn) ? (const int8_t *)signs_in : NULL;
    const int8_t *smid_ptr = (uRotMid > 0U && signs_midLen >= (int)uRotMid) ? (const int8_t *)signs_mid : NULL;
    float inv_sq_in = (uRotIn >= 2U) ? (1.0f / sqrtf((float)uRotIn)) : 1.0f;
    float inv_sq_mid = (uRotMid >= 2U) ? (1.0f / sqrtf((float)uRotMid)) : 1.0f;

    /* 1. Input prep: BF16 -> F32 + rot_in + symmetric INT8 quant */
    if (grain == 3) {
        float *xr_all = (float *)malloc((size_t)uM * (size_t)uD * sizeof(float));
        if (!xr_all) return AEE_ENOMEMORY;
        float amax = 0.0f;
        for (uint32_t m = 0U; m < uM; ++m) {
            float *row = xr_all + (size_t)m * (size_t)uD;
            const uint16_t *xs = (const uint16_t *)X_bf16 + (size_t)m * (size_t)uD;
            for (uint32_t i = 0U; i < uD; ++i) row[i] = dsp_bf16_to_f32(xs[i]);
            dsp_fwht_blocks(row, uD, uRotIn, sin_ptr, inv_sq_in);
            for (uint32_t i = 0U; i < uD; ++i) {
                float a = row[i] < 0.0f ? -row[i] : row[i];
                if (a > amax) amax = a;
            }
        }
        g_ts_exp_a_sc[0] = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        for (size_t i = 0; i < (size_t)uM * (size_t)uD; ++i) {
            g_ts_exp_a_i8[i] = (amax > 0.0f) ? dsp_quant_rne_clamp127(xr_all[i] * inv) : 0;
        }
        free(xr_all);
    } else {
        g_pool.ts_prep_x_bf16 = (const uint16_t *)X_bf16;
        g_pool.ts_prep_signs = sin_ptr;
        g_pool.ts_prep_q_out = g_ts_exp_a_i8;
        g_pool.ts_prep_sc_out = g_ts_exp_a_sc;
        g_pool.ts_prep_M = uM;
        g_pool.ts_prep_dim = uD;
        g_pool.ts_prep_rot_dim = uRotIn;
        g_pool.ts_prep_grain = (uint32_t)grain;
        g_pool.ts_prep_inv_sqrt = inv_sq_in;
        if (g_n_workers > 0U && uM >= 4U) {
            pool_kick(JOB_TS_PREP_IN);
            ts_int8_prep_in_slice(0U, g_n_workers + 1U);
            pool_wait();
        } else {
            ts_int8_prep_in_slice(0U, 1U);
        }
    }

    /* 2. Gate + Up GEMM via HMX INT8 (3-worker HVX unpack pipelined) or 4-thread HVX */
    int rc = run_ts_int8_gemm_internal(
        g_ts_exp_a_i8, g_ts_exp_a_sc, Rec_ptq, g_ts_exp_gu_f32,
        uM, uD, uMI << 1U, uP, (uint32_t)grain, (uint32_t)pass_mode
    );
    if (rc != AEE_SUCCESS) return rc;

    /* 3. Mid prep: SiLU(gate) * up + rot_mid + symmetric INT8 quant */
    if (grain == 3) {
        float *hr_all = (float *)malloc((size_t)uM * (size_t)uMI * sizeof(float));
        if (!hr_all) return AEE_ENOMEMORY;
        float amax = 0.0f;
        for (uint32_t m = 0U; m < uM; ++m) {
            const float *row = g_ts_exp_gu_f32 + (size_t)m * (size_t)(uMI << 1U);
            float *dst = hr_all + (size_t)m * (size_t)uMI;
            for (uint32_t c = 0U; c < uMI; ++c) {
                float g = row[c];
                float sig = 1.0f / (1.0f + expf(-g));
                dst[c] = (g * sig) * row[uMI + c];
            }
            dsp_fwht_blocks(dst, uMI, uRotMid, smid_ptr, inv_sq_mid);
            for (uint32_t c = 0U; c < uMI; ++c) {
                float a = dst[c] < 0.0f ? -dst[c] : dst[c];
                if (a > amax) amax = a;
            }
        }
        g_ts_exp_h_sc[0] = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        for (size_t i = 0; i < (size_t)uM * (size_t)uMI; ++i) {
            g_ts_exp_h_i8[i] = (amax > 0.0f) ? dsp_quant_rne_clamp127(hr_all[i] * inv) : 0;
        }
        free(hr_all);
    } else {
        g_pool.ts_prep_gu_f32 = g_ts_exp_gu_f32;
        g_pool.ts_prep_signs = smid_ptr;
        g_pool.ts_prep_q_out = g_ts_exp_h_i8;
        g_pool.ts_prep_sc_out = g_ts_exp_h_sc;
        g_pool.ts_prep_M = uM;
        g_pool.ts_prep_dim = uMI;
        g_pool.ts_prep_rot_dim = uRotMid;
        g_pool.ts_prep_grain = (uint32_t)grain;
        g_pool.ts_prep_inv_sqrt = inv_sq_mid;
        if (g_n_workers > 0U && uM >= 4U) {
            pool_kick(JOB_TS_PREP_MID);
            ts_int8_prep_mid_slice(0U, g_n_workers + 1U);
            pool_wait();
        } else {
            ts_int8_prep_mid_slice(0U, 1U);
        }
    }

    /* 4. Down GEMM via HMX INT8 (3-worker HVX unpack pipelined) or 4-thread HVX */
    rc = run_ts_int8_gemm_internal(
        g_ts_exp_h_i8, g_ts_exp_h_sc, Rec_ptq + gu_bytes, g_ts_exp_y_f32,
        uM, uMI, uD, uP, (uint32_t)grain, (uint32_t)pass_mode
    );
    if (rc != AEE_SUCCESS) return rc;

    /* 5. Store BF16 RNE outputs directly into ION Y_bf16[M x D] */
    g_pool.ts_prep_y_f32 = g_ts_exp_y_f32;
    g_pool.ts_prep_y_bf16 = (uint16_t *)Y_bf16;
    g_pool.ts_prep_M = uM;
    g_pool.ts_prep_dim = uD;
    if (g_n_workers > 0U && uM >= 4U) {
        pool_kick(JOB_TS_STORE_BF16);
        ts_int8_store_bf16_slice(0U, g_n_workers + 1U);
        pool_wait();
    } else {
        ts_int8_store_bf16_slice(0U, 1U);
    }
    return AEE_SUCCESS;
}
