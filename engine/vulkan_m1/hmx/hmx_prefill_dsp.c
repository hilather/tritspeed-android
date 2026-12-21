#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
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

static inline void hex_l2fetch_rows_strided(const void *p, uint32_t width_bytes, uint32_t stride_bytes, uint32_t nrows) {
    const uint8_t *cur = (const uint8_t *)p;
    while (nrows > 0U) {
        uint32_t h = nrows > 255U ? 255U : nrows;
        Q6_l2fetch_AP((void *)cur, Q6_P_combine_RR(stride_bytes, Q6_R_combine_RlRl(width_bytes, h)));
        cur += (size_t)h * stride_bytes;
        nrows -= h;
    }
}

static inline void hex_l2fetch_rows(const void *p, uint32_t row_bytes, uint32_t nrows) {
    hex_l2fetch_rows_strided(p, row_bytes, row_bytes, nrows);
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
    JOB_PACK_A_BF16 = 2,
    JOB_DEQUANT_B_3 = 3,
    JOB_DEQUANT_B_4 = 4,
    JOB_QUIT = 5
} job_kind_t;

typedef struct {
    _Atomic uint32_t seq __attribute__((aligned(128)));
    _Atomic uint32_t done_cnt __attribute__((aligned(128)));
    _Atomic uint32_t sleeping __attribute__((aligned(128)));
    uint32_t kind;
    uint32_t n_workers_active;
    /* JOB_PACK_A / JOB_PACK_A_BF16 */
    uint8_t *vtcm_a_all;
    const void *a_in;
    uint32_t M_cur, K, a_stride, n_mtiles, n_ktiles;
    /* JOB_DEQUANT_B */
    uint8_t *vtcm_b0;
    uint8_t *vtcm_b1;
    const uint8_t *b_stripe;
    uint32_t b_n_ktiles;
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
    const size_t a_tile_bytes = (size_t)HMX_TILE_M * K_TILE * sizeof(__fp16);
    const __fp16 *a_fp16 = (const __fp16 *)g_pool.a_in;
    for (uint32_t mi = 0; mi < nm; mi++) {
        uint32_t row0 = mi * HMX_TILE_M;
        for (uint32_t kti = 0; kti < nk; kti++, idx++) {
            if (idx == next_mine) {
                uint8_t *dst_a = g_pool.vtcm_a_all + (size_t)idx * a_tile_bytes;
                hmx_mit_interleave_act_32x512_direct(dst_a, a_fp16, g_pool.M_cur, g_pool.K, row0, kti * K_TILE);
                next_mine += n_threads;
            }
        }
    }
}

static inline void pack_a_bf16_slice(uint32_t tid, uint32_t n_threads) {
    uint32_t nm = g_pool.n_mtiles;
    uint32_t nk = g_pool.n_ktiles;
    uint32_t idx = 0;
    uint32_t next_mine = tid;
    const size_t a_tile_bytes = (size_t)HMX_TILE_M * K_TILE * sizeof(__fp16);
    const uint16_t *a_bf16 = (const uint16_t *)g_pool.a_in;
    for (uint32_t mi = 0; mi < nm; mi++) {
        uint32_t row0 = mi * HMX_TILE_M;
        for (uint32_t kti = 0; kti < nk; kti++, idx++) {
            if (idx == next_mine) {
                uint8_t *dst_a = g_pool.vtcm_a_all + (size_t)idx * a_tile_bytes;
                hmx_mit_interleave_act_bf16_32x512_direct(dst_a, a_bf16, g_pool.M_cur, g_pool.a_stride, row0, kti * K_TILE);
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
        } else if (kind == JOB_PACK_A_BF16) {
            pack_a_bf16_slice(wid + 1U, g_pool.n_workers_active + 1U);
        } else if (kind == JOB_DEQUANT_B_3) {
            dequant_b_slice(wid, g_pool.n_workers_active);
        } else if (kind == JOB_DEQUANT_B_4) {
            dequant_b_slice(wid + 1U, g_pool.n_workers_active + 1U);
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
    if (g_ctx_id != 0) {
        HAP_compute_res_release(g_ctx_id);
        g_ctx_id = 0;
        g_vtcm = NULL;
        g_vtcm_size = 0;
    }
    return AEE_SUCCESS;
}

typedef struct {
    const uint8_t *b_q4;
    uint32_t N;
    uint32_t c_col_off;
} gemm_op_t;

static inline void store_c_tile(
    uint16_t *c_out,
    uint32_t c_stride,
    uint32_t ni,
    uint32_t mi,
    uint32_t m_cur,
    const uint8_t *vtcm_c,
    bool io_bf16
) {
    uint32_t row0 = mi * HMX_TILE_M;
    uint32_t nrows = m_cur - row0;
    if (nrows > HMX_TILE_M) nrows = HMX_TILE_M;
    if (io_bf16) {
        hmx_mit_deinterleave_store_bf16_32x64_strided(
            c_out + (size_t)row0 * (size_t)c_stride + (size_t)ni * HMX_TILE_N,
            vtcm_c, vtcm_c + 2048U, c_stride, nrows
        );
    } else {
        hmx_mit_deinterleave_store_32x64_strided(
            (__fp16 *)c_out + (size_t)row0 * (size_t)c_stride + (size_t)ni * HMX_TILE_N,
            vtcm_c, vtcm_c + 2048U, c_stride, nrows
        );
    }
}

/*
 * Double-buffered C-tile execution over all M-tiles for one 64-column N-stripe:
 * overlaps HMX compute of tile `mi` into vtcm_c_hmx[mi&1] with HVX deinterleave/BF16/store
 * of tile `mi-1` from vtcm_c_hmx[(mi-1)&1].
 */
static inline void run_stripe_mtiles_dblc(
    const uint8_t *vtcm_a_all,
    size_t a_mtile_bytes,
    const uint8_t *b0,
    const uint8_t *b1,
    uint8_t *vtcm_c_hmx[2],
    uint16_t *c_out,
    uint32_t c_stride,
    uint32_t ni,
    uint32_t n_mtiles,
    uint32_t m_cur,
    uint32_t full_k_sub,
    bool io_bf16
) {
    /* Prime mi = 0 into vtcm_c_hmx[0] */
    hmx_mit_mpy_deep_32x32(vtcm_a_all, b0, vtcm_c_hmx[0],         full_k_sub);
    hmx_mit_mpy_deep_32x32(vtcm_a_all, b1, vtcm_c_hmx[0] + 2048U, full_k_sub);

    for (uint32_t mi = 1U; mi < n_mtiles; mi++) {
        uint32_t cur  = mi & 1U;
        uint32_t prev = cur ^ 1U;
        const uint8_t *a_row = vtcm_a_all + (size_t)mi * a_mtile_bytes;
        /* Queue HMX compute for mi into vtcm_c_hmx[cur] while HVX drains mi - 1 from vtcm_c_hmx[prev] */
        hmx_mit_mpy_deep_32x32(a_row, b0, vtcm_c_hmx[cur],         full_k_sub);
        hmx_mit_mpy_deep_32x32(a_row, b1, vtcm_c_hmx[cur] + 2048U, full_k_sub);
        store_c_tile(c_out, c_stride, ni, mi - 1U, m_cur, vtcm_c_hmx[prev], io_bf16);
    }

    /* Drain final tile */
    store_c_tile(c_out, c_stride, ni, n_mtiles - 1U, m_cur, vtcm_c_hmx[(n_mtiles - 1U) & 1U], io_bf16);
}

static int run_gemm_q4_ops_core(
    const uint16_t *A_ptr,
    const gemm_op_t *ops,
    uint32_t n_ops,
    uint16_t *C_ptr,
    uint32_t M,
    uint32_t K,
    uint32_t a_stride,
    uint32_t c_stride,
    bool io_bf16
) {
    uint32_t n_ktiles = K / K_TILE;
    const size_t q4_tile_bytes = 20480U;

    const size_t a_tile_bytes  = (size_t)HMX_TILE_M * K_TILE * sizeof(__fp16); /* 32 KB */
    const size_t a_mtile_bytes = (size_t)n_ktiles * a_tile_bytes;             /* 128 KB (K=2048) or 256 KB (K=4096) */
    const size_t b_tile_bytes  = (size_t)K_TILE * HMX_TILE_N * sizeof(__fp16); /* 64 KB */
    const size_t c_tile_bytes  = 2U * (size_t)HMX_TILE_M * HMX_TILE_N * sizeof(__fp16); /* 8 KB (double-buffered C) */
    const size_t b_fullk_bytes = (size_t)n_ktiles * b_tile_bytes;             /* 256 KB or 512 KB */
    const size_t meta_bytes    = 4096U + 4096U + c_tile_bytes;                /* alignment pad + scales + 2x c_hmx */

    uint32_t total_mtiles = (M + HMX_TILE_M - 1U) / HMX_TILE_M;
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
    uint8_t *vtcm_c_hmx[2]  = { g_vtcm + off_c_hmx, g_vtcm + off_c_hmx + 4096U };

    hmx_mit_init_unit_scales(vtcm_scales);
    hmx_mit_set_bias(vtcm_scales);

    for (uint32_t m0 = 0; m0 < M; m0 += m_blk_rows) {
        uint32_t m_cur = M - m0;
        if (m_cur > m_blk_rows) m_cur = m_blk_rows;
        uint32_t n_mtiles = (m_cur + HMX_TILE_M - 1U) / HMX_TILE_M;
        const uint16_t *a_in = A_ptr + (size_t)m0 * (size_t)a_stride;

        hex_l2fetch_rows_strided(a_in, K * 2U, a_stride * 2U, m_cur);

        /* 1. 4-way parallel zero-copy A interleave (reused across all ops in the list!) */
        g_pool.vtcm_a_all = vtcm_a_all;
        g_pool.a_in = a_in;
        g_pool.M_cur = m_cur;
        g_pool.K = K;
        g_pool.a_stride = a_stride;
        g_pool.n_mtiles = n_mtiles;
        g_pool.n_ktiles = n_ktiles;
        if (io_bf16) {
            if (g_n_workers > 0 && n_mtiles * n_ktiles >= 2U) {
                pool_kick(JOB_PACK_A_BF16);
                pack_a_bf16_slice(0U, g_n_workers + 1U);
                pool_wait();
            } else {
                pack_a_bf16_slice(0U, 1U);
            }
        } else {
            if (g_n_workers > 0 && n_mtiles * n_ktiles >= 2U) {
                pool_kick(JOB_PACK_A);
                pack_a_slice(0U, g_n_workers + 1U);
                pool_wait();
            } else {
                pack_a_slice(0U, 1U);
            }
        }

        /* 2. Execute each op in the list against VTCM-resident A with double-buffered B and C */
        for (uint32_t oi = 0; oi < n_ops; oi++) {
            const uint8_t *b_base = ops[oi].b_q4;
            uint32_t n_ntiles = ops[oi].N / HMX_TILE_N;
            uint16_t *c_out = C_ptr + (size_t)m0 * (size_t)c_stride + (size_t)ops[oi].c_col_off;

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
                    run_stripe_mtiles_dblc(
                        vtcm_a_all, a_mtile_bytes, b0, b1, vtcm_c_hmx,
                        c_out, c_stride, ni, n_mtiles, m_cur, full_k_sub, io_bf16
                    );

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
                    run_stripe_mtiles_dblc(
                        vtcm_a_all, a_mtile_bytes, b0, b1, vtcm_c_hmx,
                        c_out, c_stride, ni, n_mtiles, m_cur, full_k_sub, io_bf16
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
    size_t need_q4 = (size_t)n_ntiles * (size_t)n_ktiles * 20480U;
    if ((size_t)A_fp16Len < (size_t)M * (size_t)K ||
        (size_t)B_q4Len < need_q4 ||
        (size_t)C_fp16Len < (size_t)M * (size_t)N) return AEE_EBADPARM;

    gemm_op_t op = { (const uint8_t *)B_q4, (uint32_t)N, 0U };
    return run_gemm_q4_ops_core(
        (const uint16_t *)A_fp16, &op, 1U, (uint16_t *)C_fp16,
        (uint32_t)M, (uint32_t)K,
        (uint32_t)K, (uint32_t)N, false
    );
}

int hmx_prefill_gemm_q4_bf16(
    const unsigned short *A_bf16, int A_bf16Len,
    const unsigned char *B_q4, int B_q4Len,
    unsigned short *C_bf16, int C_bf16Len,
    int M, int K, int N,
    int a_stride, int c_stride, int c_col_off
) {
    if (g_ctx_id == 0 || !g_vtcm) {
        int dummy = 0;
        int orc = hmx_prefill_open_session(&dummy);
        if (orc != AEE_SUCCESS) return orc;
    }
    if (M <= 0 || M > 1024 || K <= 0 || N <= 0 || (K % (int)K_TILE) != 0 || (N & 63)) return AEE_EBADPARM;
    if (a_stride < K || (a_stride & 63) != 0) return AEE_EBADPARM;
    if (c_stride < N || (c_stride & 63) != 0 || c_col_off < 0 || (c_col_off & 63) != 0 || c_col_off + N > c_stride) return AEE_EBADPARM;
    if (((uintptr_t)A_bf16 & 127U) != 0 || ((uintptr_t)C_bf16 & 127U) != 0) return AEE_EBADPARM;

    uint32_t n_ktiles = (uint32_t)K / K_TILE;
    uint32_t n_ntiles = (uint32_t)N / HMX_TILE_N;
    size_t need_q4 = (size_t)n_ntiles * (size_t)n_ktiles * 20480U;
    size_t need_a  = (size_t)(M - 1) * (size_t)a_stride + (size_t)K;
    size_t need_c  = (size_t)(M - 1) * (size_t)c_stride + (size_t)c_col_off + (size_t)N;
    if ((size_t)A_bf16Len < need_a ||
        (size_t)B_q4Len < need_q4 ||
        (size_t)C_bf16Len < need_c) return AEE_EBADPARM;

    gemm_op_t op = { (const uint8_t *)B_q4, (uint32_t)N, (uint32_t)c_col_off };
    return run_gemm_q4_ops_core(
        (const uint16_t *)A_bf16, &op, 1U, (uint16_t *)C_bf16,
        (uint32_t)M, (uint32_t)K,
        (uint32_t)a_stride, (uint32_t)c_stride, true
    );
}

int hmx_prefill_gemm_q4_bf16_list(
    const unsigned short *A_bf16, int A_bf16Len,
    const unsigned char *B0_q4, int B0_q4Len,
    const unsigned char *B1_q4, int B1_q4Len,
    const unsigned char *B2_q4, int B2_q4Len,
    unsigned short *C_bf16, int C_bf16Len,
    const int *ops, int opsLen
) {
    if (g_ctx_id == 0 || !g_vtcm) {
        int dummy = 0;
        int orc = hmx_prefill_open_session(&dummy);
        if (orc != AEE_SUCCESS) return orc;
    }
    if (!ops || opsLen < 11) return AEE_EBADPARM;
    int n_ops = ops[0];
    int M = ops[1];
    int K = ops[2];
    int a_stride = ops[3];
    int c_stride = ops[4];
    if (n_ops <= 0 || n_ops > 3) return AEE_EBADPARM;
    if (M <= 0 || M > 1024 || K <= 0 || (K % (int)K_TILE) != 0) return AEE_EBADPARM;
    if (a_stride < K || (a_stride & 63) != 0 || c_stride <= 0 || (c_stride & 63) != 0) return AEE_EBADPARM;
    if (((uintptr_t)A_bf16 & 127U) != 0 || ((uintptr_t)C_bf16 & 127U) != 0) return AEE_EBADPARM;

    size_t need_a = (size_t)(M - 1) * (size_t)a_stride + (size_t)K;
    if ((size_t)A_bf16Len < need_a) return AEE_EBADPARM;

    const unsigned char *b_ptrs[3] = { B0_q4, B1_q4, B2_q4 };
    int b_lens[3] = { B0_q4Len, B1_q4Len, B2_q4Len };
    uint32_t n_ktiles = (uint32_t)K / K_TILE;
    gemm_op_t list[3];

    for (int i = 0; i < n_ops; i++) {
        int ni = ops[5 + 2 * i];
        int coi = ops[6 + 2 * i];
        if (ni <= 0 || (ni & 63) != 0 || coi < 0 || (coi & 63) != 0 || coi + ni > c_stride) return AEE_EBADPARM;
        uint32_t n_ntiles = (uint32_t)ni / HMX_TILE_N;
        size_t need_q4 = (size_t)n_ntiles * (size_t)n_ktiles * 20480U;
        size_t need_c  = (size_t)(M - 1) * (size_t)c_stride + (size_t)coi + (size_t)ni;
        if ((size_t)b_lens[i] < need_q4 || (size_t)C_bf16Len < need_c) return AEE_EBADPARM;
        list[i].b_q4 = (const uint8_t *)b_ptrs[i];
        list[i].N = (uint32_t)ni;
        list[i].c_col_off = (uint32_t)coi;
    }

    return run_gemm_q4_ops_core(
        (const uint16_t *)A_bf16, list, (uint32_t)n_ops, (uint16_t *)C_bf16,
        (uint32_t)M, (uint32_t)K,
        (uint32_t)a_stride, (uint32_t)c_stride, true
    );
}
