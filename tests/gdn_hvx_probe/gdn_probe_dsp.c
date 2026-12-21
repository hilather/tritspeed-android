/*
 * Standalone Hexagon v81 HVX Gated DeltaNet recurrence probe (1 layer benchmark).
 *
 * HVX 8-row unrolled recurrence kernels and FP32 vector reductions adapted from
 * llama.cpp (ggml/src/ggml-hexagon/htp/gated-delta-net-ops.c, hvx-base.h, hvx-reduce.h):
 *
 * MIT License
 *
 * Copyright (c) 2023-2026 The ggml authors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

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
#include "gdn_probe.h"

#define VLEN 128U
#define GDN_SV 128U
#define GDN_STATE_FLOATS (GDN_SV * GDN_SV)
#define GDN_STATE_BYTES  (GDN_STATE_FLOATS * sizeof(float)) /* 64 KB per head */
#define N_WORKERS 3U
#define WORKER_STACK_BYTES (16U * 1024U)
#define SPIN_ITERS 6000U

/* Self-contained scalar expf (no libm dynamic symbol dependency on CDSP -nostdlib). */
static inline float gdn_expf(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    const float log2e = 1.4426950408889634f;
    const float ln2_hi = 0.693145751953125f;
    const float ln2_lo = 1.428606765330187045e-6f;
    float fx = x * log2e;
    int32_t k = (int32_t)(fx + (fx >= 0.0f ? 0.5f : -0.5f));
    float r = (x - (float)k * ln2_hi) - (float)k * ln2_lo;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
    union { uint32_t u; float f; } s = { .u = (uint32_t)(k + 127) << 23 };
    return p * s.f;
}

typedef struct { HVX_Vector v[4]; } HVX_Vector_x4;

static inline HVX_Vector hvx_splat_f32(float x) {
    union { float f; int32_t i; } u = { .f = x };
    return Q6_V_vsplat_R(u.i);
}

static inline HVX_Vector hvx_add_f32(HVX_Vector a, HVX_Vector b) {
#if __HVX_ARCH__ > 75
    return Q6_Vsf_vadd_VsfVsf(a, b);
#else
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
#endif
}

static inline HVX_Vector hvx_sub_f32(HVX_Vector a, HVX_Vector b) {
#if __HVX_ARCH__ > 75
    return Q6_Vsf_vsub_VsfVsf(a, b);
#else
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b));
#endif
}

static inline HVX_Vector hvx_mul_f32(HVX_Vector a, HVX_Vector b) {
#if __HVX_ARCH__ > 75
    return Q6_Vsf_vmpy_VsfVsf(a, b);
#else
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
#endif
}

/* Adapted from llama.cpp hvx-reduce.h (MIT) */
static inline HVX_Vector hvx_reduce_sum_f32x4(HVX_Vector_x4 in) {
    HVX_VectorPair sum_p01 = Q6_W_vshuff_VVR(in.v[1], in.v[0], 4);
    HVX_VectorPair sum_p23 = Q6_W_vshuff_VVR(in.v[3], in.v[2], 4);
    HVX_Vector sum_01 = hvx_add_f32(Q6_V_lo_W(sum_p01), Q6_V_hi_W(sum_p01));
    HVX_Vector sum_23 = hvx_add_f32(Q6_V_lo_W(sum_p23), Q6_V_hi_W(sum_p23));

    HVX_VectorPair sum_p0123 = Q6_W_vshuff_VVR(sum_23, sum_01, 8);
    HVX_Vector sum_sf = hvx_add_f32(Q6_V_lo_W(sum_p0123), Q6_V_hi_W(sum_p0123));

    sum_sf = hvx_add_f32(sum_sf, Q6_V_vror_VR(sum_sf, VLEN / 2));
    sum_sf = hvx_add_f32(sum_sf, Q6_V_vror_VR(sum_sf, VLEN / 4));
    sum_sf = hvx_add_f32(sum_sf, Q6_V_vror_VR(sum_sf, VLEN / 8));
    return sum_sf;
}

/*
 * 8-row unrolled scalar-decay + dot product for S_v = 128 (4 HVX vectors/row, 128B-aligned VTCM).
 * Adapted from llama.cpp gated-delta-net-ops.c gdn_mul_scalar_dot8_f32 (MIT).
 */
static inline void gdn_mul_scalar_dot8_sv128(
    float * restrict dst0, float * restrict dst1,
    float * restrict dst2, float * restrict dst3,
    float * restrict dst4, float * restrict dst5,
    float * restrict dst6, float * restrict dst7,
    float gate,
    const HVX_Vector k_vec[4],
    float * restrict sums8
) {
    HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero(), acc3 = Q6_V_vzero();
    HVX_Vector acc4 = Q6_V_vzero(), acc5 = Q6_V_vzero();
    HVX_Vector acc6 = Q6_V_vzero(), acc7 = Q6_V_vzero();
    const HVX_Vector vmul = hvx_splat_f32(gate);

    HVX_Vector * restrict d0 = (HVX_Vector *)dst0;
    HVX_Vector * restrict d1 = (HVX_Vector *)dst1;
    HVX_Vector * restrict d2 = (HVX_Vector *)dst2;
    HVX_Vector * restrict d3 = (HVX_Vector *)dst3;
    HVX_Vector * restrict d4 = (HVX_Vector *)dst4;
    HVX_Vector * restrict d5 = (HVX_Vector *)dst5;
    HVX_Vector * restrict d6 = (HVX_Vector *)dst6;
    HVX_Vector * restrict d7 = (HVX_Vector *)dst7;

    for (uint32_t i = 0; i < 4U; i++) {
        HVX_Vector vk = k_vec[i];
        HVX_Vector o0 = hvx_mul_f32(d0[i], vmul);
        HVX_Vector o1 = hvx_mul_f32(d1[i], vmul);
        HVX_Vector o2 = hvx_mul_f32(d2[i], vmul);
        HVX_Vector o3 = hvx_mul_f32(d3[i], vmul);
        HVX_Vector o4 = hvx_mul_f32(d4[i], vmul);
        HVX_Vector o5 = hvx_mul_f32(d5[i], vmul);
        HVX_Vector o6 = hvx_mul_f32(d6[i], vmul);
        HVX_Vector o7 = hvx_mul_f32(d7[i], vmul);

        d0[i] = o0; d1[i] = o1; d2[i] = o2; d3[i] = o3;
        d4[i] = o4; d5[i] = o5; d6[i] = o6; d7[i] = o7;

        acc0 = hvx_add_f32(acc0, hvx_mul_f32(o0, vk));
        acc1 = hvx_add_f32(acc1, hvx_mul_f32(o1, vk));
        acc2 = hvx_add_f32(acc2, hvx_mul_f32(o2, vk));
        acc3 = hvx_add_f32(acc3, hvx_mul_f32(o3, vk));
        acc4 = hvx_add_f32(acc4, hvx_mul_f32(o4, vk));
        acc5 = hvx_add_f32(acc5, hvx_mul_f32(o5, vk));
        acc6 = hvx_add_f32(acc6, hvx_mul_f32(o6, vk));
        acc7 = hvx_add_f32(acc7, hvx_mul_f32(o7, vk));
    }

    HVX_Vector_x4 accA = { .v = { acc0, acc1, acc2, acc3 } };
    HVX_Vector_x4 accB = { .v = { acc4, acc5, acc6, acc7 } };
    float tmpA[32] __attribute__((aligned(128)));
    float tmpB[32] __attribute__((aligned(128)));
    *(HVX_Vector *)tmpA = hvx_reduce_sum_f32x4(accA);
    *(HVX_Vector *)tmpB = hvx_reduce_sum_f32x4(accB);
    sums8[0] = tmpA[0]; sums8[1] = tmpA[1]; sums8[2] = tmpA[2]; sums8[3] = tmpA[3];
    sums8[4] = tmpB[0]; sums8[5] = tmpB[1]; sums8[6] = tmpB[2]; sums8[7] = tmpB[3];
}

/*
 * 8-row unrolled rank-1 state update + query dot product for S_v = 128.
 * Adapted from llama.cpp gated-delta-net-ops.c gdn_add_scaled_dot8_f32 (MIT).
 */
static inline void gdn_add_scaled_dot8_sv128(
    float * restrict dst0, float * restrict dst1,
    float * restrict dst2, float * restrict dst3,
    float * restrict dst4, float * restrict dst5,
    float * restrict dst6, float * restrict dst7,
    const HVX_Vector k_vec[4],
    const float delta_b[8],
    const HVX_Vector q_vec[4],
    float * restrict out8,
    float scale
) {
    HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero(), acc3 = Q6_V_vzero();
    HVX_Vector acc4 = Q6_V_vzero(), acc5 = Q6_V_vzero();
    HVX_Vector acc6 = Q6_V_vzero(), acc7 = Q6_V_vzero();

    HVX_Vector s0 = hvx_splat_f32(delta_b[0]), s1 = hvx_splat_f32(delta_b[1]);
    HVX_Vector s2 = hvx_splat_f32(delta_b[2]), s3 = hvx_splat_f32(delta_b[3]);
    HVX_Vector s4 = hvx_splat_f32(delta_b[4]), s5 = hvx_splat_f32(delta_b[5]);
    HVX_Vector s6 = hvx_splat_f32(delta_b[6]), s7 = hvx_splat_f32(delta_b[7]);

    HVX_Vector * restrict d0 = (HVX_Vector *)dst0;
    HVX_Vector * restrict d1 = (HVX_Vector *)dst1;
    HVX_Vector * restrict d2 = (HVX_Vector *)dst2;
    HVX_Vector * restrict d3 = (HVX_Vector *)dst3;
    HVX_Vector * restrict d4 = (HVX_Vector *)dst4;
    HVX_Vector * restrict d5 = (HVX_Vector *)dst5;
    HVX_Vector * restrict d6 = (HVX_Vector *)dst6;
    HVX_Vector * restrict d7 = (HVX_Vector *)dst7;

    for (uint32_t i = 0; i < 4U; i++) {
        HVX_Vector vk = k_vec[i];
        HVX_Vector vq = q_vec[i];
        HVX_Vector o0 = hvx_add_f32(d0[i], hvx_mul_f32(vk, s0));
        HVX_Vector o1 = hvx_add_f32(d1[i], hvx_mul_f32(vk, s1));
        HVX_Vector o2 = hvx_add_f32(d2[i], hvx_mul_f32(vk, s2));
        HVX_Vector o3 = hvx_add_f32(d3[i], hvx_mul_f32(vk, s3));
        HVX_Vector o4 = hvx_add_f32(d4[i], hvx_mul_f32(vk, s4));
        HVX_Vector o5 = hvx_add_f32(d5[i], hvx_mul_f32(vk, s5));
        HVX_Vector o6 = hvx_add_f32(d6[i], hvx_mul_f32(vk, s6));
        HVX_Vector o7 = hvx_add_f32(d7[i], hvx_mul_f32(vk, s7));

        d0[i] = o0; d1[i] = o1; d2[i] = o2; d3[i] = o3;
        d4[i] = o4; d5[i] = o5; d6[i] = o6; d7[i] = o7;

        acc0 = hvx_add_f32(acc0, hvx_mul_f32(o0, vq));
        acc1 = hvx_add_f32(acc1, hvx_mul_f32(o1, vq));
        acc2 = hvx_add_f32(acc2, hvx_mul_f32(o2, vq));
        acc3 = hvx_add_f32(acc3, hvx_mul_f32(o3, vq));
        acc4 = hvx_add_f32(acc4, hvx_mul_f32(o4, vq));
        acc5 = hvx_add_f32(acc5, hvx_mul_f32(o5, vq));
        acc6 = hvx_add_f32(acc6, hvx_mul_f32(o6, vq));
        acc7 = hvx_add_f32(acc7, hvx_mul_f32(o7, vq));
    }

    HVX_Vector_x4 accA = { .v = { acc0, acc1, acc2, acc3 } };
    HVX_Vector_x4 accB = { .v = { acc4, acc5, acc6, acc7 } };
    float tmpA[32] __attribute__((aligned(128)));
    float tmpB[32] __attribute__((aligned(128)));
    *(HVX_Vector *)tmpA = hvx_reduce_sum_f32x4(accA);
    *(HVX_Vector *)tmpB = hvx_reduce_sum_f32x4(accB);
    out8[0] = tmpA[0] * scale; out8[1] = tmpA[1] * scale;
    out8[2] = tmpA[2] * scale; out8[3] = tmpA[3] * scale;
    out8[4] = tmpB[0] * scale; out8[5] = tmpB[1] * scale;
    out8[6] = tmpB[2] * scale; out8[7] = tmpB[3] * scale;
}

static int g_pstate = 0;
static uint32_t g_ctx_id = 0;
static uint8_t *g_vtcm = NULL;
static uint32_t g_vtcm_size = 0;

typedef struct {
    _Atomic uint32_t seq __attribute__((aligned(128)));
    _Atomic uint32_t done_cnt __attribute__((aligned(128)));
    _Atomic uint32_t sleeping __attribute__((aligned(128)));
    uint32_t quit;
    uint32_t n_workers_active;
    const float *q;
    const float *k;
    const float *v;
    const float *gate;
    const float *beta;
    float *state;
    float *out;
    uint32_t M;
    uint32_t KH;
    uint32_t VH;
    uint32_t do_exp;
    float scale;
} gdn_pool_t;

static gdn_pool_t g_pool __attribute__((aligned(128)));
static uint8_t g_worker_stacks[N_WORKERS][WORKER_STACK_BYTES] __attribute__((aligned(128)));
static qurt_thread_t g_workers[N_WORKERS];
static uint32_t g_n_workers = 0;

static void run_gdn_slice(uint32_t tid, uint32_t n_threads) {
    const uint32_t M = g_pool.M;
    const uint32_t KH = g_pool.KH;
    const uint32_t VH = g_pool.VH;
    const uint32_t do_exp = g_pool.do_exp;
    const float scale = g_pool.scale;

    /* Pin 1 head's 64 KB state in this thread's VTCM scratchpad (always fits even in 2 MB VTCM!) */
    float *s_vtcm = (float *)(g_vtcm + (size_t)tid * GDN_STATE_BYTES);

    for (uint32_t h = tid; h < VH; h += n_threads) {
        /* Map value head h -> key/query head (supports VH == KH or VH == 2 * KH) */
        uint32_t kh = (VH == KH) ? h : (h >> 1);
        float *s_dram = g_pool.state + (size_t)h * GDN_STATE_FLOATS;

        /* Load 64 KB state into VTCM once for all M tokens via HVX (no libc memcpy helper) */
        {
            HVX_Vector * restrict dv = (HVX_Vector *)s_vtcm;
            const HVX_Vector * restrict sv = (const HVX_Vector *)s_dram;
            for (uint32_t vi = 0; vi < GDN_STATE_BYTES / VLEN; vi++) dv[vi] = sv[vi];
        }

        for (uint32_t t = 0; t < M; t++) {
            const float *q_t = g_pool.q + ((size_t)t * KH + kh) * GDN_SV;
            const float *k_t = g_pool.k + ((size_t)t * KH + kh) * GDN_SV;
            const float *v_t = g_pool.v + ((size_t)t * VH + h) * GDN_SV;
            float *out_t     = g_pool.out + ((size_t)t * VH + h) * GDN_SV;

            float g_val = g_pool.gate[(size_t)t * VH + h];
            if (do_exp) g_val = gdn_expf(g_val);
            float b_val = g_pool.beta[(size_t)t * VH + h];

            HVX_Vector q_vec[4], k_vec[4];
            for (uint32_t i = 0; i < 4U; i++) {
                q_vec[i] = ((const HVX_Vector *)q_t)[i];
                k_vec[i] = ((const HVX_Vector *)k_t)[i];
            }

            for (uint32_t j = 0; j < GDN_SV; j += 8U) {
                float *r0 = s_vtcm + (size_t)(j + 0U) * GDN_SV;
                float *r1 = s_vtcm + (size_t)(j + 1U) * GDN_SV;
                float *r2 = s_vtcm + (size_t)(j + 2U) * GDN_SV;
                float *r3 = s_vtcm + (size_t)(j + 3U) * GDN_SV;
                float *r4 = s_vtcm + (size_t)(j + 4U) * GDN_SV;
                float *r5 = s_vtcm + (size_t)(j + 5U) * GDN_SV;
                float *r6 = s_vtcm + (size_t)(j + 6U) * GDN_SV;
                float *r7 = s_vtcm + (size_t)(j + 7U) * GDN_SV;

                float sums[8];
                gdn_mul_scalar_dot8_sv128(r0, r1, r2, r3, r4, r5, r6, r7, g_val, k_vec, sums);

                float delta_b[8];
                for (uint32_t u = 0; u < 8U; u++) {
                    delta_b[u] = (v_t[j + u] - sums[u]) * b_val;
                }

                gdn_add_scaled_dot8_sv128(r0, r1, r2, r3, r4, r5, r6, r7, k_vec, delta_b, q_vec, out_t + j, scale);
            }
        }

        /* Write back final 64 KB state to DRAM once after all M tokens via HVX */
        {
            HVX_Vector * restrict dv = (HVX_Vector *)s_dram;
            const HVX_Vector * restrict sv = (const HVX_Vector *)s_vtcm;
            for (uint32_t vi = 0; vi < GDN_STATE_BYTES / VLEN; vi++) dv[vi] = sv[vi];
        }
    }
}

static void worker_entry(void *arg) {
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
                if (cur == last_seq) qurt_futex_wait((void *)&g_pool.seq, (int)last_seq);
                atomic_fetch_sub_explicit(&g_pool.sleeping, 1U, memory_order_seq_cst);
                continue;
            }
        }
        last_seq = cur;
        if (g_pool.quit) break;
        run_gdn_slice(wid + 1U, g_pool.n_workers_active + 1U);
        atomic_fetch_add_explicit(&g_pool.done_cnt, 1U, memory_order_release);
    }
    qurt_hvx_unlock();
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
    req.dcvs_v3.set_latency = TRUE;
    req.dcvs_v3.latency = 100;
    HAP_power_set((void *)&g_pstate, &req);

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HVX;
    req.hvx.power_up = TRUE;
    HAP_power_set((void *)&g_pstate, &req);
}

int gdn_probe_open_session(int *vtcm_bytes) {
    *vtcm_bytes = 0;
    if (g_ctx_id != 0 && g_vtcm) {
        *vtcm_bytes = (int)g_vtcm_size;
        return AEE_SUCCESS;
    }
    power_up_turbo();
    static const uint32_t sizes[3] = { 4U * 1024U * 1024U, 2U * 1024U * 1024U, 512U * 1024U };
    for (int i = 0; i < 3; i++) {
        compute_res_attr_t attr;
        if (HAP_compute_res_attr_init(&attr) != AEE_SUCCESS) return AEE_EFAILED;
        if (HAP_compute_res_attr_set_vtcm_param(&attr, sizes[i], 0) != AEE_SUCCESS) continue;
        g_ctx_id = HAP_compute_res_acquire(&attr, 100000);
        if (g_ctx_id != 0) {
            g_vtcm = (uint8_t *)HAP_compute_res_attr_get_vtcm_ptr(&attr);
            if (g_vtcm) {
                g_vtcm_size = sizes[i];
                break;
            }
            HAP_compute_res_release(g_ctx_id);
            g_ctx_id = 0;
        }
    }
    if (!g_vtcm || g_vtcm_size < 4U * GDN_STATE_BYTES) return AEE_ENOMEMORY;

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
        if (qurt_thread_create(&g_workers[i], &attr, worker_entry, (void *)(uintptr_t)i) != 0) break;
        g_n_workers++;
    }
    *vtcm_bytes = (int)g_vtcm_size;
    return AEE_SUCCESS;
}

int gdn_probe_close_session(void) {
    if (g_n_workers > 0) {
        g_pool.quit = 1;
        atomic_fetch_add_explicit(&g_pool.seq, 1U, memory_order_seq_cst);
        qurt_futex_wake((void *)&g_pool.seq, (int)g_n_workers);
        for (uint32_t i = 0; i < g_n_workers; i++) {
            int st = 0;
            qurt_thread_join(g_workers[i], &st);
        }
        g_n_workers = 0;
    }
    if (g_ctx_id != 0) {
        HAP_compute_res_release(g_ctx_id);
        g_ctx_id = 0;
        g_vtcm = NULL;
        g_vtcm_size = 0;
    }
    return AEE_SUCCESS;
}

int gdn_probe_run_gdn_f32(
    const float *q, int qLen,
    const float *k, int kLen,
    const float *v, int vLen,
    const float *gate, int gateLen,
    const float *beta, int betaLen,
    float *state, int stateLen,
    float *y_out, int y_outLen,
    int M, int KH, int VH, int do_exp, float scale
) {
    if (!g_vtcm) return AEE_EFAILED;
    if (M <= 0 || KH <= 0 || VH <= 0 || (VH != KH && VH != 2 * KH)) return AEE_EBADPARM;
    if ((size_t)qLen < (size_t)M * KH * GDN_SV ||
        (size_t)kLen < (size_t)M * KH * GDN_SV ||
        (size_t)vLen < (size_t)M * VH * GDN_SV ||
        (size_t)gateLen < (size_t)M * VH ||
        (size_t)betaLen < (size_t)M * VH ||
        (size_t)stateLen < (size_t)VH * GDN_STATE_FLOATS ||
        (size_t)y_outLen < (size_t)M * VH * GDN_SV) return AEE_EBADPARM;

    g_pool.quit = 0;
    g_pool.q = q;
    g_pool.k = k;
    g_pool.v = v;
    g_pool.gate = gate;
    g_pool.beta = beta;
    g_pool.state = state;
    g_pool.out = y_out;
    g_pool.M = (uint32_t)M;
    g_pool.KH = (uint32_t)KH;
    g_pool.VH = (uint32_t)VH;
    g_pool.do_exp = (uint32_t)do_exp;
    g_pool.scale = scale;
    g_pool.n_workers_active = g_n_workers;

    if (g_n_workers > 0) {
        atomic_store_explicit(&g_pool.done_cnt, 0U, memory_order_relaxed);
        atomic_fetch_add_explicit(&g_pool.seq, 1U, memory_order_seq_cst);
        if (atomic_load_explicit(&g_pool.sleeping, memory_order_seq_cst) > 0U) {
            qurt_futex_wake((void *)&g_pool.seq, (int)g_n_workers);
        }
        run_gdn_slice(0U, g_n_workers + 1U);
        while (atomic_load_explicit(&g_pool.done_cnt, memory_order_acquire) < g_n_workers) {
            asm volatile("pause(#16)" ::: "memory");
        }
    } else {
        run_gdn_slice(0U, 1U);
    }
    return AEE_SUCCESS;
}
