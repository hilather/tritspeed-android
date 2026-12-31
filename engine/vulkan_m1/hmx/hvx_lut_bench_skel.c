/*
 * Clean-room FastRPC skeleton dispatcher for hvx_lut_bench.idl.
 *
 * Exports hvx_lut_bench_skel_invoke() matching Qualcomm's QAIC wire marshaling:
 *   - Method 0: open_session (0 in, 1 out: primOut[4])
 *   - Method 1: bench_q4_hmx (3 in: primIn[7], A, B; 2 out: primOut[2], C)
 *   - Method 2: bench_vlut32_fp16_hmx (same)
 *   - Method 3: bench_vlut32_int8_vrmpy (same)
 *   - Method 4: bench_hvx_lut_gemv (same)
 *   - Method 5: close_session (0 in, 0 out)
 *
 * Works with npu-cleanroom-kit (no qaic / no HEXAGON_SDK_ROOT required) and is
 * also unit-testable directly on the Linux host.
 */

#include <stdint.h>
#include <stddef.h>

#ifdef NPU_CLEANROOM_KIT
#include "AEEStdDef.h"
#include "AEEStdErr.h"
#elif !defined(HVX_LUT_BENCH_HOST_TEST)
#include "AEEStdDef.h"
#include "AEEStdErr.h"
#else
#define AEE_SUCCESS      0
#define AEE_EFAILED      1
#define AEE_EBADPARM     0x0E
#define AEE_EUNSUPPORTED 0x14
#endif

#ifndef AEE_EUNSUPPORTED
#define AEE_EUNSUPPORTED 0x14
#endif

#define HVX_LUT_BENCH_DSP_ONLY 1
#include "hvx_lut_bench_common.h"

typedef struct {
    void *pv;
    size_t nLen;
} hlb_remote_buf_t;

typedef union {
    hlb_remote_buf_t buf;
    uint32_t h;
} hlb_remote_arg_t;

extern int hvx_lut_bench_open_session(int *lock_api_used, int *vtcm_bytes, int *n_workers, int *selftest_mask);
extern int hvx_lut_bench_bench_q4_hmx(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_q4, int B_q4Len,
    unsigned short *C_fp16, int C_fp16Len,
    int M, int K, int N, int iters,
    int *pcyc_lo, int *pcyc_hi
);
extern int hvx_lut_bench_bench_vlut32_fp16_hmx(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_t3_fp16, int B_t3_fp16Len,
    unsigned short *C_fp16, int C_fp16Len,
    int M, int K, int N, int iters,
    int *pcyc_lo, int *pcyc_hi
);
extern int hvx_lut_bench_bench_vlut32_int8_vrmpy(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_t3_int8, int B_t3_int8Len,
    unsigned short *C_fp16, int C_fp16Len,
    int M, int K, int N, int iters,
    int *pcyc_lo, int *pcyc_hi
);
extern int hvx_lut_bench_bench_hvx_lut_gemv(
    const unsigned short *A_fp16, int A_fp16Len,
    const unsigned char *B_lut, int B_lutLen,
    unsigned short *C_fp16, int C_fp16Len,
    int M, int K, int N, int iters,
    int *pcyc_lo, int *pcyc_hi
);
extern int hvx_lut_bench_close_session(void);

typedef int (*bench_fn_t)(
    const unsigned short *, int,
    const unsigned char *, int,
    unsigned short *, int,
    int, int, int, int,
    int *, int *
);

static int dispatch_bench(uint32_t sc, hlb_remote_arg_t *pra, bench_fn_t fn) {
    uint32_t in_bufs  = (sc >> 16) & 0xFFU;
    uint32_t out_bufs = (sc >> 8)  & 0xFFU;
    uint32_t in_h     = (sc >> 4)  & 0x0FU;
    uint32_t out_h    = sc & 0x0FU;
    if (in_bufs != 3U || out_bufs != 2U || in_h != 0U || out_h != 0U || !pra) {
        return AEE_EBADPARM;
    }
    if (!pra[0].buf.pv || pra[0].buf.nLen < 7U * sizeof(uint32_t) ||
        !pra[1].buf.pv || !pra[2].buf.pv ||
        !pra[3].buf.pv || pra[3].buf.nLen < 2U * sizeof(uint32_t) ||
        !pra[4].buf.pv) {
        return AEE_EBADPARM;
    }

    const uint32_t *primIn = (const uint32_t *)pra[0].buf.pv;
    uint32_t a_len = primIn[0];
    uint32_t b_len = primIn[1];
    uint32_t c_len = primIn[2];
    int M     = (int)primIn[3];
    int K     = (int)primIn[4];
    int N     = (int)primIn[5];
    int iters = (int)primIn[6];

    if (a_len > 0x3FFFFFFFU || c_len > 0x3FFFFFFFU || b_len > 0x7FFFFFFFU) {
        return AEE_EBADPARM;
    }
    if (pra[1].buf.nLen < (size_t)a_len * sizeof(unsigned short) ||
        pra[2].buf.nLen < (size_t)b_len ||
        pra[4].buf.nLen < (size_t)c_len * sizeof(unsigned short)) {
        return AEE_EBADPARM;
    }

    int pcyc_lo = 0, pcyc_hi = 0;
    int rc = fn(
        (const unsigned short *)pra[1].buf.pv, (int)a_len,
        (const unsigned char *)pra[2].buf.pv, (int)b_len,
        (unsigned short *)pra[4].buf.pv, (int)c_len,
        M, K, N, iters,
        &pcyc_lo, &pcyc_hi
    );

    uint32_t *primOut = (uint32_t *)pra[3].buf.pv;
    primOut[0] = (uint32_t)pcyc_lo;
    primOut[1] = (uint32_t)pcyc_hi;
    return rc;
}

__attribute__((visibility("default")))
int hvx_lut_bench_skel_invoke(uint32_t _sc, hlb_remote_arg_t *_pra) {
    uint32_t attr   = (_sc >> 29) & 0x07U;
    uint32_t method = (_sc >> 24) & 0x1FU;
    if (attr != 0U) {
        return AEE_EUNSUPPORTED;
    }

    switch (method) {
        case HLB_METHOD_OPEN_SESSION: {
            uint32_t in_bufs  = (_sc >> 16) & 0xFFU;
            uint32_t out_bufs = (_sc >> 8)  & 0xFFU;
            uint32_t in_h     = (_sc >> 4)  & 0x0FU;
            uint32_t out_h    = _sc & 0x0FU;
            if (in_bufs != 0U || out_bufs != 1U || in_h != 0U || out_h != 0U || !_pra ||
                !_pra[0].buf.pv || _pra[0].buf.nLen < 4U * sizeof(uint32_t)) {
                return AEE_EBADPARM;
            }
            int lock_api = 0, vtcm_bytes = 0, n_workers = 0, selftest = 0;
            int rc = hvx_lut_bench_open_session(&lock_api, &vtcm_bytes, &n_workers, &selftest);
            uint32_t *primOut = (uint32_t *)_pra[0].buf.pv;
            primOut[0] = (uint32_t)lock_api;
            primOut[1] = (uint32_t)vtcm_bytes;
            primOut[2] = (uint32_t)n_workers;
            primOut[3] = (uint32_t)selftest;
            return rc;
        }
        case HLB_METHOD_BENCH_Q4_HMX:
            return dispatch_bench(_sc, _pra, hvx_lut_bench_bench_q4_hmx);
        case HLB_METHOD_BENCH_VLUT32_FP16:
            return dispatch_bench(_sc, _pra, hvx_lut_bench_bench_vlut32_fp16_hmx);
        case HLB_METHOD_BENCH_VLUT32_INT8:
            return dispatch_bench(_sc, _pra, hvx_lut_bench_bench_vlut32_int8_vrmpy);
        case HLB_METHOD_BENCH_HVX_LUT_GEMV:
            return dispatch_bench(_sc, _pra, hvx_lut_bench_bench_hvx_lut_gemv);
        case HLB_METHOD_CLOSE_SESSION: {
            uint32_t in_bufs  = (_sc >> 16) & 0xFFU;
            uint32_t out_bufs = (_sc >> 8)  & 0xFFU;
            uint32_t in_h     = (_sc >> 4)  & 0x0FU;
            uint32_t out_h    = _sc & 0x0FU;
            if (in_bufs != 0U || out_bufs != 0U || in_h != 0U || out_h != 0U) {
                return AEE_EBADPARM;
            }
            return hvx_lut_bench_close_session();
        }
        default:
            return AEE_EUNSUPPORTED;
    }
}
