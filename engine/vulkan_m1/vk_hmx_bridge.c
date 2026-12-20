#include "vk_hmx_bridge.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

size_t tf_hmx_q4_bytes(uint32_t n_out, uint32_t k_in) {
    if ((n_out & 63u) != 0 || (k_in % 512u) != 0) return 0;
    return (size_t)(n_out / 64u) * (size_t)(k_in / 512u) * 20480u;
}

#ifndef __ANDROID__

int tf_hmx_init(void) { return -1; }
int tf_hmx_ready(void) { return 0; }
void tf_hmx_shutdown(void) {}
void *tf_hmx_pack_q4_from_vk(const uint8_t *w, const uint16_t *s, const uint16_t *b, uint32_t n, uint32_t k) {
    (void)w; (void)s; (void)b; (void)n; (void)k;
    return NULL;
}
void tf_hmx_free_weight(void *p) { (void)p; }
int tf_hmx_gemm_q4_bf16(const uint16_t *a, uint32_t as, const void *b, uint16_t *c, uint32_t cs, uint32_t co, uint32_t m, uint32_t k, uint32_t n) {
    (void)a; (void)as; (void)b; (void)c; (void)cs; (void)co; (void)m; (void)k; (void)n;
    return -1;
}

#else

#include <dlfcn.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

typedef uint32_t remote_handle;
typedef struct {
    void *pv;
    size_t nLen;
} remote_buf;
typedef union {
    remote_buf buf;
    uint32_t h;
} remote_arg;

struct remote_rpc_control_unsigned_module {
    int domain;
    int enable;
};

#define CDSP_DOMAIN_ID 3
#define DSPRPC_CONTROL_UNSIGNED_MODULE 2
#define RPCMEM_HEAP_ID_SYSTEM 25
#define RPCMEM_DEFAULT_FLAGS 1
#define RPCMEM_TRY_MAP_STATIC 0x04000000u

#define REMOTE_SCALARS_MAKEX(attr, method, in, out, oin, oout) \
    ((((uint32_t)(attr)   & 0x7u)  << 29) | \
     (((uint32_t)(method) & 0x1Fu) << 24) | \
     (((uint32_t)(in)     & 0xFFu) << 16) | \
     (((uint32_t)(out)    & 0xFFu) << 8)  | \
     (((uint32_t)(oin)    & 0xFu)  << 4)  | \
     (((uint32_t)(oout)   & 0xFu)))

typedef int (*fn_remote_session_control)(uint32_t req, void *data, uint32_t datalen);
typedef int (*fn_remote_handle_open)(const char *name, remote_handle *ph);
typedef int (*fn_remote_handle_invoke)(remote_handle h, uint32_t sc, remote_arg *pra);
typedef int (*fn_remote_handle_close)(remote_handle h);
typedef void (*fn_rpcmem_init)(void);
typedef void (*fn_rpcmem_deinit)(void);
typedef void *(*fn_rpcmem_alloc)(int heapid, uint32_t flags, int size);
typedef void (*fn_rpcmem_free)(void *po);

static void *g_dl = NULL;
static fn_remote_session_control p_session_control = NULL;
static fn_remote_handle_open p_handle_open = NULL;
static fn_remote_handle_invoke p_handle_invoke = NULL;
static fn_remote_handle_close p_handle_close = NULL;
static fn_rpcmem_init p_rpcmem_init = NULL;
static fn_rpcmem_deinit p_rpcmem_deinit = NULL;
static fn_rpcmem_alloc p_rpcmem_alloc = NULL;
static fn_rpcmem_free p_rpcmem_free = NULL;

static remote_handle g_h = (remote_handle)-1;
static int g_ready = 0;

/* Persistent ION scratch buffers for A_fp16 (max 128*4096*2 = 1 MB) and C_fp16 (max 128*8192*2 = 2 MB) */
static uint16_t *g_a_buf = NULL;
static size_t g_a_cap = 0;
static uint16_t *g_c_buf = NULL;
static size_t g_c_cap = 0;

static inline uint16_t bf16_to_fp16(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    __fp16 h = (__fp16)f;
    uint16_t r;
    memcpy(&r, &h, 2);
    return r;
}

static inline uint16_t fp16_to_bf16(uint16_t hbits) {
    __fp16 h;
    memcpy(&h, &hbits, 2);
    float f = (float)h;
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static void *hmx_rpcmem_alloc(size_t bytes) {
    if (!p_rpcmem_alloc || bytes == 0 || bytes > 0x7FFFFFFFu) return NULL;
    void *p = p_rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS | RPCMEM_TRY_MAP_STATIC, (int)bytes);
    if (!p) p = p_rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)bytes);
    return p;
}

int tf_hmx_init(void) {
    if (g_ready) return 0;

    g_dl = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!g_dl) g_dl = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
    if (!g_dl) {
        fprintf(stderr, "VK_HMX: dlopen(libcdsprpc.so) failed: %s\n", dlerror());
        return -1;
    }

    p_session_control = (fn_remote_session_control)dlsym(g_dl, "remote_session_control");
    p_handle_open     = (fn_remote_handle_open)dlsym(g_dl, "remote_handle_open");
    p_handle_invoke   = (fn_remote_handle_invoke)dlsym(g_dl, "remote_handle_invoke");
    p_handle_close    = (fn_remote_handle_close)dlsym(g_dl, "remote_handle_close");
    p_rpcmem_init     = (fn_rpcmem_init)dlsym(g_dl, "rpcmem_init");
    p_rpcmem_deinit   = (fn_rpcmem_deinit)dlsym(g_dl, "rpcmem_deinit");
    p_rpcmem_alloc    = (fn_rpcmem_alloc)dlsym(g_dl, "rpcmem_alloc");
    p_rpcmem_free     = (fn_rpcmem_free)dlsym(g_dl, "rpcmem_free");

    if (!p_session_control || !p_handle_open || !p_handle_invoke || !p_handle_close ||
        !p_rpcmem_init || !p_rpcmem_alloc || !p_rpcmem_free) {
        fprintf(stderr, "VK_HMX: missing FastRPC symbols in libcdsprpc.so\n");
        return -2;
    }

    p_rpcmem_init();

    struct remote_rpc_control_unsigned_module req;
    req.domain = CDSP_DOMAIN_ID;
    req.enable = 1;
    int unsigned_rc = p_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &req, sizeof(req));
    if (unsigned_rc != 0) {
        fprintf(stderr, "VK_HMX: remote_session_control(UNSIGNED_MODULE) rc=0x%x\n", unsigned_rc);
    }

    int rc = p_handle_open("file:///libhmx_prefill_skel.so?hmx_prefill_skel_invoke&_modver=1.0&_dom=cdsp", &g_h);
    if (rc != 0) {
        int rc_uri = rc;
        rc = p_handle_open("hmx_prefill", &g_h);
        if (rc != 0) {
            fprintf(stderr, "VK_HMX: remote_handle_open(uri) rc=0x%x, remote_handle_open(hmx_prefill) rc=0x%x\n", rc_uri, rc);
            return -3;
        }
    }
    if (g_h == (remote_handle)-1) {
        fprintf(stderr, "VK_HMX: remote_handle_open(hmx_prefill) returned invalid handle\n");
        return -3;
    }

    /* Call method 0: open_session(&lock_api) */
    uint32_t lock_api = 0;
    remote_arg pra[1];
    memset(pra, 0, sizeof(pra));
    pra[0].buf.pv = &lock_api;
    pra[0].buf.nLen = sizeof(lock_api);
    rc = p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 0, 0, 1, 0, 0), pra);
    if (rc != 0) {
        fprintf(stderr, "VK_HMX: open_session failed rc=0x%x\n", rc);
        p_handle_close(g_h);
        g_h = (remote_handle)-1;
        return -4;
    }

    g_a_cap = 128u * 4096u;
    g_c_cap = 128u * 8192u;
    g_a_buf = (uint16_t *)hmx_rpcmem_alloc(g_a_cap * 2u);
    g_c_buf = (uint16_t *)hmx_rpcmem_alloc(g_c_cap * 2u);
    if (!g_a_buf || !g_c_buf) {
        fprintf(stderr, "VK_HMX: rpcmem_alloc scratch failed\n");
        tf_hmx_shutdown();
        return -5;
    }

    g_ready = 1;
    fprintf(stderr, "VK_HMX_READY lock_api=%u (Hexagon v81 CDSP Q4->FP16 HMX active)\n", lock_api);
    return 0;
}

int tf_hmx_ready(void) { return g_ready; }

void tf_hmx_shutdown(void) {
    if (g_h != (remote_handle)-1 && p_handle_invoke && p_handle_close) {
        (void)p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 2, 0, 0, 0, 0), NULL);
        p_handle_close(g_h);
        g_h = (remote_handle)-1;
    }
    if (g_a_buf && p_rpcmem_free) { p_rpcmem_free(g_a_buf); g_a_buf = NULL; }
    if (g_c_buf && p_rpcmem_free) { p_rpcmem_free(g_c_buf); g_c_buf = NULL; }
    g_a_cap = g_c_cap = 0;
    g_ready = 0;
}

void *tf_hmx_pack_q4_from_vk(
    const uint8_t *w_q4,
    const uint16_t *sc_bf16,
    const uint16_t *bi_bf16,
    uint32_t n_out,
    uint32_t k_in
) {
    if (!g_ready || !p_rpcmem_alloc) return NULL;
    size_t total = tf_hmx_q4_bytes(n_out, k_in);
    if (total == 0) return NULL;

    uint8_t *dst_base = (uint8_t *)hmx_rpcmem_alloc(total);
    if (!dst_base) return NULL;

    uint32_t n_ntiles = n_out / 64u;
    uint32_t n_ktiles = k_in / 512u;
    uint32_t gpr = k_in / 64u;
    uint32_t k_half = k_in / 2u;
    uint8_t *out = dst_base;

    for (uint32_t ni = 0; ni < n_ntiles; ni++) {
        uint32_t n0 = ni * 64u;
        for (uint32_t kti = 0; kti < n_ktiles; kti++) {
            uint32_t k0 = kti * 512u;
            for (uint32_t h = 0; h < 2u; h++) {
                uint32_t col_base = n0 + h * 32u;
                for (uint32_t g = 0; g < 8u; g++) {
                    uint32_t kg0 = k0 + g * 64u;
                    uint32_t g_idx = kti * 8u + g;
                    uint16_t sc_vec[64];
                    uint16_t bi_vec[64];
                    uint8_t q_blk[64][32];

                    for (uint32_t c = 0; c < 32u; c++) {
                        uint32_t row_n = col_base + c;
                        uint16_t sc_h = bf16_to_fp16(sc_bf16[(size_t)row_n * gpr + g_idx]);
                        uint16_t bi_h = bf16_to_fp16(bi_bf16[(size_t)row_n * gpr + g_idx]);
                        sc_vec[2u * c]     = sc_h;
                        sc_vec[2u * c + 1] = sc_h;
                        bi_vec[2u * c]     = bi_h;
                        bi_vec[2u * c + 1] = bi_h;

                        const uint8_t *w_row = w_q4 + (size_t)row_n * k_half + (kg0 / 2u);
                        for (uint32_t r = 0; r < 64u; r += 2u) {
                            uint8_t packed = w_row[r >> 1];
                            q_blk[r][c]     = packed & 0x0Fu;
                            q_blk[r + 1][c] = (packed >> 4) & 0x0Fu;
                        }
                    }

                    memcpy(out, sc_vec, 128); out += 128;
                    memcpy(out, bi_vec, 128); out += 128;

                    for (uint32_t q = 0; q < 8u; q++) {
                        uint32_t v0 = q * 4u;
                        uint8_t vec[128];
                        for (uint32_t c = 0; c < 32u; c++) {
                            uint8_t e0_e = q_blk[2u * (v0 + 0u) + 0u][c];
                            uint8_t e0_o = q_blk[2u * (v0 + 0u) + 1u][c];
                            uint8_t e2_e = q_blk[2u * (v0 + 2u) + 0u][c];
                            uint8_t e2_o = q_blk[2u * (v0 + 2u) + 1u][c];
                            vec[2u * c + 0u] = (uint8_t)(e0_e | (e2_e << 4));
                            vec[2u * c + 1u] = (uint8_t)(e0_o | (e2_o << 4));

                            uint8_t e1_e = q_blk[2u * (v0 + 1u) + 0u][c];
                            uint8_t e1_o = q_blk[2u * (v0 + 1u) + 1u][c];
                            uint8_t e3_e = q_blk[2u * (v0 + 3u) + 0u][c];
                            uint8_t e3_o = q_blk[2u * (v0 + 3u) + 1u][c];
                            vec[64u + 2u * c + 0u] = (uint8_t)(e1_e | (e3_e << 4));
                            vec[64u + 2u * c + 1u] = (uint8_t)(e1_o | (e3_o << 4));
                        }
                        memcpy(out, vec, 128); out += 128;
                    }
                }
            }
        }
    }
    return dst_base;
}

void tf_hmx_free_weight(void *ptr) {
    if (ptr && p_rpcmem_free) p_rpcmem_free(ptr);
}

static void convert_bf16_to_fp16_row(uint16_t * __restrict dst, const uint16_t * __restrict src, uint32_t n) {
    uint32_t i = 0;
#if defined(__aarch64__)
    for (; i + 16u <= n; i += 16u) {
        __builtin_prefetch(src + i + 64u, 0, 0);
        uint16x8_t b0 = vld1q_u16(src + i);
        uint16x8_t b1 = vld1q_u16(src + i + 8u);
        uint32x4_t l0 = vshll_n_u16(vget_low_u16(b0), 16);
        uint32x4_t h0 = vshll_n_u16(vget_high_u16(b0), 16);
        uint32x4_t l1 = vshll_n_u16(vget_low_u16(b1), 16);
        uint32x4_t h1 = vshll_n_u16(vget_high_u16(b1), 16);
        vst1q_u16(dst + i,      vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(vreinterpretq_f32_u32(l0)), vcvt_f16_f32(vreinterpretq_f32_u32(h0)))));
        vst1q_u16(dst + i + 8u, vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(vreinterpretq_f32_u32(l1)), vcvt_f16_f32(vreinterpretq_f32_u32(h1)))));
    }
    for (; i + 8u <= n; i += 8u) {
        uint16x8_t b = vld1q_u16(src + i);
        uint32x4_t lo32 = vshll_n_u16(vget_low_u16(b), 16);
        uint32x4_t hi32 = vshll_n_u16(vget_high_u16(b), 16);
        float16x4_t lo16 = vcvt_f16_f32(vreinterpretq_f32_u32(lo32));
        float16x4_t hi16 = vcvt_f16_f32(vreinterpretq_f32_u32(hi32));
        vst1q_u16(dst + i, vreinterpretq_u16_f16(vcombine_f16(lo16, hi16)));
    }
#endif
    for (; i < n; i++) dst[i] = bf16_to_fp16(src[i]);
}

static void convert_fp16_to_bf16_row(uint16_t * __restrict dst, const uint16_t * __restrict src, uint32_t n) {
    uint32_t i = 0;
#if defined(__aarch64__)
    const uint32x4_t c_7fff = vdupq_n_u32(0x7FFFu);
    const uint32x4_t c_1 = vdupq_n_u32(1u);
    for (; i + 16u <= n; i += 16u) {
        __builtin_prefetch(src + i + 64u, 0, 0);
        float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(src + i));
        float16x8_t h1 = vreinterpretq_f16_u16(vld1q_u16(src + i + 8u));
        uint32x4_t u0 = vreinterpretq_u32_f32(vcvt_f32_f16(vget_low_f16(h0)));
        uint32x4_t u1 = vreinterpretq_u32_f32(vcvt_f32_f16(vget_high_f16(h0)));
        uint32x4_t u2 = vreinterpretq_u32_f32(vcvt_f32_f16(vget_low_f16(h1)));
        uint32x4_t u3 = vreinterpretq_u32_f32(vcvt_f32_f16(vget_high_f16(h1)));
        u0 = vaddq_u32(u0, vaddq_u32(c_7fff, vandq_u32(vshrq_n_u32(u0, 16), c_1)));
        u1 = vaddq_u32(u1, vaddq_u32(c_7fff, vandq_u32(vshrq_n_u32(u1, 16), c_1)));
        u2 = vaddq_u32(u2, vaddq_u32(c_7fff, vandq_u32(vshrq_n_u32(u2, 16), c_1)));
        u3 = vaddq_u32(u3, vaddq_u32(c_7fff, vandq_u32(vshrq_n_u32(u3, 16), c_1)));
        vst1q_u16(dst + i,      vcombine_u16(vshrn_n_u32(u0, 16), vshrn_n_u32(u1, 16)));
        vst1q_u16(dst + i + 8u, vcombine_u16(vshrn_n_u32(u2, 16), vshrn_n_u32(u3, 16)));
    }
    for (; i + 8u <= n; i += 8u) {
        float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(src + i));
        uint32x4_t u0 = vreinterpretq_u32_f32(vcvt_f32_f16(vget_low_f16(h)));
        uint32x4_t u1 = vreinterpretq_u32_f32(vcvt_f32_f16(vget_high_f16(h)));
        u0 = vaddq_u32(u0, vaddq_u32(c_7fff, vandq_u32(vshrq_n_u32(u0, 16), c_1)));
        u1 = vaddq_u32(u1, vaddq_u32(c_7fff, vandq_u32(vshrq_n_u32(u1, 16), c_1)));
        uint16x4_t b0 = vshrn_n_u32(u0, 16);
        uint16x4_t b1 = vshrn_n_u32(u1, 16);
        vst1q_u16(dst + i, vcombine_u16(b0, b1));
    }
#endif
    for (; i < n; i++) dst[i] = fp16_to_bf16(src[i]);
}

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
) {
    if (!g_ready || !B_q4_rpcmem) return -1;
    if (M > 128u) {
        /* The DSP scratch holds 128 rows: a longer chunk runs as 128-row blocks against the same weights. */
        for (uint32_t r0 = 0; r0 < M; r0 += 128u) {
            uint32_t m = (M - r0 < 128u) ? (M - r0) : 128u;
            int rc = tf_hmx_gemm_q4_bf16(A_bf16 + (size_t)r0 * a_row_stride_elems, a_row_stride_elems, B_q4_rpcmem,
                                         C_bf16 + (size_t)r0 * c_row_stride_elems, c_row_stride_elems, c_col_offset,
                                         m, K, N);
            if (rc != 0) return rc;
        }
        return 0;
    }
    if (M == 0 || (K % 512u) != 0 || (N & 63u) != 0) return -2;
    size_t a_len = (size_t)M * (size_t)K;
    size_t c_len = (size_t)M * (size_t)N;
    size_t q4_bytes = tf_hmx_q4_bytes(N, K);
    if (a_len > g_a_cap || c_len > g_c_cap || q4_bytes == 0) return -3;

    for (uint32_t r = 0; r < M; r++) {
        convert_bf16_to_fp16_row(g_a_buf + (size_t)r * K, A_bf16 + (size_t)r * a_row_stride_elems, K);
    }

    uint32_t primIn[6];
    primIn[0] = (uint32_t)a_len;
    primIn[1] = (uint32_t)q4_bytes;
    primIn[2] = (uint32_t)c_len;
    primIn[3] = M;
    primIn[4] = K;
    primIn[5] = N;

    remote_arg pra[4];
    memset(pra, 0, sizeof(pra));
    pra[0].buf.pv = primIn;
    pra[0].buf.nLen = sizeof(primIn);
    pra[1].buf.pv = g_a_buf;
    pra[1].buf.nLen = a_len * 2u;
    pra[2].buf.pv = (void *)B_q4_rpcmem;
    pra[2].buf.nLen = q4_bytes;
    pra[3].buf.pv = g_c_buf;
    pra[3].buf.nLen = c_len * 2u;

    int rc = p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 1, 3, 1, 0, 0), pra);
    if (rc != 0) return rc;

    for (uint32_t r = 0; r < M; r++) {
        convert_fp16_to_bf16_row(C_bf16 + (size_t)r * c_row_stride_elems + c_col_offset, g_c_buf + (size_t)r * N, N);
    }
    return 0;
}

#endif
