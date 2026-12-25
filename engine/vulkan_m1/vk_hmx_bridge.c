#include "vk_hmx_bridge.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

size_t tf_hmx_q4_bytes(uint32_t n_out, uint32_t k_in) {
    if ((n_out & 63u) != 0 || (k_in % 512u) != 0) return 0;
    return (size_t)(n_out / 64u) * (size_t)(k_in / 512u) * 20480u;
}

#if !defined(__ANDROID__) && !defined(TF_HMX_HOST_TEST)

int tf_hmx_init(void) { return -1; }
int tf_hmx_ready(void) { return 0; }
void tf_hmx_shutdown(void) {}
void tf_hmx_free_scratch(void) {}
void *tf_hmx_pack_q4_from_vk(const uint8_t *w, const uint16_t *s, const uint16_t *b, uint32_t n, uint32_t k) {
    (void)w; (void)s; (void)b; (void)n; (void)k;
    return NULL;
}
void *tf_hmx_pack_q4_from_vk_mt(const uint8_t *w, const uint16_t *s, const uint16_t *b, uint32_t n, uint32_t k, uint32_t t) {
    (void)w; (void)s; (void)b; (void)n; (void)k; (void)t;
    return NULL;
}
void *tf_hmx_pack_q4_into_buf_mt(void *dst, size_t cap, const uint8_t *w, const uint16_t *s, const uint16_t *b, uint32_t n, uint32_t k, uint32_t t) {
    (void)dst; (void)cap; (void)w; (void)s; (void)b; (void)n; (void)k; (void)t;
    return NULL;
}
int tf_hmx_arena_init(size_t total_bytes, void **out_base, int *out_dmabuf_fd) {
    (void)total_bytes; (void)out_base; (void)out_dmabuf_fd;
    return -1;
}
int tf_hmx_arena_bind_scratch(void *a_ptr, size_t a_bytes, void *c_ptr, size_t c_bytes) {
    (void)a_ptr; (void)a_bytes; (void)c_ptr; (void)c_bytes;
    return -1;
}
void tf_hmx_arena_unbind_scratch(void) {}
void tf_hmx_arena_clear_weights(void) {}
void tf_hmx_arena_sync_cpu(int start) { (void)start; }
void tf_hmx_arena_destroy(void) {}
void tf_hmx_free_weight(void *p) { (void)p; }
int tf_hmx_gemm_q4_bf16(const uint16_t *a, uint32_t as, const void *b, uint16_t *c, uint32_t cs, uint32_t co, uint32_t m, uint32_t k, uint32_t n) {
    (void)a; (void)as; (void)b; (void)c; (void)cs; (void)co; (void)m; (void)k; (void)n;
    return -1;
}

#else

#if defined(__ANDROID__)
#include <dlfcn.h>
#endif
#if defined(__linux__)
#include <sys/ioctl.h>
#include <linux/dma-buf.h>
#endif
#include <pthread.h>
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
typedef int (*fn_rpcmem_to_fd)(void *po);

#if !defined(TF_HMX_HOST_TEST)
static void *g_dl = NULL;
static fn_remote_session_control p_session_control = NULL;
static fn_remote_handle_open p_handle_open = NULL;
static fn_remote_handle_invoke p_handle_invoke = NULL;
static fn_remote_handle_close p_handle_close = NULL;
static fn_rpcmem_init p_rpcmem_init = NULL;
static fn_rpcmem_alloc p_rpcmem_alloc = NULL;
static fn_rpcmem_free p_rpcmem_free = NULL;
static fn_rpcmem_to_fd p_rpcmem_to_fd = NULL;

static remote_handle g_h = (remote_handle)-1;
#endif
static int g_ready = 0;

/* Persistent ION scratch buffers for A_fp16 (up to 512*4096*2 = 4 MB) and C_fp16 (up to 512*8192*2 = 8 MB) */
static uint16_t *g_a_buf = NULL;
static size_t g_a_cap = 0;
static uint16_t *g_c_buf = NULL;
static size_t g_c_cap = 0;
static int g_scratch_external = 0;
static uint32_t g_want_max_m = 512u;
static uint32_t g_max_m = 512u;

/* Optional single shared ION/DMA-BUF arena (Design B: shared with Vulkan b_w3). */
static uint8_t *g_arena_base = NULL;
static size_t g_arena_bytes = 0;
#if !defined(TF_HMX_HOST_TEST)
static int g_arena_fd = -1;
#endif

static int hmx_ptr_in_arena(const void *ptr) {
    if (!ptr || !g_arena_base || g_arena_bytes == 0) return 0;
    uintptr_t p = (uintptr_t)ptr;
    uintptr_t lo = (uintptr_t)g_arena_base;
    return (p >= lo && (p - lo) < g_arena_bytes) ? 1 : 0;
}

static int hmx_range_in_arena(const void *ptr, size_t len) {
    if (!ptr || len == 0 || !g_arena_base || g_arena_bytes == 0) return 0;
    uintptr_t p = (uintptr_t)ptr;
    uintptr_t lo = (uintptr_t)g_arena_base;
    if (p < lo) return 0;
    size_t off = (size_t)(p - lo);
    return (off <= g_arena_bytes && len <= g_arena_bytes - off) ? 1 : 0;
}

/*
 * Diagnostic controls (zero runtime cost when unset):
 *   TF_VK_HMX_AUDIT=1      : audit stripe 0 of every layer in chunk 0 + any call with overflow/sat/NaN or rel_l2 > 0.01
 *   TF_VK_HMX_AUDIT=2      : audit every call up to TF_VK_HMX_AUDIT_MAX (default 600)
 *   TF_VK_HMX_CPU_REF=1    : replace HMX with exact GPU-equivalent FP32 Q4 matmul (original BF16 scales/biases)
 *   TF_VK_HMX_CPU_REF=2    : replace HMX with IEEE FP16-I/O + FP16-dequant + FP32-acc matmul
 *   TF_VK_HMX_CPU_REF=3    : replace HMX with IEEE FP16-I/O + FP16-dequant + FP16-acc matmul (simulates FP16 accumulator)
 *   TF_VK_HMX_CPU_LAYERS=a-b : restrict TF_VK_HMX_CPU_REF to layers [a..b] inclusive (default 0-999)
 */
static int g_audit_mode = 0;
static int g_audit_max = 600;
static int g_cpu_ref_mode = 0;
static int g_cpu_lo = 0;
static int g_cpu_hi = 999;
#if !defined(TF_HMX_HOST_TEST)
static uint32_t g_call_seq = 0;
#endif

#define MAX_HMX_WEIGHTS 256
typedef struct {
    void *ptr;
    uint32_t n_out;
    uint32_t k_in;
    int layer_idx;
    char name[12];
    uint16_t *orig_sc_bf16;
    uint16_t *orig_bi_bf16;
    uint32_t sc_ovf, sc_sub, sc_fl0;
    uint32_t bi_ovf, bi_sub, bi_fl0;
    float max_sc, min_nz_sc, max_bi;
    uint32_t seen_calls;
} hmx_wrec_t;

static hmx_wrec_t g_wrecs[MAX_HMX_WEIGHTS];
static int g_nwrecs = 0;
static int g_pack_layer = 0;
static int g_pack_kv_seen = 0;

static void init_diag_env(void) {
    const char *ea = getenv("TF_VK_HMX_AUDIT");
    g_audit_mode = (ea && ea[0]) ? atoi(ea) : 0;
    const char *em = getenv("TF_VK_HMX_AUDIT_MAX");
    g_audit_max = (em && em[0]) ? atoi(em) : 600;
    const char *ec = getenv("TF_VK_HMX_CPU_REF");
    g_cpu_ref_mode = (ec && ec[0]) ? atoi(ec) : 0;
    const char *el = getenv("TF_VK_HMX_CPU_LAYERS");
    g_cpu_lo = 0;
    g_cpu_hi = 999;
    if (el && el[0]) {
        int a = 0, b = 999;
        if (sscanf(el, "%d-%d", &a, &b) == 2) {
            g_cpu_lo = a;
            g_cpu_hi = b;
        } else if (sscanf(el, "%d", &a) == 1) {
            g_cpu_lo = a;
            g_cpu_hi = a;
        }
    }
    if (g_audit_mode || g_cpu_ref_mode) {
        fprintf(stderr, "VK_HMX_DIAG audit=%d audit_max=%d cpu_ref=%d cpu_layers=%d-%d\n",
                g_audit_mode, g_audit_max, g_cpu_ref_mode, g_cpu_lo, g_cpu_hi);
    }
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

#if defined(__aarch64__)
static inline float fp16_to_f32(uint16_t hbits) {
    __fp16 h;
    memcpy(&h, &hbits, 2);
    return (float)h;
}

static inline uint16_t f32_to_fp16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t r;
    memcpy(&r, &h, 2);
    return r;
}
#else
static inline float fp16_to_f32(uint16_t hbits) {
    uint32_t sign = (uint32_t)(hbits & 0x8000u) << 16;
    uint32_t exp  = (hbits >> 10) & 0x1Fu;
    uint32_t mant = hbits & 0x03FFu;
    uint32_t u;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            exp = 127u - 14u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            u = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_fp16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    uint32_t mag  = u & 0x7FFFFFFFu;
    if (mag >= 0x7F800000u) return (uint16_t)(sign | 0x7C00u | ((mag > 0x7F800000u) ? 0x0200u : 0u));
    if (mag > 0x477FEFFFu) return (uint16_t)(sign | 0x7C00u);
    if (mag < 0x38800000u) {
        if (mag < 0x33000000u) return sign;
        uint32_t exp = mag >> 23;
        uint32_t shift = 126u - exp;
        uint32_t m = (mag & 0x007FFFFFu) | 0x00800000u;
        uint32_t half = 1u << (shift - 1u);
        uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t res = m >> shift;
        if (rem > half || (rem == half && (res & 1u))) res++;
        return (uint16_t)(sign | res);
    }
    uint32_t exp = (mag >> 23) - (127u - 15u);
    uint32_t mant = mag & 0x007FFFFFu;
    uint32_t round_add = 0x0FFFu + ((mant >> 13) & 1u);
    uint32_t r = ((mant + round_add) >= 0x00800000u)
                     ? ((exp + 1u) << 10)
                     : ((exp << 10) | ((mant + round_add) >> 13));
    return (uint16_t)(sign | r);
}
#endif

static inline uint16_t bf16_to_fp16(uint16_t b) {
    return f32_to_fp16(bf16_to_f32(b));
}

static inline uint16_t fp16_to_bf16(uint16_t hbits) {
    return f32_to_bf16(fp16_to_f32(hbits));
}

static hmx_wrec_t *find_wrec(const void *ptr) {
    for (int i = 0; i < g_nwrecs; i++) {
        if (g_wrecs[i].ptr == ptr) return &g_wrecs[i];
    }
    return NULL;
}

/* Reconstruct row row_n (length K) of a packed HMX Q4 matrix in either GPU-FP32 (orig BF16 sc/bi)
 * or IEEE-FP16-dequant (packed FP16 sc/bi, rounded to FP16 per element). */
static void unpack_hmx_weight_row(
    const uint8_t *b_q4,
    const hmx_wrec_t *rec,
    uint32_t row_n,
    uint32_t K,
    float *w_gpu,
    float *w_fp16
) {
    uint32_t n_ktiles = K / 512u;
    uint32_t gpr = K / 64u;
    uint32_t ni = row_n >> 6;
    uint32_t h  = (row_n >> 5) & 1u;
    uint32_t c  = row_n & 31u;
    for (uint32_t kti = 0; kti < n_ktiles; kti++) {
        const uint8_t *tile = b_q4 + ((size_t)ni * n_ktiles + kti) * 20480u + (size_t)h * 10240u;
        for (uint32_t g = 0; g < 8u; g++) {
            const uint8_t *grp = tile + (size_t)g * 1280u;
            uint16_t sc_h, bi_h;
            memcpy(&sc_h, grp + (size_t)(2u * c) * 2u, 2);
            memcpy(&bi_h, grp + 128u + (size_t)(2u * c) * 2u, 2);
            float sc_f16 = fp16_to_f32(sc_h);
            float bi_f16 = fp16_to_f32(bi_h);
            uint32_t g_idx = kti * 8u + g;
            float sc_g = (rec && rec->orig_sc_bf16) ? bf16_to_f32(rec->orig_sc_bf16[(size_t)row_n * gpr + g_idx]) : sc_f16;
            float bi_g = (rec && rec->orig_bi_bf16) ? bf16_to_f32(rec->orig_bi_bf16[(size_t)row_n * gpr + g_idx]) : bi_f16;
            uint32_t kbase = kti * 512u + g * 64u;
            for (uint32_t q = 0; q < 8u; q++) {
                const uint8_t *vec = grp + 256u + (size_t)q * 128u;
                uint8_t b0e = vec[2u * c + 0u];
                uint8_t b0o = vec[2u * c + 1u];
                uint8_t b1e = vec[64u + 2u * c + 0u];
                uint8_t b1o = vec[64u + 2u * c + 1u];
                uint8_t qs[8] = {
                    (uint8_t)(b0e & 0x0Fu), (uint8_t)(b0o & 0x0Fu),
                    (uint8_t)(b1e & 0x0Fu), (uint8_t)(b1o & 0x0Fu),
                    (uint8_t)(b0e >> 4),    (uint8_t)(b0o >> 4),
                    (uint8_t)(b1e >> 4),    (uint8_t)(b1o >> 4),
                };
                uint32_t ko = kbase + q * 8u;
                for (uint32_t i = 0; i < 8u; i++) {
                    float qf = (float)qs[i];
                    if (w_gpu)  w_gpu[ko + i]  = qf * sc_g + bi_g;
                    if (w_fp16) w_fp16[ko + i] = fp16_to_f32(f32_to_fp16(qf * sc_f16 + bi_f16));
                }
            }
        }
    }
}

typedef struct {
    const uint16_t *A_bf16;
    uint32_t a_stride;
    const uint8_t *B_q4;
    const hmx_wrec_t *rec;
    uint16_t *C_bf16;
    uint32_t c_stride;
    uint32_t c_col_off;
    uint32_t M, K, N;
    uint32_t n_start, n_end;
    int mode;
} cpu_ref_job_t;

static void *cpu_ref_worker(void *arg) {
    cpu_ref_job_t *j = (cpu_ref_job_t *)arg;
    float *w_row = (float *)malloc((size_t)j->K * sizeof(float));
    float *a_f32 = (float *)malloc((size_t)j->M * (size_t)j->K * sizeof(float));
    if (!w_row || !a_f32) { free(w_row); free(a_f32); return NULL; }
    for (uint32_t r = 0; r < j->M; r++) {
        const uint16_t *src = j->A_bf16 + (size_t)r * j->a_stride;
        float *dst = a_f32 + (size_t)r * j->K;
        if (j->mode == 1) {
            for (uint32_t k = 0; k < j->K; k++) dst[k] = bf16_to_f32(src[k]);
        } else {
            for (uint32_t k = 0; k < j->K; k++) dst[k] = fp16_to_f32(bf16_to_fp16(src[k]));
        }
    }
    for (uint32_t n = j->n_start; n < j->n_end; n++) {
        unpack_hmx_weight_row(j->B_q4, j->rec, n, j->K,
                              j->mode == 1 ? w_row : NULL,
                              j->mode != 1 ? w_row : NULL);
        for (uint32_t r = 0; r < j->M; r++) {
            const float *ar = a_f32 + (size_t)r * j->K;
            float acc = 0.0f;
            if (j->mode == 3) {
                uint16_t hacc = 0u;
                for (uint32_t k = 0; k < j->K; k++) {
                    hacc = f32_to_fp16(fp16_to_f32(hacc) + ar[k] * w_row[k]);
                }
                acc = fp16_to_f32(hacc);
            } else {
#if defined(__aarch64__)
                float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
                for (uint32_t k = 0; k < j->K; k += 8u) {
                    v0 = vfmaq_f32(v0, vld1q_f32(ar + k), vld1q_f32(w_row + k));
                    v1 = vfmaq_f32(v1, vld1q_f32(ar + k + 4u), vld1q_f32(w_row + k + 4u));
                }
                acc = vaddvq_f32(vaddq_f32(v0, v1));
#else
                for (uint32_t k = 0; k < j->K; k++) acc += ar[k] * w_row[k];
#endif
                if (j->mode == 2) acc = fp16_to_f32(f32_to_fp16(acc));
            }
            j->C_bf16[(size_t)r * j->c_stride + j->c_col_off + n] = f32_to_bf16(acc);
        }
    }
    free(w_row);
    free(a_f32);
    return NULL;
}

static void run_cpu_ref_gemm(
    const uint16_t *A_bf16, uint32_t a_stride,
    const uint8_t *B_q4, const hmx_wrec_t *rec,
    uint16_t *C_bf16, uint32_t c_stride, uint32_t c_col_off,
    uint32_t M, uint32_t K, uint32_t N, int mode
) {
    const int nthr = 6;
    pthread_t th[6];
    cpu_ref_job_t jobs[6];
    uint32_t chunk = (N + (uint32_t)nthr - 1u) / (uint32_t)nthr;
    int launched = 0;
    for (int t = 0; t < nthr; t++) {
        uint32_t ns = (uint32_t)t * chunk;
        uint32_t ne = ns + chunk;
        if (ns >= N) break;
        if (ne > N) ne = N;
        jobs[t] = (cpu_ref_job_t){ A_bf16, a_stride, B_q4, rec, C_bf16, c_stride, c_col_off, M, K, N, ns, ne, mode };
        pthread_create(&th[t], NULL, cpu_ref_worker, &jobs[t]);
        launched++;
    }
    for (int t = 0; t < launched; t++) pthread_join(th[t], NULL);
}

static void audit_hmx_call(
    uint32_t seq,
    const hmx_wrec_t *rec,
    const uint16_t *A_bf16, uint32_t a_stride,
    const uint8_t *B_q4,
    const uint16_t *C_fp16,
    uint32_t M, uint32_t K, uint32_t N
) {
    /* Fast scan of all A and C elements for overflow / saturation / underflow / NaN */
    float max_a = 0.0f;
    uint32_t n_ovf_a = 0, n_big_a = 0, n_sub_a = 0, n_fl0_a = 0;
    for (uint32_t r = 0; r < M; r++) {
        const uint16_t *ar = A_bf16 + (size_t)r * a_stride;
        for (uint32_t k = 0; k < K; k++) {
            float v = fabsf(bf16_to_f32(ar[k]));
            if (v > max_a) max_a = v;
            if (v > 65504.0f) n_ovf_a++;
            else if (v > 1000.0f) n_big_a++;
            if (v > 0.0f && v < 6.1035156e-5f) {
                n_sub_a++;
                if (bf16_to_fp16(ar[k]) == 0 || bf16_to_fp16(ar[k]) == 0x8000u) n_fl0_a++;
            }
        }
    }
    float max_c = 0.0f;
    uint32_t n_sat_c = 0, n_inf_c = 0, n_nan_c = 0;
    for (size_t i = 0; i < (size_t)M * N; i++) {
        uint16_t h = C_fp16[i];
        uint16_t mag = h & 0x7FFFu;
        if (mag > 0x7C00u) n_nan_c++;
        else if (mag == 0x7C00u) n_inf_c++;
        else {
            float v = fabsf(fp16_to_f32(h));
            if (v > max_c) max_c = v;
            if (mag == 0x7BFFu) n_sat_c++;
        }
    }

    int is_first_stripe = (rec && rec->seen_calls == 1u);
    int has_alert = (n_ovf_a > 0 || n_sat_c > 0 || n_inf_c > 0 || n_nan_c > 0);
    int do_ref = 0;
    if (g_audit_mode >= 2 && (int)seq < g_audit_max) do_ref = 1;
    else if (g_audit_mode == 1 && (is_first_stripe || has_alert) && (int)seq < g_audit_max * 8) do_ref = 1;
    if (!do_ref && !has_alert) return;

    /* Sample up to 4 rows: 0, 1, M/2, M-1 */
    uint32_t rows[4];
    int n_rows = 0;
    uint32_t cand[4] = { 0, 1, M / 2u, M - 1u };
    for (int i = 0; i < 4; i++) {
        if (cand[i] >= M) continue;
        int dup = 0;
        for (int j = 0; j < n_rows; j++) if (rows[j] == cand[i]) dup = 1;
        if (!dup) rows[n_rows++] = cand[i];
    }

    float *w_gpu  = (float *)malloc((size_t)K * sizeof(float));
    float *w_fp16 = (float *)malloc((size_t)K * sizeof(float));
    float *a_g    = (float *)malloc((size_t)n_rows * K * sizeof(float));
    float *a_h    = (float *)malloc((size_t)n_rows * K * sizeof(float));
    if (!w_gpu || !w_fp16 || !a_g || !a_h) {
        free(w_gpu); free(w_fp16); free(a_g); free(a_h);
        return;
    }
    for (int ri = 0; ri < n_rows; ri++) {
        const uint16_t *src = A_bf16 + (size_t)rows[ri] * a_stride;
        for (uint32_t k = 0; k < K; k++) {
            a_g[(size_t)ri * K + k] = bf16_to_f32(src[k]);
            a_h[(size_t)ri * K + k] = fp16_to_f32(bf16_to_fp16(src[k]));
        }
    }

    double sq_hmx_gpu = 0.0, sq_sim_gpu = 0.0, sq_hmx_sim = 0.0, sq_ref = 0.0;
    float max_hmx_gpu = 0.0f, max_hmx_sim = 0.0f, max_sim_gpu = 0.0f;
    uint32_t wr = 0, wn = 0;
    float w_hmx = 0.0f, w_sim = 0.0f, w_gpu_v = 0.0f;

    for (uint32_t n = 0; n < N; n++) {
        unpack_hmx_weight_row(B_q4, rec, n, K, w_gpu, w_fp16);
        for (int ri = 0; ri < n_rows; ri++) {
            const float *ag = a_g + (size_t)ri * K;
            const float *ah = a_h + (size_t)ri * K;
            float acc_g = 0.0f, acc_h = 0.0f;
#if defined(__aarch64__)
            float32x4_t vg0 = vdupq_n_f32(0.0f), vg1 = vdupq_n_f32(0.0f);
            float32x4_t vh0 = vdupq_n_f32(0.0f), vh1 = vdupq_n_f32(0.0f);
            for (uint32_t k = 0; k < K; k += 8u) {
                vg0 = vfmaq_f32(vg0, vld1q_f32(ag + k),      vld1q_f32(w_gpu + k));
                vg1 = vfmaq_f32(vg1, vld1q_f32(ag + k + 4u), vld1q_f32(w_gpu + k + 4u));
                vh0 = vfmaq_f32(vh0, vld1q_f32(ah + k),      vld1q_f32(w_fp16 + k));
                vh1 = vfmaq_f32(vh1, vld1q_f32(ah + k + 4u), vld1q_f32(w_fp16 + k + 4u));
            }
            acc_g = vaddvq_f32(vaddq_f32(vg0, vg1));
            acc_h = vaddvq_f32(vaddq_f32(vh0, vh1));
#else
            for (uint32_t k = 0; k < K; k++) {
                acc_g += ag[k] * w_gpu[k];
                acc_h += ah[k] * w_fp16[k];
            }
#endif
            float val_gpu = bf16_to_f32(f32_to_bf16(acc_g));
            float val_sim = bf16_to_f32(fp16_to_bf16(f32_to_fp16(acc_h)));
            float val_hmx = bf16_to_f32(fp16_to_bf16(C_fp16[(size_t)rows[ri] * N + n]));

            double dg = (double)val_hmx - (double)val_gpu;
            double ds = (double)val_sim - (double)val_gpu;
            double dh = (double)val_hmx - (double)val_sim;
            sq_hmx_gpu += dg * dg;
            sq_sim_gpu += ds * ds;
            sq_hmx_sim += dh * dh;
            sq_ref     += (double)val_gpu * (double)val_gpu;

            float adg = fabsf((float)dg);
            float ads = fabsf((float)ds);
            float adh = fabsf((float)dh);
            if (ads > max_sim_gpu) max_sim_gpu = ads;
            if (adh > max_hmx_sim) max_hmx_sim = adh;
            if (adg > max_hmx_gpu) {
                max_hmx_gpu = adg;
                wr = rows[ri];
                wn = n;
                w_hmx = val_hmx;
                w_sim = val_sim;
                w_gpu_v = val_gpu;
            }
        }
    }

    double denom = sqrt(sq_ref) + 1e-12;
    double rl_hg = sqrt(sq_hmx_gpu) / denom;
    double rl_sg = sqrt(sq_sim_gpu) / denom;
    double rl_hs = sqrt(sq_hmx_sim) / denom;
    fprintf(stderr,
            "HMX_AUDIT #%04u L%02d.%-4s M=%3u K=%4u N=%4u | A max=%.3g ovf=%u big=%u sub=%u fl0=%u | C max=%.3g sat=%u inf=%u nan=%u | "
            "relL2(hmx/gpu=%.4f sim/gpu=%.4f hmx/sim=%.4f) maxAbs(hg=%.4g sg=%.4g hs=%.4g) worst[%u,%u]=(hmx=%.5g sim=%.5g gpu=%.5g)\n",
            seq, rec ? rec->layer_idx : -1, rec ? rec->name : "?", M, K, N,
            max_a, n_ovf_a, n_big_a, n_sub_a, n_fl0_a,
            max_c, n_sat_c, n_inf_c, n_nan_c,
            rl_hg, rl_sg, rl_hs,
            max_hmx_gpu, max_sim_gpu, max_hmx_sim,
            wr, wn, w_hmx, w_sim, w_gpu_v);

    free(w_gpu);
    free(w_fp16);
    free(a_g);
    free(a_h);
}

#if !defined(TF_HMX_HOST_TEST)
static void *hmx_rpcmem_alloc(size_t bytes) {
    if (!p_rpcmem_alloc || bytes == 0 || bytes > 0x7FFFFFFFu) return NULL;
    void *p = p_rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS | RPCMEM_TRY_MAP_STATIC, (int)bytes);
    if (!p) p = p_rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)bytes);
    return p;
}
#endif

static int hmx_ensure_scratch(void) {
    if (g_a_buf && g_c_buf) return 0;
#if defined(TF_HMX_HOST_TEST)
    g_max_m = g_want_max_m;
    g_a_cap = (size_t)g_max_m * 4096u;
    g_c_cap = (size_t)g_max_m * 8192u;
    g_a_buf = (uint16_t *)malloc(g_a_cap * 2u);
    g_c_buf = (uint16_t *)malloc(g_c_cap * 2u);
    if (!g_a_buf || !g_c_buf) {
        free(g_a_buf); g_a_buf = NULL;
        free(g_c_buf); g_c_buf = NULL;
        g_a_cap = g_c_cap = 0;
        return -5;
    }
    g_scratch_external = 0;
    return 0;
#else
    g_max_m = g_want_max_m;
    g_a_cap = (size_t)g_max_m * 4096u;
    g_c_cap = (size_t)g_max_m * 8192u;
    g_a_buf = (uint16_t *)hmx_rpcmem_alloc(g_a_cap * 2u);
    g_c_buf = (uint16_t *)hmx_rpcmem_alloc(g_c_cap * 2u);
    if ((!g_a_buf || !g_c_buf) && g_max_m > 128u) {
        if (g_a_buf && p_rpcmem_free) { p_rpcmem_free(g_a_buf); g_a_buf = NULL; }
        if (g_c_buf && p_rpcmem_free) { p_rpcmem_free(g_c_buf); g_c_buf = NULL; }
        g_max_m = 128u;
        g_a_cap = 128u * 4096u;
        g_c_cap = 128u * 8192u;
        g_a_buf = (uint16_t *)hmx_rpcmem_alloc(g_a_cap * 2u);
        g_c_buf = (uint16_t *)hmx_rpcmem_alloc(g_c_cap * 2u);
    }
    if (!g_a_buf || !g_c_buf) {
        if (g_a_buf && p_rpcmem_free) { p_rpcmem_free(g_a_buf); g_a_buf = NULL; }
        if (g_c_buf && p_rpcmem_free) { p_rpcmem_free(g_c_buf); g_c_buf = NULL; }
        g_a_cap = g_c_cap = 0;
        fprintf(stderr, "VK_HMX: rpcmem_alloc scratch failed\n");
        return -5;
    }
    g_scratch_external = 0;
    return 0;
#endif
}

void tf_hmx_free_scratch(void) {
    if (!g_scratch_external) {
#if defined(TF_HMX_HOST_TEST)
        free(g_a_buf);
        free(g_c_buf);
#else
        if (g_a_buf && p_rpcmem_free) p_rpcmem_free(g_a_buf);
        if (g_c_buf && p_rpcmem_free) p_rpcmem_free(g_c_buf);
#endif
    }
    g_a_buf = NULL;
    g_c_buf = NULL;
    g_a_cap = 0;
    g_c_cap = 0;
    g_scratch_external = 0;
}

int tf_hmx_arena_init(size_t total_bytes, void **out_base, int *out_dmabuf_fd) {
    if (out_base) *out_base = NULL;
    if (out_dmabuf_fd) *out_dmabuf_fd = -1;
    if (!g_ready || total_bytes == 0 || (total_bytes & 4095u) != 0 || total_bytes > 0x7FFFF000u) return -1;
    if (g_arena_base) tf_hmx_arena_destroy();
#if defined(TF_HMX_HOST_TEST)
    void *base = NULL;
    if (posix_memalign(&base, 4096u, total_bytes) != 0 || !base) return -2;
    g_arena_base = (uint8_t *)base;
    g_arena_bytes = total_bytes;
    if (out_base) *out_base = base;
    if (out_dmabuf_fd) *out_dmabuf_fd = -1;
    return 0;
#else
    if (!p_rpcmem_alloc || !p_rpcmem_free || !p_rpcmem_to_fd) {
        fprintf(stderr, "VK_HMX_ARENA: libcdsprpc lacks rpcmem_to_fd\n");
        return -1;
    }
    void *base = hmx_rpcmem_alloc(total_bytes);
    if (!base) {
        fprintf(stderr, "VK_HMX_ARENA: rpcmem_alloc(%.2f MiB) failed\n", (double)total_bytes / 1048576.0);
        return -2;
    }
    int fd = p_rpcmem_to_fd(base);
    if (fd < 0) {
        fprintf(stderr, "VK_HMX_ARENA: rpcmem_to_fd failed (%d)\n", fd);
        p_rpcmem_free(base);
        return -3;
    }
    g_arena_base = (uint8_t *)base;
    g_arena_bytes = total_bytes;
    g_arena_fd = fd;
    if (out_base) *out_base = base;
    if (out_dmabuf_fd) *out_dmabuf_fd = fd;
    return 0;
#endif
}

int tf_hmx_arena_bind_scratch(void *a_ptr, size_t a_bytes, void *c_ptr, size_t c_bytes) {
    if (!a_ptr || !c_ptr || a_bytes < 128u * 4096u * 2u || c_bytes < 128u * 8192u * 2u) return -1;
    if (!hmx_range_in_arena(a_ptr, a_bytes) || !hmx_range_in_arena(c_ptr, c_bytes)) return -2;
    uintptr_t a_lo = (uintptr_t)a_ptr;
    uintptr_t c_lo = (uintptr_t)c_ptr;
    if ((a_lo <= c_lo && (size_t)(c_lo - a_lo) < a_bytes) ||
        (c_lo <= a_lo && (size_t)(a_lo - c_lo) < c_bytes)) {
        return -2;
    }
    tf_hmx_free_scratch();
    g_a_buf = (uint16_t *)a_ptr;
    g_c_buf = (uint16_t *)c_ptr;
    g_a_cap = a_bytes / 2u;
    g_c_cap = c_bytes / 2u;
    uint32_t max_m_a = (uint32_t)(g_a_cap / 4096u);
    uint32_t max_m_c = (uint32_t)(g_c_cap / 8192u);
    uint32_t cap_m = max_m_a < max_m_c ? max_m_a : max_m_c;
    if (cap_m < 32u) {
        g_a_buf = NULL; g_c_buf = NULL; g_a_cap = g_c_cap = 0;
        return -3;
    }
    g_max_m = cap_m < g_want_max_m ? cap_m : g_want_max_m;
    g_scratch_external = 1;
    return 0;
}

void tf_hmx_arena_unbind_scratch(void) {
    if (g_scratch_external) {
        g_a_buf = NULL;
        g_c_buf = NULL;
        g_a_cap = 0;
        g_c_cap = 0;
        g_scratch_external = 0;
    }
}

void tf_hmx_arena_clear_weights(void) {
    int i = 0;
    while (i < g_nwrecs) {
        if (hmx_ptr_in_arena(g_wrecs[i].ptr)) {
            free(g_wrecs[i].orig_sc_bf16);
            free(g_wrecs[i].orig_bi_bf16);
            g_wrecs[i] = g_wrecs[g_nwrecs - 1];
            memset(&g_wrecs[g_nwrecs - 1], 0, sizeof(hmx_wrec_t));
            g_nwrecs--;
        } else {
            i++;
        }
    }
    if (g_nwrecs == 0) {
        g_pack_layer = 0;
        g_pack_kv_seen = 0;
    }
}

void tf_hmx_arena_sync_cpu(int start) {
#if defined(__linux__) && !defined(TF_HMX_HOST_TEST) && defined(DMA_BUF_IOCTL_SYNC)
    if (g_arena_fd >= 0) {
        struct dma_buf_sync sync;
        sync.flags = (uint64_t)(DMA_BUF_SYNC_RW | (start ? DMA_BUF_SYNC_START : DMA_BUF_SYNC_END));
        (void)ioctl(g_arena_fd, DMA_BUF_IOCTL_SYNC, &sync);
    }
#else
    (void)start;
#endif
}

void tf_hmx_arena_destroy(void) {
    tf_hmx_arena_unbind_scratch();
    tf_hmx_arena_clear_weights();
    if (g_arena_base) {
#if defined(TF_HMX_HOST_TEST)
        free(g_arena_base);
#else
        if (p_rpcmem_free) p_rpcmem_free(g_arena_base);
#endif
        g_arena_base = NULL;
    }
    g_arena_bytes = 0;
#if !defined(TF_HMX_HOST_TEST)
    g_arena_fd = -1;
#endif
}

int tf_hmx_init(void) {
#if defined(TF_HMX_HOST_TEST)
    if (g_ready) return 0;
    init_diag_env();
    g_want_max_m = 512u;
    if (hmx_ensure_scratch() != 0) return -5;
    g_ready = 1;
    return 0;
#else
    if (g_ready) return 0;

    init_diag_env();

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
    p_rpcmem_alloc    = (fn_rpcmem_alloc)dlsym(g_dl, "rpcmem_alloc");
    p_rpcmem_free     = (fn_rpcmem_free)dlsym(g_dl, "rpcmem_free");
    p_rpcmem_to_fd    = (fn_rpcmem_to_fd)dlsym(g_dl, "rpcmem_to_fd");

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

    uint32_t want_max_m = 512u;
    const char *em = getenv("TF_VK_HMX_MAX_M");
    if (em && em[0]) {
        int v = atoi(em);
        if (v >= 32 && v <= 1024) want_max_m = (uint32_t)v;
    }
    g_want_max_m = want_max_m;
    if (hmx_ensure_scratch() != 0) {
        tf_hmx_shutdown();
        return -5;
    }

    g_ready = 1;
    fprintf(stderr, "VK_HMX_READY lock_api=%u max_m=%u rpcmem_to_fd=%d (Hexagon v81 CDSP Q4->FP16 HMX active)\n",
            lock_api, g_max_m, p_rpcmem_to_fd ? 1 : 0);
    return 0;
#endif
}

int tf_hmx_ready(void) { return g_ready; }

void tf_hmx_shutdown(void) {
#if !defined(TF_HMX_HOST_TEST)
    if (g_h != (remote_handle)-1 && p_handle_invoke && p_handle_close) {
        (void)p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 2, 0, 0, 0, 0), NULL);
        p_handle_close(g_h);
        g_h = (remote_handle)-1;
    }
#endif
    tf_hmx_arena_destroy();
    tf_hmx_free_scratch();
    for (int i = 0; i < g_nwrecs; i++) {
        free(g_wrecs[i].orig_sc_bf16);
        free(g_wrecs[i].orig_bi_bf16);
    }
    g_nwrecs = 0;
    g_pack_layer = 0;
    g_pack_kv_seen = 0;
#if !defined(TF_HMX_HOST_TEST)
    g_call_seq = 0;
#endif
    g_ready = 0;
}

static void hmx_pack_q4_range(
    uint8_t *dst_base,
    const uint8_t *w_q4,
    const uint16_t *sc_bf16,
    const uint16_t *bi_bf16,
    uint32_t ni_start,
    uint32_t ni_end,
    uint32_t k_in
) {
    uint32_t n_ktiles = k_in / 512u;
    uint32_t gpr = k_in / 64u;
    uint32_t k_half = k_in / 2u;
    uint8_t *out = dst_base + (size_t)ni_start * (size_t)n_ktiles * 20480u;

    for (uint32_t ni = ni_start; ni < ni_end; ni++) {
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
}

typedef struct {
    uint8_t *dst_base;
    const uint8_t *w_q4;
    const uint16_t *sc_bf16;
    const uint16_t *bi_bf16;
    uint32_t ni_start;
    uint32_t ni_end;
    uint32_t k_in;
} hmx_pack_job_t;

static void *hmx_pack_worker(void *arg) {
    hmx_pack_job_t *j = (hmx_pack_job_t *)arg;
    hmx_pack_q4_range(j->dst_base, j->w_q4, j->sc_bf16, j->bi_bf16, j->ni_start, j->ni_end, j->k_in);
    return NULL;
}

#if defined(TF_HMX_HOST_TEST)
static int g_test_pack_fail_after = -1;
static int g_test_pack_calls = 0;

void tf_hmx_test_set_pack_fail_after(int limit) {
    g_test_pack_fail_after = limit;
    g_test_pack_calls = 0;
}

int tf_hmx_test_active_wrecs(void) {
    return g_nwrecs;
}
#endif

static void hmx_pack_into_mt_impl(
    uint8_t *dst_base,
    const uint8_t *w_q4,
    const uint16_t *sc_bf16,
    const uint16_t *bi_bf16,
    uint32_t n_out,
    uint32_t k_in,
    uint32_t n_threads
) {
    uint32_t n_ntiles = n_out / 64u;
    uint32_t gpr = k_in / 64u;
    if (n_threads > 8u) n_threads = 8u;
    if (n_threads <= 1u || n_ntiles < 4u) {
        hmx_pack_q4_range(dst_base, w_q4, sc_bf16, bi_bf16, 0u, n_ntiles, k_in);
    } else {
        uint32_t nt = n_threads;
        if (nt > n_ntiles) nt = n_ntiles;
        pthread_t th[8];
        hmx_pack_job_t jobs[8];
        uint32_t per = (n_ntiles + nt - 1u) / nt;
        uint32_t launched = 0;
        for (uint32_t t = 0; t < nt; t++) {
            uint32_t s = t * per;
            uint32_t e = s + per;
            if (s >= n_ntiles) break;
            if (e > n_ntiles) e = n_ntiles;
            jobs[t] = (hmx_pack_job_t){ dst_base, w_q4, sc_bf16, bi_bf16, s, e, k_in };
            if (t + 1u == nt || s + per >= n_ntiles) {
                hmx_pack_q4_range(dst_base, w_q4, sc_bf16, bi_bf16, s, e, k_in);
            } else if (pthread_create(&th[launched], NULL, hmx_pack_worker, &jobs[t]) == 0) {
                launched++;
            } else {
                hmx_pack_q4_range(dst_base, w_q4, sc_bf16, bi_bf16, s, e, k_in);
            }
        }
        for (uint32_t t = 0; t < launched; t++) pthread_join(th[t], NULL);
    }

    if ((g_audit_mode || g_cpu_ref_mode) && !find_wrec(dst_base) && g_nwrecs < MAX_HMX_WEIGHTS) {
        hmx_wrec_t *rec = &g_wrecs[g_nwrecs];
        memset(rec, 0, sizeof(*rec));
        rec->ptr = dst_base;
        rec->n_out = n_out;
        rec->k_in = k_in;
        rec->layer_idx = g_pack_layer;
        if (n_out == 8192u && k_in == 2048u) {
            strcpy(rec->name, "qkv");
            g_pack_kv_seen = 0;
        } else if (n_out == 4096u && k_in == 2048u) {
            strcpy(rec->name, "z");
        } else if (n_out == 512u && k_in == 2048u) {
            if (g_pack_kv_seen == 0) {
                if (g_nwrecs > 0 && strcmp(g_wrecs[g_nwrecs - 1].name, "qkv") == 0)
                    strcpy(g_wrecs[g_nwrecs - 1].name, "q");
                strcpy(rec->name, "k");
            } else {
                strcpy(rec->name, "v");
            }
            g_pack_kv_seen++;
        } else if (n_out == 2048u && k_in == 4096u) {
            strcpy(rec->name, "wout");
            g_pack_layer++;
            g_pack_kv_seen = 0;
        } else {
            snprintf(rec->name, sizeof(rec->name), "w%u", g_nwrecs);
        }

        size_t ng = (size_t)n_out * gpr;
        rec->orig_sc_bf16 = (uint16_t *)malloc(ng * 2u);
        rec->orig_bi_bf16 = (uint16_t *)malloc(ng * 2u);
        if (rec->orig_sc_bf16) memcpy(rec->orig_sc_bf16, sc_bf16, ng * 2u);
        if (rec->orig_bi_bf16) memcpy(rec->orig_bi_bf16, bi_bf16, ng * 2u);
        rec->min_nz_sc = 1e30f;
        for (size_t i = 0; i < ng; i++) {
            float s = fabsf(bf16_to_f32(sc_bf16[i]));
            float b = fabsf(bf16_to_f32(bi_bf16[i]));
            if (s > rec->max_sc) rec->max_sc = s;
            if (s > 0.0f && s < rec->min_nz_sc) rec->min_nz_sc = s;
            if (s > 65504.0f) rec->sc_ovf++;
            if (s > 0.0f && s < 6.1035156e-5f) {
                rec->sc_sub++;
                uint16_t h = bf16_to_fp16(sc_bf16[i]);
                if ((h & 0x7FFFu) == 0) rec->sc_fl0++;
            }
            if (b > rec->max_bi) rec->max_bi = b;
            if (b > 65504.0f) rec->bi_ovf++;
            if (b > 0.0f && b < 6.1035156e-5f) {
                rec->bi_sub++;
                uint16_t h = bf16_to_fp16(bi_bf16[i]);
                if ((h & 0x7FFFu) == 0) rec->bi_fl0++;
            }
        }
        if (g_audit_mode && (rec->sc_ovf || rec->sc_fl0 || rec->bi_ovf || rec->bi_fl0 || rec->sc_sub > ng / 20u || rec->layer_idx == 0)) {
            fprintf(stderr, "HMX_PACK L%02d.%-4s (%ux%u) sc[min=%.3g max=%.3g sub=%u fl0=%u ovf=%u] bi[max=%.3g sub=%u fl0=%u ovf=%u]\n",
                    rec->layer_idx, rec->name, n_out, k_in,
                    rec->min_nz_sc < 1e20f ? rec->min_nz_sc : 0.0f, rec->max_sc, rec->sc_sub, rec->sc_fl0, rec->sc_ovf,
                    rec->max_bi, rec->bi_sub, rec->bi_fl0, rec->bi_ovf);
        }
        g_nwrecs++;
    }
}

void *tf_hmx_pack_q4_from_vk_mt(
    const uint8_t *w_q4,
    const uint16_t *sc_bf16,
    const uint16_t *bi_bf16,
    uint32_t n_out,
    uint32_t k_in,
    uint32_t n_threads
) {
#if !defined(TF_HMX_HOST_TEST)
    if (!g_ready || !p_rpcmem_alloc) return NULL;
#else
    if (!g_ready) return NULL;
    if (g_test_pack_fail_after >= 0 && g_test_pack_calls >= g_test_pack_fail_after) return NULL;
    g_test_pack_calls++;
#endif
    size_t total = tf_hmx_q4_bytes(n_out, k_in);
    if (total == 0) return NULL;

#if defined(TF_HMX_HOST_TEST)
    uint8_t *dst_base = (uint8_t *)malloc(total);
#else
    uint8_t *dst_base = (uint8_t *)hmx_rpcmem_alloc(total);
#endif
    if (!dst_base) return NULL;
    hmx_pack_into_mt_impl(dst_base, w_q4, sc_bf16, bi_bf16, n_out, k_in, n_threads);
    return dst_base;
}

void *tf_hmx_pack_q4_from_vk(
    const uint8_t *w_q4,
    const uint16_t *sc_bf16,
    const uint16_t *bi_bf16,
    uint32_t n_out,
    uint32_t k_in
) {
    return tf_hmx_pack_q4_from_vk_mt(w_q4, sc_bf16, bi_bf16, n_out, k_in, 1u);
}

void *tf_hmx_pack_q4_into_buf_mt(
    void *dst_buf,
    size_t dst_cap,
    const uint8_t *w_q4,
    const uint16_t *sc_bf16,
    const uint16_t *bi_bf16,
    uint32_t n_out,
    uint32_t k_in,
    uint32_t n_threads
) {
    if (!g_ready || !dst_buf) return NULL;
    size_t total = tf_hmx_q4_bytes(n_out, k_in);
    if (total == 0 || dst_cap < total) return NULL;
    hmx_pack_into_mt_impl((uint8_t *)dst_buf, w_q4, sc_bf16, bi_bf16, n_out, k_in, n_threads);
    return dst_buf;
}

void tf_hmx_free_weight(void *ptr) {
    if (!ptr) return;
    for (int i = 0; i < g_nwrecs; i++) {
        if (g_wrecs[i].ptr == ptr) {
            free(g_wrecs[i].orig_sc_bf16);
            free(g_wrecs[i].orig_bi_bf16);
            g_wrecs[i] = g_wrecs[g_nwrecs - 1];
            memset(&g_wrecs[g_nwrecs - 1], 0, sizeof(hmx_wrec_t));
            g_nwrecs--;
            if (g_nwrecs == 0) {
                g_pack_layer = 0;
                g_pack_kv_seen = 0;
            }
            break;
        }
    }
    if (hmx_ptr_in_arena(ptr)) return;
#if defined(TF_HMX_HOST_TEST)
    free(ptr);
#else
    if (p_rpcmem_free) p_rpcmem_free(ptr);
#endif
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
    if (M == 0 || (K % 512u) != 0 || (N & 63u) != 0) return -2;
    size_t q4_bytes = tf_hmx_q4_bytes(N, K);
    if (q4_bytes == 0) return -3;

    if (g_cpu_ref_mode) {
        hmx_wrec_t *rec = find_wrec(B_q4_rpcmem);
        int lidx = rec ? rec->layer_idx : 0;
        if (lidx >= g_cpu_lo && lidx <= g_cpu_hi) {
            run_cpu_ref_gemm(A_bf16, a_row_stride_elems, (const uint8_t *)B_q4_rpcmem, rec,
                             C_bf16, c_row_stride_elems, c_col_offset, M, K, N, g_cpu_ref_mode);
            return 0;
        }
    }

    if (hmx_ensure_scratch() != 0) return -5;
    if (M > g_max_m) {
        /* Split into g_max_m-row blocks (512 with mt_m512 skel, 128 with legacy skels). */
        uint32_t step = g_max_m;
        for (uint32_t r0 = 0; r0 < M; r0 += step) {
            uint32_t m = (M - r0 < step) ? (M - r0) : step;
            int rc = tf_hmx_gemm_q4_bf16(A_bf16 + (size_t)r0 * a_row_stride_elems, a_row_stride_elems, B_q4_rpcmem,
                                         C_bf16 + (size_t)r0 * c_row_stride_elems, c_row_stride_elems, c_col_offset,
                                         m, K, N);
            if (rc != 0) return rc;
        }
        return 0;
    }
    size_t a_len = (size_t)M * (size_t)K;
    size_t c_len = (size_t)M * (size_t)N;
    if (a_len > g_a_cap || c_len > g_c_cap) return -3;

#if defined(TF_HMX_HOST_TEST)
    (void)a_len;
    (void)c_len;
    (void)convert_bf16_to_fp16_row;
    (void)convert_fp16_to_bf16_row;
    (void)audit_hmx_call;
    return -99;
#else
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
    if (rc != 0) {
        /* Auto-fallback to M<=128 if an older DSP skel (M<=128 limit) returned AEE_EBADPARM (0x0E / 0x8000040E) or AEE_ENOMEMORY (0x02 / 0x80000402). */
        uint32_t low = (uint32_t)rc & 0xFFu;
        if (M > 128u && (low == 0x0Eu || low == 0x02u || low == 0x06u)) {
            fprintf(stderr, "VK_HMX: DSP rejected M=%u (rc=0x%x); falling back to max_m=128\n", M, rc);
            g_max_m = 128u;
            return tf_hmx_gemm_q4_bf16(A_bf16, a_row_stride_elems, B_q4_rpcmem,
                                       C_bf16, c_row_stride_elems, c_col_offset, M, K, N);
        }
        fprintf(stderr, "VK_HMX: gemm_q4 invoke failed rc=0x%x M=%u K=%u N=%u\n", rc, M, K, N);
        return rc;
    }

    if (g_audit_mode) {
        hmx_wrec_t *rec = find_wrec(B_q4_rpcmem);
        if (rec) rec->seen_calls++;
        uint32_t seq = g_call_seq++;
        audit_hmx_call(seq, rec, A_bf16, a_row_stride_elems, (const uint8_t *)B_q4_rpcmem, g_c_buf, M, K, N);
    }

    for (uint32_t r = 0; r < M; r++) {
        convert_fp16_to_bf16_row(C_bf16 + (size_t)r * c_row_stride_elems + c_col_offset, g_c_buf + (size_t)r * N, N);
    }
    return 0;
#endif
}

#endif
