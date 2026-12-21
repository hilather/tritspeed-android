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

size_t tf_hmx_packed_bytes(void) { return 0; }

int tf_hmx_init(void) { return -1; }
int tf_hmx_ready(void) { return 0; }
void tf_hmx_shutdown(void) {}
void *tf_hmx_pack_q4_from_vk(const uint8_t *w, const uint16_t *s, const uint16_t *b, uint32_t n, uint32_t k) {
    (void)w; (void)s; (void)b; (void)n; (void)k;
    return NULL;
}
void *tf_hmx_pack_q4_concat_from_vk(const uint8_t *const *w, const uint16_t *const *s, const uint16_t *const *b, const uint32_t *ns, uint32_t count, uint32_t k) {
    (void)w; (void)s; (void)b; (void)ns; (void)count; (void)k;
    return NULL;
}
void tf_hmx_free_weight(void *p) { (void)p; }
void *tf_hmx_alloc_shared_buf(size_t bytes, int *out_fd) { (void)bytes; if (out_fd) *out_fd = -1; return NULL; }
void tf_hmx_free_shared_buf(void *p) { (void)p; }
void tf_hmx_prof_reset(void) {}
void tf_hmx_prof_read(uint64_t *ci, uint64_t *r, uint64_t *co, uint32_t *c, uint32_t *zc) {
    if (ci) *ci = 0;
    if (r)  *r  = 0;
    if (co) *co = 0;
    if (c)  *c  = 0;
    if (zc) *zc = 0;
}
int tf_hmx_gemm_q4_bf16(const uint16_t *a, uint32_t as, const void *b, uint16_t *c, uint32_t cs, uint32_t co, uint32_t m, uint32_t k, uint32_t n) {
    (void)a; (void)as; (void)b; (void)c; (void)cs; (void)co; (void)m; (void)k; (void)n;
    return -1;
}
int tf_hmx_gemm_q4_bf16_list(const uint16_t *a, uint32_t as, const void *const *bs, const uint32_t *ns, const uint32_t *cos, uint32_t n_ops, uint16_t *c, uint32_t cs, uint32_t m, uint32_t k) {
    (void)a; (void)as; (void)bs; (void)ns; (void)cos; (void)n_ops; (void)c; (void)cs; (void)m; (void)k;
    return -1;
}

#else

#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>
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

static void *g_dl = NULL;
static fn_remote_session_control p_session_control = NULL;
static fn_remote_handle_open p_handle_open = NULL;
static fn_remote_handle_invoke p_handle_invoke = NULL;
static fn_remote_handle_close p_handle_close = NULL;
static fn_rpcmem_init p_rpcmem_init = NULL;
static fn_rpcmem_deinit p_rpcmem_deinit = NULL;
static fn_rpcmem_alloc p_rpcmem_alloc = NULL;
static fn_rpcmem_free p_rpcmem_free = NULL;
static fn_rpcmem_to_fd p_rpcmem_to_fd = NULL;

static remote_handle g_h = (remote_handle)-1;
static int g_ready = 0;

/* Persistent ION scratch buffers for fallback A (up to 512*4096*2 = 4 MB) and C (up to 512*12288*2 = 12 MB) */
static uint16_t *g_a_buf = NULL;
static size_t g_a_cap = 0;
static uint16_t *g_c_buf = NULL;
static size_t g_c_cap = 0;
static uint32_t g_max_m = 512u;

/* Runtime switches for BF16 DSP conversion, zero-copy DMA-BUF, and multi-threaded CPU conversion/copy (all opt-in / default off) */
static int g_dsp_bf16_ok = 0;
static int g_dsp_list_ok = 0;
static int g_want_zerocopy = 0;
static int g_zc_uncached = 0;
static int g_cvt_threads = 1;

/* Registered zero-copy DMA-BUF rpcmem ranges shared with Vulkan */
#define MAX_ZC_BUFS 16
typedef struct {
    uintptr_t base;
    size_t size;
} zc_buf_rec_t;
static zc_buf_rec_t g_zc_bufs[MAX_ZC_BUFS];
static int g_n_zc_bufs = 0;

/* Track total packed ION weight bytes for accurate memory accounting. */
static size_t g_packed_ion_bytes = 0;
size_t tf_hmx_packed_bytes(void) { return g_packed_ion_bytes; }

/* Per-chunk profiling counters */
static uint64_t g_prof_cvt_in_ns = 0;
static uint64_t g_prof_rpc_ns = 0;
static uint64_t g_prof_cvt_out_ns = 0;
static uint32_t g_prof_calls = 0;
static uint32_t g_prof_zc_calls = 0;

static inline uint64_t hmx_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

void tf_hmx_prof_reset(void) {
    g_prof_cvt_in_ns = 0;
    g_prof_rpc_ns = 0;
    g_prof_cvt_out_ns = 0;
    g_prof_calls = 0;
    g_prof_zc_calls = 0;
}

void tf_hmx_prof_read(uint64_t *ci, uint64_t *r, uint64_t *co, uint32_t *c, uint32_t *zc) {
    if (ci) *ci = g_prof_cvt_in_ns;
    if (r)  *r  = g_prof_rpc_ns;
    if (co) *co = g_prof_cvt_out_ns;
    if (c)  *c  = g_prof_calls;
    if (zc) *zc = g_prof_zc_calls;
}

static int is_zc_range(const void *ptr, size_t bytes) {
    uintptr_t p = (uintptr_t)ptr;
    for (int i = 0; i < g_n_zc_bufs; i++) {
        uintptr_t b = g_zc_bufs[i].base;
        if (b && p >= b && (p - b) <= g_zc_bufs[i].size && bytes <= g_zc_bufs[i].size - (p - b)) {
            return 1;
        }
    }
    return 0;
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
static uint32_t g_call_seq = 0;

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
                    if (w_fp16) w_fp16[ko + i] = (float)(__fp16)(qf * sc_f16 + bi_f16);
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
                __fp16 hacc = (__fp16)0.0f;
                for (uint32_t k = 0; k < j->K; k++) {
                    hacc = (__fp16)((float)hacc + ar[k] * w_row[k]);
                }
                acc = (float)hacc;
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
                if (j->mode == 2) acc = (float)(__fp16)acc;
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

static void *hmx_rpcmem_alloc(size_t bytes) {
#if defined(TF_HMX_HOST_TEST)
    if (bytes == 0 || bytes > 0x7FFFFFFFu) return NULL;
    void *p = NULL;
    if (posix_memalign(&p, 128, bytes) != 0) return NULL;
    return p;
#else
    if (!p_rpcmem_alloc || bytes == 0 || bytes > 0x7FFFFFFFu) return NULL;
    void *p = p_rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS | RPCMEM_TRY_MAP_STATIC, (int)bytes);
    if (!p) p = p_rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)bytes);
    return p;
#endif
}

static int ensure_scratch_bufs(void) {
    if (g_a_buf && g_c_buf) return 0;
    uint32_t cap_m = g_max_m;
    g_a_cap = (size_t)cap_m * 4096u;
    g_c_cap = (size_t)cap_m * 12288u;
    g_a_buf = (uint16_t *)hmx_rpcmem_alloc(g_a_cap * 2u);
    g_c_buf = (uint16_t *)hmx_rpcmem_alloc(g_c_cap * 2u);
    if ((!g_a_buf || !g_c_buf) && cap_m > 256u) {
        if (g_a_buf) { p_rpcmem_free(g_a_buf); g_a_buf = NULL; }
        if (g_c_buf) { p_rpcmem_free(g_c_buf); g_c_buf = NULL; }
        cap_m = 256u;
        g_a_cap = 256u * 4096u;
        g_c_cap = 256u * 12288u;
        g_a_buf = (uint16_t *)hmx_rpcmem_alloc(g_a_cap * 2u);
        g_c_buf = (uint16_t *)hmx_rpcmem_alloc(g_c_cap * 2u);
    }
    if ((!g_a_buf || !g_c_buf) && cap_m > 128u) {
        if (g_a_buf) { p_rpcmem_free(g_a_buf); g_a_buf = NULL; }
        if (g_c_buf) { p_rpcmem_free(g_c_buf); g_c_buf = NULL; }
        cap_m = 128u;
        g_a_cap = 128u * 4096u;
        g_c_cap = 128u * 12288u;
        g_a_buf = (uint16_t *)hmx_rpcmem_alloc(g_a_cap * 2u);
        g_c_buf = (uint16_t *)hmx_rpcmem_alloc(g_c_cap * 2u);
    }
    if (!g_a_buf || !g_c_buf) {
        if (g_a_buf) { p_rpcmem_free(g_a_buf); g_a_buf = NULL; }
        if (g_c_buf) { p_rpcmem_free(g_c_buf); g_c_buf = NULL; }
        g_a_cap = g_c_cap = 0;
        return -5;
    }
    g_max_m = cap_m;
    return 0;
}

int tf_hmx_init(void) {
    if (g_ready) return 0;

    init_diag_env();

#if defined(TF_HMX_HOST_TEST)
    const char *et = getenv("TF_VK_HMX_CVT_THREADS");
    g_cvt_threads = (et && et[0]) ? atoi(et) : 4;
    if (g_cvt_threads < 1) g_cvt_threads = 1;
    if (g_cvt_threads > 8) g_cvt_threads = 8;
    g_dsp_bf16_ok = 0;
    g_dsp_list_ok = 0;
    g_want_zerocopy = 0;
    g_max_m = 512u;
    g_ready = 1;
    return 0;
#else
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
    p_rpcmem_to_fd    = (fn_rpcmem_to_fd)dlsym(g_dl, "rpcmem_to_fd");

    const char *ed = getenv("TF_VK_HMX_DSP_BF16");
    g_dsp_bf16_ok = (ed && ed[0] == '1') ? 1 : 0;
    g_dsp_list_ok = g_dsp_bf16_ok;
    const char *ez = getenv("TF_VK_HMX_ZEROCOPY");
    g_want_zerocopy = (ez && ez[0] == '1') ? 1 : 0;
    const char *eu = getenv("TF_VK_HMX_ZC_UNCACHED");
    g_zc_uncached = (eu && eu[0] == '1') ? 1 : 0;
    const char *et = getenv("TF_VK_HMX_CVT_THREADS");
    g_cvt_threads = (et && et[0]) ? atoi(et) : 1;
    if (g_cvt_threads < 1) g_cvt_threads = 1;
    if (g_cvt_threads > 8) g_cvt_threads = 8;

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
    g_max_m = want_max_m;
    /* Only pre-allocate 16 MiB ION staging scratch if zero-copy DMA-BUF is unavailable or disabled.
     * Otherwise allocate lazily on first non-zero-copy call to save 16 MiB ION. */
    if (!g_want_zerocopy || !p_rpcmem_to_fd || !g_dsp_bf16_ok || g_audit_mode) {
        if (ensure_scratch_bufs() != 0) {
            fprintf(stderr, "VK_HMX: rpcmem_alloc scratch failed\n");
            tf_hmx_shutdown();
            return -5;
        }
    }

    g_ready = 1;
    fprintf(stderr, "VK_HMX_READY lock_api=%u max_m=%u dsp_bf16=%d zerocopy=%d cvt_threads=%d (Hexagon v81 CDSP Q4->FP16 HMX active)\n",
            lock_api, g_max_m, g_dsp_bf16_ok, (g_want_zerocopy && p_rpcmem_to_fd != NULL) ? 1 : 0, g_cvt_threads);
    return 0;
#endif
}

int tf_hmx_ready(void) { return g_ready; }

static void cvt_pool_stop(void);

void tf_hmx_shutdown(void) {
    cvt_pool_stop();
    if (g_h != (remote_handle)-1 && p_handle_invoke && p_handle_close) {
        (void)p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 2, 0, 0, 0, 0), NULL);
        p_handle_close(g_h);
        g_h = (remote_handle)-1;
    }
    if (g_a_buf && p_rpcmem_free) { p_rpcmem_free(g_a_buf); g_a_buf = NULL; }
    if (g_c_buf && p_rpcmem_free) { p_rpcmem_free(g_c_buf); g_c_buf = NULL; }
    for (int i = 0; i < g_nwrecs; i++) {
        free(g_wrecs[i].orig_sc_bf16);
        free(g_wrecs[i].orig_bi_bf16);
    }
    g_nwrecs = 0;
    g_n_zc_bufs = 0;
    g_packed_ion_bytes = 0;
    g_pack_layer = 0;
    g_pack_kv_seen = 0;
    g_call_seq = 0;
    g_a_cap = g_c_cap = 0;
    g_ready = 0;
}

void *tf_hmx_alloc_shared_buf(size_t bytes, int *out_fd) {
    if (out_fd) *out_fd = -1;
    if (!g_ready || !g_want_zerocopy || !p_rpcmem_alloc || !p_rpcmem_to_fd || bytes == 0) return NULL;
    if (g_n_zc_bufs >= MAX_ZC_BUFS) return NULL;
    /* Pad by 64 KiB (page-aligned) so DMA-BUF backing size >= Adreno VkMemoryRequirements.size. */
    size_t aligned = (bytes + 65536u + 4095u) & ~(size_t)4095u;
    if (aligned > 0x7FFFFFFFu) return NULL;
    uint32_t flags = g_zc_uncached ? 0u : RPCMEM_DEFAULT_FLAGS;
    void *p = p_rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, flags | RPCMEM_TRY_MAP_STATIC, (int)aligned);
    if (!p) p = p_rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, flags, (int)aligned);
    if (!p) return NULL;
    int fd = p_rpcmem_to_fd(p);
    if (fd < 0) {
        p_rpcmem_free(p);
        return NULL;
    }
    g_zc_bufs[g_n_zc_bufs].base = (uintptr_t)p;
    g_zc_bufs[g_n_zc_bufs].size = aligned;
    g_n_zc_bufs++;
    if (out_fd) *out_fd = fd;
    return p;
}

void tf_hmx_free_shared_buf(void *ptr) {
    if (!ptr) return;
    uintptr_t p = (uintptr_t)ptr;
    for (int i = 0; i < g_n_zc_bufs; i++) {
        if (g_zc_bufs[i].base == p) {
            g_zc_bufs[i] = g_zc_bufs[g_n_zc_bufs - 1];
            g_n_zc_bufs--;
            break;
        }
    }
    if (p_rpcmem_free) p_rpcmem_free(ptr);
}

static void pack_q4_tiles_into(
    uint8_t *out,
    const uint8_t *w_q4,
    const uint16_t *sc_bf16,
    const uint16_t *bi_bf16,
    uint32_t n_out,
    uint32_t k_in
) {
    uint32_t n_ntiles = n_out / 64u;
    uint32_t n_ktiles = k_in / 512u;
    uint32_t gpr = k_in / 64u;
    uint32_t k_half = k_in / 2u;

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
}

static void record_packed_wrec(
    uint8_t *dst_base,
    const uint16_t *const *sc_bf16s,
    const uint16_t *const *bi_bf16s,
    const uint32_t *ns,
    uint32_t count,
    uint32_t n_out,
    uint32_t k_in
) {
    if ((!g_audit_mode && !g_cpu_ref_mode) || g_nwrecs >= MAX_HMX_WEIGHTS) return;
    hmx_wrec_t *rec = &g_wrecs[g_nwrecs];
    memset(rec, 0, sizeof(*rec));
    rec->ptr = dst_base;
    rec->n_out = n_out;
    rec->k_in = k_in;
    rec->layer_idx = g_pack_layer;
    if (n_out == 12288u && k_in == 2048u) {
        strcpy(rec->name, "qkvz");
        g_pack_kv_seen = 0;
    } else if (n_out == 9216u && k_in == 2048u) {
        strcpy(rec->name, "qsa_qkv");
        g_pack_kv_seen = 0;
    } else if (n_out == 8192u && k_in == 2048u) {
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

    uint32_t gpr = k_in / 64u;
    size_t ng = (size_t)n_out * gpr;
    rec->orig_sc_bf16 = (uint16_t *)malloc(ng * 2u);
    rec->orig_bi_bf16 = (uint16_t *)malloc(ng * 2u);
    size_t off = 0;
    for (uint32_t p = 0; p < count; p++) {
        size_t part_ng = (size_t)ns[p] * gpr;
        if (rec->orig_sc_bf16) memcpy(rec->orig_sc_bf16 + off, sc_bf16s[p], part_ng * 2u);
        if (rec->orig_bi_bf16) memcpy(rec->orig_bi_bf16 + off, bi_bf16s[p], part_ng * 2u);
        off += part_ng;
    }
    rec->min_nz_sc = 1e30f;
    if (rec->orig_sc_bf16 && rec->orig_bi_bf16) {
        for (size_t i = 0; i < ng; i++) {
            float s = fabsf(bf16_to_f32(rec->orig_sc_bf16[i]));
            float b = fabsf(bf16_to_f32(rec->orig_bi_bf16[i]));
            if (s > rec->max_sc) rec->max_sc = s;
            if (s > 0.0f && s < rec->min_nz_sc) rec->min_nz_sc = s;
            if (s > 65504.0f) rec->sc_ovf++;
            if (s > 0.0f && s < 6.1035156e-5f) {
                rec->sc_sub++;
                uint16_t h = bf16_to_fp16(rec->orig_sc_bf16[i]);
                if ((h & 0x7FFFu) == 0) rec->sc_fl0++;
            }
            if (b > rec->max_bi) rec->max_bi = b;
            if (b > 65504.0f) rec->bi_ovf++;
            if (b > 0.0f && b < 6.1035156e-5f) {
                rec->bi_sub++;
                uint16_t h = bf16_to_fp16(rec->orig_bi_bf16[i]);
                if ((h & 0x7FFFu) == 0) rec->bi_fl0++;
            }
        }
    }
    if (g_audit_mode && (rec->sc_ovf || rec->sc_fl0 || rec->bi_ovf || rec->bi_fl0 || rec->sc_sub > ng / 20u || rec->layer_idx == 0)) {
        fprintf(stderr, "HMX_PACK L%02d.%-7s (%ux%u) sc[min=%.3g max=%.3g sub=%u fl0=%u ovf=%u] bi[max=%.3g sub=%u fl0=%u ovf=%u]\n",
                rec->layer_idx, rec->name, n_out, k_in,
                rec->min_nz_sc < 1e20f ? rec->min_nz_sc : 0.0f, rec->max_sc, rec->sc_sub, rec->sc_fl0, rec->sc_ovf,
                rec->max_bi, rec->bi_sub, rec->bi_fl0, rec->bi_ovf);
    }
    g_nwrecs++;
}

void *tf_hmx_pack_q4_from_vk(
    const uint8_t *w_q4,
    const uint16_t *sc_bf16,
    const uint16_t *bi_bf16,
    uint32_t n_out,
    uint32_t k_in
) {
#if !defined(TF_HMX_HOST_TEST)
    if (!g_ready || !p_rpcmem_alloc) return NULL;
#else
    if (!g_ready) return NULL;
#endif
    size_t total = tf_hmx_q4_bytes(n_out, k_in);
    if (total == 0) return NULL;

    uint8_t *dst_base = (uint8_t *)hmx_rpcmem_alloc(total);
    if (!dst_base) return NULL;

    pack_q4_tiles_into(dst_base, w_q4, sc_bf16, bi_bf16, n_out, k_in);
    g_packed_ion_bytes += total;
    record_packed_wrec(dst_base, &sc_bf16, &bi_bf16, &n_out, 1u, n_out, k_in);
    return dst_base;
}

void *tf_hmx_pack_q4_concat_from_vk(
    const uint8_t *const *w_q4s,
    const uint16_t *const *sc_bf16s,
    const uint16_t *const *bi_bf16s,
    const uint32_t *ns,
    uint32_t count,
    uint32_t k_in
) {
#if !defined(TF_HMX_HOST_TEST)
    if (!g_ready || !p_rpcmem_alloc || count == 0 || (k_in % 512u) != 0) return NULL;
#else
    if (!g_ready || count == 0 || (k_in % 512u) != 0) return NULL;
#endif
    uint32_t n_total = 0;
    for (uint32_t i = 0; i < count; i++) {
        if ((ns[i] & 63u) != 0) return NULL;
        n_total += ns[i];
    }
    size_t total = tf_hmx_q4_bytes(n_total, k_in);
    if (total == 0) return NULL;

    uint8_t *dst_base = (uint8_t *)hmx_rpcmem_alloc(total);
    if (!dst_base) return NULL;

    uint8_t *out = dst_base;
    for (uint32_t i = 0; i < count; i++) {
        pack_q4_tiles_into(out, w_q4s[i], sc_bf16s[i], bi_bf16s[i], ns[i], k_in);
        out += tf_hmx_q4_bytes(ns[i], k_in);
    }
    g_packed_ion_bytes += total;
    record_packed_wrec(dst_base, sc_bf16s, bi_bf16s, ns, count, n_total, k_in);
    return dst_base;
}

void tf_hmx_free_weight(void *ptr) {
#if defined(TF_HMX_HOST_TEST)
    free(ptr);
#else
    if (ptr && p_rpcmem_free) p_rpcmem_free(ptr);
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

/* ---- Persistent CPU worker pool for multi-threaded BF16<->FP16 conversion / strided row copy ---- */
enum {
    CVT_OP_NONE = 0,
    CVT_OP_BF16_TO_FP16 = 1,
    CVT_OP_FP16_TO_BF16 = 2,
    CVT_OP_COPY_U16 = 3,
    CVT_OP_QUIT = 4
};

#define MAX_CVT_WORKERS 7
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv_go;
    pthread_cond_t cv_done;
    pthread_t th[MAX_CVT_WORKERS];
    int n_workers;
    int started;
    uint64_t seq;
    int done_cnt;
    int op;
    uint16_t *dst;
    const uint16_t *src;
    uint32_t dst_stride;
    uint32_t src_stride;
    uint32_t rows;
    uint32_t cols;
} cvt_pool_t;

static cvt_pool_t g_cvt_pool;

static void cvt_run_slice(int op, uint16_t *dst, const uint16_t *src, uint32_t dst_stride, uint32_t src_stride, uint32_t r0, uint32_t r1, uint32_t cols) {
    if (op == CVT_OP_BF16_TO_FP16) {
        for (uint32_t r = r0; r < r1; r++) {
            convert_bf16_to_fp16_row(dst + (size_t)r * dst_stride, src + (size_t)r * src_stride, cols);
        }
    } else if (op == CVT_OP_FP16_TO_BF16) {
        for (uint32_t r = r0; r < r1; r++) {
            convert_fp16_to_bf16_row(dst + (size_t)r * dst_stride, src + (size_t)r * src_stride, cols);
        }
    } else if (op == CVT_OP_COPY_U16) {
        if (dst_stride == cols && src_stride == cols) {
            memcpy(dst + (size_t)r0 * cols, src + (size_t)r0 * cols, (size_t)(r1 - r0) * cols * 2u);
        } else {
            size_t row_bytes = (size_t)cols * 2u;
            for (uint32_t r = r0; r < r1; r++) {
                memcpy(dst + (size_t)r * dst_stride, src + (size_t)r * src_stride, row_bytes);
            }
        }
    }
}

static void *cvt_worker_main(void *arg) {
    int wid = (int)(intptr_t)arg;
    uint64_t last_seq = 0;
    for (;;) {
        pthread_mutex_lock(&g_cvt_pool.mu);
        while (g_cvt_pool.seq == last_seq) {
            pthread_cond_wait(&g_cvt_pool.cv_go, &g_cvt_pool.mu);
        }
        last_seq = g_cvt_pool.seq;
        int op = g_cvt_pool.op;
        int n_total = g_cvt_pool.n_workers + 1;
        uint16_t *dst = g_cvt_pool.dst;
        const uint16_t *src = g_cvt_pool.src;
        uint32_t ds = g_cvt_pool.dst_stride;
        uint32_t ss = g_cvt_pool.src_stride;
        uint32_t rows = g_cvt_pool.rows;
        uint32_t cols = g_cvt_pool.cols;
        pthread_mutex_unlock(&g_cvt_pool.mu);

        if (op == CVT_OP_QUIT) break;

        uint32_t tid = (uint32_t)(wid + 1);
        uint32_t r0 = (uint32_t)(((uint64_t)rows * tid) / (uint64_t)n_total);
        uint32_t r1 = (uint32_t)(((uint64_t)rows * (tid + 1u)) / (uint64_t)n_total);
        if (r0 < r1) cvt_run_slice(op, dst, src, ds, ss, r0, r1, cols);

        pthread_mutex_lock(&g_cvt_pool.mu);
        g_cvt_pool.done_cnt++;
        if (g_cvt_pool.done_cnt == g_cvt_pool.n_workers) {
            pthread_cond_signal(&g_cvt_pool.cv_done);
        }
        pthread_mutex_unlock(&g_cvt_pool.mu);
    }
    return NULL;
}

static void cvt_pool_ensure(void) {
    if (g_cvt_pool.started || g_cvt_threads <= 1) return;
    int nw = g_cvt_threads - 1;
    if (nw > MAX_CVT_WORKERS) nw = MAX_CVT_WORKERS;
    memset(&g_cvt_pool, 0, sizeof(g_cvt_pool));
    pthread_mutex_init(&g_cvt_pool.mu, NULL);
    pthread_cond_init(&g_cvt_pool.cv_go, NULL);
    pthread_cond_init(&g_cvt_pool.cv_done, NULL);
    for (int i = 0; i < nw; i++) {
        if (pthread_create(&g_cvt_pool.th[i], NULL, cvt_worker_main, (void *)(intptr_t)i) != 0) break;
        g_cvt_pool.n_workers++;
    }
    g_cvt_pool.started = 1;
}

static void cvt_pool_stop(void) {
    if (!g_cvt_pool.started) return;
    if (g_cvt_pool.n_workers > 0) {
        pthread_mutex_lock(&g_cvt_pool.mu);
        g_cvt_pool.op = CVT_OP_QUIT;
        g_cvt_pool.seq++;
        pthread_cond_broadcast(&g_cvt_pool.cv_go);
        pthread_mutex_unlock(&g_cvt_pool.mu);
        for (int i = 0; i < g_cvt_pool.n_workers; i++) {
            pthread_join(g_cvt_pool.th[i], NULL);
        }
    }
    pthread_cond_destroy(&g_cvt_pool.cv_done);
    pthread_cond_destroy(&g_cvt_pool.cv_go);
    pthread_mutex_destroy(&g_cvt_pool.mu);
    memset(&g_cvt_pool, 0, sizeof(g_cvt_pool));
}

static void cvt_dispatch(int op, uint16_t *dst, const uint16_t *src, uint32_t dst_stride, uint32_t src_stride, uint32_t rows, uint32_t cols) {
    if (g_cvt_threads <= 1 || rows < 16u || (size_t)rows * cols < 32768u) {
        cvt_run_slice(op, dst, src, dst_stride, src_stride, 0, rows, cols);
        return;
    }
    cvt_pool_ensure();
    if (g_cvt_pool.n_workers <= 0) {
        cvt_run_slice(op, dst, src, dst_stride, src_stride, 0, rows, cols);
        return;
    }
    int n_total = g_cvt_pool.n_workers + 1;
    pthread_mutex_lock(&g_cvt_pool.mu);
    g_cvt_pool.op = op;
    g_cvt_pool.dst = dst;
    g_cvt_pool.src = src;
    g_cvt_pool.dst_stride = dst_stride;
    g_cvt_pool.src_stride = src_stride;
    g_cvt_pool.rows = rows;
    g_cvt_pool.cols = cols;
    g_cvt_pool.done_cnt = 0;
    g_cvt_pool.seq++;
    pthread_cond_broadcast(&g_cvt_pool.cv_go);
    pthread_mutex_unlock(&g_cvt_pool.mu);

    uint32_t r1 = (uint32_t)((uint64_t)rows / (uint64_t)n_total);
    if (r1 > 0) cvt_run_slice(op, dst, src, dst_stride, src_stride, 0, r1, cols);

    pthread_mutex_lock(&g_cvt_pool.mu);
    while (g_cvt_pool.done_cnt < g_cvt_pool.n_workers) {
        pthread_cond_wait(&g_cvt_pool.cv_done, &g_cvt_pool.mu);
    }
    pthread_mutex_unlock(&g_cvt_pool.mu);
}

static int is_method_unsupported_rc(int rc) {
    uint32_t u = (uint32_t)rc;
    return (u == 0x5u || u == 0x14u || u == 0x80000405u || u == 0x80000005u || u == 0x80000414u);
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
    if (M == 0 || (K % 512u) != 0 || (N & 63u) != 0) return -2;
    size_t a_len = (size_t)M * (size_t)K;
    size_t c_len = (size_t)M * (size_t)N;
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

    /* Path A: True zero-copy DSP BF16 directly on DMA-BUF Vulkan/rpcmem buffers (zero CPU copy, zero CPU cvt). */
    if (g_dsp_bf16_ok && g_want_zerocopy && !g_audit_mode &&
        ((uintptr_t)A_bf16 & 127u) == 0 && ((uintptr_t)C_bf16 & 127u) == 0 &&
        (a_row_stride_elems & 63u) == 0 && (c_row_stride_elems & 63u) == 0 && (c_col_offset & 63u) == 0) {
        size_t a_span = (size_t)(M - 1u) * (size_t)a_row_stride_elems + (size_t)K;
        size_t c_span = (size_t)(M - 1u) * (size_t)c_row_stride_elems + (size_t)c_col_offset + (size_t)N;
        if (is_zc_range(A_bf16, a_span * 2u) && is_zc_range(C_bf16, c_span * 2u)) {
            uint32_t primIn[9];
            primIn[0] = (uint32_t)a_span;
            primIn[1] = (uint32_t)q4_bytes;
            primIn[2] = (uint32_t)c_span;
            primIn[3] = M;
            primIn[4] = K;
            primIn[5] = N;
            primIn[6] = a_row_stride_elems;
            primIn[7] = c_row_stride_elems;
            primIn[8] = c_col_offset;

            remote_arg pra[4];
            memset(pra, 0, sizeof(pra));
            pra[0].buf.pv = primIn;
            pra[0].buf.nLen = sizeof(primIn);
            pra[1].buf.pv = (void *)A_bf16;
            pra[1].buf.nLen = a_span * 2u;
            pra[2].buf.pv = (void *)B_q4_rpcmem;
            pra[2].buf.nLen = q4_bytes;
            pra[3].buf.pv = (void *)C_bf16;
            pra[3].buf.nLen = c_span * 2u;

            uint64_t t0 = hmx_now_ns();
            int rc = p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 3, 3, 1, 0, 0), pra);
            uint64_t t1 = hmx_now_ns();
            if (rc == 0) {
                g_prof_rpc_ns += (t1 - t0);
                g_prof_calls++;
                g_prof_zc_calls++;
                return 0;
            }
            if (is_method_unsupported_rc(rc)) {
                fprintf(stderr, "VK_HMX: DSP skeleton lacks gemm_q4_bf16 (rc=0x%x); falling back to FP16 RPC + %dT CPU cvt\n", rc, g_cvt_threads);
                g_dsp_bf16_ok = 0;
            } else {
                fprintf(stderr, "VK_HMX: zero-copy DMA-BUF invoke rc=0x%x; falling back to staged ION scratch\n", rc);
                g_want_zerocopy = 0;
            }
        }
    }

    if (ensure_scratch_bufs() != 0) return -5;
    if (M > g_max_m) {
        return tf_hmx_gemm_q4_bf16(A_bf16, a_row_stride_elems, B_q4_rpcmem,
                                   C_bf16, c_row_stride_elems, c_col_offset, M, K, N);
    }
    if (a_len > g_a_cap || c_len > g_c_cap) return -3;

    /* Path B: Staged ION scratch with DSP HVX BF16<->FP16 (4T CPU memcpy, zero CPU float conversion). */
    if (g_dsp_bf16_ok && !g_audit_mode) {
        uint64_t t0 = hmx_now_ns();
        cvt_dispatch(CVT_OP_COPY_U16, g_a_buf, A_bf16, K, a_row_stride_elems, M, K);
        uint64_t t1 = hmx_now_ns();

        uint32_t primIn[9];
        primIn[0] = (uint32_t)a_len;
        primIn[1] = (uint32_t)q4_bytes;
        primIn[2] = (uint32_t)c_len;
        primIn[3] = M;
        primIn[4] = K;
        primIn[5] = N;
        primIn[6] = K;
        primIn[7] = N;
        primIn[8] = 0u;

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

        int rc = p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 3, 3, 1, 0, 0), pra);
        uint64_t t2 = hmx_now_ns();
        if (rc == 0) {
            cvt_dispatch(CVT_OP_COPY_U16, C_bf16 + c_col_offset, g_c_buf, c_row_stride_elems, N, M, N);
            uint64_t t3 = hmx_now_ns();
            g_prof_cvt_in_ns += (t1 - t0);
            g_prof_rpc_ns += (t2 - t1);
            g_prof_cvt_out_ns += (t3 - t2);
            g_prof_calls++;
            return 0;
        }
        if (is_method_unsupported_rc(rc)) {
            fprintf(stderr, "VK_HMX: DSP skeleton lacks gemm_q4_bf16 (rc=0x%x); falling back to FP16 RPC + %dT CPU cvt\n", rc, g_cvt_threads);
            g_dsp_bf16_ok = 0;
        } else {
            uint32_t low = (uint32_t)rc & 0xFFu;
            if (M > 128u && (low == 0x0Eu || low == 0x02u || low == 0x06u)) {
                fprintf(stderr, "VK_HMX: DSP rejected M=%u on gemm_q4_bf16 (rc=0x%x); falling back to max_m=128\n", M, rc);
                g_max_m = 128u;
                return tf_hmx_gemm_q4_bf16(A_bf16, a_row_stride_elems, B_q4_rpcmem,
                                           C_bf16, c_row_stride_elems, c_col_offset, M, K, N);
            }
            fprintf(stderr, "VK_HMX: gemm_q4_bf16 invoke failed rc=0x%x M=%u K=%u N=%u\n", rc, M, K, N);
            return rc;
        }
    }

    /* Path C: Legacy FP16 RPC (method 1) with multi-threaded CPU NEON BF16<->FP16 conversion. */
    uint64_t t0 = hmx_now_ns();
    cvt_dispatch(CVT_OP_BF16_TO_FP16, g_a_buf, A_bf16, K, a_row_stride_elems, M, K);
    uint64_t t1 = hmx_now_ns();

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
    uint64_t t2 = hmx_now_ns();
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

    cvt_dispatch(CVT_OP_FP16_TO_BF16, C_bf16 + c_col_offset, g_c_buf, c_row_stride_elems, N, M, N);
    uint64_t t3 = hmx_now_ns();
    g_prof_cvt_in_ns += (t1 - t0);
    g_prof_rpc_ns += (t2 - t1);
    g_prof_cvt_out_ns += (t3 - t2);
    g_prof_calls++;
    return 0;
}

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
) {
    if (!g_ready || !B_q4_rpcmems || !Ns || !c_col_offsets || n_ops == 0 || n_ops > 3u) return -1;
    if (n_ops == 1u) {
        return tf_hmx_gemm_q4_bf16(A_bf16, a_row_stride_elems, B_q4_rpcmems[0],
                                   C_bf16, c_row_stride_elems, c_col_offsets[0], M, K, Ns[0]);
    }
    if (M > g_max_m) {
        uint32_t step = g_max_m;
        for (uint32_t r0 = 0; r0 < M; r0 += step) {
            uint32_t m = (M - r0 < step) ? (M - r0) : step;
            int rc = tf_hmx_gemm_q4_bf16_list(
                A_bf16 + (size_t)r0 * a_row_stride_elems, a_row_stride_elems,
                B_q4_rpcmems, Ns, c_col_offsets, n_ops,
                C_bf16 + (size_t)r0 * c_row_stride_elems, c_row_stride_elems, m, K
            );
            if (rc != 0) return rc;
        }
        return 0;
    }

    /* Fast path: single RPC op-list on zero-copy DMA-BUF A and C (single hmx_lock4 + single VTCM A pack). */
    if (g_dsp_list_ok && g_dsp_bf16_ok && g_want_zerocopy && !g_audit_mode && !g_cpu_ref_mode &&
        ((uintptr_t)A_bf16 & 127u) == 0 && ((uintptr_t)C_bf16 & 127u) == 0 &&
        M > 0 && (K % 512u) == 0 && (a_row_stride_elems & 63u) == 0 && (c_row_stride_elems & 63u) == 0) {
        uint32_t max_col_end = 0;
        size_t b_bytes[3] = { 0, 0, 0 };
        int ok = 1;
        for (uint32_t i = 0; i < n_ops; i++) {
            if (!B_q4_rpcmems[i] || (Ns[i] & 63u) != 0 || (c_col_offsets[i] & 63u) != 0 ||
                c_col_offsets[i] + Ns[i] > c_row_stride_elems) {
                ok = 0; break;
            }
            b_bytes[i] = tf_hmx_q4_bytes(Ns[i], K);
            if (b_bytes[i] == 0) { ok = 0; break; }
            if (c_col_offsets[i] + Ns[i] > max_col_end) max_col_end = c_col_offsets[i] + Ns[i];
        }
        if (ok) {
            size_t a_span = (size_t)(M - 1u) * (size_t)a_row_stride_elems + (size_t)K;
            size_t c_span = (size_t)(M - 1u) * (size_t)c_row_stride_elems + (size_t)max_col_end;
            if (is_zc_range(A_bf16, a_span * 2u) && is_zc_range(C_bf16, c_span * 2u)) {
                int32_t ops[11];
                memset(ops, 0, sizeof(ops));
                ops[0] = (int32_t)n_ops;
                ops[1] = (int32_t)M;
                ops[2] = (int32_t)K;
                ops[3] = (int32_t)a_row_stride_elems;
                ops[4] = (int32_t)c_row_stride_elems;
                for (uint32_t i = 0; i < n_ops; i++) {
                    ops[5 + 2 * i] = (int32_t)Ns[i];
                    ops[6 + 2 * i] = (int32_t)c_col_offsets[i];
                }

                uint32_t primIn[6];
                primIn[0] = (uint32_t)a_span;
                primIn[1] = (uint32_t)b_bytes[0];
                primIn[2] = (n_ops > 1u) ? (uint32_t)b_bytes[1] : 0u;
                primIn[3] = (n_ops > 2u) ? (uint32_t)b_bytes[2] : 0u;
                primIn[4] = (uint32_t)c_span;
                primIn[5] = 11u;

                remote_arg pra[7];
                memset(pra, 0, sizeof(pra));
                pra[0].buf.pv = primIn;
                pra[0].buf.nLen = sizeof(primIn);
                pra[1].buf.pv = (void *)A_bf16;
                pra[1].buf.nLen = a_span * 2u;
                pra[2].buf.pv = (void *)B_q4_rpcmems[0];
                pra[2].buf.nLen = b_bytes[0];
                pra[3].buf.pv = (n_ops > 1u) ? (void *)B_q4_rpcmems[1] : (void *)B_q4_rpcmems[0];
                pra[3].buf.nLen = (n_ops > 1u) ? b_bytes[1] : 0u;
                pra[4].buf.pv = (n_ops > 2u) ? (void *)B_q4_rpcmems[2] : (void *)B_q4_rpcmems[0];
                pra[4].buf.nLen = (n_ops > 2u) ? b_bytes[2] : 0u;
                pra[5].buf.pv = ops;
                pra[5].buf.nLen = sizeof(ops);
                pra[6].buf.pv = (void *)C_bf16;
                pra[6].buf.nLen = c_span * 2u;

                uint64_t t0 = hmx_now_ns();
                int rc = p_handle_invoke(g_h, REMOTE_SCALARS_MAKEX(0, 4, 6, 1, 0, 0), pra);
                uint64_t t1 = hmx_now_ns();
                if (rc == 0) {
                    g_prof_rpc_ns += (t1 - t0);
                    g_prof_calls++;
                    g_prof_zc_calls++;
                    return 0;
                }
                if (is_method_unsupported_rc(rc)) {
                    g_dsp_list_ok = 0;
                }
            }
        }
    }

    /* Fallback: sequential calls (handles staged buffers, audit, cpu_ref, or older DSP skeleton). */
    for (uint32_t i = 0; i < n_ops; i++) {
        int rc = tf_hmx_gemm_q4_bf16(A_bf16, a_row_stride_elems, B_q4_rpcmems[i],
                                     C_bf16, c_row_stride_elems, c_col_offsets[i], M, K, Ns[i]);
        if (rc != 0) return rc;
    }
    return 0;
}

#if defined(TF_HMX_HOST_TEST)
void tf_hmx_host_test_cvt(int op, uint16_t *dst, const uint16_t *src, uint32_t ds, uint32_t ss, uint32_t rows, uint32_t cols) {
    cvt_dispatch(op, dst, src, ds, ss, rows, cols);
}
#endif

#endif
