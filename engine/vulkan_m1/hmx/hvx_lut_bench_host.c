/*
 * Standalone host driver for the Hexagon HVX vlut32 vs Q4-HMX DSP microbenchmark.
 *
 * Compares 4 methods on real MoE expert shapes (gate_up 1024x2048, down 2048x512,
 * ptq1_0 plane-1 trits) across M in {1, 2, 16, 64, 256}:
 *   (a)  a_q4_hmx             : Q4 crouton -> HVX FP16 -> HMX FP16 (today's NPU path)
 *   (b)  b_vlut32_fp16_hmx    : vlut32 3-trit -> exact FP16 VTCM -> HMX FP16
 *   (b2) b2_vlut32_int8_vrmpy : vlut32 3-trit -> INT8 VTCM -> HVX vrmpy
 *   (c)  c_hvx_lut_gemv       : HVX-only T-MAN-style vlut32 LUT GEMV (int16 acc, |x|<=127, K_blk=128<=256)
 *
 * Runs on Android ARM64 via dlopen("libcdsprpc.so") (no Qualcomm SDK link dependency),
 * and supports --cpu-sim on Linux x86_64 / ARM64 for end-to-end host verification.
 */

#define _POSIX_C_SOURCE 200809L

#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__ANDROID__) || defined(__linux__)
#include <dlfcn.h>
#endif

#include "hvx_lut_bench_common.h"

/* ---- FastRPC ABI (matches vk_hmx_bridge.c and hvx_lut_bench_skel.c) ---- */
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
#define RPCMEM_TRY_MAP_STATIC 0x04000000U

#define REMOTE_SCALARS_MAKEX(attr, method, in, out, oin, oout) \
    ((((uint32_t)(attr)   & 0x7U)  << 29) | \
     (((uint32_t)(method) & 0x1FU) << 24) | \
     (((uint32_t)(in)     & 0xFFU) << 16) | \
     (((uint32_t)(out)    & 0xFFU) << 8)  | \
     (((uint32_t)(oin)    & 0xFU)  << 4)  | \
     (((uint32_t)(oout)   & 0xFU)))

typedef int (*fn_remote_session_control)(uint32_t req, void *data, uint32_t datalen);
typedef int (*fn_remote_handle_open)(const char *name, remote_handle *ph);
typedef int (*fn_remote_handle_invoke)(remote_handle h, uint32_t sc, remote_arg *pra);
typedef int (*fn_remote_handle_close)(remote_handle h);
typedef void (*fn_rpcmem_init)(void);
typedef void (*fn_rpcmem_deinit)(void);
typedef void *(*fn_rpcmem_alloc)(int heapid, uint32_t flags, int size);
typedef void (*fn_rpcmem_free)(void *po);

typedef struct {
    bool cpu_sim;
    bool rpcmem_inited;
    void *dl;
    fn_remote_session_control session_control;
    fn_remote_handle_open handle_open;
    fn_remote_handle_invoke handle_invoke;
    fn_remote_handle_close handle_close;
    fn_rpcmem_init rpcmem_init;
    fn_rpcmem_deinit rpcmem_deinit;
    fn_rpcmem_alloc rpcmem_alloc;
    fn_rpcmem_free rpcmem_free;
    remote_handle h;
    int lock_api;
    int vtcm_bytes;
    int n_workers;
    int selftest_mask;
} dsp_ctx_t;

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static void *buf_alloc(dsp_ctx_t *ctx, size_t bytes) {
    size_t aligned = (bytes + 127U) & ~127U;
    if (aligned == 0U) aligned = 128U;
    if (!ctx->cpu_sim && ctx->rpcmem_alloc) {
        void *p = ctx->rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS | RPCMEM_TRY_MAP_STATIC, (int)aligned);
        if (!p) p = ctx->rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)aligned);
        return p;
    }
    void *p = NULL;
    if (posix_memalign(&p, 128U, aligned) != 0) return NULL;
    return p;
}

static void buf_free(dsp_ctx_t *ctx, void *p) {
    if (!p) return;
    if (!ctx->cpu_sim && ctx->rpcmem_free) {
        ctx->rpcmem_free(p);
    } else {
        free(p);
    }
}

static int dsp_open(dsp_ctx_t *ctx, bool cpu_sim) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->cpu_sim = cpu_sim;
    ctx->h = (remote_handle)-1;
    if (cpu_sim) {
        ctx->lock_api = 0;
        ctx->vtcm_bytes = 6 * 1024 * 1024;
        ctx->n_workers = 3;
        ctx->selftest_mask = (int)HLB_SELFTEST_ALL_MASK;
        return 0;
    }

    ctx->dl = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!ctx->dl) ctx->dl = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
    if (!ctx->dl) {
        fprintf(stderr, "ERROR: dlopen(libcdsprpc.so) failed: %s\n", dlerror());
        return -1;
    }

    ctx->session_control = (fn_remote_session_control)dlsym(ctx->dl, "remote_session_control");
    ctx->handle_open     = (fn_remote_handle_open)dlsym(ctx->dl, "remote_handle_open");
    ctx->handle_invoke   = (fn_remote_handle_invoke)dlsym(ctx->dl, "remote_handle_invoke");
    ctx->handle_close    = (fn_remote_handle_close)dlsym(ctx->dl, "remote_handle_close");
    ctx->rpcmem_init     = (fn_rpcmem_init)dlsym(ctx->dl, "rpcmem_init");
    ctx->rpcmem_deinit   = (fn_rpcmem_deinit)dlsym(ctx->dl, "rpcmem_deinit");
    ctx->rpcmem_alloc    = (fn_rpcmem_alloc)dlsym(ctx->dl, "rpcmem_alloc");
    ctx->rpcmem_free     = (fn_rpcmem_free)dlsym(ctx->dl, "rpcmem_free");

    if (!ctx->session_control || !ctx->handle_open || !ctx->handle_invoke || !ctx->handle_close ||
        !ctx->rpcmem_init || !ctx->rpcmem_alloc || !ctx->rpcmem_free) {
        fprintf(stderr, "ERROR: missing FastRPC symbols in libcdsprpc.so\n");
        dlclose(ctx->dl);
        ctx->dl = NULL;
        return -2;
    }

    ctx->rpcmem_init();
    ctx->rpcmem_inited = true;
    struct remote_rpc_control_unsigned_module req = { CDSP_DOMAIN_ID, 1 };
    int urc = ctx->session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &req, sizeof(req));
    if (urc != 0) {
        fprintf(stderr, "WARN: remote_session_control(UNSIGNED_MODULE) rc=0x%x\n", urc);
    }

    int rc = ctx->handle_open("file:///libhvx_lut_bench_skel.so?hvx_lut_bench_skel_invoke&_modver=1.0&_dom=cdsp", &ctx->h);
    if (rc != 0) {
        int rc_uri = rc;
        rc = ctx->handle_open("hvx_lut_bench", &ctx->h);
        if (rc != 0) {
            fprintf(stderr, "ERROR: remote_handle_open failed uri=0x%x fallback=0x%x\n", rc_uri, rc);
            if (ctx->rpcmem_deinit) ctx->rpcmem_deinit();
            ctx->rpcmem_inited = false;
            dlclose(ctx->dl);
            ctx->dl = NULL;
            return -3;
        }
    }

    uint32_t primOut[4] = { 0, 0, 0, 0 };
    remote_arg pra[1];
    memset(pra, 0, sizeof(pra));
    pra[0].buf.pv = primOut;
    pra[0].buf.nLen = sizeof(primOut);
    rc = ctx->handle_invoke(ctx->h, REMOTE_SCALARS_MAKEX(0, HLB_METHOD_OPEN_SESSION, 0, 1, 0, 0), pra);
    if (rc != 0) {
        fprintf(stderr, "ERROR: open_session failed rc=0x%x\n", rc);
        ctx->handle_close(ctx->h);
        ctx->h = (remote_handle)-1;
        if (ctx->rpcmem_deinit) ctx->rpcmem_deinit();
        ctx->rpcmem_inited = false;
        dlclose(ctx->dl);
        ctx->dl = NULL;
        return -4;
    }
    ctx->lock_api      = (int)primOut[0];
    ctx->vtcm_bytes    = (int)primOut[1];
    ctx->n_workers     = (int)primOut[2];
    ctx->selftest_mask = (int)primOut[3];
    return 0;
}

static void dsp_close(dsp_ctx_t *ctx) {
    if (!ctx->cpu_sim && ctx->h != (remote_handle)-1 && ctx->handle_invoke && ctx->handle_close) {
        (void)ctx->handle_invoke(ctx->h, REMOTE_SCALARS_MAKEX(0, HLB_METHOD_CLOSE_SESSION, 0, 0, 0, 0), NULL);
        ctx->handle_close(ctx->h);
        ctx->h = (remote_handle)-1;
    }
    if (ctx->rpcmem_inited && ctx->rpcmem_deinit) {
        ctx->rpcmem_deinit();
        ctx->rpcmem_inited = false;
    }
    if (ctx->dl) {
        dlclose(ctx->dl);
        ctx->dl = NULL;
    }
}

/* ---- Android sysfs power, thermal, and CDSP devfreq telemetry (best-effort) ---- */
static bool read_sysfs_i64(const char *path, int64_t *out) {
    FILE *f = fopen(path, "r");
    if (!f) return false;
    long long v = 0;
    bool ok = (fscanf(f, "%lld", &v) == 1);
    fclose(f);
    if (ok) *out = (int64_t)v;
    return ok;
}

static bool read_sysfs_str(const char *path, char *buf, size_t cap) {
    FILE *f = fopen(path, "r");
    if (!f) return false;
    bool ok = (fgets(buf, (int)cap, f) != NULL);
    fclose(f);
    if (ok) {
        size_t n = strlen(buf);
        while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r')) buf[--n] = '\0';
    }
    return ok;
}

typedef struct {
    char cdsp_cur_freq_path[512];
    char cdsp_max_freq_path[512];
    char thermal_path[512];
    char thermal_name[64];
    bool has_battery;
    bool has_cdsp_devfreq;
    bool has_thermal;
} telemetry_paths_t;

static void probe_telemetry(telemetry_paths_t *tp) {
    memset(tp, 0, sizeof(*tp));
    int64_t cur = 0, volt = 0;
    if (read_sysfs_i64("/sys/class/power_supply/battery/current_now", &cur) &&
        read_sysfs_i64("/sys/class/power_supply/battery/voltage_now", &volt)) {
        tp->has_battery = true;
    }

    DIR *d = opendir("/sys/class/devfreq");
    if (d) {
        struct dirent *de;
        while ((de = readdir(d)) != NULL) {
            if (strstr(de->d_name, "cdsp") || strstr(de->d_name, "nsp") || strstr(de->d_name, "npu")) {
                char pcur[512], pmax[512];
                int n1 = snprintf(pcur, sizeof(pcur), "/sys/class/devfreq/%s/cur_freq", de->d_name);
                int n2 = snprintf(pmax, sizeof(pmax), "/sys/class/devfreq/%s/max_freq", de->d_name);
                if (n1 < 0 || (size_t)n1 >= sizeof(pcur) || n2 < 0 || (size_t)n2 >= sizeof(pmax)) continue;
                int64_t fc = 0, fm = 0;
                if (read_sysfs_i64(pcur, &fc) && read_sysfs_i64(pmax, &fm) && fm > 0) {
                    memcpy(tp->cdsp_cur_freq_path, pcur, sizeof(tp->cdsp_cur_freq_path));
                    memcpy(tp->cdsp_max_freq_path, pmax, sizeof(tp->cdsp_max_freq_path));
                    tp->has_cdsp_devfreq = true;
                    break;
                }
            }
        }
        closedir(d);
    }

    d = opendir("/sys/class/thermal");
    if (d) {
        struct dirent *de;
        char fallback_path[512] = { 0 };
        char fallback_name[64] = { 0 };
        while ((de = readdir(d)) != NULL) {
            if (strncmp(de->d_name, "thermal_zone", 12) != 0) continue;
            char ptype[512], ptemp[512], tname[64];
            int n1 = snprintf(ptype, sizeof(ptype), "/sys/class/thermal/%s/type", de->d_name);
            int n2 = snprintf(ptemp, sizeof(ptemp), "/sys/class/thermal/%s/temp", de->d_name);
            if (n1 < 0 || (size_t)n1 >= sizeof(ptype) || n2 < 0 || (size_t)n2 >= sizeof(ptemp)) continue;
            int64_t tv = 0;
            if (!read_sysfs_str(ptype, tname, sizeof(tname)) || !read_sysfs_i64(ptemp, &tv)) continue;
            if (strstr(tname, "nsp") || strstr(tname, "cdsp") || strstr(tname, "npu") || strstr(tname, "hv")) {
                memcpy(tp->thermal_path, ptemp, sizeof(tp->thermal_path));
                memcpy(tp->thermal_name, tname, sizeof(tp->thermal_name));
                tp->has_thermal = true;
                break;
            }
            if (!fallback_path[0] && (strstr(tname, "skin") || strstr(tname, "soc") || strstr(tname, "cpu"))) {
                memcpy(fallback_path, ptemp, sizeof(fallback_path));
                memcpy(fallback_name, tname, sizeof(fallback_name));
            }
        }
        closedir(d);
        if (!tp->has_thermal && fallback_path[0]) {
            memcpy(tp->thermal_path, fallback_path, sizeof(tp->thermal_path));
            memcpy(tp->thermal_name, fallback_name, sizeof(tp->thermal_name));
            tp->has_thermal = true;
        }
    }
}

static bool sample_power_mw(const telemetry_paths_t *tp, double *out_mw) {
    if (!tp->has_battery) return false;
    int64_t cur = 0, volt = 0;
    if (!read_sysfs_i64("/sys/class/power_supply/battery/current_now", &cur) ||
        !read_sysfs_i64("/sys/class/power_supply/battery/voltage_now", &volt)) {
        return false;
    }
    double v_volts = (volt > 100000) ? ((double)volt * 1e-6) : ((double)volt * 1e-3);
    /* Samsung kernels sometimes report mA (|cur| < 10000) vs Qualcomm uA (|cur| >= 10000). */
    double abs_i = fabs((double)cur);
    double i_amps = (abs_i >= 10000.0) ? (abs_i * 1e-6) : (abs_i * 1e-3);
    *out_mw = v_volts * i_amps * 1000.0;
    return true;
}

static bool sample_cdsp_util_pct(const telemetry_paths_t *tp, double *out_pct) {
    if (!tp->has_cdsp_devfreq) return false;
    int64_t fc = 0, fm = 0;
    if (!read_sysfs_i64(tp->cdsp_cur_freq_path, &fc) || !read_sysfs_i64(tp->cdsp_max_freq_path, &fm) || fm <= 0) {
        return false;
    }
    *out_pct = 100.0 * (double)fc / (double)fm;
    return true;
}

static bool sample_temp_c(const telemetry_paths_t *tp, double *out_c) {
    if (!tp->has_thermal) return false;
    int64_t tv = 0;
    if (!read_sysfs_i64(tp->thermal_path, &tv)) return false;
    *out_c = (tv > 1000) ? ((double)tv * 1e-3) : (double)tv;
    return true;
}

/* ---- Deterministic PRNG & realistic ptq1_0 plane-1 weight generator ---- */
static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static uint32_t rng_u32(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1DULL) >> 32);
}

static float rng_uniform(void) {
    return (float)(rng_u32() & 0xFFFFFFU) * (1.0f / 16777216.0f);
}

/* Pseudo-Gaussian ~ N(0, 1) via Irwin-Hall (sum of 12 uniforms - 6). */
static float rng_normal(void) {
    float s = -6.0f;
    for (int i = 0; i < 12; i++) s += rng_uniform();
    return s;
}

/*
 * Generate real ts_ptq1_0 plane-1 blocks matching measured ckpt_2p_ref.pt statistics:
 *   zero share = 50.7% (mean 63.1 non-zeros per 128), symmetric {-1, +1},
 *   per-128 FP16 scale d in [0.02, 0.12].
 */
static void generate_ptq1_expert(uint8_t *ptq1_out, uint32_t N, uint32_t K, uint64_t seed) {
    g_rng = seed;
    uint32_t n_kblk = K / HLB_PTQ1_QK;
    for (uint32_t n = 0U; n < N; n++) {
        for (uint32_t kb = 0U; kb < n_kblk; kb++) {
            int8_t trits[128];
            for (uint32_t k = 0U; k < 128U; k++) {
                float u = rng_uniform();
                if (u < 0.2465f) trits[k] = -1;
                else if (u < 0.4930f) trits[k] = 1;
                else trits[k] = 0;
            }
            float d = 0.02f + 0.10f * rng_uniform();
            uint16_t d_fp16 = hlb_f32_to_fp16(d);
            hlb_encode_ptq1_block(
                trits,
                d_fp16,
                ptq1_out + ((size_t)n * n_kblk + kb) * HLB_PTQ1_BLOCK_BYTES
            );
        }
    }
}

static bool load_ptq1_file(const char *path, uint8_t *ptq1_out, size_t need_bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open %s: %s\n", path, strerror(errno));
        return false;
    }
    size_t got = fread(ptq1_out, 1U, need_bytes, f);
    fclose(f);
    if (got != need_bytes) {
        fprintf(stderr, "ERROR: %s too short (%zu < %zu bytes)\n", path, got, need_bytes);
        return false;
    }
    return true;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static double median_double(double *vals, int n) {
    qsort(vals, (size_t)n, sizeof(double), cmp_double);
    if (n & 1) return vals[n / 2];
    return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

static void compute_error(const uint16_t *C_fp16, const float *C_ref, size_t count, double *out_rel_l2, double *out_max_abs) {
    double sq_err = 0.0, sq_ref = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0U; i < count; i++) {
        double got = (double)hlb_fp16_to_f32(C_fp16[i]);
        double ref = (double)C_ref[i];
        double diff = got - ref;
        sq_err += diff * diff;
        sq_ref += ref * ref;
        double ad = fabs(diff);
        if (ad > max_abs) max_abs = ad;
    }
    *out_rel_l2 = sqrt(sq_err) / (sqrt(sq_ref) + 1e-12);
    *out_max_abs = max_abs;
}

static int invoke_method(
    dsp_ctx_t *ctx,
    uint32_t method_id,
    const uint16_t *A_fp16,
    const uint8_t *B_buf,
    size_t B_bytes,
    uint16_t *C_fp16,
    uint32_t M,
    uint32_t K,
    uint32_t N,
    int iters,
    uint64_t *out_pcyc
) {
    *out_pcyc = 0ULL;
    if (ctx->cpu_sim) {
        double t0 = now_us();
        for (int it = 0; it < iters; it++) {
            switch (method_id) {
                case HLB_METHOD_BENCH_Q4_HMX:
                    /* Exact FP16 simulation matching HMX Q4 dequant (same ternary values) */
                case HLB_METHOD_BENCH_VLUT32_FP16:
                    if (method_id == HLB_METHOD_BENCH_Q4_HMX) {
                        if (K == 0U || K > 2048U || (K % HLB_K_TILE) != 0U || (N & 63U) != 0U) return -1;
                        /* Reconstruct directly from Q4 crouton to test Q4 packing in --cpu-sim too */
                        uint32_t n_ntiles = N / 64U;
                        uint32_t n_ktiles = K / HLB_K_TILE;
                        for (uint32_t ni = 0U; ni < n_ntiles; ni++) {
                            float w_tile[64][2048];
                            for (uint32_t kti = 0U; kti < n_ktiles; kti++) {
                                const uint8_t *tile = B_buf + ((size_t)ni * n_ktiles + kti) * HLB_Q4_TILE_BYTES;
                                for (uint32_t h = 0U; h < 2U; h++) {
                                    for (uint32_t g = 0U; g < 8U; g++) {
                                        const uint8_t *grp = tile + (size_t)(h * 8U + g) * 1280U;
                                        uint16_t sc[64], bi[64];
                                        memcpy(sc, grp, 128U);
                                        memcpy(bi, grp + 128U, 128U);
                                        uint32_t kbase = kti * HLB_K_TILE + g * 64U;
                                        for (uint32_t q = 0U; q < 8U; q++) {
                                            const uint8_t *vec = grp + 256U + (size_t)q * 128U;
                                            for (uint32_t c = 0U; c < 32U; c++) {
                                                float sf = hlb_fp16_to_f32(sc[2U * c]);
                                                float bf = hlb_fp16_to_f32(bi[2U * c]);
                                                uint8_t b0e = vec[2U * c + 0U];
                                                uint8_t b0o = vec[2U * c + 1U];
                                                uint8_t b1e = vec[64U + 2U * c + 0U];
                                                uint8_t b1o = vec[64U + 2U * c + 1U];
                                                uint8_t qs[8] = {
                                                    (uint8_t)(b0e & 0x0FU), (uint8_t)(b0o & 0x0FU),
                                                    (uint8_t)(b1e & 0x0FU), (uint8_t)(b1o & 0x0FU),
                                                    (uint8_t)(b0e >> 4),    (uint8_t)(b0o >> 4),
                                                    (uint8_t)(b1e >> 4),    (uint8_t)(b1o >> 4),
                                                };
                                                for (uint32_t i = 0U; i < 8U; i++) {
                                                    uint16_t wh = hlb_f32_to_fp16((float)qs[i] * sf + bf);
                                                    w_tile[h * 32U + c][kbase + q * 8U + i] = hlb_fp16_to_f32(wh);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            for (uint32_t m = 0U; m < M; m++) {
                                float a_f32[2048];
                                const uint16_t *arow = A_fp16 + (size_t)m * K;
                                for (uint32_t k = 0U; k < K; k++) a_f32[k] = hlb_fp16_to_f32(arow[k]);
                                uint16_t *crow = C_fp16 + (size_t)m * N + ni * 64U;
                                for (uint32_t c = 0U; c < 64U; c++) {
                                    float acc = 0.0f;
                                    for (uint32_t k = 0U; k < K; k++) {
                                        acc += a_f32[k] * w_tile[c][k];
                                    }
                                    crow[c] = hlb_f32_to_fp16(acc);
                                }
                            }
                        }
                    } else {
                        hlb_sim_vlut32_fp16_hmx(A_fp16, B_buf, C_fp16, M, K, N);
                    }
                    break;
                case HLB_METHOD_BENCH_VLUT32_INT8:
                    hlb_sim_vlut32_int8_vrmpy(A_fp16, B_buf, C_fp16, M, K, N);
                    break;
                case HLB_METHOD_BENCH_HVX_LUT_GEMV:
                    hlb_sim_hvx_lut_gemv(A_fp16, B_buf, C_fp16, M, K, N, NULL);
                    break;
                default:
                    return -1;
            }
        }
        double dt = now_us() - t0;
        *out_pcyc = (uint64_t)(dt * 1000.0);
        return 0;
    }

    uint32_t primIn[7];
    primIn[0] = M * K;
    primIn[1] = (uint32_t)B_bytes;
    primIn[2] = M * N;
    primIn[3] = M;
    primIn[4] = K;
    primIn[5] = N;
    primIn[6] = (uint32_t)iters;

    uint32_t primOut[2] = { 0U, 0U };
    remote_arg pra[5];
    memset(pra, 0, sizeof(pra));
    pra[0].buf.pv = primIn;
    pra[0].buf.nLen = sizeof(primIn);
    pra[1].buf.pv = (void *)A_fp16;
    pra[1].buf.nLen = (size_t)M * (size_t)K * sizeof(uint16_t);
    pra[2].buf.pv = (void *)B_buf;
    pra[2].buf.nLen = B_bytes;
    pra[3].buf.pv = primOut;
    pra[3].buf.nLen = sizeof(primOut);
    pra[4].buf.pv = C_fp16;
    pra[4].buf.nLen = (size_t)M * (size_t)N * sizeof(uint16_t);

    int rc = ctx->handle_invoke(ctx->h, REMOTE_SCALARS_MAKEX(0, method_id, 3, 2, 0, 0), pra);
    if (rc == 0) {
        *out_pcyc = ((uint64_t)primOut[1] << 32) | (uint64_t)primOut[0];
    }
    return rc;
}

typedef struct {
    const char *name;
    uint32_t N;
    uint32_t K;
    const char *ptq1_path;
} shape_spec_t;

typedef struct {
    const char *name;
    uint32_t method_id;
} method_spec_t;

typedef struct {
    double dsp_us;
    double wall_us;
    double rel_l2;
    bool ok;
} result_cell_t;

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s [options]\n"
            "Options:\n"
            "  --cpu-sim               Run host C simulator instead of Hexagon FastRPC\n"
            "  --quick                 Fewer repeats and no sustained power burst\n"
            "  --power-ms <ms>         Sustained burst duration per (method, M) for power/util sampling (default 0; phone script passes 1500)\n"
            "  --cold-mb <mb>          Target weight-bank footprint in MiB to defeat CDSP L2/SLC residency across iters (default 24; 0 = single-slot L2-hot)\n"
            "  --hot                   Alias for --cold-mb 0 (single weight buffer reused across iters)\n"
            "  --ptq1-gate-up <path>   Optional raw ptq1_0 file for gate_up (1024x2048, 458752 B)\n"
            "  --ptq1-down <path>      Optional raw ptq1_0 file for down (2048x512, 229376 B)\n"
            "  -h, --help              Show this help\n",
            prog);
}

static uint8_t *alloc_weight_bank(
    dsp_ctx_t *ctx,
    const uint8_t *slot0_src,
    size_t slot_bytes,
    int cold_mb,
    uint32_t *out_slots,
    size_t *out_total_bytes
) {
    uint32_t want_slots = 1U;
    if (!ctx->cpu_sim && cold_mb > 0 && slot_bytes > 0U) {
        size_t target = (size_t)cold_mb * 1024U * 1024U;
        size_t s = (target + slot_bytes - 1U) / slot_bytes;
        if (s < 2U) s = 2U;
        if (s > 64U) s = 64U;
        want_slots = (uint32_t)s;
    }
    uint8_t *bank = NULL;
    while (want_slots >= 1U) {
        size_t total = (size_t)want_slots * slot_bytes;
        if (total <= 0x7FFFFFFFU) {
            bank = (uint8_t *)buf_alloc(ctx, total);
            if (bank) {
                for (uint32_t i = 0U; i < want_slots; i++) {
                    memcpy(bank + (size_t)i * slot_bytes, slot0_src, slot_bytes);
                }
                *out_slots = want_slots;
                *out_total_bytes = total;
                return bank;
            }
        }
        if (want_slots == 1U) break;
        want_slots >>= 1;
        if (want_slots < 1U) want_slots = 1U;
    }
    *out_slots = 0U;
    *out_total_bytes = 0U;
    return NULL;
}

int main(int argc, char **argv) {
    bool cpu_sim = false;
    bool quick = false;
    int power_ms = 0;
    int cold_mb = 24;
    const char *ptq1_gu_path = NULL;
    const char *ptq1_dn_path = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--cpu-sim") == 0) {
            cpu_sim = true;
        } else if (strcmp(argv[i], "--quick") == 0) {
            quick = true;
        } else if (strcmp(argv[i], "--power-ms") == 0 && i + 1 < argc) {
            power_ms = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--cold-mb") == 0 && i + 1 < argc) {
            cold_mb = atoi(argv[++i]);
            if (cold_mb < 0) cold_mb = 0;
        } else if (strcmp(argv[i], "--hot") == 0) {
            cold_mb = 0;
        } else if (strcmp(argv[i], "--ptq1-gate-up") == 0 && i + 1 < argc) {
            ptq1_gu_path = argv[++i];
        } else if (strcmp(argv[i], "--ptq1-down") == 0 && i + 1 < argc) {
            ptq1_dn_path = argv[++i];
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            usage(argv[0]);
            return 2;
        }
    }

    telemetry_paths_t tp;
    probe_telemetry(&tp);

    dsp_ctx_t ctx;
    if (dsp_open(&ctx, cpu_sim) != 0) {
        return 1;
    }

    printf("HLB_SESSION mode=%s cache=%s cold_mb=%d lock_api=%d vtcm_mb=%.1f hvx_threads=%d selftest=0x%02x (%s) "
           "telemetry_batt=%d telemetry_cdsp_devfreq=%d telemetry_thermal=%s\n",
           cpu_sim ? "cpu_sim" : "hexagon_cdsp",
           (!cpu_sim && cold_mb > 0) ? "cold_bank" : "single_slot",
           cpu_sim ? 0 : cold_mb,
           ctx.lock_api,
           (double)ctx.vtcm_bytes / (1024.0 * 1024.0),
           ctx.n_workers + 1,
           ctx.selftest_mask,
           (ctx.selftest_mask == (int)HLB_SELFTEST_ALL_MASK) ? "PASS" : "PARTIAL",
           tp.has_battery ? 1 : 0,
           tp.has_cdsp_devfreq ? 1 : 0,
           tp.has_thermal ? tp.thermal_name : "none");
    if (ctx.selftest_mask != (int)HLB_SELFTEST_ALL_MASK) {
        fprintf(stderr, "WARN: DSP selftest_mask=0x%02x (expected 0x%02x): "
                "vlut32=%d vshuff_i16=%d fp16_vmux=%d sf_to_hf=%d vrmpy=%d upcycle=%d\n",
                ctx.selftest_mask, HLB_SELFTEST_ALL_MASK,
                (ctx.selftest_mask & HLB_SELFTEST_VLUT32) ? 1 : 0,
                (ctx.selftest_mask & HLB_SELFTEST_VSHUFF_I16) ? 1 : 0,
                (ctx.selftest_mask & HLB_SELFTEST_FP16_VMUX) ? 1 : 0,
                (ctx.selftest_mask & HLB_SELFTEST_SF_TO_HF) ? 1 : 0,
                (ctx.selftest_mask & HLB_SELFTEST_VRMPY) ? 1 : 0,
                (ctx.selftest_mask & HLB_SELFTEST_UPCYCLE) ? 1 : 0);
    }
    printf("HLB_INT16_BOUND act_sym_max=%d k_blk_ptq1=%u max_abs_acc_128=%u general_k_bound=%u max_abs_acc_256=%u int16_max=32767\n",
           HLB_INT16_ACT_MAX, HLB_PTQ1_QK, HLB_PTQ1_QK * HLB_INT16_ACT_MAX,
           HLB_INT16_K_BOUND, HLB_INT16_K_BOUND * HLB_INT16_ACT_MAX);
    fflush(stdout);

    const shape_spec_t shapes[2] = {
        { "gate_up_1024x2048", 1024U, 2048U, ptq1_gu_path },
        { "down_2048x512",     2048U,  512U, ptq1_dn_path },
    };
    const method_spec_t methods[4] = {
        { "a_q4_hmx",             HLB_METHOD_BENCH_Q4_HMX },
        { "b_vlut32_fp16_hmx",    HLB_METHOD_BENCH_VLUT32_FP16 },
        { "b2_vlut32_int8_vrmpy", HLB_METHOD_BENCH_VLUT32_INT8 },
        { "c_hvx_lut_gemv",       HLB_METHOD_BENCH_HVX_LUT_GEMV },
    };
    const uint32_t M_list[5] = { 1U, 2U, 16U, 64U, 256U };

    uint16_t *A_fp16 = (uint16_t *)buf_alloc(&ctx, 256U * 2048U * sizeof(uint16_t));
    uint16_t *C_fp16 = (uint16_t *)buf_alloc(&ctx, 256U * 2048U * sizeof(uint16_t));
    float *C_ref     = (float *)malloc(256U * 2048U * sizeof(float));
    if (!A_fp16 || !C_fp16 || !C_ref) {
        fprintf(stderr, "ERROR: failed to allocate A/C buffers\n");
        dsp_close(&ctx);
        return 1;
    }

    /* Deterministic realistic post-RMSNorm/post-H512 activations (sigma ~= 0.8) */
    g_rng = 0xD1B54A32D192ED03ULL;
    for (size_t i = 0U; i < 256U * 2048U; i++) {
        A_fp16[i] = hlb_f32_to_fp16(0.8f * rng_normal());
    }

    result_cell_t summary[2][4][5];
    memset(summary, 0, sizeof(summary));

    for (int si = 0; si < 2; si++) {
        const uint32_t N = shapes[si].N;
        const uint32_t K = shapes[si].K;
        const uint32_t n_kblk = K / HLB_PTQ1_QK;
        const size_t ptq1_bytes = (size_t)N * n_kblk * HLB_PTQ1_BLOCK_BYTES;

        uint8_t *ptq1 = (uint8_t *)malloc(ptq1_bytes);
        int8_t *trits = (int8_t *)malloc((size_t)N * K);
        uint16_t *scales = (uint16_t *)malloc((size_t)N * n_kblk * sizeof(uint16_t));

        size_t sz_q4   = hlb_q4_bytes(N, K);
        size_t sz_t3f  = hlb_t3_fp16_bytes(N, K);
        size_t sz_t3i  = hlb_t3_int8_bytes(N, K);
        size_t sz_lut  = hlb_lut_gemv_bytes(N, K);

        uint8_t *B_q4  = (uint8_t *)malloc(sz_q4);
        uint8_t *B_t3f = (uint8_t *)malloc(sz_t3f);
        uint8_t *B_t3i = (uint8_t *)malloc(sz_t3i);
        uint8_t *B_lut = (uint8_t *)malloc(sz_lut);

        if (!ptq1 || !trits || !scales || !B_q4 || !B_t3f || !B_t3i || !B_lut) {
            fprintf(stderr, "ERROR: weight allocation failed for %s\n", shapes[si].name);
            free(B_q4); free(B_t3f); free(B_t3i); free(B_lut);
            free(ptq1); free(trits); free(scales);
            free(C_ref); buf_free(&ctx, A_fp16); buf_free(&ctx, C_fp16);
            dsp_close(&ctx);
            return 1;
        }

        if (shapes[si].ptq1_path) {
            if (!load_ptq1_file(shapes[si].ptq1_path, ptq1, ptq1_bytes)) {
                free(B_q4); free(B_t3f); free(B_t3i); free(B_lut);
                free(ptq1); free(trits); free(scales);
                free(C_ref); buf_free(&ctx, A_fp16); buf_free(&ctx, C_fp16);
                dsp_close(&ctx);
                return 1;
            }
        } else {
            generate_ptq1_expert(ptq1, N, K, 0x123456789ABCDEF0ULL + (uint64_t)si * 0x10001ULL);
        }
        hlb_decode_ptq1_matrix(ptq1, N, K, trits, scales);

        hlb_pack_q4_from_ptq1(trits, scales, N, K, B_q4);
        hlb_pack_t3_fp16_from_ptq1(trits, scales, N, K, B_t3f);
        hlb_pack_t3_int8_from_ptq1(trits, scales, N, K, B_t3i);
        hlb_pack_lut_gemv_from_ptq1(trits, scales, N, K, B_lut);

        /* Compute CPU FP32 reference once for max M=256 (prefix rows match M=1,2,16,64). */
        hlb_cpu_fp32_ref(A_fp16, trits, scales, C_ref, 256U, K, N);

        printf("HLB_SHAPE name=%s N=%u K=%u ptq1_kb=%.1f q4_kb=%.1f t3_fp16_kb=%.1f t3_int8_kb=%.1f lut_gemv_kb=%.1f\n",
               shapes[si].name, N, K,
               (double)ptq1_bytes / 1024.0,
               (double)sz_q4 / 1024.0,
               (double)sz_t3f / 1024.0,
               (double)sz_t3i / 1024.0,
               (double)sz_lut / 1024.0);
        fflush(stdout);

        const uint8_t *B_ptrs[4] = { B_q4, B_t3f, B_t3i, B_lut };
        const size_t   B_szs[4]  = { sz_q4, sz_t3f, sz_t3i, sz_lut };

        for (int mi = 0; mi < 4; mi++) {
            uint32_t bank_slots = 0U;
            size_t bank_bytes = 0U;
            uint8_t *B_bank = alloc_weight_bank(&ctx, B_ptrs[mi], B_szs[mi], cold_mb, &bank_slots, &bank_bytes);
            if (!B_bank) {
                fprintf(stderr, "ERROR: rpcmem bank allocation failed for %s/%s\n", shapes[si].name, methods[mi].name);
                continue;
            }

            for (int m_idx = 0; m_idx < 5; m_idx++) {
                uint32_t M = M_list[m_idx];
                int n_in = (M <= 2U) ? 40 : ((M <= 16U) ? 24 : ((M <= 64U) ? 12 : 6));
                int reps = quick ? 3 : 7;
                if (cpu_sim) {
                    n_in = 1;
                    reps = 1;
                }

                /* Poison C_fp16 with FP16 NaN (0x7E00) so stale outputs from prior methods can never mask missing writes. */
                for (size_t ci = 0U; ci < (size_t)M * (size_t)N; ci++) {
                    C_fp16[ci] = 0x7E00U;
                }

                /* Warmup (skipped in cpu_sim where timing is illustrative only) */
                int rc = 0;
                uint64_t pcyc_w = 0;
                if (!cpu_sim) {
                    rc = invoke_method(&ctx, methods[mi].method_id, A_fp16, B_bank, bank_bytes, C_fp16, M, K, N, 1, &pcyc_w);
                    if (rc != 0) {
                        printf("BENCH shape=%s method=%s M=%u status=ERR_0x%x\n",
                               shapes[si].name, methods[mi].name, M, rc);
                        fflush(stdout);
                        continue;
                    }
                    (void)invoke_method(&ctx, methods[mi].method_id, A_fp16, B_bank, bank_bytes, C_fp16, M, K, N, 2, &pcyc_w);
                }

                double wall1_samples[7];
                double wallN_samples[7];
                double pcyc_samples[7];

                for (int r = 0; r < reps; r++) {
                    uint64_t p1 = 0, pN = 0;
                    double t0 = now_us();
                    rc = invoke_method(&ctx, methods[mi].method_id, A_fp16, B_bank, bank_bytes, C_fp16, M, K, N, 1, &p1);
                    double t1 = now_us();
                    if (rc != 0) break;
                    wall1_samples[r] = t1 - t0;

                    if (n_in > 1) {
                        double t2 = now_us();
                        rc = invoke_method(&ctx, methods[mi].method_id, A_fp16, B_bank, bank_bytes, C_fp16, M, K, N, n_in, &pN);
                        double t3 = now_us();
                        if (rc != 0) break;
                        wallN_samples[r] = t3 - t2;
                        pcyc_samples[r] = (pN > p1) ? ((double)(pN - p1) / (double)(n_in - 1)) : ((double)pN / (double)n_in);
                    } else {
                        wallN_samples[r] = wall1_samples[r];
                        pcyc_samples[r] = (double)p1;
                    }
                }
                if (rc != 0) {
                    printf("BENCH shape=%s method=%s M=%u status=ERR_0x%x\n",
                           shapes[si].name, methods[mi].name, M, rc);
                    fflush(stdout);
                    continue;
                }

                double wall1_us = median_double(wall1_samples, reps);
                double wallN_us = median_double(wallN_samples, reps);
                double pcyc_call = median_double(pcyc_samples, reps);

                double dsp_us;
                if (n_in > 1 && wallN_us > wall1_us) {
                    dsp_us = (wallN_us - wall1_us) / (double)(n_in - 1);
                } else {
                    dsp_us = wallN_us / (double)n_in;
                }
                double rpc_us = (wall1_us > dsp_us) ? (wall1_us - dsp_us) : 0.0;
                double eff_mhz = (dsp_us > 1e-6) ? (pcyc_call / dsp_us) : 0.0;
                double gops = (dsp_us > 1e-6) ? ((2.0 * (double)M * (double)K * (double)N) / (dsp_us * 1e3)) : 0.0;
                double bw_gbs = (dsp_us > 1e-6) ? ((double)B_szs[mi] / (dsp_us * 1e3)) : 0.0;

                double rel_l2 = 0.0, max_abs = 0.0;
                compute_error(C_fp16, C_ref, (size_t)M * (size_t)N, &rel_l2, &max_abs);

                /* Optional sustained burst for power, CDSP devfreq util, and thermal sampling */
                double pwr_sum = 0.0, util_sum = 0.0, temp_last = 0.0;
                int pwr_n = 0, util_n = 0;
                bool has_temp = false;
                if (power_ms > 0 && !cpu_sim) {
                    double burst_end = now_us() + (double)power_ms * 1000.0;
                    int burst_iters = (dsp_us > 50.0) ? (int)(40000.0 / dsp_us) : 200;
                    if (burst_iters < 4) burst_iters = 4;
                    if (burst_iters > 500) burst_iters = 500;
                    while (now_us() < burst_end) {
                        uint64_t pb = 0;
                        if (invoke_method(&ctx, methods[mi].method_id, A_fp16, B_bank, bank_bytes, C_fp16, M, K, N, burst_iters, &pb) != 0) break;
                        double pw = 0.0, ut = 0.0, tc = 0.0;
                        if (sample_power_mw(&tp, &pw)) { pwr_sum += pw; pwr_n++; }
                        if (sample_cdsp_util_pct(&tp, &ut)) { util_sum += ut; util_n++; }
                        if (sample_temp_c(&tp, &tc)) { temp_last = tc; has_temp = true; }
                    }
                } else {
                    double pw = 0.0, ut = 0.0, tc = 0.0;
                    if (sample_power_mw(&tp, &pw)) { pwr_sum = pw; pwr_n = 1; }
                    if (sample_cdsp_util_pct(&tp, &ut)) { util_sum = ut; util_n = 1; }
                    if (sample_temp_c(&tp, &tc)) { temp_last = tc; has_temp = true; }
                }

                char util_str[32], pwr_str[32], temp_str[32];
                if (util_n > 0) snprintf(util_str, sizeof(util_str), "%.1f%%", util_sum / (double)util_n);
                else            snprintf(util_str, sizeof(util_str), "n/a");
                if (pwr_n > 0)  snprintf(pwr_str, sizeof(pwr_str), "%.0f", pwr_sum / (double)pwr_n);
                else            snprintf(pwr_str, sizeof(pwr_str), "n/a");
                if (has_temp)   snprintf(temp_str, sizeof(temp_str), "%.1f", temp_last);
                else            snprintf(temp_str, sizeof(temp_str), "n/a");

                printf("BENCH shape=%s method=%s M=%u dsp_us=%.2f wall_us=%.2f rpc_us=%.2f "
                       "pcyc=%.0f eff_mhz=%.0f gops=%.1f bw_gbs=%.2f rel_l2=%.5f max_abs=%.4f "
                       "cdsp_util=%s power_mw=%s temp_c=%s slots=%u\n",
                       shapes[si].name, methods[mi].name, M,
                       dsp_us, wall1_us, rpc_us,
                       pcyc_call, eff_mhz, gops, bw_gbs,
                       rel_l2, max_abs,
                       util_str, pwr_str, temp_str, bank_slots);
                fflush(stdout);

                summary[si][mi][m_idx].dsp_us = dsp_us;
                summary[si][mi][m_idx].wall_us = wall1_us;
                summary[si][mi][m_idx].rel_l2 = rel_l2;
                summary[si][mi][m_idx].ok = true;
            }
            buf_free(&ctx, B_bank);
        }

        free(B_q4);
        free(B_t3f);
        free(B_t3i);
        free(B_lut);
        free(ptq1);
        free(trits);
        free(scales);
    }

    printf("\nHLB_SPEEDUP_VS_Q4_HMX (dsp_us ratio: >1.0x means faster than a_q4_hmx)\n");
    for (int si = 0; si < 2; si++) {
        for (int m_idx = 0; m_idx < 5; m_idx++) {
            double base = summary[si][0][m_idx].ok ? summary[si][0][m_idx].dsp_us : 0.0;
            if (base <= 0.0) continue;
            printf("SPEEDUP shape=%s M=%3u a_q4_us=%7.2f b_vlut32_fp16=%.2fx b2_vlut32_int8=%.2fx c_hvx_lut_gemv=%.2fx\n",
                   shapes[si].name, M_list[m_idx], base,
                   (summary[si][1][m_idx].ok && summary[si][1][m_idx].dsp_us > 0.0) ? (base / summary[si][1][m_idx].dsp_us) : 0.0,
                   (summary[si][2][m_idx].ok && summary[si][2][m_idx].dsp_us > 0.0) ? (base / summary[si][2][m_idx].dsp_us) : 0.0,
                   (summary[si][3][m_idx].ok && summary[si][3][m_idx].dsp_us > 0.0) ? (base / summary[si][3][m_idx].dsp_us) : 0.0);
        }
    }

    free(C_ref);
    buf_free(&ctx, A_fp16);
    buf_free(&ctx, C_fp16);
    dsp_close(&ctx);
    return 0;
}
