/*
 * ARM64 host harness for standalone Hexagon v81 HVX Gated DeltaNet probe.
 * Measures 1 full Qwen4 GDN layer (KH=16, VH=32, D_head=128) at M=128, 256, 512 tokens
 * and verifies FP32 accuracy against an exact CPU reference.
 */

#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef uint32_t remote_handle;
typedef struct { void *pv; size_t nLen; } remote_buf;
typedef union { remote_buf buf; uint32_t h; } remote_arg;

struct remote_rpc_control_unsigned_module { int domain; int enable; };

#define CDSP_DOMAIN_ID 3
#define DSPRPC_CONTROL_UNSIGNED_MODULE 2
#define RPCMEM_HEAP_ID_SYSTEM 25
#define RPCMEM_DEFAULT_FLAGS 1

#define REMOTE_SCALARS_MAKEX(attr, method, in, out, oin, oout) \
    ((((uint32_t)(attr)   & 0x7u)  << 29) | \
     (((uint32_t)(method) & 0x1Fu) << 24) | \
     (((uint32_t)(in)     & 0xFFu) << 16) | \
     (((uint32_t)(out)    & 0xFFu) << 8)  | \
     (((uint32_t)(oin)    & 0xFu)  << 4)  | \
     (((uint32_t)(oout)   & 0xFu)))

typedef int (*fn_sess_ctrl)(uint32_t, void *, uint32_t);
typedef int (*fn_open)(const char *, remote_handle *);
typedef int (*fn_invoke)(remote_handle, uint32_t, remote_arg *);
typedef int (*fn_close)(remote_handle);
typedef void (*fn_rpcmem_init)(void);
typedef void *(*fn_rpcmem_alloc)(int, uint32_t, int);
typedef void (*fn_rpcmem_free)(void *);

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static uint32_t rng_state = 0x12345678u;
static float rand_f32(float lo, float hi) {
    rng_state = rng_state * 1664525u + 1013904223u;
    float u = (float)(rng_state >> 8) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}

static void cpu_ref_gdn(
    const float *q, const float *k, const float *v,
    const float *gate, const float *beta,
    float *state, float *out,
    int M, int KH, int VH, int do_exp, float scale
) {
    const int SV = 128;
    for (int h = 0; h < VH; h++) {
        int kh = (VH == KH) ? h : (h >> 1);
        float *s = state + (size_t)h * SV * SV;
        for (int t = 0; t < M; t++) {
            const float *qt = q + ((size_t)t * KH + kh) * SV;
            const float *kt = k + ((size_t)t * KH + kh) * SV;
            const float *vt = v + ((size_t)t * VH + h) * SV;
            float *ot       = out + ((size_t)t * VH + h) * SV;
            float g = gate[(size_t)t * VH + h];
            if (do_exp) g = expf(g);
            float b = beta[(size_t)t * VH + h];
            for (int j = 0; j < SV; j++) {
                float *row = s + (size_t)j * SV;
                float dot_k = 0.0f;
                for (int i = 0; i < SV; i++) {
                    row[i] *= g;
                    dot_k += row[i] * kt[i];
                }
                float db = (vt[j] - dot_k) * b;
                float dot_q = 0.0f;
                for (int i = 0; i < SV; i++) {
                    row[i] += kt[i] * db;
                    dot_q += row[i] * qt[i];
                }
                ot[j] = dot_q * scale;
            }
        }
    }
}

int main(int argc, char **argv) {
    int do_exp = (argc > 1) ? atoi(argv[1]) : 1;
    void *dl = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!dl) dl = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
    if (!dl) { fprintf(stderr, "dlopen libcdsprpc.so failed\n"); return 1; }

    fn_sess_ctrl p_ctrl   = (fn_sess_ctrl)dlsym(dl, "remote_session_control");
    fn_open      p_open   = (fn_open)dlsym(dl, "remote_handle_open");
    fn_invoke    p_invoke = (fn_invoke)dlsym(dl, "remote_handle_invoke");
    fn_close     p_close  = (fn_close)dlsym(dl, "remote_handle_close");
    fn_rpcmem_init  p_rinit  = (fn_rpcmem_init)dlsym(dl, "rpcmem_init");
    fn_rpcmem_alloc p_ralloc = (fn_rpcmem_alloc)dlsym(dl, "rpcmem_alloc");
    fn_rpcmem_free  p_rfree  = (fn_rpcmem_free)dlsym(dl, "rpcmem_free");
    p_rinit();

    struct remote_rpc_control_unsigned_module req = { CDSP_DOMAIN_ID, 1 };
    p_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE, &req, sizeof(req));

    remote_handle h = (remote_handle)-1;
    int rc = p_open("file:///libgdn_probe_skel.so?gdn_probe_skel_invoke&_modver=1.0&_dom=cdsp", &h);
    if (rc != 0) rc = p_open("gdn_probe", &h);
    if (rc != 0) { fprintf(stderr, "remote_handle_open failed rc=0x%x\n", rc); return 2; }

    int vtcm_bytes = 0;
    remote_arg pra0[1] = {0};
    pra0[0].buf.pv = &vtcm_bytes;
    pra0[0].buf.nLen = sizeof(vtcm_bytes);
    rc = p_invoke(h, REMOTE_SCALARS_MAKEX(0, 0, 0, 1, 0, 0), pra0);
    if (rc != 0) { fprintf(stderr, "open_session failed rc=0x%x\n", rc); return 3; }
    printf("GDN_HVX_PROBE vtcm=%d KB do_exp=%d (MIT llama.cpp 8-row HVX kernel, 4 threads)\n", vtcm_bytes / 1024, do_exp);

    const int KH = 16, VH = 32, SV = 128, MAX_M = 512;
    const float scale = 1.0f / sqrtf((float)SV);

    float *q     = (float *)p_ralloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, MAX_M * KH * SV * 4);
    float *k     = (float *)p_ralloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, MAX_M * KH * SV * 4);
    float *v     = (float *)p_ralloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, MAX_M * VH * SV * 4);
    float *gate  = (float *)p_ralloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, MAX_M * VH * 4);
    float *beta  = (float *)p_ralloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, MAX_M * VH * 4);
    float *state = (float *)p_ralloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, VH * SV * SV * 4);
    float *out   = (float *)p_ralloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, MAX_M * VH * SV * 4);

    float *ref_state = (float *)malloc((size_t)VH * SV * SV * 4);
    float *ref_out   = (float *)malloc((size_t)MAX_M * VH * SV * 4);
    float *init_state = (float *)malloc((size_t)VH * SV * SV * 4);

    for (int i = 0; i < MAX_M * KH * SV; i++) { q[i] = rand_f32(-0.15f, 0.15f); k[i] = rand_f32(-0.15f, 0.15f); }
    for (int i = 0; i < MAX_M * VH * SV; i++) v[i] = rand_f32(-0.5f, 0.5f);
    for (int i = 0; i < MAX_M * VH; i++) {
        gate[i] = do_exp ? rand_f32(-0.2f, -0.01f) : rand_f32(0.82f, 0.99f);
        beta[i] = rand_f32(0.05f, 0.5f);
    }
    for (int i = 0; i < VH * SV * SV; i++) init_state[i] = rand_f32(-0.05f, 0.05f);

    const int ms[3] = { 128, 256, 512 };
    for (int mi = 0; mi < 3; mi++) {
        int M = ms[mi];
        memcpy(state, init_state, (size_t)VH * SV * SV * 4);
        memcpy(ref_state, init_state, (size_t)VH * SV * SV * 4);

        uint32_t primIn[12];
        primIn[0] = (uint32_t)(M * KH * SV);
        primIn[1] = (uint32_t)(M * KH * SV);
        primIn[2] = (uint32_t)(M * VH * SV);
        primIn[3] = (uint32_t)(M * VH);
        primIn[4] = (uint32_t)(M * VH);
        primIn[5] = (uint32_t)(VH * SV * SV);
        primIn[6] = (uint32_t)(M * VH * SV);
        primIn[7] = (uint32_t)M;
        primIn[8] = (uint32_t)KH;
        primIn[9] = (uint32_t)VH;
        primIn[10] = (uint32_t)do_exp;
        memcpy(&primIn[11], &scale, 4);

        remote_arg pra[8];
        memset(pra, 0, sizeof(pra));
        pra[0].buf.pv = primIn; pra[0].buf.nLen = sizeof(primIn);
        pra[1].buf.pv = q;      pra[1].buf.nLen = (size_t)M * KH * SV * 4;
        pra[2].buf.pv = k;      pra[2].buf.nLen = (size_t)M * KH * SV * 4;
        pra[3].buf.pv = v;      pra[3].buf.nLen = (size_t)M * VH * SV * 4;
        pra[4].buf.pv = gate;   pra[4].buf.nLen = (size_t)M * VH * 4;
        pra[5].buf.pv = beta;   pra[5].buf.nLen = (size_t)M * VH * 4;
        pra[6].buf.pv = state;  pra[6].buf.nLen = (size_t)VH * SV * SV * 4;
        pra[7].buf.pv = out;    pra[7].buf.nLen = (size_t)M * VH * SV * 4;

        /* Accuracy check */
        rc = p_invoke(h, REMOTE_SCALARS_MAKEX(0, 1, 6, 2, 0, 0), pra);
        if (rc != 0) { fprintf(stderr, "run_gdn_f32 failed M=%d rc=0x%x\n", M, rc); return 4; }
        cpu_ref_gdn(q, k, v, gate, beta, ref_state, ref_out, M, KH, VH, do_exp, scale);

        double max_abs = 0.0, sum_err2 = 0.0, sum_ref2 = 0.0;
        for (int i = 0; i < M * VH * SV; i++) {
            double d = (double)out[i] - (double)ref_out[i];
            if (fabs(d) > max_abs) max_abs = fabs(d);
            sum_err2 += d * d;
            sum_ref2 += (double)ref_out[i] * (double)ref_out[i];
        }
        double rel_l2 = sqrt(sum_err2 / (sum_ref2 + 1e-30));

        /* Warmup + 20 timed iterations */
        for (int w = 0; w < 3; w++) {
            memcpy(state, init_state, (size_t)VH * SV * SV * 4);
            rc = p_invoke(h, REMOTE_SCALARS_MAKEX(0, 1, 6, 2, 0, 0), pra);
        }
        const int iters = 20;
        double t0 = now_ms();
        for (int it = 0; it < iters; it++) {
            rc = p_invoke(h, REMOTE_SCALARS_MAKEX(0, 1, 6, 2, 0, 0), pra);
            if (rc != 0) { fprintf(stderr, "bench failed rc=0x%x\n", rc); return 5; }
        }
        double ms_per_layer = (now_ms() - t0) / (double)iters;
        printf("M=%3d KH=%d VH=%d SV=%d: %.3f ms/layer (30 layers = %.1f ms) max_abs=%.3e rel_l2=%.3e\n",
               M, KH, VH, SV, ms_per_layer, ms_per_layer * 30.0, max_abs, rel_l2);
    }

    p_invoke(h, REMOTE_SCALARS_MAKEX(0, 2, 0, 0, 0, 0), NULL);
    p_close(h);
    p_rfree(q); p_rfree(k); p_rfree(v); p_rfree(gate); p_rfree(beta); p_rfree(state); p_rfree(out);
    free(ref_state); free(ref_out); free(init_state);
    return 0;
}
