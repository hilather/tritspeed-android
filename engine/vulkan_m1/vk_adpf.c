#define _GNU_SOURCE
#include "vk_adpf.h"
#include "vk_adpf_policy.h"

#include <dlfcn.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

/* Opaque NDK types (resolved dynamically from libandroid.so so binary stays API 28 compatible). */
typedef struct APerformanceHintManager APerformanceHintManager;
typedef struct APerformanceHintSession APerformanceHintSession;
typedef struct AWorkDuration AWorkDuration;
typedef struct ASessionCreationConfig ASessionCreationConfig;
typedef struct AThermalManager AThermalManager;

typedef APerformanceHintManager *(*FnGetHintManager)(void);
typedef APerformanceHintSession *(*FnCreateSession)(APerformanceHintManager *, const int32_t *, size_t, int64_t);
typedef int64_t (*FnGetPreferredRate)(APerformanceHintManager *);
typedef int (*FnUpdateTarget)(APerformanceHintSession *, int64_t);
typedef int (*FnReportActual)(APerformanceHintSession *, int64_t);
typedef void (*FnCloseSession)(APerformanceHintSession *);
typedef int (*FnSetPreferPowerEff)(APerformanceHintSession *, bool);
typedef int (*FnReportActual2)(APerformanceHintSession *, AWorkDuration *);
typedef AWorkDuration *(*FnWorkDurCreate)(void);
typedef void (*FnWorkDurRelease)(AWorkDuration *);
typedef void (*FnWorkDurSetStart)(AWorkDuration *, int64_t);
typedef void (*FnWorkDurSetTotal)(AWorkDuration *, int64_t);
typedef void (*FnWorkDurSetCpu)(AWorkDuration *, int64_t);
typedef void (*FnWorkDurSetGpu)(AWorkDuration *, int64_t);

/* API 36 (Android 16/17) session creation config with graphics pipeline flag. */
typedef ASessionCreationConfig *(*FnCfgCreate)(void);
typedef void (*FnCfgRelease)(ASessionCreationConfig *);
typedef int (*FnCfgSetTids)(ASessionCreationConfig *, const pid_t *, size_t);
typedef int (*FnCfgSetTarget)(ASessionCreationConfig *, int64_t);
typedef void (*FnCfgSetGraphics)(ASessionCreationConfig *, bool);
typedef int (*FnCreateSessionCfg)(APerformanceHintManager *, ASessionCreationConfig *, APerformanceHintSession **);

/* Thermal manager (API 30/31+). */
typedef AThermalManager *(*FnThermalAcquire)(void);
typedef int32_t (*FnThermalStatus)(AThermalManager *);
typedef float (*FnThermalHeadroom)(AThermalManager *, int);

typedef struct {
    int inited;
    int api_tier; /* 0 = none, 33 = basic ADPF, 35 = AWorkDuration + power eff, 36 = config + graphics pipeline */
    APerformanceHintManager *hint_mgr;
    int64_t preferred_rate_ns;
    FnCreateSession create_session;
    FnUpdateTarget update_target;
    FnReportActual report_actual;
    FnCloseSession close_session;
    FnSetPreferPowerEff set_prefer_eff;
    FnReportActual2 report_actual2;
    FnWorkDurCreate wd_create;
    FnWorkDurRelease wd_release;
    FnWorkDurSetStart wd_set_start;
    FnWorkDurSetTotal wd_set_total;
    FnWorkDurSetCpu wd_set_cpu;
    FnWorkDurSetGpu wd_set_gpu;
    FnCfgCreate cfg_create;
    FnCfgRelease cfg_release;
    FnCfgSetTids cfg_set_tids;
    FnCfgSetTarget cfg_set_target;
    FnCfgSetGraphics cfg_set_graphics;
    FnCreateSessionCfg create_session_cfg;

    AThermalManager *thermal_mgr;
    FnThermalStatus thermal_status;
    FnThermalHeadroom thermal_headroom;

    TfCpuTopology topo;
} AdpfRuntime;

static pthread_mutex_t g_rt_mu = PTHREAD_MUTEX_INITIALIZER;
static AdpfRuntime g_rt;

static uint64_t adpf_mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void adpf_probe_topology(TfCpuTopology *topo) {
    long nconf = sysconf(_SC_NPROCESSORS_CONF);
    uint32_t ncpus = (nconf > 0 && nconf <= TF_ADPF_MAX_CPUS) ? (uint32_t)nconf : 8u;
    uint32_t freqs[TF_ADPF_MAX_CPUS];
    memset(freqs, 0, sizeof(freqs));
    for (uint32_t i = 0; i < ncpus; ++i) {
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/cpufreq/cpuinfo_max_freq", i);
        FILE *f = fopen(path, "r");
        if (f) {
            unsigned long khz = 0;
            if (fscanf(f, "%lu", &khz) == 1 && khz > 0 && khz <= UINT32_MAX) {
                freqs[i] = (uint32_t)khz;
            }
            fclose(f);
        }
    }
    tf_adpf_classify_cpus(freqs, ncpus, topo);
}

static void adpf_init_runtime_locked(void) {
    if (g_rt.inited) return;
    g_rt.inited = 1;
    adpf_probe_topology(&g_rt.topo);

    void *lib = dlopen("libandroid.so", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return;

    FnGetHintManager get_mgr = (FnGetHintManager)dlsym(lib, "APerformanceHint_getManager");
    g_rt.create_session = (FnCreateSession)dlsym(lib, "APerformanceHint_createSession");
    FnGetPreferredRate get_rate = (FnGetPreferredRate)dlsym(lib, "APerformanceHint_getPreferredUpdateRateNanos");
    g_rt.update_target = (FnUpdateTarget)dlsym(lib, "APerformanceHint_updateTargetWorkDuration");
    g_rt.report_actual = (FnReportActual)dlsym(lib, "APerformanceHint_reportActualWorkDuration");
    g_rt.close_session = (FnCloseSession)dlsym(lib, "APerformanceHint_closeSession");

    if (get_mgr && g_rt.create_session && g_rt.report_actual && g_rt.close_session) {
        g_rt.hint_mgr = get_mgr();
        if (g_rt.hint_mgr) {
            g_rt.api_tier = 33;
            if (get_rate) {
                int64_t r = get_rate(g_rt.hint_mgr);
                if (r > 0 && r < 1000000000LL) g_rt.preferred_rate_ns = r;
            }
            g_rt.set_prefer_eff = (FnSetPreferPowerEff)dlsym(lib, "APerformanceHint_setPreferPowerEfficiency");
            g_rt.report_actual2 = (FnReportActual2)dlsym(lib, "APerformanceHint_reportActualWorkDuration2");
            g_rt.wd_create = (FnWorkDurCreate)dlsym(lib, "AWorkDuration_create");
            g_rt.wd_release = (FnWorkDurRelease)dlsym(lib, "AWorkDuration_release");
            g_rt.wd_set_start = (FnWorkDurSetStart)dlsym(lib, "AWorkDuration_setWorkPeriodStartTimestampNanos");
            g_rt.wd_set_total = (FnWorkDurSetTotal)dlsym(lib, "AWorkDuration_setActualTotalDurationNanos");
            g_rt.wd_set_cpu = (FnWorkDurSetCpu)dlsym(lib, "AWorkDuration_setActualCpuDurationNanos");
            g_rt.wd_set_gpu = (FnWorkDurSetGpu)dlsym(lib, "AWorkDuration_setActualGpuDurationNanos");
            if (g_rt.report_actual2 && g_rt.wd_create && g_rt.wd_release &&
                g_rt.wd_set_start && g_rt.wd_set_total && g_rt.wd_set_cpu && g_rt.wd_set_gpu) {
                g_rt.api_tier = 35;
            }

            g_rt.cfg_create = (FnCfgCreate)dlsym(lib, "ASessionCreationConfig_create");
            g_rt.cfg_release = (FnCfgRelease)dlsym(lib, "ASessionCreationConfig_release");
            g_rt.cfg_set_tids = (FnCfgSetTids)dlsym(lib, "ASessionCreationConfig_setTids");
            g_rt.cfg_set_target = (FnCfgSetTarget)dlsym(lib, "ASessionCreationConfig_setTargetWorkDurationNanos");
            g_rt.cfg_set_graphics = (FnCfgSetGraphics)dlsym(lib, "ASessionCreationConfig_setGraphicsPipeline");
            g_rt.create_session_cfg = (FnCreateSessionCfg)dlsym(lib, "APerformanceHint_createSessionUsingConfig");
            if (g_rt.api_tier >= 35 && g_rt.cfg_create && g_rt.cfg_release &&
                g_rt.cfg_set_tids && g_rt.cfg_set_target && g_rt.cfg_set_graphics && g_rt.create_session_cfg) {
                g_rt.api_tier = 36;
            }
        }
    }

    FnThermalAcquire acq = (FnThermalAcquire)dlsym(lib, "AThermal_acquireManager");
    g_rt.thermal_status = (FnThermalStatus)dlsym(lib, "AThermal_getCurrentThermalStatus");
    g_rt.thermal_headroom = (FnThermalHeadroom)dlsym(lib, "AThermal_getThermalHeadroom");
    if (acq && g_rt.thermal_status) {
        g_rt.thermal_mgr = acq();
    }
}

static void adpf_ensure_init(void) {
    pthread_mutex_lock(&g_rt_mu);
    adpf_init_runtime_locked();
    pthread_mutex_unlock(&g_rt_mu);
}

static int adpf_apply_mask_current_thread(uint64_t mask) {
    if (mask == 0) return 0;
    cpu_set_t set;
    CPU_ZERO(&set);
    int any = 0;
    for (int cpu = 0; cpu < TF_ADPF_MAX_CPUS && cpu < CPU_SETSIZE; ++cpu) {
        if (mask & (1ULL << cpu)) {
            CPU_SET(cpu, &set);
            any = 1;
        }
    }
    if (!any) return 0;
    return sched_setaffinity(0, sizeof(set), &set) == 0 ? 1 : 0;
}

int32_t tf_vk_adpf_current_tid(void) {
#ifdef SYS_gettid
    return (int32_t)syscall(SYS_gettid);
#else
    return (int32_t)getpid();
#endif
}

static int adpf_pin_spec_is_off(const char *spec) {
    return !spec || !spec[0] || tf_ascii_eq_ci(spec, "off") || tf_ascii_eq_ci(spec, "none") || strcmp(spec, "0") == 0;
}

void tf_vk_adpf_pin_io_worker(void) {
    const char *spec = getenv("TF_VK_PIN_IO");
    if (adpf_pin_spec_is_off(spec)) return;
    adpf_ensure_init();
    uint64_t mask = 0;
    TfPinMode mode = tf_adpf_parse_pin_spec(spec, &g_rt.topo, &mask);
    if (mode != TF_PIN_OFF && mask != 0) {
        (void)adpf_apply_mask_current_thread(mask);
    }
}

struct TfVkAdpfSession {
    APerformanceHintSession *session;
    AWorkDuration *wd;
    int graphics_pipeline;
    int has_saved_affinity;
    cpu_set_t saved_affinity;
    TfPinMode decode_pin_mode;
    uint64_t decode_active_mask;
    TfAdpfPolicy policy;
    int cur_prefer_eff;
    int cur_thermal;
    float cur_headroom;
    uint64_t last_thermal_ns;
    uint64_t last_report_ns;
    uint32_t reports_ok;
    uint32_t reports_err;
    uint32_t eff_toggles;
    uint32_t pin_migrations;
};

static int adpf_env_bool(const char *name, int def_val) {
    const char *v = getenv(name);
    if (!v || !v[0]) return def_val;
    if (strcmp(v, "0") == 0 || tf_ascii_eq_ci(v, "false") || tf_ascii_eq_ci(v, "off")) return 0;
    return 1;
}

static const char *pin_mode_name(TfPinMode m) {
    switch (m) {
        case TF_PIN_PRIME: return "prime";
        case TF_PIN_PERF: return "perf";
        case TF_PIN_NONPRIME: return "nonprime";
        case TF_PIN_AUTO: return "auto";
        case TF_PIN_CUSTOM: return "custom";
        default: return "off";
    }
}

TfVkAdpfSession *tf_vk_adpf_begin(const int32_t *extra_tids, size_t extra_count) {
    const int adpf_on = adpf_env_bool("TF_VK_ADPF", 0);
    const char *dec_spec = getenv("TF_VK_PIN_DECODE");
    if (!adpf_on && adpf_pin_spec_is_off(dec_spec)) return NULL;

    adpf_ensure_init();

    TfVkAdpfSession *s = (TfVkAdpfSession *)calloc(1, sizeof(TfVkAdpfSession));
    if (!s) return NULL;
    s->cur_headroom = NAN;

    const int thermal_eff = adpf_env_bool("TF_VK_ADPF_THERMAL_EFF", 1);
    int64_t explicit_target_ns = 0;
    const char *tgt_env = getenv("TF_VK_ADPF_TARGET_MS");
    if (tgt_env && tgt_env[0]) {
        double ms = strtod(tgt_env, NULL);
        if (ms >= 20.0 && ms <= 1000.0) explicit_target_ns = (int64_t)(ms * 1e6);
    }

    const char *io_spec = getenv("TF_VK_PIN_IO");
    uint64_t dec_mask = 0;
    s->decode_pin_mode = tf_adpf_parse_pin_spec(dec_spec, &g_rt.topo, &dec_mask);
    tf_adpf_policy_init(&s->policy, explicit_target_ns, thermal_eff, s->decode_pin_mode);

    /* Apply optional decode-thread CPU pinning, saving the original affinity to restore on exit. */
    if (s->decode_pin_mode != TF_PIN_OFF && dec_mask != 0) {
        CPU_ZERO(&s->saved_affinity);
        if (sched_getaffinity(0, sizeof(s->saved_affinity), &s->saved_affinity) == 0) {
            s->has_saved_affinity = 1;
        }
        if (adpf_apply_mask_current_thread(dec_mask)) {
            s->decode_active_mask = dec_mask;
        }
    }

    /* Deduplicate TID list: calling decode thread + active ExpertCache I/O workers. */
    int32_t tids[32];
    size_t ntids = 0;
    int32_t self_tid = tf_vk_adpf_current_tid();
    if (self_tid > 0) tids[ntids++] = self_tid;
    if (extra_tids) {
        for (size_t i = 0; i < extra_count && ntids < 32; ++i) {
            int32_t t = extra_tids[i];
            if (t <= 0) continue;
            int dup = 0;
            for (size_t j = 0; j < ntids; ++j) {
                if (tids[j] == t) { dup = 1; break; }
            }
            if (!dup) tids[ntids++] = t;
        }
    }

    if (adpf_on && g_rt.hint_mgr && ntids > 0) {
        int64_t init_target = s->policy.current_target_ns;
        if (g_rt.api_tier >= 36) {
            ASessionCreationConfig *cfg = g_rt.cfg_create();
            if (cfg) {
                pid_t ptids[32];
                for (size_t i = 0; i < ntids; ++i) ptids[i] = (pid_t)tids[i];
                g_rt.cfg_set_tids(cfg, ptids, ntids);
                g_rt.cfg_set_target(cfg, init_target);
                g_rt.cfg_set_graphics(cfg, true);
                APerformanceHintSession *sess = NULL;
                if (g_rt.create_session_cfg(g_rt.hint_mgr, cfg, &sess) == 0 && sess) {
                    s->session = sess;
                    s->graphics_pipeline = 1;
                }
                g_rt.cfg_release(cfg);
            }
        }
        if (!s->session && g_rt.create_session) {
            s->session = g_rt.create_session(g_rt.hint_mgr, tids, ntids, init_target);
        }
        if (s->session && g_rt.api_tier >= 35 && g_rt.wd_create) {
            s->wd = g_rt.wd_create();
        }
    }

    fprintf(stderr, "VK_ADPF init on=%d api=%d session=%d graphics=%d tids=%zu target_ms=%.1f decode_pin=%s(0x%lx) io_pin=%s prime=0x%lx perf=0x%lx\n",
            adpf_on,
            g_rt.api_tier,
            s->session != NULL ? 1 : 0,
            s->graphics_pipeline,
            ntids,
            (double)s->policy.current_target_ns / 1e6,
            pin_mode_name(s->decode_pin_mode),
            (unsigned long)s->decode_active_mask,
            (io_spec && io_spec[0]) ? io_spec : "off",
            (unsigned long)g_rt.topo.prime_mask,
            (unsigned long)g_rt.topo.perf_mask);
    return s;
}

static void adpf_poll_thermal(TfVkAdpfSession *s, uint64_t now_ns) {
    /* Never poll AThermal_getThermalHeadroom faster than 1 Hz (Android returns NaN if polled too fast). */
    const uint64_t POLL_NS = 2000000000ULL;
    if (s->last_thermal_ns != 0 && now_ns >= s->last_thermal_ns && (now_ns - s->last_thermal_ns) < POLL_NS) {
        return;
    }
    s->last_thermal_ns = now_ns;
    if (!g_rt.thermal_mgr) return;
    if (g_rt.thermal_status) {
        int32_t st = g_rt.thermal_status(g_rt.thermal_mgr);
        if (st >= 0) s->cur_thermal = (int)st;
    }
    if (g_rt.thermal_headroom) {
        float hr = g_rt.thermal_headroom(g_rt.thermal_mgr, 10);
        if (!isnan(hr) && hr >= 0.0f) s->cur_headroom = hr;
    }
}

void tf_vk_adpf_report_step(TfVkAdpfSession *s,
                            int64_t step_start_ns,
                            int64_t step_wall_ns,
                            int64_t cpu_ns,
                            int64_t gpu_ns,
                            uint32_t tokens_emitted,
                            float pace_tps) {
    if (!s || step_wall_ns <= 0) return;
    uint64_t now_ns = adpf_mono_ns();
    adpf_poll_thermal(s, now_ns);

    TfAdpfDecision dec;
    tf_adpf_policy_step(&s->policy, step_wall_ns, tokens_emitted, pace_tps,
                        s->cur_thermal, s->cur_headroom, now_ns, &dec);

    /* Thermal-aware auto decode core migration: Prime when cool, Perf cluster when warm. */
    if (s->decode_pin_mode == TF_PIN_AUTO) {
        uint64_t want_mask = dec.decode_use_perf_cluster ? g_rt.topo.perf_mask : g_rt.topo.prime_mask;
        if (want_mask != 0 && want_mask != s->decode_active_mask) {
            if (adpf_apply_mask_current_thread(want_mask)) {
                s->decode_active_mask = want_mask;
                s->pin_migrations++;
            }
        }
    }

    if (!s->session) return;

    if (dec.should_update_target && g_rt.update_target && dec.target_ns > 0) {
        (void)g_rt.update_target(s->session, dec.target_ns);
    }

    if (g_rt.set_prefer_eff && dec.prefer_power_efficiency != s->cur_prefer_eff) {
        if (g_rt.set_prefer_eff(s->session, dec.prefer_power_efficiency != 0) == 0) {
            s->cur_prefer_eff = dec.prefer_power_efficiency;
            s->eff_toggles++;
        }
    }

    /* Respect device preferred update rate to avoid excessive Binder traffic on very fast steps. */
    if (g_rt.preferred_rate_ns > 0 && s->last_report_ns != 0 &&
        now_ns >= s->last_report_ns && (int64_t)(now_ns - s->last_report_ns) < g_rt.preferred_rate_ns) {
        return;
    }
    s->last_report_ns = now_ns;

    int rc = 0;
    if (s->wd && g_rt.report_actual2) {
        int64_t safe_start = step_start_ns > 0 ? step_start_ns : (int64_t)now_ns;
        int64_t safe_cpu = cpu_ns > 0 ? cpu_ns : 1;
        if (safe_cpu > step_wall_ns) safe_cpu = step_wall_ns;
        int64_t safe_gpu = gpu_ns >= 0 ? gpu_ns : 0;
        if (safe_gpu > step_wall_ns) safe_gpu = step_wall_ns;
        g_rt.wd_set_start(s->wd, safe_start);
        g_rt.wd_set_total(s->wd, step_wall_ns);
        g_rt.wd_set_cpu(s->wd, safe_cpu);
        g_rt.wd_set_gpu(s->wd, safe_gpu);
        rc = g_rt.report_actual2(s->session, s->wd);
    } else if (g_rt.report_actual) {
        rc = g_rt.report_actual(s->session, step_wall_ns);
    }
    if (rc == 0) s->reports_ok++;
    else s->reports_err++;
}

void tf_vk_adpf_end(TfVkAdpfSession *s) {
    if (!s) return;
    if (s->wd && g_rt.wd_release) {
        g_rt.wd_release(s->wd);
        s->wd = NULL;
    }
    if (s->session && g_rt.close_session) {
        g_rt.close_session(s->session);
        s->session = NULL;
    }
    if (s->has_saved_affinity) {
        (void)sched_setaffinity(0, sizeof(s->saved_affinity), &s->saved_affinity);
    }
    fprintf(stderr, "VK_ADPF done reports=%u err=%u eff_toggles=%u pin_migrations=%u last_target_ms=%.1f thermal=%d headroom=%.2f\n",
            s->reports_ok,
            s->reports_err,
            s->eff_toggles,
            s->pin_migrations,
            (double)s->policy.last_sent_target_ns / 1e6,
            s->cur_thermal,
            isnan(s->cur_headroom) ? -1.0 : (double)s->cur_headroom);
    free(s);
}
