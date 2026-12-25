#define _GNU_SOURCE
#include "vk_adpf.h"
#include "vk_adpf_policy.h"

#include <dirent.h>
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
typedef int (*FnCfgSetGraphics)(ASessionCreationConfig *, bool);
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

static pthread_mutex_t g_ext_temp_mu = PTHREAD_MUTEX_INITIALIZER;
static float g_ext_temp_c = NAN;
static uint64_t g_ext_temp_ns = 0;

static uint64_t adpf_mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

void tf_vk_adpf_set_temp_c(float temp_c) {
    pthread_mutex_lock(&g_ext_temp_mu);
    if (isfinite(temp_c) && temp_c > -100.0f && temp_c < 120.0f) {
        g_ext_temp_c = temp_c;
        g_ext_temp_ns = adpf_mono_ns();
    } else {
        g_ext_temp_c = NAN;
        g_ext_temp_ns = 0;
    }
    pthread_mutex_unlock(&g_ext_temp_mu);
}

static float adpf_get_ext_temp_c(uint64_t now_ns) {
    float val = NAN;
    pthread_mutex_lock(&g_ext_temp_mu);
    if (g_ext_temp_ns != 0 && now_ns >= g_ext_temp_ns &&
        (now_ns - g_ext_temp_ns) <= 15000000000ULL) {
        val = g_ext_temp_c;
    }
    pthread_mutex_unlock(&g_ext_temp_mu);
    return val;
}

static int adpf_read_sysfs_temp_c(const char *path, float *out_c) {
    if (!path || !path[0]) return 0;
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    long raw = 0;
    int ok = (fscanf(f, "%ld", &raw) == 1);
    fclose(f);
    if (!ok) return 0;
    float c = 0.0f;
    if (raw >= 1000L || raw <= -1000L) c = (float)raw / 1000.0f;
    else if (raw >= 120L || raw <= -120L) c = (float)raw / 10.0f;
    else c = (float)raw;
    if (!isfinite(c) || c < 5.0f || c > 95.0f) return 0;
    *out_c = c;
    return 1;
}

/* Discovers a readable skin/chassis/battery sysfs thermal zone once (works in adb shell when kernel
 * allows read access; gracefully yields empty string inside SELinux-confined untrusted_app). */
static void adpf_discover_temp_zone(const char *override_spec, char *out_path, size_t out_cap,
                                    char *out_name, size_t name_cap) {
    out_path[0] = '\0';
    out_name[0] = '\0';
    float sample = 0.0f;

    if (override_spec && override_spec[0]) {
        if (override_spec[0] == '/') {
            if (adpf_read_sysfs_temp_c(override_spec, &sample)) {
                snprintf(out_path, out_cap, "%s", override_spec);
                snprintf(out_name, name_cap, "custom");
            }
            return;
        }
        DIR *dir = opendir("/sys/class/thermal");
        if (!dir) return;
        struct dirent *ent;
        while ((ent = readdir(dir)) != NULL) {
            if (strncmp(ent->d_name, "thermal_zone", 12) != 0) continue;
            if (strlen(ent->d_name) > 48) continue;
            char tpath[128], vpath[128], ztype[128];
            int tn = snprintf(tpath, sizeof(tpath), "/sys/class/thermal/%s/type", ent->d_name);
            if (tn <= 0 || (size_t)tn >= sizeof(tpath)) continue;
            FILE *tf = fopen(tpath, "r");
            if (!tf) continue;
            ztype[0] = '\0';
            if (fgets(ztype, sizeof(ztype), tf)) {
                size_t len = strlen(ztype);
                while (len > 0 && (ztype[len - 1] == '\n' || ztype[len - 1] == '\r')) ztype[--len] = '\0';
            }
            fclose(tf);
            if (!tf_ascii_contains_ci(ztype, override_spec)) continue;
            int vn = snprintf(vpath, sizeof(vpath), "/sys/class/thermal/%s/temp", ent->d_name);
            if (vn <= 0 || (size_t)vn >= sizeof(vpath) || (size_t)vn >= out_cap) continue;
            if (adpf_read_sysfs_temp_c(vpath, &sample)) {
                memcpy(out_path, vpath, (size_t)vn + 1);
                snprintf(out_name, name_cap, "%.*s", (int)(name_cap > 0 ? name_cap - 1 : 0), ztype);
                closedir(dir);
                return;
            }
        }
        closedir(dir);
        return;
    }

    static const char *const kPriorities[] = {
        "skin", "shell", "quiet", "xo-therm", "xo_therm", "battery", "batt"
    };
    int best_prio = 999;
    char best_path[128] = "";
    char best_type[128] = "";

    DIR *dir = opendir("/sys/class/thermal");
    if (dir) {
        struct dirent *ent;
        while ((ent = readdir(dir)) != NULL) {
            if (strncmp(ent->d_name, "thermal_zone", 12) != 0) continue;
            if (strlen(ent->d_name) > 48) continue;
            char tpath[128], vpath[128], ztype[128];
            int tn = snprintf(tpath, sizeof(tpath), "/sys/class/thermal/%s/type", ent->d_name);
            if (tn <= 0 || (size_t)tn >= sizeof(tpath)) continue;
            FILE *tf = fopen(tpath, "r");
            if (!tf) continue;
            ztype[0] = '\0';
            if (fgets(ztype, sizeof(ztype), tf)) {
                size_t len = strlen(ztype);
                while (len > 0 && (ztype[len - 1] == '\n' || ztype[len - 1] == '\r')) ztype[--len] = '\0';
            }
            fclose(tf);
            int prio = 999;
            for (int p = 0; p < (int)(sizeof(kPriorities) / sizeof(kPriorities[0])); ++p) {
                if (tf_ascii_contains_ci(ztype, kPriorities[p])) {
                    prio = p;
                    break;
                }
            }
            if (prio >= best_prio) continue;
            int vn = snprintf(vpath, sizeof(vpath), "/sys/class/thermal/%s/temp", ent->d_name);
            if (vn <= 0 || (size_t)vn >= sizeof(vpath) || (size_t)vn >= sizeof(best_path)) continue;
            if (adpf_read_sysfs_temp_c(vpath, &sample) && sample <= 75.0f) {
                best_prio = prio;
                memcpy(best_path, vpath, (size_t)vn + 1);
                snprintf(best_type, sizeof(best_type), "%.*s", (int)(sizeof(best_type) - 1), ztype);
                if (best_prio == 0) break;
            }
        }
        closedir(dir);
    }

    if (best_path[0]) {
        snprintf(out_path, out_cap, "%s", best_path);
        snprintf(out_name, name_cap, "%s", best_type);
    } else if (adpf_read_sysfs_temp_c("/sys/class/power_supply/battery/temp", &sample) && sample <= 75.0f) {
        snprintf(out_path, out_cap, "%s", "/sys/class/power_supply/battery/temp");
        snprintf(out_name, name_cap, "battery_ps");
    }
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
    TfSustainedPreset preset;
    TfAdpfPolicy policy;
    TfThermalPacer pacer;
    char temp_zone_path[128];
    char temp_zone_name[64];
    int cur_prefer_eff;
    int cur_thermal;
    int max_thermal;
    float cur_headroom;
    float cur_temp_c;
    float peak_temp_c;
    uint64_t last_thermal_ns;
    uint64_t last_headroom_ns;
    uint64_t last_report_ns;
    uint64_t last_step_sleep_ns;
    uint64_t total_sleep_ns;
    uint64_t total_read_pause_ns;
    uint32_t paced_steps;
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

static double adpf_env_double(const char *name, double def_val) {
    const char *v = getenv(name);
    if (!v || !v[0]) return def_val;
    char *end = NULL;
    double d = strtod(v, &end);
    if (end == v || !isfinite(d)) return def_val;
    return d;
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

static const char *eff_mode_name(TfAdpfEffMode m) {
    switch (m) {
        case TF_ADPF_EFF_ALWAYS: return "on";
        case TF_ADPF_EFF_AUTO: return "auto";
        default: return "off";
    }
}

static void adpf_apply_decisions(TfVkAdpfSession *s, const TfAdpfDecision *dec) {
    if (s->decode_pin_mode == TF_PIN_AUTO) {
        uint64_t want_mask = dec->decode_use_perf_cluster ? g_rt.topo.perf_mask : g_rt.topo.prime_mask;
        if (want_mask != 0 && want_mask != s->decode_active_mask) {
            if (adpf_apply_mask_current_thread(want_mask)) {
                s->decode_active_mask = want_mask;
                s->pin_migrations++;
            }
        }
    }
    if (!s->session) return;
    if (dec->should_update_target && g_rt.update_target && dec->target_ns > 0) {
        (void)g_rt.update_target(s->session, dec->target_ns);
    }
    if (g_rt.set_prefer_eff && dec->prefer_power_efficiency != s->cur_prefer_eff) {
        if (g_rt.set_prefer_eff(s->session, dec->prefer_power_efficiency != 0) == 0) {
            s->cur_prefer_eff = dec->prefer_power_efficiency;
            s->eff_toggles++;
        }
    }
}

static void adpf_poll_thermal(TfVkAdpfSession *s, uint64_t now_ns, int force_status_temp) {
    /* Never poll AThermal_getThermalHeadroom faster than 1 Hz (Android returns NaN if polled too fast). */
    const uint64_t POLL_NS = 2000000000ULL;
    if (!force_status_temp && s->last_thermal_ns != 0 &&
        now_ns >= s->last_thermal_ns && (now_ns - s->last_thermal_ns) < POLL_NS) {
        return;
    }
    s->last_thermal_ns = now_ns;
    if (g_rt.thermal_mgr) {
        if (g_rt.thermal_status) {
            int32_t st = g_rt.thermal_status(g_rt.thermal_mgr);
            if (st >= 0) {
                s->cur_thermal = (int)st;
                if (s->cur_thermal > s->max_thermal) s->max_thermal = s->cur_thermal;
            }
        }
        if (g_rt.thermal_headroom &&
            (s->last_headroom_ns == 0 || now_ns < s->last_headroom_ns ||
             (now_ns - s->last_headroom_ns) >= POLL_NS)) {
            s->last_headroom_ns = now_ns;
            float hr = g_rt.thermal_headroom(g_rt.thermal_mgr, 10);
            if (isfinite(hr) && hr >= 0.0f) s->cur_headroom = hr;
        }
    }

    float t_c = adpf_get_ext_temp_c(now_ns);
    if (!isfinite(t_c) && s->temp_zone_path[0]) {
        float sys_c = NAN;
        if (adpf_read_sysfs_temp_c(s->temp_zone_path, &sys_c)) {
            t_c = sys_c;
        }
    }
    if (isfinite(t_c)) {
        s->cur_temp_c = t_c;
        if (!isfinite(s->peak_temp_c) || t_c > s->peak_temp_c) {
            s->peak_temp_c = t_c;
        }
    }
}

TfVkAdpfSession *tf_vk_adpf_begin(const int32_t *extra_tids, size_t extra_count) {
    const TfSustainedPreset preset = tf_adpf_parse_sustained_preset(getenv("TF_VK_SUSTAINED_PACE"));
    TfSustainedConfig cfg;
    tf_adpf_preset_defaults(preset, &cfg);

    const int adpf_on = adpf_env_bool("TF_VK_ADPF", cfg.adpf_on);
    const char *dec_env = getenv("TF_VK_PIN_DECODE");
    const char *dec_spec = (dec_env && dec_env[0]) ? dec_env : cfg.pin_decode;
    const int thermal_pace_on = adpf_env_bool("TF_VK_THERMAL_PACE", cfg.thermal_pace_on);

    double step_sleep_ms = adpf_env_double("TF_VK_STEP_SLEEP_MS", (double)cfg.fixed_sleep_ns / 1e6);
    if (step_sleep_ms < 0.0) step_sleep_ms = 0.0;
    if (step_sleep_ms > 1000.0) step_sleep_ms = 1000.0;
    int64_t fixed_sleep_ns = (int64_t)(step_sleep_ms * 1e6);

    double step_target_ms = adpf_env_double("TF_VK_STEP_TARGET_MS", (double)cfg.fixed_target_ns / 1e6);
    if (step_target_ms < 0.0) step_target_ms = 0.0;
    if (step_target_ms > 2000.0) step_target_ms = 2000.0;
    int64_t fixed_target_ns = (int64_t)(step_target_ms * 1e6);

    int64_t fixed_read_pause_ns = cfg.fixed_read_pause_ns;

    /* Zero-overhead fast path when all ADPF, pinning, preset, and native pacing switches are off. */
    if (!adpf_on && adpf_pin_spec_is_off(dec_spec) && !thermal_pace_on &&
        fixed_sleep_ns == 0 && fixed_target_ns == 0 && fixed_read_pause_ns == 0) {
        return NULL;
    }

    adpf_ensure_init();

    TfVkAdpfSession *s = (TfVkAdpfSession *)calloc(1, sizeof(TfVkAdpfSession));
    if (!s) return NULL;
    s->preset = preset;
    s->cur_headroom = NAN;
    s->cur_temp_c = NAN;
    s->peak_temp_c = NAN;

    /* Resolve power-efficiency mode: TF_VK_ADPF_POWER_EFF overrides legacy TF_VK_ADPF_THERMAL_EFF & preset. */
    TfAdpfEffMode default_eff = cfg.eff_mode;
    const char *legacy_eff = getenv("TF_VK_ADPF_THERMAL_EFF");
    if (legacy_eff && legacy_eff[0]) {
        default_eff = adpf_env_bool("TF_VK_ADPF_THERMAL_EFF", 1) ? TF_ADPF_EFF_AUTO : TF_ADPF_EFF_OFF;
    }
    const TfAdpfEffMode eff_mode = tf_adpf_parse_eff_mode(getenv("TF_VK_ADPF_POWER_EFF"), default_eff);

    int64_t explicit_target_ns = cfg.explicit_target_ns;
    const char *tgt_env = getenv("TF_VK_ADPF_TARGET_MS");
    if (tgt_env && tgt_env[0]) {
        char *end = NULL;
        double ms = strtod(tgt_env, &end);
        if (end != tgt_env && isfinite(ms)) {
            if (ms >= 20.0 && ms <= 1000.0) explicit_target_ns = (int64_t)(ms * 1e6);
            else if (ms == 0.0) explicit_target_ns = 0;
        }
    }

    const char *io_spec = getenv("TF_VK_PIN_IO");
    uint64_t dec_mask = 0;
    s->decode_pin_mode = tf_adpf_parse_pin_spec(dec_spec, &g_rt.topo, &dec_mask);
    tf_adpf_policy_init(&s->policy, explicit_target_ns, eff_mode != TF_ADPF_EFF_OFF, s->decode_pin_mode);
    if (explicit_target_ns == 0 && fixed_target_ns > 0) {
        int64_t init_t = tf_adpf_clamp_i64(fixed_target_ns, 40000000LL, 600000000LL);
        s->policy.current_target_ns = init_t;
        s->policy.last_sent_target_ns = init_t;
    }
    tf_adpf_policy_set_eff_mode(&s->policy, eff_mode);

    float warm_hr = (float)adpf_env_double("TF_VK_ADPF_WARM_HEADROOM", 0.85);
    float cool_hr = (float)adpf_env_double("TF_VK_ADPF_COOL_HEADROOM", 0.75);
    tf_adpf_policy_set_headroom_thresholds(&s->policy, warm_hr, cool_hr);

    float target_temp_c = (float)adpf_env_double("TF_VK_PACE_TARGET_TEMP_C", (double)cfg.target_temp_c);
    float target_hr = (float)adpf_env_double("TF_VK_PACE_TARGET_HEADROOM", (double)cfg.target_headroom);
    double max_sleep_ms = adpf_env_double("TF_VK_PACE_MAX_SLEEP_MS", (double)cfg.max_sleep_ns / 1e6);
    if (max_sleep_ms < 0.0) max_sleep_ms = 0.0;
    if (max_sleep_ms > 1000.0) max_sleep_ms = 1000.0;
    int64_t max_sleep_ns = (int64_t)(max_sleep_ms * 1e6);

    double max_read_ms = adpf_env_double("TF_VK_PACE_MAX_READ_SLEEP_MS", (double)cfg.max_read_pause_ns / 1e6);
    if (max_read_ms < -1.0) max_read_ms = -1.0;
    if (max_read_ms > 5000.0) max_read_ms = 5000.0;
    int64_t max_read_ns = (max_read_ms < 0.0) ? -1LL : (int64_t)(max_read_ms * 1e6);

    tf_thermal_pacer_init(&s->pacer, thermal_pace_on, fixed_sleep_ns, fixed_target_ns, fixed_read_pause_ns,
                          target_temp_c, target_hr, max_sleep_ns, max_read_ns);

    const char *zone_env = getenv("TF_VK_THERMAL_ZONE");
    if (s->pacer.target_temp_c > 0.0f || (zone_env && zone_env[0])) {
        adpf_discover_temp_zone(zone_env, s->temp_zone_path, sizeof(s->temp_zone_path),
                                s->temp_zone_name, sizeof(s->temp_zone_name));
    }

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
            ASessionCreationConfig *scfg = g_rt.cfg_create();
            if (scfg) {
                pid_t ptids[32];
                for (size_t i = 0; i < ntids; ++i) ptids[i] = (pid_t)tids[i];
                g_rt.cfg_set_tids(scfg, ptids, ntids);
                g_rt.cfg_set_target(scfg, init_target);
                g_rt.cfg_set_graphics(scfg, true);
                APerformanceHintSession *sess = NULL;
                if (g_rt.create_session_cfg(g_rt.hint_mgr, scfg, &sess) == 0 && sess) {
                    s->session = sess;
                    s->graphics_pipeline = 1;
                }
                g_rt.cfg_release(scfg);
            }
        }
        if (!s->session && g_rt.create_session) {
            s->session = g_rt.create_session(g_rt.hint_mgr, tids, ntids, init_target);
        }
        if (s->session && g_rt.api_tier >= 35 && g_rt.wd_create) {
            s->wd = g_rt.wd_create();
        }
        if (s->session && eff_mode == TF_ADPF_EFF_ALWAYS && g_rt.set_prefer_eff) {
            if (g_rt.set_prefer_eff(s->session, true) == 0) {
                s->cur_prefer_eff = 1;
                s->eff_toggles++;
            }
        }
    }

    fprintf(stderr,
            "VK_ADPF init preset=%s on=%d api=%d session=%d graphics=%d tids=%zu target_ms=%.1f "
            "power_eff=%s decode_pin=%s(0x%lx) io_pin=%s thermal_pace=%d target_temp_c=%.1f "
            "target_hr=%.2f step_sleep_ms=%.1f step_target_ms=%.1f temp_zone=%s prime=0x%lx perf=0x%lx\n",
            tf_adpf_preset_name(s->preset),
            adpf_on,
            g_rt.api_tier,
            s->session != NULL ? 1 : 0,
            s->graphics_pipeline,
            ntids,
            (double)s->policy.current_target_ns / 1e6,
            eff_mode_name(eff_mode),
            pin_mode_name(s->decode_pin_mode),
            (unsigned long)s->decode_active_mask,
            (io_spec && io_spec[0]) ? io_spec : "off",
            s->pacer.enabled,
            (double)s->pacer.target_temp_c,
            (double)s->pacer.target_headroom,
            (double)s->pacer.fixed_sleep_ns / 1e6,
            (double)s->pacer.fixed_target_ns / 1e6,
            s->temp_zone_name[0] ? s->temp_zone_name : "none",
            (unsigned long)g_rt.topo.prime_mask,
            (unsigned long)g_rt.topo.perf_mask);
    return s;
}

uint64_t tf_vk_adpf_report_prefill_chunk(TfVkAdpfSession *s,
                                         int64_t chunk_start_ns,
                                         int64_t chunk_wall_ns,
                                         uint32_t tokens_in_chunk) {
    (void)chunk_start_ns;
    (void)chunk_wall_ns;
    (void)tokens_in_chunk;
    if (!s) return 0;
    uint64_t now_ns = adpf_mono_ns();
    adpf_poll_thermal(s, now_ns, 0);

    TfAdpfDecision dec;
    tf_adpf_policy_thermal_only(&s->policy, s->cur_thermal, s->cur_headroom, &dec);
    adpf_apply_decisions(s, &dec);

    uint64_t pause_ns = tf_thermal_pacer_prefill_chunk(&s->pacer, s->cur_thermal,
                                                       s->cur_headroom, s->cur_temp_c, now_ns);
    s->total_read_pause_ns += pause_ns;
    return pause_ns;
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
    adpf_poll_thermal(s, now_ns, 0);

    uint64_t sleep_ns = tf_thermal_pacer_step(&s->pacer, step_wall_ns, s->cur_thermal,
                                              s->cur_headroom, s->cur_temp_c, now_ns);
    s->last_step_sleep_ns = sleep_ns;
    if (sleep_ns > 0) {
        s->total_sleep_ns += sleep_ns;
        s->paced_steps++;
    }

    /* Couple pacing target into ADPF when no explicit target or tok/s pace cap is set,
     * so PowerHAL lowers DVFS clocks instead of bursting and sleeping. */
    int64_t paced_target_ns = 0;
    if (s->pacer.fixed_target_ns > 0) {
        paced_target_ns = s->pacer.fixed_target_ns;
    } else if (sleep_ns > 0) {
        int64_t base_ns = (s->policy.ema_step_ns > 0.0) ? (int64_t)s->policy.ema_step_ns : step_wall_ns;
        paced_target_ns = base_ns + (int64_t)sleep_ns;
    }

    TfAdpfDecision dec;
    tf_adpf_policy_step_paced(&s->policy, step_wall_ns, tokens_emitted, pace_tps, paced_target_ns,
                              s->cur_thermal, s->cur_headroom, now_ns, &dec);
    adpf_apply_decisions(s, &dec);

    if (!s->session) return;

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

uint64_t tf_vk_adpf_step_sleep_ns(TfVkAdpfSession *s) {
    return s ? s->last_step_sleep_ns : 0ULL;
}

void tf_vk_adpf_end(TfVkAdpfSession *s) {
    if (!s) return;
    /* One final thermal poll so short runs record final/peak temp cleanly without violating headroom 1 Hz rate limit. */
    adpf_poll_thermal(s, adpf_mono_ns(), 1);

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
    double avg_sleep_ms = (s->paced_steps > 0)
            ? ((double)s->total_sleep_ns / (double)s->paced_steps / 1e6) : 0.0;
    fprintf(stderr,
            "VK_ADPF done preset=%s reports=%u err=%u eff_toggles=%u pin_migrations=%u "
            "last_target_ms=%.1f thermal=%d thermal_max=%d headroom=%.2f peak_temp_c=%.1f "
            "final_temp_c=%.1f paced_steps=%u avg_sleep_ms=%.1f read_pause_ms_total=%.0f\n",
            tf_adpf_preset_name(s->preset),
            s->reports_ok,
            s->reports_err,
            s->eff_toggles,
            s->pin_migrations,
            (double)s->policy.last_sent_target_ns / 1e6,
            s->cur_thermal,
            s->max_thermal,
            isfinite(s->cur_headroom) ? (double)s->cur_headroom : -1.0,
            isfinite(s->peak_temp_c) ? (double)s->peak_temp_c : -1.0,
            isfinite(s->cur_temp_c) ? (double)s->cur_temp_c : -1.0,
            s->paced_steps,
            avg_sleep_ms,
            (double)s->total_read_pause_ns / 1e6);
    free(s);
}
