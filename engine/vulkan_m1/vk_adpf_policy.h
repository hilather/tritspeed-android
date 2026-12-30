#ifndef TF_VK_ADPF_POLICY_H
#define TF_VK_ADPF_POLICY_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>

#define TF_ADPF_MAX_CPUS 64

typedef enum {
    TF_PIN_OFF = 0,
    TF_PIN_PRIME = 1,
    TF_PIN_PERF = 2,
    TF_PIN_NONPRIME = 3,
    TF_PIN_AUTO = 4,
    TF_PIN_CUSTOM = 5,
} TfPinMode;

typedef enum {
    TF_ADPF_EFF_OFF = 0,
    TF_ADPF_EFF_AUTO = 1,   /* Toggle setPreferPowerEfficiency(true) when warm, false when cool */
    TF_ADPF_EFF_ALWAYS = 2, /* Keep setPreferPowerEfficiency(true) on from session start */
} TfAdpfEffMode;

typedef enum {
    TF_SUSTAINED_OFF = 0,
    TF_SUSTAINED_ADPF = 1,     /* ADPF adaptive + power_eff=auto + pin=auto */
    TF_SUSTAINED_ADPF_EFF = 2, /* ADPF target 140 ms + power_eff=always + pin=perf */
    TF_SUSTAINED_THERMAL = 3,  /* ADPF + power_eff=always + closed-loop thermal target 40 C / headroom 0.80 */
    TF_SUSTAINED_COOL = 4,     /* ADPF + power_eff=always + step target 160 ms + read pause 400 ms + pin=perf */
} TfSustainedPreset;

typedef struct {
    int adpf_on;
    int64_t explicit_target_ns;
    TfAdpfEffMode eff_mode;
    const char *pin_decode;
    int thermal_pace_on;
    int64_t fixed_sleep_ns;
    int64_t fixed_target_ns;
    int64_t fixed_read_pause_ns;
    float target_temp_c;
    float target_headroom;
    int64_t max_sleep_ns;
    int64_t max_read_pause_ns;
} TfSustainedConfig;

typedef struct {
    uint32_t ncpus;
    uint64_t all_mask;
    uint64_t prime_mask;
    uint64_t perf_mask;
    uint64_t nonprime_mask;
    uint32_t max_khz;
    uint32_t min_khz;
} TfCpuTopology;

static inline void tf_adpf_classify_cpus(const uint32_t *freqs_khz, uint32_t ncpus, TfCpuTopology *out) {
    memset(out, 0, sizeof(*out));
    if (ncpus > TF_ADPF_MAX_CPUS) ncpus = TF_ADPF_MAX_CPUS;
    out->ncpus = ncpus;
    if (ncpus == 0) return;

    uint32_t max_f = 0;
    uint32_t min_f = UINT32_MAX;
    for (uint32_t i = 0; i < ncpus; ++i) {
        out->all_mask |= (1ULL << i);
        if (freqs_khz && freqs_khz[i] > 0) {
            if (freqs_khz[i] > max_f) max_f = freqs_khz[i];
            if (freqs_khz[i] < min_f) min_f = freqs_khz[i];
        }
    }
    if (max_f == 0 || min_f == UINT32_MAX || max_f == min_f) {
        out->max_khz = max_f;
        out->min_khz = (min_f == UINT32_MAX) ? 0 : min_f;
        out->prime_mask = out->all_mask;
        out->perf_mask = out->all_mask;
        out->nonprime_mask = out->all_mask;
        return;
    }

    out->max_khz = max_f;
    out->min_khz = min_f;
    uint64_t mid_mask = 0;
    for (uint32_t i = 0; i < ncpus; ++i) {
        uint32_t f = freqs_khz[i];
        if (f == max_f) {
            out->prime_mask |= (1ULL << i);
        } else {
            out->nonprime_mask |= (1ULL << i);
            if (f > min_f) {
                mid_mask |= (1ULL << i);
            }
        }
    }
    /* On 3-cluster SoCs (Little + Big + Prime), perf_mask targets the Big cluster (avoiding weak Little cores);
     * on 2-cluster SoCs (like S26 Snapdragon 8 Elite Gen 5: 6x Perf + 2x Prime), mid_mask is 0 so perf_mask == nonprime_mask. */
    out->perf_mask = (mid_mask != 0) ? mid_mask : out->nonprime_mask;
    if (out->prime_mask == 0) out->prime_mask = out->all_mask;
    if (out->perf_mask == 0) out->perf_mask = out->all_mask;
    if (out->nonprime_mask == 0) out->nonprime_mask = out->all_mask;
}

static inline int tf_ascii_eq_ci(const char *a, const char *b) {
    if (!a || !b) return 0;
    while (*a && *b) {
        char ca = (*a >= 'A' && *a <= 'Z') ? (char)(*a + 32) : *a;
        char cb = (*b >= 'A' && *b <= 'Z') ? (char)(*b + 32) : *b;
        if (ca != cb) return 0;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

static inline int tf_ascii_contains_ci(const char *hay, const char *needle) {
    if (!hay || !needle || !needle[0]) return 0;
    for (const char *h = hay; *h; ++h) {
        const char *a = h;
        const char *b = needle;
        while (*a && *b) {
            char ca = (*a >= 'A' && *a <= 'Z') ? (char)(*a + 32) : *a;
            char cb = (*b >= 'A' && *b <= 'Z') ? (char)(*b + 32) : *b;
            if (ca != cb) break;
            ++a;
            ++b;
        }
        if (*b == '\0') return 1;
    }
    return 0;
}

/* Parses TF_VK_ADPF_POWER_EFF ("off"|"auto"|"on"|"always"|"0"|"1"). Falls back to legacy_thermal_eff when unset. */
static inline TfAdpfEffMode tf_adpf_parse_eff_mode(const char *spec, TfAdpfEffMode def_mode) {
    if (!spec || !spec[0]) return def_mode;
    if (strcmp(spec, "0") == 0 || tf_ascii_eq_ci(spec, "off") || tf_ascii_eq_ci(spec, "false") || tf_ascii_eq_ci(spec, "never")) {
        return TF_ADPF_EFF_OFF;
    }
    if (tf_ascii_eq_ci(spec, "auto") || tf_ascii_eq_ci(spec, "warm") || tf_ascii_eq_ci(spec, "thermal")) {
        return TF_ADPF_EFF_AUTO;
    }
    if (strcmp(spec, "1") == 0 || tf_ascii_eq_ci(spec, "on") || tf_ascii_eq_ci(spec, "always") || tf_ascii_eq_ci(spec, "true")) {
        return TF_ADPF_EFF_ALWAYS;
    }
    return def_mode;
}

static inline TfSustainedPreset tf_adpf_parse_sustained_preset(const char *spec) {
    if (!spec || !spec[0] || strcmp(spec, "0") == 0 || tf_ascii_eq_ci(spec, "off") || tf_ascii_eq_ci(spec, "none")) {
        return TF_SUSTAINED_OFF;
    }
    if (tf_ascii_eq_ci(spec, "adpf")) return TF_SUSTAINED_ADPF;
    if (tf_ascii_eq_ci(spec, "adpf_eff") || tf_ascii_eq_ci(spec, "efficient") || tf_ascii_eq_ci(spec, "eff")) {
        return TF_SUSTAINED_ADPF_EFF;
    }
    if (tf_ascii_eq_ci(spec, "thermal") || tf_ascii_eq_ci(spec, "sustained")) {
        return TF_SUSTAINED_THERMAL;
    }
    if (tf_ascii_eq_ci(spec, "cool")) return TF_SUSTAINED_COOL;
    return TF_SUSTAINED_OFF;
}

static inline const char *tf_adpf_preset_name(TfSustainedPreset p) {
    switch (p) {
        case TF_SUSTAINED_ADPF: return "adpf";
        case TF_SUSTAINED_ADPF_EFF: return "adpf_eff";
        case TF_SUSTAINED_THERMAL: return "thermal";
        case TF_SUSTAINED_COOL: return "cool";
        default: return "off";
    }
}

static inline void tf_adpf_preset_defaults(TfSustainedPreset preset, TfSustainedConfig *out) {
    memset(out, 0, sizeof(*out));
    out->eff_mode = TF_ADPF_EFF_AUTO;
    out->pin_decode = NULL;
    out->target_temp_c = 0.0f;
    out->target_headroom = 0.80f;
    out->max_sleep_ns = 250000000LL;       /* 250 ms */
    out->max_read_pause_ns = 1200000000LL; /* 1200 ms */
    switch (preset) {
        case TF_SUSTAINED_ADPF:
            out->adpf_on = 1;
            out->eff_mode = TF_ADPF_EFF_AUTO;
            out->pin_decode = "auto";
            break;
        case TF_SUSTAINED_ADPF_EFF:
            out->adpf_on = 1;
            out->explicit_target_ns = 140000000LL; /* 140 ms */
            out->eff_mode = TF_ADPF_EFF_ALWAYS;
            out->pin_decode = "perf";
            break;
        case TF_SUSTAINED_THERMAL:
            out->adpf_on = 1;
            out->eff_mode = TF_ADPF_EFF_ALWAYS;
            out->pin_decode = "auto";
            out->thermal_pace_on = 1;
            out->target_temp_c = 40.0f;
            out->target_headroom = 0.80f;
            break;
        case TF_SUSTAINED_COOL:
            out->adpf_on = 1;
            out->eff_mode = TF_ADPF_EFF_ALWAYS;
            out->pin_decode = "perf";
            out->fixed_target_ns = 160000000LL;    /* 160 ms/step (~10-11 tok/s with MTP) */
            out->fixed_read_pause_ns = 400000000LL; /* 400 ms between 512-tok prefill chunks */
            break;
        case TF_SUSTAINED_OFF:
        default:
            break;
    }
}

/* Parses a CPU list such as "6,7", "0-5", or "0-3,6" into a 64-bit mask clamped to valid_mask. Returns 0 on error. */
static inline uint64_t tf_adpf_parse_cpulist(const char *s, uint64_t valid_mask) {
    if (!s || !s[0]) return 0;
    uint64_t mask = 0;
    const char *p = s;
    while (*p) {
        while (*p == ' ' || *p == '\t') ++p;
        if (*p < '0' || *p > '9') return 0;
        uint32_t a = 0;
        while (*p >= '0' && *p <= '9') {
            a = a * 10u + (uint32_t)(*p - '0');
            if (a >= TF_ADPF_MAX_CPUS) return 0;
            ++p;
        }
        uint32_t b = a;
        if (*p == '-') {
            ++p;
            if (*p < '0' || *p > '9') return 0;
            b = 0;
            while (*p >= '0' && *p <= '9') {
                b = b * 10u + (uint32_t)(*p - '0');
                if (b >= TF_ADPF_MAX_CPUS) return 0;
                ++p;
            }
            if (b < a) return 0;
        }
        for (uint32_t c = a; c <= b; ++c) {
            mask |= (1ULL << c);
        }
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == ',') {
            ++p;
            if (*p == '\0') return 0;
        } else if (*p != '\0') {
            return 0;
        }
    }
    return valid_mask ? (mask & valid_mask) : mask;
}

static inline TfPinMode tf_adpf_parse_pin_spec(const char *spec, const TfCpuTopology *topo, uint64_t *out_mask) {
    *out_mask = 0;
    if (!spec || !spec[0] || tf_ascii_eq_ci(spec, "off") || tf_ascii_eq_ci(spec, "none") || strcmp(spec, "0") == 0) {
        return TF_PIN_OFF;
    }
    if (tf_ascii_eq_ci(spec, "prime") || strcmp(spec, "1") == 0) {
        *out_mask = topo->prime_mask;
        return (*out_mask != 0) ? TF_PIN_PRIME : TF_PIN_OFF;
    }
    if (tf_ascii_eq_ci(spec, "perf")) {
        *out_mask = topo->perf_mask;
        return (*out_mask != 0) ? TF_PIN_PERF : TF_PIN_OFF;
    }
    if (tf_ascii_eq_ci(spec, "nonprime")) {
        *out_mask = topo->nonprime_mask;
        return (*out_mask != 0) ? TF_PIN_NONPRIME : TF_PIN_OFF;
    }
    if (tf_ascii_eq_ci(spec, "auto")) {
        *out_mask = topo->prime_mask;
        return (*out_mask != 0) ? TF_PIN_AUTO : TF_PIN_OFF;
    }
    uint64_t custom = tf_adpf_parse_cpulist(spec, topo->all_mask);
    if (custom != 0) {
        *out_mask = custom;
        return TF_PIN_CUSTOM;
    }
    return TF_PIN_OFF;
}

typedef struct {
    int64_t explicit_target_ns; /* > 0 overrides adaptive target */
    int64_t current_target_ns;
    int64_t last_sent_target_ns;
    uint64_t last_target_update_ns;
    double ema_step_ns;
    uint32_t steps_seen;
    int is_warm;
    int thermal_eff_enabled;
    TfAdpfEffMode eff_mode;
    float warm_headroom;
    float cool_headroom;
    TfPinMode decode_pin_mode;
} TfAdpfPolicy;

typedef struct {
    int64_t target_ns;
    int should_update_target;
    int prefer_power_efficiency;
    int decode_use_perf_cluster; /* 1 when decode_pin_mode == TF_PIN_AUTO and device is warm */
} TfAdpfDecision;

static inline int64_t tf_adpf_clamp_i64(int64_t v, int64_t lo, int64_t hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static inline double tf_adpf_clamp_d(double v, double lo, double hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static inline void tf_adpf_policy_init(TfAdpfPolicy *p, int64_t explicit_target_ns,
                                       int thermal_eff_enabled, TfPinMode decode_pin_mode) {
    memset(p, 0, sizeof(*p));
    p->explicit_target_ns = explicit_target_ns;
    p->current_target_ns = (explicit_target_ns > 0)
            ? tf_adpf_clamp_i64(explicit_target_ns, 20000000LL, 1000000000LL)
            : 120000000LL; /* 120 ms default initial target (typical warm 2-token step) */
    p->last_sent_target_ns = p->current_target_ns;
    p->thermal_eff_enabled = thermal_eff_enabled ? 1 : 0;
    p->eff_mode = thermal_eff_enabled ? TF_ADPF_EFF_AUTO : TF_ADPF_EFF_OFF;
    p->warm_headroom = 0.85f;
    p->cool_headroom = 0.75f;
    p->decode_pin_mode = decode_pin_mode;
}

static inline void tf_adpf_policy_set_eff_mode(TfAdpfPolicy *p, TfAdpfEffMode mode) {
    p->eff_mode = mode;
    p->thermal_eff_enabled = (mode != TF_ADPF_EFF_OFF) ? 1 : 0;
}

static inline void tf_adpf_policy_set_headroom_thresholds(TfAdpfPolicy *p, float warm_hr, float cool_hr) {
    if (isfinite(warm_hr) && warm_hr >= 0.50f && warm_hr <= 0.98f) {
        p->warm_headroom = warm_hr;
    }
    if (isfinite(cool_hr) && cool_hr >= 0.40f && cool_hr <= p->warm_headroom - 0.05f) {
        p->cool_headroom = cool_hr;
    } else if (p->cool_headroom > p->warm_headroom - 0.05f) {
        p->cool_headroom = p->warm_headroom - 0.05f;
    }
}

static inline void tf_adpf_policy_update_warm(TfAdpfPolicy *p, int thermal_status, float headroom) {
    const int hr_valid = isfinite(headroom) && headroom >= 0.0f;
    if (!p->is_warm) {
        if (thermal_status >= 2 || (hr_valid && headroom >= p->warm_headroom)) {
            p->is_warm = 1;
        }
    } else {
        if (thermal_status <= 1 && (!hr_valid || headroom <= p->cool_headroom)) {
            p->is_warm = 0;
        }
    }
}

static inline int tf_adpf_policy_want_eff(const TfAdpfPolicy *p) {
    if (p->eff_mode == TF_ADPF_EFF_ALWAYS) return 1;
    if (p->eff_mode == TF_ADPF_EFF_AUTO && p->is_warm) return 1;
    return 0;
}

/* Updates thermal hysteresis, power-efficiency, and auto-pinning without modifying decode EMA (for prefill chunks). */
static inline void tf_adpf_policy_thermal_only(TfAdpfPolicy *p, int thermal_status, float headroom,
                                               TfAdpfDecision *out) {
    tf_adpf_policy_update_warm(p, thermal_status, headroom);
    out->target_ns = p->current_target_ns;
    out->should_update_target = 0;
    out->prefer_power_efficiency = tf_adpf_policy_want_eff(p);
    out->decode_use_perf_cluster = (p->decode_pin_mode == TF_PIN_AUTO && p->is_warm) ? 1 : 0;
}

static inline void tf_adpf_policy_step_paced(TfAdpfPolicy *p, int64_t step_wall_ns, uint32_t tokens_emitted,
                                             float pace_tps, int64_t paced_target_ns,
                                             int thermal_status, float headroom,
                                             uint64_t now_ns, TfAdpfDecision *out) {
    const int64_t MIN_TARGET_NS = 40000000LL;   /* 40 ms */
    const int64_t MAX_TARGET_NS = 400000000LL;  /* 400 ms */
    const uint64_t UPDATE_INTERVAL_NS = 2000000000ULL; /* 2 s */

    tf_adpf_policy_update_warm(p, thermal_status, headroom);

    if (step_wall_ns > 0) {
        p->steps_seen++;
        double s_ns = (double)step_wall_ns;
        if (p->steps_seen == 1) {
            p->ema_step_ns = s_ns;
        } else if (p->steps_seen <= 4) {
            p->ema_step_ns = 0.5 * p->ema_step_ns + 0.5 * s_ns;
        } else {
            /* Clamp outlier spikes (> 2.5x EMA, e.g. cold cache miss burst) so steady-state target stays stable. */
            double capped = s_ns;
            if (capped > p->ema_step_ns * 2.5) capped = p->ema_step_ns * 2.5;
            p->ema_step_ns = 0.88 * p->ema_step_ns + 0.12 * capped;
        }
    }

    int64_t want_target = p->current_target_ns;
    if (p->explicit_target_ns > 0) {
        want_target = tf_adpf_clamp_i64(p->explicit_target_ns, 20000000LL, 1000000000LL);
    } else if ((isfinite(pace_tps) && pace_tps > 0.1f && tokens_emitted > 0) || paced_target_ns > 0) {
        int64_t tps_target = 0;
        if (isfinite(pace_tps) && pace_tps > 0.1f && tokens_emitted > 0) {
            double paced = ((double)tokens_emitted * 1e9) / (double)pace_tps;
            if (paced > 500000000.0) paced = 500000000.0;
            tps_target = tf_adpf_clamp_i64((int64_t)paced, MIN_TARGET_NS, 500000000LL);
        }
        int64_t p_target = (paced_target_ns > 0)
                ? tf_adpf_clamp_i64(paced_target_ns, MIN_TARGET_NS, 600000000LL)
                : 0;
        want_target = (p_target > tps_target) ? p_target : tps_target;
    } else if (p->steps_seen >= 4 && p->ema_step_ns > 0.0) {
        double factor = p->is_warm ? 1.05 : 0.92;
        want_target = tf_adpf_clamp_i64((int64_t)(p->ema_step_ns * factor), MIN_TARGET_NS, MAX_TARGET_NS);
    }
    p->current_target_ns = want_target;

    int should_update = 0;
    int64_t diff = want_target - p->last_sent_target_ns;
    if (diff < 0) diff = -diff;
    if (p->last_sent_target_ns > 0 && diff * 10 > p->last_sent_target_ns) {
        if (p->last_target_update_ns == 0 || (now_ns >= p->last_target_update_ns && (now_ns - p->last_target_update_ns) >= UPDATE_INTERVAL_NS)) {
            should_update = 1;
            p->last_sent_target_ns = want_target;
            p->last_target_update_ns = now_ns;
        }
    }

    out->target_ns = want_target;
    out->should_update_target = should_update;
    out->prefer_power_efficiency = tf_adpf_policy_want_eff(p);
    out->decode_use_perf_cluster = (p->decode_pin_mode == TF_PIN_AUTO && p->is_warm) ? 1 : 0;
}

static inline void tf_adpf_policy_step(TfAdpfPolicy *p, int64_t step_wall_ns, uint32_t tokens_emitted,
                                       float pace_tps, int thermal_status, float headroom,
                                       uint64_t now_ns, TfAdpfDecision *out) {
    tf_adpf_policy_step_paced(p, step_wall_ns, tokens_emitted, pace_tps, 0,
                              thermal_status, headroom, now_ns, out);
}

/* ---------- Closed-loop thermal pacing + fixed step sleep / step target ---------- */

typedef struct {
    int enabled;                 /* 1 = closed-loop thermal PI controller active */
    int64_t fixed_sleep_ns;      /* constant sleep after each decode step (0 = off) */
    int64_t fixed_target_ns;     /* target wall period per decode step (0 = off) */
    int64_t fixed_read_pause_ns; /* constant pause between prefill chunks (0 = off) */
    float target_temp_c;         /* skin/battery temperature threshold in C (0 = ignore) */
    float target_headroom;       /* thermal headroom threshold 0..1 (0 = ignore) */
    int64_t max_sleep_ns;        /* upper clamp on closed-loop inter-step sleep */
    int64_t max_read_pause_ns;   /* upper clamp on closed-loop inter-chunk pause */
    double kp;                   /* proportional gain */
    double ki;                   /* integral gain (per second) */
    double integral;             /* anti-windup state in [0.0, 1.0] */
    double control_u;            /* latest control output in [0.0, 1.0] */
    uint64_t last_ctrl_ns;       /* monotonic timestamp of last PI update */
    uint64_t last_sleep_ns;
    uint64_t last_read_pause_ns;
} TfThermalPacer;

static inline void tf_thermal_pacer_init(TfThermalPacer *tp,
                                         int enabled,
                                         int64_t fixed_sleep_ns,
                                         int64_t fixed_target_ns,
                                         int64_t fixed_read_pause_ns,
                                         float target_temp_c,
                                         float target_headroom,
                                         int64_t max_sleep_ns,
                                         int64_t max_read_pause_ns) {
    memset(tp, 0, sizeof(*tp));
    tp->enabled = enabled ? 1 : 0;
    tp->fixed_sleep_ns = tf_adpf_clamp_i64(fixed_sleep_ns, 0LL, 1000000000LL);
    tp->fixed_target_ns = tf_adpf_clamp_i64(fixed_target_ns, 0LL, 2000000000LL);
    tp->fixed_read_pause_ns = tf_adpf_clamp_i64(fixed_read_pause_ns, 0LL, 10000000000LL);
    tp->target_temp_c = (isfinite(target_temp_c) && target_temp_c >= 25.0f && target_temp_c <= 60.0f)
            ? target_temp_c : 0.0f;
    tp->target_headroom = (isfinite(target_headroom) && target_headroom >= 0.40f && target_headroom <= 0.98f)
            ? target_headroom : 0.0f;
    tp->max_sleep_ns = (max_sleep_ns > 0)
            ? tf_adpf_clamp_i64(max_sleep_ns, 10000000LL, 1000000000LL)
            : 250000000LL;
    tp->max_read_pause_ns = (max_read_pause_ns >= 0)
            ? tf_adpf_clamp_i64(max_read_pause_ns, 0LL, 5000000000LL)
            : 1200000000LL;
    tp->kp = 0.35;
    tp->ki = 0.04;
}

static inline int tf_thermal_pacer_active(const TfThermalPacer *tp) {
    return tp->enabled || tp->fixed_sleep_ns > 0 || tp->fixed_target_ns > 0 || tp->fixed_read_pause_ns > 0;
}

static inline double tf_thermal_pacer_error(const TfThermalPacer *tp,
                                            int thermal_status,
                                            float headroom,
                                            float temp_c) {
    int have_sig = 0;
    double err = -1.5;

    if (tp->target_temp_c > 0.0f && isfinite(temp_c) && temp_c > 0.0f && temp_c < 110.0f) {
        double e_t = ((double)temp_c - (double)tp->target_temp_c) / 3.0;
        if (!have_sig || e_t > err) err = e_t;
        have_sig = 1;
    }
    if (tp->target_headroom > 0.0f && isfinite(headroom) && headroom >= 0.0f) {
        double e_h = ((double)headroom - (double)tp->target_headroom) / 0.12;
        if (!have_sig || e_h > err) err = e_h;
        have_sig = 1;
    }
    if (!have_sig) {
        /* Fallback when neither skin/battery temperature nor headroom is available (e.g. API < 30). */
        if (thermal_status >= 3) err = 0.85;
        else if (thermal_status >= 2) err = 0.35;
        else if (thermal_status == 1) err = 0.0;
        else err = -0.5;
    } else {
        /* Safety floor from Android thermal status regardless of sensor calibration. */
        if (thermal_status >= 3 && err < 0.80) err = 0.80;
        else if (thermal_status >= 2 && err < 0.30) err = 0.30;
    }
    return tf_adpf_clamp_d(err, -1.5, 1.5);
}

static inline void tf_thermal_pacer_update_pi(TfThermalPacer *tp,
                                              int thermal_status,
                                              float headroom,
                                              float temp_c,
                                              uint64_t now_ns) {
    if (!tp->enabled) {
        tp->control_u = 0.0;
        return;
    }
    const double err = tf_thermal_pacer_error(tp, thermal_status, headroom, temp_c);
    if (tp->last_ctrl_ns == 0) {
        tp->last_ctrl_ns = now_ns;
        tp->control_u = tf_adpf_clamp_d(tp->kp * err, 0.0, 1.0);
        return;
    }
    if (now_ns < tp->last_ctrl_ns) return;
    double dt_s = (double)(now_ns - tp->last_ctrl_ns) / 1e9;
    if (dt_s < 0.5) return; /* match ~1-2 s thermal telemetry cadence */
    if (dt_s > 5.0) dt_s = 5.0;
    tp->last_ctrl_ns = now_ns;

    /* Deadband +/- 0.06 (~0.18 C or ~0.007 headroom) holds integral steady to avoid oscillation. */
    if (err > 0.06 || err < -0.06) {
        tp->integral = tf_adpf_clamp_d(tp->integral + tp->ki * err * dt_s, 0.0, 1.0);
    }
    tp->control_u = tf_adpf_clamp_d(tp->integral + tp->kp * err, 0.0, 1.0);
}

static inline uint64_t tf_thermal_pacer_step(TfThermalPacer *tp,
                                             int64_t step_compute_ns,
                                             int thermal_status,
                                             float headroom,
                                             float temp_c,
                                             uint64_t now_ns) {
    tf_thermal_pacer_update_pi(tp, thermal_status, headroom, temp_c, now_ns);

    uint64_t sleep_ns = 0;
    if (tp->enabled && tp->control_u > 0.001) {
        uint64_t cl = (uint64_t)(tp->control_u * (double)tp->max_sleep_ns);
        if (cl > sleep_ns) sleep_ns = cl;
    }
    if (tp->fixed_sleep_ns > 0 && (uint64_t)tp->fixed_sleep_ns > sleep_ns) {
        sleep_ns = (uint64_t)tp->fixed_sleep_ns;
    }
    if (tp->fixed_target_ns > 0 && step_compute_ns >= 0 && tp->fixed_target_ns > step_compute_ns) {
        uint64_t rem = (uint64_t)(tp->fixed_target_ns - step_compute_ns);
        if (rem > sleep_ns) sleep_ns = rem;
    }
    tp->last_sleep_ns = sleep_ns;
    return sleep_ns;
}

static inline uint64_t tf_thermal_pacer_prefill_chunk(TfThermalPacer *tp,
                                                      int thermal_status,
                                                      float headroom,
                                                      float temp_c,
                                                      uint64_t now_ns) {
    tf_thermal_pacer_update_pi(tp, thermal_status, headroom, temp_c, now_ns);

    uint64_t pause_ns = 0;
    if (tp->enabled && tp->control_u > 0.001 && tp->max_read_pause_ns > 0) {
        uint64_t cl = (uint64_t)(tp->control_u * (double)tp->max_read_pause_ns);
        if (cl > pause_ns) pause_ns = cl;
    }
    if (tp->fixed_read_pause_ns > 0 && (uint64_t)tp->fixed_read_pause_ns > pause_ns) {
        pause_ns = (uint64_t)tp->fixed_read_pause_ns;
    }
    tp->last_read_pause_ns = pause_ns;
    return pause_ns;
}

#endif /* TF_VK_ADPF_POLICY_H */
