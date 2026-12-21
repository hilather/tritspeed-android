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

static inline void tf_adpf_policy_init(TfAdpfPolicy *p, int64_t explicit_target_ns,
                                       int thermal_eff_enabled, TfPinMode decode_pin_mode) {
    memset(p, 0, sizeof(*p));
    p->explicit_target_ns = explicit_target_ns;
    p->current_target_ns = (explicit_target_ns > 0)
            ? tf_adpf_clamp_i64(explicit_target_ns, 20000000LL, 1000000000LL)
            : 120000000LL; /* 120 ms default initial target (typical warm 2-token step) */
    p->last_sent_target_ns = p->current_target_ns;
    p->thermal_eff_enabled = thermal_eff_enabled ? 1 : 0;
    p->decode_pin_mode = decode_pin_mode;
}

static inline void tf_adpf_policy_step(TfAdpfPolicy *p, int64_t step_wall_ns, uint32_t tokens_emitted,
                                       float pace_tps, int thermal_status, float headroom,
                                       uint64_t now_ns, TfAdpfDecision *out) {
    const int64_t MIN_TARGET_NS = 40000000LL;   /* 40 ms */
    const int64_t MAX_TARGET_NS = 400000000LL;  /* 400 ms */
    const uint64_t UPDATE_INTERVAL_NS = 2000000000ULL; /* 2 s */

    /* Thermal hysteresis: enter warm at MODERATE (>=2) or headroom >= 0.85; exit at <= LIGHT (<=1) & headroom <= 0.75. */
    const int hr_valid = !isnan(headroom) && headroom >= 0.0f;
    if (!p->is_warm) {
        if (thermal_status >= 2 || (hr_valid && headroom >= 0.85f)) {
            p->is_warm = 1;
        }
    } else {
        if (thermal_status <= 1 && (!hr_valid || headroom <= 0.75f)) {
            p->is_warm = 0;
        }
    }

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
    } else if (pace_tps > 0.1f && tokens_emitted > 0) {
        double paced = ((double)tokens_emitted * 1e9) / (double)pace_tps;
        want_target = tf_adpf_clamp_i64((int64_t)paced, MIN_TARGET_NS, 500000000LL);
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
    out->prefer_power_efficiency = (p->thermal_eff_enabled && p->is_warm) ? 1 : 0;
    out->decode_use_perf_cluster = (p->decode_pin_mode == TF_PIN_AUTO && p->is_warm) ? 1 : 0;
}

#endif /* TF_VK_ADPF_POLICY_H */
