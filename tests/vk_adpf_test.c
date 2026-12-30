#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "../engine/vulkan_m1/vk_adpf_policy.h"

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg); \
        return 1; \
    } \
} while (0)

int main(void) {
    /* 1. S26 2-cluster topology: 6x Perf (3.63 GHz) + 2x Prime (4.74 GHz) */
    uint32_t s26_freqs[8] = {
        3628800, 3628800, 3628800, 3628800, 3628800, 3628800,
        4742400, 4742400
    };
    TfCpuTopology s26;
    tf_adpf_classify_cpus(s26_freqs, 8, &s26);
    CHECK(s26.all_mask == 0xFFULL, "s26 all_mask");
    CHECK(s26.prime_mask == 0xC0ULL, "s26 prime_mask cpu6-7");
    CHECK(s26.perf_mask == 0x3FULL, "s26 perf_mask cpu0-5");
    CHECK(s26.nonprime_mask == 0x3FULL, "s26 nonprime_mask cpu0-5");

    /* 2. 3-cluster topology (4 Little + 3 Big + 1 Prime) */
    uint32_t tri_freqs[8] = {
        2000000, 2000000, 2000000, 2000000,
        3100000, 3100000, 3100000,
        3800000
    };
    TfCpuTopology tri;
    tf_adpf_classify_cpus(tri_freqs, 8, &tri);
    CHECK(tri.prime_mask == 0x80ULL, "3-cluster prime cpu7");
    CHECK(tri.perf_mask == 0x70ULL, "3-cluster perf cpu4-6 (avoids little)");
    CHECK(tri.nonprime_mask == 0x7FULL, "3-cluster nonprime cpu0-6");

    /* 3. Homogeneous / missing freqs fallback */
    uint32_t zero_freqs[4] = { 0, 0, 0, 0 };
    TfCpuTopology hom;
    tf_adpf_classify_cpus(zero_freqs, 4, &hom);
    CHECK(hom.prime_mask == 0xFULL && hom.perf_mask == 0xFULL, "homogeneous fallback");

    /* 4. Pin spec parsing */
    uint64_t mask = 0;
    CHECK(tf_adpf_parse_pin_spec(NULL, &s26, &mask) == TF_PIN_OFF && mask == 0, "null -> off");
    CHECK(tf_adpf_parse_pin_spec("off", &s26, &mask) == TF_PIN_OFF && mask == 0, "off -> off");
    CHECK(tf_adpf_parse_pin_spec("prime", &s26, &mask) == TF_PIN_PRIME && mask == 0xC0ULL, "prime -> 6-7");
    CHECK(tf_adpf_parse_pin_spec("PERF", &s26, &mask) == TF_PIN_PERF && mask == 0x3FULL, "PERF -> 0-5");
    CHECK(tf_adpf_parse_pin_spec("auto", &s26, &mask) == TF_PIN_AUTO && mask == 0xC0ULL, "auto starts on prime");
    CHECK(tf_adpf_parse_pin_spec("6,7", &s26, &mask) == TF_PIN_CUSTOM && mask == 0xC0ULL, "custom 6,7");
    CHECK(tf_adpf_parse_pin_spec("0-3,6", &s26, &mask) == TF_PIN_CUSTOM && mask == 0x4FULL, "custom 0-3,6");
    CHECK(tf_adpf_parse_pin_spec("5-2", &s26, &mask) == TF_PIN_OFF, "reversed range rejected");
    CHECK(tf_adpf_parse_pin_spec("99", &s26, &mask) == TF_PIN_OFF, "out-of-range cpu rejected");
    CHECK(tf_adpf_parse_pin_spec("1,", &s26, &mask) == TF_PIN_OFF, "trailing comma rejected");

    /* 5. Adaptive target EMA, outlier clamping, and thermal hysteresis */
    TfAdpfPolicy pol;
    tf_adpf_policy_init(&pol, 0, 1, TF_PIN_AUTO);
    TfAdpfDecision dec;
    uint64_t t = 1000000000ULL;

    /* 6 steady cool steps at 150 ms -> target adapts near 0.92 * 150 ms = ~138 ms */
    for (int i = 0; i < 6; ++i) {
        t += 500000000ULL;
        tf_adpf_policy_step(&pol, 150000000LL, 2, 0.0f, 0, 0.40f, t, &dec);
    }
    CHECK(dec.target_ns >= 130000000LL && dec.target_ns <= 145000000LL, "cool adaptive target near 138 ms");
    CHECK(dec.prefer_power_efficiency == 0 && dec.decode_use_perf_cluster == 0, "cool -> no eff, stay prime");

    /* Single huge 2-second stall outlier does not explode target */
    t += 500000000ULL;
    tf_adpf_policy_step(&pol, 2000000000LL, 2, 0.0f, 0, 0.40f, t, &dec);
    CHECK(dec.target_ns < 200000000LL, "outlier clamped");

    /* Entering MODERATE / headroom >= 0.85 triggers warm mode: power efficiency + auto perf fallback */
    t += 3000000000ULL;
    tf_adpf_policy_step(&pol, 150000000LL, 2, 0.0f, 2, 0.86f, t, &dec);
    CHECK(dec.prefer_power_efficiency == 1 && dec.decode_use_perf_cluster == 1, "warm -> eff + perf cluster");
    CHECK(dec.target_ns > 150000000LL, "warm relaxes target above EMA");

    /* Hysteresis: LIGHT with headroom 0.80 stays warm (no flip-flopping) */
    t += 500000000ULL;
    tf_adpf_policy_step(&pol, 150000000LL, 2, 0.0f, 1, 0.80f, t, &dec);
    CHECK(dec.prefer_power_efficiency == 1 && dec.decode_use_perf_cluster == 1, "hysteresis holds warm at 0.80");

    /* Cooled down: LIGHT with headroom 0.72 exits warm */
    t += 3000000000ULL;
    tf_adpf_policy_step(&pol, 150000000LL, 2, 0.0f, 1, 0.72f, t, &dec);
    CHECK(dec.prefer_power_efficiency == 0 && dec.decode_use_perf_cluster == 0, "cooled down exits warm");

    /* 6. Pace cap overrides adaptive target cleanly (2 tokens at 8 tok/s -> 250 ms) */
    t += 3000000000ULL;
    tf_adpf_policy_step(&pol, 150000000LL, 2, 8.0f, 0, 0.50f, t, &dec);
    CHECK(dec.target_ns == 250000000LL, "pace cap 8 tok/s for 2 toks -> 250 ms");
    CHECK(dec.should_update_target == 1, "significant target shift triggers update");

    /* 7. Explicit target override stays locked */
    TfAdpfPolicy exp_pol;
    tf_adpf_policy_init(&exp_pol, 90000000LL, 0, TF_PIN_OFF);
    tf_adpf_policy_step(&exp_pol, 200000000LL, 2, 0.0f, 3, 0.95f, t, &dec);
    CHECK(dec.target_ns == 90000000LL, "explicit target stays fixed");
    CHECK(dec.prefer_power_efficiency == 0, "thermal_eff=0 disables power efficiency toggle");

    /* 8. Power-efficiency modes: off / auto / always + prefill thermal-only update */
    CHECK(tf_adpf_parse_eff_mode("off", TF_ADPF_EFF_AUTO) == TF_ADPF_EFF_OFF, "eff off");
    CHECK(tf_adpf_parse_eff_mode("auto", TF_ADPF_EFF_OFF) == TF_ADPF_EFF_AUTO, "eff auto");
    CHECK(tf_adpf_parse_eff_mode("on", TF_ADPF_EFF_OFF) == TF_ADPF_EFF_ALWAYS, "eff on");
    CHECK(tf_adpf_parse_eff_mode("ALWAYS", TF_ADPF_EFF_OFF) == TF_ADPF_EFF_ALWAYS, "eff always");

    TfAdpfPolicy eff_pol;
    tf_adpf_policy_init(&eff_pol, 0, 1, TF_PIN_AUTO);
    tf_adpf_policy_set_eff_mode(&eff_pol, TF_ADPF_EFF_ALWAYS);
    tf_adpf_policy_thermal_only(&eff_pol, 0, 0.25f, &dec);
    CHECK(dec.prefer_power_efficiency == 1, "always eff on even when cool");
    CHECK(dec.decode_use_perf_cluster == 0, "cool stays on prime");
    CHECK(eff_pol.steps_seen == 0 && eff_pol.ema_step_ns == 0.0, "prefill thermal-only does not pollute decode EMA");

    /* Custom headroom thresholds (warm=0.78, cool=0.70) */
    tf_adpf_policy_set_headroom_thresholds(&eff_pol, 0.78f, 0.70f);
    tf_adpf_policy_thermal_only(&eff_pol, 1, 0.79f, &dec);
    CHECK(dec.decode_use_perf_cluster == 1, "custom warm threshold triggers perf cluster");
    tf_adpf_policy_thermal_only(&eff_pol, 1, 0.68f, &dec);
    CHECK(dec.decode_use_perf_cluster == 0, "custom cool threshold restores prime");

    /* Paced target feeds into ADPF target duration when explicit target & pace_tps are unset */
    t += 3000000000ULL;
    tf_adpf_policy_step_paced(&eff_pol, 80000000LL, 2, 0.0f, 180000000LL, 0, 0.50f, t, &dec);
    CHECK(dec.target_ns == 180000000LL, "paced target couples into ADPF target duration");
    CHECK(dec.should_update_target == 1, "paced target shift triggers ADPF update");

    /* When both pace_tps and paced_target_ns are active, ADPF uses the slower (larger) target */
    t += 3000000000ULL;
    tf_adpf_policy_step_paced(&eff_pol, 80000000LL, 2, 12.0f, 260000000LL, 2, 0.88f, t, &dec);
    CHECK(dec.target_ns == 260000000LL, "slower paced_target_ns wins over faster pace_tps");
    t += 3000000000ULL;
    tf_adpf_policy_step_paced(&eff_pol, 80000000LL, 2, 6.0f, 180000000LL, 2, 0.88f, t, &dec);
    CHECK(dec.target_ns >= 330000000LL && dec.target_ns <= 340000000LL, "slower pace_tps wins over faster paced_target_ns");

    /* Non-finite pace_tps (INFINITY/NaN) is ignored safely instead of clamping to 40 ms */
    t += 3000000000ULL;
    tf_adpf_policy_step_paced(&eff_pol, 80000000LL, 2, INFINITY, 200000000LL, 0, 0.50f, t, &dec);
    CHECK(dec.target_ns == 200000000LL, "INFINITY pace_tps ignored in favor of paced_target_ns");

    /* 9. Sustained-clock preset parsing & defaults */
    CHECK(tf_adpf_parse_sustained_preset(NULL) == TF_SUSTAINED_OFF, "preset null -> off");
    CHECK(tf_adpf_parse_sustained_preset("off") == TF_SUSTAINED_OFF, "preset off");
    CHECK(tf_adpf_parse_sustained_preset("adpf") == TF_SUSTAINED_ADPF, "preset adpf");
    CHECK(tf_adpf_parse_sustained_preset("adpf_eff") == TF_SUSTAINED_ADPF_EFF, "preset adpf_eff");
    CHECK(tf_adpf_parse_sustained_preset("thermal") == TF_SUSTAINED_THERMAL, "preset thermal");
    CHECK(tf_adpf_parse_sustained_preset("cool") == TF_SUSTAINED_COOL, "preset cool");
    TfSustainedConfig cfg;
    tf_adpf_preset_defaults(TF_SUSTAINED_OFF, &cfg);
    CHECK(cfg.adpf_on == 0 && cfg.thermal_pace_on == 0 && cfg.fixed_target_ns == 0, "off preset disables all");
    tf_adpf_preset_defaults(TF_SUSTAINED_THERMAL, &cfg);
    CHECK(cfg.adpf_on == 1 && cfg.eff_mode == TF_ADPF_EFF_ALWAYS && cfg.thermal_pace_on == 1
          && cfg.target_temp_c == 40.0f && fabsf(cfg.target_headroom - 0.80f) < 1e-4f, "thermal preset defaults");
    tf_adpf_preset_defaults(TF_SUSTAINED_COOL, &cfg);
    CHECK(cfg.adpf_on == 1 && cfg.fixed_target_ns == 160000000LL && cfg.fixed_read_pause_ns == 400000000LL,
          "cool preset defaults");

    /* 10. Fixed step sleep & fixed step target pacer */
    TfThermalPacer fixed_tp;
    tf_thermal_pacer_init(&fixed_tp, 0, 20000000LL, 140000000LL, 300000000LL, 0.0f, 0.0f, 250000000LL, 1200000000LL);
    CHECK(tf_thermal_pacer_active(&fixed_tp) == 1, "fixed pacer active");
    uint64_t s_fast = tf_thermal_pacer_step(&fixed_tp, 80000000LL, 0, 0.30f, 35.0f, t);
    CHECK(s_fast == 60000000ULL, "80 ms compute with 140 ms target -> 60 ms sleep");
    uint64_t s_slow = tf_thermal_pacer_step(&fixed_tp, 160000000LL, 0, 0.30f, 35.0f, t + 1000000000ULL);
    CHECK(s_slow == 20000000ULL, "160 ms compute falls back to fixed_sleep=20 ms");
    uint64_t rp_fixed = tf_thermal_pacer_prefill_chunk(&fixed_tp, 0, 0.30f, 35.0f, t + 2000000000ULL);
    CHECK(rp_fixed == 300000000ULL, "fixed read pause 300 ms");

    /* 11. Closed-loop thermal PI pacer: cool -> heat -> steady -> clamp -> cool recovery */
    TfThermalPacer cl;
    tf_thermal_pacer_init(&cl, 1, 0, 0, 0, 40.0f, 0.80f, 250000000LL, 1200000000LL);
    uint64_t t_cl = 10000000000ULL;

    /* Cool phone: zero sleep and zero read pause */
    uint64_t sl0 = tf_thermal_pacer_step(&cl, 80000000LL, 0, 0.40f, 35.0f, t_cl);
    CHECK(sl0 == 0ULL, "cool phone -> 0 sleep");
    uint64_t rp0 = tf_thermal_pacer_prefill_chunk(&cl, 0, 0.40f, 35.0f, t_cl + 1000000000ULL);
    CHECK(rp0 == 0ULL, "cool phone -> 0 read pause");

    /* Sustained 41.5 C (err = +0.5): ramps sleep smoothly and rises monotonically */
    t_cl += 2000000000ULL;
    uint64_t sl1 = tf_thermal_pacer_step(&cl, 80000000LL, 1, 0.78f, 41.5f, t_cl);
    CHECK(sl1 > 30000000ULL && sl1 < 120000000ULL, "41.5 C ramps moderate sleep");
    t_cl += 2000000000ULL;
    uint64_t sl2 = tf_thermal_pacer_step(&cl, 80000000LL, 1, 0.78f, 41.5f, t_cl);
    CHECK(sl2 > sl1, "integral increases sleep while above target temp");

    /* Deadband at 40.1 C (err = +0.033 < 0.06): integral holds steady */
    double saved_i = cl.integral;
    t_cl += 2000000000ULL;
    (void)tf_thermal_pacer_step(&cl, 80000000LL, 1, 0.79f, 40.1f, t_cl);
    CHECK(fabs(cl.integral - saved_i) < 1e-9, "deadband holds integral steady");

    /* Long severe heat spike clamps cleanly at max_sleep_ns and max_read_pause_ns */
    for (int i = 0; i < 20; ++i) {
        t_cl += 2000000000ULL;
        (void)tf_thermal_pacer_step(&cl, 80000000LL, 3, 0.95f, 45.0f, t_cl);
    }
    CHECK(cl.last_sleep_ns == 250000000ULL, "anti-windup clamps decode sleep at 250 ms");
    t_cl += 2000000000ULL;
    uint64_t rp_hot = tf_thermal_pacer_prefill_chunk(&cl, 3, 0.95f, 45.0f, t_cl);
    CHECK(rp_hot == 1200000000ULL, "anti-windup clamps read pause at 1200 ms");

    /* Cool down back to 35 C: integral unwinds cleanly back to 0 sleep */
    for (int i = 0; i < 25; ++i) {
        t_cl += 2000000000ULL;
        (void)tf_thermal_pacer_step(&cl, 80000000LL, 0, 0.40f, 35.0f, t_cl);
    }
    CHECK(cl.last_sleep_ns == 0ULL && cl.integral == 0.0, "cooled down unwinds to 0 sleep");

    /* 12. Headroom-only fallback when skin temp is NaN (untrusted_app without sysfs) */
    TfThermalPacer hr_only;
    tf_thermal_pacer_init(&hr_only, 1, 0, 0, 0, 40.0f, 0.80f, 250000000LL, 1200000000LL);
    uint64_t sl_hr_cool = tf_thermal_pacer_step(&hr_only, 80000000LL, 0, 0.50f, NAN, t_cl);
    CHECK(sl_hr_cool == 0ULL, "NaN temp + cool headroom -> 0 sleep");
    uint64_t sl_hr_hot = tf_thermal_pacer_step(&hr_only, 80000000LL, 2, 0.92f, NAN, t_cl + 2000000000ULL);
    CHECK(sl_hr_hot > 50000000ULL, "NaN temp + 0.92 headroom throttles via headroom fallback");

    /* 13. Status-only fallback when both temp and headroom are NaN (API < 30) */
    TfThermalPacer st_only;
    tf_thermal_pacer_init(&st_only, 1, 0, 0, 0, 40.0f, 0.80f, 250000000LL, 1200000000LL);
    uint64_t sl_st = tf_thermal_pacer_step(&st_only, 80000000LL, 3, NAN, NAN, t_cl);
    CHECK(sl_st > 50000000ULL, "status SEVERE throttles even with NaN temp and NaN headroom");

    /* 14. Substring helper check */
    CHECK(tf_ascii_contains_ci("quiet-therm-adc", "QUIET") == 1, "contains_ci match");
    CHECK(tf_ascii_contains_ci("cpu-0-0", "skin") == 0, "contains_ci non-match");

    printf("vk_adpf_test: OK\n");
    return 0;
}
