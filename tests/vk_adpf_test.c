#include <math.h>
#include <stdio.h>
#include <string.h>
#include "../engine/vulkan_m1/vk_adpf_policy.h"

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

int main(void) {
    /* 1. 2-cluster S26 topology (Snapdragon 8 Elite Gen 5: 6x 3.63 GHz + 2x 4.74 GHz) */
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

    printf("vk_adpf_test: OK\n");
    return 0;
}
