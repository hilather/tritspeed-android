/*
 * Host C unit tests for in-budget reasoning reserve, presence penalty, and BF16 dry_penalty.comp math.
 * Mirrors:
 *   - engine/vulkan_m1/think_reserve.zig (PR 70 rule table + reasoning state + MTP draft capping)
 *   - engine/vulkan_m1/dry.zig (presence penalty vs llama.cpp reference + DRY/presence merge)
 *   - engine/vulkan_m1/shaders/dry_penalty.comp (BF16 in-place subtraction & clamping)
 */
#undef NDEBUG /* desk: zig cc -O2 defines NDEBUG, which compiled every assert out */
#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define QWEN4_THINK_OPEN  248068u
#define QWEN4_THINK_CLOSE 248069u
#define MAX_WINDOW        4096u
#define MAX_PENALTY       1.0e6f

static uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7fffu + lsb;
    return (uint16_t)((u + rounding_bias) >> 16);
}

static float bf16_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

typedef struct {
    uint32_t token_id;
    float penalty;
} PenaltyEntry;

static int cmp_entry_tid(const void *a, const void *b) {
    uint32_t ta = ((const PenaltyEntry *)a)->token_id;
    uint32_t tb = ((const PenaltyEntry *)b)->token_id;
    return (ta < tb) ? -1 : (ta > tb ? 1 : 0);
}

/* Reference implementation of dry_penalty.comp */
static void apply_penalty_bf16(uint16_t *logits, uint32_t vocab, const PenaltyEntry *entries, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        uint32_t tid = entries[i].token_id;
        if (tid >= vocab) continue;
        float v = bf16_to_f32(logits[tid]) - entries[i].penalty;
        if (v < -3.3e38f) v = -3.3e38f;
        if (v >  3.3e38f) v =  3.3e38f;
        logits[tid] = f32_to_bf16_rne(v);
    }
}

/* Reserve rule (PR 70 / think_reserve.zig) */
static size_t effective_reserve(uint32_t reserve_tokens, size_t budget) {
    if (reserve_tokens == 0 || budget <= 1) return 0;
    size_t quarter = budget / 4;
    if (quarter < 1) quarter = 1;
    return (reserve_tokens < quarter) ? (size_t)reserve_tokens : quarter;
}

static bool prompt_opens_think(const uint32_t *ids, size_t len, uint32_t open_id, uint32_t close_id) {
    for (size_t i = len; i-- > 0; ) {
        if (ids[i] == open_id) return true;
        if (ids[i] == close_id) return false;
    }
    return false;
}

static void test_reserve_table(void) {
    assert(effective_reserve(16, 64) == 16);
    assert(64 - effective_reserve(16, 64) == 48);
    assert(effective_reserve(0, 64) == 0);
    assert(effective_reserve(100, 64) == 16);
    assert(64 - effective_reserve(100, 64) == 48);
    assert(effective_reserve(1024, 8192) == 1024);
    assert(8192 - effective_reserve(1024, 8192) == 7168);
    assert(effective_reserve(1024, 1000) == 250);
    assert(effective_reserve(1024, 2) == 1);
    assert(effective_reserve(1024, 1) == 0);
    assert(effective_reserve(1024, 0) == 0);

    const uint32_t p_open[]   = { 10, QWEN4_THINK_OPEN, 198 };
    const uint32_t p_closed[] = { 10, QWEN4_THINK_OPEN, 198, QWEN4_THINK_CLOSE, 198 };
    const uint32_t p_plain[]  = { 10, 20, 30 };
    assert(prompt_opens_think(p_open, 3, QWEN4_THINK_OPEN, QWEN4_THINK_CLOSE));
    assert(!prompt_opens_think(p_closed, 5, QWEN4_THINK_OPEN, QWEN4_THINK_CLOSE));
    assert(!prompt_opens_think(p_plain, 3, QWEN4_THINK_OPEN, QWEN4_THINK_CLOSE));
}

static void test_presence_and_bf16_identity(void) {
    const uint32_t vocab = 256;
    uint16_t base[256], got[256], ref[256];
    for (uint32_t t = 0; t < vocab; ++t) {
        float v = ((float)t - 128.0f) * 0.1f;
        base[t] = f32_to_bf16_rne(v);
    }

    /* Flags-off identity: 0 entries leaves logits bit-identical */
    memcpy(got, base, sizeof(base));
    apply_penalty_bf16(got, vocab, NULL, 0);
    assert(memcmp(got, base, sizeof(base)) == 0);

    /* History of 80 tokens: first 16 are outside the 64-token llama.cpp window */
    uint32_t hist[80];
    for (uint32_t i = 0; i < 16; ++i) hist[i] = i;          /* outside window */
    for (uint32_t i = 16; i < 80; ++i) hist[i] = 100u + (i % 10u); /* 10 distinct tokens, repeated 6-7x */

    /* Reference llama.cpp presence penalty (window = 64, penalty = 0.15) */
    memcpy(ref, base, sizeof(base));
    bool seen[256] = { false };
    for (uint32_t i = 80 - 64; i < 80; ++i) seen[hist[i]] = true;
    for (uint32_t t = 0; t < vocab; ++t) {
        if (seen[t]) {
            ref[t] = f32_to_bf16_rne(bf16_to_f32(ref[t]) - 0.15f);
        }
    }

    /* Deduplicated sparse entries as prepared by dry.zig */
    PenaltyEntry entries[64];
    size_t n_ent = 0;
    bool added[256] = { false };
    for (uint32_t i = 80 - 64; i < 80; ++i) {
        uint32_t tid = hist[i];
        if (!added[tid]) {
            added[tid] = true;
            entries[n_ent].token_id = tid;
            entries[n_ent].penalty = 0.15f;
            n_ent++;
        }
    }
    qsort(entries, n_ent, sizeof(PenaltyEntry), cmp_entry_tid);
    assert(n_ent == 10);

    memcpy(got, base, sizeof(base));
    apply_penalty_bf16(got, vocab, entries, n_ent);
    assert(memcmp(got, ref, sizeof(ref)) == 0);
    /* Tokens outside window must be bit-identical to base */
    for (uint32_t t = 0; t < 16; ++t) {
        assert(got[t] == base[t]);
    }
    /* At least one penalized token must actually change in BF16 */
    int changed = 0;
    for (uint32_t t = 100; t < 110; ++t) {
        if (got[t] != base[t]) changed++;
    }
    assert(changed == 10);
}

int main(void) {
    test_reserve_table();
    test_presence_and_bf16_identity();
    printf("think_reserve_presence_test OK\n");
    return 0;
}
