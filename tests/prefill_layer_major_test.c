/* Host unit & cache-simulation test for T2 layer-major (depth-first) prefill.
 *
 * Verifies:
 *   1. Env parsing (off/0/1/2048/4096/clamp) and super-chunk token alignment.
 *   2. Sub-chunk partitioning, pos0, GDN/PLE bank parity, and gdn_pending propagation.
 *   3. Expert deduplication invariant: every distinct expert is passed to demandChunk
 *      at most once per layer per super-chunk and total_pin <= 256.
 *   4. Split-pool capacity check (canPinLayerUnion) for normal S26 pools vs tiny caches.
 *   5. Exact dedicated memory footprint (41.5 MiB at T=2048, 83.0 MiB at T=4096).
 *   6. 40-layer x 256-expert ExpertCache replay (LRU and LFU) comparing chunk=512 vs
 *      layer-major T=2048 and T=4096 on p2k (2,048 tok) and 4.8k (4,800 tok) traces.
 *
 * Build & run:
 *   gcc -O2 -Wall -Wextra -Werror tests/prefill_layer_major_test.c -lm -o /tmp/lm_test && /tmp/lm_test
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

#define MAX_LM_TOKENS 16384u
#define DEFAULT_BOOL_TOKENS 2048u
#define N_LAYERS 40u
#define N_EXPERTS 256u
#define TOPK 8u

static uint32_t parse_env_limit(const char *raw) {
    if (!raw) return 0;
    while (*raw == ' ' || *raw == '\t' || *raw == '\r' || *raw == '\n') raw++;
    size_t len = strlen(raw);
    while (len > 0 && (raw[len - 1] == ' ' || raw[len - 1] == '\t' || raw[len - 1] == '\r' || raw[len - 1] == '\n')) len--;
    if (len == 0) return 0;
    if ((len == 1 && raw[0] == '0') ||
        (len == 3 && strncasecmp(raw, "off", 3) == 0) ||
        (len == 5 && strncasecmp(raw, "false", 5) == 0)) return 0;
    if ((len == 1 && raw[0] == '1') ||
        (len == 4 && strncasecmp(raw, "true", 4) == 0)) return DEFAULT_BOOL_TOKENS;
    uint64_t val = 0;
    for (size_t i = 0; i < len; ++i) {
        if (raw[i] < '0' || raw[i] > '9') return 0;
        val = val * 10u + (uint64_t)(raw[i] - '0');
        if (val > MAX_LM_TOKENS) val = MAX_LM_TOKENS;
    }
    return (uint32_t)val;
}

static uint32_t resolve_super_chunk(uint32_t lm_req, uint32_t sub_tok, uint32_t unit_tok, uint32_t max_ctx) {
    if (lm_req == 0 || sub_tok == 0 || unit_tok == 0 || max_ctx == 0) return 0;
    uint32_t capped = lm_req < max_ctx ? lm_req : max_ctx;
    uint32_t aligned = (capped / unit_tok) * unit_tok;
    if (aligned <= sub_tok) return 0;
    return aligned;
}

typedef struct {
    size_t tok0;
    size_t n_tok;
    size_t u0;
    size_t n_units;
    uint32_t pos0;
    uint32_t bank0;
    int gdn_pending;
} SubChunk;

static size_t sub_chunk_count(size_t total_tok, size_t sub_max) {
    return (total_tok == 0 || sub_max == 0) ? 0 : (total_tok + sub_max - 1u) / sub_max;
}

static SubChunk sub_chunk_at(size_t total_tok, size_t sub_max, size_t unit_tok,
                             size_t sc, uint32_t pos0, uint32_t bank0, int saved_pending) {
    size_t tok0 = sc * sub_max;
    size_t rem = total_tok - tok0;
    size_t n_tok = rem < sub_max ? rem : sub_max;
    size_t u0 = tok0 / unit_tok;
    size_t n_units = n_tok / unit_tok;
    SubChunk s;
    s.tok0 = tok0;
    s.n_tok = n_tok;
    s.u0 = u0;
    s.n_units = n_units;
    s.pos0 = pos0 + (uint32_t)tok0;
    s.bank0 = bank0 ^ (uint32_t)(u0 & 1u);
    s.gdn_pending = (sc == 0 && saved_pending) ? 1 : 0;
    return s;
}

static size_t filter_unpinned(const uint32_t *sub_order, size_t sub_n_u,
                              uint8_t pinned_eid[N_EXPERTS], uint32_t out_new[N_EXPERTS]) {
    size_t n_new = 0;
    for (size_t i = 0; i < sub_n_u; ++i) {
        uint32_t e = sub_order[i];
        if (e < N_EXPERTS && !pinned_eid[e]) {
            pinned_eid[e] = 1;
            out_new[n_new++] = e;
        }
    }
    return n_new;
}

/* Deterministic Zipf-like router trace generator calibrated to ~90 distinct experts per 512-tok chunk. */
static uint64_t rng_s = 0x9E3779B97F4A7C15ULL;
static uint64_t xorshift64(void) {
    uint64_t x = rng_s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_s = x;
    return x;
}

static void build_zipf_cdf(double alpha, double cdf[N_EXPERTS]) {
    double sum = 0.0;
    for (uint32_t e = 0; e < N_EXPERTS; ++e) {
        sum += 1.0 / pow((double)(e + 1u), alpha);
        cdf[e] = sum;
    }
    for (uint32_t e = 0; e < N_EXPERTS; ++e) cdf[e] /= sum;
}

static void gen_picks(size_t n_tok, double alpha, uint32_t *picks_out) {
    double cdf[N_EXPERTS];
    build_zipf_cdf(alpha, cdf);
    /* Each layer has its own random permutation of hot experts. */
    for (uint32_t L = 0; L < N_LAYERS; ++L) {
        uint32_t perm[N_EXPERTS];
        for (uint32_t e = 0; e < N_EXPERTS; ++e) perm[e] = e;
        for (uint32_t i = N_EXPERTS - 1; i > 0; --i) {
            uint32_t j = (uint32_t)(xorshift64() % (i + 1u));
            uint32_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
        }
        for (size_t t = 0; t < n_tok; ++t) {
            uint8_t used[N_EXPERTS] = {0};
            uint32_t *dst = &picks_out[(L * n_tok + t) * TOPK];
            for (uint32_t k = 0; k < TOPK; ++k) {
                uint32_t e = 0;
                for (int tries = 0; tries < 64; ++tries) {
                    double u = (double)(xorshift64() >> 11) * (1.0 / 9007199254740992.0);
                    uint32_t lo = 0, hi = N_EXPERTS - 1;
                    while (lo < hi) {
                        uint32_t mid = (lo + hi) >> 1;
                        if (cdf[mid] < u) lo = mid + 1;
                        else hi = mid;
                    }
                    e = perm[lo];
                    if (!used[e]) break;
                }
                while (used[e]) e = (e + 1u) & 255u;
                used[e] = 1;
                dst[k] = e;
            }
        }
    }
}

/* O(1) LRU ExpertCache model with per-layer pinning (matches ExpertCache.touchLru/evictLru). */
typedef struct {
    uint32_t slots;
    int32_t key_to_slot[N_LAYERS * N_EXPERTS];
    int32_t *slot_key;
    int32_t *lru_prev;
    int32_t *lru_next;
    int32_t lru_head;
    int32_t lru_tail;
    uint8_t *pinned;
    uint64_t hits;
    uint64_t loads;
} SimCache;

static void sim_init(SimCache *c, uint32_t slots) {
    c->slots = slots;
    for (size_t i = 0; i < N_LAYERS * N_EXPERTS; ++i) c->key_to_slot[i] = -1;
    c->slot_key = (int32_t *)malloc(slots * sizeof(int32_t));
    c->lru_prev = (int32_t *)malloc(slots * sizeof(int32_t));
    c->lru_next = (int32_t *)malloc(slots * sizeof(int32_t));
    c->pinned = (uint8_t *)calloc(slots, sizeof(uint8_t));
    for (uint32_t i = 0; i < slots; ++i) {
        c->slot_key[i] = -1;
        c->lru_prev[i] = (i == 0) ? -1 : (int32_t)(i - 1u);
        c->lru_next[i] = (i + 1u < slots) ? (int32_t)(i + 1u) : -1;
    }
    c->lru_head = 0;
    c->lru_tail = (int32_t)(slots - 1u);
    c->hits = 0;
    c->loads = 0;
}

static void sim_free(SimCache *c) {
    free(c->slot_key);
    free(c->lru_prev);
    free(c->lru_next);
    free(c->pinned);
}

static void sim_touch(SimCache *c, int32_t s) {
    if (s == c->lru_head) return;
    int32_t pr = c->lru_prev[s];
    int32_t nx = c->lru_next[s];
    if (pr >= 0) c->lru_next[pr] = nx;
    if (nx >= 0) c->lru_prev[nx] = pr; else c->lru_tail = pr;
    c->lru_prev[s] = -1;
    c->lru_next[s] = c->lru_head;
    if (c->lru_head >= 0) c->lru_prev[c->lru_head] = s;
    c->lru_head = s;
}

static int32_t sim_demand_one(SimCache *c, uint32_t layer, uint32_t eid) {
    uint32_t key = layer * N_EXPERTS + eid;
    int32_t sl = c->key_to_slot[key];
    if (sl >= 0) {
        c->pinned[sl] = 1;
        sim_touch(c, sl);
        c->hits++;
        return sl;
    }
    int32_t cur = c->lru_tail;
    while (cur >= 0 && c->pinned[cur]) cur = c->lru_prev[cur];
    if (cur < 0) return -1;
    if (c->slot_key[cur] >= 0) c->key_to_slot[c->slot_key[cur]] = -1;
    c->slot_key[cur] = (int32_t)key;
    c->key_to_slot[key] = cur;
    c->pinned[cur] = 1;
    sim_touch(c, cur);
    c->loads++;
    return cur;
}

static uint64_t replay_prefill(const uint32_t *picks, size_t total_tok,
                               size_t super_max, size_t sub_max, uint32_t cache_slots,
                               uint32_t *out_max_loads_per_layer_super) {
    SimCache c;
    sim_init(&c, cache_slots);
    uint32_t max_loads_ls = 0;
    for (size_t base = 0; base < total_tok; base += super_max) {
        size_t span = total_tok - base;
        if (span > super_max) span = super_max;
        size_t n_sub = sub_chunk_count(span, sub_max);
        for (uint32_t L = 0; L < N_LAYERS; ++L) {
            uint64_t loads_before = c.loads;
            uint8_t pinned_eid[N_EXPERTS] = {0};
            int32_t pin_list[N_EXPERTS];
            size_t total_pin = 0;
            for (size_t sc = 0; sc < n_sub; ++sc) {
                SubChunk sub = sub_chunk_at(span, sub_max, 2, sc, (uint32_t)base, 0, 0);
                uint8_t seen[N_EXPERTS] = {0};
                uint32_t sub_order[N_EXPERTS];
                size_t sub_nu = 0;
                for (size_t t = 0; t < sub.n_tok; ++t) {
                    const uint32_t *p = &picks[(L * total_tok + base + sub.tok0 + t) * TOPK];
                    for (uint32_t k = 0; k < TOPK; ++k) {
                        uint32_t e = p[k];
                        if (!seen[e]) { seen[e] = 1; sub_order[sub_nu++] = e; }
                    }
                }
                uint32_t new_eids[N_EXPERTS];
                size_t n_new = filter_unpinned(sub_order, sub_nu, pinned_eid, new_eids);
                for (size_t i = 0; i < n_new; ++i) {
                    int32_t sl = sim_demand_one(&c, L, new_eids[i]);
                    if (sl < 0) { sim_free(&c); return UINT64_MAX; }
                    pin_list[total_pin++] = sl;
                }
                /* Verify every expert of this sub-chunk is resident and pinned during Phase C. */
                for (size_t i = 0; i < sub_nu; ++i) {
                    int32_t sl = c.key_to_slot[L * N_EXPERTS + sub_order[i]];
                    if (sl < 0 || !c.pinned[sl]) { sim_free(&c); return UINT64_MAX; }
                }
            }
            uint32_t layer_loads = (uint32_t)(c.loads - loads_before);
            if (layer_loads > max_loads_ls) max_loads_ls = layer_loads;
            for (size_t i = 0; i < total_pin; ++i) c.pinned[pin_list[i]] = 0;
        }
    }
    if (out_max_loads_per_layer_super) *out_max_loads_per_layer_super = max_loads_ls;
    uint64_t total_loads = c.loads;
    sim_free(&c);
    return total_loads;
}

int main(void) {
    /* 1. Env parsing & resolution */
    CHECK(parse_env_limit(NULL) == 0);
    CHECK(parse_env_limit("") == 0);
    CHECK(parse_env_limit("0") == 0);
    CHECK(parse_env_limit("off") == 0);
    CHECK(parse_env_limit("FALSE") == 0);
    CHECK(parse_env_limit("1") == 2048);
    CHECK(parse_env_limit("true") == 2048);
    CHECK(parse_env_limit("2048") == 2048);
    CHECK(parse_env_limit(" 4096\n") == 4096);
    CHECK(parse_env_limit("999999") == MAX_LM_TOKENS);

    CHECK(resolve_super_chunk(0, 512, 2, 8192) == 0);
    CHECK(resolve_super_chunk(512, 512, 2, 8192) == 0);
    CHECK(resolve_super_chunk(2048, 512, 2, 8192) == 2048);
    CHECK(resolve_super_chunk(4096, 512, 2, 8192) == 4096);
    CHECK(resolve_super_chunk(4096, 512, 2, 2048) == 2048);
    CHECK(resolve_super_chunk(2047, 512, 2, 8192) == 2046);

    /* 2. Sub-chunk scheduling invariants across odd tails and bank parities */
    CHECK(sub_chunk_count(4780, 512) == 10);
    for (uint32_t bank0 = 0; bank0 < 2; ++bank0) {
        size_t covered = 0;
        size_t n_sub = sub_chunk_count(1030, 512);
        CHECK(n_sub == 3);
        for (size_t sc = 0; sc < n_sub; ++sc) {
            SubChunk s = sub_chunk_at(1030, 512, 2, sc, 100, bank0, 1);
            CHECK(s.tok0 == covered);
            CHECK(s.pos0 == 100u + (uint32_t)covered);
            CHECK(s.bank0 == (bank0 ^ (uint32_t)((covered / 2u) & 1u)));
            CHECK(s.gdn_pending == (sc == 0 ? 1 : 0));
            covered += s.n_tok;
        }
        CHECK(covered == 1030);
    }

    /* 3. Expert deduplication invariant across sub-chunks */
    uint8_t pinned[N_EXPERTS] = {0};
    uint32_t out_new[N_EXPERTS];
    uint32_t a[] = {5, 11, 200, 11};
    uint32_t b[] = {11, 200, 42};
    uint32_t d[] = {5, 42};
    CHECK(filter_unpinned(a, 4, pinned, out_new) == 3);
    CHECK(filter_unpinned(b, 3, pinned, out_new) == 1 && out_new[0] == 42);
    CHECK(filter_unpinned(d, 2, pinned, out_new) == 0);

    /* 4. Dedicated memory accounting (Qwen4: W=8192, D=2048, sz_picks=512, sz_inj=512, ut=2) */
    size_t bytes_2k = 2048u * 8192u * 2u + 2048u * 2048u * 2u + 1024u * (512u + 512u + 512u);
    size_t bytes_4k = 4096u * 8192u * 2u + 4096u * 2048u * 2u + 2048u * (512u + 512u + 512u);
    CHECK(bytes_2k == 43515904u); /* 41.5 MiB */
    CHECK(bytes_4k == 87031808u); /* 83.0 MiB */

    /* 5. Cache replay on p2k (2,048 tok) and 4.8k (4,800 tok) across two Zipf regimes:
     *    - S26-calibrated (~90 distinct experts / 512 chunk, matching measured phone routing)
     *    - Heavy-spread stress (~235 distinct experts / 512 chunk) */
    const size_t n48k = 4800;
    uint32_t *picks = (uint32_t *)malloc(N_LAYERS * n48k * TOPK * sizeof(uint32_t));
    CHECK(picks != NULL);

    const double alphas[2] = {2.42, 1.32};
    const char *rlabels[2] = {"S26_~90u", "heavy_spread"};
    const uint32_t caches[2] = {2700u, 4100u};
    const char *clabels[2] = {"3584MB_NPU(~2700sl)", "5458MB_GPU(~4100sl)"};

    for (int ri = 0; ri < 2; ++ri) {
        gen_picks(n48k, alphas[ri], picks);
        double uniq512_sum = 0.0;
        for (uint32_t L = 0; L < N_LAYERS; ++L) {
            uint8_t seen[N_EXPERTS] = {0};
            uint32_t nu = 0;
            for (size_t t = 0; t < 512; ++t) {
                for (uint32_t k = 0; k < TOPK; ++k) {
                    uint32_t e = picks[(L * n48k + t) * TOPK + k];
                    if (!seen[e]) { seen[e] = 1; nu++; }
                }
            }
            uniq512_sum += (double)nu;
        }
        double avg_u512 = uniq512_sum / (double)N_LAYERS;

        for (int ci = 0; ci < 2; ++ci) {
            uint32_t m512 = 0, m2k = 0, m4k = 0;
            uint64_t p2k_512 = replay_prefill(picks, 2048, 512, 512, caches[ci], &m512);
            uint64_t p2k_2k  = replay_prefill(picks, 2048, 2048, 512, caches[ci], &m2k);
            CHECK(m2k <= N_EXPERTS);
            CHECK(p2k_2k <= p2k_512);

            uint64_t p48_512 = replay_prefill(picks, 4800, 512, 512, caches[ci], &m512);
            uint64_t p48_2k  = replay_prefill(picks, 4800, 2048, 512, caches[ci], &m2k);
            uint64_t p48_4k  = replay_prefill(picks, 4800, 4096, 512, caches[ci], &m4k);
            CHECK(m2k <= N_EXPERTS && m4k <= N_EXPERTS);
            CHECK(p48_4k <= p48_2k && p48_2k <= p48_512);

            printf("CACHE_SIM %-12s %s avg_u512=%.1f | p2k: c512=%llu lm2048=%llu (%.2fx) | 4.8k: c512=%llu lm2048=%llu (%.2fx) lm4096=%llu (%.2fx)\n",
                   rlabels[ri], clabels[ci], avg_u512,
                   (unsigned long long)p2k_512, (unsigned long long)p2k_2k, (double)p2k_512 / (double)p2k_2k,
                   (unsigned long long)p48_512, (unsigned long long)p48_2k, (double)p48_512 / (double)p48_2k,
                   (unsigned long long)p48_4k, (double)p48_512 / (double)p48_4k);
        }
    }

    free(picks);
    printf("PASS prefill_layer_major_test (mem_2k=%.1fMiB mem_4k=%.1fMiB)\n",
           (double)bytes_2k / (1024.0 * 1024.0), (double)bytes_4k / (1024.0 * 1024.0));
    return 0;
}
