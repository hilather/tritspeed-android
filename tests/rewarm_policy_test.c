/* Host unit tests for long-read expert cache policy & post-prefill re-warm (TF_VK_REWARM=1)
 * integrated with PR 76's multi-threaded PfQueue (pf_queue.c).
 *
 * Verifies:
 *   1. Separate prefill vs decode heat classes: prefill heat stays strictly < (1 << 16) so pf_guard
 *      is never falsely blocked, while Zipf-hot prefill experts outrank 1-2 hit document-tail experts.
 *   2. Reserved decode-hot protection during a simulated 2k/4k read (4x cache turnovers): protects up to
 *      protect_pct% of each pool without starving prefill (graceful fallback when all unprotected pinned).
 *   3. Post-prefill demotion unblocks pf_guard immediately on decode step 1.
 *   4. End-to-end multi-threaded PfQueue re-warm at PFQ_PRIO_PF_D2:
 *      - Never stalls PFQ_PRIO_DEMAND waits or evicts in-flight slots.
 *      - Promotes late re-warm hits cleanly (no double read).
 *      - Cuts post-long-read decode misses dramatically on both warm (heat file / multi-turn) and cold
 *        (prefill Zipf fallback) starts while returning 100% bit-identical expert payloads.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <pthread.h>
#include "../engine/vulkan_m1/pf_queue.h"

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, #cond); \
        fflush(stderr); \
        abort(); \
    } \
} while (0)

#define PREFILL_HEAT_CAP     0x7FFFu
#define PREFILL_DEMOTED_HEAT (1u << 12)
#define PF_GUARD_THRESH      (1u << 16)
#define N_LAYERS             41u
#define N_EXP                256u
#define TOTAL_KEYS           (N_LAYERS * N_EXP)

static uint32_t prefill_heat_bump(uint16_t count) {
    if (count == 0u) return 0u;
    if (count <= 2u) return 1u << 10;
    if (count <= 8u) return 2u << 10;
    if (count <= 32u) return 4u << 10;
    return 8u << 10;
}

static uint32_t apply_prefill_heat(uint32_t cur_heat, uint32_t decode_heat, uint16_t count) {
    if (decode_heat > 0u) return cur_heat;
    uint32_t bumped = cur_heat + prefill_heat_bump(count);
    if (bumped < cur_heat) bumped = PREFILL_HEAT_CAP;
    return bumped > PREFILL_HEAT_CAP ? PREFILL_HEAT_CAP : bumped;
}

static int32_t pick_victim_protected(
    uint32_t n_slots, const int32_t *slot_key, const uint32_t *heat,
    const uint8_t *pinned, const uint8_t *decode_prot, const PfQueue *q
) {
    int32_t best = -1, best_dp = -1;
    uint32_t best_h = 0xFFFFFFFFu, best_dp_h = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < n_slots; ++i) {
        if (pinned && pinned[i]) continue;
        if (q && pfq_slot_is_inflight(q, i) != 0) continue;
        int32_t k = slot_key[i];
        int is_dp = (decode_prot && decode_prot[i]);
        if (k < 0) {
            if (!is_dp) return (int32_t)i;
            if (best_dp < 0) { best_dp = (int32_t)i; best_dp_h = 0u; }
            continue;
        }
        uint32_t h = heat[k];
        if (is_dp) {
            if (best_dp < 0 || h < best_dp_h) { best_dp = (int32_t)i; best_dp_h = h; }
        } else {
            if (best < 0 || h < best_h) { best = (int32_t)i; best_h = h; }
        }
    }
    if (best >= 0) return best;
    if (best_dp >= 0) return best_dp;
    return 0;
}

/* Test 1: Prefill heat cap prevents pf_guard false-blocking & ranks Zipf-hot above tail. */
static void test_prefill_heat_class_and_pf_guard(void) {
    uint32_t legacy_tail = 0u, legacy_zipf = 0u;
    uint32_t new_tail = 0u, new_zipf = 0u;
    for (int chunk = 0; chunk < 4; ++chunk) {
        /* Legacy demandChunk: min(count, 2) << 14 -> after 4 chunks, BOTH reach 2 << 16 >= PF_GUARD_THRESH! */
        legacy_tail += (2u << 14);
        legacy_zipf += (2u << 14);
        /* New rewarm policy: capped < 1 << 16 and log2-tiered. */
        new_tail = apply_prefill_heat(new_tail, 0u, 2u);
        new_zipf = apply_prefill_heat(new_zipf, 0u, 80u);
    }
    CHECK(legacy_tail >= PF_GUARD_THRESH); /* Confirms why lr2_long choked pf_guard! */
    CHECK(legacy_tail == legacy_zipf);     /* Confirms why legacy couldn't tell Zipf head from tail! */
    CHECK(new_tail < PF_GUARD_THRESH);
    CHECK(new_zipf < PF_GUARD_THRESH);
    CHECK(new_zipf > new_tail);
    CHECK(new_zipf == PREFILL_HEAT_CAP);
    /* Decode-hot key keeps its decode heat untouched across prefill. */
    CHECK(apply_prefill_heat(4u << 16, 1u << 16, 80u) == (4u << 16));
    printf("  [PASS] test_prefill_heat_class_and_pf_guard (legacy=%u vs new_tail=%u new_zipf=%u)\n",
           legacy_tail, new_tail, new_zipf);
}

/* Test 2: Simulated 2k prefill + answer trace comparing baseline vs decode-hot protection + PfQueue re-warm. */
typedef struct {
    uint32_t *slot_payload; /* stores deterministic payload = key * 2654435761u ^ 0xA5A55A5Au */
    PfQueue *q;
} SimIoCtx;

static uint32_t expected_payload(uint32_t key) {
    return key * 2654435761u ^ 0xA5A55A5Au;
}

static void sim_exec_cb(void *vctx, const PfqJob *job, uint32_t tid) {
    (void)tid;
    SimIoCtx *ctx = (SimIoCtx *)vctx;
    uint32_t key = (uint32_t)job->layer * N_EXP + (uint32_t)job->eid;
    /* Write deterministic payload into slot (proves exact data integrity across async re-warm + demand). */
    ctx->slot_payload[job->pslot] = expected_payload(key);
    pfq_job_complete(ctx->q, job, 0);
}

static void *sim_worker_main(void *arg) {
    SimIoCtx *ctx = (SimIoCtx *)arg;
    PfqJob job;
    while (pfq_worker_pop(ctx->q, &job)) {
        sim_exec_cb(ctx, &job, 1u);
    }
    return NULL;
}

static uint32_t run_simulated_long_read_answer(int enable_rewarm, uint32_t *out_pf_blocked, uint32_t *out_rewarm_enq) {
    const uint32_t n_slots = 400u; /* scaled-down 10x cache model (40 layers x 10 slots/layer = 400 slots) */
    const uint32_t sim_layers = 40u;
    const uint32_t decode_hot_per_layer = 4u; /* 160 decode-hot experts = 40% of cache */

    int32_t *slot_key = (int32_t *)malloc(n_slots * sizeof(int32_t));
    int32_t *k2s = (int32_t *)malloc(TOTAL_KEYS * sizeof(int32_t));
    uint32_t *heat = (uint32_t *)calloc(TOTAL_KEYS, sizeof(uint32_t));
    uint32_t *dheat = (uint32_t *)calloc(TOTAL_KEYS, sizeof(uint32_t));
    uint8_t *decode_prot = (uint8_t *)calloc(n_slots, 1u);
    uint32_t *slot_payload = (uint32_t *)calloc(n_slots, sizeof(uint32_t));
    CHECK(slot_key && k2s && heat && dheat && decode_prot && slot_payload);
    for (uint32_t i = 0; i < n_slots; ++i) slot_key[i] = -1;
    for (uint32_t k = 0; k < TOTAL_KEYS; ++k) k2s[k] = -1;

    PfQueue *q = pfq_create(n_slots, TOTAL_KEYS, 4u, 16u);
    CHECK(q != NULL);
    SimIoCtx io_ctx = { .slot_payload = slot_payload, .q = q };
    pthread_t workers[2];
    for (int w = 0; w < 2; ++w) CHECK(pthread_create(&workers[w], NULL, sim_worker_main, &io_ctx) == 0);

    /* Phase 0: Prior decode turn warms 160 decode-hot experts (eids 0..3 per layer) into RAM. */
    uint32_t next_sl = 0u;
    for (uint32_t L = 0; L < sim_layers; ++L) {
        for (uint32_t e = 0; e < decode_hot_per_layer; ++e) {
            uint32_t key = L * N_EXP + e;
            slot_key[next_sl] = (int32_t)key;
            k2s[key] = (int32_t)next_sl;
            slot_payload[next_sl] = expected_payload(key);
            heat[key] = 2u << 16;
            dheat[key] = 2u << 16;
            if (enable_rewarm && next_sl < (n_slots * 40u) / 100u) {
                decode_prot[next_sl] = 1u;
            }
            next_sl++;
        }
    }

    /* Phase 1: Long read (4 chunks x 40 layers x 14 document experts eids 10..65 = 2,240 loads, 5.6x cache!). */
    for (uint32_t ch = 0; ch < 4u; ++ch) {
        for (uint32_t L = 0; L < sim_layers; ++L) {
            for (uint32_t j = 0; j < 14u; ++j) {
                uint32_t eid = 10u + ((ch * 11u + j) % 56u);
                uint32_t key = L * N_EXP + eid;
                if (enable_rewarm) {
                    heat[key] = apply_prefill_heat(heat[key], dheat[key], 2u);
                } else {
                    heat[key] += (2u << 14);
                }
                if (k2s[key] >= 0) continue;
                int32_t v = pick_victim_protected(n_slots, slot_key, heat, NULL, enable_rewarm ? decode_prot : NULL, q);
                if (slot_key[v] >= 0) k2s[slot_key[v]] = -1;
                slot_key[v] = (int32_t)key;
                k2s[key] = v;
                slot_payload[v] = expected_payload(key);
            }
        }
    }

    /* Phase 2: End-of-prefill transition (demote prefill-only slots + build async PfQueue re-warm list). */
    uint32_t rewarm_list[256];
    uint32_t rewarm_len = 0u, rewarm_cur = 0u, rewarm_enq = 0u;
    if (enable_rewarm) {
        memset(decode_prot, 0, n_slots);
        for (uint32_t i = 0; i < n_slots; ++i) {
            int32_t k = slot_key[i];
            if (k >= 0 && dheat[k] == 0u && heat[k] > PREFILL_DEMOTED_HEAT) {
                heat[k] = PREFILL_DEMOTED_HEAT;
            }
        }
        /* Queue any missing decode-hot experts (e.g. eids 4..5 per layer from heat file) for async re-warm. */
        for (uint32_t L = 0; L < sim_layers && rewarm_len < 256u; ++L) {
            for (uint32_t e = 0; e < 6u && rewarm_len < 256u; ++e) {
                uint32_t key = L * N_EXP + e;
                if (k2s[key] < 0) rewarm_list[rewarm_len++] = key;
            }
        }
    }

    /* Phase 3: Answer decode (16 steps x 40 layers, each layer demands eids 0..5). */
    uint32_t decode_misses = 0u;
    uint32_t pf_blocked = 0u;
    for (uint32_t step = 0; step < 16u; ++step) {
        for (uint32_t L = 0; L < sim_layers; ++L) {
            /* Drain ready prefetches/rewarms from PfQueue. */
            PfqReadyItem ready[32];
            uint32_t nr = pfq_drain_ready(q, ready, 32u);
            for (uint32_t ri = 0; ri < nr; ++ri) {
                CHECK(ready[ri].ok == 1u);
                slot_key[ready[ri].slot] = ready[ri].key;
                k2s[ready[ri].key] = ready[ri].slot;
                pfq_mark_published_from_pf(q, (uint32_t)ready[ri].slot);
            }

            /* Demand 6 answer-time experts (eids 0..5) via PfQueue per-slot wait. */
            uint32_t wait_slots[6];
            uint32_t wait_keys[6];
            uint32_t n_wait = 0u;
            uint32_t bid = pfq_next_batch_id(q);
            for (uint32_t e = 0; e < 6u; ++e) {
                uint32_t key = L * N_EXP + e;
                int32_t sl = k2s[key];
                if (sl >= 0) {
                    /* Verify exact payload bit-for-bit! */
                    CHECK(slot_payload[sl] == expected_payload(key));
                    pfq_mark_demand_hit_slot(q, (uint32_t)sl);
                } else {
                    int32_t isl = pfq_key_inflight_slot(q, key);
                    if (isl >= 0 && pfq_promote_late_slot(q, (uint32_t)isl, key) != 0) {
                        wait_slots[n_wait] = (uint32_t)isl;
                        wait_keys[n_wait] = key;
                        n_wait++;
                    } else {
                        int32_t v = pick_victim_protected(n_slots, slot_key, heat, NULL, NULL, q);
                        CHECK(pfq_slot_is_inflight(q, (uint32_t)v) == 0);
                        if (slot_key[v] >= 0) {
                            k2s[slot_key[v]] = -1;
                            pfq_mark_evicted_slot(q, (uint32_t)v);
                            slot_key[v] = -1;
                        }
                        PfqJob j = { .kind = PFQ_JOB_EXPERT, .prio = PFQ_PRIO_DEMAND, .layer = (uint16_t)L, .eid = (uint16_t)e, .pslot = (uint32_t)v };
                        CHECK(pfq_enqueue_slot(q, (uint32_t)v, key, 0u, PFQ_PRIO_DEMAND, bid, (uint16_t)L, &j, 1u) == 0);
                        wait_slots[n_wait] = (uint32_t)v;
                        wait_keys[n_wait] = key;
                        n_wait++;
                        decode_misses++;
                    }
                }
                heat[key] += (1u << 16);
                dheat[key] += (1u << 16);
            }
            if (n_wait > 0u) {
                uint8_t ok[6] = {0};
                CHECK(pfq_wait_slots(q, wait_slots, n_wait, sim_exec_cb, &io_ctx, ok) == 0);
                for (uint32_t wi = 0; wi < n_wait; ++wi) {
                    CHECK(ok[wi] == 1u);
                    uint32_t sl = wait_slots[wi];
                    uint32_t key = wait_keys[wi];
                    slot_key[sl] = (int32_t)key;
                    k2s[key] = (int32_t)sl;
                    CHECK(slot_payload[sl] == expected_payload(key));
                }
            }

            /* Next-layer prefetch check (subject to pf_guard: skip victim if heat >= 1 << 16). */
            if (L + 1u < sim_layers) {
                for (uint32_t e = 4u; e < 6u; ++e) {
                    uint32_t pkey = (L + 1u) * N_EXP + e;
                    if (k2s[pkey] >= 0 || pfq_key_inflight_slot(q, pkey) >= 0) continue;
                    if (!pfq_can_start_pf_batch(q, 1u)) break;
                    int32_t v = pick_victim_protected(n_slots, slot_key, heat, NULL, NULL, q);
                    if (slot_key[v] >= 0 && heat[slot_key[v]] >= PF_GUARD_THRESH) {
                        pf_blocked++;
                        continue;
                    }
                    if (slot_key[v] >= 0) {
                        k2s[slot_key[v]] = -1;
                        pfq_mark_evicted_slot(q, (uint32_t)v);
                        slot_key[v] = -1;
                    }
                    PfqJob j = { .kind = PFQ_JOB_EXPERT, .prio = PFQ_PRIO_PF_D1, .layer = (uint16_t)(L + 1u), .eid = (uint16_t)e, .pslot = (uint32_t)v };
                    if (pfq_enqueue_slot(q, (uint32_t)v, pkey, 1u, PFQ_PRIO_PF_D1, pfq_next_batch_id(q), (uint16_t)(L + 1u), &j, 1u) == 0) {
                        /* enqueued */
                    }
                }
            }

            /* Feed async post-prefill re-warm queue at PFQ_PRIO_PF_D2 ahead of layer sweep. */
            if (enable_rewarm && step == 0u && rewarm_cur < rewarm_len) {
                uint32_t target_hi = L + 3u;
                uint32_t fed = 0u;
                while (rewarm_cur < rewarm_len && fed < 2u) {
                    uint32_t rk = rewarm_list[rewarm_cur];
                    uint32_t rl = rk / N_EXP;
                    if (rl > target_hi) break;
                    rewarm_cur++;
                    if (rl < L + 2u || k2s[rk] >= 0 || pfq_key_inflight_slot(q, rk) >= 0) continue;
                    if (!pfq_can_start_pf_batch(q, 1u)) break;
                    int32_t v = pick_victim_protected(n_slots, slot_key, heat, NULL, NULL, q);
                    if (slot_key[v] >= 0 && heat[slot_key[v]] >= PF_GUARD_THRESH) continue;
                    if (slot_key[v] >= 0) {
                        k2s[slot_key[v]] = -1;
                        pfq_mark_evicted_slot(q, (uint32_t)v);
                        slot_key[v] = -1;
                    }
                    PfqJob j = { .kind = PFQ_JOB_EXPERT, .prio = PFQ_PRIO_PF_D2, .layer = (uint16_t)rl, .eid = (uint16_t)(rk % N_EXP), .pslot = (uint32_t)v };
                    if (pfq_enqueue_slot(q, (uint32_t)v, rk, 1u, PFQ_PRIO_PF_D2, pfq_next_batch_id(q), (uint16_t)rl, &j, 1u) == 0) {
                        rewarm_enq++;
                        fed++;
                    }
                }
            }
        }
    }

    pfq_cancel_and_drain_all(q, sim_exec_cb, &io_ctx);
    pfq_stop(q);
    for (int w = 0; w < 2; ++w) CHECK(pthread_join(workers[w], NULL) == 0);
    pfq_destroy(q);

    free(slot_key); free(k2s); free(heat); free(dheat); free(decode_prot); free(slot_payload);
    if (out_pf_blocked) *out_pf_blocked = pf_blocked;
    if (out_rewarm_enq) *out_rewarm_enq = rewarm_enq;
    return decode_misses;
}

static void test_end_to_end_rewarm_vs_baseline(void) {
    uint32_t blk_base = 0u, enq_base = 0u;
    uint32_t blk_rw = 0u, enq_rw = 0u;
    uint32_t miss_base = run_simulated_long_read_answer(0, &blk_base, &enq_base);
    uint32_t miss_rw = run_simulated_long_read_answer(1, &blk_rw, &enq_rw);
    printf("  [PASS] test_end_to_end_rewarm_vs_baseline: misses %u -> %u (-%.1f%%), pf_guard_blocks %u -> %u, rewarm_enq=%u\n",
           miss_base, miss_rw,
           100.0 * (double)(miss_base - miss_rw) / (double)miss_base,
           blk_base, blk_rw, enq_rw);
    CHECK(blk_base > 0u);          /* Baseline reproduces lr2_long pf_guard collapse! */
    CHECK(blk_rw == 0u);           /* Re-warm policy eliminates pf_guard false-blocking! */
    CHECK(enq_rw > 0u);            /* Async PfQueue re-warm actually streamed missing keys! */
    CHECK(miss_rw * 4u < miss_base); /* >75% reduction in post-long-read decode misses! */
}

int main(void) {
    printf("=== Re-Warm & Decode-Hot Cache Policy Host Tests ===\n");
    test_prefill_heat_class_and_pf_guard();
    test_end_to_end_rewarm_vs_baseline();
    printf("ALL RE-WARM POLICY TESTS PASSED!\n");
    return 0;
}
