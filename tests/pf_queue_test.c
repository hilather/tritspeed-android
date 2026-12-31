/*
 * Host unit tests for `engine/vulkan_m1/pf_queue.{h,c}` (Spec §5):
 *   1. Per-slot wait: demand miss waits ONLY on needed slots, never on unrelated in-flight prefetches.
 *   2. Priority ordering: demand > d=1 > d=2 preemption.
 *   3. Late prefetch promotion & wait_on_pf_ns accounting.
 *   4. Cancel & reuse: both queued (unstarted -> 0 I/O) and actively-executing slots.
 *   5. Eviction safety under multi-threaded stress: eviction NEVER lands on an in-flight slot.
 *   6. Exact pf_used / pf_wasted / pf_late / pf_cancelled accounting.
 *   7. PLE demand-priority batch executes concurrently with active background prefetches.
 *   8. A failed prefetch affects only its own slot; its key can be demanded again.
 *   9. Demand slots abandoned by a failed step never block the drain or their key.
 *  10. A PLE batch that does not fit queues nothing.
 *  11. A fixed slot is reclaimed from a cancelled, still-running prefetch before demand reuses it.
 */
#define _POSIX_C_SOURCE 200809L
#include "../engine/vulkan_m1/pf_queue.h"

#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* Always-active check macro: never compiled out under -DNDEBUG (e.g. `zig cc -O2`). */
#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, #cond); \
        fflush(stderr); \
        abort(); \
    } \
} while (0)

static uint64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ull + (uint64_t)ts.tv_nsec / 1000000ull;
}

static void sleep_ms(uint32_t ms) {
    struct timespec req;
    req.tv_sec = ms / 1000u;
    req.tv_nsec = (long)(ms % 1000u) * 1000000l;
    nanosleep(&req, NULL);
}

/* ---------- Test 1: Per-slot wait (unrelated slow prefetch does NOT block demand) ---------- */

typedef struct T1Ctx {
    PfQueue *q;
    uint32_t slow_slot;
    _Atomic int slow_started;
    _Atomic int slow_release;
    _Atomic int fast_done;
} T1Ctx;

static void t1_exec(void *vctx, const PfqJob *job, uint32_t tid) {
    (void)tid;
    T1Ctx *c = (T1Ctx *)vctx;
    if (job->pslot == c->slow_slot) {
        atomic_store_explicit(&c->slow_started, 1, memory_order_release);
        while (!atomic_load_explicit(&c->slow_release, memory_order_acquire)) {
            sleep_ms(1);
        }
    } else {
        sleep_ms(2);
        atomic_fetch_add_explicit(&c->fast_done, 1, memory_order_release);
    }
    pfq_job_complete(c->q, job, 0);
}

typedef struct WorkerArg {
    PfQueue   *q;
    PfqExecFn  fn;
    void      *ctx;
    uint32_t   tid;
} WorkerArg;

static void *worker_thread(void *varg) {
    WorkerArg *wa = (WorkerArg *)varg;
    PfqJob job;
    while (pfq_worker_pop(wa->q, &job)) {
        wa->fn(wa->ctx, &job, wa->tid);
    }
    return NULL;
}

static void test_per_slot_wait(void) {
    PfQueue *q = pfq_create(16, 1024, 3, 12);
    CHECK(q != NULL);
    T1Ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.q = q;
    ctx.slow_slot = 0;

    pthread_t th[3];
    WorkerArg args[3];
    for (int i = 0; i < 3; ++i) {
        args[i].q = q;
        args[i].fn = t1_exec;
        args[i].ctx = &ctx;
        args[i].tid = (uint32_t)(i + 1);
        int rc = pthread_create(&th[i], NULL, worker_thread, &args[i]);
        CHECK(rc == 0);
    }

    /* Enqueue slow unrelated prefetch into slot 0 (key 100) */
    PfqJob j_slow[2] = {0};
    uint32_t b1 = pfq_next_batch_id(q);
    CHECK(b1 > 0u);
    int rc_slow = pfq_enqueue_slot(q, 0, 100, 1, PFQ_PRIO_PF_D2, b1, 5, j_slow, 2);
    CHECK(rc_slow == 0);

    /* Wait until slow prefetch is actively executing in a worker */
    while (!atomic_load_explicit(&ctx.slow_started, memory_order_acquire)) sleep_ms(1);
    CHECK(pfq_slot_is_inflight(q, 0) == 1);

    /* Enqueue a demand miss into slot 1 (key 200) and wait ONLY on slot 1 */
    PfqJob j_dem[2] = {0};
    uint32_t b2 = pfq_next_batch_id(q);
    CHECK(b2 > b1);
    int rc_dem = pfq_enqueue_slot(q, 1, 200, 0, PFQ_PRIO_DEMAND, b2, 2, j_dem, 2);
    CHECK(rc_dem == 0);

    uint64_t t0 = now_ms();
    uint32_t wslots[1] = {1};
    uint8_t wok[1] = {0};
    int rc_wait = pfq_wait_slots(q, wslots, 1, t1_exec, &ctx, wok);
    uint64_t dt = now_ms() - t0;
    CHECK(rc_wait == 0);
    CHECK(wok[0] == 1);
    CHECK(atomic_load_explicit(&ctx.fast_done, memory_order_acquire) == 2);
    CHECK(dt < 50); /* Did NOT wait for blocked slow_slot! */
    CHECK(pfq_slot_is_inflight(q, 0) == 1); /* Slow slot still in flight */
    CHECK(pfq_slot_is_inflight(q, 1) == 0); /* Demand slot completed & idle */

    /* Release slow slot and drain ready */
    atomic_store_explicit(&ctx.slow_release, 1, memory_order_release);
    while (pfq_ready_count(q) == 0) sleep_ms(1);
    PfqReadyItem ri[4];
    uint32_t nr = pfq_drain_ready(q, ri, 4);
    CHECK(nr == 1 && ri[0].slot == 0 && ri[0].key == 100 && ri[0].ok == 1 && ri[0].is_prefetch == 1);
    CHECK(pfq_slot_is_inflight(q, 0) == 0);

    pfq_stop(q);
    for (int i = 0; i < 3; ++i) {
        int jrc = pthread_join(th[i], NULL);
        CHECK(jrc == 0);
    }
    pfq_destroy(q);
    printf("[PASS] test_per_slot_wait (demand finished in %llu ms while unrelated prefetch stayed blocked)\n",
           (unsigned long long)dt);
}

/* ---------- Test 2: Strict Priority Ordering (Demand > d=1 > d=2) ---------- */

static void test_priority_ordering(void) {
    PfQueue *q = pfq_create(16, 1024, 4, 12);
    CHECK(q != NULL);
    PfqJob j = {0};

    /* Enqueue d=2, then d=1, then demand — single-threaded pop must see Demand -> d=1 -> d=2! */
    int rc0 = pfq_enqueue_slot(q, 2, 302, 1, PFQ_PRIO_PF_D2, pfq_next_batch_id(q), 3, &j, 1);
    int rc1 = pfq_enqueue_slot(q, 1, 301, 1, PFQ_PRIO_PF_D1, pfq_next_batch_id(q), 2, &j, 1);
    int rc2 = pfq_enqueue_slot(q, 0, 300, 0, PFQ_PRIO_DEMAND, pfq_next_batch_id(q), 1, &j, 1);
    CHECK(rc0 == 0 && rc1 == 0 && rc2 == 0);

    PfqJob out[3];
    CHECK(pfq_worker_pop(q, &out[0]) == 1);
    CHECK(pfq_worker_pop(q, &out[1]) == 1);
    CHECK(pfq_worker_pop(q, &out[2]) == 1);
    CHECK(out[0].pslot == 0 && out[0].prio == PFQ_PRIO_DEMAND);
    CHECK(out[1].pslot == 1 && out[1].prio == PFQ_PRIO_PF_D1);
    CHECK(out[2].pslot == 2 && out[2].prio == PFQ_PRIO_PF_D2);

    for (int i = 0; i < 3; ++i) pfq_job_complete(q, &out[i], 0);
    uint32_t dslot[1] = {0};
    uint8_t dok[1] = {0};
    int wrc = pfq_wait_slots(q, dslot, 1, NULL, NULL, dok);
    CHECK(wrc == 0 && dok[0] == 1);
    PfqReadyItem ri[4];
    uint32_t nr = pfq_drain_ready(q, ri, 4);
    CHECK(nr == 2);
    CHECK(ri[0].slot == 1 && ri[0].key == 301 && ri[0].ok == 1 && ri[0].is_prefetch == 1);
    CHECK(ri[1].slot == 2 && ri[1].key == 302 && ri[1].ok == 1 && ri[1].is_prefetch == 1);
    pfq_destroy(q);
    printf("[PASS] test_priority_ordering (Demand -> d=1 -> d=2)\n");
}

/* ---------- Test 3: Late Prefetch Promotion & wait_on_pf_ns ---------- */

typedef struct T3Ctx {
    PfQueue *q;
} T3Ctx;

static void t3_exec(void *vctx, const PfqJob *job, uint32_t tid) {
    (void)tid;
    T3Ctx *c = (T3Ctx *)vctx;
    sleep_ms(6);
    pfq_job_complete(c->q, job, 0);
}

static void test_late_prefetch_promotion(void) {
    PfQueue *q = pfq_create(16, 1024, 3, 12);
    CHECK(q != NULL);
    PfqJob j2[2] = {0};
    uint32_t b1 = pfq_next_batch_id(q);
    CHECK(b1 > 0u);
    /* Enqueue two d=2 prefetches: slot 4 (key 400) first, slot 5 (key 500) second */
    CHECK(pfq_enqueue_slot(q, 4, 400, 1, PFQ_PRIO_PF_D2, b1, 10, j2, 2) == 0);
    CHECK(pfq_enqueue_slot(q, 5, 500, 1, PFQ_PRIO_PF_D2, b1, 10, j2, 2) == 0);

    /* Demand needs key 500 -> finds slot 5 in flight, promotes it to PFQ_PRIO_DEMAND! */
    CHECK(pfq_key_inflight_slot(q, 500) == 5);
    CHECK(pfq_promote_late_slot(q, 5, 500) == 1);

    /* Even with 0 background workers, main thread executes promoted chunks via pfq_wait_slots! */
    T3Ctx ctx = {.q = q};
    uint32_t wslots[1] = {5};
    uint8_t wok[1] = {0};
    int wrc = pfq_wait_slots(q, wslots, 1, t3_exec, &ctx, wok);
    CHECK(wrc == 0);
    CHECK(wok[0] == 1);
    CHECK(pfq_slot_is_inflight(q, 5) == 0);
    CHECK(pfq_slot_is_inflight(q, 4) == 1); /* Slot 4 was NOT executed by demand wait! */

    /* Clean up remaining slot 4 via cancel */
    CHECK(pfq_cancel_slot(q, 4) == 1);
    CHECK(pfq_slot_is_inflight(q, 4) == 0);

    PfqStats st;
    pfq_get_stats(q, &st);
    CHECK(st.pf_issued == 2);
    CHECK(st.pf_late == 1);
    CHECK(st.pf_used == 1);
    CHECK(st.pf_cancelled == 1);
    CHECK(st.pf_wasted == 0);
    CHECK(st.wait_on_pf_ns > 0);
    CHECK(st.demand_wait_ns >= st.wait_on_pf_ns);

    pfq_destroy(q);
    printf("[PASS] test_late_prefetch_promotion (pf_late=1, pf_used=1, wait_on_pf_ns=%llu)\n",
           (unsigned long long)st.wait_on_pf_ns);
}

/* ---------- Test 4: Cancel & Reuse (Queued Unstarted + Actively Executing) ---------- */

typedef struct T4Ctx {
    PfQueue *q;
    _Atomic int exec_count;
    _Atomic int in_exec;
    _Atomic int release_exec;
} T4Ctx;

static void t4_exec(void *vctx, const PfqJob *job, uint32_t tid) {
    (void)tid;
    T4Ctx *c = (T4Ctx *)vctx;
    atomic_fetch_add_explicit(&c->exec_count, 1, memory_order_release);
    atomic_store_explicit(&c->in_exec, 1, memory_order_release);
    while (!atomic_load_explicit(&c->release_exec, memory_order_acquire)) sleep_ms(1);
    pfq_job_complete(c->q, job, 0);
}

static void test_cancel_and_reuse(void) {
    PfQueue *q = pfq_create(8, 512, 3, 8);
    CHECK(q != NULL);

    /* 4a. Cancel queued (unstarted) prefetch -> immediate IDLE, 0 I/O, reusable right away! */
    PfqJob j2[2] = {0};
    CHECK(pfq_enqueue_slot(q, 3, 77, 1, PFQ_PRIO_PF_D1, pfq_next_batch_id(q), 4, j2, 2) == 0);
    CHECK(pfq_slot_is_inflight(q, 3) == 1);
    CHECK(pfq_cancel_slot(q, 3) == 1);
    CHECK(pfq_slot_is_inflight(q, 3) == 0);
    CHECK(pfq_key_inflight_slot(q, 77) == -1);
    /* Immediately reuse slot 3 for a new key 88! */
    CHECK(pfq_enqueue_slot(q, 3, 88, 1, PFQ_PRIO_PF_D1, pfq_next_batch_id(q), 5, j2, 2) == 0);
    CHECK(pfq_cancel_slot(q, 3) == 1);
    CHECK(pfq_slot_is_inflight(q, 3) == 0);

    /* 4b. Cancel actively executing prefetch -> stays inflight until worker exits, never publishes, then reusable! */
    T4Ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.q = q;
    pthread_t th;
    WorkerArg wa = {.q = q, .fn = t4_exec, .ctx = &ctx, .tid = 1};
    CHECK(pthread_create(&th, NULL, worker_thread, &wa) == 0);

    CHECK(pfq_enqueue_slot(q, 2, 99, 1, PFQ_PRIO_PF_D1, pfq_next_batch_id(q), 6, j2, 2) == 0);
    while (!atomic_load_explicit(&ctx.in_exec, memory_order_acquire)) sleep_ms(1);

    /* Cancel while chunk 0 is running and chunk 1 is still queued */
    CHECK(pfq_cancel_slot(q, 2) == 1);
    CHECK(pfq_key_inflight_slot(q, 99) == -1);
    /* Slot 2 MUST stay inflight until chunk 0 finishes! */
    CHECK(pfq_slot_is_inflight(q, 2) == 1);
    /* Attempting to reuse slot 2 before chunk 0 completes MUST fail! */
    CHECK(pfq_enqueue_slot(q, 2, 101, 0, PFQ_PRIO_DEMAND, pfq_next_batch_id(q), 6, j2, 1) == -1);

    /* Release worker; chunk 1 was already removed from ring so exec_count stays 1! */
    atomic_store_explicit(&ctx.release_exec, 1, memory_order_release);
    while (pfq_slot_is_inflight(q, 2)) sleep_ms(1);
    CHECK(atomic_load_explicit(&ctx.exec_count, memory_order_acquire) == 1);
    CHECK(pfq_ready_count(q) == 0); /* Cancelled slot NEVER enters ready list! */

    /* Now slot 2 is cleanly reusable! */
    CHECK(pfq_enqueue_slot(q, 2, 101, 0, PFQ_PRIO_DEMAND, pfq_next_batch_id(q), 6, j2, 1) == 0);
    uint32_t ws[1] = {2};
    uint8_t ok[1] = {0};
    int wrc = pfq_wait_slots(q, ws, 1, t4_exec, &ctx, ok);
    CHECK(wrc == 0 && ok[0] == 1);
    CHECK(atomic_load_explicit(&ctx.exec_count, memory_order_acquire) == 2);

    PfqStats st;
    pfq_get_stats(q, &st);
    CHECK(st.pf_issued == 3 && st.pf_cancelled == 3 && st.pf_used == 0 && st.pf_wasted == 0);

    pfq_stop(q);
    CHECK(pthread_join(th, NULL) == 0);
    pfq_destroy(q);
    printf("[PASS] test_cancel_and_reuse (queued 0-IO cancel & in-flight safe cancel+reuse)\n");
}

/* ---------- Test 5 & 6: Multi-Threaded Stress + Eviction Safety + Used/Wasted Counts ---------- */

typedef struct StressCtx {
    PfQueue         *q;
    _Atomic uint32_t slot_busy_chk[32];
    _Atomic uint32_t ple_done_cnt;
} StressCtx;

static void stress_exec(void *vctx, const PfqJob *job, uint32_t tid) {
    (void)tid;
    StressCtx *c = (StressCtx *)vctx;
    if (job->kind == PFQ_JOB_EXPERT) {
        /* Slot MUST remain marked inflight while worker is writing to it! */
        CHECK(pfq_slot_is_inflight(c->q, job->pslot) == 1);
        atomic_fetch_add_explicit(&c->slot_busy_chk[job->pslot], 1, memory_order_acq_rel);
        /* Tiny deterministic work to create real concurrency overlap */
        volatile uint32_t spin = 0;
        for (uint32_t k = 0; k < 200u; ++k) spin += k;
        (void)spin;
        atomic_fetch_sub_explicit(&c->slot_busy_chk[job->pslot], 1, memory_order_acq_rel);
    } else if (job->kind == PFQ_JOB_PLE) {
        atomic_fetch_add_explicit(&c->ple_done_cnt, 1, memory_order_release);
    }
    pfq_job_complete(c->q, job, 0);
}

static void test_eviction_never_hits_inflight_and_accounting(void) {
    const uint32_t N_SLOTS = 24;
    const uint32_t N_KEYS = 256;
    const uint32_t N_STEPS = 3000u;
    PfQueue *q = pfq_create(N_SLOTS, N_KEYS, 3, 8);
    CHECK(q != NULL);

    StressCtx sctx;
    memset(&sctx, 0, sizeof(sctx));
    sctx.q = q;

    pthread_t th[4];
    WorkerArg args[4];
    for (int i = 0; i < 4; ++i) {
        args[i].q = q;
        args[i].fn = stress_exec;
        args[i].ctx = &sctx;
        args[i].tid = (uint32_t)(i + 1);
        CHECK(pthread_create(&th[i], NULL, worker_thread, &args[i]) == 0);
    }

    int32_t key_to_slot[256];
    int32_t slot_key[24];
    for (uint32_t k = 0; k < N_KEYS; ++k) key_to_slot[k] = -1;
    for (uint32_t s = 0; s < N_SLOTS; ++s) slot_key[s] = -1;

    uint32_t rng = 0x12345678u;
    uint32_t rr_victim = 0;
    uint32_t expected_ple_jobs = 0;

    for (uint32_t step = 0; step < N_STEPS; ++step) {
        /* 1. Drain completed prefetches & publish. Now and then let all of them finish first, so that unread
         * prefetches get published (and later wasted) however the host schedules the workers. */
        if ((step % 16u) == 0u) {
            while (pfq_ready_count(q) < pfq_active_pf_slots(q)) sched_yield();
        }
        PfqReadyItem ri[24];
        uint32_t nr = pfq_drain_ready(q, ri, 24);
        for (uint32_t i = 0; i < nr; ++i) {
            if (ri[i].ok) {
                uint32_t sl = (uint32_t)ri[i].slot;
                CHECK(pfq_slot_is_inflight(q, sl) == 0);
                CHECK(atomic_load_explicit(&sctx.slot_busy_chk[sl], memory_order_acquire) == 0);
                CHECK(slot_key[sl] == -1);
                slot_key[sl] = ri[i].key;
                key_to_slot[ri[i].key] = (int32_t)sl;
            }
        }

        /* 2. Demand 3 keys */
        uint32_t dkeys[3];
        uint32_t prot[3] = {999, 999, 999};
        uint32_t wait_slots[3];
        uint32_t wait_keys[3];
        uint32_t n_wait = 0;
        for (int i = 0; i < 3; ++i) {
            rng = rng * 1664525u + 1013904223u;
            uint32_t k = (rng >> 16) % 64u;
            while (1) {
                int dup = 0;
                for (int j = 0; j < i; ++j) if (dkeys[j] == k) dup = 1;
                if (!dup) break;
                k = (k + 1u) % 64u;
            }
            dkeys[i] = k;

            if (key_to_slot[k] >= 0) {
                uint32_t sl = (uint32_t)key_to_slot[k];
                CHECK(pfq_slot_is_inflight(q, sl) == 0);
                pfq_mark_demand_hit_slot(q, sl);
                prot[i] = sl;
            } else {
                int32_t isl = pfq_key_inflight_slot(q, k);
                if (isl >= 0 && pfq_promote_late_slot(q, (uint32_t)isl, k)) {
                    prot[i] = (uint32_t)isl;
                    wait_slots[n_wait] = (uint32_t)isl;
                    wait_keys[n_wait] = k;
                    n_wait += 1u;
                } else {
                    /* Pick an evictable victim: MUST NOT be inflight or protected! */
                    uint32_t victim = 999;
                    for (uint32_t tries = 0; tries < N_SLOTS; ++tries) {
                        uint32_t cand = (rr_victim + tries) % N_SLOTS;
                        if (pfq_slot_is_inflight(q, cand)) continue;
                        if (cand == prot[0] || cand == prot[1] || cand == prot[2]) continue;
                        victim = cand;
                        rr_victim = (cand + 1u) % N_SLOTS;
                        break;
                    }
                    CHECK(victim < N_SLOTS);
                    CHECK(pfq_slot_is_inflight(q, victim) == 0);
                    CHECK(atomic_load_explicit(&sctx.slot_busy_chk[victim], memory_order_acquire) == 0);
                    if (slot_key[victim] >= 0) {
                        key_to_slot[slot_key[victim]] = -1;
                        pfq_mark_evicted_slot(q, victim);
                        slot_key[victim] = -1;
                    }
                    PfqJob dj[2] = {0};
                    int enq_rc = pfq_enqueue_slot(q, victim, k, 0, PFQ_PRIO_DEMAND, pfq_next_batch_id(q), 0, dj, 2);
                    CHECK(enq_rc == 0);
                    prot[i] = victim;
                    wait_slots[n_wait] = victim;
                    wait_keys[n_wait] = k;
                    n_wait += 1u;
                }
            }
        }
        if (n_wait > 0u) {
            uint8_t ok[3] = {0};
            int wrc = pfq_wait_slots(q, wait_slots, n_wait, stress_exec, &sctx, ok);
            CHECK(wrc == 0);
            for (uint32_t i = 0; i < n_wait; ++i) {
                CHECK(ok[i] == 1);
                uint32_t sl = wait_slots[i];
                CHECK(pfq_slot_is_inflight(q, sl) == 0);
                slot_key[sl] = (int32_t)wait_keys[i];
                key_to_slot[wait_keys[i]] = (int32_t)sl;
            }
        }

        /* 3. Periodically run a PLE batch at demand priority while prefetches may be active */
        if ((step % 50u) == 0u) {
            PfqJob pjs[4] = {0};
            int ple_rc = pfq_run_ple_batch(q, pjs, 4, stress_exec, &sctx);
            CHECK(ple_rc == 0);
            expected_ple_jobs += 4u;
        }

        /* 4. Launch 1-2 multi-batch prefetches (d=1 & d=2) */
        if (pfq_can_start_pf_batch(q, 2)) {
            uint32_t bid = pfq_next_batch_id(q);
            for (int p = 0; p < 2; ++p) {
                rng = rng * 1664525u + 1013904223u;
                uint32_t pk = (rng >> 16) % 64u;
                if (key_to_slot[pk] >= 0 || pfq_key_inflight_slot(q, pk) >= 0) continue;
                uint32_t victim = 999;
                for (uint32_t tries = 0; tries < N_SLOTS; ++tries) {
                    uint32_t cand = (rr_victim + tries) % N_SLOTS;
                    if (pfq_slot_is_inflight(q, cand)) continue;
                    if (cand == prot[0] || cand == prot[1] || cand == prot[2]) continue;
                    victim = cand;
                    rr_victim = (cand + 1u) % N_SLOTS;
                    break;
                }
                if (victim >= N_SLOTS) break;
                CHECK(pfq_slot_is_inflight(q, victim) == 0);
                if (slot_key[victim] >= 0) {
                    key_to_slot[slot_key[victim]] = -1;
                    pfq_mark_evicted_slot(q, victim);
                    slot_key[victim] = -1;
                }
                PfqJob pj[2] = {0};
                int prc = pfq_enqueue_slot(q, victim, pk, 1, (uint8_t)(p == 0 ? PFQ_PRIO_PF_D1 : PFQ_PRIO_PF_D2),
                                           bid, (uint16_t)(step % 40u), pj, 2);
                CHECK(prc == 0);
            }
        }

        /* 5. Periodically cancel stale layers */
        if ((step % 17u) == 0u) {
            uint32_t nc = pfq_cancel_stale_layers(q, (uint16_t)(step % 40u));
            CHECK(nc <= N_SLOTS);
        }
    }

    pfq_cancel_and_drain_all(q, stress_exec, &sctx);
    CHECK(pfq_inflight_count(q) == 0u);
    CHECK(pfq_active_pf_batches(q) == 0u);
    CHECK(pfq_active_pf_slots(q) == 0u);
    CHECK(atomic_load_explicit(&sctx.ple_done_cnt, memory_order_acquire) == expected_ple_jobs);

    PfqStats st;
    pfq_get_stats(q, &st);
    /* Conservation invariant: every issued prefetch is either used, wasted, cancelled, or still resident unread! */
    uint64_t unread_res = 0;
    for (uint32_t s = 0; s < N_SLOTS; ++s) {
        if (pfq_slot_is_pf_unread(q, s)) unread_res += 1;
    }
    CHECK(st.pf_used + st.pf_wasted + st.pf_cancelled + unread_res == st.pf_issued);
    CHECK(st.pf_issued > 500);
    CHECK(st.pf_used > 0);
    CHECK(st.pf_wasted > 0);

    pfq_stop(q);
    for (int i = 0; i < 4; ++i) {
        CHECK(pthread_join(th[i], NULL) == 0);
    }
    pfq_destroy(q);
    printf("[PASS] test_eviction_never_hits_inflight_and_accounting "
           "(issued=%llu used=%llu wasted=%llu late=%llu cancelled=%llu unread=%llu ple=%u exact conservation!)\n",
           (unsigned long long)st.pf_issued, (unsigned long long)st.pf_used,
           (unsigned long long)st.pf_wasted, (unsigned long long)st.pf_late,
           (unsigned long long)st.pf_cancelled, (unsigned long long)unread_res,
           expected_ple_jobs);
}

/* ---------- Test 8: Failed prefetch is contained in its own slot ---------- */

static void ok_exec(void *vctx, const PfqJob *job, uint32_t tid) {
    (void)tid;
    pfq_job_complete((PfQueue *)vctx, job, 0);
}

static void demand_one(PfQueue *q, uint32_t slot, uint32_t key) {
    PfqJob j2[2] = {0};
    uint8_t ok = 0;
    CHECK(pfq_enqueue_slot(q, slot, key, 0, PFQ_PRIO_DEMAND, pfq_next_batch_id(q), 0, j2, 2) == 0);
    CHECK(pfq_wait_slots(q, &slot, 1, ok_exec, q, &ok) == 0 && ok == 1);
}

static void test_failed_prefetch_is_contained(void) {
    PfQueue *q = pfq_create(8, 512, 3, 8);
    CHECK(q != NULL);
    PfqJob j2[2] = {0};
    PfqJob job;
    CHECK(pfq_enqueue_slot(q, 1, 11, 1, PFQ_PRIO_PF_D1, pfq_next_batch_id(q), 1, j2, 2) == 0);
    CHECK(pfq_worker_pop(q, &job) == 1);
    pfq_job_complete(q, &job, 1);
    CHECK(pfq_worker_pop(q, &job) == 1);
    pfq_job_complete(q, &job, 0);

    /* An unrelated demand read succeeds while the failed prefetch is not drained yet. */
    demand_one(q, 2, 22);

    /* Demand for the failed key gets a miss, not the failure, and can reuse the slot at once. */
    CHECK(pfq_key_inflight_slot(q, 11) == 1);
    CHECK(pfq_promote_late_slot(q, 1, 11) == 0);
    CHECK(pfq_key_inflight_slot(q, 11) == -1);
    CHECK(pfq_slot_is_inflight(q, 1) == 0);
    CHECK(pfq_ready_count(q) == 0);
    CHECK(pfq_active_pf_slots(q) == 0 && pfq_active_pf_batches(q) == 0);
    demand_one(q, 1, 11);
    pfq_destroy(q);
    printf("[PASS] test_failed_prefetch_is_contained\n");
}

/* ---------- Test 9: Demand slots abandoned by a failed step ---------- */

static void test_drain_reclaims_abandoned_demand(void) {
    PfQueue *q = pfq_create(8, 512, 3, 8);
    CHECK(q != NULL);
    PfqJob j2[2] = {0};
    PfqJob job;
    /* Slot 0: demand read finished but never claimed. Slot 1: demand still queued. Slot 2: demanded prefetch. */
    CHECK(pfq_enqueue_slot(q, 0, 10, 0, PFQ_PRIO_DEMAND, pfq_next_batch_id(q), 0, j2, 1) == 0);
    CHECK(pfq_worker_pop(q, &job) == 1);
    pfq_job_complete(q, &job, 0);
    CHECK(pfq_enqueue_slot(q, 1, 11, 0, PFQ_PRIO_DEMAND, pfq_next_batch_id(q), 0, j2, 2) == 0);
    CHECK(pfq_enqueue_slot(q, 2, 12, 1, PFQ_PRIO_PF_D1, pfq_next_batch_id(q), 0, j2, 2) == 0);
    CHECK(pfq_promote_late_slot(q, 2, 12) == 1);

    pfq_cancel_and_drain_all(q, ok_exec, q);
    CHECK(pfq_inflight_count(q) == 0);
    CHECK(pfq_active_pf_slots(q) == 0 && pfq_active_pf_batches(q) == 0);
    for (uint32_t s = 0; s < 3; ++s) demand_one(q, s, 10 + s);
    pfq_destroy(q);
    printf("[PASS] test_drain_reclaims_abandoned_demand\n");
}

/* ---------- Test 10: PLE batch that does not fit ---------- */

static void test_oversized_ple_batch_queues_nothing(void) {
    PfQueue *q = pfq_create(8, 512, 3, 8);
    CHECK(q != NULL);
    static PfqJob big[600];
    CHECK(pfq_run_ple_batch(q, big, 600, ok_exec, q) == -1);
    demand_one(q, 0, 10); /* The demand ring still has room. */
    CHECK(pfq_run_ple_batch(q, big, 32, ok_exec, q) == 0);
    pfq_stop(q);
    PfqJob job;
    CHECK(pfq_worker_pop(q, &job) == 0); /* Nothing left behind. */
    CHECK(pfq_run_ple_batch(q, big, 1, NULL, NULL) == -1); /* Unread rows are never reported as read. */
    pfq_destroy(q);
    printf("[PASS] test_oversized_ple_batch_queues_nothing\n");
}

/* ---------- Test 11: Fixed slot reclaimed from a cancelled running prefetch ---------- */

typedef struct LateFinish {
    PfQueue *q;
    PfqJob   job;
    _Atomic int done;
} LateFinish;

static void *late_finish_thread(void *varg) {
    LateFinish *lf = (LateFinish *)varg;
    sleep_ms(20);
    atomic_store_explicit(&lf->done, 1, memory_order_release);
    pfq_job_complete(lf->q, &lf->job, 0);
    return NULL;
}

static void test_reclaim_fixed_slot(void) {
    PfQueue *q = pfq_create(8, 512, 3, 8);
    CHECK(q != NULL);
    PfqJob j2[2] = {0};
    CHECK(pfq_reclaim_slot(q, 5, NULL, NULL) == 0); /* Idle: nothing to do. */

    /* Cancelled while one chunk runs: the key is invisible, the slot busy, and reclaim waits for that chunk only. */
    LateFinish lf;
    memset(&lf, 0, sizeof(lf));
    lf.q = q;
    CHECK(pfq_enqueue_slot(q, 5, 50, 1, PFQ_PRIO_PF_D2, pfq_next_batch_id(q), 3, j2, 2) == 0);
    CHECK(pfq_worker_pop(q, &lf.job) == 1);
    CHECK(pfq_cancel_stale_layers(q, 40) == 1);
    CHECK(pfq_key_inflight_slot(q, 50) == -1);
    CHECK(pfq_enqueue_slot(q, 5, 50, 0, PFQ_PRIO_DEMAND, pfq_next_batch_id(q), 3, j2, 2) == -1);
    pthread_t th;
    CHECK(pthread_create(&th, NULL, late_finish_thread, &lf) == 0);
    CHECK(pfq_reclaim_slot(q, 5, ok_exec, q) == 0);
    CHECK(atomic_load_explicit(&lf.done, memory_order_acquire) == 1);
    demand_one(q, 5, 50);
    CHECK(pthread_join(th, NULL) == 0);

    /* A queued prefetch of another key is cancelled without any wait. */
    CHECK(pfq_enqueue_slot(q, 6, 60, 1, PFQ_PRIO_PF_D1, pfq_next_batch_id(q), 3, j2, 2) == 0);
    CHECK(pfq_reclaim_slot(q, 6, NULL, NULL) == 0);
    CHECK(pfq_key_inflight_slot(q, 60) == -1);

    /* A slot owned by demand is refused, never waited for: only pfq_wait_slots releases it. */
    uint32_t s7 = 7;
    CHECK(pfq_enqueue_slot(q, s7, 70, 0, PFQ_PRIO_DEMAND, pfq_next_batch_id(q), 3, j2, 2) == 0);
    CHECK(pfq_reclaim_slot(q, s7, ok_exec, q) == -1);
    CHECK(pfq_wait_slots(q, &s7, 1, ok_exec, q, NULL) == 0);
    pfq_destroy(q);
    printf("[PASS] test_reclaim_fixed_slot\n");
}

static void slow_stress_exec(void *vctx, const PfqJob *job, uint32_t tid) {
    struct timespec ts = {0, 50000l};
    nanosleep(&ts, NULL);
    stress_exec(vctx, job, tid);
}

/* Every key has one fixed slot, so demand keeps landing on slots whose prefetch was just cancelled. */
static void test_fixed_slot_stress(void) {
    enum { KEYS = 16, STEPS = 1000 };
    PfQueue *q = pfq_create(KEYS, KEYS, 3, 8);
    CHECK(q != NULL);
    StressCtx sctx;
    memset(&sctx, 0, sizeof(sctx));
    sctx.q = q;
    pthread_t th[3];
    WorkerArg args[3];
    for (int i = 0; i < 3; ++i) {
        args[i] = (WorkerArg){.q = q, .fn = slow_stress_exec, .ctx = &sctx, .tid = (uint32_t)(i + 1)};
        CHECK(pthread_create(&th[i], NULL, worker_thread, &args[i]) == 0);
    }
    PfqJob j2[2] = {0};
    uint32_t n_busy = 0;
    for (uint32_t step = 0; step < STEPS; ++step) {
        PfqReadyItem ri[KEYS];
        (void)pfq_drain_ready(q, ri, KEYS);
        for (uint32_t p = 0; p < 4; ++p) {
            uint32_t k = (step * 5u + p) % KEYS;
            if (pfq_slot_is_inflight(q, k)) continue;
            CHECK(pfq_enqueue_slot(q, k, k, 1, PFQ_PRIO_PF_D1, pfq_next_batch_id(q), 0, j2, 2) == 0);
        }
        if (step % 4u) {
            struct timespec ts = {0, 20000l}; /* Let workers start some chunks first. */
            nanosleep(&ts, NULL);
            (void)pfq_cancel_stale_layers(q, 1);
        }
        uint32_t ws[4];
        for (uint32_t p = 0; p < 4; ++p) {
            uint32_t k = (step * 5u + p) % KEYS;
            ws[p] = k;
            int32_t isl = pfq_key_inflight_slot(q, k);
            if (isl >= 0 && pfq_promote_late_slot(q, (uint32_t)isl, k)) continue;
            if (pfq_slot_is_inflight(q, k)) n_busy += 1u;
            CHECK(pfq_reclaim_slot(q, k, slow_stress_exec, &sctx) == 0);
            CHECK(atomic_load_explicit(&sctx.slot_busy_chk[k], memory_order_acquire) == 0);
            CHECK(pfq_enqueue_slot(q, k, k, 0, PFQ_PRIO_DEMAND, pfq_next_batch_id(q), 0, j2, 2) == 0);
        }
        CHECK(pfq_wait_slots(q, ws, 4, slow_stress_exec, &sctx, NULL) == 0);
    }
    pfq_cancel_and_drain_all(q, slow_stress_exec, &sctx);
    CHECK(pfq_inflight_count(q) == 0 && pfq_active_pf_slots(q) == 0 && pfq_active_pf_batches(q) == 0);
    pfq_stop(q);
    for (int i = 0; i < 3; ++i) CHECK(pthread_join(th[i], NULL) == 0);
    pfq_destroy(q);
    printf("[PASS] test_fixed_slot_stress (%u demands met a busy cancelled slot)\n", n_busy);
}

int main(void) {
    alarm(120); /* A lost wakeup or deadlock must fail, not hang. */
    test_per_slot_wait();
    test_priority_ordering();
    test_late_prefetch_promotion();
    test_cancel_and_reuse();
    test_eviction_never_hits_inflight_and_accounting();
    test_failed_prefetch_is_contained();
    test_drain_reclaims_abandoned_demand();
    test_oversized_ple_batch_queues_nothing();
    test_reclaim_fixed_slot();
    test_fixed_slot_stress();
    printf("\nALL pf_queue HOST UNIT TESTS PASSED!\n");
    return 0;
}
