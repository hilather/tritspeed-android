#pragma once
/*
 * Per-slot in-flight prefetch queue with 3 priority lanes (Demand > d=1 > d=2),
 * multi-batch tracking, cancel/reuse, eviction safety (`slot_inflight`), and
 * exact used/wasted/late/wait_on_pf_ns accounting (Spec §4.1 & §4.2).
 */
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PFQ_PRIO_DEMAND 0
#define PFQ_PRIO_PF_D1  1
#define PFQ_PRIO_PF_D2  2
#define PFQ_NUM_PRIOS   3

#define PFQ_JOB_EXPERT  0
#define PFQ_JOB_PLE     1

#define PFQ_SLOT_IDLE     0
#define PFQ_SLOT_INFLIGHT 1
#define PFQ_SLOT_READY    2
#define PFQ_SLOT_FAILED   3

typedef struct PfqJob {
    uint8_t  kind;       /* PFQ_JOB_EXPERT or PFQ_JOB_PLE */
    uint8_t  prio;       /* PFQ_PRIO_* */
    uint8_t  chunk_idx;  /* ExpertCache chunk_idx (253=ts, 254=q2, 255=scale, 0..1=fp4) */
    uint8_t  is_stage;
    uint16_t layer;
    uint16_t eid;
    uint32_t pslot;      /* Cache slot index (or PLE job index for PFQ_JOB_PLE) */
    uint32_t proj_idx;   /* ci | (nc << 4) for ts_on, or proj 0..2 */
    uint32_t batch_id;   /* Monotonic batch id (for cancel / multi-batch accounting) */
    uint32_t gen;        /* Per-slot reservation generation (guards stale queued chunks) */
} PfqJob;

typedef struct PfqReadyItem {
    int32_t key;
    int32_t slot;
    uint8_t ok;          /* 1 = succeeded, 0 = I/O error */
    uint8_t is_prefetch; /* 1 = prefetch, 0 = demand */
} PfqReadyItem;

typedef struct PfqStats {
    uint64_t pf_issued;
    uint64_t pf_used;
    uint64_t pf_wasted;
    uint64_t pf_late;
    uint64_t pf_cancelled;
    uint64_t wait_on_pf_ns;
    uint64_t demand_wait_ns;
} PfqStats;

typedef void (*PfqExecFn)(void *ctx, const PfqJob *job, uint32_t tid);

typedef struct PfQueue PfQueue;

/* Allocate and initialize a PfQueue for `num_slots` cache slots and `num_keys` (e.g. 41*256) expert keys. */
PfQueue *pfq_create(uint32_t num_slots, uint32_t num_keys, uint32_t max_pf_batches, uint32_t max_pf_slots);
void     pfq_destroy(PfQueue *q);

/* Signal workers to exit and wake them up. Safe to call multiple times. */
void     pfq_stop(PfQueue *q);

/* Fast lock-free checks for zero-miss (sinkguard) hot path and eviction guard. */
uint32_t pfq_inflight_count(const PfQueue *q);
uint32_t pfq_ready_count(const PfQueue *q);
uint32_t pfq_active_pf_batches(const PfQueue *q);
uint32_t pfq_active_pf_slots(const PfQueue *q);
int      pfq_slot_is_inflight(const PfQueue *q, uint32_t slot);
int32_t  pfq_key_inflight_slot(const PfQueue *q, uint32_t key);

/* Can we start a new prefetch batch of `want_slots` entries under the multi-batch limits? */
int      pfq_can_start_pf_batch(const PfQueue *q, uint32_t want_slots);

/* Allocate a fresh monotonic batch id (> 0). */
uint32_t pfq_next_batch_id(PfQueue *q);

/*
 * Reserve `slot` for `key` with `n_chunks` total I/O chunks and enqueue `jobs[0..n_chunks-1]` at `prio`.
 * Slot MUST currently be idle (`pfq_slot_is_inflight(q, slot) == 0`).
 * Returns 0 on success, -1 if slot busy / key already in flight / queue full.
 */
int      pfq_enqueue_slot(PfQueue *q, uint32_t slot, uint32_t key, uint8_t is_prefetch,
                          uint8_t prio, uint32_t batch_id, uint16_t target_layer,
                          const PfqJob *jobs, uint32_t n_chunks);

/*
 * Promote an already-in-flight prefetch `slot` when demand hits it late:
 *   - increments `pf_late`
 *   - moves any unstarted chunks of `slot` from PF_D1/PF_D2 to PFQ_PRIO_DEMAND
 *   - marks the slot as demanded-while-in-flight (for `wait_on_pf_ns` accounting)
 * Returns 1 if `slot` was in flight for `key` and promoted, 0 otherwise. A prefetch that already failed is
 * released and returns 0, so the caller treats `key` as a miss and issues its own demand read.
 */
int      pfq_promote_late_slot(PfQueue *q, uint32_t slot, uint32_t key);

/*
 * Wait ONLY until every slot in `slots[0..n_slots-1]` has finished all its chunks.
 * While waiting, the calling (main) thread helps execute `PFQ_PRIO_DEMAND` jobs via `exec_fn(ctx, &job, 0)`.
 * On return, each waited slot is returned to IDLE (caller immediately publishes it into `key_to_slot`
 * if `out_ok[i] == 1`). Unrelated in-flight prefetch slots continue running in background workers.
 * Returns 0 if all waited slots succeeded, -1 if any waited slot had an I/O error.
 */
int      pfq_wait_slots(PfQueue *q, const uint32_t *slots, uint32_t n_slots,
                        PfqExecFn exec_fn, void *ctx, uint8_t *out_ok);

/*
 * Non-blocking: drain completed (READY/FAILED) prefetch slots so the caller can publish them into
 * `key_to_slot` and mark `from_pf_unread`. Returns the number of drained items (<= max_out).
 */
uint32_t pfq_drain_ready(PfQueue *q, PfqReadyItem *out_items, uint32_t max_out);

/*
 * Cancel an in-flight prefetch slot (e.g. stale layer or shutdown). Unstarted chunks are skipped;
 * any chunk already executing in a worker finishes safely and releases `slot_inflight` without publishing.
 * Returns 1 if cancelled, 0 if slot was not a cancellable prefetch.
 */
int      pfq_cancel_slot(PfQueue *q, uint32_t slot);

/*
 * Make `slot` idle so a demand read can take it: cancels an undemanded prefetch, then waits for the chunks of the
 * cancelled read that already run on workers (never for queued ones). A cancelled key is no longer visible through
 * pfq_key_inflight_slot while such a chunk runs, so a caller that must use one fixed slot needs this before enqueue.
 * The calling thread helps with PFQ_PRIO_DEMAND jobs meanwhile.
 * Returns 0 once idle; -1 without waiting if a demand read owns the slot, or if the queue is stopped.
 */
int      pfq_reclaim_slot(PfQueue *q, uint32_t slot, PfqExecFn exec_fn, void *ctx);

/* Cancel all in-flight prefetch slots whose `target_layer < min_useful_layer`. Returns count cancelled. */
uint32_t pfq_cancel_stale_layers(PfQueue *q, uint16_t min_useful_layer);

/* Cancel every busy slot, including demand slots abandoned by a failed step, and wait until all active worker I/O
 * finishes (used at shutdown/chunk). */
void     pfq_cancel_and_drain_all(PfQueue *q, PfqExecFn exec_fn, void *ctx);

/*
 * Run a synchronous PLE job batch at `PFQ_PRIO_DEMAND` priority (preempting queued prefetches,
 * never stalling behind unrelated in-flight prefetch slots!).
 * Returns 0 on success, -1 on I/O error, or -1 with nothing queued if the batch does not fit in the ring.
 */
int      pfq_run_ple_batch(PfQueue *q, const PfqJob *jobs, uint32_t n_jobs,
                           PfqExecFn exec_fn, void *ctx);

/* Worker thread entry helper: blocks until a job is available or `pfq_stop` is called.
 * Returns 1 and fills `*out_job` if a job was popped; returns 0 when stopped. */
int      pfq_worker_pop(PfQueue *q, PfqJob *out_job);

/* Called by a worker thread (or main thread) immediately after `exec_fn` finishes a popped job.
 * `io_err` must be the result of this job alone: it decides only the job's own slot (or PLE batch). */
void     pfq_job_complete(PfQueue *q, const PfqJob *job, int io_err);

/* Exact prefetch used/wasted bookkeeping (matching tritspeed_direct_io.h): */
void     pfq_mark_published_from_pf(PfQueue *q, uint32_t slot);
void     pfq_mark_demand_hit_slot(PfQueue *q, uint32_t slot);
void     pfq_mark_evicted_slot(PfQueue *q, uint32_t slot);
int      pfq_slot_is_pf_unread(const PfQueue *q, uint32_t slot);

/* Snapshot counters (delta-friendly for VK_STEP_TIMING). */
void     pfq_get_stats(const PfQueue *q, PfqStats *out);

#ifdef __cplusplus
}
#endif
