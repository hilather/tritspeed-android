#define _POSIX_C_SOURCE 200809L
#include "pf_queue.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define PFQ_RING_CAP 512u
#define PFQ_RING_MASK (PFQ_RING_CAP - 1u)

typedef struct PfqSlotState {
    uint8_t  state;        /* PFQ_SLOT_* */
    uint8_t  is_prefetch;
    uint8_t  prio;
    uint8_t  cancelled;
    uint8_t  demanded;     /* 1 if demand waited on this prefetch slot (late) */
    uint8_t  io_err;
    uint8_t  in_ready_list;
    uint16_t target_layer;
    uint16_t chunks_total;
    uint16_t chunks_started;
    uint16_t chunks_done;
    uint32_t batch_id;
    uint32_t gen;
    int32_t  key;
    uint64_t done_ns;
} PfqSlotState;

typedef struct PfqRing {
    PfqJob   items[PFQ_RING_CAP];
    uint32_t head;
    uint32_t tail;
    uint32_t count;
} PfqRing;

struct PfQueue {
    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;

    uint32_t num_slots;
    uint32_t num_keys;
    uint32_t max_pf_batches;
    uint32_t max_pf_slots;

    PfqSlotState    *slots;
    _Atomic uint8_t *slot_inflight;       /* 1 while slot is reserved/in-flight/ready-unclaimed */
    uint8_t         *slot_from_pf_unread; /* 1 if published from prefetch & not yet demanded */
    int32_t         *key_to_inflight;     /* key -> slot or -1 (protected by mu) */

    PfqRing          rings[PFQ_NUM_PRIOS];

    /* Ready prefetch slot list (bounded by num_slots) */
    uint32_t        *ready_list;
    uint32_t         ready_head;
    uint32_t         ready_tail;

    /* PLE synchronous batch tracking (at most one active PLE batch at a time) */
    uint32_t         ple_batch_id;
    uint32_t         ple_total;
    uint32_t         ple_done;
    int              ple_err;

    uint32_t         next_batch_id;
    int              stopped;

    _Atomic uint32_t inflight_cnt;
    _Atomic uint32_t ready_cnt;
    _Atomic uint32_t pf_active_slots;
    _Atomic uint32_t pf_active_batches;

    /* Active prefetch batch refcounts (small open table since max_pf_batches <= 16) */
    uint32_t         batch_ids[32];
    uint32_t         batch_refs[32];

    PfqStats         stats;
};

static uint64_t pfq_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static int ring_push(PfqRing *r, const PfqJob *j) {
    if (r->count >= PFQ_RING_CAP) return -1;
    r->items[r->tail] = *j;
    r->tail = (r->tail + 1u) & PFQ_RING_MASK;
    r->count += 1u;
    return 0;
}

static int ring_pop(PfqRing *r, PfqJob *out) {
    if (r->count == 0u) return 0;
    *out = r->items[r->head];
    r->head = (r->head + 1u) & PFQ_RING_MASK;
    r->count -= 1u;
    return 1;
}

static void batch_ref_inc_locked(PfQueue *q, uint32_t bid) {
    int free_idx = -1;
    for (int i = 0; i < 32; ++i) {
        if (q->batch_refs[i] > 0u && q->batch_ids[i] == bid) {
            q->batch_refs[i] += 1u;
            return;
        }
        if (q->batch_refs[i] == 0u && free_idx < 0) free_idx = i;
    }
    if (free_idx >= 0) {
        q->batch_ids[free_idx] = bid;
        q->batch_refs[free_idx] = 1u;
        atomic_fetch_add_explicit(&q->pf_active_batches, 1u, memory_order_release);
    }
}

static void batch_ref_dec_locked(PfQueue *q, uint32_t bid) {
    for (int i = 0; i < 32; ++i) {
        if (q->batch_refs[i] > 0u && q->batch_ids[i] == bid) {
            q->batch_refs[i] -= 1u;
            if (q->batch_refs[i] == 0u) {
                q->batch_ids[i] = 0u;
                atomic_fetch_sub_explicit(&q->pf_active_batches, 1u, memory_order_release);
            }
            return;
        }
    }
}

static void ready_push_locked(PfQueue *q, uint32_t slot) {
    if (q->slots[slot].in_ready_list) return;
    q->slots[slot].in_ready_list = 1u;
    q->ready_list[q->ready_tail] = slot;
    q->ready_tail = (q->ready_tail + 1u) % q->num_slots;
    atomic_fetch_add_explicit(&q->ready_cnt, 1u, memory_order_release);
}

static int ready_pop_locked(PfQueue *q, uint32_t *out_slot) {
    if (atomic_load_explicit(&q->ready_cnt, memory_order_acquire) == 0u) return 0;
    uint32_t sl = q->ready_list[q->ready_head];
    q->ready_head = (q->ready_head + 1u) % q->num_slots;
    atomic_fetch_sub_explicit(&q->ready_cnt, 1u, memory_order_release);
    if (sl < q->num_slots) q->slots[sl].in_ready_list = 0u;
    *out_slot = sl;
    return 1;
}

static void ready_remove_slot_locked(PfQueue *q, uint32_t slot) {
    if (slot >= q->num_slots || !q->slots[slot].in_ready_list) return;
    uint32_t cnt = atomic_load_explicit(&q->ready_cnt, memory_order_acquire);
    uint32_t new_cnt = 0u;
    for (uint32_t i = 0u; i < cnt; ++i) {
        uint32_t sl = q->ready_list[(q->ready_head + i) % q->num_slots];
        if (sl == slot) continue;
        q->ready_list[(q->ready_head + new_cnt) % q->num_slots] = sl;
        new_cnt += 1u;
    }
    q->ready_tail = (q->ready_head + new_cnt) % q->num_slots;
    atomic_store_explicit(&q->ready_cnt, new_cnt, memory_order_release);
    q->slots[slot].in_ready_list = 0u;
}

/* Remove any unstarted jobs matching (slot, gen) from `ring`, returning how many were removed. */
static uint32_t ring_extract_slot_jobs(PfqRing *r, uint32_t slot, uint32_t gen, PfqJob *extracted, uint32_t max_ext) {
    if (r->count == 0u) return 0u;
    uint32_t n = r->count;
    uint32_t kept = 0u;
    uint32_t ext = 0u;
    PfqJob tmp[PFQ_RING_CAP];
    for (uint32_t i = 0u; i < n; ++i) {
        PfqJob j = r->items[(r->head + i) & PFQ_RING_MASK];
        if (j.kind == PFQ_JOB_EXPERT && j.pslot == slot && j.gen == gen) {
            if (extracted && ext < max_ext) extracted[ext] = j;
            ext += 1u;
        } else {
            tmp[kept++] = j;
        }
    }
    r->head = 0u;
    r->tail = kept & PFQ_RING_MASK;
    r->count = kept;
    if (kept > 0u) memcpy(r->items, tmp, kept * sizeof(PfqJob));
    return ext;
}

/* Return `slot` to IDLE without publishing it (cancelled, failed or abandoned). */
static void release_slot_locked(PfQueue *q, uint32_t slot) {
    PfqSlotState *st = &q->slots[slot];
    ready_remove_slot_locked(q, slot);
    if (st->is_prefetch) {
        batch_ref_dec_locked(q, st->batch_id);
        atomic_fetch_sub_explicit(&q->pf_active_slots, 1u, memory_order_release);
    }
    if (st->key >= 0 && (uint32_t)st->key < q->num_keys && q->key_to_inflight[st->key] == (int32_t)slot) {
        q->key_to_inflight[st->key] = -1;
    }
    st->state = PFQ_SLOT_IDLE;
    st->key = -1;
    st->cancelled = 0u;
    st->demanded = 0u;
    st->is_prefetch = 0u;
    st->chunks_total = 0u;
    st->chunks_started = 0u;
    st->chunks_done = 0u;
    atomic_store_explicit(&q->slot_inflight[slot], 0u, memory_order_release);
    atomic_fetch_sub_explicit(&q->inflight_cnt, 1u, memory_order_release);
    pthread_cond_broadcast(&q->cv_done);
}

PfQueue *pfq_create(uint32_t num_slots, uint32_t num_keys, uint32_t max_pf_batches, uint32_t max_pf_slots) {
    if (num_slots == 0u || num_keys == 0u) return NULL;
    PfQueue *q = (PfQueue *)calloc(1u, sizeof(PfQueue));
    if (!q) return NULL;

    q->num_slots = num_slots;
    q->num_keys = num_keys;
    q->max_pf_batches = max_pf_batches > 0u ? (max_pf_batches > 16u ? 16u : max_pf_batches) : 3u;
    q->max_pf_slots = max_pf_slots > 0u ? max_pf_slots : 16u;
    q->next_batch_id = 1u;

    q->slots = (PfqSlotState *)calloc(num_slots, sizeof(PfqSlotState));
    q->slot_inflight = (_Atomic uint8_t *)calloc(num_slots, sizeof(_Atomic uint8_t));
    q->slot_from_pf_unread = (uint8_t *)calloc(num_slots, sizeof(uint8_t));
    q->key_to_inflight = (int32_t *)malloc(num_keys * sizeof(int32_t));
    q->ready_list = (uint32_t *)calloc(num_slots, sizeof(uint32_t));

    if (!q->slots || !q->slot_inflight || !q->slot_from_pf_unread || !q->key_to_inflight || !q->ready_list) {
        free(q->slots);
        free(q->slot_inflight);
        free(q->slot_from_pf_unread);
        free(q->key_to_inflight);
        free(q->ready_list);
        free(q);
        return NULL;
    }

    for (uint32_t i = 0u; i < num_slots; ++i) {
        q->slots[i].state = PFQ_SLOT_IDLE;
        q->slots[i].key = -1;
        atomic_init(&q->slot_inflight[i], 0u);
    }
    for (uint32_t k = 0u; k < num_keys; ++k) q->key_to_inflight[k] = -1;

    atomic_init(&q->inflight_cnt, 0u);
    atomic_init(&q->ready_cnt, 0u);
    atomic_init(&q->pf_active_slots, 0u);
    atomic_init(&q->pf_active_batches, 0u);

    pthread_mutex_init(&q->mu, NULL);
    pthread_cond_init(&q->cv_work, NULL);
    pthread_cond_init(&q->cv_done, NULL);
    return q;
}

void pfq_destroy(PfQueue *q) {
    if (!q) return;
    pfq_stop(q);
    pthread_cond_destroy(&q->cv_done);
    pthread_cond_destroy(&q->cv_work);
    pthread_mutex_destroy(&q->mu);
    free(q->ready_list);
    free(q->key_to_inflight);
    free(q->slot_from_pf_unread);
    free(q->slot_inflight);
    free(q->slots);
    free(q);
}

void pfq_stop(PfQueue *q) {
    if (!q) return;
    pthread_mutex_lock(&q->mu);
    q->stopped = 1;
    pthread_cond_broadcast(&q->cv_work);
    pthread_cond_broadcast(&q->cv_done);
    pthread_mutex_unlock(&q->mu);
}

uint32_t pfq_inflight_count(const PfQueue *q) {
    return q ? atomic_load_explicit(&q->inflight_cnt, memory_order_acquire) : 0u;
}

uint32_t pfq_ready_count(const PfQueue *q) {
    return q ? atomic_load_explicit(&q->ready_cnt, memory_order_acquire) : 0u;
}

uint32_t pfq_active_pf_batches(const PfQueue *q) {
    return q ? atomic_load_explicit(&q->pf_active_batches, memory_order_acquire) : 0u;
}

uint32_t pfq_active_pf_slots(const PfQueue *q) {
    return q ? atomic_load_explicit(&q->pf_active_slots, memory_order_acquire) : 0u;
}

int pfq_slot_is_inflight(const PfQueue *q, uint32_t slot) {
    if (!q || slot >= q->num_slots) return 0;
    return atomic_load_explicit(&q->slot_inflight[slot], memory_order_acquire) != 0u;
}

int32_t pfq_key_inflight_slot(const PfQueue *q, uint32_t key) {
    if (!q || key >= q->num_keys) return -1;
    if (atomic_load_explicit(&q->inflight_cnt, memory_order_acquire) == 0u) return -1;
    pthread_mutex_lock(&((PfQueue *)q)->mu);
    int32_t sl = q->key_to_inflight[key];
    pthread_mutex_unlock(&((PfQueue *)q)->mu);
    return sl;
}

int pfq_can_start_pf_batch(const PfQueue *q, uint32_t want_slots) {
    if (!q || want_slots == 0u) return 0;
    uint32_t ab = atomic_load_explicit(&q->pf_active_batches, memory_order_acquire);
    uint32_t as = atomic_load_explicit(&q->pf_active_slots, memory_order_acquire);
    return (ab < q->max_pf_batches) && (as + want_slots <= q->max_pf_slots);
}

uint32_t pfq_next_batch_id(PfQueue *q) {
    if (!q) return 0u;
    pthread_mutex_lock(&q->mu);
    uint32_t bid = q->next_batch_id++;
    if (q->next_batch_id == 0u) q->next_batch_id = 1u;
    pthread_mutex_unlock(&q->mu);
    return bid;
}

int pfq_enqueue_slot(PfQueue *q, uint32_t slot, uint32_t key, uint8_t is_prefetch,
                     uint8_t prio, uint32_t batch_id, uint16_t target_layer,
                     const PfqJob *jobs, uint32_t n_chunks) {
    if (!q || slot >= q->num_slots || key >= q->num_keys || !jobs || n_chunks == 0u || n_chunks > 32u) {
        return -1;
    }
    if (prio >= PFQ_NUM_PRIOS) prio = PFQ_PRIO_PF_D2;

    pthread_mutex_lock(&q->mu);
    PfqSlotState *st = &q->slots[slot];
    if (st->state != PFQ_SLOT_IDLE || q->key_to_inflight[key] >= 0) {
        pthread_mutex_unlock(&q->mu);
        return -1;
    }
    if (q->rings[prio].count + n_chunks > PFQ_RING_CAP) {
        pthread_mutex_unlock(&q->mu);
        return -1;
    }

    st->gen += 1u;
    if (st->gen == 0u) st->gen = 1u;
    st->state = PFQ_SLOT_INFLIGHT;
    st->is_prefetch = is_prefetch ? 1u : 0u;
    st->prio = prio;
    st->cancelled = 0u;
    st->demanded = 0u;
    st->io_err = 0u;
    st->target_layer = target_layer;
    st->chunks_total = (uint16_t)n_chunks;
    st->chunks_started = 0u;
    st->chunks_done = 0u;
    st->batch_id = batch_id;
    st->key = (int32_t)key;
    st->done_ns = 0u;

    q->key_to_inflight[key] = (int32_t)slot;
    atomic_store_explicit(&q->slot_inflight[slot], 1u, memory_order_release);
    atomic_fetch_add_explicit(&q->inflight_cnt, 1u, memory_order_release);

    if (is_prefetch) {
        batch_ref_inc_locked(q, batch_id);
        atomic_fetch_add_explicit(&q->pf_active_slots, 1u, memory_order_release);
        q->stats.pf_issued += 1u;
    }

    for (uint32_t i = 0u; i < n_chunks; ++i) {
        PfqJob j = jobs[i];
        j.kind = PFQ_JOB_EXPERT;
        j.prio = prio;
        j.pslot = slot;
        j.batch_id = batch_id;
        j.gen = st->gen;
        (void)ring_push(&q->rings[prio], &j);
    }

    pthread_cond_broadcast(&q->cv_work);
    pthread_mutex_unlock(&q->mu);
    return 0;
}

int pfq_promote_late_slot(PfQueue *q, uint32_t slot, uint32_t key) {
    if (!q || slot >= q->num_slots || key >= q->num_keys) return 0;
    pthread_mutex_lock(&q->mu);
    PfqSlotState *st = &q->slots[slot];
    if (!st->is_prefetch ||
        (st->state != PFQ_SLOT_INFLIGHT && st->state != PFQ_SLOT_READY && st->state != PFQ_SLOT_FAILED) ||
        st->key != (int32_t)key || st->cancelled) {
        pthread_mutex_unlock(&q->mu);
        return 0;
    }
    if (st->state == PFQ_SLOT_FAILED) {
        /* The speculative read already failed: drop it so the caller issues its own demand read. */
        release_slot_locked(q, slot);
        pthread_mutex_unlock(&q->mu);
        return 0;
    }
    if (st->is_prefetch && !st->demanded) {
        st->demanded = 1u;
        if (st->state == PFQ_SLOT_INFLIGHT) {
            q->stats.pf_late += 1u;
        }
    }
    /* Move any unstarted chunks from lower priority rings up to PFQ_PRIO_DEMAND */
    if (st->state == PFQ_SLOT_INFLIGHT && st->prio > PFQ_PRIO_DEMAND) {
        PfqJob moved[32];
        uint32_t n_mov = ring_extract_slot_jobs(&q->rings[st->prio], slot, st->gen, moved, 32u);
        for (uint32_t i = 0u; i < n_mov; ++i) {
            moved[i].prio = PFQ_PRIO_DEMAND;
            if (ring_push(&q->rings[PFQ_PRIO_DEMAND], &moved[i]) != 0) {
                /* Should never happen with cap=512; fall back to original ring */
                moved[i].prio = st->prio;
                (void)ring_push(&q->rings[st->prio], &moved[i]);
            }
        }
        st->prio = PFQ_PRIO_DEMAND;
        if (n_mov > 0u) pthread_cond_broadcast(&q->cv_work);
    }
    pthread_mutex_unlock(&q->mu);
    return 1;
}

static int pop_job_locked(PfQueue *q, int demand_only, PfqJob *out_job) {
    uint32_t max_p = demand_only ? 1u : PFQ_NUM_PRIOS;
    for (uint32_t p = 0u; p < max_p; ++p) {
        while (ring_pop(&q->rings[p], out_job)) {
            if (out_job->kind == PFQ_JOB_PLE) {
                return 1;
            }
            if (out_job->pslot >= q->num_slots) continue;
            PfqSlotState *st = &q->slots[out_job->pslot];
            if (st->state != PFQ_SLOT_INFLIGHT || st->gen != out_job->gen) {
                continue; /* Stale job */
            }
            if (st->cancelled) {
                /* Skip unstarted chunk of cancelled slot without touching flash! */
                st->chunks_done += 1u;
                if (st->chunks_done >= st->chunks_total) {
                    release_slot_locked(q, out_job->pslot);
                }
                continue;
            }
            st->chunks_started += 1u;
            return 1;
        }
    }
    return 0;
}

int pfq_worker_pop(PfQueue *q, PfqJob *out_job) {
    if (!q || !out_job) return 0;
    pthread_mutex_lock(&q->mu);
    while (1) {
        if (pop_job_locked(q, 0, out_job)) {
            pthread_mutex_unlock(&q->mu);
            return 1;
        }
        if (q->stopped) {
            pthread_mutex_unlock(&q->mu);
            return 0;
        }
        pthread_cond_wait(&q->cv_work, &q->mu);
    }
}

void pfq_job_complete(PfQueue *q, const PfqJob *job, int io_err) {
    if (!q || !job) return;
    uint64_t t_done = pfq_now_ns();
    pthread_mutex_lock(&q->mu);
    if (job->kind == PFQ_JOB_PLE) {
        if (job->batch_id != q->ple_batch_id) {
            pthread_mutex_unlock(&q->mu);
            return;
        }
        if (io_err) q->ple_err = 1;
        q->ple_done += 1u;
        if (q->ple_done >= q->ple_total) {
            pthread_cond_broadcast(&q->cv_done);
        }
        pthread_mutex_unlock(&q->mu);
        return;
    }

    uint32_t sl = job->pslot;
    if (sl >= q->num_slots) {
        pthread_mutex_unlock(&q->mu);
        return;
    }
    PfqSlotState *st = &q->slots[sl];
    if (st->state != PFQ_SLOT_INFLIGHT || st->gen != job->gen) {
        pthread_mutex_unlock(&q->mu);
        return;
    }
    if (io_err) st->io_err = 1u;
    st->chunks_done += 1u;
    if (st->chunks_done >= st->chunks_total) {
        st->done_ns = t_done;
        if (st->cancelled) {
            release_slot_locked(q, sl);
        } else {
            st->state = st->io_err ? PFQ_SLOT_FAILED : PFQ_SLOT_READY;
            if (st->is_prefetch && !st->demanded) {
                ready_push_locked(q, sl);
            }
            pthread_cond_broadcast(&q->cv_done);
        }
    }
    pthread_mutex_unlock(&q->mu);
}

int pfq_wait_slots(PfQueue *q, const uint32_t *slots, uint32_t n_slots,
                   PfqExecFn exec_fn, void *ctx, uint8_t *out_ok) {
    if (!q || n_slots == 0u) return 0;
    uint64_t t0 = pfq_now_ns();
    int any_err = 0;

    pthread_mutex_lock(&q->mu);
    while (1) {
        int all_done = 1;
        for (uint32_t i = 0u; i < n_slots; ++i) {
            uint32_t sl = slots[i];
            if (sl >= q->num_slots) continue;
            if (q->slots[sl].state == PFQ_SLOT_INFLIGHT) {
                all_done = 0;
                break;
            }
        }
        if (all_done) break;

        /* Help execute PFQ_PRIO_DEMAND jobs on the calling thread so n_bg==0 works and latency stays minimal */
        PfqJob job;
        if (exec_fn && pop_job_locked(q, 1, &job)) {
            pthread_mutex_unlock(&q->mu);
            exec_fn(ctx, &job, 0u);
            /* Note: caller's exec_fn is responsible for calling pfq_job_complete OR we check if done?
             * Convention: exec_fn performs I/O ONLY; pfq_wait_slots calls pfq_job_complete with 0 unless
             * exec_fn sets an error? Better: exec_fn runs the I/O and we track io_err cleanly via exec_fn
             * returning nothing? Wait: let's have pfq_wait_slots call pfq_job_complete ONLY if exec_fn
             * doesn't! Even simpler: in this API, exec_fn does the read and calls pfq_job_complete(q, job, err)
             * — wait, that's cleaner because workerMain also calls exec_fn -> pfq_job_complete! */
            pthread_mutex_lock(&q->mu);
            continue;
        }
        if (q->stopped) break;
        pthread_cond_wait(&q->cv_done, &q->mu);
    }

    uint64_t t_end = pfq_now_ns();
    uint64_t max_pf_done_ns = 0u;
    int had_pf_wait = 0;

    for (uint32_t i = 0u; i < n_slots; ++i) {
        uint32_t sl = slots[i];
        if (sl >= q->num_slots) {
            if (out_ok) out_ok[i] = 0u;
            any_err = 1;
            continue;
        }
        PfqSlotState *st = &q->slots[sl];
        ready_remove_slot_locked(q, sl);
        uint8_t ok = (st->state == PFQ_SLOT_READY && st->io_err == 0u) ? 1u : 0u;
        if (out_ok) out_ok[i] = ok;
        if (!ok) any_err = 1;

        if (st->is_prefetch) {
            if (st->done_ns > t0 && st->done_ns > max_pf_done_ns) {
                max_pf_done_ns = st->done_ns;
                had_pf_wait = 1;
            }
            if (ok) {
                /* Demanded while in-flight (or ready): counts as a used prefetch immediately! */
                q->stats.pf_used += 1u;
            }
            batch_ref_dec_locked(q, st->batch_id);
            atomic_fetch_sub_explicit(&q->pf_active_slots, 1u, memory_order_release);
        }

        if (st->key >= 0 && (uint32_t)st->key < q->num_keys && q->key_to_inflight[st->key] == (int32_t)sl) {
            q->key_to_inflight[st->key] = -1;
        }
        st->state = PFQ_SLOT_IDLE;
        st->key = -1;
        st->is_prefetch = 0u;
        st->demanded = 0u;
        st->cancelled = 0u;
        st->chunks_total = 0u;
        st->chunks_started = 0u;
        st->chunks_done = 0u;
        q->slot_from_pf_unread[sl] = 0u;
        atomic_store_explicit(&q->slot_inflight[sl], 0u, memory_order_release);
        atomic_fetch_sub_explicit(&q->inflight_cnt, 1u, memory_order_release);
    }

    uint64_t total_wait = (t_end > t0) ? (t_end - t0) : 0u;
    q->stats.demand_wait_ns += total_wait;
    if (had_pf_wait && max_pf_done_ns > t0) {
        uint64_t pf_w = max_pf_done_ns - t0;
        if (pf_w > total_wait) pf_w = total_wait;
        q->stats.wait_on_pf_ns += pf_w;
    }

    pthread_mutex_unlock(&q->mu);
    return any_err ? -1 : 0;
}

uint32_t pfq_drain_ready(PfQueue *q, PfqReadyItem *out_items, uint32_t max_out) {
    if (!q || !out_items || max_out == 0u) return 0u;
    if (atomic_load_explicit(&q->ready_cnt, memory_order_acquire) == 0u) return 0u;

    uint32_t n = 0u;
    pthread_mutex_lock(&q->mu);
    uint32_t sl = 0u;
    while (n < max_out && ready_pop_locked(q, &sl)) {
        if (sl >= q->num_slots) continue;
        PfqSlotState *st = &q->slots[sl];
        if (st->state != PFQ_SLOT_READY && st->state != PFQ_SLOT_FAILED) {
            /* Already claimed by pfq_wait_slots via late promotion */
            continue;
        }
        uint8_t ok = (st->state == PFQ_SLOT_READY && st->io_err == 0u) ? 1u : 0u;
        out_items[n].key = st->key;
        out_items[n].slot = (int32_t)sl;
        out_items[n].ok = ok;
        out_items[n].is_prefetch = st->is_prefetch;
        n += 1u;

        if (st->is_prefetch) {
            batch_ref_dec_locked(q, st->batch_id);
            atomic_fetch_sub_explicit(&q->pf_active_slots, 1u, memory_order_release);
        }
        if (st->key >= 0 && (uint32_t)st->key < q->num_keys && q->key_to_inflight[st->key] == (int32_t)sl) {
            q->key_to_inflight[st->key] = -1;
        }
        q->slot_from_pf_unread[sl] = (ok && st->is_prefetch) ? 1u : 0u;

        st->state = PFQ_SLOT_IDLE;
        st->key = -1;
        st->is_prefetch = 0u;
        st->demanded = 0u;
        st->cancelled = 0u;
        st->chunks_total = 0u;
        st->chunks_started = 0u;
        st->chunks_done = 0u;
        atomic_store_explicit(&q->slot_inflight[sl], 0u, memory_order_release);
        atomic_fetch_sub_explicit(&q->inflight_cnt, 1u, memory_order_release);
    }
    pthread_mutex_unlock(&q->mu);
    return n;
}

/* Cancel a busy slot whoever owns it. The slot turns IDLE here, or when its last running chunk completes. */
static void discard_slot_locked(PfQueue *q, uint32_t slot) {
    PfqSlotState *st = &q->slots[slot];
    if (st->state == PFQ_SLOT_IDLE || st->cancelled) return;

    st->cancelled = 1u;
    if (st->is_prefetch) q->stats.pf_cancelled += 1u;
    if (st->key >= 0 && (uint32_t)st->key < q->num_keys && q->key_to_inflight[st->key] == (int32_t)slot) {
        q->key_to_inflight[st->key] = -1;
    }

    if (st->state == PFQ_SLOT_READY || st->state == PFQ_SLOT_FAILED) {
        /* Already completed, not yet published: release immediately (drain_ready will skip IDLE) */
        release_slot_locked(q, slot);
        return;
    }

    /* Pull any unstarted chunks straight out of all rings so slot can release immediately if 0 started! */
    uint32_t removed = 0u;
    for (uint32_t p = 0u; p < PFQ_NUM_PRIOS; ++p) {
        removed += ring_extract_slot_jobs(&q->rings[p], slot, st->gen, NULL, 0u);
    }
    st->chunks_done += (uint16_t)removed;
    if (st->chunks_done >= st->chunks_total) {
        release_slot_locked(q, slot);
    }
}

static int cancel_slot_locked(PfQueue *q, uint32_t slot) {
    if (slot >= q->num_slots) return 0;
    const PfqSlotState *st = &q->slots[slot];
    if (st->state == PFQ_SLOT_IDLE || !st->is_prefetch || st->cancelled || st->demanded) return 0;
    discard_slot_locked(q, slot);
    return 1;
}

int pfq_cancel_slot(PfQueue *q, uint32_t slot) {
    if (!q) return 0;
    pthread_mutex_lock(&q->mu);
    int rc = cancel_slot_locked(q, slot);
    pthread_mutex_unlock(&q->mu);
    return rc;
}

int pfq_reclaim_slot(PfQueue *q, uint32_t slot, PfqExecFn exec_fn, void *ctx) {
    if (!q || slot >= q->num_slots) return -1;
    if (!pfq_slot_is_inflight(q, slot)) return 0;
    uint64_t t0 = pfq_now_ns();
    int rc = 0;
    pthread_mutex_lock(&q->mu);
    PfqSlotState *st = &q->slots[slot];
    (void)cancel_slot_locked(q, slot);
    if (st->state != PFQ_SLOT_IDLE && !st->cancelled) {
        /* Owned by a demand read that only pfq_wait_slots can release: waiting here would never return. */
        pthread_mutex_unlock(&q->mu);
        return -1;
    }
    /* A cancelled slot has no queued chunks left, only chunks already running on workers. */
    while (st->state != PFQ_SLOT_IDLE) {
        PfqJob job;
        if (exec_fn && pop_job_locked(q, 1, &job)) {
            pthread_mutex_unlock(&q->mu);
            exec_fn(ctx, &job, 0u);
            pthread_mutex_lock(&q->mu);
            continue;
        }
        if (q->stopped) {
            rc = -1;
            break;
        }
        pthread_cond_wait(&q->cv_done, &q->mu);
    }
    uint64_t waited = pfq_now_ns() - t0;
    q->stats.demand_wait_ns += waited;
    q->stats.wait_on_pf_ns += waited;
    pthread_mutex_unlock(&q->mu);
    return rc;
}

uint32_t pfq_cancel_stale_layers(PfQueue *q, uint16_t min_useful_layer) {
    if (!q || atomic_load_explicit(&q->pf_active_slots, memory_order_acquire) == 0u) return 0u;
    uint32_t cnt = 0u;
    pthread_mutex_lock(&q->mu);
    for (uint32_t sl = 0u; sl < q->num_slots; ++sl) {
        PfqSlotState *st = &q->slots[sl];
        if (st->state == PFQ_SLOT_INFLIGHT && st->is_prefetch && !st->demanded && !st->cancelled) {
            if (st->target_layer < min_useful_layer) {
                cnt += (uint32_t)cancel_slot_locked(q, sl);
            }
        }
    }
    pthread_mutex_unlock(&q->mu);
    return cnt;
}

void pfq_cancel_and_drain_all(PfQueue *q, PfqExecFn exec_fn, void *ctx) {
    if (!q) return;
    pthread_mutex_lock(&q->mu);
    /* Demand slots still held here were abandoned by a failed step; nobody else will ever claim them. */
    for (uint32_t sl = 0u; sl < q->num_slots; ++sl) discard_slot_locked(q, sl);
    while (atomic_load_explicit(&q->inflight_cnt, memory_order_acquire) > 0u) {
        PfqJob job;
        if (exec_fn && pop_job_locked(q, 0, &job)) {
            pthread_mutex_unlock(&q->mu);
            exec_fn(ctx, &job, 0u);
            pthread_mutex_lock(&q->mu);
            continue;
        }
        if (q->stopped) break;
        pthread_cond_wait(&q->cv_done, &q->mu);
    }
    /* Clear ready ring indices */
    for (uint32_t sl = 0u; sl < q->num_slots; ++sl) q->slots[sl].in_ready_list = 0u;
    q->ready_head = 0u;
    q->ready_tail = 0u;
    atomic_store_explicit(&q->ready_cnt, 0u, memory_order_release);
    pthread_mutex_unlock(&q->mu);
}

int pfq_run_ple_batch(PfQueue *q, const PfqJob *jobs, uint32_t n_jobs,
                      PfqExecFn exec_fn, void *ctx) {
    if (!q || !jobs || n_jobs == 0u) return 0;
    pthread_mutex_lock(&q->mu);
    if (n_jobs > PFQ_RING_CAP - q->rings[PFQ_PRIO_DEMAND].count) {
        pthread_mutex_unlock(&q->mu);
        return -1;
    }
    uint32_t bid = q->next_batch_id++;
    if (q->next_batch_id == 0u) q->next_batch_id = 1u;
    q->ple_batch_id = bid;
    q->ple_total = n_jobs;
    q->ple_done = 0u;
    q->ple_err = 0;

    for (uint32_t i = 0u; i < n_jobs; ++i) {
        PfqJob j = jobs[i];
        j.kind = PFQ_JOB_PLE;
        j.prio = PFQ_PRIO_DEMAND;
        j.batch_id = bid;
        (void)ring_push(&q->rings[PFQ_PRIO_DEMAND], &j);
    }
    pthread_cond_broadcast(&q->cv_work);

    while (q->ple_done < q->ple_total) {
        PfqJob job;
        if (exec_fn && pop_job_locked(q, 1, &job)) {
            pthread_mutex_unlock(&q->mu);
            exec_fn(ctx, &job, 0u);
            pthread_mutex_lock(&q->mu);
            continue;
        }
        if (q->stopped) break;
        pthread_cond_wait(&q->cv_done, &q->mu);
    }
    int err = q->ple_err || q->ple_done < q->ple_total;
    pthread_mutex_unlock(&q->mu);
    return err ? -1 : 0;
}

void pfq_mark_published_from_pf(PfQueue *q, uint32_t slot) {
    if (!q || slot >= q->num_slots) return;
    q->slot_from_pf_unread[slot] = 1u;
}

void pfq_mark_demand_hit_slot(PfQueue *q, uint32_t slot) {
    if (!q || slot >= q->num_slots) return;
    if (q->slot_from_pf_unread[slot]) {
        q->slot_from_pf_unread[slot] = 0u;
        pthread_mutex_lock(&q->mu);
        q->stats.pf_used += 1u;
        pthread_mutex_unlock(&q->mu);
    }
}

void pfq_mark_evicted_slot(PfQueue *q, uint32_t slot) {
    if (!q || slot >= q->num_slots) return;
    if (q->slot_from_pf_unread[slot]) {
        q->slot_from_pf_unread[slot] = 0u;
        pthread_mutex_lock(&q->mu);
        q->stats.pf_wasted += 1u;
        pthread_mutex_unlock(&q->mu);
    }
}

int pfq_slot_is_pf_unread(const PfQueue *q, uint32_t slot) {
    if (!q || slot >= q->num_slots) return 0;
    return q->slot_from_pf_unread[slot] != 0u;
}

void pfq_get_stats(const PfQueue *q, PfqStats *out) {
    if (!q || !out) return;
    pthread_mutex_lock(&((PfQueue *)q)->mu);
    *out = q->stats;
    pthread_mutex_unlock(&((PfQueue *)q)->mu);
}
