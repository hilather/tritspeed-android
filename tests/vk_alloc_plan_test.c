#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../engine/vulkan_m1/vk_alloc_plan.h"

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

#define MIB (1024ull * 1024ull)

typedef struct {
    uint64_t used[TF_VK_MAX_SLABS];
    uint64_t size[TF_VK_MAX_SLABS];
    uint32_t mtype[TF_VK_MAX_SLABS];
    uint32_t slab_count;
    uint64_t slab_bytes;
    uint64_t dedicated_min;
    uint64_t dedicated_bytes;
    uint32_t dedicated_count;
    TfVkAllocRec recs[4096];
    uint32_t buf_count;
} SimAlloc;

static void sim_init(SimAlloc *s, uint64_t slab_bytes, uint64_t dedicated_min) {
    memset(s, 0, sizeof(*s));
    s->slab_bytes = slab_bytes;
    s->dedicated_min = dedicated_min;
}

static int sim_alloc(SimAlloc *s, uint64_t bytes, uint64_t align, uint32_t mtype) {
    uint64_t mr_size = tf_vk_alloc_align_up(bytes, 256);
    int32_t sidx = -1;
    uint64_t off = 0;
    int r = tf_vk_alloc_route(
        s->used, s->size, s->mtype, s->slab_count, TF_VK_MAX_SLABS,
        s->slab_bytes, s->dedicated_min, mtype, mr_size, align, &sidx, &off);
    if (r == TF_VK_ALLOC_NEW_SLAB) {
        sidx = (int32_t)s->slab_count++;
        s->size[sidx] = s->slab_bytes;
        s->used[sidx] = mr_size;
        s->mtype[sidx] = mtype;
    } else if (r == TF_VK_ALLOC_EXISTING_SLAB) {
        s->used[sidx] = off + mr_size;
    } else {
        sidx = -1;
        s->dedicated_count++;
        s->dedicated_bytes += mr_size;
    }
    uint32_t id = s->buf_count++;
    s->recs[id].buf_id = (int32_t)id;
    s->recs[id].req_bytes = bytes;
    s->recs[id].alloc_bytes = mr_size;
    s->recs[id].slab_idx = sidx;
    return r;
}

static uint64_t sim_slab_slack(const SimAlloc *s) {
    uint64_t slack = 0;
    for (uint32_t i = 0; i < s->slab_count; ++i) {
        slack += s->size[i] - s->used[i];
    }
    return slack;
}

static uint64_t sim_total_alloc(const SimAlloc *s) {
    uint64_t tot = s->dedicated_bytes;
    for (uint32_t i = 0; i < s->slab_count; ++i) tot += s->size[i];
    return tot;
}

static void run_qwen4_workload(SimAlloc *s, int two_bank_gdn) {
    /* Expert cache pools (dedicated) */
    sim_alloc(s, 1800ull * MIB, 256, 0);
    sim_alloc(s, 1800ull * MIB, 256, 0);
    sim_alloc(s, 1200ull * MIB, 256, 0);
    sim_alloc(s, 600ull * MIB, 256, 0);
    /* 30 linear layers (Q4 + single-bank 2 MiB state or old 2-bank 4 MiB state) */
    for (int l = 0; l < 30; ++l) {
        sim_alloc(s, 12648448ull, 256, 0); /* wproj ~12.06 MiB */
        sim_alloc(s, 4194304ull, 256, 0);  /* wout 4 MiB */
        sim_alloc(s, (two_bank_gdn ? 4ull : 2ull) * MIB, 256, 0); /* b_state */
        if (!two_bank_gdn) sim_alloc(s, 3ull * 32ull * 260ull * 4ull, 256, 0); /* b_undo */
        sim_alloc(s, 3670016ull, 256, 0);  /* dense misc ~3.5 MiB */
    }
    /* 10 QSA layers (Q4 + 4 MiB K/V caches at MAX_CTX=4096) */
    for (int l = 0; l < 10; ++l) {
        sim_alloc(s, 9437184ull, 256, 0);  /* wqkv 9 MiB */
        sim_alloc(s, 4194304ull, 256, 0);  /* wo 4 MiB */
        sim_alloc(s, 4ull * MIB, 256, 0);  /* b_kc 4 MiB */
        sim_alloc(s, 4ull * MIB, 256, 0);  /* b_vc 4 MiB */
        sim_alloc(s, 3670016ull, 256, 0);  /* dense misc ~3.5 MiB */
    }
    /* lm_head.w (242.5 MiB), lm_head.s/b (15.16 MiB each) */
    sim_alloc(s, 254279680ull, 256, 0);
    sim_alloc(s, 15892480ull, 256, 0);
    sim_alloc(s, 15892480ull, 256, 0);
    /* MTP layer + K/V caches */
    sim_alloc(s, 4ull * MIB, 256, 0);
    sim_alloc(s, 4ull * MIB, 256, 0);
    sim_alloc(s, 18ull * MIB, 256, 0);
    /* Prefill chunk buffers */
    sim_alloc(s, 16ull * MIB, 256, 0);
    sim_alloc(s, 16ull * MIB, 256, 0);
    sim_alloc(s, 12ull * MIB, 256, 0);
    sim_alloc(s, 10ull * MIB, 256, 0);
    sim_alloc(s, 9ull * MIB, 256, 0);
    sim_alloc(s, 8ull * MIB, 256, 0);
    sim_alloc(s, 8ull * MIB, 256, 0);
    sim_alloc(s, 8ull * MIB, 256, 0);
    sim_alloc(s, 8ull * MIB, 256, 0);
}

int main(void) {
    /* 1. Env parsing + clamping */
    CHECK(tf_vk_alloc_parse_mb(NULL, 32 * MIB, 4, 512) == 32 * MIB, "null uses default");
    CHECK(tf_vk_alloc_parse_mb("", 32 * MIB, 4, 512) == 32 * MIB, "empty uses default");
    CHECK(tf_vk_alloc_parse_mb("abc", 32 * MIB, 4, 512) == 32 * MIB, "invalid uses default");
    CHECK(tf_vk_alloc_parse_mb("64", 32 * MIB, 4, 512) == 64 * MIB, "valid 64 MiB");
    CHECK(tf_vk_alloc_parse_mb("1", 32 * MIB, 4, 512) == 4 * MIB, "clamp low");
    CHECK(tf_vk_alloc_parse_mb("9999", 32 * MIB, 4, 512) == 512 * MIB, "clamp high");

    /* 2. Exact 32 MiB boundary -> dedicated; four 16 MiB pack into one 64 MiB slab with 0 slack */
    SimAlloc s;
    sim_init(&s, TF_VK_DEFAULT_SLAB_BYTES, TF_VK_DEFAULT_DEDICATED_MIN);
    CHECK(sim_alloc(&s, 32 * MIB, 256, 0) == TF_VK_ALLOC_DEDICATED, "32 MiB is dedicated");
    CHECK(sim_alloc(&s, 254279680ull, 256, 0) == TF_VK_ALLOC_DEDICATED, "lm_head 242.5 MiB is dedicated");
    CHECK(s.slab_count == 0 && s.dedicated_count == 2, "0 slabs after dedicated allocs");

    CHECK(sim_alloc(&s, 16 * MIB, 256, 0) == TF_VK_ALLOC_NEW_SLAB, "first 16 MiB opens slab 0");
    CHECK(sim_alloc(&s, 16 * MIB, 256, 0) == TF_VK_ALLOC_EXISTING_SLAB, "second 16 MiB fits slab 0");
    CHECK(sim_alloc(&s, 16 * MIB, 256, 0) == TF_VK_ALLOC_EXISTING_SLAB, "third 16 MiB fits slab 0");
    CHECK(sim_alloc(&s, 16 * MIB, 256, 0) == TF_VK_ALLOC_EXISTING_SLAB, "fourth 16 MiB fills slab 0");
    CHECK(s.slab_count == 1 && sim_slab_slack(&s) == 0, "four 16 MiB pack into 64 MiB with 0 slack");

    /* 3. Different mem_type never shares a slab */
    CHECK(sim_alloc(&s, 4096, 256, 1) == TF_VK_ALLOC_NEW_SLAB, "mtype 1 opens slab 1");
    CHECK(sim_alloc(&s, 4096, 256, 2) == TF_VK_ALLOC_NEW_SLAB, "mtype 2 opens slab 2");
    CHECK(s.slab_count == 3, "distinct mtypes use distinct slabs");

    /* 4. Exhausting TF_VK_MAX_SLABS (256) cleanly falls back to dedicated instead of failing */
    sim_init(&s, 32 * MIB, 32 * MIB);
    for (uint32_t i = 0; i < TF_VK_MAX_SLABS; ++i) {
        CHECK(sim_alloc(&s, 20 * MIB, 256, 0) == TF_VK_ALLOC_NEW_SLAB, "fill all 256 slabs");
    }
    CHECK(s.slab_count == TF_VK_MAX_SLABS, "256 slabs allocated");
    CHECK(sim_alloc(&s, 20 * MIB, 256, 0) == TF_VK_ALLOC_DEDICATED, "257th 20 MiB falls back to dedicated");
    CHECK(sim_alloc(&s, 10 * MIB, 256, 0) == TF_VK_ALLOC_EXISTING_SLAB, "10 MiB still packs into slab 0 slack");

    /* 5. Qwen4 realistic workload: 64 MiB slabs + >=32 MiB dedicated + 1-bank GDN vs Dec 21 256 MiB + 2-bank */
    SimAlloc old_s, new_s;
    sim_init(&old_s, 256 * MIB, 256 * MIB);
    sim_init(&new_s, TF_VK_DEFAULT_SLAB_BYTES, TF_VK_DEFAULT_DEDICATED_MIN);
    run_qwen4_workload(&old_s, 1);
    run_qwen4_workload(&new_s, 0);

    CHECK(new_s.slab_count <= 32, "new 64 MiB policy uses <=32 slabs (plenty of headroom in MAX_SLABS=256)");
    CHECK(new_s.dedicated_count == old_s.dedicated_count + 1, "lm_head moved to dedicated");
    CHECK(sim_slab_slack(&new_s) < sim_slab_slack(&old_s), "new policy strictly reduces slab slack");
    CHECK(sim_slab_slack(&new_s) < 64 * MIB, "new policy keeps total slab slack under 1 slab");
    CHECK(sim_total_alloc(&new_s) < sim_total_alloc(&old_s), "new policy + 1-bank GDN strictly reduces total VRAM");

    /* 6. Top-20 largest buffer ordering */
    TfVkAllocRec top20[20];
    uint32_t nt = tf_vk_alloc_top_k(new_s.recs, new_s.buf_count, top20, 20);
    CHECK(nt == 20, "top20 returns 20 entries");
    CHECK(top20[0].alloc_bytes == 1800ull * MIB && top20[0].buf_id == 0, "largest is buf 0");
    CHECK(top20[1].alloc_bytes == 1800ull * MIB && top20[1].buf_id == 1, "tie-break by buf_id asc");
    CHECK(top20[4].alloc_bytes == tf_vk_alloc_align_up(254279680ull, 256), "5th is lm_head 242.5 MiB");
    CHECK(top20[4].slab_idx == -1, "lm_head marked dedicated");
    for (uint32_t i = 1; i < nt; ++i) {
        CHECK(top20[i - 1].alloc_bytes >= top20[i].alloc_bytes, "top20 strictly non-increasing");
    }

    printf("vk_alloc_plan_test: OK (old_slabs=%u old_slack=%.1fMiB old_tot=%.1fMiB -> new_slabs=%u new_slack=%.1fMiB new_tot=%.1fMiB saved=%.1fMiB)\n",
           old_s.slab_count, (double)sim_slab_slack(&old_s) / (double)MIB, (double)sim_total_alloc(&old_s) / (double)MIB,
           new_s.slab_count, (double)sim_slab_slack(&new_s) / (double)MIB, (double)sim_total_alloc(&new_s) / (double)MIB,
           (double)(sim_total_alloc(&old_s) - sim_total_alloc(&new_s)) / (double)MIB);
    return 0;
}
