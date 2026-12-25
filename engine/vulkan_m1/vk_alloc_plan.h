#pragma once
/* Pure-C slab routing and allocation-audit helpers shared by vk_layer0.c and host unit tests. */
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#define TF_VK_MAX_SLABS 256u
#define TF_VK_DEFAULT_SLAB_BYTES (64ull * 1024ull * 1024ull)
#define TF_VK_DEFAULT_DEDICATED_MIN (32ull * 1024ull * 1024ull)

enum {
    TF_VK_ALLOC_DEDICATED = 0,
    TF_VK_ALLOC_EXISTING_SLAB = 1,
    TF_VK_ALLOC_NEW_SLAB = 2,
};

typedef struct {
    int32_t buf_id;
    uint64_t req_bytes;
    uint64_t alloc_bytes;
    int32_t slab_idx; /* >= 0 slab index, or -1 if dedicated */
} TfVkAllocRec;

static inline uint64_t tf_vk_alloc_parse_mb(const char *s, uint64_t def_bytes, uint64_t min_mb, uint64_t max_mb) {
    if (!s || !*s) return def_bytes;
    char *end = NULL;
    unsigned long long mb = strtoull(s, &end, 10);
    if (end == s || (end && *end != '\0')) return def_bytes;
    if (mb < min_mb) mb = min_mb;
    if (mb > max_mb) mb = max_mb;
    return (uint64_t)mb * 1024ull * 1024ull;
}

static inline uint64_t tf_vk_alloc_align_up(uint64_t v, uint64_t align) {
    if (align < 256ull) align = 256ull;
    return (v + align - 1ull) & ~(align - 1ull);
}

/* Decide whether to place a buffer of `alloc_size` (Vulkan mr.size) into an existing slab,
 * a new slab of `slab_bytes`, or a dedicated VkDeviceMemory allocation.
 * Buffers with `alloc_size >= dedicated_min` or `alloc_size > slab_bytes` always get dedicated memory.
 * If all `max_slabs` slabs are already allocated and none has room, falls back to dedicated memory. */
static inline int tf_vk_alloc_route(
    const uint64_t *slab_used,
    const uint64_t *slab_size,
    const uint32_t *slab_mem_type,
    uint32_t slab_count,
    uint32_t max_slabs,
    uint64_t slab_bytes,
    uint64_t dedicated_min,
    uint32_t mem_type,
    uint64_t alloc_size,
    uint64_t align,
    int32_t *out_slab_idx,
    uint64_t *out_offset
) {
    if (out_slab_idx) *out_slab_idx = -1;
    if (out_offset) *out_offset = 0;
    if (alloc_size >= dedicated_min || alloc_size > slab_bytes) {
        return TF_VK_ALLOC_DEDICATED;
    }
    for (uint32_t s = 0; s < slab_count; ++s) {
        if (slab_mem_type[s] != mem_type) continue;
        uint64_t off = tf_vk_alloc_align_up(slab_used[s], align);
        if (off <= slab_size[s] && alloc_size <= slab_size[s] - off) {
            if (out_slab_idx) *out_slab_idx = (int32_t)s;
            if (out_offset) *out_offset = off;
            return TF_VK_ALLOC_EXISTING_SLAB;
        }
    }
    if (slab_count < max_slabs) {
        if (out_slab_idx) *out_slab_idx = (int32_t)slab_count;
        if (out_offset) *out_offset = 0;
        return TF_VK_ALLOC_NEW_SLAB;
    }
    return TF_VK_ALLOC_DEDICATED;
}

static inline int tf_vk_alloc_rec_better(const TfVkAllocRec *a, const TfVkAllocRec *b) {
    if (a->alloc_bytes != b->alloc_bytes) return a->alloc_bytes > b->alloc_bytes;
    if (a->req_bytes != b->req_bytes) return a->req_bytes > b->req_bytes;
    return a->buf_id < b->buf_id;
}

/* Insert one record into a sorted descending top-k buffer `out_top[0..*io_n-1]`. */
static inline void tf_vk_alloc_top_k_push(
    const TfVkAllocRec *r,
    TfVkAllocRec *out_top,
    uint32_t *io_n,
    uint32_t k
) {
    if (!r || !out_top || !io_n || k == 0) return;
    uint32_t n = *io_n;
    uint32_t pos = n;
    if (n < k) {
        n++;
        *io_n = n;
    } else if (!tf_vk_alloc_rec_better(r, &out_top[k - 1])) {
        return;
    } else {
        pos = k - 1;
    }
    while (pos > 0 && tf_vk_alloc_rec_better(r, &out_top[pos - 1])) {
        out_top[pos] = out_top[pos - 1];
        pos--;
    }
    out_top[pos] = *r;
}

/* Fill `out_top[0..return_val-1]` with up to `k` largest allocations in descending order. */
static inline uint32_t tf_vk_alloc_top_k(
    const TfVkAllocRec *recs,
    uint32_t count,
    TfVkAllocRec *out_top,
    uint32_t k
) {
    uint32_t n = 0;
    if (!recs || !out_top || k == 0) return 0;
    for (uint32_t i = 0; i < count; ++i) {
        tf_vk_alloc_top_k_push(&recs[i], out_top, &n, k);
    }
    return n;
}
