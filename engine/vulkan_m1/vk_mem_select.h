#ifndef TF_VK_MEM_SELECT_H
#define TF_VK_MEM_SELECT_H

#include <stdint.h>
#include <stddef.h>

/* Matches Vulkan VkMemoryPropertyFlagBits values so this header stays host-testable without vulkan.h. */
#define TF_MEM_DEVICE_LOCAL_BIT      0x00000001u
#define TF_MEM_HOST_VISIBLE_BIT      0x00000002u
#define TF_MEM_HOST_COHERENT_BIT     0x00000004u
#define TF_MEM_HOST_CACHED_BIT       0x00000008u
#define TF_MEM_LAZILY_ALLOCATED_BIT  0x00000010u
#define TF_MEM_PROTECTED_BIT         0x00000020u
#define TF_MEM_DISALLOWED_BITS       (TF_MEM_LAZILY_ALLOCATED_BIT | TF_MEM_PROTECTED_BIT)

/* Allocation class flags for tf_vk_l0_alloc_ex(). */
#ifndef TF_VK_ALLOC_DEFAULT
#define TF_VK_ALLOC_DEFAULT      0u /* HOST_VISIBLE | HOST_COHERENT (write-combining preferred for streaming writes) */
#define TF_VK_ALLOC_HOST_CACHED  1u /* HOST_VISIBLE | HOST_COHERENT | HOST_CACHED (fast coherent CPU readbacks) */
#define TF_VK_ALLOC_DEVICE_ONLY  2u /* Pure DEVICE_LOCAL without HOST_VISIBLE (GPU-only buffers, e.g. KV cache) */
#endif

#define TF_SLAB_DEFAULT_BYTES    (256ull * 1024ull * 1024ull)
#define TF_SLAB_READBACK_BYTES   (4ull * 1024ull * 1024ull)
#define TF_SLAB_DEVICE_KV_BYTES  (32ull * 1024ull * 1024ull)

/* Selects the best Vulkan memory type index for the requested allocation class.
 * Guarantees HOST_COHERENT on all host-mapped classes (never returns non-coherent HOST_CACHED).
 * Returns UINT32_MAX if no suitable memory type exists. */
static inline uint32_t tf_vk_select_mem_type(const uint32_t *type_flags, uint32_t type_count,
                                             uint32_t memory_type_bits, uint32_t alloc_class) {
    if (!type_flags || type_count == 0) return UINT32_MAX;
    if (type_count > 32u) type_count = 32u;

    if (alloc_class == TF_VK_ALLOC_DEVICE_ONLY) {
        /* 1. Pure DEVICE_LOCAL (not HOST_VISIBLE, not LAZY/PROTECTED), e.g. Adreno 840 types 0-2. */
        for (uint32_t i = 0; i < type_count; ++i) {
            if (!(memory_type_bits & (1u << i))) continue;
            uint32_t f = type_flags[i];
            if ((f & TF_MEM_DISALLOWED_BITS) != 0) continue;
            if ((f & TF_MEM_DEVICE_LOCAL_BIT) && !(f & TF_MEM_HOST_VISIBLE_BIT)) return i;
        }
        /* 2. Any non-lazy/non-protected DEVICE_LOCAL fallback. */
        for (uint32_t i = 0; i < type_count; ++i) {
            if (!(memory_type_bits & (1u << i))) continue;
            uint32_t f = type_flags[i];
            if ((f & TF_MEM_DISALLOWED_BITS) != 0) continue;
            if (f & TF_MEM_DEVICE_LOCAL_BIT) return i;
        }
        return UINT32_MAX;
    }

    const uint32_t hc = TF_MEM_HOST_VISIBLE_BIT | TF_MEM_HOST_COHERENT_BIT;
    if (alloc_class == TF_VK_ALLOC_HOST_CACHED) {
        const uint32_t want_dev_cached = TF_MEM_DEVICE_LOCAL_BIT | hc | TF_MEM_HOST_CACHED_BIT;
        const uint32_t want_cached = hc | TF_MEM_HOST_CACHED_BIT;
        /* 1. DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED (Adreno 840 types 6-7). */
        for (uint32_t i = 0; i < type_count; ++i) {
            uint32_t f = type_flags[i];
            if ((memory_type_bits & (1u << i)) && !(f & TF_MEM_DISALLOWED_BITS) && ((f & want_dev_cached) == want_dev_cached)) return i;
        }
        /* 2. HOST_VISIBLE | HOST_COHERENT | HOST_CACHED (non-unified coherent cached). */
        for (uint32_t i = 0; i < type_count; ++i) {
            uint32_t f = type_flags[i];
            if ((memory_type_bits & (1u << i)) && !(f & TF_MEM_DISALLOWED_BITS) && ((f & want_cached) == want_cached)) return i;
        }
        /* 3. Fall back to coherent uncached (NEVER pick non-coherent HOST_CACHED without invalidation). */
    }

    /* Default (and fallback): prefer DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT without HOST_CACHED (WC),
     * then any DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT, then any HOST_VISIBLE | HOST_COHERENT. */
    const uint32_t want_dev = TF_MEM_DEVICE_LOCAL_BIT | hc;
    for (uint32_t i = 0; i < type_count; ++i) {
        uint32_t f = type_flags[i];
        if ((memory_type_bits & (1u << i)) && !(f & TF_MEM_DISALLOWED_BITS) && ((f & want_dev) == want_dev) &&
            !(f & TF_MEM_HOST_CACHED_BIT)) {
            return i;
        }
    }
    for (uint32_t i = 0; i < type_count; ++i) {
        uint32_t f = type_flags[i];
        if ((memory_type_bits & (1u << i)) && !(f & TF_MEM_DISALLOWED_BITS) && ((f & want_dev) == want_dev)) return i;
    }
    for (uint32_t i = 0; i < type_count; ++i) {
        uint32_t f = type_flags[i];
        if ((memory_type_bits & (1u << i)) && !(f & TF_MEM_DISALLOWED_BITS) && ((f & hc) == hc)) return i;
    }
    return UINT32_MAX;
}

/* Returns the slab size for sub-allocations of a given class (prevents a 2 MiB cached readback pool
 * from allocating a 256 MiB slab!). */
static inline uint64_t tf_vk_slab_bytes_for_class(uint32_t alloc_class) {
    if (alloc_class == TF_VK_ALLOC_HOST_CACHED) return TF_SLAB_READBACK_BYTES;
    if (alloc_class == TF_VK_ALLOC_DEVICE_ONLY) return TF_SLAB_DEVICE_KV_BYTES;
    return TF_SLAB_DEFAULT_BYTES;
}

#endif /* TF_VK_MEM_SELECT_H */
