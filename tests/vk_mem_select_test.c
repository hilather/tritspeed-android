#include <stdio.h>
#include "../engine/vulkan_m1/vk_mem_select.h"

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

int main(void) {
    /* Exact Adreno 840 (Galaxy S26) memory type table from S26-CAPABILITY-PROBE-2026-12-20.md:
     * 0..2: DEVICE_LOCAL
     * 3:    DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED (non-coherent!)
     * 4..5: DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT (uncached WC)
     * 6..7: DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED (hardware coherent + cached!)
     * 8:    DEVICE_LOCAL | PROTECTED (0x21)
     */
    const uint32_t s26_types[9] = {
        TF_MEM_DEVICE_LOCAL_BIT,
        TF_MEM_DEVICE_LOCAL_BIT,
        TF_MEM_DEVICE_LOCAL_BIT,
        TF_MEM_DEVICE_LOCAL_BIT | TF_MEM_HOST_VISIBLE_BIT | TF_MEM_HOST_CACHED_BIT,
        TF_MEM_DEVICE_LOCAL_BIT | TF_MEM_HOST_VISIBLE_BIT | TF_MEM_HOST_COHERENT_BIT,
        TF_MEM_DEVICE_LOCAL_BIT | TF_MEM_HOST_VISIBLE_BIT | TF_MEM_HOST_COHERENT_BIT,
        TF_MEM_DEVICE_LOCAL_BIT | TF_MEM_HOST_VISIBLE_BIT | TF_MEM_HOST_COHERENT_BIT | TF_MEM_HOST_CACHED_BIT,
        TF_MEM_DEVICE_LOCAL_BIT | TF_MEM_HOST_VISIBLE_BIT | TF_MEM_HOST_COHERENT_BIT | TF_MEM_HOST_CACHED_BIT,
        TF_MEM_DEVICE_LOCAL_BIT | 0x20u,
    };

    /* 1. DEFAULT prefers uncached WC type 4 for streaming writes */
    CHECK(tf_vk_select_mem_type(s26_types, 9, 0x1FFu, TF_VK_ALLOC_DEFAULT) == 4u, "S26 default -> type 4 (WC)");

    /* 2. HOST_CACHED prefers hardware-coherent cached type 6 (never non-coherent type 3!) */
    CHECK(tf_vk_select_mem_type(s26_types, 9, 0x1FFu, TF_VK_ALLOC_HOST_CACHED) == 6u, "S26 cached readback -> type 6");

    /* 3. DEVICE_ONLY prefers pure DEVICE_LOCAL type 0 */
    CHECK(tf_vk_select_mem_type(s26_types, 9, 0x1FFu, TF_VK_ALLOC_DEVICE_ONLY) == 0u, "S26 device-only -> type 0");

    /* 4. GPU with ONLY non-coherent HOST_CACHED must fall back to coherent uncached (never non-coherent!) */
    const uint32_t noncoh_types[3] = {
        TF_MEM_DEVICE_LOCAL_BIT,
        TF_MEM_DEVICE_LOCAL_BIT | TF_MEM_HOST_VISIBLE_BIT | TF_MEM_HOST_CACHED_BIT,
        TF_MEM_HOST_VISIBLE_BIT | TF_MEM_HOST_COHERENT_BIT,
    };
    CHECK(tf_vk_select_mem_type(noncoh_types, 3, 0x7u, TF_VK_ALLOC_HOST_CACHED) == 2u,
          "non-coherent cached must fall back to coherent uncached");

    /* 5. Discrete GPU: non-DEVICE_LOCAL coherent cached still selected for HOST_CACHED */
    const uint32_t dgpu_types[3] = {
        TF_MEM_DEVICE_LOCAL_BIT,
        TF_MEM_HOST_VISIBLE_BIT | TF_MEM_HOST_COHERENT_BIT,
        TF_MEM_HOST_VISIBLE_BIT | TF_MEM_HOST_COHERENT_BIT | TF_MEM_HOST_CACHED_BIT,
    };
    CHECK(tf_vk_select_mem_type(dgpu_types, 3, 0x7u, TF_VK_ALLOC_HOST_CACHED) == 2u,
          "discrete GPU cached readback -> coherent cached");
    CHECK(tf_vk_select_mem_type(dgpu_types, 3, 0x7u, TF_VK_ALLOC_DEFAULT) == 1u,
          "discrete GPU default -> coherent uncached");

    /* 6. Slab sizes: readback uses small 4 MiB slab, device KV uses 32 MiB slab, default uses 256 MiB */
    CHECK(tf_vk_slab_bytes_for_class(TF_VK_ALLOC_HOST_CACHED) == 4ull * 1024ull * 1024ull, "readback slab = 4 MiB");
    CHECK(tf_vk_slab_bytes_for_class(TF_VK_ALLOC_DEVICE_ONLY) == 32ull * 1024ull * 1024ull, "device KV slab = 32 MiB");
    CHECK(tf_vk_slab_bytes_for_class(TF_VK_ALLOC_DEFAULT) == 256ull * 1024ull * 1024ull, "default slab = 256 MiB");

    /* 7. PROTECTED and LAZILY_ALLOCATED memory types are never selected */
    const uint32_t prot_first[3] = {
        TF_MEM_DEVICE_LOCAL_BIT | TF_MEM_PROTECTED_BIT,
        TF_MEM_DEVICE_LOCAL_BIT | TF_MEM_LAZILY_ALLOCATED_BIT,
        TF_MEM_DEVICE_LOCAL_BIT,
    };
    CHECK(tf_vk_select_mem_type(prot_first, 3, 0x7u, TF_VK_ALLOC_DEVICE_ONLY) == 2u,
          "device-only skips PROTECTED and LAZY types");

    /* 8. Empty mask returns UINT32_MAX */
    CHECK(tf_vk_select_mem_type(s26_types, 9, 0u, TF_VK_ALLOC_HOST_CACHED) == UINT32_MAX, "zero mask -> UINT32_MAX");

    printf("vk_mem_select_test: OK\n");
    return 0;
}
