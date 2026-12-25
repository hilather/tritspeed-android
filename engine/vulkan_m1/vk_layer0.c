#include "vk_layer0.h"
#include "vk_alloc_plan.h"
#include "vk_pipe_cache.h"
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <signal.h>
#include <time.h>
#include <sched.h>
#include <pthread.h>
#include <unistd.h>

static uint64_t l0_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int l0_profile_enabled(void) {
    const char *e = getenv("TF_VK_PROFILE");
    return (e && e[0] != '\0' && e[0] != '0') ? 1 : 0;
}

static uint64_t l0_hash_spv_pipes(const TfVkSpv *pipes, uint32_t pipe_count) {
    uint64_t h = tf_fnv1a64_u32(tf_fnv1a64_init(), pipe_count);
    for (uint32_t i = 0; i < pipe_count; ++i) {
        h = tf_fnv1a64_u32(h, i);
        h = tf_fnv1a64_u32(h, pipes[i].binding_count);
        h = tf_fnv1a64_u32(h, pipes[i].pc_bytes);
        h = tf_fnv1a64_u32(h, (uint32_t)pipes[i].byte_len);
        if (pipes[i].words && pipes[i].byte_len > 0) {
            h = tf_fnv1a64_update(h, pipes[i].words, pipes[i].byte_len);
        }
    }
    return h;
}

static int l0_has_device_ext(VkPhysicalDevice phys, const char *want_name) {
    uint32_t n = 0;
    if (vkEnumerateDeviceExtensionProperties(phys, NULL, &n, NULL) != VK_SUCCESS || n == 0) return 0;
    VkExtensionProperties *exts = (VkExtensionProperties *)malloc(n * sizeof(VkExtensionProperties));
    if (!exts) return 0;
    int found = 0;
    if (vkEnumerateDeviceExtensionProperties(phys, NULL, &n, exts) == VK_SUCCESS) {
        for (uint32_t i = 0; i < n; ++i) {
            if (strcmp(exts[i].extensionName, want_name) == 0) { found = 1; break; }
        }
    }
    free(exts);
    return found;
}

typedef struct {
    VkDevice device;
    VkPipelineCache cache;
    const VkComputePipelineCreateInfo *cpcis;
    VkPipeline *out_pipes;
    uint32_t pipe_count;
    volatile uint32_t *next_idx;
    VkResult fail_res;
} PipeCompileWorker;

static int l0_pipe_requires_idot4x8(uint32_t pipe_id) {
    return pipe_id == VK_PIPE_TS_GATE_UP_IDOT_V2_MB ||
           pipe_id == VK_PIPE_TS_DOWN_IDOT_V2_MB ||
           pipe_id == VK_PIPE_TS_GATE_UP_IDOT_V2_MB_SC ||
           pipe_id == VK_PIPE_TS_DOWN_IDOT_V2_MB_SC;
}

static int l0_pipe_requires_coop_s8(uint32_t pipe_id) {
    return pipe_id == VK_PIPE_Q4_COOP_S8_GEMM;
}

static int l0_pipe_requires_coop_f16(uint32_t pipe_id) {
    return pipe_id == VK_PIPE_QSA_ATTN_COOP_F16;
}

static uint32_t l0_pipe_dyn_mask(uint32_t pipe_id) {
    if (pipe_id == VK_PIPE_GDN_RECUR_M2_DYN) {
        /* Dynamic offsets on X (binding 0), FRONT (binding 1), OUT (binding 6). */
        return (1u << 0) | (1u << 1) | (1u << 6);
    }
    return 0u;
}

static int l0_pipe_is_lazy(uint32_t pipe_id) {
    return (pipe_id >= VK_PIPE_TS_QUANT_I8 && pipe_id <= VK_PIPE_TS_DOWN_IDOT_V2_MB_SC) ||
           (pipe_id >= VK_PIPE_Q4_QUANT_BF16_I8 && pipe_id <= VK_PIPE_Q4_COOP_S8_GEMM) ||
           pipe_id == VK_PIPE_TS_ROT_F32_PAIRS_F32_Q8 ||
           pipe_id == VK_PIPE_TS_QUANT_I8_PAIRS ||
           pipe_id == VK_PIPE_QSA_ATTN_CHUNK_MB ||
           pipe_id == VK_PIPE_QSA_ATTN_CHUNK_MB_SG64 ||
           (pipe_id >= VK_PIPE_QSA_PACK_Q_F16 && pipe_id <= VK_PIPE_QSA_ATTN_COOP_F16) ||
           (pipe_id >= VK_PIPE_LORA_A && pipe_id <= VK_PIPE_SHARED_GUA_LORA) ||
           pipe_id == VK_PIPE_GDN_RECUR_M2_DYN ||
           (pipe_id >= VK_PIPE_LORA_A_PAIR && pipe_id <= VK_PIPE_GDN_RECUR_M2_LORA) ||
           (pipe_id >= VK_PIPE_P953_GEMV && pipe_id <= VK_PIPE_SHARED_GUA_P953_LORA) ||
           (pipe_id >= VK_PIPE_TS_GATE_UP_M2_BC && pipe_id <= VK_PIPE_TS_DOWN_MB_SC_BC) ||
           (pipe_id >= VK_PIPE_HC_WB_NORM_ROT_LORA && pipe_id <= VK_PIPE_SHARED_GUA_P953_M2_LORA);
}

static void *l0_pipe_worker(void *arg) {
    PipeCompileWorker *w = (PipeCompileWorker *)arg;
    for (;;) {
        uint32_t idx = __sync_fetch_and_add(w->next_idx, 1u);
        if (idx >= w->pipe_count) break;
        if (w->cpcis[idx].stage.module == VK_NULL_HANDLE) continue;
        VkResult r = vkCreateComputePipelines(w->device, w->cache, 1, &w->cpcis[idx], NULL, &w->out_pipes[idx]);
        if (r != VK_SUCCESS && w->fail_res == VK_SUCCESS) {
            w->fail_res = r;
        }
    }
    return NULL;
}

#define MAX_BUFS 4096
#define MAX_SETS 8192
#define MAX_PIPES 160
#define MAX_SLABS TF_VK_MAX_SLABS
#ifndef SLAB_BYTES
#define SLAB_BYTES TF_VK_DEFAULT_SLAB_BYTES
#endif

typedef struct {
    VkDeviceMemory memory;
    uint8_t *mapped;
    VkDeviceSize size;
    VkDeviceSize used;
    uint32_t mem_type;
} VkSlab;

typedef struct {
    VkBuffer buffer;
    VkDeviceMemory memory; // non-null only for dedicated or imported allocations
    void *mapped;
    VkDeviceSize size;
    VkDeviceSize alloc_size;
    int32_t slab_idx;      // >= 0 if sub-allocated from slabs[slab_idx], -1 if dedicated/imported
    uint8_t external_mapped; // 1 if `mapped` is owned externally (DMA-BUF import); skip vkUnmapMemory
} VkBuf;

typedef struct {
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkPipeline pipe;
    const uint32_t *spv_words;
    size_t spv_bytes;
    uint32_t bindings;
    uint32_t pc_bytes;
    uint32_t spec_u32;
    uint8_t has_spec_u32;
} VkPipe;

typedef struct {
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice device;
    VkQueue queue;
    uint32_t family;
    VkPhysicalDeviceMemoryProperties mem_props;
    VkCommandPool cmd_pool;
    VkCommandBuffer cmd;
    VkCommandBuffer cmd_aux;
    VkCommandBuffer cur_cmd;
    VkCommandBuffer static_cmds[42];
    VkFence fence;
    VkQueryPool qpool;
    float ts_period;
    VkPipelineCache pipe_cache;
    VkDescriptorPool desc_pool;
    VkPipe pipes[MAX_PIPES];
    uint32_t pipe_count;
    VkSlab slabs[MAX_SLABS];
    uint32_t slab_count;
    VkBuf bufs[MAX_BUFS];
    uint32_t buf_count;
    VkDescriptorSet sets[MAX_SETS];
    uint32_t set_count;
    uint32_t n_disp;        /* dispatches recorded into cmd since the last begin */
    uint32_t last_pipe;     /* cached bound compute pipeline id (UINT32_MAX = none) */
    int auto_flush_failed;  /* an automatic mid-buffer flush failed: the next submit reports it */
    int has_idot4x8;        /* VK_KHR_shader_integer_dot_product + 4x8-bit packed signed HW accel */
    int has_coop_s8_body;   /* VK_KHR_cooperative_matrix s8x8->s32 (64x16x32 & 64x32x32) + subgroup 64 */
    uint32_t sg_size;
    int has_coop_f16_attn;  /* VK_KHR_cooperative_matrix f16x16->f16 (64x32x16) + subgroup 64 */
    uint32_t sg_min;
    uint32_t sg_max;
    uint32_t sg_stages;
    uint32_t sg_ctrl_enabled;
    uint32_t sg_full_enabled;
    int has_dyn_ssbo;
    int has_dmabuf_import;
    PFN_vkGetMemoryFdPropertiesKHR fn_get_mem_fd_props;
    uint64_t min_ssbo_align;
    VkDeviceSize slab_bytes;
    VkDeviceSize dedicated_min;
    int ephemeral;
    /* Persistent pipeline cache metadata (shared by eager and lazy pipeline compiles). */
    char pipe_cache_dir[1024];
    char pipe_cache_path[1024];
    TfPipeCacheKey pipe_cache_key;
    int has_fb_ext;
    int pipe_cache_loaded;
    int pipe_cache_dirty;
    size_t pipe_cache_saved_size;
    uint64_t pipe_cache_saved_hash;
    /* Lazy pipeline compilation telemetry (reset on each flush). */
    uint32_t lazy_pipe_count;
    uint32_t lazy_fb_valid;
    uint32_t lazy_fb_hits;
    uint64_t lazy_wall_ns;
    uint64_t lazy_drv_ns;
} VkCtx;

int tf_vk_l0_has_idot4x8(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    return c ? c->has_idot4x8 : 0;
}

int tf_vk_l0_has_coop_s8_body(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    return c ? c->has_coop_s8_body : 0;
}

int tf_vk_l0_has_sg64(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return 0;
    if (c->sg_ctrl_enabled && ((c->sg_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0) &&
        c->sg_min <= 64u && c->sg_max >= 64u) {
        return 1;
    }
    return c->sg_size >= 64u ? 1 : 0;
}

int tf_vk_l0_has_coop_f16_attn(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    return c ? c->has_coop_f16_attn : 0;
}

int tf_vk_l0_has_dyn_ssbo(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    return c ? c->has_dyn_ssbo : 0;
}

int tf_vk_l0_has_dmabuf_import(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    return c ? c->has_dmabuf_import : 0;
}

uint64_t tf_vk_l0_min_ssbo_align(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    return c ? c->min_ssbo_align : 256ull;
}

static int l0_save_pipe_cache(VkCtx *c, size_t *out_saved_size) {
    if (out_saved_size) *out_saved_size = 0;
    if (!c) return 0;
    if (c->pipe_cache == VK_NULL_HANDLE || c->pipe_cache_path[0] == '\0' || c->pipe_cache_dir[0] == '\0') {
        c->pipe_cache_dirty = 0;
        return 0;
    }
    if (!c->pipe_cache_dirty) return 0;

    size_t blob_sz = 0;
    if (vkGetPipelineCacheData(c->device, c->pipe_cache, &blob_sz, NULL) != VK_SUCCESS ||
        blob_sz == 0 || blob_sz > TF_PIPE_CACHE_MAX_BYTES) {
        c->pipe_cache_dirty = 0;
        return 0;
    }
    uint8_t *blob = (uint8_t *)malloc(blob_sz);
    if (!blob) return 0;
    size_t got_sz = blob_sz;
    VkResult gr = vkGetPipelineCacheData(c->device, c->pipe_cache, &got_sz, blob);
    int saved = 0;
    if ((gr == VK_SUCCESS || gr == VK_INCOMPLETE) && got_sz > 0 && got_sz <= TF_PIPE_CACHE_MAX_BYTES) {
        const uint64_t got_hash = tf_fnv1a64_update(tf_fnv1a64_init(), blob, got_sz);
        const int changed = !c->pipe_cache_loaded ||
                            got_sz != c->pipe_cache_saved_size ||
                            got_hash != c->pipe_cache_saved_hash;
        if (changed) {
            if (tf_pipe_cache_save(c->pipe_cache_dir, c->pipe_cache_path, &c->pipe_cache_key, blob, got_sz)) {
                c->pipe_cache_loaded = 1;
                c->pipe_cache_saved_size = got_sz;
                c->pipe_cache_saved_hash = got_hash;
                c->pipe_cache_dirty = 0;
                if (out_saved_size) *out_saved_size = got_sz;
                saved = 1;
            }
        } else {
            c->pipe_cache_dirty = 0;
        }
    }
    free(blob);
    return saved;
}

/* TF_VK_SLAB_AUDIT=1: print slab and dedicated allocation use (slab count, used and unused tail
 * per slab, dedicated bytes, largest buffers). Read-only; changes nothing. */
static void l0_slab_report(const VkCtx *c, const char *tag) {
    const char *e = getenv("TF_VK_SLAB_AUDIT");
    if (!c || c->ephemeral || !e || e[0] == '\0' || e[0] == '0') return;
    const double mib = 1048576.0;
    unsigned long long s_total = 0, s_used = 0, d_total = 0;
    for (uint32_t s = 0; s < c->slab_count; ++s) { s_total += c->slabs[s].size; s_used += c->slabs[s].used; }
    uint32_t d_count = 0, live_bufs = 0;
    TfVkAllocRec top20[20];
    uint32_t n_top = 0;
    for (uint32_t i = 0; i < c->buf_count; ++i) {
        if (c->bufs[i].buffer == VK_NULL_HANDLE) continue;
        live_bufs++;
        TfVkAllocRec rec = {
            .buf_id = (int32_t)i,
            .req_bytes = c->bufs[i].size,
            .alloc_bytes = c->bufs[i].alloc_size ? c->bufs[i].alloc_size : c->bufs[i].size,
            .slab_idx = c->bufs[i].slab_idx,
        };
        tf_vk_alloc_top_k_push(&rec, top20, &n_top, 20);
        if (c->bufs[i].memory) { d_total += rec.alloc_bytes; d_count++; }
    }
    fprintf(stderr, "VK_SLAB_AUDIT %s slab_mb=%.1f ded_min_mb=%.1f slabs=%u slab_total_mib=%.2f slab_used_mib=%.2f slab_tail_mib=%.2f dedicated=%u dedicated_mib=%.2f total_mib=%.2f bufs=%u\n",
            tag, (double)c->slab_bytes / mib, (double)c->dedicated_min / mib, c->slab_count,
            s_total / mib, s_used / mib, (s_total - s_used) / mib,
            d_count, d_total / mib, (s_total + d_total) / mib, live_bufs);
    for (uint32_t s = 0; s < c->slab_count; ++s) {
        fprintf(stderr, "VK_SLAB_AUDIT %s slab=%u type=%u used_mib=%.2f tail_mib=%.2f\n", tag, s, c->slabs[s].mem_type,
                c->slabs[s].used / mib, (c->slabs[s].size - c->slabs[s].used) / mib);
    }
    for (uint32_t k = 0; k < n_top; ++k) {
        fprintf(stderr, "VK_SLAB_AUDIT %s big%u buf=%d mib=%.2f %s\n", tag, k, top20[k].buf_id,
                (double)top20[k].alloc_bytes / mib, top20[k].slab_idx < 0 ? "dedicated" : "slab");
    }
}

void tf_vk_l0_audit_allocs(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return;
    const double mib = 1048576.0;
    uint64_t slab_alloc_total = 0, slab_used_total = 0;
    for (uint32_t s = 0; s < c->slab_count; ++s) {
        slab_alloc_total += c->slabs[s].size;
        slab_used_total += c->slabs[s].used;
    }
    uint64_t slab_slack_total = slab_alloc_total - slab_used_total;
    uint32_t ded_count = 0, live_bufs = 0;
    uint64_t ded_bytes = 0;
    TfVkAllocRec top20[20];
    uint32_t n_top = 0;
    for (uint32_t i = 0; i < c->buf_count; ++i) {
        if (c->bufs[i].buffer == VK_NULL_HANDLE) continue;
        live_bufs++;
        TfVkAllocRec rec = {
            .buf_id = (int32_t)i,
            .req_bytes = c->bufs[i].size,
            .alloc_bytes = c->bufs[i].alloc_size ? c->bufs[i].alloc_size : c->bufs[i].size,
            .slab_idx = c->bufs[i].slab_idx,
        };
        tf_vk_alloc_top_k_push(&rec, top20, &n_top, 20);
        if (c->bufs[i].slab_idx < 0) {
            ded_count++;
            ded_bytes += rec.alloc_bytes;
        }
    }
    uint64_t total_alloc = slab_alloc_total + ded_bytes;
    fprintf(stderr,
            "VK_ALLOC_AUDIT slabs=%u slab_mb=%.1f dedicated_min_mb=%.1f "
            "slab_alloc=%llu (%.2f MiB) slab_used=%llu (%.2f MiB) slab_slack=%llu (%.2f MiB) "
            "dedicated_count=%u dedicated_bytes=%llu (%.2f MiB) "
            "total_alloc=%llu (%.2f MiB) bufs=%u\n",
            c->slab_count, (double)c->slab_bytes / mib, (double)c->dedicated_min / mib,
            (unsigned long long)slab_alloc_total, (double)slab_alloc_total / mib,
            (unsigned long long)slab_used_total, (double)slab_used_total / mib,
            (unsigned long long)slab_slack_total, (double)slab_slack_total / mib,
            ded_count, (unsigned long long)ded_bytes, (double)ded_bytes / mib,
            (unsigned long long)total_alloc, (double)total_alloc / mib,
            live_bufs);
    for (uint32_t i = 0; i < n_top; ++i) {
        fprintf(stderr,
                "VK_ALLOC_AUDIT top20[%u] buf_id=%d req=%.2f MiB alloc=%.2f MiB where=%s%d\n",
                i, top20[i].buf_id, (double)top20[i].req_bytes / mib, (double)top20[i].alloc_bytes / mib,
                top20[i].slab_idx < 0 ? "dedicated" : "slab",
                top20[i].slab_idx < 0 ? 0 : top20[i].slab_idx);
    }
}

int tf_vk_l0_flush_pipe_cache(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return 0;
    l0_slab_report(c, "open");
    const int had_lazy = (c->lazy_pipe_count > 0);
    const int was_dirty = c->pipe_cache_dirty;
    const uint64_t t0 = l0_now_ns();
    size_t saved_size = 0;
    int saved = 0;
    if (was_dirty) {
        saved = l0_save_pipe_cache(c, &saved_size);
    }
    const uint64_t t1 = l0_now_ns();
    if (had_lazy || saved) {
        fprintf(stderr, "VK_PIPE_LAZY_TIMING pipes=%u wall_ms=%.1f drv_ms=%.1f save_ms=%.1f save_kb=%.1f fb_valid=%u fb_hits=%u\n",
                c->lazy_pipe_count,
                (double)c->lazy_wall_ns / 1e6,
                (double)c->lazy_drv_ns / 1e6,
                (double)(t1 - t0) / 1e6,
                (double)saved_size / 1024.0,
                c->lazy_fb_valid,
                c->lazy_fb_hits);
        c->lazy_pipe_count = 0;
        c->lazy_fb_valid = 0;
        c->lazy_fb_hits = 0;
        c->lazy_wall_ns = 0;
        c->lazy_drv_ns = 0;
    }
    return saved;
}

static int l0_ensure_pipe(VkCtx *c, uint32_t pipe_id) {
    if (!c || pipe_id >= c->pipe_count) return -1;
    VkPipe *p = &c->pipes[pipe_id];
    if (p->pipe != VK_NULL_HANDLE) return 0;
    if (!p->spv_words || p->spv_bytes == 0) return -1;
    if (!c->has_idot4x8 && l0_pipe_requires_idot4x8(pipe_id)) return -1;
    if (!c->has_coop_s8_body && l0_pipe_requires_coop_s8(pipe_id)) return -1;
    if (!c->has_coop_f16_attn && l0_pipe_requires_coop_f16(pipe_id)) return -1;

    const uint64_t t0 = l0_now_ns();
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = p->spv_bytes,
        .pCode = p->spv_words,
    };
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(c->device, &smci, NULL, &mod) != VK_SUCCESS) return -1;
    VkSpecializationMapEntry map_entry = {
        .constantID = 0,
        .offset = 0,
        .size = sizeof(uint32_t),
    };
    uint32_t spec_val = p->spec_u32;
    VkSpecializationInfo spec_info = {
        .mapEntryCount = 1,
        .pMapEntries = &map_entry,
        .dataSize = sizeof(uint32_t),
        .pData = &spec_val,
    };
    const int want_sg64 = l0_pipe_requires_coop_s8(pipe_id) ||
                          l0_pipe_requires_coop_f16(pipe_id) ||
                          pipe_id == VK_PIPE_QSA_ATTN_CHUNK_MB ||
                          pipe_id == VK_PIPE_QSA_ATTN_CHUNK_MB_SG64;
    const int need_sg64 = want_sg64 &&
                          c->sg_ctrl_enabled &&
                          ((c->sg_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0) &&
                          c->sg_min <= 64u && c->sg_max >= 64u;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_req = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = 64u,
    };
    VkPipelineShaderStageCreateFlags stage_flags = 0;
    if (need_sg64 && c->sg_full_enabled) {
        stage_flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
    VkPipelineCreationFeedbackEXT fb = {0};
    VkPipelineCreationFeedbackEXT stage_fb = {0};
    VkPipelineCreationFeedbackCreateInfoEXT fb_ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO_EXT,
        .pPipelineCreationFeedback = &fb,
        .pipelineStageCreationFeedbackCount = 1,
        .pPipelineStageCreationFeedbacks = &stage_fb,
    };
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .pNext = c->has_fb_ext ? (const void *)&fb_ci : NULL,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = need_sg64 ? (const void *)&sg_req : NULL,
            .flags = stage_flags,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = mod,
            .pName = "main",
            .pSpecializationInfo = p->has_spec_u32 ? &spec_info : NULL,
        },
        .layout = p->pl,
    };
    VkResult r = vkCreateComputePipelines(c->device, c->pipe_cache, 1, &cpci, NULL, &p->pipe);
    vkDestroyShaderModule(c->device, mod, NULL);
    if (r != VK_SUCCESS) return -1;

    const uint64_t t1 = l0_now_ns();
    c->lazy_pipe_count++;
    c->lazy_wall_ns += (t1 - t0);
    int fb_hit = -1;
    uint64_t pipe_drv_ns = 0;
    if (c->has_fb_ext && (fb.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT_EXT)) {
        c->lazy_fb_valid++;
        pipe_drv_ns = fb.duration;
        c->lazy_drv_ns += fb.duration;
        if (fb.flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT_EXT) {
            c->lazy_fb_hits++;
            fb_hit = 1;
        } else {
            fb_hit = 0;
            c->pipe_cache_dirty = 1;
        }
    } else {
        c->pipe_cache_dirty = 1;
    }
    if (l0_profile_enabled()) {
        fprintf(stderr, "VK_PIPE_LAZY id=%u wall_ms=%.2f drv_ms=%.2f hit=%d spec=%u:%u\n",
                pipe_id,
                (double)(t1 - t0) / 1e6,
                (double)pipe_drv_ns / 1e6,
                fb_hit,
                (unsigned)p->has_spec_u32,
                p->spec_u32);
    }
    return 0;
}

int tf_vk_l0_compile_pipe(void *opaque, uint32_t pipe_id) {
    return l0_ensure_pipe((VkCtx *)opaque, pipe_id);
}

int tf_vk_l0_compile_pipe_spec_u32(void *opaque, uint32_t pipe_id, uint32_t spec_u32) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || pipe_id >= c->pipe_count) return -1;
    VkPipe *p = &c->pipes[pipe_id];
    if (p->pipe != VK_NULL_HANDLE) {
        if (p->has_spec_u32 && p->spec_u32 == spec_u32) return 0;
        vkDeviceWaitIdle(c->device);
        vkDestroyPipeline(c->device, p->pipe, NULL);
        p->pipe = VK_NULL_HANDLE;
        if (c->last_pipe == pipe_id) c->last_pipe = UINT32_MAX;
    }
    p->spec_u32 = spec_u32;
    p->has_spec_u32 = 1;
    return l0_ensure_pipe(c, pipe_id);
}

/* Very long command buffers lose the device on Adreno (VK_ERROR_DEVICE_LOST). When one buffer reaches
 * TF_VK_AUTO_FLUSH dispatches (default 1024, 0 = off), it is submitted and waited for and recording goes on
 * in a fresh buffer behind a full compute barrier: same commands, same order, so results are unchanged. */
static uint32_t auto_flush_limit(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("TF_VK_AUTO_FLUSH");
        v = e ? atoi(e) : 1024;
        if (v < 0) v = 0;
    }
    return (uint32_t) v;
}
int tf_vk_l0_begin(void *opaque);
int tf_vk_l0_submit_wait(void *opaque);

static void drop_buf(VkCtx *c, VkBuf *b) {
    if (b->memory && b->mapped && !b->external_mapped) vkUnmapMemory(c->device, b->memory);
    if (b->buffer) vkDestroyBuffer(c->device, b->buffer, NULL);
    if (b->memory) vkFreeMemory(c->device, b->memory, NULL);
    memset(b, 0, sizeof(*b));
}

void tf_vk_l0_close(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return;
    l0_slab_report(c, "close");
    if (c->device) {
        vkDeviceWaitIdle(c->device);
        if (!c->ephemeral && (c->pipe_cache_dirty || c->lazy_pipe_count > 0)) {
            tf_vk_l0_flush_pipe_cache(c);
        }
        for (uint32_t i = 0; i < c->buf_count; ++i) drop_buf(c, &c->bufs[i]);
        for (uint32_t i = 0; i < c->slab_count; ++i) {
            if (c->slabs[i].mapped) vkUnmapMemory(c->device, c->slabs[i].memory);
            if (c->slabs[i].memory) vkFreeMemory(c->device, c->slabs[i].memory, NULL);
        }
        if (c->qpool) vkDestroyQueryPool(c->device, c->qpool, NULL);
    if (c->fence) vkDestroyFence(c->device, c->fence, NULL);
        if (c->cmd_pool) vkDestroyCommandPool(c->device, c->cmd_pool, NULL);
        if (c->desc_pool) vkDestroyDescriptorPool(c->device, c->desc_pool, NULL);
        if (c->pipe_cache) vkDestroyPipelineCache(c->device, c->pipe_cache, NULL);
        for (uint32_t i = 0; i < c->pipe_count; ++i) {
            if (c->pipes[i].pipe) vkDestroyPipeline(c->device, c->pipes[i].pipe, NULL);
            if (c->pipes[i].pl) vkDestroyPipelineLayout(c->device, c->pipes[i].pl, NULL);
            if (c->pipes[i].dsl) vkDestroyDescriptorSetLayout(c->device, c->pipes[i].dsl, NULL);
        }
        vkDestroyDevice(c->device, NULL);
    }
    if (c->instance) vkDestroyInstance(c->instance, NULL);
    free(c);
}

#define CHECK(expr) do { VkResult _r = (expr); if (_r != VK_SUCCESS) { \
    fprintf(stderr, "VK_L0_ERR line=%d res=%d\n", __LINE__, (int)_r); goto fail; } } while (0)

static void *l0_open_internal(const TfVkSpv *pipes, uint32_t pipe_count, int ephemeral) {
    if (!pipes || pipe_count == 0 || pipe_count > MAX_PIPES) return NULL;
    VkCtx *c = (VkCtx *)calloc(1, sizeof(VkCtx));
    if (!c) return NULL;
    c->ephemeral = ephemeral;
    c->slab_bytes = ephemeral ? (16ull * 1024ull * 1024ull) : (VkDeviceSize)SLAB_BYTES;
    c->dedicated_min = ephemeral ? (16ull * 1024ull * 1024ull) : (VkDeviceSize)TF_VK_DEFAULT_DEDICATED_MIN;
    if (!ephemeral) {
        c->slab_bytes = (VkDeviceSize)tf_vk_alloc_parse_mb(getenv("TF_VK_SLAB_MB"), (uint64_t)SLAB_BYTES, 8ull, 1024ull);
        c->dedicated_min = (VkDeviceSize)tf_vk_alloc_parse_mb(getenv("TF_VK_DEDICATED_MIN_MB"), (uint64_t)TF_VK_DEFAULT_DEDICATED_MIN, 4ull, 1024ull);
        if (c->dedicated_min > c->slab_bytes) c->dedicated_min = c->slab_bytes;
    }

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "TensorFold Fold8 Vulkan M1",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    if (vkCreateInstance(&ici, NULL, &c->instance) != VK_SUCCESS) {
        app.apiVersion = VK_API_VERSION_1_2;
        CHECK(vkCreateInstance(&ici, NULL, &c->instance));
    }

    uint32_t ndev = 0;
    CHECK(vkEnumeratePhysicalDevices(c->instance, &ndev, NULL));
    if (ndev == 0) goto fail;
    VkPhysicalDevice devs[16];
    if (ndev > 16) ndev = 16;
    CHECK(vkEnumeratePhysicalDevices(c->instance, &ndev, devs));
    c->phys = devs[0];
    const char *dev_idx_env = getenv("TF_VK_DEV_IDX");
    if (dev_idx_env && dev_idx_env[0] != '\0') {
        uint32_t want = (uint32_t)strtoul(dev_idx_env, NULL, 10);
        if (want < ndev) c->phys = devs[want];
    }

    VkPhysicalDeviceProperties base_props;
    vkGetPhysicalDeviceProperties(c->phys, &base_props);
    const uint32_t dev_api = base_props.apiVersion;
    const int is_vk13 = (VK_VERSION_MAJOR(dev_api) > 1) || (VK_VERSION_MAJOR(dev_api) == 1 && VK_VERSION_MINOR(dev_api) >= 3);
    const int has_sg_ctrl_ext = is_vk13 || l0_has_device_ext(c->phys, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
    const int has_idot_ext = l0_has_device_ext(c->phys, VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
    const int has_coop_ext = l0_has_device_ext(c->phys, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);

    VkPhysicalDeviceSubgroupSizeControlProperties sg_ctrl_p = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES,
    };
    VkPhysicalDeviceSubgroupProperties sg = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
        .pNext = has_sg_ctrl_ext ? (void *)&sg_ctrl_p : NULL,
    };
    VkPhysicalDeviceCooperativeMatrixPropertiesKHR coop_p = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
        .pNext = &sg,
    };
    VkPhysicalDeviceShaderIntegerDotProductProperties p_idot = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES,
        .pNext = has_coop_ext ? (void *)&coop_p : (void *)&sg,
    };
    VkPhysicalDeviceProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = (is_vk13 || has_idot_ext) ? (void *)&p_idot : (has_coop_ext ? (void *)&coop_p : (void *)&sg),
    };
    vkGetPhysicalDeviceProperties2(c->phys, &props2);

    c->sg_size = sg.subgroupSize;
    c->sg_min = has_sg_ctrl_ext ? sg_ctrl_p.minSubgroupSize : sg.subgroupSize;
    c->sg_max = has_sg_ctrl_ext ? sg_ctrl_p.maxSubgroupSize : sg.subgroupSize;
    c->sg_stages = has_sg_ctrl_ext ? (uint32_t)sg_ctrl_p.requiredSubgroupSizeStages : 0u;

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_f = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
    };
    VkPhysicalDeviceVulkan13Features f13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = has_coop_ext ? (void *)&coop_f : NULL,
    };
    VkPhysicalDeviceShaderIntegerDotProductFeatures f_idot = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
        .pNext = has_coop_ext ? (void *)&coop_f : NULL,
    };
    VkPhysicalDeviceVulkan12Features f12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = is_vk13 ? (void *)&f13 : (has_idot_ext ? (void *)&f_idot : (has_coop_ext ? (void *)&coop_f : NULL)),
    };
    VkPhysicalDeviceVulkan11Features f11 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12 };
    VkPhysicalDeviceFeatures2 f2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11 };
    vkGetPhysicalDeviceFeatures2(c->phys, &f2);
    vkGetPhysicalDeviceMemoryProperties(c->phys, &c->mem_props);
    const int idot_feat = is_vk13 ? (int)f13.shaderIntegerDotProduct : (has_idot_ext ? (int)f_idot.shaderIntegerDotProduct : 0);
    c->has_idot4x8 = (idot_feat && p_idot.integerDotProduct4x8BitPackedSignedAccelerated) ? 1 : 0;
    c->sg_ctrl_enabled = is_vk13 ? f13.subgroupSizeControl : 0u;
    c->sg_full_enabled = is_vk13 ? f13.computeFullSubgroups : 0u;

    const int enable_coop_base = is_vk13 && has_coop_ext && coop_f.cooperativeMatrix &&
                                 ((coop_p.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0) &&
                                 f12.vulkanMemoryModel;
    const int enable_coop_s8 = enable_coop_base && f12.shaderInt8 && f12.storageBuffer8BitAccess;
    const int enable_coop_f16 = enable_coop_base && f12.shaderFloat16 && f11.storageBuffer16BitAccess;
    int has_s8_16 = 0, has_s8_32 = 0, has_f16_32 = 0;
    if ((enable_coop_s8 || enable_coop_f16) && sg.subgroupSize == 64u) {
        PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR fn_coop =
            (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
            vkGetInstanceProcAddr(c->instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        if (fn_coop) {
            uint32_t nc = 0;
            fn_coop(c->phys, &nc, NULL);
            if (nc > 0) {
                VkCooperativeMatrixPropertiesKHR *cp = (VkCooperativeMatrixPropertiesKHR *)calloc(nc, sizeof(*cp));
                if (cp) {
                    for (uint32_t i = 0; i < nc; ++i) cp[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                    if (fn_coop(c->phys, &nc, cp) == VK_SUCCESS) {
                        for (uint32_t i = 0; i < nc; ++i) {
                            if (cp[i].saturatingAccumulation != VK_FALSE) continue;
                            if (cp[i].scope == VK_SCOPE_SUBGROUP_KHR &&
                                cp[i].AType == VK_COMPONENT_TYPE_SINT8_KHR &&
                                cp[i].BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                                cp[i].CType == VK_COMPONENT_TYPE_SINT32_KHR &&
                                cp[i].ResultType == VK_COMPONENT_TYPE_SINT32_KHR &&
                                cp[i].MSize == 64 && cp[i].KSize == 32) {
                                if (cp[i].NSize == 16) has_s8_16 = 1;
                                if (cp[i].NSize == 32) has_s8_32 = 1;
                            }
                            if (cp[i].scope == VK_SCOPE_SUBGROUP_KHR &&
                                cp[i].AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                cp[i].BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                cp[i].CType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                cp[i].ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                cp[i].MSize == 64 && cp[i].NSize == 32 && cp[i].KSize == 16) {
                                has_f16_32 = 1;
                            }
                        }
                    }
                    free(cp);
                }
            }
        }
    }
    (void)has_s8_16;
    c->has_coop_s8_body = (enable_coop_s8 && has_s8_32) ? 1 : 0;
    c->has_coop_f16_attn = (enable_coop_f16 && has_f16_32) ? 1 : 0;
    const int any_coop = (c->has_coop_s8_body || c->has_coop_f16_attn) ? 1 : 0;

    c->ts_period = props2.properties.limits.timestampPeriod;
    c->min_ssbo_align = props2.properties.limits.minStorageBufferOffsetAlignment;
    if (c->min_ssbo_align == 0) c->min_ssbo_align = 256ull;
    c->has_dyn_ssbo = (props2.properties.limits.maxDescriptorSetStorageBuffersDynamic >= 3u) ? 1 : 0;
    if (!ephemeral) {
        fprintf(stderr, "VK_CAPS device=\"%s\" api=%u.%u.%u subgroup=%u sg_ops=0x%x "
                "s8=%u s16=%u f16=%u i8=%u idot4x8=%d coop_s8=%d coop_f16=%d bda=%u timeline=%u max_ssbo=%u max_shm=%u\n",
                props2.properties.deviceName,
                VK_VERSION_MAJOR(props2.properties.apiVersion),
                VK_VERSION_MINOR(props2.properties.apiVersion),
                VK_VERSION_PATCH(props2.properties.apiVersion),
                sg.subgroupSize, sg.supportedOperations,
                f12.storageBuffer8BitAccess, f11.storageBuffer16BitAccess,
                f12.shaderFloat16, f12.shaderInt8, c->has_idot4x8, c->has_coop_s8_body, c->has_coop_f16_attn,
                f12.bufferDeviceAddress, f12.timelineSemaphore,
                props2.properties.limits.maxStorageBufferRange,
                props2.properties.limits.maxComputeSharedMemorySize);
        for (uint32_t i = 0; i < c->mem_props.memoryHeapCount; ++i) {
            fprintf(stderr, "VK_HEAP idx=%u mb=%.1f flags=0x%x\n",
                    i, (double)c->mem_props.memoryHeaps[i].size / (1024.0 * 1024.0),
                    c->mem_props.memoryHeaps[i].flags);
        }
    }

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(c->phys, &nq, NULL);
    VkQueueFamilyProperties qprops[64];
    if (nq > 64) nq = 64;
    vkGetPhysicalDeviceQueueFamilyProperties(c->phys, &nq, qprops);
    c->family = nq;
    for (uint32_t i = 0; i < nq; ++i) {
        if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { c->family = i; break; }
    }
    if (c->family == nq) goto fail;

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR en_coop = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
        .cooperativeMatrix = any_coop ? VK_TRUE : VK_FALSE,
    };
    VkPhysicalDeviceVulkan13Features en13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = any_coop ? (void *)&en_coop : NULL,
        .subgroupSizeControl = f13.subgroupSizeControl,
        .computeFullSubgroups = f13.computeFullSubgroups,
        .shaderIntegerDotProduct = c->has_idot4x8 ? VK_TRUE : VK_FALSE,
        .maintenance4 = f13.maintenance4,
    };
    VkPhysicalDeviceShaderIntegerDotProductFeatures en_idot = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
        .shaderIntegerDotProduct = c->has_idot4x8 ? VK_TRUE : VK_FALSE,
    };
    VkPhysicalDeviceVulkan12Features en12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = is_vk13 ? (void *)&en13 : (c->has_idot4x8 ? (void *)&en_idot : NULL),
        .storageBuffer8BitAccess = f12.storageBuffer8BitAccess,
        .uniformAndStorageBuffer8BitAccess = f12.uniformAndStorageBuffer8BitAccess,
        .shaderInt8 = f12.shaderInt8,
        .shaderFloat16 = f12.shaderFloat16,
        .timelineSemaphore = f12.timelineSemaphore,
        .bufferDeviceAddress = f12.bufferDeviceAddress,
        .vulkanMemoryModel = f12.vulkanMemoryModel,
        .vulkanMemoryModelDeviceScope = f12.vulkanMemoryModelDeviceScope,
    };
    VkPhysicalDeviceVulkan11Features en11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &en12,
        .storageBuffer16BitAccess = f11.storageBuffer16BitAccess,
        .uniformAndStorageBuffer16BitAccess = f11.uniformAndStorageBuffer16BitAccess,
    };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = c->family,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    const int has_fb_ext = l0_has_device_ext(c->phys, VK_EXT_PIPELINE_CREATION_FEEDBACK_EXTENSION_NAME);
    const int has_ext_mem_fd = l0_has_device_ext(c->phys, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    const int has_ext_dmabuf = l0_has_device_ext(c->phys, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
    const int enable_dmabuf = (has_ext_mem_fd && has_ext_dmabuf) ? 1 : 0;
    const char *dev_exts[8];
    uint32_t dev_ext_count = 0;
    if (has_fb_ext) dev_exts[dev_ext_count++] = VK_EXT_PIPELINE_CREATION_FEEDBACK_EXTENSION_NAME;
    if (!is_vk13 && c->has_idot4x8) dev_exts[dev_ext_count++] = VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME;
    if (any_coop) dev_exts[dev_ext_count++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
    if (enable_dmabuf) {
        dev_exts[dev_ext_count++] = VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME;
        dev_exts[dev_ext_count++] = VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME;
    }

    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &en11,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = dev_ext_count,
        .ppEnabledExtensionNames = dev_ext_count > 0 ? dev_exts : NULL,
    };
    CHECK(vkCreateDevice(c->phys, &dci, NULL, &c->device));
    vkGetDeviceQueue(c->device, c->family, 0, &c->queue);
    if (enable_dmabuf) {
        c->fn_get_mem_fd_props = (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(c->device, "vkGetMemoryFdPropertiesKHR");
        c->has_dmabuf_import = (c->fn_get_mem_fd_props != NULL) ? 1 : 0;
    }
    if (!ephemeral) {
        fprintf(stderr, "VK_DMABUF_CAP ext_mem_fd=%d ext_dmabuf=%d import_ready=%d\n",
                has_ext_mem_fd, has_ext_dmabuf, c->has_dmabuf_import);
    }

    VkDescriptorPoolSize dps[2] = {
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, MAX_SETS * 12 },
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 256 * 3 },
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = MAX_SETS,
        .poolSizeCount = 2,
        .pPoolSizes = dps,
    };
    CHECK(vkCreateDescriptorPool(c->device, &dpci, NULL, &c->desc_pool));

    /* Pipeline creation: timed, feedback-instrumented, persisted via VkPipelineCache, and parallelized on cold launch. */
    const uint64_t t_pipe0 = l0_now_ns();
    const char *cache_dir = ephemeral ? NULL : getenv("TF_VK_PIPELINE_CACHE_DIR");
    const char *cache_toggle = getenv("TF_VK_PIPELINE_CACHE");
    const int cache_persist = (cache_dir && cache_dir[0] != '\0') && !(cache_toggle && cache_toggle[0] == '0');
    c->has_fb_ext = has_fb_ext;
    if (cache_persist) {
        int dn = snprintf(c->pipe_cache_dir, sizeof(c->pipe_cache_dir), "%s", cache_dir);
        int pn = snprintf(c->pipe_cache_path, sizeof(c->pipe_cache_path), "%s/pipelines.bin", cache_dir);
        if (dn <= 0 || (size_t)dn >= sizeof(c->pipe_cache_dir) ||
            pn <= 0 || (size_t)pn >= sizeof(c->pipe_cache_path)) {
            c->pipe_cache_dir[0] = '\0';
            c->pipe_cache_path[0] = '\0';
        }
    }

    memset(&c->pipe_cache_key, 0, sizeof(c->pipe_cache_key));
    c->pipe_cache_key.vendor_id = props2.properties.vendorID;
    c->pipe_cache_key.device_id = props2.properties.deviceID;
    c->pipe_cache_key.driver_version = props2.properties.driverVersion;
    memcpy(c->pipe_cache_key.uuid, props2.properties.pipelineCacheUUID, TF_PIPE_CACHE_UUID_LEN);
    c->pipe_cache_key.spv_hash = l0_hash_spv_pipes(pipes, pipe_count);
    c->pipe_cache_key.pipe_count = pipe_count;

    uint8_t *loaded_blob = NULL;
    size_t loaded_size = 0;
    uint64_t loaded_hash = 0;
    int cache_loaded = 0;
    if (c->pipe_cache_path[0] != '\0') {
        cache_loaded = tf_pipe_cache_load(c->pipe_cache_path, &c->pipe_cache_key, &loaded_blob, &loaded_size);
        if (cache_loaded && loaded_blob && loaded_size > 0) {
            loaded_hash = tf_fnv1a64_update(tf_fnv1a64_init(), loaded_blob, loaded_size);
        }
    }

    VkPipelineCache main_cache = VK_NULL_HANDLE;
    {
        VkPipelineCacheCreateInfo pcci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            .initialDataSize = cache_loaded ? loaded_size : 0,
            .pInitialData = cache_loaded ? loaded_blob : NULL,
        };
        if (vkCreatePipelineCache(c->device, &pcci, NULL, &main_cache) != VK_SUCCESS) {
            cache_loaded = 0;
            loaded_size = 0;
            loaded_hash = 0;
            pcci.initialDataSize = 0;
            pcci.pInitialData = NULL;
            if (vkCreatePipelineCache(c->device, &pcci, NULL, &main_cache) != VK_SUCCESS) {
                main_cache = VK_NULL_HANDLE;
            }
        }
    }
    free(loaded_blob);
    loaded_blob = NULL;
    c->pipe_cache = main_cache;
    c->pipe_cache_loaded = cache_loaded;
    c->pipe_cache_saved_size = cache_loaded ? loaded_size : 0;
    c->pipe_cache_saved_hash = cache_loaded ? loaded_hash : 0;

    VkShaderModule mods[MAX_PIPES];
    VkComputePipelineCreateInfo cpcis[MAX_PIPES];
    VkPipeline out_pipes[MAX_PIPES];
    VkPipelineCreationFeedbackEXT fbs[MAX_PIPES];
    VkPipelineCreationFeedbackEXT stage_fbs[MAX_PIPES];
    VkPipelineCreationFeedbackCreateInfoEXT fb_cis[MAX_PIPES];
    memset(mods, 0, sizeof(mods));
    memset(cpcis, 0, sizeof(cpcis));
    memset(out_pipes, 0, sizeof(out_pipes));
    memset(fbs, 0, sizeof(fbs));
    memset(stage_fbs, 0, sizeof(stage_fbs));
    memset(fb_cis, 0, sizeof(fb_cis));

    c->pipe_count = pipe_count;
    VkResult pipe_prep_err = VK_SUCCESS;
    for (uint32_t i = 0; i < pipe_count; ++i) {
        if (!pipes[i].words || pipes[i].byte_len == 0) continue;
        const uint32_t dyn_mask = l0_pipe_dyn_mask(i);
        VkDescriptorSetLayoutBinding b[16];
        for (uint32_t j = 0; j < pipes[i].binding_count; ++j) {
            b[j] = (VkDescriptorSetLayoutBinding){
                .binding = j,
                .descriptorType = ((dyn_mask >> j) & 1u)
                    ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC
                    : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            };
        }
        VkDescriptorSetLayoutCreateInfo dslci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = pipes[i].binding_count,
            .pBindings = b,
        };
        pipe_prep_err = vkCreateDescriptorSetLayout(c->device, &dslci, NULL, &c->pipes[i].dsl);
        if (pipe_prep_err != VK_SUCCESS) break;

        VkPushConstantRange pcr = {
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .offset = 0,
            .size = pipes[i].pc_bytes,
        };
        VkPipelineLayoutCreateInfo plci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1,
            .pSetLayouts = &c->pipes[i].dsl,
            .pushConstantRangeCount = pipes[i].pc_bytes > 0 ? 1u : 0u,
            .pPushConstantRanges = pipes[i].pc_bytes > 0 ? &pcr : NULL,
        };
        pipe_prep_err = vkCreatePipelineLayout(c->device, &plci, NULL, &c->pipes[i].pl);
        if (pipe_prep_err != VK_SUCCESS) break;

        c->pipes[i].spv_words = pipes[i].words;
        c->pipes[i].spv_bytes = pipes[i].byte_len;
        c->pipes[i].bindings = pipes[i].binding_count;
        c->pipes[i].pc_bytes = pipes[i].pc_bytes;
        if (l0_pipe_is_lazy(i)) continue;
        if (!c->has_idot4x8 && l0_pipe_requires_idot4x8(i)) continue;

        VkShaderModuleCreateInfo smci = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = pipes[i].byte_len,
            .pCode = pipes[i].words,
        };
        pipe_prep_err = vkCreateShaderModule(c->device, &smci, NULL, &mods[i]);
        if (pipe_prep_err != VK_SUCCESS) break;

        if (has_fb_ext) {
            fb_cis[i] = (VkPipelineCreationFeedbackCreateInfoEXT){
                .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO_EXT,
                .pPipelineCreationFeedback = &fbs[i],
                .pipelineStageCreationFeedbackCount = 1,
                .pPipelineStageCreationFeedbacks = &stage_fbs[i],
            };
        }
        cpcis[i] = (VkComputePipelineCreateInfo){
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .pNext = has_fb_ext ? (const void *)&fb_cis[i] : NULL,
            .stage = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = mods[i],
                .pName = "main",
            },
            .layout = c->pipes[i].pl,
        };
    }

    uint32_t use_threads = 1;
    if (pipe_prep_err == VK_SUCCESS) {
        const char *th_env = getenv("TF_VK_PIPE_THREADS");
        if (ephemeral) {
            use_threads = 1;
        } else if (th_env && th_env[0] != '\0') {
            int req = atoi(th_env);
            if (req < 1) req = 1;
            if (req > 8) req = 8;
            use_threads = (uint32_t)req;
        } else {
            /* Warm launches hit the persisted cache fast on 1 thread; cold launches parallelize across 4 cores. */
            use_threads = (!cache_loaded && pipe_count >= 8) ? 4u : 1u;
        }
        if (use_threads > pipe_count) use_threads = pipe_count;

        if (use_threads <= 1) {
            for (uint32_t i = 0; i < pipe_count; ++i) {
                if (cpcis[i].stage.module == VK_NULL_HANDLE) continue;
                VkResult pr = vkCreateComputePipelines(c->device, main_cache, 1, &cpcis[i], NULL, &out_pipes[i]);
                if (pr != VK_SUCCESS) { pipe_prep_err = pr; break; }
            }
        } else {
            pthread_t tids[8];
            int spawned[8] = {0};
            VkPipelineCache worker_caches[8];
            PipeCompileWorker workers[8];
            volatile uint32_t next_idx = 0;
            uint32_t merge_count = 0;
            VkPipelineCache merge_list[8];

            for (uint32_t w = 0; w < use_threads; ++w) {
                worker_caches[w] = VK_NULL_HANDLE;
                if (main_cache != VK_NULL_HANDLE) {
                    VkPipelineCacheCreateInfo wci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
                    if (vkCreatePipelineCache(c->device, &wci, NULL, &worker_caches[w]) == VK_SUCCESS) {
                        merge_list[merge_count++] = worker_caches[w];
                    }
                }
                workers[w] = (PipeCompileWorker){
                    .device = c->device,
                    .cache = worker_caches[w] != VK_NULL_HANDLE ? worker_caches[w] : main_cache,
                    .cpcis = cpcis,
                    .out_pipes = out_pipes,
                    .pipe_count = pipe_count,
                    .next_idx = &next_idx,
                    .fail_res = VK_SUCCESS,
                };
            }
            /* Spawn workers 1..use_threads-1 and run worker 0 on the calling thread. */
            for (uint32_t w = 1; w < use_threads; ++w) {
                if (pthread_create(&tids[w], NULL, l0_pipe_worker, &workers[w]) == 0) {
                    spawned[w] = 1;
                }
            }
            l0_pipe_worker(&workers[0]);
            for (uint32_t w = 1; w < use_threads; ++w) {
                if (spawned[w]) pthread_join(tids[w], NULL);
            }
            for (uint32_t w = 0; w < use_threads; ++w) {
                if (workers[w].fail_res != VK_SUCCESS && pipe_prep_err == VK_SUCCESS) {
                    pipe_prep_err = workers[w].fail_res;
                }
            }
            if (pipe_prep_err == VK_SUCCESS && main_cache != VK_NULL_HANDLE && merge_count > 0) {
                vkMergePipelineCaches(c->device, main_cache, merge_count, merge_list);
            }
            for (uint32_t w = 0; w < use_threads; ++w) {
                if (worker_caches[w] != VK_NULL_HANDLE) {
                    vkDestroyPipelineCache(c->device, worker_caches[w], NULL);
                }
            }
        }
    }

    for (uint32_t i = 0; i < pipe_count; ++i) {
        if (mods[i] != VK_NULL_HANDLE) vkDestroyShaderModule(c->device, mods[i], NULL);
        c->pipes[i].pipe = out_pipes[i];
    }
    if (pipe_prep_err != VK_SUCCESS) {
        CHECK(pipe_prep_err);
    }

    const uint64_t t_pipe1 = l0_now_ns();
    uint32_t fb_valid = 0, fb_hits = 0, eager_pipes = 0;
    uint64_t drv_ns = 0;
    for (uint32_t i = 0; i < pipe_count; ++i) {
        if (cpcis[i].stage.module != VK_NULL_HANDLE) eager_pipes++;
    }
    if (has_fb_ext) {
        for (uint32_t i = 0; i < pipe_count; ++i) {
            if (fbs[i].flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT_EXT) {
                fb_valid++;
                drv_ns += fbs[i].duration;
                if (fbs[i].flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT_EXT) {
                    fb_hits++;
                }
            }
        }
    }

    size_t saved_size = 0;
    if (c->pipe_cache_path[0] != '\0' && c->pipe_cache != VK_NULL_HANDLE) {
        const int need_save = !cache_loaded ||
                              (has_fb_ext && fb_hits < eager_pipes) ||
                              (!has_fb_ext && eager_pipes > 0);
        if (need_save) {
            c->pipe_cache_dirty = 1;
            l0_save_pipe_cache(c, &saved_size);
        }
    }
    const uint64_t t_pipe2 = l0_now_ns();
    if (!ephemeral) {
        fprintf(stderr, "VK_PIPE_TIMING pipes=%u wall_ms=%.1f drv_ms=%.1f save_ms=%.1f cache_loaded=%d load_kb=%.1f save_kb=%.1f fb_valid=%u fb_hits=%u threads=%u\n",
                pipe_count,
                (double)(t_pipe1 - t_pipe0) / 1e6,
                (double)drv_ns / 1e6,
                (double)(t_pipe2 - t_pipe1) / 1e6,
                cache_loaded,
                (double)loaded_size / 1024.0,
                (double)saved_size / 1024.0,
                fb_valid,
                fb_hits,
                use_threads);
    }

    VkCommandPoolCreateInfo cci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = c->family,
    };
    CHECK(vkCreateCommandPool(c->device, &cci, NULL, &c->cmd_pool));
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 2,
    };
    VkCommandBuffer dyn_cmds[2];
    CHECK(vkAllocateCommandBuffers(c->device, &cbai, dyn_cmds));
    c->cmd = dyn_cmds[0];
    c->cmd_aux = dyn_cmds[1];
    c->cur_cmd = c->cmd;
    VkCommandBufferAllocateInfo scbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 42,
    };
    CHECK(vkAllocateCommandBuffers(c->device, &scbai, c->static_cmds));
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    CHECK(vkCreateFence(c->device, &fci, NULL, &c->fence));
    VkQueryPoolCreateInfo qpci = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = 32,
    };
    vkCreateQueryPool(c->device, &qpci, NULL, &c->qpool);
    return c;

fail:
    tf_vk_l0_close(c);
    return NULL;
}

void *tf_vk_l0_open(const TfVkSpv *pipes, uint32_t pipe_count) {
    return l0_open_internal(pipes, pipe_count, 0);
}

void *tf_vk_l0_open_ephemeral(const TfVkSpv *pipes, uint32_t pipe_count) {
    return l0_open_internal(pipes, pipe_count, 1);
}

static int32_t l0_find_free_buf_slot(VkCtx *c) {
    for (uint32_t i = 0; i < c->buf_count; ++i) {
        if (c->bufs[i].buffer == VK_NULL_HANDLE) return (int32_t)i;
    }
    if (c->buf_count >= MAX_BUFS) return -1;
    return (int32_t)c->buf_count;
}

static int32_t alloc_buf_impl(VkCtx *c, size_t bytes, void **out_mapped, int force_dedicated) {
    if (!c || bytes == 0) return -1;
    int32_t slot = l0_find_free_buf_slot(c);
    if (slot < 0) return -1;
    VkBuf b = {0};
    b.slab_idx = -1;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
    };
    if (vkCreateBuffer(c->device, &bci, NULL, &b.buffer) != VK_SUCCESS) return -1;
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(c->device, b.buffer, &mr);
    uint32_t idx = UINT32_MAX;
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    /* Prefer DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT (unified Adreno RAM). */
    for (uint32_t i = 0; i < c->mem_props.memoryTypeCount; ++i) {
        if ((mr.memoryTypeBits & (1u << i)) &&
            ((c->mem_props.memoryTypes[i].propertyFlags & (want | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) == (want | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) {
            idx = i; break;
        }
    }
    if (idx == UINT32_MAX) {
        for (uint32_t i = 0; i < c->mem_props.memoryTypeCount; ++i) {
            if ((mr.memoryTypeBits & (1u << i)) &&
                ((c->mem_props.memoryTypes[i].propertyFlags & want) == want)) {
                idx = i; break;
            }
        }
    }
    if (idx == UINT32_MAX) { drop_buf(c, &b); return -1; }

    int route = TF_VK_ALLOC_DEDICATED;
    int32_t sidx = -1;
    uint64_t off_u64 = 0;
    if (!force_dedicated) {
        uint64_t s_used[MAX_SLABS];
        uint64_t s_size[MAX_SLABS];
        uint32_t s_type[MAX_SLABS];
        for (uint32_t s = 0; s < c->slab_count; ++s) {
            s_used[s] = c->slabs[s].used;
            s_size[s] = c->slabs[s].size;
            s_type[s] = c->slabs[s].mem_type;
        }
        route = tf_vk_alloc_route(
            s_used, s_size, s_type, c->slab_count, MAX_SLABS,
            c->slab_bytes, c->dedicated_min, idx, mr.size, mr.alignment,
            &sidx, &off_u64);
    }

    if (route == TF_VK_ALLOC_NEW_SLAB) {
        VkSlab sl = {0};
        sl.size = c->slab_bytes;
        sl.mem_type = idx;
        VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = sl.size,
            .memoryTypeIndex = idx,
        };
        if (vkAllocateMemory(c->device, &mai, NULL, &sl.memory) != VK_SUCCESS) { drop_buf(c, &b); return -1; }
        if (vkMapMemory(c->device, sl.memory, 0, sl.size, 0, (void **)&sl.mapped) != VK_SUCCESS) {
            vkFreeMemory(c->device, sl.memory, NULL);
            drop_buf(c, &b);
            return -1;
        }
        sidx = (int32_t)c->slab_count++;
        c->slabs[sidx] = sl;
        off_u64 = 0;
    }

    if (route == TF_VK_ALLOC_EXISTING_SLAB || route == TF_VK_ALLOC_NEW_SLAB) {
        VkSlab *sl = &c->slabs[sidx];
        VkDeviceSize off = (VkDeviceSize)off_u64;
        if (vkBindBufferMemory(c->device, b.buffer, sl->memory, off) != VK_SUCCESS) { drop_buf(c, &b); return -1; }
        b.mapped = sl->mapped + off;
        b.memory = VK_NULL_HANDLE;
        b.slab_idx = sidx;
        sl->used = off + mr.size;
    } else {
        VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = mr.size,
            .memoryTypeIndex = idx,
        };
        if (vkAllocateMemory(c->device, &mai, NULL, &b.memory) != VK_SUCCESS) { drop_buf(c, &b); return -1; }
        if (vkBindBufferMemory(c->device, b.buffer, b.memory, 0) != VK_SUCCESS) { drop_buf(c, &b); return -1; }
        if (vkMapMemory(c->device, b.memory, 0, bytes, 0, &b.mapped) != VK_SUCCESS) { drop_buf(c, &b); return -1; }
        b.slab_idx = -1;
    }
    b.size = bytes;
    b.alloc_size = mr.size;
    if ((uint32_t)slot == c->buf_count) c->buf_count++;
    c->bufs[slot] = b;
    if (out_mapped) *out_mapped = b.mapped;
    return slot;
}

int32_t tf_vk_l0_alloc(void *opaque, size_t bytes, void **out_mapped) {
    return alloc_buf_impl((VkCtx *)opaque, bytes, out_mapped, 0);
}

int32_t tf_vk_l0_alloc_dedicated(void *opaque, size_t bytes, void **out_mapped) {
    return alloc_buf_impl((VkCtx *)opaque, bytes, out_mapped, 1);
}

int32_t tf_vk_l0_import_dmabuf(void *opaque, int dma_fd, size_t bytes, void *cpu_mapped) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || dma_fd < 0 || bytes == 0 || !cpu_mapped) return -1;
    if (!c->has_dmabuf_import || !c->fn_get_mem_fd_props) {
        fprintf(stderr, "VK_HMX_ARENA: Vulkan device lacks VK_EXT_external_memory_dma_buf\n");
        return -1;
    }
    int32_t slot = l0_find_free_buf_slot(c);
    if (slot < 0) return -1;

    VkBuf b = {0};
    b.slab_idx = -1;
    b.external_mapped = 1;
    VkExternalMemoryBufferCreateInfo embci = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &embci,
        .size = bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
    };
    if (vkCreateBuffer(c->device, &bci, NULL, &b.buffer) != VK_SUCCESS) {
        fprintf(stderr, "VK_HMX_ARENA: vkCreateBuffer(DMA_BUF, %zu B) failed\n", bytes);
        return -1;
    }
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(c->device, b.buffer, &mr);
    if (mr.size > bytes) {
        fprintf(stderr, "VK_HMX_ARENA: buffer mr.size=%llu > dmabuf bytes=%zu\n",
                (unsigned long long)mr.size, bytes);
        drop_buf(c, &b);
        return -1;
    }
    VkMemoryFdPropertiesKHR fdp = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
    };
    VkResult fd_res = c->fn_get_mem_fd_props(c->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, dma_fd, &fdp);
    if (fd_res != VK_SUCCESS) {
        fprintf(stderr, "VK_HMX_ARENA: vkGetMemoryFdPropertiesKHR failed res=%d\n", (int)fd_res);
        drop_buf(c, &b);
        return -1;
    }
    uint32_t valid_bits = mr.memoryTypeBits & fdp.memoryTypeBits;
    const VkMemoryPropertyFlags coh = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t idx = UINT32_MAX;
    int is_coherent = 0;
    /* Prefer DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT, then HOST_VISIBLE | HOST_COHERENT. */
    for (uint32_t i = 0; i < c->mem_props.memoryTypeCount; ++i) {
        if ((valid_bits & (1u << i)) &&
            ((c->mem_props.memoryTypes[i].propertyFlags & (coh | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) ==
             (coh | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) {
            idx = i; is_coherent = 1; break;
        }
    }
    if (idx == UINT32_MAX) {
        for (uint32_t i = 0; i < c->mem_props.memoryTypeCount; ++i) {
            if ((valid_bits & (1u << i)) && ((c->mem_props.memoryTypes[i].propertyFlags & coh) == coh)) {
                idx = i; is_coherent = 1; break;
            }
        }
    }
    if (idx == UINT32_MAX) {
        const char *allow_nc = getenv("TF_VK_HMX_ARENA_ALLOW_NONCOHERENT");
        if (allow_nc && allow_nc[0] != '\0' && allow_nc[0] != '0') {
            for (uint32_t i = 0; i < c->mem_props.memoryTypeCount; ++i) {
                if ((valid_bits & (1u << i)) &&
                    (c->mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                    idx = i; break;
                }
            }
            if (idx == UINT32_MAX) {
                for (uint32_t i = 0; i < c->mem_props.memoryTypeCount; ++i) {
                    if (valid_bits & (1u << i)) { idx = i; break; }
                }
            }
        }
    }
    if (idx == UINT32_MAX) {
        fprintf(stderr, "VK_HMX_ARENA: no compatible HOST_COHERENT memoryType (mr=0x%x fd=0x%x)\n",
                mr.memoryTypeBits, fdp.memoryTypeBits);
        drop_buf(c, &b);
        return -1;
    }

    /* Vulkan takes ownership of the fd on successful vkAllocateMemory; dup() keeps caller's rpcmem fd alive. */
    int import_fd = dup(dma_fd);
    if (import_fd < 0) {
        fprintf(stderr, "VK_HMX_ARENA: dup(dma_fd) failed\n");
        drop_buf(c, &b);
        return -1;
    }
    VkMemoryDedicatedAllocateInfo dai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        .buffer = b.buffer,
    };
    VkImportMemoryFdInfoKHR imfi = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
        .pNext = &dai,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        .fd = import_fd,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &imfi,
        .allocationSize = bytes,
        .memoryTypeIndex = idx,
    };
    VkResult ares = vkAllocateMemory(c->device, &mai, NULL, &b.memory);
    if (ares != VK_SUCCESS) {
        close(import_fd);
        fprintf(stderr, "VK_HMX_ARENA: vkAllocateMemory(import DMA_BUF, %zu B, mtype=%u) failed res=%d\n",
                bytes, idx, (int)ares);
        drop_buf(c, &b);
        return -1;
    }
    if (vkBindBufferMemory(c->device, b.buffer, b.memory, 0) != VK_SUCCESS) {
        fprintf(stderr, "VK_HMX_ARENA: vkBindBufferMemory(DMA_BUF) failed\n");
        drop_buf(c, &b);
        return -1;
    }
    b.mapped = cpu_mapped;
    b.size = bytes;
    b.alloc_size = bytes;
    if ((uint32_t)slot == c->buf_count) c->buf_count++;
    c->bufs[slot] = b;
    fprintf(stderr, "VK_HMX_ARENA: imported DMA-BUF fd=%d bytes=%.2f MiB mtype=%u coherent=%d buf_id=%d\n",
            dma_fd, (double)bytes / 1048576.0, idx, is_coherent, slot);
    return slot;
}

void tf_vk_l0_free_buf(void *opaque, int32_t buf_id) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || buf_id < 0 || (uint32_t)buf_id >= c->buf_count) return;
    if (c->bufs[buf_id].buffer == VK_NULL_HANDLE) return;
    vkDeviceWaitIdle(c->device);
    drop_buf(c, &c->bufs[buf_id]);
}

int tf_vk_l0_update_set_buf(void *opaque, int32_t set_id, uint32_t binding, int32_t buf_id) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || set_id < 0 || (uint32_t)set_id >= c->set_count) return -1;
    if (buf_id < 0 || (uint32_t)buf_id >= c->buf_count || c->bufs[buf_id].buffer == VK_NULL_HANDLE) return -1;
    VkDescriptorBufferInfo info = { c->bufs[buf_id].buffer, 0, c->bufs[buf_id].size };
    VkWriteDescriptorSet write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = c->sets[set_id],
        .dstBinding = binding,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = &info,
    };
    vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    return 0;
}

int32_t tf_vk_l0_make_set_ranged(void *opaque, uint32_t pipe_id, const int32_t *buf_ids,
                                 const uint64_t *offsets, const uint64_t *ranges, uint32_t count) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || pipe_id >= c->pipe_count || c->pipes[pipe_id].dsl == VK_NULL_HANDLE || c->set_count >= MAX_SETS || count != c->pipes[pipe_id].bindings) return -1;
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = c->desc_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &c->pipes[pipe_id].dsl,
    };
    VkDescriptorSet ds = VK_NULL_HANDLE;
    if (vkAllocateDescriptorSets(c->device, &dsai, &ds) != VK_SUCCESS) return -1;
    VkDescriptorBufferInfo infos[16];
    VkWriteDescriptorSet writes[16];
    const uint32_t dyn_mask = l0_pipe_dyn_mask(pipe_id);
    for (uint32_t i = 0; i < count; ++i) {
        int32_t bid = buf_ids[i];
        if (bid < 0 || (uint32_t)bid >= c->buf_count) return -1;
        uint64_t off = offsets ? offsets[i] : 0;
        uint64_t rng = (ranges && ranges[i] > 0) ? ranges[i] : (c->bufs[bid].size - off);
        infos[i] = (VkDescriptorBufferInfo){ c->bufs[bid].buffer, off, rng };
        writes[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = ds,
            .dstBinding = i,
            .descriptorCount = 1,
            .descriptorType = ((dyn_mask >> i) & 1u)
                ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC
                : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &infos[i],
        };
    }
    vkUpdateDescriptorSets(c->device, count, writes, 0, NULL);
    int32_t sid = (int32_t)c->set_count++;
    c->sets[sid] = ds;
    return sid;
}

int32_t tf_vk_l0_make_set(void *opaque, uint32_t pipe_id, const int32_t *buf_ids, uint32_t count) {
    return tf_vk_l0_make_set_ranged(opaque, pipe_id, buf_ids, NULL, NULL, count);
}

int tf_vk_l0_begin(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return -1;
    c->cur_cmd = c->cmd;
    if (vkResetCommandBuffer(c->cur_cmd, 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkBeginCommandBuffer(c->cur_cmd, &bi) != VK_SUCCESS) return -1;
    // A fresh recording: forget any earlier failed auto flush (its error was reported by the next submit).
    c->n_disp = 0;
    c->last_pipe = UINT32_MAX;
    c->auto_flush_failed = 0;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    return 0;
}

int tf_vk_l0_begin_aux(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return -1;
    c->cur_cmd = c->cmd_aux;
    if (vkResetCommandBuffer(c->cur_cmd, 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkBeginCommandBuffer(c->cur_cmd, &bi) != VK_SUCCESS) return -1;
    c->n_disp = 0;
    c->last_pipe = UINT32_MAX;
    c->auto_flush_failed = 0;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    return 0;
}

int tf_vk_l0_submit_aux(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return -1;
    VkResult er = vkEndCommandBuffer(c->cmd_aux);
    c->cur_cmd = c->cmd;
    c->last_pipe = UINT32_MAX;
    if (er != VK_SUCCESS) { fprintf(stderr, "VK_L0 aux vkEndCommandBuffer=%d\n", (int) er); return -1; }
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &c->cmd_aux,
    };
    VkResult sr = vkQueueSubmit(c->queue, 1, &si, VK_NULL_HANDLE);
    if (sr != VK_SUCCESS) { fprintf(stderr, "VK_L0 aux vkQueueSubmit=%d\n", (int) sr); return -1; }
    return 0;
}

int tf_vk_l0_rec_begin(void *opaque, uint32_t slot) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || slot >= 42) return -1;
    c->cur_cmd = c->static_cmds[slot];
    if (vkResetCommandBuffer(c->cur_cmd, 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
    };
    if (vkBeginCommandBuffer(c->cur_cmd, &bi) != VK_SUCCESS) return -1;
    c->last_pipe = UINT32_MAX;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    return 0;
}

int tf_vk_l0_rec_end(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return -1;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    VkResult res = vkEndCommandBuffer(c->cur_cmd);
    c->cur_cmd = c->cmd;
    c->last_pipe = UINT32_MAX;
    return res == VK_SUCCESS ? 0 : -1;
}

int tf_vk_l0_submit_static_wait(void *opaque, uint32_t slot) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || slot >= 42) return -1;
    if (vkResetFences(c->device, 1, &c->fence) != VK_SUCCESS) return -1;
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &c->static_cmds[slot],
    };
    if (vkQueueSubmit(c->queue, 1, &si, c->fence) != VK_SUCCESS) return -1;
    VkResult wr = vkWaitForFences(c->device, 1, &c->fence, VK_TRUE, 10000000000ull);
    if (wr != VK_SUCCESS) { fprintf(stderr, "VK_L0 vkWaitForFences=%d\n", (int) wr); return -1; }
    return 0;
}

void tf_vk_l0_dispatch_dyn_nb(void *opaque, uint32_t pipe_id, int32_t set_id,
                              const uint32_t *dyn_offsets, uint32_t dyn_count,
                              const void *pc, uint32_t pc_bytes,
                              uint32_t gx, uint32_t gy, uint32_t gz) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || c->auto_flush_failed) return;
    uint32_t lim = auto_flush_limit();
    if (lim && c->cur_cmd == c->cmd && ++c->n_disp > lim) {
        if (tf_vk_l0_submit_wait(opaque) != 0 || tf_vk_l0_begin(opaque) != 0) {
            c->auto_flush_failed = 1;
            fprintf(stderr, "VK_L0 auto flush failed\n");
            return;
        }
        c->n_disp = 1;
        VkMemoryBarrier fb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        };
        vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &fb, 0, NULL, 0, NULL);
    }
    if (c->pipes[pipe_id].pipe == VK_NULL_HANDLE) {
        if (l0_ensure_pipe(c, pipe_id) != 0) {
            fprintf(stderr, "VK_L0 lazy compile failed pipe=%u\n", pipe_id);
            return;
        }
    }
    if (pipe_id != c->last_pipe) {
        vkCmdBindPipeline(c->cur_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipes[pipe_id].pipe);
        c->last_pipe = pipe_id;
    }
    vkCmdBindDescriptorSets(c->cur_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipes[pipe_id].pl,
                            0, 1, &c->sets[set_id], dyn_count, dyn_offsets);
    if (pc && pc_bytes > 0) {
        vkCmdPushConstants(c->cur_cmd, c->pipes[pipe_id].pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes, pc);
    }
    vkCmdDispatch(c->cur_cmd, gx, gy, gz);
}

void tf_vk_l0_dispatch_dyn(void *opaque, uint32_t pipe_id, int32_t set_id,
                           const uint32_t *dyn_offsets, uint32_t dyn_count,
                           const void *pc, uint32_t pc_bytes,
                           uint32_t gx, uint32_t gy, uint32_t gz) {
    tf_vk_l0_dispatch_dyn_nb(opaque, pipe_id, set_id, dyn_offsets, dyn_count, pc, pc_bytes, gx, gy, gz);
    tf_vk_l0_barrier(opaque);
}

void tf_vk_l0_dispatch_nb(void *opaque, uint32_t pipe_id, int32_t set_id,
                          const void *pc, uint32_t pc_bytes,
                          uint32_t gx, uint32_t gy, uint32_t gz) {
    tf_vk_l0_dispatch_dyn_nb(opaque, pipe_id, set_id, NULL, 0, pc, pc_bytes, gx, gy, gz);
}

void tf_vk_l0_barrier(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || c->auto_flush_failed) return;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
}

void tf_vk_l0_barrier_ind(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || c->auto_flush_failed) return;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
}

void tf_vk_l0_dispatch_ind_nb(void *opaque, uint32_t pipe_id, int32_t set_id,
                              const void *pc, uint32_t pc_bytes,
                              int32_t ind_buf_id, uint64_t ind_off) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || c->auto_flush_failed || ind_buf_id < 0 || (uint32_t)ind_buf_id >= c->buf_count) return;
    if (c->pipes[pipe_id].pipe == VK_NULL_HANDLE) {
        if (l0_ensure_pipe(c, pipe_id) != 0) {
            fprintf(stderr, "VK_L0 lazy compile failed pipe=%u\n", pipe_id);
            return;
        }
    }
    if (pipe_id != c->last_pipe) {
        vkCmdBindPipeline(c->cur_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipes[pipe_id].pipe);
        c->last_pipe = pipe_id;
    }
    vkCmdBindDescriptorSets(c->cur_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipes[pipe_id].pl,
                            0, 1, &c->sets[set_id], 0, NULL);
    if (pc && pc_bytes > 0) {
        vkCmdPushConstants(c->cur_cmd, c->pipes[pipe_id].pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes, pc);
    }
    vkCmdDispatchIndirect(c->cur_cmd, c->bufs[ind_buf_id].buffer, (VkDeviceSize)ind_off);
}

void tf_vk_l0_dispatch_ind(void *opaque, uint32_t pipe_id, int32_t set_id,
                           const void *pc, uint32_t pc_bytes,
                           int32_t ind_buf_id, uint64_t ind_off) {
    tf_vk_l0_dispatch_ind_nb(opaque, pipe_id, set_id, pc, pc_bytes, ind_buf_id, ind_off);
    tf_vk_l0_barrier(opaque);
}

void tf_vk_l0_dispatch(void *opaque, uint32_t pipe_id, int32_t set_id,
                       const void *pc, uint32_t pc_bytes,
                       uint32_t gx, uint32_t gy, uint32_t gz) {
    tf_vk_l0_dispatch_nb(opaque, pipe_id, set_id, pc, pc_bytes, gx, gy, gz);
    tf_vk_l0_barrier(opaque);
}

int tf_vk_l0_submit_async(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return -1;
    if (c->auto_flush_failed) { c->auto_flush_failed = 0; return -1; }
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    vkCmdPipelineBarrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    VkResult er = vkEndCommandBuffer(c->cmd);
    if (er != VK_SUCCESS) { fprintf(stderr, "VK_L0 vkEndCommandBuffer=%d\n", (int) er); return -1; }
    if (vkResetFences(c->device, 1, &c->fence) != VK_SUCCESS) return -1;
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &c->cmd,
    };
    VkResult sr = vkQueueSubmit(c->queue, 1, &si, c->fence);
    if (sr != VK_SUCCESS) { fprintf(stderr, "VK_L0 vkQueueSubmit=%d\n", (int) sr); return -1; }
    return 0;
}

static uint64_t fence_spin_ns(void) {
    static int init = 0;
    static uint64_t ns = 0ull; // 0 = kernel vkWaitForFences (measured -3.3 ms/step faster than busy-spin on Adreno 840)
    if (!init) {
        init = 1;
        const char *e = getenv("TF_VK_SPIN_US");
        if (e && e[0]) ns = (uint64_t)strtoull(e, NULL, 10) * 1000ull;
    }
    return ns;
}

static inline uint64_t mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

int tf_vk_l0_wait(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return -1;
    uint64_t spin = fence_spin_ns();
    if (spin > 0) {
        uint64_t t0 = mono_ns();
        for (int it = 0; ; ++it) {
            VkResult sr = vkGetFenceStatus(c->device, c->fence);
            if (sr == VK_SUCCESS) return 0;
            if (sr != VK_NOT_READY) {
                fprintf(stderr, "VK_L0 vkGetFenceStatus=%d\n", (int) sr);
                return -1;
            }
            if ((it & 7) == 7) {
                if (mono_ns() - t0 >= spin) break;
                sched_yield();
            }
        }
    }
    VkResult wr = vkWaitForFences(c->device, 1, &c->fence, VK_TRUE, 10000000000ull);
    if (wr != VK_SUCCESS) { fprintf(stderr, "VK_L0 vkWaitForFences=%d\n", (int) wr); return -1; }
    return 0;
}

int tf_vk_l0_submit_wait(void *opaque) {
    if (tf_vk_l0_submit_async(opaque) != 0) return -1;
    return tf_vk_l0_wait(opaque);
}

void tf_vk_l0_ts_reset(void *opaque, uint32_t count) {
    VkCtx *c = (VkCtx *)opaque;
    if (c && c->auto_flush_failed) return;
    if (c && c->qpool) vkCmdResetQueryPool(c->cur_cmd, c->qpool, 0, count);
}

void tf_vk_l0_ts(void *opaque, uint32_t idx) {
    VkCtx *c = (VkCtx *)opaque;
    if (c && c->auto_flush_failed) return;
    if (c && c->qpool) vkCmdWriteTimestamp(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, c->qpool, idx);
}

int tf_vk_l0_ts_read(void *opaque, uint32_t count, double *out_ms) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || !c->qpool || count > 32) return -1;
    uint64_t vals[32] = {0};
    if (vkGetQueryPoolResults(c->device, c->qpool, 0, count, sizeof(uint64_t) * count, vals,
                              sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS)
        return -1;
    for (uint32_t i = 0; i < count; ++i) {
        out_ms[i] = (double)(vals[i] - vals[0]) * (double)c->ts_period / 1e6;
    }
    return 0;
}

int tf_vk_thermal_status(void) {
    typedef void *(*AcquireFn)(void);
    typedef int32_t (*StatusFn)(void *);
    static int inited = 0;
    static void *mgr = NULL;
    static StatusFn get_status = NULL;
    if (!inited) {
        inited = 1;
        void *lib = dlopen("libandroid.so", RTLD_LAZY);
        if (lib) {
            AcquireFn acq = (AcquireFn)dlsym(lib, "AThermal_acquireManager");
            get_status = (StatusFn)dlsym(lib, "AThermal_getCurrentThermalStatus");
            if (acq && get_status) mgr = acq();
        }
    }
    if (!mgr || !get_status) return 0;
    int32_t s = get_status(mgr);
    return s < 0 ? 0 : (int)s;
}

static volatile sig_atomic_t g_sigusr1_cnt = 0;
static void sigusr1_noop_handler(int sig) {
    (void)sig;
    g_sigusr1_cnt++;
}

void tf_vk_install_sigusr1_noop(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = sigusr1_noop_handler;
    sa.sa_flags = 0; // intentionally NO SA_RESTART so pread() returns EINTR
    sigaction(SIGUSR1, &sa, NULL);
}

uint32_t tf_vk_sigusr1_count(void) {
    return (uint32_t)g_sigusr1_cnt;
}
