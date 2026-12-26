#define _GNU_SOURCE
#include "vk_layer0.h"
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
#define MAX_SLABS 64
#ifndef SLAB_BYTES
#define SLAB_BYTES (256ull * 1024ull * 1024ull)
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
    VkDeviceMemory memory; // non-null only for dedicated (> SLAB_BYTES) or cached allocations
    void *mapped;
    VkDeviceSize size;
    uint8_t needs_invalidate;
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
    VkCommandBuffer cmd_ring[2];
    uint32_t cmd_ring_idx;
    int double_cb;
    int dedup_sets;
    VkCommandBuffer cmd_aux;
    VkCommandBuffer cmd_aux2;
    VkCommandBuffer cur_cmd;
    VkCommandBuffer static_cmds[42];
    VkFence fence;
    VkFence fence_ring[2];
    int slot_in_record;
    uint8_t slot_state[2];          /* 0=IDLE, 1=RECORDING, 2=READY, 3=INFLIGHT */
    uint8_t slot_harvest_pending[2];
    uint64_t slot_wait_start_ns[2];
    uint64_t slot_wait_wall_ns[2];
    int in_decode_phase;
    TfVkDiag diag;
    VkQueryPool qpool;
    float ts_period;
    uint64_t ts_mask;
    int ts_valid;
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
    int32_t last_set;       /* cached bound descriptor set id (-1 = none) */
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
    uint64_t min_ssbo_align;
    VkDeviceSize slab_bytes;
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
    int ht_on;              /* TF_VK_HOST_TIMING=1: host-side Vulkan overhead breakdown */
    TfVkHostTiming ht;
    /* Lightweight submit-level GPU busy/idle timestamps (TF_VK_GPU_TIMING=1 or TF_VK_KERNEL_PROF=1|2). */
    int gpu_ts_on;
    VkQueryPool gpu_ts_pool;
    int gpu_ts_main_pending;
    int gpu_ts_aux_pending;
    int gpu_ts_aux2_pending;
    int gpu_ts_slot_has[2];
    int gpu_ts_slot_pending[2];
    uint64_t gpu_ts_slot_submit_ns[2];
    int gpu_ts_have_prev;
    uint64_t gpu_ts_prev_end;
    int gpu_ts_have_step_prev;
    uint64_t gpu_ts_step_prev_end;
    uint64_t gpu_ts_main_submit_ns;
    uint64_t gpu_ts_aux_submit_ns;
    uint64_t gpu_ts_aux2_submit_ns;
    /* Optional per-kernel GPU profiler (TF_VK_KERNEL_PROF=1 non-invasive, =2 serialized). */
    int kprof_on;
    int kprof_serialize;
    VkQueryPool kprof_pool;
    VkQueryPool kprof_aux_pool;
    VkQueryPool kprof_aux2_pool;
    uint32_t kprof_cap;
    uint32_t kprof_aux_cap;
    uint32_t kprof_count;
    uint32_t kprof_aux_count;
    uint32_t kprof_aux2_count;
    int kprof_aux_pending;
    int kprof_aux2_pending;
    uint32_t *kprof_pipes;
    uint32_t *kprof_aux_pipes;
    uint32_t *kprof_aux2_pipes;
    uint8_t *kprof_is_ind;
    uint8_t *kprof_aux_is_ind;
    uint8_t *kprof_aux2_is_ind;
    uint64_t *kprof_raw;
    uint64_t *kprof_aux_raw;
    uint64_t *kprof_aux2_raw;
    double kprof_pipe_ns[MAX_PIPES];
    uint64_t kprof_pipe_disp[MAX_PIPES];
    uint64_t kprof_pipe_ind[MAX_PIPES];
    double kprof_submit_ns;
    uint64_t kprof_submits;
    uint64_t kprof_barriers;
    uint64_t kprof_dispatches;
    uint64_t kprof_dropped;
    const char *kprof_names[MAX_PIPES];
    FILE *kprof_out;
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

int tf_vk_l0_flush_pipe_cache(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return 0;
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
    if (c->in_decode_phase) {
        c->diag.late_pipe_compiles++;
    }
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
    if (b->memory && b->mapped) vkUnmapMemory(c->device, b->memory);
    if (b->buffer) vkDestroyBuffer(c->device, b->buffer, NULL);
    if (b->memory) vkFreeMemory(c->device, b->memory, NULL);
    memset(b, 0, sizeof(*b));
}

void tf_vk_l0_close(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return;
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
        if (c->kprof_aux2_pool) vkDestroyQueryPool(c->device, c->kprof_aux2_pool, NULL);
        if (c->kprof_aux_pool) vkDestroyQueryPool(c->device, c->kprof_aux_pool, NULL);
        if (c->kprof_pool) vkDestroyQueryPool(c->device, c->kprof_pool, NULL);
        if (c->gpu_ts_pool) vkDestroyQueryPool(c->device, c->gpu_ts_pool, NULL);
        if (c->qpool) vkDestroyQueryPool(c->device, c->qpool, NULL);
        if (c->fence_ring[1]) vkDestroyFence(c->device, c->fence_ring[1], NULL);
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
    if (c->kprof_out) fclose(c->kprof_out);
    free(c->kprof_pipes);
    free(c->kprof_aux_pipes);
    free(c->kprof_aux2_pipes);
    free(c->kprof_is_ind);
    free(c->kprof_aux_is_ind);
    free(c->kprof_aux2_is_ind);
    free(c->kprof_raw);
    free(c->kprof_aux_raw);
    free(c->kprof_aux2_raw);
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
    {
        uint32_t tb = qprops[c->family].timestampValidBits;
        if (tb > 0 && c->ts_period > 0.0f) {
            c->ts_valid = 1;
            c->ts_mask = (tb >= 64u) ? ~0ULL : ((1ULL << tb) - 1ULL);
        } else {
            c->ts_valid = 0;
            c->ts_mask = 0ULL;
        }
    }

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
    const char *dev_exts[4];
    uint32_t dev_ext_count = 0;
    if (has_fb_ext) dev_exts[dev_ext_count++] = VK_EXT_PIPELINE_CREATION_FEEDBACK_EXTENSION_NAME;
    if (!is_vk13 && c->has_idot4x8) dev_exts[dev_ext_count++] = VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME;
    if (any_coop) dev_exts[dev_ext_count++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;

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
        .commandBufferCount = 4,
    };
    VkCommandBuffer dyn_cmds[4];
    CHECK(vkAllocateCommandBuffers(c->device, &cbai, dyn_cmds));
    c->cmd_ring[0] = dyn_cmds[0];
    c->cmd_ring[1] = dyn_cmds[2];
    c->cmd_ring_idx = 0;
    c->cmd = c->cmd_ring[0];
    c->cmd_aux = dyn_cmds[1];
    c->cmd_aux2 = dyn_cmds[3];
    c->cur_cmd = c->cmd;
    c->last_set = -1;
    {
        const char *hg_all = getenv("TF_VK_HOST_GAP_ALL");
        const int all_on = (hg_all && hg_all[0] != '\0' && hg_all[0] != '0');
        const char *ss = getenv("TF_VK_SMART_SYNC");
        const int smart_on = (ss && ss[0] != '\0') ? (ss[0] != '0') : all_on;
        const char *dc = getenv("TF_VK_DOUBLE_CB");
        c->double_cb = (dc && dc[0] != '\0') ? (dc[0] != '0') : smart_on;
        c->dedup_sets = smart_on;
        const char *ht = getenv("TF_VK_HOST_TIMING");
        c->ht_on = (ht && ht[0] != '\0' && ht[0] != '0') ? 1 : 0;
        const char *kp = ephemeral ? NULL : getenv("TF_VK_KERNEL_PROF");
        int kp_mode = (kp && kp[0] != '\0') ? atoi(kp) : 0;
        const char *gt = ephemeral ? NULL : getenv("TF_VK_GPU_TIMING");
        int gt_req = (gt && gt[0] != '\0' && gt[0] != '0') ? 1 : 0;
        if (c->ts_valid && (gt_req || kp_mode > 0)) {
            VkQueryPoolCreateInfo gqpci = {
                .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                .queryType = VK_QUERY_TYPE_TIMESTAMP,
                .queryCount = 8,
            };
            if (vkCreateQueryPool(c->device, &gqpci, NULL, &c->gpu_ts_pool) == VK_SUCCESS) {
                c->gpu_ts_on = 1;
            }
        }
        if (c->ts_valid && kp_mode > 0) {
            uint32_t cap = 2048u;
            const char *cap_e = getenv("TF_VK_KPROF_CAP");
            if (cap_e && cap_e[0] != '\0') {
                unsigned long v = strtoul(cap_e, NULL, 10);
                if (v >= 64ul && v <= 4096ul) cap = (uint32_t)v;
            }
            uint32_t acap = 512u;
            VkQueryPoolCreateInfo kqp1 = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = cap * 2u };
            VkQueryPoolCreateInfo kqp2 = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = acap * 2u };
            if (vkCreateQueryPool(c->device, &kqp1, NULL, &c->kprof_pool) == VK_SUCCESS &&
                vkCreateQueryPool(c->device, &kqp2, NULL, &c->kprof_aux_pool) == VK_SUCCESS &&
                vkCreateQueryPool(c->device, &kqp2, NULL, &c->kprof_aux2_pool) == VK_SUCCESS) {
                c->kprof_pipes = (uint32_t *)calloc(cap, sizeof(uint32_t));
                c->kprof_aux_pipes = (uint32_t *)calloc(acap, sizeof(uint32_t));
                c->kprof_aux2_pipes = (uint32_t *)calloc(acap, sizeof(uint32_t));
                c->kprof_is_ind = (uint8_t *)calloc(cap, sizeof(uint8_t));
                c->kprof_aux_is_ind = (uint8_t *)calloc(acap, sizeof(uint8_t));
                c->kprof_aux2_is_ind = (uint8_t *)calloc(acap, sizeof(uint8_t));
                c->kprof_raw = (uint64_t *)calloc((size_t)cap * 2u, sizeof(uint64_t));
                c->kprof_aux_raw = (uint64_t *)calloc((size_t)acap * 2u, sizeof(uint64_t));
                c->kprof_aux2_raw = (uint64_t *)calloc((size_t)acap * 2u, sizeof(uint64_t));
                if (c->kprof_pipes && c->kprof_aux_pipes && c->kprof_aux2_pipes &&
                    c->kprof_is_ind && c->kprof_aux_is_ind && c->kprof_aux2_is_ind &&
                    c->kprof_raw && c->kprof_aux_raw && c->kprof_aux2_raw) {
                    c->kprof_cap = cap;
                    c->kprof_aux_cap = acap;
                    c->kprof_on = 1;
                    c->kprof_serialize = (kp_mode >= 2) ? 1 : 0;
                    const char *kout = getenv("TF_VK_KPROF_OUT");
                    if (kout && kout[0] != '\0') c->kprof_out = fopen(kout, "a");
                }
            }
        }
    }
    VkCommandBufferAllocateInfo scbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 42,
    };
    CHECK(vkAllocateCommandBuffers(c->device, &scbai, c->static_cmds));
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    CHECK(vkCreateFence(c->device, &fci, NULL, &c->fence));
    c->fence_ring[0] = c->fence;
    CHECK(vkCreateFence(c->device, &fci, NULL, &c->fence_ring[1]));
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

int32_t tf_vk_l0_alloc(void *opaque, size_t bytes, void **out_mapped) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || c->buf_count >= MAX_BUFS || bytes == 0) return -1;
    VkBuf b = {0};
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
    if (mr.size < c->slab_bytes) {
        VkDeviceSize align = mr.alignment < 256 ? 256 : mr.alignment;
        int32_t sidx = -1;
        for (uint32_t s = 0; s < c->slab_count; ++s) {
            if (c->slabs[s].mem_type != idx) continue;
            VkDeviceSize off = (c->slabs[s].used + align - 1) & ~(align - 1);
            if (off + mr.size <= c->slabs[s].size) { sidx = (int32_t)s; break; }
        }
        if (sidx < 0) {
            if (c->slab_count >= MAX_SLABS) { drop_buf(c, &b); return -1; }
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
        }
        VkSlab *sl = &c->slabs[sidx];
        VkDeviceSize off = (sl->used + align - 1) & ~(align - 1);
        if (vkBindBufferMemory(c->device, b.buffer, sl->memory, off) != VK_SUCCESS) { drop_buf(c, &b); return -1; }
        b.mapped = sl->mapped + off;
        b.memory = VK_NULL_HANDLE;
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
    }
    b.size = bytes;
    int32_t id = (int32_t)c->buf_count++;
    c->bufs[id] = b;
    if (out_mapped) *out_mapped = b.mapped;
    return id;
}

int32_t tf_vk_l0_alloc_cached(void *opaque, size_t bytes, void **out_mapped, int *out_cached, int *out_coherent) {
    VkCtx *c = (VkCtx *)opaque;
    if (out_cached) *out_cached = 0;
    if (out_coherent) *out_coherent = 1;
    if (!c || c->buf_count >= MAX_BUFS || bytes == 0) return -1;
    VkBuf b = {0};
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
    };
    if (vkCreateBuffer(c->device, &bci, NULL, &b.buffer) != VK_SUCCESS) return -1;
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(c->device, b.buffer, &mr);
    const VkMemoryPropertyFlags vis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    const VkMemoryPropertyFlags coh = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags cac = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    const VkMemoryPropertyFlags dev = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const VkMemoryPropertyFlags prefs[4] = {
        dev | vis | coh | cac,
        vis | coh | cac,
        dev | vis | cac,
        vis | cac,
    };
    uint32_t idx = UINT32_MAX;
    for (int p = 0; p < 4 && idx == UINT32_MAX; ++p) {
        for (uint32_t i = 0; i < c->mem_props.memoryTypeCount; ++i) {
            if ((mr.memoryTypeBits & (1u << i)) &&
                ((c->mem_props.memoryTypes[i].propertyFlags & prefs[p]) == prefs[p])) {
                idx = i;
                break;
            }
        }
    }
    if (idx == UINT32_MAX) {
        drop_buf(c, &b);
        return tf_vk_l0_alloc(opaque, bytes, out_mapped);
    }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = idx,
    };
    if (vkAllocateMemory(c->device, &mai, NULL, &b.memory) != VK_SUCCESS ||
        vkBindBufferMemory(c->device, b.buffer, b.memory, 0) != VK_SUCCESS ||
        vkMapMemory(c->device, b.memory, 0, bytes, 0, &b.mapped) != VK_SUCCESS) {
        drop_buf(c, &b);
        return tf_vk_l0_alloc(opaque, bytes, out_mapped);
    }
    const int is_coh = (c->mem_props.memoryTypes[idx].propertyFlags & coh) != 0 ? 1 : 0;
    b.size = bytes;
    b.needs_invalidate = is_coh ? 0 : 1;
    int32_t id = (int32_t)c->buf_count++;
    c->bufs[id] = b;
    if (out_mapped) *out_mapped = b.mapped;
    if (out_cached) *out_cached = 1;
    if (out_coherent) *out_coherent = is_coh;
    return id;
}

void tf_vk_l0_invalidate_buf(void *opaque, int32_t buf_id) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || buf_id < 0 || (uint32_t)buf_id >= c->buf_count) return;
    VkBuf *b = &c->bufs[buf_id];
    if (!b->needs_invalidate || b->memory == VK_NULL_HANDLE) return;
    VkMappedMemoryRange rng = {
        .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = b->memory,
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    };
    vkInvalidateMappedMemoryRanges(c->device, 1, &rng);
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
    for (uint32_t rs = 0u; rs < 2u; ++rs) {
        if (c->slot_state[rs] == 3u) {
            c->diag.slot_race_guards++;
            if (tf_vk_l0_wait_slot(opaque, rs) != 0) return -1;
        } else if (c->slot_harvest_pending[rs]) {
            tf_vk_l0_harvest_slot(opaque, rs);
        }
    }
    const uint64_t t0 = c->ht_on ? l0_now_ns() : 0;
    if (c->double_cb) {
        c->cmd_ring_idx ^= 1u;
        c->cmd = c->cmd_ring[c->cmd_ring_idx];
    }
    c->cur_cmd = c->cmd;
    c->slot_in_record = 0;
    if (vkResetCommandBuffer(c->cur_cmd, 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkBeginCommandBuffer(c->cur_cmd, &bi) != VK_SUCCESS) return -1;
    // A fresh recording: forget any earlier failed auto flush (its error was reported by the next submit).
    c->n_disp = 0;
    c->last_pipe = UINT32_MAX;
    c->last_set = -1;
    c->auto_flush_failed = 0;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    if (c->gpu_ts_on && c->gpu_ts_pool) {
        vkCmdResetQueryPool(c->cur_cmd, c->gpu_ts_pool, 0, 2);
        vkCmdWriteTimestamp(c->cur_cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->gpu_ts_pool, 0);
        c->gpu_ts_main_pending = 1;
    }
    if (c->kprof_on && c->kprof_pool) {
        c->kprof_count = 0;
        vkCmdResetQueryPool(c->cur_cmd, c->kprof_pool, 0, c->kprof_cap * 2u);
    }
    if (c->ht_on) c->ht.begin_ns += l0_now_ns() - t0;
    return 0;
}

int tf_vk_l0_begin_aux(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return -1;
    const uint64_t t0 = c->ht_on ? l0_now_ns() : 0;
    c->cur_cmd = c->cmd_aux;
    if (vkResetCommandBuffer(c->cur_cmd, 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkBeginCommandBuffer(c->cur_cmd, &bi) != VK_SUCCESS) return -1;
    c->n_disp = 0;
    c->last_pipe = UINT32_MAX;
    c->last_set = -1;
    c->auto_flush_failed = 0;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    if (c->gpu_ts_on && c->gpu_ts_pool) {
        vkCmdResetQueryPool(c->cur_cmd, c->gpu_ts_pool, 2, 2);
        vkCmdWriteTimestamp(c->cur_cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->gpu_ts_pool, 2);
        c->gpu_ts_aux_pending = 1;
    }
    if (c->kprof_on && c->kprof_aux_pool) {
        c->kprof_aux_count = 0;
        c->kprof_aux_pending = 1;
        vkCmdResetQueryPool(c->cur_cmd, c->kprof_aux_pool, 0, c->kprof_aux_cap * 2u);
    }
    if (c->ht_on) c->ht.aux_ns += l0_now_ns() - t0;
    return 0;
}

int tf_vk_l0_submit_aux(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return -1;
    const uint64_t t0 = c->ht_on ? l0_now_ns() : 0;
    if (c->gpu_ts_on && c->gpu_ts_pool && c->gpu_ts_aux_pending) {
        vkCmdWriteTimestamp(c->cmd_aux, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->gpu_ts_pool, 3);
    }
    VkResult er = vkEndCommandBuffer(c->cmd_aux);
    c->cur_cmd = c->cmd;
    c->last_pipe = UINT32_MAX;
    c->last_set = -1;
    if (er != VK_SUCCESS) { fprintf(stderr, "VK_L0 aux vkEndCommandBuffer=%d\n", (int) er); return -1; }
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &c->cmd_aux,
    };
    VkResult sr = vkQueueSubmit(c->queue, 1, &si, VK_NULL_HANDLE);
    if (sr != VK_SUCCESS) { fprintf(stderr, "VK_L0 aux vkQueueSubmit=%d\n", (int) sr); return -1; }
    if (c->gpu_ts_on) c->gpu_ts_aux_submit_ns = l0_now_ns();
    if (c->kprof_on) c->kprof_submits++;
    if (c->ht_on) c->ht.aux_ns += l0_now_ns() - t0;
    if (c->ht_on || c->gpu_ts_on) c->ht.aux_submits++;
    return 0;
}

int tf_vk_l0_begin_aux2(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return -1;
    const uint64_t t0 = c->ht_on ? l0_now_ns() : 0;
    c->cur_cmd = c->cmd_aux2;
    if (vkResetCommandBuffer(c->cur_cmd, 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkBeginCommandBuffer(c->cur_cmd, &bi) != VK_SUCCESS) return -1;
    c->n_disp = 0;
    c->last_pipe = UINT32_MAX;
    c->last_set = -1;
    c->auto_flush_failed = 0;
    /* Wait for both Wave-1 host O_DIRECT writes and prior cmd_aux compute writes. */
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    if (c->gpu_ts_on && c->gpu_ts_pool) {
        vkCmdResetQueryPool(c->cur_cmd, c->gpu_ts_pool, 4, 2);
        vkCmdWriteTimestamp(c->cur_cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->gpu_ts_pool, 4);
        c->gpu_ts_aux2_pending = 1;
    }
    if (c->kprof_on && c->kprof_aux2_pool) {
        c->kprof_aux2_count = 0;
        c->kprof_aux2_pending = 1;
        vkCmdResetQueryPool(c->cur_cmd, c->kprof_aux2_pool, 0, c->kprof_aux_cap * 2u);
    }
    if (c->ht_on) c->ht.aux_ns += l0_now_ns() - t0;
    return 0;
}

int tf_vk_l0_submit_aux2(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return -1;
    const uint64_t t0 = c->ht_on ? l0_now_ns() : 0;
    if (c->gpu_ts_on && c->gpu_ts_pool && c->gpu_ts_aux2_pending) {
        vkCmdWriteTimestamp(c->cmd_aux2, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->gpu_ts_pool, 5);
    }
    VkResult er = vkEndCommandBuffer(c->cmd_aux2);
    c->cur_cmd = c->cmd;
    c->last_pipe = UINT32_MAX;
    c->last_set = -1;
    if (er != VK_SUCCESS) { fprintf(stderr, "VK_L0 aux2 vkEndCommandBuffer=%d\n", (int) er); return -1; }
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &c->cmd_aux2,
    };
    VkResult sr = vkQueueSubmit(c->queue, 1, &si, VK_NULL_HANDLE);
    if (sr != VK_SUCCESS) { fprintf(stderr, "VK_L0 aux2 vkQueueSubmit=%d\n", (int) sr); return -1; }
    if (c->gpu_ts_on) c->gpu_ts_aux2_submit_ns = l0_now_ns();
    if (c->kprof_on) c->kprof_submits++;
    if (c->ht_on) c->ht.aux_ns += l0_now_ns() - t0;
    if (c->ht_on || c->gpu_ts_on) c->ht.aux2_submits++;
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
    c->last_set = -1;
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
    c->last_set = -1;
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

static inline void l0_kprof_emit_start(VkCtx *c, uint32_t pipe_id, uint8_t is_ind,
                                       VkQueryPool *out_pool, uint32_t *out_slot) {
    *out_pool = VK_NULL_HANDLE;
    *out_slot = 0;
    if (!c->kprof_on) return;
    if (c->cur_cmd == c->cmd_aux) {
        if (c->kprof_aux_pool && c->kprof_aux_count < c->kprof_aux_cap) {
            uint32_t s = c->kprof_aux_count++;
            c->kprof_aux_pipes[s] = pipe_id;
            c->kprof_aux_is_ind[s] = is_ind;
            if (c->kprof_serialize) {
                VkMemoryBarrier sb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
                vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &sb, 0, NULL, 0, NULL);
            }
            vkCmdWriteTimestamp(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, c->kprof_aux_pool, s * 2u);
            *out_pool = c->kprof_aux_pool;
            *out_slot = s;
        } else {
            c->kprof_dropped++;
        }
    } else if (c->cur_cmd == c->cmd_aux2) {
        if (c->kprof_aux2_pool && c->kprof_aux2_count < c->kprof_aux_cap) {
            uint32_t s = c->kprof_aux2_count++;
            c->kprof_aux2_pipes[s] = pipe_id;
            c->kprof_aux2_is_ind[s] = is_ind;
            if (c->kprof_serialize) {
                VkMemoryBarrier sb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
                vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &sb, 0, NULL, 0, NULL);
            }
            vkCmdWriteTimestamp(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, c->kprof_aux2_pool, s * 2u);
            *out_pool = c->kprof_aux2_pool;
            *out_slot = s;
        } else {
            c->kprof_dropped++;
        }
    } else if (c->cur_cmd == c->cmd || c->cur_cmd == c->cmd_ring[0] || c->cur_cmd == c->cmd_ring[1]) {
        if (c->kprof_pool && c->kprof_count < c->kprof_cap) {
            uint32_t s = c->kprof_count++;
            c->kprof_pipes[s] = pipe_id;
            c->kprof_is_ind[s] = is_ind;
            if (c->kprof_serialize) {
                VkMemoryBarrier sb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT };
                vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &sb, 0, NULL, 0, NULL);
            }
            vkCmdWriteTimestamp(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, c->kprof_pool, s * 2u);
            *out_pool = c->kprof_pool;
            *out_slot = s;
        } else {
            c->kprof_dropped++;
        }
    }
}

void tf_vk_l0_dispatch_dyn_nb(void *opaque, uint32_t pipe_id, int32_t set_id,
                              const uint32_t *dyn_offsets, uint32_t dyn_count,
                              const void *pc, uint32_t pc_bytes,
                              uint32_t gx, uint32_t gy, uint32_t gz) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || c->auto_flush_failed) return;
    uint32_t lim = auto_flush_limit();
    if (lim && !c->slot_in_record && c->cur_cmd == c->cmd && ++c->n_disp > lim) {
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
    const uint64_t t0 = c->ht_on ? l0_now_ns() : 0;
    if (pipe_id != c->last_pipe) {
        vkCmdBindPipeline(c->cur_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipes[pipe_id].pipe);
        c->last_pipe = pipe_id;
        c->last_set = -1;
    }
    if (dyn_count > 0) {
        vkCmdBindDescriptorSets(c->cur_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipes[pipe_id].pl,
                                0, 1, &c->sets[set_id], dyn_count, dyn_offsets);
        c->last_set = -1;
    } else if (!c->dedup_sets || set_id != c->last_set) {
        vkCmdBindDescriptorSets(c->cur_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipes[pipe_id].pl,
                                0, 1, &c->sets[set_id], 0, NULL);
        c->last_set = set_id;
    } else {
        c->ht.set_binds_skipped++;
    }
    if (pc && pc_bytes > 0) {
        vkCmdPushConstants(c->cur_cmd, c->pipes[pipe_id].pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes, pc);
    }
    VkQueryPool kp = VK_NULL_HANDLE;
    uint32_t kslot = 0;
    if (c->kprof_on) l0_kprof_emit_start(c, pipe_id, 0, &kp, &kslot);
    vkCmdDispatch(c->cur_cmd, gx, gy, gz);
    if (kp != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, kp, kslot * 2u + 1u);
    }
    if (c->kprof_on) c->kprof_dispatches++;
    if (c->ht_on) {
        uint64_t dt = l0_now_ns() - t0;
        if (c->cur_cmd == c->cmd_aux || c->cur_cmd == c->cmd_aux2) c->ht.aux_ns += dt; else c->ht.rec_ns += dt;
    }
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
    const uint64_t t0 = c->ht_on ? l0_now_ns() : 0;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    if (c->kprof_on) c->kprof_barriers++;
    if (c->ht_on) {
        uint64_t dt = l0_now_ns() - t0;
        if (c->cur_cmd == c->cmd_aux || c->cur_cmd == c->cmd_aux2) c->ht.aux_ns += dt; else c->ht.rec_ns += dt;
    }
}

void tf_vk_l0_barrier_ind(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || c->auto_flush_failed) return;
    const uint64_t t0 = c->ht_on ? l0_now_ns() : 0;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    if (c->kprof_on) c->kprof_barriers++;
    if (c->ht_on) {
        uint64_t dt = l0_now_ns() - t0;
        if (c->cur_cmd == c->cmd_aux || c->cur_cmd == c->cmd_aux2) c->ht.aux_ns += dt; else c->ht.rec_ns += dt;
    }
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
    const uint64_t t0 = c->ht_on ? l0_now_ns() : 0;
    if (pipe_id != c->last_pipe) {
        vkCmdBindPipeline(c->cur_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipes[pipe_id].pipe);
        c->last_pipe = pipe_id;
        c->last_set = -1;
    }
    if (!c->dedup_sets || set_id != c->last_set) {
        vkCmdBindDescriptorSets(c->cur_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipes[pipe_id].pl,
                                0, 1, &c->sets[set_id], 0, NULL);
        c->last_set = set_id;
    } else {
        c->ht.set_binds_skipped++;
    }
    if (pc && pc_bytes > 0) {
        vkCmdPushConstants(c->cur_cmd, c->pipes[pipe_id].pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes, pc);
    }
    VkQueryPool kp = VK_NULL_HANDLE;
    uint32_t kslot = 0;
    if (c->kprof_on) l0_kprof_emit_start(c, pipe_id, 1, &kp, &kslot);
    vkCmdDispatchIndirect(c->cur_cmd, c->bufs[ind_buf_id].buffer, (VkDeviceSize)ind_off);
    if (kp != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, kp, kslot * 2u + 1u);
    }
    if (c->kprof_on) c->kprof_dispatches++;
    if (c->ht_on) {
        uint64_t dt = l0_now_ns() - t0;
        if (c->cur_cmd == c->cmd_aux || c->cur_cmd == c->cmd_aux2) c->ht.aux_ns += dt; else c->ht.rec_ns += dt;
    }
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
    const uint64_t t0 = c->ht_on ? l0_now_ns() : 0;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    vkCmdPipelineBarrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    if (c->gpu_ts_on && c->gpu_ts_pool && c->gpu_ts_main_pending) {
        vkCmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->gpu_ts_pool, 1);
    }
    VkResult er = vkEndCommandBuffer(c->cmd);
    if (er != VK_SUCCESS) { fprintf(stderr, "VK_L0 vkEndCommandBuffer=%d\n", (int) er); return -1; }
    if (vkResetFences(c->device, 1, &c->fence) != VK_SUCCESS) return -1;
    const uint64_t t1 = c->ht_on ? l0_now_ns() : 0;
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &c->cmd,
    };
    VkResult sr = vkQueueSubmit(c->queue, 1, &si, c->fence);
    if (sr != VK_SUCCESS) { fprintf(stderr, "VK_L0 vkQueueSubmit=%d\n", (int) sr); return -1; }
    if (c->gpu_ts_on) c->gpu_ts_main_submit_ns = l0_now_ns();
    if (c->kprof_on) c->kprof_submits++;
    if (c->ht_on) {
        const uint64_t t2 = l0_now_ns();
        c->ht.end_ns += t1 - t0;
        c->ht.submit_ns += t2 - t1;
    }
    if (c->ht_on || c->gpu_ts_on) c->ht.submits++;
    return 0;
}

static uint64_t l0_gpu_ts_accum_interval(VkCtx *c, uint64_t raw_s, uint64_t raw_e) {
    const uint64_t mask = c->ts_mask;
    if (mask == 0ULL) return 0ULL;
    const uint64_t half = (mask >> 1) + 1ULL;
    const uint64_t s = raw_s & mask;
    const uint64_t e = raw_e & mask;
    const uint64_t dur_ticks = (e - s) & mask;
    if (dur_ticks == 0ULL) return 0ULL;
    if (dur_ticks >= half) {
        c->diag.ts_anomalies++;
        return 0ULL;
    }
    const double period = (double)c->ts_period;
    const uint64_t dur_ns = (uint64_t)((double)dur_ticks * period + 0.5);

    /* Exact interval-union GPU busy & inter-submit idle across all decode submits. */
    if (!c->gpu_ts_have_prev) {
        c->ht.gpu_busy_ns += dur_ns;
        c->gpu_ts_prev_end = e;
        c->gpu_ts_have_prev = 1;
    } else {
        const uint64_t gap_ticks = (s - c->gpu_ts_prev_end) & mask;
        if (gap_ticks < half) {
            /* Disjoint: s >= prev_end */
            c->ht.gpu_idle_all_ns += (uint64_t)((double)gap_ticks * period + 0.5);
            c->ht.gpu_busy_ns += dur_ns;
            c->gpu_ts_prev_end = e;
        } else {
            /* Overlapping on GPU clock: s < prev_end, idle = 0 */
            const uint64_t ext_ticks = (e - c->gpu_ts_prev_end) & mask;
            if (ext_ticks > 0ULL && ext_ticks < half) {
                c->ht.gpu_busy_ns += (uint64_t)((double)ext_ticks * period + 0.5);
                c->gpu_ts_prev_end = e;
            }
        }
    }

    /* Within-step inter-submit idle gap (reset at each decode step boundary -> exact ceiling for chaining). */
    if (!c->gpu_ts_have_step_prev) {
        c->gpu_ts_step_prev_end = e;
        c->gpu_ts_have_step_prev = 1;
    } else {
        const uint64_t sgap_ticks = (s - c->gpu_ts_step_prev_end) & mask;
        if (sgap_ticks < half) {
            c->ht.gpu_idle_step_ns += (uint64_t)((double)sgap_ticks * period + 0.5);
            c->gpu_ts_step_prev_end = e;
        } else {
            const uint64_t sext_ticks = (e - c->gpu_ts_step_prev_end) & mask;
            if (sext_ticks > 0ULL && sext_ticks < half) {
                c->gpu_ts_step_prev_end = e;
            }
        }
    }
    c->ht.gpu_submits_timed++;
    return dur_ns;
}

static void l0_kprof_harvest_pool(VkCtx *c, VkQueryPool pool, uint32_t count,
                                  const uint32_t *pipes, const uint8_t *is_ind, uint64_t *raw) {
    if (!c || !c->kprof_on || !pool || count == 0) return;
    if (vkGetQueryPoolResults(c->device, pool, 0, count * 2u,
                              (size_t)count * 2u * sizeof(uint64_t), raw, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) {
        return;
    }
    const uint64_t mask = c->ts_mask;
    const uint64_t half = (mask >> 1) + 1ULL;
    const double period = (double)c->ts_period;
    uint64_t first_t0 = raw[0] & mask;
    uint64_t last_t1 = raw[1] & mask;
    for (uint32_t i = 0; i < count; ++i) {
        uint64_t t0 = raw[i * 2u] & mask;
        uint64_t t1 = raw[i * 2u + 1u] & mask;
        uint64_t dt = (t1 - t0) & mask;
        if (dt >= half) dt = 0ULL;
        if (((first_t0 - t0) & mask) < half && t0 != first_t0) first_t0 = t0;
        if (((t1 - last_t1) & mask) < half) last_t1 = t1;
        uint32_t p = pipes[i];
        if (p < MAX_PIPES) {
            c->kprof_pipe_ns[p] += (double)dt * period;
            c->kprof_pipe_disp[p]++;
            if (is_ind[i]) c->kprof_pipe_ind[p]++;
        }
    }
    uint64_t span = (last_t1 - first_t0) & mask;
    if (span < half) c->kprof_submit_ns += (double)span * period;
}

static void l0_post_wait_harvest(VkCtx *c, uint64_t wait_start_ns, uint64_t wait_wall_ns) {
    if (!c) return;
    if (c->gpu_ts_on && c->gpu_ts_pool) {
        uint64_t aux_spill_ns = 0ULL;
        if (c->gpu_ts_aux_pending) {
            c->gpu_ts_aux_pending = 0;
            uint64_t q[2] = {0, 0};
            if (vkGetQueryPoolResults(c->device, c->gpu_ts_pool, 2, 2, sizeof(q), q, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                uint64_t d_aux = l0_gpu_ts_accum_interval(c, q[0], q[1]);
                c->ht.gpu_aux_busy_ns += d_aux;
                uint64_t elapsed = (wait_start_ns > c->gpu_ts_aux_submit_ns) ? (wait_start_ns - c->gpu_ts_aux_submit_ns) : 0ULL;
                if (d_aux > elapsed) aux_spill_ns += (d_aux - elapsed);
            }
        }
        if (c->gpu_ts_aux2_pending) {
            c->gpu_ts_aux2_pending = 0;
            uint64_t q[2] = {0, 0};
            if (vkGetQueryPoolResults(c->device, c->gpu_ts_pool, 4, 2, sizeof(q), q, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                uint64_t d_aux2 = l0_gpu_ts_accum_interval(c, q[0], q[1]);
                c->ht.gpu_aux2_busy_ns += d_aux2;
                uint64_t elapsed = (wait_start_ns > c->gpu_ts_aux2_submit_ns) ? (wait_start_ns - c->gpu_ts_aux2_submit_ns) : 0ULL;
                if (d_aux2 > elapsed) aux_spill_ns += (d_aux2 - elapsed);
            }
        }
        if (c->gpu_ts_main_pending) {
            c->gpu_ts_main_pending = 0;
            uint64_t q[2] = {0, 0};
            if (vkGetQueryPoolResults(c->device, c->gpu_ts_pool, 0, 2, sizeof(q), q, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                uint64_t d_main = l0_gpu_ts_accum_interval(c, q[0], q[1]);
                c->ht.gpu_main_busy_ns += d_main;
                c->diag.step_main_gpu_ns += d_main;
                uint64_t since_sub = (wait_start_ns > c->gpu_ts_main_submit_ns) ? (wait_start_ns - c->gpu_ts_main_submit_ns) : 0ULL;
                if (d_main > (wait_wall_ns + since_sub + 5000000ULL) * 2ULL) {
                    c->diag.ts_anomalies++;
                }
                uint64_t active_in_wait = d_main + aux_spill_ns;
                if (wait_wall_ns > active_in_wait) {
                    c->ht.gpu_wait_oh_ns += (wait_wall_ns - active_in_wait);
                }
            }
        }
    }
    if (c->kprof_on) {
        if (c->kprof_aux_pending && c->kprof_aux_count > 0) {
            uint32_t na = c->kprof_aux_count;
            c->kprof_aux_count = 0;
            c->kprof_aux_pending = 0;
            l0_kprof_harvest_pool(c, c->kprof_aux_pool, na, c->kprof_aux_pipes, c->kprof_aux_is_ind, c->kprof_aux_raw);
        }
        if (c->kprof_aux2_pending && c->kprof_aux2_count > 0) {
            uint32_t na2 = c->kprof_aux2_count;
            c->kprof_aux2_count = 0;
            c->kprof_aux2_pending = 0;
            l0_kprof_harvest_pool(c, c->kprof_aux2_pool, na2, c->kprof_aux2_pipes, c->kprof_aux2_is_ind, c->kprof_aux2_raw);
        }
        if (c->kprof_count > 0) {
            uint32_t n = c->kprof_count;
            c->kprof_count = 0;
            l0_kprof_harvest_pool(c, c->kprof_pool, n, c->kprof_pipes, c->kprof_is_ind, c->kprof_raw);
        }
    }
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
    const int need_wall = (c->ht_on || c->gpu_ts_on);
    const uint64_t t_w0 = need_wall ? l0_now_ns() : 0;
    uint64_t spin = fence_spin_ns();
    if (spin > 0) {
        uint64_t t0 = mono_ns();
        for (int it = 0; ; ++it) {
            VkResult sr = vkGetFenceStatus(c->device, c->fence);
            if (sr == VK_SUCCESS) {
                const uint64_t w_ns = need_wall ? (l0_now_ns() - t_w0) : 0;
                if (c->ht_on) c->ht.wait_ns += w_ns;
                l0_post_wait_harvest(c, t_w0, w_ns);
                return 0;
            }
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
    const uint64_t w_ns = need_wall ? (l0_now_ns() - t_w0) : 0;
    if (c->ht_on) c->ht.wait_ns += w_ns;
    l0_post_wait_harvest(c, t_w0, w_ns);
    return 0;
}

int tf_vk_l0_submit_wait(void *opaque) {
    if (tf_vk_l0_submit_async(opaque) != 0) return -1;
    return tf_vk_l0_wait(opaque);
}

static inline uint32_t l0_slot_ts_base(uint32_t slot) {
    return (slot & 1u) == 0u ? 0u : 6u;
}

int tf_vk_l0_begin_slot(void *opaque, uint32_t slot) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return -1;
    const uint32_t s = slot & 1u;
    if (c->slot_state[s] == 3u) {
        c->diag.slot_race_guards++;
        if (tf_vk_l0_wait_slot(opaque, s) != 0) return -1;
    } else if (c->slot_harvest_pending[s]) {
        tf_vk_l0_harvest_slot(opaque, s);
    }
    const uint64_t t0 = c->ht_on ? l0_now_ns() : 0;
    c->cur_cmd = c->cmd_ring[s];
    c->slot_in_record = 1;
    c->slot_state[s] = 1u;
    if (vkResetCommandBuffer(c->cur_cmd, 0) != VK_SUCCESS) {
        c->cur_cmd = c->cmd;
        c->slot_in_record = 0;
        c->slot_state[s] = 0u;
        return -1;
    }
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkBeginCommandBuffer(c->cur_cmd, &bi) != VK_SUCCESS) {
        c->cur_cmd = c->cmd;
        c->slot_in_record = 0;
        c->slot_state[s] = 0u;
        return -1;
    }
    c->n_disp = 0;
    c->last_pipe = UINT32_MAX;
    c->last_set = -1;
    c->auto_flush_failed = 0;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    if (c->gpu_ts_on && c->gpu_ts_pool) {
        const uint32_t qbase = l0_slot_ts_base(s);
        vkCmdResetQueryPool(c->cur_cmd, c->gpu_ts_pool, qbase, 2);
        vkCmdWriteTimestamp(c->cur_cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->gpu_ts_pool, qbase);
        c->gpu_ts_slot_has[s] = 1;
    } else {
        c->gpu_ts_slot_has[s] = 0;
    }
    if (c->kprof_on && c->kprof_pool) {
        c->kprof_count = 0;
        vkCmdResetQueryPool(c->cur_cmd, c->kprof_pool, 0, c->kprof_cap * 2u);
    }
    if (c->ht_on) c->ht.begin_ns += l0_now_ns() - t0;
    return 0;
}

int tf_vk_l0_end_slot(void *opaque, uint32_t slot) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return -1;
    const uint32_t s = slot & 1u;
    const uint64_t t0 = c->ht_on ? l0_now_ns() : 0;
    VkCommandBuffer cb = c->cmd_ring[s];
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    if (c->gpu_ts_on && c->gpu_ts_pool && c->gpu_ts_slot_has[s]) {
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->gpu_ts_pool, l0_slot_ts_base(s) + 1u);
    }
    VkResult er = vkEndCommandBuffer(cb);
    c->cur_cmd = c->cmd;
    c->slot_in_record = 0;
    c->last_pipe = UINT32_MAX;
    c->last_set = -1;
    if (c->ht_on) c->ht.end_ns += l0_now_ns() - t0;
    if (er != VK_SUCCESS) {
        c->slot_state[s] = 0u;
        fprintf(stderr, "VK_L0 slot=%u vkEndCommandBuffer=%d\n", s, (int)er);
        return -1;
    }
    c->slot_state[s] = 2u;
    return 0;
}

void tf_vk_l0_discard_slot(void *opaque, uint32_t slot) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return;
    const uint32_t s = slot & 1u;
    if (c->slot_state[s] == 3u) {
        c->diag.slot_race_guards++;
        (void)tf_vk_l0_wait_slot(opaque, s);
    }
    c->slot_state[s] = 0u;
    c->slot_harvest_pending[s] = 0u;
    c->gpu_ts_slot_has[s] = 0;
    c->gpu_ts_slot_pending[s] = 0;
    c->cur_cmd = c->cmd;
    c->slot_in_record = 0;
    c->last_pipe = UINT32_MAX;
    c->last_set = -1;
}

int tf_vk_l0_submit_slot_async(void *opaque, uint32_t slot) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return -1;
    const uint32_t s = slot & 1u;
    if (c->auto_flush_failed) { c->auto_flush_failed = 0; return -1; }
    if (c->slot_state[s] == 3u) {
        c->diag.slot_race_guards++;
        if (tf_vk_l0_wait_slot(opaque, s) != 0) return -1;
    }
    const uint64_t t0 = c->ht_on ? l0_now_ns() : 0;
    if (vkResetFences(c->device, 1, &c->fence_ring[s]) != VK_SUCCESS) return -1;
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &c->cmd_ring[s],
    };
    VkResult sr = vkQueueSubmit(c->queue, 1, &si, c->fence_ring[s]);
    if (sr != VK_SUCCESS) {
        c->slot_state[s] = 0u;
        fprintf(stderr, "VK_L0 slot=%u vkQueueSubmit=%d\n", s, (int)sr);
        return -1;
    }
    c->slot_state[s] = 3u;
    c->gpu_ts_slot_pending[s] = c->gpu_ts_slot_has[s];
    c->gpu_ts_slot_has[s] = 0;
    if (c->gpu_ts_on) c->gpu_ts_slot_submit_ns[s] = l0_now_ns();
    if (c->kprof_on) c->kprof_submits++;
    if (c->ht_on) c->ht.submit_ns += l0_now_ns() - t0;
    if (c->ht_on || c->gpu_ts_on) c->ht.submits++;
    return 0;
}

static void l0_post_wait_harvest_slot(VkCtx *c, uint32_t s, uint64_t wait_start_ns, uint64_t wait_wall_ns) {
    if (!c) return;
    if (c->gpu_ts_on && c->gpu_ts_pool && c->gpu_ts_slot_pending[s]) {
        c->gpu_ts_slot_pending[s] = 0;
        const uint32_t qbase = l0_slot_ts_base(s);
        uint64_t q[2] = {0, 0};
        if (vkGetQueryPoolResults(c->device, c->gpu_ts_pool, qbase, 2, sizeof(q), q, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
            uint64_t d_main = l0_gpu_ts_accum_interval(c, q[0], q[1]);
            c->ht.gpu_main_busy_ns += d_main;
            c->diag.step_main_gpu_ns += d_main;
            uint64_t since_sub = (wait_start_ns > c->gpu_ts_slot_submit_ns[s]) ? (wait_start_ns - c->gpu_ts_slot_submit_ns[s]) : 0ULL;
            if (d_main > (wait_wall_ns + since_sub + 5000000ULL) * 2ULL) {
                c->diag.ts_anomalies++;
            }
            uint64_t rem_gpu = (d_main > since_sub) ? (d_main - since_sub) : 0ULL;
            if (wait_wall_ns > rem_gpu) {
                c->ht.gpu_wait_oh_ns += (wait_wall_ns - rem_gpu);
            }
        }
    }
    if (c->kprof_on && c->kprof_count > 0) {
        uint32_t n = c->kprof_count;
        c->kprof_count = 0;
        l0_kprof_harvest_pool(c, c->kprof_pool, n, c->kprof_pipes, c->kprof_is_ind, c->kprof_raw);
    }
}

int tf_vk_l0_wait_slot_no_harvest(void *opaque, uint32_t slot) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return -1;
    const uint32_t s = slot & 1u;
    const int need_wall = (c->ht_on || c->gpu_ts_on);
    const uint64_t t_w0 = need_wall ? l0_now_ns() : 0;
    uint64_t spin = fence_spin_ns();
    if (spin > 0) {
        uint64_t t0 = mono_ns();
        for (int it = 0; ; ++it) {
            VkResult sr = vkGetFenceStatus(c->device, c->fence_ring[s]);
            if (sr == VK_SUCCESS) {
                const uint64_t w_ns = need_wall ? (l0_now_ns() - t_w0) : 0;
                if (c->ht_on) c->ht.wait_ns += w_ns;
                c->slot_state[s] = 0u;
                c->slot_wait_start_ns[s] = t_w0;
                c->slot_wait_wall_ns[s] = w_ns;
                c->slot_harvest_pending[s] = 1u;
                return 0;
            }
            if (sr != VK_NOT_READY) {
                c->slot_state[s] = 0u;
                fprintf(stderr, "VK_L0 slot=%u vkGetFenceStatus=%d\n", s, (int)sr);
                return -1;
            }
            if ((it & 7) == 7) {
                if (mono_ns() - t0 >= spin) break;
                sched_yield();
            }
        }
    }
    VkResult wr = vkWaitForFences(c->device, 1, &c->fence_ring[s], VK_TRUE, 10000000000ull);
    c->slot_state[s] = 0u;
    if (wr != VK_SUCCESS) {
        fprintf(stderr, "VK_L0 slot=%u vkWaitForFences=%d\n", s, (int)wr);
        return -1;
    }
    const uint64_t w_ns = need_wall ? (l0_now_ns() - t_w0) : 0;
    if (c->ht_on) c->ht.wait_ns += w_ns;
    c->slot_wait_start_ns[s] = t_w0;
    c->slot_wait_wall_ns[s] = w_ns;
    c->slot_harvest_pending[s] = 1u;
    return 0;
}

void tf_vk_l0_harvest_slot(void *opaque, uint32_t slot) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return;
    const uint32_t s = slot & 1u;
    if (!c->slot_harvest_pending[s]) return;
    c->slot_harvest_pending[s] = 0u;
    l0_post_wait_harvest_slot(c, s, c->slot_wait_start_ns[s], c->slot_wait_wall_ns[s]);
}

int tf_vk_l0_wait_slot(void *opaque, uint32_t slot) {
    if (tf_vk_l0_wait_slot_no_harvest(opaque, slot) != 0) return -1;
    tf_vk_l0_harvest_slot(opaque, slot);
    return 0;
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

int tf_vk_l0_host_timing_enabled(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    return c ? c->ht_on : 0;
}

void tf_vk_l0_host_timing_reset(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return;
    memset(&c->ht, 0, sizeof(c->ht));
    memset(&c->diag, 0, sizeof(c->diag));
    c->in_decode_phase = 1;
    c->gpu_ts_have_prev = 0;
    c->gpu_ts_have_step_prev = 0;
}

void tf_vk_l0_host_timing_get(void *opaque, TfVkHostTiming *out) {
    VkCtx *c = (VkCtx *)opaque;
    if (!out) return;
    if (!c) { memset(out, 0, sizeof(*out)); return; }
    *out = c->ht;
}

void tf_vk_l0_diag_get(void *opaque, TfVkDiag *out) {
    VkCtx *c = (VkCtx *)opaque;
    if (!out) return;
    if (!c) { memset(out, 0, sizeof(*out)); return; }
    *out = c->diag;
}

void tf_vk_l0_diag_mark_decode(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return;
    memset(&c->diag, 0, sizeof(c->diag));
    c->in_decode_phase = 1;
}

int tf_vk_l0_gpu_timing_enabled(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    return c ? c->gpu_ts_on : 0;
}

void tf_vk_l0_gpu_timing_step_mark(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return;
    c->gpu_ts_have_step_prev = 0;
    c->diag.step_main_gpu_ns = 0ULL;
}

int tf_vk_l0_kprof_enabled(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    return c ? c->kprof_on : 0;
}

void tf_vk_l0_kprof_set_names(void *opaque, const char *const *names, uint32_t count) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || !names) return;
    if (count > MAX_PIPES) count = MAX_PIPES;
    for (uint32_t i = 0; i < count; ++i) c->kprof_names[i] = names[i];
}

void tf_vk_l0_kprof_reset(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c) return;
    memset(c->kprof_pipe_ns, 0, sizeof(c->kprof_pipe_ns));
    memset(c->kprof_pipe_disp, 0, sizeof(c->kprof_pipe_disp));
    memset(c->kprof_pipe_ind, 0, sizeof(c->kprof_pipe_ind));
    c->kprof_submit_ns = 0.0;
    c->kprof_submits = 0;
    c->kprof_barriers = 0;
    c->kprof_dispatches = 0;
    c->kprof_dropped = 0;
}

void tf_vk_l0_kprof_dump(void *opaque, const char *tag, uint64_t units) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || !c->kprof_on) return;
    const double denom = (units > 0) ? (double)units : 1.0;
    double sum_ns = 0.0;
    uint32_t order[MAX_PIPES];
    uint32_t n_act = 0;
    for (uint32_t p = 0; p < MAX_PIPES; ++p) {
        if (c->kprof_pipe_disp[p] > 0) {
            sum_ns += c->kprof_pipe_ns[p];
            order[n_act++] = p;
        }
    }
    for (uint32_t i = 1; i < n_act; ++i) {
        uint32_t key = order[i];
        uint32_t j = i;
        while (j > 0 && c->kprof_pipe_ns[order[j - 1]] < c->kprof_pipe_ns[key]) {
            order[j] = order[j - 1];
            --j;
        }
        order[j] = key;
    }
    const double sum_ms = sum_ns / 1e6;
    const double span_ms = c->kprof_submit_ns / 1e6;
    const double gbusy_ms = (double)c->ht.gpu_busy_ns / 1e6;
    const double gidle_step_ms = (double)c->ht.gpu_idle_step_ns / 1e6;
    const double gidle_all_ms = (double)c->ht.gpu_idle_all_ns / 1e6;
    const double gwoh_ms = (double)c->ht.gpu_wait_oh_ns / 1e6;
    FILE *out_f = c->kprof_out ? c->kprof_out : stderr;
    fprintf(out_f,
            "VK_KPROF_SUMMARY tag=%s mode=%d units=%llu submits=%llu submits_per_unit=%.2f "
            "dispatches=%llu disp_per_unit=%.1f barriers=%llu bar_per_unit=%.1f "
            "kernel_sum_ms=%.2f kernel_ms_per_unit=%.3f submit_span_ms=%.2f span_ms_per_unit=%.3f "
            "gpu_busy_ms=%.2f gpu_busy_per_unit=%.3f gpu_idle_step_ms=%.2f gpu_idle_step_per_unit=%.3f "
            "gpu_idle_all_ms=%.2f gpu_wait_oh_ms=%.2f dropped=%llu\n",
            tag ? tag : "run", c->kprof_serialize ? 2 : 1,
            (unsigned long long)units,
            (unsigned long long)c->kprof_submits, (double)c->kprof_submits / denom,
            (unsigned long long)c->kprof_dispatches, (double)c->kprof_dispatches / denom,
            (unsigned long long)c->kprof_barriers, (double)c->kprof_barriers / denom,
            sum_ms, sum_ms / denom, span_ms, span_ms / denom,
            gbusy_ms, gbusy_ms / denom, gidle_step_ms, gidle_step_ms / denom,
            gidle_all_ms, gwoh_ms,
            (unsigned long long)c->kprof_dropped);
    for (uint32_t i = 0; i < n_act; ++i) {
        uint32_t p = order[i];
        double ms = c->kprof_pipe_ns[p] / 1e6;
        double pct = (sum_ns > 0.0) ? (100.0 * c->kprof_pipe_ns[p] / sum_ns) : 0.0;
        const char *nm = (c->kprof_names[p] && c->kprof_names[p][0]) ? c->kprof_names[p] : "PIPE";
        fprintf(out_f,
                "VK_KPROF_KERNEL tag=%s pipe=%u name=%s disp=%llu ind=%llu disp_per_unit=%.2f "
                "total_ms=%.3f ms_per_unit=%.4f us_per_disp=%.1f pct=%.2f\n",
                tag ? tag : "run", p, nm,
                (unsigned long long)c->kprof_pipe_disp[p],
                (unsigned long long)c->kprof_pipe_ind[p],
                (double)c->kprof_pipe_disp[p] / denom,
                ms, ms / denom,
                (c->kprof_pipe_disp[p] > 0) ? (c->kprof_pipe_ns[p] / 1e3 / (double)c->kprof_pipe_disp[p]) : 0.0,
                pct);
    }
    if (c->kprof_out) fflush(c->kprof_out);
    tf_vk_l0_kprof_reset(opaque);
}

/* CPU topology probe for optional Big/Prime core pinning (TF_VK_PIN_BIG_CORE=1) and core telemetry. */
#define L0_MAX_CPUS 64
typedef struct {
    int inited;
    uint32_t ncpus;
    uint32_t max_khz;
    uint32_t khz[L0_MAX_CPUS];
    uint64_t prime_mask;
    uint64_t other_mask;
} L0CpuTopo;

static pthread_once_t g_cpu_topo_once = PTHREAD_ONCE_INIT;
static L0CpuTopo g_cpu_topo;

static void l0_probe_cpu_topo(void) {
    long n = sysconf(_SC_NPROCESSORS_CONF);
    uint32_t nc = (n > 0 && n <= L0_MAX_CPUS) ? (uint32_t)n : 8u;
    g_cpu_topo.ncpus = nc;
    uint32_t top_khz = 0;
    for (uint32_t i = 0; i < nc; ++i) {
        char p[128];
        snprintf(p, sizeof(p), "/sys/devices/system/cpu/cpu%u/cpufreq/cpuinfo_max_freq", i);
        FILE *f = fopen(p, "r");
        if (f) {
            unsigned long v = 0;
            if (fscanf(f, "%lu", &v) == 1 && v > 0 && v <= UINT32_MAX) {
                g_cpu_topo.khz[i] = (uint32_t)v;
                if ((uint32_t)v > top_khz) top_khz = (uint32_t)v;
            }
            fclose(f);
        }
    }
    g_cpu_topo.max_khz = top_khz;
    uint64_t pmask = 0, omask = 0;
    if (top_khz > 0) {
        /* Prime/Big tier: within 95% of highest max_freq (captures e.g. 2x Oryon Prime cores on S26). */
        uint32_t thresh = (top_khz * 95u) / 100u;
        for (uint32_t i = 0; i < nc; ++i) {
            if (g_cpu_topo.khz[i] >= thresh) pmask |= (1ULL << i);
            else omask |= (1ULL << i);
        }
    }
    if (pmask == 0) {
        /* Fallback when cpufreq sysfs is unreadable: top 2 CPUs on >=4-core mobile SoCs. */
        uint32_t start = (nc >= 4) ? (nc - 2) : 0;
        for (uint32_t i = start; i < nc; ++i) pmask |= (1ULL << i);
        for (uint32_t i = 0; i < start; ++i) omask |= (1ULL << i);
    }
    if (omask == 0) omask = pmask;
    g_cpu_topo.prime_mask = pmask;
    g_cpu_topo.other_mask = omask;
    g_cpu_topo.inited = 1;
}

int tf_vk_pin_big_core(int role) {
    pthread_once(&g_cpu_topo_once, l0_probe_cpu_topo);
    uint64_t mask = 0;
    const char *env_mask = (role == 1) ? getenv("TF_VK_PIN_CPU_MASK") : NULL;
    if (env_mask && env_mask[0] != '\0') {
        mask = (uint64_t)strtoull(env_mask, NULL, 0);
    }
    if (mask == 0) {
        mask = (role == 1) ? g_cpu_topo.prime_mask : g_cpu_topo.other_mask;
    }
    if (mask == 0) return -1;
    cpu_set_t set;
    CPU_ZERO(&set);
    int n_set = 0;
    for (uint32_t i = 0; i < g_cpu_topo.ncpus && i < CPU_SETSIZE; ++i) {
        if (mask & (1ULL << i)) {
            CPU_SET((int)i, &set);
            n_set++;
        }
    }
    if (n_set == 0) return -1;
    int rc = sched_setaffinity(0, sizeof(set), &set);
    if (rc == 0 && role == 1) {
        fprintf(stderr, "VK_PIN_BIG_CORE role=main mask=0x%llx ncpus=%u max_khz=%u\n",
                (unsigned long long)mask, g_cpu_topo.ncpus, g_cpu_topo.max_khz);
    }
    return rc == 0 ? n_set : -1;
}

int tf_vk_cpu_tier_sample(int *out_cpu, int *out_is_prime) {
    pthread_once(&g_cpu_topo_once, l0_probe_cpu_topo);
    int cpu = sched_getcpu();
    if (out_cpu) *out_cpu = cpu;
    int is_prime = 0;
    if (cpu >= 0 && (uint32_t)cpu < L0_MAX_CPUS) {
        is_prime = ((g_cpu_topo.prime_mask & (1ULL << (uint32_t)cpu)) != 0) ? 1 : 0;
    }
    if (out_is_prime) *out_is_prime = is_prime;
    return cpu;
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

uint32_t tf_vk_gpu_cur_khz(void) {
    static const char *const paths[] = {
        "/sys/class/kgsl/kgsl-3d0/devfreq/cur_freq",
        "/sys/class/kgsl/kgsl-3d0/gpuclk",
    };
    for (size_t i = 0; i < sizeof(paths) / sizeof(paths[0]); ++i) {
        FILE *f = fopen(paths[i], "r");
        if (!f) continue;
        unsigned long long v = 0;
        int ok = (fscanf(f, "%llu", &v) == 1);
        fclose(f);
        if (ok && v > 0ULL) {
            if (v > 10000000ULL) v /= 1000ULL; /* Hz -> kHz */
            return (v > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : (uint32_t)v;
        }
    }
    return 0u;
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
