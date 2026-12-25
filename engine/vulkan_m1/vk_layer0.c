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

static void *l0_pipe_worker(void *arg) {
    PipeCompileWorker *w = (PipeCompileWorker *)arg;
    for (;;) {
        uint32_t idx = __sync_fetch_and_add(w->next_idx, 1u);
        if (idx >= w->pipe_count) break;
        VkResult r = vkCreateComputePipelines(w->device, w->cache, 1, &w->cpcis[idx], NULL, &w->out_pipes[idx]);
        if (r != VK_SUCCESS && w->fail_res == VK_SUCCESS) {
            w->fail_res = r;
        }
    }
    return NULL;
}

#define MAX_BUFS 4096
#define MAX_SETS 8192
#define MAX_PIPES 128
#define MAX_SLABS 64
#define SLAB_BYTES (256ull * 1024ull * 1024ull)

typedef struct {
    VkDeviceMemory memory;
    uint8_t *mapped;
    VkDeviceSize size;
    VkDeviceSize used;
    uint32_t mem_type;
} VkSlab;

typedef struct {
    VkBuffer buffer;
    VkDeviceMemory memory; // non-null only for dedicated (> SLAB_BYTES) allocations
    void *mapped;
    VkDeviceSize size;
} VkBuf;

typedef struct {
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkPipeline pipe;
    uint32_t bindings;
    uint32_t pc_bytes;
} VkPipe;

typedef struct {
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice device;
    VkQueue queue;
    uint32_t family;
    VkPhysicalDeviceMemoryProperties mem_props;
    VkCommandPool cmd_pool;
    VkCommandPool tl_cmd_pool;
    VkCommandBuffer cmd;
    VkCommandBuffer cmd_aux;
    VkCommandBuffer cur_cmd;
    VkCommandBuffer static_cmds[42];
    VkCommandBuffer tl_cmds[TF_VK_MAX_TL_BATCHES];
    VkFence fence;
    VkSemaphore tl_cpu_sem;
    VkSemaphore tl_gpu_sem;
    uint64_t tl_cpu_seq;
    uint64_t tl_gpu_seq;
    uint64_t tl_wait_delta[TF_VK_MAX_TL_BATCHES];
    uint64_t tl_sig_delta[TF_VK_MAX_TL_BATCHES];
    uint32_t tl_windows_done;
    int has_timeline;
    int tl_ready;
    int tl_probed;
    int tl_recording;
    VkQueryPool qpool;
    float ts_period;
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
    uint64_t total_dispatches;
    uint64_t total_barriers;
    uint64_t total_submits;
    /* Per-kernel GPU profiler (TF_VK_KERNEL_PROF=1 non-invasive, =2 serialized). */
    int kprof_on;
    int kprof_serialize;
    VkQueryPool kprof_pool;
    VkQueryPool kprof_aux_pool;
    uint32_t kprof_cap;
    uint32_t kprof_aux_cap;
    uint32_t kprof_count;
    uint32_t kprof_aux_count;
    int kprof_aux_pending;
    uint32_t *kprof_pipes;
    uint32_t *kprof_aux_pipes;
    uint8_t *kprof_is_ind;
    uint8_t *kprof_aux_is_ind;
    uint64_t *kprof_raw;
    uint64_t *kprof_aux_raw;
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
        for (uint32_t i = 0; i < c->buf_count; ++i) drop_buf(c, &c->bufs[i]);
        for (uint32_t i = 0; i < c->slab_count; ++i) {
            if (c->slabs[i].mapped) vkUnmapMemory(c->device, c->slabs[i].memory);
            if (c->slabs[i].memory) vkFreeMemory(c->device, c->slabs[i].memory, NULL);
        }
        if (c->kprof_aux_pool) vkDestroyQueryPool(c->device, c->kprof_aux_pool, NULL);
        if (c->kprof_pool) vkDestroyQueryPool(c->device, c->kprof_pool, NULL);
        if (c->qpool) vkDestroyQueryPool(c->device, c->qpool, NULL);
        if (c->tl_gpu_sem) vkDestroySemaphore(c->device, c->tl_gpu_sem, NULL);
        if (c->tl_cpu_sem) vkDestroySemaphore(c->device, c->tl_cpu_sem, NULL);
        if (c->tl_cmd_pool) vkDestroyCommandPool(c->device, c->tl_cmd_pool, NULL);
        if (c->fence) vkDestroyFence(c->device, c->fence, NULL);
        if (c->cmd_pool) vkDestroyCommandPool(c->device, c->cmd_pool, NULL);
        if (c->desc_pool) vkDestroyDescriptorPool(c->device, c->desc_pool, NULL);
        for (uint32_t i = 0; i < c->pipe_count; ++i) {
            if (c->pipes[i].pipe) vkDestroyPipeline(c->device, c->pipes[i].pipe, NULL);
            if (c->pipes[i].pl) vkDestroyPipelineLayout(c->device, c->pipes[i].pl, NULL);
            if (c->pipes[i].dsl) vkDestroyDescriptorSetLayout(c->device, c->pipes[i].dsl, NULL);
        }
        vkDestroyDevice(c->device, NULL);
    }
    free(c->kprof_pipes);
    free(c->kprof_aux_pipes);
    free(c->kprof_is_ind);
    free(c->kprof_aux_is_ind);
    free(c->kprof_raw);
    free(c->kprof_aux_raw);
    if (c->kprof_out) fclose(c->kprof_out);
    if (c->instance) vkDestroyInstance(c->instance, NULL);
    free(c);
}

#define CHECK(expr) do { VkResult _r = (expr); if (_r != VK_SUCCESS) { \
    fprintf(stderr, "VK_L0_ERR line=%d res=%d\n", __LINE__, (int)_r); goto fail; } } while (0)

void *tf_vk_l0_open(const TfVkSpv *pipes, uint32_t pipe_count) {
    if (!pipes || pipe_count == 0 || pipe_count > MAX_PIPES) return NULL;
    VkCtx *c = (VkCtx *)calloc(1, sizeof(VkCtx));
    if (!c) return NULL;

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "TensorFold Fold8 Vulkan M1",
        .apiVersion = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    CHECK(vkCreateInstance(&ici, NULL, &c->instance));

    uint32_t ndev = 0;
    CHECK(vkEnumeratePhysicalDevices(c->instance, &ndev, NULL));
    if (ndev == 0) goto fail;
    VkPhysicalDevice devs[16];
    if (ndev > 16) ndev = 16;
    CHECK(vkEnumeratePhysicalDevices(c->instance, &ndev, devs));
    c->phys = devs[0];

    VkPhysicalDeviceSubgroupProperties sg = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES };
    VkPhysicalDeviceProperties2 props2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &sg };
    vkGetPhysicalDeviceProperties2(c->phys, &props2);

    VkPhysicalDeviceVulkan12Features f12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    VkPhysicalDeviceVulkan11Features f11 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12 };
    VkPhysicalDeviceFeatures2 f2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11 };
    vkGetPhysicalDeviceFeatures2(c->phys, &f2);
    vkGetPhysicalDeviceMemoryProperties(c->phys, &c->mem_props);

    c->ts_period = props2.properties.limits.timestampPeriod;
    fprintf(stderr, "VK_CAPS device=\"%s\" api=%u.%u.%u subgroup=%u sg_ops=0x%x "
            "s8=%u s16=%u f16=%u i8=%u bda=%u timeline=%u max_ssbo=%u max_shm=%u\n",
            props2.properties.deviceName,
            VK_VERSION_MAJOR(props2.properties.apiVersion),
            VK_VERSION_MINOR(props2.properties.apiVersion),
            VK_VERSION_PATCH(props2.properties.apiVersion),
            sg.subgroupSize, sg.supportedOperations,
            f12.storageBuffer8BitAccess, f11.storageBuffer16BitAccess,
            f12.shaderFloat16, f12.shaderInt8,
            f12.bufferDeviceAddress, f12.timelineSemaphore,
            props2.properties.limits.maxStorageBufferRange,
            props2.properties.limits.maxComputeSharedMemorySize);
    for (uint32_t i = 0; i < c->mem_props.memoryHeapCount; ++i) {
        fprintf(stderr, "VK_HEAP idx=%u mb=%.1f flags=0x%x\n",
                i, (double)c->mem_props.memoryHeaps[i].size / (1024.0 * 1024.0),
                c->mem_props.memoryHeaps[i].flags);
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

    VkPhysicalDeviceVulkan12Features en12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .storageBuffer8BitAccess = f12.storageBuffer8BitAccess,
        .uniformAndStorageBuffer8BitAccess = f12.uniformAndStorageBuffer8BitAccess,
        .shaderInt8 = f12.shaderInt8,
        .shaderFloat16 = f12.shaderFloat16,
        .timelineSemaphore = f12.timelineSemaphore,
        .bufferDeviceAddress = f12.bufferDeviceAddress,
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
    const char *dev_exts[1];
    uint32_t dev_ext_count = 0;
    if (has_fb_ext) dev_exts[dev_ext_count++] = VK_EXT_PIPELINE_CREATION_FEEDBACK_EXTENSION_NAME;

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

    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, MAX_SETS * 12 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = MAX_SETS,
        .poolSizeCount = 1,
        .pPoolSizes = &dps,
    };
    CHECK(vkCreateDescriptorPool(c->device, &dpci, NULL, &c->desc_pool));

    /* Pipeline creation: timed, feedback-instrumented, persisted via VkPipelineCache, and parallelized on cold launch. */
    const uint64_t t_pipe0 = l0_now_ns();
    const char *cache_dir = getenv("TF_VK_PIPELINE_CACHE_DIR");
    const char *cache_toggle = getenv("TF_VK_PIPELINE_CACHE");
    const int cache_persist = (cache_dir && cache_dir[0] != '\0') && !(cache_toggle && cache_toggle[0] == '0');
    char cache_path[1024];
    cache_path[0] = '\0';
    if (cache_persist) {
        int pn = snprintf(cache_path, sizeof(cache_path), "%s/pipelines.bin", cache_dir);
        if (pn <= 0 || (size_t)pn >= sizeof(cache_path)) cache_path[0] = '\0';
    }

    TfPipeCacheKey pkey;
    memset(&pkey, 0, sizeof(pkey));
    pkey.vendor_id = props2.properties.vendorID;
    pkey.device_id = props2.properties.deviceID;
    pkey.driver_version = props2.properties.driverVersion;
    memcpy(pkey.uuid, props2.properties.pipelineCacheUUID, TF_PIPE_CACHE_UUID_LEN);
    pkey.spv_hash = l0_hash_spv_pipes(pipes, pipe_count);
    pkey.pipe_count = pipe_count;

    uint8_t *loaded_blob = NULL;
    size_t loaded_size = 0;
    int cache_loaded = 0;
    if (cache_path[0] != '\0') {
        cache_loaded = tf_pipe_cache_load(cache_path, &pkey, &loaded_blob, &loaded_size);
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
            pcci.initialDataSize = 0;
            pcci.pInitialData = NULL;
            if (vkCreatePipelineCache(c->device, &pcci, NULL, &main_cache) != VK_SUCCESS) {
                main_cache = VK_NULL_HANDLE;
            }
        }
    }
    free(loaded_blob);
    loaded_blob = NULL;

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
        VkDescriptorSetLayoutBinding b[16];
        for (uint32_t j = 0; j < pipes[i].binding_count; ++j) {
            b[j] = (VkDescriptorSetLayoutBinding){
                .binding = j,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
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
        c->pipes[i].bindings = pipes[i].binding_count;
        c->pipes[i].pc_bytes = pipes[i].pc_bytes;
    }

    uint32_t use_threads = 1;
    if (pipe_prep_err == VK_SUCCESS) {
        const char *th_env = getenv("TF_VK_PIPE_THREADS");
        if (th_env && th_env[0] != '\0') {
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
        if (main_cache != VK_NULL_HANDLE) vkDestroyPipelineCache(c->device, main_cache, NULL);
        CHECK(pipe_prep_err);
    }

    const uint64_t t_pipe1 = l0_now_ns();
    uint32_t fb_valid = 0, fb_hits = 0;
    uint64_t drv_ns = 0;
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
    if (cache_path[0] != '\0' && main_cache != VK_NULL_HANDLE) {
        size_t blob_sz = 0;
        if (vkGetPipelineCacheData(c->device, main_cache, &blob_sz, NULL) == VK_SUCCESS &&
            blob_sz > 0 && blob_sz <= TF_PIPE_CACHE_MAX_BYTES) {
            const int need_save = !cache_loaded || (has_fb_ext && fb_hits < pipe_count) || (blob_sz != loaded_size);
            if (need_save) {
                uint8_t *blob = (uint8_t *)malloc(blob_sz);
                if (blob) {
                    size_t got_sz = blob_sz;
                    VkResult gr = vkGetPipelineCacheData(c->device, main_cache, &got_sz, blob);
                    if ((gr == VK_SUCCESS || gr == VK_INCOMPLETE) && got_sz > 0) {
                        if (tf_pipe_cache_save(cache_dir, cache_path, &pkey, blob, got_sz)) {
                            saved_size = got_sz;
                        }
                    }
                    free(blob);
                }
            }
        }
    }
    if (main_cache != VK_NULL_HANDLE) {
        vkDestroyPipelineCache(c->device, main_cache, NULL);
    }
    const uint64_t t_pipe2 = l0_now_ns();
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
    /* Record Vulkan 1.2 timeline capability; tl_cmds and semaphores are allocated lazily on first tl_begin_batch
     * so default runs (TF_VK_TIMELINE_STEP=0) perform zero extra Vulkan allocations. */
    c->has_timeline = f12.timelineSemaphore ? 1 : 0;
    c->tl_ready = 0;
    c->tl_cpu_seq = 0;
    c->tl_gpu_seq = 0;
    VkQueryPoolCreateInfo qpci = {
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = 16,
    };
    vkCreateQueryPool(c->device, &qpci, NULL, &c->qpool);

    const char *kpe = getenv("TF_VK_KERNEL_PROF");
    if (kpe && kpe[0] != '\0' && kpe[0] != '0') {
        uint32_t cap = 2048;
        const char *kcap_env = getenv("TF_VK_KPROF_CAP");
        if (kcap_env && kcap_env[0] != '\0') {
            int req = atoi(kcap_env);
            if (req >= 256 && req <= 4096) cap = (uint32_t)req;
        }
        const uint32_t aux_cap = 256;
        const char *kout_path = getenv("TF_VK_KPROF_OUT");
        if (kout_path && kout_path[0] != '\0') {
            c->kprof_out = fopen(kout_path, "a");
        }
        VkQueryPoolCreateInfo kqpci = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = cap * 2,
        };
        VkQueryPoolCreateInfo aqpci = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = aux_cap * 2,
        };
        if (vkCreateQueryPool(c->device, &kqpci, NULL, &c->kprof_pool) == VK_SUCCESS &&
            vkCreateQueryPool(c->device, &aqpci, NULL, &c->kprof_aux_pool) == VK_SUCCESS) {
            c->kprof_pipes = (uint32_t *)calloc(cap, sizeof(uint32_t));
            c->kprof_aux_pipes = (uint32_t *)calloc(aux_cap, sizeof(uint32_t));
            c->kprof_is_ind = (uint8_t *)calloc(cap, sizeof(uint8_t));
            c->kprof_aux_is_ind = (uint8_t *)calloc(aux_cap, sizeof(uint8_t));
            c->kprof_raw = (uint64_t *)calloc((size_t)cap * 2, sizeof(uint64_t));
            c->kprof_aux_raw = (uint64_t *)calloc((size_t)aux_cap * 2, sizeof(uint64_t));
            if (c->kprof_pipes && c->kprof_aux_pipes && c->kprof_is_ind &&
                c->kprof_aux_is_ind && c->kprof_raw && c->kprof_aux_raw) {
                c->kprof_cap = cap;
                c->kprof_aux_cap = aux_cap;
                c->kprof_on = 1;
                c->kprof_serialize = (kpe[0] == '2') ? 1 : 0;
                fprintf(stderr, "VK_KPROF enabled mode=%d cap=%u aux_cap=%u ts_period_ns=%.3f\n",
                        c->kprof_serialize ? 2 : 1, cap, aux_cap, (double)c->ts_period);
            } else {
                vkDestroyQueryPool(c->device, c->kprof_aux_pool, NULL);
                vkDestroyQueryPool(c->device, c->kprof_pool, NULL);
                c->kprof_aux_pool = VK_NULL_HANDLE;
                c->kprof_pool = VK_NULL_HANDLE;
            }
        } else {
            if (c->kprof_aux_pool) { vkDestroyQueryPool(c->device, c->kprof_aux_pool, NULL); c->kprof_aux_pool = VK_NULL_HANDLE; }
            if (c->kprof_pool) { vkDestroyQueryPool(c->device, c->kprof_pool, NULL); c->kprof_pool = VK_NULL_HANDLE; }
        }
    }
    return c;

fail:
    tf_vk_l0_close(c);
    return NULL;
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
    if (mr.size < SLAB_BYTES) {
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
            sl.size = SLAB_BYTES;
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

int32_t tf_vk_l0_make_set_ranged(void *opaque, uint32_t pipe_id, const int32_t *buf_ids,
                                 const uint64_t *offsets, const uint64_t *ranges, uint32_t count) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || pipe_id >= c->pipe_count || c->set_count >= MAX_SETS || count != c->pipes[pipe_id].bindings) return -1;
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
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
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
    c->tl_recording = 0;
    if (c->kprof_on && c->kprof_pool) {
        c->kprof_count = 0;
        vkCmdResetQueryPool(c->cur_cmd, c->kprof_pool, 0, c->kprof_cap * 2);
    }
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
    c->tl_recording = 0;
    if (c->kprof_on && c->kprof_aux_pool) {
        c->kprof_aux_count = 0;
        vkCmdResetQueryPool(c->cur_cmd, c->kprof_aux_pool, 0, c->kprof_aux_cap * 2);
    }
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
    c->total_submits++;
    if (c->kprof_on) {
        c->kprof_submits++;
        if (c->kprof_aux_count > 0) c->kprof_aux_pending = 1;
    }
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
    c->total_submits++;
    if (c->kprof_on) c->kprof_submits++;
    VkResult wr = vkWaitForFences(c->device, 1, &c->fence, VK_TRUE, 10000000000ull);
    if (wr != VK_SUCCESS) { fprintf(stderr, "VK_L0 vkWaitForFences=%d\n", (int) wr); return -1; }
    return 0;
}

static void l0_kprof_emit_start(VkCtx *c, uint32_t pipe_id, uint8_t is_ind, VkQueryPool *out_pool, uint32_t *out_slot) {
    *out_pool = VK_NULL_HANDLE;
    *out_slot = 0;
    if (!c->kprof_on) return;
    if (c->cur_cmd == c->cmd_aux) {
        if (!c->kprof_aux_pool) return;
        if (c->kprof_aux_count >= c->kprof_aux_cap) { c->kprof_dropped++; return; }
        uint32_t slot = c->kprof_aux_count++;
        c->kprof_aux_pipes[slot] = pipe_id;
        c->kprof_aux_is_ind[slot] = is_ind;
        if (c->kprof_serialize) {
            VkMemoryBarrier sb = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            };
            vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &sb, 0, NULL, 0, NULL);
        }
        vkCmdWriteTimestamp(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, c->kprof_aux_pool, slot * 2);
        *out_pool = c->kprof_aux_pool;
        *out_slot = slot;
    } else if (c->cur_cmd == c->cmd || c->tl_recording) {
        if (!c->kprof_pool) return;
        if (c->kprof_count >= c->kprof_cap) { c->kprof_dropped++; return; }
        uint32_t slot = c->kprof_count++;
        c->kprof_pipes[slot] = pipe_id;
        c->kprof_is_ind[slot] = is_ind;
        if (c->kprof_serialize) {
            VkMemoryBarrier sb = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            };
            vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &sb, 0, NULL, 0, NULL);
        }
        vkCmdWriteTimestamp(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, c->kprof_pool, slot * 2);
        *out_pool = c->kprof_pool;
        *out_slot = slot;
    }
}

void tf_vk_l0_dispatch_nb(void *opaque, uint32_t pipe_id, int32_t set_id,
                          const void *pc, uint32_t pc_bytes,
                          uint32_t gx, uint32_t gy, uint32_t gz) {
    VkCtx *c = (VkCtx *)opaque;
    // After a failed auto flush the command buffer is not recording: record nothing until the next begin.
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
    if (pipe_id != c->last_pipe) {
        vkCmdBindPipeline(c->cur_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipes[pipe_id].pipe);
        c->last_pipe = pipe_id;
    }
    vkCmdBindDescriptorSets(c->cur_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipes[pipe_id].pl,
                            0, 1, &c->sets[set_id], 0, NULL);
    if (pc && pc_bytes > 0) {
        vkCmdPushConstants(c->cur_cmd, c->pipes[pipe_id].pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes, pc);
    }
    VkQueryPool kp = VK_NULL_HANDLE;
    uint32_t kslot = 0;
    l0_kprof_emit_start(c, pipe_id, 0, &kp, &kslot);
    vkCmdDispatch(c->cur_cmd, gx, gy, gz);
    if (kp != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, kp, kslot * 2 + 1);
    }
    c->total_dispatches++;
    if (c->kprof_on) c->kprof_dispatches++;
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
    c->total_barriers++;
    if (c->kprof_on) c->kprof_barriers++;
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
    c->total_barriers++;
    if (c->kprof_on) c->kprof_barriers++;
}

void tf_vk_l0_dispatch_ind_nb(void *opaque, uint32_t pipe_id, int32_t set_id,
                              const void *pc, uint32_t pc_bytes,
                              int32_t ind_buf_id, uint64_t ind_off) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || c->auto_flush_failed || ind_buf_id < 0 || (uint32_t)ind_buf_id >= c->buf_count) return;
    if (pipe_id != c->last_pipe) {
        vkCmdBindPipeline(c->cur_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipes[pipe_id].pipe);
        c->last_pipe = pipe_id;
    }
    vkCmdBindDescriptorSets(c->cur_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipes[pipe_id].pl,
                            0, 1, &c->sets[set_id], 0, NULL);
    if (pc && pc_bytes > 0) {
        vkCmdPushConstants(c->cur_cmd, c->pipes[pipe_id].pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes, pc);
    }
    VkQueryPool kp = VK_NULL_HANDLE;
    uint32_t kslot = 0;
    l0_kprof_emit_start(c, pipe_id, 1, &kp, &kslot);
    vkCmdDispatchIndirect(c->cur_cmd, c->bufs[ind_buf_id].buffer, (VkDeviceSize)ind_off);
    if (kp != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, kp, kslot * 2 + 1);
    }
    c->total_dispatches++;
    if (c->kprof_on) c->kprof_dispatches++;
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
    c->total_submits++;
    if (c->kprof_on) c->kprof_submits++;
    return 0;
}

static void l0_kprof_harvest_pool(VkCtx *c, VkQueryPool pool, uint32_t count,
                                  const uint32_t *pipes, const uint8_t *is_ind, uint64_t *raw) {
    if (!c || !c->kprof_on || !pool || count == 0) return;
    if (vkGetQueryPoolResults(c->device, pool, 0, count * 2,
                              (size_t)count * 2 * sizeof(uint64_t), raw, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) {
        return;
    }
    const double period = (double)c->ts_period;
    uint64_t min_t = UINT64_MAX;
    uint64_t max_t = 0;
    for (uint32_t i = 0; i < count; ++i) {
        uint64_t t0 = raw[i * 2];
        uint64_t t1 = raw[i * 2 + 1];
        if (t0 < min_t) min_t = t0;
        if (t1 > max_t) max_t = t1;
        uint32_t p = pipes[i];
        if (p < MAX_PIPES) {
            double dt_ns = (t1 >= t0) ? (double)(t1 - t0) * period : 0.0;
            c->kprof_pipe_ns[p] += dt_ns;
            c->kprof_pipe_disp[p]++;
            if (is_ind[i]) c->kprof_pipe_ind[p]++;
        }
    }
    if (max_t >= min_t) {
        c->kprof_submit_ns += (double)(max_t - min_t) * period;
    }
}

static void l0_kprof_harvest(VkCtx *c) {
    if (!c || !c->kprof_on) return;
    if (c->kprof_aux_pending && c->kprof_aux_count > 0) {
        uint32_t na = c->kprof_aux_count;
        c->kprof_aux_count = 0;
        c->kprof_aux_pending = 0;
        l0_kprof_harvest_pool(c, c->kprof_aux_pool, na, c->kprof_aux_pipes, c->kprof_aux_is_ind, c->kprof_aux_raw);
    }
    if (c->kprof_count > 0) {
        uint32_t n = c->kprof_count;
        c->kprof_count = 0;
        l0_kprof_harvest_pool(c, c->kprof_pool, n, c->kprof_pipes, c->kprof_is_ind, c->kprof_raw);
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
    uint64_t spin = fence_spin_ns();
    if (spin > 0) {
        uint64_t t0 = mono_ns();
        for (int it = 0; ; ++it) {
            VkResult sr = vkGetFenceStatus(c->device, c->fence);
            if (sr == VK_SUCCESS) { l0_kprof_harvest(c); return 0; }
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
    l0_kprof_harvest(c);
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
    if (!c || !c->qpool || count > 16) return -1;
    uint64_t vals[16] = {0};
    if (vkGetQueryPoolResults(c->device, c->qpool, 0, count, sizeof(uint64_t) * count, vals,
                              sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS)
        return -1;
    for (uint32_t i = 0; i < count; ++i) {
        out_ms[i] = (double)(vals[i] - vals[0]) * (double)c->ts_period / 1e6;
    }
    return 0;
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
    /* Insertion sort descending by total GPU time. */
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
    FILE *out_f = c->kprof_out ? c->kprof_out : stderr;
    fprintf(out_f,
            "VK_KPROF_SUMMARY tag=%s mode=%d units=%llu submits=%llu submits_per_unit=%.2f "
            "dispatches=%llu disp_per_unit=%.1f barriers=%llu bar_per_unit=%.1f "
            "kernel_sum_ms=%.2f kernel_ms_per_unit=%.3f submit_span_ms=%.2f span_ms_per_unit=%.3f dropped=%llu\n",
            tag ? tag : "run", c->kprof_serialize ? 2 : 1,
            (unsigned long long)units,
            (unsigned long long)c->kprof_submits, (double)c->kprof_submits / denom,
            (unsigned long long)c->kprof_dispatches, (double)c->kprof_dispatches / denom,
            (unsigned long long)c->kprof_barriers, (double)c->kprof_barriers / denom,
            sum_ms, sum_ms / denom, span_ms, span_ms / denom,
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

void tf_vk_l0_get_counts(void *opaque, uint64_t *out_dispatches, uint64_t *out_barriers, uint64_t *out_submits) {
    VkCtx *c = (VkCtx *)opaque;
    if (out_dispatches) *out_dispatches = c ? c->total_dispatches : 0;
    if (out_barriers) *out_barriers = c ? c->total_barriers : 0;
    if (out_submits) *out_submits = c ? c->total_submits : 0;
}

int tf_vk_l0_has_timeline(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    return c ? c->has_timeline : 0;
}

static size_t l0_mem_available_mb(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 4096;
    char line[256];
    size_t avail_mb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            unsigned long kb = 0;
            if (sscanf(line + 13, "%lu", &kb) == 1) avail_mb = (size_t)(kb / 1024ul);
            break;
        }
    }
    fclose(f);
    return avail_mb > 0 ? avail_mb : 4096;
}

typedef struct {
    VkDevice device;
    VkSemaphore sem;
    uint64_t target_val;
    volatile int signaled;
    volatile int cancel;
} TlProbeArg;

static void *l0_tl_probe_helper(void *opaque) {
    TlProbeArg *a = (TlProbeArg *)opaque;
    /* Sleep 50 ms in 5 ms slices; if main thread finishes non-blocking vkQueueSubmit first, exit immediately. */
    for (int i = 0; i < 10; ++i) {
        if (__sync_fetch_and_add(&a->cancel, 0) != 0) return NULL;
        struct timespec req = { .tv_sec = 0, .tv_nsec = 5000000L };
        nanosleep(&req, NULL);
    }
    if (__sync_fetch_and_add(&a->cancel, 0) != 0) return NULL;
    __sync_lock_test_and_set(&a->signaled, 1);
    VkSemaphoreSignalInfo ssi = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
        .semaphore = a->sem,
        .value = a->target_val,
    };
    vkSignalSemaphore(a->device, &ssi);
    return NULL;
}

static void l0_tl_teardown(VkCtx *c) {
    if (!c || !c->device) return;
    if (c->tl_gpu_sem) { vkDestroySemaphore(c->device, c->tl_gpu_sem, NULL); c->tl_gpu_sem = VK_NULL_HANDLE; }
    if (c->tl_cpu_sem) { vkDestroySemaphore(c->device, c->tl_cpu_sem, NULL); c->tl_cpu_sem = VK_NULL_HANDLE; }
    if (c->tl_cmd_pool) { vkDestroyCommandPool(c->device, c->tl_cmd_pool, NULL); c->tl_cmd_pool = VK_NULL_HANDLE; }
    memset(c->tl_cmds, 0, sizeof(c->tl_cmds));
    c->tl_ready = 0;
}

/* Probe whether the Vulkan driver supports non-blocking wait-before-signal in vkQueueSubmit for 9 batches
 * (matching timeline_layers=4). If the driver blocks inside vkQueueSubmit on unsignaled host timeline
 * semaphores (causing an infinite hang without timeout on Adreno KGSL), the helper thread unblocks it
 * after 50 ms and we cleanly disable timeline_step instead of deadlocking! */
static int l0_tl_probe_wbs(VkCtx *c) {
    const uint32_t probe_n = 9;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    for (uint32_t i = 0; i < probe_n; ++i) {
        if (vkBeginCommandBuffer(c->tl_cmds[i], &bi) != VK_SUCCESS ||
            vkEndCommandBuffer(c->tl_cmds[i]) != VK_SUCCESS) {
            return -1;
        }
    }
    if (vkResetFences(c->device, 1, &c->fence) != VK_SUCCESS) return -1;

    VkSubmitInfo sis[9];
    VkTimelineSemaphoreSubmitInfo tsis[9];
    uint64_t wait_vals[9];
    uint64_t sig_vals[9];
    VkPipelineStageFlags wait_stages[9];
    memset(sis, 0, sizeof(sis));
    memset(tsis, 0, sizeof(tsis));

    for (uint32_t i = 0; i < probe_n; ++i) {
        const int do_wait = (i > 0);
        const int do_sig = (i == 0 || (i & 1u) == 0);
        wait_vals[i] = c->tl_cpu_seq + i;
        sig_vals[i] = c->tl_gpu_seq + (i / 2u) + 1u;
        wait_stages[i] = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        tsis[i].sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        if (do_wait) {
            tsis[i].waitSemaphoreValueCount = 1;
            tsis[i].pWaitSemaphoreValues = &wait_vals[i];
        }
        if (do_sig) {
            tsis[i].signalSemaphoreValueCount = 1;
            tsis[i].pSignalSemaphoreValues = &sig_vals[i];
        }
        sis[i].sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        sis[i].pNext = &tsis[i];
        if (do_wait) {
            sis[i].waitSemaphoreCount = 1;
            sis[i].pWaitSemaphores = &c->tl_cpu_sem;
            sis[i].pWaitDstStageMask = &wait_stages[i];
        }
        sis[i].commandBufferCount = 1;
        sis[i].pCommandBuffers = &c->tl_cmds[i];
        if (do_sig) {
            sis[i].signalSemaphoreCount = 1;
            sis[i].pSignalSemaphores = &c->tl_gpu_sem;
        }
    }

    const uint64_t final_cpu = c->tl_cpu_seq + (probe_n - 1u);
    const uint64_t final_gpu = c->tl_gpu_seq + ((probe_n - 1u) / 2u) + 1u;
    TlProbeArg parg = {
        .device = c->device,
        .sem = c->tl_cpu_sem,
        .target_val = final_cpu,
        .signaled = 0,
        .cancel = 0,
    };
    pthread_t th;
    int spawned = (pthread_create(&th, NULL, l0_tl_probe_helper, &parg) == 0);
    const uint64_t t0 = l0_now_ns();
    VkResult sr = vkQueueSubmit(c->queue, probe_n, sis, c->fence);
    const uint64_t dt_ns = l0_now_ns() - t0;
    __sync_lock_test_and_set(&parg.cancel, 1);
    if (spawned) pthread_join(th, NULL);
    /* Read parg.signaled strictly after pthread_join so helper/main can never double-signal tl_cpu_sem. */
    const int was_blocked = __sync_fetch_and_add(&parg.signaled, 0);

    if (sr != VK_SUCCESS) {
        fprintf(stderr, "VK_L0 tl_probe: vkQueueSubmit failed (%d); disabling timeline_step\n", (int)sr);
        return -1;
    }
    if (!was_blocked) {
        VkSemaphoreSignalInfo ssi = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
            .semaphore = c->tl_cpu_sem,
            .value = final_cpu,
        };
        vkSignalSemaphore(c->device, &ssi);
    }
    VkResult wr = vkWaitForFences(c->device, 1, &c->fence, VK_TRUE, 2000000000ull);
    c->tl_cpu_seq = final_cpu;
    c->tl_gpu_seq = final_gpu;
    vkResetCommandPool(c->device, c->tl_cmd_pool, 0);

    if (wr != VK_SUCCESS || was_blocked) {
        fprintf(stderr, "VK_L0 tl_probe: driver blocks/stalls on wait-before-signal (blocked=%d wait=%d dt=%.1fms); disabling timeline_step\n",
                was_blocked, (int)wr, (double)dt_ns / 1e6);
        return -1;
    }
    fprintf(stderr, "VK_L0 tl_probe: OK non-blocking wait-before-signal (batches=%u dt=%.2fms)\n",
            probe_n, (double)dt_ns / 1e6);
    return 0;
}

static int l0_tl_ensure_init(VkCtx *c) {
    if (!c || !c->has_timeline) return -1;
    if (c->tl_ready) return 0;
    if (c->tl_probed) return -1;
    c->tl_probed = 1;

    const size_t avail_mb = l0_mem_available_mb();
    if (avail_mb < 1024) {
        fprintf(stderr, "VK_L0 tl: MemAvailable=%zu MiB < 1024 MiB; disabling timeline_step to prevent OOM/swap\n", avail_mb);
        c->has_timeline = 0;
        return -1;
    }

    VkCommandPoolCreateInfo tl_pci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = c->family,
    };
    if (vkCreateCommandPool(c->device, &tl_pci, NULL, &c->tl_cmd_pool) != VK_SUCCESS) {
        c->has_timeline = 0;
        return -1;
    }
    VkCommandBufferAllocateInfo tl_cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->tl_cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = TF_VK_MAX_TL_BATCHES,
    };
    VkSemaphoreTypeCreateInfo tsci = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        .initialValue = 0,
    };
    VkSemaphoreCreateInfo sci = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &tsci,
    };
    if (vkAllocateCommandBuffers(c->device, &tl_cbai, c->tl_cmds) != VK_SUCCESS) {
        l0_tl_teardown(c);
        c->has_timeline = 0;
        return -1;
    }
    if (vkCreateSemaphore(c->device, &sci, NULL, &c->tl_cpu_sem) != VK_SUCCESS ||
        vkCreateSemaphore(c->device, &sci, NULL, &c->tl_gpu_sem) != VK_SUCCESS) {
        l0_tl_teardown(c);
        c->has_timeline = 0;
        return -1;
    }
    if (l0_tl_probe_wbs(c) != 0) {
        l0_tl_teardown(c);
        c->has_timeline = 0;
        return -1;
    }
    c->tl_ready = 1;
    return 0;
}

int tf_vk_l0_tl_begin_batch(void *opaque, uint32_t batch_idx,
                            uint64_t wait_cpu_delta, uint64_t signal_gpu_delta) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || !c->has_timeline || batch_idx >= TF_VK_MAX_TL_BATCHES) return -1;
    if (l0_tl_ensure_init(c) != 0) return -1;
    c->cur_cmd = c->tl_cmds[batch_idx];
    c->tl_recording = 1;
    c->tl_wait_delta[batch_idx] = wait_cpu_delta;
    c->tl_sig_delta[batch_idx] = signal_gpu_delta;
    if (vkResetCommandBuffer(c->cur_cmd, 0) != VK_SUCCESS) { c->tl_recording = 0; c->cur_cmd = c->cmd; return -1; }
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkBeginCommandBuffer(c->cur_cmd, &bi) != VK_SUCCESS) { c->tl_recording = 0; c->cur_cmd = c->cmd; return -1; }
    c->n_disp = 0;
    c->last_pipe = UINT32_MAX;
    c->auto_flush_failed = 0;
    if (batch_idx == 0 && c->kprof_on && c->kprof_pool) {
        c->kprof_count = 0;
        vkCmdResetQueryPool(c->cur_cmd, c->kprof_pool, 0, c->kprof_cap * 2);
    }
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    return 0;
}

int tf_vk_l0_tl_end_batch(void *opaque, int host_read_barrier) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || !c->has_timeline || !c->tl_recording) return -1;
    if (host_read_barrier) {
        VkMemoryBarrier mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        };
        vkCmdPipelineBarrier(c->cur_cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &mb, 0, NULL, 0, NULL);
    }
    VkResult er = vkEndCommandBuffer(c->cur_cmd);
    c->tl_recording = 0;
    c->cur_cmd = c->cmd;
    c->last_pipe = UINT32_MAX;
    if (er != VK_SUCCESS) { fprintf(stderr, "VK_L0 tl vkEndCommandBuffer=%d\n", (int)er); return -1; }
    return 0;
}

int tf_vk_l0_tl_submit(void *opaque, uint32_t batch_count, uint64_t *out_base_cpu, uint64_t *out_base_gpu) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || !c->has_timeline || !c->tl_ready || batch_count == 0 || batch_count > TF_VK_MAX_TL_BATCHES) return -1;
    if (vkResetFences(c->device, 1, &c->fence) != VK_SUCCESS) return -1;

    const uint64_t base_cpu = c->tl_cpu_seq;
    const uint64_t base_gpu = c->tl_gpu_seq;
    uint64_t max_cpu = base_cpu;
    uint64_t max_gpu = base_gpu;

    VkSubmitInfo sis[TF_VK_MAX_TL_BATCHES];
    VkTimelineSemaphoreSubmitInfo tsis[TF_VK_MAX_TL_BATCHES];
    uint64_t wait_vals[TF_VK_MAX_TL_BATCHES];
    uint64_t sig_vals[TF_VK_MAX_TL_BATCHES];
    VkPipelineStageFlags wait_stages[TF_VK_MAX_TL_BATCHES];
    memset(sis, 0, sizeof(sis[0]) * batch_count);
    memset(tsis, 0, sizeof(tsis[0]) * batch_count);

    for (uint32_t i = 0; i < batch_count; ++i) {
        const int do_wait = (c->tl_wait_delta[i] > 0);
        const int do_sig = (c->tl_sig_delta[i] > 0);
        wait_vals[i] = base_cpu + c->tl_wait_delta[i];
        sig_vals[i] = base_gpu + c->tl_sig_delta[i];
        if (do_wait && wait_vals[i] > max_cpu) max_cpu = wait_vals[i];
        if (do_sig && sig_vals[i] > max_gpu) max_gpu = sig_vals[i];
        wait_stages[i] = VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

        tsis[i].sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        if (do_wait) {
            tsis[i].waitSemaphoreValueCount = 1;
            tsis[i].pWaitSemaphoreValues = &wait_vals[i];
        }
        if (do_sig) {
            tsis[i].signalSemaphoreValueCount = 1;
            tsis[i].pSignalSemaphoreValues = &sig_vals[i];
        }
        sis[i].sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        sis[i].pNext = (do_wait || do_sig) ? (const void *)&tsis[i] : NULL;
        if (do_wait) {
            sis[i].waitSemaphoreCount = 1;
            sis[i].pWaitSemaphores = &c->tl_cpu_sem;
            sis[i].pWaitDstStageMask = &wait_stages[i];
        }
        sis[i].commandBufferCount = 1;
        sis[i].pCommandBuffers = &c->tl_cmds[i];
        if (do_sig) {
            sis[i].signalSemaphoreCount = 1;
            sis[i].pSignalSemaphores = &c->tl_gpu_sem;
        }
    }

    VkResult sr = vkQueueSubmit(c->queue, batch_count, sis, c->fence);
    if (sr != VK_SUCCESS) {
        c->kprof_count = 0;
        fprintf(stderr, "VK_L0 tl vkQueueSubmit(n=%u)=%d\n", batch_count, (int)sr);
        return -1;
    }
    c->tl_cpu_seq = max_cpu;
    c->tl_gpu_seq = max_gpu;
    c->total_submits++;
    if (c->kprof_on) c->kprof_submits++;
    if (out_base_cpu) *out_base_cpu = base_cpu;
    if (out_base_gpu) *out_base_gpu = base_gpu;
    return 0;
}

int tf_vk_l0_tl_wait_gpu(void *opaque, uint64_t value) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || !c->has_timeline || !c->tl_ready) return -1;
    uint64_t spin = fence_spin_ns();
    if (spin > 0) {
        uint64_t t0 = mono_ns();
        for (int it = 0; ; ++it) {
            uint64_t cur = 0;
            VkResult gr = vkGetSemaphoreCounterValue(c->device, c->tl_gpu_sem, &cur);
            if (gr != VK_SUCCESS) { fprintf(stderr, "VK_L0 tl vkGetSemaphoreCounterValue=%d\n", (int)gr); return -1; }
            if (cur >= value) return 0;
            if ((it & 7) == 7) {
                if (mono_ns() - t0 >= spin) break;
                sched_yield();
            }
        }
    }
    VkSemaphoreWaitInfo swi = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .semaphoreCount = 1,
        .pSemaphores = &c->tl_gpu_sem,
        .pValues = &value,
    };
    VkResult wr = vkWaitSemaphores(c->device, &swi, 10000000000ull);
    if (wr != VK_SUCCESS) { fprintf(stderr, "VK_L0 tl vkWaitSemaphores(val=%llu)=%d\n", (unsigned long long)value, (int)wr); return -1; }
    return 0;
}

int tf_vk_l0_tl_signal_cpu(void *opaque, uint64_t value) {
    VkCtx *c = (VkCtx *)opaque;
    if (!c || !c->has_timeline || !c->tl_ready) return -1;
    VkSemaphoreSignalInfo ssi = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
        .semaphore = c->tl_cpu_sem,
        .value = value,
    };
    VkResult sr = vkSignalSemaphore(c->device, &ssi);
    if (sr != VK_SUCCESS) { fprintf(stderr, "VK_L0 tl vkSignalSemaphore(val=%llu)=%d\n", (unsigned long long)value, (int)sr); return -1; }
    return 0;
}

int tf_vk_l0_tl_finish(void *opaque) {
    VkCtx *c = (VkCtx *)opaque;
    int rc = tf_vk_l0_wait(opaque);
    if (c && c->tl_cmd_pool) {
        c->tl_windows_done++;
        VkCommandPoolResetFlags rflags = ((c->tl_windows_done & 31u) == 0) ? VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT : 0;
        vkResetCommandPool(c->device, c->tl_cmd_pool, rflags);
    }
    return rc;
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
