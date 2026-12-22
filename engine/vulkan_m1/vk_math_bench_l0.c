#include "vk_math_bench_l0.h"
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MB_MAX_BUFS  1024
#define MB_MAX_SETS  4096
#define MB_MAX_PIPES 128
#define MB_MAX_SLABS 64
#ifndef MB_SLAB_BYTES
#define MB_SLAB_BYTES (128ull * 1024ull * 1024ull)
#endif

typedef struct {
    VkDeviceMemory memory;
    uint8_t *mapped;
    VkDeviceSize size;
    VkDeviceSize used;
    uint32_t mem_type;
} MbSlab;

typedef struct {
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *mapped;
    VkDeviceSize size;
} MbBuf;

typedef struct {
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkPipeline pipe;
    uint32_t bindings;
    uint32_t pc_bytes;
} MbPipe;

typedef struct {
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice device;
    VkQueue queue;
    uint32_t family;
    VkPhysicalDeviceMemoryProperties mem_props;
    VkCommandPool cmd_pool;
    VkCommandBuffer cmd;
    VkFence fence;
    VkQueryPool qpool;
    float ts_period;
    uint32_t ts_valid_bits;
    uint64_t ts_mask;
    uint32_t sg_ctrl_enabled;
    uint32_t sg_full_enabled;
    uint32_t sg_min;
    uint32_t sg_max;
    uint32_t sg_stages;
    VkDescriptorPool desc_pool;
    MbPipe pipes[MB_MAX_PIPES];
    uint32_t pipe_count;
    MbSlab slabs[MB_MAX_SLABS];
    uint32_t slab_count;
    MbBuf bufs[MB_MAX_BUFS];
    uint32_t buf_count;
    VkDescriptorSet sets[MB_MAX_SETS];
    uint32_t set_count;
    int32_t last_pipe;
} MbCtx;

static int has_ext(VkPhysicalDevice phys, const char *want) {
    uint32_t n = 0;
    if (vkEnumerateDeviceExtensionProperties(phys, NULL, &n, NULL) != VK_SUCCESS || n == 0) return 0;
    VkExtensionProperties *e = (VkExtensionProperties *)malloc(n * sizeof(VkExtensionProperties));
    if (!e) return 0;
    int found = 0;
    if (vkEnumerateDeviceExtensionProperties(phys, NULL, &n, e) == VK_SUCCESS) {
        for (uint32_t i = 0; i < n; ++i) {
            if (strcmp(e[i].extensionName, want) == 0) { found = 1; break; }
        }
    }
    free(e);
    return found;
}

static const char *comp_type_str(VkComponentTypeKHR t) {
    switch (t) {
        case VK_COMPONENT_TYPE_FLOAT16_KHR: return "f16";
        case VK_COMPONENT_TYPE_FLOAT32_KHR: return "f32";
        case VK_COMPONENT_TYPE_SINT8_KHR:   return "s8";
        case VK_COMPONENT_TYPE_UINT8_KHR:   return "u8";
        case VK_COMPONENT_TYPE_SINT16_KHR:  return "s16";
        case VK_COMPONENT_TYPE_UINT16_KHR:  return "u16";
        case VK_COMPONENT_TYPE_SINT32_KHR:  return "s32";
        case VK_COMPONENT_TYPE_UINT32_KHR:  return "u32";
        default: return "?";
    }
}

void mb_l0_close(void *opaque) {
    MbCtx *c = (MbCtx *)opaque;
    if (!c) return;
    if (c->device) {
        vkDeviceWaitIdle(c->device);
        for (uint32_t i = 0; i < c->buf_count; ++i) {
            if (c->bufs[i].memory && c->bufs[i].mapped) vkUnmapMemory(c->device, c->bufs[i].memory);
            if (c->bufs[i].buffer) vkDestroyBuffer(c->device, c->bufs[i].buffer, NULL);
            if (c->bufs[i].memory) vkFreeMemory(c->device, c->bufs[i].memory, NULL);
        }
        for (uint32_t i = 0; i < c->slab_count; ++i) {
            if (c->slabs[i].mapped) vkUnmapMemory(c->device, c->slabs[i].memory);
            if (c->slabs[i].memory) vkFreeMemory(c->device, c->slabs[i].memory, NULL);
        }
        if (c->qpool) vkDestroyQueryPool(c->device, c->qpool, NULL);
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
    if (c->instance) vkDestroyInstance(c->instance, NULL);
    free(c);
}

#define CHECK(expr) do { VkResult _r = (expr); if (_r != VK_SUCCESS) { \
    fprintf(stderr, "MB_L0_ERR line=%d res=%d\n", __LINE__, (int)_r); goto fail; } } while (0)

void *mb_l0_open(MbCaps *caps_out) {
    MbCtx *c = (MbCtx *)calloc(1, sizeof(MbCtx));
    if (!c) return NULL;
    c->last_pipe = -1;
    MbCaps caps;
    memset(&caps, 0, sizeof(caps));

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "TritSpeed Ternary Math Bench",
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
    const char *dev_idx_env = getenv("MB_DEV_IDX");
    if (dev_idx_env && dev_idx_env[0]) {
        uint32_t want = (uint32_t)strtoul(dev_idx_env, NULL, 10);
        if (want < ndev) c->phys = devs[want];
    } else if (ndev > 1) {
        for (uint32_t i = 0; i < ndev; ++i) {
            VkPhysicalDeviceProperties dp;
            vkGetPhysicalDeviceProperties(devs[i], &dp);
            if (dp.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                c->phys = devs[i];
                break;
            }
        }
    }

    VkPhysicalDeviceProperties base_props;
    vkGetPhysicalDeviceProperties(c->phys, &base_props);
    const uint32_t dev_api = base_props.apiVersion;
    const int is_vk13 = (VK_VERSION_MAJOR(dev_api) > 1) || (VK_VERSION_MAJOR(dev_api) == 1 && VK_VERSION_MINOR(dev_api) >= 3);
    const int has_sg_ctrl_ext = is_vk13 || has_ext(c->phys, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);

    const int has_idot_ext = has_ext(c->phys, VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME);
    const int has_coop_ext = has_ext(c->phys, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    const char *no_coop_env = getenv("MB_NO_COOP_EXT");
    const int allow_coop_ext = !(no_coop_env && no_coop_env[0] == '1');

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
    VkPhysicalDeviceShaderIntegerDotProductProperties idot_p = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES,
        .pNext = has_coop_ext ? (void *)&coop_p : (void *)&sg,
    };
    VkPhysicalDeviceProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &idot_p,
    };
    vkGetPhysicalDeviceProperties2(c->phys, &props2);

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
    VkPhysicalDeviceShaderIntegerDotProductFeatures idot_f = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
        .pNext = has_coop_ext ? (void *)&coop_f : NULL,
    };
    VkPhysicalDeviceVulkan12Features f12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = is_vk13 ? (void *)&f13 : (has_idot_ext ? (void *)&idot_f : (has_coop_ext ? (void *)&coop_f : NULL)),
    };
    VkPhysicalDeviceVulkan11Features f11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &f12,
    };
    VkPhysicalDeviceFeatures2 f2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &f11,
    };
    vkGetPhysicalDeviceFeatures2(c->phys, &f2);
    vkGetPhysicalDeviceMemoryProperties(c->phys, &c->mem_props);

    c->ts_period = props2.properties.limits.timestampPeriod;
    caps.subgroup_size = sg.subgroupSize;
    caps.max_shm_bytes = props2.properties.limits.maxComputeSharedMemorySize;
    caps.has_f16 = f12.shaderFloat16;
    caps.has_i8 = f12.shaderInt8;
    caps.has_i16 = f2.features.shaderInt16;
    caps.has_s8 = f12.storageBuffer8BitAccess;
    caps.has_s16 = f11.storageBuffer16BitAccess;
    caps.has_idot = is_vk13 ? f13.shaderIntegerDotProduct : (has_idot_ext ? idot_f.shaderIntegerDotProduct : 0);
    caps.has_idot_signed = idot_p.integerDotProduct4x8BitPackedSignedAccelerated;
    caps.has_idot_mixed = idot_p.integerDotProduct4x8BitPackedMixedSignednessAccelerated;
    caps.has_idot_scalar8 = idot_p.integerDotProduct8BitSignedAccelerated;
    caps.has_vk_mem_model = f12.vulkanMemoryModel;
    caps.coop_stages = has_coop_ext ? (uint32_t)coop_p.cooperativeMatrixSupportedStages : 0u;

    printf("=== Step 0: Device Features & Capabilities ===\n");
    printf("device=\"%s\" api=%u.%u.%u driver=0x%x subgroup=%u (min=%u max=%u ctrl=%u full=%u stages=0x%x) max_shm=%u max_wg=%u ts_period_ns=%.3f\n",
           props2.properties.deviceName,
           VK_VERSION_MAJOR(dev_api), VK_VERSION_MINOR(dev_api), VK_VERSION_PATCH(dev_api),
           props2.properties.driverVersion, sg.subgroupSize,
           c->sg_min, c->sg_max, is_vk13 ? f13.subgroupSizeControl : 0u,
           is_vk13 ? f13.computeFullSubgroups : 0u, c->sg_stages,
           props2.properties.limits.maxComputeSharedMemorySize,
           props2.properties.limits.maxComputeWorkGroupInvocations,
           (double)c->ts_period);
    c->sg_ctrl_enabled = is_vk13 ? f13.subgroupSizeControl : 0u;
    c->sg_full_enabled = is_vk13 ? f13.computeFullSubgroups : 0u;
    printf("features: shaderFloat16=%u shaderInt8=%u shaderInt16=%u s8=%u s16=%u vkMemModel=%u\n",
           caps.has_f16, caps.has_i8, caps.has_i16, caps.has_s8, caps.has_s16, f12.vulkanMemoryModel);
    printf("int_dot:  shaderIntegerDotProduct=%u dot4x8_signed_acc=%u dot4x8_mixed_acc=%u dot8_scalar_acc=%u\n",
           caps.has_idot, caps.has_idot_signed, caps.has_idot_mixed, caps.has_idot_scalar8);

    const int enable_coop = has_coop_ext && allow_coop_ext && coop_f.cooperativeMatrix &&
                            ((caps.coop_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0) &&
                            caps.has_vk_mem_model;
    if (has_coop_ext && coop_f.cooperativeMatrix) {
        PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR fn_coop =
            (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
            vkGetInstanceProcAddr(c->instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        if (fn_coop) {
            uint32_t nc = 0;
            fn_coop(c->phys, &nc, NULL);
            printf("coop_mat: VK_KHR_cooperative_matrix=1 enabled=%d stages=0x%x shapes=%u\n",
                   enable_coop, caps.coop_stages, nc);
            if (nc > 0) {
                VkCooperativeMatrixPropertiesKHR *cp = (VkCooperativeMatrixPropertiesKHR *)calloc(nc, sizeof(*cp));
                for (uint32_t i = 0; i < nc; ++i) cp[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                if (fn_coop(c->phys, &nc, cp) == VK_SUCCESS) {
                    for (uint32_t i = 0; i < nc; ++i) {
                        printf("  coop[%2u]: M=%u N=%u K=%u A=%s B=%s C=%s R=%s sat=%u scope=%u\n",
                               i, cp[i].MSize, cp[i].NSize, cp[i].KSize,
                               comp_type_str(cp[i].AType), comp_type_str(cp[i].BType),
                               comp_type_str(cp[i].CType), comp_type_str(cp[i].ResultType),
                               cp[i].saturatingAccumulation, (uint32_t)cp[i].scope);
                        if (!enable_coop || sg.subgroupSize != 64 || cp[i].saturatingAccumulation != VK_FALSE) continue;
                        if (cp[i].scope == VK_SCOPE_SUBGROUP_KHR &&
                            cp[i].AType == VK_COMPONENT_TYPE_SINT8_KHR &&
                            cp[i].BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                            cp[i].CType == VK_COMPONENT_TYPE_SINT32_KHR &&
                            cp[i].ResultType == VK_COMPONENT_TYPE_SINT32_KHR &&
                            cp[i].MSize == 64 && cp[i].KSize == 32) {
                            if (cp[i].NSize == 16) caps.has_coop_s8_64x16x32 = 1;
                            if (cp[i].NSize == 32) caps.has_coop_s8_64x32x32 = 1;
                            if (cp[i].NSize == 64) caps.has_coop_s8_64x64x32 = 1;
                        }
                        if (cp[i].scope == VK_SCOPE_SUBGROUP_KHR &&
                            cp[i].AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            cp[i].BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            cp[i].CType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            cp[i].ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            cp[i].MSize == 64 && cp[i].KSize == 16) {
                            if (cp[i].NSize == 16) caps.has_coop_f16_64x16x16 = 1;
                            if (cp[i].NSize == 32) caps.has_coop_f16_64x32x16 = 1;
                        }
                    }
                }
                free(cp);
            }
        }
    } else {
        printf("coop_mat: VK_KHR_cooperative_matrix=0\n");
    }
    fflush(stdout);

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
    c->ts_valid_bits = qprops[c->family].timestampValidBits;
    c->ts_mask = (c->ts_valid_bits >= 64u) ? ~0ull : (c->ts_valid_bits > 0u ? ((1ull << c->ts_valid_bits) - 1ull) : 0ull);

    const char *exts[8];
    uint32_t ext_n = 0;
    if (!is_vk13 && has_idot_ext) exts[ext_n++] = VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME;
    if (enable_coop) exts[ext_n++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR en_coop = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
        .cooperativeMatrix = enable_coop ? VK_TRUE : VK_FALSE,
    };
    VkPhysicalDeviceVulkan13Features en13 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = enable_coop ? (void *)&en_coop : NULL,
        .subgroupSizeControl = f13.subgroupSizeControl,
        .computeFullSubgroups = f13.computeFullSubgroups,
        .shaderIntegerDotProduct = f13.shaderIntegerDotProduct,
        .maintenance4 = f13.maintenance4,
    };
    VkPhysicalDeviceShaderIntegerDotProductFeatures en_idot = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
        .pNext = enable_coop ? (void *)&en_coop : NULL,
        .shaderIntegerDotProduct = idot_f.shaderIntegerDotProduct,
    };
    VkPhysicalDeviceVulkan12Features en12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = is_vk13 ? (void *)&en13 : (has_idot_ext ? (void *)&en_idot : (enable_coop ? (void *)&en_coop : NULL)),
        .storageBuffer8BitAccess = f12.storageBuffer8BitAccess,
        .uniformAndStorageBuffer8BitAccess = f12.uniformAndStorageBuffer8BitAccess,
        .shaderInt8 = f12.shaderInt8,
        .shaderFloat16 = f12.shaderFloat16,
        .vulkanMemoryModel = f12.vulkanMemoryModel,
        .vulkanMemoryModelDeviceScope = f12.vulkanMemoryModelDeviceScope,
        .shaderSubgroupExtendedTypes = f12.shaderSubgroupExtendedTypes,
    };
    VkPhysicalDeviceVulkan11Features en11 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &en12,
        .storageBuffer16BitAccess = f11.storageBuffer16BitAccess,
        .uniformAndStorageBuffer16BitAccess = f11.uniformAndStorageBuffer16BitAccess,
    };
    VkPhysicalDeviceFeatures en10;
    memset(&en10, 0, sizeof(en10));
    en10.shaderInt16 = f2.features.shaderInt16;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = c->family,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &en11,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = ext_n,
        .ppEnabledExtensionNames = ext_n > 0 ? exts : NULL,
        .pEnabledFeatures = &en10,
    };
    CHECK(vkCreateDevice(c->phys, &dci, NULL, &c->device));
    vkGetDeviceQueue(c->device, c->family, 0, &c->queue);

    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, MB_MAX_SETS * 8 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = MB_MAX_SETS,
        .poolSizeCount = 1,
        .pPoolSizes = &dps,
    };
    CHECK(vkCreateDescriptorPool(c->device, &dpci, NULL, &c->desc_pool));

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = c->family,
    };
    CHECK(vkCreateCommandPool(c->device, &cpci, NULL, &c->cmd_pool));
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    CHECK(vkAllocateCommandBuffers(c->device, &cbai, &c->cmd));
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    CHECK(vkCreateFence(c->device, &fci, NULL, &c->fence));
    if (c->ts_valid_bits > 0u) {
        VkQueryPoolCreateInfo qpci = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = 64,
        };
        CHECK(vkCreateQueryPool(c->device, &qpci, NULL, &c->qpool));
    }

    if (caps_out) *caps_out = caps;
    return c;

fail:
    mb_l0_close(c);
    return NULL;
}

int32_t mb_l0_create_pipe_sg(void *opaque, const uint32_t *words, size_t byte_len, uint32_t binding_count, uint32_t pc_bytes, uint32_t req_sg_size) {
    MbCtx *c = (MbCtx *)opaque;
    if (!c || c->pipe_count >= MB_MAX_PIPES || !words || byte_len == 0 || binding_count > 16u) return -1;
    uint32_t idx = c->pipe_count;
    memset(&c->pipes[idx], 0, sizeof(c->pipes[idx]));

    VkDescriptorSetLayoutBinding b[16];
    for (uint32_t j = 0; j < binding_count; ++j) {
        b[j] = (VkDescriptorSetLayoutBinding){
            .binding = j,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        };
    }
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = binding_count,
        .pBindings = b,
    };
    if (vkCreateDescriptorSetLayout(c->device, &dslci, NULL, &c->pipes[idx].dsl) != VK_SUCCESS) return -1;

    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = pc_bytes };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &c->pipes[idx].dsl,
        .pushConstantRangeCount = pc_bytes ? 1 : 0,
        .pPushConstantRanges = pc_bytes ? &pcr : NULL,
    };
    if (vkCreatePipelineLayout(c->device, &plci, NULL, &c->pipes[idx].pl) != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(c->device, c->pipes[idx].dsl, NULL);
        memset(&c->pipes[idx], 0, sizeof(c->pipes[idx]));
        return -1;
    }

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = byte_len,
        .pCode = words,
    };
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(c->device, &smci, NULL, &mod) != VK_SUCCESS) {
        vkDestroyPipelineLayout(c->device, c->pipes[idx].pl, NULL);
        vkDestroyDescriptorSetLayout(c->device, c->pipes[idx].dsl, NULL);
        memset(&c->pipes[idx], 0, sizeof(c->pipes[idx]));
        return -1;
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_req = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = req_sg_size,
    };
    const int use_sg_req = (req_sg_size != 0u) && c->sg_ctrl_enabled &&
                           ((c->sg_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u) &&
                           (req_sg_size >= c->sg_min) && (req_sg_size <= c->sg_max);
    VkPipelineShaderStageCreateFlags stage_flags = 0;
    if (use_sg_req && c->sg_full_enabled) {
        stage_flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = use_sg_req ? (void *)&sg_req : NULL,
            .flags = stage_flags,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = mod,
            .pName = "main",
        },
        .layout = c->pipes[idx].pl,
    };
    VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &cpci, NULL, &c->pipes[idx].pipe);
    vkDestroyShaderModule(c->device, mod, NULL);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "MB_L0_PIPE_ERR bytes=%zu bindings=%u pc=%u req_sg=%u res=%d\n", byte_len, binding_count, pc_bytes, req_sg_size, (int)r);
        fflush(stderr);
        vkDestroyPipelineLayout(c->device, c->pipes[idx].pl, NULL);
        vkDestroyDescriptorSetLayout(c->device, c->pipes[idx].dsl, NULL);
        memset(&c->pipes[idx], 0, sizeof(c->pipes[idx]));
        return -1;
    }
    c->pipes[idx].bindings = binding_count;
    c->pipes[idx].pc_bytes = pc_bytes;
    c->pipe_count++;
    return (int32_t)idx;
}

int32_t mb_l0_create_pipe(void *opaque, const uint32_t *words, size_t byte_len, uint32_t binding_count, uint32_t pc_bytes) {
    return mb_l0_create_pipe_sg(opaque, words, byte_len, binding_count, pc_bytes, 0u);
}

static int find_mem_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && ((mp->memoryTypes[i].propertyFlags & req) == req)) return (int)i;
    }
    return -1;
}

int32_t mb_l0_alloc(void *opaque, size_t bytes, void **out_mapped) {
    MbCtx *c = (MbCtx *)opaque;
    if (!c || c->buf_count >= MB_MAX_BUFS) return -1;
    if (bytes < 256) bytes = 256;
    VkDeviceSize sz = (VkDeviceSize)((bytes + 255) & ~(size_t)255);

    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = sz,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    MbBuf *b = &c->bufs[c->buf_count];
    memset(b, 0, sizeof(*b));
    if (vkCreateBuffer(c->device, &bci, NULL, &b->buffer) != VK_SUCCESS) return -1;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, b->buffer, &req);

    int mt = find_mem_type(&c->mem_props, req.memoryTypeBits,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt < 0) mt = find_mem_type(&c->mem_props, req.memoryTypeBits,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt < 0) { vkDestroyBuffer(c->device, b->buffer, NULL); return -1; }

    VkDeviceSize align = req.alignment < 256 ? 256 : req.alignment;
    if (req.size <= MB_SLAB_BYTES) {
        int si = -1;
        for (uint32_t i = 0; i < c->slab_count; ++i) {
            if (c->slabs[i].mem_type != (uint32_t)mt) continue;
            VkDeviceSize off = (c->slabs[i].used + align - 1) & ~(align - 1);
            if (off + req.size <= c->slabs[i].size) { si = (int)i; break; }
        }
        if (si < 0 && c->slab_count < MB_MAX_SLABS) {
            VkMemoryAllocateInfo mai = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                .allocationSize = MB_SLAB_BYTES,
                .memoryTypeIndex = (uint32_t)mt,
            };
            MbSlab *sl = &c->slabs[c->slab_count];
            if (vkAllocateMemory(c->device, &mai, NULL, &sl->memory) == VK_SUCCESS) {
                void *mp = NULL;
                if (vkMapMemory(c->device, sl->memory, 0, MB_SLAB_BYTES, 0, &mp) == VK_SUCCESS) {
                    sl->mapped = (uint8_t *)mp;
                    sl->size = MB_SLAB_BYTES;
                    sl->used = 0;
                    sl->mem_type = (uint32_t)mt;
                    si = (int)c->slab_count++;
                } else {
                    vkFreeMemory(c->device, sl->memory, NULL);
                    sl->memory = VK_NULL_HANDLE;
                }
            }
        }
        if (si >= 0) {
            MbSlab *sl = &c->slabs[si];
            VkDeviceSize off = (sl->used + align - 1) & ~(align - 1);
            if (vkBindBufferMemory(c->device, b->buffer, sl->memory, off) == VK_SUCCESS) {
                sl->used = off + req.size;
                b->mapped = sl->mapped + off;
                b->size = sz;
                if (out_mapped) *out_mapped = b->mapped;
                return (int32_t)(c->buf_count++);
            }
        }
    }

    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = (uint32_t)mt,
    };
    if (vkAllocateMemory(c->device, &mai, NULL, &b->memory) != VK_SUCCESS) {
        vkDestroyBuffer(c->device, b->buffer, NULL);
        return -1;
    }
    if (vkBindBufferMemory(c->device, b->buffer, b->memory, 0) != VK_SUCCESS ||
        vkMapMemory(c->device, b->memory, 0, req.size, 0, &b->mapped) != VK_SUCCESS) {
        vkFreeMemory(c->device, b->memory, NULL);
        vkDestroyBuffer(c->device, b->buffer, NULL);
        return -1;
    }
    b->size = sz;
    if (out_mapped) *out_mapped = b->mapped;
    return (int32_t)(c->buf_count++);
}

int32_t mb_l0_make_set(void *opaque, int32_t pipe_id, const int32_t *buf_ids, uint32_t count) {
    MbCtx *c = (MbCtx *)opaque;
    if (!c || pipe_id < 0 || (uint32_t)pipe_id >= c->pipe_count || c->set_count >= MB_MAX_SETS || count > 16u || !buf_ids) return -1;
    for (uint32_t i = 0; i < count; ++i) {
        if (buf_ids[i] < 0 || (uint32_t)buf_ids[i] >= c->buf_count) return -1;
    }
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = c->desc_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &c->pipes[pipe_id].dsl,
    };
    VkDescriptorSet ds = VK_NULL_HANDLE;
    if (vkAllocateDescriptorSets(c->device, &dsai, &ds) != VK_SUCCESS) return -1;
    VkDescriptorBufferInfo dbis[16];
    VkWriteDescriptorSet writes[16];
    for (uint32_t i = 0; i < count; ++i) {
        dbis[i] = (VkDescriptorBufferInfo){
            .buffer = c->bufs[buf_ids[i]].buffer,
            .offset = 0,
            .range = VK_WHOLE_SIZE,
        };
        writes[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = ds,
            .dstBinding = i,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &dbis[i],
        };
    }
    vkUpdateDescriptorSets(c->device, count, writes, 0, NULL);
    c->sets[c->set_count] = ds;
    return (int32_t)(c->set_count++);
}

int mb_l0_begin(void *opaque) {
    MbCtx *c = (MbCtx *)opaque;
    if (!c) return -1;
    c->last_pipe = -1;
    if (vkResetCommandBuffer(c->cmd, 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    return vkBeginCommandBuffer(c->cmd, &bi) == VK_SUCCESS ? 0 : -1;
}

void mb_l0_dispatch_nb(void *opaque, int32_t pipe_id, int32_t set_id,
                       const void *pc, uint32_t pc_bytes, uint32_t gx, uint32_t gy, uint32_t gz) {
    MbCtx *c = (MbCtx *)opaque;
    if (!c || pipe_id < 0 || set_id < 0) return;
    if (pipe_id != c->last_pipe) {
        vkCmdBindPipeline(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipes[pipe_id].pipe);
        c->last_pipe = pipe_id;
    }
    vkCmdBindDescriptorSets(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipes[pipe_id].pl, 0, 1, &c->sets[set_id], 0, NULL);
    if (pc && pc_bytes > 0) {
        vkCmdPushConstants(c->cmd, c->pipes[pipe_id].pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes, pc);
    }
    vkCmdDispatch(c->cmd, gx, gy, gz);
}

void mb_l0_barrier(void *opaque) {
    MbCtx *c = (MbCtx *)opaque;
    if (!c) return;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    vkCmdPipelineBarrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
}

void mb_l0_dispatch(void *opaque, int32_t pipe_id, int32_t set_id,
                    const void *pc, uint32_t pc_bytes, uint32_t gx, uint32_t gy, uint32_t gz) {
    mb_l0_dispatch_nb(opaque, pipe_id, set_id, pc, pc_bytes, gx, gy, gz);
    mb_l0_barrier(opaque);
}

int mb_l0_submit_wait(void *opaque) {
    MbCtx *c = (MbCtx *)opaque;
    if (!c) return -1;
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    vkCmdPipelineBarrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    if (vkEndCommandBuffer(c->cmd) != VK_SUCCESS) return -1;
    if (vkResetFences(c->device, 1, &c->fence) != VK_SUCCESS) return -1;
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &c->cmd,
    };
    if (vkQueueSubmit(c->queue, 1, &si, c->fence) != VK_SUCCESS) return -1;
    uint64_t timeout_ms = 5000;
    const char *env_to = getenv("MB_TIMEOUT_MS");
    if (env_to && env_to[0]) {
        unsigned long long v = strtoull(env_to, NULL, 10);
        if (v >= 100) timeout_ms = (uint64_t)v;
    }
    VkResult wr = vkWaitForFences(c->device, 1, &c->fence, VK_TRUE, timeout_ms * 1000000ULL);
    if (wr == VK_SUCCESS) return 0;
    if (wr == VK_TIMEOUT) {
        fprintf(stderr, "[MB_L0] TIMEOUT: GPU fence did not complete within %llu ms\n", (unsigned long long)timeout_ms);
        fflush(stderr);
        return -2;
    }
    fprintf(stderr, "[MB_L0] vkWaitForFences failed: %d\n", (int)wr);
    fflush(stderr);
    return -1;
}

void mb_l0_ts_reset(void *opaque, uint32_t count) {
    MbCtx *c = (MbCtx *)opaque;
    if (!c || !c->qpool) return;
    vkCmdResetQueryPool(c->cmd, c->qpool, 0, count);
}

void mb_l0_ts(void *opaque, uint32_t idx) {
    MbCtx *c = (MbCtx *)opaque;
    if (!c || !c->qpool) return;
    vkCmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, c->qpool, idx);
}

int mb_l0_ts_read(void *opaque, uint32_t count, double *out_ms) {
    MbCtx *c = (MbCtx *)opaque;
    if (!c || !c->qpool || count == 0) return -1;
    uint64_t vals[64];
    if (count > 64) count = 64;
    if (vkGetQueryPoolResults(c->device, c->qpool, 0, count, count * sizeof(uint64_t), vals, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) {
        return -1;
    }
    uint64_t t0 = vals[0];
    for (uint32_t i = 0; i < count; ++i) {
        uint64_t dt = (vals[i] - t0) & c->ts_mask;
        out_ms[i] = (double)dt * (double)c->ts_period * 1e-6;
    }
    return 0;
}
