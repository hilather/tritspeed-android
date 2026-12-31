/* Host Vulkan test of the timeline decode step's synchronization (TF_VK_TIMELINE_STEP=1).
 *
 * Drives the real tf_vk_l0_tl_* functions from vk_layer0.c with the batch layout of stepPairTimeline:
 *   front:  x = seed
 *   A(k):   ys[hit]  = x + hit_list[k]      indirect, released by the CPU
 *   B(k):   ys[miss] = x + miss_list[k]     indirect, released by the CPU
 *           x        = ys[hit] + ys[miss]   combine + next front, read back by the CPU
 * The lists and the indirect grids are written by the host after vkQueueSubmit, as in the engine.
 *
 * Checks: (1) correct results; (2) no error from the Khronos validation layer with synchronization
 * validation on; (3) every batch opens with a barrier that publishes host writes and chains to the
 * batch's semaphore wait. A software driver cannot show a missing host-write barrier in its results and
 * the validation layer does not track host writes, so (3) is checked on the recorded Vulkan calls.
 * The negative control then drops the opening barriers and expects synchronization validation to object,
 * which proves that (2) can see a missing A -> B dependency.
 *
 * Exit 77 = skipped (no Vulkan device or no validation layer). */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_TRACK 256
static struct { VkCommandBuffer cb; int cmds, opens_ok; VkPipelineStageFlags src; } g_track[MAX_TRACK];
static int g_n_track, g_drop_opening, g_hazards, g_other_errors, g_bad_batches, g_waited_batches;
static VkDebugUtilsMessengerEXT g_msgr;
static VkSemaphore g_host_sem;       /* the semaphore signaled by vkSignalSemaphore */
static int g_host_sem_queue_signals; /* queue submissions that signal it: must stay 0 */

static int track(VkCommandBuffer cb) {
    for (int i = 0; i < g_n_track; ++i) if (g_track[i].cb == cb) return i;
    if (g_n_track == MAX_TRACK) { fprintf(stderr, "track table full\n"); exit(1); }
    g_track[g_n_track].cb = cb;
    return g_n_track++;
}

static VKAPI_ATTR VkBool32 VKAPI_CALL on_msg(VkDebugUtilsMessageSeverityFlagBitsEXT sev, VkDebugUtilsMessageTypeFlagsEXT type,
                                             const VkDebugUtilsMessengerCallbackDataEXT *d, void *user) {
    (void)sev; (void)type; (void)user;
    const char *id = d->pMessageIdName ? d->pMessageIdName : "";
    if (strncmp(id, "SYNC-HAZARD", 11) == 0) {
        if (g_hazards++ == 0 || !g_drop_opening) printf("  %s\n", id);
    } else if (strcmp(id, "VUID-VkSemaphoreSignalInfo-value-03259") == 0) {
        /* Layer false positive (seen with 1.3.275): it still counts earlier vkSignalSemaphore calls as pending
         * until a fence retires them, but a host signal has completed when the call returns (spec, "Signal
         * Operation Order"). The rule is about queue signals, which main() checks through g_host_sem_queue_signals. */
    } else {
        g_other_errors++;
        printf("  validation error: %s\n", d->pMessage);
    }
    return VK_FALSE;
}

static VkResult t_create_instance(const VkInstanceCreateInfo *ci, const VkAllocationCallbacks *a, VkInstance *out) {
    static const char *layer = "VK_LAYER_KHRONOS_validation";
    static const char *ext = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
    static const VkValidationFeatureEnableEXT en = VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT;
    VkValidationFeaturesEXT vf = { .sType = VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT,
                                   .enabledValidationFeatureCount = 1, .pEnabledValidationFeatures = &en };
    VkInstanceCreateInfo c2 = *ci;
    c2.pNext = &vf;
    c2.enabledLayerCount = 1;
    c2.ppEnabledLayerNames = &layer;
    c2.enabledExtensionCount = 1;
    c2.ppEnabledExtensionNames = &ext;
    VkResult r = vkCreateInstance(&c2, a, out);
    if (r != VK_SUCCESS) return r;
    PFN_vkCreateDebugUtilsMessengerEXT mk =
        (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(*out, "vkCreateDebugUtilsMessengerEXT");
    VkDebugUtilsMessengerCreateInfoEXT mi = {
        .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
        .messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
        .messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT,
        .pfnUserCallback = on_msg,
    };
    return mk ? mk(*out, &mi, NULL, &g_msgr) : VK_ERROR_EXTENSION_NOT_PRESENT;
}

static void t_destroy_instance(VkInstance i, const VkAllocationCallbacks *a) {
    PFN_vkDestroyDebugUtilsMessengerEXT rm =
        (PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(i, "vkDestroyDebugUtilsMessengerEXT");
    if (rm && g_msgr) rm(i, g_msgr, NULL);
    g_msgr = VK_NULL_HANDLE;
    vkDestroyInstance(i, a);
}

static VkResult t_begin(VkCommandBuffer cb, const VkCommandBufferBeginInfo *bi) {
    int t = track(cb);
    g_track[t].cmds = g_track[t].opens_ok = 0;
    g_track[t].src = 0;
    return vkBeginCommandBuffer(cb, bi);
}

static void t_barrier(VkCommandBuffer cb, VkPipelineStageFlags src, VkPipelineStageFlags dst, VkDependencyFlags df,
                      uint32_t nm, const VkMemoryBarrier *m, uint32_t nb, const VkBufferMemoryBarrier *b,
                      uint32_t ni, const VkImageMemoryBarrier *im) {
    int t = track(cb);
    if (g_track[t].cmds++ == 0) {
        const VkPipelineStageFlags dst_need = VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        const VkAccessFlags acc_need = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
        g_track[t].src = src;
        g_track[t].opens_ok = nm == 1 && (src & VK_PIPELINE_STAGE_HOST_BIT) && (m->srcAccessMask & VK_ACCESS_HOST_WRITE_BIT) &&
                              (dst & dst_need) == dst_need && (m->dstAccessMask & acc_need) == acc_need;
        if (g_drop_opening) return;
    }
    vkCmdPipelineBarrier(cb, src, dst, df, nm, m, nb, b, ni, im);
}

static void t_dispatch_ind(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off) {
    g_track[track(cb)].cmds++;
    vkCmdDispatchIndirect(cb, b, off);
}

static void t_dispatch(VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z) {
    g_track[track(cb)].cmds++;
    vkCmdDispatch(cb, x, y, z);
}

static VkResult t_submit(VkQueue q, uint32_t n, const VkSubmitInfo *si, VkFence f) {
    for (uint32_t i = 0; i < n; ++i) {
        int t = track(si[i].pCommandBuffers[0]);
        for (uint32_t s = 0; s < si[i].signalSemaphoreCount; ++s) {
            if (si[i].pSignalSemaphores[s] == g_host_sem) g_host_sem_queue_signals++;
        }
        if (si[i].waitSemaphoreCount == 0) continue;
        g_host_sem = si[i].pWaitSemaphores[0];
        g_waited_batches++;
        /* The wait and the opening barrier form a dependency chain only through a stage they share. */
        if (!g_track[t].opens_ok || !(si[i].pWaitDstStageMask[0] & g_track[t].src)) g_bad_batches++;
    }
    return vkQueueSubmit(q, n, si, f);
}

#define vkCreateInstance t_create_instance
#define vkDestroyInstance t_destroy_instance
#define vkBeginCommandBuffer t_begin
#define vkCmdPipelineBarrier t_barrier
#define vkCmdDispatchIndirect t_dispatch_ind
#define vkCmdDispatch t_dispatch
#define vkQueueSubmit t_submit
#include "../engine/vulkan_m1/vk_layer0.c"

static const uint32_t k_spv[] =
#include "vk_timeline_sync_test.spv.inc"
;

enum { N = 4096, LAYERS = 40, STEPS = 3 };
#define REQ(e) do { if (!(e)) { printf("FAIL line %d: %s\n", __LINE__, #e); return 1; } } while (0)

static int run(int drop_opening) {
    g_drop_opening = drop_opening;
    g_n_track = g_hazards = g_other_errors = g_bad_batches = g_waited_batches = 0;
    g_host_sem_queue_signals = 0;
    g_host_sem = VK_NULL_HANDLE;
    const TfVkSpv spv = { k_spv, sizeof(k_spv), 3, 12 };
    void *vk = tf_vk_l0_open(&spv, 1);
    if (!vk) return 77;
    if (!tf_vk_l0_has_timeline(vk)) { tf_vk_l0_close(vk); return 77; }

    uint32_t *seed, *x, *ys, *hit, *miss, *ind;
    const int32_t b_seed = tf_vk_l0_alloc(vk, N * 4, (void **)&seed);
    const int32_t b_x = tf_vk_l0_alloc(vk, N * 4, (void **)&x);
    const int32_t b_ys = tf_vk_l0_alloc(vk, 2 * N * 4, (void **)&ys);
    const int32_t b_hit = tf_vk_l0_alloc(vk, N * 4, (void **)&hit);
    const int32_t b_miss = tf_vk_l0_alloc(vk, N * 4, (void **)&miss);
    const int32_t b_ind = tf_vk_l0_alloc(vk, LAYERS * 32, (void **)&ind);
    REQ(b_seed >= 0 && b_x >= 0 && b_ys >= 0 && b_hit >= 0 && b_miss >= 0 && b_ind >= 0);
    const int32_t s_front = tf_vk_l0_make_set(vk, 0, (int32_t[]){ b_seed, b_seed, b_x }, 3);
    const int32_t s_hit = tf_vk_l0_make_set(vk, 0, (int32_t[]){ b_x, b_hit, b_ys }, 3);
    const int32_t s_miss = tf_vk_l0_make_set(vk, 0, (int32_t[]){ b_x, b_miss, b_ys }, 3);
    const int32_t s_comb = tf_vk_l0_make_set(vk, 0, (int32_t[]){ b_ys, b_ys, b_x }, 3);
    REQ(s_front >= 0 && s_hit >= 0 && s_miss >= 0 && s_comb >= 0);
    const uint32_t pc0[3] = { 0, 0, 0 }, pc_miss[3] = { 0, 0, N }, pc_comb[3] = { 0, N, 0 };

    for (uint32_t step = 0; step < STEPS; ++step) {
        for (uint32_t i = 0; i < N; ++i) seed[i] = i + step;
        memset(ind, 0, LAYERS * 32);
        uint32_t nb = 0;
        REQ(tf_vk_l0_tl_begin_batch(vk, nb++, 0, 1) == 0);
        tf_vk_l0_dispatch(vk, 0, s_front, pc0, 12, N / 64, 1, 1);
        REQ(tf_vk_l0_tl_end_batch(vk, 1) == 0);
        for (uint32_t k = 0; k < LAYERS; ++k) {
            REQ(tf_vk_l0_tl_begin_batch(vk, nb++, 2 * k + 1, 0) == 0);
            tf_vk_l0_dispatch_ind_nb(vk, 0, s_hit, pc0, 12, b_ind, k * 32);
            REQ(tf_vk_l0_tl_end_batch(vk, 0) == 0);
            REQ(tf_vk_l0_tl_begin_batch(vk, nb++, 2 * k + 2, k + 2) == 0);
            tf_vk_l0_dispatch_ind(vk, 0, s_miss, pc_miss, 12, b_ind, k * 32 + 16);
            tf_vk_l0_dispatch(vk, 0, s_comb, pc_comb, 12, N / 64, 1, 1);
            REQ(tf_vk_l0_tl_end_batch(vk, 1) == 0);
        }
        uint64_t cpu = 0, gpu = 0;
        REQ(tf_vk_l0_tl_submit(vk, nb, &cpu, &gpu) == 0);
        REQ(tf_vk_l0_tl_wait_gpu(vk, gpu + 1) == 0);
        uint32_t want = 2 * (7 + step); /* x[7] */
        for (uint32_t k = 0; k < LAYERS; ++k) {
            const uint32_t got = x[7];
            if (!drop_opening) REQ(got == want);
            for (uint32_t i = 0; i < N; ++i) hit[i] = got + k;
            memcpy(&ind[k * 8], (uint32_t[]){ N / 64, 1, 1, 0 }, 16);
            /* Odd layers release A first and fill the miss list while A may be running. */
            if (k & 1) REQ(tf_vk_l0_tl_signal_cpu(vk, cpu + 2 * k + 1) == 0);
            for (uint32_t i = 0; i < N; ++i) miss[i] = step + 3 * k;
            memcpy(&ind[k * 8 + 4], (uint32_t[]){ N / 64, 1, 1, 0 }, 16);
            REQ(tf_vk_l0_tl_signal_cpu(vk, cpu + 2 * k + 2) == 0);
            REQ(tf_vk_l0_tl_wait_gpu(vk, gpu + k + 2) == 0);
            want = (want + want + k) + (want + step + 3 * k);
        }
        if (!drop_opening) REQ(x[7] == want);
        REQ(tf_vk_l0_tl_finish(vk) == 0);
    }
    tf_vk_l0_close(vk);
    return 0;
}

int main(void) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    int r = run(0);
    if (r == 77) { printf("SKIP: no Vulkan device with timeline semaphores and VK_LAYER_KHRONOS_validation\n"); return 77; }
    if (r != 0) return 1;
    printf("[timeline step] waited batches=%d bad openings=%d hazards=%d other errors=%d queue signals of the host semaphore=%d\n",
           g_waited_batches, g_bad_batches, g_hazards, g_other_errors, g_host_sem_queue_signals);
    const int ok = g_waited_batches == STEPS * LAYERS * 2 && g_bad_batches == 0 && g_hazards == 0 && g_other_errors == 0 &&
                   g_host_sem_queue_signals == 0;
    if (run(1) != 0) return 1;
    printf("[control: opening barriers dropped] hazards=%d (must be > 0)\n", g_hazards);
    const int control = g_hazards > 0;
    printf("%s\n", ok && control ? "TIMELINE SYNC TEST PASSED" : "TIMELINE SYNC TEST FAILED");
    return ok && control ? 0 : 1;
}
