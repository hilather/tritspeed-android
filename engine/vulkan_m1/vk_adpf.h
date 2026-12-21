#ifndef TF_VK_ADPF_H
#define TF_VK_ADPF_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Returns the current Linux thread ID (SYS_gettid) for ADPF thread registration. */
int32_t tf_vk_adpf_current_tid(void);

/* Pins the calling expert I/O worker thread according to TF_VK_PIN_IO (default: off). */
void tf_vk_adpf_pin_io_worker(void);

/* Opaque handle for an active generation's ADPF hint session + saved decode-thread CPU affinity. */
typedef struct TfVkAdpfSession TfVkAdpfSession;

/* Starts an ADPF hint session for the calling decode thread + optional extra worker TIDs, and applies
 * optional decode-thread CPU pinning (TF_VK_PIN_DECODE). Never fails generation; returns NULL only on OOM. */
TfVkAdpfSession *tf_vk_adpf_begin(const int32_t *extra_tids, size_t extra_count);

/* Reports a completed decode step's monotonic start timestamp, wall duration, CPU duration, GPU duration,
 * emitted tokens, and current pace cap (0 = uncapped). Updates thermal power-efficiency and auto-pinning. */
void tf_vk_adpf_report_step(TfVkAdpfSession *s,
                            int64_t step_start_ns,
                            int64_t step_wall_ns,
                            int64_t cpu_ns,
                            int64_t gpu_ns,
                            uint32_t tokens_emitted,
                            float pace_tps);

/* Closes the ADPF session, restores the decode thread's original CPU affinity, and logs summary stats. */
void tf_vk_adpf_end(TfVkAdpfSession *s);

#ifdef __cplusplus
}
#endif

#endif /* TF_VK_ADPF_H */
