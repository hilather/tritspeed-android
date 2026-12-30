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

/* Feeds an external skin or battery temperature reading (Celsius) into the native thermal pacer
 * (e.g. from Android's Pace.Monitor via JNI when sysfs thermal zones are SELinux-blocked).
 * Pass NaN or <= -100.0f to clear. Thread-safe. */
void tf_vk_adpf_set_temp_c(float temp_c);

/* Opaque handle for an active generation's ADPF hint session, CPU affinity, and thermal pacing state. */
typedef struct TfVkAdpfSession TfVkAdpfSession;

/* Starts an ADPF hint session for the calling decode thread + optional extra worker TIDs, applies
 * optional decode-thread CPU pinning (TF_VK_PIN_DECODE), and configures optional step/thermal pacing.
 * Returns NULL immediately with zero overhead when all ADPF, pinning, and native pacing switches are off. */
TfVkAdpfSession *tf_vk_adpf_begin(const int32_t *extra_tids, size_t extra_count);

/* Updates thermal state, ADPF power-efficiency, and auto-pinning after a prompt prefill chunk without
 * polluting the decode step EMA. Returns the recommended inter-chunk pause in nanoseconds (0 = none). */
uint64_t tf_vk_adpf_report_prefill_chunk(TfVkAdpfSession *s,
                                         int64_t chunk_start_ns,
                                         int64_t chunk_wall_ns,
                                         uint32_t tokens_in_chunk);

/* Reports a completed decode step's monotonic start timestamp, wall compute duration, CPU duration,
 * GPU duration, emitted tokens, and current pace cap (0 = uncapped). Updates thermal power-efficiency,
 * auto-pinning, and closed-loop / fixed step pacing. */
void tf_vk_adpf_report_step(TfVkAdpfSession *s,
                            int64_t step_start_ns,
                            int64_t step_wall_ns,
                            int64_t cpu_ns,
                            int64_t gpu_ns,
                            uint32_t tokens_emitted,
                            float pace_tps);

/* Returns the inter-step sleep duration in nanoseconds recommended by the most recent
 * tf_vk_adpf_report_step() call (0 when no step sleep is requested or s is NULL). */
uint64_t tf_vk_adpf_step_sleep_ns(TfVkAdpfSession *s);

/* Closes the ADPF session, restores the decode thread's original CPU affinity, and logs summary stats. */
void tf_vk_adpf_end(TfVkAdpfSession *s);

#ifdef __cplusplus
}
#endif

#endif /* TF_VK_ADPF_H */
