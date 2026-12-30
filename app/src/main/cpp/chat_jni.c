#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <jni.h>
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>

typedef struct {
    uint32_t generated;
    uint32_t decode_ms;
    uint32_t prefill_tokens;
    uint32_t prefill_ms;
    uint32_t mtp_accepted;
    uint32_t mtp_drafted;
    uint64_t cache_hits;
    uint64_t cache_misses;
    float first256_tps;
    float last256_tps;
    float pace_tps;
    uint32_t pinned_slots;
    uint32_t cache_slots;
    /* Section 4.4: prompt reading progress (zeroed when engine does not populate them yet). */
    uint32_t prompt_tokens_done;
    uint32_t prompt_tokens_total;
    /* Actual prompt-reading backend: 1 = Hexagon NPU, 0 = Vulkan GPU. */
    uint32_t prefill_npu;
    uint32_t _pad_npu;
    /* Guard padding against future engine struct extensions. */
    uint64_t _reserved[3];
} TfStats;

extern int tf_vk_chat_generate_messages(const char*,const uint8_t*,size_t,void(*)(void*,const uint8_t*,size_t),void*);
extern void tf_vk_chat_stop(void);
extern void tf_vk_chat_set_pace(float tps);
extern void tf_vk_chat_stats(TfStats *out);
extern int tf_chat_generate_messages(const char*,const uint8_t*,size_t,void(*)(void*,const uint8_t*,size_t),void*);
extern void tf_chat_stop(void);

typedef int (*tf_vk_caps_fn)(const char*, uint8_t*, size_t);
typedef int64_t (*tf_vk_count_tokens_fn)(const char*, const uint8_t*, size_t);
typedef void (*tf_vk_trim_memory_fn)(int);
typedef int64_t (*tf_vk_state_save_fn)(const char*);
typedef int64_t (*tf_vk_state_load_fn)(const char*);
typedef int64_t (*tf_vk_state_load_status_fn)(void);
typedef void (*tf_vk_chat_set_read_pace_fn)(uint32_t);

static tf_vk_caps_fn resolve_caps_fn(void) {
    return (tf_vk_caps_fn)dlsym(RTLD_DEFAULT, "tf_vk_caps");
}

static tf_vk_count_tokens_fn resolve_count_tokens_fn(void) {
    return (tf_vk_count_tokens_fn)dlsym(RTLD_DEFAULT, "tf_vk_count_tokens");
}

static tf_vk_trim_memory_fn resolve_trim_memory_fn(void) {
    return (tf_vk_trim_memory_fn)dlsym(RTLD_DEFAULT, "tf_vk_trim_memory");
}

static tf_vk_state_save_fn resolve_state_save_fn(void) {
    return (tf_vk_state_save_fn)dlsym(RTLD_DEFAULT, "tf_vk_state_save");
}

static tf_vk_state_load_fn resolve_state_load_fn(void) {
    return (tf_vk_state_load_fn)dlsym(RTLD_DEFAULT, "tf_vk_state_load");
}

static tf_vk_state_load_status_fn resolve_state_load_status_fn(void) {
    return (tf_vk_state_load_status_fn)dlsym(RTLD_DEFAULT, "tf_vk_state_load_status");
}

static tf_vk_chat_set_read_pace_fn resolve_set_read_pace_fn(void) {
    return (tf_vk_chat_set_read_pace_fn)dlsym(RTLD_DEFAULT, "tf_vk_chat_set_read_pace");
}

typedef struct {JNIEnv *env; jobject stream; jmethodID method;} Callback;
static void output(void *opaque,const uint8_t *bytes,size_t n){Callback*c=opaque;JNIEnv*e=c->env;if((*e)->ExceptionCheck(e))return;jbyteArray a=(*e)->NewByteArray(e,(jsize)n);if(!a)return;(*e)->SetByteArrayRegion(e,a,0,(jsize)n,(const jbyte*)bytes);(*e)->CallVoidMethod(e,c->stream,c->method,a);(*e)->DeleteLocalRef(e,a);}

JNIEXPORT void JNICALL Java_com_thinkoff_tensorfold_EngineBridge_generateNative(JNIEnv*e,jclass cls,jstring model,jbyteArray prompt,jobject stream){(void)cls;const char*m=(*e)->GetStringUTFChars(e,model,0);if(!m)return;jbyte*p=(*e)->GetByteArrayElements(e,prompt,0);if(!p){(*e)->ReleaseStringUTFChars(e,model,m);return;}jclass sc=(*e)->GetObjectClass(e,stream);jmethodID method=(*e)->GetMethodID(e,sc,"token","([B)V");if(!method)goto done;Callback c={e,stream,method};size_t plen=(size_t)(*e)->GetArrayLength(e,prompt);int code=-2;const char*dis=getenv("TF_DISABLE_VULKAN");if(!dis||dis[0]!='1'){code=tf_vk_chat_generate_messages(m,(const uint8_t*)p,plen,output,&c);}if(code==-2){setenv("TF_CPU_EXPERT_POOL_BYTES","67108864",1);setenv("TF_QWEN4_RESIDENT_Q8","1",1);setenv("TF_CPU_THREADS","6",1);code=tf_chat_generate_messages(m,(const uint8_t*)p,plen,output,&c);}if(code&&!(*e)->ExceptionCheck(e)){jclass err=(*e)->FindClass(e,"java/lang/IllegalStateException");(*e)->ThrowNew(e,err,"TensorFold generation failed; check model files and memory");}done:(*e)->DeleteLocalRef(e,sc);(*e)->ReleaseByteArrayElements(e,prompt,p,JNI_ABORT);(*e)->ReleaseStringUTFChars(e,model,m);}

JNIEXPORT void JNICALL Java_com_thinkoff_tensorfold_EngineBridge_stopNative(JNIEnv*e,jclass c){(void)e;(void)c;tf_vk_chat_stop();tf_chat_stop();}

JNIEXPORT void JNICALL Java_com_thinkoff_tensorfold_EngineBridge_resetNative(JNIEnv*e,jclass c){(void)e;(void)c;}

JNIEXPORT void JNICALL Java_com_thinkoff_tensorfold_EngineBridge_setPaceNative(JNIEnv*e,jclass c,jfloat tps){(void)e;(void)c;tf_vk_chat_set_pace((float)tps);}

JNIEXPORT void JNICALL Java_com_thinkoff_tensorfold_EngineBridge_setReadPaceNative(JNIEnv*e,jclass c,jint ms){
    (void)e;
    (void)c;
    tf_vk_chat_set_read_pace_fn fn = resolve_set_read_pace_fn();
    if (fn) fn((uint32_t)(ms > 0 ? ms : 0));
}

JNIEXPORT jlongArray JNICALL Java_com_thinkoff_tensorfold_EngineBridge_statsNative(JNIEnv*e,jclass c){
    (void)c;
    TfStats s = {0};
    tf_vk_chat_stats(&s);
    jlongArray out = (*e)->NewLongArray(e, 16);
    if (!out) return NULL;
    jlong vals[16];
    vals[0] = (jlong)s.generated;
    vals[1] = (jlong)s.decode_ms;
    vals[2] = (jlong)s.prefill_tokens;
    vals[3] = (jlong)s.prefill_ms;
    vals[4] = (jlong)s.mtp_accepted;
    vals[5] = (jlong)s.mtp_drafted;
    vals[6] = (jlong)s.cache_hits;
    vals[7] = (jlong)s.cache_misses;
    vals[8] = (jlong)(s.first256_tps * 1000.0f);
    vals[9] = (jlong)(s.last256_tps * 1000.0f);
    vals[10] = (jlong)(s.pace_tps * 1000.0f);
    vals[11] = (jlong)s.pinned_slots;
    vals[12] = (jlong)s.cache_slots;
    vals[13] = (jlong)s.prompt_tokens_done;
    vals[14] = (jlong)s.prompt_tokens_total;
    vals[15] = (jlong)s.prefill_npu;
    (*e)->SetLongArrayRegion(e, out, 0, 16, vals);
    return out;
}

JNIEXPORT jbyteArray JNICALL Java_com_thinkoff_tensorfold_EngineBridge_capsNative(JNIEnv*e,jclass c,jstring model){
    (void)c;
    if (!model) return NULL;
    tf_vk_caps_fn fn = resolve_caps_fn();
    if (!fn) return NULL;
    const char *m = (*e)->GetStringUTFChars(e, model, 0);
    if (!m) return NULL;
    uint8_t buf[4096];
    int n = fn(m, buf, sizeof(buf));
    (*e)->ReleaseStringUTFChars(e, model, m);
    if (n <= 0 || (size_t)n > sizeof(buf)) return NULL;
    jbyteArray out = (*e)->NewByteArray(e, (jsize)n);
    if (!out) return NULL;
    (*e)->SetByteArrayRegion(e, out, 0, (jsize)n, (const jbyte*)buf);
    return out;
}

JNIEXPORT jlong JNICALL Java_com_thinkoff_tensorfold_EngineBridge_countTokensNative(JNIEnv*e,jclass c,jstring model,jbyteArray messages){
    (void)c;
    if (!model || !messages) return (jlong)-1;
    tf_vk_count_tokens_fn fn = resolve_count_tokens_fn();
    if (!fn) return (jlong)-1;
    const char *m = (*e)->GetStringUTFChars(e, model, 0);
    if (!m) return (jlong)-1;
    jbyte *p = (*e)->GetByteArrayElements(e, messages, 0);
    if (!p) {
        (*e)->ReleaseStringUTFChars(e, model, m);
        return (jlong)-1;
    }
    size_t len = (size_t)(*e)->GetArrayLength(e, messages);
    int64_t count = fn(m, (const uint8_t*)p, len);
    (*e)->ReleaseByteArrayElements(e, messages, p, JNI_ABORT);
    (*e)->ReleaseStringUTFChars(e, model, m);
    return (jlong)count;
}

JNIEXPORT void JNICALL Java_com_thinkoff_tensorfold_EngineBridge_trimMemoryNative(JNIEnv*e,jclass c,jint level){
    (void)e;(void)c;
    tf_vk_trim_memory_fn fn = resolve_trim_memory_fn();
    if (fn) fn((int)level);
}

JNIEXPORT jlong JNICALL Java_com_thinkoff_tensorfold_EngineBridge_saveStateNative(JNIEnv*e,jclass c,jstring path){
    (void)c;
    if (!path) return (jlong)-1;
    tf_vk_state_save_fn fn = resolve_state_save_fn();
    if (!fn) return (jlong)INT64_MIN;
    const char *p = (*e)->GetStringUTFChars(e, path, 0);
    if (!p) return (jlong)-1;
    int64_t written = fn(p);
    (*e)->ReleaseStringUTFChars(e, path, p);
    return (jlong)written;
}

JNIEXPORT jlong JNICALL Java_com_thinkoff_tensorfold_EngineBridge_loadStateNative(JNIEnv*e,jclass c,jstring path){
    (void)c;
    if (!path) return (jlong)-1;
    tf_vk_state_load_fn fn = resolve_state_load_fn();
    if (!fn) return (jlong)INT64_MIN;
    const char *p = (*e)->GetStringUTFChars(e, path, 0);
    if (!p) return (jlong)-1;
    int64_t tokens = fn(p);
    (*e)->ReleaseStringUTFChars(e, path, p);
    return (jlong)tokens;
}

JNIEXPORT jlong JNICALL Java_com_thinkoff_tensorfold_EngineBridge_stateLoadStatusNative(JNIEnv*e,jclass c){
    (void)e;
    (void)c;
    tf_vk_state_load_status_fn fn = resolve_state_load_status_fn();
    if (!fn) return (jlong)INT64_MIN;
    return (jlong)fn();
}

/* Captures native stderr (Zig std.debug.print + C fprintf(stderr,...)) into both last_engine.log
 * and Android logcat (tag "tritspeed-engine") so Advanced Diagnostics can be shared without adb. */
typedef int (*android_log_write_fn)(int prio, const char *tag, const char *text);
static pthread_mutex_t g_log_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_log_started = 0;
static char g_log_path[512];
static int g_log_read_fd = -1;

static void *engine_log_thread(void *arg) {
    (void)arg;
    android_log_write_fn log_write = NULL;
    void *liblog = dlopen("liblog.so", RTLD_LAZY);
    if (liblog) {
        log_write = (android_log_write_fn)dlsym(liblog, "__android_log_write");
    }
    int out_fd = open(g_log_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    size_t written = 0;
    const size_t max_bytes = 512 * 1024;
    char buf[4096];
    char line[1024];
    size_t line_len = 0;
    for (;;) {
        ssize_t n = read(g_log_read_fd, buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        if (out_fd >= 0) {
            if (written + (size_t)n > max_bytes) {
                if (ftruncate(out_fd, 0) == 0) {
                    lseek(out_fd, 0, SEEK_SET);
                    written = 0;
                }
            }
            ssize_t w = write(out_fd, buf, (size_t)n);
            if (w > 0) written += (size_t)w;
        }
        for (ssize_t i = 0; i < n; i++) {
            char ch = buf[i];
            if (ch == '\n' || line_len + 1 >= sizeof(line)) {
                line[line_len] = '\0';
                if (line_len > 0 && log_write) {
                    log_write(4 /* ANDROID_LOG_INFO */, "tritspeed-engine", line);
                }
                line_len = 0;
            } else if (ch != '\r') {
                line[line_len++] = ch;
            }
        }
    }
    if (out_fd >= 0) close(out_fd);
    return NULL;
}

JNIEXPORT void JNICALL Java_com_thinkoff_tensorfold_EngineBridge_initEngineLogNative(JNIEnv *e, jclass c, jstring path) {
    (void)c;
    if (!path) return;
    const char *p = (*e)->GetStringUTFChars(e, path, 0);
    if (!p) return;
    pthread_mutex_lock(&g_log_mu);
    if (!g_log_started && p[0] != '\0' && strlen(p) < sizeof(g_log_path)) {
        int pfd[2];
        if (pipe(pfd) == 0) {
#ifdef F_SETPIPE_SZ
            /* Best-effort enlarge pipe so heavy diagnostic logs don't block stderr. */
            if (fcntl(pfd[1], F_SETPIPE_SZ, 1024 * 1024) < 0) {
                (void)fcntl(pfd[1], F_SETPIPE_SZ, 256 * 1024);
            }
#endif
            int saved_err = dup(STDERR_FILENO);
            strncpy(g_log_path, p, sizeof(g_log_path) - 1);
            g_log_path[sizeof(g_log_path) - 1] = '\0';
            g_log_read_fd = pfd[0];
            dup2(pfd[1], STDERR_FILENO);
            close(pfd[1]);
            setvbuf(stderr, NULL, _IOLBF, 0);
            pthread_t th;
            pthread_attr_t attr;
            pthread_attr_init(&attr);
            pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
            if (pthread_create(&th, &attr, engine_log_thread, NULL) == 0) {
                g_log_started = 1;
                if (saved_err >= 0) close(saved_err);
            } else {
                if (saved_err >= 0) {
                    dup2(saved_err, STDERR_FILENO);
                    close(saved_err);
                }
                close(pfd[0]);
                g_log_read_fd = -1;
            }
            pthread_attr_destroy(&attr);
        }
    }
    pthread_mutex_unlock(&g_log_mu);
    (*e)->ReleaseStringUTFChars(e, path, p);
}
