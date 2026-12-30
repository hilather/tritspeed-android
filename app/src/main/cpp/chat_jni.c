#include <jni.h>
#include <dlfcn.h>
#include <stdlib.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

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
typedef void (*tf_vk_chat_set_temp_c_fn)(float);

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

static tf_vk_chat_set_temp_c_fn resolve_set_temp_c_fn(void) {
    return (tf_vk_chat_set_temp_c_fn)dlsym(RTLD_DEFAULT, "tf_vk_chat_set_temp_c");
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

JNIEXPORT void JNICALL Java_com_thinkoff_tensorfold_EngineBridge_setTempCNative(JNIEnv*e,jclass c,jfloat tempC){
    (void)e;
    (void)c;
    tf_vk_chat_set_temp_c_fn fn = resolve_set_temp_c_fn();
    if (fn) fn((float)tempC);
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
