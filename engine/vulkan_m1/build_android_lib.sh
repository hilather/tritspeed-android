#!/bin/sh
# Builds libtensorfold_vulkan.so (arm64, Android API 28) and fold8-vk-chat, a command-line chat over the same C ABI.
set -eu
. "$(dirname -- "$0")/toolchain.sh"
CLANG28="$TOOL/bin/aarch64-linux-android28-clang"
LIB28="$SYSROOT/usr/lib/aarch64-linux-android/28"

compile_shaders
write_libc 28 "$VK_OUT_DIR/libc28.txt"

"$CLANG28" -O3 -fPIC -c "$ROOT/vulkan_m1/vk_layer0.c" -o "$VK_OUT_DIR/vk_layer0_pic.o"
"$CLANG28" -O3 -fPIC -march=armv8.2-a+fp16 -c "$ROOT/vulkan_m1/vk_hmx_bridge.c" -o "$VK_OUT_DIR/vk_hmx_bridge_pic.o"
"$CLANG28" -O3 -fPIC -ffp-contract=off -c "$ROOT/vulkan_m1/ts_int8_ref.c" -o "$VK_OUT_DIR/ts_int8_ref_pic.o"
"$CLANG28" -O3 -fPIC -ffp-contract=off -march=armv8.2-a+fp16+dotprod -c "$ROOT/vulkan_m1/ts_cpu_int8.c" -o "$VK_OUT_DIR/ts_cpu_int8_pic.o"
"$CLANG28" -O3 -fPIC -ffp-contract=off -c "$ROOT/vulkan_m1/ts_hmx_int8.c" -o "$VK_OUT_DIR/ts_hmx_int8_pic.o"

"$ZIG" build-lib -dynamic --name tensorfold_vulkan -O ReleaseFast \
  -target aarch64-linux-android \
  -mcpu baseline \
  --libc "$VK_OUT_DIR/libc28.txt" \
  -I "$ROOT/vulkan_m1" \
  -I "$SYSROOT/usr/include" \
  -L "$LIB28" \
  -lc -lvulkan -lm \
  "$VK_OUT_DIR/vk_layer0_pic.o" \
  "$VK_OUT_DIR/vk_hmx_bridge_pic.o" \
  "$VK_OUT_DIR/ts_int8_ref_pic.o" \
  "$VK_OUT_DIR/ts_cpu_int8_pic.o" \
  "$VK_OUT_DIR/ts_hmx_int8_pic.o" \
  --dep qwen4 --dep hybrid_ngram --dep tokenizer --dep template \
  -Mroot="$ROOT/vulkan_m1/vk_android_chat.zig" \
  --dep core --dep hybrid_ngram --dep sys \
  -Mqwen4="$ROOT/zig/qwen4_family.zig" \
  -Mhybrid_ngram="$ROOT/zig/src/families/flashnext/ngram_geometry.zig" \
  --dep checkpoint_eos \
  -Mtokenizer="$ROOT/zig/src/core/tokenizer/tokenizer.zig" \
  -Mcheckpoint_eos="$ROOT/zig/src/core/tokenizer/eos.zig" \
  --dep sys \
  -Mtemplate="$ROOT/zig/src/core/template/template.zig" \
  --dep bf16_round --dep sys --dep profile --dep save_guard --dep checkpoint_config \
  -Mcore="$ROOT/zig/src/core/root.zig" \
  -Mbf16_round="$ROOT/zig/src/core/bf16_round.zig" \
  -Msys="$ROOT/zig/src/platform/sys.zig" \
  -Mprofile="$ROOT/zig/src/core/profile.zig" \
  -Msave_guard="$ROOT/zig/src/core/save_guard.zig" \
  -Mcheckpoint_config="$ROOT/zig/src/core/checkpoint_config.zig" \
  -z max-page-size=16384 -z common-page-size=16384 \
  -femit-bin="$VK_OUT_DIR/libtensorfold_vulkan.so"

# A small command-line chat that calls the library the way an app's JNI bridge does: one process, one turn per argument.
cat > "$VK_OUT_DIR/chat_cli.c" <<'CLI'
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <unistd.h>
extern int tf_chat_generate_messages(const char*, const uint8_t*, size_t, void(*)(void*, const uint8_t*, size_t), void*);
extern int64_t tf_vk_state_save(const char*);
extern int64_t tf_vk_state_load(const char*);
extern int64_t tf_vk_state_load_status(void);
static size_t prev_len = 0;
static void on_tok(void *opaque, const uint8_t *bytes, size_t n) {
    (void)opaque;
    if (n > prev_len) {
        fwrite(bytes + prev_len, 1, n - prev_len, stdout);
        fflush(stdout);
    }
    prev_len = n;
}
int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: fold8-vk-chat <model_dir> <messages_json> [messages_json_turn2]\n"); return 2; }
    const char *td = getenv("TF_VK_TURN_DELAY_S");
    unsigned turn_delay = (td && atoi(td) > 0) ? (unsigned)atoi(td) : 0u;
    /* TF_VK_STATE_LOAD / TF_VK_STATE_SAVE: restore a saved reading state before the first turn, save after the last. */
    const char *sl = getenv("TF_VK_STATE_LOAD");
    if (sl && *sl) fprintf(stderr, "VK_CLI_STATE_LOAD rc=%lld\n", (long long)tf_vk_state_load(sl));
    for (int i = 2; i < argc; ++i) {
        if (i > 2 && turn_delay > 0) sleep(turn_delay);
        prev_len = 0;
        fprintf(stderr, "\n=== TURN %d ===\n", i - 1);
        int rc = tf_chat_generate_messages(argv[1], (const uint8_t*)argv[i], strlen(argv[i]), on_tok, NULL);
        fprintf(stdout, "\n");
        if (rc != 0) return rc;
    }
    const char *ss = getenv("TF_VK_STATE_SAVE");
    if (sl && *sl) fprintf(stderr, "VK_CLI_STATE_LOAD_STATUS %lld\n", (long long)tf_vk_state_load_status());
    if (ss && *ss) fprintf(stderr, "VK_CLI_STATE_SAVE rc=%lld\n", (long long)tf_vk_state_save(ss));
    return 0;
}
CLI

"$CLANG28" -O2 "$VK_OUT_DIR/chat_cli.c" \
  -L "$VK_OUT_DIR" -ltensorfold_vulkan -Wl,-rpath,'$ORIGIN' \
  -o "$VK_OUT_DIR/fold8-vk-chat"

ls -lh "$VK_OUT_DIR/libtensorfold_vulkan.so" "$VK_OUT_DIR/fold8-vk-chat"
