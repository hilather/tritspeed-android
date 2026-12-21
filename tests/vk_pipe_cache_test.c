#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "../engine/vulkan_m1/vk_pipe_cache.h"

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

int main(void) {
    char dir_tmpl[] = "/tmp/tf_pcache_test_XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    CHECK(dir != NULL, "mkdtemp");

    char path[1024];
    snprintf(path, sizeof(path), "%s/pipelines.bin", dir);

    TfPipeCacheKey key;
    memset(&key, 0, sizeof(key));
    key.vendor_id = 0x5143;
    key.device_id = 0x44050000;
    key.driver_version = 0x8034a013u;
    for (int i = 0; i < TF_PIPE_CACHE_UUID_LEN; ++i) key.uuid[i] = (uint8_t)(0xA0 + i);
    key.spv_hash = 0x123456789ABCDEF0ULL;
    key.pipe_count = 71;

    /* 1. Missing file falls back cleanly */
    uint8_t *got = NULL;
    size_t got_sz = 0;
    CHECK(tf_pipe_cache_load(path, &key, &got, &got_sz) == 0, "missing file returns 0");
    CHECK(got == NULL && got_sz == 0, "missing file leaves out null");

    /* 2. Save + round-trip load */
    uint8_t payload[256];
    for (size_t i = 0; i < sizeof(payload); ++i) payload[i] = (uint8_t)(i * 37u + 11u);
    CHECK(tf_pipe_cache_save(dir, path, &key, payload, sizeof(payload)) == 1, "save succeeds");

    CHECK(tf_pipe_cache_load(path, &key, &got, &got_sz) == 1, "round-trip load succeeds");
    CHECK(got != NULL && got_sz == sizeof(payload), "round-trip size matches");
    CHECK(memcmp(got, payload, sizeof(payload)) == 0, "round-trip bytes match");
    free(got);

    /* 3. Any key field mismatch falls back silently */
    TfPipeCacheKey bad = key;
    bad.driver_version += 1;
    CHECK(tf_pipe_cache_load(path, &bad, &got, &got_sz) == 0 && got == NULL, "driver_version mismatch");

    bad = key;
    bad.uuid[7] ^= 0x01;
    CHECK(tf_pipe_cache_load(path, &bad, &got, &got_sz) == 0 && got == NULL, "uuid mismatch");

    bad = key;
    bad.spv_hash ^= 0x1ULL;
    CHECK(tf_pipe_cache_load(path, &bad, &got, &got_sz) == 0 && got == NULL, "spv_hash mismatch");

    bad = key;
    bad.pipe_count += 1;
    CHECK(tf_pipe_cache_load(path, &bad, &got, &got_sz) == 0 && got == NULL, "pipe_count mismatch");

    /* 4. Corrupted payload byte fails checksum and falls back */
    int fd = open(path, O_RDWR);
    CHECK(fd >= 0, "open for corrupt test");
    uint8_t flipped = payload[42] ^ 0xFFu;
    CHECK(pwrite(fd, &flipped, 1, (off_t)(sizeof(TfPipeCacheHdr) + 42)) == 1, "pwrite corrupt byte");
    close(fd);
    CHECK(tf_pipe_cache_load(path, &key, &got, &got_sz) == 0 && got == NULL, "corrupt byte rejected");

    /* 5. Truncated file falls back */
    CHECK(tf_pipe_cache_save(dir, path, &key, payload, sizeof(payload)) == 1, "resave before truncate");
    CHECK(truncate(path, (off_t)(sizeof(TfPipeCacheHdr) + 10)) == 0, "truncate file");
    CHECK(tf_pipe_cache_load(path, &key, &got, &got_sz) == 0 && got == NULL, "truncated file rejected");

    /* 6. Empty payload refused */
    CHECK(tf_pipe_cache_save(dir, path, &key, payload, 0) == 0, "empty payload refused");

    /* 7. Default fallback directory resolution + TF_VK_PIPELINE_CACHE=0 override */
    char resolved[1024];
    unsetenv("TF_VK_PIPELINE_CACHE");
    setenv("TF_VK_PIPELINE_CACHE_DIR", dir, 1);
    CHECK(tf_pipe_cache_resolve_dir(resolved, sizeof(resolved)) == 1, "explicit env dir resolves");
    CHECK(strcmp(resolved, dir) == 0, "explicit env dir matches");

    unsetenv("TF_VK_PIPELINE_CACHE_DIR");
    CHECK(tf_pipe_cache_resolve_dir(resolved, sizeof(resolved)) == 1 && resolved[0] != '\0',
          "default fallback resolves writable dir when env unset");

    setenv("TF_VK_PIPELINE_CACHE", "0", 1);
    CHECK(tf_pipe_cache_resolve_dir(resolved, sizeof(resolved)) == 0, "TF_VK_PIPELINE_CACHE=0 disables cache");
    unsetenv("TF_VK_PIPELINE_CACHE");

    unlink(path);
    rmdir(dir);
    printf("vk_pipe_cache_test: OK\n");
    return 0;
}
