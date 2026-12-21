#ifndef TF_VK_PIPE_CACHE_H
#define TF_VK_PIPE_CACHE_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

#define TF_PIPE_CACHE_MAGIC_LEN 8
#define TF_PIPE_CACHE_UUID_LEN 16
#define TF_PIPE_CACHE_MAX_BYTES (64u * 1024u * 1024u)

typedef struct {
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t driver_version;
    uint8_t  uuid[TF_PIPE_CACHE_UUID_LEN];
    uint64_t spv_hash;
    uint32_t pipe_count;
} TfPipeCacheKey;

typedef struct {
    uint8_t  magic[TF_PIPE_CACHE_MAGIC_LEN];
    uint32_t header_bytes;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t driver_version;
    uint8_t  uuid[TF_PIPE_CACHE_UUID_LEN];
    uint64_t spv_hash;
    uint32_t pipe_count;
    uint32_t data_bytes;
    uint64_t data_hash;
} TfPipeCacheHdr;

static inline uint64_t tf_fnv1a64_init(void) {
    return 14695981039346656037ULL;
}

static inline uint64_t tf_fnv1a64_update(uint64_t h, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline uint64_t tf_fnv1a64_u32(uint64_t h, uint32_t v) {
    uint8_t b[4] = {
        (uint8_t)(v & 0xffu),
        (uint8_t)((v >> 8) & 0xffu),
        (uint8_t)((v >> 16) & 0xffu),
        (uint8_t)((v >> 24) & 0xffu),
    };
    return tf_fnv1a64_update(h, b, sizeof(b));
}

static inline int tf_read_full(int fd, uint8_t *dst, size_t n) {
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(fd, dst + got, n - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (r == 0) return 0;
        got += (size_t)r;
    }
    return 1;
}

static inline int tf_write_full(int fd, const uint8_t *src, size_t n) {
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = write(fd, src + sent, n - sent);
        if (w < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (w == 0) return 0;
        sent += (size_t)w;
    }
    return 1;
}

static inline int tf_pipe_cache_hdr_matches(const TfPipeCacheHdr *hdr, const TfPipeCacheKey *key, uint64_t file_size) {
    static const uint8_t MAGIC[TF_PIPE_CACHE_MAGIC_LEN] = { 'T','F','V','K','P','C','0','1' };
    if (memcmp(hdr->magic, MAGIC, TF_PIPE_CACHE_MAGIC_LEN) != 0) return 0;
    if (hdr->header_bytes != (uint32_t)sizeof(TfPipeCacheHdr)) return 0;
    if (hdr->vendor_id != key->vendor_id) return 0;
    if (hdr->device_id != key->device_id) return 0;
    if (hdr->driver_version != key->driver_version) return 0;
    if (memcmp(hdr->uuid, key->uuid, TF_PIPE_CACHE_UUID_LEN) != 0) return 0;
    if (hdr->spv_hash != key->spv_hash) return 0;
    if (hdr->pipe_count != key->pipe_count) return 0;
    if (hdr->data_bytes == 0 || hdr->data_bytes > TF_PIPE_CACHE_MAX_BYTES) return 0;
    if (file_size != (uint64_t)sizeof(TfPipeCacheHdr) + (uint64_t)hdr->data_bytes) return 0;
    return 1;
}

/* Loads and validates a persisted pipeline cache blob. Returns 1 on valid match (caller frees *out_data),
 * or 0 on any missing file, key mismatch, truncation, or checksum error (silent fallback). */
static inline int tf_pipe_cache_load(const char *path, const TfPipeCacheKey *key, uint8_t **out_data, size_t *out_size) {
    *out_data = NULL;
    *out_size = 0;
    if (!path || !path[0] || !key) return 0;

    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(TfPipeCacheHdr)) {
        close(fd);
        return 0;
    }
    uint64_t fsize = (uint64_t)st.st_size;
    if (fsize > (uint64_t)sizeof(TfPipeCacheHdr) + (uint64_t)TF_PIPE_CACHE_MAX_BYTES) {
        close(fd);
        return 0;
    }

    TfPipeCacheHdr hdr;
    if (!tf_read_full(fd, (uint8_t *)&hdr, sizeof(hdr)) || !tf_pipe_cache_hdr_matches(&hdr, key, fsize)) {
        close(fd);
        return 0;
    }

    uint8_t *buf = (uint8_t *)malloc(hdr.data_bytes);
    if (!buf) {
        close(fd);
        return 0;
    }
    if (!tf_read_full(fd, buf, hdr.data_bytes)) {
        free(buf);
        close(fd);
        return 0;
    }
    close(fd);

    uint64_t got_hash = tf_fnv1a64_update(tf_fnv1a64_init(), buf, hdr.data_bytes);
    if (got_hash != hdr.data_hash) {
        free(buf);
        return 0;
    }

    *out_data = buf;
    *out_size = hdr.data_bytes;
    return 1;
}

/* Atomically writes a validated pipeline cache blob to `path` inside `dir` via temp+rename. Returns 1 on success. */
static inline int tf_pipe_cache_save(const char *dir, const char *path, const TfPipeCacheKey *key,
                                     const uint8_t *data, size_t size) {
    static const uint8_t MAGIC[TF_PIPE_CACHE_MAGIC_LEN] = { 'T','F','V','K','P','C','0','1' };
    if (!dir || !dir[0] || !path || !path[0] || !key || !data || size == 0 || size > TF_PIPE_CACHE_MAX_BYTES) {
        return 0;
    }
    if (mkdir(dir, 0700) != 0 && errno != EEXIST) return 0;

    char tmp[1200];
    int n = snprintf(tmp, sizeof(tmp), "%s.tmp.%ld", path, (long)getpid());
    if (n <= 0 || (size_t)n >= sizeof(tmp)) return 0;

    TfPipeCacheHdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, MAGIC, TF_PIPE_CACHE_MAGIC_LEN);
    hdr.header_bytes = (uint32_t)sizeof(TfPipeCacheHdr);
    hdr.vendor_id = key->vendor_id;
    hdr.device_id = key->device_id;
    hdr.driver_version = key->driver_version;
    memcpy(hdr.uuid, key->uuid, TF_PIPE_CACHE_UUID_LEN);
    hdr.spv_hash = key->spv_hash;
    hdr.pipe_count = key->pipe_count;
    hdr.data_bytes = (uint32_t)size;
    hdr.data_hash = tf_fnv1a64_update(tf_fnv1a64_init(), data, size);

    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return 0;
    int ok = tf_write_full(fd, (const uint8_t *)&hdr, sizeof(hdr)) && tf_write_full(fd, data, size);
    if (close(fd) != 0) ok = 0;
    if (!ok) {
        unlink(tmp);
        return 0;
    }
    if (rename(tmp, path) != 0) {
        unlink(tmp);
        return 0;
    }
    return 1;
}

/* Resolves a writable pipeline cache directory unless TF_VK_PIPELINE_CACHE=0.
 * Priority: TF_VK_PIPELINE_CACHE_DIR -> XDG_CACHE_HOME/tensorfold_vk -> TMPDIR/tensorfold_vk_cache
 *           -> /data/local/tmp/tensorfold_vk_cache (Android) or /tmp/tensorfold_vk_cache (Linux).
 * Returns 1 if a writable directory was resolved into out_dir, else 0. */
static inline int tf_pipe_cache_try_dir(const char *cand, char *out_dir, size_t cap) {
    if (!cand || !cand[0] || !out_dir || cap == 0) return 0;
    if (mkdir(cand, 0700) != 0 && errno != EEXIST) return 0;
    if (access(cand, W_OK | R_OK | X_OK) != 0) return 0;
    int n = snprintf(out_dir, cap, "%s", cand);
    return (n > 0 && (size_t)n < cap) ? 1 : 0;
}

static inline int tf_pipe_cache_resolve_dir(char *out_dir, size_t cap) {
    if (!out_dir || cap == 0) return 0;
    out_dir[0] = '\0';
    const char *toggle = getenv("TF_VK_PIPELINE_CACHE");
    if (toggle && toggle[0] == '0') return 0;

    const char *env_dir = getenv("TF_VK_PIPELINE_CACHE_DIR");
    if (env_dir && env_dir[0] != '\0') {
        return tf_pipe_cache_try_dir(env_dir, out_dir, cap);
    }

    char buf[768];
    const char *xdg = getenv("XDG_CACHE_HOME");
    if (xdg && xdg[0] != '\0') {
        int n = snprintf(buf, sizeof(buf), "%s/tensorfold_vk", xdg);
        if (n > 0 && (size_t)n < sizeof(buf) && tf_pipe_cache_try_dir(buf, out_dir, cap)) return 1;
    }
    const char *tmp = getenv("TMPDIR");
    if (tmp && tmp[0] != '\0') {
        int n = snprintf(buf, sizeof(buf), "%s/tensorfold_vk_cache", tmp);
        if (n > 0 && (size_t)n < sizeof(buf) && tf_pipe_cache_try_dir(buf, out_dir, cap)) return 1;
    }
#ifdef __ANDROID__
    if (tf_pipe_cache_try_dir("/data/local/tmp/tensorfold_vk_cache", out_dir, cap)) return 1;
#else
    if (tf_pipe_cache_try_dir("/tmp/tensorfold_vk_cache", out_dir, cap)) return 1;
#endif
    return 0;
}

#endif /* TF_VK_PIPE_CACHE_H */
