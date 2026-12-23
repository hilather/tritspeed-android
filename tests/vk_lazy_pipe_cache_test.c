/* End-to-end Vulkan test verifying that lazily compiled pipelines (including specialized
 * int8/idot pipelines, QSA chunk/coop attention, and coop body pipelines) share the persistent
 * VkPipelineCache, get saved via tf_vk_l0_flush_pipe_cache() and tf_vk_l0_close(), and hit
 * the persisted cache with zero redundant disk writes on warm restarts.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <sys/stat.h>
#include "../engine/vulkan_m1/vk_layer0.h"
#include "../engine/vulkan_m1/vk_pipe_cache.h"

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

static uint32_t *load_spv(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || (sz & 3) != 0) {
        fprintf(stderr, "invalid spv size %ld for %s\n", sz, path);
        fclose(f);
        exit(1);
    }
    uint32_t *buf = (uint32_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "short read %s\n", path);
        free(buf);
        fclose(f);
        exit(1);
    }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static int read_file_sig(const char *path, size_t *out_sz, uint64_t *out_hash) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return 0; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return 0; }
    int ok = (fread(buf, 1, (size_t)sz, f) == (size_t)sz);
    fclose(f);
    if (ok) {
        *out_sz = (size_t)sz;
        *out_hash = tf_fnv1a64_update(tf_fnv1a64_init(), buf, (size_t)sz);
    }
    free(buf);
    return ok;
}

static int compile_active_lazy_pipes(void *vk, uint32_t grain) {
    CHECK(tf_vk_l0_compile_pipe(vk, VK_PIPE_TS_QUANT_I8) == 0, "compile TS_QUANT_I8");
    CHECK(tf_vk_l0_compile_pipe(vk, VK_PIPE_TS_QUANT_I8_PAIRS) == 0, "compile TS_QUANT_I8_PAIRS");
    CHECK(tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_TS_ROT_BF16_Q8, grain) == 0, "compile TS_ROT_BF16_Q8");
    CHECK(tf_vk_l0_compile_pipe(vk, VK_PIPE_Q4_QUANT_BF16_I8) == 0, "compile Q4_QUANT_BF16_I8");
    CHECK(tf_vk_l0_compile_pipe(vk, VK_PIPE_Q4_DECODE_S8) == 0, "compile Q4_DECODE_S8");
    CHECK(tf_vk_l0_compile_pipe(vk, VK_PIPE_QSA_ATTN_CHUNK_MB) == 0, "compile QSA_ATTN_CHUNK_MB");
    CHECK(tf_vk_l0_compile_pipe(vk, VK_PIPE_GDN_RECUR_MB_REG) == 0, "compile GDN_RECUR_MB_REG");
    CHECK(tf_vk_l0_compile_pipe(vk, VK_PIPE_GDN_RECUR_MB_HYB) == 0, "compile GDN_RECUR_MB_HYB");
    CHECK(tf_vk_l0_compile_pipe(vk, VK_PIPE_GDN_RECUR_MB_L2R) == 0, "compile GDN_RECUR_MB_L2R");
    if (tf_vk_l0_has_sg64(vk)) {
        CHECK(tf_vk_l0_compile_pipe(vk, VK_PIPE_QSA_ATTN_CHUNK_MB_SG64) == 0, "compile QSA_ATTN_CHUNK_MB_SG64");
    }
    if (tf_vk_l0_has_idot4x8(vk)) {
        CHECK(tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_TS_GATE_UP_IDOT_V2_MB, grain) == 0, "compile TS_GATE_UP_IDOT_V2_MB");
        CHECK(tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_TS_DOWN_IDOT_V2_MB, grain) == 0, "compile TS_DOWN_IDOT_V2_MB");
    }
    if (tf_vk_l0_has_coop_s8_body(vk)) {
        CHECK(tf_vk_l0_compile_pipe(vk, VK_PIPE_Q4_COOP_S8_GEMM) == 0, "compile Q4_COOP_S8_GEMM");
    }
    if (tf_vk_l0_has_coop_f16_attn(vk)) {
        CHECK(tf_vk_l0_compile_pipe(vk, VK_PIPE_QSA_PACK_Q_F16) == 0, "compile QSA_PACK_Q_F16");
        CHECK(tf_vk_l0_compile_pipe(vk, VK_PIPE_QSA_PACK_KV_F16) == 0, "compile QSA_PACK_KV_F16");
        CHECK(tf_vk_l0_compile_pipe(vk, VK_PIPE_QSA_ATTN_COOP_F16) == 0, "compile QSA_ATTN_COOP_F16");
    }
    return 0;
}

int main(void) {
    const char *spv_dir = "engine/vulkan_m1/shaders/spv";
    char path_buf[512];

    size_t sz_copy = 0, sz_qi8 = 0, sz_qi8p = 0, sz_rot_bf = 0, sz_rot_f32 = 0, sz_rot_p = 0, sz_rot_pf = 0;
    size_t sz_gu_id = 0, sz_dn_id = 0, sz_gu_idsc = 0, sz_dn_idsc = 0;
    size_t sz_qsa_ck = 0, sz_qsa_sg64 = 0, sz_q4_q = 0, sz_q4_d = 0, sz_q4_c = 0;
    size_t sz_pq = 0, sz_pkv = 0, sz_ac = 0;
    size_t sz_gdn_reg = 0, sz_gdn_hyb = 0, sz_gdn_l2r = 0;

    snprintf(path_buf, sizeof(path_buf), "%s/copy_u32.spv", spv_dir);
    uint32_t *w_copy = load_spv(path_buf, &sz_copy);
    snprintf(path_buf, sizeof(path_buf), "%s/ts_quant_i8.spv", spv_dir);
    uint32_t *w_qi8 = load_spv(path_buf, &sz_qi8);
    snprintf(path_buf, sizeof(path_buf), "%s/ts_quant_i8_pairs.spv", spv_dir);
    uint32_t *w_qi8p = load_spv(path_buf, &sz_qi8p);
    snprintf(path_buf, sizeof(path_buf), "%s/ts_rot_bf16_q8.spv", spv_dir);
    uint32_t *w_rot_bf = load_spv(path_buf, &sz_rot_bf);
    snprintf(path_buf, sizeof(path_buf), "%s/ts_rot_f32_q8.spv", spv_dir);
    uint32_t *w_rot_f32 = load_spv(path_buf, &sz_rot_f32);
    snprintf(path_buf, sizeof(path_buf), "%s/ts_rot_f32_pairs_q8.spv", spv_dir);
    uint32_t *w_rot_p = load_spv(path_buf, &sz_rot_p);
    snprintf(path_buf, sizeof(path_buf), "%s/ts_rot_f32_pairs_f32_q8.spv", spv_dir);
    uint32_t *w_rot_pf = load_spv(path_buf, &sz_rot_pf);
    snprintf(path_buf, sizeof(path_buf), "%s/moe_ptq_gate_up_idot_v2_mb.spv", spv_dir);
    uint32_t *w_gu_id = load_spv(path_buf, &sz_gu_id);
    snprintf(path_buf, sizeof(path_buf), "%s/moe_ptq_down_idot_v2_mb.spv", spv_dir);
    uint32_t *w_dn_id = load_spv(path_buf, &sz_dn_id);
    snprintf(path_buf, sizeof(path_buf), "%s/moe_ptq_gate_up_idot_v2_mb_sc.spv", spv_dir);
    uint32_t *w_gu_idsc = load_spv(path_buf, &sz_gu_idsc);
    snprintf(path_buf, sizeof(path_buf), "%s/moe_ptq_down_idot_v2_mb_sc.spv", spv_dir);
    uint32_t *w_dn_idsc = load_spv(path_buf, &sz_dn_idsc);
    snprintf(path_buf, sizeof(path_buf), "%s/qsa_attn_chunk_mb.spv", spv_dir);
    uint32_t *w_qsa_ck = load_spv(path_buf, &sz_qsa_ck);
    snprintf(path_buf, sizeof(path_buf), "%s/qsa_attn_chunk_mb_sg64.spv", spv_dir);
    uint32_t *w_qsa_sg64 = load_spv(path_buf, &sz_qsa_sg64);
    snprintf(path_buf, sizeof(path_buf), "%s/q4_quant_bf16_i8.spv", spv_dir);
    uint32_t *w_q4_q = load_spv(path_buf, &sz_q4_q);
    snprintf(path_buf, sizeof(path_buf), "%s/q4_decode_s8.spv", spv_dir);
    uint32_t *w_q4_d = load_spv(path_buf, &sz_q4_d);
    snprintf(path_buf, sizeof(path_buf), "%s/q4_coop_s8_gemm.spv", spv_dir);
    uint32_t *w_q4_c = load_spv(path_buf, &sz_q4_c);
    snprintf(path_buf, sizeof(path_buf), "%s/qsa_pack_q_f16.spv", spv_dir);
    uint32_t *w_pq = load_spv(path_buf, &sz_pq);
    snprintf(path_buf, sizeof(path_buf), "%s/qsa_pack_kv_f16.spv", spv_dir);
    uint32_t *w_pkv = load_spv(path_buf, &sz_pkv);
    snprintf(path_buf, sizeof(path_buf), "%s/qsa_attn_coop_f16.spv", spv_dir);
    uint32_t *w_ac = load_spv(path_buf, &sz_ac);
    snprintf(path_buf, sizeof(path_buf), "%s/gdn_recur_mb_reg.spv", spv_dir);
    uint32_t *w_gdn_reg = load_spv(path_buf, &sz_gdn_reg);
    snprintf(path_buf, sizeof(path_buf), "%s/gdn_recur_mb_hyb.spv", spv_dir);
    uint32_t *w_gdn_hyb = load_spv(path_buf, &sz_gdn_hyb);
    snprintf(path_buf, sizeof(path_buf), "%s/gdn_recur_mb_l2r.spv", spv_dir);
    uint32_t *w_gdn_l2r = load_spv(path_buf, &sz_gdn_l2r);

    TfVkSpv pipes[VK_PIPE_COUNT];
    for (uint32_t i = 0; i < VK_PIPE_COUNT; ++i) {
        pipes[i] = (TfVkSpv){ w_copy, sz_copy, 2, 12 };
    }
    pipes[VK_PIPE_TS_QUANT_I8] = (TfVkSpv){ w_qi8, sz_qi8, 3, 16 };
    pipes[VK_PIPE_TS_ROT_BF16_Q8] = (TfVkSpv){ w_rot_bf, sz_rot_bf, 4, 12 };
    pipes[VK_PIPE_TS_ROT_F32_Q8] = (TfVkSpv){ w_rot_f32, sz_rot_f32, 4, 12 };
    pipes[VK_PIPE_TS_ROT_F32_PAIRS_Q8] = (TfVkSpv){ w_rot_p, sz_rot_p, 5, 20 };
    pipes[VK_PIPE_TS_GATE_UP_IDOT_V2_MB] = (TfVkSpv){ w_gu_id, sz_gu_id, 10, 12 };
    pipes[VK_PIPE_TS_DOWN_IDOT_V2_MB] = (TfVkSpv){ w_dn_id, sz_dn_id, 10, 12 };
    pipes[VK_PIPE_TS_GATE_UP_IDOT_V2_MB_SC] = (TfVkSpv){ w_gu_idsc, sz_gu_idsc, 12, 12 };
    pipes[VK_PIPE_TS_DOWN_IDOT_V2_MB_SC] = (TfVkSpv){ w_dn_idsc, sz_dn_idsc, 12, 12 };
    pipes[VK_PIPE_QSA_ATTN_CHUNK_MB] = (TfVkSpv){ w_qsa_ck, sz_qsa_ck, 5, 32 };
    pipes[VK_PIPE_Q4_QUANT_BF16_I8] = (TfVkSpv){ w_q4_q, sz_q4_q, 4, 16 };
    pipes[VK_PIPE_Q4_DECODE_S8] = (TfVkSpv){ w_q4_d, sz_q4_d, 6, 16 };
    pipes[VK_PIPE_Q4_COOP_S8_GEMM] = (TfVkSpv){ w_q4_c, sz_q4_c, 7, 32 };
    pipes[VK_PIPE_TS_ROT_F32_PAIRS_F32_Q8] = (TfVkSpv){ w_rot_pf, sz_rot_pf, 6, 20 };
    pipes[VK_PIPE_TS_QUANT_I8_PAIRS] = (TfVkSpv){ w_qi8p, sz_qi8p, 4, 24 };
    pipes[VK_PIPE_QSA_ATTN_CHUNK_MB_SG64] = (TfVkSpv){ w_qsa_sg64, sz_qsa_sg64, 5, 32 };
    pipes[VK_PIPE_QSA_PACK_Q_F16] = (TfVkSpv){ w_pq, sz_pq, 2, 32 };
    pipes[VK_PIPE_QSA_PACK_KV_F16] = (TfVkSpv){ w_pkv, sz_pkv, 4, 16 };
    pipes[VK_PIPE_QSA_ATTN_COOP_F16] = (TfVkSpv){ w_ac, sz_ac, 5, 36 };
    pipes[VK_PIPE_GDN_RECUR_MB_REG] = (TfVkSpv){ w_gdn_reg, sz_gdn_reg, 7, 36 };
    pipes[VK_PIPE_GDN_RECUR_MB_HYB] = (TfVkSpv){ w_gdn_hyb, sz_gdn_hyb, 7, 36 };
    pipes[VK_PIPE_GDN_RECUR_MB_L2R] = (TfVkSpv){ w_gdn_l2r, sz_gdn_l2r, 7, 36 };

    const char *tmp_base = getenv("TMPDIR");
    if (!tmp_base || !tmp_base[0]) tmp_base = "/tmp";
    char dir_tmpl[512];
    snprintf(dir_tmpl, sizeof(dir_tmpl), "%s/tf_lazy_pcache_XXXXXX", tmp_base);
    char *dir = mkdtemp(dir_tmpl);
    CHECK(dir != NULL, "mkdtemp");

    char cache_path[1024];
    snprintf(cache_path, sizeof(cache_path), "%s/pipelines.bin", dir);
    setenv("TF_VK_PIPELINE_CACHE_DIR", dir, 1);
    unsetenv("TF_VK_PIPELINE_CACHE");

    /* Run 1 (cold): eager cache written in open, then lazy pipelines compiled and flushed. */
    void *vk = tf_vk_l0_open(pipes, VK_PIPE_COUNT);
    CHECK(vk != NULL, "Run 1 tf_vk_l0_open");

    size_t sz1_eager = 0;
    uint64_t h1_eager = 0;
    CHECK(read_file_sig(cache_path, &sz1_eager, &h1_eager), "Run 1 eager cache file created");

    CHECK(compile_active_lazy_pipes(vk, 1u) == 0, "Run 1 compile lazy pipes");
    int saved1 = tf_vk_l0_flush_pipe_cache(vk);
    size_t sz1_lazy = 0;
    uint64_t h1_lazy = 0;
    CHECK(read_file_sig(cache_path, &sz1_lazy, &h1_lazy), "Run 1 cache file readable after flush");
    CHECK(saved1 == 1, "Run 1 flush writes updated cache containing lazy pipes");
    CHECK(sz1_lazy != sz1_eager || h1_lazy != h1_eager, "Run 1 cache changed after lazy compile");

    /* Immediate second flush must be a clean no-op. */
    CHECK(tf_vk_l0_flush_pipe_cache(vk) == 0, "Run 1 second flush is a no-op");
    tf_vk_l0_close(vk);

    /* Run 2 (warm): all eager + lazy pipes must hit persisted cache with zero redundant writes. */
    vk = tf_vk_l0_open(pipes, VK_PIPE_COUNT);
    CHECK(vk != NULL, "Run 2 tf_vk_l0_open");
    CHECK(compile_active_lazy_pipes(vk, 1u) == 0, "Run 2 compile lazy pipes");
    int saved2 = tf_vk_l0_flush_pipe_cache(vk);
    size_t sz2 = 0;
    uint64_t h2 = 0;
    CHECK(read_file_sig(cache_path, &sz2, &h2), "Run 2 cache file readable");
    CHECK(saved2 == 0, "Run 2 warm flush writes nothing");
    CHECK(sz2 == sz1_lazy && h2 == h1_lazy, "Run 2 cache file unchanged");
    tf_vk_l0_close(vk);

    /* Run 3 (new lazy spec_u32 variant, auto-flushed on tf_vk_l0_close without explicit flush). */
    vk = tf_vk_l0_open(pipes, VK_PIPE_COUNT);
    CHECK(vk != NULL, "Run 3 tf_vk_l0_open");
    CHECK(tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_TS_ROT_BF16_Q8, 2u) == 0, "Run 3 compile spec=2");
    CHECK(tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_TS_ROT_F32_Q8, 2u) == 0, "Run 3 compile f32 spec=2");
    tf_vk_l0_close(vk);

    size_t sz3 = 0;
    uint64_t h3 = 0;
    CHECK(read_file_sig(cache_path, &sz3, &h3), "Run 3 cache file readable after close");
    CHECK(sz3 != sz2 || h3 != h2, "Run 3 close auto-flushed new spec=2 lazy pipes");

    /* Run 4 (warm with both spec=1 and spec=2 now cached). */
    vk = tf_vk_l0_open(pipes, VK_PIPE_COUNT);
    CHECK(vk != NULL, "Run 4 tf_vk_l0_open");
    CHECK(tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_TS_ROT_BF16_Q8, 2u) == 0, "Run 4 warm spec=2");
    CHECK(tf_vk_l0_compile_pipe_spec_u32(vk, VK_PIPE_TS_ROT_F32_Q8, 2u) == 0, "Run 4 warm f32 spec=2");
    CHECK(tf_vk_l0_flush_pipe_cache(vk) == 0, "Run 4 warm flush writes nothing");
    tf_vk_l0_close(vk);

    /* Run 5 (TF_VK_PIPELINE_CACHE=0 disables persistence). */
    unlink(cache_path);
    setenv("TF_VK_PIPELINE_CACHE", "0", 1);
    vk = tf_vk_l0_open(pipes, VK_PIPE_COUNT);
    CHECK(vk != NULL, "Run 5 tf_vk_l0_open with cache disabled");
    CHECK(tf_vk_l0_compile_pipe(vk, VK_PIPE_TS_QUANT_I8) == 0, "Run 5 compile lazy pipe");
    CHECK(tf_vk_l0_flush_pipe_cache(vk) == 0, "Run 5 flush disabled");
    tf_vk_l0_close(vk);
    struct stat st;
    CHECK(stat(cache_path, &st) != 0, "Run 5 no cache file written when disabled");

    rmdir(dir);

    free(w_copy); free(w_qi8); free(w_qi8p); free(w_rot_bf); free(w_rot_f32);
    free(w_rot_p); free(w_rot_pf); free(w_gu_id); free(w_dn_id); free(w_gu_idsc);
    free(w_dn_idsc); free(w_qsa_ck); free(w_qsa_sg64); free(w_q4_q); free(w_q4_d);
    free(w_q4_c); free(w_pq); free(w_pkv); free(w_ac);
    free(w_gdn_reg); free(w_gdn_hyb); free(w_gdn_l2r);

    printf("vk_lazy_pipe_cache_test: OK (eager_kb=%.1f lazy_kb=%.1f spec2_kb=%.1f)\n",
           (double)sz1_eager / 1024.0, (double)sz1_lazy / 1024.0, (double)sz3 / 1024.0);
    return 0;
}
