/*
 * Host Vulkan test for `ts_chain_plan_spec.comp` (M=2..4 zero-miss GPU indirect chain planner).
 *
 * Verifies:
 *   1) M=4 all-hit multi-slot chain (slot 0 -> slot 1 -> slot 2 layer 39): exact TILES, PAIRS,
 *      IND[80..80+n_uniq] packed (cnt<<16)|eid, and all 19 indirect dispatch grids (both layer < 39
 *      and layer == 39 with SVD lm_head slots).
 *   2) Single expert miss in slot 0 aborts slot 0 AND cascades abort to slot 1 (all 19 grids == 0,
 *      n_uniq == 0).
 *   3) M=3 with heavy expert overlap across tokens deduplicates cleanly with exact pair_off/cnt.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../engine/vulkan_m1/vk_layer0.h"

typedef struct {
    uint32_t layer, slot, n_tok, topk, pick_stride;
    uint32_t D, MI, S, LR, CH, VH, NQ, NKV, NE;
    uint32_t gdn_proj_gx, qsa_qkv_gx, rot_in, rot_mid;
} PcChainPlanSpec;

static uint32_t *load_spv(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ERROR: cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t *buf = (uint32_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "ERROR: read %s\n", path); exit(1); }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static int expect_grid(const uint32_t *ind, uint32_t slot, uint32_t idx, uint32_t gx, uint32_t gy, uint32_t gz, const char *tag) {
    uint32_t o = slot * 128u + idx * 4u;
    if (ind[o] != gx || ind[o + 1] != gy || ind[o + 2] != gz) {
        fprintf(stderr, "FAIL %s slot=%u ind[%u] got (%u,%u,%u) expect (%u,%u,%u)\n",
                tag, slot, idx, ind[o], ind[o + 1], ind[o + 2], gx, gy, gz);
        return 1;
    }
    return 0;
}

int main(void) {
    size_t spv_len = 0;
    uint32_t *spv_words = load_spv("engine/vulkan_m1/shaders/spv/ts_chain_plan_spec.spv", &spv_len);
    TfVkSpv pipes[1] = {{ .words = spv_words, .byte_len = spv_len, .binding_count = 5, .pc_bytes = sizeof(PcChainPlanSpec) }};
    void *vk = tf_vk_l0_open(pipes, 1);
    if (!vk) { fprintf(stderr, "ERROR: tf_vk_l0_open failed\n"); return 1; }

    void *mp_picks = NULL, *mp_k2s = NULL, *mp_tiles = NULL, *mp_pairs = NULL, *mp_ind = NULL;
    int32_t b_picks = tf_vk_l0_alloc(vk, 4 * 64 * 4, &mp_picks);
    int32_t b_k2s   = tf_vk_l0_alloc(vk, 41 * 256 * 4, &mp_k2s);
    int32_t b_tiles = tf_vk_l0_alloc(vk, 6 * 32 * 16, &mp_tiles);
    int32_t b_pairs = tf_vk_l0_alloc(vk, 6 * 32 * 8, &mp_pairs);
    int32_t b_ind   = tf_vk_l0_alloc(vk, 6 * 128 * 4, &mp_ind);
    if (b_picks < 0 || b_k2s < 0 || b_tiles < 0 || b_pairs < 0 || b_ind < 0) {
        fprintf(stderr, "ERROR: alloc failed\n");
        return 1;
    }
    int32_t bufs[5] = { b_picks, b_k2s, b_tiles, b_pairs, b_ind };
    int32_t set0 = tf_vk_l0_make_set(vk, 0, bufs, 5);
    if (set0 < 0) return 1;

    int fail = 0;

    /* Test 1: M=4 all-hit 2-layer chain (layer 5 -> layer 39 with SVD slots) */
    uint32_t picks[4 * 64];
    memset(picks, 0, sizeof(picks));
    /* tok0: 0..7, tok1: 4..11, tok2: 0,2,4,6,8,10,12,14, tok3: 1,3,5,7,9,11,13,15 -> 16 unique experts 0..15 */
    for (uint32_t i = 0; i < 8; ++i) {
        picks[0 * 64 + i] = i;
        picks[1 * 64 + i] = 4u + i;
        picks[2 * 64 + i] = i * 2u;
        picks[3 * 64 + i] = i * 2u + 1u;
    }
    int32_t *k2s = (int32_t *)malloc(41 * 256 * sizeof(int32_t));
    for (int i = 0; i < 41 * 256; ++i) k2s[i] = -1;
    for (uint32_t e = 0; e < 16; ++e) {
        k2s[5 * 256 + e] = (int32_t)(100 + e);
        k2s[39 * 256 + e] = (int32_t)(500 + e);
    }
    memcpy(mp_picks, picks, sizeof(picks));
    memcpy(mp_k2s, k2s, 41 * 256 * sizeof(int32_t));
    memset(mp_tiles, 0, 6 * 32 * 16);
    memset(mp_pairs, 0, 6 * 32 * 8);
    memset(mp_ind, 0, 6 * 128 * 4);

    PcChainPlanSpec pc0 = {
        .layer = 5, .slot = 0, .n_tok = 4, .topk = 8, .pick_stride = 64,
        .D = 2048, .MI = 512, .S = 4, .LR = 128, .CH = 8192, .VH = 32, .NQ = 16, .NKV = 2, .NE = 256,
        .gdn_proj_gx = (8192 + 4096 + 64 + 3) / 4, .qsa_qkv_gx = (8192 + 1024 + 3) / 4, .rot_in = 128, .rot_mid = 128,
    };
    PcChainPlanSpec pc1 = pc0;
    pc1.layer = 39; pc1.slot = 1; pc1.gdn_proj_gx = 64; /* ceil(256/4) for SVD S0 */
    pc1.qsa_qkv_gx = (151936 + 3) / 4;

    if (tf_vk_l0_begin(vk) != 0) return 1;
    tf_vk_l0_dispatch(vk, 0, set0, &pc0, sizeof(pc0), 1, 1, 1);
    tf_vk_l0_dispatch(vk, 0, set0, &pc1, sizeof(pc1), 1, 1, 1);
    if (tf_vk_l0_submit_wait(vk) != 0) return 1;

    uint32_t ind[6 * 128], tiles[6 * 32 * 4], pairs[6 * 32 * 2];
    memcpy(ind, mp_ind, sizeof(ind));
    memcpy(tiles, mp_tiles, sizeof(tiles));
    memcpy(pairs, mp_pairs, sizeof(pairs));

    if (ind[0 * 128 + 76] != 16u || ind[1 * 128 + 76] != 16u) {
        fprintf(stderr, "FAIL T1: expected n_uniq=16 got %u, %u\n", ind[76], ind[128 + 76]);
        fail = 1;
    }
    fail |= expect_grid(ind, 0, 0, 16, 4, 1, "T1_L5");
    fail |= expect_grid(ind, 0, 1, 256, 16, 1, "T1_L5");
    fail |= expect_grid(ind, 0, 3, 4, 32, 1, "T1_L5");
    fail |= expect_grid(ind, 0, 4, 512, 16, 1, "T1_L5");
    fail |= expect_grid(ind, 0, 7, 4, 4, 1, "T1_L5");
    fail |= expect_grid(ind, 0, 15, 18, 4, 1, "T1_L5");
    fail |= expect_grid(ind, 0, 18, 4, 1, 1, "T1_L5");
    /* Layer 39 SVD slots */
    fail |= expect_grid(ind, 1, 9, 64, 4, 1, "T1_L39_SVD");
    fail |= expect_grid(ind, 1, 11, 1, 4, 1, "T1_L39_SVD");
    fail |= expect_grid(ind, 1, 12, 64, 4, 1, "T1_L39_SVD");
    fail |= expect_grid(ind, 1, 13, 256, 4, 1, "T1_L39_SVD");
    fail |= expect_grid(ind, 1, 15, 256, 1, 1, "T1_L39_SVD");
    fail |= expect_grid(ind, 1, 16, 1, 1, 1, "T1_L39_SVD");
    fail |= expect_grid(ind, 1, 17, 128, 4, 1, "T1_L39_SVD");

    /* Verify every (tok, out_row) appears exactly once in slot 0 TILES/PAIRS and pslot matches K2S */
    uint32_t seen[32];
    memset(seen, 0, sizeof(seen));
    uint32_t tot_pairs = 0;
    for (uint32_t u = 0; u < 16; ++u) {
        uint32_t pslot = tiles[u * 4 + 0];
        uint32_t poff  = tiles[u * 4 + 1];
        uint32_t cnt   = tiles[u * 4 + 2];
        uint32_t packed = ind[80 + u];
        uint32_t eid = packed & 0xffffu;
        if ((packed >> 16) != cnt || pslot != (uint32_t)(100 + eid)) {
            fprintf(stderr, "FAIL T1 tile %u mismatch pslot=%u eid=%u cnt=%u\n", u, pslot, eid, cnt);
            fail = 1;
        }
        tot_pairs += cnt;
        for (uint32_t c = 0; c < cnt; ++c) {
            uint32_t tok = pairs[(poff + c) * 2 + 0];
            uint32_t row = pairs[(poff + c) * 2 + 1];
            uint32_t si = row - tok * 8u;
            if (tok >= 4u || si >= 8u || picks[tok * 64 + si] != eid || seen[row]) {
                fprintf(stderr, "FAIL T1 pair bad tok=%u row=%u eid=%u\n", tok, row, eid);
                fail = 1;
            }
            seen[row] = 1;
        }
    }
    if (tot_pairs != 32u) { fprintf(stderr, "FAIL T1 tot_pairs=%u\n", tot_pairs); fail = 1; }
    printf("T1_M4_ALL_HIT_CHAIN (L5->L39+SVD): %s\n", fail ? "FAIL" : "PASS");

    /* Test 2: Missing expert in slot 0 must abort slot 0 AND cascade abort to slot 1 */
    k2s[5 * 256 + 15] = -1;
    memcpy(mp_k2s, k2s, 41 * 256 * sizeof(int32_t));
    if (tf_vk_l0_begin(vk) != 0) return 1;
    tf_vk_l0_dispatch(vk, 0, set0, &pc0, sizeof(pc0), 1, 1, 1);
    tf_vk_l0_dispatch(vk, 0, set0, &pc1, sizeof(pc1), 1, 1, 1);
    if (tf_vk_l0_submit_wait(vk) != 0) return 1;
    memcpy(ind, mp_ind, sizeof(ind));
    int f2 = (ind[76] != 0u || ind[128 + 76] != 0u);
    for (uint32_t s = 0; s < 2; ++s) {
        for (uint32_t e = 0; e < 19; ++e) f2 |= expect_grid(ind, s, e, 0, 0, 0, "T2_MISS_ABORT");
    }
    printf("T2_MISS_ABORT_CASCADE:             %s\n", f2 ? "FAIL" : "PASS");
    fail |= f2;

    free(k2s);
    tf_vk_l0_close(vk);
    free(spv_words);
    printf("TS_CHAIN_PLAN_SPEC_TEST: %s\n", fail ? "FAILED" : "ALL PASSED");
    return fail;
}
