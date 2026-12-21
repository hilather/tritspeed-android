#include "../engine/vulkan_m1/ts_int8_ref.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Off-phone host proof for PR C1 (GPU fused gate/up + SiLU + H128 rot_mid).
 * Models the exact GLSL subgroup-shuffle H128 butterfly in
 * moe_ptq_gate_up_rot_m2.comp and moe_ptq_gate_up_rot_mb.comp
 * (both 64-lane Adreno subgroupShuffleXor and 32-lane shared-memory h=32 fallback)
 * and asserts 0 ULP bit-exact equality against Piece 0 ts_rot_f32().
 */

static uint32_t xorshift32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static void sim_fused_h128_wave(
    const float *in_h,
    const int8_t *signs,
    float *out_hr,
    uint32_t len,
    int subgroup_size)
{
    const float inv_sqrt_128 = 1.0f / sqrtf(128.0f);
    for (uint32_t col_base = 0; col_base < len; col_base += 128) {
        float v0[64], v1[64], tmp0[64], tmp1[64];
        for (uint32_t lt = 0; lt < 64; ++lt) {
            v0[lt] = in_h[col_base + lt] * (float)signs[lt];
            v1[lt] = in_h[col_base + lt + 64] * (float)signs[lt + 64];
        }
        /* Stages h = 1, 2, 4, 8, 16: subgroupShuffleXor + fma(sgn, v, p) */
        for (uint32_t h = 1; h <= 16; h <<= 1) {
            for (uint32_t lt = 0; lt < 64; ++lt) {
                float sgn = ((lt & h) == 0u) ? 1.0f : -1.0f;
                float p0 = v0[lt ^ h];
                float p1 = v1[lt ^ h];
                tmp0[lt] = fmaf(sgn, v0[lt], p0);
                tmp1[lt] = fmaf(sgn, v1[lt], p1);
            }
            memcpy(v0, tmp0, sizeof(v0));
            memcpy(v1, tmp1, sizeof(v1));
        }
        /* Stage h = 32: either 64-lane subgroupShuffleXor or 32-lane shared memory exchange */
        if (subgroup_size >= 64) {
            for (uint32_t lt = 0; lt < 64; ++lt) {
                float sgn = ((lt & 32u) == 0u) ? 1.0f : -1.0f;
                tmp0[lt] = fmaf(sgn, v0[lt], v0[lt ^ 32u]);
                tmp1[lt] = fmaf(sgn, v1[lt], v1[lt ^ 32u]);
            }
            memcpy(v0, tmp0, sizeof(v0));
            memcpy(v1, tmp1, sizeof(v1));
        } else {
            float sh[128];
            for (uint32_t lt = 0; lt < 64; ++lt) {
                sh[lt] = v0[lt];
                sh[lt + 64] = v1[lt];
            }
            for (uint32_t lt = 0; lt < 64; ++lt) {
                float sgn = ((lt & 32u) == 0u) ? 1.0f : -1.0f;
                v0[lt] = fmaf(sgn, v0[lt], sh[lt ^ 32u]);
                v1[lt] = fmaf(sgn, v1[lt], sh[(lt ^ 32u) + 64]);
            }
        }
        /* Stage h = 64: local pair butterfly + scale */
        for (uint32_t lt = 0; lt < 64; ++lt) {
            float a = v0[lt] + v1[lt];
            float b = v0[lt] - v1[lt];
            out_hr[col_base + lt] = a * inv_sqrt_128;
            out_hr[col_base + lt + 64] = b * inv_sqrt_128;
        }
    }
}

int main(void) {
    uint32_t rng = 0xC1F05E12u;
    const uint32_t mi = 512;
    const uint32_t n_rows = 32; /* M=4 * topk=8 */
    int8_t signs[512];
    for (uint32_t i = 0; i < mi; ++i) {
        signs[i] = (xorshift32(&rng) & 1u) ? 1 : -1;
    }

    float *in_h = (float *)malloc((size_t)n_rows * mi * sizeof(float));
    float *ref_hr = (float *)malloc((size_t)n_rows * mi * sizeof(float));
    float *gpu64_hr = (float *)malloc((size_t)n_rows * mi * sizeof(float));
    float *gpu32_hr = (float *)malloc((size_t)n_rows * mi * sizeof(float));
    if (!in_h || !ref_hr || !gpu64_hr || !gpu32_hr) {
        fprintf(stderr, "OOM\n");
        return 1;
    }

    for (uint32_t r = 0; r < n_rows; ++r) {
        for (uint32_t i = 0; i < mi; ++i) {
            int32_t v = (int32_t)(xorshift32(&rng) & 0xFFFFu) - 32768;
            in_h[r * mi + i] = (float)v * 0.000732421875f;
        }
        ts_rot_f32(in_h + r * mi, mi, 128u, signs, ref_hr + r * mi);
        sim_fused_h128_wave(in_h + r * mi, signs, gpu64_hr + r * mi, mi, 64);
        sim_fused_h128_wave(in_h + r * mi, signs, gpu32_hr + r * mi, mi, 32);

        if (memcmp(ref_hr + r * mi, gpu64_hr + r * mi, mi * sizeof(float)) != 0) {
            fprintf(stderr, "FAIL: 64-lane fused H128 mismatch on row %u\n", r);
            return 1;
        }
        if (memcmp(ref_hr + r * mi, gpu32_hr + r * mi, mi * sizeof(float)) != 0) {
            fprintf(stderr, "FAIL: 32-lane fused H128 mismatch on row %u\n", r);
            return 1;
        }
    }

    printf("ts_fuse_rot_mid_test: PASS (rows=%u mi=%u, 64-lane & 32-lane fused H128 == Piece 0 ts_rot_f32 at 0 ULP)\n",
           n_rows, mi);
    free(in_h);
    free(ref_hr);
    free(gpu64_hr);
    free(gpu32_hr);
    return 0;
}
