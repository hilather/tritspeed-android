#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Verify exact batch-scoped PAIRS partitioning for prefillChunk overlap batches (4..16 batches)
 * and exact 0-ULP bit-identity of the 64-lane H128 butterfly vs reference FWHT. */

static void fwht128_ref(const float *in, const int8_t *signs, float *out) {
    float buf[128];
    float inv_s = 1.0f / sqrtf(128.0f);
    for (int i = 0; i < 128; ++i) buf[i] = in[i] * (float)signs[i];
    for (int h = 1; h < 128; h <<= 1) {
        for (int b = 0; b < 128; b += (h << 1)) {
            for (int i = 0; i < h; ++i) {
                float a = buf[b + i];
                float c = buf[b + i + h];
                buf[b + i] = a + c;
                buf[b + i + h] = a - c;
            }
        }
    }
    for (int i = 0; i < 128; ++i) out[i] = buf[i] * inv_s;
}

static void fwht128_wave64(const float *in, const int8_t *signs, float *out) {
    float v0[64], v1[64], n0[64], n1[64];
    float inv_s = 1.0f / sqrtf(128.0f);
    for (int t = 0; t < 64; ++t) {
        v0[t] = in[t] * (float)signs[t];
        v1[t] = in[t + 64] * (float)signs[t + 64];
    }
    for (int h = 1; h <= 32; h <<= 1) {
        for (int t = 0; t < 64; ++t) {
            float sgn = ((t & h) == 0) ? 1.0f : -1.0f;
            n0[t] = fmaf(sgn, v0[t], v0[t ^ h]);
            n1[t] = fmaf(sgn, v1[t], v1[t ^ h]);
        }
        memcpy(v0, n0, sizeof(v0));
        memcpy(v1, n1, sizeof(v1));
    }
    for (int t = 0; t < 64; ++t) {
        out[t] = (v0[t] + v1[t]) * inv_s;
        out[t + 64] = (v0[t] - v1[t]) * inv_s;
    }
}

int main(void) {
    /* 1. Verify wave64 H128 butterfly is 0-ULP identical to reference FWHT128 */
    uint32_t st = 0x13579bdfu;
    int8_t signs[128];
    float in[128], o_ref[128], o_w64[128];
    for (int i = 0; i < 128; ++i) {
        st = st * 1664525u + 1013904223u;
        signs[i] = (st & 0x80000000u) ? 1 : -1;
        st = st * 1664525u + 1013904223u;
        in[i] = ((float)((int)(st >> 16) - 32768) / 32768.0f) * 4.0f;
    }
    fwht128_ref(in, signs, o_ref);
    fwht128_wave64(in, signs, o_w64);
    if (memcmp(o_ref, o_w64, sizeof(o_ref)) != 0) {
        fprintf(stderr, "FAIL: wave64 H128 mismatch vs ref\n");
        return 1;
    }

    /* 2. Verify batch-scoped PAIRS slice covers every active row exactly once across n_batches */
    const uint32_t n_tok = 128, tk = 8, ne = 256;
    const uint32_t total_rows = n_tok * tk;
    uint32_t counts[256];
    memset(counts, 0, sizeof(counts));
    uint32_t picks[128 * 8];
    for (uint32_t i = 0; i < total_rows; ++i) {
        st = st * 1664525u + 1013904223u;
        uint32_t e = (st >> 24) % ne;
        picks[i] = e;
        counts[e]++;
    }
    uint32_t order[256], n_u = 0;
    for (uint32_t e = 0; e < ne; ++e) {
        if (counts[e] > 0) order[n_u++] = e;
    }
    uint32_t exp_off[256], exp_cur[256], running = 0;
    memset(exp_off, 0, sizeof(exp_off));
    memset(exp_cur, 0, sizeof(exp_cur));
    for (uint32_t i = 0; i < n_u; ++i) {
        uint32_t e = order[i];
        exp_off[e] = running;
        exp_cur[e] = running;
        running += counts[e];
    }
    uint32_t pairs_y[128 * 8];
    for (uint32_t t = 0; t < n_tok; ++t) {
        for (uint32_t s = 0; s < tk; ++s) {
            uint32_t e = picks[t * tk + s];
            uint32_t idx = exp_cur[e]++;
            pairs_y[idx] = t * tk + s;
        }
    }

    const uint32_t batch_cases[] = { 2, 4, 8, 16 };
    for (size_t ci = 0; ci < 4; ++ci) {
        uint32_t nb = batch_cases[ci];
        uint32_t seen[128 * 8];
        memset(seen, 0, sizeof(seen));
        uint32_t sum_pairs = 0;
        for (uint32_t bi = 0; bi < nb; ++bi) {
            uint32_t b0 = (bi * n_u) / nb;
            uint32_t b1 = ((bi + 1u) * n_u) / nb;
            if (b0 >= b1) continue;
            uint32_t p_off = exp_off[order[b0]];
            uint32_t p_end = (b1 < n_u) ? exp_off[order[b1]] : running;
            uint32_t n_p = p_end - p_off;
            sum_pairs += n_p;
            for (uint32_t k = 0; k < n_p; ++k) {
                uint32_t row = pairs_y[p_off + k];
                if (row >= total_rows) {
                    fprintf(stderr, "FAIL: out-of-range row %u\n", row);
                    return 1;
                }
                seen[row]++;
            }
        }
        if (sum_pairs != total_rows) {
            fprintf(stderr, "FAIL: nb=%u sum_pairs=%u != %u\n", nb, sum_pairs, total_rows);
            return 1;
        }
        for (uint32_t r = 0; r < total_rows; ++r) {
            if (seen[r] != 1u) {
                fprintf(stderr, "FAIL: nb=%u row %u seen %u times\n", nb, r, seen[r]);
                return 1;
            }
        }
    }

    printf("ts_p0_rot_test: PASS (0-ULP wave64 H128 + exact disjoint batch-scoped PAIRS coverage)\n");
    return 0;
}
