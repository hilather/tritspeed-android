#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rd32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8u) | ((uint32_t)p[2] << 16u) | ((uint32_t)p[3] << 24u);
}
static uint64_t rd64(const uint8_t *p) {
    return (uint64_t)rd32(p) | ((uint64_t)rd32(p + 4) << 32u);
}

static uint8_t g_lut5[256][5];
static uint8_t g_lut4[256][4];

static void init_luts(void) {
    static const uint8_t pow3[5] = { 1u, 3u, 9u, 27u, 81u };
    for (int b = 0; b < 256; ++b) {
        for (int n = 0; n < 5; ++n) {
            uint8_t s = (uint8_t)((uint8_t)b * pow3[n]);
            uint8_t xi = (uint8_t)(((uint32_t)s * 3u) >> 8u); /* 0, 1, 2; 1 means trit == 0 */
            g_lut5[b][n] = (xi == 1u) ? 1u : 0u;
        }
        for (int n = 0; n < 4; ++n) {
            uint8_t s = (uint8_t)((uint8_t)b * pow3[n]);
            uint8_t xi = (uint8_t)(((uint32_t)s * 3u) >> 8u);
            g_lut4[b][n] = (xi == 1u) ? 1u : 0u;
        }
    }
}

typedef struct {
    uint64_t weights;
    uint64_t zeros;
    uint64_t blk4_total, blk4_allzero;
    uint64_t blk16_total, blk16_allzero;
    uint64_t blk32_total, blk32_allzero;
    uint64_t blk128_total, blk128_allzero;
} Stats;

static void accum_plane(const uint8_t *blk, Stats *st) {
    uint8_t z[128];
    uint32_t zsum = 0;
    for (uint32_t m = 0; m < 16u; ++m) {
        const uint8_t *l = g_lut5[blk[m]];
        z[0u + m]  = l[0]; z[16u + m] = l[1]; z[32u + m] = l[2]; z[48u + m] = l[3]; z[64u + m] = l[4];
        zsum += l[0] + l[1] + l[2] + l[3] + l[4];
    }
    for (uint32_t m = 0; m < 8u; ++m) {
        const uint8_t *l = g_lut5[blk[16u + m]];
        z[80u + m] = l[0]; z[88u + m] = l[1]; z[96u + m] = l[2]; z[104u + m] = l[3]; z[112u + m] = l[4];
        zsum += l[0] + l[1] + l[2] + l[3] + l[4];
    }
    for (uint32_t m = 0; m < 2u; ++m) {
        const uint8_t *l = g_lut4[blk[24u + m]];
        z[120u + m] = l[0]; z[122u + m] = l[1]; z[124u + m] = l[2]; z[126u + m] = l[3];
        zsum += l[0] + l[1] + l[2] + l[3];
    }
    st->weights += 128u;
    st->zeros += zsum;
    st->blk128_total += 1u;
    if (zsum == 128u) st->blk128_allzero += 1u;

    /* Check contiguous 4-, 16-, and 32-weight runs (matching CPU SDOT 4-byte lanes and GPU 32-lane waves) */
    for (uint32_t g = 0; g < 32u; ++g) {
        uint32_t s4 = z[g * 4u] + z[g * 4u + 1u] + z[g * 4u + 2u] + z[g * 4u + 3u];
        st->blk4_total += 1u;
        if (s4 == 4u) st->blk4_allzero += 1u;
    }
    for (uint32_t g = 0; g < 8u; ++g) {
        uint32_t s16 = 0;
        for (uint32_t i = 0; i < 16u; ++i) s16 += z[g * 16u + i];
        st->blk16_total += 1u;
        if (s16 == 16u) st->blk16_allzero += 1u;
    }
    for (uint32_t g = 0; g < 4u; ++g) {
        uint32_t s32 = 0;
        for (uint32_t i = 0; i < 32u; ++i) s32 += z[g * 32u + i];
        st->blk32_total += 1u;
        if (s32 == 32u) st->blk32_allzero += 1u;
    }
}

static void add_stats(Stats *dst, const Stats *src) {
    dst->weights += src->weights;
    dst->zeros += src->zeros;
    dst->blk4_total += src->blk4_total; dst->blk4_allzero += src->blk4_allzero;
    dst->blk16_total += src->blk16_total; dst->blk16_allzero += src->blk16_allzero;
    dst->blk32_total += src->blk32_total; dst->blk32_allzero += src->blk32_allzero;
    dst->blk128_total += src->blk128_total; dst->blk128_allzero += src->blk128_allzero;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <experts_ts.bin> [stride_experts]\n", argv[0]); return 2; }
    int stride = (argc >= 3) ? atoi(argv[2]) : 1;
    if (stride < 1) stride = 1;
    init_luts();

    FILE *fp = fopen(argv[1], "rb");
    if (!fp) { perror("fopen"); return 1; }
    uint8_t hdr[4096];
    if (fread(hdr, 1, sizeof(hdr), fp) != sizeof(hdr) || memcmp(hdr, "TFVTSPK1", 8) != 0) {
        fprintf(stderr, "bad header\n"); return 1;
    }
    uint32_t n_layers = rd32(hdr + 12);
    uint32_t n_experts = rd32(hdr + 16);
    uint32_t d_model = rd32(hdr + 20);
    uint32_t d_ff = rd32(hdr + 24);
    uint64_t idx_off = rd64(hdr + 32);
    uint64_t idx_bytes = rd64(hdr + 40);

    uint8_t *idx = (uint8_t *)malloc((size_t)idx_bytes);
    fseek(fp, (long)idx_off, SEEK_SET);
    if (fread(idx, 1, (size_t)idx_bytes, fp) != (size_t)idx_bytes) return 1;

    uint32_t max_rec = 0;
    for (uint32_t i = 0; i < n_layers * n_experts; ++i) {
        uint32_t r = rd32(idx + (size_t)i * 24u + 8u) + rd32(idx + (size_t)i * 24u + 12u);
        if (r > max_rec) max_rec = r;
    }
    uint8_t *buf = (uint8_t *)malloc(max_rec);

    Stats tot_p1 = {0}, tot_p2_pl0 = {0}, tot_p2_pl1 = {0};
    uint64_t tot_both_zero = 0, tot_p2_weights = 0;
    uint64_t cnt_p1 = 0, cnt_p2 = 0;

    printf("Pack: %s (%u layers x %u experts, D=%u, MI=%u, stride=%d)\n",
           argv[1], n_layers, n_experts, d_model, d_ff, stride);
    printf("Layer | p1_exp | p2_exp | ptq1_zero%% | ptq2_pl0%% | ptq2_pl1%% | ptq2_both0%% | blk4_0%%(p2_pl0/pl1) | blk32_0%%(p2_pl0/pl1)\n");

    for (uint32_t L = 0; L < n_layers; ++L) {
        Stats lp1 = {0}, lp2_0 = {0}, lp2_1 = {0};
        uint64_t lboth = 0, lp2w = 0;
        uint64_t lcp1 = 0, lcp2 = 0;
        for (uint32_t e = 0; e < n_experts; e += (uint32_t)stride) {
            const uint8_t *ent = idx + (size_t)(L * n_experts + e) * 24u;
            uint64_t off = rd64(ent + 0);
            uint32_t gu_b = rd32(ent + 8);
            uint32_t dn_b = rd32(ent + 12);
            uint8_t gear = ent[16];
            fseek(fp, (long)off, SEEK_SET);
            if (fread(buf, 1, (size_t)gu_b + dn_b, fp) != (size_t)gu_b + dn_b) return 1;
            uint32_t total_blks = ((2u * d_ff) * (d_model / 128u)) + (d_model * (d_ff / 128u));
            if (gear == 3u) {
                lcp1++;
                for (uint32_t b = 0; b < total_blks; ++b) accum_plane(buf + (size_t)b * 28u, &lp1);
            } else if (gear == 4u) {
                lcp2++;
                for (uint32_t b = 0; b < total_blks; ++b) {
                    const uint8_t *p0 = buf + (size_t)b * 56u;
                    const uint8_t *p1 = p0 + 28u;
                    accum_plane(p0, &lp2_0);
                    accum_plane(p1, &lp2_1);
                    /* Count weights where BOTH plane 0 and plane 1 are zero */
                    for (uint32_t m = 0; m < 24u; ++m) {
                        const uint8_t *a = g_lut5[p0[m]], *c = g_lut5[p1[m]];
                        lboth += (a[0] & c[0]) + (a[1] & c[1]) + (a[2] & c[2]) + (a[3] & c[3]) + (a[4] & c[4]);
                    }
                    for (uint32_t m = 24u; m < 26u; ++m) {
                        const uint8_t *a = g_lut4[p0[m]], *c = g_lut4[p1[m]];
                        lboth += (a[0] & c[0]) + (a[1] & c[1]) + (a[2] & c[2]) + (a[3] & c[3]);
                    }
                    lp2w += 128u;
                }
            }
        }
        cnt_p1 += lcp1; cnt_p2 += lcp2;
        add_stats(&tot_p1, &lp1);
        add_stats(&tot_p2_pl0, &lp2_0);
        add_stats(&tot_p2_pl1, &lp2_1);
        tot_both_zero += lboth;
        tot_p2_weights += lp2w;
        if (L == 0 || L == 10 || L == 20 || L == 30 || L == 39 || L == 40) {
            printf("  %2u  |   %3llu  |   %3llu  |   %6.2f%%  |   %6.2f%% |   %6.2f%% |     %6.2f%% |  %5.2f%% / %5.2f%%    |  %6.4f%% / %6.4f%%\n",
                   L, (unsigned long long)lcp1, (unsigned long long)lcp2,
                   lp1.weights ? 100.0 * lp1.zeros / lp1.weights : 0.0,
                   lp2_0.weights ? 100.0 * lp2_0.zeros / lp2_0.weights : 0.0,
                   lp2_1.weights ? 100.0 * lp2_1.zeros / lp2_1.weights : 0.0,
                   lp2w ? 100.0 * lboth / lp2w : 0.0,
                   lp2_0.blk4_total ? 100.0 * lp2_0.blk4_allzero / lp2_0.blk4_total : 0.0,
                   lp2_1.blk4_total ? 100.0 * lp2_1.blk4_allzero / lp2_1.blk4_total : 0.0,
                   lp2_0.blk32_total ? 100.0 * lp2_0.blk32_allzero / lp2_0.blk32_total : 0.0,
                   lp2_1.blk32_total ? 100.0 * lp2_1.blk32_allzero / lp2_1.blk32_total : 0.0);
        }
    }

    printf("\n=== OVERALL SUMMARY (sampled %llu ptq1_0, %llu ptq2_0 experts) ===\n",
           (unsigned long long)cnt_p1, (unsigned long long)cnt_p2);
    printf("ptq1_0 (1-plane): zero=%.3f%% | blk4_all0=%.3f%% | blk16_all0=%.4f%% | blk32_all0=%.5f%% | blk128_all0=%.5f%%\n",
           100.0 * tot_p1.zeros / (tot_p1.weights ? tot_p1.weights : 1),
           100.0 * tot_p1.blk4_allzero / (tot_p1.blk4_total ? tot_p1.blk4_total : 1),
           100.0 * tot_p1.blk16_allzero / (tot_p1.blk16_total ? tot_p1.blk16_total : 1),
           100.0 * tot_p1.blk32_allzero / (tot_p1.blk32_total ? tot_p1.blk32_total : 1),
           100.0 * tot_p1.blk128_allzero / (tot_p1.blk128_total ? tot_p1.blk128_total : 1));
    printf("ptq2_0 plane 0  : zero=%.3f%% | blk4_all0=%.3f%% | blk16_all0=%.4f%% | blk32_all0=%.5f%% | blk128_all0=%.5f%%\n",
           100.0 * tot_p2_pl0.zeros / (tot_p2_pl0.weights ? tot_p2_pl0.weights : 1),
           100.0 * tot_p2_pl0.blk4_allzero / (tot_p2_pl0.blk4_total ? tot_p2_pl0.blk4_total : 1),
           100.0 * tot_p2_pl0.blk16_allzero / (tot_p2_pl0.blk16_total ? tot_p2_pl0.blk16_total : 1),
           100.0 * tot_p2_pl0.blk32_allzero / (tot_p2_pl0.blk32_total ? tot_p2_pl0.blk32_total : 1),
           100.0 * tot_p2_pl0.blk128_allzero / (tot_p2_pl0.blk128_total ? tot_p2_pl0.blk128_total : 1));
    printf("ptq2_0 plane 1  : zero=%.3f%% | blk4_all0=%.3f%% | blk16_all0=%.4f%% | blk32_all0=%.5f%% | blk128_all0=%.5f%%\n",
           100.0 * tot_p2_pl1.zeros / (tot_p2_pl1.weights ? tot_p2_pl1.weights : 1),
           100.0 * tot_p2_pl1.blk4_allzero / (tot_p2_pl1.blk4_total ? tot_p2_pl1.blk4_total : 1),
           100.0 * tot_p2_pl1.blk16_allzero / (tot_p2_pl1.blk16_total ? tot_p2_pl1.blk16_total : 1),
           100.0 * tot_p2_pl1.blk32_allzero / (tot_p2_pl1.blk32_total ? tot_p2_pl1.blk32_total : 1),
           100.0 * tot_p2_pl1.blk128_allzero / (tot_p2_pl1.blk128_total ? tot_p2_pl1.blk128_total : 1));
    printf("ptq2_0 BOTH 0   : %.3f%%\n",
           100.0 * tot_both_zero / (tot_p2_weights ? tot_p2_weights : 1));

    free(buf); free(idx); fclose(fp);
    return 0;
}
