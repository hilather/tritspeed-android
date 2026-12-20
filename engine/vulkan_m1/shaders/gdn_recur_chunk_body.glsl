// Chunkwise parallel WY-formulation Gated DeltaNet recurrence body (included with GDN_BLK = 16u or 32u).
// Reduces STATE read/write traffic by (GDN_BLK / 2)x (8x at B=16, 16x at B=32) vs 2-token sequential
// gdn_recur_mb.comp while remaining mathematically identical (differences are FP32 reassociation only).
// Uses zero local arrays (vec4 register accumulators) and <= 30 KB shared memory (< 32 KB limit).
// Same 7 bindings and 36-byte push constants as gdn_recur_mb.comp; dispatch: (values, 1, 1), 128 threads/WG.
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer XBuf { uint16_t X[]; };        // [n_tok * x_stride]
layout(set = 0, binding = 1) readonly buffer FrontBuf { float FRONT[]; };  // [n_tok * ch]
layout(set = 0, binding = 2) buffer StateBuf { float STATE[]; };           // [2 * values * 128 * 128]
layout(set = 0, binding = 3) readonly buffer AlogBuf { float ALOG[]; };    // [values]
layout(set = 0, binding = 4) readonly buffer DtBuf { float DT[]; };        // [values]
layout(set = 0, binding = 5) readonly buffer NormBuf { float NORM[]; };    // [128]
layout(set = 0, binding = 6) writeonly buffer OutBuf { uint16_t OUT[]; };  // [n_tok * values * 128]

layout(push_constant) uniform PC {
    uint keys;          // 16
    uint values;        // 32
    uint gate_sigmoid;  // bit 0: 1 = sigmoid, 0 = silu
    uint norm_mid_bf16; // 1 = true
    float eps;
    uint cur_bank;      // 0 or 1 (starting bank)
    uint x_stride;      // element stride between tokens in X (PW_STRIDE)
    uint n_tok;         // even, >= 2
    uint tok_off;       // starting token offset in X, FRONT, OUT
} pc;

shared float sh_mat[GDN_BLK * 128u];   // Stage 1: k[0..B-1][128]; Stage 2/3: c[0..B-1][128]
shared float sh_M[GDN_BLK * GDN_BLK];  // strictly lower-tri M[i][j] = exp(G_i - G_j) * (k_i . k_j)
shared float sh_Q[GDN_BLK * GDN_BLK];  // lower-tri Q[i][j] = exp(G_i - G_j) * (q_i . k_j)
// Reused cooperative slab:
// - Step 2: q[0..B-1][r0..r0+31] (32-float coalesced loads, 1x read of q from FRONT)
// - Step 5: q[r..r+15][0..B-1] in [0..16*B-1] and pre-scaled k[r..r+15][0..B-1] in [16*B..32*B-1]
shared float sh_tmp[GDN_BLK * 32u];
shared float sh_ld[GDN_BLK];
shared float sh_G[GDN_BLK];
shared float sh_expG[GDN_BLK];
shared float sh_decay[GDN_BLK];
shared float sh_beta[GDN_BLK];
shared float sh_kt_sc[GDN_BLK];
shared float sh_kp_sc[GDN_BLK];
shared float sh_ys0[4];
shared float sh_ys1[4];

void main() {
    if (pc.n_tok < 2u) return;
    uint d = gl_LocalInvocationID.x; // 0..127
    uint head = gl_WorkGroupID.x;    // 0..values-1
    uint ch = pc.keys * 256u + pc.values * 128u;
    uint kh = head / (pc.values / pc.keys);
    uint out_stride = pc.values * 128u;
    uint lane = d & 31u;
    uint warp = d >> 5u;
    bool use_sig = (pc.gate_sigmoid & 1u) != 0u;

    float alog = 0.0;
    float dt = 0.0;
    if (d < GDN_BLK) {
        alog = exp(ALOG[head]);
        dt = DT[head];
    }
    float norm_d = NORM[d];

    uint bank_elems = pc.values * 128u * 128u;
    uint work_base = pc.cur_bank * bank_elems + head * 128u * 128u;

    uint n_units = pc.n_tok >> 1u;
    uint last_bank = pc.cur_bank ^ ((n_units - 1u) & 1u);
    uint alt_bank = 1u - last_bank;
    uint last_base = last_bank * bank_elems + head * 128u * 128u;
    uint alt_base = alt_bank * bank_elems + head * 128u * 128u;

    uint k_head_off = pc.keys * 128u + kh * 128u;
    uint q_head_off = kh * 128u;
    uint v_head_off = 2u * pc.keys * 128u + head * 128u;

    uint rr16 = d & 15u;
    uint bgrp16 = d >> 4u;

    for (uint t_blk = 0u; t_blk < pc.n_tok; t_blk += GDN_BLK) {
        uint B = min(GDN_BLK, pc.n_tok - t_blk);
        uint t0 = pc.tok_off + t_blk;
        bool is_last = (t_blk + B >= pc.n_tok);

        // Step 1: Load k[0..B-1] into sh_mat (coalesced), compute log-decay, decay, beta in parallel.
        for (uint i = 0u; i < B; ++i) {
            sh_mat[i * 128u + d] = FRONT[(t0 + i) * ch + k_head_off + d];
        }
        if (d < B) {
            uint xt = (t0 + d) * pc.x_stride;
            float ap = bf(X[xt + ch + pc.values * 129u + head]) + dt;
            float sp = ap > 20.0 ? ap : log(1.0 + exp(ap));
            float ld = -alog * sp;
            sh_ld[d] = ld;
            sh_decay[d] = exp(ld);
            sh_beta[d] = cut(tf_sigmoid(bf(X[xt + ch + pc.values * 128u + head])));
        }
        barrier();

        // Prefix sum G[i] = sum_{r=0..i} log_decay[r] <= 0.
        if (d == 0u) {
            float gacc = 0.0;
            for (uint i = 0u; i < B; ++i) {
                gacc += sh_ld[i];
                sh_G[i] = gacc;
            }
        }
        barrier();

        if (d < B) {
            sh_expG[d] = exp(sh_G[d]);
            sh_kt_sc[d] = exp(sh_G[B - 1u] - sh_G[d]);
            if (is_last && d + 1u < B) {
                sh_kp_sc[d] = exp(sh_G[B - 2u] - sh_G[d]);
            }
        }
        barrier();

        // Step 2: Coalesced r-tiled computation of lower-triangular M[i][j] (j < i) and Q[i][j] (j <= i).
        // Each q vector is read from FRONT exactly once (32-float coalesced warp loads into sh_tmp).
        uint n_pairs = (B * (B + 1u)) >> 1u;
        for (uint r0 = 0u; r0 < 128u; r0 += 32u) {
            for (uint bi = warp; bi < B; bi += 4u) {
                sh_tmp[bi * 32u + lane] = FRONT[(t0 + bi) * ch + q_head_off + r0 + lane];
            }
            barrier();

            for (uint p = d; p < n_pairs; p += 128u) {
                uint i = uint(floor(0.5 * (sqrt(float(8u * p + 1u)) - 1.0)));
                while (((i + 1u) * (i + 2u)) >> 1u <= p) ++i;
                while (((i * (i + 1u)) >> 1u) > p) --i;
                uint j = p - ((i * (i + 1u)) >> 1u);

                uint qi_base = i * 32u;
                uint ki_base = i * 128u + r0;
                uint kj_base = j * 128u + r0;
                float dqk = (r0 == 0u) ? 0.0 : sh_Q[i * GDN_BLK + j];
                if (j < i) {
                    float dkk = (r0 == 0u) ? 0.0 : sh_M[i * GDN_BLK + j];
                    for (uint r = 0u; r < 32u; r += 4u) {
                        float kj0 = sh_mat[kj_base + r + 0u];
                        float kj1 = sh_mat[kj_base + r + 1u];
                        float kj2 = sh_mat[kj_base + r + 2u];
                        float kj3 = sh_mat[kj_base + r + 3u];
                        dqk = fma(sh_tmp[qi_base + r + 0u], kj0, dqk);
                        dqk = fma(sh_tmp[qi_base + r + 1u], kj1, dqk);
                        dqk = fma(sh_tmp[qi_base + r + 2u], kj2, dqk);
                        dqk = fma(sh_tmp[qi_base + r + 3u], kj3, dqk);
                        dkk = fma(sh_mat[ki_base + r + 0u], kj0, dkk);
                        dkk = fma(sh_mat[ki_base + r + 1u], kj1, dkk);
                        dkk = fma(sh_mat[ki_base + r + 2u], kj2, dkk);
                        dkk = fma(sh_mat[ki_base + r + 3u], kj3, dkk);
                    }
                    if (r0 == 96u) {
                        float dec = exp(sh_G[i] - sh_G[j]);
                        dqk *= dec;
                        dkk *= dec;
                    }
                    sh_Q[i * GDN_BLK + j] = dqk;
                    sh_M[i * GDN_BLK + j] = dkk;
                } else {
                    for (uint r = 0u; r < 32u; r += 4u) {
                        dqk = fma(sh_tmp[qi_base + r + 0u], sh_mat[kj_base + r + 0u], dqk);
                        dqk = fma(sh_tmp[qi_base + r + 1u], sh_mat[kj_base + r + 1u], dqk);
                        dqk = fma(sh_tmp[qi_base + r + 2u], sh_mat[kj_base + r + 2u], dqk);
                        dqk = fma(sh_tmp[qi_base + r + 3u], sh_mat[kj_base + r + 3u], dqk);
                    }
                    sh_Q[i * GDN_BLK + j] = dqk;
                }
            }
            barrier();
        }

        // Step 3 (Pass 1 over STATE): read STATE once, accumulate p0[i] = (S_prev^T k_i)[d].
        vec4 p0 = vec4(0.0), p1 = vec4(0.0), p2 = vec4(0.0), p3 = vec4(0.0);
#if GDN_BLK_N == 32
        vec4 p4 = vec4(0.0), p5 = vec4(0.0), p6 = vec4(0.0), p7 = vec4(0.0);
#endif
        if (B == GDN_BLK) {
            for (uint r = 0u; r < 128u; ++r) {
                float s = STATE[work_base + r * 128u + d];
                p0.x = fma(s, sh_mat[ 0u * 128u + r], p0.x);
                p0.y = fma(s, sh_mat[ 1u * 128u + r], p0.y);
                p0.z = fma(s, sh_mat[ 2u * 128u + r], p0.z);
                p0.w = fma(s, sh_mat[ 3u * 128u + r], p0.w);
                p1.x = fma(s, sh_mat[ 4u * 128u + r], p1.x);
                p1.y = fma(s, sh_mat[ 5u * 128u + r], p1.y);
                p1.z = fma(s, sh_mat[ 6u * 128u + r], p1.z);
                p1.w = fma(s, sh_mat[ 7u * 128u + r], p1.w);
                p2.x = fma(s, sh_mat[ 8u * 128u + r], p2.x);
                p2.y = fma(s, sh_mat[ 9u * 128u + r], p2.y);
                p2.z = fma(s, sh_mat[10u * 128u + r], p2.z);
                p2.w = fma(s, sh_mat[11u * 128u + r], p2.w);
                p3.x = fma(s, sh_mat[12u * 128u + r], p3.x);
                p3.y = fma(s, sh_mat[13u * 128u + r], p3.y);
                p3.z = fma(s, sh_mat[14u * 128u + r], p3.z);
                p3.w = fma(s, sh_mat[15u * 128u + r], p3.w);
#if GDN_BLK_N == 32
                p4.x = fma(s, sh_mat[16u * 128u + r], p4.x);
                p4.y = fma(s, sh_mat[17u * 128u + r], p4.y);
                p4.z = fma(s, sh_mat[18u * 128u + r], p4.z);
                p4.w = fma(s, sh_mat[19u * 128u + r], p4.w);
                p5.x = fma(s, sh_mat[20u * 128u + r], p5.x);
                p5.y = fma(s, sh_mat[21u * 128u + r], p5.y);
                p5.z = fma(s, sh_mat[22u * 128u + r], p5.z);
                p5.w = fma(s, sh_mat[23u * 128u + r], p5.w);
                p6.x = fma(s, sh_mat[24u * 128u + r], p6.x);
                p6.y = fma(s, sh_mat[25u * 128u + r], p6.y);
                p6.z = fma(s, sh_mat[26u * 128u + r], p6.z);
                p6.w = fma(s, sh_mat[27u * 128u + r], p6.w);
                p7.x = fma(s, sh_mat[28u * 128u + r], p7.x);
                p7.y = fma(s, sh_mat[29u * 128u + r], p7.y);
                p7.z = fma(s, sh_mat[30u * 128u + r], p7.z);
                p7.w = fma(s, sh_mat[31u * 128u + r], p7.w);
#endif
            }
        } else {
            for (uint r = 0u; r < 128u; ++r) {
                float s = STATE[work_base + r * 128u + d];
                p0.x = fma(s, sh_mat[0u * 128u + r], p0.x);
                p0.y = fma(s, sh_mat[1u * 128u + r], p0.y);
                if (B >  2u) p0.z = fma(s, sh_mat[ 2u * 128u + r], p0.z);
                if (B >  3u) p0.w = fma(s, sh_mat[ 3u * 128u + r], p0.w);
                if (B >  4u) p1.x = fma(s, sh_mat[ 4u * 128u + r], p1.x);
                if (B >  5u) p1.y = fma(s, sh_mat[ 5u * 128u + r], p1.y);
                if (B >  6u) p1.z = fma(s, sh_mat[ 6u * 128u + r], p1.z);
                if (B >  7u) p1.w = fma(s, sh_mat[ 7u * 128u + r], p1.w);
                if (B >  8u) p2.x = fma(s, sh_mat[ 8u * 128u + r], p2.x);
                if (B >  9u) p2.y = fma(s, sh_mat[ 9u * 128u + r], p2.y);
                if (B > 10u) p2.z = fma(s, sh_mat[10u * 128u + r], p2.z);
                if (B > 11u) p2.w = fma(s, sh_mat[11u * 128u + r], p2.w);
                if (B > 12u) p3.x = fma(s, sh_mat[12u * 128u + r], p3.x);
                if (B > 13u) p3.y = fma(s, sh_mat[13u * 128u + r], p3.y);
                if (B > 14u) p3.z = fma(s, sh_mat[14u * 128u + r], p3.z);
                if (B > 15u) p3.w = fma(s, sh_mat[15u * 128u + r], p3.w);
#if GDN_BLK_N == 32
                if (B > 16u) p4.x = fma(s, sh_mat[16u * 128u + r], p4.x);
                if (B > 17u) p4.y = fma(s, sh_mat[17u * 128u + r], p4.y);
                if (B > 18u) p4.z = fma(s, sh_mat[18u * 128u + r], p4.z);
                if (B > 19u) p4.w = fma(s, sh_mat[19u * 128u + r], p4.w);
                if (B > 20u) p5.x = fma(s, sh_mat[20u * 128u + r], p5.x);
                if (B > 21u) p5.y = fma(s, sh_mat[21u * 128u + r], p5.y);
                if (B > 22u) p5.z = fma(s, sh_mat[22u * 128u + r], p5.z);
                if (B > 23u) p5.w = fma(s, sh_mat[23u * 128u + r], p5.w);
                if (B > 24u) p6.x = fma(s, sh_mat[24u * 128u + r], p6.x);
                if (B > 25u) p6.y = fma(s, sh_mat[25u * 128u + r], p6.y);
                if (B > 26u) p6.z = fma(s, sh_mat[26u * 128u + r], p6.z);
                if (B > 27u) p6.w = fma(s, sh_mat[27u * 128u + r], p6.w);
                if (B > 28u) p7.x = fma(s, sh_mat[28u * 128u + r], p7.x);
                if (B > 29u) p7.y = fma(s, sh_mat[29u * 128u + r], p7.y);
                if (B > 30u) p7.z = fma(s, sh_mat[30u * 128u + r], p7.z);
                if (B > 31u) p7.w = fma(s, sh_mat[31u * 128u + r], p7.w);
#endif
            }
        }
        barrier();

        // Step 4: Forward substitution for c[0..B-1][d] in-place into sh_mat (replaces k).
#define GDN_SOLVE_C(I, PVAL)                                                        \
        if ((I) < B) {                                                              \
            float vd = cut(FRONT[(t0 + (I)) * ch + v_head_off + d]);                \
            float acc = (PVAL) * sh_expG[(I)];                                      \
            uint mb = (I) * GDN_BLK;                                                \
            for (uint j = 0u; j < (I); ++j) {                                       \
                acc = fma(sh_M[mb + j], sh_mat[j * 128u + d], acc);                 \
            }                                                                       \
            sh_mat[(I) * 128u + d] = (vd - acc) * sh_beta[(I)];                     \
        }

        GDN_SOLVE_C( 0u, p0.x) GDN_SOLVE_C( 1u, p0.y) GDN_SOLVE_C( 2u, p0.z) GDN_SOLVE_C( 3u, p0.w)
        GDN_SOLVE_C( 4u, p1.x) GDN_SOLVE_C( 5u, p1.y) GDN_SOLVE_C( 6u, p1.z) GDN_SOLVE_C( 7u, p1.w)
        GDN_SOLVE_C( 8u, p2.x) GDN_SOLVE_C( 9u, p2.y) GDN_SOLVE_C(10u, p2.z) GDN_SOLVE_C(11u, p2.w)
        GDN_SOLVE_C(12u, p3.x) GDN_SOLVE_C(13u, p3.y) GDN_SOLVE_C(14u, p3.z) GDN_SOLVE_C(15u, p3.w)
#if GDN_BLK_N == 32
        GDN_SOLVE_C(16u, p4.x) GDN_SOLVE_C(17u, p4.y) GDN_SOLVE_C(18u, p4.z) GDN_SOLVE_C(19u, p4.w)
        GDN_SOLVE_C(20u, p5.x) GDN_SOLVE_C(21u, p5.y) GDN_SOLVE_C(22u, p5.z) GDN_SOLVE_C(23u, p5.w)
        GDN_SOLVE_C(24u, p6.x) GDN_SOLVE_C(25u, p6.y) GDN_SOLVE_C(26u, p6.z) GDN_SOLVE_C(27u, p6.w)
        GDN_SOLVE_C(28u, p7.x) GDN_SOLVE_C(29u, p7.y) GDN_SOLVE_C(30u, p7.z) GDN_SOLVE_C(31u, p7.w)
#endif
#undef GDN_SOLVE_C
        barrier();

        // Step 5 (Pass 2 over STATE): read STATE once, accumulate q0[i] = (S_prev^T q_i)[d] AND update STATE!
        // Stage 16 rows of q and pre-scaled k per barrier in sh_tmp using 16-float coalesced loads.
        p0 = vec4(0.0); p1 = vec4(0.0); p2 = vec4(0.0); p3 = vec4(0.0);
#if GDN_BLK_N == 32
        p4 = vec4(0.0); p5 = vec4(0.0); p6 = vec4(0.0); p7 = vec4(0.0);
#endif
        float exp_G_last = sh_expG[B - 1u];
        float exp_G_prev = is_last ? sh_expG[B - 2u] : 0.0;
        float dec_last   = sh_decay[B - 1u];

        for (uint r = 0u; r < 128u; r += 16u) {
            for (uint bi = bgrp16; bi < B; bi += 8u) {
                uint fb = (t0 + bi) * ch + r + rr16;
                sh_tmp[rr16 * GDN_BLK + bi] = FRONT[fb + q_head_off];
                float kval = FRONT[fb + k_head_off];
                if (!is_last) {
                    kval *= sh_kt_sc[bi];
                } else if (bi + 1u < B) {
                    kval *= sh_kp_sc[bi];
                }
                sh_tmp[(16u + rr16) * GDN_BLK + bi] = kval;
            }
            barrier();

            for (uint dr = 0u; dr < 16u; ++dr) {
                uint off = (r + dr) * 128u + d;
                float s = STATE[work_base + off];
                uint qb = dr * GDN_BLK;
                uint kb = (16u + dr) * GDN_BLK;

                if (B == GDN_BLK) {
                    p0.x = fma(s, sh_tmp[qb +  0u], p0.x); p0.y = fma(s, sh_tmp[qb +  1u], p0.y);
                    p0.z = fma(s, sh_tmp[qb +  2u], p0.z); p0.w = fma(s, sh_tmp[qb +  3u], p0.w);
                    p1.x = fma(s, sh_tmp[qb +  4u], p1.x); p1.y = fma(s, sh_tmp[qb +  5u], p1.y);
                    p1.z = fma(s, sh_tmp[qb +  6u], p1.z); p1.w = fma(s, sh_tmp[qb +  7u], p1.w);
                    p2.x = fma(s, sh_tmp[qb +  8u], p2.x); p2.y = fma(s, sh_tmp[qb +  9u], p2.y);
                    p2.z = fma(s, sh_tmp[qb + 10u], p2.z); p2.w = fma(s, sh_tmp[qb + 11u], p2.w);
                    p3.x = fma(s, sh_tmp[qb + 12u], p3.x); p3.y = fma(s, sh_tmp[qb + 13u], p3.y);
                    p3.z = fma(s, sh_tmp[qb + 14u], p3.z); p3.w = fma(s, sh_tmp[qb + 15u], p3.w);
#if GDN_BLK_N == 32
                    p4.x = fma(s, sh_tmp[qb + 16u], p4.x); p4.y = fma(s, sh_tmp[qb + 17u], p4.y);
                    p4.z = fma(s, sh_tmp[qb + 18u], p4.z); p4.w = fma(s, sh_tmp[qb + 19u], p4.w);
                    p5.x = fma(s, sh_tmp[qb + 20u], p5.x); p5.y = fma(s, sh_tmp[qb + 21u], p5.y);
                    p5.z = fma(s, sh_tmp[qb + 22u], p5.z); p5.w = fma(s, sh_tmp[qb + 23u], p5.w);
                    p6.x = fma(s, sh_tmp[qb + 24u], p6.x); p6.y = fma(s, sh_tmp[qb + 25u], p6.y);
                    p6.z = fma(s, sh_tmp[qb + 26u], p6.z); p6.w = fma(s, sh_tmp[qb + 27u], p6.w);
                    p7.x = fma(s, sh_tmp[qb + 28u], p7.x); p7.y = fma(s, sh_tmp[qb + 29u], p7.y);
                    p7.z = fma(s, sh_tmp[qb + 30u], p7.z); p7.w = fma(s, sh_tmp[qb + 31u], p7.w);
#endif
                } else {
                    p0.x = fma(s, sh_tmp[qb + 0u], p0.x);
                    p0.y = fma(s, sh_tmp[qb + 1u], p0.y);
                    if (B >  2u) p0.z = fma(s, sh_tmp[qb +  2u], p0.z);
                    if (B >  3u) p0.w = fma(s, sh_tmp[qb +  3u], p0.w);
                    if (B >  4u) p1.x = fma(s, sh_tmp[qb +  4u], p1.x);
                    if (B >  5u) p1.y = fma(s, sh_tmp[qb +  5u], p1.y);
                    if (B >  6u) p1.z = fma(s, sh_tmp[qb +  6u], p1.z);
                    if (B >  7u) p1.w = fma(s, sh_tmp[qb +  7u], p1.w);
                    if (B >  8u) p2.x = fma(s, sh_tmp[qb +  8u], p2.x);
                    if (B >  9u) p2.y = fma(s, sh_tmp[qb +  9u], p2.y);
                    if (B > 10u) p2.z = fma(s, sh_tmp[qb + 10u], p2.z);
                    if (B > 11u) p2.w = fma(s, sh_tmp[qb + 11u], p2.w);
                    if (B > 12u) p3.x = fma(s, sh_tmp[qb + 12u], p3.x);
                    if (B > 13u) p3.y = fma(s, sh_tmp[qb + 13u], p3.y);
                    if (B > 14u) p3.z = fma(s, sh_tmp[qb + 14u], p3.z);
                    if (B > 15u) p3.w = fma(s, sh_tmp[qb + 15u], p3.w);
#if GDN_BLK_N == 32
                    if (B > 16u) p4.x = fma(s, sh_tmp[qb + 16u], p4.x);
                    if (B > 17u) p4.y = fma(s, sh_tmp[qb + 17u], p4.y);
                    if (B > 18u) p4.z = fma(s, sh_tmp[qb + 18u], p4.z);
                    if (B > 19u) p4.w = fma(s, sh_tmp[qb + 19u], p4.w);
                    if (B > 20u) p5.x = fma(s, sh_tmp[qb + 20u], p5.x);
                    if (B > 21u) p5.y = fma(s, sh_tmp[qb + 21u], p5.y);
                    if (B > 22u) p5.z = fma(s, sh_tmp[qb + 22u], p5.z);
                    if (B > 23u) p5.w = fma(s, sh_tmp[qb + 23u], p5.w);
                    if (B > 24u) p6.x = fma(s, sh_tmp[qb + 24u], p6.x);
                    if (B > 25u) p6.y = fma(s, sh_tmp[qb + 25u], p6.y);
                    if (B > 26u) p6.z = fma(s, sh_tmp[qb + 26u], p6.z);
                    if (B > 27u) p6.w = fma(s, sh_tmp[qb + 27u], p6.w);
                    if (B > 28u) p7.x = fma(s, sh_tmp[qb + 28u], p7.x);
                    if (B > 29u) p7.y = fma(s, sh_tmp[qb + 29u], p7.y);
                    if (B > 30u) p7.z = fma(s, sh_tmp[qb + 30u], p7.z);
                    if (B > 31u) p7.w = fma(s, sh_tmp[qb + 31u], p7.w);
#endif
                }

                if (!is_last) {
                    // Non-last block always has B == GDN_BLK; 4x unrolled FMA with pre-scaled k.
                    float acc = s * exp_G_last;
                    for (uint j = 0u; j < GDN_BLK; j += 4u) {
                        acc = fma(sh_tmp[kb + j + 0u], sh_mat[(j + 0u) * 128u + d], acc);
                        acc = fma(sh_tmp[kb + j + 1u], sh_mat[(j + 1u) * 128u + d], acc);
                        acc = fma(sh_tmp[kb + j + 2u], sh_mat[(j + 2u) * 128u + d], acc);
                        acc = fma(sh_tmp[kb + j + 3u], sh_mat[(j + 3u) * 128u + d], acc);
                    }
                    STATE[work_base + off] = acc;
                } else {
                    float s_prev = s * exp_G_prev;
                    for (uint j = 0u; j + 1u < B; ++j) {
                        s_prev = fma(sh_tmp[kb + j], sh_mat[j * 128u + d], s_prev);
                    }
                    STATE[last_base + off] = s_prev;
                    STATE[alt_base + off] = fma(s_prev, dec_last, sh_tmp[kb + (B - 1u)] * sh_mat[(B - 1u) * 128u + d]);
                }
            }
            barrier();
        }

        // Step 6: Compute y[i] = exp(G_i)*q0[i] + sum_{j<=i} Q[i][j]*c[j], RMSNorm, gate, store OUT (2 tokens per barrier).
#define GDN_OUT_PAIR(I0, Q0V, I1, Q1V)                                              \
        if ((I0) < B) {                                                             \
            float y0 = (Q0V) * sh_expG[(I0)];                                       \
            uint qb0 = (I0) * GDN_BLK;                                              \
            for (uint j = 0u; j <= (I0); ++j) y0 = fma(sh_Q[qb0 + j], sh_mat[j * 128u + d], y0); \
            float y1 = (Q1V) * sh_expG[(I1)];                                       \
            uint qb1 = (I1) * GDN_BLK;                                              \
            for (uint j = 0u; j <= (I1); ++j) y1 = fma(sh_Q[qb1 + j], sh_mat[j * 128u + d], y1); \
            float yf0 = bf(to_bf16(y0));                                            \
            float yf1 = bf(to_bf16(y1));                                            \
            float r_s0 = xor_reduce32(yf0 * yf0);                                   \
            float r_s1 = xor_reduce32(yf1 * yf1);                                   \
            if (lane == 0u) { sh_ys0[warp] = r_s0; sh_ys1[warp] = r_s1; }           \
            barrier();                                                              \
            float ss0 = (sh_ys0[0] + sh_ys0[1]) + (sh_ys0[2] + sh_ys0[3]);          \
            float ss1 = (sh_ys1[0] + sh_ys1[1]) + (sh_ys1[2] + sh_ys1[3]);          \
            float inv0 = 1.0 / sqrt(ss0 / 128.0 + pc.eps);                          \
            float inv1 = 1.0 / sqrt(ss1 / 128.0 + pc.eps);                          \
            float w0 = cut(yf0 * inv0) * norm_d;                                    \
            float w1 = cut(yf1 * inv1) * norm_d;                                    \
            if (pc.norm_mid_bf16 != 0u) { w0 = cut(w0); w1 = cut(w1); }             \
            uint ta = t0 + (I0);                                                    \
            uint tb = t0 + (I1);                                                    \
            float z0 = bf(X[ta * pc.x_stride + ch + head * 128u + d]);              \
            float z1 = bf(X[tb * pc.x_stride + ch + head * 128u + d]);              \
            float g0 = use_sig ? tf_sigmoid(z0) : tf_silu(z0);                      \
            float g1 = use_sig ? tf_sigmoid(z1) : tf_silu(z1);                      \
            OUT[ta * out_stride + head * 128u + d] = to_bf16(w0 * g0);              \
            OUT[tb * out_stride + head * 128u + d] = to_bf16(w1 * g1);              \
            barrier();                                                              \
        }

        GDN_OUT_PAIR( 0u, p0.x,  1u, p0.y) GDN_OUT_PAIR( 2u, p0.z,  3u, p0.w)
        GDN_OUT_PAIR( 4u, p1.x,  5u, p1.y) GDN_OUT_PAIR( 6u, p1.z,  7u, p1.w)
        GDN_OUT_PAIR( 8u, p2.x,  9u, p2.y) GDN_OUT_PAIR(10u, p2.z, 11u, p2.w)
        GDN_OUT_PAIR(12u, p3.x, 13u, p3.y) GDN_OUT_PAIR(14u, p3.z, 15u, p3.w)
#if GDN_BLK_N == 32
        GDN_OUT_PAIR(16u, p4.x, 17u, p4.y) GDN_OUT_PAIR(18u, p4.z, 19u, p4.w)
        GDN_OUT_PAIR(20u, p5.x, 21u, p5.y) GDN_OUT_PAIR(22u, p5.z, 23u, p5.w)
        GDN_OUT_PAIR(24u, p6.x, 25u, p6.y) GDN_OUT_PAIR(26u, p6.z, 27u, p6.w)
        GDN_OUT_PAIR(28u, p7.x, 29u, p7.y) GDN_OUT_PAIR(30u, p7.z, 31u, p7.w)
#endif
#undef GDN_OUT_PAIR
    }
}
