// Shared body for chunk-wide GQA-shared QSA causal attention (4 GQA heads x 4 query tokens = 16x KV reuse).
// Exact binary-tree reduction order + NoContraction (precise) + single-exp online softmax matching
// qsa_attn.comp and qsa_attn_mb.comp bit-for-bit.
//
// Optimizations vs v1:
//   1. When QSA_SG64 is defined (Adreno 840 / 64-lane waves): drops dead 4 KB sh_half SLM completely
//      and removes the sg64 branch from the inner KV loop.
//   2. Double-buffered TILE=8 SLM (shK[2][8][128] + shV[2][8][128] = 16 KB, packed 2x bf16/uint)
//      with coalesced 16-byte uvec4 global loads (only 1 K + 1 V load/thread per 8 KV positions),
//      cutting barriers in half (1 barrier per 8 KV) and overlapping next-tile loads with compute.
//   3. Single exp() per token per KV position (sc > m ? exp(m-sc) : exp(sc-m)) -> 2x fewer SFU ops.
//   4. Branchless interior fast path when cnt == 4 && base + 7 <= p0_lim (>99% of tiles at 7.5k).
//
// Dispatch: (NQ / 4, (n_tok + 3) / 4, 1) with 256 threads/group (1D local_size_x = 256 so gl_SubgroupInvocationID
// is strictly linear on Adreno: 4 waves of 64 lanes, t = tid & 63, wy = tid >> 6).
// Requires hd == 256 and (NQ / NKV) % 4 == 0.
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer QBuf { uint16_t Q[]; };      // [n_tok * NQ * HD]
layout(set = 0, binding = 1) readonly buffer QkvBuf { uint16_t P[]; };    // [n_tok * qsa_pw]
layout(set = 0, binding = 2) readonly buffer KcBuf { uvec4 KC8[]; };      // [max_ctx * NKV * (HD/8)]
layout(set = 0, binding = 3) readonly buffer VcBuf { uvec4 VC8[]; };      // [max_ctx * NKV * (HD/8)]
layout(set = 0, binding = 4) writeonly buffer OutBuf { uint16_t OUT[]; }; // [n_tok * NQ * HD]

layout(push_constant) uniform PC {
    uint nq;      // 16
    uint nkv;     // 2
    uint hd;      // 256
    uint pos0;    // first token position in chunk
    uint n_tok;   // tokens in chunk
    uint qsa_pw;  // stride of P per token
    float scale;  // 1 / sqrt(256) = 0.0625
    uint tok_off; // starting token offset in Q, P, OUT
} pc;

shared uint shK[2][8][128]; // 8 KB (packed 2x bf16 per uint)
shared uint shV[2][8][128]; // 8 KB (packed 2x bf16 per uint)
#ifndef QSA_SG64
shared vec4 sh_half[4][64]; // 4 KB (fallback only on subgroupSize < 64)
#endif

vec4 reduce64_v4(vec4 v_in, uint t, uint wy, uint sgsz) {
    precise vec4 v = v_in;
#ifdef QSA_SG64
    v += subgroupShuffleXor(v, 32u);
    v += subgroupShuffleXor(v, 16u);
    v += subgroupShuffleXor(v, 8u);
#else
    if (sgsz >= 64u) {
        v += subgroupShuffleXor(v, 32u);
    } else {
        sh_half[wy][t] = v;
        barrier();
        v += sh_half[wy][t ^ 32u];
        barrier();
    }
    if (sgsz >= 32u) {
        v += subgroupShuffleXor(v, 16u);
    } else {
        sh_half[wy][t] = v;
        barrier();
        v += sh_half[wy][t ^ 16u];
        barrier();
    }
    if (sgsz >= 16u) {
        v += subgroupShuffleXor(v, 8u);
    } else {
        sh_half[wy][t] = v;
        barrier();
        v += sh_half[wy][t ^ 8u];
        barrier();
    }
#endif
    v += subgroupShuffleXor(v, 4u);
    v += subgroupShuffleXor(v, 2u);
    v += subgroupShuffleXor(v, 1u);
    return v;
}

#define UNPACK_BF16_HALF(W, HI) uintBitsToFloat((HI) ? ((W) & 0xffff0000u) : (((W) & 0xffffu) << 16u))

#define LOAD_KV_TILE(BUF_IDX, BASE_POS)                                             \
    if ((BASE_POS) + p_row < ntok_max) {                                            \
        uint kv8 = (((BASE_POS) + p_row) * pc.nkv + kvh) * 32u + col8;              \
        uvec4 kv = KC8[kv8];                                                        \
        shK[BUF_IDX][p_row][col4 + 0u] = kv.x;                                      \
        shK[BUF_IDX][p_row][col4 + 1u] = kv.y;                                      \
        shK[BUF_IDX][p_row][col4 + 2u] = kv.z;                                      \
        shK[BUF_IDX][p_row][col4 + 3u] = kv.w;                                      \
        uvec4 vv_raw = VC8[kv8];                                                    \
        shV[BUF_IDX][p_row][col4 + 0u] = vv_raw.x;                                  \
        shV[BUF_IDX][p_row][col4 + 1u] = vv_raw.y;                                  \
        shV[BUF_IDX][p_row][col4 + 2u] = vv_raw.z;                                  \
        shV[BUF_IDX][p_row][col4 + 3u] = vv_raw.w;                                  \
    }

#define QSA_ONLINE_STEP(DOT_VAL, M_VAR, L_VAR, ACC_VAR)                             \
    {                                                                               \
        precise float sc = (DOT_VAL) * pc.scale;                                    \
        precise float al, pr;                                                       \
        if (sc > (M_VAR)) {                                                         \
            al = exp((M_VAR) - sc);                                                 \
            pr = 1.0;                                                               \
            (M_VAR) = sc;                                                           \
        } else {                                                                    \
            al = 1.0;                                                               \
            pr = exp(sc - (M_VAR));                                                 \
        }                                                                           \
        precise vec4 pv = pr * vv;                                                  \
        (ACC_VAR) = fma((ACC_VAR), vec4(al), pv);                                   \
        (L_VAR) = fma((L_VAR), al, pr);                                             \
    }

void main() {
    uint tid = gl_LocalInvocationID.x;  // 0..255 (1D linear -> exact subgroup lane order on Adreno!)
    uint t = tid & 63u;                 // 0..63
    uint wy = tid >> 6u;                // 0..3
    uint head = gl_WorkGroupID.x * 4u + wy;
    uint t0 = gl_WorkGroupID.y * 4u;
    if (t0 >= pc.n_tok) return;

    uint kvh = (gl_WorkGroupID.x * 4u) / (pc.nq / pc.nkv);
    uint q_stride = pc.nq * pc.hd;
    uint cnt = min(4u, pc.n_tok - t0);
    uint sgsz = gl_SubgroupSize;

    uint d0 = t;
    uint d1 = t + 64u;
    uint d2 = t + 128u;
    uint d3 = t + 192u;

    uint w0_idx = t >> 1u;
    uint w1_idx = w0_idx + 32u;
    uint w2_idx = w0_idx + 64u;
    uint w3_idx = w0_idx + 96u;
    bool hi_half = (t & 1u) != 0u;

    uint p_row = tid >> 5u;             // 0..7 (8 KV positions loaded in parallel)
    uint col8 = tid & 31u;              // 0..31 (32 uvec4s = 256 bf16 dims)
    uint col4 = col8 << 2u;             // 0..124 (4 uints per uvec4)

    uint t1 = (cnt > 1u) ? (t0 + 1u) : t0;
    uint t2 = (cnt > 2u) ? (t0 + 2u) : t0;
    uint t3 = (cnt > 3u) ? (t0 + 3u) : t0;

    uint g0 = pc.tok_off + t0;
    uint g1 = pc.tok_off + t1;
    uint g2 = pc.tok_off + t2;
    uint g3 = pc.tok_off + t3;

    uint qb0 = g0 * q_stride + head * pc.hd;
    uint qb1 = g1 * q_stride + head * pc.hd;
    uint qb2 = g2 * q_stride + head * pc.hd;
    uint qb3 = g3 * q_stride + head * pc.hd;

    vec4 q0 = vec4(bf(Q[qb0 + d0]), (cnt > 1u) ? bf(Q[qb1 + d0]) : 0.0, (cnt > 2u) ? bf(Q[qb2 + d0]) : 0.0, (cnt > 3u) ? bf(Q[qb3 + d0]) : 0.0);
    vec4 q1 = vec4(bf(Q[qb0 + d1]), (cnt > 1u) ? bf(Q[qb1 + d1]) : 0.0, (cnt > 2u) ? bf(Q[qb2 + d1]) : 0.0, (cnt > 3u) ? bf(Q[qb3 + d1]) : 0.0);
    vec4 q2 = vec4(bf(Q[qb0 + d2]), (cnt > 1u) ? bf(Q[qb1 + d2]) : 0.0, (cnt > 2u) ? bf(Q[qb2 + d2]) : 0.0, (cnt > 3u) ? bf(Q[qb3 + d2]) : 0.0);
    vec4 q3 = vec4(bf(Q[qb0 + d3]), (cnt > 1u) ? bf(Q[qb1 + d3]) : 0.0, (cnt > 2u) ? bf(Q[qb2 + d3]) : 0.0, (cnt > 3u) ? bf(Q[qb3 + d3]) : 0.0);

    float m0 = -3.402823466e38; precise float l0 = 0.0;
    float m1 = -3.402823466e38; precise float l1 = 0.0;
    float m2 = -3.402823466e38; precise float l2 = 0.0;
    float m3 = -3.402823466e38; precise float l3 = 0.0;
    precise vec4 acc0 = vec4(0.0);
    precise vec4 acc1 = vec4(0.0);
    precise vec4 acc2 = vec4(0.0);
    precise vec4 acc3 = vec4(0.0);

    uint p0_lim = pc.pos0 + t0;
    uint p1_lim = pc.pos0 + t1;
    uint p2_lim = pc.pos0 + t2;
    uint p3_lim = pc.pos0 + t3;
    uint ntok_max = pc.pos0 + t0 + cnt;

    // Prologue: load tile 0 into double-buffer slot 0.
    LOAD_KV_TILE(0u, 0u)
    barrier();

    for (uint base = 0u; base < ntok_max; base += 8u) {
        uint cur = (base >> 3u) & 1u;
        uint nxt = 1u - cur;
        uint next_base = base + 8u;

        // Prefetch next tile into alternate SLM buffer before computing current tile.
        if (next_base < ntok_max) {
            LOAD_KV_TILE(nxt, next_base)
        }

        if (cnt == 4u && base + 7u <= p0_lim) {
            for (uint p = 0u; p < 8u; ++p) {
                float k0 = UNPACK_BF16_HALF(shK[cur][p][w0_idx], hi_half);
                float k1 = UNPACK_BF16_HALF(shK[cur][p][w1_idx], hi_half);
                float k2 = UNPACK_BF16_HALF(shK[cur][p][w2_idx], hi_half);
                float k3 = UNPACK_BF16_HALF(shK[cur][p][w3_idx], hi_half);
                precise vec4 pk0 = q0 * k0;
                precise vec4 pk2 = q2 * k2;
                precise vec4 pk1 = q1 * k1;
                precise vec4 pk3 = q3 * k3;
                precise vec4 s02 = pk0 + pk2;
                precise vec4 s13 = pk1 + pk3;
                precise vec4 v = s02 + s13;
                precise vec4 dots = reduce64_v4(v, t, wy, sgsz);

                vec4 vv = vec4(
                    UNPACK_BF16_HALF(shV[cur][p][w0_idx], hi_half),
                    UNPACK_BF16_HALF(shV[cur][p][w1_idx], hi_half),
                    UNPACK_BF16_HALF(shV[cur][p][w2_idx], hi_half),
                    UNPACK_BF16_HALF(shV[cur][p][w3_idx], hi_half)
                );
                QSA_ONLINE_STEP(dots.x, m0, l0, acc0)
                QSA_ONLINE_STEP(dots.y, m1, l1, acc1)
                QSA_ONLINE_STEP(dots.z, m2, l2, acc2)
                QSA_ONLINE_STEP(dots.w, m3, l3, acc3)
            }
        } else {
            uint tile = min(8u, ntok_max - base);
            for (uint p = 0u; p < tile; ++p) {
                uint pos = base + p;
                float k0 = UNPACK_BF16_HALF(shK[cur][p][w0_idx], hi_half);
                float k1 = UNPACK_BF16_HALF(shK[cur][p][w1_idx], hi_half);
                float k2 = UNPACK_BF16_HALF(shK[cur][p][w2_idx], hi_half);
                float k3 = UNPACK_BF16_HALF(shK[cur][p][w3_idx], hi_half);
                precise vec4 pk0 = q0 * k0;
                precise vec4 pk2 = q2 * k2;
                precise vec4 pk1 = q1 * k1;
                precise vec4 pk3 = q3 * k3;
                precise vec4 s02 = pk0 + pk2;
                precise vec4 s13 = pk1 + pk3;
                precise vec4 v = s02 + s13;
                precise vec4 dots = reduce64_v4(v, t, wy, sgsz);

                vec4 vv = vec4(
                    UNPACK_BF16_HALF(shV[cur][p][w0_idx], hi_half),
                    UNPACK_BF16_HALF(shV[cur][p][w1_idx], hi_half),
                    UNPACK_BF16_HALF(shV[cur][p][w2_idx], hi_half),
                    UNPACK_BF16_HALF(shV[cur][p][w3_idx], hi_half)
                );
                if (pos <= p0_lim) { QSA_ONLINE_STEP(dots.x, m0, l0, acc0) }
                if (cnt > 1u && pos <= p1_lim) { QSA_ONLINE_STEP(dots.y, m1, l1, acc1) }
                if (cnt > 2u && pos <= p2_lim) { QSA_ONLINE_STEP(dots.z, m2, l2, acc2) }
                if (cnt > 3u && pos <= p3_lim) { QSA_ONLINE_STEP(dots.w, m3, l3, acc3) }
            }
        }

        // Single barrier per 8 KV positions: synchronizes both prefetched nxt writes and cur reads.
        if (next_base < ntok_max) barrier();
    }

    uint g_base0 = g0 * pc.qsa_pw + head * 2u * pc.hd + pc.hd;
    OUT[qb0 + d0] = to_bf16(cut(acc0.x / l0) * cut(tf_sigmoid(bf(P[g_base0 + d0]))));
    OUT[qb0 + d1] = to_bf16(cut(acc0.y / l0) * cut(tf_sigmoid(bf(P[g_base0 + d1]))));
    OUT[qb0 + d2] = to_bf16(cut(acc0.z / l0) * cut(tf_sigmoid(bf(P[g_base0 + d2]))));
    OUT[qb0 + d3] = to_bf16(cut(acc0.w / l0) * cut(tf_sigmoid(bf(P[g_base0 + d3]))));
    if (cnt > 1u) {
        uint g_base1 = g1 * pc.qsa_pw + head * 2u * pc.hd + pc.hd;
        OUT[qb1 + d0] = to_bf16(cut(acc1.x / l1) * cut(tf_sigmoid(bf(P[g_base1 + d0]))));
        OUT[qb1 + d1] = to_bf16(cut(acc1.y / l1) * cut(tf_sigmoid(bf(P[g_base1 + d1]))));
        OUT[qb1 + d2] = to_bf16(cut(acc1.z / l1) * cut(tf_sigmoid(bf(P[g_base1 + d2]))));
        OUT[qb1 + d3] = to_bf16(cut(acc1.w / l1) * cut(tf_sigmoid(bf(P[g_base1 + d3]))));
    }
    if (cnt > 2u) {
        uint g_base2 = g2 * pc.qsa_pw + head * 2u * pc.hd + pc.hd;
        OUT[qb2 + d0] = to_bf16(cut(acc2.x / l2) * cut(tf_sigmoid(bf(P[g_base2 + d0]))));
        OUT[qb2 + d1] = to_bf16(cut(acc2.y / l2) * cut(tf_sigmoid(bf(P[g_base2 + d1]))));
        OUT[qb2 + d2] = to_bf16(cut(acc2.z / l2) * cut(tf_sigmoid(bf(P[g_base2 + d2]))));
        OUT[qb2 + d3] = to_bf16(cut(acc2.w / l2) * cut(tf_sigmoid(bf(P[g_base2 + d3]))));
    }
    if (cnt > 3u) {
        uint g_base3 = g3 * pc.qsa_pw + head * 2u * pc.hd + pc.hd;
        OUT[qb3 + d0] = to_bf16(cut(acc3.x / l3) * cut(tf_sigmoid(bf(P[g_base3 + d0]))));
        OUT[qb3 + d1] = to_bf16(cut(acc3.y / l3) * cut(tf_sigmoid(bf(P[g_base3 + d1]))));
        OUT[qb3 + d2] = to_bf16(cut(acc3.z / l3) * cut(tf_sigmoid(bf(P[g_base3 + d2]))));
        OUT[qb3 + d3] = to_bf16(cut(acc3.w / l3) * cut(tf_sigmoid(bf(P[g_base3 + d3]))));
    }
}
