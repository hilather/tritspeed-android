// Shared body for chunk-wide GQA-shared QSA causal attention over 8-bit KV cache (TF_VK_KV8=1).
// 4 GQA heads x 4 query tokens = 16x KV reuse, 100% bit-exact with qsa_attn_kv8 & qsa_attn_mb_kv8.
//
// Double-buffered TILE=8 SLM: shK[2][8][68] + shV[2][8][68] = 8.7 KB (almost 2x smaller than BF16's 16 KB!),
// loaded via coalesced 16-byte uvec4 global loads (only 17 uvec4s per KV head vs 32 in BF16 = -46.9% traffic!).
// Dispatch: (NQ / 4, (n_tok + 3) / 4, 1) with 256 threads/group (1D local_size_x = 256).
// Requires hd == 256 and (NQ / NKV) % 4 == 0.
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer QBuf { uint16_t Q[]; };      // [n_tok * NQ * HD]
layout(set = 0, binding = 1) readonly buffer QkvBuf { uint16_t P[]; };    // [n_tok * qsa_pw]
layout(set = 0, binding = 2) readonly buffer KcBuf { uvec4 KC4[]; };      // [max_ctx * NKV * 17]
layout(set = 0, binding = 3) readonly buffer VcBuf { uvec4 VC4[]; };      // [max_ctx * NKV * 17]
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

shared uint shK[2][8][68]; // 4.35 KB (64 int8x4 words + 4 fp16x2 scale words per KV pos)
shared uint shV[2][8][68]; // 4.35 KB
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

#define LOAD_KV8_TILE(BUF_IDX, BASE_POS)                                            \
    if (col < 17u && (BASE_POS) + p_row < ntok_max) {                               \
        uint kv17 = (((BASE_POS) + p_row) * pc.nkv + kvh) * KV8_STRIDE_V4 + col;    \
        uvec4 kv = KC4[kv17];                                                       \
        shK[BUF_IDX][p_row][col4 + 0u] = kv.x;                                      \
        shK[BUF_IDX][p_row][col4 + 1u] = kv.y;                                      \
        shK[BUF_IDX][p_row][col4 + 2u] = kv.z;                                      \
        shK[BUF_IDX][p_row][col4 + 3u] = kv.w;                                      \
        uvec4 vv_raw = VC4[kv17];                                                   \
        shV[BUF_IDX][p_row][col4 + 0u] = vv_raw.x;                                  \
        shV[BUF_IDX][p_row][col4 + 1u] = vv_raw.y;                                  \
        shV[BUF_IDX][p_row][col4 + 2u] = vv_raw.z;                                  \
        shV[BUF_IDX][p_row][col4 + 3u] = vv_raw.w;                                  \
    }

#define QSA_KV8_ONLINE_STEP(DOT_VAL, M_VAR, L_VAR, ACC_VAR)                         \
    {                                                                               \
        precise float sc = (DOT_VAL) * eff_scale;                                   \
        precise float al, pr;                                                       \
        if (sc > (M_VAR)) {                                                         \
            al = exp((M_VAR) - sc);                                                 \
            pr = 1.0;                                                               \
            (M_VAR) = sc;                                                           \
        } else {                                                                    \
            al = 1.0;                                                               \
            pr = exp(sc - (M_VAR));                                                 \
        }                                                                           \
        precise float ps = pr * sv;                                                 \
        precise vec4 pv = ps * vf;                                                  \
        (ACC_VAR) = fma((ACC_VAR), vec4(al), pv);                                   \
        (L_VAR) = fma((L_VAR), al, pr);                                             \
    }

void main() {
    uint tid = gl_LocalInvocationID.x;  // 0..255
    uint t = tid & 63u;                 // 0..63
    uint wy = tid >> 6u;                // 0..3
    uint head = gl_WorkGroupID.x * 4u + wy;
    uint t0 = gl_WorkGroupID.y * 4u;
    if (t0 >= pc.n_tok) return;

    uint kvh = (gl_WorkGroupID.x * 4u) / (pc.nq / pc.nkv);
    uint q_stride = pc.nq * pc.hd;
    uint cnt = min(4u, pc.n_tok - t0);
    uint sgsz = gl_SubgroupSize;

    uint d0 = t << 2u;
    uint b = t >> 3u;
    uint sw_off = 64u + (b >> 1u);
    bool hi_sc = (b & 1u) != 0u;
    precise float eff_scale = pc.scale * KV8_INV_127;

    uint p_row = tid >> 5u;             // 0..7 (8 KV positions loaded in parallel)
    uint col = tid & 31u;               // 0..31 (0..16 active = 17 uvec4s = 272 B)
    uint col4 = col << 2u;              // 0..64

    uint t1 = (cnt > 1u) ? (t0 + 1u) : t0;
    uint t2 = (cnt > 2u) ? (t0 + 2u) : t0;
    uint t3 = (cnt > 3u) ? (t0 + 3u) : t0;

    uint g0 = pc.tok_off + t0;
    uint g1 = pc.tok_off + t1;
    uint g2 = pc.tok_off + t2;
    uint g3 = pc.tok_off + t3;

    uint qb0 = g0 * q_stride + head * pc.hd + d0;
    uint qb1 = g1 * q_stride + head * pc.hd + d0;
    uint qb2 = g2 * q_stride + head * pc.hd + d0;
    uint qb3 = g3 * q_stride + head * pc.hd + d0;

    vec4 q0 = vec4(bf(Q[qb0 + 0u]), (cnt > 1u) ? bf(Q[qb1 + 0u]) : 0.0, (cnt > 2u) ? bf(Q[qb2 + 0u]) : 0.0, (cnt > 3u) ? bf(Q[qb3 + 0u]) : 0.0);
    vec4 q1 = vec4(bf(Q[qb0 + 1u]), (cnt > 1u) ? bf(Q[qb1 + 1u]) : 0.0, (cnt > 2u) ? bf(Q[qb2 + 1u]) : 0.0, (cnt > 3u) ? bf(Q[qb3 + 1u]) : 0.0);
    vec4 q2 = vec4(bf(Q[qb0 + 2u]), (cnt > 1u) ? bf(Q[qb1 + 2u]) : 0.0, (cnt > 2u) ? bf(Q[qb2 + 2u]) : 0.0, (cnt > 3u) ? bf(Q[qb3 + 2u]) : 0.0);
    vec4 q3 = vec4(bf(Q[qb0 + 3u]), (cnt > 1u) ? bf(Q[qb1 + 3u]) : 0.0, (cnt > 2u) ? bf(Q[qb2 + 3u]) : 0.0, (cnt > 3u) ? bf(Q[qb3 + 3u]) : 0.0);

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
    LOAD_KV8_TILE(0u, 0u)
    barrier();

    for (uint base = 0u; base < ntok_max; base += 8u) {
        uint cur = (base >> 3u) & 1u;
        uint nxt = 1u - cur;
        uint next_base = base + 8u;

        // Prefetch next tile into alternate SLM buffer before computing current tile.
        if (next_base < ntok_max) {
            LOAD_KV8_TILE(nxt, next_base)
        }

        if (cnt == 4u && base + 7u <= p0_lim) {
            for (uint p = 0u; p < 8u; ++p) {
                uint kw = shK[cur][p][t];
                vec2 sp_k = unpackHalf2x16(shK[cur][p][sw_off]);
                float sk = hi_sc ? sp_k.y : sp_k.x;
                vec4 kf = kv8_unpack_i8x4(kw);

                precise vec4 pk0 = q0 * kf.x;
                precise vec4 pk1 = q1 * kf.y;
                precise vec4 pk2 = q2 * kf.z;
                precise vec4 pk3 = q3 * kf.w;
                precise vec4 s01 = pk0 + pk1;
                precise vec4 s23 = pk2 + pk3;
                precise vec4 d4  = s01 + s23;
                precise vec4 v   = d4 * sk;
                precise vec4 dots = reduce64_v4(v, t, wy, sgsz);

                uint vw = shV[cur][p][t];
                vec2 sp_v = unpackHalf2x16(shV[cur][p][sw_off]);
                float sv = hi_sc ? sp_v.y : sp_v.x;
                vec4 vf = kv8_unpack_i8x4(vw);
                QSA_KV8_ONLINE_STEP(dots.x, m0, l0, acc0)
                QSA_KV8_ONLINE_STEP(dots.y, m1, l1, acc1)
                QSA_KV8_ONLINE_STEP(dots.z, m2, l2, acc2)
                QSA_KV8_ONLINE_STEP(dots.w, m3, l3, acc3)
            }
        } else {
            uint tile = min(8u, ntok_max - base);
            for (uint p = 0u; p < tile; ++p) {
                uint pos = base + p;
                uint kw = shK[cur][p][t];
                vec2 sp_k = unpackHalf2x16(shK[cur][p][sw_off]);
                float sk = hi_sc ? sp_k.y : sp_k.x;
                vec4 kf = kv8_unpack_i8x4(kw);

                precise vec4 pk0 = q0 * kf.x;
                precise vec4 pk1 = q1 * kf.y;
                precise vec4 pk2 = q2 * kf.z;
                precise vec4 pk3 = q3 * kf.w;
                precise vec4 s01 = pk0 + pk1;
                precise vec4 s23 = pk2 + pk3;
                precise vec4 d4  = s01 + s23;
                precise vec4 v   = d4 * sk;
                precise vec4 dots = reduce64_v4(v, t, wy, sgsz);

                uint vw = shV[cur][p][t];
                vec2 sp_v = unpackHalf2x16(shV[cur][p][sw_off]);
                float sv = hi_sc ? sp_v.y : sp_v.x;
                vec4 vf = kv8_unpack_i8x4(vw);
                if (pos <= p0_lim) { QSA_KV8_ONLINE_STEP(dots.x, m0, l0, acc0) }
                if (cnt > 1u && pos <= p1_lim) { QSA_KV8_ONLINE_STEP(dots.y, m1, l1, acc1) }
                if (cnt > 2u && pos <= p2_lim) { QSA_KV8_ONLINE_STEP(dots.z, m2, l2, acc2) }
                if (cnt > 3u && pos <= p3_lim) { QSA_KV8_ONLINE_STEP(dots.w, m3, l3, acc3) }
            }
        }

        if (next_base < ntok_max) barrier();
    }

    uint g_off = head * 2u * pc.hd + pc.hd + d0;
    precise float l0_s = l0 * 127.0;
    uint g_base0 = g0 * pc.qsa_pw + g_off;
    OUT[qb0 + 0u] = to_bf16(cut(acc0.x / l0_s) * cut(tf_sigmoid(bf(P[g_base0 + 0u]))));
    OUT[qb0 + 1u] = to_bf16(cut(acc0.y / l0_s) * cut(tf_sigmoid(bf(P[g_base0 + 1u]))));
    OUT[qb0 + 2u] = to_bf16(cut(acc0.z / l0_s) * cut(tf_sigmoid(bf(P[g_base0 + 2u]))));
    OUT[qb0 + 3u] = to_bf16(cut(acc0.w / l0_s) * cut(tf_sigmoid(bf(P[g_base0 + 3u]))));
    if (cnt > 1u) {
        precise float l1_s = l1 * 127.0;
        uint g_base1 = g1 * pc.qsa_pw + g_off;
        OUT[qb1 + 0u] = to_bf16(cut(acc1.x / l1_s) * cut(tf_sigmoid(bf(P[g_base1 + 0u]))));
        OUT[qb1 + 1u] = to_bf16(cut(acc1.y / l1_s) * cut(tf_sigmoid(bf(P[g_base1 + 1u]))));
        OUT[qb1 + 2u] = to_bf16(cut(acc1.z / l1_s) * cut(tf_sigmoid(bf(P[g_base1 + 2u]))));
        OUT[qb1 + 3u] = to_bf16(cut(acc1.w / l1_s) * cut(tf_sigmoid(bf(P[g_base1 + 3u]))));
    }
    if (cnt > 2u) {
        precise float l2_s = l2 * 127.0;
        uint g_base2 = g2 * pc.qsa_pw + g_off;
        OUT[qb2 + 0u] = to_bf16(cut(acc2.x / l2_s) * cut(tf_sigmoid(bf(P[g_base2 + 0u]))));
        OUT[qb2 + 1u] = to_bf16(cut(acc2.y / l2_s) * cut(tf_sigmoid(bf(P[g_base2 + 1u]))));
        OUT[qb2 + 2u] = to_bf16(cut(acc2.z / l2_s) * cut(tf_sigmoid(bf(P[g_base2 + 2u]))));
        OUT[qb2 + 3u] = to_bf16(cut(acc2.w / l2_s) * cut(tf_sigmoid(bf(P[g_base2 + 3u]))));
    }
    if (cnt > 3u) {
        precise float l3_s = l3 * 127.0;
        uint g_base3 = g3 * pc.qsa_pw + g_off;
        OUT[qb3 + 0u] = to_bf16(cut(acc3.x / l3_s) * cut(tf_sigmoid(bf(P[g_base3 + 0u]))));
        OUT[qb3 + 1u] = to_bf16(cut(acc3.y / l3_s) * cut(tf_sigmoid(bf(P[g_base3 + 1u]))));
        OUT[qb3 + 2u] = to_bf16(cut(acc3.z / l3_s) * cut(tf_sigmoid(bf(P[g_base3 + 2u]))));
        OUT[qb3 + 3u] = to_bf16(cut(acc3.w / l3_s) * cut(tf_sigmoid(bf(P[g_base3 + 3u]))));
    }
}
