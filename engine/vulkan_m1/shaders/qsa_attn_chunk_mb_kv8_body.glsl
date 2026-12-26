// Shared body for chunk-wide GQA-shared QSA causal attention over 8-bit KV cache (TF_VK_KV8=1|v + KV8_CFG variants).
// 4 GQA heads x 4 query tokens = 16x KV reuse, 100% bit-exact with qsa_attn_kv8 & qsa_attn_mb_kv8 across EVERY KV8_CFG.
//
// Double-buffered TILE=8 SLM: shK[2][8][128] + shV[2][8][128] = 16 KB (same as BF16 chunk attn), supporting
// 17 uvec4 (g=32), 20 uvec4 (K g=8), and 32 uvec4 (BF16 K or BF16 sink/recent) via 1 coalesced uvec4 load/thread!
// Dispatch: (NQ / 4, (n_tok + 3) / 4, 1) with 256 threads/group (1D local_size_x = 256).
// Requires hd == 256 and (NQ / NKV) % 4 == 0.
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer QBuf { uint16_t Q[]; };      // [n_tok * NQ * HD]
layout(set = 0, binding = 1) readonly buffer QkvBuf { uint16_t P[]; };    // [n_tok * qsa_pw]
layout(set = 0, binding = 2) readonly buffer KcBuf { uvec4 KC4[]; };      // [K_FP_PREFIX + max_ctx * NKV * K_STRIDE_V4]
layout(set = 0, binding = 3) readonly buffer VcBuf { uvec4 VC4[]; };      // [V_FP_PREFIX + max_ctx * NKV * 17]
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

shared uint shK[2][8][128]; // 8 KB (holds 68 u32 g=32, 80 u32 g=8, or 128 u32 BF16)
shared uint shV[2][8][128]; // 8 KB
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

#define LOAD_KV8_TILE(BUF_IDX, BASE_POS)                                                        \
    {                                                                                           \
        uint lp = (BASE_POS) + p_row;                                                           \
        if (lp < ntok_max) {                                                                    \
            bool lp_fp = KV8_HAS_FP && kv8_pos_is_fp(lp, fp_rec_start);                         \
            if (KV8_K_BF16) {                                                                   \
                uvec4 kv = KC4[(lp * pc.nkv + kvh) * KV8_FP_STRIDE_V4 + col];                   \
                shK[BUF_IDX][p_row][col4 + 0u] = kv.x;                                          \
                shK[BUF_IDX][p_row][col4 + 1u] = kv.y;                                          \
                shK[BUF_IDX][p_row][col4 + 2u] = kv.z;                                          \
                shK[BUF_IDX][p_row][col4 + 3u] = kv.w;                                          \
            } else if (lp_fp) {                                                                 \
                uvec4 kv = KC4[(kv8_fp_slot(lp) * pc.nkv + kvh) * KV8_FP_STRIDE_V4 + col];      \
                shK[BUF_IDX][p_row][col4 + 0u] = kv.x;                                          \
                shK[BUF_IDX][p_row][col4 + 1u] = kv.y;                                          \
                shK[BUF_IDX][p_row][col4 + 2u] = kv.z;                                          \
                shK[BUF_IDX][p_row][col4 + 3u] = kv.w;                                          \
            } else if (col < KV8_K_STRIDE_V4) {                                                 \
                uvec4 kv = KC4[k_base0_v4 + (lp * pc.nkv + kvh) * KV8_K_STRIDE_V4 + col];       \
                shK[BUF_IDX][p_row][col4 + 0u] = kv.x;                                          \
                shK[BUF_IDX][p_row][col4 + 1u] = kv.y;                                          \
                shK[BUF_IDX][p_row][col4 + 2u] = kv.z;                                          \
                shK[BUF_IDX][p_row][col4 + 3u] = kv.w;                                          \
            }                                                                                   \
            if (lp_fp) {                                                                        \
                uvec4 vv_raw = VC4[(kv8_fp_slot(lp) * pc.nkv + kvh) * KV8_FP_STRIDE_V4 + col];  \
                shV[BUF_IDX][p_row][col4 + 0u] = vv_raw.x;                                      \
                shV[BUF_IDX][p_row][col4 + 1u] = vv_raw.y;                                      \
                shV[BUF_IDX][p_row][col4 + 2u] = vv_raw.z;                                      \
                shV[BUF_IDX][p_row][col4 + 3u] = vv_raw.w;                                      \
            } else if (col < KV8_V_STRIDE_V4) {                                                 \
                uvec4 vv_raw = VC4[v_base0_v4 + (lp * pc.nkv + kvh) * KV8_V_STRIDE_V4 + col];   \
                shV[BUF_IDX][p_row][col4 + 0u] = vv_raw.x;                                      \
                shV[BUF_IDX][p_row][col4 + 1u] = vv_raw.y;                                      \
                shV[BUF_IDX][p_row][col4 + 2u] = vv_raw.z;                                      \
                shV[BUF_IDX][p_row][col4 + 3u] = vv_raw.w;                                      \
            }                                                                                   \
        }                                                                                       \
    }

#define QSA_KV8_ONLINE_STEP(DOT_VAL, SC_MULT, M_VAR, L_VAR, ACC_VAR)                \
    {                                                                               \
        precise float sc = (DOT_VAL) * (SC_MULT);                                   \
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
    uint b_v = t >> 3u;
    uint v_sw_off = 64u + (b_v >> 1u);
    uint v_sc_shift = (b_v & 1u) << 4u;

    uint b_k = KV8_K_G8 ? (t >> 1u) : (t >> 3u);
    uint k_sw_off = 64u + (b_k >> 1u);
    uint k_sc_shift = (b_k & 1u) << 4u;
    precise float eff_scale = pc.scale * KV8_INV_127;

    uint p_row = tid >> 5u;             // 0..7
    uint col = tid & 31u;               // 0..31 (up to 32 uvec4s = 512 B)
    uint col4 = col << 2u;              // 0..124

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
    uint fp_rec_start = kv8_fp_rec_start(ntok_max);
    uint fp_prefix_v4 = KV8_FP_SLOTS * pc.nkv * KV8_FP_STRIDE_V4;
    uint k_base0_v4 = KV8_K_BF16 ? 0u : fp_prefix_v4;
    uint v_base0_v4 = fp_prefix_v4;

    // Prologue: load tile 0 into double-buffer slot 0.
    LOAD_KV8_TILE(0u, 0u)
    barrier();

    for (uint base = 0u; base < ntok_max; base += 8u) {
        uint cur = (base >> 3u) & 1u;
        uint nxt = 1u - cur;
        uint next_base = base + 8u;

        if (next_base < ntok_max) {
            LOAD_KV8_TILE(nxt, next_base)
        }

        uint tile = min(8u, ntok_max - base);
        bool full_causal = (cnt == 4u && base + 7u <= p0_lim);
        for (uint p = 0u; p < tile; ++p) {
            uint pos = base + p;
            bool use_fp = KV8_HAS_FP && kv8_pos_is_fp(pos, fp_rec_start);

            precise vec4 v;
            if (KV8_K_BF16 || use_fp) {
                vec2 k01 = kv8_unpack_bf16x2(shK[cur][p][t << 1u]);
                vec2 k23 = kv8_unpack_bf16x2(shK[cur][p][(t << 1u) + 1u]);
                precise vec4 pk0 = q0 * k01.x;
                precise vec4 pk1 = q1 * k01.y;
                precise vec4 pk2 = q2 * k23.x;
                precise vec4 pk3 = q3 * k23.y;
                precise vec4 s01 = pk0 + pk1;
                precise vec4 s23 = pk2 + pk3;
                v = s01 + s23;
            } else {
                uint kw = shK[cur][p][t];
                float sk = unpackHalf2x16(shK[cur][p][k_sw_off] >> k_sc_shift).x;
                vec4 kf = kv8_unpack_i8x4(kw);
                precise vec4 pk0 = q0 * kf.x;
                precise vec4 pk1 = q1 * kf.y;
                precise vec4 pk2 = q2 * kf.z;
                precise vec4 pk3 = q3 * kf.w;
                precise vec4 s01 = pk0 + pk1;
                precise vec4 s23 = pk2 + pk3;
                precise vec4 d4  = s01 + s23;
                v = d4 * sk;
            }
            precise vec4 dots = reduce64_v4(v, t, wy, sgsz);

            float sv;
            vec4 vf;
            if (use_fp) {
                sv = 127.0;
                vec2 v01 = kv8_unpack_bf16x2(shV[cur][p][t << 1u]);
                vec2 v23 = kv8_unpack_bf16x2(shV[cur][p][(t << 1u) + 1u]);
                vf = vec4(v01.x, v01.y, v23.x, v23.y);
            } else {
                uint vw = shV[cur][p][t];
                sv = unpackHalf2x16(shV[cur][p][v_sw_off] >> v_sc_shift).x;
                vf = kv8_unpack_i8x4(vw);
            }
            float sm = (KV8_K_BF16 || use_fp) ? pc.scale : eff_scale;
            if (full_causal) {
                QSA_KV8_ONLINE_STEP(dots.x, sm, m0, l0, acc0)
                QSA_KV8_ONLINE_STEP(dots.y, sm, m1, l1, acc1)
                QSA_KV8_ONLINE_STEP(dots.z, sm, m2, l2, acc2)
                QSA_KV8_ONLINE_STEP(dots.w, sm, m3, l3, acc3)
            } else {
                if (pos <= p0_lim) { QSA_KV8_ONLINE_STEP(dots.x, sm, m0, l0, acc0) }
                if (cnt > 1u && pos <= p1_lim) { QSA_KV8_ONLINE_STEP(dots.y, sm, m1, l1, acc1) }
                if (cnt > 2u && pos <= p2_lim) { QSA_KV8_ONLINE_STEP(dots.z, sm, m2, l2, acc2) }
                if (cnt > 3u && pos <= p3_lim) { QSA_KV8_ONLINE_STEP(dots.w, sm, m3, l3, acc3) }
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
