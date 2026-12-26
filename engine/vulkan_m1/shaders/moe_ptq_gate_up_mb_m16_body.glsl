// Shared body for bit-exact BM <= 8, 256-thread SLM-cached-X ternary-plane MoE gate_proj + up_proj [+ sidecar] + SiLU.
// 100% 0-bit identical to moe_ptq_gate_up_mb[_sc].comp when paired with emitExactMoETiles(..., 8, is_p2):
//   - 8 half-waves x 32 lanes = 8 output cols (16 rows) per WG, 1D local_size_x = 256 (32-lane & 64-lane safe).
//   - Cooperative coalesced block load into 5.06 KB bank-conflict-free SLM (sh_x0..3[8][32] + sh_s[8][32]):
//       * 8x fewer global X4 loads (16.8 GB/layer -> 2.1 GB/layer) and 8x fewer _s sums!
//       * 2x fewer weight reads & SWAR trit decodes (BM <= 8 vs BM <= 4), plus reuses baseline moe_sc_proj_mb!
//   - Scalar FP32 accumulators (g0..g7, u0..u7 = 16 VGPRs) + sequential {rg}/{ru} decode (only 1 row's t/d live):
//       * ~36 VGPRs total -> ZERO register spilling on Adreno 840!
//       * Compile-time BUF specialization (TS_LOAD_W outside loop), ZERO OpVariable Function arrays.
//       * Exact same scalar expression structure as moe_ptq_gate_up_mb[_sc].comp (no vec4 composite extract/insert).
// Dispatch: ((n + 7) / 8, n_tiles, 1) with 256 threads/WG.
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer XBuf { vec4 X4[]; };
layout(set = 0, binding = 1) readonly buffer WBuf0 { uint W0[]; };
layout(set = 0, binding = 2) readonly buffer WBuf1 { uint W1[]; };
layout(set = 0, binding = 3) readonly buffer TileBuf { uvec4 TILES[]; };
layout(set = 0, binding = 4) readonly buffer PairBuf { uvec2 PAIRS[]; };
layout(set = 0, binding = 5) readonly buffer SInfoBuf { uint SINFO[]; };
layout(set = 0, binding = 6) writeonly buffer OutBuf { float H[]; };
layout(set = 0, binding = 7) readonly buffer WBuf2 { uint W2[]; };
layout(set = 0, binding = 8) readonly buffer WBuf3 { uint W3[]; };
#ifdef HAS_SIDECAR
layout(set = 0, binding = 9) readonly buffer ScInfoBuf { uvec2 SCINFO[]; };
layout(set = 0, binding = 10) readonly buffer ZBuf { float Z[]; };
#endif

layout(push_constant) uniform PC {
    uint n_tiles;
    uint n;   // d_ff (512)
    uint k;   // d_model (2048)
    uint _pad;
} pc;

shared uint  sh_xb[8];
shared uint  sh_out[8];
shared float sh_x0[8][32];
shared float sh_x1[8][32];
shared float sh_x2[8][32];
shared float sh_x3[8][32];
shared float sh_s[8][32];

struct LaneMap { uint word; uint emask; uint mpk; };

uint pow3_u(uint n) {
    if (n == 0u) return 1u;
    if (n == 1u) return 3u;
    if (n == 2u) return 9u;
    if (n == 3u) return 27u;
    return 81u;
}

LaneMap lane_map(uint L) {
    LaneMap m;
    uint byte0, n0, n2;
    if (L < 20u) {
        byte0 = 4u * (L & 3u);
        n0 = L >> 2u;
        n2 = n0;
    } else if (L < 30u) {
        uint j = L - 20u;
        byte0 = 16u + 4u * (j & 1u);
        n0 = j >> 1u;
        n2 = n0;
    } else {
        uint j = L - 30u;
        byte0 = 24u;
        n0 = 2u * j;
        n2 = n0 + 1u;
    }
    m.word = byte0 >> 2u;
    if (L < 30u) {
        m.emask = 0x00FF00FFu;
        m.mpk = pow3_u(n0);
    } else {
        m.emask = 0x000000FFu;
        m.mpk = pow3_u(n0) | (pow3_u(n2) << 16u);
    }
    return m;
}

vec4 lane_trits_swar(uint wv, LaneMap m) {
    uint pe = ((wv & m.emask) * m.mpk) & 0x00FF00FFu;
    uint po = (((wv >> 8u) & m.emask) * m.mpk) & 0x00FF00FFu;
    uint e = (pe + (pe << 1u)) >> 8u;
    uint o = (po + (po << 1u)) >> 8u;
    return vec4(float(e & 3u), float(o & 3u), float((e >> 16u) & 3u), float((o >> 16u) & 3u));
}

#define TS_LOAD_W(BUF, IDX) ((BUF == 0u) ? W0[IDX] : (BUF == 1u) ? W1[IDX] : (BUF == 2u) ? W2[IDX] : W3[IDX])

#define SH_X(M_IDX) vec4(sh_x0[(M_IDX)][lane], sh_x1[(M_IDX)][lane], sh_x2[(M_IDX)][lane], sh_x3[(M_IDX)][lane])

#define GU_M8_P2_ROW(BUF, ROW_OFF, A0, A1, A2, A3, A4, A5, A6, A7) { \
    uint b = (ROW_OFF) + bo; \
    float d0 = unpackHalf2x16(TS_LOAD_W(BUF, b + 6u) >> 16u).x; \
    float d1 = unpackHalf2x16(TS_LOAD_W(BUF, b + 13u) >> 16u).x; \
    vec4 w = fma(lane_trits_swar(TS_LOAD_W(BUF, b + m.word), m), vec4(d0), \
                 lane_trits_swar(TS_LOAD_W(BUF, b + 7u + m.word), m) * d1); \
    float ds = d0 + d1; \
    (A0) += fma(-sh_s[0][lane], ds, dot(w, SH_X(0))); \
    (A1) += fma(-sh_s[1][lane], ds, dot(w, SH_X(1))); \
    if (cnt >= 3u) (A2) += fma(-sh_s[2][lane], ds, dot(w, SH_X(2))); \
    if (cnt >= 4u) (A3) += fma(-sh_s[3][lane], ds, dot(w, SH_X(3))); \
    if (cnt >= 5u) (A4) += fma(-sh_s[4][lane], ds, dot(w, SH_X(4))); \
    if (cnt >= 6u) (A5) += fma(-sh_s[5][lane], ds, dot(w, SH_X(5))); \
    if (cnt >= 7u) (A6) += fma(-sh_s[6][lane], ds, dot(w, SH_X(6))); \
    if (cnt >= 8u) (A7) += fma(-sh_s[7][lane], ds, dot(w, SH_X(7))); \
}

#define GU_M8_P1_ROW(BUF, ROW_OFF, A0, A1, A2, A3, A4, A5, A6, A7) { \
    uint b = (ROW_OFF) + po; \
    float d = unpackHalf2x16(TS_LOAD_W(BUF, b + 6u) >> 16u).x; \
    vec4 tv = lane_trits_swar(TS_LOAD_W(BUF, b + m.word), m); \
    (A0) = fma(dot(tv, SH_X(0)) - sh_s[0][lane], d, (A0)); \
    if (cnt >= 2u) (A1) = fma(dot(tv, SH_X(1)) - sh_s[1][lane], d, (A1)); \
    if (cnt >= 3u) (A2) = fma(dot(tv, SH_X(2)) - sh_s[2][lane], d, (A2)); \
    if (cnt >= 4u) (A3) = fma(dot(tv, SH_X(3)) - sh_s[3][lane], d, (A3)); \
    if (cnt >= 5u) (A4) = fma(dot(tv, SH_X(4)) - sh_s[4][lane], d, (A4)); \
    if (cnt >= 6u) (A5) = fma(dot(tv, SH_X(5)) - sh_s[5][lane], d, (A5)); \
    if (cnt >= 7u) (A6) = fma(dot(tv, SH_X(6)) - sh_s[6][lane], d, (A6)); \
    if (cnt >= 8u) (A7) = fma(dot(tv, SH_X(7)) - sh_s[7][lane], d, (A7)); \
}

#define GU_M8_LOAD_BLK() { \
    if (hw < cnt) { \
        vec4 _xv = X4[sh_xb[hw] + blk * 32u + lane]; \
        sh_x0[hw][lane] = _xv.x; \
        sh_x1[hw][lane] = _xv.y; \
        sh_x2[hw][lane] = _xv.z; \
        sh_x3[hw][lane] = _xv.w; \
        sh_s[hw][lane]  = (_xv.x + _xv.y) + (_xv.z + _xv.w); \
    } \
    barrier(); \
}

#define GU_M8_BODY_P2(BUF) \
    for (uint blk = 0u; blk < nb; ++blk) { \
        GU_M8_LOAD_BLK() \
        uint bo = blk * 14u; \
        GU_M8_P2_ROW(BUF, rg, g0, g1, g2, g3, g4, g5, g6, g7) \
        GU_M8_P2_ROW(BUF, ru, u0, u1, u2, u3, u4, u5, u6, u7) \
        if (blk + 1u < nb) barrier(); \
    }

#define GU_M8_BODY_P1(BUF) \
    for (uint blk = 0u; blk < nb; ++blk) { \
        GU_M8_LOAD_BLK() \
        uint po = blk * 7u; \
        GU_M8_P1_ROW(BUF, rg, g0, g1, g2, g3, g4, g5, g6, g7) \
        GU_M8_P1_ROW(BUF, ru, u0, u1, u2, u3, u4, u5, u6, u7) \
        if (blk + 1u < nb) barrier(); \
    }

#define GU_M8_BODY_P2_SINGLE(BUF) \
    for (uint blk = 0u; blk < nb; ++blk) { \
        GU_M8_LOAD_BLK() \
        uint bo = blk * 14u; \
        for (uint p = 0u; p < 2u; ++p) { \
            uint po = bo + 7u * p; \
            { \
                uint b = rg + po; \
                float d = unpackHalf2x16(TS_LOAD_W(BUF, b + 6u) >> 16u).x; \
                vec4 tv = lane_trits_swar(TS_LOAD_W(BUF, b + m.word), m); \
                g0 = fma(dot(tv, SH_X(0)) - sh_s[0][lane], d, g0); \
            } \
            { \
                uint b = ru + po; \
                float d = unpackHalf2x16(TS_LOAD_W(BUF, b + 6u) >> 16u).x; \
                vec4 tv = lane_trits_swar(TS_LOAD_W(BUF, b + m.word), m); \
                u0 = fma(dot(tv, SH_X(0)) - sh_s[0][lane], d, u0); \
            } \
        } \
        if (blk + 1u < nb) barrier(); \
    }

void main() {
    uint t = gl_LocalInvocationID.x;
    uint tid = gl_WorkGroupID.y;
    if (tid >= pc.n_tiles || pc.n == 0u) return;

    uvec4 tile = TILES[tid];
    uint pslot = tile.x;
    uint pair_off = tile.y;
    uint cnt = min(tile.z, 8u);
    if (cnt == 0u) return;

    uint hw   = t >> 5u;   // 0..7
    uint lane = t & 31u;   // 0..31
    uint col  = gl_WorkGroupID.x * 8u + hw;
    bool col_valid = (col < pc.n);
    uint col_clamped = col_valid ? col : (pc.n - 1u);

    uint info = SINFO[pslot];
    uint buf_id = (((info >> 29u) & 1u) << 1u) | ((info >> 31u) & 1u);
    uint planes = ((info >> 30u) & 1u) + 1u;
    uint base = info & 0x1fffffffu;
    uint nb = pc.k >> 7u;
    uint row_words = nb * 7u * planes;
    uint rg = base + col_clamped * row_words;
    uint ru = base + (pc.n + col_clamped) * row_words;

    uint x_stride4 = pc.k >> 2u;
    if (t < 8u) {
        uvec2 pr = PAIRS[pair_off + min(t, cnt - 1u)];
        sh_xb[t] = pr.x * x_stride4;
        sh_out[t] = pr.y;
    }
    barrier();

    LaneMap m = lane_map(lane);
    float g0 = 0.0, g1 = 0.0, g2 = 0.0, g3 = 0.0, g4 = 0.0, g5 = 0.0, g6 = 0.0, g7 = 0.0;
    float u0 = 0.0, u1 = 0.0, u2 = 0.0, u3 = 0.0, u4 = 0.0, u5 = 0.0, u6 = 0.0, u7 = 0.0;

    if (planes == 1u) {
        if (buf_id == 0u) { GU_M8_BODY_P1(0u) }
        else if (buf_id == 1u) { GU_M8_BODY_P1(1u) }
        else if (buf_id == 2u) { GU_M8_BODY_P1(2u) }
        else { GU_M8_BODY_P1(3u) }
    } else if (cnt >= 2u) {
        if (buf_id == 0u) { GU_M8_BODY_P2(0u) }
        else if (buf_id == 1u) { GU_M8_BODY_P2(1u) }
        else if (buf_id == 2u) { GU_M8_BODY_P2(2u) }
        else { GU_M8_BODY_P2(3u) }
    } else {
        if (buf_id == 0u) { GU_M8_BODY_P2_SINGLE(0u) }
        else if (buf_id == 1u) { GU_M8_BODY_P2_SINGLE(1u) }
        else if (buf_id == 2u) { GU_M8_BODY_P2_SINGLE(2u) }
        else { GU_M8_BODY_P2_SINGLE(3u) }
    }

#ifdef HAS_SIDECAR
    uvec2 sc = SCINFO[pslot];
    uint gu_rank = sc.y & 0xffffu;
    if (gu_rank > 0u) {
        uint u_base = base + sc.x;
        uint u_rw = gu_rank >> 5u;
        uint row_g = u_base + col_clamped * u_rw;
        uint row_u = u_base + (pc.n + col_clamped) * u_rw;
        for (uint rw = 0u; rw < u_rw; ++rw) {
            uint rk = (rw << 5u) + lane;
            float sg = fma(float((TS_LOAD_W(buf_id, row_g + rw) >> lane) & 1u), 2.0, -1.0);
            float su = fma(float((TS_LOAD_W(buf_id, row_u + rw) >> lane) & 1u), 2.0, -1.0);
            float z0 = Z[(pair_off + 0u) * 128u + rk];
            g0 = fma(sg, z0, g0); u0 = fma(su, z0, u0);
            if (cnt >= 2u) { float z1 = Z[(pair_off + 1u) * 128u + rk]; g1 = fma(sg, z1, g1); u1 = fma(su, z1, u1); }
            if (cnt >= 3u) { float z2 = Z[(pair_off + 2u) * 128u + rk]; g2 = fma(sg, z2, g2); u2 = fma(su, z2, u2); }
            if (cnt >= 4u) { float z3 = Z[(pair_off + 3u) * 128u + rk]; g3 = fma(sg, z3, g3); u3 = fma(su, z3, u3); }
            if (cnt >= 5u) { float z4 = Z[(pair_off + 4u) * 128u + rk]; g4 = fma(sg, z4, g4); u4 = fma(su, z4, u4); }
            if (cnt >= 6u) { float z5 = Z[(pair_off + 5u) * 128u + rk]; g5 = fma(sg, z5, g5); u5 = fma(su, z5, u5); }
            if (cnt >= 7u) { float z6 = Z[(pair_off + 6u) * 128u + rk]; g6 = fma(sg, z6, g6); u6 = fma(su, z6, u6); }
            if (cnt >= 8u) { float z7 = Z[(pair_off + 7u) * 128u + rk]; g7 = fma(sg, z7, g7); u7 = fma(su, z7, u7); }
        }
    }
#endif

    g0 = xor_reduce32(g0); u0 = xor_reduce32(u0);
    if (cnt >= 2u) { g1 = xor_reduce32(g1); u1 = xor_reduce32(u1); }
    if (cnt >= 3u) { g2 = xor_reduce32(g2); u2 = xor_reduce32(u2); }
    if (cnt >= 4u) { g3 = xor_reduce32(g3); u3 = xor_reduce32(u3); }
    if (cnt >= 5u) { g4 = xor_reduce32(g4); u4 = xor_reduce32(u4); }
    if (cnt >= 6u) { g5 = xor_reduce32(g5); u5 = xor_reduce32(u5); }
    if (cnt >= 7u) { g6 = xor_reduce32(g6); u6 = xor_reduce32(u6); }
    if (cnt >= 8u) { g7 = xor_reduce32(g7); u7 = xor_reduce32(u7); }

    if (lane == 0u && col_valid) {
        H[sh_out[0] * pc.n + col] = tf_silu(g0) * u0;
        if (cnt >= 2u) H[sh_out[1] * pc.n + col] = tf_silu(g1) * u1;
        if (cnt >= 3u) H[sh_out[2] * pc.n + col] = tf_silu(g2) * u2;
        if (cnt >= 4u) H[sh_out[3] * pc.n + col] = tf_silu(g3) * u3;
        if (cnt >= 5u) H[sh_out[4] * pc.n + col] = tf_silu(g4) * u4;
        if (cnt >= 6u) H[sh_out[5] * pc.n + col] = tf_silu(g5) * u5;
        if (cnt >= 7u) H[sh_out[6] * pc.n + col] = tf_silu(g6) * u6;
        if (cnt >= 8u) H[sh_out[7] * pc.n + col] = tf_silu(g7) * u7;
    }
}
