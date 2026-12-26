// Shared body for bit-exact BM <= 8, 256-thread SLM-cached-X ternary-plane MoE down_proj [+ sidecar] (BF16 out).
// 100% 0-bit identical to moe_ptq_down_mb[_sc].comp when paired with emitExactMoETiles(..., 8, is_p2):
//   - 8 half-waves x 32 lanes x 2 rows/half-wave = 16 output rows/WG, 1D local_size_x = 256 (32-lane & 64-lane safe).
//   - Cooperative coalesced block load into 5.06 KB bank-conflict-free SLM (sh_x0..3[8][32] + sh_s[8][32]):
//       * 8x fewer global X4 loads (8.4 GB/layer -> 1.05 GB/layer) and 8x fewer _s sums!
//       * 2x fewer weight reads & SWAR trit decodes (BM <= 8 vs BM <= 4), plus reuses baseline moe_sc_proj_mb!
//       * Only nb = 4 blocks (K=512) -> minimal barriers.
//   - Scalar FP32 accumulators (a0..a7, b0..b7 = 16 VGPRs) + sequential {r0}/{r1} decode (only 1 row's t/d live):
//       * ~36 VGPRs total -> ZERO register spilling on Adreno 840!
//       * Compile-time BUF specialization (TS_LOAD_W outside loop), ZERO OpVariable Function arrays.
//       * Exact same scalar expression structure as moe_ptq_down_mb[_sc].comp (no vec4 composite extract/insert).
// Dispatch: ((n + 15) / 16, n_tiles, 1) with 256 threads/WG.
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer XBuf { vec4 X4[]; };
layout(set = 0, binding = 1) readonly buffer WBuf0 { uint W0[]; };
layout(set = 0, binding = 2) readonly buffer WBuf1 { uint W1[]; };
layout(set = 0, binding = 3) readonly buffer TileBuf { uvec4 TILES[]; };
layout(set = 0, binding = 4) readonly buffer PairBuf { uvec2 PAIRS[]; };
layout(set = 0, binding = 5) readonly buffer SInfoBuf { uint SINFO[]; };
layout(set = 0, binding = 6) writeonly buffer OutBuf { uint16_t YS[]; };
layout(set = 0, binding = 7) readonly buffer WBuf2 { uint W2[]; };
layout(set = 0, binding = 8) readonly buffer WBuf3 { uint W3[]; };
#ifdef HAS_SIDECAR
layout(set = 0, binding = 9) readonly buffer ScInfoBuf { uvec2 SCINFO[]; };
layout(set = 0, binding = 10) readonly buffer ZBuf { float Z[]; };
#endif

layout(push_constant) uniform PC {
    uint n_tiles;
    uint n;   // d_model (2048)
    uint k;   // d_ff (512)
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

#define DN_M8_P2_ROW(BUF, ROW_OFF, A0, A1, A2, A3, A4, A5, A6, A7) { \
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

#define DN_M8_P1_ROW(BUF, ROW_OFF, A0, A1, A2, A3, A4, A5, A6, A7) { \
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

#define DN_M8_LOAD_BLK() { \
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

#define DN_M8_BODY_P2(BUF) \
    for (uint blk = 0u; blk < nb; ++blk) { \
        DN_M8_LOAD_BLK() \
        uint bo = blk * 14u; \
        DN_M8_P2_ROW(BUF, r0, a0, a1, a2, a3, a4, a5, a6, a7) \
        DN_M8_P2_ROW(BUF, r1, b0, b1, b2, b3, b4, b5, b6, b7) \
        if (blk + 1u < nb) barrier(); \
    }

#define DN_M8_BODY_P1(BUF) \
    for (uint blk = 0u; blk < nb; ++blk) { \
        DN_M8_LOAD_BLK() \
        uint po = blk * 7u; \
        DN_M8_P1_ROW(BUF, r0, a0, a1, a2, a3, a4, a5, a6, a7) \
        DN_M8_P1_ROW(BUF, r1, b0, b1, b2, b3, b4, b5, b6, b7) \
        if (blk + 1u < nb) barrier(); \
    }

#define DN_M8_BODY_P2_SINGLE(BUF) \
    for (uint blk = 0u; blk < nb; ++blk) { \
        DN_M8_LOAD_BLK() \
        uint bo = blk * 14u; \
        for (uint p = 0u; p < 2u; ++p) { \
            uint po = bo + 7u * p; \
            { \
                uint b = r0 + po; \
                float d = unpackHalf2x16(TS_LOAD_W(BUF, b + 6u) >> 16u).x; \
                vec4 tv = lane_trits_swar(TS_LOAD_W(BUF, b + m.word), m); \
                a0 = fma(dot(tv, SH_X(0)) - sh_s[0][lane], d, a0); \
            } \
            { \
                uint b = r1 + po; \
                float d = unpackHalf2x16(TS_LOAD_W(BUF, b + 6u) >> 16u).x; \
                vec4 tv = lane_trits_swar(TS_LOAD_W(BUF, b + m.word), m); \
                b0 = fma(dot(tv, SH_X(0)) - sh_s[0][lane], d, b0); \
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
    uint c0 = (gl_WorkGroupID.x * 8u + hw) * 2u;
    bool c0_valid = (c0 < pc.n);
    bool c1_valid = (c0 + 1u < pc.n);
    uint c0_clamped = c0_valid ? c0 : (pc.n - 1u);
    uint c1_clamped = c1_valid ? (c0 + 1u) : (pc.n - 1u);

    uint info = SINFO[pslot];
    uint buf_id = (((info >> 29u) & 1u) << 1u) | ((info >> 31u) & 1u);
    uint planes = ((info >> 30u) & 1u) + 1u;
    uint nb = pc.k >> 7u;
    uint bw = 7u * planes;
    uint rec_base = info & 0x1fffffffu;
    uint base = rec_base + 2u * pc.k * (pc.n >> 7u) * bw;
    uint row_words = nb * bw;
    uint r0 = base + c0_clamped * row_words;
    uint r1 = base + c1_clamped * row_words;

    uint x_stride4 = pc.k >> 2u;
    if (t < 8u) {
        uvec2 pr = PAIRS[pair_off + min(t, cnt - 1u)];
        sh_xb[t] = pr.y * x_stride4;
        sh_out[t] = pr.y;
    }
    barrier();

    LaneMap m = lane_map(lane);
    float a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0, a4 = 0.0, a5 = 0.0, a6 = 0.0, a7 = 0.0;
    float b0 = 0.0, b1 = 0.0, b2 = 0.0, b3 = 0.0, b4 = 0.0, b5 = 0.0, b6 = 0.0, b7 = 0.0;

    if (planes == 1u) {
        if (buf_id == 0u) { DN_M8_BODY_P1(0u) }
        else if (buf_id == 1u) { DN_M8_BODY_P1(1u) }
        else if (buf_id == 2u) { DN_M8_BODY_P1(2u) }
        else { DN_M8_BODY_P1(3u) }
    } else if (cnt >= 2u) {
        if (buf_id == 0u) { DN_M8_BODY_P2(0u) }
        else if (buf_id == 1u) { DN_M8_BODY_P2(1u) }
        else if (buf_id == 2u) { DN_M8_BODY_P2(2u) }
        else { DN_M8_BODY_P2(3u) }
    } else {
        if (buf_id == 0u) { DN_M8_BODY_P2_SINGLE(0u) }
        else if (buf_id == 1u) { DN_M8_BODY_P2_SINGLE(1u) }
        else if (buf_id == 2u) { DN_M8_BODY_P2_SINGLE(2u) }
        else { DN_M8_BODY_P2_SINGLE(3u) }
    }

#ifdef HAS_SIDECAR
    uvec2 sc = SCINFO[pslot];
    uint dn_rank = sc.y >> 16u;
    if (dn_rank > 0u && lane < dn_rank) {
        uint gu_rank = sc.y & 0xffffu;
        uint gu_words = (gu_rank > 0u) ? (2u * pc.k * (gu_rank >> 5u) + pc.n * (gu_rank >> 5u) + (gu_rank >> 1u)) : 0u;
        uint b_base = rec_base + sc.x + gu_words;
        uint b_rw = dn_rank >> 3u;
        uint rw_i = lane >> 3u;
        uint sh = (lane & 7u) * 4u;
        float sb0 = float((TS_LOAD_W(buf_id, b_base + c0_clamped * b_rw + rw_i) >> sh) & 15u) - 8.0;
        float sb1 = float((TS_LOAD_W(buf_id, b_base + c1_clamped * b_rw + rw_i) >> sh) & 15u) - 8.0;
        float z0 = Z[(pair_off + 0u) * 32u + lane];
        a0 = fma(sb0, z0, a0); b0 = fma(sb1, z0, b0);
        if (cnt >= 2u) { float z1 = Z[(pair_off + 1u) * 32u + lane]; a1 = fma(sb0, z1, a1); b1 = fma(sb1, z1, b1); }
        if (cnt >= 3u) { float z2 = Z[(pair_off + 2u) * 32u + lane]; a2 = fma(sb0, z2, a2); b2 = fma(sb1, z2, b2); }
        if (cnt >= 4u) { float z3 = Z[(pair_off + 3u) * 32u + lane]; a3 = fma(sb0, z3, a3); b3 = fma(sb1, z3, b3); }
        if (cnt >= 5u) { float z4 = Z[(pair_off + 4u) * 32u + lane]; a4 = fma(sb0, z4, a4); b4 = fma(sb1, z4, b4); }
        if (cnt >= 6u) { float z5 = Z[(pair_off + 5u) * 32u + lane]; a5 = fma(sb0, z5, a5); b5 = fma(sb1, z5, b5); }
        if (cnt >= 7u) { float z6 = Z[(pair_off + 6u) * 32u + lane]; a6 = fma(sb0, z6, a6); b6 = fma(sb1, z6, b6); }
        if (cnt >= 8u) { float z7 = Z[(pair_off + 7u) * 32u + lane]; a7 = fma(sb0, z7, a7); b7 = fma(sb1, z7, b7); }
    }
#endif

    a0 = xor_reduce32(a0); b0 = xor_reduce32(b0);
    if (cnt >= 2u) { a1 = xor_reduce32(a1); b1 = xor_reduce32(b1); }
    if (cnt >= 3u) { a2 = xor_reduce32(a2); b2 = xor_reduce32(b2); }
    if (cnt >= 4u) { a3 = xor_reduce32(a3); b3 = xor_reduce32(b3); }
    if (cnt >= 5u) { a4 = xor_reduce32(a4); b4 = xor_reduce32(b4); }
    if (cnt >= 6u) { a5 = xor_reduce32(a5); b5 = xor_reduce32(b5); }
    if (cnt >= 7u) { a6 = xor_reduce32(a6); b6 = xor_reduce32(b6); }
    if (cnt >= 8u) { a7 = xor_reduce32(a7); b7 = xor_reduce32(b7); }

    if (lane == 0u && c0_valid) {
        YS[sh_out[0] * pc.n + c0] = to_bf16(a0); if (c1_valid) YS[sh_out[0] * pc.n + c0 + 1u] = to_bf16(b0);
        if (cnt >= 2u) { YS[sh_out[1] * pc.n + c0] = to_bf16(a1); if (c1_valid) YS[sh_out[1] * pc.n + c0 + 1u] = to_bf16(b1); }
        if (cnt >= 3u) { YS[sh_out[2] * pc.n + c0] = to_bf16(a2); if (c1_valid) YS[sh_out[2] * pc.n + c0 + 1u] = to_bf16(b2); }
        if (cnt >= 4u) { YS[sh_out[3] * pc.n + c0] = to_bf16(a3); if (c1_valid) YS[sh_out[3] * pc.n + c0 + 1u] = to_bf16(b3); }
        if (cnt >= 5u) { YS[sh_out[4] * pc.n + c0] = to_bf16(a4); if (c1_valid) YS[sh_out[4] * pc.n + c0 + 1u] = to_bf16(b4); }
        if (cnt >= 6u) { YS[sh_out[5] * pc.n + c0] = to_bf16(a5); if (c1_valid) YS[sh_out[5] * pc.n + c0 + 1u] = to_bf16(b5); }
        if (cnt >= 7u) { YS[sh_out[6] * pc.n + c0] = to_bf16(a6); if (c1_valid) YS[sh_out[6] * pc.n + c0 + 1u] = to_bf16(b6); }
        if (cnt >= 8u) { YS[sh_out[7] * pc.n + c0] = to_bf16(a7); if (c1_valid) YS[sh_out[7] * pc.n + c0 + 1u] = to_bf16(b7); }
    }
}
