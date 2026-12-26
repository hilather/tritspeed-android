// Shared body for bit-exact BM <= 16 streamed-X ternary-plane MoE down_proj [+ sidecar] (BF16 out).
// 100% 0-bit identical to moe_ptq_down_mb[_sc].comp when paired with emitExactMoETiles():
//   - Same 32-lane LaneMap + lane_trits_swar weight decode (reused across up to 16 tokens -> 4x fewer decodes!)
//   - Same exact FP32 dot/fma order:
//       * (planes == 2 && cnt >= 2): w = fma(t0, d0, t1*d1); a += fma(-s, d0+d1, dot(w, x));
//       * else:                      a = fma(dot(t, x) - s, d, a);
//   - Same lane-distributed PR 56 INT4 sidecar accumulation before xor_reduce32 (#ifdef HAS_SIDECAR)
//   - 2 half-waves x 32 lanes x 2 rows/half-wave = 4 rows/WG x 16 tokens/WG (matching baseline (N+3)/4 grid!):
//     shares every vec4 X load + _s sum across 2 output rows (2x fewer X L1/L2 loads and 2x fewer WGs vs 2 rows/WG),
//     same 32-accumulator register footprint as gate_up (~52 VGPRs), 0 OpVariable Function, 0 K-loop barriers.
// Dispatch: ((n + 3) / 4, n_tiles, 1) with 64 threads/WG.
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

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

shared uint sh_xb[16];
shared uint sh_out[16];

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

uint load_w(uint buf_id, uint idx) {
    if (buf_id == 0u) return W0[idx];
    if (buf_id == 1u) return W1[idx];
    if (buf_id == 2u) return W2[idx];
    return W3[idx];
}

#define DN_P2_STEP(M_IDX, A_VAR, B_VAR) { \
    vec4 _x = X4[sh_xb[(M_IDX)] + xoff]; \
    float _s = (_x.x + _x.y) + (_x.z + _x.w); \
    (A_VAR) += fma(-_s, ds0, dot(w0, _x)); \
    (B_VAR) += fma(-_s, ds1, dot(w1, _x)); \
}

#define DN_P1_STEP(M_IDX, A_VAR, B_VAR) { \
    vec4 _x = X4[sh_xb[(M_IDX)] + xoff]; \
    float _s = (_x.x + _x.y) + (_x.z + _x.w); \
    (A_VAR) = fma(dot(tv0, _x) - _s, d0, (A_VAR)); \
    (B_VAR) = fma(dot(tv1, _x) - _s, d1, (B_VAR)); \
}

#define DN_SC_STEP(M_IDX, A_VAR, B_VAR) { \
    float _z = Z[(pair_off + (M_IDX)) * 32u + lane]; \
    (A_VAR) = fma(sb0, _z, (A_VAR)); \
    (B_VAR) = fma(sb1, _z, (B_VAR)); \
}

void main() {
    uint t = gl_LocalInvocationID.x;
    uint tid = gl_WorkGroupID.y;
    if (tid >= pc.n_tiles || pc.n == 0u) return;

    uvec4 tile = TILES[tid];
    uint pslot = tile.x;
    uint pair_off = tile.y;
    uint cnt = min(tile.z, 16u);
    if (cnt == 0u) return;

    uint c0 = (gl_WorkGroupID.x * 2u + (t >> 5u)) * 2u;
    bool c0_valid = (c0 < pc.n);
    bool c1_valid = (c0 + 1u < pc.n);
    uint c0_clamped = c0_valid ? c0 : (pc.n - 1u);
    uint c1_clamped = c1_valid ? (c0 + 1u) : (pc.n - 1u);
    uint lane = t & 31u;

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
    if (t < 16u) {
        uvec2 pr = PAIRS[pair_off + min(t, cnt - 1u)];
        sh_xb[t] = pr.y * x_stride4;
        sh_out[t] = pr.y;
    }
    memoryBarrierShared();
    barrier();

    LaneMap m = lane_map(lane);
    vec4 a0 = vec4(0.0), a1 = vec4(0.0), a2 = vec4(0.0), a3 = vec4(0.0);
    vec4 b0 = vec4(0.0), b1 = vec4(0.0), b2 = vec4(0.0), b3 = vec4(0.0);

    if (planes == 2u && cnt >= 2u) {
        if (cnt <= 4u) {
            for (uint blk = 0u; blk < nb; ++blk) {
                uint xoff = blk * 32u + lane;
                uint bo = blk * bw;
                uint ba = r0 + bo;
                float da0 = unpackHalf2x16(load_w(buf_id, ba + 6u) >> 16u).x;
                float da1 = unpackHalf2x16(load_w(buf_id, ba + 13u) >> 16u).x;
                vec4 w0 = fma(lane_trits_swar(load_w(buf_id, ba + m.word), m), vec4(da0),
                              lane_trits_swar(load_w(buf_id, ba + 7u + m.word), m) * da1);
                float ds0 = da0 + da1;
                uint bb = r1 + bo;
                float db0 = unpackHalf2x16(load_w(buf_id, bb + 6u) >> 16u).x;
                float db1 = unpackHalf2x16(load_w(buf_id, bb + 13u) >> 16u).x;
                vec4 w1 = fma(lane_trits_swar(load_w(buf_id, bb + m.word), m), vec4(db0),
                              lane_trits_swar(load_w(buf_id, bb + 7u + m.word), m) * db1);
                float ds1 = db0 + db1;
                DN_P2_STEP(0u, a0.x, b0.x)
                DN_P2_STEP(1u, a0.y, b0.y)
                if (cnt >= 3u) { DN_P2_STEP(2u, a0.z, b0.z) }
                if (cnt >= 4u) { DN_P2_STEP(3u, a0.w, b0.w) }
            }
        } else if (cnt <= 8u) {
            for (uint blk = 0u; blk < nb; ++blk) {
                uint xoff = blk * 32u + lane;
                uint bo = blk * bw;
                uint ba = r0 + bo;
                float da0 = unpackHalf2x16(load_w(buf_id, ba + 6u) >> 16u).x;
                float da1 = unpackHalf2x16(load_w(buf_id, ba + 13u) >> 16u).x;
                vec4 w0 = fma(lane_trits_swar(load_w(buf_id, ba + m.word), m), vec4(da0),
                              lane_trits_swar(load_w(buf_id, ba + 7u + m.word), m) * da1);
                float ds0 = da0 + da1;
                uint bb = r1 + bo;
                float db0 = unpackHalf2x16(load_w(buf_id, bb + 6u) >> 16u).x;
                float db1 = unpackHalf2x16(load_w(buf_id, bb + 13u) >> 16u).x;
                vec4 w1 = fma(lane_trits_swar(load_w(buf_id, bb + m.word), m), vec4(db0),
                              lane_trits_swar(load_w(buf_id, bb + 7u + m.word), m) * db1);
                float ds1 = db0 + db1;
                DN_P2_STEP(0u, a0.x, b0.x)
                DN_P2_STEP(1u, a0.y, b0.y)
                DN_P2_STEP(2u, a0.z, b0.z)
                DN_P2_STEP(3u, a0.w, b0.w)
                DN_P2_STEP(4u, a1.x, b1.x)
                if (cnt >= 6u) { DN_P2_STEP(5u, a1.y, b1.y) }
                if (cnt >= 7u) { DN_P2_STEP(6u, a1.z, b1.z) }
                if (cnt >= 8u) { DN_P2_STEP(7u, a1.w, b1.w) }
            }
        } else {
            for (uint blk = 0u; blk < nb; ++blk) {
                uint xoff = blk * 32u + lane;
                uint bo = blk * bw;
                uint ba = r0 + bo;
                float da0 = unpackHalf2x16(load_w(buf_id, ba + 6u) >> 16u).x;
                float da1 = unpackHalf2x16(load_w(buf_id, ba + 13u) >> 16u).x;
                vec4 w0 = fma(lane_trits_swar(load_w(buf_id, ba + m.word), m), vec4(da0),
                              lane_trits_swar(load_w(buf_id, ba + 7u + m.word), m) * da1);
                float ds0 = da0 + da1;
                uint bb = r1 + bo;
                float db0 = unpackHalf2x16(load_w(buf_id, bb + 6u) >> 16u).x;
                float db1 = unpackHalf2x16(load_w(buf_id, bb + 13u) >> 16u).x;
                vec4 w1 = fma(lane_trits_swar(load_w(buf_id, bb + m.word), m), vec4(db0),
                              lane_trits_swar(load_w(buf_id, bb + 7u + m.word), m) * db1);
                float ds1 = db0 + db1;
                DN_P2_STEP( 0u, a0.x, b0.x)
                DN_P2_STEP( 1u, a0.y, b0.y)
                DN_P2_STEP( 2u, a0.z, b0.z)
                DN_P2_STEP( 3u, a0.w, b0.w)
                DN_P2_STEP( 4u, a1.x, b1.x)
                DN_P2_STEP( 5u, a1.y, b1.y)
                DN_P2_STEP( 6u, a1.z, b1.z)
                DN_P2_STEP( 7u, a1.w, b1.w)
                DN_P2_STEP( 8u, a2.x, b2.x)
                if (cnt >= 10u) { DN_P2_STEP( 9u, a2.y, b2.y) }
                if (cnt >= 11u) { DN_P2_STEP(10u, a2.z, b2.z) }
                if (cnt >= 12u) { DN_P2_STEP(11u, a2.w, b2.w) }
                if (cnt >= 13u) { DN_P2_STEP(12u, a3.x, b3.x) }
                if (cnt >= 14u) { DN_P2_STEP(13u, a3.y, b3.y) }
                if (cnt >= 15u) { DN_P2_STEP(14u, a3.z, b3.z) }
                if (cnt >= 16u) { DN_P2_STEP(15u, a3.w, b3.w) }
            }
        }
    } else {
        if (cnt <= 4u) {
            for (uint blk = 0u; blk < nb; ++blk) {
                uint xoff = blk * 32u + lane;
                uint bo = blk * bw;
                for (uint p = 0u; p < planes; ++p) {
                    uint po = bo + 7u * p;
                    uint ba = r0 + po;
                    float d0 = unpackHalf2x16(load_w(buf_id, ba + 6u) >> 16u).x;
                    vec4 tv0 = lane_trits_swar(load_w(buf_id, ba + m.word), m);
                    uint bb = r1 + po;
                    float d1 = unpackHalf2x16(load_w(buf_id, bb + 6u) >> 16u).x;
                    vec4 tv1 = lane_trits_swar(load_w(buf_id, bb + m.word), m);
                    DN_P1_STEP(0u, a0.x, b0.x)
                    if (cnt >= 2u) { DN_P1_STEP(1u, a0.y, b0.y) }
                    if (cnt >= 3u) { DN_P1_STEP(2u, a0.z, b0.z) }
                    if (cnt >= 4u) { DN_P1_STEP(3u, a0.w, b0.w) }
                }
            }
        } else if (cnt <= 8u) {
            // Here planes == 1u (since planes == 2u && cnt >= 2u took the branch above).
            for (uint blk = 0u; blk < nb; ++blk) {
                uint xoff = blk * 32u + lane;
                uint bo = blk * 7u;
                uint ba = r0 + bo;
                float d0 = unpackHalf2x16(load_w(buf_id, ba + 6u) >> 16u).x;
                vec4 tv0 = lane_trits_swar(load_w(buf_id, ba + m.word), m);
                uint bb = r1 + bo;
                float d1 = unpackHalf2x16(load_w(buf_id, bb + 6u) >> 16u).x;
                vec4 tv1 = lane_trits_swar(load_w(buf_id, bb + m.word), m);
                DN_P1_STEP(0u, a0.x, b0.x)
                DN_P1_STEP(1u, a0.y, b0.y)
                DN_P1_STEP(2u, a0.z, b0.z)
                DN_P1_STEP(3u, a0.w, b0.w)
                DN_P1_STEP(4u, a1.x, b1.x)
                if (cnt >= 6u) { DN_P1_STEP(5u, a1.y, b1.y) }
                if (cnt >= 7u) { DN_P1_STEP(6u, a1.z, b1.z) }
                if (cnt >= 8u) { DN_P1_STEP(7u, a1.w, b1.w) }
            }
        } else {
            // Here planes == 1u (hot 9..16 path).
            for (uint blk = 0u; blk < nb; ++blk) {
                uint xoff = blk * 32u + lane;
                uint bo = blk * 7u;
                uint ba = r0 + bo;
                float d0 = unpackHalf2x16(load_w(buf_id, ba + 6u) >> 16u).x;
                vec4 tv0 = lane_trits_swar(load_w(buf_id, ba + m.word), m);
                uint bb = r1 + bo;
                float d1 = unpackHalf2x16(load_w(buf_id, bb + 6u) >> 16u).x;
                vec4 tv1 = lane_trits_swar(load_w(buf_id, bb + m.word), m);
                DN_P1_STEP( 0u, a0.x, b0.x)
                DN_P1_STEP( 1u, a0.y, b0.y)
                DN_P1_STEP( 2u, a0.z, b0.z)
                DN_P1_STEP( 3u, a0.w, b0.w)
                DN_P1_STEP( 4u, a1.x, b1.x)
                DN_P1_STEP( 5u, a1.y, b1.y)
                DN_P1_STEP( 6u, a1.z, b1.z)
                DN_P1_STEP( 7u, a1.w, b1.w)
                DN_P1_STEP( 8u, a2.x, b2.x)
                if (cnt >= 10u) { DN_P1_STEP( 9u, a2.y, b2.y) }
                if (cnt >= 11u) { DN_P1_STEP(10u, a2.z, b2.z) }
                if (cnt >= 12u) { DN_P1_STEP(11u, a2.w, b2.w) }
                if (cnt >= 13u) { DN_P1_STEP(12u, a3.x, b3.x) }
                if (cnt >= 14u) { DN_P1_STEP(13u, a3.y, b3.y) }
                if (cnt >= 15u) { DN_P1_STEP(14u, a3.z, b3.z) }
                if (cnt >= 16u) { DN_P1_STEP(15u, a3.w, b3.w) }
            }
        }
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
        float sb0 = float((load_w(buf_id, b_base + c0_clamped * b_rw + rw_i) >> sh) & 15u) - 8.0;
        float sb1 = float((load_w(buf_id, b_base + c1_clamped * b_rw + rw_i) >> sh) & 15u) - 8.0;
        DN_SC_STEP(0u, a0.x, b0.x)
        if (cnt >=  2u) { DN_SC_STEP( 1u, a0.y, b0.y) }
        if (cnt >=  3u) { DN_SC_STEP( 2u, a0.z, b0.z) }
        if (cnt >=  4u) { DN_SC_STEP( 3u, a0.w, b0.w) }
        if (cnt >=  5u) { DN_SC_STEP( 4u, a1.x, b1.x) }
        if (cnt >=  6u) { DN_SC_STEP( 5u, a1.y, b1.y) }
        if (cnt >=  7u) { DN_SC_STEP( 6u, a1.z, b1.z) }
        if (cnt >=  8u) { DN_SC_STEP( 7u, a1.w, b1.w) }
        if (cnt >=  9u) { DN_SC_STEP( 8u, a2.x, b2.x) }
        if (cnt >= 10u) { DN_SC_STEP( 9u, a2.y, b2.y) }
        if (cnt >= 11u) { DN_SC_STEP(10u, a2.z, b2.z) }
        if (cnt >= 12u) { DN_SC_STEP(11u, a2.w, b2.w) }
        if (cnt >= 13u) { DN_SC_STEP(12u, a3.x, b3.x) }
        if (cnt >= 14u) { DN_SC_STEP(13u, a3.y, b3.y) }
        if (cnt >= 15u) { DN_SC_STEP(14u, a3.z, b3.z) }
        if (cnt >= 16u) { DN_SC_STEP(15u, a3.w, b3.w) }
    }
#endif

    a0.x = xor_reduce32(a0.x); b0.x = xor_reduce32(b0.x);
    if (cnt >=  2u) { a0.y = xor_reduce32(a0.y); b0.y = xor_reduce32(b0.y); }
    if (cnt >=  3u) { a0.z = xor_reduce32(a0.z); b0.z = xor_reduce32(b0.z); }
    if (cnt >=  4u) { a0.w = xor_reduce32(a0.w); b0.w = xor_reduce32(b0.w); }
    if (cnt >=  5u) { a1.x = xor_reduce32(a1.x); b1.x = xor_reduce32(b1.x); }
    if (cnt >=  6u) { a1.y = xor_reduce32(a1.y); b1.y = xor_reduce32(b1.y); }
    if (cnt >=  7u) { a1.z = xor_reduce32(a1.z); b1.z = xor_reduce32(b1.z); }
    if (cnt >=  8u) { a1.w = xor_reduce32(a1.w); b1.w = xor_reduce32(b1.w); }
    if (cnt >=  9u) { a2.x = xor_reduce32(a2.x); b2.x = xor_reduce32(b2.x); }
    if (cnt >= 10u) { a2.y = xor_reduce32(a2.y); b2.y = xor_reduce32(b2.y); }
    if (cnt >= 11u) { a2.z = xor_reduce32(a2.z); b2.z = xor_reduce32(b2.z); }
    if (cnt >= 12u) { a2.w = xor_reduce32(a2.w); b2.w = xor_reduce32(b2.w); }
    if (cnt >= 13u) { a3.x = xor_reduce32(a3.x); b3.x = xor_reduce32(b3.x); }
    if (cnt >= 14u) { a3.y = xor_reduce32(a3.y); b3.y = xor_reduce32(b3.y); }
    if (cnt >= 15u) { a3.z = xor_reduce32(a3.z); b3.z = xor_reduce32(b3.z); }
    if (cnt >= 16u) { a3.w = xor_reduce32(a3.w); b3.w = xor_reduce32(b3.w); }

    if (lane == 0u && c0_valid) {
        YS[sh_out[ 0] * pc.n + c0] = to_bf16(a0.x); if (c1_valid) YS[sh_out[ 0] * pc.n + c0 + 1u] = to_bf16(b0.x);
        if (cnt >=  2u) { YS[sh_out[ 1] * pc.n + c0] = to_bf16(a0.y); if (c1_valid) YS[sh_out[ 1] * pc.n + c0 + 1u] = to_bf16(b0.y); }
        if (cnt >=  3u) { YS[sh_out[ 2] * pc.n + c0] = to_bf16(a0.z); if (c1_valid) YS[sh_out[ 2] * pc.n + c0 + 1u] = to_bf16(b0.z); }
        if (cnt >=  4u) { YS[sh_out[ 3] * pc.n + c0] = to_bf16(a0.w); if (c1_valid) YS[sh_out[ 3] * pc.n + c0 + 1u] = to_bf16(b0.w); }
        if (cnt >=  5u) { YS[sh_out[ 4] * pc.n + c0] = to_bf16(a1.x); if (c1_valid) YS[sh_out[ 4] * pc.n + c0 + 1u] = to_bf16(b1.x); }
        if (cnt >=  6u) { YS[sh_out[ 5] * pc.n + c0] = to_bf16(a1.y); if (c1_valid) YS[sh_out[ 5] * pc.n + c0 + 1u] = to_bf16(b1.y); }
        if (cnt >=  7u) { YS[sh_out[ 6] * pc.n + c0] = to_bf16(a1.z); if (c1_valid) YS[sh_out[ 6] * pc.n + c0 + 1u] = to_bf16(b1.z); }
        if (cnt >=  8u) { YS[sh_out[ 7] * pc.n + c0] = to_bf16(a1.w); if (c1_valid) YS[sh_out[ 7] * pc.n + c0 + 1u] = to_bf16(b1.w); }
        if (cnt >=  9u) { YS[sh_out[ 8] * pc.n + c0] = to_bf16(a2.x); if (c1_valid) YS[sh_out[ 8] * pc.n + c0 + 1u] = to_bf16(b2.x); }
        if (cnt >= 10u) { YS[sh_out[ 9] * pc.n + c0] = to_bf16(a2.y); if (c1_valid) YS[sh_out[ 9] * pc.n + c0 + 1u] = to_bf16(b2.y); }
        if (cnt >= 11u) { YS[sh_out[10] * pc.n + c0] = to_bf16(a2.z); if (c1_valid) YS[sh_out[10] * pc.n + c0 + 1u] = to_bf16(b2.z); }
        if (cnt >= 12u) { YS[sh_out[11] * pc.n + c0] = to_bf16(a2.w); if (c1_valid) YS[sh_out[11] * pc.n + c0 + 1u] = to_bf16(b2.w); }
        if (cnt >= 13u) { YS[sh_out[12] * pc.n + c0] = to_bf16(a3.x); if (c1_valid) YS[sh_out[12] * pc.n + c0 + 1u] = to_bf16(b3.x); }
        if (cnt >= 14u) { YS[sh_out[13] * pc.n + c0] = to_bf16(a3.y); if (c1_valid) YS[sh_out[13] * pc.n + c0 + 1u] = to_bf16(b3.y); }
        if (cnt >= 15u) { YS[sh_out[14] * pc.n + c0] = to_bf16(a3.z); if (c1_valid) YS[sh_out[14] * pc.n + c0 + 1u] = to_bf16(b3.z); }
        if (cnt >= 16u) { YS[sh_out[15] * pc.n + c0] = to_bf16(a3.w); if (c1_valid) YS[sh_out[15] * pc.n + c0 + 1u] = to_bf16(b3.w); }
    }
}
