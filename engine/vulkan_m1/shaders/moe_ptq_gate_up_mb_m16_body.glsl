// Shared body for bit-exact BM <= 16 streamed-X ternary-plane MoE gate_proj + up_proj [+ sidecar] + SiLU.
// 100% 0-bit identical to moe_ptq_gate_up_mb[_sc].comp when paired with emitExactMoETiles():
//   - Same 32-lane LaneMap + lane_trits_swar weight decode (reused across up to 16 tokens -> 4x fewer decodes!)
//   - Same exact FP32 dot/fma order:
//       * (planes == 2 && cnt >= 2): w = fma(t0, d0, t1*d1); g += fma(-s, d0+d1, dot(w, x));
//       * else:                      g = fma(dot(t, x) - s, d, g);
//   - Same lane-distributed PR 56 sidecar accumulation before xor_reduce32 (#ifdef HAS_SIDECAR)
//   - Streamed 1-vec4 X + workgroup-uniform pair metadata in 128 B SLM + pure SSA accumulators
//     (0 OpVariable Function arrays, 0 barriers inside K loop, ~54 VGPRs -> zero spill on Adreno 840).
// Dispatch: ((n + 1) / 2, n_tiles, 1) with 64 threads/WG (each 32-lane half takes 1 gate + 1 up col).
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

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

#define GU_P2_STEP(M_IDX, G_VAR, U_VAR) { \
    vec4 _x = X4[sh_xb[(M_IDX)] + xoff]; \
    float _s = (_x.x + _x.y) + (_x.z + _x.w); \
    (G_VAR) += fma(-_s, dsg, dot(wg, _x)); \
    (U_VAR) += fma(-_s, dsu, dot(wu, _x)); \
}

#define GU_P1_STEP(M_IDX, G_VAR, U_VAR) { \
    vec4 _x = X4[sh_xb[(M_IDX)] + xoff]; \
    float _s = (_x.x + _x.y) + (_x.z + _x.w); \
    (G_VAR) = fma(dot(tg, _x) - _s, dg, (G_VAR)); \
    (U_VAR) = fma(dot(tu, _x) - _s, du, (U_VAR)); \
}

#define GU_SC_STEP(M_IDX, G_VAR, U_VAR) { \
    float _z = Z[(pair_off + (M_IDX)) * 128u + rk]; \
    (G_VAR) = fma(sg, _z, (G_VAR)); \
    (U_VAR) = fma(su, _z, (U_VAR)); \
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

    uint col = gl_WorkGroupID.x * 2u + (t >> 5u);
    bool col_valid = (col < pc.n);
    uint col_clamped = col_valid ? col : (pc.n - 1u);
    uint lane = t & 31u;

    uint info = SINFO[pslot];
    uint buf_id = (((info >> 29u) & 1u) << 1u) | ((info >> 31u) & 1u);
    uint planes = ((info >> 30u) & 1u) + 1u;
    uint base = info & 0x1fffffffu;
    uint nb = pc.k >> 7u;
    uint bw = 7u * planes;
    uint row_words = nb * bw;
    uint rg = base + col_clamped * row_words;
    uint ru = base + (pc.n + col_clamped) * row_words;

    uint x_stride4 = pc.k >> 2u;
    if (t < 16u) {
        uvec2 pr = PAIRS[pair_off + min(t, cnt - 1u)];
        sh_xb[t] = pr.x * x_stride4;
        sh_out[t] = pr.y;
    }
    memoryBarrierShared();
    barrier();

    LaneMap m = lane_map(lane);
    vec4 g0 = vec4(0.0), g1 = vec4(0.0), g2 = vec4(0.0), g3 = vec4(0.0);
    vec4 u0 = vec4(0.0), u1 = vec4(0.0), u2 = vec4(0.0), u3 = vec4(0.0);

    if (planes == 2u && cnt >= 2u) {
        if (cnt <= 4u) {
            for (uint blk = 0u; blk < nb; ++blk) {
                uint xoff = blk * 32u + lane;
                uint bo = blk * bw;
                uint bg = rg + bo;
                float dg0 = unpackHalf2x16(load_w(buf_id, bg + 6u) >> 16u).x;
                float dg1 = unpackHalf2x16(load_w(buf_id, bg + 13u) >> 16u).x;
                vec4 wg = fma(lane_trits_swar(load_w(buf_id, bg + m.word), m), vec4(dg0),
                              lane_trits_swar(load_w(buf_id, bg + 7u + m.word), m) * dg1);
                float dsg = dg0 + dg1;
                uint bu = ru + bo;
                float du0 = unpackHalf2x16(load_w(buf_id, bu + 6u) >> 16u).x;
                float du1 = unpackHalf2x16(load_w(buf_id, bu + 13u) >> 16u).x;
                vec4 wu = fma(lane_trits_swar(load_w(buf_id, bu + m.word), m), vec4(du0),
                              lane_trits_swar(load_w(buf_id, bu + 7u + m.word), m) * du1);
                float dsu = du0 + du1;
                GU_P2_STEP(0u, g0.x, u0.x)
                GU_P2_STEP(1u, g0.y, u0.y)
                if (cnt >= 3u) { GU_P2_STEP(2u, g0.z, u0.z) }
                if (cnt >= 4u) { GU_P2_STEP(3u, g0.w, u0.w) }
            }
        } else if (cnt <= 8u) {
            for (uint blk = 0u; blk < nb; ++blk) {
                uint xoff = blk * 32u + lane;
                uint bo = blk * bw;
                uint bg = rg + bo;
                float dg0 = unpackHalf2x16(load_w(buf_id, bg + 6u) >> 16u).x;
                float dg1 = unpackHalf2x16(load_w(buf_id, bg + 13u) >> 16u).x;
                vec4 wg = fma(lane_trits_swar(load_w(buf_id, bg + m.word), m), vec4(dg0),
                              lane_trits_swar(load_w(buf_id, bg + 7u + m.word), m) * dg1);
                float dsg = dg0 + dg1;
                uint bu = ru + bo;
                float du0 = unpackHalf2x16(load_w(buf_id, bu + 6u) >> 16u).x;
                float du1 = unpackHalf2x16(load_w(buf_id, bu + 13u) >> 16u).x;
                vec4 wu = fma(lane_trits_swar(load_w(buf_id, bu + m.word), m), vec4(du0),
                              lane_trits_swar(load_w(buf_id, bu + 7u + m.word), m) * du1);
                float dsu = du0 + du1;
                GU_P2_STEP(0u, g0.x, u0.x)
                GU_P2_STEP(1u, g0.y, u0.y)
                GU_P2_STEP(2u, g0.z, u0.z)
                GU_P2_STEP(3u, g0.w, u0.w)
                GU_P2_STEP(4u, g1.x, u1.x)
                if (cnt >= 6u) { GU_P2_STEP(5u, g1.y, u1.y) }
                if (cnt >= 7u) { GU_P2_STEP(6u, g1.z, u1.z) }
                if (cnt >= 8u) { GU_P2_STEP(7u, g1.w, u1.w) }
            }
        } else {
            for (uint blk = 0u; blk < nb; ++blk) {
                uint xoff = blk * 32u + lane;
                uint bo = blk * bw;
                uint bg = rg + bo;
                float dg0 = unpackHalf2x16(load_w(buf_id, bg + 6u) >> 16u).x;
                float dg1 = unpackHalf2x16(load_w(buf_id, bg + 13u) >> 16u).x;
                vec4 wg = fma(lane_trits_swar(load_w(buf_id, bg + m.word), m), vec4(dg0),
                              lane_trits_swar(load_w(buf_id, bg + 7u + m.word), m) * dg1);
                float dsg = dg0 + dg1;
                uint bu = ru + bo;
                float du0 = unpackHalf2x16(load_w(buf_id, bu + 6u) >> 16u).x;
                float du1 = unpackHalf2x16(load_w(buf_id, bu + 13u) >> 16u).x;
                vec4 wu = fma(lane_trits_swar(load_w(buf_id, bu + m.word), m), vec4(du0),
                              lane_trits_swar(load_w(buf_id, bu + 7u + m.word), m) * du1);
                float dsu = du0 + du1;
                GU_P2_STEP( 0u, g0.x, u0.x)
                GU_P2_STEP( 1u, g0.y, u0.y)
                GU_P2_STEP( 2u, g0.z, u0.z)
                GU_P2_STEP( 3u, g0.w, u0.w)
                GU_P2_STEP( 4u, g1.x, u1.x)
                GU_P2_STEP( 5u, g1.y, u1.y)
                GU_P2_STEP( 6u, g1.z, u1.z)
                GU_P2_STEP( 7u, g1.w, u1.w)
                GU_P2_STEP( 8u, g2.x, u2.x)
                if (cnt >= 10u) { GU_P2_STEP( 9u, g2.y, u2.y) }
                if (cnt >= 11u) { GU_P2_STEP(10u, g2.z, u2.z) }
                if (cnt >= 12u) { GU_P2_STEP(11u, g2.w, u2.w) }
                if (cnt >= 13u) { GU_P2_STEP(12u, g3.x, u3.x) }
                if (cnt >= 14u) { GU_P2_STEP(13u, g3.y, u3.y) }
                if (cnt >= 15u) { GU_P2_STEP(14u, g3.z, u3.z) }
                if (cnt >= 16u) { GU_P2_STEP(15u, g3.w, u3.w) }
            }
        }
    } else {
        if (cnt <= 4u) {
            for (uint blk = 0u; blk < nb; ++blk) {
                uint xoff = blk * 32u + lane;
                uint bo = blk * bw;
                for (uint p = 0u; p < planes; ++p) {
                    uint po = bo + 7u * p;
                    uint bg = rg + po;
                    float dg = unpackHalf2x16(load_w(buf_id, bg + 6u) >> 16u).x;
                    vec4 tg = lane_trits_swar(load_w(buf_id, bg + m.word), m);
                    uint bu = ru + po;
                    float du = unpackHalf2x16(load_w(buf_id, bu + 6u) >> 16u).x;
                    vec4 tu = lane_trits_swar(load_w(buf_id, bu + m.word), m);
                    GU_P1_STEP(0u, g0.x, u0.x)
                    if (cnt >= 2u) { GU_P1_STEP(1u, g0.y, u0.y) }
                    if (cnt >= 3u) { GU_P1_STEP(2u, g0.z, u0.z) }
                    if (cnt >= 4u) { GU_P1_STEP(3u, g0.w, u0.w) }
                }
            }
        } else if (cnt <= 8u) {
            // Here planes == 1u (since planes == 2u && cnt >= 2u took the branch above).
            for (uint blk = 0u; blk < nb; ++blk) {
                uint xoff = blk * 32u + lane;
                uint bo = blk * 7u;
                uint bg = rg + bo;
                float dg = unpackHalf2x16(load_w(buf_id, bg + 6u) >> 16u).x;
                vec4 tg = lane_trits_swar(load_w(buf_id, bg + m.word), m);
                uint bu = ru + bo;
                float du = unpackHalf2x16(load_w(buf_id, bu + 6u) >> 16u).x;
                vec4 tu = lane_trits_swar(load_w(buf_id, bu + m.word), m);
                GU_P1_STEP(0u, g0.x, u0.x)
                GU_P1_STEP(1u, g0.y, u0.y)
                GU_P1_STEP(2u, g0.z, u0.z)
                GU_P1_STEP(3u, g0.w, u0.w)
                GU_P1_STEP(4u, g1.x, u1.x)
                if (cnt >= 6u) { GU_P1_STEP(5u, g1.y, u1.y) }
                if (cnt >= 7u) { GU_P1_STEP(6u, g1.z, u1.z) }
                if (cnt >= 8u) { GU_P1_STEP(7u, g1.w, u1.w) }
            }
        } else {
            // Here planes == 1u (hot 9..16 path).
            for (uint blk = 0u; blk < nb; ++blk) {
                uint xoff = blk * 32u + lane;
                uint bo = blk * 7u;
                uint bg = rg + bo;
                float dg = unpackHalf2x16(load_w(buf_id, bg + 6u) >> 16u).x;
                vec4 tg = lane_trits_swar(load_w(buf_id, bg + m.word), m);
                uint bu = ru + bo;
                float du = unpackHalf2x16(load_w(buf_id, bu + 6u) >> 16u).x;
                vec4 tu = lane_trits_swar(load_w(buf_id, bu + m.word), m);
                GU_P1_STEP( 0u, g0.x, u0.x)
                GU_P1_STEP( 1u, g0.y, u0.y)
                GU_P1_STEP( 2u, g0.z, u0.z)
                GU_P1_STEP( 3u, g0.w, u0.w)
                GU_P1_STEP( 4u, g1.x, u1.x)
                GU_P1_STEP( 5u, g1.y, u1.y)
                GU_P1_STEP( 6u, g1.z, u1.z)
                GU_P1_STEP( 7u, g1.w, u1.w)
                GU_P1_STEP( 8u, g2.x, u2.x)
                if (cnt >= 10u) { GU_P1_STEP( 9u, g2.y, u2.y) }
                if (cnt >= 11u) { GU_P1_STEP(10u, g2.z, u2.z) }
                if (cnt >= 12u) { GU_P1_STEP(11u, g2.w, u2.w) }
                if (cnt >= 13u) { GU_P1_STEP(12u, g3.x, u3.x) }
                if (cnt >= 14u) { GU_P1_STEP(13u, g3.y, u3.y) }
                if (cnt >= 15u) { GU_P1_STEP(14u, g3.z, u3.z) }
                if (cnt >= 16u) { GU_P1_STEP(15u, g3.w, u3.w) }
            }
        }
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
            float sg = fma(float((load_w(buf_id, row_g + rw) >> lane) & 1u), 2.0, -1.0);
            float su = fma(float((load_w(buf_id, row_u + rw) >> lane) & 1u), 2.0, -1.0);
            GU_SC_STEP(0u, g0.x, u0.x)
            if (cnt >=  2u) { GU_SC_STEP( 1u, g0.y, u0.y) }
            if (cnt >=  3u) { GU_SC_STEP( 2u, g0.z, u0.z) }
            if (cnt >=  4u) { GU_SC_STEP( 3u, g0.w, u0.w) }
            if (cnt >=  5u) { GU_SC_STEP( 4u, g1.x, u1.x) }
            if (cnt >=  6u) { GU_SC_STEP( 5u, g1.y, u1.y) }
            if (cnt >=  7u) { GU_SC_STEP( 6u, g1.z, u1.z) }
            if (cnt >=  8u) { GU_SC_STEP( 7u, g1.w, u1.w) }
            if (cnt >=  9u) { GU_SC_STEP( 8u, g2.x, u2.x) }
            if (cnt >= 10u) { GU_SC_STEP( 9u, g2.y, u2.y) }
            if (cnt >= 11u) { GU_SC_STEP(10u, g2.z, u2.z) }
            if (cnt >= 12u) { GU_SC_STEP(11u, g2.w, u2.w) }
            if (cnt >= 13u) { GU_SC_STEP(12u, g3.x, u3.x) }
            if (cnt >= 14u) { GU_SC_STEP(13u, g3.y, u3.y) }
            if (cnt >= 15u) { GU_SC_STEP(14u, g3.z, u3.z) }
            if (cnt >= 16u) { GU_SC_STEP(15u, g3.w, u3.w) }
        }
    }
#endif

    g0.x = xor_reduce32(g0.x); u0.x = xor_reduce32(u0.x);
    if (cnt >=  2u) { g0.y = xor_reduce32(g0.y); u0.y = xor_reduce32(u0.y); }
    if (cnt >=  3u) { g0.z = xor_reduce32(g0.z); u0.z = xor_reduce32(u0.z); }
    if (cnt >=  4u) { g0.w = xor_reduce32(g0.w); u0.w = xor_reduce32(u0.w); }
    if (cnt >=  5u) { g1.x = xor_reduce32(g1.x); u1.x = xor_reduce32(u1.x); }
    if (cnt >=  6u) { g1.y = xor_reduce32(g1.y); u1.y = xor_reduce32(u1.y); }
    if (cnt >=  7u) { g1.z = xor_reduce32(g1.z); u1.z = xor_reduce32(u1.z); }
    if (cnt >=  8u) { g1.w = xor_reduce32(g1.w); u1.w = xor_reduce32(u1.w); }
    if (cnt >=  9u) { g2.x = xor_reduce32(g2.x); u2.x = xor_reduce32(u2.x); }
    if (cnt >= 10u) { g2.y = xor_reduce32(g2.y); u2.y = xor_reduce32(u2.y); }
    if (cnt >= 11u) { g2.z = xor_reduce32(g2.z); u2.z = xor_reduce32(u2.z); }
    if (cnt >= 12u) { g2.w = xor_reduce32(g2.w); u2.w = xor_reduce32(u2.w); }
    if (cnt >= 13u) { g3.x = xor_reduce32(g3.x); u3.x = xor_reduce32(u3.x); }
    if (cnt >= 14u) { g3.y = xor_reduce32(g3.y); u3.y = xor_reduce32(u3.y); }
    if (cnt >= 15u) { g3.z = xor_reduce32(g3.z); u3.z = xor_reduce32(u3.z); }
    if (cnt >= 16u) { g3.w = xor_reduce32(g3.w); u3.w = xor_reduce32(u3.w); }

    if (lane == 0u && col_valid) {
        H[sh_out[ 0] * pc.n + col] = tf_silu(g0.x) * u0.x;
        if (cnt >=  2u) H[sh_out[ 1] * pc.n + col] = tf_silu(g0.y) * u0.y;
        if (cnt >=  3u) H[sh_out[ 2] * pc.n + col] = tf_silu(g0.z) * u0.z;
        if (cnt >=  4u) H[sh_out[ 3] * pc.n + col] = tf_silu(g0.w) * u0.w;
        if (cnt >=  5u) H[sh_out[ 4] * pc.n + col] = tf_silu(g1.x) * u1.x;
        if (cnt >=  6u) H[sh_out[ 5] * pc.n + col] = tf_silu(g1.y) * u1.y;
        if (cnt >=  7u) H[sh_out[ 6] * pc.n + col] = tf_silu(g1.z) * u1.z;
        if (cnt >=  8u) H[sh_out[ 7] * pc.n + col] = tf_silu(g1.w) * u1.w;
        if (cnt >=  9u) H[sh_out[ 8] * pc.n + col] = tf_silu(g2.x) * u2.x;
        if (cnt >= 10u) H[sh_out[ 9] * pc.n + col] = tf_silu(g2.y) * u2.y;
        if (cnt >= 11u) H[sh_out[10] * pc.n + col] = tf_silu(g2.z) * u2.z;
        if (cnt >= 12u) H[sh_out[11] * pc.n + col] = tf_silu(g2.w) * u2.w;
        if (cnt >= 13u) H[sh_out[12] * pc.n + col] = tf_silu(g3.x) * u3.x;
        if (cnt >= 14u) H[sh_out[13] * pc.n + col] = tf_silu(g3.y) * u3.y;
        if (cnt >= 15u) H[sh_out[14] * pc.n + col] = tf_silu(g3.z) * u3.z;
        if (cnt >= 16u) H[sh_out[15] * pc.n + col] = tf_silu(g3.w) * u3.w;
    }
}
