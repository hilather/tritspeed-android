// Dense P953 (3-plane, weights 9/5/3) and P2731 (4-plane, weights 27/9/3/1) ternary GEMV decode helpers.
// Reuses the routed-expert ptq 128-weight block layout and Adreno-840-tuned SWAR lane mapping from ts_m2_common.glsl:
//   - Each plane of 128 weights occupies 7 uint32 words (28 bytes):
//       words 0..3 (bytes 0..15):  16 bytes x 5 trits/byte = 80 trits (weights 0..79)
//       words 4..5 (bytes 16..23):  8 bytes x 5 trits/byte = 40 trits (weights 80..119)
//       word  6 lo (bytes 24..25):  2 bytes x 4 trits/byte =  8 trits (weights 120..127)
//       word  6 hi (bytes 26..27): fp16 scale `s` (populated on plane 0; unused on planes 1..P-1)
//   - Planes of each 128-weight block are stored back-to-back:
//       P953:  21 uint32 words (84 bytes)  per 128 weights -> s * (9*t0 + 5*t1 + 3*t2), t_p in {-1, 0, +1}
//       P2731: 28 uint32 words (112 bytes) per 128 weights -> s * (27*t0 + 9*t1 + 3*t2 + t3), t_p in {-1, 0, +1}
//   - Trits are stored shifted as u_p = t_p + 1 in {0, 1, 2}.
//     Using packed 16-bit SWAR arithmetic across planes:
//       P953:  9*u0 + 5*u1 + 3*u2 - 17  in [-17, +17] (max unsigned 34 < 64, zero cross-half carry)
//       P2731: 27*u0 + 9*u1 + 3*u2 + u3 - 40 in [-40, +40] (max unsigned 80 < 128, zero cross-half carry)
//   - Lane L in 0..31 decodes weights 4*L .. 4*L+3 sequentially, matching vec4 X4[blk*32 + L].

struct LaneMap { uint word; uint emask; uint mpk; };

LaneMap lane_map(uint L) {
    LaneMap m;
    const uint pow3[5] = uint[5](1u, 3u, 9u, 27u, 81u);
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
        m.mpk = pow3[n0];
    } else {
        m.emask = 0x000000FFu;
        m.mpk = pow3[n0] | (pow3[n2] << 16u);
    }
    return m;
}

// Extract the lane's 4 trits (0..2) packed as (e, o):
//   e low16 = trit 0, e high16 = trit 2
//   o low16 = trit 1, o high16 = trit 3
void lane_trits_eo(uint wv, LaneMap m, out uint e, out uint o) {
    uint pe = ((wv & m.emask) * m.mpk) & 0x00FF00FFu;
    uint po = (((wv >> 8u) & m.emask) * m.mpk) & 0x00FF00FFu;
    e = ((pe + (pe << 1u)) >> 8u) & 0x00030003u;
    o = ((po + (po << 1u)) >> 8u) & 0x00030003u;
}

// Decode 4 exact integer weights in [-17, +17] and fp16 scale s for one P953 21-word block.
// Uses shift-add (no 32-bit int multiply) for 9*e0 + 5*e1 + 3*e2 (max 34 < 64, zero carry across 16-bit halves).
#define P953_DECODE_LANE(WBUF, BLK_OFF, M, W_INT, SCALE)                        \
    {                                                                           \
        uint _e0, _o0, _e1, _o1, _e2, _o2;                                      \
        lane_trits_eo(WBUF[(BLK_OFF) + (M).word],       M, _e0, _o0);           \
        lane_trits_eo(WBUF[(BLK_OFF) + 7u + (M).word],  M, _e1, _o1);           \
        lane_trits_eo(WBUF[(BLK_OFF) + 14u + (M).word], M, _e2, _o2);           \
        uint _ec = ((_e0 << 3u) + _e0) + ((_e1 << 2u) + _e1) + ((_e2 << 1u) + _e2); \
        uint _oc = ((_o0 << 3u) + _o0) + ((_o1 << 2u) + _o1) + ((_o2 << 1u) + _o2); \
        W_INT = vec4(float(int(_ec & 0x3Fu) - 17),                              \
                     float(int(_oc & 0x3Fu) - 17),                              \
                     float(int(_ec >> 16u) - 17),                               \
                     float(int(_oc >> 16u) - 17));                              \
        SCALE = unpackHalf2x16(WBUF[(BLK_OFF) + 6u] >> 16u).x;                  \
    }

// Decode 4 exact integer weights in [-40, +40] and fp16 scale s for one P2731 28-word block.
// Uses shift-add for 27*e0 + 9*e1 + 3*e2 + e3 (max 80 < 128, zero carry across 16-bit halves).
#define P2731_DECODE_LANE(WBUF, BLK_OFF, M, W_INT, SCALE)                       \
    {                                                                           \
        uint _e0, _o0, _e1, _o1, _e2, _o2, _e3, _o3;                            \
        lane_trits_eo(WBUF[(BLK_OFF) + (M).word],       M, _e0, _o0);           \
        lane_trits_eo(WBUF[(BLK_OFF) + 7u + (M).word],  M, _e1, _o1);           \
        lane_trits_eo(WBUF[(BLK_OFF) + 14u + (M).word], M, _e2, _o2);           \
        lane_trits_eo(WBUF[(BLK_OFF) + 21u + (M).word], M, _e3, _o3);           \
        uint _e0_3 = (_e0 << 1u) + _e0;                                         \
        uint _o0_3 = (_o0 << 1u) + _o0;                                         \
        uint _ec = ((_e0_3 << 3u) + _e0_3) + ((_e1 << 3u) + _e1) + ((_e2 << 1u) + _e2) + _e3; \
        uint _oc = ((_o0_3 << 3u) + _o0_3) + ((_o1 << 3u) + _o1) + ((_o2 << 1u) + _o2) + _o3; \
        W_INT = vec4(float(int(_ec & 0x7Fu) - 40),                              \
                     float(int(_oc & 0x7Fu) - 40),                              \
                     float(int(_ec >> 16u) - 40),                               \
                     float(int(_oc >> 16u) - 40));                              \
        SCALE = unpackHalf2x16(WBUF[(BLK_OFF) + 6u] >> 16u).x;                  \
    }
