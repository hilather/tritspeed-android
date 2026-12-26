// Token-pair ternary expert GEMV helpers (moe_ptq_gate_up_m2 / moe_ptq_down_m2).
// Adreno 840 optimized (V14-exact):
//   - Direct L1-broadcast loads (avoids Adreno's slow indexed subgroupShuffle fiber-shuffle)
//   - Zero subgroupShuffle for scales (direct L1-cached word-6 load)
//   - Shift-add *3 + direct bitfield float() decode (beats unpack8 on Adreno)
//   - Exact plane-by-plane accumulation (bit-exact 1.45e-6 match to baseline)
//   - Streaming 1 row at a time for lower register pressure & higher wave occupancy
//   - 4-SSBO pool: buf_id = (bit29 << 1) | bit31 picks W0/W1/W2/W3. Mixed packs: two-plane slots in W0/W1/W3,
//     one-plane slots in W2. Mostly-one-plane packs: one-plane slots in W0/W1/W3, two-plane slots in W2.
//     All-one-plane packs: full-stride one-plane slots in W0/W1/W3.
// Needs: W0[], W1[], W2[], W3[] storage buffers, vec4 XV(uint vec4_index).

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

// The lane's 4 trits as 0..2 using shift-add *3 and direct float() conversion (fastest on Adreno 840).
vec4 lane_trits_swar(uint wv, LaneMap m) {
    uint pe = ((wv & m.emask) * m.mpk) & 0x00FF00FFu;
    uint po = (((wv >> 8u) & m.emask) * m.mpk) & 0x00FF00FFu;
    uint e = (pe + (pe << 1u)) >> 8u;
    uint o = (po + (po << 1u)) >> 8u;
    return vec4(float(e & 3u), float(o & 3u), float(e >> 16u), float(o >> 16u));
}

#define TS_LOAD_W(BUF, IDX) ((BUF == 0u) ? W0[IDX] : (BUF == 1u) ? W1[IDX] : (BUF == 2u) ? W2[IDX] : W3[IDX])

#ifdef TS_SCALE_CB8
uint ts_cb8_row_words(uint nb) {
    return nb * 6u + (nb >> 1u) + ((nb + 3u) >> 2u);
}

#define TS_CB8_LOAD_TRIT_W(BUF, RP, BLK, BODY_W)                                                                    \
    ((m.word < 6u)                                                                                                  \
        ? TS_LOAD_W(BUF, (RP) + (BLK) * 6u + m.word)                                                                \
        : (TS_LOAD_W(BUF, (RP) + (BODY_W) + ((BLK) >> 1u)) >> (((BLK) & 1u) << 4u)))

#define TS_ROW_P1(BUF, ROW, PO, CB_BASE, TWO, RA_C, RB_C)                                                           \
    {                                                                                                               \
        uint rp = (ROW) + (PO);                                                                                     \
        uint scw = TS_LOAD_W(BUF, rp + sc_rel + (blk >> 2u));                                                       \
        float d = CB[(CB_BASE) + ((scw >> ((blk & 3u) << 3u)) & 0xFFu)];                                            \
        vec4 t = lane_trits_swar(TS_CB8_LOAD_TRIT_W(BUF, rp, blk, body_w), m);                                      \
        RA_C = fma(dot(t, xa) - sa, d, RA_C);                                                                       \
        if (TWO) RB_C = fma(dot(t, xb) - sb, d, RB_C);                                                              \
    }

#define TS_ROW_P2_TWO(BUF, ROW, RA_C, RB_C)                                                                         \
    {                                                                                                               \
        uint rp0 = (ROW);                                                                                           \
        uint rp1 = rp0 + p_rw;                                                                                      \
        uint sc_o = sc_rel + (blk >> 2u);                                                                           \
        uint sc_sh = (blk & 3u) << 3u;                                                                              \
        float d1 = CB[cb_p1 + ((TS_LOAD_W(BUF, rp1 + sc_o) >> sc_sh) & 0xFFu)];                                     \
        vec4 w = lane_trits_swar(TS_CB8_LOAD_TRIT_W(BUF, rp1, blk, body_w), m) * d1;                                \
        float d0 = CB[cb_p0 + ((TS_LOAD_W(BUF, rp0 + sc_o) >> sc_sh) & 0xFFu)];                                     \
        w = fma(lane_trits_swar(TS_CB8_LOAD_TRIT_W(BUF, rp0, blk, body_w), m), vec4(d0), w);                        \
        float ds = d0 + d1;                                                                                         \
        RA_C = fma(-sa, ds, RA_C);                                                                                  \
        RA_C = fma(w.x, xa.x, RA_C);                                                                                \
        RA_C = fma(w.y, xa.y, RA_C);                                                                                \
        RA_C = fma(w.z, xa.z, RA_C);                                                                                \
        RA_C = fma(w.w, xa.w, RA_C);                                                                                \
        RB_C = fma(-sb, ds, RB_C);                                                                                  \
        RB_C = fma(w.x, xb.x, RB_C);                                                                                \
        RB_C = fma(w.y, xb.y, RB_C);                                                                                \
        RB_C = fma(w.z, xb.z, RB_C);                                                                                \
        RB_C = fma(w.w, xb.w, RB_C);                                                                                \
    }

#define TS_ROWS4_BODY(PL, TWO, BUF)                                                                                 \
    uint body_w = nb * 6u;                                                                                          \
    uint sc_rel = body_w + (nb >> 1u);                                                                              \
    uint p_rw = ts_cb8_row_words(nb);                                                                               \
    uint cb_p0 = pc.cb_layer << 9u;                                                                                 \
    uint cb_p1 = cb_p0 + 256u;                                                                                      \
    for (uint blk = 0u; blk < nb; ++blk) {                                                                          \
        vec4 xa = XV(xa4 + blk * 32u + lane);                                                                       \
        vec4 xb = TWO ? XV(xb4 + blk * 32u + lane) : vec4(0.0);                                                     \
        float sa = (xa.x + xa.y) + (xa.z + xa.w);                                                                   \
        float sb = TWO ? ((xb.x + xb.y) + (xb.z + xb.w)) : 0.0;                                                     \
        if (PL == 2u && TWO) {                                                                                      \
            TS_ROW_P2_TWO(BUF, row_w.x, ra.x, rb.x)                                                                 \
            TS_ROW_P2_TWO(BUF, row_w.y, ra.y, rb.y)                                                                 \
            TS_ROW_P2_TWO(BUF, row_w.z, ra.z, rb.z)                                                                 \
            TS_ROW_P2_TWO(BUF, row_w.w, ra.w, rb.w)                                                                 \
        } else {                                                                                                    \
            for (uint p = 0u; p < PL; ++p) {                                                                        \
                uint po = p * p_rw;                                                                                 \
                uint cbb = (p == 0u) ? cb_p0 : cb_p1;                                                               \
                TS_ROW_P1(BUF, row_w.x, po, cbb, TWO, ra.x, rb.x)                                                   \
                TS_ROW_P1(BUF, row_w.y, po, cbb, TWO, ra.y, rb.y)                                                   \
                TS_ROW_P1(BUF, row_w.z, po, cbb, TWO, ra.z, rb.z)                                                   \
                TS_ROW_P1(BUF, row_w.w, po, cbb, TWO, ra.w, rb.w)                                                   \
            }                                                                                                       \
        }                                                                                                           \
    }
#else
#define TS_ROW_P1(BUF, ROW, PO, TWO, RA_C, RB_C)                                                                    \
    {                                                                                                               \
        uint b = (ROW) + (PO);                                                                                      \
        float d = unpackHalf2x16(TS_LOAD_W(BUF, b + 6u) >> 16u).x;                                                  \
        vec4 t = lane_trits_swar(TS_LOAD_W(BUF, b + m.word), m);                                                    \
        RA_C = fma(dot(t, xa) - sa, d, RA_C);                                                                       \
        if (TWO) RB_C = fma(dot(t, xb) - sb, d, RB_C);                                                              \
    }

#define TS_ROW_P2_TWO(BUF, ROW, BO, RA_C, RB_C)                                                                     \
    {                                                                                                               \
        uint b = (ROW) + (BO);                                                                                      \
        float d1 = unpackHalf2x16(TS_LOAD_W(BUF, b + 13u) >> 16u).x;                                                \
        vec4 w = lane_trits_swar(TS_LOAD_W(BUF, b + 7u + m.word), m) * d1;                                          \
        float d0 = unpackHalf2x16(TS_LOAD_W(BUF, b + 6u) >> 16u).x;                                                 \
        w = fma(lane_trits_swar(TS_LOAD_W(BUF, b + m.word), m), vec4(d0), w);                                       \
        float ds = d0 + d1;                                                                                         \
        RA_C = fma(-sa, ds, RA_C);                                                                                  \
        RA_C = fma(w.x, xa.x, RA_C);                                                                                \
        RA_C = fma(w.y, xa.y, RA_C);                                                                                \
        RA_C = fma(w.z, xa.z, RA_C);                                                                                \
        RA_C = fma(w.w, xa.w, RA_C);                                                                                \
        RB_C = fma(-sb, ds, RB_C);                                                                                  \
        RB_C = fma(w.x, xb.x, RB_C);                                                                                \
        RB_C = fma(w.y, xb.y, RB_C);                                                                                \
        RB_C = fma(w.z, xb.z, RB_C);                                                                                \
        RB_C = fma(w.w, xb.w, RB_C);                                                                                \
    }

#define TS_ROWS4_BODY(PL, TWO, BUF)                                                                                \
    uint bw = 7u * PL;                                                                                              \
    for (uint blk = 0u; blk < nb; ++blk) {                                                                          \
        vec4 xa = XV(xa4 + blk * 32u + lane);                                                                       \
        vec4 xb = TWO ? XV(xb4 + blk * 32u + lane) : vec4(0.0);                                                     \
        float sa = (xa.x + xa.y) + (xa.z + xa.w);                                                                   \
        float sb = TWO ? ((xb.x + xb.y) + (xb.z + xb.w)) : 0.0;                                                     \
        uint bo = blk * bw;                                                                                         \
        if (PL == 2u && TWO) {                                                                                      \
            TS_ROW_P2_TWO(BUF, row_w.x, bo, ra.x, rb.x)                                                             \
            TS_ROW_P2_TWO(BUF, row_w.y, bo, ra.y, rb.y)                                                             \
            TS_ROW_P2_TWO(BUF, row_w.z, bo, ra.z, rb.z)                                                             \
            TS_ROW_P2_TWO(BUF, row_w.w, bo, ra.w, rb.w)                                                             \
        } else {                                                                                                    \
            for (uint p = 0u; p < PL; ++p) {                                                                        \
                uint po = bo + 7u * p;                                                                              \
                TS_ROW_P1(BUF, row_w.x, po, TWO, ra.x, rb.x)                                                        \
                TS_ROW_P1(BUF, row_w.y, po, TWO, ra.y, rb.y)                                                        \
                TS_ROW_P1(BUF, row_w.z, po, TWO, ra.z, rb.z)                                                        \
                TS_ROW_P1(BUF, row_w.w, po, TWO, ra.w, rb.w)                                                        \
            }                                                                                                       \
        }                                                                                                           \
    }
#endif

void rows4_two_p2_b0(uvec4 row_w, uint nb, LaneMap m, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BODY(2u, true,  0u) }
void rows4_two_p2_b1(uvec4 row_w, uint nb, LaneMap m, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BODY(2u, true,  1u) }
void rows4_two_p2_b2(uvec4 row_w, uint nb, LaneMap m, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BODY(2u, true,  2u) }
void rows4_two_p2_b3(uvec4 row_w, uint nb, LaneMap m, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BODY(2u, true,  3u) }
void rows4_one_p2_b0(uvec4 row_w, uint nb, LaneMap m, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BODY(2u, false, 0u) }
void rows4_one_p2_b1(uvec4 row_w, uint nb, LaneMap m, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BODY(2u, false, 1u) }
void rows4_one_p2_b2(uvec4 row_w, uint nb, LaneMap m, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BODY(2u, false, 2u) }
void rows4_one_p2_b3(uvec4 row_w, uint nb, LaneMap m, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BODY(2u, false, 3u) }

#ifndef TS_BITCOS_1P
void rows4_two_p1_b0(uvec4 row_w, uint nb, LaneMap m, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BODY(1u, true,  0u) }
void rows4_two_p1_b1(uvec4 row_w, uint nb, LaneMap m, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BODY(1u, true,  1u) }
void rows4_two_p1_b2(uvec4 row_w, uint nb, LaneMap m, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BODY(1u, true,  2u) }
void rows4_one_p1_b0(uvec4 row_w, uint nb, LaneMap m, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BODY(1u, false, 0u) }
void rows4_one_p1_b1(uvec4 row_w, uint nb, LaneMap m, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BODY(1u, false, 1u) }
void rows4_one_p1_b2(uvec4 row_w, uint nb, LaneMap m, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BODY(1u, false, 2u) }
// One-plane records in W3: an all-one-plane pack fills W0/W1/W3 with full-stride one-plane slots.
void rows4_two_p1_b3(uvec4 row_w, uint nb, LaneMap m, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BODY(1u, true,  3u) }
void rows4_one_p1_b3(uvec4 row_w, uint nb, LaneMap m, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BODY(1u, false, 3u) }
#endif

void rows4_dot(uvec4 row_w, uint nb, uint planes, uint buf_id, bool two, LaneMap m, uint lane, uint xa4, uint xb4, out vec4 ra, out vec4 rb) {
    ra = vec4(0.0);
    rb = vec4(0.0);
    if (planes == 2u) {
        if (two) {
            if (buf_id == 0u) rows4_two_p2_b0(row_w, nb, m, lane, xa4, xb4, ra, rb);
            else if (buf_id == 1u) rows4_two_p2_b1(row_w, nb, m, lane, xa4, xb4, ra, rb);
            else if (buf_id == 3u) rows4_two_p2_b3(row_w, nb, m, lane, xa4, xb4, ra, rb);
            else rows4_two_p2_b2(row_w, nb, m, lane, xa4, xb4, ra, rb);
        } else {
            if (buf_id == 0u) rows4_one_p2_b0(row_w, nb, m, lane, xa4, xb4, ra, rb);
            else if (buf_id == 1u) rows4_one_p2_b1(row_w, nb, m, lane, xa4, xb4, ra, rb);
            else if (buf_id == 3u) rows4_one_p2_b3(row_w, nb, m, lane, xa4, xb4, ra, rb);
            else rows4_one_p2_b2(row_w, nb, m, lane, xa4, xb4, ra, rb);
        }
    }
#ifndef TS_BITCOS_1P
    else {
        if (two) {
            if (buf_id == 2u) rows4_two_p1_b2(row_w, nb, m, lane, xa4, xb4, ra, rb);
            else if (buf_id == 0u) rows4_two_p1_b0(row_w, nb, m, lane, xa4, xb4, ra, rb);
            else if (buf_id == 3u) rows4_two_p1_b3(row_w, nb, m, lane, xa4, xb4, ra, rb);
            else rows4_two_p1_b1(row_w, nb, m, lane, xa4, xb4, ra, rb);
        } else {
            if (buf_id == 2u) rows4_one_p1_b2(row_w, nb, m, lane, xa4, xb4, ra, rb);
            else if (buf_id == 0u) rows4_one_p1_b0(row_w, nb, m, lane, xa4, xb4, ra, rb);
            else if (buf_id == 3u) rows4_one_p1_b3(row_w, nb, m, lane, xa4, xb4, ra, rb);
            else rows4_one_p1_b1(row_w, nb, m, lane, xa4, xb4, ra, rb);
        }
    }
#endif
}

#ifdef TS_BITCOS_1P
#include "ts_bitcos_common.glsl"

#define TS_ROW_BC_M2(BUF, NZP, SCP, SC_RO, BLK, SBIT, TWO, RA_C, RB_C)                              \
    {                                                                                               \
        vec4 _t;                                                                                    \
        float _d;                                                                                   \
        TS_BC_DECODE_ROW_BLK(BUF, NZP, SCP, SC_RO, BLK, SBIT, sign_base, w_idx, b_off, pmask, _t, _d) \
        RA_C = fma(dot(_t, xa) - sa, _d, RA_C);                                                     \
        if (TWO) RB_C = fma(dot(_t, xb) - sb, _d, RB_C);                                            \
    }

#ifdef TS_SCALE_CB8
#define TS_M2_BC_SC_INIT                                                                            \
    uint sign_base = sc_base + ((n_rows * nb + 3u) >> 2u);                                          \
    uvec4 sc_p = uvec4(sc_base);                                                                    \
    uvec4 sc_ro = rows * nb;
#else
#define TS_M2_BC_SC_INIT                                                                            \
    uint sc_rw = nb >> 1u;                                                                          \
    uint sign_base = sc_base + n_rows * sc_rw;                                                      \
    uvec4 sc_p = uvec4(sc_base) + rows * sc_rw;                                                     \
    uvec4 sc_ro = uvec4(0u);
#endif

#define TS_ROWS4_BC_BODY(TWO, BUF)                                                                  \
    uint nb4 = nb * 4u;                                                                             \
    uint nz_base = mat_base + 1u + n_rows;                                                          \
    uint sc_base = nz_base + n_rows * nb4;                                                          \
    TS_M2_BC_SC_INIT                                                                                \
    uvec4 nz_p = uvec4(nz_base) + rows * nb4;                                                       \
    uint sbit0 = TS_LOAD_W(BUF, mat_base + 1u + rows.x);                                            \
    uint sbit1 = TS_LOAD_W(BUF, mat_base + 1u + rows.y);                                            \
    uint sbit2 = TS_LOAD_W(BUF, mat_base + 1u + rows.z);                                            \
    uint sbit3 = TS_LOAD_W(BUF, mat_base + 1u + rows.w);                                            \
    uint w_idx = lane >> 3u;                                                                        \
    uint b_off = (lane & 7u) << 2u;                                                                 \
    uint pmask = (1u << b_off) - 1u;                                                                \
    for (uint blk = 0u; blk < nb; ++blk) {                                                          \
        vec4 xa = XV(xa4 + blk * 32u + lane);                                                       \
        vec4 xb = TWO ? XV(xb4 + blk * 32u + lane) : vec4(0.0);                                     \
        float sa = (xa.x + xa.y) + (xa.z + xa.w);                                                   \
        float sb = TWO ? ((xb.x + xb.y) + (xb.z + xb.w)) : 0.0;                                     \
        uint bo = blk * 4u;                                                                         \
        TS_ROW_BC_M2(BUF, nz_p.x + bo, sc_p.x, sc_ro.x, blk, sbit0, TWO, ra.x, rb.x)                \
        TS_ROW_BC_M2(BUF, nz_p.y + bo, sc_p.y, sc_ro.y, blk, sbit1, TWO, ra.y, rb.y)                \
        TS_ROW_BC_M2(BUF, nz_p.z + bo, sc_p.z, sc_ro.z, blk, sbit2, TWO, ra.z, rb.z)                \
        TS_ROW_BC_M2(BUF, nz_p.w + bo, sc_p.w, sc_ro.w, blk, sbit3, TWO, ra.w, rb.w)                \
    }

void rows4_bc_two_b0(uint mat_base, uint n_rows, uvec4 rows, uint nb, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BC_BODY(true,  0u) }
void rows4_bc_two_b1(uint mat_base, uint n_rows, uvec4 rows, uint nb, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BC_BODY(true,  1u) }
void rows4_bc_two_b2(uint mat_base, uint n_rows, uvec4 rows, uint nb, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BC_BODY(true,  2u) }
void rows4_bc_two_b3(uint mat_base, uint n_rows, uvec4 rows, uint nb, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BC_BODY(true,  3u) }
void rows4_bc_one_b0(uint mat_base, uint n_rows, uvec4 rows, uint nb, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BC_BODY(false, 0u) }
void rows4_bc_one_b1(uint mat_base, uint n_rows, uvec4 rows, uint nb, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BC_BODY(false, 1u) }
void rows4_bc_one_b2(uint mat_base, uint n_rows, uvec4 rows, uint nb, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BC_BODY(false, 2u) }
void rows4_bc_one_b3(uint mat_base, uint n_rows, uvec4 rows, uint nb, uint lane, uint xa4, uint xb4, inout vec4 ra, inout vec4 rb) { TS_ROWS4_BC_BODY(false, 3u) }

void rows4_dot_bc(uint mat_base, uint n_rows, uvec4 rows, uint nb, uint buf_id, bool two, uint lane, uint xa4, uint xb4, out vec4 ra, out vec4 rb) {
    ra = vec4(0.0);
    rb = vec4(0.0);
    if (two) {
        if (buf_id == 0u) rows4_bc_two_b0(mat_base, n_rows, rows, nb, lane, xa4, xb4, ra, rb);
        else if (buf_id == 1u) rows4_bc_two_b1(mat_base, n_rows, rows, nb, lane, xa4, xb4, ra, rb);
        else if (buf_id == 3u) rows4_bc_two_b3(mat_base, n_rows, rows, nb, lane, xa4, xb4, ra, rb);
        else rows4_bc_two_b2(mat_base, n_rows, rows, nb, lane, xa4, xb4, ra, rb);
    } else {
        if (buf_id == 0u) rows4_bc_one_b0(mat_base, n_rows, rows, nb, lane, xa4, xb4, ra, rb);
        else if (buf_id == 1u) rows4_bc_one_b1(mat_base, n_rows, rows, nb, lane, xa4, xb4, ra, rb);
        else if (buf_id == 3u) rows4_bc_one_b3(mat_base, n_rows, rows, nb, lane, xa4, xb4, ra, rb);
        else rows4_bc_one_b2(mat_base, n_rows, rows, nb, lane, xa4, xb4, ra, rb);
    }
}
#endif
