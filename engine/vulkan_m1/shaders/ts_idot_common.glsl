// Shared hardware-accelerated packed 4x8-bit signed integer dot product helpers
// (VK_KHR_shader_integer_dot_product / dotPacked4x8EXT on Adreno 840).
// Decodes 4 trits {-1, 0, +1} per 32-bit lane directly into a packed int8x4 word in pure SWAR,
// runs dotPacked4x8EXT against packed int8x4 quantized activations, reduces in exact int32,
// and performs strict non-contracted (precise / NoContraction) FP32 scale-accumulate matching Piece 0 at 0 ULP.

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

// Decode lane's 4 trits in {-1, 0, +1} directly into packed 4x8-bit signed two's complement int32:
//   d in {0, 1, 2} -> ((d + 0x7F) ^ 0x80) in {0xFF (-1), 0x00 (0), 0x01 (+1)}, zero cross-byte carry.
int lane_trits_s8x4(uint wv, LaneMap m) {
    uint pe = ((wv & m.emask) * m.mpk) & 0x00FF00FFu;
    uint po = (((wv >> 8u) & m.emask) * m.mpk) & 0x00FF00FFu;
    uint e = ((pe + (pe << 1u)) >> 8u) & 0x00030003u;
    uint o = ((po + (po << 1u)) >> 8u) & 0x00030003u;
    uint p = e | (o << 8u);
    return int((p + 0x7F7F7F7Fu) ^ 0x80808080u);
}

int xor_reduce32_i32(int v) {
    v += subgroupShuffleXor(v, 16u);
    v += subgroupShuffleXor(v, 8u);
    v += subgroupShuffleXor(v, 4u);
    v += subgroupShuffleXor(v, 2u);
    v += subgroupShuffleXor(v, 1u);
    return v;
}

int xor_reduce8_i32(int v) {
    v += subgroupShuffleXor(v, 4u);
    v += subgroupShuffleXor(v, 2u);
    v += subgroupShuffleXor(v, 1u);
    return v;
}

uint ts_idot_sc_base(uint tok, uint nb, uint grain) {
    if (grain == 0u) return tok;
    if (grain == 1u) return tok * nb;
    if (grain == 2u) return tok * (nb * 4u);
    return 0u;
}

#define TS_LOAD_W(BUF, IDX) ((BUF == 0u) ? W0[IDX] : (BUF == 1u) ? W1[IDX] : (BUF == 2u) ? W2[IDX] : W3[IDX])

// Accumulate one 128-weight plane into a precise FP32 accumulator on lane == 0 (0 ULP vs Piece 0).
void ts_idot_accum_plane(
    int w4,
    int x4,
    float d,
    uint blk,
    uint sc_base,
    uint grain,
    uint lane,
    uint sb_base,
    inout float acc
) {
    int p4 = dotPacked4x8EXT(w4, x4);
    if (grain == 2u) {
        int s32_lane = xor_reduce8_i32(p4);
        for (uint sb = 0u; sb < 4u; ++sb) {
            int s32 = subgroupShuffle(s32_lane, sb_base + sb * 8u);
            if (lane == 0u) {
                precise float sc = d * SC[sc_base + blk * 4u + sb];
                precise float term = float(s32) * sc;
                precise float next_acc = acc + term;
                acc = next_acc;
            }
        }
    } else {
        int sum128 = xor_reduce32_i32(p4);
        if (lane == 0u) {
            float sa = SC[sc_base + ((grain == 1u) ? blk : 0u)];
            precise float sc = d * sa;
            precise float term = float(sum128) * sc;
            precise float next_acc = acc + term;
            acc = next_acc;
        }
    }
}
