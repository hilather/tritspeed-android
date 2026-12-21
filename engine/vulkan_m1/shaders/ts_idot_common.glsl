// Shared hardware-accelerated packed 4x8-bit signed integer dot product helpers
// (VK_KHR_shader_integer_dot_product / dotPacked4x8EXT on Adreno 840).
//
// Two specialized high-throughput layouts:
//  1) 4 lanes per 128-weight block (answering M2): zero branch divergence, 3 weight loads/lane,
//     2 XOR shuffles (16 output columns/rows per 64-lane wave -> 8x more parallelism than 32-lane).
//  2) 1 lane per output row + SLM (reading MB): 7 unique weight word loads per 128-trit block,
//     ZERO subgroup shuffles, 100% lane utilization (64 or 128 output cols per 64-lane wave).
//
// Activation grain is a SPIR-V specialization constant (constant_id = 0) so the Adreno compiler
// dead-code-eliminates all unused grain branches out of the inner K-loop.
layout(constant_id = 0) const uint GRAIN = 1u; // 0=per_token, 1=per_128, 2=per_32, 3=per_expert_call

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

// Decode 4 trits {-1, 0, +1} into packed 4x8-bit signed two's complement int32 (exact SWAR).
int lane_trits_s8x4(uint wv, LaneMap m) {
    uint pe = ((wv & m.emask) * m.mpk) & 0x00FF00FFu;
    uint po = (((wv >> 8u) & m.emask) * m.mpk) & 0x00FF00FFu;
    uint e = ((pe + (pe << 1u)) >> 8u) & 0x00030003u;
    uint o = ((po + (po << 1u)) >> 8u) & 0x00030003u;
    uint p = e | (o << 8u);
    return int((p + 0x7F7F7F7Fu) ^ 0x80808080u);
}

// Iterative base-3 trit step (zero multipliers, pure add+shift+mask):
// Given e = (b0 | (b2 << 16)) * 3^n mod 256 and o = (b1 | (b3 << 16)) * 3^n mod 256,
// extracts the 4 signed int8 trits at position n and advances (e, o) to n + 1.
int ts_step_trit(inout uint e, inout uint o) {
    uint e3 = e + (e << 1u);
    uint o3 = o + (o << 1u);
    uint te = (e3 >> 8u) & 0x00030003u;
    uint to = (o3 >> 8u) & 0x00030003u;
    e = e3 & 0x00FF00FFu;
    o = o3 & 0x00FF00FFu;
    uint p = te | (to << 8u);
    return int((p + 0x7F7F7F7Fu) ^ 0x80808080u);
}

int xor_reduce4_i32(int v) {
    v += subgroupShuffleXor(v, 2u);
    v += subgroupShuffleXor(v, 1u);
    return v;
}

uint ts_idot_sc_base(uint tok, uint nb) {
    if (GRAIN == 0u) return tok;
    if (GRAIN == 1u) return tok * nb;
    if (GRAIN == 2u) return tok * (nb * 4u);
    return 0u;
}

int ts_quant_rne_clamp127(float x) {
    uint u = floatBitsToUint(x);
    uint sign = u >> 31u;
    uint abs_u = u & 0x7fffffffu;
    if (abs_u > 0x7f800000u) return 0;
    if (abs_u >= 0x42fe0000u) return (sign != 0u) ? -127 : 127;
    if (abs_u <= 0x3f000000u) return 0;
    int q = int(roundEven(x));
    return clamp(q, -127, 127);
}

#define TS_LOAD_W(BUF, IDX) ((BUF == 0u) ? W0[IDX] : (BUF == 1u) ? W1[IDX] : (BUF == 2u) ? W2[IDX] : W3[IDX])

// Strict non-contracted FP32 scale-accumulate (0 ULP vs Piece 0).
void ts_scale_acc(inout float acc, int sum_i32, float d, float sa) {
    precise float sc = d * sa;
    precise float term = float(sum_i32) * sc;
    precise float next_acc = acc + term;
    acc = next_acc;
}
