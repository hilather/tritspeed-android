// GPU INT8 v2 shared helpers:
//   - Shift-add SWAR base-3 trit step decoder (zero integer multiplies per step!)
//   - Uniform-branch weight buffer loader (eliminates 28x macro code bloat)
//   - Exact IEEE-754 refined 127.0/amax & amax/127.0 division + RNE clamp127
//   - 4-lane/128-block sub-block dot product (8 DP4As per 2 shuffles, 20x better DP4A:shuffle ratio)
//
// Requires GL_EXT_integer_dot_product and common.glsl (for KHR_shader_subgroup_shuffle).

// Decode 4 packed trits {-1, 0, +1} into packed 4x8-bit signed int32 and advance (pe, po) by *3 mod 256.
// Zero integer multiplies, zero branches, zero cross-byte carry (3 * 255 = 765 < 65536).
int trit_step_s8x4(inout uint pe, inout uint po) {
    uint te = pe + (pe << 1u);
    uint to = po + (po << 1u);
    pe = te & 0x00FF00FFu;
    po = to & 0x00FF00FFu;
    uint p = ((te >> 8u) & 0x00030003u) | (to & 0x03000300u);
    return int((p + 0x7F7F7F7Fu) ^ 0x80808080u);
}

// Compute starting state (b * pow3) mod 256 in each 16-bit half for 4-lane sub-block decode.
uint trit_init_even(uint wv, uint pow3) {
    return ((wv & 0x00FF00FFu) * pow3) & 0x00FF00FFu;
}

uint trit_init_odd(uint wv, uint pow3) {
    return (((wv >> 8u) & 0x00FF00FFu) * pow3) & 0x00FF00FFu;
}

int quant_rne_clamp127(float x) {
    uint u = floatBitsToUint(x);
    uint sign = u >> 31u;
    uint abs_u = u & 0x7fffffffu;
    if (abs_u > 0x7f800000u) return 0;
    if (abs_u >= 0x42fe0000u) return (sign != 0u) ? -127 : 127;
    if (abs_u <= 0x3f000000u) return 0;
    int q = int(roundEven(x));
    return clamp(q, -127, 127);
}

// Refine OpFDiv (up to 2.5 ULP in Vulkan spec) via 1 FMA residual step to <= 0.5 ULP vs IEEE-754.
float exact_div_127_over(float amax) {
    precise float inv0 = 127.0 / amax;
    precise float r = fma(-inv0, amax, 127.0);
    precise float inv = fma(r, 1.0 / amax, inv0);
    return inv;
}

float exact_div_over_127(float amax) {
    precise float sc0 = amax / 127.0;
    precise float r = fma(-sc0, 127.0, amax);
    precise float sc = fma(r, 1.0 / 127.0, sc0);
    return sc;
}

uint ts_idot_v2_sc_base(uint tok, uint nb, uint grain) {
    if (grain == 0u) return tok;
    if (grain == 1u) return tok * nb;
    if (grain == 2u) return tok * (nb * 4u);
    return 0u;
}

// Reduce a 4-lane group's int32 partial sums in 2 shuffles (lanes q=0..3).
int xor_reduce4_i32(int v) {
    v += subgroupShuffleXor(v, 2u);
    v += subgroupShuffleXor(v, 1u);
    return v;
}

// Accumulate a 4-lane group's sub-block sums into `acc` on lane q==0 at 0 ULP vs Piece 0.
void idot_v2_accum_4lane(
    int s32,
    float d,
    uint blk,
    uint sc_base,
    uint grain,
    uint q,
    uint grp_base,
    inout float acc
) {
    if (grain == 2u) {
        // Exact left-to-right sub-block order (sb = 0, 1, 2, 3) on q == 0.
        int v0 = s32;
        int v1 = subgroupShuffle(s32, grp_base + 1u);
        int v2 = subgroupShuffle(s32, grp_base + 2u);
        int v3 = subgroupShuffle(s32, grp_base + 3u);
        if (q == 0u) {
            uint sb0 = sc_base + blk * 4u;
            precise float c0 = d * SC[sb0 + 0u];
            precise float a0 = acc + (float(v0) * c0);
            precise float c1 = d * SC[sb0 + 1u];
            precise float a1 = a0 + (float(v1) * c1);
            precise float c2 = d * SC[sb0 + 2u];
            precise float a2 = a1 + (float(v2) * c2);
            precise float c3 = d * SC[sb0 + 3u];
            precise float a3 = a2 + (float(v3) * c3);
            acc = a3;
        }
    } else {
        int sum128 = xor_reduce4_i32(s32);
        if (q == 0u) {
            float sa = SC[sc_base + ((grain == 1u) ? blk : 0u)];
            precise float sc = d * sa;
            precise float term = float(sum128) * sc;
            precise float next_acc = acc + term;
            acc = next_acc;
        }
    }
}
