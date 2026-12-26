// Shared helpers for 8-bit QSA KV cache (TF_VK_KV8=1): symmetric INT8, group size 32, FP16 amax scales.
//
// Per (pos, kvh) record layout (HD = 256, 8 groups of 32 dims):
//   - Bytes   0..255 (uint words  0..63, uvec4  0..15): 256 x signed int8 in [-127, 127], natural dim order 0..255
//   - Bytes 256..271 (uint words 64..67, uvec4 16):     8 x IEEE-754 fp16 amax scales packed as 4 x packHalf2x16
//   - Total: 272 bytes = 68 uint32 = 17 uvec4 per (pos, kvh), 16-byte aligned.
//
// Storing s = fp16(amax) instead of fp16(amax/127) avoids FP16 subnormal flush on mobile GPUs down to amax = 2^-14
// (127x better dynamic range for quiet blocks), while folding 1/127 into pc.scale (K) and epilogue l*127 (V) adds
// zero extra multiplies to the attention inner loop. Every stored half is guaranteed 0x0000 or normal [0x0400..0x7bff],
// so hardware unpackHalf2x16() is 100% bit-exact across Adreno, NVIDIA, and CPU references.

const uint KV8_STRIDE_U32 = 68u;
const uint KV8_STRIDE_V4  = 17u;
const float KV8_INV_127   = 1.0 / 127.0;

// Pure-integer IEEE-754 RNE conversion for non-negative amax -> FP16 (no subnormals, clamps to 65504.0).
uint kv8_f32_to_f16_pos(float x) {
    if (!(x >= 6.103515625e-5)) return 0u; // < 2^-14 or NaN -> 0
    if (x >= 65504.0) return 0x7bffu;
    uint u = floatBitsToUint(x);
    uint exp = ((u >> 23u) & 0xffu) - 112u; // exp in [1..30]
    uint mant = u & 0x7fffffu;
    uint r = mant + 0xfffu + ((mant >> 13u) & 1u);
    if ((r & 0x800000u) != 0u) {
        r = 0u;
        exp += 1u;
        if (exp >= 31u) return 0x7bffu;
    }
    return (exp << 10u) | (r >> 13u);
}

// Exact bit-identical FP32 decode for a normal non-negative FP16 (or 0x0000).
float kv8_f16_pos_to_f32(uint h) {
    if (h == 0u) return 0.0;
    return uintBitsToFloat(((h & 0x7fffu) + (112u << 10u)) << 13u);
}

// Bit-exact unpack of 4 signed int8s from a packed uint32 into float4 (exact integer conversion, 0 ULP).
vec4 kv8_unpack_i8x4(uint w) {
    int iw = int(w);
    return vec4(
        float(bitfieldExtract(iw,  0, 8)),
        float(bitfieldExtract(iw,  8, 8)),
        float(bitfieldExtract(iw, 16, 8)),
        float(bitfieldExtract(iw, 24, 8))
    );
}

// Pack 4 consecutive lanes' signed int8 values (lanes 4g..4g+3) into one uint32 at lane 4g.
// Uses only XOR masks 1 and 2, safe on any subgroup size >= 4.
uint kv8_pack4_i8(int q, uint t) {
    uint b0 = uint(q) & 0xffu;
    uint b1 = subgroupShuffleXor(b0, 1u);
    uint lo = ((t & 1u) == 0u) ? (b0 | (b1 << 8u)) : 0u;
    uint hi = subgroupShuffleXor(lo, 2u);
    return lo | (hi << 16u);
}

// Exact 32-lane max across lanes 0..31 and independently across lanes 32..63.
// Uses only XOR masks 16..1: zero shared memory and zero barriers on both 32-lane and 64-lane GPUs.
vec4 kv8_max32_v4(vec4 mx) {
    mx = max(mx, subgroupShuffleXor(mx, 16u));
    mx = max(mx, subgroupShuffleXor(mx, 8u));
    mx = max(mx, subgroupShuffleXor(mx, 4u));
    mx = max(mx, subgroupShuffleXor(mx, 2u));
    mx = max(mx, subgroupShuffleXor(mx, 1u));
    return mx;
}
