// Shared helpers for 8-bit QSA KV cache (TF_VK_KV8=1|v) and quality-fix variants via specialization constant KV8_CFG.
//
// Default format (KV8_CFG == 0): symmetric INT8, group size 32, FP16 amax scales (272 B/head = 68 u32 = 17 uvec4).
//   - Bytes   0..255 (uint words  0..63, uvec4  0..15): 256 x signed int8 in [-127, 127], natural dim order 0..255
//   - Bytes 256..271 (uint words 64..67, uvec4 16):     8 x IEEE-754 fp16 amax scales packed as 4 x packHalf2x16
//
// Quality-fix variants (all OFF when KV8_CFG == 0, dead-code-eliminated at pipeline compile time):
//   - Bit 0 (KV8_FLAG_K_BF16): K stored at exact BF16 (512 B/head = 128 u32 = 32 uvec4), V at INT8 g=32 (TF_VK_KV8=v).
//   - Bit 1 (KV8_FLAG_K_ROT):  Post-RoPE orthogonal FWHT-256 on Q & K in qsa_prep (0 extra KV bytes, 0 extra attn ALU).
//   - Bit 2 (KV8_FLAG_K_G8):   Fine-grained per-8-dim K scales (320 B/head = 80 u32 = 20 uvec4: 64 int8x4 + 16 fp16x2).
//   - Bits 8..15  (SINK_N):    Keep first SINK_N positions (0..255) in exact BF16 at offset 0 of KC/VC.
//   - Bits 16..23 (RECENT_W/4):Keep most recent RECENT_W positions in exact BF16 via power-of-2 ring at slots SINK_N..
//   - Bits 24..27 (RING_POW):  Ring capacity RING_W = (RING_POW == 0) ? 0 : (1 << RING_POW) (0 or 16..1024).
//
// Buffer layout when FP_SLOTS = SINK_N + RING_W > 0:
//   - Quantized buffer (KC when !K_BF16; VC always):
//       [0 .. FP_SLOTS*nkv*128 - 1]     : exact BF16 prefix (128 u32 = 256 bf16 per head, 2 bf16 per u32)
//       [FP_SLOTS*nkv*128 .. end]       : quantized KV8 array [MAX_CTX, nkv, STRIDE_U32]
//   - K buffer when K_BF16 is set:
//       [0 .. MAX_CTX*nkv*128 - 1]      : exact BF16 for every position (no extra prefix needed).

layout(constant_id = 0) const uint KV8_CFG = 0u;

const uint KV8_FLAG_K_BF16   = 1u;
const uint KV8_FLAG_K_ROT    = 2u;
const uint KV8_FLAG_K_G8     = 4u;

const uint KV8_FP_STRIDE_U32 = 128u;
const uint KV8_FP_STRIDE_V4  = 32u;
const uint KV8_STRIDE_U32    = 68u;
const uint KV8_STRIDE_V4     = 17u;
const uint KV8_G8_STRIDE_U32 = 80u;
const uint KV8_G8_STRIDE_V4  = 20u;
const uint KV8_V_STRIDE_U32  = 68u;
const uint KV8_V_STRIDE_V4   = 17u;

// Wrap SpecId 0 read in a helper function so glslang emits normal SSA over OpSpecConstant
// (avoiding glslang/spirv-opt's buggy OpSpecConstantOp Select) while Vulkan drivers still
// constant-fold every branch on SpecId 0 at pipeline compile time.
uint kv8_cfg_u32() { return KV8_CFG; }

#define KV8_K_BF16        ((kv8_cfg_u32() & KV8_FLAG_K_BF16) != 0u)
#define KV8_K_ROT         (!KV8_K_BF16 && ((kv8_cfg_u32() & KV8_FLAG_K_ROT) != 0u))
#define KV8_K_G8          (!KV8_K_BF16 && ((kv8_cfg_u32() & KV8_FLAG_K_G8) != 0u))
#define KV8_SINK_N        ((kv8_cfg_u32() >> 8u) & 0xffu)
#define KV8_RECENT_W      (((kv8_cfg_u32() >> 16u) & 0xffu) << 2u)
#define KV8_RING_POW      ((kv8_cfg_u32() >> 24u) & 0xfu)
#define KV8_RING_W        ((KV8_RING_POW == 0u) ? 0u : (1u << KV8_RING_POW))
#define KV8_RING_MSK      ((KV8_RING_W > 0u) ? (KV8_RING_W - 1u) : 0u)
#define KV8_FP_SLOTS      (KV8_SINK_N + KV8_RING_W)
#define KV8_HAS_FP        (KV8_FP_SLOTS > 0u)
#define KV8_K_STRIDE_U32  (KV8_K_BF16 ? KV8_FP_STRIDE_U32 : (KV8_K_G8 ? KV8_G8_STRIDE_U32 : KV8_STRIDE_U32))
#define KV8_K_STRIDE_V4   (KV8_K_BF16 ? KV8_FP_STRIDE_V4  : (KV8_K_G8 ? KV8_G8_STRIDE_V4  : KV8_STRIDE_V4))

const float KV8_INV_127      = 1.0 / 127.0;

uint kv8_fp_rec_start(uint ntok_all) {
    if (KV8_RECENT_W == 0u) return 0xffffffffu;
    return (ntok_all > KV8_RECENT_W) ? (ntok_all - KV8_RECENT_W) : 0u;
}

bool kv8_pos_is_fp(uint pos, uint fp_rec_start) {
    return (pos < KV8_SINK_N) || (pos >= fp_rec_start);
}

uint kv8_fp_slot(uint pos) {
    return (pos < KV8_SINK_N) ? pos : (KV8_SINK_N + (pos & KV8_RING_MSK));
}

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

// Exact 0-ULP IEEE-754 RNE computation of (h == 0) ? 0.0 : (127.0 / kv8_f16_pos_to_f32(h))
// in pure 32-bit integer arithmetic.
float kv8_inv_scale(uint h) {
    if (h == 0u) return 0.0;
    uint e = (h >> 10u) & 0x1fu;            // 1..30 (normal positive FP16)
    uint M = 1024u + (h & 0x3ffu);          // 1024..2047 (11-bit significand)
    uint hi_shift = (M <= 2032u) ? 3u : 4u; // total shift = 24 + hi_shift in {27, 28}
    uint num = 127u << 24u;                 // 2,130,706,432 < 2^31
    uint q0 = num / M;
    uint r0 = num - q0 * M;
    uint r1 = r0 << hi_shift;
    uint q1 = r1 / M;
    uint rem = r1 - q1 * M;
    uint sig = (q0 << hi_shift) + q1;
    uint twice_rem = rem << 1u;
    if (twice_rem > M || (twice_rem == M && (sig & 1u) != 0u)) {
        sig += 1u;
    }
    uint exp_f32 = (151u - hi_shift) - e;
    return uintBitsToFloat((exp_f32 << 23u) | (sig & 0x7fffffu));
}

// Bit-exact symmetric INT8 quantization with NoContraction (precise) and IEEE-754 RNE (roundEven).
int kv8_quant_i8(float x, float inv) {
    precise float scaled = x * inv;
    if (isnan(scaled)) return 0;
    return int(roundEven(clamp(scaled, -127.0, 127.0)));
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

// Bit-exact unpack of 2 BF16 values from a packed uint32 (low 16 = even dim, high 16 = odd dim).
vec2 kv8_unpack_bf16x2(uint w) {
    return vec2(
        uintBitsToFloat(w << 16u),
        uintBitsToFloat(w & 0xffff0000u)
    );
}

// Pack 2 consecutive lanes' BF16 values (lanes 2g, 2g+1) into one uint32 at lane 2g.
uint kv8_pack2_bf16_lane(float x, uint t) {
    uint h0 = uint(to_bf16(x));
    uint h1 = subgroupShuffleXor(h0, 1u);
    return h0 | (h1 << 16u);
}

// Pack 4 consecutive lanes' signed int8 values (lanes 4g..4g+3) into one uint32 at lane 4g.
uint kv8_pack4_i8(int q, uint t) {
    uint b0 = uint(q) & 0xffu;
    uint b1 = subgroupShuffleXor(b0, 1u);
    uint lo = ((t & 1u) == 0u) ? (b0 | (b1 << 8u)) : 0u;
    uint hi = subgroupShuffleXor(lo, 2u);
    return lo | (hi << 16u);
}

// Exact 32-lane max across lanes 0..31 and independently across lanes 32..63.
vec4 kv8_max32_v4(vec4 mx) {
    mx = max(mx, subgroupShuffleXor(mx, 16u));
    mx = max(mx, subgroupShuffleXor(mx, 8u));
    mx = max(mx, subgroupShuffleXor(mx, 4u));
    mx = max(mx, subgroupShuffleXor(mx, 2u));
    mx = max(mx, subgroupShuffleXor(mx, 1u));
    return mx;
}

// Exact 8-lane max across every group of 8 consecutive lanes (0..7, 8..15, ..., 56..63).
vec4 kv8_max8_v4(vec4 mx) {
    mx = max(mx, subgroupShuffleXor(mx, 4u));
    mx = max(mx, subgroupShuffleXor(mx, 2u));
    mx = max(mx, subgroupShuffleXor(mx, 1u));
    return mx;
}
