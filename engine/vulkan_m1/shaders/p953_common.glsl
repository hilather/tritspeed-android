// Bit-exact 5-bit Packed P953 (9/5/3, 27 levels, g=256 fp16 scale) + 4-plane P2731 helpers.
//
// P953 5-bit format (Adreno 840 winner: 5b_u4_4r_alu, 5.0625 bpw = 1.125x of Q4):
//   Each P953 weight v in {0, +-1..+-9, +-11, +-12, +-14, +-17} is stored as a signed 5-bit
//   two's complement code in [-15, +15], with +17 encoded as +15 and -17 encoded as -15.
//   Every 32 weights pack into 5 uint32 words (160 bits = 20 bytes):
//     word[0..4] bits  0..29 : 6 consecutive weights x 5 bits (weights 6*j + 0..5)
//     word[0..4] bits 30..31 : 2-bit slices of hi10 = q[30] | (q[31] << 5)
//   Per-row memory layout for matrix [N, K] (K % 256 == 0, row_bytes = align16(K/2 + K/8 + K/128)):
//     [0 .. K/2)              W_A : (K/32) uvec4s (word[0..3] per 32-weight chunk)
//     [K/2 .. K/2 + K/8)      W_B : (K/32) uints  (word[4]    per 32-weight chunk)
//     [K/2 + K/8 .. + K/128)  SC  : (K/256) fp16 scales (K/512 uints via unpackHalf2x16)
//   Both W_A (uvec4) and W_B (uint) alias the same readonly SSBO buffer.

// --- 5-bit pure-ALU decode helpers (S26 Adreno 840 winner: 1.00-1.02x vs Q4) ---

uint p953_row_bytes(uint k) {
    uint kb = (k >> 1u) + (k >> 3u) + (k >> 7u);
    return (kb + 15u) & ~15u;
}

float p953_dec5(uint w, int pos) {
    int v = bitfieldExtract(int(w), pos, 5);
    return float((v == 15) ? 17 : ((v == -15) ? -17 : v));
}

// Pure-INT branchless scalar +-17 decode (0-bit identical to p953_dec5 for all 27 P953 levels in [-15, 15]).
// For |v| <= 14: (v * 2185 + 32768) >> 16 == 0 -> v. For +-15: +-1 -> v +- 2 == +-17.
// 3 scalar INT ops (mad.s24 + ashr + shl/add), ZERO OpSelectionMerge branches, ZERO FP32 pipe contention,
// and 1 live decode VGPR (allowing Adreno 840 to interleave INT decode with FP32 FMA at max wave occupancy).
float p953_dec5_imad(uint w, int pos) {
    int v = bitfieldExtract(int(w), pos, 5);
    v += ((v * 2185 + 32768) >> 16) << 1;
    return float(v);
}

// Pure-FP32 branchless +-17 decode (0-bit identical to p953_dec5 for all 27 P953 levels in [-15, 15]).
// For |f| <= 14: |f * 0.067| <= 0.938 < 1 -> trunc == 0 -> f. For +-15: +-1.005 -> trunc == +-1 -> +-17.
float p953_dec5_fp32(uint w, int pos) {
    float f = float(bitfieldExtract(int(w), pos, 5));
    return fma(trunc(f * 0.067), 2.0, f);
}

vec4 p953_dec4_fp32(uint w, int p0, int p1, int p2, int p3) {
    vec4 f = vec4(bitfieldExtract(int(w), p0, 5), bitfieldExtract(int(w), p1, 5),
                  bitfieldExtract(int(w), p2, 5), bitfieldExtract(int(w), p3, 5));
    return fma(trunc(f * 0.067), vec4(2.0), f);
}

vec4 p953_dec4_split_fp32(uint wa, int p0, int p1, uint wb, int p2, int p3) {
    vec4 f = vec4(bitfieldExtract(int(wa), p0, 5), bitfieldExtract(int(wa), p1, 5),
                  bitfieldExtract(int(wb), p2, 5), bitfieldExtract(int(wb), p3, 5));
    return fma(trunc(f * 0.067), vec4(2.0), f);
}

// Branchless pure-integer vector +-17 decode (0-bit identical to p953_dec5 for all 27 P953 levels).
// Emits ZERO OpSelectionMerge branches (unlike scalar ternary) and keeps +-17 fixup on the INT pipe
// (freeing the FP32 FMA pipe on Adreno 840): (+15)^30 = +17, (-15)^30 = -17.
vec4 p953_dec4_i17(uint w, int p0, int p1, int p2, int p3) {
    ivec4 v = ivec4(bitfieldExtract(int(w), p0, 5), bitfieldExtract(int(w), p1, 5),
                    bitfieldExtract(int(w), p2, 5), bitfieldExtract(int(w), p3, 5));
    return vec4(mix(v, v ^ 30, equal(abs(v), ivec4(15))));
}

vec4 p953_dec4_split_i17(uint wa, int p0, int p1, uint wb, int p2, int p3) {
    ivec4 v = ivec4(bitfieldExtract(int(wa), p0, 5), bitfieldExtract(int(wa), p1, 5),
                    bitfieldExtract(int(wb), p2, 5), bitfieldExtract(int(wb), p3, 5));
    return vec4(mix(v, v ^ 30, equal(abs(v), ivec4(15))));
}

vec4 p953_dec4(uint w, int p0, int p1, int p2, int p3) {
    return vec4(p953_dec5(w, p0), p953_dec5(w, p1), p953_dec5(w, p2), p953_dec5(w, p3));
}

vec4 p953_dec4_split(uint wa, int p0, int p1, uint wb, int p2, int p3) {
    return vec4(p953_dec5(wa, p0), p953_dec5(wa, p1), p953_dec5(wb, p2), p953_dec5(wb, p3));
}

float p953_dot4_fma(vec4 w, vec4 x, float s) {
    return fma(w.w, x.w, fma(w.z, x.z, fma(w.y, x.y, fma(w.x, x.x, s))));
}

uint p953_hi10(uvec4 w03, uint w4) {
    return (w03.x >> 30u)
         | ((w03.y >> 28u) & 12u)
         | ((w03.z >> 26u) & 48u)
         | ((w03.w >> 24u) & 192u)
         | ((w4    >> 22u) & 768u);
}

// Dot 12 weights (w0 = weights 0..5, w1 = weights 6..11) against 3 vec4s (x0, x1, x2).
float dot12_5b(uint w0, uint w1, vec4 x0, vec4 x1, vec4 x2) {
    float s = p953_dec5(w0, 0) * x0.x;
    s = fma(p953_dec5(w0, 5),  x0.y, s);
    s = fma(p953_dec5(w0, 10), x0.z, s);
    s = fma(p953_dec5(w0, 15), x0.w, s);
    s = fma(p953_dec5(w0, 20), x1.x, s);
    s = fma(p953_dec5(w0, 25), x1.y, s);
    s = fma(p953_dec5(w1, 0),  x1.z, s);
    s = fma(p953_dec5(w1, 5),  x1.w, s);
    s = fma(p953_dec5(w1, 10), x2.x, s);
    s = fma(p953_dec5(w1, 15), x2.y, s);
    s = fma(p953_dec5(w1, 20), x2.z, s);
    s = fma(p953_dec5(w1, 25), x2.w, s);
    return s;
}

// Dot 8 tail weights (w4 = weights 24..29, hi10 = weights 30..31) against 2 vec4s (x6, x7).
float dot8_tail_5b(uint w4, uint hi10, vec4 x6, vec4 x7) {
    float s = p953_dec5(w4, 0) * x6.x;
    s = fma(p953_dec5(w4, 5),  x6.y, s);
    s = fma(p953_dec5(w4, 10), x6.z, s);
    s = fma(p953_dec5(w4, 15), x6.w, s);
    s = fma(p953_dec5(w4, 20), x7.x, s);
    s = fma(p953_dec5(w4, 25), x7.y, s);
    s = fma(p953_dec5(hi10, 0), x7.z, s);
    s = fma(p953_dec5(hi10, 5), x7.w, s);
    return s;
}

float dot32_5b(uvec4 w03, uint w4,
               vec4 x0, vec4 x1, vec4 x2, vec4 x3,
               vec4 x4, vec4 x5, vec4 x6, vec4 x7) {
    float a = dot12_5b(w03.x, w03.y, x0, x1, x2);
    a += dot12_5b(w03.z, w03.w, x3, x4, x5);
    a += dot8_tail_5b(w4, p953_hi10(w03, w4), x6, x7);
    return a;
}

void dot12_5b_m2(uint w0, uint w1,
                 vec4 a0, vec4 a1, vec4 a2,
                 vec4 b0, vec4 b1, vec4 b2,
                 inout float s0, inout float s1) {
    float f;
    f = p953_dec5(w0, 0);  s0 = fma(f, a0.x, s0); s1 = fma(f, b0.x, s1);
    f = p953_dec5(w0, 5);  s0 = fma(f, a0.y, s0); s1 = fma(f, b0.y, s1);
    f = p953_dec5(w0, 10); s0 = fma(f, a0.z, s0); s1 = fma(f, b0.z, s1);
    f = p953_dec5(w0, 15); s0 = fma(f, a0.w, s0); s1 = fma(f, b0.w, s1);
    f = p953_dec5(w0, 20); s0 = fma(f, a1.x, s0); s1 = fma(f, b1.x, s1);
    f = p953_dec5(w0, 25); s0 = fma(f, a1.y, s0); s1 = fma(f, b1.y, s1);
    f = p953_dec5(w1, 0);  s0 = fma(f, a1.z, s0); s1 = fma(f, b1.z, s1);
    f = p953_dec5(w1, 5);  s0 = fma(f, a1.w, s0); s1 = fma(f, b1.w, s1);
    f = p953_dec5(w1, 10); s0 = fma(f, a2.x, s0); s1 = fma(f, b2.x, s1);
    f = p953_dec5(w1, 15); s0 = fma(f, a2.y, s0); s1 = fma(f, b2.y, s1);
    f = p953_dec5(w1, 20); s0 = fma(f, a2.z, s0); s1 = fma(f, b2.z, s1);
    f = p953_dec5(w1, 25); s0 = fma(f, a2.w, s0); s1 = fma(f, b2.w, s1);
}

void dot8_tail_5b_m2(uint w4, uint hi10,
                     vec4 a6, vec4 a7,
                     vec4 b6, vec4 b7,
                     inout float s0, inout float s1) {
    float f;
    f = p953_dec5(w4, 0);   s0 = fma(f, a6.x, s0); s1 = fma(f, b6.x, s1);
    f = p953_dec5(w4, 5);   s0 = fma(f, a6.y, s0); s1 = fma(f, b6.y, s1);
    f = p953_dec5(w4, 10);  s0 = fma(f, a6.z, s0); s1 = fma(f, b6.z, s1);
    f = p953_dec5(w4, 15);  s0 = fma(f, a6.w, s0); s1 = fma(f, b6.w, s1);
    f = p953_dec5(w4, 20);  s0 = fma(f, a7.x, s0); s1 = fma(f, b7.x, s1);
    f = p953_dec5(w4, 25);  s0 = fma(f, a7.y, s0); s1 = fma(f, b7.y, s1);
    f = p953_dec5(hi10, 0); s0 = fma(f, a7.z, s0); s1 = fma(f, b7.z, s1);
    f = p953_dec5(hi10, 5); s0 = fma(f, a7.w, s0); s1 = fma(f, b7.w, s1);
}

// Decode 6 weights from one uint32 word and accumulate across 4 tokens (for MB prefill).
void dot6_5b_m4(uint w,
                float a0, float a1, float a2, float a3, float a4, float a5,
                float b0, float b1, float b2, float b3, float b4, float b5,
                float c0, float c1, float c2, float c3, float c4, float c5,
                float d0, float d1, float d2, float d3, float d4, float d5,
                inout vec4 acc) {
    float f;
    f = p953_dec5(w, 0);  acc = fma(vec4(f), vec4(a0, b0, c0, d0), acc);
    f = p953_dec5(w, 5);  acc = fma(vec4(f), vec4(a1, b1, c1, d1), acc);
    f = p953_dec5(w, 10); acc = fma(vec4(f), vec4(a2, b2, c2, d2), acc);
    f = p953_dec5(w, 15); acc = fma(vec4(f), vec4(a3, b3, c3, d3), acc);
    f = p953_dec5(w, 20); acc = fma(vec4(f), vec4(a4, b4, c4, d4), acc);
    f = p953_dec5(w, 25); acc = fma(vec4(f), vec4(a5, b5, c5, d5), acc);
}
