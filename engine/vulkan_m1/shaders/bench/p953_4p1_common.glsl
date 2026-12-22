// Bit-exact 4+1 Sign-Magnitude packed P953 (9/5/3, 27 levels, g=256 fp16 scale) helpers.
//
// Per-row memory layout for matrix [N, K] (K % 256 == 0, row_bytes = align16(K/2 + K/8 + K/128)):
//   [0 .. K/2)                  LO4: 4-bit unsigned magnitude m in {0..9, 11, 12, 14, 15} (15 encodes 17), LSB-first
//   [K/2 .. K/2 + K/8)          HI1: 1-bit sign (1 = negative, 0 = positive/zero), LSB-first
//   [K/2 + K/8 .. + K/128)      SC : fp16 group scale per 256 weights (K/256 uint16_t values)
//
// Exact bytes/256 weights = 128 + 32 + 2 = 162 B (5.0625 bpw = 1.125x of Q4's 144 B/256w).
// For K = 2048/4096/8192: row_bytes = 1296 / 2592 / 5184 (exact 16B multiples, ZERO padding, non-pow2 -> zero L2 set conflict).

const float P953_LUT[32] = float[32](
     0.0,  1.0,  2.0,  3.0,  4.0,  5.0,  6.0,  7.0,
     8.0,  9.0,  0.0, 11.0, 12.0,  0.0, 14.0, 17.0,
    -0.0, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0,
    -8.0, -9.0,  0.0,-11.0,-12.0,  0.0,-14.0,-17.0
);

// Pure ALU decode of 8 weights from one uint32 LO4 word + 8 LSB sign bits in sg.
float dot8_alu(uint w, uint sg, vec4 x0, vec4 x1) {
    uint m;
    float f, s;
    m = w & 15u;          f = (m == 15u) ? 17.0 : float(m); f = uintBitsToFloat(floatBitsToUint(f) ^ (sg << 31u));                  s = f * x0.x;
    m = (w >> 4u)  & 15u; f = (m == 15u) ? 17.0 : float(m); f = uintBitsToFloat(floatBitsToUint(f) ^ ((sg << 30u) & 0x80000000u));  s = fma(f, x0.y, s);
    m = (w >> 8u)  & 15u; f = (m == 15u) ? 17.0 : float(m); f = uintBitsToFloat(floatBitsToUint(f) ^ ((sg << 29u) & 0x80000000u));  s = fma(f, x0.z, s);
    m = (w >> 12u) & 15u; f = (m == 15u) ? 17.0 : float(m); f = uintBitsToFloat(floatBitsToUint(f) ^ ((sg << 28u) & 0x80000000u));  s = fma(f, x0.w, s);
    m = (w >> 16u) & 15u; f = (m == 15u) ? 17.0 : float(m); f = uintBitsToFloat(floatBitsToUint(f) ^ ((sg << 27u) & 0x80000000u));  s = fma(f, x1.x, s);
    m = (w >> 20u) & 15u; f = (m == 15u) ? 17.0 : float(m); f = uintBitsToFloat(floatBitsToUint(f) ^ ((sg << 26u) & 0x80000000u));  s = fma(f, x1.y, s);
    m = (w >> 24u) & 15u; f = (m == 15u) ? 17.0 : float(m); f = uintBitsToFloat(floatBitsToUint(f) ^ ((sg << 25u) & 0x80000000u));  s = fma(f, x1.z, s);
    m = w >> 28u;         f = (m == 15u) ? 17.0 : float(m); f = uintBitsToFloat(floatBitsToUint(f) ^ ((sg << 24u) & 0x80000000u));  s = fma(f, x1.w, s);
    return s;
}

void dot8_alu_m2(uint w, uint sg, vec4 a0, vec4 a1, vec4 b0, vec4 b1, inout float s0, inout float s1) {
    uint m;
    float f;
    m = w & 15u;          f = (m == 15u) ? 17.0 : float(m); f = uintBitsToFloat(floatBitsToUint(f) ^ (sg << 31u));                  s0 = fma(f, a0.x, s0); s1 = fma(f, b0.x, s1);
    m = (w >> 4u)  & 15u; f = (m == 15u) ? 17.0 : float(m); f = uintBitsToFloat(floatBitsToUint(f) ^ ((sg << 30u) & 0x80000000u));  s0 = fma(f, a0.y, s0); s1 = fma(f, b0.y, s1);
    m = (w >> 8u)  & 15u; f = (m == 15u) ? 17.0 : float(m); f = uintBitsToFloat(floatBitsToUint(f) ^ ((sg << 29u) & 0x80000000u));  s0 = fma(f, a0.z, s0); s1 = fma(f, b0.z, s1);
    m = (w >> 12u) & 15u; f = (m == 15u) ? 17.0 : float(m); f = uintBitsToFloat(floatBitsToUint(f) ^ ((sg << 28u) & 0x80000000u));  s0 = fma(f, a0.w, s0); s1 = fma(f, b0.w, s1);
    m = (w >> 16u) & 15u; f = (m == 15u) ? 17.0 : float(m); f = uintBitsToFloat(floatBitsToUint(f) ^ ((sg << 27u) & 0x80000000u));  s0 = fma(f, a1.x, s0); s1 = fma(f, b1.x, s1);
    m = (w >> 20u) & 15u; f = (m == 15u) ? 17.0 : float(m); f = uintBitsToFloat(floatBitsToUint(f) ^ ((sg << 26u) & 0x80000000u));  s0 = fma(f, a1.y, s0); s1 = fma(f, b1.y, s1);
    m = (w >> 24u) & 15u; f = (m == 15u) ? 17.0 : float(m); f = uintBitsToFloat(floatBitsToUint(f) ^ ((sg << 25u) & 0x80000000u));  s0 = fma(f, a1.z, s0); s1 = fma(f, b1.z, s1);
    m = w >> 28u;         f = (m == 15u) ? 17.0 : float(m); f = uintBitsToFloat(floatBitsToUint(f) ^ ((sg << 24u) & 0x80000000u));  s0 = fma(f, a1.w, s0); s1 = fma(f, b1.w, s1);
}

// Constant-table LUT decode of 8 weights (1 table read per weight).
float dot8_lut(uint w, uint sg, vec4 x0, vec4 x1) {
    float s = P953_LUT[(w & 15u) | ((sg << 4u) & 16u)] * x0.x;
    s = fma(P953_LUT[((w >> 4u)  & 15u) | ((sg << 3u) & 16u)], x0.y, s);
    s = fma(P953_LUT[((w >> 8u)  & 15u) | ((sg << 2u) & 16u)], x0.z, s);
    s = fma(P953_LUT[((w >> 12u) & 15u) | ((sg << 1u) & 16u)], x0.w, s);
    s = fma(P953_LUT[((w >> 16u) & 15u) | (sg         & 16u)], x1.x, s);
    s = fma(P953_LUT[((w >> 20u) & 15u) | ((sg >> 1u) & 16u)], x1.y, s);
    s = fma(P953_LUT[((w >> 24u) & 15u) | ((sg >> 2u) & 16u)], x1.z, s);
    s = fma(P953_LUT[(w >> 28u)         | ((sg >> 3u) & 16u)], x1.w, s);
    return s;
}

void dot8_lut_m2(uint w, uint sg, vec4 a0, vec4 a1, vec4 b0, vec4 b1, inout float s0, inout float s1) {
    float f;
    f = P953_LUT[(w & 15u) | ((sg << 4u) & 16u)];              s0 = fma(f, a0.x, s0); s1 = fma(f, b0.x, s1);
    f = P953_LUT[((w >> 4u)  & 15u) | ((sg << 3u) & 16u)];     s0 = fma(f, a0.y, s0); s1 = fma(f, b0.y, s1);
    f = P953_LUT[((w >> 8u)  & 15u) | ((sg << 2u) & 16u)];     s0 = fma(f, a0.z, s0); s1 = fma(f, b0.z, s1);
    f = P953_LUT[((w >> 12u) & 15u) | ((sg << 1u) & 16u)];     s0 = fma(f, a0.w, s0); s1 = fma(f, b0.w, s1);
    f = P953_LUT[((w >> 16u) & 15u) | (sg         & 16u)];     s0 = fma(f, a1.x, s0); s1 = fma(f, b1.x, s1);
    f = P953_LUT[((w >> 20u) & 15u) | ((sg >> 1u) & 16u)];     s0 = fma(f, a1.y, s0); s1 = fma(f, b1.y, s1);
    f = P953_LUT[((w >> 24u) & 15u) | ((sg >> 2u) & 16u)];     s0 = fma(f, a1.z, s0); s1 = fma(f, b1.z, s1);
    f = P953_LUT[(w >> 28u)         | ((sg >> 3u) & 16u)];     s0 = fma(f, a1.w, s0); s1 = fma(f, b1.w, s1);
}
