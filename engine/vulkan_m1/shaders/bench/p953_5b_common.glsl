// Bit-exact 5-bit Packed P953 (9/5/3, 27 levels, g=256 fp16 scale) helpers.
//
// Each weight v in {0, +-1..+-9, +-11, +-12, +-14, +-17} is stored as a 5-bit signed two's complement
// code q in [0, 31], with +17 encoded as +15 (q=15) and -17 encoded as -15 (q=17).
// Every 32 weights pack into 5 uint32 words (160 bits = 20 bytes = exact 5.000 bpw):
//   word[0..4] bits  0..29 : 6 consecutive weights x 5 bits (weights 6*j + 0..5)
//   word[0..4] bits 30..31 : 2-bit slices of hi10 = q[30] | (q[31] << 5)
//
// Per-row layout for [N, K] (K % 256 == 0, row_bytes = align16(K/2 + K/8 + K/128)):
//   [0 .. K/2)              W_A : (K/32) uvec4s (word[0..3] per 32-weight chunk)
//   [K/2 .. K/2 + K/8)      W_B : (K/32) uints  (word[4]    per 32-weight chunk)
//   [K/2 + K/8 .. + K/128)  SC  : (K/256) fp16 scales (K/512 uints via unpackHalf2x16)
//
// Total bytes/256 weights = 128 + 32 + 2 = 162 B (5.0625 bpw = 1.125x of Q4's 144 B/256w).
// For K = 2048/4096/8192: row_bytes = 1296 / 2592 / 5184 (exact 16B multiples, zero padding).

const float P953_5B_CLUT[32] = float[32](
     0.0,  1.0,  2.0,  3.0,  4.0,  5.0,  6.0,  7.0,
     8.0,  9.0,  0.0, 11.0, 12.0,  0.0, 14.0, 17.0,
     0.0,-17.0,-14.0,  0.0,-12.0,-11.0,  0.0, -9.0,
    -8.0, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0
);

#ifdef MODE_SLUT
shared float P953_5B_SLUT[32];
void p953_5b_init_lut() {
    if (gl_LocalInvocationID.x < 32u) {
        P953_5B_SLUT[gl_LocalInvocationID.x] = P953_5B_CLUT[gl_LocalInvocationID.x];
    }
    barrier();
}
#define P953_5B_DEC(w, pos) P953_5B_SLUT[bitfieldExtract((w), (pos), 5)]
#elif defined(MODE_CLUT)
void p953_5b_init_lut() {}
#define P953_5B_DEC(w, pos) P953_5B_CLUT[bitfieldExtract((w), (pos), 5)]
#else
void p953_5b_init_lut() {}
float p953_5b_alu_one(uint w, int pos) {
    int v = bitfieldExtract(int(w), pos, 5);
    float f = float(v);
    return (abs(f) == 15.0) ? (f * (17.0 / 15.0)) : f;
}
#define P953_5B_DEC(w, pos) p953_5b_alu_one((w), (pos))
#endif

// Dot product of 12 weights (w0 = weights 0..5, w1 = weights 6..11) against 3 vec4s (x0, x1, x2).
float dot12_5b(uint w0, uint w1, vec4 x0, vec4 x1, vec4 x2) {
    float s = P953_5B_DEC(w0, 0) * x0.x;
    s = fma(P953_5B_DEC(w0, 5),  x0.y, s);
    s = fma(P953_5B_DEC(w0, 10), x0.z, s);
    s = fma(P953_5B_DEC(w0, 15), x0.w, s);
    s = fma(P953_5B_DEC(w0, 20), x1.x, s);
    s = fma(P953_5B_DEC(w0, 25), x1.y, s);
    s = fma(P953_5B_DEC(w1, 0),  x1.z, s);
    s = fma(P953_5B_DEC(w1, 5),  x1.w, s);
    s = fma(P953_5B_DEC(w1, 10), x2.x, s);
    s = fma(P953_5B_DEC(w1, 15), x2.y, s);
    s = fma(P953_5B_DEC(w1, 20), x2.z, s);
    s = fma(P953_5B_DEC(w1, 25), x2.w, s);
    return s;
}

// Dot product of 8 tail weights (w4 = weights 24..29, hi10 = weights 30..31) against 2 vec4s (x6, x7).
float dot8_tail_5b(uint w4, uint hi10, vec4 x6, vec4 x7) {
    float s = P953_5B_DEC(w4, 0) * x6.x;
    s = fma(P953_5B_DEC(w4, 5),  x6.y, s);
    s = fma(P953_5B_DEC(w4, 10), x6.z, s);
    s = fma(P953_5B_DEC(w4, 15), x6.w, s);
    s = fma(P953_5B_DEC(w4, 20), x7.x, s);
    s = fma(P953_5B_DEC(w4, 25), x7.y, s);
    s = fma(P953_5B_DEC(hi10, 0), x7.z, s);
    s = fma(P953_5B_DEC(hi10, 5), x7.w, s);
    return s;
}

uint p953_5b_hi10(uvec4 w03, uint w4) {
    return (w03.x >> 30u)
         | ((w03.y >> 28u) & 12u)
         | ((w03.z >> 26u) & 48u)
         | ((w03.w >> 24u) & 192u)
         | ((w4    >> 22u) & 768u);
}

void dot12_5b_m2(uint w0, uint w1,
                 vec4 a0, vec4 a1, vec4 a2,
                 vec4 b0, vec4 b1, vec4 b2,
                 inout float s0, inout float s1) {
    float f;
    f = P953_5B_DEC(w0, 0);  s0 = fma(f, a0.x, s0); s1 = fma(f, b0.x, s1);
    f = P953_5B_DEC(w0, 5);  s0 = fma(f, a0.y, s0); s1 = fma(f, b0.y, s1);
    f = P953_5B_DEC(w0, 10); s0 = fma(f, a0.z, s0); s1 = fma(f, b0.z, s1);
    f = P953_5B_DEC(w0, 15); s0 = fma(f, a0.w, s0); s1 = fma(f, b0.w, s1);
    f = P953_5B_DEC(w0, 20); s0 = fma(f, a1.x, s0); s1 = fma(f, b1.x, s1);
    f = P953_5B_DEC(w0, 25); s0 = fma(f, a1.y, s0); s1 = fma(f, b1.y, s1);
    f = P953_5B_DEC(w1, 0);  s0 = fma(f, a1.z, s0); s1 = fma(f, b1.z, s1);
    f = P953_5B_DEC(w1, 5);  s0 = fma(f, a1.w, s0); s1 = fma(f, b1.w, s1);
    f = P953_5B_DEC(w1, 10); s0 = fma(f, a2.x, s0); s1 = fma(f, b2.x, s1);
    f = P953_5B_DEC(w1, 15); s0 = fma(f, a2.y, s0); s1 = fma(f, b2.y, s1);
    f = P953_5B_DEC(w1, 20); s0 = fma(f, a2.z, s0); s1 = fma(f, b2.z, s1);
    f = P953_5B_DEC(w1, 25); s0 = fma(f, a2.w, s0); s1 = fma(f, b2.w, s1);
}

void dot8_tail_5b_m2(uint w4, uint hi10,
                     vec4 a6, vec4 a7,
                     vec4 b6, vec4 b7,
                     inout float s0, inout float s1) {
    float f;
    f = P953_5B_DEC(w4, 0);   s0 = fma(f, a6.x, s0); s1 = fma(f, b6.x, s1);
    f = P953_5B_DEC(w4, 5);   s0 = fma(f, a6.y, s0); s1 = fma(f, b6.y, s1);
    f = P953_5B_DEC(w4, 10);  s0 = fma(f, a6.z, s0); s1 = fma(f, b6.z, s1);
    f = P953_5B_DEC(w4, 15);  s0 = fma(f, a6.w, s0); s1 = fma(f, b6.w, s1);
    f = P953_5B_DEC(w4, 20);  s0 = fma(f, a7.x, s0); s1 = fma(f, b7.x, s1);
    f = P953_5B_DEC(w4, 25);  s0 = fma(f, a7.y, s0); s1 = fma(f, b7.y, s1);
    f = P953_5B_DEC(hi10, 0); s0 = fma(f, a7.z, s0); s1 = fma(f, b7.z, s1);
    f = P953_5B_DEC(hi10, 5); s0 = fma(f, a7.w, s0); s1 = fma(f, b7.w, s1);
}
