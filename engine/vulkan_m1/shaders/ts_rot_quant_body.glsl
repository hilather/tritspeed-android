// Fused blockwise signed Walsh-Hadamard rotation (n == 128) + symmetric INT8 activation quantization.
// Eliminates the intermediate FP32 rotated buffer DRAM round-trip, ts_quant_i8 dispatch, and barrier.
// Specialization constant GRAIN (constant_id = 0):
//   0 = per_token -> dispatch (1, vectors, 1)
//   1 = per_128   -> dispatch (len / 128, vectors, 1)
//   2 = per_32    -> dispatch (len / 128, vectors, 1)
// Exact 0 ULP match to ts_rot_{bf16,f32}.comp followed by ts_quant_i8.comp!
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(constant_id = 0) const uint GRAIN = 1u;

#ifdef IN_BF16
layout(set = 0, binding = 0) readonly buffer InBuf { uint16_t IN[]; };
#define LOAD_IN(i) bf(IN[i])
#else
layout(set = 0, binding = 0) readonly buffer InBuf { float IN[]; };
#define LOAD_IN(i) IN[i]
#endif
layout(set = 0, binding = 1) readonly buffer SignBuf { int8_t SIGNS[]; };
layout(set = 0, binding = 2) writeonly buffer OutQBuf { int OUT_Q4[]; };
layout(set = 0, binding = 3) writeonly buffer OutScBuf { float OUT_SC[]; };

layout(push_constant) uniform PC {
    uint len;        // values per vector (multiple of 128, <= 2048 for per_token)
    uint n;          // rotation block size (128)
    float inv_sqrt_n;
} pc;

shared float sh_f[2048];
shared float sh_m[2];
shared int sh_q[128];

int rq_rne_clamp127(float x) {
    uint u = floatBitsToUint(x);
    uint sign = u >> 31u;
    uint abs_u = u & 0x7fffffffu;
    if (abs_u > 0x7f800000u) return 0;
    if (abs_u >= 0x42fe0000u) return (sign != 0u) ? -127 : 127;
    if (abs_u <= 0x3f000000u) return 0;
    int q = int(roundEven(x));
    return clamp(q, -127, 127);
}

float rq_max32(float v) {
    float o;
    o = subgroupShuffleXor(v, 16u); if (o > v) v = o;
    o = subgroupShuffleXor(v,  8u); if (o > v) v = o;
    o = subgroupShuffleXor(v,  4u); if (o > v) v = o;
    o = subgroupShuffleXor(v,  2u); if (o > v) v = o;
    o = subgroupShuffleXor(v,  1u); if (o > v) v = o;
    return v;
}

float rq_max64(uint t, float v) {
    v = rq_max32(v);
    if (gl_SubgroupSize >= 64u) {
        float o = subgroupShuffleXor(v, 32u);
        if (o > v) v = o;
        return v;
    }
    if ((t & 31u) == 0u) sh_m[t >> 5u] = v;
    barrier();
    float m0 = sh_m[0];
    float m1 = sh_m[1];
    return (m1 > m0) ? m1 : m0;
}

void rq_rot128(uint t, uint base, out float a, out float b) {
    float v0 = LOAD_IN(base + t) * float(SIGNS[t]);
    float v1 = LOAD_IN(base + t + 64u) * float(SIGNS[t + 64u]);
    for (uint h = 1u; h <= 16u; h <<= 1u) {
        float sgn = ((t & h) == 0u) ? 1.0 : -1.0;
        float p0 = subgroupShuffleXor(v0, h);
        float p1 = subgroupShuffleXor(v1, h);
        v0 = fma(sgn, v0, p0);
        v1 = fma(sgn, v1, p1);
    }
    if (gl_SubgroupSize >= 64u) {
        float sgn = ((t & 32u) == 0u) ? 1.0 : -1.0;
        float p0 = subgroupShuffleXor(v0, 32u);
        float p1 = subgroupShuffleXor(v1, 32u);
        v0 = fma(sgn, v0, p0);
        v1 = fma(sgn, v1, p1);
    } else {
        sh_f[t] = v0;
        sh_f[t + 64u] = v1;
        barrier();
        float sgn = ((t & 32u) == 0u) ? 1.0 : -1.0;
        float p0 = sh_f[t ^ 32u];
        float p1 = sh_f[(t ^ 32u) + 64u];
        v0 = fma(sgn, v0, p0);
        v1 = fma(sgn, v1, p1);
        barrier();
    }
    precise float a_rot = (v0 + v1) * pc.inv_sqrt_n;
    precise float b_rot = (v0 - v1) * pc.inv_sqrt_n;
    a = a_rot;
    b = b_rot;
}

void rq_pack_store128(uint t, int qa, int qb, uint out_word_base) {
    sh_q[t] = qa;
    sh_q[t + 64u] = qb;
    barrier();
    if (t < 32u) {
        uint b0 = uint(sh_q[t * 4u + 0u]) & 0xFFu;
        uint b1 = uint(sh_q[t * 4u + 1u]) & 0xFFu;
        uint b2 = uint(sh_q[t * 4u + 2u]) & 0xFFu;
        uint b3 = uint(sh_q[t * 4u + 3u]) & 0xFFu;
        OUT_Q4[out_word_base + t] = int(b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
    }
}

void main() {
    uint t = gl_LocalInvocationID.x;
    uint row = gl_WorkGroupID.y;
    uint nb = pc.len >> 7u;

    if (GRAIN == 1u) {
        // per_128: dispatch (len / 128, vectors, 1)
        uint blk = gl_WorkGroupID.x;
        float a, b;
        rq_rot128(t, row * pc.len + blk * 128u, a, b);
        float amax = rq_max64(t, max(abs(a), abs(b)));
        bool z = (amax == 0.0 || isinf(amax) || isnan(amax));
        precise float sc = z ? 0.0 : (amax / 127.0);
        precise float inv = z ? 0.0 : (127.0 / amax);
        if (t == 0u) OUT_SC[row * nb + blk] = sc;
        precise float pa = a * inv;
        precise float pb = b * inv;
        int qa = z ? 0 : rq_rne_clamp127(pa);
        int qb = z ? 0 : rq_rne_clamp127(pb);
        rq_pack_store128(t, qa, qb, row * (pc.len >> 2u) + blk * 32u);
        return;
    }

    if (GRAIN == 2u) {
        // per_32: dispatch (len / 128, vectors, 1)
        uint blk = gl_WorkGroupID.x;
        float a, b;
        rq_rot128(t, row * pc.len + blk * 128u, a, b);
        // t in 0..31 -> a is sb0 (0..31), b is sb2 (64..95)
        // t in 32..63 -> a is sb1 (32..63), b is sb3 (96..127)
        float amax_a = rq_max32(abs(a));
        float amax_b = rq_max32(abs(b));
        bool za = (amax_a == 0.0 || isinf(amax_a) || isnan(amax_a));
        bool zb = (amax_b == 0.0 || isinf(amax_b) || isnan(amax_b));
        precise float sca = za ? 0.0 : (amax_a / 127.0);
        precise float scb = zb ? 0.0 : (amax_b / 127.0);
        precise float inva = za ? 0.0 : (127.0 / amax_a);
        precise float invb = zb ? 0.0 : (127.0 / amax_b);
        uint sc_off = row * (nb * 4u) + blk * 4u;
        if (t == 0u) {
            OUT_SC[sc_off + 0u] = sca;
            OUT_SC[sc_off + 2u] = scb;
        } else if (t == 32u) {
            OUT_SC[sc_off + 1u] = sca;
            OUT_SC[sc_off + 3u] = scb;
        }
        precise float pa = a * inva;
        precise float pb = b * invb;
        int qa = za ? 0 : rq_rne_clamp127(pa);
        int qb = zb ? 0 : rq_rne_clamp127(pb);
        rq_pack_store128(t, qa, qb, row * (pc.len >> 2u) + blk * 32u);
        return;
    }

    // GRAIN == 0 (per_token): dispatch (1, vectors, 1), len <= 2048.
    uint row_base = row * pc.len;
    float lmax = 0.0;
    for (uint blk = 0u; blk < nb; ++blk) {
        float a, b;
        // Note: on 32-lane fallback, sh_f[0..127] is used transiently if we didn't offset;
        // use sh_f[blk * 128 + ...] AFTER butterfly so offset doesn't collide!
        // Wait: on 32-lane fallback rq_rot128 writes sh_f[0..127], so handle blk 0..nb-1 safely:
        // on 64-lane Adreno, rq_rot128 touches zero shared memory. For 32-lane safety, stage in sh_q?
        // Actually on 32-lane fallback sh_f[blk*128 ..] only collides if blk > 0 overwrites sh_f[0..127],
        // so let's keep a dedicated 128-float scratch or run butterfly inline using sh_q!
        float v0 = LOAD_IN(row_base + blk * 128u + t) * float(SIGNS[t]);
        float v1 = LOAD_IN(row_base + blk * 128u + t + 64u) * float(SIGNS[t + 64u]);
        for (uint h = 1u; h <= 16u; h <<= 1u) {
            float sgn = ((t & h) == 0u) ? 1.0 : -1.0;
            float p0 = subgroupShuffleXor(v0, h);
            float p1 = subgroupShuffleXor(v1, h);
            v0 = fma(sgn, v0, p0);
            v1 = fma(sgn, v1, p1);
        }
        if (gl_SubgroupSize >= 64u) {
            float sgn = ((t & 32u) == 0u) ? 1.0 : -1.0;
            float p0 = subgroupShuffleXor(v0, 32u);
            float p1 = subgroupShuffleXor(v1, 32u);
            v0 = fma(sgn, v0, p0);
            v1 = fma(sgn, v1, p1);
        } else {
            sh_q[t] = floatBitsToInt(v0);
            sh_q[t + 64u] = floatBitsToInt(v1);
            barrier();
            float sgn = ((t & 32u) == 0u) ? 1.0 : -1.0;
            float p0 = intBitsToFloat(sh_q[t ^ 32u]);
            float p1 = intBitsToFloat(sh_q[(t ^ 32u) + 64u]);
            v0 = fma(sgn, v0, p0);
            v1 = fma(sgn, v1, p1);
            barrier();
        }
        precise float a_rot = (v0 + v1) * pc.inv_sqrt_n;
        precise float b_rot = (v0 - v1) * pc.inv_sqrt_n;
        a = a_rot;
        b = b_rot;
        sh_f[blk * 128u + t] = a;
        sh_f[blk * 128u + t + 64u] = b;
        float m = max(abs(a), abs(b));
        if (m > lmax) lmax = m;
    }
    float amax = rq_max64(t, lmax);
    bool z = (amax == 0.0 || isinf(amax) || isnan(amax));
    precise float sc = z ? 0.0 : (amax / 127.0);
    precise float inv = z ? 0.0 : (127.0 / amax);
    if (t == 0u) OUT_SC[row] = sc;
    uint word_row = row * (pc.len >> 2u);
    for (uint blk = 0u; blk < nb; ++blk) {
        precise float pa = sh_f[blk * 128u + t] * inv;
        precise float pb = sh_f[blk * 128u + t + 64u] * inv;
        int qa = z ? 0 : rq_rne_clamp127(pa);
        int qb = z ? 0 : rq_rne_clamp127(pb);
        rq_pack_store128(t, qa, qb, word_row + blk * 32u);
        barrier();
    }
}
