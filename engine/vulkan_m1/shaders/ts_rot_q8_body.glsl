// Fused blockwise H128 signed Walsh-Hadamard rotation + symmetric INT8 quantization (0 ULP vs Piece 0).
// Eliminates the intermediate rotated FP32 DRAM write/read and the separate ts_quant_i8 dispatch + barrier.
// Specialization constant GRAIN (constant_id = 0):
//   1 = per_128  (1 scale per 128-element block)
//   2 = per_32   (4 scales per 128-element block)
// Dispatch:
//   - Standard (no USE_PAIRS): (len / 128, vectors, 1), local_size_x = 64 (1 full Adreno wave)
//   - Batch-scoped (USE_PAIRS): (len / 128, pair_cnt, 1), row = PAIRS[pair_off + gl_WorkGroupID.y].y
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(constant_id = 0) const uint GRAIN = 1u;

#ifdef IN_BF16
layout(set = 0, binding = 0) readonly buffer InBuf { uint16_t IN[]; };
#define LOAD(i) bf(IN[i])
#else
layout(set = 0, binding = 0) readonly buffer InBuf { float IN[]; };
#define LOAD(i) IN[i]
#endif
layout(set = 0, binding = 1) readonly buffer SignBuf { int8_t SIGNS[]; };
layout(set = 0, binding = 2) writeonly buffer OutQBuf { int OUT_Q4[]; };
layout(set = 0, binding = 3) writeonly buffer OutScBuf { float OUT_SC[]; };
#ifdef USE_PAIRS
layout(set = 0, binding = 4) readonly buffer PairBuf { uvec2 PAIRS[]; };
#endif
#ifdef WRITE_F32_OUT
layout(set = 0, binding = 5) writeonly buffer OutF32Buf { float OUT_F32[]; };
#endif

layout(push_constant) uniform PC {
    uint len;        // multiple of 128
    uint n;          // must be 128
    float inv_sqrt_n;
#ifdef USE_PAIRS
    uint pair_off;
    uint pair_cnt;
#endif
} pc;

shared float sh_f[128];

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

float reduce_max32(float v) {
    v = max(v, subgroupShuffleXor(v, 16u));
    v = max(v, subgroupShuffleXor(v, 8u));
    v = max(v, subgroupShuffleXor(v, 4u));
    v = max(v, subgroupShuffleXor(v, 2u));
    v = max(v, subgroupShuffleXor(v, 1u));
    return v;
}

void main() {
    uint t = gl_LocalInvocationID.x;
    uint blk = gl_WorkGroupID.x;
    uint nb = pc.len >> 7u;
#ifdef USE_PAIRS
    uint pi = gl_WorkGroupID.y;
    if (pi >= pc.pair_cnt) return;
    uint row = PAIRS[pc.pair_off + pi].y;
#else
    uint row = gl_WorkGroupID.y;
#endif
    uint base = row * pc.len + blk * 128u;

    // 1. In-register H128 signed Walsh-Hadamard rotation (zero shared mem on 64-lane Adreno waves!).
    float v0 = LOAD(base + t) * float(SIGNS[t]);
    float v1 = LOAD(base + t + 64u) * float(SIGNS[t + 64u]);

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
    precise float a = (v0 + v1) * pc.inv_sqrt_n; // element t (0..63)
    precise float b = (v0 - v1) * pc.inv_sqrt_n; // element t + 64 (64..127)
#ifdef WRITE_F32_OUT
    OUT_F32[base + t] = a;
    OUT_F32[base + t + 64u] = b;
#endif

    // 2. Fused symmetric INT8 quantization + packed int8x4 store directly from registers.
    int qa, qb;
    if (GRAIN == 2u) {
        // per_32: t=0..31 -> sub-block 0 (a) and 2 (b); t=32..63 -> sub-block 1 (a) and 3 (b).
        float amax_a = reduce_max32(abs(a));
        float amax_b = reduce_max32(abs(b));
        bool za = (amax_a == 0.0 || isinf(amax_a) || isnan(amax_a));
        bool zb = (amax_b == 0.0 || isinf(amax_b) || isnan(amax_b));
        precise float sca = za ? 0.0 : exact_div_over_127(amax_a);
        precise float scb = zb ? 0.0 : exact_div_over_127(amax_b);
        precise float inva = za ? 0.0 : exact_div_127_over(amax_a);
        precise float invb = zb ? 0.0 : exact_div_127_over(amax_b);
        if ((t & 31u) == 0u) {
            uint sb_off = row * (nb * 4u) + blk * 4u + (t >> 5u);
            OUT_SC[sb_off] = sca;
            OUT_SC[sb_off + 2u] = scb;
        }
        precise float pa = a * inva;
        precise float pb = b * invb;
        qa = za ? 0 : quant_rne_clamp127(pa);
        qb = zb ? 0 : quant_rne_clamp127(pb);
    } else {
        // per_128: reduce max across all 128 elements (64 lanes x 2 elems).
        float amax = reduce_max32(max(abs(a), abs(b)));
        if (gl_SubgroupSize >= 64u) {
            amax = max(amax, subgroupShuffleXor(amax, 32u));
        } else {
            if ((t & 31u) == 0u) sh_f[t >> 5u] = amax;
            barrier();
            amax = max(sh_f[0], sh_f[1]);
        }
        bool z = (amax == 0.0 || isinf(amax) || isnan(amax));
        precise float sc = z ? 0.0 : exact_div_over_127(amax);
        precise float inv = z ? 0.0 : exact_div_127_over(amax);
        if (t == 0u) OUT_SC[row * nb + blk] = sc;
        precise float pa = a * inv;
        precise float pb = b * inv;
        qa = z ? 0 : quant_rne_clamp127(pa);
        qb = z ? 0 : quant_rne_clamp127(pb);
    }

    // Pack 4 consecutive int8s in-register using 3 subgroupShuffleXor ops (works on both 32- and 64-lane waves!).
    uint qa0 = uint(qa) & 0xFFu;
    uint qa1 = uint(subgroupShuffleXor(qa, 1u)) & 0xFFu;
    uint qa2 = uint(subgroupShuffleXor(qa, 2u)) & 0xFFu;
    uint qa3 = uint(subgroupShuffleXor(qa, 3u)) & 0xFFu;

    uint qb0 = uint(qb) & 0xFFu;
    uint qb1 = uint(subgroupShuffleXor(qb, 1u)) & 0xFFu;
    uint qb2 = uint(subgroupShuffleXor(qb, 2u)) & 0xFFu;
    uint qb3 = uint(subgroupShuffleXor(qb, 3u)) & 0xFFu;

    if ((t & 3u) == 0u) {
        uint out_wbase = row * (pc.len >> 2u) + blk * 32u;
        uint qidx = t >> 2u;
        OUT_Q4[out_wbase + qidx] = int(qa0 | (qa1 << 8u) | (qa2 << 16u) | (qa3 << 24u));
        OUT_Q4[out_wbase + 16u + qidx] = int(qb0 | (qb1 << 8u) | (qb2 << 16u) | (qb3 << 24u));
    }
}
