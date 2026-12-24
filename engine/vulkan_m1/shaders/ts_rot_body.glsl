// Blockwise signed Walsh-Hadamard rotation (tritspeed signed_hadamard, blockwise):
// out[v][b*n + i] = (H_n . (signs * in[v][b*n ..]))[i] / sqrt(n), with one sign vector shared by every block.
// Input is BF16 (IN_BF16) or FP32; output FP32. n is a power of two from 128 to 2048.
// Dispatch: (len / n, vectors, 1) with 64 threads/group.
// Fast paths:
//   - n == 128 : 1 full Adreno 840 wave (64 lanes x 2 elems), 0 shared memory & 0 barriers on 64-lane GPUs.
//   - n == 512 : 64 lanes x 8 elems (h=1,2,4 in registers; h=8..256 via subgroupShuffleXor), 0 barriers on 64-lane GPUs.
//   - n == 2048: 4 x 512-point butterflies + local 4-point (h=512,1024), 0 barriers on 64-lane GPUs, 0 integer div/mod!
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

#ifdef IN_BF16
#ifdef P953_COAL_OUT
layout(set = 0, binding = 0) readonly buffer InBuf { uvec2 IN4[]; };
#else
layout(set = 0, binding = 0) readonly buffer InBuf { uint16_t IN[]; };
#define LOAD(i) bf(IN[i])
#endif
#else
layout(set = 0, binding = 0) readonly buffer InBuf { float IN[]; };
#define LOAD(i) IN[i]
#endif
#ifdef P953_COAL_OUT
layout(set = 0, binding = 1) readonly buffer SignBuf { uint SIGNS4[]; };
layout(set = 0, binding = 2) writeonly buffer OutBuf { vec4 OUT4[]; };
#else
layout(set = 0, binding = 1) readonly buffer SignBuf { int8_t SIGNS[]; };
layout(set = 0, binding = 2) writeonly buffer OutBuf { float OUT[]; };
#endif
#ifdef USE_PAIRS
layout(set = 0, binding = 3) readonly buffer PairBuf { uvec2 PAIRS[]; };
#endif

layout(push_constant) uniform PC {
    uint len;   // values per vector
    uint n;     // block size
    float inv_sqrt_n;
#ifdef USE_PAIRS
    uint pair_off;
    uint pair_cnt;
#endif
} pc;

#ifdef P953_COAL_OUT
shared float buf[2112];
uint buf_pad(uint x) { return x + (x >> 5u); }
#ifdef IN_BF16
vec4 load4_signed(uint base4, uint s4_idx) {
    uvec2 raw = IN4[base4];
    uint sg = SIGNS4[s4_idx];
    uint u0 = ((raw.x & 0xffffu) << 16u) ^ ((sg & 0x80u) << 24u);
    uint u1 = (raw.x & 0xffff0000u)      ^ ((sg & 0x8000u) << 16u);
    uint u2 = ((raw.y & 0xffffu) << 16u) ^ ((sg & 0x800000u) << 8u);
    uint u3 = (raw.y & 0xffff0000u)      ^ (sg & 0x80000000u);
    return vec4(uintBitsToFloat(u0), uintBitsToFloat(u1), uintBitsToFloat(u2), uintBitsToFloat(u3));
}
#endif
#else
shared float buf[2048];
#endif

// Exact 512-point FWHT across 64 lanes x 8 contiguous elements (zero local arrays, zero barriers on 64-lane GPUs).
void fwht512_reg(uint t, uint sh_base,
                 inout float v0, inout float v1, inout float v2, inout float v3,
                 inout float v4, inout float v5, inout float v6, inout float v7) {
    // Stage h = 1
    float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    float a4 = v4 + v5, a5 = v4 - v5, a6 = v6 + v7, a7 = v6 - v7;
    // Stage h = 2
    float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    // Stage h = 4
    v0 = b0 + b4; v1 = b1 + b5; v2 = b2 + b6; v3 = b3 + b7;
    v4 = b0 - b4; v5 = b1 - b5; v6 = b2 - b6; v7 = b3 - b7;

    // Stages h = 8, 16, 32, 64, 128 (thread XOR stride s = 1, 2, 4, 8, 16; valid on 32- and 64-lane GPUs)
    for (uint s = 1u; s <= 16u; s <<= 1u) {
        bool lo = ((t & s) == 0u);
        float p0 = subgroupShuffleXor(v0, s); v0 = lo ? (v0 + p0) : (p0 - v0);
        float p1 = subgroupShuffleXor(v1, s); v1 = lo ? (v1 + p1) : (p1 - v1);
        float p2 = subgroupShuffleXor(v2, s); v2 = lo ? (v2 + p2) : (p2 - v2);
        float p3 = subgroupShuffleXor(v3, s); v3 = lo ? (v3 + p3) : (p3 - v3);
        float p4 = subgroupShuffleXor(v4, s); v4 = lo ? (v4 + p4) : (p4 - v4);
        float p5 = subgroupShuffleXor(v5, s); v5 = lo ? (v5 + p5) : (p5 - v5);
        float p6 = subgroupShuffleXor(v6, s); v6 = lo ? (v6 + p6) : (p6 - v6);
        float p7 = subgroupShuffleXor(v7, s); v7 = lo ? (v7 + p7) : (p7 - v7);
    }

    // Stage h = 256 (thread XOR stride 32): zero-barrier on 64-lane Adreno, 1 shared exchange on 32-lane GPUs.
    if (gl_SubgroupSize >= 64u) {
        bool lo = ((t & 32u) == 0u);
        float p0 = subgroupShuffleXor(v0, 32u); v0 = lo ? (v0 + p0) : (p0 - v0);
        float p1 = subgroupShuffleXor(v1, 32u); v1 = lo ? (v1 + p1) : (p1 - v1);
        float p2 = subgroupShuffleXor(v2, 32u); v2 = lo ? (v2 + p2) : (p2 - v2);
        float p3 = subgroupShuffleXor(v3, 32u); v3 = lo ? (v3 + p3) : (p3 - v3);
        float p4 = subgroupShuffleXor(v4, 32u); v4 = lo ? (v4 + p4) : (p4 - v4);
        float p5 = subgroupShuffleXor(v5, 32u); v5 = lo ? (v5 + p5) : (p5 - v5);
        float p6 = subgroupShuffleXor(v6, 32u); v6 = lo ? (v6 + p6) : (p6 - v6);
        float p7 = subgroupShuffleXor(v7, 32u); v7 = lo ? (v7 + p7) : (p7 - v7);
    } else {
        uint o = sh_base + (t << 3u);
        buf[o + 0u] = v0; buf[o + 1u] = v1; buf[o + 2u] = v2; buf[o + 3u] = v3;
        buf[o + 4u] = v4; buf[o + 5u] = v5; buf[o + 6u] = v6; buf[o + 7u] = v7;
        barrier();
        uint po = sh_base + ((t ^ 32u) << 3u);
        bool lo = ((t & 32u) == 0u);
        float p0 = buf[po + 0u]; v0 = lo ? (v0 + p0) : (p0 - v0);
        float p1 = buf[po + 1u]; v1 = lo ? (v1 + p1) : (p1 - v1);
        float p2 = buf[po + 2u]; v2 = lo ? (v2 + p2) : (p2 - v2);
        float p3 = buf[po + 3u]; v3 = lo ? (v3 + p3) : (p3 - v3);
        float p4 = buf[po + 4u]; v4 = lo ? (v4 + p4) : (p4 - v4);
        float p5 = buf[po + 5u]; v5 = lo ? (v5 + p5) : (p5 - v5);
        float p6 = buf[po + 6u]; v6 = lo ? (v6 + p6) : (p6 - v6);
        float p7 = buf[po + 7u]; v7 = lo ? (v7 + p7) : (p7 - v7);
    }
}

void main() {
    uint t = gl_LocalInvocationID.x;
#ifdef USE_PAIRS
    uint pi = gl_WorkGroupID.y;
    if (pi >= pc.pair_cnt) return;
    uint row = PAIRS[pc.pair_off + pi].y;
#else
    uint row = gl_WorkGroupID.y;
#endif
    uint base = row * pc.len + gl_WorkGroupID.x * pc.n;

    if (pc.n == 128u) {
#ifndef P953_COAL_OUT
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
            buf[t] = v0;
            buf[t + 64u] = v1;
            barrier();
            float sgn = ((t & 32u) == 0u) ? 1.0 : -1.0;
            float p0 = buf[t ^ 32u];
            float p1 = buf[(t ^ 32u) + 64u];
            v0 = fma(sgn, v0, p0);
            v1 = fma(sgn, v1, p1);
        }
        float a = v0 + v1;
        float b = v0 - v1;
        OUT[base + t] = a * pc.inv_sqrt_n;
        OUT[base + t + 64u] = b * pc.inv_sqrt_n;
#endif
        return;
    }

    if (pc.n == 256u) {
        uint i0 = t << 2u;
#ifdef P953_COAL_OUT
        uint base4 = base >> 2u;
        precise vec4 v = load4_signed(base4 + t, t);
        precise float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
        v = vec4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
        for (uint s = 1u; s <= 16u; s <<= 1u) {
            vec4 p = subgroupShuffleXor(v, s);
            v = ((t & s) == 0u) ? (v + p) : (p - v);
        }
        if (gl_SubgroupSize >= 64u) {
            vec4 p = subgroupShuffleXor(v, 32u);
            v = ((t & 32u) == 0u) ? (v + p) : (p - v);
        } else {
            buf[i0 + 0u] = v.x; buf[i0 + 1u] = v.y; buf[i0 + 2u] = v.z; buf[i0 + 3u] = v.w;
            barrier();
            uint po = (t ^ 32u) << 2u;
            vec4 p = vec4(buf[po + 0u], buf[po + 1u], buf[po + 2u], buf[po + 3u]);
            v = ((t & 32u) == 0u) ? (v + p) : (p - v);
            barrier();
        }
        precise vec4 vs = v * pc.inv_sqrt_n;
        // Subgroup-size-independent bank-conflict-free padded SLM transpose -> 100% coalesced 256B stores.
        uint sp_w = buf_pad(i0);
        buf[sp_w + 0u] = vs.x; buf[sp_w + 1u] = vs.y; buf[sp_w + 2u] = vs.z; buf[sp_w + 3u] = vs.w;
        barrier();
        uint src = ((t & 7u) << 3u) | (t >> 3u);
        uint sp_r = buf_pad(src << 2u);
        OUT4[base4 + t] = vec4(buf[sp_r + 0u], buf[sp_r + 1u], buf[sp_r + 2u], buf[sp_r + 3u]);
#else
        vec4 v = vec4(LOAD(base + i0 + 0u) * float(SIGNS[i0 + 0u]),
                      LOAD(base + i0 + 1u) * float(SIGNS[i0 + 1u]),
                      LOAD(base + i0 + 2u) * float(SIGNS[i0 + 2u]),
                      LOAD(base + i0 + 3u) * float(SIGNS[i0 + 3u]));
        float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
        v = vec4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
        for (uint s = 1u; s <= 16u; s <<= 1u) {
            vec4 p = subgroupShuffleXor(v, s);
            v = ((t & s) == 0u) ? (v + p) : (p - v);
        }
        if (gl_SubgroupSize >= 64u) {
            vec4 p = subgroupShuffleXor(v, 32u);
            v = ((t & 32u) == 0u) ? (v + p) : (p - v);
        } else {
            buf[i0 + 0u] = v.x; buf[i0 + 1u] = v.y; buf[i0 + 2u] = v.z; buf[i0 + 3u] = v.w;
            barrier();
            uint po = (t ^ 32u) << 2u;
            vec4 p = vec4(buf[po + 0u], buf[po + 1u], buf[po + 2u], buf[po + 3u]);
            v = ((t & 32u) == 0u) ? (v + p) : (p - v);
        }
        v *= pc.inv_sqrt_n;
        OUT[base + i0 + 0u] = v.x;
        OUT[base + i0 + 1u] = v.y;
        OUT[base + i0 + 2u] = v.z;
        OUT[base + i0 + 3u] = v.w;
#endif
        return;
    }

    if (pc.n == 512u) {
#ifdef P953_COAL_OUT
        uint base4 = base >> 2u;
        uint t2 = t << 1u;
        vec4 va = load4_signed(base4 + t2, t2);
        vec4 vb = load4_signed(base4 + t2 + 1u, t2 + 1u);
        float v0 = va.x, v1 = va.y, v2 = va.z, v3 = va.w;
        float v4 = vb.x, v5 = vb.y, v6 = vb.z, v7 = vb.w;
#else
        uint i0 = t << 3u;
        float v0 = LOAD(base + i0 + 0u) * float(SIGNS[i0 + 0u]);
        float v1 = LOAD(base + i0 + 1u) * float(SIGNS[i0 + 1u]);
        float v2 = LOAD(base + i0 + 2u) * float(SIGNS[i0 + 2u]);
        float v3 = LOAD(base + i0 + 3u) * float(SIGNS[i0 + 3u]);
        float v4 = LOAD(base + i0 + 4u) * float(SIGNS[i0 + 4u]);
        float v5 = LOAD(base + i0 + 5u) * float(SIGNS[i0 + 5u]);
        float v6 = LOAD(base + i0 + 6u) * float(SIGNS[i0 + 6u]);
        float v7 = LOAD(base + i0 + 7u) * float(SIGNS[i0 + 7u]);
#endif
        fwht512_reg(t, 0u, v0, v1, v2, v3, v4, v5, v6, v7);
#ifdef P953_COAL_OUT
        vec4 oa = vec4(v0, v1, v2, v3) * pc.inv_sqrt_n;
        vec4 ob = vec4(v4, v5, v6, v7) * pc.inv_sqrt_n;
        if (gl_SubgroupSize >= 64u) {
            // 0-SLM, 0-barrier 64-lane transpose -> 2 x 100% contiguous 256B coalesced stores!
            uint src0 = ((t & 15u) << 2u) | (t >> 5u);
            uint src1 = src0 | 2u;
            bool odd_kk = (t & 16u) != 0u;
            vec4 p0a = subgroupShuffle(oa, src0), p0b = subgroupShuffle(ob, src0);
            vec4 p1a = subgroupShuffle(oa, src1), p1b = subgroupShuffle(ob, src1);
            OUT4[base4 + t]       = odd_kk ? p0b : p0a;
            OUT4[base4 + 64u + t] = odd_kk ? p1b : p1a;
        } else {
            uint chunk = t >> 2u;
            uint kk0 = (t & 3u) << 1u;
            OUT4[base4 + (kk0 << 4u) + chunk] = oa;
            OUT4[base4 + ((kk0 + 1u) << 4u) + chunk] = ob;
        }
#else
        OUT[base + i0 + 0u] = v0 * pc.inv_sqrt_n;
        OUT[base + i0 + 1u] = v1 * pc.inv_sqrt_n;
        OUT[base + i0 + 2u] = v2 * pc.inv_sqrt_n;
        OUT[base + i0 + 3u] = v3 * pc.inv_sqrt_n;
        OUT[base + i0 + 4u] = v4 * pc.inv_sqrt_n;
        OUT[base + i0 + 5u] = v5 * pc.inv_sqrt_n;
        OUT[base + i0 + 6u] = v6 * pc.inv_sqrt_n;
        OUT[base + i0 + 7u] = v7 * pc.inv_sqrt_n;
#endif
        return;
    }

    if (pc.n == 2048u) {
        uint t8 = t << 3u;
#ifdef P953_COAL_OUT
        uint base4 = base >> 2u;
        uint t2 = t << 1u;
        for (uint c = 0u; c < 4u; ++c) {
            uint cbase = c << 9u;
            uint c4 = c << 7u;
            vec4 va = load4_signed(base4 + c4 + t2, c4 + t2);
            vec4 vb = load4_signed(base4 + c4 + t2 + 1u, c4 + t2 + 1u);
            float v0 = va.x, v1 = va.y, v2 = va.z, v3 = va.w;
            float v4 = vb.x, v5 = vb.y, v6 = vb.z, v7 = vb.w;
            fwht512_reg(t, c * 528u, v0, v1, v2, v3, v4, v5, v6, v7);
            if (gl_SubgroupSize < 64u) barrier();
            uint sp = buf_pad(cbase + t8);
            buf[sp + 0u] = v0; buf[sp + 1u] = v1; buf[sp + 2u] = v2; buf[sp + 3u] = v3;
            buf[sp + 4u] = v4; buf[sp + 5u] = v5; buf[sp + 6u] = v6; buf[sp + 7u] = v7;
        }
        barrier();
        // Contiguous 16-thread (256B) coalesced vec4 stores + bank-conflict-free padded SLM reads!
        uint kk0 = (t >> 4u) << 1u;
        uint chunk = t & 15u;
        for (uint p = 0u; p < 2u; ++p) {
            uint j = (chunk << 5u) + ((kk0 + p) << 2u);
            uint j0 = buf_pad(j), j1 = buf_pad(j + 512u), j2 = buf_pad(j + 1024u), j3 = buf_pad(j + 1536u);
            vec4 x0 = vec4(buf[j0 + 0u], buf[j0 + 1u], buf[j0 + 2u], buf[j0 + 3u]);
            vec4 x1 = vec4(buf[j1 + 0u], buf[j1 + 1u], buf[j1 + 2u], buf[j1 + 3u]);
            vec4 x2 = vec4(buf[j2 + 0u], buf[j2 + 1u], buf[j2 + 2u], buf[j2 + 3u]);
            vec4 x3 = vec4(buf[j3 + 0u], buf[j3 + 1u], buf[j3 + 2u], buf[j3 + 3u]);
            vec4 a0 = x0 + x1, a1 = x0 - x1;
            vec4 a2 = x2 + x3, a3 = x2 - x3;
            uint kb = (kk0 + p) << 6u;
            OUT4[base4 + kb + 0u  + chunk] = (a0 + a2) * pc.inv_sqrt_n;
            OUT4[base4 + kb + 16u + chunk] = (a1 + a3) * pc.inv_sqrt_n;
            OUT4[base4 + kb + 32u + chunk] = (a0 - a2) * pc.inv_sqrt_n;
            OUT4[base4 + kb + 48u + chunk] = (a1 - a3) * pc.inv_sqrt_n;
        }
#else
        for (uint c = 0u; c < 4u; ++c) {
            uint cbase = c << 9u;
            uint i0 = cbase + t8;
            float v0 = LOAD(base + i0 + 0u) * float(SIGNS[i0 + 0u]);
            float v1 = LOAD(base + i0 + 1u) * float(SIGNS[i0 + 1u]);
            float v2 = LOAD(base + i0 + 2u) * float(SIGNS[i0 + 2u]);
            float v3 = LOAD(base + i0 + 3u) * float(SIGNS[i0 + 3u]);
            float v4 = LOAD(base + i0 + 4u) * float(SIGNS[i0 + 4u]);
            float v5 = LOAD(base + i0 + 5u) * float(SIGNS[i0 + 5u]);
            float v6 = LOAD(base + i0 + 6u) * float(SIGNS[i0 + 6u]);
            float v7 = LOAD(base + i0 + 7u) * float(SIGNS[i0 + 7u]);
            fwht512_reg(t, cbase, v0, v1, v2, v3, v4, v5, v6, v7);
            if (gl_SubgroupSize < 64u) barrier();
            buf[i0 + 0u] = v0; buf[i0 + 1u] = v1; buf[i0 + 2u] = v2; buf[i0 + 3u] = v3;
            buf[i0 + 4u] = v4; buf[i0 + 5u] = v5; buf[i0 + 6u] = v6; buf[i0 + 7u] = v7;
        }
        // Stages h = 512 and h = 1024 are purely local per thread t (zero barriers!).
        for (uint k = 0u; k < 8u; ++k) {
            uint j = t8 + k;
            float x0 = buf[j + 0u];
            float x1 = buf[j + 512u];
            float x2 = buf[j + 1024u];
            float x3 = buf[j + 1536u];
            float a0 = x0 + x1, a1 = x0 - x1;
            float a2 = x2 + x3, a3 = x2 - x3;
            OUT[base + j + 0u]    = (a0 + a2) * pc.inv_sqrt_n;
            OUT[base + j + 512u]  = (a1 + a3) * pc.inv_sqrt_n;
            OUT[base + j + 1024u] = (a0 - a2) * pc.inv_sqrt_n;
            OUT[base + j + 1536u] = (a1 - a3) * pc.inv_sqrt_n;
        }
#endif
        return;
    }

    // Generic power-of-two fallback (e.g. n == 256, 1024): bitwise index, zero integer div/mod.
#ifndef P953_COAL_OUT
    for (uint i = t; i < pc.n; i += 64u) buf[i] = LOAD(base + i) * float(SIGNS[i]);
    barrier();
    for (uint h = 1u; h < pc.n; h <<= 1u) {
        uint mask = h - 1u;
        for (uint p = t; p < (pc.n >> 1u); p += 64u) {
            uint i = ((p & ~mask) << 1u) | (p & mask);
            float a = buf[i];
            float b = buf[i + h];
            buf[i] = a + b;
            buf[i + h] = a - b;
        }
        barrier();
    }
    for (uint i = t; i < pc.n; i += 64u) OUT[base + i] = buf[i] * pc.inv_sqrt_n;
#endif
}
