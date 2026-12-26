// Shared body for R2 fast 4-row x 4-token 64-lane/row small-N P953 (5-bit packed, g=256 fp16 scale) GEMM.
// 100% bit-exact reduction tree and 32-weight FMA order with p953_gemv_sn_m2.comp:
//   - 4 rows x up to 4 tokens per 64-thread workgroup (4x X4 reuse vs R1's 1r/WG, 4x fewer WGs,
//     matching p953_gemv_mb's (N/4, (n_tok+3)/4, 1) dispatch grid and 1.07 GB/layer X4 traffic!)
//   - 64 lanes/row striding base += 64 over K32 chunks (4 chunks/lane at K=8192)
//   - Pure-FP32 +-17 decode (PR 64 d31ddee3/0dbc3d97: fma(trunc(f*0.067), 2.0, f), 0-bit exact)
//   - Deferred FP16 scale loads (keeps scale regs free during the 8-vec4 inner dot loop)
//   - ZERO OpVariable Function arrays (fully unrolled token stores)
//   - P953_SN64_FORCE_SG64 != 0: ZERO shared memory, ZERO WG barriers (Adreno 840 sg64 build)
//   - P953_SN64_FORCE_SG64 == 0: 128B shared fallback with 1 barrier for 32-lane desktop GPUs
//   - Exact +0.0 init and precise xor_reduce32 followed by half-wave sum (hw0 + hw1)
// Dispatch: ((N + 3) / 4, (n_tok + 3) / 4, 1) with 64 threads/group. Requires K % 256 == 0.
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer XBuf  { vec4 X4[]; };
layout(set = 0, binding = 1) readonly buffer WABuf { uvec4 W_A[]; };
layout(set = 0, binding = 2) readonly buffer WBBuf { uint W_B[]; };
layout(set = 0, binding = 3) writeonly buffer YBuf { uint16_t Y[]; };

layout(push_constant) uniform PC {
    uint n;
    uint k;
    uint out_offset;
    uint act_mode;
    uint streams;
    uint y_stride;
    uint n_tok;
    uint tok_off;
} pc;

#if P953_SN64_FORCE_SG64 == 0
shared vec4 hw_sum[4][2];
#endif

vec4 sn64_dec4_fp32(uint w, int p0, int p1, int p2, int p3) {
    vec4 f = vec4(bitfieldExtract(int(w), p0, 5), bitfieldExtract(int(w), p1, 5),
                  bitfieldExtract(int(w), p2, 5), bitfieldExtract(int(w), p3, 5));
    return fma(trunc(f * 0.067), vec4(2.0), f);
}

vec4 sn64_dec4_split_fp32(uint wa, int p0, int p1, uint wb, int p2, int p3) {
    vec4 f = vec4(bitfieldExtract(int(wa), p0, 5), bitfieldExtract(int(wa), p1, 5),
                  bitfieldExtract(int(wb), p2, 5), bitfieldExtract(int(wb), p3, 5));
    return fma(trunc(f * 0.067), vec4(2.0), f);
}

float sn64_xor_reduce32(float v) {
    precise float r = v;
    r += subgroupShuffleXor(r, 16u);
    r += subgroupShuffleXor(r, 8u);
    r += subgroupShuffleXor(r, 4u);
    r += subgroupShuffleXor(r, 2u);
    r += subgroupShuffleXor(r, 1u);
    return r;
}

void dot4_4r_m4(uint w0, uint w1, uint w2, uint w3,
                int p0, int p1, int p2, int p3,
                uint xb0, uint xb1, uint xb2, uint xb3, uint xo,
                inout vec4 s0, inout vec4 s1, inout vec4 s2, inout vec4 s3) {
    vec4 x0 = X4[xb0 + xo];
    vec4 x1 = X4[xb1 + xo];
    vec4 x2 = X4[xb2 + xo];
    vec4 x3 = X4[xb3 + xo];
    vec4 w;
    w = sn64_dec4_fp32(w0, p0, p1, p2, p3);
    s0.x = p953_dot4_fma(w, x0, s0.x); s0.y = p953_dot4_fma(w, x1, s0.y);
    s0.z = p953_dot4_fma(w, x2, s0.z); s0.w = p953_dot4_fma(w, x3, s0.w);
    w = sn64_dec4_fp32(w1, p0, p1, p2, p3);
    s1.x = p953_dot4_fma(w, x0, s1.x); s1.y = p953_dot4_fma(w, x1, s1.y);
    s1.z = p953_dot4_fma(w, x2, s1.z); s1.w = p953_dot4_fma(w, x3, s1.w);
    w = sn64_dec4_fp32(w2, p0, p1, p2, p3);
    s2.x = p953_dot4_fma(w, x0, s2.x); s2.y = p953_dot4_fma(w, x1, s2.y);
    s2.z = p953_dot4_fma(w, x2, s2.z); s2.w = p953_dot4_fma(w, x3, s2.w);
    w = sn64_dec4_fp32(w3, p0, p1, p2, p3);
    s3.x = p953_dot4_fma(w, x0, s3.x); s3.y = p953_dot4_fma(w, x1, s3.y);
    s3.z = p953_dot4_fma(w, x2, s3.z); s3.w = p953_dot4_fma(w, x3, s3.w);
}

void dot4_4r_m4_split(uint w0a, uint w0b, uint w1a, uint w1b,
                      uint w2a, uint w2b, uint w3a, uint w3b,
                      int p0, int p1, int p2, int p3,
                      uint xb0, uint xb1, uint xb2, uint xb3, uint xo,
                      inout vec4 s0, inout vec4 s1, inout vec4 s2, inout vec4 s3) {
    vec4 x0 = X4[xb0 + xo];
    vec4 x1 = X4[xb1 + xo];
    vec4 x2 = X4[xb2 + xo];
    vec4 x3 = X4[xb3 + xo];
    vec4 w;
    w = sn64_dec4_split_fp32(w0a, p0, p1, w0b, p2, p3);
    s0.x = p953_dot4_fma(w, x0, s0.x); s0.y = p953_dot4_fma(w, x1, s0.y);
    s0.z = p953_dot4_fma(w, x2, s0.z); s0.w = p953_dot4_fma(w, x3, s0.w);
    w = sn64_dec4_split_fp32(w1a, p0, p1, w1b, p2, p3);
    s1.x = p953_dot4_fma(w, x0, s1.x); s1.y = p953_dot4_fma(w, x1, s1.y);
    s1.z = p953_dot4_fma(w, x2, s1.z); s1.w = p953_dot4_fma(w, x3, s1.w);
    w = sn64_dec4_split_fp32(w2a, p0, p1, w2b, p2, p3);
    s2.x = p953_dot4_fma(w, x0, s2.x); s2.y = p953_dot4_fma(w, x1, s2.y);
    s2.z = p953_dot4_fma(w, x2, s2.z); s2.w = p953_dot4_fma(w, x3, s2.w);
    w = sn64_dec4_split_fp32(w3a, p0, p1, w3b, p2, p3);
    s3.x = p953_dot4_fma(w, x0, s3.x); s3.y = p953_dot4_fma(w, x1, s3.y);
    s3.z = p953_dot4_fma(w, x2, s3.z); s3.w = p953_dot4_fma(w, x3, s3.w);
}

void store_val(uint tok, uint row, float v, float f_streams) {
    uint16_t va = to_bf16(v);
    if (pc.act_mode == 1u) {
        precise float q = bf(va) / f_streams;
        va = to_bf16(tf_silu(cut(q)));
    }
    Y[tok * pc.y_stride + pc.out_offset + row] = va;
}

void store_row_m4(uint row, vec4 r, uint cnt, uint tok0, float f_streams) {
    store_val(tok0 + 0u, row, r.x, f_streams);
    if (cnt >= 2u) store_val(tok0 + 1u, row, r.y, f_streams);
    if (cnt >= 3u) store_val(tok0 + 2u, row, r.z, f_streams);
    if (cnt >= 4u) store_val(tok0 + 3u, row, r.w, f_streams);
}

void reduce_store_row_sg64(uint row, vec4 acc, uint tid, uint cnt, uint tok0, float f_streams) {
    precise float r0 = sn64_xor_reduce32(acc.x);
    r0 += subgroupShuffleXor(r0, 32u);
    precise float r1 = 0.0;
    if (cnt >= 2u) {
        r1 = sn64_xor_reduce32(acc.y);
        r1 += subgroupShuffleXor(r1, 32u);
    }
    precise float r2 = 0.0;
    if (cnt >= 3u) {
        r2 = sn64_xor_reduce32(acc.z);
        r2 += subgroupShuffleXor(r2, 32u);
    }
    precise float r3 = 0.0;
    if (cnt >= 4u) {
        r3 = sn64_xor_reduce32(acc.w);
        r3 += subgroupShuffleXor(r3, 32u);
    }
    if (tid == 0u) {
        store_row_m4(row, vec4(r0, r1, r2, r3), cnt, tok0, f_streams);
    }
}

void main() {
    uint r0 = gl_WorkGroupID.x * 4u;
    uint loc0 = gl_WorkGroupID.y * 4u;
    if (r0 >= pc.n || loc0 >= pc.n_tok) return;

    uint tid = gl_LocalInvocationID.x;
    uint cnt = min(4u, pc.n_tok - loc0);
    uint tok0 = pc.tok_off + loc0;

    bool v1 = (r0 + 1u < pc.n);
    bool v2 = (r0 + 2u < pc.n);
    bool v3 = (r0 + 3u < pc.n);
    uint r1 = v1 ? (r0 + 1u) : r0;
    uint r2 = v2 ? (r0 + 2u) : r0;
    uint r3 = v3 ? (r0 + 3u) : r0;

    uint K4 = pc.k >> 2u;
    uint K32 = pc.k >> 5u;
    uint row_bytes = p953_row_bytes(pc.k);
    uint row_u4  = row_bytes >> 4u;
    uint row_u32 = row_bytes >> 2u;
    uint wb_off  = pc.k >> 3u;
    uint sc_off  = wb_off + K32;

    uint wa0 = r0 * row_u4, wa1 = r1 * row_u4, wa2 = r2 * row_u4, wa3 = r3 * row_u4;
    uint wb0 = r0 * row_u32 + wb_off, wb1 = r1 * row_u32 + wb_off;
    uint wb2 = r2 * row_u32 + wb_off, wb3 = r3 * row_u32 + wb_off;
    uint sc0 = r0 * row_u32 + sc_off, sc1 = r1 * row_u32 + sc_off;
    uint sc2 = r2 * row_u32 + sc_off, sc3 = r3 * row_u32 + sc_off;

    uint xb0 = tok0 * K4;
    uint xb1 = (tok0 + min(1u, cnt - 1u)) * K4;
    uint xb2 = (tok0 + min(2u, cnt - 1u)) * K4;
    uint xb3 = (tok0 + min(3u, cnt - 1u)) * K4;

    precise vec4 acc0 = vec4(0.0);
    precise vec4 acc1 = vec4(0.0);
    precise vec4 acc2 = vec4(0.0);
    precise vec4 acc3 = vec4(0.0);

    for (uint base = 0u; base < K32; base += 64u) {
        uint wi = base + tid;
        if (wi < K32) {
            uvec4 w0a = W_A[wa0 + wi], w1a = W_A[wa1 + wi];
            uvec4 w2a = W_A[wa2 + wi], w3a = W_A[wa3 + wi];
            // Pre-extract top-2-bit slices so w*a components die progressively as xi+0..5 finish
            uint h0 = (w0a.x >> 30u) | ((w0a.y >> 28u) & 12u) | ((w0a.z >> 26u) & 48u) | ((w0a.w >> 24u) & 192u);
            uint h1 = (w1a.x >> 30u) | ((w1a.y >> 28u) & 12u) | ((w1a.z >> 26u) & 48u) | ((w1a.w >> 24u) & 192u);
            uint h2 = (w2a.x >> 30u) | ((w2a.y >> 28u) & 12u) | ((w2a.z >> 26u) & 48u) | ((w2a.w >> 24u) & 192u);
            uint h3 = (w3a.x >> 30u) | ((w3a.y >> 28u) & 12u) | ((w3a.z >> 26u) & 48u) | ((w3a.w >> 24u) & 192u);

            vec4 s0 = vec4(0.0), s1 = vec4(0.0), s2 = vec4(0.0), s3 = vec4(0.0);
            uint xi = wi << 3u;

            dot4_4r_m4(w0a.x, w1a.x, w2a.x, w3a.x, 0, 5, 10, 15,
                       xb0, xb1, xb2, xb3, xi + 0u, s0, s1, s2, s3);
            dot4_4r_m4_split(w0a.x, w0a.y, w1a.x, w1a.y, w2a.x, w2a.y, w3a.x, w3a.y,
                             20, 25, 0, 5, xb0, xb1, xb2, xb3, xi + 1u, s0, s1, s2, s3);
            dot4_4r_m4(w0a.y, w1a.y, w2a.y, w3a.y, 10, 15, 20, 25,
                       xb0, xb1, xb2, xb3, xi + 2u, s0, s1, s2, s3);
            dot4_4r_m4(w0a.z, w1a.z, w2a.z, w3a.z, 0, 5, 10, 15,
                       xb0, xb1, xb2, xb3, xi + 3u, s0, s1, s2, s3);
            dot4_4r_m4_split(w0a.z, w0a.w, w1a.z, w1a.w, w2a.z, w2a.w, w3a.z, w3a.w,
                             20, 25, 0, 5, xb0, xb1, xb2, xb3, xi + 4u, s0, s1, s2, s3);
            dot4_4r_m4(w0a.w, w1a.w, w2a.w, w3a.w, 10, 15, 20, 25,
                       xb0, xb1, xb2, xb3, xi + 5u, s0, s1, s2, s3);

            uint w0b = W_B[wb0 + wi], w1b = W_B[wb1 + wi];
            uint w2b = W_B[wb2 + wi], w3b = W_B[wb3 + wi];
            dot4_4r_m4(w0b, w1b, w2b, w3b, 0, 5, 10, 15,
                       xb0, xb1, xb2, xb3, xi + 6u, s0, s1, s2, s3);
            h0 |= (w0b >> 22u) & 768u;
            h1 |= (w1b >> 22u) & 768u;
            h2 |= (w2b >> 22u) & 768u;
            h3 |= (w3b >> 22u) & 768u;
            dot4_4r_m4_split(w0b, h0, w1b, h1, w2b, h2, w3b, h3,
                             20, 25, 0, 5, xb0, xb1, xb2, xb3, xi + 7u, s0, s1, s2, s3);

            // Deferred scale loads (all weight words dead -> zero extra VGPRs)
            uint g = wi >> 3u;
            uint sci = g >> 1u;
            bool hi = (g & 1u) != 0u;
            vec2 sp0 = unpackHalf2x16(W_B[sc0 + sci]);
            vec2 sp1 = unpackHalf2x16(W_B[sc1 + sci]);
            vec2 sp2 = unpackHalf2x16(W_B[sc2 + sci]);
            vec2 sp3 = unpackHalf2x16(W_B[sc3 + sci]);
            float d0 = hi ? sp0.y : sp0.x;
            float d1 = hi ? sp1.y : sp1.x;
            float d2 = hi ? sp2.y : sp2.x;
            float d3 = hi ? sp3.y : sp3.x;

            precise vec4 p0 = fma(s0, vec4(d0), acc0);
            precise vec4 p1 = fma(s1, vec4(d1), acc1);
            precise vec4 p2 = fma(s2, vec4(d2), acc2);
            precise vec4 p3 = fma(s3, vec4(d3), acc3);
            acc0 = p0; acc1 = p1; acc2 = p2; acc3 = p3;
        }
    }

    float f_streams = float(pc.streams);

#if P953_SN64_FORCE_SG64 != 0
    reduce_store_row_sg64(r0, acc0, tid, cnt, tok0, f_streams);
    if (v1) reduce_store_row_sg64(r1, acc1, tid, cnt, tok0, f_streams);
    if (v2) reduce_store_row_sg64(r2, acc2, tid, cnt, tok0, f_streams);
    if (v3) reduce_store_row_sg64(r3, acc3, tid, cnt, tok0, f_streams);
#else
    if (gl_SubgroupSize >= 64u) {
        reduce_store_row_sg64(r0, acc0, tid, cnt, tok0, f_streams);
        if (v1) reduce_store_row_sg64(r1, acc1, tid, cnt, tok0, f_streams);
        if (v2) reduce_store_row_sg64(r2, acc2, tid, cnt, tok0, f_streams);
        if (v3) reduce_store_row_sg64(r3, acc3, tid, cnt, tok0, f_streams);
    } else {
        uint hw = tid >> 5u;
        uint lane = tid & 31u;
        vec4 q0 = vec4(sn64_xor_reduce32(acc0.x),
                       (cnt >= 2u) ? sn64_xor_reduce32(acc0.y) : 0.0,
                       (cnt >= 3u) ? sn64_xor_reduce32(acc0.z) : 0.0,
                       (cnt >= 4u) ? sn64_xor_reduce32(acc0.w) : 0.0);
        vec4 q1 = vec4(sn64_xor_reduce32(acc1.x),
                       (cnt >= 2u) ? sn64_xor_reduce32(acc1.y) : 0.0,
                       (cnt >= 3u) ? sn64_xor_reduce32(acc1.z) : 0.0,
                       (cnt >= 4u) ? sn64_xor_reduce32(acc1.w) : 0.0);
        vec4 q2 = vec4(sn64_xor_reduce32(acc2.x),
                       (cnt >= 2u) ? sn64_xor_reduce32(acc2.y) : 0.0,
                       (cnt >= 3u) ? sn64_xor_reduce32(acc2.z) : 0.0,
                       (cnt >= 4u) ? sn64_xor_reduce32(acc2.w) : 0.0);
        vec4 q3 = vec4(sn64_xor_reduce32(acc3.x),
                       (cnt >= 2u) ? sn64_xor_reduce32(acc3.y) : 0.0,
                       (cnt >= 3u) ? sn64_xor_reduce32(acc3.z) : 0.0,
                       (cnt >= 4u) ? sn64_xor_reduce32(acc3.w) : 0.0);
        if (lane == 0u) {
            hw_sum[0][hw] = q0;
            hw_sum[1][hw] = q1;
            hw_sum[2][hw] = q2;
            hw_sum[3][hw] = q3;
        }
        barrier();
        if (tid == 0u) {
            precise vec4 s0_f = hw_sum[0][0] + hw_sum[0][1];
            store_row_m4(r0, s0_f, cnt, tok0, f_streams);
            if (v1) {
                precise vec4 s1_f = hw_sum[1][0] + hw_sum[1][1];
                store_row_m4(r1, s1_f, cnt, tok0, f_streams);
            }
            if (v2) {
                precise vec4 s2_f = hw_sum[2][0] + hw_sum[2][1];
                store_row_m4(r2, s2_f, cnt, tok0, f_streams);
            }
            if (v3) {
                precise vec4 s3_f = hw_sum[3][0] + hw_sum[3][1];
                store_row_m4(r3, s3_f, cnt, tok0, f_streams);
            }
        }
    }
#endif
}
