// Exact Cauchy-Schwarz SVD lm_head (TSSVDLH2) on Vulkan — Zero Host Sync!
// Ported from tritspeed PR 6 / V2-33 (`ts_svd_lmhead.comp`) and adapted to TensorFold's Q4 group-64
// `w_lm` + BF16 activations/logits + fused M=1..4 Stage-2 U_packed scan!
//
// Stages (compiled as svd_lmhead_s0.comp .. svd_lmhead_s6.comp with `#define STAGE N`):
//   STAGE 0 (proj_z):            grid (ceil(r/4), n_tok, 1)  -> z[t] = V_r @ h[t]
//   STAGE 1 (norm_perp):         grid (1,         n_tok, 1)  -> ||z||, ||h||, ||h_perp||, scnt=0
//   STAGE 2 (scan_u):            grid (256,       1,     1)  -> reads U_packed ONCE for all n_tok tokens,
//                                                               writes ub[t][v] + 256 dynamic seed_ids[t][wg]
//   STAGE 3 (eval_seeds):        grid (64,        n_tok, 1)  -> exact Q4 group-64 w_lm @ h[t] for 256 seeds
//   STAGE 4 (compute_tau):       grid (1,         n_tok, 1)  -> exact tau[t] (tie-safe 1 BF16 ULP lower bound)
//   STAGE 5 (compact_survivors): grid (256,       n_tok, 1)  -> fill LOGITS with -MAX_FINITE_BF16 (0xFF7F)
//                                                               & atomic compact survivors with ub[t][v] >= tau[t]
//   STAGE 6 (eval_survivors):    grid (128,       n_tok, 1)  -> exact Q4 sparse eval of surv_ids OR dense fallback
//
// Exactness guarantee:
//   - Stage 3 & Stage 6 use the exact same Q4 group-64 `dot16_q4` + `xor_reduce32` + `to_bf16` arithmetic
//     as `q4_gemv_m2.comp`.
//   - Stage 4 subtracts 1 BF16 ULP (`max(abs(tau) * 0.008, 1e-4)`) so even tokens that tie the winner
//     after BF16 rounding survive and break ties identically to dense `q4_gemv_m2` + `argmax_p1`.
//   - Stage 5 writes `0xFF7F` (-3.38953e38, largest finite negative BF16) instead of -INF so `argmax_p1`
//     never false-triggers `NonfiniteLogit`.

#include "common.glsl"

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer XBuf       { uvec4 X8[];        }; // [n_tok * D/8] BF16
layout(set = 0, binding = 1) readonly buffer WBuf       { uvec2 W16[];       }; // [V * D/16] Q4
layout(set = 0, binding = 2) readonly buffer SBuf       { uint16_t SC[];     }; // [V * D/64] BF16
layout(set = 0, binding = 3) readonly buffer BBuf       { uint16_t BI[];     }; // [V * D/64] BF16
layout(set = 0, binding = 4) readonly buffer VrBuf      { float VR[];        }; // [r * D] FP32
layout(set = 0, binding = 5) readonly buffer UBuf       { uint8_t U8[];      }; // [V * u_row_bytes]
layout(set = 0, binding = 6) readonly buffer RhoParBuf  { float RHO_PAR[];   }; // [V] FP32
layout(set = 0, binding = 7) readonly buffer RhoPerpBuf { float RHO_PERP[];  }; // [V] FP32
layout(set = 0, binding = 8) writeonly buffer OutBuf    { uint16_t LOGITS[]; }; // [n_tok * V] BF16
layout(set = 0, binding = 9) buffer ScrBuf              { uint SCR[];        }; // aliased u32/f32/i32

layout(push_constant) uniform PC {
    uint  D;
    uint  V;
    uint  r;
    uint  u_type;       // 0=F32, 1=F16, 2=Q4_0, 8=Q8_0
    uint  n_tok;        // 1..4
    uint  top_k;        // 1 (greedy) or 2 (greedy + exact top2 margin)
    uint  dense_thresh; // e.g. 16384
    float eps_extra;    // extra safety margin * ||h||_2 (e.g. 1e-4)
    uint  slot_words;   // words per token slot in SCR[]
    uint  off_z;
    uint  off_norms;
    uint  off_scnt;
    uint  off_sids;
    uint  off_ssc;
    uint  off_ub;
    uint  off_surv;
} pc; // 16 * 4 = 64 bytes <= 128 B

const uint U_TYPE_F32  = 0u;
const uint U_TYPE_F16  = 1u;
const uint U_TYPE_Q4_0 = 2u;
const uint U_TYPE_Q8_0 = 8u;
const uint16_t PRUNED_BF16 = uint16_t(0xFF7Fu); // -3.38953139e38 (finite negative sentinel)

shared float s_bval[256];
shared int   s_bid[256];
shared float s_z0[512];
shared float s_z1[512];
shared float s_z2[512];
shared float s_z3[512];

float scr_f(uint idx) { return uintBitsToFloat(SCR[idx]); }
void  scr_set_f(uint idx, float v) { SCR[idx] = floatBitsToUint(v); }

float reduce32(uint wid, uint lane, float v) {
    return xor_reduce32(v);
}

float load_fp16_u8(uint byte_off) {
    uint lo = uint(U8[byte_off]);
    uint hi = uint(U8[byte_off + 1u]);
    return unpackHalf2x16(lo | (hi << 8u)).x;
}

float load_f32_u8(uint byte_off) {
    uint b0 = uint(U8[byte_off + 0u]);
    uint b1 = uint(U8[byte_off + 1u]);
    uint b2 = uint(U8[byte_off + 2u]);
    uint b3 = uint(U8[byte_off + 3u]);
    return uintBitsToFloat(b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
}

// Exact Q4 group-64 dot product for row `v` against token `tok`, matching `q4_gemv_m2.comp` lane-by-lane.
float dot_w_exact_q4(uint v, uint tok, uint lane) {
    uint K8  = pc.D >> 3u;
    uint K16 = pc.D >> 4u;
    uint G   = pc.D >> 6u;
    uint G8  = pc.D >> 9u;
    uint qg  = lane >> 2u;
    uint x_base = tok * K8;
    uint w_base = v * K16;
    uint g_base = v * G;

    float acc = 0.0;
    for (uint g8 = 0u; g8 < G8; ++g8) {
        uint wi = (g8 << 5u) + lane;
        uint xi = wi << 1u;
        uvec4 x0 = X8[x_base + xi];
        uvec4 x1 = X8[x_base + xi + 1u];
        float a0 = uintBitsToFloat((x0.x & 0xffffu) << 16u), a1 = uintBitsToFloat(x0.x & 0xffff0000u);
        float a2 = uintBitsToFloat((x0.y & 0xffffu) << 16u), a3 = uintBitsToFloat(x0.y & 0xffff0000u);
        float a4 = uintBitsToFloat((x0.z & 0xffffu) << 16u), a5 = uintBitsToFloat(x0.z & 0xffff0000u);
        float a6 = uintBitsToFloat((x0.w & 0xffffu) << 16u), a7 = uintBitsToFloat(x0.w & 0xffff0000u);
        float a8 = uintBitsToFloat((x1.x & 0xffffu) << 16u), a9 = uintBitsToFloat(x1.x & 0xffff0000u);
        float aa = uintBitsToFloat((x1.y & 0xffffu) << 16u), ab = uintBitsToFloat(x1.y & 0xffff0000u);
        float ac = uintBitsToFloat((x1.z & 0xffffu) << 16u), ad = uintBitsToFloat(x1.z & 0xffff0000u);
        float ae = uintBitsToFloat((x1.w & 0xffffu) << 16u), af = uintBitsToFloat(x1.w & 0xffff0000u);
        float asum = (((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))) +
                     (((a8 + a9) + (aa + ab)) + ((ac + ad) + (ae + af)));

        uint gi = g_base + (g8 << 3u) + qg;
        float sc = bf(SC[gi]);
        float bi = bf(BI[gi]);
        uvec2 w = W16[w_base + wi];
        uint w0 = w.x, w1 = w.y;

        float s = float(w0 & 15u) * a0;
        s = fma(float((w0 >> 4u)  & 15u), a1, s);
        s = fma(float((w0 >> 8u)  & 15u), a2, s);
        s = fma(float((w0 >> 12u) & 15u), a3, s);
        s = fma(float((w0 >> 16u) & 15u), a4, s);
        s = fma(float((w0 >> 20u) & 15u), a5, s);
        s = fma(float((w0 >> 24u) & 15u), a6, s);
        s = fma(float(w0 >> 28u),         a7, s);
        s = fma(float(w1 & 15u),          a8, s);
        s = fma(float((w1 >> 4u)  & 15u), a9, s);
        s = fma(float((w1 >> 8u)  & 15u), aa, s);
        s = fma(float((w1 >> 12u) & 15u), ab, s);
        s = fma(float((w1 >> 16u) & 15u), ac, s);
        s = fma(float((w1 >> 20u) & 15u), ad, s);
        s = fma(float((w1 >> 24u) & 15u), ae, s);
        s = fma(float(w1 >> 28u),         af, s);
        acc += fma(s, sc, bi * asum);
    }
    return acc;
}

float load_x_elem(uint tok, uint d) {
    uint K8 = pc.D >> 3u;
    uvec4 xv = X8[tok * K8 + (d >> 3u)];
    uint word = ((d & 6u) == 0u) ? xv.x : (((d & 6u) == 2u) ? xv.y : (((d & 6u) == 4u) ? xv.z : xv.w));
    uint bits = ((d & 1u) == 0u) ? ((word & 0xffffu) << 16u) : (word & 0xffff0000u);
    return uintBitsToFloat(bits);
}

void main() {
    const uint tid  = gl_LocalInvocationID.x;
    const uint wid  = tid >> 5u; // 0..3
    const uint lane = tid & 31u; // 0..31

#if STAGE == 0
    // Stage 0: z[tok][k] = V_r[k] · h[tok], grid = (ceil(r/4), n_tok, 1)
    const uint tok = gl_WorkGroupID.y;
    if (tok >= pc.n_tok) return;
    const uint sbase = tok * pc.slot_words;
    const uint k = gl_WorkGroupID.x * 4u + wid;
    const bool valid_k = (k < pc.r);
    float acc = 0.0;
    if (valid_k) {
        const uint K8 = pc.D >> 3u;
        const uint x_base = tok * K8;
        const uint vr_base = k * pc.D;
        for (uint g = lane; g < K8; g += 32u) {
            uvec4 xv = X8[x_base + g];
            uint d0 = g << 3u;
            acc = fma(VR[vr_base + d0 + 0u], uintBitsToFloat((xv.x & 0xffffu) << 16u), acc);
            acc = fma(VR[vr_base + d0 + 1u], uintBitsToFloat(xv.x & 0xffff0000u),      acc);
            acc = fma(VR[vr_base + d0 + 2u], uintBitsToFloat((xv.y & 0xffffu) << 16u), acc);
            acc = fma(VR[vr_base + d0 + 3u], uintBitsToFloat(xv.y & 0xffff0000u),      acc);
            acc = fma(VR[vr_base + d0 + 4u], uintBitsToFloat((xv.z & 0xffffu) << 16u), acc);
            acc = fma(VR[vr_base + d0 + 5u], uintBitsToFloat(xv.z & 0xffff0000u),      acc);
            acc = fma(VR[vr_base + d0 + 6u], uintBitsToFloat((xv.w & 0xffffu) << 16u), acc);
            acc = fma(VR[vr_base + d0 + 7u], uintBitsToFloat(xv.w & 0xffff0000u),      acc);
        }
    }
    const float val = reduce32(wid, lane, acc);
    if (valid_k && lane == 0u) {
        scr_set_f(sbase + pc.off_z + k, val);
    }

#elif STAGE == 1
    // Stage 1: ||z||, ||h||, ||h_perp|| + reset scnt = 0, grid = (1, n_tok, 1)
    const uint tok = gl_WorkGroupID.y;
    if (tok >= pc.n_tok) return;
    const uint sbase = tok * pc.slot_words;

    float z_sq = 0.0;
    for (uint k = tid; k < pc.r; k += 128u) {
        float zk = scr_f(sbase + pc.off_z + k);
        s_z0[k] = zk;
        z_sq = fma(zk, zk, z_sq);
    }
    barrier();

    float h_sq = 0.0;
    float r_sq = 0.0;
    for (uint d = tid; d < pc.D; d += 128u) {
        float hv = load_x_elem(tok, d);
        h_sq = fma(hv, hv, h_sq);
        float proj = 0.0;
        for (uint k = 0u; k < pc.r; ++k) {
            proj = fma(VR[k * pc.D + d], s_z0[k], proj);
        }
        float diff = hv - proj;
        r_sq = fma(diff, diff, r_sq);
    }

    float zw = reduce32(wid, lane, z_sq);
    if (lane == 0u) s_bval[wid] = zw;
    barrier();
    float z_tot = (s_bval[0] + s_bval[1]) + (s_bval[2] + s_bval[3]);

    float hw = reduce32(wid, lane, h_sq);
    if (lane == 0u) s_bval[wid] = hw;
    barrier();
    float h_tot = (s_bval[0] + s_bval[1]) + (s_bval[2] + s_bval[3]);

    float rw = reduce32(wid, lane, r_sq);
    if (lane == 0u) s_bval[wid] = rw;
    barrier();
    float r_tot = (s_bval[0] + s_bval[1]) + (s_bval[2] + s_bval[3]);

    if (tid == 0u) {
        float norm_z = sqrt(max(z_tot, 0.0));
        float norm_h = sqrt(max(h_tot, 0.0));
        float norm_perp = sqrt(max(r_tot, 0.0)) + 1.0e-5 * norm_h;
        scr_set_f(sbase + pc.off_norms + 0u, norm_z);
        scr_set_f(sbase + pc.off_norms + 1u, norm_perp);
        scr_set_f(sbase + pc.off_norms + 2u, -1.0 / 0.0);
        scr_set_f(sbase + pc.off_norms + 3u, norm_h);
        SCR[sbase + pc.off_scnt] = 0u;
    }

#elif STAGE == 2
    // Stage 2: Fused multi-token U_packed scan! Reads U_packed + rho_par + rho_perp ONCE for all n_tok (1..4)!
    // grid = (256, 1, 1)
    const uint nt = pc.n_tok;
    for (uint k = tid; k < pc.r; k += 128u) {
        s_z0[k] = scr_f(0u * pc.slot_words + pc.off_z + k);
        if (nt >= 2u) s_z1[k] = scr_f(1u * pc.slot_words + pc.off_z + k);
        if (nt >= 3u) s_z2[k] = scr_f(2u * pc.slot_words + pc.off_z + k);
        if (nt >= 4u) s_z3[k] = scr_f(3u * pc.slot_words + pc.off_z + k);
    }
    barrier();

    float nz[4], np[4], et[4];
    for (uint t = 0u; t < nt; ++t) {
        uint sb = t * pc.slot_words;
        nz[t] = scr_f(sb + pc.off_norms + 0u);
        np[t] = scr_f(sb + pc.off_norms + 1u);
        et[t] = pc.eps_extra * scr_f(sb + pc.off_norms + 3u);
    }

    float best_v0 = -1.0 / 0.0, best_v1 = -1.0 / 0.0, best_v2 = -1.0 / 0.0, best_v3 = -1.0 / 0.0;
    int   best_i0 = -1,         best_i1 = -1,         best_i2 = -1,         best_i3 = -1;

    const uint gw = gl_WorkGroupID.x * 4u + wid;
    const uint total_w = gl_NumWorkGroups.x * 4u;
    const uint v_limit = ((pc.V + 3u) / 4u) * 4u;
    const uint nb = pc.r >> 5u;

    for (uint v = gw; v < v_limit; v += total_w) {
        const bool valid_v = (v < pc.V);
        float p0 = 0.0, p1 = 0.0, p2 = 0.0, p3 = 0.0;
        if (valid_v) {
            if (pc.u_type == U_TYPE_Q8_0) {
                uint row_b = v * nb * 34u;
                for (uint ib = 0u; ib < nb; ++ib) {
                    uint blk = row_b + ib * 34u;
                    float d = load_fp16_u8(blk);
                    uint raw = uint(U8[blk + 2u + lane]);
                    float q = float(int(raw << 24u) >> 24);
                    float w = d * q;
                    uint k = (ib << 5u) + lane;
                    p0 = fma(w, s_z0[k], p0);
                    if (nt >= 2u) p1 = fma(w, s_z1[k], p1);
                    if (nt >= 3u) p2 = fma(w, s_z2[k], p2);
                    if (nt >= 4u) p3 = fma(w, s_z3[k], p3);
                }
            } else if (pc.u_type == U_TYPE_Q4_0) {
                uint row_b = v * nb * 18u;
                uint half_l = lane & 15u;
                bool hi_nib = (lane >= 16u);
                for (uint ib = 0u; ib < nb; ++ib) {
                    uint blk = row_b + ib * 18u;
                    float d = load_fp16_u8(blk);
                    uint byte = uint(U8[blk + 2u + half_l]);
                    int q = int(hi_nib ? (byte >> 4u) : (byte & 15u)) - 8;
                    float w = d * float(q);
                    uint k = (ib << 5u) + lane;
                    p0 = fma(w, s_z0[k], p0);
                    if (nt >= 2u) p1 = fma(w, s_z1[k], p1);
                    if (nt >= 3u) p2 = fma(w, s_z2[k], p2);
                    if (nt >= 4u) p3 = fma(w, s_z3[k], p3);
                }
            } else if (pc.u_type == U_TYPE_F16) {
                uint row_b = v * pc.r * 2u;
                for (uint k = lane; k < pc.r; k += 32u) {
                    float w = load_fp16_u8(row_b + k * 2u);
                    p0 = fma(w, s_z0[k], p0);
                    if (nt >= 2u) p1 = fma(w, s_z1[k], p1);
                    if (nt >= 3u) p2 = fma(w, s_z2[k], p2);
                    if (nt >= 4u) p3 = fma(w, s_z3[k], p3);
                }
            } else {
                uint row_b = v * pc.r * 4u;
                for (uint k = lane; k < pc.r; k += 32u) {
                    float w = load_f32_u8(row_b + k * 4u);
                    p0 = fma(w, s_z0[k], p0);
                    if (nt >= 2u) p1 = fma(w, s_z1[k], p1);
                    if (nt >= 3u) p2 = fma(w, s_z2[k], p2);
                    if (nt >= 4u) p3 = fma(w, s_z3[k], p3);
                }
            }
        }
        float s0 = reduce32(wid, lane, p0);
        float s1 = (nt >= 2u) ? reduce32(wid, lane, p1) : 0.0;
        float s2 = (nt >= 3u) ? reduce32(wid, lane, p2) : 0.0;
        float s3 = (nt >= 4u) ? reduce32(wid, lane, p3) : 0.0;

        if (valid_v && lane == 0u) {
            float rp = RHO_PAR[v];
            float rq = RHO_PERP[v];
            scr_set_f(0u * pc.slot_words + pc.off_ub + v, s0 + rp * nz[0] + rq * np[0] + et[0]);
            if (s0 > best_v0) { best_v0 = s0; best_i0 = int(v); }
            if (nt >= 2u) {
                scr_set_f(1u * pc.slot_words + pc.off_ub + v, s1 + rp * nz[1] + rq * np[1] + et[1]);
                if (s1 > best_v1) { best_v1 = s1; best_i1 = int(v); }
            }
            if (nt >= 3u) {
                scr_set_f(2u * pc.slot_words + pc.off_ub + v, s2 + rp * nz[2] + rq * np[2] + et[2]);
                if (s2 > best_v2) { best_v2 = s2; best_i2 = int(v); }
            }
            if (nt >= 4u) {
                scr_set_f(3u * pc.slot_words + pc.off_ub + v, s3 + rp * nz[3] + rq * np[3] + et[3]);
                if (s3 > best_v3) { best_v3 = s3; best_i3 = int(v); }
            }
        }
    }

    // Store per-WG best seed for each token
    for (uint t = 0u; t < nt; ++t) {
        if (lane == 0u) {
            s_bval[wid] = (t == 0u) ? best_v0 : ((t == 1u) ? best_v1 : ((t == 2u) ? best_v2 : best_v3));
            s_bid[wid]  = (t == 0u) ? best_i0 : ((t == 1u) ? best_i1 : ((t == 2u) ? best_i2 : best_i3));
        }
        barrier();
        if (tid == 0u && gl_WorkGroupID.x < 256u) {
            float mv = s_bval[0];
            int   mi = s_bid[0];
            for (uint w = 1u; w < 4u; ++w) {
                if (s_bval[w] > mv) { mv = s_bval[w]; mi = s_bid[w]; }
            }
            SCR[t * pc.slot_words + pc.off_sids + gl_WorkGroupID.x] = uint(mi);
        }
        barrier();
    }

#elif STAGE == 3
    // Stage 3: Exact Q4 eval of 256 dynamic seeds per token, grid = (64, n_tok, 1)
    const uint tok = gl_WorkGroupID.y;
    if (tok >= pc.n_tok) return;
    const uint sbase = tok * pc.slot_words;
    const uint seed_idx = gl_WorkGroupID.x * 4u + wid;
    int v = (seed_idx < 256u) ? int(SCR[sbase + pc.off_sids + seed_idx]) : -1;
    bool ok = (v >= 0 && uint(v) < pc.V);
    float partial = ok ? dot_w_exact_q4(uint(v), tok, lane) : 0.0;
    float val = reduce32(wid, lane, partial);
    if (seed_idx < 256u && lane == 0u) {
        scr_set_f(sbase + pc.off_ssc + seed_idx, ok ? val : (-1.0 / 0.0));
    }

#elif STAGE == 4
    // Stage 4: Exact tie-safe tau from 256 evaluated seeds, grid = (1, n_tok, 1)
    const uint tok = gl_WorkGroupID.y;
    if (tok >= pc.n_tok) return;
    const uint sbase = tok * pc.slot_words;
    for (uint i = tid; i < 256u; i += 128u) {
        s_bid[i]  = int(SCR[sbase + pc.off_sids + i]);
        s_bval[i] = scr_f(sbase + pc.off_ssc + i);
    }
    barrier();

    if (tid == 0u) {
        float top1 = -1.0 / 0.0;
        int   id1  = -1;
        float top2 = -1.0 / 0.0;
        int   id2  = -1;
        for (uint i = 0u; i < 256u; ++i) {
            int id = s_bid[i];
            float val = s_bval[i];
            if (id < 0 || uint(id) >= pc.V || isnan(val) || isinf(val)) continue;
            if (id == id1 || id == id2) continue;
            if (val > top1) {
                top2 = top1; id2 = id1;
                top1 = val;  id1 = id;
            } else if (val > top2) {
                top2 = val;  id2 = id;
            }
        }
        float raw_tau = (pc.top_k >= 2u && id2 >= 0) ? top2 : top1;
        // Subtract 1 BF16 ULP (~2^-7 = 0.0078125 * |tau|) so any candidate rounding to the same BF16
        // value as the winner still survives and breaks ties identically to dense q4_gemv_m2 + argmax.
        float safe_tau = (!isinf(raw_tau) && !isnan(raw_tau))
            ? (raw_tau - max(abs(raw_tau) * 0.008, 1.0e-4))
            : (-1.0 / 0.0);
        scr_set_f(sbase + pc.off_norms + 2u, safe_tau);
    }

#elif STAGE == 5
    // Stage 5: Fill LOGITS with finite negative sentinel & compact survivors ub >= tau, grid = (256, n_tok, 1)
    const uint tok = gl_WorkGroupID.y;
    if (tok >= pc.n_tok) return;
    const uint sbase = tok * pc.slot_words;
    const float tau = scr_f(sbase + pc.off_norms + 2u);
    const bool tau_finite = !isinf(tau) && !isnan(tau);
    const uint lbase = tok * pc.V;
    const uint gtid = gl_WorkGroupID.x * 128u + tid;
    const uint stride = gl_NumWorkGroups.x * 128u;
    for (uint v = gtid; v < pc.V; v += stride) {
        LOGITS[lbase + v] = PRUNED_BF16;
        if (!tau_finite || scr_f(sbase + pc.off_ub + v) >= tau) {
            uint pos = atomicAdd(SCR[sbase + pc.off_scnt], 1u);
            if (pos < pc.dense_thresh) {
                SCR[sbase + pc.off_surv + pos] = v;
            }
        }
    }

#elif STAGE == 6
    // Stage 6: Exact Q4 evaluation of surviving rows OR exact dense fallback, grid = (128, n_tok, 1)
    const uint tok = gl_WorkGroupID.y;
    if (tok >= pc.n_tok) return;
    const uint sbase = tok * pc.slot_words;
    const uint lbase = tok * pc.V;
    const uint cnt = SCR[sbase + pc.off_scnt];
    const float tau = scr_f(sbase + pc.off_norms + 2u);
    const bool do_dense = (isinf(tau) || isnan(tau) || cnt == 0u || cnt > pc.dense_thresh);

    const uint gw = gl_WorkGroupID.x * 4u + wid;
    const uint total_w = gl_NumWorkGroups.x * 4u;

    if (do_dense) {
        const uint v_limit = ((pc.V + 3u) / 4u) * 4u;
        for (uint v = gw; v < v_limit; v += total_w) {
            const bool valid_v = (v < pc.V);
            float partial = valid_v ? dot_w_exact_q4(v, tok, lane) : 0.0;
            float val = reduce32(wid, lane, partial);
            if (valid_v && lane == 0u) {
                LOGITS[lbase + v] = to_bf16(val);
            }
        }
    } else {
        const uint cnt_limit = ((cnt + 3u) / 4u) * 4u;
        for (uint idx = gw; idx < cnt_limit; idx += total_w) {
            uint v = (idx < cnt) ? SCR[sbase + pc.off_surv + idx] : 0xffffffffu;
            bool ok = (idx < cnt && v < pc.V);
            float partial = ok ? dot_w_exact_q4(v, tok, lane) : 0.0;
            float val = reduce32(wid, lane, partial);
            if (ok && lane == 0u) {
                LOGITS[lbase + v] = to_bf16(val);
            }
        }
    }
#endif
}
