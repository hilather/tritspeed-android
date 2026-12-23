// Shared body for high-occupancy fused-pass bit-exact batched GDN Part 2a (Recurrent Delta Rule).
// Included by gdn_recur_mb_reg.comp, gdn_recur_mb_hyb.comp, and gdn_recur_mb_l2r.comp after defining:
//   GDN_MB_REG_ROWS   : 80, 108, or 128 (number of state rows held in explicit vec4 registers, zero local arrays)
//   GDN_MB_TAIL_SHMEM : 1 = remaining (128 - GDN_MB_REG_ROWS) rows in shared float sh_state,
//                       0 = remaining rows in global L2 STATE[init_base] (in-place 1-bank until final pair)
//
// Design for 64-lane Adreno 840 (32 KB LM/SP, 48 vec4 GPRs/lane, requiredSubgroupSize=64):
//   - Dispatch: (values, 2, 1) = (32, 2, 1) with local_size_x = 64 (1 full 64-lane wave/WG, 0 masked lanes,
//     1-wave packing granularity in both RF and LM, zero cross-wave barrier wait).
//   - Shared memory: 2-slot sh_q[128] (2 KB) + 3-slot sh_k[192] (3 KB) = 5.0 KB vec4 ring buffer
//     (4x fewer uniform LM loads per pair + 100% coalesced 128-bit FRONT loads + 1 barrier/pair).
//   - Fuses Pass 2 (pair u) + Pass 1 (pair u+1) using exact single-source CORE4 macros from
//     gdn_recur_pair.glsl -> 5 independent FMA chains in-flight, 1R+1W on any tail state rows,
//     and prefetches pair u+1's q, k[u+2], and X/FRONT[v]/exp/log/sigmoid scalars BEFORE the fused loop.
//   - Final pair (u = n_units - 1) hoisted outside hot loop for a branch-free, I-cache-friendly inner loop
//     and exact 2-bank STATE[last_bank] = S_{n-2}, STATE[alt_bank] = S_n preservation.
//   - Writes raw BF16-rounded y0/y1 to OUT[]; gdn_recur_norm_mb.comp applies GDN_RECUR_PAIR_NORM_OUT_YF.

#include "common.glsl"
#include "gdn_recur_pair.glsl"

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer XBuf { uint16_t X[]; };        // [n_tok * x_stride]
layout(set = 0, binding = 1) readonly buffer FrontBuf { float FRONT[]; };  // [n_tok * ch]
layout(set = 0, binding = 2) buffer StateBuf { float STATE[]; };           // [2 * values * 128 * 128]
layout(set = 0, binding = 3) readonly buffer AlogBuf { float ALOG[]; };    // [values]
layout(set = 0, binding = 4) readonly buffer DtBuf { float DT[]; };        // [values]
layout(set = 0, binding = 5) readonly buffer NormBuf { float NORM[]; };    // [128] (7-binding compat)
layout(set = 0, binding = 6) writeonly buffer OutBuf { uint16_t OUT[]; };  // [n_tok * values * 128]

layout(push_constant) uniform PC {
    uint keys;          // 16
    uint values;        // 32
    uint gate_sigmoid;  // 1 = sigmoid, 0 = silu
    uint norm_mid_bf16; // 1 = true
    float eps;
    uint cur_bank;      // 0 or 1 (starting bank)
    uint x_stride;      // element stride between tokens in X (PW_STRIDE)
    uint n_tok;         // even, >= 2
    uint tok_off;       // starting token offset in X, FRONT, OUT
} pc;

// 2-slot sh_q (slot 0: [0..63], slot 1: [64..127]; within slot: [0..31]=q0, [32..63]=q1) = 2,048 B
// 3-slot sh_k (slots 0/64/128; within slot: [0..31]=k0, [32..63]=k1)                     = 3,072 B
shared vec4 sh_q[128];
shared vec4 sh_k[192];

#if GDN_MB_TAIL_SHMEM && (GDN_MB_REG_ROWS < 128)
shared float sh_state[(128u - uint(GDN_MB_REG_ROWS)) * 64u];
#endif

// Zero-branch coalesced 128-bit load: lanes 0..31 load token 0's 128 floats, lanes 32..63 load token 1's 128 floats.
#define GDN_LOAD_QK_V4(BASE_F, QK_HEAD, SH_ARR, SLOT_OFF) \
    { \
        uint _src = (BASE_F) + (QK_HEAD) + ((tid >> 5u) * ch) + ((tid & 31u) << 2u); \
        SH_ARR[(SLOT_OFF) + tid] = vec4(FRONT[_src], FRONT[_src + 1u], FRONT[_src + 2u], FRONT[_src + 3u]); \
    }

#define GDN_LOAD_SR(J4, VEC) \
    vec4 VEC = vec4( \
        STATE[init_base + (((J4) << 2u) + 0u) * 128u + d], \
        STATE[init_base + (((J4) << 2u) + 1u) * 128u + d], \
        STATE[init_base + (((J4) << 2u) + 2u) * 128u + d], \
        STATE[init_base + (((J4) << 2u) + 3u) * 128u + d] \
    );

#define GDN_STORE_SR(BASE, J4, VEC) \
    STATE[(BASE) + (((J4) << 2u) + 0u) * 128u + d] = (VEC).x; \
    STATE[(BASE) + (((J4) << 2u) + 1u) * 128u + d] = (VEC).y; \
    STATE[(BASE) + (((J4) << 2u) + 2u) * 128u + d] = (VEC).z; \
    STATE[(BASE) + (((J4) << 2u) + 3u) * 128u + d] = (VEC).w;

#define GDN_APPLY_80(OP) \
    OP(0u,  sr0)  OP(1u,  sr1)  OP(2u,  sr2)  OP(3u,  sr3) \
    OP(4u,  sr4)  OP(5u,  sr5)  OP(6u,  sr6)  OP(7u,  sr7) \
    OP(8u,  sr8)  OP(9u,  sr9)  OP(10u, sr10) OP(11u, sr11) \
    OP(12u, sr12) OP(13u, sr13) OP(14u, sr14) OP(15u, sr15) \
    OP(16u, sr16) OP(17u, sr17) OP(18u, sr18) OP(19u, sr19)

#if GDN_MB_REG_ROWS >= 108
#define GDN_APPLY_108(OP) \
    OP(20u, sr20) OP(21u, sr21) OP(22u, sr22) OP(23u, sr23) \
    OP(24u, sr24) OP(25u, sr25) OP(26u, sr26)
#else
#define GDN_APPLY_108(OP)
#endif

#if GDN_MB_REG_ROWS >= 128
#define GDN_APPLY_128(OP) \
    OP(27u, sr27) OP(28u, sr28) OP(29u, sr29) OP(30u, sr30) OP(31u, sr31)
#else
#define GDN_APPLY_128(OP)
#endif

#define GDN_FOR_EACH_SR(OP) GDN_APPLY_80(OP) GDN_APPLY_108(OP) GDN_APPLY_128(OP)

#define GDN_OP_LOAD(J4, V)       GDN_LOAD_SR(J4, V)
#define GDN_OP_STORE_LAST(J4, V) GDN_STORE_SR(last_base, J4, V)
#define GDN_OP_STORE_ALT(J4, V)  GDN_STORE_SR(alt_base, J4, V)
#define GDN_OP_PASS1(J4, V) \
    GDN_RECUR_PAIR_PASS1_STEP4_V4(sh_k[(J4)], sh_k[32u + (J4)], V.x, V.y, V.z, V.w, dot_k0_k1, p0_raw, p1_s0)
#define GDN_OP_FUSED(J4, V) \
    GDN_RECUR_PAIR_FUSED_STEP4_V4( \
        sh_k[k_cur + (J4)], sh_k[k_cur + 32u + (J4)], \
        sh_q[q_cur + (J4)], sh_q[q_cur + 32u + (J4)], \
        sh_k[k_nxt + (J4)], sh_k[k_nxt + 32u + (J4)], \
        V.x, V.y, V.z, V.w, V.x, V.y, V.z, V.w, ndot, np0, np1)
#define GDN_OP_PASS2(J4, V) \
    GDN_RECUR_PAIR_PASS2_STEP4_V4( \
        sh_k[k_cur + (J4)], sh_k[k_cur + 32u + (J4)], \
        sh_q[q_cur + (J4)], sh_q[q_cur + 32u + (J4)], \
        V.x, V.y, V.z, V.w, V.x, V.y, V.z, V.w)

void main() {
    if (pc.n_tok < 2u) return;
    uint tid = gl_LocalInvocationID.x;            // 0..63
    uint head = gl_WorkGroupID.x;                 // 0..values-1
    uint tile = gl_WorkGroupID.y;                 // 0..1
    uint d = tile * 64u + tid;                    // 0..127
    uint ch = pc.keys * 256u + pc.values * 128u;
    uint kh = head / (pc.values / pc.keys);
    uint bank_elems = pc.values * 128u * 128u;
    uint out_stride = pc.values * 128u;
    uint n_units = pc.n_tok >> 1u;

    float alog = exp(ALOG[head]);
    float dt = DT[head];

    uint init_base = pc.cur_bank * bank_elems + head * 128u * 128u;
    uint last_bank = pc.cur_bank ^ ((n_units - 1u) & 1u);
    uint alt_bank = 1u - last_bank;
    uint last_base = last_bank * bank_elems + head * 128u * 128u;
    uint alt_base = alt_bank * bank_elems + head * 128u * 128u;

    uint q_head = kh * 128u;
    uint k_head = pc.keys * 128u + kh * 128u;
    uint v_off = 2u * pc.keys * 128u + head * 128u + d;

    // Prologue: stage pair 0 q/k (slot 0) and pair 1 k (slot 1) BEFORE loading initial STATE.
    uint f_init0 = pc.tok_off * ch;
    GDN_LOAD_QK_V4(f_init0, q_head, sh_q, 0u)
    GDN_LOAD_QK_V4(f_init0, k_head, sh_k, 0u)
    if (n_units > 1u) {
        GDN_LOAD_QK_V4(f_init0 + 2u * ch, k_head, sh_k, 64u)
    }

    GDN_FOR_EACH_SR(GDN_OP_LOAD)

#if GDN_MB_TAIL_SHMEM && (GDN_MB_REG_ROWS < 128)
    for (uint j = uint(GDN_MB_REG_ROWS); j < 128u; j += 4u) {
        uint jj = j - uint(GDN_MB_REG_ROWS);
        sh_state[(jj + 0u) * 64u + tid] = STATE[init_base + (j + 0u) * 128u + d];
        sh_state[(jj + 1u) * 64u + tid] = STATE[init_base + (j + 1u) * 128u + d];
        sh_state[(jj + 2u) * 64u + tid] = STATE[init_base + (j + 2u) * 128u + d];
        sh_state[(jj + 3u) * 64u + tid] = STATE[init_base + (j + 3u) * 128u + d];
    }
#endif

    barrier();

    // Pair 0 scalars + Pass 1 + corrections (exact shared-source macros).
    uint x_init0 = pc.tok_off * pc.x_stride;
    uint x_init1 = x_init0 + pc.x_stride;
    GDN_RECUR_PAIR_SCALARS(
        x_init0 + ch + pc.values * 129u + head,
        x_init0 + ch + pc.values * 128u + head,
        f_init0 + v_off,
        x_init1 + ch + pc.values * 129u + head,
        x_init1 + ch + pc.values * 128u + head,
        f_init0 + ch + v_off
    )
    float dot_k0_k1 = 0.0;
    float p0_raw = 0.0;
    float p1_s0 = 0.0;
    float correction0, correction1;

    GDN_FOR_EACH_SR(GDN_OP_PASS1)
#if GDN_MB_REG_ROWS < 128
    for (uint j4 = uint(GDN_MB_REG_ROWS) >> 2u; j4 < 32u; ++j4) {
#if GDN_MB_TAIL_SHMEM
        uint jj = (j4 << 2u) - uint(GDN_MB_REG_ROWS);
        float s0 = sh_state[(jj + 0u) * 64u + tid];
        float s1 = sh_state[(jj + 1u) * 64u + tid];
        float s2 = sh_state[(jj + 2u) * 64u + tid];
        float s3 = sh_state[(jj + 3u) * 64u + tid];
#else
        uint j = j4 << 2u;
        float s0 = STATE[init_base + (j + 0u) * 128u + d];
        float s1 = STATE[init_base + (j + 1u) * 128u + d];
        float s2 = STATE[init_base + (j + 2u) * 128u + d];
        float s3 = STATE[init_base + (j + 3u) * 128u + d];
#endif
        GDN_RECUR_PAIR_PASS1_STEP4_V4(sh_k[j4], sh_k[32u + j4], s0, s1, s2, s3, dot_k0_k1, p0_raw, p1_s0)
    }
#endif
    GDN_RECUR_PAIR_COMPUTE_CORR()

    uint q_cur = 0u;
    uint k_cur = 0u;
    uint k_nxt = 64u;
    uint k_pf  = 128u;

    // Hot loop: pairs 0 .. n_units-2 (pure fused Pass2(u) + Pass1(u+1), 1 barrier/pair, overlapped prefetch).
    for (uint u = 0u; u + 1u < n_units; ++u) {
        uint t0 = pc.tok_off + (u << 1u);
        uint t1 = t0 + 1u;
        uint q_nxt = 64u - q_cur;

        // Prefetch q[u+1], k[u+2], and pair u+1 scalars BEFORE the fused Pass2+Pass1 loop.
        uint nt0 = t0 + 2u;
        uint nt1 = nt0 + 1u;
        uint nf0 = nt0 * ch;
        uint nf1 = nt1 * ch;
        GDN_LOAD_QK_V4(nf0, q_head, sh_q, q_nxt)
        if (u + 2u < n_units) {
            GDN_LOAD_QK_V4(nf0 + 2u * ch, k_head, sh_k, k_pf)
        }

        uint nx0 = nt0 * pc.x_stride;
        uint nx1 = nt1 * pc.x_stride;
        float n_decay0, n_beta0, n_vd0, n_decay1, n_beta1, n_vd1;
        {
            GDN_RECUR_PAIR_SCALARS(
                nx0 + ch + pc.values * 129u + head,
                nx0 + ch + pc.values * 128u + head,
                nf0 + v_off,
                nx1 + ch + pc.values * 129u + head,
                nx1 + ch + pc.values * 128u + head,
                nf1 + v_off
            )
            n_decay0 = decay0; n_beta0 = beta0; n_vd0 = vd0;
            n_decay1 = decay1; n_beta1 = beta1; n_vd1 = vd1;
        }

        float y0 = 0.0;
        float y1 = 0.0;
        float ndot = 0.0;
        float np0 = 0.0;
        float np1 = 0.0;

        GDN_FOR_EACH_SR(GDN_OP_FUSED)
#if GDN_MB_REG_ROWS < 128
        for (uint j4 = uint(GDN_MB_REG_ROWS) >> 2u; j4 < 32u; ++j4) {
#if GDN_MB_TAIL_SHMEM
            uint jj = (j4 << 2u) - uint(GDN_MB_REG_ROWS);
            uint i0 = (jj + 0u) * 64u + tid;
            uint i1 = (jj + 1u) * 64u + tid;
            uint i2 = (jj + 2u) * 64u + tid;
            uint i3 = (jj + 3u) * 64u + tid;
            float r0 = sh_state[i0], r1 = sh_state[i1], r2 = sh_state[i2], r3 = sh_state[i3];
            GDN_RECUR_PAIR_FUSED_STEP4_V4(
                sh_k[k_cur + j4], sh_k[k_cur + 32u + j4],
                sh_q[q_cur + j4], sh_q[q_cur + 32u + j4],
                sh_k[k_nxt + j4], sh_k[k_nxt + 32u + j4],
                r0, r1, r2, r3, sh_state[i0], sh_state[i1], sh_state[i2], sh_state[i3],
                ndot, np0, np1)
#else
            uint j = j4 << 2u;
            uint o0 = init_base + (j + 0u) * 128u + d;
            uint o1 = init_base + (j + 1u) * 128u + d;
            uint o2 = init_base + (j + 2u) * 128u + d;
            uint o3 = init_base + (j + 3u) * 128u + d;
            float r0 = STATE[o0], r1 = STATE[o1], r2 = STATE[o2], r3 = STATE[o3];
            GDN_RECUR_PAIR_FUSED_STEP4_V4(
                sh_k[k_cur + j4], sh_k[k_cur + 32u + j4],
                sh_q[q_cur + j4], sh_q[q_cur + 32u + j4],
                sh_k[k_nxt + j4], sh_k[k_nxt + 32u + j4],
                r0, r1, r2, r3, STATE[o0], STATE[o1], STATE[o2], STATE[o3],
                ndot, np0, np1)
#endif
        }
#endif

        // Stage exact BF16-rounded y0/y1 in OUT[] for gdn_recur_norm_mb.comp.
        OUT[t0 * out_stride + head * 128u + d] = to_bf16(y0);
        OUT[t1 * out_stride + head * 128u + d] = to_bf16(y1);

        // Compute next pair's corrections using exact GDN_RECUR_PAIR_COMPUTE_CORR macro.
        float next_c0, next_c1;
        {
            float decay0 = n_decay0, beta0 = n_beta0, vd0 = n_vd0;
            float decay1 = n_decay1, beta1 = n_beta1, vd1 = n_vd1;
            float dot_k0_k1 = ndot, p0_raw = np0, p1_s0 = np1;
            float correction0, correction1;
            GDN_RECUR_PAIR_COMPUTE_CORR()
            next_c0 = correction0;
            next_c1 = correction1;
        }
        decay0 = n_decay0;
        decay1 = n_decay1;
        correction0 = next_c0;
        correction1 = next_c1;

        barrier();
        q_cur = q_nxt;
        uint tmp = k_cur;
        k_cur = k_nxt;
        k_nxt = k_pf;
        k_pf = tmp;
    }

    // Epilogue: final pair (u = n_units - 1) hoisted outside hot loop.
    {
        uint t0 = pc.tok_off + ((n_units - 1u) << 1u);
        uint t1 = t0 + 1u;

        // Preserve inactive bank STATE[last_base] = S_{n-2} (when n_units == 1, init_base == last_base already holds S_0).
        if (n_units > 1u) {
            GDN_FOR_EACH_SR(GDN_OP_STORE_LAST)
#if GDN_MB_TAIL_SHMEM && (GDN_MB_REG_ROWS < 128)
            for (uint j = uint(GDN_MB_REG_ROWS); j < 128u; j += 4u) {
                uint jj = j - uint(GDN_MB_REG_ROWS);
                STATE[last_base + (j + 0u) * 128u + d] = sh_state[(jj + 0u) * 64u + tid];
                STATE[last_base + (j + 1u) * 128u + d] = sh_state[(jj + 1u) * 64u + tid];
                STATE[last_base + (j + 2u) * 128u + d] = sh_state[(jj + 2u) * 64u + tid];
                STATE[last_base + (j + 3u) * 128u + d] = sh_state[(jj + 3u) * 64u + tid];
            }
#endif
        }

        float y0 = 0.0;
        float y1 = 0.0;
        GDN_FOR_EACH_SR(GDN_OP_PASS2)
#if GDN_MB_REG_ROWS < 128
        for (uint j4 = uint(GDN_MB_REG_ROWS) >> 2u; j4 < 32u; ++j4) {
            uint j = j4 << 2u;
#if GDN_MB_TAIL_SHMEM
            uint jj = j - uint(GDN_MB_REG_ROWS);
            float r0 = sh_state[(jj + 0u) * 64u + tid];
            float r1 = sh_state[(jj + 1u) * 64u + tid];
            float r2 = sh_state[(jj + 2u) * 64u + tid];
            float r3 = sh_state[(jj + 3u) * 64u + tid];
            GDN_RECUR_PAIR_PASS2_STEP4_V4(
                sh_k[k_cur + j4], sh_k[k_cur + 32u + j4],
                sh_q[q_cur + j4], sh_q[q_cur + 32u + j4],
                r0, r1, r2, r3,
                STATE[alt_base + (j + 0u) * 128u + d],
                STATE[alt_base + (j + 1u) * 128u + d],
                STATE[alt_base + (j + 2u) * 128u + d],
                STATE[alt_base + (j + 3u) * 128u + d])
#else
            uint o0 = (j + 0u) * 128u + d;
            uint o1 = (j + 1u) * 128u + d;
            uint o2 = (j + 2u) * 128u + d;
            uint o3 = (j + 3u) * 128u + d;
            float r0 = STATE[init_base + o0];
            float r1 = STATE[init_base + o1];
            float r2 = STATE[init_base + o2];
            float r3 = STATE[init_base + o3];
            if (n_units > 1u && init_base != last_base) {
                STATE[last_base + o0] = r0;
                STATE[last_base + o1] = r1;
                STATE[last_base + o2] = r2;
                STATE[last_base + o3] = r3;
            }
            GDN_RECUR_PAIR_PASS2_STEP4_V4(
                sh_k[k_cur + j4], sh_k[k_cur + 32u + j4],
                sh_q[q_cur + j4], sh_q[q_cur + 32u + j4],
                r0, r1, r2, r3,
                STATE[alt_base + o0], STATE[alt_base + o1], STATE[alt_base + o2], STATE[alt_base + o3])
#endif
        }
#endif

        OUT[t0 * out_stride + head * 128u + d] = to_bf16(y0);
        OUT[t1 * out_stride + head * 128u + d] = to_bf16(y1);
        GDN_FOR_EACH_SR(GDN_OP_STORE_ALT)
    }
}
