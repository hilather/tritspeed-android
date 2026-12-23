// Shared per-pair GDN recurrence arithmetic (bit-exact across gdn_recur_m2.comp,
// gdn_recur_m2_lora.comp, gdn_recur_mb.comp, gdn_recur_mb_reg.comp, gdn_recur_mb_hyb.comp,
// gdn_recur_mb_l2r.comp, and gdn_recur_norm_mb.comp).
// Included inside shaders after defining d, head, ch, alog, dt, sh_q0, sh_k0, sh_q1, sh_k1,
// sh_ys0, sh_ys1, and the X, FRONT, STATE, NORM, OUT storage buffers + pc uniform block.

#define GDN_RECUR_PAIR_SCALARS(X_A0, X_B0, F_V0, X_A1, X_B1, F_V1) \
    float ap0 = bf(X[X_A0]) + dt; \
    float sp0 = ap0 > 20.0 ? ap0 : log(1.0 + exp(ap0)); \
    float decay0 = exp(-alog * sp0); \
    float beta0 = cut(tf_sigmoid(bf(X[X_B0]))); \
    float vd0 = cut(FRONT[F_V0]); \
    float ap1 = bf(X[X_A1]) + dt; \
    float sp1 = ap1 > 20.0 ? ap1 : log(1.0 + exp(ap1)); \
    float decay1 = exp(-alog * sp1); \
    float beta1 = cut(tf_sigmoid(bf(X[X_B1]))); \
    float vd1 = cut(FRONT[F_V1]);

#define GDN_RECUR_PAIR_PASS1_CORE4(K00, K01, K02, K03, K10, K11, K12, K13, S0, S1, S2, S3, DOT, P0, P1) \
    (DOT) = fma((K00), (K10), (DOT)); (P0) = fma((S0), (K00), (P0)); (P1) = fma((S0), (K10), (P1)); \
    (DOT) = fma((K01), (K11), (DOT)); (P0) = fma((S1), (K01), (P0)); (P1) = fma((S1), (K11), (P1)); \
    (DOT) = fma((K02), (K12), (DOT)); (P0) = fma((S2), (K02), (P0)); (P1) = fma((S2), (K12), (P1)); \
    (DOT) = fma((K03), (K13), (DOT)); (P0) = fma((S3), (K03), (P0)); (P1) = fma((S3), (K13), (P1));

#define GDN_RECUR_PAIR_PASS1_STEP4(J, S0, S1, S2, S3) \
    { \
        float k00 = sh_k0[(J) + 0u], k10 = sh_k1[(J) + 0u]; \
        float k01 = sh_k0[(J) + 1u], k11 = sh_k1[(J) + 1u]; \
        float k02 = sh_k0[(J) + 2u], k12 = sh_k1[(J) + 2u]; \
        float k03 = sh_k0[(J) + 3u], k13 = sh_k1[(J) + 3u]; \
        GDN_RECUR_PAIR_PASS1_CORE4(k00, k01, k02, k03, k10, k11, k12, k13, S0, S1, S2, S3, dot_k0_k1, p0_raw, p1_s0) \
    }

#define GDN_RECUR_PAIR_COMPUTE_CORR() \
    float predicted0 = p0_raw * decay0; \
    correction0 = (vd0 - predicted0) * beta0; \
    float predicted1 = fma(p1_s0 * decay0, decay1, (dot_k0_k1 * correction0) * decay1); \
    correction1 = (vd1 - predicted1) * beta1;

#define GDN_RECUR_PAIR_PASS2_CORE4(K00, K01, K02, K03, K10, K11, K12, K13, Q00, Q01, Q02, Q03, Q10, Q11, Q12, Q13, R0, R1, R2, R3, DST0, DST1, DST2, DST3) \
    float st1_0 = fma((R0), decay0, (K00) * correction0); \
    float st1_1 = fma((R1), decay0, (K01) * correction0); \
    float st1_2 = fma((R2), decay0, (K02) * correction0); \
    float st1_3 = fma((R3), decay0, (K03) * correction0); \
    y0 = fma(st1_0, (Q00), y0); \
    y0 = fma(st1_1, (Q01), y0); \
    y0 = fma(st1_2, (Q02), y0); \
    y0 = fma(st1_3, (Q03), y0); \
    float st2_0 = fma(st1_0, decay1, (K10) * correction1); \
    float st2_1 = fma(st1_1, decay1, (K11) * correction1); \
    float st2_2 = fma(st1_2, decay1, (K12) * correction1); \
    float st2_3 = fma(st1_3, decay1, (K13) * correction1); \
    (DST0) = st2_0; \
    (DST1) = st2_1; \
    (DST2) = st2_2; \
    (DST3) = st2_3; \
    y1 = fma(st2_0, (Q10), y1); \
    y1 = fma(st2_1, (Q11), y1); \
    y1 = fma(st2_2, (Q12), y1); \
    y1 = fma(st2_3, (Q13), y1);

#define GDN_RECUR_PAIR_PASS2_STEP4(J, R0, R1, R2, R3, DST0, DST1, DST2, DST3) \
    { \
        GDN_RECUR_PAIR_PASS2_CORE4( \
            sh_k0[(J) + 0u], sh_k0[(J) + 1u], sh_k0[(J) + 2u], sh_k0[(J) + 3u], \
            sh_k1[(J) + 0u], sh_k1[(J) + 1u], sh_k1[(J) + 2u], sh_k1[(J) + 3u], \
            sh_q0[(J) + 0u], sh_q0[(J) + 1u], sh_q0[(J) + 2u], sh_q0[(J) + 3u], \
            sh_q1[(J) + 0u], sh_q1[(J) + 1u], sh_q1[(J) + 2u], sh_q1[(J) + 3u], \
            R0, R1, R2, R3, DST0, DST1, DST2, DST3) \
    }

// Vectorized vec4-fed wrappers over the exact same CORE4 arithmetic (used by fused high-occupancy
// batched recurrence kernels gdn_recur_mb_{reg,hyb,l2r}.comp).
#define GDN_RECUR_PAIR_PASS1_STEP4_V4(K0V, K1V, S0, S1, S2, S3, DOT, P0, P1) \
    { \
        vec4 _k0 = (K0V); \
        vec4 _k1 = (K1V); \
        GDN_RECUR_PAIR_PASS1_CORE4(_k0.x, _k0.y, _k0.z, _k0.w, _k1.x, _k1.y, _k1.z, _k1.w, S0, S1, S2, S3, DOT, P0, P1) \
    }

#define GDN_RECUR_PAIR_PASS2_STEP4_V4(K0V, K1V, Q0V, Q1V, R0, R1, R2, R3, DST0, DST1, DST2, DST3) \
    { \
        vec4 _k0 = (K0V); \
        vec4 _k1 = (K1V); \
        vec4 _q0 = (Q0V); \
        vec4 _q1 = (Q1V); \
        GDN_RECUR_PAIR_PASS2_CORE4( \
            _k0.x, _k0.y, _k0.z, _k0.w, _k1.x, _k1.y, _k1.z, _k1.w, \
            _q0.x, _q0.y, _q0.z, _q0.w, _q1.x, _q1.y, _q1.z, _q1.w, \
            R0, R1, R2, R3, DST0, DST1, DST2, DST3) \
    }

#define GDN_RECUR_PAIR_FUSED_STEP4_V4(K0V, K1V, Q0V, Q1V, NK0V, NK1V, R0, R1, R2, R3, DST0, DST1, DST2, DST3, NDOT, NP0, NP1) \
    { \
        vec4 _k0 = (K0V); \
        vec4 _k1 = (K1V); \
        vec4 _q0 = (Q0V); \
        vec4 _q1 = (Q1V); \
        GDN_RECUR_PAIR_PASS2_CORE4( \
            _k0.x, _k0.y, _k0.z, _k0.w, _k1.x, _k1.y, _k1.z, _k1.w, \
            _q0.x, _q0.y, _q0.z, _q0.w, _q1.x, _q1.y, _q1.z, _q1.w, \
            R0, R1, R2, R3, DST0, DST1, DST2, DST3) \
        vec4 _nk0 = (NK0V); \
        vec4 _nk1 = (NK1V); \
        GDN_RECUR_PAIR_PASS1_CORE4(_nk0.x, _nk0.y, _nk0.z, _nk0.w, _nk1.x, _nk1.y, _nk1.z, _nk1.w, st2_0, st2_1, st2_2, st2_3, NDOT, NP0, NP1) \
    }

#define GDN_RECUR_PAIR_PASS1_PASS2(CUR_BASE, ALT_BASE) \
    for (uint j = 0u; j < 128u; j += 4u) { \
        float s0 = STATE[(CUR_BASE) + (j + 0u) * 128u + d]; \
        float s1 = STATE[(CUR_BASE) + (j + 1u) * 128u + d]; \
        float s2 = STATE[(CUR_BASE) + (j + 2u) * 128u + d]; \
        float s3 = STATE[(CUR_BASE) + (j + 3u) * 128u + d]; \
        GDN_RECUR_PAIR_PASS1_STEP4(j, s0, s1, s2, s3) \
    } \
    GDN_RECUR_PAIR_COMPUTE_CORR() \
    for (uint j = 0u; j < 128u; j += 4u) { \
        uint o0 = (j + 0u) * 128u + d; \
        uint o1 = (j + 1u) * 128u + d; \
        uint o2 = (j + 2u) * 128u + d; \
        uint o3 = (j + 3u) * 128u + d; \
        float r0 = STATE[(CUR_BASE) + o0]; \
        float r1 = STATE[(CUR_BASE) + o1]; \
        float r2 = STATE[(CUR_BASE) + o2]; \
        float r3 = STATE[(CUR_BASE) + o3]; \
        GDN_RECUR_PAIR_PASS2_STEP4(j, r0, r1, r2, r3, STATE[(ALT_BASE) + o0], STATE[(ALT_BASE) + o1], STATE[(ALT_BASE) + o2], STATE[(ALT_BASE) + o3]) \
    }

#define GDN_RECUR_PAIR_NORM_OUT_YF(X_Z0, X_Z1, OUT_BASE0, OUT_BASE1, NORM_VAL) \
    uint lane = d & 31u; \
    uint warp = d >> 5u; \
    float s0 = xor_reduce32(yf0 * yf0); \
    float s1 = xor_reduce32(yf1 * yf1); \
    if (lane == 0u) { \
        sh_ys0[warp] = s0; \
        sh_ys1[warp] = s1; \
    } \
    barrier(); \
    float ss0 = (sh_ys0[0] + sh_ys0[1]) + (sh_ys0[2] + sh_ys0[3]); \
    float ss1 = (sh_ys1[0] + sh_ys1[1]) + (sh_ys1[2] + sh_ys1[3]); \
    float inv0 = 1.0 / sqrt(ss0 / 128.0 + pc.eps); \
    float inv1 = 1.0 / sqrt(ss1 / 128.0 + pc.eps); \
    float norm_d = (NORM_VAL); \
    float w0 = cut(yf0 * inv0) * norm_d; \
    float w1 = cut(yf1 * inv1) * norm_d; \
    if (pc.norm_mid_bf16 != 0u) { \
        w0 = cut(w0); \
        w1 = cut(w1); \
    } \
    float z0 = bf(X[X_Z0]); \
    float z1 = bf(X[X_Z1]); \
    float g0 = pc.gate_sigmoid != 0u ? tf_sigmoid(z0) : tf_silu(z0); \
    float g1 = pc.gate_sigmoid != 0u ? tf_sigmoid(z1) : tf_silu(z1); \
    uint out_stride = pc.values * 128u; \
    OUT[OUT_BASE0] = to_bf16(w0 * g0); \
    OUT[OUT_BASE1] = to_bf16(w1 * g1);

#define GDN_RECUR_PAIR_NORM_OUT(X_Z0, X_Z1, OUT_BASE0, OUT_BASE1, NORM_VAL) \
    float yf0 = bf(to_bf16(y0)); \
    float yf1 = bf(to_bf16(y1)); \
    GDN_RECUR_PAIR_NORM_OUT_YF(X_Z0, X_Z1, OUT_BASE0, OUT_BASE1, NORM_VAL)
