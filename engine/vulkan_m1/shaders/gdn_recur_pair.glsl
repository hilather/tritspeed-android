// Shared per-pair GDN recurrence arithmetic (bit-exact across gdn_recur_m2.comp,
// gdn_recur_m2_lora.comp, gdn_recur_mb.comp, and gdn_recur_norm_mb.comp).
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

#define GDN_RECUR_PAIR_PASS1_STEP4(J, S0, S1, S2, S3) \
    { \
        float k00 = sh_k0[(J) + 0u], k10 = sh_k1[(J) + 0u]; \
        float k01 = sh_k0[(J) + 1u], k11 = sh_k1[(J) + 1u]; \
        float k02 = sh_k0[(J) + 2u], k12 = sh_k1[(J) + 2u]; \
        float k03 = sh_k0[(J) + 3u], k13 = sh_k1[(J) + 3u]; \
        dot_k0_k1 = fma(k00, k10, dot_k0_k1); p0_raw = fma((S0), k00, p0_raw); p1_s0 = fma((S0), k10, p1_s0); \
        dot_k0_k1 = fma(k01, k11, dot_k0_k1); p0_raw = fma((S1), k01, p0_raw); p1_s0 = fma((S1), k11, p1_s0); \
        dot_k0_k1 = fma(k02, k12, dot_k0_k1); p0_raw = fma((S2), k02, p0_raw); p1_s0 = fma((S2), k12, p1_s0); \
        dot_k0_k1 = fma(k03, k13, dot_k0_k1); p0_raw = fma((S3), k03, p0_raw); p1_s0 = fma((S3), k13, p1_s0); \
    }

#define GDN_RECUR_PAIR_COMPUTE_CORR() \
    float predicted0 = p0_raw * decay0; \
    correction0 = (vd0 - predicted0) * beta0; \
    float predicted1 = fma(p1_s0 * decay0, decay1, (dot_k0_k1 * correction0) * decay1); \
    correction1 = (vd1 - predicted1) * beta1;

#define GDN_RECUR_PAIR_PASS2_STEP4(J, R0, R1, R2, R3, DST0, DST1, DST2, DST3) \
    { \
        float st1_0 = fma((R0), decay0, sh_k0[(J) + 0u] * correction0); \
        float st1_1 = fma((R1), decay0, sh_k0[(J) + 1u] * correction0); \
        float st1_2 = fma((R2), decay0, sh_k0[(J) + 2u] * correction0); \
        float st1_3 = fma((R3), decay0, sh_k0[(J) + 3u] * correction0); \
        y0 = fma(st1_0, sh_q0[(J) + 0u], y0); \
        y0 = fma(st1_1, sh_q0[(J) + 1u], y0); \
        y0 = fma(st1_2, sh_q0[(J) + 2u], y0); \
        y0 = fma(st1_3, sh_q0[(J) + 3u], y0); \
        float st2_0 = fma(st1_0, decay1, sh_k1[(J) + 0u] * correction1); \
        float st2_1 = fma(st1_1, decay1, sh_k1[(J) + 1u] * correction1); \
        float st2_2 = fma(st1_2, decay1, sh_k1[(J) + 2u] * correction1); \
        float st2_3 = fma(st1_3, decay1, sh_k1[(J) + 3u] * correction1); \
        (DST0) = st2_0; \
        (DST1) = st2_1; \
        (DST2) = st2_2; \
        (DST3) = st2_3; \
        y1 = fma(st2_0, sh_q1[(J) + 0u], y1); \
        y1 = fma(st2_1, sh_q1[(J) + 1u], y1); \
        y1 = fma(st2_2, sh_q1[(J) + 2u], y1); \
        y1 = fma(st2_3, sh_q1[(J) + 3u], y1); \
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
