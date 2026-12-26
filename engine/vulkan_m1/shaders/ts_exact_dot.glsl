// Exact (NoContraction) per-lane ternary dot helpers for batched prefill shaders
// (`moe_ptq_*_mb{,_sc}{,_bc}_exact.spv`, compiled with `-DTS_EXACT_MB=1`).
//
// Guarantees 0-ULP bit-identical FP32 accumulation across tile occupancies
// CNT = 1, 2, 3, 4 (chunk-boundary / routing-histogram invariant) so cross-turn
// prefill snapshots match a fresh full prefill bit-for-bit.
//
// Only included when `TS_EXACT_MB` is defined (lazy pipelines activated solely by
// `TF_VK_CROSS_TURN_REUSE=1`). Decode (`moe_ptq_*_m2*`) and flag-off prefill
// (`moe_ptq_*_mb*`) never include this header and stay byte-identical to PR 60.
#ifndef TS_EXACT_DOT_GLSL
#define TS_EXACT_DOT_GLSL

float ts_sum4(vec4 x) {
    precise float lo = x.x + x.y;
    precise float hi = x.z + x.w;
    precise float s = lo + hi;
    return s;
}

// 1-plane exact lane update: acc = fma((t.x*x.x + t.y*x.y + t.z*x.z + t.w*x.w) - s, d, acc)
float ts_p1_accum(float acc, vec4 t, vec4 x, float s, float d) {
    precise float p0 = t.x * x.x;
    precise float p1 = fma(t.y, x.y, p0);
    precise float p2 = fma(t.z, x.z, p1);
    precise float p3 = fma(t.w, x.w, p2);
    precise float diff = p3 - s;
    precise float res = fma(diff, d, acc);
    return res;
}

// 2-plane exact combined weights: w = fma(t0, d0, t1 * d1), ds = d0 + d1
vec4 ts_p2_weight(vec4 t0, float d0, vec4 t1, float d1) {
    precise vec4 w1 = t1 * d1;
    precise vec4 w = fma(t0, vec4(d0), w1);
    return w;
}

float ts_p2_dsum(float d0, float d1) {
    precise float ds = d0 + d1;
    return ds;
}

// 2-plane exact direct-FMA lane update (5 FMAs into acc, zero extra temp chain):
// matches PR 60's TS_ROW_P2_TWO reduction order while keeping CNT = 1..4 0-ULP identical.
float ts_p2_accum(float acc, vec4 w, vec4 x, float s, float ds) {
    precise float a = fma(-s, ds, acc);
    a = fma(w.x, x.x, a);
    a = fma(w.y, x.y, a);
    a = fma(w.z, x.z, a);
    a = fma(w.w, x.w, a);
    return a;
}

#endif
