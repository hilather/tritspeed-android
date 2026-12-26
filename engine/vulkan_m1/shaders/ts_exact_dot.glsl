// Exact (NoContraction) per-lane ternary dot helpers shared by moe_ptq_*_m2, moe_ptq_*_mb,
// their _sc sidecar variants, and ts_bitcos_common.glsl.
// Guarantees 0-ULP bit-identical FP32 accumulation across:
//   - moe_ptq_*_mb tile occupancies CNT = 1, 2, 3, 4 (chunk-size invariant)
//   - moe_ptq_*_m2 TWO = false vs TWO = true (speculative draft-token invariant)
//   - prefill (MB) vs decode/tail (M2)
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

// 2-plane exact lane update: acc = acc + fma(-s, ds, dot(w, x))
float ts_p2_accum(float acc, vec4 w, vec4 x, float s, float ds) {
    precise float p0 = w.x * x.x;
    precise float p1 = fma(w.y, x.y, p0);
    precise float p2 = fma(w.z, x.z, p1);
    precise float p3 = fma(w.w, x.w, p2);
    precise float term = fma(-s, ds, p3);
    precise float res = acc + term;
    return res;
}

#endif
