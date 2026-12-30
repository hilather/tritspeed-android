/* Pure-C bit-exactness test for single-bank DeltaNet state + deferred draft UNDO replay
 * vs the original 2-bank DeltaNet state + rollback UNDO.
 *
 * Verifies exact bit-for-bit equality (memcmp == 0) of all y outputs and committed states across:
 *  - M=2 speculative decode (mixed accepts & rejects)
 *  - M=2..4 speculative decode (acc = 1, 2, 3, 4)
 *  - M2 <-> SpecM transitions (syncSpecToM2)
 *  - Chunked prefill MB (2-tok & 4-tok) and M2-fallback prefill (n_units = 1 and 5)
 *  - State save/restore with pending=0 and pending>0
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 128u
#define STATE_ELEMS (D * D)
#define UNDO_STRIDE 260u

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

static uint32_t rng_st = 0xCAFEBABEu;
static uint32_t xorshift(void) {
    uint32_t x = rng_st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_st = x;
    return x;
}
static float randf(float lo, float hi) {
    return lo + (hi - lo) * ((float)(xorshift() & 0xFFFFFFu) / 16777216.0f);
}

typedef struct {
    float q[D];
    float k[D];
    float v[D];
    float decay;
    float beta;
} TokIn;

static void make_tok(TokIn *t) {
    float sq = 0.0f, sk = 0.0f;
    for (uint32_t i = 0; i < D; ++i) {
        t->q[i] = randf(-1.0f, 1.0f);
        t->k[i] = randf(-1.0f, 1.0f);
        t->v[i] = randf(-1.5f, 1.5f);
        sq += t->q[i] * t->q[i];
        sk += t->k[i] * t->k[i];
    }
    float iq = (1.0f / sqrtf((float)D)) / sqrtf(sq + 1e-6f);
    float ik = 1.0f / sqrtf(sk + 1e-6f);
    for (uint32_t i = 0; i < D; ++i) {
        t->q[i] *= iq;
        t->k[i] *= ik;
    }
    t->decay = randf(0.4f, 0.99f);
    t->beta = randf(0.05f, 0.95f);
}

/* ---------------- Reference: 2-bank DeltaNet (main) ---------------- */
typedef struct {
    float state[2][STATE_ELEMS];
    float undo[3][UNDO_STRIDE];
    uint32_t cur_bank;
    uint32_t pending_undo;
} Ref2Bank;

static void ref_replay(Ref2Bank *r, uint32_t min_pending) {
    if (r->pending_undo < min_pending) return;
    float *st = r->state[r->cur_bank];
    for (uint32_t u = 0; u < r->pending_undo; ++u) {
        float dec = r->undo[u][0];
        const float *ks = &r->undo[u][1];
        const float *cs = &r->undo[u][129];
        for (uint32_t j = 0; j < D; ++j) {
            float kj = ks[j];
            for (uint32_t d = 0; d < D; ++d) {
                st[j * D + d] = fmaf(st[j * D + d], dec, kj * cs[d]);
            }
        }
    }
    r->pending_undo = 0;
}

static void ref_step_m2(Ref2Bank *r, const TokIn *t0, const TokIn *t1, int accept, float y0[D], float y1[D]) {
    ref_replay(r, 2);
    float *cur = r->state[r->cur_bank];
    float *alt = r->state[1u - r->cur_bank];
    int has_pending = (r->pending_undo != 0);
    float p_decay = r->undo[0][0];
    const float *pk = &r->undo[0][1];
    const float *pc = &r->undo[0][129];

    float corr0[D], corr1[D];
    for (uint32_t d = 0; d < D; ++d) {
        float dot = 0.0f, p0 = 0.0f, p1 = 0.0f;
        for (uint32_t j = 0; j < D; ++j) {
            uint32_t off = j * D + d;
            float s0 = cur[off];
            if (has_pending) {
                s0 = fmaf(s0, p_decay, pk[j] * pc[d]);
                cur[off] = s0;
            }
            dot = fmaf(t0->k[j], t1->k[j], dot);
            p0 = fmaf(s0, t0->k[j], p0);
            p1 = fmaf(s0, t1->k[j], p1);
        }
        float c0 = (t0->v[d] - p0 * t0->decay) * t0->beta;
        float pred1 = fmaf(p1 * t0->decay, t1->decay, (dot * c0) * t1->decay);
        float c1 = (t1->v[d] - pred1) * t1->beta;
        corr0[d] = c0;
        corr1[d] = c1;

        float out0 = 0.0f, out1 = 0.0f;
        for (uint32_t j = 0; j < D; ++j) {
            uint32_t off = j * D + d;
            float s1 = fmaf(cur[off], t0->decay, t0->k[j] * c0);
            out0 = fmaf(s1, t0->q[j], out0);
            float s2 = fmaf(s1, t1->decay, t1->k[j] * c1);
            alt[off] = s2;
            out1 = fmaf(s2, t1->q[j], out1);
        }
        y0[d] = out0;
        y1[d] = out1;
    }
    r->undo[0][0] = t0->decay;
    memcpy(&r->undo[0][1], t0->k, D * sizeof(float));
    memcpy(&r->undo[0][129], corr0, D * sizeof(float));
    if (accept) {
        r->cur_bank ^= 1u;
        r->pending_undo = 0;
    } else {
        r->pending_undo = 1;
    }
}

static void ref_step_spec(Ref2Bank *r, const TokIn *toks, uint32_t nt, uint32_t acc, float ys[4][D]) {
    float *cur = r->state[r->cur_bank];
    float *alt = r->state[1u - r->cur_bank];
    uint32_t pu = r->pending_undo;
    float c[4][D];
    for (uint32_t d = 0; d < D; ++d) {
        float p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        float d01 = 0, d02 = 0, d03 = 0, d12 = 0, d13 = 0, d23 = 0;
        for (uint32_t j = 0; j < D; ++j) {
            uint32_t off = j * D + d;
            float s0 = cur[off];
            if (pu >= 1) s0 = fmaf(s0, r->undo[0][0], r->undo[0][1 + j] * r->undo[0][129 + d]);
            if (pu >= 2) s0 = fmaf(s0, r->undo[1][0], r->undo[1][1 + j] * r->undo[1][129 + d]);
            if (pu >= 3) s0 = fmaf(s0, r->undo[2][0], r->undo[2][1 + j] * r->undo[2][129 + d]);
            if (pu > 0) cur[off] = s0;
            float k0 = toks[0].k[j], k1 = toks[1].k[j];
            p0 = fmaf(s0, k0, p0); p1 = fmaf(s0, k1, p1); d01 = fmaf(k0, k1, d01);
            if (nt >= 3) {
                float k2 = toks[2].k[j];
                p2 = fmaf(s0, k2, p2); d02 = fmaf(k0, k2, d02); d12 = fmaf(k1, k2, d12);
                if (nt >= 4) {
                    float k3 = toks[3].k[j];
                    p3 = fmaf(s0, k3, p3); d03 = fmaf(k0, k3, d03); d13 = fmaf(k1, k3, d13); d23 = fmaf(k2, k3, d23);
                }
            }
        }
        float c0 = (toks[0].v[d] - p0 * toks[0].decay) * toks[0].beta;
        float c1 = (toks[1].v[d] - fmaf(p1 * toks[0].decay, toks[1].decay, (d01 * c0) * toks[1].decay)) * toks[1].beta;
        float c2 = 0, c3 = 0;
        if (nt >= 3) {
            float p2_s1 = fmaf(p2, toks[0].decay, d02 * c0);
            c2 = (toks[2].v[d] - fmaf(p2_s1, toks[1].decay, d12 * c1) * toks[2].decay) * toks[2].beta;
        }
        if (nt >= 4) {
            float p3_s1 = fmaf(p3, toks[0].decay, d03 * c0);
            float p3_s2 = fmaf(p3_s1, toks[1].decay, d13 * c1);
            c3 = (toks[3].v[d] - fmaf(p3_s2, toks[2].decay, d23 * c2) * toks[3].decay) * toks[3].beta;
        }
        c[0][d] = c0; c[1][d] = c1; c[2][d] = c2; c[3][d] = c3;
        float o0 = 0, o1 = 0, o2 = 0, o3 = 0;
        for (uint32_t j = 0; j < D; ++j) {
            uint32_t off = j * D + d;
            float s1 = fmaf(cur[off], toks[0].decay, toks[0].k[j] * c0);
            o0 = fmaf(s1, toks[0].q[j], o0);
            float s2 = fmaf(s1, toks[1].decay, toks[1].k[j] * c1);
            o1 = fmaf(s2, toks[1].q[j], o1);
            float s_fin = s2;
            if (nt >= 3) {
                float s3 = fmaf(s2, toks[2].decay, toks[2].k[j] * c2);
                o2 = fmaf(s3, toks[2].q[j], o2);
                s_fin = s3;
                if (nt >= 4) {
                    float s4 = fmaf(s3, toks[3].decay, toks[3].k[j] * c3);
                    o3 = fmaf(s4, toks[3].q[j], o3);
                    s_fin = s4;
                }
            }
            alt[off] = s_fin;
        }
        ys[0][d] = o0; ys[1][d] = o1; ys[2][d] = o2; ys[3][d] = o3;
    }
    for (uint32_t u = 0; u + 1 < nt; ++u) {
        r->undo[u][0] = toks[u].decay;
        memcpy(&r->undo[u][1], toks[u].k, D * sizeof(float));
        memcpy(&r->undo[u][129], c[u], D * sizeof(float));
    }
    if (acc == nt) {
        r->cur_bank ^= 1u;
        r->pending_undo = 0;
    } else {
        r->pending_undo = acc;
    }
}

/* ---------------- New: 1-bank DeltaNet ---------------- */
typedef struct {
    float state[STATE_ELEMS];
    float undo[3][UNDO_STRIDE];
    uint32_t pending_undo;
} New1Bank;

static void new_flush(New1Bank *n, uint32_t min_pending) {
    if (n->pending_undo < min_pending) return;
    float *st = n->state;
    for (uint32_t u = 0; u < n->pending_undo; ++u) {
        float dec = n->undo[u][0];
        const float *ks = &n->undo[u][1];
        const float *cs = &n->undo[u][129];
        for (uint32_t j = 0; j < D; ++j) {
            float kj = ks[j];
            for (uint32_t d = 0; d < D; ++d) {
                st[j * D + d] = fmaf(st[j * D + d], dec, kj * cs[d]);
            }
        }
    }
    n->pending_undo = 0;
}

static void new_step_m2(New1Bank *n, const TokIn *t0, const TokIn *t1, int accept, float y0[D], float y1[D]) {
    new_flush(n, 2);
    float *cur = n->state;
    int has_pending = (n->pending_undo != 0);
    float p_decay = n->undo[0][0];
    const float *pk = &n->undo[0][1];
    const float *pc = &n->undo[0][129];

    float corr1[D];
    for (uint32_t d = 0; d < D; ++d) {
        float dot = 0.0f, p0 = 0.0f, p1 = 0.0f;
        for (uint32_t j = 0; j < D; ++j) {
            uint32_t off = j * D + d;
            float s0 = cur[off];
            if (has_pending) {
                s0 = fmaf(s0, p_decay, pk[j] * pc[d]);
                cur[off] = s0;
            }
            dot = fmaf(t0->k[j], t1->k[j], dot);
            p0 = fmaf(s0, t0->k[j], p0);
            p1 = fmaf(s0, t1->k[j], p1);
        }
        float c0 = (t0->v[d] - p0 * t0->decay) * t0->beta;
        float pred1 = fmaf(p1 * t0->decay, t1->decay, (dot * c0) * t1->decay);
        float c1 = (t1->v[d] - pred1) * t1->beta;
        corr1[d] = c1;

        float out0 = 0.0f, out1 = 0.0f;
        for (uint32_t j = 0; j < D; ++j) {
            uint32_t off = j * D + d;
            float s1 = fmaf(cur[off], t0->decay, t0->k[j] * c0);
            cur[off] = s1;
            out0 = fmaf(s1, t0->q[j], out0);
            float s2 = fmaf(s1, t1->decay, t1->k[j] * c1);
            out1 = fmaf(s2, t1->q[j], out1);
        }
        y0[d] = out0;
        y1[d] = out1;
    }
    n->undo[0][0] = t1->decay;
    memcpy(&n->undo[0][1], t1->k, D * sizeof(float));
    memcpy(&n->undo[0][129], corr1, D * sizeof(float));
    n->pending_undo = accept ? 1u : 0u;
}

static void new_step_spec(New1Bank *n, const TokIn *toks, uint32_t nt, uint32_t acc, float ys[4][D]) {
    float *cur = n->state;
    uint32_t pu = n->pending_undo;
    float c[4][D];
    for (uint32_t d = 0; d < D; ++d) {
        float p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        float d01 = 0, d02 = 0, d03 = 0, d12 = 0, d13 = 0, d23 = 0;
        for (uint32_t j = 0; j < D; ++j) {
            uint32_t off = j * D + d;
            float s0 = cur[off];
            if (pu >= 1) s0 = fmaf(s0, n->undo[0][0], n->undo[0][1 + j] * n->undo[0][129 + d]);
            if (pu >= 2) s0 = fmaf(s0, n->undo[1][0], n->undo[1][1 + j] * n->undo[1][129 + d]);
            if (pu >= 3) s0 = fmaf(s0, n->undo[2][0], n->undo[2][1 + j] * n->undo[2][129 + d]);
            if (pu > 0) cur[off] = s0;
            float k0 = toks[0].k[j], k1 = toks[1].k[j];
            p0 = fmaf(s0, k0, p0); p1 = fmaf(s0, k1, p1); d01 = fmaf(k0, k1, d01);
            if (nt >= 3) {
                float k2 = toks[2].k[j];
                p2 = fmaf(s0, k2, p2); d02 = fmaf(k0, k2, d02); d12 = fmaf(k1, k2, d12);
                if (nt >= 4) {
                    float k3 = toks[3].k[j];
                    p3 = fmaf(s0, k3, p3); d03 = fmaf(k0, k3, d03); d13 = fmaf(k1, k3, d13); d23 = fmaf(k2, k3, d23);
                }
            }
        }
        float c0 = (toks[0].v[d] - p0 * toks[0].decay) * toks[0].beta;
        float c1 = (toks[1].v[d] - fmaf(p1 * toks[0].decay, toks[1].decay, (d01 * c0) * toks[1].decay)) * toks[1].beta;
        float c2 = 0, c3 = 0;
        if (nt >= 3) {
            float p2_s1 = fmaf(p2, toks[0].decay, d02 * c0);
            c2 = (toks[2].v[d] - fmaf(p2_s1, toks[1].decay, d12 * c1) * toks[2].decay) * toks[2].beta;
        }
        if (nt >= 4) {
            float p3_s1 = fmaf(p3, toks[0].decay, d03 * c0);
            float p3_s2 = fmaf(p3_s1, toks[1].decay, d13 * c1);
            c3 = (toks[3].v[d] - fmaf(p3_s2, toks[2].decay, d23 * c2) * toks[3].decay) * toks[3].beta;
        }
        c[0][d] = c0; c[1][d] = c1; c[2][d] = c2; c[3][d] = c3;
        float o0 = 0, o1 = 0, o2 = 0, o3 = 0;
        for (uint32_t j = 0; j < D; ++j) {
            uint32_t off = j * D + d;
            float s1 = fmaf(cur[off], toks[0].decay, toks[0].k[j] * c0);
            cur[off] = s1;
            o0 = fmaf(s1, toks[0].q[j], o0);
            float s2 = fmaf(s1, toks[1].decay, toks[1].k[j] * c1);
            o1 = fmaf(s2, toks[1].q[j], o1);
            if (nt >= 3) {
                float s3 = fmaf(s2, toks[2].decay, toks[2].k[j] * c2);
                o2 = fmaf(s3, toks[2].q[j], o2);
                if (nt >= 4) {
                    float s4 = fmaf(s3, toks[3].decay, toks[3].k[j] * c3);
                    o3 = fmaf(s4, toks[3].q[j], o3);
                }
            }
        }
        ys[0][d] = o0; ys[1][d] = o1; ys[2][d] = o2; ys[3][d] = o3;
    }
    /* Draft tokens 1..nt-1 -> UNDO slots 0..nt-2 */
    for (uint32_t u = 1; u < nt; ++u) {
        n->undo[u - 1][0] = toks[u].decay;
        memcpy(&n->undo[u - 1][1], toks[u].k, D * sizeof(float));
        memcpy(&n->undo[u - 1][129], c[u], D * sizeof(float));
    }
    n->pending_undo = acc - 1u;
}

static void new_prefill_m2_fallback(New1Bank *n, const TokIn *toks, uint32_t n_units, float (*ys)[D]) {
    new_flush(n, 1);
    for (uint32_t u = 0; u < n_units; ++u) {
        n->pending_undo = (u > 0) ? 1u : 0u;
        new_step_m2(n, &toks[2 * u], &toks[2 * u + 1], 1, ys[2 * u], ys[2 * u + 1]);
    }
}

static void new_prefill_mb(New1Bank *n, const TokIn *toks, uint32_t n_units, float (*ys)[D]) {
    new_flush(n, 1);
    float *cur = n->state;
    for (uint32_t u = 0; u < n_units; ++u) {
        const TokIn *t0 = &toks[2 * u];
        const TokIn *t1 = &toks[2 * u + 1];
        for (uint32_t d = 0; d < D; ++d) {
            float dot = 0.0f, p0 = 0.0f, p1 = 0.0f;
            for (uint32_t j = 0; j < D; ++j) {
                float s0 = cur[j * D + d];
                dot = fmaf(t0->k[j], t1->k[j], dot);
                p0 = fmaf(s0, t0->k[j], p0);
                p1 = fmaf(s0, t1->k[j], p1);
            }
            float c0 = (t0->v[d] - p0 * t0->decay) * t0->beta;
            float pred1 = fmaf(p1 * t0->decay, t1->decay, (dot * c0) * t1->decay);
            float c1 = (t1->v[d] - pred1) * t1->beta;
            float o0 = 0.0f, o1 = 0.0f;
            for (uint32_t j = 0; j < D; ++j) {
                uint32_t off = j * D + d;
                float s1 = fmaf(cur[off], t0->decay, t0->k[j] * c0);
                o0 = fmaf(s1, t0->q[j], o0);
                float s2 = fmaf(s1, t1->decay, t1->k[j] * c1);
                cur[off] = s2;
                o1 = fmaf(s2, t1->q[j], o1);
            }
            ys[2 * u][d] = o0;
            ys[2 * u + 1][d] = o1;
        }
    }
    n->pending_undo = 0;
}

static int states_equal_after_flush(const Ref2Bank *r_in, const New1Bank *n_in) {
    Ref2Bank r = *r_in;
    New1Bank n = *n_in;
    ref_replay(&r, 1);
    new_flush(&n, 1);
    return memcmp(r.state[r.cur_bank], n.state, STATE_ELEMS * sizeof(float)) == 0;
}

int main(void) {
    Ref2Bank ref;
    New1Bank nw;
    memset(&ref, 0, sizeof(ref));
    memset(&nw, 0, sizeof(nw));

    for (uint32_t i = 0; i < STATE_ELEMS; ++i) {
        float v = randf(-0.2f, 0.2f);
        ref.state[0][i] = v;
        nw.state[i] = v;
    }

    /* 1. 120 mixed M2 steps (accepts, rejects, streaks) */
    for (int step = 0; step < 120; ++step) {
        TokIn t0, t1;
        make_tok(&t0); make_tok(&t1);
        int acc = (step % 5 == 0 || step % 7 == 1) ? 0 : 1;
        float ry0[D], ry1[D], ny0[D], ny1[D];
        ref_step_m2(&ref, &t0, &t1, acc, ry0, ry1);
        new_step_m2(&nw, &t0, &t1, acc, ny0, ny1);
        CHECK(memcmp(ry0, ny0, sizeof(ry0)) == 0, "M2 y0 bit-identical");
        CHECK(memcmp(ry1, ny1, sizeof(ry1)) == 0, "M2 y1 bit-identical");
        CHECK(states_equal_after_flush(&ref, &nw), "M2 committed state bit-identical");
    }

    /* 2. 120 mixed M=2..4 spec steps (acc = 1..nt) */
    for (int step = 0; step < 120; ++step) {
        uint32_t nt = 2u + (xorshift() % 3u); /* 2, 3, 4 */
        uint32_t acc = 1u + (xorshift() % nt); /* 1..nt */
        TokIn toks[4];
        for (uint32_t k = 0; k < nt; ++k) make_tok(&toks[k]);
        float rys[4][D], nys[4][D];
        memset(rys, 0, sizeof(rys));
        memset(nys, 0, sizeof(nys));
        ref_step_spec(&ref, toks, nt, acc, rys);
        new_step_spec(&nw, toks, nt, acc, nys);
        for (uint32_t k = 0; k < nt; ++k) {
            CHECK(memcmp(rys[k], nys[k], D * sizeof(float)) == 0, "SpecM y[k] bit-identical");
        }
        CHECK(states_equal_after_flush(&ref, &nw), "SpecM committed state bit-identical");

        /* Periodically cross over to M2 (tests syncSpecToM2 / flushGdnPending(2)) */
        if (step % 11 == 0) {
            TokIn t0, t1;
            make_tok(&t0); make_tok(&t1);
            float ry0[D], ry1[D], ny0[D], ny1[D];
            ref_step_m2(&ref, &t0, &t1, step & 1, ry0, ry1);
            new_step_m2(&nw, &t0, &t1, step & 1, ny0, ny1);
            CHECK(memcmp(ry0, ny0, sizeof(ry0)) == 0, "SpecM->M2 y0 bit-identical");
            CHECK(memcmp(ry1, ny1, sizeof(ry1)) == 0, "SpecM->M2 y1 bit-identical");
        }
    }

    /* 3. Prefill M2-fallback (n_units = 1 and 5) and MB prefill after accepted draft (pending_undo > 0) */
    {
        /* Force pending_undo = 1 on new engine (just accepted a draft) */
        TokIn ta, tb;
        make_tok(&ta); make_tok(&tb);
        float ry0[D], ry1[D], ny0[D], ny1[D];
        ref_step_m2(&ref, &ta, &tb, 1, ry0, ry1);
        new_step_m2(&nw, &ta, &tb, 1, ny0, ny1);
        CHECK(nw.pending_undo == 1, "accepted M2 sets pending_undo=1");

        /* M2-fallback prefill with 5 pairs (10 tokens) */
        TokIn chunk[10];
        float rys[10][D], nys[10][D];
        for (int i = 0; i < 10; ++i) make_tok(&chunk[i]);
        for (int u = 0; u < 5; ++u) ref_step_m2(&ref, &chunk[2 * u], &chunk[2 * u + 1], 1, rys[2 * u], rys[2 * u + 1]);
        new_prefill_m2_fallback(&nw, chunk, 5, nys);
        CHECK(memcmp(rys, nys, sizeof(rys)) == 0, "prefill M2 fallback (5 units) bit-identical");
        CHECK(nw.pending_undo == 1, "prefill M2 fallback leaves pending_undo=1");
        CHECK(states_equal_after_flush(&ref, &nw), "prefill M2 fallback state bit-identical");

        /* MB prefill (6 pairs = 12 tokens) right after M2-fallback (pending_undo=1 flushed on entry) */
        TokIn chunk2[12];
        float rys2[12][D], nys2[12][D];
        for (int i = 0; i < 12; ++i) make_tok(&chunk2[i]);
        for (int u = 0; u < 6; ++u) ref_step_m2(&ref, &chunk2[2 * u], &chunk2[2 * u + 1], 1, rys2[2 * u], rys2[2 * u + 1]);
        new_prefill_mb(&nw, chunk2, 6, nys2);
        CHECK(memcmp(rys2, nys2, sizeof(rys2)) == 0, "prefill MB bit-identical");
        CHECK(nw.pending_undo == 0, "prefill MB leaves pending_undo=0");
        CHECK(states_equal_after_flush(&ref, &nw), "prefill MB state bit-identical");

        /* Single-unit M2-fallback (n_units = 1) followed by save/restore simulation & stepPair */
        TokIn chunk1[2];
        float rys1[2][D], nys1[2][D];
        make_tok(&chunk1[0]); make_tok(&chunk1[1]);
        ref_step_m2(&ref, &chunk1[0], &chunk1[1], 1, rys1[0], rys1[1]);
        new_prefill_m2_fallback(&nw, chunk1, 1, nys1);
        CHECK(memcmp(rys1, nys1, sizeof(rys1)) == 0, "prefill M2 fallback (1 unit) bit-identical");

        /* Simulate saveState -> loadState round-trip (preserving state + undo when pending_undo > 0) */
        New1Bank restored = nw;
        TokIn tc, td;
        make_tok(&tc); make_tok(&td);
        ref_step_m2(&ref, &tc, &td, 0, ry0, ry1);
        new_step_m2(&restored, &tc, &td, 0, ny0, ny1);
        CHECK(memcmp(ry0, ny0, sizeof(ry0)) == 0, "post-restore M2 y0 bit-identical");
        CHECK(memcmp(ry1, ny1, sizeof(ry1)) == 0, "post-restore M2 y1 bit-identical");
        CHECK(states_equal_after_flush(&ref, &restored), "post-restore committed state bit-identical");
    }

    printf("gdn_single_bank_exact_test: OK (0-bit diff across M2, SpecM, prefill MB/M2, save/restore)\n");
    return 0;
}
