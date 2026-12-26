#!/usr/bin/env python3
"""Compare next-token BF16 logit dumps from fold8-vk-chat (TF_VK_EVAL_TAIL_LOGITS) for KV8 vs BF16.

Supports numbers-only tail diagnostics (--tail-top K, --diag <diag.tsv>) to pinpoint which tail tokens,
QSA layers, heads, channels, and KV distance buckets drive heavy-tail KL. Never prints token text.

Usage:
    python3 scripts/compare_kv8_logits.py <bf16.bin> <kv8.bin> [--vocab 248320] [--kl-gate 0.015]
                                          [--tag NAME] [--tail-top 10] [--diag diag.tsv]
    python3 scripts/compare_kv8_logits.py --self-test
"""
import argparse
import sys
import numpy as np


def load_bf16_logits(path: str, vocab: int) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint16)
    if raw.size == 0 or raw.size % vocab != 0:
        raise ValueError(f"{path}: {raw.size} uint16s is not a non-empty multiple of vocab={vocab}")
    u32 = raw.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(-1, vocab)


def log_softmax_f64(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    mx = np.max(x64, axis=-1, keepdims=True)
    shifted = x64 - mx
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def compare_logits(ref: np.ndarray, cand: np.ndarray) -> dict:
    if ref.shape != cand.shape:
        raise ValueError(f"shape mismatch: ref={ref.shape} cand={cand.shape}")
    n_tok, vocab = ref.shape
    lp_ref = log_softmax_f64(ref)
    lp_cand = log_softmax_f64(cand)
    p_ref = np.exp(lp_ref)
    p_cand = np.exp(lp_cand)

    kl_tok = np.maximum(np.sum(p_ref * (lp_ref - lp_cand), axis=-1), 0.0)
    ent_ref = np.maximum(-np.sum(p_ref * lp_ref, axis=-1), 0.0)
    m = 0.5 * (p_ref + p_cand)
    lm = np.log(np.maximum(m, 1e-300))
    jsd_tok = np.maximum(
        0.5 * np.sum(p_ref * (lp_ref - lm), axis=-1) + 0.5 * np.sum(p_cand * (lp_cand - lm), axis=-1),
        0.0,
    )

    top1_ref = np.argmax(ref, axis=-1)
    top1_cand = np.argmax(cand, axis=-1)
    top1_match = (top1_ref == top1_cand)
    top1_agree = float(np.mean(top1_match))
    ref_top1_prob = p_ref[np.arange(n_tok), top1_ref]

    k5 = min(5, vocab)
    t5_ref = np.argpartition(-ref, k5 - 1, axis=-1)[:, :k5]
    t5_cand = np.argpartition(-cand, k5 - 1, axis=-1)[:, :k5]
    ov5 = [len(set(t5_ref[i].tolist()) & set(t5_cand[i].tolist())) / float(k5) for i in range(n_tok)]

    diff = (cand - ref).astype(np.float64)
    rel_l2 = np.linalg.norm(diff, axis=-1) / (np.linalg.norm(ref.astype(np.float64), axis=-1) + 1e-12)
    tok_max_abs = np.max(np.abs(diff), axis=-1)

    return {
        "n_tok": n_tok,
        "vocab": vocab,
        "kl_mean": float(np.mean(kl_tok)),
        "kl_median": float(np.median(kl_tok)),
        "kl_p90": float(np.percentile(kl_tok, 90)),
        "kl_p95": float(np.percentile(kl_tok, 95)),
        "kl_max": float(np.max(kl_tok)),
        "kl_gt_gate_cnt": int(np.sum(kl_tok > 0.015)),
        "kl_gt_01_cnt": int(np.sum(kl_tok > 0.1)),
        "jsd_mean": float(np.mean(jsd_tok)),
        "top1_agree": top1_agree,
        "top5_overlap": float(np.mean(ov5)),
        "rel_l2_mean": float(np.mean(rel_l2)),
        "max_abs": float(np.max(tok_max_abs)),
        "kl_tok": kl_tok,
        "jsd_tok": jsd_tok,
        "rel_l2_tok": rel_l2,
        "max_abs_tok": tok_max_abs,
        "top1_match_tok": top1_match,
        "ref_top1_prob_tok": ref_top1_prob,
        "ent_ref_tok": ent_ref,
    }


def parse_diag_tsv(path: str) -> dict:
    kv_err, head_attn, tail_tok = [], [], {}
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("SEC\t"):
                continue
            parts = line.split("\t")
            sec = parts[0]
            if sec == "KV_ERR" and len(parts) >= 16:
                kv_err.append({
                    "layer": int(parts[1]), "kvh": int(parts[2]),
                    "k_rel": float(parts[3]), "k_rope_rel": float(parts[4]), "k_nope_rel": float(parts[5]),
                    "k_rot_rel": float(parts[6]), "k_g8_rel": float(parts[7]),
                    "k_crest_max": float(parts[8]), "top_ch": int(parts[9]), "top_ch_ratio": float(parts[10]),
                    "v_rel": float(parts[11]), "v_sink_rel": float(parts[12]),
                    "k_max_abs": float(parts[13]), "v_max_abs": float(parts[14]), "v_sink_max": float(parts[15]),
                })
            elif sec == "HEAD_ATTN" and len(parts) >= 13:
                head_attn.append({
                    "layer": int(parts[1]), "head": int(parts[2]),
                    "sc_rms": float(parts[3]), "sc_max": float(parts[4]),
                    "akl_mean": float(parts[5]), "akl_max": float(parts[6]),
                    "orel_mean": float(parts[7]), "orel_max": float(parts[8]),
                    "ovonly_max": float(parts[9]), "sink_mass": float(parts[10]),
                    "rec_mass": float(parts[11]), "worst_bkt": int(parts[12]),
                })
            elif sec == "TAIL_TOK" and len(parts) >= 13:
                ti = int(parts[1])
                tail_tok[ti] = {
                    "pos": int(parts[2]), "dist_sink": int(parts[3]), "dist_end": int(parts[4]),
                    "worst_layer": int(parts[5]), "worst_head": int(parts[6]),
                    "max_akl": float(parts[7]), "sum_akl": float(parts[8]),
                    "max_sc_err": float(parts[9]), "max_orel": float(parts[10]),
                    "peak_pos": int(parts[11]), "peak_dist": int(parts[12]),
                }
    return {"kv_err": kv_err, "head_attn": head_attn, "tail_tok": tail_tok}


def print_tail_diagnostics(m: dict, top_k: int, diag_path: str | None) -> None:
    kl = m["kl_tok"]
    order = np.argsort(-kl)
    k = min(top_k, len(order))
    diag = parse_diag_tsv(diag_path) if diag_path else None
    tail_map = diag["tail_tok"] if diag else {}

    print(
        f"KV8_TAIL_DIST n={m['n_tok']} gt_0.015={m['kl_gt_gate_cnt']} gt_0.1={m['kl_gt_01_cnt']} "
        f"p50={m['kl_median']:.6f} p90={m['kl_p90']:.6f} p95={m['kl_p95']:.6f} max={m['kl_max']:.6f}"
    )
    for rank in range(k):
        ti = int(order[rank])
        extra = ""
        if ti in tail_map:
            td = tail_map[ti]
            extra = (
                f" pos={td['pos']} dist_end={td['dist_end']} worst_L={td['worst_layer']} worst_H={td['worst_head']} "
                f"max_akl={td['max_akl']:.5f} sum_akl={td['sum_akl']:.5f} max_sc={td['max_sc_err']:.4f} "
                f"max_orel={td['max_orel']:.4f} peak_pos={td['peak_pos']} peak_dist={td['peak_dist']}"
            )
        print(
            f"KV8_TAIL_TOK rank={rank+1} tok_idx={ti} kl={kl[ti]:.6f} top1={int(m['top1_match_tok'][ti])} "
            f"ref_p1={m['ref_top1_prob_tok'][ti]:.4f} ref_H={m['ent_ref_tok'][ti]:.3f} "
            f"rel_l2={m['rel_l2_tok'][ti]:.5f} max_abs={m['max_abs_tok'][ti]:.3f}{extra}"
        )

    if diag and diag["kv_err"]:
        top_kv = sorted(diag["kv_err"], key=lambda r: -r["k_rel"])[:5]
        for r in top_kv:
            print(
                f"KV8_DIAG_KV layer={r['layer']} kvh={r['kvh']} k_rel={r['k_rel']:.5f} "
                f"(rope={r['k_rope_rel']:.5f} nope={r['k_nope_rel']:.5f} krot={r['k_rot_rel']:.5f} kg8={r['k_g8_rel']:.5f}) "
                f"crest={r['k_crest_max']:.2f} top_ch={r['top_ch']}({r['top_ch_ratio']:.1f}x) "
                f"v_rel={r['v_rel']:.5f} v_sink_rel={r['v_sink_rel']:.5f} v_sink_max={r['v_sink_max']:.2f}"
            )
    if diag and diag["head_attn"]:
        top_ha = sorted(diag["head_attn"], key=lambda r: -r["akl_max"])[:5]
        for r in top_ha:
            print(
                f"KV8_DIAG_HEAD layer={r['layer']} head={r['head']} sc_rms={r['sc_rms']:.4f} sc_max={r['sc_max']:.3f} "
                f"akl_mean={r['akl_mean']:.5f} akl_max={r['akl_max']:.5f} orel_max={r['orel_max']:.4f} "
                f"ovonly_max={r['ovonly_max']:.4f} sink16_m={r['sink_mass']:.3f} rec128_m={r['rec_mass']:.3f} bkt={r['worst_bkt']}"
            )
    if tail_map and len(tail_map) == len(kl):
        sum_akl = np.array([tail_map[i]["sum_akl"] for i in range(len(kl))], dtype=np.float64)
        max_sc = np.array([tail_map[i]["max_sc_err"] for i in range(len(kl))], dtype=np.float64)
        if np.std(kl) > 0 and np.std(sum_akl) > 0:
            corr_akl = float(np.corrcoef(kl, sum_akl)[0, 1])
            corr_sc = float(np.corrcoef(kl, max_sc)[0, 1]) if np.std(max_sc) > 0 else 0.0
            print(f"KV8_DIAG_CORR r_kl_sum_akl={corr_akl:.4f} r_kl_max_sc={corr_sc:.4f}")


def self_test() -> int:
    rng = np.random.default_rng(20261226)
    ref = rng.standard_normal((16, 4096)).astype(np.float32) * 3.0
    m0 = compare_logits(ref, ref.copy())
    assert m0["kl_mean"] == 0.0 and m0["top1_agree"] == 1.0 and m0["rel_l2_mean"] == 0.0
    cand = ref + rng.standard_normal(ref.shape).astype(np.float32) * 0.04
    m1 = compare_logits(ref, cand)
    assert 0.0 < m1["kl_mean"] < 0.005, f"unexpected kl_mean={m1['kl_mean']}"
    assert m1["top1_agree"] >= 0.9, f"unexpected top1={m1['top1_agree']}"
    # Test heavy-tail detection
    cand_tail = ref.copy()
    cand_tail[3] += rng.standard_normal(4096).astype(np.float32) * 2.5
    m2 = compare_logits(ref, cand_tail)
    assert m2["kl_max"] > 0.5 and m2["kl_median"] < 0.001 and m2["kl_gt_01_cnt"] == 1
    print(
        f"compare_kv8_logits.py --self-test PASS "
        f"(noise kl_mean={m1['kl_mean']:.6f} top1={m1['top1_agree']*100:.1f}%, tail_max={m2['kl_max']:.4f})"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bf16_bin", nargs="?")
    ap.add_argument("kv8_bin", nargs="?")
    ap.add_argument("--vocab", type=int, default=248320)
    ap.add_argument("--kl-gate", type=float, default=0.015, help="Max allowed mean KL(BF16||KV8) in nats")
    ap.add_argument("--top1-gate", type=float, default=0.95, help="Min allowed top-1 agreement")
    ap.add_argument("--tag", default="", help="Optional arm tag prefix")
    ap.add_argument("--tail-top", type=int, default=0, help="Print top-K worst tail tokens (numbers only)")
    ap.add_argument("--diag", default=None, help="Optional TF_VK_EVAL_TAIL_DIAG TSV path")
    ap.add_argument("--no-fail-exit", action="store_true", help="Exit 0 even when gate=FAIL (for multi-arm sweeps)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return self_test()
    if not args.bf16_bin or not args.kv8_bin:
        ap.error("Provide <bf16_bin> <kv8_bin> or --self-test")

    ref = load_bf16_logits(args.bf16_bin, args.vocab)
    cand = load_bf16_logits(args.kv8_bin, args.vocab)
    m = compare_logits(ref, cand)
    passed = (m["kl_mean"] <= args.kl_gate) and (m["top1_agree"] >= args.top1_gate)
    tag_s = f"arm={args.tag} " if args.tag else ""
    print(
        f"KV8_KL_EVAL {tag_s}tokens={m['n_tok']} vocab={m['vocab']} "
        f"kl_mean={m['kl_mean']:.6f} kl_med={m['kl_median']:.6f} kl_p95={m['kl_p95']:.6f} kl_max={m['kl_max']:.6f} "
        f"jsd_mean={m['jsd_mean']:.6f} top1={m['top1_agree']*100:.2f}% top5={m['top5_overlap']*100:.2f}% "
        f"logit_rel_l2={m['rel_l2_mean']:.6f} logit_max_abs={m['max_abs']:.4f} "
        f"gate={'PASS' if passed else 'FAIL'} (kl<={args.kl_gate}, top1>={args.top1_gate*100:.1f}%)"
    )
    if args.tail_top > 0 or args.diag:
        print_tail_diagnostics(m, args.tail_top if args.tail_top > 0 else 10, args.diag)
    if args.no_fail_exit:
        return 0
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
