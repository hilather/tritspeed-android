#!/usr/bin/env python3
"""Compare next-token BF16 logit dumps from fold8-vk-chat (TF_VK_EVAL_TAIL_LOGITS) for KV8 vs BF16.

Usage:
    python3 scripts/compare_kv8_logits.py <bf16.bin> <kv8.bin> [--vocab 248320] [--kl-gate 0.015]
    python3 scripts/compare_kv8_logits.py --self-test
"""
import argparse
import math
import os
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

    # KL(BF16 || KV8) per token
    kl_tok = np.sum(p_ref * (lp_ref - lp_cand), axis=-1)
    kl_tok = np.maximum(kl_tok, 0.0)
    # Symmetric JSD
    m = 0.5 * (p_ref + p_cand)
    lm = np.log(np.maximum(m, 1e-300))
    jsd_tok = 0.5 * np.sum(p_ref * (lp_ref - lm), axis=-1) + 0.5 * np.sum(p_cand * (lp_cand - lm), axis=-1)
    jsd_tok = np.maximum(jsd_tok, 0.0)

    top1_ref = np.argmax(ref, axis=-1)
    top1_cand = np.argmax(cand, axis=-1)
    top1_agree = float(np.mean(top1_ref == top1_cand))

    # Top-5 overlap
    k5 = min(5, vocab)
    t5_ref = np.argpartition(-ref, k5 - 1, axis=-1)[:, :k5]
    t5_cand = np.argpartition(-cand, k5 - 1, axis=-1)[:, :k5]
    ov5 = []
    for i in range(n_tok):
        ov5.append(len(set(t5_ref[i].tolist()) & set(t5_cand[i].tolist())) / float(k5))

    diff = (cand - ref).astype(np.float64)
    rel_l2 = np.linalg.norm(diff, axis=-1) / (np.linalg.norm(ref.astype(np.float64), axis=-1) + 1e-12)
    max_abs = float(np.max(np.abs(diff)))

    return {
        "n_tok": n_tok,
        "vocab": vocab,
        "kl_mean": float(np.mean(kl_tok)),
        "kl_median": float(np.median(kl_tok)),
        "kl_p95": float(np.percentile(kl_tok, 95)),
        "kl_max": float(np.max(kl_tok)),
        "jsd_mean": float(np.mean(jsd_tok)),
        "top1_agree": top1_agree,
        "top5_overlap": float(np.mean(ov5)),
        "rel_l2_mean": float(np.mean(rel_l2)),
        "max_abs": max_abs,
    }


def self_test() -> int:
    rng = np.random.default_rng(20261226)
    ref = rng.standard_normal((16, 4096)).astype(np.float32) * 3.0
    # Identical -> 0 KL, 100% top1
    m0 = compare_logits(ref, ref.copy())
    assert m0["kl_mean"] == 0.0 and m0["top1_agree"] == 1.0 and m0["rel_l2_mean"] == 0.0
    # Small KV8-like logit noise (sigma=0.04) -> tiny KL < 0.005, high top1
    cand = ref + rng.standard_normal(ref.shape).astype(np.float32) * 0.04
    m1 = compare_logits(ref, cand)
    assert 0.0 < m1["kl_mean"] < 0.005, f"unexpected kl_mean={m1['kl_mean']}"
    assert m1["top1_agree"] >= 0.9, f"unexpected top1={m1['top1_agree']}"
    print(f"compare_kv8_logits.py --self-test PASS (noise kl_mean={m1['kl_mean']:.6f} top1={m1['top1_agree']*100:.1f}%)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bf16_bin", nargs="?")
    ap.add_argument("kv8_bin", nargs="?")
    ap.add_argument("--vocab", type=int, default=248320)
    ap.add_argument("--kl-gate", type=float, default=0.015, help="Max allowed mean KL(BF16||KV8) in nats")
    ap.add_argument("--top1-gate", type=float, default=0.95, help="Min allowed top-1 agreement")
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
    print(
        f"KV8_KL_EVAL tokens={m['n_tok']} vocab={m['vocab']} "
        f"kl_mean={m['kl_mean']:.6f} kl_med={m['kl_median']:.6f} kl_p95={m['kl_p95']:.6f} kl_max={m['kl_max']:.6f} "
        f"jsd_mean={m['jsd_mean']:.6f} top1={m['top1_agree']*100:.2f}% top5={m['top5_overlap']*100:.2f}% "
        f"logit_rel_l2={m['rel_l2_mean']:.6f} logit_max_abs={m['max_abs']:.4f} "
        f"gate={'PASS' if passed else 'FAIL'} (kl<={args.kl_gate}, top1>={args.top1_gate*100:.1f}%)"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
