#!/usr/bin/env python3
"""Compare two TFLDUMP1 per-layer hidden-state dumps produced by TF_VK_LAYER_DUMP.

Usage:
    python3 scripts/cmp-layer-dump.py ref_gpu.bin test_npu.bin [--rel-tol 1e-6] [--max-chunks N]

Prints a layer-by-layer table (L00..L39) per chunk showing SHA-256 match,
relative L2 error (overall sampled tokens, tok0, and tokL), max abs diff,
worst (tok, elem) values, and highlights the exact first diverging layer.
"""

import argparse
import math
import struct
import sys
from typing import Dict, List, Tuple

FILE_HDR_FMT = "<8sII"
FILE_HDR_SIZE = struct.calcsize(FILE_HDR_FMT)
REC_HDR_FMT = "<IIIIIIQdfI"
REC_HDR_SIZE = struct.calcsize(REC_HDR_FMT)
assert FILE_HDR_SIZE == 16 and REC_HDR_SIZE == 48, (FILE_HDR_SIZE, REC_HDR_SIZE)


def bf16_to_f32(u16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u16 << 16))[0]


def read_dump(path: str) -> List[dict]:
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < FILE_HDR_SIZE:
        raise ValueError(f"{path}: truncated header ({len(data)} bytes)")
    magic, version, _ = struct.unpack_from(FILE_HDR_FMT, data, 0)
    if magic != b"TFLDUMP1" or version != 1:
        raise ValueError(f"{path}: bad magic/version ({magic!r}, v{version})")
    off = FILE_HDR_SIZE
    recs: List[dict] = []
    while off < len(data):
        if off + REC_HDR_SIZE > len(data):
            raise ValueError(f"{path}: truncated record header at offset {off}")
        (
            chunk_idx,
            pos0,
            n_tok,
            layer_idx,
            W,
            n_samp,
            sha64,
            l2_all,
            max_abs,
            flags,
        ) = struct.unpack_from(REC_HDR_FMT, data, off)
        off += REC_HDR_SIZE
        idx_bytes = n_samp * 4
        val_bytes = n_samp * W * 2
        if off + idx_bytes + val_bytes > len(data):
            raise ValueError(f"{path}: truncated record payload at ck={chunk_idx} L={layer_idx}")
        tok_indices = list(struct.unpack_from(f"<{n_samp}I", data, off))
        off += idx_bytes
        raw_u16 = struct.unpack_from(f"<{n_samp * W}H", data, off)
        off += val_bytes
        tokens: Dict[int, Tuple[int, ...]] = {}
        for i, ti in enumerate(tok_indices):
            tokens[ti] = raw_u16[i * W : (i + 1) * W]
        recs.append(
            {
                "chunk_idx": chunk_idx,
                "pos0": pos0,
                "n_tok": n_tok,
                "layer_idx": layer_idx,
                "W": W,
                "sha64": sha64,
                "l2_all": l2_all,
                "max_abs": max_abs,
                "hmx": flags & 1,
                "tok_indices": tok_indices,
                "tokens": tokens,
            }
        )
    return recs


def compare_token_vecs(a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[float, float, int, float, float, int]:
    diff_sq = 0.0
    ref_sq = 0.0
    max_abs = 0.0
    worst_i = 0
    worst_a = 0.0
    worst_b = 0.0
    n_diff_u16 = 0
    for i, (ua, ub) in enumerate(zip(a, b)):
        if ua != ub:
            n_diff_u16 += 1
            fa = bf16_to_f32(ua)
            fb = bf16_to_f32(ub)
            d = abs(fa - fb)
            diff_sq += d * d
            ref_sq += fa * fa
            if d > max_abs:
                max_abs = d
                worst_i = i
                worst_a = fa
                worst_b = fb
        else:
            fa = bf16_to_f32(ua)
            ref_sq += fa * fa
    rel_l2 = math.sqrt(diff_sq) / max(math.sqrt(ref_sq), 1e-12)
    return rel_l2, max_abs, worst_i, worst_a, worst_b, n_diff_u16


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare two TFLDUMP1 layer hidden-state dumps")
    ap.add_argument("ref", help="Reference dump (e.g. GPU path)")
    ap.add_argument("test", help="Test dump (e.g. NPU or CPU_REF path)")
    ap.add_argument("--rel-tol", type=float, default=0.0, help="Relative L2 threshold for flagging divergence (default 0 = any diff)")
    ap.add_argument("--max-chunks", type=int, default=0, help="Limit comparison to first N chunks (0 = all)")
    args = ap.parse_args()

    ref_recs = read_dump(args.ref)
    test_recs = read_dump(args.test)

    ref_map = {(r["chunk_idx"], r["layer_idx"]): r for r in ref_recs}
    test_map = {(r["chunk_idx"], r["layer_idx"]): r for r in test_recs}
    keys = sorted(set(ref_map.keys()) & set(test_map.keys()))
    if args.max_chunks > 0:
        keys = [k for k in keys if k[0] < args.max_chunks]

    if not keys:
        print("ERROR: no overlapping (chunk_idx, layer_idx) records found", file=sys.stderr)
        return 2

    print(
        f"{'ck':>2} {'L':>3} {'pos0':>5} {'ntok':>4} {'hmx':>3} {'sha':>5} "
        f"{'relL2':>10} {'tok0_L2':>10} {'tokL_L2':>10} {'maxAbs':>9} {'diff%':>6}  worst (tok,idx): ref -> test"
    )
    print("-" * 108)

    first_sha_div = None
    first_tol_div = None

    for ck, L in keys:
        r = ref_map[(ck, L)]
        t = test_map[(ck, L)]
        if r["W"] != t["W"] or r["n_tok"] != t["n_tok"]:
            print(f"{ck:2d} L{L:02d} SHAPE MISMATCH ref=({r['n_tok']},{r['W']}) test=({t['n_tok']},{t['W']})")
            return 2

        common_toks = sorted(set(r["tokens"].keys()) & set(t["tokens"].keys()))
        sha_eq = r["sha64"] == t["sha64"]

        total_diff_sq = 0.0
        total_ref_sq = 0.0
        worst_abs = 0.0
        worst_tok = -1
        worst_elem = 0
        worst_ref = 0.0
        worst_got = 0.0
        total_diff_u16 = 0
        total_elems = 0
        per_tok_rel: Dict[int, float] = {}

        for ti in common_toks:
            va = r["tokens"][ti]
            vb = t["tokens"][ti]
            rel_t, max_t, wi, wa, wb, nd = compare_token_vecs(va, vb)
            per_tok_rel[ti] = rel_t
            # Reconstruct sums for pooled relL2
            for ua, ub in zip(va, vb):
                fa = bf16_to_f32(ua)
                total_ref_sq += fa * fa
                if ua != ub:
                    d = fa - bf16_to_f32(ub)
                    total_diff_sq += d * d
            total_diff_u16 += nd
            total_elems += len(va)
            if max_t > worst_abs:
                worst_abs = max_t
                worst_tok = ti
                worst_elem = wi
                worst_ref = wa
                worst_got = wb

        pooled_rel = math.sqrt(total_diff_sq) / max(math.sqrt(total_ref_sq), 1e-12)
        t0_rel = per_tok_rel.get(0, float("nan"))
        tl_idx = r["n_tok"] - 1
        tl_rel = per_tok_rel.get(tl_idx, float("nan"))
        diff_pct = 100.0 * total_diff_u16 / max(total_elems, 1)

        if not sha_eq and first_sha_div is None:
            first_sha_div = (ck, L, pooled_rel, worst_abs)
        if ((not sha_eq and args.rel_tol == 0.0) or pooled_rel > args.rel_tol) and first_tol_div is None:
            first_tol_div = (ck, L, pooled_rel, worst_abs)

        worst_str = "-" if worst_tok < 0 else f"({worst_tok},{worst_elem}): {worst_ref:.5g} -> {worst_got:.5g}"
        print(
            f"{ck:2d} L{L:02d} {r['pos0']:5d} {r['n_tok']:4d} {r['hmx']}/{t['hmx']} "
            f"{'MATCH' if sha_eq else 'DIFF ':>5} "
            f"{pooled_rel:10.6f} {t0_rel:10.6f} {tl_rel:10.6f} {worst_abs:9.5f} {diff_pct:5.1f}%  {worst_str}"
        )

    print("-" * 108)
    if first_sha_div is None:
        print(f"RESULT: BIT-IDENTICAL across all {len(keys)} compared (chunk, layer) records.")
        return 0
    ck, L, rel_l2, max_abs = first_sha_div
    print(f"FIRST SHA DIVERGENCE: chunk={ck} layer=L{L:02d} (relL2={rel_l2:.6f}, maxAbs={max_abs:.5f})")
    if first_tol_div is not None and args.rel_tol > 0.0:
        ck2, L2, rel2, max2 = first_tol_div
        print(f"FIRST >{args.rel_tol:g} DIVERGENCE: chunk={ck2} layer=L{L2:02d} (relL2={rel2:.6f}, maxAbs={max2:.5f})")
    return 1 if first_tol_div is not None else 0


if __name__ == "__main__":
    sys.exit(main())
