#!/usr/bin/env python3
"""Offline pack-time fold of Heretic per-expert MoE column scales (.tshe v1)
into each expert's up-projection row scales inside a TritSpeed experts_ts.bin pack (TFVTSPK1).

IMPORTANT (NOT BYTE-IDENTICAL):
  Folding multiplies each up_proj block FP16 scale by the Heretic FP16 column scale and
  rounds once back to FP16 (`fp16(fp32(d) * fp32(col_scale))`), instead of applying
  `heretic_col_scale.comp` in FP32 after SwiGLU at runtime. Because of that single FP16
  rounding, folded packs are NOT byte-identical to runtime `heretic_col_scale.comp` and
  MUST stay OFF for byte-exact LOGITS_SHA runs. Judge folded quality with a trivia read
  against the exact phone file.

Why fold:
  Removes 40 runtime `heretic_col_scale` dispatches per decode step AND unblocks
  hit-overlap + full 40-layer single-submit GPU chaining (`TF_VK_ONE_SUBMIT=1`) on
  twinplane packs that carry Heretic MoE column scales.

Usage:
  python fold_heretic_moe_col.py \\
    --pack experts_ts.bin \\
    --heretic heretic_edit.tshe \\
    --out-pack experts_ts_heretic_folded.bin \\
    [--out-heretic heretic_edit_no_moe_col.tshe]
  python fold_heretic_moe_col.py --self-test
"""
import argparse
import os
import struct
import sys
import tempfile
import numpy as np

TSPK_MAGIC = b"TFVTSPK1"
TSPK_VERSION = 1
TSPK_HEADER_BYTES = 4096
TSPK_INDEX_ENTRY_BYTES = 24
FLAG_HAS_ABSENT = 1
FLAG_HAS_SIDECARS = 2
FLAG_HAS_BITCOS = 4
FLAG_HAS_HERETIC_MOE_FOLDED = 8
ABSENT_GEAR = 0xFF

# Gear enum values matching engine/vulkan_m1/ts_gears.zig
GEAR_TQ1_0 = 0
GEAR_LM9 = 1
GEAR_LM16 = 2
GEAR_PTQ1_0 = 3
GEAR_PTQ2_0 = 4
GEAR_BITCOS1_0 = 5

FIXED_GEAR_SPEC = {
    GEAR_TQ1_0: (256, 54, (52,)),
    GEAR_LM9: (256, 106, (104,)),
    GEAR_LM16: (256, 130, (128,)),
    GEAR_PTQ1_0: (128, 28, (26,)),
    GEAR_PTQ2_0: (128, 56, (26, 54)),
}

TSHE_MAGIC = b"TSHE"
TSHE_VERSION = 1
TSHE_HEADER_BYTES = 32
TSHE_FLAG_ATTN_COL = 1 << 0
TSHE_FLAG_MOE_COL = 1 << 1


def parse_tshe(raw: bytes):
    if len(raw) < TSHE_HEADER_BYTES or raw[:4] != TSHE_MAGIC:
        raise ValueError("Invalid TSHE magic or truncated header")
    ver, start_l, end_l, n_embd, rank, n_expert, flags = struct.unpack_from("<7I", raw, 4)
    if ver != TSHE_VERSION:
        raise ValueError(f"Unsupported TSHE version {ver}")
    if end_l <= start_l:
        raise ValueError(f"Invalid layer range {start_l}..{end_l}")
    pos = TSHE_HEADER_BYTES
    layers = []
    for li in range(end_l - start_l):
        (alpha_attn,) = struct.unpack_from("<f", raw, pos)
        pos += 4
        u_bytes = n_embd * rank * 4
        basis_u = raw[pos : pos + u_bytes]
        pos += u_bytes
        ra_bytes = n_expert * 4
        routed_alpha = raw[pos : pos + ra_bytes]
        pos += ra_bytes
        attn_in_dim = 0
        attn_col = b""
        if flags & TSHE_FLAG_ATTN_COL:
            (attn_in_dim,) = struct.unpack_from("<I", raw, pos)
            pos += 4
            attn_col = raw[pos : pos + attn_in_dim * 2]
            pos += attn_in_dim * 2
        moe_ff_dim = 0
        moe_col = None
        if flags & TSHE_FLAG_MOE_COL:
            (moe_ff_dim,) = struct.unpack_from("<I", raw, pos)
            pos += 4
            n_u16 = n_expert * moe_ff_dim
            moe_col = np.frombuffer(raw, dtype="<f2", count=n_u16, offset=pos).reshape(n_expert, moe_ff_dim).copy()
            pos += n_u16 * 2
        layers.append({
            "layer": start_l + li,
            "alpha_attn": alpha_attn,
            "basis_u": basis_u,
            "routed_alpha": routed_alpha,
            "attn_in_dim": attn_in_dim,
            "attn_col": attn_col,
            "moe_ff_dim": moe_ff_dim,
            "moe_col": moe_col,
        })
    if pos != len(raw):
        raise ValueError(f"Trailing bytes in TSHE ({len(raw) - pos})")
    return {
        "start_layer": start_l,
        "end_layer": end_l,
        "n_embd": n_embd,
        "rank": rank,
        "n_expert": n_expert,
        "flags": flags,
        "layers": layers,
    }


def write_tshe_without_moe_col(tshe: dict, out_path: str):
    new_flags = tshe["flags"] & ~TSHE_FLAG_MOE_COL
    out = bytearray()
    out += TSHE_MAGIC
    out += struct.pack(
        "<7I",
        TSHE_VERSION,
        tshe["start_layer"],
        tshe["end_layer"],
        tshe["n_embd"],
        tshe["rank"],
        tshe["n_expert"],
        new_flags,
    )
    for lyr in tshe["layers"]:
        out += struct.pack("<f", lyr["alpha_attn"])
        out += lyr["basis_u"]
        out += lyr["routed_alpha"]
        if new_flags & TSHE_FLAG_ATTN_COL:
            out += struct.pack("<I", lyr["attn_in_dim"])
            out += lyr["attn_col"]
    with open(out_path, "wb") as f:
        f.write(out)


def fold_fp16_scales(scales_f16: np.ndarray, col_f16: np.ndarray, stats: dict) -> np.ndarray:
    """Multiply block FP16 scales [d_ff, nb] by per-row col_f16 [d_ff, 1] in FP32 and round to FP16."""
    exact_f32 = scales_f16.astype(np.float32) * col_f16.astype(np.float32)
    folded_f16 = exact_f32.astype(np.float16)
    if np.any(np.isnan(folded_f16)) or np.any(np.isinf(folded_f16)):
        raise ValueError("FP16 overflow/NaN while folding Heretic moe_col_scale into up_proj scales")
    diff = np.abs(folded_f16.astype(np.float32) - exact_f32)
    max_abs = float(diff.max()) if diff.size else 0.0
    denom = np.maximum(np.abs(exact_f32), 1e-12)
    max_rel = float((diff / denom).max()) if diff.size else 0.0
    stats["scales_folded"] += int(folded_f16.size)
    if max_abs > stats["max_abs_err"]:
        stats["max_abs_err"] = max_abs
    if max_rel > stats["max_rel_err"]:
        stats["max_rel_err"] = max_rel
    return folded_f16


def fold_pack(pack_path: str, heretic_path: str, out_pack_path: str, out_heretic_path: str = None):
    with open(heretic_path, "rb") as f:
        tshe = parse_tshe(f.read())
    if not (tshe["flags"] & TSHE_FLAG_MOE_COL):
        raise ValueError("Input .tshe does not set FLAG_MOE_COL_SCALE; nothing to fold")

    file_size = os.path.getsize(pack_path)
    if file_size < TSPK_HEADER_BYTES:
        raise ValueError("Truncated experts_ts.bin header")

    with open(pack_path, "rb") as fin:
        hdr = bytearray(fin.read(TSPK_HEADER_BYTES))
        if bytes(hdr[:8]) != TSPK_MAGIC:
            raise ValueError("Invalid TFVTSPK1 magic")
        ver, n_layers, n_experts, d_model, d_ff, align = struct.unpack_from("<6I", hdr, 8)
        index_off, index_bytes, data_off, hdr_file_bytes = struct.unpack_from("<4Q", hdr, 32)
        (flags,) = struct.unpack_from("<I", hdr, 220)
        if ver != TSPK_VERSION or hdr_file_bytes != file_size:
            raise ValueError(f"Pack header mismatch (ver={ver}, file_bytes={hdr_file_bytes} vs {file_size})")
        if flags & FLAG_HAS_HERETIC_MOE_FOLDED:
            raise ValueError("Input pack already has FLAG_HAS_HERETIC_MOE_FOLDED set; refusing double-fold")
        if tshe["n_expert"] != n_experts:
            raise ValueError(f"n_expert mismatch: pack={n_experts} vs tshe={tshe['n_expert']}")
        if tshe["end_layer"] > n_layers:
            raise ValueError(f"tshe end_layer={tshe['end_layer']} > pack n_layers={n_layers}")
        for lyr in tshe["layers"]:
            if lyr["moe_ff_dim"] != d_ff:
                raise ValueError(f"d_ff mismatch at layer {lyr['layer']}: pack={d_ff} vs tshe={lyr['moe_ff_dim']}")

        fin.seek(index_off)
        index_raw = fin.read(index_bytes)

        layer_map = {lyr["layer"]: lyr["moe_col"] for lyr in tshe["layers"]}
        stats = {
            "experts_folded": 0,
            "experts_absent": 0,
            "scales_folded": 0,
            "max_abs_err": 0.0,
            "max_rel_err": 0.0,
        }

        # Stream-copy the whole file, patching up_proj scales in place for layers in [start_layer, end_layer).
        new_flags = flags | FLAG_HAS_HERETIC_MOE_FOLDED
        struct.pack_into("<I", hdr, 220, new_flags)

        fin.seek(0)
        with open(out_pack_path, "wb") as fout:
            fout.write(hdr)
            fin.seek(TSPK_HEADER_BYTES)
            buf_sz = 16 * 1024 * 1024
            while True:
                chunk = fin.read(buf_sz)
                if not chunk:
                    break
                fout.write(chunk)

        with open(out_pack_path, "r+b") as fp:
            for layer_idx, moe_col in layer_map.items():
                for e in range(n_experts):
                    idx = layer_idx * n_experts + e
                    at = idx * TSPK_INDEX_ENTRY_BYTES
                    off, gu_bytes, dn_bytes, gu_gear, dn_gear, gu_rank, dn_rank, sc_off = struct.unpack_from(
                        "<QII4BI", index_raw, at
                    )
                    if gu_gear == ABSENT_GEAR:
                        stats["experts_absent"] += 1
                        continue
                    if (flags & FLAG_HAS_SIDECARS) and gu_rank != 0:
                        raise ValueError(
                            f"Layer {layer_idx} expert {e} has gu_rank={gu_rank} sidecar; "
                            f"cannot fold per-row moe_col_scale into ±1 sidecar U without re-fitting"
                        )
                    col_vec = moe_col[e][:, None]  # [d_ff, 1] f16
                    fp.seek(off)
                    gu_buf = bytearray(fp.read(gu_bytes))
                    if gu_gear in FIXED_GEAR_SPEC:
                        qk, blk_bytes, sc_offs = FIXED_GEAR_SPEC[gu_gear]
                        nb = d_model // qk
                        row_bytes = nb * blk_bytes
                        up_start = d_ff * row_bytes
                        up_view = np.frombuffer(gu_buf, dtype=np.uint8, count=d_ff * row_bytes, offset=up_start)
                        up_mat = up_view.reshape(d_ff, nb, blk_bytes)
                        for sc_o in sc_offs:
                            raw_sc = up_mat[:, :, sc_o : sc_o + 2].copy().view("<f2").reshape(d_ff, nb)
                            new_sc = fold_fp16_scales(raw_sc, col_vec, stats)
                            up_mat[:, :, sc_o : sc_o + 2] = new_sc.view(np.uint8).reshape(d_ff, nb, 2)
                    elif gu_gear == GEAR_BITCOS1_0:
                        rows = 2 * d_ff
                        nb = d_model // 128
                        sc_byte_off = (1 + rows + rows * nb * 4) * 4
                        up_sc_off = sc_byte_off + d_ff * nb * 2
                        raw_sc = np.frombuffer(gu_buf, dtype="<f2", count=d_ff * nb, offset=up_sc_off).reshape(d_ff, nb).copy()
                        new_sc = fold_fp16_scales(raw_sc, col_vec, stats)
                        gu_buf[up_sc_off : up_sc_off + d_ff * nb * 2] = new_sc.astype("<f2").tobytes()
                    else:
                        raise ValueError(f"Unsupported gu_gear={gu_gear} at layer {layer_idx} expert {e}")
                    fp.seek(off)
                    fp.write(gu_buf)
                    stats["experts_folded"] += 1

    if out_heretic_path:
        write_tshe_without_moe_col(tshe, out_heretic_path)

    return stats


def _dequant_ptq_plane(blk: np.ndarray) -> np.ndarray:
    """Decode one 28-byte ptq1_0 plane into 128 FP32 values (matching ts_gears.zig)."""
    d = float(np.frombuffer(blk[26:28].tobytes(), dtype="<f2")[0])
    pow3 = (1, 3, 9, 27, 81)
    out = np.empty(128, dtype=np.float32)
    for first, nbytes, digits, base in ((0, 16, 5, 0), (16, 8, 5, 80), (24, 2, 4, 120)):
        for n in range(digits):
            for m in range(nbytes):
                q = int(blk[first + m])
                shifted = (q * pow3[n]) & 0xFF
                xi = ((shifted * 3) >> 8) - 1
                out[base + n * nbytes + m] = float(xi) * d
    return out


def _build_synthetic_pack_and_tshe(tmp_dir: str, gear: int):
    rng = np.random.default_rng(20261226 + gear)
    n_layers, n_experts, d_model, d_ff = 2, 4, 256, 8
    align = 4096
    nb = d_model // 128

    records = []
    entries = []
    cur_off = align * 2  # header (4096) + index+signs (4096)
    for li in range(n_layers):
        for e in range(n_experts):
            if gear == GEAR_PTQ2_0:
                gu = bytearray(2 * d_ff * nb * 56)
                for r in range(2 * d_ff):
                    for b in range(nb):
                        o = (r * nb + b) * 56
                        gu[o : o + 26] = rng.integers(0, 243, size=26, dtype=np.uint8).tobytes()
                        gu[o + 26 : o + 28] = np.float16(rng.uniform(0.05, 0.4)).tobytes()
                        gu[o + 28 : o + 54] = rng.integers(0, 243, size=26, dtype=np.uint8).tobytes()
                        gu[o + 54 : o + 56] = np.float16(rng.uniform(0.01, 0.1)).tobytes()
                dn = bytes(d_model * (d_ff // 128 if d_ff >= 128 else 1) * 56)
            elif gear == GEAR_PTQ1_0:
                gu = bytearray(2 * d_ff * nb * 28)
                for r in range(2 * d_ff):
                    for b in range(nb):
                        o = (r * nb + b) * 28
                        gu[o : o + 26] = rng.integers(0, 243, size=26, dtype=np.uint8).tobytes()
                        gu[o + 26 : o + 28] = np.float16(rng.uniform(0.05, 0.4)).tobytes()
                dn = bytes(d_model * 28)
            elif gear == GEAR_BITCOS1_0:
                rows = 2 * d_ff
                nz = rng.integers(0, 0xFFFFFFFF, size=(rows, nb * 4), dtype=np.uint32)
                row_offs = []
                acc = 0
                for r in range(rows):
                    row_offs.append(acc)
                    acc += sum(int(bin(int(w)).count("1")) for w in nz[r])
                sc = rng.uniform(0.05, 0.4, size=(rows, nb)).astype("<f2")
                sign_words = (acc >> 5) + 2
                signs = np.zeros(sign_words, dtype="<u4")
                fixed_words = 1 + rows + rows * nb * 4 + (rows * nb + 1) // 2
                total_words = fixed_words + sign_words
                gu = bytearray()
                gu += struct.pack("<I", total_words)
                gu += struct.pack(f"<{rows}I", *row_offs)
                gu += nz.astype("<u4").tobytes()
                sc_bytes = sc.tobytes()
                if len(sc_bytes) % 4 != 0:
                    sc_bytes += b"\x00\x00"
                gu += sc_bytes
                gu += signs.tobytes()
                dn = bytes(64)
            else:
                raise ValueError(gear)
            rec = bytes(gu) + dn
            pad = (align - (len(rec) % align)) % align
            entries.append((cur_off, len(gu), len(dn), gear, gear))
            records.append(rec + b"\x00" * pad)
            cur_off += len(rec) + pad

    index_off = TSPK_HEADER_BYTES
    index_bytes = n_layers * n_experts * TSPK_INDEX_ENTRY_BYTES
    data_off = align * 2
    flags = FLAG_HAS_BITCOS if gear == GEAR_BITCOS1_0 else 0

    hdr = bytearray(TSPK_HEADER_BYTES)
    hdr[:8] = TSPK_MAGIC
    struct.pack_into("<6I", hdr, 8, TSPK_VERSION, n_layers, n_experts, d_model, d_ff, align)
    struct.pack_into("<4Q", hdr, 32, index_off, index_bytes, data_off, cur_off)
    struct.pack_into("<I", hdr, 220, flags)

    idx_buf = bytearray()
    for off, gub, dnb, gg, dg in entries:
        idx_buf += struct.pack("<QII4BI", off, gub, dnb, gg, dg, 0, 0, 0)
    idx_pad = bytes(data_off - (index_off + len(idx_buf)))

    pack_path = os.path.join(tmp_dir, f"in_g{gear}.bin")
    with open(pack_path, "wb") as f:
        f.write(hdr)
        f.write(idx_buf)
        f.write(idx_pad)
        for rec in records:
            f.write(rec)

    # Synthetic .tshe v1 covering layer 1 with FLAG_MOE_COL_SCALE
    rank = 2
    moe_col = rng.uniform(0.75, 1.35, size=(n_experts, d_ff)).astype("<f2")
    tshe_raw = bytearray()
    tshe_raw += TSHE_MAGIC
    tshe_raw += struct.pack("<7I", TSHE_VERSION, 1, 2, d_model, rank, n_experts, TSHE_FLAG_MOE_COL)
    tshe_raw += struct.pack("<f", 0.0)
    tshe_raw += np.zeros(d_model * rank, dtype="<f4").tobytes()
    tshe_raw += np.ones(n_experts, dtype="<f4").tobytes()
    tshe_raw += struct.pack("<I", d_ff)
    tshe_raw += moe_col.tobytes()

    tshe_path = os.path.join(tmp_dir, f"in_g{gear}.tshe")
    with open(tshe_path, "wb") as f:
        f.write(tshe_raw)
    return pack_path, tshe_path, moe_col, entries, d_model, d_ff


def run_self_test():
    with tempfile.TemporaryDirectory(prefix="ts_heretic_fold_") as td:
        for gear, name in ((GEAR_PTQ2_0, "ptq2_0"), (GEAR_PTQ1_0, "ptq1_0"), (GEAR_BITCOS1_0, "bitcos1_0")):
            pack_in, tshe_in, moe_col, entries, d_model, d_ff = _build_synthetic_pack_and_tshe(td, gear)
            pack_out = os.path.join(td, f"out_{name}.bin")
            tshe_out = os.path.join(td, f"out_{name}.tshe")
            stats = fold_pack(pack_in, tshe_in, pack_out, tshe_out)
            assert stats["experts_folded"] == 4
            assert stats["max_rel_err"] < 1e-3, f"FP16 rel err too high: {stats['max_rel_err']}"

            # Verify header flag and stripped .tshe
            with open(pack_out, "rb") as f:
                out_hdr = f.read(TSPK_HEADER_BYTES)
            (out_flags,) = struct.unpack_from("<I", out_hdr, 220)
            assert (out_flags & FLAG_HAS_HERETIC_MOE_FOLDED) != 0
            with open(tshe_out, "rb") as f:
                parsed_out = parse_tshe(f.read())
            assert (parsed_out["flags"] & TSHE_FLAG_MOE_COL) == 0

            # Refusing double-fold must raise ValueError
            try:
                fold_pack(pack_out, tshe_in, os.path.join(td, f"dup_{name}.bin"))
                raise AssertionError("double fold should fail")
            except ValueError:
                pass

            # Verify numerical SwiGLU equivalence on layer 1 expert 2 for ptq2_0 / ptq1_0!
            if gear in (GEAR_PTQ2_0, GEAR_PTQ1_0):
                off, gub, _, _, _ = entries[1 * 4 + 2]
                with open(pack_in, "rb") as f:
                    f.seek(off)
                    raw_in = np.frombuffer(f.read(gub), dtype=np.uint8)
                with open(pack_out, "rb") as f:
                    f.seek(off)
                    raw_out = np.frombuffer(f.read(gub), dtype=np.uint8)
                x = np.linspace(-0.5, 0.5, d_model, dtype=np.float32)
                nb = d_model // 128
                blk_b = 56 if gear == GEAR_PTQ2_0 else 28
                row_b = nb * blk_b
                # Gate rows must be 100% byte-identical!
                assert np.array_equal(raw_in[: d_ff * row_b], raw_out[: d_ff * row_b])
                # Up rows must match original * moe_col[2, c] within FP16 rounding (~5e-4 rel)!
                for c in range(d_ff):
                    r = d_ff + c
                    w_in = np.zeros(d_model, dtype=np.float32)
                    w_out = np.zeros(d_model, dtype=np.float32)
                    for b in range(nb):
                        bo = r * row_b + b * blk_b
                        w_in[b * 128 : (b + 1) * 128] = _dequant_ptq_plane(raw_in[bo : bo + 28])
                        w_out[b * 128 : (b + 1) * 128] = _dequant_ptq_plane(raw_out[bo : bo + 28])
                        if gear == GEAR_PTQ2_0:
                            w_in[b * 128 : (b + 1) * 128] += _dequant_ptq_plane(raw_in[bo + 28 : bo + 56])
                            w_out[b * 128 : (b + 1) * 128] += _dequant_ptq_plane(raw_out[bo + 28 : bo + 56])
                    ref = float(np.dot(w_in, x)) * float(moe_col[2, c])
                    got = float(np.dot(w_out, x))
                    rel = abs(got - ref) / max(abs(ref), 1e-6)
                    assert rel < 2e-3, f"gear={name} c={c} ref={ref} got={got} rel={rel}"
            print(f"  self-test {name}: folded={stats['experts_folded']} scales={stats['scales_folded']} max_rel_err={stats['max_rel_err']:.6f} OK")
    print("PASS fold_heretic_moe_col self-test (ptq2_0, ptq1_0, bitcos1_0, double-fold guard, stripped .tshe)")


def main():
    ap = argparse.ArgumentParser(description="Pack-time fold of Heretic moe_col_scale into experts_ts.bin up_proj scales (NOT byte-identical).")
    ap.add_argument("--pack", help="Input experts_ts.bin (TFVTSPK1)")
    ap.add_argument("--heretic", help="Input Heretic .tshe v1 file with FLAG_MOE_COL_SCALE")
    ap.add_argument("--out-pack", help="Output folded experts_ts.bin")
    ap.add_argument("--out-heretic", help="Optional output .tshe with FLAG_MOE_COL_SCALE cleared")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic unit self-test")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    if not args.pack or not args.heretic or not args.out_pack:
        ap.error("--pack, --heretic, and --out-pack are required unless --self-test is given")
    print(
        "NOTE: Pack-time Heretic moe_col_scale fold is NOT byte-identical "
        "(one FP16 rounding of scale * col_scale). Keep OFF for byte-exact LOGITS_SHA runs.",
        file=sys.stderr,
    )
    stats = fold_pack(args.pack, args.heretic, args.out_pack, args.out_heretic)
    print(
        f"HERETIC_FOLD_DONE experts_folded={stats['experts_folded']} absent={stats['experts_absent']} "
        f"scales_folded={stats['scales_folded']} max_abs_err={stats['max_abs_err']:.6g} "
        f"max_rel_err={stats['max_rel_err']:.6g}"
    )


if __name__ == "__main__":
    main()
