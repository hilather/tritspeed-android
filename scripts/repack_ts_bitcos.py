#!/usr/bin/env python3
"""Lossless TFVTSPK1 pack-to-pack BITCOS transcoder (`ptq1_0` <-> `bitcos1_0`).

Converts any existing TritSpeed `TFVTSPK1` pack (such as shipping Sinkguard `experts_oneplane.bin`
or `experts_ts.bin`) into a lossless BITCOS 1-plane pack without needing the raw PyTorch training
checkpoints (`ckpt_2p_ref.pt`, `r1b_ref.pt`, `sidecars_nested_40.pt`, `plan_*.pt`).

What it transforms:
  - One-plane (`gear 3 = ptq1_0`) gate_up and down matrices -> variable-length BITCOS (`gear 5 = bitcos1_0`),
    updating header `flags |= HAS_BITCOS_FLAG (4)` and per-entry `gate_up_bytes`, `down_bytes`, `sidecar_off`.
  - Two-plane (`gear 4 = ptq2_0`) sink experts, absent (`0xFF`) entries, packed sidecars (`HAS_SIDECARS_FLAG`),
    MTP Layer 40, rotation signs (`rot_in`, `rot_mid`), codebooks (`lm9`, `lm16`), and `source_sig` are
    preserved losslessly and byte-identically (MTP Layer 40 1p experts are also BITCOS-packed).
  - With `--unpack`, performs the exact reverse transform (`bitcos1_0` -> `ptq1_0`).

Dependencies: Python 3 + NumPy only (no PyTorch required).

Usage:
  repack_ts_bitcos.py --in experts_oneplane.bin --out experts_oneplane_bitcos.bin [--meta-out meta.json] [--verify-samples 4]
  repack_ts_bitcos.py --in experts_oneplane_bitcos.bin --out roundtrip.bin --unpack --verify-all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

MAGIC = b"TFVTSPK1"
VERSION = 1
HEADER_BYTES = 4096
INDEX_ENTRY = 24

HAS_ABSENT_FLAG = 1
HAS_SIDECARS_FLAG = 2
HAS_BITCOS_FLAG = 4
KNOWN_FLAGS = HAS_ABSENT_FLAG | HAS_SIDECARS_FLAG | HAS_BITCOS_FLAG

ABSENT_GEAR = 0xFF
GEAR_TQ1_0 = 0
GEAR_LM9 = 1
GEAR_LM16 = 2
GEAR_PTQ1_0 = 3
GEAR_PTQ2_0 = 4
GEAR_BITCOS1_0 = 5

VALID_GU_RANKS = (0, 32, 64, 128)
VALID_DN_RANKS = (0, 8, 16, 32)
POW3 = np.array([1, 3, 9, 27, 81], dtype=np.uint8)


def _align(x: int, align: int) -> int:
    return (x + align - 1) // align * align


def _build_base3_luts() -> tuple[np.ndarray, np.ndarray]:
    """Exact base-3 byte LUTs matching ts_gears.zig's `((uint8)(q * pow3[n]) * 3) >> 8`."""
    pow3 = (1, 3, 9, 27, 81)
    lut5 = np.full(243, -1, dtype=np.int16)
    for q in range(256):
        digits = [(((q * p) & 0xFF) * 3) >> 8 for p in pow3]
        idx = digits[0] * 81 + digits[1] * 27 + digits[2] * 9 + digits[3] * 3 + digits[4]
        if lut5[idx] < 0:
            lut5[idx] = q
    if (lut5 < 0).any():
        raise RuntimeError("incomplete 5-trit LUT")
    lut4 = np.full(81, -1, dtype=np.int16)
    for q in range(256):
        digits = [(((q * p) & 0xFF) * 3) >> 8 for p in pow3[:4]]
        idx = digits[0] * 27 + digits[1] * 9 + digits[2] * 3 + digits[3]
        if lut4[idx] < 0:
            lut4[idx] = q
    if (lut4 < 0).any():
        raise RuntimeError("incomplete 4-trit LUT")
    return lut5.astype(np.uint8), lut4.astype(np.uint8)


LUT5, LUT4 = _build_base3_luts()


def sidecar_bytes(d_model: int, d_ff: int, gu_r: int, dn_r: int) -> int:
    if gu_r not in VALID_GU_RANKS or dn_r not in VALID_DN_RANKS:
        raise ValueError(f"invalid sidecar ranks gu_r={gu_r}, dn_r={dn_r}")
    total = 0
    if gu_r > 0:
        total += (2 * d_ff) * (gu_r // 8) + d_model * (gu_r // 8) + gu_r * 2
    if dn_r > 0:
        total += d_model * (dn_r // 2) + dn_r * (d_ff // 2) + dn_r * 4
    return total


def unpack_ptq1_digits_and_scales(raw: bytes, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """Unpack `ptq1_0` bytes -> (digits [rows, cols] uint8 in {0,1,2}, scales_u16 [rows, cols/128] <u2)."""
    if cols % 128 != 0:
        raise ValueError(f"cols={cols} not divisible by 128")
    nb_row = cols // 128
    nb = rows * nb_row
    if len(raw) != nb * 28:
        raise ValueError(f"ptq1_0 length mismatch: got {len(raw)}, want {nb * 28}")
    a = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 28)

    def _trits(qs: np.ndarray, ndig: int) -> np.ndarray:
        q = (qs[:, None, :] * POW3[None, :ndig, None]).astype(np.uint8)
        return ((q.astype(np.uint16) * 3) >> 8).astype(np.uint8)

    d0 = _trits(a[:, 0:16], 5).reshape(nb, 80)
    d1 = _trits(a[:, 16:24], 5).reshape(nb, 40)
    d2 = _trits(a[:, 24:26], 4).reshape(nb, 8)
    digits = np.concatenate([d0, d1, d2], axis=1).reshape(rows, cols)
    scales_u16 = np.ascontiguousarray(a[:, 26:28]).view("<u2").reshape(rows, nb_row)
    return digits, scales_u16


def pack_ptq1_from_digits_and_scales(digits: np.ndarray, scales_u16: np.ndarray) -> bytes:
    """Pack digits [rows, cols] uint8 in {0,1,2} + raw fp16 bits [rows, cols/128] <u2 -> `ptq1_0` bytes."""
    rows, cols = digits.shape
    nb_row = cols // 128
    nb = rows * nb_row
    d = digits.reshape(nb, 128)
    out = np.empty((nb, 28), dtype=np.uint8)

    p0 = d[:, 0:80].reshape(nb, 5, 16).astype(np.int32)
    idx0 = p0[:, 0] * 81 + p0[:, 1] * 27 + p0[:, 2] * 9 + p0[:, 3] * 3 + p0[:, 4]
    out[:, 0:16] = LUT5[idx0]

    p1 = d[:, 80:120].reshape(nb, 5, 8).astype(np.int32)
    idx1 = p1[:, 0] * 81 + p1[:, 1] * 27 + p1[:, 2] * 9 + p1[:, 3] * 3 + p1[:, 4]
    out[:, 16:24] = LUT5[idx1]

    p2 = d[:, 120:128].reshape(nb, 4, 2).astype(np.int32)
    idx2 = p2[:, 0] * 27 + p2[:, 1] * 9 + p2[:, 2] * 3 + p2[:, 3]
    out[:, 24:26] = LUT4[idx2]

    out[:, 26:28] = np.ascontiguousarray(scales_u16, dtype="<u2").view(np.uint8).reshape(nb, 2)
    return out.tobytes()


def encode_bitcos1_from_ptq1(raw: bytes, rows: int, cols: int) -> tuple[bytes, int]:
    """Losslessly transcode `ptq1_0` bytes -> (`bitcos1_0` bytes, total_nnz)."""
    digits, scales_u16 = unpack_ptq1_digits_and_scales(raw, rows, cols)
    nz_bool = digits != 1
    row_counts = nz_bool.sum(axis=1, dtype=np.uint64)
    row_offs = np.zeros(rows, dtype="<u4")
    if rows > 1:
        row_offs[1:] = np.cumsum(row_counts[:-1], dtype=np.uint64).astype("<u4")
    total_nnz = int(row_counts.sum())

    nz_bytes = np.packbits(nz_bool.reshape(-1), bitorder="little").tobytes()
    sc_flat = np.ascontiguousarray(scales_u16, dtype="<u2").reshape(-1)
    if sc_flat.size & 1:
        sc_flat = np.concatenate([sc_flat, np.zeros(1, dtype="<u2")])
    sc_bytes = sc_flat.tobytes()

    sign_words = (total_nnz >> 5) + 2
    sign_buf = bytearray(sign_words * 4)
    if total_nnz > 0:
        signs_bool = digits[nz_bool] == 2
        packed_signs = np.packbits(signs_bool, bitorder="little").tobytes()
        sign_buf[: len(packed_signs)] = packed_signs

    total_words = 1 + rows + (len(nz_bytes) // 4) + (len(sc_bytes) // 4) + sign_words
    out = struct.pack("<I", total_words) + row_offs.tobytes() + nz_bytes + sc_bytes + bytes(sign_buf)
    return out, total_nnz


def unpack_bitcos1_digits_and_scales(raw: bytes, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Validate and unpack `bitcos1_0` bytes -> (digits [rows, cols] uint8 in {0,1,2}, scales_u16, total_nnz)."""
    if len(raw) % 4 != 0 or cols % 128 != 0:
        raise ValueError("invalid bitcos1_0 alignment")
    words = np.frombuffer(raw, "<u4")
    if words.size < 3 or int(words[0]) != words.size:
        raise ValueError(f"bitcos1_0 word[0] mismatch: hdr={int(words[0]) if words.size else 0}, len={words.size}")
    nb = cols // 128
    nz_base = 1 + rows
    sc_base = nz_base + rows * nb * 4
    sc_words = (rows * nb + 1) // 2
    sign_base = sc_base + sc_words
    if words.size < sign_base + 2:
        raise ValueError("bitcos1_0 buffer truncated")

    row_offs = words[1:nz_base].astype(np.uint64)
    nz_u8 = words[nz_base:sc_base].view(np.uint8)
    nz_bits = np.unpackbits(nz_u8, bitorder="little").reshape(rows, cols).astype(bool)

    row_counts = nz_bits.sum(axis=1, dtype=np.uint64)
    want_offs = np.zeros(rows, dtype=np.uint64)
    if rows > 1:
        want_offs[1:] = np.cumsum(row_counts[:-1])
    if not np.array_equal(row_offs, want_offs):
        raise ValueError("bitcos1_0 row_sign_bit mismatch")

    total_nnz = int(row_counts.sum())
    if words.size - sign_base != (total_nnz >> 5) + 2:
        raise ValueError("bitcos1_0 sign word count mismatch")
    if int(words[-1]) != 0:
        raise ValueError("bitcos1_0 final sentinel word non-zero")
    tail_bits = total_nnz & 31
    tail_word = int(words[sign_base + (total_nnz >> 5)])
    if (tail_word != 0) if tail_bits == 0 else ((tail_word >> tail_bits) != 0):
        raise ValueError("bitcos1_0 trailing sign bits non-zero")

    digits = np.ones((rows, cols), dtype=np.uint8)
    if total_nnz > 0:
        sign_u8 = words[sign_base:].view(np.uint8)
        sign_bits = np.unpackbits(sign_u8, bitorder="little")[:total_nnz]
        digits[nz_bits] = np.where(sign_bits != 0, np.uint8(2), np.uint8(0))

    scales_u16 = words[sc_base:sign_base].view("<u2")[: rows * nb].copy().reshape(rows, nb)
    return digits, scales_u16, total_nnz


def decode_ptq1_f32(raw: bytes, rows: int, cols: int) -> np.ndarray:
    digits, scales_u16 = unpack_ptq1_digits_and_scales(raw, rows, cols)
    t = digits.astype(np.float32) - np.float32(1.0)
    sc = scales_u16.view("<f2").astype(np.float32)[:, :, None]
    return (t.reshape(rows, cols // 128, 128) * sc).reshape(rows, cols)


def decode_bitcos1_f32(raw: bytes, rows: int, cols: int) -> np.ndarray:
    digits, scales_u16, _ = unpack_bitcos1_digits_and_scales(raw, rows, cols)
    t = digits.astype(np.float32) - np.float32(1.0)
    sc = scales_u16.view("<f2").astype(np.float32)[:, :, None]
    return (t.reshape(rows, cols // 128, 128) * sc).reshape(rows, cols)


def decode_bitcos1_to_ptq1(raw: bytes, rows: int, cols: int) -> tuple[bytes, int]:
    digits, scales_u16, total_nnz = unpack_bitcos1_digits_and_scales(raw, rows, cols)
    return pack_ptq1_from_digits_and_scales(digits, scales_u16), total_nnz


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def parse_header(hdr: bytes, file_size: int) -> dict:
    if len(hdr) < HEADER_BYTES:
        raise ValueError("short header")
    magic, version, n_layers, n_experts, d_model, d_ff, align = struct.unpack_from("<8sIIIIII", hdr, 0)
    if magic != MAGIC:
        raise ValueError(f"bad magic: {magic!r}")
    if version != VERSION:
        raise ValueError(f"bad version: {version}")
    index_off, index_bytes, data_off, file_bytes = struct.unpack_from("<QQQQ", hdr, 32)
    if file_bytes != file_size:
        raise ValueError(f"header file_bytes={file_bytes} != actual {file_size}")
    if align == 0 or (align % 4096) != 0:
        raise ValueError(f"bad alignment: {align}")
    if index_bytes != n_layers * n_experts * INDEX_ENTRY:
        raise ValueError("index_bytes mismatch")
    rot_in_dim, rot_mid_dim, rot_in_off, rot_mid_off = struct.unpack_from("<IIQQ", hdr, 164)
    source_sig = hdr[188:220]
    flags, kept_entries = struct.unpack_from("<II", hdr, 220)
    if flags & ~KNOWN_FLAGS:
        raise ValueError(f"unknown flags: {flags:#x}")
    return {
        "n_layers": n_layers,
        "n_experts": n_experts,
        "d_model": d_model,
        "d_ff": d_ff,
        "align": align,
        "index_off": index_off,
        "index_bytes": index_bytes,
        "data_off": data_off,
        "file_bytes": file_bytes,
        "rot_in_dim": rot_in_dim,
        "rot_mid_dim": rot_mid_dim,
        "rot_in_off": rot_in_off,
        "rot_mid_off": rot_mid_off,
        "source_sig": source_sig,
        "flags": flags,
        "kept_entries": kept_entries,
    }


def repack_pack(
    in_path: Path,
    out_path: Path,
    meta_out: Path | None = None,
    unpack: bool = False,
    verify_samples: int = 4,
    verify_all: bool = False,
    skip_sha256: bool = False,
) -> dict:
    t0 = time.time()
    in_size = in_path.stat().st_size
    with open(in_path, "rb") as fin:
        in_hdr = fin.read(HEADER_BYTES)
        h = parse_header(in_hdr, in_size)
        n_layers = h["n_layers"]
        n_experts = h["n_experts"]
        d_model = h["d_model"]
        d_ff = h["d_ff"]
        align = h["align"]
        data_off = h["data_off"]
        has_sidecars = (h["flags"] & HAS_SIDECARS_FLAG) != 0

        fin.seek(0)
        prefix_bytes = fin.read(data_off)
        in_index = prefix_bytes[h["index_off"] : h["index_off"] + h["index_bytes"]]

        total_entries = n_layers * n_experts
        out_index = bytearray(h["index_bytes"])

        counts = {
            "total": total_entries,
            "absent": 0,
            "converted_1p": 0,
            "converted_1p_with_sidecar": 0,
            "converted_1p_mtp": 0,
            "kept_2p": 0,
            "kept_other": 0,
            "verified_experts": 0,
        }
        in_1p_payload_sum = 0
        out_1p_payload_sum = 0
        in_1p_aligned_sum = 0
        out_1p_aligned_sum = 0
        out_1p_aligned_min = None
        out_1p_aligned_max = 0
        total_1p_weights = 0
        total_1p_nnz = 0
        per_layer_saved_bytes: list[int] = [0] * n_layers

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = Path(str(out_path) + ".tmp")

        src_gear = GEAR_BITCOS1_0 if unpack else GEAR_PTQ1_0
        dst_gear = GEAR_PTQ1_0 if unpack else GEAR_BITCOS1_0

        with open(tmp_path, "wb") as fout:
            fout.write(b"\0" * data_off)
            out_off = data_off

            for li in range(n_layers):
                layer_conv_indices: list[int] = []
                for e in range(n_experts):
                    idx = li * n_experts + e
                    off_i, gl, dl, gg, dg, gr, dr, sco = struct.unpack_from("<QIIBBBBI", in_index, idx * INDEX_ENTRY)
                    if gg == ABSENT_GEAR and dg == ABSENT_GEAR:
                        struct.pack_into("<QIIBB6x", out_index, idx * INDEX_ENTRY, 0, 0, 0, ABSENT_GEAR, ABSENT_GEAR)
                        counts["absent"] += 1
                        continue
                    sc_b = sidecar_bytes(d_model, d_ff, gr, dr) if has_sidecars else 0
                    rec_in_len = (sco + sc_b) if sc_b > 0 else (gl + dl)
                    rec_in_aligned = _align(rec_in_len, align)
                    fin.seek(off_i)
                    rec_raw = fin.read(rec_in_len)
                    if len(rec_raw) != rec_in_len:
                        raise IOError(f"short read at L{li}.e{e}")
                    gu_in = rec_raw[:gl]
                    dn_in = rec_raw[gl : gl + dl]
                    sc_raw = rec_raw[sco : sco + sc_b] if sc_b > 0 else b""

                    if gg == src_gear and dg == src_gear:
                        if unpack:
                            gu_out, nnz_gu = decode_bitcos1_to_ptq1(gu_in, 2 * d_ff, d_model)
                            dn_out, nnz_dn = decode_bitcos1_to_ptq1(dn_in, d_model, d_ff)
                        else:
                            gu_out, nnz_gu = encode_bitcos1_from_ptq1(gu_in, 2 * d_ff, d_model)
                            dn_out, nnz_dn = encode_bitcos1_from_ptq1(dn_in, d_model, d_ff)

                        total_1p_nnz += nnz_gu + nnz_dn
                        total_1p_weights += (2 * d_ff * d_model) + (d_model * d_ff)
                        counts["converted_1p"] += 1
                        if sc_b > 0:
                            counts["converted_1p_with_sidecar"] += 1
                        if li == 40:
                            counts["converted_1p_mtp"] += 1
                        layer_conv_indices.append(e)

                        # Determine whether to bit-exact verify this expert right now.
                        do_verify = verify_all or (len(layer_conv_indices) <= verify_samples)
                        if do_verify:
                            if unpack:
                                ref_gu = decode_bitcos1_f32(gu_in, 2 * d_ff, d_model)
                                got_gu = decode_ptq1_f32(gu_out, 2 * d_ff, d_model)
                                ref_dn = decode_bitcos1_f32(dn_in, d_model, d_ff)
                                got_dn = decode_ptq1_f32(dn_out, d_model, d_ff)
                            else:
                                ref_gu = decode_ptq1_f32(gu_in, 2 * d_ff, d_model)
                                got_gu = decode_bitcos1_f32(gu_out, 2 * d_ff, d_model)
                                ref_dn = decode_ptq1_f32(dn_in, d_model, d_ff)
                                got_dn = decode_bitcos1_f32(dn_out, d_model, d_ff)
                            if not np.array_equal(ref_gu.view(np.uint32), got_gu.view(np.uint32)):
                                raise RuntimeError(f"BIT MISMATCH gate_up at L{li}.e{e}")
                            if not np.array_equal(ref_dn.view(np.uint32), got_dn.view(np.uint32)):
                                raise RuntimeError(f"BIT MISMATCH down at L{li}.e{e}")
                            counts["verified_experts"] += 1

                        out_gg = dst_gear
                        out_dg = dst_gear
                        out_sco = (len(gu_out) + len(dn_out)) if sc_b > 0 else 0
                        rec_out_len = len(gu_out) + len(dn_out) + len(sc_raw)
                        rec_out_aligned = _align(rec_out_len, align)
                        in_1p_payload_sum += rec_in_len
                        out_1p_payload_sum += rec_out_len
                        in_1p_aligned_sum += rec_in_aligned
                        out_1p_aligned_sum += rec_out_aligned
                        out_1p_aligned_min = rec_out_aligned if out_1p_aligned_min is None else min(out_1p_aligned_min, rec_out_aligned)
                        out_1p_aligned_max = max(out_1p_aligned_max, rec_out_aligned)
                        per_layer_saved_bytes[li] += rec_in_aligned - rec_out_aligned
                    else:
                        if gg == GEAR_PTQ2_0 and dg == GEAR_PTQ2_0:
                            counts["kept_2p"] += 1
                        else:
                            counts["kept_other"] += 1
                        gu_out = gu_in
                        dn_out = dn_in
                        out_gg = gg
                        out_dg = dg
                        out_sco = sco
                        rec_out_len = rec_in_len
                        rec_out_aligned = rec_in_aligned

                    struct.pack_into(
                        "<QIIBBBBI",
                        out_index,
                        idx * INDEX_ENTRY,
                        out_off,
                        len(gu_out),
                        len(dn_out),
                        out_gg,
                        out_dg,
                        gr,
                        dr,
                        out_sco,
                    )
                    fout.write(gu_out)
                    fout.write(dn_out)
                    if sc_raw:
                        # Preserve any alignment gap before sidecar if kept verbatim.
                        gap = out_sco - (len(gu_out) + len(dn_out))
                        if gap > 0:
                            fout.write(b"\0" * gap)
                        fout.write(sc_raw)
                    pad = rec_out_aligned - rec_out_len
                    if pad > 0:
                        fout.write(b"\0" * pad)
                    out_off += rec_out_aligned

                if li % 10 == 0 or li == n_layers - 1:
                    print(
                        f"  [repack_ts_bitcos] layer {li:2d}/{n_layers - 1} "
                        f"conv={counts['converted_1p']} 2p={counts['kept_2p']} "
                        f"({time.time() - t0:.1f}s)"
                    )

            out_file_bytes = out_off
            if fout.tell() != out_file_bytes:
                raise RuntimeError(f"size mismatch {fout.tell()} != {out_file_bytes}")

            if counts["converted_1p"] == 0:
                raise RuntimeError(
                    f"no {'bitcos1_0' if unpack else 'ptq1_0'} 1-plane records found in {in_path}"
                )

            out_flags = (h["flags"] & ~HAS_BITCOS_FLAG) if unpack else (h["flags"] | HAS_BITCOS_FLAG)
            out_prefix = bytearray(prefix_bytes)
            struct.pack_into("<Q", out_prefix, 56, out_file_bytes)
            struct.pack_into("<I", out_prefix, 220, out_flags)
            out_prefix[h["index_off"] : h["index_off"] + h["index_bytes"]] = out_index

            fout.seek(0)
            fout.write(out_prefix)
            fout.flush()
            os.fsync(fout.fileno())

    os.replace(tmp_path, out_path)

    saved_bytes = in_size - out_file_bytes
    zero_rate = (1.0 - (total_1p_nnz / total_1p_weights)) if total_1p_weights > 0 else 0.0
    elapsed = time.time() - t0
    meta = {
        "mode": "unpack_to_ptq1" if unpack else "pack_to_bitcos1",
        "in_path": str(in_path),
        "out_path": str(out_path),
        "in_bytes": in_size,
        "out_bytes": out_file_bytes,
        "saved_bytes": saved_bytes,
        "saved_mib": round(saved_bytes / (1024 * 1024), 4),
        "in_mib": round(in_size / (1024 * 1024), 4),
        "out_mib": round(out_file_bytes / (1024 * 1024), 4),
        "in_1p_payload_bytes": in_1p_payload_sum,
        "out_1p_payload_bytes": out_1p_payload_sum,
        "saved_1p_payload_bytes": in_1p_payload_sum - out_1p_payload_sum,
        "saved_1p_payload_mib": round((in_1p_payload_sum - out_1p_payload_sum) / (1024 * 1024), 4),
        "in_1p_aligned_bytes": in_1p_aligned_sum,
        "out_1p_aligned_bytes": out_1p_aligned_sum,
        "out_1p_aligned_min_kb": (out_1p_aligned_min // 1024) if out_1p_aligned_min is not None else 0,
        "out_1p_aligned_max_kb": out_1p_aligned_max // 1024,
        "out_1p_aligned_avg_kb": round((out_1p_aligned_sum / counts["converted_1p"]) / 1024.0, 2) if counts["converted_1p"] else 0.0,
        "measured_zero_rate": round(zero_rate, 6),
        "theoretical_bitcos_bpw": round(2.0 - zero_rate, 6),
        "counts": counts,
        "in_flags": h["flags"],
        "out_flags": out_flags,
        "n_layers": n_layers,
        "n_experts": n_experts,
        "d_model": d_model,
        "d_ff": d_ff,
        "elapsed_s": round(elapsed, 2),
        "per_layer_saved_bytes": per_layer_saved_bytes,
    }
    if not skip_sha256:
        meta["in_sha256"] = sha256_file(in_path)
        meta["out_sha256"] = sha256_file(out_path)

    if meta_out is not None:
        meta_out.parent.mkdir(parents=True, exist_ok=True)
        with open(meta_out, "w", encoding="utf-8") as mf:
            json.dump(meta, mf, indent=2)
            mf.write("\n")

    print(
        f"[repack_ts_bitcos] DONE ({meta['mode']}) in {elapsed:.1f}s: "
        f"{in_size:,} B -> {out_file_bytes:,} B "
        f"(saved {saved_bytes:+,} B = {meta['saved_mib']:+.2f} MiB, "
        f"z={zero_rate * 100:.3f}%, verified={counts['verified_experts']} experts, 0 bit diffs)"
    )
    return meta


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="in_path", type=Path, required=True, help="Input TFVTSPK1 pack")
    ap.add_argument("--out", dest="out_path", type=Path, required=True, help="Output TFVTSPK1 pack")
    ap.add_argument("--meta-out", type=Path, help="Optional JSON summary output (default: <out>.json)")
    ap.add_argument("--unpack", action="store_true", help="Reverse: transcode bitcos1_0 -> ptq1_0")
    ap.add_argument("--verify-samples", type=int, default=4, help="Converted experts per layer to bit-exact verify (default 4)")
    ap.add_argument("--verify-all", action="store_true", help="Bit-exact verify every converted expert across all layers")
    ap.add_argument("--skip-sha256", action="store_true", help="Skip full-file SHA-256 hashing for faster tests")
    args = ap.parse_args(argv[1:])

    if not args.in_path.is_file():
        ap.error(f"input pack not found: {args.in_path}")
    if args.in_path.resolve() == args.out_path.resolve():
        ap.error("--out must be a different path from --in (refusing to overwrite input pack in place)")
    meta_out = args.meta_out if args.meta_out is not None else args.out_path.with_suffix(".json")
    repack_pack(
        in_path=args.in_path,
        out_path=args.out_path,
        meta_out=meta_out,
        unpack=args.unpack,
        verify_samples=max(0, args.verify_samples),
        verify_all=args.verify_all,
        skip_sha256=args.skip_sha256,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
