#!/usr/bin/env python3
"""Build a sinkguard `experts_ts.bin` (with HAS_ABSENT + HAS_SIDECARS) for the TritSpeed phone engine.

Reads:
  - plan_*.pt            (keep, is_2p, gu_r, dn_r)
  - ckpt_2p_ref.pt       (layers[L].packed_p1/p2, scales_p1/p2)
  - r1b_ref.pt           (layers[L].scales_p1_refit for one-plane experts)
  - sidecars_nested_40.pt (layers[L].gu_U_bits, gu_V_bits, gu_a, dn_B_nibs, dn_A_nibs, dn_a)

Writes:
  - <out> (atomic via <out>.tmp): `TFVTSPK1` v1 pack with:
      flags = HAS_ABSENT (1) | HAS_SIDECARS (2)
      kept_entries = total kept experts across all 41 layers
      rot_in_dim = 128, rot_mid_dim = 128 (all +1 signs -> plain Sylvester H128 / sqrt(128))
      24-byte index entries:
        absent:  off=0, gu=0, dn=0, gu_gear=0xFF, dn_gear=0xFF, bytes 18..24 = 0
        present: off, gu_bytes, dn_bytes, gu_gear (3=ptq1_0, 4=ptq2_0), dn_gear,
                 u8 gu_rank, u8 dn_rank, u32 sidecar_off
      record layout (4096-byte aligned and zero-padded to 4096 bytes):
        gate_up blocks (2*d_ff rows, gate then up)
        down blocks (d_model rows)
        sidecar at sidecar_off (= gate_up_bytes + down_bytes when gu_rank > 0 or dn_rank > 0):
          if gu_rank > 0: U [2*d_ff, gu_rank/8] u8, V [d_model, gu_rank/8] u8, a [gu_rank] bf16
          if dn_rank > 0: B [d_model, dn_rank/2] u8, A [dn_rank, d_ff/2] u8, ad [dn_rank] f32
  - <meta-out> (default: <out_stem>.json next to <out>):
      SHA-256 of every input file and of the pack, kept counts per layer, total bytes,
      and per-layer decode verification against `assemble_layer_bf16` (max abs diff == 0.0).

Usage:
  build_sinkguard_pack.py --drop-dir <dir> --out <experts_ts.bin> [--meta-out <json>] [--samples 4]
  build_sinkguard_pack.py --self-test <empty-dir>   # pure-NumPy synthetic pack + expected_rot.f32 for ts_sidecar.zig
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

MAGIC = b"TFVTSPK1"
VERSION = 1
HEADER_BYTES = 4096
ALIGN = 4096
INDEX_ENTRY = 24

HAS_ABSENT_FLAG = 1
HAS_SIDECARS_FLAG = 2
HAS_BITCOS_FLAG = 4
ABSENT_GEAR = 0xFF
GEAR_PTQ1_0 = 3
GEAR_PTQ2_0 = 4
GEAR_BITCOS1_0 = 5

VALID_GU_RANKS = (0, 32, 64, 128)
VALID_DN_RANKS = (0, 8, 16, 32)

LM9_DEFAULT = np.array(
    [-2.2515, -1.4738, -0.9171, -0.4424, 0.0, 0.4424, 0.9171, 1.4738, 2.2515], dtype=np.float32
)
LM16_DEFAULT = np.array(
    [
        -2.7326, -2.0690, -1.6180, -1.2562, -0.9424, -0.6568, -0.3881, -0.1284,
        0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6180, 2.0690, 2.7326,
    ],
    dtype=np.float32,
)


def _align(x: int) -> int:
    return (x + ALIGN - 1) // ALIGN * ALIGN


def _build_base3_luts() -> tuple[np.ndarray, np.ndarray]:
    """Build exact byte lookup tables matching ts_gears.zig's `((uint8)(q * pow3[n]) * 3) >> 8` decoder."""
    pow3 = (1, 3, 9, 27, 81)
    lut5 = np.full(243, -1, dtype=np.int16)
    for q in range(256):
        digits = [(((q * p) & 0xFF) * 3) >> 8 for p in pow3]
        idx = digits[0] * 81 + digits[1] * 27 + digits[2] * 9 + digits[3] * 3 + digits[4]
        if lut5[idx] < 0:
            lut5[idx] = q
    if (lut5 < 0).any():
        raise RuntimeError("base-3 5-trit LUT incomplete")
    lut5_u8 = lut5.astype(np.uint8)
    # Verify all 243 states decode bit-exact
    for idx in range(243):
        q = int(lut5_u8[idx])
        want = [idx // 81, (idx // 27) % 3, (idx // 9) % 3, (idx // 3) % 3, idx % 3]
        got = [(((q * p) & 0xFF) * 3) >> 8 for p in pow3]
        assert got == want, f"LUT5 mismatch at {idx}: got {got}, want {want}"

    lut4 = np.full(81, -1, dtype=np.int16)
    for q in range(256):
        digits = [(((q * p) & 0xFF) * 3) >> 8 for p in pow3[:4]]
        idx = digits[0] * 27 + digits[1] * 9 + digits[2] * 3 + digits[3]
        if lut4[idx] < 0:
            lut4[idx] = q
    if (lut4 < 0).any():
        raise RuntimeError("base-3 4-trit LUT incomplete")
    lut4_u8 = lut4.astype(np.uint8)
    for idx in range(81):
        q = int(lut4_u8[idx])
        want = [idx // 27, (idx // 9) % 3, (idx // 3) % 3, idx % 3]
        got = [(((q * p) & 0xFF) * 3) >> 8 for p in pow3[:4]]
        assert got == want, f"LUT4 mismatch at {idx}: got {got}, want {want}"
    return lut5_u8, lut4_u8


LUT5, LUT4 = _build_base3_luts()


def _build_2bit_digit_lut() -> np.ndarray:
    """Map packed 2-bit byte -> 4 base-3 digits in {0, 1, 2} matching assemble_plan_layer.py."""
    vals = np.arange(256, dtype=np.int32)
    # assemble_plan_layer: (((vals >> s) & 3) - 1).clamp(-1, 1) -> add 1 -> {0, 1, 2}
    cols = [np.clip(((vals >> s) & 3) - 1, -1, 1) + 1 for s in (0, 2, 4, 6)]
    return np.stack(cols, axis=-1).astype(np.uint8)


LUT2B_DIGITS = _build_2bit_digit_lut()


def encode_ptq1_blocks(packed_2b: np.ndarray, scales_f16: np.ndarray) -> np.ndarray:
    """Encode 2-bit packed ternary plane [rows, width/4] u8 + scales [rows, width/128] f16 -> [nb, 28] u8."""
    assert packed_2b.dtype == np.uint8 and packed_2b.ndim == 2
    rows, w_bytes = packed_2b.shape
    width = w_bytes * 4
    assert width % 128 == 0
    nb_row = width // 128
    assert scales_f16.shape == (rows, nb_row)

    digits = LUT2B_DIGITS[packed_2b].reshape(rows * nb_row, 128)
    nb = digits.shape[0]
    out = np.empty((nb, 28), dtype=np.uint8)

    p0 = digits[:, 0:80].reshape(nb, 5, 16)
    idx0 = (
        p0[:, 0].astype(np.int32) * 81
        + p0[:, 1].astype(np.int32) * 27
        + p0[:, 2].astype(np.int32) * 9
        + p0[:, 3].astype(np.int32) * 3
        + p0[:, 4].astype(np.int32)
    )
    out[:, 0:16] = LUT5[idx0]

    p1 = digits[:, 80:120].reshape(nb, 5, 8)
    idx1 = (
        p1[:, 0].astype(np.int32) * 81
        + p1[:, 1].astype(np.int32) * 27
        + p1[:, 2].astype(np.int32) * 9
        + p1[:, 3].astype(np.int32) * 3
        + p1[:, 4].astype(np.int32)
    )
    out[:, 16:24] = LUT5[idx1]

    p2 = digits[:, 120:128].reshape(nb, 4, 2)
    idx2 = (
        p2[:, 0].astype(np.int32) * 27
        + p2[:, 1].astype(np.int32) * 9
        + p2[:, 2].astype(np.int32) * 3
        + p2[:, 3].astype(np.int32)
    )
    out[:, 24:26] = LUT4[idx2]

    sc_le = np.ascontiguousarray(scales_f16, dtype="<f2").view(np.uint8).reshape(nb, 2)
    out[:, 26:28] = sc_le
    return out


def encode_ptq2_blocks(
    p1_2b: np.ndarray, s1_f16: np.ndarray, p2_2b: np.ndarray, s2_f16: np.ndarray
) -> np.ndarray:
    """Encode two ternary planes into interleaved [nb, 56] u8 `ptq2_0` blocks."""
    b1 = encode_ptq1_blocks(p1_2b, s1_f16)
    b2 = encode_ptq1_blocks(p2_2b, s2_f16)
    return np.concatenate([b1, b2], axis=1)


def decode_ptq_plane(a: np.ndarray) -> np.ndarray:
    """Decode [nb, 28] u8 -> float32 [nb, 128] (matches ts_gears.zig & ts_pack.py)."""
    nb = a.shape[0]
    d = np.frombuffer(a[:, 26:28].tobytes(), "<f2").astype(np.float32)[:, None]
    pow3 = np.array([1, 3, 9, 27, 81], np.uint8)

    def trits(qs: np.ndarray, ndig: int) -> np.ndarray:
        q = (qs[:, None, :] * pow3[None, :ndig, None]).astype(np.uint8)
        return (((q.astype(np.uint16) * 3) >> 8).astype(np.int16) - 1).astype(np.float32)

    t = np.concatenate(
        [
            trits(a[:, 0:16], 5).reshape(nb, 80),
            trits(a[:, 16:24], 5).reshape(nb, 40),
            trits(a[:, 24:26], 4).reshape(nb, 8),
        ],
        axis=1,
    )
    return t * d


def decode_ptq_bytes(raw: bytes, two_plane: bool, rows: int, width: int) -> np.ndarray:
    bs = 56 if two_plane else 28
    a = np.frombuffer(raw, np.uint8).reshape(-1, bs)
    if two_plane:
        out = decode_ptq_plane(a[:, :28]) + decode_ptq_plane(a[:, 28:])
    else:
        out = decode_ptq_plane(a)
    return out.reshape(rows, width)


def encode_bitcos1_matrix(packed_2b: np.ndarray, scales_f16: np.ndarray) -> bytes:
    """Losslessly encode 2-bit packed ternary plane [rows, width/4] u8 + scales [rows, width/128] f16 -> bitcos1_0 bytes."""
    assert packed_2b.dtype == np.uint8 and packed_2b.ndim == 2
    rows, w_bytes = packed_2b.shape
    width = w_bytes * 4
    assert width % 128 == 0
    nb_row = width // 128
    assert scales_f16.shape == (rows, nb_row)

    digits = LUT2B_DIGITS[packed_2b].reshape(rows, width)  # 0 => -1, 1 => 0, 2 => +1
    nz_bool = digits != 1
    row_counts = nz_bool.sum(axis=1, dtype=np.uint64)
    row_offs = np.zeros(rows, dtype="<u4")
    if rows > 1:
        row_offs[1:] = np.cumsum(row_counts[:-1], dtype=np.uint64).astype("<u4")
    total_nnz = int(row_counts.sum())

    nz_bytes = np.packbits(nz_bool.reshape(-1), bitorder="little").tobytes()
    sc_u16 = np.ascontiguousarray(scales_f16, dtype="<f2").view("<u2").reshape(-1)
    if sc_u16.size & 1:
        sc_u16 = np.concatenate([sc_u16, np.zeros(1, dtype="<u2")])
    sc_bytes = sc_u16.tobytes()

    sign_words = (total_nnz >> 5) + 2
    sign_buf = bytearray(sign_words * 4)
    if total_nnz > 0:
        signs_bool = digits[nz_bool] == 2
        packed_signs = np.packbits(signs_bool, bitorder="little").tobytes()
        sign_buf[: len(packed_signs)] = packed_signs

    total_words = 1 + rows + (len(nz_bytes) // 4) + (len(sc_bytes) // 4) + sign_words
    return struct.pack("<I", total_words) + row_offs.tobytes() + nz_bytes + sc_bytes + bytes(sign_buf)


def decode_bitcos1_matrix(raw: bytes, rows: int, width: int) -> np.ndarray:
    """Decode `bitcos1_0` bytes -> float32 [rows, width] (bit-exact with decode_ptq_plane)."""
    assert len(raw) % 4 == 0 and width % 128 == 0
    words = np.frombuffer(raw, "<u4")
    assert int(words[0]) == words.size
    nb = width // 128
    nz_base = 1 + rows
    sc_base = nz_base + rows * nb * 4
    sc_words = (rows * nb + 1) // 2
    sign_base = sc_base + sc_words

    row_offs = words[1:nz_base].astype(np.uint64)
    nz_u8 = words[nz_base:sc_base].view(np.uint8)
    nz_bits = np.unpackbits(nz_u8, bitorder="little").reshape(rows, width).astype(bool)

    row_counts = nz_bits.sum(axis=1, dtype=np.uint64)
    want_offs = np.zeros(rows, dtype=np.uint64)
    if rows > 1:
        want_offs[1:] = np.cumsum(row_counts[:-1])
    assert np.array_equal(row_offs, want_offs), "BITCOS row_sign_bit mismatch"

    total_nnz = int(row_counts.sum())
    assert words.size - sign_base == (total_nnz >> 5) + 2
    assert int(words[-1]) == 0
    tail_bits = total_nnz & 31
    tail_word = int(words[sign_base + (total_nnz >> 5)])
    assert (tail_word == 0) if tail_bits == 0 else ((tail_word >> tail_bits) == 0), "BITCOS non-zero trailing sign bits"

    t = np.zeros((rows, width), dtype=np.float32)
    if total_nnz > 0:
        sign_u8 = words[sign_base:].view(np.uint8)
        sign_bits = np.unpackbits(sign_u8, bitorder="little")[:total_nnz]
        t[nz_bits] = np.where(sign_bits != 0, np.float32(1.0), np.float32(-1.0))

    sc_f32 = words[sc_base:sign_base].view("<f2")[: rows * nb].astype(np.float32).reshape(rows, nb, 1)
    return (t.reshape(rows, nb, 128) * sc_f32).reshape(rows, width)


def decode_matrix_bytes(raw: bytes, gear: int, rows: int, width: int) -> np.ndarray:
    if gear == GEAR_BITCOS1_0:
        return decode_bitcos1_matrix(raw, rows, width)
    return decode_ptq_bytes(raw, gear == GEAR_PTQ2_0, rows, width)


def sidecar_bytes(d_model: int, d_ff: int, gu_r: int, dn_r: int) -> int:
    if gu_r not in VALID_GU_RANKS or dn_r not in VALID_DN_RANKS:
        raise ValueError(f"invalid ranks gu_r={gu_r}, dn_r={dn_r}")
    total = 0
    if gu_r > 0:
        total += (2 * d_ff) * (gu_r // 8) + d_model * (gu_r // 8) + gu_r * 2
    if dn_r > 0:
        total += d_model * (dn_r // 2) + dn_r * (d_ff // 2) + dn_r * 4
    return total


def unpack_pm1_np(packed: np.ndarray) -> np.ndarray:
    shifts = np.arange(8, dtype=np.uint8)
    bits = (packed[..., None] >> shifts) & 1
    return bits.reshape(*packed.shape[:-1], packed.shape[-1] * 8).astype(np.float32) * 2.0 - 1.0


def unpack_int4_sym_np(packed: np.ndarray) -> np.ndarray:
    lo = (packed & 0x0F).astype(np.int16) - 8
    hi = ((packed >> 4) & 0x0F).astype(np.int16) - 8
    return np.stack([lo, hi], axis=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2).astype(np.float32)


def decode_sidecar_np(
    sc_raw: bytes, d_model: int, d_ff: int, gu_r: int, dn_r: int
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Decode packed sidecar bytes -> (delta_gu [2*d_ff, d_model] f32, delta_dn [d_model, d_ff] f32)."""
    pos = 0
    d_gu = None
    d_dn = None
    if gu_r > 0:
        u_len = (2 * d_ff) * (gu_r // 8)
        v_len = d_model * (gu_r // 8)
        a_len = gu_r * 2
        U = unpack_pm1_np(np.frombuffer(sc_raw[pos : pos + u_len], np.uint8).reshape(2 * d_ff, gu_r // 8))
        pos += u_len
        V = unpack_pm1_np(np.frombuffer(sc_raw[pos : pos + v_len], np.uint8).reshape(d_model, gu_r // 8))
        pos += v_len
        a_u16 = np.frombuffer(sc_raw[pos : pos + a_len], "<u2")
        pos += a_len
        a_f32 = (a_u16.astype(np.uint32) << 16).view("<f4")
        d_gu = (U * a_f32[None, :]) @ V.T
    if dn_r > 0:
        b_len = d_model * (dn_r // 2)
        a_len = dn_r * (d_ff // 2)
        ad_len = dn_r * 4
        B = unpack_int4_sym_np(np.frombuffer(sc_raw[pos : pos + b_len], np.uint8).reshape(d_model, dn_r // 2))
        pos += b_len
        A = unpack_int4_sym_np(np.frombuffer(sc_raw[pos : pos + a_len], np.uint8).reshape(dn_r, d_ff // 2))
        pos += a_len
        ad = np.frombuffer(sc_raw[pos : pos + ad_len], "<f4")
        pos += ad_len
        d_dn = (B * ad[None, :]) @ A
    assert pos == len(sc_raw)
    return d_gu, d_dn


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_header(
    n_layers: int,
    n_experts: int,
    d_model: int,
    d_ff: int,
    index_off: int,
    index_bytes: int,
    data_off: int,
    file_bytes: int,
    rot_in_dim: int,
    rot_mid_dim: int,
    rot_in_off: int,
    rot_mid_off: int,
    source_sig: bytes,
    flags: int,
    kept_entries: int,
) -> bytearray:
    hdr = bytearray(HEADER_BYTES)
    struct.pack_into("<8sIIIIII", hdr, 0, MAGIC, VERSION, n_layers, n_experts, d_model, d_ff, ALIGN)
    struct.pack_into("<QQQQ", hdr, 32, index_off, index_bytes, data_off, file_bytes)
    struct.pack_into("<9f", hdr, 64, *LM9_DEFAULT.tolist())
    struct.pack_into("<16f", hdr, 100, *LM16_DEFAULT.tolist())
    struct.pack_into("<IIQQ", hdr, 164, rot_in_dim, rot_mid_dim, rot_in_off, rot_mid_off)
    assert len(source_sig) == 32
    hdr[188:220] = source_sig
    struct.pack_into("<II", hdr, 220, flags, kept_entries)
    return hdr


def _load_scale_cb8_module():
    cb8_path = Path(__file__).resolve().parent / "scale_cb8.py"
    spec = importlib.util.spec_from_file_location("scale_cb8", str(cb8_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {cb8_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def self_test(out_dir: str, bitcos: bool = False, scale_cb8: bool = False) -> None:
    """Pure-NumPy synthetic pack test: writes experts_ts.bin + expected_rot.f32 for ts_sidecar.zig."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    if any(d.iterdir()):
        raise SystemExit(f"REFUSE: {d} is not empty")

    if scale_cb8:
        import tempfile
        cb8 = _load_scale_cb8_module()

        with tempfile.TemporaryDirectory() as td:
            src_dir = Path(td) / "src"
            self_test(str(src_dir), bitcos=bitcos, scale_cb8=False)
            pack_path = d / "experts_ts.bin"
            ref_path = d / "ref_fp16.bin"
            cb8.transcode_pack(
                in_pack=src_dir / "experts_ts.bin",
                out_pack=pack_path,
                out_ref_pack=ref_path,
                use_bitcos=bitcos,
                verify_samples=6,
            )
        # Recompute expected_rot.f32 directly from the CB8 pack so ts_sidecar.zig verifies bit-exact decode.
        with open(pack_path, "rb") as f:
            meta = cb8.parse_pack_header(f.read(HEADER_BYTES))
            f.seek(meta["index_off"])
            entries = cb8.parse_pack_index(f.read(meta["index_bytes"]), meta["n_layers"] * meta["n_experts"])
            f.seek(meta["scale_cb_off"])
            cbs = np.frombuffer(
                f.read(meta["n_layers"] * cb8.SCALE_CB_PLANES * cb8.SCALE_CB_ENTRIES * 2), dtype="<f2"
            ).reshape(meta["n_layers"], cb8.SCALE_CB_PLANES, cb8.SCALE_CB_ENTRIES)
            d_model, d_ff = meta["d_model"], meta["d_ff"]
            expected_parts: list[bytes] = []
            for li in range(meta["n_layers"]):
                for e in range(meta["n_experts"]):
                    ent = entries[li * meta["n_experts"] + e]
                    if ent["absent"]:
                        continue
                    f.seek(ent["off"])
                    gu_raw = f.read(ent["gu_bytes"])
                    dn_raw = f.read(ent["dn_bytes"])
                    gu_f = cb8.decode_matrix_any(gu_raw, ent["gu_gear"], 2 * d_ff, d_model, cbs[li, 0], cbs[li, 1])
                    dn_f = cb8.decode_matrix_any(dn_raw, ent["dn_gear"], d_model, d_ff, cbs[li, 0], cbs[li, 1])
                    sc_b = sidecar_bytes(d_model, d_ff, ent["gu_rank"], ent["dn_rank"])
                    if sc_b > 0:
                        f.seek(ent["off"] + ent["sc_off"])
                        d_gu, d_dn = decode_sidecar_np(f.read(sc_b), d_model, d_ff, ent["gu_rank"], ent["dn_rank"])
                        if d_gu is not None:
                            gu_f = gu_f + d_gu
                        if d_dn is not None:
                            dn_f = dn_f + d_dn
                    expected_parts.append(np.ascontiguousarray(gu_f, dtype="<f4").tobytes())
                    expected_parts.append(np.ascontiguousarray(dn_f, dtype="<f4").tobytes())
        with open(d / "expected_rot.f32", "wb") as f:
            for p in expected_parts:
                f.write(p)
        mode = "BITCOS+CB8" if bitcos else "PTQ+CB8"
        print(f"[build_sinkguard_pack] SELF-TEST ({mode}) OK: {pack_path} ({meta['file_bytes']} bytes, kept={meta['kept_entries']})")
        return

    rng = np.random.default_rng(20261222)
    n_layers, n_exp, d_model, d_ff = 2, 6, 256, 256
    # Mix of absent, 2-plane (no sidecar), 1-plane (no sidecar), and all sidecar rank tiers (32/8, 64/16, 128/32).
    specs = [
        # Layer 0
        ("absent", 0, 0),
        ("2p", 0, 0),
        ("1p", 32, 8),
        ("1p", 64, 16),
        ("1p", 128, 32),
        ("1p", 64, 0),
        # Layer 1
        ("1p", 0, 16),
        ("1p", 0, 0),
        ("absent", 0, 0),
        ("2p", 0, 0),
        ("1p", 64, 16),
        ("1p", 32, 32),
    ]
    kept = sum(1 for kind, _, _ in specs if kind != "absent")
    index_off = HEADER_BYTES
    index_bytes = len(specs) * INDEX_ENTRY
    rin_off = index_off + index_bytes
    rmid_off = rin_off + 128
    data_off = _align(rmid_off + 128)

    gu_1p_bytes = (2 * d_ff) * (d_model // 128) * 28
    dn_1p_bytes = d_model * (d_ff // 128) * 28
    gu_2p_bytes = gu_1p_bytes * 2
    dn_2p_bytes = dn_1p_bytes * 2

    index = bytearray()
    records: list[bytes] = []
    expected_parts: list[bytes] = []
    off = data_off

    for kind, gu_r, dn_r in specs:
        if kind == "absent":
            index += struct.pack("<QIIBB6x", 0, 0, 0, ABSENT_GEAR, ABSENT_GEAR)
            continue
        two = kind == "2p"
        p1_gu = rng.integers(0, 256, (2 * d_ff, d_model // 4), dtype=np.uint8)
        s1_gu = (rng.normal(0.0, 0.02, (2 * d_ff, d_model // 128))).astype("<f2")
        p1_dn = rng.integers(0, 256, (d_model, d_ff // 4), dtype=np.uint8)
        s1_dn = (rng.normal(0.0, 0.02, (d_model, d_ff // 128))).astype("<f2")
        if two:
            p2_gu = rng.integers(0, 256, (2 * d_ff, d_model // 4), dtype=np.uint8)
            s2_gu = (rng.normal(0.0, 0.01, (2 * d_ff, d_model // 128))).astype("<f2")
            p2_dn = rng.integers(0, 256, (d_model, d_ff // 4), dtype=np.uint8)
            s2_dn = (rng.normal(0.0, 0.01, (d_model, d_ff // 128))).astype("<f2")
            gu_raw = encode_ptq2_blocks(p1_gu, s1_gu, p2_gu, s2_gu).tobytes()
            dn_raw = encode_ptq2_blocks(p1_dn, s1_dn, p2_dn, s2_dn).tobytes()
            gear = GEAR_PTQ2_0
            assert len(gu_raw) == gu_2p_bytes and len(dn_raw) == dn_2p_bytes
        elif bitcos:
            gu_raw = encode_bitcos1_matrix(p1_gu, s1_gu)
            dn_raw = encode_bitcos1_matrix(p1_dn, s1_dn)
            gear = GEAR_BITCOS1_0
            # Verify bit-exact parity against ptq1_0 before writing!
            ptq_gu = decode_ptq_bytes(encode_ptq1_blocks(p1_gu, s1_gu).tobytes(), False, 2 * d_ff, d_model)
            ptq_dn = decode_ptq_bytes(encode_ptq1_blocks(p1_dn, s1_dn).tobytes(), False, d_model, d_ff)
            bc_gu = decode_bitcos1_matrix(gu_raw, 2 * d_ff, d_model)
            bc_dn = decode_bitcos1_matrix(dn_raw, d_model, d_ff)
            assert np.array_equal(ptq_gu.view(np.uint32), bc_gu.view(np.uint32)), "BITCOS gate_up bit mismatch"
            assert np.array_equal(ptq_dn.view(np.uint32), bc_dn.view(np.uint32)), "BITCOS down bit mismatch"
        else:
            gu_raw = encode_ptq1_blocks(p1_gu, s1_gu).tobytes()
            dn_raw = encode_ptq1_blocks(p1_dn, s1_dn).tobytes()
            gear = GEAR_PTQ1_0
            assert len(gu_raw) == gu_1p_bytes and len(dn_raw) == dn_1p_bytes

        sc_raw = bytearray()
        if gu_r > 0:
            sc_raw += rng.integers(0, 256, (2 * d_ff, gu_r // 8), dtype=np.uint8).tobytes()
            sc_raw += rng.integers(0, 256, (d_model, gu_r // 8), dtype=np.uint8).tobytes()
            a_f32 = rng.normal(0.0, 0.01, gu_r).astype("<f4")
            a_bf16 = (a_f32.view("<u4") >> 16).astype("<u2")
            sc_raw += a_bf16.tobytes()
        if dn_r > 0:
            sc_raw += rng.integers(0, 256, (d_model, dn_r // 2), dtype=np.uint8).tobytes()
            sc_raw += rng.integers(0, 256, (dn_r, d_ff // 2), dtype=np.uint8).tobytes()
            sc_raw += rng.normal(0.0, 0.005, dn_r).astype("<f4").tobytes()
        assert len(sc_raw) == sidecar_bytes(d_model, d_ff, gu_r, dn_r)

        sc_off = (len(gu_raw) + len(dn_raw)) if (gu_r > 0 or dn_r > 0) else 0
        index += struct.pack("<QIIBBBBI", off, len(gu_raw), len(dn_raw), gear, gear, gu_r, dn_r, sc_off)
        rec = gu_raw + dn_raw + bytes(sc_raw)
        pad = _align(len(rec)) - len(rec)
        records.append(rec + b"\0" * pad)
        off += len(rec) + pad

        gu_f = decode_matrix_bytes(gu_raw, gear, 2 * d_ff, d_model)
        dn_f = decode_matrix_bytes(dn_raw, gear, d_model, d_ff)
        if sc_raw:
            d_gu, d_dn = decode_sidecar_np(bytes(sc_raw), d_model, d_ff, gu_r, dn_r)
            if d_gu is not None:
                gu_f = gu_f + d_gu
            if d_dn is not None:
                dn_f = dn_f + d_dn
        expected_parts.append(np.ascontiguousarray(gu_f, dtype="<f4").tobytes())
        expected_parts.append(np.ascontiguousarray(dn_f, dtype="<f4").tobytes())

    flags = HAS_ABSENT_FLAG | HAS_SIDECARS_FLAG | (HAS_BITCOS_FLAG if bitcos else 0)
    hdr = build_header(
        n_layers=n_layers,
        n_experts=n_exp,
        d_model=d_model,
        d_ff=d_ff,
        index_off=index_off,
        index_bytes=index_bytes,
        data_off=data_off,
        file_bytes=off,
        rot_in_dim=128,
        rot_mid_dim=128,
        rot_in_off=rin_off,
        rot_mid_off=rmid_off,
        source_sig=hashlib.sha256(b"sinkguard-self-test-bitcos" if bitcos else b"sinkguard-self-test").digest(),
        flags=flags,
        kept_entries=kept,
    )
    signs_ones = np.ones(128, dtype=np.int8).tobytes()
    pack_path = d / "experts_ts.bin"
    with open(pack_path, "wb") as f:
        f.write(hdr)
        f.write(index)
        f.write(signs_ones)
        f.write(signs_ones)
        f.write(b"\0" * (data_off - f.tell()))
        for r in records:
            f.write(r)
        assert f.tell() == off
    with open(d / "expected_rot.f32", "wb") as f:
        for p in expected_parts:
            f.write(p)
    mode = "BITCOS" if bitcos else "PTQ1"
    print(f"[build_sinkguard_pack] SELF-TEST ({mode}) OK: {pack_path} ({off} bytes, kept={kept})")


def load_assemble_module(assemble_path: Path):
    spec = importlib.util.spec_from_file_location("assemble_plan_layer", str(assemble_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {assemble_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_pack(
    plan_path: Path,
    ckpt_path: Path,
    r1b_path: Path,
    sidecars_path: Path,
    assemble_path: Path,
    out_path: Path,
    meta_out: Path,
    samples_per_layer: int,
    bitcos: bool = False,
) -> None:
    import torch

    t0 = time.time()
    print("[build_sinkguard_pack] Hashing input files...")
    input_hashes = {
        plan_path.name: sha256_file(plan_path),
        ckpt_path.name: sha256_file(ckpt_path),
        r1b_path.name: sha256_file(r1b_path),
        sidecars_path.name: sha256_file(sidecars_path),
    }
    if assemble_path.exists():
        input_hashes[assemble_path.name] = sha256_file(assemble_path)
    sig_h = hashlib.sha256()
    for name in (plan_path.name, ckpt_path.name, r1b_path.name, sidecars_path.name):
        sig_h.update(bytes.fromhex(input_hashes[name]))
    source_sig = sig_h.digest()
    print(f"[build_sinkguard_pack] Hashed inputs in {time.time() - t0:.1f}s")

    plan = torch.load(plan_path, map_location="cpu", weights_only=False)
    ck2 = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    r1b = torch.load(r1b_path, map_location="cpu", weights_only=False, mmap=True)
    sc = torch.load(sidecars_path, map_location="cpu", weights_only=False, mmap=True)

    n_layers = 41
    l0 = ck2["layers"][0]
    n_experts = int(l0["packed_p1"]["gate"].shape[0])
    d_ff = int(l0["packed_p1"]["gate"].shape[1])
    d_model = int(l0["packed_p1"]["down"].shape[1])
    assert (n_experts, d_ff, d_model) == (256, 512, 2048), (n_experts, d_ff, d_model)

    gu_1p_bytes = (2 * d_ff) * (d_model // 128) * 28
    dn_1p_bytes = d_model * (d_ff // 128) * 28
    gu_2p_bytes = gu_1p_bytes * 2
    dn_2p_bytes = dn_1p_bytes * 2

    index_off = HEADER_BYTES
    index_bytes = n_layers * n_experts * INDEX_ENTRY
    rin_off = index_off + index_bytes
    rmid_off = rin_off + 128
    data_off = _align(rmid_off + 128)

    # Count entries per layer and write records (streaming offsets for variable-length BITCOS).
    index = bytearray(index_bytes)
    kept_per_layer: list[int] = []
    two_per_layer: list[int] = []
    sc_per_layer: list[int] = []

    total_kept = 0
    total_two = 0
    total_sc = 0
    for li in range(n_layers):
        kept_set = set(int(x) for x in plan["keep"][li])
        kept_l = 0
        two_l = 0
        sc_l = 0
        for e in range(n_experts):
            if e not in kept_set:
                struct.pack_into("<QIIBB6x", index, (li * n_experts + e) * INDEX_ENTRY, 0, 0, 0, ABSENT_GEAR, ABSENT_GEAR)
                continue
            kept_l += 1
            total_kept += 1
            if li < 40 and bool(plan["is_2p"][li, e].item()):
                two_l += 1
                total_two += 1
                gu_r = int(plan["gu_r"][li, e].item())
                dn_r = int(plan["dn_r"][li, e].item())
                assert gu_r == 0 and dn_r == 0, f"2p expert L{li}.e{e} has sidecar ({gu_r}, {dn_r})"
            else:
                gu_r = int(plan["gu_r"][li, e].item()) if li < 40 else 0
                dn_r = int(plan["dn_r"][li, e].item()) if li < 40 else 0
                assert gu_r in VALID_GU_RANKS and dn_r in VALID_DN_RANKS
                if sidecar_bytes(d_model, d_ff, gu_r, dn_r) > 0:
                    sc_l += 1
                    total_sc += 1
        kept_per_layer.append(kept_l)
        two_per_layer.append(two_l)
        sc_per_layer.append(sc_l)

    flags = HAS_ABSENT_FLAG | (HAS_SIDECARS_FLAG if total_sc > 0 else 0) | (HAS_BITCOS_FLAG if bitcos else 0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(str(out_path) + ".tmp")
    signs_ones = np.ones(128, dtype=np.int8).tobytes()
    t_write = time.time()
    mode_tag = "BITCOS 1p + PTQ2 2p" if bitcos else "PTQ1 1p + PTQ2 2p"
    print(
        f"[build_sinkguard_pack] Writing {out_path} ({mode_tag}): "
        f"kept={total_kept} (1p_sc={total_sc}, 1p_plain={total_kept - total_two - total_sc}, 2p={total_two})"
    )

    one_plane_rec_sum = 0
    one_plane_rec_aligned_sum = 0
    one_plane_rec_max = 0
    with open(tmp_path, "wb") as f:
        # Reserve header + index + rotation signs up to data_off; finalized after all variable-length records are written.
        f.write(b"\0" * data_off)
        off = data_off

        for li in range(n_layers):
            ld = ck2["layers"][li]
            s1_refit = r1b["layers"][li]["scales_p1_refit"]
            lsc = sc["layers"][li] if li < 40 else None
            kept_set = sorted(int(x) for x in plan["keep"][li])

            p1_g = ld["packed_p1"]["gate"]
            p1_u = ld["packed_p1"]["up"]
            p1_d = ld["packed_p1"]["down"]
            s1r_g = s1_refit["gate"]
            s1r_u = s1_refit["up"]
            s1r_d = s1_refit["down"]

            for e in kept_set:
                is_two = li < 40 and bool(plan["is_2p"][li, e].item())
                if is_two:
                    gu_p1 = np.concatenate([p1_g[e].numpy(), p1_u[e].numpy()], axis=0)
                    gu_s1 = np.concatenate([ld["scales_p1"]["gate"][e].numpy(), ld["scales_p1"]["up"][e].numpy()], axis=0)
                    gu_p2 = np.concatenate([ld["packed_p2"]["gate"][e].numpy(), ld["packed_p2"]["up"][e].numpy()], axis=0)
                    gu_s2 = np.concatenate([ld["scales_p2"]["gate"][e].numpy(), ld["scales_p2"]["up"][e].numpy()], axis=0)
                    gu_raw = encode_ptq2_blocks(gu_p1, gu_s1, gu_p2, gu_s2).tobytes()
                    dn_raw = encode_ptq2_blocks(
                        p1_d[e].numpy(),
                        ld["scales_p1"]["down"][e].numpy(),
                        ld["packed_p2"]["down"][e].numpy(),
                        ld["scales_p2"]["down"][e].numpy(),
                    ).tobytes()
                    assert len(gu_raw) == gu_2p_bytes and len(dn_raw) == dn_2p_bytes
                    gear = GEAR_PTQ2_0
                    gu_r = 0
                    dn_r = 0
                    sc_raw = b""
                else:
                    gu_p1 = np.concatenate([p1_g[e].numpy(), p1_u[e].numpy()], axis=0)
                    gu_s1 = np.concatenate([s1r_g[e].numpy(), s1r_u[e].numpy()], axis=0)
                    if bitcos:
                        gu_raw = encode_bitcos1_matrix(gu_p1, gu_s1)
                        dn_raw = encode_bitcos1_matrix(p1_d[e].numpy(), s1r_d[e].numpy())
                        gear = GEAR_BITCOS1_0
                    else:
                        gu_raw = encode_ptq1_blocks(gu_p1, gu_s1).tobytes()
                        dn_raw = encode_ptq1_blocks(p1_d[e].numpy(), s1r_d[e].numpy()).tobytes()
                        assert len(gu_raw) == gu_1p_bytes and len(dn_raw) == dn_1p_bytes
                        gear = GEAR_PTQ1_0
                    gu_r = int(plan["gu_r"][li, e].item()) if li < 40 else 0
                    dn_r = int(plan["dn_r"][li, e].item()) if li < 40 else 0
                    sc_buf = bytearray()
                    if lsc is not None and gu_r > 0:
                        sc_buf += lsc["gu_U_bits"][e, :, : gu_r // 8].contiguous().numpy().tobytes()
                        sc_buf += lsc["gu_V_bits"][e, :, : gu_r // 8].contiguous().numpy().tobytes()
                        sc_buf += lsc["gu_a"][gu_r][e].contiguous().view(torch.uint16).numpy().tobytes()
                    if lsc is not None and dn_r > 0:
                        sc_buf += lsc["dn_B_nibs"][e, :, : dn_r // 2].contiguous().numpy().tobytes()
                        sc_buf += lsc["dn_A_nibs"][e, :dn_r, :].contiguous().numpy().tobytes()
                        sc_buf += lsc["dn_a"][dn_r][e].contiguous().to(torch.float32).numpy().tobytes()
                    assert len(sc_buf) == sidecar_bytes(d_model, d_ff, gu_r, dn_r)
                    sc_raw = bytes(sc_buf)

                sc_off = (len(gu_raw) + len(dn_raw)) if sc_raw else 0
                struct.pack_into(
                    "<QIIBBBBI",
                    index,
                    (li * n_experts + e) * INDEX_ENTRY,
                    off,
                    len(gu_raw),
                    len(dn_raw),
                    gear,
                    gear,
                    gu_r,
                    dn_r,
                    sc_off,
                )
                rec_len = len(gu_raw) + len(dn_raw) + len(sc_raw)
                rec_aligned = _align(rec_len)
                pad_len = rec_aligned - rec_len
                if not is_two:
                    one_plane_rec_sum += rec_len
                    one_plane_rec_aligned_sum += rec_aligned
                    one_plane_rec_max = max(one_plane_rec_max, rec_aligned)
                f.write(gu_raw)
                f.write(dn_raw)
                if sc_raw:
                    f.write(sc_raw)
                if pad_len:
                    f.write(b"\0" * pad_len)
                off += rec_aligned

            if li % 10 == 0 or li == n_layers - 1:
                print(f"  layer {li:2d}/40 written ({time.time() - t_write:.1f}s)")

        file_bytes = off
        if f.tell() != file_bytes:
            raise SystemExit(f"REFUSE: internal size mismatch {f.tell()} != {file_bytes}")
        hdr = build_header(
            n_layers=n_layers,
            n_experts=n_experts,
            d_model=d_model,
            d_ff=d_ff,
            index_off=index_off,
            index_bytes=index_bytes,
            data_off=data_off,
            file_bytes=file_bytes,
            rot_in_dim=128,
            rot_mid_dim=128,
            rot_in_off=rin_off,
            rot_mid_off=rmid_off,
            source_sig=source_sig,
            flags=flags,
            kept_entries=total_kept,
        )
        f.seek(0)
        f.write(hdr)
        f.write(index)
        f.write(signs_ones)
        f.write(signs_ones)
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp_path, out_path)
    print(
        f"[build_sinkguard_pack] Wrote pack ({file_bytes:,} B = {file_bytes / (1024**2):.2f} MiB) "
        f"in {time.time() - t_write:.1f}s; hashing pack..."
    )
    pack_sha256 = sha256_file(out_path)

    # Per-layer decode verification against assemble_layer_bf16 at max abs diff == 0.0!
    print("[build_sinkguard_pack] Verifying decoded experts per layer against assemble_layer_bf16...")
    asm = load_assemble_module(assemble_path)
    per_layer_checks: dict[str, dict] = {}
    worst_gu_all = 0.0
    worst_dn_all = 0.0

    with open(out_path, "rb") as f:
        f.seek(index_off)
        idx_bytes = f.read(index_bytes)
        for li in range(n_layers):
            kept_list = sorted(int(x) for x in plan["keep"][li])
            # Pick sample experts: every 2p sink in the layer + spread of 1p experts
            sinks_l = [e for e in kept_list if li < 40 and bool(plan["is_2p"][li, e].item())]
            ones_l = [e for e in kept_list if e not in set(sinks_l)]
            sample_ones: list[int] = []
            if ones_l:
                if samples_per_layer >= len(ones_l):
                    sample_ones = ones_l
                else:
                    idxs = sorted(set(int(round(i * (len(ones_l) - 1) / max(1, samples_per_layer - 1))) for i in range(samples_per_layer)))
                    sample_ones = [ones_l[i] for i in idxs]
            sample_eids = sorted(set(sinks_l + sample_ones))

            if li < 40:
                ref_gu_all, ref_dn_all, _ = asm.assemble_layer_bf16(ck2, r1b, sc, plan, li=li, device="cpu", out_dtype=torch.bfloat16)
            else:
                # Layer 40: 1-plane with scales_p1_refit, no sidecar, plain H128
                ld40 = ck2["layers"][40]
                s1r40 = r1b["layers"][40]["scales_p1_refit"]
                ref_gu_all = {}
                ref_dn_all = {}
                for e in sample_eids:
                    wg = asm.dequant_plane(ld40["packed_p1"]["gate"][e], s1r40["gate"][e])
                    wu = asm.dequant_plane(ld40["packed_p1"]["up"][e], s1r40["up"][e])
                    wd = asm.dequant_plane(ld40["packed_p1"]["down"][e], s1r40["down"][e])
                    ref_gu_all[e] = asm.apply_h128(torch.cat([wg, wu], dim=0)).to(torch.bfloat16)
                    ref_dn_all[e] = asm.apply_h128(wd).to(torch.bfloat16)

            # Check absent entries in this layer are properly encoded as absent
            kept_set_l = set(kept_list)
            for e in range(n_experts):
                if e not in kept_set_l:
                    e_off, gl, dl, gg, dg, gr, dr, sco = struct.unpack_from("<QIIBBBBI", idx_bytes, (li * n_experts + e) * INDEX_ENTRY)
                    assert (e_off, gl, dl, gg, dg, gr, dr, sco) == (0, 0, 0, ABSENT_GEAR, ABSENT_GEAR, 0, 0, 0)

            max_gu = 0.0
            max_dn = 0.0
            for e in sample_eids:
                e_off, gl, dl, gg, dg, gr, dr, sco = struct.unpack_from("<QIIBBBBI", idx_bytes, (li * n_experts + e) * INDEX_ENTRY)
                sc_b = sidecar_bytes(d_model, d_ff, gr, dr)
                f.seek(e_off)
                rec = f.read(gl + dl + sc_b)
                gu_rot = torch.from_numpy(decode_matrix_bytes(rec[:gl], gg, 2 * d_ff, d_model))
                dn_rot = torch.from_numpy(decode_matrix_bytes(rec[gl : gl + dl], dg, d_model, d_ff))
                if sc_b > 0:
                    assert sco == gl + dl
                    sc_slice = rec[sco : sco + sc_b]
                    pos = 0
                    if gr > 0:
                        u_len = (2 * d_ff) * (gr // 8)
                        v_len = d_model * (gr // 8)
                        a_len = gr * 2
                        U = asm.unpack_binary_pm1(torch.from_numpy(np.frombuffer(sc_slice[pos : pos + u_len], np.uint8).copy().reshape(2 * d_ff, gr // 8))).contiguous()
                        pos += u_len
                        V = asm.unpack_binary_pm1(torch.from_numpy(np.frombuffer(sc_slice[pos : pos + v_len], np.uint8).copy().reshape(d_model, gr // 8))).contiguous()
                        pos += v_len
                        a = torch.from_numpy(np.frombuffer(sc_slice[pos : pos + a_len], "<u2").copy()).view(torch.bfloat16).to(torch.float32)
                        pos += a_len
                        gu_rot = gu_rot + (U * a.unsqueeze(0)) @ V.t()
                    if dr > 0:
                        b_len = d_model * (dr // 2)
                        a_len = dr * (d_ff // 2)
                        ad_len = dr * 4
                        B = asm.unpack_int4_sym(torch.from_numpy(np.frombuffer(sc_slice[pos : pos + b_len], np.uint8).copy().reshape(d_model, dr // 2))).contiguous()
                        pos += b_len
                        A = asm.unpack_int4_sym(torch.from_numpy(np.frombuffer(sc_slice[pos : pos + a_len], np.uint8).copy().reshape(dr, d_ff // 2))).contiguous()
                        pos += a_len
                        ad = torch.from_numpy(np.frombuffer(sc_slice[pos : pos + ad_len], "<f4").copy())
                        pos += ad_len
                        dn_rot = dn_rot + (B * ad.unsqueeze(0)) @ A
                    assert pos == sc_b
                gu_bf16 = asm.apply_h128(gu_rot).to(torch.bfloat16)
                dn_bf16 = asm.apply_h128(dn_rot).to(torch.bfloat16)
                ref_gu = ref_gu_all[e]
                ref_dn = ref_dn_all[e]
                d_gu = float((gu_bf16.float() - ref_gu.float()).abs().max().item())
                d_dn = float((dn_bf16.float() - ref_dn.float()).abs().max().item())
                max_gu = max(max_gu, d_gu)
                max_dn = max(max_dn, d_dn)
                if d_gu != 0.0 or d_dn != 0.0:
                    raise SystemExit(f"DECODE CHECK FAILED at L{li}.e{e}: max_gu={d_gu}, max_dn={d_dn}")

            worst_gu_all = max(worst_gu_all, max_gu)
            worst_dn_all = max(worst_dn_all, max_dn)
            per_layer_checks[f"L{li:02d}"] = {
                "kept": kept_per_layer[li],
                "two_plane": two_per_layer[li],
                "with_sidecar": sc_per_layer[li],
                "sampled_experts": sample_eids,
                "max_abs_diff_gu_bf16": max_gu,
                "max_abs_diff_dn_bf16": max_dn,
            }
            if li % 10 == 0 or li == n_layers - 1:
                print(f"  verified L{li:02d} ({len(sample_eids)} experts): max_gu={max_gu}, max_dn={max_dn}")

    meta = {
        "format": "TFVTSPK1",
        "version": VERSION,
        "flags": flags,
        "bitcos": bitcos,
        "plan_name": plan.get("meta", {}).get("name", plan_path.stem),
        "pack_path": str(out_path),
        "pack_sha256": pack_sha256,
        "total_bytes": file_bytes,
        "total_mib": round(file_bytes / (1024 * 1024), 4),
        "one_plane_payload_mib": round(one_plane_rec_sum / (1024 * 1024), 4),
        "one_plane_aligned_mib": round(one_plane_rec_aligned_sum / (1024 * 1024), 4),
        "one_plane_max_aligned_kb": one_plane_rec_max // 1024,
        "n_layers": n_layers,
        "n_experts": n_experts,
        "d_model": d_model,
        "d_ff": d_ff,
        "kept_total": total_kept,
        "one_plane_with_sidecar": total_sc,
        "one_plane_plain": total_kept - total_two - total_sc,
        "two_plane_sinks": total_two,
        "kept_per_layer": kept_per_layer,
        "input_sha256": input_hashes,
        "source_sig_hex": source_sig.hex(),
        "decode_check_ok": (worst_gu_all == 0.0 and worst_dn_all == 0.0),
        "worst_max_abs_diff_gu_bf16": worst_gu_all,
        "worst_max_abs_diff_dn_bf16": worst_dn_all,
        "per_layer_decode_check": per_layer_checks,
    }
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_out, "w", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2)
        mf.write("\n")
    print(
        f"[build_sinkguard_pack] DONE in {time.time() - t0:.1f}s! "
        f"pack={out_path} ({file_bytes:,} B), sha256={pack_sha256}, "
        f"decode_check max_diff=({worst_gu_all}, {worst_dn_all}), meta={meta_out}"
    )


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", metavar="EMPTY_DIR", help="Generate synthetic sidecar pack + expected_rot.f32")
    ap.add_argument("--drop-dir", type=Path, help="Folder holding plan, ckpt_2p_ref.pt, r1b_ref.pt, sidecars_nested_40.pt")
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--r1b", type=Path)
    ap.add_argument("--sidecars", type=Path)
    ap.add_argument("--assemble", type=Path)
    ap.add_argument("--out", type=Path, help="Output experts_ts.bin path")
    ap.add_argument("--meta-out", type=Path, help="Companion JSON path (default: <out_stem>.json beside <out>)")
    ap.add_argument("--samples", type=int, default=4, help="1-plane sample experts per layer to decode-verify (plus all sinks)")
    ap.add_argument("--bitcos", action="store_true", help="Encode one-plane experts as variable-length BITCOS (gear 5, flag 4)")
    ap.add_argument("--scale-cb8", action="store_true", help="Fit per-layer-per-plane 8-bit FP16 scale codebooks (flag 8)")
    ap.add_argument("--importance", type=Path, default=None, help="Optional expert importance file for --scale-cb8")
    ap.add_argument("--out-ref-pack", type=Path, default=None, help="Optional dequantized FP16 reference pack when --scale-cb8 is set")
    args = ap.parse_args(argv[1:])

    if args.self_test:
        self_test(args.self_test, bitcos=args.bitcos, scale_cb8=args.scale_cb8)
        return 0

    if not args.out:
        ap.error("--out is required unless --self-test is given")

    dd = args.drop_dir
    plan_p = args.plan or (dd / "plan_unif_45k_sinkguard_2p53_mtp128.pt" if dd else None)
    ckpt_p = args.ckpt or (dd / "ckpt_2p_ref.pt" if dd else None)
    r1b_p = args.r1b or (dd / "r1b_ref.pt" if dd else None)
    sc_p = args.sidecars or (dd / "sidecars_nested_40.pt" if dd else None)
    asm_p = args.assemble or (dd / "assemble_plan_layer.py" if dd else None)
    for label, p in (("--plan", plan_p), ("--ckpt", ckpt_p), ("--r1b", r1b_p), ("--sidecars", sc_p), ("--assemble", asm_p)):
        if p is None or not p.exists():
            ap.error(f"missing {label}: {p}")

    meta_out = args.meta_out or args.out.with_suffix(".json")
    if args.scale_cb8:
        import tempfile
        cb8 = _load_scale_cb8_module()

        with tempfile.TemporaryDirectory() as td:
            fp16_pack = Path(td) / "experts_ts_fp16.bin"
            fp16_meta = Path(td) / "experts_ts_fp16.json"
            build_pack(plan_p, ckpt_p, r1b_p, sc_p, asm_p, fp16_pack, fp16_meta, max(1, args.samples), bitcos=args.bitcos)
            cb8.transcode_pack(
                in_pack=fp16_pack,
                out_pack=args.out,
                out_ref_pack=args.out_ref_pack,
                use_bitcos=args.bitcos,
                importance_path=args.importance,
                report_json=meta_out,
                verify_samples=max(1, args.samples),
            )
    else:
        build_pack(plan_p, ckpt_p, r1b_p, sc_p, asm_p, args.out, meta_out, max(1, args.samples), bitcos=args.bitcos)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
