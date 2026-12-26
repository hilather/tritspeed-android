#!/usr/bin/env python3
"""Offline 8-bit per-layer-per-plane FP16 scale codebook fitter, pack transcoder, and GGUF converter.

Implements the T3_2-style 8-bit scale codebook pattern for TritSpeed routed ternary experts
(128 weights per scale block):
  - Fits a 256-entry FP16 codebook per (layer, plane) via exact FP16-histogram weighted 1-D
    Lloyd-Max on log-scale (weighted by expert importance * block nnz), followed by weight-space
    codeword refitting (minimizing exact ||c_k * t_b - s_b * t_b||_2^2 for 1-plane blocks and
    joint ||(c1 - s1)*t1 + (c2 - s2)*t2||_2^2 with cross-term gamma = t1 . t2 for 2-plane blocks).
  - Transcodes any existing `experts_ts.bin` (Sinkguard or Twinplane; ptq1_0, ptq2_0, bitcos1_0;
    with or without sidecars and absent experts) into a compact CB8 `experts_ts.bin` (gears
    ptq1_cb8=6, ptq2_cb8=7, bitcos1_cb8=8; header flag HAS_SCALE_CB8=8) plus an optional
    dequantized FP16-scale reference pack with the exact same codebook values for 0-ULP checks.
  - Applies exact codebook rounding to a tritspeed llama.cpp GGUF on alpha, supporting both:
      (a) direct GGML_TYPE_TS_PTQ1_0 (203) / GGML_TYPE_TS_PTQ2_0 (204) expert tensors, and
      (b) baked BF16 (30) / F16 (1) phone-matched Sinkguard expert tensors via `--ts-pack`
          (applying the exact inverse-FWHT weight delta `inv_rot(W_base(cb8) - W_base(orig))`).

Usage:
  scale_cb8.py transcode-pack --in-pack experts_ts.bin --out-pack experts_ts_cb8.bin [options]
  scale_cb8.py convert-gguf   --in-gguf model.gguf --out-gguf model_cb8.gguf [options]
  scale_cb8.py self-test      [--dir <empty-dir>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------- Pack constants (match ts_pack.zig & ts_gears.zig)
MAGIC = b"TFVTSPK1"
VERSION = 1
HEADER_BYTES = 4096
ALIGN = 4096
INDEX_ENTRY = 24

HAS_ABSENT_FLAG = 1
HAS_SIDECARS_FLAG = 2
HAS_BITCOS_FLAG = 4
HAS_SCALE_CB8_FLAG = 8

ABSENT_GEAR = 0xFF
GEAR_TQ1_0 = 0
GEAR_LM9 = 1
GEAR_LM16 = 2
GEAR_PTQ1_0 = 3
GEAR_PTQ2_0 = 4
GEAR_BITCOS1_0 = 5
GEAR_PTQ1_CB8 = 6
GEAR_PTQ2_CB8 = 7
GEAR_BITCOS1_CB8 = 8

SCALE_CB_ENTRIES = 256
SCALE_CB_PLANES = 2

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_BF16 = 30
GGML_TYPE_TS_PTQ1_0 = 203
GGML_TYPE_TS_PTQ2_0 = 204

HEAT_MAGIC = b"TFHEAT01"


def _align(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) // a * a


def ptq1_cb8_row_words(cols: int) -> int:
    """Number of uint32 words in one plane of a `ptq1_cb8` / `ptq2_cb8` row (`cols % 256 == 0`)."""
    assert cols > 0 and cols % 256 == 0
    nb = cols // 128
    return nb * 6 + (nb >> 1) + ((nb + 3) >> 2)


def ptq1_cb8_row_bytes(cols: int) -> int:
    return ptq1_cb8_row_words(cols) * 4


def ptq2_cb8_row_bytes(cols: int) -> int:
    return ptq1_cb8_row_words(cols) * 8


# ---------------------------------------------------------------- Precomputed base-3 LUTs (exact match to ts_gears.zig)
def _build_trit_luts() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pow3 = (1, 3, 9, 27, 81)
    # Decode byte -> 5 trits in {-1, 0, +1}
    dec5 = np.empty((256, 5), dtype=np.int8)
    dec4 = np.empty((256, 4), dtype=np.int8)
    for q in range(256):
        for n in range(5):
            d = (((q * pow3[n]) & 0xFF) * 3) >> 8
            dec5[q, n] = d - 1
            if n < 4:
                dec4[q, n] = d - 1
    nnz5 = (dec5 != 0).sum(axis=1).astype(np.uint8)
    nnz4 = (dec4 != 0).sum(axis=1).astype(np.uint8)
    dot5 = (dec5.astype(np.int16) @ dec5.astype(np.int16).T).astype(np.int8)
    dot4 = (dec4.astype(np.int16) @ dec4.astype(np.int16).T).astype(np.int8)

    # Encode 5/4 digits in {0, 1, 2} -> byte
    lut5 = np.full(243, -1, dtype=np.int16)
    lut4 = np.full(81, -1, dtype=np.int16)
    for q in range(256):
        d5 = (dec5[q].astype(np.int32) + 1)
        idx5 = int(d5[0] * 81 + d5[1] * 27 + d5[2] * 9 + d5[3] * 3 + d5[4])
        if lut5[idx5] < 0:
            lut5[idx5] = q
        idx4 = int(d5[0] * 27 + d5[1] * 9 + d5[2] * 3 + d5[3])
        if lut4[idx4] < 0:
            lut4[idx4] = q
    assert (lut5 >= 0).all() and (lut4 >= 0).all()
    return dec5, dec4, nnz5, nnz4, dot5, dot4, lut5.astype(np.uint8), lut4.astype(np.uint8)


DEC5, DEC4, NNZ5, NNZ4, DOT5, DOT4, LUT5, LUT4 = _build_trit_luts()


def _build_2bit_digit_lut() -> np.ndarray:
    vals = np.arange(256, dtype=np.int32)
    cols = [np.clip(((vals >> s) & 3) - 1, -1, 1) + 1 for s in (0, 2, 4, 6)]
    return np.stack(cols, axis=-1).astype(np.uint8)


LUT2B_DIGITS = _build_2bit_digit_lut()


def ptq1_block_nnz(blk28: np.ndarray) -> np.ndarray:
    """Vectorized nonzero trit count per 28-byte ptq1_0 block. Input shape [..., 28] u8 -> [...] u8."""
    b = blk28.reshape(-1, 28)
    c = NNZ5[b[:, 0:24]].sum(axis=1, dtype=np.uint16) + NNZ4[b[:, 24:26]].sum(axis=1, dtype=np.uint16)
    return c.astype(np.uint8).reshape(blk28.shape[:-1])


def ptq2_block_gamma(blk56: np.ndarray) -> np.ndarray:
    """Vectorized cross-plane trit dot product gamma = t1 . t2 in [-128, 128] per 56-byte ptq2_0 block."""
    b = blk56.reshape(-1, 56)
    p1 = b[:, 0:28]
    p2 = b[:, 28:56]
    g = (
        DOT5[p1[:, 0:24], p2[:, 0:24]].sum(axis=1, dtype=np.int16)
        + DOT4[p1[:, 24:26], p2[:, 24:26]].sum(axis=1, dtype=np.int16)
    )
    return g.reshape(blk56.shape[:-1])


def ptq1_block_scales_f16(blk28: np.ndarray) -> np.ndarray:
    """Extract fp16 scales from [..., 28] u8 -> [...] float16."""
    b = np.ascontiguousarray(blk28.reshape(-1, 28)[:, 26:28])
    return b.view("<f2").reshape(blk28.shape[:-1])


def bitcos1_matrix_scales_and_nnz(raw: bytes, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """Extract (scales_f16 [rows*nb], nnz [rows*nb] u8) from a `bitcos1_0` matrix."""
    words = np.frombuffer(raw, "<u4")
    nb = cols // 128
    nz_base = 1 + rows
    sc_base = nz_base + rows * nb * 4
    sc_words = (rows * nb + 1) // 2
    nz_bytes = words[nz_base:sc_base].view(np.uint8).reshape(rows * nb, 16)
    # Count bits per 128-bit block via 256-entry popcount table
    nnz = _POPCNT8[nz_bytes].sum(axis=1, dtype=np.uint8)
    sc = words[sc_base : sc_base + sc_words].view("<f2")[: rows * nb].copy()
    return sc, nnz


_POPCNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


# ---------------------------------------------------------------- CB8 & FP16 codecs (bit-exact with ts_gears.zig)
def encode_ptq1_cb8_from_ptq1(ptq1_raw: bytes, idx_u8: np.ndarray, rows: int, cols: int) -> bytes:
    """Transcode `ptq1_0` matrix bytes + uint8 scale indices [rows, cols/128] -> `ptq1_cb8` bytes."""
    nb = cols // 128
    assert cols % 256 == 0 and len(ptq1_raw) == rows * nb * 28
    idx = np.ascontiguousarray(idx_u8, dtype=np.uint8).reshape(rows, nb)
    blks = np.frombuffer(ptq1_raw, dtype=np.uint8).reshape(rows, nb, 28)

    body_bytes = nb * 24
    tail_bytes = nb * 2
    sc_words = (nb + 3) // 4
    sc_bytes = sc_words * 4
    row_b = body_bytes + tail_bytes + sc_bytes
    assert row_b == ptq1_cb8_row_bytes(cols)

    out = np.zeros((rows, row_b), dtype=np.uint8)
    out[:, :body_bytes] = blks[:, :, 0:24].reshape(rows, body_bytes)
    out[:, body_bytes : body_bytes + tail_bytes] = blks[:, :, 24:26].reshape(rows, tail_bytes)
    out[:, body_bytes + tail_bytes : body_bytes + tail_bytes + nb] = idx
    return out.tobytes()


def encode_ptq2_cb8_from_ptq2(
    ptq2_raw: bytes, idx0_u8: np.ndarray, idx1_u8: np.ndarray, rows: int, cols: int
) -> bytes:
    """Transcode `ptq2_0` matrix bytes + plane-0/1 uint8 scale indices -> `ptq2_cb8` bytes.

    Row layout: plane 0 (`ptq1_cb8_row_bytes(cols)`), immediately followed by plane 1.
    """
    nb = cols // 128
    assert cols % 256 == 0 and len(ptq2_raw) == rows * nb * 56
    blks = np.frombuffer(ptq2_raw, dtype=np.uint8).reshape(rows, nb, 56)
    idx0 = np.ascontiguousarray(idx0_u8, dtype=np.uint8).reshape(rows, nb)
    idx1 = np.ascontiguousarray(idx1_u8, dtype=np.uint8).reshape(rows, nb)

    body_bytes = nb * 24
    tail_bytes = nb * 2
    sc_bytes = ((nb + 3) // 4) * 4
    p_row_b = body_bytes + tail_bytes + sc_bytes

    out = np.zeros((rows, 2 * p_row_b), dtype=np.uint8)
    # Plane 0
    out[:, :body_bytes] = blks[:, :, 0:24].reshape(rows, body_bytes)
    out[:, body_bytes : body_bytes + tail_bytes] = blks[:, :, 24:26].reshape(rows, tail_bytes)
    out[:, body_bytes + tail_bytes : body_bytes + tail_bytes + nb] = idx0
    # Plane 1
    o1 = p_row_b
    out[:, o1 : o1 + body_bytes] = blks[:, :, 28:52].reshape(rows, body_bytes)
    out[:, o1 + body_bytes : o1 + body_bytes + tail_bytes] = blks[:, :, 52:54].reshape(rows, tail_bytes)
    out[:, o1 + body_bytes + tail_bytes : o1 + body_bytes + tail_bytes + nb] = idx1
    return out.tobytes()


def encode_ptq1_blocks_from_2b(packed_2b: np.ndarray, scales_f16: np.ndarray) -> np.ndarray:
    """Encode 2-bit packed ternary plane [rows, cols/4] u8 + scales [rows, cols/128] f16 -> [nb, 28] u8."""
    rows, w_bytes = packed_2b.shape
    width = w_bytes * 4
    nb_row = width // 128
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
    out[:, 26:28] = np.ascontiguousarray(scales_f16, dtype="<f2").view(np.uint8).reshape(nb, 2)
    return out


def encode_bitcos1_from_ptq1(ptq1_raw: bytes, rows: int, cols: int, cb8_idx: np.ndarray | None = None) -> bytes:
    """Encode `ptq1_0` matrix into `bitcos1_0` (cb8_idx is None) or `bitcos1_cb8` (cb8_idx u8[rows*nb])."""
    nb = cols // 128
    assert len(ptq1_raw) == rows * nb * 28
    blks = np.frombuffer(ptq1_raw, dtype=np.uint8).reshape(rows * nb, 28)
    t0 = DEC5[blks[:, 0:16]].transpose(0, 2, 1).reshape(rows * nb, 80)
    t1 = DEC5[blks[:, 16:24]].transpose(0, 2, 1).reshape(rows * nb, 40)
    t2 = DEC4[blks[:, 24:26]].transpose(0, 2, 1).reshape(rows * nb, 8)
    trits = np.concatenate([t0, t1, t2], axis=1).reshape(rows, cols)

    nz_bool = trits != 0
    row_counts = nz_bool.sum(axis=1, dtype=np.uint64)
    row_offs = np.zeros(rows, dtype="<u4")
    if rows > 1:
        row_offs[1:] = np.cumsum(row_counts[:-1], dtype=np.uint64).astype("<u4")
    total_nnz = int(row_counts.sum())

    nz_bytes = np.packbits(nz_bool.reshape(-1), bitorder="little").tobytes()
    if cb8_idx is None:
        sc_u16 = np.ascontiguousarray(blks[:, 26:28]).view("<u2").reshape(-1)
        if sc_u16.size & 1:
            sc_u16 = np.concatenate([sc_u16, np.zeros(1, dtype="<u2")])
        sc_bytes = sc_u16.tobytes()
    else:
        idx_flat = np.ascontiguousarray(cb8_idx, dtype=np.uint8).reshape(-1)
        assert idx_flat.size == rows * nb
        rem = idx_flat.size & 3
        if rem:
            idx_flat = np.concatenate([idx_flat, np.zeros(4 - rem, dtype=np.uint8)])
        sc_bytes = idx_flat.tobytes()

    sign_words = (total_nnz >> 5) + 2
    sign_buf = bytearray(sign_words * 4)
    if total_nnz > 0:
        signs_bool = trits[nz_bool] > 0
        packed_signs = np.packbits(signs_bool, bitorder="little").tobytes()
        sign_buf[: len(packed_signs)] = packed_signs

    total_words = 1 + rows + (len(nz_bytes) // 4) + (len(sc_bytes) // 4) + sign_words
    return struct.pack("<I", total_words) + row_offs.tobytes() + nz_bytes + sc_bytes + bytes(sign_buf)


def encode_bitcos1_cb8_from_bitcos1(bc_raw: bytes, idx_u8: np.ndarray, rows: int, cols: int) -> bytes:
    """Fast transcode `bitcos1_0` -> `bitcos1_cb8`: keeps row_offs, nz_bitmap, and sign stream untouched!"""
    nb = cols // 128
    words = np.frombuffer(bc_raw, "<u4")
    nz_base = 1 + rows
    sc_base = nz_base + rows * nb * 4
    old_sc_words = (rows * nb + 1) // 2
    old_sign_base = sc_base + old_sc_words

    idx_flat = np.ascontiguousarray(idx_u8, dtype=np.uint8).reshape(-1)
    assert idx_flat.size == rows * nb
    rem = idx_flat.size & 3
    if rem:
        idx_flat = np.concatenate([idx_flat, np.zeros(4 - rem, dtype=np.uint8)])
    new_sc_words = idx_flat.size // 4
    sign_words = words.size - old_sign_base
    new_total_words = sc_base + new_sc_words + sign_words
    return (
        struct.pack("<I", new_total_words)
        + words[1:sc_base].tobytes()
        + idx_flat.tobytes()
        + words[old_sign_base:].tobytes()
    )


def replace_bitcos1_scales(bc_raw: bytes, new_scales_f16: np.ndarray, rows: int, cols: int) -> bytes:
    """Replace fp16 scales inside a `bitcos1_0` matrix (for generating dequantized FP16 reference packs)."""
    nb = cols // 128
    words = np.frombuffer(bc_raw, "<u4").copy()
    sc_base = 1 + rows + rows * nb * 4
    sc_words = (rows * nb + 1) // 2
    sc_u16 = np.ascontiguousarray(new_scales_f16, dtype="<f2").view("<u2").reshape(-1)
    if sc_u16.size & 1:
        sc_u16 = np.concatenate([sc_u16, np.zeros(1, dtype="<u2")])
    words[sc_base : sc_base + sc_words] = sc_u16.view("<u4")
    return words.tobytes()


def replace_ptq1_scales(ptq1_raw: bytes, new_scales_f16: np.ndarray) -> bytes:
    """Replace fp16 scales inside `ptq1_0` bytes (for generating dequantized FP16 reference packs)."""
    blks = np.frombuffer(ptq1_raw, dtype=np.uint8).reshape(-1, 28).copy()
    blks[:, 26:28] = np.ascontiguousarray(new_scales_f16, dtype="<f2").view(np.uint8).reshape(-1, 2)
    return blks.tobytes()


def replace_ptq2_scales(ptq2_raw: bytes, new_s0_f16: np.ndarray, new_s1_f16: np.ndarray) -> bytes:
    """Replace plane-0 & plane-1 fp16 scales inside `ptq2_0` bytes."""
    blks = np.frombuffer(ptq2_raw, dtype=np.uint8).reshape(-1, 56).copy()
    blks[:, 26:28] = np.ascontiguousarray(new_s0_f16, dtype="<f2").view(np.uint8).reshape(-1, 2)
    blks[:, 54:56] = np.ascontiguousarray(new_s1_f16, dtype="<f2").view(np.uint8).reshape(-1, 2)
    return blks.tobytes()


def decode_ptq_plane(a: np.ndarray) -> np.ndarray:
    nb = a.shape[0]
    d = np.ascontiguousarray(a[:, 26:28]).view("<f2").astype(np.float32).reshape(nb, 1)
    t0 = DEC5[a[:, 0:16]].transpose(0, 2, 1).reshape(nb, 80)
    t1 = DEC5[a[:, 16:24]].transpose(0, 2, 1).reshape(nb, 40)
    t2 = DEC4[a[:, 24:26]].transpose(0, 2, 1).reshape(nb, 8)
    return np.concatenate([t0, t1, t2], axis=1).astype(np.float32) * d


def decode_ptq1_cb8_plane(raw_rows: np.ndarray, cb_f16: np.ndarray, cols: int) -> np.ndarray:
    """Decode one plane of `ptq1_cb8` / `ptq2_cb8` rows [rows, plane_row_bytes] u8 -> f32 [rows, cols]."""
    rows = raw_rows.shape[0]
    nb = cols // 128
    body_b = nb * 24
    tail_b = nb * 2
    body = raw_rows[:, :body_b].reshape(rows * nb, 24)
    tail = raw_rows[:, body_b : body_b + tail_b].reshape(rows * nb, 2)
    idx = raw_rows[:, body_b + tail_b : body_b + tail_b + nb].reshape(rows * nb)
    cb_f32 = np.ascontiguousarray(cb_f16, dtype="<f2").astype(np.float32)
    d = cb_f32[idx][:, None]
    t0 = DEC5[body[:, 0:16]].transpose(0, 2, 1).reshape(rows * nb, 80)
    t1 = DEC5[body[:, 16:24]].transpose(0, 2, 1).reshape(rows * nb, 40)
    t2 = DEC4[tail[:, 0:2]].transpose(0, 2, 1).reshape(rows * nb, 8)
    return (np.concatenate([t0, t1, t2], axis=1).astype(np.float32) * d).reshape(rows, cols)


def decode_ptq1_cb8_matrix(raw: bytes, cb_f16: np.ndarray, rows: int, cols: int) -> np.ndarray:
    rb = ptq1_cb8_row_bytes(cols)
    assert len(raw) == rows * rb
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, rb)
    return decode_ptq1_cb8_plane(arr, cb_f16, cols)


def decode_ptq2_cb8_matrix(raw: bytes, cb0_f16: np.ndarray, cb1_f16: np.ndarray, rows: int, cols: int) -> np.ndarray:
    pb = ptq1_cb8_row_bytes(cols)
    assert len(raw) == rows * 2 * pb
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, 2 * pb)
    return decode_ptq1_cb8_plane(arr[:, :pb], cb0_f16, cols) + decode_ptq1_cb8_plane(arr[:, pb:], cb1_f16, cols)


def decode_bitcos1_matrix(raw: bytes, rows: int, cols: int, cb_f16: np.ndarray | None = None) -> np.ndarray:
    """Decode `bitcos1_0` (cb_f16=None) or `bitcos1_cb8` (cb_f16 f16[256]) -> f32 [rows, cols]."""
    assert len(raw) % 4 == 0 and cols % 128 == 0
    words = np.frombuffer(raw, "<u4")
    assert int(words[0]) == words.size
    nb = cols // 128
    nz_base = 1 + rows
    sc_base = nz_base + rows * nb * 4
    sc_words = ((rows * nb + 3) // 4) if cb_f16 is not None else ((rows * nb + 1) // 2)
    sign_base = sc_base + sc_words

    nz_bits = np.unpackbits(words[nz_base:sc_base].view(np.uint8), bitorder="little").reshape(rows, cols).astype(bool)
    total_nnz = int(nz_bits.sum())
    t = np.zeros((rows, cols), dtype=np.float32)
    if total_nnz > 0:
        sign_bits = np.unpackbits(words[sign_base:].view(np.uint8), bitorder="little")[:total_nnz]
        t[nz_bits] = np.where(sign_bits != 0, np.float32(1.0), np.float32(-1.0))

    if cb_f16 is None:
        sc_f32 = words[sc_base:sign_base].view("<f2")[: rows * nb].astype(np.float32).reshape(rows, nb, 1)
    else:
        idx = words[sc_base:sign_base].view(np.uint8)[: rows * nb]
        cb_f32 = np.ascontiguousarray(cb_f16, dtype="<f2").astype(np.float32)
        sc_f32 = cb_f32[idx].reshape(rows, nb, 1)
    return (t.reshape(rows, nb, 128) * sc_f32).reshape(rows, cols)


def decode_matrix_any(
    raw: bytes, gear: int, rows: int, cols: int, cb0_f16: np.ndarray | None = None, cb1_f16: np.ndarray | None = None
) -> np.ndarray:
    if gear == GEAR_PTQ1_0:
        return decode_ptq_plane(np.frombuffer(raw, np.uint8).reshape(-1, 28)).reshape(rows, cols)
    if gear == GEAR_PTQ2_0:
        a = np.frombuffer(raw, np.uint8).reshape(-1, 56)
        return (decode_ptq_plane(a[:, :28]) + decode_ptq_plane(a[:, 28:])).reshape(rows, cols)
    if gear == GEAR_BITCOS1_0:
        return decode_bitcos1_matrix(raw, rows, cols, None)
    if gear == GEAR_PTQ1_CB8:
        assert cb0_f16 is not None
        return decode_ptq1_cb8_matrix(raw, cb0_f16, rows, cols)
    if gear == GEAR_PTQ2_CB8:
        assert cb0_f16 is not None and cb1_f16 is not None
        return decode_ptq2_cb8_matrix(raw, cb0_f16, cb1_f16, rows, cols)
    if gear == GEAR_BITCOS1_CB8:
        assert cb0_f16 is not None
        return decode_bitcos1_matrix(raw, rows, cols, cb0_f16)
    raise ValueError(f"unsupported gear {gear}")


# ---------------------------------------------------------------- 1-D Weighted Log-Scale Lloyd-Max + Weight-Space Refit
def _nearest_sorted_idx(sorted_cb: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Return index of nearest entry in ascending 1-D `sorted_cb` for every value in `vals` (linear distance)."""
    k = sorted_cb.size
    if k == 1:
        return np.zeros(vals.shape, dtype=np.int32)
    mids = 0.5 * (sorted_cb[:-1] + sorted_cb[1:])
    return np.searchsorted(mids, vals, side="left").astype(np.int32)


def _lloyd_1d_weighted(u: np.ndarray, w: np.ndarray, k: int, max_iters: int = 150, tol: float = 1e-10) -> np.ndarray:
    """Exact 1-D weighted Lloyd-Max on sorted ascending unique values `u` with positive weights `w`.

    Uses Panter-Dite p(x)^(1/3) optimal companding density initialization so both dense modes and
    sparse tails receive rate-distortion optimal codeword placement.
    """
    n = u.size
    if n == 0 or k <= 0:
        return np.empty(0, dtype=np.float64)
    if n <= k:
        return u.copy()

    total_w = float(np.sum(w))
    if k == 1:
        return np.array([float(np.dot(w, u) / total_w)], dtype=np.float64)

    # Panter-Dite optimal point density: lambda(x) ~ p(x)^(1/3) -> bin mass ~ w^(1/3) * dx^(2/3).
    dx = np.empty(n, dtype=np.float64)
    dx[1:-1] = 0.5 * (u[2:] - u[:-2])
    dx[0] = u[1] - u[0]
    dx[-1] = u[-1] - u[-2]
    dx = np.maximum(dx, 1e-12)
    pd_mass = np.cbrt(np.maximum(w, 1e-30)) * np.power(dx, 2.0 / 3.0)
    cdf = np.cumsum(pd_mass)
    cdf /= cdf[-1]
    targets = np.linspace(0.0, 1.0, k)
    c = np.interp(targets, cdf, u)
    c[0] = u[0]
    c[-1] = u[-1]
    if np.any(np.diff(c) <= 0.0):
        c = np.linspace(u[0], u[-1], k, dtype=np.float64)

    prev_loss = math.inf
    for _ in range(max_iters):
        assign = _nearest_sorted_idx(c, u)
        w_sum = np.bincount(assign, weights=w, minlength=k)
        wu_sum = np.bincount(assign, weights=w * u, minlength=k)

        new_c = c.copy()
        non_empty = w_sum > 0.0
        new_c[non_empty] = wu_sum[non_empty] / w_sum[non_empty]

        # Split the highest-distortion cluster to revive any empty centroids.
        empty_ids = np.flatnonzero(~non_empty)
        if empty_ids.size > 0:
            err = w * (u - new_c[assign]) ** 2
            cl_err = np.bincount(assign, weights=err, minlength=k)
            for eid in empty_ids:
                order = np.argsort(cl_err)[::-1]
                placed = False
                for donor in order:
                    pts = np.flatnonzero(assign == donor)
                    if pts.size >= 2:
                        mid = pts.size // 2
                        lo_pts = pts[:mid]
                        hi_pts = pts[mid:]
                        new_c[donor] = float(np.dot(w[lo_pts], u[lo_pts]) / np.sum(w[lo_pts]))
                        new_c[eid] = float(np.dot(w[hi_pts], u[hi_pts]) / np.sum(w[hi_pts]))
                        cl_err[donor] *= 0.25
                        cl_err[eid] = cl_err[donor]
                        placed = True
                        break
                if not placed:
                    break
            new_c.sort()

        assign2 = _nearest_sorted_idx(new_c, u)
        loss = float(np.dot(w, (u - new_c[assign2]) ** 2))
        c = new_c
        if prev_loss - loss <= tol * max(1.0, prev_loss):
            break
        prev_loss = loss

    c.sort()
    return c


def _dedup_and_pad_f16(vals: np.ndarray, u_pool: np.ndarray, w_pool: np.ndarray, target_k: int) -> np.ndarray:
    """Round centroids to FP16, resolve any FP16 collisions by splitting highest weight-MSE clusters."""
    cb = np.unique(vals.astype(np.float16).astype(np.float64))
    if cb.size > target_k:
        cb = cb[:target_k]
    if u_pool.size <= target_k:
        return np.sort(u_pool.astype(np.float16))

    used_bits = set(cb.astype(np.float16).view(np.uint16).tolist())
    # If rounding collapsed two centroids to the same FP16 value, fill spare slots with highest-error points.
    while cb.size < target_k:
        assign = _nearest_sorted_idx(cb, u_pool)
        errs = w_pool * (u_pool - cb[assign]) ** 2
        order = np.argsort(errs)[::-1]
        added = False
        for pi in order:
            v16 = np.float16(u_pool[pi])
            bits = int(v16.view(np.uint16))
            if bits not in used_bits:
                used_bits.add(bits)
                cb = np.sort(np.append(cb, float(v16)))
                added = True
                break
        if not added:
            break
    return cb.astype(np.float16)


def _compute_plane_metrics(
    u: np.ndarray, cnt: np.ndarray, w_nnz: np.ndarray, cb_f16: np.ndarray
) -> dict[str, float]:
    """Compute exact scale-space and weight-space error metrics from unique-value histogram."""
    if u.size == 0:
        return {
            "mean_rel_scale_err": 0.0,
            "w_mean_rel_scale_err": 0.0,
            "p99_rel_scale_err": 0.0,
            "max_rel_scale_err": 0.0,
            "weight_rel_l2": 0.0,
            "weight_sqnr_db": float("inf"),
        }
    cb64 = np.sort(cb_f16.astype(np.float64))
    idx = _nearest_sorted_idx(cb64, u)
    q = cb64[idx]
    abs_err = np.abs(q - u)
    rel_err = abs_err / np.maximum(np.abs(u), 1e-30)

    total_cnt = float(np.sum(cnt))
    total_w = float(np.sum(w_nnz))
    mean_rel = float(np.dot(cnt, rel_err) / max(total_cnt, 1.0))
    w_mean_rel = float(np.dot(w_nnz, rel_err) / max(total_w, 1.0))
    max_rel = float(np.max(rel_err))

    # Weighted p99 relative scale error
    order = np.argsort(rel_err)
    cdf = np.cumsum(cnt[order]) / max(total_cnt, 1.0)
    p99_pos = int(np.searchsorted(cdf, 0.99, side="left"))
    p99_rel = float(rel_err[order[min(p99_pos, order.size - 1)]])

    sig_sq = float(np.dot(w_nnz, u * u))
    err_sq = float(np.dot(w_nnz, (q - u) ** 2))
    rel_l2 = math.sqrt(err_sq / max(sig_sq, 1e-30))
    sqnr_db = 10.0 * math.log10(max(sig_sq, 1e-30) / max(err_sq, 1e-30)) if err_sq > 0.0 else float("inf")
    return {
        "mean_rel_scale_err": mean_rel,
        "w_mean_rel_scale_err": w_mean_rel,
        "p99_rel_scale_err": p99_rel,
        "max_rel_scale_err": max_rel,
        "weight_rel_l2": rel_l2,
        "weight_sqnr_db": sqnr_db,
    }


def fit_plane_codebook(
    scales_f16: np.ndarray,
    nnz_counts: np.ndarray,
    importance: np.ndarray | None = None,
    n_entries: int = SCALE_CB_ENTRIES,
    refit_iters: int = 5,
    mode: str = "log_then_weight_refit",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit a 256-entry FP16 codebook for one (layer, plane) from block scales + trit nnz + expert importance.

    Returns:
        cb_f16: float16[256] sorted codebook entries (zero-padded if fewer than 256 distinct values).
        stats:  dict containing stage1 (log-scale Lloyd-Max) and stage2 (weight-space refit) error metrics.
    """
    sc = np.ascontiguousarray(scales_f16, dtype="<f2").reshape(-1)
    nnz = np.ascontiguousarray(nnz_counts, dtype=np.float64).reshape(-1)
    assert sc.size == nnz.size
    if importance is None:
        imp = np.ones(sc.size, dtype=np.float64)
    else:
        imp = np.ascontiguousarray(importance, dtype=np.float64).reshape(-1)
        assert imp.size == sc.size

    sc64 = sc.astype(np.float64)
    if not np.all(np.isfinite(sc64)):
        raise ValueError("non-finite FP16 scale encountered")

    active = (sc64 != 0.0) & (nnz > 0.0)
    has_zero = bool(np.any(~active))
    n_active = int(np.sum(active))
    if n_active == 0:
        cb = np.zeros(n_entries, dtype="<f2")
        return cb, {
            "n_blocks": int(sc.size),
            "n_active_blocks": 0,
            "n_unique_f16": 0,
            "stage1_log": _compute_plane_metrics(np.empty(0), np.empty(0), np.empty(0), cb),
            "stage2_refit": _compute_plane_metrics(np.empty(0), np.empty(0), np.empty(0), cb),
        }

    # Exact FP16 histogram collapse (zero sampling loss!)
    sc_act_u16 = sc[active].view("<u2")
    w_act = imp[active] * nnz[active]
    uniq_u16, inv = np.unique(sc_act_u16, return_inverse=True)
    uniq_f64 = uniq_u16.view("<f2").astype(np.float64)
    # Sort ascending by float value (handles negative scales if any in synthetic data)
    sort_ord = np.argsort(uniq_f64)
    uniq_f64 = uniq_f64[sort_ord]
    inv_map = np.empty_like(sort_ord)
    inv_map[sort_ord] = np.arange(sort_ord.size)
    inv_sorted = inv_map[inv]

    cnt_hist = np.bincount(inv_sorted, minlength=uniq_f64.size).astype(np.float64)
    w_hist = np.bincount(inv_sorted, weights=w_act, minlength=uniq_f64.size).astype(np.float64)

    k_avail = n_entries - (1 if has_zero else 0)

    def _fit_one_sign(u_s: np.ndarray, w_s: np.ndarray, k_s: int) -> tuple[np.ndarray, np.ndarray]:
        if u_s.size <= k_s:
            exact = u_s.astype(np.float16)
            return exact, exact
        # Stage 1: weighted 1-D Lloyd-Max on log(|scale|)
        log_u = np.log(np.abs(u_s))
        sgn = 1.0 if u_s[0] > 0.0 else -1.0
        if sgn < 0.0:
            # u_s is negative ascending -> |u_s| is descending -> reverse for ascending log_u
            log_u_asc = log_u[::-1]
            w_asc = w_s[::-1]
            c_log = _lloyd_1d_weighted(log_u_asc, w_asc, k_s, max_iters=80)
            c1_lin = -np.exp(c_log)[::-1]
        else:
            c_log = _lloyd_1d_weighted(log_u, w_s, k_s, max_iters=80)
            c1_lin = np.exp(c_log)

        cb_stage1 = _dedup_and_pad_f16(c1_lin, u_s, w_s, k_s)

        if mode == "log_lloyd":
            return cb_stage1, cb_stage1

        if mode == "weight_mse":
            c2 = _lloyd_1d_weighted(u_s, w_s, k_s, max_iters=80)
            cb_stage2 = _dedup_and_pad_f16(c2, u_s, w_s, k_s)
            return cb_stage1, cb_stage2

        # Default: `log_then_weight_refit`
        # Weight-space energy in log coordinates is w_s * s^2 * (d log s)^2; adding a small
        # relative-error tail floor (0.15 * u_med^2) keeps small scales tightly bounded while
        # focusing codewords on weight-space Frobenius error, followed by exact linear weight-space
        # centroid refitting sum(w_nnz * s) / sum(w_nnz).
        u_med = float(np.median(np.abs(u_s)))
        w_energy = w_s * (u_s * u_s + 0.15 * (u_med * u_med))
        if sgn < 0.0:
            c_e_log = _lloyd_1d_weighted(log_u[::-1], w_energy[::-1], k_s, max_iters=150)
            c_cur = -np.exp(c_e_log)[::-1]
        else:
            c_e_log = _lloyd_1d_weighted(log_u, w_energy, k_s, max_iters=150)
            c_cur = np.exp(c_e_log)
        for _ in range(max(1, refit_iters)):
            assign = _nearest_sorted_idx(c_cur, u_s)
            w_sum = np.bincount(assign, weights=w_s, minlength=c_cur.size)
            wu_sum = np.bincount(assign, weights=w_s * u_s, minlength=c_cur.size)
            nz_cl = w_sum > 0.0
            c_next = c_cur.copy()
            c_next[nz_cl] = wu_sum[nz_cl] / w_sum[nz_cl]
            if np.allclose(c_next, c_cur, rtol=1e-7, atol=1e-12):
                c_cur = c_next
                break
            c_cur = c_next
        cb_stage2 = _dedup_and_pad_f16(c_cur, u_s, w_s, k_s)
        return cb_stage1, cb_stage2

    pos_m = uniq_f64 > 0.0
    neg_m = uniq_f64 < 0.0
    parts_s1: list[np.ndarray] = []
    parts_s2: list[np.ndarray] = []
    if has_zero:
        parts_s1.append(np.array([0.0], dtype="<f2"))
        parts_s2.append(np.array([0.0], dtype="<f2"))

    if np.any(pos_m) and np.any(neg_m):
        w_pos = float(np.sum(w_hist[pos_m]))
        w_neg = float(np.sum(w_hist[neg_m]))
        k_pos = max(1, min(k_avail - 1, int(round(k_avail * w_pos / max(w_pos + w_neg, 1e-30)))))
        k_neg = k_avail - k_pos
        s1_n, s2_n = _fit_one_sign(uniq_f64[neg_m], w_hist[neg_m], k_neg)
        s1_p, s2_p = _fit_one_sign(uniq_f64[pos_m], w_hist[pos_m], k_pos)
        parts_s1.extend([s1_n, s1_p])
        parts_s2.extend([s2_n, s2_p])
    elif np.any(pos_m):
        s1_p, s2_p = _fit_one_sign(uniq_f64[pos_m], w_hist[pos_m], k_avail)
        parts_s1.append(s1_p)
        parts_s2.append(s2_p)
    else:
        s1_n, s2_n = _fit_one_sign(uniq_f64[neg_m], w_hist[neg_m], k_avail)
        parts_s1.append(s1_n)
        parts_s2.append(s2_n)

    def _finalize(parts: list[np.ndarray]) -> np.ndarray:
        raw = np.unique(np.concatenate(parts).astype("<f2"))
        if raw.size > n_entries:
            raw = raw[:n_entries]
        out = np.zeros(n_entries, dtype="<f2")
        # Keep index 0 = 0.0 if has_zero, followed by sorted entries
        if has_zero:
            nz_entries = raw[raw != 0.0]
            out[0] = np.float16(0.0)
            out[1 : 1 + nz_entries.size] = nz_entries
            if 1 + nz_entries.size < n_entries and nz_entries.size > 0:
                out[1 + nz_entries.size :] = nz_entries[-1]
        else:
            out[: raw.size] = raw
            if raw.size < n_entries:
                out[raw.size :] = raw[-1]
        return out

    cb1 = _finalize(parts_s1)
    cb2 = _finalize(parts_s2)

    m_s1 = _compute_plane_metrics(uniq_f64, cnt_hist, w_hist, cb1)
    m_s2 = _compute_plane_metrics(uniq_f64, cnt_hist, w_hist, cb2)
    return cb2, {
        "n_blocks": int(sc.size),
        "n_active_blocks": n_active,
        "n_unique_f16": int(uniq_f64.size),
        "stage1_log": m_s1,
        "stage2_refit": m_s2,
    }


def quantize_scales_1p(scales_f16: np.ndarray, nnz: np.ndarray, cb_f16: np.ndarray) -> np.ndarray:
    """Assign each 1-plane block to the codebook index minimizing exact weight-space error n_b * (c_k - s_b)^2."""
    sc = np.ascontiguousarray(scales_f16, dtype="<f2")
    cb64 = cb_f16.astype(np.float64)
    # Sort indices so searchsorted works even if cb has leading 0.0 before negative values
    order = np.argsort(cb64)
    cb_sorted = cb64[order]
    idx_sorted = _nearest_sorted_idx(cb_sorted, sc.astype(np.float64).reshape(-1))
    idx = order[idx_sorted].astype(np.uint8).reshape(sc.shape)
    # Map zero-nnz blocks to index of 0.0 if 0.0 is in the codebook
    zero_slots = np.flatnonzero(cb_f16 == 0.0)
    if zero_slots.size > 0:
        z_idx = np.uint8(zero_slots[0])
        idx = np.where((nnz == 0) | (sc == 0.0), z_idx, idx)
    return idx


def refit_two_plane_joint(
    s1_2p: np.ndarray,
    n1_2p: np.ndarray,
    s2_2p: np.ndarray,
    n2_2p: np.ndarray,
    gamma_2p: np.ndarray,
    imp_2p: np.ndarray,
    cb0_f16: np.ndarray,
    cb1_f16: np.ndarray,
    s1_1p: np.ndarray | None = None,
    n1_1p: np.ndarray | None = None,
    imp_1p: np.ndarray | None = None,
    joint_iters: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Alternating exact 2-plane weight-space refit accounting for cross-term gamma = t1 . t2.

    Minimizes: sum omega_e * [ n1*(c1 - s1)^2 + n2*(c2 - s2)^2 + 2*gamma*(c1 - s1)*(c2 - s2) ]
    (plus 1-plane blocks' n1*(c1 - s1)^2 when plane 0 codebook is shared across 1p and 2p experts).

    Returns (cb0_new, cb1_new, idx1_2p, idx2_2p, joint_metrics).
    """
    s1 = s1_2p.astype(np.float64).reshape(-1)
    n1 = n1_2p.astype(np.float64).reshape(-1)
    s2 = s2_2p.astype(np.float64).reshape(-1)
    n2 = n2_2p.astype(np.float64).reshape(-1)
    gm = gamma_2p.astype(np.float64).reshape(-1)
    w2 = imp_2p.astype(np.float64).reshape(-1)

    cb0 = cb0_f16.copy()
    cb1 = cb1_f16.copy()
    idx1 = quantize_scales_1p(s1_2p, n1_2p, cb0).reshape(-1)
    idx2 = quantize_scales_1p(s2_2p, n2_2p, cb1).reshape(-1)

    def _err2p(c1_v: np.ndarray, c2_v: np.ndarray) -> np.ndarray:
        d1 = c1_v - s1
        d2 = c2_v - s2
        return n1 * d1 * d1 + n2 * d2 * d2 + 2.0 * gm * d1 * d2

    sig2p_sq = float(np.sum(w2 * (n1 * s1 * s1 + n2 * s2 * s2 + 2.0 * gm * s1 * s2)))
    err_before = float(np.sum(w2 * _err2p(cb0[idx1].astype(np.float64), cb1[idx2].astype(np.float64))))

    has_1p = s1_1p is not None and s1_1p.size > 0
    if has_1p:
        s1_o = s1_1p.astype(np.float64).reshape(-1)
        n1_o = n1_1p.astype(np.float64).reshape(-1)
        w1_o = imp_1p.astype(np.float64).reshape(-1)

    for _ in range(joint_iters):
        # Step A: Given c1, compute effective target s2_eff = s2 - (gamma / n2) * (c1 - s1)
        c1_cur = cb0[idx1].astype(np.float64)
        c2_cur = cb1[idx2].astype(np.float64)
        s2_eff = np.where(n2 > 0.0, s2 - (gm / np.maximum(n2, 1.0)) * (c1_cur - s1), 0.0)
        ord1 = np.argsort(cb1.astype(np.float64))
        cand2 = ord1[_nearest_sorted_idx(cb1.astype(np.float64)[ord1], s2_eff)].astype(np.uint8)
        e_old = _err2p(c1_cur, c2_cur)
        e_new = _err2p(c1_cur, cb1[cand2].astype(np.float64))
        idx2 = np.where(e_new < e_old, cand2, idx2)

        # Update plane-2 codebook centroids with exact cross-term closed form
        w_n2 = w2 * n2
        num2 = np.bincount(idx2, weights=w2 * (n2 * s2 - gm * (c1_cur - s1)), minlength=SCALE_CB_ENTRIES)
        den2 = np.bincount(idx2, weights=w_n2, minlength=SCALE_CB_ENTRIES)
        cb1_cand = cb1.copy()
        upd2 = den2 > 0.0
        # Keep index 0 pinned to 0.0 if it was 0.0
        if cb1[0] == 0.0:
            upd2[0] = False
        cb1_cand[upd2] = (num2[upd2] / den2[upd2]).astype("<f2")
        # Accept updated cb1 only if total weighted 2p error does not increase
        if float(np.sum(w2 * _err2p(c1_cur, cb1_cand[idx2].astype(np.float64)))) <= float(
            np.sum(w2 * _err2p(c1_cur, cb1[idx2].astype(np.float64)))
        ):
            cb1 = cb1_cand

        # Step B: Given c2, compute effective target s1_eff = s1 - (gamma / n1) * (c2 - s2)
        c2_cur = cb1[idx2].astype(np.float64)
        c1_cur = cb0[idx1].astype(np.float64)
        s1_eff = np.where(n1 > 0.0, s1 - (gm / np.maximum(n1, 1.0)) * (c2_cur - s2), 0.0)
        ord0 = np.argsort(cb0.astype(np.float64))
        cand1 = ord0[_nearest_sorted_idx(cb0.astype(np.float64)[ord0], s1_eff)].astype(np.uint8)
        e_old = _err2p(c1_cur, c2_cur)
        e_new = _err2p(cb0[cand1].astype(np.float64), c2_cur)
        idx1 = np.where(e_new < e_old, cand1, idx1)

        # Update plane-1 codebook centroids (combining 1p + 2p blocks if shared)
        num1 = np.bincount(idx1, weights=w2 * (n1 * s1 - gm * (c2_cur - s2)), minlength=SCALE_CB_ENTRIES)
        den1 = np.bincount(idx1, weights=w2 * n1, minlength=SCALE_CB_ENTRIES)
        if has_1p:
            idx1_o = quantize_scales_1p(s1_1p, n1_1p, cb0).reshape(-1)
            num1 += np.bincount(idx1_o, weights=w1_o * n1_o * s1_o, minlength=SCALE_CB_ENTRIES)
            den1 += np.bincount(idx1_o, weights=w1_o * n1_o, minlength=SCALE_CB_ENTRIES)
        cb0_cand = cb0.copy()
        upd1 = den1 > 0.0
        if cb0[0] == 0.0:
            upd1[0] = False
        cb0_cand[upd1] = (num1[upd1] / den1[upd1]).astype("<f2")

        # Monotonicity check across all blocks using cb0
        tot_old = float(np.sum(w2 * _err2p(cb0[idx1].astype(np.float64), c2_cur)))
        tot_new = float(np.sum(w2 * _err2p(cb0_cand[idx1].astype(np.float64), c2_cur)))
        if has_1p:
            tot_old += float(np.sum(w1_o * n1_o * (cb0[idx1_o].astype(np.float64) - s1_o) ** 2))
            tot_new += float(np.sum(w1_o * n1_o * (cb0_cand[idx1_o].astype(np.float64) - s1_o) ** 2))
        if tot_new <= tot_old:
            cb0 = cb0_cand

    # Final exact greedy coordinate assignment pass for every 2p block
    c1_f = cb0[idx1].astype(np.float64)
    c2_f = cb1[idx2].astype(np.float64)
    s2_eff = np.where(n2 > 0.0, s2 - (gm / np.maximum(n2, 1.0)) * (c1_f - s1), 0.0)
    ord1 = np.argsort(cb1.astype(np.float64))
    cand2 = ord1[_nearest_sorted_idx(cb1.astype(np.float64)[ord1], s2_eff)].astype(np.uint8)
    idx2 = np.where(_err2p(c1_f, cb1[cand2].astype(np.float64)) < _err2p(c1_f, c2_f), cand2, idx2)

    err_after = float(np.sum(w2 * _err2p(cb0[idx1].astype(np.float64), cb1[idx2].astype(np.float64))))
    metrics = {
        "n_2p_blocks": int(s1.size),
        "joint_rel_l2_before": math.sqrt(max(err_before, 0.0) / max(sig2p_sq, 1e-30)),
        "joint_rel_l2_after": math.sqrt(max(err_after, 0.0) / max(sig2p_sq, 1e-30)),
        "joint_sqnr_db_before": 10.0 * math.log10(max(sig2p_sq, 1e-30) / max(err_before, 1e-30))
        if err_before > 0.0
        else float("inf"),
        "joint_sqnr_db_after": 10.0 * math.log10(max(sig2p_sq, 1e-30) / max(err_after, 1e-30))
        if err_after > 0.0
        else float("inf"),
    }
    return cb0, cb1, idx1.reshape(s1_2p.shape), idx2.reshape(s2_2p.shape), metrics


# ---------------------------------------------------------------- Importance Weight Loader
def load_importance_weights(path: Path | None, n_layers: int, n_experts: int, min_ratio: float = 1e-3) -> np.ndarray:
    """Load optional per-(layer, expert) importance weights [n_layers, n_experts] f64 (strictly positive)."""
    if path is None:
        return np.ones((n_layers, n_experts), dtype=np.float64)
    p = Path(path)
    raw = p.read_bytes()
    arr: np.ndarray | None = None
    if len(raw) >= 32 and raw[:8] == HEAT_MAGIC:
        # TFHEAT01 persistent heat file from engine/vulkan_m1/perf_runtime.zig
        counts = np.frombuffer(raw[32:], dtype="<u8")
        if counts.size >= n_layers * n_experts:
            arr = counts[: n_layers * n_experts].reshape(n_layers, n_experts).astype(np.float64)
    elif p.suffix == ".npy":
        arr = np.load(p).astype(np.float64)
    elif p.suffix == ".json":
        obj = json.loads(raw.decode("utf-8"))
        if isinstance(obj, list):
            arr = np.array(obj, dtype=np.float64)
        elif isinstance(obj, dict):
            arr = np.ones((n_layers, n_experts), dtype=np.float64)
            for k_l, v_l in obj.items():
                li = int(k_l)
                if 0 <= li < n_layers:
                    if isinstance(v_l, list):
                        arr[li, : min(len(v_l), n_experts)] = np.array(v_l[:n_experts], dtype=np.float64)
                    elif isinstance(v_l, dict):
                        for k_e, v_e in v_l.items():
                            ei = int(k_e)
                            if 0 <= ei < n_experts:
                                arr[li, ei] = float(v_e)
    elif p.suffix in (".pt", ".pth"):
        import torch

        obj = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            for key in ("importance", "expert_importance", "mass", "heat", "routing_mass", "weights"):
                if key in obj:
                    obj = obj[key]
                    break
        arr = np.asarray(obj, dtype=np.float64)
    else:
        raise ValueError(f"unsupported importance file format: {p}")

    assert arr is not None
    if arr.shape[0] < n_layers:
        pad = np.ones((n_layers - arr.shape[0], n_experts), dtype=np.float64)
        arr = np.concatenate([arr[:, :n_experts], pad], axis=0)
    arr = np.maximum(arr[:n_layers, :n_experts], 0.0)
    # Floor zero entries per layer at min_ratio * mean_pos so unseen experts stay well-represented
    for li in range(n_layers):
        pos = arr[li] > 0.0
        if np.any(pos):
            floor_v = float(np.mean(arr[li, pos])) * min_ratio
            arr[li] = np.maximum(arr[li], floor_v)
        else:
            arr[li] = 1.0
    return arr


# ---------------------------------------------------------------- Pack Header / Index helpers
def parse_pack_header(hdr: bytes) -> dict[str, Any]:
    assert len(hdr) >= HEADER_BYTES
    magic, ver, n_layers, n_experts, d_model, d_ff, align = struct.unpack_from("<8sIIIIII", hdr, 0)
    if magic != MAGIC or ver != VERSION:
        raise ValueError(f"bad pack magic/version: {magic!r} v{ver}")
    index_off, index_bytes, data_off, file_bytes = struct.unpack_from("<QQQQ", hdr, 32)
    lm9 = struct.unpack_from("<9f", hdr, 64)
    lm16 = struct.unpack_from("<16f", hdr, 100)
    rot_in_dim, rot_mid_dim, rot_in_off, rot_mid_off = struct.unpack_from("<IIQQ", hdr, 164)
    source_sig = hdr[188:220]
    flags, kept_entries = struct.unpack_from("<II", hdr, 220)
    scale_cb_off, scale_cb_planes = struct.unpack_from("<QI", hdr, 228)
    return {
        "n_layers": n_layers,
        "n_experts": n_experts,
        "d_model": d_model,
        "d_ff": d_ff,
        "alignment": align,
        "index_off": index_off,
        "index_bytes": index_bytes,
        "data_off": data_off,
        "file_bytes": file_bytes,
        "lm9": lm9,
        "lm16": lm16,
        "rot_in_dim": rot_in_dim,
        "rot_mid_dim": rot_mid_dim,
        "rot_in_off": rot_in_off,
        "rot_mid_off": rot_mid_off,
        "source_sig": source_sig,
        "flags": flags,
        "kept_entries": kept_entries,
        "scale_cb_off": scale_cb_off,
        "scale_cb_planes": scale_cb_planes,
    }


def write_pack_header(meta: dict[str, Any]) -> bytearray:
    hdr = bytearray(HEADER_BYTES)
    struct.pack_into(
        "<8sIIIIII",
        hdr,
        0,
        MAGIC,
        VERSION,
        meta["n_layers"],
        meta["n_experts"],
        meta["d_model"],
        meta["d_ff"],
        meta["alignment"],
    )
    struct.pack_into(
        "<QQQQ", hdr, 32, meta["index_off"], meta["index_bytes"], meta["data_off"], meta["file_bytes"]
    )
    struct.pack_into("<9f", hdr, 64, *meta["lm9"])
    struct.pack_into("<16f", hdr, 100, *meta["lm16"])
    struct.pack_into(
        "<IIQQ", hdr, 164, meta["rot_in_dim"], meta["rot_mid_dim"], meta["rot_in_off"], meta["rot_mid_off"]
    )
    hdr[188:220] = meta["source_sig"]
    struct.pack_into("<II", hdr, 220, meta["flags"], meta["kept_entries"])
    struct.pack_into("<QI", hdr, 228, meta.get("scale_cb_off", 0), meta.get("scale_cb_planes", 0))
    return hdr


def parse_pack_index(index_raw: bytes, n_entries: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i in range(n_entries):
        off, gu_b, dn_b, gu_g, dn_g, gu_r, dn_r, sc_off = struct.unpack_from("<QIIBBBBI", index_raw, i * INDEX_ENTRY)
        out.append(
            {
                "off": off,
                "gu_bytes": gu_b,
                "dn_bytes": dn_b,
                "gu_gear": gu_g,
                "dn_gear": dn_g,
                "gu_rank": gu_r,
                "dn_rank": dn_r,
                "sc_off": sc_off,
                "absent": gu_g == ABSENT_GEAR,
            }
        )
    return out


def sidecar_bytes_for_ranks(d_model: int, d_ff: int, gu_r: int, dn_r: int) -> int:
    total = 0
    if gu_r > 0:
        total += (2 * d_ff) * (gu_r // 8) + d_model * (gu_r // 8) + gu_r * 2
    if dn_r > 0:
        total += d_model * (dn_r // 2) + dn_r * (d_ff // 2) + dn_r * 4
    return total


# ---------------------------------------------------------------- Pack Transcoder (`experts_ts.bin` -> CB8)
def transcode_pack(
    in_pack: Path,
    out_pack: Path,
    out_ref_pack: Path | None = None,
    use_bitcos: bool | None = None,
    importance_path: Path | None = None,
    load_cb_path: Path | None = None,
    save_cb_path: Path | None = None,
    report_json: Path | None = None,
    refit_iters: int = 5,
    joint_iters: int = 3,
    mode: str = "log_then_weight_refit",
    verify_samples: int = 2,
) -> dict[str, Any]:
    """Fit per-layer-per-plane 8-bit FP16 scale codebooks on an existing `experts_ts.bin` and write CB8 pack."""
    t0 = time.time()
    in_size = in_pack.stat().st_size
    with open(in_pack, "rb") as fin:
        hdr_raw = fin.read(HEADER_BYTES)
        meta = parse_pack_header(hdr_raw)
        if meta["file_bytes"] != in_size:
            raise ValueError(f"pack size mismatch: header={meta['file_bytes']} actual={in_size}")
        if (meta["flags"] & HAS_SCALE_CB8_FLAG) != 0:
            raise ValueError("input pack is already scale-cb8 encoded")

        fin.seek(meta["index_off"])
        idx_raw = fin.read(meta["index_bytes"])
        n_layers = meta["n_layers"]
        n_experts = meta["n_experts"]
        d_model = meta["d_model"]
        d_ff = meta["d_ff"]
        entries = parse_pack_index(idx_raw, n_layers * n_experts)

        signs_in = b""
        if meta["rot_in_off"]:
            fin.seek(meta["rot_in_off"])
            signs_in = fin.read(meta["rot_in_dim"])
        signs_mid = b""
        if meta["rot_mid_off"]:
            fin.seek(meta["rot_mid_off"])
            signs_mid = fin.read(meta["rot_mid_dim"])

        in_has_bitcos = bool(meta["flags"] & HAS_BITCOS_FLAG)
        out_bitcos = in_has_bitcos if use_bitcos is None else bool(use_bitcos)
        imp_mat = load_importance_weights(importance_path, n_layers, n_experts)

        loaded_cb: np.ndarray | None = None
        if load_cb_path is not None:
            loaded_cb = np.load(load_cb_path)["codebooks"].astype("<f2")
            assert loaded_cb.shape == (n_layers, SCALE_CB_PLANES, SCALE_CB_ENTRIES)

        codebooks = np.zeros((n_layers, SCALE_CB_PLANES, SCALE_CB_ENTRIES), dtype="<f2")
        layer_reports: list[dict[str, Any]] = []

        # Output layout: header(4096) + index + rot_in + rot_mid + align2(scale_cb) + align4096(records)
        index_off = HEADER_BYTES
        index_bytes = n_layers * n_experts * INDEX_ENTRY
        pos = index_off + index_bytes
        rin_off = pos if meta["rot_in_dim"] > 0 else 0
        pos += len(signs_in)
        rmid_off = pos if meta["rot_mid_dim"] > 0 else 0
        pos += len(signs_mid)
        if pos & 1:
            pos += 1
        cb_off = pos
        cb_bytes = n_layers * SCALE_CB_PLANES * SCALE_CB_ENTRIES * 2
        data_off = _align(cb_off + cb_bytes, meta["alignment"])

        out_pack.parent.mkdir(parents=True, exist_ok=True)
        out_tmp = Path(str(out_pack) + ".tmp")
        ref_tmp = Path(str(out_ref_pack) + ".tmp") if out_ref_pack is not None else None
        if out_ref_pack is not None:
            out_ref_pack.parent.mkdir(parents=True, exist_ok=True)

        out_index = bytearray(index_bytes)
        ref_index = bytearray(index_bytes) if out_ref_pack is not None else None
        ref_data_off = _align((rmid_off + len(signs_mid)) if rmid_off else (rin_off + len(signs_in) if rin_off else index_off + index_bytes), meta["alignment"])

        fout = open(out_tmp, "wb")
        fref = open(ref_tmp, "wb") if ref_tmp is not None else None
        try:
            fout.write(b"\0" * data_off)
            out_off = data_off
            if fref is not None:
                fref.write(b"\0" * ref_data_off)
            ref_off = ref_data_off

            total_1p = 0
            total_2p = 0
            total_sc = 0
            total_absent = 0

            for li in range(n_layers):
                # Pass 1 on layer `li`: collect scales, nnz, and 2p cross-terms for every present expert
                s1_1p_list: list[np.ndarray] = []
                n1_1p_list: list[np.ndarray] = []
                w1_1p_list: list[np.ndarray] = []

                s1_2p_list: list[np.ndarray] = []
                n1_2p_list: list[np.ndarray] = []
                s2_2p_list: list[np.ndarray] = []
                n2_2p_list: list[np.ndarray] = []
                gm_2p_list: list[np.ndarray] = []
                w_2p_list: list[np.ndarray] = []

                present_es: list[int] = []
                for e in range(n_experts):
                    ent = entries[li * n_experts + e]
                    if ent["absent"]:
                        total_absent += 1
                        continue
                    present_es.append(e)
                    w_e = float(imp_mat[li, e])
                    fin.seek(ent["off"])
                    gu_raw = fin.read(ent["gu_bytes"])
                    dn_raw = fin.read(ent["dn_bytes"])

                    if ent["gu_gear"] == GEAR_PTQ2_0:
                        for raw in (gu_raw, dn_raw):
                            b56 = np.frombuffer(raw, np.uint8).reshape(-1, 56)
                            s1 = ptq1_block_scales_f16(b56[:, :28])
                            n1 = ptq1_block_nnz(b56[:, :28])
                            s2 = ptq1_block_scales_f16(b56[:, 28:])
                            n2 = ptq1_block_nnz(b56[:, 28:])
                            gm = ptq2_block_gamma(b56)
                            s1_2p_list.append(s1)
                            n1_2p_list.append(n1)
                            s2_2p_list.append(s2)
                            n2_2p_list.append(n2)
                            gm_2p_list.append(gm)
                            w_2p_list.append(np.full(s1.size, w_e, dtype=np.float64))
                    elif ent["gu_gear"] == GEAR_PTQ1_0:
                        for raw in (gu_raw, dn_raw):
                            b28 = np.frombuffer(raw, np.uint8).reshape(-1, 28)
                            s1 = ptq1_block_scales_f16(b28)
                            n1 = ptq1_block_nnz(b28)
                            s1_1p_list.append(s1)
                            n1_1p_list.append(n1)
                            w1_1p_list.append(np.full(s1.size, w_e, dtype=np.float64))
                    elif ent["gu_gear"] == GEAR_BITCOS1_0:
                        for raw, r_cnt, c_cnt in ((gu_raw, 2 * d_ff, d_model), (dn_raw, d_model, d_ff)):
                            s1, n1 = bitcos1_matrix_scales_and_nnz(raw, r_cnt, c_cnt)
                            s1_1p_list.append(s1)
                            n1_1p_list.append(n1)
                            w1_1p_list.append(np.full(s1.size, w_e, dtype=np.float64))
                    else:
                        raise ValueError(f"unsupported input gear {ent['gu_gear']} at L{li}.e{e}")

                has_1p = len(s1_1p_list) > 0
                has_2p = len(s1_2p_list) > 0
                s1_1p_all = np.concatenate(s1_1p_list) if has_1p else np.empty(0, dtype="<f2")
                n1_1p_all = np.concatenate(n1_1p_list) if has_1p else np.empty(0, dtype=np.uint8)
                w1_1p_all = np.concatenate(w1_1p_list) if has_1p else np.empty(0, dtype=np.float64)

                s1_2p_all = np.concatenate(s1_2p_list) if has_2p else np.empty(0, dtype="<f2")
                n1_2p_all = np.concatenate(n1_2p_list) if has_2p else np.empty(0, dtype=np.uint8)
                s2_2p_all = np.concatenate(s2_2p_list) if has_2p else np.empty(0, dtype="<f2")
                n2_2p_all = np.concatenate(n2_2p_list) if has_2p else np.empty(0, dtype=np.uint8)
                gm_2p_all = np.concatenate(gm_2p_list) if has_2p else np.empty(0, dtype=np.int16)
                w_2p_all = np.concatenate(w_2p_list) if has_2p else np.empty(0, dtype=np.float64)

                s1_comb = np.concatenate([s1_1p_all, s1_2p_all])
                n1_comb = np.concatenate([n1_1p_all, n1_2p_all])
                w1_comb = np.concatenate([w1_1p_all, w_2p_all])

                if loaded_cb is not None:
                    cb0 = loaded_cb[li, 0].copy()
                    cb1 = loaded_cb[li, 1].copy()
                    # Compute stats against loaded codebook
                    _, p0_stats = fit_plane_codebook(s1_comb, n1_comb, w1_comb, refit_iters=0, mode="log_lloyd")
                    p1_stats = None
                    joint_stats = None
                else:
                    cb0, p0_stats = fit_plane_codebook(
                        s1_comb, n1_comb, w1_comb, refit_iters=refit_iters, mode=mode
                    )
                    if has_2p:
                        cb1, p1_stats = fit_plane_codebook(
                            s2_2p_all, n2_2p_all, w_2p_all, refit_iters=refit_iters, mode=mode
                        )
                        if joint_iters > 0 and mode != "log_lloyd":
                            cb0, cb1, _, _, joint_stats = refit_two_plane_joint(
                                s1_2p_all,
                                n1_2p_all,
                                s2_2p_all,
                                n2_2p_all,
                                gm_2p_all,
                                w_2p_all,
                                cb0,
                                cb1,
                                s1_1p=s1_1p_all if has_1p else None,
                                n1_1p=n1_1p_all if has_1p else None,
                                imp_1p=w1_1p_all if has_1p else None,
                                joint_iters=joint_iters,
                            )
                        else:
                            joint_stats = None
                    else:
                        cb1 = cb0.copy()
                        p1_stats = None
                        joint_stats = None

                codebooks[li, 0] = cb0
                codebooks[li, 1] = cb1

                lrep: dict[str, Any] = {
                    "layer": li,
                    "n_present": len(present_es),
                    "p0": p0_stats,
                }
                if p1_stats is not None:
                    lrep["p1"] = p1_stats
                if joint_stats is not None:
                    lrep["joint_2p"] = joint_stats
                layer_reports.append(lrep)

                # Pass 2 on layer `li`: encode and write records (and optional reference pack + verify samples)
                sample_set = set(present_es[:verify_samples] + present_es[-verify_samples:]) if verify_samples > 0 else set()
                for e in range(n_experts):
                    ent = entries[li * n_experts + e]
                    idx_pos = (li * n_experts + e) * INDEX_ENTRY
                    if ent["absent"]:
                        struct.pack_into("<QIIBB6x", out_index, idx_pos, 0, 0, 0, ABSENT_GEAR, ABSENT_GEAR)
                        if ref_index is not None:
                            struct.pack_into("<QIIBB6x", ref_index, idx_pos, 0, 0, 0, ABSENT_GEAR, ABSENT_GEAR)
                        continue

                    fin.seek(ent["off"])
                    gu_raw = fin.read(ent["gu_bytes"])
                    dn_raw = fin.read(ent["dn_bytes"])
                    sc_bytes = sidecar_bytes_for_ranks(d_model, d_ff, ent["gu_rank"], ent["dn_rank"])
                    sc_raw = b""
                    if sc_bytes > 0:
                        fin.seek(ent["off"] + ent["sc_off"])
                        sc_raw = fin.read(sc_bytes)
                        total_sc += 1

                    if ent["gu_gear"] == GEAR_PTQ2_0:
                        total_2p += 1
                        gu_b56 = np.frombuffer(gu_raw, np.uint8).reshape(-1, 56)
                        dn_b56 = np.frombuffer(dn_raw, np.uint8).reshape(-1, 56)
                        # Exact joint assignment for every 2p block
                        gu_i0, gu_i1 = _assign_2p_blocks(gu_b56, cb0, cb1, joint_iters > 0 and mode != "log_lloyd")
                        dn_i0, dn_i1 = _assign_2p_blocks(dn_b56, cb0, cb1, joint_iters > 0 and mode != "log_lloyd")

                        out_gu = encode_ptq2_cb8_from_ptq2(gu_raw, gu_i0, gu_i1, 2 * d_ff, d_model)
                        out_dn = encode_ptq2_cb8_from_ptq2(dn_raw, dn_i0, dn_i1, d_model, d_ff)
                        out_gear = GEAR_PTQ2_CB8

                        ref_gu = replace_ptq2_scales(gu_raw, cb0[gu_i0], cb1[gu_i1])
                        ref_dn = replace_ptq2_scales(dn_raw, cb0[dn_i0], cb1[dn_i1])
                        ref_gear = GEAR_PTQ2_0
                    else:
                        total_1p += 1
                        if ent["gu_gear"] == GEAR_PTQ1_0:
                            gu_b28 = np.frombuffer(gu_raw, np.uint8).reshape(-1, 28)
                            dn_b28 = np.frombuffer(dn_raw, np.uint8).reshape(-1, 28)
                            gu_i0 = quantize_scales_1p(ptq1_block_scales_f16(gu_b28), ptq1_block_nnz(gu_b28), cb0)
                            dn_i0 = quantize_scales_1p(ptq1_block_scales_f16(dn_b28), ptq1_block_nnz(dn_b28), cb0)
                            if out_bitcos:
                                out_gu = encode_bitcos1_from_ptq1(gu_raw, 2 * d_ff, d_model, cb8_idx=gu_i0)
                                out_dn = encode_bitcos1_from_ptq1(dn_raw, d_model, d_ff, cb8_idx=dn_i0)
                                out_gear = GEAR_BITCOS1_CB8
                                ref_gu = encode_bitcos1_from_ptq1(replace_ptq1_scales(gu_raw, cb0[gu_i0]), 2 * d_ff, d_model)
                                ref_dn = encode_bitcos1_from_ptq1(replace_ptq1_scales(dn_raw, cb0[dn_i0]), d_model, d_ff)
                                ref_gear = GEAR_BITCOS1_0
                            else:
                                out_gu = encode_ptq1_cb8_from_ptq1(gu_raw, gu_i0, 2 * d_ff, d_model)
                                out_dn = encode_ptq1_cb8_from_ptq1(dn_raw, dn_i0, d_model, d_ff)
                                out_gear = GEAR_PTQ1_CB8
                                ref_gu = replace_ptq1_scales(gu_raw, cb0[gu_i0])
                                ref_dn = replace_ptq1_scales(dn_raw, cb0[dn_i0])
                                ref_gear = GEAR_PTQ1_0
                        else:
                            # Input is GEAR_BITCOS1_0
                            gu_s, gu_n = bitcos1_matrix_scales_and_nnz(gu_raw, 2 * d_ff, d_model)
                            dn_s, dn_n = bitcos1_matrix_scales_and_nnz(dn_raw, d_model, d_ff)
                            gu_i0 = quantize_scales_1p(gu_s, gu_n, cb0)
                            dn_i0 = quantize_scales_1p(dn_s, dn_n, cb0)
                            if not out_bitcos:
                                raise ValueError("transcoding bitcos1_0 -> non-bitcos ptq1_cb8 is not supported; pass --bitcos")
                            out_gu = encode_bitcos1_cb8_from_bitcos1(gu_raw, gu_i0, 2 * d_ff, d_model)
                            out_dn = encode_bitcos1_cb8_from_bitcos1(dn_raw, dn_i0, d_model, d_ff)
                            out_gear = GEAR_BITCOS1_CB8
                            ref_gu = replace_bitcos1_scales(gu_raw, cb0[gu_i0], 2 * d_ff, d_model)
                            ref_dn = replace_bitcos1_scales(dn_raw, cb0[dn_i0], d_model, d_ff)
                            ref_gear = GEAR_BITCOS1_0

                    if e in sample_set:
                        # Verify 0-bit diff between CB8 decode and FP16 reference decode
                        w_gu_cb = decode_matrix_any(out_gu, out_gear, 2 * d_ff, d_model, cb0, cb1)
                        w_gu_rf = decode_matrix_any(ref_gu, ref_gear, 2 * d_ff, d_model)
                        w_dn_cb = decode_matrix_any(out_dn, out_gear, d_model, d_ff, cb0, cb1)
                        w_dn_rf = decode_matrix_any(ref_dn, ref_gear, d_model, d_ff)
                        assert np.array_equal(w_gu_cb.view(np.uint32), w_gu_rf.view(np.uint32)), f"CB8 gu mismatch L{li}.e{e}"
                        assert np.array_equal(w_dn_cb.view(np.uint32), w_dn_rf.view(np.uint32)), f"CB8 dn mismatch L{li}.e{e}"

                    out_sc_off = (len(out_gu) + len(out_dn)) if sc_raw else 0
                    struct.pack_into(
                        "<QIIBBBBI",
                        out_index,
                        idx_pos,
                        out_off,
                        len(out_gu),
                        len(out_dn),
                        out_gear,
                        out_gear,
                        ent["gu_rank"],
                        ent["dn_rank"],
                        out_sc_off,
                    )
                    rec_len = len(out_gu) + len(out_dn) + len(sc_raw)
                    rec_pad = _align(rec_len, meta["alignment"]) - rec_len
                    fout.write(out_gu)
                    fout.write(out_dn)
                    if sc_raw:
                        fout.write(sc_raw)
                    if rec_pad:
                        fout.write(b"\0" * rec_pad)
                    out_off += rec_len + rec_pad

                    if fref is not None and ref_index is not None:
                        ref_sc_off = (len(ref_gu) + len(ref_dn)) if sc_raw else 0
                        struct.pack_into(
                            "<QIIBBBBI",
                            ref_index,
                            idx_pos,
                            ref_off,
                            len(ref_gu),
                            len(ref_dn),
                            ref_gear,
                            ref_gear,
                            ent["gu_rank"],
                            ent["dn_rank"],
                            ref_sc_off,
                        )
                        rlen = len(ref_gu) + len(ref_dn) + len(sc_raw)
                        rpad = _align(rlen, meta["alignment"]) - rlen
                        fref.write(ref_gu)
                        fref.write(ref_dn)
                        if sc_raw:
                            fref.write(sc_raw)
                        if rpad:
                            fref.write(b"\0" * rpad)
                        ref_off += rlen + rpad

            # Finalize CB8 pack header + index + signs + codebooks
            out_flags = (
                (HAS_ABSENT_FLAG if total_absent > 0 else 0)
                | (HAS_SIDECARS_FLAG if total_sc > 0 else 0)
                | (HAS_BITCOS_FLAG if (out_bitcos and total_1p > 0) else 0)
                | HAS_SCALE_CB8_FLAG
            )
            out_sig = hashlib.sha256(meta["source_sig"] + codebooks.tobytes()).digest()
            out_meta = dict(meta)
            out_meta.update(
                {
                    "index_off": index_off,
                    "index_bytes": index_bytes,
                    "data_off": data_off,
                    "file_bytes": out_off,
                    "rot_in_off": rin_off,
                    "rot_mid_off": rmid_off,
                    "source_sig": out_sig,
                    "flags": out_flags,
                    "kept_entries": (total_1p + total_2p) if total_absent > 0 else 0,
                    "scale_cb_off": cb_off,
                    "scale_cb_planes": SCALE_CB_PLANES,
                }
            )
            fout.seek(0)
            fout.write(write_pack_header(out_meta))
            fout.write(out_index)
            if signs_in:
                fout.write(signs_in)
            if signs_mid:
                fout.write(signs_mid)
            if fout.tell() < cb_off:
                fout.write(b"\0" * (cb_off - fout.tell()))
            fout.write(np.ascontiguousarray(codebooks, dtype="<f2").tobytes())
            fout.flush()
            os.fsync(fout.fileno())

            if fref is not None and ref_index is not None:
                ref_flags = (
                    (HAS_ABSENT_FLAG if total_absent > 0 else 0)
                    | (HAS_SIDECARS_FLAG if total_sc > 0 else 0)
                    | (HAS_BITCOS_FLAG if (out_bitcos and total_1p > 0) else 0)
                )
                ref_meta = dict(meta)
                ref_meta.update(
                    {
                        "index_off": index_off,
                        "index_bytes": index_bytes,
                        "data_off": ref_data_off,
                        "file_bytes": ref_off,
                        "rot_in_off": rin_off,
                        "rot_mid_off": rmid_off,
                        "source_sig": out_sig,
                        "flags": ref_flags,
                        "kept_entries": (total_1p + total_2p) if total_absent > 0 else 0,
                        "scale_cb_off": 0,
                        "scale_cb_planes": 0,
                    }
                )
                fref.seek(0)
                fref.write(write_pack_header(ref_meta))
                fref.write(ref_index)
                if signs_in:
                    fref.write(signs_in)
                if signs_mid:
                    fref.write(signs_mid)
                fref.flush()
                os.fsync(fref.fileno())
        finally:
            fout.close()
            if fref is not None:
                fref.close()

    os.replace(out_tmp, out_pack)
    if ref_tmp is not None and out_ref_pack is not None:
        os.replace(ref_tmp, out_ref_pack)

    if save_cb_path is not None:
        save_cb_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(save_cb_path, codebooks=codebooks)

    # Aggregate summary
    p0_means = [r["p0"]["stage2_refit"]["mean_rel_scale_err"] for r in layer_reports if r["p0"]["n_active_blocks"] > 0]
    p0_maxs = [r["p0"]["stage2_refit"]["max_rel_scale_err"] for r in layer_reports if r["p0"]["n_active_blocks"] > 0]
    p0_l2s = [r["p0"]["stage2_refit"]["weight_rel_l2"] for r in layer_reports if r["p0"]["n_active_blocks"] > 0]
    summary = {
        "in_pack": str(in_pack),
        "out_pack": str(out_pack),
        "out_ref_pack": str(out_ref_pack) if out_ref_pack else None,
        "in_bytes": in_size,
        "out_bytes": out_off,
        "saved_bytes": in_size - out_off,
        "saved_mib": (in_size - out_off) / (1024.0 * 1024.0),
        "bitcos": out_bitcos,
        "mode": mode,
        "refit_iters": refit_iters,
        "joint_iters": joint_iters,
        "total_1p": total_1p,
        "total_2p": total_2p,
        "total_sidecars": total_sc,
        "total_absent": total_absent,
        "p0_mean_rel_scale_err_avg": float(np.mean(p0_means)) if p0_means else 0.0,
        "p0_max_rel_scale_err_worst": float(np.max(p0_maxs)) if p0_maxs else 0.0,
        "p0_weight_rel_l2_avg": float(np.mean(p0_l2s)) if p0_l2s else 0.0,
        "elapsed_s": round(time.time() - t0, 2),
        "layers": layer_reports,
    }
    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(summary, indent=2))
    return summary


def _assign_2p_blocks(
    b56: np.ndarray, cb0: np.ndarray, cb1: np.ndarray, use_joint: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Assign optimal (idx0, idx1) for every 56-byte ptq2_0 block using exact 2-plane weight-space error."""
    s1 = ptq1_block_scales_f16(b56[:, :28])
    n1 = ptq1_block_nnz(b56[:, :28])
    s2 = ptq1_block_scales_f16(b56[:, 28:])
    n2 = ptq1_block_nnz(b56[:, 28:])
    i0 = quantize_scales_1p(s1, n1, cb0)
    i1 = quantize_scales_1p(s2, n2, cb1)
    if not use_joint:
        return i0, i1

    gm = ptq2_block_gamma(b56).astype(np.float64)
    s1f = s1.astype(np.float64)
    n1f = n1.astype(np.float64)
    s2f = s2.astype(np.float64)
    n2f = n2.astype(np.float64)
    cb0f = cb0.astype(np.float64)
    cb1f = cb1.astype(np.float64)
    ord0 = np.argsort(cb0f)
    ord1 = np.argsort(cb1f)

    def _e(c1v: np.ndarray, c2v: np.ndarray) -> np.ndarray:
        d1 = c1v - s1f
        d2 = c2v - s2f
        return n1f * d1 * d1 + n2f * d2 * d2 + 2.0 * gm * d1 * d2

    for _ in range(2):
        c1 = cb0f[i0]
        c2 = cb1f[i1]
        s2_eff = np.where(n2f > 0.0, s2f - (gm / np.maximum(n2f, 1.0)) * (c1 - s1f), 0.0)
        cand1 = ord1[_nearest_sorted_idx(cb1f[ord1], s2_eff)].astype(np.uint8)
        i1 = np.where(_e(c1, cb1f[cand1]) < _e(c1, c2), cand1, i1)

        c2 = cb1f[i1]
        s1_eff = np.where(n1f > 0.0, s1f - (gm / np.maximum(n1f, 1.0)) * (c2 - s2f), 0.0)
        cand0 = ord0[_nearest_sorted_idx(cb0f[ord0], s1_eff)].astype(np.uint8)
        i0 = np.where(_e(cb0f[cand0], c2) < _e(c1, c2), cand0, i0)
    return i0, i1


# ---------------------------------------------------------------- Pure-Python GGUF Reader / Streaming Converter
_GGUF_SCALAR_SIZES = {
    0: 1,  # UINT8
    1: 1,  # INT8
    2: 2,  # UINT16
    3: 2,  # INT16
    4: 4,  # UINT32
    5: 4,  # INT32
    6: 4,  # FLOAT32
    7: 1,  # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


def _gguf_read_str(f) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", errors="replace")


def _gguf_read_val(f, vtype: int) -> Any:
    if vtype == 8:  # STRING
        return _gguf_read_str(f)
    if vtype == 9:  # ARRAY
        elem_t, n = struct.unpack("<IQ", f.read(12))
        if elem_t in _GGUF_SCALAR_SIZES:
            f.seek(n * _GGUF_SCALAR_SIZES[elem_t], os.SEEK_CUR)
            return None
        for _ in range(n):
            _gguf_read_val(f, elem_t)
        return None
    if vtype in _GGUF_SCALAR_SIZES:
        raw = f.read(_GGUF_SCALAR_SIZES[vtype])
        if vtype == 4:
            return struct.unpack("<I", raw)[0]
        if vtype == 10:
            return struct.unpack("<Q", raw)[0]
        return raw
    raise ValueError(f"unknown GGUF value type {vtype}")


def _gguf_tensor_nbytes(dims: list[int], ggml_type: int) -> int:
    ne = 1
    for d in dims:
        ne *= d
    if ggml_type == GGML_TYPE_F32:
        return ne * 4
    if ggml_type in (GGML_TYPE_F16, GGML_TYPE_BF16):
        return ne * 2
    if ggml_type == GGML_TYPE_TS_PTQ1_0:
        assert dims[0] % 128 == 0
        return (ne // 128) * 28
    if ggml_type == GGML_TYPE_TS_PTQ2_0:
        assert dims[0] % 128 == 0
        return (ne // 128) * 56
    raise ValueError(f"unsupported ggml_type {ggml_type} for byte-size calculation")


def parse_gguf_header(path: Path) -> dict[str, Any]:
    """Parse GGUF header, alignment, and tensor directory (leaving data intact)."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"not a GGUF file: {magic!r}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        alignment = 32
        for _ in range(n_kv):
            key = _gguf_read_str(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            val = _gguf_read_val(f, vtype)
            if key == "general.alignment" and isinstance(val, int) and val > 0:
                alignment = val
        tensors: list[dict[str, Any]] = []
        for _ in range(n_tensors):
            name = _gguf_read_str(f)
            (n_dims,) = struct.unpack("<I", f.read(4))
            dims = list(struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims)))
            ggml_type, rel_off = struct.unpack("<IQ", f.read(12))
            tensors.append({"name": name, "dims": dims, "type": ggml_type, "rel_off": rel_off})
        header_end = f.tell()
    data_off = _align(header_end, alignment)
    file_size = path.stat().st_size
    # Compute exact byte span of each tensor from sorted offsets (works for ALL ggml types!)
    order = sorted(range(len(tensors)), key=lambda i: tensors[i]["rel_off"])
    for pos_i, ti in enumerate(order):
        start = data_off + tensors[ti]["rel_off"]
        end = (data_off + tensors[order[pos_i + 1]]["rel_off"]) if (pos_i + 1 < len(order)) else file_size
        tensors[ti]["abs_off"] = start
        tensors[ti]["span_bytes"] = end - start
    return {
        "version": version,
        "alignment": alignment,
        "data_off": data_off,
        "file_size": file_size,
        "tensors": tensors,
    }


_EXPERT_TENSOR_RE = re.compile(
    r"^blk\.(\d+)\.ffn_(gate|up|down|gate_up)(?:_exps|\.(\d+))\.weight$"
)


def _match_expert_tensor(name: str) -> tuple[int, str, int | None] | None:
    """Match routed expert tensor name -> (layer_idx, kind, expert_idx_or_None). Excludes shared experts."""
    m = _EXPERT_TENSOR_RE.match(name)
    if not m:
        return None
    li = int(m.group(1))
    kind = m.group(2)
    ei = int(m.group(3)) if m.group(3) is not None else None
    return li, kind, ei


def _fwht_blocks_inv(x: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Inverse blockwise signed Walsh-Hadamard transform along the last axis: R^T y = signs * (H y / sqrt(B))."""
    B = int(signs.size)
    orig_shape = x.shape
    y = x.reshape(-1, B).astype(np.float32, copy=True)
    h = 1
    while h < B:
        y = y.reshape(-1, B // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :]
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, B)
        h <<= 1
    y *= np.float32(1.0 / math.sqrt(B))
    y *= signs.astype(np.float32)[None, :]
    return y.reshape(orig_shape)


def _bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _f32_to_bf16_rne(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    return (rounded >> 16).astype("<u2")


def _stream_copy(fin, fout, nbytes: int, chunk: int = 16 * 1024 * 1024) -> None:
    rem = nbytes
    while rem > 0:
        buf = fin.read(min(rem, chunk))
        if not buf:
            raise EOFError("unexpected EOF during GGUF copy")
        fout.write(buf)
        rem -= len(buf)


def convert_gguf(
    in_gguf: Path,
    out_gguf: Path,
    ts_pack_path: Path | None = None,
    load_cb_path: Path | None = None,
    save_cb_path: Path | None = None,
    out_ts_pack: Path | None = None,
    out_ref_ts_pack: Path | None = None,
    use_bitcos: bool | None = None,
    importance_path: Path | None = None,
    report_json: Path | None = None,
    refit_iters: int = 5,
    joint_iters: int = 3,
    mode: str = "log_then_weight_refit",
) -> dict[str, Any]:
    """Apply exact CB8 scale rounding to a GGUF file so alpha's tritspeed llama.cpp fork can read it directly."""
    t0 = time.time()
    ginfo = parse_gguf_header(in_gguf)
    tensors = ginfo["tensors"]

    expert_tensors: list[tuple[int, dict[str, Any], int, str, int | None]] = []
    max_layer = -1
    for ti, t in enumerate(tensors):
        m = _match_expert_tensor(t["name"])
        if m is not None:
            li, kind, ei = m
            max_layer = max(max_layer, li)
            expert_tensors.append((ti, t, li, kind, ei))

    if not expert_tensors:
        raise ValueError(f"no routed expert tensors found in {in_gguf}")

    n_layers = max_layer + 1
    types_present = sorted({t["type"] for _, t, _, _, _ in expert_tensors})
    has_ptq_tensors = any(tp in (GGML_TYPE_TS_PTQ1_0, GGML_TYPE_TS_PTQ2_0) for tp in types_present)
    has_dense_tensors = any(tp in (GGML_TYPE_BF16, GGML_TYPE_F16) for tp in types_present)

    if has_dense_tensors and ts_pack_path is None:
        raise ValueError(
            f"GGUF expert tensors are dense ({types_present}); pass --ts-pack <experts_ts.bin> "
            "so exact codebook rounding deltas can be applied from the phone pack"
        )

    # If --ts-pack is supplied and --out-ts-pack is requested (or we need codebooks from experts_ts.bin),
    # fit/transcode on experts_ts.bin first so phone pack and alpha GGUF share the EXACT same codebooks!
    pack_summary: dict[str, Any] | None = None
    codebooks: np.ndarray | None = None
    pack_meta: dict[str, Any] | None = None
    pack_entries: list[dict[str, Any]] | None = None
    signs_in_arr: np.ndarray | None = None
    signs_mid_arr: np.ndarray | None = None

    if load_cb_path is not None:
        codebooks = np.load(load_cb_path)["codebooks"].astype("<f2")

    if ts_pack_path is not None:
        with open(ts_pack_path, "rb") as fp:
            pack_meta = parse_pack_header(fp.read(HEADER_BYTES))
            fp.seek(pack_meta["index_off"])
            pack_entries = parse_pack_index(
                fp.read(pack_meta["index_bytes"]), pack_meta["n_layers"] * pack_meta["n_experts"]
            )
            if pack_meta["rot_in_off"]:
                fp.seek(pack_meta["rot_in_off"])
                signs_in_arr = np.frombuffer(fp.read(pack_meta["rot_in_dim"]), dtype=np.int8).copy()
            if pack_meta["rot_mid_off"]:
                fp.seek(pack_meta["rot_mid_off"])
                signs_mid_arr = np.frombuffer(fp.read(pack_meta["rot_mid_dim"]), dtype=np.int8).copy()

        if out_ts_pack is not None:
            tmp_cb = save_cb_path or Path(str(out_ts_pack) + ".cb.npz")
            pack_summary = transcode_pack(
                in_pack=ts_pack_path,
                out_pack=out_ts_pack,
                out_ref_pack=out_ref_ts_pack,
                use_bitcos=use_bitcos,
                importance_path=importance_path,
                load_cb_path=load_cb_path,
                save_cb_path=tmp_cb,
                refit_iters=refit_iters,
                joint_iters=joint_iters,
                mode=mode,
            )
            codebooks = np.load(tmp_cb)["codebooks"].astype("<f2")
            if save_cb_path is None:
                os.unlink(tmp_cb)
        elif codebooks is None and has_dense_tensors:
            # Fit codebooks directly from experts_ts.bin without writing a new pack
            with tempfile.TemporaryDirectory() as td:
                cb_file = Path(td) / "cb.npz"
                dummy_out = Path(td) / "cb8.bin"
                pack_summary = transcode_pack(
                    in_pack=ts_pack_path,
                    out_pack=dummy_out,
                    use_bitcos=use_bitcos,
                    importance_path=importance_path,
                    save_cb_path=cb_file,
                    refit_iters=refit_iters,
                    joint_iters=joint_iters,
                    mode=mode,
                    verify_samples=0,
                )
                codebooks = np.load(cb_file)["codebooks"].astype("<f2")

    # Group expert tensors by layer
    by_layer: dict[int, list[tuple[int, dict[str, Any], str, int | None]]] = {}
    for ti, t, li, kind, ei in expert_tensors:
        by_layer.setdefault(li, []).append((ti, t, kind, ei))

    layer_reports: list[dict[str, Any]] = []
    if codebooks is None:
        # Fit codebooks directly from GGUF's TS_PTQ1_0 / TS_PTQ2_0 tensors
        assert has_ptq_tensors
        # Infer n_experts from first 3D tensor or max per-expert index
        n_exp_gguf = 256
        for _, t, _, _, ei in expert_tensors:
            if len(t["dims"]) == 3:
                n_exp_gguf = int(t["dims"][2])
                break
            if ei is not None:
                n_exp_gguf = max(n_exp_gguf, ei + 1)
        imp_mat = load_importance_weights(importance_path, n_layers, n_exp_gguf)
        codebooks = np.zeros((n_layers, SCALE_CB_PLANES, SCALE_CB_ENTRIES), dtype="<f2")

        with open(in_gguf, "rb") as fin:
            for li in range(n_layers):
                ltensors = by_layer.get(li, [])
                if not ltensors:
                    continue
                s1_1p_l, n1_1p_l, w1_1p_l = [], [], []
                s1_2p_l, n1_2p_l, s2_2p_l, n2_2p_l, gm_2p_l, w_2p_l = [], [], [], [], [], []
                for _, t, _, ei in ltensors:
                    tp = t["type"]
                    if tp not in (GGML_TYPE_TS_PTQ1_0, GGML_TYPE_TS_PTQ2_0):
                        continue
                    nb_bytes = _gguf_tensor_nbytes(t["dims"], tp)
                    fin.seek(t["abs_off"])
                    raw = fin.read(nb_bytes)
                    if len(t["dims"]) == 3:
                        n_e = int(t["dims"][2])
                        blks_per_e = (int(t["dims"][1]) * int(t["dims"][0])) // 128
                        w_vec = np.repeat(imp_mat[li, :n_e], blks_per_e)
                    else:
                        w_e = float(imp_mat[li, ei]) if ei is not None and ei < imp_mat.shape[1] else 1.0
                        blks_tot = (int(t["dims"][1]) * int(t["dims"][0])) // 128
                        w_vec = np.full(blks_tot, w_e, dtype=np.float64)

                    if tp == GGML_TYPE_TS_PTQ1_0:
                        b28 = np.frombuffer(raw, np.uint8).reshape(-1, 28)
                        s1_1p_l.append(ptq1_block_scales_f16(b28))
                        n1_1p_l.append(ptq1_block_nnz(b28))
                        w1_1p_l.append(w_vec)
                    else:
                        b56 = np.frombuffer(raw, np.uint8).reshape(-1, 56)
                        s1_2p_l.append(ptq1_block_scales_f16(b56[:, :28]))
                        n1_2p_l.append(ptq1_block_nnz(b56[:, :28]))
                        s2_2p_l.append(ptq1_block_scales_f16(b56[:, 28:]))
                        n2_2p_l.append(ptq1_block_nnz(b56[:, 28:]))
                        gm_2p_l.append(ptq2_block_gamma(b56))
                        w_2p_l.append(w_vec)

                has_1p = len(s1_1p_l) > 0
                has_2p = len(s1_2p_l) > 0
                s1_1p = np.concatenate(s1_1p_l) if has_1p else np.empty(0, dtype="<f2")
                n1_1p = np.concatenate(n1_1p_l) if has_1p else np.empty(0, dtype=np.uint8)
                w1_1p = np.concatenate(w1_1p_l) if has_1p else np.empty(0, dtype=np.float64)

                s1_2p = np.concatenate(s1_2p_l) if has_2p else np.empty(0, dtype="<f2")
                n1_2p = np.concatenate(n1_2p_l) if has_2p else np.empty(0, dtype=np.uint8)
                s2_2p = np.concatenate(s2_2p_l) if has_2p else np.empty(0, dtype="<f2")
                n2_2p = np.concatenate(n2_2p_l) if has_2p else np.empty(0, dtype=np.uint8)
                gm_2p = np.concatenate(gm_2p_l) if has_2p else np.empty(0, dtype=np.int16)
                w_2p = np.concatenate(w_2p_l) if has_2p else np.empty(0, dtype=np.float64)

                cb0, p0_st = fit_plane_codebook(
                    np.concatenate([s1_1p, s1_2p]),
                    np.concatenate([n1_1p, n1_2p]),
                    np.concatenate([w1_1p, w_2p]),
                    refit_iters=refit_iters,
                    mode=mode,
                )
                p1_st = None
                j_st = None
                if has_2p:
                    cb1, p1_st = fit_plane_codebook(s2_2p, n2_2p, w_2p, refit_iters=refit_iters, mode=mode)
                    if joint_iters > 0 and mode != "log_lloyd":
                        cb0, cb1, _, _, j_st = refit_two_plane_joint(
                            s1_2p,
                            n1_2p,
                            s2_2p,
                            n2_2p,
                            gm_2p,
                            w_2p,
                            cb0,
                            cb1,
                            s1_1p=s1_1p if has_1p else None,
                            n1_1p=n1_1p if has_1p else None,
                            imp_1p=w1_1p if has_1p else None,
                            joint_iters=joint_iters,
                        )
                else:
                    cb1 = cb0.copy()
                codebooks[li, 0] = cb0
                codebooks[li, 1] = cb1
                lr: dict[str, Any] = {"layer": li, "p0": p0_st}
                if p1_st is not None:
                    lr["p1"] = p1_st
                if j_st is not None:
                    lr["joint_2p"] = j_st
                layer_reports.append(lr)

    if save_cb_path is not None:
        save_cb_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(save_cb_path, codebooks=codebooks)

    # Stream-write output GGUF with identical header, metadata, and non-expert tensors,
    # replacing ONLY the target expert tensors with codebook-rounded weights!
    target_map: dict[int, tuple[int, str, int | None]] = {
        ti: (li, kind, ei) for ti, _, li, kind, ei in expert_tensors
    }
    order = sorted(range(len(tensors)), key=lambda i: tensors[i]["abs_off"])

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    out_tmp = Path(str(out_gguf) + ".tmp")
    n_tensors_modified = 0

    fpack = open(ts_pack_path, "rb") if ts_pack_path is not None else None
    try:
        with open(in_gguf, "rb") as fin, open(out_tmp, "wb") as fout:
            # Copy exact header + alignment padding up to data_off
            _stream_copy(fin, fout, ginfo["data_off"])
            cur_pos = ginfo["data_off"]

            for ti in order:
                t = tensors[ti]
                abs_off = t["abs_off"]
                span = t["span_bytes"]
                if abs_off > cur_pos:
                    _stream_copy(fin, fout, abs_off - cur_pos)
                    cur_pos = abs_off

                if ti not in target_map:
                    _stream_copy(fin, fout, span)
                    cur_pos += span
                    continue

                li, kind, ei = target_map[ti]
                tp = t["type"]
                cb0 = codebooks[li, 0]
                cb1 = codebooks[li, 1]
                nbytes = _gguf_tensor_nbytes(t["dims"], tp)
                tail_pad = span - nbytes
                assert tail_pad >= 0

                raw = fin.read(nbytes)
                if tp == GGML_TYPE_TS_PTQ1_0:
                    b28 = np.frombuffer(raw, np.uint8).reshape(-1, 28)
                    idx0 = quantize_scales_1p(ptq1_block_scales_f16(b28), ptq1_block_nnz(b28), cb0)
                    fout.write(replace_ptq1_scales(raw, cb0[idx0]))
                    n_tensors_modified += 1
                elif tp == GGML_TYPE_TS_PTQ2_0:
                    b56 = np.frombuffer(raw, np.uint8).reshape(-1, 56)
                    i0, i1 = _assign_2p_blocks(b56, cb0, cb1, joint_iters > 0 and mode != "log_lloyd")
                    fout.write(replace_ptq2_scales(raw, cb0[i0], cb1[i1]))
                    n_tensors_modified += 1
                elif tp in (GGML_TYPE_BF16, GGML_TYPE_F16):
                    assert fpack is not None and pack_meta is not None and pack_entries is not None
                    out_bytes = _apply_cb8_delta_to_dense_tensor(
                        raw=raw,
                        dims=t["dims"],
                        ggml_type=tp,
                        layer_idx=li,
                        kind=kind,
                        expert_idx=ei,
                        fpack=fpack,
                        pack_meta=pack_meta,
                        pack_entries=pack_entries,
                        signs_in=signs_in_arr,
                        signs_mid=signs_mid_arr,
                        cb0=cb0,
                        cb1=cb1,
                        use_joint=(joint_iters > 0 and mode != "log_lloyd"),
                    )
                    assert len(out_bytes) == nbytes
                    fout.write(out_bytes)
                    n_tensors_modified += 1
                else:
                    fout.write(raw)

                if tail_pad > 0:
                    _stream_copy(fin, fout, tail_pad)
                cur_pos += span

            if cur_pos < ginfo["file_size"]:
                _stream_copy(fin, fout, ginfo["file_size"] - cur_pos)
            fout.flush()
            os.fsync(fout.fileno())
    finally:
        if fpack is not None:
            fpack.close()

    os.replace(out_tmp, out_gguf)
    assert out_gguf.stat().st_size == ginfo["file_size"], "output GGUF size must match input GGUF size"

    result: dict[str, Any] = {
        "in_gguf": str(in_gguf),
        "out_gguf": str(out_gguf),
        "file_bytes": ginfo["file_size"],
        "n_tensors_total": len(tensors),
        "n_expert_tensors_modified": n_tensors_modified,
        "expert_ggml_types": types_present,
        "elapsed_s": round(time.time() - t0, 2),
    }
    if pack_summary is not None:
        result["pack_summary"] = pack_summary
    if layer_reports:
        result["layers"] = layer_reports
    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(result, indent=2))
    return result


def _apply_cb8_delta_to_dense_tensor(
    raw: bytes,
    dims: list[int],
    ggml_type: int,
    layer_idx: int,
    kind: str,
    expert_idx: int | None,
    fpack,
    pack_meta: dict[str, Any],
    pack_entries: list[dict[str, Any]],
    signs_in: np.ndarray | None,
    signs_mid: np.ndarray | None,
    cb0: np.ndarray,
    cb1: np.ndarray,
    use_joint: bool,
) -> bytes:
    """Apply exact inverse-FWHT codebook-rounding delta to a BF16 or F16 GGUF expert tensor."""
    d_model = pack_meta["d_model"]
    d_ff = pack_meta["d_ff"]
    n_exp_pack = pack_meta["n_experts"]

    if ggml_type == GGML_TYPE_BF16:
        arr_f32 = _bf16_to_f32(np.frombuffer(raw, dtype="<u2")).copy()
    else:
        arr_f32 = np.frombuffer(raw, dtype="<f2").astype(np.float32).copy()

    if len(dims) == 3:
        K, N, n_e = int(dims[0]), int(dims[1]), int(dims[2])
        arr_3d = arr_f32.reshape(n_e, N, K)
        e_list = list(range(min(n_e, n_exp_pack)))
    else:
        assert expert_idx is not None
        K, N = int(dims[0]), int(dims[1])
        arr_3d = arr_f32.reshape(1, N, K)
        e_list = [expert_idx]

    for pos_i, e in enumerate(e_list):
        ent = pack_entries[layer_idx * n_exp_pack + e]
        if ent["absent"]:
            continue
        if kind in ("gate", "up", "gate_up"):
            fpack.seek(ent["off"])
            mat_raw = fpack.read(ent["gu_bytes"])
            gear = ent["gu_gear"]
            rows, cols = 2 * d_ff, d_model
            signs = signs_in
        else:
            fpack.seek(ent["off"] + ent["gu_bytes"])
            mat_raw = fpack.read(ent["dn_bytes"])
            gear = ent["dn_gear"]
            rows, cols = d_model, d_ff
            signs = signs_mid

        w_orig = decode_matrix_any(mat_raw, gear, rows, cols)
        if gear == GEAR_PTQ2_0:
            b56 = np.frombuffer(mat_raw, np.uint8).reshape(-1, 56)
            i0, i1 = _assign_2p_blocks(b56, cb0, cb1, use_joint)
            w_cb = decode_matrix_any(replace_ptq2_scales(mat_raw, cb0[i0], cb1[i1]), GEAR_PTQ2_0, rows, cols)
        elif gear == GEAR_PTQ1_0:
            b28 = np.frombuffer(mat_raw, np.uint8).reshape(-1, 28)
            i0 = quantize_scales_1p(ptq1_block_scales_f16(b28), ptq1_block_nnz(b28), cb0)
            w_cb = decode_matrix_any(replace_ptq1_scales(mat_raw, cb0[i0]), GEAR_PTQ1_0, rows, cols)
        elif gear == GEAR_BITCOS1_0:
            sc, nnz = bitcos1_matrix_scales_and_nnz(mat_raw, rows, cols)
            i0 = quantize_scales_1p(sc, nnz, cb0)
            w_cb = decode_matrix_any(replace_bitcos1_scales(mat_raw, cb0[i0], rows, cols), GEAR_BITCOS1_0, rows, cols)
        else:
            raise ValueError(f"unsupported pack gear {gear}")

        delta_rot = w_cb - w_orig
        if kind == "gate":
            delta_sub = delta_rot[:d_ff, :]
        elif kind == "up":
            delta_sub = delta_rot[d_ff:, :]
        else:
            delta_sub = delta_rot

        delta_model = _fwht_blocks_inv(delta_sub, signs) if (signs is not None and signs.size > 0) else delta_sub
        idx_out = pos_i if len(dims) == 3 else 0
        arr_3d[idx_out] += delta_model

    if ggml_type == GGML_TYPE_BF16:
        return _f32_to_bf16_rne(arr_f32).tobytes()
    return arr_f32.astype("<f2").tobytes()


# ---------------------------------------------------------------- Synthetic Self-Test Suite
def _write_synth_gguf(path: Path, tensors: list[tuple[str, list[int], int, bytes]], alignment: int = 32) -> None:
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), 1)
    # 1 KV pair: general.alignment = alignment
    key = b"general.alignment"
    buf += struct.pack("<Q", len(key)) + key + struct.pack("<II", 4, alignment)

    rel_off = 0
    rel_offs: list[int] = []
    for name, dims, gtype, data in tensors:
        nb = name.encode("utf-8")
        buf += struct.pack("<Q", len(nb)) + nb
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", gtype, rel_off)
        rel_offs.append(rel_off)
        rel_off = _align(rel_off + len(data), alignment)

    data_off = _align(len(buf), alignment)
    buf += b"\0" * (data_off - len(buf))
    for (_, _, _, data), ro in zip(tensors, rel_offs):
        want = data_off + ro
        if len(buf) < want:
            buf += b"\0" * (want - len(buf))
        buf += data
    path.write_bytes(bytes(buf))


def _self_test_impl(d: Path) -> None:
    rng = np.random.default_rng(20261226)
    print("[scale_cb8] Running self-test suite...")

    # 1. Codebook fit quality benchmark on realistic Qwen4-like log-normal expert scale distributions
    #    (Sinkguard 1p + 2p sinks, and Twinplane 80% 2p + 20% 1p)
    n_blk_1p = 40000
    n_blk_2p = 20000
    s1_1p = np.clip(rng.lognormal(mean=math.log(0.014), sigma=0.55, size=n_blk_1p), 5e-4, 0.35).astype("<f2")
    n1_1p = rng.binomial(128, 0.4932, size=n_blk_1p).astype(np.uint8)
    s1_2p = np.clip(rng.lognormal(mean=math.log(0.016), sigma=0.55, size=n_blk_2p), 5e-4, 0.35).astype("<f2")
    n1_2p = rng.binomial(128, 0.4932, size=n_blk_2p).astype(np.uint8)
    s2_2p = np.clip(s1_2p.astype(np.float64) * rng.lognormal(mean=math.log(0.42), sigma=0.25, size=n_blk_2p), 2e-4, 0.2).astype("<f2")
    n2_2p = rng.binomial(128, 0.6446, size=n_blk_2p).astype(np.uint8)
    # Realistic negative cross-plane correlation from measured Twinplane joint table
    gm_2p = np.clip(rng.normal(-15.0, 9.0, size=n_blk_2p).round(), -np.minimum(n1_2p, n2_2p), np.minimum(n1_2p, n2_2p)).astype(np.int16)
    imp_1p = rng.lognormal(0.0, 0.8, size=n_blk_1p)
    imp_2p = rng.lognormal(0.0, 0.8, size=n_blk_2p)

    cb0, st0 = fit_plane_codebook(np.concatenate([s1_1p, s1_2p]), np.concatenate([n1_1p, n1_2p]), np.concatenate([imp_1p, imp_2p]))
    cb1, st1 = fit_plane_codebook(s2_2p, n2_2p, imp_2p)
    assert cb0.shape == (256,) and cb0.dtype == np.float16
    assert st0["stage2_refit"]["weight_rel_l2"] <= st0["stage1_log"]["weight_rel_l2"] + 1e-9, "refit must not worsen 1p weight error"
    assert st0["stage2_refit"]["mean_rel_scale_err"] < 0.015, f"unexpectedly high mean rel err: {st0['stage2_refit']}"

    cb0_j, cb1_j, _, _, j_st = refit_two_plane_joint(
        s1_2p, n1_2p, s2_2p, n2_2p, gm_2p, imp_2p, cb0, cb1, s1_1p=s1_1p, n1_1p=n1_1p, imp_1p=imp_1p, joint_iters=3
    )
    assert j_st["joint_rel_l2_after"] <= j_st["joint_rel_l2_before"] + 1e-12, "2p joint refit must be monotonic"
    print(
        f"  [1] Synthetic log-normal fit OK: "
        f"p0 mean_rel={st0['stage2_refit']['mean_rel_scale_err']*100:.3f}% "
        f"max_rel={st0['stage2_refit']['max_rel_scale_err']*100:.3f}% "
        f"w_sqnr={st0['stage2_refit']['weight_sqnr_db']:.2f}dB "
        f"(stage1={st0['stage1_log']['weight_sqnr_db']:.2f}dB); "
        f"2p joint_sqnr={j_st['joint_sqnr_db_after']:.2f}dB (before={j_st['joint_sqnr_db_before']:.2f}dB)"
    )

    # 2. Build synthetic experts_ts.bin (2 layers x 6 experts, d_model=512, d_ff=256, absent + 2p + 1p + sidecars)
    #    Test ALL 3 transcode flows: ptq->ptq_cb8, ptq->bitcos_cb8, bitcos->bitcos_cb8
    n_layers, n_exp, d_model, d_ff = 2, 6, 512, 256
    specs = [
        ("absent", 0, 0), ("2p", 0, 0), ("1p", 32, 8), ("1p", 64, 16), ("1p", 128, 32), ("1p", 0, 0),
        ("1p", 64, 0), ("1p", 0, 16), ("absent", 0, 0), ("2p", 0, 0), ("1p", 32, 16), ("1p", 0, 0),
    ]
    index_off = HEADER_BYTES
    index_bytes = len(specs) * INDEX_ENTRY
    rin_off = index_off + index_bytes
    rmid_off = rin_off + 128
    data_off = _align(rmid_off + 128)
    signs_128 = np.where(rng.integers(0, 2, 128) == 1, 1, -1).astype(np.int8)

    def _make_synth_pack(pack_path: Path, make_bitcos: bool) -> None:
        idx = bytearray()
        recs: list[bytes] = []
        off = data_off
        kept = 0
        for kind, gu_r, dn_r in specs:
            if kind == "absent":
                idx += struct.pack("<QIIBB6x", 0, 0, 0, ABSENT_GEAR, ABSENT_GEAR)
                continue
            kept += 1
            def _rand_2b(r_cnt: int, c_cnt: int) -> np.ndarray:
                # Realistic ~50.7% zeros (Sinkguard Plane-1 distribution) packed as 2-bit {0,1,2}
                u_r = rng.random((r_cnt, c_cnt))
                tr = np.where(u_r < 0.2466, 0, np.where(u_r < 0.7534, 1, 2)).astype(np.uint8).reshape(r_cnt, c_cnt // 4, 4)
                return (tr[:, :, 0] | (tr[:, :, 1] << 2) | (tr[:, :, 2] << 4) | (tr[:, :, 3] << 6)).astype(np.uint8)

            p1_gu = _rand_2b(2 * d_ff, d_model)
            s1_gu = rng.lognormal(math.log(0.015), 0.45, (2 * d_ff, d_model // 128)).astype("<f2")
            p1_dn = _rand_2b(d_model, d_ff)
            s1_dn = rng.lognormal(math.log(0.015), 0.45, (d_model, d_ff // 128)).astype("<f2")
            if kind == "2p":
                p2_gu = _rand_2b(2 * d_ff, d_model)
                s2_gu = (s1_gu.astype(np.float32) * 0.4).astype("<f2")
                p2_dn = _rand_2b(d_model, d_ff)
                s2_dn = (s1_dn.astype(np.float32) * 0.4).astype("<f2")
                gu_raw = np.concatenate([encode_ptq1_blocks_from_2b(p1_gu, s1_gu), encode_ptq1_blocks_from_2b(p2_gu, s2_gu)], axis=1).tobytes()
                dn_raw = np.concatenate([encode_ptq1_blocks_from_2b(p1_dn, s1_dn), encode_ptq1_blocks_from_2b(p2_dn, s2_dn)], axis=1).tobytes()
                gear = GEAR_PTQ2_0
            else:
                gu_ptq = encode_ptq1_blocks_from_2b(p1_gu, s1_gu).tobytes()
                dn_ptq = encode_ptq1_blocks_from_2b(p1_dn, s1_dn).tobytes()
                if make_bitcos:
                    gu_raw = encode_bitcos1_from_ptq1(gu_ptq, 2 * d_ff, d_model)
                    dn_raw = encode_bitcos1_from_ptq1(dn_ptq, d_model, d_ff)
                    gear = GEAR_BITCOS1_0
                else:
                    gu_raw = gu_ptq
                    dn_raw = dn_ptq
                    gear = GEAR_PTQ1_0
            sc_b = sidecar_bytes_for_ranks(d_model, d_ff, gu_r, dn_r)
            sc_raw = rng.integers(0, 256, sc_b, dtype=np.uint8).tobytes() if sc_b > 0 else b""
            sc_off = (len(gu_raw) + len(dn_raw)) if sc_raw else 0
            idx += struct.pack("<QIIBBBBI", off, len(gu_raw), len(dn_raw), gear, gear, gu_r, dn_r, sc_off)
            rec = gu_raw + dn_raw + sc_raw
            pad = _align(len(rec)) - len(rec)
            recs.append(rec + b"\0" * pad)
            off += len(rec) + pad

        hdr = write_pack_header(
            {
                "n_layers": n_layers,
                "n_experts": n_exp,
                "d_model": d_model,
                "d_ff": d_ff,
                "alignment": ALIGN,
                "index_off": index_off,
                "index_bytes": index_bytes,
                "data_off": data_off,
                "file_bytes": off,
                "lm9": (-2.2515, -1.4738, -0.9171, -0.4424, 0.0, 0.4424, 0.9171, 1.4738, 2.2515),
                "lm16": (
                    -2.7326, -2.0690, -1.6180, -1.2562, -0.9424, -0.6568, -0.3881, -0.1284,
                    0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6180, 2.0690, 2.7326,
                ),
                "rot_in_dim": 128,
                "rot_mid_dim": 128,
                "rot_in_off": rin_off,
                "rot_mid_off": rmid_off,
                "source_sig": hashlib.sha256(b"scale-cb8-selftest").digest(),
                "flags": HAS_ABSENT_FLAG | HAS_SIDECARS_FLAG | (HAS_BITCOS_FLAG if make_bitcos else 0),
                "kept_entries": kept,
                "scale_cb_off": 0,
                "scale_cb_planes": 0,
            }
        )
        with open(pack_path, "wb") as f:
            f.write(hdr)
            f.write(idx)
            f.write(signs_128.tobytes())
            f.write(signs_128.tobytes())
            f.write(b"\0" * (data_off - f.tell()))
            for r in recs:
                f.write(r)

    p_ptq = d / "src_ptq.bin"
    p_bc = d / "src_bc.bin"
    _make_synth_pack(p_ptq, False)
    _make_synth_pack(p_bc, True)

    s_ptq_cb8 = transcode_pack(
        p_ptq, d / "out_ptq_cb8.bin", out_ref_pack=d / "out_ptq_cb8_ref.bin", use_bitcos=False, verify_samples=6
    )
    s_bc_cb8 = transcode_pack(
        p_ptq, d / "out_bc_cb8.bin", out_ref_pack=d / "out_bc_cb8_ref.bin", use_bitcos=True, verify_samples=6
    )
    s_bc2bc = transcode_pack(
        p_bc, d / "out_bc2bc_cb8.bin", out_ref_pack=d / "out_bc2bc_cb8_ref.bin", use_bitcos=True, verify_samples=6
    )

    # Verify expand-on-load reconstruction of ptq1_cb8/ptq2_cb8 -> ptq1_0/ptq2_0 is 0-bit byte-for-byte
    # identical to out_ptq_cb8_ref.bin (mirrors ts_gears.expandPtq*Cb8MatrixToPtq*).
    def _expand_ptq_cb8_matrix(raw: bytes, two: bool, rows: int, cols: int, cb0_u16: np.ndarray, cb1_u16: np.ndarray) -> bytes:
        nb = cols // 128
        plane_b = (nb * 6 + nb // 2 + (nb + 3) // 4) * 4
        body_b = nb * 24
        sc_off = body_b + nb * 2
        if not two:
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, plane_b)
            out = np.empty((rows, nb, 28), dtype=np.uint8)
            out[:, :, :24] = arr[:, :body_b].reshape(rows, nb, 24)
            out[:, :, 24:26] = arr[:, body_b:sc_off].reshape(rows, nb, 2)
            out[:, :, 26:28] = cb0_u16[arr[:, sc_off : sc_off + nb]].view(np.uint8).reshape(rows, nb, 2)
            return out.tobytes()
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, 2, plane_b)
        out = np.empty((rows, nb, 56), dtype=np.uint8)
        for p, cbu in ((0, cb0_u16), (1, cb1_u16)):
            bo = p * 28
            out[:, :, bo : bo + 24] = arr[:, p, :body_b].reshape(rows, nb, 24)
            out[:, :, bo + 24 : bo + 26] = arr[:, p, body_b:sc_off].reshape(rows, nb, 2)
            out[:, :, bo + 26 : bo + 28] = cbu[arr[:, p, sc_off : sc_off + nb]].view(np.uint8).reshape(rows, nb, 2)
        return out.tobytes()

    with open(d / "out_ptq_cb8.bin", "rb") as fc, open(d / "out_ptq_cb8_ref.bin", "rb") as fr:
        hc = parse_pack_header(fc.read(HEADER_BYTES))
        hr = parse_pack_header(fr.read(HEADER_BYTES))
        fc.seek(hc["index_off"])
        fr.seek(hr["index_off"])
        ec_list = parse_pack_index(fc.read(hc["index_bytes"]), hc["n_layers"] * hc["n_experts"])
        er_list = parse_pack_index(fr.read(hr["index_bytes"]), hr["n_layers"] * hr["n_experts"])
        fc.seek(hc["scale_cb_off"])
        cbs_u16 = np.frombuffer(
            fc.read(hc["n_layers"] * SCALE_CB_PLANES * SCALE_CB_ENTRIES * 2), dtype="<u2"
        ).reshape(hc["n_layers"], SCALE_CB_PLANES, SCALE_CB_ENTRIES)
        for idx_i, (ec_e, er_e) in enumerate(zip(ec_list, er_list)):
            if ec_e["absent"]:
                assert er_e["absent"]
                continue
            li = idx_i // hc["n_experts"]
            two = ec_e["gu_gear"] == GEAR_PTQ2_CB8
            fc.seek(ec_e["off"])
            c_gu = fc.read(ec_e["gu_bytes"])
            c_dn = fc.read(ec_e["dn_bytes"])
            exp_gu = _expand_ptq_cb8_matrix(c_gu, two, 2 * d_ff, d_model, cbs_u16[li, 0], cbs_u16[li, 1])
            exp_dn = _expand_ptq_cb8_matrix(c_dn, two, d_model, d_ff, cbs_u16[li, 0], cbs_u16[li, 1])
            fr.seek(er_e["off"])
            r_gu = fr.read(er_e["gu_bytes"])
            r_dn = fr.read(er_e["dn_bytes"])
            assert exp_gu == r_gu, f"expand-on-load gate_up byte mismatch at entry {idx_i}"
            assert exp_dn == r_dn, f"expand-on-load down byte mismatch at entry {idx_i}"
            sc_b = sidecar_bytes_for_ranks(d_model, d_ff, ec_e["gu_rank"], ec_e["dn_rank"])
            if sc_b > 0:
                fc.seek(ec_e["off"] + ec_e["sc_off"])
                fr.seek(er_e["off"] + er_e["sc_off"])
                assert fc.read(sc_b) == fr.read(sc_b), f"sidecar byte mismatch at entry {idx_i}"
                assert er_e["sc_off"] == len(exp_gu) + len(exp_dn)

    print(
        f"  [2] Pack transcode & expand-on-load 0-bit parity OK: "
        f"ptq->ptq_cb8 saved={s_ptq_cb8['saved_bytes']}B, "
        f"ptq->bc_cb8 saved={s_bc_cb8['saved_bytes']}B, "
        f"bc->bc_cb8 saved={s_bc2bc['saved_bytes']}B"
    )

    # 3. Test GGUF conversion on BOTH TS_PTQ1_0/TS_PTQ2_0 GGUF and BF16+ts_pack GGUF!
    g_ptq_in = d / "in_ptq.gguf"
    g_ptq_out = d / "out_ptq.gguf"
    non_exp_raw = rng.normal(0.0, 1.0, 256).astype("<f4").tobytes()
    # Build 2 layers: layer 0 has TS_PTQ1_0 [512, 256, 4] gate/up + [256, 512, 4] down; layer 1 has TS_PTQ2_0
    p1_g = encode_ptq1_blocks_from_2b(
        rng.integers(0, 256, (4 * 256, 512 // 4), dtype=np.uint8),
        rng.lognormal(math.log(0.015), 0.4, (4 * 256, 512 // 128)).astype("<f2"),
    ).tobytes()
    p1_u = encode_ptq1_blocks_from_2b(
        rng.integers(0, 256, (4 * 256, 512 // 4), dtype=np.uint8),
        rng.lognormal(math.log(0.015), 0.4, (4 * 256, 512 // 128)).astype("<f2"),
    ).tobytes()
    p1_d = encode_ptq1_blocks_from_2b(
        rng.integers(0, 256, (4 * 512, 256 // 4), dtype=np.uint8),
        rng.lognormal(math.log(0.015), 0.4, (4 * 512, 256 // 128)).astype("<f2"),
    ).tobytes()
    p2_g = np.concatenate(
        [
            encode_ptq1_blocks_from_2b(
                rng.integers(0, 256, (4 * 256, 512 // 4), dtype=np.uint8),
                rng.lognormal(math.log(0.015), 0.4, (4 * 256, 512 // 128)).astype("<f2"),
            ),
            encode_ptq1_blocks_from_2b(
                rng.integers(0, 256, (4 * 256, 512 // 4), dtype=np.uint8),
                rng.lognormal(math.log(0.006), 0.4, (4 * 256, 512 // 128)).astype("<f2"),
            ),
        ],
        axis=1,
    ).tobytes()
    _write_synth_gguf(
        g_ptq_in,
        [
            ("output_norm.weight", [256], GGML_TYPE_F32, non_exp_raw),
            ("blk.0.ffn_gate_exps.weight", [512, 256, 4], GGML_TYPE_TS_PTQ1_0, p1_g),
            ("blk.0.ffn_up_exps.weight", [512, 256, 4], GGML_TYPE_TS_PTQ1_0, p1_u),
            ("blk.0.ffn_down_exps.weight", [256, 512, 4], GGML_TYPE_TS_PTQ1_0, p1_d),
            ("blk.1.ffn_gate_exps.weight", [512, 256, 4], GGML_TYPE_TS_PTQ2_0, p2_g),
        ],
    )
    gres1 = convert_gguf(g_ptq_in, g_ptq_out, save_cb_path=d / "gguf_cb.npz")
    assert gres1["n_expert_tensors_modified"] == 4
    # Verify non-expert tensor is byte-identical, trits are byte-identical, and every scale is in codebook
    g_in_info = parse_gguf_header(g_ptq_in)
    g_out_info = parse_gguf_header(g_ptq_out)
    cb_loaded = np.load(d / "gguf_cb.npz")["codebooks"]
    with open(g_ptq_in, "rb") as fa, open(g_ptq_out, "rb") as fb:
        fa.seek(g_in_info["tensors"][0]["abs_off"])
        fb.seek(g_out_info["tensors"][0]["abs_off"])
        assert fa.read(len(non_exp_raw)) == fb.read(len(non_exp_raw)), "non-expert tensor changed!"
        # Check blk.0.ffn_gate_exps trits identical & scales in cb_loaded[0, 0]
        fa.seek(g_in_info["tensors"][1]["abs_off"])
        fb.seek(g_out_info["tensors"][1]["abs_off"])
        a_b28 = np.frombuffer(fa.read(len(p1_g)), np.uint8).reshape(-1, 28)
        b_b28 = np.frombuffer(fb.read(len(p1_g)), np.uint8).reshape(-1, 28)
        assert np.array_equal(a_b28[:, :26], b_b28[:, :26]), "trit bytes altered in GGUF!"
        cb_set = set(cb_loaded[0, 0].view("<u2").tolist())
        out_scales_u16 = np.ascontiguousarray(b_b28[:, 26:28]).view("<u2").reshape(-1)
        assert set(out_scales_u16.tolist()).issubset(cb_set), "output GGUF scale not in codebook!"

    # Test BF16 GGUF + --ts-pack delta path
    g_bf_in = d / "in_bf16.gguf"
    g_bf_out = d / "out_bf16.gguf"
    # Build BF16 gate/down tensors from p_ptq (layer 0, all 6 experts)
    with open(p_ptq, "rb") as fp:
        pm = parse_pack_header(fp.read(HEADER_BYTES))
        fp.seek(pm["index_off"])
        pents = parse_pack_index(fp.read(pm["index_bytes"]), n_layers * n_exp)
        gate_bf = np.zeros((n_exp, d_ff, d_model), dtype=np.float32)
        down_bf = np.zeros((n_exp, d_model, d_ff), dtype=np.float32)
        for e in range(n_exp):
            ent = pents[e]
            if ent["absent"]:
                continue
            fp.seek(ent["off"])
            w_gu = decode_matrix_any(fp.read(ent["gu_bytes"]), ent["gu_gear"], 2 * d_ff, d_model)
            w_dn = decode_matrix_any(fp.read(ent["dn_bytes"]), ent["dn_gear"], d_model, d_ff)
            gate_bf[e] = _fwht_blocks_inv(w_gu[:d_ff], signs_128)
            down_bf[e] = _fwht_blocks_inv(w_dn, signs_128)
    _write_synth_gguf(
        g_bf_in,
        [
            ("output_norm.weight", [256], GGML_TYPE_F32, non_exp_raw),
            ("blk.0.ffn_gate_exps.weight", [d_model, d_ff, n_exp], GGML_TYPE_BF16, _f32_to_bf16_rne(gate_bf).tobytes()),
            ("blk.0.ffn_down_exps.weight", [d_ff, d_model, n_exp], GGML_TYPE_BF16, _f32_to_bf16_rne(down_bf).tobytes()),
        ],
    )
    gres2 = convert_gguf(g_bf_in, g_bf_out, ts_pack_path=p_ptq, out_ts_pack=d / "from_gguf_cb8.bin")
    assert gres2["n_expert_tensors_modified"] == 2
    print("  [3] GGUF converter OK (both TS_PTQ1_0/2_0 and BF16+ts_pack paths verified)")
    print("[scale_cb8] ALL SELF-TESTS PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tp = sub.add_parser("transcode-pack", help="Fit CB8 codebooks and transcode an existing experts_ts.bin")
    p_tp.add_argument("--in-pack", type=Path, required=True)
    p_tp.add_argument("--out-pack", type=Path, required=True)
    p_tp.add_argument("--out-ref-pack", type=Path, default=None, help="Optional dequantized FP16-scale reference pack")
    p_tp.add_argument("--bitcos", action="store_true", default=None, help="Emit bitcos1_cb8 for 1p experts")
    p_tp.add_argument("--no-bitcos", dest="bitcos", action="store_false", help="Emit ptq1_cb8 for 1p experts")
    p_tp.add_argument("--importance", type=Path, default=None, help="Optional expert importance file (TFHEAT01/.json/.npy/.pt)")
    p_tp.add_argument("--load-codebook", type=Path, default=None)
    p_tp.add_argument("--save-codebook", type=Path, default=None)
    p_tp.add_argument("--report-json", type=Path, default=None)
    p_tp.add_argument("--refit-iters", type=int, default=5)
    p_tp.add_argument("--joint-iters", type=int, default=3)
    p_tp.add_argument("--mode", choices=("log_then_weight_refit", "log_lloyd", "weight_mse"), default="log_then_weight_refit")
    p_tp.add_argument("--verify-samples", type=int, default=2)

    p_gg = sub.add_parser("convert-gguf", help="Apply CB8 codebook rounding to a tritspeed llama.cpp GGUF")
    p_gg.add_argument("--in-gguf", type=Path, required=True)
    p_gg.add_argument("--out-gguf", type=Path, required=True)
    p_gg.add_argument("--ts-pack", type=Path, default=None, help="Phone experts_ts.bin (required for BF16/F16 Sinkguard GGUFs)")
    p_gg.add_argument("--out-ts-pack", type=Path, default=None, help="Also emit matching CB8 experts_ts.bin")
    p_gg.add_argument("--out-ref-ts-pack", type=Path, default=None, help="Also emit matching FP16 reference experts_ts.bin")
    p_gg.add_argument("--bitcos", action="store_true", default=None)
    p_gg.add_argument("--no-bitcos", dest="bitcos", action="store_false")
    p_gg.add_argument("--importance", type=Path, default=None)
    p_gg.add_argument("--load-codebook", type=Path, default=None)
    p_gg.add_argument("--save-codebook", type=Path, default=None)
    p_gg.add_argument("--report-json", type=Path, default=None)
    p_gg.add_argument("--refit-iters", type=int, default=5)
    p_gg.add_argument("--joint-iters", type=int, default=3)
    p_gg.add_argument("--mode", choices=("log_then_weight_refit", "log_lloyd", "weight_mse"), default="log_then_weight_refit")

    p_st = sub.add_parser("self-test", help="Run pure-NumPy self-tests")
    p_st.add_argument("--dir", type=Path, default=None, help="Optional empty directory to keep test outputs")

    args = ap.parse_args()
    if args.cmd == "self-test":
        if args.dir is not None:
            args.dir.mkdir(parents=True, exist_ok=True)
            _self_test_impl(args.dir)
        else:
            with tempfile.TemporaryDirectory() as td:
                _self_test_impl(Path(td))
        return

    if args.cmd == "transcode-pack":
        summary = transcode_pack(
            in_pack=args.in_pack,
            out_pack=args.out_pack,
            out_ref_pack=args.out_ref_pack,
            use_bitcos=args.bitcos,
            importance_path=args.importance,
            load_cb_path=args.load_codebook,
            save_cb_path=args.save_codebook,
            report_json=args.report_json,
            refit_iters=args.refit_iters,
            joint_iters=args.joint_iters,
            mode=args.mode,
            verify_samples=args.verify_samples,
        )
        print(
            f"[scale_cb8] transcoded {summary['in_pack']} -> {summary['out_pack']}: "
            f"saved {summary['saved_mib']:.2f} MiB ({summary['saved_bytes']:,} B), "
            f"p0 mean_rel={summary['p0_mean_rel_scale_err_avg']*100:.3f}%, "
            f"p0 max_rel={summary['p0_max_rel_scale_err_worst']*100:.3f}%, "
            f"p0 weight_rel_l2={summary['p0_weight_rel_l2_avg']*100:.3f}% "
            f"in {summary['elapsed_s']}s"
        )
        return

    if args.cmd == "convert-gguf":
        res = convert_gguf(
            in_gguf=args.in_gguf,
            out_gguf=args.out_gguf,
            ts_pack_path=args.ts_pack,
            load_cb_path=args.load_codebook,
            save_cb_path=args.save_codebook,
            out_ts_pack=args.out_ts_pack,
            out_ref_ts_pack=args.out_ref_ts_pack,
            use_bitcos=args.bitcos,
            importance_path=args.importance,
            report_json=args.report_json,
            refit_iters=args.refit_iters,
            joint_iters=args.joint_iters,
            mode=args.mode,
        )
        print(
            f"[scale_cb8] converted GGUF {res['in_gguf']} -> {res['out_gguf']}: "
            f"modified {res['n_expert_tensors_modified']}/{res['n_tensors_total']} tensors "
            f"(types={res['expert_ggml_types']}) in {res['elapsed_s']}s"
        )


if __name__ == "__main__":
    main()
