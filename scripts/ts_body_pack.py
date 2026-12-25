#!/usr/bin/env python3
"""Convert Stage 2 P953/P2731 planes (.pt, pack_planes_g256) into body_ts.bin (TFVTSBD1) for TritSpeed Android.

Re-packs each 256-weight Stage 2 group (52 B/plane + 1 fp16 scale) into two 128-weight phone ptq blocks
(28 B/plane = 7 u32 words per plane, fp16 scale copied into plane 0 bytes 26..27 of both halves):
  - P953  (3 planes, weights 9/5/3):      84 B per 128 weights
  - P2731 (4 planes, weights 27/9/3/1):  112 B per 128 weights (special lm_head rows)

Binary layout (little-endian, matching engine/vulkan_m1/ts_body.zig byte-for-byte):
  header, 4096 bytes:
    0    magic "TFVTSBD1"
    8    u32 version (1)
    12   u32 alignment (4096)
    16   u32 n_signs
    20   u32 n_matrices
    24   u64 signs_off          (n_signs * 24 bytes)
    32   u64 index_off          (n_matrices * 80 bytes)
    40   u64 names_off
    48   u64 names_bytes
    56   u64 data_off           (4096-aligned start of weight & special-row payload)
    64   u64 file_bytes
    72   u8  source_sha256[32]
    104..4096 zero

  sign table at signs_off (24 bytes/entry):
    u32 block_size, u32 seed, u64 data_off, u64 reserved(0)
    sign payloads (block_size i8 bytes in {-1, +1}) lie before data_off.

  matrix index at index_off (80 bytes/entry):
    u32 name_off, u32 name_len, u32 rows, u32 cols,
    u32 rot_block, u32 rot_seed, u32 rot_sign_idx,
    u8 gear (0=P953, 1=P2731), u8 special_gear (0xFF=none, 1=P2731), u16 flags(0),
    u64 data_off, u64 data_bytes,
    u32 special_count, u32 reserved(0),
    u64 special_ids_off, u64 special_data_off, u64 special_data_bytes

Skips embed_tokens.weight and indexer.index_qk_proj (kept in the base checkpoint).
Reads rotation signs and special-row lists from NOTE-FOR-PHONE.md (next to the input .pt or via --note)
or from the .pt payload itself before falling back to RandomState(seed).

Usage:
  ts_body_pack.py <planes.pt> <out body_ts.bin> [--note NOTE-FOR-PHONE.md]
  ts_body_pack.py --check <planes.pt> <body_ts.bin> [--note NOTE-FOR-PHONE.md]
  ts_body_pack.py --self-test <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import pickle
import re
import struct
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

MAGIC = b"TFVTSBD1"
VERSION = 2
HEADER_BYTES = 4096
ALIGN = 4096
SIGN_ENTRY_BYTES = 24
MATRIX_ENTRY_BYTES = 80
GEAR_P953 = 0
GEAR_P2731 = 1
GEAR_PTQ1 = 2
GEAR_SIGN1 = 3
NO_SPECIAL_GEAR = 0xFF
NO_ROT_SIGN = 0xFFFFFFFF
HEAD_PROXY_NAME = "lm_head.proxy"
QWEN4_DEFAULT_VOCAB = 248320
QWEN4_DEFAULT_SPECIAL_START = 248044  # 276 chat/think/control special rows (248044..248319)

PLANE_WEIGHTS = {
    "P953": (9, 5, 3),
    "P2731": (27, 9, 3, 1),
    "PTQ1": (1,),
}
GEAR_ID = {"P953": GEAR_P953, "P2731": GEAR_P2731, "PTQ1": GEAR_PTQ1, "SIGN1": GEAR_SIGN1}
GEAR_NAME = {GEAR_P953: "P953", GEAR_P2731: "P2731", GEAR_PTQ1: "PTQ1", GEAR_SIGN1: "SIGN1"}

DEFAULT_ROT_SEEDS = {2048: 404, 512: 505, 256: 606, 128: 0}
SKIP_SUBSTRINGS = ("embed_tokens", "indexer.index_qk_proj", "mtp.")


def _align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) // a * a


# ---------------------------------------------------------------- Exact ptq1_0 28-byte plane codec
def _build_ptq_luts() -> tuple[np.ndarray, np.ndarray]:
    """Build exact inverse LUTs for GGML ptq1_0 / tq1_0 byte packing.

    Decoder (matches ts_m2_common.glsl, p953_common.glsl, ts_body.zig):
      trit[n] = (((uint8(q * pow3[n]) * 3) >> 8) - 1) in {-1, 0, +1}
    """
    pow3 = (1, 3, 9, 27, 81)
    lut5 = np.full(243, -1, dtype=np.int16)
    lut4 = np.full(81, -1, dtype=np.int16)
    for q in range(256):
        d = [(((q * p) & 0xFF) * 3) >> 8 for p in pow3]
        idx5 = d[0] * 81 + d[1] * 27 + d[2] * 9 + d[3] * 3 + d[4]
        if lut5[idx5] < 0:
            lut5[idx5] = q
        idx4 = d[0] * 27 + d[1] * 9 + d[2] * 3 + d[3]
        if lut4[idx4] < 0:
            lut4[idx4] = q
    assert (lut5 >= 0).all() and (lut4 >= 0).all(), "Incomplete ptq LUT"
    return lut5.astype(np.uint8), lut4.astype(np.uint8)


_PTQ_LUT5, _PTQ_LUT4 = _build_ptq_luts()


def encode_ptq_planes(trits_pm1: np.ndarray, scales_f16: np.ndarray) -> np.ndarray:
    """Encode trits [rows, nb128, P, 128] in {-1, 0, +1} + scales_f16 [rows, nb128] -> uint8 [rows, nb128, P, 28].

    Scale is placed in plane 0 bytes 26..27; bytes 26..27 of planes 1..P-1 are zero.
    """
    rows, nb128, P, width = trits_pm1.shape
    assert width == 128
    assert scales_f16.shape == (rows, nb128)
    d = (trits_pm1.astype(np.int16) + 1)  # {0, 1, 2}
    out = np.zeros((rows, nb128, P, 28), dtype=np.uint8)

    # Part 0: 80 trits -> 16 bytes x 5 digits (base 0, stride 16)
    p0 = d[..., 0:80].reshape(rows, nb128, P, 5, 16)
    idx0 = (
        p0[..., 0, :] * 81
        + p0[..., 1, :] * 27
        + p0[..., 2, :] * 9
        + p0[..., 3, :] * 3
        + p0[..., 4, :]
    )
    out[..., 0:16] = _PTQ_LUT5[idx0]

    # Part 1: 40 trits -> 8 bytes x 5 digits (base 80, stride 8)
    p1 = d[..., 80:120].reshape(rows, nb128, P, 5, 8)
    idx1 = (
        p1[..., 0, :] * 81
        + p1[..., 1, :] * 27
        + p1[..., 2, :] * 9
        + p1[..., 3, :] * 3
        + p1[..., 4, :]
    )
    out[..., 16:24] = _PTQ_LUT5[idx1]

    # Part 2: 8 trits -> 2 bytes x 4 digits (base 120, stride 2)
    p2 = d[..., 120:128].reshape(rows, nb128, P, 4, 2)
    idx2 = (
        p2[..., 0, :] * 27
        + p2[..., 1, :] * 9
        + p2[..., 2, :] * 3
        + p2[..., 3, :]
    )
    out[..., 24:26] = _PTQ_LUT4[idx2]

    # FP16 scale in plane 0 bytes 26..27
    sc_u8 = np.ascontiguousarray(scales_f16, dtype="<f2").view(np.uint8).reshape(rows, nb128, 2)
    out[:, :, 0, 26:28] = sc_u8
    return out


def decode_ptq_planes(raw_u8: np.ndarray, gear: str) -> np.ndarray:
    """Decode phone blocks uint8 [rows, nb128, P, 28] -> float32 [rows, nb128 * 128]."""
    w_vec = np.array(PLANE_WEIGHTS[gear], dtype=np.float32)
    P = len(w_vec)
    rows, nb128, p_in, b28 = raw_u8.shape
    assert p_in == P and b28 == 28
    pow3 = np.array([1, 3, 9, 27, 81], dtype=np.uint8)

    def dec(qs: np.ndarray, ndig: int) -> np.ndarray:
        q = (qs[..., None, :] * pow3[None, None, None, :ndig, None]).astype(np.uint8)
        return (((q.astype(np.uint16) * 3) >> 8).astype(np.int16) - 1).astype(np.float32)

    t0 = dec(raw_u8[..., 0:16], 5).reshape(rows, nb128, P, 80)
    t1 = dec(raw_u8[..., 16:24], 5).reshape(rows, nb128, P, 40)
    t2 = dec(raw_u8[..., 24:26], 4).reshape(rows, nb128, P, 8)
    trits = np.concatenate([t0, t1, t2], axis=-1)  # [rows, nb128, P, 128]
    int_sum = (trits * w_vec[None, None, :, None]).sum(axis=2)  # [rows, nb128, 128]
    sc = np.ascontiguousarray(raw_u8[:, :, 0, 26:28]).view("<f2").astype(np.float32)  # [rows, nb128, 1]
    return (int_sum * sc).reshape(rows, nb128 * 128)


# ---------------------------------------------------------------- Stage 2 g=256 unpack & re-pack
def unpack_g256_trits(planes_u8: np.ndarray) -> np.ndarray:
    """Unpack Stage 2 pack_planes_g256 bytes [rc, ng, P, 52] -> int8 trits [rc, ng, P, 256] in {-1, 0, +1}."""
    rc, ng, P, b52 = planes_u8.shape
    assert b52 == 52
    b = planes_u8.astype(np.int16)
    d0 = (b % 3) - 1
    d1 = ((b // 3) % 3) - 1
    d2 = ((b // 9) % 3) - 1
    d3 = ((b // 27) % 3) - 1
    d4 = ((b // 81) % 3) - 1
    trits = np.stack([d0, d1, d2, d3, d4], axis=-1).reshape(rc, ng, P, 260)[..., :256]
    return trits.astype(np.int8)


def unpack_g256_f32(planes_u8: np.ndarray, scales_f16: np.ndarray, gear: str) -> np.ndarray:
    """Exact numpy equivalent of qwen4_stage2_planes.unpack_planes_g256 -> float32 [rc, ng*256]."""
    rc, ng, P, _ = planes_u8.shape
    w_vec = np.array(PLANE_WEIGHTS[gear], dtype=np.float32)
    assert len(w_vec) == P
    trits = unpack_g256_trits(planes_u8).astype(np.float32)
    int_sum = (trits * w_vec[None, None, :, None]).sum(axis=2)  # [rc, ng, 256]
    sc = np.asarray(scales_f16, dtype=np.float32)[..., None]
    return (int_sum * sc).reshape(rc, ng * 256)


def row_bytes_for_gear(gear: str, cols: int) -> int:
    if gear == "P953":
        assert cols % 256 == 0, f"P953 requires cols % 256 == 0, got {cols}"
        kb = (cols // 2) + (cols // 8) + (cols // 128)
        return (kb + 15) & ~15
    if gear == "SIGN1":
        assert cols % 256 == 0, f"SIGN1 requires cols % 256 == 0, got {cols}"
        return (cols // 8) + 2
    assert cols % 128 == 0, f"{gear} requires cols % 128 == 0, got {cols}"
    return (cols // 128) * len(PLANE_WEIGHTS[gear]) * 28


def encode_p953_5b_rows(vals_i8: np.ndarray, scales_f16: np.ndarray) -> np.ndarray:
    """Encode P953 int values [rc, K] in {0, +-1..+-9, +-11, +-12, +-14, +-17} + scales [rc, K/256]
    into v2 5-bit packed rows uint8 [rc, align16(K/2 + K/8 + K/128)].
    """
    rc, cols = vals_i8.shape
    ng = cols // 256
    chunks = cols // 32
    assert cols % 256 == 0 and scales_f16.shape == (rc, ng)
    rb = row_bytes_for_gear("P953", cols)
    enc = vals_i8.astype(np.int32).copy()
    enc[enc == 17] = 15
    enc[enc == -17] = -15
    q = (enc & 31).astype(np.uint32).reshape(rc, chunks, 32)
    hi10 = q[:, :, 30] | (q[:, :, 31] << np.uint32(5))
    words = np.empty((rc, chunks, 5), dtype=np.uint32)
    for j in range(5):
        w = (
            q[:, :, 6 * j + 0]
            | (q[:, :, 6 * j + 1] << np.uint32(5))
            | (q[:, :, 6 * j + 2] << np.uint32(10))
            | (q[:, :, 6 * j + 3] << np.uint32(15))
            | (q[:, :, 6 * j + 4] << np.uint32(20))
            | (q[:, :, 6 * j + 5] << np.uint32(25))
            | (((hi10 >> np.uint32(2 * j)) & np.uint32(3)) << np.uint32(30))
        )
        words[:, :, j] = w
    out = np.zeros((rc, rb), dtype=np.uint8)
    wa_end = cols // 2
    wb_end = wa_end + cols // 8
    sc_end = wb_end + cols // 128
    out[:, :wa_end] = np.ascontiguousarray(words[:, :, :4], dtype="<u4").view(np.uint8).reshape(rc, wa_end)
    out[:, wa_end:wb_end] = np.ascontiguousarray(words[:, :, 4], dtype="<u4").view(np.uint8).reshape(rc, cols // 8)
    out[:, wb_end:sc_end] = np.ascontiguousarray(scales_f16, dtype="<f2").view(np.uint8).reshape(rc, cols // 128)
    return out


def decode_p953_5b_rows(raw_u8: np.ndarray, cols: int) -> np.ndarray:
    """Decode v2 5-bit packed P953 rows uint8 [rc, row_bytes] -> float32 [rc, cols]."""
    rc = raw_u8.shape[0]
    chunks = cols // 32
    ng = cols // 256
    wa_end = cols // 2
    wb_end = wa_end + cols // 8
    sc_end = wb_end + cols // 128
    wa = np.ascontiguousarray(raw_u8[:, :wa_end]).view("<u4").reshape(rc, chunks, 4)
    wb = np.ascontiguousarray(raw_u8[:, wa_end:wb_end]).view("<u4").reshape(rc, chunks)
    sc = np.ascontiguousarray(raw_u8[:, wb_end:sc_end]).view("<f2").astype(np.float32).reshape(rc, ng, 1)
    words = np.concatenate([wa, wb[:, :, None]], axis=2)  # [rc, chunks, 5]
    q = np.empty((rc, chunks, 32), dtype=np.uint32)
    for j in range(5):
        w = words[:, :, j]
        for p in range(6):
            q[:, :, 6 * j + p] = (w >> np.uint32(5 * p)) & np.uint32(31)
    hi10 = (
        (wa[:, :, 0] >> np.uint32(30))
        | ((wa[:, :, 1] >> np.uint32(28)) & np.uint32(12))
        | ((wa[:, :, 2] >> np.uint32(26)) & np.uint32(48))
        | ((wa[:, :, 3] >> np.uint32(24)) & np.uint32(192))
        | ((wb >> np.uint32(22)) & np.uint32(768))
    )
    q[:, :, 30] = hi10 & np.uint32(31)
    q[:, :, 31] = (hi10 >> np.uint32(5)) & np.uint32(31)
    s = np.where((q & 16) != 0, q.astype(np.int32) - 32, q.astype(np.int32))
    s = np.where(s == 15, 17, np.where(s == -15, -17, s)).astype(np.float32)
    return (s.reshape(rc, ng, 256) * sc).reshape(rc, cols)


def repack_g256_to_phone_bytes(
    planes_u8: np.ndarray,
    scales_f16: np.ndarray,
    gear: str,
    row_chunk: int = 8192,
) -> bytes:
    """Convert Stage 2 [Out, In/256, P, 52] + scales [Out, In/256] -> flat phone bytes
    (v2 5-bit packed for P953; 4-plane PTQ 112 B/128w for P2731)."""
    out_rows, ng, P, b52 = planes_u8.shape
    cols = ng * 256
    assert b52 == 52 and P == len(PLANE_WEIGHTS[gear])
    if gear != "P953":
        return repack_g256_to_ptq_bytes(planes_u8, scales_f16, gear, row_chunk=row_chunk)
    row_bytes = row_bytes_for_gear("P953", cols)
    buf = bytearray(out_rows * row_bytes)
    mv = memoryview(buf)
    for r0 in range(0, out_rows, row_chunk):
        r1 = min(out_rows, r0 + row_chunk)
        rc = r1 - r0
        trits256 = unpack_g256_trits(planes_u8[r0:r1])  # [rc, ng, 3, 256]
        vals = (
            9 * trits256[:, :, 0, :].astype(np.int16)
            + 5 * trits256[:, :, 1, :].astype(np.int16)
            + 3 * trits256[:, :, 2, :].astype(np.int16)
        ).astype(np.int8).reshape(rc, cols)
        enc = encode_p953_5b_rows(vals, np.asarray(scales_f16[r0:r1], dtype="<f2"))
        mv[r0 * row_bytes : r1 * row_bytes] = enc.tobytes()
    return bytes(buf)


def decode_phone_rows(raw_u8: np.ndarray, gear: str, cols: int) -> np.ndarray:
    if gear == "P953":
        return decode_p953_5b_rows(raw_u8, cols)
    nb128 = cols // 128
    P = len(PLANE_WEIGHTS[gear])
    return decode_ptq_planes(raw_u8.reshape(raw_u8.shape[0], nb128, P, 28), gear)


def encode_sign1_rows(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode rotated float32 rows [rows, K] (K % 256 == 0) into 1-bit SIGN1 idot4x8 layout + FP16 scales.

    Within each 32-weight chunk u, weight 4*c + b (c in 0..7, b in 0..3) is stored at bit (b*8 + c)
    of uint32 word u (1 => +1, 0 => -1), so `(word >> c) & 0x01010101u` directly yields 4 packed int8
    bits for `dotPacked4x8EXT`. Returns (w_u32 [rows, K/32] <u4, scales_f16 [rows] <f2).
    """
    w = np.asarray(w_f32, dtype=np.float32)
    rows, cols = w.shape
    assert cols % 256 == 0, f"SIGN1 requires cols % 256 == 0, got {cols}"
    scales = np.abs(w).mean(axis=1, dtype=np.float64).astype("<f2")
    bits = (w >= 0.0).reshape(rows, cols // 32, 8, 4).astype(np.uint32)
    shifts = (np.arange(4, dtype=np.uint32)[None, :] * np.uint32(8) + np.arange(8, dtype=np.uint32)[:, None])
    words = np.sum(bits << shifts[None, None, :, :], axis=(2, 3), dtype=np.uint32)
    return np.ascontiguousarray(words, dtype="<u4"), np.ascontiguousarray(scales, dtype="<f2")


def decode_sign1_rows(w_bytes_u8: np.ndarray, scales_f16: np.ndarray, cols: int) -> np.ndarray:
    """Decode SIGN1 bit-interleaved weights [rows, K/8] uint8 + scales [rows] f16 -> float32 [rows, K]."""
    rows = w_bytes_u8.shape[0]
    assert cols % 256 == 0 and w_bytes_u8.shape == (rows, cols // 8)
    words = np.ascontiguousarray(w_bytes_u8).view("<u4").reshape(rows, cols // 32)
    shifts = (np.arange(4, dtype=np.uint32)[None, :] * np.uint32(8) + np.arange(8, dtype=np.uint32)[:, None])
    bits = ((words[:, :, None, None] >> shifts[None, None, :, :]) & np.uint32(1)).reshape(rows, cols)
    signs = np.where(bits != 0, 1.0, -1.0).astype(np.float32)
    sc = np.asarray(scales_f16, dtype=np.float32).reshape(rows, 1)
    return signs * sc


def decode_sign1_matrix(raw_bytes: bytes | np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Decode planar SIGN1 matrix payload (W_bits[rows, K/8] followed by SC[rows] f16) -> float32 [rows, K]."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8) if isinstance(raw_bytes, (bytes, bytearray, memoryview)) else raw_bytes
    w_len = rows * (cols // 8)
    assert len(arr) == w_len + rows * 2
    w_u8 = arr[:w_len].reshape(rows, cols // 8)
    sc_f16 = np.ascontiguousarray(arr[w_len:]).view("<f2")
    return decode_sign1_rows(w_u8, sc_f16, cols)


def quantize_ptq1_rows(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize rotated float32 rows [rows, K] (K % 128 == 0) into 1-plane per-128 PTQ1.

    Matches the #35 head shortlist recipe: threshold 0.5 * absmean per 128-weight group,
    least-squares FP16 scale s = (g * t).sum / max(|t|.sum, 1).
    Returns (trits_pm1 [rows, K/128, 1, 128] int8, scales_f16 [rows, K/128] float16).
    """
    rows, cols = w_f32.shape
    assert cols % 128 == 0, f"PTQ1 requires cols % 128 == 0, got {cols}"
    nb128 = cols // 128
    g = np.asarray(w_f32, dtype=np.float32).reshape(rows, nb128, 128)
    a = np.abs(g).mean(axis=-1, keepdims=True)
    trits = (g > (0.5 * a)).astype(np.int8) - (g < (-0.5 * a)).astype(np.int8)
    tf = trits.astype(np.float32)
    denom = np.maximum(np.abs(tf).sum(axis=-1), 1.0)
    scales = (g * tf).sum(axis=-1) / denom
    return trits[:, :, None, :], np.asarray(scales, dtype="<f2")


def encode_f32_to_ptq1_bytes(w_f32: np.ndarray, row_chunk: int = 8192) -> bytes:
    """Quantize rotated float32 [rows, K] -> packed PTQ1 bytes [rows, (K/128) * 28]."""
    rows, cols = w_f32.shape
    row_bytes = row_bytes_for_gear("PTQ1", cols)
    buf = bytearray(rows * row_bytes)
    mv = memoryview(buf)
    for r0 in range(0, rows, row_chunk):
        r1 = min(rows, r0 + row_chunk)
        trits, sc = quantize_ptq1_rows(w_f32[r0:r1])
        enc = encode_ptq_planes(trits, sc)
        mv[r0 * row_bytes : r1 * row_bytes] = enc.tobytes()
    return bytes(buf)


def build_lm_head_proxy_bytes(sp: dict[str, Any], proxy_gear: str = "PTQ1", row_chunk: int = 8192) -> bytes:
    """Build full-vocabulary proxy bytes (PTQ1 or SIGN1) for an lm_head spec (regular P953 + special P2731 rows).

    Both regular rows and special P2731 rows are decoded to their rotated float32 weights and
    quantized into PTQ1 (28 B/128w) or mean-centered SIGN1 (planar W_bits + FP16 row scales),
    placed at their true vocab row indices 0..rows-1.
    """
    rows = sp["rows"]
    cols = sp["cols"]
    gear = sp["gear"]
    if proxy_gear == "SIGN1":
        w_rb = cols // 8
        w_buf = bytearray(rows * w_rb)
        sc_arr = np.zeros(rows, dtype="<f2")
        w_mv = memoryview(w_buf)

        # Pass 1: compute exact FP64 row mean (zero runtime cost; removes embedding cone anisotropy).
        mean_sum = np.zeros(cols, dtype=np.float64)
        if sp["kind"] == "split_head":
            reg = sp["pkg_reg"]
            reg_p, reg_s = _to_numpy(reg["planes_u8"]), _to_numpy(reg["scales_fp16"])
            spc = sp["pkg_spc"]
            spc_p, spc_s = _to_numpy(spc["planes_u8"]), _to_numpy(spc["scales_fp16"])
            for r0 in range(0, reg_p.shape[0], row_chunk):
                r1 = min(reg_p.shape[0], r0 + row_chunk)
                mean_sum += unpack_g256_f32(reg_p[r0:r1], reg_s[r0:r1], gear).sum(axis=0, dtype=np.float64)
            mean_sum += unpack_g256_f32(spc_p, spc_s, sp["special_gear"]).sum(axis=0, dtype=np.float64)
        else:
            pkg = sp["pkg"]
            p_u8, s_f16 = _to_numpy(pkg["planes_u8"]), _to_numpy(pkg["scales_fp16"])
            sp_ids_f = sp["special_ids"]
            sp_set_f = set(int(x) for x in sp_ids_f.tolist()) if (sp["pkg_spc"] is not None and sp_ids_f is not None) else set()
            for r0 in range(0, rows, row_chunk):
                r1 = min(rows, r0 + row_chunk)
                wf = unpack_g256_f32(p_u8[r0:r1], s_f16[r0:r1], gear)
                if sp_set_f:
                    keep = [i for i in range(r1 - r0) if (r0 + i) not in sp_set_f]
                    if keep:
                        mean_sum += wf[keep].sum(axis=0, dtype=np.float64)
                else:
                    mean_sum += wf.sum(axis=0, dtype=np.float64)
            if sp["pkg_spc"] is not None and sp_ids_f is not None and len(sp_ids_f) > 0:
                spc = sp["pkg_spc"]
                mean_sum += unpack_g256_f32(_to_numpy(spc["planes_u8"]), _to_numpy(spc["scales_fp16"]), sp["special_gear"]).sum(axis=0, dtype=np.float64)
        mean_w = (mean_sum / float(rows)).astype(np.float32)

        # Pass 2: subtract mean_w and encode SIGN1 planar (W_bits[rows, K/8] + SC[rows]).
        if sp["kind"] == "split_head":
            reg = sp["pkg_reg"]
            reg_p, reg_s = _to_numpy(reg["planes_u8"]), _to_numpy(reg["scales_fp16"])
            spc = sp["pkg_spc"]
            spc_p, spc_s = _to_numpy(spc["planes_u8"]), _to_numpy(spc["scales_fp16"])
            sp_ids = sp["special_ids"]
            spc_rows = len(sp_ids)
            tail_contiguous = np.array_equal(sp_ids, np.arange(rows - spc_rows, rows, dtype=np.uint32))
            if tail_contiguous:
                n_reg = reg_p.shape[0]
                for r0 in range(0, n_reg, row_chunk):
                    r1 = min(n_reg, r0 + row_chunk)
                    w_f32 = unpack_g256_f32(reg_p[r0:r1], reg_s[r0:r1], gear) - mean_w[None, :]
                    wu, sc = encode_sign1_rows(w_f32)
                    w_mv[r0 * w_rb : r1 * w_rb] = wu.tobytes()
                    sc_arr[r0:r1] = sc
            else:
                sp_set = set(int(x) for x in sp_ids.tolist())
                reg_to_full = [r for r in range(rows) if r not in sp_set]
                n_reg = reg_p.shape[0]
                for r0 in range(0, n_reg, row_chunk):
                    r1 = min(n_reg, r0 + row_chunk)
                    w_f32 = unpack_g256_f32(reg_p[r0:r1], reg_s[r0:r1], gear) - mean_w[None, :]
                    wu, sc = encode_sign1_rows(w_f32)
                    wu_b = wu.view(np.uint8).reshape(r1 - r0, w_rb)
                    for local_i in range(r1 - r0):
                        full_r = reg_to_full[r0 + local_i]
                        w_mv[full_r * w_rb : (full_r + 1) * w_rb] = wu_b[local_i].tobytes()
                        sc_arr[full_r] = sc[local_i]
            sp_f32 = unpack_g256_f32(spc_p, spc_s, sp["special_gear"]) - mean_w[None, :]
            sp_wu, sp_sc = encode_sign1_rows(sp_f32)
            sp_wu_b = sp_wu.view(np.uint8).reshape(spc_rows, w_rb)
            for si, rid in enumerate(sp_ids.tolist()):
                w_mv[rid * w_rb : (rid + 1) * w_rb] = sp_wu_b[si].tobytes()
                sc_arr[rid] = sp_sc[si]
            return bytes(w_buf) + sc_arr.tobytes()

        pkg = sp["pkg"]
        p_u8, s_f16 = _to_numpy(pkg["planes_u8"]), _to_numpy(pkg["scales_fp16"])
        for r0 in range(0, rows, row_chunk):
            r1 = min(rows, r0 + row_chunk)
            w_f32 = unpack_g256_f32(p_u8[r0:r1], s_f16[r0:r1], gear) - mean_w[None, :]
            wu, sc = encode_sign1_rows(w_f32)
            w_mv[r0 * w_rb : r1 * w_rb] = wu.tobytes()
            sc_arr[r0:r1] = sc
        if sp["pkg_spc"] is not None and sp["special_ids"] is not None and len(sp["special_ids"]) > 0:
            spc = sp["pkg_spc"]
            sp_ids = sp["special_ids"]
            sp_f32 = unpack_g256_f32(_to_numpy(spc["planes_u8"]), _to_numpy(spc["scales_fp16"]), sp["special_gear"]) - mean_w[None, :]
            sp_wu, sp_sc = encode_sign1_rows(sp_f32)
            sp_wu_b = sp_wu.view(np.uint8).reshape(len(sp_ids), w_rb)
            for si, rid in enumerate(sp_ids.tolist()):
                w_mv[rid * w_rb : (rid + 1) * w_rb] = sp_wu_b[si].tobytes()
                sc_arr[rid] = sp_sc[si]
        return bytes(w_buf) + sc_arr.tobytes()

    row_bytes = row_bytes_for_gear("PTQ1", cols)
    buf = bytearray(rows * row_bytes)
    mv = memoryview(buf)

    if sp["kind"] == "split_head":
        reg = sp["pkg_reg"]
        reg_p = _to_numpy(reg["planes_u8"])
        reg_s = _to_numpy(reg["scales_fp16"])
        spc = sp["pkg_spc"]
        spc_p = _to_numpy(spc["planes_u8"])
        spc_s = _to_numpy(spc["scales_fp16"])
        sp_ids = sp["special_ids"]
        spc_rows = len(sp_ids)
        tail_contiguous = np.array_equal(sp_ids, np.arange(rows - spc_rows, rows, dtype=np.uint32))

        if tail_contiguous:
            n_reg = reg_p.shape[0]
            for r0 in range(0, n_reg, row_chunk):
                r1 = min(n_reg, r0 + row_chunk)
                w_f32 = unpack_g256_f32(reg_p[r0:r1], reg_s[r0:r1], gear)
                trits, sc = quantize_ptq1_rows(w_f32)
                mv[r0 * row_bytes : r1 * row_bytes] = encode_ptq_planes(trits, sc).tobytes()
        else:
            sp_set = set(int(x) for x in sp_ids.tolist())
            reg_to_full = [r for r in range(rows) if r not in sp_set]
            n_reg = reg_p.shape[0]
            assert len(reg_to_full) == n_reg
            for r0 in range(0, n_reg, row_chunk):
                r1 = min(n_reg, r0 + row_chunk)
                w_f32 = unpack_g256_f32(reg_p[r0:r1], reg_s[r0:r1], gear)
                trits, sc = quantize_ptq1_rows(w_f32)
                enc = encode_ptq_planes(trits, sc).reshape(r1 - r0, row_bytes)
                for local_i in range(r1 - r0):
                    full_r = reg_to_full[r0 + local_i]
                    mv[full_r * row_bytes : (full_r + 1) * row_bytes] = enc[local_i].tobytes()

        sp_f32 = unpack_g256_f32(spc_p, spc_s, sp["special_gear"])
        sp_trits, sp_sc = quantize_ptq1_rows(sp_f32)
        sp_enc = encode_ptq_planes(sp_trits, sp_sc).reshape(spc_rows, row_bytes)
        for si, rid in enumerate(sp_ids.tolist()):
            mv[rid * row_bytes : (rid + 1) * row_bytes] = sp_enc[si].tobytes()
        return bytes(buf)

    pkg = sp["pkg"]
    p_u8 = _to_numpy(pkg["planes_u8"])
    s_f16 = _to_numpy(pkg["scales_fp16"])
    for r0 in range(0, rows, row_chunk):
        r1 = min(rows, r0 + row_chunk)
        w_f32 = unpack_g256_f32(p_u8[r0:r1], s_f16[r0:r1], gear)
        trits, sc = quantize_ptq1_rows(w_f32)
        mv[r0 * row_bytes : r1 * row_bytes] = encode_ptq_planes(trits, sc).tobytes()
    if sp["pkg_spc"] is not None and sp["special_ids"] is not None:
        spc = sp["pkg_spc"]
        sp_ids = sp["special_ids"]
        sp_f32 = unpack_g256_f32(_to_numpy(spc["planes_u8"]), _to_numpy(spc["scales_fp16"]), sp["special_gear"])
        sp_trits, sp_sc = quantize_ptq1_rows(sp_f32)
        sp_enc = encode_ptq_planes(sp_trits, sp_sc).reshape(len(sp_ids), row_bytes)
        for si, rid in enumerate(sp_ids.tolist()):
            mv[rid * row_bytes : (rid + 1) * row_bytes] = sp_enc[si].tobytes()
    return bytes(buf)


def repack_g256_to_ptq_bytes(
    planes_u8: np.ndarray,
    scales_f16: np.ndarray,
    gear: str,
    row_chunk: int = 8192,
) -> bytes:
    """Convert Stage 2 [Out, In/256, P, 52] + scales [Out, In/256] -> flat phone ptq bytes [Out, In/128, P, 28]."""
    out_rows, ng, P, b52 = planes_u8.shape
    assert b52 == 52 and P == len(PLANE_WEIGHTS[gear])
    nb128 = ng * 2
    row_bytes = nb128 * P * 28
    buf = bytearray(out_rows * row_bytes)
    mv = memoryview(buf)
    for r0 in range(0, out_rows, row_chunk):
        r1 = min(out_rows, r0 + row_chunk)
        rc = r1 - r0
        trits256 = unpack_g256_trits(planes_u8[r0:r1])  # [rc, ng, P, 256]
        # Split each 256-group into two 128-halves: [rc, ng, P, 2, 128] -> [rc, ng*2, P, 128]
        trits128 = trits256.reshape(rc, ng, P, 2, 128).transpose(0, 1, 3, 2, 4).reshape(rc, nb128, P, 128)
        # Copy each 256-group's fp16 scale into both 128-halves
        sc128 = np.repeat(np.asarray(scales_f16[r0:r1], dtype="<f2"), 2, axis=1)  # [rc, nb128]
        enc = encode_ptq_planes(trits128, sc128)  # [rc, nb128, P, 28]
        raw = enc.tobytes()
        mv[r0 * row_bytes : r1 * row_bytes] = raw
    return bytes(buf)


# ---------------------------------------------------------------- Rotation signs & NOTE-FOR-PHONE.md
def choose_rot_block(in_features: int) -> int:
    if in_features % 2048 == 0:
        return 2048
    if in_features % 512 == 0:
        return 512
    if in_features % 256 == 0:
        return 256
    raise ValueError(f"Expected input dimension divisible by 256, got {in_features}")


def normalize_tensor_name(name: str) -> str:
    """Normalize Stage 2 short names (model.layers.*) to HF safetensors names (model.language_model.layers.*)."""
    if name.startswith("model.language_model.") or name == "lm_head.weight":
        return name
    if name.startswith("model."):
        return "model.language_model." + name[len("model."):]
    return name


def should_skip_tensor(name: str) -> bool:
    return any(s in name for s in SKIP_SUBSTRINGS)


def parse_note_for_phone(note_path: Path) -> dict[str, Any]:
    """Parse optional NOTE-FOR-PHONE.md for explicit sign vectors, seeds, or special head row IDs.

    Supports:
      - JSON code blocks containing `rot_signs` / `signs` / `rot_seeds` / `special_row_ids` / `special_row_start`
      - Sidecar `.npy` / `.bin` / `.json` paths mentioned next to NOTE-FOR-PHONE.md
      - Inline `B=2048 ... seed=404` / `2048: 404` seed overrides
      - Inline `special_rows: 248044..248319` or `[248044, ...]` ranges
    """
    res: dict[str, Any] = {"signs": {}, "seeds": {}, "special_row_ids": None, "special_row_start": None}
    if not note_path.is_file():
        return res
    text = note_path.read_text(encoding="utf-8", errors="replace")

    # 1. Check fenced JSON blocks
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S):
        try:
            obj = json.loads(m.group(1))
        except Exception:
            continue
        if isinstance(obj.get("rot_seeds"), dict):
            for k, v in obj["rot_seeds"].items():
                res["seeds"][int(k)] = int(v)
        for sk in ("rot_signs", "signs"):
            if isinstance(obj.get(sk), dict):
                for k, v in obj[sk].items():
                    B = int(k)
                    if isinstance(v, list) and len(v) == B:
                        arr = np.asarray(v, dtype=np.int8)
                        if set(np.unique(arr).tolist()).issubset({-1, 1}):
                            res["signs"][B] = arr
                    elif isinstance(v, str):
                        p = (note_path.parent / v).resolve()
                        if p.is_file():
                            arr = _load_sign_file(p, B)
                            if arr is not None:
                                res["signs"][B] = arr
        if isinstance(obj.get("special_row_ids"), list):
            res["special_row_ids"] = [int(x) for x in obj["special_row_ids"]]
        if "special_row_start" in obj and obj["special_row_start"] is not None:
            res["special_row_start"] = int(obj["special_row_start"])

    # 2. Check inline seed declarations like `B=2048 (seed 404)` or `2048: seed=404`
    for m in re.finditer(r"(?:B\s*=\s*)?(2048|512|256)\b[^\n]{0,40}?seed\s*[=:]?\s*(\d+)", text, flags=re.I):
        B, seed = int(m.group(1)), int(m.group(2))
        res["seeds"].setdefault(B, seed)

    # 3. Check sidecar sign files like `signs_2048.bin` / `rot_signs_2048.npy` in the same directory
    for B in (2048, 512, 256):
        if B in res["signs"]:
            continue
        for pat in (f"signs_{B}.bin", f"rot_signs_{B}.bin", f"signs_{B}.npy", f"rot_signs_{B}.npy"):
            p = note_path.parent / pat
            if p.is_file():
                arr = _load_sign_file(p, B)
                if arr is not None:
                    res["signs"][B] = arr
                    break

    # 4. Check explicit special row range `248044..248319`
    if res["special_row_ids"] is None:
        m = re.search(r"special[^\n]{0,40}?(\d{4,7})\s*(?:\.\.|[-–])\s*(\d{4,7})", text, flags=re.I)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            if hi >= lo:
                res["special_row_start"] = lo
                res["special_row_ids"] = list(range(lo, hi + 1))

    return res


def _load_sign_file(path: Path, B: int) -> np.ndarray | None:
    if path.suffix == ".npy":
        arr = np.load(path).astype(np.int8).reshape(-1)
    else:
        raw = path.read_bytes()
        if len(raw) == B:
            arr = np.frombuffer(raw, dtype=np.int8).copy()
        else:
            return None
    if arr.shape != (B,) or not set(np.unique(arr).tolist()).issubset({-1, 1}):
        return None
    return arr


def resolve_signs(ckpt: dict[str, Any], note_info: dict[str, Any]) -> tuple[dict[int, np.ndarray], dict[int, int]]:
    """Resolve B in {256, 512, 2048} sign vectors in priority order:
    1) NOTE-FOR-PHONE.md explicit signs
    2) Checkpoint embedded `rot_signs` / `signs`
    3) RandomState(seed) using NOTE-FOR-PHONE.md seed -> checkpoint `rot_seeds` -> defaults (404/505/606).
    """
    seeds: dict[int, int] = dict(DEFAULT_ROT_SEEDS)
    if isinstance(ckpt.get("rot_seeds"), dict):
        for k, v in ckpt["rot_seeds"].items():
            seeds[int(k)] = int(v)
    for k, v in note_info.get("seeds", {}).items():
        seeds[int(k)] = int(v)

    signs: dict[int, np.ndarray] = {}
    for sk in ("rot_signs", "signs"):
        if isinstance(ckpt.get(sk), dict):
            for k, v in ckpt[sk].items():
                B = int(k)
                arr = _to_numpy(v).astype(np.int8).reshape(-1)
                if arr.shape == (B,) and set(np.unique(arr).tolist()).issubset({-1, 1}):
                    signs[B] = arr
    for B, arr in note_info.get("signs", {}).items():
        signs[B] = arr

    for B in (256, 512, 2048):
        if B not in signs:
            seed = seeds[B]
            signs[B] = np.random.RandomState(seed).choice([-1, 1], size=B).astype(np.int8)
    return signs, seeds


def _to_numpy(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


_TORCH_STORAGE_DTYPE = {
    "ByteStorage": np.dtype("<u1"),
    "CharStorage": np.dtype("<i1"),
    "ShortStorage": np.dtype("<i2"),
    "IntStorage": np.dtype("<i4"),
    "LongStorage": np.dtype("<i8"),
    "HalfStorage": np.dtype("<f2"),
    "FloatStorage": np.dtype("<f4"),
    "DoubleStorage": np.dtype("<f8"),
    "BFloat16Storage": np.dtype("<u2"),
    "BoolStorage": np.dtype("?"),
    "UntypedStorage": np.dtype("<u1"),
}


def _rebuild_tensor_v2(storage: np.ndarray, storage_offset: int, size: tuple[int, ...], stride: tuple[int, ...], *args: Any) -> np.ndarray:
    itemsize = storage.dtype.itemsize
    if not size:
        return storage[storage_offset : storage_offset + 1].reshape(())
    byte_strides = tuple(int(s) * itemsize for s in stride)
    base = storage[int(storage_offset) :]
    arr = np.lib.stride_tricks.as_strided(base, shape=tuple(int(d) for d in size), strides=byte_strides)
    return np.ascontiguousarray(arr)


def _load_planes_pt_pure_python(path: Path) -> dict[str, Any]:
    """Read a PyTorch .pt ZIP archive (or plain pickle) without requiring PyTorch to be installed."""
    if not zipfile.is_zipfile(path):
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, dict):
            raise SystemExit(f"REFUSE: {path} did not contain a dict")
        return obj

    with zipfile.ZipFile(path, "r") as zf:
        pkl_name = next((n for n in zf.namelist() if n.endswith("/data.pkl") or n == "data.pkl"), None)
        if pkl_name is None:
            raise SystemExit(f"REFUSE: {path} is a zip without data.pkl")
        prefix = pkl_name[: -len("data.pkl")]
        storage_cache: dict[str, np.ndarray] = {}

        class _StorageType:
            def __init__(self, dtype: np.dtype):
                self.dtype = dtype

        class _TorchUnpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str) -> Any:
                if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
                    return _rebuild_tensor_v2
                if module == "torch" and name in _TORCH_STORAGE_DTYPE:
                    return _StorageType(_TORCH_STORAGE_DTYPE[name])
                if module == "torch" and name == "Size":
                    return tuple
                return super().find_class(module, name)

            def persistent_load(self, pid: Any) -> Any:
                # PyTorch format: ('storage', StorageType, key, location, numel)
                if isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage":
                    st_cls, key, _loc, numel = pid[1], str(pid[2]), pid[3], int(pid[4])
                    dtype = getattr(st_cls, "dtype", np.dtype("<u1"))
                    cache_k = f"{key}:{dtype.str}"
                    if cache_k not in storage_cache:
                        raw = zf.read(f"{prefix}data/{key}")
                        storage_cache[cache_k] = np.frombuffer(raw, dtype=dtype, count=numel).copy()
                    return storage_cache[cache_k]
                raise pickle.UnpicklingError(f"Unsupported persistent id: {pid!r}")

        with zf.open(pkl_name, "r") as pf:
            obj = _TorchUnpickler(io.BytesIO(pf.read())).load()
    if not isinstance(obj, dict):
        raise SystemExit(f"REFUSE: {path} did not contain a dict")
    return obj


def _load_planes_pt(path: Path) -> dict[str, Any]:
    try:
        import torch  # type: ignore
    except ImportError:
        return _load_planes_pt_pure_python(path)
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        raise SystemExit(f"REFUSE: {path} did not contain a dict")
    return obj


def _extract_matrix_specs(
    ckpt: dict[str, Any],
    note_info: dict[str, Any],
) -> list[dict[str, Any]]:
    """Normalize checkpoint `tensors` into a list of matrix conversion specs."""
    tensors = ckpt.get("tensors")
    if not isinstance(tensors, dict):
        # Allow a bare {name: pkg} dict too
        tensors = ckpt
    default_sp_start = note_info.get("special_row_start")
    if default_sp_start is None:
        default_sp_start = ckpt.get("special_row_start")

    out: list[dict[str, Any]] = []
    skipped: list[str] = []
    for raw_name in sorted(tensors.keys()):
        if should_skip_tensor(raw_name):
            skipped.append(raw_name)
            continue
        pkg = tensors[raw_name]
        if not isinstance(pkg, dict):
            skipped.append(raw_name)
            continue
        norm_name = normalize_tensor_name(raw_name)

        # Case A: Split lm_head format (`regular_0_248043` + `special_248044_248319` or `regular` + `special`)
        reg_key = next((k for k in pkg.keys() if k.startswith("regular")), None)
        spc_key = next((k for k in pkg.keys() if k.startswith("special") and isinstance(pkg[k], dict)), None)
        if reg_key is not None and spc_key is not None:
            pkg_reg = pkg[reg_key]
            pkg_spc = pkg[spc_key]
            reg_rows, cols = (int(pkg_reg["shape"][0]), int(pkg_reg["shape"][1]))
            spc_rows, spc_cols = (int(pkg_spc["shape"][0]), int(pkg_spc["shape"][1]))
            assert cols == spc_cols, f"{raw_name}: regular cols {cols} != special cols {spc_cols}"
            total_rows = reg_rows + spc_rows
            if "special_row_ids" in pkg:
                sp_ids = np.asarray(pkg["special_row_ids"], dtype=np.uint32)
            elif note_info.get("special_row_ids") is not None and len(note_info["special_row_ids"]) == spc_rows:
                sp_ids = np.asarray(note_info["special_row_ids"], dtype=np.uint32)
            else:
                m = re.search(r"special_(\d+)_(\d+)", spc_key)
                sp_start = int(m.group(1)) if m else (int(default_sp_start) if default_sp_start is not None else reg_rows)
                sp_ids = np.arange(sp_start, sp_start + spc_rows, dtype=np.uint32)
            assert len(sp_ids) == spc_rows
            out.append({
                "raw_name": raw_name,
                "name": norm_name,
                "kind": "split_head",
                "rows": total_rows,
                "cols": cols,
                "gear": str(pkg_reg["gear"]),
                "special_gear": str(pkg_spc["gear"]),
                "pkg_reg": pkg_reg,
                "pkg_spc": pkg_spc,
                "special_ids": sp_ids,
            })
            continue

        # Case B: Single-gear matrix (optionally with an attached `special_rows` override dict)
        gear = pkg.get("gear")
        if gear not in GEAR_ID:
            skipped.append(f"{raw_name} (gear={gear})")
            continue
        rows, cols = int(pkg["shape"][0]), int(pkg["shape"][1])
        sp_pkg = pkg.get("special") if isinstance(pkg.get("special"), dict) else None
        sp_ids = np.asarray(pkg["special_row_ids"], dtype=np.uint32) if "special_row_ids" in pkg else None
        out.append({
            "raw_name": raw_name,
            "name": norm_name,
            "kind": "flat",
            "rows": rows,
            "cols": cols,
            "gear": str(gear),
            "special_gear": str(sp_pkg["gear"]) if sp_pkg is not None else None,
            "pkg": pkg,
            "pkg_spc": sp_pkg,
            "special_ids": sp_ids,
        })

    if skipped:
        print(f"ts_body_pack: skipped {len(skipped)} non-body/excluded tensors (e.g. {', '.join(skipped[:4])})", file=sys.stderr)
    return out


# ---------------------------------------------------------------- Pack & Verify
def sha256_file(path: Path) -> bytes:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.digest()


def pack_body(src_pt: Path, dst_bin: Path, note_path: Path | None = None, emit_head_proxy: bool = True, proxy_gear: str = "SIGN1") -> None:
    proxy_gear = proxy_gear.upper()
    assert proxy_gear in ("SIGN1", "PTQ1"), f"unsupported proxy_gear {proxy_gear}"
    if note_path is None:
        auto_note = src_pt.parent / "NOTE-FOR-PHONE.md"
        if auto_note.is_file():
            note_path = auto_note
    note_info = parse_note_for_phone(note_path) if note_path is not None else {}
    ckpt = _load_planes_pt(src_pt)
    signs_map, seeds_map = resolve_signs(ckpt, note_info)
    specs = _extract_matrix_specs(ckpt, note_info)
    if not specs:
        raise SystemExit("REFUSE: no P953/P2731 matrices found in input")

    if emit_head_proxy:
        lm_sp = next((s for s in specs if s["name"] == "lm_head.weight"), None)
        if lm_sp is not None and not any(s["name"] == HEAD_PROXY_NAME for s in specs):
            specs.append({
                "raw_name": HEAD_PROXY_NAME,
                "name": HEAD_PROXY_NAME,
                "kind": "lm_proxy",
                "rows": lm_sp["rows"],
                "cols": lm_sp["cols"],
                "gear": proxy_gear,
                "special_gear": None,
                "src_lm": lm_sp,
                "special_ids": lm_sp["special_ids"],
            })

    src_sha = sha256_file(src_pt)
    sign_order = [256, 512, 2048]
    sign_idx_of = {B: i for i, B in enumerate(sign_order)}

    # Build names blob
    names_blob = bytearray()
    name_spans: list[tuple[int, int]] = []
    for sp in specs:
        nb = sp["name"].encode("utf-8")
        name_spans.append((len(names_blob), len(nb)))
        names_blob.extend(nb)

    n_signs = len(sign_order)
    n_matrices = len(specs)
    signs_off = HEADER_BYTES
    index_off = signs_off + n_signs * SIGN_ENTRY_BYTES
    names_off = index_off + n_matrices * MATRIX_ENTRY_BYTES
    names_bytes = len(names_blob)

    # Place sign payloads right after names_blob, 64-byte aligned, before data_off
    cur = _align_up(names_off + names_bytes, 64)
    sign_data_offs: list[int] = []
    for B in sign_order:
        sign_data_offs.append(cur)
        cur = _align_up(cur + B, 64)
    data_off = _align_up(cur, ALIGN)

    tmp_bin = dst_bin.with_suffix(dst_bin.suffix + ".tmp")
    entries_packed = bytearray()

    with open(tmp_bin, "wb") as f:
        # Reserve metadata region; rewrite at end once all offsets and file_bytes are finalized
        f.write(b"\x00" * data_off)
        cur_data = data_off
        total_w_bytes = 0

        for idx, sp in enumerate(specs):
            rows = sp["rows"]
            cols = sp["cols"]
            gear = sp["gear"]
            rot_B = choose_rot_block(cols)
            rot_seed = seeds_map[rot_B]
            rot_sidx = sign_idx_of[rot_B]
            row_bytes = row_bytes_for_gear(gear, cols)
            mat_data_bytes = rows * row_bytes

            # Align matrix data to 4096
            pad = _align_up(cur_data, ALIGN) - cur_data
            if pad:
                f.write(b"\x00" * pad)
                cur_data += pad
            mat_data_off = cur_data

            if sp["kind"] == "lm_proxy":
                proxy_raw = build_lm_head_proxy_bytes(sp["src_lm"], proxy_gear=gear)
                assert len(proxy_raw) == mat_data_bytes
                f.write(proxy_raw)
                cur_data += mat_data_bytes
                total_w_bytes += mat_data_bytes

                sp_ids = sp["special_ids"]
                if sp_ids is not None and len(sp_ids) > 0:
                    pad = _align_up(cur_data, 64) - cur_data
                    if pad:
                        f.write(b"\x00" * pad)
                        cur_data += pad
                    sp_ids_off = cur_data
                    f.write(np.ascontiguousarray(sp_ids, dtype="<u4").tobytes())
                    cur_data += len(sp_ids) * 4
                    sp_cnt = len(sp_ids)
                else:
                    sp_ids_off = 0
                    sp_cnt = 0
                sp_gear_id = NO_SPECIAL_GEAR
                sp_data_off = 0
                sp_data_bytes = 0
            elif sp["kind"] == "split_head":
                reg = sp["pkg_reg"]
                reg_planes = _to_numpy(reg["planes_u8"])
                reg_scales = _to_numpy(reg["scales_fp16"])
                reg_raw = repack_g256_to_phone_bytes(reg_planes, reg_scales, gear)
                sp_ids = sp["special_ids"]
                spc_rows = len(sp_ids)
                # Build full-row P953 buffer: place regular rows in non-special slots (contiguous 0..reg_rows-1
                # when special rows are the tail, or scattered when arbitrary IDs are given)
                if np.array_equal(sp_ids, np.arange(rows - spc_rows, rows, dtype=np.uint32)):
                    f.write(reg_raw)
                    tail_zeros = mat_data_bytes - len(reg_raw)
                    if tail_zeros > 0:
                        f.write(b"\x00" * tail_zeros)
                else:
                    full_buf = bytearray(mat_data_bytes)
                    sp_set = set(int(x) for x in sp_ids.tolist())
                    reg_i = 0
                    for r in range(rows):
                        if r in sp_set:
                            continue
                        full_buf[r * row_bytes : (r + 1) * row_bytes] = reg_raw[reg_i * row_bytes : (reg_i + 1) * row_bytes]
                        reg_i += 1
                    assert reg_i == reg_planes.shape[0]
                    f.write(full_buf)
                cur_data += mat_data_bytes
                total_w_bytes += mat_data_bytes

                # Special rows IDs + P2731 blocks
                pad = _align_up(cur_data, 64) - cur_data
                if pad:
                    f.write(b"\x00" * pad)
                    cur_data += pad
                sp_ids_off = cur_data
                f.write(np.ascontiguousarray(sp_ids, dtype="<u4").tobytes())
                cur_data += spc_rows * 4

                pad = _align_up(cur_data, 64) - cur_data
                if pad:
                    f.write(b"\x00" * pad)
                    cur_data += pad
                sp_data_off = cur_data
                spc = sp["pkg_spc"]
                sp_gear = sp["special_gear"]
                sp_raw = repack_g256_to_phone_bytes(_to_numpy(spc["planes_u8"]), _to_numpy(spc["scales_fp16"]), sp_gear)
                f.write(sp_raw)
                sp_data_bytes = len(sp_raw)
                cur_data += sp_data_bytes
                total_w_bytes += sp_data_bytes
                sp_gear_id = GEAR_ID[sp_gear]
                sp_cnt = spc_rows
            else:
                pkg = sp["pkg"]
                raw = repack_g256_to_phone_bytes(_to_numpy(pkg["planes_u8"]), _to_numpy(pkg["scales_fp16"]), gear)
                assert len(raw) == mat_data_bytes
                f.write(raw)
                cur_data += mat_data_bytes
                total_w_bytes += mat_data_bytes

                if sp["pkg_spc"] is not None and sp["special_ids"] is not None:
                    sp_ids = sp["special_ids"]
                    spc_rows = len(sp_ids)
                    pad = _align_up(cur_data, 64) - cur_data
                    if pad:
                        f.write(b"\x00" * pad)
                        cur_data += pad
                    sp_ids_off = cur_data
                    f.write(np.ascontiguousarray(sp_ids, dtype="<u4").tobytes())
                    cur_data += spc_rows * 4

                    pad = _align_up(cur_data, 64) - cur_data
                    if pad:
                        f.write(b"\x00" * pad)
                        cur_data += pad
                    sp_data_off = cur_data
                    spc = sp["pkg_spc"]
                    sp_gear = sp["special_gear"]
                    sp_raw = repack_g256_to_phone_bytes(_to_numpy(spc["planes_u8"]), _to_numpy(spc["scales_fp16"]), sp_gear)
                    f.write(sp_raw)
                    sp_data_bytes = len(sp_raw)
                    cur_data += sp_data_bytes
                    total_w_bytes += sp_data_bytes
                    sp_gear_id = GEAR_ID[sp_gear]
                    sp_cnt = spc_rows
                else:
                    sp_gear_id = NO_SPECIAL_GEAR
                    sp_cnt = 0
                    sp_ids_off = 0
                    sp_data_off = 0
                    sp_data_bytes = 0

            name_off, name_len = name_spans[idx]
            entries_packed.extend(struct.pack(
                "<IIIIIIIBBHQQIIQQQ",
                name_off,
                name_len,
                rows,
                cols,
                rot_B,
                rot_seed,
                rot_sidx,
                GEAR_ID[gear],
                sp_gear_id,
                0,
                mat_data_off,
                mat_data_bytes,
                sp_cnt,
                0,
                sp_ids_off,
                sp_data_off,
                sp_data_bytes,
            ))

        # Final 4096 alignment
        pad = _align_up(cur_data, ALIGN) - cur_data
        if pad:
            f.write(b"\x00" * pad)
            cur_data += pad
        file_bytes = cur_data

        # Write header, sign table, matrix index, names blob, and sign payloads
        hdr = bytearray(HEADER_BYTES)
        struct.pack_into(
            "<8sIIIIQQQQQQ32s",
            hdr,
            0,
            MAGIC,
            VERSION,
            ALIGN,
            n_signs,
            n_matrices,
            signs_off,
            index_off,
            names_off,
            names_bytes,
            data_off,
            file_bytes,
            src_sha,
        )
        f.seek(0)
        f.write(hdr)
        for B, soff in zip(sign_order, sign_data_offs):
            f.write(struct.pack("<IIQQ", B, seeds_map[B], soff, 0))
        f.write(entries_packed)
        f.write(names_blob)
        for B, soff in zip(sign_order, sign_data_offs):
            f.seek(soff)
            f.write(np.ascontiguousarray(signs_map[B], dtype=np.int8).tobytes())

    os.replace(tmp_bin, dst_bin)
    print(
        f"ts_body_pack: wrote {dst_bin} ({file_bytes / (1024 * 1024):.2f} MiB, "
        f"{n_matrices} matrices, {n_signs} sign vectors, payload={total_w_bytes / (1024 * 1024):.2f} MiB)"
    )


def read_body_pack_header(path: Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        hdr = f.read(HEADER_BYTES)
        magic, ver, align, n_signs, n_matrices, signs_off, index_off, names_off, names_bytes, data_off, file_bytes, sha = (
            struct.unpack_from("<8sIIIIQQQQQQ32s", hdr, 0)
        )
        assert magic == MAGIC and ver == VERSION
        assert file_bytes == path.stat().st_size

        f.seek(signs_off)
        signs: list[dict[str, Any]] = []
        for _ in range(n_signs):
            bsz, seed, doff, rsv = struct.unpack("<IIQQ", f.read(SIGN_ENTRY_BYTES))
            assert rsv == 0
            signs.append({"block_size": bsz, "seed": seed, "data_off": doff})
        for s in signs:
            f.seek(s["data_off"])
            s["data"] = np.frombuffer(f.read(s["block_size"]), dtype=np.int8).copy()

        f.seek(names_off)
        names_raw = f.read(names_bytes)

        f.seek(index_off)
        matrices: dict[str, dict[str, Any]] = {}
        for _ in range(n_matrices):
            (
                noff, nlen, rows, cols, rot_B, rot_seed, rot_sidx,
                gear_id, sp_gear_id, flags, doff, dbytes,
                sp_cnt, rsv, sp_ids_off, sp_doff, sp_dbytes,
            ) = struct.unpack("<IIIIIIIBBHQQIIQQQ", f.read(MATRIX_ENTRY_BYTES))
            assert flags == 0 and rsv == 0
            name = names_raw[noff : noff + nlen].decode("utf-8")
            matrices[name] = {
                "rows": rows,
                "cols": cols,
                "rot_block": rot_B,
                "rot_seed": rot_seed,
                "rot_sign_idx": rot_sidx,
                "gear": GEAR_NAME[gear_id],
                "special_gear": GEAR_NAME[sp_gear_id] if sp_gear_id != NO_SPECIAL_GEAR else None,
                "data_off": doff,
                "data_bytes": dbytes,
                "special_count": sp_cnt,
                "special_ids_off": sp_ids_off,
                "special_data_off": sp_doff,
                "special_data_bytes": sp_dbytes,
            }
    return {"signs": signs, "matrices": matrices, "source_sha256": sha, "file_bytes": file_bytes}


def check_body(src_pt: Path, dst_bin: Path, note_path: Path | None = None, max_rows_per_mat: int = 256) -> None:
    """Verify bit-exact weight parity between Stage 2 unpack_planes_g256 and phone body_ts.bin ptq blocks."""
    if note_path is None:
        auto_note = src_pt.parent / "NOTE-FOR-PHONE.md"
        if auto_note.is_file():
            note_path = auto_note
    note_info = parse_note_for_phone(note_path) if note_path is not None else {}
    ckpt = _load_planes_pt(src_pt)
    want_signs, _ = resolve_signs(ckpt, note_info)
    specs = _extract_matrix_specs(ckpt, note_info)
    pack = read_body_pack_header(dst_bin)

    for s in pack["signs"]:
        B = s["block_size"]
        if not np.array_equal(s["data"], want_signs[B]):
            raise SystemExit(f"FAIL: sign vector mismatch for B={B}")

    worst_diff = 0.0
    checked_rows = 0
    with open(dst_bin, "rb") as f:
        for sp in specs:
            name = sp["name"]
            if name not in pack["matrices"]:
                raise SystemExit(f"FAIL: missing matrix {name} in {dst_bin}")
            me = pack["matrices"][name]
            rows, cols = sp["rows"], sp["cols"]
            assert me["rows"] == rows and me["cols"] == cols
            nb128 = cols // 128

            if sp["kind"] == "split_head":
                reg = sp["pkg_reg"]
                reg_p = _to_numpy(reg["planes_u8"])
                reg_s = _to_numpy(reg["scales_fp16"])
                spc = sp["pkg_spc"]
                spc_p = _to_numpy(spc["planes_u8"])
                spc_s = _to_numpy(spc["scales_fp16"])
                sp_ids = sp["special_ids"]

                # Check special IDs and EVERY special row bit-exactly
                f.seek(me["special_ids_off"])
                got_ids = np.frombuffer(f.read(me["special_count"] * 4), dtype="<u4")
                if not np.array_equal(got_ids, sp_ids):
                    raise SystemExit(f"FAIL: {name} special_ids mismatch")
                f.seek(me["special_data_off"])
                sp_rb = row_bytes_for_gear(me["special_gear"], cols)
                got_sp_raw = np.frombuffer(f.read(me["special_data_bytes"]), dtype=np.uint8).reshape(len(sp_ids), sp_rb)
                got_sp = decode_phone_rows(got_sp_raw, me["special_gear"], cols)
                ref_sp = unpack_g256_f32(spc_p, spc_s, me["special_gear"])
                diff_sp = float(np.max(np.abs(got_sp - ref_sp)))
                worst_diff = max(worst_diff, diff_sp)
                checked_rows += len(sp_ids)
                if diff_sp != 0.0:
                    raise SystemExit(f"FAIL: {name} special rows max_diff={diff_sp}")

                # Check sample of regular rows (head + tail)
                row_b = row_bytes_for_gear(me["gear"], cols)
                n_reg = reg_p.shape[0]
                sample = list(range(min(n_reg, max_rows_per_mat // 2)))
                if n_reg > max_rows_per_mat // 2:
                    sample += list(range(max(len(sample), n_reg - max_rows_per_mat // 2), n_reg))
                sp_set = set(int(x) for x in sp_ids.tolist())
                reg_to_full = [r for r in range(rows) if r not in sp_set]
                for ri in sample:
                    full_r = reg_to_full[ri]
                    f.seek(me["data_off"] + full_r * row_b)
                    got_r = decode_phone_rows(
                        np.frombuffer(f.read(row_b), dtype=np.uint8).reshape(1, row_b),
                        me["gear"],
                        cols,
                    )
                    ref_r = unpack_g256_f32(reg_p[ri : ri + 1], reg_s[ri : ri + 1], me["gear"])
                    diff = float(np.max(np.abs(got_r - ref_r)))
                    worst_diff = max(worst_diff, diff)
                    checked_rows += 1
                    if diff != 0.0:
                        raise SystemExit(f"FAIL: {name} row {full_r} max_diff={diff}")
            else:
                pkg = sp["pkg"]
                p_u8 = _to_numpy(pkg["planes_u8"])
                s_f16 = _to_numpy(pkg["scales_fp16"])
                row_b = row_bytes_for_gear(me["gear"], cols)
                sample = list(range(min(rows, max_rows_per_mat // 2)))
                if rows > max_rows_per_mat // 2:
                    sample += list(range(max(len(sample), rows - max_rows_per_mat // 2), rows))
                for r in sample:
                    f.seek(me["data_off"] + r * row_b)
                    got_r = decode_phone_rows(
                        np.frombuffer(f.read(row_b), dtype=np.uint8).reshape(1, row_b),
                        me["gear"],
                        cols,
                    )
                    ref_r = unpack_g256_f32(p_u8[r : r + 1], s_f16[r : r + 1], me["gear"])
                    diff = float(np.max(np.abs(got_r - ref_r)))
                    worst_diff = max(worst_diff, diff)
                    checked_rows += 1
                    if diff != 0.0:
                        raise SystemExit(f"FAIL: {name} row {r} max_diff={diff}")

        # Verify optional lm_head.proxy if present in body_ts.bin
        if HEAD_PROXY_NAME in pack["matrices"]:
            lm_sp = next((s for s in specs if s["name"] == "lm_head.weight"), None)
            if lm_sp is None:
                raise SystemExit(f"FAIL: {HEAD_PROXY_NAME} present without lm_head.weight")
            pm = pack["matrices"][HEAD_PROXY_NAME]
            rows, cols = lm_sp["rows"], lm_sp["cols"]
            assert pm["gear"] in ("PTQ1", "SIGN1") and pm["rows"] == rows and pm["cols"] == cols
            assert pm["special_gear"] is None and pm["special_data_off"] == 0 and pm["special_data_bytes"] == 0
            sp_ids = lm_sp["special_ids"]
            if sp_ids is not None and len(sp_ids) > 0:
                assert pm["special_count"] == len(sp_ids)
                f.seek(pm["special_ids_off"])
                got_p_ids = np.frombuffer(f.read(pm["special_count"] * 4), dtype="<u4")
                if not np.array_equal(got_p_ids, sp_ids):
                    raise SystemExit(f"FAIL: {HEAD_PROXY_NAME} special_ids mismatch")
            if pm["gear"] == "SIGN1":
                ref_bytes = build_lm_head_proxy_bytes(lm_sp, proxy_gear="SIGN1")
                f.seek(pm["data_off"])
                got_bytes = f.read(pm["data_bytes"])
                if got_bytes != ref_bytes:
                    raise SystemExit(f"FAIL: {HEAD_PROXY_NAME} SIGN1 payload mismatch")
                checked_rows += min(rows, 64)
            else:
                rb_p = row_bytes_for_gear("PTQ1", cols)
                if lm_sp["kind"] == "split_head":
                    reg = lm_sp["pkg_reg"]
                    spc = lm_sp["pkg_spc"]
                    reg_p, reg_s = _to_numpy(reg["planes_u8"]), _to_numpy(reg["scales_fp16"])
                    spc_p, spc_s = _to_numpy(spc["planes_u8"]), _to_numpy(spc["scales_fp16"])
                    sp_set = set(int(x) for x in sp_ids.tolist())
                    reg_to_full = [r for r in range(rows) if r not in sp_set]
                    n_reg = reg_p.shape[0]
                    sample = list(range(min(n_reg, 32)))
                    if n_reg > 32:
                        sample += list(range(max(len(sample), n_reg - 32), n_reg))
                    for ri in sample:
                        full_r = reg_to_full[ri]
                        f.seek(pm["data_off"] + full_r * rb_p)
                        got_r = decode_phone_rows(np.frombuffer(f.read(rb_p), dtype=np.uint8).reshape(1, rb_p), "PTQ1", cols)
                        ref_w = unpack_g256_f32(reg_p[ri : ri + 1], reg_s[ri : ri + 1], lm_sp["gear"])
                        rt, rs = quantize_ptq1_rows(ref_w)
                        ref_r = decode_ptq_planes(encode_ptq_planes(rt, rs), "PTQ1")
                        diff = float(np.max(np.abs(got_r - ref_r)))
                        worst_diff = max(worst_diff, diff)
                        checked_rows += 1
                        if diff != 0.0:
                            raise SystemExit(f"FAIL: {HEAD_PROXY_NAME} reg row {full_r} max_diff={diff}")
                    sp_f32 = unpack_g256_f32(spc_p, spc_s, lm_sp["special_gear"])
                    st, ss = quantize_ptq1_rows(sp_f32)
                    sp_ref = decode_ptq_planes(encode_ptq_planes(st, ss), "PTQ1")
                    for si, rid in enumerate(sp_ids.tolist()):
                        f.seek(pm["data_off"] + rid * rb_p)
                        got_r = decode_phone_rows(np.frombuffer(f.read(rb_p), dtype=np.uint8).reshape(1, rb_p), "PTQ1", cols)
                        diff = float(np.max(np.abs(got_r[0] - sp_ref[si])))
                        worst_diff = max(worst_diff, diff)
                        checked_rows += 1
                        if diff != 0.0:
                            raise SystemExit(f"FAIL: {HEAD_PROXY_NAME} special row {rid} max_diff={diff}")
                else:
                    pkg = lm_sp["pkg"]
                    p_u8, s_f16 = _to_numpy(pkg["planes_u8"]), _to_numpy(pkg["scales_fp16"])
                    sp_set = set(int(x) for x in sp_ids.tolist()) if sp_ids is not None else set()
                    sample = [r for r in range(min(rows, 32)) if r not in sp_set]
                    if rows > 32:
                        sample += [r for r in range(max(32, rows - 32), rows) if r not in sp_set]
                    for r in sample:
                        f.seek(pm["data_off"] + r * rb_p)
                        got_r = decode_phone_rows(np.frombuffer(f.read(rb_p), dtype=np.uint8).reshape(1, rb_p), "PTQ1", cols)
                        ref_w = unpack_g256_f32(p_u8[r : r + 1], s_f16[r : r + 1], lm_sp["gear"])
                        rt, rs = quantize_ptq1_rows(ref_w)
                        ref_r = decode_ptq_planes(encode_ptq_planes(rt, rs), "PTQ1")
                        diff = float(np.max(np.abs(got_r - ref_r)))
                        worst_diff = max(worst_diff, diff)
                        checked_rows += 1
                        if diff != 0.0:
                            raise SystemExit(f"FAIL: {HEAD_PROXY_NAME} flat row {r} max_diff={diff}")
                    if lm_sp["pkg_spc"] is not None and sp_ids is not None and len(sp_ids) > 0:
                        spc = lm_sp["pkg_spc"]
                        sp_f32 = unpack_g256_f32(_to_numpy(spc["planes_u8"]), _to_numpy(spc["scales_fp16"]), lm_sp["special_gear"])
                        st, ss = quantize_ptq1_rows(sp_f32)
                        sp_ref = decode_ptq_planes(encode_ptq_planes(st, ss), "PTQ1")
                        for si, rid in enumerate(sp_ids.tolist()):
                            f.seek(pm["data_off"] + rid * rb_p)
                            got_r = decode_phone_rows(np.frombuffer(f.read(rb_p), dtype=np.uint8).reshape(1, rb_p), "PTQ1", cols)
                            diff = float(np.max(np.abs(got_r[0] - sp_ref[si])))
                            worst_diff = max(worst_diff, diff)
                            checked_rows += 1
                            if diff != 0.0:
                                raise SystemExit(f"FAIL: {HEAD_PROXY_NAME} flat special row {rid} max_diff={diff}")

    print(
        f"ts_body_pack CHECK PASS: {len(specs)} matrices, {checked_rows} rows verified bit-exact "
        f"(max_abs_diff={worst_diff:.3e})"
    )


# ---------------------------------------------------------------- Standalone Q4/BF16 safetensors head proxy packer
def _fwht_rotate_rows(W: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Vectorized blockwise signed FWHT over rows W [rows, K] (K % len(signs) == 0).

    Computes (W_blk * signs) @ H_B / sqrt(B) which satisfies (W_rot @ x_rot) == (W @ x)
    where x_rot = (H_B @ (signs * x)) / sqrt(B) (symmetric Hadamard H_B == H_B^T).
    """
    rows, cols = W.shape
    B = len(signs)
    assert cols % B == 0 and (B & (B - 1)) == 0
    nb = cols // B
    v = (np.asarray(W, dtype=np.float32).reshape(rows, nb, B) * signs.astype(np.float32)[None, None, :])
    h = 1
    while h < B:
        v = v.reshape(rows, nb, -1, 2, h)
        a = v[:, :, :, 0, :] + v[:, :, :, 1, :]
        b = v[:, :, :, 0, :] - v[:, :, :, 1, :]
        v = np.stack([a, b], axis=3).reshape(rows, nb, B)
        h <<= 1
    return (v * np.float32(1.0 / math.sqrt(float(B)))).reshape(rows, cols)


def _locate_lm_head_safetensor(src_path: Path) -> tuple[Path, dict[str, Any], int]:
    """Locate lm_head.weight (or language_model.lm_head.weight) in a .safetensors file or model directory."""
    key_cands = ("lm_head.weight", "language_model.lm_head.weight")
    if src_path.is_dir():
        idx_p = src_path / "model.safetensors.index.json"
        if idx_p.is_file():
            idx = json.loads(idx_p.read_text(encoding="utf-8"))
            wm = idx.get("weight_map", {})
            found_k = next((k for k in key_cands if k in wm), None)
            if found_k is None:
                raise SystemExit(f"REFUSE: lm_head.weight not found in {idx_p}")
            st_cands = [src_path / wm[found_k]]
        else:
            st_single = src_path / "model.safetensors"
            st_cands = [st_single] if st_single.is_file() else sorted(src_path.glob("*.safetensors"))
    else:
        st_cands = [src_path]
    if not st_cands or not any(p.is_file() for p in st_cands):
        raise SystemExit(f"REFUSE: safetensors file not found: {src_path}")
    for st_path in st_cands:
        if not st_path.is_file():
            continue
        with open(st_path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        for k in key_cands:
            if k in hdr:
                return st_path, hdr[k], 8 + hlen
    raise SystemExit(f"REFUSE: lm_head.weight not found in {src_path}")


def _read_safetensor_rows_f32(f: Any, data_base: int, meta: dict[str, Any], r0: int, r1: int) -> np.ndarray:
    dtype = meta["dtype"]
    rows, cols = int(meta["shape"][0]), int(meta["shape"][1])
    assert 0 <= r0 <= r1 <= rows
    off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
    elem_bytes = {"BF16": 2, "F16": 2, "F32": 4}.get(dtype)
    if elem_bytes is None:
        raise SystemExit(f"REFUSE: unsupported lm_head.weight dtype {dtype} (expected BF16/F16/F32)")
    assert off1 - off0 == rows * cols * elem_bytes
    f.seek(data_base + off0 + r0 * cols * elem_bytes)
    raw = f.read((r1 - r0) * cols * elem_bytes)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        u32 = u16.astype(np.uint32) << np.uint32(16)
        return u32.view("<f4").reshape(r1 - r0, cols)
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(r1 - r0, cols)
    return np.frombuffer(raw, dtype="<f4").reshape(r1 - r0, cols).copy()


def _resolve_proxy_signs(rot_block: int, note_info: dict[str, Any]) -> tuple[np.ndarray, int]:
    if rot_block not in (128, 256, 512, 2048):
        raise SystemExit(f"REFUSE: --rot-block must be one of 128, 256, 512, 2048; got {rot_block}")
    if rot_block in note_info.get("signs", {}):
        seed = int(note_info.get("seeds", {}).get(rot_block, DEFAULT_ROT_SEEDS[rot_block]))
        return note_info["signs"][rot_block], seed
    if rot_block == 128 and rot_block not in note_info.get("seeds", {}):
        # Pure H128 (all +1 signs), matching #35 p35_head_shortlist.py
        return np.ones(128, dtype=np.int8), 0
    seed = int(note_info.get("seeds", {}).get(rot_block, DEFAULT_ROT_SEEDS[rot_block]))
    return np.random.RandomState(seed).choice([-1, 1], size=rot_block).astype(np.int8), seed


def _resolve_proxy_special_ids(rows: int, special_start: int | None, note_info: dict[str, Any]) -> np.ndarray:
    if special_start is not None:
        if special_start < 0 or special_start >= rows:
            return np.zeros(0, dtype=np.uint32)
        return np.arange(special_start, rows, dtype=np.uint32)
    if note_info.get("special_row_ids") is not None:
        ids = [int(x) for x in note_info["special_row_ids"] if 0 <= int(x) < rows]
        return np.asarray(ids, dtype=np.uint32)
    if note_info.get("special_row_start") is not None:
        s0 = int(note_info["special_row_start"])
        if 0 <= s0 < rows:
            return np.arange(s0, rows, dtype=np.uint32)
    if rows == QWEN4_DEFAULT_VOCAB:
        return np.arange(QWEN4_DEFAULT_SPECIAL_START, rows, dtype=np.uint32)
    return np.zeros(0, dtype=np.uint32)


def pack_head_proxy(
    src_path: Path,
    dst_bin: Path,
    rot_block: int | None = None,
    special_start: int | None = None,
    note_path: Path | None = None,
    row_chunk: int = 8192,
    proxy_gear: str = "SIGN1",
) -> None:
    """Build a standalone TFVTSBD1 head_proxy.bin (lm_head.proxy, SIGN1 or PTQ1) from a BF16/F16/F32 safetensors model."""
    proxy_gear = proxy_gear.upper()
    assert proxy_gear in ("SIGN1", "PTQ1"), f"unsupported proxy_gear {proxy_gear}"
    if rot_block is None:
        rot_block = 2048 if proxy_gear == "SIGN1" else 128
    st_path, meta, data_base = _locate_lm_head_safetensor(src_path)
    if note_path is None:
        auto_note = st_path.parent / "NOTE-FOR-PHONE.md"
        if auto_note.is_file():
            note_path = auto_note
    note_info = parse_note_for_phone(note_path) if note_path is not None else {}
    rows, cols = int(meta["shape"][0]), int(meta["shape"][1])
    min_mult = 256 if proxy_gear == "SIGN1" else 128
    assert cols % min_mult == 0 and cols % rot_block == 0, f"cols={cols} incompatible with {proxy_gear} rot_block={rot_block}"
    signs, seed = _resolve_proxy_signs(rot_block, note_info)
    sp_ids = _resolve_proxy_special_ids(rows, special_start, note_info)
    src_sha = sha256_file(st_path)

    name_b = HEAD_PROXY_NAME.encode("utf-8")
    n_signs = 1
    n_matrices = 1
    signs_off = HEADER_BYTES
    index_off = signs_off + n_signs * SIGN_ENTRY_BYTES
    names_off = index_off + n_matrices * MATRIX_ENTRY_BYTES
    names_bytes = len(name_b)
    sign_data_off = _align_up(names_off + names_bytes, 64)
    data_off = _align_up(sign_data_off + rot_block, ALIGN)

    row_bytes = row_bytes_for_gear(proxy_gear, cols)
    mat_data_bytes = rows * row_bytes
    tmp_bin = dst_bin.with_suffix(dst_bin.suffix + ".tmp")

    with open(st_path, "rb") as sf, open(tmp_bin, "wb") as f:
        f.write(b"\x00" * data_off)
        cur_data = data_off
        mat_data_off = cur_data
        if proxy_gear == "SIGN1":
            # Pass 1: streaming FP64 row mean (zero runtime cost; removes embedding cone anisotropy).
            mean_sum = np.zeros(cols, dtype=np.float64)
            for r0 in range(0, rows, row_chunk):
                r1 = min(rows, r0 + row_chunk)
                w_f32 = _read_safetensor_rows_f32(sf, data_base, meta, r0, r1)
                mean_sum += w_f32.sum(axis=0, dtype=np.float64)
            mean_w = (mean_sum / float(rows)).astype(np.float32)

            # Pass 2: write planar W_bits[rows, K/8] then SC[rows] f16.
            sc_all = np.empty(rows, dtype="<f2")
            for r0 in range(0, rows, row_chunk):
                r1 = min(rows, r0 + row_chunk)
                w_f32 = _read_safetensor_rows_f32(sf, data_base, meta, r0, r1) - mean_w[None, :]
                w_rot = _fwht_rotate_rows(w_f32, signs)
                wu, sc = encode_sign1_rows(w_rot)
                f.write(wu.tobytes())
                sc_all[r0:r1] = sc
            f.write(sc_all.tobytes())
        else:
            for r0 in range(0, rows, row_chunk):
                r1 = min(rows, r0 + row_chunk)
                w_f32 = _read_safetensor_rows_f32(sf, data_base, meta, r0, r1)
                w_rot = _fwht_rotate_rows(w_f32, signs)
                trits, sc = quantize_ptq1_rows(w_rot)
                f.write(encode_ptq_planes(trits, sc).tobytes())
        cur_data += mat_data_bytes

        sp_cnt = len(sp_ids)
        if sp_cnt > 0:
            pad = _align_up(cur_data, 64) - cur_data
            if pad:
                f.write(b"\x00" * pad)
                cur_data += pad
            sp_ids_off = cur_data
            f.write(np.ascontiguousarray(sp_ids, dtype="<u4").tobytes())
            cur_data += sp_cnt * 4
        else:
            sp_ids_off = 0

        pad = _align_up(cur_data, ALIGN) - cur_data
        if pad:
            f.write(b"\x00" * pad)
            cur_data += pad
        file_bytes = cur_data

        hdr = bytearray(HEADER_BYTES)
        struct.pack_into(
            "<8sIIIIQQQQQQ32s",
            hdr,
            0,
            MAGIC,
            VERSION,
            ALIGN,
            n_signs,
            n_matrices,
            signs_off,
            index_off,
            names_off,
            names_bytes,
            data_off,
            file_bytes,
            src_sha,
        )
        entry = struct.pack(
            "<IIIIIIIBBHQQIIQQQ",
            0,
            names_bytes,
            rows,
            cols,
            rot_block,
            seed,
            0,
            GEAR_ID[proxy_gear],
            NO_SPECIAL_GEAR,
            0,
            mat_data_off,
            mat_data_bytes,
            sp_cnt,
            0,
            sp_ids_off,
            0,
            0,
        )
        f.seek(0)
        f.write(hdr)
        f.write(struct.pack("<IIQQ", rot_block, seed, sign_data_off, 0))
        f.write(entry)
        f.write(name_b)
        f.seek(sign_data_off)
        f.write(np.ascontiguousarray(signs, dtype=np.int8).tobytes())

    os.replace(tmp_bin, dst_bin)
    print(
        f"ts_body_pack: wrote head proxy {dst_bin} ({file_bytes / (1024 * 1024):.2f} MiB, "
        f"{rows}x{cols}, gear={proxy_gear}, rot_B={rot_block}, forced_special={sp_cnt})"
    )


def check_head_proxy(src_path: Path, dst_bin: Path, sample_rows: int = 128, row_chunk: int = 8192) -> None:
    """Verify standalone head_proxy.bin (SIGN1 or PTQ1) bit-exactly against safetensors lm_head.weight."""
    st_path, meta, data_base = _locate_lm_head_safetensor(src_path)
    pack = read_body_pack_header(dst_bin)
    assert HEAD_PROXY_NAME in pack["matrices"], f"FAIL: {HEAD_PROXY_NAME} missing from {dst_bin}"
    pm = pack["matrices"][HEAD_PROXY_NAME]
    rows, cols = int(meta["shape"][0]), int(meta["shape"][1])
    assert pm["gear"] in ("PTQ1", "SIGN1") and pm["rows"] == rows and pm["cols"] == cols
    assert pm["special_gear"] is None and pm["special_data_off"] == 0 and pm["special_data_bytes"] == 0
    signs = pack["signs"][pm["rot_sign_idx"]]["data"]

    check_ids = list(range(min(rows, sample_rows // 2)))
    if rows > sample_rows // 2:
        check_ids += list(range(max(len(check_ids), rows - sample_rows // 2), rows))
    worst = 0.0
    with open(st_path, "rb") as sf, open(dst_bin, "rb") as pf:
        if pm["special_count"] > 0:
            pf.seek(pm["special_ids_off"])
            got_sp_ids = np.frombuffer(pf.read(pm["special_count"] * 4), dtype="<u4")
            if len(got_sp_ids) != pm["special_count"] or int(got_sp_ids.max()) >= rows or len(np.unique(got_sp_ids)) != len(got_sp_ids):
                raise SystemExit(f"FAIL: head_proxy special_ids invalid (count={pm['special_count']})")
        if pm["gear"] == "SIGN1":
            mean_sum = np.zeros(cols, dtype=np.float64)
            for r0 in range(0, rows, row_chunk):
                r1 = min(rows, r0 + row_chunk)
                mean_sum += _read_safetensor_rows_f32(sf, data_base, meta, r0, r1).sum(axis=0, dtype=np.float64)
            mean_w = (mean_sum / float(rows)).astype(np.float32)
            w_rb = cols // 8
            sc_base = pm["data_off"] + rows * w_rb
            for rid in check_ids:
                w_f32 = _read_safetensor_rows_f32(sf, data_base, meta, rid, rid + 1) - mean_w[None, :]
                w_rot = _fwht_rotate_rows(w_f32, signs)
                wu_ref, sc_ref = encode_sign1_rows(w_rot)
                ref = decode_sign1_rows(wu_ref.view(np.uint8).reshape(1, w_rb), sc_ref, cols)
                pf.seek(pm["data_off"] + rid * w_rb)
                got_w = np.frombuffer(pf.read(w_rb), dtype=np.uint8).reshape(1, w_rb)
                pf.seek(sc_base + rid * 2)
                got_sc = np.frombuffer(pf.read(2), dtype="<f2")
                got = decode_sign1_rows(got_w, got_sc, cols)
                diff = float(np.max(np.abs(got - ref)))
                worst = max(worst, diff)
                if diff != 0.0:
                    raise SystemExit(f"FAIL: head_proxy SIGN1 row {rid} max_diff={diff}")
        else:
            rb_p = row_bytes_for_gear("PTQ1", cols)
            for rid in check_ids:
                w_f32 = _read_safetensor_rows_f32(sf, data_base, meta, rid, rid + 1)
                w_rot = _fwht_rotate_rows(w_f32, signs)
                rt, rs = quantize_ptq1_rows(w_rot)
                ref = decode_ptq_planes(encode_ptq_planes(rt, rs), "PTQ1")
                pf.seek(pm["data_off"] + rid * rb_p)
                got = decode_phone_rows(np.frombuffer(pf.read(rb_p), dtype=np.uint8).reshape(1, rb_p), "PTQ1", cols)
                diff = float(np.max(np.abs(got - ref)))
                worst = max(worst, diff)
                if diff != 0.0:
                    raise SystemExit(f"FAIL: head_proxy row {rid} max_diff={diff}")
    print(f"ts_body_pack CHECK-HEAD-PROXY PASS: {len(check_ids)} rows ({pm['gear']}) verified bit-exact (max_abs_diff={worst:.3e})")


# ---------------------------------------------------------------- Self-test
def _pack_g256_numpy(trits_pm1: np.ndarray, scales_f16: np.ndarray, gear: str) -> dict[str, Any]:
    """Pack synthetic trits [Out, In/256, P, 256] in {-1,0,+1} into exact Stage 2 pack_planes_g256 layout."""
    out_rows, ng, P, w = trits_pm1.shape
    assert w == 256
    t_u8 = (trits_pm1 + 1).astype(np.uint8)  # {0, 1, 2}
    pad = np.ones((out_rows, ng, P, 4), dtype=np.uint8)
    t_pad = np.concatenate([t_u8, pad], axis=-1).reshape(out_rows, ng, P, 52, 5)
    p_c = (
        t_pad[..., 0]
        + 3 * t_pad[..., 1]
        + 9 * t_pad[..., 2]
        + 27 * t_pad[..., 3]
        + 81 * t_pad[..., 4]
    ).astype(np.uint8)
    return {
        "gear": gear,
        "shape": (out_rows, ng * 256),
        "planes_u8": p_c,
        "scales_fp16": scales_f16.astype(np.float16),
    }


def _fwht_rotate(x: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Blockwise signed Walsh-Hadamard transform matching ts_rot_bf16.comp & ts_body.zig."""
    B = len(signs)
    out = x.astype(np.float64).copy()
    for off in range(0, len(out), B):
        v = out[off : off + B] * signs.astype(np.float64)
        h = 1
        while h < B:
            v = v.reshape(-1, 2, h)
            a = v[:, 0, :] + v[:, 1, :]
            b = v[:, 0, :] - v[:, 1, :]
            v = np.stack([a, b], axis=1).reshape(B)
            h <<= 1
        out[off : off + B] = v / math.sqrt(float(B))
    return out


def self_test(out_dir: Path) -> None:
    try:
        import torch  # type: ignore
        has_torch = True
    except ImportError:
        torch = None
        has_torch = False

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(12345)

    # 1. Verify full 243/81 ptq LUT bijection
    pow3 = (1, 3, 9, 27, 81)
    for idx in range(243):
        q = int(_PTQ_LUT5[idx])
        d = [(((q * p) & 0xFF) * 3) >> 8 for p in pow3]
        got = d[0] * 81 + d[1] * 27 + d[2] * 9 + d[3] * 3 + d[4]
        assert got == idx, f"LUT5 mismatch at {idx}"
    for idx in range(81):
        q = int(_PTQ_LUT4[idx])
        d = [(((q * p) & 0xFF) * 3) >> 8 for p in pow3[:4]]
        got = d[0] * 27 + d[1] * 9 + d[2] * 3 + d[3]
        assert got == idx, f"LUT4 mismatch at {idx}"

    # 2. Verify rotation sign convention: (W @ R) @ ts_rot(x) == W @ x for B=256, 512, 2048
    for B, seed in DEFAULT_ROT_SEEDS.items():
        signs = np.random.RandomState(seed).choice([-1, 1], size=B).astype(np.int8)
        h = np.array([[1.0]], dtype=np.float64)
        for _ in range(int(round(math.log2(B)))):
            h = np.block([[h, h], [h, -h]])
        R = (signs[:, None].astype(np.float64) * h) / math.sqrt(float(B))
        W = rng.randn(4, B).astype(np.float64)
        x = rng.randn(B).astype(np.float64)
        W_rot = W @ R
        x_rot = _fwht_rotate(x, signs)
        err = float(np.max(np.abs(W_rot @ x_rot - W @ x)))
        assert err < 1e-11, f"Rotation identity failed for B={B}: {err}"

    # 3. Synthesize a realistic Stage 2 planes checkpoint (B=2048, B=512, B=256 + split lm_head + skipped tensors)
    def mk_pkg(rows: int, cols: int, gear: str) -> dict[str, Any]:
        ng = cols // 256
        P = len(PLANE_WEIGHTS[gear])
        trits = rng.choice([-1, 0, 1], size=(rows, ng, P, 256)).astype(np.int8)
        scales = (rng.uniform(0.005, 0.08, size=(rows, ng))).astype(np.float16)
        pkg = _pack_g256_numpy(trits, scales, gear)
        if has_torch:
            return {
                "gear": gear,
                "shape": pkg["shape"],
                "planes_u8": torch.from_numpy(pkg["planes_u8"]),
                "scales_fp16": torch.from_numpy(pkg["scales_fp16"]),
            }
        return pkg

    # Test NOTE-FOR-PHONE.md override with custom seed + explicit sign file
    custom_seed_2048 = 777
    note_p = out_dir / "NOTE-FOR-PHONE.md"
    note_p.write_text(
        "# Synthetic Phone Handoff Note\n\n"
        "```json\n"
        + json.dumps({"rot_seeds": {"2048": custom_seed_2048, "512": 505, "256": 606}, "special_row_start": 48})
        + "\n```\n",
        encoding="utf-8",
    )

    tensors = {
        "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight": mk_pkg(32, 2048, "P953"),
        "model.layers.0.attn_hyper_connection.input_mix_weight_up.weight": mk_pkg(64, 256, "P953"),
        "model.layers.0.mlp.shared_expert.down_proj.weight": mk_pkg(32, 512, "P953"),
        "model.layers.0.linear_attn.in_proj_qkv.weight": mk_pkg(64, 2048, "P953"),
        "lm_head.weight": {
            "regular_0_47": mk_pkg(48, 2048, "P953"),
            "special_48_63": mk_pkg(16, 2048, "P2731"),
        },
        # Must be skipped cleanly
        "model.embed_tokens.weight": mk_pkg(32, 2048, "P953"),
        "model.layers.3.self_attn.indexer.index_qk_proj.weight": mk_pkg(16, 256, "P953"),
    }
    pt_path = out_dir / "synthetic_stage2_planes.pt"
    bin_path = out_dir / "body_ts.bin"
    payload = {
        "format": "qwen4_stage2_uneven_trit_planes_g256",
        "rot_seeds": {"2048": 404, "512": 505, "256": 606},
        "special_row_start": 48,
        "tensors": tensors,
    }
    if has_torch:
        torch.save(payload, pt_path)
    else:
        with open(pt_path, "wb") as pf:
            pickle.dump(payload, pf, protocol=4)

    pack_body(pt_path, bin_path, proxy_gear="PTQ1")
    check_body(pt_path, bin_path)

    # Also test body_ts.bin with SIGN1 proxy!
    bin_s1_path = out_dir / "body_ts_sign1.bin"
    pack_body(pt_path, bin_s1_path, proxy_gear="SIGN1")
    check_body(pt_path, bin_s1_path)
    meta_s1 = read_body_pack_header(bin_s1_path)
    assert meta_s1["matrices"][HEAD_PROXY_NAME]["gear"] == "SIGN1"

    # Confirm NOTE-FOR-PHONE.md override actually took effect (seed 777 != 404)
    meta = read_body_pack_header(bin_path)
    s2048 = [s for s in meta["signs"] if s["block_size"] == 2048][0]
    assert s2048["seed"] == custom_seed_2048, f"Expected NOTE-FOR-PHONE seed {custom_seed_2048}, got {s2048['seed']}"
    assert "model.language_model.embed_tokens.weight" not in meta["matrices"]
    assert "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight" not in meta["matrices"]
    assert "model.language_model.layers.0.linear_attn.in_proj_qkv.weight" in meta["matrices"]
    assert meta["matrices"]["lm_head.weight"]["special_count"] == 16
    assert meta["matrices"]["lm_head.weight"]["special_gear"] == "P2731"
    assert HEAD_PROXY_NAME in meta["matrices"]
    assert meta["matrices"][HEAD_PROXY_NAME]["gear"] == "PTQ1"
    assert meta["matrices"][HEAD_PROXY_NAME]["special_count"] == 16
    assert meta["matrices"][HEAD_PROXY_NAME]["special_gear"] is None

    # Also write golden f32 reference rows (P953 + P2731 + PTQ1 proxy) so ts_body.zig can cross-check bit-exact decoding!
    qkv_ref = unpack_g256_f32(
        _to_numpy(tensors["model.layers.0.linear_attn.in_proj_qkv.weight"]["planes_u8"])[:2],
        _to_numpy(tensors["model.layers.0.linear_attn.in_proj_qkv.weight"]["scales_fp16"])[:2],
        "P953",
    )
    spc_ref = unpack_g256_f32(
        _to_numpy(tensors["lm_head.weight"]["special_48_63"]["planes_u8"])[:2],
        _to_numpy(tensors["lm_head.weight"]["special_48_63"]["scales_fp16"])[:2],
        "P2731",
    )
    reg0_f32 = unpack_g256_f32(
        _to_numpy(tensors["lm_head.weight"]["regular_0_47"]["planes_u8"])[:1],
        _to_numpy(tensors["lm_head.weight"]["regular_0_47"]["scales_fp16"])[:1],
        "P953",
    )
    pr0_t, pr0_s = quantize_ptq1_rows(reg0_f32)
    proxy_reg0_ref = decode_ptq_planes(encode_ptq_planes(pr0_t, pr0_s), "PTQ1")
    ps0_t, ps0_s = quantize_ptq1_rows(spc_ref[:1])
    proxy_spc0_ref = decode_ptq_planes(encode_ptq_planes(ps0_t, ps0_s), "PTQ1")
    (out_dir / "golden_qkv_row0.f32").write_bytes(np.ascontiguousarray(qkv_ref[0], dtype="<f4").tobytes())
    (out_dir / "golden_lm_spec0.f32").write_bytes(np.ascontiguousarray(spc_ref[0], dtype="<f4").tobytes())
    (out_dir / "golden_lm_proxy0.f32").write_bytes(np.ascontiguousarray(proxy_reg0_ref[0], dtype="<f4").tobytes())
    (out_dir / "golden_lm_proxy_spec0.f32").write_bytes(np.ascontiguousarray(proxy_spc0_ref[0], dtype="<f4").tobytes())

    # 4. Test standalone BF16 safetensors -> head_proxy.bin (rot_B=128) with a planted top-1 row + forced special rows
    st_rows, st_cols = 256, 2048
    W_st = rng.randn(st_rows, st_cols).astype(np.float32) * 0.05
    h_st = rng.randn(st_cols).astype(np.float32)
    h_st = h_st / np.linalg.norm(h_st)
    planted_row = 137
    W_st[planted_row] = 0.5 * h_st  # strong planted top-1
    # Convert to BF16 raw bytes and write minimal safetensors
    w_bf16 = (W_st.view(np.uint32) >> np.uint32(16)).astype("<u2")
    raw_st = w_bf16.tobytes()
    st_hdr = json.dumps({
        "lm_head.weight": {"dtype": "BF16", "shape": [st_rows, st_cols], "data_offsets": [0, len(raw_st)]}
    }).encode("utf-8")
    st_path = out_dir / "synthetic_lm_head.safetensors"
    with open(st_path, "wb") as sf:
        sf.write(struct.pack("<Q", len(st_hdr)))
        sf.write(st_hdr)
        sf.write(raw_st)
    hp_path = out_dir / "head_proxy.bin"
    pack_head_proxy(st_path, hp_path, rot_block=128, special_start=240, proxy_gear="PTQ1")
    check_head_proxy(st_path, hp_path)
    hp_meta = read_body_pack_header(hp_path)
    assert hp_meta["matrices"][HEAD_PROXY_NAME]["special_count"] == 16
    assert hp_meta["matrices"][HEAD_PROXY_NAME]["rot_block"] == 128
    # Verify planted top-1 wins in both exact BF16 head and PTQ1 proxy!
    w_bf16_f32 = (w_bf16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(st_rows, st_cols)
    exact_scores = w_bf16_f32 @ h_st
    with open(hp_path, "rb") as pf:
        pm = hp_meta["matrices"][HEAD_PROXY_NAME]
        pf.seek(pm["data_off"])
        p_raw = np.frombuffer(pf.read(pm["data_bytes"]), dtype=np.uint8).reshape(st_rows, row_bytes_for_gear("PTQ1", st_cols))
    p_w = decode_phone_rows(p_raw, "PTQ1", st_cols)
    h_rot = _fwht_rotate(h_st, hp_meta["signs"][0]["data"]).astype(np.float32)
    proxy_scores = p_w @ h_rot
    assert int(np.argmax(exact_scores)) == planted_row, "Planted row should win exact head"
    assert int(np.argmax(proxy_scores)) == planted_row, "Planted row should win PTQ1 proxy"

    # 5. Test standalone BF16 safetensors -> head_proxy_sign1.bin (SIGN1, default rot_B=2048, mean-centered)
    hp_s1_path = out_dir / "head_proxy_sign1.bin"
    pack_head_proxy(st_path, hp_s1_path, rot_block=2048, special_start=240, proxy_gear="SIGN1")
    check_head_proxy(st_path, hp_s1_path)
    hp_s1_meta = read_body_pack_header(hp_s1_path)
    assert hp_s1_meta["matrices"][HEAD_PROXY_NAME]["gear"] == "SIGN1"
    assert hp_s1_meta["matrices"][HEAD_PROXY_NAME]["rot_block"] == 2048
    assert hp_s1_meta["matrices"][HEAD_PROXY_NAME]["special_count"] == 16
    with open(hp_s1_path, "rb") as pf:
        pm1 = hp_s1_meta["matrices"][HEAD_PROXY_NAME]
        pf.seek(pm1["data_off"])
        p1_w = decode_sign1_matrix(pf.read(pm1["data_bytes"]), st_rows, st_cols)
    h_rot2048 = _fwht_rotate(h_st, hp_s1_meta["signs"][0]["data"]).astype(np.float32)
    assert int(np.argmax(p1_w @ h_rot2048)) == planted_row, "Planted row should win SIGN1 proxy"

    # Cross-check against qwen4_stage2_planes.unpack_planes_g256 if torch + stage2 lab are importable
    stage2_dir = Path(__file__).resolve().parents[2] / "qwen4_stage2_lab"
    if has_torch and (stage2_dir / "qwen4_stage2_planes.py").is_file():
        sys.path.insert(0, str(stage2_dir))
        from qwen4_stage2_planes import unpack_planes_g256  # type: ignore

        ref_t = unpack_planes_g256(tensors["model.layers.0.linear_attn.in_proj_qkv.weight"]).numpy()
        me = meta["matrices"]["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"]
        with open(bin_path, "rb") as f:
            f.seek(me["data_off"])
            rb = row_bytes_for_gear("P953", 2048)
            got_raw = np.frombuffer(f.read(me["data_bytes"]), dtype=np.uint8).reshape(64, rb)
        got_t = decode_phone_rows(got_raw, "P953", 2048)
        diff = float(np.max(np.abs(got_t - ref_t)))
        assert diff == 0.0, f"Cross-check against qwen4_stage2_planes.unpack_planes_g256 failed: {diff}"
        print(f"ts_body_pack SELF-TEST: qwen4_stage2_planes.unpack_planes_g256 cross-check max_diff={diff:.3e} PASS")

    print(f"ts_body_pack SELF-TEST PASS (artifacts left in {out_dir})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Stage 2 P953/P2731 planes (.pt) to phone body_ts.bin (TFVTSBD1)")
    ap.add_argument("--check", action="store_true", help="Verify <planes.pt> against <body_ts.bin>")
    ap.add_argument("--self-test", metavar="DIR", help="Run full synthetic round-trip self-test into DIR")
    ap.add_argument("--note", metavar="PATH", help="Optional NOTE-FOR-PHONE.md path (auto-detected next to planes.pt)")
    ap.add_argument("--no-head-proxy", action="store_true", help="Do not emit lm_head.proxy inside body_ts.bin")
    ap.add_argument("--proxy-gear", choices=("sign1", "ptq1"), default="sign1", help="Proxy gear for lm_head.proxy (default: sign1; 61.1 MiB vs 106.1 MiB ptq1)")
    ap.add_argument("--head-proxy", action="store_true", help="Build standalone head_proxy.bin from a BF16/F16/F32 safetensors model")
    ap.add_argument("--check-head-proxy", action="store_true", help="Verify standalone head_proxy.bin against safetensors lm_head.weight")
    ap.add_argument("--rot-block", type=int, default=None, help="Rotation block size for --head-proxy (128, 256, 512, 2048; default 2048 for sign1, 128 for ptq1)")
    ap.add_argument("--special-start", type=int, default=None, help="First forced special row ID for --head-proxy (default 248044 when V=248320)")
    ap.add_argument("paths", nargs="*", help="<planes.pt|model_dir> <body_ts.bin|head_proxy.bin>")
    args = ap.parse_args()

    if args.self_test:
        self_test(Path(args.self_test))
        return
    if len(args.paths) != 2:
        ap.error("expected <planes.pt|model_dir> <body_ts.bin|head_proxy.bin>")
    src, dst = Path(args.paths[0]), Path(args.paths[1])
    note = Path(args.note) if args.note else None
    if args.head_proxy:
        pack_head_proxy(src, dst, rot_block=args.rot_block, special_start=args.special_start, note_path=note, proxy_gear=args.proxy_gear.upper())
    elif args.check_head_proxy:
        check_head_proxy(src, dst)
    elif args.check:
        check_body(src, dst, note)
    else:
        pack_body(src, dst, note, emit_head_proxy=not args.no_head_proxy, proxy_gear=args.proxy_gear.upper())


if __name__ == "__main__":
    main()
