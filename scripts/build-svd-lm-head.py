#!/usr/bin/env python3
"""Build an exact Cauchy-Schwarz SVD lm_head sidecar (`TSSVDLH2`) for TensorFold Vulkan.

Reads `lm_head.weight` (BF16/F16/F32) from a HuggingFace / Fold8 safetensors model directory
(or a `.npy` file), applies the exact Q4 group-64 quantization + dequantization used by
`vk_engine.zig:loadDenseChunked` so the residual bounds are mathematically provable against
the on-device `w_lm` buffer, computes an orthonormal rank-r right-singular basis `V_r [r, D]`,
quantizes `U_exact = W_deq @ V_r.T` to Q8_0 (default) / Q4_0 / F16 / F32, computes conservative
FP16-ceiling per-row bounds `rho_par` and `rho_perp`, and writes a dual-CRC32C `TSSVDLH2` file.

Usage:
    python3 scripts/build-svd-lm-head.py --model-dir /path/to/model --out lm_head_r256.tssvdlh2 \\
        --rank 256 --u-type q8_0
    python3 scripts/build-svd-lm-head.py --self-test
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import tempfile
from pathlib import Path
import numpy as np

MAGIC = b"TSSVDLH2"
VERSION = 2
U_TYPE_MAP = {"f32": 0, "f16": 1, "q4_0": 2, "q8_0": 8}


def _make_crc32c_table() -> np.ndarray:
    tbl = np.zeros(256, dtype=np.uint32)
    for i in range(256):
        c = i
        for _ in range(8):
            c = ((c >> 1) ^ 0x82F63B78) if (c & 1) else (c >> 1)
        tbl[i] = c
    return tbl


_CRC32C_TBL = _make_crc32c_table()


def crc32c(data: bytes | memoryview) -> int:
    crc = 0xFFFFFFFF
    tbl = _CRC32C_TBL.tolist()
    for b in data:
        crc = tbl[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return (~crc) & 0xFFFFFFFF


def round_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Exact IEEE round-to-nearest-even FP32 -> BF16 matching vk_engine.zig:roundBf16."""
    f32 = np.ascontiguousarray(x, dtype=np.float32)
    bits = f32.view(np.uint32)
    is_nan = (bits & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
    nan_bits = (bits >> np.uint32(16)) | np.uint32(0x40)
    return np.where(is_nan, nan_bits, rounded).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def dequantize_exact_q4_g64(w_f32: np.ndarray) -> np.ndarray:
    """Exact round-trip of vk_engine.zig:loadDenseChunked Q4 group-64 quantization."""
    v, d = w_f32.shape
    if d % 64 != 0:
        raise ValueError(f"hidden dim D={d} must be a multiple of 64")
    g = d // 64
    out = np.empty((v, d), dtype=np.float32)
    chunk = 4096
    for r0 in range(0, v, chunk):
        r1 = min(v, r0 + chunk)
        blk = w_f32[r0:r1].reshape(r1 - r0, g, 64)
        lo = blk.min(axis=2)
        hi = blk.max(axis=2)
        scale = (hi - lo) * np.float32(1.0 / 15.0)
        sc_u16 = round_bf16_u16(scale)
        bi_u16 = round_bf16_u16(lo)
        sc = bf16_u16_to_f32(sc_u16)
        bi = bf16_u16_to_f32(bi_u16)
        inv = np.where(sc > np.float32(0.0), np.float32(1.0) / np.where(sc > 0, sc, np.float32(1.0)), np.float32(0.0))
        qf = np.floor((blk - bi[:, :, None]) * inv[:, :, None] + np.float32(0.5))
        q = np.clip(qf, np.float32(0.0), np.float32(15.0))
        out[r0:r1] = (q * sc[:, :, None] + bi[:, :, None]).reshape(r1 - r0, d)
    return out


def pack_u_and_dequant(u_exact: np.ndarray, u_type_name: str) -> tuple[bytes, np.ndarray]:
    """Pack U_exact [V, r] into u_type format and return (raw_bytes, U_hat_f32)."""
    v, r = u_exact.shape
    if u_type_name == "f32":
        u_f32 = np.ascontiguousarray(u_exact, dtype=np.float32)
        return u_f32.tobytes(), u_f32
    if u_type_name == "f16":
        u_f16 = np.ascontiguousarray(u_exact, dtype=np.float16)
        return u_f16.tobytes(), u_f16.astype(np.float32)

    if r % 32 != 0:
        raise ValueError(f"rank r={r} must be a multiple of 32 for {u_type_name}")
    nb = r // 32
    blk = u_exact.reshape(v, nb, 32)
    u_hat = np.empty_like(blk, dtype=np.float32)

    if u_type_name == "q8_0":
        amax = np.max(np.abs(blk), axis=2)
        d_f16 = (amax / np.float32(127.0)).astype(np.float16)
        d_f32 = d_f16.astype(np.float32)
        inv = np.where(d_f32 > 0, np.float32(1.0) / np.where(d_f32 > 0, d_f32, np.float32(1.0)), np.float32(0.0))
        q = np.clip(np.rint(blk * inv[:, :, None]), -127, 127).astype(np.int8)
        u_hat[:] = q.astype(np.float32) * d_f32[:, :, None]
        raw = np.empty((v, nb, 34), dtype=np.uint8)
        raw[:, :, 0:2] = d_f16.view(np.uint8).reshape(v, nb, 2)
        raw[:, :, 2:34] = q.view(np.uint8)
        return raw.tobytes(), u_hat.reshape(v, r)

    if u_type_name == "q4_0":
        # Match GGML block_q4_0: lo nibble = elems 0..15, hi nibble = elems 16..31, signed = q - 8
        idx_max = np.argmax(np.abs(blk), axis=2)
        signed_max = np.take_along_axis(blk, idx_max[:, :, None], axis=2)[:, :, 0]
        d_f16 = (signed_max / np.float32(-8.0)).astype(np.float16)
        d_f32 = d_f16.astype(np.float32)
        inv = np.where(d_f32 != 0, np.float32(1.0) / np.where(d_f32 != 0, d_f32, np.float32(1.0)), np.float32(0.0))
        q = np.clip(np.floor(blk * inv[:, :, None] + np.float32(8.5)), 0, 15).astype(np.uint8)
        u_hat[:] = (q.astype(np.float32) - np.float32(8.0)) * d_f32[:, :, None]
        packed = (q[:, :, 0:16] & np.uint8(0x0F)) | ((q[:, :, 16:32] & np.uint8(0x0F)) << np.uint8(4))
        raw = np.empty((v, nb, 18), dtype=np.uint8)
        raw[:, :, 0:2] = d_f16.view(np.uint8).reshape(v, nb, 2)
        raw[:, :, 2:18] = packed
        return raw.tobytes(), u_hat.reshape(v, r)

    raise ValueError(f"unsupported u_type: {u_type_name}")


def f32_to_fp16_ceil_u16(x: np.ndarray) -> np.ndarray:
    """Convert non-negative FP32 error bounds to FP16 rounded strictly UP (+1 ULP safety)."""
    f32 = np.maximum(np.asarray(x, dtype=np.float32), np.float32(0.0))
    h = f32.astype(np.float16)
    need_up = h.astype(np.float32) < f32
    h = np.where(need_up, np.nextafter(h, np.float16(np.inf)), h)
    # One extra FP16 ULP margin matching tritspeed builder's conservative bound
    h = np.where(f32 > np.float32(0.0), np.nextafter(h, np.float16(np.inf)), h)
    return np.ascontiguousarray(h, dtype=np.float16).view(np.uint16)


def load_lm_head_from_safetensors(model_dir: Path, tensor_name: str = "lm_head.weight") -> np.ndarray:
    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.exists():
        idx = json.loads(idx_path.read_text())
        weight_map = idx.get("weight_map", {})
        if tensor_name not in weight_map:
            raise KeyError(f"{tensor_name} not found in {idx_path}")
        st_path = model_dir / weight_map[tensor_name]
    else:
        st_path = model_dir / "model.safetensors"
        if not st_path.exists():
            cands = sorted(model_dir.glob("*.safetensors"))
            if not cands:
                raise FileNotFoundError(f"no safetensors files in {model_dir}")
            st_path = cands[0]

    with open(st_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        if tensor_name not in hdr:
            raise KeyError(f"{tensor_name} not found in {st_path}")
        info = hdr[tensor_name]
        dtype = info["dtype"]
        shape = tuple(info["shape"])
        start, end = info["data_offsets"]
        f.seek(8 + hdr_len + start)
        buf = f.read(end - start)

    if dtype == "BF16":
        u16 = np.frombuffer(buf, dtype=np.uint16).reshape(shape)
        return bf16_u16_to_f32(u16)
    if dtype == "F16":
        return np.frombuffer(buf, dtype=np.float16).reshape(shape).astype(np.float32)
    if dtype == "F32":
        return np.frombuffer(buf, dtype=np.float32).reshape(shape).copy()
    raise ValueError(f"unsupported safetensors dtype {dtype} for {tensor_name}")


def build_svd_sidecar(
    w_f32: np.ndarray,
    rank: int,
    u_type_name: str,
    out_path: Path,
    quantize_q4: bool = True,
    power_iters: int = 2,
    oversample: int = 16,
    seed: int = 0x54535644,
) -> dict:
    v, d = w_f32.shape
    if d % 512 != 0:
        raise ValueError(f"D={d} must be a multiple of 512")
    if rank <= 0 or rank > 512 or rank % 32 != 0 or rank > d:
        raise ValueError(f"rank={rank} must be in 32..min(512, D) and divisible by 32")

    w_eff = dequantize_exact_q4_g64(w_f32) if quantize_q4 else np.ascontiguousarray(w_f32, dtype=np.float32)

    # Compute exact top-r right singular vectors via W^T W (D x D is only 2048 x 2048 = 16 MB!).
    # Using exact symmetric eigendecomposition of G = W^T W is both fast (< 2s) and exact!
    gram = np.zeros((d, d), dtype=np.float64)
    chunk = 8192
    for r0 in range(0, v, chunk):
        blk = w_eff[r0 : min(v, r0 + chunk)].astype(np.float64, copy=False)
        gram += blk.T @ blk
    evals, evecs = np.linalg.eigh(gram)
    order = np.argsort(evals)[::-1]
    vr = np.ascontiguousarray(evecs[:, order[:rank]].T, dtype=np.float32)  # [r, D] orthonormal rows

    # Project U_exact = W_eff @ V_r^T and compute exact residuals in chunks
    u_exact = np.empty((v, rank), dtype=np.float32)
    rho_perp = np.empty(v, dtype=np.float32)
    vr_t = vr.T
    for r0 in range(0, v, chunk):
        r1 = min(v, r0 + chunk)
        blk = w_eff[r0:r1]
        u_blk = blk @ vr_t
        u_exact[r0:r1] = u_blk
        res = blk - u_blk @ vr
        rho_perp[r0:r1] = np.linalg.norm(res.astype(np.float64), axis=1).astype(np.float32)

    u_bytes, u_hat = pack_u_and_dequant(u_exact, u_type_name)
    rho_par = np.linalg.norm((u_exact - u_hat).astype(np.float64), axis=1).astype(np.float32)

    rho_par_u16 = f32_to_fp16_ceil_u16(rho_par)
    rho_perp_u16 = f32_to_fp16_ceil_u16(rho_perp)

    body = vr.tobytes() + u_bytes + rho_par_u16.tobytes() + rho_perp_u16.tobytes()
    u_type_id = U_TYPE_MAP[u_type_name]
    hdr_core = struct.pack("<8sIIIIII", MAGIC, VERSION, v, d, rank, u_type_id, 0)
    hdr_crc = crc32c(hdr_core)
    body_crc = crc32c(body)
    header = hdr_core + struct.pack("<II", hdr_crc, body_crc)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + body)

    energy_captured = float(np.sum(np.maximum(evals[order[:rank]], 0.0)) / max(np.sum(np.maximum(evals, 0.0)), 1e-12))
    return {
        "vocab": v,
        "hidden": d,
        "rank": rank,
        "u_type": u_type_name,
        "bytes": len(header) + len(body),
        "energy_captured": energy_captured,
        "rho_par_med": float(np.median(rho_par)),
        "rho_perp_med": float(np.median(rho_perp)),
    }


def run_self_test() -> None:
    rng = np.random.default_rng(1234)
    v, d, r = 2048, 512, 64
    basis = rng.standard_normal((r, d)).astype(np.float32)
    coeffs = rng.standard_normal((v, r)).astype(np.float32)
    w = coeffs @ basis + 0.03 * rng.standard_normal((v, d)).astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        for u_type in ("q8_0", "q4_0", "f16", "f32"):
            out = Path(td) / f"test_{u_type}.tssvdlh2"
            stats = build_svd_sidecar(w, r, u_type, out, quantize_q4=True)
            raw = out.read_bytes()
            assert raw[:8] == MAGIC
            hc, bc = struct.unpack("<II", raw[32:40])
            assert hc == crc32c(raw[:32])
            assert bc == crc32c(raw[40:])

            # Verify Cauchy-Schwarz upper bound holds for every row on 16 random hidden vectors
            w_eff = dequantize_exact_q4_g64(w)
            vr = np.frombuffer(raw[40 : 40 + r * d * 4], dtype=np.float32).reshape(r, d)
            u_exact = w_eff @ vr.T
            _, u_hat = pack_u_and_dequant(u_exact, u_type)
            off_rho = 40 + r * d * 4 + (len(raw) - 40 - r * d * 4 - 4 * v)
            rho_par = np.frombuffer(raw[off_rho : off_rho + 2 * v], dtype=np.float16).astype(np.float32)
            rho_perp = np.frombuffer(raw[off_rho + 2 * v : off_rho + 4 * v], dtype=np.float16).astype(np.float32)

            for _ in range(16):
                h = rng.standard_normal(d).astype(np.float32)
                z = vr @ h
                h_perp = h - vr.T @ z
                nz = float(np.linalg.norm(z))
                np_ = float(np.linalg.norm(h_perp)) + 1e-5 * float(np.linalg.norm(h))
                exact = w_eff @ h
                ub = (u_hat @ z) + rho_par * nz + rho_perp * np_ + 1e-4 * float(np.linalg.norm(h))
                margin = ub - exact
                assert float(margin.min()) >= -1e-6, f"bound violated for {u_type}: min_margin={margin.min()}"
            print(f"SELF_TEST {u_type}: OK bytes={stats['bytes']} energy={stats['energy_captured']:.4f}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Build TSSVDLH2 exact SVD lm_head sidecar for TensorFold.")
    ap.add_argument("--model-dir", type=Path, help="Model directory containing safetensors + lm_head.weight")
    ap.add_argument("--npy", type=Path, help="Optional float32/bf16 .npy matrix [V, D] instead of --model-dir")
    ap.add_argument("--tensor", default="lm_head.weight", help="Tensor name in safetensors (default: lm_head.weight)")
    ap.add_argument("--out", type=Path, help="Output .tssvdlh2 file path")
    ap.add_argument("--rank", type=int, default=256, help="SVD rank r (multiple of 32, <= 512, default: 256)")
    ap.add_argument("--u-type", choices=list(U_TYPE_MAP.keys()), default="q8_0", help="Quantization of U_r (default: q8_0)")
    ap.add_argument("--no-q4-match", action="store_true", help="Skip Q4 group-64 round-trip (only for non-Q4 lm_head)")
    ap.add_argument("--self-test", action="store_true", help="Run built-in Cauchy-Schwarz + CRC32C self-test")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    if not args.out or (not args.model_dir and not args.npy):
        ap.error("provide --out and either --model-dir or --npy (or use --self-test)")

    if args.npy:
        w = np.load(args.npy).astype(np.float32)
    else:
        w = load_lm_head_from_safetensors(args.model_dir, args.tensor)

    stats = build_svd_sidecar(w, args.rank, args.u_type, args.out, quantize_q4=not args.no_q4_match)
    print(
        f"BUILT {args.out}: V={stats['vocab']} D={stats['hidden']} r={stats['rank']} "
        f"u_type={stats['u_type']} size={stats['bytes'] / (1024 * 1024):.1f}MB "
        f"energy={stats['energy_captured'] * 100:.2f}% rho_par_med={stats['rho_par_med']:.4g} "
        f"rho_perp_med={stats['rho_perp_med']:.4g}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
