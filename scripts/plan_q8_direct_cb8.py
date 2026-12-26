#!/usr/bin/env python3
"""Build a Q8_0 (+ optional keep-mask) Dell evaluation GGUF with exact CB8-rounded expert scales.

Extends the Astra desk `plan_q8_direct.py` workflow (without modifying the run copy) so the Dell
quality read compares the exact FP16-scale Sinkguard Q8_0 keep-mask GGUF against a CB8-scale GGUF
where the ONLY difference is 8-bit per-layer-per-plane FP16 scale codebook rounding on each kept
expert's 128-weight ternary blocks before dequant, sidecar addition, H128 rotation, BF16 cast, and
Q8_0 requantization.

Supports:
  - Both drop layouts:
      * Dec 21 Sinkguard drop (`ckpt_2p_ref.pt`, `r1b_ref.pt`, `sidecars_nested_40.pt`,
        `assemble_plan_layer.py`) — the exact drop that produced `unif_45k_sinkguard_2p53-Q8_0-keepmask.gguf`.
      * Dec 22 1p_unconstrained drop (`ckpt_1p_unconstrained.pt`, `ckpt_2p_sinks_wide.pt`,
        `sidecars_1puncon_45k.pt`, `assemble_1puncon_plan_layer.py`, optional `--r1b-scales`).
  - Exact phone codebook loading via `--scale-cb8-codebook PATH`:
      * `.npz` saved by `scale_cb8.py transcode-pack --save-codebook`
      * `.npy` array of shape `[n_layers, 2, 256]` (float16)
      * `experts_ts_cb8.bin` (`TFVTSPK1` with `HAS_SCALE_CB8_FLAG`) directly — extracts the exact
        codebook table embedded in the phone pack header!
  - Deterministic re-fitting via `--scale-cb8-fit` (runs the exact `scale_cb8.py` fitter on the
    drop's kept experts, optionally saving `--save-codebook`).
  - `--no-keepmask` to emit the Q8_0 GGUF without `blk.N.exp_probs_b.bias` so `gguf_add_keepmask.py`
    can be run as a separate step; default appends keep-masks in one pass (byte-identical to running
    `--no-keepmask` followed by `gguf_add_keepmask.py`).
  - Detailed per-layer and global scale-mismatch counters (`changed_blocks`, `mean_rel_scale_err`,
    `w_mean_rel_scale_err`, `p99_rel_scale_err`, `max_rel_scale_err`, `weight_rel_l2`,
    `weight_sqnr_db`) written to `<out>.report.json`.

Usage:
  plan_q8_direct_cb8.py --base-q8 BASE.gguf --out OUT.gguf --drop-dir DROP --plan PLAN.pt \
      --scale-cb8-codebook PATH [--no-keepmask] [--layers 40]
  plan_q8_direct_cb8.py --self-test-synthetic
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

Q8_0, BF16, F32 = 8, 30, 0
SCALE_CB_ENTRIES = 256
SCALE_CB_PLANES = 2
PACK_MAGIC = b"TFVTSPK1"
HAS_SCALE_CB8_FLAG = 8


# ---------------------------------------------------------------- GGUF header parser (identical to gguf_add_keepmask.py)
class Hdr:
    def __init__(self, path: Path):
        self.f = open(path, "rb")
        f = self.f
        assert f.read(4) == b"GGUF"
        self.version, self.n_t, self.n_kv = struct.unpack("<IQQ", f.read(20))
        assert self.version == 3
        self.kv: dict[str, Any] = {}
        for _ in range(self.n_kv):
            k = self._str()
            self.kv[k] = self._val()
        self.kv_end = f.tell()
        self.tensors: dict[str, tuple[tuple[int, ...], int, int]] = {}
        for _ in range(self.n_t):
            name = self._str()
            (nd,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ty, off = struct.unpack("<IQ", f.read(12))
            self.tensors[name] = (dims, ty, off)
        self.infos_end = f.tell()
        self.align = int(self.kv.get("general.alignment", 32))
        self.data_off = -(-self.infos_end // self.align) * self.align

    def close(self) -> None:
        self.f.close()

    def _str(self) -> str:
        (n,) = struct.unpack("<Q", self.f.read(8))
        return self.f.read(n).decode("utf-8")

    def _val(self, vt: int | None = None) -> Any:
        f = self.f
        if vt is None:
            (vt,) = struct.unpack("<I", f.read(4))
        if vt == 8:
            return self._str()
        if vt == 9:
            et, n = struct.unpack("<IQ", f.read(12))
            return [self._val(et) for _ in range(n)]
        fmt = {
            0: "<B",
            1: "<b",
            2: "<H",
            3: "<h",
            4: "<I",
            5: "<i",
            6: "<f",
            7: "<?",
            10: "<Q",
            11: "<q",
            12: "<d",
        }[vt]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


# ---------------------------------------------------------------- Q8_0 quantizer (exact match to plan_q8_direct.py)
def q8_0_bytes(w: torch.Tensor) -> bytes:
    """ggml quantize_row_q8_0_ref over the last dim of w (any float dtype) -> bytes (rows of 34-byte blocks)."""
    x = w.float().reshape(-1, 32)
    amax = x.abs().amax(-1, keepdim=True)
    d = amax / 127.0
    idv = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    v = (x * idv).double()
    t = torch.trunc(v)
    q = torch.where((v - t).abs() >= 0.5, t + torch.sign(v), t)  # roundf: half away from zero (exact in f64)
    q = q.to(torch.int8)
    dh = d.half().view(torch.int16).numpy().astype("<i2")
    out = np.empty((x.shape[0], 34), dtype=np.uint8)
    out[:, :2] = dh.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.numpy().view(np.uint8)
    return out.tobytes()


# ---------------------------------------------------------------- 2-bit packed ternary stats (bit-exact with scale_cb8.py)
def _build_2b_stats_luts() -> tuple[np.ndarray, np.ndarray]:
    vals = np.arange(256, dtype=np.int32)
    trits = np.stack([np.clip(((vals >> s) & 3) - 1, -1, 1) for s in (0, 2, 4, 6)], axis=-1).astype(np.int16)
    nnz_2b = (trits != 0).sum(axis=1).astype(np.uint8)
    dot_2b = (trits @ trits.T).astype(np.int8)
    return nnz_2b, dot_2b


NNZ_2B, DOT_2B = _build_2b_stats_luts()


def packed_2b_block_nnz(packed_2b: np.ndarray) -> np.ndarray:
    """Exact nonzero trit count per 128-weight block from 2-bit packed [..., cols/4] u8 -> [..., cols/128] u8."""
    assert packed_2b.dtype == np.uint8 and packed_2b.shape[-1] % 32 == 0
    nb = packed_2b.shape[-1] // 32
    p = packed_2b.reshape(*packed_2b.shape[:-1], nb, 32)
    return NNZ_2B[p].sum(axis=-1, dtype=np.uint8)


def packed_2b_block_gamma(p1_2b: np.ndarray, p2_2b: np.ndarray) -> np.ndarray:
    """Exact cross-plane trit dot product gamma = t1 . t2 in [-128, 128] per 128-weight block -> int16."""
    assert p1_2b.shape == p2_2b.shape and p1_2b.dtype == np.uint8 and p1_2b.shape[-1] % 32 == 0
    nb = p1_2b.shape[-1] // 32
    a = p1_2b.reshape(*p1_2b.shape[:-1], nb, 32)
    b = p2_2b.reshape(*p2_2b.shape[:-1], nb, 32)
    return DOT_2B[a, b].sum(axis=-1, dtype=np.int16)


def _load_scale_cb8_module():
    cb8_path = Path(__file__).resolve().parent / "scale_cb8.py"
    spec = importlib.util.spec_from_file_location("scale_cb8", str(cb8_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {cb8_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_codebooks_any(path: Path, min_layers: int) -> tuple[np.ndarray, str, str]:
    """Load [n_layers, 2, 256] <f2 codebooks from .npz, .npy, or a CB8 TFVTSPK1 pack (.bin).

    Returns (codebooks_f16, source_kind, cb_table_sha256).
    """
    p = Path(path)
    with open(p, "rb") as f:
        head8 = f.read(8)

    if head8 == PACK_MAGIC:
        cb8 = _load_scale_cb8_module()
        with open(p, "rb") as f:
            meta = cb8.parse_pack_header(f.read(cb8.HEADER_BYTES))
            if (meta["flags"] & HAS_SCALE_CB8_FLAG) == 0:
                raise SystemExit(f"REFUSE: {p} is a TFVTSPK1 pack without HAS_SCALE_CB8_FLAG")
            n_l = int(meta["n_layers"])
            planes = int(meta["scale_cb_planes"])
            if planes != SCALE_CB_PLANES or n_l < min_layers:
                raise SystemExit(f"REFUSE: bad codebook dims in {p}: layers={n_l}, planes={planes}")
            f.seek(int(meta["scale_cb_off"]))
            raw = f.read(n_l * SCALE_CB_PLANES * SCALE_CB_ENTRIES * 2)
            cbs = np.frombuffer(raw, dtype="<f2").copy().reshape(n_l, SCALE_CB_PLANES, SCALE_CB_ENTRIES)
            kind = "tfvtspk1_pack"
    else:
        loaded = np.load(p, allow_pickle=False)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            if "codebooks" not in loaded:
                raise SystemExit(f"REFUSE: {p} (.npz) missing 'codebooks' key")
            cbs = np.ascontiguousarray(loaded["codebooks"], dtype="<f2")
            loaded.close()
            kind = "npz"
        else:
            cbs = np.ascontiguousarray(loaded, dtype="<f2")
            kind = "npy"

    if cbs.ndim != 3 or cbs.shape[1:] != (SCALE_CB_PLANES, SCALE_CB_ENTRIES) or cbs.shape[0] < min_layers:
        raise SystemExit(f"REFUSE: codebook shape {cbs.shape} incompatible with min_layers={min_layers}")
    if not np.all(np.isfinite(cbs.astype(np.float64))):
        raise SystemExit(f"REFUSE: codebook {p} contains non-finite FP16 entries")
    cb_sha = hashlib.sha256(np.ascontiguousarray(cbs, dtype="<f2").tobytes()).hexdigest()
    return cbs, kind, cb_sha


def assign_2p_from_stats(
    cb8_mod,
    s1: np.ndarray,
    n1: np.ndarray,
    s2: np.ndarray,
    n2: np.ndarray,
    gm_i16: np.ndarray,
    cb0: np.ndarray,
    cb1: np.ndarray,
    use_joint: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact mirror of `scale_cb8._assign_2p_blocks` operating directly on 2-bit-derived stats."""
    i0 = cb8_mod.quantize_scales_1p(s1, n1, cb0)
    i1 = cb8_mod.quantize_scales_1p(s2, n2, cb1)
    if not use_joint:
        return i0, i1

    gm = gm_i16.astype(np.float64)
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
        cand1 = ord1[cb8_mod._nearest_sorted_idx(cb1f[ord1], s2_eff)].astype(np.uint8)
        i1 = np.where(_e(c1, cb1f[cand1]) < _e(c1, c2), cand1, i1)

        c2 = cb1f[i1]
        s1_eff = np.where(n1f > 0.0, s1f - (gm / np.maximum(n1f, 1.0)) * (c2 - s2f), 0.0)
        cand0 = ord0[cb8_mod._nearest_sorted_idx(cb0f[ord0], s1_eff)].astype(np.uint8)
        i0 = np.where(_e(cb0f[cand0], c2) < _e(c1, c2), cand0, i0)
    return i0, i1


class ScaleMismatchAccumulator:
    """Exact mismatch & weight-space error counters matching `scale_cb8.py`'s report table."""

    def __init__(self) -> None:
        self.total_blocks: int = 0
        self.active_blocks: int = 0
        self.changed_blocks: int = 0
        self.changed_active_blocks: int = 0
        self.sum_rel_err: float = 0.0
        self.sum_w_rel_err: float = 0.0
        self.sum_w_nnz: float = 0.0
        self.max_rel_err: float = 0.0
        self.sig_sq: float = 0.0
        self.err_sq: float = 0.0
        self.rel_samples: list[np.ndarray] = []

    def add_1p(self, orig_f16: np.ndarray, quant_f16: np.ndarray, nnz: np.ndarray) -> None:
        s = np.ascontiguousarray(orig_f16, dtype="<f2").reshape(-1)
        q = np.ascontiguousarray(quant_f16, dtype="<f2").reshape(-1)
        n = np.ascontiguousarray(nnz, dtype=np.float64).reshape(-1)
        s_u16 = s.view("<u2")
        q_u16 = q.view("<u2")
        s64 = s.astype(np.float64)
        q64 = q.astype(np.float64)
        active = (s64 != 0.0) & (n > 0.0)
        changed = s_u16 != q_u16

        self.total_blocks += int(s.size)
        self.changed_blocks += int(np.sum(changed))
        n_act = int(np.sum(active))
        if n_act == 0:
            return
        self.active_blocks += n_act
        self.changed_active_blocks += int(np.sum(changed & active))
        sa = s64[active]
        qa = q64[active]
        na = n[active]
        rel = np.abs(qa - sa) / np.maximum(np.abs(sa), 1e-30)
        self.sum_rel_err += float(np.sum(rel))
        self.sum_w_rel_err += float(np.dot(na, rel))
        self.sum_w_nnz += float(np.sum(na))
        self.max_rel_err = max(self.max_rel_err, float(np.max(rel)))
        self.sig_sq += float(np.dot(na, sa * sa))
        self.err_sq += float(np.dot(na, (qa - sa) ** 2))
        self.rel_samples.append(rel.astype(np.float32))

    def add_2p_joint(
        self,
        s1: np.ndarray,
        q1: np.ndarray,
        n1: np.ndarray,
        s2: np.ndarray,
        q2: np.ndarray,
        n2: np.ndarray,
        gm: np.ndarray,
    ) -> None:
        # Track individual scale stats on plane 0 and plane 1, and exact joint weight-space energy.
        s1_64 = np.ascontiguousarray(s1, dtype="<f2").reshape(-1).astype(np.float64)
        q1_64 = np.ascontiguousarray(q1, dtype="<f2").reshape(-1).astype(np.float64)
        n1_64 = np.ascontiguousarray(n1, dtype=np.float64).reshape(-1)
        s2_64 = np.ascontiguousarray(s2, dtype="<f2").reshape(-1).astype(np.float64)
        q2_64 = np.ascontiguousarray(q2, dtype="<f2").reshape(-1).astype(np.float64)
        n2_64 = np.ascontiguousarray(n2, dtype=np.float64).reshape(-1)
        gm_64 = np.ascontiguousarray(gm, dtype=np.float64).reshape(-1)

        # Accumulate scale counts/rel-errs via add_1p on each plane, then replace sig_sq/err_sq with joint cross-term.
        sig_before = self.sig_sq
        err_before = self.err_sq
        self.add_1p(s1, q1, n1)
        self.add_1p(s2, q2, n2)
        d1 = q1_64 - s1_64
        d2 = q2_64 - s2_64
        self.sig_sq = sig_before + float(np.sum(n1_64 * s1_64 * s1_64 + n2_64 * s2_64 * s2_64 + 2.0 * gm_64 * s1_64 * s2_64))
        self.err_sq = err_before + float(np.sum(n1_64 * d1 * d1 + n2_64 * d2 * d2 + 2.0 * gm_64 * d1 * d2))

    def merge(self, other: "ScaleMismatchAccumulator") -> None:
        self.total_blocks += other.total_blocks
        self.active_blocks += other.active_blocks
        self.changed_blocks += other.changed_blocks
        self.changed_active_blocks += other.changed_active_blocks
        self.sum_rel_err += other.sum_rel_err
        self.sum_w_rel_err += other.sum_w_rel_err
        self.sum_w_nnz += other.sum_w_nnz
        self.max_rel_err = max(self.max_rel_err, other.max_rel_err)
        self.sig_sq += other.sig_sq
        self.err_sq += other.err_sq
        self.rel_samples.extend(other.rel_samples)

    def summary(self, include_p99: bool = True) -> dict[str, Any]:
        mean_rel = self.sum_rel_err / max(self.active_blocks, 1)
        w_mean_rel = self.sum_w_rel_err / max(self.sum_w_nnz, 1e-30)
        p99_rel = 0.0
        if include_p99 and self.rel_samples:
            cat = np.concatenate(self.rel_samples)
            if cat.size > 0:
                p99_rel = float(np.quantile(cat, 0.99))
        rel_l2 = math.sqrt(max(self.err_sq, 0.0) / max(self.sig_sq, 1e-30))
        sqnr_db = (
            10.0 * math.log10(max(self.sig_sq, 1e-30) / max(self.err_sq, 1e-30))
            if self.err_sq > 0.0
            else float("inf")
        )
        return {
            "total_blocks": self.total_blocks,
            "active_blocks": self.active_blocks,
            "changed_blocks": self.changed_blocks,
            "changed_active_blocks": self.changed_active_blocks,
            "changed_frac": self.changed_blocks / max(self.total_blocks, 1),
            "changed_active_frac": self.changed_active_blocks / max(self.active_blocks, 1),
            "mean_rel_scale_err": mean_rel,
            "w_mean_rel_scale_err": w_mean_rel,
            "p99_rel_scale_err": p99_rel,
            "max_rel_scale_err": self.max_rel_err,
            "weight_rel_l2": rel_l2,
            "weight_sqnr_db": sqnr_db,
        }


# ---------------------------------------------------------------- Drop layout detection & per-layer codebook fit/round
def detect_drop_kind(drop_dir: Path, requested: str) -> str:
    if requested != "auto":
        return requested
    if (drop_dir / "ckpt_2p_ref.pt").exists() and (drop_dir / "r1b_ref.pt").exists():
        return "sinkguard"
    if (drop_dir / "ckpt_1p_unconstrained.pt").exists() and (drop_dir / "ckpt_2p_sinks_wide.pt").exists():
        return "1puncon"
    raise SystemExit(
        f"REFUSE: cannot detect drop layout in {drop_dir} "
        "(expected ckpt_2p_ref.pt + r1b_ref.pt or ckpt_1p_unconstrained.pt + ckpt_2p_sinks_wide.pt)"
    )


def _load_module_from_path(mod_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_1p_layer_tensors(drop_kind: str, ck1, ck2, r1b, r1b_item, li: int):
    if drop_kind == "sinkguard":
        p1 = ck2["layers"][li]["packed_p1"]
        s1 = (r1b_item if r1b_item is not None else r1b)["layers"][li]["scales_p1_refit"]
        return p1, s1
    p1 = ck1["layers"][li]["packed_p1"]
    if r1b_item is not None:
        s1 = r1b_item["layers"][li]["scales_p1_refit"]
    else:
        s1 = ck1["layers"][li]["scales_p1"]
    return p1, s1


def fit_layer_codebooks_from_drop(
    cb8_mod,
    drop_kind: str,
    ck1,
    ck2,
    r1b,
    r1b_item,
    pl,
    li: int,
    imp_layer: np.ndarray,
    mode: str = "log_then_weight_refit",
    refit_iters: int = 5,
    joint_iters: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically fit (cb0, cb1) for layer `li` using the exact same block collection order as `scale_cb8.py`."""
    kept_ids = sorted(int(x) for x in pl["keep"][li])
    is_2p = pl["is_2p"][li]
    p1_1p, s1_1p_map = _get_1p_layer_tensors(drop_kind, ck1, ck2, r1b, r1b_item, li)
    ld2 = ck2["layers"][li]

    s1_1p_list, n1_1p_list, w1_1p_list = [], [], []
    s1_2p_list, n1_2p_list, s2_2p_list, n2_2p_list, gm_2p_list, w_2p_list = [], [], [], [], [], []

    for e in kept_ids:
        w_e = float(imp_layer[e])
        if bool(is_2p[e].item()):
            gu_p1 = np.concatenate([ld2["packed_p1"]["gate"][e].numpy(), ld2["packed_p1"]["up"][e].numpy()], axis=0)
            gu_s1 = np.concatenate([ld2["scales_p1"]["gate"][e].numpy(), ld2["scales_p1"]["up"][e].numpy()], axis=0).astype("<f2")
            gu_p2 = np.concatenate([ld2["packed_p2"]["gate"][e].numpy(), ld2["packed_p2"]["up"][e].numpy()], axis=0)
            gu_s2 = np.concatenate([ld2["scales_p2"]["gate"][e].numpy(), ld2["scales_p2"]["up"][e].numpy()], axis=0).astype("<f2")
            dn_p1 = ld2["packed_p1"]["down"][e].numpy()
            dn_s1 = ld2["scales_p1"]["down"][e].numpy().astype("<f2")
            dn_p2 = ld2["packed_p2"]["down"][e].numpy()
            dn_s2 = ld2["scales_p2"]["down"][e].numpy().astype("<f2")
            for p1_m, s1_m, p2_m, s2_m in ((gu_p1, gu_s1, gu_p2, gu_s2), (dn_p1, dn_s1, dn_p2, dn_s2)):
                n1 = packed_2b_block_nnz(p1_m).reshape(-1)
                n2 = packed_2b_block_nnz(p2_m).reshape(-1)
                gm = packed_2b_block_gamma(p1_m, p2_m).reshape(-1)
                s1_f = s1_m.reshape(-1)
                s2_f = s2_m.reshape(-1)
                s1_2p_list.append(s1_f)
                n1_2p_list.append(n1)
                s2_2p_list.append(s2_f)
                n2_2p_list.append(n2)
                gm_2p_list.append(gm)
                w_2p_list.append(np.full(s1_f.size, w_e, dtype=np.float64))
        else:
            gu_p1 = np.concatenate([p1_1p["gate"][e].numpy(), p1_1p["up"][e].numpy()], axis=0)
            gu_s1 = np.concatenate([s1_1p_map["gate"][e].numpy(), s1_1p_map["up"][e].numpy()], axis=0).astype("<f2")
            dn_p1 = p1_1p["down"][e].numpy()
            dn_s1 = s1_1p_map["down"][e].numpy().astype("<f2")
            for p1_m, s1_m in ((gu_p1, gu_s1), (dn_p1, dn_s1)):
                n1 = packed_2b_block_nnz(p1_m).reshape(-1)
                s1_f = s1_m.reshape(-1)
                s1_1p_list.append(s1_f)
                n1_1p_list.append(n1)
                w1_1p_list.append(np.full(s1_f.size, w_e, dtype=np.float64))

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

    cb0, _ = cb8_mod.fit_plane_codebook(s1_comb, n1_comb, w1_comb, refit_iters=refit_iters, mode=mode)
    if has_2p:
        cb1, _ = cb8_mod.fit_plane_codebook(s2_2p_all, n2_2p_all, w_2p_all, refit_iters=refit_iters, mode=mode)
        if joint_iters > 0 and mode != "log_lloyd":
            cb0, cb1, _, _, _ = cb8_mod.refit_two_plane_joint(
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
        cb1 = cb0.copy()
    return cb0.astype("<f2"), cb1.astype("<f2")


def round_layer_scales_cb8(
    cb8_mod,
    drop_kind: str,
    ck1,
    ck2,
    r1b,
    r1b_item,
    pl,
    li: int,
    cb0: np.ndarray,
    cb1: np.ndarray,
    use_joint_2p: bool = True,
) -> tuple[Any, Any, Any, Any, dict[str, ScaleMismatchAccumulator]]:
    """Return shallow per-layer wrappers with CB8-rounded FP16 scales for kept experts, plus mismatch accumulators.

    Does NOT mutate the source mmap'd checkpoint dictionaries.
    """
    kept_ids = sorted(int(x) for x in pl["keep"][li])
    is_2p = pl["is_2p"][li]
    p1_1p, s1_1p_src = _get_1p_layer_tensors(drop_kind, ck1, ck2, r1b, r1b_item, li)
    ld2 = ck2["layers"][li]

    acc_1p = ScaleMismatchAccumulator()
    acc_2p = ScaleMismatchAccumulator()
    acc_all = ScaleMismatchAccumulator()

    # Clone only the scale tensors for layer `li` so we never mutate mmap'd inputs.
    s1_1p_out = {k: s1_1p_src[k].clone() for k in ("gate", "up", "down")}
    s1_2p_out = {k: ld2["scales_p1"][k].clone() for k in ("gate", "up", "down")}
    s2_2p_out = {k: ld2["scales_p2"][k].clone() for k in ("gate", "up", "down")}

    for e in kept_ids:
        if bool(is_2p[e].item()):
            for proj in ("gate", "up", "down"):
                p1_np = ld2["packed_p1"][proj][e].numpy()
                p2_np = ld2["packed_p2"][proj][e].numpy()
                s1_t = ld2["scales_p1"][proj][e]
                s2_t = ld2["scales_p2"][proj][e]
                s1_np = s1_t.to(torch.float16).numpy().astype("<f2")
                s2_np = s2_t.to(torch.float16).numpy().astype("<f2")
                n1 = packed_2b_block_nnz(p1_np)
                n2 = packed_2b_block_nnz(p2_np)
                gm = packed_2b_block_gamma(p1_np, p2_np)
                i0, i1 = assign_2p_from_stats(cb8_mod, s1_np, n1, s2_np, n2, gm, cb0, cb1, use_joint=use_joint_2p)
                q1 = cb0[i0]
                q2 = cb1[i1]
                s1_2p_out[proj][e] = torch.from_numpy(q1.copy()).to(s1_t.dtype)
                s2_2p_out[proj][e] = torch.from_numpy(q2.copy()).to(s2_t.dtype)
                acc_2p.add_2p_joint(s1_np, q1, n1, s2_np, q2, n2, gm)
                acc_all.add_2p_joint(s1_np, q1, n1, s2_np, q2, n2, gm)
        else:
            for proj in ("gate", "up", "down"):
                p1_np = p1_1p[proj][e].numpy()
                s1_t = s1_1p_src[proj][e]
                s1_np = s1_t.to(torch.float16).numpy().astype("<f2")
                n1 = packed_2b_block_nnz(p1_np)
                i0 = cb8_mod.quantize_scales_1p(s1_np, n1, cb0)
                q1 = cb0[i0]
                s1_1p_out[proj][e] = torch.from_numpy(q1.copy()).to(s1_t.dtype)
                acc_1p.add_1p(s1_np, q1, n1)
                acc_all.add_1p(s1_np, q1, n1)

    ck2_w = {"layers": {li: {**ld2, "scales_p1": s1_2p_out, "scales_p2": s2_2p_out}}}
    if drop_kind == "sinkguard":
        r1b_src_li = (r1b_item if r1b_item is not None else r1b)["layers"][li]
        r1b_w = {"layers": {li: {**r1b_src_li, "scales_p1_refit": s1_1p_out}}}
        return None, ck2_w, r1b_w, None, {"p1_1p": acc_1p, "p2_2p": acc_2p, "all": acc_all}
    else:
        ck1_ld = ck1["layers"][li]
        if r1b_item is not None:
            r1b_w = {"layers": {li: {**r1b_item["layers"][li], "scales_p1_refit": s1_1p_out}}}
            return ck1, ck2_w, None, r1b_w, {"p1_1p": acc_1p, "p2_2p": acc_2p, "all": acc_all}
        ck1_w = {"layers": {li: {**ck1_ld, "scales_p1": s1_1p_out}}}
        return ck1_w, ck2_w, None, None, {"p1_1p": acc_1p, "p2_2p": acc_2p, "all": acc_all}


def selftest_q8_vs_bf16(a) -> None:
    hq, hb = Hdr(a.base_q8), Hdr(a.base_bf16)
    try:
        with open(a.base_q8, "rb") as fq, open(a.base_bf16, "rb") as fb:
            for kind in ("gate", "up", "down"):
                n = f"blk.0.ffn_{kind}_exps.weight"
                dims, ty, off = hb.tensors[n]
                dq, tq, oq = hq.tensors[n]
                assert ty == BF16 and tq == Q8_0 and dims == dq, (ty, tq, dims, dq)
                cnt = int(np.prod(dims))
                fb.seek(hb.data_off + off)
                w = torch.frombuffer(bytearray(fb.read(cnt * 2)), dtype=torch.bfloat16)
                mine = q8_0_bytes(w)
                fq.seek(hq.data_off + oq)
                ref = fq.read(cnt // 32 * 34)
                nb = sum(1 for i in range(0, len(ref), 34) if ref[i : i + 34] != mine[i : i + 34])
                print(f"[q8-direct-cb8] selftest {n}: {cnt // 32} blocks, {nb} differ", flush=True)
                if mine != ref:
                    raise SystemExit("SELFTEST FAIL")
        print("[q8-direct-cb8] SELFTEST OK: layer 0 experts byte-identical to llama-quantize", flush=True)
    finally:
        hq.close()
        hb.close()


# ---------------------------------------------------------------- Core builder
def build_q8_gguf(a) -> dict[str, Any]:
    torch.set_grad_enabled(False)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(a.out.suffix + ".tmp")
    for p in (a.out,) if a.verify_existing_tmp else (a.out, tmp):
        if p.exists():
            raise SystemExit(f"REFUSE {p}: exists")

    D = a.drop_dir
    drop_kind = detect_drop_kind(D, a.drop_kind)
    if drop_kind == "sinkguard":
        AP = _load_module_from_path("assemble_plan_layer", D / "assemble_plan_layer.py")
    else:
        AP = _load_module_from_path("assemble_1puncon_plan_layer", D / "assemble_1puncon_plan_layer.py")

    h = Hdr(a.base_q8)
    try:
        arch = h.kv["general.architecture"]
        n_exp = int(h.kv[f"{arch}.expert_count"])
        n_used = int(h.kv[f"{arch}.expert_used_count"])

        ck1 = None
        r1b = None
        if drop_kind == "sinkguard":
            ck2 = torch.load(D / "ckpt_2p_ref.pt", map_location="cpu", weights_only=False, mmap=True)
            r1b = torch.load(D / "r1b_ref.pt", map_location="cpu", weights_only=False, mmap=True)
            sc_path = D / "sidecars_nested_40.pt"
        else:
            ck1 = torch.load(D / "ckpt_1p_unconstrained.pt", map_location="cpu", weights_only=False, mmap=True)
            ck2 = torch.load(D / "ckpt_2p_sinks_wide.pt", map_location="cpu", weights_only=False, mmap=True)
            sc_path = D / "sidecars_1puncon_45k.pt"

        pl = torch.load(a.plan, map_location="cpu", weights_only=False)
        need_sc = any(bool((pl["gu_r"][li] > 0).any() or (pl["dn_r"][li] > 0).any()) for li in range(a.layers))
        sc = torch.load(sc_path, map_location="cpu", weights_only=False) if need_sc else None
        r1b_item = torch.load(a.r1b_scales, map_location="cpu", weights_only=False) if a.r1b_scales else None
        print(
            f"[q8-direct-cb8] drop_kind={drop_kind} plan={pl.get('meta')} keepmask={not a.no_keepmask}",
            flush=True,
        )

        cb8_active = (a.scale_cb8_codebook is not None) or a.scale_cb8_fit
        cb8_mod = _load_scale_cb8_module() if cb8_active else None
        codebooks: np.ndarray | None = None
        cb_source: str | None = None
        cb_sha256: str | None = None
        imp_mat: np.ndarray | None = None

        if a.scale_cb8_codebook is not None and a.scale_cb8_fit:
            raise SystemExit("REFUSE: pass either --scale-cb8-codebook PATH or --scale-cb8-fit, not both")

        if a.scale_cb8_codebook is not None:
            codebooks, cb_source, cb_sha256 = load_codebooks_any(a.scale_cb8_codebook, a.layers)
            print(
                f"[q8-direct-cb8] loaded CB8 codebooks ({cb_source}) shape={codebooks.shape} sha256={cb_sha256[:16]}",
                flush=True,
            )
        elif a.scale_cb8_fit:
            assert cb8_mod is not None
            imp_mat = cb8_mod.load_importance_weights(a.importance, a.layers, n_exp)
            codebooks = np.zeros((a.layers, SCALE_CB_PLANES, SCALE_CB_ENTRIES), dtype="<f2")
            cb_source = f"fitted:{a.cb8_mode}"

        patched: dict[str, tuple[int, int]] = {}
        for li in range(a.layers):
            for kind in ("gate", "up", "down"):
                n = f"blk.{li}.ffn_{kind}_exps.weight"
                dims, ty, off = h.tensors[n]
                if ty != Q8_0:
                    raise SystemExit(f"REFUSE {n}: base type {ty}, not Q8_0")
                patched[n] = (off, int(np.prod(dims)) // 32 * 34)

        masks: dict[int, np.ndarray] = {}
        kept_n: dict[int, int] = {}
        for li in range(a.layers):
            ids = sorted(int(x) for x in pl["keep"][li])
            if len(ids) < n_used or min(ids) < 0 or max(ids) >= n_exp:
                raise SystemExit(f"REFUSE: layer {li} keep list bad")
            m = np.full(n_exp, -1e4, dtype="<f4")
            m[ids] = 0.0
            masks[li] = m
            kept_n[li] = len(ids)
            if not a.no_keepmask and f"blk.{li}.exp_probs_b.bias" in h.tensors:
                raise SystemExit("REFUSE: base already has a keep mask")

        data_len = a.base_q8.stat().st_size - h.data_off
        base_rel = -(-data_len // h.align) * h.align
        new_infos = b""
        new_offs: dict[int, int] = {}
        add_n_t = 0
        if not a.no_keepmask:
            cur = base_rel
            for li in range(a.layers):
                nm = f"blk.{li}.exp_probs_b.bias".encode()
                new_infos += (
                    struct.pack("<Q", len(nm))
                    + nm
                    + struct.pack("<I", 1)
                    + struct.pack("<Q", n_exp)
                    + struct.pack("<IQ", F32, cur)
                )
                new_offs[li] = cur
                cur += -(-(4 * n_exp) // h.align) * h.align
            add_n_t = a.layers

        rep: dict[str, Any] = dict(
            tool="plan_q8_direct_cb8",
            drop_kind=drop_kind,
            base_q8=str(a.base_q8),
            drop=str(D),
            plan=str(a.plan),
            meta=pl.get("meta", {}),
            plan_sha256=hashlib.sha256(a.plan.read_bytes()).hexdigest(),
            keepmask_embedded=not a.no_keepmask,
            cb8_enabled=cb8_active,
            cb8_source=cb_source,
            cb8_codebook_path=str(a.scale_cb8_codebook) if a.scale_cb8_codebook else None,
            cb8_codebook_sha256=cb_sha256,
            cb8_joint_2p=not a.no_joint_2p,
            layers={},
        )
        t0 = time.time()
        order = sorted(patched.items(), key=lambda kv: kv[1][0])
        if a.verify_existing_tmp:
            ht = Hdr(tmp)
            try:
                end = (
                    ht.data_off + new_offs[a.layers - 1] + 4 * n_exp
                    if not a.no_keepmask
                    else ht.data_off + data_len
                )
                if ht.n_t != h.n_t + add_n_t or tmp.stat().st_size != end:
                    raise SystemExit(
                        f"REFUSE: existing tmp incomplete ({tmp.stat().st_size} bytes vs {end}, {ht.n_t} tensors)"
                    )
            finally:
                ht.close()
            order = []

        global_acc = ScaleMismatchAccumulator()
        global_acc_1p = ScaleMismatchAccumulator()
        global_acc_2p = ScaleMismatchAccumulator()

        with open(a.base_q8, "rb") as fi, (
            open(tmp, "wb") if not a.verify_existing_tmp else open(tmp, "rb")
        ) as fo:
            if not a.verify_existing_tmp:
                fo.write(b"GGUF" + struct.pack("<IQQ", 3, h.n_t + add_n_t, h.n_kv))
                fi.seek(24)
                fo.write(fi.read(h.infos_end - 24))
                if new_infos:
                    fo.write(new_infos)
                fo.write(b"\x00" * ((-fo.tell()) % h.align))
                dstart = fo.tell()

                def copy_to(rel_end: int) -> None:
                    pos = fo.tell() - dstart
                    fi.seek(h.data_off + pos)
                    left = rel_end - pos
                    while left > 0:
                        buf = fi.read(min(left, 1 << 26))
                        fo.write(buf)
                        left -= len(buf)

                layer_bytes: dict[str, bytes] = {}
                for li in range(a.layers):
                    tl = time.time()
                    cb_layer_stats: dict[str, Any] | None = None
                    ck1_l, ck2_l, r1b_l, r1b_item_l = ck1, ck2, r1b, r1b_item

                    if cb8_active:
                        assert cb8_mod is not None and codebooks is not None
                        if a.scale_cb8_fit:
                            assert imp_mat is not None
                            cb0, cb1 = fit_layer_codebooks_from_drop(
                                cb8_mod,
                                drop_kind,
                                ck1,
                                ck2,
                                r1b,
                                r1b_item,
                                pl,
                                li,
                                imp_mat[li],
                                mode=a.cb8_mode,
                                refit_iters=a.cb8_refit_iters,
                                joint_iters=0 if a.no_joint_2p else a.cb8_joint_iters,
                            )
                            codebooks[li, 0] = cb0
                            codebooks[li, 1] = cb1
                        else:
                            cb0 = codebooks[li, 0]
                            cb1 = codebooks[li, 1]

                        ck1_l, ck2_l, r1b_l, r1b_item_l, accs = round_layer_scales_cb8(
                            cb8_mod,
                            drop_kind,
                            ck1,
                            ck2,
                            r1b,
                            r1b_item,
                            pl,
                            li,
                            cb0,
                            cb1,
                            use_joint_2p=not a.no_joint_2p,
                        )
                        global_acc.merge(accs["all"])
                        global_acc_1p.merge(accs["p1_1p"])
                        global_acc_2p.merge(accs["p2_2p"])
                        cb_layer_stats = {
                            "all": accs["all"].summary(include_p99=True),
                            "p1_1p": accs["p1_1p"].summary(include_p99=False),
                            "p2_2p": accs["p2_2p"].summary(include_p99=False),
                        }

                    if drop_kind == "sinkguard":
                        r1b_eff = r1b_item_l if r1b_item_l is not None else r1b_l
                        gu, dn, kept = AP.assemble_layer_bf16(
                            ck2_l, r1b_eff, sc, pl, li, device=a.device, out_dtype=torch.bfloat16
                        )
                    else:
                        gu, dn, kept = AP.assemble_1puncon_layer_bf16(
                            ck1_l, ck2_l, sc, pl, li, r1b_ppb=r1b_item_l, device=a.device, out_dtype=torch.bfloat16
                        )

                    ks = set(int(x) for x in kept)
                    if int(pl["is_2p"][li][sorted(ks)].sum()) != int(pl["is_2p"][li].sum()):
                        raise SystemExit(f"REFUSE L{li}: a 2p expert is not in keep")
                    if any(float(gu[e].abs().max()) != 0.0 for e in range(gu.shape[0]) if e not in ks):
                        raise SystemExit(f"REFUSE L{li}: dropped expert not zero")
                    if not torch.isfinite(gu).all() or not torch.isfinite(dn).all():
                        raise SystemExit(f"REFUSE L{li}: non-finite")
                    I = gu.shape[1] // 2
                    for kind, t in (("gate", gu[:, :I]), ("up", gu[:, I:]), ("down", dn)):
                        b = q8_0_bytes(t.contiguous())
                        if len(b) != patched[f"blk.{li}.ffn_{kind}_exps.weight"][1]:
                            raise SystemExit(f"REFUSE L{li} {kind}: size")
                        layer_bytes[f"blk.{li}.ffn_{kind}_exps.weight"] = b
                    l_entry: dict[str, Any] = dict(
                        kept=len(ks),
                        two_plane=int(pl["is_2p"][li].sum()),
                        sidecar=int(((pl["gu_r"][li] > 0) | (pl["dn_r"][li] > 0))[sorted(ks)].sum()),
                        seconds=round(time.time() - tl, 1),
                    )
                    if cb_layer_stats is not None:
                        l_entry["cb8"] = cb_layer_stats
                        cs = cb_layer_stats["all"]
                        print(
                            f"[q8-direct-cb8] L{li:02d} kept={len(ks)} changed={cs['changed_blocks']}/{cs['total_blocks']} "
                            f"mean_rel={cs['mean_rel_scale_err']*100:.3f}% max_rel={cs['max_rel_scale_err']*100:.3f}% "
                            f"sqnr={cs['weight_sqnr_db']:.2f}dB ({time.time() - tl:.1f}s)",
                            flush=True,
                        )
                    else:
                        print(f"[q8-direct-cb8] L{li:02d} kept={len(ks)} ({time.time() - tl:.1f}s)", flush=True)
                    rep["layers"][str(li)] = l_entry
                    del gu, dn
                    while order and order[0][0] in layer_bytes:
                        n, (off, _size) = order.pop(0)
                        copy_to(off)
                        fo.write(layer_bytes.pop(n))
                if order:
                    raise SystemExit(f"REFUSE: unwritten tensors {[o[0] for o in order][:3]}")
                copy_to(data_len)
                if not a.no_keepmask:
                    for li in range(a.layers):
                        fo.write(b"\x00" * (dstart + new_offs[li] - fo.tell()))
                        fo.write(masks[li].tobytes())

        if cb8_active and a.scale_cb8_fit and codebooks is not None:
            cb_sha256 = hashlib.sha256(np.ascontiguousarray(codebooks, dtype="<f2").tobytes()).hexdigest()
            rep["cb8_codebook_sha256"] = cb_sha256
            if a.save_codebook is not None:
                a.save_codebook.parent.mkdir(parents=True, exist_ok=True)
                if a.save_codebook.suffix == ".npy":
                    np.save(a.save_codebook, codebooks)
                else:
                    np.savez(a.save_codebook, codebooks=codebooks)

        # Full output verification (exact match to plan_q8_direct.py)
        h2 = Hdr(tmp)
        try:
            with open(a.base_q8, "rb") as fi, open(tmp, "rb") as fo:
                for n, v in h.tensors.items():
                    if h2.tensors.get(n) != v:
                        raise SystemExit(f"REFUSE: {n} info changed")
                    if n in patched:
                        continue
                    _dims, _ty, off = v
                    nxt = min([o for _, _, o in h.tensors.values() if o > off], default=data_len)
                    fi.seek(h.data_off + off)
                    fo.seek(h2.data_off + off)
                    left = nxt - off
                    while left > 0:
                        k = min(left, 1 << 26)
                        if fi.read(k) != fo.read(k):
                            raise SystemExit(f"REFUSE: {n} bytes differ from the base")
                        left -= k
                if not a.no_keepmask:
                    for li in range(a.layers):
                        dims, ty, off = h2.tensors[f"blk.{li}.exp_probs_b.bias"]
                        fo.seek(h2.data_off + off)
                        if (
                            dims != (n_exp,)
                            or ty != F32
                            or not np.array_equal(np.frombuffer(fo.read(4 * n_exp), "<f4"), masks[li])
                        ):
                            raise SystemExit(f"REFUSE: mask {li} read-back")
        finally:
            h2.close()

        tmp.rename(a.out)
        rep.update(
            kept_per_layer={str(k): v for k, v in kept_n.items()},
            kept_total=sum(kept_n.values()),
            seconds=round(time.time() - t0, 1),
        )
        if cb8_active:
            rep["cb8_summary"] = {
                "all": global_acc.summary(include_p99=True),
                "p1_1p": global_acc_1p.summary(include_p99=False),
                "p2_2p": global_acc_2p.summary(include_p99=False),
            }
            cs = rep["cb8_summary"]["all"]
            print(
                f"[q8-direct-cb8] CB8 TOTAL: changed={cs['changed_blocks']}/{cs['total_blocks']} "
                f"({cs['changed_frac']*100:.2f}%), active_changed={cs['changed_active_blocks']}/{cs['active_blocks']}, "
                f"mean_rel={cs['mean_rel_scale_err']*100:.4f}%, p99_rel={cs['p99_rel_scale_err']*100:.4f}%, "
                f"max_rel={cs['max_rel_scale_err']*100:.4f}%, weight_sqnr={cs['weight_sqnr_db']:.2f} dB",
                flush=True,
            )
        rep_path = a.out.with_suffix(".report.json")
        rep_path.write_text(json.dumps(rep, indent=1) + "\n")
        print(f"[q8-direct-cb8] DONE {a.out} kept {sum(kept_n.values())} in {time.time() - t0:.1f}s", flush=True)
        return rep
    finally:
        h.close()


# ---------------------------------------------------------------- Synthetic CPU self-test
def _write_synthetic_gguf(
    path: Path, n_layers: int, n_exp: int, n_used: int, d_model: int, d_ff: int, rng: np.random.Generator
) -> None:
    """Create a tiny valid GGUF v3 file with non-expert tensors + Q8_0 routed expert tensors."""
    align = 32

    def _pstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs: list[bytes] = []
    # general.architecture = "qwen4exp" (type 8)
    kvs.append(_pstr("general.architecture") + struct.pack("<I", 8) + _pstr("qwen4exp"))
    # general.alignment = 32 (type 4 = u32)
    kvs.append(_pstr("general.alignment") + struct.pack("<II", 4, align))
    # qwen4exp.expert_count (u32)
    kvs.append(_pstr("qwen4exp.expert_count") + struct.pack("<II", 4, n_exp))
    # qwen4exp.expert_used_count (u32)
    kvs.append(_pstr("qwen4exp.expert_used_count") + struct.pack("<II", 4, n_used))

    tensor_specs: list[tuple[str, tuple[int, ...], int, bytes]] = []
    # Non-expert sentinel tensors (must stay 100% untouched!)
    emb = rng.standard_normal((16, d_model)).astype("<f4").tobytes()
    tensor_specs.append(("token_embd.weight", (d_model, 16), F32, emb))
    for li in range(n_layers):
        attn = q8_0_bytes(torch.from_numpy(rng.normal(0.0, 0.05, (d_model, d_model)).astype(np.float32)))
        tensor_specs.append((f"blk.{li}.attn_q.weight", (d_model, d_model), Q8_0, attn))
        for kind, rows, cols in (("gate", d_ff, d_model), ("up", d_ff, d_model), ("down", d_model, d_ff)):
            w = torch.from_numpy(rng.normal(0.0, 0.04, (n_exp, rows, cols)).astype(np.float32))
            tensor_specs.append((f"blk.{li}.ffn_{kind}_exps.weight", (cols, rows, n_exp), Q8_0, q8_0_bytes(w)))
    # Trailing non-expert tensor (checks post-expert copy verbatim)
    out_norm = rng.standard_normal(d_model).astype("<f4").tobytes()
    tensor_specs.append(("output_norm.weight", (d_model,), F32, out_norm))

    infos = bytearray()
    cur_rel = 0
    rel_offs: list[int] = []
    for name, dims, ty, raw in tensor_specs:
        rel_offs.append(cur_rel)
        infos += _pstr(name) + struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<IQ", ty, cur_rel)
        cur_rel += -(-len(raw) // align) * align

    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensor_specs), len(kvs)))
        for kv in kvs:
            f.write(kv)
        f.write(infos)
        f.write(b"\x00" * ((-f.tell()) % align))
        data_start = f.tell()
        for (_, _, _, raw), rel in zip(tensor_specs, rel_offs):
            f.write(b"\x00" * (data_start + rel - f.tell()))
            f.write(raw)


_SYNTH_ASSEMBLE_PY = """\
import math
import torch

def apply_h128(x: torch.Tensor) -> torch.Tensor:
    B = 128
    orig = x.shape
    y = x.float().reshape(-1, B).clone()
    h = 1
    while h < B:
        y = y.reshape(-1, B // (2 * h), 2, h)
        a = y[:, :, 0, :].clone()
        b = y[:, :, 1, :]
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, B)
        h <<= 1
    y.mul_(1.0 / math.sqrt(B))
    return y.reshape(orig)

def dequant_plane(packed_2b: torch.Tensor, scales_f16: torch.Tensor) -> torch.Tensor:
    rows, wb = packed_2b.shape
    cols = wb * 4
    p = packed_2b.to(torch.int32)
    parts = [(((p >> s) & 3) - 1).clamp(-1, 1) for s in (0, 2, 4, 6)]
    t = torch.stack(parts, dim=-1).reshape(rows, cols // 128, 128).float()
    return (t * scales_f16.float().unsqueeze(-1)).reshape(rows, cols)

def unpack_binary_pm1(packed: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(8, dtype=torch.int32, device=packed.device)
    bits = (packed.to(torch.int32).unsqueeze(-1) >> shifts) & 1
    return bits.reshape(*packed.shape[:-1], packed.shape[-1] * 8).float() * 2.0 - 1.0

def unpack_int4_sym(packed: torch.Tensor) -> torch.Tensor:
    p = packed.to(torch.int32)
    lo = (p & 15) - 8
    hi = ((p >> 4) & 15) - 8
    return torch.stack([lo, hi], dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2).float()

def assemble_layer_bf16(ck2, r1b, sc, pl, li, device="cpu", out_dtype=torch.bfloat16):
    ld = ck2["layers"][li]
    s1r = r1b["layers"][li]["scales_p1_refit"]
    lsc = sc["layers"][li] if sc is not None else None
    n_exp, d_ff, wb_in = ld["packed_p1"]["gate"].shape
    d_model = wb_in * 4
    gu = torch.zeros((n_exp, 2 * d_ff, d_model), dtype=out_dtype, device=device)
    dn = torch.zeros((n_exp, d_model, d_ff), dtype=out_dtype, device=device)
    kept = [int(x) for x in pl["keep"][li]]
    for e in kept:
        if bool(pl["is_2p"][li, e].item()):
            wg = dequant_plane(ld["packed_p1"]["gate"][e], ld["scales_p1"]["gate"][e]) + dequant_plane(ld["packed_p2"]["gate"][e], ld["scales_p2"]["gate"][e])
            wu = dequant_plane(ld["packed_p1"]["up"][e], ld["scales_p1"]["up"][e]) + dequant_plane(ld["packed_p2"]["up"][e], ld["scales_p2"]["up"][e])
            wd = dequant_plane(ld["packed_p1"]["down"][e], ld["scales_p1"]["down"][e]) + dequant_plane(ld["packed_p2"]["down"][e], ld["scales_p2"]["down"][e])
            gu_rot = torch.cat([wg, wu], dim=0)
            dn_rot = wd
        else:
            wg = dequant_plane(ld["packed_p1"]["gate"][e], s1r["gate"][e])
            wu = dequant_plane(ld["packed_p1"]["up"][e], s1r["up"][e])
            wd = dequant_plane(ld["packed_p1"]["down"][e], s1r["down"][e])
            gu_rot = torch.cat([wg, wu], dim=0)
            dn_rot = wd
            gr = int(pl["gu_r"][li, e].item())
            dr = int(pl["dn_r"][li, e].item())
            if lsc is not None and gr > 0:
                U = unpack_binary_pm1(lsc["gu_U_bits"][e, :, : gr // 8])
                V = unpack_binary_pm1(lsc["gu_V_bits"][e, :, : gr // 8])
                a = lsc["gu_a"][gr][e].float()
                gu_rot = gu_rot + (U * a.unsqueeze(0)) @ V.t()
            if lsc is not None and dr > 0:
                B = unpack_int4_sym(lsc["dn_B_nibs"][e, :, : dr // 2])
                A = unpack_int4_sym(lsc["dn_A_nibs"][e, :dr, :])
                ad = lsc["dn_a"][dr][e].float()
                dn_rot = dn_rot + (B * ad.unsqueeze(0)) @ A
        gu[e] = apply_h128(gu_rot).to(out_dtype)
        dn[e] = apply_h128(dn_rot).to(out_dtype)
    return gu, dn, kept

def assemble_1puncon_layer_bf16(ck1, ck2, sc, pl, li, r1b_ppb=None, device="cpu", out_dtype=torch.bfloat16):
    r1b_eff = r1b_ppb if r1b_ppb is not None else {"layers": {li: {"scales_p1_refit": ck1["layers"][li]["scales_p1"]}}}
    ck2_eff = {"layers": {li: {**ck2["layers"][li], "packed_p1": ck1["layers"][li]["packed_p1"]}}}
    # Use ck2 packed_p1 for 2p experts
    ld2 = ck2["layers"][li]
    ld1 = ck1["layers"][li]
    s1r = r1b_eff["layers"][li]["scales_p1_refit"]
    lsc = sc["layers"][li] if sc is not None else None
    n_exp, d_ff, wb_in = ld1["packed_p1"]["gate"].shape
    d_model = wb_in * 4
    gu = torch.zeros((n_exp, 2 * d_ff, d_model), dtype=out_dtype, device=device)
    dn = torch.zeros((n_exp, d_model, d_ff), dtype=out_dtype, device=device)
    kept = [int(x) for x in pl["keep"][li]]
    for e in kept:
        if bool(pl["is_2p"][li, e].item()):
            wg = dequant_plane(ld2["packed_p1"]["gate"][e], ld2["scales_p1"]["gate"][e]) + dequant_plane(ld2["packed_p2"]["gate"][e], ld2["scales_p2"]["gate"][e])
            wu = dequant_plane(ld2["packed_p1"]["up"][e], ld2["scales_p1"]["up"][e]) + dequant_plane(ld2["packed_p2"]["up"][e], ld2["scales_p2"]["up"][e])
            wd = dequant_plane(ld2["packed_p1"]["down"][e], ld2["scales_p1"]["down"][e]) + dequant_plane(ld2["packed_p2"]["down"][e], ld2["scales_p2"]["down"][e])
            gu_rot = torch.cat([wg, wu], dim=0)
            dn_rot = wd
        else:
            wg = dequant_plane(ld1["packed_p1"]["gate"][e], s1r["gate"][e])
            wu = dequant_plane(ld1["packed_p1"]["up"][e], s1r["up"][e])
            wd = dequant_plane(ld1["packed_p1"]["down"][e], s1r["down"][e])
            gu_rot = torch.cat([wg, wu], dim=0)
            dn_rot = wd
            gr = int(pl["gu_r"][li, e].item())
            dr = int(pl["dn_r"][li, e].item())
            if lsc is not None and gr > 0:
                U = unpack_binary_pm1(lsc["gu_U_bits"][e, :, : gr // 8])
                V = unpack_binary_pm1(lsc["gu_V_bits"][e, :, : gr // 8])
                a = lsc["gu_a"][gr][e].float()
                gu_rot = gu_rot + (U * a.unsqueeze(0)) @ V.t()
            if lsc is not None and dr > 0:
                B = unpack_int4_sym(lsc["dn_B_nibs"][e, :, : dr // 2])
                A = unpack_int4_sym(lsc["dn_A_nibs"][e, :dr, :])
                ad = lsc["dn_a"][dr][e].float()
                dn_rot = dn_rot + (B * ad.unsqueeze(0)) @ A
        gu[e] = apply_h128(gu_rot).to(out_dtype)
        dn[e] = apply_h128(dn_rot).to(out_dtype)
    return gu, dn, kept
"""


def _build_synthetic_pack_from_drop(
    cb8_mod,
    ck2,
    r1b,
    sc,
    pl,
    out_pack: Path,
    n_layers: int,
    n_exp: int,
    d_model: int,
    d_ff: int,
) -> None:
    """Emit an exact FP16 TFVTSPK1 pack from the synthetic drop so we can transcode it with `scale_cb8.py`."""
    index_off = cb8_mod.HEADER_BYTES
    index_bytes = n_layers * n_exp * cb8_mod.INDEX_ENTRY
    rin_off = index_off + index_bytes
    rmid_off = rin_off + 128
    data_off = cb8_mod._align(rmid_off + 128, cb8_mod.ALIGN)

    index = bytearray(index_bytes)
    records: list[bytes] = []
    off = data_off
    kept_total = 0

    for li in range(n_layers):
        ld = ck2["layers"][li]
        s1r = r1b["layers"][li]["scales_p1_refit"]
        lsc = sc["layers"][li]
        kept_set = set(int(x) for x in pl["keep"][li])
        for e in range(n_exp):
            ipos = (li * n_exp + e) * cb8_mod.INDEX_ENTRY
            if e not in kept_set:
                struct.pack_into("<QIIBB6x", index, ipos, 0, 0, 0, cb8_mod.ABSENT_GEAR, cb8_mod.ABSENT_GEAR)
                continue
            kept_total += 1
            if bool(pl["is_2p"][li, e].item()):
                gu_p1 = np.concatenate([ld["packed_p1"]["gate"][e].numpy(), ld["packed_p1"]["up"][e].numpy()], axis=0)
                gu_s1 = np.concatenate([ld["scales_p1"]["gate"][e].numpy(), ld["scales_p1"]["up"][e].numpy()], axis=0)
                gu_p2 = np.concatenate([ld["packed_p2"]["gate"][e].numpy(), ld["packed_p2"]["up"][e].numpy()], axis=0)
                gu_s2 = np.concatenate([ld["scales_p2"]["gate"][e].numpy(), ld["scales_p2"]["up"][e].numpy()], axis=0)
                gu_b1 = cb8_mod.encode_ptq1_blocks_from_2b(gu_p1, gu_s1)
                gu_b2 = cb8_mod.encode_ptq1_blocks_from_2b(gu_p2, gu_s2)
                gu_raw = np.concatenate([gu_b1, gu_b2], axis=1).tobytes()
                dn_b1 = cb8_mod.encode_ptq1_blocks_from_2b(ld["packed_p1"]["down"][e].numpy(), ld["scales_p1"]["down"][e].numpy())
                dn_b2 = cb8_mod.encode_ptq1_blocks_from_2b(ld["packed_p2"]["down"][e].numpy(), ld["scales_p2"]["down"][e].numpy())
                dn_raw = np.concatenate([dn_b1, dn_b2], axis=1).tobytes()
                gear = cb8_mod.GEAR_PTQ2_0
                gu_r, dn_r, sc_raw = 0, 0, b""
            else:
                gu_p1 = np.concatenate([ld["packed_p1"]["gate"][e].numpy(), ld["packed_p1"]["up"][e].numpy()], axis=0)
                gu_s1 = np.concatenate([s1r["gate"][e].numpy(), s1r["up"][e].numpy()], axis=0)
                gu_raw = cb8_mod.encode_ptq1_blocks_from_2b(gu_p1, gu_s1).tobytes()
                dn_raw = cb8_mod.encode_ptq1_blocks_from_2b(ld["packed_p1"]["down"][e].numpy(), s1r["down"][e].numpy()).tobytes()
                gear = cb8_mod.GEAR_PTQ1_0
                gu_r = int(pl["gu_r"][li, e].item())
                dn_r = int(pl["dn_r"][li, e].item())
                sc_b = bytearray()
                if gu_r > 0:
                    sc_b += lsc["gu_U_bits"][e, :, : gu_r // 8].numpy().tobytes()
                    sc_b += lsc["gu_V_bits"][e, :, : gu_r // 8].numpy().tobytes()
                    sc_b += lsc["gu_a"][gu_r][e].view(torch.uint16).numpy().tobytes()
                if dn_r > 0:
                    sc_b += lsc["dn_B_nibs"][e, :, : dn_r // 2].numpy().tobytes()
                    sc_b += lsc["dn_A_nibs"][e, :dn_r, :].numpy().tobytes()
                    sc_b += lsc["dn_a"][dn_r][e].to(torch.float32).numpy().tobytes()
                sc_raw = bytes(sc_b)
            sc_off = (len(gu_raw) + len(dn_raw)) if sc_raw else 0
            struct.pack_into("<QIIBBBBI", index, ipos, off, len(gu_raw), len(dn_raw), gear, gear, gu_r, dn_r, sc_off)
            rec = gu_raw + dn_raw + sc_raw
            pad = cb8_mod._align(len(rec), cb8_mod.ALIGN) - len(rec)
            records.append(rec + b"\0" * pad)
            off += len(rec) + pad

    meta = {
        "n_layers": n_layers,
        "n_experts": n_exp,
        "d_model": d_model,
        "d_ff": d_ff,
        "alignment": cb8_mod.ALIGN,
        "index_off": index_off,
        "index_bytes": index_bytes,
        "data_off": data_off,
        "file_bytes": off,
        "lm9": tuple([0.0] * 9),
        "lm16": tuple([0.0] * 16),
        "rot_in_dim": 128,
        "rot_mid_dim": 128,
        "rot_in_off": rin_off,
        "rot_mid_off": rmid_off,
        "source_sig": hashlib.sha256(b"synth-q8-cb8").digest(),
        "flags": cb8_mod.HAS_ABSENT_FLAG | cb8_mod.HAS_SIDECARS_FLAG,
        "kept_entries": kept_total,
        "scale_cb_off": 0,
        "scale_cb_planes": 0,
    }
    signs_ones = np.ones(128, dtype=np.int8).tobytes()
    with open(out_pack, "wb") as f:
        f.write(cb8_mod.write_pack_header(meta))
        f.write(index)
        f.write(signs_ones)
        f.write(signs_ones)
        f.write(b"\0" * (data_off - f.tell()))
        for r in records:
            f.write(r)


def self_test_synthetic() -> None:
    """Comprehensive CPU synthetic test proving:
    1. Parity: no-codebook and identity-codebook reproduce FP16-scale Q8_0 GGUF bit-for-bit.
    2. Phone-pack exactness: loading codebooks from `.npz` OR directly from `experts_ts_cb8.bin`
       OR `--scale-cb8-fit` produces bit-identical Q8_0 GGUFs matching the phone pack's exact scales.
    3. Isolation: ONLY kept experts' Q8_0 tensors differ between FP16 and CB8 GGUFs; header,
       keep-masks, non-expert tensors, and dropped experts are byte-for-byte identical.
    4. Mismatch counters match `scale_cb8.py transcode-pack` metrics.
    5. `--no-keepmask` + external keepmask append matches single-pass keepmask byte-for-byte.
    6. Both `sinkguard` and `1puncon` drop layouts pass.
    """
    cb8 = _load_scale_cb8_module()
    rng = np.random.default_rng(20261226)
    n_layers, n_exp, n_used, d_model, d_ff = 2, 6, 2, 256, 256

    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        base_q8 = td / "base-Q8_0.gguf"
        _write_synthetic_gguf(base_q8, n_layers, n_exp, n_used, d_model, d_ff, rng)

        # Build synthetic drop with >256 unique FP16 scales per layer (forces genuine lossy CB8 rounding!)
        # Mix of absent (e=0), 2p sink (e=1), 1p+sidecar (e=2,3), 1p bare (e=4,5).
        drop_sg = td / "drop_sg"
        drop_sg.mkdir()
        (drop_sg / "assemble_plan_layer.py").write_text(_SYNTH_ASSEMBLE_PY)

        keep = {0: [1, 2, 3, 4, 5], 1: [0, 1, 2, 4, 5]}
        is_2p = torch.zeros((n_layers, n_exp), dtype=torch.bool)
        is_2p[0, 1] = True
        is_2p[1, 1] = True
        gu_r = torch.zeros((n_layers, n_exp), dtype=torch.int32)
        dn_r = torch.zeros((n_layers, n_exp), dtype=torch.int32)
        gu_r[0, 2] = 64
        dn_r[0, 2] = 16
        gu_r[1, 2] = 64
        dn_r[1, 2] = 16
        pl = {
            "keep": keep,
            "is_2p": is_2p,
            "gu_r": gu_r,
            "dn_r": dn_r,
            "meta": {"name": "synth_sg_cb8"},
        }
        plan_pt = drop_sg / "plan_synth.pt"
        torch.save(pl, plan_pt)

        def _rand_scales(shape, log_mu=-3.5, log_sig=0.65):
            # Log-normal positive FP16 scales matching realistic ternary expert scale spread
            v = np.exp(rng.normal(log_mu, log_sig, shape)).astype("<f2")
            return torch.from_numpy(v.copy())

        ck2_layers = {}
        r1b_layers = {}
        sc_layers = {}
        for li in range(n_layers):
            p1 = {
                "gate": torch.from_numpy(rng.integers(0, 256, (n_exp, d_ff, d_model // 4), dtype=np.uint8)),
                "up": torch.from_numpy(rng.integers(0, 256, (n_exp, d_ff, d_model // 4), dtype=np.uint8)),
                "down": torch.from_numpy(rng.integers(0, 256, (n_exp, d_model, d_ff // 4), dtype=np.uint8)),
            }
            p2 = {
                "gate": torch.from_numpy(rng.integers(0, 256, (n_exp, d_ff, d_model // 4), dtype=np.uint8)),
                "up": torch.from_numpy(rng.integers(0, 256, (n_exp, d_ff, d_model // 4), dtype=np.uint8)),
                "down": torch.from_numpy(rng.integers(0, 256, (n_exp, d_model, d_ff // 4), dtype=np.uint8)),
            }
            s1 = {
                "gate": _rand_scales((n_exp, d_ff, d_model // 128)),
                "up": _rand_scales((n_exp, d_ff, d_model // 128)),
                "down": _rand_scales((n_exp, d_model, d_ff // 128)),
            }
            s2 = {
                "gate": _rand_scales((n_exp, d_ff, d_model // 128), log_mu=-4.5, log_sig=0.60),
                "up": _rand_scales((n_exp, d_ff, d_model // 128), log_mu=-4.5, log_sig=0.60),
                "down": _rand_scales((n_exp, d_model, d_ff // 128), log_mu=-4.5, log_sig=0.60),
            }
            s1r = {
                "gate": _rand_scales((n_exp, d_ff, d_model // 128)),
                "up": _rand_scales((n_exp, d_ff, d_model // 128)),
                "down": _rand_scales((n_exp, d_model, d_ff // 128)),
            }
            ck2_layers[li] = {"packed_p1": p1, "packed_p2": p2, "scales_p1": s1, "scales_p2": s2}
            r1b_layers[li] = {"scales_p1_refit": s1r}
            sc_layers[li] = {
                "gu_U_bits": torch.from_numpy(rng.integers(0, 256, (n_exp, 2 * d_ff, 64 // 8), dtype=np.uint8)),
                "gu_V_bits": torch.from_numpy(rng.integers(0, 256, (n_exp, d_model, 64 // 8), dtype=np.uint8)),
                "gu_a": {64: torch.from_numpy(rng.normal(0.0, 0.01, (n_exp, 64)).astype(np.float32)).to(torch.bfloat16)},
                "dn_B_nibs": torch.from_numpy(rng.integers(0, 256, (n_exp, d_model, 16 // 2), dtype=np.uint8)),
                "dn_A_nibs": torch.from_numpy(rng.integers(0, 256, (n_exp, 16, d_ff // 2), dtype=np.uint8)),
                "dn_a": {16: torch.from_numpy(rng.normal(0.0, 0.005, (n_exp, 16)).astype(np.float32))},
            }
        ck2 = {"layers": ck2_layers}
        r1b = {"layers": r1b_layers}
        sc = {"layers": sc_layers}
        torch.save(ck2, drop_sg / "ckpt_2p_ref.pt")
        torch.save(r1b, drop_sg / "r1b_ref.pt")
        torch.save(sc, drop_sg / "sidecars_nested_40.pt")

        # Emit synthetic FP16 phone pack and transcode it with `scale_cb8.py` -> exact phone CB8 pack + codebook.npz
        fp16_pack = td / "experts_ts_fp16.bin"
        cb8_pack = td / "experts_ts_cb8.bin"
        cb8_npz = td / "cb8_codebook.npz"
        pack_rep_json = td / "pack_cb8_report.json"
        _build_synthetic_pack_from_drop(cb8, ck2, r1b, sc, pl, fp16_pack, n_layers, n_exp, d_model, d_ff)
        pack_sum = cb8.transcode_pack(
            in_pack=fp16_pack,
            out_pack=cb8_pack,
            save_cb_path=cb8_npz,
            report_json=pack_rep_json,
            verify_samples=3,
        )

        # 1. Baseline FP16 Q8 GGUF (no codebook)
        out_fp16 = td / "out_fp16.gguf"
        main([
            "--base-q8", str(base_q8),
            "--out", str(out_fp16),
            "--drop-dir", str(drop_sg),
            "--plan", str(plan_pt),
            "--layers", str(n_layers),
        ])

        # 2. Identity-codebook parity test (synthetic drop with <=256 distinct scales per layer)
        drop_id = td / "drop_id"
        drop_id.mkdir()
        (drop_id / "assemble_plan_layer.py").write_text(_SYNTH_ASSEMBLE_PY)
        id_vals0 = np.linspace(0.005, 0.08, 64, dtype="<f2")
        id_vals1 = np.linspace(0.001, 0.02, 64, dtype="<f2")
        id_cb = np.zeros((n_layers, 2, 256), dtype="<f2")
        for li in range(n_layers):
            id_cb[li, 0, :64] = id_vals0
            id_cb[li, 0, 64:] = id_vals0[-1]
            id_cb[li, 1, :64] = id_vals1
            id_cb[li, 1, 64:] = id_vals1[-1]
        id_cb_path = td / "identity_cb.npy"
        np.save(id_cb_path, id_cb)

        ck2_id = {"layers": {}}
        r1b_id = {"layers": {}}
        for li in range(n_layers):
            ck2_id["layers"][li] = {
                "packed_p1": ck2_layers[li]["packed_p1"],
                "packed_p2": ck2_layers[li]["packed_p2"],
                "scales_p1": {
                    k: torch.from_numpy(id_vals0[rng.integers(0, 64, ck2_layers[li]["scales_p1"][k].shape)].copy())
                    for k in ("gate", "up", "down")
                },
                "scales_p2": {
                    k: torch.from_numpy(id_vals1[rng.integers(0, 64, ck2_layers[li]["scales_p2"][k].shape)].copy())
                    for k in ("gate", "up", "down")
                },
            }
            r1b_id["layers"][li] = {
                "scales_p1_refit": {
                    k: torch.from_numpy(id_vals0[rng.integers(0, 64, r1b_layers[li]["scales_p1_refit"][k].shape)].copy())
                    for k in ("gate", "up", "down")
                }
            }
        torch.save(ck2_id, drop_id / "ckpt_2p_ref.pt")
        torch.save(r1b_id, drop_id / "r1b_ref.pt")
        torch.save(sc, drop_id / "sidecars_nested_40.pt")

        out_id_nocb = td / "out_id_nocb.gguf"
        out_id_cb = td / "out_id_cb.gguf"
        main([
            "--base-q8", str(base_q8), "--out", str(out_id_nocb),
            "--drop-dir", str(drop_id), "--plan", str(plan_pt), "--layers", str(n_layers),
        ])
        rep_id = main([
            "--base-q8", str(base_q8), "--out", str(out_id_cb),
            "--drop-dir", str(drop_id), "--plan", str(plan_pt), "--layers", str(n_layers),
            "--scale-cb8-codebook", str(id_cb_path),
        ])
        assert out_id_nocb.read_bytes() == out_id_cb.read_bytes(), "FAIL: identity codebook did not match FP16 bit-for-bit!"
        assert rep_id["cb8_summary"]["all"]["changed_blocks"] == 0, rep_id["cb8_summary"]["all"]
        assert rep_id["cb8_summary"]["all"]["max_rel_scale_err"] == 0.0
        assert rep_id["cb8_summary"]["all"]["mean_rel_scale_err"] == 0.0

        # 3. Real CB8 rounding via (a) .npz codebook, (b) directly from experts_ts_cb8.bin, (c) deterministic --scale-cb8-fit
        out_cb8_npz = td / "out_cb8_npz.gguf"
        out_cb8_bin = td / "out_cb8_bin.gguf"
        out_cb8_fit = td / "out_cb8_fit.gguf"
        rep_npz = main([
            "--base-q8", str(base_q8), "--out", str(out_cb8_npz),
            "--drop-dir", str(drop_sg), "--plan", str(plan_pt), "--layers", str(n_layers),
            "--scale-cb8-codebook", str(cb8_npz),
        ])
        rep_bin = main([
            "--base-q8", str(base_q8), "--out", str(out_cb8_bin),
            "--drop-dir", str(drop_sg), "--plan", str(plan_pt), "--layers", str(n_layers),
            "--scale-cb8-codebook", str(cb8_pack),
        ])
        rep_fit = main([
            "--base-q8", str(base_q8), "--out", str(out_cb8_fit),
            "--drop-dir", str(drop_sg), "--plan", str(plan_pt), "--layers", str(n_layers),
            "--scale-cb8-fit",
        ])
        b_npz = out_cb8_npz.read_bytes()
        assert b_npz == out_cb8_bin.read_bytes(), "FAIL: .npz vs experts_ts_cb8.bin codebook outputs differ!"
        assert b_npz == out_cb8_fit.read_bytes(), "FAIL: --scale-cb8-fit vs transcode-pack codebook outputs differ!"
        assert rep_npz["cb8_codebook_sha256"] == rep_bin["cb8_codebook_sha256"] == rep_fit["cb8_codebook_sha256"]

        # 4. Verify mismatch counters match `scale_cb8.py transcode-pack` (non-zero, realistic error)
        cs = rep_npz["cb8_summary"]["all"]
        assert cs["changed_blocks"] > 0 and cs["changed_blocks"] <= cs["total_blocks"]
        assert 0.0 < cs["mean_rel_scale_err"] < 0.02
        assert cs["max_rel_scale_err"] >= cs["mean_rel_scale_err"]
        # Compare layer-0 p0 mean_rel against transcode_pack report (tolerance for 2p joint refinement)
        p0_pack_mean = float(pack_sum["layers"][0]["p0"]["stage2_refit"]["mean_rel_scale_err"])
        l0_1p_mean = float(rep_npz["layers"]["0"]["cb8"]["p1_1p"]["mean_rel_scale_err"])
        assert abs(p0_pack_mean - l0_1p_mean) < 0.005, (p0_pack_mean, l0_1p_mean)

        # 5. Strict isolation check: compare out_fp16 vs out_cb8_npz tensor-by-tensor & expert-by-expert!
        h_fp = Hdr(out_fp16)
        h_cb = Hdr(out_cb8_npz)
        try:
            assert h_fp.n_t == h_cb.n_t and h_fp.n_kv == h_cb.n_kv and h_fp.data_off == h_cb.data_off
            assert h_fp.tensors == h_cb.tensors
            fp_all = out_fp16.read_bytes()
            cb_all = out_cb8_npz.read_bytes()
            # Header + metadata + tensor infos must be 100% byte-identical
            assert fp_all[: h_fp.data_off] == cb_all[: h_cb.data_off], "FAIL: GGUF header differs!"
            for name, (dims, ty, off) in h_fp.tensors.items():
                if ty == Q8_0:
                    nbytes = int(np.prod(dims)) // 32 * 34
                else:
                    nbytes = int(np.prod(dims)) * 4
                sl_fp = fp_all[h_fp.data_off + off : h_fp.data_off + off + nbytes]
                sl_cb = cb_all[h_cb.data_off + off : h_cb.data_off + off + nbytes]
                if ".ffn_" in name and name.endswith("_exps.weight"):
                    li = int(name.split(".")[1])
                    exp_sz = nbytes // n_exp
                    kept_set = set(keep[li])
                    n_diff_kept = 0
                    for e in range(n_exp):
                        ef = sl_fp[e * exp_sz : (e + 1) * exp_sz]
                        ec = sl_cb[e * exp_sz : (e + 1) * exp_sz]
                        if e not in kept_set:
                            assert ef == ec and ef == b"\x00" * exp_sz, f"FAIL: dropped expert L{li}.e{e} modified!"
                        else:
                            if ef != ec:
                                n_diff_kept += 1
                    assert n_diff_kept > 0, f"FAIL: no kept experts changed in {name}!"
                else:
                    assert sl_fp == sl_cb, f"FAIL: non-expert tensor {name} differs!"
        finally:
            h_fp.close()
            h_cb.close()

        # 6. Verify --no-keepmask + external keep-mask append == single-pass keep-mask byte-for-byte
        out_nokm = td / "out_cb8_nokm.gguf"
        main([
            "--base-q8", str(base_q8), "--out", str(out_nokm),
            "--drop-dir", str(drop_sg), "--plan", str(plan_pt), "--layers", str(n_layers),
            "--scale-cb8-codebook", str(cb8_npz), "--no-keepmask",
        ])
        h_nk = Hdr(out_nokm)
        try:
            assert "blk.0.exp_probs_b.bias" not in h_nk.tensors
            assert h_nk.n_t == Hdr(base_q8).n_t
            # Append keep-mask exactly as gguf_add_keepmask.py does and verify byte-exact equality to out_cb8_npz
            out_rekm = td / "out_cb8_rekm.gguf"
            dlen = out_nokm.stat().st_size - h_nk.data_off
            brel = -(-dlen // h_nk.align) * h_nk.align
            ninf, noffs, cur = b"", {}, brel
            for li in range(n_layers):
                nm = f"blk.{li}.exp_probs_b.bias".encode()
                ninf += struct.pack("<Q", len(nm)) + nm + struct.pack("<I", 1) + struct.pack("<Q", n_exp) + struct.pack("<IQ", F32, cur)
                noffs[li] = cur
                cur += -(-(4 * n_exp) // h_nk.align) * h_nk.align
            with open(out_nokm, "rb") as fi, open(out_rekm, "wb") as fo:
                fo.write(b"GGUF" + struct.pack("<IQQ", 3, h_nk.n_t + n_layers, h_nk.n_kv))
                fi.seek(24)
                fo.write(fi.read(h_nk.infos_end - 24))
                fo.write(ninf)
                fo.write(b"\x00" * ((-fo.tell()) % h_nk.align))
                ndoff = fo.tell()
                fi.seek(h_nk.data_off)
                fo.write(fi.read())
                for li in range(n_layers):
                    fo.write(b"\x00" * (ndoff + noffs[li] - fo.tell()))
                    m = np.full(n_exp, -1e4, dtype="<f4")
                    m[keep[li]] = 0.0
                    fo.write(m.tobytes())
            assert out_rekm.read_bytes() == b_npz, "FAIL: --no-keepmask + keepmask append != single-pass keepmask!"
        finally:
            h_nk.close()

        # 7. Verify 1puncon drop layout parity & CB8 rounding too
        drop_1p = td / "drop_1p"
        drop_1p.mkdir()
        (drop_1p / "assemble_1puncon_plan_layer.py").write_text(_SYNTH_ASSEMBLE_PY)
        ck1_layers = {
            li: {"packed_p1": ck2_layers[li]["packed_p1"], "scales_p1": r1b_layers[li]["scales_p1_refit"]}
            for li in range(n_layers)
        }
        torch.save({"layers": ck1_layers}, drop_1p / "ckpt_1p_unconstrained.pt")
        torch.save(ck2, drop_1p / "ckpt_2p_sinks_wide.pt")
        torch.save(sc, drop_1p / "sidecars_1puncon_45k.pt")
        out_1p_cb8 = td / "out_1p_cb8.gguf"
        main([
            "--base-q8", str(base_q8), "--out", str(out_1p_cb8),
            "--drop-dir", str(drop_1p), "--plan", str(plan_pt), "--layers", str(n_layers),
            "--scale-cb8-codebook", str(cb8_pack),
        ])
        assert out_1p_cb8.read_bytes() == b_npz, "FAIL: 1puncon drop layout did not match sinkguard layout bit-for-bit!"

        print(
            f"[q8-direct-cb8] SELF-TEST SYNTHETIC PASS: parity=0-bit (no-cb & identity-cb), "
            f"phone-pack=0-bit (.npz == .bin == --scale-cb8-fit == 1puncon), isolation=exact, "
            f"keepmask-2step=0-bit, changed={cs['changed_blocks']}/{cs['total_blocks']} "
            f"(mean_rel={cs['mean_rel_scale_err']*100:.3f}%, max_rel={cs['max_rel_scale_err']*100:.3f}%, "
            f"sqnr={cs['weight_sqnr_db']:.2f} dB)",
            flush=True,
        )


def main(argv: list[str] | None = None) -> dict[str, Any] | None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-q8", type=Path)
    ap.add_argument("--base-bf16", type=Path)
    ap.add_argument("--selftest", action="store_true", help="Compare q8_0_bytes vs llama-quantize on --base-q8 / --base-bf16")
    ap.add_argument("--self-test-synthetic", action="store_true", help="Run full CPU synthetic parity/isolation/counter test")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--drop-dir", type=Path)
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--drop-kind", choices=("auto", "sinkguard", "1puncon"), default="auto")
    ap.add_argument("--r1b-scales", type=Path, help="Optional r1b scales override (layers[li].scales_p1_refit)")
    ap.add_argument("--scale-cb8-codebook", type=Path, help="Exact CB8 codebooks (.npz, .npy, or phone experts_ts_cb8.bin)")
    ap.add_argument("--scale-cb8-fit", action="store_true", help="Deterministically fit CB8 codebooks from the drop checkpoints")
    ap.add_argument("--save-codebook", type=Path, help="Optional path to save fitted codebooks when --scale-cb8-fit is set")
    ap.add_argument("--importance", type=Path, help="Optional expert importance file for --scale-cb8-fit")
    ap.add_argument("--cb8-mode", choices=("log_then_weight_refit", "log_lloyd", "weight_mse"), default="log_then_weight_refit")
    ap.add_argument("--cb8-refit-iters", type=int, default=5)
    ap.add_argument("--cb8-joint-iters", type=int, default=3)
    ap.add_argument("--no-joint-2p", action="store_true", help="Disable 2-plane cross-term gamma assignment")
    ap.add_argument("--no-keepmask", action="store_true", help="Do not embed blk.N.exp_probs_b.bias (run gguf_add_keepmask.py next)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--verify-existing-tmp", action="store_true")
    a = ap.parse_args(argv)

    if a.self_test_synthetic:
        self_test_synthetic()
        return None
    if a.selftest:
        if not a.base_q8 or not a.base_bf16:
            ap.error("--selftest requires --base-q8 and --base-bf16")
        selftest_q8_vs_bf16(a)
        return None
    for flag, val in (("--base-q8", a.base_q8), ("--out", a.out), ("--drop-dir", a.drop_dir), ("--plan", a.plan)):
        if val is None:
            ap.error(f"{flag} is required")
    return build_q8_gguf(a)


if __name__ == "__main__":
    main()
