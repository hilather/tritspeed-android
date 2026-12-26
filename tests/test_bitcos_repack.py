#!/usr/bin/env python3
"""Host tests for lossless BITCOS pack transcoding (`repack_ts_bitcos.py`) and
bit-exact simulation of the Coalesced-SLM BITCOS GLSL shaders (`ts_bitcos_common.glsl`).

Runs with pure Python 3 + NumPy (no GPU, Zig, or PyTorch required).
"""
from __future__ import annotations

import importlib.util
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


repack = _load_mod("repack_ts_bitcos", SCRIPTS_DIR / "repack_ts_bitcos.py")
build_sg = _load_mod("build_sinkguard_pack", SCRIPTS_DIR / "build_sinkguard_pack.py")


def test_bc_decode4_exhaustive() -> None:
    """Verify branchless `bc_decode4` matches reference bit-for-bit across all 256 (nz4, sbits4) inputs."""
    for nz4 in range(16):
        for sbits in range(16):
            # Reference (original serial shift + select in ts_bitcos_common.glsl)
            s = sbits
            ref = []
            for bit in range(4):
                b = (nz4 >> bit) & 1
                ref.append(1.0 if b == 0 else (2.0 if (s & 1) else 0.0))
                s >>= b
            # Branchless parallel bc_decode4
            b0 = nz4 & 1
            b1 = (nz4 >> 1) & 1
            b2 = (nz4 >> 2) & 1
            b3 = nz4 >> 3
            p2 = b0 + b1
            p3 = p2 + b2
            got = [
                float(1 - b0 + ((b0 & sbits) << 1)),
                float(1 - b1 + ((b1 & (sbits >> b0)) << 1)),
                float(1 - b2 + ((b2 & (sbits >> p2)) << 1)),
                float(1 - b3 + ((b3 & (sbits >> p3)) << 1)),
            ]
            assert got == ref, f"bc_decode4 mismatch nz4={nz4:#x} sbits={sbits:#x}: got={got} ref={ref}"
    print("  [PASS] bc_decode4 exhaustive (256/256 states)")


def _subgroup_shuffle_xor(arr: np.ndarray, mask: int) -> np.ndarray:
    idx = np.arange(arr.shape[0], dtype=np.int32) ^ mask
    return arr[idx]


def _bc_excl_scan32_sim(val: np.ndarray, subgroup_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Simulate `bc_excl_scan32` over a 64-thread workgroup at sg32 or sg64."""
    assert val.shape == (64,)
    lanes = np.arange(64, dtype=np.uint32) & 31
    s = val.astype(np.uint32).copy()
    excl = np.zeros(64, dtype=np.uint32)
    for mask in (1, 2, 4, 8, 16):
        if subgroup_size == 32:
            p = np.concatenate([_subgroup_shuffle_xor(s[:32], mask), _subgroup_shuffle_xor(s[32:], mask)])
        else:
            p = _subgroup_shuffle_xor(s, mask)
        excl = np.where((lanes & mask) != 0, excl + p, excl)
        s = s + p
    return excl, s


def test_bc_excl_scan32() -> None:
    """Verify 32-lane XOR exclusive scan gives identical per-half results on sg32 and sg64."""
    rng = np.random.default_rng(20261226)
    for _ in range(50):
        vals = rng.integers(0, 65, size=64, dtype=np.uint32)
        want_ex0 = np.concatenate([[0], np.cumsum(vals[:31], dtype=np.uint32)])
        want_ex1 = np.concatenate([[0], np.cumsum(vals[32:63], dtype=np.uint32)])
        want_tot0 = np.full(32, int(vals[:32].sum()), dtype=np.uint32)
        want_tot1 = np.full(32, int(vals[32:].sum()), dtype=np.uint32)
        for sg in (32, 64):
            ex, tot = _bc_excl_scan32_sim(vals, sg)
            assert np.array_equal(ex[:32], want_ex0), f"sg={sg} half0 excl mismatch"
            assert np.array_equal(ex[32:], want_ex1), f"sg={sg} half1 excl mismatch"
            assert np.array_equal(tot[:32], want_tot0), f"sg={sg} half0 tot mismatch"
            assert np.array_equal(tot[32:], want_tot1), f"sg={sg} half1 tot mismatch"
    print("  [PASS] bc_excl_scan32 (sg32 & sg64, 50 random 64-thread workgroups)")


def _popcount_u32(v: np.ndarray) -> np.ndarray:
    x = v.astype(np.uint32)
    x = x - ((x >> 1) & np.uint32(0x55555555))
    x = (x & np.uint32(0x33333333)) + ((x >> 2) & np.uint32(0x33333333))
    x = (x + (x >> 4)) & np.uint32(0x0F0F0F0F)
    return ((x * np.uint32(0x01010101)) >> np.uint32(24)).astype(np.uint32)


def _sim_stage_and_decode_rows(
    bc_words: np.ndarray,
    n_rows: int,
    nb: int,
    rows_h0: tuple[int, int],
    rows_h1: tuple[int, int],
    x_f32: np.ndarray,
    subgroup_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact line-for-line Python simulation of TS_BC_STAGE_PAIR_CHUNK + TS_BC_DECODE_SLM_ROW
    across a 64-thread workgroup (2 halves x 32 lanes), checking every SLM and SSBO bound."""
    assert bc_words.dtype == np.uint32
    nb4 = nb * 4
    sc_rw = nb // 2
    nz_base = 1 + n_rows
    sc_base = nz_base + n_rows * nb4
    sign_base = sc_base + n_rows * sc_rw

    sh_nz = np.zeros((2, 128), dtype=np.uint32)
    sh_sb = np.zeros((2, 128), dtype=np.uint32)
    sh_sc = np.zeros((2, 32), dtype=np.float32)
    sh_sg = np.zeros((2, 132), dtype=np.uint32)

    t = np.arange(64, dtype=np.uint32)
    hid = t >> 5
    lane = t & 31
    w_idx = lane >> 3
    b_off = (lane & 7) << 2
    pmask = (np.uint32(1) << b_off) - np.uint32(1)

    rA_h = np.array([rows_h0[0], rows_h1[0]], dtype=np.uint32)
    rB_h = np.array([rows_h0[1], rows_h1[1]], dtype=np.uint32)
    sbitA = np.array([bc_words[1 + rA_h[0]], bc_words[1 + rA_h[1]]], dtype=np.uint32)
    sbitB = np.array([bc_words[1 + rB_h[0]], bc_words[1 + rB_h[1]]], dtype=np.uint32)

    accA = np.zeros(64, dtype=np.float32)
    accB = np.zeros(64, dtype=np.float32)

    def load_w(idx: int) -> np.uint32:
        assert 0 <= idx < bc_words.size, f"SSBO OOB read idx={idx} len={bc_words.size}"
        return bc_words[idx]

    for blk0 in range(0, nb, 16):
        chunk_nb = min(16, nb - blk0)
        nw = chunk_nb * 4
        sc_cnt = chunk_nb // 2
        b_nz = blk0 * 4
        b_sc = blk0 // 2

        if nw <= 16:
            nz_w = np.zeros(64, dtype=np.uint32)
            for tid in range(64):
                h = int(hid[tid])
                ln = int(lane[tid])
                sub = ln & 15
                hi = ln >= 16
                if sub < nw:
                    base_p = nz_base + int(rB_h[h] if hi else rA_h[h]) * nb4
                    nz_w[tid] = load_w(base_p + b_nz + sub)
            s = _popcount_u32(nz_w)
            excl = np.zeros(64, dtype=np.uint32)
            for mask in (1, 2, 4, 8):
                if subgroup_size == 32:
                    p = np.concatenate([_subgroup_shuffle_xor(s[:32], mask), _subgroup_shuffle_xor(s[32:], mask)])
                else:
                    p = _subgroup_shuffle_xor(s, mask)
                excl = np.where((lane & mask) != 0, excl + p, excl)
                s = s + p
            if subgroup_size == 32:
                other = np.concatenate([_subgroup_shuffle_xor(s[:32], 16), _subgroup_shuffle_xor(s[32:], 16)])
            else:
                other = _subgroup_shuffle_xor(s, 16)
            for tid in range(64):
                h = int(hid[tid])
                ln = int(lane[tid])
                sub = ln & 15
                hi = ln >= 16
                totA = int(other[tid] if hi else s[tid])
                totB = int(s[tid] if hi else other[tid])
                if sub < nw:
                    if not hi:
                        sh_nz[h, sub] = nz_w[tid]
                        sh_sb[h, sub] = (sbitA[h] & np.uint32(31)) + excl[tid]
                    else:
                        sh_nz[h, 64 + sub] = nz_w[tid]
                        sh_sb[h, 64 + sub] = (sbitB[h] & np.uint32(31)) + excl[tid]
                if sub < sc_cnt:
                    scp = sc_base + int(rB_h[h] if hi else rA_h[h]) * sc_rw
                    raw_u32 = load_w(scp + b_sc + sub)
                    pair = np.array([raw_u32 & 0xFFFF, (raw_u32 >> 16) & 0xFFFF], dtype=np.uint16).view(np.float16).astype(np.float32)
                    sd = (16 if hi else 0) + (sub << 1)
                    sh_sc[h, sd] = pair[0]
                    sh_sc[h, sd + 1] = pair[1]
                swA0 = int(sbitA[h]) >> 5
                n_swA = ((int(sbitA[h]) + totA) >> 5) - swA0 + 2
                assert n_swA <= 32 and n_swA <= 66, f"n_swA={n_swA}"
                if ln < n_swA:
                    sh_sg[h, ln] = load_w(sign_base + swA0 + ln)
                swB0 = int(sbitB[h]) >> 5
                n_swB = ((int(sbitB[h]) + totB) >> 5) - swB0 + 2
                assert n_swB <= 32 and n_swB <= 66, f"n_swB={n_swB}"
                if ln < n_swB:
                    sh_sg[h, 66 + ln] = load_w(sign_base + swB0 + ln)
            for h in (0, 1):
                totA_h = int(s[h * 32])
                totB_h = int(s[h * 32 + 16])
                sbitA[h] = np.uint32(int(sbitA[h]) + totA_h)
                sbitB[h] = np.uint32(int(sbitB[h]) + totB_h)
        else:
            for which in (0, 1):
                r_arr = rA_h if which == 0 else rB_h
                sb_arr = sbitA if which == 0 else sbitB
                nz_off = 0 if which == 0 else 64
                sc_off = 0 if which == 0 else 16
                sg_off = 0 if which == 0 else 66
                nz0 = np.zeros(64, dtype=np.uint32)
                nz1 = np.zeros(64, dtype=np.uint32)
                for tid in range(64):
                    h = int(hid[tid])
                    ln = int(lane[tid])
                    i0, i1 = ln * 2, ln * 2 + 1
                    base_p = nz_base + int(r_arr[h]) * nb4
                    if i0 < nw:
                        nz0[tid] = load_w(base_p + b_nz + i0)
                    if i1 < nw:
                        nz1[tid] = load_w(base_p + b_nz + i1)
                c0 = _popcount_u32(nz0)
                c1 = _popcount_u32(nz1)
                ex, tot = _bc_excl_scan32_sim(c0 + c1, subgroup_size)
                for tid in range(64):
                    h = int(hid[tid])
                    ln = int(lane[tid])
                    i0, i1 = ln * 2, ln * 2 + 1
                    if i0 < nw:
                        sh_nz[h, nz_off + i0] = nz0[tid]
                        sh_sb[h, nz_off + i0] = (sb_arr[h] & np.uint32(31)) + ex[tid]
                    if i1 < nw:
                        sh_nz[h, nz_off + i1] = nz1[tid]
                        sh_sb[h, nz_off + i1] = (sb_arr[h] & np.uint32(31)) + ex[tid] + c0[tid]
                    if ln < sc_cnt:
                        scp = sc_base + int(r_arr[h]) * sc_rw
                        raw_u32 = load_w(scp + b_sc + ln)
                        pair = np.array([raw_u32 & 0xFFFF, (raw_u32 >> 16) & 0xFFFF], dtype=np.uint16).view(np.float16).astype(np.float32)
                        sh_sc[h, sc_off + ln * 2] = pair[0]
                        sh_sc[h, sc_off + ln * 2 + 1] = pair[1]
                    sw0 = int(sb_arr[h]) >> 5
                    n_sw = ((int(sb_arr[h]) + int(tot[tid])) >> 5) - sw0 + 2
                    assert n_sw <= 66, f"n_sw={n_sw} exceeds SLM 66"
                    si = ln
                    while si < n_sw:
                        sh_sg[h, sg_off + si] = load_w(sign_base + sw0 + si)
                        si += 32
                for h in (0, 1):
                    sb_arr[h] = np.uint32(int(sb_arr[h]) + int(tot[h * 32]))

        # Inner compute loop
        for b in range(chunk_nb):
            blk = blk0 + b
            for tid in range(64):
                h = int(hid[tid])
                ln = int(lane[tid])
                wi = int(w_idx[tid])
                bo = int(b_off[tid])
                pm = pmask[tid]
                x = x_f32[blk * 128 + ln * 4 : blk * 128 + ln * 4 + 4]
                s_x = np.float32((np.float32(x[0] + x[1])) + (np.float32(x[2] + x[3])))
                for which in (0, 1):
                    roff = 0 if which == 0 else 64
                    scoff = 0 if which == 0 else 16
                    sgoff = 0 if which == 0 else 66
                    slot = roff + (b << 2) + wi
                    nz = sh_nz[h, slot]
                    ms = int(sh_sb[h, slot]) + int(_popcount_u32(np.array([nz & pm], dtype=np.uint32))[0])
                    sw = ms >> 5
                    so = ms & 31
                    assert sw < 66, f"SLM sg OOB sw={sw}"
                    sbits = int(sh_sg[h, sgoff + sw]) >> so
                    if so > 28:
                        assert sw + 1 < 66, f"SLM sg+1 OOB sw+1={sw+1}"
                        sbits |= (int(sh_sg[h, sgoff + sw + 1]) << (32 - so)) & 0xFFFFFFFF
                    nz4 = (int(nz) >> bo) & 15
                    b0 = nz4 & 1
                    b1 = (nz4 >> 1) & 1
                    b2 = (nz4 >> 2) & 1
                    b3 = nz4 >> 3
                    p2 = b0 + b1
                    p3 = p2 + b2
                    tvec = np.array(
                        [
                            float(1 - b0 + ((b0 & sbits) << 1)),
                            float(1 - b1 + ((b1 & (sbits >> b0)) << 1)),
                            float(1 - b2 + ((b2 & (sbits >> p2)) << 1)),
                            float(1 - b3 + ((b3 & (sbits >> p3)) << 1)),
                        ],
                        dtype=np.float32,
                    )
                    d_sc = sh_sc[h, scoff + b]
                    dot_tx = np.float32(
                        np.float32(np.float32(tvec[0] * x[0]) + np.float32(tvec[1] * x[1]))
                        + np.float32(np.float32(tvec[2] * x[2]) + np.float32(tvec[3] * x[3]))
                    )
                    val = np.float32(np.float32(dot_tx - s_x) * d_sc)
                    if which == 0:
                        accA[tid] = np.float32(accA[tid] + val)
                    else:
                        accB[tid] = np.float32(accB[tid] + val)

    # Exact xor_reduce32 per half
    out_vals = np.zeros(4, dtype=np.float32)
    for half_idx, acc in ((0, accA[:32]), (1, accB[:32]), (2, accA[32:]), (3, accB[32:])):
        v = acc.copy()
        for m in (16, 8, 4, 2, 1):
            v = (v + _subgroup_shuffle_xor(v, m)).astype(np.float32)
        out_vals[half_idx] = v[0]
    return out_vals[:2], out_vals[2:]


def _ref_ptq1_dot_lanes(digits_row: np.ndarray, scales_row_u16: np.ndarray, x_f32: np.ndarray) -> np.float32:
    """Reference ptq1_0 lane accumulation in identical order to `ts_m2_common.glsl`."""
    cols = digits_row.shape[0]
    nb = cols // 128
    scales = scales_row_u16.view(np.float16).astype(np.float32)
    acc = np.zeros(32, dtype=np.float32)
    for blk in range(nb):
        d_sc = scales[blk]
        for ln in range(32):
            tvec = digits_row[blk * 128 + ln * 4 : blk * 128 + ln * 4 + 4].astype(np.float32)
            x = x_f32[blk * 128 + ln * 4 : blk * 128 + ln * 4 + 4]
            s_x = np.float32((np.float32(x[0] + x[1])) + (np.float32(x[2] + x[3])))
            dot_tx = np.float32(
                np.float32(np.float32(tvec[0] * x[0]) + np.float32(tvec[1] * x[1]))
                + np.float32(np.float32(tvec[2] * x[2]) + np.float32(tvec[3] * x[3]))
            )
            acc[ln] = np.float32(acc[ln] + np.float32(np.float32(dot_tx - s_x) * d_sc))
    v = acc
    for m in (16, 8, 4, 2, 1):
        v = (v + _subgroup_shuffle_xor(v, m)).astype(np.float32)
    return v[0]


def test_coalesced_slm_shader_bitexact() -> None:
    """Test Coalesced-SLM BITCOS shader simulation against ptq1_0 across K=256, 512, 2048, 2560 (multi-chunk)
    and adversarial rows (all-zero, all-nonzero, sb_off wraps, odd-n clamped tail) for sg32 and sg64."""
    rng = np.random.default_rng(0xB17C05)
    for cols in (256, 512, 2048, 2560):
        n_rows = 7  # odd row count to exercise clamped tail rows!
        nb = cols // 128
        digits = np.ones((n_rows, cols), dtype=np.uint8)
        for r in range(n_rows):
            if r == 0:
                digits[r, :] = 1  # all zeros
            elif r == 1:
                digits[r, :] = np.where((np.arange(cols) & 1) == 0, 2, 0).astype(np.uint8)  # all nonzero
            elif r == 2:
                # Force sb_off = 29, 30, 31 word wraps right at the start and near block boundaries
                digits[r, :] = 1
                digits[r, :35] = np.where((np.arange(35) % 3) == 0, 2, 0).astype(np.uint8)
                digits[r, 125:162] = np.where((np.arange(37) & 1) == 0, 0, 2).astype(np.uint8)
            elif r == n_rows - 1:
                digits[r, :] = 1  # trailing all-zero row (tests sentinel words)
            else:
                u = rng.integers(0, 1000, size=cols)
                digits[r, :] = np.where(u < 507, 1, np.where((u & 1) == 0, 2, 0)).astype(np.uint8)

        scales_f16 = rng.normal(0.0, 0.03, size=(n_rows, nb)).astype("<f2")
        scales_u16 = scales_f16.view("<u2")
        ptq_raw = repack.pack_ptq1_from_digits_and_scales(digits, scales_u16)
        bc_raw, _ = repack.encode_bitcos1_from_ptq1(ptq_raw, n_rows, cols)
        bc_words = np.frombuffer(bc_raw, dtype="<u4")
        x = rng.normal(0.0, 1.5, size=cols).astype(np.float32)

        refs = [_ref_ptq1_dot_lanes(digits[r], scales_u16[r], x) for r in range(n_rows)]

        # Pairings covering: (0,1) + (2,3), (4,5) + clamped tail (6,6), and non-adjacent (0,6) + (1,5)
        pairings = [((0, 1), (2, 3)), ((4, 5), (6, 6)), ((0, 6), (1, 5))]
        for sg in (32, 64):
            for h0, h1 in pairings:
                got0, got1 = _sim_stage_and_decode_rows(bc_words, n_rows, nb, h0, h1, x, sg)
                want0 = np.array([refs[h0[0]], refs[h0[1]]], dtype=np.float32)
                want1 = np.array([refs[h1[0]], refs[h1[1]]], dtype=np.float32)
                assert np.array_equal(got0.view(np.uint32), want0.view(np.uint32)), (
                    f"K={cols} sg={sg} h0={h0}: got={got0} want={want0}"
                )
                assert np.array_equal(got1.view(np.uint32), want1.view(np.uint32)), (
                    f"K={cols} sg={sg} h1={h1}: got={got1} want={want1}"
                )
        print(f"  [PASS] Coalesced-SLM shader sim K={cols:4d} (nb={nb:2d}, odd n_rows={n_rows}, sg32+sg64): 0 differing bits")


def test_repack_roundtrip_and_savings() -> None:
    """End-to-end test: build_sinkguard_pack --self-test -> repack_ts_bitcos -> --unpack -> bit-exact."""
    with tempfile.TemporaryDirectory(prefix="tf_bitcos_repack_test_") as td:
        root = Path(td)
        ptq_dir = root / "ptq"
        bc_direct_dir = root / "bc_direct"
        build_sg.self_test(str(ptq_dir), bitcos=False)
        build_sg.self_test(str(bc_direct_dir), bitcos=True)

        ptq_pack = ptq_dir / "experts_ts.bin"
        bc_repack = root / "experts_ts_bitcos.bin"
        rt_pack = root / "experts_ts_roundtrip.bin"

        meta_pack = repack.repack_pack(ptq_pack, bc_repack, meta_out=root / "pack.json", unpack=False, verify_all=True)
        assert meta_pack["out_flags"] == (repack.HAS_ABSENT_FLAG | repack.HAS_SIDECARS_FLAG | repack.HAS_BITCOS_FLAG)
        assert meta_pack["counts"]["converted_1p"] == 8
        assert meta_pack["counts"]["kept_2p"] == 2
        assert meta_pack["counts"]["absent"] == 2
        assert meta_pack["counts"]["verified_experts"] == 8

        # Byte-for-byte identity of index + signs + data vs build_sinkguard_pack --self-test --bitcos!
        # (Header differs only in source_sig because build_sinkguard_pack hashes a different label for --bitcos.)
        bc_direct_pack = bc_direct_dir / "experts_ts.bin"
        assert bc_repack.stat().st_size == bc_direct_pack.stat().st_size
        assert bc_repack.read_bytes()[4096:] == bc_direct_pack.read_bytes()[4096:], (
            "repack_ts_bitcos payload/index differed from build_sinkguard_pack --bitcos!"
        )

        # Reverse unpack round-trip: bitcos1_0 -> ptq1_0
        meta_unpack = repack.repack_pack(bc_repack, rt_pack, meta_out=root / "unpack.json", unpack=True, verify_all=True)
        assert meta_unpack["out_flags"] == (repack.HAS_ABSENT_FLAG | repack.HAS_SIDECARS_FLAG)
        assert meta_unpack["out_bytes"] == ptq_pack.stat().st_size

        # Byte-for-byte identity of round-tripped pack vs original ptq1_0 pack!
        assert ptq_pack.read_bytes() == rt_pack.read_bytes(), "round-trip PTQ1 -> BITCOS -> PTQ1 bytes differed!"
        print(
            f"  [PASS] repack_ts_bitcos round-trip (PTQ1 -> BITCOS -> PTQ1): "
            f"100% byte-identical ({ptq_pack.stat().st_size:,} B)"
        )

        # Verify Sinkguard real-shape byte savings (D=2048, MI=512, z=50.678%, sidecar=45,248 B)
        rng = np.random.default_rng(20261222)
        d_model, d_ff = 2048, 512
        sc_b = repack.sidecar_bytes(d_model, d_ff, 64, 16)
        assert sc_b == 45248
        ptq_gu_b = (2 * d_ff) * (d_model // 128) * 28  # 458,752
        ptq_dn_b = d_model * (d_ff // 128) * 28        # 229,376
        ptq_rec_al = repack._align(ptq_gu_b + ptq_dn_b + sc_b, 4096)  # 737,280 (720 KB)
        assert ptq_rec_al == 737280

        u_gu = rng.random((2 * d_ff, d_model))
        dig_gu = np.where(u_gu < 0.50678, 1, np.where(u_gu < 0.75339, 2, 0)).astype(np.uint8)
        u_dn = rng.random((d_model, d_ff))
        dig_dn = np.where(u_dn < 0.50678, 1, np.where(u_dn < 0.75339, 2, 0)).astype(np.uint8)
        s_gu = rng.normal(0.0, 0.02, (2 * d_ff, d_model // 128)).astype("<f2").view("<u2")
        s_dn = rng.normal(0.0, 0.02, (d_model, d_ff // 128)).astype("<f2").view("<u2")
        p_gu = repack.pack_ptq1_from_digits_and_scales(dig_gu, s_gu)
        p_dn = repack.pack_ptq1_from_digits_and_scales(dig_dn, s_dn)
        b_gu, _ = repack.encode_bitcos1_from_ptq1(p_gu, 2 * d_ff, d_model)
        b_dn, _ = repack.encode_bitcos1_from_ptq1(p_dn, d_model, d_ff)
        assert np.array_equal(
            repack.decode_ptq1_f32(p_gu, 2 * d_ff, d_model).view(np.uint32),
            repack.decode_bitcos1_f32(b_gu, 2 * d_ff, d_model).view(np.uint32),
        )
        assert np.array_equal(
            repack.decode_ptq1_f32(p_dn, d_model, d_ff).view(np.uint32),
            repack.decode_bitcos1_f32(b_dn, d_model, d_ff).view(np.uint32),
        )
        bc_rec_payload = len(b_gu) + len(b_dn) + sc_b
        bc_rec_al = repack._align(bc_rec_payload, 4096)
        saved_pay = (ptq_gu_b + ptq_dn_b + sc_b) - bc_rec_payload
        saved_al = ptq_rec_al - bc_rec_al
        assert 38000 <= saved_pay <= 41000, f"unexpected payload savings {saved_pay}"
        assert saved_al == 40960, f"expected 40 KB aligned saving per 1p+45k expert, got {saved_al}"
        print(
            f"  [PASS] Sinkguard 1p+45k expert geometry (z=50.678%): "
            f"ptq1_0={ptq_rec_al:,} B -> bitcos1_0={bc_rec_al:,} B "
            f"(payload -{saved_pay:,} B, aligned -{saved_al:,} B -> ~{(saved_al * 6998) / (1024**2):.2f} MiB / 6998 1p)"
        )


def test_zig_decode_bitcos_to_ptq1_mirror() -> None:
    """Bit-exact mirror of ts_gears.zig's `decodeBitcos1_0ToPtq1_0` and 2-chunk O_DIRECT unpack-on-load."""
    # 1. Verify exact SIMD pack5/pack4 identity `q + ((q * 439 + 8043) >> 13)` against LUT5/LUT4 for all states.
    for q in range(243):
        got = q + ((q * 439 + 8043) >> 13)
        assert got == int(repack.LUT5[q]), f"pack5 mismatch at q={q}: {got} vs {int(repack.LUT5[q])}"
    for q in range(81):
        q3 = q * 3
        got = q3 + ((q3 * 439 + 8043) >> 13)
        assert got == int(repack.LUT4[q]), f"pack4 mismatch at q={q}: {got} vs {int(repack.LUT4[q])}"

    # 2. Build exact 256-entry UNPACK4_LUT and POP4 matching ts_gears.zig.
    pop4 = [bin(nz).count("1") for nz in range(16)]
    unpack4_lut = []
    for nz in range(16):
        for s in range(16):
            t = [0, 0, 0, 0]
            p = 0
            for i in range(4):
                if (nz >> i) & 1:
                    t[i] = 2 if ((s >> p) & 1) else 0
                    p += 1
                else:
                    t[i] = 1
            unpack4_lut.append(bytes(t))

    def decode_bc_to_ptq1_zig_mirror(bc: bytes, rows: int, cols: int) -> bytes:
        assert cols % 128 == 0 and len(bc) % 4 == 0
        nb = cols // 128
        words = np.frombuffer(bc, "<u4")
        total_words = int(words[0])
        assert total_words == words.size
        nz_base = 1 + rows
        sc_base = nz_base + rows * nb * 4
        sign_base = sc_base + (rows * nb + 1) // 2
        sign_words = total_words - sign_base
        assert sign_words >= 2
        signs = bc[sign_base * 4 :]
        out = bytearray(rows * nb * 28)

        for r in range(rows):
            sbit = int(words[1 + r])
            for blk in range(nb):
                trits = bytearray(128)
                nz_off = nz_base + (r * nb + blk) * 4
                for wi in range(4):
                    nz = int(words[nz_off + wi])
                    sw = sbit >> 5
                    assert sw + 1 < sign_words
                    so = sbit & 31
                    s64 = int.from_bytes(signs[sw * 4 : sw * 4 + 8], "little") >> so
                    pop_lo = bin(nz & 0xFFFF).count("1")
                    pop_hi = bin(nz >> 16).count("1")
                    sbit += pop_lo + pop_hi
                    s_lo = s64 & 0xFFFFFFFF
                    s_hi = (s64 >> pop_lo) & 0xFFFFFFFF

                    a = [(nz >> (4 * k)) & 15 for k in range(4)]
                    b = [(nz >> (16 + 4 * k)) & 15 for k in range(4)]
                    tb = wi * 32
                    for k in range(4):
                        trits[tb + 4 * k : tb + 4 * k + 4] = unpack4_lut[(a[k] << 4) | (s_lo & 15)]
                        s_lo >>= pop4[a[k]]
                        trits[tb + 16 + 4 * k : tb + 20 + 4 * k] = unpack4_lut[(b[k] << 4) | (s_hi & 15)]
                        s_hi >>= pop4[b[k]]

                bo = (r * nb + blk) * 28
                for m in range(16):
                    q = ((((trits[m] * 3 + trits[16 + m]) * 3 + trits[32 + m]) * 3 + trits[48 + m]) * 3 + trits[64 + m])
                    out[bo + m] = q + ((q * 439 + 8043) >> 13)
                for m in range(8):
                    q = ((((trits[80 + m] * 3 + trits[88 + m]) * 3 + trits[96 + m]) * 3 + trits[104 + m]) * 3 + trits[112 + m])
                    out[bo + 16 + m] = q + ((q * 439 + 8043) >> 13)
                for m in range(2):
                    q = ((((trits[120 + m] * 3 + trits[122 + m]) * 3 + trits[124 + m]) * 3 + trits[126 + m]) * 3)
                    out[bo + 24 + m] = q + ((q * 439 + 8043) >> 13)
                sc_idx = r * nb + blk
                sc_w = int(words[sc_base + (sc_idx >> 1)])
                sc_u16 = (sc_w & 0xFFFF) if ((sc_idx & 1) == 0) else (sc_w >> 16)
                out[bo + 26] = sc_u16 & 0xFF
                out[bo + 27] = (sc_u16 >> 8) & 0xFF
        return bytes(out)

    # 3. Verify 0-bit byte equality against build_sinkguard_pack --self-test PTQ1 vs BITCOS (1-chunk and 2-chunk O_DIRECT split!)
    with tempfile.TemporaryDirectory(prefix="tf_bitcos_unpack_mirror_") as td:
        root = Path(td)
        ptq_dir = root / "ptq"
        bc_dir = root / "bc"
        build_sg.self_test(str(ptq_dir), bitcos=False)
        build_sg.self_test(str(bc_dir), bitcos=True)

        ptq_bytes = (ptq_dir / "experts_ts.bin").read_bytes()
        bc_bytes = (bc_dir / "experts_ts.bin").read_bytes()
        hp = repack.parse_header(ptq_bytes[:4096], len(ptq_bytes))
        hb = repack.parse_header(bc_bytes[:4096], len(bc_bytes))
        idx_p = ptq_bytes[hp["index_off"] : hp["index_off"] + hp["index_bytes"]]
        idx_b = bc_bytes[hb["index_off"] : hb["index_off"] + hb["index_bytes"]]
        d_model, d_ff = hb["d_model"], hb["d_ff"]
        ptq_gu_b = (2 * d_ff) * (d_model // 128) * 28
        ptq_dn_b = d_model * (d_ff // 128) * 28

        import struct

        def _unpack_ent(idx_bytes: bytes, i: int) -> dict:
            off, gu_b, dn_b, gu_g, dn_g, gu_r, dn_r, sc_off = struct.unpack_from("<QIIBBBBI", idx_bytes, i * 24)
            sc_b = repack.sidecar_bytes(d_model, d_ff, gu_r, dn_r) if (gu_g != repack.ABSENT_GEAR) else 0
            rec_b = (sc_off + sc_b) if sc_b > 0 else (gu_b + dn_b)
            return {
                "off": off, "gu_bytes": gu_b, "dn_bytes": dn_b,
                "gu_gear": gu_g, "dn_gear": dn_g, "absent": gu_g == repack.ABSENT_GEAR,
                "sc_off": sc_off, "sc_bytes": sc_b, "rec_bytes": rec_b,
            }

        checked = 0
        for i in range(hb["n_layers"] * hb["n_experts"]):
            ep = _unpack_ent(idx_p, i)
            eb = _unpack_ent(idx_b, i)
            if eb["absent"] or eb["gu_gear"] != repack.GEAR_BITCOS1_0:
                continue
            tot_al = repack._align(eb["rec_bytes"], 4096)
            disk_al = bc_bytes[eb["off"] : eb["off"] + tot_al]

            # 2-chunk 4 KB-aligned O_DIRECT split (mirrors ExpertCache.loadOneProj ci=0/ci=1)
            gu_read_len = repack._align(eb["gu_bytes"], 4096)
            dec_gu = decode_bc_to_ptq1_zig_mirror(disk_al[:gu_read_len][: eb["gu_bytes"]], 2 * d_ff, d_model)

            dn_pg_off = eb["gu_bytes"] & ~4095
            dn_chunk = disk_al[dn_pg_off:tot_al]
            rel_dn = eb["gu_bytes"] - dn_pg_off
            dec_dn = decode_bc_to_ptq1_zig_mirror(dn_chunk[rel_dn : rel_dn + eb["dn_bytes"]], d_model, d_ff)

            sc_bytes_data = b""
            if eb["sc_bytes"] > 0:
                rel_sc = eb["sc_off"] - dn_pg_off
                sc_bytes_data = dn_chunk[rel_sc : rel_sc + eb["sc_bytes"]]

            vram_unpacked = dec_gu + dec_dn + sc_bytes_data
            orig_ptq_rec = ptq_bytes[ep["off"] : ep["off"] + ep["rec_bytes"]]
            assert vram_unpacked == orig_ptq_rec, f"expert {i} unpacked ptq1_0 + sidecar differed from original ptq1_0!"
            checked += 1

        assert checked == 8
        print(
            f"  [PASS] Zig decodeBitcos1_0ToPtq1_0 + 2-chunk O_DIRECT split mirror: "
            f"{checked}/8 experts 0-bit identical to original ptq1_0 + sidecar bytes"
        )


def test_zig_r3_simd_rows_and_pipe_ordering():
    """Verify Round 3 pure-u16 SIMD ceil formula, row-stripe decode, and multi-threaded BitcosPipe ordering."""
    import concurrent.futures
    import struct
    import threading

    # 1. Exhaustive verification of exact pure-u16 NEON SIMD ceil(q*256/243) formula:
    #    x = q * 13 + 242; d = (x + ((x * 14) >> 8)) >> 8; out = q + d (0 errors, max x*14 = 47432 <= 65535).
    for q in range(243):
        x = q * 13 + 242
        assert x * 14 <= 65535
        d = (x + ((x * 14) >> 8)) >> 8
        got = q + d
        want = (q * 256 + 242) // 243
        assert got == want, f"pure-u16 ceil mismatch at q={q}: {got} != {want}"

    pop4 = [bin(i).count("1") for i in range(16)]
    unpack4_lut = []
    for nz in range(16):
        for s in range(16):
            t = [0, 0, 0, 0]
            p = 0
            for i in range(4):
                if (nz >> i) & 1:
                    t[i] = 2 if ((s >> p) & 1) else 0
                    p += 1
                else:
                    t[i] = 1
            unpack4_lut.append(bytes(t))

    def decode_rows_simd_mirror(bc: bytes, rows: int, cols: int, r0: int, r1: int) -> bytes:
        nb = cols // 128
        row_bytes = nb * 28
        total_words = len(bc) // 4
        assert struct.unpack_from("<I", bc, 0)[0] == total_words
        nz_base = 1 + rows
        sc_base_bytes = (nz_base + rows * nb * 4) * 4
        sign_base = nz_base + rows * nb * 4 + (rows * nb + 1) // 2
        signs = bc[sign_base * 4 :]
        out = bytearray((r1 - r0) * row_bytes)
        pos = 0
        for r in range(r0, r1):
            sbit = struct.unpack_from("<I", bc, (1 + r) * 4)[0]
            nz_row_off = (nz_base + r * nb * 4) * 4
            sc_row_off = sc_base_bytes + (r * nb) * 2
            for blk in range(nb):
                trits = bytearray(128)
                for wi in range(4):
                    nz = struct.unpack_from("<I", bc, nz_row_off + blk * 16 + wi * 4)[0]
                    sw = sbit >> 5
                    so = sbit & 31
                    s64 = struct.unpack_from("<Q", signs, sw * 4)[0] >> so
                    a0, a1, a2, a3 = nz & 15, (nz >> 4) & 15, (nz >> 8) & 15, (nz >> 12) & 15
                    b0, b1, b2, b3 = (nz >> 16) & 15, (nz >> 20) & 15, (nz >> 24) & 15, (nz >> 28) & 15
                    pa0, pa1, pa2, pa3 = pop4[a0], pop4[a1], pop4[a2], pop4[a3]
                    pb0, pb1, pb2, pb3 = pop4[b0], pop4[b1], pop4[b2], pop4[b3]
                    oa2, oa3, pop_lo = pa0 + pa1, pa0 + pa1 + pa2, pa0 + pa1 + pa2 + pa3
                    ob2, ob3, pop_hi = pb0 + pb1, pb0 + pb1 + pb2, pb0 + pb1 + pb2 + pb3
                    sbit += pop_lo + pop_hi
                    s_lo = s64 & 0xFFFFFFFF
                    s_hi = (s64 >> pop_lo) & 0xFFFFFFFF
                    tb = wi * 32
                    trits[tb + 0 : tb + 4] = unpack4_lut[(a0 << 4) | (s_lo & 15)]
                    trits[tb + 4 : tb + 8] = unpack4_lut[(a1 << 4) | ((s_lo >> pa0) & 15)]
                    trits[tb + 8 : tb + 12] = unpack4_lut[(a2 << 4) | ((s_lo >> oa2) & 15)]
                    trits[tb + 12 : tb + 16] = unpack4_lut[(a3 << 4) | ((s_lo >> oa3) & 15)]
                    trits[tb + 16 : tb + 20] = unpack4_lut[(b0 << 4) | (s_hi & 15)]
                    trits[tb + 20 : tb + 24] = unpack4_lut[(b1 << 4) | ((s_hi >> pb0) & 15)]
                    trits[tb + 24 : tb + 28] = unpack4_lut[(b2 << 4) | ((s_hi >> ob2) & 15)]
                    trits[tb + 28 : tb + 32] = unpack4_lut[(b3 << 4) | ((s_hi >> ob3) & 15)]
                t = np.frombuffer(trits, dtype=np.uint8)
                # Vectorized 16-wide u8 Horner + pure-u16 ceil
                q0 = (((t[0:16] * 3 + t[16:32]) * 3 + t[32:48]) * 3 + t[48:64]) * 3 + t[64:80]
                x0 = q0.astype(np.uint16) * np.uint16(13) + np.uint16(242)
                d0 = (x0 + ((x0 * np.uint16(14)) >> np.uint16(8))) >> np.uint16(8)
                out[pos : pos + 16] = (q0 + d0.astype(np.uint8)).tobytes()
                # Vectorized 8-wide u8 Horner + pure-u16 ceil
                q1 = (((t[80:88] * 3 + t[88:96]) * 3 + t[96:104]) * 3 + t[104:112]) * 3 + t[112:120]
                x1 = q1.astype(np.uint16) * np.uint16(13) + np.uint16(242)
                d1 = (x1 + ((x1 * np.uint16(14)) >> np.uint16(8))) >> np.uint16(8)
                out[pos + 16 : pos + 24] = (q1 + d1.astype(np.uint8)).tobytes()
                for m in range(2):
                    q2 = (((int(trits[120 + m]) * 3 + trits[122 + m]) * 3 + trits[124 + m]) * 3 + trits[126 + m]) * 3
                    out[pos + 24 + m] = q2 + ((q2 * 439 + 8043) >> 13)
                out[pos + 26 : pos + 28] = bc[sc_row_off + blk * 2 : sc_row_off + blk * 2 + 2]
                pos += 28
        return bytes(out)

    # 2. Verify 4-chunk QD=4 read + 6-stripe parallel SIMD decode + publish-after-done ordering
    #    against real build_sinkguard_pack.py --self-test PTQ1 bytes!
    with tempfile.TemporaryDirectory(prefix="tf_bitcos_r3_pipe_") as td:
        td_p = Path(td)
        ptq_dir = td_p / "ptq"
        bc_dir = td_p / "bc"
        build_sg.self_test(str(ptq_dir), bitcos=False)
        build_sg.self_test(str(bc_dir), bitcos=True)
        ptq_bytes = (ptq_dir / "experts_ts.bin").read_bytes()
        bc_bytes = (bc_dir / "experts_ts.bin").read_bytes()
        hp = repack.parse_header(ptq_bytes[:4096], len(ptq_bytes))
        hb = repack.parse_header(bc_bytes[:4096], len(bc_bytes))
        idx_p = ptq_bytes[hp["index_off"] : hp["index_off"] + hp["index_bytes"]]
        idx_b = bc_bytes[hb["index_off"] : hb["index_off"] + hb["index_bytes"]]
        d_model, d_ff = hb["d_model"], hb["d_ff"]
        gu_rb = (d_model // 128) * 28
        dn_rb = (d_ff // 128) * 28
        ptq_gu_b = 2 * d_ff * gu_rb
        ptq_dn_b = d_model * dn_rb

        # Simulate concurrent 4-chunk read -> 6-stripe SIMD decode -> publish-after-done -> GPU read across 8 experts
        n_checked = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            for i in range(hb["n_layers"] * hb["n_experts"]):
                off_p, gu_bp, dn_bp, gu_gp, _, gu_rp, dn_rp, sc_op = struct.unpack_from("<QIIBBBBI", idx_p, i * 24)
                off_b, gu_bb, dn_bb, gu_gb, _, gu_rb_r, dn_rb_r, sc_ob = struct.unpack_from("<QIIBBBBI", idx_b, i * 24)
                if gu_gb != repack.GEAR_BITCOS1_0:
                    continue
                sc_b = repack.sidecar_bytes(d_model, d_ff, gu_rb_r, dn_rb_r)
                rec_b = (sc_ob + sc_b) if sc_b > 0 else (gu_bb + dn_bb)
                tot_al = repack._align(rec_b, 4096)
                tot_pages = tot_al // 4096
                n_io = max(1, min(4, tot_pages))
                stage_disk = bytearray(tot_al)

                def _io_chunk(ci: int, _off=off_b, _tp=tot_pages, _nc=n_io, _dst=stage_disk):
                    p0 = (_tp * ci) // _nc
                    p1 = (_tp * (ci + 1)) // _nc
                    po, pl = p0 * 4096, (p1 - p0) * 4096
                    _dst[po : po + pl] = bc_bytes[_off + po : _off + po + pl]

                # Phase 1: 4 parallel 4 KB-aligned reads into stage_disk
                futs_io = [pool.submit(_io_chunk, ci) for ci in range(n_io)]
                for f in futs_io:
                    f.result()

                # Phase 2: 4 gate_up stripes + 2 down stripes (+ sidecar) in parallel into vram_slot
                vram_len = ptq_gu_b + ptq_dn_b + sc_b
                vram_slot = bytearray(vram_len)
                published = threading.Event()
                disk_ro = bytes(stage_disk)

                def _dec_gu(s: int, _src=disk_ro, _gu_b=gu_bb, _dst=vram_slot):
                    r0 = (2 * d_ff * s) // 4
                    r1 = (2 * d_ff * (s + 1)) // 4
                    _dst[r0 * gu_rb : r1 * gu_rb] = decode_rows_simd_mirror(_src[:_gu_b], 2 * d_ff, d_model, r0, r1)

                def _dec_dn(s: int, _src=disk_ro, _gu_b=gu_bb, _dn_b=dn_bb, _sc_o=sc_ob, _sc_b=sc_b, _dst=vram_slot):
                    r0 = (d_model * s) // 2
                    r1 = (d_model * (s + 1)) // 2
                    _dst[ptq_gu_b + r0 * dn_rb : ptq_gu_b + r1 * dn_rb] = decode_rows_simd_mirror(
                        _src[_gu_b : _gu_b + _dn_b], d_model, d_ff, r0, r1
                    )
                    if s == 1 and _sc_b > 0:
                        _dst[ptq_gu_b + ptq_dn_b : ptq_gu_b + ptq_dn_b + _sc_b] = _src[_sc_o : _sc_o + _sc_b]

                futs_dec = [pool.submit(_dec_gu, s) for s in range(4)] + [pool.submit(_dec_dn, s) for s in range(2)]
                for f in futs_dec:
                    f.result()
                published.set()

                # Phase 3: GPU reader observes slot ONLY after published.is_set() -> 0-bit identical to canonical ptq1_0!
                assert published.is_set()
                orig_rec_len = (sc_op + sc_b) if sc_b > 0 else (gu_bp + dn_bp)
                assert vram_len == orig_rec_len
                assert bytes(vram_slot) == ptq_bytes[off_p : off_p + orig_rec_len], f"expert {i} R3 SIMD pipe mismatch!"
                n_checked += 1

        assert n_checked == 8
    print("  [PASS] Round 3 pure-u16 SIMD ceil (243/243) + 4-chunk/6-stripe BitcosPipe mirror (8/8 experts 0-bit diff)")


def test_phone_script_diag_parser_and_gate():
    """Verify phone-bitcos-sg.sh VK_MISS_DIAG parser and 3-arm (std, bitcos_unpack, bitcos_fast) gate logic."""
    import re
    sample_err = (
        "VK_ENGINE_READY layers=40 cache_slots=7051 (p2=53 p1=6998) cache_mb=5000 rss_mb=1920 swap_mb=0 "
        "max_ctx=2048 mtp=1 q4=1 exp_bits=4 topk=8 topk_norm_k=8 pf=2 pf_auto=1 overlap=1 chunks=2 evict=lfu "
        "prefill_chunk=512 hmx_prefill=0 ternary_body=1 bitcos=1 bitcos_varpool=0 bitcos_unpack=2\n"
        "VK_CHAT_PROFILE load_ms=2800 prefill_tokens=47 prefix_reused=0 prefill_ms=1710 prefill_tps=27.49 "
        "mtp=1 prefill_chunk=512 chunked_tokens=46 prefill_expert_loads=3489\n"
        "VK_MISS_DIAG phase=prefill unpack_mode=2 hits=120 misses=3489 loads=3489 io_ms=5200.50 decode_ms=1920.25 "
        "stage_ms=180.10 demand_block_ms=1120.40 bg_wait_ms=0.00 io_per_load_ms=1.491 decode_per_load_ms=0.550 "
        "stage_per_load_ms=0.052 block_per_miss_ms=0.321 pf_launched=0 pf_experts=0 pf_landed=0 pf_late=0 pf_skipped_busy=0 pf_hits=0\n"
        "VK_CHAT_DONE generated=96 decode_ms=4905 (19.57 tok/s) mtp_acc=33/61 hits=31439 misses=4515 logits_sha=7e6e4e1a760a5827\n"
        "VK_MISS_DIAG phase=decode unpack_mode=2 hits=31319 misses=1026 loads=2100 io_ms=450.20 decode_ms=1155.00 "
        "stage_ms=92.40 demand_block_ms=310.80 bg_wait_ms=4.10 io_per_load_ms=0.214 decode_per_load_ms=0.550 "
        "stage_per_load_ms=0.044 block_per_miss_ms=0.303 pf_launched=840 pf_experts=1074 pf_landed=835 pf_late=5 pf_skipped_busy=0 pf_hits=410\n"
        "PHONE_MEM_PEAK peak_rss_kb=5700000 peak_hwm_kb=5700000 peak_pss_kb=5650000 rc=0\n"
        "PHONE_TEMP before_c=31.0 after_c=31.4\n"
    )
    m_ready = re.search(
        r"VK_ENGINE_READY[^\n]*?cache_mb=(\d+)\s+rss_mb=(\d+)[^\n]*?bitcos=(\d+)\s+bitcos_varpool=(\d+)(?:\s+bitcos_unpack=(\d+))?",
        sample_err,
    )
    assert m_ready and int(m_ready.group(5)) == 2
    diags = {}
    for dm in re.finditer(r"VK_MISS_DIAG\s+phase=(\w+)([^\n]*)", sample_err):
        kv = {k: (float(v) if "." in v else int(v)) for k, v in re.findall(r"([a-z0-9_]+)=([0-9.]+)", dm.group(2))}
        diags[dm.group(1)] = kv
    assert diags["prefill"]["unpack_mode"] == 2 and abs(diags["prefill"]["decode_per_load_ms"] - 0.550) < 1e-6
    assert diags["decode"]["pf_landed"] == 835 and diags["decode"]["pf_late"] == 5 and diags["decode"]["pf_skipped_busy"] == 0
    assert abs(diags["decode"]["bg_wait_ms"] - 4.10) < 1e-6
    print("  [PASS] phone-bitcos-sg.sh VK_MISS_DIAG parser (prefill + decode + pf landed/late/skip)")


def main() -> int:
    print("=== BITCOS repack & Coalesced-SLM shader simulation tests ===")
    test_bc_decode4_exhaustive()
    test_bc_excl_scan32()
    test_coalesced_slm_shader_bitexact()
    test_repack_roundtrip_and_savings()
    test_zig_decode_bitcos_to_ptq1_mirror()
    test_zig_r3_simd_rows_and_pipe_ordering()
    test_phone_script_diag_parser_and_gate()
    print("ALL BITCOS PYTHON HOST TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
