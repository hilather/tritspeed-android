#!/usr/bin/env python3
"""Pre-packed 4-bit body files for the phone engine (TF_VK_Q4_PREPACK).

For a body tensor N of shape [n, k] the file holds:
  N.q4     U8   [n, k/2]   byte j of a row: column 2j in the low nibble, column 2j+1 in the high nibble
  N.scale  BF16 [n, k/64]  per group of 64 consecutive columns of a row
  N.min    BF16 [n, k/64]
The phone computes with min + code * scale (f32). Rows are in the body tensor's own order.

  q4_prepack.py selftest
      Round-trips random tensors through write/read and checks the phone's load-time quantizer model.
  q4_prepack.py check BODY.safetensors PREPACK.safetensors
      For every tensor in PREPACK: how its codes compare with what the phone would derive at load from the
      BODY's BF16 copy (exact groups, and the worst difference in steps), and the dequantized RMS gap.
  q4_prepack.py quantize BODY.safetensors OUT.safetensors NAME [NAME ...]
      Writes the phone's own load-time quantization of the named BF16 tensors (a reference file whose use must
      reproduce the default load exactly).
"""
import json
import struct
import sys

import numpy as np

f32 = np.float32


def bf16_to_f32(u16):
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << 16).view(f32)


def f32_to_bf16(x):
    """Nearest-even rounding, as roundBf16 in vk_engine.zig."""
    b = np.asarray(x, dtype=f32).view(np.uint32).astype(np.uint64)
    nan = (b & 0x7FFFFFFF) > 0x7F800000
    r = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) & 0xFFFF
    r = np.where(nan, (b >> 16) | 0x40, r)
    return r.astype(np.uint16)


def phone_quantize(w_bf16_u16):
    """Model of loadQ4Chunked: [n, k] BF16 bits -> (codes u8 [n, k], scale u16 [n, k/64], min u16 [n, k/64])."""
    n, k = w_bf16_u16.shape
    v = bf16_to_f32(w_bf16_u16).reshape(n, k // 64, 64)
    lo = v.min(-1)
    hi = v.max(-1)
    span = (hi - lo).astype(f32)
    scale = np.where(span > 0, span / f32(15.0), f32(0)).astype(f32)
    sc = f32_to_bf16(scale)
    mn = f32_to_bf16(lo)
    sc_f = bf16_to_f32(sc)
    mn_f = bf16_to_f32(mn)
    with np.errstate(divide="ignore"):
        inv = np.where(sc_f > 0, f32(1.0) / sc_f, f32(0)).astype(f32)
    t = ((v - mn_f[..., None]).astype(f32) * inv[..., None]).astype(f32)
    # @round: half away from zero. Add the 0.5 in f64: in f32, |t| + 0.5 rounds up for |t| just below x.5.
    t = t.astype(np.float64)
    q = np.sign(t) * np.floor(np.abs(t) + 0.5)
    q = np.clip(q, 0, 15).astype(np.uint8)
    return q.reshape(n, k), sc, mn


def pack_nibbles(q):
    return (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)


def unpack_nibbles(p):
    n, h = p.shape
    q = np.empty((n, h * 2), dtype=np.uint8)
    q[:, 0::2] = p & 15
    q[:, 1::2] = p >> 4
    return q


# ---------------------------------------------------------------- minimal safetensors I/O
DT = {"U8": (np.uint8, 1), "BF16": (np.uint16, 2), "F16": (np.float16, 2), "F32": (np.float32, 4)}


class ST:
    def __init__(self, path):
        self.f = open(path, "rb")
        (hl,) = struct.unpack("<Q", self.f.read(8))
        self.h = json.loads(self.f.read(hl))
        self.h.pop("__metadata__", None)
        self.base = 8 + hl

    def get(self, name):
        e = self.h[name]
        dt, sz = DT[e["dtype"]]
        o0, o1 = e["data_offsets"]
        self.f.seek(self.base + o0)
        a = np.frombuffer(self.f.read(o1 - o0), dtype=dt)
        return a.reshape(e["shape"]), e["dtype"]


def write_st(path, tensors):
    """tensors: list of (name, dtype_str, array)."""
    hdr = {}
    off = 0
    for name, dts, a in tensors:
        nb = a.nbytes
        hdr[name] = {"dtype": dts, "shape": list(a.shape), "data_offsets": [off, off + nb]}
        off += nb
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for _, _, a in tensors:
            f.write(np.ascontiguousarray(a).tobytes())


def prepack_entries(name, q, sc, mn):
    return [(name + ".q4", "U8", pack_nibbles(q)), (name + ".scale", "BF16", sc), (name + ".min", "BF16", mn)]


# ---------------------------------------------------------------- commands
def cmd_check(body_path, pp_path):
    body = ST(body_path)
    pp = ST(pp_path)
    names = sorted(n[:-3] for n in pp.h if n.endswith(".q4"))
    worst = 0.0
    for name in names:
        w, dts = body.get(name)
        if dts != "BF16":
            print(f"{name}: body dtype {dts}, need BF16 to compare")
            continue
        q_pp = unpack_nibbles(pp.get(name + ".q4")[0])
        sc_pp, _ = pp.get(name + ".scale")
        mn_pp, _ = pp.get(name + ".min")
        q_ph, sc_ph, mn_ph = phone_quantize(w)
        n, k = w.shape
        g_same = ((q_pp.reshape(n, k // 64, 64) == q_ph.reshape(n, k // 64, 64)).all(-1) & (sc_pp == sc_ph) & (mn_pp == mn_ph))
        deq_pp = bf16_to_f32(mn_pp)[..., None] + q_pp.reshape(n, k // 64, 64).astype(f32) * bf16_to_f32(sc_pp)[..., None]
        wf = bf16_to_f32(w).reshape(n, k // 64, 64)
        step = np.maximum(bf16_to_f32(sc_pp)[..., None], 1e-30)
        d = float((np.abs(deq_pp - wf) / step).max())
        worst = max(worst, d)
        rms = float(np.sqrt(((deq_pp - wf) ** 2).mean()) / max(np.sqrt((wf**2).mean()), 1e-30))
        print(f"{name}: groups equal to the phone's own requant {g_same.mean()*100:.2f}%  "
              f"max |prepack - body| {d:.3f} steps  relative RMS {rms:.2e}")
    print(f"tensors {len(names)}  worst {worst:.3f} steps")


def cmd_quantize(body_path, out_path, names):
    body = ST(body_path)
    ents = []
    for name in names:
        w, dts = body.get(name)
        assert dts == "BF16", (name, dts)
        ents += prepack_entries(name, *phone_quantize(w))
    write_st(out_path, ents)


def cmd_selftest():
    import os
    import tempfile
    rng = np.random.default_rng(7)
    d = tempfile.mkdtemp()
    w = f32_to_bf16(rng.normal(0, 0.02, (48, 256)).astype(f32))
    body = os.path.join(d, "body.safetensors")
    pp = os.path.join(d, "pp.safetensors")
    write_st(body, [("a.weight", "BF16", w)])
    cmd_quantize(body, pp, ["a.weight"])
    st = ST(pp)
    q, sc, mn = phone_quantize(w)
    assert (unpack_nibbles(st.get("a.weight.q4")[0]) == q).all()
    assert (st.get("a.weight.scale")[0] == sc).all() and (st.get("a.weight.min")[0] == mn).all()
    # Pinned values (every group uses codes 0 and 15) come back with the same codes.
    q2 = rng.integers(0, 16, q.shape).astype(np.uint8)
    q2[:, 0::64] = 0
    q2[:, 1::64] = 15
    v = bf16_to_f32(mn).repeat(64, 1) + q2.astype(f32) * bf16_to_f32(sc).repeat(64, 1)
    q3, sc3, mn3 = phone_quantize(f32_to_bf16(v))
    assert (q3 == q2).all() and (sc3 == sc).all() and (mn3 == mn).all()
    # A product just below x.5 rounds down, as Zig's @round does on the f32 product: here min 0,
    # max BF16 0x3C04 and value 0x398D give (v - min) * (1 / scale) = 0.49999997 in f32, code 0.
    # Adding 0.5 in f32 rounds that up to code 1, which is the mistake this guards against.
    g = np.zeros((1, 64), dtype=np.uint16)
    g[0, 1] = 0x3C04
    g[0, 2] = 0x398D
    q5, _, _ = phone_quantize(g)
    assert q5[0, 1] == 15 and q5[0, 2] == 0, q5[0, :3]
    print("selftest ok")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["selftest"]:
        cmd_selftest()
    elif a[:1] == ["check"] and len(a) == 3:
        cmd_check(a[1], a[2])
    elif a[:1] == ["quantize"] and len(a) >= 4:
        cmd_quantize(a[1], a[2], a[3:])
    else:
        print(__doc__)
        sys.exit(2)
