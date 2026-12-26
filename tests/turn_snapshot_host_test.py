#!/usr/bin/env python3
"""Host unit tests for Job A cross-turn snapshot ring, answer-start detection,
rollback state equivalence, and TFSTATE1 v1/v2 binary wire format with CRC32.
"""
import struct
import zlib

MAX_SNAPSHOTS = 2
STATE_MAGIC = b"TFSTATE1"
STATE_VERSION = 1
STATE_VERSION_SNAP = 2
SNAP_HDR_FMT = "<9IIQ"  # 9x u32 + _pad u32 + data_bytes u64 = 48 bytes
assert struct.calcsize(SNAP_HDR_FMT) == 48


def longest_common_prefix(a, b):
    lim = min(len(a), len(b))
    i = 0
    while i < lim and a[i] == b[i]:
        i += 1
    return i


def find_answer_start_pos(prompt_ids, think_start_id, im_start_id, align_even):
    if not prompt_ids:
        return 0
    target = len(prompt_ids)
    if think_start_id is not None:
        floor = max(0, len(prompt_ids) - 16)
        i = len(prompt_ids)
        while i > floor:
            i -= 1
            tok = prompt_ids[i]
            if im_start_id is not None and tok == im_start_id:
                break
            if tok == think_start_id:
                if i > 0:
                    target = i
                break
    if align_even:
        target &= ~1
    return target


class FakeEngine:
    """Deterministic fake engine with GDN recurrent state, GDN conv, GDN undo,
    PLE tail, hidden state, MTP saved_h, main KV cache, and MTP KV cache.
    Simulates M=2 pair-parity sensitive GDN updates so we verify 0-bit-diff
    between fresh full read and snapshot rollback!
    """

    def __init__(self, has_mtp=True):
        self.has_mtp = has_mtp
        self.reset()

    def reset(self):
        self.pos = 0
        self.mtp_pos = 0
        self.cur_bank = 0
        self.conv_bank = 0
        self.gdn_pending = False
        self.gdn_pending_undo = 0
        self.ple_tail_toks = [99, 99]
        self.stepped_ids = []
        self.gdn_state = bytearray(32)
        self.gdn_conv = bytearray(16)
        self.gdn_undo = bytearray(16)
        self.ple_tail = bytearray(8)
        self.b_h = bytearray(16)  # 2 streams * 8 bytes
        self.mtp_saved_h = bytearray(8)
        self.kv_cache = {}
        self.mtp_kv = {}
        self.snapshots = []  # list of dicts, capped at MAX_SNAPSHOTS
        self.next_seq = 1

    def _mix(self, buf, seed):
        h = zlib.crc32(bytes(buf) + struct.pack("<I", seed)) & 0xFFFFFFFF
        for i in range(len(buf)):
            buf[i] = (buf[i] ^ ((h >> ((i % 4) * 8)) & 0xFF) ^ (seed & 0xFF)) & 0xFF

    def flush_gdn_pending(self):
        if self.gdn_pending or self.gdn_pending_undo > 0:
            for i in range(len(self.gdn_state)):
                self.gdn_state[i] = (self.gdn_state[i] ^ self.gdn_undo[i % len(self.gdn_undo)]) & 0xFF
            self.gdn_pending = False
            self.gdn_pending_undo = 0

    def step_pair(self, tok0, tok1, accept):
        self.flush_gdn_pending()
        # Pair-parity sensitive update: combines (tok0, tok1) together!
        pair_seed = (tok0 * 131 + (tok1 if accept else tok0) * 17 + self.pos) & 0xFFFFFFFF
        self._mix(self.gdn_conv, tok0)
        self._mix(self.gdn_state, pair_seed)
        self._mix(self.ple_tail, tok0)
        self.ple_tail_toks = [self.ple_tail_toks[1], tok0]
        self.kv_cache[self.pos] = (tok0, bytes(self.gdn_state[:4]))
        self.b_h[0:8] = self.gdn_state[0:8]
        self.stepped_ids.append(tok0)
        self.pos += 1
        if accept:
            self.cur_bank ^= 1
            self.conv_bank = self.cur_bank
            self._mix(self.gdn_conv, tok1)
            self._mix(self.gdn_undo, (tok1 * 37 + self.pos) & 0xFFFFFFFF)
            self.gdn_pending = True
            self.gdn_pending_undo = 1
            self._mix(self.ple_tail, tok1)
            self.ple_tail_toks = [self.ple_tail_toks[1], tok1]
            self.kv_cache[self.pos] = (tok1, bytes(self.gdn_state[4:8]))
            self.b_h[8:16] = self.gdn_state[8:16]
            self.stepped_ids.append(tok1)
            self.pos += 1
        return self.logits_digest()

    def mtp_absorb(self, stream_idx, next_tok):
        h_slice = bytes(self.b_h[stream_idx * 8 : (stream_idx + 1) * 8])
        self.mtp_kv[self.mtp_pos] = (h_slice, next_tok)
        self.mtp_pos += 1

    def mtp_absorb_saved(self, next_tok):
        self.mtp_kv[self.mtp_pos] = (bytes(self.mtp_saved_h), next_tok)
        self.mtp_pos += 1

    def capture_snapshot(self, stream_idx):
        assert self.pos > 0 and self.pos == len(self.stepped_ids)
        if self.has_mtp:
            assert self.mtp_pos + 1 == self.pos
        pending = self.gdn_pending or self.gdn_pending_undo > 0
        blob = bytearray()
        blob += self.gdn_conv
        blob += self.gdn_state
        if pending:
            blob += self.gdn_undo
        blob += self.ple_tail
        blob += self.b_h
        if self.has_mtp:
            blob += self.b_h[stream_idx * 8 : (stream_idx + 1) * 8]
        snap = {
            "seq": self.next_seq,
            "pos": self.pos,
            "mtp_pos": self.mtp_pos,
            "cur_bank": self.cur_bank,
            "conv_bank": self.conv_bank,
            "gdn_pending": self.gdn_pending,
            "gdn_pending_undo": self.gdn_pending_undo,
            "ple_tail_toks": list(self.ple_tail_toks),
            "has_mtp": self.has_mtp,
            "blob": bytes(blob),
        }
        self.next_seq += 1
        # Overwrite same pos if present, else append, evicting oldest if > MAX_SNAPSHOTS
        self.snapshots = [s for s in self.snapshots if s["pos"] != self.pos]
        self.snapshots.append(snap)
        if len(self.snapshots) > MAX_SNAPSHOTS:
            self.snapshots.sort(key=lambda s: (s["seq"], s["pos"]))
            self.snapshots = self.snapshots[-MAX_SNAPSHOTS:]

    def try_rollback(self, prompt_ids):
        lcp = longest_common_prefix(prompt_ids, self.stepped_ids[: self.pos])
        if lcp == 0 or len(prompt_ids) <= 1:
            return None
        max_pos = min(lcp, len(prompt_ids) - 1)
        cands = [
            s
            for s in self.snapshots
            if 0 < s["pos"] <= max_pos
            and s["pos"] <= self.pos
            and s["has_mtp"] == self.has_mtp
            and (not self.has_mtp or s["mtp_pos"] + 1 == s["pos"])
        ]
        if not cands:
            return None
        cands.sort(key=lambda s: (s["pos"], s["seq"]))
        snap = cands[-1]
        pending = snap["gdn_pending"] or snap["gdn_pending_undo"] > 0
        off = 0
        blob = snap["blob"]
        self.gdn_conv[:] = blob[off : off + 16]; off += 16
        self.gdn_state[:] = blob[off : off + 32]; off += 32
        if pending:
            self.gdn_undo[:] = blob[off : off + 16]; off += 16
        self.ple_tail[:] = blob[off : off + 8]; off += 8
        self.b_h[:] = blob[off : off + 16]; off += 16
        if self.has_mtp:
            self.mtp_saved_h[:] = blob[off : off + 8]; off += 8
        assert off == len(blob)
        self.pos = snap["pos"]
        self.stepped_ids = self.stepped_ids[: self.pos]
        self.mtp_pos = snap["mtp_pos"]
        self.cur_bank = snap["cur_bank"]
        self.conv_bank = snap["conv_bank"]
        self.gdn_pending = snap["gdn_pending"]
        self.gdn_pending_undo = snap["gdn_pending_undo"]
        self.ple_tail_toks = list(snap["ple_tail_toks"])
        # Invalidate snapshots strictly beyond rollback pos
        self.snapshots = [s for s in self.snapshots if s["pos"] <= self.pos]
        return self.pos

    def prefill_segment(self, ids, seg_start, seg_end):
        i = seg_start
        last_stream = 0
        while i < seg_end:
            if i + 1 < seg_end:
                self.step_pair(ids[i], ids[i + 1], True)
                if self.has_mtp:
                    self.mtp_absorb(0, ids[i + 1])
                    if i + 2 < seg_end:
                        self.mtp_absorb(1, ids[i + 2])
                last_stream = 1
                i += 2
            else:
                self.step_pair(ids[i], ids[i], False)
                last_stream = 0
                i += 1
        return last_stream

    def run_turn(self, ids, cross_turn, think_id, im_start_id, gen_tokens):
        prefill_start = 0
        if cross_turn:
            rb = self.try_rollback(ids)
            if rb is not None:
                prefill_start = rb
                if self.has_mtp:
                    self.mtp_absorb_saved(ids[prefill_start])
            else:
                self.reset()
        else:
            self.reset()

        snap_target = find_answer_start_pos(ids, think_id, im_start_id, self.has_mtp) if cross_turn else 0
        if cross_turn and prefill_start < snap_target < len(ids):
            s1 = self.prefill_segment(ids, prefill_start, snap_target)
            self.capture_snapshot(s1)
            if self.has_mtp:
                self.mtp_absorb(s1, ids[snap_target])
            last_stream = self.prefill_segment(ids, snap_target, len(ids))
        else:
            last_stream = self.prefill_segment(ids, prefill_start, len(ids))
            if cross_turn and snap_target == len(ids) and snap_target > prefill_start:
                self.capture_snapshot(last_stream)

        prompt_logits = self.logits_digest()
        # Simulate generation (advancing pos/mtp_pos and mutating KV[pos..] and GDN/conv)
        if gen_tokens:
            if self.has_mtp:
                self.mtp_absorb(last_stream, gen_tokens[0])
            self.prefill_segment(gen_tokens, 0, len(gen_tokens))
        return prefill_start, prompt_logits

    def logits_digest(self):
        # Depends on ALL live state: GDN (flushed), conv, PLE, KV[0..pos], MTP KV[0..mtp_pos], b_h!
        st = bytearray(self.gdn_state)
        if self.gdn_pending or self.gdn_pending_undo > 0:
            for i in range(len(st)):
                st[i] = (st[i] ^ self.gdn_undo[i % len(self.gdn_undo)]) & 0xFF
        h = zlib.crc32(bytes(st) + bytes(self.gdn_conv) + bytes(self.ple_tail) + bytes(self.b_h))
        h = zlib.crc32(struct.pack("<4I", self.pos, self.mtp_pos, self.ple_tail_toks[0], self.ple_tail_toks[1]), h)
        for p in range(self.pos):
            tok, kv = self.kv_cache[p]
            h = zlib.crc32(struct.pack("<I", tok) + kv, h)
        for mp in range(self.mtp_pos):
            hs, nt = self.mtp_kv[mp]
            h = zlib.crc32(hs + struct.pack("<I", nt), h)
        return h & 0xFFFFFFFF

    def serialize_state(self):
        """Serializes TFSTATE1 v1 (0 snaps) or v2 (1..2 snaps) with CRC32."""
        snaps = sorted(self.snapshots, key=lambda s: (s["seq"], s["pos"]))
        ver = STATE_VERSION_SNAP if snaps else STATE_VERSION
        payload = bytearray()
        payload += struct.pack(f"<{len(self.stepped_ids)}I", *self.stepped_ids)
        payload += self.gdn_conv + self.gdn_state
        if self.gdn_pending or self.gdn_pending_undo > 0:
            payload += self.gdn_undo
        payload += self.ple_tail + self.b_h + self.mtp_saved_h
        for p in range(self.pos):
            tok, kv = self.kv_cache[p]
            payload += struct.pack("<I", tok) + kv
        for mp in range(self.mtp_pos):
            hs, nt = self.mtp_kv[mp]
            payload += hs + struct.pack("<I", nt)
        for s in snaps:
            shdr = struct.pack(
                SNAP_HDR_FMT,
                s["pos"], s["mtp_pos"], s["cur_bank"], s["conv_bank"],
                int(s["gdn_pending"]), s["gdn_pending_undo"],
                s["ple_tail_toks"][0], s["ple_tail_toks"][1],
                int(s["has_mtp"]), 0, len(s["blob"]),
            )
            payload += shdr + s["blob"]
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        hdr = struct.pack(
            "<8sIIQQQ12I",
            STATE_MAGIC, ver, 88, 0xCAFE, 0xBEEF, len(payload),
            self.pos, len(self.stepped_ids), self.mtp_pos, self.cur_bank,
            self.conv_bank, int(self.gdn_pending), self.gdn_pending_undo,
            self.ple_tail_toks[0], self.ple_tail_toks[1], int(self.has_mtp),
            crc, len(snaps),
        )
        return bytes(hdr) + bytes(payload)

    def deserialize_state(self, raw):
        hdr = struct.unpack("<8sIIQQQ12I", raw[:88])
        magic, ver, hbytes, sig, shape, plen = hdr[0:6]
        pos, slen, mpos, cbank, convb, gp, gpu, pt0, pt1, hmtp, crc, scount = hdr[6:]
        assert magic == STATE_MAGIC and hbytes == 88
        assert ver in (STATE_VERSION, STATE_VERSION_SNAP)
        if ver == STATE_VERSION:
            assert scount == 0
        else:
            assert scount <= MAX_SNAPSHOTS
        payload = raw[88:]
        assert len(payload) == plen
        assert (zlib.crc32(payload) & 0xFFFFFFFF) == crc
        self.reset()
        off = 0
        self.stepped_ids = list(struct.unpack(f"<{slen}I", payload[off : off + 4 * slen])); off += 4 * slen
        self.gdn_conv[:] = payload[off : off + 16]; off += 16
        self.gdn_state[:] = payload[off : off + 32]; off += 32
        if gp or gpu:
            self.gdn_undo[:] = payload[off : off + 16]; off += 16
        self.ple_tail[:] = payload[off : off + 8]; off += 8
        self.b_h[:] = payload[off : off + 16]; off += 16
        self.mtp_saved_h[:] = payload[off : off + 8]; off += 8
        for p in range(pos):
            (tok,) = struct.unpack("<I", payload[off : off + 4]); off += 4
            kv = payload[off : off + 4]; off += 4
            self.kv_cache[p] = (tok, kv)
        for mp in range(mpos):
            hs = payload[off : off + 8]; off += 8
            (nt,) = struct.unpack("<I", payload[off : off + 4]); off += 4
            self.mtp_kv[mp] = (hs, nt)
        self.pos = pos
        self.mtp_pos = mpos
        self.cur_bank = cbank
        self.conv_bank = convb
        self.gdn_pending = bool(gp)
        self.gdn_pending_undo = gpu
        self.ple_tail_toks = [pt0, pt1]
        for _ in range(scount):
            sh = struct.unpack(SNAP_HDR_FMT, payload[off : off + 48]); off += 48
            blob = payload[off : off + sh[10]]; off += sh[10]
            self.snapshots.append({
                "seq": self.next_seq,
                "pos": sh[0], "mtp_pos": sh[1], "cur_bank": sh[2], "conv_bank": sh[3],
                "gdn_pending": bool(sh[4]), "gdn_pending_undo": sh[5],
                "ple_tail_toks": [sh[6], sh[7]], "has_mtp": bool(sh[8]),
                "blob": bytes(blob),
            })
            self.next_seq += 1
        assert off == len(payload)


def run_tests():
    IM_START, THINK, END_THINK = 151644, 151667, 151668

    # Test both EVEN and ODD prefix lengths before <think>, with both thinking OFF and HIGH!
    for prefix_len in (12, 13, 20, 21):
        base_prefix = [100 + i for i in range(prefix_len - 3)] + [IM_START, 77091, 198]
        for mode, opener in (("off", [THINK, 271, END_THINK, 271]), ("high", [THINK, 198])):
            t1_prompt = base_prefix + opener
            t1_gen = [500, 501, 502, END_THINK, 600, 601, 602]
            # Turn 2 strips <think>...</think> and appends new user turn + opener!
            t2_prompt = base_prefix + [600, 601, 602, IM_START, 872, 198, 700, 701, IM_START, 77091, 198] + opener
            t3_prompt = (
                base_prefix
                + [600, 601, 602, IM_START, 872, 198, 700, 701, IM_START, 77091, 198, 800, 801]
                + [IM_START, 872, 198, 900, 901, IM_START, 77091, 198]
                + opener
            )

            # Reference: fresh full read of Turn 2 and Turn 3
            ref = FakeEngine(has_mtp=True)
            _, ref_t2_logits = ref.run_turn(t2_prompt, False, THINK, IM_START, [])
            _, ref_t3_logits = ref.run_turn(t3_prompt, False, THINK, IM_START, [])

            # Cross-turn reuse: Turn 1 -> Turn 2 -> Turn 3
            eng = FakeEngine(has_mtp=True)
            reused1, _ = eng.run_turn(t1_prompt, True, THINK, IM_START, t1_gen)
            assert reused1 == 0
            assert len(eng.snapshots) == 1
            saved_bytes = eng.serialize_state()

            reused2, on_t2_logits = eng.run_turn(t2_prompt, True, THINK, IM_START, [800, 801])
            assert reused2 == (prefix_len & ~1), f"expected {prefix_len & ~1}, got {reused2}"
            assert on_t2_logits == ref_t2_logits, f"T2 mismatch for len={prefix_len} mode={mode}"
            assert len(eng.snapshots) == 2

            reused3, on_t3_logits = eng.run_turn(t3_prompt, True, THINK, IM_START, [950])
            assert reused3 > reused2
            assert on_t3_logits == ref_t3_logits, f"T3 mismatch for len={prefix_len} mode={mode}"
            assert len(eng.snapshots) == 2  # capped at MAX_SNAPSHOTS

            # Reopen test: deserialize saved Turn 1 state into a fresh engine and run Turn 2!
            reopened = FakeEngine(has_mtp=True)
            reopened.deserialize_state(saved_bytes)
            assert len(reopened.snapshots) == 1
            reused_reopen, reopen_t2_logits = reopened.run_turn(t2_prompt, True, THINK, IM_START, [])
            assert reused_reopen == (prefix_len & ~1)
            assert reopen_t2_logits == ref_t2_logits, f"Reopen T2 mismatch for len={prefix_len} mode={mode}"

            # Branch/regenerate test: rolling back to Turn 1's snapshot after Turn 2 invalidates Turn 2's snapshot
            eng2 = FakeEngine(has_mtp=True)
            eng2.run_turn(t1_prompt, True, THINK, IM_START, t1_gen)
            eng2.run_turn(t2_prompt, True, THINK, IM_START, [800, 801])
            assert len(eng2.snapshots) == 2
            # Alternate Turn 2 branching off Turn 1's answer start
            t2_alt = base_prefix + [600, 601, 602, IM_START, 872, 198, 777, 778, IM_START, 77091, 198] + opener
            ref_alt = FakeEngine(has_mtp=True)
            _, ref_alt_logits = ref_alt.run_turn(t2_alt, False, THINK, IM_START, [])
            reused_alt, on_alt_logits = eng2.run_turn(t2_alt, True, THINK, IM_START, [])
            assert reused_alt == (prefix_len & ~1)
            assert on_alt_logits == ref_alt_logits

    # Verify v1 (no snapshots) format stays version=1, snap_count=0, and CRC corruption fails
    v1_eng = FakeEngine(has_mtp=True)
    v1_eng.run_turn([1, 2, 3, 4, 5, 6], False, THINK, IM_START, [])
    v1_raw = v1_eng.serialize_state()
    ver = struct.unpack("<I", v1_raw[8:12])[0]
    sc = struct.unpack("<I", v1_raw[84:88])[0]
    assert ver == STATE_VERSION and sc == 0
    bad = bytearray(v1_raw)
    bad[-1] ^= 0xFF
    try:
        FakeEngine(has_mtp=True).deserialize_state(bytes(bad))
        raise AssertionError("corrupt CRC should have failed")
    except AssertionError as exc:
        if "corrupt CRC" in str(exc):
            raise

    print("PASS turn_snapshot_host_test (even/odd prefixes, off/high modes, 3-turn eviction, branch rollback, v1/v2 saveState+reopen, CRC check)")


if __name__ == "__main__":
    run_tests()
