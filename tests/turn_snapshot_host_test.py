#!/usr/bin/env python3
"""Host unit tests for Job A cross-turn think-opener snapshot ring, exact suffix reuse
when thinking is off, bit-exact rollback equivalence, TFSTATE1 v1/v2 binary wire format
with CRC32, and EngineSetup.promptBudget + ChatContext.fit document retention.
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


def find_think_opener_pos(prompt_ids, think_start_id, think_end_id, im_start_id, align_even):
    """Exact mirror of turn_snapshot.zig findThinkOpenerPos."""
    if think_start_id is None or len(prompt_ids) <= 1:
        return None
    floor = max(0, len(prompt_ids) - 16)
    i = len(prompt_ids)
    while i > floor:
        i -= 1
        tok = prompt_ids[i]
        if im_start_id is not None and tok == im_start_id:
            return None
        if think_end_id is not None and tok == think_end_id:
            return None
        if tok == think_start_id:
            if i == 0:
                return None
            target = (i & ~1) if align_even else i
            return target if target > 0 else None
    return None


def prompt_budget(reply_tokens, window_ctx=4096):
    """Exact mirror of EngineSetup.promptBudget: always max(256, win - max(256, reply) - 64)."""
    win = window_ctx if window_ctx in (4096, 8192, 16384, 32768) else 4096
    return max(256, win - max(256, reply_tokens) - 64)


def estimate_msg_tokens(msg):
    s = msg.get("content", "")
    narrow = sum(1 for ch in s if ord(ch) < 0x0250 or (0x2000 <= ord(ch) < 0x2E80))
    wide = len(s) - narrow
    return 8 + (narrow + 2) // 3 + wide


def chat_context_fit(history, budget):
    """Exact mirror of ChatContext.fit."""
    if sum(estimate_msg_tokens(m) for m in history) <= budget:
        return history
    has_sys = bool(history) and history[0].get("role") == "system"
    first = 1 if has_sys else 0
    used = estimate_msg_tokens(history[0]) if has_sys else 0
    start = len(history)
    run = 0
    for i in range(len(history) - 1, first - 1, -1):
        run += estimate_msg_tokens(history[i])
        if history[i].get("role") == "user":
            if used + run > budget and start < len(history):
                break
            used += run
            run = 0
            start = i
    out = [history[0]] if has_sys else []
    out.extend(history[start:])
    return out


class FakeEngine:
    """Deterministic fake engine with GDN recurrent state, GDN conv, GDN undo,
    PLE tail, hidden state, MTP saved_h, main KV cache, and MTP KV cache.
    Simulates M=2 pair-parity sensitive GDN updates so we verify 0-bit-diff
    between fresh full read and exact/snapshot reuse.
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

    def mtp_save_last_streams(self, stream_idx):
        self.mtp_saved_h[:] = self.b_h[stream_idx * 8 : (stream_idx + 1) * 8]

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
        self.snapshots = [s for s in self.snapshots if s["pos"] != self.pos]
        self.snapshots.append(snap)
        if len(self.snapshots) > MAX_SNAPSHOTS:
            self.snapshots.sort(key=lambda s: (s["seq"], s["pos"]))
            self.snapshots = self.snapshots[-MAX_SNAPSHOTS:]
        return self.pos

    def try_rollback(self, prompt_ids):
        if not self.snapshots:
            return None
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

    def run_turn(self, ids, thinking_enabled, cross_turn, think_id, think_end_id, im_start_id, gen_tokens, disable_reuse=False):
        prefill_start = 0
        snapshot_pos = 0
        snapshot_saved = 0
        prev_len = len(self.stepped_ids)

        if (
            not disable_reuse
            and prev_len > 0
            and len(ids) > prev_len
            and self.pos == prev_len
            and ids[:prev_len] == self.stepped_ids[:prev_len]
            and (not self.has_mtp or self.mtp_pos + 1 == prev_len)
        ):
            prefill_start = prev_len
            if self.has_mtp:
                self.mtp_absorb_saved(ids[prefill_start])
        elif not disable_reuse and cross_turn:
            rb = self.try_rollback(ids)
            if rb is not None:
                prefill_start = rb
                snapshot_pos = rb
                if self.has_mtp:
                    self.mtp_absorb_saved(ids[prefill_start])
            else:
                self.reset()
        else:
            self.reset()

        snap_target = 0
        if not disable_reuse and cross_turn and thinking_enabled:
            st = find_think_opener_pos(ids, think_id, think_end_id, im_start_id, self.has_mtp)
            if st is not None and st > prefill_start:
                snap_target = st

        if snap_target > 0:
            s1 = self.prefill_segment(ids, prefill_start, snap_target)
            snapshot_saved = self.capture_snapshot(s1)
            if self.has_mtp:
                self.mtp_absorb(s1, ids[snap_target])
            last_stream = self.prefill_segment(ids, snap_target, len(ids))
        else:
            last_stream = self.prefill_segment(ids, prefill_start, len(ids))

        prompt_logits = self.logits_digest()
        if gen_tokens:
            if self.has_mtp:
                self.mtp_absorb(last_stream, gen_tokens[0])
            gen_stream = self.prefill_segment(gen_tokens, 0, len(gen_tokens))
            if self.has_mtp:
                self.mtp_save_last_streams(gen_stream)
        elif self.has_mtp:
            self.mtp_save_last_streams(last_stream)
        return prefill_start, snapshot_pos, snapshot_saved, prompt_logits

    def logits_digest(self):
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
            assert sh[2] <= 1 and sh[3] < (5 if self.has_mtp else 2)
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
    IM_START, IM_END, THINK, END_THINK = 151644, 151645, 151667, 151668
    ASST, USER, NL, NL2 = 77091, 872, 198, 271

    # 1. find_think_opener_pos edge cases
    assert find_think_opener_pos([10, 20, 30, IM_START, ASST, NL, THINK, NL], THINK, END_THINK, IM_START, True) == 6
    assert find_think_opener_pos([10, 20, 30, 40, IM_START, ASST, NL, THINK, NL], THINK, END_THINK, IM_START, True) == 6
    assert find_think_opener_pos([10, 20, 30, 40, IM_START, ASST, NL, THINK, NL], THINK, END_THINK, IM_START, False) == 7
    assert find_think_opener_pos([10, 20, 30, IM_START, ASST, NL, THINK], THINK, END_THINK, IM_START, True) == 6
    # Closed empty think block (thinking OFF) -> None
    assert find_think_opener_pos([10, 20, 30, IM_START, ASST, NL, THINK, NL2, END_THINK, NL2], THINK, END_THINK, IM_START, True) is None
    # User-authored <think> before <|im_start|>assistant\n -> None
    assert find_think_opener_pos([IM_START, USER, NL, THINK, 42, IM_START, ASST, NL], THINK, END_THINK, IM_START, True) is None
    # Raw prompt or pos 0/1 -> None
    assert find_think_opener_pos([1, 2, 3, 4, 5], THINK, END_THINK, IM_START, True) is None
    assert find_think_opener_pos([THINK, NL], THINK, END_THINK, IM_START, True) is None
    assert find_think_opener_pos([10, THINK, NL], THINK, END_THINK, IM_START, True) is None

    # 2. Effort high (thinking ON): 3 turns, EVEN & ODD prefixes, bit-exact vs fresh full read + reopen + branch rollback
    for prefix_len in (12, 13, 20, 21):
        base_prefix = [100 + i for i in range(prefix_len - 3)] + [IM_START, ASST, NL]
        t1_prompt = base_prefix + [THINK, NL]
        t1_gen = [500, 501, 502, END_THINK, NL, 600, 601, 602]
        t2_prompt = base_prefix + [600, 601, 602, IM_END, NL, IM_START, USER, NL, 700, 701, IM_END, NL, IM_START, ASST, NL, THINK, NL]
        t2_gen = [510, 511, END_THINK, NL, 800, 801]
        t3_prompt = (
            t2_prompt[:-2]
            + [800, 801, IM_END, NL, IM_START, USER, NL, 900, 901, IM_END, NL, IM_START, ASST, NL, THINK, NL]
        )

        ref = FakeEngine(has_mtp=True)
        _, _, _, ref_t2_logits = ref.run_turn(t2_prompt, True, False, THINK, END_THINK, IM_START, [], disable_reuse=True)
        _, _, _, ref_t3_logits = ref.run_turn(t3_prompt, True, False, THINK, END_THINK, IM_START, [], disable_reuse=True)

        eng = FakeEngine(has_mtp=True)
        reused1, spos1, saved1, _ = eng.run_turn(t1_prompt, True, True, THINK, END_THINK, IM_START, t1_gen)
        assert reused1 == 0 and spos1 == 0 and saved1 == (prefix_len & ~1)
        assert len(eng.snapshots) == 1
        saved_v2 = eng.serialize_state()
        assert struct.unpack("<I", saved_v2[8:12])[0] == STATE_VERSION_SNAP
        assert struct.unpack("<I", saved_v2[84:88])[0] == 1

        reused2, spos2, saved2, on_t2_logits = eng.run_turn(t2_prompt, True, True, THINK, END_THINK, IM_START, t2_gen)
        assert reused2 > 0 and reused2 == (prefix_len & ~1) and spos2 == reused2
        assert saved2 > spos2 and len(eng.snapshots) == 2
        assert on_t2_logits == ref_t2_logits, f"T2 mismatch for len={prefix_len}"

        reused3, spos3, saved3, on_t3_logits = eng.run_turn(t3_prompt, True, True, THINK, END_THINK, IM_START, [950])
        assert reused3 > reused2 and spos3 == reused3
        assert saved3 > spos3 and len(eng.snapshots) == MAX_SNAPSHOTS
        assert on_t3_logits == ref_t3_logits, f"T3 mismatch for len={prefix_len}"

        # Reopen v2 state from Turn 1 -> Turn 2
        reopened = FakeEngine(has_mtp=True)
        reopened.deserialize_state(saved_v2)
        assert len(reopened.snapshots) == 1
        reused_ro, spos_ro, _, ro_t2_logits = reopened.run_turn(t2_prompt, True, True, THINK, END_THINK, IM_START, [])
        assert reused_ro == (prefix_len & ~1) and spos_ro == reused_ro
        assert ro_t2_logits == ref_t2_logits

        # Thinking ON (Turn 1) -> Thinking OFF (Turn 2): rolls back to Turn 1 snapshot, captures NO new snapshot
        sw = FakeEngine(has_mtp=True)
        sw.run_turn(t1_prompt, True, True, THINK, END_THINK, IM_START, t1_gen)
        t2_off = t2_prompt[:-2] + [THINK, NL2, END_THINK, NL2]
        _, _, _, ref_sw_logits = ref.run_turn(t2_off, False, False, THINK, END_THINK, IM_START, [], disable_reuse=True)
        sw_reused, sw_spos, sw_saved, sw_logits = sw.run_turn(t2_off, False, True, THINK, END_THINK, IM_START, [810, 811])
        assert sw_reused == (prefix_len & ~1) and sw_spos == sw_reused and sw_saved == 0
        assert sw_logits == ref_sw_logits

        # Branch rollback: rolling back to Turn 1's snapshot after Turn 2 invalidates Turn 2's snapshot
        eng2 = FakeEngine(has_mtp=True)
        eng2.run_turn(t1_prompt, True, True, THINK, END_THINK, IM_START, t1_gen)
        eng2.run_turn(t2_prompt, True, True, THINK, END_THINK, IM_START, t2_gen)
        assert len(eng2.snapshots) == 2
        t2_alt = base_prefix + [600, 601, 602, IM_END, NL, IM_START, USER, NL, 777, 778, IM_END, NL, IM_START, ASST, NL, THINK, NL]
        _, _, _, ref_alt_logits = ref.run_turn(t2_alt, True, False, THINK, END_THINK, IM_START, [], disable_reuse=True)
        reused_alt, spos_alt, _, on_alt_logits = eng2.run_turn(t2_alt, True, True, THINK, END_THINK, IM_START, [])
        assert reused_alt == (prefix_len & ~1) and spos_alt == reused_alt
        assert on_alt_logits == ref_alt_logits

    # 3. Thinking OFF: 3 turns reuse full prefix via exact suffix reuse with ZERO snapshots and TFSTATE1 v1!
    t1_off = [10, 20, 30, 40, 50, IM_START, ASST, NL, THINK, NL2, END_THINK, NL2]
    a1_off = [600, 601]
    t2_off = t1_off + a1_off + [IM_END, NL, IM_START, USER, NL, 700, 701, IM_END, NL, IM_START, ASST, NL, THINK, NL2, END_THINK, NL2]
    a2_off = [800, 801]
    t3_off = t2_off + a2_off + [IM_END, NL, IM_START, USER, NL, 900, 901, IM_END, NL, IM_START, ASST, NL, THINK, NL2, END_THINK, NL2]

    ref = FakeEngine(has_mtp=True)
    _, _, _, ref_off_t2 = ref.run_turn(t2_off, False, False, THINK, END_THINK, IM_START, [], disable_reuse=True)
    _, _, _, ref_off_t3 = ref.run_turn(t3_off, False, False, THINK, END_THINK, IM_START, [], disable_reuse=True)

    off_eng = FakeEngine(has_mtp=True)
    r1, sp1, sv1, _ = off_eng.run_turn(t1_off, False, True, THINK, END_THINK, IM_START, a1_off)
    assert r1 == 0 and sp1 == 0 and sv1 == 0 and len(off_eng.snapshots) == 0
    v1_raw = off_eng.serialize_state()
    assert struct.unpack("<I", v1_raw[8:12])[0] == STATE_VERSION and struct.unpack("<I", v1_raw[84:88])[0] == 0

    r2, sp2, sv2, l2 = off_eng.run_turn(t2_off, False, True, THINK, END_THINK, IM_START, a2_off)
    assert r2 == len(t1_off) + len(a1_off) and sp2 == 0 and sv2 == 0 and len(off_eng.snapshots) == 0
    assert l2 == ref_off_t2

    r3, sp3, sv3, l3 = off_eng.run_turn(t3_off, False, True, THINK, END_THINK, IM_START, [])
    assert r3 == len(t2_off) + len(a2_off) and sp3 == 0 and sv3 == 0 and len(off_eng.snapshots) == 0
    assert l3 == ref_off_t3

    # Reopen v1 state from Turn 1 (thinking OFF) -> Turn 2 reuses via exact suffix reuse
    ro_off = FakeEngine(has_mtp=True)
    ro_off.deserialize_state(v1_raw)
    assert len(ro_off.snapshots) == 0
    ro_r2, ro_sp2, ro_sv2, ro_l2 = ro_off.run_turn(t2_off, False, True, THINK, END_THINK, IM_START, [])
    assert ro_r2 == len(t1_off) + len(a1_off) and ro_sp2 == 0 and ro_sv2 == 0 and ro_l2 == ref_off_t2

    # 4. Document chat promptBudget & Turn 1 retention on Turn 2
    assert prompt_budget(128, 4096) == 4096 - 256 - 64
    assert prompt_budget(512, 4096) == 4096 - 512 - 64
    assert prompt_budget(768, 4096) == 4096 - 768 - 64
    assert prompt_budget(2048, 4096) == 4096 - 2048 - 64
    assert prompt_budget(768, 8192) == 8192 - 768 - 64
    doc_body = "Section summary: ocean survey station data. " * 150
    doc_chat = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": f"Attached file: survey.txt\n\n<file>\n{doc_body}\n</file>\n\nWhich station?"},
        {"role": "assistant", "content": "Station 127."},
        {"role": "user", "content": "What about seasonal mixing?"},
    ]
    assert estimate_msg_tokens(doc_chat[1]) > 1792
    kept = chat_context_fit(doc_chat, prompt_budget(768, 4096))
    assert len(kept) == 4 and "survey.txt" in kept[1]["content"]

    # 5. CRC corruption check
    bad = bytearray(v1_raw)
    bad[-1] ^= 0xFF
    try:
        FakeEngine(has_mtp=True).deserialize_state(bytes(bad))
        raise AssertionError("corrupt CRC should have failed")
    except AssertionError as exc:
        if "corrupt CRC" in str(exc):
            raise

    print(
        "PASS turn_snapshot_host_test "
        "(think-opener only, effort-high 3-turn prefix_reused>0, thinking-off exact reuse w/ 0 snapshots, "
        "ON->OFF switch, doc promptBudget Turn 1 retention, v1/v2 saveState+reopen, CRC check)"
    )


if __name__ == "__main__":
    run_tests()
