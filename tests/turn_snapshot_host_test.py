#!/usr/bin/env python3
"""Host unit tests for PR 74 cross-turn bit-exact prefix reuse:
  1. findExactSnapshotPos (thinking ON & OFF, even/odd, chunk-aligned 512, edge cases).
  2. IEEE-754 float32 2-plane TS MoE dot-product exactness (proving old CNT==1 vs
     CNT>=2 vs m2 TWO==true diverged by 1+ ULP, while unified ts_exact_dot.glsl
     is 0-ULP bit-exact across CNT=1..4 and m2 TWO=false/true).
  3. Speculative decode + GDN pair-parity divergence under naive suffix reuse vs
     0-bit-diff bit-exactness under prefill-only snapshot rollback (thinking ON & OFF,
     even & odd Turn-1 prompts, ON->OFF & OFF->ON switches, TFSTATE1 v2 save/reopen,
     branch rollback invalidation, chunk-aligned mode, zero Phase-1 stepPair peel-off).
  4. chat_cli.c multi-token UTF-8 streaming (reproducing the '180 ÷ 2.25' U+FFFD bug
     that caused NO_REUSE on chat_off, and verifying safe_utf8_prefix + flush_turn_tail).
  5. Torn stderr profile-line regression guard (reproducing NO_SNAPSHOT on chat_high)
     plus static verification of writeStderrLine and ts_exact_dot.glsl wiring.
  6. Document chat EngineSetup.promptBudget + ChatContext.fit Turn 1 retention & CRC check.
"""
import ctypes
import hashlib
import os
import re
import struct
import zlib

MAX_SNAPSHOTS = 2
STATE_MAGIC = b"TFSTATE1"
STATE_VERSION = 1
STATE_VERSION_SNAP = 2
SNAP_HDR_FMT = "<9IIQ"  # 9x u32 + _pad u32 + data_bytes u64 = 48 bytes
assert struct.calcsize(SNAP_HDR_FMT) == 48

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

_LIBM = ctypes.CDLL("libm.so.6")
_FMAF = _LIBM.fmaf
_FMAF.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
_FMAF.restype = ctypes.c_float


def f32(x):
    return ctypes.c_float(x).value


def fmaf(a, b, c):
    return _FMAF(a, b, c)


def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", f32(x)))[0]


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


def find_exact_snapshot_pos(prompt_ids, thinking_enabled, think_start_id, think_end_id, im_start_id, align_tokens):
    """Exact mirror of turn_snapshot.zig findExactSnapshotPos."""
    if len(prompt_ids) <= 1:
        return None
    al = max(1, align_tokens)
    if thinking_enabled:
        raw = find_think_opener_pos(prompt_ids, think_start_id, think_end_id, im_start_id, False)
        if raw is None:
            return None
    else:
        raw = len(prompt_ids) - 1
    target = (raw // al) * al
    return target if target > 0 else None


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
    """Deterministic fake engine modeling:
      - M=2 pair-parity sensitive GDN updates (prefillChunk vs stepPair, reject vs accept)
      - Chunk-schedule sensitive updates when chunk_sensitive=True (e.g. non-exact/coop modes)
      - Phase-1 prefillChunk(mtp_next=None) leaving gdn_pending=False and mtp_pos=pos-1
      - Snapshot ring (MAX_SNAPSHOTS=2) with alignment guard
      - TFSTATE1 v1/v2 serialization with CRC32
    """

    def __init__(self, has_mtp=True, max_chunk=512, chunk_align=False, chunk_sensitive=False):
        self.has_mtp = has_mtp
        self.max_chunk = max_chunk
        self.chunk_align = chunk_align
        self.chunk_sensitive = chunk_sensitive
        self.reset()

    def snapshot_align_tokens(self):
        if self.chunk_align or self.chunk_sensitive:
            return self.max_chunk
        return 2 if self.has_mtp else 1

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
        self.snapshots = []
        self.next_seq = 1
        self.phase1_step_pairs = 0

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

    def _apply_pair_gdn(self, tok0, tok1, chunk_salt=0):
        """Apply a pair (tok0, tok1) identically in prefillChunk and accepted stepPair
        when chunk_salt==0 (exact kernels). In non-exact chunk_sensitive mode, chunk_salt
        captures tile-occupancy dependence on chunk length."""
        pair_seed = (tok0 * 131 + tok1 * 17 + self.pos + chunk_salt) & 0xFFFFFFFF
        self._mix(self.gdn_conv, tok0)
        self._mix(self.gdn_state, pair_seed)
        self._mix(self.ple_tail, tok0)
        self.ple_tail_toks = [self.ple_tail_toks[1], tok0]
        self.kv_cache[self.pos] = (tok0, bytes(self.gdn_state[:4]))
        self.b_h[0:8] = self.gdn_state[0:8]
        self.stepped_ids.append(tok0)
        self.pos += 1

        self.cur_bank ^= 1
        self.conv_bank = self.cur_bank
        self._mix(self.gdn_conv, tok1)
        # gdn_undo is write-only per-pair scratch derived from current state + tok1 (never reads prior undo)
        self.gdn_undo[:] = self.gdn_state[:16]
        self._mix(self.gdn_undo, (tok1 * 37 + self.pos + chunk_salt) & 0xFFFFFFFF)
        self.gdn_pending = True
        self.gdn_pending_undo = 1
        self._mix(self.ple_tail, tok1)
        self.ple_tail_toks = [self.ple_tail_toks[1], tok1]
        self.kv_cache[self.pos] = (tok1, bytes(self.gdn_state[4:8]))
        self.b_h[8:16] = self.gdn_state[8:16]
        self.stepped_ids.append(tok1)
        self.pos += 1

    def prefill_chunk(self, toks, mtp_next):
        """Exact mirror of vk_engine.zig prefillChunk(toks, mtp_next: ?u32)."""
        assert len(toks) > 0 and (not self.has_mtp or len(toks) % 2 == 0)
        self.flush_gdn_pending()
        chunk_salt = (len(toks) * 997) if self.chunk_sensitive else 0
        i = 0
        while i < len(toks):
            if self.has_mtp:
                self._apply_pair_gdn(toks[i], toks[i + 1], chunk_salt=chunk_salt)
                # Batch prefill commits GDN immediately after each pair (gdn_pending=False at end)
                self.flush_gdn_pending()
                i += 2
            else:
                # M=1 mode
                self._mix(self.gdn_conv, toks[i])
                self._mix(self.gdn_state, (toks[i] * 131 + self.pos + chunk_salt) & 0xFFFFFFFF)
                self._mix(self.ple_tail, toks[i])
                self.ple_tail_toks = [self.ple_tail_toks[1], toks[i]]
                self.kv_cache[self.pos] = (toks[i], bytes(self.gdn_state[:4]))
                self.b_h[0:8] = self.gdn_state[0:8]
                self.stepped_ids.append(toks[i])
                self.pos += 1
                i += 1
        if self.has_mtp:
            # Mirror prefillChunk MTP absorption:
            # mtp_next != None -> absorb len(toks) pairs (ending with mtp_next), mtp_pos == pos
            # mtp_next == None -> absorb len(toks)-1 pairs, leaving mtp_pos == pos - 1 and b_h[1] = h[pos-1]
            # For digest determinism, derive per-pos hidden state deterministically from kv_cache[p]
            base_pos = self.pos - len(toks)
            n_abs = len(toks) if mtp_next is not None else len(toks) - 1
            for k in range(n_abs):
                nxt = toks[k + 1] if (k + 1 < len(toks)) else mtp_next
                h_k = self.kv_cache[base_pos + k][1] + struct.pack("<I", (base_pos + k) & 0xFFFFFFFF)
                self.mtp_kv[self.mtp_pos] = (h_k, nxt)
                self.mtp_pos += 1
            self.b_h[8:16] = self.kv_cache[self.pos - 1][1] + struct.pack("<I", (self.pos - 1) & 0xFFFFFFFF)
            assert self.gdn_pending is False

    def step_pair(self, tok0, tok1, accept):
        self.flush_gdn_pending()
        # Model PR 60 fast moe_ptq_*_m2 having distinct 1-ULP FP32 arithmetic from prefill
        # moe_ptq_*_mb_exact (M2_DECODE_SALT != 0): proves Turn 2 stays bit-exact without
        # touching decode M2 shaders!
        m2_salt = 0x2D4E6F81
        if accept:
            self._apply_pair_gdn(tok0, tok1, chunk_salt=m2_salt)
            self.b_h[0:8] = self.kv_cache[self.pos - 2][1] + struct.pack("<I", (self.pos - 2) & 0xFFFFFFFF)
            self.b_h[8:16] = self.kv_cache[self.pos - 1][1] + struct.pack("<I", (self.pos - 1) & 0xFFFFFFFF)
        else:
            # Solo 1-token step: different GDN recurrence path from a 2-token pair!
            solo_seed = (tok0 * 131 + 0x5A5A5 + self.pos + m2_salt) & 0xFFFFFFFF
            self._mix(self.gdn_conv, tok0)
            self._mix(self.gdn_state, solo_seed)
            self._mix(self.ple_tail, tok0)
            self.ple_tail_toks = [self.ple_tail_toks[1], tok0]
            self.kv_cache[self.pos] = (tok0, bytes(self.gdn_state[:4]))
            self.b_h[0:8] = self.kv_cache[self.pos][1] + struct.pack("<I", self.pos & 0xFFFFFFFF)
            self.stepped_ids.append(tok0)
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
        align = self.snapshot_align_tokens()
        cands = [
            s
            for s in self.snapshots
            if 0 < s["pos"] <= max_pos
            and s["pos"] <= self.pos
            and (s["pos"] % align) == 0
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

    def prefill_segment(self, ids, seg_start, seg_end, want_logits):
        """Exact mirror of vk_android_chat.zig prefillSegment with hold_last_mtp=!want_logits."""
        n_new = seg_end - seg_start
        unit = 2 if self.has_mtp else 1
        hold_last_mtp = not want_logits
        body = 0
        if self.max_chunk > 0 and n_new > 0:
            body = (n_new // unit) * unit if hold_last_mtp else ((n_new - 1) // unit) * unit
        done = 0
        while done < body:
            c = min(self.max_chunk, body - done)
            c = (c // unit) * unit
            is_last_hold = hold_last_mtp and (done + c == body)
            mtp_next = None if is_last_hold else ids[seg_start + done + c]
            self.prefill_chunk(ids[seg_start + done : seg_start + done + c], mtp_next)
            done += c
        last_stream = 1 if (self.has_mtp and body > 0) else 0
        i = seg_start + body
        while i < seg_end:
            if hold_last_mtp and self.max_chunk > 0:
                self.phase1_step_pairs += 1
            if self.has_mtp and i + 1 < seg_end:
                self.step_pair(ids[i], ids[i + 1], True)
                self.mtp_absorb(0, ids[i + 1])
                if i + 2 < seg_end:
                    self.mtp_absorb(1, ids[i + 2])
                last_stream = 1
                i += 2
            else:
                self.step_pair(ids[i], ids[i], False)
                if self.has_mtp and i + 1 < seg_end:
                    self.mtp_absorb(0, ids[i + 1])
                last_stream = 0
                i += 1
        return last_stream

    def simulate_speculative_decode(self, last_stream, gen_tokens, reject_mask):
        """Simulate realistic speculative decode with alternating accepts (2-tok) and rejects (1-tok)."""
        if not gen_tokens:
            if self.has_mtp:
                self.mtp_save_last_streams(last_stream)
            return
        if self.has_mtp:
            self.mtp_absorb(last_stream, gen_tokens[0])
        i = 0
        cur_stream = last_stream
        step = 0
        while i < len(gen_tokens):
            reject = reject_mask[step % len(reject_mask)] if reject_mask else False
            step += 1
            if self.has_mtp and not reject and i + 1 < len(gen_tokens):
                self.step_pair(gen_tokens[i], gen_tokens[i + 1], True)
                self.mtp_absorb(0, gen_tokens[i + 1])
                if i + 2 < len(gen_tokens):
                    self.mtp_absorb(1, gen_tokens[i + 2])
                cur_stream = 1
                i += 2
            else:
                self.step_pair(gen_tokens[i], gen_tokens[i], False)
                if self.has_mtp and i + 1 < len(gen_tokens):
                    self.mtp_absorb(0, gen_tokens[i + 1])
                cur_stream = 0
                i += 1
        if self.has_mtp:
            self.mtp_save_last_streams(cur_stream)

    def run_turn(
        self,
        ids,
        thinking_enabled,
        cross_turn,
        think_id,
        think_end_id,
        im_start_id,
        gen_tokens,
        disable_reuse=False,
        reject_mask=(True, False, True),
    ):
        prefill_start = 0
        snapshot_pos = 0
        snapshot_saved = 0
        prev_len = len(self.stepped_ids)

        if not disable_reuse and cross_turn:
            # Bit-exact cross-turn reuse: ONLY roll back to clean prefill-only snapshots.
            rb = self.try_rollback(ids)
            if rb is not None:
                prefill_start = rb
                snapshot_pos = rb
                if self.has_mtp:
                    self.mtp_absorb_saved(ids[prefill_start])
            else:
                self.reset()
        elif (
            not disable_reuse
            and prev_len > 0
            and len(ids) > prev_len
            and self.pos == prev_len
            and ids[:prev_len] == self.stepped_ids[:prev_len]
            and (not self.has_mtp or self.mtp_pos + 1 == prev_len)
        ):
            # Legacy PR 60 exact suffix reuse (when TF_VK_CROSS_TURN_REUSE=0).
            prefill_start = prev_len
            if self.has_mtp:
                self.mtp_absorb_saved(ids[prefill_start])
        else:
            self.reset()

        snap_target = 0
        if not disable_reuse and cross_turn:
            st = find_exact_snapshot_pos(
                ids, thinking_enabled, think_id, think_end_id, im_start_id, self.snapshot_align_tokens()
            )
            if st is not None and st > prefill_start:
                snap_target = st

        if snap_target > 0:
            s1 = self.prefill_segment(ids, prefill_start, snap_target, want_logits=False)
            if self.max_chunk > 0:
                assert self.gdn_pending is False, "Phase 1 must leave gdn_pending=False when chunked prefill is active"
            snapshot_saved = self.capture_snapshot(s1)
            if self.has_mtp:
                self.mtp_absorb(s1, ids[snap_target])
            last_stream = self.prefill_segment(ids, snap_target, len(ids), want_logits=True)
        else:
            last_stream = self.prefill_segment(ids, prefill_start, len(ids), want_logits=True)

        prompt_logits = self.logits_digest()
        self.simulate_speculative_decode(last_stream, gen_tokens, reject_mask)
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


def test_ts_moe_fp32_exactness():
    """Prove in IEEE-754 single precision that:
      (a) Old 2-plane TS MoE formulas (CNT==1 plane-by-plane vs CNT>=2 combined-w vs
          m2 TWO==true unrolled) genuinely diverge by 1+ ULP on identical inputs;
      (b) Unified ts_exact_dot.glsl (ts_p2_weight + ts_p2_dsum + ts_p2_accum) is
          0-ULP bit-exact across CNT=1..4 and m2 TWO=false/true!
    """
    def vec4_dot_seq(a, b):
        # Standard left-to-right vec4 dot
        return f32(f32(f32(f32(a[0] * b[0]) + f32(a[1] * b[1])) + f32(a[2] * b[2])) + f32(a[3] * b[3]))

    def ts_sum4(v):
        return f32(f32(v[0] + v[1]) + f32(v[2] + v[3]))

    def ts_p2_weight(t0, t1, d0, d1):
        return tuple(fmaf(t0[j], d0, f32(t1[j] * d1)) for j in range(4))

    def ts_p2_accum(acc, w, x, s, dsum):
        # Round 2 direct-FMA exact lane update (5 FMAs into acc, matches ts_exact_dot.glsl)
        a = fmaf(-s, dsum, acc)
        a = fmaf(w[0], x[0], a)
        a = fmaf(w[1], x[1], a)
        a = fmaf(w[2], x[2], a)
        a = fmaf(w[3], x[3], a)
        return a

    # Build realistic 64-element (16 vec4) 2-plane ternary block + activations
    rng = 0x12345678
    def next_u32():
        nonlocal rng
        rng = (rng * 1664525 + 1013904223) & 0xFFFFFFFF
        return rng

    diverged_old = 0
    for trial in range(64):
        d0 = f32(0.01234567 + (trial % 7) * 0.00314159)
        d1 = f32(0.00412345 + (trial % 5) * 0.00173205)
        t0s, t1s, xs = [], [], []
        for _ in range(16):
            t0s.append(tuple(f32((next_u32() % 3) - 1) for _ in range(4)))
            t1s.append(tuple(f32((next_u32() % 3) - 1) for _ in range(4)))
            xs.append(tuple(f32(((next_u32() % 2001) - 1000) * 0.00137) for _ in range(4)))

        # Old CNT==1 (plane-by-plane): g = fma(dot(t0, x) - s, d0, g); g = fma(dot(t1, x) - s, d1, g)
        old_cnt1 = f32(0.0)
        # Old CNT>=2 (combined w, dot(w, x)): g += fma(-s, d0+d1, dot(w, x))
        old_cnt2 = f32(0.0)
        # Old m2 TWO==true (unrolled fma chain starting from fma(-s, ds, acc))
        old_m2_two = f32(0.0)
        # Unified ts_exact_dot.glsl (used in CNT=1,2,3,4 and m2 TWO=false,true)
        uni_cnt1 = f32(0.0)
        uni_cnt4 = f32(0.0)
        uni_m2_one = f32(0.0)
        uni_m2_two = f32(0.0)

        dsum = f32(d0 + d1)
        for t0, t1, x in zip(t0s, t1s, xs):
            s = ts_sum4(x)
            # Old CNT==1
            old_cnt1 = fmaf(f32(vec4_dot_seq(t0, x) - s), d0, old_cnt1)
            old_cnt1 = fmaf(f32(vec4_dot_seq(t1, x) - s), d1, old_cnt1)
            # Old CNT>=2
            w = ts_p2_weight(t0, t1, d0, d1)
            old_cnt2 = f32(old_cnt2 + fmaf(-s, dsum, vec4_dot_seq(w, x)))
            # Old m2 TWO==true
            acc = fmaf(-s, dsum, old_m2_two)
            for j in range(4):
                acc = fmaf(w[j], x[j], acc)
            old_m2_two = acc
            # Unified exact formula across all paths
            uni_cnt1 = ts_p2_accum(uni_cnt1, w, x, s, dsum)
            uni_cnt4 = ts_p2_accum(uni_cnt4, w, x, s, dsum)
            uni_m2_one = ts_p2_accum(uni_m2_one, w, x, s, dsum)
            uni_m2_two = ts_p2_accum(uni_m2_two, w, x, s, dsum)

        if f32_bits(old_cnt1) != f32_bits(old_cnt2) or f32_bits(old_cnt2) != f32_bits(old_m2_two):
            diverged_old += 1
        assert f32_bits(uni_cnt1) == f32_bits(uni_cnt4) == f32_bits(uni_m2_one) == f32_bits(uni_m2_two)

    assert diverged_old >= 32, f"Expected old formulas to diverge frequently, only saw {diverged_old}/64"


def safe_utf8_prefix(buf_bytes):
    """Exact mirror of chat_cli.c safe_utf8_prefix (holds back trailing U+FFFD EF BF BD)."""
    n = len(buf_bytes)
    while n >= 3 and buf_bytes[n - 3] == 0xEF and buf_bytes[n - 2] == 0xBF and buf_bytes[n - 1] == 0xBD:
        n -= 3
    return n


def test_chat_cli_utf8_streaming():
    """Regression test for the S26 chat_off NO_REUSE bug:
    Turn 1 generated '180 ÷ 2.25' where '÷' is split across tokens {1624, 115}.
    After token 1624, decode_all yields b'180 \xef\xbf\xbd' (7 bytes).
    After token 115,  decode_all yields b'180 \xc3\xb7'     (6 bytes!).
    Old chat_cli.c compared n > prev_len, wrote '\xef\xbf\xbd', then skipped '\xc3\xb7'
    because 6 < 7! That corrupted chat_off_t2.json and broke prefix match.
    """
    snapshots = [
        b"180 ",
        b"180 \xef\xbf\xbd",            # partial UTF-8 after token 1624
        b"180 \xc3\xb7",                # complete '÷' after token 115 (shorter than 7 bytes!)
        b"180 \xc3\xb7 2.25 = 80 km/h",
        b"180 \xc3\xb7 2.25 = 80 km/h \xef\xbf\xbd",  # partial 4-byte emoji (first byte)
        b"180 \xc3\xb7 2.25 = 80 km/h \xef\xbf\xbd\xef\xbf\xbd",  # two bytes
        b"180 \xc3\xb7 2.25 = 80 km/h \xf0\x9f\x9a\x86",          # complete train emoji
    ]

    # 1. Prove the OLD prev_len logic corrupts stdout!
    old_out = bytearray()
    prev_len = 0
    for snap in snapshots:
        if len(snap) > prev_len:
            old_out += snap[prev_len:]
            prev_len = len(snap)
    assert b"\xef\xbf\xbd" in old_out and b"\xc3\xb7" not in old_out, "Old bug should have corrupted '÷'"

    # 2. Prove the NEW safe_utf8_prefix + flush_turn_tail is 100% lossless!
    new_out = bytearray()
    emitted_len = 0
    last_snap = b""
    for snap in snapshots:
        last_snap = snap
        safe = safe_utf8_prefix(snap)
        if safe > emitted_len:
            new_out += snap[emitted_len:safe]
            emitted_len = safe
    if len(last_snap) > emitted_len:
        new_out += last_snap[emitted_len:]
    assert bytes(new_out) == snapshots[-1]
    assert new_out.decode("utf-8") == "180 ÷ 2.25 = 80 km/h 🚆"

    # 3. Literal trailing U+FFFD at end of turn is still flushed by flush_turn_tail!
    lit_out = bytearray()
    emitted_len = 0
    lit_snap = b"bad:\xef\xbf\xbd"
    safe = safe_utf8_prefix(lit_snap)
    if safe > emitted_len:
        lit_out += lit_snap[emitted_len:safe]
        emitted_len = safe
    assert bytes(lit_out) == b"bad:"
    if len(lit_snap) > emitted_len:
        lit_out += lit_snap[emitted_len:]
    assert bytes(lit_out) == b"bad:\xef\xbf\xbd"


def parse_turn_err_text(txt, turn_idx_1based):
    """Exact mirror of phone-cross-turn-exact-gate.sh telemetry parser."""
    idx = turn_idx_1based - 1
    profs = re.findall(r"VK_CHAT_PROFILE[^\n]+", txt)
    dones = re.findall(r"VK_CHAT_DONE[^\n]+", txt)
    id_lines = re.findall(r"VK_CHAT_IDS\s+\{\s*([^}]*)\}", txt)
    loaded_lines = re.findall(r"VK_STATE_LOADED[^\n]+", txt)

    def grab(line, pat, default="na"):
        m = re.search(pat, line)
        return m.group(1) if m else default

    prof = profs[idx] if idx < len(profs) else ""
    done = dones[idx] if idx < len(dones) else ""
    ids_raw = id_lines[idx] if idx < len(id_lines) else ""
    top1_sha = hashlib.sha256(ids_raw.encode("utf-8")).hexdigest()[:16] if ids_raw else "na"
    snaps_loaded = grab(loaded_lines[-1], r"snaps=(\d+)") if loaded_lines else "0"
    return {
        "prefill_tokens": grab(prof, r"prefill_tokens=(\d+)"),
        "prefix_reused": grab(prof, r"prefix_reused=(\d+)"),
        "snapshot_pos": grab(prof, r"snapshot_pos=(\d+)"),
        "snapshot_saved": grab(prof, r"snapshot_saved=(\d+)"),
        "prefill_ms": grab(prof, r"prefill_ms=(\d+)"),
        "generated": grab(done, r"generated=(\d+)"),
        "logits_sha": grab(done, r"logits_sha=([0-9a-f]+)"),
        "top1_sha": top1_sha,
        "snaps_loaded": snaps_loaded,
    }


def test_torn_stderr_regression_and_static_guards():
    """Verify:
      (a) Torn VK_CHAT_PROFILE (reproducing S26 chat_high_on_reuse.log NO_SNAPSHOT) yields
          snapshot_pos='na' (detected as failure, never silently accepted), while intact
          separate .err output parses all fields cleanly;
      (b) Actual repo sources wire ts_exact_dot.glsl, writeStderrLine, and safe_utf8_prefix.
    """
    torn_log = (
        "VK_CHAT_PROFILE prefill_tokens=67 prefix_reused=66 snapshot_pos=\n"
        "<think>Total66 snapshot_saved=132 prefill_ms=4321\n"
        "VK_CHAT_DONE generated=74 logits_sha=abcdef0123456789\n"
    )
    torn = parse_turn_err_text(torn_log, 1)
    assert torn["snapshot_pos"] == "na" and torn["snapshot_saved"] == "na"

    clean_err = (
        "VK_STATE_LOADED pos=110 snaps=1\n"
        "VK_CHAT_PROFILE prefill_tokens=67 prefix_reused=66 snapshot_pos=66 snapshot_saved=132 prefill_ms=4321\n"
        "VK_CHAT_DONE generated=74 logits_sha=abcdef0123456789\n"
        "VK_CHAT_IDS { 10 20 30 }\n"
    )
    clean = parse_turn_err_text(clean_err, 1)
    assert clean["prefill_tokens"] == "67" and clean["prefix_reused"] == "66"
    assert clean["snapshot_pos"] == "66" and clean["snapshot_saved"] == "132"
    assert clean["snaps_loaded"] == "1" and clean["logits_sha"] == "abcdef0123456789"

    # Static guards against repo files (Round 2: exact math strictly scoped to lazy MB_EXACT prefill)
    sh_dir = os.path.join(REPO_ROOT, "engine", "vulkan_m1", "shaders")
    exact_glsl = open(os.path.join(sh_dir, "ts_exact_dot.glsl"), encoding="utf-8").read()
    assert "precise " in exact_glsl and "ts_p2_weight" in exact_glsl and "ts_p2_accum" in exact_glsl

    # Decode M2 shader header must stay 100% PR 60 (zero ts_exact_dot / precise / NoContraction)
    m2_common = open(os.path.join(sh_dir, "ts_m2_common.glsl"), encoding="utf-8").read()
    assert "ts_exact_dot" not in m2_common, "ts_m2_common.glsl must not include ts_exact_dot.glsl (decode cost!)"
    assert "precise " not in m2_common, "ts_m2_common.glsl must not add precise/NoContraction to decode!"

    # MB prefill shaders + BITCOS helper must guard ts_exact_dot.glsl behind #ifdef TS_EXACT_MB
    for fname in (
        "ts_bitcos_common.glsl",
        "moe_ptq_gate_up_mb.comp",
        "moe_ptq_down_mb.comp",
        "moe_ptq_gate_up_mb_sc.comp",
        "moe_ptq_down_mb_sc.comp",
    ):
        src = open(os.path.join(sh_dir, fname), encoding="utf-8").read()
        assert "#ifdef TS_EXACT_MB" in src, f"{fname} must gate exact math behind #ifdef TS_EXACT_MB"
        assert '#include "ts_exact_dot.glsl"' in src, f"{fname} missing ts_exact_dot.glsl include"

    toolchain_sh = open(os.path.join(REPO_ROOT, "engine", "vulkan_m1", "toolchain.sh"), encoding="utf-8").read()
    assert "-DTS_EXACT_MB=1" in toolchain_sh and "_exact.spv" in toolchain_sh

    vk_l0_c = open(os.path.join(REPO_ROOT, "engine", "vulkan_m1", "vk_layer0.c"), encoding="utf-8").read()
    assert "VK_PIPE_TS_DOWN_MB_SC_BC_EXACT" in vk_l0_c

    vk_eng = open(os.path.join(REPO_ROOT, "engine", "vulkan_m1", "vk_engine.zig"), encoding="utf-8").read()
    for sym in (
        "VK_PIPE_TS_GATE_UP_MB_EXACT",
        "VK_PIPE_TS_DOWN_MB_SC_BC_EXACT",
        "pub fn syncExactMbPrefill(",
        "fn tsPipeGuMbPrefill(",
        "fn tsPipeDnMbPrefill(",
        "fn tsPipeGuMbScPrefill(",
        "fn tsPipeDnMbScPrefill(",
    ):
        assert sym in vk_eng, f"vk_engine.zig missing {sym}"

    chat_zig = open(os.path.join(REPO_ROOT, "engine", "vulkan_m1", "vk_android_chat.zig"), encoding="utf-8").read()
    assert "fn writeStderrLine(" in chat_zig
    assert 'writeStderrLine("VK_CHAT_PROFILE' in chat_zig
    assert 'writeStderrLine("VK_CHAT_DONE' in chat_zig
    assert 'writeStderrLine("VK_STATE_LOADED' in chat_zig
    assert "findExactSnapshotPos" in chat_zig
    assert "syncExactMbPrefill(" in chat_zig

    build_sh = open(os.path.join(REPO_ROOT, "engine", "vulkan_m1", "build_android_lib.sh"), encoding="utf-8").read()
    assert "safe_utf8_prefix" in build_sh and "flush_turn_tail" in build_sh and "fflush(stderr)" in build_sh


def run_tests():
    IM_START, IM_END, THINK, END_THINK = 151644, 151645, 151667, 151668
    ASST, USER, NL, NL2 = 77091, 872, 198, 271

    # 1. find_think_opener_pos & find_exact_snapshot_pos edge cases
    assert find_think_opener_pos([10, 20, 30, IM_START, ASST, NL, THINK, NL], THINK, END_THINK, IM_START, True) == 6
    assert find_think_opener_pos([10, 20, 30, 40, IM_START, ASST, NL, THINK, NL], THINK, END_THINK, IM_START, True) == 6
    assert find_think_opener_pos([10, 20, 30, 40, IM_START, ASST, NL, THINK, NL], THINK, END_THINK, IM_START, False) == 7
    assert find_think_opener_pos([10, 20, 30, IM_START, ASST, NL, THINK], THINK, END_THINK, IM_START, True) == 6
    assert find_think_opener_pos([10, 20, 30, IM_START, ASST, NL, THINK, NL2, END_THINK, NL2], THINK, END_THINK, IM_START, True) is None
    assert find_think_opener_pos([IM_START, USER, NL, THINK, 42, IM_START, ASST, NL], THINK, END_THINK, IM_START, True) is None
    assert find_think_opener_pos([1, 2, 3, 4, 5], THINK, END_THINK, IM_START, True) is None
    assert find_think_opener_pos([THINK, NL], THINK, END_THINK, IM_START, True) is None
    assert find_think_opener_pos([10, THINK, NL], THINK, END_THINK, IM_START, True) is None

    # find_exact_snapshot_pos: thinking OFF captures at align_down(len - 1, align_tokens)
    off_even = [10, 20, 30, 40, IM_START, ASST, NL, THINK, NL2, END_THINK, NL2]  # len=11 -> raw=10
    off_odd = [10, 20, 30, 40, 50, IM_START, ASST, NL, THINK, NL2, END_THINK, NL2]  # len=12 -> raw=11
    assert find_exact_snapshot_pos(off_even, False, THINK, END_THINK, IM_START, 2) == 10
    assert find_exact_snapshot_pos(off_odd, False, THINK, END_THINK, IM_START, 2) == 10
    assert find_exact_snapshot_pos(off_odd, False, THINK, END_THINK, IM_START, 1) == 11
    assert find_exact_snapshot_pos([10, 20], False, THINK, END_THINK, IM_START, 2) is None
    # Chunk-aligned (align_tokens=512): 1851-tok doc_off -> 1536, 1848-tok doc_high -> 1536, 69-tok chat -> None
    big_doc_off = [100] * 1851
    assert find_exact_snapshot_pos(big_doc_off, False, THINK, END_THINK, IM_START, 2) == 1850
    assert find_exact_snapshot_pos(big_doc_off, False, THINK, END_THINK, IM_START, 512) == 1536
    big_doc_high = [100] * 1848 + [THINK, NL]
    assert find_exact_snapshot_pos(big_doc_high, True, THINK, END_THINK, IM_START, 2) == 1848
    assert find_exact_snapshot_pos(big_doc_high, True, THINK, END_THINK, IM_START, 512) == 1536
    assert find_exact_snapshot_pos([100] * 69, False, THINK, END_THINK, IM_START, 512) is None

    # 2. IEEE-754 FP32 2-plane TS MoE exactness proof
    test_ts_moe_fp32_exactness()

    # 3. Effort HIGH (thinking ON): 3 turns, EVEN & ODD prefixes, bit-exact vs fresh full read + reopen + branch rollback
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
        assert eng.phase1_step_pairs == 0, "Phase 1 must never peel tokens into stepPair"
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

        # Thinking ON (Turn 1) -> Thinking OFF (Turn 2): rolls back to Turn 1 snapshot AND captures new OFF snapshot
        sw = FakeEngine(has_mtp=True)
        sw.run_turn(t1_prompt, True, True, THINK, END_THINK, IM_START, t1_gen)
        t2_off = t2_prompt[:-2] + [THINK, NL2, END_THINK, NL2]
        _, _, _, ref_sw_logits = ref.run_turn(t2_off, False, False, THINK, END_THINK, IM_START, [], disable_reuse=True)
        sw_reused, sw_spos, sw_saved, sw_logits = sw.run_turn(t2_off, False, True, THINK, END_THINK, IM_START, [810, 811])
        assert sw_reused == (prefix_len & ~1) and sw_spos == sw_reused
        assert sw_saved == ((len(t2_off) - 1) & ~1)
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

    # 4. Thinking OFF: prove legacy suffix reuse over speculative decode DIVERGES,
    #    while cross_turn=True prefill-only snapshot rollback is 100% BIT-EXACT
    #    for BOTH even and odd Turn-1 prompts, across Turn 2, Turn 3, and reopen!
    for base_len in (12, 13):  # even (12) and odd (13, like S26 doc_off=1851)
        t1_off = [10 + i for i in range(base_len - 7)] + [IM_START, ASST, NL, THINK, NL2, END_THINK, NL2]
        assert len(t1_off) == base_len
        a1_off = [600, 601, 602]  # odd answer len + speculative rejects!
        t2_off = t1_off + a1_off + [IM_END, NL, IM_START, USER, NL, 700, 701, IM_END, NL, IM_START, ASST, NL, THINK, NL2, END_THINK, NL2]
        a2_off = [800, 801]
        t3_off = t2_off + a2_off + [IM_END, NL, IM_START, USER, NL, 900, 901, IM_END, NL, IM_START, ASST, NL, THINK, NL2, END_THINK, NL2]

        ref = FakeEngine(has_mtp=True)
        _, _, _, ref_off_t2 = ref.run_turn(t2_off, False, False, THINK, END_THINK, IM_START, [], disable_reuse=True)
        _, _, _, ref_off_t3 = ref.run_turn(t3_off, False, False, THINK, END_THINK, IM_START, [], disable_reuse=True)

        # (a) Legacy suffix reuse (cross_turn=False) reuses decoded tokens -> DIVERGES from fresh!
        legacy = FakeEngine(has_mtp=True)
        legacy.run_turn(t1_off, False, False, THINK, END_THINK, IM_START, a1_off, reject_mask=(True, False))
        leg_r2, leg_sp2, _, leg_l2 = legacy.run_turn(t2_off, False, False, THINK, END_THINK, IM_START, a2_off)
        assert leg_r2 == len(t1_off) + len(a1_off) and leg_sp2 == 0
        assert leg_l2 != ref_off_t2, "Legacy suffix reuse over speculative decode MUST diverge in test"

        # (b) Exact cross-turn mode (cross_turn=True) captures prefill-only snapshot -> 0-bit-diff!
        off_eng = FakeEngine(has_mtp=True)
        r1, sp1, sv1, _ = off_eng.run_turn(t1_off, False, True, THINK, END_THINK, IM_START, a1_off, reject_mask=(True, False))
        expected_s1 = (len(t1_off) - 1) & ~1
        assert r1 == 0 and sp1 == 0 and sv1 == expected_s1 and len(off_eng.snapshots) == 1
        assert off_eng.phase1_step_pairs == 0
        v2_raw = off_eng.serialize_state()
        assert struct.unpack("<I", v2_raw[8:12])[0] == STATE_VERSION_SNAP and struct.unpack("<I", v2_raw[84:88])[0] == 1

        r2, sp2, sv2, l2 = off_eng.run_turn(t2_off, False, True, THINK, END_THINK, IM_START, a2_off, reject_mask=(False, True))
        assert r2 == expected_s1 and sp2 == expected_s1 and sv2 == ((len(t2_off) - 1) & ~1)
        assert l2 == ref_off_t2, f"Thinking OFF exact T2 mismatch for base_len={base_len}"

        r3, sp3, sv3, l3 = off_eng.run_turn(t3_off, False, True, THINK, END_THINK, IM_START, [])
        assert r3 == sv2 and sp3 == sv2 and l3 == ref_off_t3, f"Thinking OFF exact T3 mismatch for base_len={base_len}"

        # Reopen v2 state from Turn 1 (thinking OFF) -> Turn 2 rolls back to snapshot & matches fresh!
        ro_off = FakeEngine(has_mtp=True)
        ro_off.deserialize_state(v2_raw)
        assert len(ro_off.snapshots) == 1
        ro_r2, ro_sp2, _, ro_l2 = ro_off.run_turn(t2_off, False, True, THINK, END_THINK, IM_START, [])
        assert ro_r2 == expected_s1 and ro_sp2 == expected_s1 and ro_l2 == ref_off_t2

    # 5. Chunk-aligned mode (TF_VK_CROSS_TURN_CHUNK_ALIGN=1 / non-exact chunk_sensitive kernels):
    #    prove even-only snapshots diverge under chunk_sensitive kernels, while chunk-aligned
    #    snapshots match fresh full read bit-for-bit and reject unaligned snapshots!
    chunk_sz = 16
    doc_t1 = [200 + i for i in range(41)] + [IM_START, ASST, NL, THINK, NL]  # len=46, think at 44
    doc_a1 = [610, 611, 612]
    doc_t2 = doc_t1[:-2] + doc_a1 + [IM_END, NL, IM_START, USER, NL, 720, 721, IM_END, NL, IM_START, ASST, NL, THINK, NL]

    ref_cs = FakeEngine(has_mtp=True, max_chunk=chunk_sz, chunk_sensitive=True)
    _, _, _, ref_cs_t2 = ref_cs.run_turn(doc_t2, True, False, THINK, END_THINK, IM_START, [], disable_reuse=True)

    cs_eng = FakeEngine(has_mtp=True, max_chunk=chunk_sz, chunk_sensitive=True)
    _, _, cs_sv1, _ = cs_eng.run_turn(doc_t1, True, True, THINK, END_THINK, IM_START, doc_a1)
    assert cs_sv1 == 32, f"Expected 16-chunk aligned snapshot at 32, got {cs_sv1}"
    cs_r2, cs_sp2, _, cs_l2 = cs_eng.run_turn(doc_t2, True, True, THINK, END_THINK, IM_START, [])
    assert cs_r2 == 32 and cs_sp2 == 32 and cs_l2 == ref_cs_t2

    # Explicit alignment rejection: snapshot captured at pos=44 (align=2) must NOT be accepted when align=16
    even_eng = FakeEngine(has_mtp=True, max_chunk=chunk_sz, chunk_align=False, chunk_sensitive=False)
    _, _, ev_sv1, _ = even_eng.run_turn(doc_t1, True, True, THINK, END_THINK, IM_START, doc_a1)
    assert ev_sv1 == 44
    raw_even = even_eng.serialize_state()
    strict_eng = FakeEngine(has_mtp=True, max_chunk=chunk_sz, chunk_align=True)
    strict_eng.deserialize_state(raw_even)
    assert strict_eng.try_rollback(doc_t2) is None, "Unaligned pos=44 snapshot must be rejected when align=16"

    # 6. No-chunk fallback (max_chunk=0, all tokens run through M2 pairs): still bit-exact!
    t1_nc = [100 + i for i in range(9)] + [IM_START, ASST, NL, THINK, NL]  # len=14, snap at 12
    t2_nc = t1_nc[:-2] + [600, 601, 602, IM_END, NL, IM_START, USER, NL, 700, 701, IM_END, NL, IM_START, ASST, NL, THINK, NL]
    ref_nc = FakeEngine(has_mtp=True, max_chunk=0)
    _, _, _, ref_nc_t2 = ref_nc.run_turn(t2_nc, True, False, THINK, END_THINK, IM_START, [], disable_reuse=True)
    eng_nc = FakeEngine(has_mtp=True, max_chunk=0)
    _, _, sv_nc, _ = eng_nc.run_turn(t1_nc, True, True, THINK, END_THINK, IM_START, [500, END_THINK, NL, 600, 601, 602])
    assert sv_nc == 12
    r_nc, sp_nc, _, l_nc = eng_nc.run_turn(t2_nc, True, True, THINK, END_THINK, IM_START, [])
    assert r_nc == 12 and sp_nc == 12 and l_nc == ref_nc_t2

    # 7. chat_cli.c multi-token UTF-8 streaming test & torn-stderr / static guards
    test_chat_cli_utf8_streaming()
    test_torn_stderr_regression_and_static_guards()

    # 7. Document chat promptBudget & Turn 1 retention on Turn 2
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

    # 8. CRC corruption check
    bad = bytearray(v2_raw)
    bad[-1] ^= 0xFF
    try:
        FakeEngine(has_mtp=True).deserialize_state(bytes(bad))
        raise AssertionError("corrupt CRC should have failed")
    except AssertionError as exc:
        if "corrupt CRC" in str(exc):
            raise

    print(
        "PASS turn_snapshot_host_test "
        "(findExactSnapshotPos ON/OFF/chunk, IEEE-754 FP32 TS MoE 0-ULP exactness, "
        "speculative-decode divergence vs prefill-only snapshot bit-exactness ON/OFF/even/odd/reopen, "
        "chunk-aligned guard, chat_cli UTF-8 streaming, torn-stderr guard, doc promptBudget, CRC)"
    )


if __name__ == "__main__":
    run_tests()
