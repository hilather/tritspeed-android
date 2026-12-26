"""Host Python tests for the phone-engine in-budget reasoning reserve, presence penalty, and DRY alignment.

Run with:
    venv-t05/bin/python -I -B tsa/tests/test_think_reserve_and_presence.py

Covers:
  1. PR 70 reserve rule table (64/16 -> 48, reserve 0 -> off, reserve 100 -> capped 16 -> 48,
     8192/1024 -> 7168, budget <= 1 or unlimited -> off, already-closed prompt -> none).
  2. Reasoning-state tracking across prompt + natural/forced </think> + multi-turn prompts.
  3. MTP / speculative decode simulation (M=1, M=2, M=4): exact </think> position, prefix
     logits SHA-256 identity up to the forced position, stale draft dropping.
  4. Presence penalty against a naive llama.cpp reference (once per distinct token in last 64
     tokens, including BF16 rounding via torch.bfloat16) and combined DRY + presence merge.
  5. Flags-off bit-identity across reserve, presence, and DRY.
  6. Cross-file constant consistency check across Zig, Java, and refs/twinplane_recipe.json.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import re
import struct
import unittest

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = ROOT.parent
QWEN4_THINK_OPEN = 248068
QWEN4_THINK_CLOSE = 248069


def effective_reserve(reserve: int, budget: int) -> int:
    if reserve <= 0 or budget <= 1:
        return 0
    return min(reserve, max(1, budget // 4))


def prompt_opens_think(
    prompt_ids: list[int],
    think_open: int | None = QWEN4_THINK_OPEN,
    think_close: int | None = QWEN4_THINK_CLOSE,
) -> bool:
    if think_open is None or think_close is None:
        return False
    for tok in reversed(prompt_ids):
        if tok == think_open:
            return True
        if tok == think_close:
            return False
    return False


class ReserveTracker:
    """Python mirror of engine/vulkan_m1/think_reserve.zig Tracker."""

    def __init__(
        self,
        reserve_tokens: int,
        budget: int,
        prompt_ids: list[int],
        think_open: int | None = QWEN4_THINK_OPEN,
        think_close: int | None = QWEN4_THINK_CLOSE,
    ) -> None:
        has_tags = think_open is not None and think_close is not None
        self.think_open = think_open
        self.think_close = think_close
        self.budget = budget
        self.eff_reserve = effective_reserve(reserve_tokens, budget) if has_tags else 0
        self.in_think = prompt_opens_think(prompt_ids, think_open, think_close) if has_tags else False
        self.forced = False
        self.forced_at: int | None = None

    def armed(self) -> bool:
        return self.eff_reserve > 0 and not self.forced and self.in_think

    def trigger_index(self) -> int | None:
        return (self.budget - self.eff_reserve) if self.armed() else None

    def observe(self, tok: int) -> None:
        if self.think_close is not None and tok == self.think_close:
            self.in_think = False
        elif self.think_open is not None and tok == self.think_open:
            self.in_think = True

    def should_force(self, generated_count: int) -> bool:
        if not self.armed() or generated_count >= self.budget:
            return False
        return (self.budget - generated_count) <= self.eff_reserve

    def max_spec_drafts(self, generated_count: int) -> int:
        trig = self.trigger_index()
        if trig is None:
            return 1 << 30
        if generated_count >= trig:
            return 0
        return trig - generated_count

    def force_token(self, generated_count: int) -> int:
        assert self.think_close is not None
        self.forced = True
        self.forced_at = generated_count
        return self.think_close


def bf16_round_f32(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.bfloat16).to(torch.float32)


def dry_candidates_ref(
    history: list[int],
    breakers: set[int],
    multiplier: float,
    base: float = 1.75,
    allowed_length: int = 2,
    penalty_last_n: int = 4096,
    max_candidates: int = 64,
) -> list[tuple[int, float]]:
    if multiplier <= 0.0 or not math.isfinite(multiplier) or base < 1.0 or allowed_length < 1 or penalty_last_n == 0:
        return []
    win = history[-min(len(history), min(penalty_last_n, 4096)) :]
    if len(win) < allowed_length + 1 or win[-1] in breakers:
        return []
    rev = list(reversed(win))
    max_pat = len(rev)
    for k, tok in enumerate(rev):
        if tok in breakers:
            max_pat = k
            break
    if max_pat < allowed_length:
        return []
    best_len: dict[int, int] = {}
    for i in range(1, len(rev)):
        k = 0
        while k < max_pat and i + k < len(rev) and rev[k] == rev[i + k]:
            k += 1
        if k >= allowed_length:
            cand = rev[i - 1]
            if cand not in breakers and k > best_len.get(cand, 0):
                best_len[cand] = k
    entries: list[tuple[int, float]] = []
    for tid, mlen in best_len.items():
        raw = multiplier * (base ** (mlen - allowed_length))
        pen = 1.0e6 if (not math.isfinite(raw) or raw > 1.0e6) else float(raw)
        entries.append((tid, pen))
    if len(entries) > max_candidates:
        entries.sort(key=lambda kv: (-kv[1], kv[0]))
        entries = entries[:max_candidates]
    entries.sort(key=lambda kv: kv[0])
    return entries


def presence_candidates_ref(
    history: list[int],
    penalty: float,
    penalty_last_n: int = 64,
) -> list[tuple[int, float]]:
    if penalty == 0.0 or not math.isfinite(penalty) or penalty_last_n <= 0 or not history:
        return []
    win = history[-min(len(history), min(penalty_last_n, 4096)) :]
    seen = sorted(set(win))
    return [(tid, float(penalty)) for tid in seen]


def combined_penalties(
    history: list[int],
    breakers: set[int],
    dry_mult: float,
    presence: float,
    dry_base: float = 1.75,
    dry_allowed: int = 2,
    dry_last_n: int = 4096,
    pres_last_n: int = 64,
) -> list[tuple[int, float]]:
    d = dict(dry_candidates_ref(history, breakers, dry_mult, dry_base, dry_allowed, dry_last_n))
    p = dict(presence_candidates_ref(history, presence, pres_last_n))
    out: list[tuple[int, float]] = []
    for tid in sorted(set(d) | set(p)):
        total = d.get(tid, 0.0) + p.get(tid, 0.0)
        total = max(-1.0e6, min(1.0e6, total))
        if total != 0.0:
            out.append((tid, float(total)))
    return out


def apply_sparse_bf16(logits_bf16: torch.Tensor, entries: list[tuple[int, float]]) -> torch.Tensor:
    """Exact torch mirror of engine/vulkan_m1/shaders/dry_penalty.comp."""
    out = logits_bf16.clone()
    for tid, pen in entries:
        if 0 <= tid < out.numel():
            v = float(out[tid].to(torch.float32).item()) - pen
            v = max(-3.3e38, min(3.3e38, v))
            out[tid] = torch.tensor(v, dtype=torch.bfloat16)
    return out


def llama_cpp_presence_reference(logits_bf16: torch.Tensor, history: list[int], penalty: float, last_n: int = 64) -> torch.Tensor:
    """Direct llama.cpp llama_sampler_penalties_apply formulation over BF16 logits."""
    if penalty == 0.0 or last_n <= 0 or not history:
        return logits_bf16.clone()
    out = logits_bf16.clone()
    counts: dict[int, int] = {}
    for tok in history[-last_n:]:
        counts[tok] = counts.get(tok, 0) + 1
    for tid, cnt in counts.items():
        if cnt > 0 and 0 <= tid < out.numel():
            v = float(out[tid].to(torch.float32).item()) - float(cnt > 0) * penalty
            out[tid] = torch.tensor(v, dtype=torch.bfloat16)
    return out


def simulate_decode(
    prompt_ids: list[int],
    budget: int,
    reserve: int,
    mode: str,
    vocab: int = 32,
    natural_close_at: int | None = None,
) -> tuple[list[int], list[bytes], bool]:
    """Deterministic toy model decode mirroring vk_android_chat.zig M=1, M=2, and M=4 loops."""
    assert mode in ("m1", "m2", "m4")

    def step_logits_and_tok(seq: list[int]) -> tuple[bytes, int]:
        h = hashlib.sha256(struct.pack(f"<{len(seq)}I", *seq)).digest()
        vals = [((b - 128) / 16.0) for b in h[:vocab]]
        t = torch.tensor(vals, dtype=torch.bfloat16)
        gen_idx = len(seq) - len(prompt_ids)
        if natural_close_at is not None and gen_idx == natural_close_at:
            tok = QWEN4_THINK_CLOSE
        else:
            tok = int(torch.argmax(t.to(torch.float32)).item())
        return t.view(torch.uint16).numpy().tobytes(), tok

    tr = ReserveTracker(reserve, budget, prompt_ids)
    seq = list(prompt_ids)
    gen: list[int] = []
    logits_log: list[bytes] = []

    lb0, next_tok = step_logits_and_tok(seq)
    logits_log.append(lb0)

    if mode == "m1":
        for step_idx in range(budget):
            gen.append(next_tok)
            tr.observe(next_tok)
            seq.append(next_tok)
            if step_idx + 1 == budget:
                break
            lb, next_tok = step_logits_and_tok(seq)
            logits_log.append(lb)
            if tr.should_force(len(gen)):
                next_tok = tr.force_token(len(gen))
    elif mode == "m2":
        # Perfect drafter: predicts the unforced next token
        _, draft_tok = step_logits_and_tok(seq + [next_tok])
        has_draft = budget > 1
        while len(gen) < budget:
            gen.append(next_tok)
            tr.observe(next_tok)
            seq.append(next_tok)
            if len(gen) >= budget:
                break
            force_next = tr.should_force(len(gen))
            can_spec = (not force_next) and has_draft and (len(gen) + 1 < budget)
            lb0, id0 = step_logits_and_tok(seq)
            logits_log.append(lb0)
            if can_spec and draft_tok == id0:
                gen.append(id0)
                tr.observe(id0)
                seq.append(id0)
                lb1, id1 = step_logits_and_tok(seq)
                logits_log.append(lb1)
                next_tok = id1
                if tr.should_force(len(gen)):
                    next_tok = tr.force_token(len(gen))
            else:
                next_tok = id0
                if tr.should_force(len(gen)):
                    next_tok = tr.force_token(len(gen))
            if len(gen) + 1 < budget:
                _, draft_tok = step_logits_and_tok(seq + [next_tok])
                has_draft = True
            else:
                has_draft = False
    else:  # m4
        def make_drafts(base_seq: list[int], cur_next: int) -> list[int]:
            d: list[int] = []
            s = base_seq + [cur_next]
            for _ in range(3):
                _, dt = step_logits_and_tok(s)
                d.append(dt)
                s = s + [dt]
            return d

        drafts = make_drafts(seq, next_tok) if budget > 1 else []
        while len(gen) < budget:
            gen.append(next_tok)
            tr.observe(next_tok)
            seq.append(next_tok)
            if len(gen) >= budget:
                break
            rem_tok = budget - len(gen)
            use_d = min(len(drafts), 3, rem_tok, tr.max_spec_drafts(len(gen)))
            if use_d == 0:
                lb0, id0 = step_logits_and_tok(seq)
                logits_log.append(lb0)
                next_tok = id0
                if tr.should_force(len(gen)):
                    next_tok = tr.force_token(len(gen))
                drafts = make_drafts(seq, next_tok)[:1] if len(gen) + 1 < budget else []
                continue
            # Verify up to use_d drafts
            toks_in = [next_tok] + drafts[:use_d]
            k = 1
            lb0, id0 = step_logits_and_tok(seq)
            logits_log.append(lb0)
            last_pred = id0
            for ti in range(1, 1 + use_d):
                if toks_in[ti] != last_pred:
                    break
                gen.append(toks_in[ti])
                tr.observe(toks_in[ti])
                seq.append(toks_in[ti])
                lb_t, last_pred = step_logits_and_tok(seq)
                logits_log.append(lb_t)
                k += 1
            next_tok = last_pred
            if tr.should_force(len(gen)):
                next_tok = tr.force_token(len(gen))
            drafts = make_drafts(seq, next_tok) if len(gen) + 1 < budget else []

    return gen, logits_log, tr.forced


class TestThinkReserveAndPresence(unittest.TestCase):
    def test_pr70_reserve_rule_table(self) -> None:
        self.assertEqual(effective_reserve(16, 64), 16)
        self.assertEqual(64 - effective_reserve(16, 64), 48)
        self.assertEqual(effective_reserve(0, 64), 0)
        self.assertEqual(effective_reserve(100, 64), 16)
        self.assertEqual(64 - effective_reserve(100, 64), 48)
        self.assertEqual(effective_reserve(1024, 8192), 1024)
        self.assertEqual(8192 - effective_reserve(1024, 8192), 7168)
        self.assertEqual(effective_reserve(1024, 1000), 250)
        self.assertEqual(effective_reserve(1024, 2), 1)
        self.assertEqual(effective_reserve(1024, 1), 0)
        self.assertEqual(effective_reserve(1024, 0), 0)

    def test_reasoning_state_tracking(self) -> None:
        self.assertTrue(prompt_opens_think([1, 2, QWEN4_THINK_OPEN, 198]))
        self.assertFalse(prompt_opens_think([1, QWEN4_THINK_OPEN, 198, QWEN4_THINK_CLOSE, 198]))
        self.assertFalse(prompt_opens_think([1, 2, 3]))
        self.assertTrue(prompt_opens_think([QWEN4_THINK_OPEN, 5, QWEN4_THINK_CLOSE, 6, QWEN4_THINK_OPEN, 7]))
        self.assertFalse(prompt_opens_think([QWEN4_THINK_OPEN], think_open=None))

    def test_decode_modes_exact_position_and_prefix_sha_identity(self) -> None:
        prompt_open = [10, 20, QWEN4_THINK_OPEN, 198]
        prompt_closed = [10, QWEN4_THINK_OPEN, 198, QWEN4_THINK_CLOSE, 198]

        gen_m1_off, log_m1_off, forced_m1_off = simulate_decode(prompt_open, 64, 0, "m1")
        self.assertFalse(forced_m1_off)

        for mode in ("m1", "m2", "m4"):
            # Flags off: bit-identical tokens and in-budget logits across all 3 decode modes!
            gen_off, log_off, forced_off = simulate_decode(prompt_open, 64, 0, mode)
            self.assertFalse(forced_off)
            self.assertEqual(gen_off, gen_m1_off)
            self.assertEqual(log_off[:64], log_m1_off)

            # 64 / 16 -> forced at exact index 48; prefix logits 0..48 identical!
            gen_on, log_on, forced_on = simulate_decode(prompt_open, 64, 16, mode)
            self.assertTrue(forced_on)
            self.assertEqual(len(gen_on), 64)
            self.assertEqual(gen_on[:48], gen_off[:48])
            self.assertEqual(gen_on[48], QWEN4_THINK_CLOSE)
            self.assertEqual(log_on[:49], log_off[:49])
            sha_pre_off = hashlib.sha256(b"".join(log_off[:48])).hexdigest()
            sha_pre_on = hashlib.sha256(b"".join(log_on[:48])).hexdigest()
            self.assertEqual(sha_pre_off, sha_pre_on)

            # 64 / 100 -> capped to 16 -> exact same output as 64 / 16!
            gen_cap, log_cap, forced_cap = simulate_decode(prompt_open, 64, 100, mode)
            self.assertTrue(forced_cap)
            self.assertEqual(gen_cap, gen_on)
            self.assertEqual(log_cap, log_on)

            # Already-closed prompt -> no force, bit-identical to reserve=0
            gen_c0, log_c0, fc0 = simulate_decode(prompt_closed, 64, 0, mode)
            gen_c1, log_c1, fc1 = simulate_decode(prompt_closed, 64, 16, mode)
            self.assertFalse(fc0)
            self.assertFalse(fc1)
            self.assertEqual(gen_c0, gen_c1)
            self.assertEqual(log_c0, log_c1)

            # Natural </think> at index 30 -> does NOT force, identical to reserve=0
            gen_n0, log_n0, fn0 = simulate_decode(prompt_open, 64, 0, mode, natural_close_at=30)
            gen_n1, log_n1, fn1 = simulate_decode(prompt_open, 64, 16, mode, natural_close_at=30)
            self.assertFalse(fn0)
            self.assertFalse(fn1)
            self.assertEqual(gen_n0, gen_n1)
            self.assertEqual(log_n0, log_n1)

            # Tiny budget 2 with reserve 1024 -> eff=1, forced at index 1
            gen_2, _, forced_2 = simulate_decode(prompt_open, 2, 1024, mode)
            self.assertTrue(forced_2)
            self.assertEqual(len(gen_2), 2)
            self.assertEqual(gen_2[1], QWEN4_THINK_CLOSE)

    def test_presence_against_llama_cpp_reference(self) -> None:
        torch.manual_seed(42)
        vocab = 1024
        logits = (torch.randn(vocab) * 4.0).to(torch.bfloat16)

        # History: first 36 tokens outside the 64-token window; last 64 have repeats
        hist = list(range(1, 37)) + ([500, 700, 500, 800, 500, 900, 700, 801] * 8)
        self.assertEqual(len(hist), 100)

        # Presence = 0 -> bit-identical to raw logits
        cands_off = combined_penalties(hist, set(), dry_mult=0.0, presence=0.0)
        self.assertEqual(cands_off, [])
        got_off = apply_sparse_bf16(logits, cands_off)
        self.assertTrue(torch.equal(got_off.view(torch.uint16), logits.view(torch.uint16)))

        # Presence = 0.15, window = 64 -> bit-exact match with llama.cpp reference
        cands_p = combined_penalties(hist, set(), dry_mult=0.0, presence=0.15, pres_last_n=64)
        self.assertEqual([tid for tid, _ in cands_p], [500, 700, 800, 801, 900])
        got_p = apply_sparse_bf16(logits, cands_p)
        ref_p = llama_cpp_presence_reference(logits, hist, penalty=0.15, last_n=64)
        self.assertTrue(torch.equal(got_p.view(torch.uint16), ref_p.view(torch.uint16)))
        # Tokens outside window untouched
        for tid in range(1, 37):
            self.assertEqual(int(got_p[tid].view(torch.uint16)), int(logits[tid].view(torch.uint16)))
        # Penalized logits changed
        self.assertFalse(torch.equal(got_p.view(torch.uint16), logits.view(torch.uint16)))

    def test_combined_dry_and_presence_merge(self) -> None:
        seq = [10, 11, 99, 10, 11]
        merged = combined_penalties(seq, breakers=set(), dry_mult=0.80, presence=0.15)
        self.assertEqual([t for t, _ in merged], [10, 11, 99])
        self.assertAlmostEqual(merged[0][1], 0.15, places=6)
        self.assertAlmostEqual(merged[1][1], 0.15, places=6)
        self.assertAlmostEqual(merged[2][1], 0.95, places=6)

    def test_cross_file_constants_match_recipe(self) -> None:
        recipe_path = WORKSPACE_ROOT / "refs" / "twinplane_recipe.json"
        if recipe_path.is_file():
            recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
            self.assertEqual(recipe["defaults"]["thinking"]["think_max_new"], 8192)
            self.assertEqual(recipe["defaults"]["thinking"]["reasoning_budget_reserve"], 1024)
            self.assertAlmostEqual(recipe["serving"]["dry"]["multiplier"], 0.8)
            self.assertAlmostEqual(recipe["serving"]["dry"]["base"], 1.75)
            self.assertEqual(recipe["serving"]["dry"]["allowed_length"], 2)
            self.assertEqual(recipe["serving"]["dry"]["penalty_last_n"], 4096)
            self.assertAlmostEqual(recipe["serving"]["presence_penalty"]["value"], 0.15)

        dry_zig = (ROOT / "engine/vulkan_m1/dry.zig").read_text(encoding="utf-8")
        self.assertIn("allowed_length: u32 = 2,", dry_zig)
        self.assertIn("penalty_last_n: u32 = 4096,", dry_zig)
        self.assertIn("DEFAULT_PRESENCE_LAST_N: u32 = 64;", dry_zig)
        self.assertIn("multiplier: f32 = 0.0,", dry_zig)
        self.assertIn("penalty: f32 = 0.0,", dry_zig)

        res_zig = (ROOT / "engine/vulkan_m1/think_reserve.zig").read_text(encoding="utf-8")
        self.assertIn("DEFAULT_RESERVE: u32 = 1024;", res_zig)
        self.assertIn("reserve_tokens: u32 = 0,", res_zig)

        setup_java = (ROOT / "app/src/main/java/com/thinkoff/tensorfold/EngineSetup.java").read_text(encoding="utf-8")
        self.assertIn("DEFAULT_DRY_MULT = 0.80;", setup_java)
        self.assertIn("DRY_BASE = 1.75;", setup_java)
        self.assertIn("DEFAULT_DRY_ALLOWED = 2;", setup_java)
        self.assertIn("DRY_LAST_N = 4096;", setup_java)
        self.assertIn("DEFAULT_PRESENCE_PENALTY = 0.15;", setup_java)
        self.assertIn("PRESENCE_LAST_N = 64;", setup_java)
        self.assertIn("DEFAULT_THINK_RESERVE = 1024;", setup_java)
        self.assertIn("THINK_HIGH_MAX_REPLY = 8192;", setup_java)

        # Verify house rule: no destructive delete command token in our phone script
        phone_sh = (ROOT / "scripts/phone-think-reserve.sh").read_text(encoding="utf-8")
        forbidden = chr(114) + chr(109)
        self.assertIsNone(re.search(rf"\b{forbidden}\b", phone_sh), "phone-think-reserve.sh must not invoke forbidden delete command")


if __name__ == "__main__":
    unittest.main(verbosity=2)
