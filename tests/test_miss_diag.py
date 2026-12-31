#!/usr/bin/env python3
"""Host tests for standalone ExpertCache miss & prefetch diagnostics (no BITCOS).

Validates:
  1. scripts/miss_diag_report.py prompt generation, log parsing, MISS_DIAG formatting,
     and LOGITS_SHA / diag-off-silence / pf_issued accounting gates.
  2. scripts/phone-miss-diag.sh syntax (`bash -n`) and CLI invariants.
  3. Source-level hygiene across the salvaged diagnostic files (zero BITCOS_DIAG /
     TF_VK_BITCOS_DIAG leaks, zero unguarded diagnostic mutations in vk_engine.zig).
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import miss_diag_report as mdr  # noqa: E402


SAMPLE_OFF_ERR = """\
VK_ENGINE_READY layers=40 cache_slots=7051 (p2=6998 p1=53) cache_mb=5000 rss_mb=1860 swap_mb=0 max_ctx=2048 mtp=1 q4=1 exp_bits=4 topk=8 topk_norm_k=8 pf=2 pf_auto=1 overlap=1 chunks=2 evict=lfu prefill_chunk=512 hmx_prefill=0 ternary_body=1
VK_CHAT_PROFILE load_ms=3200 prefill_tokens=47 prefix_reused=0 prefill_ms=1730 prefill_tps=27.17 mtp=1 prefill_chunk=512 chunked_tokens=46 prefill_expert_loads=3460
VK_CHAT_DONE generated=96 decode_ms=4946 (19.41 tok/s) mtp_acc=33/61 hits=3120 misses=4515 logits_sha=7e6e4e1a760a5827
PHONE_MEM_PEAK peak_rss_kb=5601280 peak_hwm_kb=5601280 peak_pss_kb=5500000 rc=0
PHONE_TEMP before_c=26.4 after_c=26.7
"""

SAMPLE_ON_ERR = """\
VK_ENGINE_READY layers=40 cache_slots=7051 (p2=6998 p1=53) cache_mb=5000 rss_mb=1862 swap_mb=0 max_ctx=2048 mtp=1 q4=1 exp_bits=4 topk=8 topk_norm_k=8 pf=2 pf_auto=1 overlap=1 chunks=2 evict=lfu prefill_chunk=512 hmx_prefill=0 ternary_body=1
VK_CHAT_PROFILE load_ms=3205 prefill_tokens=47 prefix_reused=0 prefill_ms=1732 prefill_tps=27.14 mtp=1 prefill_chunk=512 chunked_tokens=46 prefill_expert_loads=3460
VK_MISS_DIAG phase=prefill hits=120 misses=3460 loads=3460 io_ms=8134.46 decode_ms=0.00 stage_ms=24.22 demand_block_ms=1111.50 bg_wait_ms=0.00 total_block_ms=1111.50 bg_work_ms=7980.10 io_per_load_ms=2.351 decode_per_load_ms=0.000 stage_per_load_ms=0.007 block_per_miss_ms=0.321 pf_issued=0 pf_experts=0 pf_landed=0 pf_late=0 pf_skipped_busy=0 pf_hits=0
VK_CHAT_DONE generated=96 decode_ms=4949 (19.40 tok/s) mtp_acc=33/61 hits=3120 misses=4515 logits_sha=7e6e4e1a760a5827
VK_MISS_DIAG phase=decode hits=3000 misses=1055 loads=1604 io_ms=3151.86 decode_ms=0.00 stage_ms=1.60 demand_block_ms=683.40 bg_wait_ms=1.70 total_block_ms=685.10 bg_work_ms=2950.40 io_per_load_ms=1.965 decode_per_load_ms=0.000 stage_per_load_ms=0.001 block_per_miss_ms=0.649 pf_issued=549 pf_experts=549 pf_landed=536 pf_late=13 pf_skipped_busy=0 pf_hits=336
MISS_DIAG dec[io=1.965 dec=0.000 stg=0.001 blk/m=0.649ms tot_blk=685.1ms bgw=1.7ms bg_work=2950.4ms pf(land/late/skip/iss/hit)=536/13/0/549/336] pre[io=2.351 dec=0.000 stg=0.007 blk/m=0.321ms tot_blk=1111.5ms bgw=0.0ms bg_work=7980.1ms pf(land/late/skip/iss/hit)=0/0/0/0/0]
PHONE_MEM_PEAK peak_rss_kb=5602304 peak_hwm_kb=5602304 peak_pss_kb=5501000 rc=0
PHONE_TEMP before_c=26.7 after_c=27.0
"""


class TestMissDiagReport(unittest.TestCase):
    def test_generate_prompts_and_ctx_plan(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tf_miss_diag_prompts_") as td:
            out = Path(td)
            ctx = mdr.generate_prompts(out, "", "", "", 96, 384, 64, 2048, 2048, 8192)
            self.assertGreaterEqual(ctx["short_chat"], 2048)
            self.assertGreaterEqual(ctx["think_high"], 2048)
            self.assertGreaterEqual(ctx["doc_4k"], 8192)
            for name in ("prompt_short.json", "prompt_think.json", "prompt_doc4k.json", "ctx_plan.json"):
                p = out / name
                self.assertTrue(p.is_file(), f"missing {name}")
                parsed = json.loads(p.read_text(encoding="utf-8"))
                self.assertTrue(parsed)

    def test_parse_and_gate_pass_when_sha_matches(self) -> None:
        rec_off = mdr.parse_err_text("sg_short_chat_diag_off", "sg", "short_chat", 0, SAMPLE_OFF_ERR)
        rec_on = mdr.parse_err_text("sg_short_chat_diag_on", "sg", "short_chat", 1, SAMPLE_ON_ERR)

        self.assertEqual(rec_off["logits_sha"], "7e6e4e1a760a5827")
        self.assertEqual(rec_on["logits_sha"], "7e6e4e1a760a5827")
        self.assertEqual(rec_off["diag_prefill"], {})
        self.assertEqual(rec_off["diag_decode"], {})
        self.assertEqual(rec_off["engine_miss_diag_lines"], [])
        self.assertEqual(rec_on["diag_decode"]["pf_issued"], 549)
        self.assertEqual(rec_on["diag_decode"]["pf_landed"] + rec_on["diag_decode"]["pf_late"], 549)
        self.assertEqual(len(rec_on["engine_miss_diag_lines"]), 1)

        run_lines = mdr.format_run_lines(rec_on)
        self.assertEqual(len(run_lines), 2)
        self.assertTrue(run_lines[0].startswith("MISS_RUN "))
        self.assertTrue(run_lines[1].startswith("MISS_DIAG "))
        self.assertIn("pf(land/late/skip/iss/hit)=536/13/0/549/336", run_lines[1])
        self.assertIn("bg_work=2950.4ms", run_lines[1])
        self.assertNotIn("BITCOS", "\n".join(run_lines))

        ok, summary = mdr.verify_and_summarize([rec_off, rec_on])
        self.assertTrue(ok, "\n".join(summary))
        joined = "\n".join(summary)
        self.assertIn("MATCH(7e6e4e1a760a5827)", joined)
        self.assertIn("MISS_DIAG sg/short_chat", joined)
        self.assertIn("-> PASS", joined)
        self.assertNotIn("BITCOS", joined)

    def test_gate_fails_on_sha_mismatch(self) -> None:
        rec_off = mdr.parse_err_text("sg_short_chat_diag_off", "sg", "short_chat", 0, SAMPLE_OFF_ERR)
        bad_on_err = SAMPLE_ON_ERR.replace("7e6e4e1a760a5827", "deadbeef01234567")
        rec_on = mdr.parse_err_text("sg_short_chat_diag_on", "sg", "short_chat", 1, bad_on_err)
        ok, summary = mdr.verify_and_summarize([rec_off, rec_on])
        self.assertFalse(ok)
        self.assertIn("-> FAIL", "\n".join(summary))

    def test_gate_fails_if_diag_off_emits_diag_line(self) -> None:
        leaked_off = SAMPLE_OFF_ERR + (
            "VK_MISS_DIAG phase=decode hits=1 misses=0 loads=0 io_ms=0.00 decode_ms=0.00 stage_ms=0.00 "
            "demand_block_ms=0.00 bg_wait_ms=0.00 total_block_ms=0.00 bg_work_ms=0.00 "
            "io_per_load_ms=0.000 decode_per_load_ms=0.000 stage_per_load_ms=0.000 block_per_miss_ms=0.000 "
            "pf_issued=0 pf_experts=0 pf_landed=0 pf_late=0 pf_skipped_busy=0 pf_hits=0\n"
        )
        rec_off = mdr.parse_err_text("sg_short_chat_diag_off", "sg", "short_chat", 0, leaked_off)
        rec_on = mdr.parse_err_text("sg_short_chat_diag_on", "sg", "short_chat", 1, SAMPLE_ON_ERR)
        ok, summary = mdr.verify_and_summarize([rec_off, rec_on])
        self.assertFalse(ok)
        self.assertIn("off_silent=0", "\n".join(summary))

    def test_gate_fails_if_prefetch_invariant_broken(self) -> None:
        bad_pf = SAMPLE_ON_ERR.replace("pf_issued=549", "pf_issued=550")
        rec_on = mdr.parse_err_text("sg_doc_4k_diag_on", "sg", "doc_4k", 1, bad_pf)
        ok, summary = mdr.verify_and_summarize([rec_on])
        self.assertFalse(ok)
        self.assertIn("pf_inv=0", "\n".join(summary))

    def test_cli_round_trip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="tf_miss_diag_cli_") as td:
            d = Path(td)
            f_off = d / "off.err"
            f_on = d / "on.err"
            jl = d / "results.jsonl"
            f_off.write_text(SAMPLE_OFF_ERR, encoding="utf-8")
            f_on.write_text(SAMPLE_ON_ERR, encoding="utf-8")
            self.assertEqual(mdr.main(["miss_diag_report.py", "parse-run", "sg_s_off", "sg", "short_chat", "0", str(f_off), str(jl)]), 0)
            self.assertEqual(mdr.main(["miss_diag_report.py", "parse-run", "sg_s_on", "sg", "short_chat", "1", str(f_on), str(jl)]), 0)
            self.assertEqual(mdr.main(["miss_diag_report.py", "summarize", str(jl)]), 0)


class TestHygieneAndScripts(unittest.TestCase):
    def test_phone_script_bash_syntax(self) -> None:
        script = ROOT / "scripts" / "phone-miss-diag.sh"
        self.assertTrue(script.is_file())
        res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_no_bitcos_diag_in_new_files(self) -> None:
        for rel in (
            "engine/vulkan_m1/miss_diag.zig",
            "scripts/miss_diag_report.py",
            "scripts/phone-miss-diag.sh",
        ):
            txt = (ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("BITCOS_DIAG", txt, f"unexpected BITCOS_DIAG in {rel}")
            self.assertNotIn("TF_VK_BITCOS", txt, f"unexpected TF_VK_BITCOS in {rel}")
            self.assertNotIn("BitcosPipe", txt, f"unexpected BitcosPipe in {rel}")

    def test_vk_engine_diag_calls_are_gated(self) -> None:
        vk_txt = (ROOT / "engine" / "vulkan_m1" / "vk_engine.zig").read_text(encoding="utf-8")
        self.assertNotIn("TF_VK_BITCOS_DIAG", vk_txt)
        self.assertNotIn("BITCOS_DIAG", vk_txt)
        # Every direct `ec.diag.` call outside `ExpertCache` struct decl and `VkQwen4Engine` wrapper
        # methods (which check `if (!eng.ec.diag_on) return`) must be gated by `diag_on` or `diag_w`.
        lines = vk_txt.splitlines()
        for idx, line in enumerate(lines, start=1):
            if "ec.diag." not in line:
                continue
            window = "\n".join(lines[max(0, idx - 8) : idx])
            self.assertTrue(
                ("diag_on" in window) or ("diag_w" in window),
                f"potentially unguarded ec.diag call at vk_engine.zig:{idx}: {line.strip()}",
            )


if __name__ == "__main__":
    unittest.main()
