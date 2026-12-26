#!/usr/bin/env python3
"""Helper for scripts/phone-miss-diag.sh: prompt generation, log parsing, MISS_DIAG formatting, and SHA gate."""
from __future__ import annotations

import json
import re
import shutil
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


HEX_SHA_RE = re.compile(r"^[0-9a-f]{16,}$")


def safe_max_ctx(prompt_path: Path, max_tok: int, min_ctx: int) -> int:
    raw = prompt_path.read_text(encoding="utf-8")
    try:
        msgs = json.loads(raw)
        text = "\n".join(m.get("content", "") for m in msgs if isinstance(m, dict))
    except Exception:
        text = raw
    approx_words = len(re.findall(r"[A-Za-z]+|[0-9]|[^A-Za-z0-9\s]", text))
    tok_upper = max((len(text) + 2) // 3, int(approx_words * 1.45))
    need = tok_upper + max_tok + 1024
    rounded = ((need + 1023) // 1024) * 1024
    return max(min_ctx, min(32768, rounded))


def generate_prompts(
    out_dir: Path,
    prompt_short_ov: str,
    prompt_think_ov: str,
    prompt_doc4k_ov: str,
    max_tok_s: int,
    max_tok_t: int,
    max_tok_d: int,
    min_ctx_s: int,
    min_ctx_t: int,
    min_ctx_d: int,
) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if prompt_short_ov:
        shutil.copyfile(prompt_short_ov, out_dir / "prompt_short.json")
    else:
        short_msg = [{
            "role": "user",
            "content": (
                "Explain in three concise bullet points how Vulkan storage buffer alignment "
                "and subgroup reductions affect memory-bound compute shaders on mobile GPUs."
            ),
        }]
        (out_dir / "prompt_short.json").write_text(json.dumps(short_msg), encoding="utf-8")

    if prompt_think_ov:
        shutil.copyfile(prompt_think_ov, out_dir / "prompt_think.json")
    else:
        think_msg = [{
            "role": "user",
            "content": (
                "A cache holds 6,998 records averaging 736 KiB each across three 2,040 MiB buffers, "
                "plus 53 fixed records of 1,344 KiB in a fourth buffer. "
                "Compute the total MiB used, verify whether every buffer stays under 2,040 MiB under balanced placement, "
                "and show how many additional 736 KiB records fit inside a 5,000 MiB total budget."
            ),
        }]
        (out_dir / "prompt_think.json").write_text(json.dumps(think_msg), encoding="utf-8")

    if prompt_doc4k_ov:
        shutil.copyfile(prompt_doc4k_ov, out_dir / "prompt_doc4k.json")
    else:
        domains = [
            ("abyssal plains", "sediment transport", "turbidity currents", "continental rise"),
            ("hydrothermal vents", "chemosynthesis", "sulfide chimneys", "mid-ocean ridge"),
            ("thermohaline circulation", "deep water formation", "salinity gradients", "heat transport"),
            ("carbonate compensation", "pelagic ooze", "calcite dissolution", "bathymetry"),
            ("mesoscale eddies", "baroclinic instability", "geostrophic balance", "pycnocline tilt"),
            ("internal tides", "topographic scattering", "diapycnal mixing", "abyssal stratification"),
        ]
        sections = []
        for i in range(1, 49):
            d = domains[(i - 1) % len(domains)]
            sections.append(
                f"Section {i:02d}: Autonomous glider transect {200 + i} surveyed {d[0]} to quantify how {d[1]} "
                f"couples with {d[2]} along the {d[3]}. Conductivity, temperature, and pressure sensors logged "
                f"hourly profiles at station S-{400 + i} across depths from 400 m to 3,600 m, showing steady "
                f"seasonal stratification, reproducible acoustic backscatter, and bounded boundary-layer mixing."
            )
        doc_prompt = (
            "Read the 48 technical survey notes below and answer in two sentences: "
            "(1) which station code corresponds to Section 35, and (2) which transect number corresponds to Section 46.\n\n"
            + "\n".join(sections)
        )
        (out_dir / "prompt_doc4k.json").write_text(
            json.dumps([{"role": "user", "content": doc_prompt}]), encoding="utf-8"
        )

    ctx_map = {
        "short_chat": safe_max_ctx(out_dir / "prompt_short.json", max_tok_s, min_ctx_s),
        "think_high": safe_max_ctx(out_dir / "prompt_think.json", max_tok_t, min_ctx_t),
        "doc_4k": safe_max_ctx(out_dir / "prompt_doc4k.json", max_tok_d, min_ctx_d),
    }
    (out_dir / "ctx_plan.json").write_text(json.dumps(ctx_map, indent=2), encoding="utf-8")
    return ctx_map


def parse_err_text(
    label: str,
    suite: str,
    workload: str,
    diag_enabled: int,
    txt: str,
    err_path: str = "",
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "label": label,
        "suite": suite,
        "workload": workload,
        "diag": int(diag_enabled),
        "err_file": err_path,
        "ready_rss_mb": None,
        "cache_mb": None,
        "prefill_tokens": 0,
        "prefill_ms": 0,
        "read_tps": 0.0,
        "prefill_expert_loads": 0,
        "generated": 0,
        "decode_ms": 0,
        "answer_tps": 0.0,
        "mtp_acc": "NA",
        "decode_steps": 0,
        "hits": 0,
        "misses": 0,
        "decode_misses": 0,
        "misses_per_step": 0.0,
        "logits_sha": "missing",
        "peak_rss_mb": None,
        "peak_hwm_mb": None,
        "peak_pss_mb": None,
        "temp_before_c": "NA",
        "temp_after_c": "NA",
        "rc": -1,
        "diag_prefill": {},
        "diag_decode": {},
        "engine_miss_diag_lines": [],
    }
    m = re.search(r"VK_ENGINE_READY[^\n]*?cache_mb=(\d+)\s+rss_mb=(\d+)", txt)
    if m:
        rec["cache_mb"] = int(m.group(1))
        rec["ready_rss_mb"] = int(m.group(2))

    m = re.search(
        r"VK_CHAT_PROFILE[^\n]*?prefill_tokens=(\d+)[^\n]*?prefill_ms=(\d+)\s+prefill_tps=([0-9.]+)"
        r"(?:[^\n]*?prefill_expert_loads=(\d+))?",
        txt,
    )
    if m:
        rec["prefill_tokens"] = int(m.group(1))
        rec["prefill_ms"] = int(m.group(2))
        rec["read_tps"] = float(m.group(3))
        rec["prefill_expert_loads"] = int(m.group(4)) if m.group(4) is not None else 0

    m = re.search(
        r"VK_CHAT_DONE\s+generated=(\d+)\s+decode_ms=(\d+)\s+\(([0-9.]+)\s+tok/s\)\s+"
        r"mtp_acc=(\d+)/(\d+)\s+hits=(\d+)\s+misses=(\d+)\s+logits_sha=([0-9a-fA-F]+)",
        txt,
    )
    if m:
        rec["generated"] = int(m.group(1))
        rec["decode_ms"] = int(m.group(2))
        rec["answer_tps"] = float(m.group(3))
        mtp_acc_n, mtp_draft_n = int(m.group(4)), int(m.group(5))
        rec["mtp_acc"] = f"{mtp_acc_n}/{mtp_draft_n}"
        rec["decode_steps"] = mtp_draft_n if mtp_draft_n > 0 else rec["generated"]
        rec["hits"] = int(m.group(6))
        rec["misses"] = int(m.group(7))
        rec["decode_misses"] = max(0, rec["misses"] - rec["prefill_expert_loads"])
        rec["misses_per_step"] = (
            round(rec["decode_misses"] / rec["decode_steps"], 2) if rec["decode_steps"] > 0 else 0.0
        )
        rec["logits_sha"] = m.group(8).lower()

    for dm in re.finditer(r"VK_MISS_DIAG\s+phase=(\w+)([^\n]*)", txt):
        phase = dm.group(1)
        kv: dict[str, int | float] = {}
        for k, v in re.findall(r"([a-z0-9_]+)=([0-9.]+)", dm.group(2)):
            kv[k] = float(v) if "." in v else int(v)
        if phase == "prefill":
            rec["diag_prefill"] = kv
        elif phase == "decode":
            rec["diag_decode"] = kv

    for sm in re.finditer(r"^(MISS_DIAG\s+dec\[[^\n]+)$", txt, flags=re.MULTILINE):
        rec["engine_miss_diag_lines"].append(sm.group(1).strip())

    m = re.search(
        r"PHONE_MEM_PEAK\s+peak_rss_kb=(\d+)\s+peak_hwm_kb=(\d+)\s+peak_pss_kb=(\d+)\s+rc=(-?\d+)",
        txt,
    )
    if m:
        rec["peak_rss_mb"] = round(int(m.group(1)) / 1024.0, 1)
        rec["peak_hwm_mb"] = round(int(m.group(2)) / 1024.0, 1)
        rec["peak_pss_mb"] = round(int(m.group(3)) / 1024.0, 1)
        rec["rc"] = int(m.group(4))

    m = re.search(r"PHONE_TEMP\s+before_c=(\S+)\s+after_c=(\S+)", txt)
    if m:
        rec["temp_before_c"], rec["temp_after_c"] = m.group(1), m.group(2)

    return rec


def format_run_lines(rec: dict[str, Any]) -> list[str]:
    lines = [
        f"MISS_RUN   {rec['label']:32s} diag={rec['diag']} "
        f"read={rec['read_tps']:6.2f} ({rec['prefill_tokens']}t) "
        f"ans={rec['answer_tps']:6.2f} ({rec['generated']}t mtp={rec['mtp_acc']}) "
        f"ready_rss={rec['ready_rss_mb']}MB max_rss={rec['peak_rss_mb']}MB cache_mb={rec['cache_mb']} "
        f"miss/step={rec['misses_per_step']:.2f} "
        f"temp={rec['temp_before_c']}->{rec['temp_after_c']}C sha={rec['logits_sha']} rc={rec['rc']}"
    ]
    dd = rec["diag_decode"]
    dp = rec["diag_prefill"]
    if dd or dp:
        lines.append(
            f"MISS_DIAG  {rec['label']:32s} "
            f"dec[io={dd.get('io_per_load_ms', 0.0):.3f} dec={dd.get('decode_per_load_ms', 0.0):.3f} "
            f"stg={dd.get('stage_per_load_ms', 0.0):.3f} blk/m={dd.get('block_per_miss_ms', 0.0):.3f}ms "
            f"tot_blk={dd.get('total_block_ms', dd.get('demand_block_ms', 0.0)):.1f}ms "
            f"bgw={dd.get('bg_wait_ms', 0.0):.1f}ms bg_work={dd.get('bg_work_ms', 0.0):.1f}ms "
            f"pf(land/late/skip/iss/hit)="
            f"{int(dd.get('pf_landed', 0))}/{int(dd.get('pf_late', 0))}/"
            f"{int(dd.get('pf_skipped_busy', 0))}/{int(dd.get('pf_issued', 0))}/{int(dd.get('pf_hits', 0))}] "
            f"pre[io={dp.get('io_per_load_ms', 0.0):.3f} dec={dp.get('decode_per_load_ms', 0.0):.3f} "
            f"stg={dp.get('stage_per_load_ms', 0.0):.3f} blk/m={dp.get('block_per_miss_ms', 0.0):.3f}ms "
            f"tot_blk={dp.get('total_block_ms', dp.get('demand_block_ms', 0.0)):.1f}ms "
            f"bgw={dp.get('bg_wait_ms', 0.0):.1f}ms bg_work={dp.get('bg_work_ms', 0.0):.1f}ms]"
        )
    return lines


def _med(vals: list[float | int | None]) -> float:
    clean = [float(x) for x in vals if x is not None]
    return statistics.median(clean) if clean else 0.0


def verify_and_summarize(rows: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    groups: dict[tuple[str, str], dict[int, list[dict[str, Any]]]] = defaultdict(lambda: {0: [], 1: []})
    for r in rows:
        d = 1 if int(r.get("diag", 0)) != 0 else 0
        groups[(r["suite"], r["workload"])][d].append(r)

    all_ok = bool(rows)
    out: list[str] = []
    if not rows:
        out.append("FAIL: no run records found")
        return False, out

    for (suite, wl), by_diag in sorted(groups.items()):
        off_list = by_diag[0]
        on_list = by_diag[1]
        if not on_list:
            out.append(f"FAIL {suite}/{wl}: missing diag=on run")
            all_ok = False
            continue

        rc_ok = all(r.get("rc") == 0 for r in off_list + on_list)
        on_shas = {r.get("logits_sha", "missing") for r in on_list}
        off_shas = {r.get("logits_sha", "missing") for r in off_list}
        sha_valid = len(on_shas) == 1 and bool(HEX_SHA_RE.match(next(iter(on_shas))))
        sha_pair_ok = (not off_list) or (off_shas == on_shas)

        off_silent_ok = all(
            not r.get("diag_prefill")
            and not r.get("diag_decode")
            and not r.get("engine_miss_diag_lines")
            for r in off_list
        )
        on_present_ok = all(
            bool(r.get("diag_prefill"))
            and bool(r.get("diag_decode"))
            and bool(r.get("engine_miss_diag_lines"))
            for r in on_list
        )
        pf_accounting_ok = all(
            int(r["diag_decode"].get("pf_landed", 0)) + int(r["diag_decode"].get("pf_late", 0))
            == int(r["diag_decode"].get("pf_issued", 0))
            and int(r["diag_prefill"].get("pf_landed", 0)) + int(r["diag_prefill"].get("pf_late", 0))
            == int(r["diag_prefill"].get("pf_issued", 0))
            for r in on_list
            if r.get("diag_decode") and r.get("diag_prefill")
        )

        dd_io = _med([r["diag_decode"].get("io_per_load_ms", 0.0) for r in on_list])
        dd_dec = _med([r["diag_decode"].get("decode_per_load_ms", 0.0) for r in on_list])
        dd_stg = _med([r["diag_decode"].get("stage_per_load_ms", 0.0) for r in on_list])
        dd_blk = _med([r["diag_decode"].get("block_per_miss_ms", 0.0) for r in on_list])
        dd_tot = _med([r["diag_decode"].get("total_block_ms", 0.0) for r in on_list])
        dd_bgw = _med([r["diag_decode"].get("bg_wait_ms", 0.0) for r in on_list])
        dd_bgwk = _med([r["diag_decode"].get("bg_work_ms", 0.0) for r in on_list])
        dd_land = _med([r["diag_decode"].get("pf_landed", 0) for r in on_list])
        dd_late = _med([r["diag_decode"].get("pf_late", 0) for r in on_list])
        dd_skip = _med([r["diag_decode"].get("pf_skipped_busy", 0) for r in on_list])
        dd_iss = _med([r["diag_decode"].get("pf_issued", 0) for r in on_list])
        dd_hit = _med([r["diag_decode"].get("pf_hits", 0) for r in on_list])

        dp_io = _med([r["diag_prefill"].get("io_per_load_ms", 0.0) for r in on_list])
        dp_dec = _med([r["diag_prefill"].get("decode_per_load_ms", 0.0) for r in on_list])
        dp_stg = _med([r["diag_prefill"].get("stage_per_load_ms", 0.0) for r in on_list])
        dp_blk = _med([r["diag_prefill"].get("block_per_miss_ms", 0.0) for r in on_list])
        dp_tot = _med([r["diag_prefill"].get("total_block_ms", 0.0) for r in on_list])
        dp_bgw = _med([r["diag_prefill"].get("bg_wait_ms", 0.0) for r in on_list])
        dp_bgwk = _med([r["diag_prefill"].get("bg_work_ms", 0.0) for r in on_list])

        for tag, lst in [("diag_off", off_list), ("diag_on", on_list)]:
            if not lst:
                continue
            out.append(
                f"  {suite}/{wl:10s} [{tag:8s}] "
                f"read={_med([r['read_tps'] for r in lst]):6.2f} "
                f"ans={_med([r['answer_tps'] for r in lst]):6.2f} "
                f"ready_rss={_med([r['ready_rss_mb'] for r in lst]):6.1f}MB "
                f"max_rss={_med([r['peak_rss_mb'] for r in lst]):6.1f}MB "
                f"cache_mb={_med([r['cache_mb'] for r in lst]):5.0f} "
                f"miss/step={_med([r['misses_per_step'] for r in lst]):5.2f} "
                f"sha={','.join(sorted({r['logits_sha'] for r in lst}))}"
            )

        out.append(
            f"  MISS_DIAG {suite}/{wl:10s} "
            f"dec[io={dd_io:.3f} dec={dd_dec:.3f} stg={dd_stg:.3f} blk/m={dd_blk:.3f}ms "
            f"tot_blk={dd_tot:.1f}ms bgw={dd_bgw:.1f}ms bg_work={dd_bgwk:.1f}ms "
            f"pf(land/late/skip/iss/hit)={dd_land:.0f}/{dd_late:.0f}/{dd_skip:.0f}/{dd_iss:.0f}/{dd_hit:.0f}] "
            f"pre[io={dp_io:.3f} dec={dp_dec:.3f} stg={dp_stg:.3f} blk/m={dp_blk:.3f}ms "
            f"tot_blk={dp_tot:.1f}ms bgw={dp_bgw:.1f}ms bg_work={dp_bgwk:.1f}ms]"
        )

        ok = rc_ok and sha_valid and sha_pair_ok and off_silent_ok and on_present_ok and pf_accounting_ok
        if not ok:
            all_ok = False
        sha_status = (
            f"MATCH({next(iter(on_shas))})"
            if (sha_valid and sha_pair_ok and off_list)
            else (f"OK({next(iter(on_shas))})" if sha_valid else "INVALID_OR_MISMATCH")
        )
        out.append(
            f"MISS_DIAG_GATE {suite}/{wl:10s}: sha={sha_status} "
            f"off_silent={int(off_silent_ok)} on_diag={int(on_present_ok)} "
            f"pf_inv={int(pf_accounting_ok)} rc_ok={int(rc_ok)} -> {'PASS' if ok else 'FAIL'}"
        )

    return all_ok, out


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("usage: miss_diag_report.py <gen-prompts|parse-run|summarize> ...", file=sys.stderr)
        return 2
    cmd = argv[1]
    if cmd == "gen-prompts":
        if len(argv) != 12:
            print("gen-prompts expects 10 args", file=sys.stderr)
            return 2
        generate_prompts(
            Path(argv[2]),
            argv[3],
            argv[4],
            argv[5],
            int(argv[6]),
            int(argv[7]),
            int(argv[8]),
            int(argv[9]),
            int(argv[10]),
            int(argv[11]),
        )
        return 0
    if cmd == "parse-run":
        if len(argv) != 8:
            print("parse-run expects 6 args", file=sys.stderr)
            return 2
        label, suite, workload, diag_flag, err_path, jsonl_path = argv[2:8]
        txt = Path(err_path).read_text(encoding="utf-8", errors="replace")
        rec = parse_err_text(label, suite, workload, int(diag_flag), txt, err_path=err_path)
        with open(jsonl_path, "a", encoding="utf-8") as jf:
            jf.write(json.dumps(rec) + "\n")
        for line in format_run_lines(rec):
            print(line)
        return 0
    if cmd == "summarize":
        if len(argv) != 3:
            print("summarize expects 1 arg (jsonl_path)", file=sys.stderr)
            return 2
        rows = [
            json.loads(line)
            for line in Path(argv[2]).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        ok, lines = verify_and_summarize(rows)
        for line in lines:
            print(line)
        return 0 if ok else 1
    print(f"unknown subcommand: {cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
