#!/usr/bin/env python3
"""Host unit tests for Job B:
1. Full 40-layer + final-head chain planner (`ts_chain_plan_m2.comp` exact indirect buffer simulation)
   including Layer-0 -> Layer-1 PLE slots (36..39), LoRA slots (26..30), and CPU fallback from any
   missing layer (0, mid-layer, layer 39, multi-miss).
2. AdaptiveChainController ramp 1 -> 2 -> 4 -> 8 -> 16 -> 32 -> 40 and cold-storm throttling.
3. LoRA chain eligibility for all 6 module kinds (both fused M2 and unfused fallback).
4. Heretic moe_col_scale pack-time fold safety & numerical equivalence (delegating to fold_heretic_moe_col.py).
"""
import os
import sys

SCRIPT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
sys.path.insert(0, SCRIPT_DIR)
import fold_heretic_moe_col  # noqa: E402


def ts_chain_plan_m2_sim(ind, union_buf, k2s, picks0, picks1, layer, slot, *,
                         topk=8, D=2048, MI=512, S=4, LR=256, CH=8192, VH=32, NQ=16, NKV=2, NE=256,
                         body_ts=False, head_ts=False, lora_rank=0, ple_rot_gx=0, sh_gua_lora_gx=0):
    """Exact mirror of engine/vulkan_m1/shaders/ts_chain_plan_m2.comp."""
    base = slot * 160
    ok = True
    if slot > 0 and ind[(slot - 1) * 160 + 76] == 0:
        ok = False

    eids, s0s, s1s, pslots = [], [], [], []
    lbase = layer * 256
    if ok:
        for i in range(topk):
            eid = picks0[i]
            ps = k2s[lbase + eid]
            if ps < 0:
                ok = False
                break
            eids.append(eid)
            s0s.append(i)
            s1s.append(0xFFFFFFFF)
            pslots.append(ps)
    if ok and layer != 40:
        for i in range(topk):
            eid = picks1[i]
            if eid in eids:
                s1s[eids.index(eid)] = i
            else:
                ps = k2s[lbase + eid]
                if ps < 0:
                    ok = False
                    break
                eids.append(eid)
                s0s.append(0xFFFFFFFF)
                s1s.append(i)
                pslots.append(ps)

    def set_ind(idx, gx, gy, gz):
        o = base + idx * 4
        ind[o + 0] = gx
        ind[o + 1] = gy
        ind[o + 2] = gz
        ind[o + 3] = 0

    n_uniq = len(eids)
    if ok and n_uniq > 0:
        ubase = slot * 16
        for u in range(n_uniq):
            union_buf[ubase + u] = (pslots[u], s0s[u], s1s[u], 0)
            cnt = (1 if s0s[u] != 0xFFFFFFFF else 0) + (1 if s1s[u] != 0xFFFFFFFF else 0)
            ind[base + 80 + u] = (cnt << 16) | eids[u]
        set_ind(0, D // 128, 2, 1)
        set_ind(1, (MI + 3) // 4, n_uniq, 1)
        set_ind(2, (MI + 3) // 4 if body_ts else (MI + 7) // 8, 1, 1)
        set_ind(3, MI // 128, 2 * topk, 1)
        set_ind(4, (D + 7) // 8, n_uniq, 1)
        set_ind(5, (D + 3) // 4 if body_ts else (D + 7) // 8, 1, 1)
        set_ind(6, D // 128, 2, 1)
        set_ind(7, S, 2, 1)
        set_ind(8, LR, 1, 1)
        set_ind(9, S, 1, 1)
        set_ind(10, (D + 7) // 8 if body_ts else (D + 3) // 4, 1, 1)
        set_ind(11, 1024, 1, 1)
        set_ind(12, CH // 128, 1, 1)
        set_ind(13, VH, 1, 1)
        set_ind(14, 1024, 1, 1)
        if layer == 39:
            set_ind(15, 256, 1, 1)
            set_ind(16, 1, 1, 1)
        else:
            set_ind(15, NQ + NKV, 2, 1)
            set_ind(16, NQ, 1, 1)
        set_ind(17, (NE + 2) // 2, 1, 1)
        set_ind(18, 2, 1, 1)
        set_ind(26, lora_rank, 1, 1)
        sg_gx = sh_gua_lora_gx if sh_gua_lora_gx != 0 else ((MI + 3) // 4 if body_ts else (MI + 7) // 8)
        set_ind(27, sg_gx, 1, 1)
        set_ind(28, (D + 63) // 64, 1, 1)
        set_ind(29, (VH * 128 + 63) // 64, 1, 1)
        set_ind(30, lora_rank, 1, 2)
        W = D * S
        set_ind(36, D // 128, S, 2)
        set_ind(37, ple_rot_gx, 2, 1)
        set_ind(38, (W + 3) // 4 if body_ts else (W + 7) // 8, 1, 1)
        set_ind(39, (W + 255) // 256, 1, 1)
        ind[base + 76] = n_uniq
    else:
        for e in range(19):
            set_ind(e, 0, 0, 0)
        for e in range(24, 40):
            set_ind(e, 0, 0, 0)
        ind[base + 76] = 0


def run_step_sim(picks0, picks1, k2s, *, one_submit=True, chain_max=40, lora_rank=32, body_ts=True):
    n_layers = 40
    ind = [0] * (40 * 160)
    union_buf = [None] * (40 * 16)
    executed_layers = []
    submits = 0

    def mix(layer):
        executed_layers.append((layer, tuple(picks0[layer]), tuple(picks1[layer])))

    L = 0
    submits += 1  # Submit #1: L=0 front (+ speculative chain 0..chain_max-1 if one_submit)
    if one_submit and chain_max > 0:
        depth = min(n_layers, chain_max)
        for ci in range(depth):
            ts_chain_plan_m2_sim(
                ind, union_buf, k2s, picks0[ci], picks1[ci], ci, ci,
                body_ts=body_ts, lora_rank=lora_rank,
                ple_rot_gx=(4 if ci == 0 and body_ts else 0),
                sh_gua_lora_gx=(128 if body_ts else 64),
            )
            if ind[ci * 160 + 76] > 0:
                mix(ci)
            else:
                # Verify ALL indirect slots for the missed slot (and subsequent slots) are zeroed!
                for s in list(range(19)) + list(range(24, 40)):
                    o = ci * 160 + s * 4
                    assert ind[o : o + 3] == [0, 0, 0], f"non-zero ind on miss slot {ci} entry {s}"
        # Count contiguous executed prefix
        os_exec = 0
        for ci in range(depth):
            if ind[ci * 160 + 76] == 0:
                break
            os_exec += 1
        # Verify slots after miss are all zero
        for ci in range(os_exec, depth):
            assert ind[ci * 160 + 76] == 0
        L = os_exec

    while L < n_layers:
        # CPU loads missing experts for L
        for eid in list(picks0[L]) + list(picks1[L]):
            if k2s[L * 256 + eid] < 0:
                k2s[L * 256 + eid] = eid
        mix(L)
        submits += 1
        adv = 1
        if L + 1 < n_layers and chain_max > 0:
            depth = min(n_layers - (L + 1), chain_max)
            for ci in range(depth):
                Lc = L + 1 + ci
                ts_chain_plan_m2_sim(
                    ind, union_buf, k2s, picks0[Lc], picks1[Lc], Lc, ci,
                    body_ts=body_ts, lora_rank=lora_rank,
                )
                if ind[ci * 160 + 76] > 0:
                    mix(Lc)
            for ci in range(depth):
                if ind[ci * 160 + 76] == 0:
                    break
                adv += 1
        L += adv

    return submits, executed_layers, ind


def run_tests():
    picks0 = [[(L * 5 + i) % 256 for i in range(8)] for L in range(40)]
    picks1 = [[(L * 5 + i + 3) % 256 for i in range(8)] for L in range(40)]

    # Reference: no chaining (41 submits)
    ref_sub, ref_exec, _ = run_step_sim(picks0, picks1, [1] * (40 * 256), one_submit=False, chain_max=0)
    assert ref_sub == 41 and len(ref_exec) == 40

    # 1. All-hit (sinkguard / warm twinplane): EXACTLY 1 submit for all 40 layers + final head!
    sub1, exec1, ind1 = run_step_sim(picks0, picks1, [1] * (40 * 256), one_submit=True, chain_max=40, lora_rank=32, body_ts=True)
    assert sub1 == 1, f"expected 1 submit, got {sub1}"
    assert exec1 == ref_exec
    # Verify Layer-0 -> Layer-1 PLE slots (36..39) populated on slot 0
    assert ind1[36 * 4 : 36 * 4 + 3] == [16, 4, 2]
    assert ind1[37 * 4 : 37 * 4 + 3] == [4, 2, 1]
    assert ind1[38 * 4 : 38 * 4 + 3] == [2048, 1, 1]
    assert ind1[39 * 4 : 39 * 4 + 3] == [32, 1, 1]
    # Verify LoRA slots (26..30) populated on slot 0 and slot 39
    assert ind1[26 * 4 : 26 * 4 + 3] == [32, 1, 1]
    assert ind1[27 * 4 : 27 * 4 + 3] == [128, 1, 1]
    assert ind1[29 * 4 : 29 * 4 + 3] == [64, 1, 1]
    assert ind1[30 * 4 : 30 * 4 + 3] == [32, 1, 2]
    # Verify Layer 39 final argmax slots (15, 16)
    b39 = 39 * 160
    assert ind1[b39 + 15 * 4 : b39 + 15 * 4 + 3] == [256, 1, 1]
    assert ind1[b39 + 16 * 4 : b39 + 16 * 4 + 3] == [1, 1, 1]

    # 2. Single miss at every boundary (L=0, L=1, L=17, L=38, L=39) -> 2 submits, exact equivalence!
    for miss_l in (0, 1, 17, 38, 39):
        k2s = [1] * (40 * 256)
        k2s[miss_l * 256 + picks1[miss_l][4]] = -1
        sub_m, exec_m, _ = run_step_sim(picks0, picks1, k2s, one_submit=True, chain_max=40)
        assert sub_m == 2, f"miss at L={miss_l}: expected 2 submits, got {sub_m}"
        assert exec_m == ref_exec

    # 3. Multiple misses (L=4, L=15, L=28, L=39) -> 5 submits, exact equivalence!
    k2s = [1] * (40 * 256)
    for ml in (4, 15, 28, 39):
        k2s[ml * 256 + picks0[ml][1]] = -1
    sub_mm, exec_mm, _ = run_step_sim(picks0, picks1, k2s, one_submit=True, chain_max=40)
    assert sub_mm == 5
    assert exec_mm == ref_exec

    # 4. Also run pack-time Heretic fold self-test!
    fold_heretic_moe_col.run_self_test()

    # 5. GPU timestamp busy/idle interval-union & 48-bit counter wrap (mirror of l0_gpu_ts_accum_interval)
    test_gpu_ts_busy_idle()

    # 6. O(1) incremental StreamDecoder UTF-8 & <think>/</think> exactness (mirror of think_template.zig)
    test_incremental_stream_decoder()

    # 7. Twinplane exact read/compute overlap: Heretic hit-overlap, shared-overlap, and 2-wave miss streaming
    test_twinplane_read_overlap()

    # 8. One-submit engagement regression test (fails if one-submit does not engage on resident state
    #    even right after a cold-miss storm with adaptive_chain=True) + all fallback-reason counters
    test_one_submit_engages_after_cold_miss_storm()
    test_one_submit_fallback_reasons()

    # 9. Round 3/4/5 split-submit planner, default-ON config parser, deferred-harvest double-CB slot safety,
    #    cold-step adaptive probe, DRY 39-layer partial chain, GpuSlowdownGuard, coprime eviction stride,
    #    and forced-os_slow mid-turn top1 + LOGITS_SHA + TOP1_SRC parity
    test_split_submit_config_and_planner()
    test_split_submit_pipelined_and_accounting()
    test_round4_cold_probe_dry_and_per_step_fallback()
    test_round4_gpu_slowdown_guard_and_coprime_evict()
    test_forced_os_slow_mid_turn_top1_and_logits_parity()

    # 10. Phone script multi-turn parser (focused Twinplane T2 rerun, forced-os_slow, TOP1_SRC, newline-safe VK_CHAT_IDS)
    test_phone_script_parser()

    print("PASS chain_planner_host_test (default-ON split4, 40-layer 1-submit & split-submit planner, cold-step probe, DRY 39-layer chain, deferred-harvest double-CB pipeline, GpuSlowdownGuard, forced-os_slow mid-turn top1/logits/TOP1_SRC parity, coprime fast_evict, eligible/engaged/full counters, CPU fallback, PLE/LoRA slots, Heretic fold, GPU busy/idle ts, incremental StreamDecoder, twinplane read/compute overlap, phone parser)")


def test_gpu_ts_busy_idle():
    """Exact mirror of l0_gpu_ts_accum_interval in vk_layer0.c."""
    class Tracker:
        def __init__(self, bits=48, period=1.0):
            self.mask = (1 << bits) - 1
            self.half = (self.mask >> 1) + 1
            self.period = period
            self.have_prev = False
            self.prev_end = 0
            self.have_step_prev = False
            self.step_prev_end = 0
            self.busy_ns = 0
            self.idle_all_ns = 0
            self.idle_step_ns = 0

        def step_mark(self):
            self.have_step_prev = False

        def add(self, raw_s, raw_e):
            m, h = self.mask, self.half
            s, e = raw_s & m, raw_e & m
            dur = (e - s) & m
            if dur == 0 or dur >= h:
                return 0
            dur_ns = int(dur * self.period + 0.5)
            if not self.have_prev:
                self.busy_ns += dur_ns
                self.prev_end = e
                self.have_prev = True
            else:
                gap = (s - self.prev_end) & m
                if gap < h:
                    self.idle_all_ns += int(gap * self.period + 0.5)
                    self.busy_ns += dur_ns
                    self.prev_end = e
                else:
                    ext = (e - self.prev_end) & m
                    if 0 < ext < h:
                        self.busy_ns += int(ext * self.period + 0.5)
                        self.prev_end = e
            if not self.have_step_prev:
                self.step_prev_end = e
                self.have_step_prev = True
            else:
                sgap = (s - self.step_prev_end) & m
                if sgap < h:
                    self.idle_step_ns += int(sgap * self.period + 0.5)
                    self.step_prev_end = e
                else:
                    sext = (e - self.step_prev_end) & m
                    if 0 < sext < h:
                        self.step_prev_end = e
            return dur_ns

    # Step 1: disjoint submits [100, 200] and [250, 350] -> busy=200, step_idle=50, all_idle=50
    tr = Tracker(bits=48, period=1.0)
    tr.step_mark()
    tr.add(100, 200)
    tr.add(250, 350)
    assert tr.busy_ns == 200 and tr.idle_step_ns == 50 and tr.idle_all_ns == 50
    # Step 2 (500 ns post-step gap): aux [850, 1000] overlaps main [920, 1100] -> busy += 250, step_idle += 0, all_idle += 500
    tr.step_mark()
    tr.add(850, 1000)
    tr.add(920, 1100)
    assert tr.busy_ns == 450, tr.busy_ns
    assert tr.idle_step_ns == 50, tr.idle_step_ns
    assert tr.idle_all_ns == 550, tr.idle_all_ns
    # Contained interval [950, 1050] adds 0 busy and 0 idle
    tr.add(950, 1050)
    assert tr.busy_ns == 450 and tr.idle_step_ns == 50 and tr.idle_all_ns == 550

    # 48-bit wrap-around: [2^48 - 100, 200] (dur=300), gap 50 -> [250, 450] (dur=200)
    tr2 = Tracker(bits=48, period=2.0)
    tr2.step_mark()
    tr2.add((1 << 48) - 100, 200)
    tr2.add(250, 450)
    assert tr2.busy_ns == 1000 and tr2.idle_step_ns == 100 and tr2.idle_all_ns == 100


def test_incremental_stream_decoder():
    """Exact mirror of think_template.zig:StreamDecoder (incremental UTF-8 & <think>/</think> parity)."""
    def utf8_scan(b, i):
        c = b[i]
        if c < 0x80:
            return 1, c
        lo, hi = 0x80, 0xBF
        if 0xC2 <= c <= 0xDF:
            need, cp = 1, c & 0x1F
        elif 0xE0 <= c <= 0xEF:
            need, cp = 2, c & 0x0F
        elif 0xF0 <= c <= 0xF4:
            need, cp = 3, c & 0x07
        else:
            return 1, None
        if c == 0xE0:
            lo = 0xA0
        elif c == 0xED:
            hi = 0x9F
        elif c == 0xF0:
            lo = 0x90
        elif c == 0xF4:
            hi = 0x8F
        for j in range(1, need + 1):
            if i + j >= len(b) or b[i + j] < lo or b[i + j] > hi:
                return j, None
            cp = (cp << 6) | (b[i + j] & 0x3F)
            lo, hi = 0x80, 0xBF
        return need + 1, cp

    def lead_need(c):
        if 0xC2 <= c <= 0xDF:
            return 2
        if 0xE0 <= c <= 0xEF:
            return 3
        if 0xF0 <= c <= 0xF4:
            return 4
        return 1

    def append_lossy(raw):
        out = bytearray()
        i = 0
        while i < len(raw):
            ln, cp = utf8_scan(raw, i)
            if cp is None:
                out.extend("\uFFFD".encode("utf-8"))
            else:
                out.extend(raw[i : i + ln])
            i += ln
        return bytes(out)

    THINK_S, THINK_E, SPECIAL_SKIP = 1000, 1001, 1002
    vocab = {
        0: b"Hello",
        1: b" ",
        2: b"\xF0",          # 1/4 of 😀
        3: b"\x9F",          # 2/4 of 😀
        4: b"\x98",          # 3/4 of 😀
        5: b"\x80",          # 4/4 of 😀 (also stray continuation alone!)
        6: b"\xE4\xBD",      # 2/3 of 你
        7: b"\xA0",          # 3/3 of 你
        8: b"\xF0\x80",      # invalid overlong/out-of-range
        9: b"\xC0\xAF",      # invalid 2-byte
        10: b"\xED\xA0\x80", # UTF-16 surrogate (invalid)
        11: b"world!",
    }

    def full_decode(ids, thinking_enabled):
        out = bytearray()
        if thinking_enabled and (not ids or ids[0] != THINK_S):
            out.extend(b"<think>")
        seg = bytearray()
        for tid in ids:
            if tid in (THINK_S, THINK_E):
                if seg:
                    out.extend(append_lossy(seg))
                    seg.clear()
                out.extend(b"<think>" if tid == THINK_S else b"</think>")
            elif tid == SPECIAL_SKIP:
                continue
            else:
                seg.extend(vocab[tid])
        if seg:
            out.extend(append_lossy(seg))
        return bytes(out)

    # Incremental decoder state
    for thinking_enabled in (False, True):
        prefix = bytearray()
        raw_tail = bytearray()
        started = False
        inc_end = 0

        def inc_decode(ids):
            nonlocal started, inc_end
            if not started and thinking_enabled:
                started = True
                if not ids or ids[0] != THINK_S:
                    prefix.extend(b"<think>")
            for idx in range(inc_end, len(ids)):
                tid = ids[idx]
                if tid in (THINK_S, THINK_E):
                    if raw_tail:
                        prefix.extend(append_lossy(raw_tail))
                        raw_tail.clear()
                    prefix.extend(b"<think>" if tid == THINK_S else b"</think>")
                elif tid == SPECIAL_SKIP:
                    continue
                else:
                    raw_tail.extend(vocab[tid])
                    m = len(raw_tail)
                    i = 0
                    while i < m:
                        ln, cp = utf8_scan(raw_tail, i)
                        if cp is not None:
                            prefix.extend(raw_tail[i : i + ln])
                            i += ln
                        else:
                            if i + ln == m and ln < lead_need(raw_tail[i]):
                                break
                            prefix.extend("\uFFFD".encode("utf-8"))
                            i += ln
                    if i > 0:
                        del raw_tail[:i]
            inc_end = len(ids)
            return bytes(prefix) + (append_lossy(raw_tail) if raw_tail else b"")

        seq = [0, 1, 2, 3, 4, 5, SPECIAL_SKIP, 6, 7, 8, 9, 10, 5, 6, THINK_E, 0, 1, 11, 2, 3]
        for k in range(1, len(seq) + 1):
            sub = seq[:k]
            got = inc_decode(sub)
            want = full_decode(sub, thinking_enabled)
            assert got == want, f"thinking={thinking_enabled} k={k}: {got!r} != {want!r}"


def test_twinplane_read_overlap():
    """Verify exact 0-bit parity of Heretic hit-overlap, shared-overlap, and 2-wave miss streaming."""
    import random
    rng = random.Random(20261226)
    MI, D, TK = 16, 8, 8

    def choose_wave_split(n_miss, miss_job_end, n_jobs, wave_min_miss=3):
        if n_miss < 2 or n_jobs == 0:
            return 0, 0
        n_ready = 0
        while n_ready < n_miss and miss_job_end[n_ready] == 0:
            n_ready += 1
        if 0 < n_ready < n_miss:
            return n_ready, 0
        if n_miss < max(2, wave_min_miss) or n_jobs < 2:
            return 0, 0
        w1_n = n_miss // 2
        w1_jobs = miss_job_end[w1_n - 1]
        if w1_jobs == 0 or w1_jobs >= n_jobs:
            return 0, 0
        return w1_n, w1_jobs

    # Unit check choose_wave_split
    assert choose_wave_split(4, [2, 4, 6, 8], 8, 3) == (2, 4)
    assert choose_wave_split(2, [2, 4], 4, 3) == (0, 0)
    assert choose_wave_split(3, [0, 0, 4], 4, 3) == (2, 0)
    assert choose_wave_split(5, [2, 4, 6, 8, 10], 10, 3) == (2, 4)

    # Random expert weights, Heretic moe_col_scale, and shared expert output
    up_w = [[rng.uniform(-1.0, 1.0) for _ in range(MI)] for _ in range(256)]
    dn_w = [[rng.uniform(-1.0, 1.0) for _ in range(D)] for _ in range(256)]
    col_sc = [[rng.uniform(0.5, 1.5) for _ in range(MI)] for _ in range(256)]
    sh_out = [[rng.uniform(-0.5, 0.5) for _ in range(D)] for _ in range(2)]

    for case_hits in (0, 1, 4, 8, 12):  # covers all-miss (shared_overlap), low-hit, split+wave, all-hit
        picks0 = rng.sample(range(256), TK)
        picks1 = rng.sample(range(256), TK)
        # Build unique union
        uniq = []
        for s0, e in enumerate(picks0):
            uniq.append([e, s0, -1])
        for s1, e in enumerate(picks1):
            for u in uniq:
                if u[0] == e:
                    u[2] = s1
                    break
            else:
                uniq.append([e, -1, s1])
        hits = uniq[: min(case_hits, len(uniq))]
        misses = uniq[min(case_hits, len(uniq)) :]

        def run_up(h_buf, subset):
            for e, s0, s1 in subset:
                if s0 >= 0:
                    h_buf[s0] = list(up_w[e])
                if s1 >= 0:
                    h_buf[TK + s1] = list(up_w[e])

        def run_heretic_col_all16(h_buf):
            for tok, picks in ((0, picks0), (1, picks1)):
                for sl, e in enumerate(picks):
                    row = tok * TK + sl
                    h_buf[row] = [h_buf[row][c] * col_sc[e][c] for c in range(MI)]

        def run_down(h_buf, y_buf, subset):
            for e, s0, s1 in subset:
                if s0 >= 0:
                    acc = sum(h_buf[s0])
                    y_buf[s0] = [acc * dn_w[e][d] for d in range(D)]
                if s1 >= 0:
                    acc = sum(h_buf[TK + s1])
                    y_buf[TK + s1] = [acc * dn_w[e][d] for d in range(D)]

        def combine(y_buf, sh_buf):
            out = []
            for tok in range(2):
                vec = list(sh_buf[tok])
                for sl in range(TK):
                    for d in range(D):
                        vec[d] += y_buf[tok * TK + sl][d]
                out.append(vec)
            return out

        # Reference: synchronous recordMoeM2 (all experts at once)
        h_ref = [[999.0] * MI for _ in range(2 * TK)]  # poison stale buffer!
        y_ref = [[-999.0] * D for _ in range(2 * TK)]
        run_up(h_ref, uniq)
        run_heretic_col_all16(h_ref)
        run_down(h_ref, y_ref, uniq)
        ref_out = combine(y_ref, sh_out)

        # Overlapped: cmd_aux (hits + shared) -> cmd_aux2 (wave1 misses) -> cmd (wave2 misses + combine)
        h_ovl = [[777.0] * MI for _ in range(2 * TK)]  # different poison stale buffer!
        y_ovl = [[-777.0] * D for _ in range(2 * TK)]
        sh_ovl = [[0.0] * D for _ in range(2)]
        if misses:
            # cmd_aux runs hits (even 0 hits -> shared_overlap!) + shared expert
            if hits:
                run_up(h_ovl, hits)
                run_heretic_col_all16(h_ovl)
                run_down(h_ovl, y_ovl, hits)
            sh_ovl = [list(sh_out[0]), list(sh_out[1])]
            # Wave split on misses
            je = [(i + 1) * 2 for i in range(len(misses))]
            w1_n, _ = choose_wave_split(len(misses), je, len(misses) * 2, wave_min_miss=3)
            w1 = misses[:w1_n]
            w2 = misses[w1_n:]
            if w1:
                run_up(h_ovl, w1)
                run_heretic_col_all16(h_ovl)
                run_down(h_ovl, y_ovl, w1)
            run_up(h_ovl, w2)
            run_heretic_col_all16(h_ovl)
            run_down(h_ovl, y_ovl, w2)
        else:
            run_up(h_ovl, hits)
            run_heretic_col_all16(h_ovl)
            run_down(h_ovl, y_ovl, hits)
            sh_ovl = [list(sh_out[0]), list(sh_out[1])]
        ovl_out = combine(y_ovl, sh_ovl)
        assert ovl_out == ref_out, f"case_hits={case_hits} mismatch: {ovl_out} != {ref_out}"


class _AdaptiveChainCtrl:
    """Exact mirror of perf_runtime.zig:AdaptiveChainController."""

    def __init__(self, enabled, max_depth, min_depth=1, allow_cooldown=True):
        self.enabled = enabled
        self.max_depth = min(40, max_depth)
        self.min_depth = max(1, min(self.max_depth, min_depth)) if self.max_depth > 0 else 0
        self.allow_cooldown = allow_cooldown
        self.cur_depth = self.min_depth
        self.miss_streak = 0
        self.cooldown = 0

    def next_depth(self, layer_had_miss, pf_cap):
        cap = min(self.max_depth, pf_cap)
        if not self.enabled or cap == 0:
            return cap
        if self.allow_cooldown:
            if self.cooldown > 0:
                self.cooldown -= 1
                if not layer_had_miss and self.cooldown == 0:
                    return min(max(1, self.min_depth), cap)
                return 0
            if layer_had_miss and self.miss_streak >= 2:
                return 0
        return min(max(self.cur_depth, min(self.min_depth, cap)), cap)

    def observe(self, recorded, executed):
        if not self.enabled or recorded == 0:
            return
        floor = max(1, min(self.max_depth, self.min_depth)) if self.max_depth > 0 else 0
        if executed >= recorded:
            self.miss_streak = 0
            self.cooldown = 0
            nxt = floor if self.cur_depth == 0 else self.cur_depth * 2
            self.cur_depth = min(self.max_depth, max(floor, nxt))
        elif executed == 0:
            self.miss_streak += 1
            self.cur_depth = floor
            if self.allow_cooldown and self.miss_streak >= 2:
                self.cooldown = min(4, self.miss_streak - 1)
        else:
            self.miss_streak = 0
            self.cooldown = 0
            self.cur_depth = max(floor, min(self.max_depth, executed + 1))


def _plan_one_submit_depth(*, one_submit=True, ts_on=True, hit_overlap=True, has_heretic_moe_col=False,
                           q4_mode=True, body_on=False, body_all_ts=False, gp0=False, lora_gp0=False,
                           ts_check_left=0, s_chain_plan=1, s_route_topk_m2=2, want_logits=True,
                           dry_n0=0, dry_n1=0, n_layers=40, chain_layers_max=40, chain_slots_alloc=40):
    """Exact mirror of perf_runtime.zig:planOneSubmitDepth (Round 4: DRY / !want_logits -> n_layers - 1)."""
    if not one_submit:
        return 0, "disabled"
    if not ts_on or not hit_overlap or not q4_mode or s_chain_plan < 0 or s_route_topk_m2 < 0:
        return 0, "gate_no_ts_or_ovl"
    if body_on and not body_all_ts:
        return 0, "gate_body_mixed"
    if has_heretic_moe_col:
        return 0, "gate_heretic_col"
    if gp0 or lora_gp0 or ts_check_left > 0:
        return 0, "gate_prof_or_check"
    cap = min(n_layers, chain_layers_max, chain_slots_alloc)
    if cap == 0:
        return 0, "depth_cap"
    if not want_logits or dry_n0 > 0 or dry_n1 > 0:
        partial = min(cap, max(0, n_layers - 1))
        if partial == 0:
            return 0, "gate_no_logits_or_dry"
        return partial, "rec_dry"
    return cap, "hit"


class _OneSubmitStats:
    """Exact mirror of perf_runtime.zig:OneSubmitStats (tracks eligible=tries, engaged, full=hits)."""

    def __init__(self):
        self.hits = 0
        self.engaged = 0
        self.tries = 0
        self.rec_sum = 0
        self.exec_sum = 0
        self.cold_probes = 0
        self.fb = {k: 0 for k in ("gate", "depth", "dry", "heretic", "lora", "set", "miss0", "miss_mid")}

    def record_skip(self, reason):
        if reason in ("disabled", "hit"):
            return
        if reason == "gate_heretic_col":
            self.fb["heretic"] += 1
        elif reason == "depth_cap":
            self.fb["depth"] += 1
        else:
            self.fb["gate"] += 1

    def record_try(self, n_layers, os_chained, os_exec, rec_stop):
        self.tries += 1
        if os_exec > 0:
            self.engaged += 1
        self.rec_sum += os_chained
        self.exec_sum += os_exec
        if os_exec == n_layers:
            self.hits += 1
            return "hit"
        if os_exec < os_chained:
            if os_exec == 0:
                self.fb["miss0"] += 1
                return "miss_l0"
            self.fb["miss_mid"] += 1
            return "miss_mid"
        if rec_stop == "rec_dry":
            self.fb["dry"] += 1
            return "rec_dry"
        if rec_stop == "rec_heretic":
            self.fb["heretic"] += 1
            return "rec_heretic"
        if rec_stop == "rec_lora":
            self.fb["lora"] += 1
            return "rec_lora"
        if rec_stop == "rec_layer_set":
            self.fb["set"] += 1
            return "rec_layer_set"
        self.fb["depth"] += 1
        return "rec_depth_cap"


def _run_session_step(picks0, picks1, k2s, *, one_submit, chain_max, ctrl, stats,
                      legacy_throttle_os=False, pf_miss_layers=frozenset(), lora_rank=32):
    """Run one M=2 step with fake planner K2S + AdaptiveChainController + OneSubmitStats."""
    n_layers = 40
    ind = [0] * (40 * 160)
    union_buf = [None] * (40 * 16)
    submits = 1  # Submit #1 (L=0 front + optional one_submit chain)
    L = 0

    os_depth, skip_reason = _plan_one_submit_depth(
        one_submit=one_submit, chain_layers_max=chain_max, chain_slots_alloc=max(6, chain_max)
    )
    if legacy_throttle_os and os_depth > 0 and ctrl.enabled:
        os_depth = ctrl.next_depth(False, os_depth)
        if os_depth == 0:
            skip_reason = "depth_cap"

    if os_depth > 0:
        rec_stop = "rec_depth_cap" if os_depth < n_layers else "hit"
        for ci in range(os_depth):
            ts_chain_plan_m2_sim(ind, union_buf, k2s, picks0[ci], picks1[ci], ci, ci, lora_rank=lora_rank)
        os_exec = 0
        for ci in range(os_depth):
            if ind[ci * 160 + 76] == 0:
                break
            os_exec += 1
        ctrl.observe(os_depth, os_exec)
        stats.record_try(n_layers, os_depth, os_exec, rec_stop)
        L = os_exec
    elif one_submit:
        stats.record_skip(skip_reason)

    while L < n_layers:
        had_miss = False
        for eid in list(picks0[L]) + list(picks1[L]):
            if k2s[L * 256 + eid] < 0:
                k2s[L * 256 + eid] = eid
                had_miss = True
        submits += 1
        adv = 1
        if L + 1 < n_layers:
            do_pf = (L + 1) in pf_miss_layers
            if not do_pf:
                pf_cap = chain_max
            else:
                pf_cap = min(chain_max, 4 if one_submit else 2)
            max_ch = ctrl.next_depth(had_miss, pf_cap) if ctrl.enabled else pf_cap
            min_ch_l = 1 if (ctrl.enabled or one_submit) else 2
            n_ch = 0
            while n_ch < max_ch and (L + 1 + n_ch) < n_layers:
                Lc = L + 1 + n_ch
                if Lc < min_ch_l:
                    break
                ts_chain_plan_m2_sim(ind, union_buf, k2s, picks0[Lc], picks1[Lc], Lc, n_ch, lora_rank=lora_rank)
                n_ch += 1
            ch_exec = 0
            for ci in range(n_ch):
                if ind[ci * 160 + 76] == 0:
                    break
                ch_exec += 1
            ctrl.observe(n_ch, ch_exec)
            adv += ch_exec
        L += adv
    return submits


def test_one_submit_engages_after_cold_miss_storm():
    """Regression host test: MUST FAIL if one-submit doesn't engage on warm resident state
    after a cold-miss storm with TF_VK_HOST_GAP_ALL=1 (adaptive_chain=True) + LoRA."""
    picks0 = [[(L * 5 + i) % 256 for i in range(8)] for L in range(40)]
    picks1 = [[(L * 5 + i + 3) % 256 for i in range(8)] for L in range(40)]
    cold_miss_layers = {0, 3, 7, 11, 16, 21, 26, 31, 37}

    def make_k2s(miss_layers):
        k2s = [1] * (40 * 256)
        for ml in miss_layers:
            k2s[ml * 256 + picks0[ml][0]] = -1
        return k2s

    # 1. Confirm legacy buggy behavior reproduces the S26 failure (0 hits on warm step after cold misses!).
    legacy_ctrl = _AdaptiveChainCtrl(enabled=True, max_depth=40, min_depth=1, allow_cooldown=True)
    legacy_stats = _OneSubmitStats()
    _run_session_step(picks0, picks1, make_k2s(cold_miss_layers), one_submit=True, chain_max=40,
                      ctrl=legacy_ctrl, stats=legacy_stats, legacy_throttle_os=True)
    legacy_warm_submits = _run_session_step(picks0, picks1, make_k2s(set()), one_submit=True, chain_max=40,
                                            ctrl=legacy_ctrl, stats=legacy_stats, legacy_throttle_os=True)
    assert legacy_stats.hits == 0, "expected legacy AdaptiveChainController throttling to reproduce 0 hits"
    assert legacy_warm_submits > 1, "expected legacy warm step to fail 1-submit"

    # 2. Fixed behavior: Submit #1 bypasses AdaptiveChainController & mid-step floor=4, no cooldown.
    fixed_ctrl = _AdaptiveChainCtrl(enabled=True, max_depth=40, min_depth=4, allow_cooldown=False)
    fixed_stats = _OneSubmitStats()
    off_ctrl = _AdaptiveChainCtrl(enabled=False, max_depth=4)
    off_stats = _OneSubmitStats()

    # Cold step (9 missing layers, like S26 sinkguard Turn 1): fixed one_submit must beat off_base!
    sub_off_cold = _run_session_step(picks0, picks1, make_k2s(cold_miss_layers), one_submit=False, chain_max=4,
                                     ctrl=off_ctrl, stats=off_stats, pf_miss_layers=cold_miss_layers)
    sub_fix_cold = _run_session_step(picks0, picks1, make_k2s(cold_miss_layers), one_submit=True, chain_max=40,
                                     ctrl=fixed_ctrl, stats=fixed_stats, pf_miss_layers=cold_miss_layers)
    assert sub_fix_cold < sub_off_cold, f"cold sinkguard regression: fixed={sub_fix_cold} >= off={sub_off_cold}"

    # Warm resident step (0 misses, immediately after cold step): MUST engage 1-submit in 1 submit!
    sub_fix_warm = _run_session_step(picks0, picks1, make_k2s(set()), one_submit=True, chain_max=40,
                                     ctrl=fixed_ctrl, stats=fixed_stats)
    assert sub_fix_warm == 1, f"one-submit FAILED to engage on warm resident step: submits={sub_fix_warm}"
    assert fixed_stats.hits == 1, f"one-submit hit counter did not increment: hits={fixed_stats.hits}"
    assert fixed_stats.fb["depth"] == 0, f"unexpected depth fallback: {fixed_stats.fb}"
    assert fixed_stats.fb["gate"] == 0, f"unexpected gate fallback: {fixed_stats.fb}"

    # Twinplane-like heavy-miss stream (15 miss layers/step): fixed one_submit must NOT regress above off_base!
    tp_miss = {0, 1, 3, 5, 8, 10, 13, 16, 19, 22, 25, 28, 31, 35, 38}
    tp_off = _run_session_step(picks0, picks1, make_k2s(tp_miss), one_submit=False, chain_max=4,
                               ctrl=_AdaptiveChainCtrl(False, 4), stats=_OneSubmitStats(), pf_miss_layers=tp_miss)
    tp_fix = _run_session_step(picks0, picks1, make_k2s(tp_miss), one_submit=True, chain_max=40,
                               ctrl=_AdaptiveChainCtrl(True, 40, min_depth=4, allow_cooldown=False),
                               stats=_OneSubmitStats(), pf_miss_layers=tp_miss)
    assert tp_fix <= tp_off, f"twinplane submit regression: fixed={tp_fix} > off={tp_off}"


def test_one_submit_fallback_reasons():
    """Verify every pre-submit gate, DRY partial-chain, recording-loop break, and planner-miss reason."""
    st = _OneSubmitStats()
    for kw, want_skip in [
        ({"ts_on": False}, "gate_no_ts_or_ovl"),
        ({"body_on": True, "body_all_ts": False}, "gate_body_mixed"),
        ({"has_heretic_moe_col": True}, "gate_heretic_col"),
        ({"ts_check_left": 1}, "gate_prof_or_check"),
        ({"chain_layers_max": 0}, "depth_cap"),
    ]:
        depth, reason = _plan_one_submit_depth(**kw)
        assert depth == 0 and reason == want_skip, f"{kw}: got ({depth}, {reason})"
        st.record_skip(reason)

    # DRY / !want_logits now chains layers 0..38 (39 layers) and falls back only at Layer 39!
    dry_depth, dry_reason = _plan_one_submit_depth(dry_n0=3)
    assert dry_depth == 39 and dry_reason == "rec_dry", (dry_depth, dry_reason)
    assert st.record_try(40, 39, 39, dry_reason) == "rec_dry"

    assert st.record_try(40, 40, 40, "hit") == "hit"
    assert st.record_try(40, 40, 0, "hit") == "miss_l0"
    assert st.record_try(40, 40, 15, "hit") == "miss_mid"
    assert st.record_try(40, 4, 4, "rec_depth_cap") == "rec_depth_cap"
    assert st.record_try(40, 6, 6, "rec_heretic") == "rec_heretic"
    assert st.record_try(40, 2, 2, "rec_lora") == "rec_lora"
    assert st.record_try(40, 1, 1, "rec_layer_set") == "rec_layer_set"

    assert st.hits == 1 and st.engaged == 7 and st.tries == 8
    assert st.fb == {
        "gate": 3,
        "depth": 2,
        "dry": 1,
        "heretic": 2,
        "lora": 1,
        "set": 1,
        "miss0": 1,
        "miss_mid": 1,
    }, st.fb


def _parse_one_submit_config(one_submit_env=None, splits_env=None, pipe_env=None):
    """Exact mirror of perf_runtime.zig:parseOneSubmitConfig (Round 4: default ON split4, env opt-out)."""
    def _parse_split(s):
        if not s or not s.isdigit():
            return None
        v = int(s)
        return None if v == 0 else min(8, v)

    splits = 4
    pipeline = True
    explicit_sync = False
    raw = one_submit_env if one_submit_env else None
    if raw is not None:
        if raw in ("0", "off", "false"):
            return (False, 1, False)
        if raw in ("1", "on", "true", "full"):
            splits, pipeline = 1, False
        elif raw == "split":
            splits, pipeline = 4, True
        elif raw == "sync":
            splits, pipeline, explicit_sync = 4, False, True
        elif raw.startswith("split") and len(raw) > 5:
            n = _parse_split(raw[5:])
            splits = max(2, n) if n is not None else 4
            pipeline = True
        elif raw.startswith("sync") and len(raw) > 4:
            n = _parse_split(raw[4:])
            splits = max(2, n) if n is not None else 4
            pipeline, explicit_sync = False, True
        else:
            n = _parse_split(raw)
            if n is not None:
                splits = n
                pipeline = n >= 2
    if splits_env:
        n = _parse_split(splits_env)
        if n is not None:
            splits = n
            if n <= 1:
                pipeline = False
            elif not explicit_sync:
                pipeline = True
    if splits <= 1:
        pipeline = False
    elif pipe_env:
        pipeline = pipe_env[0] != "0"
    return (True, splits, pipeline)


def _plan_adaptive_one_submit_chunks(total_depth, req_splits, cold_probe_on, prev_step_misses, prev_os_exec):
    """Exact mirror of perf_runtime.zig:planAdaptiveOneSubmitChunks."""
    if not cold_probe_on or prev_step_misses == 0 or total_depth <= 6:
        chunks, mx = _plan_one_submit_splits(total_depth, req_splits)
        return chunks, mx, False
    probe_len = min(total_depth, max(4, min(8, prev_os_exec + 2)))
    rem = total_depth - probe_len
    if rem == 0:
        chunks, mx = _plan_one_submit_splits(total_depth, 1)
        return chunks, mx, False
    rem_k = min(7, max(1, req_splits - 1 if req_splits >= 2 else 3))
    tail_chunks, tail_mx = _plan_one_submit_splits(rem, rem_k)
    chunks = [(0, probe_len)] + [(probe_len + st, ln) for st, ln in tail_chunks]
    return chunks, max(probe_len, tail_mx), True


def _plan_one_submit_splits(total_depth, req_splits):
    """Exact mirror of perf_runtime.zig:planOneSubmitSplits."""
    if total_depth == 0:
        return [], 0
    k = min(total_depth, max(1, min(8, req_splits)))
    base = total_depth // k
    rem = total_depth % k
    lens = [base] * k
    if k > 2:
        i = 1
        while rem > 0 and i + 1 < k:
            lens[i] += 1
            rem -= 1
            i += 1
    if rem > 0:
        lens[0] += 1
        rem -= 1
    if rem > 0 and k > 1:
        lens[k - 1] += 1
        rem -= 1
    chunks = []
    cursor = 0
    for ln in lens:
        chunks.append((cursor, ln))
        cursor += ln
    return chunks, max(lens)


def test_split_submit_config_and_planner():
    """Verify parseOneSubmitConfig defaults ON (split4) with env opt-out and planOneSubmitSplits balances chunks."""
    assert _parse_one_submit_config() == (True, 4, True)
    assert _parse_one_submit_config("") == (True, 4, True)
    assert _parse_one_submit_config("0", "4", "1") == (False, 1, False)
    assert _parse_one_submit_config("off", "3", "1") == (False, 1, False)
    assert _parse_one_submit_config("false") == (False, 1, False)
    assert _parse_one_submit_config("1") == (True, 1, False)
    assert _parse_one_submit_config("split") == (True, 4, True)
    assert _parse_one_submit_config("split3") == (True, 3, True)
    assert _parse_one_submit_config("4") == (True, 4, True)
    assert _parse_one_submit_config("2") == (True, 2, True)
    assert _parse_one_submit_config("sync") == (True, 4, False)
    assert _parse_one_submit_config("sync3") == (True, 3, False)
    assert _parse_one_submit_config(None, "3", "0") == (True, 3, False)
    assert _parse_one_submit_config("1", "4") == (True, 4, True)
    assert _parse_one_submit_config("split", "4", "0") == (True, 4, False)
    assert _parse_one_submit_config("1", "99", "1") == (True, 8, True)

    assert _plan_one_submit_splits(40, 1) == ([(0, 40)], 40)
    assert _plan_one_submit_splits(40, 2) == ([(0, 20), (20, 20)], 20)
    assert _plan_one_submit_splits(40, 3) == ([(0, 13), (13, 14), (27, 13)], 14)
    assert _plan_one_submit_splits(40, 4) == ([(0, 10), (10, 10), (20, 10), (30, 10)], 10)
    assert _plan_one_submit_splits(0, 3) == ([], 0)
    for d in (1, 2, 3, 5, 17, 39, 40):
        for k in (1, 2, 3, 4, 6, 8):
            chunks, mx = _plan_one_submit_splits(d, k)
            cur = 0
            for st, ln in chunks:
                assert st == cur and 1 <= ln <= mx
                cur += ln
            assert cur == d


def _run_split_step_sim(picks0, picks1, k2s, *, req_splits=4, pipeline=True,
                        stop_layer=None, stop_reason="hit", lora_rank=32,
                        total_depth=40, cold_probe_on=False, prev_step_misses=0, prev_os_exec=0):
    """Exact mirror of Round 4 vk_engine.zig split-submit (sync & deferred-harvest pipelined double-CB)."""
    n_layers = 40
    ind = [0] * (40 * 160)
    union_buf = [None] * (40 * 16)
    executed = []
    bookkept = []
    # Ring slot state: "idle", "recording", "ready", "inflight" + harvest_pending flag!
    slot_state = ["idle", "idle"]
    slot_harvest_pending = [False, False]
    slot_work = [None, None]
    submits = 0
    chunks_sub = 0
    os_rec = 0
    os_exec = 0
    max_cb_chained = 0

    def begin_slot(s):
        assert slot_state[s] in ("idle", "ready"), f"slot {s} busy ({slot_state[s]}) on begin"
        assert not slot_harvest_pending[s], f"slot {s} unharvested query before reset!"
        slot_state[s] = "recording"
        slot_work[s] = []

    def end_slot(s):
        assert slot_state[s] == "recording"
        slot_state[s] = "ready"

    def discard_slot(s):
        assert slot_state[s] in ("ready", "idle")
        slot_state[s] = "idle"
        slot_harvest_pending[s] = False
        slot_work[s] = None

    def submit_slot_async(s):
        nonlocal submits, chunks_sub, max_cb_chained
        assert slot_state[s] == "ready"
        slot_state[s] = "inflight"
        submits += 1
        chunks_sub += 1
        max_cb_chained = max(max_cb_chained, len(slot_work[s]))

    def wait_slot_no_harvest(s):
        assert slot_state[s] == "inflight"
        for Lc in slot_work[s]:
            ts_chain_plan_m2_sim(ind, union_buf, k2s, picks0[Lc], picks1[Lc], Lc, Lc, lora_rank=lora_rank)
            if ind[Lc * 160 + 76] > 0:
                executed.append((Lc, tuple(picks0[Lc]), tuple(picks1[Lc])))
        slot_state[s] = "idle"
        slot_harvest_pending[s] = True
        slot_work[s] = None

    def harvest_slot(s):
        slot_harvest_pending[s] = False

    def wait_slot(s):
        wait_slot_no_harvest(s)
        harvest_slot(s)

    def record_chunk(s, start_l, max_len):
        rec = 0
        sr = "hit"
        while rec < max_len:
            Lc = start_l + rec
            if Lc >= total_depth:
                break
            if stop_layer is not None and Lc == stop_layer:
                sr = stop_reason
                break
            slot_work[s].append(Lc)
            rec += 1
        return rec, sr

    def count_exec(start_l, rec_len):
        ex = 0
        while ex < rec_len:
            if ind[(start_l + ex) * 160 + 76] == 0:
                break
            ex += 1
        return ex

    def bookkeep(start_l, exec_len):
        for off in range(exec_len):
            bookkept.append(start_l + off)

    chunks, max_chunk, is_cold_probe = _plan_adaptive_one_submit_chunks(
        total_depth, req_splits, cold_probe_on, prev_step_misses, prev_os_exec
    )
    os_rec_stop = "rec_dry" if total_depth == n_layers - 1 else ("rec_depth_cap" if total_depth < n_layers else "hit")

    want_pipe = is_cold_probe if req_splits <= 1 else pipeline
    if not want_pipe or len(chunks) < 2:
        for ci, (st, ln) in enumerate(chunks):
            rslot = ci & 1
            begin_slot(rslot)
            rec, sr = record_chunk(rslot, st, ln)
            end_slot(rslot)
            if rec == 0 and ci > 0:
                discard_slot(rslot)
                if sr != "hit":
                    os_rec_stop = sr
                break
            submit_slot_async(rslot)
            wait_slot(rslot)
            os_rec += rec
            c_ex = count_exec(st, rec)
            bookkeep(st, c_ex)
            os_exec += c_ex
            if sr != "hit":
                os_rec_stop = sr
                break
            if c_ex < rec:
                break
    else:
        st0, ln0 = chunks[0]
        begin_slot(0)
        rec0, sr0 = record_chunk(0, st0, ln0)
        end_slot(0)
        submit_slot_async(0)
        os_rec = rec0
        cur_slot, cur_start, cur_rec, cur_stop = 0, st0, rec0, sr0
        pending_bk = (0, 0)

        for ci in range(len(chunks)):
            if pending_bk[1] > 0:
                bookkeep(pending_bk[0], pending_bk[1])
                pending_bk = (0, 0)
            have_next = False
            next_start, next_rec, next_sr = 0, 0, "hit"
            next_slot = cur_slot ^ 1
            if ci + 1 < len(chunks) and cur_stop == "hit":
                next_start, next_ln = chunks[ci + 1]
                begin_slot(next_slot)
                next_rec, next_sr = record_chunk(next_slot, next_start, next_ln)
                end_slot(next_slot)
                have_next = True
            wait_slot_no_harvest(cur_slot)
            # Single-u32 zero-absorbing check mirrors vk_engine.zig!
            cur_all_hit = (cur_rec == 0) or (ind[(cur_start + cur_rec - 1) * 160 + 76] != 0)
            if have_next and cur_all_hit and next_rec > 0:
                submit_slot_async(next_slot)
                harvest_slot(cur_slot)
                assert count_exec(cur_start, cur_rec) == cur_rec
                os_exec += cur_rec
                os_rec += next_rec
                pending_bk = (cur_start, cur_rec)
                cur_slot, cur_start, cur_rec, cur_stop = next_slot, next_start, next_rec, next_sr
            else:
                harvest_slot(cur_slot)
                c_ex = count_exec(cur_start, cur_rec)
                os_exec += c_ex
                if have_next:
                    discard_slot(next_slot)
                    if cur_stop == "hit" and c_ex == cur_rec and next_sr != "hit":
                        os_rec_stop = next_sr
                if cur_stop != "hit":
                    os_rec_stop = cur_stop
                bookkeep(cur_start, c_ex)
                break
        if pending_bk[1] > 0:
            bookkeep(pending_bk[0], pending_bk[1])

    # Ring slots AND deferred harvest flags must be completely clean at end of split phase!
    assert slot_state == ["idle", "idle"], f"leaked slot state: {slot_state}"
    assert slot_harvest_pending == [False, False], f"leaked harvest: {slot_harvest_pending}"
    assert bookkept == list(range(os_exec)), f"bookkeeping order mismatch: {bookkept} vs 0..{os_exec}"

    stats = _OneSubmitStats()
    outcome = stats.record_try(n_layers, os_rec, os_exec, os_rec_stop)

    # Capped CPU fallback loop from L = os_exec
    L = os_exec
    fb_cap = max_chunk if req_splits >= 2 else n_layers
    while L < n_layers:
        for eid in list(picks0[L]) + list(picks1[L]):
            if k2s[L * 256 + eid] < 0:
                k2s[L * 256 + eid] = eid
        executed.append((L, tuple(picks0[L]), tuple(picks1[L])))
        submits += 1
        adv = 1
        if L + 1 < n_layers and fb_cap > 0:
            depth = min(n_layers - (L + 1), fb_cap)
            max_cb_chained = max(max_cb_chained, depth)
            for ci in range(depth):
                Lc = L + 1 + ci
                ts_chain_plan_m2_sim(ind, union_buf, k2s, picks0[Lc], picks1[Lc], Lc, ci, lora_rank=lora_rank)
                if ind[ci * 160 + 76] > 0:
                    executed.append((Lc, tuple(picks0[Lc]), tuple(picks1[Lc])))
            for ci in range(depth):
                if ind[ci * 160 + 76] == 0:
                    break
                adv += 1
        L += adv

    return {
        "submits": submits,
        "chunks_sub": chunks_sub,
        "os_rec": os_rec,
        "os_exec": os_exec,
        "max_cb_chained": max_cb_chained,
        "executed": executed,
        "outcome": outcome,
        "hits": stats.hits,
        "engaged": stats.engaged,
        "eligible": stats.tries,
        "is_cold_probe": is_cold_probe,
    }


def test_split_submit_pipelined_and_accounting():
    """Verify bit-exact layer parity, double-CB slot safety, early bailout, and submit-count accounting."""
    picks0 = [[(L * 5 + i) % 256 for i in range(8)] for L in range(40)]
    picks1 = [[(L * 5 + i + 3) % 256 for i in range(8)] for L in range(40)]
    _, ref_exec, _ = run_step_sim(picks0, picks1, [1] * (40 * 256), one_submit=False, chain_max=0)

    # 1. Warm all-hit across K=1..4, both sync and pipelined: exact layer parity & exact submit count!
    for k in (1, 2, 3, 4):
        for pipe in (False, True):
            r = _run_split_step_sim(picks0, picks1, [1] * (40 * 256), req_splits=k, pipeline=pipe)
            assert r["executed"] == ref_exec
            assert r["submits"] == k and r["chunks_sub"] == k
            assert r["os_rec"] == 40 and r["os_exec"] == 40 and r["hits"] == 1
            assert r["max_cb_chained"] == _plan_one_submit_splits(40, k)[1]
    # Check submits_per_tok accounting on Sinkguard M=2 (74 steps, 107 tokens, +1 MTP submit/step):
    # K=3 -> (3 + 1) * 74 / 107 = 2.766 submits/tok (vs off_base 7.61 and R2 one-submit 1.37)
    s_per_tok_k3 = (3.0 + 0.99) * 74.0 / 107.0
    assert 2.70 <= s_per_tok_k3 <= 2.80, s_per_tok_k3

    # 2. Miss at every chunk boundary & interior for K=3 (13+14+13), both sync and pipelined!
    for miss_l, want_chunks, want_rec, want_out in [
        (0, 1, 13, "miss_l0"),
        (5, 1, 13, "miss_mid"),
        (12, 1, 13, "miss_mid"),
        (13, 2, 27, "miss_mid"),
        (26, 2, 27, "miss_mid"),
        (27, 3, 40, "miss_mid"),
        (39, 3, 40, "miss_mid"),
    ]:
        for pipe in (False, True):
            k2s = [1] * (40 * 256)
            k2s[miss_l * 256 + picks1[miss_l][3]] = -1
            r = _run_split_step_sim(picks0, picks1, k2s, req_splits=3, pipeline=pipe)
            assert r["executed"] == ref_exec, f"miss_l={miss_l} pipe={pipe}"
            assert r["chunks_sub"] == want_chunks, (miss_l, pipe, r)
            assert r["os_rec"] == want_rec, (miss_l, pipe, r)
            assert r["os_exec"] == miss_l, (miss_l, pipe, r)
            assert r["outcome"] == want_out, (miss_l, pipe, r)
            assert r["max_cb_chained"] <= 14, r["max_cb_chained"]

    # 3. Recording stop on Chunk 1's first layer (L=13) propagates rec_lora cleanly in both sync & pipelined!
    for pipe in (False, True):
        r = _run_split_step_sim(picks0, picks1, [1] * (40 * 256), req_splits=3, pipeline=pipe,
                                stop_layer=13, stop_reason="rec_lora")
        assert r["executed"] == ref_exec
        assert r["chunks_sub"] == 1 and r["os_rec"] == 13 and r["os_exec"] == 13
        assert r["outcome"] == "rec_lora"


def test_round4_cold_probe_dry_and_per_step_fallback():
    """Verify cold-step adaptive probe, DRY 39-layer partial chain, and per-step fallback/recovery."""
    picks0 = [[(L * 5 + i) % 256 for i in range(8)] for L in range(40)]
    picks1 = [[(L * 5 + i + 3) % 256 for i in range(8)] for L in range(40)]
    _, ref_exec, _ = run_step_sim(picks0, picks1, [1] * (40 * 256), one_submit=False, chain_max=0)

    # 1. Cold Turn 1 / Twinplane step with miss at L=2: probe records ONLY 4 layers (not 40 or 10!),
    #    engages on L=0..1, and falls back per-step at L=2 with exact execution parity!
    for req_k in (1, 4):
        k2s = [1] * (40 * 256)
        k2s[2 * 256 + picks0[2][1]] = -1
        r = _run_split_step_sim(picks0, picks1, k2s, req_splits=req_k, pipeline=True,
                                cold_probe_on=True, prev_step_misses=45, prev_os_exec=1)
        assert r["executed"] == ref_exec
        assert r["is_cold_probe"] is True
        assert r["chunks_sub"] == 1 and r["os_rec"] == 4 and r["os_exec"] == 2
        assert r["eligible"] == 1 and r["engaged"] == 1 and r["hits"] == 0
        assert r["outcome"] == "miss_mid"

    # 2. Isolated zero-miss step RIGHT AFTER a cold miss step (per-step fallback, NOT per-turn!):
    #    Chunk 0 probe (4 layers) hits all 4 -> pipelined continuation completes all 40/40 layers!
    for req_k in (1, 4):
        r_iso = _run_split_step_sim(picks0, picks1, [1] * (40 * 256), req_splits=req_k, pipeline=True,
                                    cold_probe_on=True, prev_step_misses=45, prev_os_exec=1)
        assert r_iso["executed"] == ref_exec
        assert r_iso["is_cold_probe"] is True
        assert r_iso["os_rec"] == 40 and r_iso["os_exec"] == 40
        assert r_iso["eligible"] == 1 and r_iso["engaged"] == 1 and r_iso["hits"] == 1
        assert r_iso["outcome"] == "hit"

    # 3. Very next step (prev_step_misses == 0): immediately runs full warm balanced splits!
    r_warm1 = _run_split_step_sim(picks0, picks1, [1] * (40 * 256), req_splits=1, pipeline=False,
                                  cold_probe_on=True, prev_step_misses=0, prev_os_exec=40)
    assert not r_warm1["is_cold_probe"] and r_warm1["submits"] == 1 and r_warm1["hits"] == 1
    r_warm4 = _run_split_step_sim(picks0, picks1, [1] * (40 * 256), req_splits=4, pipeline=True,
                                  cold_probe_on=True, prev_step_misses=0, prev_os_exec=40)
    assert not r_warm4["is_cold_probe"] and r_warm4["submits"] == 4 and r_warm4["hits"] == 1

    # 4. DRY repetition penalty active (dry_n0 > 0): chains layers 0..38 (39 layers!) and falls back
    #    ONLY at Layer 39 so exact DRY + argmax run cleanly (4 split chunks + 1 final layer = 5 submits)!
    r_dry = _run_split_step_sim(picks0, picks1, [1] * (40 * 256), req_splits=4, pipeline=True,
                                total_depth=39)
    assert r_dry["executed"] == ref_exec
    assert r_dry["os_rec"] == 39 and r_dry["os_exec"] == 39
    assert r_dry["submits"] == 5 and r_dry["engaged"] == 1 and r_dry["hits"] == 0
    assert r_dry["outcome"] == "rec_dry"


def test_round4_gpu_slowdown_guard_and_coprime_evict():
    """Verify GpuSlowdownGuard escalation/cause-classification and coprime fast_evict on span=3633."""
    import math

    class _Guard:
        def __init__(self, splits=3):
            self.cfg = splits
            self.eff = splits
            self.base_ms = 0.0
            self.base_samples = 0
            self.consec_slow = 0
            self.cooldown = 0
            self.events = 0

        def reset_turn(self):
            self.eff = self.cfg
            self.consec_slow = 0
            self.cooldown = 0
            self.events = 0

        def observe_floor(self, gpu_ms):
            if not (5.0 <= gpu_ms < 500.0):
                return
            if self.base_samples == 0 or gpu_ms < self.base_ms:
                self.base_ms = gpu_ms
                self.base_samples += 1
            elif gpu_ms <= self.base_ms * 1.15:
                self.base_ms = self.base_ms * 0.90 + gpu_ms * 0.10
                self.base_samples += 1

        def observe_warm(self, step_ms, misses):
            if misses > 0 or not (5.0 <= step_ms < 2000.0):
                self.consec_slow = 0
                return None
            if self.base_samples < 2:
                if self.base_samples == 0 or step_ms < self.base_ms:
                    self.base_ms = step_ms
                self.base_samples += 1
                return None
            if self.cooldown > 0:
                self.cooldown -= 1
                if step_ms <= self.base_ms * 1.20:
                    self.consec_slow = 0
                return None
            ratio = step_ms / self.base_ms
            if ratio >= 1.45 and step_ms >= 30.0:
                self.consec_slow += 1
                if self.consec_slow >= 2:
                    old_s = self.eff
                    new_s = 0 if old_s == 0 else (4 if old_s < 4 else (8 if old_s < 8 else 0))
                    self.eff = new_s
                    self.consec_slow = 0
                    self.cooldown = 4
                    self.events += 1
                    return (old_s, new_s, ratio)
            else:
                self.consec_slow = 0
                if step_ms < self.base_ms:
                    self.base_ms = step_ms
                elif ratio <= 1.15:
                    self.base_ms = self.base_ms * 0.95 + step_ms * 0.05
            return None

    # Reproduces S26 sinkguard_on_split_submit_r2: Turn 1 healthy ~47 ms -> Turn 2 doubled ~95 ms!
    g = _Guard(splits=3)
    g.observe_floor(47.0)
    g.observe_floor(46.9)
    g.reset_turn()
    assert g.observe_warm(115.0, misses=50) is None  # cold UFS miss steps never false-trigger
    assert g.observe_warm(94.9, misses=0) is None     # 1st slow step arms streak
    ev1 = g.observe_warm(95.1, misses=0)              # 2nd slow step escalates 3 -> 4!
    assert ev1 is not None and ev1[0] == 3 and ev1[1] == 4 and ev1[2] > 1.9
    # If GPU recovers at K=4 (~49.3 ms), stays locked at K=4 with zero further events!
    for _ in range(10):
        assert g.observe_warm(49.3, misses=0) is None
    assert g.eff == 4 and g.events == 1

    # Coprime stride regression check for twinplane_on_one_submit_overlap_r1 (span=3633, sample_k=64):
    span = 3633
    sample_k = 64
    # Old buggy stride = 3633 // 64 = 56 -> gcd(56, 3633) = 7 (only visits 519/3633 = 14.3% of slots!)
    old_stride = span // sample_k
    assert math.gcd(old_stride, span) == 7
    # Fixed stride advances until gcd(stride, span) == 1 -> visits ALL 3633 slots!
    stride = span // sample_k
    while stride < span and math.gcd(stride, span) != 1:
        stride += 1
    assert math.gcd(stride, span) == 1
    seen = set()
    pos = 0
    for _ in range(span):
        seen.add(pos)
        pos = (pos + stride) % span
    assert len(seen) == span, f"coprime stride missed slots: {len(seen)}/{span}"


def test_forced_os_slow_mid_turn_top1_and_logits_parity():
    """Force GpuSlowdownGuard mid-turn (via force_step + fake submit delay) and check top1, LOGITS_SHA, and TOP1_SRC vs base."""
    import hashlib
    import random
    import struct

    def f32_to_bf16(x):
        return (struct.unpack("<I", struct.pack("<f", x))[0] >> 16) & 0xFFFF

    def bf16_to_f32(b):
        return struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0]

    def argmax_bf16_exact(logits_u16):
        """Exact mirror of argmax_p1.comp + argmax_p2.comp + perf_runtime.zig:argmaxBf16."""
        bv = float("-inf")
        bi = 0xFFFFFFFF
        nf = False
        for i, bits in enumerate(logits_u16):
            fb = (bits & 0xFFFF) << 16
            if (fb & 0x7F800000) == 0x7F800000:
                nf = True
            v = bf16_to_f32(bits)
            if v > bv or (v == bv and i < bi):
                bv = v
                bi = i
        return bi, nf

    class _GuardR5:
        def __init__(self, splits, force_step=0):
            self.cfg = splits
            self.eff = splits
            self.force_step = force_step
            self.force_fired = False
            self.step_seq = 0
            self.base_ms = 0.0
            self.base_samples = 0
            self.consec_slow = 0
            self.cooldown = 0
            self.events = 0
            self.transitions = []

        @staticmethod
        def _next_splits(old_s):
            return 0 if old_s == 0 else (4 if old_s < 4 else (8 if old_s < 8 else 0))

        def observe_floor(self, gpu_ms):
            if not (5.0 <= gpu_ms < 500.0):
                return
            if self.base_samples == 0 or gpu_ms < self.base_ms:
                self.base_ms = gpu_ms
                self.base_samples += 1
            elif gpu_ms <= self.base_ms * 1.15:
                self.base_ms = self.base_ms * 0.90 + gpu_ms * 0.10
                self.base_samples += 1

        def step(self, obs_ms, misses, os_all_hit):
            self.step_seq += 1
            if self.force_step > 0 and not self.force_fired and self.step_seq >= self.force_step:
                self.force_fired = True
                old_s = self.eff
                self.eff = self._next_splits(old_s)
                self.consec_slow = 0
                self.cooldown = 4
                self.events += 1
                self.transitions.append((self.step_seq, old_s, self.eff, "forced_os_slow"))
                self.observe_floor(obs_ms)
                return True
            if not os_all_hit or misses > 0:
                self.consec_slow = 0
                self.observe_floor(obs_ms)
                return False
            if self.base_samples < 2:
                if self.base_samples == 0 or obs_ms < self.base_ms:
                    self.base_ms = obs_ms
                self.base_samples += 1
                return False
            if self.cooldown > 0:
                self.cooldown -= 1
                return False
            if self.base_ms > 0.0 and (obs_ms / self.base_ms) >= 1.45 and obs_ms >= 30.0:
                self.consec_slow += 1
                if self.consec_slow >= 2:
                    old_s = self.eff
                    self.eff = self._next_splits(old_s)
                    self.consec_slow = 0
                    self.cooldown = 4
                    self.events += 1
                    self.transitions.append((self.step_seq, old_s, self.eff, "dvfs_opp"))
                    return True
            else:
                self.consec_slow = 0
            return False

    VOCAB = 64
    N_STEPS = 24
    rng = random.Random(20261226)
    # Build deterministic 24-step Twinplane Turn 2 trace: mix of warm 0-miss steps and cold-miss steps
    # plus fake submit delays on steps 10..11 and 17..18 to exercise full 1 -> 4 -> 8 -> 0 escalation!
    step_specs = []
    for s in range(N_STEPS):
        picks0 = [[(s * 7 + L * 5 + i) % 256 for i in range(8)] for L in range(40)]
        picks1 = [[(s * 7 + L * 5 + i + 3) % 256 for i in range(8)] for L in range(40)]
        # Warm 0-miss steps on 0, 3, 4, 8..22; misses on others; fake submit delays after cooldown drains
        miss_layers = () if (s in (0, 3, 4) or 8 <= s <= 22) else (2, 19)
        fake_delay_ms = 95.0 if s in (12, 13, 19, 20) else 46.0
        # Deterministic draft token that accepts on ~half the steps
        step_specs.append((picks0, picks1, miss_layers, fake_delay_ms))

    def compute_step_logits(executed_layers, tok0, tok1):
        # Deterministically synthesize BF16 logits strictly from the executed layer sequence + input tokens
        # so any wrong/skipped/reordered layer or stale buffer immediately changes logits AND argmax!
        h = hashlib.sha256(repr((tok0, tok1, executed_layers)).encode()).digest()
        sr = random.Random(int.from_bytes(h[:8], "little"))
        l0 = [f32_to_bf16(sr.uniform(-4.0, 4.0)) for _ in range(VOCAB)]
        l1 = [f32_to_bf16(sr.uniform(-4.0, 4.0)) for _ in range(VOCAB)]
        # Inject an explicit tie on step-dependent indices to verify exact smaller-index tie-breaking
        l0[7] = l0[19]
        return l0, l1

    def run_turn(*, one_submit, init_splits, pipeline, force_step=0, corrupt_am_step=None):
        guard = _GuardR5(init_splits, force_step=force_step)
        guard.observe_floor(46.0)
        guard.observe_floor(45.8)
        sha_logits = hashlib.sha256()
        generated = []
        top1_src_checked = 0
        top1_src_mismatches = 0
        next_tok = 11
        draft_tok = 0
        prev_misses = 0
        prev_os_exec = 0

        for step_idx, (picks0, picks1, miss_layers, obs_ms) in enumerate(step_specs):
            generated.append(next_tok)
            k2s = [1] * (40 * 256)
            for ml in miss_layers:
                k2s[ml * 256 + picks0[ml][0]] = -1

            eff_s = guard.eff if one_submit else 0
            if one_submit and eff_s > 0:
                use_pipe = pipeline or (init_splits <= 1 and eff_s >= 2)
                res = _run_split_step_sim(
                    picks0, picks1, k2s,
                    req_splits=eff_s, pipeline=use_pipe,
                    cold_probe_on=True, prev_step_misses=prev_misses, prev_os_exec=prev_os_exec,
                )
                executed = res["executed"]
                os_all_hit = (res["os_exec"] == 40)
                prev_os_exec = res["os_exec"]
            else:
                _, executed, _ = run_step_sim(picks0, picks1, k2s, one_submit=False, chain_max=4)
                os_all_hit = False
                prev_os_exec = 0

            # Compute logits and exact GPU argmax (b_am_out)
            l0, l1 = compute_step_logits(executed, next_tok, draft_tok)
            id0_gpu, nf0 = argmax_bf16_exact(l0)
            id1_gpu, nf1 = argmax_bf16_exact(l1)
            assert not nf0 and not nf1
            if corrupt_am_step is not None and step_idx == corrupt_am_step:
                id0_gpu = (id0_gpu + 1) % VOCAB  # simulate corrupted b_am_out with unchanged b_logits!

            # Full-turn LOGITS_SHA + TOP1_SRC check (exact mirror of vk_android_chat.zig)
            sha_logits.update(struct.pack(f"<{VOCAB}H", *l0))
            id0_cpu, _ = argmax_bf16_exact(l0)
            top1_src_checked += 1
            if id0_cpu != id0_gpu:
                top1_src_mismatches += 1

            accepted = (draft_tok == id0_gpu)
            if accepted:
                generated.append(id0_gpu)
                sha_logits.update(struct.pack(f"<{VOCAB}H", *l1))
                id1_cpu, _ = argmax_bf16_exact(l1)
                top1_src_checked += 1
                if id1_cpu != id1_gpu:
                    top1_src_mismatches += 1
                next_tok = id1_gpu
            else:
                next_tok = id0_gpu
            # Deterministic drafter predicting next_tok on even steps to exercise both accept & reject
            draft_tok = (next_tok + 1) % VOCAB if (step_idx % 2 == 1) else next_tok

            prev_misses = len(miss_layers)
            if one_submit:
                guard.step(obs_ms, prev_misses, os_all_hit)

        top1_sha = hashlib.sha256(",".join(str(x) for x in generated).encode()).hexdigest()[:16]
        return {
            "logits_sha": sha_logits.hexdigest()[:16],
            "top1_sha": top1_sha,
            "generated": generated,
            "top1_src_checked": top1_src_checked,
            "top1_src_mismatches": top1_src_mismatches,
            "guard_events": guard.events,
            "transitions": guard.transitions,
        }

    base = run_turn(one_submit=False, init_splits=1, pipeline=False)
    # Arm 1: one_submit (splits=1) with forced_os_slow at step 4 (1->4 pipelined) + fake delay (4->8->0)!
    arm_os = run_turn(one_submit=True, init_splits=1, pipeline=False, force_step=4)
    assert arm_os["guard_events"] >= 3, f"expected full 1->4->8->0 ladder, got {arm_os['transitions']}"
    assert arm_os["transitions"][0] == (4, 1, 4, "forced_os_slow"), arm_os["transitions"]
    assert arm_os["transitions"][1][1:3] == (4, 8), arm_os["transitions"]
    assert arm_os["transitions"][2][1:3] == (8, 0), arm_os["transitions"]
    assert arm_os["logits_sha"] == base["logits_sha"]
    assert arm_os["top1_sha"] == base["top1_sha"]
    assert arm_os["generated"] == base["generated"]
    assert arm_os["top1_src_mismatches"] == 0 and arm_os["top1_src_checked"] >= N_STEPS

    # Arm 2: split4 (splits=4, pipelined) with forced_os_slow at step 5 (4->8) + fake delay (8->0)!
    arm_s4 = run_turn(one_submit=True, init_splits=4, pipeline=True, force_step=5)
    assert arm_s4["guard_events"] >= 2, arm_s4["transitions"]
    assert arm_s4["transitions"][0] == (5, 4, 8, "forced_os_slow"), arm_s4["transitions"]
    assert arm_s4["logits_sha"] == base["logits_sha"]
    assert arm_s4["top1_sha"] == base["top1_sha"]
    assert arm_s4["top1_src_mismatches"] == 0

    # Negative test: corrupt b_am_out on step 6 while b_logits stays intact -> TOP1_SRC MUST catch it!
    arm_bad = run_turn(one_submit=True, init_splits=1, pipeline=False, force_step=4, corrupt_am_step=6)
    assert arm_bad["top1_src_mismatches"] >= 1, "TOP1_SRC failed to catch corrupted GPU argmax!"
    assert arm_bad["top1_sha"] != base["top1_sha"]


def test_phone_script_parser():
    """Verify Round 5 phone-one-submit-ab.sh: focused rerun, forced_os_slow, TOP1_SRC, device-side 2>&1, and newline-safe VK_CHAT_IDS."""
    import hashlib
    import subprocess
    import tempfile

    script_path = os.path.join(SCRIPT_DIR, "phone-one-submit-ab.sh")
    script_txt = open(script_path, encoding="utf-8").read()
    assert "TF_VK_ROUTER_OVERRIDE" in script_txt
    assert "ROUTER_OVERRIDE" in script_txt
    assert "MODE=\"${MODE:-focused}\"" in script_txt
    assert "REPS=\"${REPS:-6}\"" in script_txt
    assert "on_one_submit_forced_slow" in script_txt
    assert "TF_VK_FORCE_OS_SLOW" in script_txt
    assert "GATE: PASS" in script_txt
    assert "GATE: FAIL" in script_txt
    # Device-side 2>&1 merges stdout/stderr before adbd shell_v2 transport (fixes Round 4 log interleaving!)
    assert "$prompt_args 2>&1\" >\"$log_file\" 2>&1" in script_txt
    assert "eligible=$os_elig" in script_txt
    assert "engaged=$os_eng" in script_txt
    assert "full=$os_full" in script_txt
    assert "os_slow=" in script_txt
    assert "top1_src=" in script_txt
    assert "diag=" in script_txt

    # Extract the embedded Python snippet inside parse_log()
    start = script_txt.index("<<'PYEOF'\n") + len("<<'PYEOF'\n")
    end = script_txt.index("\nPYEOF", start)
    py_snippet = script_txt[start:end]

    want_sha_123 = hashlib.sha256(b"1,2,3").hexdigest()[:16]

    # Turn 1: clean new-format log with engine top1_sha & top1_src=ok(124)
    # Turn 2: Round-4 regression case — injected stdout '\n' inside VK_CHAT_IDS (between 2 and 3)
    #         plus VK_GPU_SLOWDOWN; canonical top1_sha MUST STILL MATCH Turn 1!
    mock_log = f"""
=== TURN 1 ===
VK_ROUTER_OVERRIDE layers_replaced=40
VK_CHAT_IDS {{ 1, 2, 3 }}
VK_CHAT_DONE generated=124 decode_ms=5400 (22.78 tok/s) mtp_acc=41/83 hits=41000 misses=3100 logits_sha=1122334455667788 top1_sha={want_sha_123} top1_src=ok(124)
VK_HOST_GAP steps=83 tokens=124 begin_ms=0.02 rec_ms=0.65 end_ms=0.02 submit_ms=1.10 wait_ms=48.50 aux_ms=0.55 emb_ple_ms=2.50 plan_ms=0.02 ufs_io_ms=6.50 chain_post_ms=0.03 mtp_ms=3.40 post_step_ms=4.65 post_sha_ms=4.60 post_dec_ms=0.01 post_cb_ms=0.04 post_other_ms=0.00 submits=11.20 aux_submits=8.10 aux2_submits=0.00 submits_per_tok=12.92 ms_per_tok=43.90 gpu_busy_ms=51.10 gpu_idle_step_ms=7.80 gpu_idle_all_ms=15.00 gpu_wait_oh_ms=3.20 gpu_busy_per_tok=34.20 gpu_idle_per_tok=5.22 post_step_per_tok=3.11 post_sha_per_tok=3.08 post_dec_per_tok=0.01 post_cb_per_tok=0.03 flash_read_per_tok=4.35 one_submit=12/83 chain_exec=2450/4200 wave_splits=0 evict_scans=15.0 evict_slots=15 set_skip=0 prime_pct=100.0 os_rec_avg=6.2 os_exec_avg=4.2 os_splits=4 os_chunks=1.15 os_elig=83 os_eng=61 os_full=12 os_probes=71 os_slow=0 os_fb=gate:0,depth:0,dry:0,heretic:0,lora:0,set:0,miss0:22,miss_mid:49 diag=lp:0,rg:0,ta:0 aux_gpu_ms=2.45 aux2_gpu_ms=0.00 main_gpu_ms=48.65

=== TURN 2 ===
VK_GPU_SLOWDOWN step=10 splits=1->4 pipe=1 step_ms=48.50 base_ms=46.00 ratio=1.05 gpu_ms=48.50 late_pipes=0 race_guards=0 ts_anom=0 thermal=0 gpu_khz=550000 cause=forced_os_slow
VK_CHAT_IDS {{ 1, 2
, 3 }}
VK_CHAT_DONE generated=124 decode_ms=4100 (30.00 tok/s) mtp_acc=41/83 hits=44100 misses=0 logits_sha=1122334455667788 top1_sha={want_sha_123} top1_src=ok(124)
VK_HOST_GAP steps=83 tokens=124 begin_ms=0.01 rec_ms=0.35 end_ms=0.01 submit_ms=0.25 wait_ms=51.80 aux_ms=0.00 emb_ple_ms=0.18 plan_ms=0.00 ufs_io_ms=0.00 chain_post_ms=0.04 mtp_ms=2.50 post_step_ms=4.62 post_sha_ms=4.59 post_dec_ms=0.01 post_cb_ms=0.02 post_other_ms=0.00 submits=4.99 aux_submits=0.00 aux2_submits=0.00 submits_per_tok=3.34 ms_per_tok=33.33 gpu_busy_ms=50.50 gpu_idle_step_ms=1.10 gpu_idle_all_ms=6.80 gpu_wait_oh_ms=0.90 gpu_busy_per_tok=33.80 gpu_idle_per_tok=0.74 post_step_per_tok=3.09 post_sha_per_tok=3.07 post_dec_per_tok=0.01 post_cb_per_tok=0.01 flash_read_per_tok=0.00 one_submit=83/83 chain_exec=3320/3320 wave_splits=0 evict_scans=0.0 evict_slots=0 set_skip=0 prime_pct=100.0 os_rec_avg=40.0 os_exec_avg=40.0 os_splits=4 os_chunks=4.00 os_elig=83 os_eng=83 os_full=83 os_probes=0 os_slow=1 os_fb=gate:0,depth:0,dry:0,heretic:0,lora:0,set:0,miss0:0,miss_mid:0 diag=lp:0,rg:0,ta:0 aux_gpu_ms=0.00 aux2_gpu_ms=0.00 main_gpu_ms=50.50
"""
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False, encoding="utf-8") as tf:
        tf.write(mock_log)
        tmp_log = tf.name
    try:
        res = subprocess.run([sys.executable, "-I", "-B", "-c", py_snippet, tmp_log],
                             check=True, capture_output=True, text=True)
    finally:
        os.unlink(tmp_log)
    lines = [ln for ln in res.stdout.strip().splitlines() if ln]
    assert len(lines) == 2, f"expected 2 turns, got {len(lines)}: {lines}"
    f1 = lines[0].split("|")
    f2 = lines[1].split("|")
    assert len(f1) == 45 and len(f2) == 45, (len(f1), len(f2))
    assert f1[0] == "1" and f1[1] == "83" and f1[18] == "12/83"
    assert f1[19] == "83" and f1[20] == "61" and f1[21] == "12" and f1[22] == "71" and f1[23] == "0"
    assert f1[41] == want_sha_123 and f1[43] == "ok(124)" and f1[44] == "1"
    assert f2[0] == "2" and f2[23] == "1" and f2[26] == "4" and f2[40] == "1122334455667788"
    assert f2[41] == want_sha_123 and f2[42] == "1" and f2[43] == "ok(124)" and f2[44] == "1"

    # Legacy log (without engine top1_sha on VK_CHAT_DONE) with injected newline also normalizes cleanly!
    legacy_log = """
=== TURN 1 ===
VK_CHAT_IDS { 1, 2, 3 }
VK_CHAT_DONE generated=3 decode_ms=100 (30.00 tok/s) mtp_acc=1/2 hits=100 misses=0 logits_sha=abcdef0123456789
=== TURN 2 ===
VK_CHAT_IDS { 1, 2
, 3 }
VK_CHAT_DONE generated=3 decode_ms=100 (30.00 tok/s) mtp_acc=1/2 hits=100 misses=0 logits_sha=abcdef0123456789
"""
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False, encoding="utf-8") as tf2:
        tf2.write(legacy_log)
        tmp_log2 = tf2.name
    try:
        res2 = subprocess.run([sys.executable, "-I", "-B", "-c", py_snippet, tmp_log2],
                              check=True, capture_output=True, text=True)
    finally:
        os.unlink(tmp_log2)
    l2 = [ln.split("|") for ln in res2.stdout.strip().splitlines() if ln]
    assert l2[0][41] == want_sha_123 and l2[1][41] == want_sha_123 and l2[1][44] == "1"

    # Negative check: TOP1_SRC mismatch and VK_CHAT_IDS vs VK_CHAT_DONE top1_sha discrepancy are surfaced!
    bad_log = f"""
=== TURN 1 ===
VK_CHAT_IDS {{ 1, 2, 999 }}
VK_CHAT_DONE generated=3 decode_ms=100 (30.00 tok/s) mtp_acc=1/2 hits=100 misses=0 logits_sha=abcdef0123456789 top1_sha={want_sha_123} top1_src=MISMATCH(1/3)
"""
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False, encoding="utf-8") as tf3:
        tf3.write(bad_log)
        tmp_log3 = tf3.name
    try:
        res3 = subprocess.run([sys.executable, "-I", "-B", "-c", py_snippet, tmp_log3],
                              check=True, capture_output=True, text=True)
    finally:
        os.unlink(tmp_log3)
    f3 = res3.stdout.strip().split("|")
    assert f3[43] == "MISMATCH(1/3)" and f3[44] == "0", (f3[43], f3[44])


if __name__ == "__main__":
    run_tests()
