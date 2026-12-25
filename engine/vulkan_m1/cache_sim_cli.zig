//! Standalone CLI trace-driven simulator for expert-cache policies (`cache_policy.zig`).
//!
//! Usage:
//!   # Run synthetic benchmark suite (tight 3584 MB NPU-reserve, full 5458 MB, topic-shift, prefill+decode):
//!   zig run -lc engine/vulkan_m1/cache_sim_cli.zig
//!
//!   # Replay a real phone trace dumped via TF_VK_EXPERT_TRACE=<path>:
//!   zig run -lc engine/vulkan_m1/cache_sim_cli.zig -- --trace /path/to/trace.bin --slots 4800 --pf-max 2
const std = @import("std");
const cp = @import("cache_policy.zig");

fn modeName(m: cp.SimPolicyMode) []const u8 {
    return switch (m) {
        .baseline => "baseline(off)",
        .no_prefetch => "no_prefetch",
        .bonus_no_prefetch => "bonus_no_pf",
        .bonus_only => "bonus(k=1_leg)",
        .prefetch_k1 => "prefetch_k1",
        .prefetch_k2 => "prefetch_k2",
        .prefetch_k3 => "prefetch_k3",
        .prefetch_prev => "prefetch_prev",
        .bonus_k2 => "both(bonus+k2)",
        .bonus_k3 => "both(bonus+k3)",
    };
}

fn runSuite(a: std.mem.Allocator, title: []const u8, steps: []const cp.SimStep, slots: usize, pf_max: usize, top_k: usize) !void {
    std.debug.print("\n=== {s} (slots={d}, pf_max={d}, steps={d}) ===\n", .{ title, slots, pf_max, steps.len });
    std.debug.print("{s:<16} {s:>8} {s:>9} {s:>8} {s:>7} {s:>7} {s:>6} {s:>7} {s:>7} {s:>8} {s:>8} {s:>9} {s:>8}\n", .{
        "policy", "miss/stp", "misses", "loads", "hit%", "pf_iss", "pf_use", "pf_late", "pf_wst", "pred%", "soon_ev", "poll_ev", "stall_ms",
    });
    const modes = [_]cp.SimPolicyMode{
        .baseline,
        .no_prefetch,
        .bonus_no_prefetch,
        .bonus_only,
        .prefetch_k1,
        .prefetch_k2,
        .prefetch_k3,
        .prefetch_prev,
        .bonus_k2,
        .bonus_k3,
    };
    var base_hash: u64 = 0;
    for (modes, 0..) |m, idx| {
        const r = try cp.simulateTrace(a, steps, slots, pf_max, m, top_k);
        if (idx == 0) {
            base_hash = r.routing_hash;
        } else if (r.routing_hash != base_hash) {
            std.debug.print("ERROR: routing hash mismatch on {s}!\n", .{modeName(m)});
            return error.RoutingHashMismatch;
        }
        std.debug.print("{s:<16} {d:>8.2} {d:>9} {d:>8} {d:>6.2}% {d:>7} {d:>6} {d:>7} {d:>7} {d:>7.1}% {d:>8} {d:>9} {d:>8.2}\n", .{
            modeName(m),
            r.stats.missesPerStep(),
            r.stats.demand_misses,
            r.flash_loads,
            r.hit_rate_pct,
            r.stats.pf_issued,
            r.stats.pf_used,
            r.stats.pf_late,
            r.stats.pf_wasted,
            r.stats.predHitRatePct(),
            r.stats.soon_reused_evictions,
            r.stats.pf_pollution_evictions,
            r.est_flash_stall_ms_per_step,
        });
    }
    std.debug.print("routing_bit_identity=PASS (hash=0x{x:0>16})\n", .{base_hash});
}

pub fn main(init: std.process.Init.Minimal) !void {
    const a = std.heap.c_allocator;
    var trace_path: ?[:0]const u8 = null;
    var slots: usize = 3200;
    var pf_max: usize = 2;

    if (std.c.getenv("TF_SIM_TRACE")) |p| {
        const s = std.mem.span(p);
        if (s.len > 0) trace_path = s;
    }
    if (std.c.getenv("TF_SIM_SLOTS")) |p| {
        slots = std.fmt.parseInt(usize, std.mem.span(p), 10) catch 3200;
    }
    if (std.c.getenv("TF_SIM_PF_MAX")) |p| {
        pf_max = std.fmt.parseInt(usize, std.mem.span(p), 10) catch 2;
    }

    var it = init.args.iterate();
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--trace")) {
            if (it.next()) |v| trace_path = v;
        } else if (std.mem.eql(u8, arg, "--slots")) {
            if (it.next()) |v| slots = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, arg, "--pf-max")) {
            if (it.next()) |v| pf_max = try std.fmt.parseInt(usize, v, 10);
        }
    }

    if (trace_path) |tp| {
        var tr = try cp.loadTraceFile(a, tp.ptr);
        defer tr.deinit(a);
        const steps = try cp.traceEventsToSimSteps(a, tr);
        defer a.free(steps);
        try runSuite(a, "Recorded Phone Trace Replay", steps, slots, pf_max, tr.top_k);
        return;
    }

    // Scenario 1: Tight cache (3,584 MB NPU-reserve regime, ~3,200 twinplane slots, stationary + bursts)
    {
        const steps = try cp.generateSyntheticTrace(a, .{
            .n_steps = 300,
            .phase_len = 60,
            .prefill_steps = 0,
            .seed = 0x20261225,
        });
        defer a.free(steps);
        try runSuite(a, "Decode Tight (3584 MB NPU-reserve equiv, 3200 slots)", steps, 3200, pf_max, 8);
    }

    // Scenario 2: Full GPU cache (5,458 MB twinplane regime, ~4,800 slots)
    {
        const steps = try cp.generateSyntheticTrace(a, .{
            .n_steps = 300,
            .phase_len = 60,
            .prefill_steps = 0,
            .seed = 0x20261226,
        });
        defer a.free(steps);
        try runSuite(a, "Decode Full (5458 MB twinplane equiv, 4800 slots)", steps, 4800, pf_max, 8);
    }

    // Scenario 3: 4.8k Prefill streaming followed by 250-step thinking decode (cold-admission stress!)
    {
        const steps = try cp.generateSyntheticTrace(a, .{
            .n_steps = 250,
            .phase_len = 50,
            .prefill_steps = 40,
            .seed = 0x20261227,
        });
        defer a.free(steps);
        try runSuite(a, "4.8k Read + Answer (3200 slots, prefill+decode)", steps, 3200, pf_max, 8);
    }

    // Scenario 4: Rapid topic shifts (thinking high reasoning chains, phase_len=25)
    {
        const steps = try cp.generateSyntheticTrace(a, .{
            .n_steps = 300,
            .phase_len = 25,
            .prefill_steps = 0,
            .recency_pct = 50,
            .seed = 0x20261228,
        });
        defer a.free(steps);
        try runSuite(a, "Thinking High Topic-Shift Stress (3200 slots)", steps, 3200, pf_max, 8);
    }
}
