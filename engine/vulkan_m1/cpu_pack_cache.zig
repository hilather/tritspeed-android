const std = @import("std");

const c = struct {
    pub extern "c" fn ts_cpu_int8_pack_2bit(ptq_src: [*]const u8, rows: u32, k: u32, planes: u32, dst_2bit: [*]u8) usize;
    pub extern "c" fn ts_cpu_int8_ptq3_sm_bytes(rows: u32, k: u32, planes: u32) usize;
    pub extern "c" fn ts_cpu_int8_pack_ptq3_sm(ptq_src: [*]const u8, rows: u32, k: u32, planes: u32, dst_sm: [*]u8) usize;
};

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

/// Bounded pack-once sidecar cache for CPU INT8 layouts requiring weight re-packing (2bit and tbl16/ptq3_sm).
/// Allocated ONLY when cpu_int8_mode != 0 and layout is 2bit or tbl16 (0 bytes on default path or direct layout).
/// Uses per-layer epoch pinning (`beginLayer()`) so a slot hit or packed in the current layer is never
/// evicted by a subsequent miss in the same layer while workers still reference its buffers.
pub const CpuPackCache = struct {
    const Slot = struct {
        key: i32 = -1,
        planes: u32 = 0,
        epoch: u64 = 0,
        gu: []u8 = &.{},
        dn: []u8 = &.{},
    };
    layout: u32,
    d_model: u32,
    d_ff: u32,
    slots: []Slot,
    key_to_slot: []i32,
    next_evict: usize = 0,
    cur_epoch: u64 = 1,

    pub fn init(a: std.mem.Allocator, layout: u32, d_model: u32, d_ff: u32, budget_mb: usize) !?CpuPackCache {
        if (budget_mb == 0 or (layout != 1 and layout != 5)) return null;
        const max_gu: usize = if (layout == 1)
            @as(usize, 2 * d_ff) * @as(usize, d_model / 128) * 2 * 34
        else
            2 * c.ts_cpu_int8_ptq3_sm_bytes(d_ff, d_model, 2);
        const max_dn: usize = if (layout == 1)
            @as(usize, d_model) * @as(usize, d_ff / 128) * 2 * 34
        else
            c.ts_cpu_int8_ptq3_sm_bytes(d_model, d_ff, 2);
        const slot_bytes = max_gu + max_dn;
        if (slot_bytes == 0) return null;
        const budget_bytes = budget_mb * 1024 * 1024;
        const cap: usize = @max(@as(usize, 16), @min(@as(usize, 512), budget_bytes / slot_bytes));
        const slots = try a.alloc(Slot, cap);
        errdefer a.free(slots);
        var inited: usize = 0;
        errdefer for (0..inited) |i| {
            a.free(slots[i].gu);
            a.free(slots[i].dn);
        };
        for (0..cap) |i| {
            const gu = try a.alloc(u8, max_gu);
            errdefer a.free(gu);
            const dn = try a.alloc(u8, max_dn);
            slots[i] = .{ .key = -1, .planes = 0, .epoch = 0, .gu = gu, .dn = dn };
            inited = i + 1;
        }
        const k2s = try a.alloc(i32, 41 * 256);
        @memset(k2s, -1);
        return .{
            .layout = layout,
            .d_model = d_model,
            .d_ff = d_ff,
            .slots = slots,
            .key_to_slot = k2s,
            .next_evict = 0,
            .cur_epoch = 1,
        };
    }

    pub fn deinit(self: *CpuPackCache, a: std.mem.Allocator) void {
        for (self.slots) |sl| {
            a.free(sl.gu);
            a.free(sl.dn);
        }
        a.free(self.slots);
        a.free(self.key_to_slot);
    }

    /// Advance the layer epoch before building a layer's CPU job list.
    /// Guarantees no slot returned during this layer can be evicted by another expert in the same layer.
    pub fn beginLayer(self: *CpuPackCache) void {
        self.cur_epoch +%= 1;
        if (self.cur_epoch == 0) {
            for (self.slots) |*sl| sl.epoch = 0;
            self.cur_epoch = 1;
        }
    }

    pub fn getOrPack(self: *CpuPackCache, key: i32, rec_ptr: [*]const u8, planes: u32, pack_ns_out: ?*u64) struct { gu: ?[*]const u8, dn: ?[*]const u8, hit: bool } {
        const uk: usize = @intCast(key);
        const cur = self.key_to_slot[uk];
        if (cur >= 0) {
            const sl = &self.slots[@intCast(cur)];
            if (sl.key == key and sl.planes == planes) {
                sl.epoch = self.cur_epoch;
                return .{ .gu = sl.gu.ptr, .dn = sl.dn.ptr, .hit = true };
            }
        }
        var found: ?usize = null;
        for (0..self.slots.len) |step| {
            const cand = (self.next_evict + step) % self.slots.len;
            if (self.slots[cand].epoch != self.cur_epoch) {
                found = cand;
                break;
            }
        }
        const vidx = found orelse return .{ .gu = null, .dn = null, .hit = false };
        const t0: u64 = if (pack_ns_out != null) nowNs() else 0;
        self.next_evict = (vidx + 1) % self.slots.len;
        const sl = &self.slots[vidx];
        if (sl.key >= 0) {
            self.key_to_slot[@intCast(sl.key)] = -1;
        }
        const raw_gu_row: usize = @as(usize, self.d_model / 128) * @as(usize, planes) * 28;
        const raw_gu_half: usize = @as(usize, self.d_ff) * raw_gu_row;
        const raw_gu_bytes: usize = 2 * raw_gu_half;
        if (self.layout == 1) {
            _ = c.ts_cpu_int8_pack_2bit(rec_ptr, 2 * self.d_ff, self.d_model, planes, sl.gu.ptr);
            _ = c.ts_cpu_int8_pack_2bit(rec_ptr + raw_gu_bytes, self.d_model, self.d_ff, planes, sl.dn.ptr);
        } else {
            const g_sz = c.ts_cpu_int8_ptq3_sm_bytes(self.d_ff, self.d_model, planes);
            _ = c.ts_cpu_int8_pack_ptq3_sm(rec_ptr, self.d_ff, self.d_model, planes, sl.gu.ptr);
            _ = c.ts_cpu_int8_pack_ptq3_sm(rec_ptr + raw_gu_half, self.d_ff, self.d_model, planes, sl.gu.ptr + g_sz);
            _ = c.ts_cpu_int8_pack_ptq3_sm(rec_ptr + raw_gu_bytes, self.d_model, self.d_ff, planes, sl.dn.ptr);
        }
        sl.key = key;
        sl.planes = planes;
        sl.epoch = self.cur_epoch;
        self.key_to_slot[uk] = @intCast(vidx);
        if (pack_ns_out) |pns| pns.* += nowNs() - t0;
        return .{ .gu = sl.gu.ptr, .dn = sl.dn.ptr, .hit = false };
    }
};

test "CpuPackCache never evicts a same-layer hit slot at next_evict (2bit and tbl16)" {
    const a = std.testing.allocator;
    const D: u32 = 256;
    const MI: u32 = 128;
    const planes: u32 = 2;
    const raw_gu_bytes: usize = @as(usize, 2 * MI) * @as(usize, D / 128) * planes * 28;
    const raw_dn_bytes: usize = @as(usize, D) * @as(usize, MI / 128) * planes * 28;
    const rec_bytes = raw_gu_bytes + raw_dn_bytes;

    // 28 distinct synthetic expert records with unique byte patterns (covers cap <= 20 + overflow).
    var recs: [28][]u8 = undefined;
    for (0..28) |i| {
        recs[i] = try a.alloc(u8, rec_bytes);
        for (recs[i], 0..) |*b, j| {
            b.* = @truncate((i * 37 + j * 13 + 7) & 0xff);
        }
    }
    defer for (0..28) |i| a.free(recs[i]);

    for ([_]u32{ 1, 5 }) |layout| {
        // Minimal budget -> small bounded cache (20 slots for 2bit, 16 slots for tbl16 at D=256, MI=128).
        var cpc = (try CpuPackCache.init(a, layout, D, MI, 1)).?;
        defer cpc.deinit(a);
        const n_slots = cpc.slots.len;
        try std.testing.expect(n_slots >= 16 and n_slots <= 24);

        // Fill all n_slots across separate layers so next_evict wraps back to slot 0 (holding key 0).
        for (0..n_slots) |k| {
            cpc.beginLayer();
            const r = cpc.getOrPack(@intCast(k), recs[k].ptr, planes, null);
            try std.testing.expect(!r.hit);
            try std.testing.expect(r.gu != null and r.dn != null);
        }
        try std.testing.expectEqual(@as(usize, 0), cpc.next_evict);

        // Snapshot expected packed bytes for key 0.
        const gu_len = cpc.slots[0].gu.len;
        const dn_len = cpc.slots[0].dn.len;
        const expect_gu0 = try a.dupe(u8, cpc.slots[0].gu);
        defer a.free(expect_gu0);
        const expect_dn0 = try a.dupe(u8, cpc.slots[0].dn);
        defer a.free(expect_dn0);

        // Same-layer collision: key 0 hits slot 0 (right at next_evict == 0),
        // then 4 misses arrive in the SAME layer. Slot 0 must stay pinned and intact!
        cpc.beginLayer();
        const hit0 = cpc.getOrPack(0, recs[0].ptr, planes, null);
        try std.testing.expect(hit0.hit);
        try std.testing.expectEqual(@intFromPtr(cpc.slots[0].gu.ptr), @intFromPtr(hit0.gu.?));

        var miss_ptrs: [4]usize = undefined;
        for (0..4) |m| {
            const k: i32 = @intCast(n_slots + m);
            const mr = cpc.getOrPack(k, recs[n_slots + m].ptr, planes, null);
            try std.testing.expect(!mr.hit);
            try std.testing.expect(mr.gu != null and mr.dn != null);
            try std.testing.expect(@intFromPtr(mr.gu.?) != @intFromPtr(hit0.gu.?));
            miss_ptrs[m] = @intFromPtr(mr.gu.?);
        }
        // Verify key 0's packed weights in slot 0 were NOT overwritten!
        try std.testing.expectEqualSlices(u8, expect_gu0, hit0.gu.?[0..gu_len]);
        try std.testing.expectEqualSlices(u8, expect_dn0, hit0.dn.?[0..dn_len]);
        // All 4 misses must have landed in distinct slots.
        for (0..4) |i| {
            for (i + 1..4) |j| {
                try std.testing.expect(miss_ptrs[i] != miss_ptrs[j]);
            }
        }

        // Fill an entire n_slots-expert layer mixing hits (keys 0, 5, n_slots..n_slots+3) and misses,
        // verifying all n_slots are distinct and an (n_slots+1)-th request gracefully returns null instead of corrupting!
        cpc.beginLayer();
        var layer_ptrs: [24]usize = undefined;
        var idx: usize = 0;
        const hit_keys = [_]i32{ 0, 5, @intCast(n_slots), @intCast(n_slots + 1), @intCast(n_slots + 2), @intCast(n_slots + 3) };
        for (hit_keys) |hk| {
            const rec_idx: usize = @intCast(hk);
            const r = cpc.getOrPack(hk, recs[rec_idx].ptr, planes, null);
            try std.testing.expect(r.hit);
            layer_ptrs[idx] = @intFromPtr(r.gu.?);
            idx += 1;
        }
        var m_idx: usize = 0;
        while (idx < n_slots) : ({ idx += 1; m_idx += 1; }) {
            const mk: i32 = @intCast(100 + m_idx);
            const r = cpc.getOrPack(mk, recs[m_idx].ptr, planes, null);
            try std.testing.expect(!r.hit);
            try std.testing.expect(r.gu != null);
            layer_ptrs[idx] = @intFromPtr(r.gu.?);
        }
        for (0..n_slots) |i| {
            for (i + 1..n_slots) |j| {
                try std.testing.expect(layer_ptrs[i] != layer_ptrs[j]);
            }
        }
        // Extra unique expert in same fully-pinned layer must return null rather than evicting an in-flight slot.
        const overflow = cpc.getOrPack(200, recs[0].ptr, planes, null);
        try std.testing.expect(!overflow.hit and overflow.gu == null and overflow.dn == null);
        // Key 0 is still byte-identical.
        try std.testing.expectEqualSlices(u8, expect_gu0, hit0.gu.?[0..gu_len]);
        try std.testing.expectEqualSlices(u8, expect_dn0, hit0.dn.?[0..dn_len]);
    }
}
