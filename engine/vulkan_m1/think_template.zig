//! Reasoning effort handling and <think>/</think> special-token-preserving decode.
//! Added for Cinder fork (2026-12-14).
const std = @import("std");
const template = @import("template");
const tok = @import("tokenizer");

pub const ReasoningEffort = enum {
    off,
    low,
    high,
    xhigh,

    pub fn name(self: ReasoningEffort) []const u8 {
        return switch (self) {
            .off => "off",
            .low => "low",
            .high => "high",
            .xhigh => "xhigh",
        };
    }

    pub fn enabled(self: ReasoningEffort) bool {
        return self != .off;
    }

    pub fn parse(raw: ?[]const u8) ReasoningEffort {
        const s = raw orelse return .off;
        const trimmed = std.mem.trim(u8, s, " \t\r\n");
        if (trimmed.len == 0 or std.mem.eql(u8, trimmed, "off")) return .off;
        if (std.mem.eql(u8, trimmed, "low")) return .low;
        if (std.mem.eql(u8, trimmed, "high")) return .high;
        if (std.mem.eql(u8, trimmed, "xhigh")) return .xhigh;
        std.debug.print("VK_CHAT_WARN unknown TF_VK_REASONING_EFFORT='{s}', falling back to off\n", .{trimmed});
        return .off;
    }

    pub fn fromEnv() ReasoningEffort {
        if (std.c.getenv("TF_VK_REASONING_EFFORT")) |v| {
            return parse(std.mem.span(v));
        }
        return .off;
    }
};

pub const Rendered = struct {
    s: []u8,
    spans: []template.Span,
    effort: ReasoningEffort,

    pub fn deinit(self: *Rendered, a: std.mem.Allocator) void {
        a.free(self.s);
        a.free(self.spans);
    }
};

/// Render messages JSON against a Qwen4 chat template with explicit `effort` and `preserve_thinking=false`.
pub fn renderWithEffort(
    a: std.mem.Allocator,
    template_src: []const u8,
    specials_json: []const u8,
    messages_json: []const u8,
    effort: ReasoningEffort,
) !Rendered {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const temp = arena.allocator();

    const messages = try std.json.parseFromSlice(std.json.Value, temp, messages_json, .{ .allocate = .alloc_always });
    if (messages.value != .array) return error.InvalidChatMessages;
    const specials = try std.json.parseFromSlice(std.json.Value, temp, specials_json, .{ .allocate = .alloc_always });

    var compiled = try template.compile(temp, template_src, null);
    defer compiled.deinit();

    var context: std.json.ObjectMap = .empty;
    defer context.deinit(temp);
    try context.put(temp, "preserve_thinking", .{ .bool = false });
    if (effort == .off) {
        try context.put(temp, "enable_thinking", .{ .bool = false });
    } else {
        try context.put(temp, "enable_thinking", .{ .bool = true });
        try context.put(temp, "reasoning_effort", .{ .string = effort.name() });
    }

    const result = try template.renderMarked(temp, &compiled, messages.value, .null, .{ .object = context }, specials.value, true, null, null);
    const own = try a.dupe(u8, result.s);
    errdefer a.free(own);
    return .{
        .s = own,
        .spans = try a.dupe(template.Span, result.spans),
        .effort = effort,
    };
}

/// Decode generated token IDs with `skip_special_tokens=true` EXCEPT preserving `<think>` and `</think>`
/// delimiters (which are special tokens in Qwen4's tokenizer and would otherwise be stripped).
/// When `thinking_enabled` is true, prepends `<think>` because Qwen4's generation prompt already ends with `<think>`.
/// When `thinking_enabled` is false and no `<think>`/`</think>` token appears, output is byte-identical
/// to `tokenizer.decode(a, ids, true)`.
pub fn decodePreservingThink(
    a: std.mem.Allocator,
    tokenizer: *const tok.Tokenizer,
    ids: []const u32,
    thinking_enabled: bool,
) ![]u8 {
    const think_start = tokenizer.specialTokenId("<think>");
    const think_end = tokenizer.specialTokenId("</think>");

    var has_think_tok = false;
    if (think_start != null or think_end != null) {
        for (ids) |id| {
            if ((think_start != null and id == think_start.?) or (think_end != null and id == think_end.?)) {
                has_think_tok = true;
                break;
            }
        }
    }

    if (!thinking_enabled and !has_think_tok) {
        return tokenizer.decode(a, ids, true);
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);

    if (thinking_enabled) {
        // Only prepend <think> if the model didn't emit one as its very first token.
        const starts_with_think = ids.len > 0 and think_start != null and ids[0] == think_start.?;
        if (!starts_with_think) {
            try out.appendSlice(a, "<think>");
        }
    }

    var seg_start: usize = 0;
    for (ids, 0..) |id, idx| {
        const is_start = think_start != null and id == think_start.?;
        const is_end = think_end != null and id == think_end.?;
        if (is_start or is_end) {
            if (idx > seg_start) {
                const seg = try tokenizer.decode(a, ids[seg_start..idx], true);
                defer a.free(seg);
                try out.appendSlice(a, seg);
            }
            try out.appendSlice(a, if (is_start) "<think>" else "</think>");
            seg_start = idx + 1;
        }
    }
    if (seg_start < ids.len) {
        const tail = try tokenizer.decode(a, ids[seg_start..], true);
        defer a.free(tail);
        try out.appendSlice(a, tail);
    }

    return out.toOwnedSlice(a);
}

/// Scan one UTF-8 step for streaming incremental decode, matching `unicode.scan` / `unicode.appendLossy`
/// (Unicode 3.9 Table 3-7 maximal invalid subpart) while distinguishing an incomplete trailing prefix
/// that may still become valid when more bytes arrive.
const StreamUtf8Step = struct {
    len: usize,
    kind: enum { valid, invalid, incomplete },
};

fn scanStreamUtf8(s: []const u8, i: usize) StreamUtf8Step {
    const b = s[i];
    if (b < 0x80) return .{ .len = 1, .kind = .valid };
    var lo: u8 = 0x80;
    var hi: u8 = 0xBF;
    const need: usize = switch (b) {
        0xC2...0xDF => 1,
        0xE0...0xEF => 2,
        0xF0...0xF4 => 3,
        else => return .{ .len = 1, .kind = .invalid },
    };
    if (b == 0xE0) lo = 0xA0;
    if (b == 0xED) hi = 0x9F;
    if (b == 0xF0) lo = 0x90;
    if (b == 0xF4) hi = 0x8F;
    for (1..need + 1) |j| {
        if (i + j >= s.len) return .{ .len = s.len - i, .kind = .incomplete };
        if (s[i + j] < lo or s[i + j] > hi) return .{ .len = j, .kind = .invalid };
        lo = 0x80;
        hi = 0xBF;
    }
    return .{ .len = need + 1, .kind = .valid };
}

fn drainPendingUtf8(prefix: *std.ArrayList(u8), pending: *std.ArrayList(u8), a: std.mem.Allocator, flush_all: bool) !void {
    var i: usize = 0;
    const bytes = pending.items;
    while (i < bytes.len) {
        const st = scanStreamUtf8(bytes, i);
        switch (st.kind) {
            .valid => {
                try prefix.appendSlice(a, bytes[i .. i + st.len]);
                i += st.len;
            },
            .invalid => {
                try prefix.appendSlice(a, "\u{FFFD}");
                i += st.len;
            },
            .incomplete => {
                if (flush_all) {
                    try prefix.appendSlice(a, "\u{FFFD}");
                    i += st.len;
                } else {
                    break;
                }
            },
        }
    }
    if (i > 0) {
        const rem = bytes.len - i;
        if (rem > 0) std.mem.copyForwards(u8, pending.items[0..rem], pending.items[i..]);
        pending.shrinkRetainingCapacity(rem);
    }
}

fn appendPendingLossy(out: *std.ArrayList(u8), a: std.mem.Allocator, pending: []const u8) !void {
    var i: usize = 0;
    while (i < pending.len) {
        const st = scanStreamUtf8(pending, i);
        if (st.kind == .valid) {
            try out.appendSlice(a, pending[i .. i + st.len]);
        } else {
            try out.appendSlice(a, "\u{FFFD}");
        }
        i += st.len;
    }
}

fn isPureByteLevelDecoder(d: anytype) bool {
    return switch (d.*) {
        .byte_level => true,
        .sequence => |items| items.len == 1 and isPureByteLevelDecoder(&items[0]),
        else => false,
    };
}

/// Incremental O(1)-per-token streaming decoder:
/// - For byte-level BPE decoders (Qwen4), decodes only newly arrived tokens via `tokenBytes`, drains
///   complete UTF-8 sequences into `prefix`, and returns `prefix.items` with zero copies when aligned.
/// - For context-dependent decoders, falls back to caching up through the last `<think>`/`</think>`.
pub const StreamDecoder = struct {
    tokenizer: *const tok.Tokenizer,
    think_start: ?u32,
    think_end: ?u32,
    thinking_enabled: bool,
    incremental_byte_level: bool,
    prefix: std.ArrayList(u8) = .empty,
    pending_raw: std.ArrayList(u8) = .empty,
    prefix_tok_end: usize = 0,
    started: bool = false,
    out_buf: std.ArrayList(u8) = .empty,

    pub fn init(tokenizer: *const tok.Tokenizer, thinking_enabled: bool) StreamDecoder {
        const inc = if (tokenizer.decoder) |*d| isPureByteLevelDecoder(d) else false;
        return .{
            .tokenizer = tokenizer,
            .think_start = tokenizer.specialTokenId("<think>"),
            .think_end = tokenizer.specialTokenId("</think>"),
            .thinking_enabled = thinking_enabled,
            .incremental_byte_level = inc,
        };
    }

    pub fn deinit(self: *StreamDecoder, a: std.mem.Allocator) void {
        self.prefix.deinit(a);
        self.pending_raw.deinit(a);
        self.out_buf.deinit(a);
    }

    /// Returns a borrowed slice of the full cumulative UTF-8 text for `ids[0..n]` (valid until next call).
    pub fn decode(self: *StreamDecoder, a: std.mem.Allocator, ids: []const u32) ![]const u8 {
        if (ids.len < self.prefix_tok_end) {
            self.prefix.clearRetainingCapacity();
            self.pending_raw.clearRetainingCapacity();
            self.prefix_tok_end = 0;
            self.started = false;
        }
        if (!self.started and self.thinking_enabled) {
            if (ids.len == 0) return "<think>";
            self.started = true;
            const starts_with_think = self.think_start != null and ids[0] == self.think_start.?;
            if (!starts_with_think) {
                try self.prefix.appendSlice(a, "<think>");
            }
        }
        if (self.incremental_byte_level) {
            var idx = self.prefix_tok_end;
            while (idx < ids.len) : (idx += 1) {
                const id = ids[idx];
                const is_start = self.think_start != null and id == self.think_start.?;
                const is_end = self.think_end != null and id == self.think_end.?;
                if (is_start or is_end) {
                    if (self.pending_raw.items.len > 0) {
                        try drainPendingUtf8(&self.prefix, &self.pending_raw, a, true);
                    }
                    try self.prefix.appendSlice(a, if (is_start) "<think>" else "</think>");
                    continue;
                }
                const piece = self.tokenizer.id_to_token.get(id) orelse continue;
                if (self.tokenizer.specials.contains(piece)) continue;
                const raw = (try self.tokenizer.tokenBytes(a, id)) orelse {
                    // Unexpected non-local fallback: should never happen when incremental_byte_level is true.
                    self.incremental_byte_level = false;
                    self.prefix.clearRetainingCapacity();
                    self.pending_raw.clearRetainingCapacity();
                    self.prefix_tok_end = 0;
                    self.started = false;
                    return self.decode(a, ids);
                };
                defer a.free(raw);
                if (raw.len > 0) {
                    if (self.pending_raw.items.len == 0 and std.unicode.utf8ValidateSlice(raw)) {
                        try self.prefix.appendSlice(a, raw);
                    } else {
                        try self.pending_raw.appendSlice(a, raw);
                        try drainPendingUtf8(&self.prefix, &self.pending_raw, a, false);
                    }
                }
            }
            self.prefix_tok_end = ids.len;
            if (self.pending_raw.items.len == 0) {
                return self.prefix.items;
            }
            self.out_buf.clearRetainingCapacity();
            try self.out_buf.appendSlice(a, self.prefix.items);
            try appendPendingLossy(&self.out_buf, a, self.pending_raw.items);
            return self.out_buf.items;
        }
        // Advance cached prefix across any newly arrived <think> or </think> token boundaries.
        var idx = self.prefix_tok_end;
        while (idx < ids.len) : (idx += 1) {
            const id = ids[idx];
            const is_start = self.think_start != null and id == self.think_start.?;
            const is_end = self.think_end != null and id == self.think_end.?;
            if (is_start or is_end) {
                if (idx > self.prefix_tok_end) {
                    const seg = try self.tokenizer.decode(a, ids[self.prefix_tok_end..idx], true);
                    defer a.free(seg);
                    try self.prefix.appendSlice(a, seg);
                }
                try self.prefix.appendSlice(a, if (is_start) "<think>" else "</think>");
                self.prefix_tok_end = idx + 1;
            }
        }
        self.out_buf.clearRetainingCapacity();
        try self.out_buf.appendSlice(a, self.prefix.items);
        if (self.prefix_tok_end < ids.len) {
            const tail = try self.tokenizer.decode(a, ids[self.prefix_tok_end..], true);
            defer a.free(tail);
            try self.out_buf.appendSlice(a, tail);
        }
        return self.out_buf.items;
    }
};

test "incremental UTF-8 streaming matches full lossy scan across split multibyte and invalid bytes" {
    const a = std.testing.allocator;
    // Mix of ASCII, 2-byte (é), 3-byte (中), 4-byte emoji (🚀), invalid bytes (0xFF, 0xC0, 0xED 0xA0), split byte-by-byte.
    const stream = "Hi \xC3\xA9 \xE4\xB8\xAD \xF0\x9F\x9A\x80 \xFF \xC0\xAF \xED\xA0\x80 end\xF0\x9F";
    var prefix: std.ArrayList(u8) = .empty;
    defer prefix.deinit(a);
    var pending: std.ArrayList(u8) = .empty;
    defer pending.deinit(a);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    var ref: std.ArrayList(u8) = .empty;
    defer ref.deinit(a);

    for (0..stream.len) |n| {
        try pending.append(a, stream[n]);
        try drainPendingUtf8(&prefix, &pending, a, false);
        out.clearRetainingCapacity();
        try out.appendSlice(a, prefix.items);
        try appendPendingLossy(&out, a, pending.items);

        ref.clearRetainingCapacity();
        try appendPendingLossy(&ref, a, stream[0 .. n + 1]);
        try std.testing.expectEqualStrings(ref.items, out.items);
    }
    try drainPendingUtf8(&prefix, &pending, a, true);
    try std.testing.expectEqual(@as(usize, 0), pending.items.len);
    ref.clearRetainingCapacity();
    try appendPendingLossy(&ref, a, stream);
    try std.testing.expectEqualStrings(ref.items, prefix.items);
}

test "ReasoningEffort.parse handles valid and invalid values" {
    try std.testing.expectEqual(ReasoningEffort.off, ReasoningEffort.parse(null));
    try std.testing.expectEqual(ReasoningEffort.off, ReasoningEffort.parse(""));
    try std.testing.expectEqual(ReasoningEffort.off, ReasoningEffort.parse("off"));
    try std.testing.expectEqual(ReasoningEffort.low, ReasoningEffort.parse("low"));
    try std.testing.expectEqual(ReasoningEffort.high, ReasoningEffort.parse("high"));
    try std.testing.expectEqual(ReasoningEffort.xhigh, ReasoningEffort.parse("xhigh"));
    try std.testing.expectEqual(ReasoningEffort.off, ReasoningEffort.parse("extreme"));
    try std.testing.expectEqual(ReasoningEffort.off, ReasoningEffort.parse("HIGH"));
}
