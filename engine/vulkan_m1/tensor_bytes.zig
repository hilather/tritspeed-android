//! Byte ranges of checkpoint tensors for the Vulkan loaders.

/// Bytes [from, from + len) of tensor `name`: a slice of its mapping, or, when the reader maps tensors one at a
/// time, read into `buf` (len <= buf.len) so a lookup row never maps its whole table.
pub fn slice(r: anytype, name: []const u8, from: usize, len: usize, buf: []u8) ![]const u8 {
    if (!r.lazy) {
        const t = try r.get(name);
        if (from > t.bytes.len or len > t.bytes.len - from) return error.ShortRead;
        return t.bytes[from..][0..len];
    }
    try r.checkpoint.readAt(name, from, buf[0..len]);
    return buf[0..len];
}
