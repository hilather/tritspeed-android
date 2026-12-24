//! Resolves TensorFold shared-store redirect pointer files (`TF_SHARED_REF_V1`) to their backing blob path.
//!
//! On Android app-specific external storage (FUSE / sdcardfs), POSIX hard links and symlinks are typically
//! disallowed. When hard-linking fails, the app stores each shared file once under
//! `<files>/shared/sha256/<first2>/<sha256>` and writes a tiny (~140 byte) redirect file at the model's
//! normal relative path. Both the Java app and the native engine resolve these redirects transparently.

const std = @import("std");
const Io = std.Io;

pub const magic = "TF_SHARED_REF_V1\n";
pub const max_ref_bytes: usize = 512;
const max_rel_depth: usize = 8;

fn isLowerHex(s: []const u8) bool {
    for (s) |ch| {
        const ok = (ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f');
        if (!ok) return false;
    }
    return true;
}

/// Validates a `TF_SHARED_REF_V1` redirect file body and returns its validated relative `target` slice,
/// or `null` if `content` is not a valid redirect file.
pub fn parseTarget(content: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, content, magic)) return null;
    var sha: ?[]const u8 = null;
    var size: ?u64 = null;
    var target: ?[]const u8 = null;

    var it = std.mem.splitScalar(u8, content[magic.len..], '\n');
    while (it.next()) |raw_line| {
        const line = if (raw_line.len > 0 and raw_line[raw_line.len - 1] == '\r')
            raw_line[0 .. raw_line.len - 1]
        else
            raw_line;
        if (line.len == 0) continue;
        if (std.mem.startsWith(u8, line, "sha256=")) {
            sha = line["sha256=".len..];
        } else if (std.mem.startsWith(u8, line, "size=")) {
            size = std.fmt.parseInt(u64, line["size=".len..], 10) catch return null;
        } else if (std.mem.startsWith(u8, line, "target=")) {
            target = line["target=".len..];
        } else {
            return null;
        }
    }

    const s = sha orelse return null;
    const sz = size orelse return null;
    const t = target orelse return null;
    if (s.len != 64 or !isLowerHex(s) or sz == 0) return null;
    if (!isValidTarget(t, s)) return null;
    return t;
}

fn isValidTarget(target: []const u8, sha256: []const u8) bool {
    if (target.len == 0 or target[0] == '/') return false;
    for (target) |ch| {
        if (ch == '\\' or ch == 0) return false;
    }
    var rest = target;
    var ups: usize = 0;
    while (std.mem.startsWith(u8, rest, "../")) {
        ups += 1;
        if (ups > max_rel_depth) return false;
        rest = rest[3..];
    }
    if (ups < 1) return false;

    var expected_buf: [14 + 2 + 1 + 64]u8 = undefined;
    const expected = std.fmt.bufPrint(&expected_buf, "shared/sha256/{s}/{s}", .{ sha256[0..2], sha256 }) catch return false;
    return std.mem.eql(u8, rest, expected);
}

/// Resolves a validated relative `../.../shared/sha256/<ab>/<sha>` target against `base_file_path`.
pub fn joinRelative(a: std.mem.Allocator, base_file_path: []const u8, rel_target: []const u8) ![:0]u8 {
    var dir: ?[]const u8 = std.fs.path.dirname(base_file_path);
    var rest = rel_target;
    while (std.mem.startsWith(u8, rest, "../")) {
        const cur = dir orelse return error.InvalidRedirectPath;
        dir = std.fs.path.dirname(cur);
        rest = rest[3..];
    }
    if (dir) |d| {
        if (d.len == 0 or std.mem.eql(u8, d, ".")) {
            return a.dupeSentinel(u8, rest, 0);
        }
        if (std.mem.eql(u8, d, "/")) {
            return std.fmt.allocPrintSentinel(a, "/{s}", .{rest}, 0);
        }
        return std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ d, rest }, 0);
    }
    return a.dupeSentinel(u8, rest, 0);
}

/// Inspects `path`; if it is a valid `TF_SHARED_REF_V1` redirect file, returns the newly-allocated
/// null-terminated target path (caller must free with `a.free`). Otherwise returns `null`.
///
/// Fast-paths immediately without reading file contents whenever the file size exceeds `max_ref_bytes` (512 B).
pub fn resolvePathZ(a: std.mem.Allocator, path: []const u8) !?[:0]u8 {
    if (path.len == 0) return null;
    const path_z = try a.dupeSentinel(u8, path, 0);
    defer a.free(path_z);

    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY });
    if (fd < 0) return null;
    defer _ = std.c.close(fd);

    const fsz = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (fsz < @as(i64, @intCast(magic.len)) or fsz > @as(i64, @intCast(max_ref_bytes))) return null;
    if (std.c.lseek(fd, 0, std.c.SEEK.SET) != 0) return null;

    var buf: [max_ref_bytes]u8 = undefined;
    const want: usize = @intCast(fsz);
    var got: usize = 0;
    while (got < want) {
        const n = std.c.read(fd, buf[got..want].ptr, want - got);
        if (n <= 0) return null;
        got += @intCast(n);
    }

    const rel_target = parseTarget(buf[0..got]) orelse return null;
    return try joinRelative(a, path, rel_target);
}

/// Reads `path` (following a `TF_SHARED_REF_V1` redirect if present) via `std.Io`.
pub fn readFileAlloc(a: std.mem.Allocator, io: Io, path: []const u8, limit: Io.Limit) ![]u8 {
    if (try resolvePathZ(a, path)) |resolved| {
        defer a.free(resolved);
        return Io.Dir.cwd().readFileAlloc(io, resolved, a, limit);
    }
    return Io.Dir.cwd().readFileAlloc(io, path, a, limit);
}

test "parseTarget accepts valid redirect and rejects traversal or garbage" {
    const sha = "566336d97ebfd9aeb83093cf024d40a73240790201dc6c4010e3aa442f189f63";
    const good =
        "TF_SHARED_REF_V1\n" ++
        "sha256=" ++ sha ++ "\n" ++
        "size=4320101152\n" ++
        "target=../shared/sha256/56/" ++ sha ++ "\n";
    const t = parseTarget(good) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("../shared/sha256/56/" ++ sha, t);

    const nested =
        "TF_SHARED_REF_V1\n" ++
        "sha256=" ++ sha ++ "\n" ++
        "size=13305274\n" ++
        "target=../../shared/sha256/56/" ++ sha ++ "\n";
    const t2 = parseTarget(nested) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("../../shared/sha256/56/" ++ sha, t2);

    // Reject absolute path, wrong hash prefix, traversal escape, normal JSON
    try std.testing.expect(parseTarget("{\"architectures\":[\"Qwen4\"]}") == null);
    try std.testing.expect(parseTarget("TF_SHARED_REF_V1\nsha256=" ++ sha ++ "\nsize=10\ntarget=/etc/passwd\n") == null);
    try std.testing.expect(parseTarget("TF_SHARED_REF_V1\nsha256=" ++ sha ++ "\nsize=10\ntarget=../shared/sha256/00/" ++ sha ++ "\n") == null);
    try std.testing.expect(parseTarget("TF_SHARED_REF_V1\nsha256=" ++ sha ++ "\nsize=0\ntarget=../shared/sha256/56/" ++ sha ++ "\n") == null);
    try std.testing.expect(parseTarget("TF_SHARED_REF_V1\nsha256=" ++ sha ++ "\nsize=10\ntarget=shared/sha256/56/" ++ sha ++ "\n") == null);
}

test "joinRelative and resolvePathZ resolve top-level and nested redirects on disk" {
    const a = std.testing.allocator;
    const sha = "a8ef46632c62dbc4a69372d806da844df0a7add1da899a8c9d4b973666f684e7";

    const joined1 = try joinRelative(a, "/storage/emulated/0/Android/data/pkg/files/OnePlane/config.json", "../shared/sha256/a8/" ++ sha);
    defer a.free(joined1);
    try std.testing.expectEqualStrings("/storage/emulated/0/Android/data/pkg/files/shared/sha256/a8/" ++ sha, joined1);

    const joined2 = try joinRelative(a, "/data/files/OnePlane/tokenizer-compat/tokenizer.json", "../../shared/sha256/a8/" ++ sha);
    defer a.free(joined2);
    try std.testing.expectEqualStrings("/data/files/shared/sha256/a8/" ++ sha, joined2);

    // End-to-end on-disk test using tmpDir
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    try tmp.dir.createDirPath(io, "shared/sha256/a8");
    try tmp.dir.createDirPath(io, "ModelB/tokenizer-compat");
    try tmp.dir.writeFile(io, .{ .sub_path = "shared/sha256/a8/" ++ sha, .data = "{\"ok\":true}" });
    try tmp.dir.writeFile(io, .{
        .sub_path = "ModelB/config.json",
        .data = "TF_SHARED_REF_V1\nsha256=" ++ sha ++ "\nsize=11\ntarget=../shared/sha256/a8/" ++ sha ++ "\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "ModelB/tokenizer-compat/chat_template.jinja",
        .data = "TF_SHARED_REF_V1\nsha256=" ++ sha ++ "\nsize=11\ntarget=../../shared/sha256/a8/" ++ sha ++ "\n",
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "ModelB/plain.json", .data = "{\"plain\":1}" });

    const root_path = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_path);

    const cfg_path = try std.fs.path.join(a, &.{ root_path, "ModelB", "config.json" });
    defer a.free(cfg_path);
    const cfg_bytes = try readFileAlloc(a, io, cfg_path, .limited(1024));
    defer a.free(cfg_bytes);
    try std.testing.expectEqualStrings("{\"ok\":true}", cfg_bytes);

    const nested_path = try std.fs.path.join(a, &.{ root_path, "ModelB", "tokenizer-compat", "chat_template.jinja" });
    defer a.free(nested_path);
    const nested_bytes = try readFileAlloc(a, io, nested_path, .limited(1024));
    defer a.free(nested_bytes);
    try std.testing.expectEqualStrings("{\"ok\":true}", nested_bytes);

    const plain_path = try std.fs.path.join(a, &.{ root_path, "ModelB", "plain.json" });
    defer a.free(plain_path);
    try std.testing.expect((try resolvePathZ(a, plain_path)) == null);
    const plain_bytes = try readFileAlloc(a, io, plain_path, .limited(1024));
    defer a.free(plain_bytes);
    try std.testing.expectEqualStrings("{\"plain\":1}", plain_bytes);
}
