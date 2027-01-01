#!/usr/bin/env python3
"""Patch ThinkOffApp/TensorFold (phone-preview) to add runtime system prompt, reasoning effort, role-aware turns, token-limit reporting, history seeding, prefix preservation, and sampling controls."""

from __future__ import annotations

import sys
from pathlib import Path


def replace_once(src: str, target: str, replacement: str, label: str) -> str:
    count = src.count(target)
    if count != 1:
        raise RuntimeError(f"Expected 1 occurrence for {label}, found {count}")
    return src.replace(target, replacement, 1)


def patch_qwen4_app_lib(path: Path) -> None:
    src = path.read_text(encoding="utf-8")

    # 1. Replace Message struct to support optional reasoning field cleanly alongside content.
    src = replace_once(
        src,
        "const Message = struct { role: []const u8, content: []u8 };\n",
        "const Message = struct { role: []const u8, content: []u8, reasoning: ?[]u8 = null };\n",
        "Message struct",
    )

    # 2. Add system_owned, reasoning_effort, synced_history_len, top_p, presence_penalty, and seen_pen to Session.
    src = replace_once(
        src,
        '    /// TF_QWEN4_SYSTEM at open: a system message that heads every conversation (empty: none, as the references).\n    system: []const u8 = "",\n',
        '    /// TF_QWEN4_SYSTEM at open: a system message that heads every conversation (empty: none, as the references).\n    system: []const u8 = "",\n    system_owned: ?[]u8 = null,\n    reasoning_effort: u8 = 0,\n    synced_history_len: usize = 0,\n    top_p: f32 = 0.95,\n    presence_penalty: f32 = 0.0,\n    seen_pen: []u8 = &.{},\n',
        "Session fields",
    )

    # 3. Allocate seen_pen buffer in openSession for O(1) presence penalty tracking.
    src = replace_once(
        src,
        "    s.slot = try s.e.lease();\n    stats.load_seconds = now() - t0;\n",
        "    s.slot = try s.e.lease();\n    const seen = try a.alloc(u8, vocab_n);\n    @memset(seen, 0);\n    s.seen_pen = seen;\n    stats.load_seconds = now() - t0;\n",
        "openSession seen_pen alloc",
    )

    # 4. Free m.reasoning if allocated and clear synced_history_len in clearConversation.
    src = replace_once(
        src,
        "fn clearConversation(s: *Session) void {\n    for (s.history.items) |m| s.a.free(m.content);\n    s.history.clearRetainingCapacity();\n    s.said.clearRetainingCapacity();\n    s.pending.clearRetainingCapacity();\n    s.open = null;\n",
        "fn clearConversation(s: *Session) void {\n    for (s.history.items) |m| {\n        s.a.free(m.content);\n        if (m.reasoning) |r| s.a.free(r);\n    }\n    s.history.clearRetainingCapacity();\n    s.said.clearRetainingCapacity();\n    s.pending.clearRetainingCapacity();\n    s.open = null;\n    s.synced_history_len = 0;\n",
        "clearConversation",
    )

    # 5. Pass optional reasoning in renderStarts and honor s.reasoning_effort (0=off, 1=low, 2=high).
    src = replace_once(
        src,
        '    for (s.history.items) |m| {\n        var o: std.json.ObjectMap = .empty;\n        try o.put(a, "role", .{ .string = m.role });\n        try o.put(a, "content", .{ .string = m.content });\n        try list.append(.{ .object = o });\n    }\n    var context: std.json.ObjectMap = .empty;\n    try context.put(a, "enable_thinking", .{ .bool = false });\n',
        '    for (s.history.items) |m| {\n        var o: std.json.ObjectMap = .empty;\n        try o.put(a, "role", .{ .string = m.role });\n        try o.put(a, "content", .{ .string = m.content });\n        if (m.reasoning) |r| try o.put(a, "reasoning", .{ .string = r });\n        try list.append(.{ .object = o });\n    }\n    var context: std.json.ObjectMap = .empty;\n    const eff_str: []const u8 = switch (s.reasoning_effort) {\n        1 => "low",\n        2 => "high",\n        else => "off",\n    };\n    try context.put(a, "enable_thinking", .{ .bool = s.reasoning_effort != 0 });\n    try context.put(a, "reasoning_effort", .{ .string = eff_str });\n',
        "renderStarts",
    )

    # 6. Apply O(1) presence penalty and configurable top_p inside sample().
    src = replace_once(
        src,
        "    for (logits, 0..) |h, i| {\n        const v = bf16(h);\n        if (!(v > vals[k - 1])) continue;\n",
        "    for (logits, 0..) |h, i| {\n        const raw_v = bf16(h);\n        const v = if (s.presence_penalty > 0 and i < s.seen_pen.len and s.seen_pen[i] != 0) raw_v - s.presence_penalty else raw_v;\n        if (!(v > vals[k - 1])) continue;\n",
        "sample presence_penalty",
    )
    src = replace_once(
        src,
        "        if (mass >= 0.95) break;\n",
        "        if (mass >= s.top_p) break;\n",
        "sample top_p",
    )

    # 7. Support explicit role ("user" or "tool") in chatTurn while preserving incremental KV stream.
    src = replace_once(
        src,
        'fn chatTurn(s: *Session, text: []const u8, max_new: usize, temperature: f32, piece: ?Piece, user: ?*anyopaque, stats: *Stats) !void {\n    const a = s.a;\n    var arena = std.heap.ArenaAllocator.init(a);\n    defer arena.deinit();\n    const ta = arena.allocator();\n    const pool = M.objc.Pool.push();\n    defer pool.pop();\n    if (!s.e.healthy()) return error.Qwen4EngineFailed;\n    try s.history.append(a, .{ .role = "user", .content = try a.dupe(u8, text) });\n',
        'fn chatTurn(s: *Session, role: []const u8, text: []const u8, max_new: usize, temperature: f32, piece: ?Piece, user: ?*anyopaque, stats: *Stats) !void {\n    const a = s.a;\n    var arena = std.heap.ArenaAllocator.init(a);\n    defer arena.deinit();\n    const ta = arena.allocator();\n    const pool = M.objc.Pool.push();\n    defer pool.pop();\n    if (!s.e.healthy()) return error.Qwen4EngineFailed;\n    try s.history.append(a, .{ .role = role, .content = try a.dupe(u8, text) });\n',
        "chatTurn role parameter",
    )

    # 8. Preserve incremental KV stream across turns even when chat_template trims prior turns, clamp max_new dynamically, and report TokenLimit.
    old_inc = '''    const rendered = try render(s, ta);
    // Only the new part when the kept conversation is an exact prefix ending on <|im_end|> (a special token, so the
    // tokenizer splits there and the suffix tokenizes as it would within the whole text); else start the stream over.
    var ids: std.ArrayList(u32) = .empty;
    var incremental = s.said.items.len > 0 and std.mem.startsWith(u8, rendered.s, s.said.items) and (s.open != null or std.mem.endsWith(u8, s.said.items, "<|im_end|>"));
    // A primed stream stops inside the user message, where no special token separates what was fed from the rest:
    // it is only kept when the two parts tokenize to what the whole does from the special token before them.
    if (incremental) if (s.open) |from| {
        const whole = try encodeFrom(s, ta, rendered, from);
        const fed = try encodeRange(s, ta, rendered, from, s.said.items.len);
        const rest = try encodeFrom(s, ta, rendered, s.said.items.len);
        incremental = whole.len == fed.len + rest.len and std.mem.eql(u32, whole[0..fed.len], fed) and std.mem.eql(u32, whole[fed.len..], rest);
    };
    s.open = null;
    if (incremental) {
        try ids.appendSlice(ta, s.pending.items);
        try ids.appendSlice(ta, try encodeFrom(s, ta, rendered, s.said.items.len));
    } else {
        try resetStream(s);
        try ids.appendSlice(ta, try encodeFrom(s, ta, rendered, 0));
    }
    if (s.slot.state.pos + ids.items.len + max_new + 1 > s.context) return error.ContextFull;
    s.last_prompt.clearRetainingCapacity();
    try s.last_prompt.appendSlice(a, ids.items);
    s.last_ids.clearRetainingCapacity();
    // From here the stream changes: a failure leaves it unusable, so the conversation starts over next turn.
    s.said.clearRetainingCapacity();
    s.pending.clearRetainingCapacity();
'''
    new_inc = '''    var starts: []usize = &.{};
    const rendered = try renderStarts(s, ta, &starts);
    var ids: std.ArrayList(u32) = .empty;
    var inc_offset: ?usize = null;
    if (s.open) |from| {
        if (s.said.items.len > 0 and std.mem.startsWith(u8, rendered.s, s.said.items)) {
            const whole = try encodeFrom(s, ta, rendered, from);
            const fed = try encodeRange(s, ta, rendered, from, s.said.items.len);
            const rest = try encodeFrom(s, ta, rendered, s.said.items.len);
            if (whole.len == fed.len + rest.len and std.mem.eql(u32, whole[0..fed.len], fed) and std.mem.eql(u32, whole[fed.len..], rest)) {
                inc_offset = s.said.items.len;
            }
        }
    } else if (s.synced_history_len > 0 and s.synced_history_len + 1 == s.history.items.len and starts.len > 0) {
        const new_msg_start = starts[starts.len - 1];
        if (std.mem.lastIndexOf(u8, rendered.s[0..new_msg_start], "<|im_end|>")) |prev_end| {
            inc_offset = prev_end + "<|im_end|>".len;
        }
    }
    s.open = null;
    if (inc_offset) |off| {
        try ids.appendSlice(ta, s.pending.items);
        try ids.appendSlice(ta, try encodeFrom(s, ta, rendered, off));
    } else {
        try resetStream(s);
        try ids.appendSlice(ta, try encodeFrom(s, ta, rendered, 0));
    }
    const used_ctx = s.slot.state.pos + ids.items.len + 1;
    if (used_ctx + 64 > s.context) return error.ContextFull;
    const eff_max_new = @min(max_new, s.context - used_ctx);
    s.last_prompt.clearRetainingCapacity();
    try s.last_prompt.appendSlice(a, ids.items);
    s.last_ids.clearRetainingCapacity();
    // From here the stream changes: a failure leaves it unusable, so the conversation starts over next turn.
    s.said.clearRetainingCapacity();
    s.pending.clearRetainingCapacity();
    s.synced_history_len = 0;
'''
    src = replace_once(src, old_inc, new_inc, "chatTurn incremental kv and dynamic max_new")
    src = replace_once(
        src,
        "    var stopped_by_eos = false;\n    var p: F.Problem = .{};\n    var fed_decode: usize = 0;\n    while (true) {\n        const token = sample(s, logits[0..vocab], temperature);\n        try s.last_ids.append(a, token);\n",
        "    var stopped_by_eos = false;\n    var stopped_by_cb = false;\n    var p: F.Problem = .{};\n    var fed_decode: usize = 0;\n    if (s.seen_pen.len > 0) @memset(s.seen_pen, 0);\n    while (true) {\n        const token = sample(s, logits[0..vocab], temperature);\n        if (token < s.seen_pen.len) s.seen_pen[token] = 1;\n        try s.last_ids.append(a, token);\n",
        "chatTurn seen_pen and stopped_by_cb",
    )
    src = replace_once(
        src,
        "        if (stop or s.last_ids.items.len >= max_new) break;\n",
        "        if (stop) stopped_by_cb = true;\n        if (stop or s.last_ids.items.len >= eff_max_new) break;\n",
        "chatTurn eff_max_new loop bound",
    )

    # 9. Split </think> into reasoning + content cleanly on thinking turns so incremental/re-prefill templates match,
    #    and tag stats.error_name = "TokenLimit" (while still returning rc=0) when generation hit eff_max_new without EOS/cancel.
    src = replace_once(
        src,
        '    const content = try s.tok.decode(a, reply_ids, false);\n    errdefer a.free(content);\n    try s.history.append(a, .{ .role = "assistant", .content = content });\n',
        '    if (!stopped_by_eos and !stopped_by_cb and s.last_ids.items.len >= eff_max_new) {\n        const tl = "TokenLimit";\n        @memcpy(stats.error_name[0..tl.len], tl);\n        stats.error_name[tl.len] = 0;\n    }\n    const full_reply = try s.tok.decode(a, reply_ids, false);\n    var msg_content = full_reply;\n    var msg_reasoning: ?[]u8 = null;\n    var had_close_think = false;\n    if (s.reasoning_effort != 0) {\n        if (std.mem.indexOf(u8, full_reply, "</think>")) |end_think| {\n            had_close_think = true;\n            const r_slice = a.dupe(u8, full_reply[0..end_think]) catch |e| {\n                a.free(full_reply);\n                return e;\n            };\n            const c_slice = a.dupe(u8, full_reply[end_think + "</think>".len ..]) catch |e| {\n                a.free(r_slice);\n                a.free(full_reply);\n                return e;\n            };\n            a.free(full_reply);\n            msg_reasoning = r_slice;\n            msg_content = c_slice;\n        } else {\n            const c_slice = a.dupe(u8, "") catch |e| {\n                a.free(full_reply);\n                return e;\n            };\n            msg_reasoning = full_reply;\n            msg_content = c_slice;\n        }\n    }\n    errdefer a.free(msg_content);\n    errdefer if (msg_reasoning) |r| a.free(r);\n    try s.history.append(a, .{ .role = "assistant", .content = msg_content, .reasoning = msg_reasoning });\n',
        "chatTurn history append and TokenLimit flag",
    )

    # 10. Use msg_content + msg_reasoning when updating s.said and mark s.synced_history_len only when KV matches rendered end.
    src = replace_once(
        src,
        '    try s.said.appendSlice(a, rendered.s);\n    try s.said.appendSlice(a, content);\n    try s.said.appendSlice(a, "<|im_end|>");\n',
        '    if (s.reasoning_effort == 0 or had_close_think) {\n        try s.said.appendSlice(a, rendered.s);\n        if (msg_reasoning) |r| {\n            try s.said.appendSlice(a, r);\n            try s.said.appendSlice(a, "</think>");\n        }\n        try s.said.appendSlice(a, msg_content);\n        try s.said.appendSlice(a, "<|im_end|>");\n        s.synced_history_len = s.history.items.len;\n    } else {\n        // Hit token limit mid-think before </think>: force clean re-render on next turn so KV stays exact.\n        s.synced_history_len = 0;\n    }\n',
        "chatTurn said update",
    )

    # 11. Update tf_qwen4_chat call site to pass "user" role and add tf_qwen4_chat_role export.
    src = replace_once(
        src,
        "pub export fn tf_qwen4_chat(s: *Session, text: [*]const u8, text_len: usize, max_new: usize, temperature: f32, piece: ?Piece, user: ?*anyopaque, stats: *Stats) c_int {\n    stats.* = .{};\n    chatTurn(s, text[0..text_len], @max(max_new, 1), temperature, piece, user, stats) catch |err| {\n        setError(stats, err);\n        return 1;\n    };\n    return 0;\n}\n",
        """pub export fn tf_qwen4_chat(s: *Session, text: [*]const u8, text_len: usize, max_new: usize, temperature: f32, piece: ?Piece, user: ?*anyopaque, stats: *Stats) c_int {
    stats.* = .{};
    chatTurn(s, "user", text[0..text_len], @max(max_new, 1), temperature, piece, user, stats) catch |err| {
        setError(stats, err);
        return 1;
    };
    return 0;
}

/// One chat turn with an explicit role ("user" or "tool"), preserving incremental KV cache across tool rounds.
pub export fn tf_qwen4_chat_role(s: *Session, role: [*]const u8, role_len: usize, text: [*]const u8, text_len: usize, max_new: usize, temperature: f32, piece: ?Piece, user: ?*anyopaque, stats: *Stats) c_int {
    stats.* = .{};
    const role_in = if (role_len > 0) role[0..role_len] else "user";
    const role_lit: []const u8 = if (std.mem.eql(u8, role_in, "tool")) "tool" else "user";
    chatTurn(s, role_lit, text[0..text_len], @max(max_new, 1), temperature, piece, user, stats) catch |err| {
        setError(stats, err);
        return 1;
    };
    return 0;
}
""",
        "tf_qwen4_chat and tf_qwen4_chat_role exports",
    )

    # 12. Free s.system_owned & s.seen_pen in tf_qwen4_close and add exported Mochi C hooks right before tf_qwen4_close.
    exports = '''/// Replace the active system prompt without reloading the 35B weights; preserves cached KV stream if unchanged.
pub export fn tf_qwen4_set_system(s: *Session, utf8: [*]const u8, len: usize) c_int {
    const slice = if (len > 0) utf8[0..len] else "";
    if (std.mem.eql(u8, s.system, slice)) return 0;
    const copy = s.a.dupe(u8, slice) catch return 1;
    if (s.system_owned) |prev| s.a.free(prev);
    s.system_owned = copy;
    s.system = copy;
    s.said.clearRetainingCapacity();
    s.pending.clearRetainingCapacity();
    s.open = null;
    s.synced_history_len = 0;
    return 0;
}

/// Set Qwen4 reasoning effort (0=off, 1=low, 2=high); preserves cached KV stream if unchanged.
pub export fn tf_qwen4_set_thinking(s: *Session, enable: c_int) c_int {
    const next: u8 = if (enable <= 0) 0 else if (enable == 1) 1 else 2;
    if (s.reasoning_effort == next) return 0;
    s.reasoning_effort = next;
    s.said.clearRetainingCapacity();
    s.pending.clearRetainingCapacity();
    s.open = null;
    s.synced_history_len = 0;
    return 0;
}

/// Update top-p (0.05..1.0) and presence_penalty (0.0..5.0) without resetting the KV stream.
pub export fn tf_qwen4_set_sampling(s: *Session, top_p: f32, presence_penalty: f32) c_int {
    s.top_p = std.math.clamp(top_p, 0.05, 1.0);
    s.presence_penalty = std.math.clamp(presence_penalty, 0.0, 5.0);
    return 0;
}

/// Append a saved historical message ("user", "assistant", or "tool") into the session before the next turn.
pub export fn tf_qwen4_seed_turn(s: *Session, role: [*]const u8, role_len: usize, content: [*]const u8, content_len: usize) c_int {
    const role_in = if (role_len > 0) role[0..role_len] else return 1;
    const role_lit: []const u8 = if (std.mem.eql(u8, role_in, "user"))
        "user"
    else if (std.mem.eql(u8, role_in, "assistant"))
        "assistant"
    else if (std.mem.eql(u8, role_in, "tool"))
        "tool"
    else
        return 1;
    const body_in = if (content_len > 0) content[0..content_len] else "";
    const copy = s.a.dupe(u8, body_in) catch return 1;
    s.history.append(s.a, .{ .role = role_lit, .content = copy }) catch {
        s.a.free(copy);
        return 1;
    };
    s.said.clearRetainingCapacity();
    s.pending.clearRetainingCapacity();
    s.open = null;
    s.synced_history_len = 0;
    return 0;
}

pub export fn tf_qwen4_close(s: *Session) void {
    const pool = M.objc.Pool.push();
    defer pool.pop();
    clearConversation(s);
    if (s.system_owned) |prev| s.a.free(prev);
    if (s.seen_pen.len > 0) s.a.free(s.seen_pen);
'''

    src = replace_once(
        src,
        "pub export fn tf_qwen4_close(s: *Session) void {\n    const pool = M.objc.Pool.push();\n    defer pool.pop();\n    clearConversation(s);\n",
        exports,
        "tf_qwen4_close and exports",
    )

    path.write_text(src, encoding="utf-8")


def patch_header(path: Path) -> None:
    src = path.read_text(encoding="utf-8")
    addition = """int tf_qwen4_chat_role(TFQwen4Session *session, const char *role, size_t role_len, const char *text, size_t text_len, size_t max_new, float temperature, TFQwen4Piece piece, void *user, TFQwen4Stats *stats);
int tf_qwen4_reset(TFQwen4Session *session);
int tf_qwen4_set_system(TFQwen4Session *session, const char *utf8, size_t len);
int tf_qwen4_set_thinking(TFQwen4Session *session, int enable);
int tf_qwen4_set_sampling(TFQwen4Session *session, float top_p, float presence_penalty);
int tf_qwen4_seed_turn(TFQwen4Session *session, const char *role, size_t role_len, const char *content, size_t content_len);
void tf_qwen4_close(TFQwen4Session *session);"""
    src = replace_once(
        src,
        "int tf_qwen4_reset(TFQwen4Session *session);\nvoid tf_qwen4_close(TFQwen4Session *session);",
        addition,
        "tfqwen4.h exports",
    )
    path.write_text(src, encoding="utf-8")


def patch_metal_ple(path: Path) -> None:
    """Apply upstream TensorFold PR #2: avoid metal::sign() on bfloat-converted floats in PLE gate kernel."""
    src = path.read_text(encoding="utf-8")
    fix_line = '    gate = try edit.once(mem, gate, "metal::sign(g1) * root", "(g1 > 0.0f ? root : (g1 < 0.0f ? -root : 0.0f))");\n'
    if "metal::sign(g1) * root" in src:
        return
    anchor = '    gate = try edit.once(mem, gate, "float(bfloat(gd)) / float(bfloat(metal::precise::sqrt(float(D))))", "float(bfloat(gd)) / metal::precise::sqrt(float(D))");\n'
    src = replace_once(src, anchor, anchor + fix_line, "metal_ple.zig PR #2 sign() fix")
    path.write_text(src, encoding="utf-8")


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: apply_qwen4_patch.py <tensorfold-checkout>", file=sys.stderr)
        return 2
    repo = Path(sys.argv[1]).resolve()
    patch_qwen4_app_lib(repo / "zig" / "qwen4_app_lib.zig")
    patch_metal_ple(repo / "zig" / "src" / "families" / "qwen4" / "metal_ple.zig")
    patch_header(repo / "tools" / "ios" / "tfqwen4.h")
    print(f"Patched TensorFold checkout cleanly at {repo}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
