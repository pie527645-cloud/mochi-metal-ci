import Foundation

public struct ParsedToolCall: Equatable, Sendable {
    public var name: String
    public var arguments: [String: String]

    public init(name: String, arguments: [String: String]) {
        self.name = name
        self.arguments = arguments
    }
}

/// Tracks decoded token callbacks while inside an open `<think>` or Gemma 4 `<|channel>thought` block
/// so inference can cleanly stop overthinking at a bounded token budget and hand off to a direct answer.
public struct ThinkBudgetTracker: Sendable {
    public let budgetPieces: Int
    public private(set) var thinkPieces: Int = 0
    public private(set) var closedThink: Bool = false
    public private(set) var triggered: Bool = false
    private var tailWindow: String = ""

    public init(budgetPieces: Int) {
        self.budgetPieces = max(0, budgetPieces)
    }

    public mutating func observeText(_ piece: String) {
        guard budgetPieces > 0, !closedThink, !piece.isEmpty else { return }
        tailWindow += piece
        if tailWindow.count > 24 {
            tailWindow = String(tailWindow.suffix(24))
        }
        let low = tailWindow.lowercased()
        if low.contains("</think>") || low.contains("<channel|>") {
            closedThink = true
        }
    }

    @discardableResult
    public mutating func noteTokenCallback() -> Bool {
        guard budgetPieces > 0, !closedThink else { return false }
        thinkPieces += 1
        if thinkPieces >= budgetPieces {
            triggered = true
            return true
        }
        return false
    }

    @discardableResult
    public mutating func observePiece(_ piece: String) -> Bool {
        observeText(piece)
        return noteTokenCallback()
    }
}

public struct ParsedAssistantOutput: Equatable, Sendable {
    public var thinking: String
    public var visibleText: String
    public var toolCalls: [ParsedToolCall]
    public var motionHTML: String?
    public var hasUnclosedToolCall: Bool

    public init(
        thinking: String,
        visibleText: String,
        toolCalls: [ParsedToolCall],
        motionHTML: String?,
        hasUnclosedToolCall: Bool = false
    ) {
        self.thinking = thinking
        self.visibleText = visibleText
        self.toolCalls = toolCalls
        self.motionHTML = motionHTML
        self.hasUnclosedToolCall = hasUnclosedToolCall
    }
}

/// Ordered rich rendering block extracted from markdown + inline SVG/HTML/code replies.
public enum MessageBlock: Equatable, Identifiable, Sendable {
    case markdown(String)
    case code(language: String, code: String)
    case svg(code: String, isAnimated: Bool)
    case htmlCanvas(code: String)
    case pendingDrawing(label: String)

    public var id: String {
        switch self {
        case .markdown(let s): return "md_\(s.hashValue)"
        case .code(let lang, let c): return "code_\(lang)_\(c.hashValue)"
        case .svg(let c, let anim): return "svg_\(anim)_\(c.hashValue)"
        case .htmlCanvas(let c): return "html_\(c.hashValue)"
        case .pendingDrawing(let l): return "pend_\(l)"
        }
    }
}

/// Parses Qwen4/MiniCPM5/Gemma 4 streaming output (fence-aware `<think>`, `<|channel>thought`, and `<tool_call>`), plus rich SVG/HTML/code message blocks.
public enum StreamParser {
    public static func parse(_ rawOutput: String, startedInsideThink: Bool = false) -> ParsedAssistantOutput {
        var working: String
        if startedInsideThink && !rawOutput.hasPrefix("<think>") && !rawOutput.hasPrefix("<|channel>") {
            let chClose = findUnfencedToken("<channel|>", in: rawOutput)
            let thClose = findUnfencedToken("</think>", in: rawOutput)
            if let c = chClose, thClose == nil || c.lowerBound < thClose!.lowerBound {
                working = "<|channel>thought" + rawOutput
            } else {
                working = "<think>" + rawOutput
            }
        } else {
            working = rawOutput
        }

        // Strip <think>...</think> and Gemma 4 <|channel>thought...<channel|> blocks outside fenced code blocks cleanly.
        var thoughts: [String] = []
        var seenClosedThought = false
        while let hit = findEarliestUnfencedThoughtOpen(in: working) {
            if let endRange = working.range(of: hit.closeToken, range: hit.range.upperBound..<working.endIndex) {
                let inner = String(working[hit.range.upperBound..<endRange.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
                if !inner.isEmpty { thoughts.append(inner) }
                working.removeSubrange(hit.range.lowerBound..<endRange.upperBound)
                seenClosedThought = true
            } else {
                let inner = String(working[hit.range.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
                if !inner.isEmpty { thoughts.append(inner) }
                working.removeSubrange(hit.range.lowerBound..<working.endIndex)
                break
            }
        }

        if !seenClosedThought, let orphanClose = findUnfencedNonInlineToken("</think>", in: working) {
            let orphanThought = String(working[working.startIndex..<orphanClose.lowerBound])
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !orphanThought.isEmpty { thoughts.append(orphanThought) }
            working.removeSubrange(working.startIndex..<orphanClose.upperBound)
            seenClosedThought = true
        }

        working = stripStrayUnfencedChannelTags(in: working)

        // Parse <tool_call> blocks outside fenced code blocks, and hide incomplete trailing <tool_call> blocks.
        var calls: [ParsedToolCall] = []
        var hasUnclosedToolCall = false
        while let tcStart = findUnfencedToken("<tool_call>", in: working) {
            if let tcEnd = working.range(of: "</tool_call>", range: tcStart.upperBound..<working.endIndex) {
                let body = String(working[tcStart.upperBound..<tcEnd.lowerBound])
                if let call = parseToolCallBody(body) {
                    calls.append(call)
                }
                working.removeSubrange(tcStart.lowerBound..<tcEnd.upperBound)
            } else {
                hasUnclosedToolCall = true
                working.removeSubrange(tcStart.lowerBound..<working.endIndex)
                break
            }
        }

        let cleanVisible = working.trimmingCharacters(in: .whitespacesAndNewlines)
        let motion = extractMotionSnippet(from: cleanVisible)
        return ParsedAssistantOutput(
            thinking: thoughts.joined(separator: "\n\n"),
            visibleText: cleanVisible,
            toolCalls: calls,
            motionHTML: motion,
            hasUnclosedToolCall: hasUnclosedToolCall
        )
    }

    private static func findEarliestUnfencedThoughtOpen(in text: String) -> (range: Range<String.Index>, closeToken: String)? {
        let th = findUnfencedToken("<think>", in: text).map { (range: $0, closeToken: "</think>") }
        let ch = findUnfencedToken("<|channel>thought", in: text).map { (range: $0, closeToken: "<channel|>") }
        switch (th, ch) {
        case (let a?, let b?):
            return a.range.lowerBound <= b.range.lowerBound ? a : b
        case (let a?, nil):
            return a
        case (nil, let b?):
            return b
        case (nil, nil):
            return nil
        }
    }

    private static func stripStrayUnfencedChannelTags(in text: String) -> String {
        guard text.contains("<channel|>") || text.contains("<|channel>") || text.contains("</think>") || text.contains("<thi") || text.contains("</thi") else { return text }
        let lines = text.split(omittingEmptySubsequences: false, whereSeparator: { $0 == "\n" })
        var out: [String] = []
        out.reserveCapacity(lines.count)
        var fenced = false
        var changed = false
        let thoughtPrefixes = ["thought", "though", "thoug", "thou", "tho", "th", "t", ""]
        let thinkTrailingPrefixes = ["</think", "</thin", "</thi", "<think", "<thin", "<thi"]
        for (idx, sub) in lines.enumerated() {
            let trimmedLeft = sub.drop(while: { $0 == " " || $0 == "\t" })
            if trimmedLeft.hasPrefix("```") {
                fenced.toggle()
                out.append(String(sub))
                continue
            }
            if fenced {
                out.append(String(sub))
                continue
            }
            var line = String(sub)
            if line.contains("<channel|>") {
                line = line.replacingOccurrences(of: "<channel|>", with: "")
                changed = true
            }
            if line.contains("<|channel>thought") {
                line = line.replacingOccurrences(of: "<|channel>thought", with: "")
                changed = true
            }
            if line.contains("</think>") {
                line = line.replacingOccurrences(of: "</think>", with: "")
                changed = true
            }
            if idx + 1 == lines.count {
                for pfx in thoughtPrefixes {
                    let needle = "<|channel>" + pfx
                    if line.hasSuffix(needle) {
                        line.removeLast(needle.count)
                        changed = true
                        break
                    }
                }
                for needle in thinkTrailingPrefixes {
                    if line.hasSuffix(needle) {
                        line.removeLast(needle.count)
                        changed = true
                        break
                    }
                }
            }
            out.append(line)
        }
        return changed ? out.joined(separator: "\n") : text
    }

    private static func findUnfencedToken(_ token: String, in text: String) -> Range<String.Index>? {
        let lines = text.split(omittingEmptySubsequences: false, whereSeparator: { $0 == "\n" })
        var fenced = false
        var offset = text.startIndex
        for (idx, sub) in lines.enumerated() {
            let lineEnd = sub.endIndex
            let trimmedLeft = sub.drop(while: { $0 == " " || $0 == "\t" })
            if trimmedLeft.hasPrefix("```") {
                fenced.toggle()
            } else if !fenced, let hit = sub.range(of: token) {
                return hit
            }
            offset = lineEnd
            if idx + 1 < lines.count && offset < text.endIndex {
                offset = text.index(after: offset)
            }
        }
        return nil
    }

    private static func findUnfencedNonInlineToken(_ token: String, in text: String) -> Range<String.Index>? {
        guard !token.isEmpty else { return nil }
        let lines = text.split(omittingEmptySubsequences: false, whereSeparator: { $0 == "\n" || $0 == "\r\n" })
        var fenced = false
        for sub in lines {
            let trimmedLeft = sub.drop(while: { $0 == " " || $0 == "\t" })
            if trimmedLeft.hasPrefix("```") {
                fenced.toggle()
                continue
            }
            if fenced {
                continue
            }
            var idx = sub.startIndex
            let end = sub.endIndex
            while idx < end {
                if sub[idx] == "`" {
                    var runEnd = idx
                    var btLen = 0
                    while runEnd < end && sub[runEnd] == "`" {
                        runEnd = sub.index(after: runEnd)
                        btLen += 1
                    }
                    var scan = runEnd
                    var closeEnd: String.Index? = nil
                    while scan < end {
                        if sub[scan] == "`" {
                            var closeRunEnd = scan
                            var closeLen = 0
                            while closeRunEnd < end && sub[closeRunEnd] == "`" {
                                closeRunEnd = sub.index(after: closeRunEnd)
                                closeLen += 1
                            }
                            if closeLen == btLen {
                                closeEnd = closeRunEnd
                                break
                            }
                            scan = closeRunEnd
                        } else {
                            scan = sub.index(after: scan)
                        }
                    }
                    idx = closeEnd ?? runEnd
                    continue
                }
                if sub[idx...].hasPrefix(token) {
                    let tokEnd = sub.index(idx, offsetBy: token.count)
                    return idx..<tokEnd
                }
                idx = sub.index(after: idx)
            }
        }
        return nil
    }

    private static let xmlFunctionRegex = try? NSRegularExpression(
        pattern: #"<function(?:\s+name)?\s*=\s*["']?([^"'>\s/]+)["']?\s*>"#,
        options: [.caseInsensitive]
    )
    private static let xmlParameterOpenRegex = try? NSRegularExpression(
        pattern: #"<parameter(?:\s+name)?\s*=\s*["']?([^"'>\s/]+)["']?\s*>"#,
        options: [.caseInsensitive]
    )
    private static let preserveWhitespaceKeys: Set<String> = [
        "content", "old_text", "new_text", "code", "text", "entry",
    ]

    /// Strips at most a single framing newline immediately after `<parameter=...>`
    /// while preserving all leading indentation and trailing newlines inside raw content parameters.
    private static func normalizeParameterValue(_ raw: String, key: String) -> String {
        if preserveWhitespaceKeys.contains(key.lowercased()) {
            var s = raw
            if s.hasPrefix("\r\n") || s.hasPrefix("\n") {
                // In Swift, "\r\n" is a single Character grapheme cluster, so removeFirst() removes exactly one newline.
                s.removeFirst()
            }
            return s
        }
        return raw.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    public static func parseToolCallBody(_ body: String) -> ParsedToolCall? {
        let trimmed = body.trimmingCharacters(in: .whitespacesAndNewlines)
        let fullNSRange = NSRange(trimmed.startIndex..<trimmed.endIndex, in: trimmed)
        let trimChars = CharacterSet.whitespacesAndNewlines.union(CharacterSet(charactersIn: "\"'"))
        if let fnRegex = xmlFunctionRegex,
           let fnMatch = fnRegex.firstMatch(in: trimmed, options: [], range: fullNSRange),
           let fullFnRange = Range(fnMatch.range, in: trimmed),
           let nameRange = Range(fnMatch.range(at: 1), in: trimmed) {
            let fnName = String(trimmed[nameRange]).trimmingCharacters(in: trimChars)
            var args: [String: String] = [:]
            var paramBody = String(trimmed[fullFnRange.upperBound...])
            if let fnClose = paramBody.range(of: "</function>", options: [.caseInsensitive, .backwards]) {
                paramBody = String(paramBody[..<fnClose.lowerBound])
            }
            if let openRegex = xmlParameterOpenRegex {
                let paramRange = NSRange(paramBody.startIndex..<paramBody.endIndex, in: paramBody)
                let opens = openRegex.matches(in: paramBody, options: [], range: paramRange)
                for i in opens.indices {
                    guard let kRange = Range(opens[i].range(at: 1), in: paramBody),
                          let openFull = Range(opens[i].range, in: paramBody) else {
                        continue
                    }
                    let key = String(paramBody[kRange]).trimmingCharacters(in: trimChars)
                    guard !key.isEmpty else { continue }
                    let boundEnd: String.Index
                    if i + 1 < opens.count, let nextFull = Range(opens[i + 1].range, in: paramBody) {
                        boundEnd = nextFull.lowerBound
                    } else {
                        boundEnd = paramBody.endIndex
                    }
                    let slice = paramBody[openFull.upperBound..<boundEnd]
                    // Use the LAST </parameter> before the next parameter/function end so literal "</parameter>" inside file content survives.
                    let rawVal: String
                    if let closeRange = slice.range(of: "</parameter>", options: [.caseInsensitive, .backwards]) {
                        rawVal = String(slice[..<closeRange.lowerBound])
                    } else {
                        rawVal = String(slice)
                    }
                    args[key] = normalizeParameterValue(rawVal, key: key)
                }
            }
            if !fnName.isEmpty {
                return ParsedToolCall(name: fnName, arguments: args)
            }
        }

        if let data = trimmed.data(using: .utf8),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let rawName = obj["name"] as? String {
            let fnName = rawName.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !fnName.isEmpty else { return nil }
            var args: [String: String] = [:]
            let rawAny = obj["arguments"] ?? obj["parameters"]
            if let rawArgs = rawAny as? [String: Any] {
                for (k, v) in rawArgs {
                    args[k] = String(describing: v)
                }
            } else if let rawStr = rawAny as? String,
                      let argData = rawStr.data(using: .utf8),
                      let parsedArgs = try? JSONSerialization.jsonObject(with: argData) as? [String: Any] {
                for (k, v) in parsedArgs {
                    args[k] = String(describing: v)
                }
            }
            return ParsedToolCall(name: fnName, arguments: args)
        }
        return nil
    }

    public static func extractMotionSnippet(from text: String) -> String? {
        for block in parseBlocks(from: text, isStreaming: false) {
            switch block {
            case .svg(let code, _): return code
            case .htmlCanvas(let code): return code
            default: continue
            }
        }
        return nil
    }

    /// Splits a message into clean markdown prose, fenced code cards, inline SVG graphics, and HTML/Canvas motion widgets.
    public static func parseBlocks(from rawText: String, isStreaming: Bool = false) -> [MessageBlock] {
        let normalized = rawText.replacingOccurrences(of: "\r\n", with: "\n")
        let lines = normalized.components(separatedBy: "\n")

        var blocks: [MessageBlock] = []
        var mdLines: [String] = []
        var inFence = false
        var fenceLang = ""
        var fenceLines: [String] = []

        func flushMarkdown() {
            let chunk = mdLines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
            mdLines.removeAll(keepingCapacity: true)
            if chunk.isEmpty { return }
            appendMarkdownExtractingBareSVG(chunk, isStreaming: isStreaming, into: &blocks)
        }

        for line in lines {
            let trimmedLeft = line.drop(while: { $0 == " " || $0 == "\t" })
            if trimmedLeft.hasPrefix("```") {
                let afterTicks = String(trimmedLeft.dropFirst(3)).trimmingCharacters(in: .whitespaces)
                if !inFence {
                    flushMarkdown()
                    inFence = true
                    fenceLang = afterTicks.lowercased()
                    fenceLines.removeAll(keepingCapacity: true)
                } else if afterTicks.isEmpty {
                    let body = fenceLines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
                    appendFencedBlock(lang: fenceLang, body: body, into: &blocks)
                    inFence = false
                    fenceLang = ""
                    fenceLines.removeAll(keepingCapacity: true)
                } else {
                    fenceLines.append(line)
                }
            } else if inFence {
                fenceLines.append(line)
            } else {
                mdLines.append(line)
            }
        }

        if inFence {
            let body = fenceLines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
            if isVisualFenceLang(fenceLang) || body.lowercased().contains("<svg") {
                if isStreaming {
                    blocks.append(.pendingDrawing(label: fenceLang == "svg" || body.lowercased().contains("<svg") ? "Drawing SVG..." : "Building scene..."))
                } else {
                    appendFencedBlock(lang: fenceLang, body: body, into: &blocks)
                }
            } else {
                blocks.append(.code(language: fenceLang, code: body))
            }
        } else {
            flushMarkdown()
        }

        return blocks
    }

    private static func isVisualFenceLang(_ lang: String) -> Bool {
        let base = lang.split(separator: ":").first.map(String.init) ?? lang
        return base == "svg" || base == "xml" || base == "svg+xml" || base == "motion" || base == "html"
    }

    private static func appendFencedBlock(lang: String, body: String, into blocks: inout [MessageBlock]) {
        guard !body.isEmpty else { return }
        let baseLang = lang.split(separator: ":").first.map(String.init) ?? lang
        let low = body.lowercased()

        if (baseLang == "svg" || baseLang == "xml" || baseLang == "svg+xml" || baseLang == "motion") && low.contains("<svg") {
            let svgText = extractSingleSVGIfWrapped(body) ?? body
            blocks.append(.svg(code: svgText, isAnimated: Sanitizer.svgHasAnimation(svgText)))
            return
        }

        if baseLang == "html" || baseLang == "motion" {
            if low.contains("<canvas") || low.contains("requestanimationframe") || low.contains("<script") || low.contains("@keyframes") {
                blocks.append(.htmlCanvas(code: body))
                return
            }
            if low.contains("<svg") && !low.contains("<body") && !low.contains("<html") {
                let svgText = extractSingleSVGIfWrapped(body) ?? body
                blocks.append(.svg(code: svgText, isAnimated: Sanitizer.svgHasAnimation(svgText)))
                return
            }
            if low.contains("<svg") {
                blocks.append(.htmlCanvas(code: body))
                return
            }
        }

        blocks.append(.code(language: lang, code: body))
    }

    private static func extractSingleSVGIfWrapped(_ body: String) -> String? {
        guard let start = body.range(of: "<svg", options: .caseInsensitive),
              let end = body.range(of: "</svg>", options: .caseInsensitive, range: start.lowerBound..<body.endIndex) else {
            return nil
        }
        return String(body[start.lowerBound..<end.upperBound])
    }

    private static func appendMarkdownExtractingBareSVG(_ prose: String, isStreaming: Bool, into blocks: inout [MessageBlock]) {
        var remaining = prose[...]
        while let svgStart = remaining.range(of: "<svg", options: .caseInsensitive) {
            let before = String(remaining[..<svgStart.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
            if !before.isEmpty {
                blocks.append(.markdown(before))
            }
            if let svgEnd = remaining.range(of: "</svg>", options: .caseInsensitive, range: svgStart.lowerBound..<remaining.endIndex) {
                let svgStr = String(remaining[svgStart.lowerBound..<svgEnd.upperBound])
                blocks.append(.svg(code: svgStr, isAnimated: Sanitizer.svgHasAnimation(svgStr)))
                remaining = remaining[svgEnd.upperBound...]
            } else {
                if isStreaming {
                    blocks.append(.pendingDrawing(label: "Drawing SVG..."))
                } else {
                    blocks.append(.code(language: "svg", code: String(remaining[svgStart.lowerBound...])))
                }
                return
            }
        }
        let tail = String(remaining).trimmingCharacters(in: .whitespacesAndNewlines)
        if !tail.isEmpty {
            blocks.append(.markdown(tail))
        }
    }
}
