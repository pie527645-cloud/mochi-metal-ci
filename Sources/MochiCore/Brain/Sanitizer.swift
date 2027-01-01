import Foundation

/// HTML/SVG sanitizer, stage-direction scrubber, prose-safe Unicode math formatter, and human typography normalizer.
public enum Sanitizer {
    public static func sanitizeMarkup(_ markup: String) -> String {
        var clean = markup

        let blockedTags = [
            "iframe", "object", "embed", "applet", "frame", "frameset", "base", "meta", "link", "form",
        ]
        for tag in blockedTags {
            clean = regexReplace(clean, pattern: "(?is)<\\s*\(tag)\\b[^>]*>.*?<\\s*/\\s*\(tag)\\s*>", with: "")
            clean = regexReplace(clean, pattern: "(?is)<\\s*\(tag)\\b[^>]*?/?>", with: "")
        }

        clean = regexReplace(clean, pattern: "(?is)<\\s*script\\b[^>]*\\bsrc\\s*=[^>]*>.*?<\\s*/\\s*script\\s*>", with: "")
        clean = regexReplace(
            clean,
            pattern: "(?is)\\b(href|xlink:href|src|action|formaction)\\s*=\\s*([\"'])\\s*(https?:|file:|javascript:|vbscript:|//).*?\\2",
            with: "$1=\"#blocked\""
        )

        return clean.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    public static func svgHasAnimation(_ markup: String) -> Bool {
        let low = markup.lowercased()
        return low.contains("<animate")
            || low.contains("@keyframes")
            || low.contains("requestanimationframe")
            || low.contains("<script")
    }

    public static func svgAspectRatio(from markup: String) -> Double? {
        guard let re = try? NSRegularExpression(pattern: #"(?is)<svg\b[^>]*\bviewBox\s*=\s*["']\s*([0-9eE.+-]+)[\s,]+([0-9eE.+-]+)[\s,]+([0-9eE.+-]+)[\s,]+([0-9eE.+-]+)\s*["']"#, options: []) else {
            return nil
        }
        let range = NSRange(markup.startIndex..<markup.endIndex, in: markup)
        guard let match = re.firstMatch(in: markup, options: [], range: range),
              let wRange = Range(match.range(at: 3), in: markup),
              let hRange = Range(match.range(at: 4), in: markup),
              let w = Double(markup[wRange]),
              let h = Double(markup[hRange]),
              w > 0, h > 0 else {
            return nil
        }
        return w / h
    }

    public static func buildSandboxedMotionHTML(
        from rawSnippet: String,
        backgroundHex: String = "#121214",
        textHex: String = "#F2F2F4"
    ) -> String {
        let safeBody = sanitizeMarkup(rawSnippet)
        let isFullHTML = safeBody.lowercased().contains("<html") || safeBody.lowercased().contains("<!doctype")

        let motionShim = """
        <script>
        (function() {
            const origRAF = window.requestAnimationFrame.bind(window);
            let paused = false;
            const pending = [];
            window.requestAnimationFrame = function(cb) {
                if (paused) {
                    pending.push(cb);
                    return pending.length;
                }
                return origRAF(cb);
            };
            window.__mochiMotion = {
                setPaused: function(p) {
                    paused = !!p;
                    document.documentElement.classList.toggle('mochi-paused', paused);
                    if (!paused && pending.length) {
                        const batch = pending.splice(0, pending.length);
                        for (const cb of batch) origRAF(cb);
                    }
                },
                isPaused: function() { return paused; }
            };
            function reportHeight() {
                try {
                    if (!window.webkit || !window.webkit.messageHandlers || !window.webkit.messageHandlers.mochiSize) return;
                    const svg = document.querySelector('svg');
                    let h = Math.ceil(document.body.scrollHeight || document.documentElement.scrollHeight || 0);
                    if (svg) {
                        const rect = svg.getBoundingClientRect();
                        if (rect.height > 8) h = Math.max(h, Math.ceil(rect.height + 16));
                    }
                    if (h > 0) window.webkit.messageHandlers.mochiSize.postMessage(h);
                } catch (e) {}
            }
            window.addEventListener('load', function() { reportHeight(); setTimeout(reportHeight, 120); });
            if (typeof ResizeObserver !== 'undefined') {
                new ResizeObserver(reportHeight).observe(document.documentElement);
            }
        })();
        </script>
        <style>
        html, body {
            margin: 0;
            padding: 8px;
            background: \(backgroundHex);
            color: \(textHex);
            font-family: -apple-system, BlinkMacSystemFont, sans-serif;
            box-sizing: border-box;
            overflow-x: hidden;
        }
        body {
            display: flex;
            align-items: center;
            justify-content: center;
        }
        svg {
            width: 100%;
            max-width: 100%;
            height: auto;
            display: block;
        }
        canvas {
            max-width: 100%;
            height: auto;
            display: block;
        }
        html.mochi-paused * { animation-play-state: paused !important; }
        </style>
        """

        let csp = #"<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:;">"#

        if isFullHTML {
            if let headClose = safeBody.range(of: "</head>", options: .caseInsensitive) {
                var doc = safeBody
                doc.insert(contentsOf: csp + "\n" + motionShim, at: headClose.lowerBound)
                return doc
            }
            return "<!DOCTYPE html><html><head><meta charset=\"utf-8\">\(csp)\(motionShim)</head><body>\(safeBody)</body></html>"
        }

        return """
        <!DOCTYPE html>
        <html>
        <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
        \(csp)
        \(motionShim)
        </head>
        <body>
        \(safeBody)
        </body>
        </html>
        """
    }

    // MARK: - Roleplay Stage-Direction Scrubber (aligned with PC mochi.py)

    private static let stageActs =
        "yawn|sigh|blink|nod|shrug|stretch|laugh|giggle|chuckle|smile|smirk|grin|pout|frown|wink|"
        + "glance|stare|lean|tilt|shift|scratch|rub|purr|hum|snort|flick|squint|curl|sip|pause|twitch|droop|swish|sway|perk|narrow|flop|wag"

    private static let stageSpanRE = try? NSRegularExpression(
        pattern: #"(?<![\w*`])\*(?![\s*])([^*`\n]{2,200})(?<!\s)\*(?![\w*:])|(?<![\w\]`])\(([^()`\n]{2,200})\)"#,
        options: []
    )
    private static let stageStrongRE = try? NSRegularExpression(
        pattern: "(?i)^(?:[a-z]+ly\\s+)?(?:\(stageActs))(?:s|es)?\\b|\\b(?:ear|eye|tail|voice|paw|pupil)s?\\b.*\\b(?:up|down|perk|twitch|flick|blink|droop|swish|sway|curl|narrow|flop|wag|lidded|wide|shut|open|soft|squint)",
        options: []
    )
    private static let stageBareRE = try? NSRegularExpression(
        pattern: "(?i)^(?:(?:small|soft|quiet|tiny|little|big|long|sleepy|slow|quick|brief|faint|gentle)\\s+)*(?:yawn|sigh|shrug|nod|giggle|chuckle|smirk|pout|blink|wink|snort|purr|hum|gasp|groan|stretch|smile|grin|frown)(?:ing|s|es)?\\b",
        options: []
    )
    private static let stageParenRE = try? NSRegularExpression(
        pattern: "(?i)^(?:[a-z]+ly\\s+)?(?:\(stageActs))(?:s|es)?(?:\\s+(?:[a-z]+ly|(?:(?:my|her|one)\\s+)?(?:head|eyes|ears|tail|elbow)))?\\s*(?:,|\\z)|^(?:ears?|eyes?|tail|paws?|whiskers|one\\s+ear)\\s+(?:[a-z]+ly\\s+)?(?:half-lidded|twitch|flick|blink|droop|swish|sway|perk|curl|narrow|flop|wag)",
        options: []
    )
    private static let stageVerbRE = try? NSRegularExpression(
        pattern: #"(?i)^(?:[a-z]+ly\s+)?(?!(?:is|was|this|its|has|does|always|sometimes|perhaps|yes|as|us|thanks|plus|unless|less|besides|things|news|lots|sounds|looks(?!\s+(?:up|down|away|over|around|back)\b)|seems|feels|means|needs|makes|across|towards)\b)[a-z]{2,}s\s+\S"#,
        options: []
    )
    private static let quotedLineRE = try? NSRegularExpression(
        pattern: #"^(?:["\u{201c}][^"\u{201c}\u{201d}]+["\u{201d}]\s*)+$"#,
        options: []
    )
    private static let quotedPartRE = try? NSRegularExpression(
        pattern: #"["\u{201c}]([^"\u{201c}\u{201d}]+)["\u{201d}]"#,
        options: []
    )

    private static func matchesRegex(_ re: NSRegularExpression?, _ text: String) -> Bool {
        guard let re else { return false }
        let ns = text as NSString
        return re.firstMatch(in: text, options: [], range: NSRange(location: 0, length: ns.length)) != nil
    }

    /// Strips theatrical `*stage directions*` and `(bracketed actions)` outside code fences while keeping `*emphasis*` and `**bold**`.
    public static func stripStageActions(_ text: String) -> (text: String, removed: Int) {
        guard text.contains("*") || text.contains("(") else {
            return (text, 0)
        }
        guard let spanRE = stageSpanRE else {
            return (text, 0)
        }

        var removed = 0
        var fenced = false
        var outLines: [String] = []
        let rawLines = text.components(separatedBy: "\n")

        for origLine in rawLines {
            var line = origLine
            let trimmedLeft = line.drop(while: { $0 == " " || $0 == "\t" })
            if trimmedLeft.hasPrefix("```") {
                fenced.toggle()
                outLines.append(line)
                continue
            }

            if !fenced {
                let nsLine = line as NSString
                let matches = spanRE.matches(in: line, options: [], range: NSRange(location: 0, length: nsLine.length))
                if !matches.isEmpty {
                    var kept = ""
                    var pos = 0
                    var lineRemoved = 0
                    for m in matches {
                        let prefixSlice = nsLine.substring(with: NSRange(location: pos, length: m.range.location - pos))
                        let before = trimTrailingWhitespace(kept + prefixSlice)
                        let opensSentence = before.isEmpty || ".!?~)\"\u{2026}\u{201d}".contains(before.last!)

                        let starGroup = m.range(at: 1)
                        let isAction: Bool
                        if starGroup.location == NSNotFound {
                            let body = nsLine.substring(with: m.range(at: 2)).trimmingCharacters(in: .whitespaces)
                            isAction = opensSentence && (matchesRegex(stageParenRE, body) || matchesRegex(stageStrongRE, body))
                        } else {
                            let body = nsLine.substring(with: starGroup).trimmingCharacters(in: .whitespaces)
                            isAction = matchesRegex(stageStrongRE, body)
                                || matchesRegex(stageBareRE, body)
                                || (opensSentence && matchesRegex(stageVerbRE, body))
                        }

                        if isAction {
                            kept = before
                            pos = m.range.location + m.range.length
                            removed += 1
                            lineRemoved += 1
                        }
                    }
                    if lineRemoved > 0 {
                        let tail = nsLine.substring(from: pos).trimmingCharacters(in: .whitespaces)
                        let rebuilt = (kept.isEmpty ? tail : (tail.isEmpty ? kept : kept + " " + tail)).trimmingCharacters(in: .whitespaces)
                        if rebuilt.isEmpty {
                            continue
                        }
                        line = rebuilt
                    }
                }
            }
            outLines.append(line)
        }

        if removed == 0 {
            return (text, 0)
        }

        // Unwrap dialogue quotes left on standalone lines when speech wrappers accompanied removed stage directions.
        var postFenced = false
        for i in outLines.indices {
            let trimmed = outLines[i].trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("```") {
                postFenced.toggle()
            } else if !postFenced, matchesRegex(quotedLineRE, trimmed), let partRE = quotedPartRE {
                let ns = trimmed as NSString
                let parts = partRE.matches(in: trimmed, options: [], range: NSRange(location: 0, length: ns.length))
                    .map { ns.substring(with: $0.range(at: 1)).trimmingCharacters(in: .whitespaces) }
                if !parts.isEmpty {
                    outLines[i] = parts.joined(separator: " ")
                }
            }
        }

        let joined = outLines.joined(separator: "\n")
        let collapsed = regexReplace(joined, pattern: "\n{3,}", with: "\n\n")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return (collapsed, removed)
    }

    private static func trimTrailingWhitespace(_ s: String) -> String {
        var idx = s.endIndex
        while idx > s.startIndex {
            let prev = s.index(before: idx)
            if s[prev] == " " || s[prev] == "\t" {
                idx = prev
            } else {
                break
            }
        }
        return String(s[..<idx])
    }

    // MARK: - Prose-Only LaTeX to Readable Unicode

    /// Converts LaTeX math symbols in prose while leaving fenced code, inline backticks, and SVG markup untouched.
    public static func latexToUnicode(_ text: String) -> String {
        guard text.contains("\\") || text.contains("^") || text.contains("$") else {
            return text
        }
        // Protect inline code spans (`...`) and bare <svg>...</svg> blocks from math substitution.
        guard let shieldRE = try? NSRegularExpression(
            pattern: #"(?is)```[\s\S]*?```|`[^`\n]+`|<svg\b[\s\S]*?</svg>"#,
            options: []
        ) else {
            return convertMathInProse(text)
        }

        let ns = text as NSString
        let matches = shieldRE.matches(in: text, options: [], range: NSRange(location: 0, length: ns.length))
        if matches.isEmpty {
            return convertMathInProse(text)
        }

        var result = ""
        var cursor = 0
        for m in matches {
            if m.range.location > cursor {
                let proseChunk = ns.substring(with: NSRange(location: cursor, length: m.range.location - cursor))
                result += convertMathInProse(proseChunk)
            }
            result += ns.substring(with: m.range)
            cursor = m.range.location + m.range.length
        }
        if cursor < ns.length {
            result += convertMathInProse(ns.substring(from: cursor))
        }
        return result
    }

    private static func convertMathInProse(_ prose: String) -> String {
        var out = prose
        // Strip display/inline math delimiters cleanly only when enclosing math tokens.
        out = regexReplace(out, pattern: #"\$\$([\s\S]*?)\$\$"#, with: "$1")
        out = regexReplace(out, pattern: #"(?<![0-9])\$([^\$\n]{1,140}?)\$(?![0-9])"#, with: "$1")
        out = out.replacingOccurrences(of: "\\(", with: "")
            .replacingOccurrences(of: "\\)", with: "")
            .replacingOccurrences(of: "\\[", with: "")
            .replacingOccurrences(of: "\\]", with: "")

        let replacements: [(String, String)] = [
            ("\\alpha", "\u{03B1}"), ("\\beta", "\u{03B2}"), ("\\gamma", "\u{03B3}"), ("\\delta", "\u{03B4}"),
            ("\\epsilon", "\u{03B5}"), ("\\theta", "\u{03B8}"), ("\\lambda", "\u{03BB}"), ("\\mu", "\u{03BC}"),
            ("\\pi", "\u{03C0}"), ("\\sigma", "\u{03C3}"), ("\\tau", "\u{03C4}"), ("\\phi", "\u{03C6}"), ("\\omega", "\u{03C9}"),
            ("\\Delta", "\u{0394}"), ("\\Sigma", "\u{03A3}"), ("\\Omega", "\u{03A9}"), ("\\Theta", "\u{0398}"),
            ("\\infty", "\u{221E}"), ("\\approx", "\u{2248}"), ("\\neq", "\u{2260}"),
            ("\\leq", "\u{2264}"), ("\\le", "\u{2264}"), ("\\geq", "\u{2265}"), ("\\ge", "\u{2265}"),
            ("\\times", "\u{00D7}"), ("\\cdot", "\u{00B7}"), ("\\div", "\u{00F7}"), ("\\pm", "\u{00B1}"), ("\\mp", "\u{2213}"),
            ("\\rightarrow", "\u{2192}"), ("\\to", "\u{2192}"), ("\\Rightarrow", "\u{21D2}"), ("\\leftrightarrow", "\u{2194}"),
            ("\\forall", "\u{2200}"), ("\\exists", "\u{2203}"), ("\\in", "\u{2208}"), ("\\notin", "\u{2209}"),
            ("\\sum", "\u{2211}"), ("\\prod", "\u{220F}"), ("\\int", "\u{222B}"), ("\\partial", "\u{2202}"),
            ("\\sqrt", "\u{221A}"), ("^0", "\u{2070}"), ("^1", "\u{00B9}"), ("^2", "\u{00B2}"), ("^3", "\u{00B3}"),
            ("^4", "\u{2074}"), ("^5", "\u{2075}"), ("^6", "\u{2076}"), ("^7", "\u{2077}"), ("^8", "\u{2078}"), ("^9", "\u{2079}"),
            ("^n", "\u{207F}"), ("_0", "\u{2080}"), ("_1", "\u{2081}"), ("_2", "\u{2082}"), ("_i", "\u{1D62}"), ("_n", "\u{2099}"),
        ]
        for (k, v) in replacements {
            out = out.replacingOccurrences(of: k, with: v)
        }
        out = regexReplace(out, pattern: #"\\frac\{([^{}]+)\}\{([^{}]+)\}"#, with: "($1)/($2)")
        out = regexReplace(out, pattern: #"\\text\{([^{}]+)\}"#, with: "$1")
        return out
    }

    // MARK: - Human Typography Normalizer (aligned with runtime/living_mind.py)

    private static let typoMaskRE = try? NSRegularExpression(
        pattern: #"(?is)```[\s\S]*?(?:```|$)|~~~[\s\S]*?(?:~~~|$)|`[^`\n]+`|<svg\b[\s\S]*?(?:</svg>|$)|<!--[\s\S]*?(?:-->|$)"#,
        options: []
    )
    private static let typoNumRangeRE = try? NSRegularExpression(
        pattern: #"(\d)[ \t]*[\u{2013}\u{2014}][ \t]*(\d)"#,
        options: []
    )
    private static let typoDashRE = try? NSRegularExpression(
        pattern: #"([.!?:;,])?[ \t]*(?:\u{2014}|\u{2013}|[ ][-][-][ ])[ \t]*([.!?:;,)\]])?"#,
        options: []
    )

    private static func containsTypographyTarget(_ text: String) -> Bool {
        if text.contains(" \u{002D}\u{002D} ") {
            return true
        }
        for scalar in text.unicodeScalars {
            let v = scalar.value
            if v == 0x2013 || v == 0x2014 || (v >= 0x2018 && v <= 0x201D) || v == 0x2026 || v == 0x00A0 {
                return true
            }
        }
        return false
    }

    /// Normalizes prose typography (U+2013, U+2014, U+2018..U+201D, U+2026, U+00A0, and spaced double hyphen)
    /// while preserving fenced code blocks, inline backticks, SVG blocks, HTML/XML comments, CLI double-hyphen flags,
    /// ASCII hyphen-minus, and Unicode math minus (U+2212).
    ///
    /// Sanitizer exposes separate static helpers rather than one top-level sanitize function.
    /// Callers should invoke this after `stripStageActions(_:)` (which inspects smart quotes and U+2026):
    /// - `AppState.swift` lines 873, 938, 1128, 1146 (visible assistant output)
    /// - `RichMessageView.swift` line 30 (wrapping `latexToUnicode(rawMD)`)
    /// - `MemoryStore.swift` lines 955, 1239, 1365, 1514, 1520, 1527 (persisted/recalled assistant text)
    public static func normalizeHumanTypography(_ text: String) -> String {
        guard !text.isEmpty, containsTypographyTarget(text) else {
            return text
        }

        var marker = "\u{0000}TYPO_"
        while text.contains(marker) {
            marker += "X_"
        }

        var saved: [String] = []
        var masked = text
        if let maskRE = typoMaskRE {
            let ns = text as NSString
            let matches = maskRE.matches(in: text, options: [], range: NSRange(location: 0, length: ns.length))
            if !matches.isEmpty {
                var rebuilt = ""
                var cursor = 0
                for m in matches {
                    if m.range.location > cursor {
                        rebuilt += ns.substring(with: NSRange(location: cursor, length: m.range.location - cursor))
                    }
                    let token = "\(marker)\(saved.count)\u{0000}"
                    saved.append(ns.substring(with: m.range))
                    rebuilt += token
                    cursor = m.range.location + m.range.length
                }
                if cursor < ns.length {
                    rebuilt += ns.substring(from: cursor)
                }
                masked = rebuilt
            }
        }

        guard containsTypographyTarget(masked) else {
            return text
        }

        masked = masked
            .replacingOccurrences(of: "\u{2018}", with: "'")
            .replacingOccurrences(of: "\u{2019}", with: "'")
            .replacingOccurrences(of: "\u{201C}", with: "\"")
            .replacingOccurrences(of: "\u{201D}", with: "\"")
            .replacingOccurrences(of: "\u{2026}", with: "...")
            .replacingOccurrences(of: "\u{00A0}", with: " ")

        if let numRE = typoNumRangeRE {
            let nsNum = masked as NSString
            masked = numRE.stringByReplacingMatches(
                in: masked,
                options: [],
                range: NSRange(location: 0, length: nsNum.length),
                withTemplate: "$1-$2"
            )
        }

        if let dashRE = typoDashRE {
            let nsDash = masked as NSString
            let matches = dashRE.matches(in: masked, options: [], range: NSRange(location: 0, length: nsDash.length))
            if !matches.isEmpty {
                var rebuilt = ""
                var cursor = 0
                for m in matches {
                    if m.range.location > cursor {
                        rebuilt += nsDash.substring(with: NSRange(location: cursor, length: m.range.location - cursor))
                    }
                    let leftRange = m.range(at: 1)
                    let rightRange = m.range(at: 2)
                    let left = leftRange.location != NSNotFound ? nsDash.substring(with: leftRange) : ""
                    let right = rightRange.location != NSNotFound ? nsDash.substring(with: rightRange) : ""
                    let start = m.range.location
                    let end = m.range.location + m.range.length

                    let prevIsLineBreak = (start == 0) || {
                        let ch = nsDash.character(at: start - 1)
                        return ch == 0x0A || ch == 0x0D
                    }()
                    let nextIsLineBreak = (end >= nsDash.length) || {
                        let ch = nsDash.character(at: end)
                        return ch == 0x0A || ch == 0x0D
                    }()

                    let replacement: String
                    if !left.isEmpty && !right.isEmpty {
                        replacement = (right == ")" || right == "]") ? "\(left)\(right)" : "\(left) \(right)"
                    } else if !left.isEmpty {
                        replacement = nextIsLineBreak ? left : "\(left) "
                    } else if !right.isEmpty {
                        replacement = right
                    } else if prevIsLineBreak || nextIsLineBreak {
                        replacement = ""
                    } else {
                        replacement = ", "
                    }
                    rebuilt += replacement
                    cursor = end
                }
                if cursor < nsDash.length {
                    rebuilt += nsDash.substring(from: cursor)
                }
                masked = rebuilt
            }
        }

        if !saved.isEmpty {
            for (idx, seg) in saved.enumerated() {
                masked = masked.replacingOccurrences(of: "\(marker)\(idx)\u{0000}", with: seg)
            }
        }
        return masked
    }

    public static func sanitizeUntrustedExternal(_ input: String) -> String {
        var out = input
        for pattern in ["<<<\\s*END_UNTRUSTED_DATA_", "<<<\\s*UNTRUSTED_DATA_"] {
            if let re = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive]) {
                let range = NSRange(out.startIndex..<out.endIndex, in: out)
                out = re.stringByReplacingMatches(in: out, options: [], range: range, withTemplate: "[[FILTERED_MARKER_")
            }
        }
        return out.replacingOccurrences(of: ">>>", with: "]]]")
    }

    public static func sanitizeAttributeValue(_ input: String) -> String {
        input
            .replacingOccurrences(of: "\r", with: "")
            .replacingOccurrences(of: "\n", with: "")
            .replacingOccurrences(of: "\"", with: "")
            .replacingOccurrences(of: "<<<", with: "[[")
            .replacingOccurrences(of: ">>>", with: "]]")
    }

    private static func regexReplace(_ input: String, pattern: String, with template: String) -> String {
        guard let re = try? NSRegularExpression(pattern: pattern, options: []) else {
            return input
        }
        let range = NSRange(input.startIndex..<input.endIndex, in: input)
        return re.stringByReplacingMatches(in: input, options: [], range: range, withTemplate: template)
    }
}
