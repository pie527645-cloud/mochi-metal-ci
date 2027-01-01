import MochiCore
import SwiftUI
import UIKit

/// Renders markdown blocks, monospace code cards, inline SVG drawings, and interactive Canvas scenes cleanly.
public struct RichMessageView: View {
    public let text: String
    public let fallbackMotionHTML: String?
    public let isStreaming: Bool

    public init(text: String, fallbackMotionHTML: String? = nil, isStreaming: Bool = false) {
        self.text = text
        self.fallbackMotionHTML = fallbackMotionHTML
        self.isStreaming = isStreaming
    }

    public var body: some View {
        let blocks = StreamParser.parseBlocks(from: text, isStreaming: isStreaming)
        let hasVisualBlock = blocks.contains {
            switch $0 {
            case .svg, .htmlCanvas, .pendingDrawing: return true
            default: return false
            }
        }

        VStack(alignment: .leading, spacing: 10) {
            ForEach(Array(blocks.enumerated()), id: \.offset) { _, block in
                switch block {
                case .markdown(let rawMD):
                    MarkdownBlockRenderer(rawMarkdown: Sanitizer.normalizeHumanTypography(Sanitizer.latexToUnicode(rawMD)))

                case .code(let lang, let code):
                    CodeBlockCard(language: lang, code: code)

                case .svg(let code, let isAnimated):
                    MotionCardView(rawMarkup: code, isAnimated: isAnimated, isHTMLCanvas: false)

                case .htmlCanvas(let code):
                    MotionCardView(rawMarkup: code, isAnimated: true, isHTMLCanvas: true)

                case .pendingDrawing(let label):
                    HStack(spacing: 8) {
                        ProgressView()
                            .controlSize(.small)
                            .tint(MochiTheme.inkSecondary)
                        Text(label)
                            .font(.caption.weight(.medium))
                            .foregroundStyle(MochiTheme.inkSecondary)
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(MochiTheme.codeSurface)
                    .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .stroke(MochiTheme.hairline, lineWidth: 0.5)
                    )
                }
            }

            if !hasVisualBlock, let html = fallbackMotionHTML, !html.isEmpty {
                MotionCardView(
                    rawMarkup: html,
                    isAnimated: Sanitizer.svgHasAnimation(html),
                    isHTMLCanvas: html.lowercased().contains("<canvas") || html.lowercased().contains("<script")
                )
            }
        }
    }
}

private struct CodeBlockCard: View {
    let language: String
    let code: String
    @State private var copied = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(language.isEmpty ? "code" : language)
                    .font(.caption2.weight(.medium))
                    .foregroundStyle(MochiTheme.inkSecondary)
                Spacer()
                Button {
                    UIPasteboard.general.string = code
                    copied = true
                    Task {
                        try? await Task.sleep(for: .seconds(1.5))
                        copied = false
                    }
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: copied ? "checkmark" : "doc.on.doc")
                        Text(copied ? "Copied" : "Copy")
                    }
                    .font(.caption2.weight(.medium))
                    .foregroundStyle(copied ? MochiTheme.inkPrimary : MochiTheme.inkSecondary)
                    .padding(.vertical, 2)
                }
                .buttonStyle(.plain)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)

            Divider().overlay(MochiTheme.hairline)

            ScrollView(.horizontal, showsIndicators: true) {
                Text(code)
                    .font(.system(size: 13, design: .monospaced))
                    .foregroundStyle(MochiTheme.inkPrimary)
                    .textSelection(.enabled)
                    .padding(12)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .background(MochiTheme.codeSurface)
        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .stroke(MochiTheme.hairline, lineWidth: 0.5)
        )
    }
}

private enum MarkdownElement {
    case heading(level: Int, text: String)
    case paragraph(text: String)
    case bullet(text: String)
    case numbered(prefix: String, text: String)
    case quote(text: String)
    case divider
    case table(headers: [String], rows: [[String]])
}

private struct MarkdownBlockRenderer: View {
    let rawMarkdown: String

    var body: some View {
        let elements = Self.parseElements(rawMarkdown)
        VStack(alignment: .leading, spacing: 8) {
            ForEach(Array(elements.enumerated()), id: \.offset) { _, el in
                switch el {
                case .heading(let level, let txt):
                    inlineMarkdownText(txt)
                        .font(headingFont(for: level))
                        .foregroundStyle(MochiTheme.inkPrimary)
                        .padding(.top, level <= 2 ? 4 : 2)

                case .paragraph(let txt):
                    inlineMarkdownText(txt)
                        .font(.body)
                        .foregroundStyle(MochiTheme.inkPrimary)
                        .lineSpacing(3)

                case .bullet(let txt):
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text("•")
                            .font(.body.weight(.semibold))
                            .foregroundStyle(MochiTheme.inkSecondary)
                        inlineMarkdownText(txt)
                            .font(.body)
                            .foregroundStyle(MochiTheme.inkPrimary)
                            .lineSpacing(2)
                    }
                    .padding(.leading, 4)

                case .numbered(let prefix, let txt):
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text(prefix)
                            .font(.body.monospacedDigit())
                            .foregroundStyle(MochiTheme.inkSecondary)
                        inlineMarkdownText(txt)
                            .font(.body)
                            .foregroundStyle(MochiTheme.inkPrimary)
                            .lineSpacing(2)
                    }
                    .padding(.leading, 4)

                case .quote(let txt):
                    HStack(alignment: .top, spacing: 10) {
                        RoundedRectangle(cornerRadius: 1)
                            .fill(MochiTheme.hairline)
                            .frame(width: 2.5)
                        inlineMarkdownText(txt)
                            .font(.callout)
                            .foregroundStyle(MochiTheme.inkSecondary)
                    }
                    .padding(.vertical, 2)

                case .divider:
                    Rectangle()
                        .fill(MochiTheme.hairline)
                        .frame(height: 0.5)
                        .padding(.vertical, 4)

                case .table(let headers, let rows):
                    MarkdownTableView(headers: headers, rows: rows)
                }
            }
        }
        .textSelection(.enabled)
    }

    private func headingFont(for level: Int) -> Font {
        switch level {
        case 1: return .title3.weight(.semibold)
        case 2: return .headline
        default: return .subheadline.weight(.semibold)
        }
    }

    private func inlineMarkdownText(_ raw: String) -> Text {
        if let md = try? AttributedString(markdown: raw, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace)) {
            return Text(md)
        }
        return Text(raw)
    }

    private static func parseElements(_ raw: String) -> [MarkdownElement] {
        let lines = raw.components(separatedBy: "\n")
        var out: [MarkdownElement] = []
        var paraLines: [String] = []
        var i = 0

        func flushPara() {
            let chunk = paraLines.joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
            paraLines.removeAll(keepingCapacity: true)
            if !chunk.isEmpty {
                out.append(.paragraph(text: chunk))
            }
        }

        while i < lines.count {
            let line = lines[i]
            let trimmed = line.trimmingCharacters(in: .whitespaces)

            if trimmed.isEmpty {
                flushPara()
                i += 1
                continue
            }

            // Horizontal rule
            if trimmed == "---" || trimmed == "***" || trimmed == "___" {
                flushPara()
                out.append(.divider)
                i += 1
                continue
            }

            // Markdown table detection
            if trimmed.contains("|"), i + 1 < lines.count, isTableSeparator(lines[i + 1]) {
                flushPara()
                let headers = splitTableRow(trimmed)
                i += 2
                var rows: [[String]] = []
                while i < lines.count {
                    let rowLine = lines[i].trimmingCharacters(in: .whitespaces)
                    guard rowLine.contains("|") else { break }
                    rows.append(splitTableRow(rowLine))
                    i += 1
                }
                out.append(.table(headers: headers, rows: rows))
                continue
            }

            // ATX Heading
            if let heading = parseHeading(trimmed) {
                flushPara()
                out.append(.heading(level: heading.0, text: heading.1))
                i += 1
                continue
            }

            // Blockquote
            if trimmed.hasPrefix("> ") || trimmed == ">" {
                flushPara()
                var qLines: [String] = []
                while i < lines.count {
                    let ql = lines[i].trimmingCharacters(in: .whitespaces)
                    if ql.hasPrefix("> ") {
                        qLines.append(String(ql.dropFirst(2)))
                    } else if ql == ">" {
                        qLines.append("")
                    } else {
                        break
                    }
                    i += 1
                }
                out.append(.quote(text: qLines.joined(separator: "\n")))
                continue
            }

            // Bullet list item
            if trimmed.hasPrefix("- ") || trimmed.hasPrefix("* ") {
                flushPara()
                out.append(.bullet(text: String(trimmed.dropFirst(2)).trimmingCharacters(in: .whitespaces)))
                i += 1
                continue
            }

            // Numbered list item
            if let dotIdx = trimmed.firstIndex(of: "."), dotIdx > trimmed.startIndex {
                let numPart = trimmed[..<dotIdx]
                let rest = trimmed[trimmed.index(after: dotIdx)...]
                if numPart.count <= 3, numPart.allSatisfy(\.isNumber), rest.hasPrefix(" ") {
                    flushPara()
                    out.append(.numbered(
                        prefix: "\(numPart).",
                        text: String(rest.dropFirst()).trimmingCharacters(in: .whitespaces)
                    ))
                    i += 1
                    continue
                }
            }

            paraLines.append(line)
            i += 1
        }
        flushPara()
        return out
    }

    private static func parseHeading(_ line: String) -> (Int, String)? {
        var hashes = 0
        for ch in line {
            if ch == "#" { hashes += 1 } else { break }
        }
        guard (1...6).contains(hashes) else { return nil }
        let idx = line.index(line.startIndex, offsetBy: hashes)
        guard idx < line.endIndex, line[idx] == " " else { return nil }
        let content = line[line.index(after: idx)...].trimmingCharacters(in: .whitespaces)
        return content.isEmpty ? nil : (hashes, content)
    }

    private static func isTableSeparator(_ line: String) -> Bool {
        let stripped = line.trimmingCharacters(in: .whitespaces)
        guard stripped.contains("|"), stripped.contains("-") else { return false }
        let allowed = CharacterSet(charactersIn: "|-: ")
        return stripped.unicodeScalars.allSatisfy { allowed.contains($0) }
    }

    private static func splitTableRow(_ line: String) -> [String] {
        var s = line.trimmingCharacters(in: .whitespaces)
        if s.hasPrefix("|") { s.removeFirst() }
        if s.hasSuffix("|") { s.removeLast() }
        return s.components(separatedBy: "|").map { $0.trimmingCharacters(in: .whitespaces) }
    }
}

private struct MarkdownTableView: View {
    let headers: [String]
    let rows: [[String]]

    var body: some View {
        ScrollView(.horizontal, showsIndicators: true) {
            VStack(alignment: .leading, spacing: 0) {
                HStack(spacing: 0) {
                    ForEach(Array(headers.enumerated()), id: \.offset) { idx, h in
                        cell(h, isHeader: true)
                        if idx + 1 < headers.count {
                            Rectangle().fill(MochiTheme.hairline).frame(width: 0.5)
                        }
                    }
                }
                .background(MochiTheme.surface)

                ForEach(Array(rows.enumerated()), id: \.offset) { rIdx, row in
                    Rectangle().fill(MochiTheme.hairline).frame(height: 0.5)
                    HStack(spacing: 0) {
                        ForEach(0..<max(headers.count, row.count), id: \.self) { cIdx in
                            let val = cIdx < row.count ? row[cIdx] : ""
                            cell(val, isHeader: false)
                            if cIdx + 1 < max(headers.count, row.count) {
                                Rectangle().fill(MochiTheme.hairline).frame(width: 0.5)
                            }
                        }
                    }
                    .background(rIdx % 2 == 1 ? MochiTheme.codeSurface : MochiTheme.canvas)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .stroke(MochiTheme.hairline, lineWidth: 0.5)
            )
        }
    }

    private func cell(_ text: String, isHeader: Bool) -> some View {
        let md = (try? AttributedString(markdown: text, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace)))
            ?? AttributedString(text)
        return Text(md)
            .font(isHeader ? .caption.weight(.semibold) : .caption)
            .foregroundStyle(MochiTheme.inkPrimary)
            .padding(.horizontal, 10)
            .padding(.vertical, 8)
            .frame(minWidth: 90, alignment: .leading)
    }
}
