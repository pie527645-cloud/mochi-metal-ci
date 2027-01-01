import Foundation

public struct WorkspaceEntry: Equatable, Hashable, Identifiable, Sendable {
    public var id: String { relativePath }
    public var relativePath: String
    public var name: String
    public var isDirectory: Bool
    public var byteSize: Int64
    public var modifiedAt: Date
    public var isExternal: Bool

    public init(
        relativePath: String,
        name: String,
        isDirectory: Bool,
        byteSize: Int64,
        modifiedAt: Date,
        isExternal: Bool = false
    ) {
        self.relativePath = relativePath
        self.name = name
        self.isDirectory = isDirectory
        self.byteSize = byteSize
        self.modifiedAt = modifiedAt
        self.isExternal = isExternal
    }
}

public enum WorkspaceError: Error, LocalizedError, Equatable {
    case invalidPath(String)
    case outsideWorkspace(String)
    case notFound(String)
    case isDirectory(String)
    case binaryFile(String, Int64)
    case fileTooLarge(String, Int64, Int64)
    case quotaExceeded(Int64, Int64)
    case caseCollision(String, String)
    case editMatchNotFound(String)
    case editMatchAmbiguous(String, Int)
    case ioFailure(String)

    public var errorDescription: String? {
        switch self {
        case .invalidPath(let msg): return "Invalid workspace path: \(msg)"
        case .outsideWorkspace(let p): return "Path escapes workspace boundary: \(p)"
        case .notFound(let p): return "File or folder not found: \(p)"
        case .isDirectory(let p): return "Path is a directory, not a text file: \(p)"
        case .binaryFile(let p, let sz): return "File '\(p)' appears to be binary (\(sz) bytes) and cannot be read as UTF-8 text."
        case .fileTooLarge(let p, let sz, let cap): return "File '\(p)' (\(sz) bytes) exceeds the \(cap)-byte limit."
        case .quotaExceeded(let used, let cap): return "Workspace quota exceeded (\(used) / \(cap) bytes)."
        case .caseCollision(let req, let existing): return "Case collision: '\(req)' conflicts with existing '\(existing)' (kept Windows-safe for PC sync)."
        case .editMatchNotFound(let p): return "Target text was not found in '\(p)'."
        case .editMatchAmbiguous(let p, let count): return "Target text matched \(count) times in '\(p)'. Provide more surrounding context or set replace_all=true."
        case .ioFailure(let msg): return "Workspace I/O error: \(msg)"
        }
    }
}

/// Jailed persistent file workspace (`/Documents/Workspace` + optional user-mounted external folder) with soft-delete,
/// Windows-safe naming, case-collision prevention, quotas, and atomic writes.
public final class WorkspaceStore: @unchecked Sendable {
    public static let maxReadPageChars: Int = 16_384
    public static let maxSingleWriteBytes: Int64 = 512 * 1024
    public static let maxTextFileBytes: Int64 = 16 * 1024 * 1024
    public static let maxSearchFileBytes: Int64 = 4 * 1024 * 1024
    public static let maxWorkspaceQuotaBytes: Int64 = 2 * 1024 * 1024 * 1024
    public static let externalPrefix = "@external"
    public static let trashFolderName = ".trash"

    private static let windowsReservedNames: Set<String> = [
        "con", "prn", "aux", "nul",
        "com1", "com2", "com3", "com4", "com5", "com6", "com7", "com8", "com9",
        "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9",
    ]
    private static let illegalComponentChars = CharacterSet(charactersIn: "<>:\"|?*")

    public let rootURL: URL
    private let fm = FileManager.default
    private let lock = NSRecursiveLock()
    private var externalFolderURL: URL?

    public init(rootURL: URL) {
        self.rootURL = rootURL
        try? FileManager.default.createDirectory(at: rootURL, withIntermediateDirectories: true)
    }

    public func setExternalFolderURL(_ url: URL?) {
        lock.lock()
        defer { lock.unlock() }
        externalFolderURL = url
    }

    public var currentExternalFolderURL: URL? {
        lock.lock()
        defer { lock.unlock() }
        return externalFolderURL
    }

    public func ensureWorkspaceDirectory() {
        try? fm.createDirectory(at: rootURL, withIntermediateDirectories: true)
    }

    // MARK: - Path Jailing, Windows Safety & Security-Scoped External Access

    private struct ResolvedTarget {
        let url: URL
        let root: URL
        let isExternal: Bool
        let relativePath: String
        let requestedName: String
    }

    private func canonicalRoot(_ url: URL) -> URL {
        url.resolvingSymlinksInPath().standardizedFileURL
    }

    private func isContained(_ candidate: URL, inside canonicalBase: URL) -> Bool {
        let basePath = canonicalBase.path.hasSuffix("/") ? canonicalBase.path : canonicalBase.path + "/"
        let candPath = candidate.path
        return candPath == canonicalBase.path || candPath.hasPrefix(basePath)
    }

    private func validateComponent(_ part: String) throws {
        if part == ".." {
            throw WorkspaceError.outsideWorkspace(part)
        }
        if part.lowercased() == Self.trashFolderName {
            throw WorkspaceError.invalidPath("Direct access to internal '.trash' folder is reserved.")
        }
        if part.rangeOfCharacter(from: Self.illegalComponentChars) != nil {
            throw WorkspaceError.invalidPath("Path component '\(part)' contains characters invalid on Windows/macOS.")
        }
        if part.hasSuffix(".") || part.hasSuffix(" ") {
            throw WorkspaceError.invalidPath("Path component '\(part)' cannot end with a dot or space.")
        }
        let stem = part.split(separator: ".", maxSplits: 1).first.map(String.init)?.lowercased() ?? part.lowercased()
        if Self.windowsReservedNames.contains(stem) {
            throw WorkspaceError.invalidPath("'\(part)' is a reserved Windows filename.")
        }
    }

    private func normalizeRelativeComponents(_ rawPath: String) throws -> (isExternal: Bool, components: [String]) {
        let trimmed = rawPath
            .replacingOccurrences(of: "\\", with: "/")
            .trimmingCharacters(in: .whitespacesAndNewlines)

        if trimmed.contains("\0") {
            throw WorkspaceError.invalidPath("Path contains null byte.")
        }
        if trimmed.hasPrefix("/") || trimmed.hasPrefix("~") {
            throw WorkspaceError.outsideWorkspace(rawPath)
        }
        if trimmed.unicodeScalars.contains(where: { $0.value < 0x20 }) {
            throw WorkspaceError.invalidPath("Path contains control characters.")
        }

        var parts = trimmed.split(separator: "/").map(String.init).filter { !$0.isEmpty && $0 != "." }
        let isExternal: Bool
        if let first = parts.first, first.lowercased() == Self.externalPrefix {
            isExternal = true
            parts.removeFirst()
        } else {
            isExternal = false
        }

        for part in parts {
            try validateComponent(part)
        }
        return (isExternal, parts)
    }

    private func withResolvedTarget<T>(
        _ rawPath: String,
        allowRoot: Bool = false,
        _ body: (ResolvedTarget) throws -> T
    ) throws -> T {
        ensureWorkspaceDirectory()
        let parsed = try normalizeRelativeComponents(rawPath)
        let baseRoot: URL
        var scopedExt: URL?
        if parsed.isExternal {
            lock.lock()
            let ext = externalFolderURL
            lock.unlock()
            guard let ext else {
                throw WorkspaceError.notFound("No external folder is mounted. Mount a folder in Workspace first.")
            }
            baseRoot = ext
            if ext.startAccessingSecurityScopedResource() {
                scopedExt = ext
            }
        } else {
            baseRoot = rootURL
        }
        defer {
            scopedExt?.stopAccessingSecurityScopedResource()
        }

        if parsed.components.isEmpty && !allowRoot {
            throw WorkspaceError.invalidPath("A file path inside Workspace is required.")
        }

        let canonBase = canonicalRoot(baseRoot)
        var target = baseRoot
        for comp in parsed.components {
            target.appendPathComponent(comp, isDirectory: false)
        }

        // Verify deepest existing ancestor and resolved path stay strictly inside canonBase (after security scope is active).
        var probe = target
        while !fm.fileExists(atPath: probe.path) {
            let parent = probe.deletingLastPathComponent()
            if parent.path == probe.path { break }
            probe = parent
        }
        guard isContained(canonicalRoot(probe), inside: canonBase) else {
            throw WorkspaceError.outsideWorkspace(rawPath)
        }
        let canonTarget = canonicalRoot(target)
        guard isContained(canonTarget, inside: canonBase) else {
            throw WorkspaceError.outsideWorkspace(rawPath)
        }

        let rel = parsed.isExternal
            ? ([Self.externalPrefix] + parsed.components).joined(separator: "/")
            : parsed.components.joined(separator: "/")
        let reqName = parsed.components.last ?? ""
        let resolved = ResolvedTarget(
            url: canonTarget,
            root: canonBase,
            isExternal: parsed.isExternal,
            relativePath: rel,
            requestedName: reqName
        )
        return try body(resolved)
    }

    private func checkNoSymlinkEscape(_ url: URL, inside canonBase: URL) -> Bool {
        isContained(canonicalRoot(url), inside: canonBase)
    }

    private func checkCaseCollision(for target: ResolvedTarget) throws {
        let parent = target.url.deletingLastPathComponent()
        let desiredName = target.requestedName.isEmpty ? target.url.lastPathComponent : target.requestedName
        guard let siblings = try? fm.contentsOfDirectory(atPath: parent.path) else { return }
        for sibling in siblings {
            if sibling.caseInsensitiveCompare(desiredName) == .orderedSame && sibling != desiredName {
                throw WorkspaceError.caseCollision(desiredName, sibling)
            }
        }
    }

    private func currentWorkspaceBytes() -> Int64 {
        guard let enumerator = fm.enumerator(
            at: rootURL,
            includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey],
            options: []
        ) else {
            return 0
        }
        var total: Int64 = 0
        while let next = enumerator.nextObject() as? URL {
            if let vals = try? next.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]),
               vals.isRegularFile == true {
                total += Int64(vals.fileSize ?? 0)
            }
        }
        return total
    }

    private func enforceQuota(additionalBytes: Int64, target: ResolvedTarget) throws {
        guard !target.isExternal, additionalBytes > 0 else { return }
        let used = currentWorkspaceBytes()
        if used + additionalBytes > Self.maxWorkspaceQuotaBytes {
            throw WorkspaceError.quotaExceeded(used + additionalBytes, Self.maxWorkspaceQuotaBytes)
        }
    }

    private func applyCompleteFileProtection(to url: URL) {
        #if os(iOS)
        try? fm.setAttributes([.protectionKey: FileProtectionType.complete], ofItemAtPath: url.path)
        #endif
    }

    // MARK: - Structured Listing for UI & Tools

    public func listEntries(subpath: String = "", recursive: Bool = false, limit: Int = 200) throws -> [WorkspaceEntry] {
        try withResolvedTarget(subpath, allowRoot: true) { target in
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: target.url.path, isDirectory: &isDir) else {
                throw WorkspaceError.notFound(subpath.isEmpty ? "Workspace" : subpath)
            }
            guard isDir.boolValue else {
                throw WorkspaceError.invalidPath("'\(subpath)' is a file, not a directory.")
            }

            let cappedLimit = max(1, min(limit, 500))
            var entries: [WorkspaceEntry] = []
            let keys: Set<URLResourceKey> = [.isDirectoryKey, .fileSizeKey, .contentModificationDateKey, .isSymbolicLinkKey]

            func appendItem(_ itemURL: URL) {
                guard entries.count < cappedLimit else { return }
                let name = itemURL.lastPathComponent
                if name == ".DS_Store" || name.hasPrefix("._") || name == Self.trashFolderName { return }
                guard checkNoSymlinkEscape(itemURL, inside: target.root) else { return }

                let vals = try? itemURL.resourceValues(forKeys: keys)
                let dirFlag = vals?.isDirectory ?? false
                let size = Int64(vals?.fileSize ?? 0)
                let mod = vals?.contentModificationDate ?? Date.distantPast

                let canonItem = canonicalRoot(itemURL).path
                let basePrefix = target.root.path.hasSuffix("/") ? target.root.path : target.root.path + "/"
                let stripped = canonItem.hasPrefix(basePrefix) ? String(canonItem.dropFirst(basePrefix.count)) : name
                if stripped.split(separator: "/").contains(Substring(Self.trashFolderName)) { return }
                let relPath = target.isExternal ? "\(Self.externalPrefix)/\(stripped)" : stripped
                entries.append(WorkspaceEntry(
                    relativePath: relPath,
                    name: name,
                    isDirectory: dirFlag,
                    byteSize: size,
                    modifiedAt: mod,
                    isExternal: target.isExternal
                ))
            }

            if recursive {
                if let enumerator = fm.enumerator(
                    at: target.url,
                    includingPropertiesForKeys: Array(keys),
                    options: [.skipsHiddenFiles]
                ) {
                    while let next = enumerator.nextObject() as? URL {
                        appendItem(next)
                        if entries.count >= cappedLimit { break }
                    }
                }
            } else {
                let children = (try? fm.contentsOfDirectory(
                    at: target.url,
                    includingPropertiesForKeys: Array(keys),
                    options: [.skipsHiddenFiles]
                )) ?? []
                for child in children {
                    appendItem(child)
                }
            }

            entries.sort { lhs, rhs in
                if lhs.isDirectory != rhs.isDirectory { return lhs.isDirectory }
                return lhs.relativePath.localizedCaseInsensitiveCompare(rhs.relativePath) == .orderedAscending
            }
            return entries
        }
    }

    public func listFilesSummary(subpath: String = "", recursive: Bool = true, limit: Int = 120) -> String {
        do {
            var entries = try listEntries(subpath: subpath, recursive: recursive, limit: limit)
            if subpath.isEmpty, currentExternalFolderURL != nil {
                if let extEntries = try? listEntries(subpath: Self.externalPrefix, recursive: false, limit: 40) {
                    entries.append(contentsOf: extEntries)
                }
            }
            if entries.isEmpty {
                return subpath.isEmpty
                    ? "Workspace is currently empty. Create files with files(action=write, path=..., content=...)."
                    : "Folder '\(subpath)' is empty."
            }
            let fmt = ISO8601DateFormatter()
            fmt.formatOptions = [.withFullDate]
            let lines = entries.map { e -> String in
                if e.isDirectory {
                    return "[dir] \(e.relativePath)/"
                }
                return "\(e.relativePath) (\(Self.formatBytes(e.byteSize)), \(fmt.string(from: e.modifiedAt)))"
            }
            return lines.joined(separator: "\n")
        } catch {
            return "Error: \(error.localizedDescription)"
        }
    }

    // MARK: - Read / Write / Edit / Append / Move / Soft-Delete / Search

    public func readFile(
        path: String,
        startLine: Int? = nil,
        endLine: Int? = nil,
        maxChars: Int = WorkspaceStore.maxReadPageChars
    ) throws -> String {
        try withResolvedTarget(path) { target in
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: target.url.path, isDirectory: &isDir) else {
                throw WorkspaceError.notFound(path)
            }
            guard !isDir.boolValue else {
                throw WorkspaceError.isDirectory(path)
            }
            let attrs = try fm.attributesOfItem(atPath: target.url.path)
            let size = (attrs[.size] as? NSNumber)?.int64Value ?? 0
            if size > Self.maxTextFileBytes {
                throw WorkspaceError.fileTooLarge(path, size, Self.maxTextFileBytes)
            }
            let data = try Data(contentsOf: target.url)
            if data.prefix(8192).contains(0) {
                throw WorkspaceError.binaryFile(path, size)
            }
            guard let text = String(data: data, encoding: .utf8) else {
                throw WorkspaceError.binaryFile(path, size)
            }

            let allLines = text.components(separatedBy: "\n")
            let totalLines = allLines.count
            let lo = max(1, startLine ?? 1)
            let hi = min(totalLines, endLine ?? totalLines)
            if lo > hi {
                return "[\(target.relativePath): \(totalLines) lines total; requested lines \(lo)-\(hi) out of range]"
            }
            let cappedChars = max(512, min(maxChars, Self.maxReadPageChars))
            var outLines: [String] = []
            var usedChars = 0
            var lastIncludedLine = lo - 1
            var truncated = false
            for idx in (lo - 1)..<hi {
                let numbered = "\(idx + 1): \(allLines[idx])"
                if !outLines.isEmpty && usedChars + numbered.count + 1 > cappedChars {
                    truncated = true
                    break
                }
                if outLines.isEmpty && numbered.count > cappedChars {
                    outLines.append(String(numbered.prefix(cappedChars)))
                    lastIncludedLine = idx + 1
                    truncated = true
                    break
                }
                outLines.append(numbered)
                usedChars += numbered.count + 1
                lastIncludedLine = idx + 1
            }

            let header = "[\(target.relativePath) | lines \(lo)-\(lastIncludedLine) of \(totalLines) | \(Self.formatBytes(size))]"
            let body = outLines.joined(separator: "\n")
            return truncated
                ? "\(header)\n\(body)\n... (page cap reached; pass start_line=\(lastIncludedLine + 1) to read further)"
                : "\(header)\n\(body)"
        }
    }

    public func readRawText(path: String) throws -> String {
        try withResolvedTarget(path) { target in
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: target.url.path, isDirectory: &isDir) else {
                throw WorkspaceError.notFound(path)
            }
            guard !isDir.boolValue else {
                throw WorkspaceError.isDirectory(path)
            }
            let attrs = try fm.attributesOfItem(atPath: target.url.path)
            let size = (attrs[.size] as? NSNumber)?.int64Value ?? 0
            if size > Self.maxTextFileBytes {
                throw WorkspaceError.fileTooLarge(path, size, Self.maxTextFileBytes)
            }
            let data = try Data(contentsOf: target.url)
            if data.prefix(8192).contains(0) {
                throw WorkspaceError.binaryFile(path, size)
            }
            guard let text = String(data: data, encoding: .utf8) else {
                throw WorkspaceError.binaryFile(path, size)
            }
            return text
        }
    }

    public func writeFile(path: String, content: String) throws -> String {
        let data = Data(content.utf8)
        if Int64(data.count) > Self.maxSingleWriteBytes {
            throw WorkspaceError.fileTooLarge(path, Int64(data.count), Self.maxSingleWriteBytes)
        }
        return try withResolvedTarget(path) { target in
            let parent = target.url.deletingLastPathComponent()
            try fm.createDirectory(at: parent, withIntermediateDirectories: true)
            guard checkNoSymlinkEscape(parent, inside: target.root) else {
                throw WorkspaceError.outsideWorkspace(path)
            }
            try checkCaseCollision(for: target)
            let prevSize = ((try? fm.attributesOfItem(atPath: target.url.path)[.size]) as? NSNumber)?.int64Value ?? 0
            try enforceQuota(additionalBytes: max(0, Int64(data.count) - prevSize), target: target)
            try data.write(to: target.url, options: .atomic)
            applyCompleteFileProtection(to: target.url)
            let lineCount = content.isEmpty ? 0 : content.components(separatedBy: "\n").count
            return "Wrote \(target.relativePath) (\(Self.formatBytes(Int64(data.count))), \(lineCount) lines)."
        }
    }

    public func appendFile(path: String, content: String) throws -> String {
        let chunkData = Data(content.utf8)
        if Int64(chunkData.count) > Self.maxSingleWriteBytes {
            throw WorkspaceError.fileTooLarge(path, Int64(chunkData.count), Self.maxSingleWriteBytes)
        }
        return try withResolvedTarget(path) { target in
            var existing = ""
            if fm.fileExists(atPath: target.url.path) {
                existing = try readRawText(path: path)
            } else {
                let parent = target.url.deletingLastPathComponent()
                try fm.createDirectory(at: parent, withIntermediateDirectories: true)
                try checkCaseCollision(for: target)
            }
            let combined: String
            if existing.isEmpty {
                combined = content
            } else if existing.hasSuffix("\n") || content.hasPrefix("\n") {
                combined = existing + content
            } else {
                combined = existing + "\n" + content
            }
            let data = Data(combined.utf8)
            if Int64(data.count) > Self.maxTextFileBytes {
                throw WorkspaceError.fileTooLarge(path, Int64(data.count), Self.maxTextFileBytes)
            }
            try enforceQuota(additionalBytes: Int64(chunkData.count), target: target)
            try data.write(to: target.url, options: .atomic)
            applyCompleteFileProtection(to: target.url)
            let lineCount = combined.isEmpty ? 0 : combined.components(separatedBy: "\n").count
            return "Appended to \(target.relativePath) (\(Self.formatBytes(Int64(data.count))), \(lineCount) lines)."
        }
    }

    public func editFile(path: String, oldText: String, newText: String, replaceAll: Bool = false) throws -> String {
        guard !oldText.isEmpty else {
            throw WorkspaceError.invalidPath("old_text must not be empty.")
        }
        return try withResolvedTarget(path) { target in
            let original = try readRawText(path: path)
            var occurrences = 0
            var searchStart = original.startIndex
            while let range = original.range(of: oldText, range: searchStart..<original.endIndex) {
                occurrences += 1
                searchStart = range.upperBound
            }
            if occurrences == 0 {
                throw WorkspaceError.editMatchNotFound(target.relativePath)
            }
            if occurrences > 1 && !replaceAll {
                throw WorkspaceError.editMatchAmbiguous(target.relativePath, occurrences)
            }

            let updated: String
            if replaceAll {
                updated = original.replacingOccurrences(of: oldText, with: newText)
            } else if let firstRange = original.range(of: oldText) {
                updated = original.replacingCharacters(in: firstRange, with: newText)
            } else {
                throw WorkspaceError.editMatchNotFound(target.relativePath)
            }

            let data = Data(updated.utf8)
            if Int64(data.count) > Self.maxTextFileBytes {
                throw WorkspaceError.fileTooLarge(path, Int64(data.count), Self.maxTextFileBytes)
            }
            try data.write(to: target.url, options: .atomic)
            applyCompleteFileProtection(to: target.url)
            let countLabel = replaceAll ? "\(occurrences) occurrence(s)" : "1 occurrence"
            return "Edited \(target.relativePath) (replaced \(countLabel); now \(Self.formatBytes(Int64(data.count))))."
        }
    }

    public func moveFile(from sourcePath: String, to destPath: String) throws -> String {
        try withResolvedTarget(sourcePath) { src in
            try withResolvedTarget(destPath) { dst in
                guard src.isExternal == dst.isExternal else {
                    throw WorkspaceError.invalidPath("Move must stay within the same root (Workspace or @external).")
                }
                guard fm.fileExists(atPath: src.url.path) else {
                    throw WorkspaceError.notFound(sourcePath)
                }
                let parent = dst.url.deletingLastPathComponent()
                try fm.createDirectory(at: parent, withIntermediateDirectories: true)
                guard checkNoSymlinkEscape(parent, inside: dst.root) else {
                    throw WorkspaceError.outsideWorkspace(destPath)
                }
                if dst.url.path != src.url.path {
                    try checkCaseCollision(for: dst)
                }
                if fm.fileExists(atPath: dst.url.path) && dst.url.path != src.url.path {
                    _ = try? moveItemToTrash(dst.url, baseRoot: dst.root)
                }
                try fm.moveItem(at: src.url, to: dst.url)
                return "Moved \(src.relativePath) -> \(dst.relativePath)."
            }
        }
    }

    private func moveItemToTrash(_ itemURL: URL, baseRoot: URL) throws -> URL {
        let trashDir = baseRoot.appendingPathComponent(Self.trashFolderName, isDirectory: true)
        try fm.createDirectory(at: trashDir, withIntermediateDirectories: true)
        let stamp = Int(Date().timeIntervalSince1970)
        let safeName = "\(stamp)_\(UUID().uuidString.prefix(6).lowercased())_\(itemURL.lastPathComponent)"
        let trashDest = trashDir.appendingPathComponent(safeName)
        try fm.moveItem(at: itemURL, to: trashDest)
        return trashDest
    }

    /// Soft-deletes an item by moving it into `.trash/` (never permanently destroys files from tool calls).
    public func deleteFile(path: String) throws -> String {
        try withResolvedTarget(path) { target in
            guard target.url.path != target.root.path else {
                throw WorkspaceError.invalidPath("Cannot delete the Workspace root directory.")
            }
            guard fm.fileExists(atPath: target.url.path) else {
                throw WorkspaceError.notFound(path)
            }
            _ = try moveItemToTrash(target.url, baseRoot: target.root)
            return "Moved \(target.relativePath) to .trash."
        }
    }

    /// Permanently removes a user-confirmed item from UI (used only by explicit user swipe-delete in WorkspaceSheet).
    public func hardDeleteFile(path: String) throws {
        try withResolvedTarget(path) { target in
            guard target.url.path != target.root.path else {
                throw WorkspaceError.invalidPath("Cannot delete the Workspace root directory.")
            }
            guard fm.fileExists(atPath: target.url.path) else { return }
            try fm.removeItem(at: target.url)
        }
    }

    public func searchFiles(query: String, subpath: String = "", useRegex: Bool = false, maxHits: Int = 30) throws -> String {
        let needle = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !needle.isEmpty else {
            throw WorkspaceError.invalidPath("Search query must not be empty.")
        }
        let regex: NSRegularExpression?
        if useRegex {
            regex = try NSRegularExpression(pattern: needle, options: [.caseInsensitive])
        } else {
            regex = nil
        }

        let entries = try listEntries(subpath: subpath, recursive: true, limit: 300)
        var hits: [String] = []
        let capped = max(1, min(maxHits, 60))

        for entry in entries where !entry.isDirectory {
            if entry.byteSize > Self.maxSearchFileBytes { continue }
            guard let text = try? readRawText(path: entry.relativePath) else { continue }
            let lines = text.components(separatedBy: "\n")
            for (idx, line) in lines.enumerated() {
                let matched: Bool
                if let regex {
                    let ns = line as NSString
                    matched = regex.firstMatch(in: line, options: [], range: NSRange(location: 0, length: ns.length)) != nil
                } else {
                    matched = line.range(of: needle, options: .caseInsensitive) != nil
                }
                if matched {
                    let trimmed = line.trimmingCharacters(in: .whitespaces)
                    hits.append("\(entry.relativePath):\(idx + 1): \(String(trimmed.prefix(160)))")
                    if hits.count >= capped { break }
                }
            }
            if hits.count >= capped { break }
        }

        if hits.isEmpty {
            return "No workspace matches found for '\(needle)'."
        }
        return hits.joined(separator: "\n")
    }

    public func resolvedFileURL(for relativePath: String) throws -> URL {
        try withResolvedTarget(relativePath) { target in
            guard fm.fileExists(atPath: target.url.path) else {
                throw WorkspaceError.notFound(relativePath)
            }
            return target.url
        }
    }

    public func loadFilesSnapshot(paths: [String], maxTotalBytes: Int = 256 * 1024) -> [String: String] {
        var out: [String: String] = [:]
        var used = 0
        for p in paths.prefix(12) {
            let trimmed = p.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, let txt = try? readRawText(path: trimmed) else { continue }
            if used + txt.utf8.count > maxTotalBytes { continue }
            out[trimmed] = txt
            used += txt.utf8.count
        }
        return out
    }

    public func importExternalFile(from sourceURL: URL, intoSubpath subpath: String = "") throws -> String {
        let started = sourceURL.startAccessingSecurityScopedResource()
        defer {
            if started { sourceURL.stopAccessingSecurityScopedResource() }
        }
        let name = sourceURL.lastPathComponent
        let rel = subpath.isEmpty ? name : "\(subpath)/\(name)"
        return try withResolvedTarget(rel) { target in
            let parent = target.url.deletingLastPathComponent()
            try fm.createDirectory(at: parent, withIntermediateDirectories: true)
            try checkCaseCollision(for: target)
            if fm.fileExists(atPath: target.url.path) {
                _ = try? moveItemToTrash(target.url, baseRoot: target.root)
            }
            try fm.copyItem(at: sourceURL, to: target.url)
            applyCompleteFileProtection(to: target.url)
            return target.relativePath
        }
    }

    public static func formatBytes(_ bytes: Int64) -> String {
        if bytes < 1024 { return "\(bytes) B" }
        let kb = Double(bytes) / 1024.0
        if kb < 1024 { return String(format: "%.1f KB", kb) }
        return String(format: "%.2f MB", kb / 1024.0)
    }
}
