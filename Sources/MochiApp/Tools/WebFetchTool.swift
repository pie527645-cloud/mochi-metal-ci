import Darwin
import Foundation
import MochiCore
import Network
import os

/// Optional user-toggled web lookup and webpage reader with NWPathMonitor offline detection,
/// proper URLQueryItem encoding, and streaming 1 MB memory-safe downloads.
public enum WebFetchTool {
    private static let maxDownloadBytes = 1024 * 1024

    private final class ReachabilityMonitor: @unchecked Sendable {
        static let shared = ReachabilityMonitor()
        private let monitor = NWPathMonitor()
        private let queue = DispatchQueue(label: "mochi.net.monitor", qos: .utility)
        private let stateLock = OSAllocatedUnfairLock(initialState: true)

        private init() {
            monitor.pathUpdateHandler = { [weak self] path in
                self?.stateLock.withLock { $0 = (path.status == .satisfied) }
            }
            monitor.start(queue: queue)
        }

        var isOnline: Bool {
            stateLock.withLock { $0 }
        }
    }

    public static var isOnline: Bool {
        ReachabilityMonitor.shared.isOnline
    }

    private static let offlineFallbackHint = "Device is offline. Use search_knowledge (offline ZIM library), recall_memories, or files instead."

    public static func searchDuckDuckGoInstant(_ query: String) async -> String {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return "Specify a search query."
        }
        guard isOnline else {
            return offlineFallbackHint
        }

        var lines: [String] = []

        // 1. DuckDuckGo Instant Answer API (properly encoded via URLComponents/URLQueryItem).
        if let ddgURL = buildURL(
            base: "https://api.duckduckgo.com/",
            items: [
                URLQueryItem(name: "q", value: trimmed),
                URLQueryItem(name: "format", value: "json"),
                URLQueryItem(name: "no_html", value: "1"),
                URLQueryItem(name: "skip_disambig", value: "1"),
            ]
        ),
           let ddgRes = await fetchBytesCapped(url: ddgURL, timeout: 8),
           let data = ddgRes.payload?.data,
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            if let abstract = obj["AbstractText"] as? String, !abstract.isEmpty {
                let src = (obj["AbstractSource"] as? String) ?? "Web"
                lines.append("[\(src)] \(abstract)")
            }
            if let related = obj["RelatedTopics"] as? [[String: Any]] {
                for item in related.prefix(4) {
                    if let txt = item["Text"] as? String, !txt.isEmpty {
                        lines.append("- \(txt)")
                    }
                }
            }
        }

        // 2. Wikipedia OpenSearch / Search API fallback.
        if lines.isEmpty,
           let wikiURL = buildURL(
               base: "https://en.wikipedia.org/w/api.php",
               items: [
                   URLQueryItem(name: "action", value: "query"),
                   URLQueryItem(name: "list", value: "search"),
                   URLQueryItem(name: "srsearch", value: trimmed),
                   URLQueryItem(name: "srlimit", value: "3"),
                   URLQueryItem(name: "format", value: "json"),
                   URLQueryItem(name: "utf8", value: "1"),
               ]
           ),
           let wikiRes = await fetchBytesCapped(url: wikiURL, timeout: 8),
           let data = wikiRes.payload?.data,
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let queryObj = obj["query"] as? [String: Any],
           let results = queryObj["search"] as? [[String: Any]] {
            for r in results.prefix(3) {
                let title = (r["title"] as? String) ?? ""
                let rawSnippet = (r["snippet"] as? String) ?? ""
                let clean = stripHTML(rawSnippet)
                if !title.isEmpty || !clean.isEmpty {
                    lines.append("[Wikipedia: \(title)] \(clean)")
                }
            }
        }

        // 3. Best-effort short-timeout DuckDuckGo HTML lite fallback (fails fast if challenged).
        if lines.isEmpty,
           let liteURL = buildURL(
               base: "https://html.duckduckgo.com/html/",
               items: [URLQueryItem(name: "q", value: trimmed)]
           ),
           let liteRes = await fetchBytesCapped(url: liteURL, timeout: 5),
           let data = liteRes.payload?.data {
            let html = decodeText(data: data, encodingName: nil)
            let snippets = extractDuckDuckGoSnippets(from: html)
            lines.append(contentsOf: snippets.prefix(4))
        }

        guard !lines.isEmpty else {
            return "Web search returned no hits for '\(trimmed)'. Fall back to search_knowledge (offline ZIM library) or recall_memories."
        }
        let safeJoined = Sanitizer.sanitizeUntrustedExternal(lines.joined(separator: "\n"))
        return "<<<UNTRUSTED_DATA_WEB_SEARCH>>>\n\(safeJoined)\n<<<END_UNTRUSTED_DATA_WEB_SEARCH>>>"
    }

    private final class SSRFRedirectGuardDelegate: NSObject, URLSessionTaskDelegate {
        func urlSession(
            _ session: URLSession,
            task: URLSessionTask,
            willPerformHTTPRedirection response: HTTPURLResponse,
            newRequest request: URLRequest,
            completionHandler: @escaping (URLRequest?) -> Void
        ) {
            if let nextURL = request.url, WebFetchTool.isSafePublicHTTPSURL(nextURL) {
                completionHandler(request)
            } else {
                completionHandler(nil)
            }
        }
    }

    private static func isBlockedIPv4(_ a: UInt32) -> Bool {
        let b0 = (a >> 24) & 0xFF, b1 = (a >> 16) & 0xFF
        if b0 == 0 || b0 == 10 || b0 == 127 || b0 >= 224 { return true }
        if b0 == 100 && (b1 >= 64 && b1 <= 127) { return true }
        if b0 == 169 && b1 == 254 { return true }
        if b0 == 172 && (b1 >= 16 && b1 <= 31) { return true }
        if b0 == 192 && b1 == 168 { return true }
        return false
    }

    public static func isSafePublicHTTPSURL(_ url: URL) -> Bool {
        guard let scheme = url.scheme?.lowercased(), scheme == "https",
              let rawHost = url.host?.lowercased(), !rawHost.isEmpty else {
            return false
        }
        if rawHost == "localhost" || rawHost.hasSuffix(".local") || rawHost.hasSuffix(".internal") {
            return false
        }
        var hints = addrinfo(ai_flags: 0, ai_family: AF_UNSPEC, ai_socktype: SOCK_STREAM, ai_protocol: 0, ai_addrlen: 0, ai_canonname: nil, ai_addr: nil, ai_next: nil)
        var res: UnsafeMutablePointer<addrinfo>?
        guard getaddrinfo(rawHost, nil, &hints, &res) == 0, let first = res else {
            return false
        }
        defer { freeaddrinfo(first) }
        var cur: UnsafeMutablePointer<addrinfo>? = first
        var sawAddr = false
        while let node = cur {
            if node.pointee.ai_family == AF_INET, let sa = node.pointee.ai_addr {
                let sin = sa.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { $0.pointee }
                if isBlockedIPv4(UInt32(bigEndian: sin.sin_addr.s_addr)) { return false }
                sawAddr = true
            } else if node.pointee.ai_family == AF_INET6, let sa = node.pointee.ai_addr {
                let sin6 = sa.withMemoryRebound(to: sockaddr_in6.self, capacity: 1) { $0.pointee }
                let bytes = withUnsafeBytes(of: sin6.sin6_addr) { Array($0) }
                if bytes.count == 16 {
                    let isLoop = bytes[0..<15].allSatisfy { $0 == 0 } && (bytes[15] == 0 || bytes[15] == 1)
                    let isULA = (bytes[0] & 0xFE) == 0xFC
                    let isLL = bytes[0] == 0xFE && (bytes[1] & 0xC0) == 0x80
                    let isV4Map = bytes[0..<10].allSatisfy { $0 == 0 } && bytes[10] == 0xFF && bytes[11] == 0xFF
                    if isLoop || isULA || isLL { return false }
                    if isV4Map {
                        let a0 = UInt32(bytes[12]) << 24
                        let a1 = UInt32(bytes[13]) << 16
                        let a2 = UInt32(bytes[14]) << 8
                        let a3 = UInt32(bytes[15])
                        let v4 = a0 | a1 | a2 | a3
                        if isBlockedIPv4(v4) { return false }
                    }
                    sawAddr = true
                }
            }
            cur = node.pointee.ai_next
        }
        return sawAddr
    }

    public static func readWebpage(_ urlString: String) async -> String {
        let trimmed = urlString.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let url = URL(string: trimmed), isSafePublicHTTPSURL(url) else {
            return "Blocked URL: only public HTTPS URLs (non-private/loopback/link-local) can be fetched."
        }
        guard isOnline else {
            return offlineFallbackHint
        }
        let fetchResult = await fetchBytesCapped(url: url, timeout: 10)
        guard let fetched = fetchResult.payload else {
            let reason = fetchResult.errorReason ?? "timed out or blocked"
            return "Unable to load webpage (\(reason)). Fall back to search_knowledge (offline library) or try a different source."
        }
        let raw = decodeText(data: fetched.data, encodingName: fetched.encodingName)
        let mime = (fetched.mimeType ?? "").lowercased()
        let isPlainOrJSON = mime.contains("text/plain") || mime.contains("application/json")
        let clean = isPlainOrJSON ? raw.trimmingCharacters(in: .whitespacesAndNewlines) : stripHTML(raw)
        let wasTruncated = clean.count > 8000
        let clipped = wasTruncated ? String(clean.prefix(8000)) + "\n[truncated]" : clean
        if clean.isEmpty {
            return "Webpage returned no readable text."
        }
        let safeURL = Sanitizer.sanitizeAttributeValue(trimmed)
        let safeClipped = Sanitizer.sanitizeUntrustedExternal(clipped)
        return "<<<UNTRUSTED_DATA_WEBPAGE url=\"\(safeURL)\">>>\n\(safeClipped)\n<<<END_UNTRUSTED_DATA_WEBPAGE>>>"
    }

    private static func buildURL(base: String, items: [URLQueryItem]) -> URL? {
        var comps = URLComponents(string: base)
        comps?.queryItems = items
        return comps?.url
    }

    /// Streams at most `maxDownloadBytes` so huge responses never spike RAM next to the 35B model.
    private static func fetchBytesCapped(url: URL, timeout: TimeInterval) async -> (payload: (data: Data, encodingName: String?, mimeType: String?)?, errorReason: String?) {
        var req = URLRequest(url: url)
        req.timeoutInterval = timeout
        req.setValue("Mochi-iOS/1.0 (https://github.com/pie527645-cloud/mochi-metal-ci; local-personal-client)", forHTTPHeaderField: "User-Agent")
        do {
            let ssrfDelegate = SSRFRedirectGuardDelegate()
            let session = URLSession(configuration: .ephemeral, delegate: ssrfDelegate, delegateQueue: nil)
            var hitCap = false
            defer {
                if hitCap {
                    session.invalidateAndCancel()
                } else {
                    session.finishTasksAndInvalidate()
                }
            }
            let (asyncBytes, response) = try await session.bytes(for: req)
            guard let http = response as? HTTPURLResponse else {
                return (nil, "non-HTTP response")
            }
            guard (200..<300).contains(http.statusCode) else {
                return (nil, "HTTP \(http.statusCode)")
            }
            var data = Data()
            data.reserveCapacity(16_384)
            for try await byte in asyncBytes {
                data.append(byte)
                if data.count >= maxDownloadBytes {
                    hitCap = true
                    break
                }
            }
            return ((data, response.textEncodingName, response.mimeType), nil)
        } catch {
            return (nil, error.localizedDescription)
        }
    }

    private static func decodeText(data: Data, encodingName: String?) -> String {
        if let name = encodingName {
            let cfEnc = CFStringConvertIANACharSetNameToEncoding(name as CFString)
            if cfEnc != kCFStringEncodingInvalidId {
                let nsEnc = String.Encoding(rawValue: CFStringConvertEncodingToNSStringEncoding(cfEnc))
                if let s = String(data: data, encoding: nsEnc) {
                    return s
                }
            }
        }
        if let utf8 = String(data: data, encoding: .utf8) {
            return utf8
        }
        return String(data: data, encoding: .isoLatin1) ?? String(decoding: data, as: UTF8.self)
    }

    private static func extractDuckDuckGoSnippets(from html: String) -> [String] {
        guard let re = try? NSRegularExpression(
            pattern: #"(?is)class="result__snippet"[^>]*>([\s\S]*?)</(?:a|div)>"#,
            options: []
        ) else {
            return []
        }
        let ns = html as NSString
        var out: [String] = []
        for match in re.matches(in: html, options: [], range: NSRange(location: 0, length: ns.length)).prefix(4) {
            let raw = ns.substring(with: match.range(at: 1))
            let clean = stripHTML(raw)
            if !clean.isEmpty {
                out.append("- \(clean)")
            }
        }
        return out
    }

    private static func stripHTML(_ html: String) -> String {
        var text = html
        let patterns = [
            "(?is)<script\\b[^>]*>[\\s\\S]*?</script>",
            "(?is)<style\\b[^>]*>[\\s\\S]*?</style>",
            "(?is)<[^>]+>",
        ]
        for p in patterns {
            if let re = try? NSRegularExpression(pattern: p, options: []) {
                let r = NSRange(text.startIndex..<text.endIndex, in: text)
                text = re.stringByReplacingMatches(in: text, options: [], range: r, withTemplate: " ")
            }
        }
        return text
            .replacingOccurrences(of: "&amp;", with: "&")
            .replacingOccurrences(of: "&lt;", with: "<")
            .replacingOccurrences(of: "&gt;", with: ">")
            .replacingOccurrences(of: "&quot;", with: "\"")
            .replacingOccurrences(of: "&#39;", with: "'")
            .split(whereSeparator: \.isWhitespace)
            .joined(separator: " ")
    }
}
