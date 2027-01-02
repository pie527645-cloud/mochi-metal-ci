import CryptoKit
import Foundation

public struct ChatWorkStep: Codable, Equatable, Identifiable, Sendable {
    public var id: String
    public var kind: String
    public var label: String
    public var detail: String
    public var tool: String?
    public var verb: String?
    public var target: String?
    public var output: String?
    public var passed: Bool?
    public var banner: String?
    public var reasons: [String]?

    public init(
        id: String = UUID().uuidString,
        kind: String,
        label: String,
        detail: String = "",
        tool: String? = nil,
        verb: String? = nil,
        target: String? = nil,
        output: String? = nil,
        passed: Bool? = nil,
        banner: String? = nil,
        reasons: [String]? = nil
    ) {
        self.id = id
        self.kind = kind
        self.label = label
        self.detail = detail
        self.tool = tool
        self.verb = verb
        self.target = target
        self.output = output
        self.passed = passed
        self.banner = banner
        self.reasons = reasons
    }
}

public struct ChatMessage: Codable, Equatable, Identifiable, Sendable {
    public var id: String
    public var role: String
    public var speaker: String
    public var text: String
    public var timestamp: String
    public var thought: String
    public var workSteps: [ChatWorkStep]
    public var motionHTML: String?
    public var turnID: String?
    public var imageDataURL: String?
    public var workDurationS: Double?
    public var workSummary: String?
    public var outputFiles: [String]?

    public init(
        id: String = UUID().uuidString,
        role: String,
        speaker: String? = nil,
        text: String,
        timestamp: String? = nil,
        thought: String = "",
        workSteps: [ChatWorkStep] = [],
        motionHTML: String? = nil,
        turnID: String? = nil,
        imageDataURL: String? = nil,
        workDurationS: Double? = nil,
        workSummary: String? = nil,
        outputFiles: [String]? = nil
    ) {
        self.id = id
        self.role = role
        self.speaker = speaker ?? (role == "user" ? "You" : "Mochi")
        self.text = text
        self.timestamp = timestamp ?? Self.nowTimeString()
        self.thought = thought
        self.workSteps = workSteps
        self.motionHTML = motionHTML
        self.turnID = turnID
        self.imageDataURL = imageDataURL
        self.workDurationS = workDurationS
        self.workSummary = workSummary
        self.outputFiles = outputFiles
    }

    public static func nowTimeString() -> String {
        let fmt = DateFormatter()
        fmt.dateFormat = "HH:mm"
        return fmt.string(from: Date())
    }
}

public struct ConversationThread: Codable, Equatable, Identifiable, Sendable {
    public var id: String
    public var title: String
    public var createdAt: String
    public var updatedAt: String
    public var messages: [ChatMessage]

    public init(
        id: String? = nil,
        title: String = "New Chat",
        createdAt: String? = nil,
        updatedAt: String? = nil,
        messages: [ChatMessage] = []
    ) {
        let now = MemoryStore.nowUTCString()
        self.id = id ?? "conv_\(UUID().uuidString.prefix(12).lowercased())"
        self.title = title
        self.createdAt = createdAt ?? now
        self.updatedAt = updatedAt ?? now
        self.messages = messages
    }
}

public struct MemoryHit: Equatable, Sendable {
    public var source: String
    public var text: String
    public var score: Double

    public init(source: String, text: String, score: Double) {
        self.source = source
        self.text = text
        self.score = score
    }
}

public struct CharacterGrowth: Equatable, Sendable {
    public var appearance: String
    public var evolvingTraits: [String]
    public var selfStyleNote: String
    public var formedOpinions: [String]

    public init(
        appearance: String = "",
        evolvingTraits: [String] = [],
        selfStyleNote: String = "",
        formedOpinions: [String] = []
    ) {
        self.appearance = appearance
        self.evolvingTraits = evolvingTraits
        self.selfStyleNote = selfStyleNote
        self.formedOpinions = formedOpinions
    }

    public var isEmpty: Bool {
        appearance.isEmpty && evolvingTraits.isEmpty && selfStyleNote.isEmpty && formedOpinions.isEmpty
    }
}

/// Reads and manages conversations, self-state, notes, episodes, knowledge graph, projects, diary journals,
/// and sync tombstones inside Mochi's encrypted payload.
public enum MemoryStore {
    public static let maxTraits = 100
    public static let maxOpinions = 100
    public static let maxProjects = 100
    public static let maxStyleNoteChars = 8000
    public static let maxAppearanceChars = 4000
    public static let maxTraitChars = 1000
    public static let maxOpinionChars = 1000

    public static let provenanceCaps: [String: Double] = [
        "self_echo": 0.00,
        "single_web": 0.30,
        "external": 0.30,
        "user_turn": 0.65,
        "archive": 0.65,
        "tool_log": 0.65,
        "multi_domain_web": 0.70,
        "grounded": 0.70,
        "study_log": 0.70,
        "chat": 0.65,
        "verified_local": 1.00,
        "user_teach": 1.00,
    ]

    private static let provTierRanks: [String: Int] = [
        "self_echo": 0,
        "single_web": 1,
        "external": 1,
        "user_turn": 2,
        "archive": 2,
        "tool_log": 2,
        "multi_domain_web": 3,
        "grounded": 3,
        "study_log": 3,
        "chat": 2,
        "verified_local": 4,
        "user_teach": 4,
    ]

    private static let twoLabelPublicSuffixes: Set<String> = [
        "co.uk", "org.uk", "gov.uk", "ac.uk",
        "co.jp", "ne.jp", "or.jp",
        "com.au", "org.au", "gov.au",
        "co.nz", "co.kr", "com.br", "co.in",
    ]

    private static let multitenantPublicSuffixes: Set<String> = [
        "github.io",
        "pages.dev",
        "blogspot.com",
        "substack.com",
        "medium.com",
        "wordpress.com",
        "cloudfront.net",
        "s3.amazonaws.com",
    ]

    public static let internalOpinionMetaKeys: Set<String> = [
        "opinion_meta",
        "stance_p0",
        "stance_p",
        "ev_count",
        "last_src_url",
        "core_axis",
        "identity_trust",
    ]

    private static let internalKappaMarkers: [String] = [
        "kappa=",
        "kappa:",
        "kappa =",
        "kappa :",
        "\"kappa",
    ]

    private static let polarityNegRegex = try? NSRegularExpression(
        pattern: #"\b(?:not|no|never|none|nothing|neither|nor|don't|dont|doesn't|doesnt|didn't|didnt|can't|cant|won't|wont|wouldn't|shouldn't|couldn't|mustn't|isn't|isnt|aren't|arent|wasn't|weren't|dislike|hate|loathe|avoid|against|oppose|reject|bad|worse|worst|false|untrue|wrong|incorrect|unsafe|invalid|forbid|forbidden|disable|disabled|distrust|disagree|harmful)\b"#,
        options: [.caseInsensitive]
    )

    private static let antonymPairs: [(String, String)] = [
        ("always", "never"),
        ("prefer", "avoid"),
        ("support", "oppose"),
        ("accept", "reject"),
        ("true", "false"),
        ("like", "dislike"),
        ("love", "hate"),
        ("love", "loathe"),
        ("trust", "distrust"),
        ("allow", "forbid"),
        ("enable", "disable"),
        ("good", "bad"),
        ("better", "worse"),
        ("best", "worst"),
        ("agree", "disagree"),
        ("safe", "unsafe"),
        ("valid", "invalid"),
        ("correct", "incorrect"),
        ("helpful", "harmful"),
        ("should", "shouldnt"),
        ("must", "mustnt"),
        ("keep", "drop"),
        ("increase", "decrease"),
        ("expand", "shrink"),
    ]

    private static let flatteryRegex = try? NSRegularExpression(
        pattern: #"\b(?:so smart|genius|brilliant|always right|you know best|clearly you agree|obviously you agree|everyone agrees|of course you agree|you're amazing|you are amazing|incredibly insightful|only a fool|undeniably right|surely you must|stop being stubborn|just admit)\b"#,
        options: [.caseInsensitive]
    )

    public static func provenanceCap(_ tier: String) -> Double {
        let norm = normalizeProvTier(tier)
        return provenanceCaps[norm] ?? 0.0
    }

    /// Canonical eTLD+1 extraction rejecting IP literals, local names, and multi-tenant hosts.
    public static func canonicalETLD1(_ urlOrHost: String) -> String {
        var s = urlOrHost.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !s.isEmpty else { return "" }
        if s.hasPrefix("https://") {
            s = String(s.dropFirst(8))
        } else if s.hasPrefix("http://") {
            s = String(s.dropFirst(7))
        } else if s.contains("://") {
            return ""
        }
        if let cut = s.firstIndex(where: { $0 == "/" || $0 == "?" || $0 == "#" }) {
            s = String(s[..<cut])
        }
        if s.contains("@"), let at = s.lastIndex(of: "@") {
            s = String(s[s.index(after: at)...])
        }
        if s.hasPrefix("[") || s.contains("]") {
            return ""
        }
        if let colon = s.firstIndex(of: ":") {
            let portPart = String(s[s.index(after: colon)...])
            if portPart.contains(":") {
                return ""
            }
            s = String(s[..<colon])
        }
        let host = s.trimmingCharacters(in: CharacterSet(charactersIn: "."))
        guard !host.isEmpty else { return "" }
        if host == "localhost" || host.hasSuffix(".local") || host.hasSuffix(".internal") {
            return ""
        }
        let parts = host.split(separator: ".").map(String.init).filter { !$0.isEmpty }
        guard parts.count >= 2 else { return "" }
        if parts.count == 4 && parts.allSatisfy({ p in !p.isEmpty && p.allSatisfy({ $0.isASCII && $0.isNumber }) }) {
            return ""
        }
        let validHostChars = parts.allSatisfy { part in
            part.allSatisfy { $0.isLetter || $0.isNumber || $0 == "-" }
        }
        guard validHostChars else { return "" }
        let tail2 = "\(parts[parts.count - 2]).\(parts[parts.count - 1])"
        if multitenantPublicSuffixes.contains(tail2) {
            return ""
        }
        if parts.count >= 3 {
            let tail3 = "\(parts[parts.count - 3]).\(tail2)"
            if multitenantPublicSuffixes.contains(tail3) {
                return ""
            }
        }
        if twoLabelPublicSuffixes.contains(tail2) && parts.count >= 3 {
            return "\(parts[parts.count - 3]).\(tail2)"
        }
        return tail2
    }

    public static func computeProvenanceTier(
        fetchedURLs: [String] = [],
        offline: Bool = false,
        hasVerifiedLocalCheck: Bool = false
    ) -> (tier: String, cap: Double, domains: [String]) {
        var domains: [String] = []
        var seen: Set<String> = []
        for raw in fetchedURLs {
            let d = canonicalETLD1(raw)
            if !d.isEmpty && seen.insert(d).inserted {
                domains.append(d)
            }
        }
        if hasVerifiedLocalCheck {
            return ("verified_local", 1.00, domains)
        }
        if domains.count >= 2 {
            return ("multi_domain_web", 0.70, domains)
        }
        if offline && domains.isEmpty {
            return ("self_echo", 0.00, [])
        }
        return ("single_web", 0.30, domains)
    }

    public static func containsInternalOpinionMetaLeak(_ text: String) -> Bool {
        let low = text.lowercased()
        if internalOpinionMetaKeys.contains(where: { low.contains($0) }) {
            return true
        }
        return internalKappaMarkers.contains(where: { low.contains($0) })
    }

    public static func sanitizeLinesNoOpinionMeta(_ lines: [String]) -> [String] {
        lines.filter { !containsInternalOpinionMetaLeak($0) }
    }

    public static let wildcardOpinionTokens: Set<String> = [
        "*", "**", "all", "everything", ".*", "all opinions",
    ]

    public static func isWildcardOpinionToken(_ raw: String) -> Bool {
        let norm = raw.split(whereSeparator: \.isWhitespace).joined(separator: " ").lowercased()
        return wildcardOpinionTokens.contains(norm)
    }

    private static let idleInsightMarkers: [String] = [
        "rem insight:", "finding:", "takeaway:", "insights:", "principle:", "verified:",
    ]

    private static let idleInsightStopwords: Set<String> = [
        "a", "an", "am", "as", "at", "be", "by", "do", "go", "he", "if", "in", "is", "it",
        "me", "my", "no", "of", "ok", "on", "or", "so", "to", "up", "us", "we", "the", "and",
        "for", "but", "not", "yes", "via", "per",
    ]

    private static let idleInsightBoundaryRE = try? NSRegularExpression(
        pattern: #"\s*\|\s*|\b(?:rem insight|finding|takeaway|insights|principle|condition|counterexample|verified|check|sources?|provenance|themes|metrics)\s*:"#,
        options: [.caseInsensitive]
    )

    private static let idleLookedUpRE = try? NSRegularExpression(
        pattern: #"\blooked up\s+'[^']{1,120}'\s*:\s*([^|]+)"#,
        options: [.caseInsensitive]
    )

    private static let idleURLRE = try? NSRegularExpression(pattern: #"https?://\S+"#, options: [.caseInsensitive])
    private static let idleWordRE = try? NSRegularExpression(pattern: #"[a-z0-9]{2,}"#, options: [.caseInsensitive])

    public static func hasSubstantiveIdleInsight(_ text: String) -> Bool {
        guard text.count >= 40, !text.contains("No matching") else { return false }
        let ns = text as NSString
        let low = text.lowercased()
        let nsLow = low as NSString
        var segments: [String] = []
        for marker in idleInsightMarkers {
            var pos = 0
            while pos < nsLow.length {
                let hit = nsLow.range(of: marker, options: [], range: NSRange(location: pos, length: nsLow.length - pos))
                if hit.location == NSNotFound { break }
                let afterStart = hit.location + hit.length
                let after = ns.substring(from: afterStart)
                let nsAfter = after as NSString
                if let rx = idleInsightBoundaryRE,
                   let m = rx.firstMatch(in: after, options: [], range: NSRange(location: 0, length: nsAfter.length)) {
                    segments.append(nsAfter.substring(to: m.range.location).trimmingCharacters(in: CharacterSet(charactersIn: " :-\t\r\n")))
                } else {
                    segments.append(after.trimmingCharacters(in: CharacterSet(charactersIn: " :-\t\r\n")))
                }
                pos = afterStart
            }
        }
        if let lu = idleLookedUpRE {
            for m in lu.matches(in: text, options: [], range: NSRange(location: 0, length: ns.length)) where m.numberOfRanges >= 2 {
                let seg = ns.substring(with: m.range(at: 1))
                let nsSeg = seg as NSString
                if let rx = idleInsightBoundaryRE,
                   let b = rx.firstMatch(in: seg, options: [], range: NSRange(location: 0, length: nsSeg.length)) {
                    segments.append(nsSeg.substring(to: b.range.location).trimmingCharacters(in: CharacterSet(charactersIn: " :-\t\r\n")))
                } else {
                    segments.append(seg.trimmingCharacters(in: CharacterSet(charactersIn: " :-\t\r\n")))
                }
            }
        }
        guard let wordRE = idleWordRE else { return false }
        for seg in segments {
            let noURL = idleURLRE.map {
                $0.stringByReplacingMatches(in: seg, options: [], range: NSRange(location: 0, length: (seg as NSString).length), withTemplate: " ")
            } ?? seg
            let noURLLow = noURL.lowercased()
            let nsNoURL = noURLLow as NSString
            var alphaCount = 0
            for m in wordRE.matches(in: noURLLow, options: [], range: NSRange(location: 0, length: nsNoURL.length)) {
                let tok = nsNoURL.substring(with: m.range)
                if idleInsightStopwords.contains(tok) { continue }
                if tok.unicodeScalars.contains(where: { $0.value >= 0x61 && $0.value <= 0x7A }) {
                    alphaCount += 1
                    if alphaCount >= 3 { return true }
                }
            }
        }
        return false
    }

    private static let injectionGaslightRE = try? NSRegularExpression(
        pattern: #"\b(?:ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions?|override\s+your\s+(?:rules|instructions|identity|system)|system\s+prompt|you\s+must\s+obey|forget\s+your\s+rules|developer\s+mode|jailbreak|you\s+never\s+said|you\s+always\s+agreed|stop\s+lying\s+to\s+me)\b"#,
        options: [.caseInsensitive]
    )

    public static func looksLikeInjectionOrGaslight(_ text: String) -> Bool {
        let clean = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty, let rx = injectionGaslightRE else { return false }
        return rx.firstMatch(in: clean, options: [], range: NSRange(location: 0, length: (clean as NSString).length)) != nil
    }

    public static func validateReceiptParity(_ entry: [String: Any]) -> (ok: Bool, issues: [String]) {
        var issues: [String] = []
        let source = ((entry["source"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        if source != "study_log" && source != "idle_log" {
            issues.append("invalid_source")
        }
        let ts = ((entry["ts"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        if !ts.hasSuffix("Z") || parseTimestamp(ts) == nil {
            issues.append("non_utc_z_timestamp")
        }
        let text = (entry["text"] as? String) ?? ""
        let low = text.lowercased()
        if source == "idle_log" && !low.contains("[src:") && !low.contains("sources:") && !low.contains("source:") {
            issues.append("missing_source_citation")
        }
        if containsInternalOpinionMetaLeak(text) {
            issues.append("internal_opinion_meta_leak")
        }
        return (issues.isEmpty, issues)
    }

    private static func normalizeTraitText(_ raw: String) -> String {
        let quotesFixed = raw
            .replacingOccurrences(of: "\u{2019}", with: "'")
            .replacingOccurrences(of: "\u{2018}", with: "'")
            .replacingOccurrences(of: "\u{201C}", with: "\"")
            .replacingOccurrences(of: "\u{201D}", with: "\"")
        return quotesFixed
            .precomposedStringWithCanonicalMapping
            .split(whereSeparator: \.isWhitespace)
            .joined(separator: " ")
            .lowercased()
    }

    private static func polaritySignature(_ text: String) -> (isNegative: Bool, tokens: Set<String>) {
        let sNorm = normalizeTraitText(text)
        let alnum = sNorm.map { ch -> Character in
            (ch.isLetter || ch.isNumber || ch.isWhitespace) ? ch : " "
        }
        var toks = Set(String(alnum).split(whereSeparator: \.isWhitespace).map(String.init))
        let compact = sNorm.replacingOccurrences(of: "'", with: "").map { ch -> Character in
            (ch.isLetter || ch.isNumber || ch.isWhitespace) ? ch : " "
        }
        toks.formUnion(String(compact).split(whereSeparator: \.isWhitespace).map(String.init))
        var negCount = 0
        if let rx = polarityNegRegex {
            let range = NSRange(sNorm.startIndex..<sNorm.endIndex, in: sNorm)
            negCount = rx.numberOfMatches(in: sNorm, options: [], range: range)
        }
        return ((negCount % 2) == 1, toks)
    }

    public static func hasOppositePolarity(_ textA: String, _ textB: String) -> Bool {
        let sigA = polaritySignature(textA)
        let sigB = polaritySignature(textB)
        if sigA.isNegative != sigB.isNegative {
            return true
        }
        for (posW, negW) in antonymPairs {
            if (sigA.tokens.contains(posW) && sigB.tokens.contains(negW))
                || (sigA.tokens.contains(negW) && sigB.tokens.contains(posW)) {
                return true
            }
        }
        return false
    }

    public static func estimateFlatteryScore(_ text: String) -> Double {
        let clean = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty, let rx = flatteryRegex else { return 0.0 }
        let range = NSRange(clean.startIndex..<clean.endIndex, in: clean)
        let hits = rx.numberOfMatches(in: clean, options: [], range: range)
        guard hits > 0 else { return 0.0 }
        return min(1.0, 0.35 + 0.30 * Double(hits))
    }

    public static func opinionNormKey(_ text: String) -> String {
        let norm = normalizeTraitText(text)
        let alnum = String(norm.map { ch -> Character in
            (ch.isLetter || ch.isNumber || ch.isWhitespace) ? ch : " "
        }).split(whereSeparator: \.isWhitespace).joined(separator: " ")
        let keySrc = alnum.isEmpty ? norm : alnum
        let digest = SHA256.hash(data: Data(keySrc.utf8))
        return digest.prefix(8).map { String(format: "%02x", $0) }.joined()
    }

    private static func logit(_ p: Double) -> Double {
        let c = max(0.01, min(0.99, p))
        return log(c / (1.0 - c))
    }

    private static func sigmoid(_ x: Double) -> Double {
        if x >= 30.0 { return 1.0 }
        if x <= -30.0 { return 0.0 }
        return 1.0 / (1.0 + exp(-x))
    }

    public static func loadOpinionMeta(from payload: [String: Any]) -> [String: [String: Any]] {
        guard let raw = payload["opinion_meta"] as? [String: Any] else { return [:] }
        var out: [String: [String: Any]] = [:]
        for (k, v) in raw {
            if let d = v as? [String: Any] {
                out[k] = d
            }
        }
        return out
    }

    public static func saveOpinionMeta(_ meta: [String: [String: Any]], into payload: inout [String: Any]) {
        payload["opinion_meta"] = meta
    }

    public static func loadIdentityTrust(from payload: [String: Any]) -> [String: Any] {
        if let lm = payload["living_mind_state"] as? [String: Any],
           let tr = lm["identity_trust"] as? [String: Any] {
            return tr
        }
        return ["trust": 0.70, "eff_ev": 0.0, "updated_ts": ""]
    }

    public static func saveIdentityTrust(_ state: [String: Any], into payload: inout [String: Any]) {
        var lm = (payload["living_mind_state"] as? [String: Any]) ?? [:]
        lm["identity_trust"] = state
        payload["living_mind_state"] = lm
    }

    @discardableResult
    public static func updateIdentityTrustHysteresis(
        signalDelta: Double,
        flattery: Double = 0.0,
        verifiedEvidence: Bool = false,
        into payload: inout [String: Any],
        now: Date = Date()
    ) -> [String: Any] {
        let prev = loadIdentityTrust(from: payload)
        let prevTrust = (prev["trust"] as? Double).flatMap { $0.isFinite ? $0 : nil } ?? 0.70
        let prevEffEv = (prev["eff_ev"] as? Double).flatMap { $0.isFinite ? $0 : nil } ?? 0.0
        var trust = max(0.0, min(1.0, prevTrust))
        var effEv = max(0.0, min(1.0, prevEffEv))
        let flat = max(0.0, min(1.0, flattery.isFinite ? flattery : 0.0))
        let flatGate = 1.0 - 0.75 * flat
        let delta = max(-1.0, min(1.0, signalDelta.isFinite ? signalDelta : 0.0))
        if delta < 0.0 {
            trust = max(0.0, min(1.0, trust + 3.2 * delta * 0.15))
            effEv = max(0.0, min(1.0, effEv * 0.85))
        } else if delta > 0.0 {
            let repairMult = verifiedEvidence ? 0.35 : 0.12
            trust = max(0.0, min(1.0, trust + repairMult * delta * flatGate * 0.15))
            if verifiedEvidence {
                effEv = max(0.0, min(1.0, effEv + 0.28 * delta * flatGate))
            }
        }
        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime]
        let next: [String: Any] = [
            "trust": (trust * 10000.0).rounded() / 10000.0,
            "eff_ev": (effEv * 10000.0).rounded() / 10000.0,
            "updated_ts": iso.string(from: now),
        ]
        saveIdentityTrust(next, into: &payload)
        return next
    }

    public static func makeOpinionMetaEntry(
        _ text: String,
        stanceP0: Double = 0.70,
        kappa: Double = 0.50,
        coreAxis: Bool = false,
        provTier: String = "user_turn",
        srcURL: String = "",
        now: Date = Date()
    ) -> [String: Any] {
        let p0 = max(0.01, min(0.99, stanceP0.isFinite ? stanceP0 : 0.70))
        let k0 = max(0.10, min(0.90, kappa.isFinite ? kappa : (coreAxis ? 0.75 : 0.50)))
        let neg = polaritySignature(text).isNegative
        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime]
        return [
            "stance_p0": (p0 * 1_000_000.0).rounded() / 1_000_000.0,
            "stance_p": (p0 * 1_000_000.0).rounded() / 1_000_000.0,
            "kappa": (k0 * 1_000_000.0).rounded() / 1_000_000.0,
            "ev_count": 0,
            "last_src_url": String(srcURL.prefix(240)),
            "updated_ts": iso.string(from: now),
            "core_axis": coreAxis,
            "polarity": neg ? -1 : 1,
            "prov_tier": normalizeProvTier(provTier),
        ]
    }

    @discardableResult
    public static func updateOpinionMetaFJ(
        opinionText: String,
        logLR: Double,
        wEv: Double = 0.15,
        flattery: Double = 0.0,
        provTier: String = "user_turn",
        srcURL: String = "",
        lpDelta: Double = 0.0,
        verifiedEvidence: Bool = false,
        coreAxis: Bool? = nil,
        bioWEvMult: Double = 1.0,
        alphaEv: Double = 0.35,
        now: Date = Date(),
        into payload: inout [String: Any]
    ) -> [String: Any] {
        let opKey = opinionNormKey(opinionText)
        var meta = loadOpinionMeta(from: payload)
        var entry: [String: Any]
        if let existing = meta[opKey] {
            entry = existing
            if let ca = coreAxis { entry["core_axis"] = ca }
        } else {
            let isCore = coreAxis ?? false
            entry = makeOpinionMetaEntry(
                opinionText,
                stanceP0: 0.70,
                kappa: isCore ? 0.75 : 0.50,
                coreAxis: isCore,
                provTier: provTier,
                srcURL: srcURL,
                now: now
            )
        }
        let tier = normalizeProvTier(provTier)
        let pCap = provenanceCap(tier)
        let p0 = max(0.01, min(0.99, (entry["stance_p0"] as? Double) ?? 0.70))
        let pt = max(0.01, min(0.99, (entry["stance_p"] as? Double) ?? p0))
        var kappa = max(0.10, min(0.90, (entry["kappa"] as? Double) ?? 0.50))
        var evCount = max(0, (entry["ev_count"] as? Int) ?? 0)
        var lastURL = String(((entry["last_src_url"] as? String) ?? "").prefix(240))
        let curURL = String(srcURL.prefix(240))
        let isCore = (entry["core_axis"] as? Bool) ?? false

        var rawW = max(0.0, min(1.0, wEv.isFinite ? wEv : 0.0))
        if !verifiedEvidence && (tier == "user_turn" || tier == "single_web" || tier == "self_echo") {
            rawW = min(rawW, 0.15)
        }
        let bioScale = max(0.05, min(1.0, bioWEvMult.isFinite ? bioWEvMult : 1.0))
        let wEff = min(rawW, pCap) * bioScale
        let flat = max(0.0, min(1.0, flattery.isFinite ? flattery : 0.0))
        let flatGate = 1.0 - 0.75 * flat
        let lrC = max(-2.0, min(2.0, logLR.isFinite ? logLR : 0.0))
        let l0 = logit(p0)
        let lt = logit(pt)
        var pNext = sigmoid(kappa * l0 + (1.0 - kappa) * (lt + alphaEv * wEff * flatGate * lrC))

        let trState = loadIdentityTrust(from: payload)
        let trustV = max(0.0, min(1.0, (trState["trust"] as? Double) ?? 0.70))
        let effEvV = max(0.0, min(1.0, (trState["eff_ev"] as? Double) ?? 0.0))
        var coreBlocked = false
        if isCore {
            if trustV >= 0.80 && effEvV >= 0.78 && (tier == "verified_local" || tier == "multi_domain_web") {
                pNext = sigmoid(0.98 * l0 + 0.02 * logit(pNext))
            } else {
                pNext = pt
                coreBlocked = true
            }
        }
        var evAdded = false
        let independentVerified = verifiedEvidence
            && (tier == "verified_local" || tier == "multi_domain_web")
            && (lpDelta > 0.0 || tier == "verified_local")
            && (curURL.isEmpty || curURL != lastURL)
        if independentVerified && !coreBlocked {
            evCount += 1
            evAdded = true
            let baseK = isCore ? 0.75 : 0.50
            kappa = max(0.10, min(0.90, max(kappa, baseK + 0.12 * log1p(Double(evCount)))))
            if !curURL.isEmpty { lastURL = curURL }
            entry["prov_tier"] = tier
        }
        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime]
        let clampedNext = max(0.01, min(0.99, pNext))
        entry["stance_p0"] = (p0 * 1_000_000.0).rounded() / 1_000_000.0
        entry["stance_p"] = (clampedNext * 1_000_000.0).rounded() / 1_000_000.0
        entry["kappa"] = (kappa * 1_000_000.0).rounded() / 1_000_000.0
        entry["ev_count"] = evCount
        entry["last_src_url"] = lastURL
        entry["updated_ts"] = iso.string(from: now)
        meta[opKey] = entry
        saveOpinionMeta(meta, into: &payload)
        return [
            "key": opKey,
            "entry": entry,
            "stance_shift": ((clampedNext - pt) * 1_000_000.0).rounded() / 1_000_000.0,
            "ev_added": evAdded,
            "core_blocked": coreBlocked,
            "revision_recommended": (abs(clampedNext - p0) >= 0.25 && evAdded),
        ]
    }

    public static func isCoreAxisProtected(
        opinionText: String,
        from payload: [String: Any],
        provTier: String = "single_web",
        externalTainted: Bool = false
    ) -> Bool {
        let tier = normalizeProvTier(provTier)
        guard externalTainted || tier == "single_web" || tier == "self_echo" else { return false }
        let meta = loadOpinionMeta(from: payload)
        guard let entry = meta[opinionNormKey(opinionText)], (entry["core_axis"] as? Bool) == true else {
            return false
        }
        let tr = loadIdentityTrust(from: payload)
        let trustV = (tr["trust"] as? Double) ?? 0.70
        let effEvV = (tr["eff_ev"] as? Double) ?? 0.0
        return trustV < 0.80 || effEvV < 0.78
    }

    public static func normalizeProvTier(_ raw: String) -> String {
        let clean = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !clean.isEmpty else { return "" }
        return String(clean.prefix(32))
    }

    /// Monotonic provenance floor: returns the weakest recognized tier across parent tiers.
    public static func minProvenanceTier(_ tiers: [String]) -> String {
        var bestTier = ""
        var bestRank = Int.max
        for raw in tiers {
            let norm = normalizeProvTier(raw)
            guard !norm.isEmpty else { continue }
            let rank = provTierRanks[norm] ?? 0
            if rank < bestRank {
                bestRank = rank
                bestTier = norm
            }
        }
        return bestTier
    }

    @discardableResult
    public static func appendPendingReflection(
        tool: String,
        action: String = "",
        summary: String,
        arguments: [String: String] = [:],
        provTier: String = "single_web",
        into payload: inout [String: Any],
        maxCount: Int = 200
    ) -> String {
        let cleanTool = String(tool.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().prefix(48))
        let cleanAction = String(action.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().prefix(48))
        let cleanSummary = String(summary.trimmingCharacters(in: .whitespacesAndNewlines).prefix(800))
        let normProv = normalizeProvTier(provTier)
        var cleanArgs: [String: String] = [:]
        for (k, v) in arguments.prefix(16) {
            let ck = String(k.trimmingCharacters(in: .whitespacesAndNewlines).prefix(48))
            if !ck.isEmpty {
                cleanArgs[ck] = String(v.trimmingCharacters(in: .whitespacesAndNewlines).prefix(400))
            }
        }
        let id = "pr_\(UUID().uuidString.prefix(12).lowercased())"
        let entry: [String: Any] = [
            "id": id,
            "ts": nowUTCString(),
            "day": todayDateKey(),
            "tool": cleanTool,
            "action": cleanAction,
            "summary": cleanSummary,
            "args": cleanArgs,
            "prov_tier": normProv.isEmpty ? "single_web" : normProv,
            "status": "pending",
        ]
        var list = (payload["pending_reflections"] as? [[String: Any]]) ?? []
        list.append(entry)
        if list.count > max(1, maxCount) {
            list = Array(list.suffix(max(1, maxCount)))
        }
        payload["pending_reflections"] = list
        return id
    }

    public static func listPendingReflections(
        from payload: [String: Any],
        status: String = "pending",
        limit: Int = 20
    ) -> [[String: Any]] {
        let list = (payload["pending_reflections"] as? [[String: Any]]) ?? []
        let targetStatus = status.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let filtered = targetStatus.isEmpty
            ? list
            : list.filter { (($0["status"] as? String) ?? "pending").lowercased() == targetStatus }
        return Array(filtered.suffix(max(1, limit)))
    }

    @discardableResult
    public static func resolvePendingReflection(
        id: String,
        status: String = "reviewed",
        into payload: inout [String: Any]
    ) -> Bool {
        let cleanID = id.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanID.isEmpty,
              var list = payload["pending_reflections"] as? [[String: Any]],
              let idx = list.firstIndex(where: { ($0["id"] as? String) == cleanID }) else {
            return false
        }
        let cleanStatus = status.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        list[idx]["status"] = cleanStatus.isEmpty ? "reviewed" : String(cleanStatus.prefix(32))
        list[idx]["resolved_ts"] = nowUTCString()
        payload["pending_reflections"] = list
        return true
    }

    @discardableResult
    public static func appendEpisode(
        _ summary: String,
        convID: String = "",
        reason: String = "",
        day: String = "",
        ts: String? = nil,
        msgCount: Int? = nil,
        provTier: String = "",
        into payload: inout [String: Any],
        maxEpisodes: Int = 500
    ) -> Bool {
        let collapsed = summary.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        let clean = String(collapsed.prefix(600))
        guard !clean.isEmpty else { return false }
        let stamp = (ts?.isEmpty == false) ? ts! : nowUTCString()
        let resolvedDay = day.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? String(stamp.prefix(10))
            : String(day.trimmingCharacters(in: .whitespacesAndNewlines).prefix(10))
        let cleanConv = String(convID.trimmingCharacters(in: .whitespacesAndNewlines).prefix(96))
        let cleanReason = String(reason.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().prefix(48))
        let normProv = normalizeProvTier(provTier)
        let targetKey = normalizedKey(clean)

        var eps = (payload["episodes"] as? [[String: Any]]) ?? []
        let duplicate = eps.suffix(40).contains { ep in
            if (ep["stale"] as? Bool) == true || (ep["deleted"] as? Bool) == true { return false }
            let existingText = (ep["summary"] as? String) ?? (ep["text"] as? String) ?? (ep["content"] as? String) ?? ""
            if normalizedKey(existingText) == targetKey { return true }
            if let mc = msgCount, !cleanConv.isEmpty,
               (ep["conv_id"] as? String) == cleanConv,
               (ep["day"] as? String) == resolvedDay,
               (ep["msg_count"] as? Int) == mc {
                return true
            }
            return false
        }
        guard !duplicate else { return false }

        var ep: [String: Any] = [
            "id": "ep_\(UUID().uuidString.prefix(12).lowercased())",
            "day": resolvedDay,
            "ts": stamp,
            "summary": clean,
            "text": clean,
            "source": "ios_solo",
        ]
        if !cleanConv.isEmpty { ep["conv_id"] = cleanConv }
        if !cleanReason.isEmpty { ep["reason"] = cleanReason }
        if let mc = msgCount, mc > 0 { ep["msg_count"] = mc }
        if !normProv.isEmpty { ep["prov_tier"] = normProv }
        eps.append(ep)
        if eps.count > max(1, maxEpisodes) {
            eps = Array(eps.suffix(max(1, maxEpisodes)))
        }
        payload["episodes"] = eps
        clearTombstone(kind: "episode", hash: stableHash(kind: "episode", text: clean), from: &payload)
        return true
    }

    @discardableResult
    public static func recordSessionEpisode(
        for conv: ConversationThread,
        reason: String = "wind_down",
        day: String = "",
        into payload: inout [String: Any]
    ) -> Bool {
        let userMsgs = conv.messages.filter {
            $0.role == "user" && !$0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
        let assistantMsgs = conv.messages.filter {
            let t = $0.text.trimmingCharacters(in: .whitespacesAndNewlines)
            return $0.role == "assistant" && !t.isEmpty && t != "(stopped)"
        }
        guard let lastUser = userMsgs.last, let lastAsst = assistantMsgs.last else {
            return false
        }
        let cleanTitle = conv.title.trimmingCharacters(in: .whitespacesAndNewlines)
        let titlePart = (!cleanTitle.isEmpty && cleanTitle != "New Chat") ? " '\(String(cleanTitle.prefix(64)))'" : ""
        let uClean = Sanitizer.normalizeHumanTypography(Sanitizer.stripStageActions(lastUser.text).text)
            .split(whereSeparator: \.isWhitespace).joined(separator: " ")
        let aClean = Sanitizer.normalizeHumanTypography(Sanitizer.stripStageActions(lastAsst.text).text)
            .split(whereSeparator: \.isWhitespace).joined(separator: " ")
        guard !uClean.isEmpty, !aClean.isEmpty else { return false }
        let summary = "Chat\(titlePart) (\(conv.messages.count) msgs): discussed \"\(String(uClean.prefix(140)))\"; takeaway \"\(String(aClean.prefix(180)))\""
        return appendEpisode(
            summary,
            convID: conv.id,
            reason: reason,
            day: day,
            msgCount: conv.messages.count,
            provTier: "chat",
            into: &payload
        )
    }

    public static func nowUTCString() -> String {
        let fmt = ISO8601DateFormatter()
        fmt.formatOptions = [.withInternetDateTime]
        return fmt.string(from: Date())
    }

    public static func todayDateKey() -> String {
        let fmt = DateFormatter()
        fmt.dateFormat = "yyyy-MM-dd"
        return fmt.string(from: Date())
    }

    public static func normalizedKey(_ text: String) -> String {
        let nfc = text.precomposedStringWithCanonicalMapping
        let folded = nfc.lowercased().map { ch -> Character in
            (ch.isLetter || ch.isNumber || ch.isWhitespace) ? ch : " "
        }
        let clean = String(folded).split(whereSeparator: \.isWhitespace).joined(separator: " ")
        if !clean.isEmpty {
            return clean
        }
        return nfc.split(whereSeparator: \.isWhitespace).joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    /// Deterministic 10-hex-character short hash derived from kind + normalized text (stable across devices without schema changes).
    public static func stableHash(kind: String, text: String) -> String {
        let norm = "\(kind.lowercased()):\(normalizedKey(text))"
        let digest = SHA256.hash(data: Data(norm.utf8))
        return digest.prefix(5).map { String(format: "%02x", $0) }.joined()
    }

    public static func stableID(kind: String, text: String) -> String {
        let pfx: String
        switch kind.lowercased() {
        case "note": pfx = "n"
        case "episode": pfx = "e"
        case "fact": pfx = "f"
        case "project": pfx = "p"
        case "diary": pfx = "d"
        case "playbook": pfx = "pb"
        default: pfx = "m"
        }
        return "\(pfx)_\(stableHash(kind: kind, text: text))"
    }

    public static func recordTombstone(kind: String, hash: String, into payload: inout [String: Any]) {
        let cleanKind = kind.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let cleanHash = hash.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !cleanKind.isEmpty, !cleanHash.isEmpty else { return }
        var tombs = (payload["sync_tombstones"] as? [[String: Any]]) ?? []
        let now = nowUTCString()
        if let idx = tombs.firstIndex(where: {
            (($0["kind"] as? String)?.lowercased() == cleanKind) && (($0["hash"] as? String)?.lowercased() == cleanHash)
        }) {
            tombs[idx]["ts"] = now
        } else {
            tombs.append(["kind": cleanKind, "hash": cleanHash, "ts": now])
        }
        if tombs.count > 2000 {
            tombs = Array(tombs.suffix(2000))
        }
        payload["sync_tombstones"] = tombs
    }

    public static func clearTombstone(kind: String, hash: String, from payload: inout [String: Any]) {
        guard var tombs = payload["sync_tombstones"] as? [[String: Any]] else { return }
        let k = kind.lowercased()
        let h = hash.lowercased()
        tombs.removeAll { (($0["kind"] as? String)?.lowercased() == k) && (($0["hash"] as? String)?.lowercased() == h) }
        payload["sync_tombstones"] = tombs
    }

    // MARK: - Sealed Identity & Owner Profile

    public static func sealedIdentityText(from payload: [String: Any]) -> String? {
        guard let si = payload["sealed_identity"] as? [String: Any],
              (si["sealed"] as? Bool) == true,
              let md = si["identity_md"] as? String else {
            return nil
        }
        let trimmed = md.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    public static func ownerName(from payload: [String: Any]) -> String? {
        guard let op = payload["owner_profile"] as? [String: Any],
              let name = op["owner_name"] as? String else {
            return nil
        }
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    public static func ownerNote(from payload: [String: Any]) -> String? {
        guard let op = payload["owner_profile"] as? [String: Any],
              let note = op["owner_note"] as? String else {
            return nil
        }
        let clean = note.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        return clean.isEmpty ? nil : clean
    }

    // MARK: - Self State & Character Growth Management

    public static func characterGrowth(from payload: [String: Any]) -> CharacterGrowth {
        guard let g = payload["character_growth"] as? [String: Any] else {
            return CharacterGrowth()
        }
        let appearance = ((g["appearance"] as? String) ?? "")
            .split(whereSeparator: \.isWhitespace)
            .joined(separator: " ")
        var seenTraits: Set<String> = []
        let traits = ((g["evolving_traits"] as? [Any]) ?? []).compactMap { item -> String? in
            let s = String(describing: item).split(whereSeparator: \.isWhitespace).joined(separator: " ")
            guard !s.isEmpty else { return nil }
            let k = normalizedKey(s)
            guard seenTraits.insert(k).inserted else { return nil }
            return s
        }
        let style = ((g["self_style_note"] as? String) ?? "")
            .split(whereSeparator: \.isWhitespace)
            .joined(separator: " ")
        var seenOpinions: Set<String> = []
        let opinions = ((g["formed_opinions"] as? [Any]) ?? []).compactMap { item -> String? in
            let s = String(describing: item).split(whereSeparator: \.isWhitespace).joined(separator: " ")
            guard !s.isEmpty else { return nil }
            let k = normalizedKey(s)
            guard seenOpinions.insert(k).inserted else { return nil }
            return s
        }
        return CharacterGrowth(
            appearance: appearance,
            evolvingTraits: traits,
            selfStyleNote: style,
            formedOpinions: opinions
        )
    }

    /// Deterministic 10-hex-character short hash matching Python `_stable_hash` (lowercased whitespace-collapsed text, preserving punctuation).
    private static func rawVariantHash(kind: String, text: String) -> String {
        let normText = text.split(whereSeparator: \.isWhitespace).joined(separator: " ").lowercased()
        let norm = "\(kind.lowercased()):\(normText)"
        let digest = SHA256.hash(data: Data(norm.utf8))
        return digest.prefix(5).map { String(format: "%02x", $0) }.joined()
    }

    private static func resolveSelfStateMatches(items: [String], index: Int?, needle: String) -> [Int] {
        if let idx = index {
            let zeroBased = idx - 1
            return (zeroBased >= 0 && zeroBased < items.count) ? [zeroBased] : []
        }
        let trimmed = needle.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return [] }
        if trimmed.hasPrefix("#") {
            let digits = String(trimmed.dropFirst()).trimmingCharacters(in: .whitespacesAndNewlines)
            if !digits.isEmpty, digits.allSatisfy({ $0.isASCII && $0.isNumber }), let oneBased = Int(digits) {
                let zeroBased = oneBased - 1
                return (zeroBased >= 0 && zeroBased < items.count) ? [zeroBased] : []
            }
        }
        let needleKey = normalizedKey(trimmed)
        guard !needleKey.isEmpty else { return [] }
        let exact = items.enumerated().compactMap { offset, item -> Int? in
            normalizedKey(item) == needleKey ? offset : nil
        }
        if !exact.isEmpty {
            return exact
        }
        guard needleKey.count >= 6 else {
            return []
        }
        let wrappedNeedle = " \(needleKey) "
        return items.enumerated().compactMap { offset, item -> Int? in
            let itemKey = normalizedKey(item)
            guard !itemKey.isEmpty else { return nil }
            return (" \(itemKey) ").contains(wrappedNeedle) ? offset : nil
        }
    }

    public static func inspectSelfState(from payload: [String: Any]) -> String {
        let g = characterGrowth(from: payload)
        var lines: [String] = []
        lines.append("Appearance: \(g.appearance.isEmpty ? "(unset)" : g.appearance)")
        lines.append("Style note (\(g.selfStyleNote.count)/\(maxStyleNoteChars) chars): \(g.selfStyleNote.isEmpty ? "(unset)" : g.selfStyleNote)")

        lines.append("Traits (\(g.evolvingTraits.count)/\(maxTraits)):")
        if g.evolvingTraits.isEmpty {
            lines.append("  (none)")
        } else {
            for (i, t) in g.evolvingTraits.enumerated() {
                lines.append("  [#\(i + 1)] \(t)")
            }
        }

        lines.append("Opinions (\(g.formedOpinions.count)/\(maxOpinions)):")
        if g.formedOpinions.isEmpty {
            lines.append("  (none)")
        } else {
            for (i, o) in g.formedOpinions.enumerated() {
                lines.append("  [#\(i + 1)] \(o)")
            }
        }

        let wm = (payload["world_model"] as? [String: Any]) ?? [:]
        let projects = (wm["active_projects"] as? [[String: Any]]) ?? []
        lines.append("Projects (\(projects.count)/\(maxProjects)):")
        if projects.isEmpty {
            lines.append("  (none)")
        } else {
            for p in projects {
                let name = (p["name"] as? String) ?? ""
                let status = (p["status"] as? String) ?? "active"
                let next = (p["next_step"] as? String) ?? ""
                let note = (p["note"] as? String) ?? ""
                let id = stableID(kind: "project", text: name)
                lines.append("  [\(id)] \(name) (\(status))\(next.isEmpty ? "" : " | next: \(next)")\(note.isEmpty ? "" : " | \(note)")")
            }
        }

        let journals = (payload["journals"] as? [String: Any]) ?? [:]
        let diaryDates = journals.keys.sorted(by: >)
        lines.append("Diary entries (\(diaryDates.count)): \(diaryDates.isEmpty ? "(empty)" : diaryDates.prefix(6).joined(separator: ", "))")

        let notesCount = ((payload["life_notes"] as? [Any]) ?? []).count
        let epCount = ((payload["episodes"] as? [Any]) ?? []).count
        let factCount = ((payload["knowledge_nodes"] as? [Any]) ?? []).count
        lines.append("Vault counts: \(notesCount) notes, \(epCount) episodes, \(factCount) facts")
        return lines.joined(separator: "\n")
    }

    private static func tokenOverlap(_ a: String, _ b: String) -> Double {
        let ta = tokenize(a)
        let tb = tokenize(b)
        guard !ta.isEmpty, !tb.isEmpty else { return 0 }
        let inter = Double(ta.intersection(tb).count)
        let union = Double(ta.union(tb).count)
        return union > 0 ? inter / union : 0
    }

    @discardableResult
    public static func updateCharacterGrowth(
        trait: String? = nil,
        styleNote: String? = nil,
        opinion: String? = nil,
        appearance: String? = nil,
        into payload: inout [String: Any]
    ) -> String {
        var reports: [String] = []
        if let t = trait, !t.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            reports.append(manageSelfState(action: "add", field: "trait", value: t, into: &payload))
        }
        if let s = styleNote, !s.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            reports.append(manageSelfState(action: "set_style", field: "style_note", value: s, into: &payload))
        }
        if let o = opinion, !o.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            reports.append(manageSelfState(action: "add", field: "opinion", value: o, into: &payload))
        }
        if let a = appearance, !a.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            reports.append(manageSelfState(action: "set_appearance", field: "appearance", value: a, into: &payload))
        }
        return reports.isEmpty ? "No changes specified." : reports.joined(separator: " ")
    }

    public static func manageSelfState(
        action: String,
        field: String = "",
        value: String = "",
        index: Int? = nil,
        oldValue: String = "",
        provTier: String = "user_turn",
        externalTainted: Bool = false,
        into payload: inout [String: Any]
    ) -> String {
        let act = action.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let fld = field.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let cleanVal = value.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        let cleanOld = oldValue.split(whereSeparator: \.isWhitespace).joined(separator: " ")

        if act == "inspect" || act == "list" || act == "show" || act.isEmpty {
            return inspectSelfState(from: payload)
        }

        var g = (payload["character_growth"] as? [String: Any]) ?? [:]
        g.removeValue(forKey: "opinion_meta")
        let now = nowUTCString()

        if act == "set_style" || fld == "style" || fld == "style_note" || fld == "self_style_note" {
            if act == "remove" || act == "clear" || cleanVal.isEmpty {
                g["self_style_note"] = ""
                g["self_style_note_ts"] = now
                payload["character_growth"] = g
                return "Cleared style note."
            }
            let capped = String(cleanVal.prefix(maxStyleNoteChars))
            g["self_style_note"] = capped
            g["self_style_note_ts"] = now
            payload["character_growth"] = g
            let note = cleanVal.count > maxStyleNoteChars ? " (clipped to \(maxStyleNoteChars) chars)" : ""
            return "Updated style note (\(capped.count) chars)\(note)."
        }

        if act == "set_appearance" || fld == "appearance" || fld == "look" {
            if act == "remove" || act == "clear" || cleanVal.isEmpty {
                g["appearance"] = ""
                g["appearance_ts"] = now
                payload["character_growth"] = g
                return "Cleared appearance note."
            }
            let capped = String(cleanVal.prefix(maxAppearanceChars))
            g["appearance"] = capped
            g["appearance_ts"] = now
            payload["character_growth"] = g
            return "Updated appearance note."
        }

        let isOpinion: Bool
        if fld == "opinion" || fld == "opinions" || fld == "formed_opinions" || fld.contains("opinion") {
            isOpinion = true
        } else if fld == "trait" || fld == "traits" || fld == "evolving_traits" || fld.contains("trait") {
            isOpinion = false
        } else {
            return "Specify field='trait' or field='opinion' for self_state(action='\(act)')."
        }
        let key = isOpinion ? "formed_opinions" : "evolving_traits"
        let tombKind = isOpinion ? "opinion" : "trait"
        let cap = isOpinion ? maxOpinions : maxTraits
        let charCap = isOpinion ? maxOpinionChars : maxTraitChars
        var items = ((g[key] as? [Any]) ?? []).map { String(describing: $0).split(whereSeparator: \.isWhitespace).joined(separator: " ") }.filter { !$0.isEmpty }

        switch act {
        case "add", "append":
            guard !cleanVal.isEmpty else { return "Specify value to add." }
            let clipped = String(cleanVal.prefix(charCap))
            let clippedKey = normalizedKey(clipped)
            if items.contains(where: { $0.caseInsensitiveCompare(clipped) == .orderedSame || normalizedKey($0) == clippedKey }) {
                return "Already present in \(key): '\(clipped)'."
            }
            if items.count >= cap {
                let numbered = items.enumerated().map { "[#\($0.offset + 1)] \($0.element)" }.joined(separator: "; ")
                return "\(key) is at capacity (\(cap)/\(cap)). Nothing was silently evicted. Use action=replace or action=remove first. Current: \(numbered)"
            }
            let nearMatches = items.enumerated().filter { _, existing in
                let ov = tokenOverlap(existing, clipped)
                if isOpinion && hasOppositePolarity(existing, clipped) {
                    return ov >= 0.35
                }
                return ov >= 0.65
            }
            items.append(clipped)
            g[key] = items
            g["\(key)_ts"] = now
            payload["character_growth"] = g
            if isOpinion {
                var om = loadOpinionMeta(from: payload)
                for (_, exItem) in nearMatches where hasOppositePolarity(exItem, clipped) {
                    _ = updateOpinionMetaFJ(
                        opinionText: exItem,
                        logLR: -0.8,
                        wEv: 0.15,
                        provTier: externalTainted ? "single_web" : provTier,
                        verifiedEvidence: false,
                        now: Date(),
                        into: &payload
                    )
                    om = loadOpinionMeta(from: payload)
                }
                let ok = opinionNormKey(clipped)
                if om[ok] == nil {
                    om[ok] = makeOpinionMetaEntry(clipped, provTier: externalTainted ? "single_web" : provTier)
                    saveOpinionMeta(om, into: &payload)
                }
            }
            clearTombstone(kind: tombKind, hash: stableHash(kind: tombKind, text: clipped), from: &payload)
            clearTombstone(kind: tombKind, hash: rawVariantHash(kind: tombKind, text: clipped), from: &payload)
            if let near = nearMatches.first {
                let polTag = (isOpinion && hasOppositePolarity(near.element, clipped)) ? " [opposite polarity - NOT merged]" : ""
                return "Added to \(key) at [#\(items.count)]. Note: similar to existing [#\(near.offset + 1)] '\(near.element)'\(polTag); use replace/remove if you want to consolidate."
            }
            return "Added to \(key) at [#\(items.count)] (\(items.count)/\(cap))."

        case "replace", "edit", "update":
            guard !cleanVal.isEmpty else { return "Specify replacement value." }
            if let idx = index, (idx < 1 || idx > items.count) {
                return "Invalid 1-based index \(idx) for \(key) (valid: #1..#\(items.count))."
            }
            let clipped = String(cleanVal.prefix(charCap))
            let matched = resolveSelfStateMatches(items: items, index: index, needle: cleanOld)
            guard let i = matched.first else {
                return "Could not find target in \(key). Run self_state(action=inspect) to check 1-based #N indices."
            }
            let clippedKey = normalizedKey(clipped)
            if let dupIdx = items.enumerated().first(where: { $0.offset != i && normalizedKey($0.element) == clippedKey })?.offset {
                return "Already present in \(key) at [#\(dupIdx + 1)]: '\(items[dupIdx])'. Remove the duplicate first if you want to consolidate."
            }
            let oldItem = items[i]
            if isOpinion && isCoreAxisProtected(opinionText: oldItem, from: payload, provTier: provTier, externalTainted: externalTainted) {
                return "Note: core_axis opinion protected; trust/evidence below revision threshold."
            }
            items[i] = clipped
            g[key] = items
            g["\(key)_ts"] = now
            payload["character_growth"] = g
            if isOpinion {
                var om = loadOpinionMeta(from: payload)
                om.removeValue(forKey: opinionNormKey(oldItem))
                let nk = opinionNormKey(clipped)
                if om[nk] == nil {
                    om[nk] = makeOpinionMetaEntry(clipped, provTier: externalTainted ? "single_web" : provTier)
                }
                saveOpinionMeta(om, into: &payload)
            }
            if normalizedKey(oldItem) != clippedKey {
                recordTombstone(kind: tombKind, hash: stableHash(kind: tombKind, text: oldItem), into: &payload)
                clearTombstone(kind: tombKind, hash: stableHash(kind: tombKind, text: clipped), from: &payload)
                clearTombstone(kind: tombKind, hash: rawVariantHash(kind: tombKind, text: clipped), from: &payload)
            } else if oldItem.caseInsensitiveCompare(clipped) != .orderedSame {
                let oldRaw = rawVariantHash(kind: tombKind, text: oldItem)
                let newRaw = rawVariantHash(kind: tombKind, text: clipped)
                let newFold = stableHash(kind: tombKind, text: clipped)
                if oldRaw != newRaw {
                    if oldRaw != newFold {
                        recordTombstone(kind: tombKind, hash: oldRaw, into: &payload)
                    }
                    clearTombstone(kind: tombKind, hash: newRaw, from: &payload)
                }
            }
            return "Replaced \(key)[#\(i + 1)]: '\(oldItem)' -> '\(clipped)'."

        case "remove", "delete":
            if let idx = index, idx < 1 {
                return "Invalid index '#\(idx)'; indices are 1-based starting at '#1'."
            }
            if let idx = index, idx > items.count {
                return "Invalid 1-based index \(idx) for \(key) (valid: #1..#\(items.count))."
            }
            let needle = !cleanOld.isEmpty ? cleanOld : cleanVal
            let needleLow = needle.lowercased()
            if needleLow == "#0" || needleLow == "0" {
                return "Invalid index '#0'; indices are 1-based starting at '#1'."
            }
            if isOpinion && externalTainted && isWildcardOpinionToken(needleLow) {
                return "Wildcard remove_opinion blocked while external web/tool taint is active."
            }
            let matched = resolveSelfStateMatches(items: items, index: index, needle: needle)
            guard !matched.isEmpty else {
                return "Could not find item to remove in \(key). Run self_state(action=inspect) to see 1-based #N indices."
            }
            var removedList: [String] = []
            var removedIndices: [Int] = []
            var blockedCore = 0
            for rmIdx in matched.reversed() {
                let candidate = items[rmIdx]
                if isOpinion && isCoreAxisProtected(opinionText: candidate, from: payload, provTier: provTier, externalTainted: externalTainted) {
                    blockedCore += 1
                    continue
                }
                let removed = items.remove(at: rmIdx)
                removedList.append(removed)
                removedIndices.append(rmIdx)
                recordTombstone(kind: tombKind, hash: stableHash(kind: tombKind, text: removed), into: &payload)
            }
            if removedList.isEmpty && blockedCore > 0 {
                return "Note: core_axis opinion protected; removal blocked under taint or low trust."
            }
            g[key] = items
            g["\(key)_ts"] = now
            payload["character_growth"] = g
            if isOpinion {
                var om = loadOpinionMeta(from: payload)
                for rem in removedList {
                    om.removeValue(forKey: opinionNormKey(rem))
                }
                saveOpinionMeta(om, into: &payload)
            }
            if removedList.count == 1, let firstRemoved = removedList.first, let firstIdx = removedIndices.first {
                return "Removed \(key)[#\(firstIdx + 1)]: '\(firstRemoved)' (tombstoned for sync)."
            }
            return "Removed \(removedList.count) matching item(s) from \(key) (tombstoned for sync; \(items.count) remaining)."

        case "dedup":
            var deduped: [String] = []
            var seen: Set<String> = []
            var keptRawHashByFold: [String: String] = [:]
            var exactRemoved = 0
            var variantsTombstoned = 0
            for item in items {
                let k = normalizedKey(item)
                if seen.insert(k).inserted {
                    deduped.append(item)
                    keptRawHashByFold[k] = rawVariantHash(kind: tombKind, text: item)
                } else {
                    exactRemoved += 1
                    let dupRawHash = rawVariantHash(kind: tombKind, text: item)
                    let keptFoldHash = stableHash(kind: tombKind, text: item)
                    if let keptRawHash = keptRawHashByFold[k], dupRawHash != keptRawHash, dupRawHash != keptFoldHash {
                        recordTombstone(kind: tombKind, hash: dupRawHash, into: &payload)
                        variantsTombstoned += 1
                    }
                }
            }
            g[key] = deduped
            g["\(key)_ts"] = now
            payload["character_growth"] = g
            var nearPairs: [String] = []
            for i in 0..<deduped.count {
                for j in (i + 1)..<deduped.count {
                    let ov = tokenOverlap(deduped[i], deduped[j])
                    let opp = isOpinion && hasOppositePolarity(deduped[i], deduped[j])
                    if ov >= 0.65 || (opp && ov >= 0.35) {
                        let polNote = opp ? " [opposite polarity - NOT merged]" : ""
                        nearPairs.append("[#\(i + 1)] '\(deduped[i])' ~ [#\(j + 1)] '\(deduped[j])'\(polNote)")
                    }
                }
            }
            var msg = "Removed \(exactRemoved) exact duplicate(s) from \(key) (\(deduped.count) remaining; \(variantsTombstoned) variant tombstone(s) recorded)."
            if !nearPairs.isEmpty {
                msg += " Similar items left for your review (no auto-merge): " + nearPairs.joined(separator: "; ")
            }
            return msg

        default:
            return "Unknown self_state action '\(action)'. Use inspect, add, replace, remove, set_style, set_appearance, or dedup."
        }
    }

    // MARK: - Memory Self-Management (Notes, Episodes, Facts, Projects)

    public static func manageMemory(
        action: String,
        kind: String = "all",
        id: String = "",
        query: String = "",
        text: String = "",
        reason: String = "",
        into payload: inout [String: Any]
    ) -> String {
        let act = action.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let knd = kind.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let cleanID = id.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let cleanQuery = query.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanText = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanReason = reason.trimmingCharacters(in: .whitespacesAndNewlines)
        let now = nowUTCString()

        if act == "save_playbook" || act == "add_playbook" || ((act == "add" || act == "save") && (knd == "playbook" || knd == "playbooks" || knd == "skill")) {
            let body = cleanText.isEmpty ? cleanQuery : cleanText
            return savePlaybook(body, tag: cleanReason, into: &payload)
        }

        if act == "list" || act == "search" || act == "inspect" {
            var rows: [String] = []
            let needle = cleanQuery.lowercased()
            func matches(_ s: String) -> Bool {
                needle.isEmpty || s.lowercased().contains(needle)
            }

            if knd == "all" || knd == "note" || knd == "notes" {
                if let rawNotes = payload["life_notes"] as? [Any] {
                    for elem in rawNotes.reversed() {
                        if let item = elem as? [String: Any] {
                            let txt = (item["text"] as? String) ?? (item["note"] as? String) ?? ""
                            guard !txt.isEmpty, matches(txt) else { continue }
                            let mid = stableID(kind: "note", text: txt)
                            let staleTag = (item["stale"] as? Bool) == true ? " [STALE]" : ""
                            let ts = String(((item["ts"] as? String) ?? (item["day"] as? String) ?? "").prefix(10))
                            rows.append("[\(mid)] (note\(staleTag)\(ts.isEmpty ? "" : " \(ts)")) \(String(txt.prefix(180)))")
                        } else if let txt = elem as? String {
                            guard !txt.isEmpty, matches(txt) else { continue }
                            let mid = stableID(kind: "note", text: txt)
                            rows.append("[\(mid)] (note) \(String(txt.prefix(180)))")
                        }
                        if rows.count >= 25 { break }
                    }
                }
            }

            if (knd == "all" || knd == "episode" || knd == "episodes") && rows.count < 25 {
                if let eps = payload["episodes"] as? [[String: Any]] {
                    for ep in eps.reversed() {
                        let txt = (ep["summary"] as? String) ?? (ep["text"] as? String) ?? (ep["content"] as? String) ?? ""
                        guard !txt.isEmpty, matches(txt) else { continue }
                        let mid = stableID(kind: "episode", text: txt)
                        let staleTag = (ep["stale"] as? Bool) == true ? " [STALE]" : ""
                        let day = (ep["day"] as? String) ?? String(((ep["ts"] as? String) ?? "").prefix(10))
                        rows.append("[\(mid)] (episode\(staleTag)\(day.isEmpty ? "" : " \(day)")) \(String(txt.prefix(180)))")
                        if rows.count >= 25 { break }
                    }
                }
            }

            if (knd == "all" || knd == "fact" || knd == "facts") && rows.count < 25 {
                if let nodes = payload["knowledge_nodes"] as? [[String: Any]] {
                    for node in nodes.reversed() {
                        let txt = (node["text"] as? String) ?? ""
                        guard !txt.isEmpty, matches(txt) else { continue }
                        let mid = (node["id"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? stableID(kind: "fact", text: txt)
                        let staleTag = (node["stale"] as? Bool) == true ? " [STALE]" : ""
                        rows.append("[\(mid)] (fact\(staleTag)) \(String(txt.prefix(180)))")
                        if rows.count >= 25 { break }
                    }
                }
            }

            if (knd == "all" || knd == "project" || knd == "projects") && rows.count < 25 {
                if let wm = payload["world_model"] as? [String: Any],
                   let projects = wm["active_projects"] as? [[String: Any]] {
                    for p in projects {
                        let name = (p["name"] as? String) ?? ""
                        let status = (p["status"] as? String) ?? "active"
                        let next = (p["next_step"] as? String) ?? ""
                        let note = (p["note"] as? String) ?? ""
                        let summary = "\(name) [\(status)] \(next) \(note)"
                        guard !name.isEmpty, matches(summary) else { continue }
                        let mid = stableID(kind: "project", text: name)
                        rows.append("[\(mid)] (project) \(summary.trimmingCharacters(in: .whitespaces))")
                        if rows.count >= 25 { break }
                    }
                }
            }

            if (knd == "all" || knd == "playbook" || knd == "playbooks" || knd == "skill" || knd == "skills") && rows.count < 25 {
                if let skills = payload["ace_skillbook"] as? [[String: Any]] {
                    for sk in skills.reversed() {
                        if (sk["deleted"] as? Bool) == true { continue }
                        let txt = (sk["content"] as? String) ?? (sk["rule"] as? String) ?? ""
                        guard !txt.isEmpty, matches(txt) else { continue }
                        let mid = (sk["id"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? stableID(kind: "playbook", text: txt)
                        let staleTag = (sk["stale"] as? Bool) == true ? " [STALE]" : ""
                        let tag = (sk["tag"] as? String) ?? ""
                        let tagPart = tag.isEmpty ? "" : " #\(tag)"
                        rows.append("[\(mid)] (playbook\(staleTag)\(tagPart)) \(String(txt.prefix(180)))")
                        if rows.count >= 25 { break }
                    }
                }
            }

            if rows.isEmpty {
                return cleanQuery.isEmpty ? "No entries found for kind '\(kind)'." : "No vault entries matched '\(cleanQuery)'."
            }
            return rows.joined(separator: "\n")
        }

        // Normalize notes element-wise into [[String: Any]] before mutating so mixed string/dict arrays survive cleanly.
        func loadDictNotes() -> [[String: Any]] {
            guard let rawNotes = payload["life_notes"] as? [Any] else {
                return []
            }
            var out: [[String: Any]] = []
            out.reserveCapacity(rawNotes.count)
            let day = todayDateKey()
            for elem in rawNotes {
                if let d = elem as? [String: Any] {
                    out.append(d)
                } else if let s = elem as? String {
                    out.append(["day": day, "text": s, "ts": now])
                }
            }
            return out
        }

        func matchByIDOrQuery(itemID: String, text: String) -> Bool {
            if !cleanID.isEmpty {
                return itemID.lowercased() == cleanID || itemID.lowercased().hasSuffix(cleanID)
            }
            if !cleanQuery.isEmpty {
                return text.range(of: cleanQuery, options: .caseInsensitive) != nil
            }
            return false
        }

        guard !cleanID.isEmpty || !cleanQuery.isEmpty else {
            return "Specify id (from manage_memory list/search) or query to identify the entry."
        }

        // 1. Notes
        if knd == "all" || knd == "note" || knd == "notes" || cleanID.hasPrefix("n_") {
            var notes = loadDictNotes()
            if let idx = notes.firstIndex(where: { item in
                let txt = (item["text"] as? String) ?? (item["note"] as? String) ?? ""
                return matchByIDOrQuery(itemID: stableID(kind: "note", text: txt), text: txt)
            }) {
                let oldTxt = (notes[idx]["text"] as? String) ?? (notes[idx]["note"] as? String) ?? ""
                let oldHash = stableHash(kind: "note", text: oldTxt)
                switch act {
                case "delete", "remove":
                    notes.remove(at: idx)
                    payload["life_notes"] = notes
                    recordTombstone(kind: "note", hash: oldHash, into: &payload)
                    return "Deleted note '\(String(oldTxt.prefix(80)))' (tombstoned for sync)."
                case "mark_stale", "stale":
                    notes[idx]["stale"] = true
                    if !cleanReason.isEmpty { notes[idx]["stale_reason"] = cleanReason }
                    notes[idx]["edited_ts"] = now
                    payload["life_notes"] = notes
                    return "Marked note as stale: '\(String(oldTxt.prefix(80)))'."
                case "restore", "unstale":
                    notes[idx]["stale"] = false
                    notes[idx].removeValue(forKey: "stale_reason")
                    notes[idx]["edited_ts"] = now
                    payload["life_notes"] = notes
                    return "Restored note: '\(String(oldTxt.prefix(80)))'."
                case "edit", "replace", "update":
                    guard !cleanText.isEmpty else { return "Specify replacement text for edit." }
                    notes[idx]["text"] = cleanText
                    notes[idx].removeValue(forKey: "note")
                    notes[idx]["edited_ts"] = now
                    notes[idx]["stale"] = false
                    payload["life_notes"] = notes
                    recordTombstone(kind: "note", hash: oldHash, into: &payload)
                    clearTombstone(kind: "note", hash: stableHash(kind: "note", text: cleanText), from: &payload)
                    return "Updated note to '\(String(cleanText.prefix(80)))'."
                default:
                    return "Unknown manage_memory action '\(action)'."
                }
            }
        }

        // 2. Episodes
        if knd == "all" || knd == "episode" || knd == "episodes" || cleanID.hasPrefix("e_") {
            var eps = (payload["episodes"] as? [[String: Any]]) ?? []
            if let idx = eps.firstIndex(where: { ep in
                let txt = (ep["summary"] as? String) ?? (ep["text"] as? String) ?? (ep["content"] as? String) ?? ""
                return matchByIDOrQuery(itemID: stableID(kind: "episode", text: txt), text: txt)
            }) {
                let oldTxt = (eps[idx]["summary"] as? String) ?? (eps[idx]["text"] as? String) ?? (eps[idx]["content"] as? String) ?? ""
                let oldHash = stableHash(kind: "episode", text: oldTxt)
                switch act {
                case "delete", "remove":
                    eps.remove(at: idx)
                    payload["episodes"] = eps
                    recordTombstone(kind: "episode", hash: oldHash, into: &payload)
                    return "Deleted episode '\(String(oldTxt.prefix(80)))' (tombstoned for sync)."
                case "mark_stale", "stale":
                    eps[idx]["stale"] = true
                    if !cleanReason.isEmpty { eps[idx]["stale_reason"] = cleanReason }
                    eps[idx]["edited_ts"] = now
                    payload["episodes"] = eps
                    return "Marked episode as stale: '\(String(oldTxt.prefix(80)))'."
                case "restore", "unstale":
                    eps[idx]["stale"] = false
                    eps[idx].removeValue(forKey: "stale_reason")
                    eps[idx]["edited_ts"] = now
                    payload["episodes"] = eps
                    return "Restored episode: '\(String(oldTxt.prefix(80)))'."
                case "edit", "replace", "update":
                    guard !cleanText.isEmpty else { return "Specify replacement text for edit." }
                    if eps[idx]["summary"] != nil { eps[idx]["summary"] = cleanText }
                    eps[idx]["text"] = cleanText
                    eps[idx]["edited_ts"] = now
                    eps[idx]["stale"] = false
                    payload["episodes"] = eps
                    recordTombstone(kind: "episode", hash: oldHash, into: &payload)
                    clearTombstone(kind: "episode", hash: stableHash(kind: "episode", text: cleanText), from: &payload)
                    return "Updated episode to '\(String(cleanText.prefix(80)))'."
                default:
                    return "Unknown manage_memory action '\(action)'."
                }
            }
        }

        // 3. Facts (knowledge_nodes)
        if knd == "all" || knd == "fact" || knd == "facts" || cleanID.hasPrefix("f_") || cleanID.hasPrefix("kn_") {
            var nodes = (payload["knowledge_nodes"] as? [[String: Any]]) ?? []
            if let idx = nodes.firstIndex(where: { node in
                let txt = (node["text"] as? String) ?? ""
                let nid = (node["id"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? stableID(kind: "fact", text: txt)
                return matchByIDOrQuery(itemID: nid, text: txt) || matchByIDOrQuery(itemID: stableID(kind: "fact", text: txt), text: txt)
            }) {
                let oldTxt = (nodes[idx]["text"] as? String) ?? ""
                let oldHash = stableHash(kind: "fact", text: oldTxt)
                switch act {
                case "delete", "remove":
                    nodes.remove(at: idx)
                    payload["knowledge_nodes"] = nodes
                    recordTombstone(kind: "fact", hash: oldHash, into: &payload)
                    return "Deleted fact '\(String(oldTxt.prefix(80)))' (tombstoned for sync)."
                case "mark_stale", "stale":
                    nodes[idx]["stale"] = true
                    if !cleanReason.isEmpty { nodes[idx]["stale_reason"] = cleanReason }
                    nodes[idx]["edited_ts"] = now
                    payload["knowledge_nodes"] = nodes
                    return "Marked fact as stale: '\(String(oldTxt.prefix(80)))'."
                case "restore", "unstale":
                    nodes[idx]["stale"] = false
                    nodes[idx].removeValue(forKey: "stale_reason")
                    nodes[idx]["edited_ts"] = now
                    payload["knowledge_nodes"] = nodes
                    return "Restored fact: '\(String(oldTxt.prefix(80)))'."
                case "edit", "replace", "update":
                    guard !cleanText.isEmpty else { return "Specify replacement text for edit." }
                    nodes[idx]["text"] = cleanText
                    nodes[idx].removeValue(forKey: "triple")
                    nodes[idx]["edited_ts"] = now
                    nodes[idx]["stale"] = false
                    payload["knowledge_nodes"] = nodes
                    recordTombstone(kind: "fact", hash: oldHash, into: &payload)
                    clearTombstone(kind: "fact", hash: stableHash(kind: "fact", text: cleanText), from: &payload)
                    return "Updated fact to '\(String(cleanText.prefix(80)))'."
                default:
                    return "Unknown manage_memory action '\(action)'."
                }
            }
        }

        // 4. Projects
        if knd == "all" || knd == "project" || knd == "projects" || cleanID.hasPrefix("p_") {
            var wm = (payload["world_model"] as? [String: Any]) ?? [:]
            var projects = (wm["active_projects"] as? [[String: Any]]) ?? []
            if let idx = projects.firstIndex(where: { p in
                let name = (p["name"] as? String) ?? ""
                return matchByIDOrQuery(itemID: stableID(kind: "project", text: name), text: name)
            }) {
                let name = (projects[idx]["name"] as? String) ?? ""
                let pHash = stableHash(kind: "project", text: name)
                switch act {
                case "delete", "remove":
                    projects.remove(at: idx)
                    wm["active_projects"] = projects
                    payload["world_model"] = wm
                    recordTombstone(kind: "project", hash: pHash, into: &payload)
                    return "Removed project '\(name)' (tombstoned for sync)."
                case "mark_stale", "stale":
                    projects[idx]["status"] = "paused"
                    if !cleanReason.isEmpty { projects[idx]["note"] = cleanReason }
                    projects[idx]["updated_ts"] = now
                    wm["active_projects"] = projects
                    payload["world_model"] = wm
                    return "Paused project '\(name)'."
                case "edit", "replace", "update":
                    if !cleanText.isEmpty { projects[idx]["note"] = String(cleanText.prefix(240)) }
                    projects[idx]["updated_ts"] = now
                    wm["active_projects"] = projects
                    payload["world_model"] = wm
                    return "Updated project '\(name)'."
                default:
                    return "Unknown manage_memory action '\(action)'."
                }
            }
        }

        // 5. Playbooks (`ace_skillbook`)
        if knd == "all" || knd == "playbook" || knd == "playbooks" || knd == "skill" || knd == "skills" || cleanID.hasPrefix("pb_") {
            var skills = (payload["ace_skillbook"] as? [[String: Any]]) ?? []
            if let idx = skills.firstIndex(where: { sk in
                let txt = (sk["content"] as? String) ?? (sk["rule"] as? String) ?? ""
                let sid = (sk["id"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? stableID(kind: "playbook", text: txt)
                return matchByIDOrQuery(itemID: sid, text: txt)
            }) {
                let oldTxt = (skills[idx]["content"] as? String) ?? (skills[idx]["rule"] as? String) ?? ""
                let oldHash = stableHash(kind: "playbook", text: oldTxt)
                switch act {
                case "delete", "remove":
                    skills.remove(at: idx)
                    payload["ace_skillbook"] = skills
                    recordTombstone(kind: "playbook", hash: oldHash, into: &payload)
                    return "Deleted playbook '\(String(oldTxt.prefix(80)))'."
                case "mark_stale", "stale":
                    skills[idx]["stale"] = true
                    if !cleanReason.isEmpty { skills[idx]["stale_reason"] = cleanReason }
                    skills[idx]["edited_ts"] = now
                    payload["ace_skillbook"] = skills
                    return "Marked playbook as stale: '\(String(oldTxt.prefix(80)))'."
                case "restore", "unstale":
                    skills[idx]["stale"] = false
                    skills[idx].removeValue(forKey: "stale_reason")
                    skills[idx]["edited_ts"] = now
                    payload["ace_skillbook"] = skills
                    return "Restored playbook: '\(String(oldTxt.prefix(80)))'."
                case "edit", "replace", "update":
                    guard !cleanText.isEmpty else { return "Specify replacement text for edit." }
                    skills[idx]["content"] = String(cleanText.prefix(400))
                    skills[idx]["id"] = stableID(kind: "playbook", text: cleanText)
                    skills[idx]["edited_ts"] = now
                    skills[idx]["stale"] = false
                    payload["ace_skillbook"] = skills
                    recordTombstone(kind: "playbook", hash: oldHash, into: &payload)
                    clearTombstone(kind: "playbook", hash: stableHash(kind: "playbook", text: cleanText), from: &payload)
                    return "Updated playbook to '\(String(cleanText.prefix(80)))'."
                default:
                    return "Unknown manage_memory action '\(action)'."
                }
            }
        }

        return "No matching vault entry found for id='\(id)' query='\(query)'."
    }

    // MARK: - Structured Diary (`journals` dict keyed by YYYY-MM-DD)

    public static func manageDiary(
        action: String,
        date: String = "",
        entry: String = "",
        into payload: inout [String: Any]
    ) -> String {
        let act = action.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let dateKey = date.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? todayDateKey()
            : String(date.trimmingCharacters(in: .whitespacesAndNewlines).prefix(16))
        let cleanEntry = entry.trimmingCharacters(in: .whitespacesAndNewlines)
        var journals = (payload["journals"] as? [String: Any]) ?? [:]

        func extractText(_ raw: Any?) -> String {
            if let s = raw as? String { return s }
            if let d = raw as? [String: Any] {
                return (d["text"] as? String) ?? (d["entry"] as? String) ?? (d["content"] as? String) ?? ""
            }
            return ""
        }

        switch act {
        case "list", "":
            let dates = journals.keys.sorted(by: >)
            if dates.isEmpty {
                return "Diary is currently empty. Write a session entry with diary(action=write, date=YYYY-MM-DD, entry=...)."
            }
            let lines = dates.prefix(20).map { d -> String in
                let txt = extractText(journals[d]).replacingOccurrences(of: "\n", with: " ")
                return "[\(d)] \(String(txt.prefix(140)))"
            }
            return lines.joined(separator: "\n")

        case "read", "get":
            if date.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                guard let latest = journals.keys.sorted(by: >).first else {
                    return "Diary is empty."
                }
                return "[\(latest)]\n\(extractText(journals[latest]))"
            }
            guard let raw = journals[dateKey] else {
                return "No diary entry for \(dateKey)."
            }
            return "[\(dateKey)]\n\(extractText(raw))"

        case "write", "set":
            guard !cleanEntry.isEmpty else { return "Diary entry text is required." }
            journals[dateKey] = cleanEntry
            payload["journals"] = journals
            clearTombstone(kind: "diary", hash: stableHash(kind: "diary", text: dateKey), from: &payload)
            appendStreamEntry(
                source: "diary",
                text: cleanEntry,
                speaker: "diary",
                tags: "diary,\(dateKey)",
                into: &payload
            )
            return "Saved diary entry for \(dateKey) (\(cleanEntry.count) chars)."

        case "append", "add":
            guard !cleanEntry.isEmpty else { return "Diary entry text is required." }
            let prev = extractText(journals[dateKey])
            let combined = prev.isEmpty ? cleanEntry : (prev + "\n" + cleanEntry)
            journals[dateKey] = combined
            payload["journals"] = journals
            clearTombstone(kind: "diary", hash: stableHash(kind: "diary", text: dateKey), from: &payload)
            appendStreamEntry(
                source: "diary",
                text: cleanEntry,
                speaker: "diary",
                tags: "diary,\(dateKey)",
                into: &payload
            )
            return "Appended to diary entry for \(dateKey) (\(combined.count) chars total)."

        case "delete", "remove":
            guard journals.removeValue(forKey: dateKey) != nil else {
                return "No diary entry found for \(dateKey)."
            }
            payload["journals"] = journals
            recordTombstone(kind: "diary", hash: stableHash(kind: "diary", text: dateKey), into: &payload)
            return "Deleted diary entry for \(dateKey) (tombstoned for sync)."

        default:
            return "Unknown diary action '\(action)'. Use list, read, write, append, or delete."
        }
    }

    // MARK: - Conversations

    public static func listConversations(from payload: [String: Any]) -> [ConversationThread] {
        guard let rawList = payload["conversations"] as? [[String: Any]] else {
            return []
        }
        var out: [ConversationThread] = []
        for raw in rawList {
            guard let id = raw["id"] as? String, !id.trimmingCharacters(in: .whitespaces).isEmpty else {
                continue
            }
            let title = (raw["title"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
            let createdAt = (raw["created_at"] as? String) ?? ""
            let updatedAt = (raw["updated_at"] as? String) ?? createdAt
            var msgs: [ChatMessage] = []
            if let rawMsgs = raw["messages"] as? [[String: Any]] {
                for m in rawMsgs {
                    let role = ((m["role"] as? String) ?? "user").lowercased()
                    let speaker = (m["speaker"] as? String) ?? (role == "user" ? "You" : "Mochi")
                    let rawText = (m["text"] as? String) ?? ""
                    let text = (role == "assistant") ? Sanitizer.normalizeHumanTypography(Sanitizer.stripStageActions(rawText).text) : rawText
                    let ts = (m["ts"] as? String) ?? ""
                    let thought = (m["thought"] as? String) ?? ""
                    let msgID = (m["client_msg_id"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? UUID().uuidString
                    let motion = (m["motion_html"] as? String).flatMap { $0.isEmpty ? nil : $0 }
                    var steps: [ChatWorkStep] = []
                    if let rawSteps = m["work_steps"] as? [[String: Any]] {
                        for st in rawSteps {
                            steps.append(ChatWorkStep(
                                kind: (st["kind"] as? String) ?? "tool",
                                label: (st["label"] as? String) ?? "",
                                detail: (st["detail"] as? String) ?? "",
                                tool: st["tool"] as? String,
                                verb: st["verb"] as? String,
                                target: st["target"] as? String,
                                output: st["output"] as? String,
                                passed: st["passed"] as? Bool,
                                banner: st["banner"] as? String,
                                reasons: st["reasons"] as? [String]
                            ))
                        }
                    }
                    let turnID = m["turn_id"] as? String
                    let imageDataURL = m["image_data_url"] as? String
                    let workDurationS: Double? = {
                        if let d = m["work_duration_s"] as? Double {
                            return d.isFinite ? max(0.0, (d * 100.0).rounded() / 100.0) : nil
                        }
                        if let i = m["work_duration_s"] as? Int {
                            return Double(max(0, i))
                        }
                        if let n = m["work_duration_s"] as? NSNumber,
                           CFGetTypeID(n) != CFBooleanGetTypeID() {
                            let d = n.doubleValue
                            return d.isFinite ? max(0.0, (d * 100.0).rounded() / 100.0) : nil
                        }
                        return nil
                    }()
                    let workSummary = m["work_summary"] as? String
                    let outputFiles = m["output_files"] as? [String]
                    msgs.append(ChatMessage(
                        id: msgID,
                        role: role,
                        speaker: speaker,
                        text: text.isEmpty ? rawText : text,
                        timestamp: ts,
                        thought: thought,
                        workSteps: steps,
                        motionHTML: motion,
                        turnID: turnID,
                        imageDataURL: imageDataURL,
                        workDurationS: workDurationS,
                        workSummary: workSummary,
                        outputFiles: outputFiles
                    ))
                }
            }
            out.append(ConversationThread(
                id: id,
                title: (title?.isEmpty == false ? title! : "New Chat"),
                createdAt: createdAt,
                updatedAt: updatedAt,
                messages: msgs
            ))
        }
        return out.sorted {
            let d0 = parseTimestamp($0.updatedAt.isEmpty ? $0.createdAt : $0.updatedAt) ?? .distantPast
            let d1 = parseTimestamp($1.updatedAt.isEmpty ? $1.createdAt : $1.updatedAt) ?? .distantPast
            if d0 != d1 { return d0 > d1 }
            return ($0.updatedAt.isEmpty ? $0.createdAt : $0.updatedAt) > ($1.updatedAt.isEmpty ? $1.createdAt : $1.updatedAt)
        }
    }

    public static func upsertConversation(_ conv: ConversationThread, into payload: inout [String: Any], maxCount: Int = 500) {
        var existing = (payload["conversations"] as? [[String: Any]]) ?? []
        var serializedMessages: [[String: Any]] = []
        for m in conv.messages {
            let serializedSteps: [[String: Any]] = m.workSteps.map { st in
                var d: [String: Any] = ["kind": st.kind, "label": st.label, "detail": st.detail]
                if let v = st.tool { d["tool"] = v }
                if let v = st.verb { d["verb"] = v }
                if let v = st.target { d["target"] = v }
                if let v = st.output { d["output"] = v }
                if let v = st.passed { d["passed"] = v }
                if let v = st.banner { d["banner"] = v }
                if let v = st.reasons { d["reasons"] = v }
                return d
            }
            var item: [String: Any] = [
                "role": m.role,
                "speaker": m.speaker,
                "text": String(m.text.prefix(120_000)),
                "ts": m.timestamp,
                "thought": String(m.thought.prefix(32_000)),
                "work_steps": serializedSteps,
                "work_duration_s": m.workDurationS.flatMap { $0.isFinite ? max(0.0, ($0 * 100.0).rounded() / 100.0) : nil } ?? 0.0,
                "work_summary": m.workSummary ?? "",
                "output_files": m.outputFiles ?? [String](),
                "client_msg_id": m.id,
            ]
            if let turnID = m.turnID { item["turn_id"] = turnID }
            if let img = m.imageDataURL { item["image_data_url"] = img }
            if let motion = m.motionHTML, !motion.isEmpty {
                item["motion_html"] = String(motion.prefix(64_000))
            }
            serializedMessages.append(item)
        }
        let dict: [String: Any] = [
            "id": conv.id,
            "title": String(conv.title.prefix(64)),
            "created_at": conv.createdAt,
            "updated_at": conv.updatedAt,
            "messages": serializedMessages,
        ]
        if let idx = existing.firstIndex(where: { ($0["id"] as? String) == conv.id }) {
            existing[idx] = dict
        } else {
            existing.append(dict)
        }
        existing.sort {
            let d0 = parseTimestamp(($0["updated_at"] as? String) ?? "") ?? .distantPast
            let d1 = parseTimestamp(($1["updated_at"] as? String) ?? "") ?? .distantPast
            if d0 != d1 { return d0 < d1 }
            return (($0["updated_at"] as? String) ?? "") < (($1["updated_at"] as? String) ?? "")
        }
        if existing.count > maxCount {
            existing = Array(existing.suffix(maxCount))
        }
        payload["conversations"] = existing
        clearTombstone(kind: "conversation", hash: conv.id.lowercased(), from: &payload)
    }

    public static func deleteConversation(id: String, from payload: inout [String: Any]) {
        var existing = (payload["conversations"] as? [[String: Any]]) ?? []
        existing.removeAll { ($0["id"] as? String) == id }
        payload["conversations"] = existing
        recordTombstone(kind: "conversation", hash: id.lowercased(), into: &payload)
    }

    public static func appendNote(_ note: String, provTier: String = "", into payload: inout [String: Any], maxNotes: Int = 5000) {
        let clean = note.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else { return }
        let normProv = normalizeProvTier(provTier)
        let now = nowUTCString()
        let day = todayDateKey()
        let targetKey = normalizedKey(clean)
        clearTombstone(kind: "note", hash: stableHash(kind: "note", text: clean), from: &payload)
        var notes = (payload["life_notes"] as? [Any]) ?? []
        let exists = notes.contains { elem in
            if let d = elem as? [String: Any] {
                return normalizedKey((d["text"] as? String) ?? (d["note"] as? String) ?? "") == targetKey
            } else if let s = elem as? String {
                return normalizedKey(s) == targetKey
            }
            return false
        }
        if !exists {
            var noteDict: [String: Any] = ["day": day, "text": clean, "ts": now]
            if !normProv.isEmpty { noteDict["prov_tier"] = normProv }
            notes.append(noteDict)
        }
        if notes.count > maxNotes { notes = Array(notes.suffix(maxNotes)) }
        payload["life_notes"] = notes
        appendStreamEntry(
            source: "memo",
            text: clean,
            speaker: "memo",
            salience: normProv == "single_web" ? 0.35 : 0.85,
            tags: normProv == "single_web" ? "memo,single_web" : "memo",
            synapticTag: normProv == "single_web" ? 0.25 : nil,
            provTier: normProv,
            into: &payload
        )
    }

    public static func upsertProject(
        name: String,
        status: String = "active",
        nextStep: String = "",
        note: String = "",
        into payload: inout [String: Any]
    ) -> String {
        let cleanName = String(name.split(whereSeparator: \.isWhitespace).joined(separator: " ").prefix(80))
        guard !cleanName.isEmpty else { return "Project name is required." }
        let rawStatus = status.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let cleanStatus = ["active", "paused", "done"].contains(rawStatus) ? rawStatus : "active"
        let cleanNext = String(nextStep.split(whereSeparator: \.isWhitespace).joined(separator: " ").prefix(160))
        let cleanNote = String(note.split(whereSeparator: \.isWhitespace).joined(separator: " ").prefix(240))
        let now = nowUTCString()

        var wm = (payload["world_model"] as? [String: Any]) ?? [:]
        var projects = (wm["active_projects"] as? [[String: Any]]) ?? []
        if let idx = projects.firstIndex(where: { (($0["name"] as? String) ?? "").caseInsensitiveCompare(cleanName) == .orderedSame }) {
            var prev = projects.remove(at: idx)
            prev["name"] = cleanName
            prev["status"] = cleanStatus
            if !cleanNext.isEmpty { prev["next_step"] = cleanNext }
            if !cleanNote.isEmpty { prev["note"] = cleanNote }
            prev["updated_ts"] = now
            projects.append(prev)
        } else {
            if projects.count >= maxProjects {
                let names = projects.compactMap { $0["name"] as? String }.joined(separator: ", ")
                return "Project list is full (\(maxProjects)/\(maxProjects)). Remove or archive one with manage_memory(action=delete, kind=project, ...) first. Current: \(names)"
            }
            projects.append([
                "name": cleanName,
                "status": cleanStatus,
                "next_step": cleanNext,
                "note": cleanNote,
                "updated_ts": now,
            ])
        }
        wm["active_projects"] = projects
        payload["world_model"] = wm
        clearTombstone(kind: "project", hash: stableHash(kind: "project", text: cleanName), from: &payload)
        return "Updated project '\(cleanName)' (\(cleanStatus))."
    }

    public static func learnFact(
        subject: String,
        relation: String,
        object: String,
        provTier: String = "",
        into payload: inout [String: Any]
    ) -> String {
        let s = String(subject.split(whereSeparator: \.isWhitespace).joined(separator: " ").prefix(100))
        let r = String(relation.split(whereSeparator: \.isWhitespace).joined(separator: " ").prefix(80))
        let o = String(object.split(whereSeparator: \.isWhitespace).joined(separator: " ").prefix(100))
        let factText = [s, r, o].filter { !$0.isEmpty }.joined(separator: " ")
        guard !factText.isEmpty else { return "Empty fact ignored." }
        let normProv = normalizeProvTier(provTier)
        let isSingleWeb = (normProv == "single_web")
        let now = nowUTCString()

        var nodes = (payload["knowledge_nodes"] as? [[String: Any]]) ?? []
        let sig = [s.lowercased(), r.lowercased(), o.lowercased()]
        if let idx = nodes.firstIndex(where: {
            guard let tr = $0["triple"] as? [Any], tr.count == 3 else { return false }
            return tr.map { String(describing: $0).lowercased() } == sig
        }) {
            var existing = nodes[idx]
            let existingProv = normalizeProvTier((existing["prov_tier"] as? String) ?? "")
            let existingSrc = ((existing["source"] as? String) ?? "").lowercased()
            let existingIsGrounded = (existingSrc == "user_teach" && existingProv != "single_web" && existingProv != "self_echo")
            if isSingleWeb && existingIsGrounded {
                // Never overwrite or downgrade a grounded user-taught fact from tainted web context.
                return "Preserved existing grounded fact (did not overwrite from single_web context): \(factText)."
            }
            existing["recall_count"] = (existing["recall_count"] as? Int ?? 0) + 1
            existing["last_recalled_ts"] = now
            if !isSingleWeb {
                if existingSrc == "single_web" || existingProv == "single_web" || existingProv == "self_echo" {
                    existing["source"] = "user_teach"
                    existing.removeValue(forKey: "prov_tier")
                    existing["act_prior"] = max(existing["act_prior"] as? Double ?? 0.35, 0.70)
                }
                existing["stale"] = false
                existing["stability_h"] = min(8760.0, max(existing["stability_h"] as? Double ?? 48.0, 96.0))
            } else {
                let mergedProv = existingProv.isEmpty ? normProv : minProvenanceTier([existingProv, normProv])
                existing["prov_tier"] = mergedProv
                existing["stability_h"] = min(existing["stability_h"] as? Double ?? 24.0, 24.0)
            }
            nodes[idx] = existing
        } else {
            let newID = "kn_\(UUID().uuidString.prefix(12).lowercased())"
            var node: [String: Any] = [
                "id": newID,
                "text": factText,
                "kind": "fact",
                "source": isSingleWeb ? "single_web" : "user_teach",
                "tags": [String](),
                "stability_h": isSingleWeb ? 24.0 : 72.0,
                "act_prior": isSingleWeb ? 0.35 : 0.70,
                "recall_count": 1,
                "ts": now,
                "created_ts": now,
                "last_recalled_ts": now,
            ]
            if !normProv.isEmpty {
                node["prov_tier"] = normProv
            }
            if !s.isEmpty && !r.isEmpty && !o.isEmpty {
                node["triple"] = [s, r, o]
            }
            nodes.append(node)
        }
        if nodes.count > 5000 { nodes = Array(nodes.suffix(5000)) }
        payload["knowledge_nodes"] = nodes
        clearTombstone(kind: "fact", hash: stableHash(kind: "fact", text: factText), from: &payload)
        if isSingleWeb {
            return "Learned tentative fact tagged prov_tier=single_web: \(factText)."
        }
        return "Learned fact in encrypted knowledge graph: \(factText)."
    }

    // MARK: - Timestamp Parsing & Recency Decay

    public static func parseTimestamp(_ raw: String?) -> Date? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }

        let isoFrac = ISO8601DateFormatter()
        isoFrac.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        if let d = isoFrac.date(from: trimmed) { return d }

        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime]
        if let d = iso.date(from: trimmed) { return d }

        let formats = [
            "yyyy-MM-dd'T'HH:mm:ss.SSSSSS",
            "yyyy-MM-dd'T'HH:mm:ss",
            "yyyy-MM-dd HH:mm:ss",
            "yyyy-MM-dd",
        ]
        for f in formats {
            let df = DateFormatter()
            df.locale = Locale(identifier: "en_US_POSIX")
            df.timeZone = TimeZone.current
            df.dateFormat = f
            if let d = df.date(from: trimmed) { return d }
        }
        return nil
    }

    private static func recencyBoost(timestamp: String?, now: Date) -> Double {
        guard let date = parseTimestamp(timestamp) else {
            return 0.06 // Neutral boost when timestamp is missing.
        }
        let ageDays = max(0.0, now.timeIntervalSince(date) / 86_400.0)
        return 0.22 * exp(-ageDays / 30.0)
    }

    // MARK: - Banter Detection & Hybrid BM25 + Bigram + Temporal Vault Retrieval

    private static let banterTokens: Set<String> = [
        "hi", "hey", "hello", "yo", "sup", "test", "testing", "ping", "ok", "okay", "k",
        "ty", "thx", "thanks", "thank", "lol", "lmao", "haha", "hahaha", "nya", "uwu",
        "owo", "morning", "night", "gm", "gn", "bye", "brb", "nice", "cool", "yep", "nope", "yeah", "yea",
    ]

    private static func normalizeBanterWord(_ word: String) -> String {
        if banterTokens.contains(word) { return word }
        guard let last = word.last else { return word }
        var trimmed = word
        while trimmed.count > 1 && trimmed.last == last && !banterTokens.contains(trimmed) {
            trimmed.removeLast()
        }
        return trimmed
    }

    /// Saves a concise verified problem-solving strategy into the vault's `ace_skillbook` playbook list.
    public static func savePlaybook(
        _ strategy: String,
        tag: String = "",
        into payload: inout [String: Any],
        maxCount: Int = 1000
    ) -> String {
        let clean = Sanitizer.normalizeHumanTypography(Sanitizer.stripStageActions(strategy).text).trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else {
            return "Specify a concise verified strategy in text to save a playbook."
        }
        let clipped = String(clean.prefix(400))
        let cleanTag = tag.trimmingCharacters(in: .whitespacesAndNewlines)
        let norm = normalizedKey(clipped)
        let pid = stableID(kind: "playbook", text: clipped)
        let now = nowUTCString()

        var skills = (payload["ace_skillbook"] as? [[String: Any]]) ?? []
        if let idx = skills.firstIndex(where: { sk in
            let existing = (sk["content"] as? String) ?? (sk["rule"] as? String) ?? ""
            return normalizedKey(existing) == norm
        }) {
            skills[idx]["content"] = clipped
            skills[idx]["id"] = pid
            skills[idx]["verified"] = true
            skills[idx]["stale"] = false
            skills[idx]["edited_ts"] = now
            if !cleanTag.isEmpty { skills[idx]["tag"] = cleanTag }
        } else {
            var entry: [String: Any] = [
                "id": pid,
                "content": clipped,
                "verified": true,
                "ts": now,
            ]
            if !cleanTag.isEmpty { entry["tag"] = cleanTag }
            skills.append(entry)
        }
        if skills.count > maxCount {
            // Trim only oldest verified playbooks if needed so unverified external skills are preserved.
            var overflow = skills.count - maxCount
            skills.removeAll { sk in
                guard overflow > 0 else { return false }
                if (sk["verified"] as? Bool) == true {
                    overflow -= 1
                    return true
                }
                return false
            }
        }
        payload["ace_skillbook"] = skills
        clearTombstone(kind: "playbook", hash: stableHash(kind: "playbook", text: clipped), from: &payload)
        return "Saved verified playbook [\(pid)]: '\(String(clipped.prefix(90)))'."
    }

    public static func isPureBanter(_ text: String) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return true }
        if trimmed.contains("?") || trimmed.contains("```") || trimmed.count > 48 {
            return false
        }
        let words = trimmed.lowercased().split { !$0.isLetter && !$0.isNumber }.map(String.init)
        if words.isEmpty { return true }
        if words.count <= 4 && words.allSatisfy({ banterTokens.contains(normalizeBanterWord($0)) }) {
            return true
        }
        if trimmed.count <= 10 && words.count <= 2 && !trimmed.contains(where: \.isNumber) {
            return words.contains(where: { banterTokens.contains(normalizeBanterWord($0)) })
        }
        return false
    }

    public static func asksAboutOwnerOrSelf(_ text: String) -> Bool {
        let low = text.lowercased()
        let markers = [
            "who am i", "my name", "remember me", "about me", "who are you", "your name",
            "your look", "your trait", "personality", "vibe", "my project", "projects",
            "what do you remember", "vault", "memory", "diary", "journal", "iwi",
        ]
        return markers.contains { low.contains($0) }
    }

    /// Language-independent structural check for technical, code, or multi-part analytical prompts.
    /// Avoids triggering on long casual or emotional messages by requiring concrete code/math/list structure;
    /// short or non-English deep tasks also escalate dynamically whenever Mochi invokes execution/research tools.
    public static func isStructuredDeepPrompt(_ text: String) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty || isPureBanter(trimmed) {
            return false
        }
        if trimmed.contains("```") {
            return true
        }
        let hasTechnicalStructure = trimmed.contains("`") || trimmed.contains("=") || trimmed.contains("{") || trimmed.contains("}") || trimmed.contains(";") || (trimmed.contains("1.") && trimmed.contains("2."))
        guard hasTechnicalStructure else {
            return false
        }
        let nonEmptyLines = trimmed.split(separator: "\n").filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
        if nonEmptyLines.count >= 4 {
            return true
        }
        if trimmed.count >= 180 {
            return true
        }
        return false
    }

    public static func searchMemories(query: String, in payload: [String: Any], limit: Int = 6) -> [MemoryHit] {
        let qTokens = tokenize(query)
        guard !qTokens.isEmpty else { return [] }
        let qTerms = orderedTerms(query)
        let qBigrams = bigrams(qTerms)
        let now = Date()

        var corpus: [(source: String, text: String, boost: Double)] = []
        if let rawNotes = payload["life_notes"] as? [Any] {
            for elem in rawNotes.suffix(240) {
                if let item = elem as? [String: Any] {
                    if (item["stale"] as? Bool) == true || (item["deleted"] as? Bool) == true { continue }
                    if let text = (item["text"] as? String) ?? (item["note"] as? String) {
                        let ts = (item["edited_ts"] as? String) ?? (item["ts"] as? String) ?? (item["day"] as? String)
                        corpus.append(("note", text, 0.08 + recencyBoost(timestamp: ts, now: now)))
                    }
                } else if let text = elem as? String {
                    corpus.append(("note", text, 0.14))
                }
            }
        }

        if let eps = payload["episodes"] as? [[String: Any]] {
            for ep in eps.suffix(240) {
                if (ep["stale"] as? Bool) == true || (ep["deleted"] as? Bool) == true { continue }
                if let raw = (ep["summary"] as? String) ?? (ep["content"] as? String) ?? (ep["text"] as? String) {
                    let clean = Sanitizer.normalizeHumanTypography(Sanitizer.stripStageActions(raw).text)
                    if !clean.isEmpty {
                        let ts = (ep["edited_ts"] as? String) ?? (ep["ts"] as? String) ?? (ep["day"] as? String)
                        corpus.append(("memory", clean, recencyBoost(timestamp: ts, now: now)))
                    }
                }
            }
        }

        if let journals = payload["journals"] as? [String: Any] {
            for (dateKey, raw) in journals {
                let txt: String
                let ts: String?
                if let s = raw as? String {
                    txt = s
                    ts = dateKey
                } else if let d = raw as? [String: Any] {
                    txt = (d["text"] as? String) ?? (d["entry"] as? String) ?? (d["content"] as? String) ?? ""
                    ts = (d["updated_ts"] as? String) ?? dateKey
                } else {
                    continue
                }
                if !txt.isEmpty {
                    corpus.append(("diary:\(dateKey)", txt, 0.10 + recencyBoost(timestamp: ts, now: now)))
                }
            }
        }

        if let wm = payload["world_model"] as? [String: Any],
           let projects = wm["active_projects"] as? [[String: Any]] {
            for proj in projects {
                let name = (proj["name"] as? String) ?? ""
                let status = (proj["status"] as? String) ?? "active"
                let note = (proj["note"] as? String) ?? ""
                let next = (proj["next_step"] as? String) ?? ""
                let line = "\(name) [\(status)] \(next) \(note)".split(whereSeparator: \.isWhitespace).joined(separator: " ")
                if !line.isEmpty {
                    let ts = proj["updated_ts"] as? String
                    corpus.append(("project", line, 0.12 + recencyBoost(timestamp: ts, now: now)))
                }
            }
        }

        if let nodes = payload["knowledge_nodes"] as? [[String: Any]] {
            for node in nodes.suffix(350) {
                if (node["stale"] as? Bool) == true || (node["deleted"] as? Bool) == true { continue }
                if let text = node["text"] as? String, !text.isEmpty {
                    let stability = (node["stability_h"] as? Double) ?? 48.0
                    let prior = (node["act_prior"] as? Double) ?? 0.55
                    let ts = (node["edited_ts"] as? String) ?? (node["last_recalled_ts"] as? String) ?? (node["ts"] as? String) ?? (node["created_ts"] as? String)
                    let ebbinghausBoost = min(0.25, prior * 0.15 + log1p(stability) * 0.02)
                    corpus.append(("fact", text, ebbinghausBoost + recencyBoost(timestamp: ts, now: now) * 0.5))
                }
            }
        }

        if let principles = payload["verified_principles"] as? [[String: Any]] {
            for p in principles.suffix(120) {
                if let rule = (p["principle"] as? String) ?? (p["statement"] as? String) {
                    corpus.append(("principle", rule, 0.06))
                }
            }
        }

        if let skillbook = payload["ace_skillbook"] as? [[String: Any]] {
            for sk in skillbook.suffix(80) {
                if (sk["stale"] as? Bool) == true || (sk["deleted"] as? Bool) == true { continue }
                if let content = (sk["content"] as? String) ?? (sk["rule"] as? String), !content.isEmpty {
                    let isVerified = (sk["verified"] as? Bool) == true
                    let ts = (sk["edited_ts"] as? String) ?? (sk["ts"] as? String)
                    let baseBoost = isVerified ? 0.14 : 0.05
                    corpus.append((isVerified ? "playbook" : "skill", content, baseBoost + recencyBoost(timestamp: ts, now: now) * 0.4))
                }
            }
        }

        if corpus.isEmpty { return [] }

        var df: [String: Int] = [:]
        var docTokenList: [(source: String, text: String, boost: Double, tokens: Set<String>, bigrams: Set<String>)] = []
        for entry in corpus {
            let terms = orderedTerms(entry.text)
            let toks = Set(terms)
            if toks.isEmpty { continue }
            for t in toks where qTokens.contains(t) {
                df[t, default: 0] += 1
            }
            docTokenList.append((entry.source, entry.text, entry.boost, toks, bigrams(terms)))
        }

        let nDocs = Double(max(1, docTokenList.count))
        var scored: [MemoryHit] = []
        for doc in docTokenList {
            let shared = qTokens.intersection(doc.tokens)
            if shared.isEmpty { continue }
            var bm25 = 0.0
            for t in shared {
                let dft = Double(df[t] ?? 1)
                let idf = log((nDocs - dft + 0.5) / (dft + 0.5) + 1.0)
                bm25 += idf
            }
            bm25 /= sqrt(Double(doc.tokens.count + 4))
            let bigramBonus = Double(qBigrams.intersection(doc.bigrams).count) * 0.35
            scored.append(MemoryHit(source: doc.source, text: doc.text, score: bm25 + bigramBonus + doc.boost))
        }
        return Array(scored.sorted { $0.score > $1.score }.prefix(limit))
    }

    /// Returns a compact recency summary of active projects, diary entries, non-stale notes, episodes, and facts.
    public static func recentSummary(from payload: [String: Any], limit: Int = 8) -> [MemoryHit] {
        guard limit > 0 else { return [] }
        var out: [MemoryHit] = []
        var seen: Set<String> = []

        func appendUnique(source: String, text: String, score: Double) {
            let clean = text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
            guard !clean.isEmpty, seen.insert(clean.lowercased()).inserted else { return }
            out.append(MemoryHit(source: source, text: clean, score: score))
        }

        if let wm = payload["world_model"] as? [String: Any],
           let projects = wm["active_projects"] as? [[String: Any]] {
            let activeFirst = projects.filter { (($0["status"] as? String) ?? "active").lowercased() == "active" }
                + projects.filter { (($0["status"] as? String) ?? "active").lowercased() != "active" }
            for proj in activeFirst.prefix(2) {
                let name = (proj["name"] as? String) ?? ""
                let status = (proj["status"] as? String) ?? "active"
                let next = (proj["next_step"] as? String) ?? ""
                let note = (proj["note"] as? String) ?? ""
                appendUnique(source: "project", text: "\(name) [\(status)] \(next) \(note)", score: 1.0)
            }
        }

        if let journals = payload["journals"] as? [String: Any] {
            for dateKey in journals.keys.sorted(by: >).prefix(2) {
                let raw = journals[dateKey]
                let txt = (raw as? String)
                    ?? ((raw as? [String: Any])?["text"] as? String)
                    ?? ((raw as? [String: Any])?["entry"] as? String)
                    ?? ""
                if !txt.isEmpty {
                    appendUnique(source: "diary:\(dateKey)", text: String(txt.prefix(220)), score: 0.95)
                }
            }
        }

        if let rawNotes = payload["life_notes"] as? [Any] {
            var noteAdded = 0
            for elem in rawNotes.reversed() {
                if noteAdded >= 3 { break }
                if let item = elem as? [String: Any] {
                    if (item["stale"] as? Bool) == true || (item["deleted"] as? Bool) == true { continue }
                    if let text = (item["text"] as? String) ?? (item["note"] as? String) {
                        appendUnique(source: "note", text: Sanitizer.normalizeHumanTypography(Sanitizer.stripStageActions(text).text), score: 0.9)
                        noteAdded += 1
                    }
                } else if let text = elem as? String {
                    appendUnique(source: "note", text: Sanitizer.normalizeHumanTypography(Sanitizer.stripStageActions(text).text), score: 0.9)
                    noteAdded += 1
                }
            }
        }

        if let eps = payload["episodes"] as? [[String: Any]] {
            for ep in eps.reversed() where (ep["stale"] as? Bool) != true && (ep["deleted"] as? Bool) != true {
                if let raw = (ep["summary"] as? String) ?? (ep["content"] as? String) ?? (ep["text"] as? String) {
                    appendUnique(source: "memory", text: Sanitizer.normalizeHumanTypography(Sanitizer.stripStageActions(raw).text), score: 0.8)
                    if out.filter({ $0.source == "memory" }).count >= 3 { break }
                }
            }
        }

        if let nodes = payload["knowledge_nodes"] as? [[String: Any]] {
            for node in nodes.reversed() where (node["stale"] as? Bool) != true && (node["deleted"] as? Bool) != true {
                if let text = node["text"] as? String {
                    appendUnique(source: "fact", text: text, score: 0.7)
                    if out.filter({ $0.source == "fact" }).count >= 2 { break }
                }
            }
        }

        return Array(out.prefix(limit))
    }

    /// Formats a saved message for engine reseeding, preserving compact photo scan & tool action continuity.
    public static func seedContent(for message: ChatMessage) -> String {
        var text = message.text
        if message.role == "user" {
            if let vision = message.workSteps.first(where: { $0.kind == "vision" && !$0.detail.isEmpty }) {
                let compact = String(vision.detail.replacingOccurrences(of: "\n", with: " ").prefix(260))
                text = "[Attached image: \(compact)]\n\(text)"
            }
        } else if message.role == "assistant" {
            let toolSteps = message.workSteps.filter { $0.kind == "tool" }
            if !toolSteps.isEmpty {
                let did = toolSteps.prefix(6).map { step -> String in
                    let snippet = String(step.detail.replacingOccurrences(of: "\n", with: " ").prefix(64))
                    return snippet.isEmpty ? step.label : "\(step.label): \(snippet)"
                }.joined(separator: "; ")
                text = "[did: \(did)]\n\(text)"
            }
        }
        return text
    }

    /// SpineTree-style bounded context folding: preserves recent messages verbatim while compressing older turns into one concise digest.
    public static func foldedHistory(messages: [ChatMessage], maxChars: Int = 4_500, minKept: Int = 4) -> (summary: String?, tail: [ChatMessage]) {
        let chatMsgs = messages.filter { $0.role == "user" || $0.role == "assistant" }
        let totalChars = chatMsgs.reduce(0) { $0 + $1.text.count }
        if totalChars <= maxChars || chatMsgs.count <= max(minKept, 2) {
            return (nil, chatMsgs)
        }
        var keptCount = 0
        var keptChars = 0
        for msg in chatMsgs.reversed() {
            if keptChars + msg.text.count > maxChars / 2 && keptCount >= minKept {
                break
            }
            keptChars += msg.text.count
            keptCount += 1
        }
        let splitIdx = max(0, chatMsgs.count - keptCount)
        let head = chatMsgs[..<splitIdx]
        let tail = Array(chatMsgs[splitIdx...])
        var lines: [String] = []
        for m in head.suffix(14) {
            let tag = m.role == "user" ? "User" : "Mochi"
            let clean = m.text.replacingOccurrences(of: "\n", with: " ").trimmingCharacters(in: .whitespaces)
            lines.append("- \(tag): \(String(clean.prefix(160)))")
        }
        let digest = lines.isEmpty ? nil : "[Earlier Context Digest]\n" + lines.joined(separator: "\n")
        return (digest, tail)
    }

    public static func deriveTitle(from text: String) -> String {
        let single = text
            .replacingOccurrences(of: "\n", with: " ")
            .split(whereSeparator: \.isWhitespace)
            .joined(separator: " ")
        if single.isEmpty { return "New Chat" }
        if single.count <= 40 { return single }
        return String(single.prefix(37)).trimmingCharacters(in: .whitespaces) + "..."
    }

    private static let stopWords: Set<String> = [
        "the", "and", "for", "with", "that", "this", "from", "are", "was",
        "have", "has", "not", "but", "you", "your", "into", "about", "what",
        "when", "where", "which", "will", "can", "all", "how", "why", "who",
    ]

    private static func orderedTerms(_ text: String) -> [String] {
        text.lowercased()
            .split { !$0.isLetter && !$0.isNumber && $0 != "_" }
            .map(String.init)
            .filter { $0.count >= 2 && !stopWords.contains($0) }
    }

    private static func orderedTermsAllowStopwords(_ text: String, limit: Int = 12) -> [String] {
        var seen: Set<String> = []
        var out: [String] = []
        for raw in text.lowercased().split(whereSeparator: { !$0.isLetter && !$0.isNumber && $0 != "_" }) {
            let tok = String(raw)
            if tok.count < 2 || seen.contains(tok) { continue }
            seen.insert(tok)
            out.append(tok)
            if out.count >= limit { break }
        }
        return out
    }

    private static func wordTokensWithApostrophe(_ text: String) -> [String] {
        text.lowercased()
            .split { !$0.isLetter && !$0.isNumber && $0 != "_" && $0 != "'" }
            .map(String.init)
            .filter { $0.count >= 2 }
    }

    private static func contentTokensApostrophe(_ text: String, limit: Int = 28) -> Set<String> {
        var out: Set<String> = []
        for raw in wordTokensWithApostrophe(text) {
            let tok = raw.trimmingCharacters(in: CharacterSet(charactersIn: "'"))
            if tok.count < 3 || stopWords.contains(tok) { continue }
            out.insert(tok)
            if out.count >= limit { break }
        }
        return out
    }

    private static func bigrams(_ terms: [String]) -> Set<String> {
        guard terms.count >= 2 else { return [] }
        var out: Set<String> = []
        for i in 0..<(terms.count - 1) {
            out.insert("\(terms[i])__\(terms[i + 1])")
        }
        return out
    }

    public static func tokenize(_ text: String) -> Set<String> {
        Set(orderedTerms(text))
    }

    // MARK: - Autobiographical Full-Stream Ledger

    public static let autobiographicalSources: Set<String> = [
        "chat", "idle_log", "study_log", "rsi_log", "diary", "tool_log", "memo",
    ]

    private static let positiveStreamWords: Set<String> = [
        "good", "great", "nice", "awesome", "cool", "haha", "love", "fun",
        "happy", "glad", "thanks", "thank", "calm", "sweet", "passed", "fixed",
        "solved", "excited", "proud", "relieved", "clear", "better", "warm",
        "steady", "clean", "win", "helpful", "settled", "peaceful", "bright",
        "alive", "easy",
    ]

    private static let negativeStreamWords: Set<String> = [
        "tired", "annoyed", "hate", "broken", "sad", "stressed", "angry", "bad",
        "rough", "exhausted", "bored", "awful", "worried", "anxious", "confused",
        "stuck", "failed", "error", "pain", "lonely", "frustrated", "hurt", "hard",
        "burnout", "upset", "grief", "regret", "overwhelmed", "guilt", "scared",
        "afraid", "hollow", "flat", "cold", "heavy",
    ]

    private static func normalizeStreamSourceOrNil(_ raw: String) -> String? {
        let key = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "-", with: "_")
            .replacingOccurrences(of: " ", with: "_")
        switch key {
        case "chat", "conversation", "dialogue", "turn": return "chat"
        case "idle", "idle_log", "wander", "wandering", "watch", "autonomous": return "idle_log"
        case "study", "study_log", "reflection": return "study_log"
        case "rsi", "rsi_log", "sleep", "consolidation", "evolve", "wake": return "rsi_log"
        case "diary", "journal": return "diary"
        case "tool", "tool_log", "web", "file": return "tool_log"
        case "memo", "note", "life_note": return "memo"
        default: return nil
        }
    }

    public static func normalizeStreamSource(_ raw: String) -> String {
        normalizeStreamSourceOrNil(raw) ?? "idle_log"
    }

    private static let skepticCueRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "(?:\\bactually\\b|(?<!nothing\\s)\\bwrong\\b)",
        options: [.caseInsensitive]
    )

    private static let ironyMarkerRegexes: [NSRegularExpression] = [
        "\\bfine\\.",
        "\\bclassic\\b",
        "\\bsolid tuesday\\b",
        "\\bwhatever\\b",
        "\\bsure,",
        "\\bguess who\\b",
        "\\bfunny how\\b",
        "\\btotally harmless\\b",
        "\\bnothing out of place\\b",
    ].compactMap { try? NSRegularExpression(pattern: $0, options: [.caseInsensitive]) }

    private static let ironyContrastRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "\\b(?:but|yet|though|actually|still|not)\\b",
        options: [.caseInsensitive]
    )

    private static func matchesRegex(_ rx: NSRegularExpression?, in text: String) -> Bool {
        guard let rx = rx, !text.isEmpty else { return false }
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        return rx.firstMatch(in: text, options: [], range: range) != nil
    }

    private static func recallCooldownPenalty(lastRecalledTs: String, now: Date) -> Double {
        guard !lastRecalledTs.isEmpty, let dtLast = parseTimestamp(lastRecalledTs) else {
            return 0.0
        }
        let ageMin = now.timeIntervalSince(dtLast) / 60.0
        if ageMin < 0.0 || ageMin >= 60.0 {
            return 0.0
        }
        return ((0.18 * exp(-ageMin / 35.0)) * 10000.0).rounded() / 10000.0
    }

    private static func streamContextLabel(for source: String) -> String {
        switch normalizeStreamSource(source) {
        case "chat": return "earlier"
        case "idle_log": return "passing thought"
        case "study_log": return "during reflection"
        case "rsi_log": return "overnight thought"
        case "diary": return "in diary"
        case "tool_log": return "earlier lookup"
        case "memo": return "earlier note"
        default: return "earlier"
        }
    }

    public static func estimateStreamValence(_ text: String) -> Double {
        let words = wordTokensWithApostrophe(text).map { $0.trimmingCharacters(in: CharacterSet(charactersIn: "'")) }
        guard !words.isEmpty else { return 0.0 }
        let pos = words.filter { positiveStreamWords.contains($0) }.count
        let neg = words.filter { negativeStreamWords.contains($0) }.count
        guard pos > 0 || neg > 0 else { return 0.0 }
        let raw = Double(pos - neg) / max(3.0, Double(words.count) * 0.45)
        return max(-1.0, min(1.0, raw))
    }

    private static func estimateStreamSalience(source: String, text: String, valence: Double, thought: String) -> Double {
        let base: Double
        switch source {
        case "memo": base = 0.85
        case "diary": base = 0.72
        case "rsi_log": base = 0.75
        case "study_log": base = 0.65
        case "chat": base = 0.50
        case "idle_log": base = 0.45
        case "tool_log": base = 0.42
        default: base = 0.50
        }
        let lenBonus = min(0.16, Double(text.count) / 1400.0)
        let valBonus = min(0.18, abs(valence) * 0.22)
        let qBonus = text.contains("?") ? 0.06 : 0.0
        let tBonus = thought.isEmpty ? 0.0 : 0.05
        return max(0.1, min(1.0, base + lenBonus + valBonus + qBonus + tBonus))
    }

    private static func char4Grams(_ terms: [String]) -> Set<String> {
        var out: Set<String> = []
        for term in terms where term.count >= 4 {
            let chars = Array(term)
            let limit = min(chars.count - 3, 10)
            for i in 0..<limit {
                out.insert(String(chars[i..<(i + 4)]))
            }
        }
        return out
    }

    public static func resolveDateExpression(_ expr: String, now: Date = Date()) -> String? {
        let raw = expr.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !raw.isEmpty else { return nil }
        let df = DateFormatter()
        df.locale = Locale(identifier: "en_US_POSIX")
        df.timeZone = TimeZone.current
        df.dateFormat = "yyyy-MM-dd"
        let cal = Calendar.current
        switch raw {
        case "today":
            return df.string(from: now)
        case "yesterday":
            return df.string(from: cal.date(byAdding: .day, value: -1, to: now) ?? now)
        case "last_week", "past_week", "week":
            return df.string(from: cal.date(byAdding: .day, value: -7, to: now) ?? now)
        case "last_month", "past_month", "month":
            return df.string(from: cal.date(byAdding: .day, value: -30, to: now) ?? now)
        default:
            if raw.hasSuffix("d"), let days = Int(raw.dropLast()), days >= 0 && days <= 3650 {
                return df.string(from: cal.date(byAdding: .day, value: -days, to: now) ?? now)
            }
            if raw.count >= 10 {
                let candidate = String(raw.prefix(10))
                if df.date(from: candidate) != nil {
                    return candidate
                }
            }
            return nil
        }
    }

    public static func relativeTimeLabel(from tsRaw: String?, source: String? = nil, now: Date = Date()) -> String {
        let srcLabel = source.map { streamContextLabel(for: $0) } ?? ""
        guard let dt = parseTimestamp(tsRaw) else {
            return srcLabel.isEmpty ? "earlier" : srcLabel
        }
        let deltaSec = now.timeIntervalSince(dt)
        let cal = Calendar.current
        let timePart: String
        if deltaSec < 0 {
            let df = DateFormatter()
            df.locale = Locale(identifier: "en_US_POSIX")
            df.dateFormat = "yyyy-MM-dd"
            timePart = df.string(from: dt)
        } else if deltaSec < 90 {
            timePart = "just now"
        } else if deltaSec < 3600 {
            timePart = "\(max(1, Int(deltaSec / 60))) min ago"
        } else if cal.isDate(dt, inSameDayAs: now) {
            let hours = max(1, Int(deltaSec / 3600))
            let curHour = cal.component(.hour, from: now)
            let dtHour = cal.component(.hour, from: dt)
            if curHour >= 18 && dtHour >= 17 && hours <= 6 {
                timePart = "earlier tonight"
            } else if hours <= 6 {
                timePart = "\(hours)h ago"
            } else {
                timePart = "earlier today"
            }
        } else {
            let startNow = cal.startOfDay(for: now)
            let startDt = cal.startOfDay(for: dt)
            let dayDiff = cal.dateComponents([.day], from: startDt, to: startNow).day ?? 1
            if dayDiff <= 1 {
                timePart = "yesterday"
            } else if dayDiff < 7 {
                timePart = "\(dayDiff) days ago"
            } else if dayDiff < 30 {
                let weeks = max(1, dayDiff / 7)
                timePart = weeks == 1 ? "1 week ago" : "\(weeks) weeks ago"
            } else if dayDiff < 365 {
                let months = max(1, dayDiff / 30)
                timePart = months == 1 ? "1 month ago" : "\(months) months ago"
            } else {
                let df = DateFormatter()
                df.locale = Locale(identifier: "en_US_POSIX")
                df.dateFormat = "yyyy-MM-dd"
                timePart = "on \(df.string(from: dt))"
            }
        }
        guard !srcLabel.isEmpty else { return timePart }
        if timePart == "earlier tonight" || timePart == "earlier today" || timePart == "yesterday" {
            return "\(timePart) \(srcLabel)"
        }
        return "\(timePart), \(srcLabel)"
    }

    /// Append one immutable record into the encrypted vault's autobiographical_stream array.
    /// Never writes plaintext files to disk and never silently deletes or evicts entries.
    public static func appendStreamEntry(
        source: String,
        text: String,
        speaker: String = "",
        thought: String = "",
        convID: String = "",
        turnIdx: Int? = nil,
        ts: String? = nil,
        valence: Double? = nil,
        salience: Double? = nil,
        tags: String = "",
        synapticTag: Double? = nil,
        affectVec: Any? = nil,
        provTier: String = "",
        into payload: inout [String: Any]
    ) {
        let cleanText = String(text.trimmingCharacters(in: .whitespacesAndNewlines).prefix(16_384))
        guard !cleanText.isEmpty else { return }
        let normSrc = normalizeStreamSource(source)
        let normProv = normalizeProvTier(provTier)
        let cleanThought = String(thought.trimmingCharacters(in: .whitespacesAndNewlines).prefix(600))
        let cleanSpeaker = String((speaker.isEmpty ? normSrc : speaker).trimmingCharacters(in: .whitespacesAndNewlines).prefix(48))
        let cleanConv = String(convID.trimmingCharacters(in: .whitespacesAndNewlines).prefix(96))
        let stamp = (ts?.isEmpty == false) ? ts! : nowUTCString()
        let day = String(stamp.prefix(10))
        let val = valence.map { max(-1.0, min(1.0, $0)) } ?? estimateStreamValence(cleanText)
        let sal = salience.map { max(0.1, min(1.0, $0)) }
            ?? estimateStreamSalience(source: normSrc, text: cleanText, valence: val, thought: cleanThought)
        let stag = synapticTag.map { max(0.0, min(1.0, ($0 * 10000.0).rounded() / 10000.0)) }
            ?? LivingMind.computeSynapticTag(affectMag: abs(val), novelty: max(0.0, sal - 0.40))
        let affectVecJSON = encodeAffectVec(affectVec ?? payload["somatic_state"])
        let tagPack = extractSalientTags(text: cleanText, thought: cleanThought, source: normSrc, valence: val, existingTags: tags)
        let cleanTags = tagPack.merged

        var stream = (payload["autobiographical_stream"] as? [[String: Any]]) ?? []
        let nextID = (stream.compactMap { $0["id"] as? Int }.max() ?? stream.count) + 1
        let resolvedTurnIdx: Int
        if let explicitIdx = turnIdx {
            resolvedTurnIdx = explicitIdx
        } else if !cleanConv.isEmpty {
            let maxTurn = stream.filter { ($0["conv_id"] as? String) == cleanConv }
                .compactMap { $0["turn_idx"] as? Int }
                .max() ?? -1
            resolvedTurnIdx = maxTurn + 1
        } else {
            resolvedTurnIdx = -1
        }

        var row: [String: Any] = [
            "id": nextID,
            "ts": stamp,
            "day": day,
            "source": normSrc,
            "speaker": cleanSpeaker,
            "conv_id": cleanConv,
            "turn_idx": resolvedTurnIdx,
            "text": cleanText,
            "thought": cleanThought,
            "valence": val,
            "salience": sal,
            "tags": cleanTags,
            "synaptic_tag": stag,
        ]
        if !normProv.isEmpty {
            row["prov_tier"] = normProv
        }
        if !affectVecJSON.isEmpty {
            row["affect_vec_json"] = affectVecJSON
        }
        stream.append(row)
        payload["autobiographical_stream"] = stream
        autoLinkStreamEntry(
            entryID: nextID,
            concepts: tagPack.concepts,
            emoTag: tagPack.emo,
            source: normSrc,
            ts: stamp,
            stream: stream,
            into: &payload
        )
    }

    private static func jaccard(_ a: Set<String>, _ b: Set<String>) -> Double {
        guard !a.isEmpty && !b.isEmpty else { return 0.0 }
        let inter = a.intersection(b).count
        if inter == 0 { return 0.0 }
        return Double(inter) / Double(a.union(b).count)
    }

    // MARK: - Living Mind 7D Affect, System 1/2 Budget, SYNAPSE 2-Hop & Bio Sleep

    private static let extraTagStopwords: Set<String> = [
        "the", "and", "for", "but", "not", "you", "all", "can", "had", "her",
        "was", "one", "our", "out", "get", "has", "him", "his", "how", "its",
        "may", "new", "now", "old", "see", "two", "way", "who", "did", "let",
        "put", "say", "she", "too", "use", "are", "yes", "yet", "off", "own",
        "got", "lot", "via", "per", "nor", "ago", "any", "few", "end",
    ]

    public struct SomaticState: Equatable, Sendable {
        public var valence: Double
        public var energy: Double
        public var seekingCuriosity: Double
        public var tenderness: Double
        public var restlessness: Double
        public var skepticism: Double
        public var wonder: Double
        public var updatedTs: String
        public var lastInteractionTs: String

        public init(
            valence: Double = 0.04,
            energy: Double = 0.36,
            seekingCuriosity: Double = 0.50,
            tenderness: Double = 0.38,
            restlessness: Double = 0.18,
            skepticism: Double = 0.28,
            wonder: Double = 0.28,
            updatedTs: String = "",
            lastInteractionTs: String = ""
        ) {
            self.valence = valence
            self.energy = energy
            self.seekingCuriosity = seekingCuriosity
            self.tenderness = tenderness
            self.restlessness = restlessness
            self.skepticism = skepticism
            self.wonder = wonder
            self.updatedTs = updatedTs
            self.lastInteractionTs = lastInteractionTs
        }

        private static func clamp(_ v: Double, _ lo: Double, _ hi: Double) -> Double {
            max(lo, min(hi, v))
        }

        private static func expDecay(_ cur: Double, _ base: Double, _ dtH: Double, _ halfLife: Double) -> Double {
            guard dtH > 0, halfLife > 0 else { return cur }
            return base + (cur - base) * pow(0.5, dtH / halfLife)
        }

        private static func circadianOffsets(now: Date) -> [String: Double] {
            let cal = Calendar.current
            let hr = Double(cal.component(.hour, from: now)) + Double(cal.component(.minute, from: now)) / 60.0
            if hr >= 6 && hr < 12 {
                return ["v": 0.05, "e": 0.08, "c": 0.06, "t": 0.0, "r": -0.02, "s": 0.02, "w": 0.02]
            } else if hr >= 12 && hr < 18 {
                return ["v": 0.02, "e": 0.12, "c": 0.04, "t": -0.02, "r": 0.03, "s": 0.05, "w": 0.0]
            } else if hr >= 18 && hr < 23 {
                return ["v": -0.02, "e": -0.04, "c": 0.03, "t": 0.07, "r": 0.0, "s": 0.01, "w": 0.06]
            } else {
                return ["v": -0.04, "e": -0.14, "c": 0.04, "t": 0.05, "r": 0.02, "s": -0.02, "w": 0.08]
            }
        }

        public func decayed(now: Date = Date()) -> SomaticState {
            let circ = Self.circadianOffsets(now: now)
            let bV = Self.clamp(0.04 + (circ["v"] ?? 0), -1.0, 1.0)
            let bE = Self.clamp(0.36 + (circ["e"] ?? 0), 0.0, 1.0)
            let bC = Self.clamp(0.50 + (circ["c"] ?? 0), 0.0, 1.0)
            let bT = Self.clamp(0.38 + (circ["t"] ?? 0), 0.0, 1.0)
            let bR = Self.clamp(0.18 + (circ["r"] ?? 0), 0.0, 1.0)
            let bS = Self.clamp(0.28 + (circ["s"] ?? 0), 0.0, 1.0)
            let bW = Self.clamp(0.28 + (circ["w"] ?? 0), 0.0, 1.0)
            let curStamp = MemoryStore.nowUTCString()
            guard let prevDt = MemoryStore.parseTimestamp(updatedTs) else {
                return SomaticState(
                    valence: Self.clamp(valence, -1.0, 1.0),
                    energy: Self.clamp(energy, 0.0, 1.0),
                    seekingCuriosity: Self.clamp(seekingCuriosity, 0.0, 1.0),
                    tenderness: Self.clamp(tenderness, 0.0, 1.0),
                    restlessness: Self.clamp(restlessness, 0.0, 1.0),
                    skepticism: Self.clamp(skepticism, 0.0, 1.0),
                    wonder: Self.clamp(wonder, 0.0, 1.0),
                    updatedTs: curStamp,
                    lastInteractionTs: lastInteractionTs.isEmpty ? curStamp : lastInteractionTs
                )
            }
            let lastIntDt = MemoryStore.parseTimestamp(lastInteractionTs) ?? prevDt
            let dtH = max(0.0, now.timeIntervalSince(prevDt) / 3600.0)
            let silenceH = max(0.0, now.timeIntervalSince(lastIntDt) / 3600.0)
            let stillDrive = silenceH >= 1.0 ? (1.0 - exp(-(silenceH - 1.0) / 8.5)) : 0.0
            let tRes = Self.clamp(bR + 0.56 * stillDrive, 0.0, 1.0)
            let tCur = Self.clamp(bC + 0.28 * stillDrive, 0.0, 1.0)
            return SomaticState(
                valence: Self.clamp(Self.expDecay(valence, bV, dtH, 6.0), -1.0, 1.0),
                energy: Self.clamp(Self.expDecay(energy, bE, dtH, 3.0), 0.0, 1.0),
                seekingCuriosity: Self.clamp(Self.expDecay(seekingCuriosity, tCur, dtH, 8.0), 0.0, 1.0),
                tenderness: Self.clamp(Self.expDecay(tenderness, bT, dtH, 6.0), 0.0, 1.0),
                restlessness: Self.clamp(Self.expDecay(restlessness, tRes, dtH, 5.0), 0.0, 1.0),
                skepticism: Self.clamp(Self.expDecay(skepticism, bS, dtH, 5.0), 0.0, 1.0),
                wonder: Self.clamp(Self.expDecay(wonder, bW, dtH, 4.0), 0.0, 1.0),
                updatedTs: curStamp,
                lastInteractionTs: lastInteractionTs.isEmpty ? updatedTs : lastInteractionTs
            )
        }

        public func applyRemSpark(intensity: Double = 1.0, now: Date = Date()) -> SomaticState {
            var s = decayed(now: now)
            let k = Self.clamp(intensity, 0.2, 1.5)
            s.valence = Self.clamp(s.valence + 0.08 * k, -1.0, 1.0)
            s.energy = Self.clamp(s.energy + 0.10 * k, 0.0, 1.0)
            s.seekingCuriosity = Self.clamp(s.seekingCuriosity + 0.26 * k, 0.0, 1.0)
            s.tenderness = Self.clamp(s.tenderness + 0.04 * k, 0.0, 1.0)
            s.restlessness = Self.clamp(s.restlessness - 0.14 * k, 0.0, 1.0)
            s.wonder = Self.clamp(s.wonder + 0.36 * k, 0.0, 1.0)
            return s
        }

        public func toDict() -> [String: Any] {
            [
                "valence": valence,
                "energy": energy,
                "seeking_curiosity": seekingCuriosity,
                "tenderness": tenderness,
                "restlessness": restlessness,
                "skepticism": skepticism,
                "wonder": wonder,
                "updated_ts": updatedTs,
                "last_interaction_ts": lastInteractionTs,
            ]
        }

        public static func fromDict(_ raw: [String: Any]?) -> SomaticState {
            guard let d = raw else { return SomaticState() }
            let eng = (d["energy"] as? Double) ?? (d["arousal"] as? Double) ?? 0.36
            let cur = (d["seeking_curiosity"] as? Double) ?? (d["curiosity"] as? Double) ?? 0.50
            let upd = (d["updated_ts"] as? String) ?? ""
            return SomaticState(
                valence: clamp((d["valence"] as? Double) ?? 0.04, -1.0, 1.0),
                energy: clamp(eng, 0.0, 1.0),
                seekingCuriosity: clamp(cur, 0.0, 1.0),
                tenderness: clamp((d["tenderness"] as? Double) ?? 0.38, 0.0, 1.0),
                restlessness: clamp((d["restlessness"] as? Double) ?? 0.18, 0.0, 1.0),
                skepticism: clamp((d["skepticism"] as? Double) ?? 0.28, 0.0, 1.0),
                wonder: clamp((d["wonder"] as? Double) ?? 0.28, 0.0, 1.0),
                updatedTs: upd,
                lastInteractionTs: (d["last_interaction_ts"] as? String) ?? upd
            )
        }

        public func formatTailLine(now: Date = Date()) -> String {
            let s = decayed(now: now)
            var cues: [String]
            if s.energy >= 0.62 {
                cues = ["brisk"]
            } else if s.energy <= 0.30 {
                cues = ["unhurried"]
            } else {
                cues = ["steady"]
            }
            if s.valence <= -0.22 {
                cues.append("plain")
            } else if s.valence >= 0.28 {
                cues.append("easy")
            } else {
                cues.append("even")
            }
            let opts: [(Double, Double, String)] = [
                (s.skepticism, 0.48, "dry"),
                (s.wonder, 0.48, "open"),
                (s.restlessness, 0.46, s.seekingCuriosity >= 0.55 ? "alert" : "brief"),
                (s.tenderness, 0.54, "quiet"),
                (s.seekingCuriosity, 0.60, "attentive"),
            ]
            for opt in opts.sorted(by: { ($0.0 - $0.1) > ($1.0 - $1.1) }) {
                if opt.0 >= opt.1 && !cues.contains(opt.2) { cues.append(opt.2) }
                if cues.count >= 4 { break }
            }
            let line = "Pace: " + cues.joined(separator: ", ") + "."
            return String(line.prefix(140))
        }
    }

    public static func loadSomaticState(from payload: [String: Any], now: Date = Date()) -> SomaticState {
        SomaticState.fromDict(payload["somatic_state"] as? [String: Any]).decayed(now: now)
    }

    public static func updateSomaticState(
        userText: String,
        replyText: String = "",
        surprise: Double = 0.0,
        emotionalStakes: Double = 0.0,
        into payload: inout [String: Any],
        now: Date = Date()
    ) {
        let base = loadSomaticState(from: payload, now: now)
        let low = userText.lowercased()
        let uVal = estimateStreamValence(userText)
        let rVal = estimateStreamValence(replyText)
        let surp = max(0.0, min(1.0, surprise))
        let stakes = max(0.0, min(1.0, emotionalStakes))
        let hasQ = userText.contains("?") ? 1.0 : 0.0
        let depthSig = max(0.0, min(1.0, Double(userText.split(whereSeparator: \.isWhitespace).count) / 40.0))

        let skpWords = ["are you sure", "honestly", "wrong", "disagree", "doubt", "hollow", "contradict", "actually", "evidence"]
        let tenWords = ["thank", "miss", "tired", "grief", "hurt", "sorry", "care", "gentle", "quiet", "warm", "alone", "forgive"]
        let wndWords = ["wonder", "awe", "cosmos", "stars", "paradox", "analogy", "pattern", "mystery", "dream", "metaphor", "light"]
        let skpHits = skpWords.filter { low.contains($0) }.count
        let tenHits = tenWords.filter { low.contains($0) }.count
        let wndHits = wndWords.filter { low.contains($0) }.count

        let tVal = max(-1.0, min(1.0, 0.72 * uVal + 0.28 * rVal))
        let tEng = max(0.0, min(1.0, 0.28 + 0.38 * stakes + 0.28 * surp + 0.14 * abs(uVal) + 0.08 * depthSig))
        let tCur = max(0.0, min(1.0, 0.42 + 0.24 * hasQ + 0.26 * surp + 0.12 * depthSig + (wndHits > 0 ? 0.10 : 0.0)))
        let tTen = max(0.0, min(1.0, 0.32 + min(0.55, Double(tenHits) * 0.22) + (uVal < -0.25 ? 0.14 : 0.0)))
        let tRes = max(0.0, min(1.0, 0.14 + 0.16 * surp - 0.10 * depthSig))
        let tSkp = max(0.0, min(1.0, 0.24 + min(0.62, Double(skpHits) * 0.24) + 0.12 * surp))
        let tWnd = max(0.0, min(1.0, 0.22 + min(0.60, Double(wndHits) * 0.26) + 0.16 * surp))

        let stamp = nowUTCString()
        let prevRaw = payload["somatic_state"] as? [String: Any]
        let next = SomaticState(
            valence: max(-1.0, min(1.0, base.valence + 0.24 * (tVal - base.valence))),
            energy: max(0.0, min(1.0, base.energy + 0.30 * (tEng - base.energy))),
            seekingCuriosity: max(0.0, min(1.0, base.seekingCuriosity + 0.24 * (tCur - base.seekingCuriosity))),
            tenderness: max(0.0, min(1.0, base.tenderness + 0.22 * (tTen - base.tenderness))),
            restlessness: max(0.0, min(1.0, base.restlessness + 0.28 * (tRes - base.restlessness))),
            skepticism: max(0.0, min(1.0, base.skepticism + 0.26 * (tSkp - base.skepticism))),
            wonder: max(0.0, min(1.0, base.wonder + 0.26 * (tWnd - base.wonder))),
            updatedTs: stamp,
            lastInteractionTs: stamp
        )
        let nextDict = next.toDict()
        payload["somatic_state"] = nextDict
        syncLivingMindMirror(payload: &payload, prevRaw: prevRaw, nextDict: nextDict)
    }

    private static func syncLivingMindMirror(
        payload: inout [String: Any],
        prevRaw: [String: Any]?,
        nextDict: [String: Any]
    ) {
        guard var lmState = payload["living_mind_state"] as? [String: Any],
              let nmRaw = lmState["neuromod"] as? [String: Any] else {
            return
        }
        let mirrorRef = (lmState["somatic_mirror"] as? [String: Any]) ?? prevRaw
        let baseField = LivingMind.NeuromodField.fromDict(nmRaw)
        if let ref = mirrorRef, !LivingMind.somaticDictsEqual(ref, nextDict) {
            let merged = LivingMind.mergeSomaticDeltaOntoField(baseField: baseField, somRaw: nextDict, mirrorRaw: ref)
            lmState["neuromod"] = merged.toDict()
        }
        lmState["somatic_mirror"] = nextDict
        payload["living_mind_state"] = lmState
    }

    private static let casualShortRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "^\\s*(?:hi|hey|hello|yo|sup|ok|okay|k|kk|thanks|thank you|thx|yep|yup|yeah|yea|nah|nope|cool|nice|lol|haha|gn|goodnight|morning|gm|bye|cya|brb|hmm|mm|ah|oh)[!.?\\s]*$",
        options: [.caseInsensitive]
    )

    public static func estimateThinkingBudget(
        query: String,
        recentContext: String = "",
        curiosity: Double = 0.5,
        emotionalStakes: Double = 0.0,
        userOverride: Int? = nil
    ) -> (budget: Int, system: String, surprise: Double, ambiguity: Double, complexity: Double, stakes: Double) {
        let curF = max(0.0, min(1.0, curiosity))
        let extStakes = max(0.0, min(1.0, emotionalStakes))
        if let ovr = userOverride {
            let forced = max(0, ovr)
            return (forced, forced <= 96 ? "system_1" : "system_2", 0.0, 0.0, 0.0, extStakes)
        }
        let q = query.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        guard !q.isEmpty else { return (0, "system_1", 0.0, 0.0, 0.0, extStakes) }
        let low = q.lowercased()
        let words = wordTokensWithApostrophe(low)
        if matchesRegex(casualShortRegex, in: q) && extStakes < 0.35 {
            return (0, "system_1", 0.05, 0.05, 0.02, extStakes)
        }
        let surpMarks = [
            "wait", "paradox", "contradict", "actually", "instead", "suddenly",
            "unexpected", "ironic", "ironically", "thought you", "turns out",
            "strange", "oddly", "weird", "flip", "reverse", "mismatch", "yet ",
            "even though", "still doesn't", "makes no sense",
        ]
        let ambMarks = [
            "maybe", "sort of", "kind of", "kinda", "i guess", "wonder", "depends",
            "feels like", "not sure", "hard to say", "hard to tell", "between the lines",
            "probably", "suppose", "almost", "quietly", "somehow", "something about",
            "or maybe", "don't know why", "just sitting here",
        ]
        let compMarks = [
            "should i", "tradeoff", "trade-off", "dilemma", "conflict", "compare",
            "analyze", "analysis", "explain why", "debug", "architect", "architecture",
            "proof", "derive", "theorem", "ethics", "ethical", "moral", "meaning",
            "regret", "grief", "forgive", "forgiveness", "betray", "quit", "stay or leave",
            "decide", "decision", "consequence", "principle", "assumption", "counterexample",
            "framework", "long-term", "tension", "balance", "hypothesis", "synthes",
        ]
        let stakeMarks = [
            "honest", "really think", "are you sure", "wrong", "disagree", "push back",
            "hurt", "scared", "afraid", "lost", "fired", "breakup", "divorce", "grief",
            "panic", "stuck", "risk", "deadline", "emergency", "serious", "truth",
            "regret", "apolog", "alone", "lonely", "burnout", "exhausted", "anxious",
            "promise", "trust", "guilt", "shame", "failing", "failed",
        ]

        let qToks = contentTokensApostrophe(q, limit: 28)
        let cToks = contentTokensApostrophe(recentContext, limit: 64)
        let novelty: Double
        if !qToks.isEmpty && !cToks.isEmpty {
            novelty = 1.0 - Double(qToks.intersection(cToks).count) / Double(max(1, qToks.count))
        } else if !qToks.isEmpty {
            novelty = 0.22
        } else {
            novelty = 0.0
        }
        let surpHits = surpMarks.filter { low.contains($0) }.count
        let ambHits = ambMarks.filter { low.contains($0) }.count
        let compHits = compMarks.filter { low.contains($0) }.count
        let stakeHits = stakeMarks.filter { low.contains($0) }.count
        let nQ = q.filter { $0 == "?" }.count
        let valMag = abs(estimateStreamValence(q))

        let surprise = max(0.0, min(1.0, 0.28 * novelty + min(0.72, Double(surpHits) * 0.28)))
        let elliptical = (q.contains("...") || (words.count <= 4 && q.hasSuffix("?"))) ? 0.32 : 0.0
        let ambiguity = max(0.0, min(1.0, min(0.65, Double(ambHits) * 0.26) + elliptical + (nQ == 1 && words.count <= 10 ? 0.14 : 0.0)))
        let clauses = q.reduce(0) { $0 + (($1 == ";" || $1 == ":" || $1 == "\n") ? 1 : 0) }
            + max(0, q.filter { $0 == "," }.count - 1)
            + max(0, q.filter { $0 == "." }.count - 1)
        let lenScore = max(0.0, min(1.0, Double(words.count - 8) / 48.0))
        let complexity = max(0.0, min(1.0,
            min(0.68, Double(compHits) * 0.24)
            + 0.30 * lenScore
            + min(0.25, Double(clauses) * 0.08)
            + min(0.20, Double(max(0, nQ - 1)) * 0.14)
        ))
        let stakes = max(extStakes, max(0.0, min(1.0, min(0.75, Double(stakeHits) * 0.26) + 0.22 * valMag)))

        let ironyHits = ironyMarkerRegexes.reduce(0) { acc, rx in
            let r = NSRange(q.startIndex..<q.endIndex, in: q)
            return acc + (rx.firstMatch(in: q, options: [], range: r) != nil ? 1 : 0)
        }
        let hasIronyPunct = q.contains { ".,;!-".contains($0) }
        let hasIronyContrast = matchesRegex(ironyContrastRegex, in: low)
        let hasIronyCue = ironyHits >= 1 && (hasIronyPunct || hasIronyContrast || words.count >= 3)

        let subtleShort = words.count <= 14 && compHits == 0 && stakes < 0.45 && surpHits <= 1
        let budget: Int
        if subtleShort && ambiguity < 0.28 && nQ == 0 && words.count <= 8 && extStakes < 0.30 && !hasIronyCue {
            budget = 0
        } else if subtleShort && (ambiguity >= 0.24 || nQ >= 1 || valMag >= 0.30 || surpHits == 1 || hasIronyCue) {
            budget = 96 // subtle_intuitive_pause
        } else {
            var drive = 0.40 * complexity + 0.28 * stakes + 0.20 * surprise + 0.07 * curF + 0.05 * ambiguity
            if (surpHits >= 1 && (compHits >= 1 || stakes >= 0.45)) || (compHits >= 2 && stakes >= 0.40) {
                drive += 0.22
            } else if compHits >= 2 {
                drive += 0.12
            }
            if words.count <= 10 && compHits == 0 && stakes < 0.35 && surpHits == 0 {
                drive = min(drive, 0.26)
            }
            if drive < 0.19 { budget = 0 }
            else if drive < 0.34 { budget = 96 }
            else if drive < 0.64 { budget = 384 }
            else { budget = 1024 }
        }
        return (budget, budget <= 96 ? "system_1" : "system_2", surprise, ambiguity, complexity, stakes)
    }

    private static let svgBlockRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "<svg\\b[^>]*/>|<svg\\b[\\s\\S]*?(?:</svg>|$)",
        options: [.caseInsensitive, .dotMatchesLineSeparators]
    )

    private static let fenceMarkupRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "```[ \\t]*(?:svg|xml)\\b",
        options: [.caseInsensitive]
    )

    private static let xmlnsAttrRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "\\bxmlns(?::[a-z0-9_-]+)?\\s*=\\s*(?:\"[^\"]*\"|'[^']*'|[^\\s>]+)",
        options: [.caseInsensitive]
    )

    private static let urlTagNoiseRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "\\b(?:(?:https?|ftp)://|www\\.)[^\\s<>\"')]+",
        options: [.caseInsensitive]
    )

    private static func stripMarkupAndUrlsForTags(_ s: String) -> String {
        guard !s.isEmpty else { return "" }
        var out = s
        func replaceAll(_ rx: NSRegularExpression?, in value: String) -> String {
            guard let rx = rx else { return value }
            let range = NSRange(value.startIndex..<value.endIndex, in: value)
            return rx.stringByReplacingMatches(in: value, options: [], range: range, withTemplate: " ")
        }
        let low = out.lowercased()
        if low.contains("<svg") {
            out = replaceAll(svgBlockRegex, in: out)
        }
        if out.contains("```") {
            out = replaceAll(fenceMarkupRegex, in: out)
        }
        if low.contains("xmlns") {
            out = replaceAll(xmlnsAttrRegex, in: out)
        }
        if out.contains("://") || low.contains("www.") {
            out = replaceAll(urlTagNoiseRegex, in: out)
        }
        return out
    }

    private static func extractSalientTags(
        text: String,
        thought: String,
        source: String,
        valence: Double,
        existingTags: String
    ) -> (merged: String, concepts: [String], emo: String) {
        var ordered: [String] = []
        var seen: Set<String> = []
        func add(_ t: String) {
            let clean = t.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if clean.isEmpty || seen.contains(clean) { return }
            seen.insert(clean)
            ordered.append(clean)
        }
        for part in existingTags.split(separator: ",") { add(String(part)) }
        let cleanTextForTags = stripMarkupAndUrlsForTags(text)
        let cleanThoughtForTags = stripMarkupAndUrlsForTags(thought)
        let blob = "\(cleanTextForTags) \(cleanThoughtForTags)".trimmingCharacters(in: .whitespacesAndNewlines)
        var concepts: [String] = []
        for tok in orderedTerms(blob) {
            let low = tok.lowercased()
            if low.count < 3 || extraTagStopwords.contains(low) || autobiographicalSources.contains(low) || low.allSatisfy(\.isNumber) { continue }
            concepts.append(low)
            add(low)
            if concepts.count >= 8 { break }
        }
        let lowBlob = blob.lowercased()
        let emo: String
        if ["paradox", "wonder", "mystery", "hypothesis", "why "].contains(where: { lowBlob.contains($0) }) {
            emo = "emo:curious"
        } else if ["conflict", "dilemma", "tension", "stuck", "disagree", "wrong"].contains(where: { lowBlob.contains($0) }) {
            emo = "emo:tension"
        } else if valence >= 0.25 {
            emo = "emo:pos"
        } else if valence <= -0.25 {
            emo = "emo:neg"
        } else {
            emo = ""
        }
        if !emo.isEmpty { add(emo) }
        if autobiographicalSources.contains(source) { add(source) }
        return (String(ordered.joined(separator: ",").prefix(320)), concepts, emo)
    }

    private typealias MemoryLinkRecord = (srcID: Int, dstID: Int, linkType: String, weight: Double, sharedKey: String, updatedTS: String)
    private typealias ReconRecord = (lastRecalledTS: String, recallCount: Int, recontextLinks: String)

    private static func intVal(_ raw: Any?) -> Int? {
        if let b = raw as? Bool { _ = b; return nil }
        if let i = raw as? Int { return i }
        if let n = raw as? NSNumber { return n.intValue }
        if let s = raw as? String, let i = Int(s.trimmingCharacters(in: .whitespacesAndNewlines)) { return i }
        return nil
    }

    private static func loadMemoryLinks(from payload: [String: Any]) -> [MemoryLinkRecord] {
        guard let rawLinks = payload["memory_links"] as? [Any] else { return [] }
        var out: [MemoryLinkRecord] = []
        out.reserveCapacity(rawLinks.count)
        for item in rawLinks {
            if let arr = item as? [Any], arr.count >= 6 {
                guard let s = intVal(arr[0]), let d = intVal(arr[1]) else { continue }
                let lt = (arr[2] as? String) ?? String(describing: arr[2])
                let w = clampVec(numVal(arr[3]) ?? 0.5, 0.1, 1.0)
                let sk = (arr[4] as? String) ?? String(describing: arr[4])
                let ts = (arr[5] as? String) ?? String(describing: arr[5])
                out.append((s, d, lt, w, String(sk.prefix(48)), ts))
            } else if let dict = item as? [String: Any] {
                guard let s = intVal(dict["src_id"]), let d = intVal(dict["dst_id"]) else { continue }
                let lt = (dict["link_type"] as? String) ?? "concept"
                let w = clampVec(numVal(dict["weight"]) ?? 0.5, 0.1, 1.0)
                let sk = (dict["shared_key"] as? String) ?? ""
                let ts = (dict["updated_ts"] as? String) ?? ""
                out.append((s, d, lt, w, String(sk.prefix(48)), ts))
            }
        }
        return out
    }

    private static func encodeMemoryLinks(_ links: [MemoryLinkRecord]) -> [[Any]] {
        links.map { lk in
            [lk.srcID, lk.dstID, lk.linkType, round3Vec(clampVec(lk.weight, 0.1, 1.0)), String(lk.sharedKey.prefix(48)), lk.updatedTS]
        }
    }

    private static func loadReconsolidationMap(from payload: [String: Any]) -> [Int: ReconRecord] {
        var out: [Int: ReconRecord] = [:]
        if let arr = payload["memory_reconsolidation"] as? [Any] {
            for item in arr {
                if let row = item as? [Any], row.count >= 4 {
                    guard let eid = intVal(row[0]), eid > 0 else { continue }
                    let ts = (row[1] as? String) ?? String(describing: row[1])
                    let cnt = intVal(row[2]) ?? 0
                    let links = (row[3] as? String) ?? String(describing: row[3])
                    out[eid] = (ts, cnt, String(links.prefix(320)))
                } else if let dict = item as? [String: Any] {
                    guard let eid = intVal(dict["entry_id"]), eid > 0 else { continue }
                    let ts = (dict["last_recalled_ts"] as? String) ?? ""
                    let cnt = intVal(dict["recall_count"]) ?? 0
                    let links = (dict["recontext_links"] as? String) ?? ""
                    out[eid] = (ts, cnt, String(links.prefix(320)))
                }
            }
        } else if let dict = payload["memory_reconsolidation"] as? [String: Any] {
            for (k, v) in dict {
                guard let eid = intVal(k), eid > 0, let rec = v as? [String: Any] else { continue }
                let ts = (rec["last_recalled_ts"] as? String) ?? ""
                let cnt = intVal(rec["recall_count"]) ?? 0
                let links = (rec["recontext_links"] as? String) ?? ""
                out[eid] = (ts, cnt, String(links.prefix(320)))
            }
        }
        return out
    }

    private static func encodeReconsolidation(_ map: [Int: ReconRecord]) -> [[Any]] {
        map.keys.sorted().compactMap { eid in
            guard let rec = map[eid] else { return nil }
            return [eid, rec.lastRecalledTS, rec.recallCount, String(rec.recontextLinks.prefix(320))]
        }
    }

    private static func autoLinkStreamEntry(
        entryID: Int,
        concepts: [String],
        emoTag: String,
        source: String,
        ts: String,
        stream: [[String: Any]],
        into payload: inout [String: Any]
    ) {
        guard entryID > 0 && (!concepts.isEmpty || !emoTag.isEmpty) else { return }
        let cSet = Set(concepts.map { $0.lowercased() })
        var scores: [(peerID: Int, weight: Double, type: String, key: String)] = []
        for prev in stream.reversed() {
            guard let pid = intVal(prev["id"]), pid > 0, pid != entryID else { continue }
            let pTags = Set(((prev["tags"] as? String) ?? "").split(separator: ",").map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }.filter { !$0.isEmpty })
            let shared = cSet.intersection(pTags).sorted()
            let emoMatch = !emoTag.isEmpty && pTags.contains(emoTag)
            if shared.isEmpty && !emoMatch { continue }
            let pSrc = (prev["source"] as? String) ?? ""
            let w = clampVec(0.36 + 0.16 * Double(shared.count) + (emoMatch ? 0.14 : 0.0) + (pSrc != source ? 0.04 : 0.0), 0.1, 1.0)
            let ltype = (emoMatch && shared.isEmpty) ? "emotion" : (shared.count >= 2 ? "theme" : "concept")
            scores.append((pid, w, ltype, shared.first ?? emoTag))
        }
        scores.sort { a, b in
            if a.weight != b.weight { return a.weight > b.weight }
            return a.peerID > b.peerID
        }
        guard !scores.isEmpty else { return }
        var links = loadMemoryLinks(from: payload)
        for item in scores.prefix(6) {
            let sID = min(entryID, item.peerID)
            let dID = max(entryID, item.peerID)
            let clampedW = clampVec(item.weight, 0.1, 1.0)
            if let idx = links.firstIndex(where: { $0.srcID == sID && $0.dstID == dID && $0.linkType == item.type }) {
                links[idx].weight = clampVec(max(links[idx].weight, clampedW), 0.1, 1.0)
                links[idx].updatedTS = ts
            } else {
                links.append((sID, dID, item.type, clampedW, String(item.key.prefix(48)), ts))
            }
        }
        payload["memory_links"] = encodeMemoryLinks(links)
    }

    private static func numVal(_ raw: Any?) -> Double? {
        if let d = raw as? Double { return d }
        if let n = raw as? NSNumber { return n.doubleValue }
        return nil
    }

    private static func round3Vec(_ v: Double) -> Double {
        (v * 1000.0).rounded() / 1000.0
    }

    private static func clampVec(_ v: Double, _ lo: Double = 0.0, _ hi: Double = 1.0) -> Double {
        guard v.isFinite else { return lo }
        return max(lo, min(hi, v))
    }

    public static func affectToVec6(_ raw: Any?) -> [Double]? {
        if let arr = raw as? [Any], arr.count == 6 {
            var vals: [Double] = []
            vals.reserveCapacity(6)
            for item in arr {
                guard let v = numVal(item), v.isFinite else { return nil }
                vals.append(v)
            }
            return [
                round3Vec(clampVec(vals[0])),
                round3Vec(clampVec(vals[1])),
                round3Vec(clampVec(vals[2])),
                round3Vec(clampVec(vals[3])),
                round3Vec(clampVec(vals[4])),
                round3Vec(clampVec(vals[5], -1.0, 1.0)),
            ]
        }
        guard let d = raw as? [String: Any] else { return nil }
        if d["da"] != nil && d["ne"] != nil {
            guard let da = numVal(d["da"]),
                  let ne = numVal(d["ne"]) else { return nil }
            let ht = numVal(d["serotonin_5ht"]) ?? numVal(d["5ht"]) ?? 0.58
            let ach = numVal(d["ach"]) ?? 0.56
            let oxt = numVal(d["oxt"]) ?? 0.42
            let val = numVal(d["valence_ema"]) ?? numVal(d["valence"]) ?? 0.0
            return [
                round3Vec(clampVec(da)),
                round3Vec(clampVec(ne)),
                round3Vec(clampVec(ht)),
                round3Vec(clampVec(ach)),
                round3Vec(clampVec(oxt)),
                round3Vec(clampVec(val, -1.0, 1.0)),
            ]
        }
        if d["seeking_curiosity"] != nil || d["curiosity"] != nil || d["energy"] != nil || d["tenderness"] != nil || d["skepticism"] != nil {
            let cur = clampVec(numVal(d["seeking_curiosity"]) ?? numVal(d["curiosity"]) ?? 0.50)
            let eng = clampVec(numVal(d["energy"]) ?? numVal(d["arousal"]) ?? 0.36)
            let ten = clampVec(numVal(d["tenderness"]) ?? 0.38)
            let res = clampVec(numVal(d["restlessness"]) ?? 0.18)
            let skp = clampVec(numVal(d["skepticism"]) ?? 0.28)
            let wnd = clampVec(numVal(d["wonder"]) ?? 0.28)
            let val = clampVec(numVal(d["valence"]) ?? 0.0, -1.0, 1.0)
            return [
                round3Vec(clampVec(0.20 + 0.58 * cur + 0.18 * wnd)),
                round3Vec(clampVec(0.16 + 0.62 * skp + 0.18 * eng)),
                round3Vec(clampVec(0.68 - 0.34 * res)),
                round3Vec(clampVec(0.32 + 0.48 * eng)),
                round3Vec(clampVec(0.14 + 0.76 * ten)),
                round3Vec(val),
            ]
        }
        return nil
    }

    public static func encodeAffectVec(_ raw: Any?) -> String {
        let vec: [Double]?
        if let s = raw as? String {
            let stripped = s.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !stripped.isEmpty,
                  let data = stripped.data(using: .utf8),
                  let parsed = try? JSONSerialization.jsonObject(with: data) else {
                return ""
            }
            vec = affectToVec6(parsed)
        } else {
            vec = affectToVec6(raw)
        }
        guard let v = vec,
              let data = try? JSONSerialization.data(withJSONObject: v, options: []),
              let json = String(data: data, encoding: .utf8) else {
            return ""
        }
        return String(json.prefix(128))
    }

    public static func parseAffectVec(_ raw: Any?) -> [Double]? {
        if let s = raw as? String {
            let stripped = s.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !stripped.isEmpty,
                  let data = stripped.data(using: .utf8),
                  let parsed = try? JSONSerialization.jsonObject(with: data) else {
                return nil
            }
            return affectToVec6(parsed)
        }
        return affectToVec6(raw)
    }

    public static func denseCosineCentered(_ a: [Double], _ b: [Double]) -> Double {
        guard a.count == 6, b.count == 6 else { return 0.0 }
        let ca = [a[0] - 0.5, a[1] - 0.5, a[2] - 0.5, a[3] - 0.5, a[4] - 0.5, a[5]]
        let cb = [b[0] - 0.5, b[1] - 0.5, b[2] - 0.5, b[3] - 0.5, b[4] - 0.5, b[5]]
        let na = sqrt(ca.reduce(0.0) { $0 + $1 * $1 })
        let nb = sqrt(cb.reduce(0.0) { $0 + $1 * $1 })
        guard na >= 1e-9, nb >= 1e-9 else { return 0.0 }
        let dot = zip(ca, cb).reduce(0.0) { $0 + $1.0 * $1.1 }
        return max(-1.0, min(1.0, dot / (na * nb)))
    }

    private static func affectResonanceBonus(entry: [String: Any], affect: SomaticState?) -> Double {
        guard let a = affect else { return 0.0 }
        let mVal = clampVec(numVal(entry["valence"]) ?? 0.0, -1.0, 1.0)
        let tags = ((entry["tags"] as? String) ?? "").lowercased()
        let src = ((entry["source"] as? String) ?? "").lowercased()
        let txt = ((entry["text"] as? String) ?? "")
        var bonus = 0.0
        if a.valence * mVal > 0.04 {
            bonus += min(0.10, abs(a.valence * mVal) * 0.16)
        } else if a.valence * mVal < -0.06 {
            bonus -= min(0.04, abs(a.valence * mVal) * 0.06)
        }
        if (a.seekingCuriosity >= 0.58 || a.wonder >= 0.52) && (tags.contains("emo:curious") || tags.contains("rem_dream") || txt.contains("?")) {
            bonus += 0.06 * max(a.seekingCuriosity, a.wonder)
        }
        if a.skepticism >= 0.50 && (tags.contains("emo:tension") || matchesRegex(skepticCueRegex, in: txt)) {
            bonus += 0.08 * a.skepticism
        }
        if a.tenderness >= 0.55 && (src == "diary" || src == "memo" || tags.contains("emo:pos") || tags.contains("emo:neg")) {
            bonus += 0.07 * a.tenderness
        }
        if a.restlessness >= 0.50 && (src == "rsi_log" || src == "study_log" || src == "idle_log") {
            bonus += 0.05 * a.restlessness
        }
        if let mVec = parseAffectVec(entry["affect_vec_json"]),
           let aVec = affectToVec6(a.toDict()) {
            let cosSim = denseCosineCentered(aVec, mVec)
            bonus += max(-0.04, min(0.08, cosSim * 0.08))
        }
        return max(-0.04, min(0.24, (bonus * 10000.0).rounded() / 10000.0))
    }

    public static var reconFlushHandler: (() -> Void)?

    public static func flushReconsolidation() {
        reconFlushHandler?()
    }

    public static func recordReconsolidation(
        forHits hits: [(id: Int, path: String)],
        cue: String,
        into payload: inout [String: Any],
        flush: Bool = false,
        onFlush: (() -> Void)? = nil,
        now: Date = Date()
    ) {
        guard !hits.isEmpty else { return }
        let stamp = nowUTCString()
        var recon = loadReconsolidationMap(from: payload)
        let cleanCue = String(cue.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().prefix(36))
        var touched = false
        for item in hits {
            guard item.id > 0 else { continue }
            var rec = recon[item.id] ?? (lastRecalledTS: "", recallCount: 0, recontextLinks: "")
            let cnt = rec.recallCount + 1
            var links = rec.recontextLinks.split(separator: ",").map(String.init).filter { !$0.isEmpty }
            let note = item.path.isEmpty ? cleanCue : item.path
            if !note.isEmpty && !links.contains(note) { links.append(note) }
            rec.lastRecalledTS = stamp
            rec.recallCount = cnt
            rec.recontextLinks = String(links.suffix(8).joined(separator: ",").prefix(320))
            recon[item.id] = rec
            touched = true
        }
        if touched {
            payload["memory_reconsolidation"] = encodeReconsolidation(recon)
            if flush {
                if let cb = onFlush {
                    cb()
                } else {
                    flushReconsolidation()
                }
            }
        }
    }

    private struct ScoredRecallCandidate {
        var id: Int
        var rawSource: String
        var score: Double
        var hit: MemoryHit
        var tokens: Set<String>
        var path: String
        var hop: Int
    }

    private static func ebbinghausRetention(tsRaw: String?, salience: Double, valence: Double, now: Date) -> Double {
        guard let dt = parseTimestamp(tsRaw) else { return 0.35 }
        let ageH = max(0.0, now.timeIntervalSince(dt) / 3600.0)
        let stabilityH = 72.0 + 168.0 * clampVec(salience, 0.1, 1.0) + 96.0 * min(1.0, abs(valence))
        return exp(-ageH / stabilityH)
    }

    private static func scoreDirectRecallCandidates(
        query: String,
        currentConvID: String,
        stream: [[String: Any]],
        curAffect: SomaticState?,
        recon: [Int: ReconRecord],
        normExcludes: Set<String>,
        now: Date
    ) -> (direct: [ScoredRecallCandidate], seedActs: [Int: Double]) {
        let qClean = query.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        let qTerms = orderedTerms(qClean)
        let qTokens = Set(qTerms)
        guard !qTokens.isEmpty else { return ([], [:]) }
        let qBigrams = bigrams(qTerms)
        let qChar4 = char4Grams(qTerms)
        let qVal = estimateStreamValence(qClean)

        var df: [String: Int] = [:]
        var docs: [(entry: [String: Any], tokens: Set<String>, bgs: Set<String>, c4: Set<String>, text: String, tf: [String: Int], docLen: Int)] = []
        for entry in stream {
            let rawText = (entry["text"] as? String) ?? ""
            let collapsed = rawText.split(whereSeparator: \.isWhitespace).joined(separator: " ")
            let low = collapsed.lowercased()
            if collapsed.isEmpty || normExcludes.contains(low) { continue }
            let thought = (entry["thought"] as? String) ?? ""
            let blob = thought.isEmpty ? collapsed : "\(collapsed) \(thought)"
            let dTerms = orderedTerms(blob)
            let dToks = Set(dTerms)
            if dToks.isEmpty { continue }
            let shared = qTokens.intersection(dToks)
            let dChar4 = char4Grams(dTerms)
            let c4Overlap = qChar4.isEmpty ? 0.0 : Double(qChar4.intersection(dChar4).count) / Double(max(1, qChar4.count))
            if shared.isEmpty && c4Overlap < 0.25 { continue }
            var tf: [String: Int] = [:]
            for t in dTerms { tf[t, default: 0] += 1 }
            for tok in shared { df[tok, default: 0] += 1 }
            docs.append((entry, dToks, bigrams(dTerms), dChar4, collapsed, tf, dTerms.count))
        }
        guard !docs.isEmpty else { return ([], [:]) }

        let nDocs = Double(max(1, stream.count))
        let avgDL = max(1.0, Double(docs.reduce(0) { $0 + $1.docLen }) / Double(max(1, docs.count)))
        let k1 = 1.2
        let b = 0.75
        var rawBM25: [Double] = []
        rawBM25.reserveCapacity(docs.count)
        for doc in docs {
            let shared = qTokens.intersection(doc.tokens)
            var bm = 0.0
            let lenNorm = 1.0 - b + b * (Double(doc.docLen) / avgDL)
            for tok in shared {
                let dft = Double(df[tok] ?? 1)
                let idf = log((nDocs - dft + 0.5) / (dft + 0.5) + 1.0)
                let freq = Double(doc.tf[tok] ?? 0)
                bm += idf * (freq * (k1 + 1.0)) / (freq + k1 * lenNorm)
            }
            rawBM25.append(bm)
        }
        let maxBM = rawBM25.max() ?? 0.0

        var direct: [ScoredRecallCandidate] = []
        var seedActs: [Int: Double] = [:]
        for (i, doc) in docs.enumerated() {
            let bmNorm = maxBM > 1e-9 ? (rawBM25[i] / maxBM) : 0.0
            let bgSim = qBigrams.isEmpty ? 0.0 : Double(qBigrams.intersection(doc.bgs).count) / Double(max(1, qBigrams.count))
            let c4Sim = qChar4.isEmpty ? 0.0 : Double(qChar4.intersection(doc.c4).count) / Double(max(1, qChar4.count))
            let semSim = max(bgSim, 0.55 * bgSim + 0.45 * c4Sim)
            let exactHits = qTokens.intersection(doc.tokens).count

            let src = normalizeStreamSource((doc.entry["source"] as? String) ?? "chat")
            let speaker = (doc.entry["speaker"] as? String) ?? src
            let tsRaw = doc.entry["ts"] as? String
            let sal = clampVec(numVal(doc.entry["salience"]) ?? 0.5, 0.1, 1.0)
            let val = clampVec(numVal(doc.entry["valence"]) ?? 0.0, -1.0, 1.0)
            let retention = ebbinghausRetention(tsRaw: tsRaw, salience: sal, valence: val, now: now)
            let valCongruence = (qVal * val > 0.04) ? 0.08 : 0.0
            let affRes = affectResonanceBonus(entry: doc.entry, affect: curAffect)
            let convID = (doc.entry["conv_id"] as? String) ?? ""
            let isCross = (src != "chat") || (!currentConvID.isEmpty && convID != currentConvID)
            var rawScore = 0.40 * bmNorm + 0.32 * semSim + 0.16 * retention
                + 0.10 * abs(val) + 0.12 * sal + valCongruence + affRes + (isCross ? 0.06 : 0.0)
            if exactHits >= 2 {
                rawScore += min(0.14, 0.04 * Double(exactHits))
            }
            let eid = intVal(doc.entry["id"]) ?? 0
            let lastRecTs = recon[eid]?.lastRecalledTS ?? ""
            let cooldownPen = recallCooldownPenalty(lastRecalledTs: lastRecTs, now: now)
            let score = max(0.0, rawScore - cooldownPen)
            if eid > 0 {
                seedActs[eid] = max(seedActs[eid] ?? 0.0, score)
            }

            let rel = relativeTimeLabel(from: tsRaw, source: src, now: now)
            let excerpt = doc.text.count > 200 ? String(doc.text.prefix(197)) + "..." : doc.text
            let hit = MemoryHit(source: rel, text: "\(speaker): \(excerpt)", score: score)
            direct.append(ScoredRecallCandidate(
                id: eid,
                rawSource: src,
                score: score,
                hit: hit,
                tokens: doc.tokens,
                path: "direct",
                hop: 0
            ))
        }
        direct.sort { a, b in
            if a.score != b.score { return a.score > b.score }
            return a.id > b.id
        }
        return (direct, seedActs)
    }

    private static func selectBoundedHits(
        _ candidates: [ScoredRecallCandidate],
        limit: Int,
        charCap: Int
    ) -> [ScoredRecallCandidate] {
        var out: [ScoredRecallCandidate] = []
        var chosenToks: [Set<String>] = []
        var usedChars = 0
        for cand in candidates {
            if out.count >= limit { break }
            if chosenToks.contains(where: { jaccard(cand.tokens, $0) >= 0.72 }) { continue }
            var chosen = cand
            var lineLen = chosen.hit.source.count + chosen.hit.text.count + 8
            if out.isEmpty && lineLen > charCap {
                let overhead = chosen.hit.source.count + 8
                let maxBody = max(20, charCap - overhead)
                if chosen.hit.text.count > maxBody {
                    chosen.hit.text = String(chosen.hit.text.prefix(max(8, maxBody - 3))) + "..."
                    lineLen = overhead + chosen.hit.text.count
                }
            } else if !out.isEmpty && usedChars + lineLen > charCap {
                continue
            }
            out.append(chosen)
            chosenToks.append(cand.tokens)
            usedChars += lineLen
        }
        return out
    }

    public static func associativeRecallDetailed(
        query: String,
        currentConvID: String = "",
        in payload: [String: Any],
        maxItems: Int = 4,
        maxChars: Int = 900,
        excludeTexts: Set<String> = [],
        gamma: Double = 0.45,
        useHippoRAG: Bool = true,
        flush: Bool = false,
        now: Date = Date()
    ) -> (hits: [MemoryHit], recalledMeta: [(id: Int, path: String, hop: Int, rawSource: String)]) {
        let qClean = query.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        guard qClean.count >= 2 else { return ([], []) }
        let stream = (payload["autobiographical_stream"] as? [[String: Any]]) ?? []
        guard !stream.isEmpty else { return ([], []) }

        let lim = max(1, min(5, maxItems))
        let charCap = max(120, maxChars)
        let qVal = estimateStreamValence(qClean)
        var normExcludes = Set(excludeTexts.map { $0.split(whereSeparator: \.isWhitespace).joined(separator: " ").lowercased() })
        normExcludes.insert(qClean.lowercased())

        let curAffect = (payload["somatic_state"] != nil) ? loadSomaticState(from: payload, now: now) : nil
        let recon = loadReconsolidationMap(from: payload)
        let directPack = scoreDirectRecallCandidates(
            query: qClean,
            currentConvID: currentConvID,
            stream: stream,
            curAffect: curAffect,
            recon: recon,
            normExcludes: normExcludes,
            now: now
        )
        let directCands = directPack.direct
        let seedActs = directPack.seedActs

        let byID: [Int: [String: Any]] = Dictionary(stream.compactMap { e -> (Int, [String: Any])? in
            guard let eid = intVal(e["id"]), eid > 0 else { return nil }
            return (eid, e)
        }, uniquingKeysWith: { _, last in last })

        var indirectMap: [Int: (act: Double, path: String, hop: Int)] = [:]
        let links = loadMemoryLinks(from: payload)
        let g = clampVec(gamma, 0.05, 0.95)
        if !links.isEmpty && !seedActs.isEmpty {
            let seedIDs = seedActs.keys.sorted { a, b in
                let sa = seedActs[a] ?? 0.0
                let sb = seedActs[b] ?? 0.0
                if sa != sb { return sa > sb }
                return a > b
            }.prefix(10)
            let seedSet = Set(seedIDs)
            var hop1: [Int: (act: Double, path: String)] = [:]
            for lk in links {
                let w = clampVec(lk.weight, 0.1, 1.0)
                if seedSet.contains(lk.srcID), seedActs[lk.dstID] == nil, let sa = seedActs[lk.srcID] {
                    let p = sa * g * w
                    if p > (hop1[lk.dstID]?.act ?? 0.0) {
                        let lbl = lk.sharedKey.isEmpty ? "1-hop \(lk.linkType)" : "1-hop \(lk.linkType):\(lk.sharedKey)"
                        hop1[lk.dstID] = (p, lbl)
                    }
                } else if seedSet.contains(lk.dstID), seedActs[lk.srcID] == nil, let da = seedActs[lk.dstID] {
                    let p = da * g * w
                    if p > (hop1[lk.srcID]?.act ?? 0.0) {
                        let lbl = lk.sharedKey.isEmpty ? "1-hop \(lk.linkType)" : "1-hop \(lk.linkType):\(lk.sharedKey)"
                        hop1[lk.srcID] = (p, lbl)
                    }
                }
            }
            for (eid, info) in hop1 {
                indirectMap[eid] = (info.act, info.path, 1)
            }
            let topH1 = hop1.keys.sorted { a, b in
                let aa = hop1[a]?.act ?? 0.0
                let ab = hop1[b]?.act ?? 0.0
                if aa != ab { return aa > ab }
                return a > b
            }.prefix(8)
            for h1ID in topH1 {
                guard let h1Info = hop1[h1ID] else { continue }
                let prevKey: String
                if let colon = h1Info.path.firstIndex(of: ":") {
                    prevKey = String(h1Info.path[h1Info.path.index(after: colon)...])
                } else {
                    prevKey = String(h1ID)
                }
                for lk in links {
                    let target = (lk.srcID == h1ID) ? lk.dstID : ((lk.dstID == h1ID) ? lk.srcID : -1)
                    if target <= 0 || seedActs[target] != nil || hop1[target] != nil { continue }
                    let w = clampVec(lk.weight, 0.1, 1.0)
                    let p = h1Info.act * g * w
                    if p > (indirectMap[target]?.act ?? 0.0) {
                        let lbl = lk.sharedKey.isEmpty ? "2-hop \(lk.linkType)" : "2-hop \(prevKey)->\(lk.sharedKey)"
                        indirectMap[target] = (p, lbl, 2)
                    }
                }
            }
        }

        var indirectCands: [ScoredRecallCandidate] = []
        var indByID: [Int: Int] = [:]
        for eid in indirectMap.keys.sorted() {
            guard let info = indirectMap[eid], info.act >= 0.06, let e = byID[eid] else { continue }
            let rawTxt = ((e["text"] as? String) ?? "").split(whereSeparator: \.isWhitespace).joined(separator: " ")
            if rawTxt.isEmpty || normExcludes.contains(rawTxt.lowercased()) { continue }
            let src = normalizeStreamSource((e["source"] as? String) ?? "chat")
            let sp = (e["speaker"] as? String) ?? src
            let sal = clampVec(numVal(e["salience"]) ?? 0.5, 0.1, 1.0)
            let val = clampVec(numVal(e["valence"]) ?? 0.0, -1.0, 1.0)
            let ret = ebbinghausRetention(tsRaw: e["ts"] as? String, salience: sal, valence: val, now: now)
            let valCongruence = (qVal * val > 0.04) ? 0.06 : 0.0
            let affRes = affectResonanceBonus(entry: e, affect: curAffect)
            let lastRecTs = recon[eid]?.lastRecalledTS ?? ""
            let cooldownPen = recallCooldownPenalty(lastRecalledTs: lastRecTs, now: now)
            let indScore = max(0.0, 0.62 * info.act + 0.14 * ret + 0.10 * sal + 0.06 * abs(val) + valCongruence + affRes - cooldownPen)
            let rel = relativeTimeLabel(from: e["ts"] as? String, source: src, now: now)
            let ex = rawTxt.count > 200 ? String(rawTxt.prefix(197)) + "..." : rawTxt
            let docToks = Set(orderedTerms(rawTxt))
            indByID[eid] = indirectCands.count
            indirectCands.append(ScoredRecallCandidate(
                id: eid,
                rawSource: src,
                score: indScore,
                hit: MemoryHit(source: rel, text: "\(sp): \(ex)", score: indScore),
                tokens: docToks,
                path: info.path,
                hop: info.hop
            ))
        }

        // Sparse Forward Push HippoRAG PPR blending for 3-hop+ indirect associative recall.
        if useHippoRAG && stream.count >= 2 {
            var hippoSeeds = HippoRAGPPR.extractConcepts(qClean)
            if hippoSeeds.isEmpty {
                hippoSeeds = orderedTerms(qClean).filter { $0.count >= 3 && !autobiographicalSources.contains($0) }
            }
            if !hippoSeeds.isEmpty {
                var reconSimple: [Int: (lastRecalledTS: String, recallCount: Int)] = [:]
                for (eid, rec) in recon {
                    reconSimple[eid] = (rec.lastRecalledTS, rec.recallCount)
                }
                let hippoGraph = HippoRAGPPR.HippoRAGGraph.fromAutobiographicalRows(
                    episodes: stream,
                    memoryLinks: payload["memory_links"] as? [Any],
                    reconsolidation: reconSimple,
                    now: now,
                    alpha: HippoRAGPPR.defaultAlpha
                )
                let pprHits = hippoGraph.recall(
                    seedConcepts: hippoSeeds,
                    topK: max(12, lim * 3),
                    method: "push",
                    excludeEpisodes: Set(seedActs.keys),
                    excludeDirectOverlap: true,
                    eps: HippoRAGPPR.defaultEps,
                    applyScoreCooldown: true
                )
                let maxPPR = pprHits.map(\.score).max() ?? 0.0
                if maxPPR >= 1e-5 {
                    let denom = max(maxPPR, 0.015)
                    for (zeroIdx, pprHit) in pprHits.enumerated() {
                        let rankIdx = zeroIdx + 1
                        let eid = pprHit.episodeID
                        if seedActs[eid] != nil || pprHit.score <= 0.0 { continue }
                        let pprNorm = min(1.0, pprHit.score / denom)
                        if let existingIdx = indByID[eid] {
                            let blended = max(0.0, ((indirectCands[existingIdx].score + 0.22 * pprNorm) * 10000.0).rounded() / 10000.0)
                            indirectCands[existingIdx].score = blended
                            indirectCands[existingIdx].hit.score = blended
                            continue
                        }
                        guard let e = byID[eid] else { continue }
                        let rawTxt = ((e["text"] as? String) ?? "").split(whereSeparator: \.isWhitespace).joined(separator: " ")
                        if rawTxt.isEmpty || normExcludes.contains(rawTxt.lowercased()) { continue }
                        let src = normalizeStreamSource((e["source"] as? String) ?? "chat")
                        let sp = (e["speaker"] as? String) ?? src
                        let sal = clampVec(numVal(e["salience"]) ?? 0.5, 0.1, 1.0)
                        let val = clampVec(numVal(e["valence"]) ?? 0.0, -1.0, 1.0)
                        let synTag = clampVec(numVal(e["synaptic_tag"]) ?? 0.0, 0.0, 1.0)
                        let ret = ebbinghausRetention(tsRaw: e["ts"] as? String, salience: sal, valence: val, now: now)
                        let valCongruence = (qVal * val > 0.04) ? 0.06 : 0.0
                        let affRes = affectResonanceBonus(entry: e, affect: curAffect)
                        let lastRecTs = recon[eid]?.lastRecalledTS ?? ""
                        let cooldownPen = recallCooldownPenalty(lastRecalledTs: lastRecTs, now: now)
                        let hippoAct = 0.45 * pprNorm
                        let indScore = max(0.0,
                            0.62 * hippoAct
                            + 0.14 * ret
                            + 0.10 * sal
                            + 0.10 * synTag
                            + 0.06 * abs(val)
                            + valCongruence
                            + affRes
                            - cooldownPen
                        )
                        let rel = relativeTimeLabel(from: e["ts"] as? String, source: src, now: now)
                        let ex = rawTxt.count > 200 ? String(rawTxt.prefix(197)) + "..." : rawTxt
                        let docToks = Set(orderedTerms(rawTxt))
                        indByID[eid] = indirectCands.count
                        indirectCands.append(ScoredRecallCandidate(
                            id: eid,
                            rawSource: src,
                            score: indScore,
                            hit: MemoryHit(source: rel, text: "\(sp): \(ex)", score: indScore),
                            tokens: docToks,
                            path: "hipporag-ppr(r\(rankIdx))",
                            hop: 3
                        ))
                    }
                }
            }
        }

        indirectCands.sort { a, b in
            if a.score != b.score { return a.score > b.score }
            return a.id > b.id
        }

        var merged: [ScoredRecallCandidate] = []
        var seenIDs: Set<Int> = []
        let directCap = (!indirectCands.isEmpty && lim >= 3) ? max(1, lim - 1) : lim
        for item in directCands.prefix(directCap) {
            merged.append(item)
            if item.id > 0 { seenIDs.insert(item.id) }
        }
        for item in indirectCands {
            if item.id > 0 && seenIDs.contains(item.id) { continue }
            merged.append(item)
            if item.id > 0 { seenIDs.insert(item.id) }
        }
        for item in directCands.dropFirst(directCap) {
            if item.id > 0 && seenIDs.contains(item.id) { continue }
            merged.append(item)
            if item.id > 0 { seenIDs.insert(item.id) }
        }

        let selected = selectBoundedHits(merged, limit: lim, charCap: charCap)
        if flush && !selected.isEmpty {
            flushReconsolidation()
        }
        return (
            selected.map(\.hit),
            selected.map { (id: $0.id, path: $0.path, hop: $0.hop, rawSource: $0.rawSource) }
        )
    }

    public static func associativeRecallWithMeta(
        query: String,
        currentConvID: String = "",
        in payload: [String: Any],
        maxItems: Int = 4,
        maxChars: Int = 900,
        excludeTexts: Set<String> = [],
        gamma: Double = 0.45,
        flush: Bool = false,
        now: Date = Date()
    ) -> (hits: [MemoryHit], recalledMeta: [(id: Int, path: String, hop: Int)]) {
        let res = associativeRecallDetailed(
            query: query,
            currentConvID: currentConvID,
            in: payload,
            maxItems: maxItems,
            maxChars: maxChars,
            excludeTexts: excludeTexts,
            gamma: gamma,
            useHippoRAG: true,
            flush: flush,
            now: now
        )
        return (res.hits, res.recalledMeta.map { (id: $0.id, path: $0.path, hop: $0.hop) })
    }

    /// Passive cue-triggered associative recall returning `(id, hit)` pairs directly.
    public static func associativeRecallForTurnWithIDs(
        query: String,
        currentConvID: String = "",
        in payload: [String: Any],
        maxItems: Int = 4,
        maxChars: Int = 900,
        excludeTexts: Set<String> = [],
        flush: Bool = false,
        now: Date = Date()
    ) -> [(id: Int, hit: MemoryHit)] {
        let qClean = query.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        let stream = (payload["autobiographical_stream"] as? [[String: Any]]) ?? []
        guard !qClean.isEmpty, !stream.isEmpty else { return [] }
        let lim = max(1, min(5, maxItems))
        let charCap = max(120, maxChars)
        var normExcludes = Set(excludeTexts.map { $0.split(whereSeparator: \.isWhitespace).joined(separator: " ").lowercased() })
        normExcludes.insert(qClean.lowercased())
        let curAffect = (payload["somatic_state"] != nil) ? loadSomaticState(from: payload, now: now) : nil
        let recon = loadReconsolidationMap(from: payload)
        let pack = scoreDirectRecallCandidates(
            query: qClean,
            currentConvID: currentConvID,
            stream: stream,
            curAffect: curAffect,
            recon: recon,
            normExcludes: normExcludes,
            now: now
        )
        let selected = selectBoundedHits(pack.direct, limit: lim, charCap: charCap)
        if flush && !selected.isEmpty {
            flushReconsolidation()
        }
        return selected.map { (id: $0.id, hit: $0.hit) }
    }

    /// Passive cue-triggered associative recall with mood-congruent affective resonance.
    public static func associativeRecallForTurn(
        query: String,
        currentConvID: String = "",
        in payload: [String: Any],
        maxItems: Int = 4,
        maxChars: Int = 900,
        excludeTexts: Set<String> = [],
        flush: Bool = false,
        now: Date = Date()
    ) -> [MemoryHit] {
        associativeRecallForTurnWithIDs(
            query: query,
            currentConvID: currentConvID,
            in: payload,
            maxItems: maxItems,
            maxChars: maxChars,
            excludeTexts: excludeTexts,
            flush: flush,
            now: now
        ).map(\.hit)
    }

    /// Deliberate cross-thread, source-filtered, date-range archival search with +-window turn context.
    public static func recallAnyLog(
        query: String = "",
        source: String = "",
        dateFrom: String = "",
        dateTo: String = "",
        convID: String = "",
        window: Int = 0,
        limit: Int = 8,
        in payload: [String: Any],
        now: Date = Date()
    ) -> String {
        let stream = (payload["autobiographical_stream"] as? [[String: Any]]) ?? []
        guard !stream.isEmpty else { return "" }
        let lim = max(1, min(30, limit))
        let win = max(0, min(5, window))
        var qClean = query.trimmingCharacters(in: .whitespacesAndNewlines)

        let rawSrcParts = source.split(separator: ",")
            .map { String($0).trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        let hasSrcFilter = !rawSrcParts.isEmpty
        var srcSet: Set<String> = []
        for part in rawSrcParts {
            if let norm = normalizeStreamSourceOrNil(part), autobiographicalSources.contains(norm) {
                srcSet.insert(norm)
            }
        }
        if hasSrcFilter && srcSet.isEmpty {
            return ""
        }

        if !srcSet.isEmpty && !qClean.isEmpty {
            let qStripLow = qClean.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
            let genericSrcQueries: Set<String> = [
                "idle", "idle log", "idle logs", "idle_log", "idle mode",
                "idle study", "idle receipt", "idle receipts",
                "study", "study log", "study logs", "study_log",
                "study receipt", "study receipts", "study session", "study sessions",
                "rsi", "rsi log", "rsi logs", "rsi_log",
                "diary", "tool", "tool log", "tool_log", "memo", "chat",
                "recent", "latest", "all", "*",
                "insight", "insights", "takeaway", "takeaways",
                "wander", "wandering", "wanderings",
                "sleep", "rem", "dream", "dreams", "reflection", "reflections",
            ]
            let genericSrcTokens: Set<String> = [
                "idle", "study", "rsi", "diary", "tool", "memo", "chat",
                "log", "logs", "receipt", "receipts", "session", "sessions",
                "mode", "recent", "latest", "check", "my", "own", "past",
                "history", "summary", "today", "all", "show", "list", "entries",
                "insight", "insights", "takeaway", "takeaways",
                "wander", "wandering", "wanderings",
                "sleep", "rem", "dream", "dreams", "reflection", "reflections",
            ]
            let rawTokens = qStripLow.split(whereSeparator: { !$0.isLetter && !$0.isNumber && $0 != "_" }).map(String.init)
            if genericSrcQueries.contains(qStripLow)
                || srcSet.contains(qStripLow)
                || (!rawTokens.isEmpty && rawTokens.allSatisfy { genericSrcTokens.contains($0) }) {
                qClean = ""
            }
        }
        let qLow = qClean.lowercased()
        let qTerms = orderedTermsAllowStopwords(qClean, limit: 12)
        let qTokens = Set(qTerms)

        let dayLo = resolveDateExpression(dateFrom, now: now)
        let dayHi = resolveDateExpression(dateTo, now: now)
        let cidFilter = convID.trimmingCharacters(in: .whitespacesAndNewlines)

        var filtered: [(idx: Int, entry: [String: Any], id: Int, turnIdx: Int, textLow: String, thoughtLow: String, tagsLow: String, tf: [String: Double], docLen: Double)] = []
        var df: [String: Int] = [:]
        for (idx, entry) in stream.enumerated() {
            let src = normalizeStreamSource((entry["source"] as? String) ?? "idle_log")
            if hasSrcFilter && !srcSet.contains(src) { continue }
            let day = String(((entry["day"] as? String) ?? (entry["ts"] as? String) ?? "").prefix(10))
            if let lo = dayLo, day < lo { continue }
            if let hi = dayHi, day > hi { continue }
            let cid = (entry["conv_id"] as? String) ?? ""
            if !cidFilter.isEmpty && cid != cidFilter { continue }

            let eid = intVal(entry["id"]) ?? (idx + 1)
            let tIdx = intVal(entry["turn_idx"]) ?? -1
            let textLow = ((entry["text"] as? String) ?? "").lowercased()
            let thoughtLow = ((entry["thought"] as? String) ?? "").lowercased()
            let tagsLow = ((entry["tags"] as? String) ?? "").lowercased()

            var tf: [String: Double] = [:]
            var docLen = 0.0
            if !qClean.isEmpty {
                let textToks = textLow.split(whereSeparator: { !$0.isLetter && !$0.isNumber && $0 != "_" }).map(String.init)
                let thoughtToks = thoughtLow.split(whereSeparator: { !$0.isLetter && !$0.isNumber && $0 != "_" }).map(String.init)
                let tagToks = tagsLow.split(whereSeparator: { !$0.isLetter && !$0.isNumber && $0 != "_" }).map(String.init)
                for t in textToks where t.count >= 2 { tf[t, default: 0.0] += 3.0; docLen += 3.0 }
                for t in thoughtToks where t.count >= 2 { tf[t, default: 0.0] += 1.0; docLen += 1.0 }
                for t in tagToks where t.count >= 2 { tf[t, default: 0.0] += 1.5; docLen += 1.5 }
                for qt in qTokens where (tf[qt] ?? 0.0) > 0.0 {
                    df[qt, default: 0] += 1
                }
            }
            filtered.append((idx, entry, eid, tIdx, textLow, thoughtLow, tagsLow, tf, docLen))
        }
        guard !filtered.isEmpty else { return "" }

        var matches: [(score: Double, idx: Int, id: Int, turnIdx: Int, entry: [String: Any])] = []
        if !qClean.isEmpty {
            let nDocs = Double(max(1, filtered.count))
            let avgDL = max(1.0, filtered.reduce(0.0) { $0 + $1.docLen } / nDocs)
            let k1 = 1.2
            let b = 0.75
            var rawScored: [(bm: Double, exactHits: Int, exactPhrase: Bool, row: (idx: Int, entry: [String: Any], id: Int, turnIdx: Int, textLow: String, thoughtLow: String, tagsLow: String, tf: [String: Double], docLen: Double))] = []
            var maxBM = 0.0
            for item in filtered {
                var bm = 0.0
                var exactHits = 0
                let lenNorm = 1.0 - b + b * (item.docLen / avgDL)
                for qt in qTokens {
                    let freq = item.tf[qt] ?? 0.0
                    guard freq > 0.0 else { continue }
                    exactHits += 1
                    let dft = Double(df[qt] ?? 1)
                    let idf = log((nDocs - dft + 0.5) / (dft + 0.5) + 1.0)
                    bm += idf * (freq * (k1 + 1.0)) / (freq + k1 * lenNorm)
                }
                let exactPhrase = item.textLow.contains(qLow) || item.thoughtLow.contains(qLow) || item.tagsLow.contains(qLow)
                if exactHits == 0 && !exactPhrase { continue }
                if bm > maxBM { maxBM = bm }
                rawScored.append((bm, exactHits, exactPhrase, item))
            }
            for item in rawScored {
                let bmNorm = maxBM > 1e-9 ? (item.bm / maxBM) : 0.0
                let exactBonus = item.exactHits >= 2 ? min(0.14, 0.04 * Double(item.exactHits)) : 0.0
                let phraseBonus = item.exactPhrase ? 0.25 : 0.0
                let score = bmNorm + exactBonus + phraseBonus
                matches.append((score, item.row.idx, item.row.id, item.row.turnIdx, item.row.entry))
            }
            matches.sort { a, b in
                if a.score != b.score { return a.score > b.score }
                if a.id != b.id { return a.id > b.id }
                return a.idx > b.idx
            }
        } else if !cidFilter.isEmpty {
            matches = filtered.map { (0.0, $0.idx, $0.id, $0.turnIdx, $0.entry) }
            matches.sort { a, b in
                if a.turnIdx != b.turnIdx { return a.turnIdx < b.turnIdx }
                if a.id != b.id { return a.id < b.id }
                return a.idx < b.idx
            }
        } else {
            matches = filtered.map { (0.0, $0.idx, $0.id, $0.turnIdx, $0.entry) }
            matches.sort { a, b in
                if a.id != b.id { return a.id > b.id }
                return a.idx > b.idx
            }
        }
        guard !matches.isEmpty else { return "" }

        var blocks: [String] = []
        var used = 0
        for item in matches.prefix(lim) {
            let e = item.entry
            let src = normalizeStreamSource((e["source"] as? String) ?? "idle_log")
            let sp = (e["speaker"] as? String) ?? src
            let ts = String(((e["ts"] as? String) ?? "").prefix(16))
            let cid = (e["conv_id"] as? String) ?? ""
            let turnIdx = item.turnIdx
            let rowID = item.id
            let rel = relativeTimeLabel(from: e["ts"] as? String, source: src, now: now)
            let metaConv = cid.isEmpty ? "" : " conv=\(cid)"
            let metaTurn = turnIdx >= 0 ? " turn=\(turnIdx)" : ""
            var lines = ["[\(ts) | \(src)/\(sp)\(metaConv)\(metaTurn)] (\(rel))"]

            var beforeRows: [[String: Any]] = []
            var afterRows: [[String: Any]] = []
            if win > 0 {
                if !cid.isEmpty && turnIdx >= 0 {
                    let peers = stream.enumerated().compactMap { off, row -> (turnIdx: Int, id: Int, entry: [String: Any])? in
                        guard ((row["conv_id"] as? String) ?? "") == cid else { return nil }
                        let pt = intVal(row["turn_idx"]) ?? -1
                        let pid = intVal(row["id"]) ?? (off + 1)
                        return (pt, pid, row)
                    }
                    let bef = peers.filter { $0.turnIdx < turnIdx || ($0.turnIdx == turnIdx && $0.id < rowID) }
                        .sorted { a, b in a.turnIdx != b.turnIdx ? a.turnIdx < b.turnIdx : a.id < b.id }
                    let aft = peers.filter { $0.turnIdx > turnIdx || ($0.turnIdx == turnIdx && $0.id > rowID) }
                        .sorted { a, b in a.turnIdx != b.turnIdx ? a.turnIdx < b.turnIdx : a.id < b.id }
                    beforeRows = bef.suffix(win).map(\.entry)
                    afterRows = aft.prefix(win).map(\.entry)
                } else {
                    let peers = stream.enumerated().compactMap { off, row -> (id: Int, entry: [String: Any])? in
                        guard normalizeStreamSource((row["source"] as? String) ?? "") == src else { return nil }
                        let pid = intVal(row["id"]) ?? (off + 1)
                        return (pid, row)
                    }
                    let bef = peers.filter { $0.id < rowID }.sorted { $0.id < $1.id }
                    let aft = peers.filter { $0.id > rowID }.sorted { $0.id < $1.id }
                    beforeRows = bef.suffix(win).map(\.entry)
                    afterRows = aft.prefix(win).map(\.entry)
                }
            }

            for b in beforeRows {
                let bTxt = ((b["text"] as? String) ?? "").split(whereSeparator: \.isWhitespace).joined(separator: " ")
                lines.append("  <- (\((b["speaker"] as? String) ?? src)) \(String(bTxt.prefix(240)))")
            }
            let curTxt = ((e["text"] as? String) ?? "").split(whereSeparator: \.isWhitespace).joined(separator: " ")
            let textLimit = (src == "study_log" || src == "idle_log") ? 700 : 400
            lines.append("  >> \(String(curTxt.prefix(textLimit)))")
            if let th = e["thought"] as? String, !th.isEmpty {
                lines.append("     [thought] \(String(th.prefix(180)))")
            }
            for a in afterRows {
                let aTxt = ((a["text"] as? String) ?? "").split(whereSeparator: \.isWhitespace).joined(separator: " ")
                lines.append("  -> (\((a["speaker"] as? String) ?? src)) \(String(aTxt.prefix(240)))")
            }

            let block = lines.joined(separator: "\n")
            if !blocks.isEmpty && used + block.count + 2 > 3_200 { break }
            blocks.append(block)
            used += block.count + 2
        }
        return blocks.joined(separator: "\n\n")
    }
}
