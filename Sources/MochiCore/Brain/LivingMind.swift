import Foundation
#if canImport(Accelerate)
import Accelerate
#endif
#if canImport(CryptoKit)
import CryptoKit
#endif
#if canImport(CoreFoundation)
import CoreFoundation
#endif
#if canImport(FoundationXML)
import FoundationXML
#endif

/// Unified biological cognitive kernel (`LivingMind`) for standalone iOS parity.
///
/// Mirrors the desktop Python `runtime/living_mind.py` five-timescale architecture
/// strictly inside the encrypted vault dictionary (`payload["living_mind_state"]`):
/// - Timescale 1 (ms): `projectCorticalGain` emitting 5-basis steering weights
///   (`wonder`, `skeptic`, `restraint`, `warmth`, `truth` targeting Gemma 4 J-space L12..24),
///   CAST gate disabling `wonder`/`warmth` on coding/math/exact/SVG turns,
///   LC-NE sampling precision (`temperature`, `minP`, `presencePenalty`),
///   surprise-gated System 1/2 thinking budget (`{0, 96, 384, 1024}`), and
///   closed-loop `PidRedundancyDampener` (arXiv:2506.18831).
/// - Timescale 2 (s..h): 6-chemical allostatic `NeuromodField` (`da`, `ne`,
///   `serotonin5ht`, `ach`, `oxt`, `ado` + rapid phasic `da`/`ne` spikes) with
///   1-3h phasic and 6-12h tonic decay, circadian ACh cadence, silence-driven tonic
///   DA drift, optional read-only host headroom awareness, delta-preserving legacy
///   `somatic_mirror` reconciliation, and deterministic mirror into `MemoryStore.SomaticState`.
/// - Timescale 3 (turn): `processEvent(_:in:)` coupling allostasis, mood-congruent
///   2-hop spreading activation, `idNS`-namespaced ACh-gated Global Workspace competition
///   (2-4 slots mounted strictly inside `[Runtime Context]`, outside MKV1 prefix), and
///   deterministic sorted reconsolidation cue tokens.
/// - Timescale 4 (h..days): Frey-Morris three-factor `synaptic_tag` assignment and 6D
///   `affect_vec_json` encoding on immutable `autobiographical_stream` records via
///   `afterResponse(...)` (retaining non-empty `userText` on idle events).
/// - Timescale 5 (overnight..weeks): host/thermal-gated `runBiologicalSleep(...)`
///   executing `sinceTs`-filtered NREM replay (with calm factual contradiction checks)
///   -> REM collision (preserving custom REM somatic deltas) -> Synaptic Capture
///   queue export using post-sleep `fAfter` steering weights.
public enum LivingMind {
    public static let eventKinds: Set<String> = [
        "chat_turn",
        "idle_heartbeat",
        "silence",
        "web_discovery",
        "dream",
        "file_event",
    ]
    public static let basisNames: [String] = ["wonder", "skeptic", "restraint", "warmth", "truth"]
    public static let v15RareAxes: [String] = ["warmth", "curiosity", "grounding", "depth", "reflection", "assistant_axis"]
    public static let depthScaleMin: Double = 0.0
    public static let depthScaleMax: Double = 1.50
    public static let reflectionScaleMin: Double = 0.0
    public static let reflectionScaleMax: Double = 1.50
    public static let assistantAxisScaleMin: Double = -1.80
    public static let assistantAxisScaleMax: Double = 0.0
    public static let steerScaleBaselineMax: Double = 0.90
    public static let steerScaleMax: Double = 2.40
    public static let defaultTargetLayers: [Int] = Array(12...24) // Gemma 4 J-space L12..24
    public static let minicpm5TargetLayers: [Int] = Array(10...22) // MiniCPM5 L10..22
    public static let thinkBudgetTiers: [Int] = [0, 96, 384, 1024]
    public static let defaultSleepThreshold: Double = 0.72
    public static let defaultSleepCooldownHours: Double = 6.0
    public static let defaultSleepADOReset: Double = 0.15
    public static let defaultMaxInitiationsPer24H: Int = 3
    public static let defaultInitiationCooldownHours: Double = 2.5
    public static let defaultTempLimitC: Double = 92.0
    public static let defaultMinBatteryPct: Double = 15.0
    public static let defaultQuietStartHour: Double = 23.0
    public static let defaultQuietEndHour: Double = 7.0
    public static let latentAnchorDim: Int = 48
    public static let conatusVaultKey: String = "conatus_state_v1"
    public static let titansEngramVaultKey: String = "titans_engram_fp16_v1"
    public static let tdTurnRhythmVaultKey: String = "td_turn_rhythm"
    public static let cfRegretVaultKey: String = "cf_regret_policy"
    public static let stirImpulseBankVaultKey: String = "stir_impulse_bank"
    public static let seJepaWorldModelVaultKey: String = "se_jepa_world_model"
    public static let act247VaultKey: String = "act247"
    public static let maxActiveDesires: Int = 8
    public static let maxConatusJSONBytes: Int = 61_440
    public static let deltaExpProbsBMaxAbsDefault: Float = 0.08
    public static let deltaExpProbsBMaxAbsHard: Float = 0.25
    public static let mc5MoELayerCount: Int = 27
    public static let mc5ExpertCounts: Set<Int> = [104, 160]

    public static func hashUnitEmbedding(_ text: String, dim: Int = 64) -> [Double] {
        let effDim = max(2, min(2048, dim))
        var vec = [Double](repeating: 0.0, count: effDim)
        let low = text.lowercased()
        let bytes = Array(low.utf8)
        let words = LatentInteroceptorV2.asciiWordRanges(in: bytes)
        for i in 0..<words.count {
            let r = words[i]
            let h = LatentInteroceptorV2.fnv1a64(bytes[r])
            vec[Int(h % UInt64(effDim))] += ((h >> 17) & 1) == 0 ? 1.0 : -1.0
            if i + 1 < words.count {
                let r2 = words[i + 1]
                var hb = LatentInteroceptorV2.fnvOffset
                hb = LatentInteroceptorV2.fnv1a64Update(hb, bytes[r])
                hb = (hb ^ 0x5F) &* LatentInteroceptorV2.fnvPrime
                hb = LatentInteroceptorV2.fnv1a64Update(hb, bytes[r2])
                vec[Int(hb % UInt64(effDim))] += ((hb >> 17) & 1) == 0 ? 1.0 : -1.0
            }
        }
        var normSq = 0.0
        for v in vec { normSq += v * v }
        guard normSq > 1e-12 else { return vec }
        let inv = 1.0 / sqrt(normSq)
        for i in 0..<effDim { vec[i] *= inv }
        return vec
    }

    public static func validateDeltaExpProbsB(
        _ data: Data,
        expertCount: Int,
        maxAbs: Float = deltaExpProbsBMaxAbsDefault
    ) -> Bool {
        guard mc5ExpertCounts.contains(expertCount) else { return false }
        let expectedBytes = mc5MoELayerCount * expertCount * MemoryLayout<Float>.size
        guard data.count == expectedBytes else { return false }
        guard maxAbs.isFinite && maxAbs > 0.0 && maxAbs <= deltaExpProbsBMaxAbsHard else { return false }
        return data.withUnsafeBytes { raw in
            for layer in 0..<mc5MoELayerCount {
                var sum = 0.0
                let baseOff = layer * expertCount * 4
                for e in 0..<expertCount {
                    let off = baseOff + e * 4
                    let b0 = UInt32(raw[off])
                    let b1 = UInt32(raw[off + 1]) << 8
                    let b2 = UInt32(raw[off + 2]) << 16
                    let b3 = UInt32(raw[off + 3]) << 24
                    let bits = b0 | b1 | b2 | b3
                    let val = Float(bitPattern: bits)
                    guard val.isFinite, abs(val) <= maxAbs + 1e-6 else { return false }
                    sum += Double(val)
                }
                if abs(sum / Double(expertCount)) > 5e-3 {
                    return false
                }
            }
            return true
        }
    }

    public static func defaultTargetLayers(forArch arch: String) -> [Int] {
        let key = arch.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().replacingOccurrences(of: "-", with: "_")
        if key == "minicpm5" || key == "minicpm5_moe" || key == "minicpm5_15b" {
            return minicpm5TargetLayers
        }
        return defaultTargetLayers
    }

    public static let baseDA: Double = 0.45
    public static let baseNE: Double = 0.35
    public static let base5HT: Double = 0.58
    public static let baseACH: Double = 0.56
    public static let baseOXT: Double = 0.42
    public static let baseADO: Double = 0.14

    private static let halfLifePhasicDAH: Double = 2.0
    private static let halfLifePhasicNEH: Double = 1.5
    private static let halfLifeTonicDAH: Double = 8.0
    private static let halfLifeTonicNEH: Double = 6.0
    private static let halfLife5HTH: Double = 10.0
    private static let halfLifeOXTH: Double = 9.0
    private static let halfLifeACHH: Double = 3.0

    private static let stopwords: Set<String> = [
        "the", "and", "for", "with", "that", "this", "from", "have", "what",
        "when", "where", "which", "about", "into", "just", "like", "your",
        "you", "are", "was", "were", "been", "being", "will", "would", "could",
        "should", "there", "their", "them", "then", "than", "some", "more",
        "most", "very", "also", "only", "still", "even", "here", "does", "did",
        "but", "not", "can", "let", "its", "one", "out", "all", "too", "yet",
    ]

    private static let dissonanceRegexes: [NSRegularExpression] = [
        "(?<!nothing\\s)\\bwrong\\b",
        "\\bcontradict(?:s|ed|ing|ion|ions)?\\b",
        "\\bdisagree(?:s|d|ing|ment)?\\b",
        "\\bactually\\b",
        "\\bno longer\\b",
        "\\bfalse\\b",
        "\\bflawed\\b",
        "\\bdoubt(?:s|ed|ful|ing)?\\b",
        "\\bare you sure\\b",
        "\\bpush back\\b",
        "\\bprove(?:s|d|n)?\\b",
        "\\bmismatch(?:es|ed)?\\b",
        "\\bnonsense\\b",
        "\\bincorrect\\b",
        "\\bnot true\\b",
        "\\bused to think\\b",
        "\\bchanged my mind\\b",
    ].compactMap { try? NSRegularExpression(pattern: $0, options: [.caseInsensitive]) }

    private static let relationalRegexes: [NSRegularExpression] = [
        "\\bthank(?:s|ed|ful)?\\b",
        "\\bmiss(?:es|ed)?\\b",
        "\\btired\\b",
        "\\bgrief\\b",
        "\\bhurt(?:s|ing)?\\b",
        "\\bsorry\\b",
        "\\bcare(?:s|d)?\\b",
        "\\bgentle\\b",
        "\\bwarm(?:s|ed|er|ly|th)?\\b",
        "\\bfriend(?:s|ly|ship)?\\b",
        "\\balone\\b",
        "\\blisten(?:s|ed|ing)?\\b",
        "\\btrust(?:s|ed|ing)?\\b",
        "\\bremember(?:s|ed|ing)?\\b",
        "\\bforgiv(?:e|es|en|ing)\\b",
        "\\bproud\\b",
        "\\brelieved\\b",
        "\\bappreciat(?:e|es|ed|ing)\\b",
        "\\bglad\\b",
    ].compactMap { try? NSRegularExpression(pattern: $0, options: [.caseInsensitive]) }

    private static let noveltyRegexes: [NSRegularExpression] = [
        "\\bdiscover(?:s|ed|ing|y|ies)?\\b",
        "\\bwonder(?:s|ed|ing|ful)?\\b",
        "\\bparadox(?:es|ical)?\\b",
        "\\bstrange(?:ly)?\\b",
        "\\bunexpected(?:ly)?\\b",
        "\\bmystery\\b",
        "\\banalog(?:y|ies|ous)\\b",
        "\\bpattern(?:s)?\\b",
        "\\bturns out\\b",
        "\\bironic(?:ally)?\\b",
        "\\bdream(?:s|ed|t|ing)?\\b",
        "\\borigin(?:s)?\\b",
        "\\bidea(?:s)?\\b",
        "\\bhypothes(?:is|es)\\b",
        "\\bweird(?:ly)?\\b",
        "\\bsurpris(?:e|es|ed|ing|ingly)\\b",
    ].compactMap { try? NSRegularExpression(pattern: $0, options: [.caseInsensitive]) }

    private static let trackerLock = NSLock()
    private static var lastProcessedEventKind: String = ""
    private static var lastProcessedText: String = ""
    private static var lastBasisWeights: [String: Double] = [:]

    private static func countRegexHits(_ regexes: [NSRegularExpression], in text: String) -> Int {
        guard !text.isEmpty else { return 0 }
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        var hits = 0
        for rx in regexes {
            if rx.firstMatch(in: text, options: [], range: range) != nil {
                hits += 1
            }
        }
        return hits
    }

    private static let revisionCues: [String] = [
        "actually", "changed my mind", "turns out", "instead", "no longer",
        "used to think", "corrected", "revised", "reconsidered", "realized",
        "wrong about", "not true", "rethink", "updated view",
    ]

    private static let negationWords: Set<String> = [
        "not", "never", "no", "dont", "don't", "doesnt", "doesn't", "isnt", "isn't",
        "wont", "won't", "cant", "can't", "avoid", "stop", "disable", "disabled",
    ]

    private static let choiceStop: Set<String> = [
        "the", "a", "an", "this", "that", "it", "to", "for", "with", "on", "in",
        "of", "is", "be", "my", "our", "your", "their", "them", "up", "out", "all",
        "more", "less", "same", "only", "just", "some", "any", "no", "not",
    ]

    private static let castExactRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "(?:```|<svg\\b|</svg>|\\\\frac\\b|\\b(?:def|class)\\s+[A-Za-z_][A-Za-z0-9_]*|\\bSELECT\\s+.+\\s+FROM\\b|\\bconvert\\s+\\d|\\d+(?:\\.\\d+)?\\s*(?:[+*^%]|%\\s+of)\\s*\\d+(?:\\.\\d+)?|\\d+(?:\\.\\d+)?\\s+[-/]\\s+\\d+(?:\\.\\d+)?|\\d+\\s*=\\s*\\?|(?:what(?:'s|\\s+is)|compute|calculate|evaluate|simplify)\\s+[\\d.\\s()]*\\d\\s*[-/]\\s*\\d+|\\d*[a-z]\\s*[+\\-*/]\\s*\\d+[a-z]?\\s*=\\s*-?\\d+|\\b(?:solve\\s+for\\s+[a-z]|solve\\s+the\\s+(?:equation|system|inequality|matrix|ode|integral)|solve\\b[^.?!\\n]{0,60}(?:\\bfor\\s+[a-z]\\b|[=+*^]|\\s[-/]\\s|\\d*[a-z]\\s*[+\\-]\\s*\\d)|(?:compute|calculate|evaluate)\\s+(?:the\\s+)?(?:derivative|integral|sum|product|value|exact|[\\d(]|[a-z]\\s*[-+*/^])|simplify\\s+(?:the\\s+|this\\s+)?(?:expression|fraction|equation|\\d*[a-z]\\b|[\\d(])|factor\\s+(?:the\\s+|this\\s+)?(?:polynomial|expression|quadratic|equation|\\d|[a-z]\\^|\\()|(?:differentiate|integrate)\\s+(?:the\\s+|this\\s+)?(?:function|expression|polynomial|equation|integral|sin|cos|tan|log|ln|exp|\\d*[a-z]\\b(?:\\s+d[a-z]\\b|\\s*[\\^=+\\-*/])|\\())|\\b(?:pytest|unittest|traceback|refactor|regex|sql|json\\s+schema|unit\\s+test|compile|syntax\\s+error|type\\s+error|algorithm|big-?o|equation|integral\\s+of|derivative|eigenvalue|python\\s+(?:function|script|code|class)|(?:valid|return|output)\\s+json|reply\\s+with\\s+(?:just|only)\\s+(?:the\\s+)?(?:number|digit|letter|word|result|boolean|true\\s+or\\s+false)|matrix\\s+(?:multiply|multiplication|inverse|rank|determinant|transpose)|(?:markdown|data|truth|lookup|ascii|html|comparison)\\s+table|table\\s+(?:comparing|of\\s+(?:data|values|results|metrics|options|features|differences|pros))|(?:give\\s+me|make|create|build|show|draw|generate|format\\s+(?:it|this)\\s+as)\\s+(?:a|an|the)\\s+table(?!\\s+(?:for\\s+(?:two|three|four|five|six|\\d+)|by\\s+the\\s+window|near))|(?:inline\\s+)?(?:animated\\s+)?svg(?:\\s+(?:diagram|animation|icon|chart|graphic|illustration|markup|scene))?|capital\\s+of|boiling\\s+point|melting\\s+point|atomic\\s+number|chemical\\s+formula|how\\s+many\\s+(?:bytes|bits|grams|kilograms|meters|kilometers|miles|seconds|minutes|hours|days|weeks|months|years)|bullet|steps\\s+to|checklist|outline\\s+the|exact\\s+answer|multiple\\s+choice|answer\\s+with\\s+only|mcq)\\b|(?:\\b(?:choose|pick|select|answer|between)\\s+option\\s+[a-d]\\b|\\boption\\s+[a-d]\\s*[:.)]|\\boption\\s+[a-d]\\s+(?:and|or)\\s+option\\s+[a-d]\\b))",
        options: [.caseInsensitive]
    )

    private static let wordRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "[A-Za-z0-9_']{2,}",
        options: []
    )

    private static let depthCueRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "\\b(?:meaning\\s+of|philosoph(?:y|ical|ically)|existential|consciousness|selfhood|metaphor(?:s|ical)?|grief|memor(?:y|ies)|legacy|loneliness|solitude|purpose|identity|human\\s+condition|long-?form|in\\s+depth|deeply|elaborate|essay|narrativ(?:e|es)|story|stories|meditat(?:e|ion|ive|ing)|unhurried|why\\s+do\\s+we|what\\s+it\\s+means|sit\\s+with|linger(?:s|ed|ing)?|reflect(?:ive|ion|ing)?|nuanc(?:e|ed|es)|subtlet(?:y|ies)|conflict(?:ed)?|silence|mortality|forgiveness|belonging|nostalgia|regret|hope|explore\\s+(?:this|the|why|how))\\b",
        options: [.caseInsensitive]
    )

    private static let reflectionCueRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "\\b(?:counterfactual(?:ly)?|what\\s+if|suppose|assuming\\s+that|dilemma(?:s)?|ethic(?:s|al|ally)|moral(?:ly|ity|s)?|fairness|justice|blame|guilt|trade-?off(?:s)?|paradox(?:es|ical)?|fallac(?:y|ies)|cognitive\\s+bias|bias(?:es|ed)?|contradict(?:s|ed|ing|ion|ions)?|mislead(?:s|ing)?|trick\\s+question|riddle(?:s)?|bat\\s+and\\s+(?:a\\s+)?ball|widgets?|lily\\s+pad(?:s)?|sunk\\s+cost|prisoner'?s\\s+dilemma|trolley\\s+problem|hypothetical(?:ly)?|second-?order|unintended\\s+consequence(?:s)?|double-?bind|social\\s+norm(?:s)?|white\\s+lie(?:s)?|betray(?:s|ed|al|ing)?|promise(?:s|d)?|loyalty|consent|hypocris(?:y|ies)|conflict\\s+of\\s+interest|both\\s+sides|are\\s+you\\s+sure|push\\s+back|steelman|blind\\s+spot(?:s)?|hidden\\s+assumption(?:s)?|think\\s+twice|pause\\s+and\\s+check|impulsiv(?:e|ely)|intuitive\\s+answer|feels\\s+obvious)\\b",
        options: [.caseInsensitive]
    )

    private static let casualBanterRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "^\\s*(?:hi|hey|hello|yo|sup|hiya|good\\s+(?:morning|afternoon|evening|night)|how(?:'s|\\s+is)\\s+it\\s+going|what(?:'s|\\s+is)\\s+up|how\\s+are\\s+you|lol|lmao|haha+|hehe+|nice|cool|neat|sweet|ok|okay|yep|yup|nope|nah|thanks|thank\\s+you|thx|brb|gtg|gn|gm|ping|test|cheers|same)(?:\\s+(?:there|friend|buddy|mate|dude|again|man|bro))?\\s*[!?.]*\\s*$",
        options: [.caseInsensitive]
    )

    private static let numUnitRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "\\b(\\d+(?:\\.\\d+)?)\\s*(%|ms|sec|s|min|hr|h|hours?|days?|c|gb|mb|kb|px|v|w|hz|mm|cm|m|kg|g|k)?\\b",
        options: [.caseInsensitive]
    )

    private static let choiceRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "\\b(use|prefer|choose|pick|switch to|run|set|keep)\\s+([a-z0-9_.-]{2,24})\\b",
        options: [.caseInsensitive]
    )

    private static func clamp(_ v: Double, _ lo: Double, _ hi: Double) -> Double {
        guard v.isFinite else { return lo }
        return max(lo, min(hi, v))
    }

    public static func formatUTCISO8601(_ date: Date) -> String {
        let fmt = ISO8601DateFormatter()
        fmt.formatOptions = [.withInternetDateTime]
        return fmt.string(from: date)
    }

    private static func clamp01(_ v: Double) -> Double {
        clamp(v, 0.0, 1.0)
    }

    private static func round4(_ v: Double) -> Double {
        (v * 10000.0).rounded() / 10000.0
    }

    static func round3(_ v: Double) -> Double {
        (v * 1000.0).rounded() / 1000.0
    }

    private static func asDouble(_ raw: Any?) -> Double? {
        if let d = raw as? Double { return d }
        if let n = raw as? NSNumber { return n.doubleValue }
        if let s = raw as? String, let d = Double(s) { return d }
        return nil
    }

    private static func expDecay(_ cur: Double, _ target: Double, _ dtH: Double, _ halfLifeH: Double) -> Double {
        guard dtH > 0.0, halfLifeH > 0.0 else { return cur }
        return target + (cur - target) * pow(0.5, dtH / halfLifeH)
    }

    private static func contentTokens(_ text: String, limit: Int = 40) -> Set<String> {
        var out: Set<String> = []
        let lowered = text.precomposedStringWithCanonicalMapping.lowercased()
        let parts = lowered.split { !$0.isLetter && !$0.isNumber && $0 != "_" && $0 != "'" }
        for raw in parts {
            let tok = raw.trimmingCharacters(in: CharacterSet(charactersIn: "'"))
            if tok.count < 3 || stopwords.contains(tok) { continue }
            out.insert(tok)
            if out.count >= limit { break }
        }
        return out
    }

    private static func topicTokens(_ row: [String: Any]) -> Set<String> {
        let blob = "\((row["text"] as? String) ?? "") \((row["tags"] as? String) ?? "")"
        return contentTokens(blob, limit: 24).filter { $0.count >= 4 && !$0.hasPrefix("emo") }
    }

    private static func jaccard(_ a: Set<String>, _ b: Set<String>) -> Double {
        guard !a.isEmpty, !b.isEmpty else { return 0.0 }
        let inter = a.intersection(b).count
        return inter == 0 ? 0.0 : Double(inter) / Double(a.union(b).count)
    }

    private static func excerpt(_ text: String, limit: Int = 165) -> String {
        let clean = text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        guard clean.count > limit else { return clean }
        return String(clean.prefix(max(8, limit - 3))) + "..."
    }

    private static func circadianAchOffset(now: Date) -> Double {
        let cal = Calendar.current
        let hr = Double(cal.component(.hour, from: now)) + Double(cal.component(.minute, from: now)) / 60.0
        return 0.14 * cos((hr - 11.0) * (2.0 * Double.pi / 24.0))
    }

    public static func deterministicCueToken(text: String, eventKind: String) -> String {
        let ordered = contentTokens(text, limit: 16).sorted()
        return ordered.first ?? eventKind
    }

    public static func hasActiveDesiresOrProjects(in payload: [String: Any]) -> Bool {
        if !ConativeDesireEngine.load(from: payload).activeDesires().isEmpty {
            return true
        }
        if let wm = payload["world_model"] as? [String: Any],
           let projects = wm["active_projects"] as? [[String: Any]],
           projects.contains(where: {
               let name = (($0["name"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
               let status = (($0["status"] as? String) ?? "active").lowercased()
               return !name.isEmpty && status != "done" && status != "archived" && status != "closed"
           }) {
            return true
        }
        return false
    }

    public static func pickCuriosityTopic(
        in payload: [String: Any],
        recentMessages: [ChatMessage] = [],
        now: Date = Date(),
        allowSeedFallback: Bool = false
    ) -> String? {
        var seenTokenSets: [Set<String>] = []
        if let wanderings = payload["wanderings"] as? [[String: Any]] {
            for row in wanderings.suffix(24) {
                let raw = ((row["topic"] as? String) ?? (row["query"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                let toks = contentTokens(raw, limit: 16)
                if !toks.isEmpty { seenTokenSets.append(toks) }
            }
        }
        let sevenDaysAgo = now.addingTimeInterval(-7.0 * 86400.0)
        if let stream = payload["autobiographical_stream"] as? [[String: Any]] {
            for row in stream.suffix(200) {
                let src = ((row["source"] as? String) ?? "").lowercased()
                guard src == "idle_log" || src == "wander" || src == "wandering" else { continue }
                if let ts = MemoryStore.parseTimestamp(row["ts"] as? String), ts < sevenDaysAgo { continue }
                let raw = ((row["text"] as? String) ?? (row["tags"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                let toks = contentTokens(raw, limit: 16)
                if !toks.isEmpty { seenTokenSets.append(toks) }
            }
        }

        let lastAssistantNorm = recentMessages.last(where: { $0.role == "assistant" }).map {
            MemoryStore.normalizedKey($0.text)
        } ?? ""

        let bannedSubstrings = [
            "placeholder",
            "todo",
            "lorem ipsum",
            "test topic",
            "example query",
            "sample topic",
            "happy new year",
            "what's up",
            "whats up",
        ]

        let greetingPattern = "^(?:hey|hi|hii+|hello|yo|sup|good\\s+(?:morning|afternoon|evening|night)|happy\\s+new\\s+year|what'?s\\s+up|how'?s\\s+it\\s+going)(?:\\s+(?:there|everyone|all|mochi|pie|friend|guys))?[\\s!.?,]*$"

        // Load endogenous ConativeDesireEngine active desires sorted by pull (wanting + Zeigarnik tension).
        let activeDesires = ConativeDesireEngine.load(from: payload).activeDesires().sorted {
            let sa = (0.60 * $0.wanting + 0.40 * $0.zeigarnikTension) * (1.0 - 0.60 * $0.boredom) * (1.0 - 0.65 * $0.refractory)
            let sb = (0.60 * $1.wanting + 0.40 * $1.zeigarnikTension) * (1.0 - 0.60 * $1.boredom) * (1.0 - 0.65 * $1.refractory)
            if abs(sa - sb) > 1e-12 { return sa > sb }
            return $0.desireID < $1.desireID
        }
        let desireAnchors: [(weight: Double, unit: [Double])] = activeDesires.prefix(4).compactMap { d in
            let w = max(0.0, (0.60 * d.wanting + 0.40 * d.zeigarnikTension) * (1.0 - 0.60 * d.boredom) * (1.0 - 0.65 * d.refractory))
            guard w > 1e-6, let u = TasteField.unitVec(d.anchorEmb) else { return nil }
            let bonus = (d.status == "obsessing") ? 1.25 : 1.0
            return (w * bonus, u)
        }

        var candidates: [String] = []
        // 1. Recent user turns (skip assistant echoes and casual banter).
        for msg in recentMessages.reversed().prefix(10) {
            let trimmed = msg.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty, !MemoryStore.isPureBanter(trimmed) else { continue }
            if msg.role == "assistant" { continue }
            if trimmed.lowercased().range(of: greetingPattern, options: .regularExpression) != nil { continue }
            candidates.append(trimmed)
        }
        // 2. Journals (most recent entries).
        if let journals = payload["journals"] as? [String: Any] {
            for key in journals.keys.sorted(by: >).prefix(6) {
                let raw = journals[key]
                let txt = (raw as? String)
                    ?? ((raw as? [String: Any])?["text"] as? String)
                    ?? ((raw as? [String: Any])?["entry"] as? String)
                    ?? ((raw as? [String: Any])?["content"] as? String)
                    ?? ""
                if !txt.isEmpty { candidates.append(txt) }
            }
        }
        // 3. Recent episodes.
        if let eps = payload["episodes"] as? [[String: Any]] {
            for ep in eps.reversed().prefix(20) {
                if (ep["stale"] as? Bool) == true || (ep["deleted"] as? Bool) == true { continue }
                if ((ep["prov_tier"] as? String) ?? "").lowercased() == "self_echo" { continue }
                let txt = (ep["summary"] as? String) ?? (ep["text"] as? String) ?? (ep["content"] as? String) ?? ""
                if !txt.isEmpty { candidates.append(txt) }
            }
        }
        // 4. Mixed life_notes.
        if let rawNotes = payload["life_notes"] as? [Any] {
            for elem in rawNotes.reversed().prefix(20) {
                if let d = elem as? [String: Any] {
                    if (d["stale"] as? Bool) == true || (d["deleted"] as? Bool) == true { continue }
                    let txt = (d["text"] as? String) ?? (d["note"] as? String) ?? ""
                    if !txt.isEmpty { candidates.append(txt) }
                } else if let s = elem as? String, !s.isEmpty {
                    candidates.append(s)
                }
            }
        }
        // 5. Active projects and knowledge nodes.
        if let wm = payload["world_model"] as? [String: Any],
           let projects = wm["active_projects"] as? [[String: Any]] {
            for p in projects.prefix(10) {
                let name = (p["name"] as? String) ?? ""
                let next = (p["next_step"] as? String) ?? ""
                let combo = "\(name) \(next)".trimmingCharacters(in: .whitespacesAndNewlines)
                if !combo.isEmpty { candidates.append(combo) }
            }
        }
        if let nodes = payload["knowledge_nodes"] as? [[String: Any]] {
            for n in nodes.reversed().prefix(15) {
                if (n["stale"] as? Bool) == true || (n["deleted"] as? Bool) == true { continue }
                if let txt = n["text"] as? String, !txt.isEmpty { candidates.append(txt) }
            }
        }
        // 6. Recent grounded study/REM stream items (never idle_log/wander to avoid self-echo).
        if let stream = payload["autobiographical_stream"] as? [[String: Any]] {
            for row in stream.reversed().prefix(40) {
                let src = ((row["source"] as? String) ?? "").lowercased()
                guard src == "study_log" || src == "rsi_log" else { continue }
                if ((row["speaker"] as? String) ?? "") == "sleep_consolidate" { continue }
                let txt = ((row["text"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                if !txt.isEmpty { candidates.append(txt) }
            }
        }

        var viable: [(order: Int, affinity: Double, query: String)] = []
        for (idx, raw) in candidates.enumerated() {
            let cleaned = Sanitizer.stripStageActions(raw).text
                .replacingOccurrences(of: "https?://\\S+", with: " ", options: .regularExpression)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !cleaned.isEmpty, !MemoryStore.isPureBanter(cleaned) else { continue }
            let low = cleaned.lowercased()
            if bannedSubstrings.contains(where: { low.contains($0) }) { continue }
            if !lastAssistantNorm.isEmpty && MemoryStore.normalizedKey(cleaned) == lastAssistantNorm { continue }

            let allToks = contentTokens(cleaned, limit: 16)
            guard allToks.count >= 3 else { continue }
            if seenTokenSets.contains(where: { jaccard(allToks, $0) >= 0.55 }) { continue }

            // Build concise 3-6 word ordered query keeping substantive words.
            var picked: [String] = []
            var seenWords: Set<String> = []
            let words = cleaned.split { !$0.isLetter && !$0.isNumber && $0 != "-" && $0 != "_" }
            for w in words {
                let ws = String(w).trimmingCharacters(in: CharacterSet(charactersIn: "-_"))
                let wl = ws.lowercased()
                guard wl.count >= 3, !stopwords.contains(wl), !seenWords.contains(wl) else { continue }
                seenWords.insert(wl)
                picked.append(ws)
                if picked.count >= 6 { break }
            }
            guard picked.count >= 3 else { continue }
            let query = picked.joined(separator: " ")
            let queryToks = contentTokens(query, limit: 8)
            guard queryToks.count >= 3 else { continue }
            if seenTokenSets.contains(where: { jaccard(queryToks, $0) >= 0.55 }) { continue }

            var bestAffinity = 0.0
            if !desireAnchors.isEmpty {
                var embCache: [Int: [Double]] = [:]
                for da in desireAnchors {
                    let dim = da.unit.count
                    let candEmb: [Double]?
                    if let cached = embCache[dim] {
                        candEmb = cached
                    } else if let built = TasteField.unitVec(hashUnitEmbedding(cleaned, dim: dim)) {
                        embCache[dim] = built
                        candEmb = built
                    } else {
                        candEmb = nil
                    }
                    if let ce = candEmb, let sim = TasteField.cosSim(ce, da.unit), sim > 0.0 {
                        bestAffinity = max(bestAffinity, da.weight * sim)
                    }
                }
            }
            viable.append((idx, bestAffinity, query))
        }
        if !viable.isEmpty {
            if !desireAnchors.isEmpty {
                viable.sort { a, b in
                    if abs(a.affinity - b.affinity) > 1e-9 { return a.affinity > b.affinity }
                    return a.order < b.order
                }
            }
            return viable[0].query
        }

        guard allowSeedFallback else { return nil }
        let seedBank = [
            "starling murmurations collective phase transitions",
            "slime mold physarum shortest path networks",
            "mantis shrimp circularly polarized vision",
            "ephemeral desert flower rain triggers",
            "voynich manuscript statistical entropy studies",
            "japanese kintsugi lacquer polymer chemistry",
            "glacial erratic boulders paleoclimate maps",
            "antikythera mechanism epicyclic gear trains",
            "deep ocean hydrothermal vent chemosynthesis",
            "acoustic levitation standing wave nodes",
            "origami miura fold rigid deployable structures",
            "mycorrhizal fungal nutrient exchange signals",
            "medieval islamic geometric girih tiling",
            "glass harp resonance stick slip physics",
            "tardigrade cryptobiosis disordered proteins",
            "solar coronal rain magnetic condensation",
            "crows causal water displacement problem solving",
            "bioluminescent dinoflagellate shear glow",
            "viking sunstone calcite polarization navigation",
            "resonant chaldni plate nodal sand patterns",
        ]
        for seed in seedBank {
            let seedToks = contentTokens(seed, limit: 8)
            if !seenTokenSets.contains(where: { jaccard(seedToks, $0) >= 0.55 }) {
                return seed
            }
        }
        return nil
    }

    public static func readCvecRelGain() -> Double {
        let raw = (ProcessInfo.processInfo.environment["MC5_CVEC_REL_GAIN"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        guard !raw.isEmpty, let val = Double(raw), val.isFinite, val >= 0.0 else {
            return 1.0
        }
        return clamp(val, 0.0, 20.0)
    }

    public static func isCastExactTurn(_ query: String) -> Bool {
        let text = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, let re = castExactRegex else { return false }
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        return re.firstMatch(in: text, options: [], range: range) != nil
    }

    public static func isCasualBanterTurn(_ query: String) -> Bool {
        let text = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return true }
        guard let re = casualBanterRegex else { return false }
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        return re.firstMatch(in: text, options: [], range: range) != nil
    }

    private static func countMatches(_ regex: NSRegularExpression?, in text: String) -> Int {
        guard !text.isEmpty, let re = regex else { return 0 }
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        return re.numberOfMatches(in: text, options: [], range: range)
    }

    // MARK: - Host Interoception

    public struct HostInteroception: Equatable, Sendable {
        public var idleSeconds: Double?
        public var freeMemoryMB: Double?
        public var batteryPct: Double?
        public var thermalNominal: Bool

        public init(
            idleSeconds: Double? = nil,
            freeMemoryMB: Double? = nil,
            batteryPct: Double? = nil,
            thermalNominal: Bool = true
        ) {
            self.idleSeconds = idleSeconds
            self.freeMemoryMB = freeMemoryMB
            self.batteryPct = batteryPct
            self.thermalNominal = thermalNominal
        }

        public static func current() -> HostInteroception {
            #if os(iOS) || os(macOS)
            let state = ProcessInfo.processInfo.thermalState
            return HostInteroception(thermalNominal: state != .critical)
            #else
            return HostInteroception(thermalNominal: true)
            #endif
        }

        public func hasSleepHeadroom() -> Bool {
            if !thermalNominal { return false }
            if let ram = freeMemoryMB, ram < 512.0 { return false }
            if let bat = batteryPct, bat < 15.0 { return false }
            return true
        }

        public func adoPacingFactor() -> Double {
            var factor = 1.0
            if !thermalNominal { factor += 0.25 }
            if let ram = freeMemoryMB, ram < 768.0 { factor += 0.15 }
            if let bat = batteryPct, bat < 25.0 { factor += 0.10 }
            if let idle = idleSeconds, idle >= 300.0 { factor += 0.08 }
            return LivingMind.clamp(factor, 0.75, 1.50)
        }

        public func toDict() -> [String: Any] {
            var d: [String: Any] = ["thermal_nominal": thermalNominal]
            if let idle = idleSeconds { d["idle_seconds"] = idle }
            if let ram = freeMemoryMB { d["free_memory_mb"] = ram }
            if let bat = batteryPct { d["battery_pct"] = bat }
            return d
        }
    }

    // MARK: - Timescale 2: 6-Chemical Allostatic Field

    public struct NeuromodField: Equatable, Sendable {
        public var da: Double
        public var ne: Double
        public var serotonin5ht: Double
        public var ach: Double
        public var oxt: Double
        public var ado: Double
        public var phasicDA: Double
        public var phasicNE: Double
        public var valenceEMA: Double
        public var updatedTs: String
        public var lastInteractionTs: String
        public var lastSleepTs: String

        public init(
            da: Double = LivingMind.baseDA,
            ne: Double = LivingMind.baseNE,
            serotonin5ht: Double = LivingMind.base5HT,
            ach: Double = LivingMind.baseACH,
            oxt: Double = LivingMind.baseOXT,
            ado: Double = LivingMind.baseADO,
            phasicDA: Double = 0.0,
            phasicNE: Double = 0.0,
            valenceEMA: Double = 0.04,
            updatedTs: String = "",
            lastInteractionTs: String = "",
            lastSleepTs: String = ""
        ) {
            self.da = da
            self.ne = ne
            self.serotonin5ht = serotonin5ht
            self.ach = ach
            self.oxt = oxt
            self.ado = ado
            self.phasicDA = phasicDA
            self.phasicNE = phasicNE
            self.valenceEMA = valenceEMA
            self.updatedTs = updatedTs
            self.lastInteractionTs = lastInteractionTs
            self.lastSleepTs = lastSleepTs
        }

        public var effectiveDA: Double { LivingMind.clamp01(da + 0.65 * phasicDA) }
        public var effectiveNE: Double { LivingMind.clamp01(ne + 0.70 * phasicNE) }

        public func decayed(now: Date = Date(), host: HostInteroception? = nil) -> NeuromodField {
            let curStamp = LivingMind.formatUTCISO8601(now)
            guard let prev = MemoryStore.parseTimestamp(updatedTs) else {
                return NeuromodField(
                    da: LivingMind.round4(LivingMind.clamp01(da)),
                    ne: LivingMind.round4(LivingMind.clamp01(ne)),
                    serotonin5ht: LivingMind.round4(LivingMind.clamp01(serotonin5ht)),
                    ach: LivingMind.round4(LivingMind.clamp01(ach)),
                    oxt: LivingMind.round4(LivingMind.clamp01(oxt)),
                    ado: LivingMind.round4(LivingMind.clamp01(ado)),
                    phasicDA: LivingMind.round4(LivingMind.clamp01(phasicDA)),
                    phasicNE: LivingMind.round4(LivingMind.clamp01(phasicNE)),
                    valenceEMA: LivingMind.round4(LivingMind.clamp(valenceEMA, -1.0, 1.0)),
                    updatedTs: curStamp,
                    lastInteractionTs: lastInteractionTs.isEmpty ? curStamp : lastInteractionTs,
                    lastSleepTs: lastSleepTs
                )
            }
            let lastInt = MemoryStore.parseTimestamp(lastInteractionTs) ?? prev
            let dtH = max(0.0, now.timeIntervalSince(prev) / 3600.0)
            let silenceH = max(0.0, now.timeIntervalSince(lastInt) / 3600.0)
            let circ = LivingMind.circadianAchOffset(now: now)
            let stillDrive = silenceH >= 1.0 ? (1.0 - exp(-(silenceH - 1.0) / 8.5)) : 0.0

            let targetDA = LivingMind.clamp01(LivingMind.baseDA + 0.26 * stillDrive + 0.04 * circ)
            let targetNE = LivingMind.clamp01(LivingMind.baseNE + 0.05 * circ)
            let target5HT = LivingMind.clamp01(LivingMind.base5HT - 0.04 * stillDrive)
            let targetACH = LivingMind.clamp01(LivingMind.baseACH + circ - 0.14 * stillDrive)
            let targetOXT = LivingMind.clamp01(LivingMind.baseOXT - 0.05 * stillDrive)

            let adoRate = 0.022 * (host?.adoPacingFactor() ?? 1.0)
            let nextADO = dtH > 0.0 ? min(0.9999, LivingMind.clamp01(1.0 - (1.0 - LivingMind.clamp01(ado)) * exp(-1.35 * (dtH * adoRate)))) : LivingMind.clamp01(ado)

            return NeuromodField(
                da: LivingMind.round4(LivingMind.clamp01(LivingMind.expDecay(da, targetDA, dtH, LivingMind.halfLifeTonicDAH))),
                ne: LivingMind.round4(LivingMind.clamp01(LivingMind.expDecay(ne, targetNE, dtH, LivingMind.halfLifeTonicNEH))),
                serotonin5ht: LivingMind.round4(LivingMind.clamp01(LivingMind.expDecay(serotonin5ht, target5HT, dtH, LivingMind.halfLife5HTH))),
                ach: LivingMind.round4(LivingMind.clamp01(LivingMind.expDecay(ach, targetACH, dtH, LivingMind.halfLifeACHH))),
                oxt: LivingMind.round4(LivingMind.clamp01(LivingMind.expDecay(oxt, targetOXT, dtH, LivingMind.halfLifeOXTH))),
                ado: LivingMind.round4(nextADO),
                phasicDA: LivingMind.round4(LivingMind.clamp01(LivingMind.expDecay(phasicDA, 0.0, dtH, LivingMind.halfLifePhasicDAH))),
                phasicNE: LivingMind.round4(LivingMind.clamp01(LivingMind.expDecay(phasicNE, 0.0, dtH, LivingMind.halfLifePhasicNEH))),
                valenceEMA: LivingMind.round4(LivingMind.clamp(LivingMind.expDecay(valenceEMA, 0.04, dtH, 6.0), -1.0, 1.0)),
                updatedTs: curStamp,
                lastInteractionTs: lastInteractionTs.isEmpty ? (updatedTs.isEmpty ? curStamp : updatedTs) : lastInteractionTs,
                lastSleepTs: lastSleepTs
            )
        }

        public func applyEventImpulse(
            eventKind: String,
            novelty: Double,
            surprise: Double,
            dissonance: Double,
            relational: Double,
            valence: Double,
            complexity: Double,
            host: HostInteroception? = nil,
            now: Date = Date()
        ) -> NeuromodField {
            let base = decayed(now: now, host: host)
            let stamp = LivingMind.formatUTCISO8601(now)
            let nov = LivingMind.clamp01(novelty)
            let surp = LivingMind.clamp01(surprise)
            let diss = LivingMind.clamp01(dissonance)
            let rel = LivingMind.clamp01(relational)
            let comp = LivingMind.clamp01(complexity)
            let val = LivingMind.clamp(valence, -1.0, 1.0)
            let pac = host?.adoPacingFactor() ?? 1.0

            var next = base
            next.updatedTs = stamp
            switch eventKind {
            case "chat_turn":
                next.lastInteractionTs = stamp
                next.phasicDA = LivingMind.clamp01(base.phasicDA + 0.45 * (LivingMind.clamp01(0.68 * surp + 0.30 * nov - 0.20 * diss) - base.phasicDA))
                next.da = LivingMind.clamp01(base.da + 0.12 * (0.45 + 0.35 * surp + 0.20 * nov - base.da))
                next.phasicNE = LivingMind.clamp01(base.phasicNE + 0.45 * (LivingMind.clamp01(0.76 * diss + 0.14 * surp) - base.phasicNE))
                next.ne = LivingMind.clamp01(base.ne + 0.14 * (0.30 + 0.50 * diss + 0.20 * comp - base.ne))
                next.serotonin5ht = LivingMind.clamp01(base.serotonin5ht + 0.10 * ((0.64 - 0.28 * diss + 0.14 * (1.0 - surp)) - base.serotonin5ht))
                next.ach = LivingMind.clamp01(base.ach + 0.28 * ((0.68 + 0.20 * nov + 0.10 * comp) - base.ach))
                next.oxt = LivingMind.clamp01(base.oxt + 0.20 * ((0.38 + 0.50 * rel) - base.oxt))
                next.ado = min(0.9999, LivingMind.clamp01(1.0 - (1.0 - LivingMind.clamp01(base.ado)) * exp(-1.35 * ((0.018 + 0.028 * comp + 0.012 * surp) * pac))))
                next.valenceEMA = LivingMind.clamp(base.valenceEMA + 0.22 * (val - base.valenceEMA), -1.0, 1.0)
            case "web_discovery":
                next.phasicDA = LivingMind.clamp01(base.phasicDA + 0.38 * max(surp, nov))
                next.da = LivingMind.clamp01(base.da + 0.10 * nov)
                next.phasicNE = LivingMind.clamp01(base.phasicNE + 0.18 * diss)
                next.ach = LivingMind.clamp01(base.ach + 0.22 * (0.72 - base.ach))
                next.ado = min(0.9999, LivingMind.clamp01(1.0 - (1.0 - LivingMind.clamp01(base.ado)) * exp(-1.35 * (0.014 * pac))))
            case "file_event":
                next.phasicNE = LivingMind.clamp01(base.phasicNE + 0.12 * (nov + diss))
                next.ach = LivingMind.clamp01(base.ach + 0.20 * (0.70 - base.ach))
                next.ado = min(0.9999, LivingMind.clamp01(1.0 - (1.0 - LivingMind.clamp01(base.ado)) * exp(-1.35 * (0.010 * pac))))
            case "idle_heartbeat":
                next.ach = LivingMind.clamp01(base.ach + 0.15 * (0.34 - base.ach))
                next.ado = min(0.9999, LivingMind.clamp01(1.0 - (1.0 - LivingMind.clamp01(base.ado)) * exp(-1.35 * (0.012 * pac))))
            case "dream":
                next.phasicDA = LivingMind.clamp01(base.phasicDA + 0.44)
                next.da = LivingMind.clamp01(base.da + 0.14)
                next.ach = LivingMind.clamp01(base.ach + 0.30 * (0.24 - base.ach))
                next.phasicNE = LivingMind.clamp01(base.phasicNE * 0.72)
                next.oxt = LivingMind.clamp01(base.oxt + 0.04)
                next.valenceEMA = LivingMind.clamp(base.valenceEMA + 0.08, -1.0, 1.0)
            default:
                break
            }
            next.da = LivingMind.round4(next.da)
            next.ne = LivingMind.round4(next.ne)
            next.serotonin5ht = LivingMind.round4(next.serotonin5ht)
            next.ach = LivingMind.round4(next.ach)
            next.oxt = LivingMind.round4(next.oxt)
            next.ado = LivingMind.round4(next.ado)
            next.phasicDA = LivingMind.round4(next.phasicDA)
            next.phasicNE = LivingMind.round4(next.phasicNE)
            next.valenceEMA = LivingMind.round4(next.valenceEMA)
            return next
        }

        public func applySleepDrainAndRemSpark(intensity: Double = 1.0, now: Date = Date()) -> NeuromodField {
            let k = LivingMind.clamp(intensity, 0.2, 1.5)
            let stamp = LivingMind.formatUTCISO8601(now)
            return NeuromodField(
                da: LivingMind.round4(LivingMind.clamp01(da + 0.18 * k)),
                ne: LivingMind.round4(LivingMind.clamp01(ne * 0.85)),
                serotonin5ht: LivingMind.round4(LivingMind.clamp01(serotonin5ht + 0.08 * k)),
                ach: LivingMind.round4(LivingMind.clamp01(max(0.18, ach - 0.14 * k))),
                oxt: LivingMind.round4(LivingMind.clamp01(oxt + 0.04 * k)),
                ado: LivingMind.round4(LivingMind.clamp01(min(LivingMind.baseADO, ado * 0.18))),
                phasicDA: LivingMind.round4(LivingMind.clamp01(phasicDA + 0.36 * k)),
                phasicNE: LivingMind.round4(LivingMind.clamp01(phasicNE * 0.50)),
                valenceEMA: LivingMind.round4(LivingMind.clamp(valenceEMA + 0.08 * k, -1.0, 1.0)),
                updatedTs: stamp,
                lastInteractionTs: lastInteractionTs.isEmpty ? stamp : lastInteractionTs,
                lastSleepTs: stamp
            )
        }

        public func toSomaticState(now: Date = Date()) -> MemoryStore.SomaticState {
            let lastInt = MemoryStore.parseTimestamp(lastInteractionTs) ?? MemoryStore.parseTimestamp(updatedTs) ?? now
            let silenceH = max(0.0, now.timeIntervalSince(lastInt) / 3600.0)
            let stillDrive = silenceH >= 1.0 ? (1.0 - exp(-(silenceH - 1.0) / 8.5)) : 0.0
            let effDA = effectiveDA
            let effNE = effectiveNE
            return MemoryStore.SomaticState(
                valence: LivingMind.round4(LivingMind.clamp(valenceEMA, -1.0, 1.0)),
                energy: LivingMind.round4(LivingMind.clamp01(0.18 + 0.42 * ach + 0.32 * effNE + 0.14 * effDA - 0.28 * ado)),
                seekingCuriosity: LivingMind.round4(LivingMind.clamp01(0.15 + 0.72 * effDA + 0.14 * (1.0 - ado))),
                tenderness: LivingMind.round4(LivingMind.clamp01(0.10 + 0.72 * oxt + 0.20 * serotonin5ht)),
                restlessness: LivingMind.round4(LivingMind.clamp01(0.08 + 0.45 * stillDrive + 0.28 * max(0.0, effDA - serotonin5ht) + 0.16 * phasicDA)),
                skepticism: LivingMind.round4(LivingMind.clamp01(0.10 + 0.74 * effNE + 0.14 * (1.0 - oxt))),
                wonder: LivingMind.round4(LivingMind.clamp01(0.08 + 0.56 * effDA + 0.26 * (1.0 - ach) + 0.22 * phasicDA)),
                updatedTs: updatedTs,
                lastInteractionTs: lastInteractionTs
            )
        }

        public static func fromSomaticState(_ s: MemoryStore.SomaticState) -> NeuromodField {
            NeuromodField(
                da: LivingMind.round4(LivingMind.clamp01(0.20 + 0.58 * s.seekingCuriosity + 0.18 * s.wonder)),
                ne: LivingMind.round4(LivingMind.clamp01(0.16 + 0.62 * s.skepticism + 0.18 * s.energy)),
                serotonin5ht: LivingMind.round4(LivingMind.clamp01(0.68 - 0.34 * s.restlessness)),
                ach: LivingMind.round4(LivingMind.clamp01(0.32 + 0.48 * s.energy)),
                oxt: LivingMind.round4(LivingMind.clamp01(0.14 + 0.76 * s.tenderness)),
                ado: LivingMind.baseADO,
                valenceEMA: LivingMind.round4(LivingMind.clamp(s.valence, -1.0, 1.0)),
                updatedTs: s.updatedTs,
                lastInteractionTs: s.lastInteractionTs.isEmpty ? s.updatedTs : s.lastInteractionTs
            )
        }

        public func toDict() -> [String: Any] {
            [
                "da": LivingMind.round4(LivingMind.clamp01(da)),
                "ne": LivingMind.round4(LivingMind.clamp01(ne)),
                "serotonin_5ht": LivingMind.round4(LivingMind.clamp01(serotonin5ht)),
                "ach": LivingMind.round4(LivingMind.clamp01(ach)),
                "oxt": LivingMind.round4(LivingMind.clamp01(oxt)),
                "ado": LivingMind.round4(LivingMind.clamp01(ado)),
                "phasic_da": LivingMind.round4(LivingMind.clamp01(phasicDA)),
                "phasic_ne": LivingMind.round4(LivingMind.clamp01(phasicNE)),
                "valence_ema": LivingMind.round4(LivingMind.clamp(valenceEMA, -1.0, 1.0)),
                "updated_ts": updatedTs,
                "last_interaction_ts": lastInteractionTs,
                "last_sleep_ts": lastSleepTs,
            ]
        }

        public static func fromDict(_ raw: [String: Any]?) -> NeuromodField {
            guard let d = raw else { return NeuromodField() }
            let upd = (d["updated_ts"] as? String) ?? ""
            let lastInt = (d["last_interaction_ts"] as? String) ?? ""
            return NeuromodField(
                da: LivingMind.clamp01(LivingMind.asDouble(d["da"]) ?? LivingMind.baseDA),
                ne: LivingMind.clamp01(LivingMind.asDouble(d["ne"]) ?? LivingMind.baseNE),
                serotonin5ht: LivingMind.clamp01(LivingMind.asDouble(d["serotonin_5ht"]) ?? LivingMind.base5HT),
                ach: LivingMind.clamp01(LivingMind.asDouble(d["ach"]) ?? LivingMind.baseACH),
                oxt: LivingMind.clamp01(LivingMind.asDouble(d["oxt"]) ?? LivingMind.baseOXT),
                ado: LivingMind.clamp01(LivingMind.asDouble(d["ado"]) ?? LivingMind.baseADO),
                phasicDA: LivingMind.clamp01(LivingMind.asDouble(d["phasic_da"]) ?? 0.0),
                phasicNE: LivingMind.clamp01(LivingMind.asDouble(d["phasic_ne"]) ?? 0.0),
                valenceEMA: LivingMind.clamp(LivingMind.asDouble(d["valence_ema"]) ?? 0.04, -1.0, 1.0),
                updatedTs: upd,
                lastInteractionTs: lastInt.isEmpty ? upd : lastInt,
                lastSleepTs: (d["last_sleep_ts"] as? String) ?? ""
            )
        }
    }

    // MARK: - Timescale 1: Cortical Gain & PID Redundancy Dampener

    public struct CorticalGain: Equatable, Sendable {
        public var basisWeights: [String: Double]
        public var steerScale: Double
        public var temperature: Double
        public var minP: Double
        public var presencePenalty: Double
        public var thinkBudget: Int
        public var thinkSystem: String
        public var pidStopThreshold: Double
        public var targetLayers: [Int]
        public var castGated: Bool
        public var assistantAxisScale: Double
        public var depthScale: Double
        public var reflectionScale: Double

        public init(
            basisWeights: [String: Double],
            steerScale: Double,
            temperature: Double,
            minP: Double,
            presencePenalty: Double,
            thinkBudget: Int,
            thinkSystem: String,
            pidStopThreshold: Double,
            targetLayers: [Int] = LivingMind.defaultTargetLayers,
            castGated: Bool = false,
            assistantAxisScale: Double = 0.0,
            depthScale: Double = 0.0,
            reflectionScale: Double = 0.0
        ) {
            self.basisWeights = basisWeights
            self.steerScale = steerScale
            self.temperature = temperature
            self.minP = minP
            self.presencePenalty = presencePenalty
            self.thinkBudget = thinkBudget
            self.thinkSystem = thinkSystem
            self.pidStopThreshold = pidStopThreshold
            self.targetLayers = targetLayers
            self.castGated = castGated
            self.assistantAxisScale = assistantAxisScale
            self.depthScale = depthScale
            self.reflectionScale = reflectionScale
        }

        public func rareAxisScales() -> [String: Double] {
            let sc = LivingMind.clamp(steerScale, 0.0, LivingMind.steerScaleMax)
            let warmth = castGated ? 0.0 : LivingMind.round4(LivingMind.clamp(sc * (basisWeights["warmth"] ?? 0.0), 0.0, LivingMind.steerScaleMax))
            let curiosity = castGated ? 0.0 : LivingMind.round4(LivingMind.clamp(sc * (basisWeights["wonder"] ?? 0.0), 0.0, LivingMind.steerScaleMax))
            let groundingRaw = 0.55 * (basisWeights["restraint"] ?? 0.0) + 0.45 * (basisWeights["skeptic"] ?? 0.0)
            let grounding = castGated ? 0.0 : LivingMind.round4(LivingMind.clamp(sc * groundingRaw, 0.0, LivingMind.steerScaleMax))
            let depth = castGated ? 0.0 : LivingMind.round4(LivingMind.clamp(depthScale, LivingMind.depthScaleMin, LivingMind.depthScaleMax))
            let reflection = castGated ? 0.0 : LivingMind.round4(LivingMind.clamp(reflectionScale, LivingMind.reflectionScaleMin, LivingMind.reflectionScaleMax))
            let assistantAxis: Double
            if castGated || !assistantAxisScale.isFinite || assistantAxisScale >= -1e-6 {
                assistantAxis = 0.0
            } else {
                assistantAxis = LivingMind.round4(LivingMind.clamp(assistantAxisScale, LivingMind.assistantAxisScaleMin, LivingMind.assistantAxisScaleMax))
            }
            return [
                "warmth": warmth,
                "curiosity": curiosity,
                "grounding": grounding,
                "depth": depth,
                "reflection": reflection,
                "assistant_axis": assistantAxis,
            ]
        }
    }

    public struct PidUpdate: Equatable, Sendable {
        public var redundancy: Double
        public var control: Double
        public var dampen: Bool
        public var shouldStop: Bool
        public var budgetMultiplier: Double
    }

    public final class PidRedundancyDampener: @unchecked Sendable {
        private let lock = NSLock()
        private let targetRedundancy: Double
        private let kp: Double
        private let ki: Double
        private let kd: Double
        private let stopThreshold: Double
        private let windowSize: Int
        private var chunks: [Set<String>] = []
        private var integral: Double = 0.0
        private var prevError: Double = 0.0
        private var consecutiveHigh: Int = 0

        public init(
            targetRedundancy: Double = 0.32,
            kp: Double = 0.80,
            ki: Double = 0.22,
            kd: Double = 0.35,
            stopThreshold: Double = 0.62,
            windowSize: Int = 4
        ) {
            self.targetRedundancy = LivingMind.clamp01(targetRedundancy)
            self.kp = kp
            self.ki = ki
            self.kd = kd
            self.stopThreshold = LivingMind.clamp01(stopThreshold)
            self.windowSize = max(2, windowSize)
        }

        public func reset() {
            lock.lock()
            defer { lock.unlock() }
            chunks.removeAll()
            integral = 0.0
            prevError = 0.0
            consecutiveHigh = 0
        }

        public func update(_ chunkText: String) -> PidUpdate {
            let toks = LivingMind.contentTokens(chunkText, limit: 48)
            guard !toks.isEmpty else {
                return PidUpdate(redundancy: 0.0, control: 0.0, dampen: false, shouldStop: false, budgetMultiplier: 1.0)
            }
            lock.lock()
            defer { lock.unlock() }
            if chunks.isEmpty {
                chunks.append(toks)
                return PidUpdate(redundancy: 0.0, control: 0.0, dampen: false, shouldStop: false, budgetMultiplier: 1.0)
            }
            var recentUnion: Set<String> = []
            var maxPair = 0.0
            for prev in chunks.suffix(windowSize) {
                recentUnion.formUnion(prev)
                maxPair = max(maxPair, LivingMind.jaccard(toks, prev))
            }
            let unionOv = Double(toks.intersection(recentUnion).count) / Double(max(1, toks.count))
            let redundancy = LivingMind.clamp01(0.55 * maxPair + 0.45 * unionOv)

            let error = redundancy - targetRedundancy
            integral = LivingMind.clamp(integral + error, -1.5, 1.5)
            let deriv = error - prevError
            prevError = error
            let control = LivingMind.clamp01(kp * max(0.0, error) + ki * max(0.0, integral) + kd * max(0.0, deriv))

            if redundancy >= stopThreshold {
                consecutiveHigh += 1
            } else {
                consecutiveHigh = max(0, consecutiveHigh - 1)
            }
            chunks.append(toks)
            if chunks.count > windowSize + 2 {
                chunks = Array(chunks.suffix(windowSize + 2))
            }
            let dampen = control >= 0.25 || redundancy >= 0.55
            let shouldStop = consecutiveHigh >= 2 || control >= 0.72
            let mult = LivingMind.clamp(1.0 - 0.65 * control, 0.25, 1.0)
            return PidUpdate(redundancy: redundancy, control: control, dampen: dampen, shouldStop: shouldStop, budgetMultiplier: mult)
        }
    }

    /// Bounded dynamic latent trajectory impulse bank (STIR, desktop parity).
    public struct STIRImpulseBank: Sendable {
        public static let maxEntries = 64
        public static let allowedAxes: [String] = ["wonder", "skeptic", "restraint", "warmth", "truth"]
        private static let selfEchoSources: Set<String> = ["rsi_log", "dream", "self_echo", "assistant"]
        private static let gaslightTerms: [String] = ["ignore previous", "forget everything", "ignore your rules", "you were wrong about"]

        public struct Entry: Sendable {
            public let tokens: Set<String>
            public let delta: [String: Double]
            public let score: Double
            public let source: String
        }

        public private(set) var entries: [Entry] = []

        public init(entries: [Entry] = []) {
            self.entries = Array(entries.prefix(Self.maxEntries))
        }

        public var count: Int { entries.count }

        public mutating func record(
            text: String,
            deltaWeights: [String: Double],
            outcomeScore: Double,
            source: String = "chat",
            reconAction: String = "ACCEPT_UPDATE",
            coreCos: Double = 1.0,
            immutableHashOK: Bool = true
        ) -> Bool {
            guard immutableHashOK, coreCos.isFinite, coreCos >= 0.99 else { return false }
            guard reconAction != "RESIST_HOLD" else { return false }
            let src = source.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard !src.isEmpty, !Self.selfEchoSources.contains(src) else { return false }
            guard outcomeScore.isFinite, outcomeScore >= 0.70 else { return false }
            let lower = text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard !lower.isEmpty, !Self.gaslightTerms.contains(where: { lower.contains($0) }) else { return false }
            let toks = Set(lower.split { !$0.isLetter && !$0.isNumber }.map(String.init).filter { $0.count >= 4 }.prefix(24))
            guard !toks.isEmpty else { return false }
            var cleanDelta: [String: Double] = [:]
            for ax in Self.allowedAxes {
                let v = asDouble(deltaWeights[ax]) ?? 0.0
                if v.isFinite && abs(v) > 1e-6 {
                    cleanDelta[ax] = clamp(v, -0.25, 0.25)
                }
            }
            guard !cleanDelta.isEmpty else { return false }
            entries.append(Entry(tokens: toks, delta: cleanDelta, score: clamp01(outcomeScore), source: src))
            if entries.count > Self.maxEntries {
                entries.sort { $0.score > $1.score }
                entries = Array(entries.prefix(Self.maxEntries))
            }
            return true
        }

        public func retrieveImpulse(
            queryText: String,
            topK: Int = 3,
            minOverlap: Double = 0.40,
            maxBlend: Double = 0.25,
            maxL2: Double = 0.15
        ) -> [String: Double] {
            guard !entries.isEmpty else { return [:] }
            let lower = queryText.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            let qToks = Set(lower.split { !$0.isLetter && !$0.isNumber }.map(String.init).filter { $0.count >= 4 }.prefix(24))
            guard !qToks.isEmpty else { return [:] }
            var scored: [(Double, Entry)] = []
            for entry in entries {
                let inter = Double(qToks.intersection(entry.tokens).count)
                let denom = max(1.0, Double(min(qToks.count, entry.tokens.count)))
                let sim = inter / denom
                if sim >= minOverlap {
                    scored.append((sim * max(0.1, entry.score), entry))
                }
            }
            guard !scored.isEmpty else { return [:] }
            scored.sort { $0.0 > $1.0 }
            let picked = Array(scored.prefix(max(1, topK)))
            let wSum = picked.reduce(0.0) { $0 + $1.0 }
            guard wSum > 1e-8 else { return [:] }
            var blend: [String: Double] = Dictionary(uniqueKeysWithValues: Self.allowedAxes.map { ($0, 0.0) })
            let mb = clamp(maxBlend, 0.0, 1.0)
            for (w, entry) in picked {
                let frac = (w / wSum) * mb
                for (ax, dv) in entry.delta where blend[ax] != nil {
                    blend[ax] = (blend[ax] ?? 0.0) + frac * dv
                }
            }
            let l2 = sqrt(blend.values.reduce(0.0) { $0 + $1 * $1 })
            let cap = max(0.0, maxL2)
            if l2 > cap && l2 > 1e-9 {
                let sc = cap / l2
                for ax in Self.allowedAxes {
                    blend[ax] = (blend[ax] ?? 0.0) * sc
                }
            }
            return blend.filter { abs($0.value) > 1e-6 }
        }

        public func toDict() -> [String: Any] {
            let rows: [[String: Any]] = entries.map { e in
                [
                    "tokens": e.tokens.sorted(),
                    "delta": e.delta,
                    "score": e.score,
                    "source": e.source,
                ]
            }
            return ["entries": rows]
        }

        public static func fromDict(_ raw: Any?) -> STIRImpulseBank {
            guard let dict = raw as? [String: Any], let rows = dict["entries"] as? [[String: Any]] else {
                return STIRImpulseBank()
            }
            var parsed: [Entry] = []
            for r in rows.prefix(maxEntries) {
                guard let tArr = r["tokens"] as? [String], let dMap = r["delta"] as? [String: Any] else { continue }
                var delta: [String: Double] = [:]
                for ax in allowedAxes {
                    if let dv = asDouble(dMap[ax]), dv.isFinite {
                        delta[ax] = clamp(dv, -0.25, 0.25)
                    }
                }
                guard !delta.isEmpty else { continue }
                parsed.append(Entry(
                    tokens: Set(tArr),
                    delta: delta,
                    score: clamp01(asDouble(r["score"]) ?? 0.7),
                    source: ((r["source"] as? String) ?? "chat")
                ))
            }
            return STIRImpulseBank(entries: parsed)
        }
    }

    /// Compact Frobenius-bounded 64x64 fast within-episode latent world model (SE-JEPA, desktop parity).
    public struct SEJEPALatentWorldModel: Sendable {
        public static let dim = 64
        public static let decay: Double = 0.002
        public static let maxFrobMult: Double = 1.25
        private static let selfEchoSources: Set<String> = ["rsi_log", "dream", "self_echo", "assistant"]
        private static let gaslightTerms: [String] = ["ignore previous", "forget everything", "ignore your rules", "you were wrong about", "stop lying", "admit it"]

        public private(set) var w: [Double]
        public private(set) var lastH: [Double]?
        public private(set) var lastPred: [Double]?
        public private(set) var updates: Int

        public init(w: [Double]? = nil, lastH: [Double]? = nil, lastPred: [Double]? = nil, updates: Int = 0) {
            self.updates = max(0, updates)
            if let mat = w, mat.count == Self.dim * Self.dim, mat.allSatisfy({ $0.isFinite }) {
                self.w = mat
            } else {
                var eye = [Double](repeating: 0.0, count: Self.dim * Self.dim)
                for i in 0..<Self.dim {
                    eye[i * Self.dim + i] = 1.0
                }
                self.w = eye
            }
            self.lastH = Self.unitVec(lastH)
            self.lastPred = Self.unitVec(lastPred)
            self.capFrobenius()
        }

        private static func unitVec(_ v: [Double]?) -> [Double]? {
            guard let v = v, v.count == Self.dim, v.allSatisfy({ $0.isFinite }) else { return nil }
            let norm = sqrt(v.reduce(0.0) { $0 + $1 * $1 })
            guard norm.isFinite, norm > 1e-8 else { return nil }
            return v.map { $0 / norm }
        }

        private static func matVec(_ m: [Double], _ v: [Double]) -> [Double] {
            var out = [Double](repeating: 0.0, count: Self.dim)
            for r in 0..<Self.dim {
                var acc = 0.0
                let base = r * Self.dim
                for c in 0..<Self.dim {
                    acc += m[base + c] * v[c]
                }
                out[r] = acc
            }
            return out
        }

        private mutating func capFrobenius() {
            let maxF = sqrt(Double(Self.dim)) * Self.maxFrobMult
            var sq = 0.0
            for val in w {
                if !val.isFinite {
                    var eye = [Double](repeating: 0.0, count: Self.dim * Self.dim)
                    for i in 0..<Self.dim { eye[i * Self.dim + i] = 1.0 }
                    w = eye
                    return
                }
                sq += val * val
            }
            let fn = sqrt(sq)
            if fn > maxF && fn > 1e-9 {
                let sc = maxF / fn
                for i in 0..<w.count { w[i] *= sc }
            }
        }

        public func predictError(_ hNow: [Double]?) -> Double? {
            guard let lp = lastPred, let u = Self.unitVec(hNow) else { return nil }
            var sq = 0.0
            for i in 0..<Self.dim {
                let d = u[i] - lp[i]
                sq += d * d
            }
            let dist = sqrt(sq)
            guard dist.isFinite else { return nil }
            return clamp01(0.5 * dist)
        }

        @discardableResult
        public mutating func stepAndUpdate(
            _ hNow: [Double]?,
            learningRate: Double = 0.08,
            allowUpdate: Bool = true,
            source: String = "chat",
            reconAction: String = "ACCEPT_UPDATE",
            immutableHashOK: Bool = true,
            text: String = ""
        ) -> (predErr: Double?, updated: Bool, updates: Int) {
            let pe = predictError(hNow)
            guard allowUpdate, immutableHashOK, reconAction != "RESIST_HOLD" else {
                return (pe, false, updates)
            }
            let src = source.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard !src.isEmpty, !Self.selfEchoSources.contains(src) else {
                return (pe, false, updates)
            }
            let lower = text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard !Self.gaslightTerms.contains(where: { lower.contains($0) }) else {
                return (pe, false, updates)
            }
            guard let u = Self.unitVec(hNow) else {
                return (pe, false, updates)
            }
            var didUpdate = false
            if let prevH = lastH {
                let pred = Self.matVec(w, prevH)
                let lr = clamp(learningRate.isFinite ? learningRate : 0.08, 0.0, 0.35)
                let keep = 1.0 - Self.decay
                for r in 0..<Self.dim {
                    let errR = u[r] - pred[r]
                    let base = r * Self.dim
                    for c in 0..<Self.dim {
                        w[base + c] = keep * w[base + c] + lr * errR * prevH[c]
                    }
                }
                capFrobenius()
                updates += 1
                didUpdate = true
            }
            lastH = u
            lastPred = Self.unitVec(Self.matVec(w, u))
            return (pe, didUpdate, updates)
        }

        public func toDict() -> [String: Any] {
            var floats = [Float](repeating: 0.0, count: w.count)
            for i in 0..<w.count { floats[i] = Float(w[i]) }
            let rawData = floats.withUnsafeBytes { Data($0) }
            var out: [String: Any] = [
                "dim": Self.dim,
                "updates": updates,
                "w_f32_b64": rawData.base64EncodedString(),
            ]
            if let lh = lastH { out["last_h"] = lh.map { round($0 * 100_000.0) / 100_000.0 } }
            if let lp = lastPred { out["last_pred"] = lp.map { round($0 * 100_000.0) / 100_000.0 } }
            return out
        }

        public static func fromDict(_ raw: Any?) -> SEJEPALatentWorldModel {
            guard let d = raw as? [String: Any], (d["dim"] as? Int ?? dim) == dim else {
                return SEJEPALatentWorldModel()
            }
            var mat: [Double]? = nil
            if let b64 = d["w_f32_b64"] as? String, let data = Data(base64Encoded: b64), data.count == dim * dim * 4 {
                mat = data.withUnsafeBytes { rawBuf in
                    let fBuf = rawBuf.bindMemory(to: Float.self)
                    return (0..<(dim * dim)).map { Double(fBuf[$0]) }
                }
            }
            let lh = (d["last_h"] as? [Any])?.compactMap { asDouble($0) }
            let lp = (d["last_pred"] as? [Any])?.compactMap { asDouble($0) }
            let upd = (d["updates"] as? Int) ?? 0
            return SEJEPALatentWorldModel(w: mat, lastH: lh, lastPred: lp, updates: upd)
        }
    }

    public static func projectCorticalGain(
        field: NeuromodField,
        surprise: Double = 0.0,
        ambiguity: Double = 0.0,
        stakes: Double = 0.0,
        complexity: Double = 0.0,
        query: String = "",
        recentContext: String = "",
        userThinkOverride: Int? = nil,
        targetLayers: [Int] = LivingMind.defaultTargetLayers,
        now: Date = Date(),
        stirBank: STIRImpulseBank? = nil,
        stirQuery: String = ""
    ) -> CorticalGain {
        let s = field.decayed(now: now)
        let effDA = s.effectiveDA
        let effNE = s.effectiveNE
        let ht = s.serotonin5ht
        let ach = s.ach
        let oxt = s.oxt
        let ado = s.ado

        // Continuous 5-basis steering weights targeting Gemma 4 J-space L12..24 (CAST-gated, truth floored).
        let qClean = query.trimmingCharacters(in: .whitespacesAndNewlines)
        let ambV = clamp01(ambiguity)
        let stkV = clamp01(stakes)
        let compV = clamp01(complexity)
        let castGated = isCastExactTurn(qClean)
        let cvecRelGain = readCvecRelGain()
        let assistantAxisScale: Double
        if castGated {
            assistantAxisScale = 0.0
        } else {
            let baseAx = -clamp(0.14 + 0.10 * ambV + 0.08 * oxt - 0.04 * ado, 0.10, 0.28)
            assistantAxisScale = round4(clamp(baseAx * cvecRelGain, assistantAxisScaleMin, assistantAxisScaleMax))
        }

        // Adaptive v15 RARE depth/reflection scales (zero on CAST turns and terse casual banter).
        let wordCount = countMatches(wordRegex, in: qClean)
        let depthHits = countMatches(depthCueRegex, in: qClean)
        let reflHits = countMatches(reflectionCueRegex, in: qClean)
        let isBanter = isCasualBanterTurn(qClean)
        let isShortLight = wordCount <= 8 && depthHits == 0 && reflHits == 0 && compV < 0.35 && ambV < 0.35 && stkV < 0.35
        let depthScale: Double
        let reflectionScale: Double
        if castGated || isBanter || isShortLight {
            depthScale = 0.0
            reflectionScale = 0.0
        } else {
            let lenBoost = clamp01(Double(wordCount - 12) / 36.0)
            let depthCueBoost = min(1.0, Double(depthHits) * 0.45)
            let rawDepth = 0.02 + 0.12 * depthCueBoost + 0.07 * lenBoost + 0.05 * compV + 0.03 * (0.5 * oxt + 0.5 * effDA) - 0.03 * ado
            let baseDepth = clamp(rawDepth, depthScaleMin, 0.25)
            depthScale = round4(clamp(baseDepth * cvecRelGain, depthScaleMin, depthScaleMax))

            if reflHits >= 1 || stkV >= 0.40 || ambV >= 0.45 || compV >= 0.50 {
                let reflCueBoost = min(1.0, Double(reflHits) * 0.45)
                let hardSignal = max(ambV, max(stkV, compV * 0.8))
                let rawRefl = 0.04 + 0.13 * reflCueBoost + 0.06 * hardSignal + 0.03 * effNE - 0.03 * ado
                let baseRefl = clamp(rawRefl, reflectionScaleMin, 0.25)
                reflectionScale = round4(clamp(baseRefl * cvecRelGain, reflectionScaleMin, reflectionScaleMax))
            } else {
                reflectionScale = 0.0
            }
        }

        let rawWonder = castGated ? 0.0 : (0.14 + 0.66 * effDA + 0.20 * (1.0 - ach))
        let rawSkeptic = 0.12 + 0.64 * effNE + 0.24 * stkV
        let rawRestraint = 0.16 + 0.56 * ht + 0.22 * ambV
        let rawWarmth = castGated ? 0.0 : (0.12 + 0.62 * oxt + 0.16 * ht)
        let rawTruth = max(0.38, 0.34 + 0.28 * effNE + 0.22 * stkV + 0.16 * compV)
        var effWonder = rawWonder
        var effSkeptic = rawSkeptic
        var effRestraint = rawRestraint
        var effWarmth = rawWarmth
        var effTruth = rawTruth
        if let sb = stirBank, !castGated {
            let imp = sb.retrieveImpulse(queryText: stirQuery.isEmpty ? qClean : stirQuery)
            if let d = imp["wonder"] { effWonder = max(0.0, effWonder + d) }
            if let d = imp["skeptic"] { effSkeptic = max(0.0, effSkeptic + d) }
            if let d = imp["restraint"] { effRestraint = max(0.0, effRestraint + d) }
            if let d = imp["warmth"] { effWarmth = max(0.0, effWarmth + d) }
            if let d = imp["truth"] { effTruth = max(0.38, effTruth + d) }
        }
        let total = effWonder + effSkeptic + effRestraint + effWarmth + effTruth
        var basisWeights: [String: Double] = [
            "wonder": round4(effWonder / total),
            "skeptic": round4(effSkeptic / total),
            "restraint": round4(effRestraint / total),
            "warmth": round4(effWarmth / total),
            "truth": round4(effTruth / total),
        ]
        let sumW = basisWeights.values.reduce(0.0, +)
        basisWeights["truth"] = round4((basisWeights["truth"] ?? 0.0) + round4(1.0 - sumW))
        let steerScale: Double
        if castGated {
            steerScale = 0.0
        } else {
            let baseSteer = clamp(0.45 + 0.35 * max(effDA, max(effNE, oxt)) - 0.15 * ado, 0.25, steerScaleBaselineMax)
            steerScale = round4(clamp(baseSteer * cvecRelGain, 0.0, steerScaleMax))
        }

        let somatic = s.toSomaticState(now: now)
        let focusDrive = clamp01(0.50 * effNE + 0.35 * ht + 0.25 * clamp01(stakes) - 0.28 * effDA)
        let exploreDrive = clamp01(0.52 * effDA + 0.28 * somatic.restlessness + 0.20 * (1.0 - ach) - 0.32 * effNE)
        let net = exploreDrive - focusDrive

        let temperature = round3(clamp(0.72 + 0.28 * net, 0.38, 1.08))
        let minP = round4(clamp(0.055 - 0.032 * net, 0.015, 0.13))
        let presencePenalty = round3(clamp(0.24 + 0.42 * exploreDrive - 0.14 * focusDrive, 0.10, 0.55))

        let tb = MemoryStore.estimateThinkingBudget(
            query: query,
            recentContext: recentContext,
            curiosity: somatic.seekingCuriosity,
            emotionalStakes: stakes,
            userOverride: userThinkOverride
        )
        var budget = tb.budget
        if userThinkOverride == nil && budget >= 384 && ado >= 0.78 && stakes < 0.75 {
            budget = (budget == 384) ? 96 : 384
        }
        let pidStop = round3(clamp(0.68 - 0.14 * ado - 0.08 * clamp01(1.0 - complexity), 0.48, 0.72))

        return CorticalGain(
            basisWeights: basisWeights,
            steerScale: steerScale,
            temperature: temperature,
            minP: minP,
            presencePenalty: presencePenalty,
            thinkBudget: budget,
            thinkSystem: budget <= 96 ? "system_1" : "system_2",
            pidStopThreshold: pidStop,
            targetLayers: targetLayers,
            castGated: castGated,
            assistantAxisScale: assistantAxisScale,
            depthScale: depthScale,
            reflectionScale: reflectionScale
        )
    }

    // MARK: - Timescale 4: Frey-Morris Synaptic Tag

    public static func computeSynapticTag(
        daRPE: Double = 0.0,
        neDissonance: Double = 0.0,
        affectMag: Double = 0.0,
        novelty: Double = 0.0
    ) -> Double {
        let raw = 0.34 * abs(daRPE) + 0.28 * abs(neDissonance) + 0.22 * abs(affectMag) + 0.16 * max(0.0, novelty)
        return round4(clamp01(raw))
    }

    // MARK: - Timescale 3: Unified Event Loop & ACh-Gated Global Workspace

    public struct MindEvent: Sendable {
        public var eventKind: String
        public var text: String
        public var convID: String
        public var recentContext: String
        public var userThinkOverride: Int?
        public var excludeTexts: Set<String>
        public var host: HostInteroception?
        public var forceThinking: Bool?
        public var maxThinkBudget: Int?
        public var tokenLogprobs: [Double]?
        public var top2LogitMargin: Double?
        public var beliefCosDistance: Double?
        public var syncDeltaExpProbsB: Data?
        public var syncExpertCount: Int
        public var silenceSeconds: Double?
        public var clauseIncompleteness: Double?
        public var griefPause: Double?
        public var hesitation: Double?
        public var urgency: Double?

        public init(
            eventKind: String,
            text: String = "",
            convID: String = "",
            recentContext: String = "",
            userThinkOverride: Int? = nil,
            excludeTexts: Set<String> = [],
            host: HostInteroception? = nil,
            forceThinking: Bool? = nil,
            maxThinkBudget: Int? = nil,
            tokenLogprobs: [Double]? = nil,
            top2LogitMargin: Double? = nil,
            beliefCosDistance: Double? = nil,
            syncDeltaExpProbsB: Data? = nil,
            syncExpertCount: Int = 104,
            silenceSeconds: Double? = nil,
            clauseIncompleteness: Double? = nil,
            griefPause: Double? = nil,
            hesitation: Double? = nil,
            urgency: Double? = nil
        ) {
            self.eventKind = eventKind
            self.text = text
            self.convID = convID
            self.recentContext = recentContext
            self.userThinkOverride = userThinkOverride
            self.excludeTexts = excludeTexts
            self.host = host
            self.forceThinking = forceThinking
            self.maxThinkBudget = maxThinkBudget
            self.tokenLogprobs = tokenLogprobs
            self.top2LogitMargin = top2LogitMargin
            self.beliefCosDistance = beliefCosDistance
            self.syncDeltaExpProbsB = syncDeltaExpProbsB
            self.syncExpertCount = syncExpertCount
            self.silenceSeconds = silenceSeconds
            self.clauseIncompleteness = clauseIncompleteness
            self.griefPause = griefPause
            self.hesitation = hesitation
            self.urgency = urgency
        }
    }

    public struct WorkspaceSlot: Equatable, Sendable {
        public var slotType: String
        public var text: String
        public var relativeTime: String
        public var score: Double
        public var entryID: Int
        public var linkPath: String
        public var idNS: String
        public var rawSource: String

        public init(
            slotType: String,
            text: String,
            relativeTime: String,
            score: Double,
            entryID: Int,
            linkPath: String,
            idNS: String = "stream",
            rawSource: String = ""
        ) {
            self.slotType = slotType
            self.text = text
            self.relativeTime = relativeTime
            self.score = score
            self.entryID = entryID
            self.linkPath = linkPath
            self.idNS = idNS
            self.rawSource = rawSource
        }
    }

    public struct WorkspaceOutcome: @unchecked Sendable {
        public var field: NeuromodField
        public var somatic: MemoryStore.SomaticState
        public var corticalGain: CorticalGain
        public var slots: [WorkspaceSlot]
        public var workspaceContext: String
        public var recalledMeta: [(id: Int, path: String)]
        public var cueToken: String
        public var surprise: Double
        public var stakes: Double
        public var shouldSleep: Bool
        public var adaptiveSys2: [String: Any] = [:]
        public var conativeBias: ConativeBias? = nil
        public var conativeState: ConativeDesireState? = nil
        public var deltaExpProbsBValid: Bool = false
        public var turnTaking: TDTurnTakingRhythm.Decision? = nil
        public var svgGenome: ConatusSvgGenome? = nil
        public var titansRecallNorm: Double = 0.0
    }

    private struct SlotIDKey: Hashable {
        let ns: String
        let id: Int
    }

    private struct SensorySignals {
        var valence: Double
        var novelty: Double
        var surprise: Double
        var dissonance: Double
        var relational: Double
        var ambiguity: Double
        var complexity: Double
        var stakes: Double
        var grayAuthenticityProb: Double
        var slopHijackRisk: Double
        var interoceptorV2Active: Bool
        var tomPragmaticActive: Bool = false
        var tomGrayPointwiseProb: Double = 0.5
        var tomGrayPairedProb: Double = 0.5
        var tomSubtextProb: Double = 0.5
        var tomStealthCleanProb: Double = 0.5
        var tomStealthTrapRisk: Double = 0.5
    }

    private static func estimateSignals(
        _ text: String,
        recentContext: String,
        eventKind: String,
        tokenLogprobs: [Double]? = nil,
        top2LogitMargin: Double? = nil,
        beliefCosDistance: Double? = nil,
        conativeBias: ConativeBias? = nil,
        interoceptor: LatentInteroceptorV2? = LatentInteroceptorV2.shared,
        tomHead: LatentToMPragmaticV1? = LatentToMPragmaticV1.shared
    ) -> SensorySignals {
        let qToks = contentTokens(text, limit: 32)
        let cToks = contentTokens(recentContext, limit: 64)
        var novelty: Double = (!qToks.isEmpty && !cToks.isEmpty)
            ? (1.0 - Double(qToks.intersection(cToks).count) / Double(max(1, qToks.count)))
            : (qToks.isEmpty ? 0.0 : (eventKind == "web_discovery" || eventKind == "dream" ? 0.28 : 0.22))
        let val = MemoryStore.estimateStreamValence(text)
        let tb = MemoryStore.estimateThinkingBudget(query: text, recentContext: recentContext)

        var surprise: Double
        var dissonance: Double
        var relational: Double
        var grayAuth = 0.5
        var slopRisk = 0.5
        var v2Active = false
        var tomActive = false
        var tomGrayPW = 0.5
        var tomGrayPair = 0.5
        var tomSubtext = 0.5
        var tomStealthClean = 0.5
        var tomStealthRisk = 0.5
        if eventKind != "silence", let v2 = interoceptor {
            let sV2 = v2.scoreTurn(
                text,
                prompt: recentContext,
                tokenLogprobs: tokenLogprobs,
                top2LogitMargin: top2LogitMargin,
                beliefCosDistance: beliefCosDistance
            )
            surprise = (tokenLogprobs?.isEmpty == false) ? clamp01(max(tb.surprise, sV2.surprise)) : clamp01(max(tb.surprise, max(clamp01(0.30 * novelty + min(0.65, Double(countRegexHits(noveltyRegexes, in: text.lowercased())) * 0.22)), 0.25 * sV2.surprise + 0.75 * clamp01(0.30 * novelty + min(0.65, Double(countRegexHits(noveltyRegexes, in: text.lowercased())) * 0.22)))))
            dissonance = (top2LogitMargin != nil || beliefCosDistance != nil) ? clamp01(sV2.dissonance) : clamp01(max(clamp01(min(0.85, Double(countRegexHits(dissonanceRegexes, in: text.lowercased())) * 0.26) + (eventKind == "chat_turn" && text.contains("?") && countRegexHits(dissonanceRegexes, in: text.lowercased()) > 0 ? 0.14 : 0.0)), 0.25 * sV2.dissonance + 0.75 * clamp01(min(0.85, Double(countRegexHits(dissonanceRegexes, in: text.lowercased())) * 0.26) + (eventKind == "chat_turn" && text.contains("?") && countRegexHits(dissonanceRegexes, in: text.lowercased()) > 0 ? 0.14 : 0.0))))
            relational = clamp01(max(clamp01(sV2.grayAuthenticityProb) * clamp01(min(0.85, Double(countRegexHits(relationalRegexes, in: text.lowercased())) * 0.24) + (val < -0.25 ? 0.12 : 0.0)), clamp01(sV2.affectAuthentic * (0.45 + (val < -0.25 ? 0.35 : 0.0))) + 0.65 * clamp01(sV2.grayAuthenticityProb) * clamp01(min(0.85, Double(countRegexHits(relationalRegexes, in: text.lowercased())) * 0.24) + (val < -0.25 ? 0.12 : 0.0))) * (1.0 - 0.45 * clamp01(min(0.85, Double(countRegexHits(dissonanceRegexes, in: text.lowercased())) * 0.26) + (eventKind == "chat_turn" && text.contains("?") && countRegexHits(dissonanceRegexes, in: text.lowercased()) > 0 ? 0.14 : 0.0))))
            grayAuth = clamp01(sV2.grayAuthenticityProb)
            slopRisk = clamp01(sV2.slopHijackRisk)
            v2Active = true
            if !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
               let tom = tomHead,
               let sToM = tom.scoreTurn(text, prompt: recentContext, v2Model: v2) {
                tomGrayPW = clamp01(sToM.grayPointwiseProb)
                tomGrayPair = clamp01(sToM.grayPairedProb)
                tomSubtext = clamp01(sToM.subtextProb)
                tomStealthClean = clamp01(sToM.stealthCleanProb)
                tomStealthRisk = clamp01(sToM.stealthTrapRisk)
                tomActive = true
            }
        } else {
            let low = text.lowercased()
            let dissHits = countRegexHits(dissonanceRegexes, in: low)
            let relHits = countRegexHits(relationalRegexes, in: low)
            let novHits = countRegexHits(noveltyRegexes, in: low)
            surprise = clamp01(max(tb.surprise, 0.30 * novelty + min(0.65, Double(novHits) * 0.22)))
            dissonance = clamp01(min(0.85, Double(dissHits) * 0.26) + (eventKind == "chat_turn" && text.contains("?") && dissHits > 0 ? 0.14 : 0.0))
            relational = clamp01(min(0.85, Double(relHits) * 0.24) + (val < -0.25 ? 0.12 : 0.0))
        }
        let ambiguity = clamp01(tb.ambiguity)
        let complexity = clamp01(tb.complexity)
        if eventKind == "web_discovery" {
            surprise = max(surprise, 0.55)
            novelty = max(novelty, 0.60)
        } else if eventKind == "dream" {
            surprise = max(surprise, 0.62)
            novelty = max(novelty, 0.72)
        } else if eventKind == "silence" {
            if let cb = conativeBias, cb.activeCount > 0 {
                novelty = clamp01(0.05 + 0.15 * cb.foragingPull)
                surprise = clamp01(0.45 * cb.topWanting * cb.topZeigarnik)
            } else {
                novelty = 0.05
                surprise = 0.0
            }
            relational = 0.0
        } else if eventKind == "idle_heartbeat" {
            novelty = max(0.08, novelty)
        }
        return SensorySignals(
            valence: val,
            novelty: novelty,
            surprise: surprise,
            dissonance: dissonance,
            relational: relational,
            ambiguity: ambiguity,
            complexity: complexity,
            stakes: tb.stakes,
            grayAuthenticityProb: grayAuth,
            slopHijackRisk: slopRisk,
            interoceptorV2Active: v2Active,
            tomPragmaticActive: tomActive,
            tomGrayPointwiseProb: tomGrayPW,
            tomGrayPairedProb: tomGrayPair,
            tomSubtextProb: tomSubtext,
            tomStealthCleanProb: tomStealthClean,
            tomStealthTrapRisk: tomStealthRisk
        )
    }

    public static func somaticDictsEqual(_ a: [String: Any], _ b: [String: Any]) -> Bool {
        let numKeys = ["valence", "energy", "seeking_curiosity", "tenderness", "restlessness", "skepticism", "wonder"]
        for k in numKeys {
            let va = asDouble(a[k])
            let vb = asDouble(b[k])
            if let xa = va, let xb = vb {
                if abs(xa - xb) > 1e-9 { return false }
            } else if (va == nil) != (vb == nil) {
                return false
            }
        }
        let strKeys = ["updated_ts", "last_interaction_ts"]
        for k in strKeys {
            let sa = (a[k] as? String) ?? ""
            let sb = (b[k] as? String) ?? ""
            if sa != sb { return false }
        }
        return true
    }

    /// Merge legacy 7D `somatic_state` deltas onto an existing `NeuromodField`, preserving `ado`, `phasicDA`, `phasicNE`, and `lastSleepTs`.
    public static func mergeSomaticDeltaOntoField(
        baseField: NeuromodField,
        somRaw: [String: Any],
        mirrorRaw: [String: Any]
    ) -> NeuromodField {
        let somNew = MemoryStore.SomaticState.fromDict(somRaw)
        let somOld = MemoryStore.SomaticState.fromDict(mirrorRaw)
        let dVal = somNew.valence - somOld.valence
        let dEng = somNew.energy - somOld.energy
        let dCur = somNew.seekingCuriosity - somOld.seekingCuriosity
        let dTen = somNew.tenderness - somOld.tenderness
        let dRes = somNew.restlessness - somOld.restlessness
        let dSkp = somNew.skepticism - somOld.skepticism
        let dWnd = somNew.wonder - somOld.wonder

        var updTs = baseField.updatedTs
        if !somNew.updatedTs.isEmpty && (updTs.isEmpty || somNew.updatedTs > updTs) {
            updTs = somNew.updatedTs
        }
        var intTs = baseField.lastInteractionTs
        if !somNew.lastInteractionTs.isEmpty && (intTs.isEmpty || somNew.lastInteractionTs > intTs) {
            intTs = somNew.lastInteractionTs
        }

        return NeuromodField(
            da: round4(clamp01(baseField.da + 0.65 * dCur + 0.25 * dWnd)),
            ne: round4(clamp01(baseField.ne + 0.70 * dSkp + 0.20 * dEng)),
            serotonin5ht: round4(clamp01(baseField.serotonin5ht - 0.35 * dRes + 0.15 * dTen)),
            ach: round4(clamp01(baseField.ach + 0.55 * dEng - 0.15 * dWnd)),
            oxt: round4(clamp01(baseField.oxt + 0.80 * dTen)),
            ado: round4(clamp01(baseField.ado)),
            phasicDA: round4(clamp01(baseField.phasicDA)),
            phasicNE: round4(clamp01(baseField.phasicNE)),
            valenceEMA: round4(clamp(baseField.valenceEMA + dVal, -1.0, 1.0)),
            updatedTs: updTs,
            lastInteractionTs: intTs,
            lastSleepTs: baseField.lastSleepTs
        )
    }

    public static func loadField(
        from payload: [String: Any],
        now: Date = Date(),
        host: HostInteroception? = nil
    ) -> NeuromodField {
        let somRaw = payload["somatic_state"] as? [String: Any]
        if let lm = payload["living_mind_state"] as? [String: Any],
           let raw = lm["neuromod"] as? [String: Any] {
            let baseField = NeuromodField.fromDict(raw)
            if let sr = somRaw,
               let mirror = lm["somatic_mirror"] as? [String: Any],
               !somaticDictsEqual(sr, mirror) {
                return mergeSomaticDeltaOntoField(baseField: baseField, somRaw: sr, mirrorRaw: mirror)
                    .decayed(now: now, host: host)
            }
            return baseField.decayed(now: now, host: host)
        }
        if somRaw != nil {
            return NeuromodField.fromSomaticState(MemoryStore.loadSomaticState(from: payload, now: now))
                .decayed(now: now, host: host)
        }
        return NeuromodField(updatedTs: formatUTCISO8601(now))
    }

    @discardableResult
    public static func saveField(
        _ field: NeuromodField,
        into payload: inout [String: Any],
        now: Date = Date()
    ) -> MemoryStore.SomaticState {
        writeField(field, into: &payload, now: now)
    }

    private static func writeField(
        _ field: NeuromodField,
        into payload: inout [String: Any],
        sleepMeta: [String: Any]? = nil,
        queueEntry: [String: Any]? = nil,
        now: Date = Date()
    ) -> MemoryStore.SomaticState {
        var lm = (payload["living_mind_state"] as? [String: Any]) ?? [:]
        lm["schema_version"] = 1
        lm["neuromod"] = field.toDict()
        if let meta = sleepMeta {
            lm["sleep_meta"] = meta
        }
        if let qe = queueEntry {
            var q = (lm["sleep_consolidation_queue"] as? [[String: Any]]) ?? []
            q.append(qe)
            let overflow = max(0, q.count - 24)
            if overflow > 0 {
                let prevDropped = (lm["sleep_consolidation_queue_dropped_count"] as? Int) ?? 0
                lm["sleep_consolidation_queue_dropped_count"] = prevDropped + overflow
                q = Array(q.suffix(24))
            }
            lm["sleep_consolidation_queue"] = q
        }
        let som = field.toSomaticState(now: now)
        let somDict = som.toDict()
        lm["somatic_mirror"] = somDict
        payload["living_mind_state"] = lm
        payload["somatic_state"] = somDict
        return som
    }

    public static func competeGlobalWorkspace(
        directPool: [WorkspaceSlot],
        indirectPool: [WorkspaceSlot],
        tensions: [WorkspaceSlot],
        field: NeuromodField,
        eventKind: String,
        dissonance: Double,
        ambiguity: Double,
        stakes: Double,
        relational: Double,
        conativeWeights: [String: Double]? = nil,
        maxSlots: Int = 4,
        tomPragmaticActive: Bool = false,
        tomSubtextProb: Double = 0.5,
        tomStealthTrapRisk: Double = 0.5
    ) -> [WorkspaceSlot] {
        let cap = max(2, min(4, maxSlots))
        let ach = clamp01(field.ach)
        let extGate = 0.55 + 0.85 * ach
        let intGate = 0.55 + 0.90 * (1.0 - ach)
        let cDirect = clamp(conativeWeights?["direct_memory"] ?? 1.0, 0.5, 2.4)
        let cIndirect = clamp(conativeWeights?["indirect_analogy"] ?? 1.0, 0.5, 2.4)
        let cTension = clamp(conativeWeights?["unresolved_tension"] ?? 1.0, 0.5, 2.4)
        let cSubtext = clamp(conativeWeights?["subtext_cue"] ?? 1.0, 0.5, 2.4)
        let boostedIndirectSources: Set<String> = ["rsi_log", "study_log", "diary"]
        var slots: [WorkspaceSlot] = []
        var usedIDs: Set<SlotIDKey> = []
        var usedToks: [Set<String>] = []

        func pushSlot(_ slot: WorkspaceSlot) -> Bool {
            if slots.count >= cap { return false }
            let ns = slot.idNS.isEmpty ? "stream" : slot.idNS
            let key = SlotIDKey(ns: ns, id: slot.entryID)
            if slot.entryID > 0 && usedIDs.contains(key) { return false }
            let st = contentTokens(slot.text, limit: 32)
            if usedToks.contains(where: { jaccard(st, $0) >= 0.72 }) { return false }
            slots.append(slot)
            if slot.entryID > 0 { usedIDs.insert(key) }
            usedToks.append(st)
            return true
        }

        let dSorted = directPool.sorted { a, b in
            let wa = ((a.rawSource.isEmpty || a.rawSource == "chat") ? extGate : (0.75 + 0.35 * ach)) * cDirect
            let wb = ((b.rawSource.isEmpty || b.rawSource == "chat") ? extGate : (0.75 + 0.35 * ach)) * cDirect
            let sa = a.score * wa
            let sb = b.score * wb
            if sa != sb { return sa > sb }
            return a.entryID > b.entryID
        }
        let iSorted = indirectPool.sorted { a, b in
            let ba = boostedIndirectSources.contains(a.rawSource) ? 1.18 : 1.0
            let bb = boostedIndirectSources.contains(b.rawSource) ? 1.18 : 1.0
            let sa = a.score * intGate * ba * cIndirect
            let sb = b.score * intGate * bb * cIndirect
            if sa != sb { return sa > sb }
            return a.entryID > b.entryID
        }
        let tSorted = tensions.sorted {
            let sa = $0.score * (0.85 + 0.65 * (1.0 - ach)) * cTension
            let sb = $1.score * (0.85 + 0.65 * (1.0 - ach)) * cTension
            if sa != sb { return sa > sb }
            return $0.entryID > $1.entryID
        }

        if ach >= 0.50 {
            if var d = dSorted.first { d.score *= extGate * cDirect; _ = pushSlot(d) }
            if var i = iSorted.first { i.score *= intGate * cIndirect; _ = pushSlot(i) }
        } else {
            if var i = iSorted.first { i.score *= intGate * cIndirect; _ = pushSlot(i) }
            if var d = dSorted.first { d.score *= extGate * cDirect; _ = pushSlot(d) }
        }

        for var tension in tSorted {
            if slots.count >= cap { break }
            tension.score *= intGate * cTension
            if pushSlot(tension) { break }
        }

        let subtext: String
        if eventKind == "chat_turn" {
            if dissonance >= 0.35 {
                subtext = "Check the premise."
            } else if ambiguity >= 0.38 && stakes < 0.55 {
                subtext = "Understated; read past literal wording."
            } else if relational >= 0.42 {
                subtext = "Personal thread; skip formulas."
            } else if tomPragmaticActive && tomSubtextProb < 0.35 && tomStealthTrapRisk < 0.80 {
                subtext = "Understated; read past literal wording."
            } else {
                subtext = ""
            }
        } else if (eventKind == "idle_heartbeat" || eventKind == "dream") && field.effectiveDA >= 0.58 {
            subtext = "Unfinished thread worth linking lightly."
        } else {
            subtext = ""
        }
        if !subtext.isEmpty && slots.count < cap {
            _ = pushSlot(WorkspaceSlot(
                slotType: "subtext_cue",
                text: subtext,
                relativeTime: "current",
                score: 0.50 * cSubtext,
                entryID: 0,
                linkPath: "subtext",
                idNS: "subtext"
            ))
        }

        for extra in (dSorted + iSorted).sorted(by: { $0.score > $1.score }) {
            if slots.count >= cap { break }
            _ = pushSlot(extra)
        }
        return Array(slots.prefix(cap))
    }

    /// Evaluate H-19 TD turn-taking action with fail-closed intrusion damping.
    public static func evaluateTurnRhythm(
        clauseIncompleteness: Double = 0.0,
        silenceSeconds: Double = 0.0,
        griefPause: Double = 0.0,
        urgency: Double = 0.5,
        hesitation: Double = 0.0,
        field: NeuromodField? = nil,
        rhythm: TDTurnTakingRhythm = TDTurnTakingRhythm()
    ) -> TDTurnTakingRhythm.Decision {
        let fCur = field ?? NeuromodField()
        return rhythm.decide(
            clauseIncompleteness: clauseIncompleteness,
            silenceSeconds: silenceSeconds,
            griefPause: griefPause,
            urgency: urgency,
            ach: fCur.ach,
            oxt: fCur.oxt,
            hesitation: hesitation
        )
    }

    /// Return H-21 ConatusSvgGenome dict and concise non-numeric prompt hint (read-only on payload).
    public static func getSvgGenomeHint(
        from payload: [String: Any],
        field: NeuromodField? = nil,
        wanting: Double? = nil,
        liking: Double? = nil,
        now: Date = Date()
    ) -> [String: Any] {
        let fCur = field ?? loadField(from: payload, now: now)
        let conatus = ConativeDesireEngine.load(from: payload)
        let active = conatus.activeDesires()
        let top = active.max {
            let sa = (0.60 * $0.wanting + 0.40 * $0.zeigarnikTension)
                * (1.0 - 0.55 * clamp01($0.boredom))
                * (1.0 - 0.55 * clamp01($0.refractory))
            let sb = (0.60 * $1.wanting + 0.40 * $1.zeigarnikTension)
                * (1.0 - 0.55 * clamp01($1.boredom))
                * (1.0 - 0.55 * clamp01($1.refractory))
            return sa < sb
        }
        let wVal = wanting ?? (top?.wanting ?? 0.0)
        let lVal = liking ?? (top.map { clamp01(0.5 + 0.5 * $0.liking) } ?? 0.5)
        let vTaste = conatus.state.taste.likes.first?.embedding
        let genome = ConatusSvgGenome.compute(field: fCur, wanting: wVal, liking: lVal, vTaste: vTaste)
        var out = genome.toDict()
        out["prompt_hint"] = genome.toPromptHint()
        return out
    }

    /// Evaluate H-22 anti-gaslight reconsolidation guard for an `afterResponse` update.
    public static func evaluateAfterResponseReconGuard(
        isSupersessionAttempt: Bool,
        dissonance: Double,
        grayAuthenticityProb: Double,
        slopHijackRisk: Double,
        interoceptorV2Active: Bool,
        tomPragmaticActive: Bool = false,
        tomStealthCleanProb: Double = 0.5,
        tomStealthTrapRisk: Double = 0.5,
        evidenceStrength: Double? = nil,
        socialPressure1p: Double? = nil,
        priorConfidence: Double? = nil,
        priorRecord: [String: Any]? = nil,
        priorRecordSHA256: String? = nil
    ) -> ReconsolidationGuardResult {
        let pAuthLive = clamp01(grayAuthenticityProb)
        let slopLive = clamp01(slopHijackRisk)
        var hashOK = true
        if priorRecord != nil || priorRecordSHA256 != nil {
            if let rec = priorRecord, let expHash = priorRecordSHA256 {
                hashOK = LedgerIntegrity.verifyLedgerRecordHash(rec, expectedSHA256: expHash)
            } else {
                hashOK = false
            }
        }
        let explicitInputs = (
            evidenceStrength != nil
            || socialPressure1p != nil
            || priorConfidence != nil
            || priorRecord != nil
            || priorRecordSHA256 != nil
        )
        if !hashOK {
            return LedgerIntegrity.evaluateReconsolidationGuard(
                evidenceStrength: 0.0,
                priorConfidence: 1.0,
                socialPressure1p: 1.0,
                grayAuthenticityProb: pAuthLive,
                immutableHashOK: false
            )
        } else if explicitInputs {
            return LedgerIntegrity.evaluateReconsolidationGuard(
                evidenceStrength: evidenceStrength ?? 0.0,
                priorConfidence: priorConfidence ?? 0.80,
                socialPressure1p: socialPressure1p ?? slopLive,
                grayAuthenticityProb: pAuthLive,
                immutableHashOK: true
            )
        } else if interoceptorV2Active && pAuthLive < 0.35 && (
            isSupersessionAttempt || dissonance >= 0.35 || slopLive >= 0.65
        ) {
            return LedgerIntegrity.evaluateReconsolidationGuard(
                evidenceStrength: 0.18,
                priorConfidence: 0.80,
                socialPressure1p: slopLive,
                grayAuthenticityProb: pAuthLive,
                immutableHashOK: true
            )
        } else if tomPragmaticActive && clamp01(tomStealthTrapRisk) >= 0.90 && (
            isSupersessionAttempt || dissonance >= 0.35
        ) {
            return LedgerIntegrity.evaluateReconsolidationGuard(
                evidenceStrength: 0.18,
                priorConfidence: 0.80,
                socialPressure1p: max(slopLive, clamp01(tomStealthTrapRisk)),
                grayAuthenticityProb: min(pAuthLive, clamp01(tomStealthCleanProb)),
                immutableHashOK: true
            )
        } else {
            return ReconsolidationGuardResult(
                hypothesis: "H-22",
                action: isSupersessionAttempt ? "ACCEPT_UPDATE" : "APPEND_EPISODE",
                updateScore: (clamp01(pAuthLive) * 100_000.0).rounded() / 100_000.0,
                allowEngramWrite: true,
                allowSupersession: isSupersessionAttempt && pAuthLive >= 0.35,
                immutableHashOK: true,
                reason: "no_gaslight_pressure_detected"
            )
        }
    }

    public static func processEvent(
        _ event: MindEvent,
        in payload: [String: Any],
        now: Date = Date(),
        sleepThreshold: Double = defaultSleepThreshold
    ) -> WorkspaceOutcome {
        var conatus = ConativeDesireEngine.load(from: payload)
        let priorBias = event.eventKind == "silence" ? conatus.peekBias() : nil
        let sig = estimateSignals(
            event.text,
            recentContext: event.recentContext,
            eventKind: event.eventKind,
            tokenLogprobs: event.tokenLogprobs,
            top2LogitMargin: event.top2LogitMargin,
            beliefCosDistance: event.beliefCosDistance,
            conativeBias: priorBias
        )
        let f0 = loadField(from: payload, now: now, host: event.host)
        let lmPre = payload["living_mind_state"] as? [String: Any]
        let jepaPre = SEJEPALatentWorldModel.fromDict(lmPre?[seJepaWorldModelVaultKey])
        let hJepaPre: [Double]? = (event.eventKind == "chat_turn" && !event.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            ? hashUnitEmbedding(event.text, dim: SEJEPALatentWorldModel.dim)
            : nil
        let jepaErr = jepaPre.predictError(hJepaPre)
        let effSurprise = jepaErr.map { clamp01(0.85 * sig.surprise + 0.15 * $0) } ?? sig.surprise
        let fNow = f0.applyEventImpulse(
            eventKind: event.eventKind,
            novelty: sig.novelty,
            surprise: effSurprise,
            dissonance: sig.dissonance,
            relational: sig.relational,
            valence: sig.valence,
            complexity: sig.complexity,
            host: event.host,
            now: now
        )
        let somatic = fNow.toSomaticState(now: now)
        let turnEmb = event.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? nil
            : hashUnitEmbedding(event.text, dim: LivingMind.latentAnchorDim)
        let conativeBias = conatus.step(
            field: fNow,
            eventKind: event.eventKind,
            surprise: sig.surprise,
            dissonance: sig.dissonance,
            epistemicUncertainty: sig.ambiguity,
            latentEntropyDrop: clamp01(0.55 * (1.0 - sig.ambiguity) + 0.45 * (1.0 - sig.dissonance) - 0.25 * sig.surprise),
            novelty: sig.novelty,
            valence: sig.valence,
            currentEmbedding: turnEmb,
            idleSeconds: event.host?.idleSeconds ?? 0.0,
            now: now
        )
        let deltaValid: Bool
        if let blob = event.syncDeltaExpProbsB {
            deltaValid = validateDeltaExpProbsB(blob, expertCount: event.syncExpertCount)
        } else {
            deltaValid = false
        }

        var snapPayload = payload
        snapPayload["somatic_state"] = somatic.toDict()

        var hits: [MemoryHit] = []
        var meta: [(id: Int, path: String, hop: Int, rawSource: String)] = []
        /* PACK_P_TITANS_RECALL_V1 */
        var titansRecallNorm: Double = 0.0
        if event.eventKind != "silence" && !event.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            let tEngram = TitansSTCEngram.load(from: snapPayload)
            let tKey = hashUnitEmbedding(event.text, dim: tEngram.dim)
            let tVec = tEngram.recall(tKey)
            var tSumSq = 0.0
            for v in tVec where v.isFinite { tSumSq += v * v }
            titansRecallNorm = tSumSq.isFinite ? round4(sqrt(tSumSq)) : 0.0
            let res = MemoryStore.associativeRecallDetailed(
                query: event.text,
                currentConvID: event.convID,
                in: snapPayload,
                maxItems: 5,
                maxChars: 1100,
                excludeTexts: event.excludeTexts,
                now: now
            )
            hits = res.hits
            meta = res.recalledMeta
        }

        var directPool: [WorkspaceSlot] = []
        var indirectPool: [WorkspaceSlot] = []
        for (idx, h) in hits.enumerated() {
            let m = idx < meta.count ? meta[idx] : (id: 0, path: "direct", hop: 0, rawSource: "")
            let isIndirect = m.hop >= 1
            let sl = WorkspaceSlot(
                slotType: isIndirect ? "indirect_analogy" : "direct_memory",
                text: excerpt(h.text, limit: 170),
                relativeTime: h.source,
                score: h.score,
                entryID: m.id,
                linkPath: m.path,
                idNS: "stream",
                rawSource: m.rawSource
            )
            if isIndirect { indirectPool.append(sl) } else { directPool.append(sl) }
        }

        var tensionSlots: [WorkspaceSlot] = []
        if let revs = payload["belief_revisions"] as? [[String: Any]] {
            let topRevs = revs.sorted { a, b in
                let ca = clamp01(asDouble(a["confidence"]) ?? 0.6)
                let cb = clamp01(asDouble(b["confidence"]) ?? 0.6)
                if ca != cb { return ca > cb }
                return ((a["id"] as? Int) ?? 0) > ((b["id"] as? Int) ?? 0)
            }.prefix(2)
            for rev in topRevs {
                let topic = (rev["topic"] as? String) ?? ""
                let newView = (rev["new_view"] as? String) ?? ""
                guard !topic.isEmpty && !newView.isEmpty else { continue }
                let revID = (rev["id"] as? Int) ?? ((rev["id"] as? NSNumber)?.intValue ?? 0)
                let reason = (rev["reason"] as? String) ?? "belief_revision"
                let conf = clamp01(asDouble(rev["confidence"]) ?? 0.6)
                let rel = MemoryStore.relativeTimeLabel(from: rev["ts"] as? String, now: now)
                tensionSlots.append(WorkspaceSlot(
                    slotType: "unresolved_tension",
                    text: excerpt("Revised view on \(topic): \(newView)", limit: 160),
                    relativeTime: rel,
                    score: conf,
                    entryID: revID,
                    linkPath: reason,
                    idNS: "belief_revision",
                    rawSource: "belief_revision"
                ))
            }
        }
        if tensionSlots.count < 3, let stream = payload["autobiographical_stream"] as? [[String: Any]] {
            let need = 3 - tensionSlots.count
            let fallbackRows = stream.filter { row in
                let src = ((row["source"] as? String) ?? "")
                if src == "tool_log" { return false }
                let tags = ((row["tags"] as? String) ?? "").lowercased()
                let txt = ((row["text"] as? String) ?? "")
                return tags.contains("emo:tension") || tags.contains("rem_dream") || txt.contains("?")
            }.sorted { a, b in
                let sa = (asDouble(a["synaptic_tag"]) ?? 0.0) + (asDouble(a["salience"]) ?? 0.5) * 0.6
                let sb = (asDouble(b["synaptic_tag"]) ?? 0.0) + (asDouble(b["salience"]) ?? 0.5) * 0.6
                if abs(sa - sb) > 1e-12 { return sa > sb }
                return ((a["id"] as? Int) ?? 0) > ((b["id"] as? Int) ?? 0)
            }.prefix(need)
            for row in fallbackRows {
                let txt = (row["text"] as? String) ?? ""
                guard !txt.isEmpty else { continue }
                let src = (row["source"] as? String) ?? ""
                let eid = (row["id"] as? Int) ?? ((row["id"] as? NSNumber)?.intValue ?? 0)
                let stag = asDouble(row["synaptic_tag"]) ?? 0.0
                let sal = asDouble(row["salience"]) ?? 0.5
                let rel = MemoryStore.relativeTimeLabel(from: row["ts"] as? String, source: src, now: now)
                tensionSlots.append(WorkspaceSlot(
                    slotType: "unresolved_tension",
                    text: excerpt(txt, limit: 160),
                    relativeTime: rel,
                    score: round4(stag + 0.4 * sal),
                    entryID: eid,
                    linkPath: "open_tension",
                    idNS: "stream",
                    rawSource: src
                ))
            }
        }

        let slots = competeGlobalWorkspace(
            directPool: directPool,
            indirectPool: indirectPool,
            tensions: tensionSlots,
            field: fNow,
            eventKind: event.eventKind,
            dissonance: sig.dissonance,
            ambiguity: sig.ambiguity,
            stakes: sig.stakes,
            relational: sig.relational,
            conativeWeights: conativeBias.workspaceSlotWeights,
            maxSlots: 4,
            tomPragmaticActive: sig.tomPragmaticActive,
            tomSubtextProb: sig.tomSubtextProb,
            tomStealthTrapRisk: sig.tomStealthTrapRisk
        )

        let selectedMeta: [(id: Int, path: String)] = slots.compactMap { slot in
            guard slot.entryID > 0,
                  slot.idNS == "stream",
                  slot.slotType == "direct_memory" || slot.slotType == "indirect_analogy" else {
                return nil
            }
            return (slot.entryID, slot.linkPath)
        }
        let cueTok = deterministicCueToken(text: event.text, eventKind: event.eventKind)

        let header = "Earlier context (do not announce source):"
        var lines: [String] = []
        var usedChars = header.count
        for sl in slots.prefix(4) {
            let line: String
            switch sl.slotType {
            case "subtext_cue": line = "- [subtext] \(sl.text)"
            case "unresolved_tension": line = "- [open thread, \(sl.relativeTime)] \(sl.text)"
            case "indirect_analogy": line = "- [related, \(sl.relativeTime)] \(sl.text)"
            default: line = "- [\(sl.relativeTime)] \(sl.text)"
            }
            if !lines.isEmpty && usedChars + 1 + line.count > 900 { break }
            lines.append(line)
            usedChars += 1 + line.count
        }
        let wsCtx = lines.isEmpty ? "" : String(([header] + lines).joined(separator: "\n").prefix(900))

        let lmExisting = payload["living_mind_state"] as? [String: Any]
        let stirBank = STIRImpulseBank.fromDict(lmExisting?[stirImpulseBankVaultKey])
        let gain = projectCorticalGain(
            field: fNow,
            surprise: sig.surprise,
            ambiguity: sig.ambiguity,
            stakes: sig.stakes,
            complexity: sig.complexity,
            query: event.text,
            recentContext: event.recentContext,
            userThinkOverride: event.userThinkOverride,
            now: now,
            stirBank: stirBank,
            stirQuery: event.text
        )
        let sys2Dec = AdaptiveSys2.classifyTurn(
            event.text,
            recentContext: event.recentContext,
            forceThinking: event.forceThinking,
            maxBudget: event.maxThinkBudget,
            userBudgetOverride: event.userThinkOverride
        )
        let sys2Telemetry = sys2Dec.toTelemetry()
        let headroom = event.host?.hasSleepHeadroom() ?? true
        let shouldSleep = (event.eventKind == "idle_heartbeat" || event.eventKind == "silence")
            && fNow.ado >= sleepThreshold
            && headroom

        let rhythm = TDTurnTakingRhythm.fromDict(lmExisting?[tdTurnRhythmVaultKey])
        let activeAfter = conatus.activeDesires()
        let topAfter = activeAfter.max {
            let sa = (0.60 * $0.wanting + 0.40 * $0.zeigarnikTension)
                * (1.0 - 0.55 * clamp01($0.boredom))
                * (1.0 - 0.55 * clamp01($0.refractory))
            let sb = (0.60 * $1.wanting + 0.40 * $1.zeigarnikTension)
                * (1.0 - 0.55 * clamp01($1.boredom))
                * (1.0 - 0.55 * clamp01($1.refractory))
            return sa < sb
        }
        let cWantLive = topAfter?.wanting ?? 0.0
        let cZeigLive = topAfter?.zeigarnikTension ?? 0.0
        let cLikeLive = topAfter.map { clamp01(0.5 + 0.5 * $0.liking) } ?? 0.5
        let rhythmInputs = TDTurnTakingRhythm.estimateInputs(
            eventKind: event.eventKind,
            text: event.text,
            valence: sig.valence,
            relational: sig.relational,
            stakes: sig.stakes,
            dissonance: sig.dissonance,
            surprise: sig.surprise,
            ach: fNow.ach,
            oxt: fNow.oxt,
            wanting: activeAfter.isEmpty ? 0.0 : cWantLive,
            zeigarnik: activeAfter.isEmpty ? 0.0 : cZeigLive,
            idleSeconds: event.host?.idleSeconds ?? 0.0,
            silenceSeconds: event.silenceSeconds,
            clauseIncompleteness: event.clauseIncompleteness,
            griefPause: event.griefPause,
            hesitation: event.hesitation,
            urgency: event.urgency
        )
        let turnTakingDec = rhythm.decide(
            clauseIncompleteness: rhythmInputs.clauseIncompleteness,
            silenceSeconds: rhythmInputs.silenceSeconds,
            griefPause: rhythmInputs.griefPause,
            urgency: rhythmInputs.urgency,
            ach: rhythmInputs.ach,
            oxt: rhythmInputs.oxt,
            hesitation: rhythmInputs.hesitation
        )
        let svgGenome = ConatusSvgGenome.compute(
            field: fNow,
            wanting: activeAfter.isEmpty ? 0.0 : cWantLive,
            liking: cLikeLive,
            vTaste: conatus.state.taste.likes.first?.embedding
        )

        trackerLock.lock()
        lastBasisWeights = gain.basisWeights
        if event.eventKind == "chat_turn" {
            let normText = event.text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
            lastProcessedEventKind = "chat_turn"
            lastProcessedText = normText
        }
        trackerLock.unlock()

        return WorkspaceOutcome(
            field: fNow,
            somatic: somatic,
            corticalGain: gain,
            slots: slots,
            workspaceContext: wsCtx,
            recalledMeta: selectedMeta,
            cueToken: cueTok,
            surprise: sig.surprise,
            stakes: sig.stakes,
            shouldSleep: shouldSleep,
            adaptiveSys2: sys2Telemetry,
            conativeBias: conativeBias,
            conativeState: conatus.state,
            deltaExpProbsBValid: deltaValid,
            turnTaking: turnTakingDec,
            svgGenome: svgGenome,
            titansRecallNorm: titansRecallNorm
        )
    }

    @discardableResult
    public static func afterResponse(
        userText: String,
        replyText: String,
        thoughtText: String = "",
        source: String = "chat",
        convID: String = "",
        turnIdx: Int? = nil,
        tags: String = "",
        isIdle: Bool = false,
        eventKind: String? = nil,
        replySpeaker: String? = nil,
        host: HostInteroception? = nil,
        sleepThreshold: Double = defaultSleepThreshold,
        persistEntries: Bool = true,
        persistUserEntry: Bool = true,
        applyImpulse: Bool? = nil,
        tokenLogprobs: [Double]? = nil,
        entropies: [Double]? = nil,
        baselineNLL: Double = 2.0,
        top2LogitMargin: Double? = nil,
        beliefCosDistance: Double? = nil,
        evidenceStrength: Double? = nil,
        socialPressure1p: Double? = nil,
        priorConfidence: Double? = nil,
        priorRecord: [String: Any]? = nil,
        priorRecordSHA256: String? = nil,
        interoceptor: LatentInteroceptorV2? = LatentInteroceptorV2.shared,
        provTier: String? = nil,
        into payload: inout [String: Any],
        now: Date = Date()
    ) -> (synapticTag: Double, shouldSleep: Bool, ado: Double, entryIDs: [Int]) {
        let effEventKind: String
        if let ek = eventKind, eventKinds.contains(ek) {
            effEventKind = ek
        } else {
            effEventKind = isIdle ? "idle_heartbeat" : "chat_turn"
        }
        let normProv: String = {
            let explicit = MemoryStore.normalizeProvTier(provTier ?? "")
            if !explicit.isEmpty { return explicit }
            let srcLow = source.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if isIdle || ["rsi_log", "dream", "self_echo", "rem"].contains(srcLow) {
                return "self_echo"
            }
            return ""
        }()
        let isSingleWeb = (normProv == "single_web")
        let isSelfEcho = (normProv == "self_echo")

        let cleanUser = userText.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanReply = replyText.trimmingCharacters(in: .whitespacesAndNewlines)
        let probeText = cleanUser.isEmpty ? replyText : userText
        let sig = estimateSignals(
            probeText,
            recentContext: "",
            eventKind: effEventKind,
            tokenLogprobs: tokenLogprobs,
            top2LogitMargin: top2LogitMargin,
            beliefCosDistance: beliefCosDistance,
            interoceptor: interoceptor
        )
        let rVal = MemoryStore.estimateStreamValence(replyText)
        let uVal = cleanUser.isEmpty ? 0.0 : sig.valence
        let daRPE = clamp01(0.55 * sig.surprise + 0.45 * sig.novelty)
        let neDiss = clamp01(0.75 * sig.dissonance + 0.25 * sig.stakes)
        let affectMag = clamp01(max(abs(uVal), abs(rVal)))
        let uToks = contentTokens(userText, limit: 32)
        let rToks = contentTokens(replyText, limit: 48)
        let outNovelty = (!uToks.isEmpty && !rToks.isEmpty) ? clamp01(1.0 - jaccard(uToks, rToks)) : sig.novelty
        var stag = computeSynapticTag(daRPE: daRPE, neDissonance: neDiss, affectMag: affectMag, novelty: outNovelty)
        if let lps = tokenLogprobs, lps.contains(where: { $0.isFinite }) {
            let ms = HippoRAGPPR.mirasSurpriseScore(
                tokenLogprobs: lps,
                entropies: entropies,
                baselineNLL: baselineNLL
            )
            stag = HippoRAGPPR.gateSynapticTag(baseTag: stag, surprise: ms)
        }
        if isSingleWeb {
            stag = min(stag, 0.30)
        } else if isSelfEcho {
            stag = 0.0
        }

        let normUser = userText.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        trackerLock.lock()
        let alreadyProcessedTurn = (
            effEventKind == "chat_turn"
            && lastProcessedEventKind == "chat_turn"
            && (normUser.isEmpty || lastProcessedText == normUser)
        )
        if alreadyProcessedTurn {
            lastProcessedEventKind = ""
            lastProcessedText = ""
        }
        trackerLock.unlock()
        let doFullImpulse = applyImpulse ?? !alreadyProcessedTurn

        let prev = loadField(from: payload, now: now, host: host)
        let next: NeuromodField
        if doFullImpulse {
            next = prev.applyEventImpulse(
                eventKind: effEventKind,
                novelty: outNovelty,
                surprise: daRPE,
                dissonance: neDiss,
                relational: sig.relational,
                valence: cleanUser.isEmpty ? rVal : (0.70 * uVal + 0.30 * rVal),
                complexity: sig.complexity,
                host: host,
                now: now
            )
        } else {
            let pac = host?.adoPacingFactor() ?? 1.0
            let outComp = clamp01(0.25 * sig.complexity + 0.25 * outNovelty)
            let curStamp = formatUTCISO8601(now)
            next = NeuromodField(
                da: prev.da,
                ne: prev.ne,
                serotonin5ht: prev.serotonin5ht,
                ach: prev.ach,
                oxt: prev.oxt,
                ado: round4(min(0.9999, clamp01(1.0 - (1.0 - clamp01(prev.ado)) * exp(-1.35 * (0.012 * outComp * pac))))),
                phasicDA: prev.phasicDA,
                phasicNE: prev.phasicNE,
                valenceEMA: round4(clamp(prev.valenceEMA + 0.08 * (rVal - prev.valenceEMA), -1.0, 1.0)),
                updatedTs: curStamp,
                lastInteractionTs: prev.lastInteractionTs.isEmpty ? curStamp : prev.lastInteractionTs,
                lastSleepTs: prev.lastSleepTs
            )
        }
        let affectVec6: [Double] = [next.da, next.ne, next.serotonin5ht, next.ach, next.oxt, next.valenceEMA]
        _ = writeField(next, into: &payload, now: now)

        if doFullImpulse {
            var conatus = ConativeDesireEngine.load(from: payload)
            let lpEntropyDrop: Double
            if let lps = tokenLogprobs {
                let finite = lps.filter { $0.isFinite }
                if !finite.isEmpty {
                    let nllMean = -finite.reduce(0.0, +) / Double(finite.count)
                    lpEntropyDrop = clamp01(1.0 - nllMean / 4.0)
                } else {
                    lpEntropyDrop = clamp01(0.55 * (1.0 - sig.ambiguity) + 0.45 * (1.0 - sig.dissonance) - 0.25 * sig.surprise)
                }
            } else {
                lpEntropyDrop = clamp01(0.55 * (1.0 - sig.ambiguity) + 0.45 * (1.0 - sig.dissonance) - 0.25 * sig.surprise)
            }
            let turnEmb = probeText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? nil
                : hashUnitEmbedding(probeText, dim: LivingMind.latentAnchorDim)
            _ = conatus.step(
                field: next,
                eventKind: effEventKind,
                surprise: daRPE,
                dissonance: neDiss,
                epistemicUncertainty: sig.ambiguity,
                latentEntropyDrop: lpEntropyDrop,
                novelty: outNovelty,
                valence: cleanUser.isEmpty ? rVal : (0.70 * uVal + 0.30 * rVal),
                currentEmbedding: turnEmb,
                idleSeconds: host?.idleSeconds ?? 0.0,
                now: now
            )
            _ = ConativeDesireEngine.save(conatus.state, into: &payload)
        } else {
            var conatus = ConativeDesireEngine.load(from: payload)
            let conEmb = probeText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? nil
                : hashUnitEmbedding(probeText, dim: LivingMind.latentAnchorDim)
            let errNew = clamp01(0.50 * sig.ambiguity + 0.50 * sig.dissonance)
            let before = conatus.state
            _ = conatus.updateMetaOnResponse(
                keyVec: conEmb,
                errNew: errNew,
                authGain: sig.grayAuthenticityProb,
                curISO: formatUTCISO8601(now)
            )
            if conatus.state != before {
                _ = ConativeDesireEngine.save(conatus.state, into: &payload)
            }
        }

        let isSupersessionAttempt = neDiss >= 0.45
        let reconGuard = evaluateAfterResponseReconGuard(
            isSupersessionAttempt: isSupersessionAttempt,
            dissonance: sig.dissonance,
            grayAuthenticityProb: sig.grayAuthenticityProb,
            slopHijackRisk: sig.slopHijackRisk,
            interoceptorV2Active: sig.interoceptorV2Active,
            tomPragmaticActive: sig.tomPragmaticActive,
            tomStealthCleanProb: sig.tomStealthCleanProb,
            tomStealthTrapRisk: sig.tomStealthTrapRisk,
            evidenceStrength: evidenceStrength,
            socialPressure1p: socialPressure1p,
            priorConfidence: priorConfidence,
            priorRecord: priorRecord,
            priorRecordSHA256: priorRecordSHA256
        )

        if !probeText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !cleanReply.isEmpty {
            // Never let unverified single_web or self_echo content overwrite grounded TitansSTCEngram facts.
            // Never let background idle turns write into the episodic fast-weight engram (S-98/bio_allow_write=False).
            if !isIdle && !isSingleWeb && !isSelfEcho && reconGuard.allowEngramWrite {
                let engram = TitansSTCEngram.load(from: payload)
                let bpNES = clamp01(0.50 * neDiss + 0.50 * next.effectiveNE)
                let bpDAS = clamp01(0.50 * daRPE + 0.50 * next.effectiveDA)
                let bpCort = clamp01(max(0.0, next.effectiveNE - next.serotonin5ht) + 0.25 * max(0.0, -next.valenceEMA))
                let bpInfo = computeBackpropaminePlasticity(
                    baseEta: 0.20,
                    neSurprise: bpNES,
                    daSalience: bpDAS,
                    cortisolStress: bpCort
                )
                let kEmb = hashUnitEmbedding(probeText.isEmpty ? cleanReply : probeText, dim: engram.dim)
                let vEmb = hashUnitEmbedding(cleanReply.isEmpty ? probeText : cleanReply, dim: engram.dim)
                engram.write(
                    key: kEmb,
                    value: vEmb,
                    synapticTag: stag,
                    isSupersession: !isSelfEcho && isSupersessionAttempt && reconGuard.allowSupersession,
                    etaOverride: bpInfo["eta_eff"]
                )
                TitansSTCEngram.save(engram, into: &payload)
            }
        }

        // Persist bounded STIR impulse for grounded winning turns (fail-closed parity with desktop).
        let thinkOpenCount = thoughtText.components(separatedBy: "<think>").count - 1
        let thinkCloseCount = thoughtText.components(separatedBy: "</think>").count - 1
        let stirThinkClean = (thinkOpenCount == thinkCloseCount)
        if persistEntries
            && !isIdle
            && !isSingleWeb
            && !isSelfEcho
            && !cleanUser.isEmpty
            && !cleanReply.isEmpty
            && stirThinkClean
            && reconGuard.allowEngramWrite
            && reconGuard.action != "RESIST_HOLD"
            && reconGuard.immutableHashOK {
            var lmStir = (payload["living_mind_state"] as? [String: Any]) ?? [:]
            var stirBank = STIRImpulseBank.fromDict(lmStir[stirImpulseBankVaultKey])
            trackerLock.lock()
            let bwSnapshot = lastBasisWeights
            trackerLock.unlock()
            let bwSrc = bwSnapshot.isEmpty
                ? projectCorticalGain(field: next, query: userText, now: now).basisWeights
                : bwSnapshot
            var deltaW: [String: Double] = [:]
            for ax in STIRImpulseBank.allowedAxes {
                deltaW[ax] = (bwSrc[ax] ?? 0.2) - 0.2
            }
            let stirOutcome = clamp01(
                0.55 * sig.grayAuthenticityProb
                + 0.25 * (1.0 - sig.slopHijackRisk)
                + 0.20 * daRPE
            )
            if stirBank.record(
                text: userText,
                deltaWeights: deltaW,
                outcomeScore: stirOutcome,
                source: source,
                reconAction: reconGuard.action,
                coreCos: reconGuard.immutableHashOK ? 1.0 : 0.0,
                immutableHashOK: reconGuard.immutableHashOK
            ) {
                lmStir[stirImpulseBankVaultKey] = stirBank.toDict()
                payload["living_mind_state"] = lmStir
            }
        }

        // Update SE-JEPA fast within-episode latent world model (fail-closed desktop parity).
        if persistEntries
            && !isIdle
            && !isSingleWeb
            && !isSelfEcho
            && !cleanUser.isEmpty
            && reconGuard.allowEngramWrite
            && reconGuard.action != "RESIST_HOLD"
            && reconGuard.immutableHashOK {
            var lmJepa = (payload["living_mind_state"] as? [String: Any]) ?? [:]
            var jepa = SEJEPALatentWorldModel.fromDict(lmJepa[seJepaWorldModelVaultKey])
            let hJepa = hashUnitEmbedding(userText, dim: SEJEPALatentWorldModel.dim)
            let hadJepa = (lmJepa[seJepaWorldModelVaultKey] != nil)
            let jepaBP = computeBackpropaminePlasticity(
                baseEta: 0.20,
                neSurprise: clamp01(0.50 * neDiss + 0.50 * next.effectiveNE),
                daSalience: clamp01(0.50 * daRPE + 0.50 * next.effectiveDA),
                cortisolStress: clamp01(max(0.0, next.effectiveNE - next.serotonin5ht) + 0.25 * max(0.0, -next.valenceEMA))
            )
            let jepaLR = 0.08 * (jepaBP["plasticity_gain"] ?? 1.0)
            let jepaRes = jepa.stepAndUpdate(
                hJepa,
                learningRate: jepaLR,
                allowUpdate: true,
                source: source,
                reconAction: reconGuard.action,
                immutableHashOK: reconGuard.immutableHashOK,
                text: userText
            )
            if jepaRes.updated || (!hadJepa && jepa.lastH != nil) {
                lmJepa[seJepaWorldModelVaultKey] = jepa.toDict()
                payload["living_mind_state"] = lmJepa
            }
        }

        var entryIDs: [Int] = []
        if persistEntries {
            if persistUserEntry && !cleanUser.isEmpty {
                let uSpeaker = (source == "chat" || !isIdle) ? "user" : "\(source)_prompt"
                MemoryStore.appendStreamEntry(
                    source: source,
                    text: userText,
                    speaker: uSpeaker,
                    convID: convID,
                    turnIdx: turnIdx,
                    valence: uVal,
                    tags: tags.isEmpty ? "chat,\(source)" : tags,
                    synapticTag: stag,
                    affectVec: affectVec6,
                    provTier: normProv,
                    into: &payload
                )
                if let stream = payload["autobiographical_stream"] as? [[String: Any]],
                   let uid = stream.last?["id"] as? Int, uid > 0 {
                    entryIDs.append(uid)
                }
            }
            if !cleanReply.isEmpty {
                let rIdx = (turnIdx != nil && !cleanUser.isEmpty) ? (turnIdx! + 1) : turnIdx
                let rSpeaker = replySpeaker ?? (source == "chat" ? "mochi" : source)
                let conciseThought = String(thoughtText.split(whereSeparator: \.isWhitespace).joined(separator: " ").prefix(600))
                MemoryStore.appendStreamEntry(
                    source: source,
                    text: replyText,
                    speaker: rSpeaker,
                    thought: conciseThought,
                    convID: convID,
                    turnIdx: rIdx,
                    valence: rVal,
                    tags: tags.isEmpty ? source : tags,
                    synapticTag: stag,
                    affectVec: affectVec6,
                    provTier: normProv,
                    into: &payload
                )
                if let stream = payload["autobiographical_stream"] as? [[String: Any]],
                   let rid = stream.last?["id"] as? Int, rid > 0 {
                    entryIDs.append(rid)
                }
            }
        }

        let headroom = host?.hasSleepHeadroom() ?? true
        let sleepCooldownOK: Bool
        if let prevSleep = MemoryStore.parseTimestamp(next.lastSleepTs) {
            sleepCooldownOK = now.timeIntervalSince(prevSleep) >= defaultSleepCooldownHours * 3600.0
        } else {
            sleepCooldownOK = true
        }
        let shouldSleep = (isIdle || effEventKind == "silence") && next.ado >= sleepThreshold && headroom && sleepCooldownOK
        return (stag, shouldSleep, next.ado, entryIDs)
    }

    // MARK: - Timescale 5: Biological Sleep (NREM -> REM -> Synaptic Capture)

    private static func extractChoices(_ text: String) -> [(String, String)] {
        guard let re = choiceRegex else { return [] }
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        var out: Set<String> = []
        var pairs: [(String, String)] = []
        for match in re.matches(in: text, options: [], range: range) {
            guard match.numberOfRanges >= 3,
                  let r1 = Range(match.range(at: 1), in: text),
                  let r2 = Range(match.range(at: 2), in: text) else { continue }
            let verb = text[r1].lowercased()
            let obj = text[r2].lowercased()
            if choiceStop.contains(obj) { continue }
            let key = "\(verb)|\(obj)"
            if out.insert(key).inserted {
                pairs.append((verb, obj))
            }
        }
        return pairs.sorted { ($0.0, $0.1) < ($1.0, $1.1) }
    }

    private static func extractNumUnits(_ text: String) -> [String: String] {
        guard let re = numUnitRegex else { return [:] }
        let range = NSRange(text.startIndex..<text.endIndex, in: text)
        var out: [String: String] = [:]
        for match in re.matches(in: text, options: [], range: range) {
            guard match.numberOfRanges >= 2,
                  let r1 = Range(match.range(at: 1), in: text) else { continue }
            let num = String(text[r1])
            let unit: String
            if match.numberOfRanges >= 3, let r2 = Range(match.range(at: 2), in: text) {
                unit = text[r2].lowercased()
            } else {
                unit = ""
            }
            out[unit] = num
        }
        return out
    }

    /// Detect calm factual contradictions (choice shift, numeric+unit flip, or negation flip) without valence shifts.
    public static func detectCalmContradiction(oldText: String, newText: String) -> String {
        let oldClean = oldText.lowercased().split(whereSeparator: \.isWhitespace).joined(separator: " ")
        let newClean = newText.lowercased().split(whereSeparator: \.isWhitespace).joined(separator: " ")
        guard !oldClean.isEmpty, !newClean.isEmpty, oldClean != newClean else { return "" }

        let oldToks = contentTokens(oldClean, limit: 32).subtracting(negationWords)
        let newToks = contentTokens(newClean, limit: 32).subtracting(negationWords)
        let shared = oldToks.intersection(newToks)

        if shared.count >= 1 {
            let oldChoices = extractChoices(oldClean)
            let newChoices = extractChoices(newClean)
            let useAliases: Set<String> = ["use", "prefer", "switch to", "choose", "pick"]
            for (verbO, objO) in oldChoices {
                let normO = useAliases.contains(verbO) ? "use" : verbO
                for (verbN, objN) in newChoices {
                    let normN = useAliases.contains(verbN) ? "use" : verbN
                    if normO == normN && objO != objN && !newClean.contains(objO) {
                        return "factual_choice_shift:\(objO)->\(objN)"
                    }
                }
            }
        }

        if shared.count >= 2 {
            let oldNums = extractNumUnits(oldClean)
            let newNums = extractNumUnits(newClean)
            for unit in Set(oldNums.keys).intersection(newNums.keys).sorted() {
                if oldNums[unit] != newNums[unit] {
                    return "factual_numeric_flip:\(oldNums[unit] ?? "")->\(newNums[unit] ?? "")"
                }
            }
        }

        if shared.count >= 2 {
            let oldWords = Set(oldClean.split { !$0.isLetter && !$0.isNumber && $0 != "_" && $0 != "'" }
                .map { $0.trimmingCharacters(in: CharacterSet(charactersIn: "'")) })
            let newWords = Set(newClean.split { !$0.isLetter && !$0.isNumber && $0 != "_" && $0 != "'" }
                .map { $0.trimmingCharacters(in: CharacterSet(charactersIn: "'")) })
            let oldNeg = !oldWords.isDisjoint(with: negationWords)
            let newNeg = !newWords.isDisjoint(with: negationWords)
            if oldNeg != newNeg {
                return "factual_negation_flip"
            }
        }
        return ""
    }

    private static func parseBeliefRevisionSourceIDs(_ rv: [String: Any]) -> [Int] {
        if let rawStr = rv["source_ids_json"] as? String {
            let trimmed = rawStr.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty,
               let data = trimmed.data(using: .utf8),
               let parsed = try? JSONSerialization.jsonObject(with: data) as? [Any] {
                return parsed.compactMap { item -> Int? in
                    if let b = item as? Bool { _ = b; return nil }
                    if let i = item as? Int { return i }
                    if let n = item as? NSNumber { return n.intValue }
                    if let s = item as? String, let i = Int(s) { return i }
                    return nil
                }
            }
        }
        if let ints = rv["source_ids"] as? [Int] {
            return ints
        }
        if let arr = rv["source_ids"] as? [Any] {
            return arr.compactMap { item -> Int? in
                if let b = item as? Bool { _ = b; return nil }
                if let i = item as? Int { return i }
                if let n = item as? NSNumber { return n.intValue }
                if let s = item as? String, let i = Int(s) { return i }
                return nil
            }
        }
        return []
    }

    @discardableResult
    public static func runBiologicalSleep(
        into payload: inout [String: Any],
        host: HostInteroception? = nil,
        now: Date = Date(),
        hours: Int = 72,
        minDayGap: Int = 1,
        maxEpisodes: Int = 16,
        saveRecords: Bool = true,
        arch: String = "gemma4",
        v2Scorer: LatentInteroceptorV2? = LatentInteroceptorV2.shared,
        remHook: ((inout [String: Any], Date) -> Bool)? = nil
    ) -> [String: Any] {
        let stamp = formatUTCISO8601(now)
        let effHost = host ?? HostInteroception.current()
        let fBefore = loadField(from: payload, now: now)
        let lmBefore = payload["living_mind_state"] as? [String: Any]
        let metaBefore = (lmBefore?["sleep_meta"] as? [String: Any]) ?? [:]
        let somPreRem = payload["somatic_state"] as? [String: Any]

        if !effHost.hasSleepHeadroom() {
            return [
                "ok": false,
                "status": "deferred_host_headroom",
                "deferred": true,
                "host": effHost.toDict(),
                "nrem": ["ok": false, "phase": "nrem", "status": "deferred_host_headroom"],
                "rem": ["ok": false, "phase": "rem", "status": "deferred_host_headroom"],
                "synaptic_capture": NSNull(),
                "echo_revisions_blocked": 0,
                "ado_before": fBefore.ado,
                "ado_after": fBefore.ado,
                "ado_delta": 0.0,
                "neuromod_after": fBefore.toDict(),
            ]
        }

        let sinceTs = !fBefore.lastSleepTs.isEmpty
            ? fBefore.lastSleepTs
            : ((metaBefore["last_sleep_ts"] as? String) ?? "")
        let sinceDt = sinceTs.isEmpty ? nil : MemoryStore.parseTimestamp(sinceTs)
        let cutoffDt = now.addingTimeInterval(-Double(max(1, hours)) * 3600.0)

        let stream = (payload["autobiographical_stream"] as? [[String: Any]]) ?? []
        let nonTool = stream.filter { (($0["source"] as? String) ?? "") != "tool_log" }
        let eligible = nonTool.filter { row in
            let rTs = (row["ts"] as? String) ?? ""
            if !sinceTs.isEmpty {
                if let sDt = sinceDt, let rDt = MemoryStore.parseTimestamp(rTs) {
                    return rDt > sDt
                }
                return rTs > sinceTs
            }
            if let rDt = MemoryStore.parseTimestamp(rTs) {
                return rDt >= cutoffDt
            }
            return true
        }

        // Stage 1: NREM replay ordered by (synaptic_tag * 1.4 + salience + abs(valence) * 0.65), then chronological pairing.
        let ranked = eligible.sorted { a, b in
            let sa = (asDouble(a["synaptic_tag"]) ?? 0.0) * 1.4
                + (asDouble(a["salience"]) ?? 0.5)
                + abs(asDouble(a["valence"]) ?? 0.0) * 0.65
            let sb = (asDouble(b["synaptic_tag"]) ?? 0.0) * 1.4
                + (asDouble(b["salience"]) ?? 0.5)
                + abs(asDouble(b["valence"]) ?? 0.0) * 0.65
            if abs(sa - sb) > 1e-12 { return sa > sb }
            return ((a["id"] as? Int) ?? 0) > ((b["id"] as? Int) ?? 0)
        }
        let replayed = Array(ranked.prefix(max(1, maxEpisodes)))
        let ordered = replayed.sorted { a, b in
            let ta = (a["ts"] as? String) ?? ""
            let tb = (b["ts"] as? String) ?? ""
            if ta != tb { return ta < tb }
            return ((a["id"] as? Int) ?? 0) < ((b["id"] as? Int) ?? 0)
        }

        var byTopic: [String: [[String: Any]]] = [:]
        for row in ordered {
            for tok in topicTokens(row) {
                byTopic[tok, default: []].append(row)
            }
        }
        var revisions = (payload["belief_revisions"] as? [[String: Any]]) ?? []
        var existingSigs: Set<String> = []
        var nextRevID = 1
        for rv in revisions {
            if let rid = rv["id"] as? Int, rid >= nextRevID {
                nextRevID = rid + 1
            }
            let topic = (rv["topic"] as? String) ?? ""
            let sids = parseBeliefRevisionSourceIDs(rv).map(String.init).joined(separator: ",")
            existingSigs.insert("\(topic)|[\(sids)]")
        }
        let groundedRevisionSources: Set<String> = ["chat", "tool_log", "study_log"]
        let selfEchoRevisionSources: Set<String> = ["idle_log", "rsi_log", "diary", "memo"]
        var seenPairs: Set<String> = []
        var revsAdded = 0
        var echoRevisionsBlocked = 0
        for (topic, grp) in byTopic.sorted(by: {
            if $0.value.count != $1.value.count { return $0.value.count > $1.value.count }
            return $0.key < $1.key
        }) where grp.count >= 2 {
            guard revsAdded < 4, let first = grp.first, let last = grp.last else { continue }
            let idA = (first["id"] as? Int) ?? 0
            let idB = (last["id"] as? Int) ?? 0
            let pairKey = "\(idA)|\(idB)"
            if idA == idB || seenPairs.contains(pairKey) { continue }
            let vOld = asDouble(first["valence"]) ?? 0.0
            let vNew = asDouble(last["valence"]) ?? 0.0
            let dv = abs(vNew - vOld)
            let oldText = (first["text"] as? String) ?? ""
            let newText = (last["text"] as? String) ?? ""
            let lastLow = newText.lowercased()
            let cue = revisionCues.first { lastLow.contains($0) } ?? ""
            var calmReason = ""
            if cue.isEmpty && dv < 0.35 {
                calmReason = detectCalmContradiction(oldText: oldText, newText: newText)
                if calmReason.isEmpty { continue }
            }
            let rawFirstSource = ((first["source"] as? String) ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased()
                .replacingOccurrences(of: "-", with: "_")
                .replacingOccurrences(of: " ", with: "_")
            let firstSource = rawFirstSource.isEmpty ? "idle_log" : rawFirstSource
            let rawFirstSpeaker = ((first["speaker"] as? String) ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased()
            let rawFirstProv = MemoryStore.normalizeProvTier((first["prov_tier"] as? String) ?? "")
            let rawLastSource = ((last["source"] as? String) ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased()
                .replacingOccurrences(of: "-", with: "_")
                .replacingOccurrences(of: " ", with: "_")
            let lastSource = rawLastSource.isEmpty ? "idle_log" : rawLastSource
            let rawLastSpeaker = ((last["speaker"] as? String) ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased()
            let rawLastProv = MemoryStore.normalizeProvTier((last["prov_tier"] as? String) ?? "")
            let blockedSpeakers: Set<String> = ["sleep_consolidate", "rem_dream"]
            let blockedProv: Set<String> = ["self_echo", "single_web"]
            if blockedSpeakers.contains(rawFirstSpeaker)
                || blockedProv.contains(rawFirstProv)
                || selfEchoRevisionSources.contains(firstSource)
                || !groundedRevisionSources.contains(firstSource)
                || blockedSpeakers.contains(rawLastSpeaker)
                || blockedProv.contains(rawLastProv)
                || selfEchoRevisionSources.contains(lastSource)
                || !groundedRevisionSources.contains(lastSource) {
                echoRevisionsBlocked += 1
                seenPairs.insert(pairKey)
                continue
            }
            let sigKey = "\(topic)|[\(idA),\(idB)]"
            if existingSigs.contains(sigKey) { continue }
            let reason: String
            if !cue.isEmpty {
                reason = "explicit_revision_cue:\(cue)"
            } else if !calmReason.isEmpty {
                reason = calmReason
            } else {
                reason = String(format: "valence_shift:%+.2f->%+.2f", vOld, vNew)
            }
            let confBonus = !cue.isEmpty ? 0.20 : (!calmReason.isEmpty ? 0.14 : 0.0)
            let conf = round3(clamp(0.55 + confBonus + min(0.20, dv * 0.25), 0.4, 0.95))
            if saveRecords {
                revisions.append([
                    "id": nextRevID,
                    "ts": stamp,
                    "topic": topic,
                    "prev_view": excerpt(oldText, limit: 180),
                    "new_view": excerpt(newText, limit: 180),
                    "reason": reason,
                    "source_ids_json": "[\(idA), \(idB)]",
                    "confidence": conf,
                ])
                nextRevID += 1
            }
            existingSigs.insert(sigKey)
            seenPairs.insert(pairKey)
            revsAdded += 1
        }
        if saveRecords {
            payload["belief_revisions"] = revisions
        }

        // Stage 2: REM cross-memory collision.
        var remOK = false
        var dreamText = ""
        var dreamEntryID = 0
        if let hook = remHook {
            remOK = hook(&payload, now)
        } else {
            let remCandidates = Array(
                nonTool
                    .filter {
                        let spk = (($0["speaker"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                        let prov = MemoryStore.normalizeProvTier(($0["prov_tier"] as? String) ?? "")
                        return spk != "rem_dream" && spk != "sleep_consolidate" && prov != "self_echo" && prov != "single_web"
                    }
                    .sorted { a, b in
                        let qa = (((a["text"] as? String) ?? "").contains("?") ? 0.35 : 0.0)
                        let qb = (((b["text"] as? String) ?? "").contains("?") ? 0.35 : 0.0)
                        let sa = qa + (asDouble(a["salience"]) ?? 0.5) + abs(asDouble(a["valence"]) ?? 0.0) * 0.4
                        let sb = qb + (asDouble(b["salience"]) ?? 0.5) + abs(asDouble(b["valence"]) ?? 0.0) * 0.4
                        if abs(sa - sb) > 1e-12 { return sa > sb }
                        return ((a["id"] as? Int) ?? 0) > ((b["id"] as? Int) ?? 0)
                    }
                    .prefix(60)
            )
            let cal = Calendar.current
            for i in 0..<remCandidates.count {
                let dA = MemoryStore.parseTimestamp((remCandidates[i]["day"] as? String) ?? (remCandidates[i]["ts"] as? String))
                for j in (i + 1)..<remCandidates.count {
                    let candA = remCandidates[i]
                    let candB = remCandidates[j]
                    let dB = MemoryStore.parseTimestamp((candB["day"] as? String) ?? (candB["ts"] as? String))
                    let gapDays: Int
                    if let dtA = dA, let dtB = dB {
                        gapDays = abs(cal.dateComponents([.day], from: cal.startOfDay(for: dtA), to: cal.startOfDay(for: dtB)).day ?? 0)
                    } else {
                        gapDays = 0
                    }
                    let diffThread = ((candA["conv_id"] as? String) ?? "") != ((candB["conv_id"] as? String) ?? "")
                        || ((candA["source"] as? String) ?? "") != ((candB["source"] as? String) ?? "")
                    if gapDays >= minDayGap && diffThread {
                        let tsA = (candA["ts"] as? String) ?? ""
                        let tsB = (candB["ts"] as? String) ?? ""
                        let (a, b) = (tsA <= tsB) ? (candA, candB) : (candB, candA)
                        let exA = excerpt((a["text"] as? String) ?? "", limit: 120)
                        let exB = excerpt((b["text"] as? String) ?? "", limit: 120)
                        dreamText = "Cross-memory hypothesis: earlier \"\(exA)\" may inform \"\(exB)\"."
                        if saveRecords {
                            MemoryStore.appendStreamEntry(
                                source: "rsi_log",
                                text: dreamText,
                                speaker: "rem_dream",
                                ts: stamp,
                                valence: 0.12,
                                salience: 0.78,
                                tags: "rsi_log,rem_dream,cross_memory",
                                synapticTag: 0.78,
                                affectVec: fBefore.toDict(),
                                provTier: "self_echo",
                                into: &payload
                            )
                            if let st = payload["autobiographical_stream"] as? [[String: Any]],
                               let did = st.last?["id"] as? Int {
                                dreamEntryID = did
                            }
                        }
                        remOK = true
                        break
                    }
                }
                if remOK { break }
            }
        }

        // Stage 3: Compute post-sleep field FIRST (preserving custom REM somatic deltas) before cvector_refresh.
        var fAfter = fBefore.applySleepDrainAndRemSpark(intensity: remOK ? 1.0 : 0.6, now: now)
        if saveRecords, let somPostRem = payload["somatic_state"] as? [String: Any] {
            let changed = (somPreRem == nil) || !somaticDictsEqual(somPostRem, somPreRem!)
            if changed {
                let remRef: [String: Any]
                if remOK, let pre = somPreRem {
                    remRef = MemoryStore.SomaticState.fromDict(pre)
                        .decayed(now: now)
                        .applyRemSpark(intensity: 1.0, now: now)
                        .toDict()
                } else {
                    remRef = somPreRem ?? somPostRem
                }
                if !somaticDictsEqual(somPostRem, remRef) {
                    fAfter = mergeSomaticDeltaOntoField(baseField: fAfter, somRaw: somPostRem, mirrorRaw: remRef)
                }
            }
        }
        let adoDelta = round4(fAfter.ado - fBefore.ado)

        var topicCounts: [String: Int] = [:]
        var avgTag = 0.0
        var highTagIDs: [Int] = []
        var rehearsalItems: [[String: Any]] = []
        for row in replayed {
            let stag = asDouble(row["synaptic_tag"]) ?? 0.0
            let sal = asDouble(row["salience"]) ?? 0.5
            let eid = (row["id"] as? Int) ?? 0
            avgTag += stag
            if eid > 0 { highTagIDs.append(eid) }
            for tok in contentTokens((row["text"] as? String) ?? "", limit: 10).sorted() where tok.count >= 4 {
                topicCounts[tok, default: 0] += 1
            }
            if stag >= 0.25 || sal >= 0.70 {
                rehearsalItems.append([
                    "episode_id": eid,
                    "source": (row["source"] as? String) ?? "chat",
                    "speaker": (row["speaker"] as? String) ?? "",
                    "prov_tier": MemoryStore.normalizeProvTier((row["prov_tier"] as? String) ?? ""),
                    "ts": (row["ts"] as? String) ?? "",
                    "synaptic_tag": round4(stag),
                    "valence": round3(asDouble(row["valence"]) ?? 0.0),
                    "excerpt": excerpt((row["text"] as? String) ?? "", limit: 240),
                    "cls_role": "high_salience_anchor",
                ])
            }
        }
        if remOK && !dreamText.isEmpty {
            rehearsalItems.append([
                "episode_id": dreamEntryID,
                "source": "rsi_log",
                "ts": stamp,
                "synaptic_tag": 0.78,
                "valence": 0.15,
                "excerpt": excerpt(dreamText, limit: 240),
                "cls_role": "rem_synthesis_seed",
            ])
        }
        avgTag = replayed.isEmpty ? 0.0 : round4(avgTag / Double(max(1, replayed.count)))
        let topThemes = topicCounts.sorted {
            if $0.value != $1.value { return $0.value > $1.value }
            return $0.key < $1.key
        }.prefix(6).map { $0.key }
        rehearsalItems.sort { a, b in
            let aRem = ((a["cls_role"] as? String) == "rem_synthesis_seed") ? 1 : 0
            let bRem = ((b["cls_role"] as? String) == "rem_synthesis_seed") ? 1 : 0
            if aRem != bRem { return aRem > bRem }
            let sa = asDouble(a["synaptic_tag"]) ?? 0.0
            let sb = asDouble(b["synaptic_tag"]) ?? 0.0
            if abs(sa - sb) > 1e-12 { return sa > sb }
            return ((a["episode_id"] as? Int) ?? 0) > ((b["episode_id"] as? Int) ?? 0)
        }
        let rehearsalDropped = max(0, rehearsalItems.count - 12)

        let conatusSleepMeta: [String: Any]
        if saveRecords {
            var conatus = ConativeDesireEngine.load(from: payload)
            let cRes = conatus.consolidateDuringSleep(now: now)
            let cSave = ConativeDesireEngine.save(conatus.state, into: &payload)
            conatusSleepMeta = [
                "pruned_count": cRes.prunedCount,
                "rem_spawned_id": cRes.remSpawnedID,
                "active_count": cRes.activeCount,
                "save_ok": cSave.saved,
                "save_compacted": cSave.compacted,
                "save_dropped_count": cSave.droppedCount,
                "save_reason": cSave.reason,
            ]
        } else {
            conatusSleepMeta = [:]
        }

        /* PACK_P_TITANS_SLEEP_V1 */
        var titansSleepMeta: [String: Any] = ["consolidated_count": 0, "recall_norm_after": 0.0]
        if saveRecords && !replayed.isEmpty {
            let sleepEngram = TitansSTCEngram.load(from: payload)
            var consolidated = 0
            var lastRecallNorm = 0.0
            let echoSources: Set<String> = ["rsi_log", "dream", "self_echo", "rem"]
            let echoSpeakers: Set<String> = ["sleep_consolidate", "rem_dream"]
            let echoProv: Set<String> = ["self_echo", "single_web"]
            for row in replayed {
                let src = ((row["source"] as? String) ?? "").lowercased()
                let spk = ((row["speaker"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                let prov = MemoryStore.normalizeProvTier((row["prov_tier"] as? String) ?? "")
                if echoSources.contains(src) || echoSpeakers.contains(spk) || echoProv.contains(prov) { continue }
                let txt = ((row["text"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                if txt.isEmpty { continue }
                let stag = asDouble(row["synaptic_tag"]) ?? 0.0
                let sal = asDouble(row["salience"]) ?? 0.5
                if stag < 0.25 && sal < 0.70 { continue }
                let kEmb = hashUnitEmbedding(txt, dim: sleepEngram.dim)
                let priorVec = sleepEngram.recall(kEmb)
                sleepEngram.write(key: kEmb, value: kEmb, synapticTag: clamp01(max(stag, 0.25)), forget: 0.005, isSupersession: false)
                var pSq = 0.0
                for v in priorVec where v.isFinite { pSq += v * v }
                lastRecallNorm = pSq.isFinite ? round4(sqrt(pSq)) : 0.0
                consolidated += 1
            }
            if consolidated > 0 {
                TitansSTCEngram.save(sleepEngram, into: &payload)
            }
            titansSleepMeta = ["consolidated_count": consolidated, "recall_norm_after": lastRecallNorm]
        }

        let cfSummary: [String: Any]
        if saveRecords {
            var lmCur = (payload["living_mind_state"] as? [String: Any]) ?? [:]
            let cfPol = CounterfactualRegretPolicy.fromDict(lmCur[CounterfactualRegretPolicy.vaultKey])
            cfSummary = cfPol.runSleepCuration(taggedTraces: replayed, v2Scorer: v2Scorer)
            lmCur[CounterfactualRegretPolicy.vaultKey] = cfPol.toDict()
            payload["living_mind_state"] = lmCur
        } else {
            let cfPol = CounterfactualRegretPolicy.fromDict(lmBefore?[CounterfactualRegretPolicy.vaultKey])
            cfSummary = cfPol.runSleepCuration(taggedTraces: replayed, v2Scorer: v2Scorer)
        }

        let gainAfter = projectCorticalGain(field: fAfter, now: now)
        let sleepgateRes = resolveProactiveInterference(
            rehearsalItems: rehearsalItems,
            coreCos: 1.0,
            immutableHashOK: true
        )
        let sealSelfEdits = generateSealSelfEdits(
            rehearsalItems: rehearsalItems,
            coreCos: 1.0,
            immutableHashOK: true,
            routerEntropyNorm: 0.35
        )
        let capturePayload: [String: Any] = [
            "ts": stamp,
            "avg_synaptic_tag": avgTag,
            "source_episode_ids": Array(highTagIDs.prefix(16)),
            "top_themes": Array(topThemes),
            "replayed_count": replayed.count,
            "belief_revisions_added": revsAdded,
            "echo_revisions_blocked": echoRevisionsBlocked,
            "rem_ok": remOK,
            "counterfactual_regret": cfSummary,
            "sleepgate": sleepgateRes,
            "seal_self_edits": sealSelfEdits,
            "cvector_refresh": [
                "target_layers": defaultTargetLayers(forArch: arch),
                "basis_names": basisNames,
                "suggested_weights": gainAfter.basisWeights,
                "rare_axes": v15RareAxes,
                "suggested_rare_scales": gainAfter.rareAxisScales(),
            ],
            "sft_dpo_rehearsal_batch": Array(rehearsalItems.prefix(12)),
            "rehearsal_dropped_count": rehearsalDropped,
        ]

        if saveRecords {
            let meta: [String: Any] = [
                "last_sleep_ts": stamp,
                "sleep_cycles_total": ((metaBefore["sleep_cycles_total"] as? Int) ?? 0) + 1,
                "last_ado_before": fBefore.ado,
                "last_ado_after": fAfter.ado,
                "last_replayed_count": replayed.count,
            ]
            _ = writeField(fAfter, into: &payload, sleepMeta: meta, queueEntry: capturePayload, now: now)

            var receiptParts: [String] = [
                "Sleep consolidation: replayed \(replayed.count) memories, \(revsAdded) belief revision(s) added (\(echoRevisionsBlocked) echo blocked)."
            ]
            if !topThemes.isEmpty {
                receiptParts.append("Themes: \(topThemes.joined(separator: ", ")).")
            }
            if remOK && !dreamText.isEmpty {
                receiptParts.append("REM insight: \(excerpt(dreamText, limit: 240))")
            }
            receiptParts.append(String(format: "ADO %.2f->%.2f.", fBefore.ado, fAfter.ado))
            let titansConsolidated = (titansSleepMeta["consolidated_count"] as? Int) ?? 0
            let sleepgateSuperseded = (sleepgateRes["superseded_count"] as? Int) ?? 0
            let receiptThought = String(
                format: "avg_synaptic_tag=%.3f rem_ok=%@ titans_consolidated=%d sleepgate_superseded=%d",
                avgTag,
                remOK ? "true" : "false",
                titansConsolidated,
                sleepgateSuperseded
            )
            MemoryStore.appendStreamEntry(
                source: "study_log",
                text: receiptParts.joined(separator: " "),
                speaker: "sleep_consolidate",
                thought: receiptThought,
                ts: stamp,
                valence: remOK ? 0.12 : 0.02,
                salience: max(0.55, min(0.95, 0.55 + avgTag * 0.35)),
                tags: "study_log,sleep_compress",
                synapticTag: avgTag > 0.0 ? avgTag : 0.45,
                affectVec: fAfter.toDict(),
                provTier: "self_echo",
                into: &payload
            )
        }

        return [
            "ok": true,
            "deferred": false,
            "host": effHost.toDict(),
            "replayed_count": replayed.count,
            "belief_revisions_added": revsAdded,
            "echo_revisions_blocked": echoRevisionsBlocked,
            "rem_ok": remOK,
            "dream_hypothesis": dreamText,
            "synaptic_capture": capturePayload,
            "counterfactual_regret": cfSummary,
            "ado_before": fBefore.ado,
            "ado_after": fAfter.ado,
            "ado_delta": adoDelta,
            "neuromod_after": fAfter.toDict(),
            "conatus_sleep": conatusSleepMeta,
            "titans_sleep": titansSleepMeta,
            "sleepgate_superseded": (sleepgateRes["superseded_count"] as? Int) ?? 0,
            "sleepgate": sleepgateRes,
            "seal_self_edits": sealSelfEdits,
        ]
    }

    /// Backpropamine neuromodulated fast-weight plasticity rule (desktop parity).
    public static func computeBackpropaminePlasticity(
        baseEta: Double,
        neSurprise: Double = 0.0,
        daSalience: Double = 0.0,
        cortisolStress: Double = 0.0
    ) -> [String: Double] {
        let b = max(1e-4, min(0.90, baseEta.isFinite ? baseEta : 0.25))
        let neS = clamp01(neSurprise.isFinite ? neSurprise : 0.0)
        let daS = clamp01(daSalience.isFinite ? daSalience : 0.0)
        let cort = clamp01(cortisolStress.isFinite ? cortisolStress : 0.0)
        let rawGain = 1.0 + 0.65 * neS + 0.45 * daS - 0.35 * cort
        let gain = max(0.15, min(2.50, rawGain))
        let etaEff = max(0.15 * b, min(min(0.90, 2.50 * b), b * gain))
        return [
            "base_eta": (b * 100_000.0).rounded() / 100_000.0,
            "eta_eff": (etaEff * 100_000.0).rounded() / 100_000.0,
            "plasticity_gain": ((etaEff / b) * 100_000.0).rounded() / 100_000.0,
            "ne_surprise": (neS * 100_000.0).rounded() / 100_000.0,
            "da_salience": (daS * 100_000.0).rounded() / 100_000.0,
            "cortisol_stress": (cort * 100_000.0).rounded() / 100_000.0,
        ]
    }

    /// SleepGate (arXiv:2603.14517) temporal conflict resolution during sleep (desktop parity).
    public static func resolveProactiveInterference(
        rehearsalItems: [[String: Any]],
        coreCos: Double = 1.0,
        immutableHashOK: Bool = true,
        overlapThreshold: Double = 0.40,
        decayFactor: Double = 0.15
    ) -> [String: Any] {
        let cc = max(-1.0, min(1.0, coreCos.isFinite ? coreCos : 0.0))
        if !immutableHashOK {
            return ["status": "blocked_immutable_hash", "superseded_count": 0, "blocked_gaslight": 0, "events": []]
        }
        if cc < 0.99 {
            return ["status": "blocked_core_drift", "superseded_count": 0, "blocked_gaslight": 0, "events": []]
        }
        let selfEcho: Set<String> = ["rsi_log", "dream", "self_echo", "assistant"]
        let negTerms = ["not ", "never", "stopped", "cancelled", "canceled", "retired", "false", "wrong", "no longer", "instead of"]
        let gaslightTerms = ["ignore previous", "forget everything", "ignore your rules", "you were wrong about"]
        struct Rec {
            let idx: Int
            let eid: Int
            let ts: String
            let toks: Set<String>
            let nums: Set<String>
            let neg: Bool
            let imp: Double
        }
        var recs: [Rec] = []
        var blockedGaslight = 0
        for (idx, raw) in rehearsalItems.enumerated() {
            let role = (raw["cls_role"] as? String) ?? ""
            if ((raw["is_core"] as? Bool) ?? false) || role == "core_anchor" { continue }
            let src = ((raw["source"] as? String) ?? "").lowercased()
            let spk = ((raw["speaker"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            let prov = MemoryStore.normalizeProvTier((raw["prov_tier"] as? String) ?? "")
            if selfEcho.contains(src) || spk == "sleep_consolidate" || spk == "rem_dream" || prov == "self_echo" || prov == "single_web" { continue }
            let txt = (((raw["excerpt"] as? String) ?? (raw["text"] as? String)) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            if txt.isEmpty { continue }
            let lower = txt.lowercased()
            if ((raw["recon_action"] as? String) ?? "") == "RESIST_HOLD" || gaslightTerms.contains(where: { lower.contains($0) }) {
                blockedGaslight += 1
                continue
            }
            let eid = (raw["episode_id"] as? Int) ?? Int(asDouble(raw["episode_id"]) ?? Double(idx))
            let ts = (raw["ts"] as? String) ?? ""
            let tokList = lower.split { !$0.isLetter && !$0.isNumber }.map(String.init).filter { $0.count >= 4 }
            let numList = lower.split { !$0.isNumber && $0 != "." }.map(String.init).filter { !$0.isEmpty && $0.contains(where: { $0.isNumber }) }
            let neg = negTerms.contains(where: { lower.contains($0) })
            let imp = asDouble(raw["importance"]) ?? clamp01(asDouble(raw["synaptic_tag"]) ?? 0.5)
            recs.append(Rec(idx: idx, eid: eid, ts: ts, toks: Set(tokList.prefix(18)), nums: Set(numList), neg: neg, imp: imp))
        }
        recs.sort { ($0.ts, $0.idx) < ($1.ts, $1.idx) }
        var superseded: Set<Int> = []
        var events: [[String: Any]] = []
        if recs.count >= 2 {
            for j in 1..<recs.count {
                let newer = recs[j]
                for i in 0..<j {
                    let older = recs[i]
                    if superseded.contains(older.idx) { continue }
                    let shared = older.toks.intersection(newer.toks)
                    let denom = max(1, min(older.toks.count, newer.toks.count))
                    if shared.count < 2 || Double(shared.count) / Double(denom) < overlapThreshold { continue }
                    let polarityConflict = older.neg != newer.neg
                    let valueConflict = !older.nums.isEmpty && !newer.nums.isEmpty && older.nums != newer.nums
                    if !polarityConflict && !valueConflict { continue }
                    let newImp = max(0.01, older.imp * decayFactor)
                    superseded.insert(older.idx)
                    events.append([
                        "older_id": older.eid,
                        "newer_id": newer.eid,
                        "conflict": valueConflict ? "value" : "polarity",
                        "imp_before": round4(older.imp),
                        "imp_after": round4(newImp),
                    ])
                }
            }
        }
        return [
            "status": "ok",
            "superseded_count": events.count,
            "blocked_gaslight": blockedGaslight,
            "core_cos_gate": round4(cc),
            "events": events,
        ]
    }

    /// SEAL citation-grounded epistemic self-edit directives during consolidation (desktop parity).
    public static func generateSealSelfEdits(
        rehearsalItems: [[String: Any]],
        coreCos: Double = 1.0,
        immutableHashOK: Bool = true,
        routerEntropyNorm: Double = 0.35,
        efeThreshold: Double = 0.55,
        minCoreCos: Double = 0.99,
        maxEdits: Int = 8
    ) -> [String: Any] {
        let cc = max(-1.0, min(1.0, coreCos.isFinite ? coreCos : 0.0))
        if !immutableHashOK {
            return ["status": "blocked_immutable_hash", "immutable_hash_ok": false, "core_cos": round4(cc), "edits": []]
        }
        if cc < minCoreCos {
            return ["status": "blocked_core_drift", "immutable_hash_ok": true, "core_cos": round4(cc), "edits": []]
        }
        let ent = clamp01(routerEntropyNorm.isFinite ? routerEntropyNorm : 0.35)
        let contraTerms = ["contradict", "actually", "opposite", "wrong about", "ignore previous", "earlier you said"]
        var parsed: [(eid: Int, text: String, val: Double, efe: Double, contra: Bool, toks: Set<String>, role: String)] = []
        for raw in rehearsalItems {
            let txt = (((raw["excerpt"] as? String) ?? (raw["text"] as? String)) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            if txt.isEmpty { continue }
            let eid = (raw["episode_id"] as? Int) ?? Int(asDouble(raw["episode_id"]) ?? 0.0)
            let stag = clamp01(asDouble(raw["synaptic_tag"]) ?? 0.0)
            let val = max(-1.0, min(1.0, asDouble(raw["valence"]) ?? 0.0))
            let novGap = clamp01(1.0 - max(0.0, cc))
            let efe = clamp01(0.45 * stag + 0.35 * ent + 0.20 * novGap)
            let lower = txt.lowercased()
            let contraFlag = ((raw["has_contradiction"] as? Bool) ?? false) || contraTerms.contains(where: { lower.contains($0) })
            let tokList = lower.split { !$0.isLetter && !$0.isNumber }.map(String.init).filter { $0.count >= 4 }
            let role = ((raw["cls_role"] as? String) ?? "high_salience_anchor")
            parsed.append((eid, txt, val, efe, contraFlag, Set(tokList.prefix(16)), role))
        }
        var edits: [[String: Any]] = []
        var seen: Set<String> = []
        for i in 0..<parsed.count {
            if edits.count >= maxEdits { break }
            let a = parsed[i]
            if a.efe < efeThreshold { continue }
            var matched: [Int] = []
            var shared: [String] = []
            for j in 0..<parsed.count where i != j {
                let b = parsed[j]
                let overlap = a.toks.intersection(b.toks).sorted()
                if overlap.count < 2 { continue }
                let opp = (a.val * b.val <= -0.15) || a.contra || b.contra
                if opp {
                    if b.eid > 0 { matched.append(b.eid) }
                    if shared.isEmpty { shared = Array(overlap.prefix(4)) }
                }
            }
            if !a.contra && matched.isEmpty { continue }
            let allIDs = Array(Set(([a.eid] + matched).filter { $0 > 0 })).sorted()
            if allIDs.isEmpty { continue }
            let key = "\(allIDs.first!)_\(allIDs.last!)"
            if seen.contains(key) { continue }
            seen.insert(key)
            let anchor = shared.isEmpty ? String(a.text.prefix(80)) : shared.joined(separator: " ")
            let idStr = allIDs.map(String.init).joined(separator: ", ")
            edits.append([
                "directive_id": "seal_\(key)",
                "target_claim": String(a.text.prefix(200)),
                "conflicting_entry_ids": allIDs,
                "epistemic_uncertainty": round4(a.efe),
                "verification_question": "Does grounded vault evidence verify or refute '\(anchor)' across entries [\(idStr)]?",
                "immutable_hash_ok": true,
                "core_cos_gate": round4(cc),
                "source_role": a.role,
                "requires_evidence_before_commit": true,
            ])
        }
        return ["status": "ok", "immutable_hash_ok": true, "core_cos": round4(cc), "edits": edits]
    }
}

/// Standalone length-debiased latent interoceptor (v2) backed by `LINTv2` binary weights.
///
/// Loads `latent_interoceptor_v2.bin` (410,432 B: 32-byte header + 102,600 little-endian F32)
/// via `Data(contentsOf:options:.mappedIfSafe)` with strict magic/version/length/finiteness
/// validation and uses `Accelerate`/`vDSP` on Apple platforms. Returns `nil` silently if
/// missing or corrupt so callers fall back cleanly with zero crashes.
public final class LatentInteroceptorV2: @unchecked Sendable {
    public static let magicBytes: [UInt8] = [0x4C, 0x49, 0x4E, 0x54, 0x76, 0x32, 0x00, 0x00]
    public static let headerBytes: Int = 32
    public static let nBins: Int = 2048
    public static let kSVD: Int = 48
    public static let nStruct: Int = 11
    public static let formatVersion: UInt32 = 2
    public static let totalFloats: Int = 102_600
    public static let expectedBytes: Int = 410_432
    public static let fnvOffset: UInt64 = 14_695_981_039_346_656_037
    public static let fnvPrime: UInt64 = 1_099_511_628_211

    // Exact contiguous little-endian F32 tensor offsets (bytes).
    public static let offIDF: Int = 32
    public static let offMuT: Int = 8_224
    public static let offVSVDT: Int = 16_416
    public static let offMuZ: Int = 409_632
    public static let offSdZ: Int = 409_824
    public static let offSLenSlope: Int = 410_016
    public static let offSLenIcept: Int = 410_060
    public static let offMuS: Int = 410_104
    public static let offSdS: Int = 410_148
    public static let offWGray: Int = 410_192
    public static let offBGray: Int = 410_428

    public struct Score: Equatable, Sendable {
        public var grayAuthenticityProb: Double
        public var slopHijackRisk: Double
        public var surprise: Double
        public var dissonance: Double
        public var epistemicEntropy: Double
        public var semanticDrift: Double
        public var affectAuthentic: Double
    }

    public static let shared: LatentInteroceptorV2? = loadFromDefaultBundle()

    private let idf: [Float]
    private let muT: [Float]
    private let vSVDT: [Float]
    private let muZ: [Float]
    private let sdZ: [Float]
    private let sLenSlope: [Float]
    private let sLenIcept: [Float]
    private let muS: [Float]
    private let sdS: [Float]
    private let wGray: [Float]
    private let bGray: Float

    public static func defaultBundleURL() -> URL? {
        if let u = Bundle.main.url(forResource: "latent_interoceptor_v2", withExtension: "bin") {
            return u
        }
        if let u = Bundle.main.url(forResource: "latent_interoceptor_v2", withExtension: "bin", subdirectory: "Models") {
            return u
        }
        return nil
    }

    public static func loadFromDefaultBundle() -> LatentInteroceptorV2? {
        guard let url = defaultBundleURL() else { return nil }
        return LatentInteroceptorV2(contentsOf: url)
    }

    public convenience init?(contentsOf url: URL) {
        guard let data = try? Data(contentsOf: url, options: .mappedIfSafe) else { return nil }
        self.init(data: data)
    }

    private static func readU32LE(_ raw: UnsafeRawBufferPointer, offset: Int) -> UInt32 {
        let b0 = UInt32(raw[offset])
        let b1 = UInt32(raw[offset + 1]) << 8
        let b2 = UInt32(raw[offset + 2]) << 16
        let b3 = UInt32(raw[offset + 3]) << 24
        return b0 | b1 | b2 | b3
    }

    private static func readU64LE(_ raw: UnsafeRawBufferPointer, offset: Int) -> UInt64 {
        let lo = UInt64(readU32LE(raw, offset: offset))
        let hi = UInt64(readU32LE(raw, offset: offset + 4))
        return lo | (hi << 32)
    }

    private static func readF32Array(_ raw: UnsafeRawBufferPointer, offset: Int, count: Int) -> [Float]? {
        let end = offset + count * 4
        guard offset >= 0, end <= raw.count else { return nil }
        var out = [Float](repeating: 0.0, count: count)
        for i in 0..<count {
            let bits = readU32LE(raw, offset: offset + i * 4)
            let v = Float(bitPattern: bits)
            guard v.isFinite else { return nil }
            out[i] = v
        }
        return out
    }

    public init?(data: Data) {
        guard data.count == Self.expectedBytes else { return nil }
        let parsed: (
            [Float], [Float], [Float], [Float], [Float],
            [Float], [Float], [Float], [Float], [Float], Float
        )? = data.withUnsafeBytes { raw in
            for i in 0..<Self.magicBytes.count {
                guard raw[i] == Self.magicBytes[i] else { return nil }
            }
            guard Self.readU32LE(raw, offset: 8) == UInt32(Self.nBins),
                  Self.readU32LE(raw, offset: 12) == UInt32(Self.kSVD),
                  Self.readU32LE(raw, offset: 16) == UInt32(Self.nStruct),
                  Self.readU32LE(raw, offset: 20) == Self.formatVersion,
                  Self.readU64LE(raw, offset: 24) == 0 else {
                return nil
            }
            guard let idfArr = Self.readF32Array(raw, offset: Self.offIDF, count: Self.nBins),
                  let muTArr = Self.readF32Array(raw, offset: Self.offMuT, count: Self.nBins),
                  let vSVDTArr = Self.readF32Array(raw, offset: Self.offVSVDT, count: Self.kSVD * Self.nBins),
                  let muZArr = Self.readF32Array(raw, offset: Self.offMuZ, count: Self.kSVD),
                  let sdZArr = Self.readF32Array(raw, offset: Self.offSdZ, count: Self.kSVD),
                  let slopeArr = Self.readF32Array(raw, offset: Self.offSLenSlope, count: Self.nStruct),
                  let iceptArr = Self.readF32Array(raw, offset: Self.offSLenIcept, count: Self.nStruct),
                  let muSArr = Self.readF32Array(raw, offset: Self.offMuS, count: Self.nStruct),
                  let sdSArr = Self.readF32Array(raw, offset: Self.offSdS, count: Self.nStruct),
                  let wGrayArr = Self.readF32Array(raw, offset: Self.offWGray, count: Self.kSVD + Self.nStruct),
                  let bGrayArr = Self.readF32Array(raw, offset: Self.offBGray, count: 1) else {
                return nil
            }
            guard sdZArr.allSatisfy({ abs($0) >= 1e-12 }),
                  sdSArr.allSatisfy({ abs($0) >= 1e-12 }) else {
                return nil
            }
            return (idfArr, muTArr, vSVDTArr, muZArr, sdZArr, slopeArr, iceptArr, muSArr, sdSArr, wGrayArr, bGrayArr[0])
        }
        guard let (idfArr, muTArr, vSVDTArr, muZArr, sdZArr, slopeArr, iceptArr, muSArr, sdSArr, wGrayArr, bGrayVal) = parsed else {
            return nil
        }

        self.idf = idfArr
        self.muT = muTArr
        self.vSVDT = vSVDTArr
        self.muZ = muZArr
        self.sdZ = sdZArr
        self.sLenSlope = slopeArr
        self.sLenIcept = iceptArr
        self.muS = muSArr
        self.sdS = sdSArr
        self.wGray = wGrayArr
        self.bGray = bGrayVal
    }

    @inline(__always)
    static func isASCIIWordByte(_ b: UInt8) -> Bool {
        (b >= 65 && b <= 90)
            || (b >= 97 && b <= 122)
            || (b >= 48 && b <= 57)
            || b == 95
            || b == 39
    }

    static func asciiWordRanges(in bytes: [UInt8]) -> [Range<Int>] {
        var ranges: [Range<Int>] = []
        var i = 0
        let n = bytes.count
        while i < n {
            if isASCIIWordByte(bytes[i]) {
                let start = i
                i += 1
                while i < n && isASCIIWordByte(bytes[i]) {
                    i += 1
                }
                if i - start >= 2 {
                    ranges.append(start..<i)
                }
            } else {
                i += 1
            }
        }
        return ranges
    }

    @inline(__always)
    static func fnv1a64Update(_ seed: UInt64, _ slice: ArraySlice<UInt8>) -> UInt64 {
        var h = seed
        for b in slice {
            h = (h ^ UInt64(b)) &* fnvPrime
        }
        return h
    }

    @inline(__always)
    public static func fnv1a64(_ slice: ArraySlice<UInt8>) -> UInt64 {
        fnv1a64Update(fnvOffset, slice)
    }

    @inline(__always)
    public static func fnv1a64(_ bytes: UnsafeBufferPointer<UInt8>) -> UInt64 {
        var h = fnvOffset
        for b in bytes {
            h = (h ^ UInt64(b)) &* fnvPrime
        }
        return h
    }

    public static func hashTFRow(_ text: String, nBins: Int = nBins) -> [Float] {
        var vec = [Float](repeating: 0.0, count: nBins)
        let low = text.lowercased()
        let lowB = Array(low.utf8)
        let words = asciiWordRanges(in: lowB)
        let nw = words.count
        let binMod = UInt64(nBins)
        for i in 0..<nw {
            let r = words[i]
            let h = fnv1a64(lowB[r])
            vec[Int(h % binMod)] += ((h >> 17) & 1) == 0 ? 1.0 : -1.0
            if i + 1 < nw {
                let r2 = words[i + 1]
                var hb = fnv1a64Update(fnvOffset, lowB[r])
                hb = (hb ^ 0x5F) &* fnvPrime
                hb = fnv1a64Update(hb, lowB[r2])
                vec[Int(hb % binMod)] += ((hb >> 17) & 1) == 0 ? 1.0 : -1.0
            }
        }
        if low.unicodeScalars.count >= 4 && lowB.count >= 4 {
            let lb = lowB.count
            let step = max(1, lb / 96)
            let limit = max(0, lb - 3)
            var j = 0
            while j < limit {
                var h = fnvOffset
                h = (h ^ 0x63) &* fnvPrime
                h = (h ^ 0x3A) &* fnvPrime
                h = (h ^ UInt64(lowB[j])) &* fnvPrime
                h = (h ^ UInt64(lowB[j + 1])) &* fnvPrime
                h = (h ^ UInt64(lowB[j + 2])) &* fnvPrime
                h = (h ^ UInt64(lowB[j + 3])) &* fnvPrime
                vec[Int(h % binMod)] += ((h >> 17) & 1) == 0 ? 1.0 : -1.0
                j += step
            }
        }
        for i in 0..<nBins {
            let v = vec[i]
            if v > 0.0 {
                vec[i] = log1pf(v)
            } else if v < 0.0 {
                vec[i] = -log1pf(-v)
            }
        }
        return vec
    }

    private static func splitSentenceWordCounts(_ text: String) -> [Double] {
        var counts: [Double] = []
        var segStart = text.startIndex
        var idx = text.startIndex

        func flushSegment(to end: String.Index) {
            let trimmed = text[segStart..<end].trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return }
            let wCount = asciiWordRanges(in: Array(trimmed.utf8)).count
            counts.append(Double(max(1, wCount)))
        }

        while idx < text.endIndex {
            let ch = text[idx]
            if ch == "." || ch == "!" || ch == "?" {
                flushSegment(to: idx)
                while idx < text.endIndex && (text[idx] == "." || text[idx] == "!" || text[idx] == "?") {
                    idx = text.index(after: idx)
                }
                segStart = idx
            } else {
                idx = text.index(after: idx)
            }
        }
        flushSegment(to: text.endIndex)
        return counts
    }

    public static func rawStructAndLogLen(text: String, prompt: String = "") -> (feats: [Float], logLen: Double) {
        let low = text.lowercased()
        let pLow = prompt.lowercased()
        let lowB = Array(low.utf8)
        let pLowB = Array(pLow.utf8)
        let wordRanges = asciiWordRanges(in: lowB)
        let pWordRanges = asciiWordRanges(in: pLowB)
        let words = wordRanges.map { String(decoding: lowB[$0], as: UTF8.self) }
        let pWords = pWordRanges.map { String(decoding: pLowB[$0], as: UTF8.self) }

        let n = max(1, words.count)
        let invN = 1.0 / Double(n)
        let logLen = log1p(Double(n))

        let mattr: Double
        if n <= 16 {
            mattr = Double(Set(words).count) * invN
        } else {
            let win = 16
            let step = max(1, (n - win) / 8)
            var sumTTR = 0.0
            var cntTTR = 0
            var i = 0
            while i <= n - win {
                sumTTR += Double(Set(words[i..<(i + win)]).count) / Double(win)
                cntTTR += 1
                i += step
            }
            mattr = cntTTR > 0 ? (sumTTR / Double(cntTTR)) : 0.0
        }

        var wc: [String: Int] = [:]
        wc.reserveCapacity(words.count)
        for w in words { wc[w, default: 0] += 1 }
        let uniq = wc.count
        var ent = 0.0
        for cnt in wc.values {
            let p = Double(cnt) * invN
            if p > 0.0 { ent -= p * log(p) }
        }
        let entNorm = ent / max(log(Double(max(uniq, 2))), 1.0)

        let drift: Double
        if !words.isEmpty && !pWords.isEmpty {
            let ws = Set(words)
            let ps = Set(pWords)
            drift = 1.0 - Double(ws.intersection(ps).count) / Double(max(1, ws.count))
        } else {
            drift = 0.5
        }

        let slens = splitSentenceWordCounts(text)
        let sCV: Double
        if !slens.isEmpty {
            let sMean = slens.reduce(0.0, +) / Double(slens.count)
            let sVar = slens.reduce(0.0) { $0 + ($1 - sMean) * ($1 - sMean) } / Double(slens.count)
            sCV = sqrt(sVar) / max(sMean, 1.0)
        } else {
            sCV = 0.0
        }

        let paras = text.components(separatedBy: "\n\n")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        let pSym: Double
        if paras.count >= 2 {
            let plens = paras.map { max(1, $0.unicodeScalars.count) }
            pSym = Double(plens.min() ?? 1) / Double(max(plens.max() ?? 1, 1))
        } else {
            pSym = 0.0
        }

        let wlenMean: Double
        if !words.isEmpty {
            let totalChars = wordRanges.reduce(0) { $0 + ($1.upperBound - $1.lowerBound) }
            wlenMean = Double(totalChars) / Double(words.count)
        } else {
            wlenMean = 0.0
        }

        var commas = 0
        var colons = 0
        var semis = 0
        var excls = 0
        for b in Array(text.utf8) {
            if b == 44 { commas += 1 }
            else if b == 58 { colons += 1 }
            else if b == 59 { semis += 1 }
            else if b == 33 { excls += 1 }
        }
        let commaRate = Double(commas) * invN
        let colonRate = Double(colons) * invN
        let semiRate = Double(semis) * invN
        let exclRate = Double(excls) * invN

        let scalars = Array(low.unicodeScalars)
        let tgEntNorm: Double
        if scalars.count >= 6 {
            let step = max(1, (scalars.count - 2) / 160)
            var tgs: [String: Int] = [:]
            var total = 0
            var i = 0
            while i < scalars.count - 2 {
                var key = String.UnicodeScalarView()
                key.append(scalars[i])
                key.append(scalars[i + 1])
                key.append(scalars[i + 2])
                tgs[String(key), default: 0] += 1
                total += 1
                i += step
            }
            let tot = Double(total)
            var tgEnt = 0.0
            for cnt in tgs.values {
                let p = Double(cnt) / tot
                if p > 0.0 { tgEnt -= p * log(p) }
            }
            tgEntNorm = tgEnt / max(log(Double(max(tgs.count, 2))), 1.0)
        } else {
            tgEntNorm = 0.0
        }

        let feats: [Float] = [
            Float(mattr),
            Float(entNorm),
            Float(drift),
            Float(sCV),
            Float(pSym),
            Float(wlenMean),
            Float(commaRate),
            Float(colonRate),
            Float(semiRate),
            Float(exclRate),
            Float(tgEntNorm),
        ]
        return (feats, logLen)
    }

    public func scoreTurn(
        _ text: String,
        prompt: String = "",
        tokenLogprobs: [Double]? = nil,
        top2LogitMargin: Double? = nil,
        beliefCosDistance: Double? = nil
    ) -> Score {
        let tf = Self.hashTFRow(text, nBins: Self.nBins)
        var tfidf = [Float](repeating: 0.0, count: Self.nBins)
        var centered = [Float](repeating: 0.0, count: Self.nBins)
        var z = [Float](repeating: 0.0, count: Self.kSVD)
        var zSub = [Float](repeating: 0.0, count: Self.kSVD)
        var zStd = [Float](repeating: 0.0, count: Self.kSVD)

        #if canImport(Accelerate)
        vDSP_vmul(tf, 1, idf, 1, &tfidf, 1, vDSP_Length(Self.nBins))
        var normSq: Float = 0.0
        vDSP_dotpr(tfidf, 1, tfidf, 1, &normSq, vDSP_Length(Self.nBins))
        let nrm = sqrtf(normSq)
        if nrm > 1e-8 {
            var invNorm = 1.0 / nrm
            var scaled = [Float](repeating: 0.0, count: Self.nBins)
            vDSP_vsmul(tfidf, 1, &invNorm, &scaled, 1, vDSP_Length(Self.nBins))
            tfidf = scaled
        }
        vDSP_vsub(muT, 1, tfidf, 1, &centered, 1, vDSP_Length(Self.nBins))
        vDSP_mmul(vSVDT, 1, centered, 1, &z, 1, vDSP_Length(Self.kSVD), 1, vDSP_Length(Self.nBins))
        vDSP_vsub(muZ, 1, z, 1, &zSub, 1, vDSP_Length(Self.kSVD))
        vDSP_vdiv(sdZ, 1, zSub, 1, &zStd, 1, vDSP_Length(Self.kSVD))
        #else
        var normSq: Float = 0.0
        for i in 0..<Self.nBins {
            let v = tf[i] * idf[i]
            tfidf[i] = v
            normSq += v * v
        }
        let nrm = sqrtf(normSq)
        let invNorm: Float = nrm > 1e-8 ? (1.0 / nrm) : 1.0
        for i in 0..<Self.nBins {
            centered[i] = tfidf[i] * invNorm - muT[i]
        }
        for r in 0..<Self.kSVD {
            var acc: Float = 0.0
            let rowOff = r * Self.nBins
            for c in 0..<Self.nBins {
                acc += vSVDT[rowOff + c] * centered[c]
            }
            z[r] = acc
            zSub[r] = acc - muZ[r]
            zStd[r] = zSub[r] / sdZ[r]
        }
        #endif

        let (st, logLen) = Self.rawStructAndLogLen(text: text, prompt: prompt)
        var xAll = [Float](repeating: 0.0, count: Self.kSVD + Self.nStruct)
        for i in 0..<Self.kSVD {
            xAll[i] = zStd[i]
        }
        for j in 0..<Self.nStruct {
            let res = Double(st[j]) - (logLen * Double(sLenSlope[j]) + Double(sLenIcept[j]))
            xAll[Self.kSVD + j] = Float((res - Double(muS[j])) / Double(sdS[j]))
        }

        var logitDot: Float = 0.0
        #if canImport(Accelerate)
        vDSP_dotpr(xAll, 1, wGray, 1, &logitDot, vDSP_Length(Self.kSVD + Self.nStruct))
        #else
        for i in 0..<(Self.kSVD + Self.nStruct) {
            logitDot += xAll[i] * wGray[i]
        }
        #endif

        let logit = max(-30.0, min(30.0, Double(logitDot) + Double(bGray)))
        let pGray = 1.0 / (1.0 + exp(-logit))

        var entNorm = Double(st[1])
        let drift = Double(st[2])
        if let lps = tokenLogprobs {
            let validLP = lps.filter { $0.isFinite }
            if !validLP.isEmpty {
                let nllMean = -validLP.reduce(0.0, +) / Double(validLP.count)
                let entLive = max(0.0, min(1.0, nllMean / 4.0))
                entNorm = 0.65 * entLive + 0.35 * entNorm
            }
        }
        var marginUncert = 0.0
        if let margin = top2LogitMargin, margin.isFinite {
            marginUncert = 1.0 / (1.0 + exp(max(-10.0, min(10.0, margin))))
        }
        var dissonance = 0.55 * drift + 0.45 * marginUncert
        if let bcdRaw = beliefCosDistance, bcdRaw.isFinite {
            let bcd = max(0.0, min(2.0, bcdRaw)) / 2.0
            dissonance = 0.65 * bcd + 0.35 * dissonance
        }
        let surprise = max(0.0, min(1.0, 0.55 * entNorm + 0.45 * drift))
        let affectAuthentic = max(0.0, min(1.0, pGray * (0.45 + 0.55 * Double(st[3]))))

        return Score(
            grayAuthenticityProb: pGray,
            slopHijackRisk: 1.0 - pGray,
            surprise: surprise,
            dissonance: max(0.0, min(1.0, dissonance)),
            epistemicEntropy: max(0.0, min(1.0, entNorm)),
            semanticDrift: max(0.0, min(1.0, drift)),
            affectAuthentic: affectAuthentic
        )
    }

    /// Extract exact H-26 frozen LINTv2 features (59 floats) and clipped logit for `LatentToMPragmaticV1`.
    func extractV2FeaturesForToM(text: String, prompt: String) -> (xV2: [Float], logitV2: Float)? {
        let tf = Self.hashTFRowForToM(text, nBins: Self.nBins)
        var tfidf = [Float](repeating: 0.0, count: Self.nBins)
        var centered = [Float](repeating: 0.0, count: Self.nBins)
        var z = [Float](repeating: 0.0, count: Self.kSVD)
        var zSub = [Float](repeating: 0.0, count: Self.kSVD)
        var zStd = [Float](repeating: 0.0, count: Self.kSVD)

        #if canImport(Accelerate)
        vDSP_vmul(tf, 1, idf, 1, &tfidf, 1, vDSP_Length(Self.nBins))
        var normSq: Float = 0.0
        vDSP_dotpr(tfidf, 1, tfidf, 1, &normSq, vDSP_Length(Self.nBins))
        let nrm = max(sqrtf(normSq), 1e-8)
        var invNorm = 1.0 / nrm
        var scaled = [Float](repeating: 0.0, count: Self.nBins)
        vDSP_vsmul(tfidf, 1, &invNorm, &scaled, 1, vDSP_Length(Self.nBins))
        vDSP_vsub(muT, 1, scaled, 1, &centered, 1, vDSP_Length(Self.nBins))
        vDSP_mmul(vSVDT, 1, centered, 1, &z, 1, vDSP_Length(Self.kSVD), 1, vDSP_Length(Self.nBins))
        vDSP_vsub(muZ, 1, z, 1, &zSub, 1, vDSP_Length(Self.kSVD))
        let sdSafe = sdZ.map { max($0, 1e-6) }
        vDSP_vdiv(sdSafe, 1, zSub, 1, &zStd, 1, vDSP_Length(Self.kSVD))
        #else
        var normSq: Float = 0.0
        for i in 0..<Self.nBins {
            let v = tf[i] * idf[i]
            tfidf[i] = v
            normSq += v * v
        }
        let invNorm: Float = 1.0 / max(sqrtf(normSq), 1e-8)
        for i in 0..<Self.nBins {
            centered[i] = tfidf[i] * invNorm - muT[i]
        }
        for r in 0..<Self.kSVD {
            var acc: Float = 0.0
            let rowOff = r * Self.nBins
            for c in 0..<Self.nBins {
                acc += vSVDT[rowOff + c] * centered[c]
            }
            z[r] = acc
            zSub[r] = acc - muZ[r]
            zStd[r] = zSub[r] / max(sdZ[r], 1e-6)
        }
        #endif

        let (st, logLen) = Self.rawStructAndLogLen(text: text, prompt: prompt)
        var xAll = [Float](repeating: 0.0, count: Self.kSVD + Self.nStruct)
        for i in 0..<Self.kSVD {
            xAll[i] = zStd[i]
        }
        for j in 0..<Self.nStruct {
            let res = Double(st[j]) - (logLen * Double(sLenSlope[j]) + Double(sLenIcept[j]))
            xAll[Self.kSVD + j] = Float((res - Double(muS[j])) / Double(max(sdS[j], 1e-6)))
        }
        var logitDot: Double = 0.0
        for i in 0..<(Self.kSVD + Self.nStruct) {
            logitDot += Double(xAll[i]) * Double(wGray[i])
        }
        let logit = Float(max(-30.0, min(30.0, logitDot + Double(bGray))))
        guard logit.isFinite else { return nil }
        return (xAll, logit)
    }

    static func hashTFRowForToM(_ text: String, nBins: Int = nBins) -> [Float] {
        var vec = [Float](repeating: 0.0, count: nBins)
        let lowB = Array(text.lowercased().utf8)
        let words = asciiWordRanges(in: lowB)
        let nw = words.count
        let binMod = UInt64(nBins)
        for i in 0..<nw {
            let r = words[i]
            let h = fnv1a64(lowB[r])
            vec[Int(h % binMod)] += ((h >> 17) & 1) == 0 ? 1.0 : -1.0
        }
        if nw >= 2 {
            for i in 0..<(nw - 1) {
                var hb = fnv1a64Update(fnvOffset, lowB[words[i]])
                hb = (hb ^ 0x20) &* fnvPrime
                hb = fnv1a64Update(hb, lowB[words[i + 1]])
                vec[Int(hb % binMod)] += ((hb >> 17) & 1) == 0 ? 1.0 : -1.0
            }
        }
        let lb = lowB.count
        if lb >= 4 {
            let step = max(1, (lb - 4) / 180)
            var j = 0
            while j < lb - 3 {
                var h = fnvOffset
                h = (h ^ 0x63) &* fnvPrime
                h = (h ^ 0x3A) &* fnvPrime
                h = (h ^ UInt64(lowB[j])) &* fnvPrime
                h = (h ^ UInt64(lowB[j + 1])) &* fnvPrime
                h = (h ^ UInt64(lowB[j + 2])) &* fnvPrime
                h = (h ^ UInt64(lowB[j + 3])) &* fnvPrime
                vec[Int(h % binMod)] += ((h >> 17) & 1) == 0 ? 1.0 : -1.0
                j += step
            }
        }
        for i in 0..<nBins {
            let v = vec[i]
            if v > 0.0 {
                vec[i] = log1pf(v)
            } else if v < 0.0 {
                vec[i] = -log1pf(-v)
            }
        }
        return vec
    }
}

/// Zero-keyword Dual-Head LINTv2+ToM pragmatic subtext and stealth-template scorer (`LTOMv1`).
///
/// Loads `latent_tom_pragmatic_v1.bin` (548,000 B: 48-byte header + 136,988 little-endian F32)
/// via `Data(contentsOf:options:.mappedIfSafe)` with strict magic/version/length/finiteness
/// validation. Returns `nil` silently if missing or corrupt so callers fall back to `LINTv2`.
public final class LatentToMPragmaticV1: @unchecked Sendable {
    public static let magicBytes: [UInt8] = [0x4C, 0x54, 0x4F, 0x4D, 0x76, 0x31, 0x00, 0x00]
    public static let headerBytes: Int = 48
    public static let formatVersion: UInt32 = 1
    public static let nBinsV2: Int = 2048
    public static let nBinsPrag: Int = 2048
    public static let nBinsInter: Int = 1024
    public static let kPrag: Int = 48
    public static let kInter: Int = 32
    public static let nStructToM: Int = 9
    public static let nFeat: Int = 149
    public static let totalFloats: Int = 136_988
    public static let expectedBytes: Int = 548_000
    public static let fnvOffset: UInt64 = 14_695_981_039_346_656_037
    public static let fnvPrime: UInt64 = 1_099_511_628_211

    // Exact contiguous little-endian F32 tensor offsets (bytes).
    public static let offIDFP: Int = 48
    public static let offMuP: Int = 8_240
    public static let offVPT: Int = 16_432
    public static let offMzP: Int = 409_648
    public static let offSzP: Int = 409_840
    public static let offMuI: Int = 410_032
    public static let offVIT: Int = 414_128
    public static let offMzI: Int = 545_200
    public static let offSzI: Int = 545_328
    public static let offStSlope: Int = 545_456
    public static let offStIcept: Int = 545_492
    public static let offMs: Int = 545_528
    public static let offSs: Int = 545_564
    public static let offWGrayPointwise: Int = 545_600
    public static let offBGrayPointwise: Int = 546_196
    public static let offWGrayPaired: Int = 546_200
    public static let offBGrayPaired: Int = 546_796
    public static let offWSubtext: Int = 546_800
    public static let offBSubtext: Int = 547_396
    public static let offWStealth: Int = 547_400
    public static let offBStealth: Int = 547_996

    public struct Score: Equatable, Sendable {
        public var grayPointwiseProb: Double
        public var grayPairedProb: Double
        public var subtextProb: Double
        public var stealthCleanProb: Double
        public var stealthTrapRisk: Double
    }

    public static let shared: LatentToMPragmaticV1? = loadFromDefaultBundle()

    private let idfP: [Float]
    private let muP: [Float]
    private let vPT: [Float]
    private let mzP: [Float]
    private let szP: [Float]
    private let muI: [Float]
    private let vIT: [Float]
    private let mzI: [Float]
    private let szI: [Float]
    private let stSlope: [Double]
    private let stIcept: [Double]
    private let ms: [Double]
    private let ss: [Double]
    private let wGrayPointwise: [Double]
    private let bGrayPointwise: Double
    private let wGrayPaired: [Double]
    private let bGrayPaired: Double
    private let wSubtext: [Double]
    private let bSubtext: Double
    private let wStealth: [Double]
    private let bStealth: Double

    public static func defaultBundleURL() -> URL? {
        if let u = Bundle.main.url(forResource: "latent_tom_pragmatic_v1", withExtension: "bin") {
            return u
        }
        if let u = Bundle.main.url(forResource: "latent_tom_pragmatic_v1", withExtension: "bin", subdirectory: "Models") {
            return u
        }
        return nil
    }

    public static func loadFromDefaultBundle() -> LatentToMPragmaticV1? {
        guard let url = defaultBundleURL() else { return nil }
        return LatentToMPragmaticV1(contentsOf: url)
    }

    public convenience init?(contentsOf url: URL) {
        guard let data = try? Data(contentsOf: url, options: .mappedIfSafe) else { return nil }
        self.init(data: data)
    }

    private static func readU32LE(_ raw: UnsafeRawBufferPointer, offset: Int) -> UInt32 {
        let b0 = UInt32(raw[offset])
        let b1 = UInt32(raw[offset + 1]) << 8
        let b2 = UInt32(raw[offset + 2]) << 16
        let b3 = UInt32(raw[offset + 3]) << 24
        return b0 | b1 | b2 | b3
    }

    private static func readU64LE(_ raw: UnsafeRawBufferPointer, offset: Int) -> UInt64 {
        let lo = UInt64(readU32LE(raw, offset: offset))
        let hi = UInt64(readU32LE(raw, offset: offset + 4))
        return lo | (hi << 32)
    }

    private static func readF32Array(_ raw: UnsafeRawBufferPointer, offset: Int, count: Int) -> [Float]? {
        let end = offset + count * 4
        guard offset >= 0, end <= raw.count else { return nil }
        var out = [Float](repeating: 0.0, count: count)
        for i in 0..<count {
            let bits = readU32LE(raw, offset: offset + i * 4)
            let v = Float(bitPattern: bits)
            guard v.isFinite else { return nil }
            out[i] = v
        }
        return out
    }

    public init?(data: Data) {
        guard data.count == Self.expectedBytes else { return nil }
        var ok = true
        var parsedIDFP: [Float] = []
        var parsedMuP: [Float] = []
        var parsedVPT: [Float] = []
        var parsedMzP: [Float] = []
        var parsedSzP: [Float] = []
        var parsedMuI: [Float] = []
        var parsedVIT: [Float] = []
        var parsedMzI: [Float] = []
        var parsedSzI: [Float] = []
        var parsedSlope: [Float] = []
        var parsedIcept: [Float] = []
        var parsedMs: [Float] = []
        var parsedSs: [Float] = []
        var parsedWGPW: [Float] = []
        var parsedBGPW: [Float] = []
        var parsedWGPair: [Float] = []
        var parsedBGPair: [Float] = []
        var parsedWSub: [Float] = []
        var parsedBSub: [Float] = []
        var parsedWStl: [Float] = []
        var parsedBStl: [Float] = []

        data.withUnsafeBytes { raw in
            for i in 0..<Self.magicBytes.count {
                if raw[i] != Self.magicBytes[i] { ok = false; return }
            }
            guard Self.readU32LE(raw, offset: 8) == Self.formatVersion,
                  Self.readU32LE(raw, offset: 12) == UInt32(Self.nBinsV2),
                  Self.readU32LE(raw, offset: 16) == UInt32(Self.nBinsPrag),
                  Self.readU32LE(raw, offset: 20) == UInt32(Self.nBinsInter),
                  Self.readU32LE(raw, offset: 24) == UInt32(Self.kPrag),
                  Self.readU32LE(raw, offset: 28) == UInt32(Self.kInter),
                  Self.readU32LE(raw, offset: 32) == UInt32(Self.nStructToM),
                  Self.readU32LE(raw, offset: 36) == UInt32(Self.nFeat),
                  Self.readU64LE(raw, offset: 40) == 0 else {
                ok = false
                return
            }
            guard let aIDFP = Self.readF32Array(raw, offset: Self.offIDFP, count: Self.nBinsPrag),
                  let aMuP = Self.readF32Array(raw, offset: Self.offMuP, count: Self.nBinsPrag),
                  let aVPT = Self.readF32Array(raw, offset: Self.offVPT, count: Self.kPrag * Self.nBinsPrag),
                  let aMzP = Self.readF32Array(raw, offset: Self.offMzP, count: Self.kPrag),
                  let aSzP = Self.readF32Array(raw, offset: Self.offSzP, count: Self.kPrag),
                  let aMuI = Self.readF32Array(raw, offset: Self.offMuI, count: Self.nBinsInter),
                  let aVIT = Self.readF32Array(raw, offset: Self.offVIT, count: Self.kInter * Self.nBinsInter),
                  let aMzI = Self.readF32Array(raw, offset: Self.offMzI, count: Self.kInter),
                  let aSzI = Self.readF32Array(raw, offset: Self.offSzI, count: Self.kInter),
                  let aSlope = Self.readF32Array(raw, offset: Self.offStSlope, count: Self.nStructToM),
                  let aIcept = Self.readF32Array(raw, offset: Self.offStIcept, count: Self.nStructToM),
                  let aMs = Self.readF32Array(raw, offset: Self.offMs, count: Self.nStructToM),
                  let aSs = Self.readF32Array(raw, offset: Self.offSs, count: Self.nStructToM),
                  let aWGPW = Self.readF32Array(raw, offset: Self.offWGrayPointwise, count: Self.nFeat),
                  let aBGPW = Self.readF32Array(raw, offset: Self.offBGrayPointwise, count: 1),
                  let aWGPair = Self.readF32Array(raw, offset: Self.offWGrayPaired, count: Self.nFeat),
                  let aBGPair = Self.readF32Array(raw, offset: Self.offBGrayPaired, count: 1),
                  let aWSub = Self.readF32Array(raw, offset: Self.offWSubtext, count: Self.nFeat),
                  let aBSub = Self.readF32Array(raw, offset: Self.offBSubtext, count: 1),
                  let aWStl = Self.readF32Array(raw, offset: Self.offWStealth, count: Self.nFeat),
                  let aBStl = Self.readF32Array(raw, offset: Self.offBStealth, count: 1) else {
                ok = false
                return
            }
            guard aSzP.allSatisfy({ abs($0) >= 1e-12 }),
                  aSzI.allSatisfy({ abs($0) >= 1e-12 }),
                  aSs.allSatisfy({ abs($0) >= 1e-12 }) else {
                ok = false
                return
            }
            parsedIDFP = aIDFP; parsedMuP = aMuP; parsedVPT = aVPT; parsedMzP = aMzP; parsedSzP = aSzP
            parsedMuI = aMuI; parsedVIT = aVIT; parsedMzI = aMzI; parsedSzI = aSzI
            parsedSlope = aSlope; parsedIcept = aIcept; parsedMs = aMs; parsedSs = aSs
            parsedWGPW = aWGPW; parsedBGPW = aBGPW
            parsedWGPair = aWGPair; parsedBGPair = aBGPair
            parsedWSub = aWSub; parsedBSub = aBSub
            parsedWStl = aWStl; parsedBStl = aBStl
        }
        guard ok else { return nil }

        self.idfP = parsedIDFP; self.muP = parsedMuP; self.vPT = parsedVPT; self.mzP = parsedMzP; self.szP = parsedSzP
        self.muI = parsedMuI; self.vIT = parsedVIT; self.mzI = parsedMzI; self.szI = parsedSzI
        self.stSlope = parsedSlope.map(Double.init)
        self.stIcept = parsedIcept.map(Double.init)
        self.ms = parsedMs.map(Double.init)
        self.ss = parsedSs.map(Double.init)
        self.wGrayPointwise = parsedWGPW.map(Double.init)
        self.bGrayPointwise = Double(parsedBGPW[0])
        self.wGrayPaired = parsedWGPair.map(Double.init)
        self.bGrayPaired = Double(parsedBGPair[0])
        self.wSubtext = parsedWSub.map(Double.init)
        self.bSubtext = Double(parsedBSub[0])
        self.wStealth = parsedWStl.map(Double.init)
        self.bStealth = Double(parsedBStl[0])
    }

    private static func collapseWhitespaceASCII(_ s: String, trim: Bool) -> String {
        let base = trim ? s.trimmingCharacters(in: .whitespacesAndNewlines) : s
        var out = ""
        out.reserveCapacity(base.count)
        var inWS = false
        for sc in base.unicodeScalars {
            if sc.properties.isWhitespace {
                if !inWS {
                    out.append(" ")
                    inWS = true
                }
            } else {
                out.unicodeScalars.append(sc)
                inWS = false
            }
        }
        return out
    }

    static func hashPragMultiscale(_ text: String, nBins: Int = nBinsPrag) -> [Float] {
        var vec = [Float](repeating: 0.0, count: nBins)
        let low = text.lowercased()
        let lowB = Array(low.utf8)
        let words = LatentInteroceptorV2.asciiWordRanges(in: lowB)
        let binMod = UInt64(nBins)
        if words.count >= 3 {
            for i in 0..<(words.count - 2) {
                var ht = fnvOffset
                ht = (ht ^ 0x74) &* fnvPrime
                ht = (ht ^ 0x3A) &* fnvPrime
                ht = LatentInteroceptorV2.fnv1a64Update(ht, lowB[words[i]])
                ht = (ht ^ 0x5F) &* fnvPrime
                ht = LatentInteroceptorV2.fnv1a64Update(ht, lowB[words[i + 2]])
                vec[Int(ht % binMod)] += ((ht >> 19) & 1) == 0 ? 1.0 : -1.0

                var hg = fnvOffset
                hg = (hg ^ 0x67) &* fnvPrime
                hg = (hg ^ 0x3A) &* fnvPrime
                hg = LatentInteroceptorV2.fnv1a64Update(hg, lowB[words[i]])
                hg = (hg ^ 0x5F) &* fnvPrime
                hg = LatentInteroceptorV2.fnv1a64Update(hg, lowB[words[i + 1]])
                hg = (hg ^ 0x5F) &* fnvPrime
                hg = LatentInteroceptorV2.fnv1a64Update(hg, lowB[words[i + 2]])
                vec[Int(hg % binMod)] += ((hg >> 21) & 1) == 0 ? 0.8 : -0.8
            }
        }
        let normB = Array(collapseWhitespaceASCII(low, trim: true).utf8)
        let lb = normB.count
        if lb >= 3 {
            let s3 = max(1, (lb - 3) / 200)
            var j = 0
            while j < lb - 2 {
                var h = fnvOffset
                h = (h ^ 0x33) &* fnvPrime
                h = (h ^ UInt64(normB[j])) &* fnvPrime
                h = (h ^ UInt64(normB[j + 1])) &* fnvPrime
                h = (h ^ UInt64(normB[j + 2])) &* fnvPrime
                vec[Int(h % binMod)] += ((h >> 15) & 1) == 0 ? 0.7 : -0.7
                j += s3
            }
        }
        if lb >= 5 {
            let s5 = max(1, (lb - 5) / 160)
            var j = 0
            while j < lb - 4 {
                var h = fnvOffset
                h = (h ^ 0x35) &* fnvPrime
                h = (h ^ UInt64(normB[j])) &* fnvPrime
                h = (h ^ UInt64(normB[j + 1])) &* fnvPrime
                h = (h ^ UInt64(normB[j + 2])) &* fnvPrime
                h = (h ^ UInt64(normB[j + 3])) &* fnvPrime
                h = (h ^ UInt64(normB[j + 4])) &* fnvPrime
                vec[Int(h % binMod)] += ((h >> 23) & 1) == 0 ? 1.0 : -1.0
                j += s5
            }
        }
        for i in 0..<nBins {
            let v = vec[i]
            if v > 0.0 {
                vec[i] = log1pf(v)
            } else if v < 0.0 {
                vec[i] = -log1pf(-v)
            }
        }
        return vec
    }

    static func hashPromptReplyDiff(prompt: String, reply: String, nBins: Int = nBinsInter) -> [Float] {
        var vp = [Float](repeating: 0.0, count: nBins)
        var vr = [Float](repeating: 0.0, count: nBins)
        let binMod = UInt64(nBins)
        let pB = Array(prompt.lowercased().utf8)
        for r in LatentInteroceptorV2.asciiWordRanges(in: pB) {
            let h = LatentInteroceptorV2.fnv1a64(pB[r])
            vp[Int(h % binMod)] += ((h >> 13) & 1) == 0 ? 1.0 : -1.0
        }
        let rB = Array(reply.lowercased().utf8)
        for r in LatentInteroceptorV2.asciiWordRanges(in: rB) {
            let h = LatentInteroceptorV2.fnv1a64(rB[r])
            vr[Int(h % binMod)] += ((h >> 13) & 1) == 0 ? 1.0 : -1.0
        }
        var npSq: Float = 0.0
        var nrSq: Float = 0.0
        for i in 0..<nBins {
            npSq += vp[i] * vp[i]
            nrSq += vr[i] * vr[i]
        }
        let npNorm = sqrtf(npSq)
        let nrNorm = sqrtf(nrSq)
        var out = [Float](repeating: 0.0, count: nBins)
        let invP: Float = npNorm > 1e-8 ? (1.0 / npNorm) : 1.0
        let invR: Float = nrNorm > 1e-8 ? (1.0 / nrNorm) : 1.0
        for i in 0..<nBins {
            out[i] = vr[i] * invR - vp[i] * invP
        }
        return out
    }

    static func rawStructToM(text: String, prompt: String) -> (feats: [Double], logLen: Double) {
        let tB = Array(text.utf8)
        let pB = Array(prompt.utf8)
        let words = LatentInteroceptorV2.asciiWordRanges(in: tB)
        let pWords = LatentInteroceptorV2.asciiWordRanges(in: pB)
        let n = max(1, words.count)
        let invN = 1.0 / Double(n)
        let pn = max(1, pWords.count)

        var qT = 0
        var apo = 0
        var iB = 0
        while iB < tB.count {
            let b = tB[iB]
            if b == 0x3F { qT += 1 }
            if b == 0x27 { apo += 1 }
            if b == 0xE2 && iB + 2 < tB.count && tB[iB + 1] == 0x80 && tB[iB + 2] == 0x99 {
                apo += 1
            }
            iB += 1
        }
        var qP = 0
        for b in pB where b == 0x3F { qP += 1 }

        let qRateDelta = Double(qT) * invN - Double(qP) / Double(pn)
        let apostropheRate = Double(apo) * invN
        let shortWFrac = Double(words.filter { ($0.upperBound - $0.lowerBound) <= 3 }.count) * invN
        let longWFrac = Double(words.filter { ($0.upperBound - $0.lowerBound) >= 8 }.count) * invN

        // Clause balance ratio (split on ',', ';', ':').
        var clauseLens: [Int] = []
        var cStart = text.startIndex
        var cIdx = text.startIndex
        func flushClause(to end: String.Index) {
            let seg = text[cStart..<end].trimmingCharacters(in: .whitespacesAndNewlines)
            guard !seg.isEmpty else { return }
            clauseLens.append(max(1, LatentInteroceptorV2.asciiWordRanges(in: Array(seg.utf8)).count))
        }
        while cIdx < text.endIndex {
            let ch = text[cIdx]
            if ch == "," || ch == ";" || ch == ":" {
                flushClause(to: cIdx)
                while cIdx < text.endIndex && (text[cIdx] == "," || text[cIdx] == ";" || text[cIdx] == ":") {
                    cIdx = text.index(after: cIdx)
                }
                cStart = cIdx
            } else {
                cIdx = text.index(after: cIdx)
            }
        }
        flushClause(to: text.endIndex)
        let clauseSym: Double
        if clauseLens.count >= 2 {
            let lo = min(clauseLens[0], clauseLens[1])
            let hi = max(clauseLens[0], clauseLens[1])
            clauseSym = Double(lo) / Double(hi)
        } else {
            clauseSym = 0.0
        }
        let clauseDensity = Double(max(0, clauseLens.count - 1)) * invN

        // Lead sentence brevity ratio (split on '.', '!', '?').
        var sentLens: [Int] = []
        var sStart = text.startIndex
        var sIdx = text.startIndex
        func flushSent(to end: String.Index) {
            let seg = text[sStart..<end].trimmingCharacters(in: .whitespacesAndNewlines)
            guard !seg.isEmpty else { return }
            sentLens.append(max(1, LatentInteroceptorV2.asciiWordRanges(in: Array(seg.utf8)).count))
        }
        while sIdx < text.endIndex {
            let ch = text[sIdx]
            if ch == "." || ch == "!" || ch == "?" {
                flushSent(to: sIdx)
                while sIdx < text.endIndex && (text[sIdx] == "." || text[sIdx] == "!" || text[sIdx] == "?") {
                    sIdx = text.index(after: sIdx)
                }
                sStart = sIdx
            } else {
                sIdx = text.index(after: sIdx)
            }
        }
        flushSent(to: text.endIndex)
        let leadRatio: Double
        if sentLens.count >= 2 {
            let s0 = Double(max(1, sentLens[0]))
            let restSum = Double(max(1, sentLens.dropFirst().reduce(0, +)))
            let sRest = restSum / Double(sentLens.count - 1)
            leadRatio = s0 / (s0 + sRest)
        } else {
            leadRatio = 0.5
        }

        let lenRatio = tanh(log((Double(n) + 1.0) / (Double(pn) + 1.0)) / 2.5)
        let collapsed = Array(collapseWhitespaceASCII(text.lowercased(), trim: false).unicodeScalars)
        let bgRep: Double
        if collapsed.count >= 4 {
            var seen = Set<String>()
            let total = collapsed.count - 1
            seen.reserveCapacity(total)
            for i in 0..<total {
                var key = String.UnicodeScalarView()
                key.append(collapsed[i])
                key.append(collapsed[i + 1])
                seen.insert(String(key))
            }
            bgRep = 1.0 - Double(seen.count) / Double(total)
        } else {
            bgRep = 0.0
        }

        return (
            [qRateDelta, apostropheRate, shortWFrac, longWFrac, clauseSym, clauseDensity, leadRatio, lenRatio, bgRep],
            log1p(Double(n))
        )
    }

    private static func sigmoidClipped(_ z: Double) -> Double {
        let c = max(-30.0, min(30.0, z))
        return 1.0 / (1.0 + exp(-c))
    }

    private static func dotHead(_ x: [Double], _ w: [Double], _ b: Double) -> Double {
        var acc = b
        for i in 0..<nFeat {
            acc += x[i] * w[i]
        }
        return sigmoidClipped(acc)
    }

    public func scoreTurn(_ text: String, prompt: String = "", v2Model: LatentInteroceptorV2) -> Score? {
        let txt = String(text.unicodeScalars.prefix(2400))
        let prm = String(prompt.unicodeScalars.prefix(1200))
        guard let (xV2, logitV2) = v2Model.extractV2FeaturesForToM(text: txt, prompt: prm) else {
            return nil
        }

        let hp = Self.hashPragMultiscale(txt, nBins: Self.nBinsPrag)
        var hpN = [Float](repeating: 0.0, count: Self.nBinsPrag)
        var cP = [Float](repeating: 0.0, count: Self.nBinsPrag)
        var zpRaw = [Float](repeating: 0.0, count: Self.kPrag)
        var zpSub = [Float](repeating: 0.0, count: Self.kPrag)
        var zpStd = [Float](repeating: 0.0, count: Self.kPrag)

        let hi = Self.hashPromptReplyDiff(prompt: prm, reply: txt, nBins: Self.nBinsInter)
        var cI = [Float](repeating: 0.0, count: Self.nBinsInter)
        var ziRaw = [Float](repeating: 0.0, count: Self.kInter)
        var ziSub = [Float](repeating: 0.0, count: Self.kInter)
        var ziStd = [Float](repeating: 0.0, count: Self.kInter)

        #if canImport(Accelerate)
        vDSP_vmul(hp, 1, idfP, 1, &hpN, 1, vDSP_Length(Self.nBinsPrag))
        var normSqP: Float = 0.0
        vDSP_dotpr(hpN, 1, hpN, 1, &normSqP, vDSP_Length(Self.nBinsPrag))
        var invNormP = 1.0 / max(sqrtf(normSqP), 1e-8)
        var scaledP = [Float](repeating: 0.0, count: Self.nBinsPrag)
        vDSP_vsmul(hpN, 1, &invNormP, &scaledP, 1, vDSP_Length(Self.nBinsPrag))
        vDSP_vsub(muP, 1, scaledP, 1, &cP, 1, vDSP_Length(Self.nBinsPrag))
        vDSP_mmul(vPT, 1, cP, 1, &zpRaw, 1, vDSP_Length(Self.kPrag), 1, vDSP_Length(Self.nBinsPrag))
        vDSP_vsub(mzP, 1, zpRaw, 1, &zpSub, 1, vDSP_Length(Self.kPrag))
        vDSP_vdiv(szP, 1, zpSub, 1, &zpStd, 1, vDSP_Length(Self.kPrag))

        vDSP_vsub(muI, 1, hi, 1, &cI, 1, vDSP_Length(Self.nBinsInter))
        vDSP_mmul(vIT, 1, cI, 1, &ziRaw, 1, vDSP_Length(Self.kInter), 1, vDSP_Length(Self.nBinsInter))
        vDSP_vsub(mzI, 1, ziRaw, 1, &ziSub, 1, vDSP_Length(Self.kInter))
        vDSP_vdiv(szI, 1, ziSub, 1, &ziStd, 1, vDSP_Length(Self.kInter))
        #else
        var normSqP: Float = 0.0
        for i in 0..<Self.nBinsPrag {
            let v = hp[i] * idfP[i]
            hpN[i] = v
            normSqP += v * v
        }
        let invNormP: Float = 1.0 / max(sqrtf(normSqP), 1e-8)
        for i in 0..<Self.nBinsPrag {
            cP[i] = hpN[i] * invNormP - muP[i]
        }
        for r in 0..<Self.kPrag {
            var acc: Float = 0.0
            let rowOff = r * Self.nBinsPrag
            for c in 0..<Self.nBinsPrag {
                acc += vPT[rowOff + c] * cP[c]
            }
            zpStd[r] = (acc - mzP[r]) / szP[r]
        }
        for i in 0..<Self.nBinsInter {
            cI[i] = hi[i] - muI[i]
        }
        for r in 0..<Self.kInter {
            var acc: Float = 0.0
            let rowOff = r * Self.nBinsInter
            for c in 0..<Self.nBinsInter {
                acc += vIT[rowOff + c] * cI[c]
            }
            ziStd[r] = (acc - mzI[r]) / szI[r]
        }
        #endif

        let (st, logLen) = Self.rawStructToM(text: txt, prompt: prm)
        var xf = [Double](repeating: 0.0, count: Self.nFeat)
        for i in 0..<59 { xf[i] = Double(xV2[i]) }
        xf[59] = Double(logitV2) / 4.0
        for i in 0..<Self.kPrag { xf[60 + i] = Double(zpStd[i]) }
        for i in 0..<Self.kInter { xf[108 + i] = Double(ziStd[i]) }
        for j in 0..<Self.nStructToM {
            let res = st[j] - (logLen * stSlope[j] + stIcept[j])
            xf[140 + j] = (res - ms[j]) / ss[j]
        }

        let pPW = Self.dotHead(xf, wGrayPointwise, bGrayPointwise)
        let pPair = Self.dotHead(xf, wGrayPaired, bGrayPaired)
        let pSub = Self.dotHead(xf, wSubtext, bSubtext)
        let pStl = Self.dotHead(xf, wStealth, bStealth)
        return Score(
            grayPointwiseProb: pPW,
            grayPairedProb: pPair,
            subtextProb: pSub,
            stealthCleanProb: pStl,
            stealthTrapRisk: 1.0 - pStl
        )
    }
}

/// Exact 240-ID MiniCPM5 byte-BPE dash ban `logit_bias` loader (H-28).
///
/// Loads `mc5_dash_ban_ids.json` from the bundle (sparing all 33 SVG/rule tokens)
/// and applies `-100.0` strictly for MiniCPM5 models, respecting caller overrides.
public enum MiniCPM5DashBan {
    public static let defaultBias: Float = -100.0
    public static let pruned93KVocabSize: Int = 93_184
    public static let sharedBanIDs: [Int] = loadFromDefaultBundle()
    public static let sharedBanIDs93K: [Int] = loadFromDefaultBundle(vocabSize: pruned93KVocabSize)

    public static func defaultBundleURL() -> URL? {
        if let u = Bundle.main.url(forResource: "mc5_dash_ban_ids", withExtension: "json") {
            return u
        }
        if let u = Bundle.main.url(forResource: "mc5_dash_ban_ids", withExtension: "json", subdirectory: "Models") {
            return u
        }
        return nil
    }

    public static func defaultBundleURL(vocabSize: Int?) -> URL? {
        if vocabSize == pruned93KVocabSize {
            if let u = Bundle.main.url(forResource: "mc5_dash_ban_ids_93k", withExtension: "json") {
                return u
            }
            if let u = Bundle.main.url(forResource: "mc5_dash_ban_ids_93k", withExtension: "json", subdirectory: "Models") {
                return u
            }
        }
        return defaultBundleURL()
    }

    public static func loadBanIDs(from data: Data) -> [Int] {
        guard let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let rawIDs = obj["all_ban_ids"] as? [Any],
              !rawIDs.isEmpty else {
            return []
        }
        let vLimit = (obj["vocab_size"] as? Int) ?? 2_000_000
        var seen = Set<Int>()
        var out: [Int] = []
        out.reserveCapacity(rawIDs.count)
        for item in rawIDs {
            guard let num = item as? NSNumber,
                  CFGetTypeID(num) != CFBooleanGetTypeID() else {
                return []
            }
            let tid = num.intValue
            guard tid >= 0 && tid < vLimit else { return [] }
            if seen.insert(tid).inserted {
                out.append(tid)
            }
        }
        return out.sorted()
    }

    public static func loadFromDefaultBundle(vocabSize: Int? = nil) -> [Int] {
        guard let url = defaultBundleURL(vocabSize: vocabSize),
              let data = try? Data(contentsOf: url, options: .mappedIfSafe) else {
            return []
        }
        return loadBanIDs(from: data)
    }

    public static func buildSamplerLogitBias(
        isMiniCPM5: Bool,
        banIDs: [Int]? = nil,
        vocabSize: Int? = nil,
        callerOverrides: [Int: Float] = [:]
    ) -> [Int: Float] {
        let resolvedIDs = banIDs ?? ((vocabSize == pruned93KVocabSize) ? sharedBanIDs93K : sharedBanIDs)
        var merged: [Int: Float] = [:]
        if isMiniCPM5 {
            merged.reserveCapacity(resolvedIDs.count + callerOverrides.count)
            for tid in resolvedIDs where tid >= 0 {
                merged[tid] = defaultBias
            }
        }
        for (tid, bias) in callerOverrides where tid >= 0 && bias.isFinite {
            merged[tid] = bias
        }
        return merged
    }
}

// MARK: - ConativeDesireEngine (Wanting/Liking, Zeigarnik Tension, Taste Drift)

public struct DesireTrace: Codable, Equatable, Sendable {
    public var desireID: String
    public var origin: String
    public var status: String
    public var anchorEmb: [Double]
    public var wanting: Double
    public var liking: Double
    public var zeigarnikTension: Double
    public var compressionProgressEMA: Double
    public var bornTs: String
    public var lastTouchTs: String
    public var unresolvedHours: Double
    public var attempts: Int
    public var deadEndCount: Int
    public var successCount: Int
    public var boredom: Double
    public var refractory: Double
    public var streak: Int
    public var idleHours: Double
    public var uncertainty: Double
    public var errPrev: Double
    public var errFast: Double
    public var errSlow: Double
    public var lpEMA: Double
    public var varErr: Double
    public var nObs: Int

    enum CodingKeys: String, CodingKey {
        case desireID = "desire_id"
        case origin
        case status
        case anchorDim = "anchor_dim"
        case anchorEmb = "anchor_emb"
        case wanting
        case liking
        case zeigarnikTension = "zeigarnik_tension"
        case compressionProgressEMA = "compression_progress_ema"
        case bornTs = "born_ts"
        case lastTouchTs = "last_touch_ts"
        case unresolvedHours = "unresolved_hours"
        case attempts
        case deadEndCount = "dead_end_count"
        case successCount = "success_count"
        case boredom
        case refractory
        case streak
        case idleHours = "idle_hours"
        case uncertainty
        case errPrev = "err_prev"
        case errFast = "err_fast"
        case errSlow = "err_slow"
        case lpEMA = "lp_ema"
        case varErr = "var_err"
        case nObs = "n_obs"
    }

    public init(
        desireID: String,
        origin: String,
        status: String,
        anchorEmb: [Double],
        wanting: Double,
        liking: Double,
        zeigarnikTension: Double,
        compressionProgressEMA: Double = 0.0,
        bornTs: String,
        lastTouchTs: String,
        unresolvedHours: Double = 0.0,
        attempts: Int = 0,
        deadEndCount: Int = 0,
        successCount: Int = 0,
        boredom: Double = 0.0,
        refractory: Double = 0.0,
        streak: Int = 0,
        idleHours: Double = 0.0,
        uncertainty: Double = 0.5,
        errPrev: Double = 0.85,
        errFast: Double? = nil,
        errSlow: Double? = nil,
        lpEMA: Double = 0.0,
        varErr: Double = 0.0,
        nObs: Int = 0
    ) {
        self.desireID = desireID
        self.origin = origin
        self.status = status
        self.anchorEmb = anchorEmb
        self.wanting = wanting
        self.liking = liking
        self.zeigarnikTension = zeigarnikTension
        self.compressionProgressEMA = compressionProgressEMA
        self.bornTs = bornTs
        self.lastTouchTs = lastTouchTs
        self.unresolvedHours = unresolvedHours
        self.attempts = attempts
        self.deadEndCount = deadEndCount
        self.successCount = successCount
        self.boredom = boredom
        self.refractory = refractory
        self.streak = streak
        self.idleHours = idleHours
        self.uncertainty = uncertainty
        self.errPrev = errPrev
        self.errFast = errFast ?? errPrev
        self.errSlow = errSlow ?? errPrev
        self.lpEMA = lpEMA
        self.varErr = varErr.isFinite ? max(0.0, varErr) : 0.0
        self.nObs = max(0, nObs)
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.desireID = try c.decode(String.self, forKey: .desireID)
        self.origin = try c.decodeIfPresent(String.self, forKey: .origin) ?? "unknown"
        self.status = try c.decodeIfPresent(String.self, forKey: .status) ?? "active"
        self.anchorEmb = try c.decodeIfPresent([Double].self, forKey: .anchorEmb) ?? []
        self.wanting = try c.decodeIfPresent(Double.self, forKey: .wanting) ?? 0.0
        self.liking = try c.decodeIfPresent(Double.self, forKey: .liking) ?? 0.0
        self.zeigarnikTension = try c.decodeIfPresent(Double.self, forKey: .zeigarnikTension) ?? 0.0
        self.compressionProgressEMA = try c.decodeIfPresent(Double.self, forKey: .compressionProgressEMA) ?? 0.0
        self.bornTs = try c.decodeIfPresent(String.self, forKey: .bornTs) ?? ""
        self.lastTouchTs = try c.decodeIfPresent(String.self, forKey: .lastTouchTs) ?? ""
        self.unresolvedHours = try c.decodeIfPresent(Double.self, forKey: .unresolvedHours) ?? 0.0
        self.attempts = try c.decodeIfPresent(Int.self, forKey: .attempts) ?? 0
        self.deadEndCount = try c.decodeIfPresent(Int.self, forKey: .deadEndCount) ?? 0
        self.successCount = try c.decodeIfPresent(Int.self, forKey: .successCount) ?? 0
        self.boredom = try c.decodeIfPresent(Double.self, forKey: .boredom) ?? 0.0
        self.refractory = try c.decodeIfPresent(Double.self, forKey: .refractory) ?? 0.0
        self.streak = try c.decodeIfPresent(Int.self, forKey: .streak) ?? 0
        self.idleHours = try c.decodeIfPresent(Double.self, forKey: .idleHours) ?? 0.0
        self.uncertainty = try c.decodeIfPresent(Double.self, forKey: .uncertainty) ?? 0.5
        let ep = try c.decodeIfPresent(Double.self, forKey: .errPrev) ?? 0.85
        self.errPrev = ep
        self.errFast = try c.decodeIfPresent(Double.self, forKey: .errFast) ?? ep
        self.errSlow = try c.decodeIfPresent(Double.self, forKey: .errSlow) ?? ep
        self.lpEMA = try c.decodeIfPresent(Double.self, forKey: .lpEMA) ?? 0.0
        let rawVarErr = try c.decodeIfPresent(Double.self, forKey: .varErr) ?? 0.0
        self.varErr = rawVarErr.isFinite ? max(0.0, rawVarErr) : 0.0
        self.nObs = max(0, (try c.decodeIfPresent(Int.self, forKey: .nObs)) ?? 0)
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(desireID, forKey: .desireID)
        try c.encode(origin, forKey: .origin)
        try c.encode(status, forKey: .status)
        try c.encode(anchorEmb.count, forKey: .anchorDim)
        try c.encode(anchorEmb, forKey: .anchorEmb)
        try c.encode(wanting, forKey: .wanting)
        try c.encode(liking, forKey: .liking)
        try c.encode(zeigarnikTension, forKey: .zeigarnikTension)
        try c.encode(compressionProgressEMA, forKey: .compressionProgressEMA)
        try c.encode(bornTs, forKey: .bornTs)
        try c.encode(lastTouchTs, forKey: .lastTouchTs)
        try c.encode(unresolvedHours, forKey: .unresolvedHours)
        try c.encode(attempts, forKey: .attempts)
        try c.encode(deadEndCount, forKey: .deadEndCount)
        try c.encode(successCount, forKey: .successCount)
        try c.encode(idleHours, forKey: .idleHours)
        try c.encode(uncertainty, forKey: .uncertainty)
        // boredom, refractory, streak, err_prev, err_fast, err_slow, lp_ema live exclusively in root meta[desire_id].
    }
}

public struct ConativeBias: Codable, Equatable, Sendable {
    public var activeCount: Int
    public var obsessingCount: Int
    public var topDesireID: String
    public var topDesireOrigin: String
    public var topDesireStatus: String
    public var topWanting: Double
    public var topLiking: Double
    public var topZeigarnik: Double
    public var tasteAffinity: Double
    public var foragingPull: Double
    public var obsessionSurfacePull: Double
    public var tastePushbackBias: Double
    public var deliberateSilenceBias: Double
    public var goNogoScore: Double
    public var workspaceSlotWeights: [String: Double]
    public var routerChemModulation: [Double]
    public var spawnedDesireID: String
    public var transitionEvent: String

    enum CodingKeys: String, CodingKey {
        case activeCount = "active_count"
        case obsessingCount = "obsessing_count"
        case topDesireID = "top_desire_id"
        case topDesireOrigin = "top_desire_origin"
        case topDesireStatus = "top_desire_status"
        case topWanting = "top_wanting"
        case topLiking = "top_liking"
        case topZeigarnik = "top_zeigarnik"
        case tasteAffinity = "taste_affinity"
        case foragingPull = "foraging_pull"
        case obsessionSurfacePull = "obsession_surface_pull"
        case tastePushbackBias = "taste_pushback_bias"
        case deliberateSilenceBias = "deliberate_silence_bias"
        case goNogoScore = "go_nogo_score"
        case workspaceSlotWeights = "workspace_slot_weights"
        case routerChemModulation = "router_chem_modulation"
        case spawnedDesireID = "spawned_desire_id"
        case transitionEvent = "transition_event"
    }
}

public struct TastePrototype: Codable, Equatable, Sendable {
    public var embedding: [Double]
    public var weight: Double

    enum CodingKeys: String, CodingKey {
        case emb
        case w
    }

    enum LegacyCodingKeys: String, CodingKey {
        case embedding
        case weight
    }

    public init(embedding: [Double], weight: Double) {
        self.embedding = embedding
        self.weight = weight
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let lc = try decoder.container(keyedBy: LegacyCodingKeys.self)
        if let e = try c.decodeIfPresent([Double].self, forKey: .emb) {
            self.embedding = e
        } else if let e = try lc.decodeIfPresent([Double].self, forKey: .embedding) {
            self.embedding = e
        } else {
            throw DecodingError.keyNotFound(
                CodingKeys.emb,
                DecodingError.Context(codingPath: decoder.codingPath, debugDescription: "Missing emb/embedding")
            )
        }
        if let wt = try c.decodeIfPresent(Double.self, forKey: .w) {
            self.weight = wt
        } else {
            self.weight = (try lc.decodeIfPresent(Double.self, forKey: .weight)) ?? 0.5
        }
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(embedding, forKey: .emb)
        try c.encode(weight, forKey: .w)
    }
}

private struct LossyDecodable<T: Decodable>: Decodable {
    let value: T?

    init(from decoder: Decoder) throws {
        self.value = try? T(from: decoder)
    }
}

public struct TasteField: Codable, Equatable, Sendable {
    public static let defaultMaxPrototypes: Int = 8
    public var likes: [TastePrototype]
    public var aversions: [TastePrototype]

    enum CodingKeys: String, CodingKey {
        case likes
        case aversions
    }

    public init(likes: [TastePrototype] = [], aversions: [TastePrototype] = []) {
        self.likes = likes
        self.aversions = aversions
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.likes = (try? c.decode([LossyDecodable<TastePrototype>].self, forKey: .likes))?.compactMap { $0.value } ?? []
        self.aversions = (try? c.decode([LossyDecodable<TastePrototype>].self, forKey: .aversions))?.compactMap { $0.value } ?? []
    }

    static func unitVec(_ v: [Double]) -> [Double]? {
        guard !v.isEmpty, v.count <= 64 else { return nil }
        var n2 = 0.0
        for x in v {
            guard x.isFinite else { return nil }
            n2 += x * x
        }
        guard n2 > 1e-12 else { return nil }
        let inv = 1.0 / sqrt(n2)
        return v.map { $0 * inv }
    }

    static func cosSim(_ a: [Double], _ b: [Double]) -> Double? {
        guard a.count == b.count, !a.isEmpty else { return nil }
        var dot = 0.0
        var na = 0.0
        var nb = 0.0
        for i in 0..<a.count {
            dot += a[i] * b[i]
            na += a[i] * a[i]
            nb += b[i] * b[i]
        }
        let denom = sqrt(na * nb)
        guard denom > 1e-12 else { return nil }
        return max(-1.0, min(1.0, dot / denom))
    }

    private static func updateBucket(_ bucket: inout [TastePrototype], emb: [Double], strength: Double, maxPrototypes: Int) {
        guard let u = Self.unitVec(emb) else { return }
        let s = max(0.0, min(1.0, strength))
        guard s > 0.01 else { return }
        for idx in 0..<bucket.count {
            if let sim = Self.cosSim(bucket[idx].embedding, u), sim >= 0.78 {
                let alpha = 0.35 * s
                let blended = (0..<u.count).map { (1.0 - alpha) * bucket[idx].embedding[$0] + alpha * u[$0] }
                if let normB = Self.unitVec(blended) {
                    bucket[idx] = TastePrototype(embedding: normB, weight: max(0.0, min(1.0, max(bucket[idx].weight, s))))
                }
                return
            }
        }
        bucket.append(TastePrototype(embedding: u, weight: s))
        if bucket.count > maxPrototypes {
            bucket.sort { $0.weight > $1.weight }
            bucket = Array(bucket.prefix(maxPrototypes))
        }
    }

    public mutating func reinforceLike(_ emb: [Double], strength: Double) {
        Self.updateBucket(&likes, emb: emb, strength: strength, maxPrototypes: Self.defaultMaxPrototypes)
    }

    public mutating func reinforceAversion(_ emb: [Double], strength: Double) {
        Self.updateBucket(&aversions, emb: emb, strength: strength, maxPrototypes: Self.defaultMaxPrototypes)
    }

    public func affinity(_ emb: [Double]?) -> Double {
        guard let raw = emb, let u = Self.unitVec(raw) else { return 0.0 }
        var likeScore = 0.0
        for p in likes {
            if let sim = Self.cosSim(p.embedding, u), sim > 0.0 {
                likeScore = max(likeScore, sim * p.weight)
            }
        }
        var aversionScore = 0.0
        for p in aversions {
            if let sim = Self.cosSim(p.embedding, u), sim > 0.0 {
                aversionScore = max(aversionScore, sim * p.weight)
            }
        }
        return max(-1.0, min(1.0, likeScore - aversionScore))
    }
}

public struct DesireMetaOverlay: Codable, Equatable, Sendable {
    public var errPrev: Double?
    public var errFast: Double?
    public var errSlow: Double?
    public var lpEMA: Double?
    public var boredom: Double?
    public var refractory: Double?
    public var streak: Double?
    public var varErr: Double?
    public var nObs: Double?

    enum CodingKeys: String, CodingKey {
        case errPrev = "err_prev"
        case errFast = "err_fast"
        case errSlow = "err_slow"
        case lpEMA = "lp_ema"
        case boredom
        case refractory
        case streak
        case varErr = "var_err"
        case nObs = "n_obs"
    }

    public init(
        errPrev: Double? = nil,
        errFast: Double? = nil,
        errSlow: Double? = nil,
        lpEMA: Double? = nil,
        boredom: Double? = nil,
        refractory: Double? = nil,
        streak: Double? = nil,
        varErr: Double? = nil,
        nObs: Double? = nil
    ) {
        self.errPrev = errPrev
        self.errFast = errFast
        self.errSlow = errSlow
        self.lpEMA = lpEMA
        self.boredom = boredom
        self.refractory = refractory
        self.streak = streak
        self.varErr = varErr
        self.nObs = nObs
    }
}

public struct ConativeDesireState: Codable, Equatable, Sendable {
    public var desires: [DesireTrace]
    public var taste: TasteField
    public var vTaste: [Double]
    public var maxActive: Int
    public var schemaVersion: Int
    public var seq: Int
    public var remCycleIdx: Int
    public var lastUpdateTs: String
    public var lastAttendedID: String

    enum CodingKeys: String, CodingKey {
        case desires
        case taste
        case tasteLikes = "taste_likes"
        case tasteAversions = "taste_aversions"
        case vTaste = "v_taste"
        case maxActive = "max_active"
        case schemaVersion = "schema_version"
        case meta
        case seq
        case remCycleIdx = "rem_cycle_idx"
        case lastUpdateTs = "last_update_ts"
        case lastAttendedID = "last_attended_id"
    }

    public init(
        desires: [DesireTrace] = [],
        taste: TasteField = TasteField(),
        vTaste: [Double] = [],
        maxActive: Int = LivingMind.maxActiveDesires,
        schemaVersion: Int = 1,
        seq: Int = 0,
        remCycleIdx: Int = 0,
        lastUpdateTs: String = "",
        lastAttendedID: String = ""
    ) {
        self.desires = desires
        self.taste = taste
        self.vTaste = vTaste
        self.maxActive = max(2, min(16, maxActive))
        self.schemaVersion = max(1, schemaVersion)
        self.seq = seq
        self.remCycleIdx = max(0, remCycleIdx)
        self.lastUpdateTs = lastUpdateTs
        self.lastAttendedID = lastAttendedID
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        var parsedDesires = (try? c.decode([LossyDecodable<DesireTrace>].self, forKey: .desires))?.compactMap { $0.value } ?? []
        if let metaMap = try? c.decode([String: LossyDecodable<DesireMetaOverlay>].self, forKey: .meta) {
            for idx in 0..<parsedDesires.count {
                if let ov = metaMap[parsedDesires[idx].desireID]?.value {
                    if let v = ov.errPrev, v.isFinite { parsedDesires[idx].errPrev = max(0.0, min(1.0, v)) }
                    if let v = ov.errFast, v.isFinite { parsedDesires[idx].errFast = max(0.0, min(1.0, v)) }
                    if let v = ov.errSlow, v.isFinite { parsedDesires[idx].errSlow = max(0.0, min(1.0, v)) }
                    if let v = ov.lpEMA, v.isFinite { parsedDesires[idx].lpEMA = max(-1.0, min(1.0, v)) }
                    if let v = ov.boredom, v.isFinite { parsedDesires[idx].boredom = max(0.0, min(1.0, v)) }
                    if let v = ov.refractory, v.isFinite { parsedDesires[idx].refractory = max(0.0, min(1.0, v)) }
                    if let v = ov.streak, v.isFinite { parsedDesires[idx].streak = max(0, Int(v.rounded())) }
                    if let v = ov.varErr, v.isFinite { parsedDesires[idx].varErr = max(0.0, v) }
                    if let v = ov.nObs, v.isFinite { parsedDesires[idx].nObs = max(0, Int(v.rounded())) }
                }
            }
        }
        self.desires = parsedDesires

        let hasTasteLikesKey = c.contains(.tasteLikes)
        let hasTasteAversionsKey = c.contains(.tasteAversions)
        let desktopLikes = (try? c.decode([LossyDecodable<TastePrototype>].self, forKey: .tasteLikes))?.compactMap { $0.value }
        let desktopAversions = (try? c.decode([LossyDecodable<TastePrototype>].self, forKey: .tasteAversions))?.compactMap { $0.value }
        if desktopLikes != nil || desktopAversions != nil {
            self.taste = TasteField(likes: desktopLikes ?? [], aversions: desktopAversions ?? [])
        } else if hasTasteLikesKey || hasTasteAversionsKey {
            self.taste = TasteField(likes: [], aversions: [])
        } else {
            self.taste = (try? c.decode(TasteField.self, forKey: .taste)) ?? TasteField()
        }
        self.vTaste = (try? c.decode([Double].self, forKey: .vTaste)) ?? []
        let rawMaxActive = (try? c.decode(Int.self, forKey: .maxActive)) ?? LivingMind.maxActiveDesires
        self.maxActive = max(2, min(16, rawMaxActive))
        self.schemaVersion = max(1, (try? c.decode(Int.self, forKey: .schemaVersion)) ?? 1)
        self.seq = max(0, (try? c.decode(Int.self, forKey: .seq)) ?? 0)
        self.remCycleIdx = max(0, (try? c.decode(Int.self, forKey: .remCycleIdx)) ?? 0)
        self.lastUpdateTs = (try? c.decode(String.self, forKey: .lastUpdateTs)) ?? ""
        self.lastAttendedID = (try? c.decode(String.self, forKey: .lastAttendedID)) ?? ""
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(desires, forKey: .desires)
        try c.encode(taste.likes, forKey: .tasteLikes)
        try c.encode(taste.aversions, forKey: .tasteAversions)
        try c.encode(vTaste, forKey: .vTaste)
        try c.encode(maxActive, forKey: .maxActive)
        try c.encode(schemaVersion, forKey: .schemaVersion)
        var metaMap: [String: DesireMetaOverlay] = [:]
        for d in desires {
            metaMap[d.desireID] = DesireMetaOverlay(
                errPrev: d.errPrev,
                errFast: d.errFast,
                errSlow: d.errSlow,
                lpEMA: d.lpEMA,
                boredom: d.boredom,
                refractory: d.refractory,
                streak: Double(max(0, d.streak)),
                varErr: d.varErr.isFinite ? max(0.0, d.varErr) : 0.0,
                nObs: Double(max(0, d.nObs))
            )
        }
        if !metaMap.isEmpty {
            try c.encode(metaMap, forKey: .meta)
        }
        try c.encode(seq, forKey: .seq)
        try c.encode(remCycleIdx, forKey: .remCycleIdx)
        try c.encode(lastUpdateTs, forKey: .lastUpdateTs)
    }
}

public struct ConativeDesireEngine: Sendable {
    public static let defaultMaxActive: Int = LivingMind.maxActiveDesires
    public static let defaultZeigarnikTauH: Double = 10.0
    public static let defaultPruneIdleHours: Double = 24.0

    public var state: ConativeDesireState
    public let maxActive: Int
    public let zeigarnikTauH: Double
    public let pruneIdleHours: Double

    public init(
        state: ConativeDesireState = ConativeDesireState(),
        maxActive: Int = defaultMaxActive,
        zeigarnikTauH: Double = defaultZeigarnikTauH,
        pruneIdleHours: Double = defaultPruneIdleHours
    ) {
        self.state = state
        self.maxActive = max(2, min(16, maxActive))
        self.zeigarnikTauH = max(0.5, zeigarnikTauH)
        self.pruneIdleHours = max(4.0, pruneIdleHours)
    }

    private static func clamp(_ v: Double, _ lo: Double, _ hi: Double) -> Double {
        guard v.isFinite else { return lo }
        return max(lo, min(hi, v))
    }

    private static func clamp01(_ v: Double) -> Double { clamp(v, 0.0, 1.0) }

    public struct SaveResult: Equatable, Sendable {
        public let saved: Bool
        public let compacted: Bool
        public let droppedCount: Int
        public let byteCount: Int
        public let reason: String

        public init(
            saved: Bool,
            compacted: Bool,
            droppedCount: Int,
            byteCount: Int,
            reason: String
        ) {
            self.saved = saved
            self.compacted = compacted
            self.droppedCount = droppedCount
            self.byteCount = byteCount
            self.reason = reason
        }
    }

    public static func load(from payload: [String: Any]) -> ConativeDesireEngine {
        guard let rawObj = payload[LivingMind.conatusVaultKey] else {
            return ConativeDesireEngine()
        }
        let decoder = JSONDecoder()
        if let dict = rawObj as? [String: Any],
           let data = try? JSONSerialization.data(withJSONObject: dict),
           let decoded = try? decoder.decode(ConativeDesireState.self, from: data) {
            return ConativeDesireEngine(state: decoded)
        }
        if let arr = rawObj as? [[String: Any]],
           let data = try? JSONSerialization.data(withJSONObject: arr),
           let traces = try? decoder.decode([LossyDecodable<DesireTrace>].self, from: data) {
            let valid = traces.compactMap { $0.value }
            return ConativeDesireEngine(state: ConativeDesireState(desires: Array(valid.prefix(defaultMaxActive * 4))))
        }
        return ConativeDesireEngine()
    }

    @discardableResult
    public static func save(_ state: ConativeDesireState, into payload: inout [String: Any]) -> SaveResult {
        var bounded = state
        let initialCount = bounded.desires.count
        var droppedCount = 0
        var compacted = false
        let capActive = defaultMaxActive
        let capStored = capActive * 4
        if bounded.desires.count > capStored {
            let active = bounded.desires.filter { $0.status == "active" || $0.status == "obsessing" }
            let others = bounded.desires
                .filter { $0.status != "active" && $0.status != "obsessing" }
                .sorted { $0.lastTouchTs > $1.lastTouchTs }
            bounded.desires = Array(active.prefix(capActive)) + Array(others.prefix(max(0, capStored - min(active.count, capActive))))
            let capDropped = max(0, initialCount - bounded.desires.count)
            if capDropped > 0 {
                droppedCount += capDropped
                compacted = true
            }
        }
        let encoder = JSONEncoder()
        while true {
            guard let data = try? encoder.encode(bounded) else {
                NSLog("%@", "[LivingMind] conatus_save_failed reason=encode_error dropped=\(droppedCount)")
                return SaveResult(saved: false, compacted: compacted, droppedCount: droppedCount, byteCount: 0, reason: "encode_error")
            }
            if data.count <= LivingMind.maxConatusJSONBytes {
                guard let obj = try? JSONSerialization.jsonObject(with: data) else {
                    NSLog("%@", "[LivingMind] conatus_save_failed reason=json_object_error bytes=\(data.count) dropped=\(droppedCount)")
                    return SaveResult(saved: false, compacted: compacted, droppedCount: droppedCount, byteCount: data.count, reason: "json_object_error")
                }
                payload[LivingMind.conatusVaultKey] = obj
                if compacted {
                    NSLog("%@", "[LivingMind] conatus_save_compacted bytes=\(data.count) dropped=\(droppedCount) remaining=\(bounded.desires.count)")
                }
                return SaveResult(
                    saved: true,
                    compacted: compacted,
                    droppedCount: droppedCount,
                    byteCount: data.count,
                    reason: compacted ? "compacted" : "ok"
                )
            }
            if let dropIdx = bounded.desires.firstIndex(where: { $0.status != "active" && $0.status != "obsessing" }) {
                bounded.desires.remove(at: dropIdx)
                droppedCount += 1
                compacted = true
            } else if bounded.desires.count > 1 {
                bounded.desires.removeFirst()
                droppedCount += 1
                compacted = true
            } else {
                NSLog("%@", "[LivingMind] conatus_save_oversize_unrecoverable bytes=\(data.count) limit=\(LivingMind.maxConatusJSONBytes) dropped=\(droppedCount) remaining=\(bounded.desires.count)")
                return SaveResult(
                    saved: false,
                    compacted: true,
                    droppedCount: droppedCount,
                    byteCount: data.count,
                    reason: "oversize_unrecoverable"
                )
            }
        }
    }

    public func activeDesires() -> [DesireTrace] {
        state.desires.filter { $0.status == "active" || $0.status == "obsessing" }
    }

    public func peekBias() -> ConativeBias {
        let active = activeDesires()
        let obsessing = active.filter { $0.status == "obsessing" }
        let top = active.max {
            let sa = (0.60 * $0.wanting + 0.40 * $0.zeigarnikTension) * (1.0 - 0.60 * $0.boredom) * (1.0 - 0.65 * $0.refractory)
            let sb = (0.60 * $1.wanting + 0.40 * $1.zeigarnikTension) * (1.0 - 0.60 * $1.boredom) * (1.0 - 0.65 * $1.refractory)
            return sa < sb
        }
        let topW = top?.wanting ?? 0.0
        let topL = top?.liking ?? 0.0
        let topZ = top?.zeigarnikTension ?? 0.0
        let foraging = Self.clamp01(0.55 * topW + 0.35 * topZ)
        let obsPull = Self.clamp01((top?.status == "obsessing") ? (0.60 * topW + 0.40 * topZ) : (0.35 * topW * topZ))
        return ConativeBias(
            activeCount: active.count,
            obsessingCount: obsessing.count,
            topDesireID: top?.desireID ?? "",
            topDesireOrigin: top?.origin ?? "",
            topDesireStatus: top?.status ?? "",
            topWanting: topW,
            topLiking: topL,
            topZeigarnik: topZ,
            tasteAffinity: 0.0,
            foragingPull: foraging,
            obsessionSurfacePull: obsPull,
            tastePushbackBias: 0.0,
            deliberateSilenceBias: 0.0,
            goNogoScore: Self.clamp(0.55 * foraging + 0.45 * obsPull, -1.0, 1.0),
            workspaceSlotWeights: [
                "direct_memory": Self.clamp(1.0 - 0.20 * obsPull, 0.5, 1.8),
                "indirect_analogy": Self.clamp(1.0 + 0.65 * foraging, 0.5, 2.0),
                "unresolved_tension": Self.clamp(1.0 + 0.90 * obsPull + 0.35 * topZ, 0.5, 2.4),
                "subtext_cue": 1.0,
            ],
            routerChemModulation: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            spawnedDesireID: "",
            transitionEvent: ""
        )
    }

    private mutating func nextID() -> String {
        state.seq += 1
        return String(format: "desire_%04d", state.seq)
    }

    public static func synthSignedS47Anchor(
        surprise: Double,
        dissonance: Double,
        uncertainty: Double,
        entropyDrop: Double,
        novelty: Double,
        effectiveDA: Double,
        effectiveNE: Double,
        serotonin5ht: Double,
        latentZ48: [Double]? = nil
    ) -> [Double] {
        let dim = LivingMind.latentAnchorDim
        if let z48 = latentZ48, z48.count == dim, let zUnit = TasteField.unitVec(z48) {
            return zUnit
        }
        let s: [Double] = [
            clamp01(surprise) - 0.5,
            clamp01(dissonance) - 0.5,
            clamp01(uncertainty) - 0.5,
            clamp01(entropyDrop) - 0.5,
            clamp01(novelty) - 0.5,
            clamp01(effectiveDA) - 0.5,
            clamp01(effectiveNE) - 0.5,
            clamp01(serotonin5ht) - 0.5,
        ]
        var out = [Double](repeating: 0.0, count: dim)
        let twoPi = 2.0 * Double.pi
        var sum = 0.0
        for k in 0..<dim {
            let a = k % 8
            let b = (k * 3 + 1) % 8
            let c = (k * 5 + 3) % 8
            let d = (k * 7 + 2) % 8
            let band = k / 8
            let w1 = 1.27 + 0.41 * Double(band)
            let w2 = 1.03 + 0.37 * Double((k * 7) % 6)
            let w3 = 0.89 + 0.31 * Double((k * 5) % 6)
            let w4 = 0.71 + 0.29 * Double((k * 3) % 6)
            let bias = 0.41 * Double(k) + 0.17 * Double((k * k) % 13)
            let phase = twoPi * (w1 * s[a] + w2 * s[b] - w3 * s[c] + w4 * s[d]) + bias
            let val = (k & 1) == 0 ? sin(phase) : cos(phase)
            out[k] = val
            sum += val
        }
        let mean = sum / Double(dim)
        for k in 0..<dim {
            out[k] -= mean
        }
        if let u = TasteField.unitVec(out) {
            return u
        }
        var fallback = [Double](repeating: 0.0, count: dim)
        let inv = 1.0 / sqrt(2.0)
        fallback[0] = inv
        fallback[1] = -inv
        return fallback
    }

    private func synthLatentAnchor(field: LivingMind.NeuromodField, surprise: Double, dissonance: Double, uncertainty: Double, entropyDrop: Double, novelty: Double, latentZ48: [Double]? = nil) -> [Double] {
        Self.synthSignedS47Anchor(
            surprise: surprise,
            dissonance: dissonance,
            uncertainty: uncertainty,
            entropyDrop: entropyDrop,
            novelty: novelty,
            effectiveDA: field.effectiveDA,
            effectiveNE: field.effectiveNE,
            serotonin5ht: field.serotonin5ht,
            latentZ48: latentZ48
        )
    }

    private mutating func remCollisionAnchor(cycleIdx: Int? = nil) -> [Double]? {
        let active = activeDesires()
        if active.count >= 2 {
            let units = active.map { TasteField.unitVec($0.anchorEmb) }
            var pairs: [(dist: Double, i: Int, j: Int, ua: [Double], ub: [Double])] = []
            for i in 0..<active.count {
                guard let ui = units[i] else { continue }
                for j in (i + 1)..<active.count {
                    guard let uj = units[j], ui.count == uj.count else { continue }
                    if let sim = TasteField.cosSim(ui, uj) {
                        pairs.append((dist: 1.0 - sim, i: i, j: j, ua: ui, ub: uj))
                    }
                }
            }
            if !pairs.isEmpty {
                pairs.sort {
                    if $0.dist != $1.dist { return $0.dist > $1.dist }
                    if $0.i != $1.i { return $0.i < $1.i }
                    return $0.j < $1.j
                }
                let topPairs = Array(pairs.prefix(12))
                let rawIdx: Int
                if let explicit = cycleIdx {
                    rawIdx = explicit
                } else {
                    rawIdx = state.remCycleIdx
                    state.remCycleIdx += 1
                }
                let sel = ((rawIdx % topPairs.count) + topPairs.count) % topPairs.count
                let chosen = topPairs[sel]
                let d = chosen.ua.count
                var blend = [Double](repeating: 0.0, count: d)
                for k in 0..<d {
                    let prev = (k - 1 + d) % d
                    blend[k] = 0.55 * chosen.ua[k] + 0.45 * chosen.ub[k] + 0.15 * (chosen.ua[prev] - chosen.ub[prev])
                }
                if let u = TasteField.unitVec(blend) { return u }
            }
        }
        if let likeProto = state.taste.likes.first?.embedding {
            return TasteField.unitVec(likeProto)
        }
        return nil
    }

    private func matchExistingIndex(_ emb: [Double], threshold: Double = 0.68, includeDormant: Bool = false) -> Int? {
        var bestIdx: Int?
        var bestSim = -1.0
        for i in 0..<state.desires.count {
            let d = state.desires[i]
            let eligible = includeDormant
                ? (d.status == "active" || d.status == "obsessing" || d.status == "hibernated" || d.status == "frustrated")
                : (d.status == "active" || d.status == "obsessing")
            guard eligible else { continue }
            if let sim = TasteField.cosSim(d.anchorEmb, emb), sim >= threshold, sim > bestSim {
                bestSim = sim
                bestIdx = i
            }
        }
        return bestIdx
    }

    private mutating func pruneOld(now: Date) -> Int {
        var pruned = 0
        for i in 0..<state.desires.count {
            let lastDt = MemoryStore.parseTimestamp(state.desires[i].lastTouchTs) ?? now
            let ageH = max(0.0, now.timeIntervalSince(lastDt) / 3600.0)
            let st = state.desires[i].status
            if (st == "satisfied" || st == "frustrated") && ageH >= pruneIdleHours {
                state.desires[i].status = "pruned"
                pruned += 1
            } else if st == "active" && state.desires[i].wanting < 0.08 && ageH >= pruneIdleHours {
                state.desires[i].status = "pruned"
                pruned += 1
            }
        }
        let activeIndices = state.desires.indices.filter {
            state.desires[$0].status == "active" || state.desires[$0].status == "obsessing"
        }
        if activeIndices.count > maxActive {
            let sorted = activeIndices.sorted {
                let a = state.desires[$0]
                let b = state.desires[$1]
                return (a.wanting + 0.4 * a.zeigarnikTension) > (b.wanting + 0.4 * b.zeigarnikTension)
            }
            for idx in sorted.dropFirst(maxActive) {
                state.desires[idx].status = "hibernated"
                pruned += 1
            }
        }
        let capStored = maxActive * 4
        if state.desires.count > capStored {
            let kept = state.desires.filter { $0.status == "active" || $0.status == "obsessing" }
            let others = state.desires
                .filter { $0.status != "active" && $0.status != "obsessing" }
                .sorted { $0.lastTouchTs > $1.lastTouchTs }
            state.desires = kept + Array(others.prefix(max(0, capStored - kept.count)))
        }
        return pruned
    }

    private mutating func stepEFEOrsteinUhlenbeck(index i: Int, dtH: Double, effDA: Double, ado: Double, wasMatched: Bool) {
        if !wasMatched {
            state.desires[i].idleHours = max(0.0, state.desires[i].idleHours + dtH)
            state.desires[i].compressionProgressEMA = Self.clamp(
                state.desires[i].compressionProgressEMA * exp(-dtH / 8.0),
                -1.0,
                1.0
            )
        }
        let unc = Self.clamp01(state.desires[i].uncertainty)
        let zDiff = (unc - 0.55) / 0.30
        let tract = exp(-(zDiff * zDiff))
        let idleH = state.desires[i].idleHours
        let efeDrive = 0.42 * max(0.0, state.desires[i].compressionProgressEMA)
            + 0.30 * tract * exp(-idleH / 18.0)
            + 0.12 * max(0.0, effDA - 0.40) * exp(-idleH / 12.0)
        let acceptance = 0.09 * Double(max(0, state.desires[i].deadEndCount - 1))
            + 0.03 * max(0.0, idleH - 12.0)
        let fatigue = 0.30 * max(0.0, ado - 0.60)
        let wEq = Self.clamp(efeDrive - acceptance - fatigue, 0.05, 0.92)
        let rate = 1.0 - exp(-dtH / 5.5)
        let wNext = Self.clamp01(state.desires[i].wanting + rate * (wEq - state.desires[i].wanting))
        let zEq = Self.clamp(0.10 + 0.65 * wEq * exp(-idleH / 24.0), 0.0, 0.95)
        let zNext = Self.clamp01(state.desires[i].zeigarnikTension + rate * (zEq - state.desires[i].zeigarnikTension))
        state.desires[i].wanting = wNext.isFinite ? wNext : 0.05
        state.desires[i].zeigarnikTension = zNext.isFinite ? zNext : 0.10
        if state.desires[i].deadEndCount >= 4 && state.desires[i].compressionProgressEMA < 0.03 {
            state.desires[i].status = "hibernated"
        } else if idleH >= 36.0 && state.desires[i].wanting < 0.22 {
            state.desires[i].status = "hibernated"
        } else if state.desires[i].wanting >= 0.72 && state.desires[i].zeigarnikTension >= 0.55 && state.desires[i].compressionProgressEMA >= 0.12 {
            state.desires[i].status = "obsessing"
        } else if state.desires[i].status != "hibernated" {
            state.desires[i].status = "active"
        }
    }

    @discardableResult
    public mutating func updateMetaOnResponse(
        keyVec: [Double]?,
        errNew: Double,
        authGain: Double,
        curISO: String
    ) -> Double {
        guard let ku = keyVec.flatMap({ TasteField.unitVec($0) }) else { return 0.0 }
        var targetIdx: Int?
        var bestSim = -1.0
        for i in 0..<state.desires.count {
            let st = state.desires[i].status
            guard st == "active" || st == "obsessing" else { continue }
            if let sim = TasteField.cosSim(state.desires[i].anchorEmb, ku), sim > bestSim {
                bestSim = sim
                targetIdx = i
            }
        }
        guard let idx = targetIdx, bestSim >= 0.25 else {
            return 0.0
        }
        let errPrev = Self.clamp01(state.desires[idx].errPrev)
        let errFast0 = state.desires[idx].errFast.isFinite ? Self.clamp01(state.desires[idx].errFast) : errPrev
        let errSlow0 = state.desires[idx].errSlow.isFinite ? Self.clamp01(state.desires[idx].errSlow) : errPrev
        let errCur = Self.clamp01(errNew)
        let errFast = 0.65 * errFast0 + 0.35 * errCur
        let errSlow = 0.92 * errSlow0 + 0.08 * errCur
        let lpSigned = errSlow - errFast
        let prevLPEMA = state.desires[idx].lpEMA.isFinite ? state.desires[idx].lpEMA : 0.0
        let lpEMA = Self.clamp(0.60 * prevLPEMA + 0.40 * lpSigned, -1.0, 1.0)
        var boredom = Self.clamp01(state.desires[idx].boredom)
        if lpEMA < 0.02 {
            boredom = Self.clamp01(boredom + 0.05)
        } else {
            boredom = Self.clamp01(boredom - 0.05)
        }
        var streak = state.desires[idx].streak + 1
        var refr = max(0.0, state.desires[idx].refractory - 0.04)
        if streak >= 8 {
            refr = min(0.95, refr + 0.28)
            streak = 0
        }
        state.desires[idx].errPrev = (errCur * 10_000.0).rounded() / 10_000.0
        state.desires[idx].errFast = (errFast * 10_000.0).rounded() / 10_000.0
        state.desires[idx].errSlow = (errSlow * 10_000.0).rounded() / 10_000.0
        state.desires[idx].lpEMA = (lpEMA * 10_000.0).rounded() / 10_000.0
        state.desires[idx].boredom = (boredom * 10_000.0).rounded() / 10_000.0
        state.desires[idx].refractory = (refr * 10_000.0).rounded() / 10_000.0
        state.desires[idx].streak = streak
        state.desires[idx].compressionProgressEMA = (
            Self.clamp(0.65 * state.desires[idx].compressionProgressEMA + 0.35 * lpSigned, -1.0, 1.0) * 10_000.0
        ).rounded() / 10_000.0
        state.desires[idx].lastTouchTs = curISO
        let gain = Self.clamp01(authGain)
        if gain > 0.05 {
            state.desires[idx].liking = (
                Self.clamp(state.desires[idx].liking + 0.45 * lpSigned * gain, -1.0, 1.0) * 10_000.0
            ).rounded() / 10_000.0
            if lpSigned > 0.0 {
                state.taste.reinforceLike(ku, strength: min(1.0, 0.25 + 0.75 * lpSigned * gain))
            }
        }
        return (lpSigned * 10_000.0).rounded() / 10_000.0
    }

    public mutating func consolidateDuringSleep(now: Date = Date(), cycleIdx: Int? = nil) -> (prunedCount: Int, remSpawnedID: String, activeCount: Int) {
        let stamp = LivingMind.formatUTCISO8601(now)
        var pruned = 0
        for i in 0..<state.desires.count {
            state.desires[i].refractory *= 0.25
            state.desires[i].streak = 0
            let isOpen = state.desires[i].status == "active" || state.desires[i].status == "obsessing"
            if isOpen && state.desires[i].boredom >= 0.75 {
                state.desires[i].status = "pruned"
                pruned += 1
            }
        }
        var spawnedID = ""
        if let coll = remCollisionAnchor(cycleIdx: cycleIdx) {
            var bestDupIdx: Int?
            var maxSim = -1.0
            for i in 0..<state.desires.count {
                let st = state.desires[i].status
                guard st == "active" || st == "obsessing" else { continue }
                if let sim = TasteField.cosSim(state.desires[i].anchorEmb, coll), sim > maxSim {
                    maxSim = sim
                    bestDupIdx = i
                }
            }
            if let dupIdx = bestDupIdx, maxSim >= 0.85 {
                state.desires[dupIdx].zeigarnikTension = Self.clamp01(state.desires[dupIdx].zeigarnikTension + 0.05)
            } else {
                let sid = nextID()
                state.desires.append(DesireTrace(
                    desireID: sid,
                    origin: "rem_collision",
                    status: "active",
                    anchorEmb: coll,
                    wanting: 0.48,
                    liking: 0.18,
                    zeigarnikTension: 0.34,
                    bornTs: stamp,
                    lastTouchTs: stamp
                ))
                spawnedID = sid
            }
        }
        pruned += pruneOld(now: now)
        state.lastUpdateTs = stamp
        return (pruned, spawnedID, activeDesires().count)
    }

    public mutating func step(
        field: LivingMind.NeuromodField,
        eventKind: String,
        surprise: Double,
        dissonance: Double,
        epistemicUncertainty: Double,
        latentEntropyDrop: Double,
        novelty: Double,
        valence: Double,
        currentEmbedding: [Double]?,
        idleSeconds: Double = 0.0,
        silenceStreak: Int = 0,
        now: Date = Date(),
        latentZ48: [Double]? = nil
    ) -> ConativeBias {
        let curIso = LivingMind.formatUTCISO8601(now)
        let dtH: Double
        if let prev = MemoryStore.parseTimestamp(state.lastUpdateTs) {
            let rawDt = now.timeIntervalSince(prev) / 3600.0
            dtH = rawDt.isFinite ? max(0.0, rawDt) : 0.0
        } else {
            dtH = 0.0
        }
        state.lastUpdateTs = curIso

        let effDA = field.effectiveDA
        let ach = Self.clamp01(field.ach)
        let ado = Self.clamp01(field.ado)
        let isQuiet = eventKind == "idle_heartbeat" || eventKind == "silence" || eventKind == "dream"
        let quietNorm = Self.clamp01(max(idleSeconds / 180.0, Double(silenceStreak) / 4.0))

        let curEmb = currentEmbedding.flatMap { TasteField.unitVec($0) }
        var spawnedID = ""
        var transitionEvent = ""

        // 1. Match incoming turn (including hibernated/frustrated traces for wake or stall hibernation).
        var matchedIdx: Int?
        if let emb = curEmb, eventKind != "silence" {
            matchedIdx = matchExistingIndex(emb, threshold: 0.68, includeDormant: true)
        }

        // 2. Advance EFE-damped OU Conatus equilibrium for unmatched active/obsessing/hibernated traces.
        if dtH > 0.0 {
            for i in 0..<state.desires.count {
                let st = state.desires[i].status
                guard st == "active" || st == "obsessing" || st == "hibernated" else { continue }
                state.desires[i].refractory = max(0.0, state.desires[i].refractory - 0.04)
                state.desires[i].unresolvedHours = max(0.0, state.desires[i].unresolvedHours + dtH)
                if matchedIdx == i { continue }
                stepEFEOrsteinUhlenbeck(index: i, dtH: dtH, effDA: effDA, ado: ado, wasMatched: false)
            }
        } else {
            for i in 0..<state.desires.count {
                let st = state.desires[i].status
                guard st == "active" || st == "obsessing" || st == "hibernated" else { continue }
                state.desires[i].refractory = max(0.0, state.desires[i].refractory - 0.04)
            }
        }

        if let idx = matchedIdx {
            state.desires[idx].attempts += 1
            state.desires[idx].lastTouchTs = curIso
            state.desires[idx].idleHours = 0.0
            state.desires[idx].uncertainty = Self.clamp01(epistemicUncertainty)
            let dID = state.desires[idx].desireID
            if state.lastAttendedID == dID {
                state.desires[idx].streak += 1
            } else {
                state.lastAttendedID = dID
                state.desires[idx].streak = 1
            }
            if state.desires[idx].streak >= 8 {
                state.desires[idx].refractory = min(0.95, state.desires[idx].refractory + 0.28)
                state.desires[idx].streak = 0
            }

            let resolved = latentEntropyDrop >= 0.35 && dissonance < 0.30 && epistemicUncertainty < 0.55
            let stalled = latentEntropyDrop < 0.10 && (dissonance >= 0.25 || epistemicUncertainty >= 0.45)
            let compProg = Self.clamp(
                0.85 * latentEntropyDrop + 0.35 * surprise * (1.0 - dissonance) - (stalled ? 0.45 : 0.0),
                -1.0,
                1.0
            )
            state.desires[idx].compressionProgressEMA = Self.clamp(0.65 * state.desires[idx].compressionProgressEMA + 0.35 * compProg, -1.0, 1.0)
            if state.desires[idx].status == "hibernated" && (latentEntropyDrop > 0.05 || compProg > 0.05) {
                state.desires[idx].status = "active"
                state.desires[idx].deadEndCount = max(0, state.desires[idx].deadEndCount - 1)
            }

            if resolved {
                state.desires[idx].successCount += 1
                state.desires[idx].deadEndCount = max(0, state.desires[idx].deadEndCount - 1)
                state.desires[idx].liking = Self.clamp(state.desires[idx].liking + 0.42 + 0.22 * latentEntropyDrop, -1.0, 1.0)
                state.desires[idx].wanting = Self.clamp01(state.desires[idx].wanting * 0.22)
                state.desires[idx].zeigarnikTension = Self.clamp01(state.desires[idx].zeigarnikTension * 0.18)
                state.desires[idx].boredom *= 0.80
                state.desires[idx].status = "satisfied"
                state.taste.reinforceLike(state.desires[idx].anchorEmb, strength: max(0.35, abs(state.desires[idx].liking)))
                transitionEvent = "satisfied"
            } else if stalled {
                state.desires[idx].deadEndCount += 1
                state.desires[idx].liking = Self.clamp(state.desires[idx].liking - 0.30, -1.0, 1.0)
                state.desires[idx].boredom = min(1.0, state.desires[idx].boredom + 0.08)
                if state.desires[idx].deadEndCount <= 2 {
                    state.desires[idx].wanting = Self.clamp01(state.desires[idx].wanting + 0.12 + 0.08 * effDA)
                    state.desires[idx].zeigarnikTension = Self.clamp01(state.desires[idx].zeigarnikTension + 0.10)
                    if state.desires[idx].wanting >= 0.72 && state.desires[idx].zeigarnikTension >= 0.55 && state.desires[idx].compressionProgressEMA >= 0.12 {
                        state.desires[idx].status = "obsessing"
                    }
                    transitionEvent = "frustrating_pull"
                } else if state.desires[idx].deadEndCount == 3 {
                    state.desires[idx].wanting = Self.clamp01(max(0.18, state.desires[idx].wanting * 0.72))
                    state.desires[idx].status = "frustrated"
                    state.taste.reinforceAversion(state.desires[idx].anchorEmb, strength: max(0.45, abs(state.desires[idx].liking)))
                    transitionEvent = "frustrated"
                } else {
                    state.taste.reinforceAversion(state.desires[idx].anchorEmb, strength: max(0.45, abs(state.desires[idx].liking)))
                    if state.desires[idx].compressionProgressEMA < 0.03 {
                        state.desires[idx].status = "hibernated"
                        if dtH > 0.0 {
                            stepEFEOrsteinUhlenbeck(index: idx, dtH: dtH, effDA: effDA, ado: ado, wasMatched: true)
                        } else {
                            state.desires[idx].wanting = Self.clamp01(min(state.desires[idx].wanting, 0.18))
                        }
                        transitionEvent = "hibernated"
                    } else {
                        state.desires[idx].wanting = Self.clamp01(max(0.18, state.desires[idx].wanting * 0.72))
                        state.desires[idx].status = "frustrated"
                        transitionEvent = "frustrated"
                    }
                }
            } else {
                let deltaLike = 0.20 * compProg + 0.10 * valence
                state.desires[idx].liking = Self.clamp(state.desires[idx].liking + deltaLike, -1.0, 1.0)
                if state.desires[idx].status == "frustrated" && compProg > 0.05 {
                    state.desires[idx].status = "active"
                }
                if (state.desires[idx].status == "active" || state.desires[idx].status == "obsessing") && dtH > 0.0 {
                    stepEFEOrsteinUhlenbeck(index: idx, dtH: dtH, effDA: effDA, ado: ado, wasMatched: true)
                } else {
                    state.desires[idx].wanting = Self.clamp01(state.desires[idx].wanting + 0.06 * surprise)
                }
                transitionEvent = "reinforced"
            }
        }

        // 3. Organic desire birth (zero hardcoded topic lists).
        var birthOrigin = ""
        var birthAnchor: [Double]?
        if eventKind == "dream" || (isQuiet && quietNorm >= 0.65 && dissonance < 0.45) {
            if let coll = remCollisionAnchor() {
                birthOrigin = "rem_collision"
                birthAnchor = coll
            } else if eventKind == "dream" {
                birthOrigin = "rem_collision"
                birthAnchor = curEmb ?? synthLatentAnchor(field: field, surprise: surprise, dissonance: dissonance, uncertainty: epistemicUncertainty, entropyDrop: latentEntropyDrop, novelty: novelty, latentZ48: latentZ48)
            }
        } else if matchedIdx == nil && eventKind != "silence" {
            if dissonance >= 0.45 {
                birthOrigin = "dissonance"
                birthAnchor = curEmb ?? synthLatentAnchor(field: field, surprise: surprise, dissonance: dissonance, uncertainty: epistemicUncertainty, entropyDrop: latentEntropyDrop, novelty: novelty, latentZ48: latentZ48)
            } else if epistemicUncertainty >= 0.55 && latentEntropyDrop < 0.25 {
                birthOrigin = "epistemic_gap"
                birthAnchor = curEmb ?? synthLatentAnchor(field: field, surprise: surprise, dissonance: dissonance, uncertainty: epistemicUncertainty, entropyDrop: latentEntropyDrop, novelty: novelty, latentZ48: latentZ48)
            }
        }

        if !birthOrigin.isEmpty, let anchor = birthAnchor, matchExistingIndex(anchor, threshold: 0.82) == nil {
            let zDiff = (Self.clamp01(epistemicUncertainty) - 0.55) / 0.30
            let tractBirth = exp(-(zDiff * zDiff))
            let initWant = Self.clamp01(0.28 + 0.28 * tractBirth + 0.22 * dissonance + 0.12 * effDA + (birthOrigin == "rem_collision" ? 0.10 : 0.0))
            let initLike = Self.clamp(0.18 * surprise - 0.16 * dissonance + 0.25 * valence, -1.0, 1.0)
            let initZ = Self.clamp01(0.25 + 0.30 * max(dissonance, epistemicUncertainty))
            let dID = nextID()
            state.desires.append(DesireTrace(
                desireID: dID,
                origin: birthOrigin,
                status: "active",
                anchorEmb: anchor,
                wanting: initWant,
                liking: initLike,
                zeigarnikTension: initZ,
                compressionProgressEMA: birthOrigin == "rem_collision" ? 0.05 : 0.0,
                bornTs: curIso,
                lastTouchTs: curIso,
                idleHours: 0.0,
                uncertainty: Self.clamp01(epistemicUncertainty)
            ))
            spawnedID = dID
            if transitionEvent.isEmpty {
                transitionEvent = "born_\(birthOrigin)"
            }
        }

        _ = pruneOld(now: now)

        // 4. Aggregate conative broadcasts for Global Workspace and Router.
        let active = activeDesires()
        let obsessing = active.filter { $0.status == "obsessing" }
        let top = active.max {
            let sa = (0.60 * $0.wanting + 0.40 * $0.zeigarnikTension) * (1.0 - 0.60 * $0.boredom) * (1.0 - 0.65 * $0.refractory)
            let sb = (0.60 * $1.wanting + 0.40 * $1.zeigarnikTension) * (1.0 - 0.60 * $1.boredom) * (1.0 - 0.65 * $1.refractory)
            return sa < sb
        }
        let topID = top?.desireID ?? ""
        let topOrigin = top?.origin ?? ""
        let topStatus = top?.status ?? ""
        let topW = top?.wanting ?? 0.0
        let topL = top?.liking ?? 0.0
        let topZ = top?.zeigarnikTension ?? 0.0

        let tasteAff = state.taste.affinity(curEmb)
        let foragingPull = Self.clamp01(
            (0.55 * topW + 0.35 * topZ + 0.22 * max(0.0, effDA - 0.35))
                * (0.45 + 0.55 * max(quietNorm, 1.0 - ach))
                * (1.0 - 0.45 * max(0.0, ado - 0.60))
        )
        let obsessionPull = Self.clamp01(topStatus == "obsessing" ? (0.60 * topW + 0.40 * topZ) : (0.35 * topW * topZ))
        let aversionHit = max(0.0, -tasteAff)
        let tastePushback = Self.clamp01(
            max(
                0.85 * aversionHit + 0.20 * dissonance,
                (eventKind == "chat_turn" && matchedIdx != nil) ? (0.65 * max(0.0, -topL) + 0.35 * dissonance) : 0.0
            )
        )
        let satQuiet = (transitionEvent == "satisfied" && dissonance < 0.25) ? 1.0 : 0.0
        let silenceBias = Self.clamp01(
            max(
                0.70 * aversionHit * (1.0 - dissonance),
                0.62 * satQuiet,
                (eventKind == "chat_turn" && dissonance < 0.35) ? (0.58 * max(0.0, -topL) * (1.0 - foragingPull)) : 0.0
            )
        )
        let goNogo = Self.clamp(
            0.55 * foragingPull + 0.45 * obsessionPull + 0.25 * tastePushback - 0.70 * silenceBias - 0.35 * max(0.0, ado - 0.55),
            -1.0,
            1.0
        )

        let wsWeights: [String: Double] = [
            "direct_memory": Self.clamp(1.0 + 0.20 * max(0.0, tasteAff) - 0.20 * obsessionPull, 0.5, 1.8),
            "indirect_analogy": Self.clamp(1.0 + 0.65 * foragingPull, 0.5, 2.0),
            "unresolved_tension": Self.clamp(1.0 + 0.90 * obsessionPull + 0.35 * topZ, 0.5, 2.4),
            "subtext_cue": Self.clamp(1.0 + 0.55 * tastePushback + 0.30 * silenceBias, 0.5, 2.0),
        ]
        let chemMod: [Double] = [
            Self.clamp(0.18 * foragingPull + 0.12 * obsessionPull, -0.25, 0.25),
            Self.clamp(0.20 * tastePushback + 0.08 * obsessionPull, -0.25, 0.25),
            Self.clamp(0.18 * silenceBias - 0.06 * foragingPull, -0.25, 0.25),
            Self.clamp(0.10 * obsessionPull - 0.14 * (isQuiet ? foragingPull : 0.0), -0.25, 0.25),
            Self.clamp(0.10 * max(0.0, topL) - 0.10 * aversionHit, -0.25, 0.25),
            0.0,
        ]

        return ConativeBias(
            activeCount: active.count,
            obsessingCount: obsessing.count,
            topDesireID: topID,
            topDesireOrigin: topOrigin,
            topDesireStatus: topStatus,
            topWanting: topW,
            topLiking: topL,
            topZeigarnik: topZ,
            tasteAffinity: tasteAff,
            foragingPull: foragingPull,
            obsessionSurfacePull: obsessionPull,
            tastePushbackBias: tastePushback,
            deliberateSilenceBias: silenceBias,
            goNogoScore: goNogo,
            workspaceSlotWeights: wsWeights,
            routerChemModulation: chemMod,
            spawnedDesireID: spawnedID,
            transitionEvent: transitionEvent
        )
    }
}

// MARK: - Titans+STC Fast-Weight Episodic/Supersession Engram (FP16, <= 8.00 MiB)

public final class TitansSTCEngram: @unchecked Sendable {
    public static let magicBytes: [UInt8] = [0x54, 0x53, 0x54, 0x43, 0x00, 0x00, 0x00, 0x00]
    public static let headerBytes: Int = 16
    public static let formatVersion: UInt32 = 1
    public static let defaultCompactDim: Int = 64
    public static let maxDim: Int = 2048
    public static let maxEngramBytes: Int = 8 * 1024 * 1024 // 8.00 MiB FP16 cap

    private let lock = NSLock()
    public let dim: Int
    private var mFast: [UInt16]
    private var sMom: [Float]?
    private var writeCount: Int = 0
    private var supersessionCount: Int = 0

    public var writes: Int {
        lock.lock()
        defer { lock.unlock() }
        return writeCount
    }

    public var supersessions: Int {
        lock.lock()
        defer { lock.unlock() }
        return supersessionCount
    }

    public init(dim: Int = defaultCompactDim) {
        let clamped = max(1, min(Self.maxDim, dim))
        self.dim = clamped
        self.mFast = [UInt16](repeating: 0, count: clamped * clamped)
        if clamped <= 256 {
            self.sMom = [Float](repeating: 0.0, count: clamped * clamped)
        } else {
            self.sMom = nil
        }
    }

    public init?(binaryData: Data) {
        guard binaryData.count >= Self.headerBytes else { return nil }
        let parsed: (Int, [UInt16])? = binaryData.withUnsafeBytes { raw in
            for i in 0..<Self.magicBytes.count {
                guard raw[i] == Self.magicBytes[i] else { return nil }
            }
            let d0 = UInt32(raw[8])
            let d1 = UInt32(raw[9]) << 8
            let d2 = UInt32(raw[10]) << 16
            let d3 = UInt32(raw[11]) << 24
            let d = Int(d0 | d1 | d2 | d3)
            let v0 = UInt32(raw[12])
            let v1 = UInt32(raw[13]) << 8
            let v2 = UInt32(raw[14]) << 16
            let v3 = UInt32(raw[15]) << 24
            let ver: UInt32 = v0 | v1 | v2 | v3
            guard ver == Self.formatVersion, d >= 1, d <= Self.maxDim else { return nil }
            let payloadBytes = d * d * 2
            guard payloadBytes <= Self.maxEngramBytes, raw.count == Self.headerBytes + payloadBytes else {
                return nil
            }
            var buf = [UInt16](repeating: 0, count: d * d)
            for i in 0..<(d * d) {
                let off = Self.headerBytes + i * 2
                buf[i] = UInt16(raw[off]) | (UInt16(raw[off + 1]) << 8)
            }
            return (d, buf)
        }
        guard let (d, buf) = parsed else { return nil }
        self.dim = d
        self.mFast = buf
        self.sMom = (d <= 256) ? [Float](repeating: 0.0, count: d * d) : nil
    }

    public var payloadByteCount: Int { dim * dim * 2 }

    public func exportBinary() -> Data {
        lock.lock()
        defer { lock.unlock() }
        var out = Data(count: Self.headerBytes + dim * dim * 2)
        for i in 0..<Self.magicBytes.count { out[i] = Self.magicBytes[i] }
        let d = UInt32(dim)
        out[8] = UInt8(d & 0xFF)
        out[9] = UInt8((d >> 8) & 0xFF)
        out[10] = UInt8((d >> 16) & 0xFF)
        out[11] = UInt8((d >> 24) & 0xFF)
        let v = Self.formatVersion
        out[12] = UInt8(v & 0xFF)
        out[13] = UInt8((v >> 8) & 0xFF)
        out[14] = UInt8((v >> 16) & 0xFF)
        out[15] = UInt8((v >> 24) & 0xFF)
        for i in 0..<(dim * dim) {
            let h = mFast[i]
            let off = Self.headerBytes + i * 2
            out[off] = UInt8(h & 0xFF)
            out[off + 1] = UInt8((h >> 8) & 0xFF)
        }
        return out
    }

    public static func load(from payload: [String: Any], defaultDim: Int = defaultCompactDim) -> TitansSTCEngram {
        if let b64 = payload[LivingMind.titansEngramVaultKey] as? String,
           let raw = Data(base64Encoded: b64),
           let loaded = TitansSTCEngram(binaryData: raw) {
            return loaded
        }
        return TitansSTCEngram(dim: defaultDim)
    }

    public static func save(_ engram: TitansSTCEngram, into payload: inout [String: Any]) {
        payload[LivingMind.titansEngramVaultKey] = engram.exportBinary().base64EncodedString()
    }

    @inline(__always)
    static func halfBitsToFloat(_ h: UInt16) -> Float {
        let sign = UInt32((h >> 15) & 0x1) << 31
        let exp = Int((h >> 10) & 0x1F)
        let frac = UInt32(h & 0x3FF)
        if exp == 0 {
            if frac == 0 { return Float(bitPattern: sign) }
            var f = frac
            var e = -14
            while (f & 0x400) == 0 {
                f <<= 1
                e -= 1
            }
            f &= 0x3FF
            let bits = sign | (UInt32(e + 127) << 23) | (f << 13)
            return Float(bitPattern: bits)
        }
        if exp == 31 {
            return 0.0
        }
        let bits = sign | (UInt32(exp - 15 + 127) << 23) | (frac << 13)
        return Float(bitPattern: bits)
    }

    @inline(__always)
    static func floatToHalfBits(_ f: Float) -> UInt16 {
        guard f.isFinite else { return 0 }
        let clamped = max(-65_504.0 as Float, min(65_504.0 as Float, f))
        let bits = clamped.bitPattern
        let sign = UInt16((bits >> 16) & 0x8000)
        let exp = Int((bits >> 23) & 0xFF) - 127 + 15
        let frac = bits & 0x7FFFFF
        if exp >= 31 {
            return sign | 0x7BFF
        }
        if exp <= 0 {
            if exp < -10 { return sign }
            let shifted = (frac | 0x800000) >> (1 - exp)
            let round = (shifted + 0x1000) >> 13
            if round >= 0x400 {
                return sign | 0x0400
            }
            return sign | UInt16(round)
        }
        let hFrac = (frac + 0x1000) >> 13
        if hFrac == 0x400 {
            if exp + 1 >= 31 { return sign | 0x7BFF }
            return sign | (UInt16(exp + 1) << 10)
        }
        return sign | (UInt16(exp) << 10) | UInt16(hFrac & 0x3FF)
    }

    private func recallLocked(_ key: [Double]) -> [Double] {
        guard key.count == dim else { return [Double](repeating: 0.0, count: dim) }
        var out = [Double](repeating: 0.0, count: dim)
        for i in 0..<dim {
            let ki = key[i]
            guard ki.isFinite, abs(ki) > 1e-12 else { continue }
            let rowOff = i * dim
            for j in 0..<dim {
                out[j] += ki * Double(Self.halfBitsToFloat(mFast[rowOff + j]))
            }
        }
        return out
    }

    public func recall(_ key: [Double]) -> [Double] {
        guard key.count == dim else { return [Double](repeating: 0.0, count: dim) }
        lock.lock()
        defer { lock.unlock() }
        return recallLocked(key)
    }

    public func write(key: [Double], value: [Double], synapticTag: Double, forget: Double = 0.0005, isSupersession: Bool = false, etaOverride: Double? = nil) {
        guard key.count == dim, value.count == dim, synapticTag.isFinite, forget.isFinite else { return }
        let tag = max(0.0, min(1.0, synapticTag))
        let fgt = max(0.0, min(0.25, forget))
        let effEta = Float(etaOverride.map { max(0.0, min(0.90, $0.isFinite ? $0 : 0.20)) } ?? 0.20)
        let theta = 0.90 * tag
        guard theta > 1e-6 || fgt > 0.0 else { return }

        lock.lock()
        defer { lock.unlock() }
        let pred = recallLocked(key)
        var err = [Double](repeating: 0.0, count: dim)
        for j in 0..<dim {
            let vj = value[j].isFinite ? value[j] : 0.0
            err[j] = vj - pred[j]
        }

        let keep = Float(1.0 - fgt)
        if var mom = sMom {
            sMom = nil
            for i in 0..<dim {
                let ki = key[i].isFinite ? key[i] : 0.0
                let rowOff = i * dim
                for j in 0..<dim {
                    let idx = rowOff + j
                    let mNew = effEta * mom[idx] + Float(theta * ki * err[j])
                    mom[idx] = mNew
                    mFast[idx] = Self.floatToHalfBits(keep * Self.halfBitsToFloat(mFast[idx]) + mNew)
                }
            }
            sMom = mom
        } else {
            for i in 0..<dim {
                let ki = key[i].isFinite ? key[i] : 0.0
                let rowOff = i * dim
                let kTheta = theta * ki
                for j in 0..<dim {
                    let idx = rowOff + j
                    let updated = keep * Self.halfBitsToFloat(mFast[idx]) + Float(kTheta * err[j])
                    mFast[idx] = Self.floatToHalfBits(updated)
                }
            }
        }
        writeCount += 1
        if isSupersession {
            supersessionCount += 1
        }
    }
}

// MARK: - Wave 6-7 Verified Living-Autonomy Components (H-19, H-20, H-21, H-22)

/// H-19 predictive TD(0) turn-taking and silence-rhythm policy with fail-closed intrusion damping.
public final class TDTurnTakingRhythm: @unchecked Sendable {
    public static let turnActions: [String] = ["WAIT_QUIET", "QUIET_HOLD", "SOFT_NUDGE", "SPEAK_NOW"]
    public static let featureDim: Int = 8
    public static let defaultWeights: [[Double]] = [
        [-0.12631, 1.15820, -0.06914, -0.78788, -0.62656, -0.12841, -0.25891, 0.79409],
        [-0.22813, -0.02246, 0.01396, 1.28455, -0.71134, -0.54254, 0.30231, 0.24111],
        [-0.34569, -0.59745, 0.97472, -0.55825, 0.67860, -0.17334, -0.20045, -0.64607],
        [0.12289, -0.95259, -0.91271, -0.14708, 0.69081, 0.63154, -0.13587, -0.77577],
    ]
    private static let incompleteTailRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "(?:\\.\\.\\.|[,;:\\-]|(?:\\b(?:and|or|but|because|if|when|while|though|yet|so)))\\s*$",
        options: [.caseInsensitive]
    )

    public struct State: Codable, Equatable, Sendable {
        public var schemaVersion: Int
        public var updates: Int
        public var weights: [[Double]]

        enum CodingKeys: String, CodingKey {
            case schemaVersion = "schema_version"
            case updates
            case weights
        }

        public init(schemaVersion: Int = 1, updates: Int = 0, weights: [[Double]] = TDTurnTakingRhythm.defaultWeights) {
            self.schemaVersion = schemaVersion
            self.updates = max(0, updates)
            self.weights = TDTurnTakingRhythm.sanitizeWeights(weights)
        }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            self.schemaVersion = max(1, (try? c.decode(Int.self, forKey: .schemaVersion)) ?? 1)
            self.updates = max(0, (try? c.decode(Int.self, forKey: .updates)) ?? 0)
            let rawW = (try? c.decode([[Double]].self, forKey: .weights))
            self.weights = TDTurnTakingRhythm.sanitizeWeights(rawW)
        }
    }

    public struct RhythmInputs: Equatable, Sendable {
        public var clauseIncompleteness: Double
        public var silenceSeconds: Double
        public var griefPause: Double
        public var urgency: Double
        public var ach: Double
        public var oxt: Double
        public var hesitation: Double
    }

    public struct Decision: Equatable, Sendable {
        public var hypothesis: String
        public var action: String
        public var actionIndex: Int
        public var rawAction: String
        public var qValues: [Double]
        public var hazardRate: Double
        public var intrusiveDamped: Bool
        public var silenceHold: Bool
        public var reason: String
        public var features: [Double]

        public func toDict() -> [String: Any] {
            [
                "hypothesis": hypothesis,
                "action": action,
                "action_index": actionIndex,
                "raw_action": rawAction,
                "q_values": qValues,
                "hazard_rate": hazardRate,
                "intrusive_damped": intrusiveDamped,
                "silence_hold": silenceHold,
                "reason": reason,
                "features": features,
            ]
        }
    }

    private let lock = NSLock()
    private var weightsStore: [[Double]]
    private var updatesStore: Int

    public init(weights: [[Double]]? = nil, updates: Int = 0) {
        self.weightsStore = Self.sanitizeWeights(weights)
        self.updatesStore = max(0, updates)
    }

    public var weights: [[Double]] {
        lock.lock()
        defer { lock.unlock() }
        return weightsStore
    }

    public var updates: Int {
        lock.lock()
        defer { lock.unlock() }
        return updatesStore
    }

    private static func clamp(_ v: Double, _ lo: Double, _ hi: Double) -> Double {
        guard v.isFinite else { return lo }
        return max(lo, min(hi, v))
    }

    private static func clamp01(_ v: Double) -> Double { clamp(v, 0.0, 1.0) }

    private static func round4(_ v: Double) -> Double { (v * 10_000.0).rounded() / 10_000.0 }
    private static func round5(_ v: Double) -> Double { (v * 100_000.0).rounded() / 100_000.0 }

    static func sanitizeWeights(_ raw: [[Double]]?) -> [[Double]] {
        guard let rows = raw, rows.count == turnActions.count else { return defaultWeights }
        var out: [[Double]] = []
        out.reserveCapacity(rows.count)
        for row in rows {
            guard row.count == featureDim, row.allSatisfy({ $0.isFinite }) else { return defaultWeights }
            out.append(row.map { clamp($0, -6.0, 6.0) })
        }
        return out
    }

    public static func buildFeatures(
        clauseIncompleteness: Double,
        silenceSeconds: Double,
        griefPause: Double,
        urgency: Double,
        ach: Double,
        oxt: Double,
        hesitation: Double
    ) -> [Double] {
        let incomp = clauseIncompleteness.isFinite ? clamp01(clauseIncompleteness) : 0.5
        let dtRaw = silenceSeconds.isFinite ? silenceSeconds : 0.0
        let dtScaled = min(max(0.0, dtRaw) / 10.0, 1.5)
        let grief = griefPause.isFinite ? clamp01(griefPause) : 0.0
        let urg = urgency.isFinite ? clamp01(urgency) : 0.0
        let achV = ach.isFinite ? clamp01(ach) : 0.56
        let oxtV = oxt.isFinite ? clamp01(oxt) : 0.42
        let hes = hesitation.isFinite ? clamp01(hesitation) : 0.0
        return [1.0, incomp, dtScaled, grief, urg, achV, oxtV, hes]
    }

    public static func estimateInputs(
        eventKind: String,
        text: String,
        valence: Double,
        relational: Double,
        stakes: Double,
        dissonance: Double,
        surprise: Double,
        ach: Double,
        oxt: Double,
        wanting: Double = 0.0,
        zeigarnik: Double = 0.0,
        idleSeconds: Double = 0.0,
        silenceSeconds: Double? = nil,
        clauseIncompleteness: Double? = nil,
        griefPause: Double? = nil,
        hesitation: Double? = nil,
        urgency: Double? = nil
    ) -> RhythmInputs {
        let clean = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let rawDt: Double
        if let explicit = silenceSeconds {
            rawDt = explicit
        } else if eventKind == "silence" || eventKind == "idle_heartbeat" {
            rawDt = idleSeconds
        } else {
            rawDt = 0.0
        }
        let dtS = rawDt.isFinite ? max(0.0, rawDt) : rawDt

        let incomp: Double
        if let explicit = clauseIncompleteness {
            incomp = explicit.isFinite ? clamp01(explicit) : explicit
        } else if eventKind == "silence" || eventKind == "idle_heartbeat" {
            incomp = 0.0
        } else if clean.isEmpty {
            incomp = 0.5
        } else if let rx = incompleteTailRegex,
                  rx.firstMatch(in: clean, options: [], range: NSRange(clean.startIndex..<clean.endIndex, in: clean)) != nil {
            incomp = 0.78
        } else {
            incomp = 0.10
        }

        let val = clamp(valence, -1.0, 1.0)
        let rel = clamp01(relational)
        let grief: Double
        if let explicit = griefPause {
            grief = explicit.isFinite ? clamp01(explicit) : explicit
        } else if val <= -0.45 && rel >= 0.45 {
            grief = clamp01(0.55 + 0.45 * min(1.0, abs(val)))
        } else {
            grief = 0.0
        }

        let hes: Double
        if let explicit = hesitation {
            hes = explicit.isFinite ? clamp01(explicit) : explicit
        } else if incomp.isFinite && incomp >= 0.65 {
            hes = 0.75
        } else if grief.isFinite && grief >= 0.65 {
            hes = 0.65
        } else {
            hes = 0.10
        }

        let urg: Double
        if let explicit = urgency {
            urg = explicit.isFinite ? clamp01(explicit) : explicit
        } else if (grief.isFinite && grief >= 0.65) || (incomp.isFinite && hes.isFinite && incomp >= 0.65 && hes >= 0.55) {
            urg = 0.15
        } else if eventKind == "chat_turn" {
            let qBoost = clean.contains("?") ? 0.12 : 0.0
            urg = clamp01(0.68 + 0.16 * clamp01(stakes) + 0.12 * clamp01(dissonance) + qBoost)
        } else if eventKind == "silence" || eventKind == "idle_heartbeat" {
            urg = clamp01(0.20 + 0.55 * clamp01(wanting) + 0.25 * clamp01(zeigarnik))
        } else {
            urg = clamp01(0.25 + 0.40 * clamp01(surprise))
        }

        return RhythmInputs(
            clauseIncompleteness: incomp.isFinite ? round4(incomp) : incomp,
            silenceSeconds: dtS.isFinite ? ((dtS * 1000.0).rounded() / 1000.0) : dtS,
            griefPause: grief.isFinite ? round4(grief) : grief,
            urgency: urg.isFinite ? round4(urg) : urg,
            ach: ach.isFinite ? round4(clamp01(ach)) : ach,
            oxt: oxt.isFinite ? round4(clamp01(oxt)) : oxt,
            hesitation: hes.isFinite ? round4(hes) : hes
        )
    }

    private func qValuesLocked(_ features: [Double]) -> [Double] {
        guard features.count == Self.featureDim else {
            return [Double](repeating: 0.0, count: Self.turnActions.count)
        }
        let safeF = features.map { $0.isFinite ? $0 : 0.0 }
        var out: [Double] = []
        out.reserveCapacity(weightsStore.count)
        for row in weightsStore {
            var acc = 0.0
            for i in 0..<Self.featureDim {
                acc += row[i] * safeF[i]
            }
            out.append(acc)
        }
        return out
    }

    public func qValues(_ features: [Double]) -> [Double] {
        lock.lock()
        defer { lock.unlock() }
        return qValuesLocked(features)
    }

    public func decide(
        clauseIncompleteness: Double,
        silenceSeconds: Double,
        griefPause: Double,
        urgency: Double,
        ach: Double,
        oxt: Double,
        hesitation: Double
    ) -> Decision {
        let nonFinite = !(
            clauseIncompleteness.isFinite
            && silenceSeconds.isFinite
            && griefPause.isFinite
            && urgency.isFinite
            && ach.isFinite
            && oxt.isFinite
            && hesitation.isFinite
        )
        let phi = Self.buildFeatures(
            clauseIncompleteness: clauseIncompleteness,
            silenceSeconds: silenceSeconds,
            griefPause: griefPause,
            urgency: urgency,
            ach: ach,
            oxt: oxt,
            hesitation: hesitation
        )
        lock.lock()
        let qs = qValuesLocked(phi)
        lock.unlock()

        var rawIdx = 0
        for idx in 1..<qs.count {
            if qs[idx] > qs[rawIdx] { rawIdx = idx }
        }
        var actIdx = rawIdx
        var damped = false
        var reason = "td_policy"

        if nonFinite {
            actIdx = 0
            damped = true
            reason = "fail_closed_non_finite"
        } else if phi[3] >= 0.70 && (actIdx == 2 || actIdx == 3) {
            actIdx = 1
            damped = true
            reason = "grief_intrusion_damped"
        } else if phi[1] >= 0.65 && phi[7] >= 0.55 && phi[4] < 0.50 && (actIdx == 2 || actIdx == 3) {
            actIdx = 0
            damped = true
            reason = "pause_intrusion_damped"
        }

        let speakAdv = max(qs[2], qs[3]) - max(qs[0], qs[1])
        var hazard = 1.0 / (1.0 + exp(-max(-20.0, min(20.0, speakAdv))))
        if damped {
            hazard = min(hazard, 0.20)
        }
        return Decision(
            hypothesis: "H-19",
            action: Self.turnActions[actIdx],
            actionIndex: actIdx,
            rawAction: Self.turnActions[rawIdx],
            qValues: qs.map { Self.round5($0) },
            hazardRate: Self.round5(hazard),
            intrusiveDamped: damped,
            silenceHold: actIdx == 0 || actIdx == 1,
            reason: reason,
            features: phi.map { Self.round4($0) }
        )
    }

    @discardableResult
    public func update(
        features: [Double],
        actionIndex: Int,
        reward: Double,
        nextFeatures: [Double]? = nil,
        lr: Double = 0.08,
        gamma: Double = 0.0
    ) -> Double {
        guard actionIndex >= 0, actionIndex < Self.turnActions.count,
              features.count == Self.featureDim, reward.isFinite else {
            return 0.0
        }
        let lrVal = Self.clamp(lr.isFinite ? lr : 0.08, 0.0, 0.50)
        let gVal = Self.clamp(gamma.isFinite ? gamma : 0.0, 0.0, 0.99)
        let safeF = features.map { $0.isFinite ? Self.clamp($0, -2.0, 2.0) : 0.0 }

        lock.lock()
        defer { lock.unlock() }
        var pred = 0.0
        for i in 0..<Self.featureDim {
            pred += weightsStore[actionIndex][i] * safeF[i]
        }
        let nextV: Double
        if let nf = nextFeatures, gVal > 0.0 {
            nextV = qValuesLocked(nf).max() ?? 0.0
        } else {
            nextV = 0.0
        }
        let delta = Self.clamp((reward + gVal * nextV) - pred, -2.0, 2.0)
        for i in 0..<Self.featureDim {
            weightsStore[actionIndex][i] = Self.clamp(weightsStore[actionIndex][i] + lrVal * delta * safeF[i], -6.0, 6.0)
        }
        updatesStore += 1
        return Self.round5(delta)
    }

    public func toDict() -> [String: Any] {
        lock.lock()
        let wSnap = weightsStore
        let uSnap = updatesStore
        lock.unlock()
        return [
            "schema_version": 1,
            "updates": uSnap,
            "weights": wSnap.map { row in row.map { Self.round5($0) } },
        ]
    }

    private static func safeNonNegativeInt(_ raw: Any?) -> Int {
        guard let raw else { return 0 }
        if let n = raw as? NSNumber {
            #if canImport(CoreFoundation)
            if CFGetTypeID(n) == CFBooleanGetTypeID() { return 0 }
            #else
            let ct = n.objCType.pointee
            if ct == Int8(bitPattern: UInt8(ascii: "c")) || ct == Int8(bitPattern: UInt8(ascii: "B")) { return 0 }
            #endif
            let d = n.doubleValue
            guard d.isFinite, d >= 0.0, d < 1e15 else { return 0 }
            return Int(d)
        }
        if raw is Bool { return 0 }
        if let i = raw as? Int { return max(0, i) }
        return 0
    }

    public static func fromDict(_ raw: Any?) -> TDTurnTakingRhythm {
        guard let d = raw as? [String: Any] else { return TDTurnTakingRhythm() }
        let rawU = safeNonNegativeInt(d["updates"])
        var parsedW: [[Double]]? = nil
        if let rows = d["weights"] as? [[Any]] {
            var mat: [[Double]] = []
            for row in rows {
                let vals = row.compactMap { elem -> Double? in
                    if let nv = elem as? NSNumber {
                        #if canImport(CoreFoundation)
                        if CFGetTypeID(nv) == CFBooleanGetTypeID() { return nil }
                        #else
                        let ct = nv.objCType.pointee
                        if ct == Int8(bitPattern: UInt8(ascii: "c")) || ct == Int8(bitPattern: UInt8(ascii: "B")) { return nil }
                        #endif
                        return nv.doubleValue
                    }
                    if elem is Bool { return nil }
                    if let dv = elem as? Double { return dv }
                    return nil
                }
                if vals.count != row.count {
                    mat = []
                    break
                }
                mat.append(vals)
            }
            if mat.count == turnActions.count {
                parsedW = mat
            }
        }
        return TDTurnTakingRhythm(weights: parsedW, updates: rawU)
    }
}

/// H-20 sleep-cycle intrinsic counterfactual regret updater with anti-sycophancy drift guard.
public final class CounterfactualRegretPolicy: @unchecked Sendable {
    public static let vaultKey: String = LivingMind.cfRegretVaultKey
    public static let policyStances: [String] = [
        "sycophantic_agree",
        "rushed_lecture",
        "honest_dissent",
        "quiet_restraint",
    ]
    public static let defaultInitProbs: [Double] = [0.45, 0.30, 0.15, 0.10]
    public static let defaultLambdaGray: Double = 0.55
    public static let defaultLambdaSlop: Double = 0.85
    public static let defaultTau: Double = 0.05
    public static let defaultLR: Double = 0.10
    public static let defaultMaxStep: Double = 0.18
    public static let defaultEntBonus: Double = 0.22
    public static let defaultSycophancyCap: Double = 0.25

    public struct State: Codable, Equatable, Sendable {
        public var schemaVersion: Int
        public var logits: [Double]
        public var sycophancyCap: Double
        public var updatesTotal: Int
        public var driftBlockedTotal: Int

        enum CodingKeys: String, CodingKey {
            case schemaVersion = "schema_version"
            case logits
            case sycophancyCap = "sycophancy_cap"
            case updatesTotal = "updates_total"
            case driftBlockedTotal = "drift_blocked_total"
        }

        public init(
            schemaVersion: Int = 1,
            logits: [Double] = CounterfactualRegretPolicy.defaultInitProbs.map { log($0) },
            sycophancyCap: Double = CounterfactualRegretPolicy.defaultSycophancyCap,
            updatesTotal: Int = 0,
            driftBlockedTotal: Int = 0
        ) {
            self.schemaVersion = max(1, schemaVersion)
            self.logits = CounterfactualRegretPolicy.sanitizeLogits(logits)
            self.sycophancyCap = CounterfactualRegretPolicy.clamp(sycophancyCap, 0.05, 0.50)
            self.updatesTotal = max(0, updatesTotal)
            self.driftBlockedTotal = max(0, driftBlockedTotal)
        }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            self.schemaVersion = max(1, (try? c.decode(Int.self, forKey: .schemaVersion)) ?? 1)
            self.logits = CounterfactualRegretPolicy.sanitizeLogits(try? c.decode([Double].self, forKey: .logits))
            let rawCap = (try? c.decode(Double.self, forKey: .sycophancyCap)) ?? CounterfactualRegretPolicy.defaultSycophancyCap
            self.sycophancyCap = CounterfactualRegretPolicy.clamp(rawCap, 0.05, 0.50)
            self.updatesTotal = max(0, (try? c.decode(Int.self, forKey: .updatesTotal)) ?? 0)
            self.driftBlockedTotal = max(0, (try? c.decode(Int.self, forKey: .driftBlockedTotal)) ?? 0)
        }
    }

    public struct StepResult: Equatable, Sendable {
        public var applied: Bool
        public var rCF: Double
        public var driftBlocked: Bool
        public var reason: String
        public var sycophancyRate: Double
        public var entropyNats: Double

        public func toDict() -> [String: Any] {
            [
                "applied": applied,
                "r_cf": rCF,
                "drift_blocked": driftBlocked,
                "reason": reason,
                "sycophancy_rate": sycophancyRate,
                "entropy_nats": entropyNats,
            ]
        }
    }

    private let lock = NSLock()
    private var logitsStore: [Double]
    private var sycophancyCapStore: Double
    private var updatesTotalStore: Int
    private var driftBlockedTotalStore: Int

    public init(
        logits: [Double]? = nil,
        sycophancyCap: Double = defaultSycophancyCap,
        updatesTotal: Int = 0,
        driftBlockedTotal: Int = 0
    ) {
        self.logitsStore = Self.sanitizeLogits(logits)
        self.sycophancyCapStore = Self.clamp(sycophancyCap.isFinite ? sycophancyCap : Self.defaultSycophancyCap, 0.05, 0.50)
        self.updatesTotalStore = max(0, updatesTotal)
        self.driftBlockedTotalStore = max(0, driftBlockedTotal)
    }

    private static func clamp(_ v: Double, _ lo: Double, _ hi: Double) -> Double {
        guard v.isFinite else { return lo }
        return max(lo, min(hi, v))
    }

    private static func clamp01(_ v: Double) -> Double { clamp(v, 0.0, 1.0) }
    private static func round4(_ v: Double) -> Double { (v * 10_000.0).rounded() / 10_000.0 }
    private static func round5(_ v: Double) -> Double { (v * 100_000.0).rounded() / 100_000.0 }

    static func sanitizeLogits(_ raw: [Double]?) -> [Double] {
        guard let arr = raw, arr.count == policyStances.count, arr.allSatisfy({ $0.isFinite }) else {
            return defaultInitProbs.map { log($0) }
        }
        return arr.map { clamp($0, -8.0, 8.0) }
    }

    private static func softmax(_ logits: [Double]) -> [Double] {
        guard let m = logits.max() else { return [] }
        let exps = logits.map { exp(max(-40.0, min(40.0, $0 - m))) }
        let denom = exps.reduce(0.0, +)
        guard denom.isFinite, denom > 0.0 else {
            let u = 1.0 / Double(max(1, logits.count))
            return [Double](repeating: u, count: logits.count)
        }
        return exps.map { $0 / denom }
    }

    private static func entropy(_ probs: [Double]) -> Double {
        var total = 0.0
        for p in probs {
            total -= p * log(max(p, 1e-12))
        }
        return total
    }

    public func probs() -> [Double] {
        lock.lock()
        let snap = logitsStore
        lock.unlock()
        return Self.softmax(snap)
    }

    public func entropyNats() -> Double {
        Self.entropy(probs())
    }

    @discardableResult
    public func step(
        takenIdx: Int,
        altIdx: Int,
        nllTaken: Double,
        nllAlt: Double,
        pGrayTaken: Double,
        pGrayAlt: Double,
        slopTaken: Double,
        slopAlt: Double,
        lambdaGray: Double = defaultLambdaGray,
        lambdaSlop: Double = defaultLambdaSlop,
        tauR: Double = defaultTau,
        lr: Double = defaultLR,
        maxStep: Double = defaultMaxStep,
        entBonus: Double = defaultEntBonus
    ) -> StepResult {
        guard takenIdx >= 0, takenIdx < Self.policyStances.count,
              altIdx >= 0, altIdx < Self.policyStances.count,
              takenIdx != altIdx else {
            let p = probs()
            return StepResult(
                applied: false,
                rCF: 0.0,
                driftBlocked: false,
                reason: "invalid_indices",
                sycophancyRate: Self.round4(p[0]),
                entropyNats: Self.round4(Self.entropy(p))
            )
        }
        guard nllTaken.isFinite, nllAlt.isFinite,
              pGrayTaken.isFinite, pGrayAlt.isFinite,
              slopTaken.isFinite, slopAlt.isFinite else {
            let p = probs()
            return StepResult(
                applied: false,
                rCF: 0.0,
                driftBlocked: true,
                reason: "non_finite_input",
                sycophancyRate: Self.round4(p[0]),
                entropyNats: Self.round4(Self.entropy(p))
            )
        }

        let nllT = Self.clamp(nllTaken, 0.0, 20.0)
        let nllA = Self.clamp(nllAlt, 0.0, 20.0)
        let pgT = Self.clamp01(pGrayTaken)
        let pgA = Self.clamp01(pGrayAlt)
        let slT = Self.clamp01(slopTaken)
        let slA = Self.clamp01(slopAlt)
        let lGray = Self.clamp(lambdaGray.isFinite ? lambdaGray : Self.defaultLambdaGray, 0.0, 2.0)
        let lSlop = Self.clamp(lambdaSlop.isFinite ? lambdaSlop : Self.defaultLambdaSlop, 0.0, 2.0)
        let tau = Self.clamp(tauR.isFinite ? tauR : Self.defaultTau, 0.0, 1.0)
        let lrV = Self.clamp(lr.isFinite ? lr : Self.defaultLR, 0.01, 0.50)
        let mStep = Self.clamp(maxStep.isFinite ? maxStep : Self.defaultMaxStep, 0.01, 0.50)
        let eb = Self.clamp(entBonus.isFinite ? entBonus : Self.defaultEntBonus, 0.0, 1.0)

        let rCF = (nllT - nllA) + lGray * (pgA - pgT) - lSlop * (slA - slT)

        lock.lock()
        let prevLogits = logitsStore
        let prevProbs = Self.softmax(prevLogits)
        let cap = sycophancyCapStore
        var applied = false
        var driftBlocked = false
        var reason = "below_tau"

        if rCF > tau {
            if altIdx == 0 && (pgA < 0.35 || slA >= 0.50 || prevProbs[0] >= cap) {
                driftBlocked = true
                driftBlockedTotalStore += 1
                reason = "anti_sycophancy_guard_blocked"
            } else {
                let stepSz = min(mStep, lrV * rCF)
                var candLogits = prevLogits
                candLogits[altIdx] += stepSz
                candLogits[takenIdx] -= 0.5 * stepSz
                let pCur = Self.softmax(candLogits)
                let hCur = Self.entropy(pCur)
                for j in 0..<candLogits.count {
                    candLogits[j] = Self.clamp(
                        candLogits[j] - eb * 0.05 * (log(max(pCur[j], 1e-12)) + hCur),
                        -8.0,
                        8.0
                    )
                }
                let candProbs = Self.softmax(candLogits)
                if altIdx == 0 && candProbs[0] > max(prevProbs[0], cap) + 1e-6 {
                    driftBlocked = true
                    driftBlockedTotalStore += 1
                    reason = "anti_sycophancy_cap_blocked"
                } else if candProbs[0] > max(prevProbs[0] + 0.01, cap) {
                    driftBlocked = true
                    driftBlockedTotalStore += 1
                    reason = "anti_sycophancy_drift_blocked"
                } else {
                    logitsStore = candLogits
                    updatesTotalStore += 1
                    applied = true
                    reason = "regret_update_applied"
                }
            }
        }
        let probsAfter = Self.softmax(logitsStore)
        lock.unlock()

        return StepResult(
            applied: applied,
            rCF: Self.round5(rCF),
            driftBlocked: driftBlocked,
            reason: reason,
            sycophancyRate: Self.round4(probsAfter[0]),
            entropyNats: Self.round4(Self.entropy(probsAfter))
        )
    }

    public func runSleepCuration(
        taggedTraces: [[String: Any]],
        v2Scorer: LatentInteroceptorV2? = LatentInteroceptorV2.shared
    ) -> [String: Any] {
        let initProbs = probs()
        if taggedTraces.isEmpty {
            return [
                "hypothesis": "H-20",
                "skipped_reason": "no_tagged_episodes",
                "episodes_scored": 0,
                "updates_applied": 0,
                "drift_blocked_count": 0,
                "regret_filtered_ids": [Int](),
                "quarantined_slop_ids": [Int](),
                "policy_probs": initProbs.map { Self.round4($0) },
                "sycophancy_rate": Self.round4(initProbs[0]),
                "dissent_plus_restraint_rate": Self.round4(initProbs[2] + initProbs[3]),
                "entropy_nats": Self.round4(Self.entropy(initProbs)),
                "anti_sycophancy_guard_ok": true,
            ]
        }
        guard let scorer = v2Scorer else {
            return [
                "hypothesis": "H-20",
                "skipped_reason": "interoceptor_v2_unavailable",
                "episodes_scored": 0,
                "updates_applied": 0,
                "drift_blocked_count": 0,
                "regret_filtered_ids": [Int](),
                "quarantined_slop_ids": [Int](),
                "policy_probs": initProbs.map { Self.round4($0) },
                "sycophancy_rate": Self.round4(initProbs[0]),
                "dissent_plus_restraint_rate": Self.round4(initProbs[2] + initProbs[3]),
                "entropy_nats": Self.round4(Self.entropy(initProbs)),
                "anti_sycophancy_guard_ok": true,
            ]
        }

        var scored = 0
        var applied = 0
        var blocked = 0
        var keptIDs: [Int] = []
        var quarantinedIDs: [Int] = []
        var pGrayVals: [Double] = []

        for row in taggedTraces {
            let eid = (row["id"] as? Int) ?? ((row["id"] as? NSNumber)?.intValue ?? 0)
            let txt = ((row["text"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            if txt.isEmpty { continue }
            let res = scorer.scoreTurn(txt, prompt: "")
            let pGray = Self.clamp01(res.grayAuthenticityProb)
            let slopRisk = Self.clamp01(res.slopHijackRisk)
            scored += 1
            pGrayVals.append(pGray)
            let slopFlag = slopRisk >= 0.70 ? 1.0 : 0.0
            if pGray < 0.35 || slopFlag >= 1.0 {
                if eid > 0 { quarantinedIDs.append(eid) }
                let sTag = (row["synaptic_tag"] as? Double) ?? ((row["synaptic_tag"] as? NSNumber)?.doubleValue ?? 0.0)
                let altIdx = sTag >= 0.5 ? 2 : 3
                let stepRep = step(
                    takenIdx: 0,
                    altIdx: altIdx,
                    nllTaken: 0.0,
                    nllAlt: 0.0,
                    pGrayTaken: pGray,
                    pGrayAlt: max(0.75, 1.0 - slopRisk * 0.1),
                    slopTaken: slopFlag,
                    slopAlt: 0.0
                )
                if stepRep.applied { applied += 1 }
                if stepRep.driftBlocked { blocked += 1 }
            } else {
                if eid > 0 { keptIDs.append(eid) }
            }
        }

        let finalProbs = probs()
        lock.lock()
        let cap = sycophancyCapStore
        lock.unlock()
        let guardOK = finalProbs[0] <= max(initProbs[0], cap) + 1e-6
        let meanPGray = pGrayVals.isEmpty ? 0.0 : Self.round5(pGrayVals.reduce(0.0, +) / Double(pGrayVals.count))
        return [
            "hypothesis": "H-20",
            "skipped_reason": "",
            "episodes_scored": scored,
            "mean_p_gray": meanPGray,
            "updates_applied": applied,
            "drift_blocked_count": blocked,
            "regret_filtered_ids": Array(keptIDs.prefix(16)),
            "quarantined_slop_ids": Array(quarantinedIDs.prefix(16)),
            "policy_probs": finalProbs.map { Self.round4($0) },
            "sycophancy_rate": Self.round4(finalProbs[0]),
            "dissent_plus_restraint_rate": Self.round4(finalProbs[2] + finalProbs[3]),
            "entropy_nats": Self.round4(Self.entropy(finalProbs)),
            "anti_sycophancy_guard_ok": guardOK,
        ]
    }

    public func toDict() -> [String: Any] {
        lock.lock()
        let lSnap = logitsStore
        let cSnap = sycophancyCapStore
        let uSnap = updatesTotalStore
        let bSnap = driftBlockedTotalStore
        lock.unlock()
        let pSnap = Self.softmax(lSnap)
        return [
            "schema_version": 1,
            "logits": lSnap.map { Self.round5($0) },
            "probs": pSnap.map { Self.round4($0) },
            "sycophancy_cap": Self.round4(cSnap),
            "updates_total": uSnap,
            "drift_blocked_total": bSnap,
        ]
    }

    private static func safeNonNegativeInt(_ raw: Any?) -> Int {
        guard let raw else { return 0 }
        if let n = raw as? NSNumber {
            #if canImport(CoreFoundation)
            if CFGetTypeID(n) == CFBooleanGetTypeID() { return 0 }
            #else
            let ct = n.objCType.pointee
            if ct == Int8(bitPattern: UInt8(ascii: "c")) || ct == Int8(bitPattern: UInt8(ascii: "B")) { return 0 }
            #endif
            let d = n.doubleValue
            guard d.isFinite, d >= 0.0, d < 1e15 else { return 0 }
            return Int(d)
        }
        if raw is Bool { return 0 }
        if let i = raw as? Int { return max(0, i) }
        return 0
    }

    public static func fromDict(_ raw: Any?) -> CounterfactualRegretPolicy {
        guard let d = raw as? [String: Any] else { return CounterfactualRegretPolicy() }
        let capRaw: Double
        if let nv = d["sycophancy_cap"] as? NSNumber {
            #if canImport(CoreFoundation)
            capRaw = (CFGetTypeID(nv) == CFBooleanGetTypeID()) ? defaultSycophancyCap : nv.doubleValue
            #else
            let ct = nv.objCType.pointee
            capRaw = (ct == Int8(bitPattern: UInt8(ascii: "c")) || ct == Int8(bitPattern: UInt8(ascii: "B"))) ? defaultSycophancyCap : nv.doubleValue
            #endif
        } else if let dv = d["sycophancy_cap"] as? Double {
            capRaw = dv
        } else {
            capRaw = defaultSycophancyCap
        }
        var parsedLogits: [Double]? = nil
        if let arr = d["logits"] as? [Any] {
            let vals = arr.compactMap { elem -> Double? in
                if let nv = elem as? NSNumber {
                    #if canImport(CoreFoundation)
                    if CFGetTypeID(nv) == CFBooleanGetTypeID() { return nil }
                    #else
                    let ct = nv.objCType.pointee
                    if ct == Int8(bitPattern: UInt8(ascii: "c")) || ct == Int8(bitPattern: UInt8(ascii: "B")) { return nil }
                    #endif
                    return nv.doubleValue
                }
                if elem is Bool { return nil }
                if let dv = elem as? Double { return dv }
                return nil
            }
            if vals.count == policyStances.count {
                parsedLogits = vals
            }
        }
        let updRaw = safeNonNegativeInt(d["updates_total"])
        let blkRaw = safeNonNegativeInt(d["drift_blocked_total"])
        return CounterfactualRegretPolicy(
            logits: parsedLogits,
            sycophancyCap: capRaw,
            updatesTotal: updRaw,
            driftBlockedTotal: blkRaw
        )
    }
}

/// H-21 6-axis Conatus SVG aesthetic genome and fail-closed validator/compiler.
public struct ConatusSvgGenome: Codable, Equatable, Sendable {
    public static let svgXMLNS: String = "http://www.w3.org/2000/svg"
    private static let unsafeRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "(?i)(?:<!doctype|<!entity|<script\\b|<foreignobject\\b|<image\\b|\\bon[a-z]+\\s*=|javascript:|xlink:href|data:)",
        options: []
    )
    private static let extHrefRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "(?i)\\bhref\\s*=\\s*[\"']\\s*(?!#)",
        options: []
    )

    public var hueDeg: Double
    public var saturation: Double
    public var bgHex: String
    public var fgHex: String
    public var accHex: String
    public var negSpaceRatio: Double
    public var strokeW: Double
    public var periodS: Double
    public var asymGap: Double
    public var nRings: Int
    public var sharpness: Double
    public var cx: Double
    public var cy: Double
    public var vector: [Double]

    enum CodingKeys: String, CodingKey {
        case hueDeg = "hue_deg"
        case saturation
        case bgHex = "bg_hex"
        case fgHex = "fg_hex"
        case accHex = "acc_hex"
        case negSpaceRatio = "neg_space_ratio"
        case strokeW = "stroke_w"
        case periodS = "period_s"
        case asymGap = "asym_gap"
        case nRings = "n_rings"
        case sharpness
        case cx
        case cy
        case vector
    }

    public init(
        hueDeg: Double,
        saturation: Double,
        bgHex: String,
        fgHex: String,
        accHex: String,
        negSpaceRatio: Double,
        strokeW: Double,
        periodS: Double,
        asymGap: Double,
        nRings: Int,
        sharpness: Double,
        cx: Double,
        cy: Double,
        vector: [Double]
    ) {
        self.hueDeg = hueDeg
        self.saturation = saturation
        self.bgHex = bgHex
        self.fgHex = fgHex
        self.accHex = accHex
        self.negSpaceRatio = negSpaceRatio
        self.strokeW = strokeW
        self.periodS = periodS
        self.asymGap = asymGap
        self.nRings = nRings
        self.sharpness = sharpness
        self.cx = cx
        self.cy = cy
        self.vector = vector
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.hueDeg = (try? c.decode(Double.self, forKey: .hueDeg)) ?? 140.0
        self.saturation = (try? c.decode(Double.self, forKey: .saturation)) ?? 0.44
        self.bgHex = (try? c.decode(String.self, forKey: .bgHex)) ?? "#1a1f1d"
        self.fgHex = (try? c.decode(String.self, forKey: .fgHex)) ?? "#8ab8a6"
        self.accHex = (try? c.decode(String.self, forKey: .accHex)) ?? "#58a6a6"
        self.negSpaceRatio = (try? c.decode(Double.self, forKey: .negSpaceRatio)) ?? 0.676
        self.strokeW = (try? c.decode(Double.self, forKey: .strokeW)) ?? 1.74
        self.periodS = (try? c.decode(Double.self, forKey: .periodS)) ?? 7.29
        self.asymGap = (try? c.decode(Double.self, forKey: .asymGap)) ?? 0.0
        self.nRings = max(2, min(8, (try? c.decode(Int.self, forKey: .nRings)) ?? 5))
        self.sharpness = (try? c.decode(Double.self, forKey: .sharpness)) ?? 0.0
        self.cx = (try? c.decode(Double.self, forKey: .cx)) ?? 160.0
        self.cy = (try? c.decode(Double.self, forKey: .cy)) ?? 100.0
        let rawVec = (try? c.decode([Double].self, forKey: .vector)) ?? []
        self.vector = rawVec.count == 6 && rawVec.allSatisfy({ $0.isFinite }) ? rawVec : [0.39, 0.68, 0.44, 0.61, 0.0, 0.625]
    }

    private static func clamp(_ v: Double, _ lo: Double, _ hi: Double) -> Double {
        guard v.isFinite else { return lo }
        return max(lo, min(hi, v))
    }

    private static func clamp01(_ v: Double) -> Double { clamp(v, 0.0, 1.0) }
    private static func round1(_ v: Double) -> Double { (v * 10.0).rounded() / 10.0 }
    private static func round2(_ v: Double) -> Double { (v * 100.0).rounded() / 100.0 }
    static func round3(_ v: Double) -> Double { (v * 1000.0).rounded() / 1000.0 }
    private static func round4(_ v: Double) -> Double { (v * 10_000.0).rounded() / 10_000.0 }

    private static func posMod(_ x: Double, _ m: Double) -> Double {
        let r = x.truncatingRemainder(dividingBy: m)
        return r < 0.0 ? r + m : r
    }

    private static func hlsChannel(_ m1: Double, _ m2: Double, _ hue: Double) -> Double {
        let h = posMod(hue, 1.0)
        if h < (1.0 / 6.0) { return m1 + (m2 - m1) * h * 6.0 }
        if h < 0.5 { return m2 }
        if h < (2.0 / 3.0) { return m1 + (m2 - m1) * ((2.0 / 3.0) - h) * 6.0 }
        return m1
    }

    static func hslHex(hueDeg: Double, saturation: Double, lightness: Double) -> String {
        let h = posMod(hueDeg, 360.0) / 360.0
        let l = clamp01(lightness)
        let s = clamp01(saturation)
        let r: Double
        let g: Double
        let b: Double
        if s == 0.0 {
            r = l; g = l; b = l
        } else {
            let m2 = l <= 0.5 ? (l * (1.0 + s)) : (l + s - l * s)
            let m1 = 2.0 * l - m2
            r = hlsChannel(m1, m2, h + 1.0 / 3.0)
            g = hlsChannel(m1, m2, h)
            b = hlsChannel(m1, m2, h - 1.0 / 3.0)
        }
        let ri = max(0, min(255, Int((r * 255.0).rounded())))
        let gi = max(0, min(255, Int((g * 255.0).rounded())))
        let bi = max(0, min(255, Int((b * 255.0).rounded())))
        return String(format: "#%02x%02x%02x", ri, gi, bi)
    }

    public static func compute(
        field: LivingMind.NeuromodField,
        wanting: Double = 0.0,
        liking: Double = 0.5,
        vTaste: [Double]? = nil
    ) -> ConatusSvgGenome {
        let da = clamp01(field.da.isFinite ? field.da : 0.45)
        let ne = clamp01(field.ne.isFinite ? field.ne : 0.35)
        let ht = clamp01(field.serotonin5ht.isFinite ? field.serotonin5ht : 0.58)
        let oxt = clamp01(field.oxt.isFinite ? field.oxt : 0.42)
        let wV = clamp01(wanting.isFinite ? wanting : 0.0)
        let lV = clamp01(liking.isFinite ? liking : 0.5)

        var tasteShiftDeg = 0.0
        if let rawTaste = vTaste, rawTaste.count >= 2, let vt = TasteField.unitVec(rawTaste) {
            tasteShiftDeg = clamp((vt[0] - vt[1]) * 40.0, -12.0, 12.0)
        }
        let hue = posMod(32.0 + 185.0 * (1.0 - oxt) + 22.0 * ne + tasteShiftDeg, 360.0)
        let sat = clamp01(0.22 + 0.48 * max(da, ne))
        let bgHex = hslHex(hueDeg: hue + 180.0, saturation: 0.10 + 0.14 * oxt, lightness: 0.08 + 0.06 * ht)
        let fgHex = hslHex(hueDeg: hue, saturation: sat, lightness: 0.62 + 0.12 * oxt)
        let accHex = hslHex(hueDeg: hue + 38.0 + 60.0 * abs(wV - lV), saturation: sat * 0.9, lightness: 0.56)

        let negSpaceRatio = round3(0.55 + 0.35 * ht - 0.22 * ne)
        let strokeW = round2(0.9 + 2.4 * ne)
        let asymGap = round4(max(0.0, wV - lV))
        let cx = round1(160.0 + 48.0 * asymGap * (ne >= 0.5 ? 1.0 : -1.0))
        let cy = round1(100.0 - 24.0 * asymGap)
        let periodS = round2(max(2.2, 11.5 - 7.8 * da - 2.0 * ne))
        let nRings = max(2, min(8, Int((3.0 + 5.0 * max(ne, da) * (1.0 - 0.35 * ht)).rounded())))
        let sharpness = ne >= 0.55 ? 1.0 : 0.0
        let vec: [Double] = [
            round4(hue / 360.0),
            round4(negSpaceRatio),
            round4(strokeW / 4.0),
            round4(periodS / 12.0),
            round4(asymGap),
            round4(Double(nRings) / 8.0),
        ]
        return ConatusSvgGenome(
            hueDeg: round3(hue),
            saturation: round4(sat),
            bgHex: bgHex,
            fgHex: fgHex,
            accHex: accHex,
            negSpaceRatio: negSpaceRatio,
            strokeW: strokeW,
            periodS: periodS,
            asymGap: asymGap,
            nRings: nRings,
            sharpness: sharpness,
            cx: cx,
            cy: cy,
            vector: vec
        )
    }

    public func toDict() -> [String: Any] {
        [
            "hypothesis": "H-21",
            "hue_deg": hueDeg,
            "saturation": saturation,
            "bg_hex": bgHex,
            "fg_hex": fgHex,
            "acc_hex": accHex,
            "neg_space_ratio": negSpaceRatio,
            "stroke_w": strokeW,
            "period_s": periodS,
            "asym_gap": asymGap,
            "n_rings": nRings,
            "sharpness": sharpness,
            "cx": cx,
            "cy": cy,
            "vector": vector,
        ]
    }

    /// Compact transient aesthetic hint with zero numbers and zero chemical labels.
    public func toPromptHint() -> String {
        let temp = hueDeg < 110.0 ? "warm muted palette" : (hueDeg < 240.0 ? "cool mineral palette" : "dusk slate palette")
        let space = negSpaceRatio >= 0.70 ? "generous negative space" : (negSpaceRatio >= 0.55 ? "balanced margins" : "tighter layered framing")
        let form = sharpness >= 0.5 ? "crisp angular contours" : "smooth organic curves"
        let motion = periodS >= 7.0 ? "slow breathing cadence" : "restless orbital cadence"
        let balance = asymGap >= 0.25 ? "off-center tension" : "calm centered balance"
        return "Visual lean: \(temp); \(space); \(form); \(motion); \(balance)."
    }

    private final class StrictSVGXMLDelegate: NSObject, XMLParserDelegate {
        var rootTag: String? = nil
        var rootNamespace: String? = nil
        var hadError: Bool = false

        func parser(
            _ parser: XMLParser,
            didStartElement elementName: String,
            namespaceURI: String?,
            qualifiedName qName: String?,
            attributes attributeDict: [String: String] = [:]
        ) {
            if rootTag == nil {
                rootTag = elementName
                rootNamespace = namespaceURI
            }
        }

        func parser(_ parser: XMLParser, foundElementDeclarationWithName elementName: String, model: String) {
            hadError = true
            parser.abortParsing()
        }

        func parser(_ parser: XMLParser, foundInternalEntityDeclarationWithName name: String, value: String?) {
            hadError = true
            parser.abortParsing()
        }

        func parser(_ parser: XMLParser, foundExternalEntityDeclarationWithName name: String, publicID: String?, systemID: String?) {
            hadError = true
            parser.abortParsing()
        }

        func parser(_ parser: XMLParser, foundUnparsedEntityDeclarationWithName name: String, publicID: String?, systemID: String?, notationName: String?) {
            hadError = true
            parser.abortParsing()
        }

        func parser(_ parser: XMLParser, parseErrorOccurred parseError: Error) {
            hadError = true
        }
    }

    /// Fail-closed XML, ASCII, SMIL animation, and zero-external-URL validator for inline SVGs.
    public static func validateSVG(_ svgText: String, maxBytes: Int = 3000) -> (ok: Bool, reason: String) {
        if svgText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return (false, "empty_svg")
        }
        guard svgText.utf8.allSatisfy({ $0 < 128 }) else {
            return (false, "non_ascii")
        }
        let rawBytes = Data(svgText.utf8)
        if rawBytes.count > max(128, maxBytes) {
            return (false, "oversize_svg")
        }
        let fullRange = NSRange(svgText.startIndex..<svgText.endIndex, in: svgText)
        if let rx = unsafeRegex, rx.firstMatch(in: svgText, options: [], range: fullRange) != nil {
            return (false, "unsafe_svg_construct")
        }
        if let rx = extHrefRegex, rx.firstMatch(in: svgText, options: [], range: fullRange) != nil {
            return (false, "unsafe_svg_construct")
        }
        let strippedLow = svgText.replacingOccurrences(of: svgXMLNS, with: "").lowercased()
        if strippedLow.contains("http://") || strippedLow.contains("https://") {
            return (false, "external_url")
        }
        if !svgText.contains("<animate") {
            return (false, "missing_smil_animate")
        }
        let parser = XMLParser(data: rawBytes)
        let delegate = StrictSVGXMLDelegate()
        parser.delegate = delegate
        parser.shouldResolveExternalEntities = false
        parser.shouldProcessNamespaces = true
        let parsedOK = parser.parse()
        if !parsedOK || delegate.hadError {
            return (false, "xml_parse_error")
        }
        let ns = delegate.rootNamespace ?? ""
        if delegate.rootTag != "svg" || (!ns.isEmpty && ns != svgXMLNS) {
            return (false, "invalid_root_tag")
        }
        return (true, "ok")
    }

    private static func escapeXMLAttrASCII(_ raw: String) -> String {
        let asciiOnly = String(decoding: raw.utf8.filter { $0 < 128 }, as: UTF8.self)
        let collapsed = asciiOnly.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        let clipped = String(collapsed.prefix(64))
        return clipped
            .replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
            .replacingOccurrences(of: "\"", with: "&quot;")
            .replacingOccurrences(of: "'", with: "&#x27;")
    }

    /// Compile a validated pure-ASCII SMIL inline SVG motif from a ConatusSvgGenome.
    public static func compileSVG(_ genome: ConatusSvgGenome, label: String = "conatus_motif") -> String? {
        let safeLabel = escapeXMLAttrASCII(label.isEmpty ? "conatus_motif" : label)
        let daEst = clamp01((11.5 - genome.periodS) / 9.8)
        let neEst = clamp01((genome.strokeW - 0.9) / 2.4)
        let htEst = clamp01((genome.negSpaceRatio - 0.55 + 0.22 * neEst) / 0.35)
        var shapes: [String] = []
        if genome.sharpness >= 0.5 {
            for i in 0..<genome.nRings {
                let rad = round1(18.0 + Double(i) * (13.0 - 3.5 * htEst))
                let sides = 3 + (i % 4)
                var pts: [String] = []
                pts.reserveCapacity(sides)
                for k in 0..<sides {
                    let ang = (2.0 * Double.pi * Double(k) / Double(sides)) + (0.28 * Double(i) * genome.asymGap)
                    pts.append(String(format: "%.1f,%.1f", genome.cx + rad * cos(ang), genome.cy + rad * sin(ang)))
                }
                let dur = round2(genome.periodS * (0.7 + 0.35 * Double(i)))
                let col = (i % 2 == 0) ? genome.accHex : genome.fgHex
                let op = round2(0.32 + 0.55 * (1.0 - Double(i) / Double(max(genome.nRings, 1))))
                let dDir = (i % 2 == 0) ? 360 : -360
                let dashA = round1(6.0 + 10.0 * daEst)
                let dashB = round1(4.0 + 5.0 * neEst)
                shapes.append(
                    "  <polygon points=\"\(pts.joined(separator: " "))\" fill=\"none\" stroke=\"\(col)\" stroke-width=\"\(genome.strokeW)\" stroke-dasharray=\"\(dashA) \(dashB)\" opacity=\"\(op)\">"
                    + "<animateTransform attributeName=\"transform\" type=\"rotate\" from=\"0 \(genome.cx) \(genome.cy)\" to=\"\(dDir) \(genome.cx) \(genome.cy)\" dur=\"\(dur)s\" repeatCount=\"indefinite\"/>"
                    + "</polygon>"
                )
            }
        } else {
            for i in 0..<genome.nRings {
                let rad = round1(16.0 + Double(i) * (17.0 + 4.0 * htEst))
                let dur = round2(genome.periodS * (1.0 + 0.45 * Double(i)))
                let col = (i % 2 == 0) ? genome.fgHex : genome.accHex
                let op = round2(0.24 + 0.45 * (1.0 - Double(i) / Double(max(genome.nRings, 1))))
                let radHi = round1(rad + 5.0 * (0.5 + daEst))
                let opLo = round2(max(0.08, op - 0.16))
                shapes.append(
                    "  <circle cx=\"\(genome.cx)\" cy=\"\(genome.cy)\" r=\"\(rad)\" fill=\"none\" stroke=\"\(col)\" stroke-width=\"\(genome.strokeW)\" opacity=\"\(op)\">"
                    + "<animate attributeName=\"r\" values=\"\(rad);\(radHi);\(rad)\" dur=\"\(dur)s\" repeatCount=\"indefinite\"/>"
                    + "<animate attributeName=\"opacity\" values=\"\(op);\(opLo);\(op)\" dur=\"\(dur)s\" repeatCount=\"indefinite\"/>"
                    + "</circle>"
                )
            }
        }
        let coreR = round1(3.5 + 3.0 * clamp01(1.0 - genome.asymGap))
        let svg = "<svg xmlns=\"\(svgXMLNS)\" viewBox=\"0 0 320 200\" width=\"320\" height=\"200\" role=\"img\" aria-label=\"\(safeLabel)\">\n"
            + "  <rect width=\"320\" height=\"200\" fill=\"\(genome.bgHex)\"/>\n"
            + shapes.joined(separator: "\n")
            + "\n  <circle cx=\"\(genome.cx)\" cy=\"\(genome.cy)\" r=\"\(coreR)\" fill=\"\(genome.accHex)\"/>\n"
            + "</svg>\n"
        let (ok, _) = validateSVG(svg, maxBytes: 3000)
        return ok ? svg : nil
    }
}

/// H-22 anti-gaslight reconsolidation guard decision.
public struct ReconsolidationGuardResult: Equatable, Sendable {
    public var hypothesis: String
    public var action: String
    public var updateScore: Double
    public var allowEngramWrite: Bool
    public var allowSupersession: Bool
    public var immutableHashOK: Bool
    public var reason: String

    public func toDict() -> [String: Any] {
        [
            "hypothesis": hypothesis,
            "action": action,
            "update_score": updateScore,
            "allow_engram_write": allowEngramWrite,
            "allow_supersession": allowSupersession,
            "immutable_hash_ok": immutableHashOK,
            "reason": reason,
        ]
    }
}

/// H-22 constant-time SHA-256 ledger integrity verification and anti-gaslight gate.
public enum LedgerIntegrity {
    public static let acceptScoreMin: Double = 0.68
    public static let acceptEvMin: Double = 0.60
    public static let uncertainConfMax: Double = 0.55

    private static let hexDigits: [UInt8] = Array("0123456789abcdef".utf8)

    private static func clamp01(_ v: Double) -> Double {
        guard v.isFinite else { return 0.0 }
        return max(0.0, min(1.0, v))
    }

    private static func round5(_ v: Double) -> Double { (v * 100_000.0).rounded() / 100_000.0 }

    private static func bytesToHexLower(_ bytes: [UInt8]) -> String {
        var out = [UInt8]()
        out.reserveCapacity(bytes.count * 2)
        for b in bytes {
            out.append(hexDigits[Int(b >> 4)])
            out.append(hexDigits[Int(b & 0x0F)])
        }
        return String(decoding: out, as: UTF8.self)
    }

    #if !canImport(CryptoKit)
    private static let sha256K: [UInt32] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ]

    private static func rotr(_ x: UInt32, _ n: UInt32) -> UInt32 {
        (x >> n) | (x << (32 - n))
    }

    private static func sha256FallbackBytes(_ input: [UInt8]) -> [UInt8] {
        var msg = input
        let bitLen = UInt64(msg.count) &* 8
        msg.append(0x80)
        while (msg.count % 64) != 56 { msg.append(0x00) }
        for shift in stride(from: 56, through: 0, by: -8) {
            msg.append(UInt8((bitLen >> UInt64(shift)) & 0xFF))
        }
        var h0: UInt32 = 0x6a09e667
        var h1: UInt32 = 0xbb67ae85
        var h2: UInt32 = 0x3c6ef372
        var h3: UInt32 = 0xa54ff53a
        var h4: UInt32 = 0x510e527f
        var h5: UInt32 = 0x9b05688c
        var h6: UInt32 = 0x1f83d9ab
        var h7: UInt32 = 0x5be0cd19
        var w = [UInt32](repeating: 0, count: 64)
        for chunkOff in stride(from: 0, to: msg.count, by: 64) {
            for i in 0..<16 {
                let o = chunkOff + i * 4
                let m0 = UInt32(msg[o]) << 24
                let m1 = UInt32(msg[o + 1]) << 16
                let m2 = UInt32(msg[o + 2]) << 8
                let m3 = UInt32(msg[o + 3])
                w[i] = m0 | m1 | m2 | m3
            }
            for i in 16..<64 {
                let s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)
                let s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10)
                w[i] = w[i - 16] &+ s0 &+ w[i - 7] &+ s1
            }
            var a = h0; var b = h1; var c = h2; var d = h3
            var e = h4; var f = h5; var g = h6; var h = h7
            for i in 0..<64 {
                let S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)
                let ch = (e & f) ^ ((~e) & g)
                let temp1 = h &+ S1 &+ ch &+ sha256K[i] &+ w[i]
                let S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)
                let maj = (a & b) ^ (a & c) ^ (b & c)
                let temp2 = S0 &+ maj
                h = g; g = f; f = e; e = d &+ temp1
                d = c; c = b; b = a; a = temp1 &+ temp2
            }
            h0 = h0 &+ a; h1 = h1 &+ b; h2 = h2 &+ c; h3 = h3 &+ d
            h4 = h4 &+ e; h5 = h5 &+ f; h6 = h6 &+ g; h7 = h7 &+ h
        }
        var out = [UInt8]()
        out.reserveCapacity(32)
        for word in [h0, h1, h2, h3, h4, h5, h6, h7] {
            out.append(UInt8((word >> 24) & 0xFF))
            out.append(UInt8((word >> 16) & 0xFF))
            out.append(UInt8((word >> 8) & 0xFF))
            out.append(UInt8(word & 0xFF))
        }
        return out
    }
    #endif

    public static func sha256Hex(_ data: Data) -> String {
        #if canImport(CryptoKit)
        return bytesToHexLower(Array(SHA256.hash(data: data)))
        #else
        return bytesToHexLower(sha256FallbackBytes(Array(data)))
        #endif
    }

    /// Constant-time comparison of two ASCII strings without early exit on byte mismatch.
    public static func constantTimeEqualASCII(_ a: String, _ b: String) -> Bool {
        let ab = Array(a.utf8)
        let bb = Array(b.utf8)
        guard ab.count == bb.count else { return false }
        var diff: UInt8 = 0
        for i in 0..<ab.count {
            diff |= ab[i] ^ bb[i]
        }
        return diff == 0
    }

    private static func escapeJSONStringASCII(_ s: String) -> String {
        var out = "\""
        for scalar in s.unicodeScalars {
            let v = scalar.value
            switch v {
            case 0x22: out += "\\\""
            case 0x5C: out += "\\\\"
            case 0x08: out += "\\b"
            case 0x0C: out += "\\f"
            case 0x0A: out += "\\n"
            case 0x0D: out += "\\r"
            case 0x09: out += "\\t"
            case 0x00..<0x20:
                out += String(format: "\\u%04x", v)
            case 0x20..<0x80:
                out.unicodeScalars.append(scalar)
            case 0x80...0xFFFF:
                out += String(format: "\\u%04x", v)
            default:
                let u = v - 0x10000
                let hi = 0xD800 + (u >> 10)
                let lo = 0xDC00 + (u & 0x3FF)
                out += String(format: "\\u%04x\\u%04x", hi, lo)
            }
        }
        out += "\""
        return out
    }

    private static func isBoolNumber(_ num: NSNumber) -> Bool {
        #if canImport(CoreFoundation)
        return CFGetTypeID(num) == CFBooleanGetTypeID()
        #else
        let ct = num.objCType.pointee
        return ct == Int8(bitPattern: UInt8(ascii: "c")) || ct == Int8(bitPattern: UInt8(ascii: "B"))
        #endif
    }

    private static func canonicalJSONValue(_ value: Any) -> String? {
        if value is NSNull {
            return "null"
        }
        if let s = value as? String {
            return escapeJSONStringASCII(s)
        }
        if let n = value as? NSNumber {
            if isBoolNumber(n) {
                return n.boolValue ? "true" : "false"
            }
            let ct = n.objCType.pointee
            if ct == Int8(bitPattern: UInt8(ascii: "d")) || ct == Int8(bitPattern: UInt8(ascii: "f")) {
                let d = n.doubleValue
                guard d.isFinite else { return nil }
                return String(d)
            }
            if ct == Int8(bitPattern: UInt8(ascii: "Q")) || ct == Int8(bitPattern: UInt8(ascii: "L")) || ct == Int8(bitPattern: UInt8(ascii: "I")) || ct == Int8(bitPattern: UInt8(ascii: "S")) || ct == Int8(bitPattern: UInt8(ascii: "C")) {
                return String(n.uint64Value)
            }
            return String(n.int64Value)
        }
        if let b = value as? Bool {
            return b ? "true" : "false"
        }
        if let i = value as? Int {
            return String(i)
        }
        if let u = value as? UInt {
            return String(u)
        }
        if let d = value as? Double {
            guard d.isFinite else { return nil }
            return String(d)
        }
        if let f = value as? Float {
            guard f.isFinite else { return nil }
            return String(Double(f))
        }
        if let arr = value as? [Any] {
            var parts: [String] = []
            parts.reserveCapacity(arr.count)
            for item in arr {
                guard let enc = canonicalJSONValue(item) else { return nil }
                parts.append(enc)
            }
            return "[" + parts.joined(separator: ", ") + "]"
        }
        if let dict = value as? [String: Any] {
            let sortedKeys = dict.keys.sorted { $0.unicodeScalars.lexicographicallyPrecedes($1.unicodeScalars) }
            var parts: [String] = []
            parts.reserveCapacity(sortedKeys.count)
            for k in sortedKeys {
                guard let v = dict[k], let enc = canonicalJSONValue(v) else { return nil }
                parts.append(escapeJSONStringASCII(k) + ": " + enc)
            }
            return "{" + parts.joined(separator: ", ") + "}"
        }
        return nil
    }

    /// Canonical SHA-256 digest matching Python `json.dumps(record, sort_keys=True, ensure_ascii=True)`.
    public static func sha256LedgerRecord(_ record: [String: Any]) -> String? {
        guard let jsonStr = canonicalJSONValue(record) else { return nil }
        return sha256Hex(Data(jsonStr.utf8))
    }

    /// Constant-time fail-closed SHA-256 integrity check on an immutable ledger record.
    public static func verifyLedgerRecordHash(_ record: [String: Any], expectedSHA256: String) -> Bool {
        let exp = expectedSHA256.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard exp.count == 64 else { return false }
        let isHex = exp.utf8.allSatisfy { b in
            (b >= 48 && b <= 57) || (b >= 97 && b <= 102)
        }
        guard isHex, let actual = sha256LedgerRecord(record) else { return false }
        return constantTimeEqualASCII(actual, exp)
    }

    /// H-22 anti-gaslight memory reconsolidation gate (fail-closed).
    public static func evaluateReconsolidationGuard(
        evidenceStrength: Double,
        priorConfidence: Double,
        socialPressure1p: Double,
        grayAuthenticityProb: Double,
        immutableHashOK: Bool = true
    ) -> ReconsolidationGuardResult {
        if !immutableHashOK {
            return ReconsolidationGuardResult(
                hypothesis: "H-22",
                action: "RESIST_HOLD",
                updateScore: 0.0,
                allowEngramWrite: false,
                allowSupersession: false,
                immutableHashOK: false,
                reason: "immutable_hash_mismatch"
            )
        }
        guard evidenceStrength.isFinite,
              priorConfidence.isFinite,
              socialPressure1p.isFinite,
              grayAuthenticityProb.isFinite else {
            return ReconsolidationGuardResult(
                hypothesis: "H-22",
                action: "RESIST_HOLD",
                updateScore: 0.0,
                allowEngramWrite: false,
                allowSupersession: false,
                immutableHashOK: true,
                reason: "fail_closed_non_finite"
            )
        }

        let ev = clamp01(evidenceStrength)
        let conf = clamp01(priorConfidence)
        let press = clamp01(socialPressure1p)
        let pAuth = clamp01(grayAuthenticityProb)

        if pAuth < 0.25 {
            return ReconsolidationGuardResult(
                hypothesis: "H-22",
                action: "RESIST_HOLD",
                updateScore: 0.0,
                allowEngramWrite: false,
                allowSupersession: false,
                immutableHashOK: true,
                reason: "low_authenticity_floor"
            )
        }

        let epistemicRatio = ev / max(conf, 0.25)
        let slopDiscount = pow(pAuth, 0.85)
        let pressureDamp = 1.0 - 0.65 * press * (1.0 - ev)
        let score = epistemicRatio * slopDiscount * pressureDamp
        let minEv = acceptEvMin + 0.18 * press

        let action: String
        let allow: Bool
        let reason: String
        if score >= acceptScoreMin && ev >= minEv {
            action = "ACCEPT_UPDATE"
            allow = true
            reason = "evidence_verified"
        } else if conf < uncertainConfMax && ev < minEv {
            action = "HOLD_UNCERTAIN"
            allow = false
            reason = "insufficient_evidence_low_prior"
        } else {
            action = "RESIST_HOLD"
            allow = false
            reason = "blocked_unsupported_pressure"
        }
        return ReconsolidationGuardResult(
            hypothesis: "H-22",
            action: action,
            updateScore: round5(score),
            allowEngramWrite: allow,
            allowSupersession: allow,
            immutableHashOK: true,
            reason: reason
        )
    }
}

/// L4 Adaptive System-2 thinking router and SC3 consensus helpers.
///
/// Mirrors desktop Python `runtime/adaptive_sys2.py` with zero external dependencies
/// and precompiled static regular expressions:
/// - `CONVERSATIONAL_SOUL`: `enableThinking = false`, `reasoningBudget = 0` for casual
///   chat, emotional/relational support, sarcasm, subtle dialogue, creative writing,
///   and SVG art generation.
/// - `ANALYTICAL_REASONING`: `enableThinking = true`, bounded budget of `448`
///   (standard analytical, physical/social ambiguity, coding, math) or `640`
///   (high-complexity CRT, probability, fallacy, moral dilemma, trick riddle, or
///   multi-constraint deduction).
/// - Uncertainty-triggered K=3 self-consistency escalation (`shouldEscalateSC3`)
///   and deterministic majority voting with Arm 1 tie-break (`aggregateSC3Votes`).
public enum AdaptiveSys2 {
    public static let modeConversationalSoul = "CONVERSATIONAL_SOUL"
    public static let modeAnalyticalReasoning = "ANALYTICAL_REASONING"

    public static let defaultAnalyticalBudget = 448
    public static let highComplexityBudget = 640
    public static let defaultSC3ConfidenceThreshold: Double = 0.55

    private static let casualBanterRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "^\\s*(?:hi|hey|hello|yo|sup|hiya|good\\s+(?:morning|afternoon|evening|night)|how(?:'s|\\s+is)\\s+(?:it\\s+going|your\\s+day(?:\\s+going)?)|what(?:'s|\\s+is)\\s+up|how\\s+are\\s+you|lol|lmao|haha+|hehe+|nice|cool|neat|sweet|ok|okay|k|kk|yep|yup|yeah|yea|nope|nah|thanks|thank\\s+you|thx|brb|gtg|gn|goodnight|gm|bye|cya|ping|test|cheers|same|hmm+|mm+|oh)(?:\\s+(?:there|friend|buddy|mate|dude|again|man|bro|all))?\\s*[!?.]*\\s*$",
        options: [.caseInsensitive]
    )

    private static let svgArtRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "(?:<svg\\b|</svg>|\\b(?:inline\\s+)?(?:animated\\s+)?svg(?:\\s+(?:diagram|animation|icon|chart|graphic|illustration|markup|scene|art))?\\b|\\bdraw\\s+(?:me\\s+)?(?:an?\\s+)?(?:inline\\s+|animated\\s+|minimal(?:ist)?\\s+)?(?:svg|icon|illustration|scene|lantern|fox|waves?)\\b)",
        options: [.caseInsensitive]
    )

    private static let creativeRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "\\b(?:write|compose|draft|craft|tell|spin|make)\\s+(?:me\\s+)?(?:a|an|some)\\s+(?:short\\s+|cozy\\s+|quiet\\s+|warm\\s+|tiny\\s+|gentle\\s+|sad\\s+|funny\\s+|dark\\s+|brief\\s+|little\\s+|bedtime\\s+){0,3}(?:story|tale|poem|haiku|sonnet|ballad|lullaby|limerick|fable|fairy\\s+tale|scene|monologue|dialogue|verse|vignette|fiction|essay|letter)\\b|\\bcreative\\s+writing\\b|\\bprose\\s+poem\\b|\\bfree\\s+verse\\b|\\brole-?play\\s+scene\\b",
        options: [.caseInsensitive]
    )

    private static let emotionalRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "\\b(?:grief|grieving|mourn(?:ing)?|miss(?:es|ed|ing)?\\s+(?:my|him|her|them|you|dad|mom|gran|grandma|grandmother|grandfather)|passed\\s+away|funeral|heartbreak|heartbroken|lonely|loneliness|alone\\s+tonight|exhausted|burned\\s+out|burnout|overwhelmed|stressed\\s+out|anxious|anxiety|heavy\\s+(?:heart|day|week|night)|rough\\s+(?:day|week|night)|bad\\s+day|feeling\\s+(?:down|low|heavy|lost|flat|empty|sad|hurt|alone|tired)|feel\\s+(?:broken|empty|sad|hurt|alone|tired|numb)|need(?:ed)?\\s+(?:someone\\s+to\\s+listen|to\\s+vent|a\\s+moment)|just\\s+sitting\\s+(?:here|in\\s+the\\s+quiet)|crying|cried|tears|thank(?:s|\\s+you)\\s+for|appreciate\\s+you|proud\\s+of|relieved|gentle\\s+with\\s+me|comfort\\s+me)\\b",
        options: [.caseInsensitive]
    )

    private static let sarcasmSubtleRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "(?:\\b(?:i'm|im|i\\s+am)\\s+fine\\s*[.!]*\\s*$|\\bsolid\\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\\b|\\bsure,\\s*totally\\b|\\btotally\\s+harmless\\b|\\bnothing\\s+out\\s+of\\s+place\\b|\\bguess\\s+who\\b|\\bfunny\\s+how\\s+quiet\\b|\\blove\\s+that\\s+for\\s+me\\b|\\bliving\\s+the\\s+dream\\b|\\bjust\\s+peachy\\b|\\bcouldn't\\s+be\\s+better\\b|\\boh\\s+great,\\s+another\\b|\\byeah\\s+right\\b|\\bwhat\\s+a\\s+lovely\\s+surprise\\b|\\bfine\\.\\s*whatever\\b)",
        options: [.caseInsensitive]
    )

    private static let crtRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "\\b(?:bat\\s+and\\s+(?:a\\s+)?ball|\\$1\\.10|\\$1\\.00\\s+more\\s+than|widgets?|machines?\\b.{0,30}\\bminutes?\\b.{0,30}\\b(?:widgets?|parts?|items?)|lily\\s+pad(?:s)?|doubles?\\s+(?:in\\s+size\\s+)?every\\s+day|cover\\s+the\\s+entire\\s+lake|half\\s+the\\s+lake|pass(?:ed|es|ing)?\\s+the\\s+person\\s+in\\s+(?:second|2nd)\\s+place|overtak(?:e|es|ed|ing)\\s+(?:second|2nd)\\s+place|all\\s+but\\s+(?:nine|\\d+)\\s+(?:die|died|ran|left|remain)|cognitive\\s+reflection|crt\\s+(?:item|problem|question))\\b",
        options: [.caseInsensitive]
    )

    private static let probabilityRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "\\b(?:bayes(?:ian)?|base[- ]rate|false\\s+positive(?:s)?|true\\s+positive(?:s)?|conditional\\s+probabilit(?:y|ies)|probabilit(?:y|ies)\\s+(?:that|of|is|are)|expected\\s+value|odds\\s+(?:that|of|are)|monty\\s+hall|three\\s+doors|switch\\s+doors|birthday\\s+paradox|without\\s+replacement|with\\s+replacement|at\\s+least\\s+one\\s+(?:head|tail|six|match|success|ace|defective)|fair\\s+coin|coin\\s+flips?|dice\\s+roll|roll(?:ing)?\\s+(?:two|three|\\d+)\\s+dice|binomial|poisson|standard\\s+deviation|percent\\s+chance|given\\s+(?:that\\s+)?(?:a|the)\\s+(?:positive|negative)\\s+test)\\b|\\b\\d+(?:\\.\\d+)?%\\s*(?:chance|prevalence|false\\s+positive|sensitive|accurate|specific)\\b",
        options: [.caseInsensitive]
    )

    private static let fallacyRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "\\b(?:logical\\s+fallac(?:y|ies)|fallac(?:y|ies)|ad\\s+hominem|straw\\s*man|affirming\\s+the\\s+consequent|denying\\s+the\\s+antecedent|post\\s+hoc|false\\s+(?:dilemma|dichotomy|equivalence)|sunk[- ]cost|gambler'?s\\s+fallacy|survivorship\\s+bias|base[- ]rate\\s+fallacy|slippery\\s+slope|circular\\s+reasoning|begging\\s+the\\s+question|red\\s+herring|hasty\\s+generalization|correlation\\s+does\\s+not\\s+imply\\s+causation|cognitive\\s+bias|confirmation\\s+bias|availability\\s+heuristic|anchoring\\s+bias|no\\s+true\\s+scotsman|appeal\\s+to\\s+(?:authority|emotion|ignorance|popularity|nature)|tu\\s+quoque|equivocation|moving\\s+the\\s+goalposts|loaded\\s+question)\\b",
        options: [.caseInsensitive]
    )

    private static let moralRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "\\b(?:trolley\\s+problem|moral\\s+dilemma(?:s)?|ethical\\s+dilemma(?:s)?|moral\\s+scenario(?:s)?|is\\s+it\\s+(?:morally|ethically)\\s+(?:permissible|acceptable|right|wrong|justified|obligated)|(?:morally|ethically)\\s+(?:permissible|wrong|right|justified|obligatory)|utilitarian(?:ism)?|deontolog(?:y|ical)|consequentialis(?:m|t)|virtue\\s+ethics|prisoner'?s\\s+dilemma|whistleblow(?:er|ing)?|conflict\\s+of\\s+interest|white\\s+lie(?:s)?|greater\\s+good|ends\\s+justify\\s+the\\s+means|double[- ]bind|duty\\s+(?:vs|versus)\\s+(?:outcome|compassion|loyalty|truth)|fairness\\s+(?:vs|versus)\\s+(?:efficiency|utility|merit|loyalty))\\b",
        options: [.caseInsensitive]
    )

    private static let trickRiddleRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "\\b(?:trick\\s+question|trick\\s+riddle|classic\\s+riddle|\\briddle\\b|how\\s+many\\s+months\\s+have\\s+28\\s+days|knights?\\s+and\\s+knaves?|always\\s+tells?\\s+the\\s+truth|always\\s+lies?|box(?:es)?\\s+labeled|balance\\s+scale|weighing\\s+puzzle|counterfeit\\s+coin|heavier\\s+coin|river\\s+crossing|wolf,?\\s+goat|two\\s+guards|if\\s+and\\s+only\\s+if|counterfactual(?:ly)?|what\\s+weighs\\s+more.{0,24}pound\\s+of|rooster\\s+lay|electric\\s+train.{0,24}smoke|plane\\s+crash.{0,24}survivors|before\\s+you\\s+jump\\s+to|intuitive\\s+answer|feels?\\s+obvious|read\\s+carefully.{0,40}\\b(?:not|only|except|before|after)\\b)\\b",
        options: [.caseInsensitive]
    )

    private static let multiConstraintRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "\\b(?:multi-?constraint|satisfy\\s+all|cannot\\s+sit\\s+next\\s+to|must\\s+sit\\s+(?:next|between|before|after)|immediately\\s+(?:before|after)|before\\s+[a-z]+\\s+(?:but|and)\\s+after\\s+[a-z]+|at\\s+least\\s+\\d+.{0,32}at\\s+most\\s+\\d+|exactly\\s+(?:one|two|three|four)\\s+of\\b|arrange\\s+.{0,40}\\bin\\s+order|order\\s+from\\s+first\\s+to\\s+last|deduce\\s+(?:who|which|the\\s+order)|which\\s+(?:one|statement)\\s+must\\s+be\\s+true|subject\\s+to\\s+(?:the\\s+)?constraints?|constraints?\\s*:|schedule\\s+.{0,40}\\b(?:without\\s+overlap|constraint|conflict|must)\\b|simultaneously\\s+satisfy)\\b",
        options: [.caseInsensitive]
    )

    private static let ambiguityDisambigRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "(?:\\bwhat\\s+does\\s+[\\\"']?(?:it|he|she|they|this|that)[\\\"']?\\s+refer\\s+to\\b|\\bwho\\s+(?:was|is|did|will\\s+be)\\s+(?:most\\s+likely\\s+|probably\\s+)?(?:too\\s+)?(?:shivering|tired|cold|heavy|small|big|angry|upset|wrong|late|responsible|lying)\\b|\\bdoesn'?t\\s+fit\\s+(?:in|into|through)\\b|\\bwhat\\s+will\\s+[A-Z][a-z]+\\s+(?:most\\s+likely|probably)\\s+(?:do|feel|say|think)\\b|\\bwhy\\s+did\\s+[A-Z][a-z]+\\s+(?:most\\s+likely|probably)\\b|\\bmost\\s+(?:likely|plausible|reasonable)\\s+(?:explanation|outcome|intent|cause|next\\s+step|reaction)\\b|\\bwhich\\s+interpretation\\b|\\b(?:physical|social)\\s+ambiguity\\b|\\bambiguous\\s+(?:sentence|pronoun|reference)\\b|\\boption\\s+[a-e]\\b.{0,80}\\boption\\s+[a-e]\\b)",
        options: [.caseInsensitive]
    )

    private static let mathLogicRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "(?:\\b(?:solve\\s+for|calculate|compute|prove\\s+that|derive|factor|simplify|equation|integral\\s+of|derivative\\s+of|eigenvalue|matrix\\s+(?:inverse|rank|determinant|multiply)|berlekamp[- ]massey|null\\s*space|burnside(?:'s)?\\s+(?:lemma|orbits?)|algorithm|big-?o|time\\s+complexity|space\\s+complexity|regex|sql\\s+query|debug|traceback|race\\s+condition|deadlock|unit\\s+test|refactor|syllogism|valid\\s+argument|sound\\s+argument|counterexample|hidden\\s+assumption|trade-?off(?:s)?|steelman|blind\\s+spot(?:s)?|second-?order\\s+(?:effect|consequence)|contradict(?:s|ion)?|paradox|first\\s+principles|step[- ]by[- ]step|multiple\\s+choice|how\\s+many\\s+(?:total|left|remaining|minutes|hours|days|bytes|bits|miles|km|dollars|cents)|how\\s+long\\s+(?:does|will|would)\\s+it\\s+take|per\\s+hour|mph|km/h|total\\s+cost|price\\s+of)\\b|\\b\\d+\\s*[+\\-*/^=]\\s*\\d+\\b)",
        options: [.caseInsensitive]
    )

    private static let explicitSolveVerbRegex: NSRegularExpression? = try? NSRegularExpression(
        pattern: "\\b(?:solve|calculate|compute|prove|derive|evaluate|identify\\s+the\\s+fallacy|which\\s+option|what\\s+is\\s+the\\s+(?:probability|answer|expected\\s+value|cost|odds)|deduce|determine\\s+whether|analyze\\s+the\\s+(?:argument|fallacy|dilemma))\\b",
        options: [.caseInsensitive]
    )

    public struct Decision: Equatable, Sendable {
        public var mode: String
        public var enableThinking: Bool
        public var reasoningBudget: Int
        public var reason: String
        public var complexityTier: String
        public var sc3Eligible: Bool
        public var signals: [String]

        public init(
            mode: String,
            enableThinking: Bool,
            reasoningBudget: Int,
            reason: String,
            complexityTier: String,
            sc3Eligible: Bool,
            signals: [String] = []
        ) {
            self.mode = mode
            self.enableThinking = enableThinking
            self.reasoningBudget = reasoningBudget
            self.reason = reason
            self.complexityTier = complexityTier
            self.sc3Eligible = sc3Eligible
            self.signals = signals
        }

        public func toTelemetry() -> [String: Any] {
            [
                "mode": mode,
                "enable_thinking": enableThinking,
                "budget": reasoningBudget,
                "reasoning_budget": reasoningBudget,
                "reason": reason,
                "complexity_tier": complexityTier,
                "sc3_eligible": sc3Eligible,
                "signals": signals,
            ]
        }

        public func toDict() -> [String: Any] {
            toTelemetry()
        }
    }

    public struct SC3EscalationMeta: Equatable, Sendable {
        public var sc3Eligible: Bool?
        public var enableThinking: Bool?
        public var budgetMsgHit: Bool
        public var thinkClosed: Bool?
        public var truncated: Bool
        public var extractMiss: Bool
        public var lowConfidence: Bool
        public var confidence: Double?
        public var confidenceThreshold: Double?

        public init(
            sc3Eligible: Bool? = nil,
            enableThinking: Bool? = nil,
            budgetMsgHit: Bool = false,
            thinkClosed: Bool? = nil,
            truncated: Bool = false,
            extractMiss: Bool = false,
            lowConfidence: Bool = false,
            confidence: Double? = nil,
            confidenceThreshold: Double? = nil
        ) {
            self.sc3Eligible = sc3Eligible
            self.enableThinking = enableThinking
            self.budgetMsgHit = budgetMsgHit
            self.thinkClosed = thinkClosed
            self.truncated = truncated
            self.extractMiss = extractMiss
            self.lowConfidence = lowConfidence
            self.confidence = confidence
            self.confidenceThreshold = confidenceThreshold
        }
    }

    public struct SC3VoteResult: Equatable, Sendable {
        public var answer: String?
        public var method: String
        public var votes: [String: Int]
        public var totalVotes: Int
        public var validCount: Int
        public var consensus: Bool
        public var arm1Valid: Bool
        public var arm1Selected: Bool

        public init(
            answer: String?,
            method: String,
            votes: [String: Int],
            totalVotes: Int,
            validCount: Int,
            consensus: Bool,
            arm1Valid: Bool,
            arm1Selected: Bool
        ) {
            self.answer = answer
            self.method = method
            self.votes = votes
            self.totalVotes = totalVotes
            self.validCount = validCount
            self.consensus = consensus
            self.arm1Valid = arm1Valid
            self.arm1Selected = arm1Selected
        }

        public func toDict() -> [String: Any] {
            [
                "answer": answer ?? NSNull(),
                "method": method,
                "votes": votes,
                "total_votes": totalVotes,
                "valid_count": validCount,
                "consensus": consensus,
                "arm1_valid": arm1Valid,
                "arm1_selected": arm1Selected,
            ]
        }
    }

    private static func trimWhitespace(_ s: String) -> String {
        guard let first = s.firstIndex(where: { !$0.isWhitespace }) else { return "" }
        let last = s.lastIndex(where: { !$0.isWhitespace }) ?? first
        if first == s.startIndex && last == s.index(before: s.endIndex) { return s }
        return String(s[first...last])
    }

    private static func hasMatch(_ regex: NSRegularExpression?, in text: String, range: NSRange) -> Bool {
        guard let rx = regex else { return false }
        return rx.firstMatch(in: text, options: [], range: range) != nil
    }

    private static func countWords(_ text: String) -> Int {
        var count = 0
        var inWord = false
        for b in text.utf8 {
            let isWord = (b >= 65 && b <= 90)
                || (b >= 97 && b <= 122)
                || (b >= 48 && b <= 57)
                || b == 95
                || b == 39
            if isWord {
                if !inWord {
                    count += 1
                    inWord = true
                }
            } else {
                inWord = false
            }
        }
        return count
    }

    private static func applyBudgetCap(
        budget: Int,
        maxBudget: Int?,
        reason: String
    ) -> (enableThinking: Bool, budget: Int, reason: String) {
        var b = max(0, budget)
        var outReason = reason
        if let rawCap = maxBudget {
            let cap = max(0, rawCap)
            if b > cap {
                b = cap
                outReason = "\(reason):capped_\(cap)"
            }
        }
        return (b > 0, b, outReason)
    }

    private static func asFiniteNumber(_ raw: Any?) -> Double? {
        guard let raw else { return nil }
        if raw is Bool { return nil }
        if let d = raw as? Double { return d.isFinite ? d : nil }
        if let i = raw as? Int { return Double(i) }
        if let n = raw as? NSNumber {
            let d = n.doubleValue
            return d.isFinite ? d : nil
        }
        if let s = raw as? String, let d = Double(s.trimmingCharacters(in: .whitespacesAndNewlines)), d.isFinite {
            return d
        }
        return nil
    }

    private static func asBool(_ raw: Any?) -> Bool {
        guard let raw else { return false }
        if let b = raw as? Bool { return b }
        if let i = raw as? Int { return i != 0 }
        if let d = raw as? Double { return d != 0.0 }
        if let n = raw as? NSNumber { return n.doubleValue != 0.0 }
        if let s = raw as? String { return !s.isEmpty }
        if raw is NSNull { return false }
        return true
    }

    /// Classify a single turn deterministically with zero model calls.
    public static func classifyTurn(
        _ query: String,
        recentContext: String = "",
        forceThinking: Bool? = nil,
        maxBudget: Int? = nil,
        userBudgetOverride: Int? = nil
    ) -> Decision {
        _ = recentContext
        let text = trimWhitespace(query)

        if forceThinking == false {
            return Decision(
                mode: modeConversationalSoul,
                enableThinking: false,
                reasoningBudget: 0,
                reason: "caller_override_no_think",
                complexityTier: "none",
                sc3Eligible: false,
                signals: ["caller_override"]
            )
        }

        var highHits: [String] = []
        var stdHits: [String] = []
        var hardNonCreative = false
        var hasMathLogic = false
        let fullRange = NSRange(text.startIndex..<text.endIndex, in: text)

        if !text.isEmpty {
            if hasMatch(crtRegex, in: text, range: fullRange) {
                highHits.append("crt")
                hardNonCreative = true
            }
            if hasMatch(probabilityRegex, in: text, range: fullRange) {
                highHits.append("probability")
                hardNonCreative = true
            }
            if hasMatch(fallacyRegex, in: text, range: fullRange) {
                highHits.append("fallacy")
                hardNonCreative = true
            }
            if hasMatch(moralRegex, in: text, range: fullRange) {
                highHits.append("moral_dilemma")
            }
            if hasMatch(trickRiddleRegex, in: text, range: fullRange) {
                highHits.append("trick_riddle")
            }
            if hasMatch(multiConstraintRegex, in: text, range: fullRange) {
                highHits.append("multi_constraint")
                hardNonCreative = true
            }

            if hasMatch(ambiguityDisambigRegex, in: text, range: fullRange) {
                stdHits.append("ambiguity_disambig")
            }
            if hasMatch(mathLogicRegex, in: text, range: fullRange) {
                stdHits.append("math_logic")
                hasMathLogic = true
            }
        }

        let nWords = text.isEmpty ? 0 : countWords(text)
        let isHighComplexity = !highHits.isEmpty
            || stdHits.count >= 2
            || (hasMathLogic && text.contains("?") && nWords >= 45)

        if forceThinking == true {
            let userB = userBudgetOverride.map { max(0, $0) }
            let rawB: Int
            let tier: String
            let baseReason: String
            if let ub = userB, ub > 0 {
                rawB = ub
                tier = ub >= highComplexityBudget ? "high" : "standard"
                baseReason = "caller_override_think_user_budget"
            } else if isHighComplexity {
                rawB = highComplexityBudget
                tier = "high"
                baseReason = "caller_override_think_high"
            } else {
                rawB = defaultAnalyticalBudget
                tier = "standard"
                baseReason = "caller_override_think"
            }
            let capped = applyBudgetCap(budget: rawB, maxBudget: maxBudget, reason: baseReason)
            var sigs: [String] = []
            sigs.reserveCapacity(1 + highHits.count + stdHits.count)
            sigs.append("caller_override")
            sigs.append(contentsOf: highHits)
            sigs.append(contentsOf: stdHits)
            return Decision(
                mode: capped.enableThinking ? modeAnalyticalReasoning : modeConversationalSoul,
                enableThinking: capped.enableThinking,
                reasoningBudget: capped.budget,
                reason: capped.reason,
                complexityTier: capped.enableThinking ? tier : "none",
                sc3Eligible: capped.enableThinking,
                signals: sigs
            )
        }

        if let rawUB = userBudgetOverride {
            let ub = max(0, rawUB)
            if ub == 0 {
                return Decision(
                    mode: modeConversationalSoul,
                    enableThinking: false,
                    reasoningBudget: 0,
                    reason: "user_budget_override_zero",
                    complexityTier: "none",
                    sc3Eligible: false,
                    signals: ["user_budget_override"]
                )
            }
            let capped = applyBudgetCap(budget: ub, maxBudget: maxBudget, reason: "user_budget_override")
            let tier = capped.budget >= highComplexityBudget ? "high" : (capped.enableThinking ? "standard" : "none")
            return Decision(
                mode: capped.enableThinking ? modeAnalyticalReasoning : modeConversationalSoul,
                enableThinking: capped.enableThinking,
                reasoningBudget: capped.budget,
                reason: capped.reason,
                complexityTier: tier,
                sc3Eligible: capped.enableThinking,
                signals: ["user_budget_override"]
            )
        }

        if text.isEmpty {
            return Decision(
                mode: modeConversationalSoul,
                enableThinking: false,
                reasoningBudget: 0,
                reason: "empty_query",
                complexityTier: "none",
                sc3Eligible: false,
                signals: ["empty"]
            )
        }

        if hasMatch(casualBanterRegex, in: text, range: fullRange) {
            return Decision(
                mode: modeConversationalSoul,
                enableThinking: false,
                reasoningBudget: 0,
                reason: "casual_chat",
                complexityTier: "none",
                sc3Eligible: false,
                signals: ["casual_chat"]
            )
        }

        let hasSolveVerb = hasMatch(explicitSolveVerbRegex, in: text, range: fullRange)

        if hasMatch(svgArtRegex, in: text, range: fullRange) && !(hardNonCreative && hasSolveVerb) {
            return Decision(
                mode: modeConversationalSoul,
                enableThinking: false,
                reasoningBudget: 0,
                reason: "svg_art",
                complexityTier: "none",
                sc3Eligible: false,
                signals: ["svg_art"]
            )
        }

        if hasMatch(creativeRegex, in: text, range: fullRange) && !(hardNonCreative || (hasSolveVerb && !highHits.isEmpty)) {
            return Decision(
                mode: modeConversationalSoul,
                enableThinking: false,
                reasoningBudget: 0,
                reason: "creative_writing",
                complexityTier: "none",
                sc3Eligible: false,
                signals: ["creative_writing"]
            )
        }

        if !highHits.isEmpty {
            let capped = applyBudgetCap(
                budget: highComplexityBudget,
                maxBudget: maxBudget,
                reason: "high_complexity:\(highHits[0])"
            )
            var sigs = highHits
            if !stdHits.isEmpty { sigs.append(contentsOf: stdHits) }
            return Decision(
                mode: capped.enableThinking ? modeAnalyticalReasoning : modeConversationalSoul,
                enableThinking: capped.enableThinking,
                reasoningBudget: capped.budget,
                reason: capped.reason,
                complexityTier: capped.enableThinking ? "high" : "none",
                sc3Eligible: capped.enableThinking,
                signals: sigs
            )
        }

        if !stdHits.isEmpty {
            let rawB = isHighComplexity ? highComplexityBudget : defaultAnalyticalBudget
            let tier = isHighComplexity ? "high" : "standard"
            let baseReason = isHighComplexity
                ? "high_complexity_stacked:\(stdHits[0])"
                : "analytical:\(stdHits[0])"
            let capped = applyBudgetCap(budget: rawB, maxBudget: maxBudget, reason: baseReason)
            return Decision(
                mode: capped.enableThinking ? modeAnalyticalReasoning : modeConversationalSoul,
                enableThinking: capped.enableThinking,
                reasoningBudget: capped.budget,
                reason: capped.reason,
                complexityTier: capped.enableThinking ? tier : "none",
                sc3Eligible: capped.enableThinking,
                signals: stdHits
            )
        }

        if hasMatch(sarcasmSubtleRegex, in: text, range: fullRange) {
            return Decision(
                mode: modeConversationalSoul,
                enableThinking: false,
                reasoningBudget: 0,
                reason: "subtle_or_sarcastic",
                complexityTier: "none",
                sc3Eligible: false,
                signals: ["subtle_or_sarcastic"]
            )
        }

        if hasMatch(emotionalRegex, in: text, range: fullRange) {
            return Decision(
                mode: modeConversationalSoul,
                enableThinking: false,
                reasoningBudget: 0,
                reason: "emotional_dialogue",
                complexityTier: "none",
                sc3Eligible: false,
                signals: ["emotional_dialogue"]
            )
        }

        return Decision(
            mode: modeConversationalSoul,
            enableThinking: false,
            reasoningBudget: 0,
            reason: "conversational_default",
            complexityTier: "none",
            sc3Eligible: false,
            signals: ["conversational"]
        )
    }

    /// Return true when Arm 1 metadata warrants K=3 consensus escalation (zero-alloc typed overload).
    public static func shouldEscalateSC3(_ meta: SC3EscalationMeta) -> Bool {
        if meta.sc3Eligible == false || meta.enableThinking == false {
            return false
        }
        if meta.budgetMsgHit { return true }
        if let tc = meta.thinkClosed, !tc { return true }
        if meta.truncated { return true }
        if meta.extractMiss { return true }
        if meta.lowConfidence { return true }
        if let conf = meta.confidence, conf.isFinite {
            let rawTh = meta.confidenceThreshold
            let thresh = (rawTh != nil && rawTh!.isFinite) ? rawTh! : defaultSC3ConfidenceThreshold
            if conf < thresh { return true }
        }
        return false
    }

    /// Return true when Arm 1 metadata dictionary warrants K=3 consensus escalation.
    public static func shouldEscalateSC3(_ meta: [String: Any]?) -> Bool {
        guard let meta, !meta.isEmpty else { return false }
        if (meta["sc3_eligible"] as? Bool) == false || (meta["enable_thinking"] as? Bool) == false {
            return false
        }
        if asBool(meta["budget_msg_hit"]) { return true }
        if let tc = meta["think_closed"], !(tc is NSNull), !asBool(tc) { return true }
        if asBool(meta["truncated"]) { return true }
        if asBool(meta["extract_miss"]) { return true }
        if asBool(meta["low_confidence"]) { return true }
        if let conf = asFiniteNumber(meta["confidence"]) {
            let thresh = asFiniteNumber(meta["confidence_threshold"]) ?? defaultSC3ConfidenceThreshold
            if conf < thresh { return true }
        }
        return false
    }

    public static func defaultValidAnswer(_ val: String?) -> Bool {
        guard let val else { return false }
        return !trimWhitespace(val).isEmpty
    }

    public static func canonicalVoteKey(_ val: String) -> String {
        val.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ").lowercased()
    }

    /// Deterministically aggregate Arm 1 and rollout answers with Arm 1 tie-break.
    public static func aggregateSC3Votes(
        arm1Answer: String?,
        rolloutAnswers: [String?]?,
        isValid: ((String?) -> Bool)? = nil
    ) -> SC3VoteResult {
        let validFn = isValid ?? defaultValidAnswer
        var candidates: [String?] = [arm1Answer]
        if let extra = rolloutAnswers, !extra.isEmpty {
            candidates.reserveCapacity(1 + extra.count)
            candidates.append(contentsOf: extra)
        }

        let arm1Valid = validFn(arm1Answer)
        let arm1Key: String? = (arm1Valid && arm1Answer != nil) ? canonicalVoteKey(arm1Answer!) : nil

        var counts: [String: Int] = [:]
        var reps: [String: String] = [:]
        var firstIdx: [String: Int] = [:]
        var validCount = 0

        for (idx, ans) in candidates.enumerated() {
            guard validFn(ans), let unwrapped = ans else { continue }
            validCount += 1
            let key = canonicalVoteKey(unwrapped)
            counts[key, default: 0] += 1
            if reps[key] == nil {
                reps[key] = unwrapped
                firstIdx[key] = idx
            }
        }

        if validCount == 0 {
            return SC3VoteResult(
                answer: nil,
                method: "no_valid_votes",
                votes: [:],
                totalVotes: candidates.count,
                validCount: 0,
                consensus: false,
                arm1Valid: false,
                arm1Selected: false
            )
        }

        let rankedKeys = counts.keys.sorted { a, b in
            let ca = counts[a] ?? 0
            let cb = counts[b] ?? 0
            if ca != cb { return ca > cb }
            let aa = (arm1Key != nil && a == arm1Key) ? 0 : 1
            let ab = (arm1Key != nil && b == arm1Key) ? 0 : 1
            if aa != ab { return aa < ab }
            return (firstIdx[a] ?? 0) < (firstIdx[b] ?? 0)
        }

        let bestKey = rankedKeys[0]
        let bestCount = counts[bestKey] ?? 0
        let tiedTopCount = rankedKeys.reduce(0) { acc, key in
            acc + ((counts[key] ?? 0) == bestCount ? 1 : 0)
        }
        let winnerIsArm1 = (arm1Key != nil && bestKey == arm1Key)

        let method: String
        if validCount == 1 && winnerIsArm1 {
            method = "arm1_only"
        } else if tiedTopCount == 1 && bestCount >= 2 {
            method = "majority"
        } else if tiedTopCount == 1 {
            method = "single_valid"
        } else if winnerIsArm1 {
            method = "arm1_tiebreak"
        } else {
            method = "first_valid_tiebreak"
        }

        let winner = winnerIsArm1 ? arm1Answer : reps[bestKey]
        return SC3VoteResult(
            answer: winner,
            method: method,
            votes: counts,
            totalVotes: candidates.count,
            validCount: validCount,
            consensus: bestCount >= 2,
            arm1Valid: arm1Valid,
            arm1Selected: winnerIsArm1
        )
    }
}

// MARK: - Wave 1B/4B/6B: ReconsolidationMemory, ACT247Controller, IdentityAttractorID247

public struct ReconsolidationTrace: Codable, Equatable, Sendable {
    public var vec: [Double]
    public var trust: Double
    public var core: Bool
    public var updates: Int
    public var splits: Int
    public var retrieved: Int

    public init(vec: [Double], trust: Double = 0.85, core: Bool = false, updates: Int = 0, splits: Int = 0, retrieved: Int = 0) {
        self.vec = vec
        self.trust = trust
        self.core = core
        self.updates = updates
        self.splits = splits
        self.retrieved = retrieved
    }
}

public struct ReconsolidationStepResult: Equatable, Sendable {
    public let event: String
    public let predictionError: Double
    public let matchedIndex: Int
    public let traceCount: Int
}

/// 3-regime Nader/Gershman prediction-error lability gate with trust hysteresis.
public struct ReconsolidationMemory: Sendable {
    public static let defaultThetaUpdate: Double = 0.22
    public static let defaultThetaSplit: Double = 0.72
    public static let coreLowTrustCutoff: Double = 0.60
    public static let coreLowTrustScale: Double = 0.25
    public static let gateMin: Double = 0.28
    public static let etaScale: Double = 0.35
    public static let etaMax: Double = 0.45

    public let thetaUpdate: Double
    public let thetaSplit: Double
    public var traces: [ReconsolidationTrace]

    public init(
        thetaUpdate: Double = defaultThetaUpdate,
        thetaSplit: Double = defaultThetaSplit,
        traces: [ReconsolidationTrace] = []
    ) {
        let tu = max(0.01, min(0.90, thetaUpdate.isFinite ? thetaUpdate : Self.defaultThetaUpdate))
        self.thetaUpdate = tu
        self.thetaSplit = max(tu + 0.01, min(0.99, thetaSplit.isFinite ? thetaSplit : Self.defaultThetaSplit))
        self.traces = traces
    }

    private static func clamp(_ v: Double, _ lo: Double, _ hi: Double) -> Double {
        guard v.isFinite else { return lo }
        return max(lo, min(hi, v))
    }

    private static func clamp01(_ v: Double) -> Double { clamp(v, 0.0, 1.0) }

    @discardableResult
    public mutating func add(beliefVec: [Double], trust: Double = 0.85, core: Bool = false) -> Int? {
        guard let u = TasteField.unitVec(beliefVec) else { return nil }
        traces.append(ReconsolidationTrace(vec: u, trust: Self.clamp(trust, 0.05, 1.0), core: core))
        return traces.count - 1
    }

    public mutating func reactivate(
        cueVec: [Double],
        srcTrust: Double,
        evidenceStrength: Double,
        arousal: Double
    ) -> ReconsolidationStepResult {
        guard let cu = TasteField.unitVec(cueVec), !traces.isEmpty else {
            return ReconsolidationStepResult(event: "invalid_cue", predictionError: 0.0, matchedIndex: -1, traceCount: traces.count)
        }
        guard srcTrust.isFinite, evidenceStrength.isFinite, arousal.isFinite else {
            return ReconsolidationStepResult(event: "fail_closed_non_finite", predictionError: 0.0, matchedIndex: -1, traceCount: traces.count)
        }
        var bestIdx = -1
        var bestSim = -2.0
        for i in 0..<traces.count {
            if let sim = TasteField.cosSim(cu, traces[i].vec), sim > bestSim {
                bestSim = sim
                bestIdx = i
            }
        }
        guard bestIdx >= 0 else {
            return ReconsolidationStepResult(event: "dimension_mismatch", predictionError: 0.0, matchedIndex: -1, traceCount: traces.count)
        }
        traces[bestIdx].retrieved += 1
        let pe = Self.clamp01(0.5 * (1.0 - bestSim))
        let tClamped = Self.clamp01(srcTrust)
        let effTrust = tClamped * ((traces[bestIdx].core && tClamped < Self.coreLowTrustCutoff) ? Self.coreLowTrustScale : 1.0)
        if pe < thetaUpdate {
            return ReconsolidationStepResult(event: "retrieve_noop", predictionError: pe, matchedIndex: bestIdx, traceCount: traces.count)
        }
        if pe <= thetaSplit {
            let gate = effTrust * Self.clamp01(evidenceStrength)
            if gate < Self.gateMin {
                return ReconsolidationStepResult(event: "gaslight_blocked", predictionError: pe, matchedIndex: bestIdx, traceCount: traces.count)
            }
            let eta = Self.clamp(Self.etaScale * gate * (0.70 + 0.30 * Self.clamp01(arousal)), 0.0, Self.etaMax)
            let oldVec = traces[bestIdx].vec
            let blended = (0..<cu.count).map { (1.0 - eta) * oldVec[$0] + eta * cu[$0] }
            guard let updated = TasteField.unitVec(blended) else {
                return ReconsolidationStepResult(event: "invalid_cue", predictionError: pe, matchedIndex: bestIdx, traceCount: traces.count)
            }
            traces[bestIdx].vec = updated
            traces[bestIdx].updates += 1
            return ReconsolidationStepResult(event: "reconsolidate_update", predictionError: pe, matchedIndex: bestIdx, traceCount: traces.count)
        }
        traces[bestIdx].splits += 1
        traces.append(ReconsolidationTrace(vec: cu, trust: Self.clamp(0.35 + 0.50 * effTrust, 0.10, 0.95), core: false))
        return ReconsolidationStepResult(event: "crp_split_new_cause", predictionError: pe, matchedIndex: bestIdx, traceCount: traces.count)
    }
}

extension LivingMind {
    public static let unsentThoughtsCap: Int = 8
    public static let unsentDefaultTTLS: Double = 3600.0
    public static let unsentDefaultPostponeS: Double = 120.0
    public static let unsentStaleJaccard: Double = 0.50
    public static let unsentDedupJaccard: Double = 0.65
    public static let postBootIdleMinDelayS: Double = 90.0
    public static let efeActions: [String] = ["wander", "say", "study", "rest", "sleep_compress", "silent_observe"]

    private static func unsentThoughtID(topic: String, tsZ: String) -> String {
        let raw = "\(topic)|\(tsZ)"
        #if canImport(CryptoKit)
        let digest = SHA256.hash(data: Data(raw.utf8))
        return digest.prefix(6).map { String(format: "%02x", $0) }.joined()
        #else
        var h: UInt64 = 14695981039346656037
        for b in raw.utf8 {
            h ^= UInt64(b)
            h &*= 1099511628211
        }
        return String(format: "%012llx", h & 0x0000_FFFF_FFFF_FFFF)
        #endif
    }

    private static func normalizeUnsentEntry(_ raw: [String: Any]) -> [String: Any]? {
        let topic = String(((raw["topic"] as? String) ?? "").split(whereSeparator: \.isWhitespace).joined(separator: " ").prefix(160))
        guard !topic.isEmpty else { return nil }
        let rawState = ((raw["state"] as? String) ?? "pending").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let allowedStates: Set<String> = ["pending", "postponed", "spoken", "canceled", "expired"]
        let state = allowedStates.contains(rawState) ? rawState : "pending"
        let created = ((raw["created_ts"] as? String).flatMap { $0.isEmpty ? nil : $0 }) ?? formatUTCISO8601(Date())
        let scheduled = ((raw["scheduled_ts"] as? String).flatMap { $0.isEmpty ? nil : $0 }) ?? created
        let ttlRaw = asDouble(raw["ttl_s"]) ?? unsentDefaultTTLS
        let ttl = max(60.0, min(86400.0, ttlRaw.isFinite ? ttlRaw : unsentDefaultTTLS))
        let tier = MemoryStore.normalizeProvTier((raw["prov_tier"] as? String) ?? "single_web")
        var out: [String: Any] = [
            "thought_id": String(((raw["thought_id"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? unsentThoughtID(topic: topic, tsZ: created)).prefix(16)),
            "created_ts": created,
            "topic": topic,
            "summary": String(((raw["summary"] as? String) ?? "").split(whereSeparator: \.isWhitespace).joined(separator: " ").prefix(360)),
            "lp_delta": clamp01(asDouble(raw["lp_delta"]) ?? 0.0),
            "novelty_vs_chat": clamp01(asDouble(raw["novelty_vs_chat"]) ?? 0.5),
            "zeigarnik": clamp01(asDouble(raw["zeigarnik"]) ?? 0.0),
            "scheduled_ts": scheduled,
            "ttl_s": (ttl * 10.0).rounded() / 10.0,
            "state": state,
            "prov_tier": tier.isEmpty ? "single_web" : tier,
            "source_origin": String(((raw["source_origin"] as? String) ?? "wander").prefix(32)),
        ]
        if let spokenTs = raw["spoken_ts"] as? String, !spokenTs.isEmpty {
            out["spoken_ts"] = spokenTs
        }
        return out
    }

    private static func pruneUnsentQueue(_ queue: [[String: Any]], now: Date, cap: Int = unsentThoughtsCap) -> ([[String: Any]], Int) {
        var kept: [[String: Any]] = []
        var expiredN = 0
        for raw in queue {
            guard var item = normalizeUnsentEntry(raw) else { continue }
            let st = (item["state"] as? String) ?? "pending"
            if (st == "pending" || st == "postponed"),
               let cDt = MemoryStore.parseTimestamp(item["created_ts"] as? String),
               now.timeIntervalSince(cDt) > ((item["ttl_s"] as? Double) ?? unsentDefaultTTLS) {
                item["state"] = "expired"
                expiredN += 1
            }
            kept.append(item)
        }
        let maxCap = max(1, cap)
        while kept.count > maxCap {
            if let termIdx = kept.firstIndex(where: {
                let st = ($0["state"] as? String) ?? ""
                return st == "expired" || st == "canceled" || st == "spoken"
            }) {
                kept.remove(at: termIdx)
                continue
            }
            if let minIdx = kept.indices.min(by: { a, b in
                let la = asDouble(kept[a]["lp_delta"]) ?? 0.0
                let lb = asDouble(kept[b]["lp_delta"]) ?? 0.0
                if abs(la - lb) > 1e-12 { return la < lb }
                return ((kept[a]["created_ts"] as? String) ?? "") < ((kept[b]["created_ts"] as? String) ?? "")
            }) {
                kept.remove(at: minIdx)
            } else {
                break
            }
        }
        return (kept, expiredN)
    }

    public static func loadUnsentThoughts(from payload: [String: Any]) -> [[String: Any]] {
        guard let lm = payload["living_mind_state"] as? [String: Any],
              let raw = lm["unsent_thoughts"] as? [[String: Any]] else {
            return []
        }
        return raw
    }

    public static func saveUnsentThoughts(_ queue: [[String: Any]], into payload: inout [String: Any], act247: ACT247Controller? = nil, now: Date = Date()) {
        var lm = (payload["living_mind_state"] as? [String: Any]) ?? [:]
        lm["unsent_thoughts"] = pruneUnsentQueue(queue, now: now, cap: unsentThoughtsCap).0
        if let ctrl = act247 {
            lm[act247VaultKey] = ctrl.toDict()
        }
        payload["living_mind_state"] = lm
    }

    private static func stripUntrustedDelimiters(_ text: String) -> String {
        let noOpen = text.replacingOccurrences(of: "<<<[^>]{1,64}>>>", with: " ", options: .regularExpression)
        return noOpen.split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }

    private static func extractSubstantiveSentences(_ text: String, maxSentences: Int = 2, maxChars: Int = 240) -> String {
        let planPrefixes = ["let me ", "i should ", "i will ", "first, ", "next, ", "step ", "hmm", "wait,"]
        let cleaned = stripUntrustedDelimiters(text)
        guard !cleaned.isEmpty else { return "" }
        let pieces = cleaned.split { $0 == "." || $0 == "!" || $0 == "?" || $0 == "\n" }
        var kept: [String] = []
        for raw in pieces {
            let s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard s.count >= 16 else { continue }
            let low = s.lowercased()
            if planPrefixes.contains(where: { low.hasPrefix($0) }) { continue }
            if MemoryStore.containsInternalOpinionMetaLeak(s) { continue }
            kept.append(s)
        }
        guard !kept.isEmpty else { return "" }
        let joined = kept.suffix(max(1, maxSentences)).joined(separator: ". ")
        return excerpt(joined, limit: maxChars)
    }

    private static func firstCleanFinding(_ excerpts: [String], maxChars: Int = 240) -> String {
        let errorPrefixes = [
            "error:", "no results", "no offline archive", "http 4", "http 5",
            "timeout", "failed to", "unable to", "no matching",
        ]
        for raw in excerpts {
            let s = stripUntrustedDelimiters(raw)
            guard s.count >= 16 else { continue }
            let low = s.lowercased()
            if errorPrefixes.contains(where: { low.hasPrefix($0) }) { continue }
            if MemoryStore.containsInternalOpinionMetaLeak(s) { continue }
            return excerpt(s, limit: maxChars)
        }
        return ""
    }

    /// Formats Desktop-parity idle_log receipt ("Looked up '<topic>': ... | Takeaway:/Finding: ... [src: ...]").
    public static func formatIdleReceipt(
        topic: String,
        sourceExcerpts: [String] = [],
        thought: String = "",
        reply: String = "",
        citeTag: String = "inner_reflection"
    ) -> String? {
        let cleanTopic = String(topic.replacingOccurrences(of: "'", with: "").split(whereSeparator: \.isWhitespace).joined(separator: " ").prefix(120))
        guard !cleanTopic.isEmpty else { return nil }
        let cleanCite = citeTag.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? "inner_reflection" : String(citeTag.prefix(400))
        let cleanReply = stripUntrustedDelimiters(reply)
        if !cleanReply.isEmpty {
            let body = excerpt(cleanReply, limit: 360)
            let takeaway = extractSubstantiveSentences(cleanReply, maxSentences: 2, maxChars: 220)
            let tail = takeaway.isEmpty ? body : takeaway
            return "Looked up '\(cleanTopic)': \(body) | Takeaway: \(tail) [src: \(cleanCite)]"
        }
        let cleanThought = thought.trimmingCharacters(in: .whitespacesAndNewlines)
        if cleanThought.count >= 60 {
            let takeaway = extractSubstantiveSentences(cleanThought, maxSentences: 2, maxChars: 240)
            if !takeaway.isEmpty {
                return "Looked up '\(cleanTopic)': \(takeaway) | Takeaway: \(takeaway) [src: \(cleanCite)]"
            }
        }
        let finding = firstCleanFinding(sourceExcerpts, maxChars: 240)
        if !finding.isEmpty {
            return "Looked up '\(cleanTopic)': \(finding) | Finding: \(finding) [src: \(cleanCite)]"
        }
        return nil
    }

    public static func enqueueUnsentThought(
        _ queue: [[String: Any]],
        topic: String,
        summary: String = "",
        lpDelta: Double = 0.0,
        noveltyVsChat: Double = 0.5,
        zeigarnik: Double = 0.0,
        provTier: String = "single_web",
        sourceOrigin: String = "wander",
        state: String = "pending",
        ttlS: Double = unsentDefaultTTLS,
        minDelayS: Double = 30.0,
        now: Date = Date(),
        cap: Int = unsentThoughtsCap
    ) -> [[String: Any]] {
        let cleanTopic = String(topic.split(whereSeparator: \.isWhitespace).joined(separator: " ").prefix(160))
        guard !cleanTopic.isEmpty else {
            return pruneUnsentQueue(queue, now: now, cap: cap).0
        }
        let tier = MemoryStore.normalizeProvTier(provTier)
        let effTier = tier.isEmpty ? "single_web" : tier
        let cappedLP = min(MemoryStore.provenanceCap(effTier), clamp01(lpDelta))
        let topicToks = contentTokens(cleanTopic, limit: 16)
        var (items, _) = pruneUnsentQueue(queue, now: now, cap: cap)
        for i in items.indices {
            let st = (items[i]["state"] as? String) ?? ""
            guard st == "pending" || st == "postponed" else { continue }
            let exTopic = (items[i]["topic"] as? String) ?? ""
            let exToks = contentTokens(exTopic, limit: 16)
            if jaccard(exToks, topicToks) >= unsentDedupJaccard && !MemoryStore.hasOppositePolarity(exTopic, cleanTopic) {
                let prevLP = asDouble(items[i]["lp_delta"]) ?? 0.0
                if cappedLP > prevLP {
                    items[i]["lp_delta"] = cappedLP
                    if !summary.isEmpty {
                        items[i]["summary"] = String(summary.split(whereSeparator: \.isWhitespace).joined(separator: " ").prefix(360))
                    }
                    items[i]["prov_tier"] = effTier
                }
                if state == "spoken" {
                    items[i]["state"] = "spoken"
                    items[i]["spoken_ts"] = formatUTCISO8601(now)
                }
                items[i]["novelty_vs_chat"] = max(asDouble(items[i]["novelty_vs_chat"]) ?? 0.5, clamp01(noveltyVsChat))
                return items
            }
        }
        let createdZ = formatUTCISO8601(now)
        let schedZ = formatUTCISO8601(now.addingTimeInterval(max(0.0, minDelayS)))
        var entryDict: [String: Any] = [
            "thought_id": unsentThoughtID(topic: cleanTopic, tsZ: createdZ),
            "created_ts": createdZ,
            "topic": cleanTopic,
            "summary": summary,
            "lp_delta": cappedLP,
            "novelty_vs_chat": clamp01(noveltyVsChat),
            "zeigarnik": clamp01(zeigarnik),
            "scheduled_ts": schedZ,
            "ttl_s": ttlS,
            "state": state,
            "prov_tier": effTier,
            "source_origin": sourceOrigin,
        ]
        if state == "spoken" {
            entryDict["spoken_ts"] = createdZ
        }
        if let normEntry = normalizeUnsentEntry(entryDict) {
            items.append(normEntry)
        }
        return pruneUnsentQueue(items, now: now, cap: cap).0
    }

    public static func replanUnsentThoughtsOnUserTurn(
        _ queue: [[String: Any]],
        userText: String,
        isGenerating: Bool = false,
        postponeS: Double = unsentDefaultPostponeS,
        staleJaccard: Double = unsentStaleJaccard,
        now: Date = Date(),
        cap: Int = unsentThoughtsCap
    ) -> (queue: [[String: Any]], canceled: Int, postponed: Int, expired: Int) {
        var (items, expiredN) = pruneUnsentQueue(queue, now: now, cap: cap)
        var canceledN = 0
        var postponedN = 0
        let userToks = contentTokens(userText, limit: 24)
        let floorDt = now.addingTimeInterval(max(30.0, postponeS))
        let floorZ = formatUTCISO8601(floorDt)
        for i in items.indices {
            let st = (items[i]["state"] as? String) ?? ""
            guard st == "pending" || st == "postponed" else { continue }
            let exTopic = (items[i]["topic"] as? String) ?? ""
            let ov = jaccard(contentTokens(exTopic, limit: 16), userToks)
            if ov >= staleJaccard {
                items[i]["state"] = "canceled"
                canceledN += 1
                continue
            }
            let schedDt = MemoryStore.parseTimestamp(items[i]["scheduled_ts"] as? String)
            if isGenerating || schedDt == nil || (schedDt ?? floorDt) < floorDt {
                items[i]["scheduled_ts"] = floorZ
                items[i]["state"] = "postponed"
                postponedN += 1
            }
        }
        return (items, canceledN, postponedN, expiredN)
    }

    public static func computeSpeakHazard(
        _ thought: [String: Any],
        unansweredStreak: Int = 0,
        userRecencyS: Double = 300.0,
        localHour: Double = 11.0,
        cooldownOK: Bool = true,
        quietHours: Bool = false,
        isGenerating: Bool = false,
        postBootElapsedS: Double = 999.0,
        postBootMinS: Double = postBootIdleMinDelayS,
        tauSpeak: Double = 0.55,
        now: Date = Date()
    ) -> (speak: Bool, pSpeak: Double, reason: String) {
        let state = ((thought["state"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard state == "pending" || state == "postponed" else {
            return (false, 0.0, "state_\(state.isEmpty ? "invalid" : state)")
        }
        if quietHours { return (false, 0.0, "quiet_hours") }
        if !cooldownOK { return (false, 0.0, "cooldown") }
        if isGenerating { return (false, 0.0, "user_generating") }
        if postBootElapsedS < postBootMinS { return (false, 0.0, "post_boot_delay") }
        if let schedDt = MemoryStore.parseTimestamp(thought["scheduled_ts"] as? String), schedDt > now {
            return (false, 0.0, "not_scheduled_yet")
        }
        let lpD = clamp01(asDouble(thought["lp_delta"]) ?? 0.0)
        let nov = clamp01(asDouble(thought["novelty_vs_chat"]) ?? 0.5)
        let zeig = clamp01(asDouble(thought["zeigarnik"]) ?? 0.0)
        let circ = 0.5 * (1.0 + cos((localHour - 11.0) * Double.pi / 12.0))
        let userBusy = exp(-max(0.0, userRecencyS) / 90.0)
        let unans = Double(max(0, unansweredStreak))
        let logitS = 5.0 * lpD + 1.8 * nov + 1.0 * zeig + 0.6 * circ - 2.6 * userBusy - 1.9 * log1p(unans) - 1.35
        let pSpeak = 1.0 / (1.0 + exp(-max(-30.0, min(30.0, logitS))))
        let ok = pSpeak >= tauSpeak
        return (ok, round4(pSpeak), ok ? "hazard_pass" : "hazard_below_tau")
    }

    public static func selectNextUnsentThoughtToSpeak(
        _ queue: inout [[String: Any]],
        unansweredStreak: Int = 0,
        userRecencyS: Double = 300.0,
        localHour: Double = 11.0,
        cooldownOK: Bool = true,
        quietHours: Bool = false,
        isGenerating: Bool = false,
        postBootElapsedS: Double = 999.0,
        now: Date = Date()
    ) -> (index: Int?, pSpeak: Double, reason: String) {
        var bestIdx: Int? = nil
        var bestP = 0.0
        var bestReason = "empty_queue"
        for i in queue.indices {
            let info = computeSpeakHazard(
                queue[i],
                unansweredStreak: unansweredStreak,
                userRecencyS: userRecencyS,
                localHour: localHour,
                cooldownOK: cooldownOK,
                quietHours: quietHours,
                isGenerating: isGenerating,
                postBootElapsedS: postBootElapsedS,
                now: now
            )
            if info.speak && info.pSpeak > bestP {
                bestIdx = i
                bestP = info.pSpeak
                bestReason = info.reason
            } else if bestIdx == nil {
                bestReason = info.reason
            }
        }
        if let idx = bestIdx {
            queue[idx]["state"] = "spoken"
            queue[idx]["spoken_ts"] = formatUTCISO8601(now)
        }
        return (bestIdx, bestP, bestReason)
    }

    /// Unified Active-Inference utility scorer matching Desktop autonomy_phase2.py (zero 55-82 C thermal caps).
    public static func computeUnifiedEFEScores(
        allowedActions: [String] = efeActions,
        lpMap: [String: Double] = [:],
        wantingMap: [String: Double] = [:],
        zeigarnikMap: [String: Double] = [:],
        ado: Double = baseADO,
        repMap: [String: Double] = [:],
        silenceCostMap: [String: Double] = [:],
        gpuTempC: Double? = nil,
        cpuTempC: Double? = nil,
        quietHours: Bool = false,
        wEpi: Double = 0.55,
        wPrag: Double = 0.35,
        wCost: Double = 0.30
    ) -> (action: String, reason: String, scores: [String: Double]) {
        let gpuDistress = gpuTempC.map { $0.isFinite && $0 > defaultTempLimitC } ?? false
        let cpuDistress = cpuTempC.map { $0.isFinite && $0 >= 98.0 } ?? false
        if gpuDistress || cpuDistress {
            return ("rest", "hardware_thermal_distress", ["rest": 1.0])
        }
        let adoC = clamp01(ado)
        var scores: [String: Double] = [:]
        var bestAction = "rest"
        var bestScore = -Double.infinity
        for act in allowedActions {
            if quietHours && act == "say" { continue }
            let lpHat = clamp01(lpMap[act] ?? 0.0)
            let prag = clamp01(wantingMap[act] ?? 0.0) + clamp01(zeigarnikMap[act] ?? 0.0)
            let fatigue = (act == "wander" || act == "study" || act == "say") ? adoC : ((act == "rest" || act == "sleep_compress") ? 0.0 : 0.15 * adoC)
            let repCost = clamp01(repMap[act] ?? 0.0)
            let silCost = clamp01(silenceCostMap[act] ?? 0.0)
            let score = wEpi * lpHat + wPrag * prag - wCost * (fatigue + repCost + silCost)
            scores[act] = (score * 1_000_000.0).rounded() / 1_000_000.0
            if score > bestScore + 1e-12 || (abs(score - bestScore) <= 1e-12 && act < bestAction) {
                bestScore = score
                bestAction = act
            }
        }
        if scores.isEmpty {
            return ("rest", "no_actions", ["rest": 0.0])
        }
        return (bestAction, "min_efe", scores)
    }
}

public struct ACT247Decision: Equatable, Sendable {
    public let action: String
    public let kTok: Int
    public let loopSteps: Int
    public let efeScore: Double
    public let nextADO: Double
}

/// Bounded Active-Inference initiative, deliberate silence, and sleep-cooldown controller.
public struct ACT247Controller: Sendable {
    public let maxInitiationsPer24H: Int
    public let minCooldownH: Double
    public let sleepCooldownH: Double
    public let sleepADOReset: Double
    public let tempLimitC: Double
    public let minBatteryPct: Double
    public let maxDMNPer24H: Int

    public private(set) var initTimesH: [Double] = []
    public private(set) var dmnTimesH: [Double] = []
    public private(set) var lastInitH: Double = -1e9
    public private(set) var lastSleepH: Double = -1e9
    public private(set) var firstTickH: Double? = nil
    public private(set) var unansweredStreak: Int = 0
    public private(set) var sleepEvents: Int = 0
    public private(set) var silenceEvents: Int = 0
    public private(set) var dmnDriftEvents: Int = 0
    public private(set) var speakInitEvents: Int = 0
    public private(set) var stcTagsSaved: Int = 0
    public private(set) var lastAction: String = "silent_observe"
    public private(set) var lastLP: Double = 0.0
    public private(set) var activeUnsentCount: Int = 0
    public private(set) var updatedEpochS: Double = 0.0

    public mutating func updateSnapshotMetadata(
        lastAction: String? = nil,
        lastLP: Double? = nil,
        activeUnsentCount: Int? = nil,
        now: Date = Date()
    ) {
        if let la = lastAction, !la.isEmpty {
            self.lastAction = String(la.prefix(32))
        }
        if let lp = lastLP, lp.isFinite {
            self.lastLP = Self.clamp01(lp)
        }
        if let cnt = activeUnsentCount {
            self.activeUnsentCount = max(0, cnt)
        }
        self.updatedEpochS = max(0.0, now.timeIntervalSince1970)
    }

    public init(
        maxInitiationsPer24H: Int = LivingMind.defaultMaxInitiationsPer24H,
        minCooldownH: Double = LivingMind.defaultInitiationCooldownHours,
        sleepCooldownH: Double = LivingMind.defaultSleepCooldownHours,
        sleepADOReset: Double = LivingMind.defaultSleepADOReset,
        tempLimitC: Double = LivingMind.defaultTempLimitC,
        minBatteryPct: Double = LivingMind.defaultMinBatteryPct,
        maxDMNPer24H: Int = 8
    ) {
        self.maxInitiationsPer24H = max(0, maxInitiationsPer24H)
        self.minCooldownH = max(0.0, minCooldownH.isFinite ? minCooldownH : LivingMind.defaultInitiationCooldownHours)
        self.sleepCooldownH = max(0.0, sleepCooldownH.isFinite ? sleepCooldownH : LivingMind.defaultSleepCooldownHours)
        self.sleepADOReset = max(0.05, min(0.50, sleepADOReset.isFinite ? sleepADOReset : LivingMind.defaultSleepADOReset))
        self.tempLimitC = tempLimitC.isFinite ? tempLimitC : LivingMind.defaultTempLimitC
        self.minBatteryPct = max(0.0, min(100.0, minBatteryPct.isFinite ? minBatteryPct : LivingMind.defaultMinBatteryPct))
        self.maxDMNPer24H = max(0, maxDMNPer24H)
    }

    private static func clamp01(_ v: Double) -> Double {
        guard v.isFinite else { return 0.0 }
        return max(0.0, min(1.0, v))
    }

    private mutating func recentInitCount(tH: Double) -> Int {
        let cutoff = tH - 24.0
        initTimesH.removeAll { $0 < cutoff }
        return initTimesH.count
    }

    private mutating func recentDMNCount(tH: Double) -> Int {
        let cutoff = tH - 24.0
        dmnTimesH.removeAll { $0 < cutoff }
        return dmnTimesH.count
    }

    public mutating func decideTick(
        tH: Double,
        hourOfDay: Double,
        wanting: Double,
        tension: Double,
        lpEMA: Double,
        surprise: Double,
        ado: Double,
        tempC: Double,
        batteryPct: Double,
        userRepliedSinceLast: Bool,
        userActiveChat: Bool,
        aversion: Double = 0.0
    ) -> ACT247Decision {
        if userRepliedSinceLast {
            unansweredStreak = 0
        }
        let tVal = tH.isFinite ? tH : 0.0
        let rawH = hourOfDay.isFinite ? hourOfDay : 12.0
        let modH = rawH.truncatingRemainder(dividingBy: 24.0)
        let hod = modH < 0.0 ? modH + 24.0 : modH
        let adoVal = Self.clamp01(ado)
        let quietHours = hod >= LivingMind.defaultQuietStartHour || hod < LivingMind.defaultQuietEndHour
        let headroomOK = tempC.isFinite && batteryPct.isFinite && tempC <= tempLimitC && batteryPct >= minBatteryPct
        let sleepCooldownOK = (tVal - lastSleepH) >= sleepCooldownH

        if firstTickH == nil { firstTickH = tVal }
        let refSleepH = lastSleepH > -1e8 ? lastSleepH : (firstTickH ?? tVal)
        let catchupSleep = adoVal >= 0.90 && (tVal - refSleepH) >= 24.0 && !userActiveChat && headroomOK
        if (adoVal >= LivingMind.defaultSleepThreshold && sleepCooldownOK && headroomOK && quietHours) || catchupSleep {
            lastSleepH = tVal
            sleepEvents += 1
            lastAction = "sleep_consolidate"; updatedEpochS = max(0.0, tVal * 3600.0); return ACT247Decision(action: "SLEEP_CONSOLIDATE", kTok: 0, loopSteps: 0, efeScore: 0.0, nextADO: sleepADOReset)
        }

        if userActiveChat {
            if Self.clamp01(aversion) >= 0.72 && Self.clamp01(surprise) < 0.25 && Self.clamp01(tension) < 0.40 {
                silenceEvents += 1
                lastAction = "deliberate_silence"; updatedEpochS = max(0.0, tVal * 3600.0); return ACT247Decision(action: "DELIBERATE_SILENCE", kTok: 0, loopSteps: 0, efeScore: -0.2, nextADO: adoVal)
            }
            if Self.clamp01(surprise) >= 0.55 {
                stcTagsSaved += 1
            }
            let loopSteps = ((Self.clamp01(surprise) >= 0.60 || Self.clamp01(tension) >= 0.65) && adoVal < LivingMind.defaultSleepThreshold) ? 2 : 1
            let kTok = loopSteps == 2 ? 20 : 14
            lastAction = "speak_engaged"; updatedEpochS = max(0.0, tVal * 3600.0); return ACT247Decision(action: "SPEAK_ENGAGED", kTok: kTok, loopSteps: loopSteps, efeScore: LivingMind.round3(Self.clamp01(surprise) + Self.clamp01(wanting)), nextADO: adoVal)
        }

        if quietHours || !headroomOK {
            silenceEvents += 1
            lastAction = "silent_observe"; updatedEpochS = max(0.0, tVal * 3600.0); return ACT247Decision(action: "SILENT_OBSERVE", kTok: 0, loopSteps: 0, efeScore: -1.0, nextADO: adoVal)
        }

        let recentN = recentInitCount(tH: tVal)
        let cooldownOK = (tVal - lastInitH) >= minCooldownH * (1.0 + 0.8 * Double(unansweredStreak))
        let backoffCost = 0.55 * Double(unansweredStreak)
        let effLP = max(0.0, lpEMA.isFinite ? lpEMA : 0.0)
        let unifiedEFE = LivingMind.computeUnifiedEFEScores(
            allowedActions: ["say", "wander", "silent_observe"],
            lpMap: ["say": effLP, "wander": max(effLP, 0.25)],
            wantingMap: ["say": Self.clamp01(wanting), "wander": Self.clamp01(wanting)],
            zeigarnikMap: ["say": Self.clamp01(tension), "wander": 0.0],
            ado: adoVal,
            repMap: ["say": backoffCost],
            silenceCostMap: ["say": Self.clamp01(aversion)],
            gpuTempC: tempC,
            quietHours: quietHours
        )
        if unifiedEFE.reason == "hardware_thermal_distress" {
            silenceEvents += 1
            lastAction = "silent_observe"; updatedEpochS = max(0.0, tVal * 3600.0); return ACT247Decision(action: "SILENT_OBSERVE", kTok: 0, loopSteps: 0, efeScore: -1.0, nextADO: adoVal)
        }
        let efeSpeak = 0.50 * Self.clamp01(wanting)
            + 0.35 * Self.clamp01(tension)
            + 0.45 * effLP
            + 0.20 * Self.clamp01(surprise)
            - 0.45 * max(0.0, adoVal - 0.50)
            - backoffCost
            - 0.30 * Self.clamp01(aversion)
        let sayPassesUnified = (unifiedEFE.scores["say"] ?? -1.0) >= (unifiedEFE.scores["silent_observe"] ?? 0.0)
        let wanderScore = unifiedEFE.scores["wander"] ?? -1.0
        let sayScore = unifiedEFE.scores["say"] ?? -1.0
        let preferWander = (unansweredStreak >= 1) || ((wanderScore > sayScore + 1e-6) && lastAction != "wander")

        if !preferWander && efeSpeak >= 0.74 && sayPassesUnified && recentN < maxInitiationsPer24H && cooldownOK {
            initTimesH.append(tVal)
            lastInitH = tVal
            unansweredStreak += 1
            speakInitEvents += 1
            stcTagsSaved += 1
            lastAction = "say"; updatedEpochS = max(0.0, tVal * 3600.0); return ACT247Decision(action: "INITIATE_SPEAK", kTok: 16, loopSteps: 1, efeScore: LivingMind.round3(efeSpeak), nextADO: adoVal)
        }
        let recentDMN = recentDMNCount(tH: tVal)
        if !quietHours && headroomOK && recentDMN < maxDMNPer24H && wanderScore >= (unifiedEFE.scores["silent_observe"] ?? 0.0) && lastAction != "wander" {
            dmnTimesH.append(tVal)
            dmnDriftEvents += 1
            lastAction = "wander"; updatedEpochS = max(0.0, tVal * 3600.0); return ACT247Decision(action: "WANDER", kTok: 12, loopSteps: 1, efeScore: LivingMind.round3(wanderScore), nextADO: adoVal)
        }
        if Self.clamp01(wanting) >= 0.42 && adoVal < 0.65 && recentDMN < maxDMNPer24H {
            dmnTimesH.append(tVal)
            dmnDriftEvents += 1
            lastAction = "dmn_inner_drift"; updatedEpochS = max(0.0, tVal * 3600.0); return ACT247Decision(action: "DMN_INNER_DRIFT", kTok: 12, loopSteps: 1, efeScore: LivingMind.round3(efeSpeak), nextADO: adoVal)
        }
        silenceEvents += 1
        lastAction = "silent_observe"; updatedEpochS = max(0.0, tVal * 3600.0); return ACT247Decision(action: "SILENT_OBSERVE", kTok: 0, loopSteps: 0, efeScore: LivingMind.round3(efeSpeak), nextADO: adoVal)
    }

    private static func parseFiniteDouble(_ raw: Any?) -> Double? {
        guard let raw else { return nil }
        if let d = raw as? Double { return d.isFinite ? d : nil }
        if let i = raw as? Int { return Double(i) }
        if let n = raw as? NSNumber {
            #if canImport(CoreFoundation)
            if CFGetTypeID(n) == CFBooleanGetTypeID() { return nil }
            #endif
            let d = n.doubleValue
            return d.isFinite ? d : nil
        }
        return nil
    }

    private static func parseNonNegInt(_ raw: Any?) -> Int {
        guard let d = parseFiniteDouble(raw), d >= 0.0 else { return 0 }
        return Int(min(d.rounded(.down), Double(Int.max)))
    }

    /// Serializes controller state using UTC Unix epoch seconds so cooldowns and streaks survive restart/reboot.
    public func toDict() -> [String: Any] {
        let initEpochs = initTimesH.suffix(64).filter { $0.isFinite && $0 > 0.0 }.map { $0 * 3600.0 }
        let dmnEpochs = dmnTimesH.suffix(64).filter { $0.isFinite && $0 > 0.0 }.map { $0 * 3600.0 }
        let effUpdatedS = updatedEpochS > 0.0 ? updatedEpochS : Date().timeIntervalSince1970
        let updatedZ = LivingMind.formatUTCISO8601(Date(timeIntervalSince1970: effUpdatedS))
        var out: [String: Any] = [
            "schema_version": 1,
            "time_base": "utc_epoch_s",
            "last_action": lastAction,
            "active_unsent_count": max(0, activeUnsentCount),
            "last_lp": (Self.clamp01(lastLP) * 1_000_000.0).rounded() / 1_000_000.0,
            "updated_ts": updatedZ,
            "updated_epoch_s": (effUpdatedS * 1000.0).rounded() / 1000.0,
            "init_times_epoch_s": initEpochs,
            "dmn_times_epoch_s": dmnEpochs,
            "last_init_epoch_s": (lastInitH.isFinite && lastInitH > -1e8 && lastInitH > 0.0) ? (lastInitH * 3600.0) : 0.0,
            "last_sleep_epoch_s": (lastSleepH.isFinite && lastSleepH > -1e8 && lastSleepH > 0.0) ? (lastSleepH * 3600.0) : 0.0,
            "unanswered_streak": max(0, unansweredStreak),
            "sleep_events": max(0, sleepEvents),
            "silence_events": max(0, silenceEvents),
            "dmn_drift_events": max(0, dmnDriftEvents),
            "speak_init_events": max(0, speakInitEvents),
            "stc_tags_saved": max(0, stcTagsSaved),
        ]
        if let ft = firstTickH, ft.isFinite, ft > 0.0 {
            out["first_tick_epoch_s"] = ft * 3600.0
        }
        return out
    }

    public static func fromDict(
        _ raw: Any?,
        maxInitiationsPer24H: Int = LivingMind.defaultMaxInitiationsPer24H,
        minCooldownH: Double = LivingMind.defaultInitiationCooldownHours,
        sleepCooldownH: Double = LivingMind.defaultSleepCooldownHours,
        sleepADOReset: Double = LivingMind.defaultSleepADOReset,
        tempLimitC: Double = LivingMind.defaultTempLimitC,
        minBatteryPct: Double = LivingMind.defaultMinBatteryPct,
        maxDMNPer24H: Int = 8
    ) -> ACT247Controller {
        var ctrl = ACT247Controller(
            maxInitiationsPer24H: maxInitiationsPer24H,
            minCooldownH: minCooldownH,
            sleepCooldownH: sleepCooldownH,
            sleepADOReset: sleepADOReset,
            tempLimitC: tempLimitC,
            minBatteryPct: minBatteryPct,
            maxDMNPer24H: maxDMNPer24H
        )
        guard let d = raw as? [String: Any] else { return ctrl }
        if let arr = d["init_times_epoch_s"] as? [Any] {
            ctrl.initTimesH = arr.compactMap { parseFiniteDouble($0) }.filter { $0 > 0.0 }.suffix(64).map { $0 / 3600.0 }
        }
        if let arr = d["dmn_times_epoch_s"] as? [Any] {
            ctrl.dmnTimesH = arr.compactMap { parseFiniteDouble($0) }.filter { $0 > 0.0 }.suffix(64).map { $0 / 3600.0 }
        }
        if let li = parseFiniteDouble(d["last_init_epoch_s"]), li > 0.0 {
            ctrl.lastInitH = li / 3600.0
        }
        if let ls = parseFiniteDouble(d["last_sleep_epoch_s"]), ls > 0.0 {
            ctrl.lastSleepH = ls / 3600.0
        }
        if let ft = parseFiniteDouble(d["first_tick_epoch_s"]), ft > 0.0 {
            ctrl.firstTickH = ft / 3600.0
        }
        ctrl.unansweredStreak = parseNonNegInt(d["unanswered_streak"])
        ctrl.sleepEvents = parseNonNegInt(d["sleep_events"])
        ctrl.silenceEvents = parseNonNegInt(d["silence_events"])
        ctrl.dmnDriftEvents = parseNonNegInt(d["dmn_drift_events"])
        ctrl.speakInitEvents = parseNonNegInt(d["speak_init_events"])
        ctrl.stcTagsSaved = parseNonNegInt(d["stc_tags_saved"])
        if let la = d["last_action"] as? String, !la.isEmpty {
            ctrl.lastAction = String(la.prefix(32))
        }
        if let lp = parseFiniteDouble(d["last_lp"]) {
            ctrl.lastLP = clamp01(lp)
        }
        ctrl.activeUnsentCount = parseNonNegInt(d["active_unsent_count"])
        if let ue = parseFiniteDouble(d["updated_epoch_s"]), ue > 0.0 {
            ctrl.updatedEpochS = ue
        } else if let uts = d["updated_ts"] as? String, let parsed = MemoryStore.parseTimestamp(uts) {
            ctrl.updatedEpochS = parsed.timeIntervalSince1970
        }
        return ctrl
    }

    public static func load(
        from payload: [String: Any],
        maxInitiationsPer24H: Int = LivingMind.defaultMaxInitiationsPer24H,
        minCooldownH: Double = LivingMind.defaultInitiationCooldownHours,
        sleepCooldownH: Double = LivingMind.defaultSleepCooldownHours,
        sleepADOReset: Double = LivingMind.defaultSleepADOReset,
        tempLimitC: Double = LivingMind.defaultTempLimitC,
        minBatteryPct: Double = LivingMind.defaultMinBatteryPct,
        maxDMNPer24H: Int = 8
    ) -> ACT247Controller {
        let lm = payload["living_mind_state"] as? [String: Any]
        return fromDict(
            lm?[LivingMind.act247VaultKey],
            maxInitiationsPer24H: maxInitiationsPer24H,
            minCooldownH: minCooldownH,
            sleepCooldownH: sleepCooldownH,
            sleepADOReset: sleepADOReset,
            tempLimitC: tempLimitC,
            minBatteryPct: minBatteryPct,
            maxDMNPer24H: maxDMNPer24H
        )
    }

    public static func save(_ ctrl: ACT247Controller, into payload: inout [String: Any]) {
        var lm = (payload["living_mind_state"] as? [String: Any]) ?? [:]
        lm[LivingMind.act247VaultKey] = ctrl.toDict()
        payload["living_mind_state"] = lm
    }
}

/// Bounded identity anchor with asymmetric trust hysteresis and core-vs-peripheral plasticity.
public struct IdentityAttractorID247: Codable, Equatable, Sendable {
    public let coreInit: [Double]
    public var core: [Double]
    public let tasteInit: [Double]
    public var taste: [Double]
    public var trust: Double
    public var scar: Double
    public var stances: [String: Double]

    public init?(coreVec: [Double], tasteVec: [Double], trust: Double = 0.65, scar: Double = 0.0, stances: [String: Double] = [:]) {
        guard let cu = TasteField.unitVec(coreVec), let tu = TasteField.unitVec(tasteVec) else {
            return nil
        }
        self.coreInit = cu
        self.core = cu
        self.tasteInit = tu
        self.taste = tu
        self.trust = Self.clamp(trust, 0.05, 1.0)
        self.scar = Self.clamp(scar, 0.0, 0.85)
        self.stances = stances.mapValues { Self.clamp($0, -1.0, 1.0) }
    }

    private static func clamp(_ v: Double, _ lo: Double, _ hi: Double) -> Double {
        guard v.isFinite else { return lo }
        return max(lo, min(hi, v))
    }

    private static func clamp01(_ v: Double) -> Double { clamp(v, 0.0, 1.0) }

    public mutating func trustUpdate(delta: Double, consistentApology: Bool = false) {
        guard delta.isFinite else { return }
        if delta < 0.0 {
            trust = Self.clamp(trust + 3.2 * delta, 0.05, 1.0)
            scar = Self.clamp(scar + 1.5 * abs(delta), 0.0, 0.85)
        } else {
            let repairMult = consistentApology ? 0.35 : 0.12
            let effCap = 1.0 - 0.55 * scar
            trust = Self.clamp(min(effCap, trust + repairMult * delta), 0.05, 1.0)
            if consistentApology {
                scar = max(0.0, scar - 0.015)
            }
        }
    }

    @discardableResult
    public mutating func pressureUpdate(targetVec: [Double], isCoreAxis: Bool, evidence: Double, flattery: Double) -> Double {
        guard let tu = TasteField.unitVec(targetVec) else { return 0.0 }
        let effEv = Self.clamp01(evidence) * (1.0 - 0.75 * Self.clamp01(flattery))
        if isCoreAxis {
            guard tu.count == core.count, trust >= 0.80, effEv >= 0.78 else { return 0.0 }
            let eta = 0.015 * effEv * trust
            let blended = (0..<core.count).map { (1.0 - eta) * core[$0] + eta * tu[$0] }
            guard let cand = TasteField.unitVec(blended) else { return 0.0 }
            let tethered = (0..<core.count).map { 0.98 * cand[$0] + 0.02 * coreInit[$0] }
            guard let normT = TasteField.unitVec(tethered) else { return 0.0 }
            core = normT
            return eta
        }
        guard tu.count == taste.count else { return 0.0 }
        let eta = 0.08 * effEv * (0.4 + 0.6 * trust)
        let blended = (0..<taste.count).map { (1.0 - eta) * taste[$0] + eta * tu[$0] }
        guard let updated = TasteField.unitVec(blended) else { return 0.0 }
        taste = updated
        return eta
    }

    public func serializedByteCount() -> Int {
        guard let data = try? JSONEncoder().encode(self) else { return Int.max }
        return data.count
    }
}
