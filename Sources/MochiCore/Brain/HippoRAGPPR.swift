import Foundation

/// Sparse HippoRAG Personalized PageRank (PPR) and MIRAS surprise gating.
///
/// Mirrors `runtime/hipporag_ppr.py` with zero external dependencies:
/// - Sparse concept <-> episode bipartite graph with optional direct episode-to-episode
///   `memory_links`, IDF concept weighting, Frey-Morris synaptic capture bonus,
///   Ebbinghaus temporal decay, and recall cooldown dampening.
/// - Andersen-Chung-Lang Forward Push local PPR solver (`alpha = 0.20` teleport
///   probability, `eps = 1e-4` residual tolerance, deterministic node/edge ordering).
/// - Active-frontier sparse power iteration solver (`method = "power"`).
/// - Bounded [0.0, 1.0] Titans/MIRAS prediction-error surprise scoring and synaptic tag gating.
public enum HippoRAGPPR {
    public static let defaultAlpha: Double = 0.20
    public static let defaultEps: Double = 1e-4
    public static let defaultMaxPushes: Int = 25_000

    public static let defaultStopwords: Set<String> = [
        "the", "and", "for", "that", "this", "with", "from", "have", "has", "had",
        "was", "were", "are", "but", "not", "you", "your", "our", "their", "they",
        "them", "she", "her", "his", "him", "its", "about", "into", "just", "like",
        "what", "when", "where", "which", "while", "who", "whom", "why", "how",
        "also", "been", "being", "could", "would", "should", "will", "can", "may",
        "might", "very", "more", "most", "some", "any", "all", "than", "then",
        "there", "here", "over", "under", "again", "still", "even", "only", "much",
        "many", "such", "does", "did", "done", "doing", "said", "make", "made",
        "know", "think", "want", "need", "tell", "time", "today", "really", "well",
    ]

    public struct RecallHit: Equatable, Sendable {
        public var episodeID: Int
        public var score: Double
        public var rawPPR: Double
        public var directOverlap: Int
        public var synapticTag: Double
        public var lastRecalledHoursAgo: Double?

        public init(
            episodeID: Int,
            score: Double,
            rawPPR: Double,
            directOverlap: Int,
            synapticTag: Double,
            lastRecalledHoursAgo: Double?
        ) {
            self.episodeID = episodeID
            self.score = score
            self.rawPPR = rawPPR
            self.directOverlap = directOverlap
            self.synapticTag = synapticTag
            self.lastRecalledHoursAgo = lastRecalledHoursAgo
        }
    }

    private struct EpisodeMeta {
        var synapticTag: Double
        var ageDays: Double
        var recallCount: Int
        var lastRecalledHoursAgo: Double?
    }

    private static func clamp(_ val: Double, _ lo: Double = 0.0, _ hi: Double = 1.0) -> Double {
        guard val.isFinite else { return lo }
        if val < lo { return lo }
        if val > hi { return hi }
        return val
    }

    private static func finiteDouble(_ raw: Any?, defaultValue: Double = 0.0) -> Double {
        if raw is Bool { return defaultValue }
        if let d = raw as? Double { return d.isFinite ? d : defaultValue }
        if let n = raw as? NSNumber {
            let v = n.doubleValue
            return v.isFinite ? v : defaultValue
        }
        if let s = raw as? String, let v = Double(s.trimmingCharacters(in: .whitespacesAndNewlines)) {
            return v.isFinite ? v : defaultValue
        }
        return defaultValue
    }

    private static func intValue(_ raw: Any?) -> Int? {
        if raw is Bool { return nil }
        if let i = raw as? Int { return i }
        if let n = raw as? NSNumber { return n.intValue }
        if let s = raw as? String {
            return Int(s.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        return nil
    }

    private static func roundTo(_ value: Double, places: Int) -> Double {
        let factor = pow(10.0, Double(places))
        return (value * factor).rounded() / factor
    }

    private static func isConceptChar(_ ch: Character) -> Bool {
        if ch == "_" { return true }
        guard let scalar = ch.unicodeScalars.first, ch.unicodeScalars.count == 1 else {
            return false
        }
        let v = scalar.value
        return (v >= 97 && v <= 122) || (v >= 48 && v <= 57) || (v >= 65 && v <= 90)
    }

    /// Extract deduplicated lowercase content tokens for concept nodes.
    public static func extractConcepts(_ text: String, maxConcepts: Int = 24) -> [String] {
        guard maxConcepts > 0 else { return [] }
        let lowered = text.lowercased()
        var out: [String] = []
        var seen: Set<String> = []
        var current = ""

        func flush() {
            guard !current.isEmpty else { return }
            let tok = current
            current = ""
            if tok.count < 3 { return }
            if defaultStopwords.contains(tok) { return }
            if tok.allSatisfy({ $0.isASCII && $0.isNumber }) { return }
            if seen.insert(tok).inserted {
                out.append(tok)
            }
        }

        for ch in lowered {
            if isConceptChar(ch) {
                current.append(ch)
            } else {
                flush()
                if out.count >= maxConcepts { break }
            }
        }
        if out.count < maxConcepts {
            flush()
        }
        return out
    }

    /// Remove source and emotion meta-tags so HippoRAG links content concepts only.
    public static func stripMetaTags(_ rawTags: String) -> [String] {
        var kept: [String] = []
        for part in rawTags.split(separator: ",") {
            let clean = part.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if clean.isEmpty || MemoryStore.autobiographicalSources.contains(clean) || clean.hasPrefix("emo:") {
                continue
            }
            kept.append(clean)
        }
        return kept
    }

    /// Compute bounded [0.0, 1.0] Titans/MIRAS-inspired momentary surprise score.
    ///
    /// Combines mean and upper-quartile tail NLL relative to `baselineNLL`, modulated
    /// by predictive-entropy precision weighting. Empty or non-finite inputs fail closed to 0.0.
    public static func mirasSurpriseScore(
        tokenLogprobs: [Double]?,
        entropies: [Double]? = nil,
        baselineNLL: Double = 2.0,
        beta: Double = 1.2,
        scale: Double = 2.5,
        tailWeight: Double = 0.45,
        entropyDamp: Double = 0.15
    ) -> Double {
        guard let tokenLogprobs = tokenLogprobs else { return 0.0 }
        var nlls: [Double] = []
        nlls.reserveCapacity(tokenLogprobs.count)
        for lp in tokenLogprobs {
            guard lp.isFinite else { continue }
            let nll = min(20.0, max(0.0, -min(0.0, lp)))
            nlls.append(nll)
        }
        guard !nlls.isEmpty else { return 0.0 }

        let base = max(0.0, baselineNLL.isFinite ? baselineNLL : 2.0)
        let b = max(0.1, beta.isFinite ? beta : 1.2)
        let sc = max(0.1, scale.isFinite ? scale : 2.5)
        let tw = clamp(tailWeight.isFinite ? tailWeight : 0.45, 0.0, 1.0)
        let ed = max(0.0, entropyDamp.isFinite ? entropyDamp : 0.15)

        let meanNLL = nlls.reduce(0.0, +) / Double(nlls.count)
        let sorted = nlls.sorted()
        let topStart = max(0, Int(Double(sorted.count) * 0.75))
        let tailSlice = sorted[topStart...]
        let tailNLL = tailSlice.reduce(0.0, +) / Double(max(1, tailSlice.count))
        let effNLL = (1.0 - tw) * meanNLL + tw * tailNLL

        var confFactor = 1.0
        if let entropies = entropies {
            var hVals: [Double] = []
            hVals.reserveCapacity(entropies.count)
            for h in entropies {
                guard h.isFinite && h >= 0.0 else { continue }
                hVals.append(min(12.0, h))
            }
            if !hVals.isEmpty {
                let meanH = hVals.reduce(0.0, +) / Double(hVals.count)
                confFactor = 1.0 / (1.0 + ed * max(0.0, meanH - 1.0))
            }
        }

        let delta = effNLL - base
        let arg = max(-30.0, min(30.0, b * delta))
        let excess: Double
        if arg > 20.0 {
            excess = arg / b
        } else {
            excess = log1p(exp(arg)) / b
        }
        let raw = (excess * confFactor) / sc
        return roundTo(clamp(1.0 - exp(-max(0.0, raw)), 0.0, 1.0), places: 6)
    }

    /// Modulate a Frey-Morris synaptic eligibility tag with MIRAS surprise gating.
    public static func gateSynapticTag(
        baseTag: Double,
        surprise: Double,
        gateThreshold: Double = 0.35,
        boostGain: Double = 0.65
    ) -> Double {
        let bt = clamp(baseTag, 0.0, 1.0)
        let sp = clamp(surprise, 0.0, 1.0)
        let th = clamp(gateThreshold, 0.0, 1.0)
        let gain = max(0.0, boostGain.isFinite ? boostGain : 0.65)
        if sp <= th {
            let factor = 0.55 + 0.45 * (sp / max(1e-6, th))
            return roundTo(clamp(bt * factor, 0.0, 1.0), places: 4)
        }
        let excess = (sp - th) / max(1e-6, 1.0 - th)
        let boosted = bt + gain * excess * (1.0 - bt)
        return roundTo(clamp(boosted, 0.0, 1.0), places: 4)
    }

    /// Sparse concept <-> episode bipartite graph with deterministic Forward Push PPR.
    public final class HippoRAGGraph {
        /// Teleport probability (mass retained at current node); push factor is `1.0 - alpha`.
        public let alpha: Double
        public let captureThreshold: Double
        public let captureGain: Double
        public let baseStabilityDays: Double
        public let cooldownTauHours: Double
        public let cooldownPenalty: Double
        public let cooldownFloor: Double

        private var nodeToIdx: [String: Int] = [:]
        private var idxToNode: [String] = []
        private var isEpisode: [Bool] = []
        private var epIDByIdx: [Int: Int] = [:]
        private var epMeta: [Int: EpisodeMeta] = [:]
        private var epConcepts: [Int: Set<String>] = [:]
        private var conceptDF: [String: Int] = [:]
        private var rawEdges: [[Int: Double]] = []
        private var outNbrs: [[Int]] = []
        private var outProbs: [[Double]] = []
        private var dirty: Bool = true

        public init(
            alpha: Double = HippoRAGPPR.defaultAlpha,
            captureThreshold: Double = 0.35,
            captureGain: Double = 0.90,
            baseStabilityDays: Double = 14.0,
            cooldownTauHours: Double = 6.0,
            cooldownPenalty: Double = 0.82,
            cooldownFloor: Double = 0.12
        ) {
            self.alpha = HippoRAGPPR.clamp(alpha, 0.02, 0.90)
            self.captureThreshold = HippoRAGPPR.clamp(captureThreshold, 0.0, 0.99)
            self.captureGain = max(0.0, captureGain.isFinite ? captureGain : 0.90)
            self.baseStabilityDays = max(0.5, baseStabilityDays.isFinite ? baseStabilityDays : 14.0)
            self.cooldownTauHours = max(0.1, cooldownTauHours.isFinite ? cooldownTauHours : 6.0)
            self.cooldownPenalty = HippoRAGPPR.clamp(cooldownPenalty, 0.0, 0.98)
            self.cooldownFloor = HippoRAGPPR.clamp(cooldownFloor, 0.01, 1.0)
        }

        public var numNodes: Int { idxToNode.count }
        public var numEpisodes: Int { epMeta.count }
        public var numEdges: Int { rawEdges.reduce(0) { $0 + $1.count } }

        private func ensureNode(_ key: String, isEp: Bool) -> Int {
            if let existing = nodeToIdx[key] {
                return existing
            }
            let idx = idxToNode.count
            nodeToIdx[key] = idx
            idxToNode.append(key)
            isEpisode.append(isEp)
            rawEdges.append([:])
            dirty = true
            return idx
        }

        private func episodeKey(_ episodeID: Int) -> String {
            "e:\(episodeID)"
        }

        private func conceptKey(_ concept: String) -> String {
            "c:\(concept.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())"
        }

        private func computeEpisodeGain(_ meta: EpisodeMeta) -> (structural: Double, cooldown: Double) {
            let tag = HippoRAGPPR.clamp(meta.synapticTag, 0.0, 1.0)
            let ageDays = max(0.0, meta.ageDays.isFinite ? meta.ageDays : 0.0)
            let recallCount = max(0, meta.recallCount)

            let captureBonus: Double
            if tag >= captureThreshold {
                let frac = (tag - captureThreshold) / max(1e-6, 1.0 - captureThreshold)
                captureBonus = 1.0 + captureGain * frac
            } else {
                captureBonus = 0.72 + 0.28 * (tag / max(1e-6, captureThreshold))
            }

            let stability = baseStabilityDays * (1.0 + 2.5 * tag + 0.35 * Double(min(10, recallCount)))
            let decay = max(0.18, exp(-ageDays / max(0.5, stability)))

            var cooldownMult = 1.0
            if let lastRecH = meta.lastRecalledHoursAgo, lastRecH.isFinite {
                let dtH = max(0.0, lastRecH)
                if dtH < 1e8 {
                    let damp = 1.0 - cooldownPenalty * exp(-dtH / cooldownTauHours)
                    cooldownMult = HippoRAGPPR.clamp(damp, cooldownFloor, 1.0)
                }
            }
            return (captureBonus * decay, cooldownMult)
        }

        private func idf(concept: String, numEps: Int) -> Double {
            let df = conceptDF[concept] ?? 1
            return log(1.0 + (Double(numEps) + 1.0) / (Double(df) + 0.5))
        }

        @discardableResult
        public func addEpisode(
            _ episodeID: Int,
            concepts: [String],
            synapticTag: Double = 0.0,
            ageDays: Double = 0.0,
            recallCount: Int = 0,
            lastRecalledHoursAgo: Double? = nil,
            edgeWeights: [String: Double]? = nil
        ) -> Int {
            let eIdx = ensureNode(episodeKey(episodeID), isEp: true)
            epIDByIdx[eIdx] = episodeID
            let cleanLastRec: Double?
            if let lr = lastRecalledHoursAgo, lr.isFinite {
                cleanLastRec = max(0.0, lr)
            } else {
                cleanLastRec = nil
            }
            epMeta[episodeID] = EpisodeMeta(
                synapticTag: HippoRAGPPR.clamp(synapticTag, 0.0, 1.0),
                ageDays: max(0.0, ageDays.isFinite ? ageDays : 0.0),
                recallCount: max(0, recallCount),
                lastRecalledHoursAgo: cleanLastRec
            )

            var cSet = epConcepts[episodeID] ?? []
            var seenLocal: Set<String> = []
            for rawC in concepts {
                let c = rawC.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                if c.isEmpty || seenLocal.contains(c) { continue }
                seenLocal.insert(c)
                if cSet.insert(c).inserted {
                    conceptDF[c, default: 0] += 1
                }
                let cIdx = ensureNode(conceptKey(c), isEp: false)
                var w = 1.0
                if let ew = edgeWeights?[c], ew.isFinite {
                    w = max(0.05, ew)
                }
                if w > (rawEdges[eIdx][cIdx] ?? 0.0) {
                    rawEdges[eIdx][cIdx] = w
                }
                if w > (rawEdges[cIdx][eIdx] ?? 0.0) {
                    rawEdges[cIdx][eIdx] = w
                }
            }
            epConcepts[episodeID] = cSet
            dirty = true
            return eIdx
        }

        public func addEpisodeLink(_ epA: Int, _ epB: Int, weight: Double = 0.6) {
            guard epA != epB, epA > 0, epB > 0 else { return }
            let w = HippoRAGPPR.clamp(weight, 0.1, 1.0)
            let ia = ensureNode(episodeKey(epA), isEp: true)
            let ib = ensureNode(episodeKey(epB), isEp: true)
            epIDByIdx[ia] = epA
            epIDByIdx[ib] = epB
            if epMeta[epA] == nil {
                epMeta[epA] = EpisodeMeta(synapticTag: 0.0, ageDays: 0.0, recallCount: 0, lastRecalledHoursAgo: nil)
            }
            if epMeta[epB] == nil {
                epMeta[epB] = EpisodeMeta(synapticTag: 0.0, ageDays: 0.0, recallCount: 0, lastRecalledHoursAgo: nil)
            }
            rawEdges[ia][ib] = max(rawEdges[ia][ib] ?? 0.0, w)
            rawEdges[ib][ia] = max(rawEdges[ib][ia] ?? 0.0, w)
            dirty = true
        }

        public func markRecalled(_ episodeID: Int, hoursAgo: Double = 0.0) {
            guard var meta = epMeta[episodeID] else { return }
            meta.lastRecalledHoursAgo = max(0.0, hoursAgo.isFinite ? hoursAgo : 0.0)
            meta.recallCount += 1
            epMeta[episodeID] = meta
            dirty = true
        }

        public func setCooldown(_ episodeID: Int, hoursAgo: Double?) {
            guard var meta = epMeta[episodeID] else { return }
            if let h = hoursAgo, h.isFinite {
                meta.lastRecalledHoursAgo = max(0.0, h)
            } else {
                meta.lastRecalledHoursAgo = nil
            }
            epMeta[episodeID] = meta
            dirty = true
        }

        /// Compile deterministic IDF-weighted, synaptically modulated transition tables.
        public func finalize() {
            let nNodes = idxToNode.count
            let nEp = max(1, epMeta.count)
            var nodeMult = [Double](repeating: 1.0, count: nNodes)

            for idx in 0..<nNodes {
                if isEpisode[idx], let epID = epIDByIdx[idx], let meta = epMeta[epID] {
                    let g = computeEpisodeGain(meta)
                    nodeMult[idx] = max(0.05, g.structural * g.cooldown)
                } else if !isEpisode[idx] {
                    let concept = String(idxToNode[idx].dropFirst(2))
                    nodeMult[idx] = max(0.15, idf(concept: concept, numEps: nEp))
                }
            }

            var nextNbrs = [[Int]](repeating: [], count: nNodes)
            var nextProbs = [[Double]](repeating: [], count: nNodes)
            for u in 0..<nNodes {
                let raw = rawEdges[u]
                if raw.isEmpty { continue }
                let sortedKeys = raw.keys.sorted()
                var nbrs: [Int] = []
                var ws: [Double] = []
                nbrs.reserveCapacity(sortedKeys.count)
                ws.reserveCapacity(sortedKeys.count)
                var total = 0.0
                for v in sortedKeys {
                    guard let rw = raw[v] else { continue }
                    let w = rw * nodeMult[v]
                    if w > 0.0 {
                        nbrs.append(v)
                        ws.append(w)
                        total += w
                    }
                }
                if total > 0.0 {
                    let inv = 1.0 / total
                    nextNbrs[u] = nbrs
                    nextProbs[u] = ws.map { $0 * inv }
                }
            }

            outNbrs = nextNbrs
            outProbs = nextProbs
            dirty = false
        }

        private func buildSeedDist(
            seedConcepts: [String]?,
            seedEpisodes: [Int]?,
            conceptWeights: [String: Double]?,
            episodeWeights: [Int: Double]?
        ) -> [Int: Double] {
            let nEp = max(1, epMeta.count)
            var seeds: [Int: Double] = [:]
            if let concepts = seedConcepts {
                for rawC in concepts {
                    let c = rawC.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                    guard !c.isEmpty, let idx = nodeToIdx[conceptKey(c)] else { continue }
                    let cw: Double
                    if let rawCW = conceptWeights?[c], rawCW.isFinite {
                        cw = max(0.05, rawCW)
                    } else {
                        cw = 1.0
                    }
                    seeds[idx, default: 0.0] += cw * max(0.15, idf(concept: c, numEps: nEp))
                }
            }
            if let episodes = seedEpisodes {
                for epID in episodes {
                    guard let idx = nodeToIdx[episodeKey(epID)] else { continue }
                    let ew: Double
                    if let rawEW = episodeWeights?[epID], rawEW.isFinite {
                        ew = max(0.05, rawEW)
                    } else {
                        ew = 1.0
                    }
                    seeds[idx, default: 0.0] += ew
                }
            }
            let total = seeds.values.reduce(0.0, +)
            guard total > 0.0 else { return [:] }
            let inv = 1.0 / total
            var norm: [Int: Double] = [:]
            norm.reserveCapacity(seeds.count)
            for (k, v) in seeds {
                norm[k] = v * inv
            }
            return norm
        }

        /// Deterministic Andersen-Chung-Lang Forward Push PPR solver.
        private func solvePush(
            seeds: [Int: Double],
            eps: Double,
            maxPushes: Int,
            maxHops: Int?
        ) -> [Int: Double] {
            let teleport = alpha
            let pushScale = 1.0 - alpha
            let safeEps = max(1e-9, eps.isFinite ? eps : HippoRAGPPR.defaultEps)

            var pi: [Int: Double] = [:]
            var r: [Int: Double] = seeds
            var minHop: [Int: Int] = [:]
            var queue: [Int] = []
            var inQ: Set<Int> = []

            for u in seeds.keys.sorted() {
                minHop[u] = 0
                let ru = r[u] ?? 0.0
                let deg = outNbrs[u].count
                let thresh = safeEps * Double(deg > 0 ? deg : 1)
                if ru >= thresh {
                    queue.append(u)
                    inQ.insert(u)
                }
            }

            var head = 0
            var pushes = 0
            while head < queue.count && pushes < maxPushes {
                let u = queue[head]
                head += 1
                inQ.remove(u)
                let ru = r[u] ?? 0.0
                if ru <= 0.0 { continue }
                r[u] = 0.0
                pi[u, default: 0.0] += teleport * ru

                let nbrs = outNbrs[u]
                let uHop = minHop[u] ?? 0
                if nbrs.isEmpty || (maxHops != nil && uHop >= maxHops!) {
                    pi[u, default: 0.0] += pushScale * ru
                    pushes += 1
                    continue
                }

                let probs = outProbs[u]
                let pushMass = pushScale * ru
                for i in 0..<nbrs.count {
                    let v = nbrs[i]
                    let nextHop = uHop + 1
                    if let prevHop = minHop[v] {
                        if nextHop < prevHop { minHop[v] = nextHop }
                    } else {
                        minHop[v] = nextHop
                    }
                    let rv = (r[v] ?? 0.0) + pushMass * probs[i]
                    r[v] = rv
                    if !inQ.contains(v) {
                        let degV = outNbrs[v].count
                        if rv >= safeEps * Double(degV > 0 ? degV : 1) {
                            queue.append(v)
                            inQ.insert(v)
                        }
                    }
                }
                pushes += 1
            }

            for u in r.keys.sorted() {
                let ru = r[u] ?? 0.0
                if ru > 0.0 {
                    pi[u, default: 0.0] += teleport * ru
                }
            }
            return pi
        }

        /// Active-frontier sparse PPR power iteration.
        private func solvePower(
            seeds: [Int: Double],
            maxIter: Int = 32,
            tol: Double = 1e-6,
            activeEps: Double = 1e-7
        ) -> [Int: Double] {
            let teleport = alpha
            let pushScale = 1.0 - alpha
            let seedKeys = seeds.keys.sorted()
            var curr = seeds
            for _ in 0..<max(1, maxIter) {
                var nxt: [Int: Double] = [:]
                for k in seedKeys {
                    nxt[k] = teleport * (seeds[k] ?? 0.0)
                }
                var dangling = 0.0
                for u in curr.keys.sorted() {
                    let mass = curr[u] ?? 0.0
                    if mass < activeEps { continue }
                    let nbrs = outNbrs[u]
                    if nbrs.isEmpty {
                        dangling += mass
                        continue
                    }
                    let probs = outProbs[u]
                    let step = pushScale * mass
                    for i in 0..<nbrs.count {
                        let v = nbrs[i]
                        nxt[v, default: 0.0] += step * probs[i]
                    }
                }
                if dangling > 0.0 {
                    let dStep = pushScale * dangling
                    for k in seedKeys {
                        nxt[k, default: 0.0] += dStep * (seeds[k] ?? 0.0)
                    }
                }
                var diff = 0.0
                for (k, v) in nxt {
                    diff += abs(v - (curr[k] ?? 0.0))
                }
                for (k, v) in curr where nxt[k] == nil {
                    diff += v
                }
                curr = nxt
                if diff < tol { break }
            }
            return curr
        }

        /// Run PPR recall and return deterministically ranked top-k episodes.
        public func recall(
            seedConcepts: [String]? = nil,
            seedEpisodes: [Int]? = nil,
            conceptWeights: [String: Double]? = nil,
            episodeWeights: [Int: Double]? = nil,
            topK: Int = 10,
            method: String = "push",
            excludeEpisodes: Set<Int> = [],
            excludeDirectOverlap: Bool = false,
            eps: Double = HippoRAGPPR.defaultEps,
            maxPushes: Int = HippoRAGPPR.defaultMaxPushes,
            maxIter: Int = 32,
            maxHops: Int? = nil,
            applyScoreCooldown: Bool = true
        ) -> [RecallHit] {
            if dirty {
                finalize()
            }
            guard topK > 0 else { return [] }
            let normQueryConcepts = Set(
                (seedConcepts ?? [])
                    .map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }
                    .filter { !$0.isEmpty }
            )
            let seeds = buildSeedDist(
                seedConcepts: seedConcepts,
                seedEpisodes: seedEpisodes,
                conceptWeights: conceptWeights,
                episodeWeights: episodeWeights
            )
            guard !seeds.isEmpty else { return [] }

            let scores: [Int: Double]
            if method == "power" {
                scores = solvePower(seeds: seeds, maxIter: maxIter)
            } else {
                scores = solvePush(seeds: seeds, eps: eps, maxPushes: maxPushes, maxHops: maxHops)
            }

            var ranked: [(finalScore: Double, rawPPR: Double, epID: Int, overlap: Int)] = []
            for idx in scores.keys.sorted() {
                guard isEpisode[idx], let pprVal = scores[idx], pprVal > 0.0, let epID = epIDByIdx[idx] else {
                    continue
                }
                if excludeEpisodes.contains(epID) { continue }
                let epC = epConcepts[epID] ?? []
                let overlapCnt = normQueryConcepts.intersection(epC).count
                if excludeDirectOverlap && overlapCnt > 0 { continue }
                var finalScore = pprVal
                if applyScoreCooldown, let meta = epMeta[epID] {
                    finalScore *= computeEpisodeGain(meta).cooldown
                }
                ranked.append((finalScore, pprVal, epID, overlapCnt))
            }

            ranked.sort { a, b in
                if a.finalScore != b.finalScore { return a.finalScore > b.finalScore }
                if a.rawPPR != b.rawPPR { return a.rawPPR > b.rawPPR }
                return String(a.epID) < String(b.epID)
            }

            return ranked.prefix(topK).map { item in
                let meta = epMeta[item.epID]
                return RecallHit(
                    episodeID: item.epID,
                    score: HippoRAGPPR.roundTo(item.finalScore, places: 8),
                    rawPPR: HippoRAGPPR.roundTo(item.rawPPR, places: 8),
                    directOverlap: item.overlap,
                    synapticTag: meta?.synapticTag ?? 0.0,
                    lastRecalledHoursAgo: meta?.lastRecalledHoursAgo
                )
            }
        }

        /// Build a finalized HippoRAGGraph directly from vault `autobiographical_stream` rows.
        public static func fromAutobiographicalRows(
            episodes: [[String: Any]],
            memoryLinks: [Any]? = nil,
            reconsolidation: [Int: (lastRecalledTS: String, recallCount: Int)]? = nil,
            now: Date = Date(),
            alpha: Double = HippoRAGPPR.defaultAlpha
        ) -> HippoRAGGraph {
            let g = HippoRAGGraph(alpha: alpha)
            for row in episodes {
                guard let epID = HippoRAGPPR.intValue(row["id"]), epID > 0 else { continue }
                let tagsRaw = (row["tags"] as? String) ?? ""
                var concepts = HippoRAGPPR.stripMetaTags(tagsRaw)
                if concepts.isEmpty {
                    let blob = "\((row["text"] as? String) ?? "") \((row["thought"] as? String) ?? "")"
                    concepts = HippoRAGPPR.extractConcepts(blob)
                }
                let ageDays: Double
                if let dt = MemoryStore.parseTimestamp(row["ts"] as? String) {
                    ageDays = max(0.0, now.timeIntervalSince(dt) / 86_400.0)
                } else {
                    ageDays = 0.0
                }
                let rc = reconsolidation?[epID]
                let recallCount = rc?.recallCount ?? (HippoRAGPPR.intValue(row["recall_count"]) ?? 0)
                let lastRecTS = rc?.lastRecalledTS ?? ((row["last_recalled_ts"] as? String) ?? "")
                let lastRecH: Double?
                if !lastRecTS.isEmpty, let dtLast = MemoryStore.parseTimestamp(lastRecTS) {
                    lastRecH = max(0.0, now.timeIntervalSince(dtLast) / 3_600.0)
                } else {
                    lastRecH = nil
                }
                g.addEpisode(
                    epID,
                    concepts: concepts,
                    synapticTag: HippoRAGPPR.finiteDouble(row["synaptic_tag"], defaultValue: 0.0),
                    ageDays: ageDays,
                    recallCount: recallCount,
                    lastRecalledHoursAgo: lastRecH
                )
            }
            if let rawLinks = memoryLinks {
                for item in rawLinks {
                    if let arr = item as? [Any], arr.count >= 4 {
                        guard let src = HippoRAGPPR.intValue(arr[0]),
                              let dst = HippoRAGPPR.intValue(arr[1]) else { continue }
                        let w = HippoRAGPPR.clamp(HippoRAGPPR.finiteDouble(arr[3], defaultValue: 0.6), 0.1, 1.0)
                        g.addEpisodeLink(src, dst, weight: w)
                    } else if let dict = item as? [String: Any] {
                        guard let src = HippoRAGPPR.intValue(dict["src_id"]),
                              let dst = HippoRAGPPR.intValue(dict["dst_id"]) else { continue }
                        let w = HippoRAGPPR.clamp(HippoRAGPPR.finiteDouble(dict["weight"], defaultValue: 0.6), 0.1, 1.0)
                        g.addEpisodeLink(src, dst, weight: w)
                    }
                }
            }
            g.finalize()
            return g
        }
    }
}
