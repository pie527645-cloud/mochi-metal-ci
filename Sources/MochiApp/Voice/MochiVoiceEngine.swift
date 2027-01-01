import Foundation
import MochiCore
import os

/// Lazy, thread-safe on-device neural voice engine powered by PiperPlus (Tsukuyomi-chan).
/// Runs strictly on CPU (leaving Metal GPU free for Qwen4), loads on first spoken sentence,
/// and unloads cleanly on idle or memory pressure to keep idle RAM at 0 MB.
public final class MochiVoiceEngine: @unchecked Sendable {
    private let logger = Logger(subsystem: "com.mochi.local", category: "VoiceEngine")
    private let queue = DispatchQueue(label: "mochi.voice.piper", qos: .userInitiated)
    private let voiceDir: URL

    private var engine: OpaquePointer?
    private var enLanguageID: Int32 = -1
    private var jaLanguageID: Int32 = -1
    private var nativeLangIDs: [String: Int32] = [:]
    // S11 MochiUniversalNeuralVoiceRouter all-language zero-Siri routing active.
    private var idleUnloadWork: DispatchWorkItem?
    private let idleUnloadDelaySeconds: TimeInterval = 90.0

    public struct SynthesizedAudio: Sendable {
        public let samples: [Float]
        public let sampleRate: Double
    }

    public init(voiceDir: URL? = nil) {
        if let voiceDir {
            self.voiceDir = voiceDir
        } else {
            let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first ?? FileManager.default.temporaryDirectory
            self.voiceDir = docs.appendingPathComponent("Voice", isDirectory: true)
        }
    }

    deinit {
        let eng = engine
        engine = nil
        if let eng {
            piper_plus_free(eng)
        }
    }

    public var modelURL: URL {
        voiceDir.appendingPathComponent("tsukuyomi.onnx")
    }

    public var configURL: URL {
        voiceDir.appendingPathComponent("tsukuyomi.onnx.json")
    }

    public var openJTalkDictURL: URL {
        let docDic = voiceDir.appendingPathComponent("open_jtalk_dic", isDirectory: true)
        if FileManager.default.fileExists(atPath: docDic.path) { return docDic }
        if let bundled = Bundle.main.url(forResource: "open_jtalk_dic", withExtension: nil) { return bundled }
        return docDic
    }

    public var isOpenJTalkDictAvailable: Bool {
        FileManager.default.fileExists(atPath: openJTalkDictURL.path)
    }

    public var isVoiceModelAvailable: Bool {
        FileManager.default.fileExists(atPath: modelURL.path)
            && FileManager.default.fileExists(atPath: configURL.path)
    }

    public func unload() {
        queue.async { [weak self] in
            self?.unloadLocked()
        }
    }

    private func unloadLocked() {
        idleUnloadWork?.cancel()
        idleUnloadWork = nil
        if let eng = engine {
            piper_plus_free(eng)
            engine = nil
            enLanguageID = -1
            jaLanguageID = -1
            nativeLangIDs.removeAll()
            logger.info("Unloaded Mochi neural voice engine to reclaim RAM.")
        }
    }

    private func scheduleIdleUnloadLocked() {
        idleUnloadWork?.cancel()
        let work = DispatchWorkItem { [weak self] in
            self?.unloadLocked()
        }
        idleUnloadWork = work
        queue.asyncAfter(deadline: .now() + idleUnloadDelaySeconds, execute: work)
    }

    private func ensureLoadedLocked() -> OpaquePointer? {
        if let eng = engine {
            return eng
        }
        guard isVoiceModelAvailable else {
            return nil
        }

        let mPath = modelURL.path
        let cPath = configURL.path
        let dPath: String? = FileManager.default.fileExists(atPath: openJTalkDictURL.path)
            ? openJTalkDictURL.path
            : nil

        var created: OpaquePointer?
        let status: PiperPlusStatus = mPath.withCString { mPtr in
            cPath.withCString { cPtr in
                "cpu".withCString { pPtr in
                    if let dPath {
                        return dPath.withCString { dPtr in
                            var cfg = PiperPlusConfig()
                            cfg.model_path = mPtr
                            cfg.config_path = cPtr
                            cfg.provider = pPtr
                            cfg.num_threads = 2
                            cfg.dict_dir = dPtr
                            return piper_plus_create(&cfg, &created)
                        }
                    } else {
                        var cfg = PiperPlusConfig()
                        cfg.model_path = mPtr
                        cfg.config_path = cPtr
                        cfg.provider = pPtr
                        cfg.num_threads = 2
                        cfg.dict_dir = nil
                        return piper_plus_create(&cfg, &created)
                    }
                }
            }
        }

        guard status == PIPER_PLUS_OK, let eng = created else {
            let errStr = piper_plus_get_last_error().map { String(cString: $0) } ?? "unknown error"
            logger.error("Failed to initialize PiperPlus voice engine: \(errStr, privacy: .public)")
            return nil
        }

        _ = piper_plus_set_zh_en_dispatch(eng, 0)
        for code in ["ja", "en", "zh", "es", "fr", "pt"] {
            let lid = code.withCString { piper_plus_language_id(eng, $0) }
            if lid >= 0 { nativeLangIDs[code] = lid }
        }
        enLanguageID = nativeLangIDs["en"] ?? -1
        jaLanguageID = nativeLangIDs["ja"] ?? -1
        engine = eng
        logger.info("Loaded Mochi neural voice engine (en=\(self.enLanguageID), ja=\(self.jaLanguageID)).")
        return eng
    }

    /// Synthesizes one cleaned sentence asynchronously on the dedicated CPU synth queue.
    /// Uses MochiUniversalNeuralVoiceRouter (S11) to route all 12 languages natively or through
    /// phonetic bridging with zero OS/Siri fallback.
    public func synthesize(_ text: String) async -> SynthesizedAudio? {
        let cleaned = MochiUniversalNeuralVoiceRouter.stripMarkdownLinear(text)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else { return nil }
        let runs = MochiUniversalNeuralVoiceRouter.segmentScriptRuns(cleaned)
        guard !runs.isEmpty else { return nil }

        return await withCheckedContinuation { cont in
            queue.async { [weak self] in
                guard let self else {
                    cont.resume(returning: nil)
                    return
                }
                self.idleUnloadWork?.cancel()
                guard let eng = self.ensureLoadedLocked() else {
                    cont.resume(returning: nil)
                    return
                }
                defer { self.scheduleIdleUnloadLocked() }

                let openJTalkReady = self.isOpenJTalkDictAvailable
                let fallbackEnID: Int32 = self.enLanguageID >= 0 ? self.enLanguageID : -1
                var combinedSamples: [Float] = []
                var outputSR: Double = 22050.0

                for run in runs {
                    let natID = self.nativeLangIDs[run.language.rawValue]
                    let useNative: Bool
                    if run.language == .ja {
                        useNative = openJTalkReady && (natID != nil)
                    } else {
                        useNative = (natID != nil)
                    }

                    let payload: String
                    let langID: Int32
                    if useNative, let resolvedID = natID {
                        payload = run.rawText.trimmingCharacters(in: .whitespacesAndNewlines)
                        langID = resolvedID
                    } else {
                        let bridged = MochiUniversalNeuralVoiceRouter.transliterateRun(run)
                        payload = bridged.isEmpty ? Self.transliterateToLatinFallback(run.rawText) : bridged
                        langID = fallbackEnID
                    }
                    guard !payload.isEmpty else { continue }

                    if let seg = self.synthesizeSegmentLocked(eng: eng, text: payload, languageID: langID) {
                        outputSR = seg.sampleRate
                        combinedSamples.append(contentsOf: seg.samples)
                    } else if useNative {
                        // Retry natively-failed run through phonetic bridge so neural voice never drops out.
                        let bridged = MochiUniversalNeuralVoiceRouter.transliterateRun(run)
                        let retryPayload = bridged.isEmpty ? Self.transliterateToLatinFallback(run.rawText) : bridged
                        if !retryPayload.isEmpty,
                           let seg = self.synthesizeSegmentLocked(eng: eng, text: retryPayload, languageID: fallbackEnID) {
                            outputSR = seg.sampleRate
                            combinedSamples.append(contentsOf: seg.samples)
                        }
                    }
                }

                guard !combinedSamples.isEmpty else {
                    cont.resume(returning: nil)
                    return
                }
                let polished = Self.applySoftVocaloidPolish(combinedSamples, sampleRate: outputSR)
                cont.resume(returning: SynthesizedAudio(samples: polished, sampleRate: outputSR))
            }
        }
    }

    private func synthesizeSegmentLocked(eng: OpaquePointer, text: String, languageID: Int32) -> SynthesizedAudio? {
        var opts = piper_plus_default_options()
        opts.speaker_id = 0
        opts.language_id = languageID
        // Match Sample 1 ("Sleepy Soft Vocaloid") parameters exactly.
        opts.noise_scale = 0.50
        opts.length_scale = 1.12
        opts.noise_w = 0.75
        opts.sentence_silence_sec = 0.18

        var rawPtr: UnsafeMutablePointer<Float>?
        var rawCount: Int32 = 0
        var rawSR: Int32 = 22050

        let rc = text.withCString { tPtr in
            piper_plus_synthesize(eng, tPtr, &opts, &rawPtr, &rawCount, &rawSR)
        }
        defer {
            if let rawPtr {
                piper_plus_free_audio(rawPtr)
            }
        }

        guard rc == PIPER_PLUS_OK, let ptr = rawPtr, rawCount > 0 else {
            let errStr = piper_plus_get_last_error().map { String(cString: $0) } ?? "unknown"
            self.logger.error("PiperPlus synth failed (lang=\(languageID)): \(errStr, privacy: .public)")
            return nil
        }

        let sr = rawSR > 0 ? Double(rawSR) : 22050.0
        let rawSamples = Array(UnsafeBufferPointer(start: ptr, count: Int(rawCount)))
        return SynthesizedAudio(samples: rawSamples, sampleRate: sr)
    }

    // MARK: - ICU Fallback Transliteration

    private static func transliterateToLatinFallback(_ input: String) -> String {
        let latin = input
            .applyingTransform(.toLatin, reverse: false)?
            .applyingTransform(.stripDiacritics, reverse: false) ?? input
        return latin
            .replacingOccurrences(of: "'", with: "")
            .replacingOccurrences(of: "-", with: " ")
            .split(whereSeparator: \.isWhitespace)
            .joined(separator: " ")
    }

    // MARK: - Sample 1 Soft Sleepy Vocaloid Acoustic Polish (Pure Swift DSP)

    private struct Biquad {
        let b0: Double
        let b1: Double
        let b2: Double
        let a1: Double
        let a2: Double

        func filter(_ input: [Double]) -> [Double] {
            var out = [Double](repeating: 0, count: input.count)
            var x1 = 0.0, x2 = 0.0, y1 = 0.0, y2 = 0.0
            for i in 0..<input.count {
                let x0 = input[i]
                let y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
                out[i] = y0
                x2 = x1; x1 = x0
                y2 = y1; y1 = y0
            }
            return out
        }

        static func highPass(sr: Double, freq: Double, q: Double = 0.70710678) -> Biquad {
            let w0 = 2.0 * .pi * freq / sr
            let cosW = cos(w0)
            let alpha = sin(w0) / (2.0 * q)
            let a0 = 1.0 + alpha
            return Biquad(
                b0: ((1.0 + cosW) * 0.5) / a0,
                b1: -(1.0 + cosW) / a0,
                b2: ((1.0 + cosW) * 0.5) / a0,
                a1: (-2.0 * cosW) / a0,
                a2: (1.0 - alpha) / a0
            )
        }

        static func peaking(sr: Double, freq: Double, q: Double, gainDB: Double) -> Biquad {
            let a = pow(10.0, gainDB / 40.0)
            let w0 = 2.0 * .pi * freq / sr
            let cosW = cos(w0)
            let alpha = sin(w0) / (2.0 * q)
            let a0 = 1.0 + alpha / a
            return Biquad(
                b0: (1.0 + alpha * a) / a0,
                b1: (-2.0 * cosW) / a0,
                b2: (1.0 - alpha * a) / a0,
                a1: (-2.0 * cosW) / a0,
                a2: (1.0 - alpha / a) / a0
            )
        }

        static func highShelf(sr: Double, freq: Double, gainDB: Double, slope: Double = 0.8) -> Biquad {
            let a = pow(10.0, gainDB / 40.0)
            let w0 = 2.0 * .pi * freq / sr
            let cosW = cos(w0)
            let sinW = sin(w0)
            let invA = 1.0 / a
            let invSlope = 1.0 / slope
            let alpha = (sinW * 0.5) * sqrt((a + invA) * (invSlope - 1.0) + 2.0)
            let sq = 2.0 * sqrt(a) * alpha
            let aPlus = a + 1.0
            let aMinus = a - 1.0
            let a0 = aPlus - aMinus * cosW + sq
            let b0 = (a * (aPlus + aMinus * cosW + sq)) / a0
            let b1 = (-2.0 * a * (aMinus + aPlus * cosW)) / a0
            let b2 = (a * (aPlus + aMinus * cosW - sq)) / a0
            let a1 = (2.0 * (aMinus - aPlus * cosW)) / a0
            let a2 = (aPlus - aMinus * cosW - sq) / a0
            return Biquad(b0: b0, b1: b1, b2: b2, a1: a1, a2: a2)
        }

        static func bandPass(sr: Double, lowFreq: Double, highFreq: Double) -> [Biquad] {
            let lpW0 = 2.0 * .pi * highFreq / sr
            let lpCos = cos(lpW0)
            let lpAlpha = sin(lpW0) / (2.0 * 0.70710678)
            let lpA0 = 1.0 + lpAlpha
            let lp = Biquad(
                b0: ((1.0 - lpCos) * 0.5) / lpA0,
                b1: (1.0 - lpCos) / lpA0,
                b2: ((1.0 - lpCos) * 0.5) / lpA0,
                a1: (-2.0 * lpCos) / lpA0,
                a2: (1.0 - lpAlpha) / lpA0
            )
            return [highPass(sr: sr, freq: lowFreq), lp]
        }
    }

    private static func applySoftVocaloidPolish(_ samples: [Float], sampleRate sr: Double) -> [Float] {
        guard samples.count > 64 else { return samples }
        var x = samples.map { Double($0) }

        // 1. Clean low-end rolloff below 120 Hz
        x = Biquad.highPass(sr: sr, freq: 120.0).filter(x)
        // 2. Gentle clarity presence at 3.1 kHz (+1.78 dB) + airy high shelf at 6.0 kHz (+2.0 dB)
        x = Biquad.peaking(sr: sr, freq: 3100.0, q: 1.3, gainDB: 1.78).filter(x)
        x = Biquad.highShelf(sr: sr, freq: 6000.0, gainDB: 2.0).filter(x)

        // 3. Subtle glassy Vocaloid shimmer (2.1 ms / 3.7 ms band-limited 1.4-6.8 kHz, light mix)
        let d1 = max(1, Int(sr * 0.0021))
        let d2 = max(1, Int(sr * 0.0037))
        var shimmer = [Double](repeating: 0, count: x.count)
        for i in 0..<x.count {
            var v = 0.0
            if i >= d1 { v += 0.55 * x[i - d1] }
            if i >= d2 { v -= 0.45 * x[i - d2] }
            shimmer[i] = v
        }
        for stage in Biquad.bandPass(sr: sr, lowFreq: 1400.0, highFreq: 6800.0) {
            shimmer = stage.filter(shimmer)
        }
        let wet = 0.028
        var peak = 0.0
        for i in 0..<x.count {
            let val = x[i] + wet * shimmer[i]
            x[i] = val
            let av = abs(val)
            if av > peak { peak = av }
        }

        // 4. Gentle peak normalization (floor prevents amplifying quiet pauses) + 5 ms anti-click fades
        let scale = 0.85 / max(peak, 0.22)
        let fadeLen = min(Int(sr * 0.005), x.count / 4)
        var out = [Float](repeating: 0, count: x.count)
        for i in 0..<x.count {
            var gain = scale
            if fadeLen > 0 {
                if i < fadeLen {
                    gain *= Double(i) / Double(fadeLen)
                } else if i >= x.count - fadeLen {
                    gain *= Double(x.count - 1 - i) / Double(fadeLen)
                }
            }
            let clamped = max(-0.98, min(0.98, x[i] * gain))
            out[i] = Float(clamped)
        }
        return out
    }
}
