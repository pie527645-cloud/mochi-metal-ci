import Darwin
import Foundation
import MochiCore
import os

public struct EngineTelemetry: Sendable {
    public var loadSeconds: Double = 0
    public var prefillSeconds: Double = 0
    public var decodeSeconds: Double = 0
    public var prefillTokPerSec: Double = 0
    public var decodeTokPerSec: Double = 0
    public var promptTokens: Int = 0
    public var generatedTokens: Int = 0
    public var contextTokens: Int = 0
    public var peakFootprintBytes: UInt64 = 0
    public var currentFootprintBytes: UInt64 = 0
    public var availableBytes: UInt64 = 0
    public var hitTokenLimit: Bool = false
    public var hitThinkBudget: Bool = false
    public var wasCancelled: Bool = false
    public var errorName: String = ""
}

public enum MochiEngineError: Error, LocalizedError {
    case loadFailed(String)
    case thermalCritical
    case notLoaded

    public var errorDescription: String? {
        switch self {
        case .loadFailed(let name):
            return "Failed to load model engine (\(name))."
        case .thermalCritical:
            return "iPhone temperature is critical; paused inference to cool down."
        case .notLoaded:
            return "Model is not loaded yet."
        }
    }
}

/// Thread-safe serial wrapper around TensorFold's `libtfqwen4.a` iOS flash-streaming Metal engine.
public final class MochiEngine: @unchecked Sendable {
    public static let contextLimit = 65536
    public static let tensorFoldCommitTag = "6b52e30ce"
    public static let solo763BStreamerCore = "S12_MochiSolo763BMetalStreamer"
    public static let solo763BModelID = "DeepSeek-V4.1-Flash-1214"
    public static let soloJetsamCapMiB = 6_635 // [DEVICE CAPTURE REQUIRED] confirm live entitlement ceiling
    public static let soloBgCliffMiB = 4_899
    public static let soloFixedResidentFloorMiB = 3_886
    public static let soloMinSafeAvailMiB = 512
    public static let soloWarnAvailMiB = 1_024
    public static let soloMaxExpertCacheMiB = 1_920
    public static let soloPageAlignBytes = 4_096
    public static let soloRoutedExpertsPerLayer = 384
    public static let miniCPM5JetsamCapMiB = 6_348
    public static let miniCPM5NonRoutedMiB = 890 // ceil(889.5) from audit_great_sage_ipa.py:47; [DEVICE CAPTURE REQUIRED] vs 851.4
    public static let miniCPM5NonCacheReserveMiB = 714 // 476 MiB 32K Q8_0 KV + 121 MiB compute + 85 MiB app overhead + 32 MiB MetalIO ring
    public static let miniCPM5MinSafeAvailMiB = 128
    public static let miniCPM5MaxExpertCacheMiB = 4_700

    // Qwen4-35B-A3B UD-IQ4_XS exact iPhone 17 Pro Max foreground budget (verified 6.00 GB = 6144 MiB live screenshot).
    public static let qwen4ContextLimit = 16_384
    public static let qwen4JetsamCapMiB = 6_144
    public static let qwen4DenseMiB: Double = 2_015.6
    public static let qwen4KV16KMiB: Double = 184.0
    public static let qwen4KVQ816KMiB: Double = 274.0
    public static let qwen4Compute512MiB: Double = 140.0
    public static let qwen4Compute256MiB: Double = 96.0
    public static let qwen4DFlash2MiB: Double = 265.0
    // Native blk.40 MTP (Q4_K experts 432.0 + dense 38.4 + dv64k Q4_K draft head 72.0 + Q8_0 16K KV 22.0 = 564.4 MiB)
    public static let qwen4NativeMTPMiB: Double = 564.0
    public static let qwen4MTLIORingMiB: Double = 4.0
    public static let qwen4AppOverheadMiB: Double = 85.0
    public static let qwen4MinSafeAvailMiB = 240 // MTP: 6144 - 2948.6 - 240 = 2955.4 -> 2955 MiB Tier-1
    public static let qwen4MaxExpertCacheMiB = 4_096
    public static let qwen4RoutedExpertsPerLayer = 256
    private static let subFourBitTokens: [String] = ["iq1_", "iq2_", "iq3_", "q2_k", "q3_k", "tq1_", "tq2_", "1bit", "2bit", "3bit"]

    private static let envLock = OSAllocatedUnfairLock()
    private static let thermalObserverLock = OSAllocatedUnfairLock(initialState: false)
    private static let thermalDraftGLock = OSAllocatedUnfairLock(initialState: 3)

    public static var currentThermalDraftG: Int {
        thermalDraftGLock.withLock { $0 }
    }

    private static func envFlagEnabled(_ name: String) -> Bool {
        envLock.withLock {
            guard let raw = getenv(name) else { return false }
            return raw[0] != 0 && atoi(raw) != 0
        }
    }

    public static func qwen4FixedBudgetMiB(
        ctx: Int = qwen4ContextLimit,
        ubatch: Int = 256,
        hasDFlash2: Bool = false,
        hasNativeMTP: Bool = true
    ) -> Double {
        let baseKvMiB = envFlagEnabled("MOCHI_Q4_KV_Q8") ? qwen4KVQ816KMiB : qwen4KV16KMiB
        let kvMiB = baseKvMiB * (Double(max(1024, ctx)) / 16_384.0)
        let computeMiB = (ubatch >= 512) ? qwen4Compute512MiB : qwen4Compute256MiB
        let draftMiB = hasNativeMTP ? qwen4NativeMTPMiB : (hasDFlash2 ? qwen4DFlash2MiB : 0.0)
        return qwen4DenseMiB + kvMiB + computeMiB + draftMiB + qwen4MTLIORingMiB + qwen4AppOverheadMiB
    }

    public static func qwen4DynamicMaxExpertCacheMiB(
        ctx: Int = qwen4ContextLimit,
        ubatch: Int = 256,
        hasDFlash2: Bool = false,
        hasNativeMTP: Bool = true
    ) -> Int {
        let fixed = qwen4FixedBudgetMiB(ctx: ctx, ubatch: ubatch, hasDFlash2: hasDFlash2, hasNativeMTP: hasNativeMTP)
        let raw = Int((Double(qwen4JetsamCapMiB) - fixed - Double(qwen4MinSafeAvailMiB)).rounded(.down))
        return max(512, min(qwen4MaxExpertCacheMiB, raw))
    }

    public enum MiniCPM5KVMode: String, Sendable {
        case q8All
        case tail2Q8Q4
        case iq4NlAll
        var bytesPerTok: Double {
            switch self {
            case .q8All: return 15_232.0
            case .tail2Q8Q4: return 8_576.0
            case .iq4NlAll: return 8_064.0
            }
        }
    }

    public static func miniCPM5NonCacheReserveMiB(
        ctx: Int,
        ubatch: Int = 512,
        kvMode: MiniCPM5KVMode = .tail2Q8Q4,
        implicitCausalMaskless: Bool = false
    ) -> Int {
        let kvMiB = (Double(max(0, ctx)) * kvMode.bytesPerTok) / 1_048_576.0
        let maskMiB = implicitCausalMaskless ? 0.0 : (Double(max(0, ctx) * max(0, ubatch)) * 2.0) / 1_048_576.0
        return Int((kvMiB + 89.0 + maskMiB + 85.0 + 32.0).rounded(.up))
    }

    public static func miniCPM5DynamicMaxExpertCacheMiB(
        ctx: Int,
        ubatch: Int = 512,
        kvMode: MiniCPM5KVMode = .tail2Q8Q4,
        implicitCausalMaskless: Bool = false
    ) -> Int {
        let reserve = Double(miniCPM5NonCacheReserveMiB(ctx: ctx, ubatch: ubatch, kvMode: kvMode, implicitCausalMaskless: implicitCausalMaskless))
        return max(0, min(miniCPM5MaxExpertCacheMiB, Int((Double(miniCPM5JetsamCapMiB) - Double(miniCPM5NonRoutedMiB) - reserve - Double(miniCPM5MinSafeAvailMiB)).rounded(.down))))
    }
    // Un-itemized legacy Qwen4 floor (commit b23d30c); [DEVICE CAPTURE REQUIRED] for itemized breakdown.
    private static let qwen4LegacyReserveMiB = 3050

    public static func isMiniCPM5Model(path: String) -> Bool {
        let low = path.lowercased()
        return low.contains("minicpm5") || low.contains("minicpm-5") || low.contains("minicpm_5")
    }

    public static func isMiniCPM5Model(in modelDir: URL) -> Bool {
        if isMiniCPM5Model(path: modelDir.path) { return true }
        if let gguf = resolveGGUFEntry(in: modelDir) {
            return isMiniCPM5Model(path: gguf.path)
        }
        return false
    }

    public static func isQwen4Architecture(_ arch: String) -> Bool {
        let low = arch.lowercased()
        return low == "qwen4" || low == "qwen4exp" || low == "qwen4moe" || low == "qwen4_moe"
    }

    public static func isQwen4Model(path: String) -> Bool {
        let low = path.lowercased()
        return low.contains("qwen4") || low.contains("qwen-4") || low.contains("qwen_4")
    }

    public static func isQwen4Model(in modelDir: URL) -> Bool {
        if let arch = ggufArchitecture(in: modelDir), isQwen4Architecture(arch) {
            return true
        }
        if isQwen4Model(path: modelDir.path) { return true }
        if let gguf = resolveGGUFEntry(in: modelDir) {
            return isQwen4Model(path: gguf.path)
        }
        return false
    }

    public static func hasNativeMTP(in modelDir: URL) -> Bool {
        if envFlagEnabled("MOCHI_Q4_NO_MTP") {
            return false
        }
        return isQwen4Model(in: modelDir)
    }

    public static func hasDFlash2(in modelDir: URL) -> Bool {
        let url = modelDir.appendingPathComponent("dspark.gguf")
        guard let vals = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
              vals.isRegularFile == true,
              let sz = vals.fileSize else {
            return false
        }
        return sz >= 1_048_576
    }

    public static func meetsFourBitFloor(in modelDir: URL) -> Bool {
        guard let gguf = resolveGGUFEntry(in: modelDir) else { return false }
        let low = gguf.lastPathComponent.lowercased()
        return !subFourBitTokens.contains(where: { low.contains($0) })
    }

    public static func effectiveContextLimit(for modelDir: URL?) -> Int {
        guard let dir = modelDir else { return contextLimit }
        if isQwen4Model(in: dir) { return qwen4ContextLimit }
        if isMiniCPM5Model(in: dir) { return 32_768 }
        return contextLimit
    }

    /// Reads GGUF v2/v3 `general.architecture` metadata string; returns nil on error or absence.
    public static func ggufArchitecture(in modelDir: URL) -> String? {
        guard let gguf = resolveGGUFEntry(in: modelDir),
              let fh = try? FileHandle(forReadingFrom: gguf) else {
            return nil
        }
        defer { try? fh.close() }
        func readBytes(_ n: Int) -> Data? {
            guard n >= 0, let d = try? fh.read(upToCount: n), d.count == n else { return nil }
            return d
        }
        func readU32() -> UInt32? {
            guard let d = readBytes(4) else { return nil }
            return d.withUnsafeBytes { $0.loadUnaligned(as: UInt32.self).littleEndian }
        }
        func readU64() -> UInt64? {
            guard let d = readBytes(8) else { return nil }
            return d.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self).littleEndian }
        }
        func scalarSize(_ vt: UInt32) -> Int? {
            switch vt {
            case 0, 1, 7: return 1
            case 2, 3: return 2
            case 4, 5, 6: return 4
            case 10, 11, 12: return 8
            default: return nil
            }
        }
        func skipBytes(_ n: UInt64) -> Bool {
            guard let off = try? fh.offset() else { return false }
            let next = off &+ n
            guard next >= off else { return false }
            return (try? fh.seek(toOffset: next)) != nil
        }
        guard let magic = readBytes(4), magic == Data("GGUF".utf8),
              let ver = readU32(), (ver == 2 || ver == 3),
              readU64() != nil,
              let kvCount = readU64(), kvCount <= 100_000 else {
            return nil
        }
        let maxKV = min(Int(kvCount), 256)
        for _ in 0..<maxKV {
            guard let klen = readU64(), klen <= 4_096,
                  let kdata = readBytes(Int(klen)),
                  let key = String(data: kdata, encoding: .utf8),
                  let vt = readU32() else {
                break
            }
            if key == "general.architecture" && vt == 8 {
                guard let slen = readU64(), slen <= 128,
                      let sdata = readBytes(Int(slen)),
                      let val = String(data: sdata, encoding: .utf8) else {
                    break
                }
                return val
            }
            if vt == 8 {
                guard let slen = readU64(), slen <= 16_777_216, skipBytes(slen) else { break }
            } else if let sz = scalarSize(vt) {
                guard skipBytes(UInt64(sz)) else { break }
            } else if vt == 9 {
                guard let et = readU32(), let cnt = readU64(), cnt <= 500_000 else { break }
                if let esz = scalarSize(et) {
                    guard skipBytes(cnt * UInt64(esz)) else { break }
                } else if et == 8 {
                    var ok = true
                    for _ in 0..<Int(cnt) {
                        guard let sl = readU64(), sl <= 1_048_576, skipBytes(sl) else { ok = false; break }
                    }
                    if !ok { break }
                } else {
                    break
                }
            } else {
                break
            }
        }
        return nil
    }

    /// Reads GGUF v2/v3 vocab size (arch.vocab_size or tokenizer.ggml.tokens count); returns 0 on error.
    public static func vocabSize(in modelDir: URL) -> Int {
        guard let gguf = resolveGGUFEntry(in: modelDir),
              let fh = try? FileHandle(forReadingFrom: gguf) else {
            return 0
        }
        defer { try? fh.close() }
        func readBytes(_ n: Int) -> Data? {
            guard n >= 0, let d = try? fh.read(upToCount: n), d.count == n else { return nil }
            return d
        }
        func readU32() -> UInt32? {
            guard let d = readBytes(4) else { return nil }
            return d.withUnsafeBytes { $0.loadUnaligned(as: UInt32.self).littleEndian }
        }
        func readU64() -> UInt64? {
            guard let d = readBytes(8) else { return nil }
            return d.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self).littleEndian }
        }
        func scalarSize(_ vt: UInt32) -> Int? {
            switch vt {
            case 0, 1, 7: return 1
            case 2, 3: return 2
            case 4, 5, 6: return 4
            case 10, 11, 12: return 8
            default: return nil
            }
        }
        func skipBytes(_ n: UInt64) -> Bool {
            guard let off = try? fh.offset() else { return false }
            let next = off &+ n
            guard next >= off else { return false }
            return (try? fh.seek(toOffset: next)) != nil
        }
        guard let magic = readBytes(4), magic == Data("GGUF".utf8),
              let ver = readU32(), (ver == 2 || ver == 3),
              readU64() != nil,
              let kvCount = readU64(), kvCount <= 100_000 else {
            return 0
        }
        let maxKV = min(Int(kvCount), 512)
        for _ in 0..<maxKV {
            guard let klen = readU64(), klen <= 4_096,
                  let kdata = readBytes(Int(klen)),
                  let key = String(data: kdata, encoding: .utf8),
                  let vt = readU32() else {
                break
            }
            if key == "tokenizer.ggml.tokens" && vt == 9 {
                guard readU32() != nil, let cnt = readU64(), cnt > 0, cnt <= 500_000 else { break }
                return Int(cnt)
            }
            if key.hasSuffix(".vocab_size") {
                if vt == 4 || vt == 5, let v = readU32(), v > 0 { return Int(v) }
                if vt == 10 || vt == 11, let v = readU64(), v > 0, v <= 500_000 { return Int(v) }
                break
            }
            if vt == 8 {
                guard let slen = readU64(), slen <= 16_777_216, skipBytes(slen) else { break }
            } else if let sz = scalarSize(vt) {
                guard skipBytes(UInt64(sz)) else { break }
            } else if vt == 9 {
                guard let et = readU32(), let cnt = readU64(), cnt <= 500_000 else { break }
                if let esz = scalarSize(et) {
                    guard skipBytes(cnt * UInt64(esz)) else { break }
                } else if et == 8 {
                    var ok = true
                    for _ in 0..<Int(cnt) {
                        guard let sl = readU64(), sl <= 1_048_576, skipBytes(sl) else { ok = false; break }
                    }
                    if !ok { break }
                } else {
                    break
                }
            } else {
                break
            }
        }
        return 0
    }

    public static func effectiveNonCacheReserveMB(
        miniCPM5Active: Bool = false,
        ds41Active: Bool = false,
        qwen4Active: Bool = false,
        hasDFlash2: Bool = false,
        hasNativeMTP: Bool = true,
        ctx: Int = contextLimit,
        ubatch: Int? = nil,
        kvMode: MiniCPM5KVMode = .q8All,
        implicitCausalMaskless: Bool = false
    ) -> Int {
        if qwen4Active {
            let q4Ctx = min(ctx, qwen4ContextLimit)
            let q4Ubatch = ubatch ?? 256
            return Int(qwen4FixedBudgetMiB(ctx: q4Ctx, ubatch: q4Ubatch, hasDFlash2: hasDFlash2, hasNativeMTP: hasNativeMTP).rounded(.up))
        }
        if miniCPM5Active {
            return miniCPM5NonCacheReserveMiB(ctx: ctx, ubatch: ubatch ?? 512, kvMode: kvMode, implicitCausalMaskless: implicitCausalMaskless)
        }
        return ds41Active ? soloFixedResidentFloorMiB : qwen4LegacyReserveMiB
    }

    public static func maxExpertCacheMiB(miniCPM5Active: Bool = false, qwen4Active: Bool = false) -> Int {
        if qwen4Active { return qwen4MaxExpertCacheMiB }
        return miniCPM5Active ? miniCPM5MaxExpertCacheMiB : soloMaxExpertCacheMiB
    }

    private let engineQueue = DispatchQueue(label: "mochi.engine.qwen4", qos: .userInitiated)
    private let loadedLock = OSAllocatedUnfairLock(initialState: false)
    private var session: OpaquePointer?
    private var ds4Session: OpaquePointer?

    public static let neuromodBasisNames: [String] = ["wonder", "skeptic", "restraint", "warmth", "truth"]
    public static let optionalCvecAxisNames: [String] = ["depth", "reflection"]
    public static let v15RareAxisNames: [String] = ["warmth", "curiosity", "grounding", "depth", "reflection", "assistant_axis"]
    public static let v15RareManifestName = "v15_rare_manifest.json"
    public static let legacyBasisMetaName = "neuromod_bases_meta.json"
    public static let depthScaleMax: Double = 1.50
    public static let reflectionScaleMax: Double = 1.50
    public static let assistantAxisScaleMin: Double = -1.80
    public static let assistantAxisScaleMax: Double = 0.0
    public static let steerScaleMax: Double = 2.40
    public static let cvecScaleMin: Double = -4.0
    public static let cvecScaleMax: Double = 4.0
    private static let cvecMaxFileBytes: UInt64 = 16 * 1024 * 1024
    private static let auxAxisFilenames: Set<String> = [
        "warmth.gguf",
        "curiosity.gguf",
        "grounding.gguf",
        "depth.gguf",
        "reflection.gguf",
        "assistant_axis.gguf",
    ]

    public struct ControlVectorBundle: Equatable, Sendable {
        public var mode: String
        public var bundleDir: URL
        public var manifestPresent: Bool
        public var allGatesOK: Bool
        public var axes: [String: URL]
        public var omittedOptionalAxes: [String]
    }

    public static func clampOptionalAxisScale(_ raw: Double, hi: Double) -> Double {
        guard raw.isFinite, raw > 1e-6 else { return 0.0 }
        return max(0.0, min(hi, raw))
    }

    public static func clampAssistantAxisScale(_ raw: Double) -> Double {
        guard raw.isFinite, raw < -1e-6 else { return 0.0 }
        return max(assistantAxisScaleMin, min(assistantAxisScaleMax, raw))
    }

    /// RC3: renormalize warmth, curiosity, and grounding over their own abs sum when rareSum > 1e-6.
    public static func renormalizeRareWeights(_ basisWeights: [String: Double]) -> [String: Double] {
        func weightNum(_ key: String) -> Double {
            guard let v = basisWeights[key], v.isFinite else { return 0.0 }
            return v
        }
        var rareW: [String: Double] = [
            "warmth": weightNum("warmth"),
            "curiosity": basisWeights["curiosity"] != nil ? weightNum("curiosity") : weightNum("wonder"),
            "grounding": basisWeights["grounding"] != nil
                ? weightNum("grounding")
                : (0.55 * weightNum("restraint") + 0.45 * weightNum("skeptic")),
        ]
        let rareSum = rareW.values.reduce(0.0) { $0 + abs($1) }
        if rareSum > 1e-6 {
            rareW = rareW.mapValues { $0 / rareSum }
        }
        return rareW
    }

    /// RC3 + RC6: build clamped 6-axis RARE cvec scales with abs-sum renormalization;
    /// zeroes every axis (and effective steerScale) when castGated is true.
    public static func buildRareCvecScales(
        basisWeights: [String: Double],
        steerScale: Double,
        castGated: Bool = false,
        depthScale: Double = 0.0,
        reflectionScale: Double = 0.0,
        assistantAxisScale: Double = 0.0
    ) -> [String: Double] {
        if castGated || !steerScale.isFinite {
            return [
                "warmth": 0.0,
                "curiosity": 0.0,
                "grounding": 0.0,
                "depth": 0.0,
                "reflection": 0.0,
                "assistant_axis": 0.0,
            ]
        }
        let rareW = renormalizeRareWeights(basisWeights)
        let clampCvec: (Double) -> Double = { max(cvecScaleMin, min(cvecScaleMax, $0)) }
        let round6: (Double) -> Double = { ($0 * 1_000_000.0).rounded() / 1_000_000.0 }
        return [
            "warmth": round6(clampCvec(steerScale * (rareW["warmth"] ?? 0.0))),
            "curiosity": round6(clampCvec(steerScale * (rareW["curiosity"] ?? 0.0))),
            "grounding": round6(clampCvec(steerScale * (rareW["grounding"] ?? 0.0))),
            "depth": round6(clampOptionalAxisScale(depthScale, hi: depthScaleMax)),
            "reflection": round6(clampOptionalAxisScale(reflectionScale, hi: reflectionScaleMax)),
            "assistant_axis": round6(clampAssistantAxisScale(assistantAxisScale)),
        ]
    }

    public static func resolveControlVectorScales(_ raw: [String: Double], castGated: Bool) -> [String: Double] {
        let round4: (Double) -> Double = { ($0 * 10000.0).rounded() / 10000.0 }
        let warmth = castGated ? 0.0 : round4(clampOptionalAxisScale(raw["warmth"] ?? 0.0, hi: steerScaleMax))
        let curiosity = castGated ? 0.0 : round4(clampOptionalAxisScale(raw["curiosity"] ?? 0.0, hi: steerScaleMax))
        let grounding = castGated ? 0.0 : round4(clampOptionalAxisScale(raw["grounding"] ?? 0.0, hi: steerScaleMax))
        let depth = castGated ? 0.0 : round4(clampOptionalAxisScale(raw["depth"] ?? 0.0, hi: depthScaleMax))
        let reflection = castGated ? 0.0 : round4(clampOptionalAxisScale(raw["reflection"] ?? 0.0, hi: reflectionScaleMax))
        let assistantAxis = castGated ? 0.0 : round4(clampAssistantAxisScale(raw["assistant_axis"] ?? 0.0))
        return [
            "warmth": warmth,
            "curiosity": curiosity,
            "grounding": grounding,
            "depth": depth,
            "reflection": reflection,
            "assistant_axis": assistantAxis,
        ]
    }

    private static func isValidCvecGGUFv3(_ url: URL) -> Bool {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let sz = attrs[.size] as? NSNumber else {
            return false
        }
        let byteCount = sz.uint64Value
        guard byteCount >= 8 && byteCount <= cvecMaxFileBytes else { return false }
        guard let fh = try? FileHandle(forReadingFrom: url) else { return false }
        defer { try? fh.close() }
        guard let hdr = try? fh.read(upToCount: 8), hdr.count == 8 else { return false }
        let magic = Data(hdr[0..<4])
        let v0 = UInt32(hdr[4])
        let v1 = UInt32(hdr[5]) << 8
        let v2 = UInt32(hdr[6]) << 16
        let v3 = UInt32(hdr[7]) << 24
        let ver = v0 | v1 | v2 | v3
        return magic == Data([0x47, 0x47, 0x55, 0x46]) && ver == 3
    }

    private static func resolveContainedCvecURL(in baseDir: URL, entry: Any) -> URL? {
        let basePath = baseDir.standardizedFileURL.resolvingSymlinksInPath().path
        let prefix = basePath.hasSuffix("/") ? basePath : (basePath + "/")
        var cands: [String] = []
        if let d = entry as? [String: Any] {
            if let p = d["path"] as? String, !p.isEmpty { cands.append(p) }
            if let fn = d["filename"] as? String, !fn.isEmpty { cands.append(fn) }
        } else if let s = entry as? String, !s.isEmpty {
            cands.append(s)
        } else {
            return nil
        }
        let fm = FileManager.default
        for raw in cands {
            if raw.contains("\0") { return nil }
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            if trimmed.hasPrefix("/") {
                let absURL = URL(fileURLWithPath: trimmed).standardizedFileURL.resolvingSymlinksInPath()
                if fm.fileExists(atPath: absURL.path) && absURL.pathExtension.lowercased() == "gguf" {
                    return absURL.path.hasPrefix(prefix) ? absURL : nil
                }
                let baseName = absURL.lastPathComponent
                if !baseName.isEmpty && baseName.lowercased().hasSuffix(".gguf") {
                    let fbURL = baseDir.appendingPathComponent(baseName).standardizedFileURL.resolvingSymlinksInPath()
                    if fm.fileExists(atPath: fbURL.path) && fbURL.path.hasPrefix(prefix) {
                        return fbURL
                    }
                }
                continue
            }
            if trimmed.contains("/") || trimmed.contains("\\") || trimmed.contains("..") {
                return nil
            }
            let relURL = baseDir.appendingPathComponent(trimmed).standardizedFileURL.resolvingSymlinksInPath()
            if fm.fileExists(atPath: relURL.path) && relURL.pathExtension.lowercased() == "gguf" && relURL.path.hasPrefix(prefix) {
                return relURL
            }
        }
        return nil
    }

    /// Discovers a validated 6-axis v15 RARE bundle (fail-closed on manifest gate failure)
    /// or falls back gracefully to a legacy 5-basis directory omitting missing optional axes.
    public static func discoverControlVectorBundle(in modelDir: URL) -> ControlVectorBundle? {
        let fm = FileManager.default
        let searchDirs = [modelDir.appendingPathComponent("neuromod_bases"), modelDir]
        for dir in searchDirs {
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: dir.path, isDirectory: &isDir), isDir.boolValue else { continue }
            let manifestURL = dir.appendingPathComponent(v15RareManifestName)
            if fm.fileExists(atPath: manifestURL.path) {
                guard let data = try? Data(contentsOf: manifestURL),
                      let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                      let vectors = root["vectors"] as? [String: Any] else {
                    return nil
                }
                if let allPass = root["all_checks_pass"] {
                    guard (allPass as? Bool) == true else { return nil }
                }
                var axes: [String: URL] = [:]
                for (_, val) in vectors {
                    if let d = val as? [String: Any] {
                        if let lk = d["leak_gate_ok"] as? Bool, lk == false { return nil }
                        if let ot = d["truth_ortho_gate_ok"] as? Bool, ot == false { return nil }
                    }
                }
                for name in v15RareAxisNames {
                    guard let entry = vectors[name] else { continue }
                    guard let d = entry as? [String: Any],
                          (d["leak_gate_ok"] as? Bool) == true,
                          (d["truth_ortho_gate_ok"] as? Bool) == true else {
                        return nil
                    }
                    if let hdr = d["gguf_header"] as? [String: Any],
                       let hdrValid = hdr["valid"] as? Bool,
                       !hdrValid {
                        return nil
                    }
                    guard let url = resolveContainedCvecURL(in: dir, entry: d),
                          isValidCvecGGUFv3(url) else {
                        return nil
                    }
                    axes[name] = url
                }
                guard !axes.isEmpty else { return nil }
                let omitted = optionalCvecAxisNames.filter { axes[$0] == nil }
                let mode = v15RareAxisNames.allSatisfy({ axes[$0] != nil }) ? "v15_rare_6axis" : "v15_rare_partial"
                return ControlVectorBundle(
                    mode: mode,
                    bundleDir: dir,
                    manifestPresent: true,
                    allGatesOK: true,
                    axes: axes,
                    omittedOptionalAxes: omitted
                )
            }

            var legacyAxes: [String: URL] = [:]
            let metaURL = dir.appendingPathComponent(legacyBasisMetaName)
            var hasMeta = false
            if fm.fileExists(atPath: metaURL.path) {
                hasMeta = true
                guard let data = try? Data(contentsOf: metaURL),
                      let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                    return nil
                }
                if let basesMap = root["bases"] as? [String: Any] {
                    for name in neuromodBasisNames + v15RareAxisNames {
                        guard let entry = basesMap[name] else { continue }
                        if let d = entry as? [String: Any], (d["valid"] as? Bool) == false {
                            return nil
                        }
                        if let url = resolveContainedCvecURL(in: dir, entry: entry), isValidCvecGGUFv3(url) {
                            legacyAxes[name] = url
                        }
                    }
                }
                for name in v15RareAxisNames where legacyAxes[name] == nil {
                    guard let entry = root[name] else { continue }
                    if let d = entry as? [String: Any], (d["valid"] as? Bool) == false {
                        return nil
                    }
                    if let url = resolveContainedCvecURL(in: dir, entry: entry), isValidCvecGGUFv3(url) {
                        legacyAxes[name] = url
                    }
                }
            }
            for name in neuromodBasisNames where legacyAxes[name] == nil {
                let cand = dir.appendingPathComponent("neuromod_\(name).gguf")
                if fm.fileExists(atPath: cand.path), isValidCvecGGUFv3(cand) {
                    legacyAxes[name] = cand
                }
            }
            for name in v15RareAxisNames where legacyAxes[name] == nil {
                let cand = dir.appendingPathComponent("\(name).gguf")
                if fm.fileExists(atPath: cand.path), isValidCvecGGUFv3(cand) {
                    legacyAxes[name] = cand
                }
            }
            if !legacyAxes.isEmpty {
                let omitted = optionalCvecAxisNames.filter { legacyAxes[$0] == nil }
                let mode: String
                if v15RareAxisNames.allSatisfy({ legacyAxes[$0] != nil }) {
                    mode = "v15_rare_6axis"
                } else if hasMeta || neuromodBasisNames.contains(where: { fm.fileExists(atPath: dir.appendingPathComponent("neuromod_\($0).gguf").path) }) {
                    mode = "legacy_5basis"
                } else {
                    mode = "v15_rare_partial"
                }
                return ControlVectorBundle(
                    mode: mode,
                    bundleDir: dir,
                    manifestPresent: false,
                    allGatesOK: true,
                    axes: legacyAxes,
                    omittedOptionalAxes: omitted
                )
            }
        }
        return nil
    }

    /// Detects a GGUF brain (e.g. DeepSeek-V4.1-Flash-1214 split shards) inside `modelDir`.
    public static func resolveGGUFEntry(in modelDir: URL) -> URL? {
        guard let items = try? FileManager.default.contentsOfDirectory(at: modelDir, includingPropertiesForKeys: [.fileSizeKey], options: [.skipsHiddenFiles]) else {
            return nil
        }
        let auxTokens = ["mmproj", "lora", "cvector", "dspark", "draft", "imatrix", "neuromod_", "assistant_axis"]
        let ggufs = items.filter { url in
            let low = url.lastPathComponent.lowercased()
            guard low.hasSuffix(".gguf") else { return false }
            if auxAxisFilenames.contains(low) { return false }
            return !auxTokens.contains(where: { low.contains($0) })
        }.sorted { $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending }
        if let firstShard = ggufs.first(where: { $0.lastPathComponent.lowercased().contains("-00001-of-") }) {
            return firstShard
        }
        return ggufs.first
    }

    // Track synced conversation state strictly inside engineQueue to avoid cross-chat leaks and double-prefills.
    private var kvPristine = false
    private var syncedConvID: String?
    private var syncedSystemPrompt: String?
    private var syncedReasoningEffort: Int?
    private var syncedLastMessageID: String?
    private var lastKnownContextTokens: Int = 0
    private var loadedContextLimit: Int = contextLimit

    public init() {}

    deinit {
        closeSyncInternal()
    }

    public static func memorySnapshot() -> (now: UInt64, peak: UInt64, available: UInt64) {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.stride / MemoryLayout<natural_t>.stride)
        let rc = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { iPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), iPtr, &count)
            }
        }
        let nowBytes = (rc == KERN_SUCCESS) ? UInt64(info.phys_footprint) : 0
        let peakBytes: UInt64 = (rc == KERN_SUCCESS && info.ledger_phys_footprint_peak > 0) ? UInt64(info.ledger_phys_footprint_peak) : 0
        let availBytes = UInt64(os_proc_available_memory())
        return (nowBytes, peakBytes, availBytes)
    }

    public static func clampedExpertCacheMB(
        requested: Int,
        miniCPM5Active: Bool = false,
        kvMode: MiniCPM5KVMode,
        ctx: Int = 32_768,
        implicitCausalMaskless: Bool = false
    ) -> Int {
        let snap = memorySnapshot()
        let (sumBytes, overflow) = snap.now.addingReportingOverflow(snap.available)
        let headroomMB = overflow
            ? (miniCPM5Active ? miniCPM5JetsamCapMiB : soloJetsamCapMiB)
            : Int(min(sumBytes / (1024 * 1024), UInt64(Int.max)))
        if miniCPM5Active {
            guard requested > 0 else { return 0 }
            let singleReserve = miniCPM5NonCacheReserveMiB(ctx: ctx, kvMode: kvMode, implicitCausalMaskless: implicitCausalMaskless)
            let requiredFloorMB = miniCPM5NonRoutedMiB + singleReserve + miniCPM5MinSafeAvailMiB
            let maxSafe = max(0, min(miniCPM5MaxExpertCacheMiB, headroomMB - requiredFloorMB))
            return min(requested, maxSafe)
        }
        return clampedExpertCacheMB(requested: requested, currentFootprintBytes: snap.now, availableBytes: snap.available, miniCPM5Active: false)
    }

    public static func clampedExpertCacheMB(
        requested: Int,
        miniCPM5Active: Bool = false,
        qwen4Active: Bool = false,
        hasDFlash2: Bool = false,
        hasNativeMTP: Bool = true,
        ctx: Int = qwen4ContextLimit,
        ubatch: Int = 256
    ) -> Int {
        let snap = memorySnapshot()
        return clampedExpertCacheMB(
            requested: requested,
            currentFootprintBytes: snap.now,
            availableBytes: snap.available,
            miniCPM5Active: miniCPM5Active,
            qwen4Active: qwen4Active,
            hasDFlash2: hasDFlash2,
            hasNativeMTP: hasNativeMTP,
            ctx: ctx,
            ubatch: ubatch
        )
    }

    public static func clampedExpertCacheMB(
        requested: Int,
        currentFootprintBytes: UInt64,
        availableBytes: UInt64,
        miniCPM5Active: Bool = false,
        ds41Active: Bool = false,
        qwen4Active: Bool = false,
        hasDFlash2: Bool = false,
        hasNativeMTP: Bool = true,
        ctx: Int = qwen4ContextLimit,
        ubatch: Int = 256
    ) -> Int {
        let (sumBytes, overflow) = currentFootprintBytes.addingReportingOverflow(availableBytes)
        let headroomMB = overflow
            ? ((qwen4Active || miniCPM5Active) ? qwen4JetsamCapMiB : soloJetsamCapMiB)
            : Int(min(sumBytes / (1024 * 1024), UInt64(Int.max)))
        if qwen4Active {
            let fixed = qwen4FixedBudgetMiB(ctx: ctx, ubatch: ubatch, hasDFlash2: hasDFlash2, hasNativeMTP: hasNativeMTP)
            let maxRaw = Int((Double(headroomMB) - fixed - Double(qwen4MinSafeAvailMiB)).rounded(.down))
            let maxSafe = max(512, min(qwen4MaxExpertCacheMiB, maxRaw))
            guard requested > 0 else { return maxSafe }
            return min(requested, maxSafe)
        }
        if miniCPM5Active {
            guard requested > 0 else { return 0 }
            let requiredFloorMB = miniCPM5NonRoutedMiB + miniCPM5NonCacheReserveMiB + miniCPM5MinSafeAvailMiB
            let maxSafe = max(0, min(miniCPM5MaxExpertCacheMiB, headroomMB - requiredFloorMB))
            return min(requested, maxSafe)
        }
        if ds41Active {
            // [DEVICE CAPTURE REQUIRED] to itemize DS41 kv/compute/ring/app out of soloFixedResidentFloorMiB.
            let maxSafe = max(0, min(soloMaxExpertCacheMiB, headroomMB - soloFixedResidentFloorMiB - soloMinSafeAvailMiB))
            return min(requested, maxSafe)
        }
        let maxSafe = max(256, headroomMB - qwen4LegacyReserveMiB)
        return min(requested, maxSafe)
    }

    public static func defaultExpertCacheMB(
        solo763BActive: Bool = false,
        miniCPM5Active: Bool = false,
        qwen4Active: Bool = false,
        hasDFlash2: Bool = false,
        hasNativeMTP: Bool = true,
        availableBytes: UInt64? = nil
    ) -> Int {
        let totalRAM = ProcessInfo.processInfo.physicalMemory
        if solo763BActive { return totalRAM >= 10_000_000_000 ? soloMaxExpertCacheMiB : 1536 }
        let availBytes = availableBytes ?? UInt64(os_proc_available_memory())
        let availMB = Int(min(availBytes / (1024 * 1024), UInt64(Int.max)))
        if qwen4Active {
            // availMB is already net of baseline 85 MiB app overhead; subtract it exactly once.
            let postAppFixed = qwen4FixedBudgetMiB(ctx: qwen4ContextLimit, ubatch: 256, hasDFlash2: hasDFlash2, hasNativeMTP: hasNativeMTP) - qwen4AppOverheadMiB
            if availMB > Int(postAppFixed.rounded(.up)) + qwen4MinSafeAvailMiB {
                let raw = Int((Double(availMB) - postAppFixed - Double(qwen4MinSafeAvailMiB)).rounded(.down))
                return max(512, min(qwen4MaxExpertCacheMiB, raw))
            }
            return totalRAM >= 10_000_000_000 ? qwen4DynamicMaxExpertCacheMiB(hasDFlash2: hasDFlash2, hasNativeMTP: hasNativeMTP) : 1536
        }
        // availMB is already net of baseline 85 MiB app overhead; include miniCPM5NonRoutedMiB once.
        let postAppReserveMB = miniCPM5Active ? (miniCPM5NonRoutedMiB + (miniCPM5NonCacheReserveMiB - 85)) : (qwen4LegacyReserveMiB - 85)
        let minSafeMB = miniCPM5Active ? miniCPM5MinSafeAvailMiB : 0
        let requiredPostAppMB = postAppReserveMB + minSafeMB
        let capMB = miniCPM5Active ? miniCPM5MaxExpertCacheMiB : 3584
        if availMB > requiredPostAppMB {
            let floorMB = miniCPM5Active ? 512 : 1536
            return max(floorMB, min(capMB, availMB - requiredPostAppMB))
        }
        if miniCPM5Active { return totalRAM >= 10_000_000_000 ? miniCPM5MaxExpertCacheMiB : 1536 }
        return totalRAM >= 10_000_000_000 ? 3584 : 1536
    }

    /// Adaptive speculative draft step budget g mapped fail-closed strictly for critical hardware distress.
    public static func adaptiveDraftG(for state: ProcessInfo.ThermalState) -> Int {
        switch state {
        case .nominal, .fair, .serious: return 3
        case .critical: return 0
        @unknown default: return 0
        }
    }

    /// Qwen4-35B-A3B blk.40 native MTP verify-batch draft budget (n_max=7 -> B=8; 0 only at critical distress).
    public static func qwen4AdaptiveDraftBudget(for state: ProcessInfo.ThermalState) -> Int {
        switch state {
        case .nominal, .fair, .serious: return 7
        case .critical: return 0
        @unknown default: return 0
        }
    }

    /// Thermal cache eviction fraction; zero soft throttling below critical hardware distress.
    public static func thermalEvictPct(for state: ProcessInfo.ThermalState) -> Int {
        switch state {
        case .nominal, .fair, .serious: return 0
        case .critical: return 100
        @unknown default: return 100
        }
    }

    /// Live thermal draft-G refresher wired to ProcessInfo.thermalStateDidChangeNotification (no POSIX setenv race).
    @discardableResult
    public static func refreshThermalStateEnv() -> Int {
        let g = Self.adaptiveDraftG(for: ProcessInfo.processInfo.thermalState)
        thermalDraftGLock.withLock { $0 = g }
        return g
    }

    /// Fail-closed Jetsam watermark shedder backed by os_proc_available_memory() (DS-763B S12 parity; MiniCPM5 & Qwen4 6144 MiB FG profiles).
    public static func jetsamSafeShedPlan(requestedIncomingMiB: Int, currentCacheMiB: Int, thermalState: ProcessInfo.ThermalState = ProcessInfo.processInfo.thermalState, reusablePoolMiB: Int = 0, miniCPM5Active: Bool = false, qwen4Active: Bool = false) -> (allow: Bool, evictMiB: Int, availMiB: Int) {
        let capMiB = (qwen4Active || miniCPM5Active) ? qwen4JetsamCapMiB : soloJetsamCapMiB
        let maxCacheMiB = qwen4Active ? qwen4MaxExpertCacheMiB : (miniCPM5Active ? miniCPM5MaxExpertCacheMiB : soloMaxExpertCacheMiB)
        let minSafeMiB = qwen4Active ? qwen4MinSafeAvailMiB : (miniCPM5Active ? miniCPM5MinSafeAvailMiB : soloMinSafeAvailMiB)
        let availMiB = Int(UInt64(os_proc_available_memory()) / (1024 * 1024))
        let physMiB = max(capMiB, Int(ProcessInfo.processInfo.physicalMemory / (1024 * 1024)))
        guard availMiB > 0, availMiB <= physMiB, requestedIncomingMiB >= 0, requestedIncomingMiB <= capMiB, currentCacheMiB >= 0, currentCacheMiB <= capMiB, reusablePoolMiB >= 0, reusablePoolMiB <= maxCacheMiB else {
            return (false, max(0, currentCacheMiB), availMiB)
        }
        let effectiveAvailMiB = min(availMiB, capMiB)
        let capNeed = max(0, (currentCacheMiB + requestedIncomingMiB) - maxCacheMiB)
        let warnAvailMiB = (qwen4Active || miniCPM5Active) ? minSafeMiB : soloWarnAvailMiB
        let warnNeed = effectiveAvailMiB < warnAvailMiB ? max(0, warnAvailMiB - effectiveAvailMiB) : 0
        let thermNeed = (currentCacheMiB * Self.thermalEvictPct(for: thermalState)) / 100
        let evictMiB = min(currentCacheMiB, max(capNeed, max(warnNeed, thermNeed)))
        let reusedMiB = min(requestedIncomingMiB, reusablePoolMiB)
        let projAvail = effectiveAvailMiB - (requestedIncomingMiB - reusedMiB)
        let projCache = currentCacheMiB - evictMiB + requestedIncomingMiB
        let safe = projAvail >= minSafeMiB && projCache <= maxCacheMiB
        return (safe, evictMiB, effectiveAvailMiB)
    }

    private static let perfLogQueue = DispatchQueue(label: "mochi.engine.perflog", qos: .utility)

    /// Appends a bounded single-line performance sample to Library/Caches/mochi-perf.log for sustained thermal/speed tracking.
    public static func recordPerfTelemetry(_ stats: EngineTelemetry, cacheMB: Int, deepMode: Bool) {
        guard stats.decodeTokPerSec > 0 || stats.prefillSeconds > 0 else { return }
        let thermal: String
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: thermal = "nominal"
        case .fair: thermal = "fair"
        case .serious: thermal = "serious"
        case .critical: thermal = "critical"
        @unknown default: thermal = "unknown"
        }
        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime]
        let ts = iso.string(from: Date())
        let peakMB = Int(stats.peakFootprintBytes / (1024 * 1024))
        let nowMB = Int(stats.currentFootprintBytes / (1024 * 1024))
        let availMB = Int(stats.availableBytes / (1024 * 1024))
        let line = String(
            format: "%@\ttok_s=%.2f\tprefill_s=%.2f\tdecode_s=%.2f\tp=%ld\tg=%ld\tctx=%ld\tcache=%ld\tpeak=%ld\tnow=%ld\tavail=%ld\ttherm=%@\tdeep=%ld",
            ts,
            stats.decodeTokPerSec,
            stats.prefillSeconds,
            stats.decodeSeconds,
            stats.promptTokens,
            stats.generatedTokens,
            stats.contextTokens,
            cacheMB,
            peakMB,
            nowMB,
            availMB,
            thermal,
            deepMode ? 1 : 0
        )
        perfLogQueue.async {
            let fm = FileManager.default
            guard let cachesDir = fm.urls(for: .cachesDirectory, in: .userDomainMask).first else { return }
            let logURL = cachesDir.appendingPathComponent("mochi-perf.log")
            try? fm.createDirectory(at: cachesDir, withIntermediateDirectories: true)
            var lines: [String] = []
            if let existing = try? String(contentsOf: logURL, encoding: .utf8) {
                lines = existing.split(separator: "\n").map(String.init)
            }
            lines.append(line)
            if lines.count > 200 {
                lines = Array(lines.suffix(200))
            }
            let payload = lines.joined(separator: "\n") + "\n"
            try? payload.write(to: logURL, atomically: true, encoding: .utf8)
        }
    }

    public var isLoaded: Bool {
        loadedLock.withLock { $0 }
    }

    /// Resolves a versioned cache file inside `Library/Caches` (never in `Documents/`) for TensorFold's
    /// 8-bit resident weights cache (~2.3 GB), pruning stale files from older builds and skipping if disk is tight.
    private static func residentCacheFilePath(for modelDir: URL) -> String? {
        let fm = FileManager.default
        guard let cachesDir = fm.urls(for: .cachesDirectory, in: .userDomainMask).first else {
            return nil
        }
        try? fm.createDirectory(at: cachesDir, withIntermediateDirectories: true)

        let modelTag = modelDir.lastPathComponent
            .replacingOccurrences(of: "[^A-Za-z0-9._-]", with: "_", options: .regularExpression)
        let targetName = "tf-resident-q8-\(modelTag)-\(tensorFoldCommitTag).bin"
        let targetURL = cachesDir.appendingPathComponent(targetName)

        // Remove stale caches from prior engine builds or other variants.
        if let items = try? fm.contentsOfDirectory(at: cachesDir, includingPropertiesForKeys: nil) {
            for item in items where item.lastPathComponent.hasPrefix("tf-resident-q8-") && item.lastPathComponent != targetName {
                try? fm.removeItem(at: item)
            }
        }

        if fm.fileExists(atPath: targetURL.path) {
            return targetURL.path
        }

        // Only create a new 2.3 GB cache file when >= 5.5 GB free disk space is available.
        let vals = try? cachesDir.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        let freeBytes = vals?.volumeAvailableCapacityForImportantUsage ?? 0
        guard freeBytes >= 5_500_000_000 else {
            return nil
        }
        return targetURL.path
    }

    private func configureEnvironment(modelDir: URL, cacheMB: Int, systemPrompt: String?) {
        let isMiniCPM5 = Self.isMiniCPM5Model(in: modelDir)
        let isQwen4 = !isMiniCPM5 && Self.isQwen4Model(in: modelDir)
        let hasNativeMTP = isQwen4 && Self.hasNativeMTP(in: modelDir)
        let hasDFlash2 = isQwen4 && !hasNativeMTP && Self.hasDFlash2(in: modelDir)
        let clamped: Int
        if isQwen4 {
            // Ignore legacy DS-1214 1920 MiB cap when loading Qwen4; let exact Qwen4 budget govern Tier-1.
            let reqQ4 = (cacheMB == Self.soloMaxExpertCacheMiB || cacheMB <= 0) ? Self.qwen4MaxExpertCacheMiB : cacheMB
            clamped = Self.clampedExpertCacheMB(
                requested: reqQ4,
                miniCPM5Active: false,
                qwen4Active: true,
                hasDFlash2: hasDFlash2,
                hasNativeMTP: hasNativeMTP,
                ctx: Self.qwen4ContextLimit,
                ubatch: 256
            )
        } else if isMiniCPM5 {
            clamped = Self.clampedExpertCacheMB(requested: cacheMB, miniCPM5Active: true, kvMode: .tail2Q8Q4, ctx: 32_768)
        } else {
            clamped = Self.clampedExpertCacheMB(requested: cacheMB, miniCPM5Active: false)
        }
        let cachePath = Self.residentCacheFilePath(for: modelDir)
        let solo763BActive = !isMiniCPM5 && !isQwen4 && Self.envFlagEnabled("TF_SOLO_763B_ACTIVE")
        let effectiveCacheMiB = solo763BActive ? min(clamped, Self.soloMaxExpertCacheMiB) : clamped
        let shedPlan = Self.jetsamSafeShedPlan(requestedIncomingMiB: 0, currentCacheMiB: effectiveCacheMiB, miniCPM5Active: isMiniCPM5, qwen4Active: isQwen4)
        let shouldInstallObserver = Self.thermalObserverLock.withLock { installed -> Bool in
            if installed { return false }
            installed = true
            return true
        }
        if shouldInstallObserver {
            NotificationCenter.default.addObserver(forName: ProcessInfo.thermalStateDidChangeNotification, object: nil, queue: nil) { _ in _ = Self.refreshThermalStateEnv() }
        }
        let draftG = Self.refreshThermalStateEnv()
        let warmPath = modelDir.appendingPathComponent("q4_warmlist.bin")
        let warmExists = isQwen4 && FileManager.default.fileExists(atPath: warmPath.path)
        let spPath = modelDir.appendingPathComponent("q4_trunk_superpack.bin")
        let spExists = isQwen4 && FileManager.default.fileExists(atPath: spPath.path)
        let dvPath = modelDir.appendingPathComponent("q4_mtp_dv64k_freq.bin")
        let dvExists = isQwen4 && FileManager.default.fileExists(atPath: dvPath.path)
        let dsparkPath = modelDir.appendingPathComponent("dspark.gguf")
        // Wrap all POSIX setenv/unsetenv calls under envLock (non-recursive; do not call envFlagEnabled inside).
        Self.envLock.withLock {
            setenv("TF_QWEN4_ROUTED", "1", 1)
            setenv("TF_QWEN4_RESIDENT_Q8", "1", 1)
            if let cachePath {
                // Persist 8-bit quantized resident weights in Library/Caches (3x faster cold load)
                // and load into non-evictable placed buffers (MAP=0) for honest RAM accounting and zero page-eviction stalls.
                setenv("TF_QWEN4_RESIDENT_Q8_FILE", cachePath, 1)
                setenv("TF_QWEN4_RESIDENT_Q8_MAP", "0", 1)
            } else {
                unsetenv("TF_QWEN4_RESIDENT_Q8_FILE")
                unsetenv("TF_QWEN4_RESIDENT_Q8_MAP")
            }
            setenv("TF_QWEN4_GPU_WARM", "1", 1)
            setenv("TF_QWEN4_GPU_WARM_GAP_US", "1000", 1)
            setenv("TF_QWEN4_EXPERT_SPLIT", "1", 1)
            setenv("TF_QWEN4_EXPERT_FORECAST_SRC", "1", 1)
            setenv("TF_QWEN4_EXPERT_FORECAST", "4", 1)
            setenv("TF_QWEN4_EXPERT_AHEAD_BATCH", "2", 1)
            setenv("TF_QWEN4_EXPERT_AHEAD_QOS", "1", 1)
            setenv("TF_QWEN4_EXPERT_AHEAD_JOIN", "1", 1)
            setenv("TF_QWEN4_EXPERT_AHEAD_HOSTK", "1", 1)
            setenv("TF_QWEN4_PREFILL_LAYER_MAJOR", "1", 1)
            setenv("TF_QWEN4_TG32", "3", 1)
            setenv("TF_QWEN4_MOE_SERIAL", "3", 1)
            setenv("TF_QWEN4_MOE_SERIAL_T", "1", 1)
            setenv("TF_SOLO_763B_DRAFT_G", String(draftG), 1)
            if isQwen4 {
                unsetenv("TF_SOLO_763B_ACTIVE")
                unsetenv("TF_SOLO_763B_S12_STREAMER")
                unsetenv("TF_SOLO_763B_MODEL_ID")
                setenv("TF_SOLO_763B_JETSAM_SAFE", shedPlan.allow ? "1" : "0", 1)
                setenv("TF_SOLO_763B_EVICT_MIB", String(shedPlan.evictMiB), 1)
                setenv("TF_SOLO_763B_EXPERTS_PER_LAYER", String(Self.qwen4RoutedExpertsPerLayer), 1)
                setenv("TF_SOLO_763B_IO_ALIGN", String(Self.soloPageAlignBytes), 1)
                setenv("MOCHI_Q4_CTX", String(Self.qwen4ContextLimit), 1)
                setenv("MOCHI_UBATCH", "256", 0)
                if warmExists {
                    setenv("MOCHI_Q4_WARMLIST_PATH", warmPath.path, 1)
                } else {
                    unsetenv("MOCHI_Q4_WARMLIST_PATH")
                }
                if dvExists {
                    setenv("MOCHI_Q4_MTP_DV_PATH", dvPath.path, 1)
                } else {
                    unsetenv("MOCHI_Q4_MTP_DV_PATH")
                }
                if hasDFlash2 {
                    setenv("MOCHI_Q4_DSPARK_PATH", dsparkPath.path, 1)
                } else {
                    unsetenv("MOCHI_Q4_DSPARK_PATH")
                }
                if spExists {
                    setenv("MOCHI_Q4_SUPERPACK_PATH", spPath.path, 1)
                } else {
                    unsetenv("MOCHI_Q4_SUPERPACK_PATH")
                }
            } else if isMiniCPM5 {
                unsetenv("TF_SOLO_763B_ACTIVE")
                unsetenv("TF_SOLO_763B_S12_STREAMER")
                unsetenv("TF_SOLO_763B_MODEL_ID")
                unsetenv("TF_SOLO_763B_EXPERTS_PER_LAYER")
                unsetenv("MOCHI_Q4_CTX")
                unsetenv("MOCHI_Q4_WARMLIST_PATH")
                unsetenv("MOCHI_Q4_MTP_DV_PATH")
                unsetenv("MOCHI_Q4_DSPARK_PATH")
                unsetenv("MOCHI_Q4_SUPERPACK_PATH")
                setenv("TF_SOLO_763B_JETSAM_SAFE", shedPlan.allow ? "1" : "0", 1)
                setenv("TF_SOLO_763B_EVICT_MIB", String(shedPlan.evictMiB), 1)
                setenv("TF_SOLO_763B_IO_ALIGN", String(Self.soloPageAlignBytes), 1)
            } else {
                unsetenv("MOCHI_Q4_CTX")
                unsetenv("MOCHI_Q4_WARMLIST_PATH")
                unsetenv("MOCHI_Q4_MTP_DV_PATH")
                unsetenv("MOCHI_Q4_DSPARK_PATH")
                unsetenv("MOCHI_Q4_SUPERPACK_PATH")
                setenv("TF_SOLO_763B_S12_STREAMER", Self.solo763BStreamerCore, 1)
                setenv("TF_SOLO_763B_MODEL_ID", Self.solo763BModelID, 1)
                setenv("TF_SOLO_763B_JETSAM_SAFE", shedPlan.allow ? "1" : "0", 1)
                setenv("TF_SOLO_763B_EVICT_MIB", String(shedPlan.evictMiB), 1)
                setenv("TF_SOLO_763B_EXPERTS_PER_LAYER", String(Self.soloRoutedExpertsPerLayer), 1)
                setenv("TF_SOLO_763B_IO_ALIGN", String(Self.soloPageAlignBytes), 1)
            }
            setenv("TF_QWEN4_EXPERT_CACHE_MB", String(effectiveCacheMiB), 1)
            if let sys = systemPrompt, !sys.isEmpty {
                setenv("TF_QWEN4_SYSTEM", sys, 1)
            } else {
                unsetenv("TF_QWEN4_SYSTEM")
            }
        }
    }

    public func load(
        modelDir: URL,
        cacheMB: Int = 0,
        systemPrompt: String? = nil,
        reasoningEffort: Int = 1
    ) async throws -> EngineTelemetry {
        try await withCheckedThrowingContinuation { cont in
            engineQueue.async { [weak self] in
                guard let self else {
                    cont.resume(throwing: MochiEngineError.notLoaded)
                    return
                }
                let resolvedGGUFURL = Self.resolveGGUFEntry(in: modelDir)
                if resolvedGGUFURL != nil &&
                    MochiSolo763BMetalStreamer.pollLiveThermalState() == .critical {
                    cont.resume(throwing: MochiEngineError.thermalCritical)
                    return
                }
                self.closeSyncInternal()
                self.configureEnvironment(modelDir: modelDir, cacheMB: cacheMB, systemPrompt: systemPrompt)
                if let ggufURL = resolvedGGUFURL {
                    let isMiniCPM5 = Self.isMiniCPM5Model(path: ggufURL.path) || Self.isMiniCPM5Model(path: modelDir.path)
                    let isQwen4 = !isMiniCPM5 && (Self.isQwen4Model(in: modelDir) || Self.isQwen4Model(path: ggufURL.path))
                    let hasNativeMTP = isQwen4 && Self.hasNativeMTP(in: modelDir)
                    let hasDFlash2 = isQwen4 && !hasNativeMTP && Self.hasDFlash2(in: modelDir)
                    let effCtx = isQwen4 ? Self.qwen4ContextLimit : (isMiniCPM5 ? 32_768 : Self.contextLimit)
                    // ds4_open() configures the bounded staging ring before calling mochi_mtlio_init(),
                    // avoiding the redundant 8 x 4 MiB = 32 MiB cold-start allocation spike.
                    let effKVMode: MiniCPM5KVMode = .tail2Q8Q4
                    let snapPre = Self.memorySnapshot()
                    let clamped: Int
                    if isQwen4 {
                        let reqQ4 = (cacheMB == Self.soloMaxExpertCacheMiB || cacheMB <= 0) ? Self.qwen4MaxExpertCacheMiB : cacheMB
                        clamped = Self.clampedExpertCacheMB(
                            requested: reqQ4,
                            currentFootprintBytes: snapPre.now,
                            availableBytes: snapPre.available,
                            miniCPM5Active: false,
                            ds41Active: false,
                            qwen4Active: true,
                            hasDFlash2: hasDFlash2,
                            hasNativeMTP: hasNativeMTP,
                            ctx: effCtx,
                            ubatch: 256
                        )
                    } else if isMiniCPM5 {
                        clamped = Self.clampedExpertCacheMB(requested: cacheMB, miniCPM5Active: true, kvMode: effKVMode, ctx: 32_768)
                    } else {
                        clamped = Self.clampedExpertCacheMB(
                            requested: cacheMB,
                            currentFootprintBytes: snapPre.now,
                            availableBytes: snapPre.available,
                            miniCPM5Active: false,
                            ds41Active: true
                        )
                    }
                    var dsStats = MochiDS4Stats()
                    let dsPtr = ggufURL.path.withCString { cPath in
                        ds4_open(cPath, Int32(effCtx), Int32(clamped), &dsStats)
                    }
                    let snap = Self.memorySnapshot()
                    let err = Self.cError(&dsStats.error_name)
                    guard let ds = dsPtr else {
                        cont.resume(throwing: MochiEngineError.loadFailed(err.isEmpty ? "DS4OpenFailed" : err))
                        return
                    }
                    _ = modelDir.path.withCString { dirPtr in mochi_ep2_set_model_dir(dirPtr) }
                    self.ds4Session = ds
                    self.loadedContextLimit = effCtx
                    self.loadedLock.withLock { $0 = true }
                    self.kvPristine = false
                    self.syncedConvID = nil
                    self.syncedSystemPrompt = systemPrompt
                    self.syncedLastMessageID = nil
                    self.lastKnownContextTokens = 0
                    if let sys = systemPrompt, !sys.isEmpty {
                        _ = sys.withCString { ptr in ds4_set_system(ds, ptr, strlen(ptr)) }
                    }
                    _ = ds4_set_thinking(ds, Int32(reasoningEffort))
                    self.syncedReasoningEffort = reasoningEffort
                    // Keep DeepSeek-V4.1 wake-up fast (~5s): defer system-prompt prefill to the first user turn
                    // (ds4_chat_role increments KV cleanly from kv_tokens) instead of blocking "Waking up...".
                    self.kvPristine = true
                    self.exportDeviceTelemetrySync()
                    var t = EngineTelemetry()
                    t.loadSeconds = dsStats.load_seconds
                    t.contextTokens = self.lastKnownContextTokens
                    t.peakFootprintBytes = snap.peak
                    t.currentFootprintBytes = snap.now
                    t.availableBytes = snap.available
                    cont.resume(returning: t)
                    return
                }
                var stats = TFQwen4Stats()
                let s = modelDir.path.withCString { cPath in
                    tf_qwen4_open(cPath, Self.contextLimit, &stats)
                }
                let snap = Self.memorySnapshot()
                let err = Self.cError(&stats.error_name)
                guard let sessionPtr = s else {
                    cont.resume(throwing: MochiEngineError.loadFailed(err.isEmpty ? "OpenFailed" : err))
                    return
                }
                self.session = sessionPtr
                self.loadedLock.withLock { $0 = true }
                self.kvPristine = false
                self.syncedConvID = nil
                self.syncedSystemPrompt = systemPrompt
                self.syncedLastMessageID = nil
                self.lastKnownContextTokens = 0
                _ = tf_qwen4_set_thinking(sessionPtr, Int32(reasoningEffort))
                self.syncedReasoningEffort = reasoningEffort

                if let sys = systemPrompt, !sys.isEmpty {
                    var primeStats = TFQwen4Stats()
                    let prc = tf_qwen4_prime(sessionPtr, &primeStats)
                    self.kvPristine = (prc == 0)
                    self.lastKnownContextTokens = Int(primeStats.context_tokens)
                } else {
                    self.kvPristine = true
                }

                var t = EngineTelemetry()
                t.loadSeconds = stats.load_seconds
                t.contextTokens = self.lastKnownContextTokens
                t.peakFootprintBytes = snap.peak
                t.currentFootprintBytes = snap.now
                t.availableBytes = snap.available
                cont.resume(returning: t)
            }
        }
    }

    /// Synchronizes thread state cleanly without wiping TensorFold's KV/DeltaNet prefix when continuing the active chat.
    /// Returns `true` when the engine reset/reseeded (so the caller knows to re-inject self-state growth context).
    @discardableResult
    public func syncConversation(
        convID: String,
        lastMessageID: String?,
        systemPrompt: String,
        reasoningEffort: Int,
        history: [(role: String, content: String)],
        forceReset: Bool = false
    ) async throws -> Bool {
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Bool, Error>) in
            engineQueue.async { [weak self] in
                guard let self, (self.session != nil || self.ds4Session != nil) else {
                    cont.resume(throwing: MochiEngineError.notLoaded)
                    return
                }

                let systemMatches = (self.syncedSystemPrompt == systemPrompt)
                let effortMatches = (self.syncedReasoningEffort == reasoningEffort)
                let isDS4 = (self.ds4Session != nil)

                // Pristine shortcut: ONLY safe when the engine truly holds an empty freshly primed stream (fixes cross-chat leak).
                if !forceReset && self.kvPristine && history.isEmpty && systemMatches && (isDS4 || effortMatches) {
                    if let ds = self.ds4Session, !effortMatches {
                        _ = ds4_set_thinking(ds, Int32(reasoningEffort))
                        self.syncedReasoningEffort = reasoningEffort
                    }
                    self.syncedConvID = convID
                    self.syncedLastMessageID = nil
                    cont.resume(returning: false)
                    return
                }

                let canReusePrefix = !forceReset
                    && !self.kvPristine
                    && (self.syncedConvID == convID)
                    && systemMatches
                    && (isDS4 || effortMatches)
                    && (self.syncedLastMessageID == lastMessageID)
                    && !(self.syncedLastMessageID == nil && !history.isEmpty)

                if canReusePrefix {
                    if let ds = self.ds4Session, !effortMatches {
                        _ = ds4_set_thinking(ds, Int32(reasoningEffort))
                        self.syncedReasoningEffort = reasoningEffort
                    }
                    cont.resume(returning: false)
                    return
                }

                if let ds = self.ds4Session {
                    _ = ds4_reset(ds)
                    self.kvPristine = false
                    self.lastKnownContextTokens = 0
                    if !systemMatches {
                        _ = systemPrompt.withCString { ptr in ds4_set_system(ds, ptr, strlen(ptr)) }
                        self.syncedSystemPrompt = systemPrompt
                    }
                    _ = ds4_set_thinking(ds, Int32(reasoningEffort))
                    self.syncedReasoningEffort = reasoningEffort
                    for msg in history {
                        _ = msg.role.withCString { rPtr in
                            msg.content.withCString { cPtr in
                                ds4_seed_turn(ds, rPtr, strlen(rPtr), cPtr, strlen(cPtr))
                            }
                        }
                    }
                    if history.isEmpty {
                        var dsStats = MochiDS4Stats()
                        let prc = ds4_prime(ds, &dsStats)
                        self.kvPristine = (prc == 0)
                        self.lastKnownContextTokens = (prc == 0 && (systemPrompt.isEmpty || dsStats.context_tokens > 0))
                            ? Int(dsStats.context_tokens)
                            : min(self.loadedContextLimit, Self.estimateSeededTokens(systemPrompt: systemPrompt, history: []))
                    } else {
                        self.lastKnownContextTokens = min(
                            self.loadedContextLimit,
                            Self.estimateSeededTokens(systemPrompt: systemPrompt, history: history)
                        )
                    }
                    self.syncedConvID = convID
                    self.syncedLastMessageID = lastMessageID
                    cont.resume(returning: true)
                    return
                }

                guard let s = self.session else {
                    cont.resume(throwing: MochiEngineError.notLoaded)
                    return
                }
                _ = tf_qwen4_reset(s)
                self.kvPristine = false
                self.lastKnownContextTokens = 0
                if !systemMatches {
                    _ = systemPrompt.withCString { ptr in
                        tf_qwen4_set_system(s, ptr, strlen(ptr))
                    }
                    self.syncedSystemPrompt = systemPrompt
                }
                _ = tf_qwen4_set_thinking(s, Int32(reasoningEffort))
                self.syncedReasoningEffort = reasoningEffort

                for msg in history {
                    _ = msg.role.withCString { rPtr in
                        msg.content.withCString { cPtr in
                            tf_qwen4_seed_turn(s, rPtr, strlen(rPtr), cPtr, strlen(cPtr))
                        }
                    }
                }
                if history.isEmpty {
                    var stats = TFQwen4Stats()
                    let prc = tf_qwen4_prime(s, &stats)
                    self.kvPristine = (prc == 0)
                    self.lastKnownContextTokens = (prc == 0 && (systemPrompt.isEmpty || stats.context_tokens > 0))
                        ? Int(stats.context_tokens)
                        : min(self.loadedContextLimit, Self.estimateSeededTokens(systemPrompt: systemPrompt, history: []))
                } else {
                    self.lastKnownContextTokens = min(
                        self.loadedContextLimit,
                        Self.estimateSeededTokens(systemPrompt: systemPrompt, history: history)
                    )
                }

                self.syncedConvID = convID
                self.syncedLastMessageID = lastMessageID
                cont.resume(returning: true)
            }
        }
    }

    private static func estimateSeededTokens(
        systemPrompt: String,
        history: [(role: String, content: String)]
    ) -> Int {
        // Byte-bound (~3 UTF-8 bytes/token) + chat framing until exact prefill count returns.
        let sysBytes = systemPrompt.utf8.count
        let histBytes = history.reduce(0) { $0 + $1.role.utf8.count + $1.content.utf8.count + 24 }
        return max(0, (sysBytes + histBytes + 2) / 3 + 16)
    }

    public func currentContextTokens() async -> Int {
        await withCheckedContinuation { cont in
            engineQueue.async { [weak self] in
                cont.resume(returning: self?.lastKnownContextTokens ?? 0)
            }
        }
    }

    public func currentContextLimit() async -> Int {
        await withCheckedContinuation { cont in
            engineQueue.async { [weak self] in
                cont.resume(returning: self?.loadedContextLimit ?? Self.contextLimit)
            }
        }
    }

    public func markSynced(convID: String, lastMessageID: String) {
        engineQueue.async { [weak self] in
            self?.syncedConvID = convID
            self?.syncedLastMessageID = lastMessageID
        }
    }

    /// Applies or clears a per-layer control vector on the active DS4 engine session.
    /// Pass nil or an empty array to clear any active control vector.
    @discardableResult
    public func setControlVector(
        data: [Float]?,
        nEmbd: Int32,
        ilStart: Int32 = -1,
        ilEnd: Int32 = -1
    ) -> Int32 {
        engineQueue.sync {
            guard let ds = self.ds4Session else { return -1 }
            guard let data, !data.isEmpty else {
                return ds4_set_cvec(ds, nil, 0, 0, -1, -1)
            }
            return data.withUnsafeBufferPointer { buf in
                guard let base = buf.baseAddress else {
                    return ds4_set_cvec(ds, nil, 0, 0, -1, -1)
                }
                return ds4_set_cvec(ds, base, buf.count, nEmbd, ilStart, ilEnd)
            }
        }
    }

    private static func applyLogitBias(ds: OpaquePointer, logitBias: [Int: Float]) -> Int32 {
        if logitBias.isEmpty {
            return ds4_set_logit_bias(ds, nil, nil, 0)
        }
        let sortedEntries = logitBias
            .filter { $0.key >= 0 && $0.key <= Int(Int32.max) && $0.value.isFinite }
            .sorted { $0.key < $1.key }
        if sortedEntries.isEmpty {
            return ds4_set_logit_bias(ds, nil, nil, 0)
        }
        let tokens = sortedEntries.map { Int32($0.key) }
        let biases = sortedEntries.map { $0.value }
        return tokens.withUnsafeBufferPointer { tokBuf in
            biases.withUnsafeBufferPointer { biasBuf in
                guard let tokBase = tokBuf.baseAddress, let biasBase = biasBuf.baseAddress else {
                    return ds4_set_logit_bias(ds, nil, nil, 0)
                }
                return ds4_set_logit_bias(ds, tokBase, biasBase, tokBuf.count)
            }
        }
    }

    /// Applies or clears per-token logit biases on the active DS4 engine session.
    /// Pass an empty dictionary to clear any active logit bias.
    @discardableResult
    public func setLogitBias(_ logitBias: [Int: Float]) -> Int32 {
        engineQueue.sync {
            guard let ds = self.ds4Session else { return -1 }
            return Self.applyLogitBias(ds: ds, logitBias: logitBias)
        }
    }

    public func generate(
        role: String = "user",
        userText: String,
        maxTokens: Int = 2560,
        temperature: Float = 1.0,
        topP: Float = 0.95,
        minP: Float = 0.05,
        presencePenalty: Float = 0.25,
        logitBias: [Int: Float] = [:],
        reasoningEffort: Int? = nil,
        thinkBudgetTokens: Int? = nil,
        shouldCancel: @escaping @Sendable () -> Bool,
        onChunk: @escaping @Sendable (String) -> Void
    ) async throws -> EngineTelemetry {
        if ProcessInfo.processInfo.thermalState == .critical {
            throw MochiEngineError.thermalCritical
        }
        return try await withCheckedThrowingContinuation { cont in
            engineQueue.async { [weak self] in
                guard let self, (self.session != nil || self.ds4Session != nil) else {
                    cont.resume(throwing: MochiEngineError.notLoaded)
                    return
                }

                self.kvPristine = false
                if let ds = self.ds4Session {
                    if let overrideEffort = reasoningEffort, self.syncedReasoningEffort != overrideEffort {
                        _ = ds4_set_thinking(ds, Int32(overrideEffort))
                        self.syncedReasoningEffort = overrideEffort
                    }
                    _ = ds4_set_sampling(ds, topP, presencePenalty)
                    _ = ds4_set_min_p(ds, minP)
                    _ = Self.applyLogitBias(ds: ds, logitBias: logitBias)
                } else if let s = self.session {
                    if let overrideEffort = reasoningEffort, self.syncedReasoningEffort != overrideEffort {
                        _ = tf_qwen4_set_thinking(s, Int32(overrideEffort))
                        self.syncedReasoningEffort = overrideEffort
                    }
                    _ = tf_qwen4_set_sampling(s, topP, presencePenalty)
                }

                final class Box {
                    let shouldCancel: () -> Bool
                    let onChunk: (String) -> Void
                    var utf8Carry: [UInt8] = []
                    var thinkTracker: ThinkBudgetTracker
                    var abortedByThermalOrCancel = false
                    init(_ shouldCancel: @escaping () -> Bool, _ onChunk: @escaping (String) -> Void, thinkBudgetTokens: Int?) {
                        self.shouldCancel = shouldCancel
                        self.onChunk = onChunk
                        self.thinkTracker = ThinkBudgetTracker(budgetPieces: thinkBudgetTokens ?? 0)
                    }

                    /// Decodes complete UTF-8 scalar prefixes cleanly, carrying incomplete trailing bytes across pieces.
                    func feedBytes(_ ptr: UnsafePointer<CChar>, count: Int) {
                        let raw = UnsafeRawBufferPointer(start: ptr, count: count)
                        if utf8Carry.isEmpty {
                            let bytes = Array(raw)
                            let ready = Self.completeUTF8Length(bytes)
                            if ready > 0 {
                                let piece = String(decoding: bytes[0..<ready], as: UTF8.self)
                                thinkTracker.observeText(piece)
                                onChunk(piece)
                            }
                            if ready < bytes.count {
                                utf8Carry.append(contentsOf: bytes[ready...])
                            }
                        } else {
                            utf8Carry.append(contentsOf: raw)
                            let ready = Self.completeUTF8Length(utf8Carry)
                            if ready > 0 {
                                let piece = String(decoding: utf8Carry[0..<ready], as: UTF8.self)
                                thinkTracker.observeText(piece)
                                onChunk(piece)
                                utf8Carry.removeFirst(ready)
                            }
                        }
                    }

                    func flushCarry() {
                        if !utf8Carry.isEmpty {
                            let piece = String(decoding: utf8Carry, as: UTF8.self)
                            thinkTracker.observeText(piece)
                            onChunk(piece)
                            utf8Carry.removeAll(keepingCapacity: false)
                        }
                    }

                    private static func completeUTF8Length(_ bytes: [UInt8]) -> Int {
                        let n = bytes.count
                        if n == 0 { return 0 }
                        // Walk back at most 3 bytes to inspect the final UTF-8 lead byte.
                        var i = n - 1
                        var contCount = 0
                        while i >= 0 && contCount < 3 && (bytes[i] & 0xC0) == 0x80 {
                            i -= 1
                            contCount += 1
                        }
                        guard i >= 0 else { return n }
                        let lead = bytes[i]
                        let expected: Int
                        if (lead & 0x80) == 0 {
                            expected = 1
                        } else if (lead & 0xE0) == 0xC0 {
                            expected = 2
                        } else if (lead & 0xF0) == 0xE0 {
                            expected = 3
                        } else if (lead & 0xF8) == 0xF0 {
                            expected = 4
                        } else {
                            return n
                        }
                        let available = n - i
                        return (available < expected) ? i : n
                    }
                }

                let box = Box(shouldCancel, onChunk, thinkBudgetTokens: thinkBudgetTokens)
                let opaque = Unmanaged.passRetained(box).toOpaque()

                if let ds = self.ds4Session {
                    var dsStats = MochiDS4Stats()
                    let dsCallback: MochiDS4Piece = { userPtr, bytes, len in
                        guard let userPtr else { return 1 }
                        let ctx = Unmanaged<Box>.fromOpaque(userPtr).takeUnretainedValue()
                        if let bytes, len > 0 {
                            ctx.feedBytes(bytes, count: len)
                            ctx.thinkTracker.noteTokenCallback()
                        }
                        if ProcessInfo.processInfo.thermalState == .critical || ctx.shouldCancel() {
                            ctx.abortedByThermalOrCancel = true
                            return 1
                        }
                        if ctx.thinkTracker.triggered {
                            return 1
                        }
                        return 0
                    }
                    let rc: Int32 = role.withCString { rolePtr in
                        userText.withCString { ptr in
                            ds4_chat_role(ds, rolePtr, strlen(rolePtr), ptr, strlen(ptr), Int32(max(1, maxTokens)), temperature, dsCallback, opaque, &dsStats)
                        }
                    }
                    box.flushCarry()
                    let hitThink = box.thinkTracker.triggered
                    let hitAbort = box.abortedByThermalOrCancel
                    Unmanaged<Box>.fromOpaque(opaque).release()
                    let rawErr = Self.cError(&dsStats.error_name)
                    let wasCancelled = hitAbort || (!hitThink && rawErr == "Cancelled")
                    let hitLimit = (rc == 0 && rawErr == "TokenLimit")
                    if rc != 0 || hitThink || wasCancelled {
                        self.kvPristine = false
                        self.syncedConvID = nil
                        self.syncedLastMessageID = nil
                        self.lastKnownContextTokens = 0
                    } else {
                        self.lastKnownContextTokens = Int(dsStats.context_tokens)
                    }
                    self.exportDeviceTelemetrySync()
                    let snap = Self.memorySnapshot()
                    var out = EngineTelemetry()
                    out.prefillSeconds = dsStats.prefill_seconds
                    out.decodeSeconds = dsStats.decode_seconds
                    out.prefillTokPerSec = dsStats.prefill_tokens_per_second
                    out.decodeTokPerSec = dsStats.decode_tokens_per_second
                    out.promptTokens = Int(dsStats.prompt_tokens)
                    out.generatedTokens = Int(dsStats.generated)
                    out.contextTokens = Int(dsStats.context_tokens)
                    out.peakFootprintBytes = snap.peak
                    out.currentFootprintBytes = snap.now
                    out.availableBytes = snap.available
                    out.hitTokenLimit = hitLimit
                    out.hitThinkBudget = hitThink
                    out.wasCancelled = wasCancelled
                    out.errorName = (rc == 0 || hitThink || wasCancelled) ? "" : rawErr
                    cont.resume(returning: out)
                    return
                }

                guard let s = self.session else {
                    Unmanaged<Box>.fromOpaque(opaque).release()
                    cont.resume(throwing: MochiEngineError.notLoaded)
                    return
                }
                var stats = TFQwen4Stats()

                let callback: TFQwen4Piece = { userPtr, bytes, len in
                    guard let userPtr else { return 1 }
                    let ctx = Unmanaged<Box>.fromOpaque(userPtr).takeUnretainedValue()
                    if let bytes, len > 0 {
                        ctx.feedBytes(bytes, count: len)
                        ctx.thinkTracker.noteTokenCallback()
                    }
                    if ProcessInfo.processInfo.thermalState == .critical || ctx.shouldCancel() {
                        ctx.abortedByThermalOrCancel = true
                        return 1
                    }
                    if ctx.thinkTracker.triggered {
                        return 1
                    }
                    return 0
                }

                let rc: Int32 = role.withCString { rolePtr in
                    userText.withCString { ptr in
                        tf_qwen4_chat_role(s, rolePtr, strlen(rolePtr), ptr, strlen(ptr), max(1, maxTokens), temperature, callback, opaque, &stats)
                    }
                }
                box.flushCarry()
                let hitThink = box.thinkTracker.triggered
                let hitAbort = box.abortedByThermalOrCancel
                Unmanaged<Box>.fromOpaque(opaque).release()

                let rawErr = Self.cError(&stats.error_name)
                let wasCancelled = hitAbort || (!hitThink && rawErr == "Cancelled")
                let hitLimit = (rc == 0 && rawErr == "TokenLimit")
                if rc != 0 || hitThink || wasCancelled {
                    // Force clean re-seed on next turn after ContextFull, failed turn, cancel, or budget-interrupted think.
                    self.kvPristine = false
                    self.syncedConvID = nil
                    self.syncedLastMessageID = nil
                    self.lastKnownContextTokens = 0
                } else {
                    self.lastKnownContextTokens = Int(stats.context_tokens)
                }

                let snap = Self.memorySnapshot()
                var out = EngineTelemetry()
                out.prefillSeconds = stats.prefill_seconds
                out.decodeSeconds = stats.decode_seconds
                out.prefillTokPerSec = stats.prefill_tokens_per_second
                out.decodeTokPerSec = stats.decode_tokens_per_second
                out.promptTokens = Int(stats.prompt_tokens)
                out.generatedTokens = Int(stats.generated)
                out.contextTokens = Int(stats.context_tokens)
                out.peakFootprintBytes = snap.peak
                out.currentFootprintBytes = snap.now
                out.availableBytes = snap.available
                out.hitTokenLimit = hitLimit
                out.hitThinkBudget = hitThink
                out.wasCancelled = wasCancelled
                out.errorName = (rc == 0 || hitThink || wasCancelled) ? "" : rawErr
                cont.resume(returning: out)
            }
        }
    }

    public func invalidateSyncedConversation() {
        engineQueue.async { [weak self] in
            self?.kvPristine = false
            self?.syncedConvID = nil
            self?.syncedLastMessageID = nil
            self?.lastKnownContextTokens = 0
        }
    }

    public func unload() async {
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            engineQueue.async { [weak self] in
                self?.closeSyncInternal()
                cont.resume()
            }
        }
    }

    public func closeSync() {
        engineQueue.sync {
            closeSyncInternal()
        }
    }

    private func exportDeviceTelemetrySync() {
        guard let ds = self.ds4Session else { return }
        var buf = [CChar](repeating: 0, count: 4096)
        let rc = ds4_get_telemetry_json(ds, &buf, buf.count)
        guard rc > 0 else { return }
        let len = Int(rc)
        guard len < buf.count else { return }
        let data = buf.prefix(len).withUnsafeBytes { Data($0) }
        guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else { return }
        let outURL = docs.appendingPathComponent("mochi_device_telemetry.json")
        try? data.write(to: outURL, options: .atomic)
    }

    private func closeSyncInternal() {
        if let ds = ds4Session {
            ds4Session = nil
            loadedLock.withLock { $0 = false }
            kvPristine = false
            syncedConvID = nil
            syncedSystemPrompt = nil
            syncedReasoningEffort = nil
            syncedLastMessageID = nil
            lastKnownContextTokens = 0
            ds4_close(ds)
        }
        if let s = session {
            session = nil
            loadedLock.withLock { $0 = false }
            kvPristine = false
            syncedConvID = nil
            syncedSystemPrompt = nil
            syncedReasoningEffort = nil
            syncedLastMessageID = nil
            lastKnownContextTokens = 0
            tf_qwen4_close(s)
        }
        mochi_ep2_clear_model_dir()
    }

    private static func cError(_ errTuple: inout (CChar, CChar, CChar, CChar, CChar, CChar, CChar, CChar,
                                                 CChar, CChar, CChar, CChar, CChar, CChar, CChar, CChar,
                                                 CChar, CChar, CChar, CChar, CChar, CChar, CChar, CChar,
                                                 CChar, CChar, CChar, CChar, CChar, CChar, CChar, CChar,
                                                 CChar, CChar, CChar, CChar, CChar, CChar, CChar, CChar,
                                                 CChar, CChar, CChar, CChar, CChar, CChar, CChar, CChar,
                                                 CChar, CChar, CChar, CChar, CChar, CChar, CChar, CChar,
                                                 CChar, CChar, CChar, CChar, CChar, CChar, CChar, CChar)) -> String {
        withUnsafeBytes(of: &errTuple) { buf in
            let ptr = buf.bindMemory(to: CChar.self).baseAddress!
            return String(cString: ptr)
        }
    }
}
