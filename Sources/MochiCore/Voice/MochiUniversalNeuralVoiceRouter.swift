// MochiUniversalNeuralVoiceRouter.swift
// Clean-Room Swift 6 Core #11: All-Language Zero-OS-Fallback Neural Voice Router (V-JP-01 + V-JP-02).
// Pure Apple Foundation stdlib, 0 GPU, 0 network, 0 OS voice fallback, 0 force-unwraps, strict Sendable.
import Foundation

public enum VoiceRouterError: Error, Equatable, Sendable {
    case neuralModelMissing, modelDigestMismatch, unsafeVoicePath, invalidTextInput, emptyVoiceMap, routerClosed
}
public enum VoicePlatform: String, Equatable, Sendable { case iosApp = "ios_app", portableMDrive = "portable_m_drive" }
public enum VoiceLanguage: String, Equatable, Sendable, CaseIterable { case en, ja, th, zh, ko, ru, ar, hi, vi, fr, de, es }
public enum VoiceDispatchMode: String, Equatable, Sendable { case nativeLangID = "native_lang_id", phoneticBridge = "phonetic_bridge" }
public enum OpenJTalkSource: String, Equatable, Sendable {
    case bundleMain = "bundle_open_jtalk_dic", documentsVoice = "docs_open_jtalk_dic"
    case portableMDrive = "m_drive_open_jtalk_dic", kanaRomajiBridge = "ja_kana_romaji_bridge"
}
public struct VoiceAssetProbe: Equatable, Sendable {
    public let platform: VoicePlatform; public let voiceRootPath: String; public let modelPresent: Bool; public let configPresent: Bool
    public let modelSHA256: String; public let expectedModelSHA256: String; public let bundleDictPresent: Bool; public let docsDictPresent: Bool; public let mDriveDictPresent: Bool; public let nativeLangIDs: [String: Int32]
    public init(platform: VoicePlatform, voiceRootPath: String, modelPresent: Bool, configPresent: Bool, modelSHA256: String, expectedModelSHA256: String, bundleDictPresent: Bool, docsDictPresent: Bool, mDriveDictPresent: Bool, nativeLangIDs: [String: Int32]) {
        self.platform = platform; self.voiceRootPath = voiceRootPath; self.modelPresent = modelPresent; self.configPresent = configPresent; self.modelSHA256 = modelSHA256
        self.expectedModelSHA256 = expectedModelSHA256; self.bundleDictPresent = bundleDictPresent; self.docsDictPresent = docsDictPresent; self.mDriveDictPresent = mDriveDictPresent; self.nativeLangIDs = nativeLangIDs
    }
}
public struct ResolvedVoiceRuntime: Equatable, Sendable {
    public let platform: VoicePlatform; public let voiceRootPath: String; public let modelName: String; public let openJTalkSource: OpenJTalkSource; public let openJTalkActive: Bool
    public let nativeLangIDs: [String: Int32]; public let hostCTraceBytes: Int; public let gpuWatts: Double; public let cloudCalls: Int; public let costUSD: Double; public let osVoiceFallbackAllowed: Bool
}
public struct ScriptRun: Equatable, Sendable { public let language: VoiceLanguage; public let rawText: String }
public struct VoiceSegmentPlan: Equatable, Sendable {
    public let clauseIndex: Int; public let runIndex: Int; public let language: VoiceLanguage; public let mode: VoiceDispatchMode; public let languageID: Int32
    public let payload: String; public let speakerID: Int32; public let noiseScale: Double; public let lengthScale: Double; public let noiseW: Double; public let sentenceSilenceSec: Double; public let estimatedMs: Double; public let osVoiceFallbackUsed: Bool
}
public struct VoiceSynthesisPlan: Equatable, Sendable {
    public let platform: VoicePlatform; public let openJTalkSource: OpenJTalkSource; public let clauseCount: Int; public let segments: [VoiceSegmentPlan]
    public let firstClauseTtfbMs: Double; public let osVoiceFallbackUsed: Bool; public let gpuWatts: Double; public let hostCTraceBytes: Int; public let planFNV1a64: String
}

public actor MochiUniversalNeuralVoiceRouter {
    public static let canonicalModelFile = "tsukuyomi.onnx"; public static let canonicalConfigFile = "tsukuyomi.onnx.json"
    public static let maxInputScalars = 8192; public static let defaultMaxClauseScalars = 96; public static let maxStreamingTtfbMs = 420.0
    public static let noiseScale = 0.50; public static let lengthScale = 1.12; public static let noiseW = 0.75; public static let sentenceSilenceSec = 0.18
  private static let dosRes:Set<String>=["con","prn","aux","nul","com1","com2","com3","com4","com5","com6","com7","com8","com9","lpt1","lpt2","lpt3","lpt4","lpt5","lpt6","lpt7","lpt8","lpt9"]
  private static let koL=["g","kk","n","d","tt","r","m","b","pp","s","ss","","j","jj","ch","k","t","p","h"]
  private static let koV=["a","ae","ya","yae","eo","e","yeo","ye","o","wa","wae","oe","yo","u","wo","we","wi","yu","eu","ui","i"]
  private static let koT=["","k","k","k","n","n","n","t","l","k","m","p","l","l","p","l","m","p","p","t","t","ng","t","t","k","t","p","t"]
  private static let ruTab=["a","b","v","g","d","e","zh","z","i","y","k","l","m","n","o","p","r","s","t","u","f","kh","ts","ch","sh","shch","","y","","e","yu","ya"]
  private static let hiraTab=["a","a","i","i","u","u","e","e","o","o","ka","ga","ki","gi","ku","gu","ke","ge","ko","go","sa","za","shi","ji","su","zu","se","ze","so","zo","ta","da","chi","ji","t","tsu","zu","te","de","to","do","na","ni","nu","ne","no","ha","ba","pa","hi","bi","pi","fu","bu","pu","he","be","pe","ho","bo","po","ma","mi","mu","me","mo","ya","ya","yu","yu","yo","yo","ra","ri","ru","re","ro","wa","wa","wi","we","wo","n","vu","ka","ke"]
  private static let thTab:[UInt32:String]=[0x0E01:"k",0x0E02:"kh",0x0E03:"kh",0x0E04:"kh",0x0E05:"kh",0x0E06:"kh",0x0E07:"ng",0x0E08:"ch",0x0E09:"ch",0x0E0A:"ch",0x0E0B:"s",0x0E0C:"ch",0x0E0D:"y",0x0E0E:"d",0x0E0F:"t",0x0E10:"th",0x0E11:"th",0x0E12:"th",0x0E13:"n",0x0E14:"d",0x0E15:"t",0x0E16:"th",0x0E17:"th",0x0E18:"th",0x0E19:"n",0x0E1A:"b",0x0E1B:"p",0x0E1C:"ph",0x0E1D:"f",0x0E1E:"ph",0x0E1F:"f",0x0E20:"ph",0x0E21:"m",0x0E22:"y",0x0E23:"r",0x0E24:"rue",0x0E25:"l",0x0E26:"lue",0x0E27:"w",0x0E28:"s",0x0E29:"s",0x0E2A:"s",0x0E2B:"h",0x0E2C:"l",0x0E2D:"o",0x0E2E:"h",0x0E30:"a",0x0E31:"a",0x0E32:"a",0x0E33:"am",0x0E34:"i",0x0E35:"i",0x0E36:"ue",0x0E37:"ue",0x0E38:"u",0x0E39:"u",0x0E40:"e",0x0E41:"ae",0x0E42:"o",0x0E43:"ai",0x0E44:"ai",0x0E47:"",0x0E48:"",0x0E49:"",0x0E4A:"",0x0E4B:"",0x0E4C:""]
  private static let arTab:[UInt32:String]=[0x0621:"a",0x0622:"a",0x0623:"a",0x0625:"i",0x0627:"a",0x0628:"b",0x0629:"a",0x062A:"t",0x062B:"th",0x062C:"j",0x062D:"h",0x062E:"kh",0x062F:"d",0x0630:"dh",0x0631:"r",0x0632:"z",0x0633:"s",0x0634:"sh",0x0635:"s",0x0636:"d",0x0637:"t",0x0638:"z",0x0639:"a",0x063A:"gh",0x0641:"f",0x0642:"q",0x0643:"k",0x0644:"l",0x0645:"m",0x0646:"n",0x0647:"h",0x0648:"w",0x0649:"a",0x064A:"y",0x064E:"a",0x064F:"u",0x0650:"i"]
  private static let hiVow:[UInt32:String]=[0x0905:"a",0x0906:"aa",0x0907:"i",0x0908:"ii",0x0909:"u",0x090A:"uu",0x090F:"e",0x0910:"ai",0x0913:"o",0x0914:"au",0x0902:"n",0x0903:"h"]
  private static let hiCon:[UInt32:String]=[0x0915:"k",0x0916:"kh",0x0917:"g",0x0918:"gh",0x091A:"ch",0x091B:"chh",0x091C:"j",0x091D:"jh",0x091F:"t",0x0920:"th",0x0921:"d",0x0922:"dh",0x0923:"n",0x0924:"t",0x0925:"th",0x0926:"d",0x0927:"dh",0x0928:"n",0x092A:"p",0x092B:"ph",0x092C:"b",0x092D:"bh",0x092E:"m",0x092F:"y",0x0930:"r",0x0932:"l",0x0935:"v",0x0936:"sh",0x0937:"sh",0x0938:"s",0x0939:"h"]
  private static let hiMat:[UInt32:String]=[0x093E:"aa",0x093F:"i",0x0940:"ii",0x0941:"u",0x0942:"uu",0x0947:"e",0x0948:"ai",0x094B:"o",0x094C:"au"]
  private static let zhPin:[UInt32:String]=[0x4F60:"ni",0x597D:"hao",0x4E16:"shi",0x754C:"jie",0x8C22:"xie",0x6211:"wo",0x662F:"shi",0x5929:"tian",0x6C14:"qi",0x4ECA:"jin",0x65E5:"ri",0x826F:"liang",0x4E2D:"zhong",0x6587:"wen"]
  private static let jaKanji:[UInt32:String]=[0x4ECA:"ima",0x65E5:"nichi",0x826F:"yo",0x5929:"ten",0x6C17:"ki",0x6C14:"ki",0x4E16:"se",0x754C:"kai",0x79C1:"watashi",0x6211:"ware",0x662F:"ze",0x4E2D:"naka",0x6587:"bun",0x597D:"su",0x8B1D:"sha",0x8C22:"sha",0x672C:"hon",0x8A9E:"go",0x4EBA:"hito",0x6642:"toki",0x5E74:"toshi",0x6708:"tsuki",0x6C34:"mizu",0x5C71:"yama",0x5927:"oo",0x5C0F:"chii",0x5FC3:"kokoro",0x7A7A:"sora",0x5B66:"gaku",0x751F:"sei",0x5148:"sen"]
  private static let jaComp:[UInt64:String]=[(0x4ECA<<32)|0x65E5:"kyou",(0x65E5<<32)|0x672C:"nihon",(0x5929<<32)|0x6C17:"tenki",(0x5929<<32)|0x6C14:"tenki",(0x4E16<<32)|0x754C:"sekai",(0x5148<<32)|0x751F:"sensei"]
  private static let latFold:[UInt32:String]=[0x00DF:"ss",0x00E4:"ae",0x00C4:"ae",0x00F6:"oe",0x00D6:"oe",0x00FC:"ue",0x00DC:"ue",0x00F1:"ny",0x00D1:"ny",0x00E7:"s",0x00C7:"s",0x0153:"eu",0x0152:"eu",0x0110:"d",0x0111:"d",0x01A0:"o",0x01A1:"o",0x01AF:"u",0x01B0:"u",0x00E0:"a",0x00E1:"a",0x00E2:"a",0x00E3:"a",0x00E8:"e",0x00E9:"e",0x00EA:"e",0x00EC:"i",0x00ED:"i",0x00EE:"i",0x00F2:"o",0x00F3:"o",0x00F4:"o",0x00F5:"o",0x00F9:"u",0x00FA:"u",0x00FB:"u",0x00FD:"y",0x00DD:"y",0x00C0:"a",0x00C1:"a",0x00C2:"a",0x00C8:"e",0x00C9:"e",0x00CA:"e",0x00CC:"i",0x00CD:"i",0x00D2:"o",0x00D3:"o",0x00D4:"o",0x00D9:"u",0x00DA:"u"]
  private static let esWords:Set<String>=["hola","gracias","buenos","buenas","como","estas","adios"]; private static let frWords:Set<String>=["bonjour","merci","salut","bonsoir","comment"]
  private static let deWords:Set<String>=["guten","danke","hallo","morgen","schoen"]; private static let viWords:Set<String>=["xin","chao","cam","viet"]
    private var runtime: ResolvedVoiceRuntime; private var closed: Bool = false

    public init(probe: VoiceAssetProbe) throws { self.runtime = try Self.resolveVoiceAssets(probe) }
    public func currentRuntime() throws -> ResolvedVoiceRuntime { guard closed == false else { throw VoiceRouterError.routerClosed }; return runtime }
    public func shutdown() { closed = true }
    public static func isHex64(_ s: String) -> Bool { let bs = Array(s.utf8); guard bs.count == 64 else { return false }; for b in bs { if ((b >= 48 && b <= 57) || (b >= 97 && b <= 102)) == false { return false } }; return true }
    public static func constantTimeEqual(_ a: String, _ b: String) -> Bool { let ba = Array(a.utf8); let bb = Array(b.utf8); guard ba.count == bb.count else { return false }; var d: UInt8 = 0; for i in 0..<ba.count { d |= ba[i] ^ bb[i] }; return d == 0 }
    public static func isSafeVoiceRoot(_ path: String, platform: VoicePlatform) -> Bool {
        guard path.isEmpty == false, path.utf8.count <= 180 else { return false }
        for b in path.utf8 { if b < 32 || b > 126 { return false } }
        if path.contains("..") || path.contains("\\\\") || path.contains("~") { return false }
        let low = path.lowercased()
        if platform == .portableMDrive {
            guard low == "m:\\data\\voice" || low.hasPrefix("m:\\data\\voice\\"), low.contains("/") == false else { return false }
            let tail = String(low.dropFirst(2)); if tail.contains(":") { return false }
            for seg in tail.split(separator: "\\") {
                let ss = String(seg); if ss.hasSuffix(".") || ss.hasSuffix(" ") { return false }
                let stem = ss.split(separator: ".").first.map(String.init) ?? ""; if dosRes.contains(stem) { return false }
            }
            return true
        }
        if low.contains("\\") || low.contains(":") { return false }
        return path == "Bundle/Voice" || path.hasPrefix("Bundle/Voice/") || path == "Documents/Voice" || path.hasPrefix("Documents/Voice/")
    }
    public static func resolveVoiceAssets(_ probe: VoiceAssetProbe) throws -> ResolvedVoiceRuntime {
        guard probe.modelPresent, probe.configPresent else { throw VoiceRouterError.neuralModelMissing }
        guard isHex64(probe.modelSHA256), isHex64(probe.expectedModelSHA256), constantTimeEqual(probe.modelSHA256, probe.expectedModelSHA256) else { throw VoiceRouterError.modelDigestMismatch }
        guard isSafeVoiceRoot(probe.voiceRootPath, platform: probe.platform) else { throw VoiceRouterError.unsafeVoicePath }
        var cleanIDs: [String: Int32] = [:]; for (k, v) in probe.nativeLangIDs { if v >= 0 { cleanIDs[k.lowercased()] = v } }
        guard let _ = cleanIDs["en"] else { throw VoiceRouterError.emptyVoiceMap }
        let dictSrc: OpenJTalkSource; let dictOn: Bool
        if probe.platform == .iosApp {
            if probe.bundleDictPresent { dictSrc = .bundleMain; dictOn = true } else if probe.docsDictPresent { dictSrc = .documentsVoice; dictOn = true } else { dictSrc = .kanaRomajiBridge; dictOn = false }
        } else {
            if probe.mDriveDictPresent { dictSrc = .portableMDrive; dictOn = true } else { dictSrc = .kanaRomajiBridge; dictOn = false }
        }
        return ResolvedVoiceRuntime(platform: probe.platform, voiceRootPath: probe.voiceRootPath, modelName: canonicalModelFile, openJTalkSource: dictSrc, openJTalkActive: dictOn, nativeLangIDs: cleanIDs, hostCTraceBytes: 0, gpuWatts: 0.0, cloudCalls: 0, costUSD: 0.0, osVoiceFallbackAllowed: false)
    }
    public static func stripMarkdownLinear(_ raw: String) -> String {
        let scs = Array(raw.unicodeScalars); var out: [UnicodeScalar] = []; var i = 0; let n = scs.count
        while i < n {
            if i + 2 < n && scs[i].value == 0x60 && scs[i + 1].value == 0x60 && scs[i + 2].value == 0x60 {
                i += 3; while i + 2 < n && (scs[i].value == 0x60 && scs[i + 1].value == 0x60 && scs[i + 2].value == 0x60) == false { i += 1 }
                i = min(n, i + 3); if let sp = UnicodeScalar(0x20) { out.append(sp) }; continue
            }
            if i + 1 < n && scs[i].value == 0x5F && scs[i + 1].value == 0x5F { i += 2; continue }
            if scs[i].value == 0x5B {
                var j = i + 1; while j < n && j - i <= 256 && (scs[j].value == 0x5D) == false && (scs[j].value == 0x0A) == false { j += 1 }
                if j + 1 < n && scs[j].value == 0x5D && scs[j + 1].value == 0x28 {
                    var k = j + 2; while k < n && k - j <= 512 && (scs[k].value == 0x29) == false && (scs[k].value == 0x0A) == false { k += 1 }
                    if k < n && scs[k].value == 0x29 { for t in (i + 1)..<j { out.append(scs[t]) }; i = k + 1; continue }
                }
            }
            let v = scs[i].value; if v == 0x60 || v == 0x2A || v == 0x7E || v == 0x23 { i += 1; continue }
            out.append(scs[i]); i += 1
        }
        return String(String.UnicodeScalarView(out))
    }
    private static func isClauseTerm(_ v: UInt32, prev: UInt32, next: UInt32) -> Bool {
        if v == 0x002E { return ((prev >= 0x30 && prev <= 0x39) && (next >= 0x30 && next <= 0x39)) == false }
        return v == 0x0021 || v == 0x003F || v == 0x000A || v == 0x3002 || v == 0xFF01 || v == 0xFF1F || v == 0x061F || v == 0x0964
    }
    private static func isSecBreak(_ v: UInt32) -> Bool { v == 0x002C || v == 0x003B || v == 0x3001 || v == 0xFF0C || v == 0x060C || v == 0x0020 }
    public static func splitMultilingualClauses(_ text: String, maxScalars: Int = defaultMaxClauseScalars) throws -> [String] {
        let scs = Array(text.unicodeScalars); guard scs.count <= maxInputScalars, maxScalars >= 16, maxScalars <= 128 else { throw VoiceRouterError.invalidTextInput }
        for sc in scs {
            let v = sc.value
            if v == 0x00 || (v >= 0x01 && v <= 0x08) || v == 0x0B || v == 0x0C || (v >= 0x0E && v <= 0x1F) || v == 0x7F || (v >= 0x202A && v <= 0x202E) || (v >= 0x2066 && v <= 0x2069) { throw VoiceRouterError.invalidTextInput }
        }
        let cScs = Array(stripMarkdownLinear(text).unicodeScalars); var rawCl: [String] = []; var cur: [UnicodeScalar] = []
        for idx in 0..<cScs.count {
            let v = cScs[idx].value; let pv = idx > 0 ? cScs[idx - 1].value : 0; let nv = idx + 1 < cScs.count ? cScs[idx + 1].value : 0; cur.append(cScs[idx])
            if isClauseTerm(v, prev: pv, next: nv) {
                let s = String(String.UnicodeScalarView(cur)).trimmingCharacters(in: .whitespacesAndNewlines); if s.isEmpty == false { rawCl.append(s) }; cur = []
            }
        }
        let tail = String(String.UnicodeScalarView(cur)).trimmingCharacters(in: .whitespacesAndNewlines); if tail.isEmpty == false { rawCl.append(tail) }
        var out: [String] = []; for cl in rawCl { out.append(contentsOf: chunkPayload(cl, maxScalars: maxScalars)) }; return out
    }
    private static func classifyLatinRun(_ text: String) -> VoiceLanguage {
        for sc in text.unicodeScalars { let v = sc.value; if v == 0x0110 || v == 0x0111 || v == 0x01A0 || v == 0x01A1 || v == 0x01AF || v == 0x01B0 || (v >= 0x1EA0 && v <= 0x1EF9) { return .vi } }
        for sc in text.unicodeScalars { let v = sc.value; if v == 0x00DF || v == 0x00E4 || v == 0x00F6 || v == 0x00FC || v == 0x00C4 || v == 0x00D6 || v == 0x00DC { return .de } }
        for sc in text.unicodeScalars { let v = sc.value; if v == 0x00F1 || v == 0x00D1 || v == 0x00BF || v == 0x00A1 { return .es } }
        for sc in text.unicodeScalars { let v = sc.value; if v == 0x00E7 || v == 0x00C7 || v == 0x0153 || v == 0x0152 || v == 0x00EA || v == 0x00E8 || v == 0x00E9 || v == 0x00E0 || v == 0x00F9 { return .fr } }
        for w in text.lowercased().split(whereSeparator: { ch in ch.isLetter == false }).map(String.init) { if viWords.contains(w) { return .vi }; if esWords.contains(w) { return .es }; if frWords.contains(w) { return .fr }; if deWords.contains(w) { return .de } }
        return .en
    }
    private static func rawBucket(_ v: UInt32, hasKana: Bool) -> String? {
        if (v >= 0x3040 && v <= 0x30FF) || (v >= 0xFF65 && v <= 0xFF9F) { return "ja" }
        if (v >= 0x4E00 && v <= 0x9FFF) || (v >= 0x3400 && v <= 0x4DBF) { return hasKana ? "ja" : "zh" }
        if v >= 0x0E00 && v <= 0x0E7F { return "th" }; if (v >= 0xAC00 && v <= 0xD7A3) || (v >= 0x1100 && v <= 0x11FF) || (v >= 0x3130 && v <= 0x318F) { return "ko" }
        if v >= 0x0400 && v <= 0x04FF { return "ru" }; if (v >= 0x0600 && v <= 0x06FF) || (v >= 0x0750 && v <= 0x077F) { return "ar" }
        if v >= 0x0900 && v <= 0x097F { return "hi" }; if (v >= 0x0041 && v <= 0x005A) || (v >= 0x0061 && v <= 0x007A) || (v >= 0x00C0 && v <= 0x024F) || (v >= 0x1E00 && v <= 0x1EFF) { return "lat" }
        return nil
    }
    public static func segmentScriptRuns(_ clause: String) -> [ScriptRun] {
        let scs = Array(clause.unicodeScalars); let hasKana = scs.contains { sc in (sc.value >= 0x3040 && sc.value <= 0x30FF) || (sc.value >= 0xFF65 && sc.value <= 0xFF9F) }
        var grouped: [(String, [UnicodeScalar])] = []; var curKey = ""; var buf: [UnicodeScalar] = []
        for sc in scs {
            if let bk = rawBucket(sc.value, hasKana: hasKana) { if curKey.isEmpty { curKey = bk } else if (curKey == bk) == false { grouped.append((curKey, buf)); buf = []; curKey = bk } }
            buf.append(sc)
        }
        if curKey.isEmpty == false && buf.isEmpty == false { grouped.append((curKey, buf)) } else if curKey.isEmpty && buf.contains(where: { sc in sc.value >= 0x30 && sc.value <= 0x39 }) { grouped.append(("lat", buf)) }
        var out: [ScriptRun] = []
        for (bk, arr) in grouped {
            let txt = String(String.UnicodeScalarView(arr)).trimmingCharacters(in: .whitespacesAndNewlines); if txt.isEmpty { continue }
            let lang: VoiceLanguage = bk == "ja" ? .ja : bk == "zh" ? .zh : bk == "th" ? .th : bk == "ko" ? .ko : bk == "ru" ? .ru : bk == "ar" ? .ar : bk == "hi" ? .hi : classifyLatinRun(txt)
            out.append(ScriptRun(language: lang, rawText: txt))
        }
        return out
    }
    private static func foldLatin(_ v: UInt32) -> String? {
        if v >= 0x1EA0 && v <= 0x1EB7 { return "a" }; if v >= 0x1EB8 && v <= 0x1EC7 { return "e" }; if v >= 0x1EC8 && v <= 0x1ECB { return "i" }
        if v >= 0x1ECC && v <= 0x1EE3 { return "o" }; if v >= 0x1EE4 && v <= 0x1EF1 { return "u" }; if v >= 0x1EF2 && v <= 0x1EF9 { return "y" }; return latFold[v]
    }
    private static func collapseSpaces(_ s: String) -> String { s.split(whereSeparator: { ch in ch.isWhitespace }).joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines) }
  public static func transliterateRun(_ run: ScriptRun) -> String {
    let scs = Array(run.rawText.unicodeScalars); var out = ""; var i = 0; let n = scs.count
    while i < n {
      let v = scs[i].value; if v >= 0x20 && v <= 0x7E { out.append(Character(scs[i])); i += 1; continue }
      switch run.language {
      case .ko: if v >= 0xAC00 && v <= 0xD7A3 { let s = Int(v - 0xAC00); out += koL[s / 588] + koV[(s % 588) / 28] + koT[s % 28] } else if v >= 0x3131 && v <= 0x314E { out += "k" } else if v >= 0x314F && v <= 0x3163 { out += "a" }
      case .ru: if v == 0x0401 || v == 0x0451 { out += "yo" } else if v >= 0x0410 && v <= 0x042F { out += ruTab[Int(v - 0x0410)] } else if v >= 0x0430 && v <= 0x044F { out += ruTab[Int(v - 0x0430)] }
      case .ja:
        let hv = (v >= 0x30A1 && v <= 0x30F6) ? (v - 0x60) : v
        if hv == 0x30FC { if let last = out.last { out.append(last) } } else if hv >= 0x3041 && hv <= 0x3096 { out += hiraTab[Int(hv - 0x3041)] } else if i + 1 < n, let jc = jaComp[(UInt64(v) << 32) | UInt64(scs[i + 1].value)] { out += " " + jc + " "; i += 1 } else if let jk = jaKanji[v] { out += " " + jk + " " } else if v >= 0x4E00 && v <= 0x9FFF { out += " kan " }
      case .zh: if let p = zhPin[v] { out += p + " " } else if v >= 0x4E00 && v <= 0x9FFF { out += "shi " }
      case .th:
        if i + 1 < n && scs[i + 1].value == 0x0E4C { i += 1 } else if v >= 0x0E40 && v <= 0x0E44, i + 1 < n, let c = thTab[scs[i + 1].value], scs[i + 1].value <= 0x0E2E, let lv = thTab[v] { out += c + lv; i += 1 } else if let t = thTab[v] { out += t }
      case .ar: if let a = arTab[v] { out += a }
      case .hi:
        if let hv = hiVow[v] { out += hv } else if let hc = hiCon[v] {
          let nv = i + 1 < n ? scs[i + 1].value : 0; if nv == 0x094D { out += hc; i += 1 } else if let hm = hiMat[nv] { out += hc + hm; i += 1 } else { out += hc + "a" }
        } else if let hm = hiMat[v] { out += hm }
      case .vi, .de, .fr, .es, .en: if let lf = foldLatin(v) { out += lf }
      }
      i += 1
    }
    return collapseSpaces(out)
  }
    public static func fnv1a64Hex(_ text: String) -> String {
        var h: UInt64 = 0xCBF29CE484222325; for b in text.utf8 { h ^= UInt64(b); h = h &* 0x100000001B3 }
        let s = String(h, radix: 16, uppercase: false); return String(repeating: "0", count: max(0, 16 - s.count)) + s
    }
    private static func chunkPayload(_ s: String, maxScalars: Int) -> [String] {
        var rem = Array(s.unicodeScalars); var out: [String] = []
        while rem.count > maxScalars {
            var cut = maxScalars; var k = maxScalars; while k >= 32 { if isSecBreak(rem[k - 1].value) { cut = k; break }; k -= 1 }
            let h = String(String.UnicodeScalarView(Array(rem[0..<cut]))).trimmingCharacters(in: .whitespacesAndNewlines); if h.isEmpty == false { out.append(h) }; rem = Array(rem[cut..<rem.count])
        }
        let f = String(String.UnicodeScalarView(rem)).trimmingCharacters(in: .whitespacesAndNewlines); if f.isEmpty == false { out.append(f) }; return out
    }
  public func buildSynthesisPlan(_ text: String, maxClauseScalars: Int = defaultMaxClauseScalars) throws -> VoiceSynthesisPlan {
    guard closed == false else { throw VoiceRouterError.routerClosed }
    let clauses = try Self.splitMultilingualClauses(text, maxScalars: maxClauseScalars); let enID = runtime.nativeLangIDs["en"] ?? 0
    var segs: [VoiceSegmentPlan] = []; var firstMs = 0.0
    for (ci, cl) in clauses.enumerated() {
      var ri = 0
      for r in Self.segmentScriptRuns(cl) {
        let natID = runtime.nativeLangIDs[r.language.rawValue]; let hasNat = (natID == nil) == false
        let useNative = (r.language == .ja) ? (runtime.openJTalkActive && hasNat) : hasNat
        let mode: VoiceDispatchMode = useNative ? .nativeLangID : .phoneticBridge; let langID: Int32 = useNative ? (natID ?? enID) : enID
        let fullPayload = useNative ? Self.collapseSpaces(r.rawText) : Self.transliterateRun(r); if fullPayload.isEmpty { continue }
        for chunk in Self.chunkPayload(fullPayload, maxScalars: maxClauseScalars) {
          let estMs = ((useNative && r.language == .ja) ? 14.0 : 4.5) + 92.0 + Double(chunk.unicodeScalars.count) * 2.15 + 6.5
          if ci == 0 && firstMs == 0.0 { firstMs = estMs }
          segs.append(VoiceSegmentPlan(clauseIndex: ci, runIndex: ri, language: r.language, mode: mode, languageID: langID, payload: chunk, speakerID: 0, noiseScale: Self.noiseScale, lengthScale: Self.lengthScale, noiseW: Self.noiseW, sentenceSilenceSec: Self.sentenceSilenceSec, estimatedMs: estMs, osVoiceFallbackUsed: false)); ri += 1
        }
      }
    }
    let canon = "MOCHI-VOICE1|\(runtime.platform.rawValue)|\(runtime.openJTalkSource.rawValue)|\(clauses.count)|" + segs.map { s in "\(s.clauseIndex):\(s.runIndex):\(s.language.rawValue):\(s.mode.rawValue):\(s.languageID):\(s.payload)" }.joined(separator: ";")
    return VoiceSynthesisPlan(platform: runtime.platform, openJTalkSource: runtime.openJTalkSource, clauseCount: clauses.count, segments: segs, firstClauseTtfbMs: firstMs, osVoiceFallbackUsed: false, gpuWatts: 0.0, hostCTraceBytes: 0, planFNV1a64: Self.fnv1a64Hex(canon))
  }
}
