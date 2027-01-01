// MochiSolo763BMetalStreamer.swift - Swift 6 Core #12 (S12): Solo iPhone 763.2B Slab-Arena & Completion-Gated Streamer.
// Pure Apple SDK (CryptoKit/Darwin/Foundation/Metal/os), 0 cloud/net, 0 OS voice fallback, 0 force-unwraps, 0 Y6 gaps.
import CryptoKit; import Darwin; import Foundation; import Metal; import os
public enum SoloStreamerError:Error,Equatable,Sendable{case badCEDVQ1Header,badCEDVQ1LayerOrder,badCEDVQ1Digest,unalignedIOOffset,unalignedIOLength,invalidExpertCoord,invalidTelemetry,clockRollback,jetsamBudgetExhausted,thermalPaused,metalIOBufferTooSmall,metalIOCommandFailed,streamerClosed,invalidSessionKey,overlappingDeltaPlane,badSuperBlockStripe}
public enum SoloThermalState:Int,Equatable,Sendable,Comparable{
  case nominal=0,fair=1,serious=2,critical=3
  public static func <(l:SoloThermalState,r:SoloThermalState)->Bool{l.rawValue<r.rawValue}
  public static func fromProcessInfo(_ st:ProcessInfo.ThermalState)->SoloThermalState{switch st{case .nominal:return .nominal;case .fair:return .fair;case .serious:return .serious;case .critical:return .critical;@unknown default:return .critical}}
}
public enum ProgressivePlaneMode:String,Equatable,Sendable{case baseOnly="base_only",basePlusAdditiveDelta="base_plus_additive_delta"}
public enum ResidencyState:String,Equatable,Sendable{case planned="planned",inFlight="in_flight",resident="resident"}
public enum SoloStreamerConst:Sendable{
  public static let modelID="DeepSeek-V4.1-Flash-1214";public static let modelParamsB=763.21;public static let vocabSize=129_280;public static let pageAlignBytes=4_096;public static let maxExpertChunkBytes=16_777_216
  public static let superBlockMinBytes: Int = 262_144;public static let superBlockMaxBytes: Int = 524_288;public static let progEntropyThresholdBits=2.10;public static let maxBatchRequests=512
  public static let jetsamHardCapMiB=6_635;public static let jetsamHardCapBytes=6_635*1_048_576;public static let maxPhysAvailBytes=16_384*1_048_576;public static let fixedResidentFloorBytes=4_192*1_048_576
  public static let minSafeAvailBytes=512*1_048_576;public static let warnAvailBytes=1_024*1_048_576;public static let maxResidentCacheBytes=1_931*1_048_576;public static let s12ConsistentCacheBytes=jetsamHardCapBytes-minSafeAvailBytes-fixedResidentFloorBytes
  public static let cedvq1HeaderBytes=16;public static let cedvq1RecordHeaderBytes=38;public static let maxLayers=256;public static let maxExpertsPerLayer: Int = 512;public static let cedvq1Magic:[UInt8]=[0x43,0x45,0x44,0x56,0x51,0x31]
}
public struct CEDVQ1Header:Equatable,Sendable{public let version:UInt16;public let nLayers:UInt16;public let nClusters:UInt16;public let seed:UInt32}
public struct CEDVQ1LayerReceipt:Equatable,Sendable{public let layerId:UInt16;public let payloadLen:UInt32;public let sha256Hex:String;public let verified:Bool}
public struct ExpertPrefetchReq:Equatable,Sendable{
  public let layerId:Int;public let expertId:Int;public let fileOffset:Int;public let byteLength:Int;public let draftStep:Int;public let deltaFileOffset:Int;public let deltaByteLength:Int
  public init(layerId:Int,expertId:Int,fileOffset:Int,byteLength:Int,draftStep:Int,deltaFileOffset:Int=0,deltaByteLength:Int=0){self.layerId=layerId;self.expertId=expertId;self.fileOffset=fileOffset;self.byteLength=byteLength;self.draftStep=draftStep;self.deltaFileOffset=deltaFileOffset;self.deltaByteLength=deltaByteLength}
}
public struct ScheduledExpertSlot:Equatable,Sendable{public let layerId:Int;public let expertId:Int;public let fileOffset:Int;public let byteLength:Int;public let dstBufferOffset:Int;public let planeMode:ProgressivePlaneMode}
public struct SuperBlockDMADescriptor:Equatable,Sendable{public let stripeId:Int;public let layerId:Int;public let expertIDs:[Int];public let fileOffset:Int;public let byteLength:Int;public let dstBufferOffset:Int;public let isAdditiveDeltaStripe:Bool}
public struct JetsamShedDecision:Equatable,Sendable{public let availableBeforeBytes:Int;public let evictedSlots:Int;public let reclaimedBytes:Int;public let residentCacheAfterBytes:Int;public let projectedAvailBytes:Int;public let safeInsideJetsam:Bool}
public struct ThermalThrottleDecision:Equatable,Sendable{public let thermal:SoloThermalState;public let activeDraftG:Int;public let aneTreeDraftG:Int;public let allowProgressiveDelta:Bool;public let streamingPaused:Bool;public let evictFractionPct:Int;public let powerCapWatts:Double;public let telemetryMs:Int64}
public struct BatchUnionPrefetchPlan:Equatable,Sendable{public let thermalDecision:ThermalThrottleDecision;public let jetsamDecision:JetsamShedDecision;public let planeMode:ProgressivePlaneMode;public let scheduledSlots:[ScheduledExpertSlot];public let coalescedDuplicates:Int;public let uniqueReadBytes:Int;public let aligned4KBlocks:Int;public let cloudCalls:Int;public let hostCTraceBytes:Int}
public struct SuperBlockDMAPlan:Equatable,Sendable{public let thermalDecision:ThermalThrottleDecision;public let jetsamDecision:JetsamShedDecision;public let planeMode:ProgressivePlaneMode;public let scheduledStripes:[SuperBlockDMADescriptor];public let droppedDeltaStripes:Int;public let totalSequentialBytes:Int;public let aligned4KBlocks:Int;public let cloudCalls:Int;public let hostCTraceBytes:Int}
final class SoloStreamerKeyBox:@unchecked Sendable{
  private var storage:[UInt8];init(_ bytes:[UInt8]){self.storage=bytes}
  func wipe(){storage.withUnsafeMutableBytes{r in for i in 0..<r.count{r.storeBytes(of: UInt8(0),toByteOffset:i,as:UInt8.self)}};for i in 0..<storage.count{storage[i]=0}}
  func isAllZero()->Bool{var a:UInt8=0;for b in storage{a|=b};return a==0}
  deinit{wipe()}
}
private struct ArenaSlab:Equatable,Sendable{let off:Int;let len:Int}
private struct ResMeta:Equatable,Sendable{let key:Int;var off:Int;var len:Int;var dOff:Int;var dLen:Int;var hits:Int;var step:Int;var hasD:Bool;var st:ResidencyState}

public actor MochiSolo763BMetalStreamer {
  private typealias C = SoloStreamerConst; private typealias E = SoloStreamerError
  private let hdr: CEDVQ1Header; private let keyBox: SoloStreamerKeyBox
  private var resExp: [Int: ResMeta] = [:]; private var pendTx: [Int: ResMeta] = [:]
  private var pendSb: [Int: SuperBlockDMADescriptor] = [:]; private var resSb: [Int: SuperBlockDMADescriptor] = [:]
  private var slabs: [ArenaSlab] = []; private var nextOff = 0; private var resBytes = 0; private var infBytes = 0
  private var stepN = 0; private var lastMs: Int64 = 0; private var evTot = 0; private var closed = false

  public init(cedvq1HeaderBytes: [UInt8], sessionIntegrityKey: [UInt8]) throws {
    guard sessionIntegrityKey.count >= 32 else { throw E.invalidSessionKey }
    self.hdr = try Self.verifyCEDVQ1Header(cedvq1HeaderBytes); self.keyBox = SoloStreamerKeyBox(sessionIntegrityKey)
  }
  deinit { keyBox.wipe() }
  public func closeAndZeroize() { resExp.removeAll(); pendTx.removeAll(); pendSb.removeAll(); resSb.removeAll(); slabs.removeAll(); nextOff = 0; resBytes = 0; infBytes = 0; keyBox.wipe(); closed = true }
  public func allSecretsZeroized() -> Bool { closed && resExp.isEmpty && pendTx.isEmpty && resBytes == 0 && infBytes == 0 && keyBox.isAllZero() }
  public func currentResidentBytes() -> Int { resBytes }
  public func residentOffsetsDistinct() -> Bool {
    var ivs: [(Int, Int)] = []
    for it in resExp.values { ivs.append((it.off, it.off + it.len)); if it.dLen > 0 { ivs.append((it.dOff, it.dOff + it.dLen)) } }
    for it in pendTx.values { if resExp[it.key] == nil { ivs.append((it.off, it.off + it.len)) }; if it.dLen > 0 { ivs.append((it.dOff, it.dOff + it.dLen)) } }
    let s = ivs.sorted { $0.0 < $1.0 }; for i in 1..<s.count { if s[i].0 < s[i - 1].1 { return false } }; return true
  }
  public static func pollAvailableMemoryBytes() -> Int {
    #if os(iOS) || os(tvOS) || os(watchOS)
    return Int(os_proc_available_memory())
    #else
    return min(Int(ProcessInfo.processInfo.physicalMemory), C.jetsamHardCapBytes)
    #endif
  }
  public static func pollLiveThermalState() -> SoloThermalState { SoloThermalState.fromProcessInfo(ProcessInfo.processInfo.thermalState) }
  public static func applyNoCacheHint(fd: Int32) -> Bool { guard fd >= 0 else { return false }; return Darwin.fcntl(fd, F_NOCACHE, 1) == 0 }
  public static func constantTimeEqual(_ a: [UInt8], _ b: [UInt8]) -> Bool { guard a.count == b.count, a.isEmpty == false else { return false }; var d: UInt8 = 0; for i in 0..<a.count { d |= a[i] ^ b[i] }; return d == 0 }
  private static func r16(_ b: [UInt8], _ o: Int) -> UInt16 { (UInt16(b[o]) << 8) | UInt16(b[o + 1]) }
  private static func r32(_ b: [UInt8], _ o: Int) -> UInt32 {
    let b0 = UInt32(b[o]) << 24
    let b1 = UInt32(b[o + 1]) << 16
    let b2 = UInt32(b[o + 2]) << 8
    let b3 = UInt32(b[o + 3])
    return b0 | b1 | b2 | b3
  }
  private static func hex(_ bs: [UInt8]) -> String { let lut = Array("0123456789abcdef".utf8); var o: [UInt8] = []; o.reserveCapacity(bs.count * 2); for b in bs { o.append(lut[Int(b >> 4)]); o.append(lut[Int(b & 0x0F)]) }; return String(decoding: o, as: UTF8.self) }
  public static func verifyCEDVQ1Header(_ bytes: [UInt8]) throws -> CEDVQ1Header {
    guard bytes.count >= C.cedvq1HeaderBytes else { throw E.badCEDVQ1Header }
    for i in 0..<6 where (bytes[i] == C.cedvq1Magic[i]) == false { throw E.badCEDVQ1Header }
    let v = r16(bytes, 6), nL = r16(bytes, 8), nC = r16(bytes, 10), sd = r32(bytes, 12)
    guard v == 1, nL >= 1, Int(nL) <= C.maxLayers, nC >= 4, nC <= 64, sd < 0x8000_0000 else { throw E.badCEDVQ1Header }
    return CEDVQ1Header(version: v, nLayers: nL, nClusters: nC, seed: sd)
  }
  public static func verifyLayerRecordSHA256(recordHeader: [UInt8], payload: [UInt8], expectedLayerId: UInt16) throws -> CEDVQ1LayerReceipt {
    guard recordHeader.count == C.cedvq1RecordHeaderBytes else { throw E.badCEDVQ1Header }
    let lid = r16(recordHeader, 0), plen = r32(recordHeader, 2)
    guard lid == expectedLayerId else { throw E.badCEDVQ1LayerOrder }
    guard UInt64(plen) == UInt64(payload.count), payload.isEmpty == false else { throw E.badCEDVQ1Digest }
    let act = Array(SHA256.hash(data: payload)); guard constantTimeEqual(Array(recordHeader[6..<38]), act) else { throw E.badCEDVQ1Digest }
    return CEDVQ1LayerReceipt(layerId: lid, payloadLen: plen, sha256Hex: hex(act), verified: true)
  }
  public static func boundedTimestampMs(_ nowSec: Double) throws -> Int64 { guard nowSec.isFinite && nowSec >= 0.0 && nowSec <= 1e12 else { throw E.invalidTelemetry }; return Int64((nowSec * 1000.0).rounded(.toNearestOrEven)) }
  public static func selectProgressivePlane(tokenEntropyBits: Double, thermal: ThermalThrottleDecision) throws -> ProgressivePlaneMode {
    guard tokenEntropyBits.isFinite && tokenEntropyBits >= 0.0 && tokenEntropyBits <= 20.0 else { throw E.invalidTelemetry }
    return (thermal.allowProgressiveDelta && tokenEntropyBits >= C.progEntropyThresholdBits) ? .basePlusAdditiveDelta : .baseOnly
  }
  private func previewThermal(_ st:SoloThermalState,_ sec:Double) throws -> ThermalThrottleDecision {
    guard closed==false else{throw E.streamerClosed};let ms=try Self.boundedTimestampMs(sec);guard ms>=lastMs else{throw E.clockRollback}
    switch st{
    case .nominal:return .init(thermal:st,activeDraftG: 3,aneTreeDraftG: 5,allowProgressiveDelta:true,streamingPaused:false,evictFractionPct:0,powerCapWatts:5.8,telemetryMs:ms)
    case .fair:return .init(thermal:st,activeDraftG: 3,aneTreeDraftG: 5,allowProgressiveDelta:true,streamingPaused:false,evictFractionPct:0,powerCapWatts:5.8,telemetryMs:ms)
    case .serious:return .init(thermal:st,activeDraftG: 3,aneTreeDraftG: 5,allowProgressiveDelta:true,streamingPaused:false,evictFractionPct:0,powerCapWatts:5.8,telemetryMs:ms)
    case .critical:return .init(thermal:st,activeDraftG: 0,aneTreeDraftG: 0,allowProgressiveDelta: false,streamingPaused:true,evictFractionPct:100,powerCapWatts:0.0,telemetryMs:ms)
    }
  }
  public func evaluateThermalThrottle(state: SoloThermalState, nowSec: Double) throws -> ThermalThrottleDecision { let d = try previewThermal(state, nowSec); lastMs = d.telemetryMs; return d }
  private func allocSlab(_ len: Int, _ pool: inout [ArenaSlab], _ nxt: inout Int) throws -> Int {
    for i in 0..<pool.count where pool[i].len >= len { let o = pool[i].off, r = pool[i].len - len; if r > 0 { pool[i] = ArenaSlab(off: o + len, len: r) } else { pool.remove(at: i) }; return o }
    guard nxt <= C.maxResidentCacheBytes - len else { throw E.jetsamBudgetExhausted }
    let o = nxt; nxt += len; return o
  }
  private func verifySlot(_ fo: Int, _ l: Int, _ cap: Int) throws { guard l > 0, l <= cap, (l % C.pageAlignBytes) == 0 else { throw E.unalignedIOLength }; guard fo >= 0, fo <= Int.max - l, (fo % C.pageAlignBytes) == 0 else { throw E.unalignedIOOffset } }
  private func pickVictims(_ targetB: Int, _ pinned: Set<Int>) -> ([ResMeta], Int) {
    guard targetB > 0, resExp.isEmpty == false else { return ([], 0) }
    let ord = resExp.values.filter { pinned.contains($0.key) == false && pendTx[$0.key] == nil }.sorted { a, b in (a.hits == b.hits) == false ? a.hits < b.hits : ((a.step == b.step) == false ? a.step < b.step : a.key < b.key) }
    var vs: [ResMeta] = []; var fr = 0; for it in ord { if fr >= targetB { break }; vs.append(it); fr += it.len + it.dLen }; return (vs, fr)
  }
  private func evict(_ vs: [ResMeta]) {
    for v in vs where pendTx[v.key] == nil { resExp.removeValue(forKey: v.key); if v.len > 0 { slabs.append(.init(off: v.off, len: v.len)) }; if v.dLen > 0 { slabs.append(.init(off: v.dOff, len: v.dLen)) }; resBytes = max(0, resBytes - (v.len + v.dLen)); evTot += 1 }
  }
  private func checkWatermark(_ availableBytes: Int, _ incB: Int, _ fPct: Int, _ pin: Set<Int>, _ rechk: Int?) throws -> (JetsamShedDecision, [ResMeta]) {
    guard closed == false else { throw E.streamerClosed }
    guard availableBytes > 0, availableBytes <= C.maxPhysAvailBytes, incB >= 0, incB <= C.maxResidentCacheBytes, fPct >= 0, fPct <= 100 else { throw E.jetsamBudgetExhausted }
    let rawA = rechk ?? availableBytes; guard rawA > 0, rawA <= C.maxPhysAvailBytes else { throw E.jetsamBudgetExhausted }
    let effA = min(availableBytes, SoloStreamerConst.jetsamHardCapBytes); let trueA = min(rawA, C.jetsamHardCapBytes)
    let actB = resBytes + infBytes; let capN = max(0, (actB + incB) - C.maxResidentCacheBytes)
    let warnN = trueA < C.warnAvailBytes ? max(0, C.warnAvailBytes - trueA) : 0; let thN = fPct > 0 ? (resBytes * fPct) / 100 : 0
    let (vs, frA) = pickVictims(max(capN, max(warnN, thN)), pin)
    let projA = trueA - incB
    guard projA >= C.minSafeAvailBytes && (actB - frA + incB) <= C.maxResidentCacheBytes else { throw E.jetsamBudgetExhausted }
    return (.init(availableBeforeBytes: effA, evictedSlots: vs.count, reclaimedBytes: frA, residentCacheAfterBytes: max(0, resBytes - frA), projectedAvailBytes: projA, safeInsideJetsam: true), vs)
  }
  public func enforceJetsamWatermark(availableBytes: Int, incomingBytes: Int, forceEvictPct: Int = 0, pinnedKeys: Set<Int> = [], recheckedAvailBytes: Int? = nil) throws -> JetsamShedDecision {
    let (dec, vs) = try checkWatermark(availableBytes, incomingBytes, forceEvictPct, pinnedKeys, recheckedAvailBytes); evict(vs); return dec
  }
  public func planBatchUnionPrefetch(requests: [ExpertPrefetchReq], thermalState: SoloThermalState, availableBytes: Int, nowSec: Double, tokenEntropyBits: Double = 0.0) throws -> BatchUnionPrefetchPlan {
    guard closed == false else { throw E.streamerClosed }; guard requests.count <= C.maxBatchRequests else { throw E.invalidExpertCoord }
    let tD = try previewThermal(thermalState, nowSec); let mode = try Self.selectProgressivePlane(tokenEntropyBits: tokenEntropyBits, thermal: tD)
    if tD.streamingPaused || tD.activeDraftG == 0 { lastMs = tD.telemetryMs; evict(Array(resExp.values)); throw E.thermalPaused }
    var seen: Set<Int> = []; var hits: [Int] = []; var misses: [(ExpertPrefetchReq, Bool)] = []; var coal = 0; let addD = (mode == .basePlusAdditiveDelta)
    for r in requests {
      guard r.draftStep >= 0, r.draftStep < 4, r.layerId >= 0, r.layerId < Int(hdr.nLayers), r.expertId >= 0, r.expertId < C.maxExpertsPerLayer else { throw E.invalidExpertCoord }
      guard r.deltaByteLength >= 0 else { throw E.unalignedIOLength }; try verifySlot(r.fileOffset, r.byteLength, C.maxExpertChunkBytes)
      if r.deltaByteLength > 0 {
        try verifySlot(r.deltaFileOffset, r.deltaByteLength, C.maxExpertChunkBytes)
        guard (r.deltaFileOffset + r.deltaByteLength) <= r.fileOffset || r.deltaFileOffset >= (r.fileOffset + r.byteLength) else { throw E.overlappingDeltaPlane }
      }
      if r.draftStep >= tD.activeDraftG { continue }
      let k = (r.layerId << 10) | r.expertId; if seen.contains(k) { coal += 1; continue }; seen.insert(k)
      if let h = resExp[k] { hits.append(k); coal += 1; if addD && r.deltaByteLength > 0 && h.hasD == false && pendTx[k] == nil { misses.append((r, true)) } }
      else if pendTx[k] == nil { misses.append((r, false)) } else { coal += 1 }
    }
    let inc = misses.reduce(0) { $0 + ($1.1 ? $1.0.deltaByteLength : ($1.0.byteLength + (addD ? $1.0.deltaByteLength : 0))) }
    let (jD, vs) = try checkWatermark(availableBytes, inc, tD.evictFractionPct, seen, nil)
    var tp = slabs; for v in vs { tp.append(.init(off: v.off, len: v.len)); if v.dLen > 0 { tp.append(.init(off: v.dOff, len: v.dLen)) } }
    var tn = nextOff; var slots: [ScheduledExpertSlot] = []; var staged: [ResMeta] = []
    for (m, dOnly) in misses {
      let k = (m.layerId << 10) | m.expertId; let useD = addD && m.deltaByteLength > 0
      if dOnly {
        guard let h = resExp[k] else { throw E.jetsamBudgetExhausted }; let dO = try allocSlab(m.deltaByteLength, &tp, &tn)
        slots.append(.init(layerId: m.layerId, expertId: m.expertId, fileOffset: m.deltaFileOffset, byteLength: m.deltaByteLength, dstBufferOffset: dO, planeMode: .basePlusAdditiveDelta))
        staged.append(ResMeta(key: k, off: h.off, len: h.len, dOff: dO, dLen: m.deltaByteLength, hits: h.hits + 1, step: stepN + 1, hasD: true, st: .planned))
      } else {
        let bO = try allocSlab(m.byteLength, &tp, &tn); slots.append(.init(layerId: m.layerId, expertId: m.expertId, fileOffset: m.fileOffset, byteLength: m.byteLength, dstBufferOffset: bO, planeMode: .baseOnly))
        let dO = useD ? (try allocSlab(m.deltaByteLength, &tp, &tn)) : 0
        if useD { slots.append(.init(layerId: m.layerId, expertId: m.expertId, fileOffset: m.deltaFileOffset, byteLength: m.deltaByteLength, dstBufferOffset: dO, planeMode: .basePlusAdditiveDelta)) }
        staged.append(ResMeta(key: k, off: bO, len: m.byteLength, dOff: dO, dLen: useD ? m.deltaByteLength : 0, hits: 1, step: stepN + 1, hasD: useD, st: .planned))
      }
    }
    for v in vs { resExp.removeValue(forKey: v.key); resBytes = max(0, resBytes - (v.len + v.dLen)) }; evTot += vs.count
    lastMs = tD.telemetryMs; stepN += 1; slabs = tp; nextOff = tn; infBytes += inc
    for k in hits { if var h = resExp[k] { h.hits += 1; h.step = stepN; resExp[k] = h } }
    for st in staged { pendTx[st.key] = st }
    return .init(thermalDecision: tD, jetsamDecision: jD, planeMode: mode, scheduledSlots: slots, coalescedDuplicates: coal, uniqueReadBytes: inc, aligned4KBlocks: inc / C.pageAlignBytes, cloudCalls: 0, hostCTraceBytes: 0)
  }
  public func planSuperBlockCoActDMA(descriptors: [SuperBlockDMADescriptor], tokenEntropyBits: Double, thermalState: SoloThermalState, availableBytes: Int, nowSec: Double) throws -> SuperBlockDMAPlan {
    guard closed == false else { throw E.streamerClosed }; guard descriptors.count <= C.maxBatchRequests else { throw E.badSuperBlockStripe }
    let tD = try previewThermal(thermalState, nowSec); let mode = try Self.selectProgressivePlane(tokenEntropyBits: tokenEntropyBits, thermal: tD)
    if tD.streamingPaused || tD.activeDraftG == 0 { lastMs = tD.telemetryMs; evict(Array(resExp.values)); throw E.thermalPaused }
    var kept: [SuperBlockDMADescriptor] = []; var sIds: Set<Int> = []; var pin: Set<Int> = []; var rngs: [(Int, Int)] = []; var dropD = 0; var totB = 0
    for d in descriptors {
      guard d.stripeId >= 0, sIds.contains(d.stripeId) == false, d.layerId >= 0, d.layerId < Int(hdr.nLayers), d.expertIDs.isEmpty == false, d.expertIDs.count <= 4, Set(d.expertIDs).count == d.expertIDs.count else { throw E.badSuperBlockStripe }
      sIds.insert(d.stripeId); for eid in d.expertIDs { guard eid >= 0, eid < C.maxExpertsPerLayer else { throw E.invalidExpertCoord }; pin.insert((d.layerId << 10) | eid) }
      guard d.byteLength >= C.superBlockMinBytes, d.byteLength <= C.superBlockMaxBytes, (d.byteLength % C.pageAlignBytes) == 0 else { throw E.unalignedIOLength }
      guard d.fileOffset >= 0, d.fileOffset <= Int.max - d.byteLength, (d.fileOffset % C.pageAlignBytes) == 0, d.dstBufferOffset >= 0, d.dstBufferOffset <= Int.max - d.byteLength, (d.dstBufferOffset % C.pageAlignBytes) == 0 else { throw E.unalignedIOOffset }
      if d.isAdditiveDeltaStripe && (mode == .basePlusAdditiveDelta) == false { dropD += 1; continue }
      kept.append(d); rngs.append((d.dstBufferOffset, d.dstBufferOffset + d.byteLength)); totB += d.byteLength
    }
    let sr = rngs.sorted { $0.0 < $1.0 }; for i in 1..<sr.count { guard sr[i].0 >= sr[i - 1].1 else { throw E.badSuperBlockStripe } }
    let jD = try enforceJetsamWatermark(availableBytes: availableBytes, incomingBytes: totB, forceEvictPct: tD.evictFractionPct, pinnedKeys: pin)
    lastMs = tD.telemetryMs; for d in kept { pendSb[d.stripeId] = d }
    return .init(thermalDecision: tD, jetsamDecision: jD, planeMode: mode, scheduledStripes: kept, droppedDeltaStripes: dropD, totalSequentialBytes: totB, aligned4KBlocks: totB / C.pageAlignBytes, cloudCalls: 0, hostCTraceBytes: 0)
  }
  public func completeIOTransfer(keys: [Int], succeeded: Bool) throws {
    guard closed == false else { throw E.streamerClosed }
    for k in keys {
      guard var m = pendTx.removeValue(forKey: k) else { continue }
      let upg = (resExp[k] == nil) == false; let sz = upg ? m.dLen : (m.len + m.dLen); infBytes = max(0, infBytes - sz)
      if succeeded { m.st = .resident; resExp[k] = m; resBytes += sz } else if upg { if m.dLen > 0 { slabs.append(.init(off: m.dOff, len: m.dLen)) } } else { if m.len > 0 { slabs.append(.init(off: m.off, len: m.len)) }; if m.dLen > 0 { slabs.append(.init(off: m.dOff, len: m.dLen)) } }
    }
    if succeeded == false { throw E.metalIOCommandFailed }
  }
  public func completeSuperBlockTransfer(stripeIDs: [Int], succeeded: Bool) throws {
    guard closed == false else { throw E.streamerClosed }
    for sid in stripeIDs { guard let d = pendSb.removeValue(forKey: sid) else { continue }; if succeeded { resSb[sid] = d } }
    if succeeded == false { throw E.metalIOCommandFailed }
  }
  private func loadOne(_ cb: MTLIOCommandBuffer, _ dst: MTLBuffer, _ h: MTLIOFileHandle, _ fo: Int, _ doff: Int, _ l: Int) throws {
    guard fo >= 0, l > 0, doff >= 0, l <= dst.length - doff else { throw E.metalIOBufferTooSmall }
    guard (fo % C.pageAlignBytes) == 0, (l % C.pageAlignBytes) == 0, (doff % C.pageAlignBytes) == 0 else { throw E.unalignedIOOffset }
    cb.load(dst, offset: doff, size: l, sourceHandle: h, sourceHandleOffset: fo)
  }
  public func enqueueMetalIOBatch(queue: MTLIOCommandQueue, handle: MTLIOFileHandle, destination: MTLBuffer, plan: BatchUnionPrefetchPlan) throws -> Int {
    guard closed == false else { throw E.streamerClosed }; guard plan.uniqueReadBytes >= 0, plan.uniqueReadBytes <= destination.length else { throw E.metalIOBufferTooSmall }
    if plan.scheduledSlots.isEmpty { return 0 }; let cb = queue.makeCommandBuffer(); var ks: [Int] = []
    for s in plan.scheduledSlots { try loadOne(cb, destination, handle, s.fileOffset, s.dstBufferOffset, s.byteLength); ks.append((s.layerId << 10) | s.expertId) }
    let kc = Array(Set(ks)).filter { (pendTx[$0] == nil) == false }; for k in kc { if var p = pendTx[k] { p.st = .inFlight; pendTx[k] = p } }
    cb.addCompletedHandler { b in let ok = (b.status == .complete && b.error == nil); Task { [weak self] in try? await self?.completeIOTransfer(keys: kc, succeeded: ok) } }; cb.commit(); return plan.scheduledSlots.count
  }
  public func enqueueSuperBlockDMA(queue: MTLIOCommandQueue, handle: MTLIOFileHandle, destination: MTLBuffer, plan: SuperBlockDMAPlan) throws -> Int {
    guard closed == false else { throw E.streamerClosed }; guard plan.totalSequentialBytes >= 0, plan.totalSequentialBytes <= destination.length else { throw E.metalIOBufferTooSmall }
    if plan.scheduledStripes.isEmpty { return 0 }; let cb = queue.makeCommandBuffer(); var sids: [Int] = []
    for s in plan.scheduledStripes { try loadOne(cb, destination, handle, s.fileOffset, s.dstBufferOffset, s.byteLength); sids.append(s.stripeId) }
    let sc = sids; cb.addCompletedHandler { b in let ok = (b.status == .complete && b.error == nil); Task { [weak self] in try? await self?.completeSuperBlockTransfer(stripeIDs: sc, succeeded: ok) } }; cb.commit(); return plan.scheduledStripes.count
  }
}
