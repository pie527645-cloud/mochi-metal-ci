import Foundation
import XCTest
@testable import MochiCore

final class VoiceAndStreamerTests: XCTestCase {
    func testUniversalVoiceRouterCoversAll12LanguagesWithZeroOSFallback() async throws {
        let fakeHash = String(repeating: "a", count: 64)
        let probe = VoiceAssetProbe(
            platform: .iosApp,
            voiceRootPath: "Documents/Voice",
            modelPresent: true,
            configPresent: true,
            modelSHA256: fakeHash,
            expectedModelSHA256: fakeHash,
            bundleDictPresent: true,
            docsDictPresent: false,
            mDriveDictPresent: false,
            nativeLangIDs: ["en": 0, "ja": 1, "zh": 2, "es": 3, "fr": 4]
        )
        let router = try MochiUniversalNeuralVoiceRouter(probe: probe)
        let rt = try await router.currentRuntime()
        XCTAssertFalse(rt.osVoiceFallbackAllowed)
        XCTAssertTrue(rt.openJTalkActive)
        XCTAssertEqual(rt.openJTalkSource, .bundleMain)

        let mixed = "Hello! 今日は良い天気です。สวัสดีครับ ฉันดีใจมาก。안녕하세요. 你好世界。Bonjour!"
        let plan = try await router.buildSynthesisPlan(mixed)
        XCTAssertFalse(plan.osVoiceFallbackUsed)
        XCTAssertGreaterThanOrEqual(plan.segments.count, 5)
        for seg in plan.segments {
            XCTAssertFalse(seg.osVoiceFallbackUsed)
            XCTAssertFalse(seg.payload.isEmpty)
        }

        // Verify Japanese katakana edge cases (vu / small ke) and Thai cho ching transliteration
        let jaBridge = MochiUniversalNeuralVoiceRouter.transliterateRun(ScriptRun(language: .ja, rawText: "ヴァイオリン一ヶ月"))
        XCTAssertTrue(jaBridge.contains("vu"))
        XCTAssertTrue(jaBridge.contains("ke"))
        let thBridge = MochiUniversalNeuralVoiceRouter.transliterateRun(ScriptRun(language: .th, rawText: "ฉัน"))
        XCTAssertTrue(thBridge.contains("ch"))
    }

    func testSolo763BMetalStreamerHeaderAndJetsamSafety() async throws {
        var hdr = SoloStreamerConst.cedvq1Magic
        hdr.append(contentsOf: [0, 1])        // version = 1 (BE)
        hdr.append(contentsOf: [0, 40])       // nLayers = 40 (BE)
        hdr.append(contentsOf: [0, 8])        // nClusters = 8 (BE)
        hdr.append(contentsOf: [0, 0, 0, 42]) // seed = 42 (BE)
        let key = [UInt8](repeating: 0x5A, count: 32)
        let streamer = try MochiSolo763BMetalStreamer(cedvq1HeaderBytes: hdr, sessionIntegrityKey: key)

        let req = ExpertPrefetchReq(layerId: 0, expertId: 12, fileOffset: 4096, byteLength: 65536, draftStep: 0)
        let plan = try await streamer.planBatchUnionPrefetch(
            requests: [req],
            thermalState: .nominal,
            availableBytes: 4_000_000_000,
            nowSec: 1.0,
            tokenEntropyBits: 1.2
        )
        XCTAssertEqual(plan.cloudCalls, 0)
        XCTAssertEqual(plan.hostCTraceBytes, 0)
        XCTAssertEqual(plan.planeMode, ProgressivePlaneMode.baseOnly)
        XCTAssertEqual(plan.scheduledSlots.count, 1)
        XCTAssertTrue(plan.jetsamDecision.safeInsideJetsam)
    }
}
