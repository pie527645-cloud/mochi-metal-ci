import XCTest
@testable import MochiCore

final class MochiEP2PathMonitorTests: XCTestCase {
    private func ip(_ a: UInt32, _ b: UInt32, _ c: UInt32, _ d: UInt32) -> UInt32 {
        return (a << 24) | (b << 16) | (c << 8) | d
    }

    func testStrictNcmIPv4Bounds() {
        XCTAssertTrue(EP2PathPolicy.isStrictNcmIPv4(ip(172, 20, 10, 1)))
        XCTAssertTrue(EP2PathPolicy.isStrictNcmIPv4(ip(172, 20, 10, 14)))
        XCTAssertFalse(EP2PathPolicy.isStrictNcmIPv4(ip(172, 20, 10, 0)))
        XCTAssertFalse(EP2PathPolicy.isStrictNcmIPv4(ip(172, 20, 10, 15)))
        XCTAssertFalse(EP2PathPolicy.isStrictNcmIPv4(ip(172, 20, 10, 255)))
        XCTAssertFalse(EP2PathPolicy.isStrictNcmIPv4(ip(127, 0, 0, 1)))
        XCTAssertFalse(EP2PathPolicy.isStrictNcmIPv4(ip(192, 168, 1, 50)))
    }

    func testPrivateFallbackAndInterfaceExclusions() {
        let excluded = [
            EP2IPv4Candidate(ifName: "utun0", ip: "10.8.0.2", ipHostOrder: ip(10, 8, 0, 2)),
            EP2IPv4Candidate(ifName: "pdp_ip0", ip: "10.1.2.3", ipHostOrder: ip(10, 1, 2, 3)),
            EP2IPv4Candidate(ifName: "awdl0", ip: "169.254.1.2", ipHostOrder: ip(169, 254, 1, 2)),
            EP2IPv4Candidate(ifName: "llw0", ip: "169.254.1.3", ipHostOrder: ip(169, 254, 1, 3)),
        ]
        XCTAssertNil(EP2PathPolicy.selectBestCandidate(excluded, strictNcmOnly: false))

        let mixed = excluded + [
            EP2IPv4Candidate(ifName: "usb0", ip: "172.20.10.1", ipHostOrder: ip(172, 20, 10, 1)),
            EP2IPv4Candidate(ifName: "en0", ip: "172.20.10.2", ipHostOrder: ip(172, 20, 10, 2)),
            EP2IPv4Candidate(ifName: "bridge100", ip: "172.20.10.1", ipHostOrder: ip(172, 20, 10, 1)),
        ]
        XCTAssertEqual(EP2PathPolicy.selectBestCandidate(mixed, strictNcmOnly: true)?.ifName, "bridge100")

        let lanOnly = [
            EP2IPv4Candidate(ifName: "en1", ip: "192.168.1.9", ipHostOrder: ip(192, 168, 1, 9)),
            EP2IPv4Candidate(ifName: "en0", ip: "192.168.1.5", ipHostOrder: ip(192, 168, 1, 5)),
        ]
        XCTAssertNil(EP2PathPolicy.selectBestCandidate(lanOnly, strictNcmOnly: true))
        XCTAssertEqual(EP2PathPolicy.selectBestCandidate(lanOnly, strictNcmOnly: false)?.ifName, "en0")
    }

    func testNeedsRebindSurvivesTerminalFailureAndClearsOnlyOnSuccess() {
        var st = EP2RebindState(initialBindIP: "172.20.10.1", initialErrs: 0)
        // Steady state: no rebind scheduled.
        let dSteady = st.applyPathUpdate(targetIP: "172.20.10.1", currentErrs: 0, workInFlight: false)
        XCTAssertFalse(dSteady.shouldSchedule)

        // Link drops -> generation bumps, pending canceled (F-5).
        let gen0 = st.generation
        let dLost = st.applyPathUpdate(targetIP: nil, currentErrs: 0, workInFlight: true)
        XCTAssertFalse(dLost.shouldSchedule)
        XCTAssertTrue(dLost.cancelPending)
        XCTAssertEqual(st.generation, gen0 &+ 1)

        // Link returns -> schedules rebind.
        let dRec = st.applyPathUpdate(targetIP: "172.20.10.1", currentErrs: 0, workInFlight: false)
        XCTAssertTrue(dRec.shouldSchedule)
        XCTAssertEqual(dRec.reason, "recovered")
        XCTAssertTrue(st.needsRebind)

        // Transient failure / timeout / inactive MUST keep needsRebind == true (F-2).
        for failOutcome in [EP2RebindOutcome.transientFailure, .pendingTimeout, .pipeError, .inactive] {
            st.applyRebindResult(targetIP: "172.20.10.1", outcome: failOutcome, currentErrs: 1)
            XCTAssertTrue(st.needsRebind)
            let dRetry = st.applyPathUpdate(targetIP: "172.20.10.1", currentErrs: 1, workInFlight: false)
            XCTAssertTrue(dRetry.shouldSchedule)
            XCTAssertEqual(dRetry.reason, "pending_retry")
        }

        // Duplicate callback while same IP is already in flight stays coalesced.
        let dDup = st.applyPathUpdate(targetIP: "172.20.10.1", currentErrs: 1, workInFlight: true)
        XCTAssertFalse(dDup.shouldSchedule)

        // Completion clears needsRebind and updates lastBoundIP.
        st.applyRebindResult(targetIP: "172.20.10.2", outcome: .completed, currentErrs: 1)
        XCTAssertFalse(st.needsRebind)
        XCTAssertEqual(st.lastBoundIP, "172.20.10.2")
        XCTAssertFalse(st.applyPathUpdate(targetIP: "172.20.10.2", currentErrs: 1, workInFlight: false).shouldSchedule)
    }

    func testSilentFaultAndNonRetryableRejection() {
        var st = EP2RebindState(initialBindIP: "172.20.10.1", initialErrs: 2)
        XCTAssertFalse(st.applySilentFault(targetIP: "172.20.10.1", currentErrs: 2).shouldSchedule)

        let genBefore = st.generation
        let dFault = st.applySilentFault(targetIP: "172.20.10.1", currentErrs: 3)
        XCTAssertTrue(dFault.shouldSchedule)
        XCTAssertEqual(dFault.reason, "listener_err")
        XCTAssertEqual(st.generation, genBefore &+ 1)

        st.applyRebindResult(targetIP: "172.20.10.1", outcome: .rejectedNonRetryable, currentErrs: 3)
        XCTAssertFalse(st.needsRebind)
        XCTAssertFalse(st.applyPathUpdate(targetIP: "172.20.10.1", currentErrs: 3, workInFlight: false).shouldSchedule)
    }
}
