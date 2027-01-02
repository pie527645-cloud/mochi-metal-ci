import Foundation

/// Active IPv4 interface candidate discovered via POSIX getifaddrs().
public struct EP2IPv4Candidate: Equatable, Sendable {
    public let ifName: String
    public let ip: String
    public let ipHostOrder: UInt32

    public init(ifName: String, ip: String, ipHostOrder: UInt32) {
        self.ifName = ifName
        self.ip = ip
        self.ipHostOrder = ipHostOrder
    }
}

/// Pure Swift 6 Sendable classification and rebind state-machine rules for USB-C NCM EP=2.
/// Tested directly under `swift test` (MochiCoreTests) without requiring C bridging headers.
public enum EP2PathPolicy {
    /// Strict iOS USB-C NCM / Hotspot bridge subnet: 172.20.10.1..14 (rejects .0, .15, .255, loopback).
    public static func isStrictNcmIPv4(_ ipHostOrder: UInt32) -> Bool {
        let b0 = (ipHostOrder >> 24) & 0xFF
        let b1 = (ipHostOrder >> 16) & 0xFF
        let b2 = (ipHostOrder >> 8) & 0xFF
        let b3 = ipHostOrder & 0xFF
        return b0 == 172 && b1 == 20 && b2 == 10 && b3 >= 1 && b3 <= 14
    }

    /// Private RFC1918 or link-local IPv4 allowed only when strictNcmOnly == false.
    public static func isPrivateOrLinkLocalIPv4(_ ipHostOrder: UInt32) -> Bool {
        let b0 = (ipHostOrder >> 24) & 0xFF
        let b1 = (ipHostOrder >> 16) & 0xFF
        let is10 = (b0 == 10)
        let is192 = (b0 == 192 && b1 == 168)
        let is172 = (b0 == 172 && b1 >= 16 && b1 <= 31)
        let isLinkLocal = (b0 == 169 && b1 == 254)
        return is10 || is192 || is172 || isLinkLocal
    }

    /// Excludes VPN, cellular, and peer-to-peer Wi-Fi interfaces in non-strict mode (F-4b).
    public static func isExcludedInterface(_ ifName: String) -> Bool {
        return ifName.hasPrefix("utun")
            || ifName.hasPrefix("pdp_ip")
            || ifName.hasPrefix("awdl")
            || ifName.hasPrefix("llw")
    }

    /// Deterministic candidate selector preferring bridge/en/anpi interfaces and .1 gateway (F-4c).
    public static func selectBestCandidate(
        _ candidates: [EP2IPv4Candidate],
        strictNcmOnly: Bool
    ) -> EP2IPv4Candidate? {
        var bestNcm: (rank: Int, cand: EP2IPv4Candidate)?
        var bestFallback: EP2IPv4Candidate?
        for cand in candidates {
            if isStrictNcmIPv4(cand.ipHostOrder) {
                let isPreferred = cand.ifName.hasPrefix("bridge")
                    || cand.ifName.hasPrefix("en")
                    || cand.ifName.hasPrefix("anpi")
                let b3 = cand.ipHostOrder & 0xFF
                let rank = (isPreferred ? 0 : 2) + (b3 == 1 ? 0 : 1)
                if let cur = bestNcm {
                    if (rank, cand.ifName, cand.ip) < (cur.rank, cur.cand.ifName, cur.cand.ip) {
                        bestNcm = (rank, cand)
                    }
                } else {
                    bestNcm = (rank, cand)
                }
            } else if !strictNcmOnly && !isExcludedInterface(cand.ifName) && isPrivateOrLinkLocalIPv4(cand.ipHostOrder) {
                if let cur = bestFallback {
                    if (cand.ifName, cand.ip) < (cur.ifName, cur.ip) {
                        bestFallback = cand
                    }
                } else {
                    bestFallback = cand
                }
            }
        }
        if let bestNcm {
            return bestNcm.cand
        }
        return strictNcmOnly ? nil : bestFallback
    }
}

public enum EP2RebindOutcome: Equatable, Sendable {
    case completed
    case rejectedNonRetryable
    case pipeError
    case pendingTimeout
    case inactive
    case transientFailure
}

public struct EP2PathUpdateDecision: Equatable, Sendable {
    public let shouldSchedule: Bool
    public let cancelPending: Bool
    public let reason: String

    public init(shouldSchedule: Bool, cancelPending: Bool, reason: String) {
        self.shouldSchedule = shouldSchedule
        self.cancelPending = cancelPending
        self.reason = reason
    }
}

/// F-1/F-2/F-5 rebind state machine decoupled from default internet NWPath.status.
public struct EP2RebindState: Equatable, Sendable {
    public var generation: UInt64 = 0
    public var lastSatisfied: Bool
    public var needsRebind: Bool = false
    public var pendingIP: String? = nil
    public var lastBoundIP: String?
    public var lastObservedErrs: UInt64

    public init(initialBindIP: String?, initialErrs: UInt64 = 0) {
        self.lastBoundIP = initialBindIP
        self.lastSatisfied = (initialBindIP != nil)
        self.lastObservedErrs = initialErrs
    }

    public mutating func applyPathUpdate(
        targetIP: String?,
        currentErrs: UInt64,
        workInFlight: Bool
    ) -> EP2PathUpdateDecision {
        let sawFaultErr = (currentErrs > lastObservedErrs)
        lastObservedErrs = currentErrs
        guard let ip = targetIP else {
            let wasSatisfied = lastSatisfied
            lastSatisfied = false
            needsRebind = false
            pendingIP = nil
            generation &+= 1
            return EP2PathUpdateDecision(
                shouldSchedule: false,
                cancelPending: true,
                reason: wasSatisfied ? "link_lost" : "still_unsatisfied"
            )
        }
        let recovered = !lastSatisfied
        let ipChanged = (lastBoundIP != nil && lastBoundIP != ip)
        if recovered || ipChanged || sawFaultErr {
            needsRebind = true
        }
        lastSatisfied = true
        guard needsRebind else {
            return EP2PathUpdateDecision(shouldSchedule: false, cancelPending: false, reason: "steady")
        }
        if workInFlight && pendingIP == ip && !recovered && !ipChanged && !sawFaultErr {
            return EP2PathUpdateDecision(shouldSchedule: false, cancelPending: false, reason: "already_pending")
        }
        generation &+= 1
        pendingIP = ip
        let reason = recovered ? "recovered" : (ipChanged ? "ip_changed" : (sawFaultErr ? "listener_err" : "pending_retry"))
        return EP2PathUpdateDecision(shouldSchedule: true, cancelPending: true, reason: reason)
    }

    public mutating func applySilentFault(targetIP: String?, currentErrs: UInt64) -> EP2PathUpdateDecision {
        guard currentErrs > lastObservedErrs else {
            return EP2PathUpdateDecision(shouldSchedule: false, cancelPending: false, reason: "no_new_err")
        }
        lastObservedErrs = currentErrs
        guard let ip = targetIP else {
            lastSatisfied = false
            return EP2PathUpdateDecision(shouldSchedule: false, cancelPending: false, reason: "no_candidate")
        }
        lastSatisfied = true
        needsRebind = true
        generation &+= 1
        pendingIP = ip
        return EP2PathUpdateDecision(shouldSchedule: true, cancelPending: true, reason: "listener_err")
    }

    public mutating func applyRebindResult(
        targetIP: String,
        outcome: EP2RebindOutcome,
        currentErrs: UInt64
    ) {
        pendingIP = nil
        lastObservedErrs = currentErrs
        switch outcome {
        case .completed:
            lastBoundIP = targetIP
            needsRebind = false
        case .rejectedNonRetryable:
            needsRebind = false
        case .pipeError, .pendingTimeout, .inactive, .transientFailure:
            // Preserve needsRebind = true so subsequent path events retry cleanly (F-2).
            needsRebind = true
        }
    }
}
