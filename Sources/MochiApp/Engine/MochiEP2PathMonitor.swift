import Darwin
import Foundation
import MochiCore
import Network
import os

/// Monitors USB-C NCM link transitions and triggers zero-reload EP=2 socket rebinds.
/// Exposes C symbols via Resources/Mochi-Bridging-Header.h (F-6a).
/// All mutable state except `desiredSessionGen` is confined strictly to `queue`.
final class MochiEP2PathMonitor: @unchecked Sendable {
    /// Must be non-blocking (never call DispatchQueue.main.sync or lock caller state).
    typealias LogHandler = @Sendable (String) -> Void

    private let queue = DispatchQueue(label: "mochi.ep2.path-monitor", qos: .utility)
    private let desiredSessionGen = OSAllocatedUnfairLock<UInt64>(initialState: 0)
    private let debounceSeconds: TimeInterval
    private let retryDelaysSeconds: [TimeInterval] = [0.5, 1.0]
    private let pollIntervalSeconds: TimeInterval = 0.025
    private let faultPollIntervalSeconds: TimeInterval = 1.0
    private let maxPollChecks = 10
    private let strictNcmOnly: Bool
    private let isServerRunning: @Sendable () -> Bool
    private let log: LogHandler

    private var monitor: NWPathMonitor?
    private var faultTimer: DispatchSourceTimer?
    private var started = false
    private var sessionGen: UInt64 = 0
    private var state = EP2RebindState(initialBindIP: nil, initialErrs: 0)
    private var debounceWork: DispatchWorkItem?
    private var retryWork: DispatchWorkItem?
    private var pollWork: DispatchWorkItem?

    init(
        debounceSeconds: TimeInterval = 1.0,
        strictNcmOnly: Bool = true,
        isServerRunning: @escaping @Sendable () -> Bool,
        log: @escaping LogHandler = { _ in }
    ) {
        self.debounceSeconds = debounceSeconds
        self.strictNcmOnly = strictNcmOnly
        self.isServerRunning = isServerRunning
        self.log = log
    }

    deinit {
        // Lock-free cancellation without queue.sync or off-queue pathUpdateHandler writes (F-3, F-6c).
        _ = desiredSessionGen.withLock { $0 &+= 1; return $0 }
        cancelAllTimers()
        monitor?.cancel()
        monitor = nil
    }

    /// Callers pass the actual initial bound IPv4 string when already bound to skip a spurious 1s rebind (F-6d).
    func start(initialBindIP: String?) {
        let reqGen = desiredSessionGen.withLock { $0 &+= 1; return $0 }
        queue.async { [weak self] in
            guard let self, self.isDesired(reqGen) else { return }
            self.cancelAllTimers()
            self.monitor?.pathUpdateHandler = nil
            self.monitor?.cancel()
            self.monitor = nil

            self.started = true
            self.sessionGen = reqGen
            var nextState = EP2RebindState(
                initialBindIP: initialBindIP,
                initialErrs: mochi_ep2_rebind_errs()
            )
            nextState.generation = self.state.generation &+ 1
            self.state = nextState

            // Unfiltered monitor: local-only USB-C NCM / Hotspot bridge may report .unsatisfied (F-1).
            let mon = NWPathMonitor()
            mon.pathUpdateHandler = { [weak self] _ in
                self?.handlePathUpdate(sessionGen: reqGen)
            }
            self.monitor = mon
            mon.start(queue: self.queue)

            let timer = DispatchSource.makeTimerSource(queue: self.queue)
            timer.schedule(
                deadline: .now() + self.faultPollIntervalSeconds,
                repeating: self.faultPollIntervalSeconds,
                leeway: .milliseconds(200)
            )
            timer.setEventHandler { [weak self] in
                self?.checkSilentFault(sessionGen: reqGen)
            }
            self.faultTimer = timer
            timer.resume()
        }
    }

    /// Non-blocking stop safe from @MainActor and Swift concurrency actors (F-3).
    func stop() {
        _ = desiredSessionGen.withLock { $0 &+= 1; return $0 }
        queue.async { [weak self] in
            guard let self else { return }
            self.started = false
            self.state.needsRebind = false
            self.state.pendingIP = nil
            self.state.generation &+= 1
            self.cancelAllTimers()
            self.monitor?.pathUpdateHandler = nil
            self.monitor?.cancel()
            self.monitor = nil
        }
    }

    private func isDesired(_ reqGen: UInt64) -> Bool {
        desiredSessionGen.withLock { $0 == reqGen }
    }

    private func cancelWorkItems() {
        debounceWork?.cancel()
        debounceWork = nil
        retryWork?.cancel()
        retryWork = nil
        pollWork?.cancel()
        pollWork = nil
    }

    private func cancelAllTimers() {
        cancelWorkItems()
        faultTimer?.cancel()
        faultTimer = nil
    }

    private func checkSilentFault(sessionGen reqGen: UInt64) {
        guard isDesired(reqGen), started, sessionGen == reqGen else { return }
        let targetIP = Self.detectCandidateIPv4(strictNcmOnly: strictNcmOnly)
        let decision = state.applySilentFault(targetIP: targetIP, currentErrs: mochi_ep2_rebind_errs())
        guard decision.shouldSchedule, let ip = targetIP else { return }
        scheduleDebouncedRebind(ip: ip, sessionGen: reqGen, gen: state.generation, reason: decision.reason)
    }

    private func handlePathUpdate(sessionGen reqGen: UInt64) {
        guard isDesired(reqGen), started, sessionGen == reqGen else { return }
        let ncmIP = Self.detectCandidateIPv4(strictNcmOnly: strictNcmOnly)
        let workInFlight = (debounceWork != nil || retryWork != nil || pollWork != nil)
        let wasSatisfied = state.lastSatisfied
        let decision = state.applyPathUpdate(
            targetIP: ncmIP,
            currentErrs: mochi_ep2_rebind_errs(),
            workInFlight: workInFlight
        )
        if decision.cancelPending && !decision.shouldSchedule {
            if wasSatisfied && ncmIP == nil {
                log("ep2_path: link unsatisfied; awaiting recovery")
            }
            cancelWorkItems()
            return
        }
        guard decision.shouldSchedule, let ip = ncmIP else { return }
        scheduleDebouncedRebind(ip: ip, sessionGen: reqGen, gen: state.generation, reason: decision.reason)
    }

    private func scheduleDebouncedRebind(ip: String, sessionGen reqGen: UInt64, gen: UInt64, reason: String) {
        cancelWorkItems()
        let work = DispatchWorkItem { [weak self] in
            guard let self, self.isDesired(reqGen), self.started, self.sessionGen == reqGen, self.state.generation == gen else { return }
            self.debounceWork = nil
            self.attemptRebind(ip: ip, attemptIndex: 0, sessionGen: reqGen, gen: gen, reason: reason)
        }
        debounceWork = work
        queue.asyncAfter(deadline: .now() + debounceSeconds, execute: work)
    }

    private func attemptRebind(ip: String, attemptIndex: Int, sessionGen reqGen: UInt64, gen: UInt64, reason: String) {
        guard isDesired(reqGen), started, sessionGen == reqGen, state.generation == gen else { return }
        guard isServerRunning(), mochi_ep2_has_loaded_pack() == 1 else {
            state.applyRebindResult(targetIP: ip, outcome: .inactive, currentErrs: mochi_ep2_rebind_errs())
            log("ep2_path: skip rebind (\(reason)); server or pack inactive")
            return
        }
        let prevCount = mochi_ep2_rebind_count()
        let prevErrs = mochi_ep2_rebind_errs()
        // mochi_ep2_server_rebind_sockets() synchronously parses cstr under srv.mu before returning (F-6b).
        let rc = ip.withCString { cstr in
            mochi_ep2_server_rebind_sockets(cstr)
        }
        if rc == -ENOTCONN || rc == -EINVAL {
            state.applyRebindResult(targetIP: ip, outcome: .rejectedNonRetryable, currentErrs: mochi_ep2_rebind_errs())
            log("ep2_path: rebind rejected rc=\(rc) reason=\(reason); stopping retries")
            return
        }
        if rc == -EIO {
            state.applyRebindResult(targetIP: ip, outcome: .pipeError, currentErrs: mochi_ep2_rebind_errs())
            log("ep2_path: rebind pipe error rc=\(rc) reason=\(reason); awaiting next event")
            return
        }
        if rc != 0 {
            scheduleRetry(ip: ip, nextAttemptIndex: attemptIndex + 1, sessionGen: reqGen, gen: gen, reason: "rc_\(rc)")
            return
        }
        pollRebindResult(
            ip: ip,
            prevCount: prevCount,
            prevErrs: prevErrs,
            attemptIndex: attemptIndex,
            checkNum: 0,
            sessionGen: reqGen,
            gen: gen,
            reason: reason
        )
    }

    private func pollRebindResult(
        ip: String,
        prevCount: UInt64,
        prevErrs: UInt64,
        attemptIndex: Int,
        checkNum: Int,
        sessionGen reqGen: UInt64,
        gen: UInt64,
        reason: String
    ) {
        guard isDesired(reqGen), started, sessionGen == reqGen, state.generation == gen else { return }
        let curCount = mochi_ep2_rebind_count()
        let curErrs = mochi_ep2_rebind_errs()
        if curCount > prevCount {
            pollWork = nil
            state.applyRebindResult(targetIP: ip, outcome: .completed, currentErrs: curErrs)
            log("ep2_path: rebind complete count=\(curCount) reason=\(reason)")
            return
        }
        if curErrs > prevErrs {
            pollWork = nil
            state.lastObservedErrs = curErrs
            scheduleRetry(ip: ip, nextAttemptIndex: attemptIndex + 1, sessionGen: reqGen, gen: gen, reason: "bind_err")
            return
        }
        if checkNum + 1 >= maxPollChecks {
            pollWork = nil
            state.applyRebindResult(targetIP: ip, outcome: .pendingTimeout, currentErrs: curErrs)
            log("ep2_path: rebind status pending after \(maxPollChecks) checks")
            return
        }
        let work = DispatchWorkItem { [weak self] in
            guard let self, self.isDesired(reqGen), self.started, self.sessionGen == reqGen, self.state.generation == gen else { return }
            self.pollWork = nil
            self.pollRebindResult(
                ip: ip,
                prevCount: prevCount,
                prevErrs: prevErrs,
                attemptIndex: attemptIndex,
                checkNum: checkNum + 1,
                sessionGen: reqGen,
                gen: gen,
                reason: reason
            )
        }
        pollWork = work
        queue.asyncAfter(deadline: .now() + pollIntervalSeconds, execute: work)
    }

    private func scheduleRetry(ip: String, nextAttemptIndex: Int, sessionGen reqGen: UInt64, gen: UInt64, reason: String) {
        let retryIdx = nextAttemptIndex - 1
        guard retryIdx >= 0 && retryIdx < retryDelaysSeconds.count else {
            state.applyRebindResult(targetIP: ip, outcome: .transientFailure, currentErrs: mochi_ep2_rebind_errs())
            log("ep2_path: retries exhausted reason=\(reason)")
            return
        }
        let delay = retryDelaysSeconds[retryIdx]
        let work = DispatchWorkItem { [weak self] in
            guard let self, self.isDesired(reqGen), self.started, self.sessionGen == reqGen, self.state.generation == gen else { return }
            self.retryWork = nil
            self.attemptRebind(ip: ip, attemptIndex: nextAttemptIndex, sessionGen: reqGen, gen: gen, reason: "retry_\(reason)")
        }
        retryWork = work
        queue.asyncAfter(deadline: .now() + delay, execute: work)
    }

    private static func detectCandidateIPv4(strictNcmOnly: Bool) -> String? {
        var ifaddrPtr: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&ifaddrPtr) == 0, let first = ifaddrPtr else { return nil }
        defer { freeifaddrs(first) }

        var candidates: [EP2IPv4Candidate] = []
        var cursor: UnsafeMutablePointer<ifaddrs>? = first
        while let cur = cursor {
            defer { cursor = cur.pointee.ifa_next }
            let flags = Int32(cur.pointee.ifa_flags)
            guard (flags & IFF_UP) != 0,
                  (flags & IFF_RUNNING) != 0,
                  (flags & IFF_LOOPBACK) == 0,
                  let rawName = cur.pointee.ifa_name,
                  let addr = cur.pointee.ifa_addr,
                  addr.pointee.sa_family == UInt8(AF_INET),
                  Int(addr.pointee.sa_len) >= MemoryLayout<sockaddr_in>.size else {
                continue
            }
            var sin = sockaddr_in()
            memcpy(&sin, addr, MemoryLayout<sockaddr_in>.size)
            let ipHost = UInt32(bigEndian: sin.sin_addr.s_addr)
            var buf = [CChar](repeating: 0, count: Int(INET_ADDRSTRLEN))
            guard inet_ntop(AF_INET, &sin.sin_addr, &buf, socklen_t(INET_ADDRSTRLEN)) != nil else {
                continue
            }
            candidates.append(EP2IPv4Candidate(ifName: String(cString: rawName), ip: String(cString: buf), ipHostOrder: ipHost))
        }
        return EP2PathPolicy.selectBestCandidate(candidates, strictNcmOnly: strictNcmOnly)?.ip
    }
}
