import CryptoKit
import Darwin
import Foundation
import Network
import os

public struct PCBridgeResponse: Sendable {
    public let ok: Bool
    public let output: String
    public let imageData: Data?
}

/// Loopback-only TCP listener on `127.0.0.1:48731` bridged over physical USB via `usbmux` from Windows `mochi_pc_bridge.py`,
/// plus Qwen4 EP=2 worker lifecycle controls (loopback by default; explicit opt-in for private USB-C NCM / RFC1918 LAN).
@MainActor
public final class PCBridgeServer: ObservableObject {
    public static let defaultPort: UInt16 = 48731
    public static let mtpRingMagic = "3MTP"
    public static let mtpRingMTU = 65_536
    public static let mtpLanes: Set<String> = ["CONTROL", "KV_STREAM", "VOICE_PCM"]
    public static let unifiedModelID = "Qwen4-35B-A3B"
    public static let unifiedVocabSize = 248_320
    public static let unifiedExpertsPerLayer = 256
    public static let soloStreamerCore = "S12_MochiSolo763BMetalStreamer"

    @Published public private(set) var isListening = false
    @Published public private(set) var isConnected = false
    @Published public private(set) var isEP2WorkerActive = false
    @Published public private(set) var ep2AllowLAN = false
    @Published public private(set) var connectedHost = ""
    @Published public private(set) var screenResolution = ""
    @Published public private(set) var lastBridgeEvent = ""

    private let netQueue = DispatchQueue(label: "mochi.pc.usb.bridge", qos: .userInitiated)
    private let packQueue = DispatchQueue(label: "mochi.ep2.pack.load", qos: .userInitiated)
    private let workerEpochLock = OSAllocatedUnfairLock(initialState: UInt64(0))
    private let ep2ActiveLock = OSAllocatedUnfairLock(initialState: false)
    private var ep2PathMonitor: MochiEP2PathMonitor?
    private let maxBufferBytes = 4 * 1024 * 1024
    private var listener: NWListener?
    private var activeConnection: NWConnection?
    private var rxBuffer = Data()
    private var pending: [String: CheckedContinuation<PCBridgeResponse, Never>] = [:]
    private var isEnabled = false
    private var sessionSecret = Data()
    private var isAuthenticated = false
    private var lastVerifiedSeq: UInt64 = 0
    private var activeMtpFrames: UInt64 = 0
    private var workerEpoch: UInt64 = 0

    private static func zeroize(_ data: inout Data) {
        if !data.isEmpty {
            data.withUnsafeMutableBytes { raw in
                if let base = raw.baseAddress {
                    _ = memset_s(base, raw.count, 0, raw.count)
                }
            }
            data.removeAll(keepingCapacity: false)
        }
    }

    public func configureSharedSecret(_ secret: Data) {
        guard secret.count >= 32 else { return }
        Self.zeroize(&sessionSecret)
        sessionSecret = secret
        sessionSecret.withUnsafeBytes { raw in
            if let base = raw.bindMemory(to: UInt8.self).baseAddress {
                _ = mochi_ep2_set_secret(base, sessionSecret.count)
            }
        }
    }

    @discardableResult
    public func configureSharedSecret(passphrase: String) -> Bool {
        let raw = Data(passphrase.utf8)
        guard raw.count >= 32 else { return false }
        configureSharedSecret(raw)
        return true
    }

    public func clearSharedSecret() {
        Self.zeroize(&sessionSecret)
        mochi_ep2_clear_secret()
    }

    public func ensureSessionSecret() {
        guard sessionSecret.count < 32 else { return }
        let key = SymmetricKey(size: .bits256)
        var secretBytes = key.withUnsafeBytes { bytes -> Data in
            let hex = bytes.map { String(format: "%02x", $0) }.joined()
            return Data(hex.utf8)
        }
        configureSharedSecret(secretBytes)
        Self.zeroize(&secretBytes)
    }

    public func setEP2AllowLAN(_ allow: Bool) {
        ep2AllowLAN = allow
        _ = mochi_ep2_set_bind_mode(allow ? 1 : 0)
    }

    private static func envValue(_ name: String) -> String? {
        guard let ptr = getenv(name) else { return nil }
        return String(cString: ptr)
    }

    private static func envFlagEnabled(_ name: String) -> Bool {
        envValue(name) == "1"
    }

    private func armEP2PathMonitorIfEnabled() {
        ep2ActiveLock.withLock { $0 = true }
        ep2PathMonitor?.stop()
        ep2PathMonitor = nil
        guard Self.envFlagEnabled("MOCHI_EP2_KEEPALIVE") else { return }
        let strict = Self.envFlagEnabled("MOCHI_EP2_STRICT_NCM")
        let rawBind = ep2AllowLAN ? Self.envValue("MOCHI_EP2_BIND_IP") : "127.0.0.1"
        let initialIP = (rawBind?.isEmpty == false) ? rawBind : nil
        let activeLock = ep2ActiveLock
        let mon = MochiEP2PathMonitor(
            strictNcmOnly: strict,
            isServerRunning: { activeLock.withLock { $0 } }
        )
        ep2PathMonitor = mon
        mon.start(initialBindIP: initialIP)
    }

    private func bumpWorkerEpoch() -> UInt64 {
        workerEpoch += 1
        let ep = workerEpoch
        workerEpochLock.withLock { $0 = ep }
        return ep
    }

    @discardableResult
    public func startEP2WorkerAsync(packDirectory: URL? = nil, allowLAN: Bool? = nil) async -> Bool {
        let myEpoch = bumpWorkerEpoch()
        if let allowLAN {
            setEP2AllowLAN(allowLAN)
        } else {
            _ = mochi_ep2_set_bind_mode(ep2AllowLAN ? 1 : 0)
        }
        ensureSessionSecret()
        if let packDirectory {
            let manifestURL = packDirectory.appendingPathComponent("q4ep_manifest.bin")
            if FileManager.default.fileExists(atPath: manifestURL.path) {
                let packPath = packDirectory.path
                let epochLock = self.workerEpochLock
                let loadRC: Int32 = await withCheckedContinuation { cont in
                    packQueue.async {
                        if epochLock.withLock({ $0 != myEpoch }) {
                            cont.resume(returning: -125)
                            return
                        }
                        let rc = packPath.withCString { cPath in
                            mochi_ep2_load_q4_pack(cPath, 1)
                        }
                        if rc == 0 && epochLock.withLock({ $0 != myEpoch }) {
                            mochi_ep2_unload_q4_pack()
                            cont.resume(returning: -125)
                            return
                        }
                        cont.resume(returning: rc)
                    }
                }
                guard isEnabled, workerEpoch == myEpoch else {
                    return false
                }
                if loadRC != 0 {
                    lastBridgeEvent = "Failed to load paired EP=2 expert pack (rc=\(loadRC))."
                    isEP2WorkerActive = false
                    return false
                }
            }
        }
        guard isEnabled, workerEpoch == myEpoch else {
            return false
        }
        let rc = mochi_ep2_server_start(MOCHI_EP2_DEFAULT_PORT)
        isEP2WorkerActive = (rc == 0)
        if rc != 0 {
            ep2ActiveLock.withLock { $0 = false }
            mochi_ep2_unload_q4_pack()
            lastBridgeEvent = "Unable to bind paired EP=2 worker ports."
            return false
        }
        armEP2PathMonitorIfEnabled()
        return true
    }

    public func stopEP2Worker(clearSecret: Bool = false) {
        _ = bumpWorkerEpoch()
        ep2ActiveLock.withLock { $0 = false }
        ep2PathMonitor?.stop()
        ep2PathMonitor = nil
        mochi_ep2_server_stop()
        mochi_ep2_unload_q4_pack()
        isEP2WorkerActive = false
        if clearSecret {
            clearSharedSecret()
        }
    }

    private func verifyBridgeMAC(payload: String, hexTag: String) -> Bool {
        guard sessionSecret.count >= 32, hexTag.utf8.count == 64 else { return false }
        let key = SymmetricKey(data: sessionSecret)
        let mac = HMAC<SHA256>.authenticationCode(for: Data(payload.utf8), using: key)
        let expected = mac.map { String(format: "%02x", $0) }.joined()
        var diff: UInt8 = 0
        for (a, b) in zip(expected.utf8, hexTag.lowercased().utf8) { diff |= (a ^ b) }
        return diff == 0
    }

    public init() {}

    public func setEnabled(_ enabled: Bool) {
        _ = bumpWorkerEpoch()
        isEnabled = enabled
        if enabled {
            ensureSessionSecret()
            start()
            _ = mochi_ep2_set_bind_mode(ep2AllowLAN ? 1 : 0)
            let rc = mochi_ep2_server_start(MOCHI_EP2_DEFAULT_PORT)
            isEP2WorkerActive = (rc == 0)
            if rc == 0 {
                armEP2PathMonitorIfEnabled()
            } else {
                ep2ActiveLock.withLock { $0 = false }
            }
        } else {
            stop()
        }
    }

    @discardableResult
    public func setEnabledAsync(_ enabled: Bool, packDirectory: URL?, allowLAN: Bool? = nil) async -> Bool {
        isEnabled = enabled
        if enabled {
            let expectedEpoch = workerEpoch &+ 1
            let ok = await startEP2WorkerAsync(packDirectory: packDirectory, allowLAN: allowLAN)
            guard workerEpoch == expectedEpoch else {
                return false
            }
            guard ok, isEnabled else {
                isEnabled = false
                stop()
                return false
            }
            start()
            return true
        } else {
            stop()
            return true
        }
    }

    public func start() {
        guard isEnabled else { return }
        if listener != nil { return }
        do {
            let params = NWParameters.tcp
            params.allowLocalEndpointReuse = true
            guard let boundPort = NWEndpoint.Port(rawValue: Self.defaultPort) else {
                lastBridgeEvent = "Invalid USB PC bridge port configuration."
                isListening = false
                return
            }
            params.requiredLocalEndpoint = NWEndpoint.hostPort(
                host: .ipv4(.loopback),
                port: boundPort
            )
            let lst = try NWListener(using: params)
            lst.stateUpdateHandler = { [weak self] st in
                Task { @MainActor [weak self] in
                    switch st {
                    case .ready:
                        self?.isListening = true
                    case .failed(let err):
                        self?.isListening = false
                        self?.lastBridgeEvent = "Bridge listener error: \(err.localizedDescription)"
                        self?.listener = nil
                    case .cancelled:
                        self?.isListening = false
                    default:
                        break
                    }
                }
            }
            lst.newConnectionHandler = { [weak self] conn in
                Task { @MainActor [weak self] in
                    self?.acceptConnection(conn)
                }
            }
            lst.start(queue: netQueue)
            self.listener = lst
        } catch {
            lastBridgeEvent = "Unable to start USB PC bridge listener: \(error.localizedDescription)"
            isListening = false
        }
    }

    public func stop() {
        stopEP2Worker(clearSecret: true)
        listener?.cancel()
        listener = nil
        disconnectActive(reason: "Bridge paused.")
        isListening = false
    }

    private func acceptConnection(_ conn: NWConnection) {
        // Reject hijack attempts while an authenticated PC bridge session is already active.
        if activeConnection != nil && isConnected {
            conn.cancel()
            return
        }
        disconnectActive(reason: "Replaced by new USB PC connection.")
        activeConnection = conn
        rxBuffer.removeAll(keepingCapacity: false)

        conn.stateUpdateHandler = { [weak self] st in
            Task { @MainActor [weak self] in
                guard let self, self.activeConnection === conn else { return }
                switch st {
                case .ready:
                    self.receiveLoop(on: conn)
                case .failed, .cancelled:
                    self.disconnectActive(reason: "PC USB bridge disconnected.")
                default:
                    break
                }
            }
        }
        conn.start(queue: netQueue)
    }

    private func disconnectActive(reason: String) {
        if let conn = activeConnection {
            activeConnection = nil
            conn.cancel()
        }
        isAuthenticated = false
        lastVerifiedSeq = 0
        isConnected = false
        connectedHost = ""
        screenResolution = ""
        let dangling = pending
        pending.removeAll()
        for (_, cont) in dangling {
            cont.resume(returning: PCBridgeResponse(ok: false, output: reason, imageData: nil))
        }
    }

    private func receiveLoop(on conn: NWConnection) {
        conn.receive(minimumIncompleteLength: 1, maximumLength: 256 * 1024) { [weak self] data, _, isComplete, error in
            Task { @MainActor [weak self] in
                guard let self, self.activeConnection === conn else { return }
                if let data, !data.isEmpty {
                    self.rxBuffer.append(data)
                    if self.rxBuffer.count > self.maxBufferBytes {
                        self.disconnectActive(reason: "PC USB bridge frame exceeded 4 MB safety limit.")
                        return
                    }
                    self.drainFramedMessages(on: conn)
                }
                if isComplete || error != nil {
                    self.disconnectActive(reason: "PC USB cable disconnected.")
                    return
                }
                self.receiveLoop(on: conn)
            }
        }
    }

    private func drainFramedMessages(on conn: NWConnection) {
        let newline: UInt8 = 0x0A
        while let nlIdx = rxBuffer.firstIndex(of: newline) {
            let lineData = rxBuffer.subdata(in: 0..<nlIdx)
            rxBuffer.removeSubrange(0...nlIdx)
            guard !lineData.isEmpty,
                  let obj = (try? JSONSerialization.jsonObject(with: lineData)) as? [String: Any],
                  let msgType = obj["type"] as? String else {
                continue
            }

            let seqVal = (obj["seq"] as? NSNumber)?.uint64Value ?? 0
            let macHex = (obj["hmac_sha256"] as? String) ?? ""
            let macInput = "\(msgType)|\(seqVal)|\((obj["host"] as? String) ?? (obj["id"] as? String) ?? (obj["lane"] as? String) ?? "")"
            guard seqVal > lastVerifiedSeq, verifyBridgeMAC(payload: macInput, hexTag: macHex) else {
                disconnectActive(reason: "Rejected unauthenticated or replayed USB bridge frame.")
                return
            }
            lastVerifiedSeq = seqVal

            switch msgType {
            case "hello":
                let host = (obj["host"] as? String) ?? "Windows PC"
                let w = (obj["screen_w"] as? Int) ?? 0
                let h = (obj["screen_h"] as? Int) ?? 0
                if let rawVocab = obj["vocab_size"] {
                    guard let peerVocab = rawVocab as? Int, peerVocab == Self.unifiedVocabSize else {
                        disconnectActive(reason: "VOCAB_MISMATCH: expected \(Self.unifiedVocabSize) for unified \(Self.unifiedModelID) EP=2 pairing.")
                        return
                    }
                }
                isAuthenticated = true
                isConnected = true
                connectedHost = host
                screenResolution = (w > 0 && h > 0) ? "\(w)x\(h)" : ""
                lastBridgeEvent = "Authenticated USB paired \(Self.unifiedModelID) bridge to \(host)"
                sendJSON([
                    "type": "ready",
                    "version": 2,
                    "protocol": Self.mtpRingMagic,
                    "mtu": Self.mtpRingMTU,
                    "ep2_qwen4": true,
                    "model_id": Self.unifiedModelID,
                    "vocab_size": Self.unifiedVocabSize,
                    "experts_per_layer": Self.unifiedExpertsPerLayer,
                    "streamer_core": Self.soloStreamerCore,
                    "phone_zim_gb": 0
                ], on: conn)

            case "mtp_frame":
                guard isAuthenticated,
                      let magic = obj["magic"] as? String, magic == Self.mtpRingMagic,
                      let lane = obj["lane"] as? String, Self.mtpLanes.contains(lane),
                      let nBytes = obj["bytes"] as? Int, nBytes > 0, nBytes <= Self.mtpRingMTU else {
                    disconnectActive(reason: "Invalid 3-MTP ring frame rejected.")
                    return
                }
                activeMtpFrames &+= 1
                sendJSON(["type": "mtp_ack", "lane": lane, "seq": seqVal], on: conn)

            case "ping":
                guard isAuthenticated else { return }
                sendJSON(["type": "pong"], on: conn)

            case "res":
                guard isAuthenticated, let reqID = obj["id"] as? String,
                      let cont = pending.removeValue(forKey: reqID) else {
                    continue
                }
                let ok = (obj["ok"] as? Bool) ?? false
                let output = (obj["output"] as? String) ?? ""
                var imgData: Data?
                if let b64 = obj["image_b64"] as? String, !b64.isEmpty {
                    imgData = Data(base64Encoded: b64)
                }
                cont.resume(returning: PCBridgeResponse(ok: ok, output: output, imageData: imgData))

            default:
                break
            }
        }
    }

    private func sendJSON(_ dict: [String: Any], on conn: NWConnection) {
        guard var data = try? JSONSerialization.data(withJSONObject: dict, options: []) else { return }
        data.append(0x0A)
        conn.send(content: data, completion: .contentProcessed { _ in })
    }

    public func sendRequest(action: String, args: [String: String], timeoutSeconds: TimeInterval = 25) async -> PCBridgeResponse {
        guard isEnabled else {
            return PCBridgeResponse(
                ok: false,
                output: "USB PC Control is turned off in Mochi Settings.",
                imageData: nil
            )
        }
        guard isConnected, isAuthenticated, let conn = activeConnection else {
            return PCBridgeResponse(
                ok: false,
                output: "PC USB bridge is not connected. Plug your iPhone into the PC over USB and run 'Mochi USB Bridge' on your PC.",
                imageData: nil
            )
        }

        let reqID = "pc_\(UUID().uuidString.prefix(10).lowercased())"
        let payload: [String: Any] = [
            "type": "req",
            "id": reqID,
            "action": action,
            "args": args,
        ]

        return await withCheckedContinuation { cont in
            pending[reqID] = cont
            sendJSON(payload, on: conn)
            Task { @MainActor [weak self] in
                try? await Task.sleep(for: .seconds(timeoutSeconds))
                guard let self, let timedOut = self.pending.removeValue(forKey: reqID) else { return }
                timedOut.resume(returning: PCBridgeResponse(
                    ok: false,
                    output: "PC bridge action '\(action)' timed out after \(Int(timeoutSeconds))s.",
                    imageData: nil
                ))
            }
        }
    }
}
