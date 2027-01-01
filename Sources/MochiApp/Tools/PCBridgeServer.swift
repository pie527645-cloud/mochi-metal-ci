import CryptoKit
import Foundation
import Network
import os

public struct PCBridgeResponse: Sendable {
    public let ok: Bool
    public let output: String
    public let imageData: Data?
}

/// Loopback-only TCP listener on `127.0.0.1:48731` bridged over physical USB via `usbmux` from Windows `mochi_pc_bridge.py`.
/// Zero Wi-Fi/LAN ports are exposed; accepts only local USB-tunneled connections while Mochi is unlocked.
@MainActor
public final class PCBridgeServer: ObservableObject {
    public static let defaultPort: UInt16 = 48731
    public static let mtpRingMagic = "3MTP"
    public static let mtpRingMTU = 65_536
    public static let mtpLanes: Set<String> = ["CONTROL", "KV_STREAM", "VOICE_PCM"]
    public static let unifiedModelID = "DeepSeek-V4.1-Flash-1214"
    public static let unifiedVocabSize = 129_280
    public static let unifiedExpertsPerLayer = 512
    public static let soloStreamerCore = "S12_MochiSolo763BMetalStreamer"

    @Published public private(set) var isListening = false
    @Published public private(set) var isConnected = false
    @Published public private(set) var connectedHost = ""
    @Published public private(set) var screenResolution = ""
    @Published public private(set) var lastBridgeEvent = ""

    private let netQueue = DispatchQueue(label: "mochi.pc.usb.bridge", qos: .userInitiated)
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

    public func configureSharedSecret(_ secret: Data) {
        guard secret.count >= 32 else { return }
        sessionSecret = secret
        secret.withUnsafeBytes { raw in
            if let base = raw.bindMemory(to: UInt8.self).baseAddress {
                _ = mochi_ep2_set_secret(base, secret.count)
            }
        }
    }

    private func verifyBridgeMAC(payload: String, hexTag: String) -> Bool {
        guard sessionSecret.count >= 32, hexTag.count == 64 else { return false }
        let key = SymmetricKey(data: sessionSecret)
        let mac = HMAC<SHA256>.authenticationCode(for: Data(payload.utf8), using: key)
        let expected = mac.map { String(format: "%02x", $0) }.joined()
        var diff: UInt8 = 0
        for (a, b) in zip(expected.utf8, hexTag.lowercased().utf8) { diff |= (a ^ b) }
        return diff == 0
    }

    public init() {}

    public func setEnabled(_ enabled: Bool) {
        isEnabled = enabled
        if enabled {
            start()
            _ = mochi_ep2_server_start(MOCHI_EP2_DEFAULT_PORT)
        } else {
            mochi_ep2_server_stop()
            stop()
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
        mochi_ep2_server_stop()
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
                        disconnectActive(reason: "VOCAB_MISMATCH: expected 129280 for unified DeepSeek-V4.1-Flash-1214 Dual-Device Turbo.")
                        return
                    }
                }
                isAuthenticated = true
                isConnected = true
                connectedHost = host
                screenResolution = (w > 0 && h > 0) ? "\(w)x\(h)" : ""
                lastBridgeEvent = "Authenticated USB Dual-Device Turbo 763B bridge to \(host)"
                sendJSON([
                    "type": "ready",
                    "version": 2,
                    "protocol": Self.mtpRingMagic,
                    "mtu": Self.mtpRingMTU,
                    "dual_turbo_763b": true,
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
