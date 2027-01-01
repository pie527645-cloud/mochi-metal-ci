import CryptoKit
import Foundation
import zlib

public enum VaultError: Error, LocalizedError {
    case missingVaultKey
    case invalidKeyFile(String)
    case wrongPassphrase
    case invalidVaultHeader
    case payloadTooLarge
    case corruptedPayload
    case locked

    public var errorDescription: String? {
        switch self {
        case .missingVaultKey:
            return "Vault key file is missing."
        case .invalidKeyFile(let msg):
            return "Invalid vault key metadata: \(msg)"
        case .wrongPassphrase:
            return "Wrong passphrase."
        case .invalidVaultHeader:
            return "Encrypted vault header is invalid or damaged."
        case .payloadTooLarge:
            return "Decompressed vault exceeds 64 MB safety limit."
        case .corruptedPayload:
            return "Vault payload is not valid UTF-8 JSON."
        case .locked:
            return "Vault is locked."
        }
    }
}

public enum ZlibCodec {
    public static func compress(_ input: Data) throws -> Data {
        if input.isEmpty {
            return Data([0x78, 0x01, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01])
        }
        let bound = Int(compressBound(uLong(input.count)))
        var out = Data(count: bound)
        var destLen = uLong(bound)
        let rc: Int32 = input.withUnsafeBytes { inRaw in
            out.withUnsafeMutableBytes { outRaw in
                guard let inPtr = inRaw.bindMemory(to: Bytef.self).baseAddress,
                      let outPtr = outRaw.bindMemory(to: Bytef.self).baseAddress else {
                    return Z_DATA_ERROR
                }
                return compress2(outPtr, &destLen, inPtr, uLong(input.count), 1)
            }
        }
        guard rc == Z_OK else {
            throw VaultError.corruptedPayload
        }
        out.count = Int(destLen)
        return out
    }

    public static func decompress(_ compressed: Data, maxBytes: Int = 64 * 1024 * 1024) throws -> Data {
        guard !compressed.isEmpty else {
            throw VaultError.corruptedPayload
        }
        var stream = z_stream()
        let initRc = inflateInit_(&stream, ZLIB_VERSION, Int32(MemoryLayout<z_stream>.size))
        guard initRc == Z_OK else {
            throw VaultError.corruptedPayload
        }
        defer { inflateEnd(&stream) }

        var output = Data()
        let chunkSize = 65_536
        var buffer = [UInt8](repeating: 0, count: chunkSize)

        let rc: Int32 = compressed.withUnsafeBytes { rawBuf in
            guard let base = rawBuf.bindMemory(to: Bytef.self).baseAddress else {
                return Z_DATA_ERROR
            }
            stream.next_in = UnsafeMutablePointer<Bytef>(mutating: base)
            stream.avail_in = uInt(compressed.count)

            while true {
                let status: Int32 = buffer.withUnsafeMutableBytes { bufRaw in
                    guard let outPtr = bufRaw.bindMemory(to: Bytef.self).baseAddress else {
                        return Z_DATA_ERROR
                    }
                    stream.next_out = outPtr
                    stream.avail_out = uInt(chunkSize)
                    return inflate(&stream, Z_NO_FLUSH)
                }

                let produced = chunkSize - Int(stream.avail_out)
                if produced > 0 {
                    if output.count + produced > maxBytes {
                        return Z_MEM_ERROR
                    }
                    output.append(buffer, count: produced)
                }

                if status == Z_STREAM_END {
                    return Z_OK
                }
                if status != Z_OK {
                    return status
                }
                if stream.avail_in == 0 && stream.avail_out > 0 {
                    return Z_DATA_ERROR
                }
            }
        }

        if rc == Z_MEM_ERROR {
            throw VaultError.payloadTooLarge
        }
        guard rc == Z_OK else {
            throw VaultError.corruptedPayload
        }
        return output
    }
}

public struct VaultKeyMetadata: Codable {
    public var version: Int
    public var mode: String
    public var salt_b64: String?
    public var scrypt_n: Int?
    public var scrypt_r: Int?
    public var scrypt_p: Int?
    public var nonce_b64: String?
    public var tag_b64: String?
    public var wrapped_b64: String
}

public struct VaultDiskSignature: Equatable, Sendable {
    public let modifiedAt: Date
    public let byteSize: UInt64

    public init(modifiedAt: Date, byteSize: UInt64) {
        self.modifiedAt = modifiedAt
        self.byteSize = byteSize
    }
}

/// Authenticated AES-256-GCM + scrypt encrypted vault compatible with desktop Mochi `MCHV1` files.
public final class MochiVault {
    public static let magic = Data("MCHV1".utf8)
    public static let defaultScryptN = 32_768
    public static let defaultScryptR = 8
    public static let defaultScryptP = 1
    public static let maxPayloadBytes = 64 * 1024 * 1024

    public let directoryURL: URL
    public var keyFileURL: URL { directoryURL.appendingPathComponent("mochi.key") }
    public var vaultFileURL: URL { directoryURL.appendingPathComponent("mochi.vault") }
    public var backupFileURL: URL { directoryURL.appendingPathComponent("mochi.vault.bak") }

    private let lock = NSRecursiveLock()
    private var masterKeyData: Data?

    public init(directoryURL: URL) {
        self.directoryURL = directoryURL
    }

    deinit {
        lockVault()
    }

    public var isUnlocked: Bool {
        lock.lock()
        defer { lock.unlock() }
        return masterKeyData?.count == 32
    }

    public var hasExistingVaultFiles: Bool {
        let fm = FileManager.default
        return fm.fileExists(atPath: keyFileURL.path)
            || fm.fileExists(atPath: vaultFileURL.path)
            || fm.fileExists(atPath: backupFileURL.path)
    }

    public func currentDiskSignature() -> VaultDiskSignature? {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: vaultFileURL.path),
              let mtime = attrs[.modificationDate] as? Date,
              let num = attrs[.size] as? NSNumber else {
            return nil
        }
        return VaultDiskSignature(modifiedAt: mtime, byteSize: num.uint64Value)
    }

    public func existingKeyMode() -> String? {
        guard let data = try? Data(contentsOf: keyFileURL),
              let meta = try? JSONDecoder().decode(VaultKeyMetadata.self, from: data) else {
            return nil
        }
        return meta.mode
    }

    public func lockVault() {
        lock.lock()
        defer { lock.unlock() }
        if var k = masterKeyData {
            k.resetBytes(in: 0..<k.count)
        }
        masterKeyData = nil
    }

    public func initializeNewVault(passphrase: String) throws -> [String: Any] {
        lock.lock()
        defer { lock.unlock() }
        guard passphrase.count >= 6 else {
            throw VaultError.invalidKeyFile("Passphrase must be at least 6 characters.")
        }
        try FileManager.default.createDirectory(at: directoryURL, withIntermediateDirectories: true)

        var master = Data(count: 32)
        let rngStatus = master.withUnsafeMutableBytes { buf -> OSStatus in
            guard let ptr = buf.baseAddress else { return errSecParam }
            return SecRandomCopyBytes(kSecRandomDefault, 32, ptr)
        }
        guard rngStatus == errSecSuccess else {
            throw VaultError.corruptedPayload
        }

        try writePassphraseKey(masterKey: master, passphrase: passphrase)
        self.masterKeyData = master
        let payload = Self.defaultPayload()
        try savePayload(payload)
        return payload
    }

    public func unlock(passphrase: String) throws -> [String: Any] {
        lock.lock()
        defer { lock.unlock() }

        guard FileManager.default.fileExists(atPath: keyFileURL.path) else {
            if !hasExistingVaultFiles {
                return try initializeNewVault(passphrase: passphrase)
            }
            throw VaultError.missingVaultKey
        }

        let keyRaw = try Data(contentsOf: keyFileURL)
        let meta: VaultKeyMetadata
        do {
            meta = try JSONDecoder().decode(VaultKeyMetadata.self, from: keyRaw)
        } catch {
            throw VaultError.invalidKeyFile("Unreadable JSON")
        }

        guard meta.version == 1 else {
            throw VaultError.invalidKeyFile("Unsupported vault key version: \(meta.version)")
        }

        guard meta.mode == "passphrase" else {
            throw VaultError.invalidKeyFile(
                meta.mode == "dpapi"
                    ? "This PC vault uses Windows DPAPI auto-unlock. Switch your PC vault to passphrase mode before copying it to iPhone."
                    : "Unsupported key mode: \(meta.mode)"
            )
        }

        guard let saltB64 = meta.salt_b64,
              let salt = Data(base64Encoded: saltB64),
              salt.count >= 16, salt.count <= 64,
              let nonceB64 = meta.nonce_b64,
              let nonceData = Data(base64Encoded: nonceB64),
              nonceData.count == 12,
              let tagB64 = meta.tag_b64,
              let tagData = Data(base64Encoded: tagB64),
              tagData.count == 16,
              let wrapped = Data(base64Encoded: meta.wrapped_b64),
              wrapped.count == 32 else {
            throw VaultError.invalidKeyFile("Missing or invalid key fields.")
        }

        let n = meta.scrypt_n ?? Self.defaultScryptN
        let r = meta.scrypt_r ?? Self.defaultScryptR
        let p = meta.scrypt_p ?? Self.defaultScryptP
        let scryptMemBytes = Int64(n) * 128 * Int64(r)
        guard n >= 1024, Scrypt.allowedN.contains(n),
              r >= 1, r <= 16,
              p >= 1, p <= 16,
              scryptMemBytes > 0, scryptMemBytes <= Scrypt.maxMemoryBytes else {
            throw VaultError.invalidKeyFile("Unsupported scrypt parameters in vault key file.")
        }
        let kek = try Scrypt.deriveKey(password: Data(passphrase.utf8), salt: salt, n: n, r: r, p: p, dkLen: 32)
        let symmetricKEK = SymmetricKey(data: kek)
        let nonce = try AES.GCM.Nonce(data: nonceData)
        let box = try AES.GCM.SealedBox(nonce: nonce, ciphertext: wrapped, tag: tagData)

        let unwrapped: Data
        do {
            unwrapped = try AES.GCM.open(box, using: symmetricKEK)
        } catch {
            throw VaultError.wrongPassphrase
        }
        guard unwrapped.count == 32 else {
            throw VaultError.wrongPassphrase
        }

        self.masterKeyData = unwrapped
        do {
            return try loadPayload()
        } catch {
            lockVault()
            throw error
        }
    }

    public func loadPayload() throws -> [String: Any] {
        lock.lock()
        defer { lock.unlock() }
        guard masterKeyData != nil else { throw VaultError.locked }

        if FileManager.default.fileExists(atPath: vaultFileURL.path) {
            do {
                let blob = try Data(contentsOf: vaultFileURL)
                return try decryptBlob(blob)
            } catch {
                if FileManager.default.fileExists(atPath: backupFileURL.path) {
                    let bakBlob = try Data(contentsOf: backupFileURL)
                    let payload = try decryptBlob(bakBlob)
                    try bakBlob.write(to: vaultFileURL, options: [.atomic, .completeFileProtection])
                    return payload
                }
                throw error
            }
        } else if FileManager.default.fileExists(atPath: backupFileURL.path) {
            let bakBlob = try Data(contentsOf: backupFileURL)
            let payload = try decryptBlob(bakBlob)
            try bakBlob.write(to: vaultFileURL, options: [.atomic, .completeFileProtection])
            return payload
        } else {
            let fresh = Self.defaultPayload()
            try savePayload(fresh)
            return fresh
        }
    }

    public func savePayload(_ payload: [String: Any]) throws {
        let jsonData = try JSONSerialization.data(withJSONObject: payload, options: [])
        try saveJSONData(jsonData)
    }

    public func saveJSONData(_ jsonData: Data) throws {
        lock.lock()
        defer { lock.unlock() }
        guard let key = masterKeyData, key.count == 32 else { throw VaultError.locked }
        try FileManager.default.createDirectory(at: directoryURL, withIntermediateDirectories: true)

        let compressed = try ZlibCodec.compress(jsonData)

        let nonce = AES.GCM.Nonce()
        let symKey = SymmetricKey(data: key)
        let sealed = try AES.GCM.seal(compressed, using: symKey, nonce: nonce)

        var blob = Data()
        blob.reserveCapacity(Self.magic.count + 12 + 16 + sealed.ciphertext.count)
        blob.append(Self.magic)
        blob.append(contentsOf: nonce)
        blob.append(sealed.tag)
        blob.append(sealed.ciphertext)

        let fm = FileManager.default
        var rotatedBackup = false
        if fm.fileExists(atPath: vaultFileURL.path),
           let existingBlob = try? Data(contentsOf: vaultFileURL),
           (try? decryptBlob(existingBlob)) != nil {
            try existingBlob.write(to: backupFileURL, options: [.atomic, .completeFileProtection])
            rotatedBackup = true
        }
        try blob.write(to: vaultFileURL, options: [.atomic, .completeFileProtection])
        if !rotatedBackup && !fm.fileExists(atPath: backupFileURL.path) {
            try blob.write(to: backupFileURL, options: [.atomic, .completeFileProtection])
        }
        var noBackup = URLResourceValues()
        noBackup.isExcludedFromBackup = true
        var vf = vaultFileURL
        try? vf.setResourceValues(noBackup)
        if fm.fileExists(atPath: backupFileURL.path) {
            var bf = backupFileURL
            try? bf.setResourceValues(noBackup)
        }
    }

    public func changePassphrase(oldPassphrase: String, newPassphrase: String) throws {
        lock.lock()
        defer { lock.unlock() }
        guard newPassphrase.count >= 6 else {
            throw VaultError.invalidKeyFile("Passphrase must be at least 6 characters.")
        }
        _ = try unlock(passphrase: oldPassphrase)
        guard let key = masterKeyData else { throw VaultError.locked }
        try writePassphraseKey(masterKey: key, passphrase: newPassphrase)
    }

    public func decryptBlob(_ blob: Data) throws -> [String: Any] {
        guard let key = masterKeyData, key.count == 32 else { throw VaultError.locked }
        let headerLen = Self.magic.count + 12 + 16
        guard blob.count >= headerLen, blob.prefix(Self.magic.count) == Self.magic else {
            throw VaultError.invalidVaultHeader
        }
        let pos = Self.magic.count
        let nonceData = blob[pos..<(pos + 12)]
        let tagData = blob[(pos + 12)..<(pos + 28)]
        let ciphertext = blob[(pos + 28)...]

        let nonce = try AES.GCM.Nonce(data: nonceData)
        let box = try AES.GCM.SealedBox(nonce: nonce, ciphertext: ciphertext, tag: tagData)
        let compressed = try AES.GCM.open(box, using: SymmetricKey(data: key))
        let rawJSON = try ZlibCodec.decompress(compressed, maxBytes: Self.maxPayloadBytes)

        guard let obj = try JSONSerialization.jsonObject(with: rawJSON, options: []) as? [String: Any] else {
            throw VaultError.corruptedPayload
        }
        return obj
    }

    private func writePassphraseKey(masterKey: Data, passphrase: String) throws {
        var salt = Data(count: 32)
        let sStatus = salt.withUnsafeMutableBytes { buf -> OSStatus in
            guard let ptr = buf.baseAddress else { return errSecParam }
            return SecRandomCopyBytes(kSecRandomDefault, 32, ptr)
        }
        guard sStatus == errSecSuccess else {
            throw VaultError.corruptedPayload
        }

        let kek = try Scrypt.deriveKey(
            password: Data(passphrase.utf8),
            salt: salt,
            n: Self.defaultScryptN,
            r: Self.defaultScryptR,
            p: Self.defaultScryptP,
            dkLen: 32
        )
        let nonce = AES.GCM.Nonce()
        let sealed = try AES.GCM.seal(masterKey, using: SymmetricKey(data: kek), nonce: nonce)

        let meta = VaultKeyMetadata(
            version: 1,
            mode: "passphrase",
            salt_b64: salt.base64EncodedString(),
            scrypt_n: Self.defaultScryptN,
            scrypt_r: Self.defaultScryptR,
            scrypt_p: Self.defaultScryptP,
            nonce_b64: Data(nonce).base64EncodedString(),
            tag_b64: sealed.tag.base64EncodedString(),
            wrapped_b64: sealed.ciphertext.base64EncodedString()
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let out = try encoder.encode(meta)
        try out.write(to: keyFileURL, options: [.atomic, .completeFileProtection])
        var keyNoBackup = URLResourceValues()
        keyNoBackup.isExcludedFromBackup = true
        var kf = keyFileURL
        try? kf.setResourceValues(keyNoBackup)
    }

    public static func defaultPayload() -> [String: Any] {
        return [
            "version": 1,
            "episodes": [Any](),
            "wanderings": [Any](),
            "life_notes": [Any](),
            "journals": [String: Any](),
            "chats": [String: Any](),
            "conversations": [Any](),
            "training_dialogues": [Any](),
            "knowledge_nodes": [Any](),
            "knowledge_edges": [Any](),
            "verified_principles": [Any](),
            "weakness_memory": [Any](),
            "world_model": [String: Any](),
            "pc_settings": [
                "allow_bg_study": true,
            ],
            "sealed_identity": [
                "sealed": false,
                "identity_md": "",
                "voice_examples": [Any](),
                "voice_examples_raw": "",
                "sha256": "",
                "sealed_at": "",
                "immutable": true,
            ],
            "state": [
                "mood": "calm",
                "feeling_note": "running locally on iPhone.",
                "total_chats": 0,
                "life_loop": [
                    "enabled": true,
                    "interval_sec": 300,
                    "unanswered_pings": 0,
                    "last_action": "idle",
                ],
            ],
        ]
    }
}
