import XCTest
@testable import MochiCore

final class VaultParityTests: XCTestCase {
    private func hex(_ data: Data) -> String {
        data.map { String(format: "%02x", $0) }.joined()
    }

    func testRFC7914Vectors() throws {
        // RFC 7914 Appendix B test vector 1: "", "", N=16, r=1, p=1
        let k1 = try Scrypt.deriveKey(
            password: Data("".utf8),
            salt: Data("".utf8),
            n: 16, r: 1, p: 1, dkLen: 64
        )
        XCTAssertEqual(
            hex(k1),
            "77d6576238657b203b19ca42c18a0497f16b4844e3074ae8dfdffa3fede21442fcd0069ded0948f8326a753a0fc81f17e8d3e0fb2e0d3628cf35e20c38d18906"
        )

        // RFC 7914 Appendix B test vector 2: "password", "NaCl", N=1024, r=8, p=16
        let k2 = try Scrypt.deriveKey(
            password: Data("password".utf8),
            salt: Data("NaCl".utf8),
            n: 1024, r: 8, p: 16, dkLen: 64
        )
        XCTAssertEqual(
            hex(k2),
            "fdbabe1c9d3472007856e7190d01e9fe7c6ad7cbc8237830e77376634b3731622eaf30d92e22a3886ff109279d9830dac727afb94a83ee6d8360cbdfa2cc0640"
        )
    }

    func testNativeVaultLifecycleAndWrongPassphrase() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("mochi_vault_test_\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let vault = MochiVault(directoryURL: dir)
        XCTAssertFalse(vault.hasExistingVaultFiles)

        var payload = try vault.unlock(passphrase: "hunter2secure")
        XCTAssertTrue(vault.isUnlocked)
        MemoryStore.appendNote("Loves solar-powered keyboards", into: &payload)
        try vault.savePayload(payload)

        vault.lockVault()
        XCTAssertFalse(vault.isUnlocked)

        XCTAssertThrowsError(try vault.unlock(passphrase: "wrongpass")) { err in
            guard case VaultError.wrongPassphrase = err else {
                return XCTFail("Expected wrongPassphrase, got \(err)")
            }
        }

        let reloaded = try vault.unlock(passphrase: "hunter2secure")
        let hits = MemoryStore.searchMemories(query: "solar keyboards", in: reloaded)
        XCTAssertEqual(hits.count, 1)
        XCTAssertTrue(hits[0].text.contains("solar-powered keyboards"))

        let sigBefore = vault.currentDiskSignature()
        XCTAssertNotNil(sigBefore)

        var external = reloaded
        MemoryStore.appendNote("Synced externally over USB from PC", into: &external)
        try vault.savePayload(external)
        let sigAfter = vault.currentDiskSignature()
        XCTAssertNotNil(sigAfter)
        XCTAssertNotEqual(sigBefore, sigAfter)
    }

    func testPythonCrossLanguageFixtureIfPresent() throws {
        guard let fixturePath = ProcessInfo.processInfo.environment["MOCHI_VAULT_TEST_DIR"],
              let pw = ProcessInfo.processInfo.environment["MOCHI_VAULT_TEST_PW"],
              !fixturePath.isEmpty else {
            return
        }
        let dir = URL(fileURLWithPath: fixturePath)
        let vault = MochiVault(directoryURL: dir)
        var payload = try vault.unlock(passphrase: pw)
        XCTAssertEqual(MemoryStore.sealedIdentityText(from: payload), "You are Mochi, living locally with offline knowledge.")

        let convs = MemoryStore.listConversations(from: payload)
        XCTAssertEqual(convs.count, 1)
        var conv = convs[0]
        XCTAssertEqual(conv.id, "conv_pc_01")
        conv.messages.append(ChatMessage(role: "user", text: "synced from iphone"))
        MemoryStore.upsertConversation(conv, into: &payload)
        try vault.savePayload(payload)
    }

    func testScryptMemoryCapAndVaultVersionGuards() throws {
        // 512 MiB (N=262144, r=16) exceeds Scrypt.maxMemoryBytes (128 MiB) and must be rejected.
        XCTAssertThrowsError(
            try Scrypt.deriveKey(
                password: Data("pw".utf8),
                salt: Data("0123456789abcdef".utf8),
                n: 262_144, r: 16, p: 1, dkLen: 32
            )
        ) { err in
            guard case ScryptError.invalidParameters = err else {
                return XCTFail("Expected ScryptError.invalidParameters, got \(err)")
            }
        }

        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("mochi_vault_guard_\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let baseFields: [String: Any] = [
            "mode": "passphrase",
            "salt_b64": Data(repeating: 1, count: 16).base64EncodedString(),
            "nonce_b64": Data(repeating: 2, count: 12).base64EncodedString(),
            "tag_b64": Data(repeating: 3, count: 16).base64EncodedString(),
            "wrapped_b64": Data(repeating: 4, count: 32).base64EncodedString(),
            "scrypt_r": 8,
            "scrypt_p": 1,
        ]

        // Unsupported version 2 must fail closed.
        var badVer = baseFields
        badVer["version"] = 2
        badVer["scrypt_n"] = 1024
        try JSONSerialization.data(withJSONObject: badVer).write(to: dir.appendingPathComponent("mochi.key"))
        XCTAssertThrowsError(try MochiVault(directoryURL: dir).unlock(passphrase: "hunter2secure")) { err in
            guard case VaultError.invalidKeyFile = err else {
                return XCTFail("Expected VaultError.invalidKeyFile for version 2, got \(err)")
            }
        }

        // Weak scrypt_n = 16 must fail closed on vault unlock (while RFC 7914 vector still passes in Scrypt directly).
        var weakN = baseFields
        weakN["version"] = 1
        weakN["scrypt_n"] = 16
        try JSONSerialization.data(withJSONObject: weakN).write(to: dir.appendingPathComponent("mochi.key"))
        XCTAssertThrowsError(try MochiVault(directoryURL: dir).unlock(passphrase: "hunter2secure")) { err in
            guard case VaultError.invalidKeyFile = err else {
                return XCTFail("Expected VaultError.invalidKeyFile for weak scrypt_n=16, got \(err)")
            }
        }
    }
}
