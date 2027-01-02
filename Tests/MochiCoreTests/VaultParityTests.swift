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

    func testDesktopVaultSchemaRoundTripParity() throws {
        var payload = MochiVault.defaultPayload()

        // 1. Conversations Desktop metadata round-trip.
        let step = ChatWorkStep(
            kind: "tool",
            label: "Run check",
            detail: "ok",
            tool: "files",
            verb: "read",
            target: "main.py",
            output: "print(1)",
            passed: true,
            banner: "OK",
            reasons: ["syntax"]
        )
        let msg = ChatMessage(
            id: "m_desk_1",
            role: "assistant",
            text: "Checked.",
            workSteps: [step],
            turnID: "t_42",
            imageDataURL: "data:image/png;base64,AA==",
            workDurationS: 1.5,
            workSummary: "1 file read",
            outputFiles: ["out.txt"]
        )
        let conv = ConversationThread(id: "conv_desk_1", title: "Parity", messages: [msg])
        MemoryStore.upsertConversation(conv, into: &payload)
        let loadedConvs = MemoryStore.listConversations(from: payload)
        XCTAssertEqual(loadedConvs.count, 1)
        let loadedMsg = try XCTUnwrap(loadedConvs[0].messages.first)
        XCTAssertEqual(loadedMsg.turnID, "t_42")
        XCTAssertEqual(loadedMsg.imageDataURL, "data:image/png;base64,AA==")
        XCTAssertEqual(loadedMsg.workDurationS, 1.5)
        XCTAssertEqual(loadedMsg.workSummary, "1 file read")
        XCTAssertEqual(loadedMsg.outputFiles, ["out.txt"])
        let loadedStep = try XCTUnwrap(loadedMsg.workSteps.first)
        XCTAssertEqual(loadedStep.tool, "files")
        XCTAssertEqual(loadedStep.verb, "read")
        XCTAssertEqual(loadedStep.target, "main.py")
        XCTAssertEqual(loadedStep.output, "print(1)")
        XCTAssertEqual(loadedStep.passed, true)
        XCTAssertEqual(loadedStep.banner, "OK")
        XCTAssertEqual(loadedStep.reasons, ["syntax"])

        // 2. Journals write canonical plain String while reading legacy dict format.
        _ = MemoryStore.manageDiary(action: "write", date: "2026-12-20", entry: "Plain diary line.", into: &payload)
        var rawJournals = try XCTUnwrap(payload["journals"] as? [String: Any])
        XCTAssertEqual(rawJournals["2026-12-20"] as? String, "Plain diary line.")
        rawJournals["2026-12-19"] = ["date": "2026-12-19", "text": "Legacy dict diary."]
        payload["journals"] = rawJournals
        XCTAssertTrue(MemoryStore.manageDiary(action: "read", date: "2026-12-19", into: &payload).contains("Legacy dict diary."))

        // 3. Mixed life_notes [Any] across list, edit, append, search, and recentSummary.
        payload["life_notes"] = [
            "Plain string titanium bolt",
            ["day": "2026-12-18", "text": "Canonical note nebula telescope", "ts": "2026-12-18T10:00:00"],
            ["note": "Legacy note sourdough starter", "ts": "2026-12-17T10:00:00"],
        ] as [Any]
        MemoryStore.appendNote("Fresh note geothermal turbine", into: &payload)
        let listed = MemoryStore.manageMemory(action: "list", kind: "notes", into: &payload)
        XCTAssertTrue(listed.contains("titanium bolt"))
        XCTAssertTrue(listed.contains("nebula telescope"))
        XCTAssertTrue(listed.contains("sourdough starter"))
        XCTAssertTrue(listed.contains("geothermal turbine"))
        if let rawNotes = payload["life_notes"] as? [Any], let last = rawNotes.last as? [String: Any] {
            XCTAssertNotNil(last["day"] as? String)
            XCTAssertEqual(last["text"] as? String, "Fresh note geothermal turbine")
            XCTAssertNotNil(last["ts"] as? String)
        } else {
            XCTFail("Expected appended note to be canonical dict")
        }
        let editMsg = MemoryStore.manageMemory(action: "edit", kind: "note", query: "sourdough starter", text: "Updated sourdough levain", into: &payload)
        XCTAssertTrue(editMsg.contains("Updated note"))
        let searchHits = MemoryStore.searchMemories(query: "geothermal turbine", in: payload)
        XCTAssertFalse(searchHits.isEmpty)
        let summaryHits = MemoryStore.recentSummary(from: payload, limit: 6)
        XCTAssertTrue(summaryHits.contains(where: { $0.source == "note" }))

        // 4. conatus_state_v1 Desktop round-trip (7 numeric meta fields + {emb,w}) & legacy fallback.
        let desktopJSON: [String: Any] = [
            "schema_version": 1,
            "max_active": 8,
            "seq": 3,
            "rem_cycle_idx": 1,
            "last_update_ts": "2026-12-20T00:00:00",
            "last_attended_id": "d_1",
            "desires": [[
                "desire_id": "d_1",
                "origin": "epistemic_gap",
                "status": "active",
                "anchor_emb": [1.0, 0.0],
                "wanting": 0.7,
                "liking": 0.3,
                "zeigarnik_tension": 0.5,
            ]],
            "taste_likes": [["emb": [1.0, 0.0], "w": 0.8]],
            "taste_aversions": [["emb": [0.0, 1.0], "w": 0.4]],
            "v_taste": [0.6, 0.8],
            "meta": [
                "d_1": [
                    "err_prev": 0.65,
                    "err_fast": 0.55,
                    "err_slow": 0.75,
                    "lp_ema": 0.25,
                    "boredom": 0.1,
                    "refractory": 0.2,
                    "streak": 4.0,
                ]
            ],
        ]
        payload[LivingMind.conatusVaultKey] = desktopJSON
        let engine = ConativeDesireEngine.load(from: payload)
        XCTAssertEqual(engine.state.lastAttendedID, "d_1")
        XCTAssertEqual(engine.state.vTaste, [0.6, 0.8])
        XCTAssertEqual(engine.state.desires.count, 1)
        XCTAssertEqual(engine.state.desires[0].errPrev, 0.65, accuracy: 1e-6)
        XCTAssertEqual(engine.state.desires[0].errFast, 0.55, accuracy: 1e-6)
        XCTAssertEqual(engine.state.desires[0].errSlow, 0.75, accuracy: 1e-6)
        XCTAssertEqual(engine.state.desires[0].lpEMA, 0.25, accuracy: 1e-6)
        XCTAssertEqual(engine.state.desires[0].boredom, 0.1, accuracy: 1e-6)
        XCTAssertEqual(engine.state.desires[0].refractory, 0.2, accuracy: 1e-6)
        XCTAssertEqual(engine.state.desires[0].streak, 4)
        let saved = ConativeDesireEngine.save(engine.state, into: &payload)
        XCTAssertTrue(saved.saved)
        let outObj = try XCTUnwrap(payload[LivingMind.conatusVaultKey] as? [String: Any])
        XCTAssertNil(outObj["last_attended_id"])
        XCTAssertEqual(outObj["schema_version"] as? Int, 1)
        let outDesires = try XCTUnwrap(outObj["desires"] as? [[String: Any]])
        let outDesire0 = try XCTUnwrap(outDesires.first)
        XCTAssertEqual(outDesire0["anchor_dim"] as? Int, 2)
        for metaOnlyKey in ["boredom", "refractory", "streak", "err_prev", "err_fast", "err_slow", "lp_ema"] {
            XCTAssertNil(outDesire0[metaOnlyKey], "DesireTrace must not duplicate meta key '\(metaOnlyKey)' outside meta[]")
        }
        let likes = try XCTUnwrap(outObj["taste_likes"] as? [[String: Any]])
        XCTAssertNotNil(likes.first?["emb"])
        XCTAssertNotNil(likes.first?["w"])
        let outMeta = try XCTUnwrap((outObj["meta"] as? [String: Any])?["d_1"] as? [String: Any])
        XCTAssertEqual(outMeta["streak"] as? Double, 4.0)

        let legacyObj: [String: Any] = [
            "desires": [Any](),
            "taste": [
                "likes": [["embedding": [0.0, 1.0], "weight": 0.9]],
                "aversions": [Any](),
            ],
        ]
        let legacyData = try JSONSerialization.data(withJSONObject: legacyObj)
        let legacyDecoded = try JSONDecoder().decode(ConativeDesireState.self, from: legacyData)
        XCTAssertEqual(legacyDecoded.taste.likes.count, 1)
        XCTAssertEqual(legacyDecoded.taste.likes[0].weight, 0.9, accuracy: 1e-6)

        // 4b. Explicit empty desktop taste arrays must NOT resurrect stale legacy taste field.
        let emptyDesktopTasteObj: [String: Any] = [
            "desires": [Any](),
            "taste_likes": [Any](),
            "taste_aversions": [Any](),
            "taste": [
                "likes": [["embedding": [0.5, 0.5], "weight": 0.75]],
                "aversions": [Any](),
            ],
        ]
        let emptyDesktopTasteData = try JSONSerialization.data(withJSONObject: emptyDesktopTasteObj)
        let emptyDesktopTasteDecoded = try JSONDecoder().decode(ConativeDesireState.self, from: emptyDesktopTasteData)
        XCTAssertEqual(emptyDesktopTasteDecoded.taste.likes.count, 0)
        XCTAssertEqual(emptyDesktopTasteDecoded.taste.aversions.count, 0)

        // 4e. Negative/unrounded work_duration_s clamps to non-negative rounded 2 decimals.
        var durPayload = MochiVault.defaultPayload()
        let durConv = ConversationThread(
            id: "conv_dur_clamp",
            title: "Dur Clamp",
            messages: [
                ChatMessage(id: "m_neg", role: "assistant", text: "neg", workDurationS: -3.4),
                ChatMessage(id: "m_rnd", role: "assistant", text: "rnd", workDurationS: 1.236),
            ]
        )
        MemoryStore.upsertConversation(durConv, into: &durPayload)
        let durLoaded = MemoryStore.listConversations(from: durPayload)
        XCTAssertEqual(durLoaded[0].messages[0].workDurationS, 0.0)
        XCTAssertEqual(durLoaded[0].messages[1].workDurationS ?? -1.0, 1.24, accuracy: 1e-6)

        // 4c. Single corrupt meta overlay entry must preserve sibling overlay.
        let corruptMetaObj: [String: Any] = [
            "desires": [
                ["desire_id": "d_bad", "origin": "epistemic_gap", "status": "active", "anchor_emb": [1.0, 0.0], "wanting": 0.5, "liking": 0.2, "zeigarnik_tension": 0.3],
                ["desire_id": "d_good", "origin": "epistemic_gap", "status": "active", "anchor_emb": [0.0, 1.0], "wanting": 0.6, "liking": 0.4, "zeigarnik_tension": 0.2],
            ],
            "meta": [
                "d_bad": ["err_prev": "not_a_number"],
                "d_good": ["err_prev": 0.42, "streak": 7.0],
            ],
        ]
        let corruptMetaData = try JSONSerialization.data(withJSONObject: corruptMetaObj)
        let corruptMetaDecoded = try JSONDecoder().decode(ConativeDesireState.self, from: corruptMetaData)
        XCTAssertEqual(corruptMetaDecoded.desires.count, 2)
        let goodDesire = try XCTUnwrap(corruptMetaDecoded.desires.first(where: { $0.desireID == "d_good" }))
        XCTAssertEqual(goodDesire.errPrev, 0.42, accuracy: 1e-6)
        XCTAssertEqual(goodDesire.streak, 7)

        // 4d. Boolean work_duration_s must decode as nil (never coerce true -> 1.0).
        var boolPayload = MochiVault.defaultPayload()
        boolPayload["conversations"] = [[
            "id": "conv_bool_dur",
            "title": "Bool Check",
            "created_at": "2026-12-20T00:00:00Z",
            "updated_at": "2026-12-20T00:00:00Z",
            "messages": [[
                "id": "m_bool",
                "role": "assistant",
                "text": "hello",
                "work_duration_s": true,
            ]],
        ]]
        let boolConvs = MemoryStore.listConversations(from: boolPayload)
        XCTAssertEqual(boolConvs.count, 1)
        XCTAssertNil(boolConvs[0].messages.first?.workDurationS)

        // 5. knowledge_nodes writes both ts and created_ts and stays searchable.
        _ = MemoryStore.learnFact(subject: "Antikythera", relation: "models", object: "epicyclic gears", into: &payload)
        let nodes = try XCTUnwrap(payload["knowledge_nodes"] as? [[String: Any]])
        let lastNode = try XCTUnwrap(nodes.last)
        XCTAssertNotNil(lastNode["ts"] as? String)
        XCTAssertNotNil(lastNode["created_ts"] as? String)
        XCTAssertFalse(MemoryStore.searchMemories(query: "Antikythera epicyclic", in: payload).isEmpty)
    }

    func testWave6ACT247UTCPersistenceAndEncryptedRoundTrip() throws {
        // 1. ACT247Controller persists UTC Unix epoch seconds in living_mind_state.act247 and preserves cooldown across restart.
        let t0EpochS = 1_798_848_000.0
        let t0H = t0EpochS / 3600.0
        var ctrl = ACT247Controller()
        let speak = ctrl.decideTick(
            tH: t0H, hourOfDay: 14.0, wanting: 0.9, tension: 0.8, lpEMA: 0.4, surprise: 0.6,
            ado: 0.2, tempC: 40.0, batteryPct: 82.0, userRepliedSinceLast: false, userActiveChat: false
        )
        XCTAssertEqual(speak.action, "INITIATE_SPEAK")
        let dmn = ctrl.decideTick(
            tH: t0H + 0.1, hourOfDay: 14.1, wanting: 0.6, tension: 0.2, lpEMA: 0.0, surprise: 0.1,
            ado: 0.2, tempC: 40.0, batteryPct: 82.0, userRepliedSinceLast: false, userActiveChat: false
        )
        XCTAssertEqual(dmn.action, "DMN_INNER_DRIFT")

        var payload = MochiVault.defaultPayload()
        ACT247Controller.save(ctrl, into: &payload)
        let lm = try XCTUnwrap(payload["living_mind_state"] as? [String: Any])
        let rawACT = try XCTUnwrap(lm[LivingMind.act247VaultKey] as? [String: Any])
        XCTAssertEqual(rawACT["schema_version"] as? Int, 1)
        XCTAssertEqual(rawACT["time_base"] as? String, "utc_epoch_s")
        XCTAssertEqual(rawACT["unanswered_streak"] as? Int, 1)
        XCTAssertEqual(rawACT["speak_init_events"] as? Int, 1)
        XCTAssertEqual(rawACT["dmn_drift_events"] as? Int, 1)
        let lastInitEpoch = try XCTUnwrap(rawACT["last_init_epoch_s"] as? Double)
        XCTAssertEqual(lastInitEpoch, t0EpochS, accuracy: 1e-3)

        // Full encrypted MCHV1 vault round-trip with pending_reflections, prov_tier, episodes, and act247.
        _ = MemoryStore.appendPendingReflection(
            tool: "self_state",
            action: "add",
            summary: "Deferred opinion change",
            arguments: ["field": "opinion", "value": "Test opinion"],
            provTier: "single_web",
            into: &payload
        )
        MemoryStore.appendNote("Web-sourced note check", provTier: "single_web", into: &payload)
        _ = MemoryStore.learnFact(subject: "Vesta", relation: "has", object: "Rheasilvia basin", provTier: "single_web", into: &payload)
        let conv = ConversationThread(id: "conv_w6", title: "Wave 6 Check", messages: [
            ChatMessage(role: "user", text: "Check asteroid crater depths"),
            ChatMessage(role: "assistant", text: "Rheasilvia spans most of Vesta's southern hemisphere."),
        ])
        XCTAssertTrue(MemoryStore.recordSessionEpisode(for: conv, reason: "lock", into: &payload))

        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("mochi_w6_vault_\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let vault = MochiVault(directoryURL: dir)
        _ = try vault.unlock(passphrase: "wave6secure")
        try vault.savePayload(payload)
        vault.lockVault()
        let reloaded = try vault.unlock(passphrase: "wave6secure")

        var restored = ACT247Controller.load(from: reloaded)
        XCTAssertEqual(restored.unansweredStreak, 1)
        XCTAssertEqual(restored.speakInitEvents, 1)
        XCTAssertEqual(restored.dmnDriftEvents, 1)
        XCTAssertEqual(restored.lastInitH, t0H, accuracy: 1e-6)

        // Immediate repeat tick 10 minutes after restart must honor persisted cooldown (not INITIATE_SPEAK).
        let afterRestart = restored.decideTick(
            tH: t0H + (10.0 / 60.0), hourOfDay: 14.2, wanting: 0.9, tension: 0.8, lpEMA: 0.4, surprise: 0.6,
            ado: 0.2, tempC: 40.0, batteryPct: 80.0, userRepliedSinceLast: false, userActiveChat: false
        )
        XCTAssertNotEqual(afterRestart.action, "INITIATE_SPEAK")

        XCTAssertEqual(MemoryStore.listPendingReflections(from: reloaded, status: "pending").count, 1)
        let eps = try XCTUnwrap(reloaded["episodes"] as? [[String: Any]])
        XCTAssertEqual(eps.count, 1)
        XCTAssertEqual(eps[0]["prov_tier"] as? String, "chat")
        let notes = try XCTUnwrap(reloaded["life_notes"] as? [[String: Any]])
        XCTAssertEqual(notes.last?["prov_tier"] as? String, "single_web")
        let facts = try XCTUnwrap(reloaded["knowledge_nodes"] as? [[String: Any]])
        XCTAssertEqual(facts.last?["prov_tier"] as? String, "single_web")

        // Corrupt/bool fields must fail closed without crashing or coercing true -> 1.
        let badRaw: [String: Any] = [
            "init_times_epoch_s": [-5.0, Double.nan, Double.infinity, true] as [Any],
            "last_init_epoch_s": true,
            "unanswered_streak": true,
            "speak_init_events": -4,
        ]
        let safeCtrl = ACT247Controller.fromDict(badRaw)
        XCTAssertTrue(safeCtrl.initTimesH.isEmpty)
        XCTAssertEqual(safeCtrl.lastInitH, -1e9)
        XCTAssertEqual(safeCtrl.unansweredStreak, 0)
        XCTAssertEqual(safeCtrl.speakInitEvents, 0)
    }
}
