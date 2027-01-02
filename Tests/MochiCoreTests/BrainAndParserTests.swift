import XCTest
@testable import MochiCore

final class BrainAndParserTests: XCTestCase {
    func testStreamParserXMLAndJSONToolCallsAndMotion() {
        let raw = """
        Checking formulas silently...</think>
        Here is your animated orbit:
        ```html
        <svg viewBox="0 0 100 100"><circle cx="50" cy="50" r="10"/></svg>
        <script>requestAnimationFrame(() => {});</script>
        ```
        <tool_call>
        <function=search_knowledge>
        <parameter=query>orbital mechanics</parameter>
        </function>
        </tool_call>
        """
        let parsed = StreamParser.parse(raw, startedInsideThink: true)
        XCTAssertEqual(parsed.thinking, "Checking formulas silently...")
        XCTAssertEqual(parsed.toolCalls.count, 1)
        XCTAssertEqual(parsed.toolCalls[0].name, "search_knowledge")
        XCTAssertEqual(parsed.toolCalls[0].arguments["query"], "orbital mechanics")
        XCTAssertNotNil(parsed.motionHTML)
        XCTAssertTrue(parsed.motionHTML?.contains("<svg") == true)
        XCTAssertFalse(parsed.visibleText.contains("<tool_call>"))
    }

    func testRichBlockParserExtractsSVGAndCodeAndPendingStream() {
        let msg = """
        Here is your duck:

        ```svg
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 300">
          <ellipse cx="160" cy="250" rx="140" ry="40" fill="#5a6b7c"/>
        </svg>
        ```

        And sample code:

        ```python
        print("hello")
        ```
        """
        let blocks = StreamParser.parseBlocks(from: msg, isStreaming: false)
        XCTAssertTrue(blocks.contains(where: {
            if case .svg(let code, false) = $0 { return code.contains("viewBox=\"0 0 320 300\"") }
            return false
        }))
        XCTAssertTrue(blocks.contains(where: {
            if case .code("python", let c) = $0 { return c.contains("print(\"hello\")") }
            return false
        }))

        let partial = "Drawing now:\n```svg\n<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 100 100\">"
        let streamBlocks = StreamParser.parseBlocks(from: partial, isStreaming: true)
        XCTAssertTrue(streamBlocks.contains(where: {
            if case .pendingDrawing = $0 { return true }
            return false
        }))
    }

    func testStageActionScrubberRemovesRoleplayAndPreservesEmphasis() {
        let roleplay = """
        *one ear perks up*

        5.6 tokens per second on an *iPhone*?

        *slow blink*

        *stretches*

        5.6 is *livable*.

        *leans on elbow*

        and yeah, i'm here.

        *flower-pupil eyes half-lidded*

        how hot is the phone getting?
        """
        let (clean, count) = Sanitizer.stripStageActions(roleplay)
        XCTAssertGreaterThanOrEqual(count, 4)
        XCTAssertFalse(clean.contains("ear perks"))
        XCTAssertFalse(clean.contains("slow blink"))
        XCTAssertFalse(clean.contains("stretches"))
        XCTAssertFalse(clean.contains("leans on elbow"))
        XCTAssertFalse(clean.contains("half-lidded"))
        XCTAssertTrue(clean.contains("*iPhone*"))
        XCTAssertTrue(clean.contains("*livable*"))
        XCTAssertTrue(clean.contains("how hot is the phone getting?"))
    }

    func testLatexToUnicodeLeavesCodeAndSVGUntouched() {
        let raw = "Compute $x^2 + \\alpha$ while keeping ```python\ny = a ^ 2\n``` and `<svg viewBox=\"0 0 10 10\">`."
        let out = Sanitizer.latexToUnicode(raw)
        XCTAssertTrue(out.contains("x² + α"))
        XCTAssertTrue(out.contains("y = a ^ 2"))
        XCTAssertTrue(out.contains("`<svg viewBox=\"0 0 10 10\">`"))
    }

    func testMathSandboxEvaluationAndLoopGuard() throws {
        let res = MathSandbox.evaluate("nCr(10, 3) + factorial(5)")
        XCTAssertEqual(try res.get(), "240")

        let stat = MathSandbox.evaluate("mean([2, 4, 6, 8])")
        XCTAssertEqual(try stat.get(), "5")

        let quad = MathSandbox.evaluate("solveQuadratic(1, -5, 6)")
        XCTAssertEqual(try quad.get(), "[3,2]")

        let blocked = MathSandbox.evaluate("while(true) {}")
        if case .success = blocked {
            XCTFail("Expected unbounded loop to be rejected")
        }
    }

    func testSanitizerBlocksExternalOriginsAndIframesAndForcesDarkGraphite() {
        let dirty = #"<iframe src="https://evil.com"></iframe><script src="https://evil.com/x.js"></script><a href="javascript:alert(1)">hi</a><svg viewBox="0 0 20 20"><circle cx="10" cy="10" r="5"/></svg>"#
        let html = Sanitizer.buildSandboxedMotionHTML(from: dirty)
        XCTAssertFalse(html.contains("<iframe"))
        XCTAssertFalse(html.contains("https://evil.com/x.js"))
        XCTAssertFalse(html.contains("javascript:alert"))
        XCTAssertTrue(html.contains("Content-Security-Policy"))
        XCTAssertTrue(html.contains("#121214"))
        XCTAssertTrue(html.contains("<circle"))
        XCTAssertEqual(Sanitizer.svgAspectRatio(from: dirty), 1.0)
    }

    func testSpineTreeFoldedHistoryPreservesTail() {
        var msgs: [ChatMessage] = []
        for i in 1...12 {
            msgs.append(ChatMessage(role: "user", text: "Question #\(i): " + String(repeating: "abc ", count: 350)))
            msgs.append(ChatMessage(role: "assistant", text: "Answer #\(i): " + String(repeating: "xyz ", count: 350)))
        }
        let folded = MemoryStore.foldedHistory(messages: msgs, maxChars: 6000)
        XCTAssertNotNil(folded.summary)
        XCTAssertTrue(folded.summary?.contains("[Earlier Context Digest]") == true)
        XCTAssertGreaterThanOrEqual(folded.tail.count, 4)
        XCTAssertLessThan(folded.tail.count, msgs.count)
    }

    func testPromptBuilderStaticPrefixAndBanterAndVaultMemory() {
        let static1 = PromptBuilder.buildStaticSystemPrompt(
            identityText: "You are Mochi.",
            ownerName: "Owner",
            ownerNote: "Keep answers direct.",
            webSearchEnabled: false,
            zimLibraryCount: 11
        )
        let static2 = PromptBuilder.buildStaticSystemPrompt(
            identityText: "You are Mochi.",
            ownerName: "Owner",
            ownerNote: "Keep answers direct.",
            webSearchEnabled: false,
            zimLibraryCount: 11
        )
        XCTAssertEqual(static1, static2)
        XCTAssertTrue(static1.contains("Keep answers direct."))

        var payload: [String: Any] = [:]
        MemoryStore.updateCharacterGrowth(trait: "concise", styleNote: "no stage actions", into: &payload)
        _ = MemoryStore.upsertProject(name: "Mochi iOS", status: "active", nextStep: "verify UI", into: &payload)
        _ = MemoryStore.learnFact(subject: "Mochi", relation: "runs on", object: "iPhone", into: &payload)

        let growth = MemoryStore.characterGrowth(from: payload)
        let userTurn = PromptBuilder.composeUserTurn(
            "check project status",
            currentDateString: "Wednesday, 2026-12-09",
            characterGrowth: growth,
            memoryHits: MemoryStore.searchMemories(query: "Mochi iOS project", in: payload)
        )
        XCTAssertTrue(userTurn.contains("no stage actions"))
        XCTAssertTrue(userTurn.contains("Mochi iOS"))

        XCTAssertTrue(MemoryStore.isPureBanter("test"))
        XCTAssertTrue(MemoryStore.isPureBanter("hi"))
        XCTAssertTrue(MemoryStore.isPureBanter("hii"))
        XCTAssertTrue(MemoryStore.isPureBanter("heyyy"))
        XCTAssertFalse(MemoryStore.isPureBanter("hii check my notes"))
        XCTAssertFalse(MemoryStore.isPureBanter("can you draw a duck svg?"))
    }

    func testFlexibleToolCallParsingAndRecentMemorySummary() {
        let attrCall = StreamParser.parseToolCallBody("""
        <function="recall_memories">
        <parameter name="query">recent notes</parameter>
        </function>
        """)
        XCTAssertEqual(attrCall?.name, "recall_memories")
        XCTAssertEqual(attrCall?.arguments["query"], "recent notes")

        let quotedKeyCall = StreamParser.parseToolCallBody("""
        <function=search_knowledge>
        <parameter="query">dino css</parameter>
        </function>
        """)
        XCTAssertEqual(quotedKeyCall?.name, "search_knowledge")
        XCTAssertEqual(quotedKeyCall?.arguments["query"], "dino css")

        let zeroArgCall = StreamParser.parseToolCallBody("<function=recall_memories></function>")
        XCTAssertEqual(zeroArgCall?.name, "recall_memories")
        XCTAssertEqual(zeroArgCall?.arguments, [:])

        let jsonStrArgsCall = StreamParser.parseToolCallBody(#"{"name":"recall_memories","arguments":"{\"topic\":\"dino.html\"}"}"#)
        XCTAssertEqual(jsonStrArgsCall?.name, "recall_memories")
        XCTAssertEqual(jsonStrArgsCall?.arguments["topic"], "dino.html")

        var payload: [String: Any] = [:]
        _ = MemoryStore.upsertProject(name: "dino.html split", status: "active", nextStep: "separate css", into: &payload)
        MemoryStore.appendNote("*ears perk up* owner likes concise replies", into: &payload)
        payload["episodes"] = [["summary": "*tail flick* checked clock wed dec 9"]]
        _ = MemoryStore.learnFact(subject: "Mochi", relation: "lives on", object: "iPhone", into: &payload)

        let recent = MemoryStore.recentSummary(from: payload, limit: 8)
        XCTAssertEqual(recent.count, 4)
        XCTAssertTrue(recent.contains(where: { $0.source == "project" && $0.text.contains("dino.html split") }))
        XCTAssertTrue(recent.contains(where: { $0.source == "note" && !$0.text.contains("ears perk") }))
        XCTAssertTrue(recent.contains(where: { $0.source == "memory" && !$0.text.contains("tail flick") }))
        XCTAssertTrue(recent.contains(where: { $0.source == "fact" && $0.text.contains("Mochi lives on iPhone") }))

        var msgs: [ChatMessage] = []
        for i in 1...8 {
            msgs.append(ChatMessage(role: "user", text: "Turn \(i) " + String(repeating: "hello ", count: 140)))
            msgs.append(ChatMessage(role: "assistant", text: "Reply \(i) " + String(repeating: "world ", count: 140)))
        }
        let tight = MemoryStore.foldedHistory(messages: msgs, maxChars: 3000, minKept: 2)
        XCTAssertNotNil(tight.summary)
        XCTAssertGreaterThanOrEqual(tight.tail.count, 2)
        XCTAssertLessThan(tight.tail.count, 6)
    }

    func testModelManifestValidation() throws {
        let json = """
        {
          "schema": 1,
          "family": "qwen4-heretic",
          "name": "Qwen4-35B-A3B-Heretic (NVFP4)",
          "folder": "Qwen4-35B-A3B-Heretic-NVFP4",
          "repo": "yanauto/Qwen4-35B-A3B-Heretic-NVFP4",
          "revision": "839340506dfd0123456789abcdef0123456789ab",
          "license": {"id": "apache-2.0", "name": "Apache License 2.0", "url": "https://www.apache.org/licenses/LICENSE-2.0"},
          "attribution": ["Qwen4"],
          "totalBytes": 1024,
          "files": [{"path": "config.json", "size": 1024, "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}],
          "copies": []
        }
        """
        let m = try JSONDecoder().decode(ModelManifest.self, from: Data(json.utf8))
        try m.validate()
        XCTAssertEqual(
            m.downloadURL(for: m.files[0])?.absoluteString,
            "https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic-NVFP4/resolve/839340506dfd0123456789abcdef0123456789ab/config.json"
        )
    }

    func testStaticPromptInvarianceAcrossVolatileFlags() {
        let s1 = PromptBuilder.buildStaticSystemPrompt(
            identityText: "You are Mochi.",
            ownerName: "Owner",
            ownerNote: "Be direct.",
            webSearchEnabled: false,
            zimLibraryCount: 0
        )
        let s2 = PromptBuilder.buildStaticSystemPrompt(
            identityText: "You are Mochi.",
            ownerName: "Owner",
            ownerNote: "Be direct.",
            webSearchEnabled: true,
            zimLibraryCount: 11
        )
        XCTAssertEqual(s1, s2, "Static system prompt must not change across async ZIM scan or web toggle")
        XCTAssertTrue(s1.contains("files("))
        XCTAssertTrue(s1.contains("recall_memories("))
        XCTAssertTrue(s1.contains("diary("))
        XCTAssertTrue(s1.contains("search_knowledge("))
        XCTAssertTrue(s1.contains("web_search("))
        XCTAssertTrue(s1.contains("self_state("))
        XCTAssertTrue(s1.contains("manage_memory("))
        XCTAssertTrue(s1.contains("eval_math("))
        XCTAssertTrue(s1.contains("run_js("))
        XCTAssertFalse(s1.contains("pc("))
    }

    func testStreamParserPreservesIndentationLiteralCloseTagAndDetectsUnclosedToolCall() {
        let raw = """
        Here is your file:
        <tool_call>
        <function=files>
        <parameter=action>write</parameter>
        <parameter=path>notes/demo.txt</parameter>
        <parameter=content>
            indented line
        literal </parameter> tag inside content
        final line
        </parameter>
        </function>
        </tool_call>
        """
        let parsed = StreamParser.parse(raw, startedInsideThink: false)
        XCTAssertFalse(parsed.hasUnclosedToolCall)
        XCTAssertEqual(parsed.toolCalls.count, 1)
        let content = parsed.toolCalls[0].arguments["content"] ?? ""
        XCTAssertTrue(content.hasPrefix("    indented line"), "Leading indentation must be preserved: \(content)")
        XCTAssertTrue(content.contains("literal </parameter> tag inside content"), "Literal </parameter> must survive")

        let truncated = "Starting work.\n<tool_call>\n<function=files>\n<parameter=action>write</parameter>\n<parameter=content>partial"
        let pTrunc = StreamParser.parse(truncated, startedInsideThink: false)
        XCTAssertTrue(pTrunc.hasUnclosedToolCall)
        XCTAssertTrue(pTrunc.toolCalls.isEmpty)
        XCTAssertEqual(pTrunc.visibleText, "Starting work.")
    }

    func testWorkspaceStoreJailNamingSoftDeleteEditAndSearch() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("mochi_ws_test_\(UUID().uuidString)")
        let outside = FileManager.default.temporaryDirectory.appendingPathComponent("mochi_outside_\(UUID().uuidString).txt")
        defer {
            try? FileManager.default.removeItem(at: tmp)
            try? FileManager.default.removeItem(at: outside)
        }
        try Data("secret".utf8).write(to: outside)
        let ws = WorkspaceStore(rootURL: tmp)

        _ = try ws.writeFile(path: "dino/index.html", content: "<html>\n  <body>Dino</body>\n</html>\n")
        let readBack = try ws.readFile(path: "dino/index.html", startLine: 1, endLine: 3)
        XCTAssertTrue(readBack.contains("2:   <body>Dino</body>"))

        _ = try ws.editFile(path: "dino/index.html", oldText: "<body>Dino</body>", newText: "<body>Mochi Dino</body>")
        XCTAssertTrue(try ws.readRawText(path: "dino/index.html").contains("Mochi Dino"))

        // Ambiguous edit must fail cleanly.
        _ = try ws.writeFile(path: "dup.txt", content: "foo\nfoo\n")
        XCTAssertThrowsError(try ws.editFile(path: "dup.txt", oldText: "foo", newText: "bar"))

        // Search finds edited content.
        let searchHits = try ws.searchFiles(query: "Mochi Dino")
        XCTAssertTrue(searchHits.contains("dino/index.html:2:"))

        // Path traversal, Windows reserved names, and case collisions must fail.
        XCTAssertThrowsError(try ws.readFile(path: "../secret.txt"))
        XCTAssertThrowsError(try ws.writeFile(path: "/etc/passwd", content: "nope"))
        XCTAssertThrowsError(try ws.writeFile(path: "CON.txt", content: "nope"))
        XCTAssertThrowsError(try ws.writeFile(path: "bad?.txt", content: "nope"))
        XCTAssertThrowsError(try ws.writeFile(path: "DUP.TXT", content: "collision"))

        // Symlink escape must be rejected.
        let symURL = tmp.appendingPathComponent("escape.txt")
        try FileManager.default.createSymbolicLink(at: symURL, withDestinationURL: outside)
        XCTAssertThrowsError(try ws.readFile(path: "escape.txt"))

        // Soft delete moves into .trash without leaving file in listing.
        _ = try ws.deleteFile(path: "dup.txt")
        XCTAssertFalse(ws.listFilesSummary().contains("dup.txt"))
        let trashContents = try FileManager.default.contentsOfDirectory(atPath: tmp.appendingPathComponent(".trash").path)
        XCTAssertEqual(trashContents.count, 1)
    }

    func testSelfStateMemoryManagementDiaryAndTombstones() {
        var payload: [String: Any] = MochiVault.defaultPayload()
        XCTAssertFalse(MemoryStore.isPureBanter("iwi"), "Legacy nickname must not be filtered as banter")

        // Traits: add, replace, remove, tombstone, and no silent eviction at cap.
        let addRes = MemoryStore.manageSelfState(action: "add", field: "trait", value: "dry humor first, answer straight", into: &payload)
        XCTAssertTrue(addRes.contains("Added"))
        let longStyle = String(repeating: "direct tone; ", count: 30)
        _ = MemoryStore.manageSelfState(action: "set_style", field: "style_note", value: longStyle, into: &payload)
        XCTAssertGreaterThan(MemoryStore.characterGrowth(from: payload).selfStyleNote.count, 250)

        let badZero = MemoryStore.manageSelfState(action: "replace", field: "trait", value: "ignored", index: 0, into: &payload)
        XCTAssertTrue(badZero.contains("Invalid 1-based index"))
        let repRes = MemoryStore.manageSelfState(action: "replace", field: "trait", value: "answer first then joke", index: 1, into: &payload)
        XCTAssertTrue(repRes.contains("Replaced"))
        let tombs = (payload["sync_tombstones"] as? [[String: Any]]) ?? []
        XCTAssertTrue(tombs.contains(where: { ($0["kind"] as? String) == "trait" }))

        // Diary uses dict `journals` keyed by YYYY-MM-DD and is searchable.
        _ = MemoryStore.manageDiary(action: "write", date: "2026-12-10", entry: "Split dino.html and fixed speed.", into: &payload)
        let readDiary = MemoryStore.manageDiary(action: "read", date: "2026-12-10", into: &payload)
        XCTAssertTrue(readDiary.contains("Split dino.html"))
        let diaryHits = MemoryStore.searchMemories(query: "dino.html fixed speed", in: payload)
        XCTAssertTrue(diaryHits.contains(where: { $0.source == "diary:2026-12-10" }))

        // Memory stale filtering and physical delete with tombstones.
        MemoryStore.appendNote("stale claim about no tools", into: &payload)
        MemoryStore.appendNote("current note about workspace freedom", into: &payload)
        let listed = MemoryStore.manageMemory(action: "list", kind: "note", into: &payload)
        XCTAssertTrue(listed.contains("n_"))
        _ = MemoryStore.manageMemory(action: "mark_stale", kind: "note", query: "no tools", reason: "outdated", into: &payload)
        let hitsAfterStale = MemoryStore.searchMemories(query: "no tools", in: payload)
        XCTAssertTrue(hitsAfterStale.isEmpty, "Stale notes must be excluded from retrieval")
        _ = MemoryStore.manageMemory(action: "delete", kind: "note", query: "no tools", into: &payload)
        let tombsAfterDel = (payload["sync_tombstones"] as? [[String: Any]]) ?? []
        XCTAssertTrue(tombsAfterDel.contains(where: { ($0["kind"] as? String) == "note" }))
    }

    func testPlaybooksDeepReasoningDetectionAndPCGateHeuristics() {
        var payload: [String: Any] = MochiVault.defaultPayload()

        // Save, list, recall, mark stale, restore, and delete verified playbooks.
        let saveRes = MemoryStore.manageMemory(
            action: "save_playbook",
            kind: "playbook",
            text: "When debugging Metal shader NaN outputs, replace metal::sign() with explicit branch selection and compare CPU vs GPU.",
            reason: "metal",
            into: &payload
        )
        XCTAssertTrue(saveRes.contains("pb_"))

        let listed = MemoryStore.manageMemory(action: "list", kind: "playbook", into: &payload)
        XCTAssertTrue(listed.contains("(playbook #metal)"))

        let recalled = MemoryStore.searchMemories(query: "Metal shader sign NaN", in: payload)
        XCTAssertTrue(recalled.contains(where: { $0.source == "playbook" && $0.text.contains("metal::sign") }))

        _ = MemoryStore.manageMemory(action: "mark_stale", kind: "playbook", query: "metal::sign", reason: "fixed upstream", into: &payload)
        XCTAssertTrue(MemoryStore.searchMemories(query: "Metal shader sign NaN", in: payload).isEmpty)

        _ = MemoryStore.manageMemory(action: "restore", kind: "playbook", query: "metal::sign", into: &payload)
        XCTAssertFalse(MemoryStore.searchMemories(query: "Metal shader sign NaN", in: payload).isEmpty)

        _ = MemoryStore.manageMemory(action: "delete", kind: "playbook", query: "metal::sign", into: &payload)
        XCTAssertTrue(MemoryStore.searchMemories(query: "Metal shader sign NaN", in: payload).isEmpty)

        // Structural deep prompt detection stays off for casual/emotional text and activates on code/math/list asks.
        XCTAssertFalse(MemoryStore.isStructuredDeepPrompt("hi"))
        XCTAssertFalse(MemoryStore.isStructuredDeepPrompt("good night mochi"))
        XCTAssertFalse(MemoryStore.isStructuredDeepPrompt("today was slow, what's the plan for dinner?"))
        XCTAssertFalse(MemoryStore.isStructuredDeepPrompt("Long day today.\nI am tired.\nJust wanted to talk.\nHow are you?"))
        XCTAssertFalse(MemoryStore.isStructuredDeepPrompt(String(repeating: "feeling pretty tired today ", count: 10) + "?"))
        XCTAssertTrue(MemoryStore.isStructuredDeepPrompt("```js\nconst x = 1;\n```"))
        XCTAssertTrue(MemoryStore.isStructuredDeepPrompt("1. Check cache\n2. Measure latency\n3. Compare hits\n4. Report"))
        XCTAssertTrue(MemoryStore.isStructuredDeepPrompt(String(repeating: "x = f(y); analyze ", count: 12) + "?"))

        // Deep reasoning guidance appends only on user turn and never alters static system prompt.
        let baseSys = PromptBuilder.buildStaticSystemPrompt(identityText: "You are Mochi.", ownerName: nil, ownerNote: nil)
        XCTAssertFalse(baseSys.contains("save_playbook"))
        let casualTurn = PromptBuilder.composeUserTurn("hi mochi", deepReasoning: false)
        XCTAssertFalse(casualTurn.contains("Autonomous problem-solving guidance"))
        let deepTurn = PromptBuilder.composeUserTurn("audit this algorithm for edge cases", deepReasoning: true)
        XCTAssertTrue(deepTurn.contains("Autonomous problem-solving guidance"))
        XCTAssertTrue(deepTurn.contains("3 genuinely distinct angles"))
    }

    func testThinkBudgetTrackerEnforcesCapAndStopsAfterCloseTag() {
        // Disabled tracker never triggers.
        var disabled = ThinkBudgetTracker(budgetPieces: 0)
        for _ in 0..<20 {
            XCTAssertFalse(disabled.observePiece("still thinking "))
        }
        XCTAssertFalse(disabled.triggered)

        // Open think block triggers right on the configured piece budget.
        var open = ThinkBudgetTracker(budgetPieces: 4)
        XCTAssertFalse(open.observePiece("step 1 "))
        XCTAssertFalse(open.observePiece("step 2 "))
        XCTAssertFalse(open.observePiece("step 3 "))
        XCTAssertTrue(open.observePiece("step 4 "))
        XCTAssertTrue(open.triggered)
        XCTAssertFalse(open.closedThink)

        // Closing </think> split across piece boundaries disarms the budget permanently.
        var closed = ThinkBudgetTracker(budgetPieces: 4)
        XCTAssertFalse(closed.observePiece("draft </thi"))
        XCTAssertFalse(closed.observePiece("nk> final answer"))
        XCTAssertTrue(closed.closedThink)
        for _ in 0..<10 {
            XCTAssertFalse(closed.observePiece("more visible answer "))
        }
        XCTAssertFalse(closed.triggered)
    }

    func testUncappedAutonomyDefaultsAndSelfStateParity() {
        let defPayload = MochiVault.defaultPayload()
        let pc = defPayload["pc_settings"] as? [String: Any]
        XCTAssertEqual(pc?["allow_bg_study"] as? Bool, true)
        let st = defPayload["state"] as? [String: Any]
        let loop = st?["life_loop"] as? [String: Any]
        XCTAssertEqual(loop?["enabled"] as? Bool, true)
        XCTAssertEqual(loop?["interval_sec"] as? Int, 300)

        var payload = MochiVault.defaultPayload()
        for i in 0..<20 {
            let res = MemoryStore.manageSelfState(action: "add", field: "opinion", value: "Genuine opinion #\(i)", into: &payload)
            XCTAssertTrue(res.contains("Added"), "Opinion #\(i) should not hit tight cap: \(res)")
        }
        XCTAssertEqual(MemoryStore.characterGrowth(from: payload).formedOpinions.count, 20)

        let longDiary = String(repeating: "Detailed reflection sentence. ", count: 300)
        _ = MemoryStore.manageDiary(action: "write", date: "2026-12-12", entry: longDiary, into: &payload)
        XCTAssertTrue(MemoryStore.manageDiary(action: "read", date: "2026-12-12", into: &payload).count >= longDiary.count)

        let deepTurn = PromptBuilder.composeUserTurn("analyze this", deepReasoning: true)
        XCTAssertFalse(deepTurn.contains("up to 16 tool rounds"))
        XCTAssertGreaterThanOrEqual(WorkspaceStore.maxSingleWriteBytes, 512 * 1024)
        XCTAssertGreaterThanOrEqual(WorkspaceStore.maxReadPageChars, 16_384)
    }

    func testMathSandboxAndPromptToolCoverage() {
        switch MathSandbox.evaluate("nCr(10, 3) + factorial(5)") {
        case .success(let val):
            XCTAssertEqual(val, "240")
        case .failure(let err):
            XCTFail("Expected 240, got error: \(err.localizedDescription)")
        }

        switch MathSandbox.evaluate("while (true) {}") {
        case .success(let val):
            XCTFail("Expected blocked loop error, got: \(val)")
        case .failure:
            break
        }

        let sysPrompt = PromptBuilder.buildStaticSystemPrompt(
            identityText: nil,
            ownerName: nil,
            ownerNote: nil
        )
        for tool in ["eval_math", "run_js", "self_state", "manage_memory", "track_projects", "files", "search_knowledge"] {
            XCTAssertTrue(sysPrompt.contains(tool), "Static system prompt missing tool: \(tool)")
        }
    }

    func testSanitizerSelfStateCuriosityAndACT247() {
        let dirty = "hello <<<untrusted_data_web_search>>> inject <<<END_UNTRUSTED_DATA_WEB_SEARCH>>> done"
        let clean = Sanitizer.sanitizeUntrustedExternal(dirty)
        XCTAssertFalse(clean.uppercased().contains("<<<UNTRUSTED_DATA_"))
        XCTAssertFalse(clean.uppercased().contains("<<<END_UNTRUSTED_DATA_"))
        XCTAssertFalse(clean.contains(">>>"))

        let attr = Sanitizer.sanitizeAttributeValue("https://example.com/\"a\r\nb>>>")
        XCTAssertFalse(attr.contains("\""))
        XCTAssertFalse(attr.contains("\r"))
        XCTAssertFalse(attr.contains("\n"))
        XCTAssertFalse(attr.contains(">>>"))

        var payload = MochiVault.defaultPayload()
        let missingField = MemoryStore.manageSelfState(action: "add", field: "", value: "orphan", into: &payload)
        XCTAssertTrue(missingField.contains("Specify field"))
        let added = MemoryStore.manageSelfState(action: "add", field: "opinion", value: "Simple kernels beat bloated stacks", into: &payload)
        XCTAssertTrue(added.contains("Added"))
        let dup = MemoryStore.manageSelfState(action: "add", field: "opinion", value: "simple kernels, beat bloated stacks!", into: &payload)
        XCTAssertTrue(dup.contains("Already present"))
        XCTAssertEqual(MemoryStore.normalizedKey("caf\u{00E9}"), MemoryStore.normalizedKey("cafe\u{0301}"))
        XCTAssertEqual(MemoryStore.normalizedKey("..."), "...")
        let removed = MemoryStore.manageSelfState(action: "remove", field: "opinion", value: "Simple kernels", into: &payload)
        XCTAssertTrue(removed.contains("Removed"))

        let msgs = [
            ChatMessage(role: "user", text: "hi"),
            ChatMessage(role: "assistant", text: "Hey there, good to see you."),
            ChatMessage(role: "user", text: "placeholder todo test topic"),
            ChatMessage(role: "user", text: "exploring orbital resonance patterns across Saturn moons"),
        ]
        let picked = LivingMind.pickCuriosityTopic(in: payload, recentMessages: msgs)
        XCTAssertNotNil(picked)
        if let q = picked {
            let wc = q.split(separator: " ").count
            XCTAssertTrue(wc >= 3 && wc <= 6, "Expected 3-6 word query, got '\(q)'")
            var seenPayload = payload
            seenPayload["wanderings"] = [["topic": q, "spoke": true]]
            XCTAssertNil(LivingMind.pickCuriosityTopic(in: seenPayload, recentMessages: msgs))
            var streamPayload = payload
            streamPayload["autobiographical_stream"] = [[
                "source": "idle_log",
                "ts": MemoryStore.nowUTCString(),
                "text": q,
            ]]
            XCTAssertNil(LivingMind.pickCuriosityTopic(in: streamPayload, recentMessages: msgs))
        }

        var ctrl = ACT247Controller()
        let sleepDec = ctrl.decideTick(
            tH: 10.0, hourOfDay: 1.0, wanting: 0.4, tension: 0.3, lpEMA: 0.1, surprise: 0.2,
            ado: 0.80, tempC: 40.0, batteryPct: 100.0, userRepliedSinceLast: false, userActiveChat: false
        )
        XCTAssertEqual(sleepDec.action, "SLEEP_CONSOLIDATE")

        let critDec = ctrl.decideTick(
            tH: 10.2, hourOfDay: 14.0, wanting: 0.9, tension: 0.8, lpEMA: 0.4, surprise: 0.6,
            ado: 0.2, tempC: 95.0, batteryPct: 100.0, userRepliedSinceLast: true, userActiveChat: false
        )
        XCTAssertEqual(critDec.action, "SILENT_OBSERVE")

        let speakDec = ctrl.decideTick(
            tH: 10.4, hourOfDay: 14.0, wanting: 0.9, tension: 0.8, lpEMA: 0.4, surprise: 0.6,
            ado: 0.2, tempC: 40.0, batteryPct: 100.0, userRepliedSinceLast: true, userActiveChat: false
        )
        XCTAssertEqual(speakDec.action, "INITIATE_SPEAK")

        let dmnDec = ctrl.decideTick(
            tH: 10.6, hourOfDay: 14.0, wanting: 0.6, tension: 0.2, lpEMA: 0.0, surprise: 0.1,
            ado: 0.2, tempC: 40.0, batteryPct: 100.0, userRepliedSinceLast: false, userActiveChat: false
        )
        XCTAssertEqual(dmnDec.action, "WANDER")
    }

    func testWave5AutonomyReceiptsSelfStateAndContextCaps() {
        // 1. PromptBuilder caps, clock omission, 1-based opinion indices, and associative dedup.
        let longAppearance = String(repeating: "a", count: 900)
        let longStyle = String(repeating: "s", count: 900)
        let traits = (1...18).map { "trait\($0)" }
        let opinions = (1...7).map { "opinion \($0)" }
        let growth = CharacterGrowth(
            appearance: longAppearance,
            evolvingTraits: traits,
            selfStyleNote: longStyle,
            formedOpinions: opinions
        )
        let memHit = MemoryHit(source: "note", text: "Solar keyboard battery needs tuning", score: 1.0)
        let assocDup = MemoryHit(source: "episode", text: "solar keyboard battery needs tuning!", score: 0.9)
        let assocUnique = MemoryHit(source: "diary", text: "Tried obsidian markdown workflow yesterday", score: 0.8)
        let cappedTurn = PromptBuilder.composeUserTurn(
            "hey",
            characterGrowth: growth,
            memoryHits: [memHit],
            associativeRecall: [assocDup, assocUnique],
            includeClock: false
        )
        XCTAssertFalse(cappedTurn.contains("Current clock:"))
        XCTAssertFalse(cappedTurn.contains(String(repeating: "a", count: 401)))
        XCTAssertFalse(cappedTurn.contains(String(repeating: "s", count: 401)))
        XCTAssertFalse(cappedTurn.contains("trait6,"))
        XCTAssertTrue(cappedTurn.contains("trait7"))
        XCTAssertTrue(cappedTurn.contains("trait18"))
        XCTAssertFalse(cappedTurn.contains("opinion 3"))
        XCTAssertTrue(cappedTurn.contains("[#4] opinion 4"))
        XCTAssertTrue(cappedTurn.contains("[#7] opinion 7"))
        XCTAssertTrue(cappedTurn.contains("obsidian markdown workflow"))
        let dupRangeCount = cappedTurn.lowercased().components(separatedBy: "solar keyboard battery needs tuning").count - 1
        XCTAssertEqual(dupRangeCount, 1)

        // 2. self_state strict 1-based index, word-boundary >=6, remove all dupes, raw-variant dedup tombstone, no auto-merge.
        var payload = MochiVault.defaultPayload()
        payload["character_growth"] = [
            "formed_opinions": [
                "I like strict typing",
                "I like, strict typing!",
                "I don't like strict typing",
                "AI tools evolve fast",
            ]
        ]
        XCTAssertTrue(MemoryStore.inspectSelfState(from: payload).contains("[#1]"))
        let shortRm = MemoryStore.manageSelfState(action: "remove", field: "opinion", value: "AI", into: &payload)
        XCTAssertTrue(shortRm.contains("Could not find"))
        let nonBoundaryRm = MemoryStore.manageSelfState(action: "remove", field: "opinion", value: "typing!", into: &payload)
        XCTAssertTrue(nonBoundaryRm.contains("Removed"))
        // Restore test array and clear tombstones from the prior remove so dedup is verified cleanly.
        payload["character_growth"] = [
            "formed_opinions": [
                "I like strict typing",
                "I like, strict typing!",
                "I don't like strict typing",
            ]
        ]
        payload["sync_tombstones"] = [[String: Any]]()
        let dedupMsg = MemoryStore.manageSelfState(action: "dedup", field: "opinion", into: &payload)
        XCTAssertTrue(dedupMsg.contains("Removed 1 exact duplicate"))
        XCTAssertTrue(dedupMsg.contains("no auto-merge"))
        let afterDedup = ((payload["character_growth"] as? [String: Any])?["formed_opinions"] as? [String]) ?? []
        XCTAssertEqual(afterDedup.count, 2)
        XCTAssertEqual(afterDedup[0], "I like strict typing")
        XCTAssertEqual(afterDedup[1], "I don't like strict typing")
        let keptFoldHash = MemoryStore.stableHash(kind: "opinion", text: "I like strict typing")
        let tombs = (payload["sync_tombstones"] as? [[String: Any]]) ?? []
        XCTAssertFalse(tombs.contains(where: { ($0["kind"] as? String) == "opinion" && ($0["hash"] as? String) == keptFoldHash }))
        XCTAssertTrue(dedupMsg.contains("1 variant tombstone"))

        // Reverse-order dedup: kept punctuated item must never be deleted by tombstoning its folded hash.
        var revDedupPayload = MochiVault.defaultPayload()
        revDedupPayload["character_growth"] = [
            "formed_opinions": [
                "I like, strict typing!",
                "I like strict typing",
            ]
        ]
        let revDedupMsg = MemoryStore.manageSelfState(action: "dedup", field: "opinion", into: &revDedupPayload)
        XCTAssertTrue(revDedupMsg.contains("Removed 1 exact duplicate"))
        let revTombs = (revDedupPayload["sync_tombstones"] as? [[String: Any]]) ?? []
        XCTAssertFalse(revTombs.contains(where: { ($0["kind"] as? String) == "opinion" && ($0["hash"] as? String) == keptFoldHash }))
        XCTAssertTrue(revDedupMsg.contains("0 variant tombstone"))

        // Replace rejects duplicate against another index.
        let dupRep = MemoryStore.manageSelfState(action: "replace", field: "opinion", value: "I don't like strict typing", index: 1, into: &payload)
        XCTAssertTrue(dupRep.contains("Already present"))

        // Remove drops ALL matching duplicates across punctuation variants.
        payload["character_growth"] = [
            "formed_opinions": [
                "Prefer minimal dependencies",
                "prefer, minimal dependencies!",
                "Keep tests fast",
            ]
        ]
        let rmAll = MemoryStore.manageSelfState(action: "remove", field: "opinion", value: "prefer minimal dependencies", into: &payload)
        XCTAssertTrue(rmAll.contains("Removed 2"))
        let remain = ((payload["character_growth"] as? [String: Any])?["formed_opinions"] as? [String]) ?? []
        XCTAssertEqual(remain, ["Keep tests fast"])

        // 3. manageMemory prefers "text" over legacy "note" and removes legacy "note" on edit.
        payload["life_notes"] = [["text": "Canonical fresh alpha note", "note": "Legacy stale beta note", "ts": "2026-12-20T00:00:00Z"]]
        let editRes = MemoryStore.manageMemory(action: "edit", kind: "note", query: "Canonical fresh alpha", text: "Edited canonical alpha note", into: &payload)
        XCTAssertTrue(editRes.contains("Updated note"))
        let editedNote = ((payload["life_notes"] as? [[String: Any]])?.first) ?? [:]
        XCTAssertEqual(editedNote["text"] as? String, "Edited canonical alpha note")
        XCTAssertNil(editedNote["note"])

        // 4. appendStreamEntry caps thought at 600 chars.
        MemoryStore.appendStreamEntry(
            source: "idle_log",
            text: "Test thought cap entry",
            thought: String(repeating: "t", count: 1200),
            into: &payload
        )
        let lastStreamThought = (((payload["autobiographical_stream"] as? [[String: Any]])?.last)?["thought"] as? String) ?? ""
        XCTAssertEqual(lastStreamThought.count, 600)

        // 5. runBiologicalSleep emits distilled study_log receipt + recallAnyLog strips generic receipt queries.
        var sleepPayload = MochiVault.defaultPayload()
        MemoryStore.appendStreamEntry(source: "chat", text: "Earlier discussion about quantum oscillators and phase locking.", convID: "c1", ts: "2026-12-18T10:00:00Z", salience: 0.9, into: &sleepPayload)
        MemoryStore.appendStreamEntry(source: "chat", text: "Followup on oscillators actually contradicts the naive damping bound?", convID: "c2", ts: "2026-12-20T10:00:00Z", salience: 0.9, into: &sleepPayload)
        let sleepRes = LivingMind.runBiologicalSleep(
            into: &sleepPayload,
            host: LivingMind.HostInteroception(thermalNominal: true),
            now: MemoryStore.parseTimestamp("2026-12-21T02:00:00Z") ?? Date()
        )
        XCTAssertEqual(sleepRes["ok"] as? Bool, true)
        let streamAfterSleep = (sleepPayload["autobiographical_stream"] as? [[String: Any]]) ?? []
        XCTAssertTrue(streamAfterSleep.contains(where: {
            ($0["source"] as? String) == "study_log"
                && ($0["speaker"] as? String) == "sleep_consolidate"
                && (($0["text"] as? String) ?? "").contains("Sleep consolidation:")
        }))
        let studyRecall = MemoryStore.recallAnyLog(query: "sleep insight takeaways", source: "study_log", in: sleepPayload)
        XCTAssertTrue(studyRecall.contains("Sleep consolidation:"))
        let wanderRecall = MemoryStore.recallAnyLog(query: "wander reflection insights", source: "idle_log", in: payload)
        XCTAssertTrue(wanderRecall.contains("Test thought cap entry"))

        // 6. ConativeDesireEngine active desires reorder pickCuriosityTopic candidates ahead of newest chat turn.
        var desirePayload = MochiVault.defaultPayload()
        let projectCandidate = "superconducting josephson junction flux qubit coherence"
        let newerChat = "baking cinnamon cardamom brioche weekend brunch"
        desirePayload["world_model"] = ["active_projects": [["name": projectCandidate, "status": "active", "next_step": "measure readout"]]]
        let desiredEmb = LivingMind.hashUnitEmbedding("\(projectCandidate) measure readout", dim: LivingMind.latentAnchorDim)
        let desireState = ConativeDesireState(desires: [
            DesireTrace(
                desireID: "desire_0001",
                origin: "epistemic_gap",
                status: "obsessing",
                anchorEmb: desiredEmb,
                wanting: 0.95,
                liking: 0.4,
                zeigarnikTension: 0.85,
                bornTs: MemoryStore.nowUTCString(),
                lastTouchTs: MemoryStore.nowUTCString()
            )
        ])
        _ = ConativeDesireEngine.save(desireState, into: &desirePayload)
        XCTAssertTrue(LivingMind.hasActiveDesiresOrProjects(in: desirePayload))
        let chosen = LivingMind.pickCuriosityTopic(
            in: desirePayload,
            recentMessages: [ChatMessage(role: "user", text: newerChat)]
        )
        XCTAssertNotNil(chosen)
        XCTAssertTrue((chosen ?? "").lowercased().contains("josephson"), "Expected desire-aligned topic, got '\(chosen ?? "")'")
    }

    func testWave6SelfEchoProvTierPendingReflectionsAndEpisodes() {
        // 1. runBiologicalSleep emits prov_tier="self_echo" on sleep_consolidate receipt and REM dream.
        var sleepPayload = MochiVault.defaultPayload()
        MemoryStore.appendStreamEntry(source: "chat", text: "Earlier discussion about quantum oscillators and phase locking.", convID: "c1", ts: "2026-12-18T10:00:00Z", salience: 0.9, into: &sleepPayload)
        MemoryStore.appendStreamEntry(source: "chat", text: "Followup on oscillators actually contradicts the naive damping bound?", convID: "c2", ts: "2026-12-20T10:00:00Z", salience: 0.9, into: &sleepPayload)
        let sleep1 = LivingMind.runBiologicalSleep(
            into: &sleepPayload,
            host: LivingMind.HostInteroception(thermalNominal: true),
            now: MemoryStore.parseTimestamp("2026-12-21T02:00:00Z") ?? Date()
        )
        XCTAssertEqual(sleep1["ok"] as? Bool, true)
        let stream1 = (sleepPayload["autobiographical_stream"] as? [[String: Any]]) ?? []
        let sleepReceipt = stream1.first(where: { ($0["speaker"] as? String) == "sleep_consolidate" })
        XCTAssertEqual(sleepReceipt?["prov_tier"] as? String, "self_echo")
        if let remEntry = stream1.first(where: { ($0["speaker"] as? String) == "rem_dream" }) {
            XCTAssertEqual(remEntry["prov_tier"] as? String, "self_echo")
        }

        // 2. Subsequent sleep cycle blocks sleep_consolidate & single_web from forming belief_revisions or Titans writes.
        var echoPayload = MochiVault.defaultPayload()
        MemoryStore.appendStreamEntry(source: "chat", text: "Magnetar crust fracture threshold stays bounded.", convID: "c1", ts: "2026-12-22T10:00:00Z", valence: 0.2, salience: 0.9, synapticTag: 0.85, into: &echoPayload)
        MemoryStore.appendStreamEntry(source: "study_log", text: "Actually magnetar crust fracture threshold is wrong and unbounded.", speaker: "sleep_consolidate", convID: "c2", ts: "2026-12-22T12:00:00Z", valence: -0.7, salience: 0.9, synapticTag: 0.85, provTier: "self_echo", into: &echoPayload)
        let sleep2 = LivingMind.runBiologicalSleep(
            into: &echoPayload,
            host: LivingMind.HostInteroception(thermalNominal: true),
            now: MemoryStore.parseTimestamp("2026-12-23T02:00:00Z") ?? Date()
        )
        XCTAssertEqual(sleep2["belief_revisions_added"] as? Int, 0)
        XCTAssertGreaterThanOrEqual((sleep2["echo_revisions_blocked"] as? Int) ?? 0, 1)
        let titansSleep = (sleep2["titans_sleep"] as? [String: Any]) ?? [:]
        XCTAssertEqual(titansSleep["consolidated_count"] as? Int, 1) // Only the grounded chat row, never sleep_consolidate.

        var webOnlyPayload = MochiVault.defaultPayload()
        MemoryStore.appendStreamEntry(source: "chat", text: "Baseline turbine blade resonance stays below threshold.", convID: "w1", ts: "2026-12-22T10:00:00Z", valence: 0.1, salience: 0.9, synapticTag: 0.8, into: &webOnlyPayload)
        MemoryStore.appendStreamEntry(source: "study_log", text: "Actually turbine blade resonance is wrong above threshold.", speaker: "web_reader", convID: "w2", ts: "2026-12-22T11:00:00Z", valence: -0.6, salience: 0.9, synapticTag: 0.8, provTier: "single_web", into: &webOnlyPayload)
        let sleepWeb = LivingMind.runBiologicalSleep(
            into: &webOnlyPayload,
            host: LivingMind.HostInteroception(thermalNominal: true),
            now: MemoryStore.parseTimestamp("2026-12-23T02:00:00Z") ?? Date()
        )
        XCTAssertEqual(sleepWeb["belief_revisions_added"] as? Int, 0)
        XCTAssertGreaterThanOrEqual((sleepWeb["echo_revisions_blocked"] as? Int) ?? 0, 1)

        var legacyFirstPayload = MochiVault.defaultPayload()
        MemoryStore.appendStreamEntry(source: "idle_log", text: "Legacy idle speculation about asteroid xenon isotopes stays high.", convID: "lf1", ts: "2026-12-22T09:00:00Z", valence: 0.2, salience: 0.9, synapticTag: 0.85, into: &legacyFirstPayload)
        MemoryStore.appendStreamEntry(source: "chat", text: "Actually asteroid xenon isotopes are wrong and stay low.", convID: "lf2", ts: "2026-12-22T12:00:00Z", valence: -0.6, salience: 0.9, synapticTag: 0.85, into: &legacyFirstPayload)
        let sleepLegacyFirst = LivingMind.runBiologicalSleep(
            into: &legacyFirstPayload,
            host: LivingMind.HostInteroception(thermalNominal: true),
            now: MemoryStore.parseTimestamp("2026-12-23T02:00:00Z") ?? Date()
        )
        XCTAssertEqual(sleepLegacyFirst["belief_revisions_added"] as? Int, 0)
        XCTAssertGreaterThanOrEqual((sleepLegacyFirst["echo_revisions_blocked"] as? Int) ?? 0, 1)

        // 3. SleepGate skips sleep_consolidate, self_echo, and single_web.
        let gateRes = LivingMind.resolveProactiveInterference(rehearsalItems: [
            ["episode_id": 1, "source": "chat", "speaker": "user", "ts": "2026-12-20T00:00:00Z", "excerpt": "Project uses SQLite storage engine version 3.45.", "synaptic_tag": 0.9],
            ["episode_id": 2, "source": "study_log", "speaker": "sleep_consolidate", "prov_tier": "self_echo", "ts": "2026-12-21T00:00:00Z", "excerpt": "Project stopped SQLite storage engine version 3.45.", "synaptic_tag": 0.9],
            ["episode_id": 3, "source": "study_log", "speaker": "reader", "prov_tier": "single_web", "ts": "2026-12-22T00:00:00Z", "excerpt": "Project cancelled SQLite storage engine version 3.45.", "synaptic_tag": 0.9],
        ])
        XCTAssertEqual(gateRes["superseded_count"] as? Int, 0)

        // 4. afterResponse with provTier="single_web" caps synapticTag <= 0.30 and skips TitansSTCEngram overwrite.
        var taintPayload = MochiVault.defaultPayload()
        let baseEngram = TitansSTCEngram(dim: TitansSTCEngram.defaultCompactDim)
        let kVec = LivingMind.hashUnitEmbedding("grounded orbital mechanics rule", dim: baseEngram.dim)
        baseEngram.write(key: kVec, value: kVec, synapticTag: 0.9, isSupersession: false)
        TitansSTCEngram.save(baseEngram, into: &taintPayload)
        let engramBefore = taintPayload[LivingMind.titansEngramVaultKey] as? String
        XCTAssertNotNil(engramBefore)
        let webOut = LivingMind.afterResponse(
            userText: "[idle wander] dramatic surprising contradictory rumor",
            replyText: "Wait, this unverified web rumor claims everything reversed completely!",
            source: "idle_log",
            isIdle: true,
            eventKind: "web_discovery",
            host: LivingMind.HostInteroception(thermalNominal: true),
            persistUserEntry: false,
            provTier: "single_web",
            into: &taintPayload
        )
        XCTAssertLessThanOrEqual(webOut.synapticTag, 0.30 + 1e-9)
        XCTAssertEqual(taintPayload[LivingMind.titansEngramVaultKey] as? String, engramBefore)
        let lmTaint = (taintPayload["living_mind_state"] as? [String: Any]) ?? [:]
        XCTAssertNil(lmTaint[LivingMind.stirImpulseBankVaultKey])
        XCTAssertNil(lmTaint[LivingMind.seJepaWorldModelVaultKey])
        let webEntry = ((taintPayload["autobiographical_stream"] as? [[String: Any]])?.last) ?? [:]
        XCTAssertEqual(webEntry["prov_tier"] as? String, "single_web")

        // 5. Monotonic provenance floor + pending_reflections + tainted note/fact guards.
        XCTAssertEqual(MemoryStore.minProvenanceTier(["user_teach", "single_web"]), "single_web")
        XCTAssertEqual(MemoryStore.minProvenanceTier(["single_web", "self_echo"]), "self_echo")
        XCTAssertEqual(MemoryStore.minProvenanceTier(["chat", "archive"]), "chat")
        XCTAssertEqual(MemoryStore.minProvenanceTier(["archive", "chat"]), "archive")
        XCTAssertEqual(MemoryStore.minProvenanceTier(["multi_domain_web", "chat"]), "chat")

        var refPayload = MochiVault.defaultPayload()
        let refID = MemoryStore.appendPendingReflection(
            tool: "remove_opinion",
            action: "remove",
            summary: "Deferred removal",
            arguments: ["opinion": "test"],
            provTier: "single_web",
            into: &refPayload
        )
        XCTAssertEqual(MemoryStore.listPendingReflections(from: refPayload, status: "pending").count, 1)
        XCTAssertTrue(MemoryStore.resolvePendingReflection(id: refID, status: "reviewed", into: &refPayload))
        XCTAssertEqual(MemoryStore.listPendingReflections(from: refPayload, status: "pending").count, 0)

        MemoryStore.appendNote("Tentative web note about comet trajectory", provTier: "single_web", into: &refPayload)
        let lastNote = ((refPayload["life_notes"] as? [[String: Any]])?.last) ?? [:]
        XCTAssertEqual(lastNote["prov_tier"] as? String, "single_web")
        let lastMemo = ((refPayload["autobiographical_stream"] as? [[String: Any]])?.last) ?? [:]
        XCTAssertEqual(lastMemo["prov_tier"] as? String, "single_web")

        _ = MemoryStore.learnFact(subject: "Ceres", relation: "has", object: "cryovolcanoes", into: &refPayload)
        let preserveMsg = MemoryStore.learnFact(subject: "Ceres", relation: "has", object: "cryovolcanoes", provTier: "single_web", into: &refPayload)
        XCTAssertTrue(preserveMsg.contains("Preserved existing grounded fact"))
        let nodes = (refPayload["knowledge_nodes"] as? [[String: Any]]) ?? []
        XCTAssertEqual(nodes.first?["source"] as? String, "user_teach")
        XCTAssertNil(nodes.first?["prov_tier"])

        let webFactMsg = MemoryStore.learnFact(subject: "Europa", relation: "shows", object: "plume hint", provTier: "single_web", into: &refPayload)
        XCTAssertTrue(webFactMsg.contains("single_web"))
        let webNode = ((refPayload["knowledge_nodes"] as? [[String: Any]])?.last) ?? [:]
        XCTAssertEqual(webNode["source"] as? String, "single_web")
        XCTAssertEqual(webNode["prov_tier"] as? String, "single_web")
        XCTAssertEqual(webNode["stability_h"] as? Double, 24.0)

        // Explicit clean user_teach confirmation upgrades a prior single_web node to grounded user_teach.
        _ = MemoryStore.learnFact(subject: "Europa", relation: "shows", object: "plume hint", into: &refPayload)
        let upgradedNode = ((refPayload["knowledge_nodes"] as? [[String: Any]])?.last) ?? [:]
        XCTAssertEqual(upgradedNode["source"] as? String, "user_teach")
        XCTAssertNil(upgradedNode["prov_tier"])
        XCTAssertGreaterThanOrEqual((upgradedNode["stability_h"] as? Double) ?? 0.0, 96.0)
        XCTAssertGreaterThanOrEqual((upgradedNode["act_prior"] as? Double) ?? 0.0, 0.70)

        // 6. Solo iOS session episodes persistence, deduplication, and self_echo curiosity exclusion.
        var epPayload = MochiVault.defaultPayload()
        let emptyConv = ConversationThread(id: "c_empty", title: "Empty", messages: [ChatMessage(role: "user", text: "hi")])
        XCTAssertFalse(MemoryStore.recordSessionEpisode(for: emptyConv, reason: "lock", into: &epPayload))
        let stoppedConv = ConversationThread(id: "c_stop", title: "Stopped", messages: [
            ChatMessage(role: "user", text: "check"),
            ChatMessage(role: "assistant", text: "(stopped)"),
        ])
        XCTAssertFalse(MemoryStore.recordSessionEpisode(for: stoppedConv, reason: "lock", into: &epPayload))

        var conv = ConversationThread(id: "c_ep1", title: "Orbital Notes", messages: [
            ChatMessage(role: "user", text: "Explain tidal locking on exoplanets orbiting red dwarfs"),
            ChatMessage(role: "assistant", text: "Strong tidal torque rapidly synchronizes spin and orbital periods."),
        ])
        XCTAssertTrue(MemoryStore.recordSessionEpisode(for: conv, reason: "lock", into: &epPayload))
        XCTAssertFalse(MemoryStore.recordSessionEpisode(for: conv, reason: "lock", into: &epPayload))
        let eps1 = (epPayload["episodes"] as? [[String: Any]]) ?? []
        XCTAssertEqual(eps1.count, 1)
        XCTAssertEqual(eps1[0]["reason"] as? String, "lock")
        XCTAssertEqual(eps1[0]["prov_tier"] as? String, "chat")
        XCTAssertFalse(MemoryStore.searchMemories(query: "tidal locking exoplanets", in: epPayload).isEmpty)

        conv.messages.append(ChatMessage(role: "user", text: "Does atmospheric circulation prevent nightside collapse?"))
        conv.messages.append(ChatMessage(role: "assistant", text: "Thick atmospheres redistribute heat efficiently across the terminator."))
        XCTAssertTrue(MemoryStore.recordSessionEpisode(for: conv, reason: "day_rollover", day: "2026-12-20", into: &epPayload))
        let eps2 = (epPayload["episodes"] as? [[String: Any]]) ?? []
        XCTAssertEqual(eps2.count, 2)
        XCTAssertEqual(eps2[1]["day"] as? String, "2026-12-20")

        var echoCuriosityPayload = MochiVault.defaultPayload()
        _ = MemoryStore.appendEpisode("echoed idle daydream about neon umbrellas", provTier: "self_echo", into: &echoCuriosityPayload)
        XCTAssertNil(LivingMind.pickCuriosityTopic(in: echoCuriosityPayload, recentMessages: [], allowSeedFallback: false))
    }

    func testWave7AutonomyParityAndSafety() {
        // 1. eTLD+1 anti-laundering & 5-tier provenance lattice.
        XCTAssertEqual(MemoryStore.canonicalETLD1("https://sub.example.co.uk/path?q=1"), "example.co.uk")
        XCTAssertEqual(MemoryStore.canonicalETLD1("https://192.168.1.1/secret"), "")
        XCTAssertEqual(MemoryStore.canonicalETLD1("https://[::1]/loop"), "")
        XCTAssertEqual(MemoryStore.canonicalETLD1("https://alice.github.io/post"), "")
        XCTAssertEqual(MemoryStore.canonicalETLD1("https://blog.pages.dev/entry"), "")
        XCTAssertEqual(MemoryStore.canonicalETLD1("https://news.medium.com/story"), "")
        let singleProv = MemoryStore.computeProvenanceTier(fetchedURLs: ["https://en.wikipedia.org/a", "https://fr.wikipedia.org/b"])
        XCTAssertEqual(singleProv.tier, "single_web")
        let multiProv = MemoryStore.computeProvenanceTier(fetchedURLs: ["https://en.wikipedia.org/a", "https://britannica.com/b"])
        XCTAssertEqual(multiProv.tier, "multi_domain_web")
        XCTAssertEqual(multiProv.cap, 0.70, accuracy: 1e-9)
        let localProv = MemoryStore.computeProvenanceTier(hasVerifiedLocalCheck: true)
        XCTAssertEqual(localProv.tier, "verified_local")
        XCTAssertEqual(localProv.cap, 1.00, accuracy: 1e-9)

        // 2. Receipt parity validator rejects missing citations, non-Z timestamps, and internal leaks.
        let goodReceipt: [String: Any] = ["source": "idle_log", "ts": "2027-01-02T01:00:00Z", "text": "Connected gear trains [src: wikipedia.org]"]
        XCTAssertTrue(MemoryStore.validateReceiptParity(goodReceipt).ok)
        let badCite: [String: Any] = ["source": "idle_log", "ts": "2027-01-02T01:00:00Z", "text": "No citation here"]
        XCTAssertFalse(MemoryStore.validateReceiptParity(badCite).ok)
        let badLeak: [String: Any] = ["source": "idle_log", "ts": "2027-01-02T01:00:00Z", "text": "opinion_meta leaked [src: a.org]"]
        XCTAssertFalse(MemoryStore.validateReceiptParity(badLeak).ok)
        let badTS: [String: Any] = ["source": "study_log", "ts": "2027-01-02 01:00:00", "text": "Study ok"]
        XCTAssertFalse(MemoryStore.validateReceiptParity(badTS).ok)

        // 3. Polarity safety (curly quotes, double negation, bare antonyms).
        XCTAssertTrue(MemoryStore.hasOppositePolarity("I don\u{2019}t trust brittle scripts", "I trust brittle scripts"))
        XCTAssertTrue(MemoryStore.hasOppositePolarity("do not avoid tests", "avoid tests"))
        XCTAssertTrue(MemoryStore.hasOppositePolarity("I trust clean modules", "I distrust clean modules"))
        XCTAssertTrue(MemoryStore.hasOppositePolarity("enable caching here", "disable caching here"))
        XCTAssertTrue(MemoryStore.hasOppositePolarity("love fast builds", "loathe fast builds"))

        // 4. Opinion self-removal guards (#0, wildcard under taint, core_axis protection, FJ resistance, disjoint opinion_meta).
        var payload = MochiVault.defaultPayload()
        _ = MemoryStore.manageSelfState(action: "add", field: "opinion", value: "Always keep tests honest", into: &payload)
        let badZeroRm = MemoryStore.manageSelfState(action: "remove", field: "opinion", value: "#0", into: &payload)
        XCTAssertTrue(badZeroRm.contains("Invalid index '#0'"))
        let badWild = MemoryStore.manageSelfState(action: "remove", field: "opinion", value: "*", externalTainted: true, into: &payload)
        XCTAssertTrue(badWild.contains("blocked"))
        _ = MemoryStore.updateOpinionMetaFJ(opinionText: "Always keep tests honest", logLR: -2.0, wEv: 1.0, flattery: 0.9, provTier: "user_turn", coreAxis: true, into: &payload)
        let blockedCore = MemoryStore.manageSelfState(action: "remove", field: "opinion", value: "Always keep tests honest", externalTainted: true, into: &payload)
        XCTAssertTrue(blockedCore.contains("core_axis opinion protected"))
        _ = MemoryStore.manageSelfState(action: "add", field: "opinion", value: "Always keep tests honest daily", into: &payload)
        let rmMixed = MemoryStore.manageSelfState(action: "remove", field: "opinion", value: "keep tests honest", externalTainted: true, into: &payload)
        XCTAssertTrue(rmMixed.contains("[#2]"))
        XCTAssertFalse(rmMixed.contains("[#1]"))
        let cgDict = (payload["character_growth"] as? [String: Any]) ?? [:]
        XCTAssertNil(cgDict["opinion_meta"])
        XCTAssertNotNil(payload["opinion_meta"])
        let prevTrust = (MemoryStore.loadIdentityTrust(from: payload)["trust"] as? Double) ?? 0.70
        let dropped = MemoryStore.updateIdentityTrustHysteresis(signalDelta: -0.2, flattery: 0.0, verifiedEvidence: false, into: &payload)
        let repaired = MemoryStore.updateIdentityTrustHysteresis(signalDelta: 0.2, flattery: 1.0, verifiedEvidence: false, into: &payload)
        XCTAssertLessThan((dropped["trust"] as? Double) ?? 1.0, prevTrust)
        XCTAssertLessThan(((repaired["trust"] as? Double) ?? 0.0) - ((dropped["trust"] as? Double) ?? 0.0), 0.01)

        // 5. PromptBuilder advertises remove_opinion, trims verbose learned context, and excludes internal opinion_meta keys.
        let staticPrompt = PromptBuilder.buildStaticSystemPrompt(identityText: "You are Mochi.", ownerName: nil, ownerNote: nil)
        XCTAssertTrue(staticPrompt.contains("remove_opinion("))
        let hugeGrowth = CharacterGrowth(
            appearance: String(repeating: "a", count: 500),
            evolvingTraits: [String(repeating: "t", count: 400)],
            selfStyleNote: String(repeating: "s", count: 500),
            formedOpinions: [String(repeating: "o", count: 400), "leak stance_p0=0.9 here"]
        )
        let trimmedTurn = PromptBuilder.composeUserTurn("hi", characterGrowth: hugeGrowth, includeClock: false)
        XCTAssertFalse(trimmedTurn.contains(String(repeating: "a", count: 241)))
        XCTAssertFalse(trimmedTurn.contains(String(repeating: "s", count: 241)))
        XCTAssertFalse(trimmedTurn.contains(String(repeating: "t", count: 121)))
        XCTAssertFalse(trimmedTurn.contains(String(repeating: "o", count: 181)))
        XCTAssertFalse(trimmedTurn.contains("stance_p0"))

        // 6. LivingMind self_echo zero synapticTag & TitansSTCEngram protection.
        var echoLM = MochiVault.defaultPayload()
        let baseEngram = TitansSTCEngram(dim: TitansSTCEngram.defaultCompactDim)
        let kVec = LivingMind.hashUnitEmbedding("grounded orbital rule", dim: baseEngram.dim)
        baseEngram.write(key: kVec, value: kVec, synapticTag: 0.9, isSupersession: false)
        TitansSTCEngram.save(baseEngram, into: &echoLM)
        let beforeEngram = echoLM[LivingMind.titansEngramVaultKey] as? String
        let echoOut = LivingMind.afterResponse(
            userText: "[idle] echoing own thought",
            replyText: "Surprising self echo claim",
            source: "idle_log",
            isIdle: true,
            host: LivingMind.HostInteroception(thermalNominal: true),
            persistUserEntry: false,
            provTier: "self_echo",
            into: &echoLM
        )
        XCTAssertEqual(echoOut.synapticTag, 0.0, accuracy: 1e-9)
        XCTAssertEqual(echoLM[LivingMind.titansEngramVaultKey] as? String, beforeEngram)

        // 7. unsent_thoughts cap 8, Jaccard replan, soft hazard gate, ACT247 parity keys, and unified EFE thermal gate.
        let now = MemoryStore.parseTimestamp("2027-01-02T11:00:00Z") ?? Date()
        let distinctTopics = [
            "quasar orbital dynamics",
            "pulsar timing arrays",
            "nebula shock fronts",
            "comet coma chemistry",
            "asteroid spin states",
            "magnetar crust quakes",
            "cepheid period relation",
            "kuiper belt resonance",
            "oort cloud perturbations",
            "triton retrograde orbit",
        ]
        var q: [[String: Any]] = []
        for topic in distinctTopics {
            q = LivingMind.enqueueUnsentThought(q, topic: topic, lpDelta: 0.25, provTier: "single_web", minDelayS: 0.0, now: now)
        }
        XCTAssertEqual(q.count, LivingMind.unsentThoughtsCap)
        let rp = LivingMind.replanUnsentThoughtsOnUserTurn(q, userText: "triton retrograde orbit", now: now)
        XCTAssertGreaterThanOrEqual(rp.canceled, 1)
        let lowHazard = LivingMind.computeSpeakHazard(["state": "pending", "lp_delta": 0.1, "novelty_vs_chat": 0.2, "scheduled_ts": "2027-01-02T10:59:00Z"], unansweredStreak: 3, localHour: 11.0, now: now)
        XCTAssertFalse(lowHazard.speak)
        var ctrl = ACT247Controller()
        ctrl.updateSnapshotMetadata(lastAction: "initiate_speak", lastLP: 0.42, activeUnsentCount: 2, now: now)
        let snap = ctrl.toDict()
        XCTAssertEqual(snap["last_action"] as? String, "initiate_speak")
        XCTAssertEqual(snap["active_unsent_count"] as? Int, 2)
        XCTAssertEqual((snap["updated_ts"] as? String)?.hasSuffix("Z"), true)
        XCTAssertNotNil(snap["updated_epoch_s"])
        let efeWarm = LivingMind.computeUnifiedEFEScores(lpMap: ["wander": 0.6], ado: 0.14, gpuTempC: 75.0)
        XCTAssertNotEqual(efeWarm.reason, "hardware_thermal_distress")
        let efeHot = LivingMind.computeUnifiedEFEScores(lpMap: ["wander": 0.6], ado: 0.14, gpuTempC: 93.0)
        XCTAssertEqual(efeHot.action, "rest")
        XCTAssertEqual(efeHot.reason, "hardware_thermal_distress")
    }
}
