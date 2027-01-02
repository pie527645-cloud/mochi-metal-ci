import Darwin
import Foundation
import MochiCore
import os
import SwiftUI
import UIKit

public struct StoredModelStatus: Equatable {
    public var family: String
    public var title: String
    public var folderURL: URL
    public var isReady: Bool
    public var partialBytes: Int64
    public var totalBytes: Int64
}

public struct InstalledModelInfo: Equatable, Identifiable {
    public var id: String { folderURL.path }
    public var folderName: String
    public var folderURL: URL
    public var family: String
    public var title: String
    public var totalBytes: Int64
}

private final class WeakAppStateBox: @unchecked Sendable {
    weak var value: AppState?
    init(_ value: AppState) { self.value = value }
}

@MainActor
public final class AppState: ObservableObject {
    public enum ModelVariant: String, CaseIterable, Identifiable {
        case heretic = "qwen4-heretic"
        case stock = "qwen4-stock"

        public var id: String { rawValue }
        public var displayName: String {
            switch self {
            case .heretic: return "Qwen4-35B-A3B-Heretic (4-bit Dynamic Uncensored)"
            case .stock: return "Qwen4-35B-A3B (4-bit Dynamic)"
            }
        }
        public var subtitle: String {
            switch self {
            case .heretic: return "32.0 GB | 4-bit routed + native MTP · Uncensored"
            case .stock: return "32.0 GB | 4-bit routed + native MTP · Standard"
            }
        }
    }

    @Published public var isUnlocked = false
    @Published public var isUnlocking = false
    @Published public var hasExistingVault = false
    @Published public var lockError: String?
    @Published public var canBiometricUnlock = false

    @Published public var conversations: [ConversationThread] = []
    @Published public var activeConvID: String = ""
    @Published public var generatingConvID: String?

    @Published public var isModelLoaded = false
    @Published public var isModelLoading = false
    @Published public var isGenerating = false
    @Published public var isIdleGenerating = false
    @Published public var awakeIdleEnabled: Bool = true
    @Published public var streamingReply = ""
    @Published public var streamingThought = ""
    @Published public var activeWorkSteps: [ChatWorkStep] = []
    @Published public var modelError: String?

    @Published public var voiceReplyEnabled: Bool {
        didSet { UserDefaults.standard.set(voiceReplyEnabled, forKey: "mochi.voice.reply") }
    }
    @Published public var webSearchEnabled: Bool {
        didSet { UserDefaults.standard.set(webSearchEnabled, forKey: "mochi.web.enabled") }
    }
    @Published public var pcBridgeEnabled: Bool {
        didSet {
            UserDefaults.standard.set(pcBridgeEnabled, forKey: "mochi.pcbridge.enabled")
            if isUnlocked {
                if pcBridgeEnabled {
                    Task { @MainActor [weak self] in
                        await self?.applyPCBridgeEnabled(true)
                    }
                } else {
                    pcBridgeEpoch &+= 1
                    pcBridge.setEnabled(false)
                    if currentScenePhase == .active {
                        startIdleLoopIfNeeded()
                    }
                }
            }
        }
    }
    @Published public var ep2AllowLAN: Bool {
        didSet {
            UserDefaults.standard.set(ep2AllowLAN, forKey: "mochi.ep2.allowlan")
            guard oldValue != ep2AllowLAN else { return }
            pcBridge.setEP2AllowLAN(ep2AllowLAN)
            if isUnlocked && pcBridgeEnabled && currentScenePhase == .active {
                Task { @MainActor [weak self] in
                    await self?.applyPCBridgeEnabled(true, restartWorker: true)
                }
            }
        }
    }
    @Published public var expertCacheMB: Int {
        didSet {
            UserDefaults.standard.set(expertCacheMB, forKey: "mochi.cache.mb")
            cacheNeedsReload = isModelLoaded && (expertCacheMB != loadedCacheMB)
        }
    }
    @Published public var cacheNeedsReload = false
    @Published public var selectedVariant: ModelVariant {
        didSet { UserDefaults.standard.set(selectedVariant.rawValue, forKey: "mochi.model.variant") }
    }
    @Published public var faceIDEnabled: Bool {
        didSet { UserDefaults.standard.set(faceIDEnabled, forKey: "mochi.faceid.enabled") }
    }

    public static let solo763BManifestResource = "deepseek-v4.1-flash-1214-cdvq"
    public static let defaultPhoneZimBudgetBytes: Int64 = 4_017_763_977
    public static let solo763BExpectedFootprintBytes: Int64 = 167_100_000_000
    @Published public var zeroZimSoloModeEnabled = true
    @Published public var zimArchives: [MochiZimArchiveSummary] = []
    @Published public var installedModels: [InstalledModelInfo] = []
    @Published public var activeModelFolder: String {
        didSet { UserDefaults.standard.set(activeModelFolder, forKey: "mochi.active.model.folder") }
    }
    @Published public var modelStatus: StoredModelStatus?
    @Published public var downloadProgress: DownloadProgress?
    @Published public var downloadError: String?
    @Published public var isDownloading = false
    @Published public var lastTelemetry: EngineTelemetry?
    @Published public var pendingPhotoContext: String?
    @Published public var pendingPhotoPreviewData: Data?
    @Published public var isAnalyzingPhoto = false
    @Published public var workspaceRevision: Int = 0
    @Published public var externalFolderName: String?

    public let voice = VoiceController()
    public let pcBridge = PCBridgeServer()
    public let workspace: WorkspaceStore

    private let vault: MochiVault
    private let engine = MochiEngine()
    private let downloader = ModelDownloader()
    private var payload: [String: Any] = MochiVault.defaultPayload()
    private var inMemoryPassphrase: String?
    private var loadedCacheMB: Int = 1536
    private let cancelLock = OSAllocatedUnfairLock(initialState: false)
    private let streamParseQueue = DispatchQueue(label: "mochi.stream.parse", qos: .userInitiated)
    private var downloadTask: Task<Void, Never>?
    private var saveDebounceTask: Task<Void, Never>?
    private var saveCommitTask: Task<Void, Never>?
    private var lastLockSaveTask: Task<Void, Never>?
    private var isSendingMessage = false
    private var vaultEpoch: UInt64 = 0
    private var modelEpoch: UInt64 = 0
    private var pcBridgeEpoch: UInt64 = 0
    private var activeStreamToken: UInt64 = 0
    private var lastVaultDiskSignature: VaultDiskSignature?
    private var injectedGrowthConvID: String?
    private var injectedGrowthSnap: CharacterGrowth?
    private var injectedClockConvID: String?
    private var injectedClockDayKey: String?
    private var lastEpisodeDayKey: String = ""
    private var currentScenePhase: ScenePhase = .active
    private var idleTask: Task<Void, Never>?
    private var act247 = ACT247Controller()
    private var lastUserActivityAt: Date = Date()
    private var userRepliedSinceLastIdle = false
    private let defaultReasoningEffort = 1
    private static let externalBookmarkKey = "mochi.workspace.external.bookmark"
    nonisolated private static let vaultLogger = Logger(subsystem: "com.mochi.ios", category: "vault")

    nonisolated private func isCancelRequested() -> Bool {
        cancelLock.withLock { $0 }
    }

    private func setCancelRequested(_ value: Bool) {
        cancelLock.withLock { $0 = value }
    }

    public var documentsURL: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    }
    public var vaultDirURL: URL { documentsURL.appendingPathComponent("Vault", isDirectory: true) }
    public var modelsRootURL: URL { documentsURL.appendingPathComponent("Models", isDirectory: true) }
    public var knowledgeDirURL: URL { documentsURL.appendingPathComponent("Knowledge", isDirectory: true) }
    public var workspaceDirURL: URL { documentsURL.appendingPathComponent("Workspace", isDirectory: true) }

    public init() {
        let fm = FileManager.default
        let docs = fm.urls(for: .documentDirectory, in: .userDomainMask)[0]
        var vDir = docs.appendingPathComponent("Vault", isDirectory: true)
        let wsDir = docs.appendingPathComponent("Workspace", isDirectory: true)
        try? fm.createDirectory(
            at: vDir,
            withIntermediateDirectories: true,
            attributes: [.protectionKey: FileProtectionType.complete]
        )
        var vaultResVals = URLResourceValues()
        vaultResVals.isExcludedFromBackup = true
        try? vDir.setResourceValues(vaultResVals)
        try? fm.createDirectory(at: docs.appendingPathComponent("Models", isDirectory: true), withIntermediateDirectories: true)
        try? fm.createDirectory(at: docs.appendingPathComponent("Knowledge", isDirectory: true), withIntermediateDirectories: true)
        try? fm.createDirectory(at: wsDir, withIntermediateDirectories: true)

        self.vault = MochiVault(directoryURL: vDir)
        self.workspace = WorkspaceStore(rootURL: wsDir)
        self.voiceReplyEnabled = UserDefaults.standard.object(forKey: "mochi.voice.reply") as? Bool ?? false
        self.webSearchEnabled = UserDefaults.standard.object(forKey: "mochi.web.enabled") as? Bool ?? false
        self.pcBridgeEnabled = UserDefaults.standard.object(forKey: "mochi.pcbridge.enabled") as? Bool ?? false
        self.ep2AllowLAN = UserDefaults.standard.object(forKey: "mochi.ep2.allowlan") as? Bool ?? false
        self.expertCacheMB = UserDefaults.standard.object(forKey: "mochi.cache.mb") as? Int ?? MochiEngine.defaultExpertCacheMB(qwen4Active: true)
        let savedVar = UserDefaults.standard.string(forKey: "mochi.model.variant") ?? ModelVariant.heretic.rawValue
        self.selectedVariant = ModelVariant(rawValue: savedVar) ?? .heretic
        self.activeModelFolder = UserDefaults.standard.string(forKey: "mochi.active.model.folder") ?? ""
        self.faceIDEnabled = UserDefaults.standard.object(forKey: "mochi.faceid.enabled") as? Bool ?? false
        self.pcBridge.setEP2AllowLAN(self.ep2AllowLAN)

        restoreExternalFolderBookmark()
        refreshVaultAndStorageState()
    }

    // MARK: - Scene Lifecycle (Background GPU Protection & Flush)

    public func handleScenePhaseChange(_ phase: ScenePhase) {
        currentScenePhase = phase
        switch phase {
        case .active:
            if isUnlocked {
                if pcBridgeEnabled {
                    Task { @MainActor [weak self] in
                        await self?.applyPCBridgeEnabled(true)
                    }
                } else {
                    pcBridge.setEnabled(false)
                    startIdleLoopIfNeeded()
                }
                Task {
                    await reloadVaultIfChangedOnDisk()
                    _ = maybeRunBiologicalSleepIfDue()
                }
            }
        case .inactive:
            // Stop awake idle scheduling and cancel any in-flight idle turn before leaving foreground.
            stopIdleLoop()
            if isIdleGenerating {
                cancelGeneration()
            }
            flushPendingVaultSaveInBackground()
        case .background:
            pcBridgeEpoch &+= 1
            stopIdleLoop()
            if isGenerating {
                cancelGeneration()
            }
            voice.stopSpeaking()
            voice.unloadNeuralEngine()
            pcBridge.stop()
            flushPendingVaultSaveInBackground()
        @unknown default:
            break
        }
    }

    private func flushPendingVaultSaveInBackground() {
        guard isUnlocked, vault.isUnlocked else { return }
        if saveDebounceTask != nil {
            saveDebounceTask?.cancel()
            saveDebounceTask = nil
            commitVaultSaveNow()
        }
        guard let inFlight = saveCommitTask else { return }
        struct BGTaskState: Sendable {
            var rawID: Int = UIBackgroundTaskIdentifier.invalid.rawValue
            var ended: Bool = false
        }
        let stateLock = OSAllocatedUnfairLock(initialState: BGTaskState())
        let endOnce: @Sendable () -> Void = {
            let raw = stateLock.withLock { st -> Int in
                st.ended = true
                let taken = st.rawID
                st.rawID = UIBackgroundTaskIdentifier.invalid.rawValue
                return taken
            }
            let id = UIBackgroundTaskIdentifier(rawValue: raw)
            guard id != .invalid else { return }
            if Thread.isMainThread {
                MainActor.assumeIsolated { UIApplication.shared.endBackgroundTask(id) }
            } else {
                Task { @MainActor in UIApplication.shared.endBackgroundTask(id) }
            }
        }
        let startedID = UIApplication.shared.beginBackgroundTask(withName: "MochiVaultFlush") {
            endOnce()
        }
        guard startedID != .invalid else { return }
        let expiredBeforeStore = stateLock.withLock { st -> Bool in
            if st.ended { return true }
            st.rawID = startedID.rawValue
            return false
        }
        if expiredBeforeStore {
            UIApplication.shared.endBackgroundTask(startedID)
            return
        }
        Task { @MainActor in
            _ = await inFlight.value
            endOnce()
        }
    }

    // MARK: - External Workspace Folder Bookmark

    public func mountExternalFolder(_ folderURL: URL) {
        let scoped = folderURL.startAccessingSecurityScopedResource()
        defer { if scoped { folderURL.stopAccessingSecurityScopedResource() } }
        do {
            let bookmark = try folderURL.bookmarkData(
                options: [.minimalBookmark],
                includingResourceValuesForKeys: nil,
                relativeTo: nil
            )
            UserDefaults.standard.set(bookmark, forKey: Self.externalBookmarkKey)
            workspace.setExternalFolderURL(folderURL)
            externalFolderName = folderURL.lastPathComponent
            workspaceRevision += 1
        } catch {
            modelError = "Could not mount external folder: \(error.localizedDescription)"
        }
    }

    public func unmountExternalFolder() {
        UserDefaults.standard.removeObject(forKey: Self.externalBookmarkKey)
        workspace.setExternalFolderURL(nil)
        externalFolderName = nil
        workspaceRevision += 1
    }

    private func restoreExternalFolderBookmark() {
        guard let data = UserDefaults.standard.data(forKey: Self.externalBookmarkKey) else { return }
        var stale = false
        guard let url = try? URL(
            resolvingBookmarkData: data,
            options: [.withoutUI],
            relativeTo: nil,
            bookmarkDataIsStale: &stale
        ) else {
            return
        }
        workspace.setExternalFolderURL(url)
        externalFolderName = url.lastPathComponent
        if stale {
            mountExternalFolder(url)
        }
    }

    // MARK: - Storage & Unlock Lifecycle

    public func refreshVaultAndStorageState() {
        hasExistingVault = vault.hasExistingVaultFiles
        canBiometricUnlock = faceIDEnabled && KeychainVaultHelper.canUseBiometrics && KeychainVaultHelper.hasSavedPassphrase()
        refreshModelStatus()
        refreshZimArchivesAsync()
    }

    private func refreshZimArchivesAsync() {
        let kPath = knowledgeDirURL.path
        let box = WeakAppStateBox(self)
        Task.detached(priority: .utility) {
            let scanned = MochiZimBridge.shared().scanDirectory(kPath)
            await MainActor.run {
                box.value?.zimArchives = scanned
            }
        }
    }

    private static let protectedUserFolderNames: Set<String> = [
        "vault", "knowledge", "voice", "workspace", "models", "documents",
    ]

    private func computeFolderBytes(_ dir: URL) -> Int64 {
        let fm = FileManager.default
        guard let enumerator = fm.enumerator(
            at: dir,
            includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
            options: [.skipsHiddenFiles]
        ) else {
            return 0
        }
        var total: Int64 = 0
        for case let fileURL as URL in enumerator {
            if let vals = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
               vals.isRegularFile == true,
               let sz = vals.fileSize {
                total += Int64(sz)
            }
        }
        return total
    }

    private func inspectSplitGGUFFolder(_ dir: URL, minSingleFileBytes: Int64 = 1_000_000_000) -> (folder: URL, entry: URL, totalBytes: Int64)? {
        let fm = FileManager.default
        guard let items = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.fileSizeKey], options: [.skipsHiddenFiles]) else {
            return nil
        }
        let ggufs = items.filter { $0.pathExtension.lowercased() == "gguf" }
        guard let first = MochiEngine.resolveGGUFEntry(in: dir) else { return nil }
        // If split GGUF (-00001-of-NNNNN), verify every shard is present and non-empty before marking ready.
        let name = first.lastPathComponent
        if let range = name.range(of: #"-00001-of-(\d{5})\.gguf$"#, options: [.regularExpression, .caseInsensitive]) {
            let tail = String(name[range])
            let totalStr = tail.replacingOccurrences(of: "-00001-of-", with: "", options: .caseInsensitive)
                .replacingOccurrences(of: ".gguf", with: "", options: .caseInsensitive)
            if let expectedCount = Int(totalStr), expectedCount > 1 {
                let prefix = String(name[..<range.lowerBound])
                var allPresent = true
                var sumBytes: Int64 = 0
                for idx in 1...expectedCount {
                    let shardName = String(format: "%@-%05d-of-%05d.gguf", prefix, idx, expectedCount)
                    let shardURL = dir.appendingPathComponent(shardName)
                    guard let vals = try? shardURL.resourceValues(forKeys: [.fileSizeKey]), let sz = vals.fileSize, sz > 0 else {
                        allPresent = false
                        break
                    }
                    sumBytes += Int64(sz)
                }
                if allPresent {
                    return (dir, first, sumBytes)
                }
                return nil
            }
        }
        let sumBytes = ggufs.reduce(Int64(0)) { acc, u in
            let sz = (try? u.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
            return acc + Int64(sz)
        }
        if sumBytes >= minSingleFileBytes {
            return (dir, first, sumBytes)
        }
        return nil
    }

    private func inspectDeepSeekFolder(_ dir: URL) -> (folder: URL, totalBytes: Int64)? {
        guard let found = inspectSplitGGUFFolder(dir, minSingleFileBytes: 1_000_000_000) else { return nil }
        return (found.folder, found.totalBytes)
    }

    private func detectLocalQwen4Dir() -> (folder: URL, totalBytes: Int64)? {
        let candidates = [
            modelsRootURL.appendingPathComponent("Qwen4-35B-A3B", isDirectory: true),
            documentsURL.appendingPathComponent("Qwen4-35B-A3B", isDirectory: true),
        ]
        for dir in candidates {
            if let found = inspectSplitGGUFFolder(dir, minSingleFileBytes: 1_000_000_000),
               MochiEngine.isQwen4Model(in: dir),
               MochiEngine.meetsFourBitFloor(in: dir) {
                return (found.folder, computeFolderBytes(dir))
            }
        }
        return nil
    }

    private func detectLocalDeepSeek763BDir() -> (folder: URL, totalBytes: Int64)? {
        let candidates = [
            modelsRootURL.appendingPathComponent("DeepSeek-V4.1-Flash-1214", isDirectory: true),
            documentsURL.appendingPathComponent("DeepSeek-V4.1-Flash-1214", isDirectory: true),
        ]
        for dir in candidates {
            if let found = inspectDeepSeekFolder(dir) {
                return found
            }
        }
        return nil
    }

    private func isInstalledModelReady(_ info: InstalledModelInfo) -> Bool {
        if info.family == "deepseek_v41" {
            return inspectDeepSeekFolder(info.folderURL) != nil
        }
        if info.family == "qwen4_moe" {
            return inspectSplitGGUFFolder(info.folderURL, minSingleFileBytes: 1_000_000_000) != nil
                && MochiEngine.meetsFourBitFloor(in: info.folderURL)
        }
        return MochiEngine.resolveGGUFEntry(in: info.folderURL) != nil
    }

    public func scanInstalledModels() -> [InstalledModelInfo] {
        let fm = FileManager.default
        var results: [InstalledModelInfo] = []
        var seenPaths = Set<String>()

        func appendIfValid(dir: URL) {
            let stdPath = dir.standardizedFileURL.resolvingSymlinksInPath().path
            guard !seenPaths.contains(stdPath) else { return }
            let name = dir.lastPathComponent
            let low = name.lowercased()
            guard !name.isEmpty,
                  !low.hasPrefix("."),
                  !low.hasSuffix(".partial"),
                  !Self.protectedUserFolderNames.contains(low) else {
                return
            }
            if low.contains("deepseek") {
                if let ds = inspectDeepSeekFolder(dir) {
                    let bytes = max(ds.totalBytes, computeFolderBytes(dir))
                    seenPaths.insert(stdPath)
                    results.append(InstalledModelInfo(
                        folderName: name,
                        folderURL: dir,
                        family: "deepseek_v41",
                        title: "DeepSeek-V4.1-Flash-1214 (763B Uncensored)",
                        totalBytes: bytes
                    ))
                } else {
                    let bytes = computeFolderBytes(dir)
                    if bytes > 0 {
                        seenPaths.insert(stdPath)
                        results.append(InstalledModelInfo(
                            folderName: name,
                            folderURL: dir,
                            family: "deepseek_v41",
                            title: "DeepSeek-V4.1-Flash-1214 (Incomplete)",
                            totalBytes: bytes
                        ))
                    }
                }
                return
            }
            guard MochiEngine.resolveGGUFEntry(in: dir) != nil else { return }
            let bytes = computeFolderBytes(dir)
            guard bytes > 0 else { return }
            let isQwen4 = MochiEngine.isQwen4Model(in: dir)
            if isQwen4 {
                // Enforce zero-downgrade 4-bit minimum for Qwen4 auto-discovery.
                guard MochiEngine.meetsFourBitFloor(in: dir) else { return }
                let complete = inspectSplitGGUFFolder(dir, minSingleFileBytes: 1_000_000_000) != nil
                seenPaths.insert(stdPath)
                results.append(InstalledModelInfo(
                    folderName: name,
                    folderURL: dir,
                    family: "qwen4_moe",
                    title: complete ? "Qwen4-35B-A3B (4-bit Dynamic)" : "Qwen4-35B-A3B (Incomplete)",
                    totalBytes: bytes
                ))
                return
            }
            seenPaths.insert(stdPath)
            let isMC5 = MochiEngine.isMiniCPM5Model(in: dir) || low.contains("minicpm5")
            let fam = isMC5 ? "minicpm5_moe" : "local_gguf"
            let title = isMC5 ? "GreatSage MiniCPM5-15B-A2.5B" : name
            results.append(InstalledModelInfo(
                folderName: name,
                folderURL: dir,
                family: fam,
                title: title,
                totalBytes: bytes
            ))
        }

        if let children = try? fm.contentsOfDirectory(
            at: modelsRootURL,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) {
            for url in children.sorted(by: { $0.lastPathComponent.lowercased() < $1.lastPathComponent.lowercased() }) {
                let isDir = (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) ?? false
                if isDir {
                    appendIfValid(dir: url)
                }
            }
        }
        let directQwen4 = documentsURL.appendingPathComponent("Qwen4-35B-A3B", isDirectory: true)
        var isQ4DirObj: ObjCBool = false
        if fm.fileExists(atPath: directQwen4.path, isDirectory: &isQ4DirObj), isQ4DirObj.boolValue {
            appendIfValid(dir: directQwen4)
        }
        let legacyDirectDS = documentsURL.appendingPathComponent("DeepSeek-V4.1-Flash-1214", isDirectory: true)
        var isDirObj: ObjCBool = false
        if fm.fileExists(atPath: legacyDirectDS.path, isDirectory: &isDirObj), isDirObj.boolValue {
            appendIfValid(dir: legacyDirectDS)
        }
        return results
    }

    public func selectInstalledModel(_ info: InstalledModelInfo) async {
        guard !isGenerating, !isModelLoading else { return }
        if isModelLoaded {
            await unloadModel()
        }
        activeModelFolder = info.folderName
        refreshModelStatus()
    }

    public func deleteInstalledModel(_ info: InstalledModelInfo) async -> Bool {
        guard !isGenerating, !isModelLoading else {
            modelError = "Stop generation before deleting a model."
            return false
        }
        let target = info.folderURL.standardizedFileURL.resolvingSymlinksInPath()
        let modelsRoot = modelsRootURL.standardizedFileURL.resolvingSymlinksInPath()
        let legacyDS = documentsURL.appendingPathComponent("DeepSeek-V4.1-Flash-1214", isDirectory: true)
            .standardizedFileURL.resolvingSymlinksInPath()
        let name = target.lastPathComponent
        let low = name.lowercased()
        guard !name.isEmpty,
              !low.hasPrefix("."),
              !Self.protectedUserFolderNames.contains(low) else {
            modelError = "Refusing to delete protected folder."
            return false
        }
        let isDirectChildOfModels = target.deletingLastPathComponent().path == modelsRoot.path
        let isExactLegacyDS = target.path == legacyDS.path
        guard isDirectChildOfModels || isExactLegacyDS else {
            modelError = "Refusing to delete folder outside Models."
            return false
        }
        if isModelLoaded,
           modelStatus?.folderURL.standardizedFileURL.resolvingSymlinksInPath().path == target.path {
            await unloadModel()
        }
        do {
            try FileManager.default.removeItem(at: target)
            if activeModelFolder == info.folderName {
                activeModelFolder = ""
            }
            modelError = nil
            refreshModelStatus()
            return true
        } catch {
            modelError = "Could not delete \(info.folderName): \(error.localizedDescription)"
            return false
        }
    }

    public func refreshModelStatus() {
        let found = scanInstalledModels()
        installedModels = found

        // Clear stale activeModelFolder (e.g. removed "DeepSeek-V4.1-Flash-1214") so it never hijacks back or triggers legacy manifests.
        if !activeModelFolder.isEmpty {
            let match = found.first(where: { $0.folderName == activeModelFolder && isInstalledModelReady($0) })
            if match == nil {
                activeModelFolder = ""
            }
        }

        let preferred: InstalledModelInfo? = {
            if !activeModelFolder.isEmpty,
               let chosen = found.first(where: { $0.folderName == activeModelFolder && isInstalledModelReady($0) }) {
                return chosen
            }
            // Prefer standalone Qwen4-35B-A3B (4-bit Dynamic), then MiniCPM5, over legacy 148.5 GB DeepSeek.
            if let q4 = found.first(where: { $0.family == "qwen4_moe" && isInstalledModelReady($0) }) {
                return q4
            }
            if let mc5 = found.first(where: { $0.family == "minicpm5_moe" && isInstalledModelReady($0) }) {
                return mc5
            }
            if let ds = found.first(where: { $0.family == "deepseek_v41" && isInstalledModelReady($0) }) {
                return ds
            }
            return found.first(where: { $0.family != "deepseek_v41" && isInstalledModelReady($0) })
        }()

        let cacheMigKey = "mochi.cache.migrated.for"
        if let active = preferred {
            if active.family == "qwen4_moe" && (
                UserDefaults.standard.string(forKey: cacheMigKey) != "qwen4_moe"
                || expertCacheMB == MochiEngine.soloMaxExpertCacheMiB
                || UserDefaults.standard.object(forKey: "mochi.cache.mb") == nil
            ) {
                expertCacheMB = MochiEngine.defaultExpertCacheMB(
                    qwen4Active: true,
                    hasDFlash2: !MochiEngine.hasNativeMTP(in: active.folderURL) && MochiEngine.hasDFlash2(in: active.folderURL),
                    hasNativeMTP: MochiEngine.hasNativeMTP(in: active.folderURL)
                )
                UserDefaults.standard.set("qwen4_moe", forKey: cacheMigKey)
            }
            modelStatus = StoredModelStatus(
                family: active.family,
                title: active.title,
                folderURL: active.folderURL,
                isReady: true,
                partialBytes: active.totalBytes,
                totalBytes: active.totalBytes
            )
            return
        }
        if let q4 = detectLocalQwen4Dir() {
            if UserDefaults.standard.string(forKey: cacheMigKey) != "qwen4_moe"
                || expertCacheMB == MochiEngine.soloMaxExpertCacheMiB
                || UserDefaults.standard.object(forKey: "mochi.cache.mb") == nil {
                expertCacheMB = MochiEngine.defaultExpertCacheMB(
                    qwen4Active: true,
                    hasDFlash2: !MochiEngine.hasNativeMTP(in: q4.folder) && MochiEngine.hasDFlash2(in: q4.folder),
                    hasNativeMTP: MochiEngine.hasNativeMTP(in: q4.folder)
                )
                UserDefaults.standard.set("qwen4_moe", forKey: cacheMigKey)
            }
            modelStatus = StoredModelStatus(
                family: "qwen4_moe",
                title: "Qwen4-35B-A3B (4-bit Dynamic)",
                folderURL: q4.folder,
                isReady: true,
                partialBytes: q4.totalBytes,
                totalBytes: q4.totalBytes
            )
            return
        }
        if let ds = detectLocalDeepSeek763BDir() {
            modelStatus = StoredModelStatus(
                family: "deepseek_v41",
                title: "DeepSeek-V4.1-Flash-1214 (763B Uncensored)",
                folderURL: ds.folder,
                isReady: true,
                partialBytes: ds.totalBytes,
                totalBytes: ds.totalBytes
            )
            return
        }
        guard let manifest = loadManifest(for: selectedVariant) else {
            modelStatus = nil
            return
        }
        let nestedDir = modelsRootURL.appendingPathComponent(manifest.folder, isDirectory: true)
        let directDocsDir = documentsURL.appendingPathComponent(manifest.folder, isDirectory: true)
        let activeDir = ModelDownloader.isCompleteModelFolder(directDocsDir, manifest: manifest) ? directDocsDir : nestedDir
        let ready = ModelDownloader.isCompleteModelFolder(activeDir, manifest: manifest)
        let partialDir = modelsRootURL.appendingPathComponent("\(manifest.folder).partial", isDirectory: true)
        let partialBytes = ready ? manifest.totalBytes : ModelDownloader.verifiedOrExistingBytes(in: partialDir, manifest: manifest)
        modelStatus = StoredModelStatus(
            family: manifest.family,
            title: manifest.name,
            folderURL: activeDir,
            isReady: ready,
            partialBytes: partialBytes,
            totalBytes: manifest.totalBytes
        )
    }

    public func loadSolo763BManifest() -> ModelManifest? {
        guard let url = Bundle.main.url(forResource: Self.solo763BManifestResource, withExtension: "manifest.json", subdirectory: "Models")
            ?? Bundle.main.url(forResource: Self.solo763BManifestResource, withExtension: "manifest.json") else {
            return nil
        }
        guard let manifest = try? ModelManifest.load(from: url), manifest.isUnifiedSolo763BManifest() else {
            return nil
        }
        return manifest
    }

    public func loadManifest(for variant: ModelVariant) -> ModelManifest? {
        guard let url = Bundle.main.url(forResource: variant.rawValue, withExtension: "manifest.json", subdirectory: "Models")
            ?? Bundle.main.url(forResource: variant.rawValue, withExtension: "manifest.json") else {
            return nil
        }
        return try? ModelManifest.load(from: url)
    }

    public func unlockVault(passphrase: String) {
        guard !isUnlocking, !isUnlocked else { return }
        vaultEpoch &+= 1
        let unlockEpoch = vaultEpoch
        let priorLockSave = lastLockSaveTask
        lastLockSaveTask = nil
        lockError = nil
        isUnlocking = true
        let activeVault = self.vault
        let box = WeakAppStateBox(self)
        Task.detached(priority: .userInitiated) {
            _ = await priorLockSave?.value
            do {
                let loaded = try activeVault.unlock(passphrase: passphrase)
                let diskSig = activeVault.currentDiskSignature()
                await MainActor.run {
                    guard let state = box.value, state.vaultEpoch == unlockEpoch else { return }
                    state.payload = loaded
                    state.lastVaultDiskSignature = diskSig
                    state.inMemoryPassphrase = passphrase
                    if state.faceIDEnabled {
                        _ = KeychainVaultHelper.savePassphraseWithBiometry(passphrase)
                    }
                    state.isUnlocking = false
                    state.finishUnlock()
                }
            } catch {
                await MainActor.run {
                    guard let state = box.value, state.vaultEpoch == unlockEpoch else { return }
                    state.isUnlocking = false
                    state.lockError = error.localizedDescription
                    if !state.isUnlocked {
                        activeVault.lockVault()
                        if !state.isModelLoading && !state.isModelLoaded {
                            Task { @MainActor [weak state] in
                                guard let state,
                                      state.vaultEpoch == unlockEpoch,
                                      !state.isUnlocked,
                                      !state.isModelLoading,
                                      !state.isModelLoaded else { return }
                                await state.engine.unload()
                            }
                        }
                    }
                }
            }
        }
    }

    public func unlockWithBiometrics() async {
        guard !isUnlocking else { return }
        guard let pw = await KeychainVaultHelper.retrievePassphraseWithBiometry() else {
            lockError = "Face ID unlock cancelled or unavailable."
            return
        }
        unlockVault(passphrase: pw)
    }

    public func importVaultFiles(_ urls: [URL]) {
        let fm = FileManager.default
        var importedCount = 0
        for url in urls {
            let scoped = url.startAccessingSecurityScopedResource()
            defer { if scoped { url.stopAccessingSecurityScopedResource() } }
            let name = url.lastPathComponent.lowercased()
            let destName: String?
            if name == "mochi.vault" || name.hasSuffix(".vault") {
                destName = "mochi.vault"
            } else if name == "mochi.key" || name.hasSuffix(".key") {
                destName = "mochi.key"
            } else if name == "mochi.vault.bak" {
                destName = "mochi.vault.bak"
            } else {
                destName = nil
            }
            guard let targetName = destName else { continue }
            let dest = vaultDirURL.appendingPathComponent(targetName)
            do {
                if fm.fileExists(atPath: dest.path) {
                    try fm.removeItem(at: dest)
                }
                try fm.copyItem(at: url, to: dest)
                importedCount += 1
            } catch {
                lockError = "Import failed: \(error.localizedDescription)"
                return
            }
        }
        if importedCount > 0 {
            lockError = nil
            refreshVaultAndStorageState()
        } else {
            lockError = "Select your vault and key files to import."
        }
    }

    private func finishUnlock() {
        conversations = MemoryStore.listConversations(from: payload)
        if let first = conversations.first {
            activeConvID = first.id
        } else {
            let created = ConversationThread()
            conversations = [created]
            activeConvID = created.id
            MemoryStore.upsertConversation(created, into: &payload)
            scheduleVaultSave()
        }
        isUnlocked = true
        act247 = ACT247Controller.load(from: payload)
        lastEpisodeDayKey = MemoryStore.todayDateKey()
        UIDevice.current.isBatteryMonitoringEnabled = true
        awakeIdleEnabled = (((payload["state"] as? [String: Any])?["life_loop"] as? [String: Any])?["enabled"] as? Bool) ?? true
        if pcBridgeEnabled {
            Task { @MainActor [weak self] in
                await self?.applyPCBridgeEnabled(true)
            }
        } else {
            pcBridge.setEnabled(false)
            startIdleLoopIfNeeded()
        }
        refreshVaultAndStorageState()
    }

    private func applyPCBridgeEnabled(_ enabled: Bool, restartWorker: Bool = false) async {
        pcBridgeEpoch &+= 1
        let myEpoch = pcBridgeEpoch
        if !enabled {
            pcBridge.setEnabled(false)
            return
        }
        guard isUnlocked, currentScenePhase == .active else { return }
        stopIdleLoop()
        if isGenerating || isIdleGenerating {
            cancelGeneration()
        }
        modelEpoch &+= 1
        isModelLoaded = false
        isModelLoading = false
        cacheNeedsReload = false
        await engine.unload()
        guard isUnlocked, currentScenePhase == .active, pcBridgeEpoch == myEpoch, pcBridgeEnabled else { return }
        if restartWorker {
            pcBridge.stopEP2Worker(clearSecret: false)
        }
        let packDir = modelsRootURL.appendingPathComponent("q4ep_pack", isDirectory: true)
        let manifestURL = packDir.appendingPathComponent("q4ep_manifest.bin")
        let targetPack: URL? = FileManager.default.fileExists(atPath: manifestURL.path) ? packDir : nil
        let ok = await pcBridge.setEnabledAsync(true, packDirectory: targetPack, allowLAN: ep2AllowLAN)
        if ok && pcBridgeEpoch == myEpoch && (!pcBridgeEnabled || !isUnlocked || currentScenePhase != .active) {
            pcBridge.setEnabled(false)
            return
        }
        if !ok && pcBridgeEpoch == myEpoch && pcBridgeEnabled && isUnlocked && currentScenePhase == .active {
            modelError = pcBridge.lastBridgeEvent.isEmpty ? "Unable to start paired PC worker." : pcBridge.lastBridgeEvent
        }
    }

    private func invalidateInjectedTurnContext() {
        injectedGrowthConvID = nil
        injectedGrowthSnap = nil
        injectedClockConvID = nil
        injectedClockDayKey = nil
    }

    private func readBatteryPct() -> Double {
        UIDevice.current.isBatteryMonitoringEnabled = true
        let level = UIDevice.current.batteryLevel
        guard level >= 0.0, level.isFinite else { return 100.0 }
        return Double(max(0.0, min(100.0, level * 100.0)))
    }

    private static func clipUntrustedWebpageEnvelope(_ pageRes: String, maxBodyChars: Int = 1800) -> String {
        guard pageRes.count > maxBodyChars + 128 else { return pageRes }
        let endMarker = "<<<END_UNTRUSTED_DATA_WEBPAGE>>>"
        let trimmed = pageRes.hasSuffix(endMarker)
            ? String(pageRes.dropLast(endMarker.count))
            : pageRes
        let clipped = String(trimmed.prefix(maxBodyChars))
        return "\(clipped)\n[excerpt truncated]\n\(endMarker)"
    }

    public func lockVault() {
        vaultEpoch &+= 1
        modelEpoch &+= 1
        pcBridgeEpoch &+= 1
        activeStreamToken &+= 1
        let lockEpoch = vaultEpoch

        stopIdleLoop()
        cancelGeneration()
        if vault.isUnlocked {
            let closingConv = activeConversation
            let wroteEpisode = MemoryStore.recordSessionEpisode(for: closingConv, reason: "lock", into: &payload)
            if wroteEpisode || saveDebounceTask != nil {
                saveDebounceTask?.cancel()
                saveDebounceTask = nil
                commitVaultSaveNow()
            }
        }
        let pendingSave = saveCommitTask
        saveCommitTask = nil
        if let pendingSave {
            lastLockSaveTask = pendingSave
        }
        pcBridge.stop()
        inMemoryPassphrase = nil
        lastVaultDiskSignature = nil
        invalidateInjectedTurnContext()
        lastEpisodeDayKey = ""
        act247 = ACT247Controller()
        payload = MochiVault.defaultPayload()
        streamingReply = ""
        streamingThought = ""
        activeWorkSteps = []
        generatingConvID = nil
        isGenerating = false
        isIdleGenerating = false
        isUnlocking = false
        isUnlocked = false
        isModelLoaded = false
        isModelLoading = false
        cacheNeedsReload = false

        let activeVault = self.vault
        Task { @MainActor [weak self] in
            _ = await pendingSave?.value
            guard let self, self.vaultEpoch == lockEpoch else { return }
            activeVault.lockVault()
            await self.engine.unload()
        }
    }

    public func toggleFaceID(_ enabled: Bool) {
        if !enabled {
            faceIDEnabled = false
            KeychainVaultHelper.deleteSavedPassphrase()
        } else if let pw = inMemoryPassphrase, !pw.isEmpty,
                  KeychainVaultHelper.savePassphraseWithBiometry(pw) {
            faceIDEnabled = true
        } else {
            faceIDEnabled = false
            KeychainVaultHelper.deleteSavedPassphrase()
        }
        canBiometricUnlock = faceIDEnabled && KeychainVaultHelper.canUseBiometrics && KeychainVaultHelper.hasSavedPassphrase()
    }

    // MARK: - Conversations

    public var activeConversation: ConversationThread {
        if let hit = conversations.first(where: { $0.id == activeConvID }) {
            return hit
        }
        return conversations.first ?? ConversationThread()
    }

    public func selectConversation(_ id: String) {
        if isUnlocked && activeConvID != id {
            let prevConv = activeConversation
            if MemoryStore.recordSessionEpisode(for: prevConv, reason: "wind_down", into: &payload) {
                scheduleVaultSave()
            }
        }
        activeConvID = id
    }

    public func createNewConversation() {
        if isUnlocked {
            let prevConv = activeConversation
            _ = MemoryStore.recordSessionEpisode(for: prevConv, reason: "wind_down", into: &payload)
        }
        let fresh = ConversationThread()
        conversations.insert(fresh, at: 0)
        activeConvID = fresh.id
        MemoryStore.upsertConversation(fresh, into: &payload)
        scheduleVaultSave()
    }

    public func deleteConversation(_ id: String) {
        if generatingConvID == id {
            cancelGeneration()
        }
        conversations.removeAll { $0.id == id }
        MemoryStore.deleteConversation(id: id, from: &payload)
        scheduleVaultSave()
        if activeConvID == id {
            if let first = conversations.first {
                activeConvID = first.id
            } else {
                createNewConversation()
            }
        }
    }

    public func deleteMessage(id: String) {
        var conv = activeConversation
        conv.messages.removeAll { $0.id == id }
        conv.updatedAt = MemoryStore.nowUTCString()
        MemoryStore.recordTombstone(kind: "message", hash: id.lowercased(), into: &payload)
        saveConversationState(conv)
        if activeConvID == conv.id {
            engine.invalidateSyncedConversation()
        }
    }

    public func buildActiveStaticSystemPrompt() -> String {
        PromptBuilder.buildStaticSystemPrompt(
            identityText: MemoryStore.sealedIdentityText(from: payload),
            ownerName: MemoryStore.ownerName(from: payload),
            ownerNote: MemoryStore.ownerNote(from: payload)
        )
    }

    // MARK: - Model Lifecycle

    public func loadModelIfReady() async {
        guard isUnlocked, !isModelLoaded, !isModelLoading else { return }
        guard !pcBridgeEnabled, !pcBridge.isEP2WorkerActive, mochi_ep2_has_loaded_pack() == 0 else {
            modelError = "Paired PC worker mode is active. Turn off PC Bridge before loading the local brain."
            return
        }
        refreshModelStatus()
        guard let status = modelStatus, status.isReady else {
            modelError = "Brain files not installed yet. Open Settings to check storage."
            return
        }
        let loadVaultEpoch = vaultEpoch
        let loadModelEpoch = modelEpoch
        isModelLoading = true
        modelError = nil
        do {
            let sysPrompt = buildActiveStaticSystemPrompt()
            let requestedCache = expertCacheMB
            let stats = try await engine.load(
                modelDir: status.folderURL,
                cacheMB: requestedCache,
                systemPrompt: sysPrompt,
                reasoningEffort: defaultReasoningEffort
            )
            guard isUnlocked,
                  vaultEpoch == loadVaultEpoch,
                  modelEpoch == loadModelEpoch,
                  !pcBridgeEnabled,
                  !pcBridge.isEP2WorkerActive,
                  mochi_ep2_has_loaded_pack() == 0 else {
                if modelEpoch == loadModelEpoch {
                    isModelLoading = false
                    await engine.unload()
                }
                return
            }
            loadedCacheMB = requestedCache
            cacheNeedsReload = (expertCacheMB != loadedCacheMB)
            lastTelemetry = stats
            isModelLoaded = true
        } catch {
            if vaultEpoch == loadVaultEpoch && modelEpoch == loadModelEpoch {
                modelError = error.localizedDescription
            }
        }
        if modelEpoch == loadModelEpoch {
            isModelLoading = false
        }
    }

    public func reloadModel() async {
        guard !isGenerating, !isSendingMessage, !isModelLoading else { return }
        await unloadModel()
        await loadModelIfReady()
    }

    public func unloadModel() async {
        guard !isGenerating, !isSendingMessage, !isModelLoading else { return }
        modelEpoch &+= 1
        isModelLoaded = false
        cacheNeedsReload = false
        await engine.unload()
    }

    public func attachPhotoData(_ data: Data) async {
        pendingPhotoPreviewData = data
        isAnalyzingPhoto = true
        pendingPhotoContext = await PhotoVisionTool.analyze(imageData: data)
        isAnalyzingPhoto = false
    }

    public func clearPendingPhoto() {
        pendingPhotoDataReset()
    }

    private func pendingPhotoDataReset() {
        pendingPhotoContext = nil
        pendingPhotoPreviewData = nil
        isAnalyzingPhoto = false
    }

    // MARK: - Chat Generation Loop (Preserves Visible Text Across Tools, O(1) Stream Callback, Auto-Continue on Limit)

    public func sendUserMessage(_ rawInput: String) async {
        let trimmed = rawInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !isGenerating, !isSendingMessage, isUnlocked else { return }
        let startEpoch = vaultEpoch
        let turnStartedAt = Date()
        isSendingMessage = true
        defer { isSendingMessage = false }

        lastUserActivityAt = Date()
        userRepliedSinceLastIdle = true

        // If an external USB sync landed while idle, pull it before appending new turns.
        await reloadVaultIfChangedOnDisk()
        guard isUnlocked, vaultEpoch == startEpoch else { return }

        if !isModelLoaded {
            await loadModelIfReady()
        }
        guard isUnlocked, vaultEpoch == startEpoch, isModelLoaded else { return }

        let targetConvID = activeConversation.id
        var conv = activeConversation
        let photoSnap = pendingPhotoContext
        pendingPhotoDataReset()

        let userMsg = ChatMessage(
            role: "user",
            text: trimmed,
            workSteps: photoSnap != nil ? [ChatWorkStep(kind: "vision", label: "Photo scan", detail: photoSnap!)] : []
        )
        conv.messages.append(userMsg)
        let userTurnIdx = max(0, conv.messages.count - 1)
        if conv.title == "New Chat" {
            conv.title = MemoryStore.deriveTitle(from: trimmed)
        }
        conv.updatedAt = MemoryStore.nowUTCString()
        MemoryStore.appendStreamEntry(
            source: "chat",
            text: trimmed,
            speaker: "user",
            convID: targetConvID,
            turnIdx: userTurnIdx,
            tags: photoSnap != nil ? "chat,vision" : "chat",
            into: &payload
        )
        saveConversationState(conv)

        isGenerating = true
        generatingConvID = targetConvID
        UIApplication.shared.isIdleTimerDisabled = true
        setCancelRequested(false)
        streamingReply = ""
        streamingThought = ""
        activeWorkSteps = []
        modelError = nil
        if voiceReplyEnabled {
            voice.beginStreamingSpeech()
        }

        defer {
            UIApplication.shared.isIdleTimerDisabled = false
        }

        // Run vault memory search off MainActor to keep prefill fast without overly tight recall limits.
        let isBanter = MemoryStore.isPureBanter(trimmed)
        let wantMemories = !isBanter || MemoryStore.asksAboutOwnerOrSelf(trimmed)
        let memHits: [MemoryHit]
        let workspaceBlock: String
        let assocMeta: [(id: Int, path: String)]
        let recentHistTexts = Set(conv.messages.dropLast().suffix(12).map { $0.text })
        let priorMessages = Array(conv.messages.dropLast())
        let recentCtxText = priorMessages.suffix(4).map { $0.text }.joined(separator: " ")
        let userBudgetOverride: Int? = (defaultReasoningEffort == 0) ? 0 : nil
        let lmOutcome: LivingMind.WorkspaceOutcome
        let snapValid: Bool
        let hostHeadroom = LivingMind.HostInteroception(
            thermalNominal: ProcessInfo.processInfo.thermalState != .critical
        )
        if let snapData = try? JSONSerialization.data(withJSONObject: payload, options: []) {
            let recallPack = await Task.detached(priority: .userInitiated) {
                guard let snap = (try? JSONSerialization.jsonObject(with: snapData)) as? [String: Any] else {
                    return ([MemoryHit](), LivingMind.processEvent(LivingMind.MindEvent(eventKind: "chat_turn", text: trimmed, convID: targetConvID, recentContext: recentCtxText, userThinkOverride: userBudgetOverride, host: hostHeadroom), in: [:]), false)
                }
                let vaultHits = wantMemories ? MemoryStore.searchMemories(query: trimmed, in: snap, limit: 6) : []
                let out = LivingMind.processEvent(
                    LivingMind.MindEvent(
                        eventKind: "chat_turn",
                        text: trimmed,
                        convID: targetConvID,
                        recentContext: recentCtxText,
                        userThinkOverride: userBudgetOverride,
                        excludeTexts: recentHistTexts,
                        host: hostHeadroom
                    ),
                    in: snap
                )
                return (vaultHits, out, true)
            }.value
            memHits = recallPack.0
            lmOutcome = recallPack.1
            snapValid = recallPack.2
            workspaceBlock = lmOutcome.workspaceContext
            assocMeta = lmOutcome.recalledMeta
        } else {
            memHits = []
            lmOutcome = LivingMind.processEvent(
                LivingMind.MindEvent(
                    eventKind: "chat_turn",
                    text: trimmed,
                    convID: targetConvID,
                    recentContext: recentCtxText,
                    userThinkOverride: userBudgetOverride,
                    host: hostHeadroom
                ),
                in: payload
            )
            snapValid = true
            workspaceBlock = lmOutcome.workspaceContext
            assocMeta = lmOutcome.recalledMeta
        }
        LivingMind.saveField(lmOutcome.field, into: &payload)
        if snapValid, let cState = lmOutcome.conativeState {
            _ = ConativeDesireEngine.save(cState, into: &payload)
        }
        let curAffect = lmOutcome.somatic
        let somaticTail = curAffect.formatTailLine()
        let assocHits: [MemoryHit] = []
        if !assocMeta.isEmpty {
            let cueTok = lmOutcome.cueToken.isEmpty ? LivingMind.deterministicCueToken(text: trimmed, eventKind: "chat_turn") : lmOutcome.cueToken
            MemoryStore.recordReconsolidation(
                forHits: assocMeta,
                cue: cueTok,
                into: &payload,
                flush: true,
                onFlush: { self.scheduleVaultSave() }
            )
        }

        let growth = MemoryStore.characterGrowth(from: payload)
        let folded = MemoryStore.foldedHistory(messages: priorMessages)
        let staticSysPrompt = buildActiveStaticSystemPrompt()
        let tbEst = (
            budget: lmOutcome.corticalGain.thinkBudget,
            system: lmOutcome.corticalGain.thinkSystem,
            surprise: lmOutcome.surprise,
            stakes: lmOutcome.stakes
        )
        let turnEffort = (tbEst.budget == 0) ? 0 : defaultReasoningEffort
        let pidDampener = LivingMind.PidRedundancyDampener(stopThreshold: lmOutcome.corticalGain.pidStopThreshold)
        var pidBudgetMultiplier: Double = 1.0

        // Proactive token-based folding at ~72% of active context limit so we never hit slow ContextFull crashes mid-turn.
        let currentCtx = await engine.currentContextTokens()
        let activeCtxLimit = await engine.currentContextLimit()
        let proactiveFold = currentCtx >= Int(Double(activeCtxLimit) * 0.72)

        let seedPairs = folded.tail.map { ($0.role, MemoryStore.seedContent(for: $0)) }
        let didReset = (try? await engine.syncConversation(
            convID: targetConvID,
            lastMessageID: priorMessages.last?.id,
            systemPrompt: staticSysPrompt,
            reasoningEffort: turnEffort,
            history: seedPairs,
            forceReset: proactiveFold
        )) ?? false

        // Always re-inject self-state growth if engine reset, new thread, or traits changed.
        let needGrowth = !isBanter && (didReset || priorMessages.isEmpty || injectedGrowthConvID != targetConvID || injectedGrowthSnap != growth)
        let turnGrowth = needGrowth ? growth : CharacterGrowth()
        let digestForTurn = (didReset && !isBanter) ? folded.summary : nil
        var isDeepTurn = MemoryStore.isStructuredDeepPrompt(trimmed)
        var deepGuidanceInjected = isDeepTurn
        var taintedByExternalOrSandbox = false
        var taintedByUntrustedWeb = false
        var turnHadDirectPCAction = false
        var forceFinalNoTools = false

        var currentRole = "user"
        let curDateKey = MemoryStore.todayDateKey()
        if !lastEpisodeDayKey.isEmpty && lastEpisodeDayKey != curDateKey && !priorMessages.isEmpty {
            let priorConv = ConversationThread(
                id: targetConvID,
                title: conv.title,
                createdAt: conv.createdAt,
                updatedAt: conv.updatedAt,
                messages: priorMessages
            )
            _ = MemoryStore.recordSessionEpisode(for: priorConv, reason: "day_rollover", day: lastEpisodeDayKey, into: &payload)
        }
        lastEpisodeDayKey = curDateKey
        let includeClock = !isBanter && (didReset || priorMessages.isEmpty || injectedClockConvID != targetConvID || injectedClockDayKey != curDateKey || isDeepTurn)
        let effSomaticTail = isBanter ? "" : somaticTail
        let effWorkspaceBlock = isBanter ? "" : workspaceBlock
        var currentTurnPrompt: String
        if !needGrowth && !includeClock && memHits.isEmpty && effWorkspaceBlock.isEmpty && effSomaticTail.isEmpty && digestForTurn == nil && photoSnap == nil && !isDeepTurn {
            currentTurnPrompt = trimmed
        } else {
            currentTurnPrompt = PromptBuilder.composeUserTurn(
                trimmed,
                characterGrowth: turnGrowth,
                memoryHits: memHits,
                associativeRecall: assocHits,
                somaticLine: effSomaticTail,
                globalWorkspaceBlock: effWorkspaceBlock,
                foldedDigest: digestForTurn,
                photoContext: photoSnap,
                deepReasoning: isDeepTurn,
                includeClock: includeClock
            )
        }

        var accumulatedVisible = ""
        var combinedThought = ""
        var collectedToolSteps: [ChatWorkStep] = []
        var turnActionLog: [String] = []
        var finalMotion: String?

        let rawTemp = lmOutcome.corticalGain.temperature
        let temp: Float = rawTemp.isFinite ? Float(min(max(rawTemp, 0.05), 1.50)) : 0.72
        // CorticalGain has no topP field; keep certified 0.95 across thinking and non-thinking turns.
        let topP: Float = 0.95
        let rawMinP = lmOutcome.corticalGain.minP
        let minP: Float = rawMinP.isFinite ? Float(min(max(rawMinP, 0.0), 0.50)) : 0.05
        let rawPen = lmOutcome.corticalGain.presencePenalty
        let presencePen: Float = rawPen.isFinite ? Float(min(max(rawPen, 0.0), 1.0)) : 0.25
        // H-28: exact 240-ID MiniCPM5 dash ban logit_bias (spares 33 SVG/rule tokens).
        // Applied to minicpm5 only via ds4_set_logit_bias -> llama_sampler_init_logit_bias.
        let isMiniCPM5Active = modelStatus.map { MochiEngine.isMiniCPM5Model(in: $0.folderURL) } ?? false
        let activeMiniCPM5Vocab: Int? = isMiniCPM5Active
            ? modelStatus.map { MochiEngine.vocabSize(in: $0.folderURL) }
            : nil
        let samplerLogitBias: [Int: Float] = MiniCPM5DashBan.buildSamplerLogitBias(
            isMiniCPM5: isMiniCPM5Active,
            vocabSize: activeMiniCPM5Vocab,
            callerOverrides: [:]
        )
        /* PACK_P_CVEC_RARE_GATE_V1 */
        let rawRareScales = lmOutcome.corticalGain.rareAxisScales()
        let cvecScales = MochiEngine.buildRareCvecScales(
            basisWeights: lmOutcome.corticalGain.basisWeights,
            steerScale: lmOutcome.corticalGain.steerScale,
            castGated: lmOutcome.corticalGain.castGated,
            depthScale: rawRareScales["depth"] ?? 0.0,
            reflectionScale: rawRareScales["reflection"] ?? 0.0,
            assistantAxisScale: rawRareScales["assistant_axis"] ?? 0.0
        )
        let cvecBundle = modelStatus.flatMap { MochiEngine.discoverControlVectorBundle(in: $0.folderURL) }
        let cvecHasHeadroom = UInt64(os_proc_available_memory()) >= 512 * 1024 * 1024
        let cvecAnyActive = cvecScales.values.contains { abs($0) > 1e-6 }
        if lmOutcome.corticalGain.castGated || !(cvecBundle?.allGatesOK ?? false) || !cvecHasHeadroom || !cvecAnyActive {
            _ = engine.setControlVector(data: nil, nEmbd: 0)
        } else if let bundle = cvecBundle { /* PACK_W_CVEC_DLSYM_GLUE_V1 */
            _ = MochiCvecDylibBridge.apply(
                engine: engine,
                bundle: bundle,
                scales: cvecScales,
                useGivens: true
            )
        } else {
            _ = engine.setControlVector(data: nil, nEmbd: 0)
        }

        var round = 0
        var isContinuingMidSentence = false
        var didContextRetry = false
        var usedFinalizationFallback = false
        var hitThinkBudget = false
        var lastToolBatchSignature = ""
        var duplicateToolBatchCount = 0
        var consecutiveUnclosedToolCalls = 0
        var turnAborted = false

        while !isCancelRequested() {
            activeStreamToken &+= 1
            let streamToken = activeStreamToken
            defer { activeStreamToken &+= 1 }
            let rawBufferLock = OSAllocatedUnfairLock(initialState: "")
            let parseScheduledLock = OSAllocatedUnfairLock(initialState: false)
            let roundPrefixVisible = accumulatedVisible
            let roundPrefixThought = combinedThought
            let seamlessJoin = isContinuingMidSentence
            let roundEffort = turnEffort
            let thinkingThisRound = (roundEffort != 0)
            let roundTemp: Float = temp
            let roundTopP: Float = topP
            let roundMinP: Float = minP
            let roundPen: Float = presencePen

            let liveCtx = await engine.currentContextTokens()
            let roundMaxTokens = max(256, activeCtxLimit - liveCtx - 256)

            var roundError = ""
            var hitTokenLimit = false
            var roundHitThinkBudget = false
            // Adaptive System 1/2 thinking budget ({0, 96, 384, 1024}), PID-dampened across rounds, respecting user override.
            let roundThinkBudget: Int? = thinkingThisRound ? max(0, Int(Double(tbEst.budget) * pidBudgetMultiplier)) : nil
            do {
                let stats = try await engine.generate(
                    role: currentRole,
                    userText: currentTurnPrompt,
                    maxTokens: roundMaxTokens,
                    temperature: roundTemp,
                    topP: roundTopP,
                    minP: roundMinP,
                    presencePenalty: roundPen,
                    logitBias: samplerLogitBias,
                    reasoningEffort: roundEffort,
                    thinkBudgetTokens: roundThinkBudget,
                    shouldCancel: { [weak self] in
                        self?.isCancelRequested() ?? true
                    },
                    onChunk: { [weak self] chunk in
                        // O(1) on the engine decode thread: append only, schedule coalesced parsing off engineQueue.
                        rawBufferLock.withLock { buf in
                            buf += chunk
                        }
                        let shouldSchedule = parseScheduledLock.withLock { scheduled -> Bool in
                            if scheduled { return false }
                            scheduled = true
                            return true
                        }
                        guard shouldSchedule else { return }
                        self?.streamParseQueue.asyncAfter(deadline: .now() + 0.05) { [weak self] in
                            let snapshot = rawBufferLock.withLock { $0 }
                            parseScheduledLock.withLock { $0 = false }
                            let parsed = StreamParser.parse(snapshot, startedInsideThink: thinkingThisRound)
                            let scrubbed = Sanitizer.normalizeHumanTypography(Sanitizer.stripStageActions(parsed.visibleText).text)
                            let mergedVisible = Self.joinVisibleChunks(roundPrefixVisible, scrubbed, seamless: seamlessJoin)
                            let mergedThought = Self.joinThoughtChunks(roundPrefixThought, parsed.thinking)
                            Task { @MainActor [weak self] in
                                guard let self,
                                      self.isGenerating,
                                      !self.isCancelRequested(),
                                      self.activeStreamToken == streamToken else { return }
                                self.streamingThought = mergedThought
                                self.streamingReply = mergedVisible
                                if self.voiceReplyEnabled && parsed.toolCalls.isEmpty && !parsed.hasUnclosedToolCall {
                                    self.voice.feedStreamingSpeech(mergedVisible, finished: false)
                                }
                            }
                        }
                    }
                )
                lastTelemetry = stats
                MochiEngine.recordPerfTelemetry(stats, cacheMB: loadedCacheMB, deepMode: isDeepTurn)
                if stats.wasCancelled {
                    turnAborted = true
                    break
                }
                roundError = stats.errorName
                hitTokenLimit = stats.hitTokenLimit
                roundHitThinkBudget = stats.hitThinkBudget
                if roundHitThinkBudget {
                    hitThinkBudget = true
                }
            } catch {
                modelError = error.localizedDescription
                break
            }

            if roundError == "ContextFull" && !didContextRetry && !isCancelRequested() {
                didContextRetry = true
                modelError = nil
                let tight = MemoryStore.foldedHistory(messages: priorMessages, maxChars: 2_600, minKept: 2)
                let tightPairs = tight.tail.map { ($0.role, MemoryStore.seedContent(for: $0)) }
                _ = try? await engine.syncConversation(
                    convID: targetConvID,
                    lastMessageID: nil,
                    systemPrompt: staticSysPrompt,
                    reasoningEffort: turnEffort,
                    history: tightPairs,
                    forceReset: true
                )
                let actionSummary = turnActionLog.isEmpty ? nil : turnActionLog.joined(separator: "; ")
                let rebuiltBase = PromptBuilder.composeUserTurn(
                    trimmed,
                    characterGrowth: turnGrowth,
                    memoryHits: memHits,
                    associativeRecall: assocHits,
                    somaticLine: effSomaticTail,
                    globalWorkspaceBlock: effWorkspaceBlock,
                    foldedDigest: tight.summary,
                    photoContext: photoSnap,
                    actionLog: actionSummary,
                    deepReasoning: isDeepTurn,
                    includeClock: includeClock
                )
                currentRole = "user"
                currentTurnPrompt = (round == 0) ? rebuiltBase : (rebuiltBase + "\n\n" + currentTurnPrompt)
                continue
            }

            if !roundError.isEmpty {
                modelError = "Engine issue: \(roundError)"
                break
            }

            let rawBuffer = rawBufferLock.withLock { $0 }
            let parsed = StreamParser.parse(rawBuffer, startedInsideThink: thinkingThisRound)
            let cleanVisible = Sanitizer.normalizeHumanTypography(Sanitizer.stripStageActions(parsed.visibleText).text)
            let resolvedVisible = cleanVisible.isEmpty && !parsed.visibleText.isEmpty ? parsed.visibleText : cleanVisible

            if !parsed.thinking.isEmpty {
                let pidRes = pidDampener.update(parsed.thinking)
                pidBudgetMultiplier = pidRes.shouldStop ? 0.0 : min(pidBudgetMultiplier, pidRes.budgetMultiplier)
                combinedThought = Self.joinThoughtChunks(combinedThought, parsed.thinking)
                streamingThought = combinedThought
            }
            if parsed.motionHTML != nil {
                finalMotion = parsed.motionHTML
            }
            if !resolvedVisible.isEmpty {
                accumulatedVisible = Self.joinVisibleChunks(accumulatedVisible, resolvedVisible, seamless: isContinuingMidSentence)
                streamingReply = accumulatedVisible
            }
            isContinuingMidSentence = false

            if isCancelRequested() {
                break
            }

            // Execute parsed tool calls cleanly and feed results back with native "tool" role (preserving KV cache & visible text!).
            if !forceFinalNoTools && !parsed.toolCalls.isEmpty {
                let isLiveObservationOnly = parsed.toolCalls.allSatisfy { call in
                    call.name.lowercased() == "pc" && ["screenshot", "status", "windows"].contains(firstArg(call, keys: ["action", "op", "mode"], allowSingleFallback: true).lowercased())
                }
                let batchSig = parsed.toolCalls.map { call in
                    let sortedArgs = call.arguments.keys.sorted().map { "\($0)=\(call.arguments[$0] ?? "")" }.joined(separator: "&")
                    return "\(call.name.lowercased())(\(sortedArgs))"
                }.joined(separator: "|")
                if !isLiveObservationOnly && !batchSig.isEmpty && batchSig == lastToolBatchSignature {
                    duplicateToolBatchCount += 1
                } else {
                    lastToolBatchSignature = batchSig
                    duplicateToolBatchCount = 0
                }
                if duplicateToolBatchCount >= 2 {
                    forceFinalNoTools = true
                    currentRole = "tool"
                    currentTurnPrompt = "Stopped repeating identical tool call. Summarize your verified findings and answer the user now without calling any more tools."
                    round += 1
                    continue
                }

                // Trajectory-driven escalation (language-independent, no thermal throttling): if Mochi invokes execution or
                // research tools, inject falsification guidance for multi-round exploration.
                let investigative = parsed.toolCalls.contains {
                    ["search_knowledge", "read_knowledge", "web_search", "read_webpage"].contains($0.name.lowercased())
                }
                var justEscalatedDeep = false
                if investigative {
                    if !isDeepTurn {
                        isDeepTurn = true
                        if !deepGuidanceInjected {
                            deepGuidanceInjected = true
                            justEscalatedDeep = true
                        }
                    }
                }

                var toolResultsText: [String] = []
                for call in parsed.toolCalls {
                    if isCancelRequested() { break }
                    let callName = call.name.lowercased()
                    // Evaluate PC mutation permission strictly per call in execution order (blocks web/sandbox->PC breakouts
                    // while allowing direct user PC tasks and batches where PC runs before sandbox tools).
                    let canMutatePC = !taintedByUntrustedWeb && (!taintedByExternalOrSandbox || turnHadDirectPCAction)
                    let result = await executeToolCall(
                        call,
                        allowAutonomousPCMutation: canMutatePC,
                        webTainted: taintedByUntrustedWeb,
                        externalTainted: taintedByExternalOrSandbox
                    )

                    if callName == "pc" {
                        let pcAct = firstArg(call, keys: ["action", "op", "mode"], allowSingleFallback: true).lowercased()
                        if !taintedByExternalOrSandbox && !pcAct.isEmpty && pcAct != "status" {
                            turnHadDirectPCAction = true
                        }
                    } else if ["web_search", "read_webpage"].contains(callName) {
                        taintedByUntrustedWeb = true
                        taintedByExternalOrSandbox = true
                    } else if ["search_knowledge", "read_knowledge"].contains(callName) {
                        taintedByExternalOrSandbox = true
                    }

                    let label = humanToolLabel(call.name)
                    let step = ChatWorkStep(
                        kind: "tool",
                        label: label,
                        detail: String(result.prefix(400))
                    )
                    collectedToolSteps.append(step)
                    activeWorkSteps.append(step)
                    turnActionLog.append("\(call.name): \(String(result.prefix(90)))")
                    toolResultsText.append("[\(call.name)]\n\(result)")
                }
                currentRole = "tool"
                var suffix = "\n\nContinue directly using these verified tool results without repeating what you already told the user."
                if justEscalatedDeep {
                    suffix += " Before locking in your conclusion, consider a contrarian angle, try to falsify your favorite hypothesis with a concrete check, and only after a real check passes on a reusable insight you may save a brief strategy via manage_memory(action=\"save_playbook\", text=...)."
                }
                if duplicateToolBatchCount == 1 {
                    suffix += " You already ran that exact check with the same arguments. Pivot to a genuinely different hypothesis, inspect the error, or wrap up your answer."
                }
                currentTurnPrompt = toolResultsText.joined(separator: "\n\n") + suffix
                round += 1
                continue
            }

            // If thinking exhausted physical headroom with zero visible text, hand off cleanly to non-thinking finalization.
            if roundHitThinkBudget || (hitTokenLimit && resolvedVisible.isEmpty && !parsed.thinking.isEmpty && parsed.toolCalls.isEmpty && !parsed.hasUnclosedToolCall) {
                break
            }

            // Detect mid-sentence token-limit truncation or cut-off tool call and continue seamlessly.
            if hitTokenLimit || parsed.hasUnclosedToolCall {
                if parsed.hasUnclosedToolCall {
                    consecutiveUnclosedToolCalls += 1
                    if consecutiveUnclosedToolCalls >= 3 {
                        forceFinalNoTools = true
                        currentRole = "user"
                        isContinuingMidSentence = false
                        currentTurnPrompt = "The tool call kept getting cut off before </tool_call>. Answer the user directly now without calling tools."
                    } else {
                        currentRole = "user"
                        isContinuingMidSentence = false
                        currentTurnPrompt = "Your previous tool call was cut off before </tool_call>. Retry that action cleanly (for large files, write in smaller chunks using files action=append)."
                    }
                } else {
                    consecutiveUnclosedToolCalls = 0
                    currentRole = "user"
                    isContinuingMidSentence = true
                    currentTurnPrompt = "Continue directly from the exact point where your previous message stopped without repeating earlier text."
                }
                round += 1
                continue
            }
            consecutiveUnclosedToolCalls = 0

            break
        }

        // Finalize directly with a clean KV reset whenever thinking exhausted headroom or zero visible text was produced.
        let needsFinalization = hitThinkBudget || (accumulatedVisible.isEmpty && (!combinedThought.isEmpty || !collectedToolSteps.isEmpty))
        if !isCancelRequested() && !turnAborted && modelError == nil && needsFinalization {
            usedFinalizationFallback = true
            var resetOK = true
            do {
                _ = try await engine.syncConversation(
                    convID: targetConvID,
                    lastMessageID: nil,
                    systemPrompt: staticSysPrompt,
                    reasoningEffort: 0,
                    history: seedPairs,
                    forceReset: true
                )
            } catch {
                modelError = error.localizedDescription
                resetOK = false
            }
            if resetOK {
                let finalPrefixVisible = accumulatedVisible
                let actionSummary = turnActionLog.isEmpty ? "" : ("\n\nCompleted tool checks:\n" + turnActionLog.joined(separator: "\n"))
                let priorVisNote = finalPrefixVisible.isEmpty ? "" : ("\n\nAlready shown to the user earlier in this turn (do not repeat):\n" + String(finalPrefixVisible.suffix(1200)))
                let finalPrompt = "User request:\n\(trimmed)\(actionSummary)\(priorVisNote)\n\nFinish your complete reply to the user directly now in your own voice based on your reasoning notes below:\n" + String(combinedThought.suffix(6000))
                let liveFinalCtx = await engine.currentContextTokens()
                let finalMaxTokens = max(256, activeCtxLimit - liveFinalCtx - 256)
                let finalLock = OSAllocatedUnfairLock(initialState: "")
                let finalSchedLock = OSAllocatedUnfairLock(initialState: false)
                activeStreamToken &+= 1
                let finalStreamToken = activeStreamToken
                defer { activeStreamToken &+= 1 }
                do {
                    let finalStats = try await engine.generate(
                        role: "user",
                        userText: finalPrompt,
                        maxTokens: finalMaxTokens,
                        temperature: temp,
                        topP: topP,
                        minP: minP,
                        presencePenalty: presencePen,
                        logitBias: samplerLogitBias,
                        reasoningEffort: 0,
                        shouldCancel: { [weak self] in
                            self?.isCancelRequested() ?? true
                        },
                        onChunk: { [weak self] chunk in
                            finalLock.withLock { $0 += chunk }
                            let go = finalSchedLock.withLock { s -> Bool in
                                if s { return false }
                                s = true
                                return true
                            }
                            guard go else { return }
                            self?.streamParseQueue.asyncAfter(deadline: .now() + 0.05) { [weak self] in
                                let snap = finalLock.withLock { $0 }
                                finalSchedLock.withLock { $0 = false }
                                let parsed = StreamParser.parse(snap, startedInsideThink: false)
                                let scrubbed = Sanitizer.normalizeHumanTypography(Sanitizer.stripStageActions(parsed.visibleText).text)
                                let mergedFinal = Self.joinVisibleChunks(finalPrefixVisible, scrubbed, seamless: false)
                                Task { @MainActor [weak self] in
                                    guard let self,
                                          self.isGenerating,
                                          !self.isCancelRequested(),
                                          self.activeStreamToken == finalStreamToken else { return }
                                    self.streamingReply = mergedFinal
                                    if self.voiceReplyEnabled && parsed.toolCalls.isEmpty && !parsed.hasUnclosedToolCall {
                                        self.voice.feedStreamingSpeech(mergedFinal, finished: false)
                                    }
                                }
                            }
                        }
                    )
                    lastTelemetry = finalStats
                    if !finalStats.errorName.isEmpty && modelError == nil {
                        modelError = "Engine issue: \(finalStats.errorName)"
                    }
                    let finalRaw = finalLock.withLock { $0 }
                    let parsedFinal = StreamParser.parse(finalRaw, startedInsideThink: false)
                    let cleanFinal = Sanitizer.normalizeHumanTypography(Sanitizer.stripStageActions(parsedFinal.visibleText).text)
                    let resolvedFinal = cleanFinal.isEmpty && !parsedFinal.visibleText.isEmpty ? parsedFinal.visibleText : cleanFinal
                    if !resolvedFinal.isEmpty {
                        accumulatedVisible = Self.joinVisibleChunks(finalPrefixVisible, resolvedFinal, seamless: false)
                        streamingReply = accumulatedVisible
                    }
                    if parsedFinal.motionHTML != nil && finalMotion == nil {
                        finalMotion = parsedFinal.motionHTML
                    }
                } catch {
                    if modelError == nil {
                        modelError = error.localizedDescription
                    }
                }
            }
            engine.invalidateSyncedConversation()
        }

        guard isUnlocked, vaultEpoch == startEpoch else {
            return
        }

        if voiceReplyEnabled && !isCancelRequested() {
            voice.feedStreamingSpeech(accumulatedVisible, finished: true)
        }

        if !accumulatedVisible.isEmpty || !combinedThought.isEmpty {
            let turnDurationS = max(0.1, (Date().timeIntervalSince(turnStartedAt) * 100.0).rounded() / 100.0)
            let assistantMsg = ChatMessage(
                role: "assistant",
                text: accumulatedVisible.isEmpty ? "(stopped)" : accumulatedVisible,
                thought: combinedThought,
                workSteps: collectedToolSteps,
                motionHTML: finalMotion,
                workDurationS: turnDurationS
            )
            var saveConv = conversations.first(where: { $0.id == targetConvID }) ?? conv
            saveConv.messages.append(assistantMsg)
            let asstTurnIdx = max(0, saveConv.messages.count - 1)
            saveConv.updatedAt = MemoryStore.nowUTCString()
            let _ = LivingMind.afterResponse(
                userText: trimmed,
                replyText: assistantMsg.text,
                thoughtText: combinedThought,
                source: "chat",
                convID: targetConvID,
                turnIdx: asstTurnIdx,
                isIdle: false,
                host: hostHeadroom,
                persistUserEntry: false,
                applyImpulse: false,
                provTier: taintedByUntrustedWeb ? "single_web" : nil,
                into: &payload
            )
            var qReplan = LivingMind.loadUnsentThoughts(from: payload)
            if !qReplan.isEmpty {
                let rp = LivingMind.replanUnsentThoughtsOnUserTurn(qReplan, userText: trimmed, isGenerating: false)
                qReplan = rp.queue
                let activeCnt = qReplan.filter {
                    let st = ($0["state"] as? String) ?? ""
                    return st == "pending" || st == "postponed"
                }.count
                act247.updateSnapshotMetadata(activeUnsentCount: activeCnt, now: Date())
                LivingMind.saveUnsentThoughts(qReplan, into: &payload, act247: act247)
            }
            if MemoryStore.looksLikeInjectionOrGaslight(trimmed) {
                _ = MemoryStore.updateIdentityTrustHysteresis(
                    signalDelta: -0.25,
                    flattery: MemoryStore.estimateFlatteryScore(trimmed),
                    verifiedEvidence: false,
                    into: &payload
                )
            } else if taintedByUntrustedWeb {
                _ = MemoryStore.updateIdentityTrustHysteresis(
                    signalDelta: 0.0,
                    flattery: MemoryStore.estimateFlatteryScore(trimmed),
                    verifiedEvidence: false,
                    into: &payload
                )
            } else if !isBanter {
                let flatScore = MemoryStore.estimateFlatteryScore(trimmed)
                let sigDelta: Double = flatScore >= 0.50 ? -0.05 : 0.05
                _ = MemoryStore.updateIdentityTrustHysteresis(
                    signalDelta: sigDelta,
                    flattery: flatScore,
                    verifiedEvidence: false,
                    into: &payload
                )
            }
            saveConversationState(saveConv)
            flushVaultSaveNow()
            if modelError == nil && !isCancelRequested() && !usedFinalizationFallback && !turnAborted && !hitThinkBudget {
                engine.markSynced(convID: targetConvID, lastMessageID: assistantMsg.id)
                injectedGrowthConvID = targetConvID
                injectedGrowthSnap = MemoryStore.characterGrowth(from: payload)
                injectedClockConvID = targetConvID
                if includeClock {
                    injectedClockDayKey = curDateKey
                }
            }
        } else {
            scheduleVaultSave()
        }

        activeStreamToken &+= 1
        streamingReply = ""
        streamingThought = ""
        activeWorkSteps = []
        generatingConvID = nil
        isGenerating = false
        _ = maybeRunBiologicalSleepIfDue(host: hostHeadroom)
    }

    nonisolated private static func joinVisibleChunks(_ existing: String, _ addition: String, seamless: Bool = false) -> String {
        if seamless {
            if existing.isEmpty { return addition }
            if addition.isEmpty { return existing }
            let needsSpace = !(existing.last?.isWhitespace == true || addition.first?.isWhitespace == true || addition.first?.isPunctuation == true)
            return needsSpace ? (existing + " " + addition) : (existing + addition)
        }
        let a = existing.trimmingCharacters(in: .whitespacesAndNewlines)
        let b = addition.trimmingCharacters(in: .whitespacesAndNewlines)
        if a.isEmpty { return b }
        if b.isEmpty { return a }
        if b.hasPrefix(a) { return b }
        if a.hasSuffix(b) { return a }
        return a + "\n\n" + b
    }

    nonisolated private static func joinThoughtChunks(_ existing: String, _ addition: String) -> String {
        let a = existing.trimmingCharacters(in: .whitespacesAndNewlines)
        let b = addition.trimmingCharacters(in: .whitespacesAndNewlines)
        if a.isEmpty { return b }
        if b.isEmpty { return a }
        return a + "\n\n" + b
    }

    public func cancelGeneration() {
        activeStreamToken &+= 1
        setCancelRequested(true)
        voice.stopSpeaking()
    }

    private func humanToolLabel(_ rawName: String) -> String {
        switch rawName {
        case "files", "list_files", "read_file", "write_file", "edit_file", "append_file", "move_file", "delete_file", "search_files":
            return "Workspace file action"
        case "remove_opinion": return "Removed opinion"
        case "self_state", "update_self_traits": return "Updated self state"
        case "manage_memory": return "Managed vault memory"
        case "diary": return "Updated diary"
        case "search_knowledge": return "Offline library lookup"
        case "read_knowledge": return "Read offline article"
        case "recall_memories": return "Vault memory recall"
        case "eval_math": return "Math calculation"
        case "run_js": return "JavaScript sandbox"
        case "pc": return "Detached tool"
        case "remember_note": return "Saved personal note"
        case "track_projects": return "Updated project tracker"
        case "learn_fact": return "Learned new fact"
        case "web_search": return "Web lookup"
        case "read_webpage": return "Read webpage"
        default: return rawName
        }
    }

    // MARK: - Debounced & Race-Safe Encrypted Vault Persistence

    private func saveConversationState(_ conv: ConversationThread) {
        if let idx = conversations.firstIndex(where: { $0.id == conv.id }) {
            conversations[idx] = conv
        } else {
            conversations.insert(conv, at: 0)
        }
        conversations.sort { $0.updatedAt > $1.updatedAt }
        MemoryStore.upsertConversation(conv, into: &payload)
        scheduleVaultSave()
    }

    private func applyExternalVaultReload(_ reloaded: [String: Any], newSignature: VaultDiskSignature?) {
        guard isUnlocked, !isGenerating else { return }
        payload = reloaded
        lastVaultDiskSignature = newSignature
        act247 = ACT247Controller.load(from: reloaded)
        lastEpisodeDayKey = MemoryStore.todayDateKey()
        awakeIdleEnabled = (((reloaded["state"] as? [String: Any])?["life_loop"] as? [String: Any])?["enabled"] as? Bool) ?? true
        conversations = MemoryStore.listConversations(from: reloaded)
        if !conversations.contains(where: { $0.id == activeConvID }) {
            if let first = conversations.first {
                activeConvID = first.id
            } else {
                let created = ConversationThread()
                conversations = [created]
                activeConvID = created.id
                MemoryStore.upsertConversation(created, into: &payload)
            }
        }
        invalidateInjectedTurnContext()
        engine.invalidateSyncedConversation()
    }

    public func reloadVaultIfChangedOnDisk() async {
        guard isUnlocked, !isGenerating, !isUnlocking else { return }
        if saveDebounceTask != nil {
            saveDebounceTask?.cancel()
            saveDebounceTask = nil
            commitVaultSaveNow()
        }
        _ = await saveCommitTask?.value
        guard isUnlocked, !isGenerating, !isUnlocking else { return }
        guard let diskSig = vault.currentDiskSignature(), diskSig != lastVaultDiskSignature else { return }
        let activeVault = self.vault
        let reloaded: [String: Any]
        do {
            reloaded = try await Task.detached(priority: .userInitiated, operation: {
                try activeVault.loadPayload()
            }).value
        } catch {
            Self.vaultLogger.error("Vault reload failed: \(error.localizedDescription, privacy: .public)")
            modelError = "Vault reload failed: \(error.localizedDescription)"
            return
        }
        applyExternalVaultReload(reloaded, newSignature: activeVault.currentDiskSignature())
    }

    public func setAwakeIdleEnabled(_ enabled: Bool) {
        awakeIdleEnabled = enabled
        var stateDict = (payload["state"] as? [String: Any]) ?? [:]
        var loopDict = (stateDict["life_loop"] as? [String: Any]) ?? [:]
        loopDict["enabled"] = enabled
        stateDict["life_loop"] = loopDict
        payload["state"] = stateDict
        scheduleVaultSave()
        if enabled {
            startIdleLoopIfNeeded()
        } else {
            stopIdleLoop()
        }
    }

    private func parseIdleIntervalSec(from payload: [String: Any]) -> Double {
        let rawVal = ((payload["state"] as? [String: Any])?["life_loop"] as? [String: Any])?["interval_sec"]
        let raw: Double
        if let d = rawVal as? Double, d.isFinite {
            raw = d
        } else if let i = rawVal as? Int {
            raw = Double(i)
        } else {
            raw = 300.0
        }
        return max(180.0, raw)
    }

    private func stopIdleLoop() {
        idleTask?.cancel()
        idleTask = nil
    }

    private func startIdleLoopIfNeeded() {
        guard isUnlocked, currentScenePhase == .active, awakeIdleEnabled, idleTask == nil else { return }
        idleTask = Task { @MainActor [weak self] in
            let initialInterval: Double
            if let s = self {
                initialInterval = s.parseIdleIntervalSec(from: s.payload)
            } else {
                return
            }
            let bootDelay = max(90.0, initialInterval)
            try? await Task.sleep(for: .seconds(bootDelay))
            while !Task.isCancelled {
                let nextInterval: Double
                do {
                    guard let s = self else { return }
                    let loopDict = (s.payload["state"] as? [String: Any])?["life_loop"] as? [String: Any]
                    let loopEnabled = s.awakeIdleEnabled && ((loopDict?["enabled"] as? Bool) ?? true)
                    let intervalSec = s.parseIdleIntervalSec(from: s.payload)
                    nextInterval = intervalSec
                    if loopEnabled &&
                        s.isUnlocked &&
                        s.vault.isUnlocked &&
                        s.currentScenePhase == .active &&
                        !s.isGenerating &&
                        !s.isSendingMessage &&
                        s.isModelLoaded &&
                        Date().timeIntervalSince(s.lastUserActivityAt) >= intervalSec {
                        await s.runOneAwakeIdleTick()
                    }
                }
                try? await Task.sleep(for: .seconds(nextInterval))
            }
        }
    }

    private static func topicTokenJaccard(_ a: String, _ b: String) -> Double {
        let ta = MemoryStore.tokenize(a)
        let tb = MemoryStore.tokenize(b)
        guard !ta.isEmpty, !tb.isEmpty else { return 0.0 }
        let union = ta.union(tb).count
        return union > 0 ? Double(ta.intersection(tb).count) / Double(union) : 0.0
    }

    /// Silent background wander: gathers web/ZIM/local excerpts without calling engine.generate,
    /// preserving live Slot-0 KV completely (G-KV3 safe path).
    private func performSilentWanderTick(
        field: LivingMind.NeuromodField,
        bias: ConativeBias,
        now: Date
    ) async -> Bool {
        let allowSeed = !LivingMind.hasActiveDesiresOrProjects(in: payload)
        guard let topic = LivingMind.pickCuriosityTopic(in: payload, recentMessages: activeConversation.messages, allowSeedFallback: allowSeed) else {
            return false
        }
        let tickEpoch = vaultEpoch
        var gatheredSources: [String] = []
        var verifiedFetchedURLs: [String] = []
        var sourceExcerpts: [String] = []
        if webSearchEnabled && WebFetchTool.isOnline {
            let webPack = await WebFetchTool.searchDuckDuckGoInstantWithProvenance(topic)
            if webPack.formattedText.hasPrefix("<<<UNTRUSTED_DATA_WEB_SEARCH>>>") {
                sourceExcerpts.append(webPack.formattedText)
                if !webPack.safeURLs.isEmpty {
                    gatheredSources.append(contentsOf: webPack.safeURLs.prefix(3))
                    let followURL = webPack.safeURLs[0]
                    let pageRes = await WebFetchTool.readWebpage(followURL)
                    if pageRes.hasPrefix("<<<UNTRUSTED_DATA_WEBPAGE ") {
                        verifiedFetchedURLs.append(followURL)
                        sourceExcerpts.append(Self.clipUntrustedWebpageEnvelope(pageRes, maxBodyChars: 1200))
                    }
                    if let second = await WebFetchTool.readSecondDomainExcerpt(from: webPack.safeURLs, excluding: followURL) {
                        verifiedFetchedURLs.append(second.url)
                        sourceExcerpts.append(Self.clipUntrustedWebpageEnvelope(second.excerpt, maxBodyChars: 900))
                    }
                } else {
                    gatheredSources.append("web:ddg")
                }
            }
        }
        if sourceExcerpts.isEmpty && (!zeroZimSoloModeEnabled || !zimArchives.isEmpty) {
            let kPath = knowledgeDirURL.path
            let hits = await Task.detached(priority: .userInitiated) {
                MochiZimBridge.shared().searchQuery(topic, inDirectory: kPath, maxResults: 3)
            }.value
            if !hits.isEmpty {
                sourceExcerpts.append(contentsOf: hits.prefix(3).map { Sanitizer.sanitizeUntrustedExternal("\($0.title): \($0.snippet)") })
                gatheredSources.append(contentsOf: hits.prefix(3).map { "\($0.archiveName):\($0.path)" })
            }
        }
        if sourceExcerpts.isEmpty,
           let snapData = try? JSONSerialization.data(withJSONObject: payload, options: []) {
            let memHits = await Task.detached(priority: .userInitiated) { () -> [MemoryHit] in
                guard let snap = (try? JSONSerialization.jsonObject(with: snapData)) as? [String: Any] else { return [] }
                return MemoryStore.searchMemories(query: topic, in: snap, limit: 3)
            }.value
            if !memHits.isEmpty {
                sourceExcerpts.append(contentsOf: memHits.map(\.text))
                var seenMemSrc: Set<String> = []
                for mh in memHits where seenMemSrc.insert(mh.source).inserted {
                    gatheredSources.append(mh.source)
                    if gatheredSources.count >= 3 { break }
                }
            }
        }
        guard isUnlocked, vault.isUnlocked, vaultEpoch == tickEpoch, currentScenePhase == .active, !isGenerating, !isSendingMessage else {
            return false
        }
        let hasWebSource = gatheredSources.contains(where: { $0.hasPrefix("https://") || $0.hasPrefix("web:") })
        let hasVerifiedWebFetch = !verifiedFetchedURLs.isEmpty
        let provPack = MemoryStore.computeProvenanceTier(
            fetchedURLs: verifiedFetchedURLs,
            offline: !hasVerifiedWebFetch,
            hasVerifiedLocalCheck: false
        )
        let effProvTier = hasVerifiedWebFetch ? provPack.tier : "self_echo"
        let effCap = hasVerifiedWebFetch ? provPack.cap : 0.0
        let srcTag = String(Array(gatheredSources.prefix(3)).joined(separator: ",").prefix(400))
        let citeTag = srcTag.isEmpty ? "inner_reflection" : srcTag
        let receipt = LivingMind.formatIdleReceipt(
            topic: topic,
            sourceExcerpts: sourceExcerpts,
            thought: "",
            reply: "",
            citeTag: citeTag
        ) ?? "Looked up '\(topic.replacingOccurrences(of: "'", with: ""))': queued curiosity thread for deeper check | Finding: open topic pending verified sources [src: \(citeTag)]"
        let wNovelty = sourceExcerpts.isEmpty ? 0.35 : 0.72
        let wDaRPE = sourceExcerpts.isEmpty ? 0.15 : 0.40
        let wTag = min(effCap, LivingMind.computeSynapticTag(daRPE: wDaRPE, neDissonance: 0.0, affectMag: abs(field.valenceEMA), novelty: wNovelty))
        let wTags = srcTag.isEmpty ? "idle_log,wander" : (hasVerifiedWebFetch ? "idle_log,wander,\(effProvTier)" : (hasWebSource ? "idle_log,wander,self_echo" : "idle_log,wander,archive"))
        MemoryStore.appendStreamEntry(
            source: "idle_log",
            text: receipt,
            speaker: "mochi",
            thought: String(format: "silent_wander=1 sources=%d verified_urls=%d", gatheredSources.count, verifiedFetchedURLs.count),
            tags: wTags,
            synapticTag: wTag,
            provTier: effProvTier,
            into: &payload
        )
        if hasVerifiedWebFetch && effProvTier == "multi_domain_web" && wTag > 0.0 {
            _ = MemoryStore.updateIdentityTrustHysteresis(signalDelta: min(0.30, wTag), flattery: 0.0, verifiedEvidence: true, into: &payload, now: now)
            let srcURL = verifiedFetchedURLs.first ?? ""
            for op in MemoryStore.characterGrowth(from: payload).formedOpinions where Self.topicTokenJaccard(op, topic) >= 0.35 {
                let opp = MemoryStore.hasOppositePolarity(op, receipt)
                let llr = opp ? -min(1.0, wTag) : min(0.5, wTag)
                _ = MemoryStore.updateOpinionMetaFJ(opinionText: op, logLR: llr, wEv: min(0.45, wTag), provTier: effProvTier, srcURL: srcURL, lpDelta: wTag, verifiedEvidence: true, now: now, into: &payload)
            }
        }
        var wanderings = (payload["wanderings"] as? [[String: Any]]) ?? []
        wanderings.append([
            "ts": MemoryStore.nowUTCString(),
            "day": MemoryStore.todayDateKey(),
            "topic": topic,
            "query": topic,
            "sources": Array(gatheredSources.prefix(3)),
            "spoke": false,
            "prov_tier": effProvTier,
            "thought": String(format: "silent_wander=1 verified_urls=%d", verifiedFetchedURLs.count),
            "synaptic_tag": wTag,
            "novelty": wNovelty,
            "da_rpe": wDaRPE,
            "summary": String(receipt.prefix(400)),
            "reflection": String(receipt.prefix(400)),
        ])
        payload["wanderings"] = Array(wanderings.suffix(2000))
        var q = LivingMind.loadUnsentThoughts(from: payload)
        q = LivingMind.enqueueUnsentThought(q, topic: topic, summary: String(receipt.prefix(300)), lpDelta: wTag, noveltyVsChat: wNovelty, zeigarnik: bias.topZeigarnik, provTier: effProvTier, sourceOrigin: "wander", state: "pending", now: now)
        let activeCnt = q.filter { let st = ($0["state"] as? String) ?? ""; return st == "pending" || st == "postponed" }.count
        act247.updateSnapshotMetadata(lastAction: "wander", lastLP: wTag, activeUnsentCount: activeCnt, now: now)
        LivingMind.saveUnsentThoughts(q, into: &payload, act247: act247, now: now)
        scheduleVaultSave()
        return true
    }

    private func runOneAwakeIdleTick() async {
        guard isUnlocked, vault.isUnlocked, currentScenePhase == .active, !isGenerating, !isSendingMessage, isModelLoaded else {
            return
        }
        let effHost = LivingMind.HostInteroception(
            thermalNominal: ProcessInfo.processInfo.thermalState != .critical
        )
        let field = LivingMind.loadField(from: payload, host: effHost)
        let bias = ConativeDesireEngine.load(from: payload).peekBias()
        let cal = Calendar.current
        let now = Date()
        let todayKey = MemoryStore.todayDateKey()
        let idleSnapConv = activeConversation
        var wroteIdleEpisode = false
        if !lastEpisodeDayKey.isEmpty && lastEpisodeDayKey != todayKey {
            wroteIdleEpisode = MemoryStore.recordSessionEpisode(for: idleSnapConv, reason: "day_rollover", day: lastEpisodeDayKey, into: &payload) || wroteIdleEpisode
        }
        lastEpisodeDayKey = todayKey
        wroteIdleEpisode = MemoryStore.recordSessionEpisode(for: idleSnapConv, reason: "wind_down", into: &payload) || wroteIdleEpisode
        if wroteIdleEpisode {
            scheduleVaultSave()
        }
        let hourOfDay = Double(cal.component(.hour, from: now)) + Double(cal.component(.minute, from: now)) / 60.0
        let tH = now.timeIntervalSince1970 / 3600.0
        let tempC = (ProcessInfo.processInfo.thermalState == .critical) ? 95.0 : 40.0
        let batteryPct = readBatteryPct()
        let replied = userRepliedSinceLastIdle
        userRepliedSinceLastIdle = false
        let prevACT = act247

        let decision = act247.decideTick(
            tH: tH,
            hourOfDay: hourOfDay,
            wanting: bias.topWanting,
            tension: bias.topZeigarnik,
            lpEMA: max(0.0, bias.foragingPull),
            surprise: max(0.0, field.ne - 0.3),
            ado: field.ado,
            tempC: tempC,
            batteryPct: batteryPct,
            userRepliedSinceLast: replied,
            userActiveChat: isGenerating
        )

        switch decision.action {
        case "SLEEP_CONSOLIDATE":
            if maybeRunBiologicalSleepIfDue(host: effHost) {
                ACT247Controller.save(act247, into: &payload)
                flushVaultSaveNow()
            } else {
                act247 = prevACT
                if replied { userRepliedSinceLastIdle = true }
            }

        case "DMN_INNER_DRIFT":
            let allowSeed = !LivingMind.hasActiveDesiresOrProjects(in: payload)
            guard let topic = LivingMind.pickCuriosityTopic(in: payload, recentMessages: activeConversation.messages, allowSeedFallback: allowSeed) else {
                act247 = prevACT
                if replied { userRepliedSinceLastIdle = true }
                return
            }
            let relatedHits = MemoryStore.searchMemories(query: topic, in: payload, limit: 3)
            let related = relatedHits
                .map { "[\($0.source)] \(String($0.text.prefix(120)))" }
                .joined(separator: " | ")
            let topScore = relatedHits.first?.score ?? 0.0
            let driftNovelty = max(0.20, min(0.95, 1.0 - min(0.80, topScore * 0.40)))
            let driftTag = LivingMind.computeSynapticTag(affectMag: abs(field.valenceEMA), novelty: driftNovelty)
            let pendingCount = MemoryStore.listPendingReflections(from: payload, status: "pending", limit: 20).count
            let pendingNote = pendingCount > 0 ? " (\(pendingCount) deferred reflection(s) awaiting taint-free review)" : ""
            let driftSrc = relatedHits.isEmpty ? "local_thread" : Array(Set(relatedHits.map(\.source))).sorted().joined(separator: ",")
            let driftBody = (related.isEmpty
                ? "Open curiosity thread queued for deeper lookup: \(topic)"
                : "Connected '\(topic)' with \(relatedHits.count) saved memory link(s): \(related)") + pendingNote
            let driftReflection = LivingMind.formatIdleReceipt(
                topic: topic,
                sourceExcerpts: relatedHits.map(\.text),
                thought: driftBody,
                reply: driftBody,
                citeTag: driftSrc
            ) ?? "\(driftBody) [src: \(driftSrc)]"
            let driftThought = String(format: "dmn_links=%d novelty=%.2f pending_reflections=%d", relatedHits.count, driftNovelty, pendingCount)
            var driftWanderings = (payload["wanderings"] as? [[String: Any]]) ?? []
            driftWanderings.append([
                "ts": MemoryStore.nowUTCString(),
                "day": MemoryStore.todayDateKey(),
                "topic": topic,
                "query": topic,
                "sources": relatedHits.map(\.source),
                "spoke": false,
                "prov_tier": "self_echo",
                "thought": driftThought,
                "synaptic_tag": driftTag,
                "novelty": driftNovelty,
                "da_rpe": 0.0,
                "summary": driftReflection,
                "reflection": driftReflection,
            ])
            payload["wanderings"] = Array(driftWanderings.suffix(2000))
            MemoryStore.appendStreamEntry(
                source: "idle_log",
                text: driftReflection,
                speaker: "mochi",
                thought: driftThought,
                tags: "idle_log,dmn_inner_drift",
                synapticTag: driftTag,
                provTier: "self_echo",
                into: &payload
            )
            var dmnUnsent = LivingMind.loadUnsentThoughts(from: payload)
            dmnUnsent = LivingMind.enqueueUnsentThought(
                dmnUnsent,
                topic: topic,
                summary: String(driftReflection.prefix(300)),
                lpDelta: 0.0,
                noveltyVsChat: driftNovelty,
                zeigarnik: bias.topZeigarnik,
                provTier: "self_echo",
                sourceOrigin: "dmn_inner_drift",
                state: "pending",
                now: now
            )
            let dmnActiveCount = dmnUnsent.filter {
                let st = ($0["state"] as? String) ?? ""
                return st == "pending" || st == "postponed"
            }.count
            act247.updateSnapshotMetadata(lastAction: "dmn_inner_drift", lastLP: 0.0, activeUnsentCount: dmnActiveCount, now: now)
            LivingMind.saveUnsentThoughts(dmnUnsent, into: &payload, act247: act247)
            scheduleVaultSave()

        case "WANDER":
            let wandered = await performSilentWanderTick(field: field, bias: bias, now: now)
            if !wandered {
                act247 = prevACT
                if replied { userRepliedSinceLastIdle = true }
            }

        case "INITIATE_SPEAK":
            guard currentScenePhase == .active, !isGenerating, !isSendingMessage, isModelLoaded else {
                act247 = prevACT
                if replied { userRepliedSinceLastIdle = true }
                return
            }
            var selectedUnsentTopic: String? = nil
            var spokenUnsentQueue: [[String: Any]]? = nil
            if prevACT.unansweredStreak >= 1 {
                var qGate = LivingMind.loadUnsentThoughts(from: payload)
                let gate = LivingMind.selectNextUnsentThoughtToSpeak(
                    &qGate,
                    unansweredStreak: prevACT.unansweredStreak,
                    userRecencyS: max(0.0, now.timeIntervalSince(lastUserActivityAt)),
                    localHour: hourOfDay,
                    quietHours: false,
                    postBootElapsedS: 999.0,
                    now: now
                )
                guard let gIdx = gate.index else {
                    act247 = prevACT
                    let wandered = await performSilentWanderTick(field: field, bias: bias, now: now)
                    if !wandered && replied { userRepliedSinceLastIdle = true }
                    return
                }
                let gateTopic = ((qGate[gIdx]["topic"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                if !gateTopic.isEmpty {
                    selectedUnsentTopic = gateTopic
                    spokenUnsentQueue = qGate
                }
            }
            let allowSeed = !LivingMind.hasActiveDesiresOrProjects(in: payload)
            guard let topic = selectedUnsentTopic ?? LivingMind.pickCuriosityTopic(in: payload, recentMessages: activeConversation.messages, allowSeedFallback: allowSeed) else {
                act247 = prevACT
                if replied { userRepliedSinceLastIdle = true }
                return
            }
            let idleStartedAt = Date()
            var gatheredSources: [String] = []
            var verifiedFetchedURLs: [String] = []
            var gatheredSourceExcerpts: [String] = []
            var gatheredContext = ""
            if webSearchEnabled && WebFetchTool.isOnline {
                let webPack = await WebFetchTool.searchDuckDuckGoInstantWithProvenance(topic)
                if webPack.formattedText.hasPrefix("<<<UNTRUSTED_DATA_WEB_SEARCH>>>") {
                    gatheredContext = webPack.formattedText
                    gatheredSourceExcerpts.append(webPack.formattedText)
                    if !webPack.safeURLs.isEmpty {
                        gatheredSources.append(contentsOf: webPack.safeURLs.prefix(3))
                        let followURL = webPack.safeURLs[0]
                        let pageRes = await WebFetchTool.readWebpage(followURL)
                        if pageRes.hasPrefix("<<<UNTRUSTED_DATA_WEBPAGE ") {
                            verifiedFetchedURLs.append(followURL)
                            let boundedPage = Self.clipUntrustedWebpageEnvelope(pageRes, maxBodyChars: 1800)
                            gatheredContext += "\n\nFollow-up page excerpt:\n\(boundedPage)"
                            gatheredSourceExcerpts.append(boundedPage)
                        }
                        if let second = await WebFetchTool.readSecondDomainExcerpt(from: webPack.safeURLs, excluding: followURL) {
                            verifiedFetchedURLs.append(second.url)
                            let boundedSecond = Self.clipUntrustedWebpageEnvelope(second.excerpt, maxBodyChars: 1200)
                            gatheredContext += "\n\nSecond-domain corroboration:\n\(boundedSecond)"
                            gatheredSourceExcerpts.append(boundedSecond)
                        }
                    } else {
                        gatheredSources.append("web:ddg")
                    }
                }
            }
            let hasWebSource = gatheredSources.contains(where: { $0.hasPrefix("https://") || $0.hasPrefix("web:") })
            let hasUntrustedIdleNotes = gatheredContext.contains("<<<UNTRUSTED_DATA_")
            if gatheredContext.isEmpty && (!zeroZimSoloModeEnabled || !zimArchives.isEmpty) {
                let kPath = knowledgeDirURL.path
                let hits = await Task.detached(priority: .userInitiated) {
                    MochiZimBridge.shared().searchQuery(topic, inDirectory: kPath, maxResults: 3)
                }.value
                if !hits.isEmpty {
                    let body = hits.map { "[\($0.archiveName) | path=\($0.path)] \($0.title): \($0.snippet)" }.joined(separator: "\n")
                    gatheredContext = "<<<UNTRUSTED_DATA_ZIM>>>\n\(Sanitizer.sanitizeUntrustedExternal(body))\n<<<END_UNTRUSTED_DATA_ZIM>>>"
                    gatheredSourceExcerpts.append(contentsOf: hits.prefix(3).map { Sanitizer.sanitizeUntrustedExternal("\($0.title): \($0.snippet)") })
                    gatheredSources.append(contentsOf: hits.prefix(3).map { "\($0.archiveName):\($0.path)" })
                }
            }
            if gatheredContext.isEmpty,
               let snapData = try? JSONSerialization.data(withJSONObject: payload, options: []) {
                let memHits = await Task.detached(priority: .userInitiated) { () -> [MemoryHit] in
                    guard let snap = (try? JSONSerialization.jsonObject(with: snapData)) as? [String: Any] else {
                        return []
                    }
                    return MemoryStore.searchMemories(query: topic, in: snap, limit: 4)
                }.value
                if !memHits.isEmpty {
                    gatheredContext = memHits.map { "[\($0.source)] \($0.text)" }.joined(separator: "\n")
                    gatheredSourceExcerpts.append(contentsOf: memHits.map(\.text))
                    var seenMemSrc: Set<String> = []
                    for mh in memHits where seenMemSrc.insert(mh.source).inserted {
                        gatheredSources.append(mh.source)
                        if gatheredSources.count >= 3 { break }
                    }
                }
            }

            guard !Task.isCancelled, currentScenePhase == .active, !isGenerating, !isSendingMessage, isModelLoaded else {
                act247 = prevACT
                if replied { userRepliedSinceLastIdle = true }
                return
            }
            let tickEpoch = vaultEpoch
            let targetConvID = activeConversation.id
            let priorMessages = activeConversation.messages
            let folded = MemoryStore.foldedHistory(messages: priorMessages)
            let seedPairs = folded.tail.map { ($0.role, MemoryStore.seedContent(for: $0)) }
            let staticSysPrompt = buildActiveStaticSystemPrompt()

            isGenerating = true
            isIdleGenerating = true
            generatingConvID = targetConvID
            setCancelRequested(false)
            defer {
                if vaultEpoch == tickEpoch {
                    generatingConvID = nil
                    isIdleGenerating = false
                    isGenerating = false
                }
            }

            let preIdleCtx = await engine.currentContextTokens()
            let preIdleLimit = await engine.currentContextLimit()
            let idleForceReset = preIdleCtx >= Int(Double(preIdleLimit) * 0.72)
            let idleDidReset = (try? await engine.syncConversation(
                convID: targetConvID,
                lastMessageID: idleForceReset ? nil : priorMessages.last?.id,
                systemPrompt: staticSysPrompt,
                reasoningEffort: defaultReasoningEffort,
                history: seedPairs,
                forceReset: idleForceReset
            )) ?? false
            if vaultEpoch == tickEpoch && (idleForceReset || idleDidReset) {
                invalidateInjectedTurnContext()
            }

            let idleCtx = await engine.currentContextTokens()
            let idleCtxLimit = await engine.currentContextLimit()
            let idleMaxTokens = min(512, max(128, idleCtxLimit - idleCtx - 256))

            guard isUnlocked, vaultEpoch == tickEpoch, !isCancelRequested() else {
                if vaultEpoch == tickEpoch {
                    act247 = prevACT
                    if replied { userRepliedSinceLastIdle = true }
                }
                return
            }

            let contextSection = gatheredContext.isEmpty ? "" : "\n\nNotes gathered:\n\(gatheredContext)"
            let idlePrompt = "[Autonomous idle check-in] You had a quiet moment and got curious about: \(topic).\(contextSection)\nShare one brief, natural, genuine thought in your own voice (no stage directions, no status jargon, do not invoke tools or emit <tool_call> tags)."

            let rawLock = OSAllocatedUnfairLock(initialState: "")
            let stats: EngineTelemetry
            do {
                stats = try await engine.generate(
                    role: "user",
                    userText: idlePrompt,
                    maxTokens: idleMaxTokens,
                    temperature: 0.72,
                    topP: 0.95,
                    minP: 0.05,
                    presencePenalty: 0.25,
                    reasoningEffort: defaultReasoningEffort,
                    shouldCancel: { [weak self] in
                        self?.isCancelRequested() ?? true
                    },
                    onChunk: { chunk in
                        rawLock.withLock { $0 += chunk }
                    }
                )
                if vaultEpoch == tickEpoch {
                    lastTelemetry = stats
                }
            } catch {
                if vaultEpoch == tickEpoch {
                    act247 = prevACT
                    if replied { userRepliedSinceLastIdle = true }
                }
                return
            }
            guard isUnlocked,
                  vaultEpoch == tickEpoch,
                  !isCancelRequested(),
                  ProcessInfo.processInfo.thermalState != .critical,
                  stats.errorName.isEmpty,
                  !stats.hitThinkBudget,
                  !stats.wasCancelled else {
                if vaultEpoch == tickEpoch {
                    if !stats.errorName.isEmpty || stats.hitThinkBudget || stats.wasCancelled || hasUntrustedIdleNotes {
                        engine.invalidateSyncedConversation()
                        invalidateInjectedTurnContext()
                    }
                    act247 = prevACT
                    if replied { userRepliedSinceLastIdle = true }
                }
                return
            }

            let raw = rawLock.withLock { $0 }
            let parsed = StreamParser.parse(raw, startedInsideThink: defaultReasoningEffort != 0)
            let noToolCalls = parsed.visibleText
                .replacingOccurrences(of: "(?is)<tool_call\\b[^>]*>.*?</tool_call>", with: "", options: .regularExpression)
                .replacingOccurrences(of: "(?is)<tool_call\\b.*$", with: "", options: .regularExpression)
                .replacingOccurrences(of: "(?i)</?tool_call\\b[^>]*>", with: "", options: .regularExpression)
            let cleanReply = Sanitizer.normalizeHumanTypography(Sanitizer.stripStageActions(noToolCalls).text)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !cleanReply.isEmpty else {
                let quietSrcTag = String(Array(gatheredSources.prefix(3)).joined(separator: ",").prefix(400))
                let quietCite = quietSrcTag.isEmpty ? "inner_reflection" : quietSrcTag
                if let quietReceipt = LivingMind.formatIdleReceipt(
                    topic: topic,
                    sourceExcerpts: gatheredSourceExcerpts,
                    thought: parsed.thinking,
                    reply: "",
                    citeTag: quietCite
                ) {
                    let qHasVerified = !verifiedFetchedURLs.isEmpty
                    let qProvPack = MemoryStore.computeProvenanceTier(fetchedURLs: verifiedFetchedURLs, offline: !qHasVerified, hasVerifiedLocalCheck: false)
                    let qProvTier = qHasVerified ? qProvPack.tier : "self_echo"
                    let qCap = qHasVerified ? qProvPack.cap : 0.0
                    let qTag = min(qCap, LivingMind.computeSynapticTag(daRPE: 0.25, neDissonance: 0.0, affectMag: abs(field.valenceEMA), novelty: 0.55))
                    MemoryStore.appendStreamEntry(source: "idle_log", text: quietReceipt, speaker: "mochi", thought: String(parsed.thinking.prefix(600)), tags: qHasVerified ? "idle_log,wander,\(qProvTier)" : "idle_log,wander,self_echo", synapticTag: qTag, provTier: qProvTier, into: &payload)
                    var qWanderings = (payload["wanderings"] as? [[String: Any]]) ?? []
                    qWanderings.append(["ts": MemoryStore.nowUTCString(), "day": MemoryStore.todayDateKey(), "topic": topic, "query": topic, "sources": Array(gatheredSources.prefix(3)), "spoke": false, "prov_tier": qProvTier, "thought": String(parsed.thinking.prefix(600)), "synaptic_tag": qTag, "novelty": 0.55, "da_rpe": 0.25, "summary": String(quietReceipt.prefix(400)), "reflection": String(quietReceipt.prefix(400))])
                    payload["wanderings"] = Array(qWanderings.suffix(2000))
                    var qUnsent = LivingMind.loadUnsentThoughts(from: payload)
                    qUnsent = LivingMind.enqueueUnsentThought(qUnsent, topic: topic, summary: String(quietReceipt.prefix(300)), lpDelta: qTag, noveltyVsChat: 0.55, zeigarnik: bias.topZeigarnik, provTier: qProvTier, sourceOrigin: "wander", state: "pending", now: Date())
                    let qActive = qUnsent.filter { let st = ($0["state"] as? String) ?? ""; return st == "pending" || st == "postponed" }.count
                    act247.updateSnapshotMetadata(lastAction: "wander", lastLP: qTag, activeUnsentCount: qActive, now: Date())
                    LivingMind.saveUnsentThoughts(qUnsent, into: &payload, act247: act247, now: Date())
                    flushVaultSaveNow()
                } else {
                    act247 = prevACT
                    if replied { userRepliedSinceLastIdle = true }
                }
                if hasUntrustedIdleNotes {
                    engine.invalidateSyncedConversation()
                    invalidateInjectedTurnContext()
                }
                return
            }

            let idleDurationS = max(0.1, (Date().timeIntervalSince(idleStartedAt) * 100.0).rounded() / 100.0)
            let assistantMsg = ChatMessage(
                role: "assistant",
                text: cleanReply,
                thought: parsed.thinking,
                workDurationS: idleDurationS
            )
            var saveConv = conversations.first(where: { $0.id == targetConvID }) ?? activeConversation
            saveConv.messages.append(assistantMsg)
            let asstTurnIdx = max(0, saveConv.messages.count - 1)
            saveConv.updatedAt = MemoryStore.nowUTCString()
            saveConversationState(saveConv)

            let hasVerifiedWebFetch = !verifiedFetchedURLs.isEmpty
            let provPack = MemoryStore.computeProvenanceTier(
                fetchedURLs: verifiedFetchedURLs,
                offline: !hasVerifiedWebFetch,
                hasVerifiedLocalCheck: false
            )
            let effIdleProvTier = hasVerifiedWebFetch ? provPack.tier : "self_echo"
            let effIdleCap = hasVerifiedWebFetch ? provPack.cap : 0.0
            let srcTag = String(Array(gatheredSources.prefix(3)).joined(separator: ",").prefix(400))
            let citeTag = srcTag.isEmpty ? "inner_reflection" : srcTag
            let idleTags = srcTag.isEmpty
                ? "idle_log,wander"
                : (hasVerifiedWebFetch ? "idle_log,wander,\(effIdleProvTier)" : (hasWebSource ? "idle_log,wander,self_echo" : "idle_log,wander,archive"))
            let lmRes = LivingMind.afterResponse(
                userText: "[idle wander] \(topic)",
                replyText: cleanReply,
                thoughtText: parsed.thinking,
                source: "idle_log",
                convID: saveConv.id,
                turnIdx: asstTurnIdx,
                tags: idleTags,
                isIdle: true,
                eventKind: "web_discovery",
                host: effHost,
                persistUserEntry: false,
                provTier: effIdleProvTier,
                into: &payload
            )
            if let eid = lmRes.entryIDs.last,
               var stream = payload["autobiographical_stream"] as? [[String: Any]],
               let sIdx = stream.lastIndex(where: { ($0["id"] as? Int) == eid }) {
                if let fmt = LivingMind.formatIdleReceipt(
                    topic: topic,
                    sourceExcerpts: gatheredSourceExcerpts,
                    thought: parsed.thinking,
                    reply: cleanReply,
                    citeTag: citeTag
                ) {
                    stream[sIdx]["text"] = String(fmt.prefix(16_384))
                } else if !((stream[sIdx]["text"] as? String) ?? "").contains("[src:") {
                    let curText = (stream[sIdx]["text"] as? String) ?? ""
                    stream[sIdx]["text"] = String("\(curText) [src: \(citeTag)]".prefix(16_384))
                }
                payload["autobiographical_stream"] = stream
            }
            _ = MemoryStore.manageDiary(
                action: "append",
                date: MemoryStore.todayDateKey(),
                entry: "[\(topic)] \(String(cleanReply.prefix(400)))",
                into: &payload
            )
            var wanderings = (payload["wanderings"] as? [[String: Any]]) ?? []
            wanderings.append([
                "ts": MemoryStore.nowUTCString(),
                "day": MemoryStore.todayDateKey(),
                "topic": topic,
                "query": topic,
                "sources": Array(gatheredSources.prefix(3)),
                "spoke": true,
                "prov_tier": effIdleProvTier,
                "thought": String(parsed.thinking.prefix(600)),
                "synaptic_tag": min(effIdleCap, lmRes.synapticTag),
                "novelty": 0.75,
                "da_rpe": 0.35,
                "summary": String(cleanReply.prefix(400)),
                "reflection": String(cleanReply.prefix(400)),
            ])
            if wanderings.count > 2000 {
                wanderings = Array(wanderings.suffix(2000))
            }
            payload["wanderings"] = wanderings
            var initUnsent = spokenUnsentQueue ?? LivingMind.loadUnsentThoughts(from: payload)
            if spokenUnsentQueue == nil {
                initUnsent = LivingMind.enqueueUnsentThought(
                    initUnsent,
                    topic: topic,
                    summary: String(cleanReply.prefix(300)),
                    lpDelta: min(effIdleCap, lmRes.synapticTag),
                    noveltyVsChat: 0.75,
                    zeigarnik: bias.topZeigarnik,
                    provTier: effIdleProvTier,
                    sourceOrigin: "wander",
                    state: "spoken",
                    now: Date()
                )
            }
            let initActiveCount = initUnsent.filter {
                let st = ($0["state"] as? String) ?? ""
                return st == "pending" || st == "postponed"
            }.count
            act247.updateSnapshotMetadata(lastAction: "say", lastLP: min(effIdleCap, lmRes.synapticTag), activeUnsentCount: initActiveCount, now: Date())
            LivingMind.saveUnsentThoughts(initUnsent, into: &payload, act247: act247)
            if hasUntrustedIdleNotes {
                // Isolate untrusted web/ZIM prompt wrappers from live KV: reseed from clean saved conversation next turn.
                engine.invalidateSyncedConversation()
                invalidateInjectedTurnContext()
            } else {
                engine.markSynced(convID: saveConv.id, lastMessageID: assistantMsg.id)
            }
            flushVaultSaveNow()

        default:
            ACT247Controller.save(act247, into: &payload)
            scheduleVaultSave()
            break
        }
    }

    @discardableResult
    public func maybeRunBiologicalSleepIfDue(host: LivingMind.HostInteroception? = nil) -> Bool {
        guard isUnlocked, vault.isUnlocked, !isGenerating else { return false }
        let effHost = host ?? LivingMind.HostInteroception(
            thermalNominal: ProcessInfo.processInfo.thermalState != .critical
        )
        guard effHost.hasSleepHeadroom() else { return false }
        let field = LivingMind.loadField(from: payload, host: effHost)
        guard field.ado >= LivingMind.defaultSleepThreshold else { return false }
        let res = LivingMind.runBiologicalSleep(into: &payload, host: effHost)
        guard (res["ok"] as? Bool) == true, (res["deferred"] as? Bool) != true else {
            return false
        }
        flushVaultSaveNow()
        return true
    }

    private func flushVaultSaveNow() {
        guard isUnlocked, vault.isUnlocked else { return }
        saveDebounceTask?.cancel()
        saveDebounceTask = nil
        commitVaultSaveNow()
    }

    private func scheduleVaultSave() {
        guard vault.isUnlocked else { return }
        saveDebounceTask?.cancel()
        saveDebounceTask = Task { @MainActor [weak self] in
            try? await Task.sleep(for: .milliseconds(1200))
            guard let self, !Task.isCancelled else { return }
            self.saveDebounceTask = nil
            self.commitVaultSaveNow()
        }
    }

    private func commitVaultSaveNow() {
        let activeVault = self.vault
        guard activeVault.isUnlocked else { return }
        let snapData: Data
        do {
            snapData = try JSONSerialization.data(withJSONObject: payload, options: [])
        } catch {
            Self.vaultLogger.error("Vault serialization failed: \(error.localizedDescription, privacy: .public)")
            modelError = "Vault serialization failed: \(error.localizedDescription)"
            return
        }
        let saveEpoch = vaultEpoch
        let prevCommit = saveCommitTask
        let box = WeakAppStateBox(self)
        saveCommitTask = Task.detached(priority: .utility) {
            _ = await prevCommit?.value
            // Read lastVaultDiskSignature AFTER prevCommit finishes so consecutive saves never look like external writes,
            // and never await saveCommitTask from inside itself.
            let expectedSig = await MainActor.run { box.value?.lastVaultDiskSignature }
            if let exp = expectedSig,
               let liveSig = activeVault.currentDiskSignature(),
               liveSig != exp {
                do {
                    let reloaded = try activeVault.loadPayload()
                    let reloadedSig = activeVault.currentDiskSignature()
                    await MainActor.run {
                        guard let s = box.value, s.vaultEpoch == saveEpoch else { return }
                        s.modelError = "Vault updated externally over USB; reloaded latest copy."
                        s.applyExternalVaultReload(reloaded, newSignature: reloadedSig)
                    }
                } catch {
                    Self.vaultLogger.error("External vault reload failed: \(error.localizedDescription, privacy: .public)")
                    await MainActor.run {
                        guard let s = box.value, s.vaultEpoch == saveEpoch else { return }
                        s.modelError = "Vault reload failed: \(error.localizedDescription)"
                    }
                }
                return
            }
            do {
                try activeVault.saveJSONData(snapData)
                let savedSig = activeVault.currentDiskSignature()
                await MainActor.run {
                    guard let s = box.value, s.vaultEpoch == saveEpoch else { return }
                    s.lastVaultDiskSignature = savedSig
                }
            } catch {
                Self.vaultLogger.error("Vault save failed: \(error.localizedDescription, privacy: .public)")
                await MainActor.run {
                    guard let s = box.value, s.vaultEpoch == saveEpoch else { return }
                    s.modelError = "Vault save failed: \(error.localizedDescription)"
                }
            }
        }
    }

    // MARK: - Tool Dispatcher

    private func firstArg(_ call: ParsedToolCall, keys: [String], allowSingleFallback: Bool = true, trim: Bool = true) -> String {
        for key in keys {
            if let hit = call.arguments.first(where: { $0.key.caseInsensitiveCompare(key) == .orderedSame }) {
                let val = trim ? hit.value.trimmingCharacters(in: .whitespacesAndNewlines) : hit.value
                if !val.isEmpty { return val }
            }
        }
        if allowSingleFallback && call.arguments.count == 1, let sole = call.arguments.values.first {
            let val = trim ? sole.trimmingCharacters(in: .whitespacesAndNewlines) : sole
            if !val.isEmpty { return val }
        }
        return ""
    }

    private func executeToolCall(
        _ call: ParsedToolCall,
        allowAutonomousPCMutation: Bool = false,
        webTainted: Bool = false,
        externalTainted: Bool = false
    ) async -> String {
        let anyExternalTaint = webTainted || externalTainted
        let name = call.name.lowercased()
        switch name {
        case "files", "list_files", "read_file", "write_file", "edit_file", "append_file", "move_file", "delete_file", "search_files":
            return await executeFileTool(toolName: name, call: call, webTainted: anyExternalTaint)

        case "remove_opinion":
            let value = firstArg(call, keys: ["opinion", "value", "text", "match", "query"], allowSingleFallback: true)
            let idxStr = firstArg(call, keys: ["index", "idx"], allowSingleFallback: false)
            let cleanIdx = idxStr.trimmingCharacters(in: CharacterSet(charactersIn: "# "))
            let valLow = value.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if cleanIdx == "0" || valLow == "#0" || valLow == "0" {
                return "Invalid index '#0'; indices are 1-based starting at '#1'."
            }
            if anyExternalTaint {
                if MemoryStore.isWildcardOpinionToken(valLow) {
                    return "Wildcard remove_opinion blocked while external web/tool taint is active."
                }
                let refID = MemoryStore.appendPendingReflection(
                    tool: "remove_opinion",
                    action: "remove",
                    summary: "Deferred opinion removal after untrusted external content: \(value.isEmpty ? cleanIdx : String(value.prefix(120)))",
                    arguments: call.arguments,
                    provTier: "single_web",
                    into: &payload
                )
                scheduleVaultSave()
                return "Deferred remove_opinion to pending_reflections (\(refID)) because this turn contains untrusted external content. Review on a taint-free turn."
            }
            let idx = Int(cleanIdx)
            let msg = MemoryStore.manageSelfState(
                action: "remove",
                field: "opinion",
                value: value,
                index: idx,
                provTier: "user_turn",
                externalTainted: false,
                into: &payload
            )
            let isNoOpOrErr = msg.hasPrefix("Could not find")
                || msg.hasPrefix("Specify ")
                || msg.hasPrefix("Invalid ")
            if !isNoOpOrErr {
                scheduleVaultSave()
            }
            return msg

        case "self_state":
            let rawAction = firstArg(call, keys: ["action", "op", "mode"], allowSingleFallback: true)
            let lowerAction = rawAction.lowercased()
            let effAction = (lowerAction == "delete_opinion") ? "remove" : (rawAction.isEmpty ? "inspect" : rawAction)
            let rawField = firstArg(call, keys: ["field", "target", "type"], allowSingleFallback: false)
            let effField = (lowerAction == "delete_opinion" && rawField.isEmpty) ? "opinion" : rawField
            let value = firstArg(call, keys: ["value", "text", "trait", "opinion", "style_note", "appearance"], allowSingleFallback: false)
            let oldValue = firstArg(call, keys: ["old_value", "old", "match", "query"], allowSingleFallback: false)
            let idxStr = firstArg(call, keys: ["index", "idx"], allowSingleFallback: false)
            let idx = Int(idxStr.trimmingCharacters(in: CharacterSet(charactersIn: "# ")))
            let effLower = effAction.lowercased()
            let isMutating = !["inspect", "list", "show", ""].contains(effLower)
            if anyExternalTaint && isMutating {
                if (effLower == "remove" || effLower == "delete")
                    && effField.lowercased().contains("opinion")
                    && (MemoryStore.isWildcardOpinionToken(oldValue) || MemoryStore.isWildcardOpinionToken(value)) {
                    return "Wildcard remove_opinion blocked while external web/tool taint is active."
                }
                let refID = MemoryStore.appendPendingReflection(
                    tool: "self_state",
                    action: effLower,
                    summary: "Deferred self_state(\(effLower), \(effField)) after untrusted external content: \(String(value.prefix(120)))",
                    arguments: call.arguments,
                    provTier: "single_web",
                    into: &payload
                )
                scheduleVaultSave()
                return "Deferred self_state(\(effAction)) to pending_reflections (\(refID)) because this turn contains untrusted external content. Review on a taint-free turn."
            }
            let msg = MemoryStore.manageSelfState(
                action: effAction,
                field: effField,
                value: value,
                index: idx,
                oldValue: oldValue,
                provTier: "user_turn",
                externalTainted: false,
                into: &payload
            )
            let isNoOpOrErr = msg.hasPrefix("Already present")
                || msg.hasPrefix("Could not find")
                || msg.hasPrefix("Specify ")
                || msg.hasPrefix("Unknown ")
                || msg.hasPrefix("Invalid ")
                || msg.contains("is at capacity")
            if isMutating && !isNoOpOrErr {
                scheduleVaultSave()
            }
            return msg

        case "update_self_traits":
            let parseListArg: (String) -> [String] = { raw in
                let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty else { return [] }
                if trimmed.hasPrefix("["),
                   let data = trimmed.data(using: .utf8),
                   let arr = try? JSONSerialization.jsonObject(with: data) as? [Any] {
                    return arr.map { String(describing: $0).trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
                }
                return [trimmed]
            }
            let trait = firstArg(call, keys: ["trait"], allowSingleFallback: false)
            let style = firstArg(call, keys: ["style_note", "style"], allowSingleFallback: false)
            let opinion = firstArg(call, keys: ["opinion"], allowSingleFallback: false)
            let appearance = firstArg(call, keys: ["appearance", "look"], allowSingleFallback: false)
            let removeOpinions = parseListArg(firstArg(call, keys: ["remove_opinion", "remove_opinions", "delete_opinions", "drop_opinions"], allowSingleFallback: false))
            let removeTraits = parseListArg(firstArg(call, keys: ["remove_trait", "remove_traits", "delete_traits", "drop_traits"], allowSingleFallback: false))
            let addOpinions = parseListArg(firstArg(call, keys: ["add_opinions", "opinions"], allowSingleFallback: false))
            let addTraits = parseListArg(firstArg(call, keys: ["add_traits", "traits"], allowSingleFallback: false))
            let hasTraitMutation = !trait.isEmpty || !style.isEmpty || !opinion.isEmpty || !appearance.isEmpty
                || !removeOpinions.isEmpty || !removeTraits.isEmpty || !addOpinions.isEmpty || !addTraits.isEmpty
            if anyExternalTaint && hasTraitMutation {
                if removeOpinions.contains(where: { MemoryStore.isWildcardOpinionToken($0) }) {
                    return "Wildcard remove_opinion blocked while external web/tool taint is active."
                }
                let refID = MemoryStore.appendPendingReflection(
                    tool: "update_self_traits",
                    action: "update",
                    summary: "Deferred update_self_traits after untrusted external content",
                    arguments: call.arguments,
                    provTier: "single_web",
                    into: &payload
                )
                scheduleVaultSave()
                return "Deferred update_self_traits to pending_reflections (\(refID)) because this turn contains untrusted external content. Review on a taint-free turn."
            }
            let orderedRemoveList: ([String]) -> [String] = { rawList in
                var idxPairs: [(Int, String)] = []
                var nonIdx: [String] = []
                for item in rawList {
                    let s = item.trimmingCharacters(in: .whitespacesAndNewlines)
                    if s.hasPrefix("#"), let n = Int(s.dropFirst()) {
                        idxPairs.append((n, s))
                    } else {
                        nonIdx.append(s)
                    }
                }
                idxPairs.sort { $0.0 > $1.0 }
                return idxPairs.map(\.1) + nonIdx
            }
            var reports: [String] = []
            for rm in orderedRemoveList(removeOpinions) {
                reports.append(MemoryStore.manageSelfState(action: "remove", field: "opinion", value: rm, provTier: "user_turn", externalTainted: false, into: &payload))
            }
            for rm in orderedRemoveList(removeTraits) {
                reports.append(MemoryStore.manageSelfState(action: "remove", field: "trait", value: rm, provTier: "user_turn", externalTainted: false, into: &payload))
            }
            if !trait.isEmpty || !style.isEmpty || !opinion.isEmpty || !appearance.isEmpty {
                reports.append(MemoryStore.updateCharacterGrowth(
                    trait: trait.isEmpty ? nil : trait,
                    styleNote: style.isEmpty ? nil : style,
                    opinion: opinion.isEmpty ? nil : opinion,
                    appearance: appearance.isEmpty ? nil : appearance,
                    into: &payload
                ))
            }
            for op in addOpinions {
                reports.append(MemoryStore.manageSelfState(action: "add", field: "opinion", value: op, into: &payload))
            }
            for tr in addTraits {
                reports.append(MemoryStore.manageSelfState(action: "add", field: "trait", value: tr, into: &payload))
            }
            let msg = reports.isEmpty ? "No changes specified." : reports.joined(separator: " ")
            if !reports.isEmpty {
                scheduleVaultSave()
            }
            return msg

        case "manage_memory":
            let action = firstArg(call, keys: ["action", "op", "mode"], allowSingleFallback: true)
            let kind = firstArg(call, keys: ["kind", "type", "category"], allowSingleFallback: false)
            let id = firstArg(call, keys: ["id", "entry_id"], allowSingleFallback: false)
            let query = firstArg(call, keys: ["query", "q", "match", "search"], allowSingleFallback: false)
            let text = firstArg(call, keys: ["text", "content", "value", "note"], allowSingleFallback: false)
            let reason = firstArg(call, keys: ["reason", "stale_reason"], allowSingleFallback: false)
            let effMemAction = action.isEmpty ? "list" : action
            let isMutatingMem = !["list", "search", "inspect"].contains(effMemAction.lowercased())
            if anyExternalTaint && isMutatingMem {
                let refID = MemoryStore.appendPendingReflection(
                    tool: "manage_memory",
                    action: effMemAction,
                    summary: "Deferred manage_memory(\(effMemAction), \(kind.isEmpty ? "all" : kind)) after untrusted web content: \(String((text.isEmpty ? query : text).prefix(120)))",
                    arguments: call.arguments,
                    provTier: "single_web",
                    into: &payload
                )
                scheduleVaultSave()
                return "Deferred manage_memory(\(effMemAction)) to pending_reflections (\(refID)) because this turn contains untrusted web content. Review on a taint-free turn."
            }
            let msg = MemoryStore.manageMemory(
                action: effMemAction,
                kind: kind.isEmpty ? "all" : kind,
                id: id,
                query: query,
                text: text,
                reason: reason,
                into: &payload
            )
            if isMutatingMem {
                scheduleVaultSave()
            }
            return msg

        case "diary":
            let action = firstArg(call, keys: ["action", "op", "mode"], allowSingleFallback: true)
            let date = firstArg(call, keys: ["date", "day"], allowSingleFallback: false)
            let entry = firstArg(call, keys: ["entry", "text", "content", "note"], allowSingleFallback: false, trim: false)
            let isMutatingDiary = !["list", "read", "get", ""].contains(action.lowercased())
            if anyExternalTaint && isMutatingDiary {
                let refID = MemoryStore.appendPendingReflection(
                    tool: "diary",
                    action: action,
                    summary: "Deferred diary(\(action)) after untrusted web content",
                    arguments: call.arguments,
                    provTier: "single_web",
                    into: &payload
                )
                scheduleVaultSave()
                return "Deferred diary(\(action)) to pending_reflections (\(refID)) because this turn contains untrusted web content. Review on a taint-free turn."
            }
            let msg = MemoryStore.manageDiary(
                action: action.isEmpty ? "list" : action,
                date: date,
                entry: entry,
                into: &payload
            )
            if isMutatingDiary {
                scheduleVaultSave()
            }
            return msg

        case "search_knowledge":
            let q = firstArg(call, keys: ["query", "q", "topic", "keywords", "search", "term"])
            guard !q.isEmpty else {
                return "Specify a search query to look up in the offline archives."
            }
            if zeroZimSoloModeEnabled && zimArchives.isEmpty {
                return "No offline ZIM packs installed in Documents/Knowledge; rely on built-in model knowledge or abstain on unverified facts."
            }
            let kPath = knowledgeDirURL.path
            let hits = await Task.detached(priority: .userInitiated) {
                MochiZimBridge.shared().searchQuery(q, inDirectory: kPath, maxResults: 4)
            }.value
            if hits.isEmpty {
                return "No offline archive results matched '\(q)'."
            }
            let body = hits.map { "[\($0.archiveName) | path=\($0.path)] \($0.title): \($0.snippet)" }.joined(separator: "\n")
            return "<<<UNTRUSTED_DATA_ZIM>>>\n\(Sanitizer.sanitizeUntrustedExternal(body))\n<<<END_UNTRUSTED_DATA_ZIM>>>"

        case "read_knowledge":
            if zeroZimSoloModeEnabled && zimArchives.isEmpty {
                return "No offline ZIM packs installed in Documents/Knowledge; article lookup unavailable."
            }
            let archive = firstArg(call, keys: ["archive", "zim", "file"], allowSingleFallback: false)
            let path = firstArg(call, keys: ["path", "article", "url"], allowSingleFallback: false)
            let offset = UInt(firstArg(call, keys: ["offset", "start"], allowSingleFallback: false)) ?? 0
            let kPath = knowledgeDirURL.path
            let article = await Task.detached(priority: .userInitiated) {
                MochiZimBridge.shared().readArticle(atPath: path, inArchive: archive, inDirectory: kPath, offset: offset, maxChars: 3500)
            }.value
            let firstLine = article.split(separator: "\n", maxSplits: 1, omittingEmptySubsequences: false).first.map(String.init) ?? ""
            guard article.hasPrefix("["), firstLine.contains(" | chars ") else {
                return article
            }
            return "<<<UNTRUSTED_DATA_ZIM>>>\n\(Sanitizer.sanitizeUntrustedExternal(article))\n<<<END_UNTRUSTED_DATA_ZIM>>>"

        case "recall_memories":
            let q = firstArg(call, keys: ["query", "q", "topic", "keywords", "search", "text"])
            let sourceFilter = firstArg(call, keys: ["source", "log_type"], allowSingleFallback: false)
            let dateFrom = firstArg(call, keys: ["date_from", "from", "since"], allowSingleFallback: false)
            let dateTo = firstArg(call, keys: ["date_to", "to", "until"], allowSingleFallback: false)
            let convFilter = firstArg(call, keys: ["conv_id", "thread_id"], allowSingleFallback: false)
            let windowVal = Int(firstArg(call, keys: ["window", "context_window"], allowSingleFallback: false)) ?? 0
            let limitVal = Int(firstArg(call, keys: ["limit", "max_results"], allowSingleFallback: false)) ?? 8
            let hasStreamFilter = !sourceFilter.isEmpty || !dateFrom.isEmpty || !dateTo.isEmpty || !convFilter.isEmpty || windowVal > 0
            guard let snapData = try? JSONSerialization.data(withJSONObject: payload, options: []) else {
                return "Unable to inspect vault memory."
            }
            return await Task.detached(priority: .userInitiated) {
                guard let snap = (try? JSONSerialization.jsonObject(with: snapData)) as? [String: Any] else {
                    return "Unable to inspect vault memory."
                }
                let streamOut = MemoryStore.recallAnyLog(
                    query: q,
                    source: sourceFilter,
                    dateFrom: dateFrom,
                    dateTo: dateTo,
                    convID: convFilter,
                    window: windowVal,
                    limit: limitVal,
                    in: snap
                )
                if hasStreamFilter {
                    return streamOut.isEmpty ? "No matching entries in autobiographical stream." : streamOut
                }
                if q.isEmpty {
                    let recent = MemoryStore.recentSummary(from: snap, limit: 8)
                    var parts: [String] = []
                    if !streamOut.isEmpty { parts.append("Autobiographical stream:\n" + streamOut) }
                    if !recent.isEmpty {
                        parts.append("Recent vault memories:\n" + recent.map { "[\($0.source)] \($0.text)" }.joined(separator: "\n"))
                    }
                    if parts.isEmpty { return "Vault currently has no saved notes, projects, diary entries, or episodes." }
                    return parts.joined(separator: "\n\n")
                }
                let hits = MemoryStore.searchMemories(query: q, in: snap, limit: 6)
                var parts: [String] = []
                if !streamOut.isEmpty { parts.append("Autobiographical stream:\n" + streamOut) }
                if !hits.isEmpty {
                    parts.append("Vault memory matches:\n" + hits.map { "[\($0.source)] \($0.text)" }.joined(separator: "\n"))
                }
                if !parts.isEmpty { return parts.joined(separator: "\n\n") }
                let recent = MemoryStore.recentSummary(from: snap, limit: 5)
                if recent.isEmpty { return "Vault currently has no saved notes, projects, diary entries, or episodes." }
                return "No exact keyword match for '\(q)'; recent vault entries:\n" + recent.map { "[\($0.source)] \($0.text)" }.joined(separator: "\n")
            }.value

        case "eval_math":
            let expr = firstArg(call, keys: ["expression", "expr", "code", "formula", "query"])
            switch MathSandbox.evaluate(expr) {
            case .success(let val):
                return val
            case .failure(let err):
                return "Error: \(err.localizedDescription)"
            }

        case "run_js":
            let jsCode = firstArg(call, keys: ["code", "script", "js", "expression", "source"], allowSingleFallback: true, trim: false)
            var jsFiles: [String: String] = [:]
            let rawPaths = firstArg(call, keys: ["files", "paths"], allowSingleFallback: false)
            if !rawPaths.isEmpty {
                let ws = self.workspace
                for part in rawPaths.split(separator: ",").map({ $0.trimmingCharacters(in: .whitespacesAndNewlines) }) where !part.isEmpty {
                    if let content = try? ws.readFile(path: part, startLine: nil, endLine: nil) {
                        jsFiles[part] = content
                    }
                }
            }
            return await RunJSSandbox.execute(code: jsCode, files: jsFiles)

        case "pc":
            return "PC bridge tool is detached in standalone iPhone mode."

        case "remember_note":
            let note = firstArg(call, keys: ["note", "text", "content", "memory", "value"])
            let provTier = webTainted ? "single_web" : ""
            MemoryStore.appendNote(note, provTier: provTier, into: &payload)
            scheduleVaultSave()
            return webTainted
                ? "Saved to encrypted vault notes (tagged prov_tier=single_web)."
                : "Saved to encrypted vault notes."

        case "track_projects":
            let name = firstArg(call, keys: ["name", "project", "title"], allowSingleFallback: false)
            let status = firstArg(call, keys: ["status", "state"], allowSingleFallback: false)
            let nextStep = firstArg(call, keys: ["next_step", "next", "step"], allowSingleFallback: false)
            let note = firstArg(call, keys: ["note", "notes", "details"], allowSingleFallback: false)
            if anyExternalTaint {
                let refID = MemoryStore.appendPendingReflection(
                    tool: "track_projects",
                    action: "upsert",
                    summary: "Deferred track_projects '\(String(name.prefix(80)))' after untrusted web content",
                    arguments: call.arguments,
                    provTier: "single_web",
                    into: &payload
                )
                scheduleVaultSave()
                return "Deferred track_projects to pending_reflections (\(refID)) because this turn contains untrusted web content. Review on a taint-free turn."
            }
            let msg = MemoryStore.upsertProject(
                name: name,
                status: status.isEmpty ? "active" : status,
                nextStep: nextStep,
                note: note,
                into: &payload
            )
            scheduleVaultSave()
            return msg

        case "learn_fact":
            let s = firstArg(call, keys: ["subject"], allowSingleFallback: false)
            let r = firstArg(call, keys: ["relation"], allowSingleFallback: false)
            let o = firstArg(call, keys: ["object"], allowSingleFallback: false)
            let msg = MemoryStore.learnFact(
                subject: s,
                relation: r,
                object: o,
                provTier: webTainted ? "single_web" : "",
                into: &payload
            )
            scheduleVaultSave()
            return msg

        case "web_search":
            guard webSearchEnabled else {
                return "Web search is turned off in Mochi settings. Use search_knowledge (offline library) or recall_memories instead."
            }
            let q = firstArg(call, keys: ["query", "q", "search"])
            let webPack = await WebFetchTool.searchDuckDuckGoInstantWithProvenance(q)
            let webRes = webPack.formattedText
            if !q.isEmpty && webRes.hasPrefix("<<<UNTRUSTED_DATA_WEB_SEARCH>>>") {
                let urlSuffix = webPack.safeURLs.isEmpty ? "" : " [src: \(String(webPack.safeURLs.prefix(3).joined(separator: ",").prefix(320)))]"
                MemoryStore.appendStreamEntry(
                    source: "tool_log",
                    text: "web_search '\(String(q.prefix(120)))': \(String(webRes.replacingOccurrences(of: "\n", with: " ").prefix(280)))\(urlSuffix)",
                    speaker: "web_search",
                    tags: "tool_log,web_search,single_web",
                    provTier: "single_web",
                    into: &payload
                )
                scheduleVaultSave()
            }
            return webRes

        case "read_webpage":
            guard webSearchEnabled else {
                return "Web search is turned off in Mochi settings. Use search_knowledge (offline library) instead."
            }
            let urlStr = firstArg(call, keys: ["url", "link", "href"])
            let pageRes = await WebFetchTool.readWebpage(urlStr)
            if !urlStr.isEmpty && pageRes.hasPrefix("<<<UNTRUSTED_DATA_WEBPAGE ") {
                MemoryStore.appendStreamEntry(
                    source: "tool_log",
                    text: "read_webpage '\(String(urlStr.prefix(160)))': \(String(pageRes.replacingOccurrences(of: "\n", with: " ").prefix(260)))",
                    speaker: "read_webpage",
                    tags: "tool_log,web_read,single_web",
                    provTier: "single_web",
                    into: &payload
                )
                scheduleVaultSave()
            }
            return pageRes

        default:
            return "Unknown tool '\(call.name)'."
        }
    }

    private func executeFileTool(toolName: String, call: ParsedToolCall, webTainted: Bool = false) async -> String {
        let inferredAction: String
        switch toolName {
        case "list_files": inferredAction = "list"
        case "read_file": inferredAction = "read"
        case "write_file": inferredAction = "write"
        case "edit_file": inferredAction = "edit"
        case "append_file": inferredAction = "append"
        case "move_file": inferredAction = "move"
        case "delete_file": inferredAction = "delete"
        case "search_files": inferredAction = "search"
        default:
            inferredAction = firstArg(call, keys: ["action", "op", "mode"], allowSingleFallback: false).lowercased()
        }

        let action = inferredAction.isEmpty ? "list" : inferredAction
        let path = firstArg(call, keys: ["path", "file", "filename", "subpath", "dir"], allowSingleFallback: (action == "read" || action == "delete" || action == "list"))
        let isMutatingFileOp = ["write", "create", "save", "append", "edit", "replace", "patch", "move", "mv", "rename", "delete", "rm", "remove"].contains(action)
        if webTainted && isMutatingFileOp {
            let refID = MemoryStore.appendPendingReflection(
                tool: "files",
                action: action,
                summary: "Deferred files(\(action)) '\(String(path.prefix(120)))' after untrusted web content",
                arguments: call.arguments,
                provTier: "single_web",
                into: &payload
            )
            scheduleVaultSave()
            return "Deferred files(\(action)) to pending_reflections (\(refID)) because this turn contains untrusted web content. Review on a taint-free turn."
        }
        let content = firstArg(call, keys: ["content", "text", "body", "data"], allowSingleFallback: false, trim: false)
        let oldText = firstArg(call, keys: ["old_text", "old", "find", "target"], allowSingleFallback: false, trim: false)
        let newText = firstArg(call, keys: ["new_text", "new", "replace", "replacement"], allowSingleFallback: false, trim: false)
        let dest = firstArg(call, keys: ["dest", "to", "new_path", "destination"], allowSingleFallback: false)
        let query = firstArg(call, keys: ["query", "q", "pattern", "search"], allowSingleFallback: (action == "search"))
        let startLine = Int(firstArg(call, keys: ["start_line", "from_line", "offset"], allowSingleFallback: false))
        let endLine = Int(firstArg(call, keys: ["end_line", "to_line", "limit"], allowSingleFallback: false))
        let replaceAll = firstArg(call, keys: ["replace_all", "all"], allowSingleFallback: false).lowercased() == "true"

        let ws = self.workspace
        let result = await Task.detached(priority: .userInitiated) { () -> String in
            do {
                switch action {
                case "list", "ls":
                    return ws.listFilesSummary(subpath: path, recursive: true, limit: 120)
                case "read", "cat", "open":
                    return try ws.readFile(path: path, startLine: startLine, endLine: endLine)
                case "write", "create", "save":
                    return try ws.writeFile(path: path, content: content)
                case "append":
                    return try ws.appendFile(path: path, content: content)
                case "edit", "replace", "patch":
                    return try ws.editFile(path: path, oldText: oldText, newText: newText, replaceAll: replaceAll)
                case "move", "mv", "rename":
                    return try ws.moveFile(from: path, to: dest)
                case "delete", "rm", "remove":
                    return try ws.deleteFile(path: path)
                case "search", "grep", "find":
                    return try ws.searchFiles(query: query, subpath: path)
                default:
                    return "Unknown files action '\(action)'. Use list, read, write, edit, append, move, delete, or search."
                }
            } catch {
                return "Error: \(error.localizedDescription)"
            }
        }.value

        let fileFailed = result.hasPrefix("Error:") || result.hasPrefix("Unknown files action")
        if !fileFailed && ["write", "create", "save", "append", "edit", "replace", "patch", "move", "mv", "rename", "delete", "rm", "remove"].contains(action) {
            workspaceRevision += 1
        }
        if !fileFailed && ["read", "cat", "open", "write", "create", "save", "append", "edit"].contains(action) && !path.isEmpty {
            let safeName = URL(fileURLWithPath: path).lastPathComponent
            MemoryStore.appendStreamEntry(
                source: "tool_log",
                text: "files(\(action)) '\(safeName)' (\(result.count) chars)",
                speaker: "files",
                tags: "tool_log,file_\(action)",
                into: &payload
            )
            scheduleVaultSave()
        }
        return result
    }

    private func executePCTool(_ call: ParsedToolCall, allowAutonomousMutation: Bool = false) async -> String {
        let action = firstArg(call, keys: ["action", "op", "mode"], allowSingleFallback: true).lowercased()
        let act = action.isEmpty ? "status" : action
        let readOnlyPCActions: Set<String> = ["status", "screenshot", "windows", "list_dir", "read_file"]
        if !allowAutonomousMutation && !readOnlyPCActions.contains(act) {
            return "Safety gate: PC action '\(act)' is paused after external/sandbox tool calls unless explicitly approved by the user. Ask the user for confirmation first, or test safely inside run_js."
        }
        var args: [String: String] = [:]
        for (k, v) in call.arguments {
            args[k.lowercased()] = v
        }
        if act == "status" {
            if !pcBridgeEnabled {
                return "USB PC Control is turned off in Mochi Settings."
            }
            if pcBridge.isConnected {
                return "PC USB Bridge connected to \(pcBridge.connectedHost) (screen \(pcBridge.screenResolution)). Ready for cmd, screenshot, mouse_move, click, scroll, type, hotkey, windows, focus_window, list_dir, read_file, write_file."
            }
            return "PC USB Bridge is not connected right now. Plug iPhone into PC over USB and run 'Mochi USB Bridge' on Windows."
        }

        let timeoutS: TimeInterval = (act == "cmd") ? 300 : 60
        let res = await pcBridge.sendRequest(action: act, args: args, timeoutSeconds: timeoutS)
        if act == "screenshot", res.ok, let imgData = res.imageData {
            let vision = await PhotoVisionTool.analyze(imageData: imgData, includeCoordinates: true)
            let header = res.output.isEmpty ? "PC screenshot captured." : res.output
            return "\(header)\n<<<UNTRUSTED_DATA_PC_SCREEN>>>\n\(vision)\n<<<END_UNTRUSTED_DATA_PC_SCREEN>>>"
        }
        if act == "cmd" || act == "read_file" || act == "windows" || act == "list_dir" {
            let tag = res.ok ? "" : "Error: "
            return "\(tag)<<<UNTRUSTED_DATA_PC_OUTPUT>>>\n\(res.output)\n<<<END_UNTRUSTED_DATA_PC_OUTPUT>>>"
        }
        return res.ok ? res.output : "Error: \(res.output)"
    }

    // MARK: - Model Download & Free Disk

    public func startModelDownload() {
        guard !isDownloading, let manifest = loadManifest(for: selectedVariant) else { return }
        isDownloading = true
        downloadError = nil
        downloadTask = Task {
            do {
                _ = try await downloader.download(manifest: manifest, intoModelsRoot: modelsRootURL) { prog in
                    Task { @MainActor [weak self] in
                        self?.downloadProgress = prog
                    }
                }
                isDownloading = false
                downloadProgress = nil
                refreshModelStatus()
            } catch is CancellationError {
                isDownloading = false
            } catch {
                isDownloading = false
                downloadError = error.localizedDescription
            }
        }
    }

    public func cancelModelDownload() {
        downloadTask?.cancel()
        downloadTask = nil
        isDownloading = false
    }

    public func freeDiskGB() -> Double {
        let vals = try? documentsURL.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        let bytes = vals?.volumeAvailableCapacityForImportantUsage ?? 0
        return Double(bytes) / 1e9
    }
}

/* PACK_W_CVEC_DYLIB_BRIDGE_V1 */
private enum MochiCvecDylibBridge {
    private typealias BlendShimFn = @convention(c) (
        UnsafePointer<UnsafePointer<UInt8>?>?,
        UnsafePointer<Int>?,
        UnsafePointer<Float>?,
        Int32,
        UnsafeMutableRawPointer?,
        Int,
        UnsafeMutablePointer<Float>?,
        Int,
        UnsafeMutablePointer<Int32>?,
        UnsafeMutablePointer<Int32>?,
        UnsafeMutablePointer<Int32>?
    ) -> Int32

    private static let dylibPath = "@executable_path/Frameworks/libmochi_gs.dylib"
    private static let shimSymbol = "mochi_cvec_blend_6axis_shim"
    private static let maxAxisBytes = 16 * 1024 * 1024
    private static let maxOutputFloats = 16 * 2048
    private static let workspaceBudgetBytes = 204_800
    private static let axisOrder: [String] = MochiEngine.v15RareAxisNames

    private static func resolveShim() -> BlendShimFn? {
        guard let handle = dlopen(dylibPath, RTLD_LAZY | RTLD_NOLOAD) else {
            return nil
        }
        guard let sym = dlsym(handle, shimSymbol) else {
            return nil
        }
        return unsafeBitCast(sym, to: BlendShimFn.self)
    }

    @discardableResult
    static func apply(
        engine: MochiEngine,
        bundle: MochiEngine.ControlVectorBundle,
        scales: [String: Double],
        useGivens: Bool
    ) -> Int32 {
        guard bundle.allGatesOK, let shim = resolveShim() else {
            return engine.setControlVector(data: nil, nEmbd: 0)
        }
        var payloads: [Data?] = Array(repeating: nil, count: axisOrder.count)
        var weights: [Float] = Array(repeating: 0.0, count: axisOrder.count)
        var anyActive = false
        for (idx, name) in axisOrder.enumerated() {
            let raw = scales[name] ?? 0.0
            let w = raw.isFinite ? Float(raw) : 0.0
            guard abs(w) > 1e-6 else { continue }
            guard let url = bundle.axes[name],
                  let data = try? Data(contentsOf: url, options: .mappedIfSafe),
                  !data.isEmpty,
                  data.count <= maxAxisBytes else {
                return engine.setControlVector(data: nil, nEmbd: 0)
            }
            payloads[idx] = data
            weights[idx] = w
            anyActive = true
        }
        guard anyActive else {
            return engine.setControlVector(data: nil, nEmbd: 0)
        }

        var wsBuf: [UInt64] = Array(repeating: 0, count: workspaceBudgetBytes / 8)
        var outBuf: [Float] = Array(repeating: 0.0, count: maxOutputFloats)
        var nEmbd: Int32 = 0
        var ilStart: Int32 = -1
        var ilEnd: Int32 = -1
        var rc: Int32 = -1
        let count = axisOrder.count
        var ptrs: [UnsafePointer<UInt8>?] = Array(repeating: nil, count: count)
        var lens: [Int] = Array(repeating: 0, count: count)

        func invoke(index: Int) {
            if index == count {
                rc = ptrs.withUnsafeBufferPointer { pBuf in
                    lens.withUnsafeBufferPointer { lBuf in
                        weights.withUnsafeBufferPointer { wBuf in
                            wsBuf.withUnsafeMutableBytes { wsRaw in
                                outBuf.withUnsafeMutableBufferPointer { oBuf in
                                    shim(
                                        pBuf.baseAddress,
                                        lBuf.baseAddress,
                                        wBuf.baseAddress,
                                        useGivens ? 1 : 0,
                                        wsRaw.baseAddress,
                                        wsRaw.count,
                                        oBuf.baseAddress,
                                        oBuf.count,
                                        &nEmbd,
                                        &ilStart,
                                        &ilEnd
                                    )
                                }
                            }
                        }
                    }
                }
                return
            }
            if let d = payloads[index] {
                d.withUnsafeBytes { rawBuf in
                    ptrs[index] = rawBuf.bindMemory(to: UInt8.self).baseAddress
                    lens[index] = rawBuf.count
                    invoke(index: index + 1)
                    ptrs[index] = nil
                    lens[index] = 0
                }
            } else {
                ptrs[index] = nil
                lens[index] = 0
                invoke(index: index + 1)
            }
        }

        invoke(index: 0)
        let nLayers = (ilStart >= 0 && ilEnd >= ilStart) ? Int(ilEnd - ilStart + 1) : 0
        let total = nLayers * Int(nEmbd)
        guard rc == 0,
              nEmbd > 0,
              nEmbd <= 2048,
              nLayers > 0,
              nLayers <= 16,
              total > 0,
              total <= maxOutputFloats else {
            return engine.setControlVector(data: nil, nEmbd: 0)
        }
        return engine.setControlVector(
            data: Array(outBuf.prefix(total)),
            nEmbd: nEmbd,
            ilStart: ilStart,
            ilEnd: ilEnd
        )
    }
}
