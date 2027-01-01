import MochiCore
import SwiftUI

public struct SetupSheet: View {
    @ObservedObject var state: AppState
    @ObservedObject private var pcBridge: PCBridgeServer
    @Environment(\.dismiss) private var dismiss
    @State private var pendingDeleteModel: InstalledModelInfo?
    @State private var showDeleteModelConfirm = false

    private let cacheOptions = [512, 1024, 1536, 2048, 2560, 2880, 3072, 3136, 3392, 3584, 4096, 4400, 5120]

    public init(state: AppState) {
        self.state = state
        _pcBridge = ObservedObject(wrappedValue: state.pcBridge)
    }

    public var body: some View {
        let memSnap = MochiEngine.memorySnapshot()
        let appRamGB = Double(memSnap.now + memSnap.available) / 1_073_741_824.0
        let isMiniCPM5 = state.modelStatus.map {
            MochiEngine.isMiniCPM5Model(in: $0.folderURL)
                || MochiEngine.isMiniCPM5Model(path: $0.title)
                || MochiEngine.isMiniCPM5Model(path: $0.family)
        } ?? false
        let isQwen4 = !isMiniCPM5 && (state.modelStatus.map {
            $0.family == "qwen4_moe" || MochiEngine.isQwen4Model(in: $0.folderURL)
        } ?? false)
        let qwen4HasMTP = isQwen4 && (state.modelStatus.map { MochiEngine.hasNativeMTP(in: $0.folderURL) } ?? false)
        let qwen4HasDF2 = isQwen4 && !qwen4HasMTP && (state.modelStatus.map { MochiEngine.hasDFlash2(in: $0.folderURL) } ?? false)
        let effCtxLimit = MochiEngine.effectiveContextLimit(for: state.modelStatus?.folderURL)
        let appliedCapMB = MochiEngine.clampedExpertCacheMB(
            requested: state.expertCacheMB,
            miniCPM5Active: isMiniCPM5,
            qwen4Active: isQwen4,
            hasDFlash2: qwen4HasDF2,
            hasNativeMTP: qwen4HasMTP,
            ctx: effCtxLimit
        )

        NavigationStack {
            Form {
                Section("Brain") {
                    let isDS4 = state.modelStatus?.family == "deepseek_v41"
                    let brainTitle: String = {
                        if isQwen4 {
                            return state.modelStatus?.title ?? "Qwen4-35B-A3B (4-bit Dynamic)"
                        }
                        if isDS4 {
                            return state.modelStatus?.title ?? "DeepSeek-V4.1-Flash-1214 (763B Uncensored)"
                        }
                        return state.selectedVariant.displayName
                    }()
                    let brainSubtitle: String = {
                        if isQwen4 {
                            let gb = Double(state.modelStatus?.totalBytes ?? 32_036_829_612) / 1e9
                            let dfTag = qwen4HasMTP ? " + MTP" : (qwen4HasDF2 ? " + DFlash2" : "")
                            return String(format: "%.1f GB | 35B-A3B MoE (UD-IQ4_XS)%@ | 16K ctx", gb, dfTag)
                        }
                        if isDS4 {
                            let gb = Double(state.modelStatus?.totalBytes ?? 148_530_000_000) / 1e9
                            return String(format: "%.1f GB | 763.2B MoE (GSQ-RCO-IQ1_M) | Uncensored", gb)
                        }
                        return state.selectedVariant.subtitle
                    }()
                    VStack(alignment: .leading, spacing: 4) {
                        Text(brainTitle)
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(MochiTheme.inkPrimary)
                        Text(brainSubtitle)
                            .font(.caption)
                            .foregroundStyle(MochiTheme.inkSecondary)
                    }
                    .padding(.vertical, 2)

                    if let status = state.modelStatus {
                        HStack {
                            Text("Status")
                            Spacer()
                            Text(state.isModelLoaded ? "Active" : (status.isReady ? "Installed" : "Not Downloaded"))
                                .foregroundStyle(state.isModelLoaded ? MochiTheme.mutedSuccess : (status.isReady ? MochiTheme.inkSecondary : MochiTheme.warn))
                        }

                        if status.isReady && !state.isModelLoaded {
                            Button(state.isModelLoading ? "Waking up..." : "Load Brain") {
                                Task { await state.loadModelIfReady() }
                            }
                            .disabled(state.isModelLoading || state.isGenerating)
                        } else if state.isModelLoaded {
                            Button("Reload Brain") {
                                Task { await state.reloadModel() }
                            }
                            .disabled(state.isGenerating)

                            Button("Unload Brain", role: .destructive) {
                                Task { await state.unloadModel() }
                            }
                            .disabled(state.isGenerating)
                        }
                    }

                    if let tel = state.lastTelemetry, tel.decodeTokPerSec > 0 {
                        HStack {
                            Text("Last Speed")
                            Spacer()
                            let limitTag = tel.hitTokenLimit ? " | cap" : ""
                            Text(String(
                                format: "%.1f tok/s | read %.1fs (%d/%d)%@",
                                tel.decodeTokPerSec,
                                tel.prefillSeconds,
                                tel.contextTokens,
                                effCtxLimit,
                                limitTag
                            ))
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(MochiTheme.inkSecondary)
                        }
                    }

                    if state.isDownloading, let prog = state.downloadProgress {
                        VStack(alignment: .leading, spacing: 6) {
                            ProgressView(value: prog.fraction)
                            Text(String(
                                format: "%@ (%d/%d) | %.2f / %.2f GB",
                                prog.currentFile, prog.fileIndex, prog.fileCount,
                                Double(prog.completedBytes) / 1e9,
                                Double(prog.totalBytes) / 1e9
                            ))
                            .font(.caption)
                            .foregroundStyle(MochiTheme.inkSecondary)
                            Button("Pause Download", role: .destructive) {
                                state.cancelModelDownload()
                            }
                        }
                    } else if state.modelStatus?.isReady == false {
                        Button("Download Brain Over Wi-Fi (46.9 GB)") {
                            state.startModelDownload()
                        }
                        if let dlErr = state.downloadError {
                            Text(dlErr)
                                .font(.caption)
                                .foregroundStyle(MochiTheme.warn)
                        }
                    }
                }
                .listRowBackground(MochiTheme.surface)

                Section("Storage & Memory") {
                    HStack {
                        Text("Free Storage")
                        Spacer()
                        Text(String(format: "%.1f GB", state.freeDiskGB()))
                            .foregroundStyle(MochiTheme.inkSecondary)
                    }

                    if !state.installedModels.isEmpty {
                        ForEach(state.installedModels) { info in
                            let isActive = state.modelStatus?.folderURL.standardizedFileURL.path == info.folderURL.standardizedFileURL.path
                            HStack(spacing: 8) {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(info.title)
                                        .font(.caption.weight(.semibold))
                                        .foregroundStyle(MochiTheme.inkPrimary)
                                    Text(String(format: "%@ | %.2f GB", info.folderName, Double(info.totalBytes) / 1e9))
                                        .font(.caption2.monospacedDigit())
                                        .foregroundStyle(MochiTheme.inkTertiary)
                                }
                                Spacer()
                                if isActive {
                                    Text("Active")
                                        .font(.caption2.weight(.semibold))
                                        .foregroundStyle(MochiTheme.mutedSuccess)
                                } else {
                                    Button("Use") {
                                        Task { await state.selectInstalledModel(info) }
                                    }
                                    .font(.caption)
                                    .disabled(state.isGenerating || state.isModelLoading)
                                }
                                Button("Delete", role: .destructive) {
                                    pendingDeleteModel = info
                                    showDeleteModelConfirm = true
                                }
                                .font(.caption)
                                .disabled(state.isGenerating || state.isModelLoading)
                            }
                            .padding(.vertical, 2)
                        }
                    }

                    HStack {
                        Text("App RAM Budget")
                        Spacer()
                        Text(String(format: "%.2f GB", appRamGB))
                            .font(.body.monospacedDigit())
                            .foregroundStyle(MochiTheme.inkSecondary)
                    }

                    Picker("Expert Cache", selection: $state.expertCacheMB) {
                        ForEach(cacheOptions, id: \.self) { mb in
                            Text("\(mb) MB").tag(mb)
                        }
                    }

                    HStack {
                        Text("Effective Cache Cap")
                        Spacer()
                        Text("\(appliedCapMB) MB")
                            .font(.body.monospacedDigit())
                            .foregroundStyle(MochiTheme.inkSecondary)
                    }

                    if state.cacheNeedsReload {
                        Button("Apply Cache Change & Reload") {
                            Task { await state.reloadModel() }
                        }
                        .disabled(state.isGenerating)
                    }
                }
                .listRowBackground(MochiTheme.surface)

                Section("Offline Library") {
                    if state.zimArchives.isEmpty {
                        Text("No offline library archives detected yet.")
                            .font(.caption)
                            .foregroundStyle(MochiTheme.inkSecondary)
                    } else {
                        ForEach(state.zimArchives, id: \.fileName) { z in
                            HStack {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(z.title)
                                        .foregroundStyle(MochiTheme.inkPrimary)
                                    Text(z.fileName)
                                        .font(.caption2)
                                        .foregroundStyle(MochiTheme.inkTertiary)
                                }
                                Spacer()
                                Text(String(format: "%.2f GB", Double(z.byteSize) / 1e9))
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(MochiTheme.inkSecondary)
                            }
                        }
                    }
                    Button("Rescan Folders") {
                        state.refreshVaultAndStorageState()
                    }
                }
                .listRowBackground(MochiTheme.surface)

                Section("PC USB Control") {
                    Toggle("Allow USB PC Control", isOn: $state.pcBridgeEnabled)
                    HStack {
                        Text("USB Bridge")
                        Spacer()
                        Text(pcBridge.isConnected
                             ? "Connected (\(pcBridge.connectedHost))"
                             : (state.pcBridgeEnabled ? "Waiting for USB PC Bridge" : "Off"))
                            .font(.caption)
                            .foregroundStyle(pcBridge.isConnected ? MochiTheme.mutedSuccess : MochiTheme.inkSecondary)
                    }
                }
                .listRowBackground(MochiTheme.surface)

                Section("Privacy & Access") {
                    Toggle("Allow Optional Web Lookup", isOn: $state.webSearchEnabled)
                    Toggle("Face ID Unlock", isOn: Binding(
                        get: { state.faceIDEnabled },
                        set: { state.toggleFaceID($0) }
                    ))
                    Button("Lock Vault", role: .destructive) {
                        dismiss()
                        state.lockVault()
                    }
                }
                .listRowBackground(MochiTheme.surface)
            }
            .scrollContentBackground(.hidden)
            .background(MochiTheme.canvas)
            .navigationTitle("Settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                        .foregroundStyle(MochiTheme.inkPrimary)
                }
            }
            .confirmationDialog(
                "Delete Model Folder?",
                isPresented: $showDeleteModelConfirm,
                titleVisibility: .visible,
                presenting: pendingDeleteModel
            ) { info in
                Button(String(format: "Delete %@ (%.2f GB)", info.folderName, Double(info.totalBytes) / 1e9), role: .destructive) {
                    Task {
                        _ = await state.deleteInstalledModel(info)
                        pendingDeleteModel = nil
                    }
                }
                Button("Cancel", role: .cancel) {
                    pendingDeleteModel = nil
                }
            } message: { info in
                Text("Deletes only Models/\(info.folderName). Your encrypted Vault, Knowledge, Voice, and Workspace stay untouched.")
            }
        }
    }
}
