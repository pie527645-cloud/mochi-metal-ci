import MochiCore
import SwiftUI
import UIKit
import UniformTypeIdentifiers
import WebKit

/// Minimalist monochrome browser and live preview sheet for Mochi's `/Documents/Workspace` files
/// (also directly exposed in Apple's Files app under On My iPhone -> Mochi -> Workspace).
public struct WorkspaceSheet: View {
    @ObservedObject var state: AppState
    @Environment(\.dismiss) private var dismiss

    @State private var entries: [WorkspaceEntry] = []
    @State private var searchQuery = ""
    @State private var showingFileImporter = false
    @State private var showingFolderImporter = false
    @State private var errorMessage: String?

    private var filteredEntries: [WorkspaceEntry] {
        let q = searchQuery.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let fileEntries = entries.filter { !$0.isDirectory }
        guard !q.isEmpty else { return fileEntries }
        return fileEntries.filter { $0.relativePath.lowercased().contains(q) }
    }

    public var body: some View {
        NavigationStack {
            List {
                if let err = errorMessage {
                    Text(err)
                        .font(.caption)
                        .foregroundStyle(MochiTheme.warn)
                        .listRowBackground(MochiTheme.surface)
                }

                if let extName = state.externalFolderName {
                    Section("Mounted External Folder") {
                        HStack {
                            Label(extName, systemImage: "folder.badge.gearshape")
                                .font(.subheadline)
                                .foregroundStyle(MochiTheme.inkPrimary)
                            Spacer()
                            Button("Unmount") {
                                state.unmountExternalFolder()
                                reloadEntries()
                            }
                            .font(.caption)
                            .foregroundStyle(MochiTheme.inkSecondary)
                        }
                        .listRowBackground(MochiTheme.surface)
                    }
                }

                Section {
                    if filteredEntries.isEmpty {
                        VStack(alignment: .leading, spacing: 6) {
                            Text(searchQuery.isEmpty ? "No workspace files yet" : "No matching files")
                                .font(.subheadline.weight(.medium))
                                .foregroundStyle(MochiTheme.inkPrimary)
                            Text("Files Mochi creates appear here and inside the Files app under On My iPhone > Mochi > Workspace.")
                                .font(.caption)
                                .foregroundStyle(MochiTheme.inkSecondary)
                        }
                        .padding(.vertical, 6)
                        .listRowBackground(MochiTheme.surface)
                    } else {
                        ForEach(filteredEntries) { entry in
                            NavigationLink {
                                WorkspaceFileDetailView(
                                    entry: entry,
                                    workspace: state.workspace
                                )
                            } label: {
                                HStack(spacing: 12) {
                                    Image(systemName: iconName(for: entry.name))
                                        .font(.subheadline)
                                        .foregroundStyle(MochiTheme.inkSecondary)
                                        .frame(width: 20)

                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(entry.relativePath)
                                            .font(.subheadline)
                                            .foregroundStyle(MochiTheme.inkPrimary)
                                            .lineLimit(1)
                                        HStack(spacing: 8) {
                                            Text(WorkspaceStore.formatBytes(entry.byteSize))
                                                .font(.caption2.monospacedDigit())
                                                .foregroundStyle(MochiTheme.inkTertiary)
                                            if entry.isExternal {
                                                Text("External")
                                                    .font(.caption2)
                                                    .foregroundStyle(MochiTheme.inkSecondary)
                                            }
                                        }
                                    }
                                    Spacer()
                                }
                                .padding(.vertical, 2)
                            }
                            .listRowBackground(MochiTheme.surface)
                            .swipeActions(edge: .trailing) {
                                Button(role: .destructive) {
                                    deleteEntry(entry)
                                } label: {
                                    Label("Delete", systemImage: "trash")
                                }
                            }
                        }
                    }
                } header: {
                    Text("Workspace Files")
                }
            }
            .scrollContentBackground(.hidden)
            .background(MochiTheme.canvas)
            .searchable(text: $searchQuery, prompt: "Filter files")
            .navigationTitle("Workspace")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Menu {
                        Button {
                            showingFileImporter = true
                        } label: {
                            Label("Import File to Workspace", systemImage: "doc.badge.plus")
                        }
                        Button {
                            showingFolderImporter = true
                        } label: {
                            Label("Mount External Folder", systemImage: "folder.badge.plus")
                        }
                    } label: {
                        Image(systemName: "plus")
                            .foregroundStyle(MochiTheme.inkPrimary)
                    }
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                        .foregroundStyle(MochiTheme.inkPrimary)
                }
            }
            .fileImporter(
                isPresented: $showingFileImporter,
                allowedContentTypes: [.item],
                allowsMultipleSelection: true
            ) { result in
                if case .success(let urls) = result {
                    for url in urls {
                        do {
                            _ = try state.workspace.importExternalFile(from: url)
                        } catch {
                            errorMessage = error.localizedDescription
                        }
                    }
                    state.workspaceRevision += 1
                    reloadEntries()
                }
            }
            .fileImporter(
                isPresented: $showingFolderImporter,
                allowedContentTypes: [.folder],
                allowsMultipleSelection: false
            ) { result in
                if case .success(let urls) = result, let folder = urls.first {
                    state.mountExternalFolder(folder)
                    reloadEntries()
                }
            }
            .onAppear {
                reloadEntries()
            }
            .onChange(of: state.workspaceRevision) { _, _ in
                reloadEntries()
            }
        }
    }

    private func reloadEntries() {
        errorMessage = nil
        var combined = (try? state.workspace.listEntries(subpath: "", recursive: true, limit: 300)) ?? []
        if state.externalFolderName != nil,
           let ext = try? state.workspace.listEntries(subpath: WorkspaceStore.externalPrefix, recursive: false, limit: 100) {
            combined.append(contentsOf: ext)
        }
        entries = combined
    }

    private func deleteEntry(_ entry: WorkspaceEntry) {
        do {
            try state.workspace.hardDeleteFile(path: entry.relativePath)
            state.workspaceRevision += 1
            reloadEntries()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func iconName(for filename: String) -> String {
        let ext = (filename as NSString).pathExtension.lowercased()
        switch ext {
        case "html", "htm": return "globe"
        case "svg": return "scribble.variable"
        case "css", "js", "ts", "swift", "py", "json", "xml", "yml", "yaml": return "chevron.left.forwardslash.chevron.right"
        case "md", "txt", "csv", "log": return "doc.text"
        default: return "doc"
        }
    }
}

private struct WorkspaceFileDetailView: View {
    let entry: WorkspaceEntry
    let workspace: WorkspaceStore

    @State private var rawContent = ""
    @State private var loadError: String?
    @State private var previewMode = true
    @State private var copied = false

    private var isWebPreviewable: Bool {
        let ext = (entry.name as NSString).pathExtension.lowercased()
        return ext == "html" || ext == "htm" || ext == "svg"
    }

    private var fileURL: URL? {
        try? workspace.resolvedFileURL(for: entry.relativePath)
    }

    var body: some View {
        VStack(spacing: 0) {
            if isWebPreviewable {
                Picker("View", selection: $previewMode) {
                    Text("Live Preview").tag(true)
                    Text("Source").tag(false)
                }
                .pickerStyle(.segmented)
                .padding(.horizontal, 16)
                .padding(.vertical, 10)
                .background(MochiTheme.canvas)
            }

            if let err = loadError {
                VStack(spacing: 8) {
                    Text(err)
                        .font(.callout)
                        .foregroundStyle(MochiTheme.warn)
                        .multilineTextAlignment(.center)
                }
                .padding(24)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(MochiTheme.canvas)
            } else if isWebPreviewable && previewMode, let url = fileURL {
                LocalWorkspaceWebView(
                    fileURL: url,
                    readAccessRoot: entry.isExternal ? url.deletingLastPathComponent() : workspace.rootURL
                )
                .background(MochiTheme.codeSurface)
            } else {
                ScrollView([.vertical, .horizontal]) {
                    Text(rawContent.isEmpty ? "(empty file)" : rawContent)
                        .font(.system(size: 13, design: .monospaced))
                        .foregroundStyle(MochiTheme.inkPrimary)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(16)
                }
                .background(MochiTheme.codeSurface)
            }
        }
        .background(MochiTheme.canvas)
        .navigationTitle(entry.name)
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItemGroup(placement: .topBarTrailing) {
                if !rawContent.isEmpty {
                    Button {
                        UIPasteboard.general.string = rawContent
                        copied = true
                        Task {
                            try? await Task.sleep(for: .seconds(1.5))
                            copied = false
                        }
                    } label: {
                        Image(systemName: copied ? "checkmark" : "doc.on.doc")
                            .foregroundStyle(MochiTheme.inkPrimary)
                    }
                }
                if let url = fileURL {
                    ShareLink(item: url) {
                        Image(systemName: "square.and.arrow.up")
                            .foregroundStyle(MochiTheme.inkPrimary)
                    }
                }
            }
        }
        .onAppear {
            loadFile()
        }
    }

    private func loadFile() {
        do {
            rawContent = try workspace.readRawText(path: entry.relativePath)
            loadError = nil
        } catch {
            loadError = error.localizedDescription
        }
    }
}

/// Local-only WKWebView using `loadFileURL(_:allowingReadAccessTo:)` so multi-file HTML/CSS/JS
/// projects inside Workspace resolve relative assets while external network requests stay blocked.
private struct LocalWorkspaceWebView: UIViewRepresentable {
    let fileURL: URL
    let readAccessRoot: URL

    func makeCoordinator() -> Coordinator {
        Coordinator(allowedRoot: readAccessRoot.resolvingSymlinksInPath().standardizedFileURL)
    }

    func makeUIView(context: Context) -> WKWebView {
        let cfg = WKWebViewConfiguration()
        cfg.websiteDataStore = .nonPersistent()
        cfg.defaultWebpagePreferences.allowsContentJavaScript = true
        let web = WKWebView(frame: .zero, configuration: cfg)
        web.navigationDelegate = context.coordinator
        web.isOpaque = false
        web.backgroundColor = UIColor(red: 0.071, green: 0.071, blue: 0.078, alpha: 1.0)
        let targetFile = fileURL
        let allowedRoot = readAccessRoot
        let blockSubres = #"[{"trigger":{"url-filter":"^(https?|wss?|ftp):"},"action":{"type":"block"}}]"#
        if let ruleStore = WKContentRuleListStore.default() {
            ruleStore.compileContentRuleList(
                forIdentifier: "mochi-workspace-block-net",
                encodedContentRuleList: blockSubres
            ) { [weak web] list, _ in
                DispatchQueue.main.async {
                    guard let web else { return }
                    guard let list else {
                        LocalWorkspaceWebView.showBlockedNotice(in: web, text: "Preview unavailable: sandbox rules failed to compile.")
                        return
                    }
                    web.configuration.userContentController.add(list)
                    web.loadFileURL(targetFile, allowingReadAccessTo: allowedRoot)
                }
            }
        } else {
            LocalWorkspaceWebView.showBlockedNotice(in: web, text: "Preview unavailable: sandbox rules store missing.")
        }
        return web
    }

    private static func showBlockedNotice(in web: WKWebView, text: String) {
        let lbl = UILabel()
        lbl.text = text
        lbl.textColor = UIColor(white: 0.72, alpha: 1.0)
        lbl.font = UIFont.preferredFont(forTextStyle: .caption1)
        lbl.textAlignment = .center
        lbl.numberOfLines = 0
        lbl.translatesAutoresizingMaskIntoConstraints = false
        web.addSubview(lbl)
        NSLayoutConstraint.activate([
            lbl.leadingAnchor.constraint(equalTo: web.leadingAnchor, constant: 16),
            lbl.trailingAnchor.constraint(equalTo: web.trailingAnchor, constant: -16),
            lbl.centerYAnchor.constraint(equalTo: web.centerYAnchor),
        ])
    }

    static func dismantleUIView(_ webView: WKWebView, coordinator: Coordinator) {
        webView.stopLoading()
    }

    func updateUIView(_ uiView: WKWebView, context: Context) {}

    final class Coordinator: NSObject, WKNavigationDelegate {
        let allowedRoot: URL
        init(allowedRoot: URL) {
            self.allowedRoot = allowedRoot
        }

        func webView(
            _ webView: WKWebView,
            decidePolicyFor navigationAction: WKNavigationAction,
            decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
        ) {
            guard let url = navigationAction.request.url else {
                decisionHandler(.cancel)
                return
            }
            if url.isFileURL {
                let resolved = url.resolvingSymlinksInPath().standardizedFileURL.path
                let rootPath = allowedRoot.path.hasSuffix("/") ? allowedRoot.path : allowedRoot.path + "/"
                if resolved == allowedRoot.path || resolved.hasPrefix(rootPath) {
                    decisionHandler(.allow)
                    return
                }
            }
            if url.absoluteString == "about:blank" {
                decisionHandler(.allow)
                return
            }
            decisionHandler(.cancel)
        }
    }
}
